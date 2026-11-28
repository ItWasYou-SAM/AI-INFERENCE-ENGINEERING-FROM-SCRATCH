"""9.9 Lab: one gated linear-attention layer, three ways, and what that means for serving.

1. Recurrent form (decode): a fixed d_k x d_v state per head, updated once per token.
2. Parallel form (naive prefill): an L x L masked matrix, like attention.
3. Chunked form (real prefill kernels): matmuls inside each chunk, the state carried between chunks.

All three give the same outputs. Then: memory vs a KV cache, a prefix cache built from state snapshots,
and rolling back rejected speculative tokens.

    pip install numpy
    python labs/m09/9.9/linear_attention.py
"""
import numpy as np

rng = np.random.default_rng(0)
L, DK, DV = 256, 64, 64          # sequence length, key and value width (one head)


def feature(x):
    """A positive feature map, so the state behaves like a running sum of weights (elu + 1)."""
    return np.where(x > 0, x + 1.0, np.exp(x))


q = feature(rng.standard_normal((L, DK)))
k = feature(rng.standard_normal((L, DK)))
v = rng.standard_normal((L, DV))
g = rng.uniform(0.9, 1.0, L)     # per-token decay ("gate"): how much of the old state survives


# ── 1. Recurrent form: what decode does ─────────────────────────────────────────────
def recurrent(q, k, v, g, S=None):
    S = np.zeros((q.shape[1], v.shape[1])) if S is None else S.copy()
    out = np.empty((len(q), v.shape[1]))
    for t in range(len(q)):
        S = g[t] * S + np.outer(k[t], v[t])   # fold token t into the state
        out[t] = q[t] @ S                     # read it with the query
    return out, S


# ── 2. Parallel form: one masked L x L product, quadratic like softmax attention ─────
def parallel(q, k, v, g):
    logg = np.cumsum(np.log(g))
    decay = np.exp(logg[:, None] - logg[None, :])        # prod of g over (s, t]
    mask = np.tril(np.ones((len(q), len(q))))
    A = (q @ k.T) * decay * mask                          # no softmax
    return A @ v


# ── 3. Chunked form: what FLA-style prefill kernels do ──────────────────────────────
def chunked(q, k, v, g, C=64):
    S = np.zeros((q.shape[1], v.shape[1]))
    out = np.empty((len(q), v.shape[1]))
    for c0 in range(0, len(q), C):
        sl = slice(c0, c0 + C)
        qc, kc, vc, gc = q[sl], k[sl], v[sl], g[sl]
        logg = np.cumsum(np.log(gc))
        # contribution of earlier chunks, through the carried state
        inter = (qc * np.exp(logg)[:, None]) @ S
        # contribution inside the chunk: a small masked matmul (tensor-core friendly)
        decay = np.exp(logg[:, None] - logg[None, :]) * np.tril(np.ones((len(qc), len(qc))))
        intra = ((qc @ kc.T) * decay) @ vc
        out[sl] = inter + intra
        # carry the state to the end of the chunk
        S = np.exp(logg[-1]) * S + (kc * np.exp(logg[-1] - logg)[:, None]).T @ vc
    return out, S


o_rec, S_end = recurrent(q, k, v, g)
o_par = parallel(q, k, v, g)
o_chk, S_chk = chunked(q, k, v, g)
print("Three forms of the same layer")
print(f"  max |recurrent - parallel| = {np.abs(o_rec - o_par).max():.2e}")
print(f"  max |recurrent - chunked|  = {np.abs(o_rec - o_chk).max():.2e}")
print(f"  final state equal          = {np.allclose(S_end, S_chk)}")

# ── Memory: a growing KV cache vs a fixed state ─────────────────────────────────────
print("\nPer-sequence memory, one head, FP32")
state_bytes = DK * DV * 4
for n in (64, 256, 1024, 8192, 131072):
    kv_bytes = n * (DK + DV) * 4
    print(f"  {n:>7} tokens: KV cache {kv_bytes / 1024:>9.0f} KiB   state {state_bytes / 1024:>4.0f} KiB")
print(f"  crossover at {state_bytes // ((DK + DV) * 4)} tokens: beyond it the state is smaller")

# ── Prefix caching: a state can't be sliced, so snapshot it at block boundaries ─────
BLOCK = 64
snapshots = {}
S = np.zeros((DK, DV))
for b0 in range(0, L, BLOCK):
    _, S = recurrent(q[b0:b0 + BLOCK], k[b0:b0 + BLOCK], v[b0:b0 + BLOCK], g[b0:b0 + BLOCK], S)
    snapshots[b0 + BLOCK] = S                      # one full state per cached block
hit = 192                                          # a new request shares the first 192 tokens
o_tail, _ = recurrent(q[hit:], k[hit:], v[hit:], g[hit:], snapshots[hit])
print("\nPrefix cache from state snapshots")
print(f"  resume at token {hit} from a snapshot: matches full run = {np.allclose(o_tail, o_rec[hit:])}")
print(f"  each snapshot costs a full state ({state_bytes // 1024} KiB), however few tokens the block added")
print("  a prefix that ends mid-block (say at token 200) has no snapshot and must recompute from 192")

# ── Speculative decoding: rejected tokens are already inside the state ─────────────
_, S_before = recurrent(q[:200], k[:200], v[:200], g[:200])
_, S_after = recurrent(q[200:205], k[200:205], v[200:205], g[200:205], S_before)   # 5 draft tokens
accepted = 2                                       # the target model accepts only 2 of 5
_, S_right = recurrent(q[200:200 + accepted], k[200:200 + accepted], v[200:200 + accepted], g[200:200 + accepted], S_before)
print("\nSpeculative decoding rollback")
print(f"  state after 5 drafts equals state after 2 accepted: {np.allclose(S_after, S_right)}")
print("  with a KV cache you drop the last 3 entries; with a state you must keep S_before (or one state")
print("  per draft position) and replay the accepted tokens")
