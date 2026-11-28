"""Lab 8.5 — FlashAttention: tiling and online softmax (CPU, NumPy)

FlashAttention computes exactly the same output as standard attention without ever storing the
T x T score matrix. This lab writes both in NumPy, checks that they agree, then counts the bytes
each would move to and from GPU memory (HBM) for a real model shape.

  standard   S = Q K^T, P = softmax(S), O = P V: S and P are T x T, written and read back
  flash      for each block of Br queries, stream K and V in blocks of Bc keys, keeping a running
             max m, a running sum l and an unnormalized output in fast memory; rescale them
             whenever the max grows, and divide by l once at the end

Run:  python flash.py
"""
import numpy as np


def standard(q, k, v, causal=True):
    T, d = q.shape
    s = q @ k.T / np.sqrt(d)
    if causal:
        s = np.where(np.tri(T, dtype=bool), s, -np.inf)
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)) @ v


def flash(q, k, v, Br=64, Bc=64, causal=True, trace=None):
    """Tiled attention with online softmax. `trace` (a list) records (block, m, l) for query row 0..."""
    T, d = q.shape
    Tk = k.shape[0]
    o = np.empty_like(q)
    for i0 in range(0, T, Br):
        qi = q[i0 : i0 + Br] / np.sqrt(d)                 # this block of queries stays in fast memory
        rows = np.arange(i0, i0 + len(qi))
        m = np.full(len(qi), -np.inf)                      # running max of each row's scores
        l = np.zeros(len(qi))                              # running sum of exp(score - m)
        acc = np.zeros((len(qi), d))                       # running sum of exp(score - m) * v
        last = min(Tk, i0 + Br) if causal else Tk         # causal: keys after the block's last row are all masked
        for j0 in range(0, last, Bc):
            kj, vj = k[j0 : j0 + Bc], v[j0 : j0 + Bc]
            s = qi @ kj.T                                  # Br x Bc scores: the only score tile that exists
            if causal:
                s = np.where(rows[:, None] >= np.arange(j0, j0 + len(kj))[None, :], s, -np.inf)
            m_new = np.maximum(m, s.max(axis=1))
            scale = np.exp(m - m_new)                      # how much the old max overestimated: shrink old sums
            p = np.exp(s - m_new[:, None])
            l = l * scale + p.sum(axis=1)
            acc = acc * scale[:, None] + p @ vj
            m = m_new
            if trace is not None and i0 == 0:
                trace.append((j0 // Bc, m[0], l[0]))
        o[i0 : i0 + Br] = acc / l[:, None]                 # normalize once, at the end
    return o


def traffic(T, d, H, Br, Bc, bytes_per=2):
    """Bytes moved to/from HBM by each method for one causal attention layer (all heads)."""
    td, tt = T * d, T * T
    std = (td + td) + tt + (tt + tt) + (tt + td) + td      # read Q,K; write S; read S, write P; read P, V; write O
    blocks = T // Br
    kv_reads = sum(min(T, (i + 1) * Br) for i in range(blocks)) * d * 2   # causal: block i reads keys 0..(i+1)Br
    fl = td + kv_reads + td                                # read Q once, K/V per query block, write O once
    return H * std * bytes_per, H * fl * bytes_per


def main():
    rng = np.random.default_rng(0)
    T, d = 1024, 128
    q, k, v = (rng.standard_normal((T, d)) for _ in range(3))
    ref = standard(q, k, v)
    for Br, Bc in [(64, 64), (128, 32), (16, 256)]:
        out = flash(q, k, v, Br, Bc)
        print(f"flash Br={Br:<3} Bc={Bc:<3} vs standard: max |difference| = {np.abs(out - ref).max():.1e}")

    print("\nquery row 0 against its first keys, non-causal, Bc = 4: the running max and sum after each key block")
    trace = []
    q8, k8, v8 = q[:8] * 3, k[:16] * 3, v[:16]             # larger scores, so the max moves
    flash(q8, k8, v8, Br=8, Bc=4, causal=False, trace=trace)
    for blk, m, l in trace:
        print(f"  after block {blk}: m = {m:7.3f}   l = {l:8.4f}")
    s = q8[0] @ k8.T / np.sqrt(d)
    print(f"  true max {s.max():7.3f}, true sum {np.exp(s - s.max()).sum():8.4f}  <- the same, computed in one go")

    H, T, d = 32, 4096, 128
    print(f"\nHBM traffic for one causal attention layer, Llama-2-7B shape (H = {H}, T = {T}, d = {d}, FP16):")
    std, _ = traffic(T, d, H, 64, 64)
    print(f"  standard          : {std / 1e9:5.2f} GB  (the T x T scores and probabilities: {H * T * T * 2 * 4 / 1e9:.2f} GB of it)")
    for Br in (64, 128):
        _, fl = traffic(T, d, H, Br, 64)
        print(f"  flash, Br = {Br:<4}  : {fl / 1e9:5.2f} GB  ({std / fl:.1f}x less; almost all of it K and V, re-read once per query block)")
    print(f"  extra memory: standard {H * T * T * 2 / 1e9:.2f} GB for S; flash none (its tiles live in shared memory and registers)")


if __name__ == "__main__":
    main()
