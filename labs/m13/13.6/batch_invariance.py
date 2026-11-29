"""13.6 Lab: where nondeterminism in LLM inference comes from, and a batch-invariant matmul.

1. Floating-point addition is not associative.
2. Run-to-run: the same matmul on the same batch, repeated. (Usually bitwise identical.)
3. Batch-to-batch: row 0 of x @ W, computed inside batches of different sizes. (Often not identical.)
4. A batch-invariant Triton matmul: one fixed tile configuration, no split-K, so each row's reduction order
   never depends on the batch size. Checked for invariance, and timed against cuBLAS.
5. The effect on a model: greedy decoding of one prompt alone vs inside a batch, with a small random transformer.

    pip install torch triton numpy
    python labs/m13/13.6/batch_invariance.py
Runs parts 1-3 and 5 on the CPU too (with smaller effects); part 4 needs an NVIDIA GPU.
"""
import os
import time

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
import numpy as np
import torch

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# ── 1. Non-associativity ───────────────────────────────────────────────────────────
print("1. Floating-point addition is not associative")
a, b, c = np.float32(1e8), np.float32(-1e8), np.float32(1.0)
print(f"   (1e8 + -1e8) + 1 = {(a + b) + c}    1e8 + (-1e8 + 1) = {a + (b + c)}")
v = np.random.default_rng(0).standard_normal(1 << 16).astype(np.float32)
sums = {float(np.sum(v[p])) for p in (np.random.default_rng(s).permutation(len(v)) for s in range(20))}
print(f"   sum of the same 65,536 floats in 20 different orders: {len(sums)} distinct results")

# ── 2 and 3. Run-to-run vs batch-to-batch ───────────────────────────────────────────
K, N = 4096, 4096
dtype = torch.bfloat16 if dev == "cuda" else torch.float32
W = torch.randn(K, N, device=dev, dtype=dtype) / K ** 0.5
X = torch.randn(2048, K, device=dev, dtype=dtype)

ref = (X[:1] @ W).float()
runs = {((X[:1] @ W).float() - ref).abs().max().item() for _ in range(50)}
print(f"\n2. Run-to-run ({dev}, {dtype}): x[0] @ W repeated 50 times, max difference from the first: {max(runs):.3g}")

print("\n3. Batch-to-batch: row 0 of X[:M] @ W, compared with M = 1")
row0 = {}
for M in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
    out = (X[:M] @ W)[0].float()
    row0[M] = out
    d = (out - ref[0]).abs().max().item()
    print(f"   M = {M:>4}: {'identical' if d == 0 else f'max |diff| = {d:.3g}'}")
groups = len({r.cpu().numpy().tobytes() for r in row0.values()})
print(f"   {groups} different bit patterns for the same row across {len(row0)} batch sizes")

# ── 4. A batch-invariant matmul ────────────────────────────────────────────────────
if dev == "cuda":
    import triton
    import triton.language as tl

    @triton.jit
    def mm_kernel(x, w, y, M, N, K, sxm, sxk, swk, swn, sym, syn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pm, pn = tl.program_id(0), tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):          # always the same K order, whatever M is
            a = tl.load(x + rm[:, None] * sxm + (k0 + rk)[None, :] * sxk, mask=rm[:, None] < M, other=0.0)
            b = tl.load(w + (k0 + rk)[:, None] * swk + rn[None, :] * swn)
            acc += tl.dot(a, b)
        tl.store(y + rm[:, None] * sym + rn[None, :] * syn, acc.to(y.dtype.element_ty), mask=rm[:, None] < M)

    def mm_invariant(x, w, BM=64, BN=64, BK=64):
        M, K = x.shape
        # the kernel masks rows (M) only, so K and N must be whole tiles
        assert K % BK == 0 and w.shape[1] % BN == 0, "mm_invariant needs K % BK == 0 and N % BN == 0"
        y = torch.empty(M, w.shape[1], device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(M, BM), triton.cdiv(w.shape[1], BN))
        mm_kernel[grid](x, w, y, M, w.shape[1], K, *x.stride(), *w.stride(), *y.stride(), BM=BM, BN=BN, BK=BK,
                        num_warps=4, num_stages=3)
        return y

    print("\n4. Batch-invariant Triton matmul (fixed 64x64x64 tiles, no split-K)")
    inv_ref = mm_invariant(X[:1], W)[0].float()
    worst = max((mm_invariant(X[:M], W)[0].float() - inv_ref).abs().max().item() for M in row0)
    print(f"   row 0 across all {len(row0)} batch sizes: max |diff| = {worst:.3g}"
          f" ({'bitwise identical' if worst == 0 else 'NOT invariant'})")
    print(f"   vs cuBLAS at M = 1: max |diff| = {(inv_ref - ref[0]).abs().max().item():.3g}  (a different order, so different bits)")

    def bench(f, reps=50):
        for _ in range(5):
            f()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            f()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / reps * 1e3

    print(f"   {'M':>6}{'cuBLAS':>10}{'invariant':>11}{'slowdown':>10}")
    for M in (1, 16, 128, 1024, 2048):
        tc, ti = bench(lambda: X[:M] @ W), bench(lambda: mm_invariant(X[:M], W))
        print(f"   {M:>6}{tc:>8.3f}ms{ti:>9.3f}ms{ti / tc:>9.2f}x")

# ── 5. Does it change the text? ────────────────────────────────────────────────────
print("\n5. Greedy decoding: one prompt alone vs the same prompt inside a batch of 16")
torch.manual_seed(1)
V, D, L = 8192, 1024, 4
layers = [(torch.randn(D, 4 * D, device=dev, dtype=dtype) / D ** 0.5,
           torch.randn(4 * D, D, device=dev, dtype=dtype) / (4 * D) ** 0.5) for _ in range(L)]
emb = torch.randn(V, D, device=dev, dtype=dtype)
unemb = torch.randn(D, V, device=dev, dtype=dtype) / D ** 0.5


def step(tokens):                           # a context-free stand-in model: MLP blocks on the last token
    h = emb[tokens]
    for w1, w2 in layers:
        h = h + torch.nn.functional.gelu(h @ w1) @ w2
        h = h / h.float().pow(2).mean(-1, keepdim=True).sqrt().to(h.dtype)
    return (h @ unemb).float()


def decode(batch_first_tokens, steps=200):
    toks = batch_first_tokens.clone()
    out = []
    for _ in range(steps):
        logits = step(toks)
        toks = logits.argmax(-1)
        out.append(toks[0].item())
    return out


start = torch.randint(0, V, (16,), device=dev)
alone = decode(start[:1])
batched = decode(start)
first_diff = next((i for i, (p, q) in enumerate(zip(alone, batched)) if p != q), None)
print("   identical for all 200 tokens" if first_diff is None else
      f"   the two outputs diverge at token {first_diff}; "
      f"{sum(p != q for p, q in zip(alone, batched))} of 200 tokens differ")
