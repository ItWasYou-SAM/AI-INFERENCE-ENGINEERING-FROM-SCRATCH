"""Lab 9.4 — Variable-length batches (cu_seqlens)

Part 1 (CPU, NumPy): pack sequences of different lengths end to end, describe the packing with cu_seqlens,
and run causal attention on the packed tensor; it must match attention on each sequence alone.

Part 2 (GPU, PyTorch, optional): a prefill batch of 16 sequences with very different lengths, three ways:

  padded     pad every sequence to the longest, one SDPA call on [16, heads, T_max, d]
  per-seq    one SDPA call per sequence
  varlen     one call on the packed [total_tokens, heads, d] tensor with cu_seqlens
             (torch.nn.attention.varlen.varlen_attn, FlashAttention's varlen kernel)

Run:  python varlen.py          (part 2 is skipped without a CUDA GPU)
"""
import numpy as np


def cu_seqlens(lengths):
    """Offsets of each sequence in the packed tensor: [0, L0, L0+L1, ...]."""
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)


def attn(q, k, v):
    T, d = q.shape
    s = q @ k.T / np.sqrt(d)
    s = np.where(np.tri(T, dtype=bool), s, -np.inf)
    p = np.exp(s - s.max(1, keepdims=True))
    return (p / p.sum(1, keepdims=True)) @ v


def varlen_attn_np(q, k, v, cu):
    """Causal attention on a packed batch: each sequence attends only within [cu[i], cu[i+1])."""
    out = np.empty_like(q)
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        out[a:b] = attn(q[a:b], k[a:b], v[a:b])
    return out


def part1():
    rng = np.random.default_rng(0)
    lengths = [5, 12, 3, 9]
    cu = cu_seqlens(lengths)
    d = 16
    seqs = [[rng.standard_normal((L, d)) for _ in range(3)] for L in lengths]
    q, k, v = (np.concatenate([s[j] for s in seqs]) for j in range(3))
    out = varlen_attn_np(q, k, v, cu)
    err = max(np.abs(out[cu[i]:cu[i + 1]] - attn(*seqs[i])).max() for i in range(len(lengths)))
    print(f"Part 1: lengths {lengths} -> cu_seqlens {cu.tolist()}, packed tensor {q.shape}")
    print(f"  max |packed - per sequence| = {err:.0e}")
    print(f"  padded to the longest it would be {len(lengths)} x {max(lengths)} = {len(lengths) * max(lengths)} rows "
          f"for {sum(lengths)} real tokens ({100 * (1 - sum(lengths) / (len(lengths) * max(lengths))):.0f}% padding)")


def part2():
    import torch
    import torch.nn.functional as F
    from torch.nn.attention.varlen import varlen_attn

    if not torch.cuda.is_available():
        print("\nPart 2 needs a CUDA GPU; skipped.")
        return
    H, D = 32, 128
    rng = np.random.default_rng(1)
    lengths = np.clip(rng.lognormal(6.3, 1.0, 16), 32, 4096).astype(int)
    lengths = (lengths // 8 * 8).tolist()
    T_max, total = max(lengths), sum(lengths)
    print(f"\nPart 2: 16 sequences, {H} heads x {D}, FP16, causal; lengths {sorted(lengths)}")
    print(f"  real tokens {total:,}; padded to {T_max} each: {16 * T_max:,} rows ({100 * (1 - total / (16 * T_max)):.0f}% padding)")
    torch.manual_seed(0)
    q, k, v = (torch.randn(total, H, D, device="cuda", dtype=torch.float16) for _ in range(3))
    cu = torch.tensor(cu_seqlens(lengths), device="cuda", dtype=torch.int32)

    def padded():
        def pad(x):
            out = x.new_zeros(16, T_max, H, D)
            for i, L in enumerate(lengths):
                out[i, :L] = x[cu[i]:cu[i] + L]
            return out.transpose(1, 2)                    # [16, H, T_max, D]
        return F.scaled_dot_product_attention(pad(q), pad(k), pad(v), is_causal=True)

    def per_seq():
        return [F.scaled_dot_product_attention(*(x[cu[i]:cu[i] + L].transpose(0, 1)[None] for x in (q, k, v)), is_causal=True)
                for i, L in enumerate(lengths)]

    def packed():
        return varlen_attn(q, k, v, cu, cu, T_max, T_max, window_size=(-1, 0))   # (-1, 0): causal

    # correctness: varlen vs per-sequence, on every token
    ref = torch.cat([o[0].transpose(0, 1) for o in per_seq()])
    err = (packed().float() - ref.float()).abs().max().item()

    def ms(fn, reps=20):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t = []
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); b.record(); torch.cuda.synchronize()
            t.append(a.elapsed_time(b))
        return sorted(t)[reps // 2]

    useful = sum(4 * H * L * L * D / 2 for L in lengths)  # causal FLOPs on real tokens only
    print(f"  max |varlen - per sequence| = {err:.1e}")
    print(f"  {'version':<38} {'ms':>8} {'useful TFLOP/s':>15}")
    for name, fn in (("padded (pad + SDPA)", padded), ("padded, SDPA only (inputs pre-padded)", None),
                     ("per sequence (16 SDPA calls)", per_seq), ("varlen (packed, cu_seqlens)", packed)):
        if fn is None:                                     # time attention alone on already padded inputs
            pq, pk, pv = (torch.zeros(16, H, T_max, D, device="cuda", dtype=torch.float16) for _ in range(3))
            fn = lambda: F.scaled_dot_product_attention(pq, pk, pv, is_causal=True)
        t = ms(fn)
        print(f"  {name:<38} {t:8.2f} {useful / t / 1e9:15.2f}")


if __name__ == "__main__":
    part1()
    part2()
