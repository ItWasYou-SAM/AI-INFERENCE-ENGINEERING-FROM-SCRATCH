"""Lab 8.5, part 2 — FlashAttention on the GPU, through PyTorch (needs a CUDA GPU)

Causal self-attention for one sequence of T tokens, 32 heads x head_dim 128, FP16, with three of
PyTorch's scaled_dot_product_attention backends:

  math        standard attention in separate ops: S = QK^T, softmax, PV (the T x T matrix exists)
  efficient   memory-efficient attention (xFormers' kernel): tiled, online softmax
  flash       FlashAttention-2

For each: time per call, TFLOP/s on the useful (causal) half of the work, and the extra GPU
memory the call needed on top of Q, K, V and the output.

Run:  python flash_bench.py
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

H, D = 32, 128
BACKENDS = [("math", SDPBackend.MATH), ("efficient", SDPBackend.EFFICIENT_ATTENTION), ("flash", SDPBackend.FLASH_ATTENTION)]


def bench(fn, reps):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return sorted(times)[len(times) // 2]


def main():
    print(f"GPU: {torch.cuda.get_device_name()}, PyTorch {torch.__version__}")
    print(f"causal attention, 1 sequence, {H} heads x {D}, FP16\n")
    print(f"  {'T':>6} {'backend':<10} {'ms':>9} {'TFLOP/s':>8} {'extra memory':>13}")
    ref = {}
    for T in (1024, 2048, 4096, 8192, 16384, 32768):
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, H, T, D, device="cuda", dtype=torch.float16) for _ in range(3))
        flop = 4 * H * T * T * D / 2                      # QK^T and PV, causal half
        for name, backend in BACKENDS:
            try:
                with sdpa_kernel([backend]):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    torch.cuda.synchronize()
                    extra = torch.cuda.max_memory_allocated() - base - o.numel() * 2
                    if name == "math":
                        ref[T] = o.float()
                    err = (o.float() - ref[T]).abs().max().item() if T in ref and name != "math" else None
                    del o
                    ms = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), 5 if T >= 8192 else 20)
                tail = f"   max |o - math| {err:.1e}" if err is not None else ""
                print(f"  {T:>6} {name:<10} {ms:>9.2f} {flop / ms / 1e9:>8.2f} {extra / 1e6:>10.0f} MB{tail}")
            except torch.OutOfMemoryError:
                print(f"  {T:>6} {name:<10} {'out of memory':>31}")
            torch.cuda.empty_cache()
        ref.pop(T, None)
        del q, k, v
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
