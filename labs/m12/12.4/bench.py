"""12.4 Lab: a W4A16 matmul kernel against cuBLAS FP16, from decode (M = 1) to prefill (M = 1024).

First a correctness check (the kernels against a matmul with the dequantized weights), then timings. Shapes are the
linear layers of SmolLM2-1.7B (d = 2048, MLP 8192) and of a Llama-3-8B-sized layer (4096, 14336). Each measurement
cycles through enough copies of the weight to overflow the 2 MB L2, so every call reads its weights from DRAM the way
a real decode step does. Versions are interleaved (the laptop GPU's clock drifts with power), and the script waits for
the GPU to cool below 60 °C before each shape (laptop GPUs lower their clocks when hot).

    python labs/m12/12.4/bench.py           # needs an NVIDIA GPU and Triton; about 2 minutes, most of it autotuning
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from quant import cool_down, gpu_temp  # noqa: E402
from w4a16 import QLinear  # noqa: E402

SHAPES = {                         # name: (N, K) of W [N, K]
    "1.7B qkv": (6144, 2048),
    "1.7B o": (2048, 2048),
    "1.7B gate_up": (16384, 2048),
    "1.7B down": (2048, 8192),
    "8B gate_up": (28672, 4096),
    "8B down": (4096, 14336),
}
MS = [1, 16, 64, 256, 1024]


def timeit(fn, copies, reps=30):
    for c in copies[:3]:
        fn(c)                                              # warm up (and autotune)
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for i in range(reps):
        fn(copies[i % len(copies)])
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / reps * 1e3                # microseconds


def check():
    torch.manual_seed(0)
    W = torch.randn(1024, 2048, device="cuda", dtype=torch.float16) * 0.02
    for fmt in ("int4", "fp8"):
        q = QLinear(W, fmt)
        for M in (1, 33, 300):
            A = torch.randn(M, 2048, device="cuda", dtype=torch.float16)
            ref = A.float() @ q.dequant().float().T
            err = ((A @ q).float() - ref).abs().max() / ref.abs().max()
            assert err < 2e-3, (fmt, M, err.item())
    print("correctness: both kernels match a matmul with the dequantized weights\n"
          "             (max error < 0.2% of max |C|)\n")


def main():
    print(f"{torch.cuda.get_device_name()}, GPU at {gpu_temp()} °C\n")
    check()
    print(f"{'':<18}{'µs per call':^27}{'vs FP16':^14}{'W4':>6}")
    print(f"{'layer':<13}{'M':>5}{'FP16':>9}{'W4A16':>9}{'W8A16':>9}{'W4':>7}{'W8':>7}{'GB/s':>6}")
    for name, (N, K) in SHAPES.items():
        cool_down()
        n_copies = max(2, int(48e6 // (N * K * 2 / 4)))     # >= 48 MB of INT4 weights in rotation
        W = [torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02 for _ in range(min(n_copies, 4))]
        fp16 = [w.T.contiguous() for w in W] * (n_copies // len(W) + 1)       # x @ W layout, [K, N]
        int4 = [QLinear(w, "int4") for w in W] * (n_copies // len(W) + 1)
        fp8 = [QLinear(w, "fp8") for w in W] * (n_copies // len(W) + 1)
        # the rotation reuses 4 distinct weights; at these sizes 4 copies already exceed L2 several times over
        for M in MS:
            A = torch.randn(M, K, device="cuda", dtype=torch.float16)
            t16, t4, t8 = [], [], []
            for _ in range(3):                             # interleave versions
                t16.append(timeit(lambda w: A @ w, fp16))
                t4.append(timeit(lambda w: A @ w, int4))
                t8.append(timeit(lambda w: A @ w, fp8))
            a, b, c = min(t16), min(t4), min(t8)
            gbs = int4[0].nbytes / (b * 1e-6) / 1e9
            print(f"{name:<13}{M:>5}{a:>9.1f}{b:>9.1f}{c:>9.1f}{a / b:>6.2f}×{a / c:>6.2f}×{gbs:>6.0f}")
        print()
        del W, fp16, int4, fp8
        torch.cuda.empty_cache()
    print(f"GPU at {gpu_temp()} °C at the end")


if __name__ == "__main__":
    main()
