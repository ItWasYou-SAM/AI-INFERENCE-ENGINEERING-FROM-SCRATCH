"""Lab 8.7 — torch.compile and CUDA Graphs (needs a CUDA GPU)

The GPT stack from lab 7.4 (6 layers, FP16), at its own size (d = 1024) and at d = 256, where the
GPU work per step is tiny. Ways to run a step:

  eager                     PyTorch as written: a Python call, and at least one kernel launch, per op
  compile                   torch.compile: Inductor fuses element-wise ops into generated Triton kernels
  compile + graphs, args    mode="reduce-overhead" with the KV caches as plain tensors passed in, as 7.4
                            did: the step writes into them, Inductor will not graph a step that mutates
                            its inputs, and says so only in a log line
  compile + graphs          mode="reduce-overhead" with the caches registered as module buffers: replayed
                            as a CUDA Graph
  eager + graph             the eager model captured by hand with torch.cuda.CUDAGraph

Prints step time, kernels per step, and how long torch.compile's first call took.

Run:  python compile_graphs.py
"""
import importlib.util
import os
import pathlib
import time

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")    # so "1st call" is a cold compile every run
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

spec = importlib.util.spec_from_file_location("block74", pathlib.Path(__file__).parents[2] / "m07" / "7.4" / "profile_block.py")
b74 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b74)                      # Block and Model from lab 7.4; they read b74.D and b74.HEADS
LAYERS, CTX = b74.LAYERS, b74.CTX
DEV, DTYPE = "cuda", torch.float16


class Cached(nn.Module):
    """The 7.4 model with its KV caches as registered buffers, so a compiled step may write into them."""

    def __init__(self, d, heads):
        super().__init__()
        self.m = b74.Model()
        for i in range(LAYERS):
            self.register_buffer(f"k{i}", torch.zeros(1, heads, CTX + 8, d // heads))
            self.register_buffer(f"v{i}", torch.zeros(1, heads, CTX + 8, d // heads))

    def caches(self):
        return [(getattr(self, f"k{i}"), getattr(self, f"v{i}")) for i in range(LAYERS)]

    def forward(self, x, pos: int):
        return self.m(x, self.caches(), pos)


def step_ms(fn, steps=50, windows=7):
    """Median wall-clock time of one call, over `windows` windows of `steps` back-to-back calls."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    w = []
    for _ in range(windows):
        t = time.perf_counter()
        for _ in range(steps):
            fn()
        torch.cuda.synchronize()
        w.append((time.perf_counter() - t) / steps * 1e3)
    return sorted(w)[windows // 2]


def kernels_per_call(fn):
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    return sum(e.count for e in p.key_averages() if e.device_type.name == "CUDA" and "Memcpy" not in e.key and "Memset" not in e.key)


def compiled(fn, mode):
    torch._dynamo.reset()
    cf = torch.compile(fn, mode=mode)
    return cf


@torch.no_grad()
def run(d, heads, name, tokens):
    b74.D, b74.HEADS = d, heads
    torch.manual_seed(0)
    model = Cached(d, heads).to(DEV, DTYPE).eval()
    x = torch.randn(1, tokens, d, device=DEV, dtype=DTYPE)
    pos = CTX - 1 if tokens == 1 else 0
    ref = model(x, pos).float()
    rows = [("eager", lambda: model(x, pos), None)]

    for label, mode, as_args in (("compile", "default", False), ("compile + graphs, args", "reduce-overhead", True),
                                 ("compile + graphs", "reduce-overhead", False)):
        if as_args:                                # the same step, with the caches as plain tensors passed in (as in 7.4)
            caches = [(k.clone(), v.clone()) for k, v in model.caches()]
            cm = compiled(model.m, mode)
            call = lambda cm=cm, caches=caches: cm(x, caches, pos)
        else:
            cm = compiled(model, mode)
            call = lambda cm=cm: cm(x, pos)
        t = time.perf_counter()
        call()
        torch.cuda.synchronize()
        rows.append((label, call, time.perf_counter() - t))

    static_x = x.clone()                           # by hand: static input, capture on a side stream, replay
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            model(static_x, pos)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = model(static_x, pos)
    rows.append(("eager + graph", lambda: (g.replay(), static_y)[1], None))

    base = None
    for label, fn, first in rows:
        err = (fn().float() - ref).abs().max().item()
        ms = step_ms(fn, steps=50 if tokens == 1 else 10)
        k = kernels_per_call(fn)
        base = base or ms
        f = f"{first:8.1f} s" if first is not None else f"{'':>10}"
        tag = f"d={d} {name}" if label == "eager" else ""
        print(f"  {tag:<15} {label:<24} {ms:8.2f} {k:8d} {f} {err:12.1e} {base / ms:6.1f}x")
    print()


def main():
    print(f"GPU: {torch.cuda.get_device_name()}, PyTorch {torch.__version__}")
    print(f"GPT stack from lab 7.4: {LAYERS} layers, FP16; decode = 1 token after {CTX}, prefill = {CTX} tokens\n")
    print(f"  {'':<15} {'version':<24} {'ms/step':>8} {'kernels':>8} {'1st call':>10} {'max |y-eager|':>12} {'speedup':>7}")
    run(1024, 16, "decode", 1)
    run(1024, 16, "prefill", CTX)
    run(256, 4, "decode", 1)


if __name__ == "__main__":
    main()
