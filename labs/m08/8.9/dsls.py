"""8.9 Lab: the same kernels in Triton, Helion, cuTile and CuTe DSL.

1. Row softmax (4096 x 4096, FP16) four ways: PyTorch, hand-written Triton, Helion, cuTile.
2. CuTe DSL: an element-wise add, one element per thread vs a (1, 8) layout that gives each thread 16 bytes.

Each kernel is checked against PyTorch and timed (median of CUDA-event timings). Run on any NVIDIA GPU from sm_80 up:

    pip install torch triton helion cuda-tile nvidia-cutlass-dsl
    python labs/m08/8.9/dsls.py
"""
import inspect
import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("HELION_AUTOTUNE_LOG_LEVEL", "0")

import torch
import triton
import triton.language as tl

torch.manual_seed(0)
M, N = 4096, 4096
x = torch.randn(M, N, device="cuda", dtype=torch.float16)
ref = torch.softmax(x.float(), dim=1).half()
BYTES = 2 * x.numel() * x.element_size()          # read x once, write y once


def bench(f, reps=100):
    for _ in range(10):
        f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        f()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return sorted(ts)[len(ts) // 2]


def body_lines(fn) -> int:
    """Lines of kernel code, without the signature, docstring, comments or blank lines."""
    src = inspect.getsource(fn).splitlines()
    start = next(i for i, l in enumerate(src) if l.lstrip().startswith("def ")) + 1
    return sum(1 for l in src[start:] if l.strip() and not l.strip().startswith(("#", '"""')))


# ── Triton: you choose the block, the masks, and the loads ──────────────────────────
@triton.jit
def softmax_triton_kernel(x_ptr, y_ptr, n_cols, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    v = tl.load(x_ptr + row * stride + cols, mask=mask, other=-float("inf")).to(tl.float32)
    v = v - tl.max(v, axis=0)
    e = tl.exp(v)
    y = e / tl.sum(e, axis=0)
    tl.store(y_ptr + row * stride + cols, y.to(tl.float16), mask=mask)


def softmax_triton(x):
    y = torch.empty_like(x)
    softmax_triton_kernel[(x.shape[0],)](x, y, x.shape[1], x.stride(0), BLOCK=triton.next_power_of_2(x.shape[1]),
                                         num_warps=8)
    return y


# ── Helion: PyTorch inside a tile loop; Helion writes the Triton ─────────────────────
import helion
import helion.language as hl


@helion.kernel(config=helion.Config(block_sizes=[1], num_warps=8), ignore_warnings=[helion.exc.FastMathUnused])
def softmax_helion(x: torch.Tensor) -> torch.Tensor:
    n, _ = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        out[tile_n, :] = torch.nn.functional.softmax(x[tile_n, :], dim=1)
    return out


# ── cuTile: tiles as values; the compiler owns threads and memory ────────────────────
import cuda.tile as ct


@ct.kernel
def softmax_tile_kernel(x, y, n_cols: ct.Constant[int]):
    row = ct.bid(0)
    v = ct.load(x, index=(row, 0), shape=(1, n_cols)).astype(ct.float32)
    v = v - ct.max(v, axis=1, keepdims=True)
    e = ct.exp(v)
    ct.store(y, index=(row, 0), tile=(e / ct.sum(e, axis=1, keepdims=True)).astype(ct.float16))


def softmax_tile(x):
    y = torch.empty_like(x)
    ct.launch(torch.cuda.current_stream(), (x.shape[0], 1, 1), softmax_tile_kernel, (x, y, x.shape[1]))
    return y


print(f"1. Row softmax, {M} x {N} FP16 on {torch.cuda.get_device_name()}")
print(f"   {'implementation':<14}{'max err':>10}{'time':>10}{'GB/s':>8}{'kernel lines':>14}")
rows = [
    ("PyTorch", lambda: torch.softmax(x, dim=1), None),
    ("Triton", lambda: softmax_triton(x), softmax_triton_kernel.fn),
    ("Helion", lambda: softmax_helion(x), softmax_helion.fn),
    ("cuTile", lambda: softmax_tile(x), softmax_tile_kernel._pyfunc if hasattr(softmax_tile_kernel, "_pyfunc") else None),
]
for name, f, src in rows:
    err = (f().float() - ref.float()).abs().max().item()
    t = bench(f)
    lines = body_lines(src) if src is not None else "-"
    print(f"   {name:<14}{err:>10.1e}{t:>8.3f}ms{BYTES / t / 1e6:>8.0f}{lines:>14}")

print("\n   The Triton that Helion generated for this kernel:")
code = softmax_helion.bind((x,)).to_triton_code()
start = code.index("@triton.jit")
end = code.index("\ndef ", code.index("\ndef ", start) + 1)
print("   " + "\n   ".join(code[start:end].strip().splitlines()))

# ── CuTe DSL: layouts are the program ─────────────────────────────────────────────────
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack


@cute.kernel
def add_naive_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    m, n = gA.shape
    gC[i // n, i % n] = gA[i // n, i % n] + gB[i // n, i % n]        # one 2-byte element per thread


@cute.jit
def add_naive(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
    m, n = mA.shape
    add_naive_kernel(mA, mB, mC).launch(grid=((m * n) // 256, 1, 1), block=(256, 1, 1))


@cute.kernel
def add_vec_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    m, n = gA.shape[1]                       # mode 1 = which (1, 8) tile; mode 0 = the 8 values inside it
    a = gA[(None, (i // n, i % n))].load()   # 8 FP16 values = one 16-byte load
    b = gB[(None, (i // n, i % n))].load()
    gC[(None, (i // n, i % n))] = a + b


@cute.jit
def add_vec(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
    gA, gB, gC = (cute.zipped_divide(t, (1, 8)) for t in (mA, mB, mC))
    add_vec_kernel(gA, gB, gC).launch(grid=(cute.size(gC, mode=[1]) // 256, 1, 1), block=(256, 1, 1))


a, b = torch.randn(M, N, device="cuda", dtype=torch.float16), torch.randn(M, N, device="cuda", dtype=torch.float16)
c = torch.empty_like(a)
A, B, C = (from_dlpack(t, assumed_align=16) for t in (a, b, c))
print(f"\n2. CuTe DSL element-wise add, {M} x {N} FP16 (3 x {a.numel() * 2 / 1e6:.0f} MB moved)")
for name, fn in (("1 element / thread", add_naive), ("(1, 8) tile / thread", add_vec)):
    k = cute.compile(fn, A, B, C)
    c.zero_()
    k(A, B, C)
    ok = torch.equal(c, a + b)
    t = bench(lambda: k(A, B, C))
    print(f"   {name:<22} correct={ok}  {t:.3f} ms  {3 * a.numel() * 2 / t / 1e6:.0f} GB/s")
t = bench(lambda: torch.add(a, b, out=c))
print(f"   {'torch.add':<22}               {t:.3f} ms  {3 * a.numel() * 2 / t / 1e6:.0f} GB/s")
