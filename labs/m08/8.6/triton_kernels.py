"""Lab 8.6 — Triton for kernel authors (needs a CUDA GPU; Triton ships with PyTorch)

Four kernels, each checked against PyTorch and timed with triton.testing.do_bench (median):

  softmax          one program per row; the block size is the row length rounded up to a power of 2
  add + RMSNorm    the fused kernel from 8.1, in Triton
  matmul           FP16 GEMM with tl.dot and @triton.autotune, against cuBLAS (torch.matmul)
  attention        causal FlashAttention forward (8.5) against PyTorch's FlashAttention-2 backend

Run:  python triton_kernels.py
"""
import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")     # keep Triton 3.9's default (fused multiply-add) and its warning quiet
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.attention import SDPBackend, sdpa_kernel

DEV = "cuda"


def ms(fn):
    return triton.testing.do_bench(fn, return_mode="median")


def peak_gbs():
    p = torch.cuda.get_device_properties(0)
    # memory_clock_rate (kHz) and memory_bus_width (bits) where PyTorch exposes them; else the 8.1 figure
    clk, bus = getattr(p, "memory_clock_rate", 0), getattr(p, "memory_bus_width", 0)
    return 2 * clk * 1e3 * bus / 8 / 1e9 if clk and bus else 168.0


# ---- 1. softmax -----------------------------------------------------------------------------------
@triton.jit
def softmax_kernel(x_ptr, y_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)                      # BLOCK >= n_cols; the tail is masked
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=-float("inf")).to(tl.float32)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    tl.store(y_ptr + row * n_cols + cols, (e / tl.sum(e, axis=0)).to(tl.float16), mask=mask)


def softmax(x):
    rows, cols = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(cols)
    warps = 4 if block <= 2048 else 8 if block <= 8192 else 16      # more warps for longer rows
    softmax_kernel[(rows,)](x, y, cols, BLOCK=block, num_warps=warps)
    return y


# ---- 2. fused add + RMSNorm -----------------------------------------------------------------------
@triton.jit
def add_rmsnorm_kernel(x_ptr, h_ptr, w_ptr, y_ptr, n, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n
    off = row * n + cols
    x = tl.load(x_ptr + off, mask=mask, other=0.0) + tl.load(h_ptr + off, mask=mask, other=0.0)   # FP16 add
    tl.store(x_ptr + off, x, mask=mask)                                                           # residual stream
    xf = x.to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xf * xf, axis=0) / n + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + off, (xf * inv * w).to(tl.float16), mask=mask)


def add_rmsnorm(x, h, w, eps=1e-6):
    y = torch.empty_like(x)
    add_rmsnorm_kernel[(x.shape[0],)](x, h, w, y, x.shape[1], eps, BLOCK=triton.next_power_of_2(x.shape[1]), num_warps=8)
    return y


# ---- 3. matmul ------------------------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 64, "BK": 32}, num_warps=4, num_stages=4),
        triton.Config({"BM": 64, "BN": 128, "BK": 32}, num_warps=4, num_stages=4),
        triton.Config({"BM": 128, "BN": 256, "BK": 32}, num_warps=8, num_stages=3),
        triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4, num_stages=5),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = a_ptr + rm[:, None] * K + rk[None, :]        # a BM x BK tile of A
    b = b_ptr + rk[:, None] * N + rn[None, :]        # a BK x BN tile of B
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):                        # assumes M, N, K are multiples of the tiles
        acc += tl.dot(tl.load(a), tl.load(b))        # tensor cores; staging in shared memory is Triton's job
        a += BK
        b += BK * N
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


def matmul(a, b):
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=DEV, dtype=torch.float16)
    matmul_kernel[lambda meta: (M // meta["BM"], N // meta["BN"])](a, b, c, M, N, K)
    return c


# ---- 4. causal FlashAttention forward -------------------------------------------------------------
@triton.jit
def _attn_inner(acc, l_i, m_i, q, k_ptr, v_ptr, offs_m, offs_n, offs_d, lo, hi, qk_scale,
                HD: tl.constexpr, BLOCK_N: tl.constexpr, MASK: tl.constexpr):
    for start in range(lo, hi, BLOCK_N):
        cols = start + offs_n
        k = tl.load(k_ptr + cols[None, :] * HD + offs_d[:, None])          # HD x BLOCK_N (K transposed)
        s = tl.dot(q, k) * qk_scale                                        # scores, in log2 units
        if MASK:                                                           # only the diagonal blocks
            s = tl.where(offs_m[:, None] >= cols[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)                                  # rescale what came before
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(v_ptr + cols[:, None] * HD + offs_d[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new
    return acc, l_i, m_i


@triton.jit
def attn_kernel(q_ptr, k_ptr, v_ptr, o_ptr, T, sm_scale, HD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m, bh = tl.program_id(0), tl.program_id(1)                       # a block of queries of one head
    base = bh.to(tl.int64) * T * HD
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HD)
    q = tl.load(q_ptr + base + offs_m[:, None] * HD + offs_d[None, :])     # stays on chip for the whole loop
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HD], tl.float32)
    qk_scale = sm_scale * 1.4426950408889634                               # exp(x) = exp2(x * log2 e)
    diag = start_m * BLOCK_M
    acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, k_ptr + base, v_ptr + base, offs_m, offs_n, offs_d,
                                0, diag, qk_scale, HD, BLOCK_N, False)     # keys fully before the block: no mask
    acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, k_ptr + base, v_ptr + base, offs_m, offs_n, offs_d,
                                diag, diag + BLOCK_M, qk_scale, HD, BLOCK_N, True)
    tl.store(o_ptr + base + offs_m[:, None] * HD + offs_d[None, :], (acc / l_i[:, None]).to(tl.float16))


def attention(q, k, v, block_m=64, block_n=64, warps=4, stages=2):
    B, H, T, hd = q.shape
    o = torch.empty_like(q)
    attn_kernel[(T // block_m, B * H)](q, k, v, o, T, hd ** -0.5, HD=hd, BLOCK_M=block_m, BLOCK_N=block_n,
                                       num_warps=warps, num_stages=stages)
    return o


def main():
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name()}, PyTorch {torch.__version__}, Triton {triton.__version__}")
    peak = peak_gbs()

    print("\n1. softmax, 4096 rows, FP16 (GB/s counts reading and writing the matrix once)")
    for cols in (1024, 4096, 10000):
        x = torch.randn(4096, cols, device=DEV, dtype=torch.float16)
        err = (softmax(x).float() - torch.softmax(x.float(), dim=1)).abs().max().item()
        nbytes = 2 * x.numel() * 2
        tt, tp = ms(lambda: softmax(x)), ms(lambda: torch.softmax(x, dim=1))
        print(f"  cols {cols:>5} (BLOCK {triton.next_power_of_2(cols):>5}): triton {tt * 1e3:7.1f} us {nbytes / tt / 1e6:6.1f} GB/s"
              f"  | torch {tp * 1e3:7.1f} us {nbytes / tp / 1e6:6.1f} GB/s  | max error {err:.1e}")

    print("\n2. add + RMSNorm, 4096 x 4096, FP16 (GB/s counts the minimum traffic: read x, h; write x, y)")
    x0 = torch.randn(4096, 4096, device=DEV, dtype=torch.float16)
    h = torch.randn_like(x0) * 0.5
    w = 1 + 0.2 * (torch.rand(4096, device=DEV, dtype=torch.float16) * 2 - 1)
    x1, x2 = x0.clone(), x0.clone()
    y1 = add_rmsnorm(x1, h, w)
    x2 += h
    y2 = F.rms_norm(x2, (4096,), w, 1e-6)
    err = max((y1.float() - y2.float()).abs().max().item(), (x1.float() - x2.float()).abs().max().item())
    nbytes = 4 * x0.numel() * 2

    def eager():
        x2.add_(h)
        return F.rms_norm(x2, (4096,), w, 1e-6)

    tt, te = ms(lambda: add_rmsnorm(x1, h, w)), ms(eager)
    print(f"  triton, fused          {tt * 1e3:7.1f} us  {nbytes / tt / 1e6:6.1f} GB/s ({100 * nbytes / tt / 1e6 / peak:.0f}% of peak)")
    print(f"  torch, add + rms_norm  {te * 1e3:7.1f} us  {nbytes / te / 1e6:6.1f} GB/s  (two kernels; max |difference| {err:.1e})")

    print("\n3. matmul, FP16 in, FP32 accumulate, FP16 out")
    for n in (1024, 2048, 4096):
        a = torch.randn(n, n, device=DEV, dtype=torch.float16) / n ** 0.25
        b = torch.randn(n, n, device=DEV, dtype=torch.float16) / n ** 0.25
        err = (matmul(a, b).float() - (a.float() @ b.float())).abs().max().item()
        tt, tc = ms(lambda: matmul(a, b)), ms(lambda: a @ b)
        f = 2 * n ** 3
        cfg = matmul_kernel.best_config
        print(f"  {n:>4}^3: triton {f / tt / 1e9:6.2f} TFLOP/s  | cuBLAS {f / tc / 1e9:6.2f} TFLOP/s  | {100 * tc / tt:3.0f}% of cuBLAS"
              f"  | best tile {cfg.kwargs['BM']}x{cfg.kwargs['BN']}x{cfg.kwargs['BK']}, {cfg.num_warps} warps, {cfg.num_stages} stages | max error {err:.1e}")

    print("\n4. causal attention, 1 sequence, 32 heads x 128, FP16")
    for T in (1024, 4096, 8192):
        q, k, v = (torch.randn(1, 32, T, 128, device=DEV, dtype=torch.float16) for _ in range(3))
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            tf = ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
        err = (attention(q, k, v).float() - ref.float()).abs().max().item()
        best = min(((bm, bn, nw, ns) for bm, bn in ((64, 64), (128, 64), (64, 32), (128, 32)) for nw in (4, 8) for ns in (1, 2)),
                   key=lambda c: _try(lambda: attention(q, k, v, *c)))
        tt = ms(lambda: attention(q, k, v, *best))
        f = 4 * 32 * T * T * 128 / 2
        print(f"  T {T:>5}: triton {f / tt / 1e9:6.2f} TFLOP/s ({tt:6.2f} ms) | FlashAttention-2 {f / tf / 1e9:6.2f} TFLOP/s ({tf:6.2f} ms)"
              f" | {100 * tf / tt:3.0f}% of it | best BLOCK_M {best[0]}, BLOCK_N {best[1]}, {best[2]} warps, {best[3]} stages | max error {err:.1e}")


def _try(fn):
    """Time a config; a config that needs more shared memory than the GPU has counts as infinitely slow."""
    try:
        return ms(fn)
    except Exception:            # triton.runtime.errors.OutOfResources
        return float("inf")


if __name__ == "__main__":
    main()
