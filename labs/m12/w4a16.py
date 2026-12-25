"""Weight-only quantized matmul kernels in Triton: W4A16 (INT4 weights, groups of 128) and W8A16 (FP8 E4M3 weights).

C[M, N] = A[M, K] @ W[N, K]^T, with A in FP16 and W stored in 4 or 8 bits. Each kernel loads the packed weights,
turns them back into FP16 in registers, and feeds the tensor cores with ordinary FP16 MMAs. The weights cross the
memory bus in 4 or 8 bits; only the math is FP16. That is the whole trick, and it is why weight-only quantization
speeds up decode (memory-bound) but not prefill (compute-bound): 12.4.

Layouts (K-major, so one tile row of the kernel is a run of consecutive k):
  INT4: qweight [K // 8, N] int32, eight 4-bit codes per int32 along K (code k % 8 in bits 4*(k % 8) .. +3)
        scales, zeros [K // G, N] fp16: w = (code - zero) * scale
  FP8:  qweight [K, N] uint8 (E4M3 bit patterns), scales [N] fp16: w = e4m3 * scale

QLinear wraps either one so that `x @ QLinear(...)` works wherever a code base writes `x @ W` (the 10.8 mini engine).
"""
import torch
import triton
import triton.language as tl


def _configs():
    out = []
    for bm, bn, bk, sk, w, s in [(16, 64, 128, 1, 4, 3), (16, 64, 128, 2, 4, 3), (16, 64, 128, 4, 4, 3),
                                 (16, 128, 128, 1, 4, 3), (16, 128, 64, 2, 4, 4), (16, 32, 128, 4, 2, 4),
                                 (32, 64, 128, 1, 4, 3), (64, 64, 64, 1, 4, 3), (64, 128, 64, 1, 4, 3),
                                 (128, 128, 64, 1, 8, 3), (128, 64, 64, 1, 4, 3)]:
        out.append(triton.Config({"BM": bm, "BN": bn, "BK": bk, "SPLIT_K": sk}, num_warps=w, num_stages=s))
    return out


def _zero_out(nargs):
    if nargs["SPLIT_K"] > 1:
        nargs["C"].zero_()


# ----------------------------------------------------------------------------------------------------------------------
# W4A16
# ----------------------------------------------------------------------------------------------------------------------
@triton.autotune(configs=_configs(), key=["M_BUCKET", "N", "K"], reset_to_zero=["C"])
@triton.jit
def _w4a16_kernel(A, QW, S, Z, C, M, N, K, M_BUCKET,
                  G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr):
    pid_m, pid_n, pid_k = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_per = K // SPLIT_K
    for k0 in range(pid_k * k_per, (pid_k + 1) * k_per, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(A + rm[:, None] * K + rk[None, :], mask=rm[:, None] < M, other=0.0)
        packed = tl.load(QW + (rk[:, None] // 8) * N + rn[None, :])        # [BK, BN] int32; each loaded 8 times, from L1
        code = (packed >> ((rk[:, None] % 8) * 4)) & 0xF                    # unpack: shift, mask
        g = k0 // G                                                         # BK divides G: one group per tile
        s = tl.load(S + g * N + rn)
        z = tl.load(Z + g * N + rn)
        w = (code.to(tl.float16) - z[None, :]) * s[None, :]                 # dequantize in registers
        acc += tl.dot(a, w)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if SPLIT_K == 1:
        tl.store(C + rm[:, None] * N + rn[None, :], acc.to(C.dtype.element_ty), mask=mask)
    else:
        tl.atomic_add(C + rm[:, None] * N + rn[None, :], acc, mask=mask)


def pack_int4(codes: torch.Tensor) -> torch.Tensor:
    """codes [N, K] in 0..15 -> qweight [K // 8, N] int32."""
    N, K = codes.shape
    c = codes.T.contiguous().view(K // 8, 8, N).to(torch.int32)
    out = torch.zeros(K // 8, N, dtype=torch.int32, device=codes.device)
    for i in range(8):
        out |= c[:, i, :] << (4 * i)
    return out


def quantize_int4(W: torch.Tensor, group=128, scales=None, zeros=None):
    """W [N, K] -> (qweight, scales, zeros) with round-to-nearest, or, given GPTQ's per-group scales and zeros
    ([N, K // G]) and its already-rounded W, recover the exact codes GPTQ chose."""
    N, K = W.shape
    Wg = W.float().view(N, K // group, group)
    if scales is None:
        lo, hi = Wg.amin(-1).clamp(max=0), Wg.amax(-1).clamp(min=0)
        scales = ((hi - lo) / 15).clamp(min=1e-8)
        zeros = torch.round(-lo / scales)
    codes = torch.clamp(torch.round(Wg / scales[..., None]) + zeros[..., None], 0, 15).view(N, K)
    return pack_int4(codes.to(torch.uint8)), scales.T.contiguous().half(), zeros.T.contiguous().half()


def dequant_int4(qw, s, z, group=128):
    K8, N = qw.shape
    shifts = torch.arange(8, device=qw.device, dtype=torch.int32) * 4
    codes = ((qw[:, None, :] >> shifts[None, :, None]) & 0xF).view(K8 * 8, N).float()
    g = torch.arange(K8 * 8, device=qw.device) // group
    return ((codes - z[g].float()) * s[g].float()).T.half()                # [N, K]


# ----------------------------------------------------------------------------------------------------------------------
# W8A16 with FP8 E4M3 weights. sm_86 has no FP8 conversion instruction, so the kernel converts with bit operations:
# E4M3 and FP16 both store sign | exponent | mantissa, so moving E4M3's 7 magnitude bits up into FP16's position gives
# 2^(e - 15) * 1.m instead of 2^(e - 7) * 1.m; multiplying by 2^8 (folded into the scale) fixes the bias. Subnormals
# come out right too. That is what vLLM's Marlin FP8 path does on Ampere.
# ----------------------------------------------------------------------------------------------------------------------
@triton.autotune(configs=_configs(), key=["M_BUCKET", "N", "K"], reset_to_zero=["C"])
@triton.jit
def _w8a16_kernel(A, QW, S, C, M, N, K, M_BUCKET,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr):
    pid_m, pid_n, pid_k = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_per = K // SPLIT_K
    for k0 in range(pid_k * k_per, (pid_k + 1) * k_per, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(A + rm[:, None] * K + rk[None, :], mask=rm[:, None] < M, other=0.0)
        b = tl.load(QW + rk[:, None] * N + rn[None, :]).to(tl.int16)        # [BK, BN] E4M3 bytes
        bits = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
        w = bits.to(tl.float16, bitcast=True)
        acc += tl.dot(a, w)
    acc = acc * tl.load(S + rn)[None, :].to(tl.float32)                     # per-channel scale (times 256), once
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if SPLIT_K == 1:
        tl.store(C + rm[:, None] * N + rn[None, :], acc.to(C.dtype.element_ty), mask=mask)
    else:
        tl.atomic_add(C + rm[:, None] * N + rn[None, :], acc, mask=mask)


def quantize_fp8(W: torch.Tensor):
    """W [N, K] -> (qweight [K, N] uint8, scales [N] fp16 already multiplied by 256 for the kernel's bias fix)."""
    s = W.float().abs().amax(1).clamp(min=1e-12) / 448
    q = (W.float() / s[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).T.contiguous(), (s * 256).half()


def dequant_fp8(qw, s):
    return (qw.T.contiguous().view(torch.float8_e4m3fn).float() * (s.float() / 256)[:, None]).half()


# ----------------------------------------------------------------------------------------------------------------------
def _bucket(M):
    return 1 if M <= 16 else 64 if M <= 64 else 256 if M <= 256 else 1024


def _launch(kernel, A, N, K, *args, **kw):
    shape = A.shape
    A = A.reshape(-1, K).contiguous()
    M = A.shape[0]
    C = torch.empty(M, N, device=A.device, dtype=torch.float32)            # fp32: split-K adds into it

    def grid(meta):
        return (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]), meta["SPLIT_K"])
    kernel[grid](A, *args, C, M, N, K, _bucket(M), **kw)
    return C.to(torch.float16).view(*shape[:-1], N)


def w4a16(A, qw, s, z, group=128):
    return _launch(_w4a16_kernel, A, qw.shape[1], qw.shape[0] * 8, qw, s, z, G=group)


def w8a16(A, qw, s):
    return _launch(_w8a16_kernel, A, qw.shape[1], qw.shape[0], qw, s)


class QLinear:
    """A quantized weight that behaves like the [in, out] matrix W in `x @ W`."""

    def __init__(self, W_out_in: torch.Tensor, fmt: str, group=128, scales=None, zeros=None):
        self.fmt, self.group = fmt, group
        self.N, self.K = W_out_in.shape
        if fmt == "int4":
            self.qw, self.s, self.z = quantize_int4(W_out_in, group, scales, zeros)
            self.nbytes = self.qw.numel() * 4 + self.s.numel() * 2 + self.z.numel() * 2
        elif fmt == "fp8":
            self.qw, self.s = quantize_fp8(W_out_in)
            self.nbytes = self.qw.numel() + self.s.numel() * 2
        else:
            raise ValueError(fmt)

    def __rmatmul__(self, x):
        if self.fmt == "int4":
            return w4a16(x, self.qw, self.s, self.z, self.group)
        return w8a16(x, self.qw, self.s)

    def dequant(self):
        return dequant_int4(self.qw, self.s, self.z, self.group) if self.fmt == "int4" else dequant_fp8(self.qw, self.s)
