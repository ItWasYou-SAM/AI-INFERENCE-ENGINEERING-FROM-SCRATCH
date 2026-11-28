"""12.7 Lab: microscaling formats, emulated bit-exactly in NumPy.

Formats: per-tensor INT8 and FP8 (E4M3), MXFP8 (E4M3 + E8M0 scale per 32), per-tensor FP4 (E2M1),
MXFP4 (E2M1 + E8M0 scale per 32), NVFP4 (E2M1 + E4M3 scale per 16 + an FP32 tensor scale).

Error is reported as signal-to-quantization-noise ratio (SQNR, dB; higher is better) on two tensors:
weight-like (Gaussian) and activation-like (heavy-tailed, with a few outlier channels).

    pip install numpy
    python labs/m12/12.7/microscaling.py
"""
import numpy as np

rng = np.random.default_rng(0)


def fp_values(exp_bits: int, man_bits: int, bias: int, max_val: float) -> np.ndarray:
    """All non-negative finite values of a small float format (with subnormals), up to max_val."""
    vals = {0.0}
    for e in range(2 ** exp_bits):
        for m in range(2 ** man_bits):
            if e == 0:
                v = (m / 2 ** man_bits) * 2.0 ** (1 - bias)
            else:
                v = (1 + m / 2 ** man_bits) * 2.0 ** (e - bias)
            if v <= max_val:
                vals.add(v)
    return np.array(sorted(vals))


E2M1 = fp_values(2, 1, 1, 6.0)      # 0, 0.5, 1, 1.5, 2, 3, 4, 6
E4M3 = fp_values(4, 3, 7, 448.0)    # OCP FP8 E4M3: max 448, no infinities


def round_to(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Round |x| to the nearest grid value (ties to the lower one; real hardware ties to even), saturating at the top."""
    a = np.minimum(np.abs(x), grid[-1])
    i = np.clip(np.searchsorted(grid, a), 1, len(grid) - 1)
    lo, hi = grid[i - 1], grid[i]
    return np.sign(x) * np.where(a - lo <= hi - a, lo, hi)


def per_tensor(x, grid):
    s = np.abs(x).max() / grid[-1]
    return round_to(x / s, grid) * s


def int8(x):
    s = np.abs(x).max() / 127
    return np.clip(np.round(x / s), -127, 127) * s


def mx(x, grid, emax_elem, block=32, ceil=False):
    """OCP MX: one power-of-two (E8M0) scale per block.
    floor: the spec's rule, from the block max's exponent (the max can land above the format's top value and clip).
    ceil:  round the scale up so the block max always fits (no clipping, but the top of the grid goes partly unused)."""
    b = x.reshape(-1, block)
    amax = np.maximum(np.abs(b).max(1, keepdims=True), 1e-30)
    if ceil:
        shared_exp = np.ceil(np.log2(amax / grid[-1]))
    else:
        shared_exp = np.floor(np.log2(amax)) - emax_elem
    scale = 2.0 ** shared_exp
    return (round_to(b / scale, grid) * scale).reshape(x.shape)


def nvfp4(x, block=16):
    """NVFP4: E2M1 elements, an FP8 E4M3 scale per 16 values, and one FP32 scale per tensor."""
    b = x.reshape(-1, block)
    g = np.abs(x).max() / (6.0 * 448.0)                            # tensor scale: block scales fit in E4M3
    s_block = round_to(np.abs(b).max(1, keepdims=True) / 6.0 / g, E4M3)
    s_block = np.where(s_block == 0, E4M3[1], s_block)
    return (round_to(b / (s_block * g), E2M1) * s_block * g).reshape(x.shape)


def sqnr(x, q):
    return 10 * np.log10((x ** 2).sum() / ((x - q) ** 2).sum())


# weight-like: Gaussian. activation-like: Student-t rows plus 4 outlier channels at ~50x
N, D = 512, 1024
weights = rng.standard_normal((N, D)) * 0.02
acts = rng.standard_t(4, (N, D))
acts[:, rng.choice(D, 4, replace=False)] *= 50

formats = [
    ("INT8, per tensor", 8.0, int8),
    ("FP8 E4M3, per tensor", 8.0, lambda x: per_tensor(x, E4M3)),
    ("MXFP8, floor scale", 8.25, lambda x: mx(x, E4M3, 8)),
    ("MXFP8, ceil scale", 8.25, lambda x: mx(x, E4M3, 8, ceil=True)),
    ("FP4 E2M1, per tensor", 4.0, lambda x: per_tensor(x, E2M1)),
    ("MXFP4, floor scale", 4.25, lambda x: mx(x, E2M1, 2)),
    ("MXFP4, ceil scale", 4.25, lambda x: mx(x, E2M1, 2, ceil=True)),
    ("NVFP4 (E2M1, E4M3 / 16)", 4.5, nvfp4),
]

print(f"E2M1 values: {E2M1.tolist()}")
print(f"E4M3: {len(E4M3)} non-negative values, max {E4M3[-1]:g}\n")
print(f"{'format':<26}{'bits/value':>11}{'weights SQNR':>14}{'activations SQNR':>18}")
for name, bits, f in formats:
    print(f"{name:<26}{bits:>11.2f}{sqnr(weights, f(weights)):>12.1f} dB{sqnr(acts, f(acts)):>16.1f} dB")

# The MX scale is a power of two chosen from the block max's exponent, so the largest value lands anywhere in [4, 8)
# before rounding, and E2M1 tops out at 6: blocks whose max falls in (6, 8) get their largest value clipped.
b = acts.reshape(-1, 32)
amax = np.abs(b).max(1)
ratio = amax / 2.0 ** (np.floor(np.log2(amax)) - 2)
print(f"\nMXFP4: {np.mean(ratio > 6):.0%} of blocks have their max scaled into (6, 8) and clipped to 6")
print("NVFP4 sets each block scale to max/6 in E4M3, so the block max lands on 6 (up to the scale's rounding)")
