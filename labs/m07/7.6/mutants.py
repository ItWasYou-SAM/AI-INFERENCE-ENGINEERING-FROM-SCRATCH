"""7.6 Lab, part 2: how good is your correctness test? Plant bugs in a matmul and count how many the test misses.

Each mutant is a realistic kernel bug, written in PyTorch so that it runs anywhere. Three tests judge all of them.

    python labs/m07/7.6/mutants.py               # GPU optional; a few seconds
"""
import torch

dev = "cuda" if torch.cuda.is_available() else "cpu"
F16 = torch.float16


def good(a, b):  # FP16 inputs, FP32 accumulation, FP16 output: what a tensor-core GEMM does
    return (a.float() @ b.float()).to(F16)


def drop_tail(a, b):                                    # the K loop stops at the last full tile of 64
    k = a.shape[1] // 64 * 64
    return (a[:, :k].float() @ b[:k].float()).to(F16)


def no_edge_rows(a, b):                                 # the last partial tile of rows is never written
    y, m = good(a, b), a.shape[0] // 64 * 64
    y[m:] = 0
    return y


def fp16_accumulate(a, b):                              # accumulates tiles of K in FP16
    y = torch.zeros(a.shape[0], b.shape[1], device=a.device, dtype=F16)
    for k in range(0, a.shape[1], 16):
        y = y + (a[:, k:k + 16].float() @ b[k:k + 16].float()).to(F16)
    return y


def swapped(a, b):                                      # A and B in the wrong order, for square shapes
    return good(b, a) if a.shape == b.shape else good(a, b)


def nan_to_zero(a, b):                                  # "cleans up" bad values
    return torch.nan_to_num(good(a, b), nan=0.0, posinf=65504, neginf=-65504)


def constant_zero(a, b):                                # does nothing at all
    return torch.zeros(a.shape[0], b.shape[1], device=a.device, dtype=F16)


def skip_small(a, b):                                   # treats small inputs as zero, to save work
    return good(torch.where(a.abs() < 0.02, 0, a), b)


MUTANTS = [drop_tail, no_edge_rows, fp16_accumulate, swapped, nan_to_zero, constant_zero, skip_small]


def rand(m, k, n, scale=1.0, shift=0.0, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    r = lambda *s: (torch.randn(*s, generator=g, device=dev) * scale + shift).to(F16)
    return r(m, k), r(k, n)


def close(y, ref, atol, rtol):
    return bool(torch.allclose(y.float(), ref.float(), atol=atol, rtol=rtol, equal_nan=True))


def loose(f):
    """What people write first: one friendly shape, small values, generous absolute tolerance."""
    a, b = rand(256, 256, 256, 0.01)
    return close(f(a, b), good(a, b), atol=1e-2, rtol=1e-2)


def usual(f):
    """Normal values and a relative tolerance, still one shape."""
    a, b = rand(256, 256, 256)
    return close(f(a, b), good(a, b), atol=1e-1, rtol=1e-2)


def strict(f):
    """Shapes that don't divide by the tile, a tolerance from the arithmetic, and inputs chosen to hurt."""
    for m, k, n in ((256, 256, 256), (65, 129, 67), (1, 1, 1)):
        for scale, shift in ((1.0, 0.0), (1.0, 1.0), (0.01, 0.0)):
            a, b = rand(m, k, n, scale, shift)
            ref = a.double() @ b.double()
            # FP32 accumulation error is bounded by about k * 2^-24 * |a||b|; rounding the result to FP16 adds 2^-11 |y|
            bound = k * 2 ** -24 * (a.double().abs() @ b.double().abs()) + 2 ** -11 * ref.abs() + 2 ** -25
            if not bool(((f(a, b).double() - ref).abs() <= 2 * bound).all()):
                return False
    a, b = rand(64, 64, 64)
    a[3, 5] = float("nan")
    return bool(torch.equal(f(a, b).isnan(), good(a, b).isnan()))


if __name__ == "__main__":
    tests = [("loose", loose), ("usual", usual), ("strict", strict)]
    print(f"on {dev}\n{'':<18}" + "".join(f"{n:>9}" for n, _ in tests))
    print(f"{'correct kernel':<18}" + "".join(f"{'pass' if t(good) else 'FAIL':>9}" for _, t in tests))
    killed = [0] * 3
    for m in MUTANTS:
        r = [t(m) for _, t in tests]
        killed = [k + (not p) for k, p in zip(killed, r)]
        print(f"{m.__name__:<18}" + "".join(f"{'MISSED' if p else 'caught':>9}" for p in r))
    print(f"{'bugs caught':<18}" + "".join(f"{f'{k} of {len(MUTANTS)}':>9}" for k in killed))
