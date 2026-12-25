"""12.1 Lab: number formats, from FP32 down to INT4.

Part 1 prints what each format can represent: bits, largest value, smallest normal value, relative step.
Part 2 rounds every linear-layer weight of SmolLM2-360M to each format and measures what is lost
(SQNR: signal-to-quantization-noise ratio, higher is better) and how many bytes the weights take.

    python labs/m12/12.1/formats.py            # CPU only; needs torch and SmolLM2-360M (see labs/m12/README.md)
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from quant import LINEARS, Model, fp8_round, rtn  # noqa: E402


def part1():
    print("Part 1: what each format can represent")
    print(f"  {'format':<11}{'bits':>5}{'sign/exp/man':>14}{'largest':>12}{'smallest normal':>17}{'relative step':>15}")
    for name, dt, layout in [("FP32", torch.float32, "1 / 8 / 23"), ("BF16", torch.bfloat16, "1 / 8 / 7"),
                             ("FP16", torch.float16, "1 / 5 / 10"), ("FP8 E5M2", torch.float8_e5m2, "1 / 5 / 2"),
                             ("FP8 E4M3", torch.float8_e4m3fn, "1 / 4 / 3")]:
        fi = torch.finfo(dt)
        print(f"  {name:<11}{fi.bits:>5}{layout:>14}{fi.max:>12.3g}{fi.tiny:>17.3g}{fi.eps:>15.3g}")
    print(f"  {'FP4 E2M1':<11}{4:>5}{'1 / 2 / 1':>14}{6:>12.3g}{1:>17.3g}{0.5:>15.3g}")
    for b in (8, 4):
        print(f"  {'INT' + str(b):<11}{b:>5}{'(integer)':>14}{2 ** (b - 1) - 1:>12}{'-':>17}{'1 (absolute)':>15}")
    print("  relative step = gap between 1 and the next value up; INT steps are absolute, so their scale sets them.\n")
    x = torch.tensor([70000.0, 3.14159, 1e-6])
    print("  70000, pi and 1e-6 stored in each 16-bit format:")
    for dt in (torch.bfloat16, torch.float16):
        print(f"    {str(dt).split('.')[1]:<9} " + "  ".join(f"{v:.6g}" for v in x.to(dt).float().tolist()))
    print()


def part2():
    m = Model("360M", device="cpu", dtype=torch.float32)
    W = [w for Wl in m.W for w in (Wl[n] for n in LINEARS)]
    n = sum(w.numel() for w in W)
    print(f"Part 2: every linear weight of SmolLM2-360M ({n / 1e6:.0f}M values), rounded to each format")
    print(f"  {'format':<34}{'bits/weight':>12}{'weights MB':>12}{'SQNR':>9}")
    fmts = [
        ("BF16", 16, lambda w: w.bfloat16().float()),
        ("FP16", 16, lambda w: w.half().float()),
        ("FP8 E5M2, scale per channel", 8 + 16 / 960, lambda w: scaled(w, torch.float8_e5m2, 57344)),
        ("FP8 E4M3, scale per channel", 8 + 16 / 960, lambda w: scaled(w, torch.float8_e4m3fn, 448)),
        ("FP8 E4M3, no scale", 8, lambda w: fp8_round(w)),
        ("INT8, scale per channel", 8 + 32 / 960, lambda w: rtn(w, 8, 0)),
        ("INT4, scale per channel", 4 + 32 / 960, lambda w: rtn(w, 4, 0)),
        ("INT4, scale per group of 128", 4 + 32 / 128, lambda w: rtn(w, 4, 128)),
        ("INT4, scale per group of 32", 4 + 32 / 32, lambda w: rtn(w, 4, 32)),
    ]
    for name, bits, f in fmts:
        num = den = 0.0
        for w in W:
            q = f(w)
            num += w.pow(2).sum().item()
            den += (w - q).pow(2).sum().item()
        err = f"{10 * math.log10(num / den):>7.1f} dB" if den else "   exact"
        print(f"  {name:<34}{bits:>12.2f}{n * bits / 8 / 1e6:>12.0f}{err}")
    print("  SmolLM2 ships its weights in BF16, so BF16 is exact; FP16 loses only the few values below its normal range.")
    print("  per-channel / per-group bits include each scale (and zero point) in FP16; 960 is the model's width.")
    w = m.W[0]["q"]
    print(f"\n  a typical weight: |w| median {w.abs().median():.4f}, max {w.abs().max():.3f}  "
          f"(FP8 E4M3's smallest normal is {torch.finfo(torch.float8_e4m3fn).tiny:.4f})")


def scaled(w, dt, top):
    s = w.abs().amax(-1, keepdim=True).clamp(min=1e-12) / top
    return (w / s).to(dt).float() * s


if __name__ == "__main__":
    torch.manual_seed(0)
    part1()
    part2()
