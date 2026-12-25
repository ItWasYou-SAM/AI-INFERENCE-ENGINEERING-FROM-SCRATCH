"""12.5 Lab: the FP8 schemes a serving engine offers, compared on SmolLM2-360M.

FP8 tensor-core math needs an Ada, Hopper or Blackwell GPU (sm_89+). This lab measures the part that doesn't: what each
scheme's rounding does to quality. Weights and activations are rounded to FP8 E4M3 exactly as each scheme would (a real
cast to torch.float8_e4m3fn and back); the matmuls stay in FP16. Throughput on real FP8 hardware is GitHub issue #18.

  per-tensor weights + static per-tensor activations   the classic FP8 checkpoint (scales calibrated once, stored)
  per-tensor weights + dynamic per-tensor activations  vLLM's --quantization fp8 on an unquantized model
  per-channel weights + dynamic per-token activations  llm-compressor's FP8_DYNAMIC scheme
  128 × 128 weight blocks + 1 × 128 activation groups  DeepSeek-V3's fine-grained FP8
  ... plus an FP8 KV cache (one static scale per tensor)

    python labs/m12/12.5/fp8_schemes.py      # GPU optional; ~1 minute on an RTX 3050
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from quant import (DEV, LINEARS, Model, act_fp8, calib_ids, cool_down, eval_ids, fp8, fp8_round,  # noqa: E402
                   perplexity, quantize_all)


def fp8_block_w(W, b=128):
    """One scale per b × b block of W [out, in] (padded at the edges)."""
    N, K = W.shape
    Wp = F.pad(W.float(), (0, -K % b, 0, -N % b))
    Wb = Wp.view(Wp.shape[0] // b, b, Wp.shape[1] // b, b)
    s = Wb.abs().amax((1, 3), keepdim=True).clamp(min=1e-12) / 448
    return (fp8_round(Wb / s) * s).view_as(Wp)[:N, :K].to(W.dtype)


def act_fp8_group(g=128):
    """One scale per token per g consecutive channels (DeepSeek-V3's 1 × 128 activation tiles)."""
    def f(l, name, x):
        K = x.shape[-1]
        xp = F.pad(x.float(), (0, -K % g))
        xg = xp.view(*xp.shape[:-1], -1, g)
        s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 448
        return (fp8_round(xg / s) * s).view_as(xp)[..., :K].to(x.dtype)
    return f


@torch.no_grad()
def calibrate_static(m, ids):
    """Per-layer activation maxima (for static activation scales) and K/V maxima (for an FP8 KV cache)."""
    amax, kvmax = {}, [0.0]
    m.hook = lambda l, n, x: amax.__setitem__((l, n), max(amax.get((l, n), 0.0), x.abs().max().item()))

    def kv(t):
        kvmax[0] = max(kvmax[0], t.abs().max().item())
        return t
    m.kv = kv
    for i in range(0, len(ids), 4):
        m.forward(ids[i:i + 4].to(m.device))
    m.hook = m.kv = None
    return {k: v / 448 for k, v in amax.items()}, kvmax[0] / 448


def kv_fp8(scale):
    return lambda t: (fp8_round(t.float() / scale) * scale).to(t.dtype)


def main():
    m = Model("360M")
    ev, cal = eval_ids(m), calib_ids(m, n=16)
    static, kv_scale = calibrate_static(m, cal)
    print(f"SmolLM2-360M on {DEV}; static scales from {cal.numel():,} calibration tokens, perplexity over {ev.numel():,}\n")
    print(f"  {'weights':<22}{'activations':<26}{'KV cache':<10}{'perplexity':>11}{'vs FP16':>10}")
    runs = [
        ("FP16", "FP16", None, None, False),
        ("per tensor", "static, per tensor", lambda w: fp8(w, "tensor"), act_fp8(static=static), False),
        ("per tensor", "dynamic, per tensor", lambda w: fp8(w, "tensor"), act_fp8("tensor"), False),
        ("per channel", "dynamic, per token", lambda w: fp8(w, "channel"), act_fp8("token"), False),
        ("128 × 128 blocks", "dynamic, 1 × 128", fp8_block_w, act_fp8_group(128), False),
        ("FP16", "FP16", None, None, True),
        ("per channel", "dynamic, per token", lambda w: fp8(w, "channel"), act_fp8("token"), True),
    ]
    base = None
    for wl, al, wq, aq, kv in runs:
        m.reset()
        if wq:
            quantize_all(m, wq)
        m.act = aq
        m.kv = kv_fp8(kv_scale) if kv else None
        if DEV == "cuda":
            cool_down()
        p = perplexity(m, ev)
        base = base or p
        print(f"  {wl:<22}{al:<26}{'FP8' if kv else 'FP16':<10}{p:>11.3f}{(p / base - 1) * 100:>+9.1f}%")

    # what a static scale does to a value it never saw in calibration
    worst = max(static, key=static.get)
    print(f"\n  largest static scale: layer {worst[0]} '{worst[1]}', calibrated max |x| = {static[worst] * 448:.0f}; "
          f"anything above that is clipped to it")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
