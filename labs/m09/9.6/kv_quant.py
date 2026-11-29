"""Lab 9.6 — KV-cache quantization, on a real model (GPU optional: runs on a CPU, slower)

Every key and value SmolLM2-135M caches is quantized and immediately dequantized, exactly as a quantized KV
cache would hand them to attention, and the model's perplexity on held-out prose is measured. Schemes:

  FP16                 the usual cache (the model itself computes in FP32)
  FP8 E4M3 / E5M2      cast to 8-bit floats, scale 1 (no calibration)
  INT8 per token       symmetric, one scale per (token, head): 64 values share a scale
  INT4 per token       the same with 4 bits
  INT4 / INT2 KIVI     keys per CHANNEL (one scale and zero point per channel, per group of 32 tokens),
                       values per token, asymmetric (min/max), as in KIVI

It also prints the per-channel magnitude of keys and values in one layer: keys have outlier channels,
which is why per-token key quantization hurts and per-channel works.

Run:  python kv_quant.py           (needs the SmolLM2 model; see ../smollm.py)
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from smollm import SmolLM, eval_text  # noqa: E402


def fp8(x, dtype):
    return x.to(dtype).to(x.dtype)


def sym_per_token(x, bits):
    """x: [heads, T, hd]. One scale per (head, token) over its hd values."""
    qmax = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
    return (x / s).round().clamp(-qmax, qmax) * s


def asym(x, bits, dim):
    """Asymmetric min/max quantization; statistics taken along `dim`."""
    lo, hi = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    s = (hi - lo).clamp(min=1e-8) / (2 ** bits - 1)
    return ((x - lo) / s).round().clamp(0, 2 ** bits - 1) * s + lo


def kivi(k, v, bits, group=32):
    """Keys per channel over groups of `group` tokens; values per token."""
    H, T, D = k.shape
    pad = (-T) % group
    kp = torch.cat([k, k[:, -1:].expand(H, pad, D)], 1) if pad else k
    kq = asym(kp.view(H, -1, group, D), bits, dim=2).view(H, -1, D)[:, :T]   # stats over the tokens of each group
    return kq, asym(v, bits, dim=-1)


SCHEMES = {
    "FP16": (16, lambda l, k, v: (k.half().float(), v.half().float())),
    "FP8 E4M3": (8, lambda l, k, v: (fp8(k, torch.float8_e4m3fn), fp8(v, torch.float8_e4m3fn))),
    "FP8 E5M2": (8, lambda l, k, v: (fp8(k, torch.float8_e5m2), fp8(v, torch.float8_e5m2))),
    "INT8 per token": (8, lambda l, k, v: (sym_per_token(k, 8), sym_per_token(v, 8))),
    "INT4 per token": (4, lambda l, k, v: (sym_per_token(k, 4), sym_per_token(v, 4))),
    "INT4 KIVI": (4, lambda l, k, v: kivi(k, v, 4)),
    "INT2 per token": (2, lambda l, k, v: (asym(k, 2, -1), asym(v, 2, -1))),
    "INT2 KIVI": (2, lambda l, k, v: kivi(k, v, 2)),
}


def main():
    m = SmolLM()
    ids = m.encode(eval_text(200000))
    T, N = 1024, 8
    segs = [ids[i * T:(i + 1) * T] for i in range(N)]
    print(f"SmolLM2-135M on {m.device}: perplexity on {N} x {T} tokens of the course's prose, KV cache quantized")
    print(f"  {'cache':<16} {'bits':>4} {'KV per token':>13} {'perplexity':>11} {'vs FP16':>9}")
    per_tok = 2 * m.L * m.KVH * m.hd                     # values per token: 2 x 30 x 3 x 64 = 11,520
    base = None
    for name, (bits, fn) in SCHEMES.items():
        nll = sum(m.nll(s, kv_transform=fn) for s in segs) / N
        ppl = math.exp(nll)
        base = base or ppl
        print(f"  {name:<16} {bits:>4} {per_tok * bits / 8 / 1024:>9.1f} KiB {ppl:>11.2f} {100 * (ppl / base - 1):>+8.1f}%")

    # why keys and values behave differently: per-channel magnitude in one layer
    seen = {}

    def grab(l, k, v):
        if l == 15:
            seen["k"], seen["v"] = k, v
        return k, v

    m.forward(segs[0], kv_transform=grab)
    print("\nlayer 15, KV head 0: max |value| per channel over 1024 tokens (64 channels), largest / median")
    for name in ("k", "v"):
        ch = seen[name][0].abs().amax(0)                  # [64]
        top = ch.topk(4)
        print(f"  {'keys' if name == 'k' else 'values':<6}: largest channels {[round(x, 1) for x in top.values.tolist()]} "
              f"at {top.indices.tolist()}, median {ch.median().item():.2f}, ratio {top.values[0].item() / ch.median().item():.1f}x")


if __name__ == "__main__":
    main()
