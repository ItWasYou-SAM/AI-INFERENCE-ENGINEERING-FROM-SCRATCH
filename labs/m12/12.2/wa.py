"""12.2 Lab: weight-only vs weight + activation quantization on SmolLM2-360M.

Part 1 looks at what each linear layer's input looks like: how far its largest channel sits above a typical one.
Part 2 measures perplexity on held-out text (the course's own m00-m03 prose) with weights, activations or both
rounded to 8 or 4 bits. All fake quantization (12.1): values are rounded, the math stays in FP16.

    python labs/m12/12.2/wa.py          # a GPU is optional (CPU takes a few minutes)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from quant import (DEV, Model, act_fp8, act_int8, cool_down, eval_ids, fp8, perplexity,  # noqa: E402
                   quantize_all, rtn)


@torch.no_grad()
def outliers(m, ids):
    """Per linear type: the ratio of the largest channel's max |x| to the median channel's, averaged over layers."""
    stats = {}

    def hook(l, name, x):
        cmax = x.reshape(-1, x.shape[-1]).abs().amax(0).float()
        r = (cmax.max() / cmax.median()).item()
        stats.setdefault(name, []).append((r, cmax.max().item(), (cmax > 6 * cmax.median()).sum().item()))
    m.hook = hook
    m.forward(ids)
    m.hook = None
    print("Part 1: the inputs of each linear layer (4 × 512 tokens), averaged over the 32 layers")
    print(f"  {'input of':<14}{'max ch / median ch':>20}{'largest |x|':>13}{'channels > 6× median':>22}")
    for name, label in [("q", "q, k, v"), ("o", "o"), ("gate", "gate, up"), ("down", "down")]:
        s = stats[name]
        print(f"  {label:<14}{sum(a for a, _, _ in s) / len(s):>19.0f}×{max(b for _, b, _ in s):>13.0f}"
              f"{sum(c for _, _, c in s) / len(s):>22.1f}")
    print("  weights, for comparison: the largest |w| in a row is typically "
          f"{(m.W[5]['q'].abs().amax(1) / m.W[5]['q'].abs().median(1).values).median():.0f}× the row's median |w|\n")


def main():
    m = Model("360M")
    ev = eval_ids(m)
    print(f"SmolLM2-360M on {DEV}; perplexity over {ev.numel():,} held-out tokens\n")
    outliers(m, ev[:4].to(m.device))

    runs = [
        ("FP16 (baseline)", None, None),
        ("W8 INT8, per channel", lambda w: rtn(w, 8, 0), None),
        ("W8 FP8 E4M3, per channel", lambda w: fp8(w, "channel"), None),
        ("W4 INT4, per channel", lambda w: rtn(w, 4, 0), None),
        ("W4 INT4, group 128", lambda w: rtn(w, 4, 128), None),
        ("A8 INT8, per tensor", None, act_int8("tensor")),
        ("A8 INT8, per token", None, act_int8("token")),
        ("A8 FP8, per tensor", None, act_fp8("tensor")),
        ("A8 FP8, per token", None, act_fp8("token")),
        ("W8A8 INT8 (per channel, per token)", lambda w: rtn(w, 8, 0), act_int8("token")),
        ("W8A8 FP8 (per channel, per token)", lambda w: fp8(w, "channel"), act_fp8("token")),
        ("W4A8 (INT4 g128, FP8 per token)", lambda w: rtn(w, 4, 128), act_fp8("token")),
    ]
    print("Part 2: perplexity (lower is better)")
    print(f"  {'scheme':<38}{'perplexity':>11}{'vs FP16':>10}")
    base = None
    for name, wq, aq in runs:
        m.reset()
        if wq:
            quantize_all(m, wq)
        m.act = aq
        if DEV == "cuda":
            cool_down()
        p = perplexity(m, ev)
        base = base or p
        print(f"  {name:<38}{p:>11.3f}{(p / base - 1) * 100:>+9.1f}%")


if __name__ == "__main__":
    main()
