"""12.3 Lab: GPTQ and AWQ against round-to-nearest, on SmolLM2-360M.

Each method quantizes every linear weight to 4 or 3 bits. GPTQ and AWQ calibrate on 32 × 512 tokens of the course's
m06-m08 chapters and are scored on m00-m03, text they never saw. Calibration is sequential (layer l sees the outputs
of the already-quantized layers before it), as in both papers.

Part 1 checks the claim each method makes about a single layer: how much of the layer's output error it removes.
Part 2 is the whole model's perplexity.

    python labs/m12/12.3/gptq_awq.py        # GPU recommended (about 2 minutes on an RTX 3050; CPU is much slower)
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from quant import (DEV, Model, awq, calib_ids, calibrate, cool_down, eval_ids, gptq,  # noqa: E402
                   perplexity, quantize_all, rtn)


@torch.no_grad()
def one_layer(m, ids, l=12, name="down"):
    """Collect one layer's real inputs, quantize its weight three ways, compare output errors on held-out inputs."""
    xs = []
    m.hook = lambda l_, n, x: xs.append(x.reshape(-1, x.shape[-1]).float()) if (l_, n) == (l, name) else None
    for i in range(0, len(ids), 4):
        m.forward(ids[i:i + 4].to(m.device))
    m.hook = None
    X = torch.cat(xs)
    Xc, Xt = X[: len(X) // 2], X[len(X) // 2:]                # calibrate on one half, test on the other
    W = m.W[l][name].float()
    ref = Xt @ W.T
    H = Xc.T @ Xc / len(Xc)
    Wa, alpha = awq(W, Xc.abs().mean(0), Xc[torch.randperm(len(Xc))[:4096]], 4, 128)
    print(f"Part 1: layer {l} '{name}' ({W.shape[0]} × {W.shape[1]}), INT4 group 128, error of the layer's output")
    print(f"  {'method':<10}{'weight error':>14}{'output error':>14}")
    for meth, Wq in [("RTN", rtn(W, 4, 128)), ("GPTQ", gptq(W, H, 4, 128)), ("AWQ", Wa.float())]:
        we = (Wq - W).pow(2).sum() / W.pow(2).sum()
        oe = (Xt @ Wq.T - ref).pow(2).sum() / ref.pow(2).sum()
        print(f"  {meth:<10}{we.item() * 100:>13.2f}%{oe.item() * 100:>13.2f}%")
    print(f"  (relative squared error; AWQ chose alpha = {alpha:.2f})\n")


def main():
    m = Model("360M")
    ev, cal = eval_ids(m), calib_ids(m)
    print(f"SmolLM2-360M on {DEV}; calibration {cal.numel():,} tokens, evaluation {ev.numel():,} tokens\n")
    one_layer(m, cal[:16])

    print("Part 2: perplexity (lower is better)")
    print(f"  {'bits':<17}{'method':<8}{'perplexity':>11}{'vs FP16':>10}{'calibration':>13}")
    if DEV == "cuda":
        cool_down()
    base = perplexity(m, ev)
    print(f"  {'16 (FP16)':<17}{'-':<8}{base:>11.3f}{0:>+9.1f}%")
    for bits, group, label in [(4, 128, "4, group 128"), (4, 0, "4, per channel"), (3, 128, "3, group 128")]:
        for meth in ("RTN", "GPTQ", "AWQ"):
            m.reset()
            if DEV == "cuda":
                cool_down()
            t = time.time()
            if meth == "RTN":
                quantize_all(m, lambda w: rtn(w, bits, group))
            else:
                calibrate(m, meth.lower(), bits, group, ids=cal)
            if DEV == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t
            p = perplexity(m, ev)
            print(f"  {label:<17}{meth:<8}{p:>11.3f}{(p / base - 1) * 100:>+9.1f}%{dt:>11.1f} s")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
