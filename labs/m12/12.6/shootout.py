"""12.6 Lab: FP16 vs FP8 vs INT4 on SmolLM2-1.7B, quality and speed.

Part 1, quality: perplexity on held-out text (fake quantization, 12.1), for the weight formats and methods of 12.2-12.3.
Part 2, speed: the Module 10 mini engine (labs/m10/10.8) running SmolLM2-1.7B with its linear layers in FP16, in FP8
(W8A16, dequantized in the kernel) and in INT4 (W4A16), using the kernels of 12.4. A decode step is timed at batch
1, 4 and 16 with 256 tokens of context per sequence; prefill is one 1024-token prompt.

Speed depends on the format, not on how the codes were chosen: a GPTQ checkpoint runs exactly as fast as an RTN one.
That is why Part 2 uses RTN codes and Part 1 compares the methods.

    python labs/m12/12.6/shootout.py        # needs a GPU with 6 GB and Triton; about 5 minutes (GPTQ on 1.7B is most)
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "m10", "10.8"))
import quant  # noqa: E402
from quant import calib_ids, calibrate, cool_down, eval_ids, fp8, gpu_temp, perplexity, quantize_all, rtn  # noqa: E402
from w4a16 import QLinear  # noqa: E402
import mini_engine as me  # noqa: E402

CTX, BATCHES, PREFILL = 256, (1, 4, 16), 1024


def quality():
    m = quant.Model("1.7B")
    ev = eval_ids(m)
    print(f"Part 1: SmolLM2-1.7B perplexity over {ev.numel():,} held-out tokens (lower is better)")
    print(f"  {'scheme':<34}{'perplexity':>11}{'vs FP16':>10}")
    base = None
    for name, how in [("FP16", None),
                      ("W8A16 FP8, per channel", lambda: quantize_all(m, lambda w: fp8(w, "channel"))),
                      ("W8A8 FP8 (dynamic, per token)", lambda: (quantize_all(m, lambda w: fp8(w, "channel")),
                                                                 setattr(m, "act", quant.act_fp8("token")))),
                      ("W4A16 INT4 g128, RTN", lambda: quantize_all(m, lambda w: rtn(w, 4, 128))),
                      ("W4A16 INT4 g128, GPTQ", lambda: calibrate(m, "gptq", 4, 128, ids=calib_ids(m)))]:
        m.reset()
        cool_down()
        if how:
            how()
        p = perplexity(m, ev, batch=4)
        base = base or p
        print(f"  {name:<34}{p:>11.3f}{(p / base - 1) * 100:>+9.1f}%")
    del m
    torch.cuda.empty_cache()
    print()


def load(fmt):
    blocks = (max(BATCHES) * (CTX + 16) + PREFILL) // me.BLOCK + 8
    model = me.Model(num_blocks=blocks, size="1.7B")
    lin = 0
    for Wl in model.layers:
        for k in ("qkv", "o", "gate_up", "down"):
            W = Wl[k]                                       # [in, out]: the engine computes x @ W
            if fmt != "fp16":
                Wl[k] = QLinear(W.T.contiguous(), fmt)      # QLinear takes [out, in]
                del W
            lin += Wl[k].nbytes if fmt != "fp16" else Wl[k].numel() * 2
    torch.cuda.empty_cache()
    return model, lin


def fake_batch(model, B, ctx):
    pool = me.BlockPool(model.k_cache.shape[1] // me.BLOCK, False)
    reqs = []
    for i in range(B):
        r = me.Request(i, list(range(100, 100 + ctx + 1)), 1)
        r.blocks = pool.allocate((ctx + 1 + me.BLOCK - 1) // me.BLOCK)
        r.num_computed = ctx                                # the cache already holds ctx tokens: this is a decode step
        reqs.append(r)
    return reqs


def step_ms(model, batch, reps):
    for _ in range(3):
        model.forward(batch)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        model.forward(batch)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


def speed():
    print(f"Part 2: SmolLM2-1.7B on the 10.8 mini engine, {torch.cuda.get_device_name()}")
    print(f"  {'linear weights':<16}{'GB':>6}" + "".join(f"{'decode B=' + str(b):>20}" for b in BATCHES)
          + f"{'prefill ' + str(PREFILL):>15}")
    rows = {}
    for fmt, label in [("fp16", "FP16"), ("fp8", "FP8 (W8A16)"), ("int4", "INT4 (W4A16)")]:
        cool_down()
        model, nbytes = load(fmt)
        dec = []
        for B in BATCHES:
            reqs = fake_batch(model, B, CTX)
            ms = step_ms(model, [(r, 1) for r in reqs], 20)
            dec.append((ms, B / ms * 1e3))
        r = fake_batch(model, 1, 0)[0]
        r.prompt, r.num_computed = list(range(100, 100 + PREFILL)), 0
        r.blocks = me.BlockPool(model.k_cache.shape[1] // me.BLOCK, False).allocate(PREFILL // me.BLOCK)
        pf = step_ms(model, [(r, PREFILL)], 5)
        rows[fmt] = (dec, pf)
        print(f"  {label:<16}{nbytes / 1e9:>6.2f}" + "".join(f"{ms:>7.1f} ms {tps:>4.0f} tok/s"
                                                           for ms, tps in dec) + f"{pf:>12.0f} ms")
        del model
        torch.cuda.empty_cache()
        time.sleep(10)
    print("  decode: step time, and tokens per second over the whole batch; prefill: time for the whole prompt")
    f16 = rows["fp16"]
    for fmt, label in [("fp8", "FP8"), ("int4", "INT4")]:
        d, p = rows[fmt]
        print(f"  {label} vs FP16: decode " + ", ".join(f"{f16[0][i][0] / d[i][0]:.2f}×" for i in range(len(BATCHES)))
              + f"; prefill {f16[1] / p:.2f}×")
    print(f"  GPU at {gpu_temp()} °C at the end")


if __name__ == "__main__":
    torch.manual_seed(0)
    if "--speed" not in sys.argv:
        quality()
    if "--quality" not in sys.argv:
        speed()
