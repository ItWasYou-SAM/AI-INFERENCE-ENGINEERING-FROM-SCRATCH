"""10.2 Lab: what preemption costs, on a real model (SmolLM2-135M, the mini engine of 10.8).

Part 1: the two ways to evict a running request, priced per token on this GPU: recompute (drop its KV, prefill it again
later) or swap (copy its KV to CPU memory and back over PCIe).
Part 2: the same 96 requests through KV pools of shrinking size: how often the scheduler preempts, how much work it
redoes, and how much of that the prefix cache saves.

    python preemption.py
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from workload import BLOCK, Config, Engine, Model, lognormal_lengths, prompt_of, warmup  # noqa: E402


def sync(model):
    if model.device == "cuda":
        torch.cuda.synchronize()


def costs(model):
    print("Part 1: evicting one request's KV, per token of context")
    print(f"  {'tokens':>7}{'recompute (prefill)':>21}{'swap out + in (PCIe)':>22}")
    rng = random.Random(0)
    for n in (512, 2048, 8000):
        eng = Engine(Config(num_blocks=1024, token_budget=8192), model)
        prompt = prompt_of(model.tok, n, rng)
        times = []
        for _ in range(4):
            r = eng.add_request(prompt, 1)
            sync(model)
            t = time.perf_counter()
            eng.step()
            sync(model)
            times.append(time.perf_counter() - t)
        recompute = min(times[1:])
        kv = torch.zeros(2, model.L, n, model.KVH, model.hd, device=model.device, dtype=model.dtype)
        host = torch.empty(kv.shape, dtype=kv.dtype, pin_memory=model.device == "cuda")
        times = []
        for _ in range(4):
            sync(model)
            t = time.perf_counter()
            host.copy_(kv, non_blocking=True)
            kv.copy_(host, non_blocking=True)
            sync(model)
            times.append(time.perf_counter() - t)
        swap = min(times[1:])
        gbps = 2 * kv.numel() * kv.element_size() / swap / 1e9
        print(f"  {n:>7,}{recompute / n * 1e6:>18.2f} µs{swap / n * 1e6:>19.2f} µs   ({kv.numel() * kv.element_size() / n / 1024:.1f} KiB/token, {gbps:.1f} GB/s)")


def pressure(model):
    rng = random.Random(1)
    plen = lognormal_lengths(rng, 96, 300, 0.5, 64, 1200)
    olen = lognormal_lengths(rng, 96, 400, 0.5, 64, 1200)
    reqs = [(prompt_of(model.tok, p, rng), o) for p, o in zip(plen, olen)]
    need = sum(p + o for p, o in zip(plen, olen))
    print(f"\nPart 2: 96 requests at once, up to 64 running; {need:,} tokens of KV if all were resident")
    print(f"  {'KV pool':>13}{'prefix cache':>14}{'time':>8}{'avg running':>13}{'preemptions':>13}{'tokens redone':>15}")
    for blocks in (4096, 1024, 512, 256):
        for pc in (False, True):
            if blocks == 4096 and pc:
                continue
            eng = Engine(Config(num_blocks=blocks, max_num_seqs=64, token_budget=2048, prefix_caching=pc), model)
            rs = [eng.add_request(p, o, ignore_eos=True) for p, o in reqs]
            t = time.perf_counter()
            while eng.has_work():
                eng.step()
            wall = time.perf_counter() - t
            computed = sum(s["prefill"] for s in eng.steps)
            redone = computed - sum(len(r.prompt) - r.cached_tokens for r in rs)
            dec = [s["reqs"] for s in eng.steps if s["decode"]]
            print(f"  {blocks * BLOCK:>7,} tok{'on' if pc else 'off':>14}{wall:>7.1f}s{sum(dec) / len(dec):>13.1f}"
                  f"{eng.sched.num_preemptions:>13}{redone:>15,}")


def main():
    model = Model(4096)
    warmup(model)
    print(f"SmolLM2-135M on {model.device}, {model.dtype}\n")
    costs(model)
    pressure(model)


if __name__ == "__main__":
    main()
