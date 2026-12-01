"""10.1 Lab: static vs continuous batching, on a real model (SmolLM2-135M, the mini engine of 10.8).

Part 1: what one decode step costs as the batch grows. Part 2: the same 256 requests served with a static batch
(admit 32, wait for all 32 to finish, admit the next 32) and with continuous batching (a finished request's place
is refilled on the very next step). Part 3: the same with requests arriving over time.

    python batching.py
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from workload import BLOCK, Config, Engine, Model, lognormal_lengths, pct, prompt_of, summarize, warmup  # noqa: E402

NUM_BLOCKS = 4096          # 65,536 tokens of KV: no memory pressure in this lab


def step_cost(model):
    print("Part 1: one decode step, every request at 512 tokens of context")
    print(f"  {'batch':>5}  {'step':>8}  {'tokens/s':>9}")
    rng = random.Random(1)
    for b in (1, 2, 4, 8, 16, 32, 64, 128):
        eng = Engine(Config(num_blocks=NUM_BLOCKS, max_num_seqs=b, token_budget=8192), model)
        for _ in range(b):
            eng.add_request(prompt_of(model.tok, 511, rng), 1000, ignore_eos=True)
        while eng.sched.waiting or any(r.num_computed < r.num_tokens - 1 for r in eng.sched.running):
            eng.step()                                         # prefill everything first
        for _ in range(3):
            eng.step()
        torch.cuda.synchronize() if model.device == "cuda" else None
        t = time.perf_counter()
        n = 20
        for _ in range(n):
            eng.step()
        dt = (time.perf_counter() - t) / n
        print(f"  {b:>5}  {dt * 1e3:>6.2f}ms  {b / dt:>9,.0f}")


def make_requests(model, n, seed=2):
    rng = random.Random(seed)
    plen = lognormal_lengths(rng, n, 300, 0.6, 32, 1500)
    olen = lognormal_lengths(rng, n, 120, 0.9, 8, 800)
    return [(prompt_of(model.tok, p, rng), o) for p, o in zip(plen, olen)]


def serve(model, reqs, policy, arrivals=None, max_seqs=32):
    eng = Engine(Config(num_blocks=NUM_BLOCKS, max_num_seqs=max_seqs, token_budget=2048, policy=policy), model)
    t0 = time.perf_counter()
    pending = list(zip(arrivals or [0.0] * len(reqs), reqs))
    done = []
    while pending or eng.has_work():
        now = time.perf_counter() - t0
        while pending and pending[0][0] <= now:
            at, (p, o) = pending.pop(0)
            done.append(eng.add_request(p, o, ignore_eos=True, arrival=t0 + at))
        if eng.has_work():
            eng.step()
        elif pending:
            time.sleep(max(0.0, pending[0][0] - (time.perf_counter() - t0)))
    wall = time.perf_counter() - t0
    out_tokens = sum(len(r.output) for r in done)
    dec = [s["reqs"] for s in eng.steps if s["decode"]]
    return wall, out_tokens, sum(dec) / len(dec), summarize(done), eng


def main():
    model = Model(NUM_BLOCKS)
    print(f"SmolLM2-135M on {model.device} ({torch.cuda.get_device_name() if model.device == 'cuda' else 'CPU'}), {model.dtype}\n")
    warmup(model)
    step_cost(model)

    reqs = make_requests(model, 256)
    outs = [o for _, o in reqs]
    print(f"\nPart 2: 256 requests, all waiting at t = 0. Prompts median 300 tokens; outputs median {pct(outs, 50)}, "
          f"p99 {pct(outs, 99)}, max {max(outs)} ({sum(outs):,} output tokens)")
    print(f"  {'policy':<22}{'time':>7}{'output tok/s':>14}{'avg batch':>11}{'p50 e2e':>10}{'p99 e2e':>10}")
    for policy in ("static", "continuous"):
        wall, toks, avg, s, _ = serve(model, reqs, policy)
        name = f"{policy}, 32 at a time" if policy == "static" else f"{policy}, up to 32"
        print(f"  {name:<22}{wall:>6.1f}s{toks / wall:>14,.0f}{avg:>11.1f}{pct(s['e2e'], 50) / 1e3:>9.1f}s{pct(s['e2e'], 99) / 1e3:>9.1f}s")

    rate = 6.0
    rng = random.Random(3)
    t, arrivals = 0.0, []
    for _ in reqs:
        t += rng.expovariate(rate)
        arrivals.append(t)
    print(f"\nPart 3: the same requests arriving at random, {rate:.0f} per second on average")
    print(f"  {'policy':<22}{'p50 TTFT':>10}{'p99 TTFT':>10}{'p50 e2e':>10}{'p99 e2e':>10}{'avg batch':>11}")
    for policy in ("static", "continuous"):
        wall, toks, avg, s, _ = serve(model, reqs, policy, arrivals)
        print(f"  {policy:<22}{pct(s['ttft'], 50) / 1e3:>9.2f}s{pct(s['ttft'], 99) / 1e3:>9.2f}s"
              f"{pct(s['e2e'], 50) / 1e3:>9.1f}s{pct(s['e2e'], 99) / 1e3:>9.1f}s{avg:>11.1f}")


if __name__ == "__main__":
    main()
