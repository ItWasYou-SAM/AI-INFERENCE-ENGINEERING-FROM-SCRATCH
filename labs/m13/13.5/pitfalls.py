"""13.5 Lab: one engine, one model, one GPU, and very different headline numbers, depending on how you benchmark it.

Every row runs the same Module 10 mini engine. Nothing about the engine changes between rows, only the measurement.

    python labs/m13/13.5/pitfalls.py          # GPU recommended; about a minute on an RTX 3050
"""
import os
import random
import statistics
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m10"))
from workload import BLOCK, Config, Engine, Model, pct, prompt_of, summarize  # noqa: E402

NUM_BLOCKS = 4096


def run(model, prompts, out, conc, prefix=False, engine=None):
    """All prompts at once with at most `conc` running. Returns throughput and latencies."""
    eng = engine or Engine(Config(num_blocks=NUM_BLOCKS, max_num_seqs=conc, prefix_caching=prefix), model)
    t = time.perf_counter()
    reqs = [eng.add_request(p, out, ignore_eos=True) for p in prompts]
    while eng.has_work():
        eng.step()
    wall = time.perf_counter() - t
    s = summarize(reqs)
    n_in, n_out = sum(map(len, prompts)), out * len(prompts)
    return dict(out=n_out / wall, total=(n_in + n_out) / wall, ttft=pct(s["ttft"], 50), tpot=pct(s["itl"], 50), wall=wall)


def main():
    rng = random.Random(0)
    model = Model(NUM_BLOCKS)
    P = lambda n, k: [prompt_of(model.tok, n, rng) for _ in range(k)]
    if model.device == "cuda":
        print(subprocess.run(["nvidia-smi", "--query-gpu=name,temperature.gpu,power.limit,clocks.sm", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip())

    print("\n1. Warm-up: the first request after start-up, then the same shape again")
    cold = run(model, P(512, 1), 16, 1)
    run(model, P(512, 16), 32, 16)
    warm = run(model, P(512, 1), 16, 1)
    print(f"   first request: TTFT {cold['ttft']:.0f} ms;  after warm-up: {warm['ttft']:.0f} ms")

    print("\n2. The workload decides the number (64 requests, up to 32 running)")
    print(f"   {'prompt':>7}{'output':>8}{'output tok/s':>14}{'total tok/s':>13}")
    for n_in, n_out in ((32, 256), (512, 128), (2048, 32)):
        r = run(model, P(n_in, 64 if n_in < 2048 else 24), n_out, 32)
        print(f"   {n_in:>7}{n_out:>8}{r['out']:>14,.0f}{r['total']:>13,.0f}")

    print("\n3. Latency from one run, throughput from another (512 in, 128 out)")
    print(f"   {'running':>8}{'output tok/s':>14}{'TPOT p50':>10}")
    for c in (1, 8, 64):
        r = run(model, P(512, max(4, 2 * c)), 128, c)
        print(f"   {c:>8}{r['out']:>14,.0f}{r['tpot']:>8.1f}ms")

    print("\n4. Repeated prompts with prefix caching on (one 1,536-token prompt sent 16 times, one at a time, vs 16 different ones)")
    for name, ps in (("different", P(1536, 16)), ("identical", P(1536, 1) * 16)):
        eng = Engine(Config(num_blocks=NUM_BLOCKS, max_num_seqs=1, prefix_caching=True), model)
        ts = [run(model, [p], 4, 1, engine=eng)["ttft"] for p in ps]
        print(f"   {name:<10} median TTFT {statistics.median(ts):>5.1f} ms   prefix-cache hit rate {eng.pool.hits / eng.pool.queries:.0%}")

    print("\n5. Run-to-run spread: the same test eight times (512 in, 64 out, 16 running)")
    ps = P(512, 32)
    xs = []
    for _ in range(8):
        xs.append(run(model, ps, 64, 16)["out"])
        time.sleep(1)
    print("   output tok/s: " + " ".join(f"{x:,.0f}" for x in xs))
    print(f"   mean {statistics.mean(xs):,.0f}, spread (max - min) / mean = {(max(xs) - min(xs)) / statistics.mean(xs):.1%}")
    if torch.cuda.is_available():
        print(f"\ntorch {torch.__version__}, KV pool {NUM_BLOCKS * BLOCK:,} tokens")


if __name__ == "__main__":
    main()
