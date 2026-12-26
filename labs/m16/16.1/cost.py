"""16.1 Lab: from a load test to dollars per million tokens, and what moves the number.

    python labs/m16/16.1/cost.py                 # Python only, about a minute
    python labs/m16/16.1/cost.py --price 1.80    # your GPU's price per hour

Throughputs come from the Module 15 simulator (an 8B model on an H100-like GPU), so use the ratios. Put your own load-test
numbers into cost_per_million() for real ones.
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m15"))
from sim import Engine, Req, Sim, lognormal, poisson  # noqa: E402


def cost_per_million(price_per_hour, tokens_per_second, utilization=1.0):
    return price_per_hour / (tokens_per_second * utilization * 3600) * 1e6


def serve(rate, n_in, n_out, seconds=60, hit=0.0, max_running=128, ttft=2.0, tpot=0.030):
    """One GPU at `rate` requests/s. Returns (share of requests within the SLO, output tokens/s)."""
    rng, sim = random.Random(0), Sim()
    e, reqs = Engine(sim, max_running=max_running), []
    for t in poisson(rng, rate, seconds):
        p = lognormal(rng, n_in, 0.5, 20, 60000)
        r = Req(t, max(1, int(p * (1 - hit))), lognormal(rng, n_out, 0.5, 5, 4000))     # cached tokens cost no prefill
        reqs.append(r)
        sim.at(t, e.submit, r)
    sim.run()
    return sum(r.ttft <= ttft and r.tpot <= tpot for r in reqs) / len(reqs), sum(r.out for r in reqs) / max(seconds, sim.now)


def best(n_in, n_out, **kw):
    """Highest output tokens/s with 90% of requests within the SLO."""
    rate, top = 0.2, (0, 0)
    while True:
        ok, tps = serve(rate, n_in, n_out, **kw)
        if ok < 0.9:
            return top
        top, rate = (rate, tps), rate * 1.1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--price", type=float, default=3.00, help="dollars per GPU-hour")
    a = ap.parse_args()
    print(f"one GPU at ${a.price:.2f}/hour; SLO: first token within 2 s, TPOT within 30 ms, for 90% of requests\n")
    print("1. the workload")
    print(f"   {'prompt + answer':<24}{'req/s':>7}{'output tok/s':>14}{'$/M output':>12}{'$/M total':>11}{'$/1,000 requests':>18}")
    for n_in, n_out in ((200, 400), (1000, 250), (4000, 250), (16000, 250)):
        q, tps = best(n_in, n_out)
        c = cost_per_million(a.price, tps)
        print(f"   {f'{n_in:,} + {n_out}':<24}{q:>7.1f}{tps:>14,.0f}{c:>12.3f}{c * n_out / (n_in + n_out):>11.3f}{a.price / 3600 / q * 1000:>18.3f}")
    print("\n2. the batch: 1,000 + 250, at most N requests running at once")
    print(f"   {'N':>5}{'output tok/s':>14}{'$/M output':>12}")
    for n in (1, 4, 16, 64):
        q, tps = best(1000, 250, max_running=n)
        print(f"   {n:>5}{tps:>14,.0f}{cost_per_million(a.price, tps):>12.3f}")
    print("\n3. the prefix cache: 4,000 + 250, share of the prompt that is cached")
    for h in (0.0, 0.5, 0.9):
        q, tps = best(4000, 250, hit=h)
        print(f"   {h:>5.0%}{tps:>14,.0f}{cost_per_million(a.price, tps):>12.3f}")
    q, tps = best(1000, 250)
    print("\n4. the clock: 1,000 + 250, average load as a share of the capacity you pay for")
    for u in (1.0, 0.6, 0.3, 0.1):
        print(f"   {u:>5.0%}{tps * u:>14,.0f}{cost_per_million(a.price, tps, u):>12.3f}")
