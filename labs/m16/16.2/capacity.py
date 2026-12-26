"""16.2 Lab: what a stricter SLO costs. The same traffic and the same GPU, under different promises.

    python labs/m16/16.2/capacity.py             # Python only, about two minutes
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m15"))
from sim import Engine, Req, Sim, lognormal, poisson  # noqa: E402

SECONDS, DEMAND = 150, 200                         # simulated seconds; requests/s the service must carry


def served(rate, engines=1, chunk=256):
    rng, sim = random.Random(0), Sim()
    es, reqs = [Engine(sim, chunk=chunk) for _ in range(engines)], []
    for t in poisson(rng, rate * engines, SECONDS):
        r = Req(t, lognormal(rng, 1000, 0.6, 50, 8000), lognormal(rng, 250, 0.5, 10, 1500))
        reqs.append(r)
        sim.at(t, lambda r=r: min(es, key=lambda e: (e.tokens(), e.load())).submit(r))
    sim.run()
    return reqs


def attainment(reqs, ttft, tpot):
    return sum(r.ttft <= ttft and r.tpot <= tpot for r in reqs) / len(reqs)


if __name__ == "__main__":
    rates = [round(2 + 0.5 * i, 1) for i in range(29)]
    runs = {q: served(q) for q in rates}
    print("1. requests/s one GPU can take, by promise\n")
    print(f"   {'TTFT':>8}{'TPOT':>8}{'for':>7}{'req/s per GPU':>15}{f'GPUs for {DEMAND}/s':>16}{'relative cost':>15}")
    base = None
    for ttft, tpot, share in ((5.0, .050, .90), (1.0, .030, .90), (1.0, .030, .99), (0.5, .030, .99), (0.5, .015, .90), (0.5, .015, .99), (0.2, .010, .99)):
        q = max([q for q in rates if all(attainment(runs[p], ttft, tpot) >= share for p in rates if p <= q)], default=0)
        base = base or q
        n = f"{math.ceil(DEMAND / q):>16}{base / q:>14.1f}x" if q else f"{'-':>16}{'impossible':>15}"
        print(f"   {ttft:>6.1f} s{tpot * 1e3:>5.0f} ms{share:>7.0%}{q or '-':>15}{n}")
    print("\n2. one GPU, TTFT <= 1 s and TPOT <= 30 ms, as the load grows")
    print(f"   {'req/s':>7}{'within SLO':>12}{'goodput':>10}{'throughput':>12}")
    for q in (6, 8, 10, 11, 12, 13, 14, 16):
        r = runs[q]
        end = max(x.last for x in r)
        a = attainment(r, 1.0, .030)
        print(f"   {q:>7}{a:>12.1%}{a * len(r) / end:>8.1f}/s{len(r) / end:>10.1f}/s")
    print("\n3. small pools need more headroom: load per GPU at which 99% still meet 0.5 s and 30 ms")
    for n in (1, 2, 4, 8):
        q = 4.0
        while attainment(served(q, n), 0.5, .030) >= .99:
            q += 0.5
        print(f"   {n} GPU{'s' if n > 1 else ' '}: {q - 0.5:>5.1f} req/s each")
