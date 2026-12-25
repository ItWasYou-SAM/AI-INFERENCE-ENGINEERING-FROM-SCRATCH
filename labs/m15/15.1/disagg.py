"""15.1 Lab: four GPUs, shared or split between prefill and decode. Which layout meets the SLO at the highest rate?

    python labs/m15/15.1/disagg.py          # Python only, about 3 minutes

Uses the fleet simulator in labs/m15/sim.py (an 8B-on-H100-like cost model). Compare layouts, not absolute numbers.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sim import KV_BYTES, Engine, Req, Sim, lognormal, pct, poisson  # noqa: E402

SECONDS, TTFT, TPOT = 90, 1.0, 0.015
LINK = 50e9                                          # one 400 Gb/s NIC per GPU
WORKLOADS = {"chat (1,000 in, 250 out)": (1000, 250), "long prompts (6,000 in, 150 out)": (6000, 150)}
LAYOUTS = [("4 shared, whole prompts", dict(chunk=10**9)), ("4 shared, chunks of 512", dict(chunk=512)),
           ("1 prefill + 3 decode", dict(p=1)), ("2 prefill + 2 decode", dict(p=2)), ("3 prefill + 1 decode", dict(p=3))]


def run(rate, shape, chunk=512, p=0, seed=1, link=LINK, tpot=TPOT):
    rng, sim = random.Random(seed), Sim()
    if p == 0:
        front = back = [Engine(sim, chunk) for _ in range(4)]
    else:
        front = [Engine(sim, chunk=16384, role="prefill") for _ in range(p)]
        back = [Engine(sim, max_running=256) for _ in range(4 - p)]
    least = lambda es: min(es, key=lambda e: (e.tokens(), e.load()))

    def handoff(r, e):                               # prefill finished: move the KV cache, then decode elsewhere
        if e.role == "prefill" and r.out > 1:
            sim.at(sim.now + r.prompt * KV_BYTES / link, lambda: min(back, key=Engine.load).submit(r))
            return True

    sim.on_done = handoff
    reqs = [Req(t, lognormal(rng, shape[0], 0.6, 50, 30000), lognormal(rng, shape[1], 0.5, 10, 2000)) for t in poisson(rng, rate, SECONDS)]
    for r in reqs:
        sim.at(r.t, lambda r=r: least(front).submit(r))
    sim.run()
    ok = sum(r.ttft <= TTFT and r.tpot <= tpot for r in reqs) / len(reqs)
    return dict(ok=ok, ttft=pct([r.ttft for r in reqs], 90), tpot=pct([r.tpot for r in reqs], 90), gap=pct([r.gap for r in reqs], 90),
                busy=[e.busy_time / sim.now for e in (front if p == 0 else front + back)])


def capacity(shape, **kw):
    """The highest rate (steps of 5%) at which 90% of requests meet both targets."""
    rate, best = 1.0, 0.0
    while run(rate, shape, **kw)["ok"] >= 0.9:
        best, rate = rate, rate * 1.05
    return best


if __name__ == "__main__":
    print(f"4 GPUs, SLO: TTFT <= {TTFT:.0f} s and TPOT <= {TPOT * 1e3:.0f} ms for 90% of requests\n")
    for name, shape in WORKLOADS.items():
        caps = {n: capacity(shape, **kw) for n, kw in LAYOUTS}
        at = 0.8 * max(caps.values())
        print(f"{name}; the latency columns are at {at:.0f} req/s")
        print(f"   {'layout':<26}{'goodput':>10}{'TTFT p90':>11}{'TPOT p90':>11}{'worst gap p90':>15}{'GPU busy':>22}")
        for n, kw in LAYOUTS:
            r = run(at, shape, **kw)
            print(f"   {n:<26}{caps[n]:>8.0f}/s{r['ttft'] * 1e3:>8.0f} ms{r['tpot'] * 1e3:>8.1f} ms{r['gap'] * 1e3:>12.0f} ms"
                  f"{' '.join(f'{b:.0%}' for b in r['busy']):>22}")
        print()
    print("the TPOT target decides it: goodput of the best layout of each kind")
    print(f"   {'workload':<36}{'TPOT target':>12}{'best shared':>22}{'best split':>22}")
    for name, shape in WORKLOADS.items():
        for tpot in (0.025, 0.015, 0.010, 0.0085):
            sh = max((capacity(shape, tpot=tpot, chunk=c), f"chunk {c}") for c in (128, 256, 512, 1024))
            sp = max((capacity(shape, tpot=tpot, p=p), f"{p} + {4 - p}") for p in (1, 2, 3))
            print(f"   {name:<36}{tpot * 1e3:>9.1f} ms{sh[0]:>9.0f}/s {'(' + sh[1] + ')':>11}{sp[0]:>13.0f}/s {'(' + sp[1] + ')':>7}")

    shape = WORKLOADS["long prompts (6,000 in, 150 out)"]
    print("the same 3 + 1 layout, long prompts, over slower links")
    for gbps in (400, 100, 25, 10):
        b = gbps / 8 * 1e9
        print(f"   {gbps:>4} Gb/s: moving 6,000 tokens of KV takes {6000 * KV_BYTES / b * 1e3:>5.0f} ms, goodput {capacity(shape, p=3, link=b):.0f}/s")
