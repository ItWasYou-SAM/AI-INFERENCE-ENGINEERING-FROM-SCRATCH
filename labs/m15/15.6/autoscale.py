"""15.6 Lab: scale a fleet up and down on three different signals, through a one-hour morning ramp.

A new replica is not free: the node, the image and the weights take START seconds, and its caches are cold.

    python labs/m15/15.6/autoscale.py         # Python only, about a minute
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sim import Engine, Req, Sim, lognormal, pct  # noqa: E402

MINUTES, EVERY, MIN, MAX, DOWN_WAIT = 60, 15, 2, 12, 300
OUT_PER_REQ = 150


def traffic(minute):
    """Requests per second: quiet, a ramp from minute 10 to 25, a plateau, a sudden burst at 40, then quiet."""
    if minute < 10: return 10
    if minute < 25: return 10 + 60 * (minute - 10) / 15
    if minute < 40: return 70
    if minute < 43: return 100
    return max(10, 70 - 6 * (minute - 43))


def run(signal, start_s, fixed=None, seed=0):
    rng, sim = random.Random(seed), Sim()
    fleet = [Engine(sim, max_running=48) for _ in range(fixed or MIN)]
    pending, reqs, trace, used = [0], [], [], [0.0]
    low_since = [None]

    def new_engine():
        pending[0] -= 1
        fleet.append(Engine(sim, max_running=48))

    def arrive():
        r = Req(sim.now, lognormal(rng, 1000, 0.6, 50, 8000), lognormal(rng, OUT_PER_REQ, 0.5, 10, 800))
        reqs.append(r)
        min(fleet, key=lambda e: (e.load(), e.tokens())).submit(r)
        nxt = sim.now + rng.expovariate(traffic(sim.now / 60))
        if nxt < MINUTES * 60:
            sim.at(nxt, arrive)

    last = {}

    def control():
        n = len(fleet)
        used[0] += (n + pending[0]) * EVERY                                   # starting replicas are paid for too
        waiting, running = sum(len(e.waiting) for e in fleet), sum(len(e.running) for e in fleet)
        busy = sum(e.busy_time - last.get(e, 0.0) for e in fleet) / (n * EVERY)
        last.update({e: e.busy_time for e in fleet})
        trace.append((sim.now / 60, n, waiting))
        if fixed is None:
            want = {"gpu": n * busy / 0.70,                                   # "keep utilization at 70%"
                    "queue": n * max(1, waiting / 10) if waiting > 10 else running / 36 if running < 0.6 * 36 * n else n,
                    "concurrency": (waiting + running) / 30}[signal]          # 30 requests in flight per replica
            want = max(MIN, min(MAX, math.ceil(want - 0.05)))
            if want > n + pending[0]:
                for _ in range(want - n - pending[0]):
                    pending[0] += 1
                    sim.at(sim.now + start_s, new_engine)
                low_since[0] = None
            elif want < n and not pending[0]:                                 # scale down slowly, one at a time
                low_since[0] = low_since[0] or sim.now
                if sim.now - low_since[0] >= DOWN_WAIT:
                    e = min(fleet, key=Engine.load)
                    fleet.remove(e)                                           # it finishes what it has, and gets no more
                    low_since[0] = sim.now
            else:
                low_since[0] = None
        if sim.now < MINUTES * 60:
            sim.at(sim.now + EVERY, control)

    sim.at(0, arrive)
    sim.at(0, control)
    sim.run()
    ok = sum(r.ttft <= 1.0 for r in reqs) / len(reqs)
    return dict(ok=ok, p99=pct([r.ttft for r in reqs], 99), gpu_h=used[0] / 3600, peak=max(n for _, n, _ in trace), trace=trace)


if __name__ == "__main__":
    print("one hour, 10 to 70 requests/s with a burst to 100; target: first token within 1 s\n")
    print(f"   {'scaling signal':<34}{'start-up':>9}{'within 1 s':>12}{'TTFT p99':>11}{'peak fleet':>12}{'GPU-hours':>11}")
    rows = [("none: 12 replicas all hour", "x", 0, 12), ("none: 6 replicas all hour", "x", 0, 6)]
    rows += [(n, s, t, None) for t in (180,) for n, s in (("GPU utilization at 70%", "gpu"), ("queue depth over 10 per replica", "queue"),
                                                         ("requests in flight, 30 per replica", "concurrency"))]
    rows += [("requests in flight, 30 per replica", "concurrency", t, None) for t in (30, 600)]
    for name, sig, t, fx in rows:
        r = run(sig, t, fx)
        print(f"   {name:<34}{(str(t) + ' s') if fx is None else '-':>9}{r['ok']:>11.1%}{r['p99']:>9.1f} s{r['peak']:>12}{r['gpu_h']:>11.1f}", flush=True)
