"""10.10 Lab: one engine, three tenants, one of them greedy. First come first served against a virtual token counter.

The engine is the fleet simulator's (labs/m15/sim.py) with a different rule for who is admitted next. VTC (Sheng et al.,
OSDI 2024) keeps a counter per tenant of the service it has received, input tokens x 1 + output tokens x 2, and always
admits from the waiting tenant with the smallest counter.

    python labs/m10/10.10/fairness.py            # Python only, about 10 seconds
"""
import os
import random
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m15"))
from sim import Engine, Req, Sim, lognormal, pct, poisson  # noqa: E402

W_IN, W_OUT, SECONDS = 1, 2, 120


class Tenants(Engine):
    def __init__(self, sim, policy, limit=None, **kw):
        super().__init__(sim, **kw)
        self.policy, self.limit, self.count = policy, limit, {}
        self.service = {}                                  # tenant -> [(time, tokens served so far)]
        self.recent = {}

    def submit(self, r):
        t = r.session
        if self.policy == "rpm":                           # a fixed number of requests per tenant and minute
            q = self.recent.setdefault(t, deque())
            while q and q[0] < self.sim.now - 60:
                q.popleft()
            if len(q) >= self.limit:
                r.failed = True
                return
            q.append(self.sim.now)
        if self.policy == "vtc" and not any(x.session == t for x in [*self.waiting, *self.running]):
            # a tenant that was idle starts level with the least-served active one: no credit for time spent away
            active = {x.session for x in [*self.waiting, *self.running]}
            if active:
                self.count[t] = max(self.count.get(t, 0), min(self.count.get(a, 0) for a in active))
        super().submit(r)

    def step(self):
        if self.policy == "vtc" and self.waiting and len(self.running) < self.max_running:
            for _ in range(self.max_running - len(self.running)):       # choose who goes next, one free slot at a time
                if not self.waiting:
                    break
                t = min({r.session for r in self.waiting}, key=lambda t: self.count.get(t, 0))
                r = next(r for r in self.waiting if r.session == t)
                self.waiting.remove(r)
                self.running.append(r)
                self.charge(r, W_IN * r.prompt)                          # the prompt is charged on admission ...
            waiting, self.waiting = self.waiting, deque()                # (keep the base class from admitting FCFS)
            super().step()
            self.waiting = waiting
        else:
            super().step()

    def charge(self, r, n):
        self.count[r.session] = self.count.get(r.session, 0) + n

    def token(self, r, now):
        super().token(r, now)
        if self.policy == "vtc":
            self.charge(r, W_OUT)                                        # ... and output tokens as they are made
        s = self.service.setdefault(r.session, [])
        s.append((now, (s[-1][1] if s else 0) + W_OUT + (W_IN * r.prompt if r.n == 1 else 0)))


def run(policy, limit=None):
    rng, sim = random.Random(0), Sim()
    e = Tenants(sim, policy, limit, max_running=48)
    # tenants: 0 and 1 are ordinary; 2 sends 12x as many requests from second 30 to 90
    reqs = []
    for t, rate, a, b in ((0, 1.5, 0, SECONDS), (1, 1.5, 0, SECONDS), (2, 1.5, 0, 30), (2, 18, 30, 90), (2, 1.5, 90, SECONDS)):
        for x in poisson(rng, rate, b - a):
            r = Req(a + x, lognormal(rng, 1000, 0.6, 50, 8000), lognormal(rng, 250, 0.5, 10, 1500), session=t)
            reqs.append(r)
            sim.at(r.t, e.submit, r)
    sim.run()
    in_burst = lambda t: [r.ttft for r in reqs if r.session == t and 30 <= r.t < 90 and not r.failed]
    at = lambda t, x: next((v for y, v in reversed(e.service.get(t, [])) if y <= x), 0)
    served = [(at(t, 90) - at(t, 30)) / 60 for t in range(3)]
    return dict(quiet=in_burst(0) + in_burst(1), greedy=in_burst(2), served=served, end=max(r.last for r in reqs if not r.failed),
                refused=[sum(r.failed for r in reqs if r.session == t) for t in range(3)], work=e.busy_time / max(r.last for r in reqs if not r.failed))


if __name__ == "__main__":
    print("one engine; tenants A and B send 1.5 requests/s each; tenant C sends 18/s from second 30 to 90\n")
    print(f"   {'policy':<26}{'A, B: TTFT p50':>16}{'p99':>9}{'C: TTFT p50':>13}{'p99':>9}   {'service/s in the burst: A, B, C':>33}{'refused':>9}{'all done':>10}")
    for name, pol, lim in (("first come, first served", "fcfs", None), ("30 requests/min per tenant", "rpm", 30), ("120 requests/min", "rpm", 120), ("virtual token counter", "vtc", None)):
        r = run(pol, lim)
        q, g = r["quiet"], r["greedy"]
        print(f"   {name:<26}{pct(q, 50):>14.2f} s{pct(q, 99):>7.2f} s{pct(g, 50):>11.2f} s{pct(g, 99):>7.2f} s   "
              + "".join(f"{x:>11,.0f}" for x in r["served"]) + f"{sum(r['refused']):>9}{r['end']:>8.0f} s")
