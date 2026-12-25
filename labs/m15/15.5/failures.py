"""15.5 Lab: what retries and circuit breakers do to a fleet when one engine breaks, and when all of them are full.

Part 1: one of six engines starts failing every request instantly. Part 2: a 10-second traffic spike with clients that give
up after 3 s and retry.

    python labs/m15/15.5/failures.py         # Python only, about 20 seconds
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sim import Engine, Req, Sim, lognormal, pct, poisson  # noqa: E402


class Breaker:
    """Closed -> open after `fail` failures in a row; open -> half-open after `cool` seconds; half-open lets one request
    through: success closes it, failure opens it again."""
    def __init__(self, fail=3, cool=5.0): self.fail, self.cool, self.n, self.state, self.since = fail, cool, 0, "closed", 0.0

    def allows(self, now):
        if self.state == "open" and now - self.since >= self.cool:
            self.state = "half-open"
            return True
        return self.state == "closed"

    def result(self, ok, now):
        if ok:
            self.state, self.n = "closed", 0
        else:
            self.n += 1
            if self.state == "half-open" or self.n >= self.fail:
                self.state, self.since = "open", now


def broken_engine(retries, breaker, N=6, rate=60, seconds=60, bad_from=20, bad_to=45):
    """Least-loaded routing. A broken engine answers instantly with an error, so it always looks idle."""
    rng, sim = random.Random(0), Sim()
    es = [Engine(sim, chunk=512) for _ in range(N)]
    br = [Breaker() for _ in es]
    reqs, tried = [], [0]

    def send(r, attempt=0):
        now = sim.now
        ok = [i for i in range(N) if not breaker or br[i].allows(now)] or list(range(N))
        i = min(ok, key=lambda i: (es[i].load(), rng.random()))
        tried[0] += 1
        if i == 0 and bad_from <= now < bad_to:
            br[0].result(False, now)
            if attempt < retries:                 # exponential backoff with jitter
                sim.at(now + 0.05 * 1.5 ** attempt * rng.uniform(0.8, 1.2), send, r, attempt + 1)
            else:
                r.failed = True
        else:
            br[i].result(True, now)
            es[i].submit(r)

    for t in poisson(rng, rate, seconds):
        r = Req(t, lognormal(rng, 800, 0.6, 50, 8000), lognormal(rng, 150, 0.5, 10, 800))
        reqs.append(r)
        sim.at(t, send, r)
    sim.run()
    hit = [r for r in reqs if bad_from <= r.t < bad_to]
    return sum(r.failed for r in hit) / len(hit), tried[0] / len(reqs), pct([r.ttft for r in hit if not r.failed], 99) * 1e3


def spike(policy, N=4, seconds=120, base=36, peak=90, give_up=3.0):
    """Clients abandon a request that has no first token after `give_up` seconds. The engine doesn't notice: it still does
    the work. `policy`: none, immediate (retry at once, up to 5 times), backoff, budget (backoff, and retries at most 10%
    of requests), shed (backoff, and the router refuses work when the backlog exceeds about 1 s)."""
    rng, sim = random.Random(1), Sim()
    es = [Engine(sim, chunk=512) for _ in range(N)]
    users, attempts, wasted = [], [0], [0]
    retried = [0]

    def attempt(u, k):
        attempts[0] += 1
        e = min(es, key=lambda e: (e.tokens(), e.load()))
        if policy == "shed" and e.tokens() > 12_000:
            return again(u, k)
        r = Req(sim.now, u["prompt"], u["out"])
        r.extra = u
        e.submit(r)
        sim.at(sim.now + give_up, check, u, r, k)

    def check(u, r, k):
        if r.first == r.first:                    # not NaN: it got its first token in time
            u["ok"], u["ttft"] = sim.now, r.first - u["t"]
        else:
            wasted[0] += 1
            again(u, k)

    def again(u, k):
        if policy == "none" or k >= 5 or (policy == "budget" and retried[0] > 0.1 * len(users)):
            return
        retried[0] += 1
        delay = 0 if policy == "immediate" else 0.5 * 2 ** k * rng.uniform(0.5, 1.5)
        sim.at(sim.now + delay, attempt, u, k + 1)

    def arrive(u):
        users.append(u)
        attempt(u, 0)

    for a, b, rate in ((0, 20, base), (20, 30, peak), (30, seconds, base)):
        for t in poisson(rng, rate, b - a):
            sim.at(a + t, arrive, dict(t=a + t, prompt=lognormal(rng, 1000, 0.6, 50, 8000), out=lognormal(rng, 150, 0.5, 10, 800), ok=None))
    sim.run()
    good = lambda lo, hi: sum(u["ok"] is not None for u in users if lo <= u["t"] < hi) / max(1, sum(lo <= u["t"] < hi for u in users))
    recover = next((t for t in range(30, seconds, 5) if all(good(s, s + 5) > 0.95 for s in range(t, seconds, 5))), None)
    return good(20, 30), good(30, seconds), attempts[0] / len(users), wasted[0] / attempts[0], recover


if __name__ == "__main__":
    print("1. one of 6 engines fails every request for 25 s; least-loaded routing, 60 requests/s")
    print(f"   {'':<28}{'users who got an error':>24}{'attempts per request':>22}{'TTFT p99':>11}")
    for name, rt, br in (("no retry", 0, False), ("up to 3 retries", 3, False), ("breaker only", 0, True), ("3 retries + breaker", 3, True)):
        f, a, p = broken_engine(rt, br)
        print(f"   {name:<28}{f:>23.1%}{a:>22.2f}{p:>8.0f} ms")
    print("\n2. a 10 s spike to 2.5x traffic on 4 engines; clients give up on an attempt after 3 s without a token")
    print(f"   {'retry policy':<34}{'served, spike':>15}{'served, after':>15}{'attempts/user':>15}{'work thrown away':>18}{'recovered at':>14}")
    for name, p in (("no retries", "none"), ("immediate, up to 5", "immediate"), ("exponential backoff + jitter", "backoff"),
                    ("backoff + 10% retry budget", "budget"), ("backoff + load shedding", "shed")):
        s, af, at, w, rec = spike(p)
        print(f"   {name:<34}{s:>14.0%}{af:>15.0%}{at:>15.2f}{w:>17.0%}{('t = ' + str(rec) + ' s') if rec else 'never':>14}")
