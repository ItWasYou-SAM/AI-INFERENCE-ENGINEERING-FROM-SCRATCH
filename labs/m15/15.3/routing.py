"""15.3 Lab: five ways to pick a replica, on the same multi-turn chat traffic.

Eight engines (sim.py) with a prefix cache each. Every user holds a conversation: each turn resends the whole history plus
a new message, so the replica that served the last turn can skip almost all of the prefill, and any other one can't.

    python labs/m15/15.3/routing.py          # Python only, under a minute
"""
import bisect
import hashlib
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sim import Engine, Req, Sim, lognormal, pct, poisson  # noqa: E402

N, SECONDS, CACHE = 8, 240, 400_000              # engines, seconds of new conversations, cached tokens per engine
h = lambda s: int.from_bytes(hashlib.sha256(str(s).encode()).digest()[:8], "big")


class RoundRobin:
    i = -1
    def pick(self, r, es):
        self.i += 1
        return es[self.i % len(es)]


class PowerOfTwo:
    def __init__(self): self.rng = random.Random(1)
    def pick(self, r, es):
        a, b = self.rng.sample(es, 2)
        return a if a.load() <= b.load() else b


class LeastLoaded:
    def pick(self, r, es): return min(es, key=Engine.load)


class ConsistentHash:
    """Each engine owns 160 points on a ring; a session goes to the next point clockwise."""
    def __init__(self, n): self.ring = sorted((h(f"{e}#{v}"), e) for e in range(n) for v in range(160))
    def pick(self, r, es):
        i = bisect.bisect(self.ring, (h(f"session {r.session}"), 0)) % len(self.ring)
        while not es[self.ring[i][1] % len(es)].up:
            i = (i + 1) % len(self.ring)
        return es[self.ring[i][1] % len(es)]


class KVAware:
    """The cheapest engine for THIS request: prefill work already queued there, plus the tokens it hasn't cached, plus a
    charge for every running request it would share steps with."""
    def pick(self, r, es): return min(es, key=lambda e: e.tokens() + r.prompt - e.hit(r) + 100 * e.load())


POLICIES = {"round robin": RoundRobin, "power of two": PowerOfTwo, "least loaded": LeastLoaded,
            "consistent hash": lambda: ConsistentHash(N), "kv-aware": KVAware}


def run(policy, starts, seed=3, heavy=0.0):
    """starts: new conversations per second. heavy: the share of them that are agents with 10x longer messages."""
    rng, sim = random.Random(seed), Sim()
    es = [Engine(sim, chunk=512, cache_tokens=CACHE) for _ in range(N)]
    p, reqs = policy(), []

    def turn(sid, left, history, scale, r2):
        msg = lognormal(r2, 150, 0.8, 10, 4000) * scale
        r = Req(sim.now, history + msg, lognormal(r2, 200, 0.5, 10, 1500), session=sid)
        r.extra = dict(left=left, scale=scale, rng=r2)
        reqs.append(r)
        p.pick(r, es).submit(r)

    def done(r, e):
        x = r.extra
        if x["left"] > 1:                         # think, then send the next turn with the whole history
            sim.at(sim.now + x["rng"].expovariate(1 / 8), turn, r.session, x["left"] - 1, r.prompt + r.out, x["scale"], x["rng"])

    sim.on_done = done
    for sid, t in enumerate(poisson(rng, starts, SECONDS)):
        r2 = random.Random(seed * 100_003 + sid)  # each conversation is the same whatever the policy does
        scale = 10 if r2.random() < heavy else 1
        sim.at(t, turn, sid, 1 + int(r2.expovariate(1 / 7)), 1500, scale, r2)      # 1,500-token system prompt
    sim.run()
    busy = [e.busy_time for e in es]
    return dict(n=len(reqs), hit=sum(r.cached for r in reqs) / sum(r.prompt for r in reqs), p50=pct([r.ttft for r in reqs], 50) * 1e3,
                p99=pct([r.ttft for r in reqs], 99) * 1e3, tpot=pct([r.tpot for r in reqs], 99) * 1e3,
                work=sum(e.prefilled for e in es), skew=max(e.prefilled for e in es) / (sum(e.prefilled for e in es) / N), busy=max(busy))


if __name__ == "__main__":
    for title, starts, heavy in (("everyday chat", 14, 0.0), ("the same, but 6% of conversations are agents with 10x longer messages", 9, 0.06)):
        print(f"{title}: {starts} new conversations/s on {N} engines")
        print(f"   {'policy':<17}{'requests':>9}{'cache hits':>12}{'prefilled':>12}{'TTFT p50':>11}{'TTFT p99':>12}{'TPOT p99':>11}{'busiest/avg':>13}")
        for name, pol in POLICIES.items():
            r = run(pol, starts, heavy=heavy)
            print(f"   {name:<17}{r['n']:>9,}{r['hit']:>11.0%}{r['work'] / 1e6:>10.1f} M{r['p50']:>8.0f} ms{r['p99']:>9,.0f} ms{r['tpot']:>8.1f} ms{r['skew']:>12.2f}x", flush=True)
        print()
