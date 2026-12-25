"""Shared by the Module 15 and 16 labs: a small discrete-event simulator of a fleet of continuous-batching engines.

One engine step takes   max(READ, PREFILL * prompt tokens in the step) + KV * decoding sequences.
READ is the time to read the weights once, PREFILL the compute per prompt token, KV the cache reads per running request
(3.4, 10.1). The defaults are first-order numbers for an 8B model in BF16 on an H100: they set the scale, not the truth.
"""
import heapq
import math
import random
from collections import OrderedDict, deque
from dataclasses import dataclass, field

READ, PREFILL, KV = 7e-3, 40e-6, 0.11e-3          # seconds
KV_BYTES = 131_072                                # per token: 2 * 32 layers * 1024 * 2 bytes


@dataclass(eq=False)
class Req:
    t: float                        # arrival
    prompt: int
    out: int
    session: int = -1
    todo: int = 0                   # prompt tokens still to prefill
    cached: int = 0
    first: float = math.nan
    last: float = math.nan
    n: int = 0
    gap: float = 0.0                # the longest wait between two tokens
    failed: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def ttft(self): return self.first - self.t

    @property
    def tpot(self): return (self.last - self.first) / max(1, self.n - 1)


class Engine:
    def __init__(self, sim, chunk=512, max_running=128, role="both", cache_tokens=0, speed=1.0):
        self.sim, self.chunk, self.max_running, self.role, self.speed = sim, chunk, max_running, role, speed
        self.waiting, self.running, self.busy, self.up = deque(), [], False, True
        self.cache, self.cache_tokens, self.used = OrderedDict(), cache_tokens, 0      # session -> tokens, LRU
        self.busy_time = self.prefilled = 0.0

    # what a router can see
    def load(self): return len(self.waiting) + len(self.running)
    def tokens(self): return sum(r.todo for r in self.waiting) + sum(r.todo for r in self.running)

    def hit(self, r):
        return min(self.cache.get(r.session, 0), r.prompt - 1)

    def remember(self, session, n):
        if self.cache_tokens and session >= 0:
            self.used += n - self.cache.pop(session, 0)
            self.cache[session] = n
            while self.used > self.cache_tokens:
                self.used -= self.cache.popitem(last=False)[1]

    def submit(self, r):
        if r.n == 0:
            r.cached = self.hit(r) if self.cache_tokens else 0
            r.todo = r.prompt - r.cached
        self.waiting.append(r)
        self.wake()

    def wake(self):
        if not self.busy and self.up and (self.waiting or self.running):
            self.busy = True
            self.step()

    def step(self):
        while self.waiting and len(self.running) < self.max_running:
            self.running.append(self.waiting.popleft())
        decode = [r for r in self.running if r.todo == 0]
        budget, work = self.chunk, []
        for r in self.running:
            if r.todo and budget > 0:
                k = min(r.todo, budget)
                work.append((r, k))
                budget -= k
        p = sum(k for _, k in work)
        dt = (max(READ, PREFILL * p) + KV * len(decode)) / self.speed
        self.busy_time += dt
        self.prefilled += p
        self.sim.at(self.sim.now + dt, self.finish, decode, work)

    def token(self, r, now):
        if r.n == 0:
            r.first = now
        else:
            r.gap = max(r.gap, now - r.last)
        r.last, r.n = now, r.n + 1

    def finish(self, decode, work):
        now = self.sim.now
        for r, k in work:
            r.todo -= k
            if r.todo == 0:
                self.token(r, now)
        for r in decode:
            self.token(r, now)
        for r in [r for r in self.running if r.todo == 0 and (r.n >= r.out or self.role == "prefill")]:
            self.running.remove(r)
            self.remember(r.session, r.prompt + r.n)
            self.sim.done(r, self)
        self.busy = False
        self.wake()


class Sim:
    def __init__(self):
        self.now, self.q, self.k, self.finished = 0.0, [], 0, []
        self.on_done = None

    def at(self, t, f, *a):
        self.k += 1
        heapq.heappush(self.q, (t, self.k, f, a))

    def done(self, r, engine):
        if self.on_done and self.on_done(r, engine):
            return
        self.finished.append(r)

    def run(self, until=math.inf):
        while self.q and self.q[0][0] <= until:
            self.now, _, f, a = heapq.heappop(self.q)
            f(*a)


def lognormal(rng, median, sigma, lo, hi):
    return int(max(lo, min(hi, rng.lognormvariate(math.log(median), sigma))))


def pct(xs, p):
    xs = sorted(xs)
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)] if xs else math.nan


def poisson(rng: random.Random, rate, seconds):
    t = 0.0
    while (t := t + rng.expovariate(rate)) < seconds:
        yield t
