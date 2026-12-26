"""16.5 Lab: fix the bottleneck five times and watch it move.

One GPU of the fleet simulator (labs/m15/sim.py), 4,000-token prompts and 250-token answers. Each row keeps all previous
fixes and adds one. The right side splits the GPU's time at the highest load that still meets the SLO.

    python labs/m16/16.5/migration.py            # Python only, about a minute
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m15"))
import sim as S  # noqa: E402

TTFT, TPOT, SECONDS = 2.0, 0.030, 90


class Timed(S.Engine):
    """The same engine, keeping an account of what each step was limited by."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.t = dict(weights=0.0, prefill=0.0, kv=0.0)

    def finish(self, decode, work):
        p = S.PREFILL * sum(k for _, k in work)
        self.t["weights" if S.READ >= p else "prefill"] += max(S.READ, p)
        self.t["kv"] += S.KV * len(decode)
        super().finish(decode, work)


def run(rate, cfg):
    S.READ, S.KV = 7e-3 * cfg["weights"], 0.11e-3 * 2.1 * cfg["kv"]          # 4,250 tokens of context against sim.py's 2,000
    rng, sim = random.Random(0), S.Sim()
    e, reqs = Timed(sim, chunk=cfg["chunk"], max_running=cfg["slots"]), []
    for t in S.poisson(rng, rate, SECONDS):
        p = S.lognormal(rng, 4000, 0.4, 100, 16000)
        r = S.Req(t, max(1, int(p * (1 - cfg["hit"]))), S.lognormal(rng, 250, 0.4, 20, 1000))
        reqs.append(r)
        sim.at(t, e.submit, r)
    sim.run()
    ok = sum(r.ttft <= TTFT and r.tpot <= TPOT for r in reqs) / len(reqs)
    late = sum(r.ttft > TTFT for r in reqs) >= sum(r.tpot > TPOT for r in reqs)
    return ok, e.t, sim.now, "TTFT" if late else "TPOT"


if __name__ == "__main__":
    cfg = dict(slots=8, chunk=10**9, hit=0.0, weights=1.0, kv=1.0)
    steps = [("start: 8 slots, whole prompts", {}), ("+ paged KV: 128 slots", dict(slots=128)), ("+ chunked prefill (512)", dict(chunk=512)),
             ("+ prefix cache, 80% hits", dict(hit=0.8)), ("+ FP8 weights", dict(weights=0.5)), ("+ FP8 KV cache", dict(kv=0.5))]
    print(f"one GPU, 4,000 + 250 tokens; SLO: TTFT <= {TTFT:.0f} s and TPOT <= {TPOT * 1e3:.0f} ms for 90% of requests\n")
    print(f"   {'':<32}{'req/s':>7}{'gain':>7}   {'prefill':>8}{'weights':>9}{'KV reads':>10}{'idle':>6}   {'breaks first':>12}")
    prev = None
    for name, change in steps:
        cfg |= change
        rate, best = 0.3, None
        while (r := run(rate, cfg))[0] >= 0.9:
            best, rate = (rate, r), rate * 1.06
        q, (_, t, wall, _) = best
        idle = max(0.0, 1 - sum(t.values()) / wall)
        print(f"   {name:<32}{q:>7.1f}{(q / prev if prev else 1):>6.2f}x   {t['prefill'] / wall:>8.0%}{t['weights'] / wall:>9.0%}{t['kv'] / wall:>10.0%}{idle:>6.0%}   {r[3]:>12}")
        prev = q
