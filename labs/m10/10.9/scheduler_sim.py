"""10.9 Lab: why requests take hours under load.

A small discrete-event model of a vLLM-style engine: a fixed pool of 16-token KV blocks, continuous batching,
chunked prefill, FCFS admission, and recompute preemption (the victim is the most recently admitted running
request, which goes back to the FRONT of the waiting queue with its KV thrown away).

It runs the same 30-minute bursty workload under seven policies and prints latency, preemptions and wasted work.

    python labs/m10/10.9/scheduler_sim.py            # the table
    python labs/m10/10.9/scheduler_sim.py --trace    # also print queue length over time for two policies
"""
import argparse
import math
import random
from dataclasses import dataclass

BLOCK = 16
KV_BLOCKS = 2_400            # 38,400 tokens of KV: a small GPU, or a big model on a big one
MAX_SEQS = 48                # max_num_seqs
TOKEN_BUDGET = 4_096         # max tokens scheduled per step (chunked prefill)

# step cost (ms): fixed overhead + per prefill token + per decoding sequence
T_STEP, T_PREFILL_TOK, T_DECODE_SEQ = 12.0, 0.06, 0.25
# offloading preempted KV to CPU (9.8): ms per token to copy it back
T_RELOAD_TOK = 0.003

SIM_MS = 30 * 60 * 1000      # 30 simulated minutes of arrivals
BASE_RATE, BURST_RATE = 1.6, 2.6   # requests per second outside and during the burst


@dataclass
class Req:
    rid: int
    arrive: float
    prompt: int
    output: int
    computed: int = 0         # tokens whose KV is in HBM
    generated: int = 0
    blocks: int = 0
    first_token: float | None = None
    done: float | None = None
    preemptions: int = 0
    offloaded: int = 0        # tokens whose KV waits in CPU memory
    started: float | None = None
    enqueued: float = 0.0     # when it last joined the waiting queue
    queued: float = 0.0       # total time spent waiting, across every stay in the queue

    @property
    def target(self) -> int:  # tokens that must have KV before the next decode
        return self.prompt + self.generated


def workload(seed: int = 1):
    """Bursty traffic: mostly short chats, plus a burst of long-document requests between minutes 8 and 14."""
    rng = random.Random(seed)
    t, reqs, rid = 0.0, [], 0
    while t < SIM_MS:
        burst = 8 * 60_000 <= t < 14 * 60_000
        rate = (BURST_RATE if burst else BASE_RATE) / 1000  # requests per ms
        t += rng.expovariate(rate)
        if burst and rng.random() < 0.35:
            prompt, out = rng.randint(6_000, 16_000), rng.randint(200, 1_200)
        else:
            prompt, out = int(rng.lognormvariate(6.5, 0.8)), int(rng.lognormvariate(5.3, 0.9))
        reqs.append(Req(rid, t, max(16, min(prompt, 30_000)), max(4, min(out, 4_000))))
        rid += 1
    return reqs


def blocks_for(tokens: int) -> int:
    return math.ceil(tokens / BLOCK)


def run(policy: str, reqs: list[Req], trace: bool = False):
    reqs = [Req(r.rid, r.arrive, r.prompt, r.output) for r in reqs]
    pending = list(reqs)                     # not yet arrived, sorted by arrival
    waiting: list[Req] = []
    running: list[Req] = []
    rejected: list[Req] = []
    free = KV_BLOCKS
    now, i = 0.0, 0
    recomputed = 0
    useful_prefill = 0
    samples = []

    def release(r: Req):
        nonlocal free
        free += r.blocks
        r.blocks = 0

    while i < len(pending) or waiting or running:
        if not waiting and not running and i < len(pending):
            now = max(now, pending[i].arrive)
        while i < len(pending) and pending[i].arrive <= now:
            r = pending[i]
            i += 1
            if policy == "shed" and estimated_wait(waiting, running) > 60_000:
                rejected.append(r)            # 429: try another replica, or come back later
            elif policy == "cap8k" and r.prompt > 8_192:
                rejected.append(r)            # --max-model-len 8192: long documents go to another pool
            else:
                r.enqueued = r.arrive         # it has been waiting since it arrived, mid-step or not
                waiting.append(r)

        # 1. decode: every running request whose prompt is fully computed needs room for one more token
        decoders = [r for r in running if r.computed >= r.target]
        for r in list(decoders):
            if r not in running:
                continue
            need = blocks_for(r.target + 1) - r.blocks
            while need > free and running:
                victim = running.pop()        # the most recently admitted request loses
                victim.preemptions += 1
                if policy == "offload":
                    victim.offloaded = victim.computed
                else:
                    recomputed += victim.computed
                victim.computed = 0
                release(victim)
                victim.enqueued = now
                waiting.insert(0, victim)     # back to the front of the queue
                if victim is r:
                    break
            if r in running:
                r.blocks += need
                free -= need

        budget = TOKEN_BUDGET - sum(1 for r in running if r.computed >= r.target)
        prefill_tokens = 0
        reload_ms = 0.0

        # 2. continue chunked prefills that are already running
        for r in running:
            if r.computed < r.target and budget > 0:
                chunk = min(budget, r.target - r.computed)
                r.computed += chunk
                budget -= chunk
                prefill_tokens += chunk

        # 3. admit from the front of the queue (FCFS: a request that doesn't fit blocks everyone behind it)
        j = 0
        while j < len(waiting) and len(running) < MAX_SEQS and budget > 0:
            r = waiting[j]
            need = blocks_for(r.target + 1)
            headroom = int(0.15 * KV_BLOCKS) if policy == "watermark" else 0
            if need + headroom > free:
                if policy == "skip" and j < 64:   # look past a request that doesn't fit, up to 64 deep
                    j += 1
                    continue
                break
            waiting.pop(j)
            r.blocks, free = need, free - need
            if r.started is None:
                r.started = now
            r.queued += now - r.enqueued
            if policy == "offload" and r.offloaded:
                reload_ms += r.offloaded * T_RELOAD_TOK
                r.computed, r.offloaded = r.offloaded, 0
            chunk = min(budget, r.target - r.computed)
            r.computed += chunk
            budget -= chunk
            prefill_tokens += chunk
            running.append(r)

        n_dec = sum(1 for r in decoders if r in running)
        step = T_STEP + T_PREFILL_TOK * prefill_tokens + T_DECODE_SEQ * n_dec + reload_ms
        now += step

        # 4. emit tokens and retire finished requests
        for r in list(running):
            if r.computed >= r.target and r in decoders:
                r.generated += 1
                r.computed += 1
                if r.first_token is None:
                    r.first_token = now
                if r.generated >= r.output:
                    r.done = now
                    running.remove(r)
                    release(r)
        useful_prefill += prefill_tokens
        if trace and (not samples or now - samples[-1][0] >= 60_000):
            samples.append((now, len(waiting), len(running), 1 - free / KV_BLOCKS))

    return reqs, rejected, recomputed, useful_prefill, samples


def estimated_wait(waiting, running) -> float:
    # rough: queued prompt tokens at the prefill rate, plus a decode tail
    return sum(r.prompt for r in waiting) * T_PREFILL_TOK * 1.5 + len(waiting) * 150


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()
    base = workload()
    total_prompt = sum(r.prompt for r in base)
    print(f"{len(base)} requests over 30 min, {total_prompt / 1e6:.1f} M prompt tokens; "
          f"KV pool {KV_BLOCKS} blocks = {KV_BLOCKS * BLOCK:,} tokens\n")
    print(f"{'policy':<11}{'served':>7}{'shed':>6}{'p50 e2e':>10}{'p99 e2e':>10}{'max e2e':>10}{'p99 queue':>11}"
          f"{'preempt':>9}{'recomputed':>12}")
    traces = {}
    for policy in ("recompute", "offload", "watermark", "skip", "cap8k", "shed", "fcfs-light"):
        reqs = base
        if policy == "fcfs-light":   # the same engine with 25% less traffic: is it the scheduler or the load?
            reqs = [r for r in base if r.rid % 4]
        out, rejected, recomputed, prefill, samples = run("recompute" if policy == "fcfs-light" else policy, reqs, args.trace)
        done = [r for r in out if r.done is not None and r not in rejected]
        e2e = [(r.done - r.arrive) / 1000 for r in done]
        queue = [r.queued / 1000 for r in done]      # all time spent waiting, including after preemptions
        pre = sum(r.preemptions for r in out)
        print(f"{policy:<11}{len(done):>7}{len(rejected):>6}{pct(e2e, 50):>9.1f}s{pct(e2e, 99):>9.0f}s{max(e2e):>9.0f}s"
              f"{pct(queue, 99):>10.0f}s{pre:>9}{100 * recomputed / max(prefill, 1):>11.0f}%")
        traces[policy] = samples
    if args.trace:
        for policy in ("recompute", "offload"):
            print(f"\n{policy}: minute, waiting, running, KV used")
            for t, w, r, kv in traces[policy][::2]:
                print(f"  {t / 60_000:5.0f}  {w:5}  {r:4}  {kv:5.0%}")


if __name__ == "__main__":
    main()
