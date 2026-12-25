"""13.3 Lab: a 100-line Prometheus. Scrapes /metrics every few seconds, keeps the samples, and evaluates the same
expressions a Grafana panel or an alert rule would: rate(counter[w]) and histogram_quantile(q, rate(bucket[w])).

Works on the lab server and on a real `vllm serve`, because they export the same names.

    python labs/m13/13.3/serve.py --port 8000 --num-blocks 600       # terminal 1: a small KV pool, so it can run out
    python labs/m13/13.3/watch.py --demo                             # terminal 2: also sends traffic that overloads it
"""
import argparse
import asyncio
import math
import os
import re
import sys
import time
import urllib.request
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from loadgen import open_loop, pct  # noqa: E402

LINE = re.compile(r'^([\w:]+)(?:\{(.*)\})?\s+(\S+)$')


def scrape(url: str) -> dict:
    """{name: value} for gauges and counters, {name_bucket: {le: value}} for histograms; label sets are summed."""
    out: dict = {}
    for line in urllib.request.urlopen(url + "/metrics", timeout=5).read().decode().splitlines():
        m = LINE.match(line)
        if line.startswith("#") or not m:
            continue
        name, labels, v = m[1], m[2] or "", float(m[3])
        le = re.search(r'le="([^"]+)"', labels)
        if le:
            b = out.setdefault(name, {})
            k = math.inf if le[1] == "+Inf" else float(le[1])
            b[k] = b.get(k, 0.0) + v
        else:
            out[name] = out.get(name, 0.0) + v
    return out


class Store:
    def __init__(self, window: float):
        self.window, self.samples = window, deque()

    def add(self, t, s):
        self.samples.append((t, s))
        while self.samples[0][0] < t - self.window - 0.5:
            self.samples.popleft()

    def rate(self, name) -> float:
        """Increase of a counter over the window, per second."""
        (t0, a), (t1, b) = self.samples[0], self.samples[-1]
        return (b.get(name, 0) - a.get(name, 0)) / (t1 - t0) if t1 > t0 else 0.0

    def quantile(self, q, name) -> float:
        """histogram_quantile: find the bucket holding the q-th observation, then interpolate linearly inside it."""
        a, b = self.samples[0][1].get(name + "_bucket", {}), self.samples[-1][1].get(name + "_bucket", {})
        inc = [(le, b[le] - a.get(le, 0.0)) for le in sorted(b)]
        if not inc or inc[-1][1] <= 0:
            return float("nan")
        rank, lo, below = q * inc[-1][1], 0.0, 0.0
        for le, c in inc:
            if c >= rank:
                return lo if le == math.inf else lo + (le - lo) * (rank - below) / (c - below)
            lo, below = le, c
        return lo


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="smollm2-135m")
    ap.add_argument("--every", type=float, default=3)
    ap.add_argument("--window", type=float, default=9)
    ap.add_argument("--ttft-slo", type=float, default=0.5, help="alert when p95 TTFT is above this many seconds ...")
    ap.add_argument("--for", dest="hold", type=float, default=6, help="... for this many seconds")
    ap.add_argument("--demo", action="store_true", help="send 15 s of light load, 20 s of overload, 15 s of light load")
    a = ap.parse_args()
    store, records = Store(a.window), []

    async def traffic():
        for i, (rate, secs) in enumerate([(2, 15), (12, 20), (2, 15)]):
            asyncio.create_task(keep(open_loop(a.url, a.model, rate, secs, 300, 96, seed=i)))
            await asyncio.sleep(secs)

    async def keep(coro):
        records.extend((await coro)[0])

    if a.demo:
        load = asyncio.create_task(traffic())  # noqa: F841
    print(f"{'t':>4}{'running':>9}{'waiting':>9}{'KV used':>9}{'preempt/s':>11}{'tok/s':>8}{'queue p95':>11}{'TTFT p95':>10}{'ITL p95':>9}")
    t0, over_since = time.time(), None
    while True:
        s = await asyncio.to_thread(scrape, a.url)
        now = time.time()
        store.add(now, s)
        p95 = store.quantile(.95, "vllm:time_to_first_token_seconds")
        over_since = (over_since or now) if p95 > a.ttft_slo else None
        firing = over_since is not None and now - over_since >= a.hold
        print(f"{now - t0:>4.0f}{s['vllm:num_requests_running']:>9.0f}{s['vllm:num_requests_waiting']:>9.0f}"
              f"{s['vllm:kv_cache_usage_perc']:>9.0%}{store.rate('vllm:num_preemptions_total'):>11.1f}"
              f"{store.rate('vllm:generation_tokens_total'):>8,.0f}{store.quantile(.95, 'vllm:request_queue_time_seconds'):>10.2f}s"
              f"{p95:>9.2f}s{store.quantile(.95, 'vllm:inter_token_latency_seconds') * 1e3:>7.0f}ms{'  ALERT: TTFT SLO' if firing else ''}",
              flush=True)
        if a.demo and now - t0 > 50 and not (s["vllm:num_requests_running"] or s["vllm:num_requests_waiting"]):
            break
        await asyncio.sleep(a.every)
    await asyncio.sleep(1)
    est, true = scrape(a.url), sorted(r.ttft for r in records if not r.error)
    whole = Store(1e9)
    whole.add(0, {})
    whole.add(1, est)
    print(f"\nwhole run, {len(true)} requests: p95 TTFT from the histogram {whole.quantile(.95, 'vllm:time_to_first_token_seconds'):.2f} s, "
          f"measured by the client {pct(true, 95):.2f} s")


if __name__ == "__main__":
    asyncio.run(main())
