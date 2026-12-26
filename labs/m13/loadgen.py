"""Shared by the Module 13 labs: an open-loop and closed-loop load generator for any OpenAI-compatible server, and the
metrics of 13.1 computed from its records. Standard library only.

Open loop: requests are sent at scheduled times, whatever the server is doing, like real users who don't know about each
other. Closed loop: C workers each send the next request when the previous one finishes, so a slow server gets fewer requests.
"""
import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

WORDS = ("the kernel reads every weight from memory once per step so batching many requests shares that read across all of them "
         "while attention reads each request's own keys and values which grow with its context").split()


@dataclass
class Record:
    scheduled: float                  # when the request was due (open loop) or sent (closed loop)
    sent: float = 0.0
    times: list[float] = field(default_factory=list)      # arrival time of each streamed chunk that had text
    tokens: int = 0                   # completion tokens, from the server's own usage report
    error: str = ""

    # every latency below is measured from the SCHEDULED time, so a late client can't hide the server's queue (13.4)
    @property
    def ttft(self): return self.times[0] - self.scheduled

    @property
    def e2e(self): return self.times[-1] - self.scheduled

    @property
    def tpot(self): return (self.times[-1] - self.times[0]) / max(1, self.tokens - 1)

    @property
    def itls(self): return [b - a for a, b in zip(self.times, self.times[1:])]


def words(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def pct(xs, p):
    """Nearest-rank percentile: the smallest value that at least p% of the samples do not exceed."""
    xs = sorted(xs)
    if not xs:
        return float("nan")
    return xs[max(0, min(len(xs) - 1, -int(-p / 100 * len(xs) // 1) - 1))]


async def send(url: str, model: str, text: str, max_tokens: int, scheduled: float | None = None, headers: dict | None = None) -> Record:
    u = urlparse(url)
    now = time.perf_counter()
    r = Record(scheduled=now if scheduled is None else scheduled, sent=now)
    try:
        reader, writer = await asyncio.open_connection(u.hostname, u.port or 80)
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
                           "temperature": 0, "stream": True, "ignore_eos": True,
                           "stream_options": {"include_usage": True}}).encode()
        extra = "".join(f"{k}: {v}\r\n" for k, v in (headers or {}).items())
        writer.write(f"POST /v1/chat/completions HTTP/1.1\r\nHost: {u.hostname}\r\nContent-Type: application/json\r\n{extra}"
                     f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
        await writer.drain()
        status = await reader.readline()
        if b" 200 " not in status:
            r.error = status.decode().strip()
            writer.close()
            return r
        async for line in reader:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            c = json.loads(data)
            if c.get("usage"):
                r.tokens = c["usage"]["completion_tokens"]
            if c.get("choices") and c["choices"][0].get("delta", {}).get("content"):
                r.times.append(time.perf_counter())
        writer.close()
    except OSError as e:
        r.error = repr(e)
    if not r.times and not r.error:
        r.error = "no text"
    return r


async def open_loop(url, model, rate, seconds, prompt_words, max_tokens, seed=0) -> tuple[list[Record], float]:
    """Poisson arrivals: exponential gaps with mean 1/rate."""
    rng = random.Random(seed)
    t0, due, tasks = time.perf_counter() + 0.05, 0.0, []
    while True:
        due += rng.expovariate(rate)
        if due > seconds:
            break
        await asyncio.sleep(max(0.0, t0 + due - time.perf_counter()))
        tasks.append(asyncio.create_task(send(url, model, words(rng, prompt_words), max_tokens, scheduled=t0 + due)))
    recs = await asyncio.gather(*tasks)
    return list(recs), time.perf_counter() - t0


async def closed_loop(url, model, concurrency, n, prompt_words, max_tokens, seed=0) -> tuple[list[Record], float]:
    rng = random.Random(seed)
    texts, recs = iter([words(rng, prompt_words) for _ in range(n)]), []

    async def worker():
        for t in texts:
            recs.append(await send(url, model, t, max_tokens))

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return recs, time.perf_counter() - t0


def summary(recs: list[Record], wall: float, slo_ttft: float | None = None, slo_tpot: float | None = None) -> dict:
    ok = [r for r in recs if not r.error]
    out = dict(n=len(recs), errors=len(recs) - len(ok), rps=len(ok) / wall, tok_s=sum(r.tokens for r in ok) / wall)
    for name, xs in (("ttft", [r.ttft for r in ok]), ("tpot", [r.tpot for r in ok]), ("e2e", [r.e2e for r in ok]),
                     ("itl", [x for r in ok for x in r.itls])):
        for p in (50, 95, 99):
            out[f"{name}{p}"] = pct(xs, p) * 1e3
    if slo_ttft is not None:
        good = [r for r in ok if r.ttft <= slo_ttft and r.tpot <= slo_tpot]
        out["attain"], out["goodput"] = len(good) / len(recs), len(good) / wall      # errors count as misses
    return out
