"""10.7 Lab: a small load generator for any OpenAI-compatible server (this lab's server.py, vllm serve, SGLang, ...).

It keeps C requests in flight at once (closed loop), streams every response, and reports time to first token (TTFT), the gap
between tokens (ITL), end-to-end latency and output tokens per second, for each concurrency. Standard library only.

    python load_test.py --url http://127.0.0.1:8000 --model smollm2-135m --concurrency 1 4 16 64
    python load_test.py --url http://<gpu-box>:8000 --model Qwen/Qwen3-8B --concurrency 1 8 32 128

Each request asks for exactly --max-tokens tokens (ignore_eos), so runs are comparable; Module 13 does this properly.
"""
import argparse
import asyncio
import json
import random
import time
from urllib.parse import urlparse

WORDS = ("the kernel reads every weight from memory once per step so batching many requests shares that read across all of them "
         "while attention reads each request's own keys and values which grow with its context").split()


def prompt(rng: random.Random, n_words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


async def one_request(url, model, text, max_tokens):
    u = urlparse(url)
    reader, writer = await asyncio.open_connection(u.hostname, u.port or 80)
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
                       "temperature": 0, "stream": True, "ignore_eos": True}).encode()
    t0 = time.perf_counter()
    writer.write(f"POST /v1/chat/completions HTTP/1.1\r\nHost: {u.hostname}\r\nContent-Type: application/json\r\n"
                 f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
    await writer.drain()
    status = await reader.readline()
    if b" 200 " not in status:
        raise RuntimeError(f"server said {status!r}: {(await reader.read())[:300]!r}")
    times = []
    async for line in reader:                     # server-sent events; chunked encoding framing lines are skipped
        if not line.startswith(b"data: "):
            continue
        data = line[6:].strip()
        if data == b"[DONE]":
            break
        ch = json.loads(data)
        if ch.get("choices") and ch["choices"][0].get("delta", {}).get("content"):
            times.append(time.perf_counter())
    writer.close()
    return t0, times


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


async def run(url, model, concurrency, n, max_tokens, prompt_words, seed):
    rng = random.Random(seed)
    texts = [prompt(rng, prompt_words) for _ in range(n)]
    results, it = [], iter(texts)

    async def worker():
        for text in it:
            results.append(await one_request(url, model, text, max_tokens))

    t = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - t
    ttft = [(ts[0] - t0) * 1e3 for t0, ts in results if ts]
    itl = [(b - a) * 1e3 for _, ts in results for a, b in zip(ts, ts[1:])]
    e2e = [(ts[-1] - t0) for t0, ts in results if ts]
    toks = sum(len(ts) for _, ts in results)
    return dict(c=concurrency, n=len(results), tps=toks / wall, ttft50=pct(ttft, 50), ttft99=pct(ttft, 99),
                itl50=pct(itl, 50), itl99=pct(itl, 99), e2e50=pct(e2e, 50))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="smollm2-135m")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--requests", type=int, default=0, help="per concurrency level; default 4 x concurrency (at least 16)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--prompt-words", type=int, default=200)
    a = ap.parse_args()
    print(f"{a.url}  model {a.model}  prompt ~{a.prompt_words} words  {a.max_tokens} output tokens each (text chunks counted)\n")
    print(f"{'conc':>5}{'reqs':>6}{'out tok/s':>11}{'TTFT p50':>10}{'TTFT p99':>10}{'ITL p50':>9}{'ITL p99':>9}{'e2e p50':>9}")
    for c in a.concurrency:
        r = await run(a.url, a.model, c, a.requests or max(16, 4 * c), a.max_tokens, a.prompt_words, seed=c)
        print(f"{r['c']:>5}{r['n']:>6}{r['tps']:>11,.0f}{r['ttft50']:>8.0f}ms{r['ttft99']:>8.0f}ms"
              f"{r['itl50']:>7.1f}ms{r['itl99']:>7.1f}ms{r['e2e50']:>8.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
