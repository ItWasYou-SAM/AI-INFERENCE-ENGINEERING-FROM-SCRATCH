"""13.4 Lab: load-test a server the way real traffic arrives, and find the highest rate that still meets its SLO.

Part 1 is a closed-loop test: C users who each wait for an answer before asking again.
Part 2 is an open-loop sweep: Poisson arrivals at a fixed rate, whatever the server does. It reports goodput (13.1): requests
per second that met both the TTFT and the TPOT target.

    python labs/m10/10.7/server.py --port 8000                      # terminal 1 (or: vllm serve <model>)
    python labs/m13/13.4/sweep.py --url http://127.0.0.1:8000       # terminal 2; about 5 minutes
"""
import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from loadgen import closed_loop, open_loop, summary  # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="smollm2-135m")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--rates", type=float, nargs="+", default=[4, 8, 10, 12, 16, 24])
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--prompt-words", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--slo-ttft", type=float, default=200, help="ms")
    ap.add_argument("--slo-tpot", type=float, default=30, help="ms")
    ap.add_argument("--cooldown", type=float, default=5, help="seconds between runs")
    a = ap.parse_args()
    await closed_loop(a.url, a.model, 8, 16, a.prompt_words, a.max_tokens, seed=99)          # warm-up, thrown away

    print(f"{a.url}, prompts of {a.prompt_words} words, {a.max_tokens} output tokens each\n")
    print("Part 1: closed loop")
    print(f"{'users':>6}{'req/s':>8}{'tok/s':>8}{'TTFT p50':>10}{'TTFT p99':>10}{'TPOT p50':>10}{'TPOT p99':>10}")
    for c in a.concurrency:
        s = summary(*await closed_loop(a.url, a.model, c, max(16, 4 * c), a.prompt_words, a.max_tokens, seed=c))
        print(f"{c:>6}{s['rps']:>8.1f}{s['tok_s']:>8,.0f}{s['ttft50']:>8.0f}ms{s['ttft99']:>8.0f}ms{s['tpot50']:>8.1f}ms{s['tpot99']:>8.1f}ms")
        await asyncio.sleep(a.cooldown)

    print(f"\nPart 2: open loop, Poisson arrivals for {a.seconds:.0f} s; SLO: TTFT <= {a.slo_ttft:.0f} ms and TPOT <= {a.slo_tpot:.0f} ms")
    print(f"{'offered':>8}{'done/s':>8}{'tok/s':>8}{'TTFT p50':>10}{'TTFT p99':>10}{'TPOT p50':>10}{'TPOT p99':>10}{'in SLO':>8}{'goodput':>9}")
    for q in a.rates:
        s = summary(*await open_loop(a.url, a.model, q, a.seconds, a.prompt_words, a.max_tokens, seed=int(q * 10)),
                    a.slo_ttft / 1e3, a.slo_tpot / 1e3)
        print(f"{q:>6.1f}/s{s['rps']:>8.1f}{s['tok_s']:>8,.0f}{s['ttft50']:>8.0f}ms{s['ttft99']:>8.0f}ms{s['tpot50']:>8.1f}ms"
              f"{s['tpot99']:>8.1f}ms{100 * s['attain']:>7.0f}%{s['goodput']:>7.1f}/s", flush=True)
        await asyncio.sleep(a.cooldown)


if __name__ == "__main__":
    asyncio.run(main())
