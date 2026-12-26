"""Capstone C.2 and C.3: one benchmark for every variant, and a report that others can reproduce.

    python labs/capstone/bench.py run --url http://127.0.0.1:8000 --name baseline --note "python serve.py --port 8000"
    python labs/capstone/bench.py run --url http://127.0.0.1:8000 --name prefix-cache --note "... --enable-prefix-caching"
    python labs/capstone/bench.py report            # results/*.json -> results/report.md

`run` replays the same conversations at each request rate (open loop, 13.4), looks for the highest rate that meets the SLO,
and stores everything, including per-request timestamps. `report` compares the variants.
"""
import argparse
import asyncio
import datetime
import glob
import json
import os
import platform
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "m13"))
from loadgen import send, summary, words  # noqa: E402


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def power():
    """Laptops run slower on battery: the report has to say so."""
    ac = [open(f).read().strip() for f in glob.glob("/sys/class/power_supply/*/online")]
    return "" if not ac else "AC power" if "1" in ac else "on battery"


def environment():
    return dict(date=datetime.date.today().isoformat(), gpu=sh("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"),
                cpu=next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "") if os.path.exists("/proc/cpuinfo") else platform.processor(),
                os=platform.platform(terse=True), power=power(), commit=sh("git", "-C", HERE, "rev-parse", "--short", "HEAD"))


async def one_rate(a, model, rate, seed):
    """Poisson arrivals. Each request belongs to one of `--tenants` tenants, whose long system prompt it shares."""
    rng = random.Random(seed)
    systems = [words(random.Random(1000 + t), a.system_words) for t in range(a.tenants)]
    t0, due, tasks = time.perf_counter() + 0.05, 0.0, []
    while (due := due + rng.expovariate(rate)) < a.seconds:
        tenant = rng.randrange(a.tenants)
        text = systems[tenant] + " " + words(rng, max(5, int(rng.lognormvariate(0, 0.6) * a.user_words)))
        out = max(8, int(rng.lognormvariate(0, 0.4) * a.max_tokens))
        await asyncio.sleep(max(0.0, t0 + due - time.perf_counter()))
        tasks.append(asyncio.create_task(send(a.url, model, text, out, t0 + due, {"X-Session-ID": f"tenant-{tenant}"})))
    recs = list(await asyncio.gather(*tasks))
    return recs, time.perf_counter() - t0


async def run(a):
    import urllib.request
    model = json.loads(urllib.request.urlopen(a.url + "/v1/models").read())["data"][0]["id"]
    await one_rate(argparse.Namespace(**vars(a) | dict(seconds=4)), model, 4, seed=999)                 # warm-up
    rows, raw = [], []
    print(f"{a.name}: {model} at {a.url}\n{'req/s':>7}{'tok/s':>8}{'TTFT p50':>10}{'TTFT p99':>10}{'TPOT p50':>10}{'TPOT p99':>10}{'in SLO':>8}{'errors':>8}")
    for q in a.rates:
        recs, wall = await one_rate(a, model, q, seed=int(q * 100))
        s = summary(recs, wall, a.slo_ttft / 1e3, a.slo_tpot / 1e3) | dict(rate=q)
        rows.append(s)
        raw.append([dict(due=r.scheduled, sent=r.sent, first=r.times[0], last=r.times[-1], tokens=r.tokens) if not r.error else dict(due=r.scheduled, error=r.error) for r in recs])
        print(f"{q:>7.1f}{s['tok_s']:>8,.0f}{s['ttft50']:>8.0f}ms{s['ttft99']:>8.0f}ms{s['tpot50']:>8.1f}ms{s['tpot99']:>8.1f}ms{s['attain']:>8.0%}{s['errors']:>8}", flush=True)
        await asyncio.sleep(a.cooldown)
    good = [s for s in rows if s["attain"] >= a.share]
    print(f"   highest tested rate with {a.share:.0%} within the SLO: {max((s['rate'] for s in good), default=0)} req/s")
    os.makedirs(a.out, exist_ok=True)
    keep = {k: v for k, v in vars(a).items() if k not in ("cmd", "out", "url")}
    json.dump(dict(model=model, env=environment(), settings=keep, rows=rows, raw=raw), open(os.path.join(a.out, a.name + ".json"), "w"))


def report(a):
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out, "*.json")), key=os.path.getmtime)]
    s, e = runs[0]["settings"], runs[0]["env"]
    same = all({k: v for k, v in r["settings"].items() if k not in ("name", "note")} == {k: v for k, v in s.items() if k not in ("name", "note")} for r in runs)
    out = [f"# Benchmark: {runs[0]['model']}", "", f"{e['date']} · {e['gpu']} · {e['cpu']} · {e['os']}{' · ' + e['power'] if e.get('power') else ''} · lab commit {e['commit']}", "",
           f"**Workload:** open loop, Poisson arrivals, {s['seconds']:.0f} s per rate after a warm-up. {s['tenants']} tenants, each with a fixed system prompt of {s['system_words']} words; "
           f"user messages with a median of {s['user_words']} words; outputs with a median of {s['max_tokens']} tokens (EOS ignored).", "",
           f"**SLO:** TTFT ≤ {s['slo_ttft']:.0f} ms and TPOT ≤ {s['slo_tpot']:.0f} ms for {s['share']:.0%} of requests, measured by the client from the scheduled arrival.", "",
           "" if same else "**Warning: these runs did not use the same workload settings. Do not compare them.**\n",
           "| Variant | Highest rate in SLO | Output tok/s there | TTFT p50 / p99 | TPOT p50 / p99 |", "|---|---|---|---|---|"]
    for r in runs:
        ok = [x for x in r["rows"] if x["attain"] >= r["settings"]["share"]]
        b = max(ok, key=lambda x: x["rate"]) if ok else None
        out.append(f"| {r['settings']['name']} | " + (f"{b['rate']} req/s | {b['tok_s']:,.0f} | {b['ttft50']:.0f} / {b['ttft99']:.0f} ms | {b['tpot50']:.1f} / {b['tpot99']:.1f} ms |" if b else "none | | | |"))
    for r in runs:
        out += ["", f"## {r['settings']['name']}", "", f"`{r['settings']['note']}`", "", "| Offered | Completed | Output tok/s | TTFT p50 / p99 | TPOT p50 / p99 | In SLO | Goodput | Errors |", "|---|---|---|---|---|---|---|---|"]
        out += [f"| {x['rate']} req/s | {x['n'] - x['errors']} | {x['tok_s']:,.0f} | {x['ttft50']:.0f} / {x['ttft99']:.0f} ms | {x['tpot50']:.1f} / {x['tpot99']:.1f} ms | {x['attain']:.0%} | {x['goodput']:.1f}/s | {x['errors']} |" for x in r["rows"]]
    out += ["", "Raw per-request timestamps are in the JSON files next to this report.", ""]
    path = os.path.join(a.out, "report.md")
    open(path, "w").write("\n".join(out))
    print("\n".join(out[:12 + len(runs)]) + f"\n\n(written to {os.path.relpath(path)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8000")
    r.add_argument("--name", required=True)
    r.add_argument("--note", default="", help="the exact command that started the server")
    r.add_argument("--rates", type=float, nargs="+", default=[2, 4, 6, 8, 10, 12, 14])
    r.add_argument("--seconds", type=float, default=20)
    r.add_argument("--tenants", type=int, default=8)
    r.add_argument("--system-words", type=int, default=800)
    r.add_argument("--user-words", type=int, default=60)
    r.add_argument("--max-tokens", type=int, default=64)
    r.add_argument("--slo-ttft", type=float, default=300)
    r.add_argument("--slo-tpot", type=float, default=30)
    r.add_argument("--share", type=float, default=0.95)
    r.add_argument("--cooldown", type=float, default=4)
    p = sub.add_parser("report")
    for q in (r, p):
        q.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    asyncio.run(run(a)) if a.cmd == "run" else report(a)
