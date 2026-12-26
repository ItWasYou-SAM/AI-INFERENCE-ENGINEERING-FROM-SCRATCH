"""Capstone C.1: ten checks that a server is ready to be measured. Works on any OpenAI-compatible server.

    python labs/capstone/smoke.py --url http://127.0.0.1:8000
"""
import argparse
import asyncio
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m13"))
from loadgen import send  # noqa: E402

NEEDED = ["num_requests_running", "num_requests_waiting", "kv_cache_usage_perc", "generation_tokens_total",
          "time_to_first_token_seconds_bucket", "inter_token_latency_seconds_bucket"]


def call(url, body=None):
    req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    a, failed = ap.parse_args(), 0

    def check(name, ok, note=""):
        nonlocal failed
        failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}{'  (' + note + ')' if note else ''}")

    check("GET /health answers 200", call(a.url + "/health")[0] == 200)
    model = json.loads(call(a.url + "/v1/models")[1])["data"][0]
    name = model["id"]
    check("GET /v1/models names a model", bool(name), f"{name}, max_model_len {model.get('max_model_len')}")
    ask = {"model": name, "messages": [{"role": "user", "content": "Name the capital of France."}], "max_tokens": 24, "temperature": 0}
    st, body = call(a.url + "/v1/chat/completions", ask)
    r = json.loads(body)
    text = r["choices"][0]["message"]["content"]
    check("a chat request returns text", st == 200 and bool(text.strip()), repr(text.strip()[:60]))
    check("... that makes sense", "Paris" in text)
    check("... and reports its token usage", r["usage"]["completion_tokens"] > 0 and r["usage"]["prompt_tokens"] > 0)
    again = json.loads(call(a.url + "/v1/chat/completions", ask)[1])["choices"][0]["message"]["content"]
    check("temperature 0 gives the same answer twice", again == text)
    rec = asyncio.run(send(a.url, name, "Count from one to twenty.", 32))
    check("streaming arrives in pieces", len(rec.times) > 5, f"{len(rec.times)} chunks, first after {rec.ttft * 1e3:.0f} ms")
    st, _ = call(a.url + "/v1/chat/completions", ask | {"max_tokens": 10_000_000})
    check("a request that is too long gets a 4xx, not a crash", 400 <= st < 500, f"status {st}")
    check("the server is still healthy after it", call(a.url + "/health")[0] == 200)
    metrics = call(a.url + "/metrics")[1]
    missing = [m for m in NEEDED if "vllm:" + m not in metrics]
    check("/metrics has what the dashboard needs", not missing, "missing: " + ", ".join(missing) if missing else f"{len(NEEDED)} metrics")
    print(f"\n{'ready to measure' if not failed else str(failed) + ' check(s) failed: fix these before you benchmark'}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
