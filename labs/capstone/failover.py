"""Capstone C.3: send steady traffic through a router, kill one server halfway, and count what the users notice.

Starts everything itself: two copies of the lab server on ports 8001 and 8002, and router.py on port 9000.

    python labs/capstone/failover.py             # GPU recommended; under a minute
"""
import argparse
import asyncio
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "m13"))
from bench import one_rate  # noqa: E402
from loadgen import summary  # noqa: E402

SERVER = os.path.join(HERE, "..", "m13", "13.3", "serve.py")


def start(*cmd):
    return subprocess.Popen([sys.executable, *cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait(url, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        try:
            return urllib.request.urlopen(url, timeout=2).read()
        except OSError:
            time.sleep(0.5)
    raise SystemExit(f"{url} did not come up")


async def main():
    procs = [start(SERVER, "--port", str(p), "--enable-prefix-caching", "--num-blocks", "2048") for p in (8001, 8002)]
    procs.append(start(os.path.join(HERE, "router.py"), "--port", "9000", "--servers", "http://127.0.0.1:8001", "http://127.0.0.1:8002"))
    try:
        for p in (8001, 8002, 9000):
            wait(f"http://127.0.0.1:{p}/health")
        load = argparse.Namespace(url="http://127.0.0.1:9000", seconds=4, tenants=8, system_words=800, user_words=60, max_tokens=64)
        await one_rate(load, "smollm2-135m", 4, seed=1)                          # warm-up
        load.seconds = 20
        task = asyncio.create_task(one_rate(load, "smollm2-135m", 4, seed=2))
        await asyncio.sleep(10)
        procs[0].kill()
        killed = time.perf_counter()
        recs, wall = await task
        cut = [r for r in recs if not r.error and r.tokens == 0]                 # the stream broke before its usage report
        lost = [r for r in recs if r.error]
        print(f"{len(recs)} requests at 4/s through the router; server 1 killed after 10 s")
        for name, part in (("before", [r for r in recs if r.scheduled < killed]), ("after", [r for r in recs if r.scheduled >= killed])):
            s = summary([r for r in part if r not in cut], 10)
            print(f"   sent {name:<7}{len(part):>4} requests   no answer: {sum(r in lost for r in part)}   cut off mid-answer: {sum(r in cut for r in part)}"
                  f"   TTFT p50 {s['ttft50']:.0f} ms, p95 {s['ttft95']:.0f} ms")
        print("\nGET /router\n" + urllib.request.urlopen("http://127.0.0.1:9000/router").read().decode())
    finally:
        for p in procs:
            p.kill()


if __name__ == "__main__":
    asyncio.run(main())
