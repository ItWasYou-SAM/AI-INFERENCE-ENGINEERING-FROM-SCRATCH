"""13.3 Lab: the 10.7 server with vLLM's latency histograms added, under vLLM's metric names.

The 10.7 server already exports gauges and counters. This adds the four histograms an SLO needs (queue time, TTFT, inter-token
latency, end-to-end latency), in the Prometheus text format, with vLLM's own bucket boundaries. Dashboards and alert rules
written against this server therefore work on a real `vllm serve` unchanged.

    python labs/m13/13.3/serve.py --port 8000
    curl -s localhost:8000/metrics | grep -A3 'TYPE vllm:time_to_first'
"""
import asyncio
import bisect
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "m10", "10.7"))
import server as s107  # noqa: E402

LABEL = f'model_name="{s107.MODEL_NAME}"'


class Histogram:
    """Counts per bucket plus a sum. Prometheus buckets are cumulative: bucket le=x counts every observation <= x."""

    def __init__(self, name: str, buckets: list[float]):
        self.name, self.le = name, buckets
        self.counts, self.total, self.lock = [0] * (len(buckets) + 1), 0.0, threading.Lock()

    def observe(self, x: float):
        with self.lock:
            self.counts[bisect.bisect_left(self.le, x)] += 1
            self.total += x

    def text(self) -> str:
        with self.lock:
            out, acc = [f"# TYPE {self.name} histogram"], 0
            for le, c in zip([*map(str, self.le), "+Inf"], self.counts):
                acc += c
                out.append(f'{self.name}_bucket{{{LABEL},le="{le}"}} {acc}')
            return "\n".join([*out, f"{self.name}_sum{{{LABEL}}} {self.total}", f"{self.name}_count{{{LABEL}}} {acc}"]) + "\n"


# bucket boundaries from vllm/v1/metrics/buckets.py
TTFT_B = [.001, .005, .01, .02, .04, .06, .08, .1, .25, .5, .75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0]
ITL_B = [.01, .025, .05, .075, .1, .15, .2, .3, .4, .5, .75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0]
E2E_B = [.3, .5, .8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0]
H = {k: Histogram(f"vllm:{n}", b) for k, n, b in [
    ("queue", "request_queue_time_seconds", E2E_B), ("ttft", "time_to_first_token_seconds", TTFT_B),
    ("itl", "inter_token_latency_seconds", ITL_B), ("e2e", "e2e_request_latency_seconds", E2E_B)]}


def instrument(engine):
    """Wrap schedule() and step(): the engine code itself doesn't change."""
    schedule, step = engine.sched.schedule, engine.step
    started, seen = set(), {}

    def schedule_():
        import time
        batch = schedule()
        now = time.perf_counter()
        for r, _ in batch:
            if r.rid not in started:                    # first time it is scheduled: its queue wait is over
                started.add(r.rid)
                seen[r.rid] = (r, 0)
                H["queue"].observe(now - r.arrival)
        return batch

    def step_():
        finished = step()
        for rid, (r, n) in list(seen.items()):
            for i in range(n, len(r.token_times)):
                if i == 0:
                    H["ttft"].observe(r.token_times[0] - r.arrival)
                else:
                    H["itl"].observe(r.token_times[i] - r.token_times[i - 1])
            seen[rid] = (r, len(r.token_times))
        for r in finished:
            H["e2e"].observe(r.finish_time - r.arrival)
            seen.pop(r.rid, None)
            started.discard(r.rid)
        return finished

    engine.sched.schedule, engine.step = schedule_, step_


base_metrics = s107.Server.metrics


def metrics(self) -> str:
    lines = []
    for line in base_metrics(self).replace("mini:", "vllm:").splitlines():
        lines.append(line if line.startswith("#") else "{}{{{}}} {}".format(line.split()[0], LABEL, line.split()[1]))
    return "\n".join(lines) + "\n" + "".join(h.text() for h in H.values())


init = s107.Server.__init__


def server_init(self, engine, max_model_len):
    init(self, engine, max_model_len)
    instrument(engine)


s107.Server.metrics, s107.Server.__init__ = metrics, server_init

if __name__ == "__main__":
    asyncio.run(s107.main())
