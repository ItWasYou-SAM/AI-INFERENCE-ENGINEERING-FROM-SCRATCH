"""10.3 Lab: chunked prefill, on a real model (SmolLM2-135M, the mini engine of 10.8).

32 requests are decoding steadily. Then a 6,000-token prompt arrives. Without chunking, the step that prefills it
runs all 6,000 tokens at once, and every decoding user waits for it. With chunking, the prompt is cut into pieces that
fit a per-step token budget, and each piece rides along with the decodes.

    python chunked_prefill.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from workload import Config, Engine, Model, pct, prompt_of, warmup  # noqa: E402

LONG = 6000
DECODERS = 32


def run(model, chunked: bool, budget: int):
    rng = random.Random(5)
    eng = Engine(Config(num_blocks=4096, max_num_seqs=64, token_budget=budget, chunked_prefill=chunked), model)
    decoders = [eng.add_request(prompt_of(model.tok, 200, rng), 400, ignore_eos=True) for _ in range(DECODERS)]
    while any(len(r.output) < 20 for r in decoders):        # get them into a steady decode
        eng.step()
    mark = len(eng.steps)
    long = eng.add_request(prompt_of(model.tok, LONG, rng), 50, ignore_eos=True)
    while long.first_token_time is None:
        eng.step()
    for _ in range(10):
        eng.step()
    # the gap between consecutive tokens for each decoding user, for every gap that ends after the long prompt arrives
    gaps = [(b - a) * 1e3 for r in decoders for a, b in zip(r.token_times, r.token_times[1:]) if b > long.arrival]
    steps = eng.steps[mark:]
    prefill_steps = sum(1 for s in steps if s["prefill"])
    return dict(ttft=(long.first_token_time - long.arrival) * 1e3, gaps=gaps, prefill_steps=prefill_steps,
                normal=pct([(s["t1"] - s["t0"]) * 1e3 for s in eng.steps[mark - 10:mark]], 50))


def main():
    model = Model(4096)
    warmup(model)
    print(f"{DECODERS} requests decoding; a {LONG:,}-token prompt arrives. SmolLM2-135M on {model.device}.\n")
    print(f"{'config':<24}{'steps for prompt':>17}{'its TTFT':>10}{'decoders: p50 gap':>19}{'max gap':>9}")
    for name, chunked, budget in (("no chunking", False, 8192), ("chunked, budget 2048", True, 2048),
                                  ("chunked, budget 512", True, 512), ("chunked, budget 256", True, 256)):
        r = run(model, chunked, budget)
        print(f"{name:<24}{r['prefill_steps']:>17}{r['ttft']:>8.0f}ms{pct(r['gaps'], 50):>17.1f}ms{max(r['gaps']):>7.0f}ms")
    print(f"\n(a decode-only step with {DECODERS} requests takes about {r['normal']:.0f} ms here)")


if __name__ == "__main__":
    main()
