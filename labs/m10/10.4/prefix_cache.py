"""10.4 Lab, part 1: prefix caching on a real model (SmolLM2-135M, the mini engine of 10.8).

Two workloads, each run with the prefix cache off and on:
  shared system prompt   one 2,000-token system prompt, then 32 different short questions, one request at a time
  multi-turn chat        one conversation of 8 turns; each turn re-sends the whole conversation so far

It reports the time to first token (TTFT), how many prompt tokens had to be prefilled, and whether the answers match.

    python prefix_cache.py
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from workload import Config, Engine, Model, prompt_of, warmup  # noqa: E402


def serve_one(eng, prompt, n):
    r = eng.add_request(prompt, n, ignore_eos=True)
    t = time.perf_counter()
    while eng.has_work():
        eng.step()
    return r, (r.first_token_time - t) * 1e3


def shared_system(model, caching):
    rng = random.Random(7)
    system = prompt_of(model.tok, 2000, rng)
    eng = Engine(Config(num_blocks=4096, prefix_caching=caching), model)
    ttfts, computed, outs = [], 0, []
    for _ in range(32):
        q = prompt_of(model.tok, rng.randint(30, 80), rng)
        r, ttft = serve_one(eng, system + q, 16)
        ttfts.append(ttft)
        computed += len(r.prompt) - r.cached_tokens
        outs.append(r.output)
    return ttfts, computed, outs


def multi_turn(model, caching):
    rng = random.Random(8)
    eng = Engine(Config(num_blocks=4096, prefix_caching=caching), model)
    history, ttfts, computed, outs = prompt_of(model.tok, 300, rng), [], 0, []
    for _ in range(8):
        history = history + prompt_of(model.tok, rng.randint(20, 60), rng)      # the user's new message
        r, ttft = serve_one(eng, history, 200)
        ttfts.append(ttft)
        computed += len(r.prompt) - r.cached_tokens
        outs.append(r.output)
        history = history + r.output                                             # the answer joins the conversation
    return ttfts, computed, outs, len(history)


def main():
    model = Model(4096)
    warmup(model)
    print(f"SmolLM2-135M on {model.device}, {model.dtype}\n")
    print("Shared system prompt: 2,000 tokens + a 30-80 token question, 32 requests one after another")
    res = {c: shared_system(model, c) for c in (False, True)}
    for c in (False, True):
        t, comp, _ = res[c]
        print(f"  prefix cache {'on ' if c else 'off'}: TTFT first {t[0]:5.1f} ms, rest median {sorted(t[1:])[15]:5.1f} ms;"
              f"  prompt tokens prefilled {comp:,}")
    same = sum(a == b for a, b in zip(res[False][2], res[True][2]))
    print(f"  identical 16-token answers: {same} of 32")

    print("\nMulti-turn chat: 8 turns, 200-token answers; each turn re-sends the whole conversation")
    res = {c: multi_turn(model, c) for c in (False, True)}
    for c in (False, True):
        t, comp, _, total = res[c]
        print(f"  prefix cache {'on ' if c else 'off'}: TTFT by turn " + " ".join(f"{x:4.0f}" for x in t) +
              f" ms;  prompt tokens prefilled {comp:,}")
    same = sum(a == b for a, b in zip(res[False][2], res[True][2]))
    print(f"  identical answers: {same} of 8 (the conversation ends {res[True][3]:,} tokens long)")


if __name__ == "__main__":
    main()
