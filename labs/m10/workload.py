"""Shared by the Module 10 labs: real-text prompts of chosen lengths, and the latency statistics serving people report."""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "10.8"))
sys.path.insert(0, os.path.join(HERE, "..", "m09"))

from mini_engine import BLOCK, Config, Engine, Model  # noqa: E402,F401
from smollm import eval_text  # noqa: E402

_TEXT: list[int] | None = None


def corpus(tok) -> list[int]:
    """The course's own prose (chapters 0-3), tokenized: enough real text to cut prompts from."""
    global _TEXT
    if _TEXT is None:
        _TEXT = tok.encode(eval_text(400_000)).ids
    return _TEXT


def prompt_of(tok, n: int, rng: random.Random) -> list[int]:
    text = corpus(tok)
    start = rng.randrange(0, len(text) - n)
    return text[start:start + n]


def lognormal_lengths(rng: random.Random, n: int, median: float, sigma: float, lo: int, hi: int) -> list[int]:
    import math
    return [max(lo, min(hi, int(rng.lognormvariate(math.log(median), sigma)))) for _ in range(n)]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


def summarize(reqs) -> dict:
    """TTFT, time between tokens (ITL), end-to-end latency, in ms (13.1 defines them properly)."""
    ttft = [(r.first_token_time - r.arrival) * 1e3 for r in reqs]
    e2e = [(r.finish_time - r.arrival) * 1e3 for r in reqs]
    itl = [(b - a) * 1e3 for r in reqs for a, b in zip(r.token_times, r.token_times[1:])]
    return dict(ttft=ttft, e2e=e2e, itl=itl)


def warmup(model):
    """One throwaway run so CUDA kernels are loaded and the allocator has its memory before anything is timed."""
    eng = Engine(Config(num_blocks=model.k_cache.shape[1] // BLOCK), model)
    rng = random.Random(0)
    eng.generate([prompt_of(model.tok, 300, rng) for _ in range(16)], 32, ignore_eos=True)
