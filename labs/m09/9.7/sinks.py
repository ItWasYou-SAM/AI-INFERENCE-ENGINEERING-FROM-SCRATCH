"""Lab 9.7 — Sliding windows, attention sinks and eviction, on a real model (GPU optional: runs on a CPU, slower)

A bounded KV cache keeps only some keys. This lab asks SmolLM2-135M to predict 2048-token stretches of prose
while each query may only see:

  full            every earlier token (an unbounded cache)
  window W        the last W tokens: a sliding-window cache that evicts the oldest token
  sinks + window  the first 4 tokens plus the last W - 4 (StreamingLLM)
  mid + window    4 tokens from the middle of the text plus the last W - 4: the same budget, wrong tokens

Every policy keeps the original positions (RoPE angles), so the only change is which keys are cached.
Perplexity is measured on the second half of each stretch, where the window is full. Then: how much of each
layer's attention goes to the very first token.

Run:  python sinks.py           (needs the SmolLM2 model; see ../smollm.py)
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from smollm import SmolLM, eval_text  # noqa: E402


def policy(W, keep=()):
    """Query i may see key j if j is among the last W - len(keep) tokens, or j is a kept position."""
    keep = torch.tensor(list(keep), dtype=torch.long)

    def allowed(T):
        i, j = torch.arange(T)[:, None], torch.arange(T)[None, :]
        ok = i - j < W - len(keep)
        if len(keep):
            ok |= torch.isin(j, keep)
        return ok
    return allowed


def main():
    m = SmolLM()
    ids = m.encode(eval_text(200000))
    T, N = 2048, 4
    segs = [ids[i * T:(i + 1) * T] for i in range(N)]

    def ppl(allowed=None):
        return math.exp(sum(m.nll(s, start=T // 2, allowed=allowed) for s in segs) / N)

    full = ppl()
    print(f"SmolLM2-135M on {m.device}: perplexity on tokens 1024-2047 of {N} stretches of 2048 tokens")
    print(f"  full attention (cache grows to 2048): {full:.2f}\n")
    print(f"  {'cache budget W':>14} {'window W':>10} {'4 sinks + W-4':>14} {'4 mid + W-4':>12}")
    for W in (128, 256, 512, 1024):
        w, s, mid = ppl(policy(W)), ppl(policy(W, range(4))), ppl(policy(W, range(400, 404)))
        print(f"  {W:>14} {w:>10.2f} {s:>14.2f} {mid:>12.2f}")

    _, att = m.forward(segs[0][:1024], keep_attn=True)
    mass = [a[:, 64:, 0].mean().item() for a in att]           # queries 64.. so token 0 is one of many keys
    print("\nshare of attention on token 0 (mean over heads and queries 64-1023), per layer:")
    for r in range(0, len(mass), 10):
        print("  " + "  ".join(f"L{r + i:<2} {x:4.2f}" for i, x in enumerate(mass[r:r + 10])))
    print(f"  (a uniform share would be about {1 / 544:.4f}: the average number of visible keys is ~544)")


if __name__ == "__main__":
    main()
