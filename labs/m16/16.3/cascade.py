"""16.3 Lab: send easy work to a small model and hard work to a big one, on real models.

The task is next-token prediction on held-out text: cheap to grade, with thousands of easy and hard cases. The small model
(SmolLM2-135M) answers first. If its confidence (the probability of its best token) is below a threshold, the large model
(SmolLM2-1.7B) answers instead. Cost is counted in parameters used per answer, a stand-in for the bytes a decode step reads.

    python labs/m16/16.3/cascade.py              # GPU with 6 GB recommended; under a minute
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m10"))
from workload import BLOCK, Config, Engine, Model, corpus  # noqa: E402

CTX, N, SKIP = 512, 32, 64                      # 32 windows of 512 tokens; the first 64 predictions of each have no context


def predict(size):
    """For every position: the model's best next token, how sure it is, and its parameter count."""
    m = Model(CTX // BLOCK + 2, size=size)
    params = sum(t.numel() for w in m.layers for t in w.values()) + m.embed.numel() + m.norm.numel()
    text, best, conf, truth = corpus(m.tok), [], [], []
    for i in range(N):
        eng = Engine(Config(num_blocks=CTX // BLOCK + 2), m)
        ids = text[i * CTX:(i + 1) * CTX + 1]
        r = eng.add_request(ids[:-1], 1)
        r.blocks = eng.pool.allocate(CTX // BLOCK)
        p = torch.softmax(m.forward([(r, CTX)], all_logits=True).float(), -1)
        c, b = p.max(-1)
        best.append(b[SKIP:].cpu())
        conf.append(c[SKIP:].cpu())
        truth.append(torch.tensor(ids[1:])[SKIP:])
    return torch.cat(best), torch.cat(conf), torch.cat(truth), params


if __name__ == "__main__":
    b1, c1, y, p1 = predict("135M")
    torch.cuda.empty_cache()
    b2, _, _, p2 = predict("1.7B")
    ok1, ok2 = (b1 == y).float(), (b2 == y).float()
    print(f"{len(y):,} next-token predictions on held-out text")
    print(f"   small (135M): {ok1.mean():.1%} right      large (1.7B): {ok2.mean():.1%} right, {p2 / p1:.1f}x the parameters\n")
    print("1. when the small model is confident, is it right?")
    print(f"   {'confidence':<14}{'share':>7}{'small right':>13}{'large right':>13}")
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)):
        s = (c1 >= lo) & (c1 < hi)
        print(f"   {f'{lo:.2f} - {min(hi, 1):.2f}':<14}{s.float().mean():>7.0%}{ok1[s].mean():>13.0%}{ok2[s].mean():>13.0%}")
    print("\n2. the cascade: the small model always runs, the large one only below the threshold")
    print(f"   {'threshold':>9}{'to large':>10}{'cost vs large':>15}{'right':>8}{'gain kept':>11}   {'random routing, same share':>26}")
    gain = ok2.mean() - ok1.mean()
    for t in (0, .2, .3, .4, .5, .6, .8, 1.01):
        up = c1 < t
        acc = torch.where(up, ok2, ok1).mean()
        share = up.float().mean()
        rand = ok1.mean() + share * gain
        print(f"   {min(t, 1):>9.2f}{share:>10.0%}{(p1 + share * p2) / p2:>15.0%}{acc:>8.1%}{(acc - ok1.mean()) / gain:>11.0%}   {rand:>26.1%}")
    better = (ok1 > ok2).float().mean()
    print(f"\n   the small model is right where the large one is wrong in {better:.1%} of cases")
