"""11.3 Lab: speculative decoding on real models. Target SmolLM2-360M, drafts: SmolLM2-135M, or prompt lookup (n-grams).

Part 1  lossless: greedy speculative output == plain greedy output, token for token (FP32)
Part 2  rejection sampling keeps the target's distribution: 20,000 sampled first tokens vs the target's own probabilities
Then    the cost of one forward of each model at batch 1
Part 3  speed at batch 1 (FP16): acceptance, tokens per target forward, and time per token, on two tasks

    python speculative.py

Needs SmolLM2-135M and SmolLM2-360M (labs/m09/README.md shows the download; use '360M' in the repo name for the second).
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from spec import Model, SpecDecoder, Stream, accept, plain_decode, sync, timed  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m09"))
from smollm import eval_text  # noqa: E402


def chat(tok, user: str) -> list[int]:
    return tok.encode(f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                      "<|im_start|>assistant\n").ids


QUESTIONS = ["Explain what a GPU is to a ten-year-old.", "Write a short poem about the ocean.",
             "What are three tips for learning a new language?", "Describe how a bicycle works.",
             "Why is the sky blue?", "Give me a recipe for pancakes."]


def tasks(tok):
    rng = random.Random(0)
    words = eval_text(30000).split()
    paras = [" ".join(words[i:i + 90]) for i in rng.sample(range(0, len(words) - 90), 6)]
    return {
        "chat": [chat(tok, q) for q in QUESTIONS],
        "copy-edit": [chat(tok, f"Here is a paragraph:\n\n{p}\n\nRepeat the paragraph exactly, but replace every 'GPU' with "
                                "'accelerator'.") for p in paras],
    }


def part1(T32, D32, tok):
    ps = tasks(tok)["chat"][:3]
    base, _ = plain_decode(T32, ps, 48)
    print("Part 1: greedy speculative == plain greedy, 3 prompts x 48 tokens, FP32")
    for name, d, k in (("draft 135M, k=4", D32, 4), ("prompt lookup, k=4", None, 4)):
        out = SpecDecoder(T32, d, k).generate([Stream(p, 48) for p in ps])
        print(f"  {name:<20} identical: {out == base}")


def part2(T, D, tok, n=20000):
    """Rejection-sample the first new token n times from one context, at temperature 1, and compare with the target's p."""
    ctx = chat(tok, "Name an animal.")
    from spec import BLOCK, BlockPool, Seq
    probs = []
    for m in (T, D):
        pool = BlockPool(m.k_cache.shape[1] // BLOCK, False)
        s = Seq(ctx, 0, pool.allocate(-(-len(ctx) // BLOCK)))
        probs.append(torch.softmax(m.forward([(s, len(ctx))])[0], -1).double().cpu())
    p, q = probs
    gen = torch.Generator().manual_seed(0)
    counts = torch.zeros_like(p)
    for _ in range(n):
        d = int(torch.multinomial(q, 1, generator=gen))
        tok_ = accept(torch.stack([p, p]), q[None], [d], greedy=False, gen=gen)[0]
        counts[tok_] += 1
    emp = counts / n
    tv = lambda a, b: 0.5 * float((a - b).abs().sum())
    noise = sum(tv(torch.bincount(torch.multinomial(p, n, replacement=True, generator=gen), minlength=len(p)).double() / n, p)
                for _ in range(3)) / 3
    print(f"\nPart 2: {n:,} first tokens sampled with rejection sampling (draft proposes from q, target checks with p), temperature 1")
    print(f"  distance between draft q and target p (total variation):        {tv(q, p):.3f}")
    print(f"  distance between the speculative samples and p:                {tv(emp, p):.3f}")
    print(f"  distance between {n:,} samples drawn from p itself and p:      {noise:.3f}   (sampling noise alone)")


def forward_costs(T, D, tok):
    """What one forward costs at batch 1, 300 tokens of context: a decode step of each model, and a 5-token verify chunk."""
    from spec import BLOCK, BlockPool, Seq
    ctx = tasks(tok)["chat"][0] * 20
    print("\nOne forward at batch 1 (300 tokens of context), FP16")
    res = {}
    for name, m, n in (("draft 135M, 1 token", D, 1), ("target 360M, 1 token", T, 1), ("target 360M, 5 tokens (verify k=4)", T, 5)):
        pool = BlockPool(m.k_cache.shape[1] // BLOCK, False)
        s = Seq(ctx[:300] + [1] * n, 300, pool.allocate(-(-(300 + n) // BLOCK)))
        for _ in range(3):
            m.forward([(s, n)])
        sync(m)
        _, dt = timed(lambda: [m.forward([(s, n)]) for _ in range(20)] and sync(m))
        res[name] = dt / 20 * 1e3
        print(f"  {name:<36}{res[name]:6.2f} ms")
    return res


def part3(T, D, tok, max_new=128):
    print(f"\nPart 3: speed at batch 1, greedy, {max_new} new tokens per prompt, FP16 (6 prompts per task)")
    print(f"  {'task':<10}{'method':<22}{'accepted':>9}{'tok/target fwd':>16}{'ms/token':>10}{'speedup':>9}")
    for task, ps in tasks(tok).items():
        base_t = None
        for name, d, k in (("plain (target only)", None, 0), ("draft 135M, k=2", D, 2), ("draft 135M, k=4", D, 4),
                           ("draft 135M, k=6", D, 6), ("prompt lookup, k=4", None, 4), ("prompt lookup, k=8", None, 8)):
            total_t, toks, fwd, acc, prop = 0.0, 0, 0, 0, 0
            for p in ps:
                sd = SpecDecoder(T, d, k)
                st = [Stream(p, max_new)]
                sync(T)
                _, dt = timed(lambda: (sd.generate(st), sync(T)))
                total_t += dt
                toks += len(st[0].out)
                fwd += sd.target_forwards
                acc += st[0].accepted
                prop += st[0].proposed
            ms = total_t / toks * 1e3
            base_t = base_t or ms
            a = f"{acc / prop:.0%}" if prop else "-"
            print(f"  {task:<10}{name:<22}{a:>9}{toks / fwd:>16.2f}{ms:>10.2f}{base_t / ms:>8.2f}x")


def main():
    T32, D32 = Model(512, dtype=torch.float32, size="360M"), Model(512, dtype=torch.float32, size="135M")
    tok = T32.tok
    part1(T32, D32, tok)
    part2(T32, D32, tok)
    del T32, D32
    T, D = Model(1024, size="360M"), Model(1024, size="135M")
    SpecDecoder(T, D, 4).generate([Stream(tasks(tok)["chat"][0], 16)])      # warm up kernels and the allocator
    forward_costs(T, D, tok)
    part3(T, D, tok)


if __name__ == "__main__":
    main()
