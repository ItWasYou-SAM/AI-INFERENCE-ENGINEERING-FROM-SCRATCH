"""11.1 Lab: greedy, temperature, top-k, top-p and min-p on a real model (SmolLM2-360M).

Part 1  two real next-token distributions, one confident and one open, and how many tokens each filter keeps
Part 2  16 samples from each of 4 prompts under 9 settings: diversity, repetition, and how surprising the text is
        to the model itself (perplexity at temperature 1)

    python sampling.py          # GPU recommended; runs on a CPU in a few minutes
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from spec import BLOCK, BlockPool, Model, Seq  # noqa: E402


def sample(logits: torch.Tensor, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, gen=None) -> torch.Tensor:
    """One token per row of logits [B, V]. Temperature first, then the filters, then renormalize and draw."""
    if temperature == 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, -1)
    if top_k:                                                  # keep the k most likely tokens
        kth = probs.topk(top_k, -1).values[:, -1:]
        probs = probs.masked_fill(probs < kth, 0)
    if top_p < 1:                                              # keep the smallest set whose mass reaches top_p
        sp, idx = probs.sort(-1, descending=True)
        drop = (sp.cumsum(-1) - sp) >= top_p                   # mass of the tokens ranked above this one
        probs = probs.scatter(-1, idx, sp.masked_fill(drop, 0))
    if min_p > 0:                                              # keep tokens at least min_p times the top token
        probs = probs.masked_fill(probs < min_p * probs.max(-1, keepdim=True).values, 0)
    return torch.multinomial(probs / probs.sum(-1, keepdim=True), 1, generator=gen)[:, 0]


def kept(probs: torch.Tensor, **kw) -> int:
    """How many tokens survive the filters (temperature already applied to probs)."""
    p = probs.clone()[None]
    if kw.get("top_k"):
        p = p.masked_fill(p < p.topk(kw["top_k"], -1).values[:, -1:], 0)
    if kw.get("top_p", 1) < 1:
        sp, idx = p.sort(-1, descending=True)
        p = p.scatter(-1, idx, sp.masked_fill((sp.cumsum(-1) - sp) >= kw["top_p"], 0))
    if kw.get("min_p"):
        p = p.masked_fill(p < kw["min_p"] * p.max(), 0)
    return int((p > 0).sum())


def chat(tok, user):
    return tok.encode(f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n").ids


def next_probs(m, ids):
    pool = BlockPool(m.k_cache.shape[1] // BLOCK, False)
    s = Seq(ids, 0, pool.allocate(-(-len(ids) // BLOCK)))
    return torch.softmax(m.forward([(s, len(ids))])[0].float(), -1)


def part1(m):
    print("Part 1: two next-token distributions from SmolLM2-360M")
    for name, text in (("confident", "The capital of France is"), ("open", "My favourite thing to do on a Sunday is")):
        p = next_probs(m, m.tok.encode(text).ids)
        top = p.topk(8)
        ent = -(p * p.clamp_min(1e-30).log()).sum().item()
        print(f"\n  {name}: {text!r} ...   entropy {ent:.2f} nats (= as uncertain as a fair choice among {math.exp(ent):.0f})")
        print("   " + "  ".join(f"{m.tok.decode([int(i)])!r} {float(v):.3f}" for v, i in zip(top.values, top.indices)))
        for T in (1.0, 1.5):
            pt = torch.softmax(p.clamp_min(1e-30).log() / T, -1)
            print(f"   T={T}: tokens kept by  top-k 50: {kept(pt, top_k=50):>4}   top-p 0.9: {kept(pt, top_p=0.9):>5}"
                  f"   min-p 0.1: {kept(pt, min_p=0.1):>3}")


def generate(m, prompts, n_samples, max_new, gen, **kw):
    """n_samples continuations of every prompt, all decoded together in one batch."""
    pool = BlockPool(m.k_cache.shape[1] // BLOCK, False)
    seqs = [Seq(list(p), 0, pool.allocate(-(-(len(p) + max_new) // BLOCK))) for p in prompts for _ in range(n_samples)]
    starts = [len(s.tokens) for s in seqs]
    for _ in range(max_new):
        logits = m.forward([(s, len(s.tokens) - s.num_computed) for s in seqs])
        toks = sample(logits, gen=gen, **kw).tolist()
        for s, t in zip(seqs, toks):
            s.num_computed = len(s.tokens)
            s.tokens.append(t)
    return [s.tokens[st:] for s, st in zip(seqs, starts)], seqs


def perplexity(m, seqs, starts):
    """The model's own perplexity (T = 1) on the generated tokens: low = predictable, high = surprising."""
    nll, n = 0.0, 0
    for s, st in zip(seqs, starts):
        pool = BlockPool(m.k_cache.shape[1] // BLOCK, False)
        q = Seq(s, 0, pool.allocate(-(-len(s) // BLOCK)))
        lp = torch.log_softmax(m.forward([(q, len(s))], all_logits=True).float(), -1)
        tgt = torch.tensor(s[st:], device=lp.device)
        nll -= lp[st - 1:-1].gather(1, tgt[:, None]).sum().item()
        n += len(s) - st
    return math.exp(nll / n)


def ngrams(seq, n):
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def part2(m):
    prompts = [chat(m.tok, q) for q in ("Write a short story about a lighthouse keeper.", "Describe your ideal city.",
                                         "What should I cook for dinner tonight?", "Invent a new holiday and explain it.")]
    settings = [("greedy", dict(temperature=0)), ("T=0.7", dict(temperature=0.7)), ("T=1.0", dict(temperature=1.0)),
                ("T=1.0, top-k 50", dict(temperature=1.0, top_k=50)), ("T=1.0, top-p 0.9", dict(temperature=1.0, top_p=0.9)),
                ("T=1.0, min-p 0.1", dict(temperature=1.0, min_p=0.1)), ("T=1.5", dict(temperature=1.5)),
                ("T=1.5, top-p 0.9", dict(temperature=1.5, top_p=0.9)), ("T=1.5, min-p 0.1", dict(temperature=1.5, min_p=0.1))]
    N, L = 16, 96
    print(f"\nPart 2: {N} samples x {len(prompts)} prompts x {L} tokens per setting")
    print(f"  {'setting':<20}{'distinct 2-grams':>18}{'repeated 4-grams':>18}{'perplexity':>12}   first sample of prompt 1")
    for name, kw in settings:
        gen = torch.Generator(device=m.device).manual_seed(0)
        outs, seqs = generate(m, prompts, N, L, gen, **kw)
        starts = [len(p) for p in prompts for _ in range(N)]
        d2 = []
        for i in range(len(prompts)):                          # diversity across the 16 samples of one prompt
            grams = [g for o in outs[i * N:(i + 1) * N] for g in ngrams(o, 2)]
            d2.append(len(set(grams)) / len(grams))
        rep = sum(1 - len(set(ngrams(o, 4))) / len(ngrams(o, 4)) for o in outs) / len(outs)   # repetition within a sample
        ppl = perplexity(m, [s.tokens for s in seqs], starts)
        text = m.tok.decode(outs[0][:22]).replace("\n", " ")
        print(f"  {name:<20}{sum(d2) / len(d2):>18.2f}{rep:>18.1%}{ppl:>12.1f}   {text[:70]!r}")


def main():
    m = Model(2048, size="360M")
    part1(m)
    part2(m)


if __name__ == "__main__":
    main()
