"""9.10 Lab: two ways to live with a long context. Split it over devices (exact), or look at only a part of it (approximate).

Part 1: ring attention in NumPy. The KV cache is cut into one block per device; the blocks travel around a ring, and each
        device attends to whichever block is visiting. The result must equal ordinary attention.
Part 2: sparse attention on a real model. Every query keeps only k cached tokens, chosen in three ways. How much does
        SmolLM2-135M's prediction suffer?

    python labs/m09/9.10/sparse.py               # part 2 needs PyTorch + SmolLM2; GPU recommended, about a minute
"""
import math
import os
import sys

import numpy as np


def attention(q, k, v):
    s = q @ k.T / np.sqrt(q.shape[-1])
    p = np.exp(s - s.max(-1, keepdims=True))
    return p @ v / p.sum(-1, keepdims=True)


def ring_attention(q, k, v, G):
    """Device g keeps its queries and three running values per query: the max score so far, the sum of weights, the weighted sum."""
    qs, blocks = np.array_split(q, G), list(zip(np.array_split(k, G), np.array_split(v, G)))
    top = [np.full(len(x), -np.inf) for x in qs]
    den = [np.zeros(len(x)) for x in qs]
    num = [np.zeros((len(x), v.shape[1])) for x in qs]
    sent = 0
    for step in range(G):
        for g in range(G):                                                # in reality: all devices at the same time
            kb, vb = blocks[g]
            s = qs[g] @ kb.T / np.sqrt(q.shape[-1])
            new = np.maximum(top[g], s.max(-1))                           # FlashAttention's online softmax (8.5)
            keep, w = np.exp(top[g] - new), np.exp(s - new[:, None])
            den[g], num[g], top[g] = den[g] * keep + w.sum(-1), num[g] * keep[:, None] + w @ vb, new
        if step < G - 1:
            sent += blocks[0][0].nbytes + blocks[0][1].nbytes
            blocks = blocks[-1:] + blocks[:-1]                            # everyone passes its block to the right
    return np.concatenate([n / d[:, None] for n, d in zip(num, den)]), sent


def part1():
    r, T, d, G = np.random.default_rng(0), 4096, 64, 8
    q, k, v = (r.standard_normal((T, d)) for _ in range(3))
    out, sent = ring_attention(q, k, v, G)
    print(f"1. ring attention, {T:,} tokens on {G} devices")
    print(f"   largest difference from ordinary attention: {np.abs(out - attention(q, k, v)).max():.1e}")
    print(f"   KV held per device: {(k.nbytes + v.nbytes) / G / 1e6:.2f} MB of {(k.nbytes + v.nbytes) / 1e6:.2f} MB; sent per device: {sent / 1e6:.2f} MB")


def part2():
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from smollm import SmolLM, eval_text
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = SmolLM(dev, torch.float32)
    w, L, H, KVH, hd = m.w, m.L, m.H, m.KVH, m.hd
    T, N = 1024, 8
    ids = torch.tensor(m.encode(eval_text(400_000))[: N * T], device=dev).view(N, T)
    pos = torch.arange(T, device=dev)
    ang = (pos[:, None].double() * m.inv_freq).float()
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    rot = lambda x: x * cos + torch.cat([-x[..., hd // 2:], x[..., : hd // 2]], -1) * sin
    rms = lambda x, g: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * g
    causal = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
    recent = lambda k: causal & ~torch.ones(T, T, dtype=torch.bool, device=dev).tril(-k)
    mass = []

    def mask_for(kind, k, q, key, score):
        """Which cached tokens may each query see? score: [heads, T, T] attention logits (causal)."""
        if kind == "dense":
            return causal
        if kind == "window":                                              # the k most recent tokens
            return recent(k)
        if kind == "top-k":                                               # the k best by the real scores (an oracle), per head
            s = score
        else:                                                             # one cheap 1-bit-per-value index, shared by all heads
            s = (q.transpose(0, 1).flatten(1).sign() @ key.transpose(0, 1).flatten(1).sign().T).masked_fill(~causal, -math.inf)[None]
        half = k // 2                                                     # half of the budget is always the most recent tokens
        s = s.masked_fill(recent(half), math.inf)
        top = s.topk(min(k, T), -1).indices
        return torch.zeros_like(s, dtype=torch.bool).scatter_(-1, top, True) & causal

    @torch.inference_mode()
    def nll(x_ids, kind, k):
        x = w["model.embed_tokens.weight"][x_ids]
        for l in range(L):
            p = f"model.layers.{l}."
            h = rms(x, w[p + "input_layernorm.weight"])
            sh = lambda n, heads: (h @ w[p + f"self_attn.{n}_proj.weight"].T).view(T, heads, hd).transpose(0, 1)
            q, key, v = rot(sh("q", H)), rot(sh("k", KVH)).repeat_interleave(H // KVH, 0), sh("v", KVH).repeat_interleave(H // KVH, 0)
            score = (q @ key.transpose(1, 2) / hd ** 0.5).masked_fill(~causal, -math.inf)
            keep = mask_for(kind, k, q, key, score)
            if kind != "dense":
                full = score.softmax(-1)
                mass.append(float((full * keep)[:, k:].sum(-1).mean()))
            a = score.masked_fill(~keep, -math.inf).softmax(-1) @ v
            x = x + a.transpose(0, 1).reshape(T, -1) @ w[p + "self_attn.o_proj.weight"].T
            h = rms(x, w[p + "post_attention_layernorm.weight"])
            x = x + (F.silu(h @ w[p + "mlp.gate_proj.weight"].T) * (h @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
        logits = rms(x, w["model.norm.weight"]) @ w["model.embed_tokens.weight"].T
        return F.cross_entropy(logits[T // 2: -1], x_ids[T // 2 + 1:]).item()        # only positions with a long past

    ppl = lambda kind, k=0: math.exp(sum(nll(x, kind, k) for x in ids) / N)
    base = ppl("dense")
    print(f"\n2. SmolLM2-135M, {N} texts of {T:,} tokens; perplexity over the second half of each")
    print(f"   every token sees everything before it: {base:.2f}\n")
    print(f"   {'k':>5}{'of context':>12}" + "".join(f"{n:>30}" for n in ("k most recent", "top-k, cheap 1-bit index", "top-k, exact scores")))
    print(" " * 20 + f"{'perplexity  attention kept':>30}" * 3)
    for k in (32, 64, 128, 256):
        row = f"   {k:>5}{k / (0.75 * T):>11.0%} "
        for kind in ("window", "sign", "top-k"):
            mass.clear()
            p = ppl(kind, k)
            row += f"{p:>12.2f} ({(p / base - 1) * 100:>+5.1f}%){sum(mass) / len(mass):>9.0%}"
        print(row, flush=True)


if __name__ == "__main__":
    part1()
    part2()
