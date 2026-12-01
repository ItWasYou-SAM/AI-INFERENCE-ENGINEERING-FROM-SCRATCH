"""Speculative decoding on the Module 10 mini engine's model runner (labs/m10/10.8/mini_engine.py).

A round, for every sequence in the batch at once:
  1. draft   propose k tokens: run a small draft model k steps, or look the next tokens up in the prompt (n-gram)
  2. verify  run the target model ONCE over [last token, d1 .. dk]: a k+1-token chunk, like a chunked prefill (10.3),
             which gives the target's distribution at every position
  3. accept  keep the longest prefix of drafts the target agrees with, then add one token from the target itself
             (greedy: argmax; sampling: rejection sampling, which makes the output distribution exactly the target's)
  4. roll back: KV written for rejected drafts is simply forgotten by lowering num_computed; the next round overwrites it

Used by labs/m11/11.3/speculative.py and labs/m11/11.5/crossover.py.
"""
import math
import os
import sys
import time
from dataclasses import dataclass, field

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "m10", "10.8"))
sys.path.insert(0, os.path.join(HERE, "..", "m09"))
from mini_engine import BLOCK, BlockPool, Model  # noqa: E402,F401


@dataclass
class Seq:
    """What Model.forward needs from a request: its tokens, how many have KV, and its block table."""
    tokens: list[int]
    num_computed: int = 0
    blocks: list[int] = field(default_factory=list)


@dataclass
class Stream:
    prompt: list[int]
    max_new: int
    out: list[int] = field(default_factory=list)
    target: Seq | None = None
    draft: Seq | None = None
    proposed: int = 0
    accepted: int = 0
    rounds: int = 0

    @property
    def tokens(self):
        return self.prompt + self.out


def ngram_draft(tokens: list[int], k: int, max_n: int = 3) -> list[int]:
    """Prompt lookup: find the most recent earlier occurrence of the last n tokens (n = 3, 2, 1) and propose what followed it."""
    for n in range(max_n, 0, -1):
        if len(tokens) <= n:
            continue
        tail = tokens[-n:]
        for i in range(len(tokens) - n - 1, -1, -1):
            if tokens[i:i + n] == tail:
                return tokens[i + n:i + n + k]
    return []


def accept_greedy(target_ids: list[int], drafts: list[int]) -> list[int]:
    """target_ids: the target's argmax at [last token, d1 .. dk]. Keep drafts while they match, then the target's own token."""
    out = []
    for i, d in enumerate(drafts):
        if target_ids[i] != d:
            return out + [target_ids[i]]
        out.append(d)
    return out + [target_ids[len(drafts)]]


def accept(p: torch.Tensor, q: torch.Tensor | None, drafts: list[int], greedy: bool, gen: torch.Generator):
    """p: target probs [len(drafts)+1, V]; q: draft probs [len(drafts), V] (None = a deterministic drafter, q is one-hot).
    Returns the tokens to append: the accepted drafts, then one token chosen by the target."""
    out = []
    for i, d in enumerate(drafts):
        if greedy:
            if int(p[i].argmax()) != d:
                return out + [int(p[i].argmax())]
        else:
            qd = 1.0 if q is None else float(q[i, d])
            if torch.rand((), generator=gen, device=p.device) > min(1.0, float(p[i, d]) / qd):
                # rejected: sample from the leftover mass max(p - q, 0), renormalized (Leviathan et al. 2023)
                if q is None:
                    resid = p[i].clone()
                    resid[d] = 0
                else:
                    resid = (p[i] - q[i]).clamp(min=0)
                return out + [int(torch.multinomial(resid / resid.sum(), 1, generator=gen))]
        out.append(d)
    last = p[len(drafts)]                                   # every draft accepted: a bonus token from the target
    return out + [int(last.argmax()) if greedy else int(torch.multinomial(last, 1, generator=gen))]


class SpecDecoder:
    def __init__(self, target: Model, draft: Model | None, k: int, greedy=True, temperature=1.0, seed=0):
        self.t, self.d, self.k, self.greedy, self.temp = target, draft, k, greedy, temperature
        self.tpool = BlockPool(target.k_cache.shape[1] // BLOCK, False)
        self.dpool = BlockPool(draft.k_cache.shape[1] // BLOCK, False) if draft else None
        self.gen = torch.Generator(device=target.device).manual_seed(seed)
        self.target_forwards = self.draft_forwards = 0

    def probs(self, logits):
        return torch.softmax(logits / (1.0 if self.greedy else self.temp), -1)

    def start(self, streams: list[Stream]):
        for s in streams:
            n = math.ceil((len(s.prompt) + s.max_new + self.k + 2) / BLOCK)
            s.target = Seq(list(s.prompt), 0, self.tpool.allocate(n))
            if self.d:
                s.draft = Seq(list(s.prompt), 0, self.dpool.allocate(n))
        # prefill the prompts (all but the last token: each round's verify chunk starts with the last accepted token)
        self.t.forward([(s.target, len(s.prompt) - 1) for s in streams])
        for s in streams:
            s.target.num_computed = len(s.prompt) - 1
        if self.d:
            self.d.forward([(s.draft, len(s.prompt) - 1) for s in streams])
            for s in streams:
                s.draft.num_computed = len(s.prompt) - 1

    def round(self, streams: list[Stream]):
        live = [s for s in streams if len(s.out) < s.max_new]
        k = self.k
        drafts = {id(s): [] for s in live}
        qs = {id(s): [] for s in live}
        # 1. draft
        if self.d and k:
            for j in range(k):
                batch = []
                for s in live:
                    s.draft.tokens = s.tokens + drafts[id(s)]
                    batch.append((s.draft, len(s.draft.tokens) - s.draft.num_computed))
                logits = self.d.forward(batch)
                self.draft_forwards += 1
                if self.greedy:                               # one GPU -> CPU copy for the whole batch
                    toks, pr = logits.argmax(-1).tolist(), [None] * len(live)
                else:
                    pr = self.probs(logits)
                    toks = torch.multinomial(pr, 1, generator=self.gen)[:, 0].tolist()
                for s, tok, row in zip(live, toks, pr):
                    s.draft.num_computed = len(s.draft.tokens)
                    drafts[id(s)].append(tok)
                    if row is not None:
                        qs[id(s)].append(row)
        elif k:
            for s in live:
                drafts[id(s)] = ngram_draft(s.tokens, k)
        # 2. verify: one target forward over [last token, drafts...] for every stream
        batch = []
        for s in live:
            s.target.tokens = s.tokens + drafts[id(s)]
            batch.append((s.target, len(s.target.tokens) - s.target.num_computed))
        logits = self.t.forward(batch, all_logits=True)
        self.target_forwards += 1
        target_ids = logits.argmax(-1).tolist() if self.greedy else None
        # 3. accept, 4. roll back
        row = 0
        for (s, n) in zip(live, [b[1] for b in batch]):
            ds = drafts[id(s)]
            lg = logits[row + n - len(ds) - 1: row + n]        # target logits at [last token, d1 .. dk]
            row += n
            if self.greedy:
                new = accept_greedy(target_ids[row - len(ds) - 1: row], ds)
            else:
                q = torch.stack(qs[id(s)]) if qs[id(s)] else None
                new = accept(self.probs(lg), q, ds, self.greedy, self.gen)
            new = new[: s.max_new - len(s.out)]
            s.proposed += len(ds)
            s.accepted += _n_accepted(new, ds)
            s.rounds += 1
            base = len(s.tokens)
            s.out += new
            s.target.num_computed = len(s.tokens) - 1          # KV is valid up to (not including) the newest token
            s.target.tokens = s.tokens
            if s.draft:
                s.draft.num_computed = min(s.draft.num_computed, base + _n_accepted(new, ds))
                s.draft.tokens = s.tokens

    def generate(self, streams: list[Stream]):
        self.start(streams)
        while any(len(s.out) < s.max_new for s in streams):
            self.round(streams)
        return [s.out for s in streams]


def _n_accepted(new, ds):
    """How many drafts were kept: the matching prefix of new and ds, not counting new's last token (the target's own)."""
    n = 0
    while n < len(ds) and n < len(new) - 1 and new[n] == ds[n]:
        n += 1
    return n


def plain_decode(model: Model, prompts: list[list[int]], max_new: int, greedy=True, temperature=1.0, seed=0):
    """Ordinary decoding with the same model runner, one token per forward, for comparison."""
    sd = SpecDecoder(model, None, 0, greedy, temperature, seed)
    streams = [Stream(p, max_new) for p in prompts]
    out = sd.generate(streams)
    return out, sd


def sync(model):
    if model.device == "cuda":
        torch.cuda.synchronize()


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t
