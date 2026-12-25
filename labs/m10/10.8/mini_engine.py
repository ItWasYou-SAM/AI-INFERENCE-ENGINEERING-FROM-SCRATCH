"""10.8 Lab: a mini serving engine. Paged KV cache, continuous batching, chunked prefill and prefix caching, on a real model.

The model is SmolLM2-135M-Instruct (the Module 9 runner's model, labs/m09/smollm.py). The engine is the part this
module is about, and it is laid out the way vLLM V1 lays out its own:

  BlockPool        the paged KV cache's bookkeeping: a free list of 16-token blocks, reference counts, and a map from
                   block hash to block for prefix caching (9.3, 10.4)
  Request          one sequence: its tokens, how many of them have KV in the cache, its block table
  Scheduler        each step, decides which requests run and how many tokens each computes, under a token budget,
                   a cap on running requests, and the free blocks; preempts by recomputation when blocks run out (10.2)
  Model            one forward pass over a flat batch of tokens from many requests: prefill chunks and decodes mixed
  Engine           add_request() and step(): schedule, run the model, sample, update, retire

Every scheduled request contributes some number of new tokens to one flat batch (a decode contributes 1, a prefill
chunk contributes many). There is no separate prefill phase: that is the vLLM V1 design (10.5).

    python mini_engine.py           # checks: batched == one at a time; prefix-cached == uncached; preemption works
    python mini_engine.py --profile # where a decode step's time goes (GPU only)

Needs torch, safetensors, tokenizers and the model (see labs/m09/README.md). Uses the GPU if there is one.
"""
import hashlib
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m09"))
from smollm import model_dir  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

BLOCK = 16  # tokens per KV block, vLLM's default


# --------------------------------------------------------------------------------------------------------------------
# The paged KV cache's bookkeeping
# --------------------------------------------------------------------------------------------------------------------
class BlockPool:
    """Physical KV blocks. A block is free, in use (ref_cnt > 0), or free-but-cached: nobody uses it, but it still holds
    the KV of a known prefix, so a later request with that prefix can take it back instead of recomputing it.
    Free blocks are handed out oldest-first, so the cached ones that were freed longest ago are overwritten first (LRU).
    """

    def __init__(self, num_blocks: int, prefix_caching: bool):
        self.num_blocks = num_blocks
        self.prefix_caching = prefix_caching
        self.free: dict[int, None] = dict.fromkeys(range(num_blocks))  # an ordered set: oldest free block first
        self.ref = [0] * num_blocks
        self.hash_of: list[bytes | None] = [None] * num_blocks
        self.cached: dict[bytes, int] = {}                             # block hash -> physical block
        self.hits = self.queries = 0                                   # prefix-cache stats, in tokens

    def num_free(self) -> int:
        return len(self.free)

    def allocate(self, n: int) -> list[int]:
        assert n <= len(self.free), "caller must check num_free() first"
        out = []
        for _ in range(n):
            b = next(iter(self.free))
            del self.free[b]
            if self.hash_of[b] is not None:                   # evict the prefix it held
                del self.cached[self.hash_of[b]]
                self.hash_of[b] = None
            self.ref[b] = 1
            out.append(b)
        return out

    def release(self, blocks: list[int]):
        # free a request's blocks from its last block to its first: the end of a prompt is the least likely part to be
        # shared, so it should be overwritten first (vLLM does the same)
        for b in reversed(blocks):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free[b] = None

    def lookup(self, hashes: list[bytes]) -> list[int]:
        """The longest run of leading block hashes already in the cache; takes a reference on each block found."""
        found = []
        for h in hashes:
            b = self.cached.get(h)
            if b is None:
                break
            found.append(b)
        for b in found:
            if self.ref[b] == 0:
                del self.free[b]                              # take it back from the free list
            self.ref[b] += 1
        return found

    def register(self, block: int, h: bytes):
        """A block has just been filled with 16 tokens whose prefix hash is h: make it findable."""
        if self.prefix_caching and h not in self.cached:
            self.cached[h] = block
            self.hash_of[block] = h


def block_hashes(tokens: list[int], n_full: int) -> list[bytes]:
    """Hash of each full block, chained to the previous one: equal hashes mean equal prefixes, not just equal blocks."""
    out, parent = [], b""
    for i in range(n_full):
        parent = hashlib.sha256(parent + repr(tokens[i * BLOCK:(i + 1) * BLOCK]).encode()).digest()
        out.append(parent)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Requests and the scheduler
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Request:
    rid: int
    prompt: list[int]
    max_tokens: int
    ignore_eos: bool = False
    temperature: float = 0.0
    arrival: float = 0.0
    output: list[int] = field(default_factory=list)
    num_computed: int = 0           # tokens whose K and V are in the cache
    blocks: list[int] = field(default_factory=list)
    hashes: list[bytes] = field(default_factory=list)   # hashes of the full blocks registered so far
    first_token_time: float | None = None
    token_times: list[float] = field(default_factory=list)
    finish_time: float | None = None
    finish_reason: str | None = None
    preemptions: int = 0
    cached_tokens: int = 0          # prompt tokens served by the prefix cache at admission

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    @property
    def num_tokens(self) -> int:
        return len(self.prompt) + len(self.output)


@dataclass
class Config:
    num_blocks: int = 2048          # KV pool size: 2048 x 16 = 32,768 tokens
    max_num_seqs: int = 64          # most requests in one step
    token_budget: int = 2048        # most tokens in one step (max_num_batched_tokens)
    chunked_prefill: bool = True    # may a prompt be split across steps?
    prefix_caching: bool = False
    policy: str = "continuous"      # or "static": admit a new batch only when the whole previous one has finished


class Scheduler:
    """One step: (1) every running request gets its tokens, oldest first: a decode is 1 token, an unfinished prefill is
    the next chunk; if blocks run out, the newest running request is preempted (its KV dropped, it goes back to the
    front of the queue); (2) leftover budget admits waiting requests, first come first served."""

    def __init__(self, cfg: Config, pool: BlockPool):
        self.cfg, self.pool = cfg, pool
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.num_preemptions = 0

    def blocks_needed(self, r: Request, n_new: int) -> int:
        return math.ceil((r.num_computed + n_new) / BLOCK) - len(r.blocks)

    def preempt(self, r: Request):
        self.running.remove(r)
        self.pool.release(r.blocks)
        r.blocks, r.hashes, r.num_computed = [], [], 0      # recompute later: the KV is gone
        r.preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(r)

    def schedule(self) -> list[tuple[Request, int]]:
        cfg, budget, out = self.cfg, self.cfg.token_budget, []
        # (1) running requests, oldest first
        for r in list(self.running):
            if r not in self.running:                        # preempted earlier in this loop
                continue
            n = r.num_tokens - r.num_computed                # 1 for a decode, the rest of the prompt for a prefill
            if cfg.chunked_prefill:
                n = min(n, budget)
            elif n > budget:
                continue
            if n <= 0:
                continue
            while self.blocks_needed(r, n) > self.pool.num_free():
                victim = self.running[-1]                    # the most recently admitted request loses
                self.preempt(victim)
                out = [(q, k) for q, k in out if q is not victim]
                if victim is r:
                    break
            if r not in self.running:
                continue
            r.blocks += self.pool.allocate(self.blocks_needed(r, n))
            out.append((r, n))
            budget -= n
        # (2) admit waiting requests
        if cfg.policy == "static":
            if self.running:                                  # the batch is closed until every request in it is done
                return out
            budget = 1 << 30                                  # a new batch: prefill all of it at once, like generate()
        while self.waiting and len(self.running) < cfg.max_num_seqs and budget > 0:
            r = self.waiting[0]
            if not r.blocks and self.pool.prefix_caching:
                n_full = (r.num_tokens - 1) // BLOCK          # always leave >= 1 token to compute, for the logits
                hashes = block_hashes(r.tokens, n_full)
                hit = self.pool.lookup(hashes)
                r.blocks, r.hashes, r.num_computed = hit, hashes[:len(hit)], len(hit) * BLOCK
                if r.preemptions == 0:
                    r.cached_tokens = r.num_computed
                    self.pool.hits += r.num_computed
                    self.pool.queries += len(r.prompt)
            n = r.num_tokens - r.num_computed
            if cfg.chunked_prefill:
                n = min(n, budget)
            if n > budget or self.blocks_needed(r, n) > self.pool.num_free():
                self.pool.release(r.blocks)                   # give back the cache hits; try again next step
                r.blocks, r.hashes, r.num_computed = [], [], 0
                break                                          # FCFS: the head of the queue blocks the rest
            self.waiting.popleft()
            r.blocks += self.pool.allocate(self.blocks_needed(r, n))
            self.running.append(r)
            out.append((r, n))
            budget -= n
        return out


# --------------------------------------------------------------------------------------------------------------------
# The model: one forward pass over a flat, mixed batch
# --------------------------------------------------------------------------------------------------------------------
class Model:
    def __init__(self, num_blocks: int, device=None, dtype=None, size: str = "135M"):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        d = model_dir(size)
        import json
        self.cfg = json.load(open(os.path.join(d, "config.json")))
        self.tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        w = {k: v.to(self.device, self.dtype) for k, v in load_file(os.path.join(d, "model.safetensors")).items()}
        c = self.cfg
        self.L, self.H, self.KVH = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c["hidden_size"] // self.H
        self.layers = []
        for l in range(self.L):                               # pop: free each raw tensor as soon as it is used
            p = f"model.layers.{l}."
            self.layers.append(dict(
                ln1=w.pop(p + "input_layernorm.weight"), ln2=w.pop(p + "post_attention_layernorm.weight"),
                qkv=torch.cat([w.pop(p + f"self_attn.{n}_proj.weight") for n in "qkv"]).T.contiguous(),  # fused QKV (8.8)
                o=w.pop(p + "self_attn.o_proj.weight").T.contiguous(),
                gate_up=torch.cat([w.pop(p + "mlp.gate_proj.weight"), w.pop(p + "mlp.up_proj.weight")]).T.contiguous(),
                down=w.pop(p + "mlp.down_proj.weight").T.contiguous()))
        self.embed, self.norm = w["model.embed_tokens.weight"], w["model.norm.weight"]
        self.inv_freq = 1.0 / (c["rope_theta"] ** (torch.arange(0, self.hd, 2, dtype=torch.float64, device=self.device) / self.hd))
        # the paged KV cache itself: per layer, num_blocks * BLOCK token slots of [KVH, hd]
        shape = (self.L, num_blocks * BLOCK, self.KVH, self.hd)
        self.k_cache = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.v_cache = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.kv_bytes_per_token = 2 * self.L * self.KVH * self.hd * self.k_cache.element_size()
        self.use_varlen = self.device == "cuda" and self.dtype in (torch.float16, torch.bfloat16)   # FlashAttention
        if self.use_varlen:
            from torch.nn.attention.varlen import varlen_attn
            self.varlen_attn = varlen_attn

    def rms(self, x, w):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.cfg["rms_norm_eps"]).to(x.dtype) * w

    def rope(self, x, cos, sin):                              # x: [T, heads, hd], half-split layout
        a, b = x[..., : self.hd // 2], x[..., self.hd // 2:]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)

    @torch.no_grad()
    def forward(self, batch: list[tuple[Request, int]], all_logits: bool = False) -> torch.Tensor:
        """Run every scheduled token through the model; return the logits of each request's last new token
        (or, with all_logits, of every new token, in batch order: what speculative decoding's verifier needs, 11.3)."""
        dev = self.device
        ids, pos, q_lens, k_lens, tables = [], [], [], [], []
        for r, n in batch:
            start = r.num_computed
            ids += r.tokens[start:start + n]
            pos += range(start, start + n)
            q_lens.append(n)
            k_lens.append(start + n)
            tables.append(r.blocks)
        # where each new token's K and V go (the "slot mapping"), and where every token each request attends to lives:
        # slot = table[pos // BLOCK] * BLOCK + pos % BLOCK. Built on the CPU, then copied to the GPU in one go.
        N = len(batch)
        tab = torch.zeros(N, max(map(len, tables)), dtype=torch.long)
        for i, t in enumerate(tables):
            tab[i, : len(t)] = torch.tensor(t)
        qn, kn = torch.tensor(q_lens), torch.tensor(k_lens)
        cu_q, cu_k = F.pad(qn.cumsum(0), (1, 0)), F.pad(kn.cumsum(0), (1, 0))
        pos_q = torch.tensor(pos)
        seq_q = torch.repeat_interleave(torch.arange(N), qn)
        seq_k = torch.repeat_interleave(torch.arange(N), kn)
        pos_k = torch.arange(int(kn.sum())) - torch.repeat_interleave(cu_k[:-1], kn)
        write = tab[seq_q, pos_q // BLOCK] * BLOCK + pos_q % BLOCK
        read = tab[seq_k, pos_k // BLOCK] * BLOCK + pos_k % BLOCK
        ids, pos_t, write, read = (t.to(dev, non_blocking=True) for t in (torch.tensor(ids), pos_q, write, read))
        cu_q, cu_k = cu_q.to(dev, torch.int32), cu_k.to(dev, torch.int32)
        ang = pos_t.double()[:, None] * self.inv_freq[None, :]           # RoPE angles, once for all 30 layers
        cos, sin = ang.cos().to(self.dtype)[:, None, :], ang.sin().to(self.dtype)[:, None, :]
        T, g = len(ids), self.H // self.KVH

        x = self.embed[ids]
        for l, Wl in enumerate(self.layers):
            h = self.rms(x, Wl["ln1"])
            qkv = h @ Wl["qkv"]
            q = qkv[:, : self.H * self.hd].view(T, self.H, self.hd)
            k = qkv[:, self.H * self.hd: (self.H + self.KVH) * self.hd].view(T, self.KVH, self.hd)
            v = qkv[:, (self.H + self.KVH) * self.hd:].view(T, self.KVH, self.hd)
            q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
            self.k_cache[l, write] = k                        # write the new tokens into their blocks
            self.v_cache[l, write] = v
            K, V = self.k_cache[l, read], self.v_cache[l, read]   # gather every attended token through the block tables
            if self.use_varlen:
                o = self.varlen_attn(q, K, V, cu_q, cu_k, max(q_lens), max(k_lens), window_size=(-1, 0), enable_gqa=True)
            else:                                             # CPU or FP32: one sequence at a time
                o = torch.empty_like(q)
                for i in range(len(q_lens)):
                    qs = slice(sum(q_lens[:i]), sum(q_lens[: i + 1]))
                    ks = slice(sum(k_lens[:i]), sum(k_lens[: i + 1]))
                    qi, Ki, Vi = q[qs].transpose(0, 1), K[ks].repeat_interleave(g, 1).transpose(0, 1), V[ks].repeat_interleave(g, 1).transpose(0, 1)
                    ql, kl = q_lens[i], k_lens[i]
                    ar = torch.arange(kl, device=dev)
                    mask = ar[None, :] <= ar[kl - ql:, None]     # causal, bottom-right aligned
                    o[qs] = F.scaled_dot_product_attention(qi, Ki, Vi, attn_mask=mask).transpose(0, 1)
            x = x + o.reshape(T, -1) @ Wl["o"]
            h = self.rms(x, Wl["ln2"])
            gu = h @ Wl["gate_up"]
            ff = gu.shape[1] // 2
            x = x + (F.silu(gu[:, :ff]) * gu[:, ff:]) @ Wl["down"]
        if all_logits:
            return (self.rms(x, self.norm) @ self.embed.T).float()
        last = cu_q[1:].long() - 1                            # each request's last new token
        return (self.rms(x[last], self.norm) @ self.embed.T).float()   # tied embeddings


# --------------------------------------------------------------------------------------------------------------------
# The engine loop
# --------------------------------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, cfg: Config | None = None, model: Model | None = None, eos_id: int = 2):
        self.cfg = cfg or Config()
        self.model = model or Model(self.cfg.num_blocks)
        assert self.model.k_cache.shape[1] >= self.cfg.num_blocks * BLOCK
        self.pool = BlockPool(self.cfg.num_blocks, self.cfg.prefix_caching)
        self.sched = Scheduler(self.cfg, self.pool)
        self.eos_id = eos_id
        self.next_id = 0
        self.steps: list[dict] = []                           # per-step log: time, tokens, requests
        self.gen = torch.Generator(device=self.model.device).manual_seed(0)

    def add_request(self, prompt: list[int], max_tokens: int, ignore_eos=False, temperature=0.0, arrival=None) -> Request:
        r = Request(self.next_id, list(prompt), max_tokens, ignore_eos, temperature,
                    arrival=time.perf_counter() if arrival is None else arrival)
        self.next_id += 1
        self.sched.waiting.append(r)
        return r

    def has_work(self) -> bool:
        return bool(self.sched.waiting or self.sched.running)

    def step(self) -> list[Request]:
        """One engine step. Returns the requests that finished in it."""
        t0 = time.perf_counter()
        batch = self.sched.schedule()
        if not batch:
            return []
        logits = self.model.forward(batch)
        # sample one token per request whose new tokens reach the end of what it has: decodes, and prefills that finish
        greedy = logits.argmax(-1)
        temps = torch.tensor([r.temperature for r, _ in batch], device=logits.device)
        if (temps > 0).any():
            probs = torch.softmax(logits / temps.clamp(min=1e-5)[:, None], -1)
            sampled = torch.multinomial(probs, 1, generator=self.gen)[:, 0]
            greedy = torch.where(temps > 0, sampled, greedy)
        next_tokens = greedy.tolist()                         # the one GPU -> CPU sync per step
        now = time.perf_counter()
        finished = []
        n_prefill = n_decode = 0
        for (r, n), tok in zip(batch, next_tokens):
            was_decode = r.num_computed == r.num_tokens - 1 and len(r.output) > 0
            r.num_computed += n
            n_decode += was_decode
            n_prefill += 0 if was_decode else n
            # register blocks that just became full, so later requests can reuse them (10.4)
            n_full = r.num_computed // BLOCK
            if self.pool.prefix_caching and n_full > len(r.hashes):
                r.hashes = block_hashes(r.tokens, n_full)
                for b, h in zip(r.blocks[: n_full], r.hashes):
                    self.pool.register(b, h)
            if r.num_computed < r.num_tokens:                  # a prefill chunk that hasn't reached the end: no token
                continue
            r.output.append(tok)
            r.token_times.append(now)
            if r.first_token_time is None:
                r.first_token_time = now
            if len(r.output) >= r.max_tokens or (tok == self.eos_id and not r.ignore_eos):
                r.finish_time, r.finish_reason = now, ("length" if len(r.output) >= r.max_tokens else "stop")
                self.sched.running.remove(r)
                self.pool.release(r.blocks)
                r.blocks = []
                finished.append(r)
        self.steps.append(dict(t0=t0, t1=now, prefill=n_prefill, decode=n_decode, reqs=len(batch),
                               running=len(self.sched.running), waiting=len(self.sched.waiting),
                               free_blocks=self.pool.num_free()))
        return finished

    def generate(self, prompts: list[list[int]], max_tokens: int, **kw) -> list[list[int]]:
        reqs = [self.add_request(p, max_tokens, **kw) for p in prompts]
        while self.has_work():
            self.step()
        return [r.output for r in reqs]


def reference_greedy(model: Model, prompt: list[int], n: int) -> list[int]:
    """Greedy decoding with no cache at all: rerun the whole sequence every token. Slow and obviously right."""
    toks = list(prompt)
    pool = BlockPool(model.k_cache.shape[1] // BLOCK, False)
    for _ in range(n):
        r = Request(-1, toks, 1)
        r.blocks = pool.allocate(math.ceil(len(toks) / BLOCK))
        toks.append(int(model.forward([(r, len(toks))])[0].argmax()))
        pool.release(r.blocks)
    return toks[len(prompt):]


def profile_step():
    """Where a decode step's time goes, at batch 1 and 32 (512 tokens of context each): wall time vs GPU kernel time."""
    import random
    from torch.profiler import ProfilerActivity, profile
    model = Model(num_blocks=2048)
    enc = model.tok.encode(open(__file__).read()).ids
    print(f"{'batch':>5}{'wall/step':>11}{'GPU busy':>10}{'kernels':>9}   top GPU time")
    for b in (1, 32):
        eng = Engine(Config(num_blocks=2048, max_num_seqs=b, token_budget=1 << 16), model)
        rng = random.Random(0)
        for _ in range(b):
            s = rng.randrange(len(enc) - 512)
            eng.add_request(enc[s:s + 511], 100, ignore_eos=True)
        for _ in range(5):
            eng.step()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            eng.step()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t) / 10                      # timed without the profiler, which adds overhead
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(10):
                eng.step()
            torch.cuda.synchronize()
        ev = [e for e in p.events() if e.device_type.name == "CUDA"]
        busy = sum(e.device_time for e in ev) / 10 / 1e3          # ms per step
        groups = {}
        for e in ev:
            n = e.name
            key = ("attention" if "flash" in n else "gather/scatter (index)" if "index" in n else
                   "matmul" if "gemm" in n or "cutlass" in n or "sm80" in n or "ampere" in n else "elementwise and other")
            groups[key] = groups.get(key, 0) + e.device_time / 10 / 1e3
        top = ", ".join(f"{k} {v:.1f} ms" for k, v in sorted(groups.items(), key=lambda kv: -kv[1]))
        print(f"{b:>5}{wall * 1e3:>9.1f}ms{busy:>8.1f}ms{len(ev) // 10:>9}   {top}")


if __name__ == "__main__" and "--profile" in sys.argv:
    profile_step()
    sys.exit()

if __name__ == "__main__":
    dtype = torch.float32      # checks compare token ids, so use FP32 to keep rounding from changing the argmax
    model = Model(num_blocks=512, dtype=dtype)
    enc = lambda s: model.tok.encode(s).ids
    prompts = [enc(s) for s in [
        "The capital of France is",
        "A GPU is fast at matrix multiplication because",
        "Once upon a time, in a small village by the sea, there lived an old fisherman who",
        "def fibonacci(n):",
    ]]
    print(f"device {model.device}, {model.kv_bytes_per_token:,} bytes of KV per token")

    ref = [reference_greedy(model, p, 24) for p in prompts]
    eng = Engine(Config(num_blocks=512, token_budget=16, max_num_seqs=8), model)   # tiny budget: forces chunked prefill
    out = eng.generate(prompts, 24, ignore_eos=True)
    print("1. batched + chunked (budget 16) == no-cache reference:", out == ref)
    print("   ", repr(model.tok.decode(prompts[0] + out[0])))

    shared = enc("You are a careful assistant. Answer in one sentence. " * 6)
    eng = Engine(Config(num_blocks=512, prefix_caching=True), model)
    a = eng.generate([shared + enc(" Question: what is a GPU?")], 16, ignore_eos=True)
    r = eng.add_request(shared + enc(" Question: what is a CPU?"), 16, ignore_eos=True)
    while eng.has_work():
        eng.step()
    print(f"2. prefix cache: second request found {r.cached_tokens} of {len(r.prompt)} prompt tokens cached;",
          "output == uncached:", r.output == reference_greedy(model, r.prompt, 16))

    eng = Engine(Config(num_blocks=12, max_num_seqs=8), model)  # 192 tokens of KV for 4 requests of ~40: must preempt
    out = eng.generate(prompts, 40, ignore_eos=True)
    ref40 = [reference_greedy(model, p, 40) for p in prompts]
    print(f"3. tiny KV pool: {eng.sched.num_preemptions} preemptions; output == reference:", out == ref40)
