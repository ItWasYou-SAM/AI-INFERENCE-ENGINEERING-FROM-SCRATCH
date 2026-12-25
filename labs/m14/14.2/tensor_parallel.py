"""14.2 Lab: tensor parallelism on a real model. SmolLM2-135M split across 3 processes that share nothing but messages.

Each rank loads only its slice of every attention and MLP weight. Two all-reduces per layer put the pieces back together.
The 135M model has 9 query heads and 3 KV heads, so it splits evenly 3 ways. Runs on the CPU with PyTorch's Gloo backend;
on a multi-GPU machine the same calls run on NCCL.

    python labs/m14/14.2/tensor_parallel.py              # 1 rank, then 3 ranks; checks they agree
"""
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m09"))
from smollm import model_dir  # noqa: E402

PROMPT, NEW = "The GPU spends most of its time", 12


class TPModel:
    def __init__(self, rank, world):
        self.rank, self.world, self.comm_bytes, self.comm_calls, self.comm_s = rank, world, 0, 0, 0.0
        d = model_dir()
        c = json.load(open(os.path.join(d, "config.json")))
        self.tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        self.L, self.hd = c["num_hidden_layers"], c["hidden_size"] // c["num_attention_heads"]
        assert c["num_key_value_heads"] % world == 0 and c["num_attention_heads"] % world == 0, "heads must divide by ranks"
        self.H, self.KVH = c["num_attention_heads"] // world, c["num_key_value_heads"] // world      # LOCAL heads
        self.inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, self.hd, 2, dtype=torch.float64) / self.hd))
        with safe_open(os.path.join(d, "model.safetensors"), "pt") as f:
            def part(name, dim):                          # read only this rank's slice from disk
                s = f.get_slice(name)
                n = s.get_shape()[dim] // world
                return (s[rank * n:(rank + 1) * n] if dim == 0 else s[:, rank * n:(rank + 1) * n]).float()
            whole = lambda name: f.get_tensor(name).float()
            self.layers = []
            for l in range(self.L):
                p = f"model.layers.{l}."
                self.layers.append(dict(
                    ln1=whole(p + "input_layernorm.weight"), ln2=whole(p + "post_attention_layernorm.weight"),
                    q=part(p + "self_attn.q_proj.weight", 0), k=part(p + "self_attn.k_proj.weight", 0),   # column parallel:
                    v=part(p + "self_attn.v_proj.weight", 0),                                             # split the OUTPUT
                    gate=part(p + "mlp.gate_proj.weight", 0), up=part(p + "mlp.up_proj.weight", 0),
                    o=part(p + "self_attn.o_proj.weight", 1), down=part(p + "mlp.down_proj.weight", 1)))  # row parallel: INPUT
            self.embed, self.norm = whole("model.embed_tokens.weight"), whole("model.norm.weight")
        self.kv = [None] * self.L

    def all_reduce(self, x):
        if self.world > 1:
            t = time.perf_counter()
            dist.all_reduce(x)
            self.comm_s += time.perf_counter() - t
            self.comm_bytes += x.numel() * 2              # what it would be in FP16, as served
            self.comm_calls += 1
        return x

    def rope(self, x, pos):
        a = (pos[:, None].double() * self.inv).float()
        cos, sin = torch.cat([a.cos()] * 2, -1), torch.cat([a.sin()] * 2, -1)
        x1, x2 = x.chunk(2, -1)
        return x * cos + torch.cat([-x2, x1], -1) * sin

    @torch.inference_mode()
    def forward(self, ids):
        start = 0 if self.kv[0] is None else self.kv[0][0].shape[1]
        pos, T = torch.arange(start, start + len(ids)), len(ids)
        x = self.embed[ids]
        rms = lambda x, w: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w
        for l, w in enumerate(self.layers):
            h = rms(x, w["ln1"])
            q = (h @ w["q"].T).view(T, self.H, self.hd).transpose(0, 1)        # only this rank's heads
            k = (h @ w["k"].T).view(T, self.KVH, self.hd).transpose(0, 1)
            v = (h @ w["v"].T).view(T, self.KVH, self.hd).transpose(0, 1)
            q, k = self.rope(q, pos), self.rope(k, pos)
            if self.kv[l] is not None:
                k, v = torch.cat([self.kv[l][0], k], 1), torch.cat([self.kv[l][1], v], 1)
            self.kv[l] = (k, v)                                                # the KV cache is split too: 1/world each
            r = self.H // self.KVH
            a = F.scaled_dot_product_attention(q, k.repeat_interleave(r, 0), v.repeat_interleave(r, 0), is_causal=T > 1)
            x = x + self.all_reduce(a.transpose(0, 1).reshape(T, -1) @ w["o"].T)          # all-reduce 1
            h = rms(x, w["ln2"])
            x = x + self.all_reduce((F.silu(h @ w["gate"].T) * (h @ w["up"].T)) @ w["down"].T)   # all-reduce 2
        return rms(x[-1], self.norm) @ self.embed.T

    def bytes(self):
        w = sum(t.numel() for y in self.layers for k, t in y.items() if not k.startswith("ln"))
        return w * 2, sum(a.numel() + b.numel() for a, b in self.kv) * 2       # as FP16


def run(rank, world, out):
    if world > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29531")
        dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(max(1, 6 // world))
    m = TPModel(rank, world)
    ids = m.tok.encode(PROMPT).ids
    logits = m.forward(ids)
    first, toks = logits.clone(), [int(logits.argmax())]
    m.comm_bytes = m.comm_calls = 0
    m.comm_s, t = 0.0, time.perf_counter()
    for _ in range(NEW - 1):
        toks.append(int(m.forward(toks[-1:]).argmax()))
    step = (time.perf_counter() - t) / (NEW - 1)
    n = NEW - 1
    res = dict(text=m.tok.decode(toks), logits=first, mem=m.bytes(), calls=m.comm_calls // n, bytes=m.comm_bytes // n, step=step,
               comm=m.comm_s / n)
    if world > 1:
        dist.barrier()
    if rank == 0:
        torch.save(res, out)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    import tempfile
    res = {}
    with tempfile.TemporaryDirectory() as d:
        for world in (1, 3):
            f = os.path.join(d, f"{world}.pt")
            if world == 1:
                run(0, 1, f)
            else:
                mp.spawn(run, (world, f), nprocs=world)
            r = res[world] = torch.load(f)
            print(f"{world} rank{'s' if world > 1 else ' '}: {PROMPT!r} -> {r['text']!r}")
            print(f"   per rank: split weights {r['mem'][0] / 1e6:.1f} MB, KV cache {r['mem'][1] / 1e3:.0f} KB (as FP16)")
            print(f"   per decoded token: {r['calls']} all-reduces of {r['bytes'] // max(1, r['calls']):,} bytes; "
                  f"step {r['step'] * 1e3:.1f} ms, {r['comm'] / r['step']:.0%} of it in all-reduce")
    a, b = res[1]["logits"], res[3]["logits"]
    print(f"largest logit difference, 3 ranks vs 1: {(a - b).abs().max():.1e} (logits reach {a.abs().max():.0f}); "
          f"same text: {res[1]['text'] == res[3]['text']}")
