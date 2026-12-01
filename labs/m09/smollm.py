"""A real small model for the Module 9 labs: SmolLM2-135M, in about 100 lines of PyTorch.

SmolLM2-135M-Instruct is a Llama: 30 layers, d = 576, 9 query heads sharing 3 KV heads (GQA), head_dim 64,
RoPE (half-split, base 100000), RMSNorm, SwiGLU. This file loads its weights from the Hugging Face cache and
runs it without the transformers library, so the labs can reach inside attention:

  kv_transform(layer, k, v) -> (k, v)    applied to the keys and values as they would be cached
                                         (after RoPE on k): KV-cache quantization (9.6)
  allowed(T) -> bool [T, T]              which keys each query may attend to: windows and sinks (9.7)
  keep_attn=True                         returns every layer's attention weights

Needs: torch, safetensors, tokenizers, and the model in the HF cache:
  pip install safetensors tokenizers huggingface_hub
  python -c "from huggingface_hub import snapshot_download as s; s('HuggingFaceTB/SmolLM2-135M-Instruct', allow_patterns=['*.json', '*.safetensors'])"
"""
import glob
import json
import math
import os

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

REPO = "models--HuggingFaceTB--SmolLM2-135M-Instruct"


def model_dir(size: str = "135M"):
    """The local snapshot of SmolLM2-<size>-Instruct (135M by default; Module 11 also uses 360M)."""
    root = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
    repo = REPO.replace("135M", size)
    snaps = glob.glob(os.path.join(root, repo, "snapshots", "*"))
    if not snaps:
        raise SystemExit(f"SmolLM2-{size}-Instruct not found under {root}; see the docstring of {__file__} to download it")
    return snaps[0]


class SmolLM:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float32):
        d = model_dir()
        self.cfg = json.load(open(os.path.join(d, "config.json")))
        self.tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        self.w = {k: v.to(device, dtype) for k, v in load_file(os.path.join(d, "model.safetensors")).items()}
        c = self.cfg
        self.L, self.H, self.KVH = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c["hidden_size"] // self.H
        self.device, self.dtype = device, dtype
        inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, self.hd, 2, dtype=torch.float64) / self.hd))
        self.inv_freq = inv.to(device)

    def encode(self, text):
        return self.tok.encode(text).ids

    def rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.cfg["rms_norm_eps"]) * w

    def rope(self, x, pos):                                   # x: [heads, T, hd]; half-split layout
        ang = (pos.double()[:, None] * self.inv_freq[None, :])           # angles in double precision (8.2)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        a, b = x[..., : self.hd // 2], x[..., self.hd // 2 :]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)

    @torch.no_grad()
    def forward(self, ids, kv_transform=None, allowed=None, keep_attn=False):
        """ids: list or 1-D tensor of token ids. Returns logits [T, vocab] (and attention weights if asked)."""
        ids = torch.as_tensor(ids, device=self.device)
        T = len(ids)
        pos = torch.arange(T, device=self.device)
        mask = torch.ones(T, T, dtype=torch.bool, device=self.device).tril()
        if allowed is not None:
            mask &= allowed(T).to(self.device)
        x = self.w["model.embed_tokens.weight"][ids]
        attn_maps = []
        for l in range(self.L):
            p = f"model.layers.{l}."
            h = self.rms(x, self.w[p + "input_layernorm.weight"])
            q = (h @ self.w[p + "self_attn.q_proj.weight"].T).view(T, self.H, self.hd).transpose(0, 1)
            k = (h @ self.w[p + "self_attn.k_proj.weight"].T).view(T, self.KVH, self.hd).transpose(0, 1)
            v = (h @ self.w[p + "self_attn.v_proj.weight"].T).view(T, self.KVH, self.hd).transpose(0, 1)
            q, k = self.rope(q, pos), self.rope(k, pos)
            if kv_transform is not None:
                k, v = kv_transform(l, k, v)                  # what the KV cache would hold
            g = self.H // self.KVH                            # 3 query heads share each KV head
            k, v = k.repeat_interleave(g, 0), v.repeat_interleave(g, 0)
            s = (q @ k.transpose(1, 2)) / math.sqrt(self.hd)
            s = s.masked_fill(~mask, float("-inf"))
            a = torch.softmax(s.float(), dim=-1).to(self.dtype)
            if keep_attn:
                attn_maps.append(a)
            o = (a @ v).transpose(0, 1).reshape(T, -1)
            x = x + o @ self.w[p + "self_attn.o_proj.weight"].T
            h = self.rms(x, self.w[p + "post_attention_layernorm.weight"])
            gate = F.silu(h @ self.w[p + "mlp.gate_proj.weight"].T)
            x = x + (gate * (h @ self.w[p + "mlp.up_proj.weight"].T)) @ self.w[p + "mlp.down_proj.weight"].T
        logits = self.rms(x, self.w["model.norm.weight"]) @ self.w["model.embed_tokens.weight"].T   # tied embeddings
        return (logits, attn_maps) if keep_attn else logits

    def nll(self, ids, start=0, **kw):
        """Mean negative log-likelihood of tokens start+1 .. T-1, each predicted from everything before it."""
        logits = self.forward(ids, **kw).float()
        ids = torch.as_tensor(ids, device=self.device)
        lp = torch.log_softmax(logits[start:-1], dim=-1)
        return -lp.gather(1, ids[start + 1 :, None]).mean().item()


def eval_text(min_chars=60000):
    """Plain English prose for evaluation: the course's own written chapters, with code, math and markup stripped."""
    import re
    here = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(here, "..", "..", "src", "content", "chapters", "m0[0-3]", "*.mdx")))
    out = []
    for f in files:
        t = open(f).read().split("---", 2)[-1]
        t = re.sub(r"```.*?```", " ", t, flags=re.S)                 # code blocks
        t = re.sub(r"\$\$.*?\$\$|\$[^$\n]*\$", " ", t, flags=re.S)    # math
        t = re.sub(r"<[^>]*>|^import .*$|\{[^}]*\}|[*_`#|>]", " ", t, flags=re.M)
        t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)              # links: keep the text
        out.append(re.sub(r"\s+", " ", t).strip())
        if sum(map(len, out)) >= min_chars:
            break
    return " ".join(out)


if __name__ == "__main__":                                  # quick check: perplexity, and a greedy continuation
    m = SmolLM()
    ids = m.encode(eval_text())[:1024]
    print(f"{len(ids)} tokens, perplexity {math.exp(m.nll(ids)):.2f}")
    prompt = m.encode("The capital of France is")
    for _ in range(8):
        prompt.append(int(m.forward(prompt)[-1].argmax()))
    print(m.tok.decode(prompt))
