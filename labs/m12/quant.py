"""Shared code for the Module 12 labs: a SmolLM2 you can quantize, and the quantizers themselves.

Everything here is *fake quantization*: a weight is rounded to its low-precision grid and immediately turned back into
FP16, so the model computes with exactly the values a real INT4 or FP8 kernel would see. That measures quality.
Speed needs real kernels; those are in 12.4 (w4a16.py) and 12.6.

  Model(size)                    SmolLM2-<size>-Instruct, with a hook on every linear layer
  rtn(W, bits, group)            round-to-nearest integer quantization, asymmetric, per channel or per group
  fp8(W, per)                    FP8 E4M3 with one scale per tensor or per output channel
  gptq(W, H, bits, group)        GPTQ: quantize column by column, push each column's error onto the ones not done yet
  awq(W, x_abs, X, bits, group)  AWQ: scale up the input channels that carry large activations before rounding
  act_int8 / act_fp8             activation quantizers (dynamic per tensor or per token, or a static scale)
  calibrate(model, ...)          GPTQ / AWQ over the whole model, layer by layer
  perplexity(model, ids)         held-out perplexity on the course's own prose (m00-m03)

Models: SmolLM2-135M / 360M / 1.7B-Instruct from the HF cache (see labs/m12/README.md to download).
"""
import glob
import json
import math
import os
import re
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m09"))
from smollm import eval_text, model_dir  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LINEARS = ("q", "k", "v", "o", "gate", "up", "down")
HF = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
      "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def course_text(modules: str, min_chars: int) -> str:
    """Prose from the course's chapters in the given modules (a glob like 'm0[6-7]'): used for calibration data,
    kept apart from eval_text's m00-m03 so the quantizers never see the text they are scored on."""
    here = os.path.dirname(os.path.abspath(__file__))
    out = []
    for f in sorted(glob.glob(os.path.join(here, "..", "..", "src", "content", "chapters", modules, "*.mdx"))):
        t = open(f).read().split("---", 2)[-1]
        t = re.sub(r"```.*?```", " ", t, flags=re.S)
        t = re.sub(r"\$\$.*?\$\$|\$[^$\n]*\$", " ", t, flags=re.S)
        t = re.sub(r"<[^>]*>|^import .*$|\{[^}]*\}|[*_`#|>]", " ", t, flags=re.M)
        t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
        out.append(re.sub(r"\s+", " ", t).strip())
        if sum(map(len, out)) >= min_chars:
            break
    return " ".join(out)


# ----------------------------------------------------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------------------------------------------------
class Model:
    """SmolLM2 (a Llama) in plain PyTorch. Every linear layer goes through self.linear(l, name, x), so a lab can swap
    weights (self.W[l][name]) or quantize activations (self.act) without touching the forward pass."""

    def __init__(self, size="360M", device=DEV, dtype=None):
        d = model_dir(size)
        self.size, self.device = size, device
        self.dtype = dtype or (torch.float16 if device == "cuda" else torch.float32)
        self.cfg = c = json.load(open(os.path.join(d, "config.json")))
        self.tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        w = {}
        for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            w.update({k: v.to(device, self.dtype) for k, v in load_file(f).items()})
        self.L, self.H, self.KVH = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c["hidden_size"] // self.H
        self.W = [{n: w[f"model.layers.{l}.{HF[n]}.weight"] for n in LINEARS} for l in range(self.L)]   # [out, in]
        self.ln = [(w[f"model.layers.{l}.input_layernorm.weight"], w[f"model.layers.{l}.post_attention_layernorm.weight"])
                   for l in range(self.L)]
        self.embed, self.norm = w["model.embed_tokens.weight"], w["model.norm.weight"]
        self.inv_freq = 1.0 / (c["rope_theta"] ** (torch.arange(0, self.hd, 2, dtype=torch.float64, device=device) / self.hd))
        self.act = None          # act(l, name, x) -> x: activation quantization, applied to every linear's input
        self.hook = None         # hook(l, name, x): sees every linear's input (calibration)
        self.kv = None           # kv(t) -> t: applied to K (after RoPE) and V, as a quantized KV cache would store them
        # the originals, to reset between experiments; for 1.7B they wait in CPU memory (two copies won't fit in 6 GB)
        self.keep_cpu = device == "cuda" and size == "1.7B"
        self.fp_weights = [{n: (W.cpu() if self.keep_cpu else W) for n, W in Wl.items()} for Wl in self.W]

    def reset(self):
        if self.keep_cpu:
            self.W = None                                     # drop the old copy first: there is no room for two
            torch.cuda.empty_cache()
        self.W = [{n: W.to(self.device) for n, W in Wl.items()} for Wl in self.fp_weights]
        self.act = self.hook = self.kv = None

    def encode(self, text):
        return self.tok.encode(text).ids

    def rms(self, x, w):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.cfg["rms_norm_eps"]).to(x.dtype) * w

    def linear(self, l, name, x):
        if self.hook is not None:
            self.hook(l, name, x)
        if self.act is not None:
            x = self.act(l, name, x)
        return x @ self.W[l][name].T

    def rope(self, x, T):                                     # x: [B, heads, T, hd], half-split layout
        ang = torch.arange(T, device=self.device, dtype=torch.float64)[:, None] * self.inv_freq[None, :]
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        a, b = x[..., : self.hd // 2], x[..., self.hd // 2:]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)

    def layer(self, l, x):
        """One decoder layer on hidden states x: [B, T, d]."""
        B, T, _ = x.shape
        h = self.rms(x, self.ln[l][0])
        q = self.linear(l, "q", h).view(B, T, self.H, self.hd).transpose(1, 2)
        k = self.linear(l, "k", h).view(B, T, self.KVH, self.hd).transpose(1, 2)
        v = self.linear(l, "v", h).view(B, T, self.KVH, self.hd).transpose(1, 2)
        q, k = self.rope(q, T), self.rope(k, T)
        if self.kv is not None:
            k, v = self.kv(k), self.kv(v)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.H != self.KVH)
        x = x + self.linear(l, "o", o.transpose(1, 2).reshape(B, T, -1))
        h = self.rms(x, self.ln[l][1])
        return x + self.linear(l, "down", F.silu(self.linear(l, "gate", h)) * self.linear(l, "up", h))

    @torch.no_grad()
    def forward(self, ids):
        """ids: [B, T] token ids. Returns logits [B, T, vocab] in FP32."""
        x = self.embed[ids]
        for l in range(self.L):
            x = self.layer(l, x)
        return (self.rms(x, self.norm) @ self.embed.T).float()     # tied embeddings: the head stays in FP16

    def weight_bytes(self, bits_per_weight=16.0):
        n = sum(W.numel() for Wl in self.W for W in Wl.values())
        return n * bits_per_weight / 8


def gpu_temp() -> int:
    """GPU temperature in °C (nvidia-smi), or 0 if it can't be read."""
    try:
        import subprocess
        return int(float(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.split()[0]))
    except Exception:
        return 0


def cool_down(start=60, abort=80):
    """Laptop GPUs heat up and lower their clocks: wait until below `start` °C before a measurement, refuse above `abort`."""
    import time
    t = gpu_temp()
    if t >= abort:
        raise SystemExit(f"GPU at {t} °C; stopping (limit {abort} °C)")
    while t >= start:
        time.sleep(5)
        t = gpu_temp()
    return t


def chunks(ids, T=512):
    n = len(ids) // T
    return torch.tensor(ids[: n * T]).view(n, T)


@torch.no_grad()
def perplexity(m: Model, x: torch.Tensor, batch=8) -> float:
    """Perplexity of [N, T] token chunks, each scored from its own start."""
    nll, n = 0.0, 0
    for i in range(0, len(x), batch):
        ids = x[i:i + batch].to(m.device)
        lp = torch.log_softmax(m.forward(ids)[:, :-1], -1)
        nll -= lp.gather(-1, ids[:, 1:, None]).sum().item()
        n += ids[:, 1:].numel()
    return math.exp(nll / n)


def eval_ids(m: Model, T=512):
    return chunks(m.encode(eval_text(min_chars=10 ** 9)), T)          # all of m00-m03: about 50k tokens


def calib_ids(m: Model, n=32, T=512):
    return chunks(m.encode(course_text("m0[6-8]", 10 ** 9)), T)[:n]   # GEMM, profiling, kernels: never evaluated on


# ----------------------------------------------------------------------------------------------------------------------
# Weight quantizers. W is [out, in]; each returns the dequantized weight in W's dtype.
# ----------------------------------------------------------------------------------------------------------------------
def int_params(W, bits):
    """Asymmetric integer grid per row of W (or of each group): scale and zero point so [min, max] maps to [0, 2^b - 1]."""
    qmax = 2 ** bits - 1
    lo, hi = W.amin(-1, keepdim=True).clamp(max=0), W.amax(-1, keepdim=True).clamp(min=0)
    scale = ((hi - lo) / qmax).clamp(min=1e-8)
    zero = torch.round(-lo / scale)
    return scale, zero


def int_round(W, scale, zero, bits):
    q = torch.clamp(torch.round(W / scale) + zero, 0, 2 ** bits - 1)
    return (q - zero) * scale


def rtn(W, bits=4, group=128):
    """Round to nearest. group=0 means one scale per output channel."""
    Wf = W.float()
    if group:                       # a short last group (960 = 7 x 128 + 64) is padded with zeros, which change nothing:
        n = W.shape[1]              # the grid always spans 0 anyway
        Wg = F.pad(Wf, (0, -n % group)).view(W.shape[0], -1, group)
        s, z = int_params(Wg, bits)
        return int_round(Wg, s, z, bits).view(W.shape[0], -1)[:, :n].to(W.dtype)
    s, z = int_params(Wf, bits)
    return int_round(Wf, s, z, bits).to(W.dtype)


def fp8_round(x):
    """Round to FP8 E4M3 (OCP 'fn' variant: max 448, no infinities) and back. The cast is real; only the matmul is not."""
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).to(x.dtype)


def fp8(W, per="channel"):
    Wf = W.float()
    amax = Wf.abs().amax(-1, keepdim=True) if per == "channel" else Wf.abs().amax()
    s = amax.clamp(min=1e-12) / 448
    return (fp8_round(Wf / s) * s).to(W.dtype)


def gptq(W, H, bits=4, group=128, blocksize=128, damp=0.01):
    """GPTQ (Frantar et al., 2022). H = X^T X over the calibration inputs of this layer.
    Quantize one input column at a time; spread its rounding error over the remaining columns in proportion to
    the inverse Hessian, so the layer's *output* on the calibration data changes as little as possible."""
    W = W.float().clone()
    H = H.float().clone()
    n = W.shape[1]
    dead = torch.diag(H) == 0                         # input channels that were never active
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(n, device=W.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1, Err1, Hinv1 = W[:, i1:i2].clone(), torch.zeros_like(W[:, i1:i2]), Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if group and (i1 + i) % group == 0:
                scale, zero = int_params(W[:, i1 + i:i1 + i + group], bits)
            elif not group and i1 + i == 0:
                scale, zero = int_params(W, bits)
            w = W1[:, i]
            q = int_round(w[:, None], scale, zero, bits)[:, 0]
            Q[:, i1 + i] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]      # the columns still to come absorb the error
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]                       # lazy update of everything after this block
    return Q


def awq(W, x_abs, X, bits=4, group=128, grid=20):
    """AWQ (Lin et al., 2023). x_abs: mean |activation| per input channel; X: a sample of inputs [N, in].
    Weights that meet large activations matter most, so scale those input columns up by s = x_abs^alpha before rounding
    (and divide the activation by s, which a real model folds into the previous RMSNorm or linear). Search alpha."""
    Wf, Xf = W.float(), X.float()
    ref = Xf @ Wf.T
    best = (float("inf"), None, None)
    for a in torch.linspace(0, 1, grid + 1):
        s = x_abs.float().clamp(min=1e-5) ** a
        s = s / (s.max() * s.min()).sqrt()
        Wq = rtn(Wf * s, bits, group) / s                      # effective weight the model computes with
        err = (Xf @ Wq.T - ref).pow(2).mean().item()
        if err < best[0]:
            best = (err, Wq, a.item())
    return best[1].to(W.dtype), best[2]


# ----------------------------------------------------------------------------------------------------------------------
# Activation quantizers: act(l, name, x) -> x
# ----------------------------------------------------------------------------------------------------------------------
def act_int8(per="tensor"):
    def f(l, name, x):
        amax = x.abs().amax(-1, keepdim=True) if per == "token" else x.abs().amax()
        s = amax.float().clamp(min=1e-8) / 127
        return (torch.clamp(torch.round(x.float() / s), -127, 127) * s).to(x.dtype)
    return f


def act_fp8(per="tensor", static=None):
    """Dynamic: scale from this batch's max (per tensor or per token). Static: a fixed per-layer scale from calibration."""
    def f(l, name, x):
        if static is not None:
            s = static[(l, name)]
        else:
            amax = x.abs().amax(-1, keepdim=True) if per == "token" else x.abs().amax()
            s = amax.float().clamp(min=1e-8) / 448
        return (fp8_round(x.float() / s) * s).to(x.dtype)
    return f


# ----------------------------------------------------------------------------------------------------------------------
# Calibration: run the calibration set layer by layer, quantize each layer, feed its quantized output to the next.
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def calibrate(m: Model, method: str, bits=4, group=128, ids=None, sample=4096, log=None):
    """method: 'gptq' or 'awq'. Sequential, as in both papers: layer l is calibrated on the outputs of the
    already-quantized layers 0..l-1. Returns {(l, name): info}."""
    ids = (ids if ids is not None else calib_ids(m)).to(m.device)
    x = torch.cat([m.embed[ids[i:i + 4]] for i in range(0, len(ids), 4)])
    infos = {}
    for l in range(m.L):
        stats = {}

        def hook(l_, name, inp):
            inp = inp.reshape(-1, inp.shape[-1]).float()
            st = stats.setdefault(name, {"H": 0, "abs": 0, "n": 0, "X": []})
            if method == "gptq":
                st["H"] = st["H"] + inp.T @ inp
            else:
                st["abs"] = st["abs"] + inp.abs().sum(0)
                if sum(len(t) for t in st["X"]) < sample:
                    st["X"].append(inp[torch.randperm(len(inp), device=inp.device)[:512]].to(m.dtype))
            st["n"] += len(inp)

        m.hook = hook
        for i in range(0, len(x), 4):
            m.layer(l, x[i:i + 4])
        m.hook = None
        for name in LINEARS:
            st, W = stats[name], m.W[l][name]
            if method == "gptq":
                m.W[l][name] = gptq(W, st["H"] / st["n"], bits, group).to(W.dtype)
            else:
                m.W[l][name], infos[(l, name)] = awq(W, st["abs"] / st["n"], torch.cat(st["X"]), bits, group)
        del stats
        x = torch.cat([m.layer(l, x[i:i + 4]) for i in range(0, len(x), 4)])
        if log:
            log(l)
    return infos


def quantize_all(m: Model, fn):
    """Apply a weight quantizer fn(W) -> W to every linear layer."""
    for Wl in m.W:
        for name in LINEARS:
            Wl[name] = fn(Wl[name])
