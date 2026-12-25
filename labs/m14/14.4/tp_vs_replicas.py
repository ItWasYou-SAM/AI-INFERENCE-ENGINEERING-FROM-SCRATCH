"""14.4 Lab: you have 8 GPUs and one model. One 8-way tensor-parallel server, eight replicas, or something between?

A first-order cost model of a decode step (3.4, 14.2): each layer costs max(bytes / bandwidth, FLOPs / speed) on the GPU's
slice, plus two all-reduces. Prints latency, throughput and KV capacity for every split of 8 GPUs.

    python labs/m14/14.4/tp_vs_replicas.py       # Python only

The numbers are a model, not a measurement: the hardware constants below are spec-sheet values and an assumed efficiency.
"""
from dataclasses import dataclass


@dataclass
class GPU:                      # an H100 SXM, from NVIDIA's data sheet
    mem: float = 80e9           # bytes
    bw: float = 3.35e12         # HBM bytes/s
    flops: float = 989e12       # BF16 dense
    link: float = 450e9         # NVLink 4, bytes/s per direction


@dataclass
class LLM:
    name: str
    params: float
    layers: int
    d: int
    kv_dim: int                 # n_kv_heads * head_dim
    wbytes: float = 2.0         # BF16


EFF = 0.7                       # fraction of peak that real kernels reach (assumed)
ALPHA = 10e-6                   # seconds of fixed cost per all-reduce (assumed)


def step(m: LLM, g: GPU, tp: int, batch: int, ctx: int) -> float:
    """Seconds for one decode step of `batch` sequences with `ctx` tokens of context, on `tp` GPUs."""
    read = m.params * m.wbytes / tp + batch * ctx * 2 * m.layers * m.kv_dim * 2 / tp
    gpu = max(read / (g.bw * EFF), 2 * m.params * batch / tp / (g.flops * EFF))
    if tp == 1:
        return gpu
    size = batch * m.d * 2                                                   # one all-reduce: [batch, d] in FP16
    return gpu + 2 * m.layers * (ALPHA + 2 * (tp - 1) / tp * size / g.link)  # ring all-reduce (14.1)


def kv_tokens(m: LLM, g: GPU, tp: int) -> float:
    return max(0.0, (0.9 * g.mem * tp - m.params * m.wbytes) / (2 * m.layers * m.kv_dim * 2))


if __name__ == "__main__":
    g, N, ctx = GPU(), 8, 2000
    for m in (LLM("8B", 8.0e9, 32, 4096, 1024), LLM("70B", 70.6e9, 80, 8192, 1024)):
        print(f"{m.name} in BF16 on {N} H100s, {ctx:,} tokens of context per request")
        print(f"   {'layout':<18}{'KV tokens':>12}{'TPOT, idle':>12}   {'256 users: TPOT':>16}{'tok/s':>9}   {'most tok/s at TPOT <= 25 ms':>28}")
        for tp in (1, 2, 4, 8):
            reps = N // tp
            cap = kv_tokens(m, g, tp)
            if cap <= 0:
                print(f"   {reps} x TP{tp:<12}{'does not fit':>12}")
                continue
            users = 256 // reps
            fits = users * ctx <= cap
            t = step(m, g, tp, users, ctx)
            best = max((b for b in range(1, int(cap // ctx) + 1) if step(m, g, tp, b, ctx) <= 0.025), default=0)
            top = f"{reps * best / step(m, g, tp, best, ctx):,.0f} ({reps * best} users)" if best else "none"
            busy = f"{t * 1e3:>13.1f} ms{256 / t:>9,.0f}" if fits else f"{'KV too small':>16}{'':>9}"
            print(f"   {f'{reps} x TP{tp}':<18}{reps * cap / 1e6:>10.2f} M{step(m, g, tp, 1, ctx) * 1e3:>9.1f} ms   {busy}   {top:>28}")
        print()
