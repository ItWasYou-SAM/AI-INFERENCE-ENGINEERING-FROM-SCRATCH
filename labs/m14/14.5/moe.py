"""14.5 Lab: a mixture-of-experts layer, three ways, and the all-to-all that expert parallelism needs.

All three give the same output. They differ in how the work reaches the GPU:
  masked    every expert processes every token, and a mask zeroes what the router didn't pick (what NOT to do)
  loop      one small GEMM per expert, on its own tokens
  grouped   sort the tokens by expert, pad to equal groups, one batched GEMM for all experts

    python labs/m14/14.5/moe.py            # GPU optional; a few seconds
"""
import torch
import torch.nn.functional as F

dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if dev == "cuda" else torch.float32
D, FF, E, K = 512, 1024, 64, 4          # width, expert hidden size, experts, experts per token


def make():
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g, device=dev, dtype=torch.float32) / s[-1] ** 0.5
    return dict(gate=r(E, D), up=r(E, FF, D).to(dtype), down=r(E, D, FF).to(dtype))


def route(m, x):
    """The gate: softmax over experts, keep the top K, renormalize."""
    p = F.softmax(4 * (x.float() @ m["gate"].T), -1)
    w, idx = p.topk(K, -1)
    return (w / w.sum(-1, keepdim=True)).to(dtype), idx            # [T, K] each


def masked(m, x, w, idx):
    out = torch.zeros_like(x)
    for e in range(E):
        y = F.silu(x @ m["up"][e].T) @ m["down"][e].T
        out += y * (w * (idx == e)).sum(-1, keepdim=True)
    return out


def loop(m, x, w, idx):
    out = torch.zeros_like(x)
    for e in range(E):
        t, k = (idx == e).nonzero(as_tuple=True)                   # a GPU -> CPU sync per expert: the size is data
        if len(t):
            out.index_add_(0, t, (F.silu(x[t] @ m["up"][e].T) @ m["down"][e].T) * w[t, k, None])
    return out


def grouped(m, x, w, idx):
    T = len(x)
    flat, order = idx.flatten().sort(stable=True)                  # all T*K (token, expert) pairs, sorted by expert
    count = torch.bincount(flat, minlength=E)
    n = int(count.max())                                           # one sync: the largest group
    slot = torch.arange(T * K, device=x.device) - (count.cumsum(0) - count)[flat]       # position inside the group
    tok = order // K
    g = x.new_zeros(E, n, D)
    g[flat, slot] = x[tok]
    y = torch.bmm(F.silu(torch.bmm(g, m["up"].transpose(1, 2))), m["down"].transpose(1, 2))      # one grouped GEMM each
    return torch.zeros_like(x).index_add_(0, tok, y[flat, slot] * w.flatten()[order, None])


def ms(f, *a, reps=10):
    import time
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    for _ in range(3):
        f(*a)
    sync()
    t = time.perf_counter()
    for _ in range(reps):
        f(*a)
    sync()
    return (time.perf_counter() - t) / reps * 1e3


if __name__ == "__main__":
    torch.manual_seed(0)
    m = make()
    dense = (E * 2 * D * FF)
    print(f"{E} experts, top-{K}, on {dev}: {dense / 1e6:.0f} M expert parameters, {dense * K // E / 1e6:.1f} M used per token\n")
    x = torch.randn(256, D, device=dev, dtype=dtype)
    w, idx = route(m, x)
    a, b, c = masked(m, x, w, idx), loop(m, x, w, idx), grouped(m, x, w, idx)
    print(f"1. same output: loop vs masked {float((a - b).abs().max()):.1e}, grouped vs masked {float((a - c).abs().max()):.1e} "
          f"(values reach {float(a.abs().max()):.1f})\n")
    print("2. time per layer")
    print(f"   {'tokens':>7}{'tokens/expert':>15}{'busiest':>9}{'masked':>12}{'loop':>11}{'grouped':>11}{'padding':>9}")
    for T in (16, 64, 256, 1024, 4096):
        x = torch.randn(T, D, device=dev, dtype=dtype)
        w, idx = route(m, x)
        n = torch.bincount(idx.flatten(), minlength=E)
        print(f"   {T:>7}{T * K / E:>15.0f}{int(n.max()):>9}{ms(masked, m, x, w, idx):>9.2f} ms{ms(loop, m, x, w, idx):>8.2f} ms"
              f"{ms(grouped, m, x, w, idx):>8.2f} ms{1 - T * K / (E * int(n.max())):>9.0%}")

    G, T = 8, 1024                                                  # 8 GPUs, each with its own 1,024 tokens and E/G experts
    print(f"\n3. expert parallelism on {G} GPUs, {T} tokens on each: who sends how many (token, expert) pairs to whom")
    send = torch.stack([torch.bincount((route(m, torch.randn(T, D, device=dev, dtype=dtype))[1] // (E // G)).flatten(), minlength=G)
                        for _ in range(G)]).cpu()
    print("   GPU 0 sends to GPUs 0..7:", send[0].tolist())
    recv = send.sum(0)
    print("   each GPU receives:       ", recv.tolist(), f" busiest / average = {recv.max() / recv.float().mean():.2f}")
    off = send.sum() - send.trace()
    print(f"   {off / send.sum():.0%} of pairs leave their GPU; at {D} x 2 bytes each way that is "
          f"{off * D * 2 * 2 / G / 1e6:.1f} MB per GPU per layer (dispatch + combine)")
