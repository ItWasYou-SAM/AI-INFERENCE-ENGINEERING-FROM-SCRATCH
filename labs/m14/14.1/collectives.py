"""14.1 Lab: the collectives, written from send and receive, with every byte counted.

Part 1 runs each algorithm on simulated GPUs (NumPy arrays), checks the result and counts the bytes each GPU sends.
Part 2 turns the counts into time with the alpha-beta model: every message costs alpha (latency) + bytes / beta (bandwidth).

    python labs/m14/14.1/collectives.py          # NumPy only, under a second
"""
import numpy as np


class Net:
    """G GPUs. Messages in one step happen at the same time; a step takes as long as its largest message."""

    def __init__(self, G):
        self.G, self.sent, self.steps = G, np.zeros(G), []

    def step(self, msgs):
        """msgs: list of (src, dst, array). Returns {dst: array}, and records the bytes."""
        for s, _, a in msgs:
            self.sent[s] += a.nbytes
        self.steps.append(max(a.nbytes for _, _, a in msgs))
        return {d: a.copy() for _, d, a in msgs}

    def time(self, alpha, beta):
        return sum(alpha + b / beta for b in self.steps)


def ring_reduce_scatter(net, x):
    """x[g]: G equal chunks. Afterwards GPU g holds the complete sum of chunk g."""
    G = net.G
    x = [list(np.array_split(v.copy(), G)) for v in x]
    for s in range(G - 1):                               # pass a partial sum to the right, add yours, repeat
        got = net.step([(g, (g + 1) % G, x[g][(g - s - 1) % G]) for g in range(G)])
        for g in range(G):
            x[g][(g - s - 2) % G] += got[g]
    return [x[g][g] for g in range(G)]


def ring_all_gather(net, parts):
    """parts[g]: GPU g's piece. Afterwards every GPU holds all the pieces."""
    G = net.G
    have = [{g: parts[g]} for g in range(G)]
    for s in range(G - 1):                               # forward whatever arrived in the previous step
        got = net.step([(g, (g + 1) % G, have[g][(g - s) % G]) for g in range(G)])
        for g in range(G):
            have[g][(g - s - 1) % G] = got[g]
    return [np.concatenate([have[g][i] for i in range(G)]) for g in range(G)]


def ring_all_reduce(net, x):
    return ring_all_gather(net, ring_reduce_scatter(net, x))


def naive_all_reduce(net, x):
    """Everyone sends to GPU 0, one after another (its link can receive one message at a time); GPU 0 sends the sum back."""
    total = x[0].copy()
    for g in range(1, net.G):
        total += net.step([(g, 0, x[g])])[0]
    for g in range(1, net.G):
        net.step([(0, g, total)])
    return [total] * net.G


def doubling_all_reduce(net, x):
    """Recursive doubling: swap the whole vector with a partner 1, 2, 4, ... away. log2(G) steps, G a power of two."""
    x, d = [v.copy() for v in x], 1
    while d < net.G:
        got = net.step([(g, g ^ d, x[g]) for g in range(net.G)])
        for g in range(net.G):
            x[g] = x[g] + got[g]
        d *= 2
    return x


def all_to_all(net, x):
    """x[g][h] goes from GPU g to GPU h: what MoE dispatch and combine need (14.5)."""
    G, out = net.G, [[None] * net.G for _ in range(net.G)]
    for g in range(G):
        out[g][g] = x[g][g]
    for s in range(1, G):
        got = net.step([(g, (g + s) % G, x[g][(g + s) % G]) for g in range(G)])
        for h in range(G):
            out[h][(h - s) % G] = got[h]
    return out


ALGOS = [("naive (via GPU 0)", naive_all_reduce), ("recursive doubling", doubling_all_reduce), ("ring", ring_all_reduce)]

if __name__ == "__main__":
    G, n = 8, 8 * 4096
    rng = np.random.default_rng(0)
    x = [rng.integers(-100, 100, n).astype(np.float32) for _ in range(G)]     # small integers: float sums are exact
    want, S = np.sum(x, 0), x[0].nbytes

    print(f"1. {G} GPUs, a vector of S = {S:,} bytes on each. Result checked; bytes sent, in units of S\n")
    print(f"   {'collective':<32}{'steps':>6}{'busiest GPU':>13}{'average GPU':>13}")

    def row(name, net):
        print(f"   {name:<32}{len(net.steps):>6}{net.sent.max() / S:>12.2f}S{net.sent.mean() / S:>12.2f}S")

    for name, f in ALGOS:
        net = Net(G)
        assert all(np.array_equal(v, want) for v in f(net, x))
        row("all-reduce, " + name, net)
    net = Net(G)
    parts = ring_reduce_scatter(net, x)
    assert np.array_equal(np.concatenate(parts), want)
    row("reduce-scatter, ring", net)
    net = Net(G)
    assert all(np.array_equal(v, want) for v in ring_all_gather(net, parts))
    row("all-gather, ring (S = result)", net)
    net = Net(G)
    got = all_to_all(net, [np.split(v, G) for v in x])
    assert np.array_equal(got[3][5], np.split(x[5], G)[3])
    row("all-to-all", net)

    print(f"\n2. All-reduce time on {G} GPUs, alpha = 5 us per message, beta = 400 GB/s per GPU and direction (illustrative)\n")
    sizes = [(1 << 10, "1 KB"), (64 << 10, "64 KB"), (1 << 20, "1 MB"), (16 << 20, "16 MB"), (256 << 20, "256 MB")]
    print("   " + " " * 22 + "".join(f"{s:>11}" for _, s in sizes))
    for name, f in ALGOS:
        out = ""
        for b, _ in sizes:
            net = Net(G)
            f(net, [np.zeros(b // 4, np.float32)] * G)
            t = net.time(5e-6, 400e9) * 1e6
            out += f"{t:>8,.0f} us"
        print(f"   {name:<22}{out}")
