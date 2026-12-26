"""11.7 Lab: top-p sampling without sorting the vocabulary.

The usual way sorts all V probabilities, takes a running sum and cuts it off at p. This kernel never sorts. It draws a token
from the distribution and checks whether that token belongs to the top-p set: it does if the tokens MORE likely than it add up
to less than p. If not, neither it nor anything less likely belongs, so they are excluded and it draws again.
(The idea is from FlashInfer's sorting-free samplers.)

    python labs/m11/11.7/topp.py                 # NVIDIA GPU + Triton; under a minute
"""
import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
import torch
import triton
import triton.language as tl


@triton.jit
def _topp(P, U, OUT, IT, V, stride_p, stride_u, top_p, BLOCK: tl.constexpr, MAX: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    P += row * stride_p
    low = -1.0                                             # tokens with probability <= low are out
    tok, done, it = 0, 0, 0
    while (done == 0) & (it < MAX):
        total = 0.0
        for c in range(0, V, BLOCK):                       # the mass that is still in play
            p = tl.load(P + c + offs, mask=c + offs < V, other=0.0)
            total += tl.sum(tl.where(p > low, p, 0.0), 0)
        target = tl.load(U + row * stride_u + it) * total
        cum = 0.0
        tok = V                                            # V means: nothing found yet
        for c in range(0, V, BLOCK):                       # draw: the first token whose running sum passes the target
            p = tl.load(P + c + offs, mask=c + offs < V, other=0.0)
            p = tl.where(p > low, p, 0.0)
            here = (cum + tl.cumsum(p, 0) > target) & (p > 0)
            tok = tl.minimum(tok, tl.min(tl.where(here, c + offs, V), 0))
            cum += tl.sum(p, 0)
        # Read the probability of THAT token. Taking a second maximum over `here` instead looks equivalent and isn't: a parallel
        # running sum isn't perfectly monotonic, and index and probability could come from two different tokens.
        pivot = tl.load(P + tok, mask=tok < V, other=0.0)
        above = 0.0
        for c in range(0, V, BLOCK):                       # the mass of everything more likely than the token we drew
            p = tl.load(P + c + offs, mask=c + offs < V, other=0.0)
            above += tl.sum(tl.where(p > pivot, p, 0.0), 0)
        it += 1
        if (above < top_p) & (tok < V):
            done = 1
        elif it < MAX:
            low = tl.maximum(low, pivot)
    tl.store(OUT + row, tl.minimum(tok, V - 1))
    tl.store(IT + row, it)


def topp_reject(probs, p, max_iter=32, block=4096):
    B, V = probs.shape
    out, it = (torch.empty(B, dtype=torch.int32, device=probs.device) for _ in range(2))
    u = torch.rand(B, max_iter, device=probs.device)
    _topp[(B,)](probs, u, out, it, V, probs.stride(0), u.stride(0), p, BLOCK=block, MAX=max_iter)
    return out.long(), it


def topp_sort(probs, p):
    s, i = probs.sort(-1, descending=True)
    keep = s.cumsum(-1) - s < p                            # the mass before this token is still below p
    return i.gather(-1, torch.multinomial(s * keep, 1))[:, 0]


def logits_like(kind, B, V):
    """Spread-out or concentrated distributions, by the scale of random logits."""
    return torch.randn(B, V, device="cuda") * {"peaked": 5.0, "typical": 3.0, "flat": 1.0}[kind]


ms = lambda f: triton.testing.do_bench(f, return_mode="median")

if __name__ == "__main__":
    torch.manual_seed(0)
    print(torch.cuda.get_device_name())
    # 1. is it the same distribution? one row, sampled many times
    probs = torch.softmax(logits_like("typical", 1, 1000), -1)
    s, i = probs[0].sort(descending=True)
    keep = s.cumsum(0) - s < 0.9
    want = torch.zeros(1000, device="cuda").scatter_(0, i, s * keep)
    want /= want.sum()
    n = 2_000_000
    print(f"\n1. {n:,} samples, V = 1,000, p = 0.9: the nucleus has {int(keep.sum())} tokens")
    for name, f in (("sort", lambda: topp_sort(probs.expand(n // 10, -1), 0.9)), ("rejection", lambda: topp_reject(probs.expand(n // 10, -1).contiguous(), 0.9)[0])):
        got = sum(torch.bincount(f(), minlength=1000).float() for _ in range(10)) / n
        print(f"   {name:<10} samples outside the nucleus: {float((got * (want == 0)).sum()) * n:.0f}   distance to the exact distribution: {float((got - want).abs().sum() / 2):.4f}")
    exact = torch.multinomial(want, n, replacement=True)
    print(f"   (an exact sampler has a distance of {float((torch.bincount(exact, minlength=1000) / n - want).abs().sum() / 2):.4f} at this sample size)")

    print("\n2. time per step, p = 0.9, typical logits")
    print(f"   {'vocabulary':>11}{'batch':>7}{'softmax':>11}{'sort':>11}{'rejection':>12}{'speedup':>9}")
    for V in (32_000, 128_256, 262_144):
        for B in (1, 16, 64):
            if B * V > 9e6:
                continue
            lg = logits_like("typical", B, V)
            pr = torch.softmax(lg, -1)
            a, b, c = ms(lambda: torch.softmax(lg, -1)), ms(lambda: topp_sort(pr, 0.9)), ms(lambda: topp_reject(pr, 0.9))
            print(f"   {V:>11,}{B:>7}{a:>8.3f} ms{b:>8.3f} ms{c:>9.3f} ms{b / c:>8.1f}x")

    print("\n3. how many draws it takes, V = 128,256, 64 rows")
    print(f"   {'logits':<9}{'p':>6}{'nucleus size':>14}{'draws: mean':>13}{'max':>5}{'time':>11}{'vs sort':>9}")
    for kind in ("peaked", "typical", "flat"):
        pr = torch.softmax(logits_like(kind, 64, 128_256), -1)
        s = pr.sort(-1, descending=True)[0]
        for p in (0.5, 0.9, 0.99):
            size = (s.cumsum(-1) - s < p).sum(-1).float().median()
            it = torch.stack([topp_reject(pr, p)[1] for _ in range(20)]).float()
            t = ms(lambda: topp_reject(pr, p))
            print(f"   {kind:<9}{p:>6}{int(size):>14,}{it.mean():>13.2f}{int(it.max()):>5}{t:>8.3f} ms{ms(lambda: topp_sort(pr, p)) / t:>8.1f}x")
