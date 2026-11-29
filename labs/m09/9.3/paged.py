"""Lab 9.3 — PagedAttention and block tables (CPU, NumPy)

Part 1: how much of a KV-cache pool holds real tokens? A stream of requests arrives at a server whose KV pool
holds 32,768 tokens (4 GiB for Mistral 7B in FP16, at 128 KiB per token, 9.1). Three ways to give each request
its memory:

  reserve max     reserve max_model_len = 4096 tokens up front (pre-vLLM serving systems)
  reserve exact   reserve prompt + max_tokens up front (needs the request's limit; still reserves output
                  that may never be generated, because generation can stop early)
  paged           blocks of B tokens, allocated as the sequence grows (vLLM)

Each policy admits requests in arrival order while their memory fits, and the lab reports how many run at
once and what fraction of the pool holds tokens that exist.

Part 2: attention through a block table. The keys and values of several sequences are scattered across a pool
of physical blocks; attention gathers them through each sequence's block table and must match attention over
a contiguous copy exactly.

Run:  python paged.py
"""
import numpy as np

POOL_TOKENS = 32768
MAX_LEN = 4096
rng = np.random.default_rng(0)


def workload(n=400):
    """Prompt and output lengths with the long tails real chat traffic has (lognormal); the request's
    max_tokens limit is 1024, and many outputs stop well before it."""
    prompt = np.clip(rng.lognormal(6.0, 0.9, n), 16, 3000).astype(int)        # median ~400 tokens
    out = np.clip(rng.lognormal(5.2, 0.9, n), 8, 1024).astype(int)            # median ~180 tokens
    return prompt, out, np.full(n, 1024)


def snapshot(policy, prompt, out, limit, block=16, progress=0.5):
    """Admit requests in order until the pool is full; each admitted request is `progress` of the way
    through its output. Returns (requests running, tokens that exist, tokens reserved)."""
    used = live = 0
    n = 0
    for p, o, lim in zip(prompt, out, limit):
        have = p + int(o * progress)                       # tokens this request has right now
        if policy == "reserve max":
            need = MAX_LEN
        elif policy == "reserve exact":
            need = p + lim
        else:
            need = -(-have // block) * block              # whole blocks, rounded up
        if used + need > POOL_TOKENS:
            break
        used += need
        live += have
        n += 1
    return n, live, used


def part1():
    prompt, out, limit = workload()
    print(f"Part 1: a {POOL_TOKENS:,}-token KV pool, requests with median prompt {int(np.median(prompt))} "
          f"and median output {int(np.median(out))} tokens (max_tokens 1024, max_model_len {MAX_LEN})")
    print(f"  {'policy':<20} {'running':>8} {'tokens live':>12} {'pool used for real tokens':>27}")
    for pol, blk in (("reserve max", 0), ("reserve exact", 0), ("paged, B = 16", 16), ("paged, B = 128", 128)):
        n, live, used = snapshot("paged" if blk else pol, prompt, out, limit, block=blk or 16)
        print(f"  {pol:<20} {n:>8} {live:>12,} {100 * live / POOL_TOKENS:>26.0f}%   (reserved {used:,})")
    # internal fragmentation of paging alone: the unused tail of each sequence's last block
    for B in (8, 16, 32, 128, 512):
        have = prompt + out // 2
        waste = (-(-have // B) * B - have).sum() / (-(-have // B) * B).sum()
        print(f"  block size {B:>4}: last-block waste {100 * waste:5.1f}% of allocated tokens")


def part2():
    B, n_blocks, d = 16, 64, 128                            # block size, physical blocks in the pool, head dim
    lengths = [37, 100, 5]                                  # three sequences of different lengths
    k_pool = np.zeros((n_blocks, B, d))
    v_pool = np.zeros((n_blocks, B, d))
    free = list(rng.permutation(n_blocks))                  # physical blocks handed out in no particular order
    tables, dense_k, dense_v = [], [], []
    for L in lengths:
        k, v = rng.standard_normal((L, d)), rng.standard_normal((L, d))
        dense_k.append(k); dense_v.append(v)
        table = [int(free.pop()) for _ in range(-(-L // B))]   # logical block i -> physical block table[i]
        for t in range(L):                                  # write token t into its slot
            k_pool[table[t // B], t % B] = k[t]
            v_pool[table[t // B], t % B] = v[t]
        tables.append(table)

    def attend(q, table, L):                                # one decode query against a paged sequence
        idx = np.arange(L)
        k = k_pool[np.array(table)[idx // B], idx % B]      # gather through the block table
        v = v_pool[np.array(table)[idx // B], idx % B]
        s = k @ q / np.sqrt(d)
        p = np.exp(s - s.max())
        return (p / p.sum()) @ v

    print(f"\nPart 2: {len(lengths)} sequences scattered over a pool of {n_blocks} blocks of {B} tokens")
    for i, L in enumerate(lengths):
        q = rng.standard_normal(d)
        s = dense_k[i] @ q / np.sqrt(d)
        p = np.exp(s - s.max())
        ref = (p / p.sum()) @ dense_v[i]
        err = np.abs(attend(q, tables[i], L) - ref).max()
        print(f"  sequence {i}: {L:>3} tokens, block table {tables[i]}  max |paged - contiguous| = {err:.0e}")


if __name__ == "__main__":
    part1()
    part2()
