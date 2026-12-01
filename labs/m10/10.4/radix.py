"""10.4 Lab, part 2: how much prompt can a prefix cache reuse? Block hashes (vLLM) vs a radix tree (SGLang), on the CPU.

Both caches hold at most CAPACITY tokens of KV and evict least-recently-used entries. Three workloads:

  multi-turn chat   200 conversations of 6 turns; each turn's prompt is the whole conversation so far
  few-shot          one 1,200-token instruction + examples block, then a different 40-200-token question
  agent loop        30 agents, each re-sending a growing transcript after every tool call

Then: does the ORDER requests are served in matter, for a cache that can't hold everything? (SGLang's cache-aware
scheduling, 10.6.)

    python radix.py
"""
import random
from collections import OrderedDict

BLOCK = 16


class BlockHashCache:
    """vLLM-style: the cache key of a block is the hash of every token up to and including it. Only full blocks count."""

    def __init__(self, capacity: int):
        self.cap = capacity // BLOCK
        self.lru: OrderedDict[int, None] = OrderedDict()

    def match_and_insert(self, toks: list[int]) -> int:
        hashes, h = [], 0
        for i in range(len(toks) // BLOCK):
            h = hash((h, tuple(toks[i * BLOCK:(i + 1) * BLOCK])))
            hashes.append(h)
        hit = 0
        for h in hashes:
            if h not in self.lru:
                break
            hit += 1
        for h in hashes:                       # touch the hits, insert the rest
            self.lru[h] = None
            self.lru.move_to_end(h)
        while len(self.lru) > self.cap:
            self.lru.popitem(last=False)       # (a real engine evicts only blocks no running request uses)
        return hit * BLOCK


class Node:
    __slots__ = ("key", "children", "parent", "last")

    def __init__(self, key=(), parent=None):
        self.key, self.children, self.parent, self.last = key, {}, parent, 0


class RadixCache:
    """SGLang-style: a radix tree whose edges are token sequences of any length. Matches to the token, not the block."""

    def __init__(self, capacity: int):
        self.cap, self.size, self.clock = capacity, 0, 0
        self.root = Node()

    def match_and_insert(self, toks: list[int]) -> int:
        self.clock += 1
        node, i = self.root, 0
        while i < len(toks):
            child = node.children.get(toks[i])
            if child is None:
                break
            k = child.key
            n = 0
            while n < len(k) and i + n < len(toks) and k[n] == toks[i + n]:
                n += 1
            if n < len(k):                     # split the edge where the new sequence diverges
                mid = Node(k[:n], node)
                node.children[toks[i]] = mid
                child.key, child.parent = k[n:], mid
                mid.children[k[n]] = child
                mid.last = child.last
                child = mid
            child.last = self.clock
            node, i = child, i + n
            if n < len(child.key):
                break
        hit = i
        if i < len(toks):                      # the unmatched tail becomes a new leaf
            leaf = Node(tuple(toks[i:]), node)
            leaf.last = self.clock
            node.children[toks[i]] = leaf
            self.size += len(leaf.key)
        n = node
        while n is not None:
            n.last = self.clock
            n = n.parent
        self.evict()
        return hit

    def evict(self):
        while self.size > self.cap:
            leaves, stack = [], [self.root]
            while stack:
                n = stack.pop()
                stack.extend(n.children.values())
                if not n.children and n is not self.root:
                    leaves.append(n)
            leaf = min(leaves, key=lambda n: n.last)       # least recently used leaf
            drop = min(len(leaf.key), self.size - self.cap)
            if drop == len(leaf.key):
                del leaf.parent.children[leaf.key[0]]
            else:
                leaf.key = leaf.key[: len(leaf.key) - drop]    # trim from the end of the leaf
            self.size -= drop


def words(rng, n):
    return [rng.randrange(1000, 50_000) for _ in range(n)]


def multi_turn(rng):
    convs = [dict(id=i, hist=words(rng, rng.randint(30, 300)), turns=0) for i in range(200)]
    sys_prompt = words(rng, 400)                     # the same system prompt for every conversation
    out = []
    active = list(range(len(convs)))
    while active:
        c = convs[rng.choice(active)]
        c["hist"] += words(rng, rng.randint(10, 120))   # the user's new message
        out.append((c["id"], sys_prompt + c["hist"]))
        c["hist"] += words(rng, rng.randint(40, 400))   # the assistant's answer joins the history
        c["turns"] += 1
        active = [i for i in active if convs[i]["turns"] < 6]
    return out


def few_shot(rng):
    shared = words(rng, 1200)
    return [(i, shared + words(rng, rng.randint(40, 200))) for i in range(1000)]


def agent_loop(rng):
    agents = [words(rng, rng.randint(500, 1500)) for _ in range(30)]
    out = []
    for _ in range(600):
        a = rng.randrange(len(agents))
        agents[a] += words(rng, rng.randint(20, 300))   # tool result + model's next step
        out.append((a, list(agents[a])))
    return out


def many_apps(rng):
    apps = [words(rng, 1000) for _ in range(40)]
    return [(i, apps[rng.randrange(40)] + words(rng, rng.randint(50, 200))) for i in range(2000)]


def run(workload, cache) -> float:
    total = hit = 0
    for _, p in workload:
        hit += cache.match_and_insert(p)
        total += len(p)
    return hit / total


def prefix_len(cache: RadixCache, toks) -> int:
    """How much of toks the tree holds, without changing it."""
    node, i = cache.root, 0
    while i < len(toks):
        child = node.children.get(toks[i])
        if child is None:
            break
        n = 0
        while n < len(child.key) and i + n < len(toks) and child.key[n] == toks[i + n]:
            n += 1
        i += n
        if n < len(child.key):
            break
        node = child
    return i


def run_ordered(workload, cache, order: str, window: int = 128) -> float:
    """Requests arrive in windows (the waiting queue); serve each window FCFS or longest-prefix-match first (SGLang's LPM).
    The requests must be independent: a conversation's next turn can't be waiting before its previous answer exists."""
    total = hit = 0
    for s in range(0, len(workload), window):
        queue = list(workload[s:s + window])
        while queue:
            j = max(range(len(queue)), key=lambda j: prefix_len(cache, queue[j][1])) if order == "lpm" else 0
            _, p = queue.pop(j)
            hit += cache.match_and_insert(p)
            total += len(p)
    return hit / total


def main():
    print("prompt tokens served from cache (higher is better)\n")
    print(f"{'workload':<18}{'requests':>9}{'avg prompt':>12}{'capacity':>10}{'block hash':>12}{'radix':>8}")
    for name, gen in (("multi-turn chat", multi_turn), ("few-shot", few_shot), ("agent loop", agent_loop)):
        w = gen(random.Random(0))
        avg = sum(len(p) for _, p in w) / len(w)
        for cap in (50_000, 400_000):
            print(f"{name:<18}{len(w):>9}{avg:>12,.0f}{cap:>10,}{run(w, BlockHashCache(cap)):>12.1%}{run(w, RadixCache(cap)):>8.1%}")
    print("\nMany apps: 40 different 1,000-token system prompts, 2,000 independent requests arriving interleaved.")
    print("A 20,000-token radix cache holds about 15 of the prompts; each window of 128 waiting requests is served")
    print(f"{'order':<26}{'cached':>8}")
    w = many_apps(random.Random(0))
    for order, name in (("fcfs", "first come, first served"), ("lpm", "longest prefix first")):
        print(f"{name:<26}{run_ordered(w, RadixCache(20_000), order):>8.1%}")

if __name__ == "__main__":
    main()
