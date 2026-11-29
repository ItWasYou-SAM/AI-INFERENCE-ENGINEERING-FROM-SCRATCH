"""11.6 Lab: structured output with token masks.

1. Compile a regex for a JSON schema into a character-level DFA.
2. Turn the DFA into token masks over a BPE-like vocabulary: token t is allowed in state s if walking t's characters
   from s never hits the dead state.
3. Measure: computing the mask at every step vs precomputing one mask per DFA state.
4. Decode with a stand-in "model" (random logits) under the mask. Every output parses.

    python labs/m11/11.6/grammar_mask.py
"""
import json
import math
import random
import string
import time

# ── 1. A tiny regex → NFA → DFA ─────────────────────────────────────────────────────
# Supports: literals, escapes (\\" \\{ ...), character classes [a-z0-9 ], groups ( ), | , * , + , ?
ALPHABET = [chr(c) for c in range(32, 127)]


class NFA:
    def __init__(self):
        self.eps: list[set[int]] = []
        self.edges: list[list[tuple[set[str], int]]] = []

    def state(self) -> int:
        self.eps.append(set())
        self.edges.append([])
        return len(self.eps) - 1


def parse(rx: str, nfa: NFA):
    """Recursive-descent Thompson construction. Returns (start, accept)."""
    pos = 0

    def peek():
        return rx[pos] if pos < len(rx) else None

    def atom():
        nonlocal pos
        c = rx[pos]
        if c == "(":
            pos += 1
            s, a = alt()
            assert rx[pos] == ")"
            pos += 1
            return s, a
        if c == "[":
            end = rx.index("]", pos)
            body, chars, i = rx[pos + 1:end], set(), 0
            while i < len(body):
                if i + 2 < len(body) and body[i + 1] == "-":
                    chars |= {chr(x) for x in range(ord(body[i]), ord(body[i + 2]) + 1)}
                    i += 3
                else:
                    chars.add(body[i])
                    i += 1
            pos = end + 1
        elif c == "\\":
            chars, pos = {rx[pos + 1]}, pos + 2
        else:
            chars, pos = {c}, pos + 1
        s, a = nfa.state(), nfa.state()
        nfa.edges[s].append((chars, a))
        return s, a

    def repeat():
        nonlocal pos
        s, a = atom()
        while peek() in ("*", "+", "?"):
            op = rx[pos]
            pos += 1
            ns, na = nfa.state(), nfa.state()
            nfa.eps[ns].add(s)
            nfa.eps[a].add(na)
            if op in "*?":
                nfa.eps[ns].add(na)
            if op in "*+":
                nfa.eps[a].add(s)
            s, a = ns, na
        return s, a

    def concat():
        s, a = repeat()
        while peek() not in (None, "|", ")"):
            s2, a2 = repeat()
            nfa.eps[a].add(s2)
            a = a2
        return s, a

    def alt():
        nonlocal pos
        s, a = concat()
        while peek() == "|":
            pos += 1
            s2, a2 = concat()
            ns, na = nfa.state(), nfa.state()
            nfa.eps[ns] |= {s, s2}
            nfa.eps[a].add(na)
            nfa.eps[a2].add(na)
            s, a = ns, na
        return s, a

    return alt()


def compile_dfa(rx: str):
    """Subset construction. Returns (transitions, start, accepting). State -1 is dead."""
    nfa = NFA()
    start, accept = parse(rx, nfa)

    def closure(states):
        stack, seen = list(states), set(states)
        while stack:
            for t in nfa.eps[stack.pop()]:
                if t not in seen:
                    seen.add(t)
                    stack.append(t)
        return frozenset(seen)

    d0 = closure({start})
    ids, trans, todo = {d0: 0}, [{}], [d0]
    while todo:
        cur = todo.pop()
        for ch in ALPHABET:
            nxt = {t for s in cur for chars, t in nfa.edges[s] if ch in chars}
            if not nxt:
                continue
            nxt = closure(nxt)
            if nxt not in ids:
                ids[nxt] = len(trans)
                trans.append({})
                todo.append(nxt)
            trans[ids[cur]][ch] = ids[nxt]
    accepting = {i for s, i in ids.items() if accept in s}
    return trans, 0, accepting


# A schema as a regex: {"name": "<lowercase words>", "age": <int>, "tags": ["<word>", ...]}
WORD = '[a-z]+( [a-z]+)*'
SCHEMA = ('\\{"name": "' + WORD + '", "age": (0|[1-9][0-9]*), "tags": \\[("[a-z]+"(, "[a-z]+")*)?\\]\\}')
trans, START, ACCEPT = compile_dfa(SCHEMA)


def walk(state: int, text: str) -> int:
    for ch in text:
        state = trans[state].get(ch, -1)
        if state < 0:
            return -1
    return state


# ── 2. A BPE-like vocabulary ────────────────────────────────────────────────────────
rng = random.Random(0)
EOS = "<eos>"
vocab = [EOS] + ALPHABET[:]
vocab += ['{"', '":', '", "', '": "', '": ', ', "', '"]', '["', '"}', '}', '{', '"', ', ', ' "', '":"', '\n', '  ',
          "name", "age", "tags", '"name', '"age', '"tags', "null", "true", "false"]
syllables = ["an", "el", "or", "ta", "mi", "ka", "ri", "lo", "en", "is", "on", "ar", "us", "ne", "ve", "da"]
for _ in range(32_000 - len(vocab)):   # 32K draws of filler: words, numbers and junk, like a real BPE vocab
    k = rng.random()
    if k < 0.5:
        w = "".join(rng.choice(syllables) for _ in range(rng.randint(1, 4)))
        vocab.append(rng.choice(["", " "]) + w)
    elif k < 0.7:
        vocab.append(str(rng.randint(0, 99999)))
    else:
        vocab.append("".join(rng.choice(string.ascii_letters + string.digits + ' .,:;"{}[]_-')
                             for _ in range(rng.randint(2, 6))))
vocab = list(dict.fromkeys(vocab))      # drop duplicate draws: about 23K distinct tokens remain
V = len(vocab)


def mask_naive(state: int) -> list[bool]:
    ok = [walk(state, t) >= 0 for t in vocab]
    ok[0] = state in ACCEPT          # EOS only when the output is complete
    return ok


print(f"Schema regex compiles to a DFA with {len(trans)} states; vocabulary has {V:,} tokens")

# ── 3. Cost: mask every step vs precompute per state ────────────────────────────────
t0 = time.perf_counter()
m = mask_naive(START)
naive_ms = (time.perf_counter() - t0) * 1e3
print(f"\nNaive mask for one step: {naive_ms:.1f} ms in Python "
      f"({sum(m)} of {V:,} tokens allowed in the start state)")

t0 = time.perf_counter()
cache = {s: mask_naive(s) for s in range(len(trans))}
pre_ms = (time.perf_counter() - t0) * 1e3
print(f"Precompute masks for all {len(trans)} states: {pre_ms:.0f} ms once; "
      f"then a lookup per step. Memory: {len(trans)} × {V:,} bits = {len(trans) * V / 8 / 1024:.0f} KiB")
allowed = [sum(cache[s]) for s in range(len(trans))]
print(f"Allowed tokens per state: min {min(allowed)}, median {sorted(allowed)[len(allowed) // 2]}, max {max(allowed)}")

# ── 4. Constrained decoding with a stand-in model ──────────────────────────────────
def fake_logits():
    """A 'model' that knows nothing about JSON: random scores, with some favourite tokens."""
    return [rng.gauss(0, 1) + (2.0 if i < 128 else 0.0) for i in range(V)]


def generate(constrained: bool, max_tokens: int = 60) -> str:
    out, state = "", START
    for _ in range(max_tokens):
        logits = fake_logits()
        if constrained:
            mask = cache[state]
            logits = [l if ok else -math.inf for l, ok in zip(logits, mask)]
        tok = max(range(V), key=logits.__getitem__)        # greedy
        if tok == 0:
            break
        out += vocab[tok]
        state = walk(state, vocab[tok]) if constrained else state
        if constrained and state in ACCEPT and rng.random() < 0.3:
            break
    return out


print("\nUnconstrained output (first 70 chars):")
print("  " + repr(generate(False)[:70]))
print("Constrained outputs:")
valid = 0
for _ in range(5):
    s = generate(True, max_tokens=400)
    try:
        json.loads(s)
        valid += 1
    except json.JSONDecodeError:
        pass
    print("  " + s)
print(f"{valid}/5 constrained outputs parse with json.loads")
