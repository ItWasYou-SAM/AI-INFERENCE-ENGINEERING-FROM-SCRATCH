"""11.2 Lab: beam search vs greedy on a real model (SmolLM2-360M).

For each beam width W, keep the W highest-scoring partial sequences; each step, extend every beam by every token, and
keep the W best of the W x V candidates. A finished beam (end-of-turn token) waits in a list; the search stops when the
best unfinished beam can no longer beat the best finished one, or at the length limit.

Each step reruns every beam's whole sequence (no KV cache), which is slow but keeps the code short; a real engine
shares the prompt's blocks between beams and copies a block only when two beams diverge inside it (9.3).

    python beam.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from spec import BLOCK, BlockPool, Model, Seq  # noqa: E402

EOS = 2  # <|im_end|>


def logprobs(m, seqs):
    pool = BlockPool(m.k_cache.shape[1] // BLOCK, False)
    batch = [(Seq(s, 0, pool.allocate(-(-len(s) // BLOCK))), len(s)) for s in seqs]
    return torch.log_softmax(m.forward(batch).float(), -1)


def beam_search(m, prompt, W, max_new, alpha=1.0):
    """Returns (tokens, sum log p). Finished beams are ranked by sum log p / length^alpha (length normalization)."""
    beams = [(prompt, 0.0)]
    done = []
    norm = lambda toks, lp: lp / max(1, len(toks) - len(prompt)) ** alpha
    forwards = 0
    for _ in range(max_new):
        lp = logprobs(m, [b for b, _ in beams])
        forwards += 1
        scores = torch.tensor([s for _, s in beams], device=lp.device)[:, None] + lp
        top = scores.flatten().topk(2 * W)                        # 2W so that W survive after removing finished ones
        nxt = []
        for v, i in zip(top.values.tolist(), top.indices.tolist()):
            b, t = divmod(i, lp.shape[1])
            seq = beams[b][0] + [t]
            if t == EOS:
                done.append((seq, v))
            else:
                nxt.append((seq, v))
            if len(nxt) == W:
                break
        beams = nxt
        if done and len(done) >= W and max(norm(s, v) for s, v in done) >= max(norm(s, v) for s, v in beams):
            break
    pool = done or beams
    best = max(pool, key=lambda sv: norm(*sv))
    return best[0][len(prompt):], best[1], forwards


def chat(tok, user):
    return tok.encode(f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n").ids


def main():
    m = Model(4096, size="360M")
    tok = m.tok
    prompts = ["What is the boiling point of water at sea level?", "Translate to French: The cat is sleeping on the warm windowsill.",
               "Give one sentence explaining what a CPU does.", "Write a two-line poem about rain.",
               "List three primary colors.", "Who wrote Romeo and Juliet?"]
    print(f"Greedy vs beam search on SmolLM2-360M, {len(prompts)} prompts, up to 60 tokens, length-normalized scores\n")
    print(f"  {'method':<12}{'mean log p / token':>20}{'mean length':>13}{'forwards':>10}{'  beams x forwards':>18}")
    texts = {}
    for W in (1, 2, 4, 8):
        tot_lp = tot_n = tot_f = 0
        texts[W] = []
        for p in prompts:
            out, lp, f = beam_search(m, chat(tok, p), W, 60)
            tot_lp += lp
            tot_n += len(out)
            tot_f += f
            texts[W].append(tok.decode([t for t in out if t != EOS]))
        name = "greedy" if W == 1 else f"beam {W}"
        print(f"  {name:<12}{tot_lp / tot_n:>20.3f}{tot_n / len(prompts):>13.1f}{tot_f:>10}{W * tot_f:>18}")
    for i in (1, 3):
        print(f"\n  {prompts[i]}")
        for W in (1, 4):
            print(f"    {'greedy' if W == 1 else 'beam 4':<7} {texts[W][i]!r}")
    # the beam-search curse on open-ended text: the most likely continuation is often a dull or looping one
    story = chat(tok, "Write a short story about a dragon.")
    print("\n  Open-ended: 'Write a short story about a dragon.' (60 tokens, no length normalization)")
    for W in (1, 4):
        out, lp, _ = beam_search(m, story, W, 60, alpha=0)
        print(f"    {'greedy' if W == 1 else 'beam 4':<7} log p {lp:7.1f}  ...{tok.decode([t for t in out if t != EOS])[-110:]!r}")


if __name__ == "__main__":
    main()
