"""11.5 Lab: when speculation stops paying off. Speculative decoding's speedup as the batch grows, on real models.

Target SmolLM2-360M; drafts: prompt lookup (k = 4) and SmolLM2-135M (k = 2). Two tasks: chat, where drafts are often wrong,
and copy-edit, where they are often right. For each batch size, every method decodes the same prompts; the table reports
output tokens per second and the speedup over plain decoding at that batch size.

    python crossover.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "11.3"))
from spec import Model, SpecDecoder, Stream, sync, timed  # noqa: E402
from speculative import tasks  # noqa: E402

MAX_NEW = 96


def throughput(T, D, k, prompts, batch):
    ps = (prompts * (batch // len(prompts) + 1))[:batch]
    sd = SpecDecoder(T, D, k)
    st = [Stream(p, MAX_NEW) for p in ps]
    sync(T)
    _, dt = timed(lambda: (sd.generate(st), sync(T)))
    acc, prop = sum(s.accepted for s in st), sum(s.proposed for s in st)
    return sum(len(s.out) for s in st) / dt, (acc / prop if prop else None)


def main():
    T, D = Model(2048, size="360M"), Model(2048, size="135M")          # 32,768 tokens of KV each: enough for batch 64
    tk = tasks(T.tok)
    throughput(T, D, 2, tk["chat"], 4)                        # warm up
    print(f"Speculative decoding vs batch size: SmolLM2-360M target, {MAX_NEW} new tokens per request, greedy, FP16\n")
    for task in ("chat", "copy-edit"):
        print(f"{task}")
        print(f"  {'batch':>5}{'plain tok/s':>13}{'lookup k=4':>14}{'speedup':>9}{'draft k=2':>13}{'speedup':>9}")
        for b in (1, 4, 16, 32, 64):
            plain, _ = throughput(T, None, 0, tk[task], b)
            look, a1 = throughput(T, None, 4, tk[task], b)
            drft, a2 = throughput(T, D, 2, tk[task], b)
            print(f"  {b:>5}{plain:>13,.0f}{look:>14,.0f}{look / plain:>8.2f}x{drft:>13,.0f}{drft / plain:>8.2f}x"
                  f"   (accepted {a1:.0%} / {a2:.0%})")
        print()


if __name__ == "__main__":
    main()
