"""15.1 Lab, part 2: is a small prefill chunk free? Times one real engine step with 16 decodes plus a chunk of p tokens.

If the chunk's compute hid behind the weight reads, the step would not get longer until p is large. If nothing overlaps,
it grows by the chunk's own time from the first token on. The simulator (sim.py) can assume either.

    python labs/m15/15.1/mixed_step.py           # GPU recommended; a few seconds
"""
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m10"))
from workload import BLOCK, Config, Engine, Model, prompt_of  # noqa: E402


def step_ms(model, decodes, chunk, reps=30):
    eng, rng = Engine(Config(num_blocks=2048), model), random.Random(0)
    batch = []
    for i in range(decodes + (chunk > 0)):
        r = eng.add_request(prompt_of(model.tok, 512 if i < decodes else chunk, rng), 1)
        n = len(r.prompt)
        r.blocks = eng.pool.allocate(-(-n // BLOCK))
        r.num_computed = n - 1 if i < decodes else 0
        batch.append((r, n - r.num_computed))
    ts = []
    for _ in range(reps + 5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        model.forward(batch)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return sorted(ts[5:])[reps // 2]


if __name__ == "__main__":
    m = Model(2048)
    base = step_ms(m, 16, 0)
    print(f"SmolLM2-135M, 16 requests decoding with 512 tokens of context each: {base:.1f} ms per step\n")
    print(f"{'chunk':>7}{'mixed step':>13}{'added':>9}{'chunk alone':>14}{'added / alone':>15}")
    for p in (32, 64, 128, 256, 512, 1024):
        mix, alone = step_ms(m, 16, p), step_ms(m, 0, p)
        print(f"{p:>7}{mix:>10.1f} ms{mix - base:>+6.1f} ms{alone:>11.1f} ms{(mix - base) / alone:>14.0%}")
