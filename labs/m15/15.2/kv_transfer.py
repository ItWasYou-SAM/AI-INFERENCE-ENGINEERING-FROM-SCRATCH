"""15.2 Lab: prefill/decode disaggregation for real. Engine A prefills, its KV cache moves to engine B, and B decodes.

Two Module 10 engines with separate weights and separate KV pools. The check: the split pipeline must produce exactly the
tokens that one engine produces. Then: how long does the move take on each path, compared with prefilling again?

    python labs/m15/15.2/kv_transfer.py          # GPU recommended (about 1 GB of memory)
"""
import os
import random
import socket
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "m10"))
from workload import BLOCK, Config, Engine, Model, prompt_of  # noqa: E402

BLOCKS = 1024


def slots(blocks, n, device):
    """The cache positions of a request's first n tokens: its blocks are scattered over the pool."""
    b = torch.tensor(blocks, device=device)
    return (b[:, None] * BLOCK + torch.arange(BLOCK, device=device)).flatten()[:n]


def export_kv(model, blocks, n):
    s = slots(blocks, n, model.device)
    return torch.stack([model.k_cache[:, s], model.v_cache[:, s]])           # [2, layers, tokens, KV heads, head dim]


def import_kv(model, blocks, kv):
    s = slots(blocks, kv.shape[2], model.device)
    model.k_cache[:, s], model.v_cache[:, s] = kv[0], kv[1]


def disaggregated(a: Engine, b: Engine, prompt, n_out, move):
    ra = a.add_request(prompt, 1, ignore_eos=True)            # prefill, and the first token
    keep = None
    schedule = a.sched.schedule

    def hold():                                               # remember the blocks: the engine frees them when it finishes
        nonlocal keep
        out = schedule()
        keep = list(ra.blocks)
        return out
    a.sched.schedule = hold
    while a.has_work():
        a.step()
    a.sched.schedule = schedule
    kv = move(export_kv(a.model, keep, len(prompt)))          # nothing else runs on A, so the freed blocks are intact
    rb = b.add_request(prompt, n_out, ignore_eos=True)
    rb.output, rb.num_computed = list(ra.output), len(prompt)
    rb.blocks = b.pool.allocate(-(-len(prompt) // BLOCK))
    import_kv(b.model, rb.blocks, kv)
    while b.has_work():
        b.step()
    return rb.output


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(f, reps=5):
    best = 1e9
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        f()
        sync()
        best = min(best, time.perf_counter() - t)
    return best


def over_tcp(x):
    """Through CPU memory and a loopback TCP socket: what a deployment without RDMA does."""
    srv = socket.create_server(("127.0.0.1", 0))
    cpu = x.cpu()
    data = memoryview(cpu.numpy()).cast("B")
    out = torch.empty_like(cpu)
    view = memoryview(out.numpy()).cast("B")

    def recv():
        c, _ = srv.accept()
        got = 0
        while got < len(view):
            got += c.recv_into(view[got:])
        c.close()
    th = threading.Thread(target=recv)
    th.start()
    with socket.create_connection(srv.getsockname()) as s:
        s.sendall(data)
    th.join()
    srv.close()
    return out.to(x.device)


if __name__ == "__main__":
    A, B = (Engine(Config(num_blocks=BLOCKS), Model(BLOCKS)) for _ in range(2))
    dev, rng = A.model.device, random.Random(0)
    print(f"SmolLM2-135M on {dev}; {A.model.kv_bytes_per_token:,} bytes of KV per token\n")
    moves = [("device to device", lambda x: x.clone()), ("through CPU memory", lambda x: x.cpu().to(dev)), ("CPU + TCP socket", over_tcp)]
    prompts = [prompt_of(A.model.tok, n, rng) for n in (40, 333, 1500)]
    for name, mv in moves:
        same = [disaggregated(A, B, p, 48, mv) == B.generate([p], 48, ignore_eos=True)[0] for p in prompts]
        print(f"1. {name:<20} split output == one engine's output: {same}")
    one = B.generate([prompts[1]], 48, ignore_eos=True)[0]
    for name, damage in [("tokens in random order", lambda x: x[:, :, torch.randperm(x.shape[2], device=x.device)]),
                         ("each layer gets the next one's KV", lambda x: x.roll(1, 1)),
                         ("first half of the prompt missing", lambda x: torch.cat([x[:, :, :x.shape[2] // 2] * 0, x[:, :, x.shape[2] // 2:]], 2))]:
        out = disaggregated(A, B, prompts[1], 48, damage)
        print(f"   damaged on purpose: {name:<36} {sum(x == y for x, y in zip(out, one)):>2} of 48 tokens match")
    print(f"\n2. moving the KV, against computing it again\n   {'prompt':>7}{'KV size':>10}{'prefill':>10}" + "".join(f"{n:>21}" for n, _ in moves))
    for n in (256, 1024, 4096):
        p = prompt_of(A.model.tok, n, rng)
        pre = timed(lambda: A.generate([p], 1, ignore_eos=True), 3)
        bl = list(range(n // BLOCK))
        kv = export_kv(A.model, bl, n)
        row = "".join(f"{timed(lambda: import_kv(B.model, bl, mv(export_kv(A.model, bl, n)))) * 1e3:>18.1f} ms" for _, mv in moves)
        print(f"   {n:>7}{kv.numel() * kv.element_size() / 1e6:>7.1f} MB{pre * 1e3:>7.1f} ms{row}")
