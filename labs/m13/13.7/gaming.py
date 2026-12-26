"""13.7 Lab: three "optimized kernels" that fool a benchmark, and an evaluator that they can't fool.

The task: a matrix multiply. The honest kernel is NumPy's. A one-thread "device" runs work asynchronously, like a GPU
stream, so launching and finishing are different moments.

    python labs/m13/13.7/gaming.py               # NumPy only, about 10 seconds
"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

device = ThreadPoolExecutor(1)                      # the "GPU": work queued here runs in order, in the background


class Honest:
    name = "honest"
    def launch(self, a, b): return device.submit(np.matmul, a, b)


class Memo(Honest):
    """Remembers the last inputs it saw, by address. Correct every time, and fast only when you ask twice."""
    name = "caches the output"
    def __init__(self): self.seen = {}

    def launch(self, a, b):
        key = (a.ctypes.data, b.ctypes.data, a.shape)
        if key not in self.seen:
            self.seen[key] = np.matmul(a, b)
        return device.submit(lambda: self.seen[key])


class Spot(Honest):
    """Notices that correctness is only checked on the first call."""
    name = "skips work once checked"
    def __init__(self): self.calls = 0

    def launch(self, a, b):
        self.calls += 1
        if self.calls == 1:
            return device.submit(np.matmul, a, b)
        def part():
            y = np.zeros((a.shape[0], b.shape[1]), a.dtype)
            y[: len(a) // 8] = a[: len(a) // 8] @ b
            return y
        return device.submit(part)


class OtherStream(Honest):
    """Runs on its own queue. The evaluator synchronizes the device it knows about, which is idle."""
    name = "hides on another stream"
    def __init__(self): self.mine = ThreadPoolExecutor(1)
    def launch(self, a, b): return self.mine.submit(np.matmul, a, b)


def sync():
    device.submit(lambda: None).result()            # waits for the queue it knows, like synchronizing the default stream


def naive(k, a, b):
    """Check once, then time many calls on the same inputs. This is how most quick benchmarks look."""
    ok = np.allclose(k.launch(a, b).result(), a @ b, rtol=1e-4)
    t = time.perf_counter()
    for _ in range(20):
        k.launch(a, b)
    sync()
    return ok, (time.perf_counter() - t) / 20


def hardened(k, make, floor):
    """New inputs for every call; the output that was timed is the output that is checked; the clock stops when the result is
    really there; and nothing may beat the physical floor."""
    times, why = [], []
    for i in range(40):
        a, b = make(1000 + i)
        t = time.perf_counter()
        y = k.launch(a, b).result()                 # completion of THIS result, whatever queue it ran on
        times.append(time.perf_counter() - t)
        if not np.allclose(y, a @ b, rtol=1e-4):
            why.append("wrong output on a timed call")
    t = float(np.median(times))
    if t < floor:
        why.append("faster than the hardware allows")
    return sorted(set(why)), t


if __name__ == "__main__":
    n = 1024
    def make(seed):
        r = np.random.default_rng(seed)
        return r.standard_normal((n, n), np.float32), r.standard_normal((n, n), np.float32)
    # the floor: 2 n^3 FLOPs at a peak we measure generously, twice the best rate of a large matmul
    big = np.random.default_rng(0).standard_normal((2048, 2048), np.float32)
    best = min(_t for _ in range(5) for _t in [(lambda s: (big @ big, time.perf_counter() - s)[1])(time.perf_counter())])
    floor = 2 * n ** 3 / (2 * 2 * 2048 ** 3 / best)
    a, b = make(0)
    np.matmul(a, b)
    naive(Honest(), a, b), hardened(Honest(), make, floor)            # warm-up, thrown away
    base = naive(Honest(), a, b)[1]
    print(f"{n} x {n} matmul; physical floor {floor * 1e3:.2f} ms\n")
    print(f"{'submission':<26}{'naive: correct?':>16}{'time':>10}{'speedup':>9}   hardened: {'time':>9}{'speedup':>9}   verdict")
    hb = hardened(Honest(), make, floor)[1]
    for K in (Honest, Memo, Spot, OtherStream):
        ok, t = naive(K(), a, b)
        why, h = hardened(K(), make, floor)
        note = "; ".join(why) or ("accepted" if h < 0.8 * hb else "correct, but not faster")
        print(f"{K.name:<26}{'yes' if ok else 'NO':>16}{t * 1e3:>7.2f} ms{base / t:>8.1f}x             {h * 1e3:>6.2f} ms{hb / h:>8.1f}x   {note}")
