"""13.2 Lab: four facts about percentiles, by simulation. Needs NumPy only.

    python labs/m13/13.2/percentiles.py
"""
import numpy as np

rng = np.random.default_rng(0)
pc = lambda x, p: np.percentile(x, p, method="inverted_cdf")

print("1. Queueing makes the tail (one server, Poisson arrivals, 1 s mean service, exponential)")
print(f"   {'load':>6}{'mean':>8}{'p50':>8}{'p95':>8}{'p99':>8}   (time in system, s)")
for rho in (0.5, 0.7, 0.8, 0.9, 0.95):
    n = 400_000
    gap, svc = rng.exponential(1 / rho, n), rng.exponential(1.0, n)
    done, t, lat = 0.0, 0.0, np.empty(n)
    for i in range(n):                       # Lindley's recursion: start when you arrive or when the server frees up
        t += gap[i]
        done = max(done, t) + svc[i]
        lat[i] = done - t
    print(f"   {rho:>6.0%}{lat.mean():>8.1f}{pc(lat, 50):>8.1f}{pc(lat, 95):>8.1f}{pc(lat, 99):>8.1f}")

print("\n2. Averaging percentiles is wrong. Three replicas, one of them slow and quiet:")
reps = [rng.lognormal(np.log(m), 0.4, n) for m, n in ((0.2, 50_000), (0.2, 45_000), (1.5, 5_000))]
for i, r in enumerate(reps):
    print(f"   replica {i}: {len(r):>6,} requests  p99 = {pc(r, 99):.2f} s")
print(f"   mean of the three p99s = {np.mean([pc(r, 99) for r in reps]):.2f} s;  p99 of all requests = {pc(np.concatenate(reps), 99):.2f} s")

print("\n3. Fan-out: an agent that makes N calls waits for the slowest one")
one = rng.lognormal(np.log(0.3), 0.6, 2_000_000)
p99 = pc(one, 99)
print(f"   one call: p50 = {pc(one, 50):.2f} s, p99 = {p99:.2f} s")
for n in (1, 5, 20, 100):
    m = one[: len(one) // n * n].reshape(-1, n).max(1)
    print(f"   {n:>3} parallel calls: p50 = {pc(m, 50):.2f} s; {np.mean(m > p99):>4.0%} of tasks hit at least one p99 call (1 - 0.99^{n} = {1 - 0.99 ** n:.0%})")

print("\n4. A p99 from few samples is mostly noise (true p99 above; 2,000 repeated tests each)")
for n in (50, 100, 500, 2000, 10000):
    e = np.array([pc(rng.choice(one, n), 99) for _ in range(2000)])
    lo, hi = np.percentile(e, [5, 95])
    print(f"   {n:>6,} requests: 90% of tests report a p99 between {lo:.2f} and {hi:.2f} s")
