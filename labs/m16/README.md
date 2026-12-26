# Module 16 labs: economics and the control plane

| Lab | Files | Run | Needs | What it shows |
|:--|:--|:--|:--|:--|
| 16.1 | `16.1/cost.py` | `python cost.py --price 3.00` | Python | dollars per million tokens against workload, batch, prefix cache and utilization |
| 16.2 | `16.2/capacity.py` | `python capacity.py` | Python (30 seconds) | how many GPUs each SLO needs, and why small pools need more headroom |
| 16.3 | `16.3/cascade.py` | `python cascade.py` | PyTorch + SmolLM2-135M and -1.7B, a 6 GB GPU | a cascade of two real models: cost, quality and a random baseline |
| 16.5 | `16.5/migration.py` | `python migration.py` | Python | five fixes in a row, and where the bottleneck goes after each |

16.1, 16.2 and 16.5 use the fleet simulator in [`../m15/sim.py`](../m15/README.md) with a first-order cost model. Compare rows, not absolute numbers. Prices are
inputs: look up today's.

16.3 downloads nothing itself. See [`../m12/README.md`](../m12/README.md) for the 1.7B model and [`../m09/README.md`](../m09/README.md) for the 135M one. It was run on an
RTX 3050 6GB Laptop GPU.
