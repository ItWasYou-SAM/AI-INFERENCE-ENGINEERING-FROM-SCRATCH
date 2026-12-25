# Module 14 labs: multi-GPU inference

None of these needs more than one GPU. They run the real algorithms on simulated GPUs, on CPU processes, or on one GPU.

| Lab | Files | Run | Needs | What it shows |
|:--|:--|:--|:--|:--|
| 14.1 | `14.1/collectives.py` | `python collectives.py` | NumPy | ring, doubling and naive all-reduce from send and receive, with bytes counted and times modelled |
| 14.2 | `14.2/tensor_parallel.py` | `python tensor_parallel.py` | PyTorch + SmolLM2-135M (CPU) | a real model split across 3 processes with 2 all-reduces per layer; same output as one process |
| 14.4 | `14.4/tp_vs_replicas.py` | `python tp_vs_replicas.py` | Python | a cost model of every way to divide 8 GPUs between tensor parallelism and replicas |
| 14.5 | `14.5/moe.py` | `python moe.py` | PyTorch, GPU optional | an MoE layer as a masked, looped and grouped GEMM, and the traffic of expert parallelism |

SmolLM2-135M-Instruct: see [`../m09/README.md`](../m09/README.md) to download it.

14.2 was measured on a 12th-gen Core i5 laptop CPU and 14.5 on an RTX 3050 6GB Laptop GPU, with PyTorch 2.15 (CUDA 13.2 build).

**Not measured here:** real tensor- and pipeline-parallel serving on a multi-GPU server. It is an open contribution; see [issue #21](https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH/issues/21).
