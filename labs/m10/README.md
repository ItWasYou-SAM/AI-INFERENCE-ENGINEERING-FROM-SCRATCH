# Module 10 labs: serving engine internals

| Lab | Files | Run | Needs | What it shows |
|:--|:--|:--|:--|:--|
| 10.1 | `10.1/batching.py` | `python batching.py` | PyTorch + SmolLM2 | decode step cost vs batch; static vs continuous batching, all at once and with random arrivals |
| 10.2 | `10.2/preemption.py` | `python preemption.py` | PyTorch + SmolLM2 | recompute vs swap cost per token; preemptions and redone work as the KV pool shrinks |
| 10.3 | `10.3/chunked_prefill.py` | `python chunked_prefill.py` | PyTorch + SmolLM2 | a long prompt arriving among 32 decoding users, with and without chunked prefill |
| 10.4 | `10.4/prefix_cache.py`, `10.4/radix.py` | `python prefix_cache.py`; `python radix.py` | PyTorch + SmolLM2; Python only | prefix-cache TTFT on a real model; block hashes vs radix tree hit rates; cache-aware ordering |
| 10.7 | `10.7/server.py`, `10.7/load_test.py` | `python server.py` then `python load_test.py` | PyTorch + SmolLM2 | an OpenAI-compatible server around the mini engine, and a load generator for any such server |
| 10.8 | `10.8/mini_engine.py` | `python mini_engine.py` | PyTorch + SmolLM2 | the mini engine itself: paged KV, continuous batching, chunked prefill, prefix caching, preemption; correctness checks |
| 10.9 | `10.9/scheduler_sim.py` | `python scheduler_sim.py` | Python only | why requests take hours under load: a scheduler simulator |
| 10.10 | `10.10/fairness.py` | `python fairness.py` | Python only | one greedy tenant under FCFS, request limits and a virtual token counter |

**The mini engine.** `10.8/mini_engine.py` serves SmolLM2-135M-Instruct (see [`../m09/README.md`](../m09/README.md) to download
it) with the same parts as vLLM V1: a block pool, requests, a scheduler, a model runner and an engine loop. The labs for 10.1–10.4
and 10.7 import it through `workload.py`, which also cuts prompts from the course's own prose. On a GPU it runs in FP16 and uses
PyTorch's FlashAttention varlen kernel; on a CPU (or in FP32) it falls back to one sequence at a time, which is slow but works.

The numbers in the chapters were measured on an RTX 3050 6GB Laptop GPU (sm_86, 20 SMs, ~168 GB/s), on AC power in the
**performance** power profile, with CUDA 13.5, PyTorch 2.15 (CUDA 13.2 build), safetensors 0.8 and tokenizers 0.23. Yours will
differ; compare the ratios.

**What this machine can't run.** The 7–8B vLLM deployment in 10.7 needs a GPU with 24 GB or more. The chapter gives the commands;
the measured numbers are an open contribution:
[issue #14](https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH/issues/14).
