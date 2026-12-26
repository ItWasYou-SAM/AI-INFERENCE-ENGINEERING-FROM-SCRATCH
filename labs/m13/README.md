# Module 13 labs: measurement and benchmarking

| Lab | Files | Run | Needs | What it shows |
|:--|:--|:--|:--|:--|
| 13.2 | `13.2/percentiles.py` | `python percentiles.py` | NumPy | how load makes the tail, why percentiles can't be averaged, fan-out, and how noisy a p99 is |
| 13.3 | `13.3/serve.py`, `13.3/watch.py` | `python serve.py --num-blocks 600`, then `python watch.py --demo` | PyTorch + SmolLM2, GPU recommended | vLLM-style metrics on the 10.7 server, and a 100-line Prometheus that watches it run out of KV cache |
| 13.3 | `13.3/compose.yml`, `prometheus.yml`, `alerts.yml` | `docker compose -f compose.yml up` | Docker | the real Prometheus and Grafana against any vLLM server (not run on the course machine) |
| 13.4 | `13.4/sweep.py` | `python sweep.py --url http://127.0.0.1:8000` | a running OpenAI-compatible server | closed-loop vs open-loop load, and the rate at which goodput collapses |
| 13.5 | `13.5/pitfalls.py` | `python pitfalls.py` | PyTorch + SmolLM2, GPU recommended | five ways to get a different number out of the same engine |
| 13.6 | `13.6/batch_invariance.py` | `python batch_invariance.py` | PyTorch, GPU optional | why a request's bits depend on its batch |
| 13.7 | `13.7/gaming.py` | `python gaming.py` | NumPy | three cheating kernels against a naive and a hardened evaluator |

`loadgen.py` is shared: open- and closed-loop load generation, and the metrics of 13.1, with the standard library only.

SmolLM2-135M-Instruct is the model everywhere (see [`../m09/README.md`](../m09/README.md) to download it).

The numbers in chapters 13.3–13.5 were measured on an RTX 3050 6GB Laptop GPU on AC power in the **performance** profile, with driver
620.73, PyTorch 2.15 (CUDA 13.2 build), safetensors 0.8 and tokenizers 0.23, starting each run below 60 °C.
