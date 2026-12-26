# Capstone: ship one service

| Part | Files | Run | What it does |
|:--|:--|:--|:--|
| C.1 | `smoke.py` | `python smoke.py --url http://127.0.0.1:8000` | ten checks that a server is ready to be measured |
| C.2 | `bench.py` | `python bench.py run --name baseline --note "<server command>"` | the same open-loop traffic against every variant; one JSON file each |
| C.3 | `router.py` | `python router.py --servers http://127.0.0.1:8001 http://127.0.0.1:8002` | session affinity, retries and a circuit breaker in front of several servers |
| C.3 | `failover.py` | `python failover.py` | two servers and the router under load; one server is killed halfway |
| C.3 | `bench.py` | `python bench.py report` | `results/*.json` to `results/report.md` |

Everything speaks the OpenAI API and vLLM's metric names, so it works with the course's server (`../m13/13.3/serve.py`, SmolLM2-135M, a 4 GB GPU) and with
`vllm serve`. Standard library only, apart from what the course's server needs.

The output in the chapters was measured on an RTX 3050 6GB Laptop GPU on AC power, in the **performance** profile, with PyTorch 2.15 (CUDA 13.2 build). The GPU track (vLLM with a 7–8B model) was not run: see [issue #29](https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH/issues/29).
