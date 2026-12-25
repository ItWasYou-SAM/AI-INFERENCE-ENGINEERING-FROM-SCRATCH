# Module 15 labs: distributed serving and routing

| Lab | Files | Run | Needs | What it shows |
|:--|:--|:--|:--|:--|
| 15.1 | `15.1/disagg.py` | `python disagg.py` | Python (4 minutes) | goodput of 4 GPUs shared or split between prefill and decode, against tuned chunking |
| 15.1 | `15.1/mixed_step.py` | `python mixed_step.py` | PyTorch + SmolLM2, GPU recommended | what a prefill chunk really adds to a decode step |
| 15.2 | `15.2/kv_transfer.py` | `python kv_transfer.py` | PyTorch + SmolLM2, GPU recommended | a request prefilled on one engine and decoded on another, with identical output |
| 15.3 | `15.3/routing.py` | `python routing.py` | Python | five routing policies on the same multi-turn traffic |
| 15.5 | `15.5/failures.py` | `python failures.py` | Python | a broken engine that attracts all traffic, and a retry storm that never ends |
| 15.6 | `15.6/autoscale.py` | `python autoscale.py` | Python (90 seconds) | scaling on GPU utilization, queue depth and requests in flight |
| 15.6 | `15.6/values.yaml`, `15.6/scaledobject.yaml` | see the chapter | a Kubernetes cluster with GPUs | the same on Kubernetes with the vLLM production stack and KEDA (not run on the course machine) |

`sim.py` is a small discrete-event simulator of a fleet of continuous-batching engines, shared with Module 16. Its cost model is first-order (an 8B model on an
H100). Compare rows of its tables with each other, and don't read them as predictions for your hardware.

SmolLM2-135M-Instruct: see [`../m09/README.md`](../m09/README.md) to download it. 15.1's `mixed_step.py` and 15.2 were measured on an RTX 3050 6GB Laptop GPU in the
**performance** power profile, with PyTorch 2.15 (CUDA 13.2 build).
