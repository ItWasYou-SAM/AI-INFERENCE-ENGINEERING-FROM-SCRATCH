# Module 9 labs: KV cache engineering

| Lab | Files | Run | Needs | What it shows |
|:--|:--|:--|:--|:--|
| 9.1 | `9.1/kv_cache.py` | `python kv_cache.py` | NumPy | KV bytes per token, per user, and the capacity equation |
| 9.3 | `9.3/paged.py` | `python paged.py` | NumPy | reserving per request vs paging on a simulated workload; attention through a block table |
| 9.4 | `9.4/varlen.py` | `python varlen.py` | NumPy; PyTorch + CUDA for part 2 | cu_seqlens and packing; padded vs per-sequence vs varlen attention |
| 9.5 | `9.5/split_kv.cu` | `nvcc -O2 -arch=native split_kv.cu -o split_kv && ./split_kv` | CUDA | decode attention for MHA and GQA, one block per KV head vs split-KV |
| 9.6 | `9.6/kv_quant.py`, `kv_decode.cu` | `python kv_quant.py`; `nvcc -O2 -arch=native kv_decode.cu -o kv_decode && ./kv_decode` | PyTorch + SmolLM2; CUDA | FP8 / INT8 / INT4 / INT2 caches on a real model; decode speed with INT8 and FP8 caches on sm_86 |
| 9.7 | `9.7/sinks.py` | `python sinks.py` | PyTorch + SmolLM2 | sliding windows, attention sinks and a control, on a real model |
| 9.10 | `9.10/sparse.py` | `python sparse.py` | NumPy; PyTorch + SmolLM2 for part 2 | ring attention, checked against ordinary attention; a real model reading 4–33% of its context |

**A real model.** `smollm.py` runs [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), a small Llama
(30 layers, GQA with 9 query heads and 3 KV heads, RoPE), in about 100 lines of PyTorch, with hooks that the 9.6 and 9.7 labs use to
change what the KV cache holds. It needs `safetensors`, `tokenizers` and the model (about 270 MB):

```bash
pip install safetensors tokenizers huggingface_hub
python -c "from huggingface_hub import snapshot_download as s; s('HuggingFaceTB/SmolLM2-135M-Instruct', allow_patterns=['*.json', '*.safetensors'])"
python labs/m09/smollm.py        # prints a perplexity and completes "The capital of France is"
```

Its evaluation text is the course's own prose (chapters 0–3, code and math stripped), so the labs need no dataset download. The model
runs on a CPU too, more slowly.

The CUDA labs use `common.cuh`, which includes the [Module 8](../m08/README.md) helpers.

The numbers in the chapters were measured on an RTX 3050 6GB Laptop GPU (sm_86, 20 SMs, ~168 GB/s), on AC power in the **performance**
power profile, with CUDA 13.5, PyTorch 2.15 (CUDA 13.2 build), safetensors 0.8 and tokenizers 0.23. Yours will differ; compare the ratios.
