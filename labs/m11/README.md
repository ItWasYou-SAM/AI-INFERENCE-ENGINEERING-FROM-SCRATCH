# Module 11 labs: decoding and sampling

| Lab | Files | Run | Needs | What it shows |
|:--|:--|:--|:--|:--|
| 11.1 | `11.1/sampling.py` | `python sampling.py` | PyTorch + SmolLM2-360M | what greedy, temperature, top-k, top-p and min-p keep, and what they do to diversity, repetition and perplexity |
| 11.2 | `11.2/beam.py` | `python beam.py` | PyTorch + SmolLM2-360M | greedy vs beam search: likelihood, length and cost |
| 11.3 | `11.3/speculative.py` | `python speculative.py` | PyTorch + SmolLM2-135M and -360M | speculative decoding: lossless output, rejection sampling's distribution, speed with a draft model and with prompt lookup |
| 11.5 | `11.5/crossover.py` | `python crossover.py` | PyTorch + SmolLM2-135M and -360M, a GPU | speculation's speedup as the batch grows |
| 11.6 | `11.6/grammar_mask.py` | `python grammar_mask.py` | Python only | token masks from a grammar |
| 11.7 | `11.7/topp.py` | `python topp.py` | an NVIDIA GPU + Triton | top-p sampling without a sort: speed, number of draws and a statistical test |

`spec.py` holds the speculative decoder the 11.3 and 11.5 labs share. It runs on the Module 10 mini engine's model runner
(`../m10/10.8/mini_engine.py`): verifying draft tokens is one forward pass over a short chunk, and rolling back rejected drafts is lowering
`num_computed`.

**Models.** SmolLM2-135M-Instruct and SmolLM2-360M-Instruct share a tokenizer, so the smaller one can draft for the larger. Download both
(about 270 MB and 720 MB):

```bash
python -c "from huggingface_hub import snapshot_download as s; [s(f'HuggingFaceTB/SmolLM2-{n}-Instruct', allow_patterns=['*.json', '*.safetensors']) for n in ('135M', '360M')]"
```

The numbers in the chapters were measured on an RTX 3050 6GB Laptop GPU (sm_86, 20 SMs, ~168 GB/s), in the
**performance** power profile, with CUDA 13.5, PyTorch 2.15 (CUDA 13.2 build), safetensors 0.8 and tokenizers 0.23. On this GPU a decode
step of these small models is dominated by kernel launches, which shapes every speculative-decoding result; the chapters say where.
The 11.3 timings and the 11.5 table were taken on battery power (memory clock lowered), so absolute times are pessimistic; the speedups
compare runs under the same conditions.
