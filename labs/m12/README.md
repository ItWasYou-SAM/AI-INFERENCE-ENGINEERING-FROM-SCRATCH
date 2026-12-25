# Module 12 labs: quantization for inference

| Lab | Files | Run | Needs | What it shows |
|:--|:--|:--|:--|:--|
| 12.1 | `12.1/formats.py` | `python formats.py` | PyTorch + SmolLM2-360M (CPU is fine) | each number format's range and precision, and the SQNR of every linear weight rounded to FP16, FP8, INT8 and INT4 |
| 12.2 | `12.2/wa.py` | `python wa.py` | PyTorch + SmolLM2-360M, GPU optional | activation outlier channels; perplexity with weights, activations or both quantized |
| 12.3 | `12.3/gptq_awq.py` | `python gptq_awq.py` | PyTorch + SmolLM2-360M, GPU recommended | GPTQ and AWQ, written from scratch, against round-to-nearest at 4 and 3 bits |
| 12.4 | `12.4/bench.py` | `python bench.py` | an NVIDIA GPU + Triton | W4A16 and W8A16 Triton kernels against cuBLAS FP16, from batch 1 to 1024 |
| 12.5 | `12.5/fp8_schemes.py` | `python fp8_schemes.py` | PyTorch + SmolLM2-360M, GPU optional | the quality of each FP8 serving scheme (per tensor, per channel + per token, block-wise) and of an FP8 KV cache |
| 12.6 | `12.6/shootout.py` | `python shootout.py` | a 6 GB NVIDIA GPU + Triton, SmolLM2-1.7B | FP16 vs FP8 vs INT4 on a real engine: perplexity, decode and prefill speed (`--speed`, `--quality`) |
| 12.7 | `12.7/microscaling.py` | `python microscaling.py` | PyTorch + SmolLM2-360M (CPU is fine) | MXFP8, MXFP4 and NVFP4 block scaling |

Shared code:

- `quant.py` loads SmolLM2 as plain tensors with a hook on every linear layer, and holds the quantizers (`rtn`, `fp8`, `gptq`, `awq`,
  `act_int8`, `act_fp8`), calibration, and perplexity. Quantization is *fake*: values are rounded to the format and the math stays FP16,
  so quality can be measured on any GPU (or a CPU). The evaluation text is the course's own Module 0–3 chapters and the calibration text is
  Modules 6–8, so the two never overlap.
- `w4a16.py` holds the real kernels: Triton W4A16 (INT4, groups of 128, packed 8 per int32) and W8A16 (FP8 E4M3, dequantized with bit
  operations because sm_86 has no FP8 instructions), wrapped in `QLinear`, which drops into the Module 10 mini engine
  (`../m10/10.8/mini_engine.py`).

**Models.** SmolLM2-360M-Instruct (about 720 MB) for 12.1–12.5 and 12.7, SmolLM2-1.7B-Instruct (about 3.4 GB) for 12.6:

```bash
python -c "from huggingface_hub import snapshot_download as s; [s(f'HuggingFaceTB/SmolLM2-{n}-Instruct', allow_patterns=['*.json', '*.safetensors']) for n in ('360M', '1.7B')]"
```

**Measurement conditions.** The numbers in the chapters were measured on an RTX 3050 6GB Laptop GPU (sm_86, 20 SMs, ~168 GB/s) on AC
power in the **performance** profile, with driver 620.73, PyTorch 2.15 (CUDA 13.2 build), Triton 3.9, safetensors 0.8 and tokenizers
0.23. The GPU labs wait for the GPU to cool below 60 °C before each measurement and stop above 80 °C (`quant.cool_down`).

**Not measured here** (this GPU has no FP8 tensor cores and can't hold an 8B model in FP16):

- FP8 W8A8 serving throughput, TTFT/TPOT and the FP8 KV cache on an Ada or Hopper GPU: [issue #18](https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH/issues/18)
- an 8B model in vLLM with BF16, FP8, and AWQ/GPTQ INT4 on Marlin kernels: [issue #19](https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH/issues/19)
