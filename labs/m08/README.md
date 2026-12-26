# Module 8 labs: Transformer kernels and compilers 🔴

The CUDA labs build like the [Module 6](../m06/README.md) and [Module 7](../m07/README.md) ones; `common.cuh` adds FP16 buffers
and a per-call timer for kernels too short to time one at a time. The Python labs need PyTorch with CUDA (Triton ships with it),
except `8.5/flash.py`, which is NumPy and runs on any laptop.

| Lab | Files | Build / run | What it shows |
|:--|:--|:--|:--|
| 8.1 | `8.1/norms.cu` | `nvcc -O2 -arch=native norms.cu -o norms && ./norms` | RMSNorm in two passes and in registers, the fused residual add (prefill and decode), and one-pass vs two-pass LayerNorm variance |
| 8.2 | `8.2/rope.cu` | `nvcc -O2 -arch=native rope.cu -o rope && ./rope` | RoPE with `sincosf`, `__sincosf` and a table: speed, and accuracy up to position 128K; ALiBi from a tensor vs computed inline |
| 8.3 | `8.3/swiglu.cu` | `nvcc -O2 -arch=native -DUSE_CUBLAS swiglu.cu -o swiglu -lcublas && ./swiglu` | the SwiGLU MLP three ways, from 1 to 2048 tokens: how much fusion and the merged gate/up GEMM save |
| 8.4 | `8.4/attention.cu` | `nvcc -O2 -arch=native -DUSE_CUBLAS attention.cu -o attention -lcublas && ./attention` | standard causal attention (two batched GEMMs and a softmax) up to 16K tokens, and a decode-attention kernel against the bandwidth |
| 8.5 | `8.5/flash.py`, `flash_bench.py` | `python flash.py` (CPU); `python flash_bench.py` (GPU) | FlashAttention in NumPy with a trace of the online softmax and a traffic count; PyTorch's math, efficient and flash backends up to 32K tokens |
| 8.6 | `8.6/triton_kernels.py` | `python triton_kernels.py` | softmax, fused add + RMSNorm, an autotuned matmul and causal FlashAttention in Triton, against PyTorch and cuBLAS |
| 8.7 | `8.7/compile_graphs.py` | `python compile_graphs.py` | the 7.4 model under eager, `torch.compile`, `mode="reduce-overhead"` and a hand-captured CUDA Graph, at two model sizes |
| 8.8 | `8.8/fused_qkv.cu` | `nvcc -O2 -arch=native -DUSE_CUBLAS fused_qkv.cu -o fused_qkv -lcublas && ./fused_qkv` | the decode epilogue after the QKV GEMM (RoPE on q and k, k and v into the KV cache) as four kernels and as one |
| 8.10 | `8.10/boundaries.cu` | `nvcc -O3 -o boundaries boundaries.cu && ./boundaries` | the cost of a kernel boundary: synchronous, queued, CUDA graph, and a megakernel with its own barrier |

**PyTorch** for 8.5–8.7: see the [Module 7 README](../m07/README.md). 8.7 imports the model from `labs/m07/7.4/profile_block.py`.

The numbers in the chapters were measured on an RTX 3050 6GB Laptop GPU (sm_86, 20 SMs, ~168 GB/s), on AC power with the laptop in its
**performance** power profile, with CUDA 13.5, cuBLAS 13.10, PyTorch 2.15 (CUDA 13.2 build) and Triton 3.9. The power profile matters
most for the decode-sized measurements (8.1's decode rows, 8.7): they depend on how fast the CPU launches kernels. Yours will differ;
compare the ratios, and record your clocks and power profile with your numbers.
