/**
 * Further reading, chapter by chapter.
 *
 * The spine sources in sources.ts shape what each module teaches. This list is different: it points at the best
 * outside material for each chapter, curated from the AER Labs collection (source AIR) and Wafer's list (source WAFER), and checked by hand.
 *
 * Rules for adding an entry:
 *   - Primary source over summary (the project's own blog over a recap of it).
 *   - No X, LinkedIn, URL shorteners or file-sharing links unless nothing else exists.
 *   - `vendor: true` when a company writes about its own product: its numbers are claims, not measurements.
 *   - `why` is ours: one sentence on what the reader gets from it for this chapter.
 *
 * Run `npm run check-links` after editing.
 */
import { allChapters } from './roadmap.ts';

export type ReadingKind = 'blog' | 'paper' | 'docs' | 'repo' | 'video' | 'book' | 'course';

/** 1 = start here · 2 = deeper · 3 = frontier / specialist */
export type Tier = 1 | 2 | 3;

export interface Reading {
  title: string;
  author: string;
  url: string;
  kind: ReadingKind;
  tier: Tier;
  /** Chapter ids, e.g. ["9.3", "10.8"]. The first is the main home. */
  chapters: string[];
  why: string;
  vendor?: boolean;
}

/** Last date every URL below was checked with `npm run check-links`. */
export const READING_CHECKED = '2026-12-26';

export const tierMeta: Record<Tier, { label: string; hint: string }> = {
  1: { label: 'Start here', hint: 'Readable right after the chapter' },
  2: { label: 'Deeper', hint: 'Assumes the chapter; goes further' },
  3: { label: 'Frontier', hint: 'Specialist or research-level' },
};

export const kindGlyph: Record<ReadingKind, string> = {
  blog: '✎',
  paper: '§',
  docs: '¶',
  repo: '⌥',
  video: '▶',
  book: '❡',
  course: '❖',
};

const r = (
  chapters: string[],
  tier: Tier,
  kind: ReadingKind,
  title: string,
  author: string,
  url: string,
  why: string,
  extra: Partial<Reading> = {},
): Reading => ({ chapters, tier, kind, title, author, url, why, ...extra });

export const reading: Reading[] = [
  // ── M0–M1 · Orientation and the forward pass ───────────────────────────────
  r(['0.1', '3.2', '3.4'], 1, 'blog', 'Transformer Inference Arithmetic', 'kipply', 'https://kipp.ly/p/transformer-inference-arithmetic',
    'The classic back-of-the-envelope piece: count FLOPs and bytes for one forward pass and watch memory bandwidth decide decode speed. Read it now, then again after Module 3.'),
  r(['0.2'], 1, 'blog', 'How LLM Inference Works', 'Arpit Bhayani', 'https://arpitbhayani.me/blogs/how-llm-inference-works',
    'A prose walk from prompt to response (tokenize, embed, generate) that pairs well with the request animation.'),
  r(['1.3'], 1, 'blog', 'The Q, K, V Matrices', 'Arpit Bhayani', 'https://arpitbhayani.me/blogs/qkv-matrices',
    'Builds Q, K and V from scratch, with the shapes spelled out at every step.'),

  // ── M2–M3 · Hardware and the performance model ─────────────────────────────
  r(['2.1'], 1, 'blog', 'Intro to GPUs for the Researcher', 'Shane Caldwell', 'https://hackbot.dad/writing/intro-to-gpus/',
    'A practical tour of the GPU aimed at people who care about MFU. A good bridge from "why GPUs" to "why my GPU is idle".'),
  r(['2.3', '14.6'], 2, 'book', 'How to Think About GPUs (Scaling Book, GPU chapter)', 'JAX team, Google DeepMind', 'https://jax-ml.github.io/scaling-book/gpus/',
    'SMs, the memory hierarchy and the network, with real H100/B200 numbers. Dense, but the best single chapter on what a modern GPU is.'),
  r(['2.6', '16.7'], 2, 'blog', 'A Close Look at SRAM for Inference in the Age of HBM Supremacy', "Vik's Newsletter", 'https://www.viksnewsletter.com/p/a-close-look-at-sram-for-inference',
    'Why SRAM-heavy chips are fast at decode, and why HBM still wins on capacity. The memory wall seen from the chip designer\'s side.'),
  r(['2.7'], 1, 'blog', 'Domain-Specific Architectures', 'Fleetwood', 'https://fleetwood.dev/posts/domain-specific-architectures',
    'What you give up and what you gain when you design hardware for one workload. Read before trying the thought experiment.'),
  r(['2.7'], 2, 'course', 'TinyTPU', 'TinyTPU project', 'https://www.tinytpu.com/',
    'A group of beginners build a systolic-array TPU from scratch. The thought experiment, done for real.'),
  r(['3.1', '3.2'], 2, 'blog', 'How Fast Can We Perform a Forward Pass?', 'Jacob Steinhardt (Bounded Regret)', 'https://bounded-regret.ghost.io/how-fast-can-we-perform-a-forward-pass/',
    'Pushes the roofline argument to its limits: the fastest a forward pass could possibly be, and what stops us getting there.'),

  // ── M4–M5 · CUDA and parallel patterns ─────────────────────────────────────
  r(['4.1', '4.4'], 1, 'docs', 'CUDA C++ Programming Guide', 'NVIDIA', 'https://docs.nvidia.com/cuda/cuda-programming-guide/',
    'The reference. Not for reading cover to cover; use it to look up exactly what a qualifier or API guarantees.'),
  r(['4.2'], 1, 'blog', 'Blocks, Threads, and Kernels: A Deeper Dive', 'Vansh Nawander', 'https://vanshnawander.github.io/vansh/posts/blocks-threads-kernels.html',
    'A second explanation of the thread hierarchy, useful if the indexing still feels slippery.'),
  r(['4.6', '7.3'], 1, 'blog', 'CPU-GPU Synchronization', 'Tomas Ruiz', 'https://tomasruizt.github.io/posts/08_cpu_gpu_synchronization/',
    'When the CPU waits for the GPU, why that hurts, and how to avoid it. The async model from 4.6, applied.'),
  r(['5.1'], 1, 'blog', 'Reduction (Sum) Series, Part 1: Introduction', 'kathsucurry', 'https://kathsucurry.github.io/cuda/2025/10/14/reduction_sum_part1.html',
    'A gentle second explanation of parallel reduction, before any optimization.'),
  r(['5.1', '5.2'], 2, 'blog', 'Reduction (Sum) Series, Part 2: Implementation', 'kathsucurry', 'https://kathsucurry.github.io/cuda/2025/10/27/reduction_sum_part2.html',
    "Works through Mark Harris's reduction optimizations one by one. Compare the numbers with your own from the lab."),

  // ── M6 · GEMM ──────────────────────────────────────────────────────────────
  r(['6.1', '6.2', '6.6'], 1, 'blog', 'How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance', 'Simon Boehm', 'https://siboehm.com/articles/22/CUDA-MMM',
    'The canonical worklog: ten kernels from naive to about 94% of cuBLAS. Our 6.1–6.6 path follows the same arc on a smaller GPU.'),
  r(['6.2', '6.7', '6.9'], 2, 'blog', 'Inside NVIDIA GPUs: Anatomy of High-Performance Matmul Kernels', 'Aleksa Gordić', 'https://www.aleksagordic.com/blog/matmul',
    'Continues where Boehm stops: PTX/SASS, warp tiling, then the asynchronous tensor-core pipelines of Hopper.'),
  r(['6.4', '8.5'], 2, 'blog', 'Flash Attention from Scratch, Part 4: Bank Conflicts & Swizzling', 'Sonny (lubits.ch)', 'https://lubits.ch/flash/Part-4',
    'Swizzling explained on a real attention kernel. The fix that comes after you have found a bank conflict.'),
  r(['6.8'], 2, 'docs', 'Parallel Thread Execution (PTX) ISA', 'NVIDIA', 'https://docs.nvidia.com/cuda/parallel-thread-execution/',
    'The reference for every PTX instruction you will meet while reading compiler output.'),
  r(['6.9', '6.2'], 3, 'repo', 'fast.cu: Fastest Kernels Written from Scratch', 'Pranjal Shankhdhar', 'https://github.com/pranjalssh/fast.cu',
    'Small, readable kernels that reach state-of-the-art speed on Hopper. Good code to read once the concepts are clear.'),
  r(['6.9'], 3, 'blog', 'Outperforming cuBLAS on H100: a Worklog', 'CUDA for Fun', 'https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog',
    'The Boehm worklog redone for Hopper: TMA, WGMMA, clusters and warp specialization, one step at a time.'),
  r(['6.9'], 3, 'blog', 'CUTLASS Tutorial: Fast Matrix-Multiplication with WGMMA on Hopper', 'Colfax Research', 'https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/',
    'WGMMA from the CUTLASS side: how the asynchronous warpgroup MMA is issued, fenced and waited on.'),
  r(['6.9'], 3, 'blog', 'Unweaving Warp Specialization', 'Rohan Yadav', 'https://rohany.github.io/blog/warp-specialization/',
    'Why producer and consumer warps beat "every warp does everything" once loads are asynchronous.'),
  r(['6.9'], 3, 'blog', 'Blackwell Pipelining with CuTeDSL', 'Simon Veitner', 'https://veitner.bearblog.dev/blackwell-pipelining-with-cutedsl/',
    'The same overlap ideas on Blackwell, written in CuTe DSL.'),

  // ── M7 · Profiling ─────────────────────────────────────────────────────────
  r(['7.1', '8.7', '16.5'], 2, 'blog', 'Host Overhead is Killing Your Inference Efficiency', 'Modal', 'https://modal.com/blog/host-overhead-inference-efficiency',
    'Gaps in the timeline where the CPU is the bottleneck: what they look like and how to close them. Level 1 of the top-down method.'),
  r(['7.2'], 2, 'blog', 'Tracing Hanging and Complicated GPU Kernels Down to the Source Code', 'vLLM team', 'https://vllm.ai/blog/2025-12-03-improved-cuda-debugging',
    'For when the kernel never finishes: CUDA core dumps and how vLLM maps a hang back to a line of source.'),
  r(['7.1'], 3, 'blog', 'The GPU Observability Gap: Why We Need eBPF on GPU Devices', 'Eunomia', 'https://eunomia.dev/blog/2025/10/14/the-gpu-observability-gap-why-we-need-ebpf-on-gpu-devices/',
    'What today\'s profilers cannot see in production, and a proposal for always-on GPU tracing.'),

  // ── M8 · Transformer kernels and compilers ─────────────────────────────────
  r(['8.2'], 1, 'blog', 'Rotary Embeddings: A Relative Revolution', 'EleutherAI', 'https://blog.eleuther.ai/rotary-embeddings/',
    'The derivation of RoPE most people learn from: why rotating pairs of dimensions gives relative positions.'),
  r(['8.2'], 3, 'blog', 'DroPE: Extending Context by Dropping Positional Embeddings', 'Sakana AI', 'https://pub.sakana.ai/DroPE/',
    'A provocation for after the chapter: what happens to a pretrained model if you take RoPE away.'),
  r(['8.5', '8.6'], 2, 'blog', 'Triton Flash Attention Kernel Walkthrough', 'Nathan Chen', 'https://nathanchen.me/public/Triton-Flash-Attention-Kernel-Walkthrough.html',
    'A Triton FlashAttention kernel read line by line, from the API down to what the GPU does. Pair it with our 8.5 and 8.6 labs.'),
  r(['8.6', '8.9'], 2, 'repo', 'Helion: a Python-embedded DSL for ML kernels', 'PyTorch', 'https://github.com/pytorch/helion',
    'One level above Triton: write PyTorch-like tile code, and an autotuner picks the Triton configuration.'),
  r(['8.7'], 2, 'blog', 'Learn by Doing: TorchInductor Reduction Kernels', 'Karthick Panner', 'https://karthick.ai/blog/2025/Learn-By-Doing-Torchinductor-Reduction/',
    'Follows one reduction through Inductor to the Triton it generates. Read it with TORCH_LOGS=output_code open.'),
  r(['8.7'], 2, 'docs', 'AOTInductor: Ahead-of-Time Compilation for PyTorch', 'PyTorch', 'https://docs.pytorch.org/docs/stable/torch.compiler_aot_inductor.html',
    'How to keep the torch.compile speedup without the compile step or Python at serving time.'),
  r(['8.9'], 2, 'repo', 'Helion flex-attention example', 'PyTorch', 'https://github.com/pytorch/helion/blob/main/examples/flex_attention.py',
    'A full attention variant in a few dozen lines of Helion. Compare its length with the 8.5 Triton kernel.'),
  r(['8.9'], 2, 'blog', 'Focus on Your Algorithm: NVIDIA CUDA Tile Handles the Hardware', 'NVIDIA', 'https://developer.nvidia.com/blog/focus-on-your-algorithm-nvidia-cuda-tile-handles-the-hardware',
    'The announcement of CUDA Tile and cuTile Python: NVIDIA\'s own tile-level programming model.', { vendor: true }),
  r(['8.9'], 3, 'repo', 'CUDA Tile IR', 'NVIDIA', 'https://github.com/NVIDIA/cuda-tile',
    'The MLIR dialect underneath cuTile, for the curious.'),
  r(['8.9', '9.7'], 3, 'blog', "A User's Guide to FlexAttention in FlashAttention CuTe DSL", 'Reuben Stern, Colfax Research', 'https://research.colfax-intl.com/a-users-guide-to-flexattention-in-flash-attention-cute-dsl/',
    'Causal, sliding-window and other masks as score and mask modifiers in FlashAttention\'s CuTe DSL implementation.'),
  r(['8.9'], 3, 'blog', 'Categorical Foundations for CuTe Layouts', 'Colfax Research', 'https://research.colfax-intl.com/categorical-foundations-for-cute-layouts/',
    'The math behind CuTe\'s layout algebra. Only if you plan to write CuTe for real.'),

  // ── M9 · KV cache ──────────────────────────────────────────────────────────
  r(['9.2'], 1, 'video', 'How Attention Got So Efficient: GQA, MLA, DSA', 'Jia-Bin Huang', 'https://www.youtube.com/watch?v=Y-o545eYjXM',
    'A visual history of shrinking the KV cache, from grouped heads to latent attention to DeepSeek\'s sparse attention.'),
  r(['9.2', '9.3'], 1, 'video', 'LLM Optimization Lecture 4: Grouped Query Attention, Paged Attention', 'Faradawn Yang', 'https://www.youtube.com/watch?v=Myhz-whrq5Q',
    'A lecture covering 9.2 and 9.3 together. Use it to review both.'),
  r(['9.2'], 3, 'paper', 'DeepSeek-V3.2 Technical Report', 'DeepSeek AI', 'https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf',
    'DeepSeek Sparse Attention: MLA plus a lightweight indexer that picks which past tokens to attend to.'),
  r(['9.3'], 1, 'blog', 'Paged Attention from First Principles: A View Inside vLLM', 'Hamza El Shafie', 'https://hamzaelshafie.bearblog.dev/paged-attention-from-first-principles-a-view-inside-vllm/',
    'Derives block tables from the fragmentation problem, the same route this chapter takes, with a look inside vLLM.'),
  r(['9.6', '12.7'], 2, 'blog', 'Optimizing Inference for Long Context and Large Batch Sizes with NVFP4 KV Cache', 'NVIDIA', 'https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/',
    'Four-bit KV cache on Blackwell: the capacity gain, and the accuracy it costs.', { vendor: true }),
  r(['9.6'], 3, 'blog', 'PQCache: Product Quantization for KV Cache Compression', 'UC Berkeley Sky Lab', 'https://sky-light.eecs.berkeley.edu/#/blog/pqcache',
    'KV compression borrowed from vector search: product-quantize keys and retrieve only the relevant ones.'),
  r(['9.7'], 2, 'blog', 'Long Context Attention', 'nrehiew', 'https://nrehiew.github.io/blog/long_context/',
    'A survey of what breaks as context grows, and the main families of fixes.'),
  r(['9.8'], 2, 'blog', 'vLLM KV Offloading Connector', 'vLLM team', 'https://vllm.ai/blog/2026-01-08-kv-offloading-connector',
    'Offloading KV blocks to CPU DRAM in vLLM, and the host-to-device copy engineering that makes it pay off.'),
  r(['9.8', '15.2'], 2, 'paper', 'LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference', 'LMCache team', 'https://arxiv.org/abs/2510.09665',
    'KV caches as a shared storage tier outside the GPU, reused across requests and across engines.'),
  r(['9.8'], 2, 'blog', 'How to Reduce KV Cache Bottlenecks with NVIDIA Dynamo', 'NVIDIA', 'https://developer.nvidia.com/blog/how-to-reduce-kv-cache-bottlenecks-with-nvidia-dynamo/',
    'Tiered KV storage (GPU, CPU, SSD, network) and KV-aware routing in Dynamo.', { vendor: true }),
  r(['9.8'], 3, 'blog', 'PrisKV: A Colocated Tiered KVCache Store for LLM Serving', 'AIBrix', 'https://aibrix.github.io/posts/2025-11-26-priskv-intro/',
    'A second design for tiered KV storage. Compare its trade-offs with LMCache\'s.'),
  r(['9.8'], 3, 'repo', 'kvcached: Virtualized Elastic KV Cache', 'OVG Project', 'https://github.com/ovg-project/kvcached',
    'KV memory that can grow and shrink, so several models can share one GPU.'),
  r(['9.9'], 2, 'repo', 'Flash Linear Attention', 'FLA Org', 'https://github.com/fla-org/flash-linear-attention',
    'Triton kernels for most linear-attention and state-space layers in use today. Read one kernel next to 8.5.'),
  r(['9.9'], 3, 'blog', 'DeltaNet Explained (Part II)', 'Songlin Yang', 'https://sustcsonglin.github.io/blog/2024/deltanet-2/',
    'How a recurrent layer is parallelized across the sequence for prefill. This is the hard part of serving these models.'),
  r(['9.9'], 3, 'blog', 'Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search', 'MIT HAN Lab', 'https://hanlab.mit.edu/projects/jet-nemotron',
    'A hybrid of full and linear attention, with large throughput gains at 64K context.'),
  r(['9.9', '10.5'], 3, 'blog', 'One Token to Corrupt Them All: A vLLM Debugging Tale', 'AI21', 'https://www.ai21.com/blog/vllm-debugging-mamba-bug/',
    'A real bug from serving Mamba-style state in vLLM. It shows why recurrent state breaks assumptions built for a paged KV cache.'),

  // ── M10 · Serving engine internals ─────────────────────────────────────────
  r(['10.1', '10.5', '10.8'], 1, 'blog', 'Understanding LLM Inference Engines: Inside Nano-vLLM (Part 1)', 'Neutree', 'https://neutree.ai/blog/nano-vllm-part-1',
    'The engine loop of a minimal vLLM clone: scheduler, block manager and model runner, small enough to keep in your head.'),
  r(['10.6', '10.8'], 2, 'repo', 'mini-sglang', 'SGLang project', 'https://github.com/sgl-project/mini-sglang',
    'SGLang\'s official teaching reimplementation. Read it next to nano-vLLM to see where the two designs differ.'),
  r(['10.8'], 2, 'blog', 'vLLM-Style Fast Inference Engine: Building from Scratch on CPU', 'Al Amin Ibrahim', 'https://medium.com/@alaminibrahim433/vllm-style-fast-inference-engine-building-from-scratch-on-cpu-1f2a1f31f02a',
    'Another CPU-only build of paged KV plus continuous batching. Compare its choices with yours after the lab.'),
  r(['10.4'], 1, 'blog', 'Prompt Caching', 'ngrok', 'https://ngrok.com/blog/prompt-caching/',
    'Prefix caching from the API user\'s side: what gets reused, and how to structure prompts so it does.'),
  r(['10.5'], 3, 'repo', 'GPU Model Runner V2 (vLLM PR #25266)', 'Woosuk Kwon', 'https://github.com/vllm-project/vllm/pull/25266',
    'A major rewrite of vLLM\'s model runner. Read the description for the reasons behind it; the diff is optional.'),
  r(['10.6', '10.7'], 1, 'docs', 'SGLang Cookbook', 'SGLang project', 'https://docs.sglang.io/cookbook/intro',
    'Recipes for running SGLang. The quickest way to try the other engine on the 10.7 setup.'),
  r(['10.9', '10.2'], 2, 'blog', 'vLLM: Why Requests Take Hours Under Load', 'dotieuthien', 'https://blog.dotieuthien.com/posts/vllm',
    'A production incident traced to KV block exhaustion and queue starvation. 10.9 rebuilds it in the mini engine.'),
  r(['10.7', '13.3'], 2, 'repo', 'vLLM Concurrency Demo', 'Regan Milne', 'https://github.com/Regan-Milne/vllm-concurrency-demo',
    'A single-GPU vLLM setup with Prometheus and Grafana already wired up. A ready-made base for 10.7 and 13.3.'),

  // ── M11 · Decoding ─────────────────────────────────────────────────────────
  r(['11.1'], 3, 'blog', 'Sorting-Free GPU Kernels for LLM Sampling', 'FlashInfer', 'https://flashinfer.ai/2025/03/10/sampling.html',
    'Top-k and top-p without sorting the vocabulary, using rejection sampling. A neat kernel once the math of 11.1 is clear.'),
  r(['11.4'], 2, 'repo', 'Speculators', 'vLLM project', 'https://github.com/vllm-project/speculators',
    'vLLM\'s library for building, evaluating and storing speculative-decoding draft models in one standard format.'),
  r(['11.4'], 3, 'paper', 'SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications', 'Gabriele Oliaro et al., NeurIPS 2025', 'https://suffix-decoding.github.io/',
    'Drafting with no draft model: suffix trees over past outputs. It works very well on repetitive agentic workloads.'),
  r(['11.5', '13.4'], 2, 'repo', 'Spec-Bench', 'Heming Xia et al.', 'https://github.com/hemingkx/Spec-Bench',
    'One benchmark for many speculative methods, so speedup claims can be compared fairly.'),
  r(['11.6'], 1, 'blog', 'Guided Decoding Performance on vLLM and SGLang', 'SqueezeBits', 'https://blog.squeezebits.com/guided-decoding-performance-vllm-sglang',
    'XGrammar vs LLGuidance on both engines, measured. Shows how much structured output really costs.'),
  r(['11.6'], 2, 'blog', 'Tool Calling in Inference', 'Baseten', 'https://www.baseten.co/blog/tool-calling-in-inference/',
    'Why tool-calling quality differs between providers serving the same model: parsers, templates and constrained decoding.'),
  r(['11.6', '11.3'], 3, 'docs', 'Combining Guided Decoding and Speculative Decoding (TensorRT-LLM)', 'NVIDIA', 'https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog12_Combining_Guided_Decoding_and_Speculative_Decoding.md',
    'What happens to the grammar state when draft tokens get rejected, and how TensorRT-LLM handles it.'),

  // ── M12 · Quantization ─────────────────────────────────────────────────────
  r(['12.1', '12.2'], 1, 'blog', 'A Visual Guide to Quantization', 'Maarten Grootendorst', 'https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization',
    'Every major idea in the module as a diagram, from number formats to GPTQ and GGUF. A good first pass or review.'),
  r(['12.3'], 2, 'blog', 'Post Training Quantization', 'Liyuan', 'https://liyuan24.github.io/writings/2026_01_06_post_training_quantization.html',
    'A careful written explanation of post-training quantization, good background before the GPTQ and AWQ details.'),
  r(['12.3'], 2, 'repo', 'GPTQModel', 'ModelCloud', 'https://github.com/ModelCloud/GPTQModel',
    'The quantization toolkit many published GPTQ checkpoints come from. Use it to make your own for 12.6.'),
  r(['12.4'], 2, 'blog', 'Gemlite: Custom Low-Bit Fused CUDA Kernels', 'Dropbox', 'https://dropbox.github.io/gemlite_blogpost/',
    'Low-bit GEMV kernels with bit-packing and fused dequantization. A production version of the 12.4 kernel.'),
  r(['12.5'], 2, 'repo', 'TransformerEngine', 'NVIDIA', 'https://github.com/NVIDIA/TransformerEngine',
    'NVIDIA\'s FP8/FP4 transformer library. Look at how scaling factors are tracked.'),
  r(['12.6'], 2, 'blog', 'torchao: Quantized Models and Quantization Recipes on the Hugging Face Hub', 'PyTorch', 'https://pytorch.org/blog/torchao-quantized-models-and-quantization-recipes-now-available-on-huggingface-hub/',
    'PyTorch-native quantization recipes plus prequantized checkpoints. A shortcut for the shootout lab.'),
  r(['12.2'], 3, 'repo', 'BitNet: Inference Framework for 1-bit LLMs', 'Microsoft', 'https://github.com/microsoft/BitNet',
    'The far end of the bits axis: ternary weights and the CPU kernels that exploit them.'),
  r(['12.7'], 2, 'repo', 'Survey of Quantization Formats', 'Vipul Sharma', 'https://github.com/vipulSharma18/Survey-of-Quantization-Formats',
    'MXFP8, NVFP4 and friends benchmarked with TorchAO and GemLite on an RTX 4090: consumer-GPU numbers.'),
  r(['12.7', '12.1'], 3, 'repo', 'INT vs FP: Comparing Low-Bit Integer and Floating-Point Formats', 'Mengzhao Chen', 'https://github.com/ChenMnZ/INT_vs_FP',
    'A controlled comparison of INT and FP at the same bit width, the question 12.1 leaves open.'),
  r(['12.7'], 3, 'blog', 'Future Leakage in Block-Quantized Attention', 'MatX', 'https://matx.com/research/leaky_quantization',
    'A subtle bug class: block scales computed across a causal mask leak information from future tokens.'),
  r(['12.7'], 3, 'repo', 'torchao MX kernels (PTX)', 'PyTorch', 'https://github.com/pytorch/ao/blob/18dbe875a0ce279739dda06fda656e76845acaac/torchao/csrc/cuda/mx_kernels/ptx.cuh',
    'Microscaling conversion written directly in PTX, for when you want to see the bits move.'),

  // ── M13 · Measurement ──────────────────────────────────────────────────────
  r(['13.4'], 2, 'repo', 'Tokenflood', 'twerkmeister', 'https://github.com/twerkmeister/tokenflood',
    'A load generator that shapes arbitrary prompt and output length distributions. An alternative to GuideLLM.'),
  r(['13.4', '16.6'], 2, 'docs', 'FlashInfer-Bench', 'FlashInfer', 'https://bench.flashinfer.ai/',
    'Kernel-level benchmarks on real serving workloads, alongside the serving-level ones in this module.'),
  r(['13.5', '16.1'], 1, 'docs', 'AI Hardware Benchmarking', 'Artificial Analysis', 'https://artificialanalysis.ai/hardware-inference-stack/',
    'Public, methodical serving benchmarks across chips and engines. Check your own numbers against them.'),
  r(['13.6'], 1, 'blog', 'Defeating Nondeterminism in LLM Inference', 'Horace He, Thinking Machines Lab', 'https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/',
    'The source for 13.6: nondeterminism comes from batch size changing the reduction order, not from atomics.'),
  r(['13.6'], 2, 'blog', 'Enabling Deterministic Inference for SGLang', 'LMSYS', 'https://lmsys.org/blog/2025-09-22-sglang-deterministic/',
    'Batch-invariant kernels integrated into a real engine, and what they cost in throughput.'),
  r(['13.6'], 2, 'blog', 'No More Train-Inference Mismatch: Bitwise Consistent On-Policy RL', 'vLLM team', 'https://vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference',
    'Why RL needs the trainer and the inference engine to agree bit for bit, and how vLLM and TorchTitan achieve it.'),
  r(['13.6'], 3, 'blog', 'When Speed Kills Stability: RL Collapse from the Training-Inference Mismatch', 'Yingru Li et al.', 'https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15edda',
    'What goes wrong when the mismatch is left in. The motivation for the bitwise work.'),

  // ── M14 · Multi-GPU ────────────────────────────────────────────────────────
  r(['14.2', '14.3'], 2, 'blog', 'Visualizing Parallelism in Transformer', 'Ailing Zhang', 'https://ailzhang.github.io/posts/distributed-compute-in-transformer/',
    'Tensor, pipeline and data parallelism drawn on a single transformer diagram. Clear pictures of where each collective happens.'),
  r(['14.2', '14.3', '14.4'], 2, 'book', 'The Ultra-Scale Playbook', 'Hugging Face (Nanotron)', 'https://huggingface.co/spaces/nanotron/ultrascale-playbook',
    'Interactive and thorough. Written for training, but its TP and PP sections carry straight over to inference.'),
  r(['14.2'], 2, 'blog', 'Tensor Parallel in NanoVLLM', 'Liyuan', 'https://liyuan24.github.io/writings/2025_12_18_nanovllm_tensor_parallel_kernel_fusion.html',
    'Tensor parallelism added to a tiny engine, including how the KV cache gets split.'),
  r(['14.2', '14.4'], 3, 'book', 'How To Scale Your Model', 'JAX team, Google DeepMind', 'https://jax-ml.github.io/scaling-book/',
    'The whole scaling book: sharding, collectives and their roofline-style cost models.'),
  r(['14.4'], 3, 'paper', 'Shift Parallelism: Low-Latency, High-Throughput LLM Inference', 'Snowflake AI Research', 'https://arxiv.org/abs/2509.16495',
    'Switching between TP (low latency) and DP-style sequence parallelism (high throughput) as load changes.'),
  r(['14.5'], 1, 'blog', 'How Do MoE Models Compare to Dense Models in Inference?', 'Epoch AI', 'https://epoch.ai/gradient-updates/moe-vs-dense-models-inference',
    'The cost model for MoE decode: why sparse is cheap per token, and when it stops being cheap.'),
  r(['14.5', '14.7'], 2, 'blog', 'The vLLM MoE Playbook: TP, DP, PP and Expert Parallelism', 'AMD ROCm', 'https://rocm.blogs.amd.com/software-tools-optimization/vllm-moe-guide/README.html',
    'How to combine the parallelism flags for a real MoE deployment, with the reasoning behind each choice.'),
  r(['14.7'], 2, 'blog', 'vLLM Large Scale Serving: DeepSeek at 2.2k tok/s/H200 with Wide-EP', 'vLLM team', 'https://vllm.ai/blog/2025-12-17-large-scale-serving',
    'Wide expert parallelism at rack scale: DeepEP all-to-all, dual-batch overlap and expert load balancing.'),
  r(['14.7'], 3, 'repo', 'LPLB: MoE Load Balancer Based on Linear Programming', 'DeepSeek AI', 'https://github.com/deepseek-ai/LPLB',
    'Expert placement solved as a linear program. Early-stage research code.'),
  r(['14.7', '14.1'], 3, 'video', 'Low Latency Communication Kernels with NVSHMEM', 'GPU MODE', 'https://www.youtube.com/watch?v=rZBF2PuycLQ',
    'GPU-initiated communication, the primitive behind fast all-to-all for MoE.'),
  r(['14.6', '15.2'], 3, 'repo', 'UCCL: Efficient Communication Library for GPUs', 'UCCL project', 'https://github.com/uccl-project/uccl',
    'An alternative to NCCL covering collectives, point-to-point KV transfer and expert-parallel traffic.'),

  // ── M15 · Distributed serving ──────────────────────────────────────────────
  r(['15.1'], 1, 'blog', 'Disaggregated Inference: 18 Months Later', 'Hao AI Lab (UCSD)', 'https://haoailab.com/blogs/distserve-retro/',
    'The DistServe authors look back: how splitting prefill and decode went from paper to default in Dynamo, llm-d, SGLang and vLLM.'),
  r(['15.1', '15.2'], 2, 'blog', 'Disaggregated Inference at Scale with PyTorch and vLLM', 'PyTorch', 'https://pytorch.org/blog/disaggregated-inference-at-scale-with-pytorch-vllm/',
    'A production P/D deployment, with the KV-transfer details.'),
  r(['15.1'], 3, 'docs', 'Disaggregated Serving in TensorRT-LLM', 'NVIDIA', 'https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog05_Disaggregated_Serving_in_TensorRT-LLM.md',
    'The same design in a different engine. The differences show which parts are essential.'),
  r(['15.3', '10.4'], 2, 'blog', 'KV-Cache Wins You Can See: From Prefix Caching in vLLM to Distributed Caching in llm-d', 'llm-d', 'https://llm-d.ai/blog/kvcache-wins-you-can-see',
    'Prefix-aware routing measured: hit rates and TTFT, with and without KV affinity.'),
  r(['15.3'], 2, 'blog', 'Ray Serve: Reduce LLM Inference Latency by 60% with Custom Request Routing', 'Anyscale', 'https://www.anyscale.com/blog/ray-serve-faster-first-token-custom-routing',
    'Cache-aware routing for multi-turn chat in Ray Serve.', { vendor: true }),
  r(['15.4'], 2, 'repo', 'vLLM Router', 'vLLM project', 'https://github.com/vllm-project/router',
    'The source code for the router in 15.4.'),
  r(['15.6'], 2, 'blog', 'vLLM Production Stack: LLM Inference for Enterprises (Part 1)', 'Cloudthrill', 'https://cloudthrill.ca/vllm-production-stack-llm-inference-for-enterprises-p1',
    'A walkthrough of the community Helm stack: router, LMCache, autoscaling hooks and dashboards.'),
  r(['16.4', '15.6'], 2, 'docs', 'llm-d Architecture', 'llm-d', 'https://llm-d.ai/docs/architecture',
    'The control-plane components 16.4 discusses, described by the project.'),

  // ── M16 · Economics and the frontier ───────────────────────────────────────
  r(['16.1'], 2, 'blog', 'The Next 1000x Cost Saving of LLM', 'Ralph Mao', 'https://ralphmao.github.io/token-cost/',
    'Where the ~1000x drop in cost per token came from, layer by layer, and where the next drop might come from.'),
  r(['16.3'], 1, 'blog', 'LLM Routing', 'Xunzhuo Liu', 'https://www.liuxunzhuo.com/llm-routing',
    'Routing between models (not replicas): send each request to the cheapest model that can handle it.'),
  r(['16.3'], 2, 'blog', 'vLLM Semantic Router: Improving Efficiency in AI Reasoning', 'Red Hat', 'https://developers.redhat.com/articles/2025/09/11/vllm-semantic-router-improving-efficiency-ai-reasoning',
    'Cost-aware model selection, including when to turn reasoning on, as a vLLM project.'),
  r(['16.5'], 2, 'blog', 'GPU (In)efficiency in AI Workloads', 'Anyscale', 'https://www.anyscale.com/blog/gpu-in-efficiency-in-ai-workloads',
    'Where production GPU time actually goes. A fleet-level view of bottleneck migration.', { vendor: true }),
  r(['16.6'], 3, 'paper', 'FlashInfer-Bench: Building the Virtuous Cycle for AI-driven LLM Systems', 'FlashInfer team', 'https://arxiv.org/abs/2601.00227',
    'A closed loop in which AI-generated kernels are benchmarked and deployed into real engines. A sign of where kernel work is heading.'),
  r(['16.6'], 3, 'repo', 'AgentKernelArena', 'AMD', 'https://github.com/AMD-AGI/AgentKernelArena',
    'Coding agents evaluated on writing GPU kernels: how far automated kernel engineering has come.'),
  r(['16.7'], 2, 'blog', 'The Chip Made for the AI Inference Era: The Google TPU', 'UncoverAlpha', 'https://www.uncoveralpha.com/p/the-chip-made-for-the-ai-inference',
    'The TPU\'s design and economics, as the main non-NVIDIA reference point.'),
  r(['16.7'], 2, 'blog', 'Maia 200: The AI Accelerator Built for Inference', 'Microsoft', 'https://blogs.microsoft.com/blog/2026/01/26/maia-200-the-ai-accelerator-built-for-inference/',
    'A hyperscaler chip designed for decode: FP4/FP8 tensor cores, 216 GB HBM3e and a large SRAM.', { vendor: true }),
  r(['16.7'], 2, 'blog', 'Inside the NVIDIA Rubin Platform: Six New Chips, One AI Supercomputer', 'NVIDIA', 'https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/',
    'NVIDIA\'s next rack-scale platform, chip by chip. Read it for where vendors think the bottlenecks are moving.', { vendor: true }),
  r(['16.7'], 3, 'blog', 'Autocomp: Attention on AWS Trainium', 'Charles Hong', 'https://charleshong3.github.io/blog/autocomp_trainium_attention.html',
    'An attention kernel on Trainium: what changes once there is no CUDA.'),
  r(['16.7'], 3, 'docs', 'DeepSeek R1 671B on AMD MI300X: Maximum Throughput', 'Moreh', 'https://docs.moreh.io/benchmarking/deepseek_r1_671b_on_amd_mi300x_gpus_maximum_throughput/',
    'A large MoE served at scale on AMD hardware, with the configuration published.', { vendor: true }),

  // ── From Wafer's AI Performance Engineering list ───────────────────────────
  r(['2.8', '16.7'], 2, 'paper', 'Dissecting the NVIDIA Hopper Architecture through Microbenchmarking', 'Luo et al.', 'https://arxiv.org/abs/2501.12084',
    'Measured latency and bandwidth for every level of an H100, to set against the data sheet numbers in 2.8.'),
  r(['2.8'], 2, 'docs', 'TPU7x (Ironwood)', 'Google Cloud', 'https://docs.cloud.google.com/tpu/docs/tpu7x',
    'The official numbers for one chip and for a whole pod.'),
  r(['2.8'], 2, 'docs', 'Trainium2 Architecture', 'AWS', 'https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html',
    'A chip without caches or threads, explained for kernel authors. A good contrast to everything in this module.'),
  r(['7.6'], 1, 'docs', 'Compute Sanitizer', 'NVIDIA', 'https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/',
    'The manual for the four tools in the lab, with their options and limits.'),
  r(['7.6'], 2, 'paper', 'Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles', 'arXiv 2609.22220', 'https://arxiv.org/abs/2609.22220',
    'The idea of the second lab applied to published kernel benchmarks: plant faults, and count what the tests miss.'),
  r(['7.6'], 3, 'paper', 'Bit-Accurate Modeling of GPU Matrix Multiply-Accumulate Units', 'arXiv 2511.10909', 'https://arxiv.org/abs/2511.10909',
    'Why the same matmul gives different bits on different GPUs, down to the tensor core.'),
  r(['7.6', '13.7'], 1, 'blog', 'Anatomy of a Reward Hack', 'GPU MODE', 'https://www.gpumode.com/news/reward-hacking-nvfp4',
    'A competition postmortem: the check and the timing were separate runs, and a submission behaved differently in each.'),
  r(['8.10'], 1, 'blog', 'Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B', 'Hazy Research, Stanford', 'https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles',
    'The whole forward pass in one kernel, with dependencies between tiles in place of global barriers.'),
  r(['8.10'], 2, 'docs', 'Programmatic Dependent Launch', 'NVIDIA', 'https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html',
    'The Hopper feature that lets the next kernel start before the current one ends.'),
  r(['8.10'], 3, 'paper', 'MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs', 'OSDI 2026', 'https://www.usenix.org/conference/osdi26/presentation/cheng',
    'Megakernels generated by a compiler, so that nobody has to write one by hand for every model.'),
  r(['9.10'], 1, 'paper', 'Ring Attention with Blockwise Transformers for Near-Infinite Context', 'Liu et al.', 'https://arxiv.org/abs/2310.01889',
    'The source of the first half of the chapter: exact attention over a context that no single device can hold.'),
  r(['9.10'], 2, 'paper', 'Native Sparse Attention', 'DeepSeek', 'https://arxiv.org/abs/2502.11089',
    'A model trained with sparse attention from the start, with a pattern chosen to suit the hardware.'),
  r(['9.10'], 2, 'paper', 'DeepSeek-V3.2', 'DeepSeek', 'https://arxiv.org/abs/2512.02556',
    'Top-k attention with a small learned index, in a production model.'),
  r(['9.10'], 3, 'paper', 'MInference: Accelerating Pre-filling for Long-Context LLMs', 'Microsoft', 'https://arxiv.org/abs/2407.02490',
    'Sparse patterns chosen per head for models that were never trained for them.'),
  r(['10.10'], 1, 'paper', 'Fairness in Serving Large Language Models', 'Sheng et al., OSDI 2024', 'https://arxiv.org/abs/2401.00588',
    'The virtual token counter, with its fairness bound and the reason for counting tokens.'),
  r(['11.7'], 1, 'blog', 'Sorting-Free GPU Kernels for LLM Sampling', 'FlashInfer', 'https://flashinfer.ai/2025/03/10/sampling.html',
    'The production version of the chapter\'s kernel, with two pivots and good animations.'),
  r(['11.7'], 3, 'paper', 'FlashSampling: Fast and Memory-Efficient Exact Sampling', 'arXiv 2603.15854', 'https://arxiv.org/abs/2603.15854',
    'Sampling fused into the last matmul, so that the logits are never written to memory.'),
  r(['13.7'], 2, 'paper', 'KernelBench: Can LLMs Write Efficient GPU Kernels?', 'Ouyang et al., ICML 2025', 'https://proceedings.mlr.press/v267/ouyang25a.html',
    'The benchmark that started the field. Read its evaluation section with the three cheats in mind.'),
  r(['13.7'], 2, 'repo', 'SOL-ExecBench', 'NVIDIA', 'https://github.com/nvidia/sol-execbench',
    'Kernel scores measured against a hardware speed of light: the physical floor of the lab, done thoroughly.'),
  r(['13.7'], 2, 'repo', 'KernelGuard', 'GPU MODE', 'https://github.com/gpu-mode/kernelguard',
    'Layered defences against cheating submissions: static rules, physical limits and a judge model.'),
];

// Fail the build if an entry points at a chapter that doesn't exist.
const ids = new Set(allChapters.map((c) => c.id));
for (const e of reading) {
  for (const id of e.chapters) {
    if (!ids.has(id)) throw new Error(`reading.ts: "${e.title}" points at unknown chapter ${id}`);
  }
}

/** Entries for one chapter, easiest first (stable within a tier). */
export function readingFor(chapterId: string): Reading[] {
  return reading.filter((e) => e.chapters.includes(chapterId)).sort((a, b) => a.tier - b.tier);
}
