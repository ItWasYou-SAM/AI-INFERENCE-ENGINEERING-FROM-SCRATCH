<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="Inference Engineering, from Scratch: an open field guide, beginner to expert. How LLMs are served, from GPU memory to KV caches, batching and routing. 4 levels, 18 modules, 126 chapters, CPU-first labs." />
</p>

<p align="center">
  <a href="./ROADMAP.md"><b>Roadmap</b></a> &nbsp;·&nbsp;
  <a href="./src/content/chapters/m00/what-is-inference-engineering.mdx"><b>Chapter 0.1</b></a> &nbsp;·&nbsp;
  <a href="./labs"><b>Labs</b></a> &nbsp;·&nbsp;
  <a href="#-built-on"><b>Sources</b></a>
</p>

<p align="center"><i>Why does a chatbot write one word at a time, and why is that the whole engineering problem?</i><br/>This course answers that, starting from zero.</p>

## License

[MIT](./LICENSE). Each chapter credits the open resources it builds on.

<p align="center">❦</p>

## ✎ See it

Every idea comes with something you can play with. This is chapter 0.2, which follows one request through a real inference server:

<p align="center">
  <img src="./assets/readme/request-lifecycle.gif" width="720" alt="Animated step-through of one request: tokenize, schedule, prefill, then decode one token at a time while the KV cache grows, ending with TTFT and TPOT on a timeline." />
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="./assets/readme/kv-calculator.gif" alt="KV-cache calculator: concurrent users increase until the GPU runs out of memory, then switching the KV cache to FP8 makes it fit again." />
      <p><b>9.1 · How big is the KV cache?</b><br/>Add users until the GPU runs out of memory.</p>
    </td>
    <td width="50%" valign="top">
      <img src="./assets/readme/roofline.jpg" alt="Interactive roofline plot: decode at batch 8 sits on the memory-bound slope, prefill of 2048 tokens sits on the compute roof." />
      <p><b>3.3 · The roofline model</b><br/>Drag decode and prefill to see which one is memory-bound.</p>
    </td>
  </tr>
</table>

## ✎ What you'll learn

<p align="center">
  <img src="./assets/readme/roadmap.svg" width="100%" alt="The learning path in four levels. Beginner: orientation, LLM forward pass, GPU first principles, roofline. Intermediate: CUDA, parallel patterns, GEMM, profiling, transformer kernels. Advanced: KV cache, engine internals, decoding, quantization, benchmarking. Expert: multi-GPU, distributed serving, economics, capstone." />
</p>

By the end you can:

- **Explain** why decode is limited by memory bandwidth, not FLOPs, and do the arithmetic on paper.
- **Write** the GPU kernels an LLM runs: reductions, tiled matmul, attention, in CUDA and Triton.
- **Build and tune** a serving engine: PagedAttention, continuous batching, quantization, speculative decoding.
- **Scale** it out with prefill/decode disaggregation, KV-aware routing and cost-per-token math.

Full chapter list: **[ROADMAP.md](./ROADMAP.md)**

## ✎ How every chapter works

**Concept** → **Animation** → **Code lab** → **Sources** → **Quiz**

| Lab badge | Runs on |
|:--|:--|
| 🟢 CPU | Any laptop: Python + NumPy |
| 🟡 GPU optional | Laptop, or faster on a GPU |
| 🔴 GPU required | Your NVIDIA GPU, Colab/Kaggle (free T4), or a rented GPU |

All of Level 1 works without a GPU.

## ✎ Start in two minutes

Clone this repository, then:

```bash
npm install
npm run dev                            # → http://localhost:4321
```

Check what your machine can run:

```bash
pip install numpy
python labs/m00/0.3/check_env.py       # tells you which labs (🟢 🟡 🔴) work here
```

## ✎ Where it stands

Every chapter on the roadmap is written. Measurements that need larger hardware are open [help-wanted issues](https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH/labels/help%20wanted):

- ✅ **Written:** Module 0 (0.1–0.3) · Module 1, the LLM forward pass (1.1–1.6) · Module 2, GPU hardware first principles (2.1–2.8) · Module 3, the performance mental model (3.1–3.5) · Module 4, CUDA fundamentals (4.1–4.8) · Module 5, parallel patterns (5.1–5.7) · Module 6, GEMM and memory optimization (6.1–6.9) · Module 7, profiling (7.1–7.6) · Module 8, transformer kernels and compilers (8.1–8.10) · Module 9, KV cache engineering (9.1–9.10) · Module 10, serving engine internals (10.1–10.10) · Module 11, decoding and sampling (11.1–11.7) · Module 12, quantization (12.1–12.7) · Module 13, measurement and benchmarking (13.1–13.7) · Module 14, multi-GPU inference (14.1–14.7) · Module 15, distributed serving and routing (15.1–15.6) · Module 16, economics and the control plane (16.1–16.7) · Capstone, ship one service (C.1–C.3) · Inside vLLM, rebuild the core with vLLM's own tests as the judge (V.1–V.10)

## ✎ Built on

The course stands on these open resources and credits them in every chapter:

| | Source | Strongest at |
|:--|:--|:--|
| ⌥ | [BEFORE-GPU-ENGINEERING](https://github.com/BEFORE-GPU-ENGINEERING/BEFORE-GPU-ENGINEERING) | GPU architecture from first principles |
| ❖ | [100 Days of CUDA](https://pavelsimo.github.io/100-days-of-cuda/) | Kernels, from vector add to paged attention |
| ❖ | [time-to-first-token](https://github.com/patchy631/time-to-first-token) | Shipping and measuring a real vLLM service |
| ✎ | [LLM Inference at Scale](https://www.mohith.xyz/blog/llm-inference-at-scale) | KV-cache math and serving intuition |
| ✎ | [vLLM Router release](https://vllm.ai/blog/2025-12-13-vllm-router-release) | Routing and prefill/decode disaggregation |
| § | [From Inference Engine to Inference Control Plane](https://arxiv.org/abs/2609.23130v1) | The control layer: vLLM + llm-d |
| ❡ | *AI Systems Performance Engineering* (Chris Fregly) | GPU, CUDA and PyTorch performance |
| ✳ | [Akshay Pachaar on X](https://x.com/akshay_pachaar/status/2020840784782913605) | *(to be added)* |
| ⌥ | [AI Inference Resources](https://github.com/aerlabsAI/ai-inference-resources) (AER Labs community) | The per-chapter further-reading lists |
| ⌥ | [AI Performance Engineering](https://github.com/wafer-ai/gpu-perf-engineering-resources) (Wafer) | Primary sources on kernels, engines and current hardware |

## ✎ Write a chapter

1. Find the chapter's `module.id` and `slug` in [`src/data/roadmap.ts`](./src/data/roadmap.ts).
2. Create `src/content/chapters/<module>/<slug>.mdx`, using [`m09/kv-cache-size.mdx`](./src/content/chapters/m09/kv-cache-size.mdx) as the template.
3. Follow the arc: concept, then an interactive `<Figure>`, then a lab in `labs/`, then `<Sources>` and a `<Quiz>`.

<details>
<summary><b>Project layout</b></summary>

| Path | What |
|:--|:--|
| `src/data/roadmap.ts` | Single source of truth: levels → modules → chapters |
| `src/data/reading.ts` | Further reading per chapter (curation rules at the top of the file) |
| `src/content/chapters/` | Chapter text (MDX) |
| `src/components/viz/` | Interactive figures |
| `labs/` | Runnable lab code, by module and chapter |
| `npm run roadmap` | Regenerates `ROADMAP.md` |
| `npm run check-links` | Checks every source and reading URL |

Built with Astro, React, Tailwind, Three.js, Motion and KaTeX.
</details>

## ✦ Star history

<p align="center">
  <a href="https://star-history.com/#ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH&Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH&type=Date&theme=dark" />
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH&type=Date" />
      <img alt="Star history chart for AI-INFERENCE-ENGINEERING-FROM-SCRATCH" src="https://api.star-history.com/svg?repos=ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH&type=Date" width="600" />
    </picture>
  </a>
</p>

<p align="center">❦</p>

<p align="center"><img src="./assets/readme/home.jpg" width="720" alt="The course home page: paper-styled hero with an animated 3D GPU showing weights streaming from memory into compute cores." /></p>

<p align="center"><sub>Ink on paper · made for students who want to know what actually happens after you press Enter.</sub></p>
