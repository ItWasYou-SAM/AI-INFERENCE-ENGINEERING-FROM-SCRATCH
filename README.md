<p align="center">
  <a href="https://ai-inference-engineering-from-scrat.vercel.app"><img src="./assets/readme/banner.gif" width="100%" alt="Inference engineering, from scratch. See how a GPU answers a prompt, write the code that does it, and run it for many people at once. Requests travel between cities on a dark globe." /></a>
</p>

<p align="center">
  <a href="https://ai-inference-engineering-from-scrat.vercel.app"><b>Open the course</b></a> &nbsp;·&nbsp;
  <a href="https://ai-inference-engineering-from-scrat.vercel.app/learn/m00/what-is-inference-engineering"><b>Start chapter 0.1</b></a> &nbsp;·&nbsp;
  <a href="./ROADMAP.md"><b>All 141 chapters</b></a> &nbsp;·&nbsp;
  <a href="https://ai-inference-engineering-from-scrat.vercel.app/vllm"><b>Inside vLLM</b></a> &nbsp;·&nbsp;
  <a href="./labs"><b>Labs</b></a>
</p>

You type a question. A GPU answers, one word at a time, for you and for many other people at once.

**This free course shows you how that works, and has you build it.** You start with what a token is. You end inside vLLM, writing parts of its scheduler yourself.

| 141 chapters | 62 moving figures | 94 chapters with a lab | 1 quiz per chapter |
|:-:|:-:|:-:|:-:|
| from first token to many GPUs | they play, you take over | 47 of them need no GPU | to check you got it |

## One GPU. How many people?

<p align="center">
  <a href="https://ai-inference-engineering-from-scrat.vercel.app/learn/m09/kv-cache-size"><img src="./assets/readme/memory.gif" width="100%" alt="An 80 GB GPU drawn as blocks of memory. With 4K tokens each, 107 people fit. With 8K, 53. With 16K, 26. With 32K, 13." /></a>
</p>

A model keeps notes on every token of your chat. This is the **KV cache**. Double the length of the chats, and half as many people fit. [Chapter 9.1](https://ai-inference-engineering-from-scrat.vercel.app/learn/m09/kv-cache-size) works it out with you, step by step.

## Figures that play

They start when you scroll to them. Press a button or drag a slider, and you are in control.

<table>
  <tr>
    <td width="50%" valign="top"><a href="https://ai-inference-engineering-from-scrat.vercel.app/learn/m10/continuous-batching"><img src="./assets/readme/batching.gif" alt="Two timelines of twelve requests. With a static batch, slots sit empty until the longest request ends. With continuous batching, a new request takes a free slot at once." /></a><br/><b>10.1 · Continuous batching</b><br/>Nobody waits for the slowest request.</td>
    <td width="50%" valign="top"><a href="https://ai-inference-engineering-from-scrat.vercel.app/learn/m03/roofline"><img src="./assets/readme/roofline.gif" alt="A roofline plot. As the batch grows, decode climbs the memory slope until it reaches the compute roof." /></a><br/><b>3.3 · The roofline model</b><br/>Is it the memory or the math that holds you back?</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="https://ai-inference-engineering-from-scrat.vercel.app/learn/m06/tiled-matmul"><img src="./assets/readme/matmul.gif" alt="A matrix product computed tile by tile, with a count of the loads from memory." /></a><br/><b>6.1 · Tiled matmul</b><br/>The same result, with fewer trips to memory.</td>
    <td width="50%" valign="top"><a href="https://ai-inference-engineering-from-scrat.vercel.app/learn/m10/prefix-caching-radix"><img src="./assets/readme/radix.gif" alt="A tree of prompts grows with every request. Green words were already in the cache and are not computed again." /></a><br/><b>10.4 · Prefix caching</b><br/>Two prompts start the same? Compute it once.</td>
  </tr>
</table>

## New: go inside vLLM

<p align="center">
  <a href="https://ai-inference-engineering-from-scrat.vercel.app/vllm"><img src="./assets/readme/editor.gif" width="86%" alt="A code editor. A vLLM function is blanked out, a live view shows where the learner's code differs from vLLM, and then vLLM's own tests pass." /></a>
</p>

Most people use vLLM. Few have opened it. Here you take real functions out of vLLM and write them again yourself.

1. **Rebuild its core.** Ten stages, from block hashing to the scheduler. vLLM's own tests grade you.
2. **See your mistake.** A live view runs your code next to vLLM's and stops at the first difference.
3. **Fix four bugs it really had.** Write a failing test, fix the bug, then compare with vLLM's own fix.
4. **Prepare your first contribution.** How to find a bug, check that nobody else is on it, and follow vLLM's rules.

<p align="center">
  <a href="https://ai-inference-engineering-from-scrat.vercel.app/vllm"><img src="./assets/readme/board.gif" width="86%" alt="The fifteen steps of the vLLM track, lighting up one after the other: rebuild it, fix real bugs, contribute." /></a>
</p>

```bash
cd labs/vllm
python lab.py setup       # vLLM's CPU version, about 3.5 GB
python lab.py start 2     # blank out the code for stage 2
python lab.py watch 2     # keep this open while you write the code again
python lab.py check 2     # in a second terminal: let vLLM's tests decide
```

No GPU needed. You do need Linux and 6 GB of free disk. This track is independent and not made by the vLLM project.

## The path

| Level | Modules <sub>(and how many chapters)</sub> |
|:--|:--|
| **1 · Beginner**<br/><sub>What is inference, and why is it hard?</sub> | [Orientation](https://ai-inference-engineering-from-scrat.vercel.app/learn/m00/what-is-inference-engineering)&nbsp;<sub>3</sub><br/>[The LLM forward pass](https://ai-inference-engineering-from-scrat.vercel.app/learn/m01/tokens-embeddings-logits)&nbsp;<sub>6</sub><br/>[Why GPUs: hardware first principles](https://ai-inference-engineering-from-scrat.vercel.app/learn/m02/why-not-10000-cpu-cores)&nbsp;<sub>8</sub><br/>[The performance mental model](https://ai-inference-engineering-from-scrat.vercel.app/learn/m03/compute-vs-memory-bound)&nbsp;<sub>5</sub> |
| **2 · Intermediate**<br/><sub>How do I write and optimize GPU code?</sub> | [CUDA programming fundamentals](https://ai-inference-engineering-from-scrat.vercel.app/learn/m04/kernels-are-not-functions)&nbsp;<sub>8</sub><br/>[Parallel patterns](https://ai-inference-engineering-from-scrat.vercel.app/learn/m05/reduction-trees)&nbsp;<sub>7</sub><br/>[GEMM and memory optimization](https://ai-inference-engineering-from-scrat.vercel.app/learn/m06/tiled-matmul)&nbsp;<sub>9</sub><br/>[Profiling: measure, don't guess](https://ai-inference-engineering-from-scrat.vercel.app/learn/m07/top-down-profiling)&nbsp;<sub>6</sub><br/>[Transformer kernels and compilers](https://ai-inference-engineering-from-scrat.vercel.app/learn/m08/norms-fused-residual)&nbsp;<sub>10</sub> |
| **3 · Advanced**<br/><sub>How do I build and tune a serving engine?</sub> | [KV cache engineering](https://ai-inference-engineering-from-scrat.vercel.app/learn/m09/kv-cache-size)&nbsp;<sub>10</sub><br/>[Serving engine internals](https://ai-inference-engineering-from-scrat.vercel.app/learn/m10/continuous-batching)&nbsp;<sub>10</sub><br/>[Decoding and sampling](https://ai-inference-engineering-from-scrat.vercel.app/learn/m11/sampling-strategies)&nbsp;<sub>7</sub><br/>[Quantization for inference](https://ai-inference-engineering-from-scrat.vercel.app/learn/m12/number-formats)&nbsp;<sub>7</sub><br/>[Measurement and benchmarking](https://ai-inference-engineering-from-scrat.vercel.app/learn/m13/serving-metrics)&nbsp;<sub>7</sub> |
| **4 · Expert**<br/><sub>How do I run inference at scale?</sub> | [Multi-GPU inference and parallelism](https://ai-inference-engineering-from-scrat.vercel.app/learn/m14/collectives-nccl)&nbsp;<sub>7</sub><br/>[Distributed serving and routing](https://ai-inference-engineering-from-scrat.vercel.app/learn/m15/why-disaggregate)&nbsp;<sub>6</sub><br/>[Economics and the inference control plane](https://ai-inference-engineering-from-scrat.vercel.app/learn/m16/cost-per-million-tokens)&nbsp;<sub>7</sub><br/>[Capstone: ship one service](https://ai-inference-engineering-from-scrat.vercel.app/learn/capstone/deploy-and-instrument)&nbsp;<sub>3</sub><br/>[Inside vLLM](https://ai-inference-engineering-from-scrat.vercel.app/learn/vllm/one-request)&nbsp;<sub>15</sub> |

You can start anywhere. If you are new, begin at the top: all of Level 1 works without a GPU.

**When you finish, you can**

- say why writing an answer is limited by memory speed and not by math, and show it on paper
- write the GPU kernels an LLM runs, in CUDA and Triton
- build and tune a serving engine: paged memory, batching, quantization, speculative decoding
- run it on many GPUs, and work out what a million tokens cost you
- open vLLM's code and know where you are

## What is in a chapter

**An idea** → **a figure you can play with** → **a lab** → **the sources** → **a quiz**

| Lab | Runs on | Chapters |
|:--|:--|:-:|
| 🟢 CPU | Any laptop, with Python and NumPy. The 14 vLLM labs need Linux | 32 |
| 🟡 GPU optional | Your laptop, or faster on a GPU | 15 |
| 🔴 GPU required | Your NVIDIA GPU, a free one on Colab or Kaggle, or a rented one | 47 |

The labs were measured on a laptop with a 6 GB RTX 3050. What needs a bigger GPU is marked in the chapter and listed in the [open issues](https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH/labels/help%20wanted). If you have the hardware, your numbers are welcome.

## Run it yourself

```bash
git clone https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH.git
cd AI-INFERENCE-ENGINEERING-FROM-SCRATCH
npm install
npm run dev                            # opens on http://localhost:4321
```

See which labs work on your machine:

```bash
pip install numpy
python labs/m00/0.3/check_env.py
```

## Help the course

- **Found a mistake?** [Open an issue](https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH/issues). Small ones count too.
- **Have a bigger GPU?** Run one of the [help-wanted labs](https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH/labels/help%20wanted) and share your numbers.
- **Want to write a chapter?** The steps are below.

<details>
<summary><b>Write a chapter</b></summary>

1. Find the chapter's `module.id` and `slug` in [`src/data/roadmap.ts`](./src/data/roadmap.ts).
2. Create `src/content/chapters/<module>/<slug>.mdx`. Use [`m09/kv-cache-size.mdx`](./src/content/chapters/m09/kv-cache-size.mdx) as the example.
3. Keep the order: the idea, a `<Figure>`, a lab in `labs/`, then `<Sources>` and a `<Quiz>`.

</details>

<details>
<summary><b>Where things are</b></summary>

| Path | What |
|:--|:--|
| `src/data/roadmap.ts` | Levels, modules and chapters. Everything else reads from here |
| `src/content/chapters/` | The text of the chapters (MDX) |
| `src/components/viz/` | The figures |
| `src/data/tours.ts` | What each figure plays by itself |
| `src/data/reading.ts` | Further reading for each chapter |
| `labs/` | The lab code, by module and chapter |
| `labs/vllm/` | The tool of the vLLM track |
| `video/readme/film.mjs` | Films the pictures of this page from the built site |
| `npm run roadmap` | Writes `ROADMAP.md` again |
| `npm run check-links` | Checks every source and reading link |

Built with Astro, React, Tailwind, Three.js, Motion and KaTeX.

</details>

## Built on

The course stands on open work, and every chapter names its sources. These helped the most:

| Source | Best at |
|:--|:--|
| [BEFORE-GPU-ENGINEERING](https://github.com/BEFORE-GPU-ENGINEERING/BEFORE-GPU-ENGINEERING) | GPU architecture from first principles |
| [100 Days of CUDA](https://pavelsimo.github.io/100-days-of-cuda/) | Kernels, from vector add to paged attention |
| [time-to-first-token](https://github.com/patchy631/time-to-first-token) | Shipping and measuring a real vLLM service |
| [LLM Inference at Scale](https://www.mohith.xyz/blog/llm-inference-at-scale) | KV cache math and serving |
| [vLLM Router release](https://vllm.ai/blog/2025-12-13-vllm-router-release) | Routing, and splitting prefill from decode |
| [From Inference Engine to Inference Control Plane](https://arxiv.org/abs/2609.23130v1) | The layer above the engine |
| *AI Systems Performance Engineering* (Chris Fregly) | GPU, CUDA and PyTorch performance |
| [AI Inference Resources](https://github.com/aerlabsAI/ai-inference-resources) (AER Labs) | Further reading for each chapter |
| [AI Performance Engineering](https://github.com/wafer-ai/gpu-perf-engineering-resources) (Wafer) | Primary sources on kernels, engines and hardware |

## Was this helpful?

<p align="center">
  <a href="https://buymeacoffee.com/shivamsingi"><img src="./assets/readme/kivi.gif" width="430" alt="Kivi, the student of this course, dozes over a laptop, wakes up and offers a coffee. Was this helpful? Please support me here. It means a lot!" /></a>
</p>

<p align="center">
  ⭐ Star this repository &nbsp;·&nbsp;
  <a href="https://buymeacoffee.com/shivamsingi"><b>Buy me a coffee</b></a> &nbsp;·&nbsp;
  <a href="https://x.com/ItWasYou_SAM"><b>Follow @ItWasYou_SAM on X</b></a>
</p>

<p align="center">
  <a href="https://star-history.com/#ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH&Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH&type=Date&theme=dark" />
      <img alt="How the stars of this repository grew over time" src="https://api.star-history.com/svg?repos=ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH&type=Date" width="560" />
    </picture>
  </a>
</p>

## License

[MIT](./LICENSE). Each chapter credits the open work it builds on.
