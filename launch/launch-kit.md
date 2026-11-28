# Launch kit: Inference Engineering, from Scratch

Copy-paste text for each launch platform. Fill in the order listed below.

## Core facts

| Field | Value |
|:--|:--|
| Name | Inference Engineering, from Scratch |
| URL | https://ai-inference-engineering-from-scrat.vercel.app |
| Repo | https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH |
| Price | Free, open source |
| Category | Education / Developer tools / AI |
| Tags | llm, inference, gpu, cuda, vllm, kv-cache, machine-learning, course, open-source |
| Logo | `public/logo-128.png` |
| Cover / OG image | `public/og.jpg` |
| GIFs / screenshots | `assets/readme/request-lifecycle.gif`, `assets/readme/kv-calculator.gif`, `assets/readme/roofline.jpg` |
| Promo video | `video/` (trailer + 28 s narrated promo) |
| License | MIT (`LICENSE`) |

## Taglines

- **≤ 60 chars:** How LLMs are served, from GPU memory to routing.
- **≤ 80 chars:** A free, interactive course on LLM inference, from GPU first principles to serving.
- **Hook:** Why does a chatbot write one word at a time, and why is that the whole engineering problem?

## Short description (~250 chars)

A free, open field guide to LLM inference engineering. Each chapter has an animation you can play with, a code lab, sources and a quiz. Covers GPU memory, CUDA kernels, KV caches, batching and routing. All of Level 1 runs on a laptop CPU.

## Long description

Inference Engineering, from Scratch is a free, open-source course on how large language models are actually served: from GPU memory and the roofline model up to KV caches, continuous batching, quantization and distributed routing.

It goes beginner to expert in 4 levels and 18 modules. Every chapter follows the same loop: **concept → interactive animation → code lab → sources → quiz**. For example, you can follow one request through a real inference server, add users to a KV-cache calculator until the GPU runs out of memory, or drag prefill and decode around a roofline plot to see which is memory-bound.

Labs are labelled by hardware: 🟢 CPU (any laptop with Python and NumPy), 🟡 GPU optional, 🔴 GPU required (Colab or Kaggle T4 works). All of Level 1 runs without a GPU.

By the end you can explain why decode is limited by memory bandwidth and do the math on paper, write the GPU kernels an LLM runs (reductions, tiled matmul, attention) in CUDA and Triton, build and tune a serving engine, and scale it out with prefill/decode disaggregation and KV-aware routing.

It's early and growing: Modules 0–7 (GPU fundamentals, CUDA, GEMM, profiling) are written, and the remaining chapters are outlined with their sources mapped. Every chapter credits the open resources it builds on.

## Maker's first comment (Product Hunt / Open Launch / PeerPush)

Hi all! I built this because inference is where most of the cost and engineering effort in LLMs ends up, yet the knowledge is scattered across papers, blog posts and vLLM source code.

I wanted one path from "what is a GPU warp" to "why does disaggregated prefill help", where every idea comes with something you can poke at. The first eight modules are live, and Level 1 needs nothing but a laptop.

I'd love feedback on two things: which chapters are confusing, and which topics you'd want next. It's open source, so issues and PRs are welcome.

## Show HN

**Title:** Show HN: Inference Engineering from Scratch – an interactive course on LLM serving

**URL:** https://ai-inference-engineering-from-scrat.vercel.app

**Text (optional comment):**
I've been writing a free course on how LLMs are served, starting from GPU first principles. Each chapter pairs the concept with an interactive animation and a runnable lab. For example, chapter 0.2 steps one request through tokenize → schedule → prefill → decode while the KV cache grows, and 9.1 lets you add users until the GPU runs out of memory.

Modules 0–7 are written (LLM forward pass, GPU hardware, roofline, CUDA, parallel patterns, GEMM, profiling). The rest are outlined. Level 1 runs on a CPU with NumPy.

The source is on GitHub: https://github.com/ItWasYou-SAM/AI-INFERENCE-ENGINEERING-FROM-SCRATCH. Corrections are very welcome, especially on the performance numbers.

(HN rules: post it yourself, don't ask for upvotes, stay around to answer comments. Tuesday–Thursday mornings US time work best.)

## Indie Hackers product page / WIP

Building a free, interactive course on LLM inference engineering: GPU fundamentals, CUDA, KV caches, batching, routing. Modules 0–7 are live. Each chapter has an animation, a lab and a quiz. Next up: Module 8, transformer kernels.

## Submission checklist (good-fit platforms)

| # | Platform | Submit URL | Notes | Done |
|:--|:--|:--|:--|:--|
| 1 | Product Hunt | https://www.producthunt.com/posts/new | Needs an account; schedule for 12:01 PT; use the maker comment | ☑ |
| 2 | Hacker News (Show HN) | https://news.ycombinator.com/submit | Use the Show HN text above | ☑ |
| 3 | Open Launch | https://open-launch.com/ | Free queue (or paid skip) | ☑ |
| 4 | PeerPush | https://peerpush.net/ | Free listing | ☑ |
| 5 | Uneed | https://uneed.best | Free waiting list | ☑ |
| 6 | Launching Next | https://www.launchingnext.com/submit/ | Free | ☑ |
| 7 | BetaList | https://betalist.com/submit | Free queue is slow; aimed at startups | ☑ |
| 8 | Betapage | https://betapage.co | Free listing | ☑ |
| 9 | StartupBase | https://startupbase.io | Free | ☑ |
| 10 | Indie Hackers | https://www.indiehackers.com/products | Product page + a post | ☑ |
| 11 | WIP | https://wip.co | Build-in-public log | ☑ |
| 12 | Side Projectors | https://www.sideprojectors.com | Showcase (not for sale) | ☑ |
| 13 | Side Project Stack | https://sideprojectstack.com | Lists the tech stack: Astro, MDX, Vercel | ☑ |
| 14 | Open SaaS Directory | https://opensaas.directory | Open-source listing (MIT LICENSE now added) | ☑ |
| 15 | Launch Llama | https://tools.launchllama.co | Newsletter reach | ☑ |

### Submission results (2026-11-28)

| # | Platform | Status | Listing URL | Reason / note |
|:--|:--|:--|:--|:--|
| 1 | Product Hunt | needs me | — | Step 1 filled in (name, ≤60 tagline, short description), left unsubmitted for you to finish and schedule |
| 2 | Hacker News | needs me | — | Title, URL and text filled in, left unsubmitted. HN flags the kit's title as 2 chars over its 80-char limit, so shorten it (e.g. drop "an ") |
| 3 | Open Launch | skipped | — | Free launches are fully booked into 2027; only paid launches ($12+) are available |
| 4 | PeerPush | submitted | https://peerpush.com/p/inference-engineering-from-scratch | Free queue, position #15431, est. ~4 months. Paid upsells declined |
| 5 | Uneed | needs me | — | Not signed in; saving a listing needs an account |
| 6 | Launching Next | skipped | — | Has a "What is 2+3?" captcha and asks for your name and personal email |
| 7 | BetaList | needs me | — | Not signed in; needs your email (creates an account) and a plan choice |
| 8 | Betapage | needs me | — | Now redirects to PitchWall (pitchwall.co); not signed in there |
| 9 | StartupBase | skipped | — | Not signed in; launches are paid ($25 Black Friday price) |
| 10 | Indie Hackers | needs me | — | Not signed in |
| 11 | WIP | skipped | — | Not signed in; WIP membership is paid |
| 12 | Side Projectors | needs me | — | Not signed in |
| 13 | Side Project Stack | skipped | — | Site is now a no-code tools/showcase page with no submission form |
| 14 | Open SaaS Directory | skipped | — | Repo had no LICENSE file at the time; MIT LICENSE now added, so it can be submitted |
| 15 | Launch Llama | needs me | — | Not signed in (free submission needs an account) |

**Skipped on purpose:** the Mac app directories, Startuplist Africa, LaunchCaster (Web3), Carrd, Substack and Startup Tools List (tools, not directories), Lobsters (invite-only), r/startups (no self-promotion), and the paid or AI-product-only directories (There's An AI For That, Futurepedia, AI Directory, AI Dir, Altern, Toolkitly, Productivity Directory, Remote Tools, ToolFinder).

**Better-fit subreddits** (read each one's self-promo rules first): r/LocalLLaMA, r/CUDA, r/MachineLearning (weekend [P] self-promo thread), r/learnmachinelearning.
