# mimo-9b-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom bare-metal C++ and Apple Metal 4.1 (Apple's low-level GPU programming interface) inference engine and native HTTP server for **`MiMo-V2.6-Distill-Qwen-9B-4bit`**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the 32-layer dense 9B hybrid model (combining linear Gated DeltaNet layers and full attention in 4-bit Apple MLX quantization) paired with lossless **DFlash** (a lightweight block-diffusion draft model predicting 16 tokens ahead), a 4-branch speculative tree verifier, and GPU-resident prefix caching inside **8.7 GB** of memory.

## Performance at a Glance

![MiMo-V2.6-Distill-Qwen-9B Performance Comparison](docs/performance.svg)

All benchmarks were measured end-to-end over the live HTTP server with 100% verified uncorrupted 4-bit MLX weights on a single Apple M5 Ultra Mac Studio (512 GB unified memory) and zero swap usage:

| Workload | Earlier Verified Engine | This Engine | Improvement |
| --- | ---: | ---: | --- |
| **Single-User Speed (temperature 0.0)** | 388.2 med / 608.0 peak | **386.9 median / 625.2 peak tokens/s** | **+2.8% peak speed (100% exact)** |
| **Single-User Speed (temperature 0.6)** | 358.8 med / 510.2 peak | **339.9 median / 489.4 peak tokens/s** | **Bit-exact GPU Top-K sampling** |
| **Thinking Mode Decode** | 544.2 tokens/s | **583.5 tokens/s** | **+7.2% faster** |
| **Code & Verbatim File Editing (512 tokens)** | 1,156.5 tokens/s | **1,987.3 tokens/s** | **1.7x faster (+72%, 100% exact)** |
| **16 Simultaneous Users (temperature 0.0 / 0.6)** | 1,305.6 / 1,265.5 end-to-end | **1,545.0 / 1,373.1 end-to-end (2,128.6 / 1,871.7 combined)** | **+18% / +8.5% faster; -20% latency** |
| **32 Simultaneous Users (temperature 0.0 / 0.6)** | 1,863.4 / 1,862.1 end-to-end | **2,065.7 / 1,956.3 end-to-end (2,448.1 / 2,391.0 combined)** | **+11% / +5.1% faster; -20% latency** |
| **64 Simultaneous Users (temperature 0.0 / 0.6)** | 2,445.5 / 2,257.8 end-to-end | **2,533.1 / 2,494.5 end-to-end (2,842.6 / 2,790.3 combined)** | **+10.5% at temp 0.6; -38% latency** |
| **Long-Prompt Reading (4K / 8K / 16K Cold)** | 6,518.6 / n/a *(not measured in prior release)* / 6,304.1 tokens/s | **6,643.1 / 6,527.3 / 6,441.8 tokens/s** | **3/3 cold 16K Needle recall pass** |
| **Exact Repeat / Tail-Edit Latency (4K)** | 2.8 ms / ~350 ms | **0.48–1.4 ms / 35.2 ms** *(16K exact: 0.48 ms)* | **Up to 5.8x exact / 10x tail-edit** |
| **Cold Start / Peak Memory Usage** | 1.86 s / 8.62 GB | **1.90–2.14 s / 8.72 GB (0 MB swap)** | **64 slots; zero GPU errors** |

*Stock `mlx-serve` reference on the same machine: **207.6 tokens/s** single-user T=0 (`227.4` T=0.6), **283.5 tokens/s** thinking, **628.5 tokens/s** file editing, **951.3 end-to-end / 2,261.6 combined** at 64 users, and **6,085 / 5,868 / 5,150 tokens/s** cold 4K/8K/16K prompt reading (`28.1 / 39.5 / 61.6 ms` exact repeat) — making `mimo-9b-metal` **1.9x** faster single-user, **3.2x** faster editing, **2.7x** faster 64-user end-to-end, and **+25%** faster 16K cold prefill.*

## What This Engine Accomplishes

- **Blazing Fast 9B Generation & Nearly 2,000 Tokens/s File Editing:** Generates **386.9 tokens/s** median (**625.2 tokens/s** peak) for a single user, **583.5 tokens/s** in thinking mode, and **1,987.3 tokens/s** on verbatim multi-class file edits with **100% mathematically lossless** output verified against stock Apple MLX.
- **Near-Hardware-Ceiling 64-User Throughput:** Serves **64 simultaneous users** at **2,533.1 tokens/s** end-to-end (**2,842.6 tokens/s** combined — over **99%** of the model's linear-attention memory-bandwidth ceiling) inside **8.72 GB** of unified memory with **0 MB swap** and **zero GPU errors**.
- **Sub-Millisecond Repeat Prompts & 10x Faster Edits:** Answers repeated 4K and 16K prompts in **0.48 ms**, processes small tail edits in **35.2 ms** (4K) or **71.1 ms** (16K), and reads cold 16K inputs at **6,441.8 tokens/s** with 3/3 Needle-in-a-Haystack recall.
- **Native C++ Server with Automatic Fallback:** Boots in ~2 seconds with runtime Metal 4.1 compilation (no Xcode required), automatically falls back to the model's built-in Multi-Token Prediction head if external DFlash weights are omitted, and exposes OpenAI (`/v1/chat/completions`, `/v1/completions`) and Anthropic (`/v1/messages`) streaming and non-streaming APIs.

## How We Achieved These Improvements

- **Single-Pass Matrix-Accelerated 4-Bit Kernels & Escalating Prompt Lookup:** Bank-conflict-free 128-row Apple M5 half-precision matrix kernels read 4-bit weights once per wide batch and fuse activation math in place, pairing with escalating prompt-lookup decoding (up to 127 matching tokens verified in one GPU pass) to jump verbatim file editing to **1,987.3 tokens/s**.
- **Single-Chunk 4K Prefill & Zero-Bubble GPU Chaining:** Expanding the prefill chunk limit to 4,224 tokens lets a full 4K prompt execute in a single command buffer (reading weights once instead of three times), while Metal 4 GPU event chaining overlaps 16K chunks with zero CPU-GPU bubbles and captures inline mid-chunk checkpoints for **35.2 ms** tail edits.
- **4-Branch Speculative Trees & Adaptive 64-User Scheduling:** At low concurrency, a cost-aware Bayes pruner drives 4-branch speculative DFlash trees for maximum single-user speed. Above 32 simultaneous users, adaptive scheduling automatically bypasses speculative overhead to run GPU-Top-K batched decoding right up against the M5 Ultra's memory-bandwidth limit, aided by shared-memory grouped attention and single-dispatch ragged state updates.
- **Zero-Cost Repeat Caching, Parallel Tokenization & Weight-Integrity Guards:** A parallel 4-worker tokenizer pool with two-level paragraph prefix caching and deferred post-first-token GPU restoration brings exact-repeat latency down to **0.48 ms**. Monotonic arena page-touch guards ensure every loaded 4-bit weight stays bit-for-bit intact against stock Apple MLX.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 14/14** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **46.9%** raw overall → **47.9%** nuanced adjusted overall (**+1.0 pt** after spirit-of-the-test formatting audit; non-capped average **47.6%**, with thinking-budget capping noted on `MMLU-Redux`).
- **Standout Suites:** `SEAL-Tools` **91.7%**, `GSM8K` **80.0%**, `Multilingual MMLU` **70.0%**.
- **Tool Calling & Chat Templates:** Structured OpenAI `tool_calls` (streaming and non-streaming) and `role: "tool"` / chat-template handling are verified live over HTTP.

## Development Methodology

This engine was built and tuned using **AI coding-agent skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow rather than guesswork. Specifically, we combined two open-source skills:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Derives theoretical hardware bandwidth ceilings first, locks exact parity against stock Apple MLX, gates every kernel change with noise-controlled A/B tests, and validates full-context stability over live HTTP.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Prompts the workflow to step back once incremental tuning plateaus and design structural breakthroughs — including 4-branch speculative trees, adaptive speculative bypass at 64 users, inline mid-chunk linear-attention checkpoints, and zero-bubble Metal 4 command-buffer chaining.

## Getting Started

### Hardware Requirements

- **Machine:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU, 991 GB/s memory bandwidth)**.
- **Operating System & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (C++20 and Metal 4.1 runtime compiler), and [`uv`](https://docs.astral.sh/uv/) for an isolated Python 3.12+ environment.

### Download Weights

This repository contains engine code only. Download the 4-bit target weights and optional DFlash speculative drafter (if omitted, the engine automatically falls back to the target model's built-in 4-bit Multi-Token Prediction head):

```bash
# 1. Target 4-bit model (~5.5 GB on disk)
hf download ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit \
  --local-dir "$HOME/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit"

# 2. Optional: Block-16 DFlash speculative drafter (~0.72 GB runtime)
hf download z-lab/Qwen3.5-9B-DFlash \
  --local-dir "$HOME/models/z-lab/Qwen3.5-9B-DFlash"
```

### Build & Run

```bash
# 1. Build the native engine, HTTP server, shared library, and test binary
make -j8

# 2. Create an isolated Python environment with uv
uv venv .venv
uv pip install -e .

# 3. Start the background server (default port 8117)
./start.sh start \
  --model-dir "$HOME/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit" \
  --draft-dir "$HOME/models/z-lab/Qwen3.5-9B-DFlash" \
  --port 8117

# Foreground run / Health / Stop / Restart
./start.sh run --port 8117
./start.sh status
./start.sh stop
./start.sh restart
```

### Quick API Test

**OpenAI Chat Completions (`/v1/chat/completions`):**

```bash
curl -s http://127.0.0.1:8117/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2.6-distill-qwen-9b",
    "messages": [{"role": "user", "content": "Write fast-doubling Fibonacci in Python."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

**Anthropic Messages (`/v1/messages`):**

```bash
curl -s http://127.0.0.1:8117/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2.6-distill-qwen-9b",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **Metal 4.1 Barrier-Wave, Shared-Memory Matrix & Attention Patterns:** Inspired by Apple Silicon Metal engineering shared by `@VTX_727` ([X post](https://x.com/VTX_727/status/2129959061118468563)), [Apple MLX](https://github.com/ml-explore/mlx) (`ml-explore`), and sibling bare-metal Metal 4.1 engine research by Doug Leonard ([`@dleonard00`](https://github.com/dleonard00): `sabi-noema-metal`, `qwen4-metal`, `mimo-flash-metal`, `nemochonk-metal`, `deepseek-v41-metal`).
- **Prompt-Lookup Decoding:** Inspired by [`prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding) by Apoorv Saxena ([`@apoorvumang`](https://github.com/apoorvumang)).
- **Zero-Extra-Memory GPU Batched Top-K Sampling:** Inspired by [`oMLX` PR #6203](https://github.com/jundot/omlx/pull/6203) by [`bleugreen`](https://github.com/bleugreen) and [`jundot`](https://github.com/jundot).
- **Optimization & Architectural Methodology:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) by [`sybil-solutions`](https://github.com/sybil-solutions) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) by [`DannyMac180`](https://github.com/DannyMac180) ([Attention Heads](https://www.attentionheads.ai/move-37)).
- **DFlash Block-Diffusion Speculative Decoding:** [`z-lab/Qwen3.5-9B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash) by [`z-lab`](https://github.com/z-lab) ([DFlash](https://github.com/z-lab/dflash)).
- **4-Bit Quantized Target Weights:** [`ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit`](https://huggingface.co/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit) by `ddalcu` & the Xiaomi MiMo team.
- **Foundational Algorithms & Papers:** Lossless speculative sampling ([Leviathan et al., 2023](https://arxiv.org/abs/2211.17192); [Chen et al., 2023](https://arxiv.org/abs/2302.01318)), tree-based speculative verification ([SpecInfer, Miao et al., 2024](https://arxiv.org/abs/2305.09781)), FlashAttention online softmax ([Dao et al., 2022–2024](https://arxiv.org/abs/2307.08691)), Chunked Gated DeltaNet ([Yang et al., 2024](https://arxiv.org/abs/2412.06464)), and Apple MLX affine 4-bit quantization.

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
