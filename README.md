# mimo-9b-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom bare-metal C++20 and Apple Metal 4.1 (Apple's low-level GPU programming interface) inference engine and native HTTP server for **`MiMo-V2.6-Distill-Qwen-9B-4bit`**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the 32-layer dense 9B hybrid model (24 linear Gated DeltaNet layers and 8 full-attention layers in 4-bit Apple MLX quantization) at its full native **262,144-token (256K) context window** with **Qwen-VL 3D M-RoPE multi-image vision**, paired with lossless **DFlash** block-16 speculative decoding, a 4-branch speculative tree verifier, and copy-on-write paged KV prefix caching.

## Performance at a Glance

![MiMo-V2.6-Distill-Qwen-9B Performance Comparison](docs/performance.svg)

All benchmarks were measured end-to-end over the live HTTP server with 100% verified uncorrupted 4-bit MLX weights on a single Apple M5 Ultra Mac Studio (512 GB unified memory) and **0.00 MB swap**:

| Workload | Prior 32K Release | Current 256K + Vision Engine | Retention / Result |
| --- | ---: | ---: | --- |
| **Single-User Decode (T=0.0, paired A/B)** | 386.0 tokens/s | **385.2 tokens/s** *(625.2 peak; 128/128 exact)* | **99.8% retention (0 regression)** |
| **4 Simultaneous Users (T=0.0)** | 688.0 agg tokens/s | **689.7 agg tokens/s** | **100.2%** |
| **16 Simultaneous Users (T=0.0)** | 1,580.4 agg tokens/s | **1,602.2 agg tokens/s** | **101.4%** |
| **64 Simultaneous Users (T=0.0)** | 2,661.3 agg tokens/s | **2,643.3 agg tokens/s** | **99.3%** |
| **4K / 16K Cold Prefill** | 6,756.6 / 8,342.9 tokens/s | **6,667.2 / 8,338.9 tokens/s** | **98.7% / 100.0%** |
| **16K Warm Exact-Repeat Latency** | 0.79 ms | **0.31 ms** *(4K: 0.48 ms)* | **2.5x faster (zero-copy CoW)** |
| **Full Native 256K Context (255.6K Needle)** | 32K limit | **PASS @ 3,185.1 tokens/s prefill** *(15 SSE keepalives)* | **8x context expansion** |
| **Multi-Image Vision (1-img & 10-img)** | Text-only | **10/10 exact image & 7/7 color recall (2.86 s)** | **OpenAI + Anthropic verified** |
| **Cold Start / Memory Footprint** | 2.54 s / 10.14 GiB | **1.76 s / 10.25 GiB cold, 14.58 GiB peak RSS** *(+~8 GiB GPU KV)* | **-31% boot; 0.00 MB swap** |

*Additional verified capabilities on the live HTTP server: **583.5 tokens/s** thinking-mode decode, **1,987.3 tokens/s** verbatim code/file editing (escalating prompt-lookup decoding), structured OpenAI `tool_calls`, `enable_thinking=true/false` toggling, and HTTP `400 context_length_exceeded` guards above 262,144 tokens. Compared to stock `mlx-serve` on the same machine, `mimo-9b-metal` is **1.9x** faster single-user, **3.2x** faster editing, and **2.7x** faster at 64 concurrent users.*

## What This Engine Accomplishes

- **Full Native 262,144-Token (256K) Context Without Memory Bloat:** A lazy, copy-on-write **Paged Full-Attention KV Pool** (256-token pages, 1,048,576-token virtual pool with 0 GiB upfront page faults) expands context 8x from 32K to **262,144** while cutting cold boot time to **1.76 s**. A **255,639-token Needle-in-a-Haystack** test passes with exact recall at **3,185.1 tokens/s** prefill, streaming SSE keepalives every 5 seconds, **10.25 GiB** cold / **14.58 GiB** peak host RSS (+~8 GiB GPU KV), and **0.00 MB swap**.
- **Qwen-VL 3D M-RoPE Multi-Image Vision at Zero Text-Only Cost:** Restores native vision understanding (`image_url` on OpenAI `/v1/chat/completions` and `image` on Anthropic `/v1/messages`) via a vendored, persistent lazy MLX sidecar (`mm_sidecar/`). Text-only workloads never spawn the sidecar (**+0 ms boot, +0 GiB cold RSS, 0% decode overhead**), while multimodal prompts run exact **3D interleaved M-RoPE** prefill (`mrope_section=[11, 11, 10]`) and pass single-image and **10-image** accuracy checks cleanly.
- **Zero Short-Context Regression & Near-Ceiling Concurrency:** Preserves **99.8%** single-user speed (**385.2 tokens/s**, `128/128` exact DFlash parity) and **99.3–101.4%** concurrent throughput across 4 to 64 simultaneous users (**2,643.3 tokens/s** at `c64`), while improving warm 16K repeat latency **2.5x** (`0.31 ms`).
- **Native C++20 Server with Full API Parity:** Compiles Metal 4.1 shaders at runtime (no Xcode required), automatically falls back to the model's built-in Multi-Token Prediction head if DFlash weights are omitted, and serves OpenAI (`/v1/chat/completions`, `/v1/completions`) and Anthropic (`/v1/messages`) streaming and non-streaming APIs with verified tool calling and reasoning controls.

## How We Achieved These Improvements

- **Lazy Paged CoW KV Pool & Q0.64 High-Precision RoPE:** Paging the 8 full-attention layers into 256-token blocks aligns directly with `BK=128/64/8` Metal NAX tiles, allowing full prefix pages to be shared zero-copy across snapshots and live continuations (with two-tier LRU eviction and admission backpressure). Replacing naive FP32 phase arithmetic with Q0.64 constant tables eliminates RoPE drift up to 262,144 tokens (`< 3.7e-7` max error), and 19-bit DFlash context packing prevents ring overflow past 262K.
- **3D Interleaved M-RoPE Prefill + Zero-Overhead Decode Offset:** Multimodal prompts bypass text-only prefix caching and scatter BF16 vision embeddings into a dedicated `fa_qkv_norm_mrope3d_kv_write` prefill kernel driven by exact `[3, seq_len]` 3D positions. Decode stays on the untouched text kernel, applying per-slot `mrope_delta` only when active so lossless DFlash block-16 and 4-branch speculative tree verification work seamlessly after vision prefill.
- **Single-Pass Matrix-Accelerated 4-Bit Kernels & Adaptive 64-User Scheduling:** Bank-conflict-free 128-row Apple M5 half-precision matrix kernels, escalating prompt-lookup decoding (up to 127 tokens/pass), single-chunk 4K prefill with zero-bubble Metal 4 event chaining, and adaptive speculative bypass above 32 simultaneous users keep every workload close to hardware limits.
- **Production Hardening for 256K & Multi-Image Payloads:** A 256 MiB HTTP body limit (with HTTP `413`), strict HTTP `400` context-length validation, bounded C++ and Python tokenizer LRU caches (preventing RAM bloat on 256K prompts), and 5-second SSE keepalives keep long-context and multi-image sessions rock-solid.

## Quality & Accuracy

- **Exact Engine Parity (`mimo9b-test --parity`):** `AR == DFlash` **128/128**, `AR == 8-Gram` **64/64**, `GPU Top-K == CPU Top-K` **64/64** (`max_diff = 0.00000000`).
- **Long-Context, Vision, Tool Calling & Reasoning:** Verified live over HTTP — **255.6K Needle PASS**, **1-image OpenAI & Anthropic PASS**, **10-image OpenAI PASS** (exact 10-image count, 3 photos + 7/7 colors), OpenAI `tool_calls` **PASS**, and `enable_thinking=true/false` **PASS**.
- **gBench Evaluation (`--eval-limit 10`):** Golden Set **14/14 PASS**; Tier 2 (`8/8` text suites) **46.9%** raw → **47.9%** adjusted (`SEAL-Tools` **91.7%**, `GSM8K` **80.0%**, `Multilingual MMLU` **70.0%**).

## Development Methodology

This engine was built and tuned using **AI coding-agent skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow rather than guesswork:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Derives theoretical hardware bandwidth ceilings first, locks exact parity against stock Apple MLX, gates every kernel change with noise-controlled A/B tests, and validates full-context stability over live HTTP.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Prompts structural breakthroughs once incremental tuning plateaus — including 4-branch speculative trees, adaptive 64-user scheduling, zero-copy paged CoW KV sharing, and zero-bubble Metal 4 command-buffer chaining.

## Getting Started

### Hardware Requirements

- **Machine:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU, 991 GB/s memory bandwidth)**.
- **Operating System & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (C++20 and Metal 4.1 runtime compiler), and [`uv`](https://docs.astral.sh/uv/) for isolated Python 3.12+ environments.

### Download Weights

This repository contains engine code only. Download the 4-bit target weights and optional DFlash speculative drafter (if omitted, the engine automatically falls back to the built-in 4-bit Multi-Token Prediction head):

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
# 1. Build the standalone native engine, HTTP server, shared library, and test binary
make -j8

# 2. Create the isolated Python environment for the prompt tokenizer
uv venv .venv
uv pip install -e .

# 3. Optional: Install the lazy MLX vision sidecar environment (only needed for image_url / vision)
(cd mm_sidecar && uv sync)

# 4. Start the background server (default port 8117, default context 262,144)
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

### Quick API Tests

**OpenAI Chat Completions (`/v1/chat/completions` — text & multi-image vision):**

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

**Anthropic Messages (`/v1/messages` — text & base64 image):**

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
