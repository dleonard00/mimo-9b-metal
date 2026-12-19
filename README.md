# mimo-9b-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and OpenAI/Anthropic-compatible HTTP server for **`MiMo-V2.6-Distill-Qwen-9B-4bit`** (32-layer hybrid Gated DeltaNet + Full Attention dense 9B) with lossless **Q4_0 NAX DFlash Block-16** speculative decoding, a **4-Branch Caterpillar Speculative Tree**, **Bayes-Optimal Cost-Aware Verify Pruning**, and **4-Slot GPU-Resident Prefix Caching**.

> **Headline Verified Results (Move 37 Round 5 Native C++20 Server + `c8` Batching + Hybrid GPU Top-K, 100% Lossless, 0.0 MB Swap, 8.45 GiB RSS):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R5, Native `mimo9b-http`, 8 slots, Auto-Detected `Split-K 6/6`, `BK128 M≤32`):** **314.5 tok/s** median `c1` (`T=0.0`, peak **481.1 tok/s**), **325.4 tok/s** median `c1` (`T=0.6`, **+5.8%** vs R4, peak **476.1 tok/s**), **435.3 tok/s** thinking mode, **673.0 tok/s** `c4` agg E2E (**+5.1%**) / **900.2 tok/s** sum decode (**+6.9%**; `T=0.6`: **583.1 agg / 897.6 sum**, **+12.4%**), **995.3 tok/s** `c8` agg E2E / **1,343.8 tok/s** sum decode (`T=0.6`: **913.1 agg / 1,329.7 sum**), **5,868.8 tok/s** 4K cold prefill (**2.6 ms** warm exact — **3.04x** faster! / **16.4 ms** warm sys TTFT — **-26.1%**), **5,567.6 tok/s** 16K cold prefill (**3/3 Needle PASS**, **18.4 ms** warm sys TTFT — **2.50x** faster!), **8.45 GiB** peak RSS (even with **2x slots = 8**), **0.0 MB** swap.
> - **Apple M5 Max (128 GiB, 40-core GPU — Move 37 R5, Native `mimo9b-http`, Auto-Detected `Split-K 4/6`, `BK128 M≤16`):** **224.3 tok/s** median `c1` (`T=0.0`, peak **330.5 tok/s** — **2.18x–3.22x** `mlx-vlm` Control 0!), **207.5 tok/s** `c1` (`T=0.6`, peak **307.8 tok/s**), **294.0 tok/s** thinking mode, **400.1 tok/s** `c4` agg E2E (**574.2 tok/s** sum decode; `T=0.6`: **372.8 agg / 553.5 sum**), **571.7 tok/s** `c8` agg E2E (**739.6 tok/s** sum decode; `T=0.6`: **549.9 agg / 755.5 sum**), **2,690 tok/s** 4K cold prefill (**3.4 ms** warm exact — **4.06x** faster! / **25.2 ms** warm sys TTFT), **2,728 tok/s** cooled 16K cold prefill (**3/3 Needle PASS**, **28.7 ms** warm sys TTFT — **1.66x** faster!), **1.40–1.97 s** cold start, **8.45 GiB** peak RSS (even with **2x slots = 8**), **0.0 MB** swap.

---

## 1. Target Hardware & Requirements

This engine targets Apple Silicon Macs with Metal 4.1 Neural Accelerator Extensions (MPP NAX):

- **Single Apple M5 Ultra Mac Studio (512 GiB unified memory, 80-core GPU, ~991 GB/s DRAM BW)** — `start.sh` auto-detects `>=60` GPU cores via `ioreg` and enables `MIMO9B_SPLITK_WIDE=6`, `MIMO9B_SPLITK_NARROW=6`, `MIMO9B_BK128_MAX_M=32`.
- **Single Apple M5 Max MacBook Pro (128 GiB unified memory, 40-core GPU, ~494 GB/s DRAM BW)** — auto-selects `SPLITK_WIDE=4`, `SPLITK_NARROW=6`, `BK128_MAX_M=16` and runs inside **8.52 GiB** peak RSS with 0.0 MB swap.
- **OS & Toolchain:** macOS 26.2+ / 27+, Xcode Command Line Tools (`clang++` with C++20, Metal 4.1 compiler), and [`uv`](https://docs.astral.sh/uv/) for an isolated Python 3.12+ `.venv`.

---

## 2. Intended Model Weights

This repository contains **engine code only** (no model weights). Download the 4-bit target model and optional Qwen3.5-9B DFlash drafter from Hugging Face using the `hf` CLI:

| Role | Hugging Face Repository | Footprint |
| --- | --- | --- |
| **Target Model** | [`ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit`](https://huggingface.co/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit) | ~5.5 GiB weights / ~8.5 GiB total RSS (32 layers: hybrid GDN + Full Attn, MLX affine Q4 g64) |
| **Speculative Drafter** | [`z-lab/Qwen3.5-9B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash) | ~0.72 GiB runtime (quantized on load to Q4_0 NAX Block-16) |

```bash
# Install Hugging Face CLI if needed: brew install huggingface-cli (or uv tool install huggingface_hub)
hf download ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit \
  --local-dir "$HOME/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit"

hf download z-lab/Qwen3.5-9B-DFlash \
  --local-dir "$HOME/models/z-lab/Qwen3.5-9B-DFlash"
```

If `--draft-dir` / `DRAFT_DIR` is omitted or absent, the engine automatically falls back to the target model's built-in 4-bit Multi-Token Prediction (MTP) head.

---

## 3. What Changes Were Made & Metrics Optimized

Built from scratch in bare-metal Metal 4.1 (`metal/kernels_mimo9b.metal`, `src/engine.hpp`) and hill-climbed through **Move 37 Rounds 1, 2, 3, and 4**:

### Key Engineering Breakthroughs
- **Move 37 Round 5 (Native C++20 `mimo9b-http`, `c8` Continuous Batching, Hybrid Zero-RSS GPU Batched Top-K, Simpson Collision Index, `225x` Turn-Boundary Tokenizer Cache & Ultra-Strict 8-Gram Hybrid):**
  - Replaced Python `server.py` on the hot path with a native C++20 HTTP/1.1 keep-alive + SSE server (`src/http_server.cpp` + `src/bpe_detok.hpp` + prompt-only `tokenizer_helper.py` sidecar, with `MIMO9B_USE_PYTHON_SERVER=1` fallback), cutting cold start to **1.40–1.97 s** and RSS to **8.45 GiB** while doubling `MAX_SLOTS` from `4` to **`8`** (`c8`: **571.7 tok/s** `agg_e2e` / **739.6 tok/s** `sum_dec` at `T=0.0`, **549.9 / 755.5 tok/s** at `T=0.6`).
  - Added **Zero-RSS Exact GPU Batched Top-K (`topk_f32_stage1`/`stage2`, `1 <= K <= 64`, aliasing idle `sc_mlp_gu` -> `0.00 MB` extra RSS)** inspired by [`oMLX` PR `#6203`](https://github.com/jundot/omlx/pull/6203) in **Hybrid Mode** (`MIMO9B_GPU_TOPK_MODE=hybrid`: GPU Top-K on `c4`/`c8` + `slot_prefill` + AR, lazy ARM NEON on `c1`, verified `100%` bit-exact over 128 seeded `T=0.6` tokens!), combined with the **Calibrated Simpson Collision Index (`sqrt(sum q_i^2)`)** for unbiased `T > 0` Bayes depth pruning and `fast::exp2` in FA decode kernels.
  - Added an **Exact `<|im_end|><|im_start|>` Turn-Boundary LRU Tokenizer Cache** (`100%` exact BPE additivity across special tokens -> `0.059 ms` vs `13.29 ms` 16K warm tokenization), slashing **4K warm exact TTFT `4.06x` (`13.8 ms -> 3.4 ms`)** and **16K warm sys TTFT `1.66x` (`47.7 ms -> 28.7 ms`)**, plus an **Ultra-Strict Escalating 8-Gram Prompt/History Hybrid** (`MIMO9B_NGRAM=1`, `0.005 ms` draft on `8+`-token copies) and OpenAI `/v1/completions` support.
- **Move 37 Round 1 (Exact LUT Half-NAX Split-K + Q4_0 DFlash + Bayes-Optimal Verify Pruner):**
  - Replaced BF16 NAX with **exact `U4_PAIR_H` / `Q4_PAIR_H` Half-NAX + Split-K** (`sk=8` `down_proj`, `sk=4` `o/out_proj`, `sk=2` wide) and fused `rms_norm_h16`, `silu_h16`, `gdn_ng_h16`, `fa_dec_h16`, plus compute `copy_bf16_vec` (zero blit-encoder switches).
  - Quantized `z-lab/Qwen3.5-9B-DFlash` on load to **Q4_0 (0.72 GiB)** with `DF_PRUNE_V=98304` pruned draft `lm_head`, and introduced the **Bayes-Optimal Cost-Aware Verify Length Pruner** (`argmax_b E_emit(b) / T_step[b]`) — jumping from 102.7 tok/s (`mlx-vlm`) to 191.0 tok/s on M5 Max.
- **Move 37 Round 2 (Parallel-L FIR, 4-dv GDN, GPU Prefix Pool, Batched `c4` DFlash & Zero-Spill Half4 GEMV):**
  - Parallel-L FIR `gdn_conv_silu_qk_norm_prefill` (3.93x faster conv) + bit-exact FP32 4-`dv` vectorized `gdn_recurrence_f32_4dv` (1.50x faster recurrence).
  - **4-Slot GPU-Resident Prefix Cache Pool** via single-CB `mm_enc_copy_buf` (`4K` warm exact TTFT **7.2 ms** on M5 Ultra / **13.8 ms** on M5 Max).
  - Batched multi-stream `enc_dflash_ingest_batch` (reads `DF.fc` + 5x KV once across all 4 streams), `out_is_half` in `dflash_noncausal_sdpa` (-5 barriers/draft), variable-length `c4` `VarSlotLayout`, and **Zero-Spill 256B-Burst Coalesced Half4 GEMV** (`gemv_mlx4_h_16e_mb`, achieving 568–592 GB/s effective BW for `M=2..6`).
- **Move 37 Round 3 (Coalesced `BK=128` Q4_0 Split-K NAX, Fused `GU+SiLU`, 4-Branch Caterpillar Tree & `m16` `c4` Draft):**
  - **Coalesced `BK=128` Magic-FP16 Q4_0 Split-K NAX** (`8 KB BN=32 BK=128` for QKV/GU, `BN=64 BK=128` for O/DN/FC) + **fused `splitk_reduce_gu_silu_h16`** across all 32 target + 6 DFlash layers (eliminating intermediate `sc_mlp_gu`/`sc_df_gu` round-trips and 38 barriers per forward pass) + 8 KB 128B-burst `BN=16 BK=256` draft `lm_head`.
  - **General 4-Branch Caterpillar Speculative Tree** (`B≤16`, zero extra DFlash pass, 3 register-fork states in GDN, arbitrary 16-node `uint16_t tree_mask` in Flash Attention, overlap-safe GPU DMA `enc_fa_tree_copy`, fork depths `fd ∈ {0..5}`, greedy `p_cal≤0.82` fork guard so high-confidence `T=0` steps keep zero-rollback linear ping-pong while uncertain `T=0` and all `T>0` steps unlock 4-branch trees).
  - Raised `gemv_mlx4_h_16e_mb` threshold to `M≤7` (-1.2 ms at `B=7`) and added `MIMO9B_C4_DRAFT_M16=1` keeping `c4` DFlash `B_tot≤16` inside a single `m16` NAX tile (-1.44 ms/cycle).
- **Move 37 Round 4 (FP16-FMA Coalesced GEMV, Chunked WY NAX GDN, Zero-RSS Split-KV FlashPrefill & Register-Shared GQA-4 DFlash SDPA):**
  - **FP16-FMA + 128-bit `ulong2` X load** in `gemv_mlx4_h_16e_1r` (`-11.6%..-14.3%` on `B=6..8`) + exact measured `save_ver_gdn+taps` `B=1..16` EMA table + self-calibrating `use_tree` EMA + ARM64 NEON zero-max-scan 16-wide `vcgeq_f32` sampling + P-core worker QoS pinning (`c1 T=0` median **`+9.9%`** to **362.9 tok/s**, peak **480.2 tok/s** on M5 Ultra; **224.9 tok/s** med / **326.4** peak on M5 Max).
  - **Ultra-Lean Direct-Tensor Chunked WY NAX GDN (`C=32`, aliases `sc_mlp_gu`, 0 extra RAM)** + **BK=64 double-buffered `uint4` bitwise `m128` prefill** + 2-barrier overlapped `fast::exp2` FA prefill (`4K` **`5,798 tok/s` (+10.1%)** & `16K` **`5,546 tok/s` (+9.7%)** on M5 Ultra).
  - **Zero-RSS Split-KV NAX FlashPrefill** (`fa_gqa_prefill_splitkv_nax` + `reduce_gate`, aliasing `sc_mlp_gu` = 0 extra bytes, `3.41×` faster 4K warm FA & `5.48×` faster 16K warm FA) -> `4K` warm sys TTFT **`22.2 ms`** (`-18.4%`) and `16K` warm sys TTFT **`46.0 ms`** (`63.5×` over cold) on M5 Ultra.
  - **Register-Shared GQA-4 `fast::exp2` DFlash SDPA** (`-31.9%` at `B=16`, `-34.8%` at `B=32`, `0.000000` diff) + fused `ver_gdn_x` in `gdn_conv` (-24 dispatches) + 8 KB `bn32_bk128_sk` for narrow `N<=4096` projections (`c4 T=0` **`640.3 agg` (+10.1%)**, `c4 T=0.6` **`617.8 agg` (+29.4%)** on M5 Ultra!).

### Before / After Verified Benchmark Table

| Metric | M5 Max Control 0 (`mlx-vlm`) | M5 Max Move 37 R5 (`mimo9b-http`, 8 slots) | M5 Ultra Move 37 R4 (Python, 4 slots) | **M5 Ultra Move 37 R5 (`mimo9b-http`, 8 slots)** |
| --- | ---: | ---: | ---: | ---: |
| **Cold Start** | 1.41 s (load only) | **1.40–1.97 s** | 4.29 s | **4.96 s** (`0.72 s` weights, 8 slots) |
| **Peak RSS / Swap Delta** | — | **8.45 GiB / 0.0 MB** | 8.51 GiB / 0.0 MB | **8.45 GiB (-0.06 GiB) / 0.0 MB** |
| **`c1` `T=0.0` Median / Peak Decode** | 102.7 tok/s | **224.3 / 330.5 tok/s** | 362.9 / 480.2 tok/s | **314.5 / 481.1 tok/s** |
| **`c1` `T=0.6` Median / Peak Decode** | — | **207.5 / 307.8 tok/s** | 307.6 / 475.2 tok/s | **325.4 (+5.8%) / 476.1 tok/s** |
| **Thinking Mode Decode** | — | **294.0 tok/s (PASS)** | 442.8 tok/s | **435.3 tok/s (PASS)** |
| **`c4` `T=0.0` Agg E2E / Sum Dec** | — | **400.1 / 574.2 tok/s** | 640.3 / 841.8 tok/s | **673.0 (+5.1%) / 900.2 (+6.9%) tok/s** |
| **`c4` `T=0.6` Agg E2E / Sum Dec** | — | **372.8 / 553.5 tok/s** | 617.8 / 798.4 tok/s | **583.1 / 897.6 (+12.4%) tok/s** |
| **`c8` `T=0.0` Agg E2E / Sum Dec** | — | **571.7 / 739.6 tok/s** | *(4-slot max)* | **995.3 / 1,343.8 tok/s (NEW!)** |
| **`c8` `T=0.6` Agg E2E / Sum Dec** | — | **549.9 / 755.5 tok/s** | *(4-slot max)* | **913.1 / 1,329.7 tok/s (NEW!)** |
| **4K Cold Prefill (Needle)** | 3,814.7 tok/s | **2,690.0 tok/s (PASS)** | 5,797.8 tok/s | **5,868.8 tok/s (+1.2%, PASS)** |
| **4K Warm Exact / System TTFT** | — | **3.4 ms / 25.2 ms** | 7.9 ms / 22.2 ms | **2.6 ms (3.04×) / 16.4 ms (-26.1%)** |
| **16K Cold Prefill (3/3 Needle)** | — | **2,728.0 tok/s (3/3)** | 5,546.2 tok/s | **5,567.6 tok/s (3/3 PASS)** |
| **16K Warm System TTFT** | — | **28.7 ms** | 46.0 ms | **18.4 ms (2.50× faster, 158.9× cold!)** |
| **Anthropic (NS+SSE) & `/v1/completions`** | — | **PASS / PASS** | PASS / — | **PASS / PASS (`ALL_PASS=True`)** |

---

## 4. How We Did It & Skills Used

Every kernel, Split-K partition, and tree-pruning heuristic was derived from roofline physics, isolated microbenchmarks, noise-controlled A/B gating, and live 8-stage HTTP qualification using two open-source agent skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Theoretical B=1 DRAM ceiling computation (109.8 tok/s on M5 Max), Control 0 parity baselines, disciplined A/B experiment ledger, and full-context stability gating.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Step-back architectural reframing that yielded the zero-extra-pass 4-branch Caterpillar speculative tree, fused Split-K `GU+SiLU` reduction across all 38 layers, zero-spill 256B-burst Half4 GEMV, and `m16`-packed `c4` DFlash drafting.

---

## 5. Self-Contained Recreation Prompt

If you prefer to build this engine from scratch on your own Apple Silicon Mac without trusting prewritten source code, paste the prompt below into your coding agent:

```text
Build a bare-metal C++20 + Objective-C++ + Metal 4.1 (MPP NAX) single-Mac inference engine and OpenAI/Anthropic HTTP server from scratch for `ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit` with `z-lab/Qwen3.5-9B-DFlash` speculative decoding on macOS (Apple M5 Max / M5 Ultra).

Follow the `inference-optimisation-skill` (https://github.com/sybil-solutions/inference-optimisation-skill) and `move-37` (https://github.com/DannyMac180/skills/tree/main/move-37) methodology strictly:
1. Measure hardware DRAM bandwidth and FP16/BF16 GEMM TFLOPS first, derive the B=1 AR roofline (~4.50 GB active -> ~109.8 tok/s on M5 Max), and capture a Control 0 baseline against `mlx-vlm` (6 standard prompts at T=0.0, 4K Needle prefill, exact logit top-5 parity).
2. Implement a direct safetensors loader + exact-sized wired `MetalArena` (~8.5 GiB total RSS, 0 MB swap) for the 32-layer hybrid Gated DeltaNet + Full Attention dense Qwen3.5-9B architecture in MLX affine Q4 (g64), plus on-load Q4_0 quantization for the 6-layer Block-16 DFlash drafter (with built-in MTP fallback if DFlash weights are absent).
3. Implement Metal 4.1 kernels (`kernels_mimo9b.metal`):
   - Zero-spill 256B-burst coalesced Half4 GEMV (`gemv_mlx4_h_16e_mb`, M<=7) with FP32 dot accumulation.
   - Coalesced `BK=128` Magic-FP16 Q4_0 Split-K NAX + fused `splitk_reduce_gu_silu_h16` across all 32 target + 6 DFlash layers + 8 KB 128B-burst `BN=16 BK=256` pruned draft `lm_head` (`DF_PRUNE_V=98304`).
   - Parallel-L FIR `gdn_conv_silu_qk_norm_prefill`, bit-exact FP32 4-dv vectorized `gdn_recurrence_f32_4dv`, and 4-slot GPU-resident prefix cache pool via single-CB buffer copy.
   - General 4-Branch Caterpillar Speculative Tree (`B<=16`, zero extra DFlash pass, 3 register-fork states in GDN, arbitrary 16-node `uint16_t tree_mask` in FA, overlap-safe GPU DMA `enc_fa_tree_copy`, fork depths `fd in {0..5}`, greedy `p_cal<=0.82` fork guard) driven by a Bayes-optimal cost-aware DP pruner, plus `m16`-packed batched `c4` DFlash.
   - GPU core-count auto-tuning (`>=60` cores M5 Ultra: `SPLITK_WIDE=6, SPLITK_NARROW=6, BK128_MAX_M=32`; 40-core M5 Max: `2/4/16`).
4. Wrap the C API in FastAPI/Uvicorn (`server.py`) supporting OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` (streaming & non-streaming, thinking blocks), `/health`, and `/stats`.
5. Run noise-controlled A/B experiments logged to a JSONL ledger and qualify the final winner on a live 8-stage HTTP gate (cold start, `c1` T=0.0 & T=0.6, `c4`, 4K & 16K cold/warm prefill + 3/3 Needle, thinking mode, Anthropic parity, 0 MB swap).
```

---

## 6. Build, CLI Flags, Environment Variables & Usage

### Build & Isolated Python Setup (`uv`)

```bash
# 1. Build libmimo9b_metal.dylib and mimo9b-test
make -j8

# 2. Create an isolated Python environment with uv
uv venv .venv
uv pip install -e .
```

### Start, Stop & Check Status

```bash
# Background daemon with auto-tuned Move 37 R3 defaults (default port 8117)
./start.sh start \
  --model-dir "$HOME/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit" \
  --draft-dir "$HOME/models/z-lab/Qwen3.5-9B-DFlash" \
  --port 8117

# Foreground run
./start.sh run --port 8117

# Health / Stop / Restart
./start.sh status
./start.sh stop
./start.sh restart
```

### CLI Flags (`start.sh` & `server.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `0.0.0.0` | HTTP bind host |
| `--port` | `8117` | HTTP bind port |
| `--model-dir` | `$HOME/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit` | Target model weights directory |
| `--draft-dir` / `--dflash-dir` | `$HOME/models/z-lab/Qwen3.5-9B-DFlash` (if present) | Optional DFlash drafter directory (falls back to built-in MTP if empty) |
| `--max-ctx` | `32768` | Maximum context length in tokens |
| `--model-name` | `mimo-v2.6-distill-qwen-9b` | Model ID reported by `/v1/models` |
| `--max-tree-br` (`server.py`) | `4` | Override `MIMO9B_MAX_TREE_BR` Caterpillar tree branching (`1..4`) |
| `--df-prune-v` (`server.py`) | `98304` | Override `MIMO9B_DF_PRUNE_V` draft vocab prune size |
| `--df-c1-bs` (`server.py`) | `16` | Override `MIMO9B_DF_C1_BS` single-stream draft block size (`2..16`) |
| `--df-c4-bs` (`server.py`) | `8` | Override `MIMO9B_DF_C4_BS` concurrent draft block size (`2..16`) |
| `--c4-max-b` (`server.py`) | `16` | Override `MIMO9B_C4_MAX_B` concurrent verify cap (`8..32`) |
| `--disable-dflash` (`server.py`) | off | Disable DFlash and fall back to built-in MTP |

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_DIR` / `MIMO9B_MODEL_DIR` | `$HOME/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit` | Target weights path |
| `DRAFT_DIR` / `MIMO9B_DFLASH_DIR` | `$HOME/models/z-lab/Qwen3.5-9B-DFlash` | DFlash drafter path |
| `HOST` / `MIMO9B_HOST` | `0.0.0.0` | Bind host |
| `PORT` / `MIMO9B_PORT` | `8117` | Bind port |
| `MAX_CTX` / `MIMO9B_MAX_CTX` | `32768` | Max context length |
| `MODEL_NAME` / `MIMO9B_MODEL_NAME` | `mimo-v2.6-distill-qwen-9b` | Served model ID |
| `PYTHON_BIN` / `MIMO9B_PYTHON` | `.venv/bin/python` | Python interpreter path |
| `MIMO9B_DF_OPT` | `1` | Enable Bayes-optimal cost-aware verify pruner |
| `MIMO9B_DF_ALPHA` | `1.0` | Calibration exponent in Bayes DP |
| `MIMO9B_DF_C1_BS` / `MIMO9B_DF_C4_BS` | `16` / `8` | Single-stream and `c4` DFlash draft block sizes |
| `MIMO9B_DF_PRUNE_V` | `98304` | Pruned draft `lm_head` vocabulary size |
| `MIMO9B_SPLITK_WIDE` / `MIMO9B_SPLITK_NARROW` | Auto (`6/6` Ultra, `4/6` Max) | Split-K partitions for wide/narrow Half-NAX layers |
| `MIMO9B_BK128_MAX_M` | Auto (`32` Ultra, `16` Max) | Max `M` using coalesced `BK=128` Q4_0 Split-K NAX |
| `MIMO9B_C4_MAX_B` | `16` | Max concurrent verify batch tokens |
| `MIMO9B_MAX_TREE_BR` | `4` | Caterpillar speculative tree branching factor (`1..4`) |
| `MIMO9B_C4_DRAFT_M16` | `1` | Pack `c4` DFlash draft into single `m16` NAX tile |
| `MIMO9B_DISABLE_DFLASH` | `0` | Set to `1` to force built-in MTP fallback |
| `MIMO9B_USE_PYTHON_SERVER` | `0` | Set to `1` to fall back to legacy Python `server.py` instead of native `build/mimo9b-http` |
| `MIMO9B_GPU_TOPK_MODE` | `hybrid` | Exact GPU Top-K mode (`hybrid`=batch+prefill+AR / lazy NEON `c1`, `all`, `off`) |
| `MIMO9B_NGRAM` | `1` | Enable zero-cost escalating 8-gram prompt/history lookup hybrid (`T=0.0`) |

### API Examples

**OpenAI Chat Completions (Streaming):**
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

**Anthropic Messages API:**
```bash
curl -s http://127.0.0.1:8117/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2.6-distill-qwen-9b",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

---

## Acknowledgements & Credits

- **Zero-RSS GPU Batched Top-K Sampling (`topk_f32_stage1`/`stage2`):** Inspired by [`oMLX` PR `#6203`](https://github.com/jundot/omlx/pull/6203) by [`bleugreen`](https://github.com/bleugreen) and [`jundot`](https://github.com/jundot).
- **DFlash Block Diffusion Speculative Decoding:** [`z-lab/Qwen3.5-9B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash) by `z-lab`.
- **4-Bit Quantized Target Weights:** [`ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit`](https://huggingface.co/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit) by `ddalcu` & Xiaomi MiMo team.
- **Foundational Algorithms & Frameworks:** Lossless speculative sampling (Leviathan et al., 2023; Chen et al., 2023), tree-based speculative verification (SpecInfer, Miao et al., 2024), FlashAttention online softmax (Dao et al., 2022–2024), Chunked WY Gated DeltaNet (Yang et al., 2024), and Apple MLX affine 4-bit quantization (`g64`).

---

## License

MIT License — see [LICENSE](LICENSE).
