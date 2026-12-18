# mimo-9b-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and OpenAI/Anthropic-compatible HTTP server for **`MiMo-V2.6-Distill-Qwen-9B-4bit`** (32-layer hybrid Gated DeltaNet + Full Attention dense 9B) with lossless **Q4_0 NAX DFlash Block-16** speculative decoding, a **4-Branch Caterpillar Speculative Tree**, **Bayes-Optimal Cost-Aware Verify Pruning**, and **4-Slot GPU-Resident Prefix Caching**.

> **Headline Verified Results (Move 37 Round 3 Winner, 100% Lossless Speculative Decoding, 0.0 MB Swap, ~8.5 GiB RSS):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Auto-Detected `Split-K 6/6`, `BK128 M≤32`):** **330.2 tok/s** median `c1` (`T=0.0`, peak **469.2 tok/s**), **318.0 tok/s** `c1` (`T=0.6`), **444.4 tok/s** thinking mode, **581.3 tok/s** `c4` agg E2E (**840.8 tok/s** sum decode), **5,264 tok/s** 4K cold prefill (**7.2 ms** warm exact TTFT), **5,057 tok/s** 16K cold prefill (**3/3 Needle PASS**, **17.5 ms** warm exact TTFT), **1.96 s** cold start, **8.54 GiB** peak RSS.
> - **Apple M5 Max (128 GiB, 40-core GPU — Auto-Detected `Split-K 2/4`, `BK128 M≤16`):** **219.2 tok/s** median `c1` (`T=0.0`, peak **301.4 tok/s** — **2.13x** `mlx-vlm` Control 0 and **2.00x** the 109.8 tok/s B=1 AR DRAM roofline!), **199.2 tok/s** `c1` (`T=0.6`), **302.1 tok/s** thinking mode, **402.3 tok/s** `c4` agg E2E (**549.3 tok/s** sum decode), **2,503 tok/s** 4K cold prefill (**13.8 ms** warm exact TTFT), **2,485 tok/s** 16K cold prefill (**3/3 Needle PASS**), **2.76 s** cold start, **8.52 GiB** peak RSS.

---

## 1. Target Hardware & Requirements

This engine targets Apple Silicon Macs with Metal 4.1 Neural Accelerator Extensions (MPP NAX):

- **Single Apple M5 Ultra Mac Studio (512 GiB unified memory, 80-core GPU, ~991 GB/s DRAM BW)** — `start.sh` auto-detects `>=60` GPU cores via `ioreg` and enables `MIMO9B_SPLITK_WIDE=6`, `MIMO9B_SPLITK_NARROW=6`, `MIMO9B_BK128_MAX_M=32`.
- **Single Apple M5 Max MacBook Pro (128 GiB unified memory, 40-core GPU, ~494 GB/s DRAM BW)** — auto-selects `SPLITK_WIDE=2`, `SPLITK_NARROW=4`, `BK128_MAX_M=16` and runs inside **8.52 GiB** peak RSS with 0.0 MB swap.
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

Built from scratch in bare-metal Metal 4.1 (`metal/kernels_mimo9b.metal`, `src/engine.hpp`) and hill-climbed through **Move 37 Rounds 1, 2, and 3**:

### Key Engineering Breakthroughs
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

### Before / After Verified Benchmark Table

| Metric | M5 Max Control 0 (`mlx-vlm`) | M5 Max Move 37 R3 (`mimo-9b-metal`) | M5 Ultra Move 37 R3 (`mimo-9b-metal`) |
| --- | ---: | ---: | ---: |
| **Cold Start** | 1.41 s (load only) | **2.76 s** (full HTTP) | **1.96 s** (full HTTP) |
| **Peak RSS / Swap Delta** | — | **8.52 GiB / 0.0 MB** | **8.54 GiB / 0.0 MB** |
| **`c1` `T=0.0` Median Decode** | 102.7 tok/s | **219.2 tok/s (2.13x)** | **330.2 tok/s** |
| **`c1` `T=0.0` Peak Decode** | 102.7 tok/s | **301.4 tok/s** | **469.2 tok/s** |
| **`c1` `T=0.6` Median / Peak Decode** | — | **199.2 / 301.6 tok/s** | **318.0 / 455.4 tok/s** |
| **Thinking Mode Decode** | — | **302.1 tok/s (PASS)** | **444.4 tok/s (PASS)** |
| **`c4` `T=0.0` Agg E2E / Sum Dec** | — | **402.3 / 549.3 tok/s** | **581.3 / 840.8 tok/s** |
| **`c4` `T=0.6` Agg E2E / Sum Dec** | — | **383.6 / 506.2 tok/s** | **477.5 / 757.4 tok/s** |
| **4K Cold Prefill (Needle)** | 3,814.7 tok/s | **2,503.1 tok/s (PASS)** | **5,264.0 tok/s (PASS)** |
| **4K Warm Exact / System TTFT** | — | **13.8 ms / 34.2 ms** | **7.2 ms / 27.2 ms** |
| **16K Cold Prefill (3/3 Needle)** | — | **2,485.2 tok/s (3/3)** | **5,057.0 tok/s (3/3)** |
| **16K Warm TTFT** | — | **59.2 ms** (sys) | **17.5 ms** (exact) |
| **Anthropic `/v1/messages` (NS + SSE)** | — | **PASS** | **PASS** |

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
| `MIMO9B_SPLITK_WIDE` / `MIMO9B_SPLITK_NARROW` | Auto (`6/6` Ultra, `2/4` Max) | Split-K partitions for wide/narrow Half-NAX layers |
| `MIMO9B_BK128_MAX_M` | Auto (`32` Ultra, `16` Max) | Max `M` using coalesced `BK=128` Q4_0 Split-K NAX |
| `MIMO9B_C4_MAX_B` | `16` | Max concurrent verify batch tokens |
| `MIMO9B_MAX_TREE_BR` | `4` | Caterpillar speculative tree branching factor (`1..4`) |
| `MIMO9B_C4_DRAFT_M16` | `1` | Pack `c4` DFlash draft into single `m16` NAX tile |
| `MIMO9B_DISABLE_DFLASH` | `0` | Set to `1` to force built-in MTP fallback |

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

## License

MIT License — see [LICENSE](LICENSE).
