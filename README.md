# mimo-9b-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and OpenAI/Anthropic-compatible HTTP server for **`MiMo-V2.6-Distill-Qwen-9B-4bit`** (32-layer hybrid Gated DeltaNet + Full Attention dense 9B) with lossless **Q4_0 NAX DFlash Block-16** speculative decoding, a **4-Branch Caterpillar Speculative Tree**, **Bayes-Optimal Cost-Aware Verify Pruning**, and **4-Slot GPU-Resident Prefix Caching**.

> **Headline Verified Results (Move 37 Round 10 — Single-Pass `BM=128` Half-NAX + `K=15→127` Escalating PLD + `MAX_CHUNK=4224` Zero-Split Inline Mid-Chunk GDN Checkpoint + `MTL4 waitForEvent` Zero-Bubble CB Chaining + Shared-KV GQA-4 Decode SDPA + Zero-Blit 3D Ragged GDN Commit + Deferred Post-TTFT Exact-Repeat Restore + Parallel `posix_spawn` `TokenizerPool` & 2-Level `\n\n` BPE Prefix LRU, 100% Lossless, 0.00 MB Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R10 Winner, Native `mimo9b-http`, 64 slots, Auto-Detected `Split-K 6/6`, `BK128 M≤128`, `M64_NARROW=2`, `C16/C32=64`, `C64_SPEC=0`, `GEMV M≤8`):** **100% Uncorrupted Native 4-Bit MLX Weights** (`DEBUG top5` `[(18, 23.025), (19, 17.761), (16, 16.276), (760, 16.034), (9764, 15.959)]` vs stock MLX `[(18, 23.000), (19, 17.875), (16, 16.125), (9764, 16.000), (760, 16.000)]` — **5/5 exact top-5 within `0.025` logit!** & **`6/6` exact `prefix120` / `3/6` full-256 exact vs stock MLX**!), **1.90–2.14 s** Zero-Xcode runtime `.metal` ready (4 parallel `posix_spawn` `FD_CLOEXEC` tokenizer workers), **386.9 tok/s** median `c1` (`T=0.0`, **NEW peak 625.2 tok/s (+2.8%!)** `math_dp`, **535.0** `code_fib`, **509.7** `json_api`), **339.9 tok/s** median `c1` (`T=0.6`, peak **489.4**), **583.5 tok/s (+7.2%!)** thinking mode (PASS), **1,987.3 tok/s (+71.8%!)** verbatim 512-tok multi-class `file_edit` (`K=127` PLD, PASS), **689.0 / 998.9 (+3.9% sum!)** `c4` (`T=0.0`) & **623.5 / 925.2** `c4` (`T=0.6`), **1,110.5 (+0.4%) / 1,555.3 (+0.8%)** `c8` (`T=0.0`) & **947.0 / 1,420.3 (+1.3% sum)** `c8` (`T=0.6`), **1,545.0 (+18.3%!) / 2,128.6 (+8.4%!)** `c16` (`T=0.0`, `115.2 ms` `max_ttft`), **2,065.7 (+10.9%!) / 2,448.1 (+7.2%!)** `c32` (`T=0.0`, `194.1 ms` `max_ttft` **-20.2%!**) & **1,956.3 (+5.1%) / 2,391.0 (+6.3%)** `c32` (`T=0.6`), **2,533.1 (+3.6%) / 2,842.6 (+4.4%)** `c64` (`T=0.0`, `372.9 ms` `max_ttft`, raw `2,864.4`) & **2,494.5 (+10.5%!) / 2,790.3 (+9.5%!)** `c64` (`T=0.6`, `371.2 ms` `max_ttft`), **6,643.1 tok/s (+1.9% HTTP / 6,881.1 raw)** 4K cold (`0.617 s` TTFT, **0.48–1.4 ms** warm exact **2×–5.8× faster!**, **18.7 ms** shared-sys / **35.2 ms** single-turn tail-edit!), **6,527.3 tok/s** 8K cold (Needle PASS), **6,441.8 tok/s median (+2.2% HTTP, 6,444.0 peak, 6,538.4 raw)** 16K cold (**3/3 true cold Needle PASS**, **0.48 ms** warm exact, **27.9 ms** shared-sys / **71.1 ms** single-turn tail-edit!), **8.61–8.70 GiB** cold / **8.72 GiB** peak RSS across 64 slots, **128/128** exact `AR==DFlash`, **64/64** `AR==8Gram`, **64/64** `GPU_TopK==CPU_TopK` (`0.00000000` max diff), **0.00 MB** swap, **0** `mimo9b` IOGPU errors.
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R9, 64 slots, Exact MLX Integrity):** `1.86 s` runtime `.metal` ready, `8.62 GiB` peak RSS, `388.2 / 608.0` `c1 T=0`, `358.8` `c1 T=0.6`, `544.2` thinking, `1,156.5` `file_edit`, `693.4 / 961.0` `c4`, `1,105.9 / 1,542.9` `c8`, `1,305.6 / 1,963.2` `c16`, `1,863.4 / 2,283.0` `c32`, `2,445.5 / 2,721.9` `c64 T=0` & `2,257.8 / 2,548.4` `c64 T=0.6`, `6,518.6` 4K (`2.8 ms` exact) / `6,304.1` 16K cold prefill.
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R8, 64 slots, pre-integrity-fix):** `2.18 s` ready, `8.07 GiB` RSS, `327.4 / 486.2` `c1 T=0`, `327.7` `c1 T=0.6`, `393.4` thinking, `629.0 / 903.6` `c4`, `1,023.8 / 1,409.9` `c8`, `1,436.3 / 2,148.0` `c16`, `1,975.2 / 2,340.5` `c32`, `2,446.9 / 2,711.4` `c64`, `6,259.1` 4K / `6,060.4` 16K cold prefill.
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R7, 32 slots):** `1.77 s` cold start (`.metallib`), `8.07 GiB` RSS, `327.1` `c1 T=0`, `1,442.3` `file_edit`, `1,369.0 / 1,779.0` `c16`, `2,045.3 / 2,311.7` `c32`, `6,114.6` 4K / `5,934.5` 16K cold prefill.
> - **Apple M5 Max (128 GiB, 40-core GPU — Move 37 R6, Native `mimo9b-http`, 16 slots, Auto-Detected `Split-K 4/6`, `BK128 M≤16`):** **1.09 s** warm-cache cold start (`1.22 s` wall, **3-way parallel init**), **224.7 tok/s** median `c1` (`T=0.0`, peak **330.1 tok/s**), **752–776 tok/s** verbatim `file_edit` (**+36%–41%** via escalating `K=15→31` 8-gram, **100% bit-exact**), **456–523 tok/s** `c4` agg (`T=0.0`, **3.00×** faster TTFT `63.5–70.0 ms`, **4/4 exact** `c1==c4`; `T=0.6`: **435–507 agg**, **3.03×** TTFT), **544–628 tok/s** `c8` agg (`T=0.6` 256-tok qual: **598.8 agg / 797.3 sum**, **2.8–3.4×** faster TTFT), **707–828 tok/s** `c16` agg (**+57%–84%** over R5, `967 sum_dec`, **11.8–14.3×** faster TTFT `226–274 ms`; `T=0.6`: **725–821 agg**, **12.2–12.8×** faster TTFT), **2,727 tok/s** cooled 4K cold (**3,234 tok/s** 3.6K isolated, **5.1 ms** warm exact), **2,610 tok/s** cooled 16K cold (**3/3 Needle PASS**, **29.1 ms** warm sys), **8.83 GiB** peak RSS (**2× slots = 16**), **0.0 MB** swap.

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

Built from scratch in bare-metal Metal 4.1 (`metal/kernels_mimo9b.metal`, `src/engine.hpp`) and hill-climbed through **Move 37 Rounds 1–10**:

### Key Engineering Breakthroughs
- **Move 37 Round 10 (Single-Pass `BM=128` Half-NAX + `K=15→127` Escalating PLD + `MAX_CHUNK=4224` Zero-Split Inline Mid-Chunk GDN Checkpoint + `MTL4 waitForEvent` Zero-Bubble CB Chaining + Shared-KV GQA-4 Decode SDPA + Zero-Blit 3D Ragged GDN Commit + Deferred Post-TTFT Exact-Repeat Restore + Parallel `posix_spawn` `TokenizerPool` & 2-Level `\n\n` BPE Prefix LRU):**
  - **Single-Pass `BM=128` 1×-Weight-Read Half-NAX + Escalating `K=15→31→63→127` PLD (`B=128` verify, `StreamEvent::toks[128]`):** Instantiates 7 bank-free `BM=128` Half-NAX templates (`gemm_mlx4_bn32_bk128_gu_silu_m128`, `bn32_bk128_direct_m128`, `bn32_bk128_sk_m128`, `bn64_bk64_dir_m128`, `bn16_bk256_m128`, `q4_bn64_bk64_sk_m128`, `draft_lm_hnax_m128`) cutting `B=128` verify `-3.2 ms` (`33.8 → 30.5 ms`) and jumping verbatim 512-tok multi-class `file_edit` **`+71.8%` (`1,156.5 → 1,987.3 tok/s`, PASS)**!
  - **Shared-KV GQA-4 Grouped Decode SDPA (`fa_gqa_decode_grouped_r10/_h16`, 8.000 KiB 4 TGs/core, `-10.8%..-32.8%`) + Zero-Blit 3D Ragged GDN Commit (`var_rows & 8u`, 1 dispatch/layer across up to 64 slots) + `M=33..64` `BN=32 BK=128` Narrow Split-K (`SK=2..4`, 1/3 partials) + Single-Batch `c64` Prefill + 8-Thread Parallel `T>0` Sampling:** Lifts **`c16 T=0.0` `+18.3%` agg / `+8.4%` sum (`1,545.0 / 2,128.6 tok/s`, `115.2 ms` TTFT)**, **`c32 T=0.0` `+10.9%` agg / `+7.2%` sum (`2,065.7 / 2,448.1 tok/s`, `194.1 ms` `max_ttft` `-20.2%`)**, **`c32 T=0.6` `+5.1%` / `+6.3%` (`1,956.3 / 2,391.0`)**, **`c64 T=0.0` `2,533.1 / 2,842.6` (`+4.4%` sum, `99.2%` of raw `2,864.4` GDN DRAM roof)**, and **`c64 T=0.6` `+10.5%` agg / `+9.5%` sum (`2,494.5 / 2,790.3`)**!
  - **`MAX_CHUNK=4224` Single-CB 4K & 4-CB 16K Prefill + 256-TG `gdn_wy_stage2_c32_dv16` Zero-Split Inline Mid-Chunk GDN Checkpoint + `MTL4 waitForEvent` Zero-Bubble CB Chaining + `16.000 KiB` 4-SG FA (`pos≥8192`):** Prefills 4K Needle in **1 single CB** (reading weights 1× instead of 3×) and chains 16K's 4 chunks with zero GPU-CPU bubble using 2× ping-pong `sc_tok_ids`/`slot_ids`/`pos_ids` while saving an inline mid-chunk GDN+FA checkpoint (`n_toks - 128` aligned to 32) at zero extra chunk cost — lifting **4K cold to `6,643.1 tok/s` HTTP (`6,881.1` raw, `0.617 s` TTFT)**, **8K cold to `6,527.3 tok/s`**, **16K cold to `6,441.8` median / `6,444.0` peak (`+2.2%`, `3/3` true cold Needle PASS)**, and slashing single-turn **4K/16K tail-edit warm TTFT to `35.2 ms` / `71.1 ms` (`~10×` faster!)**!
  - **Parallel `posix_spawn` (`FD_CLOEXEC`) `TokenizerPool` + C++ Exact-Body LRU Cache + 2-Level `\n\n` BPE Prefix LRU + Atomic `accept()`→`TokGuard` Burst-Only Grace (`3 ms`, `0.000 ms` `c1` penalty) + Deferred Post-TTFT Exact-Repeat Restore + Zero-Copy Live-Slot Sub-Prefix Matching:** Serves exact-repeat 4K & 16K prompts in **`0.48–1.4 ms` TTFT (`2×–5.8×` faster than R9's `2.8 ms`!)** by folding GPU snapshot restore into the first decode CB and bypassing Python on exact-body hits!
- **Move 37 Round 9 (CRITICAL `first_touch_stripe` Weight-Integrity Fix + Hybrid Pareto Bank-Free `LDS=136/264` NAX + Parallel Boot Pipeline & ARM NEON Q4_0 DFlash + Inline GPU Prefix Save/Restore + Edit-Boundary `>=10`-Gram Bypass PLD + Offset-Mapped LCP Tokenizer):**
  - **CRITICAL Weight-Integrity Fix (`src/arena.hpp`, `src/weights.hpp`, `src/engine.hpp`, `metal/kernels_mimo9b.metal`):** Fixed a critical pre-existing bug where `first_touch_all()` ran `w_arena_->commit_and_first_touch(p_first_touch)` **AFTER** `W_.load()` — writing `0ull` to the first 8 bytes of every 16 KiB page across all 6.87 GiB of loaded 4-bit weights! Now `w_arena_` is GPU-first-touched **BEFORE** `pread` (base weights + incremental DFlash), with per-slab `touched_bytes_` monotonicity guards in `MetalArena` so no page can ever be zeroed twice. Restored exact MLX Control 0 parity from `NaN` to **`5/5` exact top-5 IDs (`23.025` vs `23.000` = `0.025` logit diff)** and **`6/6` exact `prefix120` (`3/6` full 256-tok exact) vs stock MLX** — AND uncorrupted weights dramatically improved DFlash acceptance, jumping live HTTP `c1 T=0.0` median **`+18.6%` (`327.4 → 388.2 tok/s`, peak `608.0 tok/s`)**, `c1 T=0.6` **`+9.5%` (`358.8 tok/s`)**, Thinking **`+38.3%` (`544.2 tok/s`)**, `c4` **`+10.2%` (`693.4 / 961.0`)**, and `c8` **`+8.0%` (`1,105.9 / 1,542.9`)**!
  - **Parallel Boot Pipeline + ARM NEON Vectorized BF16→Q4_0 DFlash Quantization:** Overlaps `kv_arena_` + `s_arena_` allocation and `s_arena_` GPU first-touch behind 14-thread base weight `pread`, and vectorizes DFlash BF16→Q4_0 quantization with ARM64 NEON (`vshll_n_u16`, `vcvtnq_s32_f32`), cutting Zero-Xcode runtime `.metal` server-ready time **`-14.7%` (`2.18 s → 1.86 s`)**!
  - **Hybrid Pareto Bank-Free Prefill NAX (`M >= 96`, `K % 128 == 0`) + `<= 15.1 KiB` 2-TG/Core GDN WY:** Combines **17.0 KiB 2-TG/Core 8-SG Bank-Free `LDS=136` `BM=128 BN=64 BK=128`** (`gemm_mlx4_nax_m128_sb_lds136_8sg`) for ultra-wide projections (`N >= 16384`, `mlp_gu`) with **8.5 KiB 3-TG/Core 4-SG Bank-Free `LDS=136` `BM=128 BN=32 BK=128`** (`gemm_mlx4_nax_m128_n32_bk128_4sg`) for `N < 16384` (`mlp_dn`, `gdn_in/out`, `fa_qkv/o`), plus bank-free padded `<= 15.1 KiB` `gdn_wy_stage1/2_c32` — lifting CLI `M=2048` prefill **`+4.4%` (`6,504 → 6,789 tok/s`)**, live HTTP **4K cold `+4.1%` (`6,259 → 6,518.6 tok/s`, `0.629 s` TTFT)**, and **16K cold `+4.0%` (`6,060 → 6,304.1 tok/s`, `3/3` Needle PASS)**!
  - **Bank-Free `LDS=136/72/264` + Single-`BK=128` NAX + Hoisted DRAM Prefetch across Target Verify & Q4_0 DFlash:** Eliminates threadgroup bank conflicts and halves NAX `op.run` dispatches across `gemm_mlx4_bn32_bk128_sk/direct/gu_silu`, `gemm_mlx4_bn64_bk64_sk/dir`, `gemm_mlx4_bn16_bk256` (`lm_head`), `draft_lm_hnax`, and `gemm_q4_bn32_bk128_sk` / `gemm_q4_bn64_bk64_sk`, cutting `B=16` verify `-2.4%` (`10.32 → 10.07 ms`), `B=32` `-2.6%` (`13.41 → 13.06 ms`), and DFlash draft `-3.0%..-6.5%` (`c1 BS=16: 2.16 → 2.02–2.06 ms`)!
  - **Inline GPU Prefix Restore & Split-Point Save + Edit-Boundary `>=10`-Gram Bypass PLD + Offset-Mapped LCP Tokenizer:** Fuses non-exact prefix restore blits into the first suffix prefill CB and fuses `<|im_end|>` split-point snapshot saves into the chunk CB (zero extra GPU sync round-trips -> **4K warm sys `15.1 ms`**, **16K warm sys `16.9 ms`**), adds `>=10`-gram cooldown-bypass escalation in `step_c1`, and adds an O(L) offset-mapped LCP prefix tokenizer cache in `tokenizer_helper.py`.
- **Move 37 Round 8 (`MAX_SLOTS=64` Full-Lazy `kv_arena_`, 16 KB Double-Buffered 1-Barrier 8-SG BF16 Prefill NAX, `BN64-BK64` `M=33..64` Narrow/LM-Head Decode, Longest-Suffix `16..6`-Gram Escalating `K=15→31→63` PLD, Adaptive Spec-Bypass `c64` & Raw-Request Tokenizer LRU):**
  - **16 KB Double-Buffered 1-Barrier/Iter 8-SG Swizzled BF16 Prefill NAX (`gemm_mlx4_nax_m128_db16_bf16_8sg`, `M≥96`):** Overlaps `k+1` MLX Q4 nibble unpack + BF16 staging in two `8 KB` shared-memory ping-pong banks with NAX `mma` on `k`, cutting barriers in half (`1` barrier/iter) with zero `enc_to_half` overhead — trimming 32L `gate_up` `-2.88 ms` & `down_proj` `-1.07 ms`, lifting CLI 2K prefill `6,377.7 → 6,522.0 tok/s`, HTTP 4K cold `6,114.6 → 6,259.1 tok/s (+2.4%)`, and 16K cold `5,934.5 → 6,060.4 tok/s (+2.1%, 3/3 Needle PASS)`.
  - **Piecewise `M=33..64` `BN64-BK64` Narrow Split-K (`SK=6`) & Direct `lm_head` (`gemm_mlx4_bn64_bk64_dir_m64`):** Cuts 32L `down_proj` `-22.1%` (`3.75 → 2.92 ms`) and `lm_head` `-14.8%` (`2.09 → 1.78 ms`) at `B=64`, trimming full `B=48`/`B=64` forward passes `-4.7%`/`-4.3%` (`17.71 → 16.87 ms` / `18.39 → 17.60 ms`) and unlocking `MIMO9B_C16_MAX_B=64` on M5 Ultra -> **`c16 T=0.0` `1,436.3 agg (+4.9%) / 2,148.0 sum (+20.7%!)`** and **`c16 T=0.6` `1,366.6 (+4.6%) / 1,961.6 (+11.6%!)`**!
  - **Full-Lazy `kv_arena_` + 64-Bit GDN Slot Masks (`MAX_SLOTS=64`) + Move 37 Adaptive Spec-Bypass (`c33..c64`):** Moves all 24L GDN `conv`/`ssm` states and 6L DFlash K/V rings (including prefix pool copies) into lazy demand-faulted `kv_arena_`, cutting eager `s_arena_` from `7.41 GiB` to **`0.78 GiB`** and doubling concurrency to **64 slots** at **`8.07 GiB` peak RSS (`+0.00 GiB` vs R7's 32 slots!)**. For `B_streams > 32`, Adaptive Spec-Bypass skips DFlash ring ingest/draft overhead and runs GPU-TopK-accelerated Batched AR in `B≤64`, hitting **`2,446.9 agg / 2,711.4 sum`** (`T=0.0`) and **`2,424.8 agg / 2,677.1 sum`** (`T=0.6`) — **`~95%` of M5 Ultra's `6.14 GB/step` GDN SSM DRAM physics roof**!
  - **Move 37 Longest-Suffix-Match (`16, 12, 10, 8, 7, 6`-Gram) + Escalating `K=15→31→63` (`B=64`) Lossless PLD:** Matches the longest prompt/history suffix (`16..6` tokens) and escalates verified draft blocks up to `K=63` (`B=64` verify tile, `StreamEvent::toks[64]`), jumping verbatim `file_edit` **`+48.6%` (`1,442.3 → 2,143.2 tok/s`, `64/64` exact)**!
  - **Raw-Request `msg_cache` LRU + Parallel Overlapped Pipeline Init + `taskpolicy -a -t 0 -l 0` + Zero-Xcode `.metal` Freshness Check:** Caches raw JSON chat message arrays before Jinja2 `apply_chat_template` in `tokenizer_helper.py` (**4K warm exact TTFT `3.6 → 2.6 ms`, `-27.8%`**, **16K warm sys `18.0 → 17.1 ms`, `-5.0%`**), parallelizes `108` pipeline creations across 8 threads overlapped with `W_.load`, verifies `.metal` vs `.metallib` `mtime` automatically, and pins P-core QoS via `taskpolicy -a -t 0 -l 0` + `caffeinate -dims -w`.
- **Move 37 Round 7 (`MAX_SLOTS=32` Split Lazy `kv_arena_`, Piecewise `M=1..64` Direct-`m64`/BN64-BK64/GEMV-`M≤8`, 8 KB 8-SG Prefill NAX, Zero-`memset` Cold GDN, Cold-Spike-Proof Bayes Calibration & Zero-Xcode Runtime Metal 4.1 Fallback):**
  - **Piecewise-Optimal `M=1..64` Decode/Verify + DFlash Turbo:** Extends `gemv_mlx4_h_16e_mb` to `M≤8` (`B=8: 9.61 → 8.72 ms`, **-9.3%**), adds **8 KB `BN=64, BK=64` Split-K NAX** for `M=17..32` (`2×` `A` reuse & full 64-wide NAX tile: `B=20: 13.05 → 12.51 ms`, `B=32: 13.82 → 13.38 ms`, DFlash `16×2: 2.53 → 2.39 ms`), and eliminates `M=33..64` `gy=2` fallback & FP32 Split-K partial traffic via **Direct-Write `BN=32, BK=128` + Fused `gemm_mlx4_bn32_bk128_gu_silu_m64`** on wide layers (`B=48: 22.53 → 17.62 ms`, **-21.8%**; `B=64: 23.51 → 18.15 ms`, **-22.8%**!) plus **DFlash Layer-5 `K_pred` row truncation** & `draft_lm_hnax_m64` — lifting `c16` sum **+12.2%..+15.3%** (`1,779.0` / `1,757.2 tok/s`) and unlocking **32-way concurrent `c32` at 2,045.3 agg / 2,311.7 sum tok/s (`T=0.0`) & 1,957.3 agg / 2,261.2 sum tok/s (`T=0.6`)**!
  - **`MAX_SLOTS=32` on Split Lazy `kv_arena_` + Zero-`memset` Cold GDN:** Moves all 32 slots' `kv_fa_k/v` + prefix snapshots (`36.0 GiB` virtual) into a lazy `kv_arena_` (zero upfront GPU page-touch!) while keeping `gdn_ssm` dual-die striped in `s_arena_`, dropping peak RSS **-0.77 GiB** (`8.84 → 8.07 GiB`) despite **2× slots** and cutting cold start to **1.77 s** (`-10.2%`). Passes `zero_init_gdn` directly into `gdn_conv*`, `gdn_rec*`, and `gdn_wy_stage2_c32` to eliminate `48 MB/slot` (`1.54 GiB` on `c32`) single-threaded CPU `memset` (`c16` `max_ttft` **-12.0%** to `127.7 ms`, `c32` `max_ttft` `234.7–241.5 ms`).
  - **8 KB Single-Buffered 8-SG BF16 Prefill NAX (`gemm_mlx4_nax_m128_sb8`) + Smart Split-Point Prefill:** Halves `smW` (`16 → 8 KB`, `4 TGs/core = 32 SGs/core`) and removes redundant tail double-splits in `slot_prefill` + trims pre-TTFT DFlash prefill window to 256 tokens (100% lossless), pushing `M=2048` prefill to **6,371.2 tok/s** C++ and live HTTP 4K/16K cold prefill to **6,114.6 (+3.5%) / 5,934.5 (+1.4%) tok/s** (`3/3` 16K Needle PASS).
  - **Cold-Spike-Proof Bayes Calibration + Hardening + Zero-Xcode Runtime Fallback:** Adds 1-sample warm-up skip + `[0.30, 1.35]` scale clamp & `0.30` `cal_ema` floor, `NSActivityUserInitiated | NSActivityLatencyCritical` in `metal_bridge.mm`, companion `caffeinate -dims -w` in `start.sh`, and automatic `newLibraryWithSource:` Metal 4.1 runtime fallback when `build/mimo9b.metallib` is absent (CommandLineTools-only Macs).
- **Move 37 Round 6 (`MAX_SLOTS=16` Continuous Batching, `slot_prefill_batch`, Zero-Penalty `inflight_tok` Coalescing, 3-Way Parallel Cold Start, Escalating `K=15→31` 8-Gram & GQA-4 `BK=128` 2-Barrier NAX Flash Attention):**
  - **Multi-Slot Batched Short-Prompt Prefill (`slot_prefill_batch`) + Zero-Penalty `inflight_tok` Burst Coalescing + `MAX_SLOTS=16`:** Packs up to 16 simultaneous cold short prompts (`plen ≤ 256`, `sum ≤ 2048`) through all 32 layers in ONE single Metal command buffer (widening `GdnParams::stream_off/cnt` to `[16]` and chunking batched DFlash tap ingest in 256-row slices with 0 extra scratch RAM, while skipping unused `kv_mtp_k/v` when DFlash is active!). Slashes `c4`/`c8` TTFT by **2.7–3.4×**, `c16` TTFT by **11.8–14.3×** (`3,229 ms → 226–274 ms`), lifts `c16` aggregate **+57%–86%** (`828 tok/s` cooled `T=0.0`, `821 tok/s` cooled `T=0.6` via NAX-tile-aligned `MIMO9B_C16_MAX_B=32`), and keeps `0.0 ms` penalty on single-stream `c1` (`inflight_tok == 0`) with **4/4 bit-exact `c1 == c4`** and **8.83 GiB** peak RSS!
  - **3-Way Parallel Cold Start:** Splits `BpeDetokenizer::load` and `TokenizerClient::start` into two independent threads concurrent with `Mimo9BEngine::init`, cutting warm-cache startup to **1.09 s** (`1.22 s` wall) even with 16 slots.
  - **Escalating `K=15→31` 8-Gram Prompt-Lookup Hybrid (`step_c1(..., max_emit_cap=32)`):** Doubles draft streak length from `12` to `31` tokens on sustained verbatim matches (`acc ≥ 10`), boosting `file_edit` throughput **+36%–41%** (`551.9 → 752.0–776.1 tok/s`) with **100% bit-exact `AR == 8-Gram` parity**.
  - **4-SG GQA-4 `BK=128` 2-Barrier Direct-Device NAX Flash Attention (`fa_gqa_prefill_nax_gqa32_bk128_2b`) + Zero-Barrier 1-Warp/Head `bfloat4` `gdn_norm_gate` + 8-Row/TG `gdn_precompute_gb`:** Groups 4 Q-heads × 8 query tokens (`32` Q rows) per KV head with disjoint `8 KB FP16 smS + 8 KB BF16 smP` (only 2 barriers per 128-KV-token iteration, 4× K/V reuse, reverse causal wave, `sm_any` skip-rescale), pushing cooled 4K cold prefill to **2,726.8 tok/s** (**3,233.7 tok/s** isolated 3.6K!) and 16K cold prefill to **2,610.2 tok/s** (+5.3%, **3/3 Needle PASS**).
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

| Metric | M5 Max Control 0 (`mlx-vlm`) | M5 Max Move 37 R6 (`16` slots) | M5 Ultra Move 37 R9 (`64` slots, Exact MLX) | **M5 Ultra Move 37 R10 (`64` slots, Exact MLX)** |
| --- | ---: | ---: | ---: | ---: |
| **MLX Control 0 Logit / Greedy Parity** | Ground Truth | — | `5/5` top-5 (`0.025` diff) & `6/6` `prefix120` (`3/6` full-256) | **`5/5` exact top-5 (`0.025` diff) & `6/6` `prefix120` (`3/6` full-256)** |
| **Cold Start (Zero-Xcode `.metal`)** | 1.41 s (load only) | 1.09 s (`1.22 s` wall) | 1.86 s runtime `.metal` (`2.31 s` `start.sh`) | **1.90–2.14 s runtime `.metal` (4× `posix_spawn` pool)** |
| **Cold / Peak RSS & Swap Delta** | — | 8.83 GiB / 0.0 MB | 8.62 GiB / 0.0 MB | **8.61–8.70 GiB cold / 8.72 GiB peak / 0.00 MB swap** |
| **`c1` `T=0.0` Median / Peak Decode** | 102.7 tok/s | 224.7 / 330.1 tok/s | 388.2 / 608.0 tok/s | **386.9 / 625.2 tok/s (`+2.8%` peak `math_dp`!)** |
| **Verbatim 512-tok `file_edit` (PLD)** | — | 752.0–776.1 tok/s | 1,156.5 tok/s (`K=63`, PASS) | **1,987.3 tok/s (`+71.8%`!, `K=127` PLD, PASS)** |
| **`c1` `T=0.6` Median / Peak Decode** | — | 181.3 / 304.5 tok/s | 358.8 / 510.2 tok/s | **339.9 / 489.4 tok/s (`0.00000000` GPU Top-K)** |
| **Thinking Mode Decode** | — | 262.4 tok/s (PASS) | 544.2 tok/s (PASS) | **583.5 tok/s (`+7.2%`!, PASS)** |
| **`c4` `T=0.0` Agg E2E / Sum Dec** | — | 410.3–522.6 / 577.0–653.2 | 693.4 / 961.0 tok/s | **689.0 / 998.9 tok/s (`+3.9%` sum!)** |
| **`c4` `T=0.6` Agg E2E / Sum Dec** | — | 375.6–507.4 / 548.8–663.3 | 665.9 / 945.7 tok/s | **623.5 / 925.2 tok/s** |
| **`c8` `T=0.0` Agg E2E / Sum Dec** | — | 588.6–628.4 / 795.9–801.1 | 1,105.9 / 1,542.9 tok/s | **1,110.5 (`+0.4%`) / 1,555.3 (`+0.8%`) tok/s** |
| **`c8` `T=0.6` Agg E2E / Sum Dec** | — | 598.8 / 797.3 tok/s | 961.3 / 1,402.3 tok/s | **947.0 / 1,420.3 (`+1.3%` sum) tok/s** |
| **`c16` `T=0.0` Agg E2E / Sum Dec** | — | 707.2–828.2 / 823.5–967.1 | 1,305.6 / 1,963.2 (`136.2 ms`) | **1,545.0 (`+18.3%`!) / 2,128.6 (`+8.4%`!, `115.2 ms` TTFT)** |
| **`c16` `T=0.6` Agg E2E / Sum Dec** | — | 725.2–820.7 / 822.7–930.3 | 1,265.5 / 1,848.7 (`134.1 ms`) | **1,373.1 (`+8.5%`!) / 1,871.7 (`107.7 ms` TTFT, `-19.7%`!)** |
| **`c32` `T=0.0` Agg E2E / Sum Dec** | — | *(16-slot max)* | 1,863.4 / 2,283.0 (`243.3 ms`) | **2,065.7 (`+10.9%`!) / 2,448.1 (`+7.2%`!, `194.1 ms` TTFT, `-20.2%`!)** |
| **`c32` `T=0.6` Agg E2E / Sum Dec** | — | *(16-slot max)* | 1,862.1 / 2,248.6 (`243.3 ms`) | **1,956.3 (`+5.1%`!) / 2,391.0 (`+6.3%`!, `198.9 ms` TTFT, `-18.2%`!)** |
| **`c64` `T=0.0` Agg E2E / Sum Dec** | — | *(16-slot max)* | 2,445.5 / 2,721.9 (`472.9 ms`) | **2,533.1 (`+3.6%`) / 2,842.6 (`+4.4%`, `372.9 ms` TTFT, raw `2,864.4`)** |
| **`c64` `T=0.6` Agg E2E / Sum Dec** | — | *(16-slot max)* | 2,257.8 / 2,548.4 (`596.4 ms`) | **2,494.5 (`+10.5%`!) / 2,790.3 (`+9.5%`!, `371.2 ms` TTFT, `-37.8%`!)** |
| **4K Cold Prefill (HTTP / Raw CLI)** | 3,814.7 tok/s | 2,726.8 tok/s | 6,518.6 (`0.629 s`) / 6,758 raw | **6,643.1 (`+1.9%`, `0.617 s`) / 6,881.1 raw (Needle PASS)** |
| **4K Warm Exact / Shared-Sys / Tail-Edit** | — | 5.1 ms / 25.5 ms / — | 2.8 ms / 15.1 ms / ~350 ms | **0.48–1.4 ms (`2×–5.8×`!) / 18.7 ms / 35.2 ms (`~10×`!)** |
| **8K Cold Prefill (HTTP)** | — | — | — | **6,527.3 tok/s (`1.320 s`, Needle PASS)** |
| **16K Cold Prefill (3/3 Needle)** | — | 2,610.2 tok/s (3/3) | 6,304.1 tok/s (3/3 PASS) | **6,441.8 med / 6,444.0 peak (`+2.2%`, 6,538.4 raw, 3/3 PASS)** |
| **16K Warm Exact / Shared-Sys / Tail-Edit** | — | — / 29.1 ms / — | — / 16.9 ms / ~320 ms | **0.48 ms / 27.9 ms / 71.1 ms (`~4.5×` single-turn!)** |
| **OpenAI + Anthropic (NS+SSE) & Health** | — | PASS / PASS | PASS (`0` IOGPU errs) | **ALL PASS (`128/128 AR==DFlash`, `0.00 MB` swap, `0` IOGPU errs)** |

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
| `MIMO9B_BK128_MAX_M` | Auto (`64` Ultra, `16` Max) | Max `M` using 8 KB coalesced `BK=128`/`BN=64` Half-NAX |
| `MIMO9B_GEMV_MAX_M` | `8` | Max `M` using zero-spill coalesced 256B-burst Half4 GEMV (`7..8`) |
| `MIMO9B_DF_L5_TRUNC` | `1` | Gather `K_tot` prediction rows before DFlash layer-5 MLP |
| `MIMO9B_SLOTS` | Auto (`64` Ultra, `32` Max) | Concurrent active slots (`1..64`, lazy demand-faulted `kv_arena_`) |
| `MIMO9B_C4_MAX_B` | `16` | Max concurrent verify batch tokens for `c2..c4` |
| `MIMO9B_C16_MAX_B` | Auto (`64` Ultra, `32` Max) | Max concurrent verify batch tokens for `c9..c16` (`32..64`) |
| `MIMO9B_C32_MAX_B` | Auto (`64` Ultra, `32` Max) | Max concurrent verify batch tokens for `c17..c32` (`32..64`; `c33..c64` uses Adaptive Spec-Bypass Batched AR `B≤64`) |
| `MIMO9B_MAX_TREE_BR` | `4` | Caterpillar speculative tree branching factor (`1..4`) |
| `MIMO9B_C4_DRAFT_M16` | `1` | Pack `c4` DFlash draft into single `m16` NAX tile |
| `MIMO9B_DISABLE_DFLASH` | `0` | Set to `1` to force built-in MTP fallback |
| `MIMO9B_USE_PYTHON_SERVER` | `0` | Set to `1` to fall back to legacy Python `server.py` instead of native `build/mimo9b-http` |
| `MIMO9B_GPU_TOPK_MODE` | `hybrid` | Exact GPU Top-K mode (`hybrid`=batch+prefill+AR / lazy NEON `c1`, `all`, `off`) |
| `MIMO9B_NGRAM` | `1` | Enable zero-cost Longest-Suffix (`16..6`-gram) escalating `K=15→31→63→127` (`B=128`) prompt/history lookup hybrid (`T=0.0`) |
| `MIMO9B_TOK_WORKERS` | `4` | Parallel `posix_spawn` (`FD_CLOEXEC`) tokenizer helper workers (`1..16`) + 64-entry C++ exact-body LRU |
| `MIMO9B_C64_SPEC` | `0` | `0`=Adaptive Spec-Bypass Batched AR `64×1` (optimal agg/TTFT); `2`=Batched DFlash `64×2` (`B=128`) |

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

- **Metal 4.1 Barrier-Wave, Bank-Free Shared-Memory NAX & Shared-KV GQA Patterns:** Inspired by community Apple Silicon Metal engineering shared by `@VTX_727` ([X post](https://x.com/VTX_727/status/2129959061118468563)), [Apple MLX](https://github.com/ml-explore/mlx) (`ml-explore`), and sibling bare-metal Metal 4.1 engine research by Doug Leonard ([`@dleonard00`](https://github.com/dleonard00): `sabi-noema-metal` 3D ragged GDN commit & inline mid-chunk checkpoint, `qwen4-metal` 256-TG `dv16` WY GDN & `16.000 KiB` 4-SG NAX FA, `mimo-flash-metal` Shared-KV GQA decode SDPA, `nemochonk-metal` parallel `posix_spawn` `TokenizerPool`, `deepseek-v41-metal` `MTL4 waitForEvent` zero-bubble CB chaining & deferred post-TTFT restore).
- **Prompt Lookup Decoding (PLD) (`16..6`-Gram Escalating `K=15→31→63→127` Hybrid & Edit-Boundary `>=10`-Gram Cooldown Bypass):** Inspired by [`prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding) by Apoorv Saxena ([`@apoorvumang`](https://github.com/apoorvumang)).
- **Zero-RSS GPU Batched Top-K Sampling (`topk_f32_stage1`/`stage2`):** Inspired by [`oMLX` PR `#6203`](https://github.com/jundot/omlx/pull/6203) by [`bleugreen`](https://github.com/bleugreen) and [`jundot`](https://github.com/jundot).
- **Optimization & Architectural Methodology:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) by [`sybil-solutions`](https://github.com/sybil-solutions) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) by [`DannyMac180`](https://github.com/DannyMac180) ([Attention Heads](https://www.attentionheads.ai/move-37)).
- **DFlash Block Diffusion Speculative Decoding:** [`z-lab/Qwen3.5-9B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash) by [`z-lab`](https://github.com/z-lab) ([DFlash](https://github.com/z-lab/dflash)).
- **4-Bit Quantized Target Weights:** [`ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit`](https://huggingface.co/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit) by `ddalcu` & Xiaomi MiMo team.
- **Foundational Algorithms & Papers:** Lossless speculative sampling ([Leviathan et al., 2023](https://arxiv.org/abs/2211.17192); [Chen et al., 2023](https://arxiv.org/abs/2302.01318)), tree-based speculative verification ([SpecInfer, Miao et al., 2024](https://arxiv.org/abs/2305.09781)), FlashAttention online softmax ([Dao et al., 2022–2024](https://arxiv.org/abs/2307.08691)), Chunked WY Gated DeltaNet ([Yang et al., 2024](https://arxiv.org/abs/2412.06464)), and Apple MLX affine 4-bit quantization (`g64`).

---

## License

MIT License — see [LICENSE](LICENSE).
