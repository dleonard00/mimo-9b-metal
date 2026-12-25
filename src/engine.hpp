#pragma once
#include "arena.hpp"
#include "weights.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mimo9b {

struct SamplingParams {
    float temperature = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    uint64_t rng_state = 0x9E3779B97F4A7C15ull;

    double rand01() {
        uint64_t x = rng_state;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        rng_state = x;
        return (double)((x * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct FilteredDist {
    std::vector<std::pair<int32_t, float>> items;
};

struct SlotMeta {
    uint32_t pos = 0;
    uint32_t mtp_pos = 0;
    uint32_t gdn_buf = 0;
    uint32_t pending_gdn_commit = 0;
    uint32_t pending_gdn_row_off = 0;
    bool     pending_gdn_use_map = false;
    uint32_t pending_gdn_map[4] = {0, 0, 0, 0};
    uint32_t pending_fa_copy_cnt = 0;
    uint32_t pending_fa_src_pos = 0;
    uint32_t pending_fa_dst_pos = 0;
    uint32_t df_len = 0;
    uint32_t df_ctx_start = 0;
    uint32_t pending_df_row_off = 0;
    uint32_t pending_df_pos = 0;
    uint32_t pending_df_cnt = 0;
    bool     pending_df_use_map = false;
    uint32_t pending_df_rows[16] = {};
    uint32_t pending_mtp_cnt = 0;
    int32_t  pending_mtp_toks[8] = {0};
    uint32_t pending_mtp_pos[8] = {0};
    int32_t  last_tok = 0;
    bool     active = false;
    bool     mtp_primed = false;
    // Unbiased Wald-Identity Martingale calibration per slot (zero stopping-time bias!)
    float    cal_num = 1.6f;
    float    cal_den = 1.6f;
    float    cal_ema = 1.0f;
    float    alt_cont_num = 0.9f;
    float    alt_cont_den = 2.0f;
    float    alt_cont_ema = 0.45f;
    SamplingParams sp;
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> history;
    uint32_t ngram_cooldown = 0;
    uint32_t ngram_streak = 0;
    // Move 37 R10: Deferred Post-TTFT Exact-Repeat Restore (folds snap restore into 1st decode CB -> <1.5ms warm TTFT!)
    int32_t  pending_restore_gs = -1;
    uint32_t pending_restore_pos = 0;
    uint32_t pending_restore_df_len = 0;
    uint32_t pending_restore_fa_src_pg = 0xFFFFFFFFu;
    uint32_t pending_restore_fa_dst_pg = 0xFFFFFFFFu;
    uint32_t pending_restore_fa_rem = 0;
    // Paged FA KV & Qwen-VL 3D M-RoPE per-slot state
    int32_t  rope_pos_offset = 0;
    bool     is_multimodal = false;
    uint64_t last_used_tick = 0;
    std::vector<uint32_t> fa_pages;
};

struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    uint32_t pos = 0;
    uint32_t mtp_pos = 0;
    bool     mtp_primed = false;
    uint32_t df_len = 0;
    uint32_t df_ctx_start = 0;
    uint64_t lru_tick = 0;
    int32_t  gpu_slot = -1;
    std::vector<uint32_t> fa_pages; // Refcounted shared full pages + optional private tail page
    uint32_t fa_tail_rem = 0;
    std::vector<uint8_t> mtp_k;
    std::vector<uint8_t> mtp_v;
    std::vector<uint8_t> h_last;
    std::vector<float>   last_logits;
    int32_t              first_argmax = 0;
};

struct KvPageCopy {
    uint32_t src_pg = 0;
    uint32_t dst_pg = 0;
    uint32_t n_tok  = 0;
};

struct SpecStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
};

class Mimo9BEngine {
public:
    static constexpr uint32_t MAX_SLOTS        = 64;
    static constexpr uint32_t MAX_CHUNK        = 4224; // Move 37 R10: 4K cold prefill in 1 CB & 16K in 4 CBs!
    static constexpr uint32_t MAX_VERIFY_B     = 128;  // Move 37 R10: unlocks K=127 PLD + Single-Pass BM=128 while saving 280 MiB RSS!
    static constexpr uint32_t MAX_DF_CAP_ROWS  = 2048; // 256 rows for long prefill, up to 2048 for batched short prefill
    static constexpr uint32_t ARGMAX_BLOCKS    = 256;
    static constexpr size_t   MAX_PREFIX_SNAPS = 4;
    static constexpr uint32_t KV_PAGE_SIZE     = 256u;
    static constexpr uint32_t KV_PAGE_SHIFT    = 8u;
    static constexpr uint32_t KV_PAGE_MASK     = 255u;
    static constexpr uint32_t KV_INVALID_PG    = 0xFFFFFFFFu;

    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> s_arena_;
    std::unique_ptr<MetalArena> kv_arena_; // Split Lazy Paged KV arena (0 GiB upfront page faults!)
    Mimo9BWeights W_;
    uint32_t max_ctx_            = 262144;
    uint32_t max_pages_per_slot_ = 1024;
    uint32_t kv_pool_pages_      = 4096;   // 1,048,576 tokens = 32 GiB virtual lazy (0 GiB cold RSS!)
    std::vector<uint32_t> kv_free_pages_;
    std::vector<uint32_t> kv_page_ref_;
    uint32_t mtp_k_        = 3;
    uint32_t c4_mtp_k_     = 2;
    uint32_t nax_m8_min_   = 5;
    uint32_t draft_v_head_ = 151680;
    uint32_t df_prune_v_   = 98304;
    uint32_t df_c1_bs_     = 16;
    uint32_t df_c4_bs_     = 8;
    float    dflash_tau_   = 0.0f;
    bool     df_opt_       = true;
    float    df_alpha_     = 1.0f;
    bool     use_mtp_      = true;
    bool     use_dflash_   = true;
    bool     use_ngram_    = true;
    int      gpu_topk_mode_ = 1; // 0=off, 1=hybrid (batch+prefill, lazy CPU NEON on c1), 2=all
    bool     use_hnax_     = true;
    uint32_t splitk_wide_  = 4;
    uint32_t splitk_narrow_= 6;
    uint32_t bk128_max_m_  = 64;
    uint32_t c4_max_b_     = 16;
    uint32_t gemv_max_m_   = 8;  // Move 37 R7: M<=8 coalesced Half4 GEMV (-9.6% at B=8!)
    uint32_t df_l5_trunc_  = 1;  // Move 37 R7: Gather K_tot prediction rows before DFlash layer-5 MLP
    uint32_t c16_max_b_    = 64; // Move 37 R10: proven optimal c9..c16 cap (16x4 in B=64 -> 1,545 agg / 2,129 sum!)
    uint32_t c32_max_b_    = 64; // Move 37 R10: proven optimal c17..c32 cap (32x2 in B=64 -> 2,042 agg / 2,454 sum!)
    uint32_t c64_spec_     = 0;  // Move 37 R10: 0=Batched AR 64x1 (wins agg+TTFT), 2=Batched DFlash 64x2!
    int      m64_narrow_mode_ = 2; // Move 37 R10 Winner: 2=bn32_bk128_sk_m64 (sk=2..4, 2x wider BK=128, 1/3 partials!)
    uint32_t max_tree_br_  = 4; // Move 37 R3/R4: General 4-Branch Caterpillar Speculative Tree (1=linear, 2..4=tree!)
    bool     c4_draft_m16_ = true; // Keep c4 DFlash B_tot <= 16 (m16 tile -> -1.44ms/cycle!)
    // Online self-calibrating timing tables (Move 37 R7 curve; auto-scales cleanly with cold-spike guard!)
    float    t_c1_ver_ema[17] = {0.0f, 9.28f, 9.31f, 9.63f, 9.81f, 9.93f, 11.22f, 11.85f, 12.90f,
                                 14.29f, 14.40f, 14.54f, 14.68f, 14.81f, 14.93f, 15.08f, 15.22f};
    bool     t_c1_ver_scaled  = false;
    uint32_t c1_ver_warmup_   = 0;
    float    t_c1_draft_ema   = 3.15f;
    float    t_c1_rb_ema      = 0.48f;
    float    t_b_m16_ema      = 15.22f;
    float    t_b_m32_ema      = 20.10f;
    float    t_b_m64_ema      = 27.50f;
    float    t_b_m128_ema     = 32.50f;
    float    t_b_m256_ema     = 55.00f;
    bool     t_b_ver_scaled   = false;
    uint32_t b_ver_warmup_    = 0;
    float    t_b_draft_ema    = 3.10f;
    int      fa_pf_16k_       = 0; // Move 37 R10: A/B toggle for 16.000 KiB 4-SG FA prefill (MIMO9B_FA_PF_16K=1)

    static inline void ensure_worker_qos() {
        thread_local bool pinned = false;
        if (!pinned) { mm_set_qos_interactive(); pinned = true; }
    }
    struct VarSlotLayout {
        bool     enabled = false;
        uint32_t n_streams = 1;
        uint32_t off[64] = {};
        uint32_t cnt[64] = {};
    };

    SlotMeta slots_[MAX_SLOTS];
    std::vector<PrefixSnapshot> prefix_cache_;
    uint64_t prefix_lru_ = 0;
    uint64_t slot_lru_   = 0;
    SpecStats spec_stats_;
    uint32_t max_ctx() const { return max_ctx_; }
    bool dflash_enabled() const { return use_dflash_ && W_.dflash.loaded; }

    // Pipelines
    MMPipeline* p_first_touch      = nullptr;
    MMPipeline* p_embed_bf16       = nullptr;
    MMPipeline* p_rms_norm         = nullptr;
    MMPipeline* p_gemv_mlx4        = nullptr;
    MMPipeline* p_gemv_mlx4_b1     = nullptr;
    MMPipeline* p_gemm_mlx4_m8     = nullptr;
    MMPipeline* p_gemm_mlx4_m16    = nullptr;
    MMPipeline* p_gemm_mlx4_m32    = nullptr;
    MMPipeline* p_gemm_mlx4_m128   = nullptr;
    MMPipeline* p_gemm_mlx4_m128n128 = nullptr;
    MMPipeline* p_gemv_mlx4_g64_mb = nullptr;
    MMPipeline* p_mlp_gu_b1        = nullptr;
    MMPipeline* p_silu_rows        = nullptr;
    MMPipeline* p_gdn_conv         = nullptr;
    MMPipeline* p_gdn_conv_pf      = nullptr;
    MMPipeline* p_gdn_gb           = nullptr;
    MMPipeline* p_gdn_rec          = nullptr;
    MMPipeline* p_gdn_rec_4dv      = nullptr;
    MMPipeline* p_gdn_wy_s1        = nullptr;
    MMPipeline* p_gdn_wy_s2        = nullptr;
    MMPipeline* p_gdn_wy_s2_dv16   = nullptr;
    MMPipeline* p_gdn_save_x       = nullptr;
    MMPipeline* p_gdn_conv_commit  = nullptr;
    MMPipeline* p_gdn_ng           = nullptr;
    MMPipeline* p_fa_prep          = nullptr;
    MMPipeline* p_fa_prep_mrope3d  = nullptr;
    MMPipeline* p_fa_dec           = nullptr;
    MMPipeline* p_fa_pf_nax        = nullptr;
    MMPipeline* p_fa_pf_gqa32_bk128 = nullptr;
    MMPipeline* p_fa_pf_gqa32_bk128_16k = nullptr;
    MMPipeline* p_fa_dec_grouped        = nullptr;
    MMPipeline* p_fa_dec_grouped_h16    = nullptr;
    MMPipeline* p_fa_pf_sk_nax     = nullptr;
    MMPipeline* p_fa_pf_sk_red     = nullptr;
    MMPipeline* p_mtp_norm_cat     = nullptr;
    MMPipeline* p_q8_mb            = nullptr;
    MMPipeline* p_q8_nax_m8        = nullptr;
    MMPipeline* p_q8_nax_m16       = nullptr;
    MMPipeline* p_q8_nax_m32       = nullptr;
    MMPipeline* p_argmax_s1        = nullptr;
    MMPipeline* p_argmax_s2        = nullptr;
    MMPipeline* p_draft_lm         = nullptr;
    MMPipeline* p_draft_arg2       = nullptr;
    MMPipeline* p_draft_lm_nax_m8  = nullptr;
    MMPipeline* p_draft_lm_nax_m16 = nullptr;
    MMPipeline* p_draft_arg2_batch = nullptr;
    MMPipeline* p_draft_lm_nax_m32 = nullptr;
    MMPipeline* p_topk16_s1        = nullptr;
    MMPipeline* p_topk16_s2        = nullptr;
    MMPipeline* p_df_concat8       = nullptr;
    MMPipeline* p_df_concat8_gather= nullptr;
    MMPipeline* p_df_kv_ingest     = nullptr;
    MMPipeline* p_df_kv_ingest_bat = nullptr;
    MMPipeline* p_df_blk_prep      = nullptr;
    MMPipeline* p_df_sdpa          = nullptr;
    MMPipeline* p_df_sdpa_gqa4     = nullptr;
    MMPipeline* p_df_gather_pred   = nullptr;
    MMPipeline* p_bf16_to_half     = nullptr;
    MMPipeline* p_copy_bf16        = nullptr;
    MMPipeline* p_rms_norm_h16     = nullptr;
    MMPipeline* p_silu_rows_h16    = nullptr;
    MMPipeline* p_gdn_ng_h16       = nullptr;
    MMPipeline* p_fa_dec_h16       = nullptr;
    MMPipeline* p_mlx4_hnax_m8     = nullptr;
    MMPipeline* p_mlx4_hnax_m16    = nullptr;
    MMPipeline* p_mlx4_hnax_m32    = nullptr;
    MMPipeline* p_mlx4_hnax_m64    = nullptr;
    MMPipeline* p_mlx4_hnax_m128   = nullptr;
    MMPipeline* p_mlx4_hnax_sk_m8  = nullptr;
    MMPipeline* p_mlx4_hnax_sk_m16 = nullptr;
    MMPipeline* p_mlx4_hnax_sk_m32 = nullptr;
    MMPipeline* p_gemv_mlx4_h_16e  = nullptr;
    MMPipeline* p_mlx4_bn32_bk128_sk_m8  = nullptr;
    MMPipeline* p_mlx4_bn32_bk128_sk_m16 = nullptr;
    MMPipeline* p_mlx4_bn32_bk128_sk_m32 = nullptr;
    MMPipeline* p_mlx4_bn64_bk128_sk_m8  = nullptr;
    MMPipeline* p_mlx4_bn64_bk128_sk_m16 = nullptr;
    MMPipeline* p_mlx4_bn64_bk128_sk_m32 = nullptr;
    MMPipeline* p_mlx4_bn16_bk256_m8     = nullptr;
    MMPipeline* p_mlx4_bn16_bk256_m16    = nullptr;
    MMPipeline* p_mlx4_bn16_bk256_m32    = nullptr;
    MMPipeline* p_splitk_reduce          = nullptr;
    MMPipeline* p_splitk_reduce_gu_silu  = nullptr;
    MMPipeline* p_draft_lm_hnax_m8  = nullptr;
    MMPipeline* p_draft_lm_hnax_m16 = nullptr;
    MMPipeline* p_draft_lm_hnax_m32 = nullptr;
    MMPipeline* p_q4_mb            = nullptr;
    MMPipeline* p_q4_hnax_m8       = nullptr;
    MMPipeline* p_q4_hnax_m16      = nullptr;
    MMPipeline* p_q4_hnax_m32      = nullptr;
    MMPipeline* p_q4_hnax_m128     = nullptr;
    MMPipeline* p_q4_hnax_sk_m8    = nullptr;
    MMPipeline* p_q4_hnax_sk_m16   = nullptr;
    MMPipeline* p_q4_hnax_sk_m32   = nullptr;
    MMPipeline* p_q4_bn32_sk_m8    = nullptr;
    MMPipeline* p_q4_bn32_sk_m16   = nullptr;
    MMPipeline* p_q4_bn32_sk_m32   = nullptr;
    MMPipeline* p_q4_bn64_sk_m8    = nullptr;
    MMPipeline* p_q4_bn64_sk_m16   = nullptr;
    MMPipeline* p_q4_bn64_sk_m32   = nullptr;
    MMPipeline* p_topk_s1          = nullptr;
    MMPipeline* p_topk_s2          = nullptr;
    // Move 37 R7/R8/R9 winning pipelines
    MMPipeline* p_gemm_mlx4_m128_sb8        = nullptr;
    MMPipeline* p_gemm_mlx4_m128_db16       = nullptr;
    MMPipeline* p_gemm_mlx4_m128_sb_lds136    = nullptr;
    MMPipeline* p_gemm_mlx4_m128_n32_bk128    = nullptr;
    int         pf_mode_                    = 4; // 0=R8 db16, 2=R9 sb_lds136_8sg, 3=R9 n32_bk128_4sg, 4=R9 Hybrid Pareto (default!)
    MMPipeline* p_mlx4_bn16_bk256_m64       = nullptr;
    MMPipeline* p_mlx4_bn64_bk64_dir_m64    = nullptr;
    MMPipeline* p_mlx4_bn32_bk128_dir_m64   = nullptr;
    MMPipeline* p_mlx4_bn32_bk128_sk_m64    = nullptr;
    MMPipeline* p_mlx4_bn32_bk128_gu_m64    = nullptr;
    MMPipeline* p_mlx4_bn64_bk64_sk_m32     = nullptr;
    MMPipeline* p_mlx4_bn64_bk64_sk_m64     = nullptr;
    MMPipeline* p_q4_bn32_sk_m64            = nullptr;
    MMPipeline* p_q4_bn64_bk64_sk_m32       = nullptr;
    MMPipeline* p_q4_bn64_bk64_sk_m64       = nullptr;
    MMPipeline* p_draft_lm_hnax_m64         = nullptr;
    // Move 37 R10: Single-Pass BM=128 Half-NAX pipelines (1x weight read for B=65..128!)
    MMPipeline* p_mlx4_bn16_bk256_m128      = nullptr;
    MMPipeline* p_mlx4_bn32_bk128_dir_m128  = nullptr;
    MMPipeline* p_mlx4_bn32_bk128_gu_m128   = nullptr;
    MMPipeline* p_mlx4_bn64_bk64_dir_m128   = nullptr;
    MMPipeline* p_mlx4_bn32_bk128_sk_m128   = nullptr;
    MMPipeline* p_q4_bn64_bk64_sk_m128      = nullptr;
    MMPipeline* p_draft_lm_hnax_m128        = nullptr;

    // Persistent Paged KV & GDN State
    Slice kv_fa_k[Mimo9BConfig::NUM_FA_LAYERS]; // [kv_pool_pages_, 4, 256, 256] BF16
    Slice kv_fa_v[Mimo9BConfig::NUM_FA_LAYERS]; // [kv_pool_pages_, 4, 256, 256] BF16
    Slice kv_mtp_k, kv_mtp_v;                   // [kv_pool_pages_, 4, 256, 256] BF16 (only when DFlash disabled)
    Slice gdn_conv[Mimo9BConfig::NUM_GDN_LAYERS];
    Slice gdn_ssm[Mimo9BConfig::NUM_GDN_LAYERS];
    Slice slot_h_last[MAX_SLOTS];
    Slice slot_mtp_ref_h[MAX_SLOTS];
    Slice df_k_ring[Mimo9BConfig::DF_LAYERS]; // [MAX_SLOTS, 4096, 8, 128] BF16
    Slice df_v_ring[Mimo9BConfig::DF_LAYERS]; // [MAX_SLOTS, 4096, 8, 128] BF16
    // Move 37 Wave 1: GPU-resident 4-slot Prefix Cache Pool (FA pages shared zero-copy via refcounted kv_fa_k/v!)
    Slice ps_gdn_conv[Mimo9BConfig::NUM_GDN_LAYERS];
    Slice ps_gdn_ssm[Mimo9BConfig::NUM_GDN_LAYERS];
    Slice ps_df_k[Mimo9BConfig::DF_LAYERS];
    Slice ps_df_v[Mimo9BConfig::DF_LAYERS];

    // GDN rollback verification cache
    Slice ver_gdn_x[Mimo9BConfig::NUM_GDN_LAYERS];
    Slice ver_gdn_q[Mimo9BConfig::NUM_GDN_LAYERS];
    Slice ver_gdn_k[Mimo9BConfig::NUM_GDN_LAYERS];
    Slice ver_gdn_v[Mimo9BConfig::NUM_GDN_LAYERS];
    Slice ver_gdn_gb[Mimo9BConfig::NUM_GDN_LAYERS];

    // Scratch buffers
    Slice sc_tok_ids, sc_slot_ids, sc_pos_ids;
    Slice sc_fa_page_table, sc_slot_rope_off, sc_pos_ids_3d;
    Slice sc_h, sc_norm;
    Slice sc_qkvzba, sc_gdn_q, sc_gdn_k, sc_gdn_v, sc_gdn_gb, sc_gdn_y;
    Slice sc_attn_out, sc_fa_q, sc_fa_gate;
    Slice sc_mlp_gu, sc_mlp_act;
    Slice sc_mtp_in2h, sc_mtp_h, sc_mtp_toks;
    Slice sc_mtp_h_in, sc_mtp_ref_h, sc_mtp_ref_toks, sc_mtp_ref_slots, sc_mtp_ref_pos;
    Slice sc_mtp_btoks, sc_mtp_bslots, sc_mtp_bpos;
    Slice sc_logits, sc_blk_val, sc_blk_idx, sc_argmax_out;
    Slice sc_topk_out_val, sc_topk_out_id;
    // DFlash v1 scratch
    Slice sc_df_cap_h[Mimo9BConfig::DF_NUM_TAPS]; // [MAX_CHUNK, 4096] BF16
    Slice sc_df_concat;    // [256, 32768] BF16
    Slice sc_df_ctx_h;     // [256, 4096] BF16
    Slice sc_df_ctx_k;     // [256, 1024] BF16
    Slice sc_df_ctx_v;     // [256, 1024] BF16
    Slice sc_df_toks, sc_df_slots, sc_df_pos, sc_df_ctxlens;
    Slice sc_df_ing_rows, sc_df_ing_slots, sc_df_ing_pos;
    Slice sc_df_x, sc_df_xn, sc_df_qkv, sc_df_q, sc_df_k, sc_df_v, sc_df_ao;
    Slice sc_df_gu, sc_df_act, sc_df_pred_h;
    Slice sc_df_logits, sc_df_topk_pv, sc_df_topk_pi, sc_df_topk_val, sc_df_topk_id;
    Slice sc_x_half, sc_splitk_part;

    ~Mimo9BEngine() { shutdown(); }

    void shutdown() {
        if (!ctx_) return;
        kv_arena_.reset();
        s_arena_.reset();
        w_arena_.reset();
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch); dp(p_embed_bf16); dp(p_rms_norm);
        dp(p_gemv_mlx4); dp(p_gemv_mlx4_b1);
        dp(p_gemm_mlx4_m8); dp(p_gemm_mlx4_m16); dp(p_gemm_mlx4_m32); dp(p_gemm_mlx4_m128); dp(p_gemm_mlx4_m128n128); dp(p_gemv_mlx4_g64_mb);
        dp(p_mlp_gu_b1); dp(p_silu_rows);
        dp(p_gdn_conv); dp(p_gdn_conv_pf); dp(p_gdn_gb); dp(p_gdn_rec); dp(p_gdn_rec_4dv); dp(p_gdn_wy_s1); dp(p_gdn_wy_s2); dp(p_gdn_wy_s2_dv16); dp(p_gdn_save_x); dp(p_gdn_conv_commit); dp(p_gdn_ng);
        dp(p_fa_prep); dp(p_fa_prep_mrope3d); dp(p_fa_dec); dp(p_fa_pf_nax); dp(p_fa_pf_gqa32_bk128); dp(p_fa_pf_gqa32_bk128_16k); dp(p_fa_dec_grouped); dp(p_fa_dec_grouped_h16); dp(p_fa_pf_sk_nax); dp(p_fa_pf_sk_red);
        dp(p_mtp_norm_cat); dp(p_q8_mb); dp(p_q8_nax_m8); dp(p_q8_nax_m16); dp(p_q8_nax_m32);
        dp(p_argmax_s1); dp(p_argmax_s2);
        dp(p_topk_s1); dp(p_topk_s2);
        dp(p_draft_lm); dp(p_draft_arg2); dp(p_draft_lm_nax_m8); dp(p_draft_lm_nax_m16); dp(p_draft_arg2_batch); dp(p_draft_lm_nax_m32);
        dp(p_topk16_s1); dp(p_topk16_s2); dp(p_df_concat8); dp(p_df_concat8_gather);
        dp(p_df_kv_ingest); dp(p_df_kv_ingest_bat); dp(p_df_blk_prep); dp(p_df_sdpa); dp(p_df_sdpa_gqa4); dp(p_df_gather_pred);
        dp(p_bf16_to_half); dp(p_copy_bf16); dp(p_rms_norm_h16); dp(p_silu_rows_h16); dp(p_gdn_ng_h16); dp(p_fa_dec_h16); dp(p_mlx4_hnax_m8); dp(p_mlx4_hnax_m16); dp(p_mlx4_hnax_m32); dp(p_mlx4_hnax_m64); dp(p_mlx4_hnax_m128);
        dp(p_mlx4_hnax_sk_m8); dp(p_mlx4_hnax_sk_m16); dp(p_mlx4_hnax_sk_m32); dp(p_splitk_reduce);
        dp(p_gemv_mlx4_h_16e); dp(p_mlx4_bn32_bk128_sk_m8); dp(p_mlx4_bn32_bk128_sk_m16); dp(p_mlx4_bn32_bk128_sk_m32);
        dp(p_mlx4_bn64_bk128_sk_m8); dp(p_mlx4_bn64_bk128_sk_m16); dp(p_mlx4_bn64_bk128_sk_m32);
        dp(p_mlx4_bn16_bk256_m8); dp(p_mlx4_bn16_bk256_m16); dp(p_mlx4_bn16_bk256_m32);
        dp(p_splitk_reduce_gu_silu);
        dp(p_draft_lm_hnax_m8); dp(p_draft_lm_hnax_m16); dp(p_draft_lm_hnax_m32);
        dp(p_q4_mb); dp(p_q4_hnax_m8); dp(p_q4_hnax_m16); dp(p_q4_hnax_m32); dp(p_q4_hnax_m128);
        dp(p_q4_hnax_sk_m8); dp(p_q4_hnax_sk_m16); dp(p_q4_hnax_sk_m32);
        dp(p_q4_bn32_sk_m8); dp(p_q4_bn32_sk_m16); dp(p_q4_bn32_sk_m32);
        dp(p_q4_bn64_sk_m8); dp(p_q4_bn64_sk_m16); dp(p_q4_bn64_sk_m32);
        dp(p_gemm_mlx4_m128_sb8); dp(p_gemm_mlx4_m128_db16); dp(p_gemm_mlx4_m128_sb_lds136); dp(p_gemm_mlx4_m128_n32_bk128);
        dp(p_mlx4_bn16_bk256_m64); dp(p_mlx4_bn64_bk64_dir_m64);
        dp(p_mlx4_bn32_bk128_dir_m64); dp(p_mlx4_bn32_bk128_sk_m64); dp(p_mlx4_bn32_bk128_gu_m64);
        dp(p_mlx4_bn64_bk64_sk_m32); dp(p_mlx4_bn64_bk64_sk_m64);
        dp(p_q4_bn32_sk_m64); dp(p_q4_bn64_bk64_sk_m32); dp(p_q4_bn64_bk64_sk_m64);
        dp(p_draft_lm_hnax_m64);
        dp(p_mlx4_bn16_bk256_m128); dp(p_mlx4_bn32_bk128_dir_m128); dp(p_mlx4_bn32_bk128_gu_m128);
        dp(p_mlx4_bn64_bk64_dir_m128); dp(p_mlx4_bn32_bk128_sk_m128); dp(p_q4_bn64_bk64_sk_m128);
        dp(p_draft_lm_hnax_m128);
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& shader_path,
              const std::string& dflash_dir = "", uint32_t max_ctx = 262144) {
        mm_set_qos_interactive();
        max_ctx_ = std::max<uint32_t>(1024u, max_ctx);
        max_pages_per_slot_ = (max_ctx_ + KV_PAGE_SIZE - 1u) / KV_PAGE_SIZE;
        uint32_t pool_tokens = 1048576u; // 1M tokens = 4096 pages = 32 GiB virtual lazy (0 GiB cold RSS!)
        if (const char* pt = std::getenv("MIMO9B_KV_POOL_TOKENS")) {
            long long v = std::atoll(pt);
            if (v > 0) pool_tokens = (uint32_t)std::min<long long>(v, 4194304ll);
        }
        uint32_t min_pages = std::max<uint32_t>(2u * max_pages_per_slot_, 512u);
        kv_pool_pages_ = std::max<uint32_t>(min_pages, (pool_tokens + KV_PAGE_SIZE - 1u) / KV_PAGE_SIZE);
        kv_page_ref_.assign(kv_pool_pages_, 0u);
        kv_free_pages_.resize(kv_pool_pages_);
        for (uint32_t i = 0; i < kv_pool_pages_; ++i) kv_free_pages_[i] = kv_pool_pages_ - 1u - i;
        if (const char* env_k = std::getenv("MIMO9B_MTP_K")) {
            int k = std::atoi(env_k);
            if (k <= 0) { use_mtp_ = false; mtp_k_ = 0; }
            else { use_mtp_ = true; mtp_k_ = std::min<uint32_t>((uint32_t)k, 7u); }
        }
        if (const char* cm = std::getenv("MIMO9B_C4_MTP_K")) c4_mtp_k_ = (uint32_t)std::atoi(cm);
        if (const char* e  = std::getenv("MIMO9B_NAX_M8_MIN")) nax_m8_min_ = (uint32_t)std::atoi(e);
        if (const char* dv = std::getenv("MIMO9B_DRAFT_V")) draft_v_head_ = (uint32_t)std::atoi(dv);
        if (const char* pv = std::getenv("MIMO9B_DF_PRUNE_V")) df_prune_v_ = (uint32_t)std::atoi(pv);
        if (const char* dt = std::getenv("MIMO9B_DFLASH_TAU")) { dflash_tau_ = (float)std::atof(dt); if (dflash_tau_ > 0.0f) df_opt_ = false; }
        if (const char* do_ = std::getenv("MIMO9B_DF_OPT")) df_opt_ = (std::atoi(do_) != 0);
        if (const char* da  = std::getenv("MIMO9B_DF_ALPHA")) df_alpha_ = (float)std::atof(da);
        if (const char* b1 = std::getenv("MIMO9B_DF_C1_BS")) df_c1_bs_ = std::min<uint32_t>(16u, std::max<uint32_t>(2u, (uint32_t)std::atoi(b1)));
        if (const char* b4 = std::getenv("MIMO9B_DF_C4_BS")) df_c4_bs_ = std::min<uint32_t>(16u, (uint32_t)std::atoi(b4));
        if (const char* dd = std::getenv("MIMO9B_DISABLE_DFLASH")) { if (std::atoi(dd) != 0) use_dflash_ = false; }
        if (const char* ng = std::getenv("MIMO9B_NGRAM")) { use_ngram_ = (std::atoi(ng) != 0); }
        if (const char* tm = std::getenv("MIMO9B_GPU_TOPK_MODE")) {
            if (std::strcmp(tm, "off") == 0 || std::strcmp(tm, "0") == 0) gpu_topk_mode_ = 0;
            else if (std::strcmp(tm, "all") == 0 || std::strcmp(tm, "2") == 0) gpu_topk_mode_ = 2;
            else gpu_topk_mode_ = 1;
        }
        if (const char* hn = std::getenv("MIMO9B_USE_HNAX")) use_hnax_ = (std::atoi(hn) != 0);
        if (const char* sw = std::getenv("MIMO9B_SPLITK_WIDE")) splitk_wide_ = std::max<uint32_t>(1u, std::min<uint32_t>(8u, (uint32_t)std::atoi(sw)));
        if (const char* sn = std::getenv("MIMO9B_SPLITK_NARROW")) splitk_narrow_ = std::max<uint32_t>(1u, std::min<uint32_t>(8u, (uint32_t)std::atoi(sn)));
        if (const char* bm = std::getenv("MIMO9B_BK128_MAX_M")) bk128_max_m_ = std::max<uint32_t>(8u, std::min<uint32_t>(128u, (uint32_t)std::atoi(bm)));
        if (const char* cb = std::getenv("MIMO9B_C4_MAX_B")) c4_max_b_ = std::max<uint32_t>(8u, std::min<uint32_t>(32u, (uint32_t)std::atoi(cb)));
        if (const char* c16 = std::getenv("MIMO9B_C16_MAX_B")) c16_max_b_ = std::max<uint32_t>(32u, std::min<uint32_t>(256u, (uint32_t)std::atoi(c16)));
        if (const char* c32 = std::getenv("MIMO9B_C32_MAX_B")) c32_max_b_ = std::max<uint32_t>(32u, std::min<uint32_t>(256u, (uint32_t)std::atoi(c32)));
        if (const char* c64s = std::getenv("MIMO9B_C64_SPEC")) c64_spec_ = (uint32_t)std::atoi(c64s);
        if (const char* fa16 = std::getenv("MIMO9B_FA_PF_16K")) fa_pf_16k_ = std::atoi(fa16);
        if (const char* m64n = std::getenv("MIMO9B_M64_NARROW")) m64_narrow_mode_ = std::atoi(m64n);
        if (const char* tb = std::getenv("MIMO9B_MAX_TREE_BR")) max_tree_br_ = std::max<uint32_t>(1u, std::min<uint32_t>(4u, (uint32_t)std::atoi(tb)));
        if (const char* cm16 = std::getenv("MIMO9B_C4_DRAFT_M16")) c4_draft_m16_ = (std::atoi(cm16) != 0);
        if (const char* gm = std::getenv("MIMO9B_GEMV_MAX_M")) gemv_max_m_ = std::min<uint32_t>(8u, (uint32_t)std::atoi(gm));
        if (const char* dlt = std::getenv("MIMO9B_DF_L5_TRUNC")) df_l5_trunc_ = (uint32_t)std::atoi(dlt);
        if (const char* pfm = std::getenv("MIMO9B_PF_MODE")) pf_mode_ = std::atoi(pfm);

        ctx_ = mm_init(shader_path.c_str());
        if (!ctx_) return false;
        at_ = mm_argtable_create(ctx_, 16);
        if (!at_) return false;
        MMDeviceInfo dev_info{};
        mm_get_device_info(ctx_, &dev_info);
        bool is_ultra = (std::strstr(dev_info.device_name, "Ultra") != nullptr);
        p_first_touch = mm_pipeline_create(ctx_, "first_touch_stripe");
        if (!p_first_touch) { fprintf(stderr, "[engine] Failed to create pipeline: first_touch_stripe\n"); return false; }

        // Move 37 R8+R9: 8-thread parallel Metal pipeline creation CONCURRENTLY with W_.load()!
        struct PipeSpec { MMPipeline** dst; const char* name; };
        const PipeSpec pipe_specs[] = {
            {&p_embed_bf16, "embed_gather_bf16"},
            {&p_rms_norm, "rms_norm_bf16"},
            {&p_gemv_mlx4, "gemv_mlx4_mb"},
            {&p_gemv_mlx4_b1, "gemv_mlx4_b1_g64"},
            {&p_gemm_mlx4_m8, "gemm_mlx4_nax_m8"},
            {&p_gemm_mlx4_m16, "gemm_mlx4_nax_m16"},
            {&p_gemm_mlx4_m32, "gemm_mlx4_nax_m32"},
            {&p_gemm_mlx4_m128, "gemm_mlx4_nax_m128"},
            {&p_gemm_mlx4_m128n128, "gemm_mlx4_nax_m128_n128"},
            {&p_gemv_mlx4_g64_mb, "gemv_mlx4_g64_mb"},
            {&p_mlp_gu_b1, "mlp_gate_up_silu_mlx4_b1"},
            {&p_silu_rows, "silu_pair_rows_bf16"},
            {&p_gdn_conv, "gdn_conv_silu_qk_norm"},
            {&p_gdn_conv_pf, "gdn_conv_silu_qk_norm_prefill"},
            {&p_gdn_gb, "gdn_precompute_gb"},
            {&p_gdn_rec, "gdn_recurrence_f32"},
            {&p_gdn_rec_4dv, "gdn_recurrence_f32_4dv"},
            {&p_gdn_wy_s1, "gdn_wy_stage1_c32"},
            {&p_gdn_wy_s2, "gdn_wy_stage2_c32"},
            {&p_gdn_wy_s2_dv16, "gdn_wy_stage2_c32_dv16"},
            {&p_gdn_save_x, "gdn_save_conv_x"},
            {&p_gdn_conv_commit, "gdn_conv_commit_prefix"},
            {&p_gdn_ng, "gdn_norm_gate"},
            {&p_fa_prep, "fa_qkv_norm_rope_kv_write"},
            {&p_fa_prep_mrope3d, "fa_qkv_norm_mrope3d_kv_write"},
            {&p_fa_dec, "fa_gqa_decode_sdpa_gate"},
            {&p_fa_pf_nax, "fa_gqa_prefill_nax_gate"},
            {&p_fa_pf_gqa32_bk128, "fa_gqa_prefill_nax_gqa32_bk128_2b"},
            {&p_fa_pf_gqa32_bk128_16k, "fa_gqa_prefill_nax_gqa32_bk128_16k"},
            {&p_fa_dec_grouped, "fa_gqa_decode_grouped_r10"},
            {&p_fa_dec_grouped_h16, "fa_gqa_decode_grouped_h16_r10"},
            {&p_mlx4_bn16_bk256_m128, "gemm_mlx4_bn16_bk256_m128"},
            {&p_mlx4_bn32_bk128_dir_m128, "gemm_mlx4_bn32_bk128_direct_m128"},
            {&p_mlx4_bn32_bk128_gu_m128, "gemm_mlx4_bn32_bk128_gu_silu_m128"},
            {&p_mlx4_bn64_bk64_dir_m128, "gemm_mlx4_bn64_bk64_dir_m128"},
            {&p_mlx4_bn32_bk128_sk_m128, "gemm_mlx4_bn32_bk128_sk_m128"},
            {&p_q4_bn64_bk64_sk_m128, "gemm_q4_bn64_bk64_sk_m128"},
            {&p_draft_lm_hnax_m128, "draft_lm_hnax_m128"},
            {&p_fa_pf_sk_nax, "fa_gqa_prefill_splitkv_nax"},
            {&p_fa_pf_sk_red, "fa_gqa_prefill_splitkv_reduce_gate"},
            {&p_mtp_norm_cat, "mtp_norm_concat_bf16"},
            {&p_q8_mb, "gemv_q8_mb"},
            {&p_q8_nax_m8, "gemm_q8_nax_m8"},
            {&p_q8_nax_m16, "gemm_q8_nax_m16"},
            {&p_q8_nax_m32, "gemm_q8_nax_m32"},
            {&p_argmax_s1, "argmax_f32_stage1"},
            {&p_argmax_s2, "argmax_f32_stage2"},
            {&p_topk_s1, "topk_f32_stage1"},
            {&p_topk_s2, "topk_f32_stage2"},
            {&p_draft_lm, "draft_lm_head_mlx4_b1"},
            {&p_draft_arg2, "draft_argmax_stage2"},
            {&p_draft_lm_nax_m8, "draft_lm_nax_m8"},
            {&p_draft_lm_nax_m16, "draft_lm_nax_m16"},
            {&p_draft_arg2_batch, "draft_argmax_scatter_batch"},
            {&p_draft_lm_nax_m32, "draft_lm_nax_m32"},
            {&p_topk16_s1, "topk16_f32_stage1"},
            {&p_topk16_s2, "topk16_f32_stage2"},
            {&p_df_concat8, "dflash_concat8_bf16"},
            {&p_df_concat8_gather, "dflash_concat8_gather"},
            {&p_df_kv_ingest, "dflash_kv_ingest_ring"},
            {&p_df_kv_ingest_bat, "dflash_kv_ingest_ring_batch"},
            {&p_df_blk_prep, "dflash_blk_qk_norm_rope"},
            {&p_df_sdpa, "dflash_noncausal_sdpa"},
            {&p_df_sdpa_gqa4, "dflash_noncausal_sdpa_gqa4"},
            {&p_df_gather_pred, "dflash_gather_pred"},
            {&p_bf16_to_half, "bf16_to_half_vec"},
            {&p_copy_bf16, "copy_bf16_vec"},
            {&p_rms_norm_h16, "rms_norm_h16"},
            {&p_silu_rows_h16, "silu_pair_rows_h16"},
            {&p_gdn_ng_h16, "gdn_norm_gate_h16"},
            {&p_fa_dec_h16, "fa_gqa_decode_sdpa_gate_h16"},
            {&p_mlx4_hnax_m8, "gemm_mlx4_hnax_m8"},
            {&p_mlx4_hnax_m16, "gemm_mlx4_hnax_m16"},
            {&p_mlx4_hnax_m32, "gemm_mlx4_hnax_m32"},
            {&p_mlx4_hnax_m64, "gemm_mlx4_hnax_m64"},
            {&p_mlx4_hnax_m128, "gemm_mlx4_hnax_m128"},
            {&p_mlx4_hnax_sk_m8, "gemm_mlx4_hnax_sk_m8"},
            {&p_mlx4_hnax_sk_m16, "gemm_mlx4_hnax_sk_m16"},
            {&p_mlx4_hnax_sk_m32, "gemm_mlx4_hnax_sk_m32"},
            {&p_gemv_mlx4_h_16e, "gemv_mlx4_h_16e_mb"},
            {&p_mlx4_bn32_bk128_sk_m8, "gemm_mlx4_bn32_bk128_sk_m8"},
            {&p_mlx4_bn32_bk128_sk_m16, "gemm_mlx4_bn32_bk128_sk_m16"},
            {&p_mlx4_bn32_bk128_sk_m32, "gemm_mlx4_bn32_bk128_sk_m32"},
            {&p_mlx4_bn64_bk128_sk_m8, "gemm_mlx4_bn64_bk128_sk_m8"},
            {&p_mlx4_bn64_bk128_sk_m16, "gemm_mlx4_bn64_bk128_sk_m16"},
            {&p_mlx4_bn64_bk128_sk_m32, "gemm_mlx4_bn64_bk128_sk_m32"},
            {&p_mlx4_bn16_bk256_m8, "gemm_mlx4_bn16_bk256_m8"},
            {&p_mlx4_bn16_bk256_m16, "gemm_mlx4_bn16_bk256_m16"},
            {&p_mlx4_bn16_bk256_m32, "gemm_mlx4_bn16_bk256_m32"},
            {&p_splitk_reduce, "splitk_reduce_out"},
            {&p_splitk_reduce_gu_silu, "splitk_reduce_gu_silu_h16"},
            {&p_draft_lm_hnax_m8, "draft_lm_hnax_m8"},
            {&p_draft_lm_hnax_m16, "draft_lm_hnax_m16"},
            {&p_draft_lm_hnax_m32, "draft_lm_hnax_m32"},
            {&p_q4_mb, "gemv_q4_mb"},
            {&p_q4_hnax_m8, "gemm_q4_hnax_m8"},
            {&p_q4_hnax_m16, "gemm_q4_hnax_m16"},
            {&p_q4_hnax_m32, "gemm_q4_hnax_m32"},
            {&p_q4_hnax_m128, "gemm_q4_hnax_m128"},
            {&p_q4_hnax_sk_m8, "gemm_q4_hnax_sk_m8"},
            {&p_q4_hnax_sk_m16, "gemm_q4_hnax_sk_m16"},
            {&p_q4_hnax_sk_m32, "gemm_q4_hnax_sk_m32"},
            {&p_q4_bn32_sk_m8, "gemm_q4_bn32_bk128_sk_m8"},
            {&p_q4_bn32_sk_m16, "gemm_q4_bn32_bk128_sk_m16"},
            {&p_q4_bn32_sk_m32, "gemm_q4_bn32_bk128_sk_m32"},
            {&p_q4_bn64_sk_m8, "gemm_q4_bn64_bk128_sk_m8"},
            {&p_q4_bn64_sk_m16, "gemm_q4_bn64_bk128_sk_m16"},
            {&p_q4_bn64_sk_m32, "gemm_q4_bn64_bk128_sk_m32"},
            {&p_gemm_mlx4_m128_sb8, "gemm_mlx4_nax_m128_sb8"},
            {&p_gemm_mlx4_m128_db16, "gemm_mlx4_nax_m128_db16_bf16_8sg"},
            {&p_gemm_mlx4_m128_sb_lds136, "gemm_mlx4_nax_m128_sb_lds136_8sg"},
            {&p_gemm_mlx4_m128_n32_bk128, "gemm_mlx4_nax_m128_n32_bk128_4sg"},
            {&p_mlx4_bn16_bk256_m64, "gemm_mlx4_bn16_bk256_m64"},
            {&p_mlx4_bn64_bk64_dir_m64, "gemm_mlx4_bn64_bk64_dir_m64"},
            {&p_mlx4_bn32_bk128_dir_m64, "gemm_mlx4_bn32_bk128_direct_m64"},
            {&p_mlx4_bn32_bk128_sk_m64, "gemm_mlx4_bn32_bk128_sk_m64"},
            {&p_mlx4_bn32_bk128_gu_m64, "gemm_mlx4_bn32_bk128_gu_silu_m64"},
            {&p_mlx4_bn64_bk64_sk_m32, "gemm_mlx4_bn64_bk64_sk_m32"},
            {&p_mlx4_bn64_bk64_sk_m64, "gemm_mlx4_bn64_bk64_sk_m64"},
            {&p_q4_bn32_sk_m64, "gemm_q4_bn32_bk128_sk_m64"},
            {&p_q4_bn64_bk64_sk_m32, "gemm_q4_bn64_bk64_sk_m32"},
            {&p_q4_bn64_bk64_sk_m64, "gemm_q4_bn64_bk64_sk_m64"},
            {&p_draft_lm_hnax_m64, "draft_lm_hnax_m64"},
        };
        constexpr size_t n_pipes = sizeof(pipe_specs) / sizeof(pipe_specs[0]);
        std::atomic<size_t> p_idx{0};
        std::vector<std::thread> p_threads;
        for (int t = 0; t < 8; ++t) {
            p_threads.emplace_back([&]() {
                while (true) {
                    size_t i = p_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_pipes) break;
                    MMPipeline* p = mm_pipeline_create(ctx_, pipe_specs[i].name);
                    if (!p) fprintf(stderr, "[engine] Failed to create pipeline: %s\n", pipe_specs[i].name);
                    *(pipe_specs[i].dst) = p;
                }
            });
        }

        // Exact Weight arena hint: ~6.87 GiB for 4-bit Dense 9B + BF16 embed + MTP + Q4_0 DFlash
        // Move 37 R9: First-touch w_arena_ BEFORE pread (fixes critical weight-zeroing bug!) AND overlap
        // kv_arena_ + s_arena_ allocation & s_arena_ GPU first-touch behind base weight pread!
        const bool expect_dflash = !dflash_dir.empty();
        uint32_t eager_gdn_slots = 0u;
        if (const char* eg = std::getenv("MIMO9B_EAGER_GDN_SLOTS")) eager_gdn_slots = std::min<uint32_t>(MAX_SLOTS, (uint32_t)std::max(0, std::atoi(eg)));
        auto alloc_and_touch_runtime = [&]() {
            bool alloc_mtp_kv = (!use_dflash_ || !expect_dflash);
            size_t kv_layer_bytes = (size_t)kv_pool_pages_ * Mimo9BConfig::FA_KV_HEADS * KV_PAGE_SIZE * Mimo9BConfig::FA_HEAD_DIM * 2ull;
            size_t gdn_state_est  = 24ull * (2 * MAX_SLOTS + MAX_PREFIX_SNAPS) * 32 * 128 * 128 * 4ull
                                  + 24ull * (2 * MAX_SLOTS + MAX_PREFIX_SNAPS) * 3ull * Mimo9BConfig::GDN_CONV_DIM * 2ull;
            size_t df_ring_est    = expect_dflash
                                  ? ((size_t)(MAX_SLOTS + MAX_PREFIX_SNAPS) * 6ull * 2ull * Mimo9BConfig::DF_RING * Mimo9BConfig::DF_KV_HEADS * Mimo9BConfig::DF_HEAD_DIM * 2ull)
                                  : 0ull;
            size_t kv_est = kv_layer_bytes * (Mimo9BConfig::NUM_FA_LAYERS + (alloc_mtp_kv ? 1 : 0)) * 2ull
                          + gdn_state_est + df_ring_est + (128ull << 20);
            size_t state_est = 1536ull * 1024 * 1024;
            kv_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, kv_est);
            s_arena_  = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, state_est);

            for (uint32_t i = 0; i < Mimo9BConfig::NUM_FA_LAYERS; ++i) {
                kv_fa_k[i] = kv_arena_->alloc(kv_layer_bytes);
                kv_fa_v[i] = kv_arena_->alloc(kv_layer_bytes);
            }
            if (alloc_mtp_kv) {
                kv_mtp_k = kv_arena_->alloc(kv_layer_bytes);
                kv_mtp_v = kv_arena_->alloc(kv_layer_bytes);
            }

            size_t conv_bytes    = (size_t)(2 * MAX_SLOTS) * 3ull * Mimo9BConfig::GDN_CONV_DIM * 2ull;
            size_t ssm_bytes     = (size_t)(2 * MAX_SLOTS) * Mimo9BConfig::GDN_V_HEADS * 128ull * 128ull * 4ull;
            size_t ps_conv_bytes = (size_t)MAX_PREFIX_SNAPS * 3ull * Mimo9BConfig::GDN_CONV_DIM * 2ull;
            size_t ps_ssm_bytes  = (size_t)MAX_PREFIX_SNAPS * Mimo9BConfig::GDN_V_HEADS * 128ull * 128ull * 4ull;
            for (uint32_t i = 0; i < Mimo9BConfig::NUM_GDN_LAYERS; ++i) {
                gdn_conv[i]    = kv_arena_->alloc(conv_bytes);
                gdn_ssm[i]     = kv_arena_->alloc(ssm_bytes);
                ps_gdn_conv[i] = kv_arena_->alloc(ps_conv_bytes);
                ps_gdn_ssm[i]  = kv_arena_->alloc(ps_ssm_bytes);
                ver_gdn_x[i]  = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::GDN_CONV_DIM * 2ull);
                ver_gdn_q[i]  = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::GDN_Q_DIM * 2ull);
                ver_gdn_k[i]  = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::GDN_K_DIM * 2ull);
                ver_gdn_v[i]  = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::GDN_V_DIM * 2ull);
                ver_gdn_gb[i] = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::GDN_V_HEADS * 8ull);
            }
            for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
                slot_h_last[s]    = s_arena_->alloc(Mimo9BConfig::H * 2ull);
                slot_mtp_ref_h[s] = s_arena_->alloc(8ull * Mimo9BConfig::H * 2ull);
            }

            // Scratch allocations (2x ping-pong tok/slot/pos for zero-bubble MTL4 waitForEvent chunk chaining!)
            sc_tok_ids    = s_arena_->alloc(2ull * MAX_CHUNK * 4ull);
            sc_slot_ids   = s_arena_->alloc(2ull * MAX_CHUNK * 4ull);
            sc_pos_ids    = s_arena_->alloc(2ull * MAX_CHUNK * 4ull);
            sc_fa_page_table = s_arena_->alloc((size_t)MAX_SLOTS * max_pages_per_slot_ * 4ull);
            sc_slot_rope_off = s_arena_->alloc((size_t)MAX_SLOTS * 4ull);
            sc_pos_ids_3d    = s_arena_->alloc(3ull * MAX_CHUNK * 4ull);
            sc_h          = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::H * 2ull);
            sc_norm       = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::H * 2ull);
            sc_qkvzba     = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::GDN_IN_ALL_DIM * 2ull);
            sc_gdn_q      = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::GDN_Q_DIM * 2ull);
            sc_gdn_k      = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::GDN_K_DIM * 2ull);
            sc_gdn_v      = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::GDN_V_DIM * 2ull);
            sc_gdn_gb     = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::GDN_V_HEADS * 8ull);
            sc_gdn_y      = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::GDN_V_DIM * 2ull);
            sc_attn_out   = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::FA_O_IN_DIM * 2ull);
            sc_fa_q       = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::FA_O_IN_DIM * 2ull);
            sc_fa_gate    = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::FA_O_IN_DIM * 2ull);
            sc_mlp_gu     = s_arena_->alloc(MAX_CHUNK * (Mimo9BConfig::INTER * 2ull) * 2ull);
            sc_mlp_act    = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::INTER * 2ull);

            if (alloc_mtp_kv) {
                sc_mtp_in2h      = s_arena_->alloc(MAX_CHUNK * (Mimo9BConfig::H * 2ull) * 2ull);
                sc_mtp_h         = s_arena_->alloc(MAX_CHUNK * Mimo9BConfig::H * 2ull);
                sc_mtp_toks      = s_arena_->alloc(MAX_CHUNK * 4ull);
                sc_mtp_h_in      = s_arena_->alloc((size_t)MAX_SLOTS * Mimo9BConfig::H * 2ull);
                sc_mtp_ref_h     = s_arena_->alloc((size_t)MAX_SLOTS * 8ull * Mimo9BConfig::H * 2ull);
                sc_mtp_ref_toks  = s_arena_->alloc((size_t)MAX_SLOTS * 8ull * 4ull);
                sc_mtp_ref_slots = s_arena_->alloc((size_t)MAX_SLOTS * 8ull * 4ull);
                sc_mtp_ref_pos   = s_arena_->alloc((size_t)MAX_SLOTS * 8ull * 4ull);
                sc_mtp_btoks     = s_arena_->alloc((size_t)MAX_SLOTS * 8ull * 4ull);
                sc_mtp_bslots    = s_arena_->alloc((size_t)MAX_SLOTS * 8ull * 4ull);
                sc_mtp_bpos      = s_arena_->alloc((size_t)MAX_SLOTS * 8ull * 4ull);
            }

            sc_logits     = s_arena_->alloc((size_t)MAX_VERIFY_B * Mimo9BConfig::VOCAB_SIZE * 4ull);
            sc_blk_val    = s_arena_->alloc((size_t)MAX_VERIFY_B * ARGMAX_BLOCKS * 4ull);
            sc_blk_idx    = s_arena_->alloc((size_t)MAX_VERIFY_B * ARGMAX_BLOCKS * 4ull);
            sc_argmax_out   = s_arena_->alloc((size_t)MAX_VERIFY_B * 4ull);
            sc_topk_out_val = s_arena_->alloc((size_t)MAX_VERIFY_B * 64ull * 4ull);
            sc_topk_out_id  = s_arena_->alloc((size_t)MAX_VERIFY_B * 64ull * 4ull);

            if (expect_dflash) {
                size_t ring_b    = (size_t)MAX_SLOTS * Mimo9BConfig::DF_RING * Mimo9BConfig::DF_KV_HEADS * Mimo9BConfig::DF_HEAD_DIM * 2ull;
                size_t ps_ring_b = (size_t)MAX_PREFIX_SNAPS * Mimo9BConfig::DF_RING * Mimo9BConfig::DF_KV_HEADS * Mimo9BConfig::DF_HEAD_DIM * 2ull;
                for (uint32_t l = 0; l < Mimo9BConfig::DF_LAYERS; ++l) {
                    df_k_ring[l] = kv_arena_->alloc(ring_b);
                    df_v_ring[l] = kv_arena_->alloc(ring_b);
                    ps_df_k[l]   = kv_arena_->alloc(ps_ring_b);
                    ps_df_v[l]   = kv_arena_->alloc(ps_ring_b);
                }
                for (uint32_t t = 0; t < Mimo9BConfig::DF_NUM_TAPS; ++t)
                    sc_df_cap_h[t] = s_arena_->alloc((size_t)MAX_DF_CAP_ROWS * Mimo9BConfig::H * 2ull);
                sc_df_concat  = s_arena_->alloc(256ull * Mimo9BConfig::DF_NUM_TAPS * Mimo9BConfig::H * 2ull);
                sc_df_ctx_h   = s_arena_->alloc(256ull * Mimo9BConfig::H * 2ull);
                sc_df_ctx_k   = s_arena_->alloc(256ull * Mimo9BConfig::DF_KV_DIM * 2ull);
                sc_df_ctx_v   = s_arena_->alloc(256ull * Mimo9BConfig::DF_KV_DIM * 2ull);
                sc_df_toks    = s_arena_->alloc(MAX_VERIFY_B * 4ull);
                sc_df_slots   = s_arena_->alloc(MAX_VERIFY_B * 4ull);
                sc_df_pos     = s_arena_->alloc(MAX_VERIFY_B * 4ull);
                sc_df_ctxlens = s_arena_->alloc(MAX_VERIFY_B * 4ull);
                sc_df_ing_rows  = s_arena_->alloc((size_t)MAX_DF_CAP_ROWS * 4ull);
                sc_df_ing_slots = s_arena_->alloc((size_t)MAX_DF_CAP_ROWS * 4ull);
                sc_df_ing_pos   = s_arena_->alloc((size_t)MAX_DF_CAP_ROWS * 4ull);
                sc_df_x       = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::H * 2ull);
                sc_df_xn      = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::H * 2ull);
                sc_df_qkv     = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::DF_QKV_DIM * 2ull);
                sc_df_q       = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::DF_Q_DIM * 2ull);
                sc_df_k       = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::DF_KV_DIM * 2ull);
                sc_df_v       = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::DF_KV_DIM * 2ull);
                sc_df_ao      = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::DF_Q_DIM * 2ull);
                sc_df_gu      = s_arena_->alloc(MAX_VERIFY_B * (Mimo9BConfig::DF_INTER * 2ull) * 2ull);
                sc_df_act     = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::DF_INTER * 2ull);
                sc_df_pred_h  = s_arena_->alloc(MAX_VERIFY_B * Mimo9BConfig::H * 2ull);
                uint32_t df_v_alloc = (df_prune_v_ > 0 && df_prune_v_ < Mimo9BConfig::VOCAB_SIZE - 320u)
                                    ? (df_prune_v_ + 320u) : Mimo9BConfig::VOCAB_SIZE;
                sc_df_logits  = s_arena_->alloc((size_t)MAX_VERIFY_B * df_v_alloc * 4ull);
                uint32_t max_tk_chunks = (df_v_alloc + 1023u) / 1024u;
                sc_df_topk_pv  = s_arena_->alloc((size_t)MAX_VERIFY_B * max_tk_chunks * 16ull * 4ull);
                sc_df_topk_pi  = s_arena_->alloc((size_t)MAX_VERIFY_B * max_tk_chunks * 16ull * 4ull);
                sc_df_topk_val = s_arena_->alloc((size_t)MAX_VERIFY_B * 16ull * 4ull);
                sc_df_topk_id  = s_arena_->alloc((size_t)MAX_VERIFY_B * 16ull * 4ull);
            }

            // 16 MiB: exact fit for DFlash fc (256 x 32768 x 2) and MAX_VERIFY_B=128 x 12288 x 2!
            sc_x_half      = s_arena_->alloc(256ull * Mimo9BConfig::DF_NUM_TAPS * Mimo9BConfig::H * 2ull);
            sc_splitk_part = s_arena_->alloc(8ull * 64ull * (Mimo9BConfig::INTER * 2ull) * 4ull);
            // Commit kv_arena_ lazily + GPU first-touch ONLY hot s_arena_ (NEVER re-touch w_arena_!)
            s_arena_->commit_and_first_touch(is_ultra ? p_first_touch : nullptr);
            std::memset(sc_fa_page_table.cpu_ptr, 0, (size_t)MAX_SLOTS * max_pages_per_slot_ * 4ull);
            std::memset(sc_slot_rope_off.cpu_ptr, 0, (size_t)MAX_SLOTS * 4ull);
            if (is_ultra && eager_gdn_slots > 0u) {
                // Elastic Dual-Pool UltraFusion Eager GDN: GPU-stripe ONLY hot slots [0..eager_gdn_slots-1] + pong!
                struct FTParams { uint64_t num_u64; uint32_t start_page, num_pages, num_tgs, _pad; };
                size_t ssm_per_slot = (size_t)Mimo9BConfig::GDN_V_HEADS * 128ull * 128ull * 4ull; // 2 MiB
                size_t conv_per_slot = 3ull * Mimo9BConfig::GDN_CONV_DIM * 2ull;                  // 48 KiB
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                mm_enc_set_pipeline(ctx_, p_first_touch);
                auto touch_range = [&](uint64_t gpu_addr, size_t nbytes) {
                    uint32_t np = (uint32_t)((nbytes + 16383ull) / 16384ull);
                    uint32_t ntg = (np + 255u) / 256u;
                    FTParams fp{nbytes / 8ull, 0u, np, ntg, 0u};
                    mm_argtable_set_addr(at_, 0, gpu_addr);
                    mm_argtable_set_addr(at_, 1, mm_push_constants(ctx_, &fp, sizeof(fp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, ntg, 1, 1, 256, 1, 1);
                };
                for (uint32_t i = 0; i < Mimo9BConfig::NUM_GDN_LAYERS; ++i) {
                    touch_range(gdn_ssm[i].gpu_addr, eager_gdn_slots * ssm_per_slot);
                    touch_range(gdn_ssm[i].gpu_addr + (size_t)MAX_SLOTS * ssm_per_slot, eager_gdn_slots * ssm_per_slot);
                    touch_range(gdn_conv[i].gpu_addr, eager_gdn_slots * conv_per_slot);
                    touch_range(gdn_conv[i].gpu_addr + (size_t)MAX_SLOTS * conv_per_slot, eager_gdn_slots * conv_per_slot);
                }
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
            }
        };

        w_arena_ = std::make_unique<MetalArena>(ctx_, 7ull * 1024 * 1024 * 1024 + 128ull * 1024 * 1024);
        bool w_ok = W_.load(model_dir, *w_arena_, dflash_dir, is_ultra ? p_first_touch : nullptr, alloc_and_touch_runtime);
        for (auto& th : p_threads) th.join();
        if (!w_ok) return false;
        if (!p_first_touch || !p_embed_bf16 || !p_fa_prep_mrope3d || !p_mlp_gu_b1 || !p_gemm_mlx4_m16 || !p_draft_arg2_batch || !p_topk_s1 || !p_topk_s2) return false;
        if (!W_.dflash.loaded) use_dflash_ = false;
        if (!W_.mtp.present) use_mtp_ = false;
        mm_residency_commit(ctx_);
        printf("[engine] Initialized MiMo-V2.6-9B Metal 4.1 + NAX (max_ctx=%u, slots=%u, kv_pool=%u pages/%u toks, spec=%s, bs=%u/%u, state=%.2f GiB + lazy_kv=%.2f GiB, eager_gdn=%u)\n",
               max_ctx_, MAX_SLOTS, kv_pool_pages_, kv_pool_pages_ * KV_PAGE_SIZE,
               (use_dflash_ && W_.dflash.loaded) ? "DFlash-B16" : (use_mtp_ ? "MTP" : "AR"),
               df_c1_bs_, df_c4_bs_,
               s_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
               kv_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0), eager_gdn_slots);
        return true;
    }

    void first_touch_all() {
        // NEVER re-touch w_arena_ after W_.load()! Only commit residency + touch hot s_arena_.
        s_arena_->commit_and_first_touch(p_first_touch);
        mm_residency_commit(ctx_);
    }

    // ---- Kernel Encoders ----
    void enc_embed(uint64_t tok_ids_addr, uint64_t out_addr, uint32_t R) {
        struct { uint32_t R, H; } p{R, Mimo9BConfig::H};
        mm_enc_set_pipeline(ctx_, p_embed_bf16);
        mm_argtable_set_addr(at_, 0, tok_ids_addr);
        mm_argtable_set_addr(at_, 1, W_.embed_tokens.gpu_addr);
        mm_argtable_set_addr(at_, 2, out_addr);
        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, R, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void enc_rmsnorm(uint64_t x_addr, uint64_t w_addr, uint64_t out_addr, uint32_t R, bool out_half = false) {
        struct { uint32_t R, H; float eps; } p{R, Mimo9BConfig::H, Mimo9BConfig::RMS_EPS};
        mm_enc_set_pipeline(ctx_, out_half ? p_rms_norm_h16 : p_rms_norm);
        mm_argtable_set_addr(at_, 0, x_addr);
        mm_argtable_set_addr(at_, 1, w_addr);
        mm_argtable_set_addr(at_, 2, out_addr);
        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, R, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void enc_q8_linear(const Q8Linear& L, uint64_t X_addr, uint64_t aux_addr, uint64_t Y_addr,
                       uint32_t M, uint32_t flags, bool barrier = true) {
        struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
        mm_argtable_set_addr(at_, 0, X_addr);
        mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : Y_addr);
        mm_argtable_set_addr(at_, 4, Y_addr);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        if (M >= 5 && M <= 8) {
            mm_enc_set_pipeline(ctx_, p_q8_nax_m8);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, 1, 1, 128, 1, 1);
        } else if (M >= 9 && M <= 16) {
            mm_enc_set_pipeline(ctx_, p_q8_nax_m16);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, 1, 1, 128, 1, 1);
        } else if (M <= 8) {
            mm_enc_set_pipeline(ctx_, p_q8_mb);
            mm_enc_dispatch_tg(ctx_, (L.N + 3u) >> 2, (M + 7u) >> 3, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx_, p_q8_nax_m32);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
        }
        if (barrier) mm_enc_barrier(ctx_);
    }

    void enc_to_half(uint64_t src_addr, uint32_t n_elems) {
        uint32_t n4 = n_elems >> 2;
        struct { uint32_t n4; } cp{n4};
        mm_enc_set_pipeline(ctx_, p_bf16_to_half);
        mm_argtable_set_addr(at_, 0, src_addr);
        mm_argtable_set_addr(at_, 1, sc_x_half.gpu_addr);
        mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &cp, sizeof(cp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (n4 + 255u) >> 8, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void enc_q4_linear(const Q8Linear& L, uint64_t X_addr, uint64_t aux_addr, uint64_t Y_addr,
                       uint32_t M, uint32_t flags, bool barrier = true, bool x_is_half = false) {
        if (M <= 4) {
            struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
            mm_enc_set_pipeline(ctx_, p_q4_mb);
            mm_argtable_set_addr(at_, 0, X_addr);
            mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 4, Y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (L.N + 3u) >> 2, (M + 7u) >> 3, 1, 128, 1, 1);
            if (barrier) mm_enc_barrier(ctx_);
            return;
        }
        uint64_t xh_addr = X_addr;
        if (!x_is_half) { enc_to_half(X_addr, M * L.K); xh_addr = sc_x_half.gpu_addr; }
        // Move 37 R7/R10: Piecewise-optimal 8KB Q4_0 Split-K NAX (M<=16: BN32 BK128; M=17..128: BN64 BK64 2x A reuse!)
        if (M <= 128 && L.K >= 4096u && (L.K % 128u == 0u)) {
            bool is_narrow = (L.N <= 4096u);
            uint32_t sk = (M > 64u)
                ? (is_narrow ? 4u : 2u)
                : (is_narrow ? ((L.K >= 12288u) ? 8u : splitk_narrow_) : splitk_wide_);
            if (sk >= 1u) {
                struct { uint32_t M, N, K, flags, split_k; } sp{M, L.N, L.K, flags, sk};
                uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                bool use_bn64 = (M > 16u);
                MMPipeline* pl = use_bn64
                    ? ((M <= 32u) ? p_q4_bn64_bk64_sk_m32 : ((M <= 64u) ? p_q4_bn64_bk64_sk_m64 : p_q4_bn64_bk64_sk_m128))
                    : ((M <= 8u)  ? p_q4_bn32_sk_m8       : p_q4_bn32_sk_m16);
                uint32_t gx = use_bn64 ? ((L.N + 63u) >> 6) : ((L.N + 31u) >> 5);
                mm_enc_set_pipeline(ctx_, pl);
                mm_argtable_set_addr(at_, 0, xh_addr);
                mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_splitk_part.gpu_addr);
                mm_argtable_set_addr(at_, 4, spa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, gx, 1, sk, 128, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_splitk_reduce);
                mm_argtable_set_addr(at_, 0, sc_splitk_part.gpu_addr);
                mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : Y_addr);
                mm_argtable_set_addr(at_, 2, Y_addr);
                mm_argtable_set_addr(at_, 3, spa);
                mm_enc_set_argtable(ctx_, at_);
                uint32_t tot4 = (M * L.N) >> 2;
                mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
                if (barrier) mm_enc_barrier(ctx_);
                return;
            }
        }
        uint32_t sk = 1u;
        if (M <= 32 && L.N <= 4096 && L.K >= 4096) {
            sk = (L.K >= 12288) ? 8u : 4u;
        }
        if (sk > 1u) {
            struct { uint32_t M, N, K, flags, split_k; } sp{M, L.N, L.K, flags, sk};
            uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
            MMPipeline* pl = (M <= 8) ? p_q4_hnax_sk_m8 : ((M <= 16) ? p_q4_hnax_sk_m16 : p_q4_hnax_sk_m32);
            uint32_t gy = (M <= 16) ? 1u : ((M + 31u) >> 5);
            mm_enc_set_pipeline(ctx_, pl);
            mm_argtable_set_addr(at_, 0, xh_addr);
            mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_splitk_part.gpu_addr);
            mm_argtable_set_addr(at_, 4, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, gy, sk, 128, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_splitk_reduce);
            mm_argtable_set_addr(at_, 0, sc_splitk_part.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 2, Y_addr);
            mm_argtable_set_addr(at_, 3, spa);
            mm_enc_set_argtable(ctx_, at_);
            uint32_t tot4 = (M * L.N) >> 2;
            mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
            if (barrier) mm_enc_barrier(ctx_);
            return;
        }
        struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
        mm_argtable_set_addr(at_, 0, xh_addr);
        mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : Y_addr);
        mm_argtable_set_addr(at_, 4, Y_addr);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        if (M <= 8) {
            mm_enc_set_pipeline(ctx_, p_q4_hnax_m8);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, 1, 1, 128, 1, 1);
        } else if (M <= 16) {
            mm_enc_set_pipeline(ctx_, p_q4_hnax_m16);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, 1, 1, 128, 1, 1);
        } else if (M >= 96) {
            mm_enc_set_pipeline(ctx_, p_q4_hnax_m128);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx_, p_q4_hnax_m32);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
        }
        if (barrier) mm_enc_barrier(ctx_);
    }

    void enc_linear(const MlxLinear& L, uint64_t X_addr, uint64_t aux_addr, uint64_t Y_addr,
                    uint32_t M, uint32_t flags, bool barrier = true, bool x_is_half = false) {
        if (M == 1 && (L.K % 2048u == 0u)) {
            struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
            mm_argtable_set_addr(at_, 0, X_addr);
            mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 5, Y_addr);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_set_pipeline(ctx_, p_gemv_mlx4_b1);
            mm_enc_dispatch_tg(ctx_, (L.N + 7u) >> 3, 1, 1, 128, 1, 1);
            if (barrier) mm_enc_barrier(ctx_);
            return;
        }
        // Wave 4 (Move 37 R10): Zero-Spill Half4 Coalesced GEMV (M=2..8) + Coalesced-DRAM Magic-FP16 NAX (M=9..128)!
        if (use_hnax_ && M >= 2 && M <= 128 && (L.K % 256u == 0u)) {
            uint64_t xh_addr = X_addr;
            if (!x_is_half) { enc_to_half(X_addr, M * L.K); xh_addr = sc_x_half.gpu_addr; }

            // 1) M=2..gemv_max_m_: Pure Zero-Spill Coalesced 256B-Burst Half4 GEMV
            if (M <= gemv_max_m_ && (L.K % 512u == 0u)) {
                struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
                mm_enc_set_pipeline(ctx_, p_gemv_mlx4_h_16e);
                mm_argtable_set_addr(at_, 0, xh_addr);
                mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, aux_addr ? aux_addr : Y_addr);
                mm_argtable_set_addr(at_, 5, Y_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (L.N + 3u) >> 2, 1, 1, 128, 1, 1);
                if (barrier) mm_enc_barrier(ctx_);
                return;
            }

            // 2) Wide vocab lm_head (N > 24576, M=8..256):
            //    M=33..256: 8KB BN=64 BK=64 Direct Half-NAX (m64 for <=64, m128 with gy=(M+127)>>7 for 65..256!)
            //    M=8..32:   128B full-DRAM-burst BN=16, BK=256 (8KB smW!)
            if (L.N > 24576u && M <= 256) {
                struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
                bool use_bn64_lm = (M > 32u);
                MMPipeline* pl = use_bn64_lm
                    ? ((M <= 64u) ? p_mlx4_bn64_bk64_dir_m64 : p_mlx4_bn64_bk64_dir_m128)
                    : ((M <= 8) ? p_mlx4_bn16_bk256_m8 : ((M <= 16) ? p_mlx4_bn16_bk256_m16 : p_mlx4_bn16_bk256_m32));
                uint32_t gy = (M > 128u) ? ((M + 127u) >> 7) : 1u;
                mm_enc_set_pipeline(ctx_, pl);
                mm_argtable_set_addr(at_, 0, xh_addr);
                mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, aux_addr ? aux_addr : Y_addr);
                mm_argtable_set_addr(at_, 5, Y_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, use_bn64_lm ? ((L.N + 63u) >> 6) : ((L.N + 15u) >> 4), gy, 1, 128, 1, 1);
                if (barrier) mm_enc_barrier(ctx_);
                return;
            }

            // 3) Move 37 R7/R10: Single-Pass 1x-Weight-Read 8KB Half-NAX across M=9..128!
            if (M <= std::max<uint32_t>(bk128_max_m_, 128u) && L.N <= 24576u && L.K >= 4096u) {
                bool is_narrow = (L.N <= 4096u);
                if (M > 32u && !is_narrow) {
                    struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
                    mm_enc_set_pipeline(ctx_, (M <= 64u) ? p_mlx4_bn32_bk128_dir_m64 : p_mlx4_bn32_bk128_dir_m128);
                    mm_argtable_set_addr(at_, 0, xh_addr);
                    mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
                    mm_argtable_set_addr(at_, 4, aux_addr ? aux_addr : Y_addr);
                    mm_argtable_set_addr(at_, 5, Y_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, 1, 1, 128, 1, 1);
                    if (barrier) mm_enc_barrier(ctx_);
                    return;
                }
                if (M > 32u && M <= 64u && is_narrow && m64_narrow_mode_ == 1) {
                    struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
                    mm_enc_set_pipeline(ctx_, p_mlx4_bn32_bk128_dir_m64);
                    mm_argtable_set_addr(at_, 0, xh_addr);
                    mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
                    mm_argtable_set_addr(at_, 4, aux_addr ? aux_addr : Y_addr);
                    mm_argtable_set_addr(at_, 5, Y_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, 1, 1, 128, 1, 1);
                    if (barrier) mm_enc_barrier(ctx_);
                    return;
                }
                if (M > 32u && M <= 64u && is_narrow && m64_narrow_mode_ == 2) {
                    uint32_t sk = (L.K >= 12288u) ? 4u : 2u;
                    struct { uint32_t M, N, K, flags, split_k; } sp{M, L.N, L.K, flags, sk};
                    uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                    mm_enc_set_pipeline(ctx_, p_mlx4_bn32_bk128_sk_m64);
                    mm_argtable_set_addr(at_, 0, xh_addr);
                    mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_splitk_part.gpu_addr);
                    mm_argtable_set_addr(at_, 5, spa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, 1, sk, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    mm_enc_set_pipeline(ctx_, p_splitk_reduce);
                    mm_argtable_set_addr(at_, 0, sc_splitk_part.gpu_addr);
                    mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : Y_addr);
                    mm_argtable_set_addr(at_, 2, Y_addr);
                    mm_argtable_set_addr(at_, 3, spa);
                    mm_enc_set_argtable(ctx_, at_);
                    uint32_t tot4 = (M * L.N) >> 2;
                    mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
                    if (barrier) mm_enc_barrier(ctx_);
                    return;
                }
                if (M > 64u && is_narrow) {
                    // Single-pass BM=128 BN=32 BK=128 SK=2..4 -> 256..512 TGs, 1x weight read!
                    uint32_t sk = (L.K >= 12288u) ? 4u : 2u;
                    struct { uint32_t M, N, K, flags, split_k; } sp{M, L.N, L.K, flags, sk};
                    uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                    mm_enc_set_pipeline(ctx_, p_mlx4_bn32_bk128_sk_m128);
                    mm_argtable_set_addr(at_, 0, xh_addr);
                    mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_splitk_part.gpu_addr);
                    mm_argtable_set_addr(at_, 5, spa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, 1, sk, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    mm_enc_set_pipeline(ctx_, p_splitk_reduce);
                    mm_argtable_set_addr(at_, 0, sc_splitk_part.gpu_addr);
                    mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : Y_addr);
                    mm_argtable_set_addr(at_, 2, Y_addr);
                    mm_argtable_set_addr(at_, 3, spa);
                    mm_enc_set_argtable(ctx_, at_);
                    uint32_t tot4 = (M * L.N) >> 2;
                    mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
                    if (barrier) mm_enc_barrier(ctx_);
                    return;
                }
                uint32_t sk = is_narrow
                    ? ((M > 32u) ? 6u : ((L.K >= 12288u) ? 8u : splitk_narrow_))
                    : splitk_wide_;
                if (sk >= 1u) {
                    struct { uint32_t M, N, K, flags, split_k; } sp{M, L.N, L.K, flags, sk};
                    uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                    bool use_bn64 = (M > 16u && M <= 64u);
                    MMPipeline* pl = use_bn64
                        ? ((M <= 32u) ? p_mlx4_bn64_bk64_sk_m32 : p_mlx4_bn64_bk64_sk_m64)
                        : ((M <= 8u) ? p_mlx4_bn32_bk128_sk_m8 : p_mlx4_bn32_bk128_sk_m16);
                    uint32_t gx = use_bn64 ? ((L.N + 63u) >> 6) : ((L.N + 31u) >> 5);
                    mm_enc_set_pipeline(ctx_, pl);
                    mm_argtable_set_addr(at_, 0, xh_addr);
                    mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_splitk_part.gpu_addr);
                    mm_argtable_set_addr(at_, 5, spa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, gx, 1, sk, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    mm_enc_set_pipeline(ctx_, p_splitk_reduce);
                    mm_argtable_set_addr(at_, 0, sc_splitk_part.gpu_addr);
                    mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : Y_addr);
                    mm_argtable_set_addr(at_, 2, Y_addr);
                    mm_argtable_set_addr(at_, 3, spa);
                    mm_enc_set_argtable(ctx_, at_);
                    uint32_t tot4 = (M * L.N) >> 2;
                    mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
                    if (barrier) mm_enc_barrier(ctx_);
                    return;
                }
            }

            // Fallback M=33..64 or sk=1: standard Half NAX
            uint32_t sk = (L.N <= 4096 && L.K >= 4096) ? ((L.K >= 12288) ? 8u : 4u) : 1u;
            if (sk > 1u) {
                struct { uint32_t M, N, K, flags, split_k; } sp{M, L.N, L.K, flags, sk};
                uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                MMPipeline* pl = (M <= 8) ? p_mlx4_hnax_sk_m8 : ((M <= 16) ? p_mlx4_hnax_sk_m16 : p_mlx4_hnax_sk_m32);
                uint32_t gy = (M <= 16) ? 1u : ((M + 31u) >> 5);
                mm_enc_set_pipeline(ctx_, pl);
                mm_argtable_set_addr(at_, 0, xh_addr);
                mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_splitk_part.gpu_addr);
                mm_argtable_set_addr(at_, 5, spa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, gy, sk, 128, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_splitk_reduce);
                mm_argtable_set_addr(at_, 0, sc_splitk_part.gpu_addr);
                mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : Y_addr);
                mm_argtable_set_addr(at_, 2, Y_addr);
                mm_argtable_set_addr(at_, 3, spa);
                mm_enc_set_argtable(ctx_, at_);
                uint32_t tot4 = (M * L.N) >> 2;
                mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
                if (barrier) mm_enc_barrier(ctx_);
                return;
            }
            struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
            mm_argtable_set_addr(at_, 0, xh_addr);
            mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 5, Y_addr);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            if (M <= 8) {
                mm_enc_set_pipeline(ctx_, p_mlx4_hnax_m8);
                mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, 1, 1, 128, 1, 1);
            } else if (M <= 16) {
                mm_enc_set_pipeline(ctx_, p_mlx4_hnax_m16);
                mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, 1, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_mlx4_hnax_m32);
                mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
            }
            if (barrier) mm_enc_barrier(ctx_);
            return;
        }
        if (M < nax_m8_min_ && M <= 8) {
            struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
            mm_argtable_set_addr(at_, 0, X_addr);
            mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 5, Y_addr);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_set_pipeline(ctx_, p_gemv_mlx4);
            mm_enc_dispatch_tg(ctx_, (L.N + 3u) >> 2, (M + 7u) >> 3, 1, 128, 1, 1);
            if (barrier) mm_enc_barrier(ctx_);
            return;
        }

        struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
        mm_argtable_set_addr(at_, 0, X_addr);
        mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, aux_addr ? aux_addr : Y_addr);
        mm_argtable_set_addr(at_, 5, Y_addr);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);

        if (M >= nax_m8_min_ && M <= 8) {
            mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m8);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, 1, 1, 128, 1, 1);
        } else if (M >= 9 && M <= 16) {
            mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m16);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, 1, 1, 128, 1, 1);
        } else if (M >= 96) {
            // Move 37 R9 Hybrid Pareto Prefill (4=Hybrid: 17KB 8-SG LDS=136 for N>=16384, 8.5KB 3-TG/core 4-SG BN=32 BK=128 for N<16384!)
            if (pf_mode_ == 4 && (L.K % 128u == 0u)) {
                if (L.N >= 16384u) {
                    mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_sb_lds136);
                    mm_enc_dispatch_tg(ctx_, (M + 127u) >> 7, (L.N + 63u) >> 6, 1, 256, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_n32_bk128);
                    mm_enc_dispatch_tg(ctx_, (M + 127u) >> 7, (L.N + 31u) >> 5, 1, 128, 1, 1);
                }
            } else if (pf_mode_ == 3 && (L.K % 128u == 0u)) {
                mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_n32_bk128);
                mm_enc_dispatch_tg(ctx_, (M + 127u) >> 7, (L.N + 31u) >> 5, 1, 128, 1, 1);
            } else if (pf_mode_ == 2 && (L.K % 128u == 0u)) {
                mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_sb_lds136);
                mm_enc_dispatch_tg(ctx_, (M + 127u) >> 7, (L.N + 63u) >> 6, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_db16);
                mm_enc_dispatch_tg(ctx_, (M + 127u) >> 7, (L.N + 63u) >> 6, 1, 256, 1, 1);
            }
        } else {
            mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m32);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
        }
        if (barrier) mm_enc_barrier(ctx_);
    }

    void enc_mlp_block(const DenseMlpWeights& mw, uint64_t norm_addr, uint64_t h_addr, uint32_t B, bool use_half = false) {
        if (B == 1) {
            struct { uint32_t I, K; } mp{Mimo9BConfig::INTER, Mimo9BConfig::H};
            mm_enc_set_pipeline(ctx_, p_mlp_gu_b1);
            mm_argtable_set_addr(at_, 0, norm_addr);
            mm_argtable_set_addr(at_, 1, mw.gate_view.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, mw.gate_view.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.gate_view.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.up_view.w.gpu_addr);
            mm_argtable_set_addr(at_, 5, mw.up_view.s.gpu_addr);
            mm_argtable_set_addr(at_, 6, mw.up_view.b.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_mlp_act.gpu_addr);
            mm_argtable_set_addr(at_, 8, mm_push_constants(ctx_, &mp, sizeof(mp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (Mimo9BConfig::INTER + 3u) >> 2, 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
            enc_linear(mw.down_proj, sc_mlp_act.gpu_addr, h_addr, h_addr, B, 3u, true, false);
        } else {
            // Move 37 R7/R10: Single-Pass 1x-Weight-Read Fused Direct Gate+Up+SwiGLU -> Half16 for B=33..128!
            if (use_hnax_ && use_half && B > 32u && B <= 128u) {
                struct { uint32_t M, N, K, flags; } gp{B, Mimo9BConfig::INTER, mw.gate_up.K, 1u};
                mm_enc_set_pipeline(ctx_, (B <= 64u) ? p_mlx4_bn32_bk128_gu_m64 : p_mlx4_bn32_bk128_gu_m128);
                mm_argtable_set_addr(at_, 0, norm_addr);
                mm_argtable_set_addr(at_, 1, mw.gate_up.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, mw.gate_up.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, mw.gate_up.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_mlp_act.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (Mimo9BConfig::INTER + 31u) >> 5, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
                enc_linear(mw.down_proj, sc_mlp_act.gpu_addr, h_addr, h_addr, B, 3u, true, true);
                return;
            }
            // Move 37 R3/R7: Fused Split-K Reduce + SwiGLU -> Half16 (M<=16: BN32 BK128; M=17..32: BN64 BK64!)
            if (use_hnax_ && use_half && B > gemv_max_m_ && B <= bk128_max_m_ && splitk_wide_ >= 1u) {
                struct { uint32_t M, N, K, flags, split_k; } sp{B, mw.gate_up.N, mw.gate_up.K, 1u, splitk_wide_};
                uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                bool use_bn64 = (B > 16u && B <= 32u);
                MMPipeline* pl = use_bn64
                    ? p_mlx4_bn64_bk64_sk_m32
                    : ((B <= 8u) ? p_mlx4_bn32_bk128_sk_m8 : p_mlx4_bn32_bk128_sk_m16);
                mm_enc_set_pipeline(ctx_, pl);
                mm_argtable_set_addr(at_, 0, norm_addr);
                mm_argtable_set_addr(at_, 1, mw.gate_up.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, mw.gate_up.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, mw.gate_up.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_splitk_part.gpu_addr);
                mm_argtable_set_addr(at_, 5, spa);
                mm_enc_set_argtable(ctx_, at_);
                uint32_t gx = use_bn64 ? ((mw.gate_up.N + 63u) >> 6) : ((mw.gate_up.N + 31u) >> 5);
                mm_enc_dispatch_tg(ctx_, gx, 1, splitk_wide_, 128, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_splitk_reduce_gu_silu);
                mm_argtable_set_addr(at_, 0, sc_splitk_part.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_mlp_act.gpu_addr);
                mm_argtable_set_addr(at_, 2, spa);
                mm_enc_set_argtable(ctx_, at_);
                uint32_t tot4 = B * (Mimo9BConfig::INTER >> 2);
                mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                enc_linear(mw.down_proj, sc_mlp_act.gpu_addr, h_addr, h_addr, B, 3u, true, true);
                return;
            }
            enc_linear(mw.gate_up, norm_addr, 0, sc_mlp_gu.gpu_addr, B, 1u, true, use_half);
            struct { uint32_t M, I; } sp{B, Mimo9BConfig::INTER};
            mm_enc_set_pipeline(ctx_, use_half ? p_silu_rows_h16 : p_silu_rows);
            mm_argtable_set_addr(at_, 0, sc_mlp_gu.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_mlp_act.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, ((Mimo9BConfig::INTER >> 2) + 255u) >> 8, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_linear(mw.down_proj, sc_mlp_act.gpu_addr, h_addr, h_addr, B, 3u, true, use_half);
        }
    }

    void enc_argmax(uint64_t logits_addr, uint32_t B) {
        struct { uint32_t B, V, blocks; } p{B, Mimo9BConfig::VOCAB_SIZE, ARGMAX_BLOCKS};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_argmax_s1);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, sc_blk_val.gpu_addr);
        mm_argtable_set_addr(at_, 2, sc_blk_idx.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, ARGMAX_BLOCKS, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_argmax_s2);
        mm_argtable_set_addr(at_, 0, sc_blk_val.gpu_addr);
        mm_argtable_set_addr(at_, 1, sc_blk_idx.gpu_addr);
        mm_argtable_set_addr(at_, 2, sc_argmax_out.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    // Move 37 R5: Zero-RSS Exact GPU Batched Top-K (1 <= K <= 64, oMLX PR #6203)
    // Aliases sc_mlp_gu (100.7 MB, idle after lm_head -> 0.00 MB extra RSS!)
    void enc_topk_f32(uint64_t logits_addr, uint32_t B, uint32_t K) {
        uint32_t chunks = (Mimo9BConfig::VOCAB_SIZE + 1023u) / 1024u;
        struct { uint32_t B, V, K, chunks; } tp{B, Mimo9BConfig::VOCAB_SIZE, K, chunks};
        uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
        uint64_t part_v = sc_mlp_gu.gpu_addr;
        uint64_t part_i = sc_mlp_gu.gpu_addr + (32ull << 20);
        mm_enc_set_pipeline(ctx_, p_topk_s1);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, part_v);
        mm_argtable_set_addr(at_, 2, part_i);
        mm_argtable_set_addr(at_, 3, tpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_topk_s2);
        mm_argtable_set_addr(at_, 0, part_v);
        mm_argtable_set_addr(at_, 1, part_i);
        mm_argtable_set_addr(at_, 2, sc_topk_out_val.gpu_addr);
        mm_argtable_set_addr(at_, 3, sc_topk_out_id.gpu_addr);
        mm_argtable_set_addr(at_, 4, sc_argmax_out.gpu_addr);
        mm_argtable_set_addr(at_, 5, tpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void enc_fa_layer(const FullAttnWeights& fa, const Slice& k_cache, const Slice& v_cache,
                      uint64_t norm_addr, uint64_t h_addr, uint32_t B,
                      bool is_prefill, uint32_t start_pos, uint32_t slot,
                      uint64_t pos_ids_override = 0, uint64_t slot_ids_override = 0, bool use_half = false,
                      uint32_t tree_base_pos = 0u, const uint32_t* tree_mask_p = nullptr,
                      uint64_t pos_3d_addr = 0ull, bool has_rope_offset = false) {
        enc_linear(fa.qkv_proj, norm_addr, 0, sc_qkvzba.gpu_addr, B, 1u, true, use_half);

        bool use_splitkv = (is_prefill && B >= 2u && B <= 128u && (start_pos + B) >= 2048u);
        bool use_gqa32   = (is_prefill && !use_splitkv && B >= 64u && p_fa_pf_gqa32_bk128 != nullptr);
        {
            struct {
                uint32_t B, q_heads, kv_heads, head_dim, qkv_dim, max_pages, q_head_major, has_rope_offset;
                float rope_theta, eps;
                uint32_t tree_base_pos;
            } fp{B, Mimo9BConfig::FA_Q_HEADS, Mimo9BConfig::FA_KV_HEADS, Mimo9BConfig::FA_HEAD_DIM,
                 Mimo9BConfig::FA_QKV_DIM, max_pages_per_slot_, use_gqa32 ? 2u : (is_prefill ? 1u : 0u),
                 has_rope_offset ? 1u : 0u,
                 Mimo9BConfig::ROPE_THETA, Mimo9BConfig::RMS_EPS, tree_base_pos};
            bool use_mrope3d = (pos_3d_addr != 0ull);
            mm_enc_set_pipeline(ctx_, use_mrope3d ? p_fa_prep_mrope3d : p_fa_prep);
            mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
            mm_argtable_set_addr(at_, 1, fa.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, fa.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, slot_ids_override ? slot_ids_override : sc_slot_ids.gpu_addr);
            mm_argtable_set_addr(at_, 4, pos_ids_override ? pos_ids_override : sc_pos_ids.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_fa_q.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_fa_gate.gpu_addr);
            mm_argtable_set_addr(at_, 7, k_cache.gpu_addr);
            mm_argtable_set_addr(at_, 8, v_cache.gpu_addr);
            mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &fp, sizeof(fp)));
            mm_argtable_set_addr(at_, 10, sc_fa_page_table.gpu_addr);
            mm_argtable_set_addr(at_, 11, use_mrope3d ? pos_3d_addr : sc_slot_rope_off.gpu_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Mimo9BConfig::FA_Q_HEADS + Mimo9BConfig::FA_KV_HEADS, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        {
            struct {
                uint32_t B, start_pos, slot, q_heads, kv_heads, max_pages, _pad0;
                float scale;
                uint32_t tree_base_pos;
                uint32_t tree_mask_p[8];
            } ap{B, start_pos, slot, Mimo9BConfig::FA_Q_HEADS, Mimo9BConfig::FA_KV_HEADS,
                 max_pages_per_slot_, 0u, 0.0625f, tree_base_pos, {0,0,0,0,0,0,0,0}};
            if (tree_mask_p) std::memcpy(ap.tree_mask_p, tree_mask_p, 8u * sizeof(uint32_t));
            if (is_prefill) {
                uint32_t kv_end = start_pos + B;
                if (B >= 2u && B <= 128u && kv_end >= 2048u) {
                    // Move 37 R4 Wave 3: Zero-RSS Split-KV NAX FlashPrefill (aliases sc_mlp_gu -> 0 extra RAM!)
                    uint32_t NK = std::min<uint32_t>(16u, std::max<uint32_t>(4u, kv_end / 1024u));
                    ap.tree_base_pos = NK;
                    uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
                    uint64_t part_o  = sc_mlp_gu.gpu_addr;
                    uint64_t part_ml = sc_mlp_gu.gpu_addr + (64ull << 20);
                    mm_enc_set_pipeline(ctx_, p_fa_pf_sk_nax);
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                    mm_argtable_set_addr(at_, 1, k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 2, v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, part_o);
                    mm_argtable_set_addr(at_, 4, part_ml);
                    mm_argtable_set_addr(at_, 5, apa);
                    mm_argtable_set_addr(at_, 6, sc_fa_page_table.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Mimo9BConfig::FA_Q_HEADS, (B + 31u) >> 5, NK, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    mm_enc_set_pipeline(ctx_, p_fa_pf_sk_red);
                    mm_argtable_set_addr(at_, 0, part_o);
                    mm_argtable_set_addr(at_, 1, part_ml);
                    mm_argtable_set_addr(at_, 2, sc_fa_gate.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_attn_out.gpu_addr);
                    mm_argtable_set_addr(at_, 4, apa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Mimo9BConfig::FA_Q_HEADS, B, 1, 128, 1, 1);
                } else if (use_gqa32) {
                    bool use_16k = (fa_pf_16k_ > 0 || (fa_pf_16k_ == 0 && start_pos >= 8192u)) && (p_fa_pf_gqa32_bk128_16k != nullptr);
                    mm_enc_set_pipeline(ctx_, use_16k ? p_fa_pf_gqa32_bk128_16k : p_fa_pf_gqa32_bk128);
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_fa_gate.gpu_addr);
                    mm_argtable_set_addr(at_, 2, k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_attn_out.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_argtable_set_addr(at_, 6, sc_fa_page_table.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Mimo9BConfig::FA_KV_HEADS, (B + 7u) >> 3, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_fa_pf_nax);
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_fa_gate.gpu_addr);
                    mm_argtable_set_addr(at_, 2, k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_attn_out.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_argtable_set_addr(at_, 6, sc_fa_page_table.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Mimo9BConfig::FA_Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
                }
            } else {
                // Move 37 R10: Shared-KV GQA-4 Grouped Decode SDPA for B>=48 (or B>=32 & pos>=384): -10.8%..-32.8% FA decode!
                bool use_grouped_dec = (tree_mask_p == nullptr && (B >= 48u || (B >= 32u && start_pos >= 384u)));
                mm_enc_set_pipeline(ctx_, use_grouped_dec
                    ? (use_half ? p_fa_dec_grouped_h16 : p_fa_dec_grouped)
                    : (use_half ? p_fa_dec_h16 : p_fa_dec));
                mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(at_, 2, k_cache.gpu_addr);
                mm_argtable_set_addr(at_, 3, v_cache.gpu_addr);
                mm_argtable_set_addr(at_, 4, slot_ids_override ? slot_ids_override : sc_slot_ids.gpu_addr);
                mm_argtable_set_addr(at_, 5, pos_ids_override ? pos_ids_override : sc_pos_ids.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_attn_out.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_argtable_set_addr(at_, 8, sc_fa_page_table.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                if (use_grouped_dec) {
                    mm_enc_dispatch_tg(ctx_, Mimo9BConfig::FA_KV_HEADS, B, 1, 128, 1, 1);
                } else {
                    mm_enc_dispatch_tg(ctx_, Mimo9BConfig::FA_Q_HEADS, B, 1, 256, 1, 1);
                }
            }
            mm_enc_barrier(ctx_);
        }

        enc_linear(fa.o_proj, sc_attn_out.gpu_addr, h_addr, h_addr, B, 3u, true, (!is_prefill && use_half));
    }

    void enc_forward_32layers(
        uint32_t B, uint32_t toks_per_slot, uint32_t slot, uint32_t start_pos,
        bool is_prefill, uint64_t in_buf_mask, uint64_t out_buf_mask,
        bool save_ver_gdn, bool compute_logits, uint32_t logits_row_off, uint32_t logits_B,
        bool capture_df_taps = false, const VarSlotLayout* var_lay = nullptr,
        uint32_t tree_base_pos = 0u, const uint32_t* tree_mask_p = nullptr,
        uint32_t tree_fork_pack = 0u, uint32_t tree_start_pack = 0u,
        uint32_t gpu_topk_K = 0u, bool zero_init_gdn = false,
        uint32_t gdn_chk_r = 0u, int32_t gdn_chk_gs = -1,
        uint32_t df_cap_off = 0u, uint32_t tok_buf_off = 0u,
        bool skip_embed = false, uint64_t pos_3d_addr = 0ull, bool has_rope_offset = false
    ) {
        uint64_t tok_addr  = sc_tok_ids.gpu_addr  + (uint64_t)tok_buf_off * 4ull;
        uint64_t slot_addr = sc_slot_ids.gpu_addr + (uint64_t)tok_buf_off * 4ull;
        uint64_t pos_addr  = sc_pos_ids.gpu_addr  + (uint64_t)tok_buf_off * 4ull;
        if (!skip_embed) enc_embed(tok_addr, sc_h.gpu_addr, B);
        bool use_half = (use_hnax_ && B >= 2u && B <= 128u);
        bool has_tree = ((tree_fork_pack >> 24) > 0u && (tree_fork_pack >> 24) <= 3u);

        for (uint32_t l = 0; l < Mimo9BConfig::NUM_LAYERS; ++l) {
            const auto& lw = W_.layers[l];
            enc_rmsnorm(sc_h.gpu_addr, lw.attn_norm.gpu_addr, sc_norm.gpu_addr, B, use_half);

            if (!lw.is_full) {
                uint32_t gi = Mimo9BConfig::gdn_idx(l);
                const auto& gw = lw.gdn;
                enc_linear(gw.in_proj_all, sc_norm.gpu_addr, 0, sc_qkvzba.gpu_addr, B, 1u, true, use_half);

                bool use_var = (var_lay != nullptr && var_lay->enabled);
                struct {
                    uint32_t B, toks_per_slot, slot, row_off;
                    uint64_t in_buf_mask, out_buf_mask;
                    uint32_t max_slots;
                    uint32_t conv_dim, stride_all, conv_stride, ssm_stride;
                    float eps;
                    uint32_t var_rows;
                    uint32_t stream_off[64];
                    uint32_t stream_cnt[64];
                    uint32_t tree_fork_pack, tree_start_pack;
                    uint32_t row_map[4];
                } gp{
                    B, toks_per_slot, slot, 0u, in_buf_mask, out_buf_mask, MAX_SLOTS,
                    Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_IN_ALL_DIM,
                    3u * Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_V_HEADS * 128u * 128u,
                    Mimo9BConfig::RMS_EPS, (use_var ? 1u : 0u) | (save_ver_gdn ? 2u : 0u) | (zero_init_gdn ? 4u : 0u),
                    {}, {},
                    tree_fork_pack, tree_start_pack, {0,0,0,0}
                };
                if (use_var) {
                    std::memcpy(gp.stream_off, var_lay->off, 64u * sizeof(uint32_t));
                    std::memcpy(gp.stream_cnt, var_lay->cnt, 64u * sizeof(uint32_t));
                }
                uint32_t n_streams = use_var ? var_lay->n_streams : (B / toks_per_slot);
                bool use_par_conv = (is_prefill && B >= 64u && n_streams == 1u && !save_ver_gdn && !use_var);
                uint32_t chk_r = (use_par_conv && gdn_chk_r > 0u && gdn_chk_r < B && gdn_chk_gs >= 0) ? gdn_chk_r : 0u;
                gp.row_off = chk_r;
                uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));

                uint64_t q_dst  = save_ver_gdn ? ver_gdn_q[gi].gpu_addr  : sc_gdn_q.gpu_addr;
                uint64_t k_dst  = save_ver_gdn ? ver_gdn_k[gi].gpu_addr  : sc_gdn_k.gpu_addr;
                uint64_t v_dst  = save_ver_gdn ? ver_gdn_v[gi].gpu_addr  : sc_gdn_v.gpu_addr;
                uint64_t gb_dst = save_ver_gdn ? ver_gdn_gb[gi].gpu_addr : sc_gdn_gb.gpu_addr;

                if (use_par_conv) {
                    mm_enc_set_pipeline(ctx_, p_gdn_conv_pf);
                    mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 2, ver_gdn_x[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 3, gw.conv1d_w.gpu_addr);
                    mm_argtable_set_addr(at_, 4, q_dst);
                    mm_argtable_set_addr(at_, 5, k_dst);
                    mm_argtable_set_addr(at_, 6, v_dst);
                    mm_argtable_set_addr(at_, 7, gpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 64, (B + 31u) >> 5, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_gdn_conv);
                    mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 2, gdn_conv[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 3, gw.conv1d_w.gpu_addr);
                    mm_argtable_set_addr(at_, 4, slot_addr);
                    mm_argtable_set_addr(at_, 5, q_dst);
                    mm_argtable_set_addr(at_, 6, k_dst);
                    mm_argtable_set_addr(at_, 7, v_dst);
                    mm_argtable_set_addr(at_, 8, gpa);
                    mm_argtable_set_addr(at_, 9, ver_gdn_x[gi].gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 64, n_streams, 1, 128, 1, 1);
                }

                mm_enc_set_pipeline(ctx_, p_gdn_gb);
                mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                mm_argtable_set_addr(at_, 1, gw.a_log.gpu_addr);
                mm_argtable_set_addr(at_, 2, gw.dt_bias.gpu_addr);
                mm_argtable_set_addr(at_, 3, gb_dst);
                mm_argtable_set_addr(at_, 4, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (B >= 64u) ? ((B + 7u) >> 3) : B, 1, 1, 32, 1, 1);
                mm_enc_barrier(ctx_);
                if (use_par_conv) {
                    uint32_t out_slot = slot + (((out_buf_mask >> slot) & 1ull) ? MAX_SLOTS : 0u);
                    size_t conv_s = 3ull * Mimo9BConfig::GDN_CONV_DIM * 2ull;
                    mm_enc_copy_buf(ctx_, ver_gdn_x[gi].buf, ver_gdn_x[gi].offset,
                                    gdn_conv[gi].buf, gdn_conv[gi].offset + out_slot * conv_s, conv_s);
                    if (chk_r > 0u) {
                        mm_enc_copy_buf(ctx_, ver_gdn_x[gi].buf, ver_gdn_x[gi].offset + conv_s,
                                        ps_gdn_conv[gi].buf, ps_gdn_conv[gi].offset + (size_t)gdn_chk_gs * conv_s, conv_s);
                    }
                }

                if (use_par_conv) {
                    // Move 37 R4/R10: 256-TG dv16 Chunked WY NAX GDN + Zero-Split Inline Mid-Chunk Checkpoint!
                    uint32_t nc = chk_r ? (((chk_r + 31u) >> 5) + ((B - chk_r + 31u) >> 5)) : ((B + 31u) >> 5);
                    uint64_t ch_b = (uint64_t)nc * 32ull * 4096ull * 2ull;
                    uint64_t p_b  = (uint64_t)nc * 32ull * 1024ull * 2ull;
                    uint64_t wy_w  = sc_mlp_gu.gpu_addr;
                    uint64_t wy_u  = wy_w  + ch_b;
                    uint64_t wy_qs = wy_u  + ch_b;
                    uint64_t wy_ks = wy_qs + ch_b;
                    uint64_t wy_p  = wy_ks + ch_b;
                    uint64_t wy_ge = wy_p  + p_b;
                    struct { uint32_t B, num_chunks, slot, max_slots; uint64_t in_buf_mask, out_buf_mask; uint32_t ssm_stride, chk_r; } wyp{
                        B, nc, slot, MAX_SLOTS, zero_init_gdn ? 0xFFFFFFFFFFFFFFFFull : in_buf_mask, out_buf_mask,
                        Mimo9BConfig::GDN_V_HEADS * 128u * 128u, chk_r};
                    uint64_t wypa = mm_push_constants(ctx_, &wyp, sizeof(wyp));

                    mm_enc_set_pipeline(ctx_, p_gdn_wy_s1);
                    mm_argtable_set_addr(at_, 0, q_dst);
                    mm_argtable_set_addr(at_, 1, k_dst);
                    mm_argtable_set_addr(at_, 2, v_dst);
                    mm_argtable_set_addr(at_, 3, gb_dst);
                    mm_argtable_set_addr(at_, 4, wy_w);
                    mm_argtable_set_addr(at_, 5, wy_u);
                    mm_argtable_set_addr(at_, 6, wy_qs);
                    mm_argtable_set_addr(at_, 7, wy_ks);
                    mm_argtable_set_addr(at_, 8, wy_p);
                    mm_argtable_set_addr(at_, 9, wy_ge);
                    mm_argtable_set_addr(at_, 10, wypa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Mimo9BConfig::GDN_V_HEADS, nc, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    size_t ssm_s = (size_t)Mimo9BConfig::GDN_V_HEADS * 128ull * 128ull * 4ull;
                    uint64_t chk_ssm_addr = ps_gdn_ssm[gi].gpu_addr + (uint64_t)(chk_r ? (uint32_t)gdn_chk_gs : 0u) * ssm_s;
                    mm_enc_set_pipeline(ctx_, p_gdn_wy_s2_dv16);
                    mm_argtable_set_addr(at_, 0, wy_w);
                    mm_argtable_set_addr(at_, 1, wy_u);
                    mm_argtable_set_addr(at_, 2, wy_qs);
                    mm_argtable_set_addr(at_, 3, wy_ks);
                    mm_argtable_set_addr(at_, 4, wy_p);
                    mm_argtable_set_addr(at_, 5, wy_ge);
                    mm_argtable_set_addr(at_, 6, gdn_ssm[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 7, gdn_ssm[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 8, sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(at_, 9, wypa);
                    mm_argtable_set_addr(at_, 10, chk_ssm_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 8u, Mimo9BConfig::GDN_V_HEADS, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    mm_enc_set_pipeline(ctx_, has_tree ? p_gdn_rec : p_gdn_rec_4dv);
                    mm_argtable_set_addr(at_, 0, q_dst);
                    mm_argtable_set_addr(at_, 1, k_dst);
                    mm_argtable_set_addr(at_, 2, v_dst);
                    mm_argtable_set_addr(at_, 3, gb_dst);
                    mm_argtable_set_addr(at_, 4, gdn_ssm[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 5, gdn_ssm[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 6, slot_addr);
                    mm_argtable_set_addr(at_, 7, sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(at_, 8, gpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Mimo9BConfig::GDN_V_HEADS, has_tree ? 32u : 8u, n_streams, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }

                mm_enc_set_pipeline(ctx_, use_half ? p_gdn_ng_h16 : p_gdn_ng);
                mm_argtable_set_addr(at_, 0, sc_gdn_y.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_qkvzba.gpu_addr);
                mm_argtable_set_addr(at_, 2, gw.norm_w.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_attn_out.gpu_addr);
                mm_argtable_set_addr(at_, 4, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, use_half ? 32u : 8u, B, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                enc_linear(gw.out_proj, sc_attn_out.gpu_addr, sc_h.gpu_addr, sc_h.gpu_addr, B, 3u, true, use_half);
            } else {
                uint32_t fi = Mimo9BConfig::fa_idx(l);
                enc_fa_layer(lw.fa, kv_fa_k[fi], kv_fa_v[fi], sc_norm.gpu_addr, sc_h.gpu_addr, B, is_prefill, start_pos, slot, pos_addr, slot_addr, use_half, tree_base_pos, tree_mask_p, pos_3d_addr, has_rope_offset);
            }

            enc_rmsnorm(sc_h.gpu_addr, lw.ffn_norm.gpu_addr, sc_norm.gpu_addr, B, use_half);
            enc_mlp_block(lw.mlp, sc_norm.gpu_addr, sc_h.gpu_addr, B, use_half);
            if (capture_df_taps && W_.dflash.loaded && df_cap_off < B) {
                int ti = Mimo9BConfig::df_tap_idx(l);
                if (ti >= 0) {
                    uint32_t cap_rows = std::min<uint32_t>(B - df_cap_off, MAX_DF_CAP_ROWS);
                    uint32_t n8 = (cap_rows * Mimo9BConfig::H) >> 3;
                    struct { uint32_t n4; } cp{n8};
                    mm_enc_set_pipeline(ctx_, p_copy_bf16);
                    mm_argtable_set_addr(at_, 0, sc_h.gpu_addr + (uint64_t)df_cap_off * Mimo9BConfig::H * 2ull);
                    mm_argtable_set_addr(at_, 1, sc_df_cap_h[ti].gpu_addr);
                    mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &cp, sizeof(cp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (n8 + 255u) >> 8, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
            }
        }

        if (compute_logits && logits_B > 0) {
            uint64_t h_off = sc_h.gpu_addr + (uint64_t)logits_row_off * Mimo9BConfig::H * 2ull;
            bool lm_half = (use_hnax_ && logits_B >= 2u && logits_B <= 256u);
            enc_rmsnorm(h_off, W_.final_norm.gpu_addr, sc_norm.gpu_addr, logits_B, lm_half);
            enc_linear(W_.lm_head, sc_norm.gpu_addr, 0, sc_logits.gpu_addr, logits_B, 0u, true, lm_half);
            if (gpu_topk_K >= 1u && gpu_topk_K <= 64u) enc_topk_f32(sc_logits.gpu_addr, logits_B, gpu_topk_K);
            else enc_argmax(sc_logits.gpu_addr, logits_B);
        }
    }

    // Move 37 R6/R8: Packed Multi-Slot Short-Prompt Prefill (up to 64 cold prompts in ONE GPU CB, zero CPU memset!)
    void enc_forward_32layers_batched_prefill(
        uint32_t B_tot, const VarSlotLayout& vlay, uint64_t in_buf_mask, uint64_t out_buf_mask,
        bool capture_df_taps, const uint32_t* last_rows, uint32_t n_streams, uint32_t gpu_topk_K = 0u
    ) {
        enc_forward_32layers(B_tot, 1u, 0u, 0u, false, in_buf_mask, out_buf_mask, false, false, 0u, 0u, capture_df_taps, &vlay, 0u, nullptr, 0u, 0u, 0u, true);
        size_t row_b = (size_t)Mimo9BConfig::H * 2ull;
        for (uint32_t i = 0; i < n_streams; ++i) {
            mm_enc_copy_buf(ctx_, sc_h.buf, sc_h.offset + (size_t)last_rows[i] * row_b,
                            sc_mlp_act.buf, sc_mlp_act.offset + (size_t)i * row_b, row_b);
        }
        mm_enc_barrier(ctx_);
        bool lm_half = (use_hnax_ && n_streams >= 2u && n_streams <= 128u);
        enc_rmsnorm(sc_mlp_act.gpu_addr, W_.final_norm.gpu_addr, sc_norm.gpu_addr, n_streams, lm_half);
        enc_linear(W_.lm_head, sc_norm.gpu_addr, 0, sc_logits.gpu_addr, n_streams, 0u, true, lm_half);
        if (gpu_topk_K >= 1u && gpu_topk_K <= 64u) enc_topk_f32(sc_logits.gpu_addr, n_streams, gpu_topk_K);
        else enc_argmax(sc_logits.gpu_addr, n_streams);
    }

    void enc_fa_tree_copy(uint32_t slot, uint32_t src_pos, uint32_t dst_pos, uint32_t cnt) {
        if (cnt == 0u || src_pos == dst_pos) return;
        const auto& spg = slots_[slot].fa_pages;
        size_t page_b = (size_t)Mimo9BConfig::FA_KV_HEADS * KV_PAGE_SIZE * Mimo9BConfig::FA_HEAD_DIM * 2ull;
        size_t head_b = (size_t)KV_PAGE_SIZE * Mimo9BConfig::FA_HEAD_DIM * 2ull;
        size_t row_b  = (size_t)Mimo9BConfig::FA_HEAD_DIM * 2ull;
        size_t tot_b  = (size_t)cnt * row_b;
        size_t stg_off = 0;
        for (uint32_t fi = 0; fi < Mimo9BConfig::NUM_FA_LAYERS; ++fi) {
            for (uint32_t h = 0; h < Mimo9BConfig::FA_KV_HEADS; ++h) {
                size_t stg_k = stg_off;
                size_t stg_v = stg_off + tot_b;
                stg_off += 2ull * tot_b;
                for (uint32_t done = 0; done < cnt; ) {
                    uint32_t p = src_pos + done;
                    uint32_t pg = spg[p >> KV_PAGE_SHIFT];
                    uint32_t lo = p & KV_PAGE_MASK;
                    uint32_t run = std::min<uint32_t>(cnt - done, KV_PAGE_SIZE - lo);
                    size_t copy_b = (size_t)run * row_b;
                    size_t sb = (size_t)pg * page_b + (size_t)h * head_b + (size_t)lo * row_b;
                    mm_enc_copy_buf(ctx_, kv_fa_k[fi].buf, kv_fa_k[fi].offset + sb, sc_qkvzba.buf, sc_qkvzba.offset + stg_k + (size_t)done * row_b, copy_b);
                    mm_enc_copy_buf(ctx_, kv_fa_v[fi].buf, kv_fa_v[fi].offset + sb, sc_qkvzba.buf, sc_qkvzba.offset + stg_v + (size_t)done * row_b, copy_b);
                    done += run;
                }
            }
        }
        mm_enc_barrier(ctx_);
        stg_off = 0;
        for (uint32_t fi = 0; fi < Mimo9BConfig::NUM_FA_LAYERS; ++fi) {
            for (uint32_t h = 0; h < Mimo9BConfig::FA_KV_HEADS; ++h) {
                size_t stg_k = stg_off;
                size_t stg_v = stg_off + tot_b;
                stg_off += 2ull * tot_b;
                for (uint32_t done = 0; done < cnt; ) {
                    uint32_t p = dst_pos + done;
                    uint32_t pg = spg[p >> KV_PAGE_SHIFT];
                    uint32_t lo = p & KV_PAGE_MASK;
                    uint32_t run = std::min<uint32_t>(cnt - done, KV_PAGE_SIZE - lo);
                    size_t copy_b = (size_t)run * row_b;
                    size_t db = (size_t)pg * page_b + (size_t)h * head_b + (size_t)lo * row_b;
                    mm_enc_copy_buf(ctx_, sc_qkvzba.buf, sc_qkvzba.offset + stg_k + (size_t)done * row_b, kv_fa_k[fi].buf, kv_fa_k[fi].offset + db, copy_b);
                    mm_enc_copy_buf(ctx_, sc_qkvzba.buf, sc_qkvzba.offset + stg_v + (size_t)done * row_b, kv_fa_v[fi].buf, kv_fa_v[fi].offset + db, copy_b);
                    done += run;
                }
            }
        }
        mm_enc_barrier(ctx_);
    }

    void enc_gdn_commit_prefix(uint32_t slot, uint32_t n_emit, uint32_t row_off,
                               bool use_map = false, const uint32_t* row_map = nullptr) {
        uint64_t buf_mask = slots_[slot].gdn_buf ? (1ull << slot) : 0ull;
        struct {
            uint32_t B, toks_per_slot, slot, row_off;
            uint64_t in_buf_mask, out_buf_mask;
            uint32_t max_slots;
            uint32_t conv_dim, stride_all, conv_stride, ssm_stride;
            float eps;
            uint32_t var_rows;
            uint32_t stream_off[64];
            uint32_t stream_cnt[64];
            uint32_t tree_fork_pack, tree_start_pack;
            uint32_t row_map[4];
        } gp{
            n_emit, n_emit, slot, row_off, buf_mask, buf_mask, MAX_SLOTS,
            Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_IN_ALL_DIM,
            3u * Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_V_HEADS * 128u * 128u,
            Mimo9BConfig::RMS_EPS, 0u, {}, {},
            use_map ? (0xFFu << 24) : 0u, 0u, {0,0,0,0}
        };
        if (use_map && row_map) std::memcpy(gp.row_map, row_map, 4u * sizeof(uint32_t));
        uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));

        for (uint32_t gi = 0; gi < Mimo9BConfig::NUM_GDN_LAYERS; ++gi) {
            mm_enc_set_pipeline(ctx_, p_gdn_conv_commit);
            mm_argtable_set_addr(at_, 0, ver_gdn_x[gi].gpu_addr);
            mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
            mm_argtable_set_addr(at_, 2, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 64, 1, 1, 128, 1, 1);

            mm_enc_set_pipeline(ctx_, use_map ? p_gdn_rec : p_gdn_rec_4dv);
            mm_argtable_set_addr(at_, 0, ver_gdn_q[gi].gpu_addr);
            mm_argtable_set_addr(at_, 1, ver_gdn_k[gi].gpu_addr);
            mm_argtable_set_addr(at_, 2, ver_gdn_v[gi].gpu_addr);
            mm_argtable_set_addr(at_, 3, ver_gdn_gb[gi].gpu_addr);
            mm_argtable_set_addr(at_, 4, gdn_ssm[gi].gpu_addr);
            mm_argtable_set_addr(at_, 5, gdn_ssm[gi].gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_slot_ids.gpu_addr);
            mm_argtable_set_addr(at_, 7, 0ull);
            mm_argtable_set_addr(at_, 8, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 32, use_map ? 32u : 8u, 1, 128, 1, 1);
        }
        mm_enc_barrier(ctx_);
    }

    // Move 37 R10: Zero-Blit 3D Ragged GDN Commit across up to 64 active streams in 1 dispatch per layer!
    void enc_gdn_commit_ragged(const int32_t* slot_list, uint32_t B_streams) {
        struct {
            uint32_t B, toks_per_slot, slot, row_off;
            uint64_t in_buf_mask, out_buf_mask;
            uint32_t max_slots;
            uint32_t conv_dim, stride_all, conv_stride, ssm_stride;
            float eps;
            uint32_t var_rows;
            uint32_t stream_off[64];
            uint32_t stream_cnt[64];
            uint32_t tree_fork_pack, tree_start_pack;
            uint32_t row_map[4];
        } gp{
            0u, 1u, 0u, 0u, 0ull, 0ull, MAX_SLOTS,
            Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_IN_ALL_DIM,
            3u * Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_V_HEADS * 128u * 128u,
            Mimo9BConfig::RMS_EPS, 9u, {}, {}, 0u, 0u, {0,0,0,0}
        };
        uint32_t n_rag = 0u;
        for (uint32_t i = 0u; i < B_streams; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            if (slots_[s].pending_gdn_commit == 0u) continue;
            if (slots_[s].pending_gdn_use_map) {
                enc_gdn_commit_prefix(s, slots_[s].pending_gdn_commit, slots_[s].pending_gdn_row_off,
                                      true, slots_[s].pending_gdn_map);
                slots_[s].pending_gdn_commit = 0u;
                slots_[s].pending_gdn_use_map = false;
                continue;
            }
            if (slots_[s].gdn_buf) {
                gp.in_buf_mask  |= (1ull << s);
                gp.out_buf_mask |= (1ull << s);
            }
            gp.stream_off[n_rag] = slots_[s].pending_gdn_row_off;
            gp.stream_cnt[n_rag] = (slots_[s].pending_gdn_commit & 0xFFFFu) | (s << 16);
            slots_[s].pending_gdn_commit = 0u;
            ++n_rag;
        }
        if (n_rag == 0u) return;
        gp.B = n_rag;
        uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
        for (uint32_t gi = 0u; gi < Mimo9BConfig::NUM_GDN_LAYERS; ++gi) {
            mm_enc_set_pipeline(ctx_, p_gdn_conv_commit);
            mm_argtable_set_addr(at_, 0, ver_gdn_x[gi].gpu_addr);
            mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
            mm_argtable_set_addr(at_, 2, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 64, n_rag, 1, 128, 1, 1);

            mm_enc_set_pipeline(ctx_, p_gdn_rec_4dv);
            mm_argtable_set_addr(at_, 0, ver_gdn_q[gi].gpu_addr);
            mm_argtable_set_addr(at_, 1, ver_gdn_k[gi].gpu_addr);
            mm_argtable_set_addr(at_, 2, ver_gdn_v[gi].gpu_addr);
            mm_argtable_set_addr(at_, 3, ver_gdn_gb[gi].gpu_addr);
            mm_argtable_set_addr(at_, 4, gdn_ssm[gi].gpu_addr);
            mm_argtable_set_addr(at_, 5, gdn_ssm[gi].gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_slot_ids.gpu_addr);
            mm_argtable_set_addr(at_, 7, 0ull);
            mm_argtable_set_addr(at_, 8, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 32, 8u, n_rag, 128, 1, 1);
        }
        mm_enc_barrier(ctx_);
    }

    // ---- DFlash v1 Ingest & Draft Helpers ----
    void enc_dflash_ingest(uint32_t slot, uint32_t row_off, uint32_t count, uint32_t start_pos) {
        if (count == 0 || !W_.dflash.loaded) return;
        constexpr uint32_t H = Mimo9BConfig::H;
        const auto& DF = W_.dflash;
        uint32_t done = 0;
        while (done < count) {
            uint32_t c = std::min<uint32_t>(256u, count - done);
            uint32_t ro = row_off + done;
            uint32_t sp = start_pos + done;
            {
                struct { uint32_t B, H; } cp{c, H};
                mm_enc_set_pipeline(ctx_, p_df_concat8);
                for (uint32_t t = 0; t < Mimo9BConfig::DF_NUM_TAPS; ++t)
                    mm_argtable_set_addr(at_, t, sc_df_cap_h[t].gpu_addr + (uint64_t)ro * H * 2ull);
                mm_argtable_set_addr(at_, 8, sc_df_concat.gpu_addr);
                mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, c, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_linear(DF.fc, sc_df_concat.gpu_addr, 0, sc_df_ctx_h.gpu_addr, c, 1u, true);
            bool ing_h = (c >= 5u);
            enc_rmsnorm(sc_df_ctx_h.gpu_addr, DF.hidden_norm.gpu_addr, sc_df_ctx_h.gpu_addr, c, ing_h);

            struct { uint32_t cnt, slot, start_pos, ring_size, kv_heads; float rope_theta, eps; } ip{
                c, slot, sp, Mimo9BConfig::DF_RING, Mimo9BConfig::DF_KV_HEADS,
                Mimo9BConfig::ROPE_THETA, Mimo9BConfig::RMS_EPS};
            uint64_t ipa = mm_push_constants(ctx_, &ip, sizeof(ip));
            for (uint32_t l = 0; l < Mimo9BConfig::DF_LAYERS; ++l) {
                enc_q4_linear(DF.layers[l].k_view, sc_df_ctx_h.gpu_addr, 0, sc_df_ctx_k.gpu_addr, c, 1u, true, ing_h);
                enc_q4_linear(DF.layers[l].v_view, sc_df_ctx_h.gpu_addr, 0, sc_df_ctx_v.gpu_addr, c, 1u, true, ing_h);
                mm_enc_set_pipeline(ctx_, p_df_kv_ingest);
                mm_argtable_set_addr(at_, 0, sc_df_ctx_k.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_df_ctx_v.gpu_addr);
                mm_argtable_set_addr(at_, 2, DF.layers[l].k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, df_k_ring[l].gpu_addr);
                mm_argtable_set_addr(at_, 4, df_v_ring[l].gpu_addr);
                mm_argtable_set_addr(at_, 5, ipa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Mimo9BConfig::DF_KV_HEADS, c, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            done += c;
        }
    }

    void dflash_draft_streams(const int32_t* slot_list, const int32_t* anchors, const uint32_t* starts,
                              uint32_t B_streams, uint32_t BS) {
        const auto& DF = W_.dflash;
        uint32_t B_tot = B_streams * BS;
        uint32_t K = BS - 1u;
        uint32_t K_tot = B_streams * K;

        int32_t*  dtok = (int32_t*)sc_df_toks.cpu_ptr;
        int32_t*  dslt = (int32_t*)sc_df_slots.cpu_ptr;
        uint32_t* dpos = (uint32_t*)sc_df_pos.cpu_ptr;
        uint32_t* dctx = (uint32_t*)sc_df_ctxlens.cpu_ptr;
        for (uint32_t i = 0; i < B_streams; ++i) {
            int32_t s = slot_list[i];
            uint32_t cwin = std::min<uint32_t>((starts[i] > slots_[s].df_ctx_start) ? (starts[i] - slots_[s].df_ctx_start) : 0u, Mimo9BConfig::DF_RING);
            uint32_t packed_ctx = (starts[i] & 0x7FFFFu) | (cwin << 19);
            for (uint32_t k = 0; k < BS; ++k) {
                uint32_t row = i * BS + k;
                dtok[row] = (k == 0u) ? anchors[i] : (int32_t)Mimo9BConfig::DF_MASK_TOKEN;
                dslt[row] = s;
                dpos[row] = starts[i] + k;
                dctx[row] = packed_ctx;
            }
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        // Fold any deferred exact-repeat restores, FA tree copies, 3D ragged GDN commits & batched DFlash ingests!
        std::vector<uint32_t> release_after_cb;
        bool any_restore = false;
        for (uint32_t i = 0; i < B_streams; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            if (slots_[s].pending_restore_gs >= 0) {
                enc_restore_prefix_from_snap(s, slots_[s].pending_restore_gs, slots_[s].pending_restore_pos, slots_[s].pending_restore_df_len,
                                             slots_[s].pending_restore_fa_src_pg, slots_[s].pending_restore_fa_dst_pg, slots_[s].pending_restore_fa_rem);
                if (slots_[s].pending_restore_fa_src_pg != KV_INVALID_PG) {
                    release_after_cb.push_back(slots_[s].pending_restore_fa_src_pg);
                    slots_[s].pending_restore_fa_src_pg = KV_INVALID_PG;
                    slots_[s].pending_restore_fa_dst_pg = KV_INVALID_PG;
                    slots_[s].pending_restore_fa_rem = 0u;
                }
                slots_[s].pending_restore_gs = -1;
                any_restore = true;
            }
        }
        if (any_restore) mm_enc_barrier(ctx_);
        enc_gdn_commit_ragged(slot_list, B_streams);
        uint32_t ing_tot = 0u;
        uint32_t* ing_rows  = (uint32_t*)sc_df_ing_rows.cpu_ptr;
        int32_t*  ing_slots = (int32_t*)sc_df_ing_slots.cpu_ptr;
        uint32_t* ing_pos   = (uint32_t*)sc_df_ing_pos.cpu_ptr;
        for (uint32_t i = 0; i < B_streams; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            if (slots_[s].pending_fa_copy_cnt > 0) {
                enc_fa_tree_copy(s, slots_[s].pending_fa_src_pos, slots_[s].pending_fa_dst_pos, slots_[s].pending_fa_copy_cnt);
                slots_[s].pending_fa_copy_cnt = 0;
            }
            if (slots_[s].pending_df_cnt > 0) {
                if (B_streams == 1u && !slots_[s].pending_df_use_map) {
                    enc_dflash_ingest(s, slots_[s].pending_df_row_off, slots_[s].pending_df_cnt, slots_[s].pending_df_pos);
                } else {
                    for (uint32_t j = 0; j < slots_[s].pending_df_cnt && ing_tot < MAX_DF_CAP_ROWS; ++j) {
                        ing_rows[ing_tot]  = slots_[s].pending_df_use_map ? slots_[s].pending_df_rows[j] : (slots_[s].pending_df_row_off + j);
                        ing_slots[ing_tot] = (int32_t)s;
                        ing_pos[ing_tot]   = slots_[s].pending_df_pos + j;
                        ++ing_tot;
                    }
                }
                slots_[s].pending_df_cnt = 0;
                slots_[s].pending_df_use_map = false;
            }
        }
        if (ing_tot > 0u) {
            // Move 37 R6: Chunked 256-row batched Q4_0 ingest across up to 16 streams (0 extra RAM!)
            for (uint32_t done = 0u; done < ing_tot; done += 256u) {
                uint32_t c = std::min<uint32_t>(256u, ing_tot - done);
                struct { uint32_t B, H; } cp{c, Mimo9BConfig::H};
                mm_enc_set_pipeline(ctx_, p_df_concat8_gather);
                for (uint32_t t = 0; t < Mimo9BConfig::DF_NUM_TAPS; ++t)
                    mm_argtable_set_addr(at_, t, sc_df_cap_h[t].gpu_addr);
                mm_argtable_set_addr(at_, 8, sc_df_ing_rows.gpu_addr + (uint64_t)done * 4ull);
                mm_argtable_set_addr(at_, 9, sc_df_concat.gpu_addr);
                mm_argtable_set_addr(at_, 10, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, c, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                enc_q4_linear(DF.fc, sc_df_concat.gpu_addr, 0, sc_df_ctx_h.gpu_addr, c, 1u, true);
                bool ing_h = (c >= 5u);
                enc_rmsnorm(sc_df_ctx_h.gpu_addr, DF.hidden_norm.gpu_addr, sc_df_ctx_h.gpu_addr, c, ing_h);
                struct { uint32_t cnt, slot, start_pos, ring_size, kv_heads; float rope_theta, eps; } ip{
                    c, 0u, 0u, Mimo9BConfig::DF_RING, Mimo9BConfig::DF_KV_HEADS,
                    Mimo9BConfig::ROPE_THETA, Mimo9BConfig::RMS_EPS};
                uint64_t ipa = mm_push_constants(ctx_, &ip, sizeof(ip));
                for (uint32_t l = 0; l < Mimo9BConfig::DF_LAYERS; ++l) {
                    enc_q4_linear(DF.layers[l].k_view, sc_df_ctx_h.gpu_addr, 0, sc_df_ctx_k.gpu_addr, c, 1u, true, ing_h);
                    enc_q4_linear(DF.layers[l].v_view, sc_df_ctx_h.gpu_addr, 0, sc_df_ctx_v.gpu_addr, c, 1u, true, ing_h);
                    mm_enc_set_pipeline(ctx_, p_df_kv_ingest_bat);
                    mm_argtable_set_addr(at_, 0, sc_df_ctx_k.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_df_ctx_v.gpu_addr);
                    mm_argtable_set_addr(at_, 2, DF.layers[l].k_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_df_ing_slots.gpu_addr + (uint64_t)done * 4ull);
                    mm_argtable_set_addr(at_, 4, sc_df_ing_pos.gpu_addr + (uint64_t)done * 4ull);
                    mm_argtable_set_addr(at_, 5, df_k_ring[l].gpu_addr);
                    mm_argtable_set_addr(at_, 6, df_v_ring[l].gpu_addr);
                    mm_argtable_set_addr(at_, 7, ipa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Mimo9BConfig::DF_KV_HEADS, c, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
            }
        }

        enc_embed(sc_df_toks.gpu_addr, sc_df_x.gpu_addr, B_tot);

        struct { uint32_t B_tot, BS, q_heads, kv_heads, qkv_dim; float rope_theta, eps; } bpp{
            B_tot, BS, Mimo9BConfig::DF_Q_HEADS, Mimo9BConfig::DF_KV_HEADS, Mimo9BConfig::DF_QKV_DIM,
            Mimo9BConfig::ROPE_THETA, Mimo9BConfig::RMS_EPS};
        uint64_t bppa = mm_push_constants(ctx_, &bpp, sizeof(bpp));

        bool df_half = (B_tot >= 5u);
        struct { uint32_t B_tot, BS, q_heads, kv_heads, ring_size; float scale; } sdp{
            B_tot, BS | (df_half ? 0x10000u : 0u), Mimo9BConfig::DF_Q_HEADS, Mimo9BConfig::DF_KV_HEADS, Mimo9BConfig::DF_RING, 0.0883883476f};
        uint64_t sdpa = mm_push_constants(ctx_, &sdp, sizeof(sdp));

        for (uint32_t l = 0; l < Mimo9BConfig::DF_LAYERS; ++l) {
            const auto& dl = DF.layers[l];
            enc_rmsnorm(sc_df_x.gpu_addr, dl.input_norm.gpu_addr, sc_df_xn.gpu_addr, B_tot, df_half);
            enc_q4_linear(dl.qkv_proj, sc_df_xn.gpu_addr, 0, sc_df_qkv.gpu_addr, B_tot, 1u, true, df_half);

            mm_enc_set_pipeline(ctx_, p_df_blk_prep);
            mm_argtable_set_addr(at_, 0, sc_df_qkv.gpu_addr);
            mm_argtable_set_addr(at_, 1, dl.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, dl.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_df_pos.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_df_q.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_df_k.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_df_v.gpu_addr);
            mm_argtable_set_addr(at_, 7, bppa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Mimo9BConfig::DF_Q_HEADS + Mimo9BConfig::DF_KV_HEADS, B_tot, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_df_sdpa_gqa4);
            mm_argtable_set_addr(at_, 0, sc_df_q.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_df_k.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_df_v.gpu_addr);
            mm_argtable_set_addr(at_, 3, df_k_ring[l].gpu_addr);
            mm_argtable_set_addr(at_, 4, df_v_ring[l].gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_df_slots.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_df_ctxlens.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_df_ao.gpu_addr);
            mm_argtable_set_addr(at_, 8, sdpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Mimo9BConfig::DF_KV_HEADS, B_tot, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            enc_q4_linear(dl.o_proj, sc_df_ao.gpu_addr, sc_df_x.gpu_addr, sc_df_x.gpu_addr, B_tot, 3u, true, df_half);

            bool l5_trunc = (df_l5_trunc_ != 0u && l + 1u == Mimo9BConfig::DF_LAYERS);
            uint32_t mlp_rows = B_tot;
            uint64_t mlp_x_addr = sc_df_x.gpu_addr;
            if (l5_trunc) {
                struct { uint32_t S, BS, H; } gp{B_streams, BS, Mimo9BConfig::H};
                mm_enc_set_pipeline(ctx_, p_df_gather_pred);
                mm_argtable_set_addr(at_, 0, sc_df_x.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_df_pred_h.gpu_addr);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                mlp_rows = K_tot;
                mlp_x_addr = sc_df_pred_h.gpu_addr;
            }
            bool mlp_half = df_half && (mlp_rows > 4u);
            enc_rmsnorm(mlp_x_addr, dl.post_norm.gpu_addr, sc_df_xn.gpu_addr, mlp_rows, mlp_half);
            if (mlp_half && mlp_rows <= 128u) {
                uint32_t sk_df = (mlp_rows > 64u) ? 2u : splitk_wide_;
                struct { uint32_t M, N, K, flags, split_k; } sp{mlp_rows, dl.gate_up.N, dl.gate_up.K, 1u, sk_df};
                uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                bool use_bn64 = (mlp_rows > 16u);
                MMPipeline* pl = use_bn64
                    ? ((mlp_rows <= 32u) ? p_q4_bn64_bk64_sk_m32 : ((mlp_rows <= 64u) ? p_q4_bn64_bk64_sk_m64 : p_q4_bn64_bk64_sk_m128))
                    : ((mlp_rows <= 8u)  ? p_q4_bn32_sk_m8       : p_q4_bn32_sk_m16);
                mm_enc_set_pipeline(ctx_, pl);
                mm_argtable_set_addr(at_, 0, sc_df_xn.gpu_addr);
                mm_argtable_set_addr(at_, 1, dl.gate_up.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, dl.gate_up.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_splitk_part.gpu_addr);
                mm_argtable_set_addr(at_, 4, spa);
                mm_enc_set_argtable(ctx_, at_);
                uint32_t gx = use_bn64 ? ((dl.gate_up.N + 63u) >> 6) : ((dl.gate_up.N + 31u) >> 5);
                mm_enc_dispatch_tg(ctx_, gx, 1, sk_df, 128, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_splitk_reduce_gu_silu);
                mm_argtable_set_addr(at_, 0, sc_splitk_part.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_df_act.gpu_addr);
                mm_argtable_set_addr(at_, 2, spa);
                mm_enc_set_argtable(ctx_, at_);
                uint32_t tot4 = mlp_rows * (Mimo9BConfig::DF_INTER >> 2);
                mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                enc_q4_linear(dl.gate_up, sc_df_xn.gpu_addr, 0, sc_df_gu.gpu_addr, mlp_rows, 1u, true, mlp_half);
                struct { uint32_t M, I; } srp2{mlp_rows, Mimo9BConfig::DF_INTER};
                mm_enc_set_pipeline(ctx_, mlp_half ? p_silu_rows_h16 : p_silu_rows);
                mm_argtable_set_addr(at_, 0, sc_df_gu.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_df_act.gpu_addr);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &srp2, sizeof(srp2)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, ((Mimo9BConfig::DF_INTER >> 2) + 255u) >> 8, mlp_rows, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_linear(dl.down_proj, sc_df_act.gpu_addr, mlp_x_addr, mlp_x_addr, mlp_rows, 3u, true, mlp_half);
        }

        // Gather prediction rows [1..BS-1] for each stream (skip if already gathered before layer-5 MLP!)
        if (!df_l5_trunc_) {
            struct { uint32_t S, BS, H; } gp{B_streams, BS, Mimo9BConfig::H};
            mm_enc_set_pipeline(ctx_, p_df_gather_pred);
            mm_argtable_set_addr(at_, 0, sc_df_x.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_df_pred_h.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        bool pruned = (df_prune_v_ > 0 && df_prune_v_ < Mimo9BConfig::VOCAB_SIZE - 320u);
        uint32_t v_eff = pruned ? (df_prune_v_ + 320u) : Mimo9BConfig::VOCAB_SIZE;
        enc_rmsnorm(sc_df_pred_h.gpu_addr, DF.norm.gpu_addr, sc_df_pred_h.gpu_addr, K_tot, pruned);

        if (pruned) {
            struct { uint32_t M, V_head, V_tail, V_tail_off, K; } plp{
                K_tot, df_prune_v_, 320u, Mimo9BConfig::VOCAB_SIZE - 320u, Mimo9BConfig::H};
            MMPipeline* plm = (K_tot <= 8) ? p_draft_lm_hnax_m8 : ((K_tot <= 16) ? p_draft_lm_hnax_m16 : ((K_tot <= 32) ? p_draft_lm_hnax_m32 : ((K_tot <= 64) ? p_draft_lm_hnax_m64 : p_draft_lm_hnax_m128)));
            uint32_t gy = (K_tot > 128u) ? ((K_tot + 127u) >> 7) : 1u;
            mm_enc_set_pipeline(ctx_, plm);
            mm_argtable_set_addr(at_, 0, sc_df_pred_h.gpu_addr);
            mm_argtable_set_addr(at_, 1, W_.lm_head.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, W_.lm_head.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, W_.lm_head.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_df_logits.gpu_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &plp, sizeof(plp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (v_eff + 15u) >> 4, gy, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        } else {
            enc_linear(W_.lm_head, sc_df_pred_h.gpu_addr, 0, sc_df_logits.gpu_addr, K_tot, 0u, true);
        }

        {
            uint32_t chunks = (v_eff + 1023u) / 1024u;
            struct { uint32_t B, V, chunks; } tp{K_tot, v_eff, chunks};
            uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
            mm_enc_set_pipeline(ctx_, p_topk16_s1);
            mm_argtable_set_addr(at_, 0, sc_df_logits.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_df_topk_pv.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_df_topk_pi.gpu_addr);
            mm_argtable_set_addr(at_, 3, tpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, chunks, K_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_topk16_s2);
            mm_argtable_set_addr(at_, 0, sc_df_topk_pv.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_df_topk_pi.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_df_topk_val.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_df_topk_id.gpu_addr);
            mm_argtable_set_addr(at_, 4, tpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        for (uint32_t pg : release_after_cb) kv_release_one(pg);

        if (pruned) {
            int32_t* ids = (int32_t*)sc_df_topk_id.cpu_ptr;
            uint32_t v_tail_off = Mimo9BConfig::VOCAB_SIZE - 320u;
            for (uint32_t i = 0; i < K_tot * 16u; ++i) {
                if ((uint32_t)ids[i] >= df_prune_v_) ids[i] = (int32_t)(v_tail_off + ((uint32_t)ids[i] - df_prune_v_));
            }
        }
    }

    // ---- MTP step helper ----
    void enc_mtp_step(uint64_t h_in_addr, uint32_t B, bool is_prefill, uint32_t start_pos, uint32_t slot,
                      bool compute_logits, uint64_t tok_ids_override = 0, uint64_t pos_ids_override = 0,
                      bool use_pruned_greedy = false, uint32_t draft_out_idx = 0,
                      uint64_t slot_ids_override = 0, uint32_t batch_stride_a = 0, uint32_t batch_off_a = 0,
                      uint64_t batch_out_b_addr = 0) {
        struct { uint32_t R, H; float eps; } mp{B, Mimo9BConfig::H, Mimo9BConfig::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_mtp_norm_cat);
        mm_argtable_set_addr(at_, 0, tok_ids_override ? tok_ids_override : sc_mtp_toks.gpu_addr);
        mm_argtable_set_addr(at_, 1, W_.embed_tokens.gpu_addr);
        mm_argtable_set_addr(at_, 2, h_in_addr);
        mm_argtable_set_addr(at_, 3, W_.mtp.pre_fc_norm_emb.gpu_addr);
        mm_argtable_set_addr(at_, 4, W_.mtp.pre_fc_norm_hid.gpu_addr);
        mm_argtable_set_addr(at_, 5, sc_mtp_in2h.gpu_addr);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &mp, sizeof(mp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        enc_q8_linear(W_.mtp.fc_q8, sc_mtp_in2h.gpu_addr, 0, sc_mtp_h.gpu_addr, B, 1u, true);

        const auto& ml = W_.mtp.layer0;
        enc_rmsnorm(sc_mtp_h.gpu_addr, ml.attn_norm.gpu_addr, sc_norm.gpu_addr, B);
        enc_fa_layer(ml.fa, kv_mtp_k, kv_mtp_v, sc_norm.gpu_addr, sc_mtp_h.gpu_addr, B, is_prefill, start_pos, slot, pos_ids_override, slot_ids_override);
        enc_rmsnorm(sc_mtp_h.gpu_addr, ml.ffn_norm.gpu_addr, sc_norm.gpu_addr, B);
        enc_mlp_block(ml.mlp, sc_norm.gpu_addr, sc_mtp_h.gpu_addr, B);

        if (compute_logits) {
            enc_rmsnorm(sc_mtp_h.gpu_addr, W_.mtp.norm.gpu_addr, sc_norm.gpu_addr, B);
            if (use_pruned_greedy && B == 1 && draft_v_head_ > 0 && draft_v_head_ < Mimo9BConfig::VOCAB_SIZE - 320u) {
                uint32_t v_head = draft_v_head_, v_tail = 320u, v_tail_off = Mimo9BConfig::VOCAB_SIZE - v_tail;
                uint32_t v_tot = v_head + v_tail;
                struct { uint32_t V_head, V_tail, V_tail_off, K; } dlp{v_head, v_tail, v_tail_off, Mimo9BConfig::H};
                mm_enc_set_pipeline(ctx_, p_draft_lm);
                mm_argtable_set_addr(at_, 0, sc_norm.gpu_addr);
                mm_argtable_set_addr(at_, 1, W_.lm_head.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, W_.lm_head.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, W_.lm_head.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &dlp, sizeof(dlp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (v_tot + 7u) >> 3, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                struct { uint32_t B, V, blocks; } ap{1u, v_tot, ARGMAX_BLOCKS};
                mm_enc_set_pipeline(ctx_, p_argmax_s1);
                mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_blk_val.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_blk_idx.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, ARGMAX_BLOCKS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                struct { uint32_t V_head, V_tail, V_tail_off, blocks, out_idx; } d2p{v_head, v_tail, v_tail_off, ARGMAX_BLOCKS, draft_out_idx};
                mm_enc_set_pipeline(ctx_, p_draft_arg2);
                mm_argtable_set_addr(at_, 0, sc_blk_val.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_blk_idx.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_tok_ids.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &d2p, sizeof(d2p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else if (use_pruned_greedy && B > 1 && batch_stride_a > 0) {
                uint32_t v_head = (draft_v_head_ > 0 && draft_v_head_ < Mimo9BConfig::VOCAB_SIZE - 320u) ? draft_v_head_ : 151680u;
                uint32_t v_tail = 320u, v_tail_off = Mimo9BConfig::VOCAB_SIZE - v_tail;
                uint32_t v_tot = v_head + v_tail;
                struct { uint32_t M, V_head, V_tail, V_tail_off, K; } plp{B, v_head, v_tail, v_tail_off, Mimo9BConfig::H};
                mm_enc_set_pipeline(ctx_, (B <= 8) ? p_draft_lm_nax_m8 : p_draft_lm_nax_m16);
                mm_argtable_set_addr(at_, 0, sc_norm.gpu_addr);
                mm_argtable_set_addr(at_, 1, W_.lm_head.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, W_.lm_head.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, W_.lm_head.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &plp, sizeof(plp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (v_tot + 63u) >> 6, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                struct { uint32_t B, V, blocks; } ap{B, v_tot, ARGMAX_BLOCKS};
                mm_enc_set_pipeline(ctx_, p_argmax_s1);
                mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_blk_val.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_blk_idx.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, ARGMAX_BLOCKS, B, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                struct { uint32_t B, V_head, V_tail, V_tail_off, blocks, stride_a, off_a; } bp{
                    B, v_head, v_tail, v_tail_off, ARGMAX_BLOCKS, batch_stride_a, batch_off_a};
                mm_enc_set_pipeline(ctx_, p_draft_arg2_batch);
                mm_argtable_set_addr(at_, 0, sc_blk_val.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_blk_idx.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_tok_ids.gpu_addr);
                mm_argtable_set_addr(at_, 3, batch_out_b_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &bp, sizeof(bp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                enc_linear(W_.lm_head, sc_norm.gpu_addr, 0, sc_logits.gpu_addr, B, 0u, true);
                enc_argmax(sc_logits.gpu_addr, B);
            }
        }
    }

    // ---- Sampling & Lossless Rejection Helpers ----
    static FilteredDist build_filtered_dist(const float* logits, uint32_t V, float temp, int32_t top_k, float top_p, int32_t known_argmax = -1) {
        FilteredDist d;
        float max_v = -1e38f;
        if (known_argmax >= 0 && (uint32_t)known_argmax < V) {
            max_v = logits[known_argmax];
        } else {
            uint32_t i = 0;
#if defined(__aarch64__)
            float32x4_t vm0 = vdupq_n_f32(-1e38f), vm1 = vm0, vm2 = vm0, vm3 = vm0;
            for (; i + 16u <= V; i += 16u) {
                vm0 = vmaxq_f32(vm0, vld1q_f32(logits + i));
                vm1 = vmaxq_f32(vm1, vld1q_f32(logits + i + 4u));
                vm2 = vmaxq_f32(vm2, vld1q_f32(logits + i + 8u));
                vm3 = vmaxq_f32(vm3, vld1q_f32(logits + i + 12u));
            }
            max_v = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
#endif
            for (; i < V; ++i) if (logits[i] > max_v) max_v = logits[i];
        }
        float inv_t = 1.0f / std::max(temp, 1e-4f);
        uint32_t k_lim = (top_k > 0 && (uint32_t)top_k < V) ? (uint32_t)top_k : std::min<uint32_t>(V, 256u);
        thread_local std::vector<std::pair<float, int32_t>> cand;
        cand.clear();
        if (cand.capacity() < k_lim + 64u) cand.reserve(k_lim + 64u);
        float thresh = max_v - 18.0f * std::max(temp, 0.1f);
        uint32_t j = 0;
#if defined(__aarch64__)
        float32x4_t vt = vdupq_n_f32(thresh);
        for (; j + 16u <= V; j += 16u) {
            uint32x4_t c0 = vcgeq_f32(vld1q_f32(logits + j),      vt);
            uint32x4_t c1 = vcgeq_f32(vld1q_f32(logits + j + 4u), vt);
            uint32x4_t c2 = vcgeq_f32(vld1q_f32(logits + j + 8u), vt);
            uint32x4_t c3 = vcgeq_f32(vld1q_f32(logits + j + 12u),vt);
            uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
            if (vmaxvq_u32(any)) {
                for (uint32_t k = 0; k < 16u; ++k)
                    if (logits[j + k] >= thresh) cand.emplace_back(logits[j + k], (int32_t)(j + k));
            }
        }
#endif
        for (; j < V; ++j) {
            if (logits[j] >= thresh) cand.emplace_back(logits[j], (int32_t)j);
        }
        if (cand.empty()) cand.emplace_back(max_v, 0);
        if (cand.size() > k_lim) {
            std::nth_element(cand.begin(), cand.begin() + k_lim, cand.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.resize(k_lim);
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        double sum = 0.0;
        d.items.reserve(cand.size());
        for (const auto& kv : cand) {
            double p = std::exp((double)(kv.first - max_v) * (double)inv_t);
            d.items.emplace_back(kv.second, (float)p);
            sum += p;
        }
        float inv_s = (float)(1.0 / sum);
        for (auto& kv : d.items) kv.second *= inv_s;

        if (top_p < 0.9999f && d.items.size() > 1) {
            double cum = 0.0;
            size_t keep = 0;
            for (size_t j = 0; j < d.items.size(); ++j) {
                cum += d.items[j].second;
                keep = j + 1;
                if (cum >= top_p) break;
            }
            d.items.resize(keep);
            double rsum = 0.0;
            for (const auto& kv : d.items) rsum += kv.second;
            float ri = (float)(1.0 / rsum);
            for (auto& kv : d.items) kv.second *= ri;
        }
        return d;
    }

    static float dist_prob(const FilteredDist& d, int32_t tok) {
        for (const auto& kv : d.items) if (kv.first == tok) return kv.second;
        return 0.0f;
    }

    static int32_t sample_dist(const FilteredDist& d, SamplingParams& sp) {
        double u = sp.rand01(), acc = 0.0;
        for (const auto& kv : d.items) {
            acc += kv.second;
            if (u <= acc) return kv.first;
        }
        return d.items.back().first;
    }

    static FilteredDist build_residual_dist(const FilteredDist& p, const FilteredDist& q) {
        FilteredDist r;
        r.items.reserve(p.items.size());
        double sum = 0.0;
        for (const auto& kv : p.items) {
            float diff = kv.second - dist_prob(q, kv.first);
            if (diff > 0.0f) { r.items.emplace_back(kv.first, diff); sum += diff; }
        }
        if (sum <= 1e-12) return p;
        float inv = (float)(1.0 / sum);
        for (auto& kv : r.items) kv.second *= inv;
        return r;
    }

    static int32_t sample_residual(const FilteredDist& p, const FilteredDist& q, SamplingParams& sp) {
        auto r = build_residual_dist(p, q);
        return sample_dist(r, sp);
    }

    FilteredDist build_filtered_dist_from_topk(uint32_t row, uint32_t stride_k, uint32_t use_k, float temp, float top_p) const {
        FilteredDist d;
        const float*   tv = (const float*)sc_topk_out_val.cpu_ptr + (uint64_t)row * stride_k;
        const int32_t* ti = (const int32_t*)sc_topk_out_id.cpu_ptr + (uint64_t)row * stride_k;
        uint32_t K = std::min(use_k, stride_k);
        if (K == 0u) return d;
        float max_v = tv[0];
        float inv_t = 1.0f / std::max(temp, 1e-5f);
        d.items.reserve(K);
        double sum = 0.0;
        for (uint32_t i = 0u; i < K; ++i) {
            float w = std::exp((tv[i] - max_v) * inv_t);
            d.items.emplace_back(ti[i], w);
            sum += w;
        }
        float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
        for (auto& kv : d.items) kv.second *= inv_s;
        if (top_p > 0.0f && top_p < 0.9999f && d.items.size() > 1u) {
            double cum = 0.0;
            size_t keep = 0;
            for (; keep < d.items.size(); ++keep) {
                cum += d.items[keep].second;
                if (cum >= (double)top_p) { ++keep; break; }
            }
            if (keep < 1) keep = 1;
            d.items.resize(keep);
            double ren = 0.0;
            for (const auto& kv : d.items) ren += kv.second;
            float ri = (ren > 0.0) ? (float)(1.0 / ren) : 1.0f;
            for (auto& kv : d.items) kv.second *= ri;
        }
        return d;
    }

    int32_t sample_row(uint32_t row, SamplingParams& sp, uint32_t gpu_topk_K = 0u) {
        if (sp.temperature <= 1e-5f) return ((const int32_t*)sc_argmax_out.cpu_ptr)[row];
        if (gpu_topk_K >= 1u && sp.top_k >= 1 && (uint32_t)sp.top_k <= gpu_topk_K) {
            auto d = build_filtered_dist_from_topk(row, gpu_topk_K, (uint32_t)sp.top_k, sp.temperature, sp.top_p);
            return sample_dist(d, sp);
        }
        const float* lg = (const float*)sc_logits.cpu_ptr + (uint64_t)row * Mimo9BConfig::VOCAB_SIZE;
        int32_t am = ((const int32_t*)sc_argmax_out.cpu_ptr)[row];
        auto d = build_filtered_dist(lg, Mimo9BConfig::VOCAB_SIZE, sp.temperature, sp.top_k, sp.top_p, am);
        return sample_dist(d, sp);
    }

    // Move 37 R9: Longest-Suffix-Match (16..6-gram) Prompt/History Lookup Hybrid with match_len output
    static uint32_t find_ngram_draft(const std::vector<int32_t>& hist, int32_t* out, uint32_t max_k,
                                     uint32_t min_ng = 6u, uint32_t* match_len_out = nullptr) {
        if (match_len_out) *match_len_out = 0u;
        size_t n = hist.size();
        if (n < 16 || max_k < 6u) return 0u;
        size_t lo_bound = (n > 8192) ? (n - 8192) : 0;
        const int32_t* h = hist.data();
        for (size_t ng : {(size_t)16, (size_t)12, (size_t)10, (size_t)8, (size_t)7, (size_t)6}) {
            if (ng < min_ng) break;
            if (n <= ng + 6) continue;
            int32_t last0 = h[n - 1];
            int32_t last1 = h[n - 2];
            size_t end_i = n - ng - 1;
            for (size_t i = end_i; ; --i) {
                if (h[i + ng - 1] == last0 && h[i + ng - 2] == last1) {
                    bool ok = true;
                    for (size_t j = 0; j + 2 < ng; ++j) {
                        if (h[i + j] != h[n - ng + j]) { ok = false; break; }
                    }
                    if (ok) {
                        size_t avail = n - (i + ng);
                        uint32_t k = (uint32_t)std::min<size_t>(avail, max_k);
                        if (k >= 6u) {
                            for (uint32_t c = 0u; c < k; ++c) out[c] = h[i + ng + c];
                            if (match_len_out) *match_len_out = (uint32_t)ng;
                            return k;
                        }
                    }
                }
                if (i == lo_bound) break;
            }
        }
        return 0u;
    }

    // ---- Paged FA KV Pool & Copy-on-Write Manager ----
    uint32_t kv_total_pages() const { return kv_pool_pages_; }
    uint32_t kv_free_page_count() const { return (uint32_t)kv_free_pages_.size(); }

    void kv_set_slot_pt(uint32_t slot, uint32_t pi, uint32_t pg) {
        if (slot < MAX_SLOTS && pi < max_pages_per_slot_) {
            ((uint32_t*)sc_fa_page_table.cpu_ptr)[(size_t)slot * max_pages_per_slot_ + pi] = pg;
        }
    }

    void kv_release_one(uint32_t pg) {
        if (pg < kv_pool_pages_ && kv_page_ref_[pg] > 0u) {
            if (--kv_page_ref_[pg] == 0u) kv_free_pages_.push_back(pg);
        }
    }

    void kv_release_pages(std::vector<uint32_t>& pages) {
        for (uint32_t pg : pages) kv_release_one(pg);
        pages.clear();
    }

    void kv_finish_cow_copies(std::vector<KvPageCopy>& copies) {
        for (const auto& c : copies) kv_release_one(c.src_pg);
        copies.clear();
    }

    void enc_copy_kv_page_prefix(uint32_t src_pg, uint32_t dst_pg, uint32_t n_tok) {
        if (n_tok == 0u || src_pg == dst_pg || src_pg >= kv_pool_pages_ || dst_pg >= kv_pool_pages_) return;
        uint32_t cnt = std::min<uint32_t>(n_tok, KV_PAGE_SIZE);
        size_t page_b = (size_t)Mimo9BConfig::FA_KV_HEADS * KV_PAGE_SIZE * Mimo9BConfig::FA_HEAD_DIM * 2ull;
        size_t head_b = (size_t)KV_PAGE_SIZE * Mimo9BConfig::FA_HEAD_DIM * 2ull;
        size_t copy_b = (size_t)cnt * Mimo9BConfig::FA_HEAD_DIM * 2ull;
        for (uint32_t fi = 0; fi < Mimo9BConfig::NUM_FA_LAYERS; ++fi) {
            for (uint32_t h = 0; h < Mimo9BConfig::FA_KV_HEADS; ++h) {
                size_t sb = (size_t)src_pg * page_b + (size_t)h * head_b;
                size_t db = (size_t)dst_pg * page_b + (size_t)h * head_b;
                mm_enc_copy_buf(ctx_, kv_fa_k[fi].buf, kv_fa_k[fi].offset + sb,
                                kv_fa_k[fi].buf, kv_fa_k[fi].offset + db, copy_b);
                mm_enc_copy_buf(ctx_, kv_fa_v[fi].buf, kv_fa_v[fi].offset + sb,
                                kv_fa_v[fi].buf, kv_fa_v[fi].offset + db, copy_b);
            }
        }
        if (kv_mtp_k.buf != nullptr) {
            for (uint32_t h = 0; h < Mimo9BConfig::FA_KV_HEADS; ++h) {
                size_t sb = (size_t)src_pg * page_b + (size_t)h * head_b;
                size_t db = (size_t)dst_pg * page_b + (size_t)h * head_b;
                mm_enc_copy_buf(ctx_, kv_mtp_k.buf, kv_mtp_k.offset + sb,
                                kv_mtp_k.buf, kv_mtp_k.offset + db, copy_b);
                mm_enc_copy_buf(ctx_, kv_mtp_v.buf, kv_mtp_v.offset + sb,
                                kv_mtp_v.buf, kv_mtp_v.offset + db, copy_b);
            }
        }
    }

    bool kv_evict_lru_prefix(int32_t protect_gs = -1) {
        int vic_i = -1;
        uint64_t best_lru = UINT64_MAX;
        for (size_t i = 0; i < prefix_cache_.size(); ++i) {
            if (prefix_cache_[i].gpu_slot == protect_gs) continue;
            if (prefix_cache_[i].lru_tick < best_lru) {
                best_lru = prefix_cache_[i].lru_tick;
                vic_i = (int)i;
            }
        }
        if (vic_i < 0) return false;
        int32_t gs = prefix_cache_[vic_i].gpu_slot;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            if (slots_[s].pending_restore_gs == gs) flush_slot_pending(s);
        }
        kv_release_pages(prefix_cache_[vic_i].fa_pages);
        prefix_cache_.erase(prefix_cache_.begin() + vic_i);
        return true;
    }

    void kv_clear_prefix_cache() {
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            if (slots_[s].pending_restore_gs >= 0) flush_slot_pending(s);
        }
        for (auto& sn : prefix_cache_) kv_release_pages(sn.fa_pages);
        prefix_cache_.clear();
    }

    bool kv_evict_inactive_slot(int32_t protect_slot = -1) {
        int vic_s = -1;
        uint64_t best_lru = UINT64_MAX;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            if ((int32_t)s == protect_slot || slots_[s].active || slots_[s].fa_pages.empty()) continue;
            if (slots_[s].last_used_tick < best_lru) {
                best_lru = slots_[s].last_used_tick;
                vic_s = (int)s;
            }
        }
        if (vic_s < 0) return false;
        slot_reset((uint32_t)vic_s, false);
        return true;
    }

    uint32_t kv_alloc_page(int32_t protect_gs = -1, int32_t protect_slot = -1) {
        while (kv_free_pages_.empty()) {
            if (kv_evict_lru_prefix(protect_gs)) continue;
            if (kv_evict_inactive_slot(protect_slot)) continue;
            return KV_INVALID_PG;
        }
        uint32_t pg = kv_free_pages_.back();
        kv_free_pages_.pop_back();
        kv_page_ref_[pg] = 1u;
        return pg;
    }

    uint32_t available_kv_pages() const {
        std::vector<uint8_t> pinned(kv_pool_pages_, 0u);
        uint32_t active_unique = 0u;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            if (!slots_[s].active) continue;
            for (uint32_t pg : slots_[s].fa_pages) {
                if (pg < kv_pool_pages_ && !pinned[pg]) { pinned[pg] = 1u; ++active_unique; }
            }
            uint32_t pr = slots_[s].pending_restore_fa_src_pg;
            if (pr < kv_pool_pages_ && !pinned[pr]) { pinned[pr] = 1u; ++active_unique; }
        }
        return (active_unique < kv_pool_pages_) ? (kv_pool_pages_ - active_unique) : 0u;
    }

    bool kv_ensure_writable(uint32_t slot, uint32_t start_pos, uint32_t end_pos,
                            std::vector<KvPageCopy>& cow_copies,
                            int32_t protect_gs = -1, int32_t protect_slot = -1) {
        if (end_pos == 0u || end_pos <= start_pos) return true;
        if (slot >= MAX_SLOTS || end_pos > max_ctx_) return false;
        uint32_t p_first = start_pos >> KV_PAGE_SHIFT;
        uint32_t p_last  = (end_pos - 1u) >> KV_PAGE_SHIFT;
        auto& spg = slots_[slot].fa_pages;
        if (spg.size() <= p_last) {
            size_t old_sz = spg.size();
            spg.resize(p_last + 1u, KV_INVALID_PG);
            for (size_t pi = old_sz; pi <= p_last; ++pi) kv_set_slot_pt(slot, (uint32_t)pi, KV_INVALID_PG);
        }
        for (uint32_t pi = p_first; pi <= p_last; ++pi) {
            uint32_t cur = spg[pi];
            if (cur == KV_INVALID_PG) {
                uint32_t np = kv_alloc_page(protect_gs, protect_slot);
                if (np == KV_INVALID_PG) return false;
                spg[pi] = np;
                kv_set_slot_pt(slot, pi, np);
            } else if (kv_page_ref_[cur] > 1u) {
                uint32_t np = kv_alloc_page(protect_gs, protect_slot);
                if (np == KV_INVALID_PG) return false;
                uint32_t rem = (pi == p_first) ? (start_pos & KV_PAGE_MASK) : 0u;
                if (rem > 0u) {
                    // Keep ref on `cur` until GPU copy completes (released by kv_finish_cow_copies!)
                    cow_copies.push_back({cur, np, rem});
                } else {
                    kv_release_one(cur);
                }
                spg[pi] = np;
                kv_set_slot_pt(slot, pi, np);
            }
        }
        return true;
    }

    // ---- Slot & 3-Way Exact Prefix Cache ----
    void flush_slot_pending(uint32_t slot) {
        auto& sm = slots_[slot];
        if (sm.pending_restore_gs < 0 && sm.pending_fa_copy_cnt == 0 && sm.pending_gdn_commit == 0 && sm.pending_mtp_cnt == 0 && sm.pending_df_cnt == 0) return;
        if (sm.pending_mtp_cnt > 0) {
            int32_t* rt  = (int32_t*)sc_mtp_ref_toks.cpu_ptr;
            int32_t* rs  = (int32_t*)sc_mtp_ref_slots.cpu_ptr;
            uint32_t* rp = (uint32_t*)sc_mtp_ref_pos.cpu_ptr;
            for (uint32_t i = 0; i < sm.pending_mtp_cnt; ++i) {
                rt[i] = sm.pending_mtp_toks[i]; rs[i] = (int32_t)slot; rp[i] = sm.pending_mtp_pos[i];
            }
            std::memcpy(sc_mtp_ref_h.cpu_ptr, slot_mtp_ref_h[slot].cpu_ptr, (size_t)sm.pending_mtp_cnt * Mimo9BConfig::H * 2ull);
        }
        uint32_t rel_src_pg = KV_INVALID_PG;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (sm.pending_restore_gs >= 0) {
            enc_restore_prefix_from_snap(slot, sm.pending_restore_gs, sm.pending_restore_pos, sm.pending_restore_df_len,
                                         sm.pending_restore_fa_src_pg, sm.pending_restore_fa_dst_pg, sm.pending_restore_fa_rem);
            mm_enc_barrier(ctx_);
            rel_src_pg = sm.pending_restore_fa_src_pg;
            sm.pending_restore_fa_src_pg = KV_INVALID_PG;
            sm.pending_restore_fa_dst_pg = KV_INVALID_PG;
            sm.pending_restore_fa_rem = 0u;
            sm.pending_restore_gs = -1;
        }
        if (sm.pending_fa_copy_cnt > 0) {
            enc_fa_tree_copy(slot, sm.pending_fa_src_pos, sm.pending_fa_dst_pos, sm.pending_fa_copy_cnt);
            sm.pending_fa_copy_cnt = 0;
        }
        if (sm.pending_gdn_commit > 0) {
            enc_gdn_commit_prefix(slot, sm.pending_gdn_commit, sm.pending_gdn_row_off,
                                  sm.pending_gdn_use_map, sm.pending_gdn_map);
            sm.pending_gdn_commit = 0;
            sm.pending_gdn_use_map = false;
        }
        if (sm.pending_df_cnt > 0 && W_.dflash.loaded) {
            if (!sm.pending_df_use_map) {
                enc_dflash_ingest(slot, sm.pending_df_row_off, sm.pending_df_cnt, sm.pending_df_pos);
            } else {
                uint32_t ing_tot = sm.pending_df_cnt;
                uint32_t* ing_rows  = (uint32_t*)sc_df_ing_rows.cpu_ptr;
                int32_t*  ing_slots = (int32_t*)sc_df_ing_slots.cpu_ptr;
                uint32_t* ing_pos   = (uint32_t*)sc_df_ing_pos.cpu_ptr;
                for (uint32_t j = 0; j < ing_tot; ++j) {
                    ing_rows[j] = sm.pending_df_rows[j];
                    ing_slots[j] = (int32_t)slot;
                    ing_pos[j] = sm.pending_df_pos + j;
                }
                const auto& DF = W_.dflash;
                struct { uint32_t B, H; } cp{ing_tot, Mimo9BConfig::H};
                mm_enc_set_pipeline(ctx_, p_df_concat8_gather);
                for (uint32_t t = 0; t < Mimo9BConfig::DF_NUM_TAPS; ++t)
                    mm_argtable_set_addr(at_, t, sc_df_cap_h[t].gpu_addr);
                mm_argtable_set_addr(at_, 8, sc_df_ing_rows.gpu_addr);
                mm_argtable_set_addr(at_, 9, sc_df_concat.gpu_addr);
                mm_argtable_set_addr(at_, 10, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, ing_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                enc_q4_linear(DF.fc, sc_df_concat.gpu_addr, 0, sc_df_ctx_h.gpu_addr, ing_tot, 1u, true);
                bool ing_h = (ing_tot >= 5u);
                enc_rmsnorm(sc_df_ctx_h.gpu_addr, DF.hidden_norm.gpu_addr, sc_df_ctx_h.gpu_addr, ing_tot, ing_h);
                struct { uint32_t cnt, slot, start_pos, ring_size, kv_heads; float rope_theta, eps; } ip{
                    ing_tot, 0u, 0u, Mimo9BConfig::DF_RING, Mimo9BConfig::DF_KV_HEADS,
                    Mimo9BConfig::ROPE_THETA, Mimo9BConfig::RMS_EPS};
                uint64_t ipa = mm_push_constants(ctx_, &ip, sizeof(ip));
                for (uint32_t l = 0; l < Mimo9BConfig::DF_LAYERS; ++l) {
                    enc_q4_linear(DF.layers[l].k_view, sc_df_ctx_h.gpu_addr, 0, sc_df_ctx_k.gpu_addr, ing_tot, 1u, true, ing_h);
                    enc_q4_linear(DF.layers[l].v_view, sc_df_ctx_h.gpu_addr, 0, sc_df_ctx_v.gpu_addr, ing_tot, 1u, true, ing_h);
                    mm_enc_set_pipeline(ctx_, p_df_kv_ingest_bat);
                    mm_argtable_set_addr(at_, 0, sc_df_ctx_k.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_df_ctx_v.gpu_addr);
                    mm_argtable_set_addr(at_, 2, DF.layers[l].k_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_df_ing_slots.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_df_ing_pos.gpu_addr);
                    mm_argtable_set_addr(at_, 5, df_k_ring[l].gpu_addr);
                    mm_argtable_set_addr(at_, 6, df_v_ring[l].gpu_addr);
                    mm_argtable_set_addr(at_, 7, ipa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Mimo9BConfig::DF_KV_HEADS, ing_tot, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
            }
            sm.pending_df_cnt = 0;
            sm.pending_df_use_map = false;
        }
        if (sm.pending_mtp_cnt > 0) {
            enc_mtp_step(sc_mtp_ref_h.gpu_addr, sm.pending_mtp_cnt, false, sm.pending_mtp_pos[0], slot, false,
                         sc_mtp_ref_toks.gpu_addr, sc_mtp_ref_pos.gpu_addr, false, 0, sc_mtp_ref_slots.gpu_addr);
            sm.pending_mtp_cnt = 0;
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        if (rel_src_pg != KV_INVALID_PG) kv_release_one(rel_src_pg);
    }

    void slot_reset(uint32_t slot, bool zero_gdn = true) {
        if (slots_[slot].pending_restore_fa_src_pg != KV_INVALID_PG) {
            kv_release_one(slots_[slot].pending_restore_fa_src_pg);
            slots_[slot].pending_restore_fa_src_pg = KV_INVALID_PG;
            slots_[slot].pending_restore_fa_dst_pg = KV_INVALID_PG;
            slots_[slot].pending_restore_fa_rem = 0u;
        }
        kv_release_pages(slots_[slot].fa_pages);
        slots_[slot].pos = 0;
        slots_[slot].mtp_pos = 0;
        slots_[slot].gdn_buf = 0;
        slots_[slot].pending_gdn_commit = 0;
        slots_[slot].pending_gdn_use_map = false;
        slots_[slot].pending_fa_copy_cnt = 0;
        slots_[slot].df_len = 0;
        slots_[slot].pending_df_cnt = 0;
        slots_[slot].pending_df_use_map = false;
        slots_[slot].pending_mtp_cnt = 0;
        slots_[slot].active = false;
        slots_[slot].mtp_primed = false;
        slots_[slot].rope_pos_offset = 0;
        slots_[slot].is_multimodal = false;
        ((int32_t*)sc_slot_rope_off.cpu_ptr)[slot] = 0;
        slots_[slot].prompt_tokens.clear();
        slots_[slot].history.clear();
        slots_[slot].ngram_cooldown = 0;
        slots_[slot].ngram_streak = 0;
        slots_[slot].pending_restore_gs = -1;
        slots_[slot].pending_restore_pos = 0;
        slots_[slot].pending_restore_df_len = 0;
        if (zero_gdn) {
            size_t conv_s = 3ull * Mimo9BConfig::GDN_CONV_DIM * 2ull;
            size_t ssm_s  = Mimo9BConfig::GDN_V_HEADS * 128ull * 128ull * 4ull;
            for (uint32_t gi = 0; gi < Mimo9BConfig::NUM_GDN_LAYERS; ++gi) {
                std::memset((uint8_t*)gdn_conv[gi].cpu_ptr + slot * conv_s, 0, conv_s);
                std::memset((uint8_t*)gdn_ssm[gi].cpu_ptr  + slot * ssm_s,  0, ssm_s);
            }
        }
    }

    void slot_release(uint32_t slot) {
        if (slot < MAX_SLOTS) {
            flush_slot_pending(slot);
            slots_[slot].active = false;
            slots_[slot].last_used_tick = ++slot_lru_;
            if (slots_[slot].is_multimodal) {
                // Immediately return multimodal KV pages to the pool (never eligible for text live-slot reuse)
                kv_release_pages(slots_[slot].fa_pages);
                slots_[slot].pos = 0;
                slots_[slot].rope_pos_offset = 0;
                slots_[slot].is_multimodal = false;
                ((int32_t*)sc_slot_rope_off.cpu_ptr)[slot] = 0;
            }
        }
    }

    void enc_copy_fa_tail_to_snap(uint32_t slot, int snap_idx) {
        if (snap_idx < 0 || (size_t)snap_idx >= prefix_cache_.size()) return;
        const auto& sn = prefix_cache_[snap_idx];
        if (sn.fa_tail_rem == 0u) return;
        uint32_t last_pi = sn.pos >> KV_PAGE_SHIFT;
        if (last_pi >= slots_[slot].fa_pages.size() || last_pi >= sn.fa_pages.size()) return;
        enc_copy_kv_page_prefix(slots_[slot].fa_pages[last_pi], sn.fa_pages[last_pi], sn.fa_tail_rem);
    }

    void enc_copy_slot_to_slot(uint32_t src_slot, uint32_t dst_slot, uint32_t n_tok, bool copy_df) {
        if (src_slot == dst_slot) return;
        // Full FA pages are shared zero-copy via refcounted page table (partial tail page copied via cow_copies!)
        uint32_t gsrc = src_slot + (slots_[src_slot].gdn_buf ? MAX_SLOTS : 0u);
        size_t conv_s = 3ull * Mimo9BConfig::GDN_CONV_DIM * 2ull;
        size_t ssm_s  = Mimo9BConfig::GDN_V_HEADS * 128ull * 128ull * 4ull;
        for (uint32_t gi = 0; gi < Mimo9BConfig::NUM_GDN_LAYERS; ++gi) {
            mm_enc_copy_buf(ctx_, gdn_conv[gi].buf, gdn_conv[gi].offset + gsrc * conv_s,
                            gdn_conv[gi].buf, gdn_conv[gi].offset + dst_slot * conv_s, conv_s);
            mm_enc_copy_buf(ctx_, gdn_ssm[gi].buf, gdn_ssm[gi].offset + gsrc * ssm_s,
                            gdn_ssm[gi].buf, gdn_ssm[gi].offset + dst_slot * ssm_s, ssm_s);
        }
        if (copy_df && W_.dflash.loaded) {
            size_t dr_b = (size_t)Mimo9BConfig::DF_KV_HEADS * Mimo9BConfig::DF_HEAD_DIM * 2ull;
            size_t df_s_b = (size_t)Mimo9BConfig::DF_RING * dr_b;
            size_t copy_b = (n_tok >= Mimo9BConfig::DF_RING) ? df_s_b : ((size_t)n_tok * dr_b);
            for (uint32_t l = 0; l < Mimo9BConfig::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, df_k_ring[l].buf, df_k_ring[l].offset + src_slot * df_s_b,
                                df_k_ring[l].buf, df_k_ring[l].offset + dst_slot * df_s_b, copy_b);
                mm_enc_copy_buf(ctx_, df_v_ring[l].buf, df_v_ring[l].offset + src_slot * df_s_b,
                                df_v_ring[l].buf, df_v_ring[l].offset + dst_slot * df_s_b, copy_b);
            }
        }
    }

    void enc_copy_prefix_to_snap(uint32_t slot, int snap_idx, uint32_t n_tok, bool copy_df) {
        if (snap_idx < 0 || (size_t)snap_idx >= prefix_cache_.size()) return;
        int32_t gs = prefix_cache_[snap_idx].gpu_slot;
        // Full FA pages are shared zero-copy; copy only partial tail page (<= 8 MiB!) if non-aligned
        enc_copy_fa_tail_to_snap(slot, snap_idx);
        uint32_t gslot = slot + (slots_[slot].gdn_buf ? MAX_SLOTS : 0u);
        size_t conv_s = 3ull * Mimo9BConfig::GDN_CONV_DIM * 2ull;
        size_t ssm_s  = Mimo9BConfig::GDN_V_HEADS * 128ull * 128ull * 4ull;
        for (uint32_t gi = 0; gi < Mimo9BConfig::NUM_GDN_LAYERS; ++gi) {
            mm_enc_copy_buf(ctx_, gdn_conv[gi].buf, gdn_conv[gi].offset + gslot * conv_s,
                            ps_gdn_conv[gi].buf, ps_gdn_conv[gi].offset + (size_t)gs * conv_s, conv_s);
            mm_enc_copy_buf(ctx_, gdn_ssm[gi].buf, gdn_ssm[gi].offset + gslot * ssm_s,
                            ps_gdn_ssm[gi].buf, ps_gdn_ssm[gi].offset + (size_t)gs * ssm_s, ssm_s);
        }
        if (copy_df && W_.dflash.loaded) {
            size_t dr_b = (size_t)Mimo9BConfig::DF_KV_HEADS * Mimo9BConfig::DF_HEAD_DIM * 2ull;
            size_t df_s_b = (size_t)Mimo9BConfig::DF_RING * dr_b;
            size_t copy_b = (n_tok >= Mimo9BConfig::DF_RING) ? df_s_b : ((size_t)n_tok * dr_b);
            for (uint32_t l = 0; l < Mimo9BConfig::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, df_k_ring[l].buf, df_k_ring[l].offset + slot * df_s_b,
                                ps_df_k[l].buf, ps_df_k[l].offset + (size_t)gs * df_s_b, copy_b);
                mm_enc_copy_buf(ctx_, df_v_ring[l].buf, df_v_ring[l].offset + slot * df_s_b,
                                ps_df_v[l].buf, ps_df_v[l].offset + (size_t)gs * df_s_b, copy_b);
            }
        }
    }

    void enc_restore_prefix_from_snap(uint32_t slot, int32_t gs, uint32_t snap_pos, uint32_t snap_df_len,
                                      uint32_t fa_src_pg = KV_INVALID_PG, uint32_t fa_dst_pg = KV_INVALID_PG, uint32_t fa_rem = 0u) {
        if (fa_rem > 0u && fa_src_pg != KV_INVALID_PG && fa_dst_pg != KV_INVALID_PG) {
            enc_copy_kv_page_prefix(fa_src_pg, fa_dst_pg, fa_rem);
        }
        size_t conv_s = 3ull * Mimo9BConfig::GDN_CONV_DIM * 2ull;
        size_t ssm_s  = Mimo9BConfig::GDN_V_HEADS * 128ull * 128ull * 4ull;
        for (uint32_t gi = 0; gi < Mimo9BConfig::NUM_GDN_LAYERS; ++gi) {
            mm_enc_copy_buf(ctx_, ps_gdn_conv[gi].buf, ps_gdn_conv[gi].offset + (size_t)gs * conv_s,
                            gdn_conv[gi].buf, gdn_conv[gi].offset + slot * conv_s, conv_s);
            mm_enc_copy_buf(ctx_, ps_gdn_ssm[gi].buf, ps_gdn_ssm[gi].offset + (size_t)gs * ssm_s,
                            gdn_ssm[gi].buf, gdn_ssm[gi].offset + slot * ssm_s, ssm_s);
        }
        if (W_.dflash.loaded && snap_df_len > 0) {
            size_t dr_b = (size_t)Mimo9BConfig::DF_KV_HEADS * Mimo9BConfig::DF_HEAD_DIM * 2ull;
            size_t df_s_b = (size_t)Mimo9BConfig::DF_RING * dr_b;
            size_t copy_b = (snap_pos >= Mimo9BConfig::DF_RING) ? df_s_b : ((size_t)snap_pos * dr_b);
            for (uint32_t l = 0; l < Mimo9BConfig::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, ps_df_k[l].buf, ps_df_k[l].offset + (size_t)gs * df_s_b,
                                df_k_ring[l].buf, df_k_ring[l].offset + slot * df_s_b, copy_b);
                mm_enc_copy_buf(ctx_, ps_df_v[l].buf, ps_df_v[l].offset + (size_t)gs * df_s_b,
                                df_v_ring[l].buf, df_v_ring[l].offset + slot * df_s_b, copy_b);
            }
        }
    }

    // Reserve/prepare a PrefixSnapshot slot without submitting a CB (returns snap_idx, or -1 if already cached / skipped)
    int reserve_prefix_snap(uint32_t slot, bool with_logits, uint32_t n_tok,
                            int32_t protect_gs = -1, int32_t protect_slot = -1) {
        if (slot >= MAX_SLOTS || slots_[slot].is_multimodal || n_tok < 128 || slots_[slot].prompt_tokens.size() < n_tok) return -1;
        uint32_t full_pages = n_tok >> KV_PAGE_SHIFT;
        uint32_t tail_rem   = n_tok & KV_PAGE_MASK;
        uint32_t req_pages  = full_pages + (tail_rem ? 1u : 0u);
        if (slots_[slot].fa_pages.size() < req_pages) return -1;
        const auto& toks = slots_[slot].prompt_tokens;
        for (auto& ex : prefix_cache_) {
            if (ex.pos == n_tok && ex.tokens.size() == n_tok &&
                std::memcmp(ex.tokens.data(), toks.data(), n_tok * sizeof(int32_t)) == 0 &&
                (!with_logits || !ex.last_logits.empty())) {
                ex.lru_tick = ++prefix_lru_;
                return -1;
            }
        }
        // Allocate private tail page FIRST (before mutating prefix_cache_ indices!)
        uint32_t tail_pg = KV_INVALID_PG;
        if (tail_rem > 0u) {
            tail_pg = kv_alloc_page(protect_gs, protect_slot);
            if (tail_pg == KV_INVALID_PG) return -1;
        }
        int32_t gs = -1;
        size_t victim_idx = 0;
        if (prefix_cache_.size() < MAX_PREFIX_SNAPS) {
            bool used_gs[MAX_PREFIX_SNAPS] = {};
            for (const auto& ex : prefix_cache_) {
                if (ex.gpu_slot >= 0 && ex.gpu_slot < (int32_t)MAX_PREFIX_SNAPS) used_gs[ex.gpu_slot] = true;
            }
            for (size_t g = 0; g < MAX_PREFIX_SNAPS; ++g) if (!used_gs[g]) { gs = (int32_t)g; break; }
            prefix_cache_.emplace_back();
            victim_idx = prefix_cache_.size() - 1u;
        } else {
            auto victim = std::min_element(prefix_cache_.begin(), prefix_cache_.end(),
                                           [](const auto& a, const auto& b) { return a.lru_tick < b.lru_tick; });
            victim_idx = (size_t)(victim - prefix_cache_.begin());
            gs = victim->gpu_slot;
            // Flush any slot still holding a deferred exact-repeat restore reference to this victim gpu_slot!
            for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
                if (slots_[s].pending_restore_gs == gs) flush_slot_pending(s);
            }
            kv_release_pages(victim->fa_pages);
        }
        auto& snap = prefix_cache_[victim_idx];
        snap = PrefixSnapshot{};
        snap.gpu_slot = gs;
        snap.tokens.assign(toks.begin(), toks.begin() + n_tok);
        snap.pos = n_tok;
        snap.fa_tail_rem = tail_rem;
        snap.fa_pages.reserve(req_pages);
        for (uint32_t pi = 0; pi < full_pages; ++pi) {
            uint32_t pg = slots_[slot].fa_pages[pi];
            snap.fa_pages.push_back(pg);
            if (pg < kv_pool_pages_) ++kv_page_ref_[pg];
        }
        if (tail_rem > 0u) snap.fa_pages.push_back(tail_pg);
        snap.mtp_pos = slots_[slot].mtp_pos;
        snap.mtp_primed = slots_[slot].mtp_primed;
        snap.lru_tick = ++prefix_lru_;
        return (int)victim_idx;
    }

    void slot_save_prefix(uint32_t slot, bool with_logits = true, uint32_t snap_len = 0) {
        uint32_t n_tok = snap_len ? snap_len : slots_[slot].pos;
        if (slot >= MAX_SLOTS || slots_[slot].is_multimodal || n_tok < 128 || slots_[slot].prompt_tokens.size() < n_tok) return;
        flush_slot_pending(slot);
        int idx = reserve_prefix_snap(slot, with_logits, n_tok);
        if (idx < 0) return;
        auto& snap = prefix_cache_[idx];
        bool copy_df = (W_.dflash.loaded && slots_[slot].df_len >= n_tok);
        if (copy_df) {
            snap.df_len = std::min(n_tok, Mimo9BConfig::DF_RING);
            snap.df_ctx_start = slots_[slot].df_ctx_start;
        }
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_copy_prefix_to_snap(slot, idx, n_tok, copy_df);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        if (snap.mtp_primed && snap.mtp_pos > 0 && kv_mtp_k.buf != nullptr) {
            size_t page_b = (size_t)Mimo9BConfig::FA_KV_HEADS * KV_PAGE_SIZE * Mimo9BConfig::FA_HEAD_DIM * 2ull;
            size_t head_b = (size_t)KV_PAGE_SIZE * Mimo9BConfig::FA_HEAD_DIM * 2ull;
            size_t row_b  = (size_t)Mimo9BConfig::FA_HEAD_DIM * 2ull;
            size_t mhb = (size_t)snap.mtp_pos * row_b;
            snap.mtp_k.resize(mhb * Mimo9BConfig::FA_KV_HEADS);
            snap.mtp_v.resize(mhb * Mimo9BConfig::FA_KV_HEADS);
            uint32_t np = (snap.mtp_pos + KV_PAGE_SIZE - 1u) >> KV_PAGE_SHIFT;
            for (uint32_t h = 0; h < Mimo9BConfig::FA_KV_HEADS; ++h) {
                for (uint32_t pi = 0; pi < np; ++pi) {
                    uint32_t pg = slots_[slot].fa_pages[pi];
                    uint32_t cnt = std::min<uint32_t>(KV_PAGE_SIZE, snap.mtp_pos - (pi << KV_PAGE_SHIFT));
                    size_t sb = (size_t)pg * page_b + (size_t)h * head_b;
                    size_t db = (size_t)h * mhb + (size_t)(pi << KV_PAGE_SHIFT) * row_b;
                    std::memcpy(snap.mtp_k.data() + db, (const uint8_t*)kv_mtp_k.cpu_ptr + sb, (size_t)cnt * row_b);
                    std::memcpy(snap.mtp_v.data() + db, (const uint8_t*)kv_mtp_v.cpu_ptr + sb, (size_t)cnt * row_b);
                }
            }
        }
        snap.h_last.resize(Mimo9BConfig::H * 2ull);
        std::memcpy(snap.h_last.data(), slot_h_last[slot].cpu_ptr, Mimo9BConfig::H * 2ull);
        if (with_logits) {
            snap.last_logits.resize(Mimo9BConfig::VOCAB_SIZE);
            std::memcpy(snap.last_logits.data(), sc_logits.cpu_ptr, (size_t)Mimo9BConfig::VOCAB_SIZE * sizeof(float));
            snap.first_argmax = ((const int32_t*)sc_argmax_out.cpu_ptr)[0];
        }
    }

    uint32_t try_restore_prefix(uint32_t slot, const int32_t* toks, uint32_t n_toks,
                                bool* exact_hit = nullptr, int32_t* defer_gs = nullptr,
                                uint32_t* defer_df_len = nullptr, KvPageCopy* defer_fa_copy = nullptr) {
        if (exact_hit) *exact_hit = false;
        if (defer_gs) *defer_gs = -1;
        if (defer_df_len) *defer_df_len = 0u;
        if (defer_fa_copy) *defer_fa_copy = KvPageCopy{KV_INVALID_PG, KV_INVALID_PG, 0u};
        int best_i = -1;
        uint32_t best_len = 0;
        for (size_t i = 0; i < prefix_cache_.size(); ++i) {
            const auto& sn = prefix_cache_[i];
            bool ok_len = (sn.pos < n_toks) || (sn.pos == n_toks && !sn.last_logits.empty());
            if (ok_len && sn.pos > best_len && sn.gpu_slot >= 0) {
                if (std::memcmp(sn.tokens.data(), toks, sn.pos * sizeof(int32_t)) == 0) {
                    best_len = sn.pos; best_i = (int)i;
                }
            }
        }
        if (best_i < 0) return 0;

        prefix_cache_[best_i].lru_tick = ++prefix_lru_;
        int32_t snap_gs = prefix_cache_[best_i].gpu_slot;
        uint32_t snap_pos = prefix_cache_[best_i].pos;
        uint32_t full_pages = snap_pos >> KV_PAGE_SHIFT;
        uint32_t tail_rem   = snap_pos & KV_PAGE_MASK;
        uint32_t dst_tail_pg = KV_INVALID_PG;
        if (tail_rem > 0u) {
            dst_tail_pg = kv_alloc_page(snap_gs, (int32_t)slot);
            if (dst_tail_pg == KV_INVALID_PG) return 0;
        }
        // Re-locate snapshot by snap_gs in case kv_alloc_page evicted another entry
        int snap_idx = -1;
        for (size_t i = 0; i < prefix_cache_.size(); ++i) {
            if (prefix_cache_[i].gpu_slot == snap_gs) { snap_idx = (int)i; break; }
        }
        if (snap_idx < 0) { kv_release_one(dst_tail_pg); return 0; }
        auto& snap = prefix_cache_[snap_idx];
        bool is_exact = (snap.pos == n_toks && !snap.last_logits.empty());

        // Zero-copy share full pages [0 .. full_pages - 1] + assign private tail page if tail_rem > 0
        slots_[slot].fa_pages.clear();
        slots_[slot].fa_pages.reserve(full_pages + (tail_rem ? 1u : 0u));
        for (uint32_t pi = 0; pi < full_pages; ++pi) {
            uint32_t pg = snap.fa_pages[pi];
            slots_[slot].fa_pages.push_back(pg);
            if (pg < kv_pool_pages_) ++kv_page_ref_[pg];
            kv_set_slot_pt(slot, pi, pg);
        }
        uint32_t src_tail_pg = KV_INVALID_PG;
        if (tail_rem > 0u) {
            src_tail_pg = snap.fa_pages[full_pages];
            slots_[slot].fa_pages.push_back(dst_tail_pg);
            kv_set_slot_pt(slot, full_pages, dst_tail_pg);
        }

        if (W_.dflash.loaded) {
            if (snap.df_len > 0) {
                slots_[slot].df_len = snap.pos;
                slots_[slot].df_ctx_start = snap.df_ctx_start;
            } else {
                // Mid-chunk zero-split snapshot: DFlash ring starts cleanly at snap.pos on suffix prefill!
                slots_[slot].df_len = snap.pos;
                slots_[slot].df_ctx_start = snap.pos;
            }
        }
        if (defer_gs) {
            if (is_exact) {
                // Move 37 R10: Deferred Post-TTFT Exact-Repeat Restore (<1.5ms warm TTFT — folds into 1st decode CB!)
                slots_[slot].pending_restore_gs     = snap.gpu_slot;
                slots_[slot].pending_restore_pos    = snap.pos;
                slots_[slot].pending_restore_df_len = snap.df_len;
                if (tail_rem > 0u && src_tail_pg < kv_pool_pages_) {
                    ++kv_page_ref_[src_tail_pg];
                    slots_[slot].pending_restore_fa_src_pg = src_tail_pg;
                    slots_[slot].pending_restore_fa_dst_pg = dst_tail_pg;
                    slots_[slot].pending_restore_fa_rem    = tail_rem;
                }
            } else {
                // Move 37 R9: Defer GPU restore blits into the first suffix prefill CB (eliminates extra CB sync!)
                *defer_gs = snap.gpu_slot;
                if (defer_df_len) *defer_df_len = snap.df_len;
                if (defer_fa_copy && tail_rem > 0u && src_tail_pg < kv_pool_pages_) {
                    ++kv_page_ref_[src_tail_pg];
                    *defer_fa_copy = KvPageCopy{src_tail_pg, dst_tail_pg, tail_rem};
                }
            }
        } else {
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            enc_restore_prefix_from_snap(slot, snap.gpu_slot, snap.pos, snap.df_len, src_tail_pg, dst_tail_pg, tail_rem);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }

        if (snap.mtp_primed && snap.mtp_pos > 0 && kv_mtp_k.buf != nullptr) {
            size_t page_b = (size_t)Mimo9BConfig::FA_KV_HEADS * KV_PAGE_SIZE * Mimo9BConfig::FA_HEAD_DIM * 2ull;
            size_t head_b = (size_t)KV_PAGE_SIZE * Mimo9BConfig::FA_HEAD_DIM * 2ull;
            size_t row_b  = (size_t)Mimo9BConfig::FA_HEAD_DIM * 2ull;
            size_t mhb = (size_t)snap.mtp_pos * row_b;
            uint32_t np = (snap.mtp_pos + KV_PAGE_SIZE - 1u) >> KV_PAGE_SHIFT;
            for (uint32_t h = 0; h < Mimo9BConfig::FA_KV_HEADS; ++h) {
                for (uint32_t pi = 0; pi < np; ++pi) {
                    uint32_t pg = slots_[slot].fa_pages[pi];
                    uint32_t cnt = std::min<uint32_t>(KV_PAGE_SIZE, snap.mtp_pos - (pi << KV_PAGE_SHIFT));
                    size_t db = (size_t)pg * page_b + (size_t)h * head_b;
                    size_t sb = (size_t)h * mhb + (size_t)(pi << KV_PAGE_SHIFT) * row_b;
                    std::memcpy((uint8_t*)kv_mtp_k.cpu_ptr + db, snap.mtp_k.data() + sb, (size_t)cnt * row_b);
                    std::memcpy((uint8_t*)kv_mtp_v.cpu_ptr + db, snap.mtp_v.data() + sb, (size_t)cnt * row_b);
                }
            }
        }
        std::memcpy(slot_h_last[slot].cpu_ptr, snap.h_last.data(), Mimo9BConfig::H * 2ull);
        slots_[slot].pos = snap.pos;
        slots_[slot].mtp_pos = snap.mtp_pos;
        slots_[slot].mtp_primed = snap.mtp_primed;
        slots_[slot].gdn_buf = 0;
        if (is_exact) {
            std::memcpy(sc_logits.cpu_ptr, snap.last_logits.data(), (size_t)Mimo9BConfig::VOCAB_SIZE * sizeof(float));
            ((int32_t*)sc_argmax_out.cpu_ptr)[0] = snap.first_argmax;
            if (exact_hit) *exact_hit = true;
        }
        return snap.pos;
    }

    bool has_prefix_hit(const int32_t* toks, uint32_t n_toks) const {
        for (const auto& sn : prefix_cache_) {
            bool ok_len = (sn.pos < n_toks) || (sn.pos == n_toks && !sn.last_logits.empty());
            if (ok_len && sn.pos > 0u && sn.gpu_slot >= 0 &&
                std::memcmp(sn.tokens.data(), toks, sn.pos * sizeof(int32_t)) == 0) {
                return true;
            }
        }
        return false;
    }

    // Move 37 R6: Multi-Slot Batched Short-Prompt Prefill (packs up to 16 cold short prompts into ONE GPU CB!)
    int slot_prefill_batch(
        const uint32_t* slot_ids, const int32_t* const* toks_arr, const uint32_t* n_toks_arr,
        const float* temps, const int32_t* top_ks, const float* top_ps, const uint64_t* seeds,
        uint32_t n_req, uint32_t* cached_out, double* pf_ms_out, int32_t* first_toks_out
    ) {
        ensure_worker_qos();
        if (n_req == 0u || n_req > MAX_SLOTS) return -1;
        if (n_req == 1u) {
            return slot_prefill(slot_ids[0], toks_arr[0], n_toks_arr[0], temps[0], top_ks[0], top_ps[0], seeds[0],
                                cached_out ? &cached_out[0] : nullptr, pf_ms_out, first_toks_out ? &first_toks_out[0] : nullptr);
        }
        auto t0 = std::chrono::steady_clock::now();

        // Flush ALL other slots deferred DFlash/GDN/FA/restore state before overwriting sc_df_cap_h!
        for (uint32_t os = 0; os < MAX_SLOTS; ++os) {
            if (slots_[os].pending_restore_gs >= 0 || slots_[os].pending_df_cnt > 0 || slots_[os].pending_gdn_commit > 0 || slots_[os].pending_fa_copy_cnt > 0) {
                flush_slot_pending(os);
            }
        }

        VarSlotLayout vlay;
        vlay.enabled = true;
        vlay.n_streams = n_req;
        uint32_t last_rows[MAX_SLOTS];
        uint32_t B_tot = 0u;
        int32_t*  ti = (int32_t*)sc_tok_ids.cpu_ptr;
        int32_t*  si = (int32_t*)sc_slot_ids.cpu_ptr;
        uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
        bool want_df = (use_dflash_ && W_.dflash.loaded && (c64_spec_ != 0u || n_req <= 32u));
        uint32_t max_bat_toks = want_df ? MAX_DF_CAP_ROWS : MAX_CHUNK;

        std::vector<KvPageCopy> cow_copies;
        for (uint32_t i = 0; i < n_req; ++i) {
            uint32_t s = slot_ids[i];
            uint32_t nt = n_toks_arr[i];
            if (s >= MAX_SLOTS || nt == 0u || nt >= max_ctx_ || B_tot + nt > max_bat_toks) {
                for (uint32_t j = 0; j < i; ++j) slot_reset(slot_ids[j], false);
                kv_finish_cow_copies(cow_copies);
                return -1;
            }
            slot_reset(s, false); // Move 37 R7: zero_init_gdn=true on GPU eliminates 48MB/slot CPU memset!
            slots_[s].active = true;
            slots_[s].last_used_tick = ++slot_lru_;
            if (!kv_ensure_writable(s, 0u, nt, cow_copies)) {
                for (uint32_t j = 0; j <= i; ++j) slot_reset(slot_ids[j], false);
                kv_finish_cow_copies(cow_copies);
                return -1;
            }
            if (cached_out) cached_out[i] = 0u;
            slots_[s].sp.temperature = temps[i];
            slots_[s].sp.top_k = top_ks[i];
            slots_[s].sp.top_p = top_ps[i];
            slots_[s].sp.rng_state = seeds[i] ? seeds[i] : 0x9E3779B97F4A7C15ull;
            slots_[s].prompt_tokens.assign(toks_arr[i], toks_arr[i] + nt);
            slots_[s].df_ctx_start = 0u;

            vlay.off[i] = B_tot;
            vlay.cnt[i] = nt;
            for (uint32_t j = 0; j < nt; ++j) {
                ti[B_tot + j] = toks_arr[i][j];
                si[B_tot + j] = (int32_t)s;
                pi[B_tot + j] = j;
            }
            last_rows[i] = B_tot + nt - 1u;
            B_tot += nt;
        }

        uint32_t pf_topk = 0u;
        bool pf_topk_ok = (gpu_topk_mode_ >= 1);
        for (uint32_t i = 0; i < n_req && pf_topk_ok; ++i) {
            if (temps[i] > 1e-5f) {
                if (top_ks[i] >= 1 && top_ks[i] <= 64) pf_topk = std::max(pf_topk, (uint32_t)top_ks[i]);
                else { pf_topk_ok = false; break; }
            }
        }
        if (!pf_topk_ok) pf_topk = 0u;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_forward_32layers_batched_prefill(B_tot, vlay, 0u, 0u, want_df, last_rows, n_req, pf_topk);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        for (uint32_t i = 0; i < n_req; ++i) {
            uint32_t s = slot_ids[i];
            uint32_t nt = n_toks_arr[i];
            std::memcpy(slot_h_last[s].cpu_ptr,
                        (const uint8_t*)sc_h.cpu_ptr + (size_t)last_rows[i] * Mimo9BConfig::H * 2ull,
                        Mimo9BConfig::H * 2ull);
            slots_[s].pos = nt;
            if (want_df) {
                // Defer DFlash ingest to step_batch first CB (emit-before-ingest TTFT!)
                slots_[s].pending_df_row_off = vlay.off[i];
                slots_[s].pending_df_pos     = 0u;
                slots_[s].pending_df_cnt     = nt;
                slots_[s].pending_df_use_map = false;
                slots_[s].df_len             = nt;
            }
            int32_t ft = sample_row(i, slots_[s].sp, pf_topk);
            slots_[s].last_tok = ft;
            slots_[s].history.reserve((size_t)nt + 512);
            slots_[s].history.assign(toks_arr[i], toks_arr[i] + nt);
            slots_[s].history.push_back(ft);
            if (first_toks_out) first_toks_out[i] = ft;
        }
        if (pf_ms_out) *pf_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // ---- Prefill ----
    int slot_prefill(
        uint32_t slot, const int32_t* toks, uint32_t n_toks,
        float temperature, int32_t top_k, float top_p, uint64_t seed,
        uint32_t* cached_out, double* pf_ms_out, int32_t* first_tok_out
    ) {
        ensure_worker_qos();
        if (slot >= MAX_SLOTS || n_toks == 0 || n_toks >= max_ctx_) return -1;
        auto t0 = std::chrono::steady_clock::now();

        // Flush any other slot's deferred DFlash/GDN/FA/restore state before overwriting sc_df_cap_h!
        for (uint32_t os = 0; os < MAX_SLOTS; ++os) {
            if (os != slot && (slots_[os].pending_restore_gs >= 0 || slots_[os].pending_df_cnt > 0 || slots_[os].pending_gdn_commit > 0 || slots_[os].pending_fa_copy_cnt > 0)) {
                flush_slot_pending(os);
            }
        }
        bool want_df  = (use_dflash_ && W_.dflash.loaded);
        bool want_mtp = (!want_df && use_mtp_ && W_.mtp.present && kv_mtp_k.buf != nullptr);

        // Move 37 R10: Zero-Copy Live-Slot Sub-Prefix Matching (multi-turn continuation -> 0.000ms restore!)
        int32_t live_src = -1;
        uint32_t live_len = 0u;
        if (!want_mtp && n_toks > 128u) {
            uint32_t best_snap = 0u;
            bool has_exact_snap = false;
            for (const auto& sn : prefix_cache_) {
                if (sn.gpu_slot < 0) continue;
                if (sn.pos == n_toks && !sn.last_logits.empty() &&
                    std::memcmp(sn.tokens.data(), toks, sn.pos * sizeof(int32_t)) == 0) {
                    has_exact_snap = true; break;
                }
                if (sn.pos < n_toks && sn.pos > best_snap &&
                    std::memcmp(sn.tokens.data(), toks, sn.pos * sizeof(int32_t)) == 0) {
                    best_snap = sn.pos;
                }
            }
            if (!has_exact_snap) {
                for (uint32_t k = 0; k < MAX_SLOTS; ++k) {
                    uint32_t os = (k == 0u) ? slot : (k == slot ? 0u : k);
                    const auto& sm = slots_[os];
                    if (sm.active || sm.is_multimodal || sm.pos < 128u || sm.pos >= n_toks || sm.pos <= best_snap || sm.pos <= live_len) continue;
                    if (sm.pending_restore_gs >= 0 || sm.pending_gdn_commit > 0 || sm.pending_fa_copy_cnt > 0 || sm.pending_df_cnt > 0) continue;
                    if (sm.history.size() >= sm.pos && std::memcmp(sm.history.data(), toks, sm.pos * sizeof(int32_t)) == 0) {
                        live_src = (int32_t)os;
                        live_len = sm.pos;
                    }
                }
            }
        }

        bool exact_hit = false;
        int32_t inline_restore_gs = -1;
        uint32_t inline_restore_df_len = 0u;
        int32_t inline_copy_src_slot = -1;
        bool inline_copy_src_df = false;
        uint32_t cached = 0u;
        std::vector<KvPageCopy> cow_copies;

        if (live_src >= 0) {
            if ((uint32_t)live_src == slot) {
                cached = live_len;
                slots_[slot].active = true;
                slots_[slot].last_used_tick = ++slot_lru_;
                slots_[slot].ngram_cooldown = 0;
                slots_[slot].ngram_streak = 0;
            } else {
                uint32_t full_pages = live_len >> KV_PAGE_SHIFT;
                uint32_t tail_rem   = live_len & KV_PAGE_MASK;
                uint32_t req_pages  = full_pages + (tail_rem ? 1u : 0u);
                uint32_t src_df_start = slots_[live_src].df_ctx_start;
                bool src_has_df = (W_.dflash.loaded && slots_[live_src].df_len == live_len);
                slot_reset(slot, false);
                slots_[slot].active = true;
                slots_[slot].last_used_tick = ++slot_lru_;
                bool live_ok = (slots_[live_src].fa_pages.size() >= req_pages);
                uint32_t dst_tail_pg = KV_INVALID_PG;
                if (live_ok && tail_rem > 0u) {
                    dst_tail_pg = kv_alloc_page(-1, live_src);
                    if (dst_tail_pg == KV_INVALID_PG) live_ok = false;
                }
                if (live_ok) {
                    cached = live_len;
                    slots_[slot].fa_pages.reserve(req_pages);
                    for (uint32_t pi = 0; pi < full_pages; ++pi) {
                        uint32_t pg = slots_[live_src].fa_pages[pi];
                        slots_[slot].fa_pages.push_back(pg);
                        if (pg < kv_pool_pages_) ++kv_page_ref_[pg];
                        kv_set_slot_pt(slot, pi, pg);
                    }
                    if (tail_rem > 0u) {
                        uint32_t src_tail_pg = slots_[live_src].fa_pages[full_pages];
                        if (src_tail_pg < kv_pool_pages_) ++kv_page_ref_[src_tail_pg];
                        slots_[slot].fa_pages.push_back(dst_tail_pg);
                        kv_set_slot_pt(slot, full_pages, dst_tail_pg);
                        cow_copies.push_back({src_tail_pg, dst_tail_pg, tail_rem});
                    }
                    slots_[slot].pos = live_len;
                    slots_[slot].gdn_buf = 0;
                    slots_[slot].df_len = live_len;
                    slots_[slot].df_ctx_start = src_has_df ? src_df_start : live_len;
                    std::memcpy(slot_h_last[slot].cpu_ptr, slot_h_last[live_src].cpu_ptr, Mimo9BConfig::H * 2ull);
                    inline_copy_src_slot = live_src;
                    inline_copy_src_df = src_has_df;
                } else {
                    live_src = -1;
                    cached = 0u;
                }
            }
        }
        if (live_src < 0) {
            slot_reset(slot, false);
            slots_[slot].active = true;
            slots_[slot].last_used_tick = ++slot_lru_;
            KvPageCopy defer_fa_copy{KV_INVALID_PG, KV_INVALID_PG, 0u};
            cached = try_restore_prefix(slot, toks, n_toks, &exact_hit,
                                        want_mtp ? nullptr : &inline_restore_gs,
                                        want_mtp ? nullptr : &inline_restore_df_len,
                                        want_mtp ? nullptr : &defer_fa_copy);
            if (defer_fa_copy.n_tok > 0u) cow_copies.push_back(defer_fa_copy);
        }
        if (!exact_hit && cached < n_toks) {
            if (!kv_ensure_writable(slot, cached, n_toks, cow_copies, inline_restore_gs, inline_copy_src_slot)) {
                kv_finish_cow_copies(cow_copies);
                slot_reset(slot, false);
                return -1;
            }
        }
        if (cached_out) *cached_out = cached;

        slots_[slot].active = true;
        slots_[slot].last_used_tick = ++slot_lru_;
        slots_[slot].sp.temperature = temperature;
        slots_[slot].sp.top_k = top_k;
        slots_[slot].sp.top_p = top_p;
        slots_[slot].sp.rng_state = seed ? seed : 0x9E3779B97F4A7C15ull;
        slots_[slot].prompt_tokens.assign(toks, toks + n_toks);

        uint32_t pos = cached;
        if (cached > 0 && !exact_hit && want_mtp && slots_[slot].mtp_primed) {
            ((int32_t*)sc_mtp_toks.cpu_ptr)[0] = toks[cached];
            ((int32_t*)sc_slot_ids.cpu_ptr)[0] = (int32_t)slot;
            ((uint32_t*)sc_pos_ids.cpu_ptr)[0] = cached - 1;
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            enc_mtp_step(slot_h_last[slot].gpu_addr, 1, false, cached - 1, slot, false);
            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            slots_[slot].mtp_pos = cached;
        }

        uint32_t split_pt = 0u;
        if (!exact_hit && n_toks >= 256u) {
            uint32_t lo_im = (n_toks > 640u) ? (n_toks - 512u) : 128u;
            for (uint32_t i = n_toks - 16u; i >= lo_im; --i) {
                if (toks[i] == 248046) { split_pt = i + 1u; break; }
            }
            if (split_pt == 0u && n_toks >= 512u) {
                // Zero-Split Inline Mid-Chunk Tail-Edit Checkpoint (aligned to 32 -> 0 extra WY chunks!)
                split_pt = (n_toks - 128u) & ~31u;
            }
        }
        // Move 37 R7: Skip redundant last_chunk_snap when <|im_end|> split_pt already exists (eliminates double-split tail chunk!)
        uint32_t last_chunk_snap = 0u;
        if (!exact_hit && split_pt == 0u && n_toks > MAX_CHUNK + 64u) {
            uint32_t cand = ((n_toks - 1u) / MAX_CHUNK) * MAX_CHUNK;
            if (n_toks - cand >= 64u) last_chunk_snap = cand;
        }
        // Move 37 R7: 256-tok DFlash prefill window halves pre-TTFT sync ingest (100% lossless!)
        constexpr uint32_t DF_PF_WIN = 256u;
        uint32_t df_start_needed = (n_toks > DF_PF_WIN) ? (n_toks - DF_PF_WIN) : 0u;
        if (!exact_hit) {
            if (cached == 0u || df_start_needed > cached) {
                slots_[slot].df_ctx_start = df_start_needed;
            } else if (df_start_needed < slots_[slot].df_ctx_start) {
                df_start_needed = slots_[slot].df_ctx_start;
            }
        }
        uint32_t last_B = 1u;
        uint64_t prev_ticket = 0ull, prev_prev_ticket = 0ull;
        uint32_t chunk_idx = 0u;
        bool cow_encoded = false;

        while (pos < n_toks) {
            uint32_t B = std::min<uint32_t>(MAX_CHUNK, n_toks - pos);
            // Move 37 R10: Zero-Split Inline Mid-Chunk GDN Checkpoint! Never split <|im_end|> tail into a tiny extra CB!
            bool inline_mid_chk = (!want_mtp && split_pt > pos && split_pt < pos + B &&
                                   B >= 64u && (split_pt - pos) >= 32u);
            if (!inline_mid_chk && split_pt > pos && split_pt < pos + B) B = split_pt - pos;
            if (last_chunk_snap > pos && last_chunk_snap < pos + B) B = last_chunk_snap - pos;
            bool is_last = (pos + B == n_toks);
            bool need_df = (want_df && (pos + B > df_start_needed));
            bool do_inline_snap = (!want_mtp && !inline_mid_chk && ((pos + B == split_pt) || (pos + B == last_chunk_snap)) && (pos + B < n_toks));
            last_B = B;

            if (prev_prev_ticket) {
                mm_cmd_wait_event(ctx_, prev_prev_ticket);
                prev_prev_ticket = 0ull;
            }
            uint32_t tok_buf_off = (chunk_idx & 1u) ? MAX_CHUNK : 0u;
            int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr + tok_buf_off;
            int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr + tok_buf_off;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr + tok_buf_off;
            for (uint32_t i = 0; i < B; ++i) { ti[i] = toks[pos + i]; si[i] = (int32_t)slot; pi[i] = pos + i; }

            uint32_t ing_off = need_df ? ((pos < df_start_needed) ? (df_start_needed - pos) : 0u) : 0u;
            uint32_t ing_cnt = need_df ? (B - ing_off) : 0u;
            int inline_snap_idx = -1;
            uint32_t gdn_chk_r = 0u;
            int32_t  gdn_chk_gs = -1;
            if (inline_mid_chk) {
                inline_snap_idx = reserve_prefix_snap(slot, false, split_pt, inline_restore_gs, inline_copy_src_slot);
                if (inline_snap_idx >= 0) {
                    gdn_chk_r  = split_pt - pos;
                    gdn_chk_gs = prefix_cache_[inline_snap_idx].gpu_slot;
                }
            }

            uint64_t mask = slots_[slot].gdn_buf ? (1ull << slot) : 0ull;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            bool need_pre_bar = false;
            if (!cow_encoded && !cow_copies.empty()) {
                for (const auto& c : cow_copies) enc_copy_kv_page_prefix(c.src_pg, c.dst_pg, c.n_tok);
                cow_encoded = true;
                need_pre_bar = true;
            }
            if (inline_restore_gs >= 0) {
                enc_restore_prefix_from_snap(slot, inline_restore_gs, cached, inline_restore_df_len);
                inline_restore_gs = -1;
                need_pre_bar = true;
            } else if (inline_copy_src_slot >= 0) {
                enc_copy_slot_to_slot((uint32_t)inline_copy_src_slot, slot, cached, inline_copy_src_df);
                inline_copy_src_slot = -1;
                need_pre_bar = true;
            }
            if (need_pre_bar) mm_enc_barrier(ctx_);
            uint32_t pf_topk = (gpu_topk_mode_ >= 1 && is_last && temperature > 1e-5f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
            enc_forward_32layers(B, B, slot, pos, (B > 1), mask, mask, false, is_last, B - 1, 1, need_df,
                                 nullptr, 0u, nullptr, 0u, 0u, pf_topk, (pos == 0u),
                                 gdn_chk_r, gdn_chk_gs, ing_off, tok_buf_off);

            if (need_df) {
                if (is_last) {
                    // Move 37 R3/R10: Sliced tap capture (df_cap_off=ing_off -> row_off=0) + Emit-before-ingest TTFT!
                    slots_[slot].pending_df_row_off = 0u;
                    slots_[slot].pending_df_pos     = pos + ing_off;
                    slots_[slot].pending_df_cnt     = ing_cnt;
                    slots_[slot].pending_df_use_map = false;
                    slots_[slot].df_len             = pos + B;
                } else {
                    enc_dflash_ingest(slot, 0u, ing_cnt, pos + ing_off);
                    slots_[slot].df_len = pos + B;
                }
            }
            if (want_mtp) {
                uint32_t mtp_b = is_last ? (B > 1 ? B - 1 : 0) : B;
                if (mtp_b > 0) {
                    int32_t* mt = (int32_t*)sc_mtp_toks.cpu_ptr;
                    for (uint32_t i = 0; i < mtp_b; ++i) mt[i] = toks[pos + i + 1];
                    enc_mtp_step(sc_h.gpu_addr, mtp_b, (mtp_b > 1), pos, slot, false);
                    slots_[slot].mtp_pos = pos + mtp_b;
                    slots_[slot].mtp_primed = true;
                }
            }
            if (inline_mid_chk && inline_snap_idx >= 0) {
                // GDN conv + SSM already written inline to ps_gdn_*[gdn_chk_gs]; copy partial FA tail page only!
                mm_enc_barrier(ctx_);
                enc_copy_fa_tail_to_snap(slot, inline_snap_idx);
            } else if (do_inline_snap) {
                uint32_t sp_pos = pos + B;
                inline_snap_idx = reserve_prefix_snap(slot, false, sp_pos, inline_restore_gs, inline_copy_src_slot);
                if (inline_snap_idx >= 0) {
                    auto& sn = prefix_cache_[inline_snap_idx];
                    bool copy_df = (W_.dflash.loaded && slots_[slot].df_len >= sp_pos);
                    if (copy_df) {
                        sn.df_len = std::min(sp_pos, Mimo9BConfig::DF_RING);
                        sn.df_ctx_start = slots_[slot].df_ctx_start;
                    }
                    mm_enc_barrier(ctx_);
                    enc_copy_prefix_to_snap(slot, inline_snap_idx, sp_pos, copy_df);
                }
            }
            mm_enc_end(ctx_);
            // Move 37 R10: Zero-bubble MTL4 waitForEvent CB chaining across multi-chunk prefill!
            if (prev_ticket) mm_cmd_queue_wait_event(ctx_, prev_ticket);
            uint64_t cur_ticket = mm_cmd_submit_event(ctx_);
            bool need_cpu_sync = is_last || (inline_snap_idx >= 0) ||
                                 (want_mtp && ((pos + B == split_pt) || (pos + B == last_chunk_snap)) && (pos + B < n_toks));
            if (need_cpu_sync) {
                mm_cmd_wait_event(ctx_, cur_ticket);
                prev_ticket = 0ull;
                prev_prev_ticket = 0ull;
            } else {
                prev_prev_ticket = prev_ticket;
                prev_ticket = cur_ticket;
            }
            pos += B;
            ++chunk_idx;

            if (inline_snap_idx >= 0) {
                auto& sn = prefix_cache_[inline_snap_idx];
                uint32_t h_row = inline_mid_chk ? (gdn_chk_r - 1u) : (B - 1u);
                sn.h_last.resize(Mimo9BConfig::H * 2ull);
                std::memcpy(sn.h_last.data(),
                            (const uint8_t*)sc_h.cpu_ptr + (size_t)h_row * Mimo9BConfig::H * 2ull,
                            Mimo9BConfig::H * 2ull);
                if (!inline_mid_chk) {
                    std::memcpy(slot_h_last[slot].cpu_ptr, sn.h_last.data(), Mimo9BConfig::H * 2ull);
                    slots_[slot].pos = pos;
                }
            } else if (want_mtp && (pos == split_pt || pos == last_chunk_snap) && pos < n_toks) {
                std::memcpy(slot_h_last[slot].cpu_ptr,
                            (const uint8_t*)sc_h.cpu_ptr + (size_t)(B - 1) * Mimo9BConfig::H * 2ull,
                            Mimo9BConfig::H * 2ull);
                slots_[slot].pos = pos;
                uint32_t saved_mp = slots_[slot].mtp_pos;
                slots_[slot].mtp_pos = pos - 1u;
                slot_save_prefix(slot, false, pos);
                slots_[slot].mtp_pos = saved_mp;
            }
        }
        kv_finish_cow_copies(cow_copies);

        if (!exact_hit) {
            std::memcpy(slot_h_last[slot].cpu_ptr,
                        (const uint8_t*)sc_h.cpu_ptr + (size_t)(last_B - 1) * Mimo9BConfig::H * 2ull,
                        Mimo9BConfig::H * 2ull);
        }
        slots_[slot].pos = n_toks;
        if (want_mtp && n_toks == 1) { slots_[slot].mtp_pos = 0; slots_[slot].mtp_primed = true; }

        uint32_t pf_res_topk = (gpu_topk_mode_ >= 1 && !exact_hit && temperature > 1e-5f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
        int32_t first_tok = sample_row(0, slots_[slot].sp, pf_res_topk);
        slots_[slot].last_tok = first_tok;
        slots_[slot].history.reserve((size_t)n_toks + 512);
        slots_[slot].history.assign(toks, toks + n_toks);
        slots_[slot].history.push_back(first_tok);
        if (first_tok_out) *first_tok_out = first_tok;
        if (pf_ms_out) *pf_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // ---- Multimodal Vision Prefill (Qwen-VL 3D Interleaved M-RoPE, bypasses text prefix cache) ----
    int slot_prefill_embeds(
        uint32_t slot, const int32_t* toks, uint32_t n_toks,
        const int32_t* mm_positions, const uint16_t* mm_embeds_bf16, uint32_t num_mm_tokens,
        const int32_t* pos_3d, int32_t mrope_delta,
        float temperature, int32_t top_k, float top_p, uint64_t seed,
        uint32_t* cached_out, double* pf_ms_out, int32_t* first_tok_out
    ) {
        ensure_worker_qos();
        if (slot >= MAX_SLOTS || n_toks == 0u || n_toks >= max_ctx_) return -1;
        auto t0 = std::chrono::steady_clock::now();

        for (uint32_t os = 0; os < MAX_SLOTS; ++os) {
            if (os != slot && (slots_[os].pending_restore_gs >= 0 || slots_[os].pending_df_cnt > 0 || slots_[os].pending_gdn_commit > 0 || slots_[os].pending_fa_copy_cnt > 0)) {
                flush_slot_pending(os);
            }
        }

        slot_reset(slot, false);
        slots_[slot].active = true;
        slots_[slot].last_used_tick = ++slot_lru_;
        std::vector<KvPageCopy> cow_copies;
        if (!kv_ensure_writable(slot, 0u, n_toks, cow_copies)) {
            kv_finish_cow_copies(cow_copies);
            slot_reset(slot, false);
            return -1;
        }
        slots_[slot].is_multimodal = true;
        slots_[slot].rope_pos_offset = mrope_delta;
        ((int32_t*)sc_slot_rope_off.cpu_ptr)[slot] = mrope_delta;
        slots_[slot].sp.temperature = temperature;
        slots_[slot].sp.top_k = top_k;
        slots_[slot].sp.top_p = top_p;
        slots_[slot].sp.rng_state = seed ? seed : 0x9E3779B97F4A7C15ull;
        slots_[slot].prompt_tokens.assign(toks, toks + n_toks);
        if (cached_out) *cached_out = 0u;

        bool want_df = (use_dflash_ && W_.dflash.loaded);
        constexpr uint32_t DF_PF_WIN = 256u;
        uint32_t df_start_needed = (n_toks > DF_PF_WIN) ? (n_toks - DF_PF_WIN) : 0u;
        slots_[slot].df_ctx_start = df_start_needed;

        const uint16_t* emb_tbl = (const uint16_t*)W_.embed_tokens.cpu_ptr;
        uint16_t* h_dst = (uint16_t*)sc_h.cpu_ptr;
        constexpr size_t H = Mimo9BConfig::H;

        uint32_t pos = 0u;
        uint32_t last_B = 1u;
        while (pos < n_toks) {
            uint32_t B = std::min<uint32_t>(MAX_CHUNK, n_toks - pos);
            bool is_last = (pos + B == n_toks);
            bool need_df = (want_df && (pos + B > df_start_needed));
            last_B = B;

            // Populate sc_h with text token embeddings, then scatter BF16 vision embeddings at mm_positions
            for (uint32_t i = 0; i < B; ++i) {
                uint32_t tid = (uint32_t)toks[pos + i];
                if (tid >= Mimo9BConfig::VOCAB_SIZE) tid = 0u;
                std::memcpy(h_dst + (size_t)i * H, emb_tbl + (size_t)tid * H, H * 2ull);
            }
            if (mm_positions && mm_embeds_bf16 && num_mm_tokens > 0u) {
                uint32_t pos_end = pos + B;
                for (uint32_t m = 0; m < num_mm_tokens; ++m) {
                    int32_t mp = mm_positions[m];
                    if (mp >= (int32_t)pos && mp < (int32_t)pos_end) {
                        uint32_t local_i = (uint32_t)mp - pos;
                        std::memcpy(h_dst + (size_t)local_i * H, mm_embeds_bf16 + (size_t)m * H, H * 2ull);
                    }
                }
            }

            int32_t*  si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            for (uint32_t i = 0; i < B; ++i) { si[i] = (int32_t)slot; pi[i] = pos + i; }

            if (pos_3d != nullptr) {
                int32_t* p3_dst = (int32_t*)sc_pos_ids_3d.cpu_ptr;
                for (uint32_t axis = 0; axis < 3u; ++axis) {
                    std::memcpy(p3_dst + (size_t)axis * B,
                                pos_3d + (size_t)axis * n_toks + pos,
                                (size_t)B * sizeof(int32_t));
                }
            }

            uint32_t ing_off = need_df ? ((pos < df_start_needed) ? (df_start_needed - pos) : 0u) : 0u;
            uint32_t ing_cnt = need_df ? (B - ing_off) : 0u;
            uint32_t pf_topk = (gpu_topk_mode_ >= 1 && is_last && temperature > 1e-5f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;

            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            enc_forward_32layers(B, B, slot, pos, (B > 1), 0ull, 0ull, false, is_last, B - 1, 1, need_df,
                                 nullptr, 0u, nullptr, 0u, 0u, pf_topk, (pos == 0u),
                                 0u, -1, ing_off, 0u,
                                 /*skip_embed=*/true,
                                 /*pos_3d_addr=*/(pos_3d != nullptr ? sc_pos_ids_3d.gpu_addr : 0ull),
                                 /*has_rope_offset=*/(pos_3d == nullptr && mrope_delta != 0));
            if (need_df) {
                if (is_last) {
                    slots_[slot].pending_df_row_off = 0u;
                    slots_[slot].pending_df_pos     = pos + ing_off;
                    slots_[slot].pending_df_cnt     = ing_cnt;
                    slots_[slot].pending_df_use_map = false;
                    slots_[slot].df_len             = pos + B;
                } else {
                    enc_dflash_ingest(slot, 0u, ing_cnt, pos + ing_off);
                    slots_[slot].df_len = pos + B;
                }
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            pos += B;
        }
        kv_finish_cow_copies(cow_copies);

        std::memcpy(slot_h_last[slot].cpu_ptr,
                    (const uint8_t*)sc_h.cpu_ptr + (size_t)(last_B - 1) * Mimo9BConfig::H * 2ull,
                    Mimo9BConfig::H * 2ull);
        slots_[slot].pos = n_toks;
        slots_[slot].mtp_primed = false;

        uint32_t pf_res_topk = (gpu_topk_mode_ >= 1 && temperature > 1e-5f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
        int32_t first_tok = sample_row(0, slots_[slot].sp, pf_res_topk);
        slots_[slot].last_tok = first_tok;
        slots_[slot].history.clear();
        slots_[slot].history.reserve(512);
        slots_[slot].history.push_back(first_tok);
        if (first_tok_out) *first_tok_out = first_tok;
        if (pf_ms_out) *pf_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // ---- Single-user Decode Step (Escalating 8-Gram -> DFlash Block-16 / Tree -> MTP -> AR) ----
    int step_c1(uint32_t slot, int32_t rem_tokens, int32_t* out_toks, int32_t* out_cnt, int32_t max_emit_cap = 16) {
        ensure_worker_qos();
        if (slot >= MAX_SLOTS || !slots_[slot].active || rem_tokens <= 0) return -1;
        auto& sm = slots_[slot];
        bool has_rope_off = (sm.rope_pos_offset != 0);

        // 0. Move 37 R9/R10: Edit-Boundary >=10-Gram Cooldown-Bypass + Escalating K=15->31->63->127 (B=128 verify!) Lossless Greedy PLD!
        if (use_ngram_ && sm.sp.temperature <= 1e-5f && rem_tokens > 4 && sm.pos + 130u < max_ctx_) {
            bool in_cd = (sm.ngram_cooldown > 0u);
            uint32_t min_ng = in_cd ? 10u : 6u;
            int32_t ng_draft[128];
            uint32_t probe_cap = std::min<uint32_t>(127u, std::min<uint32_t>((uint32_t)std::max(16, max_emit_cap) - 1u, (uint32_t)rem_tokens - 1u));
            uint32_t match_len = 0u;
            uint32_t ng_k = find_ngram_draft(sm.history, ng_draft, probe_cap, min_ng, &match_len);
            if (ng_k >= 6u) {
                uint32_t eff_st = (match_len >= 10u && sm.ngram_streak == 0u) ? 1u : sm.ngram_streak;
                uint32_t cap_ng = (max_emit_cap >= 128 && eff_st >= 3u) ? 127u
                                : ((max_emit_cap >= 64 && eff_st >= 2u) ? 63u
                                : ((max_emit_cap >= 32 && eff_st >= 1u) ? 31u : 15u));
                ng_k = std::min<uint32_t>(ng_k, std::min<uint32_t>(cap_ng, probe_cap));
                if (in_cd) sm.ngram_cooldown = 0u;
                uint32_t start = sm.pos;
                uint32_t B_ver = ng_k + 1u;
                std::vector<KvPageCopy> cow_copies;
                if (!kv_ensure_writable(slot, start, start + B_ver, cow_copies, sm.pending_restore_gs)) {
                    kv_finish_cow_copies(cow_copies);
                    return -1;
                }
                int32_t*  ti = (int32_t*)sc_tok_ids.cpu_ptr;
                int32_t*  si = (int32_t*)sc_slot_ids.cpu_ptr;
                uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
                ti[0] = sm.last_tok; si[0] = (int32_t)slot; pi[0] = start;
                for (uint32_t k = 0u; k < ng_k; ++k) {
                    ti[1u + k] = ng_draft[k]; si[1u + k] = (int32_t)slot; pi[1u + k] = start + 1u + k;
                }
                uint64_t in_mask  = sm.gdn_buf ? (1ull << slot) : 0ull;
                uint64_t out_mask = sm.gdn_buf ? 0ull : (1ull << slot);
                bool cap_df = (use_dflash_ && W_.dflash.loaded && sm.df_len == sm.pos);
                uint32_t rel_src_pg = KV_INVALID_PG;

                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                bool need_bar = false;
                if (sm.pending_restore_gs >= 0) {
                    enc_restore_prefix_from_snap(slot, sm.pending_restore_gs, sm.pending_restore_pos, sm.pending_restore_df_len,
                                                 sm.pending_restore_fa_src_pg, sm.pending_restore_fa_dst_pg, sm.pending_restore_fa_rem);
                    rel_src_pg = sm.pending_restore_fa_src_pg;
                    sm.pending_restore_fa_src_pg = KV_INVALID_PG;
                    sm.pending_restore_fa_dst_pg = KV_INVALID_PG;
                    sm.pending_restore_fa_rem = 0u;
                    sm.pending_restore_gs = -1;
                    need_bar = true;
                }
                if (!cow_copies.empty()) {
                    for (const auto& c : cow_copies) enc_copy_kv_page_prefix(c.src_pg, c.dst_pg, c.n_tok);
                    need_bar = true;
                }
                if (need_bar) mm_enc_barrier(ctx_);
                if (sm.pending_fa_copy_cnt > 0) {
                    enc_fa_tree_copy(slot, sm.pending_fa_src_pos, sm.pending_fa_dst_pos, sm.pending_fa_copy_cnt);
                    sm.pending_fa_copy_cnt = 0;
                }
                if (sm.pending_gdn_commit > 0) {
                    enc_gdn_commit_prefix(slot, sm.pending_gdn_commit, sm.pending_gdn_row_off,
                                          sm.pending_gdn_use_map, sm.pending_gdn_map);
                    sm.pending_gdn_commit = 0;
                    sm.pending_gdn_use_map = false;
                }
                if (sm.pending_df_cnt > 0 && cap_df) {
                    if (!sm.pending_df_use_map) {
                        enc_dflash_ingest(slot, sm.pending_df_row_off, sm.pending_df_cnt, sm.pending_df_pos);
                    } else {
                        uint32_t ing_tot = sm.pending_df_cnt;
                        uint32_t* ir = (uint32_t*)sc_df_ing_rows.cpu_ptr;
                        int32_t*  is = (int32_t*)sc_df_ing_slots.cpu_ptr;
                        uint32_t* ip = (uint32_t*)sc_df_ing_pos.cpu_ptr;
                        for (uint32_t j = 0; j < ing_tot; ++j) {
                            ir[j] = sm.pending_df_rows[j]; is[j] = (int32_t)slot; ip[j] = sm.pending_df_pos + j;
                        }
                        const auto& DF = W_.dflash;
                        struct { uint32_t B, H; } cp{ing_tot, Mimo9BConfig::H};
                        mm_enc_set_pipeline(ctx_, p_df_concat8_gather);
                        for (uint32_t t = 0; t < Mimo9BConfig::DF_NUM_TAPS; ++t)
                            mm_argtable_set_addr(at_, t, sc_df_cap_h[t].gpu_addr);
                        mm_argtable_set_addr(at_, 8, sc_df_ing_rows.gpu_addr);
                        mm_argtable_set_addr(at_, 9, sc_df_concat.gpu_addr);
                        mm_argtable_set_addr(at_, 10, mm_push_constants(ctx_, &cp, sizeof(cp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, ing_tot, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                        enc_q4_linear(DF.fc, sc_df_concat.gpu_addr, 0, sc_df_ctx_h.gpu_addr, ing_tot, 1u, true);
                        bool ing_h = (ing_tot >= 5u);
                        enc_rmsnorm(sc_df_ctx_h.gpu_addr, DF.hidden_norm.gpu_addr, sc_df_ctx_h.gpu_addr, ing_tot, ing_h);
                        struct { uint32_t cnt, slot, start_pos, ring_size, kv_heads; float rope_theta, eps; } ip_p{
                            ing_tot, 0u, 0u, Mimo9BConfig::DF_RING, Mimo9BConfig::DF_KV_HEADS,
                            Mimo9BConfig::ROPE_THETA, Mimo9BConfig::RMS_EPS};
                        uint64_t ipa = mm_push_constants(ctx_, &ip_p, sizeof(ip_p));
                        for (uint32_t l = 0; l < Mimo9BConfig::DF_LAYERS; ++l) {
                            enc_q4_linear(DF.layers[l].k_view, sc_df_ctx_h.gpu_addr, 0, sc_df_ctx_k.gpu_addr, ing_tot, 1u, true, ing_h);
                            enc_q4_linear(DF.layers[l].v_view, sc_df_ctx_h.gpu_addr, 0, sc_df_ctx_v.gpu_addr, ing_tot, 1u, true, ing_h);
                            mm_enc_set_pipeline(ctx_, p_df_kv_ingest_bat);
                            mm_argtable_set_addr(at_, 0, sc_df_ctx_k.gpu_addr);
                            mm_argtable_set_addr(at_, 1, sc_df_ctx_v.gpu_addr);
                            mm_argtable_set_addr(at_, 2, DF.layers[l].k_norm.gpu_addr);
                            mm_argtable_set_addr(at_, 3, sc_df_ing_slots.gpu_addr);
                            mm_argtable_set_addr(at_, 4, sc_df_ing_pos.gpu_addr);
                            mm_argtable_set_addr(at_, 5, df_k_ring[l].gpu_addr);
                            mm_argtable_set_addr(at_, 6, df_v_ring[l].gpu_addr);
                            mm_argtable_set_addr(at_, 7, ipa);
                            mm_enc_set_argtable(ctx_, at_);
                            mm_enc_dispatch_tg(ctx_, Mimo9BConfig::DF_KV_HEADS, ing_tot, 1, 128, 1, 1);
                            mm_enc_barrier(ctx_);
                        }
                    }
                    sm.pending_df_cnt = 0;
                }
                enc_forward_32layers(B_ver, B_ver, slot, start, false, in_mask, out_mask, true, true, 0, B_ver, cap_df,
                                     nullptr, 0u, nullptr, 0u, 0u, 0u, false, 0u, -1, 0u, 0u, false, 0ull, has_rope_off);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                if (rel_src_pg != KV_INVALID_PG) kv_release_one(rel_src_pg);
                kv_finish_cow_copies(cow_copies);

                const int32_t* targ = (const int32_t*)sc_argmax_out.cpu_ptr;
                uint32_t acc = 0u;
                while (acc < ng_k && ng_draft[acc] == targ[acc]) {
                    out_toks[acc] = ng_draft[acc];
                    ++acc;
                }
                int32_t bonus = targ[acc];
                out_toks[acc] = bonus;
                uint32_t n_emit = acc + 1u;
                if (n_emit == B_ver) { sm.gdn_buf ^= 1u; sm.pending_gdn_commit = 0; }
                else { sm.pending_gdn_commit = n_emit; sm.pending_gdn_row_off = 0; sm.pending_gdn_use_map = false; }
                sm.pending_fa_copy_cnt = 0;
                if (cap_df) {
                    sm.pending_df_row_off = 0;
                    sm.pending_df_use_map = false;
                    sm.pending_df_pos = start;
                    sm.pending_df_cnt = n_emit;
                    sm.df_len = start + n_emit;
                }
                sm.pos = start + n_emit;
                sm.last_tok = bonus;
                sm.history.insert(sm.history.end(), out_toks, out_toks + n_emit);
                if (acc >= 10u) sm.ngram_streak = std::min<uint32_t>(eff_st + 1u, 4u);
                else if (acc < 5u) sm.ngram_streak = 0u;
                if (acc < 3u) sm.ngram_cooldown = 3u;
                spec_stats_.cycles += 1; spec_stats_.proposed += ng_k; spec_stats_.accepted += acc; spec_stats_.emitted += n_emit;
                *out_cnt = (int32_t)n_emit;
                return 0;
            } else {
                sm.ngram_streak = 0u;
            }
        }
        if (sm.ngram_cooldown > 0u) --sm.ngram_cooldown;

        // 1. Native DFlash Block-16 Parallel Speculative Decode (100% lossless for T=0 and T>0!)
        if (use_dflash_ && W_.dflash.loaded && sm.df_len == sm.pos &&
            sm.pos + df_c1_bs_ + 2 < max_ctx_ && rem_tokens > 1) {
            uint32_t BS = df_c1_bs_;
            uint32_t K  = BS - 1u;
            int32_t sl = (int32_t)slot;
            int32_t anchor = sm.last_tok;
            uint32_t start = sm.pos;

            auto td0 = std::chrono::steady_clock::now();
            dflash_draft_streams(&sl, &anchor, &start, 1u, BS);
            double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            if (d_ms > 0.5 && d_ms < 50.0) t_c1_draft_ema = 0.85f * t_c1_draft_ema + 0.15f * (float)d_ms;

            const float*   tk_vals = (const float*)sc_df_topk_val.cpu_ptr;
            const int32_t* tk_ids  = (const int32_t*)sc_df_topk_id.cpu_ptr;

            int32_t block_toks[16];
            block_toks[0] = anchor;
            bool stochastic = (sm.sp.temperature > 1e-5f);
            std::vector<FilteredDist> q_dists(K);

            uint32_t max_k = std::min<uint32_t>(K, (uint32_t)rem_tokens - 1u);
            uint32_t eff_K = max_k;
            double cum_conf = 1.0;
            double exp_emit = 1.0;
            double best_rate = 1.0 / (double)(t_c1_ver_ema[1] + t_c1_draft_ema);
            uint32_t best_k = 0u;
            float step_confs[16] = {};
            double p_cal[16] = {};
            double e_lin[17] = {};
            double p_reach[17] = {};
            e_lin[0] = 1.0;
            p_reach[0] = 1.0;

            // Top-4 candidate tokens, probabilities, and (for T>0) exact without-replacement q distributions for fd in {0..5}!
            static constexpr uint32_t MAX_FD = 6u;
            int32_t alt_cand_tok[MAX_FD][4] = {};
            double  alt_cand_p[MAX_FD][4]   = {};
            FilteredDist alt_cand_q[MAX_FD][4];
            uint32_t alt_cand_cnt[MAX_FD]   = {};

            for (uint32_t sk = 0; sk < max_k; ++sk) {
                const float*   vs = tk_vals + sk * 16u;
                const int32_t* is = tk_ids  + sk * 16u;
                double best_v = (double)vs[0];
                double slot_conf = 1.0;
                if (!stochastic) {
                    double sum_e = 0.0;
                    double probs[16];
                    for (uint32_t c = 0; c < 16u; ++c) { probs[c] = std::exp((double)vs[c] - best_v); sum_e += probs[c]; }
                    double inv_e = 1.0 / sum_e;
                    slot_conf = probs[0] * inv_e;
                    block_toks[1u + sk] = is[0];
                    if (sk < MAX_FD) {
                        alt_cand_cnt[sk] = 4u;
                        for (uint32_t r = 0; r < 4u; ++r) {
                            alt_cand_tok[sk][r] = is[r];
                            alt_cand_p[sk][r]   = probs[r] * inv_e;
                        }
                    }
                } else {
                    double inv_t = 1.0 / std::max((double)sm.sp.temperature, 1e-4);
                    double sum_p = 0.0;
                    q_dists[sk].items.resize(16);
                    for (uint32_t c = 0; c < 16u; ++c) {
                        double pr = std::exp(((double)vs[c] - best_v) * inv_t);
                        q_dists[sk].items[c] = {is[c], (float)pr};
                        sum_p += pr;
                    }
                    float inv_s = (float)(1.0 / sum_p);
                    double sum_q2 = 0.0;
                    for (auto& kv : q_dists[sk].items) {
                        kv.second *= inv_s;
                        sum_q2 += (double)kv.second * (double)kv.second;
                    }
                    double u = sm.sp.rand01(), acc_p = 0.0;
                    uint32_t pick = 15u;
                    for (uint32_t c = 0; c < 16u; ++c) {
                        acc_p += q_dists[sk].items[c].second;
                        if (u < acc_p) { pick = c; break; }
                    }
                    block_toks[1u + sk] = is[pick];
                    // Move 37 R5: Simpson Collision Index for T > 0 (unbiased against sampled rank!)
                    slot_conf = std::clamp(std::sqrt(sum_q2), 0.12, 0.995);
                    if (sk < MAX_FD && max_tree_br_ >= 2u) {
                        // Sequential without-replacement draws for exact multi-candidate Leviathan-Chen residual verification!
                        bool used[16] = {};
                        used[pick] = true;
                        alt_cand_tok[sk][0] = is[pick];
                        alt_cand_p[sk][0]   = q_dists[sk].items[pick].second;
                        alt_cand_q[sk][0]   = q_dists[sk];
                        alt_cand_cnt[sk]    = 1u;
                        for (uint32_t r = 1u; r < 4u; ++r) {
                            double rem_p = 0.0;
                            for (uint32_t c = 0; c < 16u; ++c) if (!used[c]) rem_p += q_dists[sk].items[c].second;
                            if (rem_p < 1e-4) break;
                            alt_cand_q[sk][r].items.clear();
                            alt_cand_q[sk][r].items.reserve(16u - r);
                            float inv_r = (float)(1.0 / rem_p);
                            for (uint32_t c = 0; c < 16u; ++c) {
                                if (!used[c]) alt_cand_q[sk][r].items.push_back({is[c], q_dists[sk].items[c].second * inv_r});
                            }
                            double ur = sm.sp.rand01(), ar = 0.0;
                            uint32_t pr_idx = (uint32_t)alt_cand_q[sk][r].items.size() - 1u;
                            for (uint32_t c = 0; c < alt_cand_q[sk][r].items.size(); ++c) {
                                ar += alt_cand_q[sk][r].items[c].second;
                                if (ur < ar) { pr_idx = c; break; }
                            }
                            int32_t picked_tok = alt_cand_q[sk][r].items[pr_idx].first;
                            float orig_p = 0.0f;
                            for (uint32_t c = 0; c < 16u; ++c) {
                                if (!used[c] && is[c] == picked_tok) { used[c] = true; orig_p = q_dists[sk].items[c].second; break; }
                            }
                            alt_cand_tok[sk][r] = picked_tok;
                            alt_cand_p[sk][r]   = orig_p;
                            alt_cand_cnt[sk]    = r + 1u;
                        }
                    }
                }
                step_confs[sk] = (float)slot_conf;
                double cal_conf = std::clamp((double)sm.cal_ema * ((df_alpha_ != 1.0f) ? std::pow(std::max(1e-6, slot_conf), (double)df_alpha_) : slot_conf), 0.02, 0.99);
                p_cal[sk] = cal_conf;
                cum_conf *= cal_conf;
                p_reach[sk + 1u] = cum_conf;
                exp_emit += cum_conf;
                e_lin[sk + 1u] = exp_emit;
                uint32_t b_cand = sk + 2u;
                double rate = exp_emit / (double)(t_c1_ver_ema[std::min<uint32_t>(16u, b_cand)] + t_c1_draft_ema + (1.0 - cum_conf) * t_c1_rb_ema);
                if (rate >= best_rate) { best_rate = rate; best_k = sk + 1u; }

                if (!df_opt_ && dflash_tau_ > 0.0f && cum_conf < (double)dflash_tau_) {
                    eff_K = sk;
                    break;
                }
            }
            if (df_opt_) eff_K = best_k;

            // Move 37 R3: General 4-Branch Bayes-Optimal Caterpillar Speculative Tree (B <= 16, fd in 0..5, ZERO extra DFlash pass!)
            bool use_tree = false;
            uint32_t tree_L0 = eff_K;
            uint32_t n_alt = 0u;
            uint32_t br_fd[3] = {0u, 0u, 0u};
            uint32_t br_rk[3] = {0u, 0u, 0u};
            uint32_t br_len[3] = {0u, 0u, 0u};
            uint32_t br_start[3] = {0u, 0u, 0u};

            if (df_opt_ && max_tree_br_ >= 2u && max_k >= 2u && start > 0u) {
                uint32_t max_alt = std::min<uint32_t>(3u, max_tree_br_ - 1u);
                double beta = std::clamp((double)sm.alt_cont_ema, 0.15, 0.85);
                uint32_t caps[6] = {4u, 6u, 7u, 8u, 12u, 16u};
                for (uint32_t ci = 0; ci < 6u; ++ci) {
                    uint32_t b_cap = std::min<uint32_t>(caps[ci], BS);
                    if (b_cap < 3u) continue;
                    uint32_t l0_max = std::min<uint32_t>(max_k, b_cap - 2u);
                    for (uint32_t l0 = 1u; l0 <= l0_max; ++l0) {
                        uint32_t rem = b_cap - 1u - l0;
                        uint32_t cur_n = 0u;
                        uint32_t c_fd[3] = {}, c_rk[3] = {}, c_len[3] = {};
                        uint32_t next_rk[MAX_FD] = {1u, 1u, 1u, 1u, 1u, 1u};
                        double tree_e = e_lin[l0];
                        while (rem > 0u) {
                            double best_mg = 0.0;
                            int best_act = -1; // 0..5 = add at fd=act, 10..12 = extend branch (act-10)
                            if (cur_n < max_alt) {
                                for (uint32_t fd = 0u; fd < MAX_FD && fd < l0; ++fd) {
                                    if (!stochastic && p_cal[fd] > 0.82) continue;
                                    uint32_t rk = next_rk[fd];
                                    if (rk >= alt_cand_cnt[fd]) continue;
                                    double p_rk = std::clamp((double)sm.cal_ema * alt_cand_p[fd][rk], 0.005, 0.65);
                                    double mg = p_reach[fd] * p_rk;
                                    if (mg > best_mg) { best_mg = mg; best_act = (int)fd; }
                                }
                            }
                            for (uint32_t bi = 0u; bi < cur_n; ++bi) {
                                uint32_t fd = c_fd[bi], cl = c_len[bi];
                                if (cl >= 3u || fd + cl >= max_k) continue;
                                double p_rk = std::clamp((double)sm.cal_ema * alt_cand_p[fd][c_rk[bi]], 0.005, 0.65);
                                double cont_p = 1.0;
                                for (uint32_t j = 1u; j <= cl; ++j) cont_p *= beta * p_cal[fd + j];
                                double mg = p_reach[fd] * p_rk * cont_p;
                                if (mg > best_mg) { best_mg = mg; best_act = 10 + (int)bi; }
                            }
                            if (best_act < 0 || best_mg < 0.02) break;
                            if (best_act < 10) {
                                uint32_t fd = (uint32_t)best_act;
                                c_fd[cur_n] = fd;
                                c_rk[cur_n] = next_rk[fd]++;
                                c_len[cur_n] = 1u;
                                cur_n++;
                            } else {
                                c_len[best_act - 10]++;
                            }
                            tree_e += best_mg;
                            rem--;
                        }
                        if (cur_n == 0u) continue;
                        uint32_t b_tot = 1u + l0;
                        for (uint32_t bi = 0u; bi < cur_n; ++bi) b_tot += c_len[bi];
                        // Exact cost includes measured +0.28ms 1-dv GDN tree overhead + GDN commit replay
                        double rate = tree_e / (double)(t_c1_ver_ema[std::min<uint32_t>(16u, b_tot)] + 0.28f + t_c1_draft_ema + t_c1_rb_ema);
                        if (rate > best_rate) {
                            best_rate = rate;
                            use_tree = true;
                            tree_L0 = l0;
                            n_alt = cur_n;
                            for (uint32_t bi = 0u; bi < cur_n; ++bi) {
                                br_fd[bi] = c_fd[bi]; br_rk[bi] = c_rk[bi]; br_len[bi] = c_len[bi];
                            }
                        }
                    }
                }
            }

            // Build token/position/tree arrays for target verify!
            uint32_t B_ver = use_tree ? (1u + tree_L0) : (eff_K + 1u);
            uint32_t tree_base_pos = use_tree ? start : 0u;
            uint32_t tree_mask_p[8] = {};
            uint32_t tree_fork_pack = 0u, tree_start_pack = 0u;
            int32_t  br_toks[3][4] = {};

            int32_t*  ti = (int32_t*)sc_tok_ids.cpu_ptr;
            int32_t*  si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            if (!use_tree) {
                for (uint32_t k = 0; k < B_ver; ++k) {
                    ti[k] = block_toks[k]; si[k] = sl; pi[k] = start + k;
                }
            } else {
                uint16_t masks[16] = {};
                for (uint32_t i = 0; i <= tree_L0; ++i) {
                    ti[i] = block_toks[i]; si[i] = sl; pi[i] = start + i;
                    masks[i] = (uint16_t)((1u << (i + 1u)) - 1u);
                }
                uint32_t cur = 1u + tree_L0;
                for (uint32_t bi = 0u; bi < n_alt; ++bi) {
                    br_start[bi] = cur;
                    uint32_t fd = br_fd[bi], rk = br_rk[bi], bl = br_len[bi];
                    tree_fork_pack  |= (fd << (bi * 8u));
                    tree_start_pack |= (cur << (bi * 8u));
                    uint16_t pref_m = (uint16_t)((1u << (fd + 1u)) - 1u);
                    for (uint32_t j = 0u; j < bl; ++j) {
                        int32_t tok = (j == 0u) ? alt_cand_tok[fd][rk] : block_toks[1u + fd + j];
                        br_toks[bi][j] = tok;
                        uint32_t idx = cur + j;
                        ti[idx] = tok; si[idx] = sl; pi[idx] = start + fd + 1u + j;
                        masks[idx] = (uint16_t)(pref_m | (((1u << (j + 1u)) - 1u) << cur));
                    }
                    cur += bl;
                }
                B_ver = cur;
                tree_fork_pack |= (n_alt << 24);
                for (uint32_t i = 0u; i < 8u; ++i) {
                    tree_mask_p[i] = (uint32_t)masks[2u * i] | ((uint32_t)masks[2u * i + 1u] << 16);
                }
            }
            uint64_t in_mask  = sm.gdn_buf ? (1ull << slot) : 0ull;
            uint64_t out_mask = sm.gdn_buf ? 0ull : (1ull << slot);

            std::vector<KvPageCopy> cow_copies;
            if (!kv_ensure_writable(slot, start, start + B_ver, cow_copies)) {
                kv_finish_cow_copies(cow_copies);
                return -1;
            }
            auto tv0 = std::chrono::steady_clock::now();
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (!cow_copies.empty()) {
                for (const auto& c : cow_copies) enc_copy_kv_page_prefix(c.src_pg, c.dst_pg, c.n_tok);
                mm_enc_barrier(ctx_);
            }
            uint32_t ver_topk = (gpu_topk_mode_ >= 2 && stochastic && sm.sp.top_k >= 1 && sm.sp.top_k <= 64) ? (uint32_t)sm.sp.top_k : 0u;
            enc_forward_32layers(B_ver, B_ver, slot, start, false, in_mask, out_mask, true, true, 0, B_ver, true,
                                 nullptr, tree_base_pos, use_tree ? tree_mask_p : nullptr, tree_fork_pack, tree_start_pack, ver_topk,
                                 false, 0u, -1, 0u, 0u, false, 0ull, has_rope_off);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            kv_finish_cow_copies(cow_copies);
            double v_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            if (B_ver >= 1u && B_ver <= 16u && v_ms > 1.0 && v_ms < 120.0) {
                float v_eff = std::max(1.0f, (float)v_ms - (use_tree ? 0.28f : 0.0f));
                if (!t_c1_ver_scaled) {
                    if (c1_ver_warmup_ < 1u) {
                        ++c1_ver_warmup_; // Cold-spike guard: never calibrate EMA table off first page-fault spike!
                    } else {
                        float scale = std::clamp(v_eff / t_c1_ver_ema[B_ver], 0.30f, 1.35f);
                        if (std::fabs(scale - 1.0f) > 0.15f) {
                            for (uint32_t bi = 1u; bi <= 16u; ++bi) t_c1_ver_ema[bi] *= scale;
                        } else {
                            t_c1_ver_ema[B_ver] = 0.85f * t_c1_ver_ema[B_ver] + 0.15f * v_eff;
                        }
                        t_c1_ver_scaled = true;
                    }
                } else {
                    t_c1_ver_ema[B_ver] = 0.85f * t_c1_ver_ema[B_ver] + 0.15f * v_eff;
                }
            }

            uint32_t acc = 0;
            uint32_t b0_acc = 0;
            int32_t  won_alt = -1;
            int32_t  bonus = 0;
            uint32_t check_K = use_tree ? tree_L0 : eff_K;

            if (!stochastic) {
                const int32_t* targ = (const int32_t*)sc_argmax_out.cpu_ptr;
                while (acc < check_K && block_toks[1u + acc] == targ[acc]) {
                    out_toks[acc] = block_toks[1u + acc];
                    ++acc;
                }
                b0_acc = acc;
                if (use_tree && acc < check_K) {
                    int32_t t_want = targ[acc];
                    for (uint32_t bi = 0u; bi < n_alt; ++bi) {
                        if (br_fd[bi] == acc && br_toks[bi][0] == t_want) {
                            won_alt = (int32_t)bi;
                            out_toks[acc++] = t_want;
                            uint32_t j = 0u;
                            while (j + 1u < br_len[bi] && br_toks[bi][j + 1u] == targ[br_start[bi] + j]) {
                                out_toks[acc++] = br_toks[bi][j + 1u];
                                ++j;
                            }
                            bonus = targ[br_start[bi] + j];
                            out_toks[acc] = bonus;
                            if (br_len[bi] >= 2u) {
                                sm.alt_cont_num = 0.90f * sm.alt_cont_num + (j > 0u ? 1.0f : 0.0f);
                                sm.alt_cont_den = 0.90f * sm.alt_cont_den + 1.0f;
                                sm.alt_cont_ema = std::clamp(sm.alt_cont_num / std::max(sm.alt_cont_den, 0.5f), 0.15f, 0.85f);
                            }
                            break;
                        }
                    }
                }
                if (won_alt < 0) {
                    bonus = targ[acc];
                    out_toks[acc] = bonus;
                }
            } else {
                bool rej = false;
                for (uint32_t k = 0; k < check_K; ++k) {
                    auto p_cur = ver_topk
                        ? build_filtered_dist_from_topk(k, ver_topk, ver_topk, sm.sp.temperature, sm.sp.top_p)
                        : build_filtered_dist((const float*)sc_logits.cpu_ptr + (uint64_t)k * Mimo9BConfig::VOCAB_SIZE,
                                              Mimo9BConfig::VOCAB_SIZE, sm.sp.temperature, sm.sp.top_k, sm.sp.top_p,
                                              ((const int32_t*)sc_argmax_out.cpu_ptr)[k]);
                    int32_t dt = block_toks[1u + k];
                    float pv = dist_prob(p_cur, dt), qv = dist_prob(q_dists[k], dt);
                    float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (sm.sp.rand01() <= ratio) {
                        out_toks[acc++] = dt;
                    } else {
                        b0_acc = acc;
                        p_cur = build_residual_dist(p_cur, q_dists[k]);
                        if (use_tree) {
                            // Sequential multi-candidate exact Leviathan-Chen residual verification across sibling alt branches!
                            for (uint32_t bi = 0u; bi < n_alt; ++bi) {
                                if (br_fd[bi] != k) continue;
                                int32_t dt_a = br_toks[bi][0];
                                const auto& qa = alt_cand_q[k][br_rk[bi]];
                                float pva = dist_prob(p_cur, dt_a), qva = dist_prob(qa, dt_a);
                                float ra = (qva > 0.0f) ? std::min(1.0f, pva / qva) : 0.0f;
                                if (sm.sp.rand01() <= ra) {
                                    won_alt = (int32_t)bi;
                                    out_toks[acc++] = dt_a;
                                    bool alt_rej = false;
                                    uint32_t j = 0u;
                                    for (; j + 1u < br_len[bi]; ++j) {
                                        auto ap_dist = ver_topk
                                            ? build_filtered_dist_from_topk(br_start[bi] + j, ver_topk, ver_topk, sm.sp.temperature, sm.sp.top_p)
                                            : build_filtered_dist((const float*)sc_logits.cpu_ptr + (uint64_t)(br_start[bi] + j) * Mimo9BConfig::VOCAB_SIZE,
                                                                  Mimo9BConfig::VOCAB_SIZE, sm.sp.temperature, sm.sp.top_k, sm.sp.top_p,
                                                                  ((const int32_t*)sc_argmax_out.cpu_ptr)[br_start[bi] + j]);
                                        int32_t ndt = br_toks[bi][j + 1u];
                                        const auto& nq = q_dists[k + 1u + j];
                                        float npv = dist_prob(ap_dist, ndt), nqv = dist_prob(nq, ndt);
                                        float nrat = (nqv > 0.0f) ? std::min(1.0f, npv / nqv) : 0.0f;
                                        if (sm.sp.rand01() <= nrat) {
                                            out_toks[acc++] = ndt;
                                        } else {
                                            bonus = sample_residual(ap_dist, nq, sm.sp);
                                            out_toks[acc] = bonus;
                                            alt_rej = true;
                                            break;
                                        }
                                    }
                                    if (!alt_rej) {
                                        bonus = sample_row(br_start[bi] + br_len[bi] - 1u, sm.sp, ver_topk);
                                        out_toks[acc] = bonus;
                                    }
                                    if (br_len[bi] >= 2u) {
                                        sm.alt_cont_num = 0.90f * sm.alt_cont_num + (j > 0u ? 1.0f : 0.0f);
                                        sm.alt_cont_den = 0.90f * sm.alt_cont_den + 1.0f;
                                        sm.alt_cont_ema = std::clamp(sm.alt_cont_num / std::max(sm.alt_cont_den, 0.5f), 0.15f, 0.85f);
                                    }
                                    break;
                                } else {
                                    p_cur = build_residual_dist(p_cur, qa);
                                }
                            }
                        }
                        if (won_alt < 0) {
                            bonus = sample_dist(p_cur, sm.sp);
                            out_toks[acc] = bonus;
                        }
                        rej = true;
                        break;
                    }
                }
                if (!rej) { b0_acc = acc; bonus = sample_row(check_K, sm.sp, ver_topk); out_toks[acc] = bonus; }
            }

            // Unbiased Wald-Identity Martingale calibration update (on primary spine!)
            if (check_K > 0u) {
                uint32_t checked = std::min(check_K, b0_acc + 1u);
                float sum_c = 0.0f;
                for (uint32_t i = 0; i < checked; ++i) sum_c += std::max(step_confs[i], 0.05f);
                sm.cal_num = 0.85f * sm.cal_num + (float)b0_acc;
                sm.cal_den = 0.85f * sm.cal_den + sum_c;
                sm.cal_ema = std::clamp(sm.cal_num / std::max(sm.cal_den, 0.5f), 0.30f, 1.00f);
            }

            uint32_t n_emit = acc + 1u;
            if (!use_tree) {
                if (n_emit == B_ver) { sm.gdn_buf ^= 1u; sm.pending_gdn_commit = 0; }
                else { sm.pending_gdn_commit = n_emit; sm.pending_gdn_row_off = 0; sm.pending_gdn_use_map = false; }
                sm.pending_fa_copy_cnt = 0;
                sm.pending_df_row_off = 0;
                sm.pending_df_use_map = false;
            } else if (won_alt < 0) {
                // Spine won! Rows 0..n_emit-1 are contiguous in FA KV, GDN ver, and DFlash taps!
                sm.pending_gdn_commit = n_emit;
                sm.pending_gdn_row_off = 0;
                sm.pending_gdn_use_map = false;
                sm.pending_fa_copy_cnt = 0;
                sm.pending_df_row_off = 0;
                sm.pending_df_use_map = false;
            } else {
                // Alternate branch won_alt won! Pack exact non-contiguous winning path [0..fd, bs..bs+alt_emit-1]!
                uint32_t fd = br_fd[won_alt], bs = br_start[won_alt];
                uint32_t alt_emit = n_emit - (fd + 1u);
                sm.pending_gdn_map[0] = sm.pending_gdn_map[1] = sm.pending_gdn_map[2] = sm.pending_gdn_map[3] = 0u;
                for (uint32_t i = 0u; i < n_emit; ++i) {
                    uint32_t rr = (i <= fd) ? i : (bs + (i - fd - 1u));
                    sm.pending_gdn_map[i >> 2] |= (rr << ((i & 3u) * 8u));
                    sm.pending_df_rows[i] = rr;
                }
                sm.pending_gdn_commit = n_emit;
                sm.pending_gdn_row_off = 0;
                sm.pending_gdn_use_map = true;
                sm.pending_fa_copy_cnt = alt_emit;
                sm.pending_fa_src_pos = start + bs;
                sm.pending_fa_dst_pos = start + fd + 1u;
                sm.pending_df_row_off = 0;
                sm.pending_df_use_map = true;
            }
            sm.pending_df_pos = start;
            sm.pending_df_cnt = n_emit;
            sm.pos = start + n_emit;
            sm.df_len = sm.pos;
            sm.last_tok = bonus;
            sm.history.insert(sm.history.end(), out_toks, out_toks + n_emit);
            spec_stats_.cycles += 1; spec_stats_.proposed += (B_ver - 1u); spec_stats_.accepted += acc; spec_stats_.emitted += n_emit;
            *out_cnt = (int32_t)n_emit;
            return 0;
        }

        if (!use_mtp_ || !W_.mtp.present || kv_mtp_k.buf == nullptr || !sm.mtp_primed || mtp_k_ == 0 ||
            rem_tokens == 1 || sm.pos + mtp_k_ + 2 >= max_ctx_) {
            flush_slot_pending(slot);
            if (sm.pos >= max_ctx_) return -1;
            std::vector<KvPageCopy> cow_copies;
            if (!kv_ensure_writable(slot, sm.pos, sm.pos + 1u, cow_copies)) {
                kv_finish_cow_copies(cow_copies);
                return -1;
            }
            ((int32_t*)sc_tok_ids.cpu_ptr)[0] = sm.last_tok;
            ((int32_t*)sc_slot_ids.cpu_ptr)[0] = (int32_t)slot;
            ((uint32_t*)sc_pos_ids.cpu_ptr)[0] = sm.pos;
            uint64_t mask = sm.gdn_buf ? (1ull << slot) : 0ull;
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            if (!cow_copies.empty()) {
                for (const auto& c : cow_copies) enc_copy_kv_page_prefix(c.src_pg, c.dst_pg, c.n_tok);
                mm_enc_barrier(ctx_);
            }
            uint32_t ar_topk = (gpu_topk_mode_ >= 1 && sm.sp.temperature > 1e-5f && sm.sp.top_k >= 1 && sm.sp.top_k <= 64) ? (uint32_t)sm.sp.top_k : 0u;
            enc_forward_32layers(1, 1, slot, sm.pos, false, mask, mask, false, true, 0, 1, false,
                                 nullptr, 0u, nullptr, 0u, 0u, ar_topk, false, 0u, -1, 0u, 0u, false, 0ull, has_rope_off);
            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            kv_finish_cow_copies(cow_copies);
            int32_t nxt = sample_row(0, sm.sp, ar_topk);
            sm.pos += 1; sm.mtp_primed = false; sm.last_tok = nxt;
            sm.history.push_back(nxt);
            out_toks[0] = nxt; *out_cnt = 1;
            return 0;
        }

        uint32_t K = std::min<uint32_t>(mtp_k_, (uint32_t)rem_tokens - 1u);
        uint32_t B = K + 1u;
        bool stochastic = (sm.sp.temperature > 1e-5f);
        uint64_t in_mask  = sm.gdn_buf ? (1ull << slot) : 0ull;
        uint64_t out_mask = sm.gdn_buf ? 0ull : (1ull << slot);

        int32_t draft_toks[8];
        draft_toks[0] = sm.last_tok;
        std::vector<FilteredDist> draft_dists;
        std::vector<KvPageCopy> cow_copies;
        if (!kv_ensure_writable(slot, sm.pos, sm.pos + B, cow_copies, sm.pending_restore_gs)) {
            kv_finish_cow_copies(cow_copies);
            return -1;
        }

        if (!stochastic) {
            // Prepare any pending MTP KV refresh from previous step
            uint32_t B_ref = sm.pending_mtp_cnt;
            if (B_ref > 0) {
                int32_t* rt  = (int32_t*)sc_mtp_ref_toks.cpu_ptr;
                int32_t* rs  = (int32_t*)sc_mtp_ref_slots.cpu_ptr;
                uint32_t* rp = (uint32_t*)sc_mtp_ref_pos.cpu_ptr;
                for (uint32_t i = 0; i < B_ref; ++i) {
                    rt[i] = sm.pending_mtp_toks[i]; rs[i] = (int32_t)slot; rp[i] = sm.pending_mtp_pos[i];
                }
                std::memcpy(sc_mtp_ref_h.cpu_ptr, slot_mtp_ref_h[slot].cpu_ptr, (size_t)B_ref * Mimo9BConfig::H * 2ull);
                sm.pending_mtp_cnt = 0;
            }
            int32_t* ti  = (int32_t*)sc_tok_ids.cpu_ptr;
            int32_t* si  = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            ti[0] = sm.last_tok;
            for (uint32_t i = 0; i < B; ++i) { si[i] = (int32_t)slot; pi[i] = sm.pos + i; }
            for (uint32_t d = 0; d < K; ++d) pi[16u + d] = sm.mtp_pos + d;
            uint32_t rel_src_pg = KV_INVALID_PG;

            // 1 SINGLE COMMAND BUFFER: pending restore + pending GDN commit + pending MTP refresh + K chained MTP drafts + Target verify!
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            bool need_bar = false;
            if (sm.pending_restore_gs >= 0) {
                enc_restore_prefix_from_snap(slot, sm.pending_restore_gs, sm.pending_restore_pos, sm.pending_restore_df_len,
                                             sm.pending_restore_fa_src_pg, sm.pending_restore_fa_dst_pg, sm.pending_restore_fa_rem);
                rel_src_pg = sm.pending_restore_fa_src_pg;
                sm.pending_restore_fa_src_pg = KV_INVALID_PG;
                sm.pending_restore_fa_dst_pg = KV_INVALID_PG;
                sm.pending_restore_fa_rem = 0u;
                sm.pending_restore_gs = -1;
                need_bar = true;
            }
            if (!cow_copies.empty()) {
                for (const auto& c : cow_copies) enc_copy_kv_page_prefix(c.src_pg, c.dst_pg, c.n_tok);
                need_bar = true;
            }
            if (need_bar) mm_enc_barrier(ctx_);
            if (sm.pending_gdn_commit > 0) {
                enc_gdn_commit_prefix(slot, sm.pending_gdn_commit, sm.pending_gdn_row_off);
                sm.pending_gdn_commit = 0;
            }
            if (B_ref > 0) {
                enc_mtp_step(sc_mtp_ref_h.gpu_addr, B_ref, false, 0, slot, false,
                             sc_mtp_ref_toks.gpu_addr, sc_mtp_ref_pos.gpu_addr, false, 0, sc_mtp_ref_slots.gpu_addr);
            }
            uint64_t cur_h = slot_h_last[slot].gpu_addr;
            for (uint32_t d = 0; d < K; ++d) {
                enc_mtp_step(cur_h, 1, false, sm.mtp_pos + d, slot, true,
                             sc_tok_ids.gpu_addr + (uint64_t)d * 4ull,
                             sc_pos_ids.gpu_addr + (uint64_t)(16u + d) * 4ull, true, d + 1u);
                cur_h = sc_mtp_h.gpu_addr;
            }
            enc_forward_32layers(B, B, slot, sm.pos, false, in_mask, out_mask, true, true, 0, B,
                                 false, nullptr, 0u, nullptr, 0u, 0u, 0u, false, 0u, -1, 0u, 0u, false, 0ull, has_rope_off);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            if (rel_src_pg != KV_INVALID_PG) kv_release_one(rel_src_pg);
            kv_finish_cow_copies(cow_copies);
            for (uint32_t i = 0; i < B; ++i) draft_toks[i] = ti[i];
        } else {
            flush_slot_pending(slot);
            if (!cow_copies.empty()) {
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                for (const auto& c : cow_copies) enc_copy_kv_page_prefix(c.src_pg, c.dst_pg, c.n_tok);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                kv_finish_cow_copies(cow_copies);
            }
            draft_dists.resize(K);
            uint64_t cur_h = slot_h_last[slot].gpu_addr;
            for (uint32_t d = 0; d < K; ++d) {
                ((int32_t*)sc_mtp_toks.cpu_ptr)[0] = draft_toks[d];
                ((int32_t*)sc_slot_ids.cpu_ptr)[0] = (int32_t)slot;
                ((uint32_t*)sc_pos_ids.cpu_ptr)[0] = sm.mtp_pos + d;
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                enc_mtp_step(cur_h, 1, false, sm.mtp_pos + d, slot, true);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                draft_dists[d] = build_filtered_dist((const float*)sc_logits.cpu_ptr, Mimo9BConfig::VOCAB_SIZE, sm.sp.temperature, sm.sp.top_k, sm.sp.top_p);
                draft_toks[d + 1] = sample_dist(draft_dists[d], sm.sp);
                cur_h = sc_mtp_h.gpu_addr;
            }
            int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
            int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            for (uint32_t i = 0; i < B; ++i) { ti[i] = draft_toks[i]; si[i] = (int32_t)slot; pi[i] = sm.pos + i; }
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            enc_forward_32layers(B, B, slot, sm.pos, false, in_mask, out_mask, true, true, 0, B,
                                 false, nullptr, 0u, nullptr, 0u, 0u, 0u, false, 0u, -1, 0u, 0u, false, 0ull, has_rope_off);
            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
        }

        uint32_t n_acc = 0;
        int32_t bonus = 0;
        if (!stochastic) {
            const int32_t* targ = (const int32_t*)sc_argmax_out.cpu_ptr;
            while (n_acc < K && targ[n_acc] == draft_toks[n_acc + 1]) { out_toks[n_acc] = draft_toks[n_acc + 1]; ++n_acc; }
            bonus = targ[n_acc];
            out_toks[n_acc] = bonus;
        } else {
            bool rej = false;
            for (uint32_t d = 0; d < K; ++d) {
                const float* lg = (const float*)sc_logits.cpu_ptr + (uint64_t)d * Mimo9BConfig::VOCAB_SIZE;
                auto p_dist = build_filtered_dist(lg, Mimo9BConfig::VOCAB_SIZE, sm.sp.temperature, sm.sp.top_k, sm.sp.top_p);
                int32_t dt = draft_toks[d + 1];
                float pv = dist_prob(p_dist, dt), qv = dist_prob(draft_dists[d], dt);
                float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                if (sm.sp.rand01() <= ratio) out_toks[n_acc++] = dt;
                else { bonus = sample_residual(p_dist, draft_dists[d], sm.sp); out_toks[n_acc] = bonus; rej = true; break; }
            }
            if (!rej) { bonus = sample_row(K, sm.sp); out_toks[n_acc] = bonus; }
        }

        uint32_t n_emit = n_acc + 1u;
        if (n_emit == B) {
            sm.gdn_buf ^= 1u;
            sm.pending_gdn_commit = 0;
        } else {
            sm.pending_gdn_commit = n_emit;
            sm.pending_gdn_row_off = 0;
        }
        std::memcpy(slot_h_last[slot].cpu_ptr,
                    (const uint8_t*)sc_h.cpu_ptr + (size_t)(n_emit - 1u) * Mimo9BConfig::H * 2ull,
                    Mimo9BConfig::H * 2ull);
        if (n_emit > 1u) {
            uint32_t rc = n_emit - 1u;
            sm.pending_mtp_cnt = rc;
            std::memcpy(slot_mtp_ref_h[slot].cpu_ptr, sc_h.cpu_ptr, (size_t)rc * Mimo9BConfig::H * 2ull);
            for (uint32_t j = 0; j < rc; ++j) {
                sm.pending_mtp_toks[j] = out_toks[j];
                sm.pending_mtp_pos[j]  = sm.pos + j;
            }
        }
        sm.pos += n_emit;
        sm.mtp_pos = sm.pos - 1u;
        sm.last_tok = bonus;
        spec_stats_.cycles += 1; spec_stats_.proposed += K; spec_stats_.accepted += n_acc; spec_stats_.emitted += n_emit;
        *out_cnt = (int32_t)n_emit;
        return 0;
    }

    // ---- Batched c2..c4 Concurrent Decode (Single-CB Batched Built-in MTP K=1..3 -> Batched AR) ----
    int step_batch(const int32_t* slot_list, int32_t n_slots, int32_t* out_toks, int32_t* out_cnts) {
        ensure_worker_qos();
        if (n_slots <= 0 || n_slots > (int32_t)MAX_SLOTS) return -1;
        uint32_t B_streams = (uint32_t)n_slots;
        bool any_rope_off = false;
        for (uint32_t i = 0; i < B_streams; ++i) {
            if (slots_[slot_list[i]].rope_pos_offset != 0) { any_rope_off = true; break; }
        }

        // 1. Move 37 R10: Batched Lossless DFlash across c2..c64 (c64 64x2 in B=128, c32 32x4 in B=128, c16 16x6..8!)
        uint32_t max_df_streams = c64_spec_ ? 64u : 32u;
        bool can_df = (B_streams <= max_df_streams && use_dflash_ && W_.dflash.loaded && df_c4_bs_ >= 2u);
        for (uint32_t i = 0; i < B_streams && can_df; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            if (slots_[s].df_len != slots_[s].pos || slots_[s].pos + df_c4_bs_ + 2u >= max_ctx_) can_df = false;
        }
        if (can_df) {
            uint32_t eff_cap = (B_streams > 32u)
                ? std::min<uint32_t>(MAX_VERIFY_B, std::max<uint32_t>(c64_spec_ * B_streams, B_streams * 2u))
                : ((B_streams > 16u)
                    ? std::min<uint32_t>(MAX_VERIFY_B, std::max<uint32_t>(c32_max_b_, B_streams * 2u))
                    : ((B_streams > 8u)
                        ? std::min<uint32_t>(MAX_VERIFY_B, std::max<uint32_t>(c16_max_b_, B_streams * 2u))
                        : ((B_streams > 4u) ? std::max<uint32_t>(c4_max_b_, 32u) : c4_max_b_)));
            uint32_t BS = (B_streams > 32u)
                ? std::max<uint32_t>(2u, std::min<uint32_t>(4u, eff_cap / B_streams))
                : ((B_streams > 16u)
                    ? std::max<uint32_t>(2u, std::min<uint32_t>(df_c4_bs_, eff_cap / B_streams))
                    : ((B_streams > 8u)
                        ? std::max<uint32_t>(2u, std::min<uint32_t>(df_c4_bs_, eff_cap / B_streams))
                        : ((B_streams > 4u)
                            ? std::max<uint32_t>(2u, std::min<uint32_t>(df_c4_bs_, 32u / B_streams))
                            : ((c4_draft_m16_ && eff_cap <= 16u)
                                ? std::min<uint32_t>(std::max<uint32_t>(df_c4_bs_, 4u), std::max<uint32_t>(2u, 16u / B_streams))
                                : std::min<uint32_t>(std::max<uint32_t>(df_c4_bs_, 5u), (16u / B_streams) + 1u)))));
            uint32_t K  = BS - 1u;
            int32_t anchors[MAX_SLOTS];
            uint32_t starts[MAX_SLOTS];
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                anchors[i] = slots_[s].last_tok;
                starts[i]  = slots_[s].pos;
            }
            auto td0 = std::chrono::steady_clock::now();
            dflash_draft_streams(slot_list, anchors, starts, B_streams, BS);
            double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            if (d_ms > 0.5 && d_ms < 50.0) t_b_draft_ema = 0.85f * t_b_draft_ema + 0.15f * (float)d_ms;

            const float*   tk_vals = (const float*)sc_df_topk_val.cpu_ptr;
            const int32_t* tk_ids  = (const int32_t*)sc_df_topk_id.cpu_ptr;
            int32_t raw_drafts[MAX_SLOTS][16] = {};
            float   raw_confs[MAX_SLOTS][16] = {};
            float   cum_p[MAX_SLOTS][16] = {};
            std::vector<std::vector<FilteredDist>> q_dists(B_streams, std::vector<FilteredDist>(K));

            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                bool stochastic = (slots_[s].sp.temperature > 1e-5f);
                double surv = 1.0;
                for (uint32_t sk = 0; sk < K; ++sk) {
                    uint32_t row = i * K + sk;
                    const float*   vs = tk_vals + row * 16u;
                    const int32_t* is = tk_ids  + row * 16u;
                    double best_v = (double)vs[0];
                    double slot_conf = 1.0;
                    if (!stochastic) {
                        double sum_e = 0.0;
                        for (uint32_t c = 0; c < 16u; ++c) sum_e += std::exp((double)vs[c] - best_v);
                        slot_conf = 1.0 / sum_e;
                        raw_drafts[i][sk] = is[0];
                    } else {
                        double inv_t = 1.0 / std::max((double)slots_[s].sp.temperature, 1e-4);
                        double sum_p = 0.0;
                        q_dists[i][sk].items.resize(16);
                        for (uint32_t c = 0; c < 16u; ++c) {
                            double pr = std::exp(((double)vs[c] - best_v) * inv_t);
                            q_dists[i][sk].items[c] = {is[c], (float)pr};
                            sum_p += pr;
                        }
                        float inv_s = (float)(1.0 / sum_p);
                        double sum_q2 = 0.0;
                        for (auto& kv : q_dists[i][sk].items) {
                            kv.second *= inv_s;
                            sum_q2 += (double)kv.second * (double)kv.second;
                        }
                        double u = slots_[s].sp.rand01(), acc_p = 0.0;
                        uint32_t pick = 15u;
                        for (uint32_t c = 0; c < 16u; ++c) {
                            acc_p += q_dists[i][sk].items[c].second;
                            if (u < acc_p) { pick = c; break; }
                        }
                        raw_drafts[i][sk] = is[pick];
                        slot_conf = std::clamp(std::sqrt(sum_q2), 0.12, 0.995);
                    }
                    raw_confs[i][sk] = (float)slot_conf;
                    surv *= std::clamp((double)slots_[s].cal_ema * slot_conf, 0.02, 0.99);
                    cum_p[i][sk] = (float)surv;
                }
            }

            // Hardware-aligned Marginal-Cost Bayes R* allocation (default B_tot <= 16; up to 32 on 80-core M5 Ultra!)
            uint32_t kr[MAX_SLOTS] = {};
            uint32_t best_kr[MAX_SLOTS] = {};
            uint32_t max_b_tot = std::min<uint32_t>(eff_cap, B_streams * BS);
            auto pred_batch_ms = [&](uint32_t m) -> double {
                uint32_t mc = std::min<uint32_t>(256u, m);
                float v = (mc <= 16u) ? t_c1_ver_ema[mc]
                        : (mc <= 32u ? (t_b_m32_ema - 0.05f * (float)(32u - mc))
                                     : (mc <= 64u ? (t_b_m64_ema - 0.04f * (float)(64u - mc))
                                                  : (mc <= 128u ? (t_b_m128_ema - 0.04f * (float)(128u - mc))
                                                                : (t_b_m256_ema - 0.06f * (float)(256u - mc)))));
                if (mc >= 9u && mc <= 16u) v = t_b_m16_ema - 0.06f * (float)(16u - mc);
                return (double)(v + t_b_draft_ema);
            };
            if (df_opt_) {
                uint32_t cur_m = B_streams;
                double cur_e = (double)B_streams;
                double best_rate = cur_e / pred_batch_ms(cur_m);
                while (cur_m < max_b_tot) {
                    int best_r = -1;
                    float best_g = -1.0f;
                    for (uint32_t r = 0; r < B_streams; ++r) {
                        if (kr[r] < K && cum_p[r][kr[r]] > best_g) {
                            best_g = cum_p[r][kr[r]];
                            best_r = (int)r;
                        }
                    }
                    if (best_r < 0 || best_g < 0.03f) break;
                    kr[best_r]++;
                    cur_m++;
                    cur_e += (double)best_g;
                    double rate = cur_e / pred_batch_ms(cur_m);
                    if (rate >= best_rate) {
                        best_rate = rate;
                        for (uint32_t r = 0; r < B_streams; ++r) best_kr[r] = kr[r];
                    }
                }
            } else {
                for (uint32_t r = 0; r < B_streams; ++r) best_kr[r] = K;
            }

            VarSlotLayout vlay;
            vlay.enabled = true;
            vlay.n_streams = B_streams;
            int32_t block_toks[MAX_VERIFY_B];
            int32_t*  si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            uint64_t in_mask = 0ull;
            uint32_t B_tot = 0u;
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                if (slots_[s].gdn_buf) in_mask |= (1ull << s);
                vlay.off[i] = B_tot;
                vlay.cnt[i] = best_kr[i] + 1u;
                block_toks[B_tot] = anchors[i];
                si[B_tot] = (int32_t)s;
                pi[B_tot] = starts[i];
                ++B_tot;
                for (uint32_t k = 0; k < best_kr[i]; ++k) {
                    block_toks[B_tot] = raw_drafts[i][k];
                    si[B_tot] = (int32_t)s;
                    pi[B_tot] = starts[i] + 1u + k;
                    ++B_tot;
                }
            }
            std::memcpy(sc_tok_ids.cpu_ptr, block_toks, B_tot * sizeof(int32_t));
            uint64_t out_mask = ~in_mask;

            std::vector<KvPageCopy> cow_copies;
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                if (!kv_ensure_writable(s, starts[i], starts[i] + best_kr[i] + 1u, cow_copies)) {
                    kv_finish_cow_copies(cow_copies);
                    return -1;
                }
            }

            auto tv0 = std::chrono::steady_clock::now();
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (!cow_copies.empty()) {
                for (const auto& c : cow_copies) enc_copy_kv_page_prefix(c.src_pg, c.dst_pg, c.n_tok);
                mm_enc_barrier(ctx_);
            }
            uint32_t batch_topk = 0u;
            bool batch_topk_ok = (gpu_topk_mode_ >= 1);
            for (uint32_t i = 0; i < B_streams && batch_topk_ok; ++i) {
                const auto& sp = slots_[slot_list[i]].sp;
                if (sp.temperature > 1e-5f) {
                    if (sp.top_k >= 1 && sp.top_k <= 64) batch_topk = std::max(batch_topk, (uint32_t)sp.top_k);
                    else { batch_topk_ok = false; break; }
                }
            }
            if (!batch_topk_ok) batch_topk = 0u;
            enc_forward_32layers(B_tot, 1u, 0, 0, false, in_mask, out_mask, true, true, 0, B_tot, true, &vlay, 0u, nullptr, 0u, 0u, batch_topk,
                                 false, 0u, -1, 0u, 0u, false, 0ull, any_rope_off);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            kv_finish_cow_copies(cow_copies);
            double v_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            if (v_ms > 2.0 && v_ms < 200.0) {
                if (!t_b_ver_scaled) {
                    if (b_ver_warmup_ < 1u) {
                        ++b_ver_warmup_;
                    } else {
                        float ref = (B_tot <= 16u) ? t_b_m16_ema : ((B_tot <= 32u) ? t_b_m32_ema : ((B_tot <= 64u) ? t_b_m64_ema : ((B_tot <= 128u) ? t_b_m128_ema : t_b_m256_ema)));
                        float scale = std::clamp((float)v_ms / ref, 0.30f, 1.35f);
                        if (std::fabs(scale - 1.0f) > 0.15f) { t_b_m16_ema *= scale; t_b_m32_ema *= scale; t_b_m64_ema *= scale; t_b_m128_ema *= scale; t_b_m256_ema *= scale; }
                        else if (B_tot <= 16u)  t_b_m16_ema  = 0.85f * t_b_m16_ema  + 0.15f * (float)v_ms;
                        else if (B_tot <= 32u)  t_b_m32_ema  = 0.85f * t_b_m32_ema  + 0.15f * (float)v_ms;
                        else if (B_tot <= 64u)  t_b_m64_ema  = 0.85f * t_b_m64_ema  + 0.15f * (float)v_ms;
                        else if (B_tot <= 128u) t_b_m128_ema = 0.85f * t_b_m128_ema + 0.15f * (float)v_ms;
                        else                    t_b_m256_ema = 0.85f * t_b_m256_ema + 0.15f * (float)v_ms;
                        t_b_ver_scaled = true;
                    }
                } else if (B_tot <= 16u) {
                    t_b_m16_ema = 0.85f * t_b_m16_ema + 0.15f * (float)v_ms;
                } else if (B_tot <= 32u) {
                    t_b_m32_ema = 0.85f * t_b_m32_ema + 0.15f * (float)v_ms;
                } else if (B_tot <= 64u) {
                    t_b_m64_ema = 0.85f * t_b_m64_ema + 0.15f * (float)v_ms;
                } else if (B_tot <= 128u) {
                    t_b_m128_ema = 0.85f * t_b_m128_ema + 0.15f * (float)v_ms;
                } else {
                    t_b_m256_ema = 0.85f * t_b_m256_ema + 0.15f * (float)v_ms;
                }
            }

            const int32_t* targ = (const int32_t*)sc_argmax_out.cpu_ptr;
            bool any_stoch = false;
            for (uint32_t i = 0; i < B_streams; ++i) {
                if (slots_[slot_list[i]].sp.temperature > 1e-5f) { any_stoch = true; break; }
            }
            uint64_t sum_prop[MAX_SLOTS] = {}, sum_acc[MAX_SLOTS] = {}, sum_emit[MAX_SLOTS] = {};
            auto verify_one = [&](uint32_t i) {
                uint32_t s = (uint32_t)slot_list[i];
                uint32_t base = vlay.off[i];
                uint32_t ki = best_kr[i];
                uint32_t cnt_i = vlay.cnt[i];
                int32_t* out_s = out_toks + i * 16u;
                uint32_t acc = 0;
                int32_t bonus = 0;
                if (slots_[s].sp.temperature <= 1e-5f) {
                    while (acc < ki && block_toks[base + 1u + acc] == targ[base + acc]) {
                        out_s[acc] = block_toks[base + 1u + acc];
                        ++acc;
                    }
                    bonus = targ[base + acc];
                    out_s[acc] = bonus;
                } else {
                    bool rej = false;
                    for (uint32_t k = 0; k < ki; ++k) {
                        auto p_dist = (batch_topk && slots_[s].sp.top_k >= 1 && (uint32_t)slots_[s].sp.top_k <= batch_topk)
                            ? build_filtered_dist_from_topk(base + k, batch_topk, (uint32_t)slots_[s].sp.top_k, slots_[s].sp.temperature, slots_[s].sp.top_p)
                            : build_filtered_dist((const float*)sc_logits.cpu_ptr + (uint64_t)(base + k) * Mimo9BConfig::VOCAB_SIZE,
                                                  Mimo9BConfig::VOCAB_SIZE, slots_[s].sp.temperature, slots_[s].sp.top_k, slots_[s].sp.top_p,
                                                  ((const int32_t*)sc_argmax_out.cpu_ptr)[base + k]);
                        int32_t dt = block_toks[base + 1u + k];
                        float pv = dist_prob(p_dist, dt), qv = dist_prob(q_dists[i][k], dt);
                        float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                        if (slots_[s].sp.rand01() <= ratio) out_s[acc++] = dt;
                        else { bonus = sample_residual(p_dist, q_dists[i][k], slots_[s].sp); out_s[acc] = bonus; rej = true; break; }
                    }
                    if (!rej) { bonus = sample_row(base + ki, slots_[s].sp, batch_topk); out_s[acc] = bonus; }
                }
                if (ki > 0u) {
                    uint32_t checked = std::min(ki, acc + 1u);
                    float sum_c = 0.0f;
                    for (uint32_t c = 0; c < checked; ++c) sum_c += std::max(raw_confs[i][c], 0.05f);
                    slots_[s].cal_num = 0.85f * slots_[s].cal_num + (float)acc;
                    slots_[s].cal_den = 0.85f * slots_[s].cal_den + sum_c;
                    slots_[s].cal_ema = std::clamp(slots_[s].cal_num / std::max(slots_[s].cal_den, 0.5f), 0.30f, 1.00f);
                }
                uint32_t n_emit = acc + 1u;
                out_cnts[i] = (int32_t)n_emit;
                if (n_emit == cnt_i) { slots_[s].gdn_buf ^= 1u; slots_[s].pending_gdn_commit = 0; }
                else { slots_[s].pending_gdn_commit = n_emit; slots_[s].pending_gdn_row_off = base; }
                slots_[s].pending_df_row_off = base;
                slots_[s].pending_df_pos = starts[i];
                slots_[s].pending_df_cnt = n_emit;
                slots_[s].pos = starts[i] + n_emit;
                slots_[s].df_len = slots_[s].pos;
                slots_[s].last_tok = bonus;
                slots_[s].history.insert(slots_[s].history.end(), out_s, out_s + n_emit);
                sum_prop[i] = ki; sum_acc[i] = acc; sum_emit[i] = n_emit;
            };
            // Move 37 R10: 8-thread parallel T>0 verification & sampling across c8..c64!
            if (any_stoch && B_streams >= 8u && batch_topk == 0u) {
                uint32_t n_thr = std::min<uint32_t>(8u, B_streams >> 1);
                std::vector<std::thread> ths;
                ths.reserve(n_thr);
                for (uint32_t t = 0; t < n_thr; ++t) {
                    ths.emplace_back([&, t, n_thr]() {
                        uint32_t beg = (B_streams * t) / n_thr;
                        uint32_t end = (B_streams * (t + 1u)) / n_thr;
                        for (uint32_t i = beg; i < end; ++i) verify_one(i);
                    });
                }
                for (auto& th : ths) th.join();
            } else {
                for (uint32_t i = 0; i < B_streams; ++i) verify_one(i);
            }
            for (uint32_t i = 0; i < B_streams; ++i) {
                spec_stats_.cycles += 1; spec_stats_.proposed += sum_prop[i];
                spec_stats_.accepted += sum_acc[i]; spec_stats_.emitted += sum_emit[i];
            }
            return 0;
        }

        bool can_mtp = (B_streams <= 32u && use_mtp_ && W_.mtp.present && kv_mtp_k.buf != nullptr && c4_mtp_k_ >= 1u && c4_mtp_k_ <= 3u);
        for (uint32_t i = 0; i < B_streams && can_mtp; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            if (!slots_[s].mtp_primed || slots_[s].mtp_pos + 1u != slots_[s].pos ||
                slots_[s].sp.temperature > 1e-5f || slots_[s].pos + c4_mtp_k_ + 3u >= max_ctx_) {
                can_mtp = false;
            }
        }

        if (can_mtp) {
            uint32_t K = c4_mtp_k_;
            uint32_t BS = K + 1u;
            uint32_t B_tot = B_streams * BS;

            uint32_t B_ref = 0;
            int32_t* rtok  = (int32_t*)sc_mtp_ref_toks.cpu_ptr;
            int32_t* rslt  = (int32_t*)sc_mtp_ref_slots.cpu_ptr;
            uint32_t* rpos = (uint32_t*)sc_mtp_ref_pos.cpu_ptr;
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                uint32_t rc = slots_[s].pending_mtp_cnt;
                if (rc > 0) {
                    std::memcpy((uint8_t*)sc_mtp_ref_h.cpu_ptr + (size_t)B_ref * Mimo9BConfig::H * 2ull,
                                slot_mtp_ref_h[s].cpu_ptr, (size_t)rc * Mimo9BConfig::H * 2ull);
                    for (uint32_t j = 0; j < rc; ++j) {
                        rtok[B_ref + j] = slots_[s].pending_mtp_toks[j];
                        rslt[B_ref + j] = (int32_t)s;
                        rpos[B_ref + j] = slots_[s].pending_mtp_pos[j];
                    }
                    B_ref += rc;
                    slots_[s].pending_mtp_cnt = 0;
                }
            }

            int32_t* ti    = (int32_t*)sc_tok_ids.cpu_ptr;
            int32_t* si    = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi   = (uint32_t*)sc_pos_ids.cpu_ptr;
            int32_t* btok  = (int32_t*)sc_mtp_btoks.cpu_ptr;
            int32_t* bslt  = (int32_t*)sc_mtp_bslots.cpu_ptr;
            uint32_t* bpos = (uint32_t*)sc_mtp_bpos.cpu_ptr;
            uint64_t in_mask = 0ull;
            uint32_t starts[MAX_SLOTS];
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                starts[i] = slots_[s].pos;
                if (slots_[s].gdn_buf) in_mask |= (1ull << s);
                std::memcpy((uint8_t*)sc_mtp_h_in.cpu_ptr + (size_t)i * Mimo9BConfig::H * 2ull,
                            slot_h_last[s].cpu_ptr, Mimo9BConfig::H * 2ull);
                ti[i * BS] = slots_[s].last_tok;
                btok[i] = slots_[s].last_tok;
                bslt[i] = (int32_t)s;
                for (uint32_t d = 0; d < K; ++d) bpos[d * B_streams + i] = slots_[s].mtp_pos + d;
                for (uint32_t k = 0; k < BS; ++k) {
                    si[i * BS + k] = (int32_t)s;
                    pi[i * BS + k] = starts[i] + k;
                }
            }
            uint64_t out_mask = ~in_mask;

            std::vector<KvPageCopy> cow_copies;
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                if (!kv_ensure_writable(s, starts[i], starts[i] + BS, cow_copies)) {
                    kv_finish_cow_copies(cow_copies);
                    return -1;
                }
            }

            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (!cow_copies.empty()) {
                for (const auto& c : cow_copies) enc_copy_kv_page_prefix(c.src_pg, c.dst_pg, c.n_tok);
                mm_enc_barrier(ctx_);
            }
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                if (slots_[s].pending_gdn_commit > 0) {
                    enc_gdn_commit_prefix(s, slots_[s].pending_gdn_commit, slots_[s].pending_gdn_row_off);
                    slots_[s].pending_gdn_commit = 0;
                }
            }
            if (B_ref > 0) {
                enc_mtp_step(sc_mtp_ref_h.gpu_addr, B_ref, false, 0, 0, false,
                             sc_mtp_ref_toks.gpu_addr, sc_mtp_ref_pos.gpu_addr, false, 0, sc_mtp_ref_slots.gpu_addr);
            }
            uint64_t cur_h = sc_mtp_h_in.gpu_addr;
            for (uint32_t d = 0; d < K; ++d) {
                enc_mtp_step(cur_h, B_streams, false, 0, 0, true,
                             sc_mtp_btoks.gpu_addr + (uint64_t)(d * B_streams) * 4ull,
                             sc_mtp_bpos.gpu_addr + (uint64_t)(d * B_streams) * 4ull,
                             true, 0, sc_mtp_bslots.gpu_addr,
                             BS, 1u + d,
                             sc_mtp_btoks.gpu_addr + (uint64_t)((d + 1u) * B_streams) * 4ull);
                cur_h = sc_mtp_h.gpu_addr;
            }
            enc_forward_32layers(B_tot, BS, 0, 0, false, in_mask, out_mask, true, true, 0, B_tot,
                                 false, nullptr, 0u, nullptr, 0u, 0u, 0u, false, 0u, -1, 0u, 0u, false, 0ull, any_rope_off);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            kv_finish_cow_copies(cow_copies);

            const int32_t* targ = (const int32_t*)sc_argmax_out.cpu_ptr;
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                uint32_t base = i * BS;
                int32_t* out_s = out_toks + i * 16u;
                uint32_t acc = 0;
                while (acc < K && ti[base + 1u + acc] == targ[base + acc]) {
                    out_s[acc] = ti[base + 1u + acc];
                    ++acc;
                }
                int32_t bonus = targ[base + acc];
                out_s[acc] = bonus;
                uint32_t n_emit = acc + 1u;
                out_cnts[i] = (int32_t)n_emit;

                if (n_emit == BS) {
                    slots_[s].gdn_buf ^= 1u;
                    slots_[s].pending_gdn_commit = 0;
                } else {
                    slots_[s].pending_gdn_commit = n_emit;
                    slots_[s].pending_gdn_row_off = base;
                }
                std::memcpy(slot_h_last[s].cpu_ptr,
                            (const uint8_t*)sc_h.cpu_ptr + (size_t)(base + n_emit - 1u) * Mimo9BConfig::H * 2ull,
                            Mimo9BConfig::H * 2ull);
                if (n_emit > 1u) {
                    uint32_t rc = n_emit - 1u;
                    slots_[s].pending_mtp_cnt = rc;
                    std::memcpy(slot_mtp_ref_h[s].cpu_ptr,
                                (const uint8_t*)sc_h.cpu_ptr + (size_t)base * Mimo9BConfig::H * 2ull,
                                (size_t)rc * Mimo9BConfig::H * 2ull);
                    for (uint32_t j = 0; j < rc; ++j) {
                        slots_[s].pending_mtp_toks[j] = out_s[j];
                        slots_[s].pending_mtp_pos[j]  = starts[i] + j;
                    }
                }
                slots_[s].pos = starts[i] + n_emit;
                slots_[s].mtp_pos = slots_[s].pos - 1u;
                slots_[s].last_tok = bonus;
                spec_stats_.cycles += 1; spec_stats_.proposed += K; spec_stats_.accepted += acc; spec_stats_.emitted += n_emit;
            }
            return 0;
        }

        // Move 37 R8/R10: High-Concurrency Batched AR (0ms draft/ingest, 3D ragged commit + parallel T>0 sampling!)
        for (uint32_t i = 0; i < B_streams; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            if (B_streams > 32u) {
                slots_[s].pending_df_cnt = 0;
                slots_[s].pending_df_use_map = false;
                slots_[s].df_len = 0;
            }
            if (slots_[s].pending_fa_copy_cnt > 0 || slots_[s].pending_mtp_cnt > 0 || slots_[s].pending_df_cnt > 0) {
                flush_slot_pending(s);
            }
        }
        std::vector<KvPageCopy> cow_copies;
        for (uint32_t i = 0; i < B_streams; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            if (slots_[s].pos >= max_ctx_) { kv_finish_cow_copies(cow_copies); return -1; }
            if (!kv_ensure_writable(s, slots_[s].pos, slots_[s].pos + 1u, cow_copies, slots_[s].pending_restore_gs)) {
                kv_finish_cow_copies(cow_copies);
                return -1;
            }
        }
        int32_t* ti  = (int32_t*)sc_tok_ids.cpu_ptr;
        int32_t* si  = (int32_t*)sc_slot_ids.cpu_ptr;
        uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
        uint64_t buf_mask = 0ull;
        uint32_t ar_topk = 0u;
        bool ar_topk_ok = (gpu_topk_mode_ >= 1);
        bool ar_any_stoch = false;
        for (uint32_t i = 0; i < B_streams; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            ti[i] = slots_[s].last_tok; si[i] = (int32_t)s; pi[i] = slots_[s].pos;
            if (slots_[s].gdn_buf) buf_mask |= (1ull << s);
            if (slots_[s].sp.temperature > 1e-5f) {
                ar_any_stoch = true;
                if (ar_topk_ok) {
                    if (slots_[s].sp.top_k >= 1 && slots_[s].sp.top_k <= 64) ar_topk = std::max(ar_topk, (uint32_t)slots_[s].sp.top_k);
                    else ar_topk_ok = false;
                }
            }
        }
        if (!ar_topk_ok) ar_topk = 0u;
        std::vector<uint32_t> rel_after_cb;
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        bool any_rest = false;
        for (uint32_t i = 0; i < B_streams; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            if (slots_[s].pending_restore_gs >= 0) {
                enc_restore_prefix_from_snap(s, slots_[s].pending_restore_gs, slots_[s].pending_restore_pos, slots_[s].pending_restore_df_len,
                                             slots_[s].pending_restore_fa_src_pg, slots_[s].pending_restore_fa_dst_pg, slots_[s].pending_restore_fa_rem);
                if (slots_[s].pending_restore_fa_src_pg != KV_INVALID_PG) rel_after_cb.push_back(slots_[s].pending_restore_fa_src_pg);
                slots_[s].pending_restore_fa_src_pg = KV_INVALID_PG;
                slots_[s].pending_restore_fa_dst_pg = KV_INVALID_PG;
                slots_[s].pending_restore_fa_rem = 0u;
                slots_[s].pending_restore_gs = -1;
                any_rest = true;
            }
        }
        if (!cow_copies.empty()) {
            for (const auto& c : cow_copies) enc_copy_kv_page_prefix(c.src_pg, c.dst_pg, c.n_tok);
            any_rest = true;
        }
        if (any_rest) mm_enc_barrier(ctx_);
        enc_gdn_commit_ragged(slot_list, B_streams);
        enc_forward_32layers(B_streams, 1, 0, 0, false, buf_mask, buf_mask, false, true, 0, B_streams, false,
                             nullptr, 0u, nullptr, 0u, 0u, ar_topk, false, 0u, -1, 0u, 0u, false, 0ull, any_rope_off);
        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
        for (uint32_t pg : rel_after_cb) kv_release_one(pg);
        kv_finish_cow_copies(cow_copies);
        auto sample_one = [&](uint32_t i) {
            uint32_t s = (uint32_t)slot_list[i];
            slots_[s].pos += 1; slots_[s].mtp_primed = false;
            int32_t nxt = sample_row(i, slots_[s].sp, ar_topk);
            slots_[s].last_tok = nxt;
            slots_[s].history.push_back(nxt);
            out_toks[i * 16] = nxt;
            out_cnts[i] = 1;
        };
        if (ar_any_stoch && B_streams >= 8u && ar_topk == 0u) {
            uint32_t n_thr = std::min<uint32_t>(8u, B_streams >> 1);
            std::vector<std::thread> ths;
            ths.reserve(n_thr);
            for (uint32_t t = 0; t < n_thr; ++t) {
                ths.emplace_back([&, t, n_thr]() {
                    uint32_t beg = (B_streams * t) / n_thr;
                    uint32_t end = (B_streams * (t + 1u)) / n_thr;
                    for (uint32_t i = beg; i < end; ++i) sample_one(i);
                });
            }
            for (auto& th : ths) th.join();
        } else {
            for (uint32_t i = 0; i < B_streams; ++i) sample_one(i);
        }
        return 0;
    }

    void debug_prefill_trace(const int32_t* toks, uint32_t n_toks) {
        slot_reset(0);
        slots_[0].active = true;
        std::vector<KvPageCopy> cow_copies;
        if (!kv_ensure_writable(0, 0, n_toks, cow_copies)) return;
        int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
        int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
        uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
        for (uint32_t i = 0; i < n_toks; ++i) { ti[i] = toks[i]; si[i] = 0; pi[i] = i; }
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        enc_forward_32layers(n_toks, n_toks, 0, 0, (n_toks > 1), 0ull, 0ull, false, true, n_toks - 1, 1, false, nullptr, 0u, nullptr, 0u, 0u, 0u, true);
        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
        kv_finish_cow_copies(cow_copies);
        const float* lg = (const float*)sc_logits.cpu_ptr;
        std::vector<std::pair<float, int>> top;
        for (int v = 0; v < (int)Mimo9BConfig::VOCAB_SIZE; ++v) {
            if (top.size() < 5 || lg[v] > top.back().first) {
                top.emplace_back(lg[v], v);
                std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                if (top.size() > 5) top.pop_back();
            }
        }
        printf("DEBUG top5: [");
        for (size_t i = 0; i < top.size(); ++i)
            printf("(%d, %.4f)%s", top[i].second, top[i].first, (i + 1 < top.size()) ? ", " : "");
        printf("]\n");
    }
};

} // namespace mimo9b
