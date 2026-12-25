#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace mimo9b;

int main(int argc, char** argv) {
    std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
    const char* env_model = std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : std::getenv("MIMO9B_MODEL_DIR");
    const char* env_draft = std::getenv("DRAFT_DIR") ? std::getenv("DRAFT_DIR") : std::getenv("MIMO9B_DFLASH_DIR");
    std::string model_dir = env_model ? env_model : (home + "/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit");
    std::string dflash_dir = env_draft ? env_draft : (home + "/models/z-lab/Qwen3.5-9B-DFlash");
    bool do_profile = false;
    bool do_parity  = false;
    bool do_prof_r10 = false;
    bool do_ab_pf    = false;
    std::vector<int32_t> dbg;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--profile") == 0) do_profile = true;
        else if (std::strcmp(argv[i], "--parity") == 0) do_parity = true;
        else if (std::strcmp(argv[i], "--prof-r10") == 0) do_prof_r10 = true;
        else if (std::strcmp(argv[i], "--ab-pf") == 0) do_ab_pf = true;
        else if (i == 1 && argv[i][0] != '-') model_dir = argv[i];
        else dbg.push_back(std::atoi(argv[i]));
    }
    Mimo9BEngine eng;
    if (!eng.init(model_dir, "metal/kernels_mimo9b.metal", (do_profile || do_parity || do_prof_r10 || do_ab_pf) ? dflash_dir : "", 262144)) return 1;

    if (do_ab_pf) {
        auto time_gpu = [&](int iters, auto fn) -> double {
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_); fn(); mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            double best = 1e9;
            for (int it = 0; it < iters; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_); fn(); mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ms < best) best = ms;
            }
            return best;
        };

        printf("\n=== R10 A/B 1: VERIFY & DFLASH B=64..128 (Half-NAX gy=2 + Shared-KV GQA-4 + 3D Ragged) ===\n");
        {
            std::vector<KvPageCopy> cc;
            for (uint32_t s = 0; s < 64; ++s) { eng.slots_[s].active = true; eng.kv_ensure_writable(s, 0, 512, cc); }
        }
        int32_t* ti = (int32_t*)eng.sc_tok_ids.cpu_ptr;
        int32_t* si = (int32_t*)eng.sc_slot_ids.cpu_ptr;
        uint32_t* pi = (uint32_t*)eng.sc_pos_ids.cpu_ptr;
        for (auto [ns, tps] : std::vector<std::pair<uint32_t,uint32_t>>{{16,4},{16,6},{16,8},{32,2},{32,4},{64,1},{64,2}}) {
            uint32_t B = ns * tps;
            for (uint32_t i = 0; i < B; ++i) { ti[i] = 100 + (int32_t)i; si[i] = (int32_t)(i / tps); pi[i] = 256 + (i % tps); }
            double ms = time_gpu(3, [&] {
                eng.enc_forward_32layers(B, tps, 0, 256, false, 0, 0, (tps > 1), true, 0, B, (tps > 1));
            });
            printf("  Verify B=%3u (%2u x %2u, pos=256): %6.2f ms (%.1f tok/s ceiling)\n", B, ns, tps, ms, (double)B / (ms * 1e-3));
        }
        int32_t sls[64], anc[64]; uint32_t stp[64];
        for (uint32_t s = 0; s < 64; ++s) { sls[s] = (int32_t)s; anc[s] = 100 + (int32_t)s; stp[s] = 256; eng.slots_[s].df_len = 256; }
        for (auto [ns, bs] : std::vector<std::pair<uint32_t,uint32_t>>{{32,2},{32,4},{64,2}}) {
            eng.dflash_draft_streams(sls, anc, stp, ns, bs);
            double best = 1e9;
            for (int it = 0; it < 3; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                eng.dflash_draft_streams(sls, anc, stp, ns, bs);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ms < best) best = ms;
            }
            printf("  DFlash %2u x %2u (B_tot=%3u, K_tot=%2u): %6.2f ms\n", ns, bs, ns*bs, ns*(bs-1), best);
        }

        printf("\n=== R10 A/B 2: FA PREFILL (M=4096) R9 vs 16.000 KiB 4-SG ===\n");
        {
            std::vector<KvPageCopy> cc;
            eng.kv_ensure_writable(0, 0, 16384, cc);
        }
        for (uint32_t sp : {0u, 4096u, 12288u}) {
            struct { uint32_t B, start_pos, slot, q_heads, kv_heads, max_pages, _pad0; float scale; uint32_t tree_base_pos; uint32_t tree_mask_p[8]; } ap{
                4096u, sp, 0, Mimo9BConfig::FA_Q_HEADS, Mimo9BConfig::FA_KV_HEADS, eng.max_pages_per_slot_, 0u, 0.0625f, 0u, {}};
            double t_r9 = time_gpu(3, [&]{
                mm_enc_set_pipeline(eng.ctx_, eng.p_fa_pf_gqa32_bk128);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.kv_fa_k[0].gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.kv_fa_v[0].gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.sc_attn_out.gpu_addr); mm_argtable_set_addr(eng.at_, 5, mm_push_constants(eng.ctx_, &ap, sizeof(ap)));
                mm_argtable_set_addr(eng.at_, 6, eng.sc_fa_page_table.gpu_addr);
                mm_enc_set_argtable(eng.ctx_, eng.at_);
                mm_enc_dispatch_tg(eng.ctx_, Mimo9BConfig::FA_KV_HEADS, (4096u + 7u) >> 3, 1, 128, 1, 1);
            });
            double t_16k = time_gpu(3, [&]{
                mm_enc_set_pipeline(eng.ctx_, eng.p_fa_pf_gqa32_bk128_16k);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.kv_fa_k[0].gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.kv_fa_v[0].gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.sc_attn_out.gpu_addr); mm_argtable_set_addr(eng.at_, 5, mm_push_constants(eng.ctx_, &ap, sizeof(ap)));
                mm_argtable_set_addr(eng.at_, 6, eng.sc_fa_page_table.gpu_addr);
                mm_enc_set_argtable(eng.ctx_, eng.at_);
                mm_enc_dispatch_tg(eng.ctx_, Mimo9BConfig::FA_KV_HEADS, (4096u + 7u) >> 3, 1, 128, 1, 1);
            });
            printf("  FA M=4096 pos=%5u: R9=%.3fms (x8=%.1fms) | 16K=%.3fms (x8=%.1fms) | %+.1f%%\n",
                   sp, t_r9, t_r9*8, t_16k, t_16k*8, (t_16k - t_r9) / t_r9 * 100.0);
        }

        printf("\n=== R10 A/B 3: END-TO-END COLD 4K & 16K PREFILL + WARM EXACT + TAIL-EDIT ===\n");
        for (uint32_t s = 0; s < 64; ++s) eng.slot_reset(s, false);
        for (uint32_t N : {4096u, 16384u}) {
            std::vector<int32_t> pr(N);
            for (uint32_t i = 0; i < N; ++i) pr[i] = 1000 + (int32_t)(i % 5000);
            pr[N - 10] = 248046; // <|im_end|>
            uint32_t cached = 0; double ms = 0; int32_t ft = 0;
            eng.kv_clear_prefix_cache();
            eng.slot_prefill(0, pr.data(), N, 0.0f, 0, 1.0f, 42, &cached, &ms, &ft);
            printf("  Cold %5u tok: %6.1f ms (%7.1f tok/s) cached=%u ft=%d\n", N, ms, (double)N / (ms * 1e-3), cached, ft);
            eng.slot_save_prefix(0, true);
            eng.slot_release(0);
            int32_t ft_ex = 0; double ms_ex = 0; uint32_t c_ex = 0;
            eng.slot_prefill(0, pr.data(), N, 0.0f, 0, 1.0f, 42, &c_ex, &ms_ex, &ft_ex);
            printf("  Warm Exact %5u: %5.2f ms cached=%u ft=%d (match=%s)\n", N, ms_ex, c_ex, ft_ex, (ft_ex == ft) ? "OK" : "DIFF!");
            eng.slot_release(0);
            std::vector<int32_t> te = pr;
            te[N - 5] = 7777;
            int32_t ft_te = 0; double ms_te = 0; uint32_t c_te = 0;
            eng.slot_prefill(0, te.data(), N, 0.0f, 0, 1.0f, 42, &c_te, &ms_te, &ft_te);
            printf("  Tail-Edit  %5u: %5.2f ms cached=%u ft=%d\n", N, ms_te, c_te, ft_te);
            eng.slot_release(0);
        }
        return 0;
    }

    if (do_prof_r10) {
        auto time_gpu = [&](int iters, auto fn) -> double {
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_); fn(); mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            double best = 1e9;
            for (int it = 0; it < iters; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_); fn(); mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ms < best) best = ms;
            }
            return best;
        };
        int32_t* ti = (int32_t*)eng.sc_tok_ids.cpu_ptr;
        int32_t* si = (int32_t*)eng.sc_slot_ids.cpu_ptr;
        uint32_t* pi = (uint32_t*)eng.sc_pos_ids.cpu_ptr;
        const auto& l0 = eng.W_.layers[0];
        const auto& l3 = eng.W_.layers[3];

        printf("\n=== R10 DEEP PROFILE: c64 (64x1) vs c32 (32x2) vs B=64 (16x4) ===\n");
        {
            std::vector<KvPageCopy> cc;
            for (uint32_t s = 0; s < 64; ++s) { eng.slots_[s].active = true; eng.kv_ensure_writable(s, 0, 512, cc); }
        }
        for (auto [ns, tps] : std::vector<std::pair<uint32_t,uint32_t>>{{16,4},{32,2},{64,1}}) {
            uint32_t B = ns * tps;
            for (uint32_t i = 0; i < B; ++i) { ti[i] = 100 + (int32_t)i; si[i] = (int32_t)(i / tps); pi[i] = 256 + (i % tps); }
            double ms = time_gpu(3, [&] {
                eng.enc_forward_32layers(B, tps, 0, 256, false, 0, 0, (tps > 1), true, 0, B, (tps > 1));
            });
            printf("  B=%3u (%2u x %2u, pos=256): %6.2f ms (%.1f tok/s raw)\n", B, ns, tps, ms, (double)B / (ms * 1e-3));
        }

        // Breakdown of B=64 (64x1, pos=256)
        for (uint32_t i = 0; i < 64; ++i) { ti[i] = 100 + (int32_t)i; si[i] = (int32_t)i; pi[i] = 256; }
        double b64_gu = time_gpu(4, [&]{ eng.enc_mlp_block(l0.mlp, eng.sc_x_half.gpu_addr, eng.sc_h.gpu_addr, 64, true); });
        double b64_gi = time_gpu(4, [&]{ eng.enc_linear(l0.gdn.in_proj_all, eng.sc_x_half.gpu_addr, 0, eng.sc_qkvzba.gpu_addr, 64, 1u, true, true); });
        double b64_go = time_gpu(4, [&]{ eng.enc_linear(l0.gdn.out_proj, eng.sc_x_half.gpu_addr, eng.sc_h.gpu_addr, eng.sc_h.gpu_addr, 64, 3u, true, true); });
        double b64_fq = time_gpu(4, [&]{ eng.enc_linear(l3.fa.qkv_proj, eng.sc_x_half.gpu_addr, 0, eng.sc_qkvzba.gpu_addr, 64, 1u, true, true); });
        double b64_fo = time_gpu(4, [&]{ eng.enc_linear(l3.fa.o_proj, eng.sc_x_half.gpu_addr, eng.sc_h.gpu_addr, eng.sc_h.gpu_addr, 64, 3u, true, true); });
        double b64_lm = time_gpu(4, [&]{ eng.enc_linear(eng.W_.lm_head, eng.sc_x_half.gpu_addr, 0, eng.sc_logits.gpu_addr, 64, 0u, true, true); });
        double b64_arg = time_gpu(4, [&]{ eng.enc_argmax(eng.sc_logits.gpu_addr, 64); });
        double b64_tk  = time_gpu(4, [&]{ eng.enc_topk_f32(eng.sc_logits.gpu_addr, 64, 20); });
        struct {
            uint32_t B, toks_per_slot, slot, row_off;
            uint64_t in_buf_mask, out_buf_mask;
            uint32_t max_slots, conv_dim, stride_all, conv_stride, ssm_stride;
            float eps; uint32_t var_rows;
            uint32_t stream_off[64], stream_cnt[64];
            uint32_t tree_fork_pack, tree_start_pack, row_map[4];
        } gp64{64, 1, 0, 0, 0ull, 0ull, Mimo9BEngine::MAX_SLOTS, Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_IN_ALL_DIM,
               3u * Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_V_HEADS * 128u * 128u, Mimo9BConfig::RMS_EPS,
               0u, {}, {}, 0u, 0u, {0,0,0,0}};
        double b64_rec = time_gpu(4, [&]{
            uint64_t gpa = mm_push_constants(eng.ctx_, &gp64, sizeof(gp64));
            mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_rec_4dv);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_v.gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.gdn_ssm[0].gpu_addr); mm_argtable_set_addr(eng.at_, 5, eng.gdn_ssm[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 6, eng.sc_slot_ids.gpu_addr); mm_argtable_set_addr(eng.at_, 7, eng.sc_gdn_y.gpu_addr);
            mm_argtable_set_addr(eng.at_, 8, gpa); mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, 32, 8, 64, 128, 1, 1);
        });
        struct { uint32_t B, start_pos, slot, q_heads, kv_heads, max_pages, _pad0; float scale; uint32_t tree_base_pos; uint32_t tree_mask_p[8]; } ap64{
            64, 256, 0, Mimo9BConfig::FA_Q_HEADS, Mimo9BConfig::FA_KV_HEADS, eng.max_pages_per_slot_, 0u, 0.0625f, 0u, {}};
        double b64_fa = time_gpu(4, [&]{
            mm_enc_set_pipeline(eng.ctx_, eng.p_fa_dec_h16);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.sc_fa_gate.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, eng.kv_fa_k[0].gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.kv_fa_v[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.sc_slot_ids.gpu_addr); mm_argtable_set_addr(eng.at_, 5, eng.sc_pos_ids.gpu_addr);
            mm_argtable_set_addr(eng.at_, 6, eng.sc_attn_out.gpu_addr); mm_argtable_set_addr(eng.at_, 7, mm_push_constants(eng.ctx_, &ap64, sizeof(ap64)));
            mm_argtable_set_addr(eng.at_, 8, eng.sc_fa_page_table.gpu_addr);
            mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, Mimo9BConfig::FA_Q_HEADS, 64, 1, 256, 1, 1);
        });
        printf("  B=64 (64x1): mlp=%.3f(x32=%.2f) gdn_in=%.3f gdn_out=%.3f(x24=%.2f) fa_qkv=%.3f fa_o=%.3f(x8=%.2f)\n",
               b64_gu, b64_gu*32, b64_gi, b64_go, (b64_gi+b64_go)*24, b64_fq, b64_fo, (b64_fq+b64_fo)*8);
        printf("  B=64 (64x1): gdn_rec=%.3f(x24=%.2f) fa_dec(pos256)=%.3f(x8=%.2f) lm=%.2f arg=%.2f topk20=%.2f\n",
               b64_rec, b64_rec*24, b64_fa, b64_fa*8, b64_lm, b64_arg, b64_tk);

        // Prefill 2048 GDN WY & FA @ 2K / 8K / 16K
        printf("\n=== R10 PREFILL HOTSPOTS (M=2048 @ pos=0, 6144, 14336) ===\n");
        const uint32_t M = 2048;
        uint32_t nc = (M + 31u) >> 5;
        uint64_t ch_b = (uint64_t)nc * 32ull * 4096ull * 2ull;
        uint64_t p_b  = (uint64_t)nc * 32ull * 1024ull * 2ull;
        uint64_t wy_w = eng.sc_mlp_gu.gpu_addr, wy_u = wy_w + ch_b, wy_qs = wy_u + ch_b, wy_ks = wy_qs + ch_b, wy_p = wy_ks + ch_b, wy_ge = wy_p + p_b;
        struct { uint32_t B, num_chunks, slot, max_slots; uint64_t in_buf_mask, out_buf_mask; uint32_t ssm_stride, _pad; } wyp{
            M, nc, 0, Mimo9BEngine::MAX_SLOTS, 0xFFFFFFFFFFFFFFFFull, 0ull, Mimo9BConfig::GDN_V_HEADS * 128u * 128u, 0u};
        double t_wy1 = time_gpu(4, [&]{
            uint64_t wypa = mm_push_constants(eng.ctx_, &wyp, sizeof(wyp));
            mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_wy_s1);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_v.gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, wy_w); mm_argtable_set_addr(eng.at_, 5, wy_u); mm_argtable_set_addr(eng.at_, 6, wy_qs);
            mm_argtable_set_addr(eng.at_, 7, wy_ks); mm_argtable_set_addr(eng.at_, 8, wy_p); mm_argtable_set_addr(eng.at_, 9, wy_ge);
            mm_argtable_set_addr(eng.at_, 10, wypa); mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, Mimo9BConfig::GDN_V_HEADS, nc, 1, 128, 1, 1);
        });
        double t_wy2 = time_gpu(4, [&]{
            uint64_t wypa = mm_push_constants(eng.ctx_, &wyp, sizeof(wyp));
            mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_wy_s2);
            mm_argtable_set_addr(eng.at_, 0, wy_w); mm_argtable_set_addr(eng.at_, 1, wy_u); mm_argtable_set_addr(eng.at_, 2, wy_qs);
            mm_argtable_set_addr(eng.at_, 3, wy_ks); mm_argtable_set_addr(eng.at_, 4, wy_p); mm_argtable_set_addr(eng.at_, 5, wy_ge);
            mm_argtable_set_addr(eng.at_, 6, eng.gdn_ssm[0].gpu_addr); mm_argtable_set_addr(eng.at_, 7, eng.gdn_ssm[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 8, eng.sc_gdn_y.gpu_addr); mm_argtable_set_addr(eng.at_, 9, wypa);
            mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, Mimo9BConfig::GDN_V_HEADS, 4u, 1, 128, 1, 1);
        });
        printf("  gdn_wy_s1=%.3fms (x24=%.1fms) | gdn_wy_s2=%.3fms (x24=%.1fms)\n", t_wy1, t_wy1*24, t_wy2, t_wy2*24);
        {
            std::vector<KvPageCopy> cc;
            eng.kv_ensure_writable(0, 0, 16384, cc);
        }
        for (uint32_t sp : {0u, 6144u, 14336u}) {
            struct { uint32_t B, start_pos, slot, q_heads, kv_heads, max_pages, _pad0; float scale; uint32_t tree_base_pos; uint32_t tree_mask_p[8]; } ap{
                M, sp, 0, Mimo9BConfig::FA_Q_HEADS, Mimo9BConfig::FA_KV_HEADS, eng.max_pages_per_slot_, 0u, 0.0625f, 0u, {}};
            double t_fa = time_gpu(3, [&]{
                mm_enc_set_pipeline(eng.ctx_, eng.p_fa_pf_gqa32_bk128);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.kv_fa_k[0].gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.kv_fa_v[0].gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.sc_attn_out.gpu_addr); mm_argtable_set_addr(eng.at_, 5, mm_push_constants(eng.ctx_, &ap, sizeof(ap)));
                mm_argtable_set_addr(eng.at_, 6, eng.sc_fa_page_table.gpu_addr);
                mm_enc_set_argtable(eng.ctx_, eng.at_);
                mm_enc_dispatch_tg(eng.ctx_, Mimo9BConfig::FA_KV_HEADS, (M + 7u) >> 3, 1, 128, 1, 1);
            });
            printf("  fa_gqa32_bk128 (pos=%5u): %.3fms (x8=%.1fms)\n", sp, t_fa, t_fa*8);
        }
        // DFlash draft lm_head isolated timing at K_tot=15, 32, 64
        for (uint32_t kt : {15u, 28u, 32u, 64u}) {
            uint32_t v_eff = eng.df_prune_v_ + 320u;
            struct { uint32_t M, V_head, V_tail, V_tail_off, K; } plp{kt, eng.df_prune_v_, 320u, Mimo9BConfig::VOCAB_SIZE - 320u, Mimo9BConfig::H};
            MMPipeline* plm = (kt <= 8) ? eng.p_draft_lm_hnax_m8 : ((kt <= 16) ? eng.p_draft_lm_hnax_m16 : ((kt <= 32) ? eng.p_draft_lm_hnax_m32 : eng.p_draft_lm_hnax_m64));
            double t_dlm = time_gpu(5, [&]{
                mm_enc_set_pipeline(eng.ctx_, plm);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_df_pred_h.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.W_.lm_head.w.gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.W_.lm_head.s.gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.W_.lm_head.b.gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.sc_df_logits.gpu_addr); mm_argtable_set_addr(eng.at_, 5, mm_push_constants(eng.ctx_, &plp, sizeof(plp)));
                mm_enc_set_argtable(eng.ctx_, eng.at_);
                mm_enc_dispatch_tg(eng.ctx_, (v_eff + 15u) >> 4, 1, 1, 128, 1, 1);
            });
            printf("  draft_lm_hnax (K_tot=%2u): %.3f ms\n", kt, t_dlm);
        }
        return 0;
    }

    if (do_parity) {
        // Verify: (1) Exact AR == DFlash over 128 greedy tokens, (2) Exact AR == 8-Gram over 128 verbatim tokens,
        //         (3) Exact GPU Top-K == CPU Top-K (0.00000000 max logit diff & 100% identical sampled token sequence!)
        std::vector<int32_t> prompt = {248045, 872, 198, 7985, 264, 62332, 13027, 729, 1667, 4837, 50279, 311, 11859, 279, 308, 413, 62356, 1372, 13, 248046, 198, 248045, 77091, 198};
        auto run_gen = [&](bool use_df, bool use_ng, float temp, int top_k, float top_p, int topk_mode, const std::vector<int32_t>& pr, int max_tok) {
            eng.use_dflash_ = use_df;
            eng.use_ngram_ = use_ng;
            eng.gpu_topk_mode_ = topk_mode;
            uint32_t cached = 0; double pf_ms = 0; int32_t ft = 0;
            eng.slot_prefill(0, pr.data(), (uint32_t)pr.size(), temp, top_k, top_p, 42, &cached, &pf_ms, &ft);
            std::vector<int32_t> out = {ft};
            int32_t buf[64]; int32_t cnt = 0;
            while ((int)out.size() < max_tok) {
                eng.step_c1(0, max_tok - (int)out.size(), buf, &cnt, 64);
                if (cnt <= 0) break;
                for (int i = 0; i < cnt && (int)out.size() < max_tok; ++i) out.push_back(buf[i]);
            }
            eng.slot_release(0);
            return out;
        };
        auto ar = run_gen(false, false, 0.0f, 0, 1.0f, 1, prompt, 128);
        auto df = run_gen(true,  false, 0.0f, 0, 1.0f, 1, prompt, 128);
        int m_df = 0; for (size_t i = 0; i < ar.size() && i < df.size(); ++i) if (ar[i] == df[i]) ++m_df;

        // Verbatim repeat prompt for 8-gram check
        std::vector<int32_t> rep_p = prompt;
        for (int i = 0; i < 64; ++i) rep_p.push_back(ar[i]);
        auto ar_r = run_gen(false, false, 0.0f, 0, 1.0f, 1, rep_p, 64);
        auto ng_r = run_gen(true,  true,  0.0f, 0, 1.0f, 1, rep_p, 64);
        int m_ng = 0; for (size_t i = 0; i < ar_r.size() && i < ng_r.size(); ++i) if (ar_r[i] == ng_r[i]) ++m_ng;

        // GPU Top-K vs CPU Top-K exact match at T=0.6 top_k=20 top_p=0.95 (AR single-step exactness)
        auto tk_cpu = run_gen(false, false, 0.6f, 20, 0.95f, 0, prompt, 64);
        auto tk_gpu = run_gen(false, false, 0.6f, 20, 0.95f, 2, prompt, 64);
        int m_tk = 0; for (size_t i = 0; i < tk_cpu.size() && i < tk_gpu.size(); ++i) if (tk_cpu[i] == tk_gpu[i]) ++m_tk;

        // Also check max abs diff of top-20 GPU Top-K values vs CPU sorted top-20 on last prefill logits
        eng.use_dflash_ = false; eng.gpu_topk_mode_ = 2;
        uint32_t cached = 0; double pf_ms = 0; int32_t ft = 0;
        eng.slot_prefill(0, prompt.data(), (uint32_t)prompt.size(), 0.6f, 20, 0.95f, 42, &cached, &pf_ms, &ft);
        const float* lg = (const float*)eng.sc_logits.cpu_ptr;
        std::vector<std::pair<float,int32_t>> cpu_v(Mimo9BConfig::VOCAB_SIZE);
        for (uint32_t v = 0; v < Mimo9BConfig::VOCAB_SIZE; ++v) cpu_v[v] = {lg[v], (int32_t)v};
        std::partial_sort(cpu_v.begin(), cpu_v.begin() + 20, cpu_v.end(),
                          [](auto& a, auto& b){ return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second); });
        const float* gtv = (const float*)eng.sc_topk_out_val.cpu_ptr;
        const int32_t* gti = (const int32_t*)eng.sc_topk_out_id.cpu_ptr;
        float max_tk_diff = 0.0f; int tk_id_ok = 0;
        for (int k = 0; k < 20; ++k) {
            max_tk_diff = std::max(max_tk_diff, std::fabs(gtv[k] - cpu_v[k].first));
            if (gti[k] == cpu_v[k].second) ++tk_id_ok;
        }
        printf("PARITY: AR==DFlash %d/128 | AR==8Gram %d/64 | GPU_TopK==CPU_TopK %d/64 | Top20_id=%d/20 max_diff=%.8f\n",
               m_df, m_ng, m_tk, tk_id_ok, max_tk_diff);
        return (m_df == 128 && m_ng == 64 && m_tk == 64 && tk_id_ok == 20 && max_tk_diff == 0.0f) ? 0 : 1;
    }

    if (do_profile) {
        auto time_gpu = [&](int iters, auto fn) -> double {
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_); fn(); mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
            double best = 1e9;
            for (int it = 0; it < iters; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_); fn(); mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ms < best) best = ms;
            }
            return best;
        };

        // 1. Decode/Verify B=1..64 curve
        printf("\n=== VERIFY LATENCY CURVE (32 layers + logits) ===\n");
        {
            std::vector<KvPageCopy> cc;
            for (uint32_t s = 0; s < 32; ++s) { eng.slots_[s].active = true; eng.kv_ensure_writable(s, 0, 16384, cc); }
        }
        uint32_t bs_list[] = {1, 2, 4, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64};
        for (uint32_t B : bs_list) {
            int32_t* ti = (int32_t*)eng.sc_tok_ids.cpu_ptr;
            int32_t* si = (int32_t*)eng.sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)eng.sc_pos_ids.cpu_ptr;
            uint32_t n_str = (B <= 16) ? 1u : ((B <= 32) ? 4u : 16u);
            uint32_t tps = B / n_str;
            for (uint32_t i = 0; i < B; ++i) { ti[i] = 100 + (int32_t)i; si[i] = (int32_t)(i / tps); pi[i] = 64 + (i % tps); }
            double ms = time_gpu(3, [&] {
                eng.enc_forward_32layers(B, tps, 0, 64, false, 0, 0, (B > 1), true, 0, B, (B > 1));
            });
            printf("  B=%2u (streams=%2u x %2u): %6.2f ms (%.1f GB/s eff)\n", B, n_str, tps, ms, 5.45 / (ms * 1e-3));
        }

        // 2. DFlash draft latency
        printf("\n=== DFLASH DRAFT LATENCY ===\n");
        int32_t sls[32], anc[32]; uint32_t stp[32];
        for (uint32_t s = 0; s < 32; ++s) { sls[s] = (int32_t)s; anc[s] = 100 + (int32_t)s; stp[s] = 64; eng.slots_[s].df_len = 64; }
        for (auto [ns, bs] : std::vector<std::pair<uint32_t, uint32_t>>{{1, 16}, {1, 8}, {4, 4}, {4, 8}, {8, 4}, {16, 2}, {32, 2}}) {
            eng.dflash_draft_streams(sls, anc, stp, ns, bs);
            double best = 1e9;
            for (int it = 0; it < 4; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                eng.dflash_draft_streams(sls, anc, stp, ns, bs);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ms < best) best = ms;
            }
            printf("  dflash streams=%u BS=%2u (K_tot=%2u): %6.2f ms\n", ns, bs, ns * (bs - 1), best);
        }

        // 3. Prefill 2048 stage breakdown
        printf("\n=== PREFILL 2048 STAGE BREAKDOWN (x2 = 4096) ===\n");
        const uint32_t M = 2048;
        int32_t* ti = (int32_t*)eng.sc_tok_ids.cpu_ptr;
        int32_t* si = (int32_t*)eng.sc_slot_ids.cpu_ptr;
        uint32_t* pi = (uint32_t*)eng.sc_pos_ids.cpu_ptr;
        for (uint32_t i = 0; i < M; ++i) { ti[i] = 100 + (int32_t)(i % 1000); si[i] = 0; pi[i] = i; }

        const auto& l0 = eng.W_.layers[0]; // GDN
        const auto& l3 = eng.W_.layers[3]; // FA
        double t_mlp_gu_m128 = time_gpu(3, [&]{ eng.enc_linear(l0.mlp.gate_up, eng.sc_norm.gpu_addr, 0, eng.sc_mlp_gu.gpu_addr, M, 1u, false, false); });
        double t_mlp_dn_m128 = time_gpu(3, [&]{ eng.enc_linear(l0.mlp.down_proj, eng.sc_mlp_act.gpu_addr, eng.sc_h.gpu_addr, eng.sc_h.gpu_addr, M, 3u, false, false); });
        double t_gdn_in      = time_gpu(3, [&]{ eng.enc_linear(l0.gdn.in_proj_all, eng.sc_norm.gpu_addr, 0, eng.sc_qkvzba.gpu_addr, M, 1u, false, false); });
        double t_gdn_out     = time_gpu(3, [&]{ eng.enc_linear(l0.gdn.out_proj, eng.sc_attn_out.gpu_addr, eng.sc_h.gpu_addr, eng.sc_h.gpu_addr, M, 3u, false, false); });
        double t_fa_qkv      = time_gpu(3, [&]{ eng.enc_linear(l3.fa.qkv_proj, eng.sc_norm.gpu_addr, 0, eng.sc_qkvzba.gpu_addr, M, 1u, false, false); });
        double t_fa_o        = time_gpu(3, [&]{ eng.enc_linear(l3.fa.o_proj, eng.sc_attn_out.gpu_addr, eng.sc_h.gpu_addr, eng.sc_h.gpu_addr, M, 3u, false, false); });

        // Compare m128 (BF16) vs hnax_m64 & hnax_m128 (Double-Buffered Half NAX!) on MLP gate_up & down
        double t_gu_hm64 = time_gpu(3, [&]{
            struct { uint32_t M, N, K, flags; } p{M, l0.mlp.gate_up.N, l0.mlp.gate_up.K, 1u};
            mm_enc_set_pipeline(eng.ctx_, eng.p_mlx4_hnax_m64);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_x_half.gpu_addr);
            mm_argtable_set_addr(eng.at_, 1, l0.mlp.gate_up.w.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, l0.mlp.gate_up.s.gpu_addr);
            mm_argtable_set_addr(eng.at_, 3, l0.mlp.gate_up.b.gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.sc_mlp_gu.gpu_addr);
            mm_argtable_set_addr(eng.at_, 5, eng.sc_mlp_gu.gpu_addr);
            mm_argtable_set_addr(eng.at_, 6, mm_push_constants(eng.ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, (l0.mlp.gate_up.N + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
        });
        double t_gu_hm128 = time_gpu(3, [&]{
            struct { uint32_t M, N, K, flags; } p{M, l0.mlp.gate_up.N, l0.mlp.gate_up.K, 1u};
            mm_enc_set_pipeline(eng.ctx_, eng.p_mlx4_hnax_m128);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_x_half.gpu_addr);
            mm_argtable_set_addr(eng.at_, 1, l0.mlp.gate_up.w.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, l0.mlp.gate_up.s.gpu_addr);
            mm_argtable_set_addr(eng.at_, 3, l0.mlp.gate_up.b.gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.sc_mlp_gu.gpu_addr);
            mm_argtable_set_addr(eng.at_, 5, eng.sc_mlp_gu.gpu_addr);
            mm_argtable_set_addr(eng.at_, 6, mm_push_constants(eng.ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, (l0.mlp.gate_up.N + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
        });
        double t_dn_hm128 = time_gpu(3, [&]{
            struct { uint32_t M, N, K, flags; } p{M, l0.mlp.down_proj.N, l0.mlp.down_proj.K, 3u};
            mm_enc_set_pipeline(eng.ctx_, eng.p_mlx4_hnax_m128);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_x_half.gpu_addr);
            mm_argtable_set_addr(eng.at_, 1, l0.mlp.down_proj.w.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, l0.mlp.down_proj.s.gpu_addr);
            mm_argtable_set_addr(eng.at_, 3, l0.mlp.down_proj.b.gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.sc_h.gpu_addr);
            mm_argtable_set_addr(eng.at_, 5, eng.sc_h.gpu_addr);
            mm_argtable_set_addr(eng.at_, 6, mm_push_constants(eng.ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, (l0.mlp.down_proj.N + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
        });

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
        } gp{M, M, 0, 0, 0ull, 0ull, Mimo9BEngine::MAX_SLOTS, Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_IN_ALL_DIM,
             3u * Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_V_HEADS * 128u * 128u, Mimo9BConfig::RMS_EPS,
             0u, {}, {}, 0u, 0u, {0,0,0,0}};
        double t_gdn_conv = time_gpu(3, [&]{
            uint64_t gpa = mm_push_constants(eng.ctx_, &gp, sizeof(gp));
            mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_conv_pf);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_qkvzba.gpu_addr);
            mm_argtable_set_addr(eng.at_, 1, eng.gdn_conv[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, eng.ver_gdn_x[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 3, l0.gdn.conv1d_w.gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.sc_gdn_q.gpu_addr);
            mm_argtable_set_addr(eng.at_, 5, eng.sc_gdn_k.gpu_addr);
            mm_argtable_set_addr(eng.at_, 6, eng.sc_gdn_v.gpu_addr);
            mm_argtable_set_addr(eng.at_, 7, gpa);
            mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, 64, (M + 31u) >> 5, 1, 128, 1, 1);
        });
        double t_gdn_rec = time_gpu(3, [&]{
            uint64_t gpa = mm_push_constants(eng.ctx_, &gp, sizeof(gp));
            mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_rec_4dv);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr);
            mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_v.gpu_addr);
            mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.gdn_ssm[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 5, eng.gdn_ssm[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 6, eng.sc_slot_ids.gpu_addr);
            mm_argtable_set_addr(eng.at_, 7, eng.sc_attn_out.gpu_addr);
            mm_argtable_set_addr(eng.at_, 8, gpa);
            mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, 32, 8, 1, 128, 1, 1);
        });
        double t_fa_pf = time_gpu(3, [&]{
            struct { uint32_t B, start_pos, slot, q_heads, kv_heads, max_pages, _pad0; float scale; uint32_t tree_base_pos; uint32_t tree_mask_p[8]; } ap{
                M, 0, 0, Mimo9BConfig::FA_Q_HEADS, Mimo9BConfig::FA_KV_HEADS, eng.max_pages_per_slot_, 0u, 0.0625f, 0u, {}};
            mm_enc_set_pipeline(eng.ctx_, eng.p_fa_pf_nax);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr);
            mm_argtable_set_addr(eng.at_, 1, eng.sc_fa_gate.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, eng.kv_fa_k[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 3, eng.kv_fa_v[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.sc_attn_out.gpu_addr);
            mm_argtable_set_addr(eng.at_, 5, mm_push_constants(eng.ctx_, &ap, sizeof(ap)));
            mm_argtable_set_addr(eng.at_, 6, eng.sc_fa_page_table.gpu_addr);
            mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, Mimo9BConfig::FA_Q_HEADS, (M + 31u) >> 5, 1, 128, 1, 1);
        });
        double t_full_2048 = time_gpu(2, [&]{
            eng.enc_forward_32layers(M, M, 0, 0, true, 0, 0, false, true, M - 1, 1, true);
        });

        printf("  mlp_gu(bf16_m128)=%.2fms | hm64=%.2fms | hm128=%.2fms (x32=%.0fms)\n", t_mlp_gu_m128, t_gu_hm64, t_gu_hm128, t_mlp_gu_m128 * 32);
        printf("  mlp_dn(bf16_m128)=%.2fms | hm128=%.2fms (x32=%.0fms)\n", t_mlp_dn_m128, t_dn_hm128, t_mlp_dn_m128 * 32);
        printf("  gdn_in=%.2fms gdn_out=%.2fms x24=%.0fms\n", t_gdn_in, t_gdn_out, (t_gdn_in + t_gdn_out) * 24);
        printf("  fa_qkv=%.2fms fa_o=%.2fms x8=%.0fms\n", t_fa_qkv, t_fa_o, (t_fa_qkv + t_fa_o) * 8);
        printf("  gdn_conv_pf=%.2fms (x24=%.0fms) | gdn_rec_4dv=%.2fms (x24=%.0fms) | fa_pf=%.2fms (x8=%.0fms)\n",
               t_gdn_conv, t_gdn_conv * 24, t_gdn_rec, t_gdn_rec * 24, t_fa_pf, t_fa_pf * 8);
        printf("  FULL 2048 forward=%.1fms (%.1f tok/s)\n", t_full_2048, 2048.0 / (t_full_2048 * 1e-3));
        // GPU Prefix Save/Restore timing at 4K & 16K
        eng.slots_[0].prompt_tokens.assign(16250, 100);
        eng.slots_[0].pos = 4096; eng.slots_[0].df_len = 4096;
        auto ts0 = std::chrono::steady_clock::now();
        eng.slot_save_prefix(0, false, 4096);
        double save4_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        auto tr0 = std::chrono::steady_clock::now();
        eng.try_restore_prefix(1, eng.slots_[0].prompt_tokens.data(), 4120);
        double rest4_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        eng.slots_[0].pos = 16250; eng.slots_[0].df_len = 16250;
        auto ts1 = std::chrono::steady_clock::now();
        eng.slot_save_prefix(0, false, 16250);
        double save16_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts1).count();
        auto tr1 = std::chrono::steady_clock::now();
        eng.try_restore_prefix(1, eng.slots_[0].prompt_tokens.data(), 16270);
        double rest16_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr1).count();
        printf("  GPU prefix save/restore: 4K=%.2f/%.2f ms | 16K=%.2f/%.2f ms\n", save4_ms, rest4_ms, save16_ms, rest16_ms);

        // 4. B=16 Verify Stage Breakdown!
        printf("\n=== B=16 VERIFY STAGE BREAKDOWN ===\n");
        const uint32_t B16 = 16;
        for (uint32_t i = 0; i < B16; ++i) { ti[i] = 100 + (int32_t)i; si[i] = 0; pi[i] = 64 + i; }
        double b16_gu  = time_gpu(5, [&]{ eng.enc_linear(l0.mlp.gate_up, eng.sc_x_half.gpu_addr, 0, eng.sc_mlp_gu.gpu_addr, B16, 1u, false, true); });
        double b16_dn  = time_gpu(5, [&]{ eng.enc_linear(l0.mlp.down_proj, eng.sc_x_half.gpu_addr, eng.sc_h.gpu_addr, eng.sc_h.gpu_addr, B16, 3u, false, true); });
        double b16_gi  = time_gpu(5, [&]{ eng.enc_linear(l0.gdn.in_proj_all, eng.sc_x_half.gpu_addr, 0, eng.sc_qkvzba.gpu_addr, B16, 1u, false, true); });
        double b16_go  = time_gpu(5, [&]{ eng.enc_linear(l0.gdn.out_proj, eng.sc_x_half.gpu_addr, eng.sc_h.gpu_addr, eng.sc_h.gpu_addr, B16, 3u, false, true); });
        double b16_fq  = time_gpu(5, [&]{ eng.enc_linear(l3.fa.qkv_proj, eng.sc_x_half.gpu_addr, 0, eng.sc_qkvzba.gpu_addr, B16, 1u, false, true); });
        double b16_fo  = time_gpu(5, [&]{ eng.enc_linear(l3.fa.o_proj, eng.sc_x_half.gpu_addr, eng.sc_h.gpu_addr, eng.sc_h.gpu_addr, B16, 3u, false, true); });
        double b16_lm  = time_gpu(5, [&]{ eng.enc_linear(eng.W_.lm_head, eng.sc_x_half.gpu_addr, 0, eng.sc_logits.gpu_addr, B16, 0u, false, true); });
        double b16_arg = time_gpu(5, [&]{ eng.enc_argmax(eng.sc_logits.gpu_addr, B16); });
        double b16_rec = time_gpu(5, [&]{
            auto gp16 = gp; gp16.B = B16; gp16.toks_per_slot = B16;
            uint64_t gpa = mm_push_constants(eng.ctx_, &gp16, sizeof(gp16));
            mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_rec_4dv);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr); mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_v.gpu_addr); mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.gdn_ssm[0].gpu_addr); mm_argtable_set_addr(eng.at_, 5, eng.gdn_ssm[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 6, eng.sc_slot_ids.gpu_addr); mm_argtable_set_addr(eng.at_, 7, eng.sc_gdn_y.gpu_addr);
            mm_argtable_set_addr(eng.at_, 8, gpa); mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, 32, 8, 1, 128, 1, 1);
        });
        printf("  mlp_gu=%.3f(x32=%.2f) mlp_dn=%.3f(x32=%.2f) | gdn_in=%.3f gdn_out=%.3f(x24=%.2f) | fa_qkv=%.3f fa_o=%.3f(x8=%.2f)\n",
               b16_gu, b16_gu*32, b16_dn, b16_dn*32, b16_gi, b16_go, (b16_gi+b16_go)*24, b16_fq, b16_fo, (b16_fq+b16_fo)*8);
        printf("  gdn_rec=%.3f(x24=%.2f) | lm_head=%.2f | argmax=%.2f | SUM=%.2f ms\n",
               b16_rec, b16_rec*24, b16_lm, b16_arg,
               b16_gu*32 + b16_dn*32 + (b16_gi+b16_go)*24 + (b16_fq+b16_fo)*8 + b16_rec*24 + b16_lm + b16_arg);
        return 0;
    }

    if (!dbg.empty()) eng.debug_prefill_trace(dbg.data(), (uint32_t)dbg.size());
    return 0;
}
