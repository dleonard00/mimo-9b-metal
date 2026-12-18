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
    std::vector<int32_t> dbg;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--profile") == 0) do_profile = true;
        else if (i == 1 && argv[i][0] != '-') model_dir = argv[i];
        else dbg.push_back(std::atoi(argv[i]));
    }
    Mimo9BEngine eng;
    if (!eng.init(model_dir, "metal/kernels_mimo9b.metal", do_profile ? dflash_dir : "", 32768)) return 1;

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

        // 1. Decode/Verify B=1..32 curve
        printf("\n=== VERIFY LATENCY CURVE (32 layers + logits) ===\n");
        uint32_t bs_list[] = {1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 24, 28, 32};
        for (uint32_t B : bs_list) {
            int32_t* ti = (int32_t*)eng.sc_tok_ids.cpu_ptr;
            int32_t* si = (int32_t*)eng.sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)eng.sc_pos_ids.cpu_ptr;
            uint32_t n_str = (B <= 16) ? 1u : 4u;
            uint32_t tps = B / n_str;
            for (uint32_t i = 0; i < B; ++i) { ti[i] = 100 + (int32_t)i; si[i] = (int32_t)(i / tps); pi[i] = 64 + (i % tps); }
            double ms = time_gpu(3, [&] {
                eng.enc_forward_32layers(B, tps, 0, 64, false, 0, 0, (B > 1), true, 0, B, (B > 1));
            });
            printf("  B=%2u (streams=%u x %2u): %6.2f ms (%.1f GB/s eff)\n", B, n_str, tps, ms, 5.45 / (ms * 1e-3));
        }

        // 2. DFlash draft latency
        printf("\n=== DFLASH DRAFT LATENCY ===\n");
        int32_t sls[4] = {0, 1, 2, 3}, anc[4] = {100, 101, 102, 103};
        uint32_t stp[4] = {64, 64, 64, 64};
        for (uint32_t s = 0; s < 4; ++s) eng.slots_[s].df_len = 64;
        for (auto [ns, bs] : std::vector<std::pair<uint32_t, uint32_t>>{{1, 16}, {1, 8}, {4, 4}, {4, 6}, {4, 8}}) {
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
            uint32_t B, toks_per_slot, slot, row_off, in_buf_mask, out_buf_mask, max_slots;
            uint32_t conv_dim, stride_all, conv_stride, ssm_stride;
            float eps;
            uint32_t var_rows;
            uint32_t stream_off[4];
            uint32_t stream_cnt[4];
        } gp{M, M, 0, 0, 0, 0, 4, Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_IN_ALL_DIM,
             3u * Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_V_HEADS * 128u * 128u, Mimo9BConfig::RMS_EPS,
             0u, {0,0,0,0}, {0,0,0,0}};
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
            uint32_t slot_stride = Mimo9BConfig::FA_KV_HEADS * eng.max_ctx_ * Mimo9BConfig::FA_HEAD_DIM;
            struct { uint32_t B, start_pos, slot, q_heads, kv_heads, max_ctx, slot_stride; float scale; } ap{
                M, 0, 0, Mimo9BConfig::FA_Q_HEADS, Mimo9BConfig::FA_KV_HEADS, eng.max_ctx_, slot_stride, 0.0625f};
            mm_enc_set_pipeline(eng.ctx_, eng.p_fa_pf_nax);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_fa_q.gpu_addr);
            mm_argtable_set_addr(eng.at_, 1, eng.sc_fa_gate.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, eng.kv_fa_k[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 3, eng.kv_fa_v[0].gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.sc_attn_out.gpu_addr);
            mm_argtable_set_addr(eng.at_, 5, mm_push_constants(eng.ctx_, &ap, sizeof(ap)));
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
