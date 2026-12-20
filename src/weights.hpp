#pragma once
#include "arena.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mimo9b {

using namespace ergo; // MetalArena, Slice, SafetensorsIndex


inline void pread_all(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = (uint8_t*)dst;
    size_t rem = nbytes;
    uint64_t off = offset;
    while (rem > 0) {
        ssize_t r = ::pread(fd, p, rem, (off_t)off);
        if (r <= 0) break;
        p += r; off += (uint64_t)r; rem -= (size_t)r;
    }
}

struct Mimo9BConfig {
    static constexpr uint32_t NUM_LAYERS     = 32;
    static constexpr uint32_t NUM_GDN_LAYERS = 24;
    static constexpr uint32_t NUM_FA_LAYERS  = 8;
    static constexpr uint32_t H              = 4096;
    static constexpr uint32_t INTER          = 12288;
    static constexpr uint32_t VOCAB_SIZE     = 248320;
    static constexpr float    RMS_EPS        = 1e-6f;
    static constexpr float    ROPE_THETA     = 10000000.0f;

    // GDN (l % 4 != 3): 16 K heads, 32 V heads, HD=128
    static constexpr uint32_t GDN_K_HEADS    = 16;
    static constexpr uint32_t GDN_V_HEADS    = 32;
    static constexpr uint32_t GDN_HEAD_DIM   = 128;
    static constexpr uint32_t GDN_Q_DIM      = 2048;
    static constexpr uint32_t GDN_K_DIM      = 2048;
    static constexpr uint32_t GDN_V_DIM      = 4096;
    static constexpr uint32_t GDN_CONV_DIM   = 8192;
    static constexpr uint32_t GDN_IN_ALL_DIM = 12352; // 8192 + 4096 + 32 + 32

    // FullAttn (l % 4 == 3): 16 Q heads (interleaved Q+gate=8192), 4 KV heads (1024), HD=256
    static constexpr uint32_t FA_Q_HEADS     = 16;
    static constexpr uint32_t FA_KV_HEADS    = 4;
    static constexpr uint32_t FA_HEAD_DIM    = 256;
    static constexpr uint32_t FA_Q_DIM       = 8192;
    static constexpr uint32_t FA_KV_DIM      = 1024;
    static constexpr uint32_t FA_QKV_DIM     = 10240; // 8192 + 1024 + 1024
    static constexpr uint32_t FA_O_IN_DIM    = 4096;

    // DFlash v1 (z-lab/Qwen3.5-9B-DFlash)
    static constexpr uint32_t DF_LAYERS      = 6;
    static constexpr uint32_t DF_NUM_TAPS    = 8;
    static constexpr uint32_t DF_TAPS[8]     = {1, 5, 9, 13, 17, 21, 25, 29};
    static constexpr uint32_t DF_BLOCK       = 16;
    static constexpr uint32_t DF_MASK_TOKEN  = 248077;
    static constexpr uint32_t DF_Q_HEADS     = 32;
    static constexpr uint32_t DF_KV_HEADS    = 8;
    static constexpr uint32_t DF_HEAD_DIM    = 128;
    static constexpr uint32_t DF_Q_DIM       = 4096;
    static constexpr uint32_t DF_KV_DIM      = 1024;
    static constexpr uint32_t DF_QKV_DIM     = 6144;
    static constexpr uint32_t DF_INTER       = 12288;
    static constexpr uint32_t DF_RING        = 4096;

    static constexpr int df_tap_idx(uint32_t l) {
        for (int i = 0; i < (int)DF_NUM_TAPS; ++i) if (DF_TAPS[i] == l) return i;
        return -1;
    }
    static constexpr bool is_full_attn(uint32_t l) { return (l % 4u) == 3u; }
    static constexpr uint32_t gdn_idx(uint32_t l)  { return l - (l >> 2); }
    static constexpr uint32_t fa_idx(uint32_t l)   { return l >> 2; }
};

struct MlxLinear {
    Slice w, s, b;
    uint32_t N = 0, K = 0, bits = 4;
};

struct Q8Linear {
    Slice w, s; // int8 [N, K], fp16 [N, K/32]
    uint32_t N = 0, K = 0;
};

struct GdnWeights {
    MlxLinear in_proj_all; // [12352, 4096]
    MlxLinear out_proj;    // [4096, 4096]
    Slice conv1d_w;        // [8192, 4] BF16
    Slice a_log;           // [32] FP32
    Slice dt_bias;         // [32] FP32
    Slice norm_w;          // [128] BF16
};

struct FullAttnWeights {
    MlxLinear qkv_proj;    // [10240, 4096]
    MlxLinear o_proj;      // [4096, 4096]
    Slice q_norm;          // [256] BF16
    Slice k_norm;          // [256] BF16
};

struct DenseMlpWeights {
    MlxLinear gate_up;     // [24576, 4096] contiguous [gate; up]
    MlxLinear gate_view;   // alias into gate_up [0..12287]
    MlxLinear up_view;     // alias into gate_up [12288..24575]
    MlxLinear down_proj;   // [4096, 12288]
};

struct LayerWeights {
    bool is_full = false;
    Slice attn_norm;       // [4096] BF16
    Slice ffn_norm;        // [4096] BF16
    GdnWeights gdn;
    FullAttnWeights fa;
    DenseMlpWeights mlp;
};

struct MtpWeights {
    bool present = false;
    Slice pre_fc_norm_emb; // [4096] BF16 (shifted +1.0 at load!)
    Slice pre_fc_norm_hid; // [4096] BF16 (shifted +1.0 at load!)
    Slice norm;            // [4096] BF16 (shifted +1.0 at load!)
    Q8Linear fc_q8;        // [4096, 8192] quantized BF16 -> Q8_0 (g32)
    LayerWeights layer0;   // FullAttn + DenseMLP (norms shifted +1.0 at load!)
};

inline float bf16_to_f32_w(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_w(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline uint16_t f32_to_fp16_w(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}


struct DFlashLayerWeights {
    Slice input_norm, post_norm, q_norm, k_norm;
    Q8Linear qkv_proj;  // [6144, 4096] = [q(4096); k(1024); v(1024)]
    Q8Linear k_view;    // alias [1024, 4096] inside qkv_proj
    Q8Linear v_view;    // alias [1024, 4096] inside qkv_proj
    Q8Linear o_proj;    // [4096, 4096]
    Q8Linear gate_up;   // [24576, 4096] = [gate; up]
    Q8Linear down_proj; // [4096, 12288]
};

struct DFlashWeights {
    bool loaded = false;
    Q8Linear fc;        // [4096, 32768]
    Slice hidden_norm;  // [4096] BF16
    Slice norm;         // [4096] BF16
    DFlashLayerWeights layers[Mimo9BConfig::DF_LAYERS];
};

struct Mimo9BWeights {
    Slice embed_tokens;    // [248320, 4096] BF16
    Slice final_norm;      // [4096] BF16
    MlxLinear lm_head;     // [248320, 4096] Q4 g64
    LayerWeights layers[Mimo9BConfig::NUM_LAYERS];
    MtpWeights mtp;
    DFlashWeights dflash;

    bool load(const std::string& model_dir, MetalArena& arena, const std::string& dflash_dir = "",
              MMPipeline* first_touch_pso = nullptr,
              const std::function<void()>& on_parallel_during_pread = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) return false;

        auto find_t = [&](const std::string& name) -> const TensorInfo* {
            auto it = idx.tensors.find(name);
            if (it != idx.tensors.end()) return &it->second;
            return nullptr;
        };

        struct CopyJob {
            std::string file_path;
            uint64_t file_offset;
            size_t nbytes;
            void* dst;
            bool bf16_to_f32 = false;
            bool shift_bf16_plus1 = false;
        };
        std::vector<CopyJob> jobs;
        jobs.reserve(1600);

        auto queue_raw = [&](const std::string& name, Slice& out, bool bf16_to_f32 = false, bool plus1 = false) -> bool {
            const TensorInfo* ti = find_t(name);
            if (!ti) { fprintf(stderr, "[weights] Missing tensor: %s\n", name.c_str()); return false; }
            size_t alloc_b = bf16_to_f32 ? (ti->nbytes * 2) : ti->nbytes;
            out = arena.alloc(alloc_b);
            jobs.push_back({ti->file_path, ti->file_offset, ti->nbytes, out.cpu_ptr, bf16_to_f32, plus1});
            return true;
        };

        auto queue_mlx_linear = [&](const std::string& prefix, MlxLinear& L, uint32_t N, uint32_t K) -> bool {
            L.N = N; L.K = K; L.bits = 4;
            return queue_raw(prefix + ".weight", L.w) &&
                   queue_raw(prefix + ".scales", L.s) &&
                   queue_raw(prefix + ".biases", L.b);
        };

        auto queue_mlx_concat = [&](const std::vector<std::string>& prefixes, const std::vector<uint32_t>& ns,
                                    uint32_t K, MlxLinear& out) -> bool {
            uint32_t N_tot = 0;
            for (uint32_t n : ns) N_tot += n;
            out.N = N_tot; out.K = K; out.bits = 4;
            uint32_t kw_b = (K >> 3) * 4u;
            uint32_t kg_b = (K >> 6) * 2u;
            out.w = arena.alloc((size_t)N_tot * kw_b);
            out.s = arena.alloc((size_t)N_tot * kg_b);
            out.b = arena.alloc((size_t)N_tot * kg_b);
            uint32_t row_off = 0;
            for (size_t i = 0; i < prefixes.size(); ++i) {
                const TensorInfo* tw = find_t(prefixes[i] + ".weight");
                const TensorInfo* ts = find_t(prefixes[i] + ".scales");
                const TensorInfo* tb = find_t(prefixes[i] + ".biases");
                if (!tw || !ts || !tb) {
                    fprintf(stderr, "[weights] Missing concat linear: %s\n", prefixes[i].c_str());
                    return false;
                }
                jobs.push_back({tw->file_path, tw->file_offset, tw->nbytes, (uint8_t*)out.w.cpu_ptr + (size_t)row_off * kw_b});
                jobs.push_back({ts->file_path, ts->file_offset, ts->nbytes, (uint8_t*)out.s.cpu_ptr + (size_t)row_off * kg_b});
                jobs.push_back({tb->file_path, tb->file_offset, tb->nbytes, (uint8_t*)out.b.cpu_ptr + (size_t)row_off * kg_b});
                row_off += ns[i];
            }
            return true;
        };

        auto queue_mlp = [&](const std::string& pfx, DenseMlpWeights& m) -> bool {
            if (!queue_mlx_concat({pfx + ".gate_proj", pfx + ".up_proj"},
                                  {Mimo9BConfig::INTER, Mimo9BConfig::INTER}, Mimo9BConfig::H, m.gate_up))
                return false;
            uint32_t kw_b = (Mimo9BConfig::H >> 3) * 4u;
            uint32_t kg_b = (Mimo9BConfig::H >> 6) * 2u;
            size_t half_w = (size_t)Mimo9BConfig::INTER * kw_b;
            size_t half_g = (size_t)Mimo9BConfig::INTER * kg_b;

            m.gate_view = m.gate_up;
            m.gate_view.N = Mimo9BConfig::INTER;

            m.up_view.N = Mimo9BConfig::INTER;
            m.up_view.K = Mimo9BConfig::H;
            m.up_view.bits = 4;
            m.up_view.w = Slice{m.gate_up.w.buf, m.gate_up.w.offset + half_w, half_w, (uint8_t*)m.gate_up.w.cpu_ptr + half_w, m.gate_up.w.gpu_addr + half_w};
            m.up_view.s = Slice{m.gate_up.s.buf, m.gate_up.s.offset + half_g, half_g, (uint8_t*)m.gate_up.s.cpu_ptr + half_g, m.gate_up.s.gpu_addr + half_g};
            m.up_view.b = Slice{m.gate_up.b.buf, m.gate_up.b.offset + half_g, half_g, (uint8_t*)m.gate_up.b.cpu_ptr + half_g, m.gate_up.b.gpu_addr + half_g};

            return queue_mlx_linear(pfx + ".down_proj", m.down_proj, Mimo9BConfig::H, Mimo9BConfig::INTER);
        };

        const std::string P = "language_model.model.";
        if (!queue_raw(P + "embed_tokens.weight", embed_tokens)) return false;
        if (!queue_raw(P + "norm.weight", final_norm)) return false;
        if (!queue_mlx_linear("language_model.lm_head", lm_head, Mimo9BConfig::VOCAB_SIZE, Mimo9BConfig::H)) return false;

        for (uint32_t l = 0; l < Mimo9BConfig::NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            lw.is_full = Mimo9BConfig::is_full_attn(l);
            std::string lp = P + "layers." + std::to_string(l) + ".";
            if (!queue_raw(lp + "input_layernorm.weight", lw.attn_norm)) return false;
            if (!queue_raw(lp + "post_attention_layernorm.weight", lw.ffn_norm)) return false;
            if (!lw.is_full) {
                std::string gp = lp + "linear_attn.";
                if (!queue_mlx_concat(
                        {gp + "in_proj_qkv", gp + "in_proj_z", gp + "in_proj_b", gp + "in_proj_a"},
                        {Mimo9BConfig::GDN_CONV_DIM, Mimo9BConfig::GDN_V_DIM, Mimo9BConfig::GDN_V_HEADS, Mimo9BConfig::GDN_V_HEADS},
                        Mimo9BConfig::H, lw.gdn.in_proj_all)) return false;
                if (!queue_mlx_linear(gp + "out_proj", lw.gdn.out_proj, Mimo9BConfig::H, Mimo9BConfig::GDN_V_DIM)) return false;
                if (!queue_raw(gp + "conv1d.weight", lw.gdn.conv1d_w)) return false;
                if (!queue_raw(gp + "A_log", lw.gdn.a_log, true)) return false;
                if (!queue_raw(gp + "dt_bias", lw.gdn.dt_bias, false)) return false;
                if (!queue_raw(gp + "norm.weight", lw.gdn.norm_w, true)) return false;
            } else {
                std::string ap = lp + "self_attn.";
                if (!queue_mlx_concat(
                        {ap + "q_proj", ap + "k_proj", ap + "v_proj"},
                        {Mimo9BConfig::FA_Q_DIM, Mimo9BConfig::FA_KV_DIM, Mimo9BConfig::FA_KV_DIM},
                        Mimo9BConfig::H, lw.fa.qkv_proj)) return false;
                if (!queue_mlx_linear(ap + "o_proj", lw.fa.o_proj, Mimo9BConfig::H, Mimo9BConfig::FA_O_IN_DIM)) return false;
                if (!queue_raw(ap + "q_norm.weight", lw.fa.q_norm)) return false;
                if (!queue_raw(ap + "k_norm.weight", lw.fa.k_norm)) return false;
            }
            if (!queue_mlp(lp + "mlp", lw.mlp)) return false;
        }

        // Built-in 1-layer 4-bit MTP (model-mtp.safetensors; norms are 0-centered -> shift +1.0!)
        const TensorInfo* mtp_fc_ti = find_t("language_model.mtp.fc.weight");
        if (mtp_fc_ti) {
            mtp.present = true;
            std::string mp = "language_model.mtp.";
            if (!queue_raw(mp + "pre_fc_norm_embedding.weight", mtp.pre_fc_norm_emb, false, true)) return false;
            if (!queue_raw(mp + "pre_fc_norm_hidden.weight", mtp.pre_fc_norm_hid, false, true)) return false;
            if (!queue_raw(mp + "norm.weight", mtp.norm, false, true)) return false;

            mtp.fc_q8.N = Mimo9BConfig::H;
            mtp.fc_q8.K = Mimo9BConfig::H * 2u;
            mtp.fc_q8.w = arena.alloc((size_t)mtp.fc_q8.N * mtp.fc_q8.K);
            mtp.fc_q8.s = arena.alloc((size_t)mtp.fc_q8.N * (mtp.fc_q8.K >> 5) * 2ull);

            auto& ml = mtp.layer0;
            ml.is_full = true;
            std::string l0 = mp + "layers.0.";
            if (!queue_raw(l0 + "input_layernorm.weight", ml.attn_norm, false, true)) return false;
            if (!queue_raw(l0 + "post_attention_layernorm.weight", ml.ffn_norm, false, true)) return false;
            std::string ap = l0 + "self_attn.";
            if (!queue_mlx_concat(
                    {ap + "q_proj", ap + "k_proj", ap + "v_proj"},
                    {Mimo9BConfig::FA_Q_DIM, Mimo9BConfig::FA_KV_DIM, Mimo9BConfig::FA_KV_DIM},
                    Mimo9BConfig::H, ml.fa.qkv_proj)) return false;
            if (!queue_mlx_linear(ap + "o_proj", ml.fa.o_proj, Mimo9BConfig::H, Mimo9BConfig::FA_O_IN_DIM)) return false;
            if (!queue_raw(ap + "q_norm.weight", ml.fa.q_norm, false, true)) return false;
            if (!queue_raw(ap + "k_norm.weight", ml.fa.k_norm, false, true)) return false;
            if (!queue_mlp(l0 + "mlp", ml.mlp)) return false;
        }

        // CRITICAL Weight-Integrity Fix (Move 37 R9):
        // Commit & GPU first-touch base weight slabs BEFORE parallel pread populates them!
        // (Previously first_touch_all() ran AFTER W_.load(), zeroing 8 bytes of every 16 KiB page!)
        arena.commit_and_first_touch(first_touch_pso);

        // Move 37 R9 Parallel Boot Pipeline: overlap KV/runtime arena alloc + s_arena_ first-touch
        // behind pure-POSIX parallel pread (zero Metal API calls in workers)!
        std::thread bg_rt;
        if (on_parallel_during_pread) bg_rt = std::thread(on_parallel_during_pread);

        // Parallel multi-threaded file pread + transforms
        std::atomic<size_t> next_job{0};
        unsigned nthreads = std::min<unsigned>(14, std::max<unsigned>(4, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (unsigned t = 0; t < nthreads; ++t) {
            workers.emplace_back([&]() {
                std::unordered_map<std::string, int> fds;
                while (true) {
                    size_t i = next_job.fetch_add(1);
                    if (i >= jobs.size()) break;
                    const auto& j = jobs[i];
                    auto it = fds.find(j.file_path);
                    int fd;
                    if (it == fds.end()) {
                        fd = ::open(j.file_path.c_str(), O_RDONLY);
                        fds[j.file_path] = fd;
                    } else fd = it->second;
                    if (fd < 0) continue;

                    if (j.bf16_to_f32) {
                        std::vector<uint16_t> tmp(j.nbytes / 2);
                        pread_all(fd, tmp.data(), j.nbytes, j.file_offset);
                        float* dst = (float*)j.dst;
                        for (size_t k = 0; k < tmp.size(); ++k) dst[k] = bf16_to_f32_w(tmp[k]);
                    } else if (j.shift_bf16_plus1) {
                        pread_all(fd, j.dst, j.nbytes, j.file_offset);
                        uint16_t* p = (uint16_t*)j.dst;
                        size_t cnt = j.nbytes / 2;
                        for (size_t k = 0; k < cnt; ++k) p[k] = f32_to_bf16_w(bf16_to_f32_w(p[k]) + 1.0f);
                    } else {
                        pread_all(fd, j.dst, j.nbytes, j.file_offset);
                    }
                }
                for (auto& kv : fds) if (kv.second >= 0) ::close(kv.second);
            });
        }
        for (auto& w : workers) w.join();
        if (bg_rt.joinable()) bg_rt.join();

        // Quantize mtp.fc BF16 [4096, 8192] -> Q8_0 (g32) in parallel!
        if (mtp.present && mtp_fc_ti) {
            std::vector<uint16_t> fc_bf16((size_t)mtp.fc_q8.N * mtp.fc_q8.K);
            int fd = ::open(mtp_fc_ti->file_path.c_str(), O_RDONLY);
            if (fd >= 0) {
                pread_all(fd, fc_bf16.data(), mtp_fc_ti->nbytes, mtp_fc_ti->file_offset);
                ::close(fd);
            }
            int8_t* qw = (int8_t*)mtp.fc_q8.w.cpu_ptr;
            uint16_t* qs = (uint16_t*)mtp.fc_q8.s.cpu_ptr;
            uint32_t N = mtp.fc_q8.N, K = mtp.fc_q8.K, kg = K >> 5;
            std::atomic<uint32_t> next_r{0};
            std::vector<std::thread> qworkers;
            for (unsigned t = 0; t < nthreads; ++t) {
                qworkers.emplace_back([&]() {
                    while (true) {
                        uint32_t r = next_r.fetch_add(16);
                        if (r >= N) break;
                        uint32_t r_end = std::min(r + 16u, N);
                        for (uint32_t row = r; row < r_end; ++row) {
                            const uint16_t* src = fc_bf16.data() + (size_t)row * K;
                            int8_t* dw = qw + (size_t)row * K;
                            uint16_t* ds = qs + (size_t)row * kg;
                            for (uint32_t g = 0; g < kg; ++g) {
                                float vals[32], amax = 0.0f;
                                for (uint32_t j = 0; j < 32; ++j) {
                                    float v = bf16_to_f32_w(src[g * 32u + j]);
                                    vals[j] = v;
                                    float av = std::fabs(v);
                                    if (av > amax) amax = av;
                                }
                                float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                                ds[g] = f32_to_fp16_w(sc);
                                for (uint32_t j = 0; j < 32; ++j) {
                                    int q = (int)std::lrintf(vals[j] * inv);
                                    dw[g * 32u + j] = (int8_t)std::max(-127, std::min(127, q));
                                }
                            }
                        }
                    }
                });
            }
            for (auto& w : qworkers) w.join();
        }


        // Optional z-lab/Qwen3.5-9B-DFlash loader (quantizes BF16 -> Q4_0 g32 in parallel! 0.72 GiB!)
        if (!dflash_dir.empty()) {
            SafetensorsIndex df_idx;
            if (df_idx.load_directory(dflash_dir)) {
                auto find_df = [&](const std::string& name) -> const TensorInfo* {
                    auto it = df_idx.tensors.find(name);
                    return (it != df_idx.tensors.end()) ? &it->second : nullptr;
                };
                struct Q4Job {
                    std::string file_path;
                    uint64_t file_offset;
                    uint32_t N, K;
                    uint8_t* dst_w;
                    uint16_t* dst_s;
                };
                std::vector<Q4Job> q4_jobs;
                auto alloc_q4 = [&](Q8Linear& L, uint32_t N, uint32_t K) {
                    L.N = N; L.K = K;
                    L.w = arena.alloc((size_t)N * (K >> 1));
                    L.s = arena.alloc((size_t)N * (K >> 5) * 2ull);
                };
                auto queue_df_q4 = [&](const std::string& name, Q8Linear& L, uint32_t N, uint32_t K) -> bool {
                    const TensorInfo* ti = find_df(name);
                    if (!ti) { fprintf(stderr, "[dflash] Missing %s\n", name.c_str()); return false; }
                    alloc_q4(L, N, K);
                    q4_jobs.push_back({ti->file_path, ti->file_offset, N, K, (uint8_t*)L.w.cpu_ptr, (uint16_t*)L.s.cpu_ptr});
                    return true;
                };
                struct Bf16CopyJob {
                    std::string file_path;
                    uint64_t file_offset;
                    size_t nbytes;
                    void* dst;
                };
                std::vector<Bf16CopyJob> df_bf16_jobs;
                auto load_df_bf16 = [&](const std::string& name, Slice& out) -> bool {
                    const TensorInfo* ti = find_df(name);
                    if (!ti) { fprintf(stderr, "[dflash] Missing %s\n", name.c_str()); return false; }
                    out = arena.alloc(ti->nbytes);
                    df_bf16_jobs.push_back({ti->file_path, ti->file_offset, ti->nbytes, out.cpu_ptr});
                    return true;
                };

                bool ok = true;
                ok = ok && queue_df_q4("fc.weight", dflash.fc, Mimo9BConfig::H, Mimo9BConfig::DF_NUM_TAPS * Mimo9BConfig::H);
                ok = ok && load_df_bf16("hidden_norm.weight", dflash.hidden_norm);
                ok = ok && load_df_bf16("norm.weight", dflash.norm);

                for (uint32_t l = 0; l < Mimo9BConfig::DF_LAYERS && ok; ++l) {
                    auto& dl = dflash.layers[l];
                    std::string pfx = "layers." + std::to_string(l) + ".";
                    ok = ok && load_df_bf16(pfx + "input_layernorm.weight", dl.input_norm);
                    ok = ok && load_df_bf16(pfx + "post_attention_layernorm.weight", dl.post_norm);
                    ok = ok && load_df_bf16(pfx + "self_attn.q_norm.weight", dl.q_norm);
                    ok = ok && load_df_bf16(pfx + "self_attn.k_norm.weight", dl.k_norm);

                    // Concat [q_proj(4096); k_proj(1024); v_proj(1024)] with zero-copy k_view & v_view aliases!
                    alloc_q4(dl.qkv_proj, Mimo9BConfig::DF_QKV_DIM, Mimo9BConfig::H);
                    const TensorInfo* tq = find_df(pfx + "self_attn.q_proj.weight");
                    const TensorInfo* tk = find_df(pfx + "self_attn.k_proj.weight");
                    const TensorInfo* tv = find_df(pfx + "self_attn.v_proj.weight");
                    if (!tq || !tk || !tv) { ok = false; break; }
                    size_t q_wb = (size_t)Mimo9BConfig::DF_Q_DIM * (Mimo9BConfig::H >> 1);
                    size_t q_sb = (size_t)Mimo9BConfig::DF_Q_DIM * (Mimo9BConfig::H >> 5) * 2ull;
                    size_t k_wb = (size_t)Mimo9BConfig::DF_KV_DIM * (Mimo9BConfig::H >> 1);
                    size_t k_sb = (size_t)Mimo9BConfig::DF_KV_DIM * (Mimo9BConfig::H >> 5) * 2ull;
                    q4_jobs.push_back({tq->file_path, tq->file_offset, Mimo9BConfig::DF_Q_DIM, Mimo9BConfig::H, (uint8_t*)dl.qkv_proj.w.cpu_ptr, (uint16_t*)dl.qkv_proj.s.cpu_ptr});
                    q4_jobs.push_back({tk->file_path, tk->file_offset, Mimo9BConfig::DF_KV_DIM, Mimo9BConfig::H, (uint8_t*)dl.qkv_proj.w.cpu_ptr + q_wb, (uint16_t*)((uint8_t*)dl.qkv_proj.s.cpu_ptr + q_sb)});
                    q4_jobs.push_back({tv->file_path, tv->file_offset, Mimo9BConfig::DF_KV_DIM, Mimo9BConfig::H, (uint8_t*)dl.qkv_proj.w.cpu_ptr + q_wb + k_wb, (uint16_t*)((uint8_t*)dl.qkv_proj.s.cpu_ptr + q_sb + k_sb)});

                    dl.k_view.N = Mimo9BConfig::DF_KV_DIM; dl.k_view.K = Mimo9BConfig::H;
                    dl.k_view.w = Slice{dl.qkv_proj.w.buf, dl.qkv_proj.w.offset + q_wb, k_wb, (uint8_t*)dl.qkv_proj.w.cpu_ptr + q_wb, dl.qkv_proj.w.gpu_addr + q_wb};
                    dl.k_view.s = Slice{dl.qkv_proj.s.buf, dl.qkv_proj.s.offset + q_sb, k_sb, (uint8_t*)dl.qkv_proj.s.cpu_ptr + q_sb, dl.qkv_proj.s.gpu_addr + q_sb};
                    dl.v_view.N = Mimo9BConfig::DF_KV_DIM; dl.v_view.K = Mimo9BConfig::H;
                    dl.v_view.w = Slice{dl.qkv_proj.w.buf, dl.qkv_proj.w.offset + q_wb + k_wb, k_wb, (uint8_t*)dl.qkv_proj.w.cpu_ptr + q_wb + k_wb, dl.qkv_proj.w.gpu_addr + q_wb + k_wb};
                    dl.v_view.s = Slice{dl.qkv_proj.s.buf, dl.qkv_proj.s.offset + q_sb + k_sb, k_sb, (uint8_t*)dl.qkv_proj.s.cpu_ptr + q_sb + k_sb, dl.qkv_proj.s.gpu_addr + q_sb + k_sb};

                    ok = ok && queue_df_q4(pfx + "self_attn.o_proj.weight", dl.o_proj, Mimo9BConfig::H, Mimo9BConfig::DF_Q_DIM);

                    alloc_q4(dl.gate_up, Mimo9BConfig::DF_INTER * 2u, Mimo9BConfig::H);
                    const TensorInfo* tg = find_df(pfx + "mlp.gate_proj.weight");
                    const TensorInfo* tu = find_df(pfx + "mlp.up_proj.weight");
                    if (!tg || !tu) { ok = false; break; }
                    size_t g_wb = (size_t)Mimo9BConfig::DF_INTER * (Mimo9BConfig::H >> 1);
                    size_t g_sb = (size_t)Mimo9BConfig::DF_INTER * (Mimo9BConfig::H >> 5) * 2ull;
                    q4_jobs.push_back({tg->file_path, tg->file_offset, Mimo9BConfig::DF_INTER, Mimo9BConfig::H, (uint8_t*)dl.gate_up.w.cpu_ptr, (uint16_t*)dl.gate_up.s.cpu_ptr});
                    q4_jobs.push_back({tu->file_path, tu->file_offset, Mimo9BConfig::DF_INTER, Mimo9BConfig::H, (uint8_t*)dl.gate_up.w.cpu_ptr + g_wb, (uint16_t*)((uint8_t*)dl.gate_up.s.cpu_ptr + g_sb)});

                    ok = ok && queue_df_q4(pfx + "mlp.down_proj.weight", dl.down_proj, Mimo9BConfig::H, Mimo9BConfig::DF_INTER);
                }

                if (ok) {
                    // Incrementally GPU first-touch ONLY newly-allocated DFlash pages BEFORE writing!
                    arena.commit_and_first_touch(first_touch_pso);
                    // Read tiny DFlash BF16 norm vectors from shared fd
                    {
                        int fd = -1; std::string cur_fp;
                        for (const auto& bj : df_bf16_jobs) {
                            if (bj.file_path != cur_fp) {
                                if (fd >= 0) ::close(fd);
                                fd = ::open(bj.file_path.c_str(), O_RDONLY);
                                cur_fp = bj.file_path;
                            }
                            if (fd >= 0) pread_all(fd, bj.dst, bj.nbytes, bj.file_offset);
                        }
                        if (fd >= 0) ::close(fd);
                    }
                    // Move 37 R9: ARM NEON Vectorized Parallel BF16 -> Q4_0 (g32, signed [-8..7] stored as q+8 in nibbles)
                    std::atomic<size_t> next_q{0};
                    std::vector<std::thread> dfw;
                    for (unsigned t = 0; t < nthreads; ++t) {
                        dfw.emplace_back([&]() {
                            int fd = -1;
                            std::string cur_fp;
                            std::vector<uint16_t> row_buf;
                            while (true) {
                                size_t ji = next_q.fetch_add(1);
                                if (ji >= q4_jobs.size()) break;
                                const auto& jb = q4_jobs[ji];
                                if (jb.file_path != cur_fp) {
                                    if (fd >= 0) ::close(fd);
                                    fd = ::open(jb.file_path.c_str(), O_RDONLY);
                                    cur_fp = jb.file_path;
                                }
                                if (fd < 0) continue;
                                size_t n_elems = (size_t)jb.N * jb.K;
                                row_buf.resize(n_elems);
                                pread_all(fd, row_buf.data(), n_elems * 2ull, jb.file_offset);
                                uint32_t kg = jb.K >> 5;
                                uint32_t kw_b = jb.K >> 1;
                                for (uint32_t row = 0; row < jb.N; ++row) {
                                    const uint16_t* src = row_buf.data() + (size_t)row * jb.K;
                                    uint8_t* dw = jb.dst_w + (size_t)row * kw_b;
                                    uint16_t* ds = jb.dst_s + (size_t)row * kg;
                                    for (uint32_t g = 0; g < kg; ++g) {
                                        const uint16_t* gp = src + (size_t)g * 32u;
                                        uint8_t* dg = dw + (size_t)g * 16u;
#if defined(__aarch64__)
                                        float32x4_t v0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(gp +  0u), 16));
                                        float32x4_t v1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(gp +  4u), 16));
                                        float32x4_t v2 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(gp +  8u), 16));
                                        float32x4_t v3 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(gp + 12u), 16));
                                        float32x4_t v4 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(gp + 16u), 16));
                                        float32x4_t v5 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(gp + 20u), 16));
                                        float32x4_t v6 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(gp + 24u), 16));
                                        float32x4_t v7 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(gp + 28u), 16));
                                        float32x4_t mx0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)), vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
                                        float32x4_t mx1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)), vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
                                        float amax = vmaxvq_f32(vmaxq_f32(mx0, mx1));
                                        float sc = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
                                        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                                        ds[g] = f32_to_fp16_w(sc);
                                        float32x4_t vinv = vdupq_n_f32(inv);
                                        int32x4_t vlo = vdupq_n_s32(-8), vhi = vdupq_n_s32(7), v8 = vdupq_n_s32(8);
                                        auto q4 = [&](float32x4_t v) -> int32x4_t {
                                            return vaddq_s32(vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(v, vinv)), vlo), vhi), v8);
                                        };
                                        int32_t qbuf[32];
                                        vst1q_s32(qbuf +  0, q4(v0)); vst1q_s32(qbuf +  4, q4(v1));
                                        vst1q_s32(qbuf +  8, q4(v2)); vst1q_s32(qbuf + 12, q4(v3));
                                        vst1q_s32(qbuf + 16, q4(v4)); vst1q_s32(qbuf + 20, q4(v5));
                                        vst1q_s32(qbuf + 24, q4(v6)); vst1q_s32(qbuf + 28, q4(v7));
                                        for (uint32_t j = 0; j < 16u; ++j) {
                                            dg[j] = (uint8_t)((qbuf[2u * j] & 0xFu) | ((qbuf[2u * j + 1u] & 0xFu) << 4));
                                        }
#else
                                        float vals[32], amax = 0.0f;
                                        for (uint32_t j = 0; j < 32; ++j) {
                                            float v = bf16_to_f32_w(gp[j]);
                                            vals[j] = v;
                                            float av = std::fabs(v);
                                            if (av > amax) amax = av;
                                        }
                                        float sc = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
                                        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                                        ds[g] = f32_to_fp16_w(sc);
                                        for (uint32_t j = 0; j < 16; ++j) {
                                            int q0 = std::max(-8, std::min(7, (int)std::lrintf(vals[2u * j + 0u] * inv))) + 8;
                                            int q1 = std::max(-8, std::min(7, (int)std::lrintf(vals[2u * j + 1u] * inv))) + 8;
                                            dg[j] = (uint8_t)((q0 & 0xFu) | ((q1 & 0xFu) << 4));
                                        }
#endif
                                    }
                                }
                            }
                            if (fd >= 0) ::close(fd);
                        });
                    }
                    for (auto& w : dfw) w.join();
                    dflash.loaded = true;
                }
            }
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[weights] Loaded MiMo-V2.6-Distill-Qwen-9B-4bit (%.2f GiB, mtp=%s, dflash=%s) in %.2fs\n",
               arena.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0), mtp.present ? "YES" : "NO", dflash.loaded ? "YES" : "NO", secs);
        return true;
    }
};

} // namespace mimo9b
