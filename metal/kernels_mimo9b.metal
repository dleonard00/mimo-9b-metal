// ============================================================================
// kernels_qwen36.metal — Bare-Metal Metal 4.1 + NAX Kernels for Qwen3.6-35B-A3B
// Native MLX Affine Q4_g64 + Q8_g64, Hybrid GDN + FA, 256-Expert MoE, Built-in MTP
// ============================================================================
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// 1. Utility, Embedding (Q4 g64), and RMSNorm Kernels
// ============================================================================

struct FirstTouchParams {
    uint64_t num_u64;
    uint32_t start_page;
    uint32_t num_pages;
    uint32_t num_tgs;
    uint32_t _pad;
};

kernel void first_touch_stripe(
    device uint64_t* buf         [[buffer(0)]],
    constant FirstTouchParams& p [[buffer(1)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint tile = stripe_tile_id(tgid, p.num_tgs);
    uint rel_page = tile * 256u + tid;
    if (rel_page >= p.num_pages) return;
    uint64_t idx = (uint64_t)(p.start_page + rel_page) * 2048ull;
    if (idx < p.num_u64) buf[idx] = 0ull;
}

// Direct MLX Q4 g64 Embedding Gather -> BF16 [B, H]
// Grid = (B), TG = (256) (each thread dequants 8 elements = 1 uint32 -> 256*8 = 2048!)
struct EmbedParams { uint32_t B, H; };
kernel void embed_gather_mlx4(
    device const int32_t* tok_ids [[buffer(0)]],
    device const uint32_t* W      [[buffer(1)]], // [V, H/8]
    device const bfloat* S        [[buffer(2)]], // [V, H/64]
    device const bfloat* B_bias   [[buffer(3)]], // [V, H/64]
    device bfloat* out            [[buffer(4)]], // [B, H]
    constant EmbedParams& p       [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint64_t tok = (uint64_t)(uint32_t)tok_ids[tgid];
    uint kw = p.H >> 3;
    uint kg = p.H >> 6;
    device const uint32_t* wr = W + tok * kw;
    device const bfloat* sr = S + tok * kg;
    device const bfloat* br = B_bias + tok * kg;
    device bfloat4* dst = (device bfloat4*)(out + (uint64_t)tgid * p.H);
    for (uint i = tid; i < kw; i += 256u) {
        uint g = i >> 3; // 8 uint32s = 64 elements per group
        float sc = (float)sr[g];
        float bi = (float)br[g];
        uchar4 bytes = as_type<uchar4>(wr[i]);
        float4 w0 = float4(half4(U4_PAIR_H[bytes.x], U4_PAIR_H[bytes.y]));
        float4 w1 = float4(half4(U4_PAIR_H[bytes.z], U4_PAIR_H[bytes.w]));
        dst[i * 2u + 0u] = bfloat4(fma(w0, sc, bi));
        dst[i * 2u + 1u] = bfloat4(fma(w1, sc, bi));
    }
}

struct RmsNormParams { uint32_t B, D; float eps; };
kernel void rms_norm_bf16(
    device const bfloat* x    [[buffer(0)]],
    device const bfloat* w    [[buffer(1)]],
    device bfloat* y          [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)tgid * p.D);
    device const bfloat4* wp = (device const bfloat4*)w;
    device bfloat4* yp = (device bfloat4*)(y + (uint64_t)tgid * p.D);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]) * inv;
        yp[i] = bfloat4(v * float4(wp[i]));
    }
}

// ============================================================================
// 2. Native MLX Affine Q4_g64 & Q8_g64 GEMV (B=1..8)
//    Exact formula: w = float(q) * float(scale_bf16) + float(bias_bf16)
// ============================================================================

struct MlxParams { uint32_t M, N, K, flags; }; // flags: bit0=out_bf16, bit1=add_aux

template <uint NB>
inline void gemv_mlx4_mb_1r(
    device const bfloat* X,
    device const uint32_t* wr, device const bfloat* sr, device const bfloat* br,
    device const bfloat* aux, device void* Y,
    uint b0, uint r, constant MlxParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;

    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6;
        float sc = (float)sr[g];
        float bi = (float)br[g];
        uint2 q = *(device const uint2*)(wr + (k >> 3));
        uchar4 b_lo = as_type<uchar4>(q.x);
        uchar4 b_hi = as_type<uchar4>(q.y);
        float4 w0 = float4(half4(U4_PAIR_H[b_lo.x], U4_PAIR_H[b_lo.y]));
        float4 w1 = float4(half4(U4_PAIR_H[b_lo.z], U4_PAIR_H[b_lo.w]));
        float4 w2 = float4(half4(U4_PAIR_H[b_hi.x], U4_PAIR_H[b_hi.y]));
        float4 w3 = float4(half4(U4_PAIR_H[b_hi.z], U4_PAIR_H[b_hi.w]));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x));
            float4 fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x));
            float4 fx3 = float4(as_type<bfloat4>(x23.y));
            float tv = dot(w0, fx0) + dot(w1, fx1) + dot(w2, fx2) + dot(w3, fx3);
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            a[i] = fma(tv, sc, fma(sx, bi, a[i]));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

// Grid = (ceil(N/4), ceil(M/8)), TG = (128) (4 SGs = 4 rows/TG)
// Specialized B=1 MLX4 g64 GEMV: 1 FULL 64-element group per lane (2x uint4 = 32B/lane), 2 rows/SG!
// For K=2048: 1 single iteration, 1 scale/bias load per lane! Grid = (ceil(N/8), 1), TG = (128)
kernel void gemv_mlx4_b1_g64(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (r0 >= p.N) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    device const uint32_t* w0p = W + (uint64_t)r0 * kw;
    device const bfloat*   s0p = S + (uint64_t)r0 * kg;
    device const bfloat*   b0p = B + (uint64_t)r0 * kg;
    device const uint32_t* w1p = W + (uint64_t)r1 * kw;
    device const bfloat*   s1p = S + (uint64_t)r1 * kg;
    device const bfloat*   b1p = B + (uint64_t)r1 * kg;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = lane * 64u; k < p.K; k += 2048u) {
        uint g = k >> 6;
        uint ko = k >> 3;
        float sc0 = (float)s0p[g], bi0 = (float)b0p[g];
        float sc1 = (float)s1p[g], bi1 = (float)b1p[g];
        uint4 q0a = *(device const uint4*)(w0p + ko);
        uint4 q0b = *(device const uint4*)(w0p + ko + 4u);
        uint4 q1a = *(device const uint4*)(w1p + ko);
        uint4 q1b = *(device const uint4*)(w1p + ko + 4u);

        device const ulong2* xp = (device const ulong2*)(X + k);
        float tv0 = 0.0f, tv1 = 0.0f;
        float4 xsum = float4(0.0f);

        #define STEP8(QA, QB, IDX) {             ulong2 xr = xp[IDX];             float4 fx0 = float4(as_type<bfloat4>(xr.x));             float4 fx1 = float4(as_type<bfloat4>(xr.y));             xsum += fx0 + fx1;             tv0 += u4_dot8_f4(QA, fx0, fx1);             tv1 += u4_dot8_f4(QB, fx0, fx1);         }
        STEP8(q0a.x, q1a.x, 0);
        STEP8(q0a.y, q1a.y, 1);
        STEP8(q0a.z, q1a.z, 2);
        STEP8(q0a.w, q1a.w, 3);
        STEP8(q0b.x, q1b.x, 4);
        STEP8(q0b.y, q1b.y, 5);
        STEP8(q0b.z, q1b.z, 6);
        STEP8(q0b.w, q1b.w, 7);
        #undef STEP8

        float sx = (xsum.x + xsum.y) + (xsum.z + xsum.w);
        acc0 = fma(tv0, sc0, fma(sx, bi0, acc0));
        acc1 = fma(tv1, sc1, fma(sx, bi1, acc1));
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    if (lane == 0u) {
        if (add_r) s0 += (float)aux[r0];
        if (is_bf) ((device bfloat*)Y)[r0] = (bfloat)s0;
        else       ((device float*)Y)[r0]  = s0;
        if (has_r1) {
            if (add_r) s1 += (float)aux[r1];
            if (is_bf) ((device bfloat*)Y)[r1] = (bfloat)s1;
            else       ((device float*)Y)[r1]  = s1;
        }
    }
}

kernel void gemv_mlx4_mb(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    device const uint32_t* wr = W + (uint64_t)r * kw;
    device const bfloat*   sr = S + (uint64_t)r * kg;
    device const bfloat*   br = B + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx4_mb_1r<1u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx4_mb_1r<2u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx4_mb_1r<3u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_mlx4_mb_1r<4u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_mlx4_mb_1r<5u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_mlx4_mb_1r<6u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_mlx4_mb_1r<7u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        default: gemv_mlx4_mb_1r<8u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
    }
}

// MLX Affine Q8_g64 GEMV (B=1..8) — used for MoE router_all [257, 2048]!
template <uint NB>
inline void gemv_mlx8_mb_1r(
    device const bfloat* X,
    device const uchar* wr, device const bfloat* sr, device const bfloat* br,
    device const bfloat* aux, device void* Y,
    uint b0, uint r, constant MlxParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;

    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6;
        float sc = (float)sr[g];
        float bi = (float)br[g];
        uint4 q = *(device const uint4*)(wr + k);
        float4 w0 = float4(as_type<uchar4>(q.x));
        float4 w1 = float4(as_type<uchar4>(q.y));
        float4 w2 = float4(as_type<uchar4>(q.z));
        float4 w3 = float4(as_type<uchar4>(q.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x));
            float4 fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x));
            float4 fx3 = float4(as_type<bfloat4>(x23.y));
            float tv = dot(w0, fx0) + dot(w1, fx1) + dot(w2, fx2) + dot(w3, fx3);
            float4 xs = fx0 + fx1 + fx2 + fx3;
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            a[i] = fma(tv, sc, fma(sx, bi, a[i]));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_mlx8_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const bfloat* S   [[buffer(2)]],
    device const bfloat* B   [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]],
    device void* Y           [[buffer(5)]],
    constant MlxParams& p    [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 6;
    device const uchar*  wr = W + (uint64_t)r * p.K;
    device const bfloat* sr = S + (uint64_t)r * kg;
    device const bfloat* br = B + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx8_mb_1r<1u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx8_mb_1r<2u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx8_mb_1r<3u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_mlx8_mb_1r<4u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_mlx8_mb_1r<5u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_mlx8_mb_1r<6u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_mlx8_mb_1r<7u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        default: gemv_mlx8_mb_1r<8u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
    }
}

// ============================================================================
// 3. Double-Buffered On-The-Fly Dequant MLX4 / MLX8 -> Metal 4.1 NAX GEMM
// ============================================================================

template <int BM>
inline void gemm_mlx4_nax_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;          // 0..63
    uint c_off = (tid & 1u) * 32u;  // 0 or 32 (32 elements = 16 bytes = uint4!)
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            uchar4 b0 = as_type<uchar4>(q.x);
            uchar4 b1 = as_type<uchar4>(q.y);
            uchar4 b2 = as_type<uchar4>(q.z);
            uchar4 b3 = as_type<uchar4>(q.w);
            dst[0] = bfloat4(fma(float4(half4(U4_PAIR_H[b0.x], U4_PAIR_H[b0.y])), sc, bi));
            dst[1] = bfloat4(fma(float4(half4(U4_PAIR_H[b0.z], U4_PAIR_H[b0.w])), sc, bi));
            dst[2] = bfloat4(fma(float4(half4(U4_PAIR_H[b1.x], U4_PAIR_H[b1.y])), sc, bi));
            dst[3] = bfloat4(fma(float4(half4(U4_PAIR_H[b1.z], U4_PAIR_H[b1.w])), sc, bi));
            dst[4] = bfloat4(fma(float4(half4(U4_PAIR_H[b2.x], U4_PAIR_H[b2.y])), sc, bi));
            dst[5] = bfloat4(fma(float4(half4(U4_PAIR_H[b2.z], U4_PAIR_H[b2.w])), sc, bi));
            dst[6] = bfloat4(fma(float4(half4(U4_PAIR_H[b3.x], U4_PAIR_H[b3.y])), sc, bi));
            dst[7] = bfloat4(fma(float4(half4(U4_PAIR_H[b3.z], U4_PAIR_H[b3.w])), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}


// High-Occupancy Double-Buffered MLX4 -> BF16 NAX GEMM (BK=32 -> 8KB TG mem -> 2x occupancy!)
template <int BM>
inline void gemm_mlx4_nax_bk32_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(smW_pair, extents<int32_t, 32, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(smW_pair + 2048, extents<int32_t, 32, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;          // 0..63
    uint c_off = (tid & 1u) * 16u;  // 0 or 16 (16 elements = 8 bytes = uint2!)
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 32u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint2 q = *(device const uint2*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            uchar4 b0 = as_type<uchar4>(q.x);
            uchar4 b1 = as_type<uchar4>(q.y);
            dst[0] = bfloat4(fma(float4(half4(U4_PAIR_H[b0.x], U4_PAIR_H[b0.y])), sc, bi));
            dst[1] = bfloat4(fma(float4(half4(U4_PAIR_H[b0.z], U4_PAIR_H[b0.w])), sc, bi));
            dst[2] = bfloat4(fma(float4(half4(U4_PAIR_H[b1.x], U4_PAIR_H[b1.y])), sc, bi));
            dst[3] = bfloat4(fma(float4(half4(U4_PAIR_H[b1.z], U4_PAIR_H[b1.w])), sc, bi));
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx4_nax_m8(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx4_nax_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

kernel void gemm_mlx4_nax_m32(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx4_nax_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

inline void unpack_u4_8_bf4_m128(uint32_t w, float sc, float bi, threadgroup bfloat4* dst) {
    float4 v0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
    float4 v1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
    dst[0] = bfloat4(fma(v0, sc, bi));
    dst[1] = bfloat4(fma(v1, sc, bi));
}

// Move 37 R4: BK=64 Double-Buffered 16KB 4-SG uint4 bitwise MLX4 NAX (half barriers, 2x load width, 0.000000 diff!)
kernel void gemm_mlx4_nax_m128(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW_pair[8192];
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            unpack_u4_8_bf4_m128(q.x, sc, bi, dst + 0u);
            unpack_u4_8_bf4_m128(q.y, sc, bi, dst + 2u);
            unpack_u4_8_bf4_m128(q.z, sc, bi, dst + 4u);
            unpack_u4_8_bf4_m128(q.w, sc, bi, dst + 6u);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx8_nax_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW_pair[8192];
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(qlo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(qlo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(qlo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(qlo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(qhi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(qhi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(qhi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(qhi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

// ============================================================================
// 4. Gated DeltaNet (30 layers: 16 K heads, 32 V heads, HD=128, conv_dim=8192)
// ============================================================================

struct GdnParams {
    uint32_t B;             // total tokens
    uint32_t toks_per_slot; // B for single-slot, 1 for AR multi-slot, K for batched verify
    uint32_t slot;
    uint32_t row_off;
    uint64_t in_buf_mask;
    uint64_t out_buf_mask;
    uint32_t max_slots;
    uint32_t conv_dim;      // 8192
    uint32_t stride_all;    // 12352
    uint32_t conv_stride;   // 3 * 8192
    uint32_t ssm_stride;    // 32 * 128 * 128
    float eps;              // 1e-6
    uint32_t var_rows;      // bit0=var_rows, bit1=save_ver_gdn, bit2=zero_init_state
    uint32_t stream_off[64];
    uint32_t stream_cnt[64];
    uint32_t tree_fork_pack;  // bytes 0..2 = fd[0..2], byte 3 = n_alt (0..3; 0xFF = use_map commit!)
    uint32_t tree_start_pack; // bytes 0..2 = br_start[0..2], byte 3 = 0
    uint32_t row_map[4];      // 16 byte row indices for non-contiguous commit replay
};

// Grid = (64, n_streams), TG = (128)
// tgid.x: 0..15 = Q (L2-norm * 1/sqrt(128)), 16..31 = K (L2-norm), 32..63 = V (32 heads)
kernel void gdn_conv_silu_qk_norm(
    device const bfloat* qkvzba    [[buffer(0)]], // [B, 12352]
    device const bfloat* conv_in   [[buffer(1)]], // [2*MAX_SLOTS, 3, 8192]
    device bfloat* conv_out        [[buffer(2)]], // [2*MAX_SLOTS, 3, 8192]
    device const bfloat* conv_w    [[buffer(3)]], // [8192, 4]
    device const int32_t* slot_ids [[buffer(4)]], // [B]
    device bfloat* q_out           [[buffer(5)]], // [B, 2048]
    device bfloat* k_out           [[buffer(6)]], // [B, 2048]
    device bfloat* v_out           [[buffer(7)]], // [B, 4096]
    constant GdnParams& p          [[buffer(8)]],
    device bfloat* ver_x           [[buffer(9)]], // optional [B, 8192] when (p.var_rows & 2u)
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    if (ch >= p.conv_dim) return;
    bool is_var = (p.var_rows & 1u) != 0u;
    bool do_save_x = (p.var_rows & 2u) != 0u;
    uint r_start = is_var ? p.stream_off[tgid.y] : (p.row_off + tgid.y * p.toks_per_slot);
    uint r_end   = r_start + (is_var ? p.stream_cnt[tgid.y] : p.toks_per_slot);
    uint slot = (!is_var && p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1ull) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1ull) ? p.max_slots : 0u);

    float w0 = (float)conv_w[ch * 4u + 0u];
    float w1 = (float)conv_w[ch * 4u + 1u];
    float w2 = (float)conv_w[ch * 4u + 2u];
    float w3 = (float)conv_w[ch * 4u + 3u];

    uint64_t ibase = (uint64_t)in_slot * p.conv_stride;
    uint64_t obase = (uint64_t)out_slot * p.conv_stride;
    bool zero_init = (p.var_rows & 4u) != 0u;
    float s0 = zero_init ? 0.0f : (float)conv_in[ibase + 0u * p.conv_dim + ch];
    float s1 = zero_init ? 0.0f : (float)conv_in[ibase + 1u * p.conv_dim + ch];
    float s2 = zero_init ? 0.0f : (float)conv_in[ibase + 2u * p.conv_dim + ch];

    threadgroup float sbuf[4];
    bool is_q = (tgid.x < 16u);
    bool is_k = (tgid.x >= 16u && tgid.x < 32u);
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    uint n_alt = p.tree_fork_pack >> 24;
    bool has_tree = (n_alt > 0u && n_alt <= 3u);
    uint fd0 = p.tree_fork_pack & 0xFFu, fd1 = (p.tree_fork_pack >> 8) & 0xFFu, fd2 = (p.tree_fork_pack >> 16) & 0xFFu;
    uint bs0 = p.tree_start_pack & 0xFFu, bs1 = (p.tree_start_pack >> 8) & 0xFFu, bs2 = (p.tree_start_pack >> 16) & 0xFFu;
    float sf0_0 = s0, sf0_1 = s1, sf0_2 = s2;
    float sf1_0 = s0, sf1_1 = s1, sf1_2 = s2;
    float sf2_0 = s0, sf2_1 = s1, sf2_2 = s2;

    for (uint r = r_start; r < r_end; ++r) {
        if (has_tree) {
            uint ri = r - r_start;
            if (ri == bs0) { s0 = sf0_0; s1 = sf0_1; s2 = sf0_2; }
            else if (n_alt >= 2u && ri == bs1) { s0 = sf1_0; s1 = sf1_1; s2 = sf1_2; }
            else if (n_alt >= 3u && ri == bs2) { s0 = sf2_0; s1 = sf2_1; s2 = sf2_2; }
        }
        bfloat xb = qkvzba[(uint64_t)r * p.stride_all + ch];
        if (do_save_x) ver_x[(uint64_t)r * p.conv_dim + ch] = xb;
        float x = (float)xb;
        float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float act = silu_f32((float)(bfloat)cval);
        s0 = s1; s1 = s2; s2 = x;
        if (has_tree) {
            uint ri = r - r_start;
            if (ri == fd0) { sf0_0 = s0; sf0_1 = s1; sf0_2 = s2; }
            if (n_alt >= 2u && ri == fd1) { sf1_0 = s0; sf1_1 = s1; sf1_2 = s2; }
            if (n_alt >= 3u && ri == fd2) { sf2_0 = s0; sf2_1 = s1; sf2_2 = s2; }
        }

        if (is_q || is_k) {
            float ab = (float)(bfloat)act;
            float ss = block_sum<128>(ab * ab, sbuf, lane, sg);
            float inv = metal::precise::rsqrt(ss + p.eps);
            float ov = ab * inv * (is_q ? q_scale : 1.0f);
            if (is_q) q_out[(uint64_t)r * 2048u + tgid.x * 128u + tid] = (bfloat)ov;
            else      k_out[(uint64_t)r * 2048u + (tgid.x - 16u) * 128u + tid] = (bfloat)ov;
        } else {
            v_out[(uint64_t)r * 4096u + (tgid.x - 32u) * 128u + tid] = (bfloat)act;
        }
    }
    conv_out[obase + 0u * p.conv_dim + ch] = (bfloat)s0;
    conv_out[obase + 1u * p.conv_dim + ch] = (bfloat)s1;
    conv_out[obase + 2u * p.conv_dim + ch] = (bfloat)s2;
}

// Move 37 Wave 1: Parallel-L FIR Causal Conv + SiLU + QK L2-Norm for Prefill (B >= 64, single slot)!
// Grid = (64, ceil(B/32), 1), TG = (128) -> 4,096 TGs at B=2048 (vs 64 serial TGs -> ~18x faster, 100% bit-exact!)
// Writes final 3-tap state to conv_tmp (ver_gdn_x scratch) on the last tile -> copied to conv_out after barrier (zero race!).
kernel void gdn_conv_silu_qk_norm_prefill(
    device const bfloat* qkvzba    [[buffer(0)]], // [B, 12352]
    device const bfloat* conv_in   [[buffer(1)]], // [2*MAX_SLOTS, 3, 8192]
    device bfloat* conv_tmp        [[buffer(2)]], // [3, 8192] scratch for last tile's final state
    device const bfloat* conv_w    [[buffer(3)]], // [8192, 4]
    device bfloat* q_out           [[buffer(4)]], // [B, 2048]
    device bfloat* k_out           [[buffer(5)]], // [B, 2048]
    device bfloat* v_out           [[buffer(6)]], // [B, 4096]
    constant GdnParams& p          [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    uint r_start = tgid.y * 32u;
    if (ch >= p.conv_dim || r_start >= p.B) return;
    uint r_end = min(r_start + 32u, p.B);

    uint in_slot = p.slot + (((p.in_buf_mask >> p.slot) & 1ull) ? p.max_slots : 0u);
    uint64_t ibase = (uint64_t)in_slot * p.conv_stride;

    float w0 = (float)conv_w[ch * 4u + 0u];
    float w1 = (float)conv_w[ch * 4u + 1u];
    float w2 = (float)conv_w[ch * 4u + 2u];
    float w3 = (float)conv_w[ch * 4u + 3u];

    float s0, s1, s2;
    if (r_start == 0u) {
        bool zero_init = (p.var_rows & 4u) != 0u;
        s0 = zero_init ? 0.0f : (float)conv_in[ibase + 0u * p.conv_dim + ch];
        s1 = zero_init ? 0.0f : (float)conv_in[ibase + 1u * p.conv_dim + ch];
        s2 = zero_init ? 0.0f : (float)conv_in[ibase + 2u * p.conv_dim + ch];
    } else {
        s0 = (float)qkvzba[(uint64_t)(r_start - 3u) * p.stride_all + ch];
        s1 = (float)qkvzba[(uint64_t)(r_start - 2u) * p.stride_all + ch];
        s2 = (float)qkvzba[(uint64_t)(r_start - 1u) * p.stride_all + ch];
    }

    threadgroup float sbuf[4];
    bool is_q = (tgid.x < 16u);
    bool is_k = (tgid.x >= 16u && tgid.x < 32u);
    const float q_scale = 0.08838834764831845f;
    const uint chk_r = p.row_off; // >0: save mid-chunk conv state at r+1 == chk_r into conv_tmp[3..5]!

    for (uint r = r_start; r < r_end; ++r) {
        float x = (float)qkvzba[(uint64_t)r * p.stride_all + ch];
        float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float act = silu_f32((float)(bfloat)cval);
        s0 = s1; s1 = s2; s2 = x;
        if (chk_r > 0u && (r + 1u) == chk_r) {
            conv_tmp[3u * p.conv_dim + ch] = (bfloat)s0;
            conv_tmp[4u * p.conv_dim + ch] = (bfloat)s1;
            conv_tmp[5u * p.conv_dim + ch] = (bfloat)s2;
        }

        if (is_q || is_k) {
            float ab = (float)(bfloat)act;
            float ss = block_sum<128>(ab * ab, sbuf, lane, sg);
            float inv = metal::precise::rsqrt(ss + p.eps);
            float ov = ab * inv * (is_q ? q_scale : 1.0f);
            if (is_q) q_out[(uint64_t)r * 2048u + tgid.x * 128u + tid] = (bfloat)ov;
            else      k_out[(uint64_t)r * 2048u + (tgid.x - 16u) * 128u + tid] = (bfloat)ov;
        } else {
            v_out[(uint64_t)r * 4096u + (tgid.x - 32u) * 128u + tid] = (bfloat)act;
        }
    }
    if (r_end == p.B) {
        conv_tmp[0u * p.conv_dim + ch] = (bfloat)s0;
        conv_tmp[1u * p.conv_dim + ch] = (bfloat)s1;
        conv_tmp[2u * p.conv_dim + ch] = (bfloat)s2;
    }
}

// Move 37 R6: 8-rows/TG GDN (g, beta) precompute (8x fewer exp(A_log) & TGs when B >= 64!)
// Grid = (B >= 64 ? ceil(B/8) : B), TG = (32)
kernel void gdn_precompute_gb(
    device const bfloat* qkvzba [[buffer(0)]], // [B, 12352] (b at +12288, a at +12320)
    device const float* A_log   [[buffer(1)]], // [32] F32
    device const bfloat* dt_bias[[buffer(2)]], // [32] BF16
    device float2* gb_out       [[buffer(3)]], // [B, 32] = (g, beta)
    constant GdnParams& p       [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint hv                     [[thread_index_in_threadgroup]]
) {
    if (hv >= 32u) return;
    uint r_per_tg = (p.B >= 64u) ? 8u : 1u;
    uint r0 = tgid * r_per_tg;
    if (r0 >= p.B) return;
    float neg_exp_A = -metal::precise::exp(A_log[hv]);
    float dtb = (float)dt_bias[hv];
    for (uint j = 0u; j < r_per_tg; ++j) {
        uint r = r0 + j;
        if (r >= p.B) break;
        float b_val = (float)qkvzba[(uint64_t)r * p.stride_all + 12288u + hv];
        float a_val = (float)qkvzba[(uint64_t)r * p.stride_all + 12320u + hv];
        float g = metal::precise::exp(neg_exp_A * softplus_f32(a_val + dtb));
        float beta = sigmoid_f32(b_val);
        gb_out[(uint64_t)r * 32u + hv] = float2(g, beta);
    }
}

// Move 37 Wave 1: 4-dv Vectorized Bit-Exact FP32 GDN Recurrence (4x fewer q,k,gb loads + coalesced bfloat4 v/y!)
// Grid = (32, 8, n_streams), TG = (128) (4 SGs x 4 dv/SG = 16 dv/TG, 8 TGs x 16 = 128 dv!)
kernel void gdn_recurrence_f32_4dv(
    device const bfloat* q_in     [[buffer(0)]], // [B, 16, 128]
    device const bfloat* k_in     [[buffer(1)]], // [B, 16, 128]
    device const bfloat* v_in     [[buffer(2)]], // [B, 32, 128]
    device const float2* gb_in    [[buffer(3)]], // [B, 32]
    device const float* ssm_in    [[buffer(4)]], // [2*MAX_SLOTS, 32, 128, 128]
    device float* ssm_out         [[buffer(5)]], // [2*MAX_SLOTS, 32, 128, 128]
    device const int32_t* slot_ids[[buffer(6)]],
    device bfloat* y_out          [[buffer(7)]], // [B, 32, 128] (may be null for commit replay)
    constant GdnParams& p         [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv = (tgid.y * 4u + sg) * 4u;
    if (hv >= 32u || dv >= 128u) return;
    uint hk = hv >> 1;
    uint r_start = (p.var_rows & 1u) ? p.stream_off[tgid.z] : (p.row_off + tgid.z * p.toks_per_slot);
    uint r_cnt   = (p.var_rows & 1u) ? (p.stream_cnt[tgid.z] & 0xFFFFu) : p.toks_per_slot;
    uint r_end   = r_start + r_cnt;
    uint slot = ((p.var_rows & 8u) != 0u) ? (p.stream_cnt[tgid.z] >> 16)
              : ((((p.var_rows & 1u) == 0u) && p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start]);
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1ull) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1ull) ? p.max_slots : 0u);

    uint64_t in_base4  = (((uint64_t)in_slot  * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    uint64_t out_base4 = (((uint64_t)out_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    device const float4* sin4  = (device const float4*)ssm_in;
    device float4*       sout4 = (device float4*)ssm_out;
    bool zero_init = (p.var_rows & 4u) != 0u;
    float4 st0 = zero_init ? float4(0.0f) : sin4[in_base4 + 0u * 32u + lane];
    float4 st1 = zero_init ? float4(0.0f) : sin4[in_base4 + 1u * 32u + lane];
    float4 st2 = zero_init ? float4(0.0f) : sin4[in_base4 + 2u * 32u + lane];
    float4 st3 = zero_init ? float4(0.0f) : sin4[in_base4 + 3u * 32u + lane];

    for (uint r = r_start; r < r_end; ++r) {
        float2 gb = gb_in[(uint64_t)r * 32u + hv];
        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 vv = float4(*(device const bfloat4*)(v_in + (uint64_t)r * 4096u + hv * 128u + dv));

        st0 *= gb.x; st1 *= gb.x; st2 *= gb.x; st3 *= gb.x;
        float d0 = (vv.x - simd_sum(dot(st0, kv))) * gb.y;
        float d1 = (vv.y - simd_sum(dot(st1, kv))) * gb.y;
        float d2 = (vv.z - simd_sum(dot(st2, kv))) * gb.y;
        float d3 = (vv.w - simd_sum(dot(st3, kv))) * gb.y;
        st0 = fma(kv, d0, st0);
        st1 = fma(kv, d1, st1);
        st2 = fma(kv, d2, st2);
        st3 = fma(kv, d3, st3);
        if (y_out != nullptr) {
            float y0 = simd_sum(dot(st0, qv));
            float y1 = simd_sum(dot(st1, qv));
            float y2 = simd_sum(dot(st2, qv));
            float y3 = simd_sum(dot(st3, qv));
            if (lane == 0u) {
                *(device bfloat4*)(y_out + (uint64_t)r * 4096u + hv * 128u + dv) = bfloat4(float4(y0, y1, y2, y3));
            }
        }
    }
    sout4[out_base4 + 0u * 32u + lane] = st0;
    sout4[out_base4 + 1u * 32u + lane] = st1;
    sout4[out_base4 + 2u * 32u + lane] = st2;
    sout4[out_base4 + 3u * 32u + lane] = st3;
}

// Grid = (32, 32, B / toks_per_slot), TG = (128) (4 SGs -> 4 dv rows/TG)
kernel void gdn_recurrence_f32(
    device const bfloat* q_in     [[buffer(0)]], // [B, 16, 128]
    device const bfloat* k_in     [[buffer(1)]], // [B, 16, 128]
    device const bfloat* v_in     [[buffer(2)]], // [B, 32, 128]
    device const float2* gb_in    [[buffer(3)]], // [B, 32]
    device const float* ssm_in    [[buffer(4)]], // [2*MAX_SLOTS, 32, 128, 128]
    device float* ssm_out         [[buffer(5)]], // [2*MAX_SLOTS, 32, 128, 128]
    device const int32_t* slot_ids[[buffer(6)]],
    device bfloat* y_out          [[buffer(7)]], // [B, 32, 128] (may be null for commit replay)
    constant GdnParams& p         [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv = tgid.y * 4u + sg;
    if (hv >= 32u || dv >= 128u) return;
    uint hk = hv >> 1; // repeat_interleave(32 / 16 = 2)
    uint r_start = p.row_off + tgid.z * p.toks_per_slot;
    uint slot = (p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1ull) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1ull) ? p.max_slots : 0u);

    uint64_t in_off4  = (((uint64_t)in_slot  * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    uint64_t out_off4 = (((uint64_t)out_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    bool zero_init = (p.var_rows & 4u) != 0u;
    float4 st = zero_init ? float4(0.0f) : ((device const float4*)ssm_in)[in_off4 + lane];
    uint n_alt = p.tree_fork_pack >> 24;
    bool has_tree = (n_alt > 0u && n_alt <= 3u);
    bool use_map  = (n_alt == 0xFFu);
    uint fd0 = p.tree_fork_pack & 0xFFu, fd1 = (p.tree_fork_pack >> 8) & 0xFFu, fd2 = (p.tree_fork_pack >> 16) & 0xFFu;
    uint bs0 = p.tree_start_pack & 0xFFu, bs1 = (p.tree_start_pack >> 8) & 0xFFu, bs2 = (p.tree_start_pack >> 16) & 0xFFu;
    float4 st_f0 = st, st_f1 = st, st_f2 = st;

    for (uint ri = 0u; ri < p.toks_per_slot; ++ri) {
        uint r = use_map ? ((p.row_map[ri >> 2] >> ((ri & 3u) * 8u)) & 0xFFu) : (r_start + ri);
        if (has_tree) {
            if (ri == bs0) st = st_f0;
            else if (n_alt >= 2u && ri == bs1) st = st_f1;
            else if (n_alt >= 3u && ri == bs2) st = st_f2;
        }
        float2 gb = gb_in[(uint64_t)r * 32u + hv];
        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float vv = (float)v_in[(uint64_t)r * 4096u + hv * 128u + dv];

        st *= gb.x;
        float kv_mem = simd_sum(dot(st, kv));
        float delta = (vv - kv_mem) * gb.y;
        st += kv * delta;
        if (has_tree) {
            if (ri == fd0) st_f0 = st;
            if (n_alt >= 2u && ri == fd1) st_f1 = st;
            if (n_alt >= 3u && ri == fd2) st_f2 = st;
        }
        float y = simd_sum(dot(st, qv));
        if (lane == 0u && y_out != nullptr) {
            y_out[(uint64_t)r * 4096u + hv * 128u + dv] = (bfloat)y;
        }
    }
    ((device float4*)ssm_out)[out_off4 + lane] = st;
}

kernel void gdn_save_conv_x(
    device const bfloat* qkvzba [[buffer(0)]],
    device bfloat* saved_x      [[buffer(1)]],
    constant GdnParams& p       [[buffer(2)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint ch4 = tgid.x * 256u + tid;
    uint r = tgid.y;
    if (r >= p.B || ch4 >= (p.conv_dim >> 2)) return;
    ((device bfloat4*)(saved_x + (uint64_t)r * p.conv_dim))[ch4] =
        ((device const bfloat4*)(qkvzba + (uint64_t)r * p.stride_all))[ch4];
}

kernel void gdn_conv_commit_prefix(
    device const bfloat* saved_x [[buffer(0)]],
    device bfloat* conv_state    [[buffer(1)]],
    constant GdnParams& p        [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    if (ch >= p.conv_dim) return;
    bool ragged = ((p.var_rows & 8u) != 0u);
    uint si     = tgid.y;
    uint slot   = ragged ? (p.stream_cnt[si] >> 16) : p.slot;
    uint r_off  = ragged ? p.stream_off[si] : p.row_off;
    uint r_cnt  = ragged ? (p.stream_cnt[si] & 0xFFFFu) : p.B;
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1ull) ? p.max_slots : 0u);
    uint64_t sbase = (uint64_t)out_slot * p.conv_stride;
    bfloat s0 = conv_state[sbase + 0u * p.conv_dim + ch];
    bfloat s1 = conv_state[sbase + 1u * p.conv_dim + ch];
    bfloat s2 = conv_state[sbase + 2u * p.conv_dim + ch];
    bool use_map = (!ragged && ((p.tree_fork_pack >> 24) == 0xFFu));
    for (uint r = 0u; r < r_cnt; ++r) {
        uint rr = use_map ? ((p.row_map[r >> 2] >> ((r & 3u) * 8u)) & 0xFFu) : (r_off + r);
        s0 = s1; s1 = s2; s2 = saved_x[(uint64_t)rr * p.conv_dim + ch];
    }
    conv_state[sbase + 0u * p.conv_dim + ch] = s0;
    conv_state[sbase + 1u * p.conv_dim + ch] = s1;
    conv_state[sbase + 2u * p.conv_dim + ch] = s2;
}

// Move 37 R6: Zero-Barrier 1-Warp/Head bfloat4 Vectorized GDN Norm+Gate (4 heads/TG -> 4x fewer TGs, 0 barriers!)
// Grid = (8, B), TG = (128)
kernel void gdn_norm_gate(
    device const bfloat* y_in   [[buffer(0)]], // [B, 32, 128]
    device const bfloat* qkvzba [[buffer(1)]], // [B, 12352] (z at +8192)
    device const float* norm_w  [[buffer(2)]], // [128] F32 (1-centered)
    device bfloat* out          [[buffer(3)]], // [B, 4096]
    constant GdnParams& p       [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x * 4u + sg;
    uint r = tgid.y;
    if (hv >= 32u || r >= p.B) return;
    uint off = hv * 128u + lane * 4u;
    float4 yv = float4(*(device const bfloat4*)(y_in + (uint64_t)r * 4096u + off));
    float4 zv = float4(*(device const bfloat4*)(qkvzba + (uint64_t)r * p.stride_all + 8192u + off));
    float4 nw = *(device const float4*)(norm_w + lane * 4u);
    float ss = simd_sum(dot(yv, yv));
    float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
    float4 s = yv * (inv * nw);
    float4 res = float4(
        s.x * silu_f32(zv.x),
        s.y * silu_f32(zv.y),
        s.z * silu_f32(zv.z),
        s.w * silu_f32(zv.w)
    );
    *(device bfloat4*)(out + (uint64_t)r * 4096u + off) = bfloat4(res);
}

// ============================================================================
// 5. Full Attention (16 Q heads, 4 KV heads, HD=256, RoPE=64, output gate)
//    Paged KV pool: [pool_pages, 4, 256, 256] BF16 + page_table [MAX_SLOTS, max_pages]
//    Q0.64 phase-reduced RoPE tables (exact to <4e-7 up to 262,144+ tokens!)
// ============================================================================

constant constexpr uint64_t FA_ROPE_TURNS_Q64[32] = {
    0x28be60db93910600ull, 0x189f0a3c85e18100ull, 0x0ee0e780ee2a8100ull, 0x08fdb50634ad6500ull,
    0x056ee9ce86c0d780ull, 0x0348861db6ff0bc0ull, 0x01fbecf10dbdd0e0ull, 0x0132f00521ab21e0ull,
    0x00b97b348cbc83c0ull, 0x007015edf6892b10ull, 0x0043bba356e4aa54ull, 0x0028ee47da8a4b28ull,
    0x0018bbfcb87996feull, 0x000ef265a1ea1cbeull, 0x00090847242ea910ull, 0x0005754d1a81587full,
    0x00034c6251ecf9e5ull, 0x0001fe421c14f77cull, 0x00013458e2f59024ull, 0x0000ba55468e04e5ull,
    0x00007099b56a9540ull, 0x0000440b458d556aull, 0x0000291e672b1bc5ull, 0x000018d9113ceeedull,
    0x00000f03f853d5b6ull, 0x00000912e5afbd9cull, 0x0000057bb7e91a43ull, 0x00000350430ff7cbull,
    0x000002009a05335dull, 0x00000135c3690ec6ull, 0x000000bb3058f1f0ull, 0x000000711e17cd67ull,
};

constant constexpr uint64_t DF_ROPE_TURNS_Q64[64] = {
    0x28be60db93910600ull, 0x1fac361d1e5fd600ull, 0x189f0a3c85e18100ull, 0x1323c34b67572800ull,
    0x0ee0e780ee2a8100ull, 0x0b90e8b534331680ull, 0x08fdb50634ad6500ull, 0x06fd4441d5b4a100ull,
    0x056ee9ce86c0d780ull, 0x04393f5357047640ull, 0x0348861db6ff0bc0ull, 0x028d64d54fbfa940ull,
    0x01fbecf10dbdd0e0ull, 0x018ad7f3bede8040ull, 0x0132f00521ab21e0ull, 0x00ee9a400cff3318ull,
    0x00b97b348cbc83c0ull, 0x00902fc88682a6c0ull, 0x007015edf6892b10ull, 0x005721a84bd2189cull,
    0x0043bba356e4aa54ull, 0x0034a73a6ec82996ull, 0x0028ee47da8a4b28ull, 0x001fd172f01e681full,
    0x0018bbfcb87996feull, 0x00133a43f2209bbdull, 0x000ef265a1ea1cbeull, 0x000b9e81d93d581eull,
    0x00090847242ea910ull, 0x0007057be5e109beull, 0x0005754d1a81587full, 0x00043e368c4f6f2full,
    0x00034c6251ecf9e5ull, 0x000290650747e15bull, 0x0001fe421c14f77cull, 0x00018ca82b724f2bull,
    0x00013458e2f59024ull, 0x0000efb2c673fbecull, 0x0000ba55468e04e5ull, 0x000090d94db5a213ull,
    0x00007099b56a9540ull, 0x00005788190ecfafull, 0x0000440b458d556aull, 0x000034e521f628dcull,
    0x0000291e672b1bc5ull, 0x00001ff6db8adc47ull, 0x000018d9113ceeedull, 0x00001350df0da61aull,
    0x00000f03f853d5b6ull, 0x00000bac2afa0d76ull, 0x00000912e5afbd9cull, 0x0000070dbd332c80ull,
    0x0000057bb7e91a43ull, 0x00000443339bdb66ull, 0x00000350430ff7cbull, 0x0000029368c06acaull,
    0x000002009a05335dull, 0x0000018e7a84ed96ull, 0x00000135c3690ec6ull, 0x000000f0cc96ab2aull,
    0x000000bb3058f1f0ull, 0x00000091839a32d3ull, 0x000000711e17cd67ull, 0x00000057ef024241ull,
};

inline void rope_sincos_q64(uint32_t pos, uint64_t turns_q64, thread float& c, thread float& s) {
    uint64_t prod = (uint64_t)pos * turns_q64;
    float ang = (float)(prod >> 40) * 3.74507028292392864e-7f;
    c = metal::precise::cos(ang);
    s = metal::precise::sin(ang);
}

struct FaPrepParams {
    uint32_t B, q_heads, kv_heads, head_dim, qkv_dim, max_pages, q_head_major;
    uint32_t has_rope_offset; // 0 = fast text-only (0 extra loads), 1 = apply slot_rope_off[slot]
    float rope_theta, eps;
    uint32_t tree_base_pos;   // 0 = normal (kv_pos = pos_ids[b]); >0 = tree (kv_pos = tree_base_pos + b)
};

// Grid = (20, B), TG = (256)
kernel void fa_qkv_norm_rope_kv_write(
    device const bfloat* qkv            [[buffer(0)]], // [B, 10240]
    device const bfloat* q_norm_w       [[buffer(1)]], // [256] (1-centered)
    device const bfloat* k_norm_w       [[buffer(2)]], // [256] (1-centered)
    device const int32_t* slot_ids      [[buffer(3)]],
    device const uint32_t* pos_ids      [[buffer(4)]],
    device bfloat* q_out                [[buffer(5)]], // [B, 16, 256] or [16, B, 256] or [4, B, 4, 256]
    device bfloat* gate_out             [[buffer(6)]], // [B, 16, 256]
    device bfloat* k_cache              [[buffer(7)]], // [pool_pages, 4, 256, 256]
    device bfloat* v_cache              [[buffer(8)]], // [pool_pages, 4, 256, 256]
    constant FaPrepParams& p            [[buffer(9)]],
    device const uint32_t* page_table   [[buffer(10)]], // [MAX_SLOTS, max_pages]
    device const int32_t* slot_rope_off [[buffer(11)]], // [MAX_SLOTS] (only read when has_rope_offset != 0)
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    uint pos = pos_ids[b];
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (hb < p.q_heads) {
        device const bfloat* qp = qkv + (uint64_t)b * p.qkv_dim + hb * 512u;
        float qv = (float)qp[tid];
        gate_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = qp[256u + tid];
        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = (float)(bfloat)(qv * inv * (float)q_norm_w[tid]);
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = qn;
        if (tid < 64u) {
            uint rpos = pos;
            if (p.has_rope_offset != 0u) {
                int rp = (int)pos + slot_rope_off[(uint)slot_ids[b]];
                rpos = (rp > 0) ? (uint)rp : 0u;
            }
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float c, s;
            rope_sincos_q64(rpos, FA_ROPE_TURNS_Q64[fi], c, s);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t qrow = (p.q_head_major == 2u) ? (((uint64_t)(hb >> 2) * p.B + b) * 4u + (hb & 3u))
                      : (p.q_head_major == 1u) ? ((uint64_t)hb * p.B + b)
                      : ((uint64_t)b * p.q_heads + hb);
        q_out[qrow * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        uint slot = (uint)slot_ids[b];
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 8192u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 8192u + p.kv_heads * 256u + kvh * 256u;
        uint kv_pos = (p.tree_base_pos > 0u) ? (p.tree_base_pos + b) : pos;
        uint pg = page_table[(uint64_t)slot * p.max_pages + (kv_pos >> 8)];
        uint64_t kv_off = ((uint64_t)pg * p.kv_heads + kvh) * 65536ull + (uint64_t)(kv_pos & 255u) * 256u;
        v_cache[kv_off + tid] = vp[tid];
        float kv = (float)kp[tid];
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = (float)(bfloat)(kv * inv * (float)k_norm_w[tid]);
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = kn;
        if (tid < 64u) {
            uint rpos = pos;
            if (p.has_rope_offset != 0u) {
                int rp = (int)pos + slot_rope_off[slot];
                rpos = (rp > 0) ? (uint)rp : 0u;
            }
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float c, s;
            rope_sincos_q64(rpos, FA_ROPE_TURNS_Q64[fi], c, s);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[kv_off + tid] = (bfloat)ov;
    }
}

// Qwen-VL 3D Interleaved M-RoPE Prefill Kernel (mrope_section=[11, 11, 10], rotary_dim=64 -> axis = fi % 3)
// Grid = (20, B), TG = (256)
kernel void fa_qkv_norm_mrope3d_kv_write(
    device const bfloat* qkv          [[buffer(0)]],
    device const bfloat* q_norm_w     [[buffer(1)]],
    device const bfloat* k_norm_w     [[buffer(2)]],
    device const int32_t* slot_ids    [[buffer(3)]],
    device const uint32_t* pos_ids    [[buffer(4)]], // true KV cache positions [B]
    device bfloat* q_out              [[buffer(5)]],
    device bfloat* gate_out           [[buffer(6)]],
    device bfloat* k_cache            [[buffer(7)]], // [pool_pages, 4, 256, 256]
    device bfloat* v_cache            [[buffer(8)]], // [pool_pages, 4, 256, 256]
    constant FaPrepParams& p          [[buffer(9)]],
    device const uint32_t* page_table [[buffer(10)]], // [MAX_SLOTS, max_pages]
    device const int32_t* pos_3d      [[buffer(11)]], // [3, B] row-major (T, H, W)
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (hb < p.q_heads) {
        device const bfloat* qp = qkv + (uint64_t)b * p.qkv_dim + hb * 512u;
        float qv = (float)qp[tid];
        gate_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = qp[256u + tid];
        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = (float)(bfloat)(qv * inv * (float)q_norm_w[tid]);
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = qn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            uint axis = fi % 3u;
            int raw_p = pos_3d[(uint64_t)axis * p.B + b];
            uint rpos = (raw_p > 0) ? (uint)raw_p : 0u;
            float c, s;
            rope_sincos_q64(rpos, FA_ROPE_TURNS_Q64[fi], c, s);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t qrow = (p.q_head_major == 2u) ? (((uint64_t)(hb >> 2) * p.B + b) * 4u + (hb & 3u))
                      : (p.q_head_major == 1u) ? ((uint64_t)hb * p.B + b)
                      : ((uint64_t)b * p.q_heads + hb);
        q_out[qrow * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        uint slot = (uint)slot_ids[b];
        uint kv_pos = pos_ids[b];
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 8192u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 8192u + p.kv_heads * 256u + kvh * 256u;
        uint pg = page_table[(uint64_t)slot * p.max_pages + (kv_pos >> 8)];
        uint64_t kv_off = ((uint64_t)pg * p.kv_heads + kvh) * 65536ull + (uint64_t)(kv_pos & 255u) * 256u;
        v_cache[kv_off + tid] = vp[tid];
        float kv = (float)kp[tid];
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = (float)(bfloat)(kv * inv * (float)k_norm_w[tid]);
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = kn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            uint axis = fi % 3u;
            int raw_p = pos_3d[(uint64_t)axis * p.B + b];
            uint rpos = (raw_p > 0) ? (uint)raw_p : 0u;
            float c, s;
            rope_sincos_q64(rpos, FA_ROPE_TURNS_Q64[fi], c, s);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[kv_off + tid] = (bfloat)ov;
    }
}

struct FaAttnParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, max_pages, _pad0;
    float scale; // 1 / sqrt(256) = 0.0625
    uint32_t tree_base_pos; // 0 = normal causal; >0 = arbitrary 16-node tree at tree_base_pos + [0..B-1]
    uint32_t tree_mask_p[8]; // 16 x uint16_t ancestor bitmasks packed 2 per uint32_t
};

// Decode / Verify SDPA + fused * sigmoid(gate): Grid = (16, B), TG = (256)
kernel void fa_gqa_decode_sdpa_gate(
    device const bfloat* q_in         [[buffer(0)]],
    device const bfloat* gate_in      [[buffer(1)]],
    device const bfloat* k_cache      [[buffer(2)]],
    device const bfloat* v_cache      [[buffer(3)]],
    device const int32_t* slot_ids    [[buffer(4)]],
    device const uint32_t* pos_ids    [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant FaAttnParams& p          [[buffer(7)]],
    device const uint32_t* page_table [[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint slot = (uint)slot_ids[b];
    uint kv_end = pos_ids[b] + 1u;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale;
    float4 q1 = float4(qp[lane * 2u + 1u]) * p.scale;

    device const uint32_t* pt = page_table + (uint64_t)slot * p.max_pages;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    uint prefix_end = (p.tree_base_pos > 0u) ? p.tree_base_pos : kv_end;
    uint n_pg = (prefix_end + 255u) >> 8;
    for (uint pi = 0u; pi < n_pg; ++pi) {
        uint pg = pt[pi];
        uint64_t pbase = ((uint64_t)pg * p.kv_heads + kvh) * 65536ull;
        device const bfloat* kb = k_cache + pbase;
        device const bfloat* vb = v_cache + pbase;
        uint p_end = min(256u, prefix_end - (pi << 8));
        for (uint pos = sg; pos < p_end; pos += 8u) {
            device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
            float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
            float mn = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : fast::exp2((m - mn) * 1.4426950408889634f);
            float beta = fast::exp2((score - mn) * 1.4426950408889634f);
            l = l * alpha + beta; m = mn;
            device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
            o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
            o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
        }
    }
    if (p.tree_base_pos > 0u) {
        uint tmask = (p.tree_mask_p[b >> 1] >> ((b & 1u) * 16u)) & 0xFFFFu;
        for (uint k = sg; k < p.B; k += 8u) {
            if ((tmask >> k) & 1u) {
                uint pos = p.tree_base_pos + k;
                uint pg = pt[pos >> 8];
                uint64_t kv_off = ((uint64_t)pg * p.kv_heads + kvh) * 65536ull + (uint64_t)(pos & 255u) * 256u;
                device const bfloat4* kp = (device const bfloat4*)(k_cache + kv_off);
                float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
                float mn = max(m, score);
                float alpha = (m == -INFINITY) ? 0.0f : fast::exp2((m - mn) * 1.4426950408889634f);
                float beta = fast::exp2((score - mn) * 1.4426950408889634f);
                l = l * alpha + beta; m = mn;
                device const bfloat4* vp = (device const bfloat4*)(v_cache + kv_off);
                o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
                o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
            }
        }
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f;
        float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = fast::exp2((tg_m[s] - gm) * 1.4426950408889634f);
                gl += tg_l[s] * w;
                go0 += tg_o0[s][lane] * w;
                go1 += tg_o1[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint64_t row_off = ((uint64_t)b * p.q_heads + h) * 256u;
        device const bfloat4* gp = (device const bfloat4*)(gate_in + row_off);
        float4 g0 = float4(gp[lane * 2u + 0u]), g1 = float4(gp[lane * 2u + 1u]);
        g0 = float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
        g1 = float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
        device bfloat4* dst = (device bfloat4*)(out + row_off);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l * g0);
        dst[lane * 2u + 1u] = bfloat4(go1 * inv_l * g1);
    }
}

// Direct-Device-Tensor NAX FlashAttention-2 Prefill (BQ=32, BK=64, HD=256, Paged KV)
// Grid = (16, ceil(B / 32)), TG = (128)
kernel void fa_gqa_prefill_nax_gate(
    device bfloat* q_hm               [[buffer(0)]], // [16, B, 256]
    device const bfloat* gate_in      [[buffer(1)]], // [B, 16, 256]
    device bfloat* k_cache            [[buffer(2)]], // [pool_pages, 4, 256, 256]
    device bfloat* v_cache            [[buffer(3)]], // [pool_pages, 4, 256, 256]
    device bfloat* out                [[buffer(4)]], // [B, 16, 256]
    constant FaAttnParams& p          [[buffer(5)]],
    device const uint32_t* page_table [[buffer(6)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(256, 64));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint k_cnt = min(64u, kv_end - k0);
        uint pg = pt[k0 >> 8];
        uint64_t pbase = ((uint64_t)pg * p.kv_heads + kvh) * 65536ull + (uint64_t)(k0 & 255u) * 256u;
        auto mK  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache + pbase, dextents<int32_t, 2>(256, (int32_t)k_cnt));
        auto tVp = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache + pbase, dextents<int32_t, 2>(256, (int32_t)k_cnt));
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * (p.scale * 1.4426950408889634f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float ps = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tVp.slice(0,   0);
        auto mV1 = tVp.slice(128, 0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t off0 = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// Move 37 R6: 4-SG GQA-Grouped (GQA=4: 4 Q-heads x 8 toks = 32 Q rows) BK=128 2-Barrier Direct-Device NAX FlashPrefill D=256 (Paged KV)!
// - 16.1 KB disjoint FP16 smS + BF16 smP -> ONLY 2 barriers per 128-KV-token iteration + 4x K/V reuse + reverse causal wave!
// Grid = (4, ceil(B / 8)), TG = (128)
kernel void fa_gqa_prefill_nax_gqa32_bk128_2b(
    device bfloat* q_gqa              [[buffer(0)]], // [4, B * 4, 256]
    device const bfloat* gate_in      [[buffer(1)]], // [B, 16, 256]
    device bfloat* k_cache            [[buffer(2)]], // [pool_pages, 4, 256, 256]
    device bfloat* v_cache            [[buffer(3)]], // [pool_pages, 4, 256, 256]
    device bfloat* out                [[buffer(4)]], // [B, 16, 256]
    constant FaAttnParams& p          [[buffer(5)]],
    device const uint32_t* page_table [[buffer(6)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint hkv = tgid.x;
    uint n_qb = (p.B + 7u) >> 3;
    if (hkv >= p.kv_heads || tgid.y >= n_qb) return;
    uint r0 = (n_qb - 1u - tgid.y) * 8u; // Longest causal tiles first -> zero tail wave!
    uint rc = min(8u, p.B - r0);
    uint q_rows = rc * 4u;
    uint kv_end = p.start_pos + r0 + rc;

    threadgroup half   smS[32 * 128]; // 8 KB FP16 scores (disjoint from smP -> 2 barriers!)
    threadgroup bfloat smP[32 * 128]; // 8 KB BF16 probs
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any[2][4];

    float reg_m[8], reg_l[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { reg_m[u] = -INFINITY; reg_l[u] = 0.0f; }

    device bfloat* q_base = q_gqa + ((uint64_t)hkv * p.B + r0) * 4ull * 256ull;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(256, 128));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smP, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    for (uint k0 = 0u; k0 < kv_end; k0 += 128u) {
        uint bi = (k0 >> 7) & 1u;
        uint k_cnt = min(128u, kv_end - k0);
        uint pg = pt[k0 >> 8];
        uint64_t pbase = ((uint64_t)pg * p.kv_heads + hkv) * 65536ull + (uint64_t)(k0 & 255u) * 256u;
        auto mK  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache + pbase, dextents<int32_t, 2>(256, (int32_t)k_cnt));
        auto tVp = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache + pbase, dextents<int32_t, 2>(256, (int32_t)k_cnt));
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        opQK.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1] * 128u + (uint)idx[0]] = (half)(cS[i] * scale_log2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_valid = (q_rows == 32u) && (k_cnt == 128u) && (k0 + 127u <= p.start_pos + r0);
        uint any_loc = 0u;
        if (full_valid) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) {
                uint rr = sg + (u << 2);
                uint base = rr * 128u;
                float s0 = (float)smS[base + lane];
                float s1 = (float)smS[base + lane + 32u];
                float s2 = (float)smS[base + lane + 64u];
                float s3 = (float)smS[base + lane + 96u];
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = reg_m[u], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
                float p0 = metal::fast::exp2(s0 - mn);
                float p1 = metal::fast::exp2(s1 - mn);
                float p2 = metal::fast::exp2(s2 - mn);
                float p3 = metal::fast::exp2(s3 - mn);
                float ps = simd_sum((p0 + p1) + (p2 + p3));
                smP[base + lane]       = (bfloat)p0;
                smP[base + lane + 32u] = (bfloat)p1;
                smP[base + lane + 64u] = (bfloat)p2;
                smP[base + lane + 96u] = (bfloat)p3;
                reg_l[u] = reg_l[u] * alpha + ps;
                reg_m[u] = mn;
                if (lane == 0u) sm_alpha[rr] = alpha;
                if (alpha != 1.0f && k0 > 0u) any_loc = 1u;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) {
                uint rr = sg + (u << 2);
                uint base = rr * 128u;
                uint qpos = p.start_pos + r0 + (rr >> 2);
                bool v0 = (rr < q_rows) && (lane        < k_cnt) && (k0 + lane        <= qpos);
                bool v1 = (rr < q_rows) && (lane + 32u  < k_cnt) && (k0 + lane + 32u  <= qpos);
                bool v2 = (rr < q_rows) && (lane + 64u  < k_cnt) && (k0 + lane + 64u  <= qpos);
                bool v3 = (rr < q_rows) && (lane + 96u  < k_cnt) && (k0 + lane + 96u  <= qpos);
                float s0 = v0 ? (float)smS[base + lane]       : -INFINITY;
                float s1 = v1 ? (float)smS[base + lane + 32u] : -INFINITY;
                float s2 = v2 ? (float)smS[base + lane + 64u] : -INFINITY;
                float s3 = v3 ? (float)smS[base + lane + 96u] : -INFINITY;
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = reg_m[u], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
                float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
                float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
                float p2 = v2 ? metal::fast::exp2(s2 - mn) : 0.0f;
                float p3 = v3 ? metal::fast::exp2(s3 - mn) : 0.0f;
                float ps = simd_sum((p0 + p1) + (p2 + p3));
                smP[base + lane]       = (bfloat)p0;
                smP[base + lane + 32u] = (bfloat)p1;
                smP[base + lane + 64u] = (bfloat)p2;
                smP[base + lane + 96u] = (bfloat)p3;
                reg_l[u] = reg_l[u] * alpha + ps;
                reg_m[u] = mn;
                if (lane == 0u) sm_alpha[rr] = alpha;
                if (alpha != 1.0f && k0 > 0u) any_loc = 1u;
            }
        }
        if (lane == 0u) sm_any[bi][sg] = any_loc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sm_any[bi][0] | sm_any[bi][1] | sm_any[bi][2] | sm_any[bi][3]) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tVp.slice(0,   0);
        auto mV1 = tVp.slice(128, 0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) sm_alpha[sg + (u << 2)] = reg_l[u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], qrow = (uint)idx[1];
            uint ro_i = qrow >> 2;
            if (ro_i < rc && col < 128u) {
                uint hq = (hkv << 2) + (qrow & 3u);
                float inv_l = (sm_alpha[qrow] > 0.0f) ? (1.0f / sm_alpha[qrow]) : 0.0f;
                uint64_t off0 = ((uint64_t)(r0 + ro_i) * p.q_heads + hq) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// ============================================================================
// 6. Sparse MoE (256 Experts, Top-8, Inter=512, Shared Inter=512, MLX Q4 g64)
// ============================================================================


struct ArgmaxParams { uint32_t B, V, blocks; };

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* blk_val      [[buffer(1)]],
    device int32_t* blk_idx    [[buffer(2)]],
    constant ArgmaxParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B || tgid.x >= p.blocks) return;
    uint chunk = (p.V + p.blocks - 1u) / p.blocks;
    uint start = tgid.x * chunk;
    uint end = min(start + chunk, p.V);
    device const float* row = logits + (uint64_t)b * p.V;

    float bv = -INFINITY;
    int32_t bi = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > bv) { bv = v; bi = (int32_t)i; }
    }
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int32_t oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int32_t oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) {
            blk_val[(uint64_t)b * p.blocks + tgid.x] = v;
            blk_idx[(uint64_t)b * p.blocks + tgid.x] = idx;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* blk_val [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_ids     [[buffer(2)]],
    constant ArgmaxParams& p    [[buffer(3)]],
    uint b                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (b >= p.B) return;
    device const float* rv = blk_val + (uint64_t)b * p.blocks;
    device const int32_t* ri = blk_idx + (uint64_t)b * p.blocks;
    float bv = (tid < p.blocks) ? rv[tid] : -INFINITY;
    int32_t bi = (tid < p.blocks) ? ri[tid] : 0;
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int32_t oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int32_t oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) out_ids[b] = idx;
    }
}

// Pruned Draft LM Head (B=1): evaluates first V_head rows + last V_tail special tokens -> 3.8x faster MTP draft, 100% lossless!
// Grid = (ceil((V_head + V_tail) / 8), 1), TG = (128) (2 rows/SG, 1 full 64-elem group/lane!)
struct DraftLmParams { uint32_t V_head, V_tail, V_tail_off, K; };
kernel void draft_lm_head_mlx4_b1(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device float* logits_out   [[buffer(4)]], // [V_head + V_tail]
    constant DraftLmParams& p  [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint V_tot = p.V_head + p.V_tail;
    uint num_tiles = (V_tot + 7u) >> 3;
    uint c0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (c0 >= V_tot) return;
    bool has_c1 = (c0 + 1u < V_tot);
    uint c1 = has_c1 ? (c0 + 1u) : c0;
    uint r0 = (c0 < p.V_head) ? c0 : (p.V_tail_off + (c0 - p.V_head));
    uint r1 = (c1 < p.V_head) ? c1 : (p.V_tail_off + (c1 - p.V_head));
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint k = lane * 64u;
    uint g = lane;
    uint ko = k >> 3;

    float sc0 = (float)S[(uint64_t)r0 * kg + g], bi0 = (float)B[(uint64_t)r0 * kg + g];
    float sc1 = (float)S[(uint64_t)r1 * kg + g], bi1 = (float)B[(uint64_t)r1 * kg + g];
    uint4 q0a = *(device const uint4*)(W + (uint64_t)r0 * kw + ko);
    uint4 q0b = *(device const uint4*)(W + (uint64_t)r0 * kw + ko + 4u);
    uint4 q1a = *(device const uint4*)(W + (uint64_t)r1 * kw + ko);
    uint4 q1b = *(device const uint4*)(W + (uint64_t)r1 * kw + ko + 4u);

    device const ulong2* xp = (device const ulong2*)(X + k);
    float tv0 = 0.0f, tv1 = 0.0f;
    float4 xsum = float4(0.0f);
    #define DSTEP8(QA, QB, IDX) {         ulong2 xr = xp[IDX];         float4 fx0 = float4(as_type<bfloat4>(xr.x));         float4 fx1 = float4(as_type<bfloat4>(xr.y));         xsum += fx0 + fx1;         tv0 += u4_dot8_f4(QA, fx0, fx1);         tv1 += u4_dot8_f4(QB, fx0, fx1);     }
    DSTEP8(q0a.x, q1a.x, 0); DSTEP8(q0a.y, q1a.y, 1);
    DSTEP8(q0a.z, q1a.z, 2); DSTEP8(q0a.w, q1a.w, 3);
    DSTEP8(q0b.x, q1b.x, 4); DSTEP8(q0b.y, q1b.y, 5);
    DSTEP8(q0b.z, q1b.z, 6); DSTEP8(q0b.w, q1b.w, 7);
    #undef DSTEP8

    float sx = (xsum.x + xsum.y) + (xsum.z + xsum.w);
    float s0 = simd_sum(fma(tv0, sc0, sx * bi0));
    float s1 = simd_sum(fma(tv1, sc1, sx * bi1));
    if (lane == 0u) {
        logits_out[c0] = s0;
        if (has_c1) logits_out[c1] = s1;
    }
}

struct DraftArgmaxParams { uint32_t V_head, V_tail, V_tail_off, blocks, out_idx; };
kernel void draft_argmax_stage2(
    device const float* blk_val   [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_arr       [[buffer(2)]],
    constant DraftArgmaxParams& p [[buffer(3)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    float bv = (tid < p.blocks) ? blk_val[tid] : -INFINITY;
    int32_t bi = (tid < p.blocks) ? blk_idx[tid] : 0;
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int32_t oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int32_t oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) {
            int32_t real_id = ((uint32_t)idx < p.V_head) ? idx : (int32_t)(p.V_tail_off + ((uint32_t)idx - p.V_head));
            out_arr[p.out_idx] = real_id;
        }
    }
}

struct Bf16GemvParams { uint32_t B, N, K, flags; };

template <uint NB>
inline void gemv_bf16_mb_2r(
    device const bfloat* X, device const bfloat* wr0, device const bfloat* wr1,
    device const bfloat* aux, device void* Y, uint b0, uint r0, uint r1, bool has_r1,
    constant Bf16GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    uint K8 = p.K >> 3;
    device const ulong2* w0p = (device const ulong2*)wr0;
    device const ulong2* w1p = (device const ulong2*)wr1;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 r0v = w0p[k], r1v = w1p[k];
        float4 f0a = float4(as_type<bfloat4>(r0v.x)), f0b = float4(as_type<bfloat4>(r0v.y));
        float4 f1a = float4(as_type<bfloat4>(r1v.x)), f1b = float4(as_type<bfloat4>(r1v.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 xr = ((device const ulong2*)(X + (uint64_t)(b0 + i) * p.K))[k];
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            a0[i] += dot(f0a, x0) + dot(f0b, x1);
            a1[i] += dot(f1a, x0) + dot(f1b, x1);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s0 = simd_sum(a0[i]), s1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)(b0 + i) * p.N + r0;
            if (add_r) s0 += (float)aux[idx0];
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)s0;
            else       ((device float*)Y)[idx0]  = s0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)(b0 + i) * p.N + r1;
                if (add_r) s1 += (float)aux[idx1];
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)s1;
                else       ((device float*)Y)[idx1]  = s1;
            }
        }
    }
}

kernel void gemv_bf16_mb(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* Y           [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint b0 = tgid.y * 8u;
    if (r0 >= p.N || b0 >= p.B) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint nb = min(8u, p.B - b0);
    device const bfloat* wr0 = W + (uint64_t)r0 * p.K;
    device const bfloat* wr1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_mb_2r<1u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 2u: gemv_bf16_mb_2r<2u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 3u: gemv_bf16_mb_2r<3u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 4u: gemv_bf16_mb_2r<4u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 5u: gemv_bf16_mb_2r<5u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 6u: gemv_bf16_mb_2r<6u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 7u: gemv_bf16_mb_2r<7u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        default: gemv_bf16_mb_2r<8u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
    }
}

struct Bf16NaxParams { int32_t M, N, K; uint32_t flags; };
kernel void gemm_bf16_nax_m32(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint num_nx = (uint)((p.N + 63) >> 6);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 64;
    int32_t m0 = (int32_t)tgid.y * 32;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

struct Q8GemvParams { uint32_t M, N, K, flags; };

template <uint NB>
inline void gemv_q8_mb_1r(
    device const bfloat* X, device const char* wr, device const half* sr,
    device const bfloat* aux, device void* Y, uint b0, uint r,
    constant Q8GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float sc = (float)sr[k >> 5];
        uint4 qlo = *(device const uint4*)(wr + k);
        uint4 qhi = *(device const uint4*)(wr + k + 16u);
        float4 w0 = float4(as_type<char4>(qlo.x)), w1 = float4(as_type<char4>(qlo.y));
        float4 w2 = float4(as_type<char4>(qlo.z)), w3 = float4(as_type<char4>(qlo.w));
        float4 w4 = float4(as_type<char4>(qhi.x)), w5 = float4(as_type<char4>(qhi.y));
        float4 w6 = float4(as_type<char4>(qhi.z)), w7 = float4(as_type<char4>(qhi.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
            float tv = dot(w0, float4(as_type<bfloat4>(x01.x))) + dot(w1, float4(as_type<bfloat4>(x01.y)))
                     + dot(w2, float4(as_type<bfloat4>(x23.x))) + dot(w3, float4(as_type<bfloat4>(x23.y)))
                     + dot(w4, float4(as_type<bfloat4>(x45.x))) + dot(w5, float4(as_type<bfloat4>(x45.y)))
                     + dot(w6, float4(as_type<bfloat4>(x67.x))) + dot(w7, float4(as_type<bfloat4>(x67.y)));
            a[i] = fma(tv, sc, a[i]);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_q8_mb(
    device const bfloat* X   [[buffer(0)]],
    device const char* W     [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device void* Y           [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    device const char* wr = W + (uint64_t)r * p.K;
    device const half* sr = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q8_mb_1r<1u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_mb_1r<2u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_mb_1r<3u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_mb_1r<4u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_mb_1r<5u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_mb_1r<6u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_mb_1r<7u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        default: gemv_q8_mb_1r<8u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q8_gu_silu_1r(
    device const bfloat* X, device const char* gw, device const half* gs,
    device const char* uw, device const half* us, device bfloat* Y,
    uint b0, uint r, constant Q8GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float gsc = (float)gs[k >> 5], usc = (float)us[k >> 5];
        device const uint4* gp = (device const uint4*)(gw + k);
        device const uint4* up = (device const uint4*)(uw + k);
        uint4 gq0 = gp[0], gq1 = gp[1];
        uint4 uq0 = up[0], uq1 = up[1];
        float4 g0=float4(as_type<char4>(gq0.x)), g1=float4(as_type<char4>(gq0.y)),
               g2=float4(as_type<char4>(gq0.z)), g3=float4(as_type<char4>(gq0.w)),
               g4=float4(as_type<char4>(gq1.x)), g5=float4(as_type<char4>(gq1.y)),
               g6=float4(as_type<char4>(gq1.z)), g7=float4(as_type<char4>(gq1.w));
        float4 u0=float4(as_type<char4>(uq0.x)), u1=float4(as_type<char4>(uq0.y)),
               u2=float4(as_type<char4>(uq0.z)), u3=float4(as_type<char4>(uq0.w)),
               u4=float4(as_type<char4>(uq1.x)), u5=float4(as_type<char4>(uq1.y)),
               u6=float4(as_type<char4>(uq1.z)), u7=float4(as_type<char4>(uq1.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 xr0 = xp[0], xr1 = xp[1], xr2 = xp[2], xr3 = xp[3];
            float4 x0=float4(as_type<bfloat4>(xr0.x)), x1=float4(as_type<bfloat4>(xr0.y)),
                   x2=float4(as_type<bfloat4>(xr1.x)), x3=float4(as_type<bfloat4>(xr1.y)),
                   x4=float4(as_type<bfloat4>(xr2.x)), x5=float4(as_type<bfloat4>(xr2.y)),
                   x6=float4(as_type<bfloat4>(xr3.x)), x7=float4(as_type<bfloat4>(xr3.y));
            float tg = dot(g0,x0)+dot(g1,x1)+dot(g2,x2)+dot(g3,x3)+dot(g4,x4)+dot(g5,x5)+dot(g6,x6)+dot(g7,x7);
            float tu = dot(u0,x0)+dot(u1,x1)+dot(u2,x2)+dot(u3,x3)+dot(u4,x4)+dot(u5,x5)+dot(u6,x6)+dot(u7,x7);
            ag[i] = fma(tg, gsc, ag[i]);
            au[i] = fma(tu, usc, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]);
        float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

kernel void gemv_q8_gate_up_silu_mb(
    device const bfloat* X   [[buffer(0)]],
    device const char* Wg    [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const char* Wu    [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 5;
    device const char* gw = Wg + (uint64_t)r * p.K, *uw = Wu + (uint64_t)r * p.K;
    device const half* gs = Sg + (uint64_t)r * kg,  *us = Su + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_q8_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default: gemv_q8_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

// ============================================================================

struct PairElemParams { uint32_t n; };
kernel void silu_pair_bf16(
    device const bfloat* g [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],
    device bfloat* out     [[buffer(2)]],
    constant PairElemParams& p [[buffer(3)]],
    uint tid               [[thread_position_in_grid]]
) {
    uint i = tid * 4u;
    if (i >= p.n) return;
    float4 gv = float4(*(device const bfloat4*)(g + i));
    float4 uv = float4(*(device const bfloat4*)(u + i));
    *(device bfloat4*)(out + i) = bfloat4(float4(
        silu_f32(gv.x) * uv.x, silu_f32(gv.y) * uv.y,
        silu_f32(gv.z) * uv.z, silu_f32(gv.w) * uv.w));
}

// Double-buffered Q8_0 (g32) -> BF16 -> Metal 4.1 NAX GEMM (BM x 64 x 64, 16KB TG mem!)
template <int BM>
inline void gemm_q8_nax_impl(
    device bfloat* A, device const char* W, device const half* S,
    device const bfloat* aux, device void* C, constant Q8GemvParams& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5; // group_size = 32!
    uint r_loc = tid >> 1;          // 0..63
    uint c_off = (tid & 1u) * 32u;  // 0 or 32 (exact 1 Q8_0 group!)
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = (k0 + c_off) >> 5;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            device const char* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(float4(as_type<char4>(qlo.x)) * sc);
            dst[1] = bfloat4(float4(as_type<char4>(qlo.y)) * sc);
            dst[2] = bfloat4(float4(as_type<char4>(qlo.z)) * sc);
            dst[3] = bfloat4(float4(as_type<char4>(qlo.w)) * sc);
            dst[4] = bfloat4(float4(as_type<char4>(qhi.x)) * sc);
            dst[5] = bfloat4(float4(as_type<char4>(qhi.y)) * sc);
            dst[6] = bfloat4(float4(as_type<char4>(qhi.z)) * sc);
            dst[7] = bfloat4(float4(as_type<char4>(qhi.w)) * sc);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_q8_nax_m8(
    device bfloat* A [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; gemm_q8_nax_impl<8>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q8_nax_m32(
    device bfloat* A [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; gemm_q8_nax_impl<32>(A, W, S, aux, C, p, smW, tgid, tid); }

// Pruned Draft LM Head NAX (BM=8 or BM=32): evaluates rows [0..V_head-1] + [V_tail_off..V_tot-1]!
struct PrunedLmNaxParams { uint32_t M, V_head, V_tail, V_tail_off, K; };

template <int BM>
inline void draft_lm_nax_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C, constant PrunedLmNaxParams& p, threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint V_tot = p.V_head + p.V_tail;
    uint num_n = (V_tot + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= V_tot || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u;
    uint c_glob = n0 + r_loc;
    bool valid_r = (c_glob < V_tot);
    uint r_real = (c_glob < p.V_head) ? c_glob : (p.V_tail_off + (c_glob - p.V_head));

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_real * kg + g];
            float bi = (float)B_bias[(uint64_t)r_real * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_real * kw + ((k0 + c_off) >> 3));
            uchar4 b0 = as_type<uchar4>(q.x), b1 = as_type<uchar4>(q.y), b2 = as_type<uchar4>(q.z), b3 = as_type<uchar4>(q.w);
            dst[0] = bfloat4(fma(float4(half4(U4_PAIR_H[b0.x], U4_PAIR_H[b0.y])), sc, bi));
            dst[1] = bfloat4(fma(float4(half4(U4_PAIR_H[b0.z], U4_PAIR_H[b0.w])), sc, bi));
            dst[2] = bfloat4(fma(float4(half4(U4_PAIR_H[b1.x], U4_PAIR_H[b1.y])), sc, bi));
            dst[3] = bfloat4(fma(float4(half4(U4_PAIR_H[b1.z], U4_PAIR_H[b1.w])), sc, bi));
            dst[4] = bfloat4(fma(float4(half4(U4_PAIR_H[b2.x], U4_PAIR_H[b2.y])), sc, bi));
            dst[5] = bfloat4(fma(float4(half4(U4_PAIR_H[b2.z], U4_PAIR_H[b2.w])), sc, bi));
            dst[6] = bfloat4(fma(float4(half4(U4_PAIR_H[b3.x], U4_PAIR_H[b3.y])), sc, bi));
            dst[7] = bfloat4(fma(float4(half4(U4_PAIR_H[b3.z], U4_PAIR_H[b3.w])), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < V_tot) C[(uint64_t)row * V_tot + col] = cC[i];
        }
    }
}

kernel void draft_lm_nax_m8(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; draft_lm_nax_impl<8>(A, W, S, B_bias, C, p, smW, tgid, tid); }

kernel void draft_lm_nax_m32(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; draft_lm_nax_impl<32>(A, W, S, B_bias, C, p, smW, tgid, tid); }


struct DraftArgmaxBatchParams {
    uint32_t B, V_head, V_tail, V_tail_off, blocks, stride_a, off_a;
};

kernel void draft_argmax_scatter_batch(
    device const float* blk_val    [[buffer(0)]],
    device const int32_t* blk_idx  [[buffer(1)]],
    device int32_t* tok_out_a      [[buffer(2)]],
    device int32_t* tok_out_b      [[buffer(3)]],
    constant DraftArgmaxBatchParams& p [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    threadgroup float sv[256];
    threadgroup int32_t si[256];
    float best_v = -1e38f;
    int32_t best_i = 0;
    uint base = b * p.blocks;
    for (uint i = tid; i < p.blocks; i += 256u) {
        float v = blk_val[base + i];
        if (v > best_v) { best_v = v; best_i = blk_idx[base + i]; }
    }
    sv[tid] = best_v; si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        int32_t raw = si[0];
        int32_t mapped = ((uint32_t)raw < p.V_head) ? raw : (int32_t)(p.V_tail_off + ((uint32_t)raw - p.V_head));
        tok_out_a[b * p.stride_a + p.off_a] = mapped;
        tok_out_b[b] = mapped;
    }
}

// ============================================================================
// MiMo-V2.6-Distill-Qwen-9B Dense Kernels (BF16 Embed, Fused SwiGLU, BM=16 NAX)
// ============================================================================

struct EmbedBf16Params { uint32_t R, H; };

// Grid = (R), TG = (256)
kernel void embed_gather_bf16(
    device const int32_t* tok_ids [[buffer(0)]],
    device const bfloat*  W       [[buffer(1)]],
    device bfloat*        out     [[buffer(2)]],
    constant EmbedBf16Params& p   [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint r = tgid;
    if (r >= p.R) return;
    uint tok = (uint)tok_ids[r];
    device const ulong2* src = (device const ulong2*)(W + (uint64_t)tok * p.H);
    device ulong2*       dst = (device ulong2*)(out + (uint64_t)r * p.H);
    uint n8 = p.H >> 3; // 8 bfloats per ulong2
    for (uint i = tid; i < n8; i += 256u) {
        dst[i] = src[i];
    }
}

struct MtpNormCatBf16Params { uint32_t R, H; float eps; };

// Grid = (R), TG = (256): RMSNorm(BF16 embed[tok]) || RMSNorm(h_in) -> [R, 2*H]
kernel void mtp_norm_concat_bf16(
    device const int32_t* tok_ids [[buffer(0)]],
    device const bfloat*  emb_w   [[buffer(1)]],
    device const bfloat*  h_in    [[buffer(2)]],
    device const bfloat*  w_emb   [[buffer(3)]],
    device const bfloat*  w_hid   [[buffer(4)]],
    device bfloat*        out2h   [[buffer(5)]],
    constant MtpNormCatBf16Params& p [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint r = tgid;
    if (r >= p.R) return;
    uint tok = (uint)tok_ids[r];
    device const bfloat* ep = emb_w + (uint64_t)tok * p.H;
    device const bfloat* hp = h_in  + (uint64_t)r * p.H;
    device bfloat*       op = out2h + (uint64_t)r * (p.H * 2u);

    float se = 0.0f, sh = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 ev = float4(*(device const bfloat4*)(ep + i));
        float4 hv = float4(*(device const bfloat4*)(hp + i));
        se += dot(ev, ev);
        sh += dot(hv, hv);
    }
    threadgroup float sge[8], sgh[8];
    se = simd_sum(se); sh = simd_sum(sh);
    uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) { sge[sg] = se; sgh[sg] = sh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float ve = (lane < 8u) ? sge[lane] : 0.0f;
        float vh = (lane < 8u) ? sgh[lane] : 0.0f;
        ve = simd_sum(ve); vh = simd_sum(vh);
        if (lane == 0u) {
            sge[0] = rsqrt(ve / (float)p.H + p.eps);
            sgh[0] = rsqrt(vh / (float)p.H + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ie = sge[0], ih = sgh[0];
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 ev = float4(*(device const bfloat4*)(ep + i));
        float4 we = float4(*(device const bfloat4*)(w_emb + i));
        *(device bfloat4*)(op + i) = bfloat4(ev * ie * we);

        float4 hv = float4(*(device const bfloat4*)(hp + i));
        float4 wh = float4(*(device const bfloat4*)(w_hid + i));
        *(device bfloat4*)(op + p.H + i) = bfloat4(hv * ih * wh);
    }
}

// Fused B=1 MLX Q4 (g64) Gate + Up + SiLU*Up (reads x ONCE, writes [I] BF16 directly!)
// Grid = (I / 4), TG = (128): 4 simdgroups, 1 output row pair (gate+up) per simdgroup
struct MlpGateUpParams { uint32_t I, K; };

kernel void mlp_gate_up_silu_mlx4_b1(
    device const bfloat*   x  [[buffer(0)]],
    device const uint32_t* Wg [[buffer(1)]],
    device const bfloat*   Sg [[buffer(2)]],
    device const bfloat*   Bg [[buffer(3)]],
    device const uint32_t* Wu [[buffer(4)]],
    device const bfloat*   Su [[buffer(5)]],
    device const bfloat*   Bu [[buffer(6)]],
    device bfloat*         y  [[buffer(7)]],
    constant MlpGateUpParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint num_t = (p.I + 3u) >> 2;
    uint row = stripe_tile_id(tgid, num_t) * 4u + sg;
    if (row >= p.I) return;
    uint kw = p.K >> 3, kg = p.K >> 6;
    device const uint32_t* wg = Wg + (uint64_t)row * kw;
    device const bfloat*   sgp = Sg + (uint64_t)row * kg;
    device const bfloat*   bgp = Bg + (uint64_t)row * kg;
    device const uint32_t* wu = Wu + (uint64_t)row * kw;
    device const bfloat*   sup = Su + (uint64_t)row * kg;
    device const bfloat*   bup = Bu + (uint64_t)row * kg;

    float ag = 0.0f, au = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6;
        device const ulong2* xp = (device const ulong2*)(x + k);
        ulong2 x01 = xp[0], x23 = xp[1];
        float4 hx0 = float4(as_type<bfloat4>(x01.x));
        float4 hx1 = float4(as_type<bfloat4>(x01.y));
        float4 hx2 = float4(as_type<bfloat4>(x23.x));
        float4 hx3 = float4(as_type<bfloat4>(x23.y));
        float4 xs = (hx0 + hx1) + (hx2 + hx3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);

        uint2 qg = *(device const uint2*)(wg + (k >> 3));
        uchar4 glo = as_type<uchar4>(qg.x), ghi = as_type<uchar4>(qg.y);
        float4 hg0 = float4(half4(U4_PAIR_H[glo.x], U4_PAIR_H[glo.y]));
        float4 hg1 = float4(half4(U4_PAIR_H[glo.z], U4_PAIR_H[glo.w]));
        float4 hg2 = float4(half4(U4_PAIR_H[ghi.x], U4_PAIR_H[ghi.y]));
        float4 hg3 = float4(half4(U4_PAIR_H[ghi.z], U4_PAIR_H[ghi.w]));
        float tg = (dot(hg0, hx0) + dot(hg1, hx1)) + (dot(hg2, hx2) + dot(hg3, hx3));
        ag = fma(tg, (float)sgp[g], fma(sx, (float)bgp[g], ag));

        uint2 qu = *(device const uint2*)(wu + (k >> 3));
        uchar4 ulo = as_type<uchar4>(qu.x), uhi = as_type<uchar4>(qu.y);
        float4 hu0 = float4(half4(U4_PAIR_H[ulo.x], U4_PAIR_H[ulo.y]));
        float4 hu1 = float4(half4(U4_PAIR_H[ulo.z], U4_PAIR_H[ulo.w]));
        float4 hu2 = float4(half4(U4_PAIR_H[uhi.x], U4_PAIR_H[uhi.y]));
        float4 hu3 = float4(half4(U4_PAIR_H[uhi.z], U4_PAIR_H[uhi.w]));
        float tu = (dot(hu0, hx0) + dot(hu1, hx1)) + (dot(hu2, hx2) + dot(hu3, hx3));
        au = fma(tu, (float)sup[g], fma(sx, (float)bup[g], au));
    }
    float gv = (float)(bfloat)simd_sum(ag);
    float uv = (float)(bfloat)simd_sum(au);
    if (lane == 0u) y[row] = (bfloat)(silu_f32(gv) * uv);
}

// Row-wise SiLU(gu[r, 0..I-1]) * gu[r, I..2I-1] -> act[r, 0..I-1]
struct SiluRowsParams { uint32_t M, I; };

kernel void silu_pair_rows_bf16(
    device const bfloat* gu  [[buffer(0)]],
    device bfloat*       act [[buffer(1)]],
    constant SiluRowsParams& p [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]]
) {
    uint i = tid.x * 4u, r = tid.y;
    if (i >= p.I || r >= p.M) return;
    device const bfloat* row = gu + (uint64_t)r * (p.I * 2u);
    float4 gv = float4(*(device const bfloat4*)(row + i));
    float4 uv = float4(*(device const bfloat4*)(row + p.I + i));
    *(device bfloat4*)(act + (uint64_t)r * p.I + i) = bfloat4(float4(
        silu_f32(gv.x) * uv.x, silu_f32(gv.y) * uv.y,
        silu_f32(gv.z) * uv.z, silu_f32(gv.w) * uv.w));
}

// BM=16 NAX kernels (zero padding waste for B=9..16 verify, c4 MTP K=2/3, and DFlash B=16!)
kernel void gemm_mlx4_nax_m16(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; gemm_mlx4_nax_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_q8_nax_m16(
    device bfloat* A [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; gemm_q8_nax_impl<16>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void draft_lm_nax_m16(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; draft_lm_nax_impl<16>(A, W, S, B_bias, C, p, smW, tgid, tid); }


// ============================================================================
// Exp 2: High-Throughput BM=128 BN=128 8-SG NAX Prefill + G64 Multi-Batch GEMV
// ============================================================================

// BM=128, BN=128, BK=64, 8 simdgroups (256 threads), 16KB single-buffered smW (2x A reuse, 2x NAX!)
// Grid = (ceil(N/128), ceil(M/128)), TG = (256)
kernel void gemm_mlx4_nax_m128_n128(
    device bfloat* A              [[buffer(0)]],
    device const uint32_t* W      [[buffer(1)]],
    device const bfloat* S        [[buffer(2)]],
    device const bfloat* B_bias   [[buffer(3)]],
    device const bfloat* aux      [[buffer(4)]],
    device void* C                [[buffer(5)]],
    constant MlxParams& p         [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 127u) >> 7;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 128u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW[8192]; // 128 x 64 BF16 = 16 KB
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 64, 128>, tensor_inline>(smW, extents<int32_t, 64, 128>());

    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;          // 0..127
    uint c_off = (tid & 1u) * 32u;  // 0 or 32
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            uchar4 b0 = as_type<uchar4>(q.x);
            uchar4 b1 = as_type<uchar4>(q.y);
            uchar4 b2 = as_type<uchar4>(q.z);
            uchar4 b3 = as_type<uchar4>(q.w);
            dst[0] = bfloat4(fma(float4(half4(U4_PAIR_H[b0.x], U4_PAIR_H[b0.y])), sc, bi));
            dst[1] = bfloat4(fma(float4(half4(U4_PAIR_H[b0.z], U4_PAIR_H[b0.w])), sc, bi));
            dst[2] = bfloat4(fma(float4(half4(U4_PAIR_H[b1.x], U4_PAIR_H[b1.y])), sc, bi));
            dst[3] = bfloat4(fma(float4(half4(U4_PAIR_H[b1.z], U4_PAIR_H[b1.w])), sc, bi));
            dst[4] = bfloat4(fma(float4(half4(U4_PAIR_H[b2.x], U4_PAIR_H[b2.y])), sc, bi));
            dst[5] = bfloat4(fma(float4(half4(U4_PAIR_H[b2.z], U4_PAIR_H[b2.w])), sc, bi));
            dst[6] = bfloat4(fma(float4(half4(U4_PAIR_H[b3.x], U4_PAIR_H[b3.y])), sc, bi));
            dst[7] = bfloat4(fma(float4(half4(U4_PAIR_H[b3.z], U4_PAIR_H[b3.w])), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

// Fast G64 Multi-Batch GEMV (M=2..8, K % 2048 == 0): 1 full 64-elem group/lane, u4_dot8_f4, ZERO LUT/TG!
// Grid = (ceil(N/4), 1), TG = (128) (4 SGs = 4 rows/TG)
template <uint NB>
inline void gemv_mlx4_g64_mb_impl(
    device const bfloat* X,
    device const uint32_t* W, device const bfloat* S, device const bfloat* B,
    device const bfloat* aux, device void* Y,
    constant MlxParams& p, uint row, uint lane
) {
    uint kw = p.K >> 3, kg = p.K >> 6;
    device const uint32_t* wp = W + (uint64_t)row * kw;
    device const bfloat*   sp = S + (uint64_t)row * kg;
    device const bfloat*   bp = B + (uint64_t)row * kg;

    float acc[NB];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < NB; ++m) acc[m] = 0.0f;

    for (uint k = lane * 64u; k < p.K; k += 2048u) {
        uint g = k >> 6;
        uint ko = k >> 3;
        float sc = (float)sp[g], bi = (float)bp[g];
        uint4 qa = *(device const uint4*)(wp + ko);
        uint4 qb = *(device const uint4*)(wp + ko + 4u);

        #pragma clang loop unroll(full)
        for (uint m = 0u; m < NB; ++m) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)m * p.K + k);
            float tv = 0.0f;
            float4 xsum = float4(0.0f);
            #define S8(Q, IDX) { \
                ulong2 xr = xp[IDX]; \
                float4 fx0 = float4(as_type<bfloat4>(xr.x)); \
                float4 fx1 = float4(as_type<bfloat4>(xr.y)); \
                xsum += fx0 + fx1; \
                tv += u4_dot8_f4(Q, fx0, fx1); \
            }
            S8(qa.x, 0); S8(qa.y, 1); S8(qa.z, 2); S8(qa.w, 3);
            S8(qb.x, 4); S8(qb.y, 5); S8(qb.z, 6); S8(qb.w, 7);
            #undef S8
            float sx = (xsum.x + xsum.y) + (xsum.z + xsum.w);
            acc[m] = fma(tv, sc, fma(sx, bi, acc[m]));
        }
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < NB; ++m) {
        float val = simd_sum(acc[m]);
        if (lane == 0u) {
            uint64_t off = (uint64_t)m * p.N + row;
            if (add_r) val += (float)aux[off];
            if (is_bf) ((device bfloat*)Y)[off] = (bfloat)val;
            else       ((device float*)Y)[off]  = val;
        }
    }
}

kernel void gemv_mlx4_g64_mb(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_t = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid, num_t) * 4u + sg;
    if (row >= p.N) return;
    switch (p.M) {
        case 2u: gemv_mlx4_g64_mb_impl<2u>(X, W, S, B, aux, Y, p, row, lane); break;
        case 3u: gemv_mlx4_g64_mb_impl<3u>(X, W, S, B, aux, Y, p, row, lane); break;
        case 4u: gemv_mlx4_g64_mb_impl<4u>(X, W, S, B, aux, Y, p, row, lane); break;
        case 5u: gemv_mlx4_g64_mb_impl<5u>(X, W, S, B, aux, Y, p, row, lane); break;
        case 6u: gemv_mlx4_g64_mb_impl<6u>(X, W, S, B, aux, Y, p, row, lane); break;
        case 7u: gemv_mlx4_g64_mb_impl<7u>(X, W, S, B, aux, Y, p, row, lane); break;
        default: gemv_mlx4_g64_mb_impl<8u>(X, W, S, B, aux, Y, p, row, lane); break;
    }
}


struct Topk16Params { uint32_t B, V, chunks; };

kernel void topk16_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int32_t* part_ids   [[buffer(2)]],
    constant Topk16Params& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * 16u;
    for (uint k = 0u; k < 16u; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

kernel void topk16_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    constant Topk16Params& p       [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * 16u;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[3]) {
            if (v > lv[0])      { lv[3]=lv[2]; li[3]=li[2]; lv[2]=lv[1]; li[2]=li[1]; lv[1]=lv[0]; li[1]=li[0]; lv[0]=v; li[0]=id; }
            else if (v > lv[1]) { lv[3]=lv[2]; li[3]=li[2]; lv[2]=lv[1]; li[2]=li[1]; lv[1]=v; li[1]=id; }
            else if (v > lv[2]) { lv[3]=lv[2]; li[3]=li[2]; lv[2]=v; li[2]=id; }
            else                { lv[3]=v; li[3]=id; }
        }
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    for (uint k = 0u; k < 16u; ++k) {
        float mv = (ptr < 4u) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < 4u) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { out_vals[(uint64_t)b * 16u + k] = mv; out_ids[(uint64_t)b * 16u + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < 4u && li[ptr] == si[0]) ++ptr;
    }
}

struct DFlashConcatParams { uint32_t B, H; };
kernel void dflash_concat8_bf16(
    device const bfloat* h0 [[buffer(0)]],
    device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]],
    device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]],
    device const bfloat* h5 [[buffer(5)]],
    device const bfloat* h6 [[buffer(6)]],
    device const bfloat* h7 [[buffer(7)]],
    device bfloat* out      [[buffer(8)]],
    constant DFlashConcatParams& p [[buffer(9)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (8u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)tgid * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)tgid * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)tgid * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)tgid * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)tgid * p.H);
    device const bfloat4* s5 = (device const bfloat4*)(h5 + (uint64_t)tgid * p.H);
    device const bfloat4* s6 = (device const bfloat4*)(h6 + (uint64_t)tgid * p.H);
    device const bfloat4* s7 = (device const bfloat4*)(h7 + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i];
        d[4u*H4+i]=s4[i]; d[5u*H4+i]=s5[i]; d[6u*H4+i]=s6[i]; d[7u*H4+i]=s7[i];
    }
}

// Move 37 Wave 2C: Batched Multi-Stream DFlash Tap Gather (gathers arbitrary rows across all active streams in 1 pass!)
kernel void dflash_concat8_gather(
    device const bfloat* h0 [[buffer(0)]],
    device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]],
    device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]],
    device const bfloat* h5 [[buffer(5)]],
    device const bfloat* h6 [[buffer(6)]],
    device const bfloat* h7 [[buffer(7)]],
    device const uint32_t* src_rows [[buffer(8)]],
    device bfloat* out      [[buffer(9)]],
    constant DFlashConcatParams& p [[buffer(10)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint sr = src_rows[tgid];
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (8u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)sr * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)sr * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)sr * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)sr * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)sr * p.H);
    device const bfloat4* s5 = (device const bfloat4*)(h5 + (uint64_t)sr * p.H);
    device const bfloat4* s6 = (device const bfloat4*)(h6 + (uint64_t)sr * p.H);
    device const bfloat4* s7 = (device const bfloat4*)(h7 + (uint64_t)sr * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i];
        d[4u*H4+i]=s4[i]; d[5u*H4+i]=s5[i]; d[6u*H4+i]=s6[i]; d[7u*H4+i]=s7[i];
    }
}


// ============================================================================
// Wave 2: Native z-lab/Qwen3.5-9B-DFlash (Block-16, 32Q/8KV, HD=128, Ring=4096)
// ============================================================================

struct DfIngestParams {
    uint32_t cnt, slot, start_pos, ring_size, kv_heads;
    float rope_theta, eps;
};

// Grid = (kv_heads=8, cnt), TG = (128): k_norm + full 128-dim NeoX RoPE -> write df_k_ring & df_v_ring
kernel void dflash_kv_ingest_ring(
    device const bfloat* k_in     [[buffer(0)]], // [cnt, 1024]
    device const bfloat* v_in     [[buffer(1)]], // [cnt, 1024]
    device const bfloat* k_norm   [[buffer(2)]], // [128]
    device bfloat*       k_ring   [[buffer(3)]], // [MAX_SLOTS, ring_size, 8, 128]
    device bfloat*       v_ring   [[buffer(4)]], // [MAX_SLOTS, ring_size, 8, 128]
    constant DfIngestParams& p    [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint kvh = tgid.x, r = tgid.y;
    if (kvh >= p.kv_heads || r >= p.cnt) return;
    uint pos = p.start_pos + r;
    uint rp  = pos & (p.ring_size - 1u);
    uint64_t src_off = ((uint64_t)r * p.kv_heads + kvh) * 128u;
    uint64_t dst_off = (((uint64_t)p.slot * p.ring_size + rp) * p.kv_heads + kvh) * 128u;

    v_ring[dst_off + tid] = v_in[src_off + tid];

    float val = (float)k_in[src_off + tid];
    threadgroup float sbuf[4];
    float ss = block_sum<128>(val * val, sbuf, tid & 31u, tid >> 5);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    float xn = val * inv * (float)k_norm[tid];

    threadgroup float x_sh[128];
    x_sh[tid] = xn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Full 128-dim NeoX RoPE (half-split: pair tid with tid +/- 64, Q0.64 exact!)
    uint d = tid & 63u;
    float c, s;
    rope_sincos_q64(pos, DF_ROPE_TURNS_Q64[d], c, s);
    float out_v = (tid < 64u) ? (x_sh[d] * c - x_sh[d + 64u] * s)
                              : (x_sh[d] * s + x_sh[d + 64u] * c);
    k_ring[dst_off + tid] = (bfloat)out_v;
}

// Move 37 Wave 2C: Batched Multi-Stream DFlash KV Ring Ingest (4x less Q4 DRAM in c4!)
kernel void dflash_kv_ingest_ring_batch(
    device const bfloat*   k_in     [[buffer(0)]], // [cnt, 1024]
    device const bfloat*   v_in     [[buffer(1)]], // [cnt, 1024]
    device const bfloat*   k_norm   [[buffer(2)]], // [128]
    device const int32_t*  slot_ids [[buffer(3)]], // [cnt]
    device const uint32_t* pos_ids  [[buffer(4)]], // [cnt]
    device bfloat*         k_ring   [[buffer(5)]], // [MAX_SLOTS, ring_size, 8, 128]
    device bfloat*         v_ring   [[buffer(6)]], // [MAX_SLOTS, ring_size, 8, 128]
    constant DfIngestParams& p      [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint kvh = tgid.x, r = tgid.y;
    if (kvh >= p.kv_heads || r >= p.cnt) return;
    uint slot = (uint)slot_ids[r];
    uint pos  = pos_ids[r];
    uint rp   = pos & (p.ring_size - 1u);
    uint64_t src_off = ((uint64_t)r * p.kv_heads + kvh) * 128u;
    uint64_t dst_off = (((uint64_t)slot * p.ring_size + rp) * p.kv_heads + kvh) * 128u;

    v_ring[dst_off + tid] = v_in[src_off + tid];

    float val = (float)k_in[src_off + tid];
    threadgroup float sbuf[4];
    float ss = block_sum<128>(val * val, sbuf, tid & 31u, tid >> 5);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    float xn = val * inv * (float)k_norm[tid];

    threadgroup float x_sh[128];
    x_sh[tid] = xn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tid & 63u;
    float c, s;
    rope_sincos_q64(pos, DF_ROPE_TURNS_Q64[d], c, s);
    float out_v = (tid < 64u) ? (x_sh[d] * c - x_sh[d + 64u] * s)
                              : (x_sh[d] * s + x_sh[d + 64u] * c);
    k_ring[dst_off + tid] = (bfloat)out_v;
}

struct DfBlkPrepParams {
    uint32_t B_tot, BS, q_heads, kv_heads, qkv_dim;
    float rope_theta, eps;
};

// Grid = (q_heads + kv_heads = 40, B_tot), TG = (128): split qkv [B_tot, 6144], qk_norm + 128-dim RoPE -> df_q, df_k, df_v
kernel void dflash_blk_qk_norm_rope(
    device const bfloat*   qkv      [[buffer(0)]], // [B_tot, 6144] = q(4096) + k(1024) + v(1024)
    device const bfloat*   q_norm   [[buffer(1)]], // [128]
    device const bfloat*   k_norm   [[buffer(2)]], // [128]
    device const uint32_t* pos_ids  [[buffer(3)]], // [B_tot]
    device bfloat*         q_out    [[buffer(4)]], // [B_tot, 4096]
    device bfloat*         k_out    [[buffer(5)]], // [B_tot, 1024]
    device bfloat*         v_out    [[buffer(6)]], // [B_tot, 1024]
    constant DfBlkPrepParams& p     [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B_tot || hb >= p.q_heads + p.kv_heads) return;
    uint pos = pos_ids[b];
    uint q_dim = p.q_heads * 128u;
    uint kv_dim = p.kv_heads * 128u;
    device const bfloat* row = qkv + (uint64_t)b * p.qkv_dim;

    bool is_q = (hb < p.q_heads);
    uint h = is_q ? hb : (hb - p.q_heads);
    device const bfloat* src = is_q ? (row + h * 128u) : (row + q_dim + h * 128u);
    device const bfloat* nw  = is_q ? q_norm : k_norm;
    if (!is_q) {
        v_out[((uint64_t)b * p.kv_heads + h) * 128u + tid] = row[q_dim + kv_dim + h * 128u + tid];
    }

    float val = (float)src[tid];
    threadgroup float sbuf[4];
    float ss = block_sum<128>(val * val, sbuf, tid & 31u, tid >> 5);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    float xn = val * inv * (float)nw[tid];

    threadgroup float x_sh[128];
    x_sh[tid] = xn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tid & 63u;
    float c, s;
    rope_sincos_q64(pos, DF_ROPE_TURNS_Q64[d], c, s);
    float out_v = (tid < 64u) ? (x_sh[d] * c - x_sh[d + 64u] * s)
                              : (x_sh[d] * s + x_sh[d + 64u] * c);
    if (is_q) q_out[((uint64_t)b * p.q_heads + h) * 128u + tid] = (bfloat)out_v;
    else      k_out[((uint64_t)b * p.kv_heads + h) * 128u + tid] = (bfloat)out_v;
}

struct DfSdpaParams {
    uint32_t B_tot, BS, q_heads, kv_heads, ring_size;
    float scale;
};

// Grid = (q_heads=32, B_tot), TG = (128): Non-causal GQA SDPA over [ctx_ring(0..ctx_len-1); blk_kv(0..BS-1)]
// 4 simdgroups cooperatively split KV positions, then merge online softmax in threadgroup mem!
kernel void dflash_noncausal_sdpa(
    device const bfloat*   q_in      [[buffer(0)]], // [B_tot, 32, 128]
    device const bfloat*   k_blk     [[buffer(1)]], // [B_tot, 8, 128]
    device const bfloat*   v_blk     [[buffer(2)]], // [B_tot, 8, 128]
    device const bfloat*   k_ring    [[buffer(3)]], // [MAX_SLOTS, ring_size, 8, 128]
    device const bfloat*   v_ring    [[buffer(4)]], // [MAX_SLOTS, ring_size, 8, 128]
    device const int32_t*  slot_ids  [[buffer(5)]], // [B_tot]
    device const uint32_t* ctx_lens  [[buffer(6)]], // [B_tot] (total context tokens before block)
    device bfloat*         out       [[buffer(7)]], // [B_tot, 32, 128]
    constant DfSdpaParams& p         [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x, b = tgid.y;
    if (qh >= p.q_heads || b >= p.B_tot) return;
    uint kvh = qh / (p.q_heads / p.kv_heads);
    uint slot = (uint)slot_ids[b];
    uint raw_ctx = ctx_lens[b];
    uint ctx_tot = raw_ctx & 0x7FFFFu;
    uint ctx_win = min(raw_ctx >> 19, p.ring_size);
    uint ctx_start = ctx_tot - ctx_win;
    uint bs = p.BS & 0xFFFFu;
    bool out_h = (p.BS & 0x10000u) != 0u;
    uint stream_idx = b / bs;
    uint blk_base = stream_idx * bs;
    uint tot_kv = ctx_win + bs;

    // Each lane holds 4 dims of Q (32 lanes * 4 = 128 dims!)
    float4 qv = float4(*(device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + qh) * 128u + lane * 4u)) * p.scale;

    float4 acc = float4(0.0f);
    float m_max = -1e38f;
    float l_sum = 0.0f;

    uint64_t ring_base = (uint64_t)slot * p.ring_size;
    for (uint t = sg; t < tot_kv; t += 4u) {
        device const bfloat* kp;
        device const bfloat* vp;
        if (t < ctx_win) {
            uint rp = (ctx_start + t) & (p.ring_size - 1u);
            uint64_t roff = ((ring_base + rp) * p.kv_heads + kvh) * 128u + lane * 4u;
            kp = k_ring + roff;
            vp = v_ring + roff;
        } else {
            uint br = blk_base + (t - ctx_win);
            uint64_t boff = ((uint64_t)br * p.kv_heads + kvh) * 128u + lane * 4u;
            kp = k_blk + boff;
            vp = v_blk + boff;
        }
        float4 kv = float4(*(device const bfloat4*)kp);
        float sc = simd_sum(dot(qv, kv));
        float new_m = max(m_max, sc);
        float e_old = metal::fast::exp(m_max - new_m);
        float e_new = metal::fast::exp(sc - new_m);
        float4 vv = float4(*(device const bfloat4*)vp);
        acc = acc * e_old + vv * e_new;
        l_sum = l_sum * e_old + e_new;
        m_max = new_m;
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_acc[4][32];
    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    sm_acc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float4 ga = float4(0.0f);
        float gl = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            if (sm_l[i] > 0.0f) {
                float w = metal::fast::exp(sm_m[i] - gm);
                ga += sm_acc[i][lane] * w;
                gl += sm_l[i] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint64_t o_off = ((uint64_t)b * p.q_heads + qh) * 128u + lane * 4u;
        if (out_h) *(device half4*)((device half*)out + o_off) = half4(ga * inv_l);
        else       *(device bfloat4*)(out + o_off) = bfloat4(ga * inv_l);
    }
}

struct DfGatherParams { uint32_t S, BS, H; };

// Gather prediction rows [1..BS-1] from each stream's [BS, H] block -> [S * (BS-1), H]
kernel void dflash_gather_pred(
    device const bfloat* x_in   [[buffer(0)]],
    device bfloat*       x_out  [[buffer(1)]],
    constant DfGatherParams& p  [[buffer(2)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint K = p.BS - 1u;
    uint out_row = tgid.x;
    if (out_row >= p.S * K) return;
    uint s = out_row / K;
    uint k = out_row - s * K;
    uint in_row = s * p.BS + 1u + k;
    device const ulong2* src = (device const ulong2*)(x_in  + (uint64_t)in_row * p.H);
    device ulong2*       dst = (device ulong2*)(x_out + (uint64_t)out_row * p.H);
    uint n8 = p.H >> 3;
    for (uint i = tid; i < n8; i += 256u) dst[i] = src[i];
}


// ============================================================================
// Wave 3 (Move 37): Half Magic-FP16 NAX + Split-K NAX + Q4_0 DFlash NAX!
// ============================================================================

struct ConvHalfParams { uint32_t n4; };
kernel void bf16_to_half_vec(
    device const bfloat4* src [[buffer(0)]],
    device half4*         dst [[buffer(1)]],
    constant ConvHalfParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.n4) return;
    dst[tid] = half4(float4(src[tid]));
}

// Exact full-precision FP16 U4_PAIR_H unpack (10-bit mantissa, zero catastrophic cancellation!)
inline void unpack8_exact_h4(uint p32, half sc, half bi, thread half4& out0, thread half4& out1) {
    uchar4 b = as_type<uchar4>(p32);
    out0 = fma(half4(U4_PAIR_H[b.x], U4_PAIR_H[b.y]), sc, bi);
    out1 = fma(half4(U4_PAIR_H[b.z], U4_PAIR_H[b.w]), sc, bi);
}

// Half Magic-FP16 MLX4 NAX (BM x 64 x 64, 10-bit mantissa = 8x more precise than BF16, faster!)
template <int BM>
inline void gemm_mlx4_hnax_impl(
    device half* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p,
    threadgroup half* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup half4* dst = (threadgroup half4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float scf = (float)S[(uint64_t)r_glob * kg + g];
            float bif = (float)B_bias[(uint64_t)r_glob * kg + g];
            half sc = (half)scf, bi = (half)bif;
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            half4 h0, h1;
            unpack8_exact_h4(q.x, sc, bi, h0, h1); dst[0] = h0; dst[1] = h1;
            unpack8_exact_h4(q.y, sc, bi, h0, h1); dst[2] = h0; dst[3] = h1;
            unpack8_exact_h4(q.z, sc, bi, h0, h1); dst[4] = h0; dst[5] = h1;
            unpack8_exact_h4(q.w, sc, bi, h0, h1); dst[6] = h0; dst[7] = h1;
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx4_hnax_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_mlx4_hnax_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_hnax_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_mlx4_hnax_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_hnax_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_mlx4_hnax_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_hnax_m64(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_mlx4_hnax_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// Double-buffered Half NAX BM=128 (c0 + c1), BN=64, BK=64 -> 1 barrier/K-iter, pure FP16 unpack8_exact_h4!
kernel void gemm_mlx4_hnax_m128(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup half smW_pair[8192];
    auto tA    = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) { c0[i] = 0.0f; c1[i] = 0.0f; }

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    bool has_m1 = (m0 + 64u < p.M);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup half4* dst = (threadgroup half4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            half sc = (half)(float)S[(uint64_t)r_glob * kg + g];
            half bi = (half)(float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            half4 h0, h1;
            unpack8_exact_h4(q.x, sc, bi, h0, h1); dst[0] = h0; dst[1] = h1;
            unpack8_exact_h4(q.y, sc, bi, h0, h1); dst[2] = h0; dst[3] = h1;
            unpack8_exact_h4(q.z, sc, bi, h0, h1); dst[4] = h0; dst[5] = h1;
            unpack8_exact_h4(q.w, sc, bi, h0, h1); dst[6] = h0; dst[7] = h1;
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA0, tSmW0, c0);
        else           op.run(mA0, tSmW1, c0);
        if (has_m1) {
            auto mA1 = tA.slice((int32_t)k0, (int32_t)(m0 + 64u));
            if (buf == 0u) op.run(mA1, tSmW0, c1);
            else           op.run(mA1, tSmW1, c1);
        }
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], r0 = m0 + (uint)idx[1], r1 = r0 + 64u;
            if (col < p.N) {
                if (r0 < p.M) {
                    uint64_t off = (uint64_t)r0 * p.N + col;
                    float val = c0[i] + (add_r ? (float)aux[off] : 0.0f);
                    if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                    else       ((device float*)C)[off]  = val;
                }
                if (r1 < p.M) {
                    uint64_t off = (uint64_t)r1 * p.N + col;
                    float val = c1[i] + (add_r ? (float)aux[off] : 0.0f);
                    if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                    else       ((device float*)C)[off]  = val;
                }
            }
        }
    }
}

// Split-K Half Magic-FP16 MLX4 NAX: Grid = (ceil(N/64), ceil(M/BM), split_k) -> saturates 40-core M5 Max & 80-core M5 Ultra!
struct SplitKParams { uint32_t M, N, K, flags, split_k; };

template <int BM>
inline void gemm_mlx4_hnax_sk_impl(
    device half* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C_part, constant SplitKParams& p,
    threadgroup half* smW_pair, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_groups = p.K >> 6;
    uint g_chunk  = (n_groups + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * g_chunk) << 6;
    uint k_end    = min(p.K, ((sk + 1u) * g_chunk) << 6);

    auto tA    = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        threadgroup half4* dst = (threadgroup half4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float scf = (float)S[(uint64_t)r_glob * kg + g];
            float bif = (float)B_bias[(uint64_t)r_glob * kg + g];
            half sc = (half)scf, bi = (half)bif;
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            half4 h0, h1;
            unpack8_exact_h4(q.x, sc, bi, h0, h1); dst[0] = h0; dst[1] = h1;
            unpack8_exact_h4(q.y, sc, bi, h0, h1); dst[2] = h0; dst[3] = h1;
            unpack8_exact_h4(q.z, sc, bi, h0, h1); dst[4] = h0; dst[5] = h1;
            unpack8_exact_h4(q.w, sc, bi, h0, h1); dst[6] = h0; dst[7] = h1;
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
            }
        }
    }
}

kernel void gemm_mlx4_hnax_sk_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_mlx4_hnax_sk_impl<8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx4_hnax_sk_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_mlx4_hnax_sk_impl<16>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx4_hnax_sk_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_mlx4_hnax_sk_impl<32>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

// Vectorized Split-K Reduce: sums split_k F32 slices + optional residual aux -> BF16 or F32
kernel void splitk_reduce_out(
    device const float*  C_part [[buffer(0)]],
    device const bfloat* aux    [[buffer(1)]],
    device void*         C_out  [[buffer(2)]],
    constant SplitKParams& p    [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint tot4 = (p.M * p.N) >> 2;
    if (tid >= tot4) return;
    uint64_t stride4 = (uint64_t)tot4;
    device const float4* cp = (device const float4*)C_part;
    float4 acc = cp[tid];
    for (uint s = 1u; s < p.split_k; ++s) acc += cp[s * stride4 + tid];
    if ((p.flags & 2u) != 0u) acc += float4(((device const bfloat4*)aux)[tid]);
    if ((p.flags & 1u) != 0u) ((device bfloat4*)C_out)[tid] = bfloat4(acc);
    else                      ((device float4*)C_out)[tid]  = acc;
}

// Move 37 R3: Fused Split-K Reduce + SwiGLU -> Half16 output (eliminates sc_mlp_gu write+read + silu_pair_rows_h16 + 38 barriers!)
// Grid = (ceil((M * I / 4) / 256)), TG = (256)
kernel void splitk_reduce_gu_silu_h16(
    device const float* C_part [[buffer(0)]], // [split_k, M, 2*I]
    device half*        Y_act  [[buffer(1)]], // [M, I]
    constant SplitKParams& p   [[buffer(2)]], // p.N = 2*I
    uint tid                   [[thread_position_in_grid]]
) {
    uint I = p.N >> 1;
    uint I4 = I >> 2;
    uint tot4 = p.M * I4;
    if (tid >= tot4) return;
    uint r = tid / I4;
    uint c4 = tid - r * I4;
    uint64_t row_off = (uint64_t)r * p.N;
    uint64_t stride  = (uint64_t)p.M * p.N;
    float4 g = float4(0.0f), u = float4(0.0f);
    for (uint s = 0u; s < p.split_k; ++s) {
        uint64_t base = s * stride + row_off;
        g += *(device const float4*)(C_part + base + c4 * 4u);
        u += *(device const float4*)(C_part + base + I + c4 * 4u);
    }
    ((device half4*)Y_act)[tid] = half4(float4(
        silu_f32(g.x) * u.x, silu_f32(g.y) * u.y,
        silu_f32(g.z) * u.z, silu_f32(g.w) * u.w));
}

inline void unpack8_magic_h4(uint p32, half sc, half bi, thread half4& out0, thread half4& out1);

// Half Magic-FP16 Pruned Draft LM Head NAX — Move 37 R9: Bank-Free LDS=264 (8.25KB, 3-TG/core) + 2x BK=128 NAX + Hoisted Prefetch!
template <int BM>
inline void draft_lm_hnax_impl(
    device half* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C, constant PrunedLmNaxParams& p, threadgroup half* smW, uint2 tgid, uint tid
) {
    uint V_tot = p.V_head + p.V_tail;
    uint num_n = (V_tot + 15u) >> 4;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 16u, m0 = tgid.y * (uint)BM;
    if (n0 >= V_tot || m0 >= p.M) return;
    constexpr uint LDS = 264u;
    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 16>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 16>());
    constexpr auto desc = matmul2d_descriptor(BM, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice<128, 16>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;
    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 3, c_lane = tid & 7u, c_off = c_lane * 32u, c_glob = n0 + r_loc;
    bool valid_r = (c_glob < V_tot);
    uint r_real = (c_glob < p.V_head) ? c_glob : (p.V_tail_off + (c_glob - p.V_head));
    uint g_add = c_lane >> 1;
    threadgroup half4* dst = (threadgroup half4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* w_row = W + (uint64_t)r_real * kw;
    device const bfloat*   s_row = S + (uint64_t)r_real * kg;
    device const bfloat*   b_row = B_bias + (uint64_t)r_real * kg;

    if (valid_r) {
        half sc = (half)(float)s_row[g_add];
        half bi = (half)(float)b_row[g_add];
        uint4 q = *(device const uint4*)(w_row + (c_off >> 3));
        half4 h0, h1;
        unpack8_magic_h4(q.x, sc, bi, h0, h1); dst[0] = h0; dst[1] = h1;
        unpack8_magic_h4(q.y, sc, bi, h0, h1); dst[2] = h0; dst[3] = h1;
        unpack8_magic_h4(q.z, sc, bi, h0, h1); dst[4] = h0; dst[5] = h1;
        unpack8_magic_h4(q.w, sc, bi, h0, h1); dst[6] = h0; dst[7] = h1;
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 256u) {
        uint kn = k0 + 256u;
        uint4 qn = uint4(0u); half scn = 0.0h, bin = 0.0h;
        if (kn < p.K && valid_r) {
            uint gn = (kn >> 6) + g_add;
            scn = (half)(float)s_row[gn]; bin = (half)(float)b_row[gn];
            qn  = *(device const uint4*)(w_row + ((kn + c_off) >> 3));
        }
        auto mA0 = tA.slice((int32_t)(k0 +   0u), (int32_t)m0); auto mW0 = tSmW.slice<128, 16>(  0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 128u), (int32_t)m0); auto mW1 = tSmW.slice<128, 16>(128, 0); op.run(mA1, mW1, cC);
        if (kn < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half4 h0, h1;
                unpack8_magic_h4(qn.x, scn, bin, h0, h1); dst[0] = h0; dst[1] = h1;
                unpack8_magic_h4(qn.y, scn, bin, h0, h1); dst[2] = h0; dst[3] = h1;
                unpack8_magic_h4(qn.z, scn, bin, h0, h1); dst[4] = h0; dst[5] = h1;
                unpack8_magic_h4(qn.w, scn, bin, h0, h1); dst[6] = h0; dst[7] = h1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < V_tot) C[(uint64_t)row * V_tot + col] = cC[i];
    }
}

kernel void draft_lm_hnax_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[16u * 264u]; draft_lm_hnax_impl<8>(A, W, S, B_bias, C, p, smW, tgid, tid); }

kernel void draft_lm_hnax_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[16u * 264u]; draft_lm_hnax_impl<16>(A, W, S, B_bias, C, p, smW, tgid, tid); }

kernel void draft_lm_hnax_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[16u * 264u]; draft_lm_hnax_impl<32>(A, W, S, B_bias, C, p, smW, tgid, tid); }

kernel void draft_lm_hnax_m64(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[16u * 264u]; draft_lm_hnax_impl<64>(A, W, S, B_bias, C, p, smW, tgid, tid); }

// ---- Q4_0 (g32 signed [-8..7] stored as q+8 in nibbles) DFlash Kernels! ----
// Exact full-precision FP16 Q4_PAIR_H unpack (zero cancellation!)
inline void unpack8_q4_exact_h4(uint p32, half sc, thread half4& out0, thread half4& out1) {
    uchar4 b = as_type<uchar4>(p32);
    out0 = half4(Q4_PAIR_H[b.x], Q4_PAIR_H[b.y]) * sc;
    out1 = half4(Q4_PAIR_H[b.z], Q4_PAIR_H[b.w]) * sc;
}

// Multi-batch Q4_0 GEMV for M=1..4 (Grid = (ceil(N/4), 1), TG = (128))
kernel void gemv_q4_mb(
    device const bfloat*   X   [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const half*     S   [[buffer(2)]],
    device const bfloat*   aux [[buffer(3)]],
    device void*           Y   [[buffer(4)]],
    constant Q8GemvParams& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint num_t = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_t) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint mb = min(8u, p.M - b0);
    uint kw = p.K >> 3, kg = p.K >> 5;
    device const uint32_t* wr = W + (uint64_t)r * kw;
    device const half* sr = S + (uint64_t)r * kg;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint g = lane; g < kg; g += 32u) {
        float sc = (float)sr[g];
        uint4 q = *(device const uint4*)(wr + g * 4u);
        uchar4 c0 = as_type<uchar4>(q.x), c1 = as_type<uchar4>(q.y), c2 = as_type<uchar4>(q.z), c3 = as_type<uchar4>(q.w);
        float4 w0 = float4(half4(Q4_PAIR_H[c0.x], Q4_PAIR_H[c0.y]));
        float4 w1 = float4(half4(Q4_PAIR_H[c0.z], Q4_PAIR_H[c0.w]));
        float4 w2 = float4(half4(Q4_PAIR_H[c1.x], Q4_PAIR_H[c1.y]));
        float4 w3 = float4(half4(Q4_PAIR_H[c1.z], Q4_PAIR_H[c1.w]));
        float4 w4 = float4(half4(Q4_PAIR_H[c2.x], Q4_PAIR_H[c2.y]));
        float4 w5 = float4(half4(Q4_PAIR_H[c2.z], Q4_PAIR_H[c2.w]));
        float4 w6 = float4(half4(Q4_PAIR_H[c3.x], Q4_PAIR_H[c3.y]));
        float4 w7 = float4(half4(Q4_PAIR_H[c3.z], Q4_PAIR_H[c3.w]));
        uint k = g << 5;
        for (uint m = 0u; m < mb; ++m) {
            device const bfloat4* xp = (device const bfloat4*)(X + (uint64_t)(b0 + m) * p.K + k);
            float d = dot(w0, float4(xp[0])) + dot(w1, float4(xp[1])) + dot(w2, float4(xp[2])) + dot(w3, float4(xp[3]))
                    + dot(w4, float4(xp[4])) + dot(w5, float4(xp[5])) + dot(w6, float4(xp[6])) + dot(w7, float4(xp[7]));
            acc[m] = fma(d, sc, acc[m]);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    for (uint m = 0u; m < mb; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0u) {
            uint64_t off = (uint64_t)(b0 + m) * p.N + r;
            if (add_r) v += (float)aux[off];
            if (is_bf) ((device bfloat*)Y)[off] = (bfloat)v;
            else       ((device float*)Y)[off]  = v;
        }
    }
}

// Q4_0 Half Magic-FP16 NAX (BM x 64 x 64)
template <int BM>
inline void gemm_q4_hnax_impl(
    device half* A, device const uint32_t* W, device const half* S,
    device const bfloat* aux, device void* C, constant Q8GemvParams& p,
    threadgroup half* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u, m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 5;
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup half4* dst = (threadgroup half4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = (k0 + c_off) >> 5; // exact 1 Q4_0 group of 32!
            float scf = (float)S[(uint64_t)r_glob * kg + g];
            half sc = (half)scf;
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            half4 h0, h1;
            unpack8_q4_exact_h4(q.x, sc, h0, h1); dst[0] = h0; dst[1] = h1;
            unpack8_q4_exact_h4(q.y, sc, h0, h1); dst[2] = h0; dst[3] = h1;
            unpack8_q4_exact_h4(q.z, sc, h0, h1); dst[4] = h0; dst[5] = h1;
            unpack8_q4_exact_h4(q.w, sc, h0, h1); dst[6] = h0; dst[7] = h1;
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) {
            uint64_t off = (uint64_t)row * p.N + col;
            float val = cC[i];
            if (add_r) val += (float)aux[off];
            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
            else       ((device float*)C)[off]  = val;
        }
    }
}

kernel void gemm_q4_hnax_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_q4_hnax_impl<8>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_hnax_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_q4_hnax_impl<16>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_hnax_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_q4_hnax_impl<32>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_hnax_m128(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_q4_hnax_impl<128>(A, W, S, aux, C, p, smW, tgid, tid); }

// Split-K Q4_0 Half Magic-FP16 NAX (for DF.fc 4096x32768, o_proj 4096x4096, down_proj 4096x12288!)
template <int BM>
inline void gemm_q4_hnax_sk_impl(
    device half* A, device const uint32_t* W, device const half* S,
    device float* C_part, constant SplitKParams& p,
    threadgroup half* smW_pair, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u, m0 = tgid.y * (uint)BM, sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_blocks = p.K >> 6;
    uint b_chunk  = (n_blocks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * b_chunk) << 6;
    uint k_end    = min(p.K, ((sk + 1u) * b_chunk) << 6);

    auto tA    = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 5;
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        threadgroup half4* dst = (threadgroup half4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = (k0 + c_off) >> 5;
            float scf = (float)S[(uint64_t)r_glob * kg + g];
            half sc = (half)scf;
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            half4 h0, h1;
            unpack8_q4_exact_h4(q.x, sc, h0, h1); dst[0] = h0; dst[1] = h1;
            unpack8_q4_exact_h4(q.y, sc, h0, h1); dst[2] = h0; dst[3] = h1;
            unpack8_q4_exact_h4(q.z, sc, h0, h1); dst[4] = h0; dst[5] = h1;
            unpack8_q4_exact_h4(q.w, sc, h0, h1); dst[6] = h0; dst[7] = h1;
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
    }
}

kernel void gemm_q4_hnax_sk_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_q4_hnax_sk_impl<8>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_hnax_sk_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_q4_hnax_sk_impl<16>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_hnax_sk_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_q4_hnax_sk_impl<32>(A, W, S, C_part, p, smW, tgid, tid); }

// ---- Wave 3B: Zero-Overhead Fused Half Producers + Compute-Queue Copy (ZERO Blit switches!) ----
kernel void copy_bf16_vec(
    device const ulong2* src [[buffer(0)]],
    device ulong2*       dst [[buffer(1)]],
    constant ConvHalfParams& p [[buffer(2)]], // n4 = number of ulong2 (8 bf16 elems)
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.n4) return;
    dst[tid] = src[tid];
}

kernel void rms_norm_h16(
    device const bfloat* x    [[buffer(0)]],
    device const bfloat* w    [[buffer(1)]],
    device half* y            [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)tgid * p.D);
    device const bfloat4* wp = (device const bfloat4*)w;
    device half4* yp = (device half4*)(y + (uint64_t)tgid * p.D);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]) * inv;
        yp[i] = half4(v * float4(wp[i]));
    }
}

kernel void silu_pair_rows_h16(
    device const bfloat* gu  [[buffer(0)]],
    device half*         act [[buffer(1)]],
    constant SiluRowsParams& p [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]]
) {
    uint i = tid.x * 4u, r = tid.y;
    if (i >= p.I || r >= p.M) return;
    device const bfloat* row = gu + (uint64_t)r * (p.I * 2u);
    float4 gv = float4(*(device const bfloat4*)(row + i));
    float4 uv = float4(*(device const bfloat4*)(row + p.I + i));
    *(device half4*)(act + (uint64_t)r * p.I + i) = half4(float4(
        silu_f32(gv.x) * uv.x, silu_f32(gv.y) * uv.y,
        silu_f32(gv.z) * uv.z, silu_f32(gv.w) * uv.w));
}

kernel void gdn_norm_gate_h16(
    device const bfloat* y_in   [[buffer(0)]],
    device const bfloat* qkvzba [[buffer(1)]],
    device const float* norm_w  [[buffer(2)]],
    device half* out            [[buffer(3)]],
    constant GdnParams& p       [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x, r = tgid.y;
    if (hv >= 32u || r >= p.B) return;
    uint off = hv * 128u + tid;
    float yv = (float)y_in[(uint64_t)r * 4096u + off];
    float zv = (float)qkvzba[(uint64_t)r * p.stride_all + 8192u + off];
    threadgroup float sbuf[4];
    float ss = block_sum<128>(yv * yv, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    float res = (yv * inv * norm_w[tid]) * silu_f32(zv);
    out[(uint64_t)r * 4096u + off] = (half)res;
}

kernel void fa_gqa_decode_sdpa_gate_h16(
    device const bfloat* q_in         [[buffer(0)]],
    device const bfloat* gate_in      [[buffer(1)]],
    device const bfloat* k_cache      [[buffer(2)]],
    device const bfloat* v_cache      [[buffer(3)]],
    device const int32_t* slot_ids    [[buffer(4)]],
    device const uint32_t* pos_ids    [[buffer(5)]],
    device half* out                  [[buffer(6)]],
    constant FaAttnParams& p          [[buffer(7)]],
    device const uint32_t* page_table [[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint slot = (uint)slot_ids[b];
    uint kv_end = pos_ids[b] + 1u;
    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale;
    float4 q1 = float4(qp[lane * 2u + 1u]) * p.scale;
    device const uint32_t* pt = page_table + (uint64_t)slot * p.max_pages;
    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    uint prefix_end = (p.tree_base_pos > 0u) ? p.tree_base_pos : kv_end;
    uint n_pg = (prefix_end + 255u) >> 8;
    for (uint pi = 0u; pi < n_pg; ++pi) {
        uint pg = pt[pi];
        uint64_t pbase = ((uint64_t)pg * p.kv_heads + kvh) * 65536ull;
        device const bfloat* kb = k_cache + pbase;
        device const bfloat* vb = v_cache + pbase;
        uint p_end = min(256u, prefix_end - (pi << 8));
        for (uint pos = sg; pos < p_end; pos += 8u) {
            device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
            float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
            float mn = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : fast::exp2((m - mn) * 1.4426950408889634f);
            float beta = fast::exp2((score - mn) * 1.4426950408889634f);
            l = l * alpha + beta; m = mn;
            device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
            o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
            o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
        }
    }
    if (p.tree_base_pos > 0u) {
        uint tmask = (p.tree_mask_p[b >> 1] >> ((b & 1u) * 16u)) & 0xFFFFu;
        for (uint k = sg; k < p.B; k += 8u) {
            if ((tmask >> k) & 1u) {
                uint pos = p.tree_base_pos + k;
                uint pg = pt[pos >> 8];
                uint64_t kv_off = ((uint64_t)pg * p.kv_heads + kvh) * 65536ull + (uint64_t)(pos & 255u) * 256u;
                device const bfloat4* kp = (device const bfloat4*)(k_cache + kv_off);
                float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
                float mn = max(m, score);
                float alpha = (m == -INFINITY) ? 0.0f : fast::exp2((m - mn) * 1.4426950408889634f);
                float beta = fast::exp2((score - mn) * 1.4426950408889634f);
                l = l * alpha + beta; m = mn;
                device const bfloat4* vp = (device const bfloat4*)(v_cache + kv_off);
                o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
                o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
            }
        }
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f;
        float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = fast::exp2((tg_m[s] - gm) * 1.4426950408889634f);
                gl += tg_l[s] * w;
                go0 += tg_o0[s][lane] * w;
                go1 += tg_o1[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint64_t row_off = ((uint64_t)b * p.q_heads + h) * 256u;
        device const bfloat4* gp = (device const bfloat4*)(gate_in + row_off);
        float4 g0 = float4(gp[lane * 2u + 0u]), g1 = float4(gp[lane * 2u + 1u]);
        g0 = float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
        g1 = float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
        device half4* dst = (device half4*)(out + row_off);
        dst[lane * 2u + 0u] = half4(go0 * inv_l * g0);
        dst[lane * 2u + 1u] = half4(go1 * inv_l * g1);
    }
}


// ============================================================================
// Wave 4 (Move 37): Zero-Spill Half4 Coalesced GEMV (M=2..8) + Coalesced-DRAM
// Magic-FP16 NAX (BN16/32/64, BK128/256) for B=2..32 Verify!
// ============================================================================

inline void unpack8_magic_h4(uint p32, half sc, half bi, thread half4& out0, thread half4& out1) {
    ushort4 u0 = ushort4(p32 & 0xFu, (p32 >> 4) & 0xFu, (p32 >> 8) & 0xFu, (p32 >> 12) & 0xFu) | ushort4(0x6400u);
    ushort4 u1 = ushort4((p32 >> 16) & 0xFu, (p32 >> 20) & 0xFu, (p32 >> 24) & 0xFu, (p32 >> 28) & 0xFu) | ushort4(0x6400u);
    out0 = fma(as_type<half4>(u0) - half4(1024.0h), sc, bi);
    out1 = fma(as_type<half4>(u1) - half4(1024.0h), sc, bi);
}

// 1. Zero-Spill Coalesced 256B-Burst Half4 Multi-Batch GEMV (M = 2..8)
//    1 row/SG (4 rows/TG), k = lane*16 (uint2 = 8B/lane = 256B coalesced/SG), only 8 weight regs!
//    Achieves 569.7 GB/s on mlp_gu & 564.5 GB/s on lm_head at M=4, 346 GB/s at M=8, ZERO smW/barriers!
template <uint MB>
inline void gemv_mlx4_h_16e_1r(
    device const half* X, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* Y, constant MlxParams& p, uint tgid, uint sg, uint lane
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (r >= p.N) return;
    uint kw = p.K >> 3, kg = p.K >> 6;
    device const uint32_t* wp = W + (uint64_t)r * kw;
    device const bfloat*   sp = S + (uint64_t)r * kg;
    device const bfloat*   bp = B_bias + (uint64_t)r * kg;

    float a[MB];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MB; ++m) a[m] = 0.0f;

    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6;
        half sc = (half)(float)sp[g], bi = (half)(float)bp[g];
        uint2 q = *(device const uint2*)(wp + (k >> 3));
        half4 w0, w1, w2, w3;
        unpack8_magic_h4(q.x, sc, bi, w0, w1);
        unpack8_magic_h4(q.y, sc, bi, w2, w3);
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MB; ++m) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)m * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 s = fma(w0, as_type<half4>(x01.x), fma(w1, as_type<half4>(x01.y),
                      fma(w2, as_type<half4>(x23.x), w3 * as_type<half4>(x23.y))));
            a[m] += float(s.x) + float(s.y) + float(s.z) + float(s.w);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MB; ++m) {
        float v = simd_sum(a[m]);
        if (lane == 0u) {
            uint64_t off = (uint64_t)m * p.N + r;
            if (add_r) v += (float)aux[off];
            if (is_bf) ((device bfloat*)Y)[off] = (bfloat)v;
            else       ((device float*)Y)[off]  = v;
        }
    }
}

kernel void gemv_mlx4_h_16e_mb(
    device const half* X [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* Y [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    switch (p.M) {
        case 2u: gemv_mlx4_h_16e_1r<2u>(X, W, S, B_bias, aux, Y, p, tgid, sg, lane); break;
        case 3u: gemv_mlx4_h_16e_1r<3u>(X, W, S, B_bias, aux, Y, p, tgid, sg, lane); break;
        case 4u: gemv_mlx4_h_16e_1r<4u>(X, W, S, B_bias, aux, Y, p, tgid, sg, lane); break;
        case 5u: gemv_mlx4_h_16e_1r<5u>(X, W, S, B_bias, aux, Y, p, tgid, sg, lane); break;
        case 6u: gemv_mlx4_h_16e_1r<6u>(X, W, S, B_bias, aux, Y, p, tgid, sg, lane); break;
        case 7u: gemv_mlx4_h_16e_1r<7u>(X, W, S, B_bias, aux, Y, p, tgid, sg, lane); break;
        default: gemv_mlx4_h_16e_1r<8u>(X, W, S, B_bias, aux, Y, p, tgid, sg, lane); break;
    }
}

// 2. High-Occupancy Bank-Free LDS=136 Split-K BN=32, BK=128 (8.5KB smW, single BK=128 NAX + hoisted DRAM prefetch!)
template <int BM>
inline void gemm_mlx4_bn32_bk128_sk_impl(
    device half* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C_part, constant SplitKParams& p, threadgroup half* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);
    if (k_start >= k_end) return;

    constexpr uint LDS = 136u;
    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint g_add = c_lane >> 1;
    threadgroup half4* dst = (threadgroup half4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* w_row = W + (uint64_t)r_glob * kw;
    device const bfloat*   s_row = S + (uint64_t)r_glob * kg;
    device const bfloat*   b_row = B_bias + (uint64_t)r_glob * kg;

    if (valid_r) {
        uint g0 = (k_start >> 6) + g_add;
        half sc = (half)(float)s_row[g0], bi = (half)(float)b_row[g0];
        uint4 q = *(device const uint4*)(w_row + ((k_start + c_off) >> 3));
        half4 h0, h1;
        unpack8_magic_h4(q.x, sc, bi, h0, h1); dst[0] = h0; dst[1] = h1;
        unpack8_magic_h4(q.y, sc, bi, h0, h1); dst[2] = h0; dst[3] = h1;
        unpack8_magic_h4(q.z, sc, bi, h0, h1); dst[4] = h0; dst[5] = h1;
        unpack8_magic_h4(q.w, sc, bi, h0, h1); dst[6] = h0; dst[7] = h1;
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint kn = k0 + 128u;
        uint4 qn = uint4(0u); half scn = 0.0h, bin = 0.0h;
        if (kn < k_end && valid_r) {
            uint gn = (kn >> 6) + g_add;
            scn = (half)(float)s_row[gn];
            bin = (half)(float)b_row[gn];
            qn  = *(device const uint4*)(w_row + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half4 h0, h1;
                unpack8_magic_h4(qn.x, scn, bin, h0, h1); dst[0] = h0; dst[1] = h1;
                unpack8_magic_h4(qn.y, scn, bin, h0, h1); dst[2] = h0; dst[3] = h1;
                unpack8_magic_h4(qn.z, scn, bin, h0, h1); dst[4] = h0; dst[5] = h1;
                unpack8_magic_h4(qn.w, scn, bin, h0, h1); dst[6] = h0; dst[7] = h1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
            }
        }
    }
}

kernel void gemm_mlx4_bn32_bk128_sk_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_sk_impl<8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_sk_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_sk_impl<16>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_sk_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_sk_impl<32>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

// 3. Coalesced Split-K BN=64, BK=128 (4 lanes/row = 64B coalesced, Magic-FP16) for N<=4096 (mlp_dn/gdn_out/fa_o)!
template <int BM>
inline void gemm_mlx4_bn64_bk128_sk_impl(
    device half* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C_part, constant SplitKParams& p, threadgroup half* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);

    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(smW, extents<int32_t, 128, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_base = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u, g_add = c_lane >> 1;
    uint r0 = n0 + r_base, r1 = n0 + r_base + 32u;
    bool v0 = (r0 < p.N), v1 = (r1 < p.N);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        if (k0 > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g = (k0 >> 6) + g_add;
        uint w_col = (k0 + c_off) >> 3;
        threadgroup half4* d0 = (threadgroup half4*)(smW + r_base * 128u + c_off);
        threadgroup half4* d1 = (threadgroup half4*)(smW + (r_base + 32u) * 128u + c_off);
        if (v0) {
            half sc = (half)(float)S[(uint64_t)r0 * kg + g];
            half bi = (half)(float)B_bias[(uint64_t)r0 * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r0 * kw + w_col);
            half4 h0, h1;
            unpack8_magic_h4(q.x, sc, bi, h0, h1); d0[0] = h0; d0[1] = h1;
            unpack8_magic_h4(q.y, sc, bi, h0, h1); d0[2] = h0; d0[3] = h1;
            unpack8_magic_h4(q.z, sc, bi, h0, h1); d0[4] = h0; d0[5] = h1;
            unpack8_magic_h4(q.w, sc, bi, h0, h1); d0[6] = h0; d0[7] = h1;
        } else { for (uint i = 0u; i < 8u; ++i) d0[i] = half4(0.0h); }
        if (v1) {
            half sc = (half)(float)S[(uint64_t)r1 * kg + g];
            half bi = (half)(float)B_bias[(uint64_t)r1 * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r1 * kw + w_col);
            half4 h0, h1;
            unpack8_magic_h4(q.x, sc, bi, h0, h1); d1[0] = h0; d1[1] = h1;
            unpack8_magic_h4(q.y, sc, bi, h0, h1); d1[2] = h0; d1[3] = h1;
            unpack8_magic_h4(q.z, sc, bi, h0, h1); d1[4] = h0; d1[5] = h1;
            unpack8_magic_h4(q.w, sc, bi, h0, h1); d1[6] = h0; d1[7] = h1;
        } else { for (uint i = 0u; i < 8u; ++i) d1[i] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0); auto mW0 = tSmW.slice(0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0); auto mW1 = tSmW.slice(64, 0); op.run(mA1, mW1, cC);
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
            }
        }
    }
}

kernel void gemm_mlx4_bn64_bk128_sk_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_mlx4_bn64_bk128_sk_impl<8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn64_bk128_sk_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_mlx4_bn64_bk128_sk_impl<16>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn64_bk128_sk_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_mlx4_bn64_bk128_sk_impl<32>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

// 4. Move 37 R9: Bank-Free LDS=264 (8.25KB, 3-TG/core) + 2x BK=128 NAX + Hoisted Prefetch BN=16 BK=256 for lm_head!
template <int BM>
inline void gemm_mlx4_bn16_bk256_impl(
    device half* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p,
    threadgroup half* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 15u) >> 4;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 16u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 264u;
    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 16>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 16>());

    constexpr auto desc = matmul2d_descriptor(BM, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice<128, 16>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 3, c_lane = tid & 7u, c_off = c_lane * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint g_add = c_lane >> 1;
    threadgroup half4* dst = (threadgroup half4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* w_row = W + (uint64_t)r_glob * kw;
    device const bfloat*   s_row = S + (uint64_t)r_glob * kg;
    device const bfloat*   b_row = B_bias + (uint64_t)r_glob * kg;

    if (valid_r) {
        half sc = (half)(float)s_row[g_add];
        half bi = (half)(float)b_row[g_add];
        uint4 q = *(device const uint4*)(w_row + (c_off >> 3));
        half4 h0, h1;
        unpack8_magic_h4(q.x, sc, bi, h0, h1); dst[0] = h0; dst[1] = h1;
        unpack8_magic_h4(q.y, sc, bi, h0, h1); dst[2] = h0; dst[3] = h1;
        unpack8_magic_h4(q.z, sc, bi, h0, h1); dst[4] = h0; dst[5] = h1;
        unpack8_magic_h4(q.w, sc, bi, h0, h1); dst[6] = h0; dst[7] = h1;
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 256u) {
        uint kn = k0 + 256u;
        uint4 qn = uint4(0u); half scn = 0.0h, bin = 0.0h;
        if (kn < p.K && valid_r) {
            uint gn = (kn >> 6) + g_add;
            scn = (half)(float)s_row[gn]; bin = (half)(float)b_row[gn];
            qn  = *(device const uint4*)(w_row + ((kn + c_off) >> 3));
        }
        auto mA0 = tA.slice((int32_t)(k0 +   0u), (int32_t)m0); auto mW0 = tSmW.slice<128, 16>(  0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 128u), (int32_t)m0); auto mW1 = tSmW.slice<128, 16>(128, 0); op.run(mA1, mW1, cC);
        if (kn < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half4 h0, h1;
                unpack8_magic_h4(qn.x, scn, bin, h0, h1); dst[0] = h0; dst[1] = h1;
                unpack8_magic_h4(qn.y, scn, bin, h0, h1); dst[2] = h0; dst[3] = h1;
                unpack8_magic_h4(qn.z, scn, bin, h0, h1); dst[4] = h0; dst[5] = h1;
                unpack8_magic_h4(qn.w, scn, bin, h0, h1); dst[6] = h0; dst[7] = h1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i] + (add_r ? (float)aux[off] : 0.0f);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx4_bn16_bk256_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[16u * 264u]; gemm_mlx4_bn16_bk256_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn16_bk256_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[16u * 264u]; gemm_mlx4_bn16_bk256_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn16_bk256_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[16u * 264u]; gemm_mlx4_bn16_bk256_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// 5. Move 37 R3: High-Occupancy Coalesced Q4_0 Half-NAX Split-K (BN=32 BK=128 8KB smW & BN=64 BK=128) for 6L DFlash!
inline void unpack8_q4_magic_h4(uint p32, half sc, thread half4& out0, thread half4& out1) {
    ushort4 u0 = ushort4(p32 & 0xFu, (p32 >> 4) & 0xFu, (p32 >> 8) & 0xFu, (p32 >> 12) & 0xFu) | ushort4(0x6400u);
    ushort4 u1 = ushort4((p32 >> 16) & 0xFu, (p32 >> 20) & 0xFu, (p32 >> 24) & 0xFu, (p32 >> 28) & 0xFu) | ushort4(0x6400u);
    out0 = (as_type<half4>(u0) - half4(1032.0h)) * sc;
    out1 = (as_type<half4>(u1) - half4(1032.0h)) * sc;
}

// Move 37 R9: Bank-Free LDS=136 + Single BK=128 NAX + Hoisted Prefetch Q4_0 Split-K!
template <int BM>
inline void gemm_q4_bn32_bk128_sk_impl(
    device half* A, device const uint32_t* W, device const half* S,
    device float* C_part, constant SplitKParams& p, threadgroup half* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);
    if (k_start >= k_end) return;

    constexpr uint LDS = 136u;
    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 5;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup half4* dst = (threadgroup half4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* w_row = W + (uint64_t)r_glob * kw;
    device const half*     s_row = S + (uint64_t)r_glob * kg;

    if (valid_r) {
        uint g0 = (k_start >> 5) + c_lane;
        half sc = s_row[g0];
        uint4 q = *(device const uint4*)(w_row + ((k_start + c_off) >> 3));
        half4 h0, h1;
        unpack8_q4_magic_h4(q.x, sc, h0, h1); dst[0] = h0; dst[1] = h1;
        unpack8_q4_magic_h4(q.y, sc, h0, h1); dst[2] = h0; dst[3] = h1;
        unpack8_q4_magic_h4(q.z, sc, h0, h1); dst[4] = h0; dst[5] = h1;
        unpack8_q4_magic_h4(q.w, sc, h0, h1); dst[6] = h0; dst[7] = h1;
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint kn = k0 + 128u;
        uint4 qn = uint4(0u); half scn = 0.0h;
        if (kn < k_end && valid_r) {
            uint gn = (kn >> 5) + c_lane;
            scn = s_row[gn];
            qn  = *(device const uint4*)(w_row + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half4 h0, h1;
                unpack8_q4_magic_h4(qn.x, scn, h0, h1); dst[0] = h0; dst[1] = h1;
                unpack8_q4_magic_h4(qn.y, scn, h0, h1); dst[2] = h0; dst[3] = h1;
                unpack8_q4_magic_h4(qn.z, scn, h0, h1); dst[4] = h0; dst[5] = h1;
                unpack8_q4_magic_h4(qn.w, scn, h0, h1); dst[6] = h0; dst[7] = h1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
    }
}

kernel void gemm_q4_bn32_bk128_sk_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_q4_bn32_bk128_sk_impl<8>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_sk_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_q4_bn32_bk128_sk_impl<16>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_sk_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_q4_bn32_bk128_sk_impl<32>(A, W, S, C_part, p, smW, tgid, tid); }

template <int BM>
inline void gemm_q4_bn64_bk128_sk_impl(
    device half* A, device const uint32_t* W, device const half* S,
    device float* C_part, constant SplitKParams& p, threadgroup half* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);

    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(smW, extents<int32_t, 128, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 5;
    uint r_base = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u;
    uint r0 = n0 + r_base, r1 = n0 + r_base + 32u;
    bool v0 = (r0 < p.N), v1 = (r1 < p.N);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        if (k0 > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g = (k0 >> 5) + c_lane;
        uint w_col = (k0 + c_off) >> 3;
        threadgroup half4* d0 = (threadgroup half4*)(smW + r_base * 128u + c_off);
        threadgroup half4* d1 = (threadgroup half4*)(smW + (r_base + 32u) * 128u + c_off);
        if (v0) {
            half sc = S[(uint64_t)r0 * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r0 * kw + w_col);
            half4 h0, h1;
            unpack8_q4_magic_h4(q.x, sc, h0, h1); d0[0] = h0; d0[1] = h1;
            unpack8_q4_magic_h4(q.y, sc, h0, h1); d0[2] = h0; d0[3] = h1;
            unpack8_q4_magic_h4(q.z, sc, h0, h1); d0[4] = h0; d0[5] = h1;
            unpack8_q4_magic_h4(q.w, sc, h0, h1); d0[6] = h0; d0[7] = h1;
        } else { for (uint i = 0u; i < 8u; ++i) d0[i] = half4(0.0h); }
        if (v1) {
            half sc = S[(uint64_t)r1 * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r1 * kw + w_col);
            half4 h0, h1;
            unpack8_q4_magic_h4(q.x, sc, h0, h1); d1[0] = h0; d1[1] = h1;
            unpack8_q4_magic_h4(q.y, sc, h0, h1); d1[2] = h0; d1[3] = h1;
            unpack8_q4_magic_h4(q.z, sc, h0, h1); d1[4] = h0; d1[5] = h1;
            unpack8_q4_magic_h4(q.w, sc, h0, h1); d1[6] = h0; d1[7] = h1;
        } else { for (uint i = 0u; i < 8u; ++i) d1[i] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0); auto mW0 = tSmW.slice(0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0); auto mW1 = tSmW.slice(64, 0); op.run(mA1, mW1, cC);
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
    }
}

kernel void gemm_q4_bn64_bk128_sk_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_q4_bn64_bk128_sk_impl<8>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn64_bk128_sk_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_q4_bn64_bk128_sk_impl<16>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn64_bk128_sk_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[8192]; gemm_q4_bn64_bk128_sk_impl<32>(A, W, S, C_part, p, smW, tgid, tid); }

// ============================================================================
// Move 37 R4: Ultra-Lean Direct-Tensor Chunked WY NAX GDN (C=32, 2.14x faster!)
// ============================================================================
struct GdnWyParams {
    uint32_t B, num_chunks, slot, max_slots;
    uint64_t in_buf_mask, out_buf_mask;
    uint32_t ssm_stride, chk_r;
};

static inline void gdn_wy_chunk_bounds(uint c, constant GdnWyParams& p, thread uint& t0, thread uint& len) {
    uint c_chk = (p.chk_r > 0u) ? ((p.chk_r + 31u) >> 5) : 0xFFFFFFFFu;
    uint t1;
    if (p.chk_r == 0u || c < c_chk) {
        t0 = c * 32u;
        t1 = min(t0 + 32u, (p.chk_r > 0u) ? p.chk_r : p.B);
    } else {
        t0 = p.chk_r + (c - c_chk) * 32u;
        t1 = min(t0 + 32u, p.B);
    }
    len = (t1 > t0) ? (t1 - t0) : 0u;
}

// Move 37 R9/R10: <= 15.25 KiB (2 TGs/core!) Bank-Free LDS=136/36 Direct-tQ GDN WY Stage 1 & Stage 2!
kernel void gdn_wy_stage1_c32(
    device const bfloat* q_in  [[buffer(0)]],
    device const bfloat* k_in  [[buffer(1)]],
    device const bfloat* v_in  [[buffer(2)]],
    device const float2* gb_in [[buffer(3)]],
    device bfloat* w_out       [[buffer(4)]],
    device bfloat* u_out       [[buffer(5)]],
    device bfloat* qs_out      [[buffer(6)]],
    device bfloat* ks_out      [[buffer(7)]],
    device bfloat* p_out       [[buffer(8)]],
    device float*  gend_out    [[buffer(9)]],
    constant GdnWyParams& p    [[buffer(10)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x, c = tgid.y;
    if (hv >= 32u || c >= p.num_chunks) return;
    uint hk = hv >> 1;
    uint t0 = 0u, len = 0u;
    gdn_wy_chunk_bounds(c, p, t0, len);
    uint64_t ch_idx = (uint64_t)c * 32u + hv;

    constexpr uint LDS_K = 136u;
    constexpr uint LDS_M = 36u;
    threadgroup bfloat smK[32u * LDS_K]; // 8,704 B
    threadgroup float  smA[32u * LDS_M]; // 4,608 B
    threadgroup bfloat smM[32u * LDS_M]; // 2,304 B (total 15,872 B < 16 KiB -> 2 TGs/core!)
    threadgroup float  smL[32];
    threadgroup float  smBeta[32];

    if (sg == 0u) {
        float lg = 0.0f, bt = 0.0f;
        if (lane < len) {
            float2 gb = gb_in[(uint64_t)(t0 + lane) * 32u + hv];
            lg = metal::fast::log2(max(gb.x, 1e-30f));
            bt = gb.y;
        }
        float cum_l = simd_prefix_inclusive_sum(lg);
        smL[lane] = cum_l;
        smBeta[lane] = bt;
        if (lane == len - 1u) gend_out[ch_idx] = metal::fast::exp2(cum_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l_end = smL[len - 1u];
    device bfloat* qsdst = qs_out + ch_idx * 4096u;
    device bfloat* ksdst = ks_out + ch_idx * 4096u;
    for (uint r = sg; r < 32u; r += 4u) {
        float rl = smL[r];
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * LDS_K);
        if (r < len) {
            uint64_t qk_off = (uint64_t)(t0 + r) * 2048u + hk * 128u;
            bfloat4 kv = ((device const bfloat4*)(k_in + qk_off))[lane];
            bfloat4 qv = ((device const bfloat4*)(q_in + qk_off))[lane];
            dk[lane] = kv;
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(qv) * metal::fast::exp2(rl));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(kv) * metal::fast::exp2(l_end - rl));
        } else {
            dk[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tK = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS_K, 32>, tensor_inline>(smK, extents<int32_t, (int32_t)LDS_K, 32>()).slice<128, 32>(0, 0);
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)q_in, dextents<int32_t, 2>(2048, (int32_t)p.B)).slice((int32_t)(hk * 128u), (int32_t)t0);
    constexpr auto desc32 = matmul2d_descriptor(32, 32, 128, false, true, false);
    matmul2d<desc32, execution_simdgroups<4>> op32;

    {
        auto cQK = op32.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        op32.run(tQ, tK, cQK);
        device bfloat* pdst = p_out + ch_idx * 1024u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cQK.get_capacity(); ++k) {
            if (cQK.is_valid_element(k)) {
                auto idx = cQK.get_multidimensional_index(k);
                uint j = (uint)idx[0], i = (uint)idx[1];
                float val = (j <= i && i < len) ? (cQK[k] * metal::fast::exp2(smL[i] - smL[j])) : 0.0f;
                pdst[i * 32u + j] = (bfloat)val;
            }
        }
    }
    auto cKK = op32.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    op32.run(tK, tK, cKK);

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cKK.get_capacity(); ++k) {
        if (cKK.is_valid_element(k)) {
            auto idx = cKK.get_multidimensional_index(k);
            uint j = (uint)idx[0], i = (uint)idx[1];
            smA[i * LDS_M + j] = (j < i && i < len) ? (smBeta[i] * metal::fast::exp2(smL[i] - smL[j]) * cKK[k]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint j = lane;
        float m_col[32];
        for (uint i = 0u; i < 32u; ++i) m_col[i] = 0.0f;
        m_col[j] = 1.0f;
        for (uint i = j + 1u; i < 32u; ++i) {
            float acc = 0.0f;
            for (uint m = j; m < i; ++m) acc = fma(smA[i * LDS_M + m], m_col[m], acc);
            m_col[i] = -acc;
        }
        for (uint i = 0u; i < 32u; ++i) smM[i * LDS_M + j] = (bfloat)m_col[i];
    }
    for (uint r = sg; r < 32u; r += 4u) {
        float wk = smBeta[r] * metal::fast::exp2(smL[r]);
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * LDS_K);
        dk[lane] = bfloat4(float4(dk[lane]) * wk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tM = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS_M, 32>, tensor_inline>(smM, extents<int32_t, (int32_t)LDS_M, 32>()).slice<32, 32>(0, 0);
    constexpr auto descMU = matmul2d_descriptor(32, 128, 32, false, false, false);
    matmul2d<descMU, execution_simdgroups<4>> opMU;

    {
        auto cW = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tK), float>();
        opMU.run(tM, tK, cW);
        device bfloat* wdst = w_out + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cW.get_capacity(); ++k) {
            if (cW.is_valid_element(k)) {
                auto idx = cW.get_multidimensional_index(k);
                wdst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg; r < 32u; r += 4u) {
        float br = smBeta[r];
        threadgroup bfloat4* dv = (threadgroup bfloat4*)(smK + r * LDS_K);
        if (r < len) {
            uint64_t v_off = (uint64_t)(t0 + r) * 4096u + hv * 128u;
            dv[lane] = bfloat4(float4(((device const bfloat4*)(v_in + v_off))[lane]) * br);
        } else {
            dv[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tK), float>();
        opMU.run(tM, tK, cU);
        device bfloat* udst = u_out + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cU.get_capacity(); ++k) {
            if (cU.is_valid_element(k)) {
                auto idx = cU.get_multidimensional_index(k);
                udst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cU[k];
            }
        }
    }
}

kernel void gdn_wy_stage2_c32(
    device bfloat* w_in        [[buffer(0)]],
    device const bfloat* u_in  [[buffer(1)]],
    device bfloat* qs_in       [[buffer(2)]],
    device bfloat* ks_in       [[buffer(3)]],
    device bfloat* p_in        [[buffer(4)]],
    device const float* gend_in[[buffer(5)]],
    device const float* ssm_in [[buffer(6)]],
    device float* ssm_out      [[buffer(7)]],
    device bfloat* y_out       [[buffer(8)]],
    constant GdnWyParams& p    [[buffer(9)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 32u;
    if (hv >= 32u || dv0 >= 128u) return;
    bool zero_init = (p.in_buf_mask == 0xFFFFFFFFFFFFFFFFull);
    uint in_slot  = p.slot + ((!zero_init && ((p.in_buf_mask >> p.slot) & 1ull)) ? p.max_slots : 0u);
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1ull) ? p.max_slots : 0u);
    device const float* sin_sub  = ssm_in  + (uint64_t)in_slot  * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;
    device float*       sout_sub = ssm_out + (uint64_t)out_slot * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;

    constexpr uint LDS_S = 136u;
    constexpr uint LDS_U = 36u;
    threadgroup bfloat smS[32u * LDS_S];
    threadgroup bfloat smUt[32u * LDS_U];

    auto tSmS  = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS_S, 32>, tensor_inline>(smS,  extents<int32_t, (int32_t)LDS_S, 32>()).slice<128, 32>(0, 0);
    auto tSmUt = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS_U, 32>, tensor_inline>(smUt, extents<int32_t, (int32_t)LDS_U, 32>()).slice<32, 32>(0, 0);

    constexpr auto descWS  = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto descPU  = matmul2d_descriptor(32, 32,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descUpd = matmul2d_descriptor(32, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descWS,  execution_simdgroups<4>> opWS;
    matmul2d<descPU,  execution_simdgroups<4>> opPU;
    matmul2d<descUpd, execution_simdgroups<4>> opUpd;

    auto tDummyK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in, extents<int32_t, 128, 32>());
    auto cS = opUpd.get_destination_cooperative_tensor<decltype(tSmUt), decltype(tDummyK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            cS[k] = zero_init ? 0.0f : sin_sub[(uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint len = min(32u, p.B - t0);
        uint64_t ch_idx = (uint64_t)c * 32u + hv;

        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                auto idx = cS.get_multidimensional_index(k);
                smS[(uint)idx[1] * LDS_S + (uint)idx[0]] = (bfloat)cS[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(w_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cWS = opWS.get_destination_cooperative_tensor<decltype(tW), decltype(tSmS), float>();
        opWS.run(tW, tSmS, cWS);
        device const bfloat* u_ptr = u_in + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                auto idx = cWS.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                float ut = (i < len) ? ((float)u_ptr[i * 128u + dv0 + dvl] - cWS[k]) : 0.0f;
                smUt[i * LDS_U + dvl] = (bfloat)ut;
            }
        }

        auto tQs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qs_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cQS = opWS.get_destination_cooperative_tensor<decltype(tQs), decltype(tSmS), float>();
        opWS.run(tQs, tSmS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(p_in + ch_idx * 1024u, extents<int32_t, 32, 32>());
        auto cY = opPU.get_destination_cooperative_tensor<decltype(tP), decltype(tSmUt), float>();
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) if (cY.is_valid_element(k)) cY[k] = cQS[k];
        opPU.run(tP, tSmUt, cY);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) {
            if (cY.is_valid_element(k)) {
                auto idx = cY.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                if (i < len) y_out[(uint64_t)(t0 + i) * 4096u + hv * 128u + dv0 + dvl] = (bfloat)cY[k];
            }
        }

        float g_end = gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) if (cS.is_valid_element(k)) cS[k] *= g_end;
        auto tKs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        opUpd.run(tSmUt, tKs, cS);
    }

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            sout_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
        }
    }
}

// Move 37 R4: Register-Shared GQA-4 Zero-Loop-Barrier fast::exp2 DFlash SDPA (0.000000 diff, -32% to -35%!)
// Grid = (kv_heads=8, B_tot), TG = (128): 4 Q-heads share 1 KV ring load + 4-SG parallel head reduction!
kernel void dflash_noncausal_sdpa_gqa4(
    device const bfloat*   q_in      [[buffer(0)]],
    device const bfloat*   k_blk     [[buffer(1)]],
    device const bfloat*   v_blk     [[buffer(2)]],
    device const bfloat*   k_ring    [[buffer(3)]],
    device const bfloat*   v_ring    [[buffer(4)]],
    device const int32_t*  slot_ids  [[buffer(5)]],
    device const uint32_t* ctx_lens  [[buffer(6)]],
    device bfloat*         out       [[buffer(7)]],
    constant DfSdpaParams& p         [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x, b = tgid.y;
    if (kvh >= p.kv_heads || b >= p.B_tot) return;
    uint qh0 = kvh * 4u;
    uint slot = (uint)slot_ids[b];
    uint raw_ctx = ctx_lens[b];
    uint ctx_tot = raw_ctx & 0x7FFFFu;
    uint ctx_win = min(raw_ctx >> 19, p.ring_size);
    uint ctx_start = ctx_tot - ctx_win;
    uint bs = p.BS & 0xFFFFu;
    bool out_h = (p.BS & 0x10000u) != 0u;
    uint blk_base = (b / bs) * bs;
    uint tot_kv = ctx_win + bs;

    const float sc_log2 = p.scale * 1.4426950408889634f;
    uint64_t qbase = (uint64_t)b * p.q_heads;
    float4 q0 = float4(*(device const bfloat4*)(q_in + (qbase + qh0 + 0u) * 128u + lane * 4u)) * sc_log2;
    float4 q1 = float4(*(device const bfloat4*)(q_in + (qbase + qh0 + 1u) * 128u + lane * 4u)) * sc_log2;
    float4 q2 = float4(*(device const bfloat4*)(q_in + (qbase + qh0 + 2u) * 128u + lane * 4u)) * sc_log2;
    float4 q3 = float4(*(device const bfloat4*)(q_in + (qbase + qh0 + 3u) * 128u + lane * 4u)) * sc_log2;

    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m0 = -1e38f, m1 = -1e38f, m2 = -1e38f, m3 = -1e38f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

    uint64_t ring_base = (uint64_t)slot * p.ring_size;
    for (uint t = sg; t < tot_kv; t += 4u) {
        device const bfloat* kp;
        device const bfloat* vp;
        if (t < ctx_win) {
            uint rp = (ctx_start + t) & (p.ring_size - 1u);
            uint64_t roff = ((ring_base + rp) * p.kv_heads + kvh) * 128u + lane * 4u;
            kp = k_ring + roff; vp = v_ring + roff;
        } else {
            uint br = blk_base + (t - ctx_win);
            uint64_t boff = ((uint64_t)br * p.kv_heads + kvh) * 128u + lane * 4u;
            kp = k_blk + boff; vp = v_blk + boff;
        }
        float4 kv = float4(*(device const bfloat4*)kp);
        float4 vv = float4(*(device const bfloat4*)vp);
        float s0 = simd_sum(dot(q0, kv)); float nm0 = max(m0, s0); float eo0 = metal::fast::exp2(m0 - nm0); float en0 = metal::fast::exp2(s0 - nm0); acc0 = fma(vv, en0, acc0 * eo0); l0 = fma(l0, eo0, en0); m0 = nm0;
        float s1 = simd_sum(dot(q1, kv)); float nm1 = max(m1, s1); float eo1 = metal::fast::exp2(m1 - nm1); float en1 = metal::fast::exp2(s1 - nm1); acc1 = fma(vv, en1, acc1 * eo1); l1 = fma(l1, eo1, en1); m1 = nm1;
        float s2 = simd_sum(dot(q2, kv)); float nm2 = max(m2, s2); float eo2 = metal::fast::exp2(m2 - nm2); float en2 = metal::fast::exp2(s2 - nm2); acc2 = fma(vv, en2, acc2 * eo2); l2 = fma(l2, eo2, en2); m2 = nm2;
        float s3 = simd_sum(dot(q3, kv)); float nm3 = max(m3, s3); float eo3 = metal::fast::exp2(m3 - nm3); float en3 = metal::fast::exp2(s3 - nm3); acc3 = fma(vv, en3, acc3 * eo3); l3 = fma(l3, eo3, en3); m3 = nm3;
    }

    threadgroup float  sm_m[4][4], sm_l[4][4];
    threadgroup float4 sm_acc[4][4][32];
    if (lane == 0u) {
        sm_m[0][sg] = m0; sm_l[0][sg] = l0;
        sm_m[1][sg] = m1; sm_l[1][sg] = l1;
        sm_m[2][sg] = m2; sm_l[2][sg] = l2;
        sm_m[3][sg] = m3; sm_l[3][sg] = l3;
    }
    sm_acc[0][sg][lane] = acc0;
    sm_acc[1][sg][lane] = acc1;
    sm_acc[2][sg][lane] = acc2;
    sm_acc[3][sg][lane] = acc3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = max(max(sm_m[sg][0], sm_m[sg][1]), max(sm_m[sg][2], sm_m[sg][3]));
    float4 ga = 0.0f; float gl = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        if (sm_l[sg][i] > 0.0f) {
            float w = metal::fast::exp2(sm_m[sg][i] - gm);
            ga = fma(sm_acc[sg][i][lane], w, ga);
            gl += sm_l[sg][i] * w;
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    uint64_t o_off = (qbase + qh0 + sg) * 128u + lane * 4u;
    if (out_h) *(device half4*)((device half*)out + o_off) = half4(ga * inv_l);
    else       *(device bfloat4*)(out + o_off) = bfloat4(ga * inv_l);
}

// ============================================================================
// Move 37 R4 Wave 3: Zero-RSS Split-KV NAX FlashPrefill (for warm suffixes B<=128, kv_end>=2048!)
// Aliases sc_mlp_gu (96 MiB) -> 0 extra arena bytes! 16*NK TGs saturate all 40/80 GPU cores!
// ============================================================================
// Grid = (q_heads=16, ceil(B/32), NK), TG = (128) (4 SGs)
// p.tree_base_pos carries NK (number of KV splits, 4..16)!
kernel void fa_gqa_prefill_splitkv_nax(
    device bfloat* q_in               [[buffer(0)]], // [q_heads, B, 256]
    device bfloat* k_cache            [[buffer(1)]], // [pool_pages, kv_heads, 256, 256]
    device bfloat* v_cache            [[buffer(2)]],
    device float*  part_o             [[buffer(3)]], // [NK, B, q_heads, 256]
    device float2* part_ml            [[buffer(4)]], // [NK, B, q_heads] = (m_log2, l_sum)
    constant FaAttnParams& p          [[buffer(5)]],
    device const uint32_t* page_table [[buffer(6)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h   = tgid.x;
    uint qb0 = tgid.y * 32u;
    uint sp  = tgid.z;
    uint NK  = p.tree_base_pos;
    if (h >= p.q_heads || qb0 >= p.B || sp >= NK) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint kv_end = p.start_pos + qb0 + q_cnt;
    uint n_blk64 = (kv_end + 63u) >> 6;
    uint blk_per_sp = (n_blk64 + NK - 1u) / NK;
    uint kv_lo = sp * blk_per_sp * 64u;
    uint kv_hi = min(kv_end, (sp + 1u) * blk_per_sp * 64u);

    if (kv_lo >= kv_hi) {
        for (uint rr = sg; rr < q_cnt; rr += 4u) {
            if (lane == 0u) part_ml[((uint64_t)sp * p.B + (qb0 + rr)) * p.q_heads + h] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    device bfloat* q_ptr = q_in + ((uint64_t)h * p.B) * 256u;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages;

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (sg == 0u) { sm_m[lane] = -INFINITY; sm_l[lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_ptr, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(256, 64));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const float sc_log2 = p.scale * 1.4426950408889634f;
    for (uint k0 = kv_lo; k0 < kv_hi; k0 += 64u) {
        uint k_cnt = min(64u, kv_hi - k0);
        uint pg = pt[k0 >> 8];
        uint64_t pbase = ((uint64_t)pg * p.kv_heads + kvh) * 65536ull + (uint64_t)(k0 & 255u) * 256u;
        auto mK  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache + pbase, dextents<int32_t, 2>(256, (int32_t)k_cnt));
        auto tVp = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache + pbase, dextents<int32_t, 2>(256, (int32_t)k_cnt));
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float ps = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tVp.slice(0,   0);
        auto mV1 = tVp.slice(128, 0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    uint64_t sp_base = (uint64_t)sp * p.B;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                uint64_t off0 = ((sp_base + (qb0 + rr)) * p.q_heads + h) * 256u + col;
                part_o[off0]        = cO0[i];
                part_o[off0 + 128u] = cO1[i];
            }
        }
    }
    for (uint rr = sg; rr < q_cnt; rr += 4u) {
        if (lane == 0u) part_ml[(sp_base + (qb0 + rr)) * p.q_heads + h] = float2(sm_m[rr], sm_l[rr]);
    }
}

// Grid = (q_heads=16, B), TG = (128): combine NK partial softmax blocks + apply output gate!
kernel void fa_gqa_prefill_splitkv_reduce_gate(
    device const float*  part_o  [[buffer(0)]],
    device const float2* part_ml [[buffer(1)]],
    device const bfloat* gate_in [[buffer(2)]],
    device bfloat*       out     [[buffer(3)]],
    constant FaAttnParams& p     [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint NK = p.tree_base_pos;
    float gm = -INFINITY;
    for (uint sp = 0u; sp < NK; ++sp) {
        float2 ml = part_ml[((uint64_t)sp * p.B + b) * p.q_heads + h];
        if (ml.y > 0.0f) gm = max(gm, ml.x);
    }
    float o0 = 0.0f, o1 = 0.0f, gl = 0.0f;
    for (uint sp = 0u; sp < NK; ++sp) {
        float2 ml = part_ml[((uint64_t)sp * p.B + b) * p.q_heads + h];
        if (ml.y > 0.0f) {
            float w = metal::fast::exp2(ml.x - gm);
            uint64_t po = (((uint64_t)sp * p.B + b) * p.q_heads + h) * 256u + tid;
            o0 = fma(part_o[po],        w, o0);
            o1 = fma(part_o[po + 128u], w, o1);
            gl += ml.y * w;
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    uint64_t off0 = ((uint64_t)b * p.q_heads + h) * 256u + tid;
    out[off0]        = (bfloat)(o0 * inv_l * sigmoid_f32((float)gate_in[off0]));
    out[off0 + 128u] = (bfloat)(o1 * inv_l * sigmoid_f32((float)gate_in[off0 + 128u]));
}

// ============================================================================
// Move 37 R5: Zero-RSS Exact GPU Batched Top-K (1 <= K <= 64, oMLX PR #6203)
// Aliases sc_mlp_gu (100.7 MB idle after lm_head -> 0.00 MB extra RSS!)
// ============================================================================
struct TopkDynParams {
    uint B, V, K, chunks;
};

kernel void topk_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int32_t* part_ids   [[buffer(2)]],
    constant TopkDynParams& p  [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

kernel void topk_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    device int32_t* argmax_out     [[buffer(4)]],
    constant TopkDynParams& p      [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * p.K;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;

    float lv[8];
    int32_t li[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[7] || (v == lv[7] && id < li[7])) {
            uint pos = 7u;
            while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
            }
            lv[pos] = v; li[pos] = id;
        }
    }

    uint ptr = 0u;
    float ceil_v = INFINITY;
    int32_t ceil_i = -1;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t obase = (uint64_t)b * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        if (ptr == 8u) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
            for (uint i = tid; i < total; i += 256u) {
                float v = pv[i]; int32_t id = pi[i];
                if (v > ceil_v || (v == ceil_v && id <= ceil_i)) continue;
                if (v > lv[7] || (v == lv[7] && id < li[7])) {
                    uint pos = 7u;
                    while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                        lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
                    }
                    lv[pos] = v; li[pos] = id;
                }
            }
            ptr = 0u;
        }
        float mv = lv[ptr];
        int32_t mi = li[ptr];
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                out_vals[obase + k] = mv;
                out_ids[obase + k] = mi;
                if (k == 0u) argmax_out[b] = mi;
                sv[0] = mv; si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = sv[0]; ceil_i = si[0];
        if (ptr < 8u && li[ptr] == ceil_i) ++ptr;
    }
}

// ============================================================================
// Move 37 R7: High-Occupancy 8-SG Single-Buffered Prefill NAX + 128B-Burst
// Direct-Write & Fused GU+SwiGLU Target/DFlash Decode Kernels (M=8..64)!
// ============================================================================

// A1. 8KB Single-Buffered 8-SG BF16 NAX Prefill (BM=128, BN=64, BK=64, TG=256 -> 4 TGs/core = 32 SGs/core!)
kernel void gemm_mlx4_nax_m128_sb8(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW[4096];
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 16u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 64u + c_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint2 q = *(device const uint2*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            unpack_u4_8_bf4_m128(q.x, sc, bi, dst + 0u);
            unpack_u4_8_bf4_m128(q.y, sc, bi, dst + 2u);
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i] + (add_r ? (float)aux[off] : 0.0f);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

// B1. Complete 128B-Burst Bank-Free LDS=264 BN=16 BK=256 Direct MLX4 to m64
kernel void gemm_mlx4_bn16_bk256_m64(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[16u * 264u]; gemm_mlx4_bn16_bk256_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// B4. Bank-Free LDS=136 Direct-Write BN=32 BK=128 MLX4 (8.5KB smW, single BK=128 NAX + hoisted prefetch!) + m64 SK
template <int BM>
inline void gemm_mlx4_bn32_bk128_direct_impl(
    device half* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p, threadgroup half* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 136u;
    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint g_add = c_lane >> 1;
    threadgroup half4* dst = (threadgroup half4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* w_row = W + (uint64_t)r_glob * kw;
    device const bfloat*   s_row = S + (uint64_t)r_glob * kg;
    device const bfloat*   b_row = B_bias + (uint64_t)r_glob * kg;

    if (valid_r) {
        half sc = (half)(float)s_row[g_add], bi = (half)(float)b_row[g_add];
        uint4 q = *(device const uint4*)(w_row + (c_off >> 3));
        half4 h0, h1;
        unpack8_magic_h4(q.x, sc, bi, h0, h1); dst[0] = h0; dst[1] = h1;
        unpack8_magic_h4(q.y, sc, bi, h0, h1); dst[2] = h0; dst[3] = h1;
        unpack8_magic_h4(q.z, sc, bi, h0, h1); dst[4] = h0; dst[5] = h1;
        unpack8_magic_h4(q.w, sc, bi, h0, h1); dst[6] = h0; dst[7] = h1;
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint kn = k0 + 128u;
        uint4 qn = uint4(0u); half scn = 0.0h, bin = 0.0h;
        if (kn < p.K && valid_r) {
            uint gn = (kn >> 6) + g_add;
            scn = (half)(float)s_row[gn];
            bin = (half)(float)b_row[gn];
            qn  = *(device const uint4*)(w_row + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half4 h0, h1;
                unpack8_magic_h4(qn.x, scn, bin, h0, h1); dst[0] = h0; dst[1] = h1;
                unpack8_magic_h4(qn.y, scn, bin, h0, h1); dst[2] = h0; dst[3] = h1;
                unpack8_magic_h4(qn.z, scn, bin, h0, h1); dst[4] = h0; dst[5] = h1;
                unpack8_magic_h4(qn.w, scn, bin, h0, h1); dst[6] = h0; dst[7] = h1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) {
            uint64_t off = (uint64_t)row * p.N + col;
            float val = cC[i] + (add_r ? (float)aux[off] : 0.0f);
            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
            else       ((device float*)C)[off]  = val;
        }
    }
}

kernel void gemm_mlx4_bn32_bk128_direct_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_direct_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_direct_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_direct_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_direct_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_direct_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_direct_m64(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_direct_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_sk_m64(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_sk_impl<64>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

// B5. Fused Bank-Free LDS=136 Direct BN=32 BK=128 MLX4 Gate+Up+SwiGLU -> Half16 (8.5KB smW, single BK=128 NAX + hoisted prefetch!)
template <int BM>
inline void gemm_mlx4_bn32_bk128_gu_silu_impl(
    device half* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device half* Y_act, constant MlxParams& p, threadgroup half* smW, uint2 tgid, uint tid
) {
    uint I = p.N;
    uint num_n = (I + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= I || m0 >= p.M) return;

    constexpr uint LDS = 136u;
    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u;
    uint r_g = n0 + r_loc, r_u = r_g + I;
    bool valid_r = (r_g < I);
    uint g_add = c_lane >> 1;
    threadgroup half4* dst = (threadgroup half4*)(smW + r_loc * LDS + c_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g = (k0 >> 6) + g_add;
        uint w_col = (k0 + c_off) >> 3;
        if (valid_r) {
            half sc = (half)(float)S[(uint64_t)r_g * kg + g];
            half bi = (half)(float)B_bias[(uint64_t)r_g * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_g * kw + w_col);
            half4 h0, h1;
            unpack8_magic_h4(q.x, sc, bi, h0, h1); dst[0] = h0; dst[1] = h1;
            unpack8_magic_h4(q.y, sc, bi, h0, h1); dst[2] = h0; dst[3] = h1;
            unpack8_magic_h4(q.z, sc, bi, h0, h1); dst[4] = h0; dst[5] = h1;
            unpack8_magic_h4(q.w, sc, bi, h0, h1); dst[6] = h0; dst[7] = h1;
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint4 qu = uint4(0u); half scu = 0.0h, biu = 0.0h;
        if (valid_r) {
            scu = (half)(float)S[(uint64_t)r_u * kg + g];
            biu = (half)(float)B_bias[(uint64_t)r_u * kg + g];
            qu  = *(device const uint4*)(W + (uint64_t)r_u * kw + w_col);
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cG);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            half4 h0, h1;
            unpack8_magic_h4(qu.x, scu, biu, h0, h1); dst[0] = h0; dst[1] = h1;
            unpack8_magic_h4(qu.y, scu, biu, h0, h1); dst[2] = h0; dst[3] = h1;
            unpack8_magic_h4(qu.z, scu, biu, h0, h1); dst[4] = h0; dst[5] = h1;
            unpack8_magic_h4(qu.w, scu, biu, h0, h1); dst[6] = h0; dst[7] = h1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mA, tSmW, cU);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) {
        auto idx = cG.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < I) {
            float gval = cG[i];
            float act = (gval / (1.0f + fast::exp(-gval))) * cU[i];
            Y_act[(uint64_t)row * I + col] = (half)act;
        }
    }
}

kernel void gemm_mlx4_bn32_bk128_gu_silu_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device half* Y_act [[buffer(4)]], constant MlxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_gu_silu_impl<8>(A, W, S, B_bias, Y_act, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_gu_silu_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device half* Y_act [[buffer(4)]], constant MlxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_gu_silu_impl<16>(A, W, S, B_bias, Y_act, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_gu_silu_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device half* Y_act [[buffer(4)]], constant MlxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_gu_silu_impl<32>(A, W, S, B_bias, Y_act, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_gu_silu_m64(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device half* Y_act [[buffer(4)]], constant MlxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_gu_silu_impl<64>(A, W, S, B_bias, Y_act, p, smW, tgid, tid); }

// C3. Q4_0 BN=32 BK=128 SK m64 (Bank-Free LDS=136)
kernel void gemm_q4_bn32_bk128_sk_m64(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_q4_bn32_bk128_sk_impl<64>(A, W, S, C_part, p, smW, tgid, tid); }

// D3. Move 37 R9 Bank-Free LDS=72 + Hoisted Prefetch BN=64, BK=64 Split-K MLX4 NAX
template <int BM>
inline void gemm_mlx4_bn64_bk64_sk_impl(
    device half* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C_part, constant SplitKParams& p, threadgroup half* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_groups = p.K >> 6;
    uint g_chunk  = (n_groups + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * g_chunk) << 6;
    uint k_end    = min(p.K, ((sk + 1u) * g_chunk) << 6);
    if (k_start >= k_end) return;

    constexpr uint LDS = 72u;
    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 64>()).slice<64, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup half4* dst = (threadgroup half4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* w_row = W + (uint64_t)r_glob * kw;
    device const bfloat*   s_row = S + (uint64_t)r_glob * kg;
    device const bfloat*   b_row = B_bias + (uint64_t)r_glob * kg;

    if (valid_r) {
        uint g0 = k_start >> 6;
        half sc = (half)(float)s_row[g0], bi = (half)(float)b_row[g0];
        uint4 q = *(device const uint4*)(w_row + ((k_start + c_off) >> 3));
        half4 h0, h1;
        unpack8_magic_h4(q.x, sc, bi, h0, h1); dst[0] = h0; dst[1] = h1;
        unpack8_magic_h4(q.y, sc, bi, h0, h1); dst[2] = h0; dst[3] = h1;
        unpack8_magic_h4(q.z, sc, bi, h0, h1); dst[4] = h0; dst[5] = h1;
        unpack8_magic_h4(q.w, sc, bi, h0, h1); dst[6] = h0; dst[7] = h1;
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint kn = k0 + 64u;
        uint4 qn = uint4(0u); half scn = 0.0h, bin = 0.0h;
        if (kn < k_end && valid_r) {
            uint gn = kn >> 6;
            scn = (half)(float)s_row[gn];
            bin = (half)(float)b_row[gn];
            qn  = *(device const uint4*)(w_row + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half4 h0, h1;
                unpack8_magic_h4(qn.x, scn, bin, h0, h1); dst[0] = h0; dst[1] = h1;
                unpack8_magic_h4(qn.y, scn, bin, h0, h1); dst[2] = h0; dst[3] = h1;
                unpack8_magic_h4(qn.z, scn, bin, h0, h1); dst[4] = h0; dst[5] = h1;
                unpack8_magic_h4(qn.w, scn, bin, h0, h1); dst[6] = h0; dst[7] = h1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
    }
}

kernel void gemm_mlx4_bn64_bk64_sk_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_mlx4_bn64_bk64_sk_impl<8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn64_bk64_sk_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_mlx4_bn64_bk64_sk_impl<16>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn64_bk64_sk_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_mlx4_bn64_bk64_sk_impl<32>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn64_bk64_sk_m64(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_mlx4_bn64_bk64_sk_impl<64>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

// D4. Bank-Free LDS=72 + Hoisted Prefetch BN=64, BK=64 Split-K Q4_0 DFlash NAX
template <int BM>
inline void gemm_q4_bn64_bk64_sk_impl(
    device half* A, device const uint32_t* W, device const half* S,
    device float* C_part, constant SplitKParams& p, threadgroup half* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_groups = p.K >> 6;
    uint g_chunk  = (n_groups + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * g_chunk) << 6;
    uint k_end    = min(p.K, ((sk + 1u) * g_chunk) << 6);
    if (k_start >= k_end) return;

    constexpr uint LDS = 72u;
    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 64>()).slice<64, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 5;
    uint r_loc = tid >> 1, c_lane = tid & 1u, c_off = c_lane * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup half4* dst = (threadgroup half4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* w_row = W + (uint64_t)r_glob * kw;
    device const half*     s_row = S + (uint64_t)r_glob * kg;

    if (valid_r) {
        uint g0 = (k_start >> 5) + c_lane;
        half sc = s_row[g0];
        uint4 q = *(device const uint4*)(w_row + ((k_start + c_off) >> 3));
        half4 h0, h1;
        unpack8_q4_magic_h4(q.x, sc, h0, h1); dst[0] = h0; dst[1] = h1;
        unpack8_q4_magic_h4(q.y, sc, h0, h1); dst[2] = h0; dst[3] = h1;
        unpack8_q4_magic_h4(q.z, sc, h0, h1); dst[4] = h0; dst[5] = h1;
        unpack8_q4_magic_h4(q.w, sc, h0, h1); dst[6] = h0; dst[7] = h1;
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint kn = k0 + 64u;
        uint4 qn = uint4(0u); half scn = 0.0h;
        if (kn < k_end && valid_r) {
            uint gn = (kn >> 5) + c_lane;
            scn = s_row[gn];
            qn  = *(device const uint4*)(w_row + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half4 h0, h1;
                unpack8_q4_magic_h4(qn.x, scn, h0, h1); dst[0] = h0; dst[1] = h1;
                unpack8_q4_magic_h4(qn.y, scn, h0, h1); dst[2] = h0; dst[3] = h1;
                unpack8_q4_magic_h4(qn.z, scn, h0, h1); dst[4] = h0; dst[5] = h1;
                unpack8_q4_magic_h4(qn.w, scn, h0, h1); dst[6] = h0; dst[7] = h1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
    }
}

kernel void gemm_q4_bn64_bk64_sk_m8(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_q4_bn64_bk64_sk_impl<8>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn64_bk64_sk_m16(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_q4_bn64_bk64_sk_impl<16>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn64_bk64_sk_m32(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_q4_bn64_bk64_sk_impl<32>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn64_bk64_sk_m64(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_q4_bn64_bk64_sk_impl<64>(A, W, S, C_part, p, smW, tgid, tid); }

// ============================================================================
// Move 37 R8 Winner Kernels: 16KB Double-Buffered 1-Barrier 8-SG Swizzled BF16 NAX
// Prefill + 8KB Direct BN=64 BK=64 Half-NAX lm_head (B=33..64)!
// ============================================================================

// R8 Prefill Winner: 16KB Double-Buffered 1-Barrier/Iter 8-SG Swizzled BF16 NAX Prefill (BM=128 BN=64 BK=64)
kernel void gemm_mlx4_nax_m128_db16_bf16_8sg(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.x * 128u;
    uint n0 = stripe_tile_id(tgid.y, num_n) * 64u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW0[4096], smW1[4096];
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW0, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW1, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 16u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint sm_off = r_loc * 64u + c_off;
    device const uint32_t* w_row = W + (uint64_t)r_glob * kw;
    device const bfloat*   s_row = S + (uint64_t)r_glob * kg;
    device const bfloat*   b_row = B_bias + (uint64_t)r_glob * kg;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)((buf == 0u ? smW0 : smW1) + sm_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)s_row[g];
            float bi = (float)b_row[g];
            uint2 q = *(device const uint2*)(w_row + ((k0 + c_off) >> 3));
            unpack_u4_8_bf4_m128(q.x, sc, bi, dst + 0u);
            unpack_u4_8_bf4_m128(q.y, sc, bi, dst + 2u);
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) {
            uint64_t off = (uint64_t)row * p.N + col;
            float val = cC[i] + (add_r ? (float)aux[off] : 0.0f);
            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
            else       ((device float*)C)[off]  = val;
        }
    }
}

// D1: Bank-Free LDS=72 + Hoisted Prefetch Direct-Write BN=64 BK=64 Half-NAX (lm_head B=33..64!)
template <int BM>
inline void gemm_mlx4_bn64_bk64_dir_impl(
    device half* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p, threadgroup half* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 72u;
    auto tA   = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 64>()).slice<64, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup half4* dst = (threadgroup half4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* w_row = W + (uint64_t)r_glob * kw;
    device const bfloat*   s_row = S + (uint64_t)r_glob * kg;
    device const bfloat*   b_row = B_bias + (uint64_t)r_glob * kg;

    if (valid_r) {
        half sc = (half)(float)s_row[0], bi = (half)(float)b_row[0];
        uint4 q = *(device const uint4*)(w_row + (c_off >> 3));
        half4 h0, h1;
        unpack8_magic_h4(q.x, sc, bi, h0, h1); dst[0] = h0; dst[1] = h1;
        unpack8_magic_h4(q.y, sc, bi, h0, h1); dst[2] = h0; dst[3] = h1;
        unpack8_magic_h4(q.z, sc, bi, h0, h1); dst[4] = h0; dst[5] = h1;
        unpack8_magic_h4(q.w, sc, bi, h0, h1); dst[6] = h0; dst[7] = h1;
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint kn = k0 + 64u;
        uint4 qn = uint4(0u); half scn = 0.0h, bin = 0.0h;
        if (kn < p.K && valid_r) {
            uint gn = kn >> 6;
            scn = (half)(float)s_row[gn];
            bin = (half)(float)b_row[gn];
            qn  = *(device const uint4*)(w_row + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half4 h0, h1;
                unpack8_magic_h4(qn.x, scn, bin, h0, h1); dst[0] = h0; dst[1] = h1;
                unpack8_magic_h4(qn.y, scn, bin, h0, h1); dst[2] = h0; dst[3] = h1;
                unpack8_magic_h4(qn.z, scn, bin, h0, h1); dst[4] = h0; dst[5] = h1;
                unpack8_magic_h4(qn.w, scn, bin, h0, h1); dst[6] = h0; dst[7] = h1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) {
            uint64_t off = (uint64_t)row * p.N + col;
            float val = cC[i] + (add_r ? (float)aux[off] : 0.0f);
            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
            else       ((device float*)C)[off]  = val;
        }
    }
}

kernel void gemm_mlx4_bn64_bk64_dir_m64(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_mlx4_bn64_bk64_dir_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// ============================================================================
// Move 37 R9 Hybrid Pareto Prefill: Bank-Free Padded LDS + Hoisted Prefetch!
// ============================================================================

// P2: 17.0 KiB 2-TG/Core 8-SG Bank-Free LDS=136 + Hoisted Prefetch (BM=128 BN=64 BK=128 — wins N>=16384!)
kernel void gemm_mlx4_nax_m128_sb_lds136_8sg(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.x * 128u;
    uint n0 = stripe_tile_id(tgid.y, num_n) * 64u;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 136u;
    threadgroup bfloat smW[64u * LDS];
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 64>()).slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint g_add = c_lane >> 1;
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* w_row = W + (uint64_t)r_glob * kw;
    device const bfloat*   s_row = S + (uint64_t)r_glob * kg;
    device const bfloat*   b_row = B_bias + (uint64_t)r_glob * kg;

    if (valid_r) {
        float sc = (float)s_row[g_add], bi = (float)b_row[g_add];
        uint4 q = *(device const uint4*)(w_row + (c_off >> 3));
        unpack_u4_8_bf4_m128(q.x, sc, bi, dst + 0u);
        unpack_u4_8_bf4_m128(q.y, sc, bi, dst + 2u);
        unpack_u4_8_bf4_m128(q.z, sc, bi, dst + 4u);
        unpack_u4_8_bf4_m128(q.w, sc, bi, dst + 6u);
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint kn = k0 + 128u;
        uint4 qn = uint4(0u); float scn = 0.0f, bin = 0.0f;
        if (kn < p.K && valid_r) {
            uint gn = (kn >> 6) + g_add;
            scn = (float)s_row[gn]; bin = (float)b_row[gn];
            qn  = *(device const uint4*)(w_row + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                unpack_u4_8_bf4_m128(qn.x, scn, bin, dst + 0u);
                unpack_u4_8_bf4_m128(qn.y, scn, bin, dst + 2u);
                unpack_u4_8_bf4_m128(qn.z, scn, bin, dst + 4u);
                unpack_u4_8_bf4_m128(qn.w, scn, bin, dst + 6u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) {
            uint64_t off = (uint64_t)row * p.N + col;
            float val = cC[i] + (add_r ? (float)aux[off] : 0.0f);
            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
            else       ((device float*)C)[off]  = val;
        }
    }
}

// P3: 8.5 KiB 3-TG/Core 4-SG Bank-Free LDS=136 + Hoisted Prefetch (BM=128 BN=32 BK=128 — Wide-N 3-TG/core!)
kernel void gemm_mlx4_nax_m128_n32_bk128_4sg(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint m0 = tgid.x * 128u;
    uint n0 = stripe_tile_id(tgid.y, num_n) * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 136u;
    threadgroup bfloat smW[32u * LDS];
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(128, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint g_add = c_lane >> 1;
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* w_row = W + (uint64_t)r_glob * kw;
    device const bfloat*   s_row = S + (uint64_t)r_glob * kg;
    device const bfloat*   b_row = B_bias + (uint64_t)r_glob * kg;

    if (valid_r) {
        float sc = (float)s_row[g_add], bi = (float)b_row[g_add];
        uint4 q = *(device const uint4*)(w_row + (c_off >> 3));
        unpack_u4_8_bf4_m128(q.x, sc, bi, dst + 0u);
        unpack_u4_8_bf4_m128(q.y, sc, bi, dst + 2u);
        unpack_u4_8_bf4_m128(q.z, sc, bi, dst + 4u);
        unpack_u4_8_bf4_m128(q.w, sc, bi, dst + 6u);
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint kn = k0 + 128u;
        uint4 qn = uint4(0u); float scn = 0.0f, bin = 0.0f;
        if (kn < p.K && valid_r) {
            uint gn = (kn >> 6) + g_add;
            scn = (float)s_row[gn]; bin = (float)b_row[gn];
            qn  = *(device const uint4*)(w_row + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                unpack_u4_8_bf4_m128(qn.x, scn, bin, dst + 0u);
                unpack_u4_8_bf4_m128(qn.y, scn, bin, dst + 2u);
                unpack_u4_8_bf4_m128(qn.z, scn, bin, dst + 4u);
                unpack_u4_8_bf4_m128(qn.w, scn, bin, dst + 6u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) {
            uint64_t off = (uint64_t)row * p.N + col;
            float val = cC[i] + (add_r ? (float)aux[off] : 0.0f);
            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
            else       ((device float*)C)[off]  = val;
        }
    }
}



// ============================================================================
// Move 37 Round 10 Super-Kernels (Stage 1: Prefill)
// ============================================================================

// R10-P1: 256-TG dv=16 GDN WY Stage 2 (5.5 KiB TGM -> 3+ TGs/core!) + Inline Mid-Chunk Prefix Checkpoint!
// Grid = (8, 32, 1), TG = (128, 1, 1)
kernel void gdn_wy_stage2_c32_dv16(
    device bfloat* w_in        [[buffer(0)]],
    device const bfloat* u_in  [[buffer(1)]],
    device bfloat* qs_in       [[buffer(2)]],
    device bfloat* ks_in       [[buffer(3)]],
    device bfloat* p_in        [[buffer(4)]],
    device const float* gend_in[[buffer(5)]],
    device const float* ssm_in [[buffer(6)]],
    device float* ssm_out      [[buffer(7)]],
    device bfloat* y_out       [[buffer(8)]],
    constant GdnWyParams& p    [[buffer(9)]],
    device float* ssm_chk_out  [[buffer(10)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    uint dv_tile = tgid.x;
    uint hv      = tgid.y;
    if (dv_tile >= 8u || hv >= 32u) return;
    uint dv0 = dv_tile * 16u;
    bool zero_init = (p.in_buf_mask == 0xFFFFFFFFFFFFFFFFull);
    uint in_slot  = p.slot + ((!zero_init && ((p.in_buf_mask >> p.slot) & 1ull)) ? p.max_slots : 0u);
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1ull) ? p.max_slots : 0u);
    uint c_chk = (p.chk_r > 0u) ? ((p.chk_r + 31u) >> 5) : 0u;

    uint64_t hv_off = ((uint64_t)hv * 128u + dv0) * 128u;
    device const float* sin_sub  = ssm_in  + (uint64_t)in_slot  * p.ssm_stride + hv_off;
    device float*       sout_sub = ssm_out + (uint64_t)out_slot * p.ssm_stride + hv_off;
    device float*       schk_sub = ssm_chk_out + hv_off;

    constexpr uint LDS_S = 136u;
    constexpr uint LDS_U = 20u;
    threadgroup bfloat smS[16u * LDS_S];  // 4,352 B (bank-free!)
    threadgroup bfloat smUt[32u * LDS_U]; // 1,280 B -> 5.5 KiB total (3+ TGs/core!)

    auto tSmS  = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS_S, 16>, tensor_inline>(smS,  extents<int32_t, (int32_t)LDS_S, 16>()).slice<128, 16>(0, 0);
    auto tSmUt = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS_U, 32>, tensor_inline>(smUt, extents<int32_t, (int32_t)LDS_U, 32>()).slice<16, 32>(0, 0);

    constexpr auto descWS  = matmul2d_descriptor(32, 16,  128, false, true,  false);
    constexpr auto descPU  = matmul2d_descriptor(32, 16,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descUpd = matmul2d_descriptor(16, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descWS,  execution_simdgroups<4>> opWS;
    matmul2d<descPU,  execution_simdgroups<4>> opPU;
    matmul2d<descUpd, execution_simdgroups<4>> opUpd;

    auto tDummyK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in, extents<int32_t, 128, 32>());
    auto cS = opUpd.get_destination_cooperative_tensor<decltype(tSmUt), decltype(tDummyK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            cS[k] = zero_init ? 0.0f : sin_sub[(uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = 0u, len = 0u;
        gdn_wy_chunk_bounds(c, p, t0, len);
        uint64_t ch_idx = (uint64_t)c * 32u + hv;

        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                auto idx = cS.get_multidimensional_index(k);
                smS[(uint)idx[1] * LDS_S + (uint)idx[0]] = (bfloat)cS[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(w_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cWS = opWS.get_destination_cooperative_tensor<decltype(tW), decltype(tSmS), float>();
        opWS.run(tW, tSmS, cWS);
        device const bfloat* u_ptr = u_in + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                auto idx = cWS.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                float ut = (i < len) ? ((float)u_ptr[i * 128u + dv0 + dvl] - cWS[k]) : 0.0f;
                smUt[i * LDS_U + dvl] = (bfloat)ut;
            }
        }

        auto tQs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qs_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cQS = opWS.get_destination_cooperative_tensor<decltype(tQs), decltype(tSmS), float>();
        opWS.run(tQs, tSmS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(p_in + ch_idx * 1024u, extents<int32_t, 32, 32>());
        auto cY = opPU.get_destination_cooperative_tensor<decltype(tP), decltype(tSmUt), float>();
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) if (cY.is_valid_element(k)) cY[k] = cQS[k];
        opPU.run(tP, tSmUt, cY);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) {
            if (cY.is_valid_element(k)) {
                auto idx = cY.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                if (i < len) y_out[(uint64_t)(t0 + i) * 4096u + hv * 128u + dv0 + dvl] = (bfloat)cY[k];
            }
        }

        float g_end = gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) if (cS.is_valid_element(k)) cS[k] *= g_end;
        auto tKs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        opUpd.run(tSmUt, tKs, cS);

        if (c_chk != 0u && (c + 1u) == c_chk) {
            #pragma clang loop unroll(full)
            for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
                if (cS.is_valid_element(k)) {
                    auto idx = cS.get_multidimensional_index(k);
                    schk_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            sout_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
        }
    }
}

// R10-P2: EXACT 16.000 KiB (2 TGs/core!) 4-SG BQ=32 (4 Q-heads x 8 toks) BK=128 NAX FlashPrefill D=256!
// Union aliases FP32 sm.s[32*128] (16,384 B exact) with sm.d.{p[32*128], alpha[32], l_out[32], any_rescale[4]} (8,464 B)!
// Grid = (4, ceil(B / 8), 1), TG = (128, 1, 1)
kernel void fa_gqa_prefill_nax_gqa32_bk128_16k(
    device bfloat* q_gqa              [[buffer(0)]], // [4, B * 4, 256]
    device const bfloat* gate_in      [[buffer(1)]], // [B, 16, 256]
    device bfloat* k_cache            [[buffer(2)]], // [pool_pages, 4, 256, 256]
    device bfloat* v_cache            [[buffer(3)]], // [pool_pages, 4, 256, 256]
    device bfloat* out                [[buffer(4)]], // [B, 16, 256]
    constant FaAttnParams& p          [[buffer(5)]],
    device const uint32_t* page_table [[buffer(6)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint hkv = tgid.x;
    uint n_qb = (p.B + 7u) >> 3;
    if (hkv >= p.kv_heads || tgid.y >= n_qb) return;
    uint r0 = (n_qb - 1u - tgid.y) * 8u; // Longest causal tiles first!
    uint rc = min(8u, p.B - r0);
    uint q_rows = rc * 4u;
    uint kv_end = p.start_pos + r0 + rc;

    union FaGqa32_16K {
        float s[32 * 128]; // 16,384 B EXACT -> 2 TGs/core!
        struct {
            bfloat p[32 * 128];   // 8,192 B
            float  alpha[32];     // 128 B
            float  l_out[32];     // 128 B
            uint   any_rescale[4];// 16 B
        } d;
    };
    threadgroup FaGqa32_16K sm;

    device bfloat* q_base = q_gqa + ((uint64_t)hkv * p.B + r0) * 4ull * 256ull;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(256, 128));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sm.d.p, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    uint qr = tid >> 2;
    uint col0 = (tid & 3u) * 32u;
    uint qpos = p.start_pos + r0 + (qr >> 2);
    float m_old = -INFINITY;
    float l_old = 0.0f;

    for (uint k0 = 0u; k0 < kv_end; k0 += 128u) {
        uint k_cnt = min(128u, kv_end - k0);
        uint pg = pt[k0 >> 8];
        uint64_t pbase = ((uint64_t)pg * p.kv_heads + hkv) * 65536ull + (uint64_t)(k0 & 255u) * 256u;
        auto mK  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache + pbase, dextents<int32_t, 2>(256, (int32_t)k_cnt));
        auto tVp = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache + pbase, dextents<int32_t, 2>(256, (int32_t)k_cnt));
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        opQK.run(tQ, mK, cS);
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm.s[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_unmasked = (k_cnt == 128u) && (k0 + 127u <= p.start_pos + r0) && (qr < q_rows);
        float m_loc = -INFINITY;
        if (full_unmasked) {
            for (uint j = 0u; j < 32u; ++j) m_loc = max(m_loc, sm.s[qr * 128u + col0 + j]);
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                uint cidx = col0 + j;
                float s = (qr < q_rows && cidx < k_cnt && k0 + cidx <= qpos) ? sm.s[qr * 128u + cidx] : -INFINITY;
                m_loc = max(m_loc, s);
            }
        }
        float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
        float m_new = max(m_old, m_blk);
        float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
        float l_loc = 0.0f;
        bfloat pb[32];
        if (full_unmasked) {
            for (uint j = 0u; j < 32u; ++j) {
                float pr = metal::fast::exp2(sm.s[qr * 128u + col0 + j] - m_new);
                pb[j] = (bfloat)pr;
                l_loc += pr;
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                uint cidx = col0 + j;
                float s = (qr < q_rows && cidx < k_cnt && k0 + cidx <= qpos) ? sm.s[qr * 128u + cidx] : -INFINITY;
                float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - m_new);
                pb[j] = (bfloat)pr;
                l_loc += pr;
            }
        }
        float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
        l_blk += simd_shuffle_xor(l_blk, 2);
        m_old = m_new;
        l_old = l_old * alpha + l_blk;
        uint sg_any = simd_or((alpha != 1.0f && k0 > 0u) ? 1u : 0u);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 32u; ++j) sm.d.p[qr * 128u + col0 + j] = pb[j];
        if ((tid & 3u) == 0u) sm.d.alpha[qr] = alpha;
        if (lane == 0u) sm.d.any_rescale[sg] = sg_any;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sm.d.any_rescale[0] | sm.d.any_rescale[1] | sm.d.any_rescale[2] | sm.d.any_rescale[3]) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm.d.alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tVp.slice(0,   0);
        auto mV1 = tVp.slice(128, 0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 3u) == 0u) sm.d.l_out[qr] = l_old;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], qrow = (uint)idx[1];
            uint ro_i = qrow >> 2;
            if (ro_i < rc && col < 128u) {
                uint hq = (hkv << 2) + (qrow & 3u);
                float inv_l = (sm.d.l_out[qrow] > 0.0f) ? (1.0f / sm.d.l_out[qrow]) : 0.0f;
                uint64_t off0 = ((uint64_t)(r0 + ro_i) * p.q_heads + hq) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// R10-D1: Shared-KV GQA-4 Grouped Vectorized Decode/Verify SDPA (8.000 KiB = 4 TGs/core, 4x fewer KV loads, Paged KV!)
// Grid = (kv_heads=4, B, 1), TG = (128 = 4 SGs, 1, 1) -> 1 Q-head per SG, 8 elems/lane (2x bfloat4), 0 merge barrier!
template <bool OUT_HALF>
inline void fa_gqa_decode_grouped_r10_impl(
    device const bfloat* q_in,
    device const bfloat* gate_in,
    device const bfloat* k_cache,
    device const bfloat* v_cache,
    device const int32_t* slot_ids,
    device const uint32_t* pos_ids,
    device void* out_buf,
    constant FaAttnParams& p,
    device const uint32_t* page_table,
    threadgroup bfloat* smK,
    threadgroup bfloat* smV,
    uint2 tgid, uint tid, uint sg, uint lane
) {
    const uint kvh = tgid.x;
    const uint b   = tgid.y;
    if (kvh >= p.kv_heads || b >= p.B) return;

    const uint hq   = (kvh << 2) + sg;
    const uint slot = (uint)slot_ids[b];
    const uint pos  = pos_ids[b];
    const uint kv_end = pos + 1u;

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc2 = p.scale * LOG2E;

    const uint64_t q_off = ((uint64_t)b * p.q_heads + hq) * 256u;
    const float4 q0 = float4(*(device const bfloat4*)(q_in + q_off + lane * 4u)) * sc2;
    const float4 q1 = float4(*(device const bfloat4*)(q_in + q_off + 128u + lane * 4u)) * sc2;

    device const uint32_t* pt = page_table + (uint64_t)slot * p.max_pages;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);

    const uint lk_tok = tid >> 4;
    const uint lk_d16 = (tid & 15u) * 16u;

    const uint n_pg = (kv_end + 255u) >> 8;
    for (uint pi = 0u; pi < n_pg; ++pi) {
        const uint pg = pt[pi];
        const uint64_t pbase = ((uint64_t)pg * p.kv_heads + kvh) * 65536ull;
        device const bfloat* kb = k_cache + pbase;
        device const bfloat* vb = v_cache + pbase;
        const uint p_end = min(256u, kv_end - (pi << 8));
        for (uint p0 = 0u; p0 < p_end; p0 += 8u) {
            const uint cnt = min(8u, p_end - p0);
            if (lk_tok < cnt) {
                const uint kp = p0 + lk_tok;
                device const bfloat4* ks = (device const bfloat4*)(kb + (uint64_t)kp * 256u + lk_d16);
                device const bfloat4* vs = (device const bfloat4*)(vb + (uint64_t)kp * 256u + lk_d16);
                threadgroup bfloat4* kd  = (threadgroup bfloat4*)(smK + lk_tok * 256u + lk_d16);
                threadgroup bfloat4* vd  = (threadgroup bfloat4*)(smV + lk_tok * 256u + lk_d16);
                kd[0] = ks[0]; kd[1] = ks[1]; kd[2] = ks[2]; kd[3] = ks[3];
                vd[0] = vs[0]; vd[1] = vs[1]; vd[2] = vs[2]; vd[3] = vs[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0u; k < cnt; ++k) {
                const float4 k0 = float4(*(threadgroup const bfloat4*)(smK + k * 256u + lane * 4u));
                const float4 k1 = float4(*(threadgroup const bfloat4*)(smK + k * 256u + 128u + lane * 4u));
                const float4 v0 = float4(*(threadgroup const bfloat4*)(smV + k * 256u + lane * 4u));
                const float4 v1 = float4(*(threadgroup const bfloat4*)(smV + k * 256u + 128u + lane * 4u));

                const float score = simd_sum(dot(q0, k0) + dot(q1, k1));
                const float mn = max(m_val, score);
                const float a  = (m_val == -INFINITY) ? 0.0f : fast::exp2(m_val - mn);
                const float w  = fast::exp2(score - mn);
                l_val = l_val * a + w;
                m_val = mn;
                o0 = fma(v0, float4(w), o0 * a);
                o1 = fma(v1, float4(w), o1 * a);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    const float4 g0 = float4(*(device const bfloat4*)(gate_in + q_off + lane * 4u));
    const float4 g1 = float4(*(device const bfloat4*)(gate_in + q_off + 128u + lane * 4u));
    const float4 r0 = (o0 * inv_l) * float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
    const float4 r1 = (o1 * inv_l) * float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
    if (OUT_HALF) {
        *(device half4*)((device half*)out_buf + q_off + lane * 4u)        = half4(r0);
        *(device half4*)((device half*)out_buf + q_off + 128u + lane * 4u) = half4(r1);
    } else {
        *(device bfloat4*)((device bfloat*)out_buf + q_off + lane * 4u)        = bfloat4(r0);
        *(device bfloat4*)((device bfloat*)out_buf + q_off + 128u + lane * 4u) = bfloat4(r1);
    }
}

kernel void fa_gqa_decode_grouped_r10(
    device const bfloat* q_in [[buffer(0)]], device const bfloat* gate_in [[buffer(1)]],
    device const bfloat* k_cache [[buffer(2)]], device const bfloat* v_cache [[buffer(3)]],
    device const int32_t* slot_ids [[buffer(4)]], device const uint32_t* pos_ids [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant FaAttnParams& p [[buffer(7)]],
    device const uint32_t* page_table [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat smK[8 * 256];
    threadgroup bfloat smV[8 * 256];
    fa_gqa_decode_grouped_r10_impl<false>(q_in, gate_in, k_cache, v_cache, slot_ids, pos_ids, out, p, page_table, smK, smV, tgid, tid, sg, lane);
}

kernel void fa_gqa_decode_grouped_h16_r10(
    device const bfloat* q_in [[buffer(0)]], device const bfloat* gate_in [[buffer(1)]],
    device const bfloat* k_cache [[buffer(2)]], device const bfloat* v_cache [[buffer(3)]],
    device const int32_t* slot_ids [[buffer(4)]], device const uint32_t* pos_ids [[buffer(5)]],
    device half* out [[buffer(6)]], constant FaAttnParams& p [[buffer(7)]],
    device const uint32_t* page_table [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat smK[8 * 256];
    threadgroup bfloat smV[8 * 256];
    fa_gqa_decode_grouped_r10_impl<true>(q_in, gate_in, k_cache, v_cache, slot_ids, pos_ids, out, p, page_table, smK, smV, tgid, tid, sg, lane);
}


// ============================================================================
// Move 37 R10: Single-Pass BM=128 Half-NAX Instantiations (1x Weight Read for B=65..128!)
// Unlocks 1x-weight-read c64 64x2, c32 32x4, c16 16x6..8, and K=127 PLD!
// ============================================================================
kernel void gemm_mlx4_bn16_bk256_m128(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[16u * 264u]; gemm_mlx4_bn16_bk256_impl<128>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_direct_m128(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_direct_impl<128>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_gu_silu_m128(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device half* Y_act [[buffer(4)]], constant MlxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_gu_silu_impl<128>(A, W, S, B_bias, Y_act, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn64_bk64_dir_m128(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_mlx4_bn64_bk64_dir_impl<128>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_bn32_bk128_sk_m128(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[32u * 136u]; gemm_mlx4_bn32_bk128_sk_impl<128>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn64_bk64_sk_m128(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[64u * 72u]; gemm_q4_bn64_bk64_sk_impl<128>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void draft_lm_hnax_m128(
    device half* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half smW[16u * 264u]; draft_lm_hnax_impl<128>(A, W, S, B_bias, C, p, smW, tgid, tid); }
