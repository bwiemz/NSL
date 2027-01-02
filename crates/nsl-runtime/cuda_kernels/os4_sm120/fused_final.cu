// SM120 (RTX PRO 4500 Blackwell) Track B — Fused OS4-RHT4-PrecondQMC-v16 Kernel v16
// Target: -gencode=arch=compute_120a,code=sm_120a (CUDA 13.5, Pure C++/PTX, Zero PyTorch headers)
//
// Phase 1, Iteration 2 (`fused_final`): Single-Pass 128-Elem Warp-Tiled `PrecondQMCAdamWv16`
//   Preserves all `fused_v7` kernels (CE, CUB sparse embed, clip, SwiGLU E2M1 4/6, FP8 RMSNorm)
//   and adds 0-SMEM, 0-barrier, 0-temp-VRAM single-pass optimizer kernels (§3B):
//     1. `precond_opt_os4_linear_final_kernel` (1 warp = 128 flat elems = 1 s-blk = 2 m/dW-blks = 4 OS4-blks):
//        Fuses dW INT8/64 dequant + 6-stage warp inverse RHT-64 (replaces SGEMM!) + *d_clip_s
//        + s_prev/m_prev unpack + strict-order FP32 AdamW + LOG_S_16_ZP s quant + Sym-INT4 m_tilde quant
//        + OS4_B32_16 dequant + _fp16_k2_top_mean_scale_update + QMC-SR OS4 nibble pack.
//        Includes compile-time `EXT_RNG` parity template for bit-exact Angle 1 testing.
//     2. `precond_opt_int8_exempt_final_kernel` (ExemptInt8Linear: blk-64 INT8 weight, blk-64 m, blk-128 s).
//     3. `precond_opt_int8_embed_chunk_final_kernel` (TiedInt8Embedding 4096-row chunk: blk-64 INT8 w/g,
//        blk-128 m, blk-128 s, global QMC index `s*cols + local`).
//     4. `norm_qmc_bf16_adamw_final_kernel` (multi-tensor 1-launch over all 1D RMSNorm params).
//     5. `embed_grad_norm_sq_int8_blk64_final_kernel` (1-launch fused norm_sq + VarSub over tied embed grad).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublasLt.h>
#include <cub/cub.cuh>

#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <unordered_map>

// =============================================================================
// 1. Shared sm_120a Device Primitives (Bit-Exact to final_format.py)
// =============================================================================

static constexpr uint32_t kRHT64_NEG_LO = 0xD26B2D46u;
static constexpr uint32_t kRHT64_NEG_HI = 0x4E35A994u;

struct OptHParamsFINAL {
    float lr;
    float wd_factor;      // float32(1.0 - lr * wd)
    float b1;
    float one_m_b1;       // float32(1.0 - b1)
    float b2;
    float one_m_b2;       // float32(1.0 - b2)
    float eps;
    float bc1;            // float32(1.0 - b1 ** step_t)
    float bc2_sqrt;       // float32(sqrt(1.0 - b2 ** step_t))
    float inv_log2_step;  // float32(14.0 / (1.5 * log2(10.0)))
    int32_t step_off_i32;
    uint32_t iid_step_key;
    float max_grad_norm;
    uint32_t rng_step;
    float lr_muon;
    float wd_factor_muon;
};
static_assert(sizeof(OptHParamsFINAL) == 64, "OptHParamsFINAL must be 64 bytes");

struct NormDescFINAL {
    __nv_bfloat16* param;
    const void* grad;
    float* m;
    float* v;
    int32_t n;
    uint32_t layer_seed;
    int32_t has_state;
    int32_t grad_is_bf16;
};

static __device__ __forceinline__ float clamp_nan_safe(float x, float lo, float hi) {
    return isnan(x) ? x : fminf(fmaxf(x, lo), hi);
}

static __device__ __forceinline__ uint32_t fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

static __device__ __forceinline__ uint8_t cvt_f32_to_ue4m3(float x) {
    float cx = fminf(fmaxf(x, 0.0f), 448.0f);
    uint16_t packed = 0;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
                 : "=h"(packed)
                 : "f"(cx), "f"(0.0f));
    uint8_t b = (uint8_t)(packed & 0x7Fu);
    if (b == 0x7Fu) b = 0x7Eu;
    return b;
}

static __device__ __forceinline__ float cvt_ue4m3_to_f32(uint8_t b) {
    uint16_t packed = (uint16_t)(b & 0x7Fu);
    uint32_t h2 = 0;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(packed));
    __half_raw hr;
    hr.x = (unsigned short)(h2 & 0xFFFFu);
    return __half2float(__half(hr));
}

static __device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2_rtn(float v0, float v1) {
    float c0 = clamp_nan_safe(v0, -448.0f, 448.0f);
    float c1 = clamp_nan_safe(v1, -448.0f, 448.0f);
    uint16_t packed = 0;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
                 : "=h"(packed)
                 : "f"(c0), "f"(c1));
    return packed;
}

static __device__ __forceinline__ uint8_t cvt_f32_to_e4m3_rtn(float v) {
    uint16_t p = cvt_f32x2_to_e4m3x2_rtn(v, 0.0f);
    return (uint8_t)(p & 0xFFu);
}

static __device__ __forceinline__ float2 e4m3x2_to_f32x2_dev(uint16_t packed2) {
    uint32_t h2 = 0;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(packed2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

static __device__ __forceinline__ float e4m3_to_f32_dev(uint8_t b) {
    return e4m3x2_to_f32x2_dev((uint16_t)b).x;
}

static __device__ __forceinline__ uint8_t e2m1_rtn_code_dev(float x) {
    uint16_t tmp = 0;
    asm volatile(
        "{ .reg .b8 b0;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  mov.b16 %0, {b0, 0}; }\n"
        : "=h"(tmp)
        : "f"(x), "f"(0.0f));
    return (uint8_t)(tmp & 0x0Fu);
}

static __device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2_rtn(float x0, float x1) {
    uint16_t tmp = 0;
    asm volatile(
        "{ .reg .b8 b0;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  mov.b16 %0, {b0, 0}; }\n"
        : "=h"(tmp)
        : "f"(x0), "f"(x1));
    return (uint8_t)(tmp & 0xFFu);
}

static __device__ __forceinline__ float2 cvt_e2m1x2_to_f32x2_dev(uint8_t b) {
    uint32_t h2 = 0;
    uint16_t b16 = (uint16_t)b;
    asm volatile(
        "{ .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
        : "=r"(h2)
        : "h"(b16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

static __device__ __forceinline__ float e2m1_code_to_f32_dev(uint8_t c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kMag[c & 7u];
    return (c & 8u) ? -v : v;
}

static __device__ __forceinline__ float grp4_max_final(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

static __device__ __forceinline__ float grp4_sum_final(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

static __device__ __forceinline__ __nv_bfloat16 ceil_bf16_scale_dev(float amax_b) {
    float v = fminf(fmaxf(amax_b, 0.0f), 3.38e38f);
    uint32_t bits = __float_as_uint(v);
    uint32_t rounded = (bits + 0xFFFFu) & (~0xFFFFu);
    return __float2bfloat16_rn(__uint_as_float(rounded));
}

static __device__ __forceinline__ __half ceil_fp16_scale_dev(float amax_b) {
    float v = (amax_b > 0.0f) ? fminf(fmaxf(amax_b, 6.103515625e-5f), 65504.0f) : 0.0f;
    uint32_t bits = __float_as_uint(v);
    uint32_t rounded = (bits + 0x1FFFu) & (~0x1FFFu);
    return __float2half_rn(__uint_as_float(rounded));
}

static __device__ __forceinline__ __half sr_fp16_scale_dev(float val, uint32_t r13) {
    float v = (val > 0.0f) ? fminf(fmaxf(val, 6.103515625e-5f), 65504.0f) : 0.0f;
    uint32_t bits = __float_as_uint(v);
    uint32_t rounded = (bits + (r13 & 0x1FFFu)) & (~0x1FFFu);
    return __float2half_rn(__uint_as_float(rounded));
}

static __device__ __forceinline__ float stateless_reflected_u01_dev(
    uint32_t idx, uint32_t pair_seed, int is_odd)
{
    uint32_t h = (idx ^ pair_seed) * 73244475u;
    h = (h ^ (h >> 16)) * 73244475u;
    h = h ^ (h >> 16);
    float u = ((float)((h >> 9) & 0x7FFFFFu) + 0.5f) * (1.0f / 8388608.0f);
    return is_odd ? (1.0f - u) : u;
}

static __device__ __forceinline__ uint32_t qmc_golden_q32_dev(
    uint32_t idx, uint32_t layer_seed, uint32_t step_off)
{
    uint32_t h = (idx ^ layer_seed) * 73244475u;
    h = (h ^ (h >> 16)) * 73244475u;
    h = h ^ (h >> 16);
    return h + step_off;
}

static __device__ __forceinline__ float warp_max_32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    return v;
}

static __device__ __forceinline__ float halfwarp_max_16(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    return v;
}

static __device__ __forceinline__ float grp8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    return v;
}

static __device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

static __device__ __forceinline__ float halfwarp_sum_16(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
}

static __device__ __forceinline__ int halfwarp_sum_i32_16(int v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
}

static __device__ __forceinline__ float grp8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    return v;
}

static __device__ __forceinline__ int grp8_sum_i32(int v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    return v;
}

static __device__ __forceinline__ void atomic_max_f32_nonneg(float* addr, float val) {
    if (val > 0.0f) {
        atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
    }
}

template <typename T>
static __device__ __forceinline__ float to_f32_dev(T v);
template <>
__device__ __forceinline__ float to_f32_dev<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <>
__device__ __forceinline__ float to_f32_dev<float>(float v) { return v; }

template <typename T>
static __device__ __forceinline__ T from_f32_dev(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32_dev<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <>
__device__ __forceinline__ float from_f32_dev<float>(float v) { return v; }

// Exact inverse RHT-64 on half-warp (16 lanes x 4 elems = 64 elems, ZERO SMEM, ZERO barriers!):
//   z = s64 * (H64 * y) / 8
static __device__ __forceinline__ void inv_rht64_halfwarp_reg(float x[4], int lane) {
    // Stage 0 (stride 1) & Stage 1 (stride 2) in-lane:
    float a0 = __fadd_rn(x[0], x[1]);
    float a1 = __fsub_rn(x[0], x[1]);
    float a2 = __fadd_rn(x[2], x[3]);
    float a3 = __fsub_rn(x[2], x[3]);
    x[0] = __fadd_rn(a0, a2);
    x[2] = __fsub_rn(a0, a2);
    x[1] = __fadd_rn(a1, a3);
    x[3] = __fsub_rn(a1, a3);

    // Stages 2..5 (strides 4, 8, 16, 32) via xor 1, 2, 4, 8 (stays inside half-warp!):
    #pragma unroll
    for (int m = 1; m <= 8; m <<= 1) {
        bool keep_sum = ((lane & m) == 0);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, x[t], m);
            x[t] = keep_sum ? __fadd_rn(x[t], peer) : __fsub_rn(peer, x[t]);
        }
    }

    // Scale by 1/8 = 0.125f and apply _RHT64_SIGNS mask
    const int j_base = (lane & 15) << 2;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        float v = __fmul_rn(x[t], 0.125f);
        int j = j_base + t;
        uint32_t neg = (j < 32) ? ((kRHT64_NEG_LO >> j) & 1u) : ((kRHT64_NEG_HI >> (j - 32)) & 1u);
        x[t] = neg ? -v : v;
    }
}

// Shared s (blk-128) + m_tilde (blk-64 or blk-128) quantizer helper (exact eager float32 op order!)
template <bool M_BLK128, bool EXT_RNG>
static __device__ __forceinline__ void quant_precond_opt_pair_warp_final(
    const float m_new[4],
    const float s_new[4],
    const float* __restrict__ d_consts, // [31..46] log_s, [47..60] pos_lo, [61..74] pos_hi, [75..88] pos_inv
    float eps,
    float inv_log2_step,
    uint32_t seed_us,
    uint32_t seed_um,
    uint64_t rng_e0,       // flat global element base for IID hash (chunk-invariant!)
    uint64_t ext_e0,       // local flat element base for ext_u_s/ext_u_m
    const float* __restrict__ ext_u_s,
    const float* __restrict__ ext_u_m,
    uint8_t* __restrict__ s_q,
    __nv_bfloat16* __restrict__ s_sc,
    uint8_t* __restrict__ m_q,
    __nv_bfloat16* __restrict__ m_sc,
    uint64_t local_k,      // local warp-chunk index (128-elem block index inside this tensor/chunk)
    int lane)
{
    const float* log_s  = d_consts + 31;
    const float* pos_lo = d_consts + 47;
    const float* pos_hi = d_consts + 61;
    const float* pos_inv = d_consts + 75;
    const float kMinPos = __ldg(&log_s[1]);

    // 1. s = sqrt(v) in LOG_S_16_ZP blk-128 (full warp)
    float s_pos[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) s_pos[t] = fmaxf(s_new[t], 0.0f);
    float smax = fmaxf(fmaxf(s_pos[0], s_pos[1]), fmaxf(s_pos[2], s_pos[3]));
    float amax_s = warp_max_32(smax);
    __nv_bfloat16 s_sc_bf16 = ceil_bf16_scale_dev(amax_s);
    if (lane == 0) s_sc[local_k] = s_sc_bf16;

    float eff_s = __bfloat162float(s_sc_bf16);
    float inv_s = (eff_s > 0.0f) ? __fdiv_rn(1.0f, fmaxf(eff_s, 1e-38f)) : 0.0f;

    uint32_t cs[4];
    float s_q_deq[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        float sn = fminf(fmaxf(__fmul_rn(s_pos[t], inv_s), kMinPos), 1.0f);
        int lo = (int)floorf(__fadd_rn(__fmul_rn(log2f(sn), inv_log2_step), 14.0f));
        lo = min(max(lo, 0), 13);
        float lo_v = __ldg(&pos_lo[lo]);
        float hi_v = __ldg(&pos_hi[lo]);
        lo = lo + ((sn >= hi_v) ? 1 : 0) - ((sn < lo_v) ? 1 : 0);
        lo = min(max(lo, 0), 13);

        float p = fminf(fmaxf(__fmul_rn(__fsub_rn(sn, __ldg(&pos_lo[lo])), __ldg(&pos_inv[lo])), 0.0f), 1.0f);
        float u_s;
        if constexpr (EXT_RNG) {
            u_s = ext_u_s[ext_e0 + (uint64_t)(lane << 2) + (uint64_t)t];
        } else {
            uint32_t idx_h = (uint32_t)(rng_e0 + (uint64_t)(lane << 2) + (uint64_t)t);
            u_s = __fmul_rn((float)(fmix32(seed_us ^ idx_h) >> 8), 1.0f / 16777216.0f);
        }
        uint32_t pos_c = (uint32_t)(1 + lo + ((u_s < p) ? 1 : 0));
        cs[t] = (s_pos[t] > 0.0f) ? pos_c : 0u;
        s_q_deq[t] = __fmul_rn(__ldg(&log_s[cs[t]]), eff_s);
    }
    uint16_t s_pack2 = (uint16_t)((cs[0] & 0xFu) | ((cs[1] & 0xFu) << 4) | ((cs[2] & 0xFu) << 8) | ((cs[3] & 0xFu) << 12));
    *reinterpret_cast<uint16_t*>(s_q + (local_k << 6) + (uint64_t)(lane << 1)) = s_pack2;

    // 2. m_tilde = where(s_q_deq > 0, clamp(m_new / (s_q_deq + eps), -1.5, 1.5), 0)
    float mt[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (s_q_deq[t] > 0.0f) {
            float v = __fdiv_rn(m_new[t], __fadd_rn(s_q_deq[t], eps));
            mt[t] = fminf(fmaxf(v, -1.5f), 1.5f);
        } else {
            mt[t] = 0.0f;
        }
    }
    float mmax = fmaxf(fmaxf(fabsf(mt[0]), fabsf(mt[1])), fmaxf(fabsf(mt[2]), fabsf(mt[3])));
    float amax_m = M_BLK128 ? warp_max_32(mmax) : halfwarp_max_16(mmax);
    __nv_bfloat16 m_sc_bf16 = ceil_bf16_scale_dev(amax_m);
    if constexpr (M_BLK128) {
        if (lane == 0) m_sc[local_k] = m_sc_bf16;
    } else {
        if ((lane & 15) == 0) m_sc[(local_k << 1) + (uint64_t)(lane >> 4)] = m_sc_bf16;
    }

    float eff_m = __bfloat162float(m_sc_bf16);
    float inv_m = (eff_m > 0.0f) ? __fdiv_rn(1.0f, fmaxf(eff_m, 1e-38f)) : 0.0f;

    uint32_t cm[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        float xn = fminf(fmaxf(__fmul_rn(mt[t], inv_m), -1.0f), 1.0f);
        float u_m;
        if constexpr (EXT_RNG) {
            u_m = ext_u_m[ext_e0 + (uint64_t)(lane << 2) + (uint64_t)t];
        } else {
            uint32_t idx_h = (uint32_t)(rng_e0 + (uint64_t)(lane << 2) + (uint64_t)t);
            u_m = __fmul_rn((float)(fmix32(seed_um ^ idx_h) >> 8), 1.0f / 16777216.0f);
        }
        float qi = fminf(fmaxf(floorf(__fadd_rn(__fmul_rn(xn, 7.0f), u_m)), -7.0f), 7.0f);
        cm[t] = (uint32_t)((int)qi + 7);
    }
    uint16_t m_pack2 = (uint16_t)((cm[0] & 0xFu) | ((cm[1] & 0xFu) << 4) | ((cm[2] & 0xFu) << 8) | ((cm[3] & 0xFu) << 12));
    *reinterpret_cast<uint16_t*>(m_q + (local_k << 6) + (uint64_t)(lane << 1)) = m_pack2;
}

// =============================================================================
// 2. NEW v8 Kernels: Single-Pass 128-Elem PrecondQMCAdamWv16 (0 SMEM, 0 Barriers!)
// =============================================================================

__global__ void write_opt_hparams_final_kernel(
    OptHParamsFINAL* __restrict__ dst, OptHParamsFINAL val, uint32_t* __restrict__ d_rng_step_opt)
{
    *dst = val;
    if (d_rng_step_opt != nullptr) *d_rng_step_opt = val.rng_step;
}

// Kernel 8A: OS4_B32_16 Sub4BitLinear single-pass fused optimizer (1 warp = 128 flat elems)
template <bool HAS_STATE, bool EXT_RNG>
__global__ __launch_bounds__(256, 4) void precond_opt_os4_linear_final_kernel(
    uint8_t* __restrict__ w_packed,
    __half* __restrict__ w_scale_fp16,
    const int8_t* __restrict__ dw_q_int8,
    const __nv_bfloat16* __restrict__ dw_sc_bf16,
    uint8_t* __restrict__ m_q,
    __nv_bfloat16* __restrict__ m_sc,
    uint8_t* __restrict__ s_q,
    __nv_bfloat16* __restrict__ s_sc,
    const float* __restrict__ d_consts,
    const OptHParamsFINAL* __restrict__ hp,
    const float* __restrict__ d_clip_s,
    const int32_t* __restrict__ ext_r13,
    const float* __restrict__ ext_u_s,
    const float* __restrict__ ext_u_m,
    uint64_t n_chunks,
    uint32_t layer_seed)
{
    const float lr            = hp->lr;
    const float wd_factor     = hp->wd_factor;
    const float b1            = hp->b1;
    const float one_m_b1      = hp->one_m_b1;
    const float b2            = hp->b2;
    const float one_m_b2      = hp->one_m_b2;
    const float eps           = hp->eps;
    const float bc1           = hp->bc1;
    const float bc2_sqrt      = hp->bc2_sqrt;
    const float inv_log2_step = hp->inv_log2_step;
    const uint32_t step_off   = (uint32_t)hp->step_off_i32;
    const float clip_s        = *d_clip_s;

    const uint32_t seed_r13 = fmix32(layer_seed ^ hp->iid_step_key ^ (1u * 0x9E3779B9u));
    const uint32_t seed_us  = fmix32(layer_seed ^ hp->iid_step_key ^ (2u * 0x9E3779B9u));
    const uint32_t seed_um  = fmix32(layer_seed ^ hp->iid_step_key ^ (3u * 0x9E3779B9u));

    const float* nf4      = d_consts;
    const float* nf4_inv  = d_consts + 16;
    const float* log_s    = d_consts + 31;
    const float kInv167   = __fdiv_rn(1.0f, 127.0f);
    const float kInv7     = __fdiv_rn(1.0f, 7.0f);

    const int lane       = (int)threadIdx.x & 31;
    const int h          = lane >> 4; // half-warp (0 or 1): dW blk-64 & m blk-64
    const int q_grp      = lane >> 3; // 8-lane group (0..3): OS4 blk-32
    const uint64_t warp_id    = (uint64_t)blockIdx.x * 8ULL + (uint64_t)((int)threadIdx.x >> 5);
    const uint64_t warp_stride = (uint64_t)gridDim.x * 8ULL;

    for (uint64_t k = warp_id; k < n_chunks; k += warp_stride) {
        const uint64_t e0  = k << 7;
        const uint64_t b64 = (k << 1) + (uint64_t)h;

        // 1. Dequant dW INT8/64 + in-warp inverse RHT-64 + * clip_s
        const float dw_eff = __fmul_rn(__bfloat162float(dw_sc_bf16[b64]), kInv167);
        const uint32_t dw_raw = *reinterpret_cast<const uint32_t*>(dw_q_int8 + e0 + (uint64_t)(lane << 2));
        float z[4];
        z[0] = __fmul_rn((float)(int8_t)(dw_raw & 0xFFu), dw_eff);
        z[1] = __fmul_rn((float)(int8_t)((dw_raw >> 8) & 0xFFu), dw_eff);
        z[2] = __fmul_rn((float)(int8_t)((dw_raw >> 16) & 0xFFu), dw_eff);
        z[3] = __fmul_rn((float)(int8_t)((dw_raw >> 24) & 0xFFu), dw_eff);
        inv_rht64_halfwarp_reg(z, lane);

        // 2. Unpack s_prev & m_prev (if HAS_STATE) + strict-order AdamW
        float m_new[4], s_new[4], u_adam[4];
        if constexpr (HAS_STATE) {
            const float s_sc_old = __bfloat162float(s_sc[k]);
            const float m_sc_old = __bfloat162float(m_sc[b64]);
            const uint16_t s_p2  = *reinterpret_cast<const uint16_t*>(s_q + (k << 6) + (uint64_t)(lane << 1));
            const uint16_t m_p2  = *reinterpret_cast<const uint16_t*>(m_q + (k << 6) + (uint64_t)(lane << 1));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float g = __fmul_rn(z[t], clip_s);
                uint32_t cs_old = (s_p2 >> (t << 2)) & 0xFu;
                uint32_t cm_old = (m_p2 >> (t << 2)) & 0xFu;
                float sp = __fmul_rn(__ldg(&log_s[cs_old]), s_sc_old);
                float mt_old = __fmul_rn(__fmul_rn((float)((int)cm_old - 7), kInv7), m_sc_old);
                float mp = __fmul_rn(mt_old, sp);

                float mn = __fadd_rn(__fmul_rn(b1, mp), __fmul_rn(one_m_b1, g));
                float vn = __fadd_rn(__fmul_rn(b2, __fmul_rn(sp, sp)), __fmul_rn(one_m_b2, __fmul_rn(g, g)));
                float sn = __fsqrt_rn(fmaxf(vn, 0.0f));
                float mh = __fdiv_rn(mn, bc1);
                float sh = __fdiv_rn(sn, bc2_sqrt);
                m_new[t]  = mn;
                s_new[t]  = sn;
                u_adam[t] = fminf(fmaxf(__fdiv_rn(mh, __fadd_rn(sh, eps)), -3.0f), 3.0f);
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float g  = __fmul_rn(z[t], clip_s);
                float mn = __fmul_rn(one_m_b1, g);
                float vn = __fmul_rn(one_m_b2, __fmul_rn(g, g));
                float sn = __fsqrt_rn(fmaxf(vn, 0.0f));
                float mh = __fdiv_rn(mn, bc1);
                float sh = __fdiv_rn(sn, bc2_sqrt);
                m_new[t]  = mn;
                s_new[t]  = sn;
                u_adam[t] = fminf(fmaxf(__fdiv_rn(mh, __fadd_rn(sh, eps)), -3.0f), 3.0f);
            }
        }

        // 3. Quantize & store s_new (blk-128) and m_tilde (blk-64) FIRST -> frees m_new/s_new regs!
        quant_precond_opt_pair_warp_final<false, EXT_RNG>(
            m_new, s_new, d_consts, eps, inv_log2_step,
            seed_us, seed_um, e0, e0, ext_u_s, ext_u_m,
            s_q, s_sc, m_q, m_sc, k, lane);

        // 4. Weight dequant + w_cand + _fp16_k2_top_mean_scale_update + QMC-SR OS4_B32_16
        const uint64_t bw = (k << 2) + (uint64_t)q_grp;
        const __half old_sc_h = w_scale_fp16[bw];
        const float eff_old = __half2float(old_sc_h);
        const uint16_t w_p2 = *reinterpret_cast<const uint16_t*>(w_packed + (k << 6) + (uint64_t)(lane << 1));

        float w_cand[4];
        bool was_top[4];
        float loc_am = 0.0f;
        int loc_ktop = 0;
        float loc_tsum = 0.0f;
        const float th_top = __fmul_rn(0.999f, eff_old);

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t cw = (w_p2 >> (t << 2)) & 0xFu;
            float wd = __fmul_rn(__ldg(&nf4[cw]), eff_old);
            float wc = __fsub_rn(__fmul_rn(wd, wd_factor), __fmul_rn(lr, u_adam[t]));
            w_cand[t] = wc;
            float awc = fabsf(wc);
            loc_am = fmaxf(loc_am, awc);
            bool wt = (fabsf(wd) >= th_top) && (eff_old > 0.0f);
            was_top[t] = wt;
            if (wt) {
                loc_ktop += 1;
                loc_tsum = __fadd_rn(loc_tsum, awc);
            }
        }

        const float am      = grp8_max(loc_am);
        const int k_top     = grp8_sum_i32(loc_ktop);
        const float top_sum = grp8_sum(loc_tsum);
        const float top_mean = __fdiv_rn(top_sum, (float)(k_top > 1 ? k_top : 1));

        const bool big_exp  = (am > __fmul_rn(1.02f, eff_old));
        const bool full_shk = (am > 0.0f) && (am < __fmul_rn(0.72f, eff_old));
        const bool use_tm   = (k_top >= 1) && (top_mean >= __fmul_rn(0.85f, eff_old)) && (!big_exp) && (!full_shk);
        const bool new_c    = (k_top == 0) && (am > eff_old) && (!big_exp) && (!full_shk);
        const float target  = use_tm ? top_mean : am;

        uint32_t r13;
        if constexpr (EXT_RNG) {
            r13 = (uint32_t)ext_r13[bw];
        } else {
            r13 = fmix32(seed_r13 ^ (uint32_t)bw) & 0x1FFFu;
        }
        const __half new_sc_h = (big_exp || full_shk)
            ? ceil_fp16_scale_dev(am)
            : ((use_tm || new_c) ? sr_fp16_scale_dev(target, r13) : old_sc_h);
        if ((lane & 7) == 0) w_scale_fp16[bw] = new_sc_h;

        const float eff_blk = __half2float(new_sc_h);
        const float inv_eff = (eff_blk > 0.0f) ? __fdiv_rn(1.0f, fmaxf(eff_blk, 1e-38f)) : 0.0f;
        const float th_pin  = __fmul_rn(0.996f, eff_old);
        const float am_pin  = __fsub_rn(am, 1e-12f);

        uint32_t out_c[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float wc = w_cand[t];
            float xc = fminf(fmaxf(__fmul_rn(wc, inv_eff), -1.0f), 1.0f);
            int i = (xc >= __ldg(&nf4[8])) ? 8 : 0;
            i += (xc >= __ldg(&nf4[i + 4])) ? 4 : 0;
            i += (xc >= __ldg(&nf4[i + 2])) ? 2 : 0;
            i += (xc >= __ldg(&nf4[i + 1])) ? 1 : 0;
            i = min(i, 14);

            float p = fminf(fmaxf(__fmul_rn(__fsub_rn(xc, __ldg(&nf4[i])), __ldg(&nf4_inv[i])), 0.0f), 1.0f);
            uint32_t elem_idx = (uint32_t)(e0 + (uint64_t)(lane << 2) + (uint64_t)t);
            uint32_t q32 = qmc_golden_q32_dev(elem_idx, layer_seed, step_off);
            float u01 = __fmul_rn((float)((q32 >> 10) & 0x3FFFFFu), 1.0f / 4194304.0f);
            uint32_t code = (uint32_t)(i + ((u01 < p) ? 1 : 0));

            bool pin_m = ((use_tm && (k_top <= 2) && was_top[t] && (fabsf(wc) >= th_pin)) ||
                          (new_c && (fabsf(wc) >= am_pin))) && (am > 0.0f);
            if (pin_m) code = (wc >= 0.0f) ? 15u : 0u;
            out_c[t] = code;
        }
        uint16_t w_out2 = (uint16_t)((out_c[0] & 0xFu) | ((out_c[1] & 0xFu) << 4) | ((out_c[2] & 0xFu) << 8) | ((out_c[3] & 0xFu) << 12));
        *reinterpret_cast<uint16_t*>(w_packed + (k << 6) + (uint64_t)(lane << 1)) = w_out2;
    }
}

// Kernel 8B: ExemptInt8Linear & TiedInt8Embedding chunk single-pass optimizer
//   IS_EMBED=false: BF16 dw_bf16 input, m blk-64 (half-warp), idx_start=0
//   IS_EMBED=true:  INT8/64 g_int8/g_sc input, m blk-128 (full warp), QMC & IID idx = idx_start + local
template <bool IS_EMBED, bool HAS_STATE, bool EXT_RNG>
__global__ __launch_bounds__(256, 4) void precond_opt_int8_final_kernel(
    int8_t* __restrict__ w_int8,
    __half* __restrict__ w_scale_fp16,
    const void* __restrict__ grad_ptr,          // __nv_bfloat16* (exempt) OR int8_t* (embed)
    const __nv_bfloat16* __restrict__ grad_sc,  // nullptr (exempt) OR __nv_bfloat16* (embed)
    uint8_t* __restrict__ m_q,
    __nv_bfloat16* __restrict__ m_sc,
    uint8_t* __restrict__ s_q,
    __nv_bfloat16* __restrict__ s_sc,
    const float* __restrict__ d_consts,
    const OptHParamsFINAL* __restrict__ hp,
    const float* __restrict__ d_clip_s,
    const int32_t* __restrict__ ext_r13,
    const float* __restrict__ ext_u_s,
    const float* __restrict__ ext_u_m,
    uint64_t n_chunks,
    uint64_t idx_start,
    uint32_t layer_seed)
{
    const float lr            = hp->lr;
    const float wd_factor     = hp->wd_factor;
    const float b1            = hp->b1;
    const float one_m_b1      = hp->one_m_b1;
    const float b2            = hp->b2;
    const float one_m_b2      = hp->one_m_b2;
    const float eps           = hp->eps;
    const float bc1           = hp->bc1;
    const float bc2_sqrt      = hp->bc2_sqrt;
    const float inv_log2_step = hp->inv_log2_step;
    const uint32_t step_off   = (uint32_t)hp->step_off_i32;
    const float clip_s        = *d_clip_s;

    const uint32_t seed_r13 = fmix32(layer_seed ^ hp->iid_step_key ^ (1u * 0x9E3779B9u));
    const uint32_t seed_us  = fmix32(layer_seed ^ hp->iid_step_key ^ (2u * 0x9E3779B9u));
    const uint32_t seed_um  = fmix32(layer_seed ^ hp->iid_step_key ^ (3u * 0x9E3779B9u));

    const float* log_s  = d_consts + 31;
    const float kInv167 = __fdiv_rn(1.0f, 127.0f);
    const float kInv7   = __fdiv_rn(1.0f, 7.0f);

    const int lane       = (int)threadIdx.x & 31;
    const int h          = lane >> 4;
    const uint64_t warp_id    = (uint64_t)blockIdx.x * 8ULL + (uint64_t)((int)threadIdx.x >> 5);
    const uint64_t warp_stride = (uint64_t)gridDim.x * 8ULL;

    for (uint64_t k = warp_id; k < n_chunks; k += warp_stride) {
        const uint64_t e0     = k << 7;
        const uint64_t rng_e0 = idx_start + e0;
        const uint64_t b64    = (k << 1) + (uint64_t)h;

        // 1. Load gradient (exact _dequant_int8_blk64_scale16_core order for embed)
        float g_val[4];
        if constexpr (IS_EMBED) {
            const float g_sc_f = __bfloat162float(grad_sc[b64]);
            const uint32_t g_raw = *reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const int8_t*>(grad_ptr) + e0 + (uint64_t)(lane << 2));
            g_val[0] = __fmul_rn(__fmul_rn(__fmul_rn((float)(int8_t)(g_raw & 0xFFu), kInv167), g_sc_f), clip_s);
            g_val[1] = __fmul_rn(__fmul_rn(__fmul_rn((float)(int8_t)((g_raw >> 8) & 0xFFu), kInv167), g_sc_f), clip_s);
            g_val[2] = __fmul_rn(__fmul_rn(__fmul_rn((float)(int8_t)((g_raw >> 16) & 0xFFu), kInv167), g_sc_f), clip_s);
            g_val[3] = __fmul_rn(__fmul_rn(__fmul_rn((float)(int8_t)((g_raw >> 24) & 0xFFu), kInv167), g_sc_f), clip_s);
        } else {
            const uint2 g_raw = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const __nv_bfloat16*>(grad_ptr) + e0 + (uint64_t)(lane << 2));
            float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g_raw.x));
            float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g_raw.y));
            g_val[0] = __fmul_rn(gf0.x, clip_s);
            g_val[1] = __fmul_rn(gf0.y, clip_s);
            g_val[2] = __fmul_rn(gf1.x, clip_s);
            g_val[3] = __fmul_rn(gf1.y, clip_s);
        }

        // 2. Unpack s_prev & m_prev + strict-order AdamW
        float m_new[4], s_new[4], u_adam[4];
        if constexpr (HAS_STATE) {
            const float s_sc_old = __bfloat162float(s_sc[k]);
            const float m_sc_old = __bfloat162float(IS_EMBED ? m_sc[k] : m_sc[b64]);
            const uint16_t s_p2  = *reinterpret_cast<const uint16_t*>(s_q + (k << 6) + (uint64_t)(lane << 1));
            const uint16_t m_p2  = *reinterpret_cast<const uint16_t*>(m_q + (k << 6) + (uint64_t)(lane << 1));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float g = g_val[t];
                uint32_t cs_old = (s_p2 >> (t << 2)) & 0xFu;
                uint32_t cm_old = (m_p2 >> (t << 2)) & 0xFu;
                float sp = __fmul_rn(__ldg(&log_s[cs_old]), s_sc_old);
                float mt_old = __fmul_rn(__fmul_rn((float)((int)cm_old - 7), kInv7), m_sc_old);
                float mp = __fmul_rn(mt_old, sp);

                float mn = __fadd_rn(__fmul_rn(b1, mp), __fmul_rn(one_m_b1, g));
                float vn = __fadd_rn(__fmul_rn(b2, __fmul_rn(sp, sp)), __fmul_rn(one_m_b2, __fmul_rn(g, g)));
                float sn = __fsqrt_rn(fmaxf(vn, 0.0f));
                float mh = __fdiv_rn(mn, bc1);
                float sh = __fdiv_rn(sn, bc2_sqrt);
                m_new[t]  = mn;
                s_new[t]  = sn;
                u_adam[t] = fminf(fmaxf(__fdiv_rn(mh, __fadd_rn(sh, eps)), -3.0f), 3.0f);
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float g  = g_val[t];
                float mn = __fmul_rn(one_m_b1, g);
                float vn = __fmul_rn(one_m_b2, __fmul_rn(g, g));
                float sn = __fsqrt_rn(fmaxf(vn, 0.0f));
                float mh = __fdiv_rn(mn, bc1);
                float sh = __fdiv_rn(sn, bc2_sqrt);
                m_new[t]  = mn;
                s_new[t]  = sn;
                u_adam[t] = fminf(fmaxf(__fdiv_rn(mh, __fadd_rn(sh, eps)), -3.0f), 3.0f);
            }
        }

        // 3. Quantize & store s_new (blk-128) and m_tilde (blk-128 embed / blk-64 exempt)
        quant_precond_opt_pair_warp_final<IS_EMBED, EXT_RNG>(
            m_new, s_new, d_consts, eps, inv_log2_step,
            seed_us, seed_um, rng_e0, e0, ext_u_s, ext_u_m,
            s_q, s_sc, m_q, m_sc, k, lane);

        // 4. Weight INT8 blk-64 dequant + w_cand + _fp16_k2_top_mean_scale_update + QMC-SR INT8
        const __half old_sc_h = w_scale_fp16[b64];
        const float eff_old   = __half2float(old_sc_h);
        const uint32_t w_raw  = *reinterpret_cast<const uint32_t*>(w_int8 + e0 + (uint64_t)(lane << 2));

        float w_cand[4];
        bool was_top[4];
        float loc_am = 0.0f;
        int loc_ktop = 0;
        float loc_tsum = 0.0f;
        const float th_top = __fmul_rn(0.999f, eff_old);

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int8_t wi = (int8_t)((w_raw >> (t << 3)) & 0xFFu);
            float wd = __fmul_rn(__fmul_rn((float)wi, kInv167), eff_old);
            float wc = __fsub_rn(__fmul_rn(wd, wd_factor), __fmul_rn(lr, u_adam[t]));
            w_cand[t] = wc;
            float awc = fabsf(wc);
            loc_am = fmaxf(loc_am, awc);
            bool wt = (fabsf(wd) >= th_top) && (eff_old > 0.0f);
            was_top[t] = wt;
            if (wt) {
                loc_ktop += 1;
                loc_tsum = __fadd_rn(loc_tsum, awc);
            }
        }

        const float am       = halfwarp_max_16(loc_am);
        const int k_top      = halfwarp_sum_i32_16(loc_ktop);
        const float top_sum  = halfwarp_sum_16(loc_tsum);
        const float top_mean = __fdiv_rn(top_sum, (float)(k_top > 1 ? k_top : 1));

        const bool big_exp  = (am > __fmul_rn(1.02f, eff_old));
        const bool full_shk = (am > 0.0f) && (am < __fmul_rn(0.72f, eff_old));
        const bool use_tm   = (k_top >= 1) && (top_mean >= __fmul_rn(0.85f, eff_old)) && (!big_exp) && (!full_shk);
        const bool new_c    = (k_top == 0) && (am > eff_old) && (!big_exp) && (!full_shk);
        const float target  = use_tm ? top_mean : am;

        uint32_t r13;
        if constexpr (EXT_RNG) {
            r13 = (uint32_t)ext_r13[b64];
        } else {
            uint64_t rng_b64 = (idx_start >> 6) + b64;
            r13 = fmix32(seed_r13 ^ (uint32_t)rng_b64) & 0x1FFFu;
        }
        const __half new_sc_h = (big_exp || full_shk)
            ? ceil_fp16_scale_dev(am)
            : ((use_tm || new_c) ? sr_fp16_scale_dev(target, r13) : old_sc_h);
        if ((lane & 15) == 0) w_scale_fp16[b64] = new_sc_h;

        const float eff_blk = __half2float(new_sc_h);
        const float inv_eff = (eff_blk > 0.0f) ? __fdiv_rn(1.0f, fmaxf(eff_blk, 1e-38f)) : 0.0f;
        const float th_pin  = __fmul_rn(0.996f, eff_old);
        const float am_pin  = __fsub_rn(am, 1e-12f);

        uint32_t w_out4 = 0u;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float wc = w_cand[t];
            float wn = fminf(fmaxf(__fmul_rn(wc, inv_eff), -1.0f), 1.0f);
            uint32_t elem_idx = (uint32_t)(rng_e0 + (uint64_t)(lane << 2) + (uint64_t)t);
            uint32_t q32 = qmc_golden_q32_dev(elem_idx, layer_seed, step_off);
            float u01 = __fmul_rn((float)((q32 >> 10) & 0x3FFFFFu), 1.0f / 4194304.0f);
            int qi = (int)fminf(fmaxf(floorf(__fadd_rn(__fmul_rn(wn, 127.0f), u01)), -127.0f), 127.0f);

            bool pin_m = ((use_tm && (k_top <= 2) && was_top[t] && (fabsf(wc) >= th_pin)) ||
                          (new_c && (fabsf(wc) >= am_pin))) && (am > 0.0f);
            if (pin_m) qi = (wc >= 0.0f) ? 127 : -127;
            w_out4 |= ((uint32_t)(uint8_t)(int8_t)qi) << (t << 3);
        }
        *reinterpret_cast<uint32_t*>(w_int8 + e0 + (uint64_t)(lane << 2)) = w_out4;
    }
}

// Kernel 8C: Multi-tensor 1D RMSNorm QMC-SR BF16 AdamW (1 CTA per norm param)
__global__ __launch_bounds__(256, 4) void norm_qmc_bf16_adamw_final_kernel(
    const NormDescFINAL* __restrict__ descs,
    int n_norms,
    const OptHParamsFINAL* __restrict__ hp,
    const float* __restrict__ d_clip_s)
{
    const int nid = (int)blockIdx.x;
    if (nid >= n_norms) return;
    const NormDescFINAL d = descs[nid];
    const int n = d.n;

    const float lr        = hp->lr;
    const float b1        = hp->b1;
    const float one_m_b1  = hp->one_m_b1;
    const float b2        = hp->b2;
    const float one_m_b2  = hp->one_m_b2;
    const float eps       = hp->eps;
    const float bc1       = hp->bc1;
    const float bc2_sqrt  = hp->bc2_sqrt;
    const uint32_t step_off = (uint32_t)hp->step_off_i32;
    const float clip_s    = *d_clip_s;

    for (int i = (int)threadIdx.x; i < n; i += 256) {
        float g_raw = d.grad_is_bf16
            ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(d.grad)[i])
            : reinterpret_cast<const float*>(d.grad)[i];
        float g = __fmul_rn(g_raw, clip_s);

        float mn, vn;
        if (d.has_state) {
            mn = __fadd_rn(__fmul_rn(b1, d.m[i]), __fmul_rn(one_m_b1, g));
            vn = __fadd_rn(__fmul_rn(b2, d.v[i]), __fmul_rn(one_m_b2, __fmul_rn(g, g)));
        } else {
            mn = __fmul_rn(one_m_b1, g);
            vn = __fmul_rn(one_m_b2, __fmul_rn(g, g));
        }
        d.m[i] = mn;
        d.v[i] = vn;

        float u_norm = __fdiv_rn(__fdiv_rn(mn, bc1), __fadd_rn(__fdiv_rn(__fsqrt_rn(fmaxf(vn, 0.0f)), bc2_sqrt), eps));
        float w_cand = __fsub_rn(__bfloat162float(d.param[i]), __fmul_rn(lr, u_norm));
        float wc = fminf(fmaxf(w_cand, -3.3e38f), 3.3e38f);
        uint32_t bits = __float_as_uint(wc);
        uint32_t q32 = qmc_golden_q32_dev((uint32_t)i, d.layer_seed, step_off);
        uint32_t r16 = (q32 >> 16) & 0xFFFFu;
        uint32_t r16_eff = (wc >= 0.0f) ? r16 : (0xFFFFu - r16);
        uint32_t rounded = (bits + r16_eff) & (~0xFFFFu);
        d.param[i] = __float2bfloat16_rn(__uint_as_float(rounded));
    }
}

// Kernel 8D: Single-launch INT8/64 Tied Embedding grad norm_sq (replaces 12x chunk dequant in finish_step!)
__global__ __launch_bounds__(256, 4) void embed_grad_norm_sq_int8_blk64_final_kernel(
    const int8_t* __restrict__ g_int8,
    const __nv_bfloat16* __restrict__ g_sc,
    uint64_t n_blk64,
    float* __restrict__ part_sq)
{
    const float kInv167 = __fdiv_rn(1.0f, 127.0f);
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1 warp processes 1 blk-64 (2 elems/lane)
    float acc = 0.0f;
    const uint64_t warp_id = (uint64_t)blockIdx.x * 8ULL + (uint64_t)warp;
    const uint64_t stride  = (uint64_t)gridDim.x * 8ULL;

    for (uint64_t b = warp_id; b < n_blk64; b += stride) {
        const float sc = __bfloat162float(g_sc[b]);
        const uint64_t base = b << 6;
        float v0 = __fmul_rn(__fmul_rn((float)g_int8[base + (uint64_t)lane], kInv167), sc);
        float v1 = __fmul_rn(__fmul_rn((float)g_int8[base + (uint64_t)(lane + 32)], kInv167), sc);
        acc += v0 * v0 + v1 * v1;
    }

    acc = warp_sum_32(acc);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
        if (lane == 0) part_sq[blockIdx.x] = v;
    }
}

__global__ __launch_bounds__(256, 4) void varsub_clamp_add_final_kernel(
    const float* __restrict__ part_sq,
    int n_parts,
    float* __restrict__ dst_emb_sq,
    const float* __restrict__ var_sq_or_null)
{
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float acc = 0.0f;
    for (int i = tid; i < n_parts; i += 256) acc += part_sq[i];
    acc = warp_sum_32(acc);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) v += sm[w];
        if (var_sq_or_null != nullptr) v -= *var_sq_or_null;
        *dst_emb_sq = (v > 0.0f) ? v : 0.0f;
    }
}

// =============================================================================
// 3. Preserved v7 Kernels (CE, Sparse Embed, Clip, SwiGLU E2M1 4/6, FP8 RMSNorm)
// =============================================================================

__global__ __launch_bounds__(256, 4) void ce_chunk_lse_fwd_final_kernel(
    const __nv_bfloat16* __restrict__ logits_v,
    const int64_t* __restrict__ targets,
    int ct, int v0, int v_len, int V, int64_t ignore_index,
    float* __restrict__ lse_slice,
    float* __restrict__ target_logits_slice)
{
    const int row = (int)blockIdx.x;
    if (row >= ct || v_len <= 0) return;

    const int tid = (int)threadIdx.x;
    const int64_t tgt_row = targets[row];
    if (tgt_row == ignore_index || tgt_row < 0 || tgt_row >= (int64_t)V) {
        if (tid == 0) {
            lse_slice[row] = 0.0f;
            target_logits_slice[row] = 0.0f;
        }
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* lrow = logits_v + (size_t)row * (size_t)v_len;

    float m_loc = -INFINITY;
    float s_loc = 0.0f;

    const bool fast_vec = ((v_len & 7) == 0) && ((((uintptr_t)lrow) & 15ULL) == 0ULL);
    if (fast_vec) {
        const int n_vec = v_len >> 3;
        const uint4* lv = reinterpret_cast<const uint4*>(lrow);
        for (int i = tid; i < n_vec; i += 256) {
            uint4 raw = lv[i];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            float m8 = fmaxf(fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
                             fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y)));
            if (isnan(f0.x) || isnan(f0.y) || isnan(f1.x) || isnan(f1.y) ||
                isnan(f2.x) || isnan(f2.y) || isnan(f3.x) || isnan(f3.y)) {
                m_loc = NAN; s_loc = NAN; continue;
            }
            float m_new = (m_loc == -INFINITY) ? m8 : fmaxf(m_loc, m8);
            if (m_loc != -INFINITY) s_loc *= expf(m_loc - m_new);
            m_loc = m_new;
            s_loc += expf(f0.x - m_loc) + expf(f0.y - m_loc)
                   + expf(f1.x - m_loc) + expf(f1.y - m_loc)
                   + expf(f2.x - m_loc) + expf(f2.y - m_loc)
                   + expf(f3.x - m_loc) + expf(f3.y - m_loc);
        }
    } else {
        for (int i = tid; i < v_len; i += 256) {
            float val = __bfloat162float(lrow[i]);
            if (isnan(val) || isnan(m_loc)) {
                m_loc = NAN; s_loc = NAN;
            } else if (m_loc == -INFINITY) {
                m_loc = val; s_loc = 1.0f;
            } else if (val > m_loc) {
                s_loc = s_loc * expf(m_loc - val) + 1.0f;
                m_loc = val;
            } else {
                s_loc += expf(val - m_loc);
            }
        }
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, m_loc, d);
        float os = __shfl_xor_sync(0xFFFFFFFFu, s_loc, d);
        if (isnan(m_loc) || isnan(om)) {
            m_loc = NAN; s_loc = NAN;
        } else {
            float mn = fmaxf(m_loc, om);
            float t1 = (m_loc != -INFINITY) ? (s_loc * expf(m_loc - mn)) : 0.0f;
            float t2 = (om    != -INFINITY) ? (os    * expf(om    - mn)) : 0.0f;
            s_loc = t1 + t2;
            m_loc = mn;
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_s[8];
    if (lane == 0) { sm_m[warp] = m_loc; sm_s[warp] = s_loc; }
    __syncthreads();

    if (warp == 0) {
        float bm = (lane < 8) ? sm_m[lane] : -INFINITY;
        float bs = (lane < 8) ? sm_s[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, bm, d);
            float os = __shfl_xor_sync(0xFFFFFFFFu, bs, d);
            if (isnan(bm) || isnan(om)) {
                bm = NAN; bs = NAN;
            } else {
                float mn = fmaxf(bm, om);
                float t1 = (bm != -INFINITY) ? (bs * expf(bm - mn)) : 0.0f;
                float t2 = (om != -INFINITY) ? (os * expf(om - mn)) : 0.0f;
                bs = t1 + t2;
                bm = mn;
            }
        }
        if (lane == 0) {
            float blk_lse = (isnan(bm) || isnan(bs)) ? NAN : ((bs > 0.0f) ? (bm + logf(bs)) : -INFINITY);
            float old_lse = lse_slice[row];
            float new_lse;
            if (isnan(old_lse) || isnan(blk_lse)) new_lse = NAN;
            else if (old_lse == -INFINITY) new_lse = blk_lse;
            else if (blk_lse == -INFINITY) new_lse = old_lse;
            else {
                float hi = fmaxf(old_lse, blk_lse);
                float lo = fminf(old_lse, blk_lse);
                new_lse = hi + log1pf(expf(lo - hi));
            }
            lse_slice[row] = new_lse;

            int64_t tgt = targets[row];
            if (tgt >= (int64_t)v0 && tgt < (int64_t)(v0 + v_len)) {
                target_logits_slice[row] = __bfloat162float(lrow[tgt - (int64_t)v0]);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void ce_chunk_dlogits_inplace_final_kernel(
    __nv_bfloat16* __restrict__ logits_inout,
    const int64_t* __restrict__ targets,
    const float* __restrict__ lse_slice,
    const float* __restrict__ d_grad_out,
    const float* __restrict__ d_inv_valid,
    int ct, int v0, int v_len, int V, int64_t ignore_index)
{
    const int row  = (int)blockIdx.y;
    const int col0 = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 8;
    if (row >= ct || col0 >= v_len) return;

    const int64_t tgt_raw = targets[row];
    const bool is_valid = (tgt_raw != ignore_index) && (tgt_raw >= 0) && (tgt_raw < (int64_t)V);
    __nv_bfloat16* row_ptr = logits_inout + (size_t)row * (size_t)v_len;
    const bool fast_vec = ((v_len & 7) == 0) && ((((uintptr_t)row_ptr) & 15ULL) == 0ULL) && (col0 + 7 < v_len);

    if (!is_valid) {
        if (fast_vec) {
            *reinterpret_cast<uint4*>(row_ptr + col0) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int col = col0 + k;
                if (col < v_len) row_ptr[col] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    const float lse_r = lse_slice[row];
    const float scale = (*d_grad_out) * (*d_inv_valid);
    const int64_t t_local = tgt_raw - (int64_t)v0;

    if (fast_vec) {
        uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + col0);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

        float p[8] = {
            expf(f0.x - lse_r), expf(f0.y - lse_r),
            expf(f1.x - lse_r), expf(f1.y - lse_r),
            expf(f2.x - lse_r), expf(f2.y - lse_r),
            expf(f3.x - lse_r), expf(f3.y - lse_r)
        };
        if (t_local >= (int64_t)col0 && t_local < (int64_t)(col0 + 8)) {
            p[t_local - (int64_t)col0] -= 1.0f;
        }
        uint4 out_p;
        *reinterpret_cast<__nv_bfloat162*>(&out_p.x) = __float22bfloat162_rn(make_float2(p[0] * scale, p[1] * scale));
        *reinterpret_cast<__nv_bfloat162*>(&out_p.y) = __float22bfloat162_rn(make_float2(p[2] * scale, p[3] * scale));
        *reinterpret_cast<__nv_bfloat162*>(&out_p.z) = __float22bfloat162_rn(make_float2(p[4] * scale, p[5] * scale));
        *reinterpret_cast<__nv_bfloat162*>(&out_p.w) = __float22bfloat162_rn(make_float2(p[6] * scale, p[7] * scale));
        *reinterpret_cast<uint4*>(row_ptr + col0) = out_p;
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int col = col0 + k;
            if (col < v_len) {
                float p = expf(__bfloat162float(row_ptr[col]) - lse_r);
                if ((int64_t)col == t_local) p -= 1.0f;
                row_ptr[col] = __float2bfloat16_rn(p * scale);
            }
        }
    }
}

template <typename IdT>
__global__ void embed_init_key_val_final_kernel(
    const IdT* __restrict__ input_ids, uint32_t* __restrict__ keys_in, int32_t* __restrict__ vals_in,
    int T, int V, int64_t ignore_index)
{
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < T) {
        const int64_t raw = (int64_t)input_ids[i];
        const bool valid  = (raw != ignore_index) && (raw >= 0) && (raw < (int64_t)V);
        keys_in[i] = valid ? (uint32_t)raw : (uint32_t)V;
        vals_in[i] = (int32_t)i;
    }
}

__global__ void embed_mark_runs_final_kernel(
    const uint32_t* __restrict__ keys_sorted, int32_t* __restrict__ is_new, int T)
{
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < T) is_new[i] = (i == 0 || keys_sorted[i] != keys_sorted[i - 1]) ? 1 : 0;
}

__global__ void embed_scatter_runs_final_kernel(
    const uint32_t* __restrict__ keys_sorted, const int32_t* __restrict__ is_new, const int32_t* __restrict__ run_id,
    uint32_t* __restrict__ run_vid, int32_t* __restrict__ run_start, int32_t* __restrict__ run_end,
    int32_t* __restrict__ d_num_unique, int T)
{
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= T) return;
    int nw = is_new[i];
    int r  = run_id[i];
    if (nw) {
        run_vid[r]   = keys_sorted[i];
        run_start[r] = i;
        if (i > 0) run_end[r - 1] = i;
    }
    if (i == T - 1) {
        int last_r = r + nw - 1;
        run_end[last_r] = T;
        *d_num_unique = last_r + 1;
    }
}

template <typename GradT>
__global__ __launch_bounds__(256, 4) void embed_sparse_accum_int8_blk64_final_kernel(
    const uint32_t* __restrict__ run_vid, const int32_t* __restrict__ run_start, const int32_t* __restrict__ run_end,
    const int32_t* __restrict__ d_num_unique, const int32_t* __restrict__ vals_sorted,
    const GradT* __restrict__ grad_out, int8_t* __restrict__ g_int8, __nv_bfloat16* __restrict__ g_sc,
    float* __restrict__ d_var_sq_part, int V, int D, uint32_t pair_seed, int is_odd,
    const uint32_t* __restrict__ d_rng_step)
{
    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    pair_seed ^= step_xor;
    const int num_u = *d_num_unique;
    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int nb    = D >> 6;
    float err_acc   = 0.0f;

    for (int r = (int)blockIdx.x; r < num_u; r += (int)gridDim.x) {
        const uint32_t v = run_vid[r];
        if (v >= (uint32_t)V) continue;
        const int p0 = run_start[r];
        const int p1 = run_end[r];
        const size_t row_off = (size_t)v * (size_t)D;
        const size_t sc_off  = (size_t)v * (size_t)nb;

        for (int b = warp; b < nb; b += 8) {
            const int c0 = (b << 6) + lane;
            const int c1 = c0 + 32;
            const float sc_prev = __bfloat162float(g_sc[sc_off + (size_t)b]) * (1.0f / 127.0f);
            float cand0 = (float)g_int8[row_off + (size_t)c0] * sc_prev;
            float cand1 = (float)g_int8[row_off + (size_t)c1] * sc_prev;

            for (int p = p0; p < p1; ++p) {
                const size_t tok = (size_t)vals_sorted[p];
                cand0 += to_f32_dev(grad_out[tok * (size_t)D + (size_t)c0]);
                cand1 += to_f32_dev(grad_out[tok * (size_t)D + (size_t)c1]);
            }

            const float amax64 = warp_max_32(fmaxf(fabsf(cand0), fabsf(cand1)));
            const __nv_bfloat16 sc_new_bf16 = ceil_bf16_scale_dev(amax64);
            const float eff = __bfloat162float(sc_new_bf16);
            const float inv_eff = (eff > 0.0f) ? (127.0f / fmaxf(eff, 1e-38f)) : 0.0f;

            const uint32_t idx0 = (uint32_t)r * (uint32_t)D + (uint32_t)c0;
            const uint32_t idx1 = (uint32_t)r * (uint32_t)D + (uint32_t)c1;
            const float u0 = stateless_reflected_u01_dev(idx0, pair_seed, is_odd);
            const float u1 = stateless_reflected_u01_dev(idx1, pair_seed, is_odd);
            const float q0 = fminf(fmaxf(floorf(cand0 * inv_eff + u0), -127.0f), 127.0f);
            const float q1 = fminf(fmaxf(floorf(cand1 * inv_eff + u1), -127.0f), 127.0f);

            g_int8[row_off + (size_t)c0] = (int8_t)(int)q0;
            g_int8[row_off + (size_t)c1] = (int8_t)(int)q1;
            if (lane == 0) g_sc[sc_off + (size_t)b] = sc_new_bf16;

            const float deq_step = eff * (1.0f / 127.0f);
            const float d0 = cand0 - q0 * deq_step;
            const float d1 = cand1 - q1 * deq_step;
            err_acc += d0 * d0 + d1 * d1;
        }
    }

    err_acc = warp_sum_32(err_acc);
    __shared__ float sm_err[8];
    if (lane == 0) sm_err[warp] = err_acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_err[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
        if (lane == 0) d_var_sq_part[blockIdx.x] = v;
    }
}

__global__ void compute_grad_clip_scalar_final_kernel(
    const float* __restrict__ total_gn2, float max_grad_norm,
    float* __restrict__ out_gnorm, float* __restrict__ out_clip_s)
{
    float gn2 = *total_gn2;
    float gn = isnan(gn2) ? gn2 : sqrtf(gn2 > 0.0f ? gn2 : 0.0f);
    *out_gnorm = gn;
    float cs = 1.0f;
    if (max_grad_norm < 1e6f && gn > max_grad_norm) cs = max_grad_norm / (gn + 1e-6f);
    *out_clip_s = cs;
}

__global__ void write_i32_scalar_final_kernel(int32_t* __restrict__ dst, int32_t val) {
    *dst = val;
}

template <typename T_IO>
__global__ __launch_bounds__(256, 4) void swiglu_fwd_out_and_amax_final_kernel(
    const T_IO* __restrict__ gate, const T_IO* __restrict__ up, T_IO* __restrict__ out,
    float* __restrict__ d_amax_2, int64_t total_elems)
{
    const int64_t tid    = (int64_t)blockIdx.x * 256LL + (int64_t)threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * 256LL;
    float max_g = 0.0f, max_u = 0.0f;

    if constexpr (std::is_same<T_IO, __nv_bfloat16>::value) {
        const bool fast_vec =
            ((((uintptr_t)gate) & 15ULL) == 0ULL) &&
            ((((uintptr_t)up)   & 15ULL) == 0ULL) &&
            ((((uintptr_t)out)  & 15ULL) == 0ULL);
        if (fast_vec) {
            const int64_t n_vec = total_elems >> 3;
            const uint4* gv = reinterpret_cast<const uint4*>(gate);
            const uint4* uv = reinterpret_cast<const uint4*>(up);
            uint4* ov       = reinterpret_cast<uint4*>(out);
            for (int64_t i = tid; i < n_vec; i += stride) {
                uint4 rg = gv[i], ru = uv[i];
                float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
                float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
                float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.z));
                float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.w));
                float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
                float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
                float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
                float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));

                max_g = fmaxf(max_g, fmaxf(fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))),
                                           fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y)))));
                max_u = fmaxf(max_u, fmaxf(fmaxf(fmaxf(fabsf(u0.x), fabsf(u0.y)), fmaxf(fabsf(u1.x), fabsf(u1.y))),
                                           fmaxf(fmaxf(fabsf(u2.x), fabsf(u2.y)), fmaxf(fabsf(u3.x), fabsf(u3.y)))));
                auto silu_mul = [](float g, float u) -> float { return (g / (1.0f + __expf(-g))) * u; };
                uint4 ro;
                *reinterpret_cast<__nv_bfloat162*>(&ro.x) = __float22bfloat162_rn(make_float2(silu_mul(g0.x, u0.x), silu_mul(g0.y, u0.y)));
                *reinterpret_cast<__nv_bfloat162*>(&ro.y) = __float22bfloat162_rn(make_float2(silu_mul(g1.x, u1.x), silu_mul(g1.y, u1.y)));
                *reinterpret_cast<__nv_bfloat162*>(&ro.z) = __float22bfloat162_rn(make_float2(silu_mul(g2.x, u2.x), silu_mul(g2.y, u2.y)));
                *reinterpret_cast<__nv_bfloat162*>(&ro.w) = __float22bfloat162_rn(make_float2(silu_mul(g3.x, u3.x), silu_mul(g3.y, u3.y)));
                ov[i] = ro;
            }
            const int64_t tail = n_vec << 3;
            for (int64_t j = tail + tid; j < total_elems; j += stride) {
                float gv_s = __bfloat162float(gate[j]), uv_s = __bfloat162float(up[j]);
                max_g = fmaxf(max_g, fabsf(gv_s)); max_u = fmaxf(max_u, fabsf(uv_s));
                out[j] = __float2bfloat16_rn((gv_s / (1.0f + __expf(-gv_s))) * uv_s);
            }
        } else {
            for (int64_t j = tid; j < total_elems; j += stride) {
                float gv_s = __bfloat162float(gate[j]), uv_s = __bfloat162float(up[j]);
                max_g = fmaxf(max_g, fabsf(gv_s)); max_u = fmaxf(max_u, fabsf(uv_s));
                out[j] = __float2bfloat16_rn((gv_s / (1.0f + __expf(-gv_s))) * uv_s);
            }
        }
    } else {
        for (int64_t j = tid; j < total_elems; j += stride) {
            float gv_s = to_f32_dev(gate[j]), uv_s = to_f32_dev(up[j]);
            max_g = fmaxf(max_g, fabsf(gv_s)); max_u = fmaxf(max_u, fabsf(uv_s));
            out[j] = from_f32_dev<T_IO>((gv_s / (1.0f + __expf(-gv_s))) * uv_s);
        }
    }

    max_g = warp_max_32(max_g); max_u = warp_max_32(max_u);
    __shared__ float sm_g[8], sm_u[8];
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    if (lane == 0) { sm_g[warp] = max_g; sm_u[warp] = max_u; }
    __syncthreads();
    if (warp == 0) {
        float vg = warp_max_32((lane < 8) ? sm_g[lane] : 0.0f);
        float vu = warp_max_32((lane < 8) ? sm_u[lane] : 0.0f);
        if (lane == 0) { atomic_max_f32_nonneg(&d_amax_2[0], vg); atomic_max_f32_nonneg(&d_amax_2[1], vu); }
    }
}

template <typename T_IO>
__global__ __launch_bounds__(256, 4) void quant_e2m1_blk32_4over6_pair_final_kernel(
    const T_IO* __restrict__ gate, const T_IO* __restrict__ up, const float* __restrict__ d_amax_2,
    uint8_t* __restrict__ g_u8, uint8_t* __restrict__ g_sc, float* __restrict__ g_sdec,
    uint8_t* __restrict__ u_u8, uint8_t* __restrict__ u_sc, float* __restrict__ u_sdec,
    int T, int D, int B_row)
{
    // 4-lane quad per blk-32 (8 elems/lane, 64 blk-32 per 256-thread CTA, native cvt.rn.f16x2.e2m1x2!)
    const int which    = (int)blockIdx.z;
    const int blk_id   = (int)blockIdx.x * 64 + ((int)threadIdx.x >> 2);
    const int lane4    = (int)threadIdx.x & 3;
    const int n_blocks = T * B_row;

    const float amax_g = d_amax_2[which];
    const float s_dec  = amax_g * (1.0f / 2688.0f);
    if (blockIdx.x == 0 && threadIdx.x == 0) *(which == 0 ? g_sdec : u_sdec) = s_dec;

    const bool active = (blk_id < n_blocks);
    const T_IO* src = (which == 0) ? gate : up;
    uint8_t* dst_u8 = (which == 0) ? g_u8 : u_u8;
    uint8_t* dst_sc = (which == 0) ? g_sc : u_sc;

    float x[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const int row = blk_id / B_row;
        const int b   = blk_id - row * B_row;
        const int col = (b << 5) + (lane4 << 3);
        if constexpr (std::is_same<T_IO, __nv_bfloat16>::value) {
            if ((col + 7) < D && (D & 7) == 0 && ((((uintptr_t)src) & 15ULL) == 0ULL)) {
                uint4 r = *reinterpret_cast<const uint4*>(src + (size_t)row * (size_t)D + (size_t)col);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.w));
                x[0]=f0.x; x[1]=f0.y; x[2]=f1.x; x[3]=f1.y; x[4]=f2.x; x[5]=f2.y; x[6]=f3.x; x[7]=f3.y;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (col + j < D) x[j] = __bfloat162float(src[(size_t)row * (size_t)D + (size_t)(col + j)]);
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (col + j < D) x[j] = to_f32_dev(src[(size_t)row * (size_t)D + (size_t)(col + j)]);
            }
        }
    }

    const bool is_zero = !(amax_g > 0.0f);
    const float inv_sdec = (s_dec > 0.0f) ? (1.0f / fmaxf(s_dec, 1e-38f)) : 0.0f;
    float am8 = fmaxf(
        fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
        fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
    float am32 = grp4_max_final(am8);
    float scaled_amax = am32 * inv_sdec;

    uint8_t d6_u8 = is_zero ? 0u : cvt_f32_to_ue4m3(scaled_amax * (1.0f / 6.0f));
    uint8_t d4_u8 = is_zero ? 0u : cvt_f32_to_ue4m3(scaled_amax * 0.25f);
    float eff6 = cvt_ue4m3_to_f32(d6_u8) * s_dec;
    float inv6 = (eff6 > 0.0f) ? (1.0f / fmaxf(eff6, 1e-38f)) : 0.0f;
    float eff4 = cvt_ue4m3_to_f32(d4_u8) * s_dec;
    float inv4 = (eff4 > 0.0f) ? (1.0f / fmaxf(eff4, 1e-38f)) : 0.0f;

    uint32_t p6 = 0u, p4 = 0u;
    float e6_sum = 0.0f, e4_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x0 = x[2 * k], x1 = x[2 * k + 1];
        uint8_t b6 = cvt_f32x2_to_e2m1x2_rtn(x0 * inv6, x1 * inv6);
        float2 q6 = cvt_e2m1x2_to_f32x2_dev(b6);
        float d60 = x0 - q6.x * eff6, d61 = x1 - q6.y * eff6;
        e6_sum += d60 * d60 + d61 * d61;
        p6 |= ((uint32_t)b6) << (k * 8);

        uint8_t b4 = cvt_f32x2_to_e2m1x2_rtn(x0 * inv4, x1 * inv4);
        float2 q4 = cvt_e2m1x2_to_f32x2_dev(b4);
        float d40 = x0 - q4.x * eff4, d41 = x1 - q4.y * eff4;
        e4_sum += d40 * d40 + d41 * d41;
        p4 |= ((uint32_t)b4) << (k * 8);
    }

    float mse6 = grp4_sum_final(e6_sum);
    float mse4 = grp4_sum_final(e4_sum);
    bool pick4 = (mse4 < mse6);
    uint8_t win_sc = is_zero ? 0u : (pick4 ? d4_u8 : d6_u8);
    uint32_t win_p = is_zero ? 0u : (pick4 ? p4 : p6);

    if (active) {
        *reinterpret_cast<uint32_t*>(dst_u8 + (size_t)blk_id * 16ULL + (size_t)(lane4 * 4)) = win_p;
        if (lane4 == 0) dst_sc[blk_id] = win_sc;
    }
}

template <typename T_IO>
__global__ __launch_bounds__(256, 4) void swiglu_bwd_e2m1_blk32_final_kernel(
    const T_IO* __restrict__ grad_out,
    const uint8_t* __restrict__ g_u8, const uint8_t* __restrict__ g_sc, const float* __restrict__ g_sdec,
    const uint8_t* __restrict__ u_u8, const uint8_t* __restrict__ u_sc, const float* __restrict__ u_sdec,
    T_IO* __restrict__ d_gate, T_IO* __restrict__ d_up, int T, int D, int B_row)
{
    // 4-lane quad per blk-32 (8 elems/thread, 128-bit LDG/STG, native cvt.rn.f16x2.e2m1x2 + __expf!)
    const int blk_id = (int)blockIdx.x * 64 + ((int)threadIdx.x >> 2);
    const int lane4  = (int)threadIdx.x & 3;
    if (blk_id >= T * B_row) return;
    const int row = blk_id / B_row;
    const int b   = blk_id - row * B_row;
    const int col = (b << 5) + (lane4 << 3);
    if (col >= D) return;

    const float g_eff = cvt_ue4m3_to_f32(g_sc[blk_id]) * (*g_sdec);
    const float u_eff = cvt_ue4m3_to_f32(u_sc[blk_id]) * (*u_sdec);
    const uint32_t gw = *reinterpret_cast<const uint32_t*>(g_u8 + (size_t)blk_id * 16ULL + (size_t)(lane4 * 4));
    const uint32_t uw = *reinterpret_cast<const uint32_t*>(u_u8 + (size_t)blk_id * 16ULL + (size_t)(lane4 * 4));

    float gf[8], uf[8], go[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 g2 = cvt_e2m1x2_to_f32x2_dev((uint8_t)((gw >> (k * 8)) & 0xFFu));
        float2 u2 = cvt_e2m1x2_to_f32x2_dev((uint8_t)((uw >> (k * 8)) & 0xFFu));
        gf[2 * k] = g2.x * g_eff; gf[2 * k + 1] = g2.y * g_eff;
        uf[2 * k] = u2.x * u_eff; uf[2 * k + 1] = u2.y * u_eff;
    }

    const size_t base = (size_t)row * (size_t)D + (size_t)col;
    if constexpr (std::is_same<T_IO, __nv_bfloat16>::value) {
        const bool fast_vec = ((col + 7) < D) && ((D & 7) == 0) &&
            ((((uintptr_t)grad_out) & 15ULL) == 0ULL) &&
            ((((uintptr_t)d_gate)   & 15ULL) == 0ULL) &&
            ((((uintptr_t)d_up)     & 15ULL) == 0ULL);
        if (fast_vec) {
            uint4 rgo = *reinterpret_cast<const uint4*>(grad_out + base);
            float2 o0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rgo.x));
            float2 o1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rgo.y));
            float2 o2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rgo.z));
            float2 o3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rgo.w));
            go[0]=o0.x; go[1]=o0.y; go[2]=o1.x; go[3]=o1.y; go[4]=o2.x; go[5]=o2.y; go[6]=o3.x; go[7]=o3.y;

            float dg[8], du[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float sig = 1.0f / (1.0f + __expf(-gf[j]));
                du[j] = go[j] * gf[j] * sig;
                dg[j] = go[j] * uf[j] * sig * (1.0f + gf[j] * (1.0f - sig));
            }
            uint4 og, ou;
            *reinterpret_cast<__nv_bfloat162*>(&og.x) = __float22bfloat162_rn(make_float2(dg[0], dg[1]));
            *reinterpret_cast<__nv_bfloat162*>(&og.y) = __float22bfloat162_rn(make_float2(dg[2], dg[3]));
            *reinterpret_cast<__nv_bfloat162*>(&og.z) = __float22bfloat162_rn(make_float2(dg[4], dg[5]));
            *reinterpret_cast<__nv_bfloat162*>(&og.w) = __float22bfloat162_rn(make_float2(dg[6], dg[7]));
            *reinterpret_cast<__nv_bfloat162*>(&ou.x) = __float22bfloat162_rn(make_float2(du[0], du[1]));
            *reinterpret_cast<__nv_bfloat162*>(&ou.y) = __float22bfloat162_rn(make_float2(du[2], du[3]));
            *reinterpret_cast<__nv_bfloat162*>(&ou.z) = __float22bfloat162_rn(make_float2(du[4], du[5]));
            *reinterpret_cast<__nv_bfloat162*>(&ou.w) = __float22bfloat162_rn(make_float2(du[6], du[7]));
            *reinterpret_cast<uint4*>(d_gate + base) = og;
            *reinterpret_cast<uint4*>(d_up   + base) = ou;
            return;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (col + j < D) {
            float go_f = to_f32_dev(grad_out[base + (size_t)j]);
            float sig = 1.0f / (1.0f + __expf(-gf[j]));
            d_up[base + (size_t)j]   = from_f32_dev<T_IO>(go_f * gf[j] * sig);
            d_gate[base + (size_t)j] = from_f32_dev<T_IO>(go_f * uf[j] * sig * (1.0f + gf[j] * (1.0f - sig)));
        }
    }
}

template <int K_ELEMS, bool ZERO_CENTERED = false>
__global__ __launch_bounds__(256, (K_ELEMS >= 16) ? 2 : 4) void fp8_saved_rmsnorm_fwd_bf16_fast_final_kernel(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    int M, float eps, __nv_bfloat16* __restrict__ out, uint8_t* __restrict__ x_fp8, __nv_bfloat16* __restrict__ row_scale_bf16)
{
    constexpr int H = 256 * K_ELEMS;
    constexpr float W_OFF = ZERO_CENTERED ? 1.0f : 0.0f;
    const int row  = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, col = tid * K_ELEMS;
    const __nv_bfloat16* x_row = X + (size_t)row * (size_t)H;
    __nv_bfloat16* out_row     = out + (size_t)row * (size_t)H;
    uint8_t* fp8_row           = x_fp8 + (size_t)row * (size_t)H;

    float xv[K_ELEMS];
    float ss = 0.0f, am = 0.0f;
    if constexpr (K_ELEMS == 2) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_row + col));
        xv[0] = f.x; xv[1] = f.y;
    } else if constexpr (K_ELEMS == 4) {
        uint2 rx = *reinterpret_cast<const uint2*>(x_row + col);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y));
        xv[0] = f0.x; xv[1] = f0.y; xv[2] = f1.x; xv[3] = f1.y;
    } else {
        #pragma unroll
        for (int p = 0; p < K_ELEMS; p += 8) {
            uint4 rx = *reinterpret_cast<const uint4*>(x_row + col + p);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.w));
            xv[p+0]=f0.x; xv[p+1]=f0.y; xv[p+2]=f1.x; xv[p+3]=f1.y;
            xv[p+4]=f2.x; xv[p+5]=f2.y; xv[p+6]=f3.x; xv[p+7]=f3.y;
        }
    }
    #pragma unroll
    for (int k = 0; k < K_ELEMS; ++k) { ss += xv[k] * xv[k]; am = fmaxf(am, fabsf(xv[k])); }
    ss = warp_sum_32(ss); am = warp_max_32(am);

    __shared__ float sm_ss[8], sm_am[8], sm_rstd, sm_inv_sc;
    if (lane == 0) { sm_ss[warp] = ss; sm_am[warp] = am; }
    __syncthreads();
    if (warp == 0) {
        float vs = (lane < 8) ? sm_ss[lane] : 0.0f;
        float va = (lane < 8) ? sm_am[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            vs += __shfl_xor_sync(0xFFFFFFFFu, vs, d);
            va = fmaxf(va, __shfl_xor_sync(0xFFFFFFFFu, va, d));
        }
        if (lane == 0) {
            float rstd = rsqrtf(vs * (1.0f / (float)H) + eps);
            float rsc  = fmaxf(va * (1.0f / 448.0f), 1e-30f);
            sm_rstd = rstd; sm_inv_sc = 1.0f / rsc;
            row_scale_bf16[row] = __float2bfloat16_rn(rsc);
        }
    }
    __syncthreads();
    const float rstd = sm_rstd, inv_sc = sm_inv_sc;

    if constexpr (K_ELEMS == 2) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(W + col));
        *reinterpret_cast<__nv_bfloat162*>(out_row + col) =
            __float22bfloat162_rn(make_float2(xv[0] * rstd * (f.x + W_OFF), xv[1] * rstd * (f.y + W_OFF)));
        *reinterpret_cast<uint16_t*>(fp8_row + col) = cvt_f32x2_to_e4m3x2_rtn(xv[0] * inv_sc, xv[1] * inv_sc);
    } else if constexpr (K_ELEMS == 4) {
        uint2 rw = *reinterpret_cast<const uint2*>(W + col);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
        uint2 oy;
        *reinterpret_cast<__nv_bfloat162*>(&oy.x) = __float22bfloat162_rn(make_float2(xv[0]*rstd*(f0.x+W_OFF), xv[1]*rstd*(f0.y+W_OFF)));
        *reinterpret_cast<__nv_bfloat162*>(&oy.y) = __float22bfloat162_rn(make_float2(xv[2]*rstd*(f1.x+W_OFF), xv[3]*rstd*(f1.y+W_OFF)));
        *reinterpret_cast<uint2*>(out_row + col) = oy;
        uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(xv[0]*inv_sc, xv[1]*inv_sc);
        uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(xv[2]*inv_sc, xv[3]*inv_sc);
        *reinterpret_cast<uint32_t*>(fp8_row + col) = (uint32_t)e0 | ((uint32_t)e1 << 16);
    } else {
        #pragma unroll
        for (int p = 0; p < K_ELEMS; p += 8) {
            uint4 rw = *reinterpret_cast<const uint4*>(W + col + p);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.w));
            uint4 oy;
            *reinterpret_cast<__nv_bfloat162*>(&oy.x) = __float22bfloat162_rn(make_float2(xv[p+0]*rstd*(f0.x+W_OFF), xv[p+1]*rstd*(f0.y+W_OFF)));
            *reinterpret_cast<__nv_bfloat162*>(&oy.y) = __float22bfloat162_rn(make_float2(xv[p+2]*rstd*(f1.x+W_OFF), xv[p+3]*rstd*(f1.y+W_OFF)));
            *reinterpret_cast<__nv_bfloat162*>(&oy.z) = __float22bfloat162_rn(make_float2(xv[p+4]*rstd*(f2.x+W_OFF), xv[p+5]*rstd*(f2.y+W_OFF)));
            *reinterpret_cast<__nv_bfloat162*>(&oy.w) = __float22bfloat162_rn(make_float2(xv[p+6]*rstd*(f3.x+W_OFF), xv[p+7]*rstd*(f3.y+W_OFF)));
            *reinterpret_cast<uint4*>(out_row + col + p) = oy;
            uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(xv[p+0]*inv_sc, xv[p+1]*inv_sc);
            uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(xv[p+2]*inv_sc, xv[p+3]*inv_sc);
            uint16_t e2 = cvt_f32x2_to_e4m3x2_rtn(xv[p+4]*inv_sc, xv[p+5]*inv_sc);
            uint16_t e3 = cvt_f32x2_to_e4m3x2_rtn(xv[p+6]*inv_sc, xv[p+7]*inv_sc);
            *reinterpret_cast<uint2*>(fp8_row + col + p) =
                make_uint2((uint32_t)e0 | ((uint32_t)e1 << 16), (uint32_t)e2 | ((uint32_t)e3 << 16));
        }
    }
}

template <typename T_IN, typename T_W, bool ZERO_CENTERED = false>
__global__ __launch_bounds__(256, 4) void fp8_saved_rmsnorm_fwd_generic_final_kernel(
    const T_IN* __restrict__ X, const T_W* __restrict__ W, int M, int H, float eps,
    T_IN* __restrict__ out, uint8_t* __restrict__ x_fp8, __nv_bfloat16* __restrict__ row_scale_bf16)
{
    constexpr float W_OFF = ZERO_CENTERED ? 1.0f : 0.0f;
    const int row = (int)blockIdx.x;
    if (row >= M || H <= 0) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const T_IN* x_row = X + (size_t)row * (size_t)H;
    T_IN* out_row     = out + (size_t)row * (size_t)H;
    uint8_t* fp8_row  = x_fp8 + (size_t)row * (size_t)H;

    float ss = 0.0f, am = 0.0f;
    for (int col = tid; col < H; col += 256) {
        float vx = to_f32_dev(x_row[col]);
        ss += vx * vx; am = fmaxf(am, fabsf(vx));
    }
    ss = warp_sum_32(ss); am = warp_max_32(am);
    __shared__ float sm_ss[8], sm_am[8], sm_rstd, sm_inv_sc;
    if (lane == 0) { sm_ss[warp] = ss; sm_am[warp] = am; }
    __syncthreads();
    if (warp == 0) {
        float vs = (lane < 8) ? sm_ss[lane] : 0.0f;
        float va = (lane < 8) ? sm_am[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            vs += __shfl_xor_sync(0xFFFFFFFFu, vs, d);
            va = fmaxf(va, __shfl_xor_sync(0xFFFFFFFFu, va, d));
        }
        if (lane == 0) {
            float rstd = rsqrtf(vs / (float)H + eps);
            float rsc  = fmaxf(va * (1.0f / 448.0f), 1e-30f);
            sm_rstd = rstd; sm_inv_sc = 1.0f / rsc;
            row_scale_bf16[row] = __float2bfloat16_rn(rsc);
        }
    }
    __syncthreads();
    const float rstd = sm_rstd, inv_sc = sm_inv_sc;
    for (int col = tid; col < H; col += 256) {
        float vx = to_f32_dev(x_row[col]);
        out_row[col] = from_f32_dev<T_IN>(vx * rstd * (to_f32_dev(W[col]) + W_OFF));
        fp8_row[col] = cvt_f32_to_e4m3_rtn(vx * inv_sc);
    }
}

template <int K_ELEMS, bool ZERO_CENTERED = false>
__global__ __launch_bounds__(256, (K_ELEMS >= 16) ? 2 : 4) void fp8_saved_rmsnorm_bwd_bf16_fast_final_kernel(
    const __nv_bfloat16* __restrict__ grad_out, const uint8_t* __restrict__ x_fp8,
    const __nv_bfloat16* __restrict__ row_scale_bf16, const __nv_bfloat16* __restrict__ W,
    int M, float eps, __nv_bfloat16* __restrict__ grad_x, float* __restrict__ dW_f32)
{
    constexpr int H = 256 * K_ELEMS;
    constexpr float W_OFF = ZERO_CENTERED ? 1.0f : 0.0f;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, col = tid * K_ELEMS;

    float wv[K_ELEMS], dw_acc[K_ELEMS];
    #pragma unroll
    for (int k = 0; k < K_ELEMS; ++k) dw_acc[k] = 0.0f;

    if constexpr (K_ELEMS == 2) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(W + col));
        wv[0] = f.x + W_OFF; wv[1] = f.y + W_OFF;
    } else if constexpr (K_ELEMS == 4) {
        uint2 rw = *reinterpret_cast<const uint2*>(W + col);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
        wv[0] = f0.x + W_OFF; wv[1] = f0.y + W_OFF; wv[2] = f1.x + W_OFF; wv[3] = f1.y + W_OFF;
    } else {
        #pragma unroll
        for (int p = 0; p < K_ELEMS; p += 8) {
            uint4 rw = *reinterpret_cast<const uint4*>(W + col + p);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.w));
            wv[p+0]=f0.x+W_OFF; wv[p+1]=f0.y+W_OFF; wv[p+2]=f1.x+W_OFF; wv[p+3]=f1.y+W_OFF;
            wv[p+4]=f2.x+W_OFF; wv[p+5]=f2.y+W_OFF; wv[p+6]=f3.x+W_OFF; wv[p+7]=f3.y+W_OFF;
        }
    }

    __shared__ float sm_x2[8], sm_gwx[8], sm_rstd, sm_dot;
    for (int row = (int)blockIdx.x; row < M; row += (int)gridDim.x) {
        const float sc = __bfloat162float(row_scale_bf16[row]);
        const size_t off = (size_t)row * (size_t)H + (size_t)col;
        float xf[K_ELEMS], go[K_ELEMS];

        if constexpr (K_ELEMS == 2) {
            float2 ef = e4m3x2_to_f32x2_dev(*reinterpret_cast<const uint16_t*>(x_fp8 + off));
            xf[0] = ef.x * sc; xf[1] = ef.y * sc;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(grad_out + off));
            go[0] = gf.x; go[1] = gf.y;
        } else if constexpr (K_ELEMS == 4) {
            uint32_t e01 = *reinterpret_cast<const uint32_t*>(x_fp8 + off);
            float2 ef0 = e4m3x2_to_f32x2_dev((uint16_t)(e01 & 0xFFFFu));
            float2 ef1 = e4m3x2_to_f32x2_dev((uint16_t)(e01 >> 16));
            xf[0]=ef0.x*sc; xf[1]=ef0.y*sc; xf[2]=ef1.x*sc; xf[3]=ef1.y*sc;
            uint2 rg = *reinterpret_cast<const uint2*>(grad_out + off);
            float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
            float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
            go[0]=g0.x; go[1]=g0.y; go[2]=g1.x; go[3]=g1.y;
        } else {
            #pragma unroll
            for (int p = 0; p < K_ELEMS; p += 8) {
                uint2 e8 = *reinterpret_cast<const uint2*>(x_fp8 + off + p);
                float2 ef0 = e4m3x2_to_f32x2_dev((uint16_t)(e8.x & 0xFFFFu));
                float2 ef1 = e4m3x2_to_f32x2_dev((uint16_t)(e8.x >> 16));
                float2 ef2 = e4m3x2_to_f32x2_dev((uint16_t)(e8.y & 0xFFFFu));
                float2 ef3 = e4m3x2_to_f32x2_dev((uint16_t)(e8.y >> 16));
                xf[p+0]=ef0.x*sc; xf[p+1]=ef0.y*sc; xf[p+2]=ef1.x*sc; xf[p+3]=ef1.y*sc;
                xf[p+4]=ef2.x*sc; xf[p+5]=ef2.y*sc; xf[p+6]=ef3.x*sc; xf[p+7]=ef3.y*sc;
                uint4 rg = *reinterpret_cast<const uint4*>(grad_out + off + p);
                float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
                float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
                float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.z));
                float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.w));
                go[p+0]=g0.x; go[p+1]=g0.y; go[p+2]=g1.x; go[p+3]=g1.y;
                go[p+4]=g2.x; go[p+5]=g2.y; go[p+6]=g3.x; go[p+7]=g3.y;
            }
        }

        float sum_x2 = 0.0f, sum_gwx = 0.0f;
        #pragma unroll
        for (int k = 0; k < K_ELEMS; ++k) { sum_x2 += xf[k]*xf[k]; sum_gwx += go[k]*wv[k]*xf[k]; }
        sum_x2 = warp_sum_32(sum_x2); sum_gwx = warp_sum_32(sum_gwx);
        if (lane == 0) { sm_x2[warp] = sum_x2; sm_gwx[warp] = sum_gwx; }
        __syncthreads();
        if (warp == 0) {
            float vx2  = (lane < 8) ? sm_x2[lane]  : 0.0f;
            float vgwx = (lane < 8) ? sm_gwx[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                vx2  += __shfl_xor_sync(0xFFFFFFFFu, vx2, d);
                vgwx += __shfl_xor_sync(0xFFFFFFFFu, vgwx, d);
            }
            if (lane == 0) {
                float rstd = rsqrtf(vx2 * (1.0f / (float)H) + eps);
                sm_rstd = rstd; sm_dot = rstd * (vgwx * (1.0f / (float)H));
            }
        }
        __syncthreads();
        const float rstd = sm_rstd, dot = sm_dot;
        float gx[K_ELEMS];
        #pragma unroll
        for (int k = 0; k < K_ELEMS; ++k) {
            float xn = xf[k] * rstd;
            dw_acc[k] += go[k] * xn;
            gx[k] = (go[k] * wv[k] - xn * dot) * rstd;
        }
        if constexpr (K_ELEMS == 2) {
            *reinterpret_cast<__nv_bfloat162*>(grad_x + off) = __float22bfloat162_rn(make_float2(gx[0], gx[1]));
        } else if constexpr (K_ELEMS == 4) {
            uint2 ox;
            *reinterpret_cast<__nv_bfloat162*>(&ox.x) = __float22bfloat162_rn(make_float2(gx[0], gx[1]));
            *reinterpret_cast<__nv_bfloat162*>(&ox.y) = __float22bfloat162_rn(make_float2(gx[2], gx[3]));
            *reinterpret_cast<uint2*>(grad_x + off) = ox;
        } else {
            #pragma unroll
            for (int p = 0; p < K_ELEMS; p += 8) {
                uint4 ox;
                *reinterpret_cast<__nv_bfloat162*>(&ox.x) = __float22bfloat162_rn(make_float2(gx[p+0], gx[p+1]));
                *reinterpret_cast<__nv_bfloat162*>(&ox.y) = __float22bfloat162_rn(make_float2(gx[p+2], gx[p+3]));
                *reinterpret_cast<__nv_bfloat162*>(&ox.z) = __float22bfloat162_rn(make_float2(gx[p+4], gx[p+5]));
                *reinterpret_cast<__nv_bfloat162*>(&ox.w) = __float22bfloat162_rn(make_float2(gx[p+6], gx[p+7]));
                *reinterpret_cast<uint4*>(grad_x + off + p) = ox;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < K_ELEMS; ++k) {
        dW_f32[(size_t)blockIdx.x * (size_t)H + (size_t)(col + k)] = dw_acc[k];
    }
}

template <typename T_IN, typename T_W, bool ZERO_CENTERED = false>
__global__ __launch_bounds__(256, 4) void fp8_saved_rmsnorm_bwd_generic_final_kernel(
    const T_IN* __restrict__ grad_out, const uint8_t* __restrict__ x_fp8,
    const __nv_bfloat16* __restrict__ row_scale_bf16, const T_W* __restrict__ W,
    int M, int H, float eps, T_IN* __restrict__ grad_x, float* __restrict__ dW_f32)
{
    constexpr float W_OFF = ZERO_CENTERED ? 1.0f : 0.0f;
    if (H <= 0) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sm_x2[8], sm_gwx[8], sm_rstd, sm_dot;
    const size_t part_base = (size_t)blockIdx.x * (size_t)H;
    for (int col = tid; col < H; col += 256) dW_f32[part_base + (size_t)col] = 0.0f;
    for (int row = (int)blockIdx.x; row < M; row += (int)gridDim.x) {
        const float sc = __bfloat162float(row_scale_bf16[row]);
        const size_t base = (size_t)row * (size_t)H;
        float sum_x2 = 0.0f, sum_gwx = 0.0f;
        for (int col = tid; col < H; col += 256) {
            float xf = e4m3_to_f32_dev(x_fp8[base + (size_t)col]) * sc;
            float go = to_f32_dev(grad_out[base + (size_t)col]);
            float wv = to_f32_dev(W[col]) + W_OFF;
            sum_x2 += xf * xf; sum_gwx += go * wv * xf;
        }
        sum_x2 = warp_sum_32(sum_x2); sum_gwx = warp_sum_32(sum_gwx);
        if (lane == 0) { sm_x2[warp] = sum_x2; sm_gwx[warp] = sum_gwx; }
        __syncthreads();
        if (warp == 0) {
            float vx2  = (lane < 8) ? sm_x2[lane]  : 0.0f;
            float vgwx = (lane < 8) ? sm_gwx[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                vx2  += __shfl_xor_sync(0xFFFFFFFFu, vx2, d);
                vgwx += __shfl_xor_sync(0xFFFFFFFFu, vgwx, d);
            }
            if (lane == 0) {
                float rstd = rsqrtf(vx2 / (float)H + eps);
                sm_rstd = rstd; sm_dot = rstd * (vgwx / (float)H);
            }
        }
        __syncthreads();
        const float rstd = sm_rstd, dot = sm_dot;
        for (int col = tid; col < H; col += 256) {
            float xf = e4m3_to_f32_dev(x_fp8[base + (size_t)col]) * sc;
            float go = to_f32_dev(grad_out[base + (size_t)col]);
            float wv = to_f32_dev(W[col]) + W_OFF;
            float xn = xf * rstd;
            dW_f32[part_base + (size_t)col] += go * xn;
            grad_x[base + (size_t)col] = from_f32_dev<T_IN>((go * wv - xn * dot) * rstd);
        }
    }
}

__global__ void cast_f32_to_bf16_1d_final_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int N) {
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx < N) dst[idx] = __float2bfloat16_rn(src[idx]);
}

// =============================================================================
// 4. Public C ABI for fused_final_binding.cpp
// =============================================================================


// =============================================================================
// Shared .cs Streaming Load/Store Primitives (available to all v31 .cuh headers)
// =============================================================================
static __device__ __forceinline__ uint32_t ld_cs_u32_final(const void* ptr) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(r) : "l"(ptr));
    return r;
}
static __device__ __forceinline__ uint16_t ld_cs_u16_final(const void* ptr) {
    uint16_t r;
    asm volatile("ld.global.cs.u16 %0, [%1];\n" : "=h"(r) : "l"(ptr));
    return r;
}
static __device__ __forceinline__ uint2 ld_cs_u2_final(const void* ptr) {
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    return r;
}
static __device__ __forceinline__ uint4 ld_cs_u4_final(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}
static __device__ __forceinline__ int4 ld_cs_i4_final(const void* ptr) {
    int4 r;
    asm volatile("ld.global.cs.v4.s32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}
static __device__ __forceinline__ void st_cs_u32_final(void* ptr, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}
static __device__ __forceinline__ void st_cs_u16_final(void* ptr, uint16_t v) {
    asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(ptr), "h"(v) : "memory");
}
static __device__ __forceinline__ void st_cs_u2_final(void* ptr, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}
static __device__ __forceinline__ void st_cs_u4_final(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// =============================================================================
// 3B. NEW v9 Kernels (Sub4BitLinear Fprop/Dgrad + ExemptInt8Linear + INT8 Dequant)
// =============================================================================
#include "fused_final_v9ops.cuh"
#include "fused_final_v10ops.cuh"
#include "fused_final_v11ops.cuh"
#include "fused_final_v12ops.cuh"
#include "fused_final_v13ops.cuh"
#include "fused_final_v14ops.cuh"
#include "fused_final_ops.cuh"
#include "fused_final_v17ops.cuh"
#include "fused_final_v18ops.cuh"
#include "fused_final_v19ops.cuh"
#include "fused_final_v20ops.cuh"
#include "fused_final_v21ops.cuh"
#include "fused_final_v22ops.cuh"
#include "fused_final_v23ops.cuh"
#include "fused_final_v24ops.cuh"
#include "fused_final_v25ops.cuh"
#include "fused_final_forge3d.cuh"
#include "fused_final_muon.cuh"
#include "fused_final_symm_ns.cuh"
#include "fused_final_opt30.cuh"
#include "fused_final_finalops.cuh"
#include "fused_final_omma.cuh"

extern "C" {

void launch_os4_dequant_rht16_final(
    const void* w_packed, const void* w_scale_fp16, const void* d_nf4,
    void* out, uint64_t n_blks, int out_is_bf16, int apply_rht16, cudaStream_t stream)
{
    if (n_blks == 0) return;
    int grid = (int)std::min<uint64_t>((n_blks + 7ULL) / 8ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    if (out_is_bf16) {
        if (apply_rht16) {
            os4_dequant_rht16_final_kernel<__nv_bfloat16, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(w_packed),
                reinterpret_cast<const __half*>(w_scale_fp16),
                reinterpret_cast<const float*>(d_nf4),
                reinterpret_cast<__nv_bfloat16*>(out), n_blks);
        } else {
            os4_dequant_rht16_final_kernel<__nv_bfloat16, false><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(w_packed),
                reinterpret_cast<const __half*>(w_scale_fp16),
                reinterpret_cast<const float*>(d_nf4),
                reinterpret_cast<__nv_bfloat16*>(out), n_blks);
        }
    } else {
        if (apply_rht16) {
            os4_dequant_rht16_final_kernel<float, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(w_packed),
                reinterpret_cast<const __half*>(w_scale_fp16),
                reinterpret_cast<const float*>(d_nf4),
                reinterpret_cast<float*>(out), n_blks);
        } else {
            os4_dequant_rht16_final_kernel<float, false><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(w_packed),
                reinterpret_cast<const __half*>(w_scale_fp16),
                reinterpret_cast<const float*>(d_nf4),
                reinterpret_cast<float*>(out), n_blks);
        }
    }
}

void launch_rht16_dual_symint4_final(
    const void* A, int M, int D, int M_pad, int D_pad,
    void* d_amax_2,
    void* A_row_rot_bf16,
    void* col_out_ptr, void* col_scale_u8, void* col_sdec_out,
    int sr_row, int emit_col, int col_packed_u4,
    uint32_t row_rng_key, uint32_t col_rng_key,
    const void* d_rng_step,
    cudaStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    cudaMemsetAsync(d_amax_2, 0, 2 * sizeof(float), stream);
    dim3 grid((D_pad + 63) / 64, (M_pad + 63) / 64);

    if (emit_col) {
        rht16_dual_amax_64x64_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(A), M, D, reinterpret_cast<float*>(d_amax_2));
    } else {
        rht16_dual_amax_64x64_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(A), M, D, reinterpret_cast<float*>(d_amax_2));
    }

    auto call = [&](auto sr, auto ec, auto cp) {
        rht16_dual_symint4_64x64_final_kernel<decltype(sr)::value, decltype(ec)::value, decltype(cp)::value>
            <<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(A), M, D, M_pad, D_pad,
                reinterpret_cast<const float*>(d_amax_2),
                reinterpret_cast<__nv_bfloat16*>(A_row_rot_bf16),
                col_out_ptr,
                reinterpret_cast<uint8_t*>(col_scale_u8),
                reinterpret_cast<float*>(col_sdec_out),
                row_rng_key, col_rng_key,
                reinterpret_cast<const uint32_t*>(d_rng_step));
    };

    if (!sr_row && emit_col && col_packed_u4)       call(std::false_type{}, std::true_type{},  std::true_type{});
    else if (!sr_row && !emit_col)                  call(std::false_type{}, std::false_type{}, std::false_type{});
    else if (sr_row && emit_col && !col_packed_u4)  call(std::true_type{},  std::true_type{},  std::false_type{});
    else if (sr_row && !emit_col)                   call(std::true_type{},  std::false_type{}, std::false_type{});
    else if (!sr_row && emit_col && !col_packed_u4) call(std::false_type{}, std::true_type{},  std::false_type{});
    else                                            call(std::true_type{},  std::true_type{},  std::true_type{});
}

void launch_dequant_symint4_1d_bf16_final(
    const void* packed_u8, const void* scale_u8, const void* s_dec_f32,
    void* out_bf16, uint64_t n_blks, cudaStream_t stream)
{
    if (n_blks == 0) return;
    uint64_t n_half = n_blks << 1;
    int grid = (int)std::min<uint64_t>((n_half + 255ULL) / 256ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    dequant_symint4_1d_bf16_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(packed_u8),
        reinterpret_cast<const uint8_t*>(scale_u8),
        reinterpret_cast<const float*>(s_dec_f32),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), n_blks);
}

void launch_rht16_rows_bf16_final(
    const void* in_bf16, void* out_bf16, uint64_t n_blks16, cudaStream_t stream)
{
    if (n_blks16 == 0) return;
    uint64_t n_pairs = n_blks16 * 2ULL;
    int grid = (int)std::min<uint64_t>((n_pairs + 255ULL) / 256ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    rht16_rows_bf16_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(in_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), n_blks16);
}

void launch_int8_blk64_dequant_final(
    const void* w_int8, const void* w_scale, void* out,
    uint64_t n_blk64, int out_is_bf16, int scale_is_fp16, cudaStream_t stream)
{
    if (n_blk64 == 0) return;
    int grid = (int)std::min<uint64_t>((n_blk64 + 7ULL) / 8ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    if (out_is_bf16 && scale_is_fp16) {
        int8_blk64_dequant_final_kernel<__nv_bfloat16, __half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int8_t*>(w_int8), reinterpret_cast<const __half*>(w_scale),
            reinterpret_cast<__nv_bfloat16*>(out), n_blk64);
    } else if (out_is_bf16 && !scale_is_fp16) {
        int8_blk64_dequant_final_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int8_t*>(w_int8), reinterpret_cast<const __nv_bfloat16*>(w_scale),
            reinterpret_cast<__nv_bfloat16*>(out), n_blk64);
    } else if (!out_is_bf16 && scale_is_fp16) {
        int8_blk64_dequant_final_kernel<float, __half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int8_t*>(w_int8), reinterpret_cast<const __half*>(w_scale),
            reinterpret_cast<float*>(out), n_blk64);
    } else {
        int8_blk64_dequant_final_kernel<float, __nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int8_t*>(w_int8), reinterpret_cast<const __nv_bfloat16*>(w_scale),
            reinterpret_cast<float*>(out), n_blk64);
    }
}

void launch_fp8_row_quant_final(
    const void* X, int x_is_bf16, int M, int H,
    void* x_fp8, void* row_scale_bf16, cudaStream_t stream)
{
    if (M <= 0 || H <= 0) return;
    const bool aligned16 = ((((uintptr_t)X) & 15ULL) == 0ULL) && ((((uintptr_t)x_fp8) & 7ULL) == 0ULL);
    if (x_is_bf16 && aligned16) {
        if (H == 512) {
            fp8_row_quant_bf16_fast_final_kernel<2><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), M,
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
        if (H == 1024) {
            fp8_row_quant_bf16_fast_final_kernel<4><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), M,
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
        if (H == 2048) {
            fp8_row_quant_bf16_fast_final_kernel<8><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), M,
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
        if (H == 4096) {
            fp8_row_quant_bf16_fast_final_kernel<16><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), M,
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
    }
    if (x_is_bf16) {
        fp8_row_quant_generic_final_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, H,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
    } else {
        fp8_row_quant_generic_final_kernel<float><<<M, 256, 0, stream>>>(
            reinterpret_cast<const float*>(X), M, H,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
    }
}

void launch_fp8_row_dequant_bf16_final(
    const void* x_fp8, const void* row_scale_bf16, void* out_bf16,
    int M, int H, cudaStream_t stream)
{
    if (M <= 0 || H <= 0) return;
    uint64_t n_work = ((H & 7) == 0) ? (((uint64_t)M * (uint64_t)H) >> 3) : ((uint64_t)M * (uint64_t)H);
    int grid = (int)std::min<uint64_t>((n_work + 255ULL) / 256ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    fp8_row_dequant_bf16_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(x_fp8),
        reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), M, H);
}


void launch_write_opt_hparams_final(
    void* d_hp, const OptHParamsFINAL* host_hp, void* d_rng_step_opt, cudaStream_t stream)
{
    write_opt_hparams_final_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<OptHParamsFINAL*>(d_hp), *host_hp,
        reinterpret_cast<uint32_t*>(d_rng_step_opt));
}

void launch_precond_opt_os4_linear_final(
    void* w_packed, void* w_scale_fp16,
    const void* dw_q_int8, const void* dw_sc_bf16,
    void* m_q, void* m_sc, void* s_q, void* s_sc,
    const void* d_consts, const void* d_hp, const void* d_clip_s,
    const void* ext_r13, const void* ext_u_s, const void* ext_u_m,
    uint64_t n_chunks, uint32_t layer_seed, int has_state, int ext_rng,
    cudaStream_t stream)
{
    if (n_chunks == 0) return;
    int grid = (int)std::min<uint64_t>((n_chunks + 7ULL) / 8ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    auto call = [&](auto hs, auto er) {
        precond_opt_os4_linear_final_kernel<decltype(hs)::value, decltype(er)::value><<<grid, 256, 0, stream>>>(
            reinterpret_cast<uint8_t*>(w_packed), reinterpret_cast<__half*>(w_scale_fp16),
            reinterpret_cast<const int8_t*>(dw_q_int8), reinterpret_cast<const __nv_bfloat16*>(dw_sc_bf16),
            reinterpret_cast<uint8_t*>(m_q), reinterpret_cast<__nv_bfloat16*>(m_sc),
            reinterpret_cast<uint8_t*>(s_q), reinterpret_cast<__nv_bfloat16*>(s_sc),
            reinterpret_cast<const float*>(d_consts), reinterpret_cast<const OptHParamsFINAL*>(d_hp),
            reinterpret_cast<const float*>(d_clip_s),
            reinterpret_cast<const int32_t*>(ext_r13),
            reinterpret_cast<const float*>(ext_u_s),
            reinterpret_cast<const float*>(ext_u_m),
            n_chunks, layer_seed);
    };
    if (has_state && !ext_rng)       call(std::true_type{},  std::false_type{});
    else if (!has_state && !ext_rng) call(std::false_type{}, std::false_type{});
    else if (has_state && ext_rng)   call(std::true_type{},  std::true_type{});
    else                             call(std::false_type{}, std::true_type{});
}

void launch_precond_opt_int8_final(
    void* w_int8, void* w_scale_fp16,
    const void* grad_ptr, const void* grad_sc,
    void* m_q, void* m_sc, void* s_q, void* s_sc,
    const void* d_consts, const void* d_hp, const void* d_clip_s,
    const void* ext_r13, const void* ext_u_s, const void* ext_u_m,
    uint64_t n_chunks, uint64_t idx_start, uint32_t layer_seed,
    int is_embed, int has_state, int ext_rng, cudaStream_t stream)
{
    if (n_chunks == 0) return;
    int grid = (int)std::min<uint64_t>((n_chunks + 7ULL) / 8ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    auto call = [&](auto ie, auto hs, auto er) {
        precond_opt_int8_final_kernel<decltype(ie)::value, decltype(hs)::value, decltype(er)::value><<<grid, 256, 0, stream>>>(
            reinterpret_cast<int8_t*>(w_int8), reinterpret_cast<__half*>(w_scale_fp16),
            grad_ptr, reinterpret_cast<const __nv_bfloat16*>(grad_sc),
            reinterpret_cast<uint8_t*>(m_q), reinterpret_cast<__nv_bfloat16*>(m_sc),
            reinterpret_cast<uint8_t*>(s_q), reinterpret_cast<__nv_bfloat16*>(s_sc),
            reinterpret_cast<const float*>(d_consts), reinterpret_cast<const OptHParamsFINAL*>(d_hp),
            reinterpret_cast<const float*>(d_clip_s),
            reinterpret_cast<const int32_t*>(ext_r13),
            reinterpret_cast<const float*>(ext_u_s),
            reinterpret_cast<const float*>(ext_u_m),
            n_chunks, idx_start, layer_seed);
    };
    if (!is_embed) {
        if (has_state && !ext_rng)       call(std::false_type{}, std::true_type{},  std::false_type{});
        else if (!has_state && !ext_rng) call(std::false_type{}, std::false_type{}, std::false_type{});
        else if (has_state && ext_rng)   call(std::false_type{}, std::true_type{},  std::true_type{});
        else                             call(std::false_type{}, std::false_type{}, std::true_type{});
    } else {
        if (has_state && !ext_rng)       call(std::true_type{}, std::true_type{},  std::false_type{});
        else if (!has_state && !ext_rng) call(std::true_type{}, std::false_type{}, std::false_type{});
        else if (has_state && ext_rng)   call(std::true_type{}, std::true_type{},  std::true_type{});
        else                             call(std::true_type{}, std::false_type{}, std::true_type{});
    }
}

void launch_norm_qmc_bf16_adamw_final(
    const void* d_descs, int n_norms, const void* d_hp, const void* d_clip_s, cudaStream_t stream)
{
    if (n_norms <= 0) return;
    norm_qmc_bf16_adamw_final_kernel<<<n_norms, 256, 0, stream>>>(
        reinterpret_cast<const NormDescFINAL*>(d_descs), n_norms,
        reinterpret_cast<const OptHParamsFINAL*>(d_hp),
        reinterpret_cast<const float*>(d_clip_s));
}

void launch_embed_grad_norm_sq_int8_blk64_final(
    const void* g_int8, const void* g_sc, uint64_t n_blk64,
    const void* var_sq_or_null, void* tmp_parts, void* out_sq_sum, cudaStream_t stream)
{
    if (n_blk64 == 0) {
        cudaMemsetAsync(out_sq_sum, 0, sizeof(float), stream);
        return;
    }
    int grid = (int)std::min<uint64_t>((n_blk64 + 7ULL) / 8ULL, 82ULL * 8ULL);
    if (grid < 1) grid = 1;
    embed_grad_norm_sq_int8_blk64_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int8_t*>(g_int8),
        reinterpret_cast<const __nv_bfloat16*>(g_sc),
        n_blk64, reinterpret_cast<float*>(tmp_parts));
    varsub_clamp_add_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const float*>(tmp_parts), grid,
        reinterpret_cast<float*>(out_sq_sum),
        reinterpret_cast<const float*>(var_sq_or_null));
}

void launch_ce_chunk_lse_fwd_final(
    const void* logits_v, const void* targets, int ct, int v0, int v_len, int V, int64_t ignore_index,
    void* lse_slice, void* target_logits_slice, cudaStream_t stream)
{
    if (ct <= 0 || v_len <= 0) return;
    ce_chunk_lse_fwd_final_kernel<<<ct, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_v), reinterpret_cast<const int64_t*>(targets),
        ct, v0, v_len, V, ignore_index,
        reinterpret_cast<float*>(lse_slice), reinterpret_cast<float*>(target_logits_slice));
}

void launch_ce_chunk_dlogits_inplace_final(
    void* logits_inout, const void* targets, const void* lse_slice, const void* d_grad_out,
    const void* d_inv_valid, int ct, int v0, int v_len, int V, int64_t ignore_index, cudaStream_t stream)
{
    if (ct <= 0 || v_len <= 0) return;
    dim3 grid((v_len + 2047) / 2048, ct);
    ce_chunk_dlogits_inplace_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(logits_inout), reinterpret_cast<const int64_t*>(targets),
        reinterpret_cast<const float*>(lse_slice), reinterpret_cast<const float*>(d_grad_out),
        reinterpret_cast<const float*>(d_inv_valid), ct, v0, v_len, V, ignore_index);
}

size_t query_sparse_embed_cub_temp_bytes_final(int T, int V) {
    if (T <= 0) return 0;
    int end_bit = (V < 65536) ? 16 : ((V < (1 << 24)) ? 24 : 32);
    size_t sort_bytes = 0, scan_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, sort_bytes, (const uint32_t*)nullptr, (uint32_t*)nullptr,
        (const int32_t*)nullptr, (int32_t*)nullptr, T, 0, end_bit);
    cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, (const int32_t*)nullptr, (int32_t*)nullptr, T);
    return std::max(sort_bytes, scan_bytes);
}

void launch_embed_sparse_accum_int8_blk64_final(
    const void* input_ids, int ids_is_i64, const void* grad_out, int grad_is_bf16,
    void* g_int8, void* g_sc, void* d_embed_var_sq,
    void* scratch_base, size_t cub_temp_bytes,
    int T, int V, int D, uint32_t pair_seed, int is_odd,
    const void* d_rng_step, cudaStream_t stream)
{
    if (T <= 0 || V <= 0 || D <= 0) return;
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    uint8_t* p = reinterpret_cast<uint8_t*>(scratch_base);
    size_t sz_t = align256((size_t)T * sizeof(uint32_t));
    uint32_t* keys_in     = reinterpret_cast<uint32_t*>(p); p += sz_t;
    uint32_t* keys_sorted = reinterpret_cast<uint32_t*>(p); p += sz_t;
    int32_t*  vals_in     = reinterpret_cast<int32_t*>(p);  p += sz_t;
    int32_t*  vals_sorted = reinterpret_cast<int32_t*>(p);  p += sz_t;
    int32_t*  is_new      = reinterpret_cast<int32_t*>(p);  p += sz_t;
    int32_t*  run_id      = reinterpret_cast<int32_t*>(p);  p += sz_t;
    uint32_t* run_vid     = reinterpret_cast<uint32_t*>(p); p += sz_t;
    int32_t*  run_start   = reinterpret_cast<int32_t*>(p);  p += sz_t;
    int32_t*  run_end     = reinterpret_cast<int32_t*>(p);  p += sz_t;
    int32_t*  d_num_u     = reinterpret_cast<int32_t*>(p);  p += 256ULL;
    void*     d_cub_temp  = static_cast<void*>(p);

    int grid_t = (T + 255) / 256;
    if (ids_is_i64) {
        embed_init_key_val_final_kernel<int64_t><<<grid_t, 256, 0, stream>>>(
            reinterpret_cast<const int64_t*>(input_ids), keys_in, vals_in, T, V, -100LL);
    } else {
        embed_init_key_val_final_kernel<int32_t><<<grid_t, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(input_ids), keys_in, vals_in, T, V, -100LL);
    }
    int end_bit = (V < 65536) ? 16 : ((V < (1 << 24)) ? 24 : 32);
    size_t tb = cub_temp_bytes;
    cub::DeviceRadixSort::SortPairs(d_cub_temp, tb, keys_in, keys_sorted, vals_in, vals_sorted, T, 0, end_bit, stream);
    embed_mark_runs_final_kernel<<<grid_t, 256, 0, stream>>>(keys_sorted, is_new, T);
    tb = cub_temp_bytes;
    cub::DeviceScan::ExclusiveSum(d_cub_temp, tb, is_new, run_id, T, stream);
    embed_scatter_runs_final_kernel<<<grid_t, 256, 0, stream>>>(
        keys_sorted, is_new, run_id, run_vid, run_start, run_end, d_num_u, T);

    int grid_acc = std::min(T, 82 * 8);
    float* var_part = reinterpret_cast<float*>(p + cub_temp_bytes);
    if (grad_is_bf16) {
        embed_sparse_accum_int8_blk64_final_kernel<__nv_bfloat16><<<grid_acc, 256, 0, stream>>>(
            run_vid, run_start, run_end, d_num_u, vals_sorted,
            reinterpret_cast<const __nv_bfloat16*>(grad_out),
            reinterpret_cast<int8_t*>(g_int8), reinterpret_cast<__nv_bfloat16*>(g_sc),
            var_part, V, D, pair_seed, is_odd,
            reinterpret_cast<const uint32_t*>(d_rng_step));
    } else {
        embed_sparse_accum_int8_blk64_final_kernel<float><<<grid_acc, 256, 0, stream>>>(
            run_vid, run_start, run_end, d_num_u, vals_sorted,
            reinterpret_cast<const float*>(grad_out),
            reinterpret_cast<int8_t*>(g_int8), reinterpret_cast<__nv_bfloat16*>(g_sc),
            var_part, V, D, pair_seed, is_odd,
            reinterpret_cast<const uint32_t*>(d_rng_step));
    }
    embed_var_sq_reduce_add_final_kernel<<<1, 256, 0, stream>>>(
        var_part, grid_acc, reinterpret_cast<float*>(d_embed_var_sq));
}

void launch_compute_grad_clip_scalar_final(
    const void* total_gn2, float max_grad_norm, void* out_gnorm, void* out_clip_s, cudaStream_t stream)
{
    compute_grad_clip_scalar_final_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const float*>(total_gn2), max_grad_norm,
        reinterpret_cast<float*>(out_gnorm), reinterpret_cast<float*>(out_clip_s));
}

void launch_write_i32_scalar_final(void* dst, int32_t val, cudaStream_t stream) {
    write_i32_scalar_final_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<int32_t*>(dst), val);
}

void launch_swiglu_fwd_e2m1_blk32_final(
    const void* gate, const void* up, int is_bf16, int T, int D, int B_row,
    void* out, void* d_amax_2,
    void* g_u8, void* g_sc, void* g_sdec,
    void* u_u8, void* u_sc, void* u_sdec, cudaStream_t stream)
{
    int64_t total = (int64_t)T * (int64_t)D;
    if (total <= 0) return;
    cudaMemsetAsync(d_amax_2, 0, 2 * sizeof(float), stream);
    int grid_fwd = (int)std::min<int64_t>((total + 2047LL) / 2048LL, 82LL * 16LL);
    if (grid_fwd < 1) grid_fwd = 1;
    dim3 grid_q((T * B_row + 63) / 64, 1, 2);

    if (is_bf16) {
        swiglu_fwd_out_and_amax_final_kernel<__nv_bfloat16><<<grid_fwd, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<float*>(d_amax_2), total);
        quant_e2m1_blk32_4over6_pair_final_kernel<__nv_bfloat16><<<grid_q, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            reinterpret_cast<const float*>(d_amax_2),
            reinterpret_cast<uint8_t*>(g_u8), reinterpret_cast<uint8_t*>(g_sc), reinterpret_cast<float*>(g_sdec),
            reinterpret_cast<uint8_t*>(u_u8), reinterpret_cast<uint8_t*>(u_sc), reinterpret_cast<float*>(u_sdec),
            T, D, B_row);
    } else {
        swiglu_fwd_out_and_amax_final_kernel<float><<<grid_fwd, 256, 0, stream>>>(
            reinterpret_cast<const float*>(gate), reinterpret_cast<const float*>(up),
            reinterpret_cast<float*>(out), reinterpret_cast<float*>(d_amax_2), total);
        quant_e2m1_blk32_4over6_pair_final_kernel<float><<<grid_q, 256, 0, stream>>>(
            reinterpret_cast<const float*>(gate), reinterpret_cast<const float*>(up),
            reinterpret_cast<const float*>(d_amax_2),
            reinterpret_cast<uint8_t*>(g_u8), reinterpret_cast<uint8_t*>(g_sc), reinterpret_cast<float*>(g_sdec),
            reinterpret_cast<uint8_t*>(u_u8), reinterpret_cast<uint8_t*>(u_sc), reinterpret_cast<float*>(u_sdec),
            T, D, B_row);
    }
}

void launch_swiglu_bwd_e2m1_blk32_final(
    const void* grad_out, int is_bf16,
    const void* g_u8, const void* g_sc, const void* g_sdec,
    const void* u_u8, const void* u_sc, const void* u_sdec,
    void* d_gate, void* d_up, int T, int D, int B_row, cudaStream_t stream)
{
    int n_blocks = T * B_row;
    if (n_blocks <= 0 || D <= 0) return;
    int grid = (n_blocks + 63) / 64;
    if (is_bf16) {
        swiglu_bwd_e2m1_blk32_final_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_out),
            reinterpret_cast<const uint8_t*>(g_u8), reinterpret_cast<const uint8_t*>(g_sc), reinterpret_cast<const float*>(g_sdec),
            reinterpret_cast<const uint8_t*>(u_u8), reinterpret_cast<const uint8_t*>(u_sc), reinterpret_cast<const float*>(u_sdec),
            reinterpret_cast<__nv_bfloat16*>(d_gate), reinterpret_cast<__nv_bfloat16*>(d_up), T, D, B_row);
    } else {
        swiglu_bwd_e2m1_blk32_final_kernel<float><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(grad_out),
            reinterpret_cast<const uint8_t*>(g_u8), reinterpret_cast<const uint8_t*>(g_sc), reinterpret_cast<const float*>(g_sdec),
            reinterpret_cast<const uint8_t*>(u_u8), reinterpret_cast<const uint8_t*>(u_sc), reinterpret_cast<const float*>(u_sdec),
            reinterpret_cast<float*>(d_gate), reinterpret_cast<float*>(d_up), T, D, B_row);
    }
}

void launch_fp8_saved_rmsnorm_fwd_final(
    const void* X, int x_is_bf16, const void* W, int w_is_bf16,
    int M, int H, float eps, void* out, void* x_fp8, void* row_scale_bf16, cudaStream_t stream)
{
    if (M <= 0 || H <= 0) return;
    const bool aligned16 =
        ((((uintptr_t)X) & 15ULL) == 0ULL) && ((((uintptr_t)W) & 15ULL) == 0ULL) &&
        ((((uintptr_t)out) & 15ULL) == 0ULL) && ((((uintptr_t)x_fp8) & 15ULL) == 0ULL);
    if (x_is_bf16 && w_is_bf16 && aligned16) {
        if (H == 512) {
            fp8_saved_rmsnorm_fwd_bf16_fast_final_kernel<2><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
        if (H == 1024) {
            fp8_saved_rmsnorm_fwd_bf16_fast_final_kernel<4><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
        if (H == 2048) {
            fp8_saved_rmsnorm_fwd_bf16_fast_final_kernel<8><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
        if (H == 4096) {
            fp8_saved_rmsnorm_fwd_bf16_fast_final_kernel<16><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
    }
    if (x_is_bf16 && w_is_bf16) {
        fp8_saved_rmsnorm_fwd_generic_final_kernel<__nv_bfloat16, __nv_bfloat16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
            M, H, eps, reinterpret_cast<__nv_bfloat16*>(out),
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
    } else if (x_is_bf16 && !w_is_bf16) {
        fp8_saved_rmsnorm_fwd_generic_final_kernel<__nv_bfloat16, float><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const float*>(W),
            M, H, eps, reinterpret_cast<__nv_bfloat16*>(out),
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
    } else if (!x_is_bf16 && w_is_bf16) {
        fp8_saved_rmsnorm_fwd_generic_final_kernel<float, __nv_bfloat16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const float*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
            M, H, eps, reinterpret_cast<float*>(out),
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
    } else {
        fp8_saved_rmsnorm_fwd_generic_final_kernel<float, float><<<M, 256, 0, stream>>>(
            reinterpret_cast<const float*>(X), reinterpret_cast<const float*>(W),
            M, H, eps, reinterpret_cast<float*>(out),
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
    }
}

void launch_fp8_saved_rmsnorm_bwd_final(
    const void* grad_out, int x_is_bf16, const void* x_fp8, const void* row_scale_bf16,
    const void* W, int w_is_bf16, int M, int H, float eps,
    void* grad_x, void* part_dw_f32, void* dW_f32_or_null, void* dW_bf16_or_null, cudaStream_t stream)
{
    if (M <= 0 || H <= 0) return;
    int grid = std::min(M, 82 * 4);
    if (grid < 1) grid = 1;
    const bool aligned16 =
        ((((uintptr_t)grad_out) & 15ULL) == 0ULL) && ((((uintptr_t)x_fp8) & 15ULL) == 0ULL) &&
        ((((uintptr_t)W) & 15ULL) == 0ULL) && ((((uintptr_t)grad_x) & 15ULL) == 0ULL);

    if (x_is_bf16 && w_is_bf16 && aligned16) {
        if (H == 512) {
            fp8_saved_rmsnorm_bwd_bf16_fast_final_kernel<2><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
                reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
        } else if (H == 1024) {
            fp8_saved_rmsnorm_bwd_bf16_fast_final_kernel<4><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
                reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
        } else if (H == 2048) {
            fp8_saved_rmsnorm_bwd_bf16_fast_final_kernel<8><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
                reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
        } else if (H == 4096) {
            fp8_saved_rmsnorm_bwd_bf16_fast_final_kernel<16><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
                reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
        } else {
            fp8_saved_rmsnorm_bwd_generic_final_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
                reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
                M, H, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
        }
    } else if (x_is_bf16 && w_is_bf16) {
        fp8_saved_rmsnorm_bwd_generic_final_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
            reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
            M, H, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
    } else if (x_is_bf16 && !w_is_bf16) {
        fp8_saved_rmsnorm_bwd_generic_final_kernel<__nv_bfloat16, float><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
            reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const float*>(W),
            M, H, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
    } else if (!x_is_bf16 && w_is_bf16) {
        fp8_saved_rmsnorm_bwd_generic_final_kernel<float, __nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
            reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
            M, H, eps, reinterpret_cast<float*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
    } else {
        fp8_saved_rmsnorm_bwd_generic_final_kernel<float, float><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
            reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const float*>(W),
            M, H, eps, reinterpret_cast<float*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
    }

    reduce_rmsnorm_dw_det_final_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const float*>(part_dw_f32),
        reinterpret_cast<float*>(dW_f32_or_null),
        reinterpret_cast<__nv_bfloat16*>(dW_bf16_or_null),
        grid, H);
}


void launch_rht64_int8_blk64_refl_accum_final(
    const void* dw_strip, int o0, int o_len, int I, int nb,
    void* q_int8, void* sc_bf16,
    void* part_cand, void* part_err,
    uint32_t pair_seed, int is_accum, int is_odd,
    const void* d_rng_step, cudaStream_t stream)
{
    if (o_len <= 0 || nb <= 0) return;
    uint64_t total_blks = (uint64_t)o_len * (uint64_t)nb;
    int grid = (int)std::min<uint64_t>((total_blks + 15ULL) / 16ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    if (is_accum) {
        rht64_int8_blk64_refl_accum_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(dw_strip), o0, o_len, I, nb,
            reinterpret_cast<int8_t*>(q_int8), reinterpret_cast<__nv_bfloat16*>(sc_bf16),
            reinterpret_cast<float*>(part_cand), reinterpret_cast<float*>(part_err),
            pair_seed, is_odd, reinterpret_cast<const uint32_t*>(d_rng_step));
    } else {
        rht64_int8_blk64_refl_accum_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(dw_strip), o0, o_len, I, nb,
            reinterpret_cast<int8_t*>(q_int8), reinterpret_cast<__nv_bfloat16*>(sc_bf16),
            reinterpret_cast<float*>(part_cand), reinterpret_cast<float*>(part_err),
            pair_seed, is_odd, reinterpret_cast<const uint32_t*>(d_rng_step));
    }
}

void launch_finalize_dw_varsub_final(
    const void* part_cand, const void* part_err, int n_parts,
    void* d_norm_sq, void* d_var_sq, int is_accum, cudaStream_t stream)
{
    finalize_dw_varsub_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const float*>(part_cand), reinterpret_cast<const float*>(part_err), n_parts,
        reinterpret_cast<float*>(d_norm_sq), reinterpret_cast<float*>(d_var_sq), is_accum);
}


void launch_tied_int8_embed_fwd_final(
    const void* input_ids, int ids_is_i64,
    const void* w_int8, const void* w_scale_fp16,
    void* out_bf16, int T, int V, int D, cudaStream_t stream)
{
    if (T <= 0 || D <= 0) return;
    if (ids_is_i64) {
        tied_int8_embed_fwd_final_kernel<int64_t><<<T, 256, 0, stream>>>(
            reinterpret_cast<const int64_t*>(input_ids),
            reinterpret_cast<const int8_t*>(w_int8),
            reinterpret_cast<const __half*>(w_scale_fp16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16), T, V, D);
    } else {
        tied_int8_embed_fwd_final_kernel<int32_t><<<T, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(input_ids),
            reinterpret_cast<const int8_t*>(w_int8),
            reinterpret_cast<const __half*>(w_scale_fp16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16), T, V, D);
    }
}

void launch_embed_chunk_accum_int8_blk64_final(
    const void* dw_v_buf, void* g_int8_slice, void* g_sc_slice,
    void* d_embed_var_sq, void* d_var_sq_part, int v_len, int D,
    uint32_t pair_seed, int is_accum, int is_odd,
    const void* d_rng_step, cudaStream_t stream,
    const void* d_scale_a = nullptr, const void* d_scale_b = nullptr)
{
    if (v_len <= 0 || D <= 0) return;
    uint64_t n_blks = (uint64_t)v_len * (uint64_t)(D >> 6);
    int grid = (int)std::min<uint64_t>((n_blks + 7ULL) / 8ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    if (is_accum) {
        embed_chunk_accum_int8_blk64_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(dw_v_buf),
            reinterpret_cast<int8_t*>(g_int8_slice),
            reinterpret_cast<__nv_bfloat16*>(g_sc_slice),
            reinterpret_cast<float*>(d_var_sq_part),
            v_len, D, pair_seed, is_odd,
            reinterpret_cast<const uint32_t*>(d_rng_step),
            reinterpret_cast<const float*>(d_scale_a),
            reinterpret_cast<const float*>(d_scale_b));
    } else {
        embed_chunk_accum_int8_blk64_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(dw_v_buf),
            reinterpret_cast<int8_t*>(g_int8_slice),
            reinterpret_cast<__nv_bfloat16*>(g_sc_slice),
            reinterpret_cast<float*>(d_var_sq_part),
            v_len, D, pair_seed, is_odd,
            reinterpret_cast<const uint32_t*>(d_rng_step),
            reinterpret_cast<const float*>(d_scale_a),
            reinterpret_cast<const float*>(d_scale_b));
    }
    embed_var_sq_reduce_add_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const float*>(d_var_sq_part), grid, reinterpret_cast<float*>(d_embed_var_sq));
}

void launch_ce_final_loss_final(
    const void* lse, const void* target_logits, const void* targets,
    void* out_loss, void* out_inv_valid, const void* inv_denom_override_opt,
    int T, int V, int64_t ignore_index, cudaStream_t stream)
{
    ce_final_loss_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const float*>(lse),
        reinterpret_cast<const float*>(target_logits),
        reinterpret_cast<const int64_t*>(targets),
        reinterpret_cast<float*>(out_loss),
        reinterpret_cast<float*>(out_inv_valid),
        reinterpret_cast<const float*>(inv_denom_override_opt),
        T, V, ignore_index);
}

void launch_ga_count_valid_accum_final(
    const void* targets, const void* seg_ids_opt, void* counts_i64,
    int B, int S, int V, int64_t ignore_index, int is_forge3d, int n_heads, cudaStream_t stream)
{
    if (B <= 0 || S <= 0 || n_heads <= 0) return;
    ga_count_valid_accum_final_kernel<<<n_heads, 256, 0, stream>>>(
        reinterpret_cast<const int64_t*>(targets),
        reinterpret_cast<const int32_t*>(seg_ids_opt),
        reinterpret_cast<int64_t*>(counts_i64),
        B, S, V, ignore_index, is_forge3d);
}

void launch_ga_counts_to_inv_final(
    const void* counts_i64, void* inv_out_f32, int n_heads, cudaStream_t stream)
{
    if (n_heads <= 0) return;
    ga_counts_to_inv_final_kernel<<<1, 32, 0, stream>>>(
        reinterpret_cast<const int64_t*>(counts_i64),
        reinterpret_cast<float*>(inv_out_f32),
        n_heads);
}

void launch_ce_count_valid_final(
    const void* targets, void* out_inv_valid, int T, int V, int64_t ignore_index, cudaStream_t stream)
{
    ce_count_valid_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const int64_t*>(targets),
        reinterpret_cast<float*>(out_inv_valid),
        T, V, ignore_index);
}

void launch_cast_f32_to_bf16_vec_final(
    const void* src, void* dst, uint64_t n_elems, cudaStream_t stream)
{
    if (n_elems == 0) return;
    uint64_t n4 = (n_elems + 3ULL) >> 2;
    int grid = (int)std::min<uint64_t>((n4 + 255ULL) / 256ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    cast_f32_to_bf16_vec_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const float*>(src),
        reinterpret_cast<__nv_bfloat16*>(dst), n_elems);
}


void launch_swiglu_e2m1_rht16_dual_final(
    const void* gate, const void* up,
    int M, int D, int M_pad, int D_pad, int B_row,
    void* d_amax_4,
    void* g_u8, void* g_sc, void* g_sdec,
    void* u_u8, void* u_sc, void* u_sdec,
    void* X_row_rot_bf16,
    void* x_col_u8, void* x_col_sc, void* x_col_sdec,
    int emit_col, uint32_t col_rng_key, const void* d_rng_step, cudaStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    cudaMemsetAsync(d_amax_4, 0, 4 * sizeof(float), stream);
    dim3 grid((D_pad + 63) / 64, (M_pad + 63) / 64);
    if (emit_col) {
        swiglu_e2m1_rht16_amax_64x64_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate),
            reinterpret_cast<const __nv_bfloat16*>(up),
            M, D, reinterpret_cast<float*>(d_amax_4));
        swiglu_e2m1_rht16_emit_64x64_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate),
            reinterpret_cast<const __nv_bfloat16*>(up),
            M, D, M_pad, D_pad, B_row, reinterpret_cast<const float*>(d_amax_4),
            reinterpret_cast<uint8_t*>(g_u8), reinterpret_cast<uint8_t*>(g_sc), reinterpret_cast<float*>(g_sdec),
            reinterpret_cast<uint8_t*>(u_u8), reinterpret_cast<uint8_t*>(u_sc), reinterpret_cast<float*>(u_sdec),
            reinterpret_cast<__nv_bfloat16*>(X_row_rot_bf16),
            reinterpret_cast<uint8_t*>(x_col_u8), reinterpret_cast<uint8_t*>(x_col_sc), reinterpret_cast<float*>(x_col_sdec),
            col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    } else {
        swiglu_e2m1_rht16_amax_64x64_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate),
            reinterpret_cast<const __nv_bfloat16*>(up),
            M, D, reinterpret_cast<float*>(d_amax_4));
        swiglu_e2m1_rht16_emit_64x64_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate),
            reinterpret_cast<const __nv_bfloat16*>(up),
            M, D, M_pad, D_pad, B_row, reinterpret_cast<const float*>(d_amax_4),
            nullptr, nullptr, reinterpret_cast<float*>(g_sdec),
            nullptr, nullptr, reinterpret_cast<float*>(u_sdec),
            reinterpret_cast<__nv_bfloat16*>(X_row_rot_bf16),
            nullptr, nullptr, nullptr, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    }
}

void launch_fp8_rmsnorm_rht16_dual_final(
    const void* X, const void* W,
    int M, int H, int M_pad, int H_pad, float eps,
    void* d_amax_2, void* d_rstd,
    void* x_fp8, void* row_scale_bf16,
    void* norm_bf16_opt,
    void* X_row_rot_bf16,
    void* x_col_u8, void* x_col_sc, void* x_col_sdec,
    int emit_col, int emit_norm_bf16, uint32_t col_rng_key, const void* d_rng_step, cudaStream_t stream,
    int zero_centered = 0)
{
    if (M <= 0 || H <= 0) return;
    const bool aligned16 = ((((uintptr_t)X) & 15ULL) == 0ULL) && ((((uintptr_t)x_fp8) & 7ULL) == 0ULL);
    if (aligned16 && H == 512) {
        fp8_rmsnorm_rstd_bf16_fast_final_kernel<2><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16), reinterpret_cast<float*>(d_rstd));
    } else if (aligned16 && H == 1024) {
        fp8_rmsnorm_rstd_bf16_fast_final_kernel<4><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16), reinterpret_cast<float*>(d_rstd));
    } else if (aligned16 && H == 2048) {
        fp8_rmsnorm_rstd_bf16_fast_final_kernel<8><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16), reinterpret_cast<float*>(d_rstd));
    } else if (aligned16 && H == 4096) {
        fp8_rmsnorm_rstd_bf16_fast_final_kernel<16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16), reinterpret_cast<float*>(d_rstd));
    } else {
        fp8_rmsnorm_rstd_generic_final_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, H, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16), reinterpret_cast<float*>(d_rstd));
    }

    cudaMemsetAsync(d_amax_2, 0, 2 * sizeof(float), stream);
    dim3 grid((H_pad + 63) / 64, (M_pad + 63) / 64);
    if (emit_col) {
        rmsnorm_rht16_dual_amax_64x64_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<const float*>(d_rstd), M, H, reinterpret_cast<float*>(d_amax_2), zero_centered);
    } else {
        rmsnorm_rht16_dual_amax_64x64_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<const float*>(d_rstd), M, H, reinterpret_cast<float*>(d_amax_2), zero_centered);
    }

    auto call = [&](auto ec, auto en) {
        rmsnorm_rht16_dual_symint4_64x64_final_kernel<decltype(ec)::value, decltype(en)::value><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<const float*>(d_rstd), M, H, M_pad, H_pad,
            reinterpret_cast<const float*>(d_amax_2),
            reinterpret_cast<__nv_bfloat16*>(norm_bf16_opt),
            reinterpret_cast<__nv_bfloat16*>(X_row_rot_bf16),
            reinterpret_cast<uint8_t*>(x_col_u8), reinterpret_cast<uint8_t*>(x_col_sc), reinterpret_cast<float*>(x_col_sdec),
            col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step), zero_centered);
    };
    if (emit_col && emit_norm_bf16)       call(std::true_type{},  std::true_type{});
    else if (emit_col && !emit_norm_bf16) call(std::true_type{},  std::false_type{});
    else if (!emit_col && emit_norm_bf16) call(std::false_type{}, std::true_type{});
    else                                  call(std::false_type{}, std::false_type{});
}

void launch_os4_dequant_transpose_rht16_final(
    const void* w_packed, const void* w_scale_fp16, const void* d_nf4,
    void* w_t_rot_out, int O, int K, cudaStream_t stream)
{
    if (O <= 0 || K <= 0) return;
    dim3 grid((K + 63) / 64, (O + 63) / 64);
    os4_dequant_transpose_rht16_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_packed),
        reinterpret_cast<const __half*>(w_scale_fp16),
        reinterpret_cast<const float*>(d_nf4),
        reinterpret_cast<__nv_bfloat16*>(w_t_rot_out), O, K);
}

void launch_fa_fp8_single_fwd_final(
    const void* q_bshd, const void* k_bshd, const void* v_bshd,
    const void* cos_tab, const void* sin_tab,
    void* s_Q, void* s_K, void* s_V,
    void* Q_r, void* K_r, void* V_r,
    void* O_bshd, void* O_r_or_null, void* sO_row_or_null, void* M_lse_or_null,
    int B, int S, int S_pad, int H_q, int H_kv, int D, float sm_scale, cudaStream_t stream)
{
    if (B <= 0 || S <= 0) return;
    dim3 g_am(H_q + 2 * H_kv, B);
    dim3 g_q(S_pad / 64, H_q + 2 * H_kv, B);
    dim3 g_fa((S + 63) / 64, B * H_q);
    const size_t smem_fa = (size_t)(4 * 64 * D);
    if (D == 64) {
        rope_amax_single_final_kernel<64><<<g_am, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bshd),
            reinterpret_cast<const __nv_bfloat16*>(k_bshd),
            reinterpret_cast<const __nv_bfloat16*>(v_bshd),
            reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
            B, S, H_q, H_kv, reinterpret_cast<float*>(s_Q), reinterpret_cast<float*>(s_K), reinterpret_cast<float*>(s_V));
        rope_quant_fp8_single_final_kernel<64><<<g_q, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bshd),
            reinterpret_cast<const __nv_bfloat16*>(k_bshd),
            reinterpret_cast<const __nv_bfloat16*>(v_bshd),
            reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
            reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
            B, S, S_pad, H_q, H_kv,
            reinterpret_cast<uint8_t*>(Q_r), reinterpret_cast<uint8_t*>(K_r), reinterpret_cast<uint8_t*>(V_r));
        fa_fp8_sm120_fwd_final_kernel<64><<<g_fa, 128, smem_fa, stream>>>(
            reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r), reinterpret_cast<const uint8_t*>(V_r),
            reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
            reinterpret_cast<__nv_bfloat16*>(O_bshd), reinterpret_cast<uint8_t*>(O_r_or_null),
            reinterpret_cast<__nv_bfloat16*>(sO_row_or_null), reinterpret_cast<float*>(M_lse_or_null),
            B, S, S_pad, H_q, H_kv, sm_scale);
    } else {
        rope_amax_single_final_kernel<128><<<g_am, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bshd),
            reinterpret_cast<const __nv_bfloat16*>(k_bshd),
            reinterpret_cast<const __nv_bfloat16*>(v_bshd),
            reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
            B, S, H_q, H_kv, reinterpret_cast<float*>(s_Q), reinterpret_cast<float*>(s_K), reinterpret_cast<float*>(s_V));
        rope_quant_fp8_single_final_kernel<128><<<g_q, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bshd),
            reinterpret_cast<const __nv_bfloat16*>(k_bshd),
            reinterpret_cast<const __nv_bfloat16*>(v_bshd),
            reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
            reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
            B, S, S_pad, H_q, H_kv,
            reinterpret_cast<uint8_t*>(Q_r), reinterpret_cast<uint8_t*>(K_r), reinterpret_cast<uint8_t*>(V_r));
        fa_fp8_sm120_fwd_final_kernel<128><<<g_fa, 128, smem_fa, stream>>>(
            reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r), reinterpret_cast<const uint8_t*>(V_r),
            reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
            reinterpret_cast<__nv_bfloat16*>(O_bshd), reinterpret_cast<uint8_t*>(O_r_or_null),
            reinterpret_cast<__nv_bfloat16*>(sO_row_or_null), reinterpret_cast<float*>(M_lse_or_null),
            B, S, S_pad, H_q, H_kv, sm_scale);
    }
}

void launch_fa_fp8_single_bwd_final(
    const void* Q_r, const void* K_r, const void* V_r,
    const void* s_Q, const void* s_K, const void* s_V,
    const void* O_r, const void* sO_row, const void* M_lse,
    const void* dO_bshd, const void* cos_tab, const void* sin_tab,
    void* Delta, void* s_dO_blk, void* dO_r,
    void* dQ_bshd, void* dK_bshd, void* dV_bshd,
    int B, int S, int S_pad, int H_q, int H_kv, int D, float sm_scale, cudaStream_t stream)
{
    if (B <= 0 || S <= 0) return;
    dim3 g_do(S_pad / 64, B * H_q);
    dim3 g_dkdv((S + 63) / 64, B * H_kv);
    dim3 g_dq((S + 63) / 64, B * H_q);
    const size_t smem_dkdv = (size_t)(6 * 64 * D + 512);
    const size_t smem_dq   = (size_t)(6 * 64 * D);
    if (D == 64) {
        fa_bwd_delta_and_quant_do_blk64_final_kernel<64><<<g_do, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(O_r), reinterpret_cast<const __nv_bfloat16*>(sO_row),
            reinterpret_cast<const __nv_bfloat16*>(dO_bshd), B, H_q, S, S_pad,
            reinterpret_cast<float*>(Delta), reinterpret_cast<float*>(s_dO_blk),
            reinterpret_cast<uint8_t*>(dO_r));
        fa_fp8_sm120_bwd_dkdv_final_kernel<64><<<g_dkdv, 128, smem_dkdv, stream>>>(
            reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r),
            reinterpret_cast<const uint8_t*>(V_r), reinterpret_cast<const uint8_t*>(dO_r),
            reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K),
            reinterpret_cast<const float*>(s_V), reinterpret_cast<const float*>(s_dO_blk),
            reinterpret_cast<const float*>(M_lse), reinterpret_cast<const float*>(Delta),
            reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
            reinterpret_cast<__nv_bfloat16*>(dK_bshd), reinterpret_cast<__nv_bfloat16*>(dV_bshd),
            B, S, S_pad, H_q, H_kv, sm_scale);
        fa_fp8_sm120_bwd_dq_final_kernel<64><<<g_dq, 128, smem_dq, stream>>>(
            reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r),
            reinterpret_cast<const uint8_t*>(V_r), reinterpret_cast<const uint8_t*>(dO_r),
            reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K),
            reinterpret_cast<const float*>(s_V), reinterpret_cast<const float*>(s_dO_blk),
            reinterpret_cast<const float*>(M_lse), reinterpret_cast<const float*>(Delta),
            reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
            reinterpret_cast<__nv_bfloat16*>(dQ_bshd), B, S, S_pad, H_q, H_kv, sm_scale);
    } else {
        static bool s_attr_128 = false;
        if (!s_attr_128) {
            cudaFuncSetAttribute(fa_fp8_sm120_bwd_dkdv_final_kernel<128>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_dkdv);
            cudaFuncSetAttribute(fa_fp8_sm120_bwd_dq_final_kernel<128>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_dq);
            s_attr_128 = true;
        }
        fa_bwd_delta_and_quant_do_blk64_final_kernel<128><<<g_do, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(O_r), reinterpret_cast<const __nv_bfloat16*>(sO_row),
            reinterpret_cast<const __nv_bfloat16*>(dO_bshd), B, H_q, S, S_pad,
            reinterpret_cast<float*>(Delta), reinterpret_cast<float*>(s_dO_blk),
            reinterpret_cast<uint8_t*>(dO_r));
        fa_fp8_sm120_bwd_dkdv_final_kernel<128><<<g_dkdv, 128, smem_dkdv, stream>>>(
            reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r),
            reinterpret_cast<const uint8_t*>(V_r), reinterpret_cast<const uint8_t*>(dO_r),
            reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K),
            reinterpret_cast<const float*>(s_V), reinterpret_cast<const float*>(s_dO_blk),
            reinterpret_cast<const float*>(M_lse), reinterpret_cast<const float*>(Delta),
            reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
            reinterpret_cast<__nv_bfloat16*>(dK_bshd), reinterpret_cast<__nv_bfloat16*>(dV_bshd),
            B, S, S_pad, H_q, H_kv, sm_scale);
        fa_fp8_sm120_bwd_dq_final_kernel<128><<<g_dq, 128, smem_dq, stream>>>(
            reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r),
            reinterpret_cast<const uint8_t*>(V_r), reinterpret_cast<const uint8_t*>(dO_r),
            reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K),
            reinterpret_cast<const float*>(s_V), reinterpret_cast<const float*>(s_dO_blk),
            reinterpret_cast<const float*>(M_lse), reinterpret_cast<const float*>(Delta),
            reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
            reinterpret_cast<__nv_bfloat16*>(dQ_bshd), B, S, S_pad, H_q, H_kv, sm_scale);
    }
}

void launch_mt_grad_norm_and_clip_final(
    const void* scalar_sq_ptrs, int n_scalars,
    const void* norm_grads, int n_norm_grads,
    float max_grad_norm, const void* d_hp_opt,
    void* out_gnorm, void* out_clip_s, cudaStream_t stream)
{
    mt_grad_norm_and_clip_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const float* const*>(scalar_sq_ptrs), n_scalars,
        reinterpret_cast<const NormGradDescFINAL*>(norm_grads), n_norm_grads,
        max_grad_norm, reinterpret_cast<const OptHParamsFINAL*>(d_hp_opt),
        reinterpret_cast<float*>(out_gnorm), reinterpret_cast<float*>(out_clip_s));
}

void launch_mt_precond_opt_os4_linear_final(
    const void* descs, int n_layers, uint64_t total_chunks,
    const void* d_consts, const void* d_hp, const void* d_clip_s, cudaStream_t stream)
{
    if (n_layers <= 0 || total_chunks == 0) return;
    int grid = (int)std::min<uint64_t>((total_chunks + 7ULL) / 8ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    mt_precond_opt_os4_linear_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const Os4OptDescFINAL*>(descs), n_layers, total_chunks,
        reinterpret_cast<const float*>(d_consts),
        reinterpret_cast<const OptHParamsFINAL*>(d_hp),
        reinterpret_cast<const float*>(d_clip_s));
}

void launch_mt_precond_opt_int8_final(
    const void* descs, int n_descs, uint64_t total_chunks,
    const void* d_consts, const void* d_hp, const void* d_clip_s, cudaStream_t stream)
{
    if (n_descs <= 0 || total_chunks == 0) return;
    int grid = (int)std::min<uint64_t>((total_chunks + 7ULL) / 8ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    mt_precond_opt_int8_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const Int8OptDescFINAL*>(descs), n_descs, total_chunks,
        reinterpret_cast<const float*>(d_consts),
        reinterpret_cast<const OptHParamsFINAL*>(d_hp),
        reinterpret_cast<const float*>(d_clip_s));
}

// =============================================================================
// NEW v17 Phase 3 Path B MXFP8 QMMA.SF Launchers + libcublasLt.so.13 Wrapper
// =============================================================================

void launch_os4_dequant_rht16_mxfp8_final(
    const void* w_packed, const void* w_scale_fp16, const void* d_nf4,
    void* out_fp8, void* out_sf,
    int O, int K, cudaStream_t stream)
{
    if (O <= 0 || K <= 0) return;
    const int k_blks = K >> 5;
    const int R_pad  = ((O + 127) / 128) * 128;
    const int C_pad  = ((k_blks + 3) / 4) * 4;
    if (R_pad != O || C_pad != k_blks) {
        cudaMemsetAsync(out_sf, 0, (size_t)R_pad * (size_t)C_pad, stream);
    }
    const uint64_t n_blk16 = (uint64_t)O * (uint64_t)(K >> 4);
    int grid = (int)std::min<uint64_t>((n_blk16 + 255ULL) / 256ULL, 82ULL * 32ULL);
    if (grid < 1) grid = 1;
    os4_dequant_rht16_mxfp8_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_packed),
        reinterpret_cast<const __half*>(w_scale_fp16),
        reinterpret_cast<const float*>(d_nf4),
        reinterpret_cast<uint8_t*>(out_fp8),
        reinterpret_cast<uint8_t*>(out_sf),
        O, K, C_pad);
}

void launch_os4_dequant_transpose_rht16_mxfp8_final(
    const void* w_packed, const void* w_scale_fp16, const void* d_nf4,
    void* w_t_fp8, void* w_t_sf,
    int O, int O_pad, int K, uint32_t sr_key, const void* d_rng_step, cudaStream_t stream)
{
    if (O <= 0 || K <= 0) return;
    const int o_blks  = O_pad >> 5;
    const int R_pad   = ((K + 127) / 128) * 128;
    const int C_pad_o = ((o_blks + 3) / 4) * 4;
    if (R_pad != K || C_pad_o != o_blks) {
        cudaMemsetAsync(w_t_sf, 0, (size_t)R_pad * (size_t)C_pad_o, stream);
    }
    dim3 grid((K + 63) / 64, (O_pad + 63) / 64);
    os4_dequant_transpose_rht16_mxfp8_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_packed),
        reinterpret_cast<const __half*>(w_scale_fp16),
        reinterpret_cast<const float*>(d_nf4),
        reinterpret_cast<uint8_t*>(w_t_fp8),
        reinterpret_cast<uint8_t*>(w_t_sf),
        O, O_pad, K, C_pad_o, sr_key, reinterpret_cast<const uint32_t*>(d_rng_step));
}

void launch_rht16_dual_symint4_mxfp8_final(
    const void* A, int M, int D, int M_pad, int D_pad,
    void* d_amax_2,
    void* A_row_fp8, void* A_row_sf,
    void* col_out_u8, void* col_sc_or_sf, void* col_sdec_out,
    int sr_row, int emit_col, int col_packed_u4,
    uint32_t row_rng_key, uint32_t col_rng_key,
    const void* d_rng_step,
    cudaStream_t stream,
    const void* precomp_amax2_opt)
{
    if (M <= 0 || D <= 0) return;
    const int d_blks    = D_pad >> 5;
    const int R_pad_row = ((M_pad + 127) / 128) * 128;
    const int C_pad_row = ((d_blks + 3) / 4) * 4;
    if (R_pad_row != M_pad || C_pad_row != d_blks) {
        cudaMemsetAsync(A_row_sf, 0, (size_t)R_pad_row * (size_t)C_pad_row, stream);
    }
    const int m_blks    = M_pad >> 5;
    const int R_pad_col = ((D_pad + 127) / 128) * 128;
    const int C_pad_col = ((m_blks + 3) / 4) * 4;
    if (emit_col && !col_packed_u4 && (R_pad_col != D_pad || C_pad_col != m_blks)) {
        cudaMemsetAsync(col_sc_or_sf, 0, (size_t)R_pad_col * (size_t)C_pad_col, stream);
    }

    const float* in_amax2 = reinterpret_cast<const float*>(precomp_amax2_opt);
    if (in_amax2 == nullptr) {
        cudaMemsetAsync(d_amax_2, 0, 2 * sizeof(float), stream);
        dim3 grid_am((D + 63) / 64, (M + 63) / 64);
        if (emit_col) {
            rht16_dual_amax_64x64_final_kernel<true><<<grid_am, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(A), M, D, reinterpret_cast<float*>(d_amax_2));
        } else {
            rht16_dual_amax_64x64_final_kernel<false><<<grid_am, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(A), M, D, reinterpret_cast<float*>(d_amax_2));
        }
        in_amax2 = reinterpret_cast<const float*>(d_amax_2);
    }

    dim3 grid_em((D_pad + 63) / 64, (M_pad + 63) / 64);
    auto run_emit = [&](auto sr_t, auto ec_t, auto cp_t) {
        rht16_dual_symint4_mxfp8_64x64_final_kernel<decltype(sr_t)::value, decltype(ec_t)::value, decltype(cp_t)::value>
            <<<grid_em, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(A), M, D, M_pad, D_pad, C_pad_row, C_pad_col,
                in_amax2,
                reinterpret_cast<uint8_t*>(A_row_fp8), reinterpret_cast<uint8_t*>(A_row_sf),
                reinterpret_cast<uint8_t*>(col_out_u8), reinterpret_cast<uint8_t*>(col_sc_or_sf),
                reinterpret_cast<float*>(col_sdec_out), row_rng_key, col_rng_key,
                reinterpret_cast<const uint32_t*>(d_rng_step));
    };
    if (!sr_row && emit_col && col_packed_u4)       run_emit(std::false_type{}, std::true_type{},  std::true_type{});
    else if (!sr_row && !emit_col)                  run_emit(std::false_type{}, std::false_type{}, std::false_type{});
    else if (sr_row && emit_col && !col_packed_u4)  run_emit(std::true_type{},  std::true_type{},  std::false_type{});
    else if (sr_row && !emit_col)                   run_emit(std::true_type{},  std::false_type{}, std::false_type{});
    else if (sr_row && emit_col && col_packed_u4)   run_emit(std::true_type{},  std::true_type{},  std::true_type{});
    else                                            run_emit(std::false_type{}, std::true_type{},  std::false_type{});
}

void launch_dequant_symint4_to_mxfp8_final(
    const void* packed_u8, const void* scale_u8, const void* s_dec_f32,
    void* out_fp8, void* out_sf,
    int K, int M_pad, uint32_t sr_key, const void* d_rng_step, cudaStream_t stream)
{
    if (K <= 0 || M_pad <= 0) return;
    const int m_blks = M_pad >> 5;
    const int R_pad  = ((K + 127) / 128) * 128;
    const int C_pad  = ((m_blks + 3) / 4) * 4;
    if (R_pad != K || C_pad != m_blks) {
        cudaMemsetAsync(out_sf, 0, (size_t)R_pad * (size_t)C_pad, stream);
    }
    const uint64_t n_b16 = (uint64_t)K * (uint64_t)(M_pad >> 4);
    int grid = (int)std::min<uint64_t>((n_b16 + 255ULL) / 256ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    dequant_symint4_to_mxfp8_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(packed_u8),
        reinterpret_cast<const uint8_t*>(scale_u8),
        reinterpret_cast<const float*>(s_dec_f32),
        reinterpret_cast<uint8_t*>(out_fp8),
        reinterpret_cast<uint8_t*>(out_sf),
        K, M_pad, C_pad, sr_key, reinterpret_cast<const uint32_t*>(d_rng_step));
}

void launch_swiglu_e2m1_rht16_mxfp8_final(
    const void* gate, const void* up,
    int M, int D, int M_pad, int D_pad, int B_row,
    void* d_amax_4,
    void* g_u8, void* g_sc, void* g_sdec,
    void* u_u8, void* u_sc, void* u_sdec,
    void* X_row_fp8, void* X_row_sf,
    void* x_col_u8, void* x_col_sc, void* x_col_sdec,
    int emit_col, uint32_t col_rng_key, const void* d_rng_step, cudaStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    const int d_blks    = D_pad >> 5;
    const int R_pad_row = ((M_pad + 127) / 128) * 128;
    const int C_pad_row = ((d_blks + 3) / 4) * 4;
    if (R_pad_row != M_pad || C_pad_row != d_blks) {
        cudaMemsetAsync(X_row_sf, 0, (size_t)R_pad_row * (size_t)C_pad_row, stream);
    }
    cudaMemsetAsync(d_amax_4, 0, 4 * sizeof(float), stream);
    dim3 grid_am((D + 63) / 64, (M + 63) / 64);
    dim3 grid_em((D_pad + 63) / 64, (M_pad + 63) / 64);
    if (emit_col) {
        swiglu_e2m1_rht16_amax_64x64_final_kernel<true><<<grid_am, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            M, D, reinterpret_cast<float*>(d_amax_4));
        swiglu_e2m1_rht16_mxfp8_emit_64x64_final_kernel<true><<<grid_em, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            M, D, M_pad, D_pad, B_row, C_pad_row, reinterpret_cast<const float*>(d_amax_4),
            reinterpret_cast<uint8_t*>(g_u8), reinterpret_cast<uint8_t*>(g_sc), reinterpret_cast<float*>(g_sdec),
            reinterpret_cast<uint8_t*>(u_u8), reinterpret_cast<uint8_t*>(u_sc), reinterpret_cast<float*>(u_sdec),
            reinterpret_cast<uint8_t*>(X_row_fp8), reinterpret_cast<uint8_t*>(X_row_sf),
            reinterpret_cast<uint8_t*>(x_col_u8), reinterpret_cast<uint8_t*>(x_col_sc), reinterpret_cast<float*>(x_col_sdec),
            col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    } else {
        swiglu_e2m1_rht16_amax_64x64_final_kernel<false><<<grid_am, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            M, D, reinterpret_cast<float*>(d_amax_4));
        swiglu_e2m1_rht16_mxfp8_emit_64x64_final_kernel<false><<<grid_em, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            M, D, M_pad, D_pad, B_row, C_pad_row, reinterpret_cast<const float*>(d_amax_4),
            nullptr, nullptr, reinterpret_cast<float*>(g_sdec),
            nullptr, nullptr, reinterpret_cast<float*>(u_sdec),
            reinterpret_cast<uint8_t*>(X_row_fp8), reinterpret_cast<uint8_t*>(X_row_sf),
            nullptr, nullptr, nullptr, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    }
}

void launch_fp8_rmsnorm_rht16_mxfp8_final(
    const void* X, const void* W,
    int M, int H, int M_pad, int H_pad, float eps,
    void* d_amax_2, void* d_rstd,
    void* x_fp8, void* row_scale_bf16,
    void* norm_bf16_opt,
    void* X_row_fp8, void* X_row_sf,
    void* x_col_u8, void* x_col_sc, void* x_col_sdec,
    int emit_col, int emit_norm_bf16, uint32_t col_rng_key, const void* d_rng_step, cudaStream_t stream,
    int zero_centered = 0)
{
    if (M <= 0 || H <= 0) return;
    // Pass 1: RMSNorm rstd + FP8 saved tensor
    if (H == 512) {
        fp8_rmsnorm_rstd_bf16_fast_final_kernel<2><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16), reinterpret_cast<float*>(d_rstd));
    } else if (H == 1024) {
        fp8_rmsnorm_rstd_bf16_fast_final_kernel<4><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16), reinterpret_cast<float*>(d_rstd));
    } else if (H == 2048) {
        fp8_rmsnorm_rstd_bf16_fast_final_kernel<8><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16), reinterpret_cast<float*>(d_rstd));
    } else if (H == 4096) {
        fp8_rmsnorm_rstd_bf16_fast_final_kernel<16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16), reinterpret_cast<float*>(d_rstd));
    } else {
        fp8_rmsnorm_rstd_generic_final_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), M, H, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16), reinterpret_cast<float*>(d_rstd));
    }

    const int h_blks    = H_pad >> 5;
    const int R_pad_row = ((M_pad + 127) / 128) * 128;
    const int C_pad_row = ((h_blks + 3) / 4) * 4;
    if (R_pad_row != M_pad || C_pad_row != h_blks) {
        cudaMemsetAsync(X_row_sf, 0, (size_t)R_pad_row * (size_t)C_pad_row, stream);
    }

    cudaMemsetAsync(d_amax_2, 0, 2 * sizeof(float), stream);
    dim3 grid_am((H + 63) / 64, (M + 63) / 64);
    dim3 grid_em((H_pad + 63) / 64, (M_pad + 63) / 64);
    if (emit_col) {
        rmsnorm_rht16_dual_amax_64x64_final_kernel<true><<<grid_am, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<const float*>(d_rstd), M, H, reinterpret_cast<float*>(d_amax_2), zero_centered);
    } else {
        rmsnorm_rht16_dual_amax_64x64_final_kernel<false><<<grid_am, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<const float*>(d_rstd), M, H, reinterpret_cast<float*>(d_amax_2), zero_centered);
    }
    auto run_em = [&](auto ec_t, auto en_t) {
        rmsnorm_rht16_dual_mxfp8_64x64_final_kernel<decltype(ec_t)::value, decltype(en_t)::value>
            <<<grid_em, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const float*>(d_rstd), M, H, M_pad, H_pad, C_pad_row,
                reinterpret_cast<const float*>(d_amax_2),
                reinterpret_cast<__nv_bfloat16*>(norm_bf16_opt),
                reinterpret_cast<uint8_t*>(X_row_fp8), reinterpret_cast<uint8_t*>(X_row_sf),
                reinterpret_cast<uint8_t*>(x_col_u8), reinterpret_cast<uint8_t*>(x_col_sc),
                reinterpret_cast<float*>(x_col_sdec), col_rng_key,
                reinterpret_cast<const uint32_t*>(d_rng_step), zero_centered);
    };
    if (emit_col && emit_norm_bf16)       run_em(std::true_type{},  std::true_type{});
    else if (emit_col && !emit_norm_bf16) run_em(std::true_type{},  std::false_type{});
    else if (!emit_col && emit_norm_bf16) run_em(std::false_type{}, std::true_type{});
    else                                  run_em(std::false_type{}, std::false_type{});
}

void launch_int8_blk64_to_mxfp8_final(
    const void* w_int8, const void* w_scale_fp16,
    void* out_fp8, void* out_sf,
    int rows, int rows_pad, int cols, cudaStream_t stream)
{
    if (rows_pad <= 0 || cols <= 0) return;
    const int k_blks = cols >> 5;
    const int R_pad  = ((rows_pad + 127) / 128) * 128;
    const int C_pad  = ((k_blks + 3) / 4) * 4;
    if (R_pad != rows_pad || C_pad != k_blks) {
        cudaMemsetAsync(out_sf, 0, (size_t)R_pad * (size_t)C_pad, stream);
    }
    const uint64_t total = (uint64_t)rows_pad * (uint64_t)k_blks;
    int grid = (int)std::min<uint64_t>((total + 7ULL) / 8ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    int8_blk64_to_mxfp8_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int8_t*>(w_int8), reinterpret_cast<const __half*>(w_scale_fp16),
        reinterpret_cast<uint8_t*>(out_fp8), reinterpret_cast<uint8_t*>(out_sf),
        rows, rows_pad, cols, C_pad);
}

void launch_bf16_to_mxfp8_final(
    const void* src_bf16, void* out_fp8, void* out_sf,
    int rows, int rows_pad, int cols, cudaStream_t stream)
{
    if (rows_pad <= 0 || cols <= 0) return;
    const int k_blks = cols >> 5;
    const int R_pad  = ((rows_pad + 127) / 128) * 128;
    const int C_pad  = ((k_blks + 3) / 4) * 4;
    if (R_pad != rows_pad || C_pad != k_blks) {
        cudaMemsetAsync(out_sf, 0, (size_t)R_pad * (size_t)C_pad, stream);
    }
    const uint64_t total = (uint64_t)rows_pad * (uint64_t)k_blks;
    int grid = (int)std::min<uint64_t>((total + 7ULL) / 8ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    bf16_to_mxfp8_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<uint8_t*>(out_fp8), reinterpret_cast<uint8_t*>(out_sf),
        rows, rows_pad, cols, C_pad);
}

void launch_ce_chunk_lse_fwd_strided_final(
    const void* logits_v, const void* targets,
    int ct, int v0, int v_len, int ld_logits, int V, int64_t ignore_index,
    void* lse_slice, void* target_logits_slice, cudaStream_t stream)
{
    if (ct <= 0 || v_len <= 0) return;
    ce_chunk_lse_fwd_strided_final_kernel<<<ct, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_v),
        reinterpret_cast<const int64_t*>(targets),
        ct, v0, v_len, ld_logits, V, ignore_index,
        reinterpret_cast<float*>(lse_slice),
        reinterpret_cast<float*>(target_logits_slice));
}

void launch_slice_2d_bf16_final(
    const void* src, int src_stride, void* dst, int M, int N, cudaStream_t stream)
{
    size_t total = (size_t)M * (size_t)N;
    if (total == 0) return;
    int blocks = (int)std::min<size_t>((total + 255ULL) / 256ULL, 82ULL * 16ULL);
    if (blocks < 1) blocks = 1;
    slice_2d_bf16_final_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src), src_stride,
        reinterpret_cast<__nv_bfloat16*>(dst), M, N);
}

// Query required workspace bytes (returns >= 0 if cached, or 32 MiB on first call for plan selection)
size_t query_mxfp8_workspace_bytes_final(int M, int N, int K, int out_is_f32, int has_beta)
{
    std::lock_guard<std::mutex> lk(g_lt13_final.mu);
    MxFp8GemmKeyFinal key{M, N, K, out_is_f32, has_beta};
    auto it = g_lt13_final.cache.find(key);
    if (it != g_lt13_final.cache.end() && it->second.valid) {
        return it->second.workspace_bytes;
    }
    if (has_beta) {
        auto it0 = g_lt13_final.cache.find(MxFp8GemmKeyFinal{M, N, K, out_is_f32, 0});
        if (it0 != g_lt13_final.cache.end() && it0->second.valid) {
            return it0->second.workspace_bytes;
        }
    }
    return 32ULL << 20; // 32 MiB transient PyTorch allocator workspace ONLY on first-call plan search
}

int launch_mxfp8_gemm_final(
    const void* A_fp8, const void* A_sf,
    const void* B_fp8, const void* B_sf,
    void* D_out, const void* C_in_or_null,
    int M, int N, int K, int out_is_f32,
    void* workspace, size_t workspace_bytes,
    cudaStream_t stream)
{
    const int has_beta = (C_in_or_null != nullptr) ? 1 : 0;
    const void* C_ptr  = has_beta ? C_in_or_null : D_out;
    const float alpha  = 1.0f;
    const float beta   = has_beta ? 1.0f : 0.0f;
    const cudaDataType_t dType = out_is_f32 ? CUDA_R_32F : CUDA_R_16BF;

    std::lock_guard<std::mutex> lk(g_lt13_final.mu);
    g_lt13_final.init_once();

    // Fast path: for in-place accumulate (beta=1, D_out==C_ptr, both FP32 CE dW & BF16 sibling Dgrad!),
    // directly reuse the autotuned beta=0 plan (desc/layouts/algo are beta-independent!).
    if (has_beta && D_out == C_ptr) {
        auto it0 = g_lt13_final.cache.find(MxFp8GemmKeyFinal{M, N, K, out_is_f32, 0});
        if (it0 != g_lt13_final.cache.end() && it0->second.valid && it0->second.workspace_bytes <= workspace_bytes) {
            MxFp8PlanFinal& plan0 = it0->second;
            g_lt13_final.pDescSetAttr(plan0.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sf, sizeof(B_sf));
            g_lt13_final.pDescSetAttr(plan0.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sf, sizeof(A_sf));
            cublasStatus_t st0 = g_lt13_final.pMatmul(
                g_lt13_final.lt, plan0.desc, &alpha, B_fp8, plan0.layA, A_fp8, plan0.layB, &beta,
                C_ptr, plan0.layD, D_out, plan0.layD, &plan0.algo,
                (plan0.workspace_bytes > 0) ? workspace : nullptr,
                (plan0.workspace_bytes > 0) ? workspace_bytes : 0ULL,
                stream);
            if (st0 == CUBLAS_STATUS_SUCCESS) return 0;
        }
    }

    MxFp8GemmKeyFinal key{M, N, K, out_is_f32, has_beta};
    auto it = g_lt13_final.cache.find(key);
    if (it == g_lt13_final.cache.end() || !it->second.valid) {
        MxFp8PlanFinal plan;
        g_lt13_final.pDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        int32_t ptrMode   = (int32_t)CUBLASLT_POINTER_MODE_HOST;
        int32_t scaleMode = (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;

        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptrMode, sizeof(ptrMode));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sf, sizeof(B_sf));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sf, sizeof(A_sf));

        g_lt13_final.pLayoutCreate(&plan.layA, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)N, (int64_t)K);
        g_lt13_final.pLayoutCreate(&plan.layB, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)M, (int64_t)K);
        g_lt13_final.pLayoutCreate(&plan.layD, dType,          (uint64_t)N, (uint64_t)M, (int64_t)N);

        cublasLtMatmulPreference_t pref;
        g_lt13_final.pPrefCreate(&pref);
        g_lt13_final.pPrefSetAttr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                &workspace_bytes, sizeof(workspace_bytes));
        cublasLtMatmulHeuristicResult_t results[32];
        int nres = 0;
        cublasStatus_t st = g_lt13_final.pGetHeuristic(
            g_lt13_final.lt, plan.desc, plan.layA, plan.layB, plan.layD, plan.layD,
            pref, 32, results, &nres);
        g_lt13_final.pPrefDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || nres == 0) {
            g_lt13_final.pLayoutDestroy(plan.layA);
            g_lt13_final.pLayoutDestroy(plan.layB);
            g_lt13_final.pLayoutDestroy(plan.layD);
            g_lt13_final.pDescDestroy(plan.desc);
            return (st != CUBLAS_STATUS_SUCCESS) ? (int)st : -1;
        }

        int first_safe = 0;
        for (int i = 0; i < nres; ++i) {
            if (g_lt13_final.algo_preserves_fp32_accum(results[i].algo, out_is_f32 != 0, M)) {
                first_safe = i;
                break;
            }
        }
        int best_idx = first_safe;

        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        const bool capturing = (cap_st != cudaStreamCaptureStatusNone);
        const bool do_tune = (!capturing) &&
                             ((int64_t)M * (int64_t)N * (int64_t)K >= 250000000LL) &&
                             (getenv("SM120_NO_AUTOTUNE") == nullptr) &&
                             (nres > 1) && (!has_beta || D_out != C_ptr);
        if (do_tune) {
            for (int cw = 0; cw < 6; ++cw) {
                g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, B_fp8, plan.layA, A_fp8, plan.layB, &beta,
                                   C_ptr, plan.layD, D_out, plan.layD, &results[first_safe].algo,
                                   workspace, workspace_bytes, stream);
            }
            cudaStreamSynchronize(stream);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            float best_ms = 1e9f;
            int lim = std::min(nres, 12);
            for (int i = 0; i < lim; ++i) {
                if (!g_lt13_final.algo_preserves_fp32_accum(results[i].algo, out_is_f32 != 0, M)) continue;
                if (results[i].workspaceSize > workspace_bytes) continue;
                cublasStatus_t r = g_lt13_final.pMatmul(
                    g_lt13_final.lt, plan.desc, &alpha, B_fp8, plan.layA, A_fp8, plan.layB, &beta,
                    C_ptr, plan.layD, D_out, plan.layD, &results[i].algo,
                    workspace, workspace_bytes, stream);
                if (r != CUBLAS_STATUS_SUCCESS) continue;
                cudaStreamSynchronize(stream);
                for (int w = 0; w < 3; ++w) {
                    g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, B_fp8, plan.layA, A_fp8, plan.layB, &beta,
                                       C_ptr, plan.layD, D_out, plan.layD, &results[i].algo,
                                       workspace, workspace_bytes, stream);
                }
                cudaEventRecord(e0, stream);
                for (int it_t = 0; it_t < 10; ++it_t) {
                    g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, B_fp8, plan.layA, A_fp8, plan.layB, &beta,
                                       C_ptr, plan.layD, D_out, plan.layD, &results[i].algo,
                                       workspace, workspace_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_idx = i; }
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }

        plan.algo = results[best_idx].algo;
        plan.workspace_bytes = ((results[best_idx].workspaceSize + 255ULL) & ~255ULL);
        plan.valid = true;
        it = g_lt13_final.cache.emplace(key, plan).first;
    }

    MxFp8PlanFinal& plan = it->second;
    g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sf, sizeof(B_sf));
    g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sf, sizeof(A_sf));

    cublasStatus_t status = g_lt13_final.pMatmul(
        g_lt13_final.lt, plan.desc, &alpha, B_fp8, plan.layA, A_fp8, plan.layB, &beta,
        C_ptr, plan.layD, D_out, plan.layD, &plan.algo,
        (plan.workspace_bytes > 0) ? workspace : nullptr,
        (plan.workspace_bytes > 0) ? workspace_bytes : 0ULL,
        stream);
    return (int)status;
}

void launch_os4_rht16_qmma_sf_gemm_final(
    const void* A_fp8, const void* A_sf,
    const void* W_packed, const void* W_sc, const void* d_nf4,
    void* D_out, const void* C_resid_or_null,
    int M, int M_pad, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int C_pad_a = (((K >> 5) + 3) / 4) * 4;
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    os4_rht16_qmma_sf_gemm_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(A_fp8),
        reinterpret_cast<const uint8_t*>(A_sf),
        reinterpret_cast<const uint8_t*>(W_packed),
        reinterpret_cast<const __half*>(W_sc),
        reinterpret_cast<const float*>(d_nf4),
        reinterpret_cast<__nv_bfloat16*>(D_out),
        reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
        M, M_pad, N, K, C_pad_a);
}

void launch_os4_rht16_qmma_sf_fprop_final(
    const void* A_fp8, const void* A_sf,
    const void* W_packed, const void* W_sc, const void* d_nf4,
    void* D_out, const void* C_resid_or_null,
    int M, int M_pad, int N, int K, int cta_m_req, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int C_pad_a = (((K >> 5) + 3) / 4) * 4;
    const int n_tiles = (N + 63) / 64;
    const int m_tiles_256 = (M + 255) / 256;
    const int cta_m = (cta_m_req == 128 || cta_m_req == 256)
        ? cta_m_req : (((M <= 256 && n_tiles < 48) || (M <= 512 && n_tiles * m_tiles_256 < 64)) ? 128 : 256);
    if (cta_m == 256) {
        dim3 grid((N + 63) / 64, (M + 255) / 256);
        os4_rht16_qmma_sf_fprop_final_kernel<256, false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(A_fp8),
            reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const uint8_t*>(W_packed),
            reinterpret_cast<const __half*>(W_sc),
            reinterpret_cast<__nv_bfloat16*>(D_out),
            reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
            nullptr, nullptr, nullptr,
            reinterpret_cast<const float*>(d_nf4),
            M, M_pad, N, 0, (N + 63) / 64, K, C_pad_a);
    } else {
        dim3 grid((N + 63) / 64, (M + 127) / 128);
        os4_rht16_qmma_sf_fprop_final_kernel<128, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(A_fp8),
            reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const uint8_t*>(W_packed),
            reinterpret_cast<const __half*>(W_sc),
            reinterpret_cast<__nv_bfloat16*>(D_out),
            reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
            nullptr, nullptr, nullptr,
            reinterpret_cast<const float*>(d_nf4),
            M, M_pad, N, 0, (N + 63) / 64, K, C_pad_a);
    }
}

void launch_os4_rht16_qmma_sf_dual_fprop_final(
    const void* A_fp8, const void* A_sf,
    const void* W0_packed, const void* W0_sc, void* D0_out,
    const void* W1_packed, const void* W1_sc, void* D1_out,
    const void* d_nf4,
    int M, int M_pad, int N0, int N1, int K, int cta_m_req, cudaStream_t stream)
{
    if (M <= 0 || K <= 0 || (N0 <= 0 && N1 <= 0)) return;
    const int C_pad_a = (((K >> 5) + 3) / 4) * 4;
    const int g0 = (N0 + 63) / 64;
    const int g1 = (N1 + 63) / 64;
    const int n_tiles = g0 + g1;
    const int m_tiles_256 = (M + 255) / 256;
    const int cta_m = (cta_m_req == 128 || cta_m_req == 256)
        ? cta_m_req : (((M <= 256 && n_tiles < 48) || (M <= 512 && n_tiles * m_tiles_256 < 64)) ? 128 : 256);
    if (cta_m == 256) {
        dim3 grid(g0 + g1, (M + 255) / 256);
        os4_rht16_qmma_sf_fprop_final_kernel<256, true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(A_fp8),
            reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const uint8_t*>(W0_packed),
            reinterpret_cast<const __half*>(W0_sc),
            reinterpret_cast<__nv_bfloat16*>(D0_out),
            nullptr,
            reinterpret_cast<const uint8_t*>(W1_packed),
            reinterpret_cast<const __half*>(W1_sc),
            reinterpret_cast<__nv_bfloat16*>(D1_out),
            reinterpret_cast<const float*>(d_nf4),
            M, M_pad, N0, N1, g0, K, C_pad_a);
    } else {
        dim3 grid(g0 + g1, (M + 127) / 128);
        os4_rht16_qmma_sf_fprop_final_kernel<128, true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(A_fp8),
            reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const uint8_t*>(W0_packed),
            reinterpret_cast<const __half*>(W0_sc),
            reinterpret_cast<__nv_bfloat16*>(D0_out),
            nullptr,
            reinterpret_cast<const uint8_t*>(W1_packed),
            reinterpret_cast<const __half*>(W1_sc),
            reinterpret_cast<__nv_bfloat16*>(D1_out),
            reinterpret_cast<const float*>(d_nf4),
            M, M_pad, N0, N1, g0, K, C_pad_a);
    }
}

void launch_os4_transpose_rht16_qmma_sf_dgrad_final(
    const void* A_fp8, const void* A_sf,
    const void* W_packed, const void* W_sc, const void* d_nf4,
    void* D_out, const void* C_resid_or_null,
    int M, int M_pad, int I, int O, int O_pad,
    uint32_t sr_key, const void* d_rng_step, int cta_m_req, cudaStream_t stream)
{
    if (M <= 0 || I <= 0 || O <= 0) return;
    const int C_pad_o = (((O_pad >> 5) + 3) / 4) * 4;
    const int n_tiles = (I + 63) / 64;
    const int m_tiles_256 = (M + 255) / 256;
    const int cta_m = (cta_m_req == 128 || cta_m_req == 256)
        ? cta_m_req : (((M <= 256 && n_tiles < 48) || (M <= 512 && n_tiles * m_tiles_256 < 64)) ? 128 : 256);
    if (cta_m == 256) {
        dim3 grid((I + 63) / 64, (M + 255) / 256);
        os4_transpose_rht16_qmma_sf_dgrad_final_kernel<256><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(A_fp8),
            reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const uint8_t*>(W_packed),
            reinterpret_cast<const __half*>(W_sc),
            reinterpret_cast<const float*>(d_nf4),
            reinterpret_cast<__nv_bfloat16*>(D_out),
            reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
            M, M_pad, I, O, O_pad, C_pad_o,
            sr_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    } else {
        dim3 grid((I + 63) / 64, (M + 127) / 128);
        os4_transpose_rht16_qmma_sf_dgrad_final_kernel<128><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(A_fp8),
            reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const uint8_t*>(W_packed),
            reinterpret_cast<const __half*>(W_sc),
            reinterpret_cast<const float*>(d_nf4),
            reinterpret_cast<__nv_bfloat16*>(D_out),
            reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
            M, M_pad, I, O, O_pad, C_pad_o,
            sr_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    }
}

void launch_reduce_w_scale_fp16_amax_final(
    const void* w_scale_fp16, uint64_t n_sc, void* out_w_sdec, cudaStream_t stream)
{
    reduce_w_scale_fp16_amax_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(w_scale_fp16), n_sc, nullptr,
        reinterpret_cast<float*>(out_w_sdec), nullptr);
}

void launch_reduce_w_scale_fp16_amax_pair_final(
    const void* w0_sc, uint64_t n0, void* out0,
    const void* w1_sc, uint64_t n1, void* out1, cudaStream_t stream)
{
    reduce_w_scale_fp16_amax_pair_final_kernel<<<2, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(w0_sc), n0, reinterpret_cast<float*>(out0),
        reinterpret_cast<const __half*>(w1_sc), n1, reinterpret_cast<float*>(out1));
}

static inline void ensure_final_omma_512_smem_attrs() {
    static bool s_inited = false;
    if (!s_inited) {
        cudaFuncSetAttribute(os4_rht16_omma_sf_fprop_512_final_kernel<false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kFINAL_FPROP_512_SMEM_BYTES);
        cudaFuncSetAttribute(os4_rht16_omma_sf_fprop_512_final_kernel<false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kFINAL_FPROP_512_SMEM_BYTES);
        cudaFuncSetAttribute(os4_rht16_omma_sf_fprop_512_final_kernel<true, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kFINAL_FPROP_512_SMEM_BYTES);
        cudaFuncSetAttribute(os4_rht16_omma_sf_fprop_512_final_kernel<true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kFINAL_FPROP_512_SMEM_BYTES);
        cudaFuncSetAttribute(os4_transpose_rht16_omma_sf_dgrad_512_final_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kFINAL_DGRAD_512_SMEM_BYTES);
        s_inited = true;
    }
}

void launch_os4_rht16_omma_sf_fprop_final(
    const void* A_q, const void* A_sf, const void* d_a_sdec,
    const void* W_packed, const void* W_sc, const void* d_w_sdec, const void* d_nf4,
    void* D_out, const void* C_resid_or_null,
    int M, int M_pad, int N, int K, int cta_m_req, int use_mse46, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int C_pad_a = (((K >> 4) + 3) / 4) * 4;
    const int n_tiles = (N + 63) / 64;
    const int m_tiles_512 = (M + 511) / 512;
    const int m_tiles_256 = (M + 255) / 256;
    int cta_m;
    if (cta_m_req == 128 || cta_m_req == 256 || cta_m_req == 512) {
        cta_m = cta_m_req;
    } else if (M >= 1536 && n_tiles * m_tiles_512 >= 128) {
        cta_m = 512;
    } else if ((M <= 256 && n_tiles < 48) || (M <= 512 && n_tiles * m_tiles_256 < 64)) {
        cta_m = 128;
    } else {
        cta_m = 256;
    }
    if (cta_m == 512) {
        ensure_final_omma_512_smem_attrs();
        dim3 grid(n_tiles, m_tiles_512);
        if (use_mse46) {
            os4_rht16_omma_sf_fprop_512_final_kernel<false, true><<<grid, 512, kFINAL_FPROP_512_SMEM_BYTES, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W_packed), reinterpret_cast<const __half*>(W_sc),
                reinterpret_cast<const float*>(d_w_sdec),
                reinterpret_cast<__nv_bfloat16*>(D_out), reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
                nullptr, nullptr, nullptr, nullptr,
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N, 0, n_tiles, K, C_pad_a);
        } else {
            os4_rht16_omma_sf_fprop_512_final_kernel<false, false><<<grid, 512, kFINAL_FPROP_512_SMEM_BYTES, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W_packed), reinterpret_cast<const __half*>(W_sc),
                reinterpret_cast<const float*>(d_w_sdec),
                reinterpret_cast<__nv_bfloat16*>(D_out), reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
                nullptr, nullptr, nullptr, nullptr,
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N, 0, n_tiles, K, C_pad_a);
        }
    } else if (cta_m == 256) {
        dim3 grid(n_tiles, m_tiles_256);
        if (use_mse46) {
            os4_rht16_omma_sf_fprop_final_kernel<256, false, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W_packed), reinterpret_cast<const __half*>(W_sc),
                reinterpret_cast<const float*>(d_w_sdec),
                reinterpret_cast<__nv_bfloat16*>(D_out), reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
                nullptr, nullptr, nullptr, nullptr,
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N, 0, n_tiles, K, C_pad_a);
        } else {
            os4_rht16_omma_sf_fprop_final_kernel<256, false, false><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W_packed), reinterpret_cast<const __half*>(W_sc),
                reinterpret_cast<const float*>(d_w_sdec),
                reinterpret_cast<__nv_bfloat16*>(D_out), reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
                nullptr, nullptr, nullptr, nullptr,
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N, 0, n_tiles, K, C_pad_a);
        }
    } else {
        dim3 grid(n_tiles, (M + 127) / 128);
        if (use_mse46) {
            os4_rht16_omma_sf_fprop_final_kernel<128, false, true><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W_packed), reinterpret_cast<const __half*>(W_sc),
                reinterpret_cast<const float*>(d_w_sdec),
                reinterpret_cast<__nv_bfloat16*>(D_out), reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
                nullptr, nullptr, nullptr, nullptr,
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N, 0, n_tiles, K, C_pad_a);
        } else {
            os4_rht16_omma_sf_fprop_final_kernel<128, false, false><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W_packed), reinterpret_cast<const __half*>(W_sc),
                reinterpret_cast<const float*>(d_w_sdec),
                reinterpret_cast<__nv_bfloat16*>(D_out), reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
                nullptr, nullptr, nullptr, nullptr,
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N, 0, n_tiles, K, C_pad_a);
        }
    }
}

void launch_os4_rht16_omma_sf_dual_fprop_final(
    const void* A_q, const void* A_sf, const void* d_a_sdec,
    const void* W0_packed, const void* W0_sc, const void* d_w0_sdec, void* D0_out,
    const void* W1_packed, const void* W1_sc, const void* d_w1_sdec, void* D1_out,
    const void* d_nf4,
    int M, int M_pad, int N0, int N1, int K, int cta_m_req, int use_mse46, cudaStream_t stream)
{
    if (M <= 0 || K <= 0 || (N0 <= 0 && N1 <= 0)) return;
    const int C_pad_a = (((K >> 4) + 3) / 4) * 4;
    const int g0 = (N0 + 63) / 64;
    const int g1 = (N1 + 63) / 64;
    const int n_tiles = g0 + g1;
    const int m_tiles_512 = (M + 511) / 512;
    const int m_tiles_256 = (M + 255) / 256;
    int cta_m;
    if (cta_m_req == 128 || cta_m_req == 256 || cta_m_req == 512) {
        cta_m = cta_m_req;
    } else if (M >= 1536 && n_tiles * m_tiles_512 >= 128) {
        cta_m = 512;
    } else if ((M <= 256 && n_tiles < 48) || (M <= 512 && n_tiles * m_tiles_256 < 64)) {
        cta_m = 128;
    } else {
        cta_m = 256;
    }
    if (cta_m == 512) {
        ensure_final_omma_512_smem_attrs();
        dim3 grid(n_tiles, m_tiles_512);
        if (use_mse46) {
            os4_rht16_omma_sf_fprop_512_final_kernel<true, true><<<grid, 512, kFINAL_FPROP_512_SMEM_BYTES, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W0_packed), reinterpret_cast<const __half*>(W0_sc),
                reinterpret_cast<const float*>(d_w0_sdec), reinterpret_cast<__nv_bfloat16*>(D0_out), nullptr,
                reinterpret_cast<const uint8_t*>(W1_packed), reinterpret_cast<const __half*>(W1_sc),
                reinterpret_cast<const float*>(d_w1_sdec), reinterpret_cast<__nv_bfloat16*>(D1_out),
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N0, N1, g0, K, C_pad_a);
        } else {
            os4_rht16_omma_sf_fprop_512_final_kernel<true, false><<<grid, 512, kFINAL_FPROP_512_SMEM_BYTES, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W0_packed), reinterpret_cast<const __half*>(W0_sc),
                reinterpret_cast<const float*>(d_w0_sdec), reinterpret_cast<__nv_bfloat16*>(D0_out), nullptr,
                reinterpret_cast<const uint8_t*>(W1_packed), reinterpret_cast<const __half*>(W1_sc),
                reinterpret_cast<const float*>(d_w1_sdec), reinterpret_cast<__nv_bfloat16*>(D1_out),
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N0, N1, g0, K, C_pad_a);
        }
    } else if (cta_m == 256) {
        dim3 grid(n_tiles, m_tiles_256);
        if (use_mse46) {
            os4_rht16_omma_sf_fprop_final_kernel<256, true, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W0_packed), reinterpret_cast<const __half*>(W0_sc),
                reinterpret_cast<const float*>(d_w0_sdec), reinterpret_cast<__nv_bfloat16*>(D0_out), nullptr,
                reinterpret_cast<const uint8_t*>(W1_packed), reinterpret_cast<const __half*>(W1_sc),
                reinterpret_cast<const float*>(d_w1_sdec), reinterpret_cast<__nv_bfloat16*>(D1_out),
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N0, N1, g0, K, C_pad_a);
        } else {
            os4_rht16_omma_sf_fprop_final_kernel<256, true, false><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W0_packed), reinterpret_cast<const __half*>(W0_sc),
                reinterpret_cast<const float*>(d_w0_sdec), reinterpret_cast<__nv_bfloat16*>(D0_out), nullptr,
                reinterpret_cast<const uint8_t*>(W1_packed), reinterpret_cast<const __half*>(W1_sc),
                reinterpret_cast<const float*>(d_w1_sdec), reinterpret_cast<__nv_bfloat16*>(D1_out),
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N0, N1, g0, K, C_pad_a);
        }
    } else {
        dim3 grid(n_tiles, (M + 127) / 128);
        if (use_mse46) {
            os4_rht16_omma_sf_fprop_final_kernel<128, true, true><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W0_packed), reinterpret_cast<const __half*>(W0_sc),
                reinterpret_cast<const float*>(d_w0_sdec), reinterpret_cast<__nv_bfloat16*>(D0_out), nullptr,
                reinterpret_cast<const uint8_t*>(W1_packed), reinterpret_cast<const __half*>(W1_sc),
                reinterpret_cast<const float*>(d_w1_sdec), reinterpret_cast<__nv_bfloat16*>(D1_out),
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N0, N1, g0, K, C_pad_a);
        } else {
            os4_rht16_omma_sf_fprop_final_kernel<128, true, false><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
                reinterpret_cast<const float*>(d_a_sdec),
                reinterpret_cast<const uint8_t*>(W0_packed), reinterpret_cast<const __half*>(W0_sc),
                reinterpret_cast<const float*>(d_w0_sdec), reinterpret_cast<__nv_bfloat16*>(D0_out), nullptr,
                reinterpret_cast<const uint8_t*>(W1_packed), reinterpret_cast<const __half*>(W1_sc),
                reinterpret_cast<const float*>(d_w1_sdec), reinterpret_cast<__nv_bfloat16*>(D1_out),
                reinterpret_cast<const float*>(d_nf4), M, M_pad, N0, N1, g0, K, C_pad_a);
        }
    }
}

void launch_os4_transpose_rht16_omma_sf_dgrad_final(
    const void* A_q, const void* A_sf, const void* d_a_sdec,
    const void* W_packed, const void* W_sc, const void* d_w_sdec, const void* d_nf4,
    void* D_out, const void* C_resid_or_null,
    int M, int M_pad, int I, int O, int O_pad,
    uint32_t sr_key, const void* d_rng_step, int cta_m_req, cudaStream_t stream)
{
    if (M <= 0 || I <= 0 || O <= 0) return;
    const int C_pad_o = (((O_pad >> 4) + 3) / 4) * 4;
    const int n_tiles = (I + 63) / 64;
    const int m_tiles_512 = (M + 511) / 512;
    const int m_tiles_256 = (M + 255) / 256;
    int cta_m;
    if (cta_m_req == 128 || cta_m_req == 256 || cta_m_req == 512) {
        cta_m = cta_m_req;
    } else if (M >= 1024 && n_tiles * m_tiles_512 >= 128) {
        cta_m = 512;
    } else if ((M <= 256 && n_tiles < 48) || (M <= 512 && n_tiles * m_tiles_256 < 64)) {
        cta_m = 128;
    } else {
        cta_m = 256;
    }
    if (cta_m == 512) {
        ensure_final_omma_512_smem_attrs();
        dim3 grid(n_tiles, m_tiles_512);
        os4_transpose_rht16_omma_sf_dgrad_512_final_kernel<<<grid, 512, kFINAL_DGRAD_512_SMEM_BYTES, stream>>>(
            reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const float*>(d_a_sdec),
            reinterpret_cast<const uint8_t*>(W_packed), reinterpret_cast<const __half*>(W_sc),
            reinterpret_cast<const float*>(d_w_sdec), reinterpret_cast<const float*>(d_nf4),
            reinterpret_cast<__nv_bfloat16*>(D_out), reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
            M, M_pad, I, O, O_pad, C_pad_o, sr_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    } else if (cta_m == 256) {
        dim3 grid(n_tiles, m_tiles_256);
        os4_transpose_rht16_omma_sf_dgrad_final_kernel<256><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const float*>(d_a_sdec),
            reinterpret_cast<const uint8_t*>(W_packed), reinterpret_cast<const __half*>(W_sc),
            reinterpret_cast<const float*>(d_w_sdec), reinterpret_cast<const float*>(d_nf4),
            reinterpret_cast<__nv_bfloat16*>(D_out), reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
            M, M_pad, I, O, O_pad, C_pad_o, sr_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    } else {
        dim3 grid(n_tiles, (M + 127) / 128);
        os4_transpose_rht16_omma_sf_dgrad_final_kernel<128><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(A_q), reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const float*>(d_a_sdec),
            reinterpret_cast<const uint8_t*>(W_packed), reinterpret_cast<const __half*>(W_sc),
            reinterpret_cast<const float*>(d_w_sdec), reinterpret_cast<const float*>(d_nf4),
            reinterpret_cast<__nv_bfloat16*>(D_out), reinterpret_cast<const __nv_bfloat16*>(C_resid_or_null),
            M, M_pad, I, O, O_pad, C_pad_o, sr_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    }
}

void launch_slice_add_2d_bf16_final(
    const void* src, int src_stride, const void* resid, void* dst, int M, int N, cudaStream_t stream)
{
    size_t total = (size_t)M * (size_t)N;
    if (total == 0) return;
    int blocks = (int)std::min<size_t>((total + 255ULL) / 256ULL, 82ULL * 16ULL);
    if (blocks < 1) blocks = 1;
    slice_add_2d_bf16_final_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src), src_stride,
        reinterpret_cast<const __nv_bfloat16*>(resid),
        reinterpret_cast<__nv_bfloat16*>(dst), M, N);
}

void launch_int8_blk64_to_dual_mxfp8_final(
    const void* w_int8, const void* w_scale_fp16,
    void* W_row_fp8, void* W_row_sf,
    void* W_col_fp8, void* W_col_sf,
    int v_len, int v_len_pad, int D, cudaStream_t stream)
{
    if (v_len_pad <= 0 || D <= 0) return;
    const int d_blks  = D >> 5;
    const int v_blks  = v_len_pad >> 5;
    const int R_pad_v = ((v_len_pad + 127) / 128) * 128;
    const int C_pad_d = ((d_blks + 3) / 4) * 4;
    const int R_pad_d = ((D + 127) / 128) * 128;
    const int C_pad_v = ((v_blks + 3) / 4) * 4;
    if (R_pad_v != v_len_pad || C_pad_d != d_blks) {
        cudaMemsetAsync(W_row_sf, 0, (size_t)R_pad_v * (size_t)C_pad_d, stream);
    }
    if (R_pad_d != D || C_pad_v != v_blks) {
        cudaMemsetAsync(W_col_sf, 0, (size_t)R_pad_d * (size_t)C_pad_v, stream);
    }
    dim3 grid((D + 63) / 64, (v_len_pad + 63) / 64);
    int8_blk64_to_dual_mxfp8_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int8_t*>(w_int8),
        reinterpret_cast<const __half*>(w_scale_fp16),
        reinterpret_cast<uint8_t*>(W_row_fp8), reinterpret_cast<uint8_t*>(W_row_sf),
        reinterpret_cast<uint8_t*>(W_col_fp8), reinterpret_cast<uint8_t*>(W_col_sf),
        v_len, v_len_pad, D, C_pad_d, C_pad_v);
}

void launch_bf16_to_dual_mxfp8_final(
    const void* h_c, const void* targets, int V, int64_t ignore_index,
    void* H_row_fp8, void* H_row_sf,
    void* H_col_fp8, void* H_col_sf,
    int ct, int ct_pad, int D, cudaStream_t stream)
{
    if (ct_pad <= 0 || D <= 0) return;
    const int d_blks   = D >> 5;
    const int ct_blks  = ct_pad >> 5;
    const int R_pad_ct = ((ct_pad + 127) / 128) * 128;
    const int C_pad_d  = ((d_blks + 3) / 4) * 4;
    const int R_pad_d  = ((D + 127) / 128) * 128;
    const int C_pad_ct = ((ct_blks + 3) / 4) * 4;
    if (R_pad_ct != ct_pad || C_pad_d != d_blks) {
        cudaMemsetAsync(H_row_sf, 0, (size_t)R_pad_ct * (size_t)C_pad_d, stream);
    }
    if (R_pad_d != D || C_pad_ct != ct_blks) {
        cudaMemsetAsync(H_col_sf, 0, (size_t)R_pad_d * (size_t)C_pad_ct, stream);
    }
    dim3 grid((D + 63) / 64, (ct_pad + 63) / 64);
    bf16_to_dual_mxfp8_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h_c),
        reinterpret_cast<const int64_t*>(targets), V, ignore_index,
        reinterpret_cast<uint8_t*>(H_row_fp8), reinterpret_cast<uint8_t*>(H_row_sf),
        reinterpret_cast<uint8_t*>(H_col_fp8), reinterpret_cast<uint8_t*>(H_col_sf),
        ct, ct_pad, D, C_pad_d, C_pad_ct);
}

void launch_ce_chunk_split_onehot_mxfp8_final(
    const void* logits_v, const void* targets, const void* lse_slice, const void* d_grad_out,
    const void* d_inv_valid, int ct, int ct_pad, int v0, int v_len, int v_len_pad, int V, int64_t ignore_index,
    void* onehot_coeff,
    void* P_row_fp8, void* P_row_sf,
    void* P_col_fp8, void* P_col_sf,
    int emit_col, cudaStream_t stream)
{
    if (ct_pad <= 0 || v_len_pad <= 0) return;
    const int v_blks   = v_len_pad >> 5;
    const int ct_blks  = ct_pad >> 5;
    const int R_pad_ct = ((ct_pad + 127) / 128) * 128;
    const int C_pad_v  = ((v_blks + 3) / 4) * 4;
    const int R_pad_v  = ((v_len_pad + 127) / 128) * 128;
    const int C_pad_ct = ((ct_blks + 3) / 4) * 4;
    if (R_pad_ct != ct_pad || C_pad_v != v_blks) {
        cudaMemsetAsync(P_row_sf, 0, (size_t)R_pad_ct * (size_t)C_pad_v, stream);
    }
    if (emit_col && (R_pad_v != v_len_pad || C_pad_ct != ct_blks)) {
        cudaMemsetAsync(P_col_sf, 0, (size_t)R_pad_v * (size_t)C_pad_ct, stream);
    }
    dim3 grid((v_len_pad + 63) / 64, (ct_pad + 63) / 64);
    if (emit_col) {
        ce_chunk_split_onehot_mxfp8_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits_v),
            reinterpret_cast<const int64_t*>(targets),
            reinterpret_cast<const float*>(lse_slice),
            reinterpret_cast<const float*>(d_grad_out),
            reinterpret_cast<const float*>(d_inv_valid),
            ct, ct_pad, v0, v_len, v_len_pad, V, ignore_index, C_pad_v, C_pad_ct,
            reinterpret_cast<float*>(onehot_coeff),
            reinterpret_cast<uint8_t*>(P_row_fp8), reinterpret_cast<uint8_t*>(P_row_sf),
            reinterpret_cast<uint8_t*>(P_col_fp8), reinterpret_cast<uint8_t*>(P_col_sf));
    } else {
        ce_chunk_split_onehot_mxfp8_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits_v),
            reinterpret_cast<const int64_t*>(targets),
            reinterpret_cast<const float*>(lse_slice),
            reinterpret_cast<const float*>(d_grad_out),
            reinterpret_cast<const float*>(d_inv_valid),
            ct, ct_pad, v0, v_len, v_len_pad, V, ignore_index, C_pad_v, C_pad_ct,
            reinterpret_cast<float*>(onehot_coeff),
            reinterpret_cast<uint8_t*>(P_row_fp8), reinterpret_cast<uint8_t*>(P_row_sf),
            nullptr, nullptr);
    }
}

void launch_ce_dh_accum_onehot_final(
    const void* dh_tmp, const void* w_int8, const void* w_scale_fp16,
    const void* targets, const void* onehot_coeff, void* grad_h_slice,
    int ct, int D, int v0, int v_len, int64_t ignore_index, int is_first_v, cudaStream_t stream,
    const void* d_scale_a = nullptr, const void* d_scale_b = nullptr)
{
    if (ct <= 0 || D <= 0) return;
    ce_dh_accum_onehot_final_kernel<<<ct, 256, 0, stream>>>(
        reinterpret_cast<const float*>(dh_tmp),
        reinterpret_cast<const int8_t*>(w_int8),
        reinterpret_cast<const __half*>(w_scale_fp16),
        reinterpret_cast<const int64_t*>(targets),
        reinterpret_cast<const float*>(onehot_coeff),
        reinterpret_cast<float*>(grad_h_slice),
        ct, D, v0, v_len, ignore_index, is_first_v,
        reinterpret_cast<const float*>(d_scale_a),
        reinterpret_cast<const float*>(d_scale_b));
}

void launch_ce_build_sorted_target_runs_final(
    const void* targets_i64, void* scratch_base, size_t cub_temp_bytes,
    int T, int V, int64_t ignore_index, cudaStream_t stream)
{
    if (T <= 0) return;
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t sz_t = align256((size_t)T * sizeof(uint32_t));
    uint8_t* p = reinterpret_cast<uint8_t*>(scratch_base);
    uint32_t* keys_in      = reinterpret_cast<uint32_t*>(p); p += sz_t;
    uint32_t* keys_sorted  = reinterpret_cast<uint32_t*>(p); p += sz_t;
    int32_t*  vals_in      = reinterpret_cast<int32_t*>(p);  p += sz_t;
    int32_t*  vals_sorted  = reinterpret_cast<int32_t*>(p);  p += sz_t;
    int32_t*  is_new       = reinterpret_cast<int32_t*>(p);  p += sz_t;
    int32_t*  run_id       = reinterpret_cast<int32_t*>(p);  p += sz_t;
    uint32_t* run_vid      = reinterpret_cast<uint32_t*>(p); p += sz_t;
    int32_t*  run_start    = reinterpret_cast<int32_t*>(p);  p += sz_t;
    int32_t*  run_end      = reinterpret_cast<int32_t*>(p);  p += sz_t;
    int32_t*  d_num_unique = reinterpret_cast<int32_t*>(p);  p += 256ULL;
    void*     cub_temp     = reinterpret_cast<void*>(p);

    const int blocks_t = (T + 255) / 256;
    embed_init_key_val_final_kernel<int64_t><<<blocks_t, 256, 0, stream>>>(
        reinterpret_cast<const int64_t*>(targets_i64), keys_in, vals_in, T, V, ignore_index);
    int end_bit = (V < 65536) ? 16 : ((V < (1 << 24)) ? 24 : 32);
    size_t tmp_b = cub_temp_bytes;
    cub::DeviceRadixSort::SortPairs(cub_temp, tmp_b, keys_in, keys_sorted, vals_in, vals_sorted, T, 0, end_bit, stream);
    embed_mark_runs_final_kernel<<<blocks_t, 256, 0, stream>>>(keys_sorted, is_new, T);
    tmp_b = cub_temp_bytes;
    cub::DeviceScan::ExclusiveSum(cub_temp, tmp_b, is_new, run_id, T, stream);
    embed_scatter_runs_final_kernel<<<blocks_t, 256, 0, stream>>>(
        keys_sorted, is_new, run_id, run_vid, run_start, run_end, d_num_unique, T);
}

void launch_ce_dw_add_onehot_sorted_final(
    const void* scratch_base, const void* h_all, const void* onehot_coeff_all,
    void* dw_v_buf, int T, int D, int v0, int v_len, cudaStream_t stream)
{
    if (T <= 0 || D <= 0) return;
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t sz_t = align256((size_t)T * sizeof(uint32_t));
    const uint8_t* p = reinterpret_cast<const uint8_t*>(scratch_base);
    const int32_t*  vals_sorted  = reinterpret_cast<const int32_t*>(p + 3ULL * sz_t);
    const uint32_t* run_vid      = reinterpret_cast<const uint32_t*>(p + 6ULL * sz_t);
    const int32_t*  run_start    = reinterpret_cast<const int32_t*>(p + 7ULL * sz_t);
    const int32_t*  run_end      = reinterpret_cast<const int32_t*>(p + 8ULL * sz_t);
    const int32_t*  d_num_unique = reinterpret_cast<const int32_t*>(p + 9ULL * sz_t);

    int grid = std::min(T, 82 * 8);
    if (grid < 1) grid = 1;
    ce_dw_add_onehot_sorted_final_kernel<<<grid, 256, 0, stream>>>(
        run_vid, run_start, run_end, d_num_unique, vals_sorted,
        reinterpret_cast<const __nv_bfloat16*>(h_all),
        reinterpret_cast<const float*>(onehot_coeff_all),
        reinterpret_cast<float*>(dw_v_buf),
        D, v0, v_len);
}

void launch_add_f32_inplace_vec_final(
    void* dst, const void* src, uint64_t n, cudaStream_t stream)
{
    if (n == 0) return;
    int blocks = (int)std::min<uint64_t>(((n >> 2) + 255ULL) / 256ULL, 82ULL * 16ULL);
    if (blocks < 1) blocks = 1;
    add_f32_inplace_vec_final_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(src), n);
}

void launch_ce_dual_scale_dw_final(
    void* dw_v_buf, uint64_t n,
    const void* dgo_main, const void* inv_main,
    const void* dgo_mtp,  const void* inv_mtp,
    void* d_s_out, void* d_one_out, cudaStream_t stream)
{
    int blocks = (n > 0) ? (int)std::min<uint64_t>(((n >> 2) + 255ULL) / 256ULL, 82ULL * 16ULL) : 1;
    if (blocks < 1) blocks = 1;
    ce_dual_scale_dw_final_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<float*>(dw_v_buf), n,
        reinterpret_cast<const float*>(dgo_main),
        reinterpret_cast<const float*>(inv_main),
        reinterpret_cast<const float*>(dgo_mtp),
        reinterpret_cast<const float*>(inv_mtp),
        reinterpret_cast<float*>(d_s_out),
        reinterpret_cast<float*>(d_one_out));
}

void launch_qmma_sf_wgrad_rht64_stash_final(
    const void* A_fp8, const void* A_sf,
    const void* B_fp8, const void* B_sf,
    void* q_int8, void* sc_bf16,
    void* part_cand, void* part_err,
    int O, int I, int nb, int M_pad,
    uint32_t pair_seed, int is_accum, int is_odd,
    const void* d_rng_step, cudaStream_t stream)
{
    if (O <= 0 || I <= 0 || M_pad <= 0) return;
    const int C_pad_m = (((M_pad >> 5) + 3) / 4) * 4;
    dim3 grid(nb, (O + 127) / 128);
    if (is_accum) {
        qmma_sf_wgrad_rht64_stash_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(A_fp8), reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const uint8_t*>(B_fp8), reinterpret_cast<const uint8_t*>(B_sf),
            reinterpret_cast<int8_t*>(q_int8), reinterpret_cast<__nv_bfloat16*>(sc_bf16),
            reinterpret_cast<float*>(part_cand), reinterpret_cast<float*>(part_err),
            O, I, nb, M_pad, C_pad_m, pair_seed, is_odd, reinterpret_cast<const uint32_t*>(d_rng_step));
    } else {
        qmma_sf_wgrad_rht64_stash_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(A_fp8), reinterpret_cast<const uint8_t*>(A_sf),
            reinterpret_cast<const uint8_t*>(B_fp8), reinterpret_cast<const uint8_t*>(B_sf),
            reinterpret_cast<int8_t*>(q_int8), reinterpret_cast<__nv_bfloat16*>(sc_bf16),
            reinterpret_cast<float*>(part_cand), reinterpret_cast<float*>(part_err),
            O, I, nb, M_pad, C_pad_m, pair_seed, is_odd, reinterpret_cast<const uint32_t*>(d_rng_step));
    }
}

// =============================================================================
// NEW v20/v21 Phase 3.4/3.5 Path C (`nvf4_bridge`) extern "C" Launchers
// =============================================================================

void launch_os4_dequant_rht16_nvfp4_final(
    const void* w_packed, const void* w_scale_fp16, const void* d_nf4,
    const void* in_x_sdec_opt, void* d_s_dec_w, void* out_alpha_xw_opt,
    void* out_q, void* out_sf,
    int O, int O_pad, int K, cudaStream_t stream)
{
    if (O_pad <= 0 || K <= 0) return;
    const uint64_t n_sc = (uint64_t)O * (uint64_t)(K >> 5);
    reduce_w_scale_fp16_amax_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(w_scale_fp16), n_sc,
        reinterpret_cast<const float*>(in_x_sdec_opt),
        reinterpret_cast<float*>(d_s_dec_w),
        reinterpret_cast<float*>(out_alpha_xw_opt));

    const int k_sf_blks = K >> 4;
    const int R_pad     = ((O_pad + 127) / 128) * 128;
    const int C_pad     = ((k_sf_blks + 3) / 4) * 4;
    if (R_pad != O_pad) {
        cudaMemsetAsync(out_sf, 0, (size_t)R_pad * (size_t)C_pad, stream);
    }
    const uint64_t n_blk16 = (uint64_t)O_pad * (uint64_t)k_sf_blks;
    int grid = (int)std::min<uint64_t>((n_blk16 + 255ULL) / 256ULL, 82ULL * 32ULL);
    if (grid < 1) grid = 1;
    os4_dequant_rht16_nvfp4_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_packed),
        reinterpret_cast<const __half*>(w_scale_fp16),
        reinterpret_cast<const float*>(d_nf4),
        reinterpret_cast<const float*>(d_s_dec_w),
        reinterpret_cast<uint8_t*>(out_q),
        reinterpret_cast<uint8_t*>(out_sf),
        O, O_pad, K, C_pad);
}

void launch_os4_dequant_transpose_rht16_nvfp4_sr_final(
    const void* w_packed, const void* w_scale_fp16, const void* d_nf4,
    const void* saved_w_sdec_opt, void* tmp_w_sdec,
    const void* dy_row_sdec_opt, void* out_alpha_dgrad_opt,
    void* w_t_q, void* w_t_sf,
    int O, int O_pad, int K, uint32_t sr_key, const void* d_rng_step, cudaStream_t stream)
{
    if (O_pad <= 0 || K <= 0) return;
    const float* sdec_ptr = reinterpret_cast<const float*>(saved_w_sdec_opt);
    if (sdec_ptr == nullptr) {
        const uint64_t n_sc = (uint64_t)O * (uint64_t)(K >> 5);
        reduce_w_scale_fp16_amax_final_kernel<<<1, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(w_scale_fp16), n_sc,
            nullptr, reinterpret_cast<float*>(tmp_w_sdec), nullptr);
        sdec_ptr = reinterpret_cast<const float*>(tmp_w_sdec);
    }

    const int o_sf_blks = O_pad >> 4;
    const int R_pad     = ((K + 127) / 128) * 128;
    const int C_pad_o   = ((o_sf_blks + 3) / 4) * 4;
    if (R_pad != K) {
        cudaMemsetAsync(w_t_sf, 0, (size_t)R_pad * (size_t)C_pad_o, stream);
    }
    dim3 grid((K + 63) / 64, (O_pad + 63) / 64);
    os4_dequant_transpose_rht16_nvfp4_sr_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_packed),
        reinterpret_cast<const __half*>(w_scale_fp16),
        reinterpret_cast<const float*>(d_nf4),
        sdec_ptr,
        reinterpret_cast<const float*>(dy_row_sdec_opt),
        reinterpret_cast<float*>(out_alpha_dgrad_opt),
        reinterpret_cast<uint8_t*>(w_t_q),
        reinterpret_cast<uint8_t*>(w_t_sf),
        O, O_pad, K, C_pad_o, sr_key, reinterpret_cast<const uint32_t*>(d_rng_step));
}

void launch_rht16_dual_nvfp4_final(
    const void* A, int M, int D, int M_pad, int D_pad,
    void* d_amax_2, void* hist_amax_2_opt, int use_single_pass_hist,
    void* A_row_q, void* A_row_sf, void* row_sdec_out,
    void* A_col_q, void* A_col_sf, void* col_sdec_out,
    const void* in_x_col_sdec_opt, void* out_alpha_wgrad_opt,
    int sr_row, int emit_col,
    uint32_t row_rng_key, uint32_t col_rng_key, const void* d_rng_step, cudaStream_t stream,
    const void* precomp_amax2_opt)
{
    if (M_pad <= 0 || D_pad <= 0) return;
    dim3 grid((D_pad + 63) / 64, (M_pad + 63) / 64);

    const bool use_precomp = (precomp_amax2_opt != nullptr);
    const bool sp_hist = (!use_precomp) && (use_single_pass_hist != 0) && (hist_amax_2_opt != nullptr);
    if (!use_precomp) {
        cudaMemsetAsync(d_amax_2, 0, 2 * sizeof(float), stream);
        if (!sp_hist) {
            const uint64_t n_elems = (uint64_t)M * (uint64_t)D;
            int grid_r = (int)std::min<uint64_t>(((n_elems >> 3) + 255ULL) / 256ULL, 82ULL * 4ULL);
            if (grid_r < 1) grid_r = 1;
            reduce_bf16_4x_amax_final_kernel<<<grid_r, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(A), M, D, reinterpret_cast<float*>(d_amax_2));
        }
    }

    const int R_pad_m   = ((M_pad + 127) / 128) * 128;
    const int C_pad_row = (((D_pad >> 4) + 3) / 4) * 4;
    const int R_pad_d   = ((D_pad + 127) / 128) * 128;
    const int C_pad_col = (((M_pad >> 4) + 3) / 4) * 4;
    if (R_pad_m != M_pad) {
        cudaMemsetAsync(A_row_sf, 0, (size_t)R_pad_m * (size_t)C_pad_row, stream);
    }
    if (emit_col && R_pad_d != D_pad) {
        cudaMemsetAsync(A_col_sf, 0, (size_t)R_pad_d * (size_t)C_pad_col, stream);
    }

    const float* in_amax = reinterpret_cast<const float*>(use_precomp ? precomp_amax2_opt : (sp_hist ? hist_amax_2_opt : d_amax_2));
    float* next_amax     = sp_hist ? reinterpret_cast<float*>(d_amax_2) : nullptr;

    auto dispatch = [&](auto sr, auto ec, auto rec) {
        rht16_dual_nvfp4_64x64_final_kernel<decltype(sr)::value, decltype(ec)::value, decltype(rec)::value>
            <<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(A), M, D, M_pad, D_pad, C_pad_row, C_pad_col,
                in_amax, next_amax,
                reinterpret_cast<uint8_t*>(A_row_q), reinterpret_cast<uint8_t*>(A_row_sf), reinterpret_cast<float*>(row_sdec_out),
                decltype(ec)::value ? reinterpret_cast<uint8_t*>(A_col_q) : nullptr,
                decltype(ec)::value ? reinterpret_cast<uint8_t*>(A_col_sf) : nullptr,
                decltype(ec)::value ? reinterpret_cast<float*>(col_sdec_out) : nullptr,
                reinterpret_cast<const float*>(in_x_col_sdec_opt),
                reinterpret_cast<float*>(out_alpha_wgrad_opt),
                row_rng_key, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    };

    if (sp_hist) {
        if (sr_row && emit_col)       dispatch(std::true_type{},  std::true_type{},  std::true_type{});
        else if (sr_row && !emit_col) dispatch(std::true_type{},  std::false_type{}, std::true_type{});
        else if (!sr_row && emit_col) dispatch(std::false_type{}, std::true_type{},  std::true_type{});
        else                          dispatch(std::false_type{}, std::false_type{}, std::true_type{});
    } else {
        if (sr_row && emit_col)       dispatch(std::true_type{},  std::true_type{},  std::false_type{});
        else if (sr_row && !emit_col) dispatch(std::true_type{},  std::false_type{}, std::false_type{});
        else if (!sr_row && emit_col) dispatch(std::false_type{}, std::true_type{},  std::false_type{});
        else                          dispatch(std::false_type{}, std::false_type{}, std::false_type{});
    }

    if (hist_amax_2_opt != nullptr) {
        update_rolling_hist_final_kernel<<<1, 2, 0, stream>>>(
            reinterpret_cast<float*>(hist_amax_2_opt), reinterpret_cast<const float*>(d_amax_2), emit_col ? 2 : 1);
    }
}

void launch_swiglu_e2m1_rht16_nvfp4_final(
    const void* gate, const void* up,
    int M, int D, int M_pad, int D_pad, int B_row,
    void* d_amax_4, void* hist_amax_4_opt, int use_single_pass_hist,
    void* g_u8, void* g_sc, void* g_sdec,
    void* u_u8, void* u_sc, void* u_sdec,
    void* X_row_q, void* X_row_sf, void* x_row_sdec,
    void* x_col_q, void* x_col_sf, void* x_col_sdec,
    int emit_col, uint32_t col_rng_key, const void* d_rng_step, cudaStream_t stream)
{
    if (M_pad <= 0 || D_pad <= 0) return;
    cudaMemsetAsync(d_amax_4, 0, 4 * sizeof(float), stream);
    dim3 grid_am((D + 63) / 64, (M + 63) / 64);
    dim3 grid((D_pad + 63) / 64, (M_pad + 63) / 64);

    const bool sp_hist = (use_single_pass_hist != 0) && (hist_amax_4_opt != nullptr);
    if (!sp_hist) {
        const uint64_t n_elems = (uint64_t)M * (uint64_t)D;
        int grid_r = (int)std::min<uint64_t>(((n_elems >> 3) + 255ULL) / 256ULL, 82ULL * 4ULL);
        if (grid_r < 1) grid_r = 1;
        reduce_swiglu_bound_amax_final_kernel<<<grid_r, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            M, D, reinterpret_cast<float*>(d_amax_4));
    }

    const int R_pad_m   = ((M_pad + 127) / 128) * 128;
    const int C_pad_row = (((D_pad >> 4) + 3) / 4) * 4;
    const int R_pad_d   = ((D_pad + 127) / 128) * 128;
    const int C_pad_col = (((M_pad >> 4) + 3) / 4) * 4;
    if (R_pad_m != M_pad) cudaMemsetAsync(X_row_sf, 0, (size_t)R_pad_m * (size_t)C_pad_row, stream);
    if (emit_col && R_pad_d != D_pad) cudaMemsetAsync(x_col_sf, 0, (size_t)R_pad_d * (size_t)C_pad_col, stream);

    const float* in_amax = reinterpret_cast<const float*>(sp_hist ? hist_amax_4_opt : d_amax_4);
    float* next_amax     = sp_hist ? reinterpret_cast<float*>(d_amax_4) : nullptr;

    auto call_sw = [&](auto ec, auto rec) {
        swiglu_e2m1_rht16_nvfp4_emit_64x64_final_kernel<decltype(ec)::value, decltype(rec)::value><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            M, D, M_pad, D_pad, B_row, C_pad_row, C_pad_col, in_amax, next_amax,
            decltype(ec)::value ? reinterpret_cast<uint8_t*>(g_u8) : nullptr,
            decltype(ec)::value ? reinterpret_cast<uint8_t*>(g_sc) : nullptr,
            decltype(ec)::value ? reinterpret_cast<float*>(g_sdec) : nullptr,
            decltype(ec)::value ? reinterpret_cast<uint8_t*>(u_u8) : nullptr,
            decltype(ec)::value ? reinterpret_cast<uint8_t*>(u_sc) : nullptr,
            decltype(ec)::value ? reinterpret_cast<float*>(u_sdec) : nullptr,
            reinterpret_cast<uint8_t*>(X_row_q), reinterpret_cast<uint8_t*>(X_row_sf), reinterpret_cast<float*>(x_row_sdec),
            decltype(ec)::value ? reinterpret_cast<uint8_t*>(x_col_q) : nullptr,
            decltype(ec)::value ? reinterpret_cast<uint8_t*>(x_col_sf) : nullptr,
            decltype(ec)::value ? reinterpret_cast<float*>(x_col_sdec) : nullptr,
            col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    };

    if (sp_hist) {
        if (emit_col) call_sw(std::true_type{}, std::true_type{});
        else          call_sw(std::false_type{}, std::true_type{});
    } else {
        if (emit_col) call_sw(std::true_type{}, std::false_type{});
        else          call_sw(std::false_type{}, std::false_type{});
    }

    if (hist_amax_4_opt != nullptr) {
        update_rolling_hist_final_kernel<<<1, 4, 0, stream>>>(
            reinterpret_cast<float*>(hist_amax_4_opt), reinterpret_cast<const float*>(d_amax_4), 4);
    }
}

void launch_fp8_rmsnorm_rht16_nvfp4_final(
    const void* X, const void* W,
    int M, int H, int M_pad, int H_pad, float eps,
    void* d_amax_2, void* d_rstd,
    void* x_fp8, void* row_scale_bf16,
    void* norm_bf16_opt,
    void* X_row_q, void* X_row_sf, void* x_row_sdec,
    void* x_col_q, void* x_col_sf, void* x_col_sdec,
    int emit_col, int emit_norm_bf16, uint32_t col_rng_key, const void* d_rng_step, cudaStream_t stream,
    int zero_centered = 0)
{
    if (M <= 0 || H <= 0) return;
    cudaMemsetAsync(d_amax_2, 0, 2 * sizeof(float), stream);

    // Kernel 21E: Exact Zero-Extra-Pass RMSNorm Pass 1 computes exact 4.0 * max(|RMSNorm(X, W)|)
    // in a SINGLE pass, completely deleting rmsnorm_rht16_dual_amax_64x64!
    if (H == 512) {
        fp8_rmsnorm_rstd_wmax_fast_final_kernel<2><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16),
            reinterpret_cast<float*>(d_rstd), reinterpret_cast<float*>(d_amax_2), zero_centered);
    } else if (H == 1024) {
        fp8_rmsnorm_rstd_wmax_fast_final_kernel<4><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16),
            reinterpret_cast<float*>(d_rstd), reinterpret_cast<float*>(d_amax_2), zero_centered);
    } else if (H == 2048) {
        fp8_rmsnorm_rstd_wmax_fast_final_kernel<8><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16),
            reinterpret_cast<float*>(d_rstd), reinterpret_cast<float*>(d_amax_2), zero_centered);
    } else if (H == 4096) {
        fp8_rmsnorm_rstd_wmax_fast_final_kernel<16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), M, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16),
            reinterpret_cast<float*>(d_rstd), reinterpret_cast<float*>(d_amax_2), zero_centered);
    } else {
        fp8_rmsnorm_rstd_wmax_generic_final_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), M, H, eps,
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16),
            reinterpret_cast<float*>(d_rstd), reinterpret_cast<float*>(d_amax_2), zero_centered);
    }

    dim3 grid((H_pad + 63) / 64, (M_pad + 63) / 64);
    const int R_pad_m   = ((M_pad + 127) / 128) * 128;
    const int C_pad_row = (((H_pad >> 4) + 3) / 4) * 4;
    const int R_pad_h   = ((H_pad + 127) / 128) * 128;
    const int C_pad_col = (((M_pad >> 4) + 3) / 4) * 4;
    if (R_pad_m != M_pad) cudaMemsetAsync(X_row_sf, 0, (size_t)R_pad_m * (size_t)C_pad_row, stream);
    if (emit_col && R_pad_h != H_pad) cudaMemsetAsync(x_col_sf, 0, (size_t)R_pad_h * (size_t)C_pad_col, stream);

    if (emit_col) {
        if (emit_norm_bf16) {
            fp8_rmsnorm_rht16_nvfp4_emit_64x64_final_kernel<true, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const float*>(d_rstd), M, H, M_pad, H_pad, C_pad_row, C_pad_col,
                reinterpret_cast<const float*>(d_amax_2), reinterpret_cast<__nv_bfloat16*>(norm_bf16_opt),
                reinterpret_cast<uint8_t*>(X_row_q), reinterpret_cast<uint8_t*>(X_row_sf), reinterpret_cast<float*>(x_row_sdec),
                reinterpret_cast<uint8_t*>(x_col_q), reinterpret_cast<uint8_t*>(x_col_sf), reinterpret_cast<float*>(x_col_sdec),
                col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step), zero_centered);
        } else {
            fp8_rmsnorm_rht16_nvfp4_emit_64x64_final_kernel<true, false><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const float*>(d_rstd), M, H, M_pad, H_pad, C_pad_row, C_pad_col,
                reinterpret_cast<const float*>(d_amax_2), nullptr,
                reinterpret_cast<uint8_t*>(X_row_q), reinterpret_cast<uint8_t*>(X_row_sf), reinterpret_cast<float*>(x_row_sdec),
                reinterpret_cast<uint8_t*>(x_col_q), reinterpret_cast<uint8_t*>(x_col_sf), reinterpret_cast<float*>(x_col_sdec),
                col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step), zero_centered);
        }
    } else {
        if (emit_norm_bf16) {
            fp8_rmsnorm_rht16_nvfp4_emit_64x64_final_kernel<false, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const float*>(d_rstd), M, H, M_pad, H_pad, C_pad_row, C_pad_col,
                reinterpret_cast<const float*>(d_amax_2), reinterpret_cast<__nv_bfloat16*>(norm_bf16_opt),
                reinterpret_cast<uint8_t*>(X_row_q), reinterpret_cast<uint8_t*>(X_row_sf), reinterpret_cast<float*>(x_row_sdec),
                nullptr, nullptr, nullptr, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step), zero_centered);
        } else {
            fp8_rmsnorm_rht16_nvfp4_emit_64x64_final_kernel<false, false><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const float*>(d_rstd), M, H, M_pad, H_pad, C_pad_row, C_pad_col,
                reinterpret_cast<const float*>(d_amax_2), nullptr,
                reinterpret_cast<uint8_t*>(X_row_q), reinterpret_cast<uint8_t*>(X_row_sf), reinterpret_cast<float*>(x_row_sdec),
                nullptr, nullptr, nullptr, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step), zero_centered);
        }
    }
}

// NEW v21 Fused dSwiGLU->Dual NVFP4 Launcher (with LDG.E.128 exact Cauchy-Schwarz bound!)
void launch_dswiglu_e2m1_to_dual_nvfp4_final(
    const void* d_act,
    const void* g_u8, const void* g_sc, const void* g_sdec,
    const void* u_u8, const void* u_sc, const void* u_sdec,
    int M, int D, int M_pad, int D_pad, int B_row,
    void* d_amax_4, void* hist_amax_4_opt, int use_single_pass_hist,
    const void* x_col_sdec_opt,
    void* dg_row_q, void* dg_row_sf, void* dg_row_sdec,
    void* dg_col_q, void* dg_col_sf, void* dg_col_sdec, void* alpha_wg_g_opt,
    void* du_row_q, void* du_row_sf, void* du_row_sdec,
    void* du_col_q, void* du_col_sf, void* du_col_sdec, void* alpha_wg_u_opt,
    uint32_t rk_g, uint32_t ck_g, uint32_t rk_u, uint32_t ck_u,
    const void* d_rng_step, cudaStream_t stream, int strip_M)
{
    if (M_pad <= 0 || D_pad <= 0) return;
    cudaMemsetAsync(d_amax_4, 0, 4 * sizeof(float), stream);
    dim3 grid((D_pad + 63) / 64, (M_pad + 63) / 64);

    const bool sp_hist = (use_single_pass_hist != 0) && (hist_amax_4_opt != nullptr);
    if (!sp_hist) {
        const uint64_t n_blk32 = (uint64_t)M * (uint64_t)B_row;
        int grid_r = (int)std::min<uint64_t>((n_blk32 + 63ULL) / 64ULL, 82ULL * 4ULL);
        if (grid_r < 1) grid_r = 1;
        reduce_dact_swiglu_bound_final_kernel<<<grid_r, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_act),
            reinterpret_cast<const uint8_t*>(g_sc), reinterpret_cast<const float*>(g_sdec),
            reinterpret_cast<const uint8_t*>(u_sc), reinterpret_cast<const float*>(u_sdec),
            M, D, B_row, reinterpret_cast<float*>(d_amax_4), strip_M);
    }

    const int R_pad_m   = ((M_pad + 127) / 128) * 128;
    const int C_pad_row = (((D_pad >> 4) + 3) / 4) * 4;
    const int R_pad_d   = ((D_pad + 127) / 128) * 128;
    const int C_pad_col = (((M_pad >> 4) + 3) / 4) * 4;
    if (R_pad_m != M_pad) {
        cudaMemsetAsync(dg_row_sf, 0, (size_t)R_pad_m * (size_t)C_pad_row, stream);
        cudaMemsetAsync(du_row_sf, 0, (size_t)R_pad_m * (size_t)C_pad_row, stream);
    }
    if (R_pad_d != D_pad) {
        cudaMemsetAsync(dg_col_sf, 0, (size_t)R_pad_d * (size_t)C_pad_col, stream);
        cudaMemsetAsync(du_col_sf, 0, (size_t)R_pad_d * (size_t)C_pad_col, stream);
    }

    const float* in_amax = reinterpret_cast<const float*>(sp_hist ? hist_amax_4_opt : d_amax_4);
    float* next_amax     = sp_hist ? reinterpret_cast<float*>(d_amax_4) : nullptr;

    if (sp_hist) {
        dswiglu_e2m1_to_dual_nvfp4_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_act),
            reinterpret_cast<const uint8_t*>(g_u8), reinterpret_cast<const uint8_t*>(g_sc), reinterpret_cast<const float*>(g_sdec),
            reinterpret_cast<const uint8_t*>(u_u8), reinterpret_cast<const uint8_t*>(u_sc), reinterpret_cast<const float*>(u_sdec),
            M, D, M_pad, D_pad, B_row, C_pad_row, C_pad_col,
            in_amax, next_amax, reinterpret_cast<const float*>(x_col_sdec_opt),
            reinterpret_cast<uint8_t*>(dg_row_q), reinterpret_cast<uint8_t*>(dg_row_sf), reinterpret_cast<float*>(dg_row_sdec),
            reinterpret_cast<uint8_t*>(dg_col_q), reinterpret_cast<uint8_t*>(dg_col_sf), reinterpret_cast<float*>(dg_col_sdec),
            reinterpret_cast<float*>(alpha_wg_g_opt),
            reinterpret_cast<uint8_t*>(du_row_q), reinterpret_cast<uint8_t*>(du_row_sf), reinterpret_cast<float*>(du_row_sdec),
            reinterpret_cast<uint8_t*>(du_col_q), reinterpret_cast<uint8_t*>(du_col_sf), reinterpret_cast<float*>(du_col_sdec),
            reinterpret_cast<float*>(alpha_wg_u_opt),
            rk_g, ck_g, rk_u, ck_u, reinterpret_cast<const uint32_t*>(d_rng_step), strip_M);
    } else {
        dswiglu_e2m1_to_dual_nvfp4_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_act),
            reinterpret_cast<const uint8_t*>(g_u8), reinterpret_cast<const uint8_t*>(g_sc), reinterpret_cast<const float*>(g_sdec),
            reinterpret_cast<const uint8_t*>(u_u8), reinterpret_cast<const uint8_t*>(u_sc), reinterpret_cast<const float*>(u_sdec),
            M, D, M_pad, D_pad, B_row, C_pad_row, C_pad_col,
            in_amax, nullptr, reinterpret_cast<const float*>(x_col_sdec_opt),
            reinterpret_cast<uint8_t*>(dg_row_q), reinterpret_cast<uint8_t*>(dg_row_sf), reinterpret_cast<float*>(dg_row_sdec),
            reinterpret_cast<uint8_t*>(dg_col_q), reinterpret_cast<uint8_t*>(dg_col_sf), reinterpret_cast<float*>(dg_col_sdec),
            reinterpret_cast<float*>(alpha_wg_g_opt),
            reinterpret_cast<uint8_t*>(du_row_q), reinterpret_cast<uint8_t*>(du_row_sf), reinterpret_cast<float*>(du_row_sdec),
            reinterpret_cast<uint8_t*>(du_col_q), reinterpret_cast<uint8_t*>(du_col_sf), reinterpret_cast<float*>(du_col_sdec),
            reinterpret_cast<float*>(alpha_wg_u_opt),
            rk_g, ck_g, rk_u, ck_u, reinterpret_cast<const uint32_t*>(d_rng_step), strip_M);
    }

    if (hist_amax_4_opt != nullptr) {
        update_rolling_hist_final_kernel<<<1, 4, 0, stream>>>(
            reinterpret_cast<float*>(hist_amax_4_opt), reinterpret_cast<const float*>(d_amax_4), 4);
    }
}

size_t query_nvfp4_workspace_bytes_final(int M, int N, int K, int out_is_f32, int has_beta) {
    std::lock_guard<std::mutex> lk(g_nvfp4_final.mu);
    NvFp4GemmKeyFinal key{M, N, K, out_is_f32, has_beta};
    auto it = g_nvfp4_final.cache.find(key);
    if (it != g_nvfp4_final.cache.end() && it->second.valid) return it->second.workspace_bytes;
    if (has_beta) {
        auto it0 = g_nvfp4_final.cache.find(NvFp4GemmKeyFinal{M, N, K, out_is_f32, 0});
        if (it0 != g_nvfp4_final.cache.end() && it0->second.valid) return it0->second.workspace_bytes;
    }
    return 32ULL << 20;
}

int launch_nvfp4_gemm_final(
    const void* A_q, const void* A_sf, const void* s_dec_a,
    const void* B_q, const void* B_sf, const void* s_dec_b,
    void* D_out, const void* C_in_or_null,
    int M, int N, int K, int out_is_f32,
    void* workspace, size_t workspace_bytes,
    cudaStream_t stream)
{
    const int has_beta = (C_in_or_null != nullptr) ? 1 : 0;
    const void* C_ptr  = has_beta ? C_in_or_null : D_out;
    const cudaDataType_t dType = out_is_f32 ? CUDA_R_32F : CUDA_R_16BF;

    std::lock_guard<std::mutex> lk(g_nvfp4_final.mu);
    g_nvfp4_final.init_once();

    // v21 Fused Alpha: if s_dec_b == nullptr, s_dec_a is ALREADY pre-multiplied alpha (0 mul_two_scalars launch!)
    const float* p_alpha = nullptr;
    if (s_dec_b == nullptr) {
        p_alpha = reinterpret_cast<const float*>(s_dec_a);
    } else {
        float* slot_alpha = g_nvfp4_final.d_scalars + (g_nvfp4_final.alpha_slot++ & 63u);
        mul_two_scalars_final_kernel<<<1, 1, 0, stream>>>(
            slot_alpha, reinterpret_cast<const float*>(s_dec_a), reinterpret_cast<const float*>(s_dec_b));
        p_alpha = slot_alpha;
    }
    const float* p_beta = g_nvfp4_final.d_scalars + (has_beta ? 65 : 64);

    if (has_beta && D_out == C_ptr) {
        auto it0 = g_nvfp4_final.cache.find(NvFp4GemmKeyFinal{M, N, K, out_is_f32, 0});
        if (it0 != g_nvfp4_final.cache.end() && it0->second.valid && it0->second.workspace_bytes <= workspace_bytes) {
            MxFp8PlanFinal& plan0 = it0->second;
            g_lt13_final.pDescSetAttr(plan0.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sf, sizeof(B_sf));
            g_lt13_final.pDescSetAttr(plan0.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sf, sizeof(A_sf));
            cublasStatus_t st0 = g_lt13_final.pMatmul(
                g_lt13_final.lt, plan0.desc, p_alpha, B_q, plan0.layA, A_q, plan0.layB, p_beta,
                C_ptr, plan0.layD, D_out, plan0.layD, &plan0.algo,
                (plan0.workspace_bytes > 0) ? workspace : nullptr,
                (plan0.workspace_bytes > 0) ? workspace_bytes : 0ULL,
                stream);
            if (st0 == CUBLAS_STATUS_SUCCESS) return 0;
        }
    }

    NvFp4GemmKeyFinal key{M, N, K, out_is_f32, has_beta};
    auto it = g_nvfp4_final.cache.find(key);
    if (it == g_nvfp4_final.cache.end() || !it->second.valid) {
        MxFp8PlanFinal plan;
        g_lt13_final.pDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        int32_t ptrMode   = (int32_t)CUBLASLT_POINTER_MODE_DEVICE;
        int32_t scaleMode = (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;

        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptrMode, sizeof(ptrMode));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sf, sizeof(B_sf));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sf, sizeof(A_sf));

        g_lt13_final.pLayoutCreate(&plan.layA, CUDA_R_4F_E2M1, (uint64_t)K, (uint64_t)N, (int64_t)K);
        g_lt13_final.pLayoutCreate(&plan.layB, CUDA_R_4F_E2M1, (uint64_t)K, (uint64_t)M, (int64_t)K);
        g_lt13_final.pLayoutCreate(&plan.layD, dType,          (uint64_t)N, (uint64_t)M, (int64_t)N);

        cublasLtMatmulPreference_t pref;
        g_lt13_final.pPrefCreate(&pref);
        g_lt13_final.pPrefSetAttr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                &workspace_bytes, sizeof(workspace_bytes));
        cublasLtMatmulHeuristicResult_t results[64];
        int nres = 0;
        cublasStatus_t st = g_lt13_final.pGetHeuristic(
            g_lt13_final.lt, plan.desc, plan.layA, plan.layB, plan.layD, plan.layD,
            pref, 64, results, &nres);
        g_lt13_final.pPrefDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || nres == 0) {
            g_lt13_final.pLayoutDestroy(plan.layA);
            g_lt13_final.pLayoutDestroy(plan.layB);
            g_lt13_final.pLayoutDestroy(plan.layD);
            g_lt13_final.pDescDestroy(plan.desc);
            return (st != CUBLAS_STATUS_SUCCESS) ? (int)st : -1;
        }

        int first_safe = 0;
        for (int i = 0; i < nres; ++i) {
            if (g_lt13_final.algo_preserves_fp32_accum(results[i].algo, out_is_f32 != 0, M)) {
                first_safe = i;
                break;
            }
        }
        int best_idx = first_safe;

        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        const bool capturing = (cap_st != cudaStreamCaptureStatusNone);
        const bool do_tune = (!capturing) &&
                             ((int64_t)M * (int64_t)N * (int64_t)K >= 250000000LL) &&
                             (getenv("SM120_NO_AUTOTUNE") == nullptr) &&
                             (nres > 1) && (!has_beta || D_out != C_ptr);
        if (do_tune) {
            for (int cw = 0; cw < 6; ++cw) {
                g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, p_alpha, B_q, plan.layA, A_q, plan.layB, p_beta,
                                   C_ptr, plan.layD, D_out, plan.layD, &results[first_safe].algo,
                                   workspace, workspace_bytes, stream);
            }
            cudaStreamSynchronize(stream);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);

            // Round 1: fast screen over up to 48 heuristics -> keep Top-6 finalists
            struct Cand { int idx; float ms; };
            Cand cands[64];
            int n_cands = 0;
            int lim = std::min(nres, 48);
            for (int i = 0; i < lim; ++i) {
                if (!g_lt13_final.algo_preserves_fp32_accum(results[i].algo, out_is_f32 != 0, M)) continue;
                if (results[i].workspaceSize > workspace_bytes) continue;
                cublasStatus_t r = g_lt13_final.pMatmul(
                    g_lt13_final.lt, plan.desc, p_alpha, B_q, plan.layA, A_q, plan.layB, p_beta,
                    C_ptr, plan.layD, D_out, plan.layD, &results[i].algo,
                    workspace, workspace_bytes, stream);
                if (r != CUBLAS_STATUS_SUCCESS) continue;
                g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, p_alpha, B_q, plan.layA, A_q, plan.layB, p_beta,
                                   C_ptr, plan.layD, D_out, plan.layD, &results[i].algo,
                                   workspace, workspace_bytes, stream);
                cudaEventRecord(e0, stream);
                for (int it_t = 0; it_t < 3; ++it_t) {
                    g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, p_alpha, B_q, plan.layA, A_q, plan.layB, p_beta,
                                       C_ptr, plan.layD, D_out, plan.layD, &results[i].algo,
                                       workspace, workspace_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, e0, e1);
                cands[n_cands++] = Cand{i, ms};
            }
            // Partial selection sort for Top-6
            int top_k = std::min(n_cands, 6);
            for (int a = 0; a < top_k; ++a) {
                int best_p = a;
                for (int b = a + 1; b < n_cands; ++b) {
                    if (cands[b].ms < cands[best_p].ms) best_p = b;
                }
                if (best_p != a) std::swap(cands[a], cands[best_p]);
            }
            // Round 2: rigorous benchmark of Top-6 (4 warmup + 12 timed iters)
            float best_ms = 1e9f;
            for (int a = 0; a < top_k; ++a) {
                int idx = cands[a].idx;
                for (int w = 0; w < 4; ++w) {
                    g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, p_alpha, B_q, plan.layA, A_q, plan.layB, p_beta,
                                       C_ptr, plan.layD, D_out, plan.layD, &results[idx].algo,
                                       workspace, workspace_bytes, stream);
                }
                cudaEventRecord(e0, stream);
                for (int it_t = 0; it_t < 12; ++it_t) {
                    g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, p_alpha, B_q, plan.layA, A_q, plan.layB, p_beta,
                                       C_ptr, plan.layD, D_out, plan.layD, &results[idx].algo,
                                       workspace, workspace_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_idx = idx; }
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }

        plan.algo = results[best_idx].algo;
        plan.workspace_bytes = ((results[best_idx].workspaceSize + 255ULL) & ~255ULL);
        plan.valid = true;
        it = g_nvfp4_final.cache.emplace(key, plan).first;
    }

    MxFp8PlanFinal& plan = it->second;
    g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sf, sizeof(B_sf));
    g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sf, sizeof(A_sf));

    cublasStatus_t status = g_lt13_final.pMatmul(
        g_lt13_final.lt, plan.desc, p_alpha, B_q, plan.layA, A_q, plan.layB, p_beta,
        C_ptr, plan.layD, D_out, plan.layD, &plan.algo,
        (plan.workspace_bytes > 0) ? workspace : nullptr,
        (plan.workspace_bytes > 0) ? workspace_bytes : 0ULL,
        stream);
    return (int)status;
}

// =============================================================================
// NEW final Phase 4.1 Launchers:
//   - Kernel 22A: `launch_fp8_saved_rmsnorm_bwd_add_final`
//   - Kernel 22B: `launch_dswiglu_e2m1_to_dual_mxfp8_final` (Path B Exact-Format)
//   - Kernel 22C: `ExemptInt8Linear` `IMMA.16832` INT8 Quant/Transpose/GEMM/Epilogue
// =============================================================================

void launch_fp8_saved_rmsnorm_bwd_add_final(
    const void* grad_out, const void* grad_resid_opt, int x_is_bf16,
    const void* x_fp8, const void* row_scale_bf16,
    const void* W, int w_is_bf16, int M, int H, float eps,
    void* grad_x, void* part_dw_f32, void* dW_f32_or_null, void* dW_bf16_or_null, cudaStream_t stream,
    void* out_amax_2_opt,
    int zero_centered = 0)
{
    if (M <= 0 || H <= 0) return;
    int grid = std::min(M, 82 * 4);
    if (grid < 1) grid = 1;
    const bool has_resid = (grad_resid_opt != nullptr);
    const bool emit_amax = (out_amax_2_opt != nullptr);
    if (emit_amax) cudaMemsetAsync(out_amax_2_opt, 0, 2 * sizeof(float), stream);
    const bool aligned16 =
        ((((uintptr_t)grad_out) & 15ULL) == 0ULL) &&
        (!has_resid || ((((uintptr_t)grad_resid_opt) & 15ULL) == 0ULL)) &&
        ((((uintptr_t)x_fp8) & 15ULL) == 0ULL) &&
        ((((uintptr_t)W) & 15ULL) == 0ULL) &&
        ((((uintptr_t)grad_x) & 15ULL) == 0ULL);

    if (x_is_bf16 && w_is_bf16 && aligned16 && (H == 512 || H == 1024 || H == 2048 || H == 4096)) {
        auto run_fast = [&](auto ke_t, auto hr_t, auto ea_t) {
            fp8_saved_rmsnorm_bwd_add_bf16_fast_final_kernel<decltype(ke_t)::value, decltype(hr_t)::value, decltype(ea_t)::value>
                <<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(grad_out),
                    reinterpret_cast<const __nv_bfloat16*>(grad_resid_opt),
                    reinterpret_cast<const uint8_t*>(x_fp8),
                    reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16),
                    reinterpret_cast<const __nv_bfloat16*>(W),
                    M, eps,
                    reinterpret_cast<__nv_bfloat16*>(grad_x),
                    reinterpret_cast<float*>(part_dw_f32),
                    reinterpret_cast<float*>(out_amax_2_opt),
                    zero_centered);
        };
        auto disp_h = [&](auto hr_t, auto ea_t) {
            if (H == 512)       run_fast(std::integral_constant<int, 2>{},  hr_t, ea_t);
            else if (H == 1024) run_fast(std::integral_constant<int, 4>{},  hr_t, ea_t);
            else if (H == 2048) run_fast(std::integral_constant<int, 8>{},  hr_t, ea_t);
            else                run_fast(std::integral_constant<int, 16>{}, hr_t, ea_t);
        };
        if (has_resid) {
            if (emit_amax) disp_h(std::true_type{}, std::true_type{});
            else           disp_h(std::true_type{}, std::false_type{});
        } else {
            if (emit_amax) disp_h(std::false_type{}, std::true_type{});
            else           disp_h(std::false_type{}, std::false_type{});
        }
    } else if (x_is_bf16 && w_is_bf16) {
        fp8_saved_rmsnorm_bwd_add_generic_final_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const __nv_bfloat16*>(grad_resid_opt),
            reinterpret_cast<const uint8_t*>(x_fp8), reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16),
            reinterpret_cast<const __nv_bfloat16*>(W), M, H, eps,
            reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32),
            reinterpret_cast<float*>(out_amax_2_opt), zero_centered);
    } else if (x_is_bf16 && !w_is_bf16) {
        fp8_saved_rmsnorm_bwd_add_generic_final_kernel<__nv_bfloat16, float><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const __nv_bfloat16*>(grad_resid_opt),
            reinterpret_cast<const uint8_t*>(x_fp8), reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16),
            reinterpret_cast<const float*>(W), M, H, eps,
            reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32),
            reinterpret_cast<float*>(out_amax_2_opt), zero_centered);
    } else if (!x_is_bf16 && w_is_bf16) {
        fp8_saved_rmsnorm_bwd_add_generic_final_kernel<float, __nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(grad_out), reinterpret_cast<const float*>(grad_resid_opt),
            reinterpret_cast<const uint8_t*>(x_fp8), reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16),
            reinterpret_cast<const __nv_bfloat16*>(W), M, H, eps,
            reinterpret_cast<float*>(grad_x), reinterpret_cast<float*>(part_dw_f32),
            reinterpret_cast<float*>(out_amax_2_opt), zero_centered);
    } else {
        fp8_saved_rmsnorm_bwd_add_generic_final_kernel<float, float><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(grad_out), reinterpret_cast<const float*>(grad_resid_opt),
            reinterpret_cast<const uint8_t*>(x_fp8), reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16),
            reinterpret_cast<const float*>(W), M, H, eps,
            reinterpret_cast<float*>(grad_x), reinterpret_cast<float*>(part_dw_f32),
            reinterpret_cast<float*>(out_amax_2_opt), zero_centered);
    }

    reduce_rmsnorm_dw_det_final_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const float*>(part_dw_f32),
        reinterpret_cast<float*>(dW_f32_or_null),
        reinterpret_cast<__nv_bfloat16*>(dW_bf16_or_null),
        grid, H);
}

void launch_dswiglu_e2m1_to_dual_mxfp8_final(
    const void* d_act,
    const void* g_u8, const void* g_sc, const void* g_sdec,
    const void* u_u8, const void* u_sc, const void* u_sdec,
    int M, int D, int M_pad, int D_pad, int B_row,
    void* d_amax_4,
    void* dg_row_fp8, void* dg_row_sf,
    void* dg_col_fp8, void* dg_col_sf,
    void* du_row_fp8, void* du_row_sf,
    void* du_col_fp8, void* du_col_sf,
    uint32_t rk_g, uint32_t ck_g, uint32_t rk_u, uint32_t ck_u,
    const void* d_rng_step, cudaStream_t stream, int strip_M)
{
    if (M_pad <= 0 || D_pad <= 0) return;
    cudaMemsetAsync(d_amax_4, 0, 4 * sizeof(float), stream);
    dim3 grid_am((D + 63) / 64, (M + 63) / 64);
    dim3 grid((D_pad + 63) / 64, (M_pad + 63) / 64);

    // Exact 2-pass amax -> bit-exact Sym-INT4 UE4M3 scales on Path B!
    dswiglu_e2m1_amax_64x64_final_kernel<<<grid_am, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_act),
        reinterpret_cast<const uint8_t*>(g_u8), reinterpret_cast<const uint8_t*>(g_sc), reinterpret_cast<const float*>(g_sdec),
        reinterpret_cast<const uint8_t*>(u_u8), reinterpret_cast<const uint8_t*>(u_sc), reinterpret_cast<const float*>(u_sdec),
        M, D, B_row, reinterpret_cast<float*>(d_amax_4), strip_M);

    const int d_blks    = D_pad >> 5;
    const int R_pad_m   = ((M_pad + 127) / 128) * 128;
    const int C_pad_row = ((d_blks + 3) / 4) * 4;
    const int m_blks    = M_pad >> 5;
    const int R_pad_d   = ((D_pad + 127) / 128) * 128;
    const int C_pad_col = ((m_blks + 3) / 4) * 4;
    if (R_pad_m != M_pad || C_pad_row != d_blks) {
        cudaMemsetAsync(dg_row_sf, 0, (size_t)R_pad_m * (size_t)C_pad_row, stream);
        cudaMemsetAsync(du_row_sf, 0, (size_t)R_pad_m * (size_t)C_pad_row, stream);
    }
    if (dg_col_sf != nullptr && (R_pad_d != D_pad || C_pad_col != m_blks)) {
        cudaMemsetAsync(dg_col_sf, 0, (size_t)R_pad_d * (size_t)C_pad_col, stream);
    }
    if (du_col_sf != nullptr && (R_pad_d != D_pad || C_pad_col != m_blks)) {
        cudaMemsetAsync(du_col_sf, 0, (size_t)R_pad_d * (size_t)C_pad_col, stream);
    }

    dswiglu_e2m1_to_dual_mxfp8_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_act),
        reinterpret_cast<const uint8_t*>(g_u8), reinterpret_cast<const uint8_t*>(g_sc), reinterpret_cast<const float*>(g_sdec),
        reinterpret_cast<const uint8_t*>(u_u8), reinterpret_cast<const uint8_t*>(u_sc), reinterpret_cast<const float*>(u_sdec),
        M, D, M_pad, D_pad, B_row, C_pad_row, C_pad_col,
        reinterpret_cast<const float*>(d_amax_4),
        reinterpret_cast<uint8_t*>(dg_row_fp8), reinterpret_cast<uint8_t*>(dg_row_sf),
        reinterpret_cast<uint8_t*>(dg_col_fp8), reinterpret_cast<uint8_t*>(dg_col_sf),
        reinterpret_cast<uint8_t*>(du_row_fp8), reinterpret_cast<uint8_t*>(du_row_sf),
        reinterpret_cast<uint8_t*>(du_col_fp8), reinterpret_cast<uint8_t*>(du_col_sf),
        rk_g, ck_g, rk_u, ck_u, reinterpret_cast<const uint32_t*>(d_rng_step), strip_M);
}

void launch_bf16_to_int8_row_and_fp8_final(
    const void* X, int M, int M_pad, int K,
    void* X_i8, void* amax_x,
    void* x_fp8_opt, void* x_sc_bf16_opt, int emit_fp8, cudaStream_t stream,
    void* col_amax_opt = nullptr, int emit_col_amax = 0)
{
    if (M_pad <= 0 || K <= 0) return;
    const bool aligned16 =
        ((((uintptr_t)X) & 15ULL) == 0ULL) &&
        ((((uintptr_t)X_i8) & 15ULL) == 0ULL) &&
        (!emit_fp8 || ((((uintptr_t)x_fp8_opt) & 15ULL) == 0ULL));

    if (emit_col_amax && col_amax_opt != nullptr) {
        cudaMemsetAsync(col_amax_opt, 0, (size_t)K * sizeof(float), stream);
    }

    if (aligned16 && (K == 512 || K == 1024 || K == 2048 || K == 4096)) {
        const int rows_per_cta = (M_pad >= 8192) ? 64 : ((M_pad >= 2048) ? 16 : 4);
        const int grid = (M_pad + rows_per_cta - 1) / rows_per_cta;
        auto run_fast = [&](auto ef_t, auto ec_t, auto ke_t) {
            bf16_to_int8_row_and_fp8_fast_final_kernel<decltype(ef_t)::value, decltype(ec_t)::value, decltype(ke_t)::value>
                <<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), M, M_pad, rows_per_cta,
                    reinterpret_cast<int8_t*>(X_i8), reinterpret_cast<float*>(amax_x),
                    reinterpret_cast<uint8_t*>(x_fp8_opt), reinterpret_cast<__nv_bfloat16*>(x_sc_bf16_opt),
                    reinterpret_cast<float*>(col_amax_opt));
        };
        auto dispatch_k = [&](auto ef_t, auto ec_t) {
            if (K == 512)       run_fast(ef_t, ec_t, std::integral_constant<int, 2>{});
            else if (K == 1024) run_fast(ef_t, ec_t, std::integral_constant<int, 4>{});
            else if (K == 2048) run_fast(ef_t, ec_t, std::integral_constant<int, 8>{});
            else                run_fast(ef_t, ec_t, std::integral_constant<int, 16>{});
        };
        const bool do_col = (emit_col_amax != 0) && (col_amax_opt != nullptr);
        if (emit_fp8 && do_col)       dispatch_k(std::true_type{},  std::true_type{});
        else if (emit_fp8 && !do_col) dispatch_k(std::true_type{},  std::false_type{});
        else if (!emit_fp8 && do_col) dispatch_k(std::false_type{}, std::true_type{});
        else                          dispatch_k(std::false_type{}, std::false_type{});
    } else {
        if (emit_fp8) {
            bf16_to_int8_row_and_fp8_generic_final_kernel<true><<<M_pad, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), M, M_pad, K,
                reinterpret_cast<int8_t*>(X_i8), reinterpret_cast<float*>(amax_x),
                reinterpret_cast<uint8_t*>(x_fp8_opt), reinterpret_cast<__nv_bfloat16*>(x_sc_bf16_opt));
        } else {
            bf16_to_int8_row_and_fp8_generic_final_kernel<false><<<M_pad, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), M, M_pad, K,
                reinterpret_cast<int8_t*>(X_i8), reinterpret_cast<float*>(amax_x),
                nullptr, nullptr);
        }
        if (emit_col_amax && col_amax_opt != nullptr) {
            dim3 g_am((K + 63) / 64, std::min(32, std::max(1, (M + 255) / 256)));
            reduce_bf16_col_amax_final_kernel<<<g_am, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), M, K, reinterpret_cast<float*>(col_amax_opt));
        }
    }
}

void launch_int8_blk64_to_int8_row_final(
    const void* w_int8, const void* w_scale_fp16, int O, int I,
    void* W_i8, void* amax_w, cudaStream_t stream)
{
    if (O <= 0 || I <= 0) return;
    int8_blk64_to_int8_row_final_kernel<<<O, 256, 0, stream>>>(
        reinterpret_cast<const int8_t*>(w_int8), reinterpret_cast<const __half*>(w_scale_fp16),
        O, I, reinterpret_cast<int8_t*>(W_i8), reinterpret_cast<float*>(amax_w));
}

void launch_int8_blk64_transpose_int8_final(
    const void* w_int8, const void* w_scale_fp16, int O, int O_pad, int I,
    void* W_t_i8, void* col_amax, cudaStream_t stream)
{
    if (O <= 0 || I <= 0) return;
    cudaMemsetAsync(col_amax, 0, (size_t)I * sizeof(float), stream);
    dim3 g_am(I / 64, std::min(32, std::max(1, (O + 255) / 256)));
    reduce_int8_blk64_col_amax_final_kernel<<<g_am, 256, 0, stream>>>(
        reinterpret_cast<const int8_t*>(w_int8), reinterpret_cast<const __half*>(w_scale_fp16),
        O, I, reinterpret_cast<float*>(col_amax));
    dim3 g_tr(I / 64, (O_pad + 63) / 64);
    int8_blk64_transpose_int8_final_kernel<<<g_tr, 256, 0, stream>>>(
        reinterpret_cast<const int8_t*>(w_int8), reinterpret_cast<const __half*>(w_scale_fp16),
        reinterpret_cast<const float*>(col_amax), O, O_pad, I, reinterpret_cast<int8_t*>(W_t_i8));
}

void launch_bf16_transpose_int8_col_final(
    const void* src, int M, int M_pad, int N,
    void* dst_t, void* col_amax, cudaStream_t stream, int skip_reduce = 0)
{
    if (M <= 0 || N <= 0) return;
    if (!skip_reduce) {
        cudaMemsetAsync(col_amax, 0, (size_t)N * sizeof(float), stream);
        dim3 g_am((N + 63) / 64, std::min(32, std::max(1, (M + 255) / 256)));
        reduce_bf16_col_amax_final_kernel<<<g_am, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(src), M, N, reinterpret_cast<float*>(col_amax));
    }
    dim3 g_tr((N + 63) / 64, (M_pad + 63) / 64);
    bf16_transpose_int8_col_final_kernel<<<g_tr, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src), reinterpret_cast<const float*>(col_amax),
        M, M_pad, N, reinterpret_cast<int8_t*>(dst_t));
}

void launch_fp8_row_transpose_int8_col_final(
    const void* x_fp8, const void* x_sc_bf16, int M, int M_pad, int N,
    void* dst_t, void* col_amax, cudaStream_t stream, int skip_reduce = 0)
{
    if (M <= 0 || N <= 0) return;
    if (!skip_reduce) {
        cudaMemsetAsync(col_amax, 0, (size_t)N * sizeof(float), stream);
        dim3 g_am((N + 63) / 64, std::min(32, std::max(1, (M + 255) / 256)));
        reduce_fp8_row_col_amax_final_kernel<<<g_am, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(x_fp8), reinterpret_cast<const __nv_bfloat16*>(x_sc_bf16),
            M, N, reinterpret_cast<float*>(col_amax));
    }
    dim3 g_tr((N + 63) / 64, (M_pad + 63) / 64);
    fp8_row_transpose_int8_col_final_kernel<<<g_tr, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(x_fp8), reinterpret_cast<const __nv_bfloat16*>(x_sc_bf16),
        reinterpret_cast<const float*>(col_amax), M, M_pad, N, reinterpret_cast<int8_t*>(dst_t));
}

void launch_int32_outer_scale_epilogue_final(
    const void* acc_i32, const void* amax_a, const void* amax_b,
    void* out_ptr, int strip_m, int N, int out_is_bf16, int add_beta, cudaStream_t stream)
{
    if (strip_m <= 0 || N <= 0) return;
    uint64_t total8 = (uint64_t)strip_m * (uint64_t)(N >> 3);
    int grid = (int)std::min<uint64_t>((total8 + 255ULL) / 256ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    if (out_is_bf16 && add_beta) {
        int32_outer_scale_epilogue_final_kernel<true, true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(acc_i32), reinterpret_cast<const float*>(amax_a),
            reinterpret_cast<const float*>(amax_b), out_ptr, strip_m, N);
    } else if (out_is_bf16 && !add_beta) {
        int32_outer_scale_epilogue_final_kernel<true, false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(acc_i32), reinterpret_cast<const float*>(amax_a),
            reinterpret_cast<const float*>(amax_b), out_ptr, strip_m, N);
    } else if (!out_is_bf16 && add_beta) {
        int32_outer_scale_epilogue_final_kernel<false, true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(acc_i32), reinterpret_cast<const float*>(amax_a),
            reinterpret_cast<const float*>(amax_b), out_ptr, strip_m, N);
    } else {
        int32_outer_scale_epilogue_final_kernel<false, false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(acc_i32), reinterpret_cast<const float*>(amax_a),
            reinterpret_cast<const float*>(amax_b), out_ptr, strip_m, N);
    }
}

size_t query_imma_int8_workspace_bytes_final(int M, int N, int K) {
    std::lock_guard<std::mutex> lk(g_imma_final.mu);
    ImmaInt8KeyFinal key{M, N, K};
    auto it = g_imma_final.cache.find(key);
    if (it != g_imma_final.cache.end() && it->second.valid) return it->second.workspace_bytes;
    return 32ULL << 20;
}

int launch_imma_int8_gemm_final(
    const void* A_i8, const void* B_i8, void* D_i32,
    int M, int N, int K,
    void* workspace, size_t workspace_bytes, cudaStream_t stream)
{
    {
        std::lock_guard<std::mutex> lk_lt(g_lt13_final.mu);
        g_lt13_final.init_once();
    }
    const int32_t alpha = 1;
    const int32_t beta  = 0;

    std::lock_guard<std::mutex> lk(g_imma_final.mu);
    ImmaInt8KeyFinal key{M, N, K};
    auto it = g_imma_final.cache.find(key);
    if (it == g_imma_final.cache.end() || !it->second.valid) {
        MxFp8PlanFinal plan;
        g_lt13_final.pDescCreate(&plan.desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        int32_t ptrMode = (int32_t)CUBLASLT_POINTER_MODE_HOST;
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptrMode, sizeof(ptrMode));

        g_lt13_final.pLayoutCreate(&plan.layA, CUDA_R_8I,  (uint64_t)K, (uint64_t)N, (int64_t)K);
        g_lt13_final.pLayoutCreate(&plan.layB, CUDA_R_8I,  (uint64_t)K, (uint64_t)M, (int64_t)K);
        g_lt13_final.pLayoutCreate(&plan.layD, CUDA_R_32I, (uint64_t)N, (uint64_t)M, (int64_t)N);

        cublasLtMatmulPreference_t pref;
        g_lt13_final.pPrefCreate(&pref);
        g_lt13_final.pPrefSetAttr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                &workspace_bytes, sizeof(workspace_bytes));
        cublasLtMatmulHeuristicResult_t results[32];
        int nres = 0;
        cublasStatus_t st = g_lt13_final.pGetHeuristic(
            g_lt13_final.lt, plan.desc, plan.layA, plan.layB, plan.layD, plan.layD,
            pref, 32, results, &nres);
        g_lt13_final.pPrefDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || nres == 0) {
            g_lt13_final.pLayoutDestroy(plan.layA);
            g_lt13_final.pLayoutDestroy(plan.layB);
            g_lt13_final.pLayoutDestroy(plan.layD);
            g_lt13_final.pDescDestroy(plan.desc);
            return (st != CUBLAS_STATUS_SUCCESS) ? (int)st : -1;
        }

        int best_idx = 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        const bool capturing = (cap_st != cudaStreamCaptureStatusNone);
        const bool do_tune = (!capturing) &&
                             ((int64_t)M * (int64_t)N * (int64_t)K >= 250000000LL) &&
                             (getenv("SM120_NO_AUTOTUNE") == nullptr) &&
                             (nres > 1);
        if (do_tune) {
            for (int cw = 0; cw < 4; ++cw) {
                g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, B_i8, plan.layA, A_i8, plan.layB, &beta,
                                   D_i32, plan.layD, D_i32, plan.layD, &results[0].algo,
                                   workspace, workspace_bytes, stream);
            }
            cudaStreamSynchronize(stream);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            float best_ms = 1e9f;
            int lim = std::min(nres, 16);
            for (int i = 0; i < lim; ++i) {
                if (results[i].workspaceSize > workspace_bytes) continue;
                cublasStatus_t r = g_lt13_final.pMatmul(
                    g_lt13_final.lt, plan.desc, &alpha, B_i8, plan.layA, A_i8, plan.layB, &beta,
                    D_i32, plan.layD, D_i32, plan.layD, &results[i].algo,
                    workspace, workspace_bytes, stream);
                if (r != CUBLAS_STATUS_SUCCESS) continue;
                for (int w = 0; w < 2; ++w) {
                    g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, B_i8, plan.layA, A_i8, plan.layB, &beta,
                                       D_i32, plan.layD, D_i32, plan.layD, &results[i].algo,
                                       workspace, workspace_bytes, stream);
                }
                cudaEventRecord(e0, stream);
                for (int it_t = 0; it_t < 8; ++it_t) {
                    g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, B_i8, plan.layA, A_i8, plan.layB, &beta,
                                       D_i32, plan.layD, D_i32, plan.layD, &results[i].algo,
                                       workspace, workspace_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_idx = i; }
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }

        plan.algo = results[best_idx].algo;
        plan.workspace_bytes = ((results[best_idx].workspaceSize + 255ULL) & ~255ULL);
        plan.valid = true;
        it = g_imma_final.cache.emplace(key, plan).first;
    }

    MxFp8PlanFinal& plan = it->second;
    cublasStatus_t status = g_lt13_final.pMatmul(
        g_lt13_final.lt, plan.desc, &alpha, B_i8, plan.layA, A_i8, plan.layB, &beta,
        D_i32, plan.layD, D_i32, plan.layD, &plan.algo,
        (plan.workspace_bytes > 0) ? workspace : nullptr,
        (plan.workspace_bytes > 0) ? workspace_bytes : 0ULL,
        stream);
    return (int)status;
}

// NEW final Deterministic Zero-Atomic ExemptInt8 Grad Accum + FP32 norm_sq
void launch_exempt_grad_accum_norm_final(
    const void* dw_f32, void* dw_bf16_inout, void* part_sq_f32, void* d_norm_sq,
    uint64_t n_elems, int is_accum, cudaStream_t stream)
{
    if (n_elems == 0) {
        cudaMemsetAsync(d_norm_sq, 0, sizeof(float), stream);
        return;
    }
    uint64_t n4 = (n_elems + 3ULL) >> 2;
    int grid = (int)std::min<uint64_t>((n4 + 255ULL) / 256ULL, 82ULL * 16ULL);
    if (grid < 1) grid = 1;
    if (is_accum) {
        exempt_grad_accum_norm_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(dw_f32),
            reinterpret_cast<__nv_bfloat16*>(dw_bf16_inout),
            reinterpret_cast<float*>(part_sq_f32), n_elems);
    } else {
        exempt_grad_accum_norm_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(dw_f32),
            reinterpret_cast<__nv_bfloat16*>(dw_bf16_inout),
            reinterpret_cast<float*>(part_sq_f32), n_elems);
    }
    reduce_f32_sum_det_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const float*>(part_sq_f32), grid, reinterpret_cast<float*>(d_norm_sq));
}

// NEW final Phase 4.4 Launchers: RHT-16 Target-Masked Split-One-Hot NVFP4 CE Backward
void launch_reduce_fp16_max_to_sdec_final(
    const void* w_scale_fp16, uint64_t n_sc, void* out_sdec, cudaStream_t stream)
{
    if (n_sc == 0) {
        cudaMemsetAsync(out_sdec, 0, sizeof(float), stream);
        return;
    }
    reduce_w_scale_fp16_amax_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(w_scale_fp16), n_sc,
        nullptr, reinterpret_cast<float*>(out_sdec), nullptr);
}

void launch_reduce_bf16_max_to_sdec_final(
    const void* src_bf16, const void* targets, int T, int D, int V, int64_t ignore_index,
    void* out_sdec, cudaStream_t stream)
{
    cudaMemsetAsync(out_sdec, 0, sizeof(float), stream);
    if (T <= 0 || D <= 0) return;
    int grid = std::min(T, 82 * 4);
    if (grid < 1) grid = 1;
    reduce_bf16_max_to_sdec_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<const int64_t*>(targets), T, D, V, ignore_index,
        reinterpret_cast<float*>(out_sdec));
}

void launch_int8_blk64_to_mxfp8_row_and_rht16_nvfp4_col_final(
    const void* w_int8, const void* w_scale_fp16, const void* d_w_col_sdec,
    void* W_row_fp8, void* W_row_sf,
    void* W_col_q, void* W_col_sf,
    int v_len, int v_len_pad, int D, uint32_t col_rng_key,
    const void* d_rng_step, cudaStream_t stream)
{
    if (v_len_pad <= 0 || D <= 0) return;
    const int d_blks     = D >> 5;
    const int R_pad_v    = ((v_len_pad + 127) / 128) * 128;
    const int C_pad_d    = ((d_blks + 3) / 4) * 4;
    const int v_sf_blks  = v_len_pad >> 4;
    const int R_pad_d    = ((D + 127) / 128) * 128;
    const int C_pad_v_nv = ((v_sf_blks + 3) / 4) * 4;
    if (R_pad_v != v_len_pad || C_pad_d != d_blks) {
        cudaMemsetAsync(W_row_sf, 0, (size_t)R_pad_v * (size_t)C_pad_d, stream);
    }
    if (R_pad_d != D || C_pad_v_nv != v_sf_blks) {
        cudaMemsetAsync(W_col_sf, 0, (size_t)R_pad_d * (size_t)C_pad_v_nv, stream);
    }
    dim3 grid((D + 63) / 64, (v_len_pad + 63) / 64);
    int8_blk64_to_mxfp8_row_and_rht16_nvfp4_col_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int8_t*>(w_int8),
        reinterpret_cast<const __half*>(w_scale_fp16),
        reinterpret_cast<const float*>(d_w_col_sdec),
        reinterpret_cast<uint8_t*>(W_row_fp8), reinterpret_cast<uint8_t*>(W_row_sf),
        reinterpret_cast<uint8_t*>(W_col_q), reinterpret_cast<uint8_t*>(W_col_sf),
        v_len, v_len_pad, D, C_pad_d, C_pad_v_nv, col_rng_key,
        reinterpret_cast<const uint32_t*>(d_rng_step));
}

void launch_bf16_to_mxfp8_row_and_rht16_nvfp4_col_final(
    const void* h_c, const void* targets, int V, int64_t ignore_index, const void* d_h_col_sdec,
    void* H_row_fp8, void* H_row_sf,
    void* H_col_q, void* H_col_sf,
    int ct, int ct_pad, int D, uint32_t col_rng_key,
    const void* d_rng_step, cudaStream_t stream)
{
    if (ct_pad <= 0 || D <= 0) return;
    const int d_blks      = D >> 5;
    const int R_pad_ct    = ((ct_pad + 127) / 128) * 128;
    const int C_pad_d     = ((d_blks + 3) / 4) * 4;
    const int ct_sf_blks  = ct_pad >> 4;
    const int R_pad_d     = ((D + 127) / 128) * 128;
    const int C_pad_ct_nv = ((ct_sf_blks + 3) / 4) * 4;
    if (R_pad_ct != ct_pad || C_pad_d != d_blks) {
        cudaMemsetAsync(H_row_sf, 0, (size_t)R_pad_ct * (size_t)C_pad_d, stream);
    }
    if (R_pad_d != D || C_pad_ct_nv != ct_sf_blks) {
        cudaMemsetAsync(H_col_sf, 0, (size_t)R_pad_d * (size_t)C_pad_ct_nv, stream);
    }
    dim3 grid((D + 63) / 64, (ct_pad + 63) / 64);
    bf16_to_mxfp8_row_and_rht16_nvfp4_col_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h_c),
        reinterpret_cast<const int64_t*>(targets), V, ignore_index,
        reinterpret_cast<const float*>(d_h_col_sdec),
        reinterpret_cast<uint8_t*>(H_row_fp8), reinterpret_cast<uint8_t*>(H_row_sf),
        reinterpret_cast<uint8_t*>(H_col_q), reinterpret_cast<uint8_t*>(H_col_sf),
        ct, ct_pad, D, C_pad_d, C_pad_ct_nv, col_rng_key,
        reinterpret_cast<const uint32_t*>(d_rng_step));
}

void launch_ce_chunk_split_onehot_rht16_nvfp4_final(
    const void* logits_v, const void* targets, const void* lse_slice,
    const void* d_grad_out, const void* d_w_col_sdec, const void* d_h_col_sdec,
    const void* d_inv_valid, int ct, int ct_pad, int v0, int v_len, int v_len_pad, int V, int64_t ignore_index,
    void* onehot_coeff, void* alpha_dh_out, void* alpha_dw_out,
    void* P_row_q, void* P_row_sf,
    void* P_col_q, void* P_col_sf,
    int emit_col, uint32_t row_rng_key, uint32_t col_rng_key,
    const void* d_rng_step, cudaStream_t stream)
{
    if (ct_pad <= 0 || v_len_pad <= 0) return;
    const int v_sf_blks   = v_len_pad >> 4;
    const int ct_sf_blks  = ct_pad >> 4;
    const int R_pad_ct    = ((ct_pad + 127) / 128) * 128;
    const int C_pad_v_nv  = ((v_sf_blks + 3) / 4) * 4;
    const int R_pad_v     = ((v_len_pad + 127) / 128) * 128;
    const int C_pad_ct_nv = ((ct_sf_blks + 3) / 4) * 4;
    if (R_pad_ct != ct_pad || C_pad_v_nv != v_sf_blks) {
        cudaMemsetAsync(P_row_sf, 0, (size_t)R_pad_ct * (size_t)C_pad_v_nv, stream);
    }
    if (emit_col && (R_pad_v != v_len_pad || C_pad_ct_nv != ct_sf_blks)) {
        cudaMemsetAsync(P_col_sf, 0, (size_t)R_pad_v * (size_t)C_pad_ct_nv, stream);
    }
    dim3 grid((v_len_pad + 63) / 64, (ct_pad + 63) / 64);
    if (emit_col) {
        ce_chunk_split_onehot_rht16_nvfp4_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits_v),
            reinterpret_cast<const int64_t*>(targets),
            reinterpret_cast<const float*>(lse_slice),
            reinterpret_cast<const float*>(d_grad_out),
            reinterpret_cast<const float*>(d_w_col_sdec),
            reinterpret_cast<const float*>(d_h_col_sdec),
            reinterpret_cast<const float*>(d_inv_valid),
            ct, ct_pad, v0, v_len, v_len_pad, V, ignore_index, C_pad_v_nv, C_pad_ct_nv,
            reinterpret_cast<float*>(onehot_coeff),
            reinterpret_cast<float*>(alpha_dh_out),
            reinterpret_cast<float*>(alpha_dw_out),
            reinterpret_cast<uint8_t*>(P_row_q), reinterpret_cast<uint8_t*>(P_row_sf),
            reinterpret_cast<uint8_t*>(P_col_q), reinterpret_cast<uint8_t*>(P_col_sf),
            row_rng_key, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    } else {
        ce_chunk_split_onehot_rht16_nvfp4_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits_v),
            reinterpret_cast<const int64_t*>(targets),
            reinterpret_cast<const float*>(lse_slice),
            reinterpret_cast<const float*>(d_grad_out),
            reinterpret_cast<const float*>(d_w_col_sdec),
            nullptr,
            reinterpret_cast<const float*>(d_inv_valid),
            ct, ct_pad, v0, v_len, v_len_pad, V, ignore_index, C_pad_v_nv, C_pad_ct_nv,
            reinterpret_cast<float*>(onehot_coeff),
            reinterpret_cast<float*>(alpha_dh_out),
            nullptr,
            reinterpret_cast<uint8_t*>(P_row_q), reinterpret_cast<uint8_t*>(P_row_sf),
            nullptr, nullptr,
            row_rng_key, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    }
}

// =============================================================================
// NEW v28 Forge3D & Native Gated DeltaNet Launchers
// =============================================================================

void launch_fp8_saved_rmsnorm_fwd_zc_final(
    const void* X, int x_is_bf16, const void* W, int w_is_bf16,
    int M, int H, float eps, int zero_centered,
    void* out, void* x_fp8, void* row_scale_bf16, cudaStream_t stream)
{
    if (M <= 0 || H <= 0) return;
    if (!zero_centered) {
        launch_fp8_saved_rmsnorm_fwd_final(X, x_is_bf16, W, w_is_bf16, M, H, eps, out, x_fp8, row_scale_bf16, stream);
        return;
    }
    const bool aligned16 =
        ((((uintptr_t)X) & 15ULL) == 0ULL) && ((((uintptr_t)W) & 15ULL) == 0ULL) &&
        ((((uintptr_t)out) & 15ULL) == 0ULL) && ((((uintptr_t)x_fp8) & 15ULL) == 0ULL);
    if (x_is_bf16 && w_is_bf16 && aligned16) {
        if (H == 512) {
            fp8_saved_rmsnorm_fwd_bf16_fast_final_kernel<2, true><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
        if (H == 1024) {
            fp8_saved_rmsnorm_fwd_bf16_fast_final_kernel<4, true><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
        if (H == 2048) {
            fp8_saved_rmsnorm_fwd_bf16_fast_final_kernel<8, true><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
        if (H == 4096) {
            fp8_saved_rmsnorm_fwd_bf16_fast_final_kernel<16, true><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
            return;
        }
    }
    if (x_is_bf16 && w_is_bf16) {
        fp8_saved_rmsnorm_fwd_generic_final_kernel<__nv_bfloat16, __nv_bfloat16, true><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
            M, H, eps, reinterpret_cast<__nv_bfloat16*>(out),
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
    } else if (x_is_bf16 && !w_is_bf16) {
        fp8_saved_rmsnorm_fwd_generic_final_kernel<__nv_bfloat16, float, true><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const float*>(W),
            M, H, eps, reinterpret_cast<__nv_bfloat16*>(out),
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
    } else if (!x_is_bf16 && w_is_bf16) {
        fp8_saved_rmsnorm_fwd_generic_final_kernel<float, __nv_bfloat16, true><<<M, 256, 0, stream>>>(
            reinterpret_cast<const float*>(X), reinterpret_cast<const __nv_bfloat16*>(W),
            M, H, eps, reinterpret_cast<float*>(out),
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
    } else {
        fp8_saved_rmsnorm_fwd_generic_final_kernel<float, float, true><<<M, 256, 0, stream>>>(
            reinterpret_cast<const float*>(X), reinterpret_cast<const float*>(W),
            M, H, eps, reinterpret_cast<float*>(out),
            reinterpret_cast<uint8_t*>(x_fp8), reinterpret_cast<__nv_bfloat16*>(row_scale_bf16));
    }
}

void launch_fp8_saved_rmsnorm_bwd_zc_final(
    const void* grad_out, int x_is_bf16, const void* x_fp8, const void* row_scale_bf16,
    const void* W, int w_is_bf16, int M, int H, float eps, int zero_centered,
    void* grad_x, void* part_dw_f32, void* dW_f32_or_null, void* dW_bf16_or_null, cudaStream_t stream)
{
    if (M <= 0 || H <= 0) return;
    if (!zero_centered) {
        launch_fp8_saved_rmsnorm_bwd_final(
            grad_out, x_is_bf16, x_fp8, row_scale_bf16, W, w_is_bf16, M, H, eps,
            grad_x, part_dw_f32, dW_f32_or_null, dW_bf16_or_null, stream);
        return;
    }
    int grid = std::min(M, 82 * 4);
    if (grid < 1) grid = 1;
    const bool aligned16 =
        ((((uintptr_t)grad_out) & 15ULL) == 0ULL) && ((((uintptr_t)x_fp8) & 15ULL) == 0ULL) &&
        ((((uintptr_t)W) & 15ULL) == 0ULL) && ((((uintptr_t)grad_x) & 15ULL) == 0ULL);
    if (x_is_bf16 && w_is_bf16 && aligned16) {
        if (H == 512) {
            fp8_saved_rmsnorm_bwd_bf16_fast_final_kernel<2, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
                reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
        } else if (H == 1024) {
            fp8_saved_rmsnorm_bwd_bf16_fast_final_kernel<4, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
                reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
        } else if (H == 2048) {
            fp8_saved_rmsnorm_bwd_bf16_fast_final_kernel<8, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
                reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
        } else if (H == 4096) {
            fp8_saved_rmsnorm_bwd_bf16_fast_final_kernel<16, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
                reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
                M, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
        } else {
            fp8_saved_rmsnorm_bwd_generic_final_kernel<__nv_bfloat16, __nv_bfloat16, true><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
                reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
                M, H, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
        }
    } else if (x_is_bf16 && w_is_bf16) {
        fp8_saved_rmsnorm_bwd_generic_final_kernel<__nv_bfloat16, __nv_bfloat16, true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
            reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
            M, H, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
    } else if (x_is_bf16 && !w_is_bf16) {
        fp8_saved_rmsnorm_bwd_generic_final_kernel<__nv_bfloat16, float, true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
            reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const float*>(W),
            M, H, eps, reinterpret_cast<__nv_bfloat16*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
    } else if (!x_is_bf16 && w_is_bf16) {
        fp8_saved_rmsnorm_bwd_generic_final_kernel<float, __nv_bfloat16, true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
            reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const __nv_bfloat16*>(W),
            M, H, eps, reinterpret_cast<float*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
    } else {
        fp8_saved_rmsnorm_bwd_generic_final_kernel<float, float, true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(grad_out), reinterpret_cast<const uint8_t*>(x_fp8),
            reinterpret_cast<const __nv_bfloat16*>(row_scale_bf16), reinterpret_cast<const float*>(W),
            M, H, eps, reinterpret_cast<float*>(grad_x), reinterpret_cast<float*>(part_dw_f32));
    }
    int rgrid = (H + 255) / 256;
    reduce_rmsnorm_dw_det_final_kernel<<<rgrid, 256, 0, stream>>>(
        reinterpret_cast<const float*>(part_dw_f32),
        reinterpret_cast<float*>(dW_f32_or_null),
        reinterpret_cast<__nv_bfloat16*>(dW_bf16_or_null),
        grid, H);
}

void launch_doc_ids_to_pos_final(
    const void* doc_ids, void* doc_pos_out, void* seg_ids_i32_out,
    int B, int S, cudaStream_t stream)
{
    if (B <= 0 || S <= 0) return;
    doc_ids_to_pos_final_kernel<int64_t><<<B, 256, 0, stream>>>(
        reinterpret_cast<const int64_t*>(doc_ids),
        reinterpret_cast<int64_t*>(doc_pos_out),
        reinterpret_cast<int32_t*>(seg_ids_i32_out), B, S);
}

void launch_doc_ids_to_seg_ids_final(
    const void* doc_ids, int is_i32, void* seg_ids_i32_out,
    int B, int S, cudaStream_t stream)
{
    if (B <= 0 || S <= 0) return;
    if (is_i32) {
        doc_ids_to_pos_final_kernel<int32_t><<<B, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(doc_ids),
            nullptr,
            reinterpret_cast<int32_t*>(seg_ids_i32_out), B, S);
    } else {
        doc_ids_to_pos_final_kernel<int64_t><<<B, 256, 0, stream>>>(
            reinterpret_cast<const int64_t*>(doc_ids),
            nullptr,
            reinterpret_cast<int32_t*>(seg_ids_i32_out), B, S);
    }
}

void launch_mrope_cos_sin_final(
    const void* pos_ids_opt, const void* inv_freq, const void* axis_map,
    float mscale, int B_cos, int S, int n_pairs, int pos_ndim,
    void* cos_out, void* sin_out, cudaStream_t stream)
{
    int64_t total = (int64_t)B_cos * (int64_t)S * (int64_t)n_pairs;
    if (total <= 0) return;
    int grid = (int)std::min<int64_t>((total + 255LL) / 256LL, 82LL * 32LL);
    mrope_cos_sin_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int64_t*>(pos_ids_opt),
        reinterpret_cast<const float*>(inv_freq),
        reinterpret_cast<const int64_t*>(axis_map),
        mscale, B_cos, S, n_pairs, pos_ndim,
        reinterpret_cast<float*>(cos_out), reinterpret_cast<float*>(sin_out));
}

void launch_forge3d_mask_cross_doc_targets_final(
    const void* labels, const void* doc_ids_opt, void* targets_out,
    int B, int S, int valid_len, int k_offset, int64_t ignore_index, cudaStream_t stream)
{
    int64_t total = (int64_t)B * (int64_t)valid_len;
    if (total <= 0) return;
    int grid = (int)std::min<int64_t>((total + 255LL) / 256LL, 82LL * 32LL);
    forge3d_mask_cross_doc_targets_final_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int64_t*>(labels),
        reinterpret_cast<const int32_t*>(doc_ids_opt),
        reinterpret_cast<int64_t*>(targets_out),
        B, S, valid_len, k_offset, ignore_index);
}

void launch_gqa_q_split_norm_fwd_final(
    const void* q_gate, const void* q_norm_w, int M, int Hq, float eps,
    int has_norm, int zero_centered,
    void* q_out, void* q_pre_fp8, void* q_pre_sc, void* gate_fp8, void* gate_sc, cudaStream_t stream)
{
    int total_rows = M * Hq;
    if (total_rows <= 0) return;
    int grid = (total_rows + 7) / 8;
    if (zero_centered) {
        gqa_q_split_norm_fwd_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_gate), reinterpret_cast<const __nv_bfloat16*>(q_norm_w),
            M, Hq, eps, has_norm,
            reinterpret_cast<__nv_bfloat16*>(q_out),
            reinterpret_cast<uint8_t*>(q_pre_fp8), reinterpret_cast<__nv_bfloat16*>(q_pre_sc),
            reinterpret_cast<uint8_t*>(gate_fp8), reinterpret_cast<__nv_bfloat16*>(gate_sc));
    } else {
        gqa_q_split_norm_fwd_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_gate), reinterpret_cast<const __nv_bfloat16*>(q_norm_w),
            M, Hq, eps, has_norm,
            reinterpret_cast<__nv_bfloat16*>(q_out),
            reinterpret_cast<uint8_t*>(q_pre_fp8), reinterpret_cast<__nv_bfloat16*>(q_pre_sc),
            reinterpret_cast<uint8_t*>(gate_fp8), reinterpret_cast<__nv_bfloat16*>(gate_sc));
    }
}

void launch_gqa_q_merge_norm_bwd_final(
    const void* dq_normed, const void* dgate, const void* q_pre_fp8, const void* q_pre_sc,
    const void* q_norm_w, int total_rows, float eps, int has_norm, int zero_centered,
    void* dq_gate_out, void* dw_part, void* dw_bf16_out, cudaStream_t stream)
{
    if (total_rows <= 0) return;
    int grid = std::min((total_rows + 7) / 8, 82 * 4);
    if (grid < 1) grid = 1;
    if (zero_centered) {
        gqa_q_merge_norm_bwd_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dq_normed), reinterpret_cast<const __nv_bfloat16*>(dgate),
            reinterpret_cast<const uint8_t*>(q_pre_fp8), reinterpret_cast<const __nv_bfloat16*>(q_pre_sc),
            reinterpret_cast<const __nv_bfloat16*>(q_norm_w), total_rows, eps, has_norm,
            reinterpret_cast<__nv_bfloat16*>(dq_gate_out), reinterpret_cast<float*>(dw_part));
    } else {
        gqa_q_merge_norm_bwd_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dq_normed), reinterpret_cast<const __nv_bfloat16*>(dgate),
            reinterpret_cast<const uint8_t*>(q_pre_fp8), reinterpret_cast<const __nv_bfloat16*>(q_pre_sc),
            reinterpret_cast<const __nv_bfloat16*>(q_norm_w), total_rows, eps, has_norm,
            reinterpret_cast<__nv_bfloat16*>(dq_gate_out), reinterpret_cast<float*>(dw_part));
    }
    if (has_norm && dw_bf16_out != nullptr) {
        reduce_rmsnorm_dw_det_final_kernel<<<1, 256, 0, stream>>>(
            reinterpret_cast<const float*>(dw_part), nullptr,
            reinterpret_cast<__nv_bfloat16*>(dw_bf16_out), grid, 128);
    }
}

void launch_fa_fp8_doc_mrope_fwd_final(
    const void* q_bshd, const void* k_bshd, const void* v_bshd,
    const void* cos_tab, const void* sin_tab,
    const void* doc_ids_opt, const void* gate_fp8_opt, const void* gate_sc_opt,
    void* s_Q, void* s_K, void* s_V,
    void* Q_r, void* K_r, void* V_r,
    void* O_bshd, void* O_r_or_null, void* sO_row_or_null, void* M_lse_or_null,
    int B, int B_cos, int S, int S_pad, int H_q, int H_kv, int D,
    int rotary_dim, float mscale, float sm_scale, cudaStream_t stream)
{
    if (B <= 0 || S <= 0) return;
    dim3 g_am(H_q + 2 * H_kv, B);
    dim3 g_q(S_pad / 64, H_q + 2 * H_kv, B);
    dim3 g_fa((S + 63) / 64, B * H_q);
    const size_t smem_fa = (size_t)(4 * 64 * D);
    const bool has_doc  = (doc_ids_opt != nullptr);
    const bool has_gate = (gate_fp8_opt != nullptr && gate_sc_opt != nullptr);

    auto run_d = [&](auto d_tag) {
        constexpr int DD = decltype(d_tag)::value;
        mrope_amax_single_final_kernel<DD><<<g_am, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bshd),
            reinterpret_cast<const __nv_bfloat16*>(k_bshd),
            reinterpret_cast<const __nv_bfloat16*>(v_bshd),
            reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
            B, B_cos, S, H_q, H_kv, rotary_dim, mscale,
            reinterpret_cast<float*>(s_Q), reinterpret_cast<float*>(s_K), reinterpret_cast<float*>(s_V));
        mrope_quant_fp8_single_final_kernel<DD><<<g_q, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bshd),
            reinterpret_cast<const __nv_bfloat16*>(k_bshd),
            reinterpret_cast<const __nv_bfloat16*>(v_bshd),
            reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
            reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
            B, B_cos, S, S_pad, H_q, H_kv, rotary_dim, mscale,
            reinterpret_cast<uint8_t*>(Q_r), reinterpret_cast<uint8_t*>(K_r), reinterpret_cast<uint8_t*>(V_r));
        auto launch_fa = [&](auto doc_t, auto gate_t) {
            fa_fp8_doc_fwd_final_kernel<DD, decltype(doc_t)::value, decltype(gate_t)::value><<<g_fa, 128, smem_fa, stream>>>(
                reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r), reinterpret_cast<const uint8_t*>(V_r),
                reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
                reinterpret_cast<const int32_t*>(doc_ids_opt),
                reinterpret_cast<const uint8_t*>(gate_fp8_opt), reinterpret_cast<const __nv_bfloat16*>(gate_sc_opt),
                reinterpret_cast<__nv_bfloat16*>(O_bshd), reinterpret_cast<uint8_t*>(O_r_or_null),
                reinterpret_cast<__nv_bfloat16*>(sO_row_or_null), reinterpret_cast<float*>(M_lse_or_null),
                B, S, S_pad, H_q, H_kv, sm_scale);
        };
        if (has_doc && has_gate)       launch_fa(std::true_type{},  std::true_type{});
        else if (has_doc && !has_gate) launch_fa(std::true_type{},  std::false_type{});
        else if (!has_doc && has_gate) launch_fa(std::false_type{}, std::true_type{});
        else                           launch_fa(std::false_type{}, std::false_type{});
    };
    if (D == 64) run_d(std::integral_constant<int, 64>{});
    else         run_d(std::integral_constant<int, 128>{});
}

void launch_fa_fp8_doc_mrope_bwd_final(
    const void* Q_r, const void* K_r, const void* V_r,
    const void* s_Q, const void* s_K, const void* s_V,
    const void* O_r, const void* sO_row, const void* M_lse,
    const void* dO_bshd, const void* cos_tab, const void* sin_tab,
    const void* doc_ids_opt, const void* gate_fp8_opt, const void* gate_sc_opt,
    void* dO_pre_or_null, void* dGate_or_null,
    void* Delta, void* s_dO, void* dO_r,
    void* dQ_bshd, void* dK_bshd, void* dV_bshd,
    int B, int B_cos, int S, int S_pad, int H_q, int H_kv, int D,
    int rotary_dim, float mscale, float sm_scale, cudaStream_t stream)
{
    if (B <= 0 || S <= 0) return;
    dim3 g_do(S_pad / 64, B * H_q);
    dim3 g_dkdv((S + 63) / 64, B * H_kv);
    dim3 g_dq((S + 63) / 64, B * H_q);
    const size_t smem_dkdv = (size_t)(4 * 64 * D + 512);
    const size_t smem_dq   = (size_t)(4 * 64 * D);
    const bool has_doc  = (doc_ids_opt != nullptr);
    const bool has_gate = (gate_fp8_opt != nullptr && gate_sc_opt != nullptr);
    const void* do_for_quant = has_gate ? dO_pre_or_null : dO_bshd;

    auto run_d = [&](auto d_tag) {
        constexpr int DD = decltype(d_tag)::value;
        if (has_gate) {
            fa_bwd_gate_delta_do_amax_final_kernel<DD, true><<<B * H_q, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(O_r), reinterpret_cast<const __nv_bfloat16*>(sO_row),
                reinterpret_cast<const __nv_bfloat16*>(dO_bshd),
                reinterpret_cast<const uint8_t*>(gate_fp8_opt), reinterpret_cast<const __nv_bfloat16*>(gate_sc_opt),
                B, H_q, S, S_pad,
                reinterpret_cast<__nv_bfloat16*>(dO_pre_or_null), reinterpret_cast<__nv_bfloat16*>(dGate_or_null),
                reinterpret_cast<float*>(Delta), reinterpret_cast<float*>(s_dO));
        } else {
            fa_bwd_gate_delta_do_amax_final_kernel<DD, false><<<B * H_q, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(O_r), reinterpret_cast<const __nv_bfloat16*>(sO_row),
                reinterpret_cast<const __nv_bfloat16*>(dO_bshd), nullptr, nullptr,
                B, H_q, S, S_pad, nullptr, nullptr,
                reinterpret_cast<float*>(Delta), reinterpret_cast<float*>(s_dO));
        }
        fa_bwd_quant_do_single_final_kernel<DD><<<g_do, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(do_for_quant), reinterpret_cast<const float*>(s_dO),
            B, H_q, S, S_pad, reinterpret_cast<uint8_t*>(dO_r));
        auto launch_dkdq = [&](auto doc_t) {
            constexpr bool HD = decltype(doc_t)::value;
            fa_fp8_doc_bwd_dkdv_final_kernel<DD, HD><<<g_dkdv, 128, smem_dkdv, stream>>>(
                reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r),
                reinterpret_cast<const uint8_t*>(V_r), reinterpret_cast<const uint8_t*>(dO_r),
                reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K),
                reinterpret_cast<const float*>(s_V), reinterpret_cast<const float*>(s_dO),
                reinterpret_cast<const float*>(M_lse), reinterpret_cast<const float*>(Delta),
                reinterpret_cast<const int32_t*>(doc_ids_opt),
                reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
                reinterpret_cast<__nv_bfloat16*>(dK_bshd), reinterpret_cast<__nv_bfloat16*>(dV_bshd),
                B, B_cos, S, S_pad, H_q, H_kv, rotary_dim, mscale, sm_scale);
            fa_fp8_doc_bwd_dq_final_kernel<DD, HD><<<g_dq, 128, smem_dq, stream>>>(
                reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r),
                reinterpret_cast<const uint8_t*>(V_r), reinterpret_cast<const uint8_t*>(dO_r),
                reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K),
                reinterpret_cast<const float*>(s_V), reinterpret_cast<const float*>(s_dO),
                reinterpret_cast<const float*>(M_lse), reinterpret_cast<const float*>(Delta),
                reinterpret_cast<const int32_t*>(doc_ids_opt),
                reinterpret_cast<const float*>(cos_tab), reinterpret_cast<const float*>(sin_tab),
                reinterpret_cast<__nv_bfloat16*>(dQ_bshd),
                B, B_cos, S, S_pad, H_q, H_kv, rotary_dim, mscale, sm_scale);
        };
        if (has_doc) launch_dkdq(std::true_type{});
        else         launch_dkdq(std::false_type{});
    };
    if (D == 64) run_d(std::integral_constant<int, 64>{});
    else         run_d(std::integral_constant<int, 128>{});
}

void launch_gdn_fwd_final(
    const void* qkv_raw, const void* conv_w, const void* ab_raw,
    const void* A_log, const void* dt_bias, const void* z_in, const void* out_norm_w,
    const void* doc_ids_opt,
    int B, int S, int S_pad, int Hk, int Hv, int N_chunks, int bv_size, float eps, int zero_centered, int need_save,
    void* Q_n, void* K_n, void* V_buf, void* q_inv_n, void* k_inv_n,
    void* qkv_fp8, void* qkv_sc,
    void* W_buf, void* U_raw_buf, void* A_intra_buf,
    void* G_seg_buf, void* beta_buf, void* exp_G_enter_buf, void* tail_decay_buf, void* chunk_decay_buf,
    void* Y_buf,
    void* S_hist_fp8_opt, void* S_hist_sc_opt, void* U_c_fp8_opt, void* U_c_sc_opt,
    void* out_bf16, void* y_fp8_opt, void* y_sc_opt, void* z_fp8_opt, void* z_sc_opt,
    cudaStream_t stream)
{
    if (B <= 0 || S <= 0) return;
    static bool smem_inited = false;
    if (!smem_inited) {
        cudaFuncSetAttribute(gdn_wy_prep_fwd_final_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_chunk_state_fwd_final_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_chunk_state_fwd_final_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_chunk_state_fwd_final_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        smem_inited = true;
    }

    // GDN-1A: BT=64 Sliding-Window Conv1d + SiLU + L2-norm
    dim3 g1(N_chunks, 2 * Hk + Hv, B);
    gdn_conv1d_silu_l2norm_fwd_final_kernel<<<g1, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw),
        reinterpret_cast<const __nv_bfloat16*>(conv_w),
        reinterpret_cast<const int32_t*>(doc_ids_opt),
        B, S, S_pad, Hk, Hv,
        reinterpret_cast<__nv_bfloat16*>(Q_n),
        reinterpret_cast<__nv_bfloat16*>(K_n),
        reinterpret_cast<__nv_bfloat16*>(V_buf),
        reinterpret_cast<float*>(q_inv_n),
        reinterpret_cast<float*>(k_inv_n),
        need_save ? reinterpret_cast<uint8_t*>(qkv_fp8) : nullptr,
        need_save ? reinterpret_cast<__nv_bfloat16*>(qkv_sc) : nullptr);

    // GDN-2: WY Prep (32 KB dynamic SMEM -> 2 CTAs/SM!)
    dim3 g2(N_chunks, B * Hv);
    gdn_wy_prep_fwd_final_kernel<<<g2, 128, 32768, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q_n),
        reinterpret_cast<const __nv_bfloat16*>(K_n),
        reinterpret_cast<const __nv_bfloat16*>(V_buf),
        reinterpret_cast<const __nv_bfloat16*>(ab_raw),
        reinterpret_cast<const __nv_bfloat16*>(A_log),
        reinterpret_cast<const __nv_bfloat16*>(dt_bias),
        reinterpret_cast<const int32_t*>(doc_ids_opt),
        B, S, S_pad, Hk, Hv, N_chunks,
        reinterpret_cast<__nv_bfloat16*>(W_buf),
        reinterpret_cast<__nv_bfloat16*>(U_raw_buf),
        reinterpret_cast<__nv_bfloat16*>(A_intra_buf),
        reinterpret_cast<float*>(G_seg_buf),
        reinterpret_cast<float*>(beta_buf),
        reinterpret_cast<float*>(exp_G_enter_buf),
        reinterpret_cast<float*>(tail_decay_buf),
        reinterpret_cast<float*>(chunk_decay_buf),
        nullptr);

    // GDN-3 (v40 Priority 7B): Adaptive BV in {64, 32, 16} Chunk State Recurrence!
    auto run_g3 = [&](auto bv_tag) {
        constexpr int BV_ = decltype(bv_tag)::value;
        constexpr size_t SMEM_G3 = (size_t)(128 * BV_ * 2 + 16384 + 64 * BV_ * 2 + 8192);
        dim3 g3(128 / BV_, B * Hv);
        gdn_chunk_state_fwd_final_kernel<BV_><<<g3, 128, SMEM_G3, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_n),
            reinterpret_cast<const __nv_bfloat16*>(K_n),
            reinterpret_cast<const __nv_bfloat16*>(W_buf),
            reinterpret_cast<const __nv_bfloat16*>(U_raw_buf),
            reinterpret_cast<const __nv_bfloat16*>(A_intra_buf),
            reinterpret_cast<const float*>(exp_G_enter_buf),
            reinterpret_cast<const float*>(tail_decay_buf),
            reinterpret_cast<const float*>(chunk_decay_buf),
            B, S, S_pad, Hk, Hv, N_chunks,
            reinterpret_cast<__nv_bfloat16*>(Y_buf),
            need_save ? reinterpret_cast<uint8_t*>(S_hist_fp8_opt) : nullptr,
            need_save ? reinterpret_cast<__nv_bfloat16*>(S_hist_sc_opt) : nullptr,
            need_save ? reinterpret_cast<uint8_t*>(U_c_fp8_opt) : nullptr,
            need_save ? reinterpret_cast<__nv_bfloat16*>(U_c_sc_opt) : nullptr);
    };
    if (bv_size == 16)      run_g3(std::integral_constant<int, 16>{});
    else if (bv_size == 32) run_g3(std::integral_constant<int, 32>{});
    else                    run_g3(std::integral_constant<int, 64>{});

    // GDN-4A: Fused OutNorm * SiLU(z)
    const int total_rows = B * S * Hv;
    const int g4 = (total_rows + 7) / 8;
    if (zero_centered) {
        gdn_outnorm_silu_gate_fwd_final_kernel<true><<<g4, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Y_buf),
            reinterpret_cast<const __nv_bfloat16*>(z_in),
            reinterpret_cast<const __nv_bfloat16*>(out_norm_w),
            total_rows, eps,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            need_save ? reinterpret_cast<uint8_t*>(y_fp8_opt) : nullptr,
            need_save ? reinterpret_cast<__nv_bfloat16*>(y_sc_opt) : nullptr,
            need_save ? reinterpret_cast<uint8_t*>(z_fp8_opt) : nullptr,
            need_save ? reinterpret_cast<__nv_bfloat16*>(z_sc_opt) : nullptr);
    } else {
        gdn_outnorm_silu_gate_fwd_final_kernel<false><<<g4, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Y_buf),
            reinterpret_cast<const __nv_bfloat16*>(z_in),
            reinterpret_cast<const __nv_bfloat16*>(out_norm_w),
            total_rows, eps,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            need_save ? reinterpret_cast<uint8_t*>(y_fp8_opt) : nullptr,
            need_save ? reinterpret_cast<__nv_bfloat16*>(y_sc_opt) : nullptr,
            need_save ? reinterpret_cast<uint8_t*>(z_fp8_opt) : nullptr,
            need_save ? reinterpret_cast<__nv_bfloat16*>(z_sc_opt) : nullptr);
    }
}

void launch_gdn_fwd_o_rht16_final(
    const void* qkv_raw, const void* conv_w, const void* ab_raw,
    const void* A_log, const void* dt_bias, const void* z_in, const void* out_norm_w,
    const void* doc_ids_opt,
    int B, int S, int S_pad, int Hk, int Hv, int N_chunks, int bv_size, float eps, int zero_centered,
    int mode, int need_save, uint32_t col_rng_key, const void* d_rng_step,
    void* d_zw_2,
    void* Q_n, void* K_n, void* V_buf, void* q_inv_n, void* k_inv_n,
    void* qkv_fp8, void* qkv_sc,
    void* W_buf, void* U_raw_buf, void* A_intra_buf,
    void* G_seg_buf, void* beta_buf, void* exp_G_enter_buf, void* tail_decay_buf, void* chunk_decay_buf,
    void* Y_buf,
    void* S_hist_fp8_opt, void* S_hist_sc_opt, void* U_c_fp8_opt, void* U_c_sc_opt,
    void* y_fp8_opt, void* y_sc_opt, void* z_fp8_opt, void* z_sc_opt,
    void* O_row_q, void* O_row_sf, void* o_row_sdec_out,
    void* O_col_q, void* O_col_sf, void* o_col_sdec_out,
    cudaStream_t stream)
{
    if (B <= 0 || S <= 0) return;
    static bool smem_inited_o = false;
    if (!smem_inited_o) {
        cudaFuncSetAttribute(gdn_wy_prep_fwd_final_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_chunk_state_fwd_final_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_chunk_state_fwd_final_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_chunk_state_fwd_final_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        smem_inited_o = true;
    }

    const int M = B * S;
    const int H = Hv * 128;
    const uint64_t z_elems = (uint64_t)M * (uint64_t)H;

    // Step 0: Scan L2-hot Z_in + norm_w[0..127] FIRST (before GDN-1..3 evicts Z_in from L2!)
    cudaMemsetAsync(d_zw_2, 0, 2 * sizeof(float), stream);
    int grid_z = (int)std::min<uint64_t>(((z_elems >> 3) + 255ULL) / 256ULL, 82ULL * 4ULL);
    if (grid_z < 1) grid_z = 1;
    if (zero_centered) {
        gdn_z_w_amax_final_kernel<true><<<grid_z, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(z_in),
            reinterpret_cast<const __nv_bfloat16*>(out_norm_w),
            z_elems, reinterpret_cast<float*>(d_zw_2));
    } else {
        gdn_z_w_amax_final_kernel<false><<<grid_z, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(z_in),
            reinterpret_cast<const __nv_bfloat16*>(out_norm_w),
            z_elems, reinterpret_cast<float*>(d_zw_2));
    }

    // GDN-1A: BT=64 Sliding-Window Conv1d + SiLU + L2-norm
    dim3 g1(N_chunks, 2 * Hk + Hv, B);
    gdn_conv1d_silu_l2norm_fwd_final_kernel<<<g1, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw),
        reinterpret_cast<const __nv_bfloat16*>(conv_w),
        reinterpret_cast<const int32_t*>(doc_ids_opt),
        B, S, S_pad, Hk, Hv,
        reinterpret_cast<__nv_bfloat16*>(Q_n),
        reinterpret_cast<__nv_bfloat16*>(K_n),
        reinterpret_cast<__nv_bfloat16*>(V_buf),
        reinterpret_cast<float*>(q_inv_n),
        reinterpret_cast<float*>(k_inv_n),
        need_save ? reinterpret_cast<uint8_t*>(qkv_fp8) : nullptr,
        need_save ? reinterpret_cast<__nv_bfloat16*>(qkv_sc) : nullptr);

    // GDN-2: WY Prep (32 KB dynamic SMEM -> 2 CTAs/SM!)
    dim3 g2(N_chunks, B * Hv);
    gdn_wy_prep_fwd_final_kernel<<<g2, 128, 32768, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q_n),
        reinterpret_cast<const __nv_bfloat16*>(K_n),
        reinterpret_cast<const __nv_bfloat16*>(V_buf),
        reinterpret_cast<const __nv_bfloat16*>(ab_raw),
        reinterpret_cast<const __nv_bfloat16*>(A_log),
        reinterpret_cast<const __nv_bfloat16*>(dt_bias),
        reinterpret_cast<const int32_t*>(doc_ids_opt),
        B, S, S_pad, Hk, Hv, N_chunks,
        reinterpret_cast<__nv_bfloat16*>(W_buf),
        reinterpret_cast<__nv_bfloat16*>(U_raw_buf),
        reinterpret_cast<__nv_bfloat16*>(A_intra_buf),
        reinterpret_cast<float*>(G_seg_buf),
        reinterpret_cast<float*>(beta_buf),
        reinterpret_cast<float*>(exp_G_enter_buf),
        reinterpret_cast<float*>(tail_decay_buf),
        reinterpret_cast<float*>(chunk_decay_buf),
        nullptr);

    // GDN-3 (v40 Priority 7B): Adaptive BV in {64, 32, 16} Chunk State Recurrence!
    auto run_g3o = [&](auto bv_tag) {
        constexpr int BV_ = decltype(bv_tag)::value;
        constexpr size_t SMEM_G3 = (size_t)(128 * BV_ * 2 + 16384 + 64 * BV_ * 2 + 8192);
        dim3 g3(128 / BV_, B * Hv);
        gdn_chunk_state_fwd_final_kernel<BV_><<<g3, 128, SMEM_G3, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_n),
            reinterpret_cast<const __nv_bfloat16*>(K_n),
            reinterpret_cast<const __nv_bfloat16*>(W_buf),
            reinterpret_cast<const __nv_bfloat16*>(U_raw_buf),
            reinterpret_cast<const __nv_bfloat16*>(A_intra_buf),
            reinterpret_cast<const float*>(exp_G_enter_buf),
            reinterpret_cast<const float*>(tail_decay_buf),
            reinterpret_cast<const float*>(chunk_decay_buf),
            B, S, S_pad, Hk, Hv, N_chunks,
            reinterpret_cast<__nv_bfloat16*>(Y_buf),
            need_save ? reinterpret_cast<uint8_t*>(S_hist_fp8_opt) : nullptr,
            need_save ? reinterpret_cast<__nv_bfloat16*>(S_hist_sc_opt) : nullptr,
            need_save ? reinterpret_cast<uint8_t*>(U_c_fp8_opt) : nullptr,
            need_save ? reinterpret_cast<__nv_bfloat16*>(U_c_sc_opt) : nullptr);
    };
    if (bv_size == 16)      run_g3o(std::integral_constant<int, 16>{});
    else if (bv_size == 32) run_g3o(std::integral_constant<int, 32>{});
    else                    run_g3o(std::integral_constant<int, 64>{});

    // GDN-4A Fused (v34): OutNorm * SiLU(z) -> o_proj Dual RHT-16 (ZERO out_bf!)
    const int d_sf_blks = (mode == 2) ? (H >> 4) : (H >> 5);
    const int R_pad_row = ((M + 127) / 128) * 128;
    const int C_pad_row = ((d_sf_blks + 3) / 4) * 4;
    if (R_pad_row != M || C_pad_row != d_sf_blks) {
        cudaMemsetAsync(O_row_sf, 0, (size_t)R_pad_row * (size_t)C_pad_row, stream);
    }
    const int m_sf_blks = M >> 4;
    const int R_pad_col = ((H + 127) / 128) * 128;
    const int C_pad_col = ((m_sf_blks + 3) / 4) * 4;
    if (need_save && mode == 2 && (R_pad_col != H || C_pad_col != m_sf_blks)) {
        cudaMemsetAsync(O_col_sf, 0, (size_t)R_pad_col * (size_t)C_pad_col, stream);
    }

    dim3 g4(Hv, M >> 6);
    auto dispatch_g4 = [&](auto zc_tag, auto mode_tag, auto ec_tag) {
        constexpr bool ZC = decltype(zc_tag)::value;
        constexpr int  MD = decltype(mode_tag)::value;
        constexpr bool EC = decltype(ec_tag)::value;
        gdn_outnorm_silu_rht16_final_kernel<ZC, MD, EC><<<g4, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Y_buf),
            reinterpret_cast<const __nv_bfloat16*>(z_in),
            reinterpret_cast<const __nv_bfloat16*>(out_norm_w),
            reinterpret_cast<const float*>(d_zw_2),
            M, Hv, eps, C_pad_row, C_pad_col,
            EC ? reinterpret_cast<uint8_t*>(y_fp8_opt) : nullptr,
            EC ? reinterpret_cast<__nv_bfloat16*>(y_sc_opt) : nullptr,
            EC ? reinterpret_cast<uint8_t*>(z_fp8_opt) : nullptr,
            EC ? reinterpret_cast<__nv_bfloat16*>(z_sc_opt) : nullptr,
            reinterpret_cast<uint8_t*>(O_row_q),
            reinterpret_cast<uint8_t*>(O_row_sf),
            reinterpret_cast<float*>(o_row_sdec_out),
            EC ? reinterpret_cast<uint8_t*>(O_col_q) : nullptr,
            EC ? reinterpret_cast<uint8_t*>(O_col_sf) : nullptr,
            EC ? reinterpret_cast<float*>(o_col_sdec_out) : nullptr,
            col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    };

    if (zero_centered) {
        if (mode == 2) {
            if (need_save) dispatch_g4(std::true_type{}, std::integral_constant<int, 2>{}, std::true_type{});
            else           dispatch_g4(std::true_type{}, std::integral_constant<int, 2>{}, std::false_type{});
        } else {
            if (need_save) dispatch_g4(std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
            else           dispatch_g4(std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
        }
    } else {
        if (mode == 2) {
            if (need_save) dispatch_g4(std::false_type{}, std::integral_constant<int, 2>{}, std::true_type{});
            else           dispatch_g4(std::false_type{}, std::integral_constant<int, 2>{}, std::false_type{});
        } else {
            if (need_save) dispatch_g4(std::false_type{}, std::integral_constant<int, 1>{}, std::true_type{});
            else           dispatch_g4(std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{});
        }
    }
}

void launch_gdn_bwd_final(
    const void* d_out,
    const void* y_fp8, const void* y_sc, const void* z_fp8, const void* z_sc, const void* out_norm_w,
    const void* Q_n, const void* K_n, const void* V_buf,
    const void* q_inv_n, const void* k_inv_n, const void* qkv_fp8, const void* qkv_sc, const void* conv_w,
    void* W_buf, void* U_raw_buf, void* A_intra_buf,
    void* G_seg_buf, void* beta_buf,
    void* exp_G_enter_buf, void* tail_decay_buf, void* chunk_decay_buf,
    const void* S_hist_fp8_buf, const void* S_hist_sc_buf,
    const void* U_c_fp8_buf, const void* U_c_sc_buf,
    const void* ab_raw, const void* A_log, const void* dt_bias, const void* doc_ids_opt,
    int B, int S, int S_pad, int Hk, int Hv, int N_chunks, int bv_size, int c_seg, float eps, int zero_centered,
    void* dS_carry_opt,
    void* dY_buf, void* dZ_out, void* dw_norm_part, void* d_out_norm_w,
    void* dU_raw_buf, void* dA_part, void* dW_part, void* dQs_part, void* dKt_part, void* d_cd_part,
    void* dQ_hv_buf, void* dK_hv_buf, void* dQ_n_buf, void* dK_n_buf, void* dV_buf,
    void* d_ab_out, void* dA_log_part, void* ddt_part, void* d_A_log_out, void* d_dt_bias_out,
    void* T_bf_buf, void* d_qkv_raw_out, void* dw_conv_part, void* d_conv_w_out,
    cudaStream_t stream)
{
    if (B <= 0 || S <= 0) return;
    static bool smem_bwd_inited = false;
    if (!smem_bwd_inited) {
        cudaFuncSetAttribute(gdn_wy_prep_fwd_final_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_chunk_state_bwd_final_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_chunk_state_bwd_final_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_chunk_state_bwd_final_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_wy_bwd_final_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_wy_bwd_final_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(gdn_wy_bwd_final_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        smem_bwd_inited = true;
    }

    // Recompute ephemeral W_buf, U_raw_buf, A_intra, T_bf_buf, exp_Ge, tail_d, chunk_d (32 KB SMEM -> 2 CTAs/SM!)
    dim3 g2(N_chunks, B * Hv);
    gdn_wy_prep_fwd_final_kernel<<<g2, 128, 32768, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q_n),
        reinterpret_cast<const __nv_bfloat16*>(K_n),
        reinterpret_cast<const __nv_bfloat16*>(V_buf),
        reinterpret_cast<const __nv_bfloat16*>(ab_raw),
        reinterpret_cast<const __nv_bfloat16*>(A_log),
        reinterpret_cast<const __nv_bfloat16*>(dt_bias),
        reinterpret_cast<const int32_t*>(doc_ids_opt),
        B, S, S_pad, Hk, Hv, N_chunks,
        reinterpret_cast<__nv_bfloat16*>(W_buf),
        reinterpret_cast<__nv_bfloat16*>(U_raw_buf),
        reinterpret_cast<__nv_bfloat16*>(A_intra_buf),
        reinterpret_cast<float*>(G_seg_buf),
        reinterpret_cast<float*>(beta_buf),
        reinterpret_cast<float*>(exp_G_enter_buf),
        reinterpret_cast<float*>(tail_decay_buf),
        reinterpret_cast<float*>(chunk_decay_buf),
        reinterpret_cast<__nv_bfloat16*>(T_bf_buf));

    // GDN-4B: OutNorm * SiLU(z) Backward
    const int total_rows = B * S * Hv;
    int g4 = std::min((total_rows + 7) / 8, 82 * 4);
    if (g4 < 1) g4 = 1;
    if (zero_centered) {
        gdn_outnorm_silu_gate_bwd_final_kernel<true><<<g4, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_out),
            reinterpret_cast<const uint8_t*>(y_fp8), reinterpret_cast<const __nv_bfloat16*>(y_sc),
            reinterpret_cast<const uint8_t*>(z_fp8), reinterpret_cast<const __nv_bfloat16*>(z_sc),
            reinterpret_cast<const __nv_bfloat16*>(out_norm_w), total_rows, eps,
            reinterpret_cast<__nv_bfloat16*>(dY_buf), reinterpret_cast<__nv_bfloat16*>(dZ_out),
            reinterpret_cast<float*>(dw_norm_part));
    } else {
        gdn_outnorm_silu_gate_bwd_final_kernel<false><<<g4, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_out),
            reinterpret_cast<const uint8_t*>(y_fp8), reinterpret_cast<const __nv_bfloat16*>(y_sc),
            reinterpret_cast<const uint8_t*>(z_fp8), reinterpret_cast<const __nv_bfloat16*>(z_sc),
            reinterpret_cast<const __nv_bfloat16*>(out_norm_w), total_rows, eps,
            reinterpret_cast<__nv_bfloat16*>(dY_buf), reinterpret_cast<__nv_bfloat16*>(dZ_out),
            reinterpret_cast<float*>(dw_norm_part));
    }
    reduce_rmsnorm_dw_det_final_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const float*>(dw_norm_part), nullptr,
        reinterpret_cast<__nv_bfloat16*>(d_out_norm_w), g4, 128);

    // GDN-5A + GDN-5B (v40 Priority 7B): Adaptive BV in {64, 32, 16} + Segmented L2-Resident Backward!
    const int n_rep = Hv / Hk;
    void* dq_target = (n_rep == 1) ? dQ_n_buf : dQ_hv_buf;
    void* dk_target = (n_rep == 1) ? dK_n_buf : dK_hv_buf;
    const int seg_step = (c_seg > 0 && c_seg < N_chunks) ? c_seg : N_chunks;

    auto run_g5_seg = [&](auto bv_tag) {
        constexpr int BV_  = decltype(bv_tag)::value;
        constexpr int NBV_ = 128 / BV_;
        constexpr size_t SMEM_G5A = (size_t)(128 * BV_ * 2 + 16384 + 8192 + 64 * BV_ * 2);
        dim3 g5a(NBV_, B * Hv);
        for (int c_end = N_chunks; c_end > 0; c_end -= seg_step) {
            const int c_start = std::max(0, c_end - seg_step);
            const int c_len   = c_end - c_start;
            gdn_chunk_state_bwd_final_kernel<BV_><<<g5a, 128, SMEM_G5A, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dY_buf),
                reinterpret_cast<const __nv_bfloat16*>(Q_n),
                reinterpret_cast<const __nv_bfloat16*>(K_n),
                reinterpret_cast<const __nv_bfloat16*>(W_buf),
                reinterpret_cast<const __nv_bfloat16*>(A_intra_buf),
                reinterpret_cast<const uint8_t*>(S_hist_fp8_buf),
                reinterpret_cast<const __nv_bfloat16*>(S_hist_sc_buf),
                reinterpret_cast<const uint8_t*>(U_c_fp8_buf),
                reinterpret_cast<const __nv_bfloat16*>(U_c_sc_buf),
                reinterpret_cast<const float*>(exp_G_enter_buf),
                reinterpret_cast<const float*>(tail_decay_buf),
                reinterpret_cast<const float*>(chunk_decay_buf),
                B, S, S_pad, Hk, Hv, N_chunks, c_start, c_len,
                (seg_step < N_chunks) ? reinterpret_cast<float*>(dS_carry_opt) : nullptr,
                reinterpret_cast<__nv_bfloat16*>(dU_raw_buf),
                reinterpret_cast<__nv_bfloat16*>(dA_part),
                reinterpret_cast<__nv_bfloat16*>(dW_part),
                reinterpret_cast<__nv_bfloat16*>(dQs_part),
                reinterpret_cast<__nv_bfloat16*>(dKt_part),
                reinterpret_cast<float*>(d_cd_part));

            dim3 g5b(c_len, B * Hv);
            gdn_wy_bwd_final_kernel<NBV_><<<g5b, 128, 40960, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_n),
                reinterpret_cast<const __nv_bfloat16*>(K_n),
                reinterpret_cast<const __nv_bfloat16*>(V_buf),
                reinterpret_cast<const __nv_bfloat16*>(W_buf),
                reinterpret_cast<const __nv_bfloat16*>(U_raw_buf),
                reinterpret_cast<const __nv_bfloat16*>(A_intra_buf),
                reinterpret_cast<const __nv_bfloat16*>(T_bf_buf),
                reinterpret_cast<const __nv_bfloat16*>(ab_raw),
                reinterpret_cast<const __nv_bfloat16*>(A_log),
                reinterpret_cast<const __nv_bfloat16*>(dt_bias),
                reinterpret_cast<const int32_t*>(doc_ids_opt),
                reinterpret_cast<const __nv_bfloat16*>(dU_raw_buf),
                reinterpret_cast<const __nv_bfloat16*>(dA_part),
                reinterpret_cast<const __nv_bfloat16*>(dW_part),
                reinterpret_cast<const __nv_bfloat16*>(dQs_part),
                reinterpret_cast<const __nv_bfloat16*>(dKt_part),
                reinterpret_cast<const float*>(d_cd_part),
                B, S, S_pad, Hk, Hv, N_chunks, c_start, c_len,
                reinterpret_cast<__nv_bfloat16*>(dq_target),
                reinterpret_cast<__nv_bfloat16*>(dk_target),
                reinterpret_cast<__nv_bfloat16*>(dV_buf),
                reinterpret_cast<__nv_bfloat16*>(d_ab_out),
                reinterpret_cast<float*>(dA_log_part),
                reinterpret_cast<float*>(ddt_part));
        }
    };
    if (bv_size == 16)      run_g5_seg(std::integral_constant<int, 16>{});
    else if (bv_size == 32) run_g5_seg(std::integral_constant<int, 32>{});
    else                    run_g5_seg(std::integral_constant<int, 64>{});

    // Deterministic reductions for Hv -> Hk and A_log / dt_bias
    if (n_rep > 1) {
        int64_t total_vec = (int64_t)B * (int64_t)Hk * (int64_t)S_pad * 64LL;
        int gr = (int)std::min<int64_t>((total_vec + 255LL) / 256LL, 82LL * 32LL);
        gdn_reduce_gk_heads_final_kernel<<<gr, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dQ_hv_buf),
            reinterpret_cast<const __nv_bfloat16*>(dK_hv_buf),
            reinterpret_cast<__nv_bfloat16*>(dQ_n_buf),
            reinterpret_cast<__nv_bfloat16*>(dK_n_buf),
            B, Hk, n_rep, S_pad);
    }
    gdn_reduce_ab_params_final_kernel<<<Hv, 256, 0, stream>>>(
        reinterpret_cast<const float*>(dA_log_part),
        reinterpret_cast<const float*>(ddt_part),
        reinterpret_cast<__nv_bfloat16*>(d_A_log_out),
        reinterpret_cast<__nv_bfloat16*>(d_dt_bias_out),
        B, Hv, N_chunks);

    // GDN-1B (v32 Opt 32A): Fused BT=64 Reverse Sliding-Window L2-Norm + SiLU + Conv1d Bwd (0 du_buf!)
    const int n_h = 2 * Hk + Hv;
    const int n_tiles = (S + 63) / 64;
    dim3 g1b(n_tiles, n_h, B);
    gdn_l2norm_silu_conv1d_bwd_final_kernel<<<g1b, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dQ_n_buf),
        reinterpret_cast<const __nv_bfloat16*>(dK_n_buf),
        reinterpret_cast<const __nv_bfloat16*>(dV_buf),
        reinterpret_cast<const __nv_bfloat16*>(Q_n),
        reinterpret_cast<const __nv_bfloat16*>(K_n),
        reinterpret_cast<const float*>(q_inv_n),
        reinterpret_cast<const float*>(k_inv_n),
        reinterpret_cast<const uint8_t*>(qkv_fp8),
        reinterpret_cast<const __nv_bfloat16*>(qkv_sc),
        reinterpret_cast<const __nv_bfloat16*>(conv_w),
        reinterpret_cast<const int32_t*>(doc_ids_opt),
        B, S, S_pad, Hk, Hv, n_tiles,
        reinterpret_cast<__nv_bfloat16*>(d_qkv_raw_out),
        reinterpret_cast<float*>(dw_conv_part));

    const int C_tot = n_h * 128;
    int gr_c = (int)std::min<int64_t>(((int64_t)C_tot * 4LL + 255LL) / 256LL, 82LL * 32LL);
    gdn_reduce_conv_dw_final_kernel<<<gr_c, 256, 0, stream>>>(
        reinterpret_cast<const float*>(dw_conv_part),
        reinterpret_cast<__nv_bfloat16*>(d_conv_w_out),
        B * n_tiles, C_tot);
}

// =============================================================================
// NEW v29 PrecondQMCMuonHybrid Launchers
// =============================================================================

void launch_muon_momentum_pack_final(
    const void* d_descs, int K, int R, int C, int transposed,
    const void* d_hp, const void* d_clip_s, float beta,
    void* X_buf, void* norm_sq_part, int n_parts, void* inv_norm_buf,
    cudaStream_t stream)
{
    if (K <= 0 || R <= 0 || C <= 0) return;
    if (!transposed) {
        dim3 grid(n_parts, K);
        mt_muon_momentum_pack_notrans_final_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const MuonMatDescFINAL*>(d_descs),
            K, R, C, n_parts,
            reinterpret_cast<const OptHParamsFINAL*>(d_hp),
            reinterpret_cast<const float*>(d_clip_s),
            beta,
            reinterpret_cast<__nv_bfloat16*>(X_buf),
            reinterpret_cast<float*>(norm_sq_part));
    } else {
        const int nt_r = (R + 63) >> 6;
        const int nt_c = C >> 6;
        dim3 grid(nt_c, nt_r, K);
        mt_muon_momentum_pack_trans_final_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const MuonMatDescFINAL*>(d_descs),
            K, R, C, nt_r, nt_c,
            reinterpret_cast<const OptHParamsFINAL*>(d_hp),
            reinterpret_cast<const float*>(d_clip_s),
            beta,
            reinterpret_cast<__nv_bfloat16*>(X_buf),
            reinterpret_cast<float*>(norm_sq_part));
    }
    mt_muon_norm_reduce_final_kernel<<<K, 256, 0, stream>>>(
        reinterpret_cast<const float*>(norm_sq_part), K, n_parts,
        reinterpret_cast<float*>(inv_norm_buf));

    const size_t mat_elems = (size_t)R * (size_t)C;
    const size_t n_vec8 = mat_elems >> 3;
    int gx = (int)std::min<size_t>(std::max<size_t>(1ULL, (n_vec8 + 255ULL) >> 8), 256ULL);
    dim3 g_sc(gx, K);
    mt_muon_scale_x_final_kernel<<<g_sc, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(X_buf),
        reinterpret_cast<const float*>(inv_norm_buf),
        K, mat_elems);
}

struct Bf16BatchGemmLtKeyFINAL {
    int M, N, K, batch, opA, opB, has_beta;
    bool operator==(const Bf16BatchGemmLtKeyFINAL& o) const {
        return M == o.M && N == o.N && K == o.K && batch == o.batch
            && opA == o.opA && opB == o.opB && has_beta == o.has_beta;
    }
};

struct Bf16BatchGemmLtKeyHashFINAL {
    size_t operator()(const Bf16BatchGemmLtKeyFINAL& k) const {
        size_t h = (size_t)k.M * 2654435761ULL;
        h ^= (size_t)k.N * 2246822519ULL + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.K * 3266489917ULL + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.batch * 668265263ULL + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (size_t)((k.opA << 2) | (k.opB << 1) | k.has_beta) * 374761393ULL;
        return h;
    }
};

struct Bf16BatchGemmLtPlanFINAL {
    cublasLtMatmulDesc_t desc   = nullptr;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layD = nullptr;
    cublasLtMatmulAlgo_t algo;
    bool has_algo = false;
    bool valid    = false;
};

static std::unordered_map<Bf16BatchGemmLtKeyFINAL, Bf16BatchGemmLtPlanFINAL, Bf16BatchGemmLtKeyHashFINAL> g_bf16_ns5_lt_cache_final;
static std::unordered_map<Bf16BatchGemmLtKeyFINAL, Bf16BatchGemmLtPlanFINAL, Bf16BatchGemmLtKeyHashFINAL> g_fp8_ns5_lt_cache_final;

static cublasStatus_t run_fp8_tw_batch_gemm_lt_final(
    int M, int N, int K_dim, int batch,
    float alpha, const void* A_fp8, int64_t strideA, const float* d_scale_A,
    const void* B_fp8, int64_t strideB, const float* d_scale_B,
    float beta, const void* C_bf16, void* D_bf16, int64_t strideD,
    void* workspace, size_t workspace_bytes, cudaStream_t stream)
{
    std::lock_guard<std::mutex> lk(g_lt13_final.mu);
    g_lt13_final.init_once();
    const int has_beta = (beta != 0.0f) ? 1 : 0;
    Bf16BatchGemmLtKeyFINAL key{M, N, K_dim, batch, (int)CUBLAS_OP_T, (int)CUBLAS_OP_N, has_beta};
    auto it = g_fp8_ns5_lt_cache_final.find(key);
    if (it == g_fp8_ns5_lt_cache_final.end() || !it->second.valid) {
        Bf16BatchGemmLtPlanFINAL plan;
        g_lt13_final.pDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        int32_t ptrMode = (int32_t)CUBLASLT_POINTER_MODE_HOST;
        int8_t fastAccum = 1;
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptrMode, sizeof(ptrMode));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fastAccum, sizeof(fastAccum));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_A, sizeof(d_scale_A));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_B, sizeof(d_scale_B));

        g_lt13_final.pLayoutCreate(&plan.layA, CUDA_R_8F_E4M3, (uint64_t)K_dim, (uint64_t)M, (int64_t)K_dim);
        g_lt13_final.pLayoutCreate(&plan.layB, CUDA_R_8F_E4M3, (uint64_t)K_dim, (uint64_t)N, (int64_t)K_dim);
        g_lt13_final.pLayoutCreate(&plan.layD, CUDA_R_16BF,    (uint64_t)M,     (uint64_t)N, (int64_t)M);

        int32_t bcnt = batch;
        if (batch > 1) {
            g_lt13_final.pLayoutSetAttr(plan.layA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt));
            g_lt13_final.pLayoutSetAttr(plan.layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof(strideA));
            g_lt13_final.pLayoutSetAttr(plan.layB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt));
            g_lt13_final.pLayoutSetAttr(plan.layB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB, sizeof(strideB));
            g_lt13_final.pLayoutSetAttr(plan.layD, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt));
            g_lt13_final.pLayoutSetAttr(plan.layD, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideD, sizeof(strideD));
        }

        cublasLtMatmulPreference_t pref;
        g_lt13_final.pPrefCreate(&pref);
        g_lt13_final.pPrefSetAttr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));
        cublasLtMatmulHeuristicResult_t results[32];
        int nres = 0;
        cublasStatus_t st_h = g_lt13_final.pGetHeuristic(
            g_lt13_final.lt, plan.desc, plan.layA, plan.layB, plan.layD, plan.layD,
            pref, 32, results, &nres);
        g_lt13_final.pPrefDestroy(pref);

        if (st_h == CUBLAS_STATUS_SUCCESS && nres > 0) {
            int best_idx = 0;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(stream, &cap_st);
            const bool capturing = (cap_st != cudaStreamCaptureStatusNone);
            const int64_t work_ops = (int64_t)M * (int64_t)N * (int64_t)K_dim * (int64_t)batch;
            const bool do_tune = (!capturing) && (work_ops >= 64000000LL) && (getenv("SM120_NO_AUTOTUNE") == nullptr)
                                 && (nres > 1) && (!has_beta || D_bf16 != C_bf16);
            if (do_tune) {
                for (int cw = 0; cw < 2; ++cw) {
                    g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, A_fp8, plan.layA, B_fp8, plan.layB, &beta,
                                       C_bf16, plan.layD, D_bf16, plan.layD, &results[0].algo,
                                       workspace, workspace_bytes, stream);
                }
                cudaStreamSynchronize(stream);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                float best_ms = 1e9f;
                int lim = std::min(nres, 10);
                for (int i = 0; i < lim; ++i) {
                    if (results[i].workspaceSize > workspace_bytes) continue;
                    cublasStatus_t r = g_lt13_final.pMatmul(
                        g_lt13_final.lt, plan.desc, &alpha, A_fp8, plan.layA, B_fp8, plan.layB, &beta,
                        C_bf16, plan.layD, D_bf16, plan.layD, &results[i].algo,
                        workspace, workspace_bytes, stream);
                    if (r != CUBLAS_STATUS_SUCCESS) continue;
                    cudaStreamSynchronize(stream);
                    for (int w = 0; w < 2; ++w) {
                        g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, A_fp8, plan.layA, B_fp8, plan.layB, &beta,
                                           C_bf16, plan.layD, D_bf16, plan.layD, &results[i].algo,
                                           workspace, workspace_bytes, stream);
                    }
                    cudaEventRecord(e0, stream);
                    for (int it_t = 0; it_t < 6; ++it_t) {
                        g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, A_fp8, plan.layA, B_fp8, plan.layB, &beta,
                                           C_bf16, plan.layD, D_bf16, plan.layD, &results[i].algo,
                                           workspace, workspace_bytes, stream);
                    }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 1e9f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (ms < best_ms) { best_ms = ms; best_idx = i; }
                }
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            plan.algo = results[best_idx].algo;
            plan.has_algo = true;
        }
        plan.valid = true;
        it = g_fp8_ns5_lt_cache_final.emplace(key, plan).first;
    }

    Bf16BatchGemmLtPlanFINAL& plan = it->second;
    g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_A, sizeof(d_scale_A));
    g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_B, sizeof(d_scale_B));
    return g_lt13_final.pMatmul(
        g_lt13_final.lt, plan.desc, &alpha,
        A_fp8, plan.layA, B_fp8, plan.layB,
        &beta, C_bf16, plan.layD, D_bf16, plan.layD,
        plan.has_algo ? &plan.algo : nullptr,
        workspace, workspace_bytes, stream);
}

static void launch_muon_amax_scale_final(
    const void* src_bf16, size_t total_elems,
    float* d_part_amax, float* d_scale, float* d_inv_scale, cudaStream_t stream)
{
    const size_t n_vec8 = total_elems >> 3;
    const int n_parts = (int)std::min<size_t>(std::max<size_t>(1ULL, (n_vec8 + 255ULL) >> 8), 128ULL);
    muon_bf16_amax_part_final_kernel<<<n_parts, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), total_elems, d_part_amax);
    muon_bf16_amax_final_final_kernel<<<1, 128, 0, stream>>>(d_part_amax, n_parts, d_scale, d_inv_scale);
}

static cublasStatus_t run_bf16_batch_gemm_lt_final(
    int M, int N, int K_dim, int batch,
    cublasOperation_t opA, cublasOperation_t opB,
    float alpha, const void* A_ptr, int64_t strideA,
    const void* B_ptr, int64_t strideB,
    float beta, const void* C_ptr, void* D_ptr, int64_t strideD,
    void* workspace, size_t workspace_bytes, cudaStream_t stream)
{
    std::lock_guard<std::mutex> lk(g_lt13_final.mu);
    g_lt13_final.init_once();
    const int has_beta = (beta != 0.0f) ? 1 : 0;
    Bf16BatchGemmLtKeyFINAL key{M, N, K_dim, batch, (int)opA, (int)opB, has_beta};
    auto it = g_bf16_ns5_lt_cache_final.find(key);
    if (it == g_bf16_ns5_lt_cache_final.end() || !it->second.valid) {
        Bf16BatchGemmLtPlanFINAL plan;
        g_lt13_final.pDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        int32_t ptrMode = (int32_t)CUBLASLT_POINTER_MODE_HOST;
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        g_lt13_final.pDescSetAttr(plan.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptrMode, sizeof(ptrMode));

        const uint64_t a_rows = (opA == CUBLAS_OP_N) ? (uint64_t)M : (uint64_t)K_dim;
        const uint64_t a_cols = (opA == CUBLAS_OP_N) ? (uint64_t)K_dim : (uint64_t)M;
        const uint64_t b_rows = (opB == CUBLAS_OP_N) ? (uint64_t)K_dim : (uint64_t)N;
        const uint64_t b_cols = (opB == CUBLAS_OP_N) ? (uint64_t)N : (uint64_t)K_dim;

        g_lt13_final.pLayoutCreate(&plan.layA, CUDA_R_16BF, a_rows, a_cols, (int64_t)a_rows);
        g_lt13_final.pLayoutCreate(&plan.layB, CUDA_R_16BF, b_rows, b_cols, (int64_t)b_rows);
        g_lt13_final.pLayoutCreate(&plan.layD, CUDA_R_16BF, (uint64_t)M, (uint64_t)N, (int64_t)M);

        int32_t bcnt = batch;
        if (batch > 1) {
            g_lt13_final.pLayoutSetAttr(plan.layA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt));
            g_lt13_final.pLayoutSetAttr(plan.layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof(strideA));
            g_lt13_final.pLayoutSetAttr(plan.layB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt));
            g_lt13_final.pLayoutSetAttr(plan.layB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB, sizeof(strideB));
            g_lt13_final.pLayoutSetAttr(plan.layD, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bcnt, sizeof(bcnt));
            g_lt13_final.pLayoutSetAttr(plan.layD, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideD, sizeof(strideD));
        }

        cublasLtMatmulPreference_t pref;
        g_lt13_final.pPrefCreate(&pref);
        g_lt13_final.pPrefSetAttr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));
        cublasLtMatmulHeuristicResult_t results[32];
        int nres = 0;
        cublasStatus_t st_h = g_lt13_final.pGetHeuristic(
            g_lt13_final.lt, plan.desc, plan.layA, plan.layB, plan.layD, plan.layD,
            pref, 32, results, &nres);
        g_lt13_final.pPrefDestroy(pref);

        if (st_h == CUBLAS_STATUS_SUCCESS && nres > 0) {
            int best_idx = 0;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(stream, &cap_st);
            const bool capturing = (cap_st != cudaStreamCaptureStatusNone);
            const int64_t work_ops = (int64_t)M * (int64_t)N * (int64_t)K_dim * (int64_t)batch;
            const bool do_tune = (!capturing) && (work_ops >= 64000000LL) && (getenv("SM120_NO_AUTOTUNE") == nullptr)
                                 && (nres > 1) && (D_ptr != A_ptr) && (D_ptr != B_ptr) && (!has_beta || D_ptr != C_ptr);
            if (do_tune) {
                for (int cw = 0; cw < 2; ++cw) {
                    g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, A_ptr, plan.layA, B_ptr, plan.layB, &beta,
                                       C_ptr, plan.layD, D_ptr, plan.layD, &results[0].algo,
                                       workspace, workspace_bytes, stream);
                }
                cudaStreamSynchronize(stream);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                float best_ms = 1e9f;
                int lim = std::min(nres, 10);
                for (int i = 0; i < lim; ++i) {
                    if (results[i].workspaceSize > workspace_bytes) continue;
                    cublasStatus_t r = g_lt13_final.pMatmul(
                        g_lt13_final.lt, plan.desc, &alpha, A_ptr, plan.layA, B_ptr, plan.layB, &beta,
                        C_ptr, plan.layD, D_ptr, plan.layD, &results[i].algo,
                        workspace, workspace_bytes, stream);
                    if (r != CUBLAS_STATUS_SUCCESS) continue;
                    cudaStreamSynchronize(stream);
                    for (int w = 0; w < 2; ++w) {
                        g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, A_ptr, plan.layA, B_ptr, plan.layB, &beta,
                                           C_ptr, plan.layD, D_ptr, plan.layD, &results[i].algo,
                                           workspace, workspace_bytes, stream);
                    }
                    cudaEventRecord(e0, stream);
                    for (int it_t = 0; it_t < 6; ++it_t) {
                        g_lt13_final.pMatmul(g_lt13_final.lt, plan.desc, &alpha, A_ptr, plan.layA, B_ptr, plan.layB, &beta,
                                           C_ptr, plan.layD, D_ptr, plan.layD, &results[i].algo,
                                           workspace, workspace_bytes, stream);
                    }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 1e9f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (ms < best_ms) { best_ms = ms; best_idx = i; }
                }
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            plan.algo = results[best_idx].algo;
            plan.has_algo = true;
        }
        plan.valid = true;
        it = g_bf16_ns5_lt_cache_final.emplace(key, plan).first;
    }

    const Bf16BatchGemmLtPlanFINAL& plan = it->second;
    return g_lt13_final.pMatmul(
        g_lt13_final.lt, plan.desc, &alpha,
        A_ptr, plan.layA, B_ptr, plan.layB,
        &beta, C_ptr, plan.layD, D_ptr, plan.layD,
        plan.has_algo ? &plan.algo : nullptr,
        workspace, workspace_bytes, stream);
}

static inline int symm_ns_choose_tile_final(int K, int m) {
    static const int env_tile = []() {
        const char* e = std::getenv("SM120_FINAL_SYMM_TILE");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    if (env_tile == 64 && (m % 64) == 0) return 64;
    if (env_tile == 128 && (m % 128) == 0) return 128;
    // Empirical sm_120a winner: TILE=64 beats TILE=128 on every Forge3D Muon shape (415-428T FP8, 222-237T BF16!)
    return ((m % 64) == 0) ? 64 : 0;
}

int launch_symm_xxt_fp8_final(
    const void* X_fp8, const void* d_scale,
    float alpha, float beta, const void* C_opt, void* D_bf16,
    void* d_part_amax_opt, int K, int m, int k_dim, int tile_req, cudaStream_t stream)
{
    if (K <= 0 || m <= 0 || k_dim <= 0 || (k_dim & 63) != 0) return 0;
    int tile = (tile_req == 64 || tile_req == 128) ? tile_req : symm_ns_choose_tile_final(K, m);
    if (tile == 128 && (m % 128) != 0) tile = ((m % 64) == 0) ? 64 : 0;
    if (tile != 64 && tile != 128) return 0;
    const int T = m / tile;
    const int num_tri = (T * (T + 1)) >> 1;
    const int total_ctas = K * num_tri;
    const bool has_beta  = (C_opt != nullptr) && (beta != 0.0f);
    const bool emit_amax = (d_part_amax_opt != nullptr);
    const bool use_k128  = (tile == 64) && ((k_dim & 127) == 0) && (total_ctas > 328);
    dim3 grid(num_tri, K);
    const auto* Xp = reinterpret_cast<const uint8_t*>(X_fp8);
    const auto* Sp = reinterpret_cast<const float*>(d_scale);
    const auto* Cp = reinterpret_cast<const __nv_bfloat16*>(C_opt);
    auto* Dp       = reinterpret_cast<__nv_bfloat16*>(D_bf16);
    auto* Ap       = reinterpret_cast<float*>(d_part_amax_opt);
    if (tile == 128) {
        if (!has_beta && emit_amax)       symm_xxt_final_kernel<128, 2, 1, true, false, true> <<<grid, 256, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
        else if (has_beta && emit_amax)   symm_xxt_final_kernel<128, 2, 1, true, true,  true> <<<grid, 256, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
        else if (!has_beta && !emit_amax) symm_xxt_final_kernel<128, 2, 1, true, false, false><<<grid, 256, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
        else                              symm_xxt_final_kernel<128, 2, 1, true, true,  false><<<grid, 256, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
    } else if (use_k128) {
        if (!has_beta && emit_amax)       symm_xxt_final_kernel<64,  2, 2, true, false, true> <<<grid, 128, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
        else if (has_beta && emit_amax)   symm_xxt_final_kernel<64,  2, 2, true, true,  true> <<<grid, 128, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
        else if (!has_beta && !emit_amax) symm_xxt_final_kernel<64,  2, 2, true, false, false><<<grid, 128, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
        else                              symm_xxt_final_kernel<64,  2, 2, true, true,  false><<<grid, 128, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
    } else {
        if (!has_beta && emit_amax)       symm_xxt_final_kernel<64,  3, 1, true, false, true> <<<grid, 128, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
        else if (has_beta && emit_amax)   symm_xxt_final_kernel<64,  3, 1, true, true,  true> <<<grid, 128, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
        else if (!has_beta && !emit_amax) symm_xxt_final_kernel<64,  3, 1, true, false, false><<<grid, 128, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
        else                              symm_xxt_final_kernel<64,  3, 1, true, true,  false><<<grid, 128, 0, stream>>>(Xp, Sp, alpha, beta, Cp, Dp, Ap, m, k_dim);
    }
    return total_ctas;
}

int launch_symm_xxt_bf16_final(
    const void* X_bf16, float alpha, float beta,
    const void* C_opt, void* D_bf16,
    int K, int m, int k_dim, int tile_req, cudaStream_t stream)
{
    if (K <= 0 || m <= 0 || k_dim <= 0 || (k_dim & 31) != 0) return 0;
    int tile = (tile_req == 64 || tile_req == 128) ? tile_req : symm_ns_choose_tile_final(K, m);
    if (tile == 128 && (m % 128) != 0) tile = ((m % 64) == 0) ? 64 : 0;
    if (tile != 64 && tile != 128) return 0;
    const int T = m / tile;
    const int num_tri = (T * (T + 1)) >> 1;
    const int total_ctas = K * num_tri;
    const int k_bytes = k_dim << 1;
    const bool has_beta = (C_opt != nullptr) && (beta != 0.0f);
    const bool use_k64  = (tile == 64) && ((k_bytes & 127) == 0) && (total_ctas > 328);
    dim3 grid(num_tri, K);
    const auto* Xp = reinterpret_cast<const uint8_t*>(X_bf16);
    const auto* Cp = reinterpret_cast<const __nv_bfloat16*>(C_opt);
    auto* Dp       = reinterpret_cast<__nv_bfloat16*>(D_bf16);
    if (tile == 128) {
        if (!has_beta) symm_xxt_final_kernel<128, 2, 1, false, false, false><<<grid, 256, 0, stream>>>(Xp, nullptr, alpha, beta, Cp, Dp, nullptr, m, k_bytes);
        else           symm_xxt_final_kernel<128, 2, 1, false, true,  false><<<grid, 256, 0, stream>>>(Xp, nullptr, alpha, beta, Cp, Dp, nullptr, m, k_bytes);
    } else if (use_k64) {
        if (!has_beta) symm_xxt_final_kernel<64,  2, 2, false, false, false><<<grid, 128, 0, stream>>>(Xp, nullptr, alpha, beta, Cp, Dp, nullptr, m, k_bytes);
        else           symm_xxt_final_kernel<64,  2, 2, false, true,  false><<<grid, 128, 0, stream>>>(Xp, nullptr, alpha, beta, Cp, Dp, nullptr, m, k_bytes);
    } else {
        if (!has_beta) symm_xxt_final_kernel<64,  3, 1, false, false, false><<<grid, 128, 0, stream>>>(Xp, nullptr, alpha, beta, Cp, Dp, nullptr, m, k_bytes);
        else           symm_xxt_final_kernel<64,  3, 1, false, true,  false><<<grid, 128, 0, stream>>>(Xp, nullptr, alpha, beta, Cp, Dp, nullptr, m, k_bytes);
    }
    return total_ctas;
}

int launch_bf16_ns5_lt_final(
    void* X_buf0, void* X_buf1, void* A_buf, void* B_buf,
    void* fp8_scratch_opt, void* fp8_meta_f32_opt,
    int K, int m, int n, int ns_steps,
    void* workspace, size_t workspace_bytes, cudaStream_t stream)
{
    const int64_t stride_mn = (int64_t)m * (int64_t)n;
    const int64_t stride_mm = (int64_t)m * (int64_t)m;
    const float ns_a = 3.4445f;
    const float ns_b = -4.7750f;
    const float ns_c = 2.0315f;

    static const int symm_en = []() {
        const char* e = std::getenv("SM120_FINAL_SYMM_NS");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    static const int env_fp8_steps = []() {
        const char* e = std::getenv("SM120_FINAL_NS_FP8_STEPS");
        return (e && *e) ? std::atoi(e) : 0;
    }();

    // Hybrid FP8-E4M3 TensorWise + exact BF16 polish (env-overridable 3+2 vs 4+1!)
    const bool use_fp8_hybrid = (fp8_scratch_opt != nullptr) && (fp8_meta_f32_opt != nullptr)
                                && (m >= 256) && ((m & 31) == 0) && ((n & 31) == 0) && (ns_steps >= 4);
    const int fp8_steps = use_fp8_hybrid
        ? ((env_fp8_steps > 0 && env_fp8_steps <= ns_steps) ? env_fp8_steps : (ns_steps - 2))
        : 0;
    const bool can_symm_fp8  = (symm_en != 0) && ((m & 63) == 0) && ((n & 63) == 0);
    const bool can_symm_bf16 = (symm_en != 0) && ((m & 63) == 0) && ((n & 31) == 0);

    uint8_t* x_row_fp8 = reinterpret_cast<uint8_t*>(fp8_scratch_opt);
    uint8_t* x_col_fp8 = x_row_fp8 + (size_t)K * (size_t)stride_mn;
    uint8_t* ab_fp8    = x_row_fp8; // aliases dead x_row_fp8 after Op 1 (m*m <= m*n)
    // Layout of fp8_meta_f32_opt: [0..7] scalars, [8..] d_part_amax (sized >= max(128, K * num_tri_64))
    float* meta        = reinterpret_cast<float*>(fp8_meta_f32_opt);
    float* d_sc_x      = meta + 0;
    float* d_inv_x     = meta + 1;
    float* d_sc_ab     = meta + 2;
    float* d_inv_ab    = meta + 3;
    float* d_part_amax = meta + 8;

    void* X_cur = X_buf0;
    void* X_nxt = X_buf1;
    for (int s = 0; s < ns_steps; ++s) {
        if (s < fp8_steps) {
            // Quantize X_cur -> X_row_fp8 [K,m,n] & X_col_fp8 [K,n,m] + shared scale_x
            launch_muon_amax_scale_final(X_cur, (size_t)K * (size_t)stride_mn, d_part_amax, d_sc_x, d_inv_x, stream);
            dim3 g_dual((n + 31) >> 5, (m + 31) >> 5, K);
            muon_bf16_to_fp8_dual_final_kernel<<<g_dual, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X_cur), x_row_fp8, x_col_fp8, d_inv_x, K, m, n);

            const size_t mm_tot = (size_t)K * (size_t)stride_mm;
            const int gx_sym = (int)std::min<size_t>(std::max<size_t>(1ULL, ((mm_tot >> 3) + 255ULL) >> 8), 256ULL);

            // 1. A = X_row @ X_row^T (Upper-Tri Symmetric QMMA.16832 + fused 0-atomic amax, or cuBLASLt fallback)
            if (can_symm_fp8) {
                int n_parts = launch_symm_xxt_fp8_final(
                    x_row_fp8, d_sc_x, 1.0f, 0.0f, nullptr, A_buf, d_part_amax, K, m, n, 0, stream);
                muon_bf16_amax_final_final_kernel<<<1, 128, 0, stream>>>(d_part_amax, n_parts, d_sc_ab, d_inv_ab);
            } else {
                cublasStatus_t st = run_fp8_tw_batch_gemm_lt_final(
                    m, m, n, K,
                    1.0f, x_row_fp8, stride_mn, d_sc_x, x_row_fp8, stride_mn, d_sc_x,
                    0.0f, A_buf, A_buf, stride_mm,
                    workspace, workspace_bytes, stream);
                if (st != CUBLAS_STATUS_SUCCESS) return -(int)st;
                launch_muon_amax_scale_final(A_buf, mm_tot, d_part_amax, d_sc_ab, d_inv_ab, stream);
            }

            // 2. Quantize symmetric A -> A_fp8, then B = c * (A @ A^T) + b * A (Upper-Tri Symmetric + fused amax!)
            muon_bf16_to_fp8_sym_final_kernel<<<gx_sym, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(A_buf), ab_fp8, d_inv_ab, mm_tot);

            if (can_symm_fp8) {
                int n_parts = launch_symm_xxt_fp8_final(
                    ab_fp8, d_sc_ab, ns_c, ns_b, A_buf, B_buf, d_part_amax, K, m, m, 0, stream);
                muon_bf16_amax_final_final_kernel<<<1, 128, 0, stream>>>(d_part_amax, n_parts, d_sc_ab, d_inv_ab);
            } else {
                cublasStatus_t st = run_fp8_tw_batch_gemm_lt_final(
                    m, m, m, K,
                    ns_c, ab_fp8, stride_mm, d_sc_ab, ab_fp8, stride_mm, d_sc_ab,
                    ns_b, A_buf, B_buf, stride_mm,
                    workspace, workspace_bytes, stream);
                if (st != CUBLAS_STATUS_SUCCESS) return -(int)st;
                launch_muon_amax_scale_final(B_buf, mm_tot, d_part_amax, d_sc_ab, d_inv_ab, stream);
            }

            // 3. Quantize symmetric B -> B_fp8, then X_nxt = (X_col^T @ B) + a * X_cur (rectangular cuBLASLt FP8!)
            muon_bf16_to_fp8_sym_final_kernel<<<gx_sym, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(B_buf), ab_fp8, d_inv_ab, mm_tot);

            cublasStatus_t st = run_fp8_tw_batch_gemm_lt_final(
                n, m, m, K,
                1.0f, x_col_fp8, stride_mn, d_sc_x, ab_fp8, stride_mm, d_sc_ab,
                ns_a, X_cur, X_nxt, stride_mn,
                workspace, workspace_bytes, stream);
            if (st != CUBLAS_STATUS_SUCCESS) return -(int)st;
        } else {
            // Exact BF16 Polish (Upper-Tri Symmetric HMMA.16816 for A=X@X^T and B=c*(A@A^T)+b*A!)
            if (can_symm_bf16) {
                launch_symm_xxt_bf16_final(X_cur, 1.0f, 0.0f, nullptr, A_buf, K, m, n, 0, stream);
                launch_symm_xxt_bf16_final(A_buf, ns_c, ns_b, A_buf,   B_buf, K, m, m, 0, stream);
            } else {
                cublasStatus_t st = run_bf16_batch_gemm_lt_final(
                    m, m, n, K, CUBLAS_OP_T, CUBLAS_OP_N,
                    1.0f, X_cur, stride_mn, X_cur, stride_mn,
                    0.0f, A_buf, A_buf, stride_mm,
                    workspace, workspace_bytes, stream);
                if (st != CUBLAS_STATUS_SUCCESS) return -(int)st;

                st = run_bf16_batch_gemm_lt_final(
                    m, m, m, K, CUBLAS_OP_N, CUBLAS_OP_N,
                    ns_c, A_buf, stride_mm, A_buf, stride_mm,
                    ns_b, A_buf, B_buf, stride_mm,
                    workspace, workspace_bytes, stream);
                if (st != CUBLAS_STATUS_SUCCESS) return -(int)st;
            }

            cublasStatus_t st = run_bf16_batch_gemm_lt_final(
                n, m, m, K, CUBLAS_OP_N, CUBLAS_OP_N,
                1.0f, X_cur, stride_mn, B_buf, stride_mm,
                ns_a, X_cur, X_nxt, stride_mn,
                workspace, workspace_bytes, stream);
            if (st != CUBLAS_STATUS_SUCCESS) return -(int)st;
        }
        std::swap(X_cur, X_nxt);
    }
    return (ns_steps & 1);
}

void launch_muon_weight_update_final(
    const void* d_descs, int K, int R, int C, int transposed,
    const void* d_consts, const void* d_hp, const void* X_cur,
    cudaStream_t stream)
{
    if (K <= 0 || R <= 0 || C <= 0) return;
    if (!transposed) {
        const int total_blks = R * (C >> 6);
        const int gx = std::max(1, std::min((total_blks + 15) / 16, 128));
        dim3 grid(gx, K);
        mt_muon_weight_update_notrans_final_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const MuonMatDescFINAL*>(d_descs),
            K, R, C,
            reinterpret_cast<const float*>(d_consts),
            reinterpret_cast<const OptHParamsFINAL*>(d_hp),
            reinterpret_cast<const __nv_bfloat16*>(X_cur));
    } else {
        const int nt_r = (R + 63) >> 6;
        const int nt_c = C >> 6;
        dim3 grid(nt_c, nt_r, K);
        mt_muon_weight_update_trans_final_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const MuonMatDescFINAL*>(d_descs),
            K, R, C,
            reinterpret_cast<const float*>(d_consts),
            reinterpret_cast<const OptHParamsFINAL*>(d_hp),
            reinterpret_cast<const __nv_bfloat16*>(X_cur));
    }
}

// =============================================================================
// NEW v30 Stage 5C.1 Launchers (Opt 30A FA2->o_proj & Opt 30B Striped SwiGLU)
// =============================================================================

void launch_fa_fp8_single_fwd_o_rht16_final(
    const void* q_bshd, const void* k_bshd, const void* v_bshd,
    const void* cos_tab, const void* sin_tab,
    void* s_Q, void* s_K, void* s_V, void* d_v_global_amax,
    void* Q_r, void* K_r, void* V_r,
    void* O_r_or_null, void* sO_row_or_null, void* M_lse_or_null,
    void* O_row_q, void* O_row_sf, void* o_row_sdec_out,
    void* O_col_q, void* O_col_sf, void* o_col_sdec_out,
    int B, int S, int S_pad, int H_q, int H_kv, int D, float sm_scale,
    int mode, int emit_col, uint32_t col_rng_key, const void* d_rng_step, cudaStream_t stream)
{
    if (B <= 0 || S <= 0) return;
    cudaMemsetAsync(d_v_global_amax, 0, sizeof(float), stream);

    const int H = H_q * D;
    const int M = B * S;
    const int d_blks    = (mode == 2) ? (H >> 4) : (H >> 5);
    const int R_pad_row = ((M + 127) / 128) * 128;
    const int C_pad_row = ((d_blks + 3) / 4) * 4;
    if (R_pad_row != M || C_pad_row != d_blks) {
        cudaMemsetAsync(O_row_sf, 0, (size_t)R_pad_row * (size_t)C_pad_row, stream);
    }
    const int m_blks    = M >> 4;
    const int R_pad_col = ((H + 127) / 128) * 128;
    const int C_pad_col = ((m_blks + 3) / 4) * 4;
    if (emit_col && mode == 2 && (R_pad_col != H || C_pad_col != m_blks)) {
        cudaMemsetAsync(O_col_sf, 0, (size_t)R_pad_col * (size_t)C_pad_col, stream);
    }

    dim3 g_am(H_q + 2 * H_kv, B);
    dim3 g_q(S_pad / 64, H_q + 2 * H_kv, B);
    dim3 g_fa(S_pad / 64, B * H_q);
    const size_t smem_fa = (size_t)(4 * 64 * D);

    if (D == 64) {
        rope_amax_single_final_kernel<64><<<g_am, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bshd), reinterpret_cast<const __nv_bfloat16*>(k_bshd),
            reinterpret_cast<const __nv_bfloat16*>(v_bshd), reinterpret_cast<const float*>(cos_tab),
            reinterpret_cast<const float*>(sin_tab), B, S, H_q, H_kv,
            reinterpret_cast<float*>(s_Q), reinterpret_cast<float*>(s_K), reinterpret_cast<float*>(s_V),
            reinterpret_cast<float*>(d_v_global_amax));
        rope_quant_fp8_single_final_kernel<64><<<g_q, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bshd), reinterpret_cast<const __nv_bfloat16*>(k_bshd),
            reinterpret_cast<const __nv_bfloat16*>(v_bshd), reinterpret_cast<const float*>(cos_tab),
            reinterpret_cast<const float*>(sin_tab), reinterpret_cast<const float*>(s_Q),
            reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
            B, S, S_pad, H_q, H_kv, reinterpret_cast<uint8_t*>(Q_r), reinterpret_cast<uint8_t*>(K_r), reinterpret_cast<uint8_t*>(V_r));
        if (mode == 2) {
            fa_fp8_sm120_fwd_o_rht16_final_kernel<64, 2><<<g_fa, 128, smem_fa, stream>>>(
                reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r), reinterpret_cast<const uint8_t*>(V_r),
                reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
                reinterpret_cast<const float*>(d_v_global_amax),
                reinterpret_cast<uint8_t*>(O_r_or_null), reinterpret_cast<__nv_bfloat16*>(sO_row_or_null), reinterpret_cast<float*>(M_lse_or_null),
                reinterpret_cast<uint8_t*>(O_row_q), reinterpret_cast<uint8_t*>(O_row_sf), reinterpret_cast<float*>(o_row_sdec_out),
                reinterpret_cast<uint8_t*>(O_col_q), reinterpret_cast<uint8_t*>(O_col_sf), reinterpret_cast<float*>(o_col_sdec_out),
                B, S, S_pad, H_q, H_kv, sm_scale, C_pad_row, C_pad_col, emit_col, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
        } else {
            fa_fp8_sm120_fwd_o_rht16_final_kernel<64, 1><<<g_fa, 128, smem_fa, stream>>>(
                reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r), reinterpret_cast<const uint8_t*>(V_r),
                reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
                reinterpret_cast<const float*>(d_v_global_amax),
                reinterpret_cast<uint8_t*>(O_r_or_null), reinterpret_cast<__nv_bfloat16*>(sO_row_or_null), reinterpret_cast<float*>(M_lse_or_null),
                reinterpret_cast<uint8_t*>(O_row_q), reinterpret_cast<uint8_t*>(O_row_sf), reinterpret_cast<float*>(o_row_sdec_out),
                reinterpret_cast<uint8_t*>(O_col_q), reinterpret_cast<uint8_t*>(O_col_sf), reinterpret_cast<float*>(o_col_sdec_out),
                B, S, S_pad, H_q, H_kv, sm_scale, C_pad_row, C_pad_col, emit_col, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
        }
    } else {
        rope_amax_single_final_kernel<128><<<g_am, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bshd), reinterpret_cast<const __nv_bfloat16*>(k_bshd),
            reinterpret_cast<const __nv_bfloat16*>(v_bshd), reinterpret_cast<const float*>(cos_tab),
            reinterpret_cast<const float*>(sin_tab), B, S, H_q, H_kv,
            reinterpret_cast<float*>(s_Q), reinterpret_cast<float*>(s_K), reinterpret_cast<float*>(s_V),
            reinterpret_cast<float*>(d_v_global_amax));
        rope_quant_fp8_single_final_kernel<128><<<g_q, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bshd), reinterpret_cast<const __nv_bfloat16*>(k_bshd),
            reinterpret_cast<const __nv_bfloat16*>(v_bshd), reinterpret_cast<const float*>(cos_tab),
            reinterpret_cast<const float*>(sin_tab), reinterpret_cast<const float*>(s_Q),
            reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
            B, S, S_pad, H_q, H_kv, reinterpret_cast<uint8_t*>(Q_r), reinterpret_cast<uint8_t*>(K_r), reinterpret_cast<uint8_t*>(V_r));
        if (mode == 2) {
            fa_fp8_sm120_fwd_o_rht16_final_kernel<128, 2><<<g_fa, 128, smem_fa, stream>>>(
                reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r), reinterpret_cast<const uint8_t*>(V_r),
                reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
                reinterpret_cast<const float*>(d_v_global_amax),
                reinterpret_cast<uint8_t*>(O_r_or_null), reinterpret_cast<__nv_bfloat16*>(sO_row_or_null), reinterpret_cast<float*>(M_lse_or_null),
                reinterpret_cast<uint8_t*>(O_row_q), reinterpret_cast<uint8_t*>(O_row_sf), reinterpret_cast<float*>(o_row_sdec_out),
                reinterpret_cast<uint8_t*>(O_col_q), reinterpret_cast<uint8_t*>(O_col_sf), reinterpret_cast<float*>(o_col_sdec_out),
                B, S, S_pad, H_q, H_kv, sm_scale, C_pad_row, C_pad_col, emit_col, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
        } else {
            fa_fp8_sm120_fwd_o_rht16_final_kernel<128, 1><<<g_fa, 128, smem_fa, stream>>>(
                reinterpret_cast<const uint8_t*>(Q_r), reinterpret_cast<const uint8_t*>(K_r), reinterpret_cast<const uint8_t*>(V_r),
                reinterpret_cast<const float*>(s_Q), reinterpret_cast<const float*>(s_K), reinterpret_cast<const float*>(s_V),
                reinterpret_cast<const float*>(d_v_global_amax),
                reinterpret_cast<uint8_t*>(O_r_or_null), reinterpret_cast<__nv_bfloat16*>(sO_row_or_null), reinterpret_cast<float*>(M_lse_or_null),
                reinterpret_cast<uint8_t*>(O_row_q), reinterpret_cast<uint8_t*>(O_row_sf), reinterpret_cast<float*>(o_row_sdec_out),
                reinterpret_cast<uint8_t*>(O_col_q), reinterpret_cast<uint8_t*>(O_col_sf), reinterpret_cast<float*>(o_col_sdec_out),
                B, S, S_pad, H_q, H_kv, sm_scale, C_pad_row, C_pad_col, emit_col, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
        }
    }
}

void launch_swiglu_strip_nvfp4_final(
    const void* gate, const void* up,
    int m_len, int D, int m_len_pad, int D_pad, int B_row,
    int m0_global, int M_total, int M_total_pad, int strip_idx,
    void* d_amax_4, void* d_strip_exp_i32, void* d_max_exp_i32,
    void* g_u8, void* g_sc, void* g_sdec_arr,
    void* u_u8, void* u_sc, void* u_sdec_arr,
    void* X_row_q, void* X_row_sf, void* x_row_sdec,
    void* x_col_q_global, void* x_col_sf_global,
    int emit_col, uint32_t col_rng_key, const void* d_rng_step, cudaStream_t stream)
{
    if (m_len_pad <= 0 || D_pad <= 0) return;
    cudaMemsetAsync(d_amax_4, 0, 4 * sizeof(float), stream);
    const uint64_t n_vec8 = ((uint64_t)m_len * (uint64_t)D) >> 3;
    int grid_r = (int)std::min<uint64_t>((n_vec8 + 255ULL) / 256ULL, 82ULL * 4ULL);
    if (grid_r < 1) grid_r = 1;
    reduce_swiglu_bound_fast_final_kernel<<<grid_r, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
        m_len, D, reinterpret_cast<float*>(d_amax_4));

    const int R_pad_m         = ((m_len_pad + 127) / 128) * 128;
    const int C_pad_row       = (((D_pad >> 4) + 3) / 4) * 4;
    const int C_pad_col_total = (((M_total_pad >> 4) + 3) / 4) * 4;
    if (R_pad_m != m_len_pad) cudaMemsetAsync(X_row_sf, 0, (size_t)R_pad_m * (size_t)C_pad_row, stream);

    dim3 grid((D_pad + 63) / 64, (m_len_pad + 63) / 64);
    if (emit_col) {
        swiglu_e2m1_rht16_nvfp4_emit_strip_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            m_len, D, m_len_pad, D_pad, B_row, m0_global, M_total, M_total_pad,
            C_pad_row, C_pad_col_total, strip_idx,
            reinterpret_cast<const float*>(d_amax_4),
            reinterpret_cast<int32_t*>(d_strip_exp_i32), reinterpret_cast<int32_t*>(d_max_exp_i32),
            reinterpret_cast<uint8_t*>(g_u8), reinterpret_cast<uint8_t*>(g_sc), reinterpret_cast<float*>(g_sdec_arr),
            reinterpret_cast<uint8_t*>(u_u8), reinterpret_cast<uint8_t*>(u_sc), reinterpret_cast<float*>(u_sdec_arr),
            reinterpret_cast<uint8_t*>(X_row_q), reinterpret_cast<uint8_t*>(X_row_sf), reinterpret_cast<float*>(x_row_sdec),
            reinterpret_cast<uint8_t*>(x_col_q_global), reinterpret_cast<uint8_t*>(x_col_sf_global),
            col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    } else {
        swiglu_e2m1_rht16_nvfp4_emit_strip_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            m_len, D, m_len_pad, D_pad, B_row, m0_global, M_total, M_total_pad,
            C_pad_row, C_pad_col_total, strip_idx,
            reinterpret_cast<const float*>(d_amax_4), nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            reinterpret_cast<uint8_t*>(X_row_q), reinterpret_cast<uint8_t*>(X_row_sf), reinterpret_cast<float*>(x_row_sdec),
            nullptr, nullptr, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    }
}

void launch_swiglu_strip_mxfp8_final(
    const void* gate, const void* up,
    int m_len, int D, int m_len_pad, int D_pad, int B_row,
    int m0_global, int M_total, int M_total_pad, int strip_idx,
    void* d_amax_4, void* d_strip_exp_i32, void* d_max_exp_i32,
    void* g_u8, void* g_sc, void* g_sdec_arr,
    void* u_u8, void* u_sc, void* u_sdec_arr,
    void* X_row_fp8, void* X_row_sf,
    void* x_col_u8_global, void* x_col_sc_global,
    int emit_col, uint32_t col_rng_key, const void* d_rng_step, cudaStream_t stream)
{
    if (m_len_pad <= 0 || D_pad <= 0) return;
    cudaMemsetAsync(d_amax_4, 0, 4 * sizeof(float), stream);
    const uint64_t n_vec8 = ((uint64_t)m_len * (uint64_t)D) >> 3;
    int grid_r = (int)std::min<uint64_t>((n_vec8 + 255ULL) / 256ULL, 82ULL * 4ULL);
    if (grid_r < 1) grid_r = 1;
    reduce_swiglu_bound_fast_final_kernel<<<grid_r, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
        m_len, D, reinterpret_cast<float*>(d_amax_4));

    const int d_blks    = D_pad >> 5;
    const int R_pad_m   = ((m_len_pad + 127) / 128) * 128;
    const int C_pad_row = ((d_blks + 3) / 4) * 4;
    if (R_pad_m != m_len_pad || C_pad_row != d_blks) {
        cudaMemsetAsync(X_row_sf, 0, (size_t)R_pad_m * (size_t)C_pad_row, stream);
    }

    dim3 grid((D_pad + 63) / 64, (m_len_pad + 63) / 64);
    if (emit_col) {
        swiglu_e2m1_rht16_mxfp8_emit_strip_final_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            m_len, D, m_len_pad, D_pad, B_row, m0_global, M_total, M_total_pad,
            C_pad_row, strip_idx,
            reinterpret_cast<const float*>(d_amax_4),
            reinterpret_cast<int32_t*>(d_strip_exp_i32), reinterpret_cast<int32_t*>(d_max_exp_i32),
            reinterpret_cast<uint8_t*>(g_u8), reinterpret_cast<uint8_t*>(g_sc), reinterpret_cast<float*>(g_sdec_arr),
            reinterpret_cast<uint8_t*>(u_u8), reinterpret_cast<uint8_t*>(u_sc), reinterpret_cast<float*>(u_sdec_arr),
            reinterpret_cast<uint8_t*>(X_row_fp8), reinterpret_cast<uint8_t*>(X_row_sf),
            reinterpret_cast<uint8_t*>(x_col_u8_global), reinterpret_cast<uint8_t*>(x_col_sc_global),
            col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    } else {
        swiglu_e2m1_rht16_mxfp8_emit_strip_final_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<const __nv_bfloat16*>(up),
            m_len, D, m_len_pad, D_pad, B_row, m0_global, M_total, M_total_pad,
            C_pad_row, strip_idx,
            reinterpret_cast<const float*>(d_amax_4), nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            reinterpret_cast<uint8_t*>(X_row_fp8), reinterpret_cast<uint8_t*>(X_row_sf),
            nullptr, nullptr, col_rng_key, reinterpret_cast<const uint32_t*>(d_rng_step));
    }
}

void launch_merge_pow2_ue4m3_strip_scales_final(
    void* x_col_sf_or_sc, const void* d_strip_exp_i32, const void* d_max_exp_i32,
    void* x_col_sdec_out, int D, int D_pad, int M_total_pad, int M_strip, int is_nvfp4, cudaStream_t stream)
{
    if (is_nvfp4) {
        const int m_blks    = M_total_pad >> 4;
        const int C_pad_col = ((m_blks + 3) / 4) * 4;
        dim3 grid((m_blks + 3) / 4, (D_pad + 63) / 64);
        merge_pow2_ue4m3_strip_scales_nvfp4_final_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<uint8_t*>(x_col_sf_or_sc),
            reinterpret_cast<const int32_t*>(d_strip_exp_i32),
            reinterpret_cast<const int32_t*>(d_max_exp_i32),
            reinterpret_cast<float*>(x_col_sdec_out),
            D_pad, M_total_pad, C_pad_col, M_strip);
    } else {
        const int m_blks = M_total_pad >> 4;
        dim3 grid((m_blks + 63) / 64, (D + 3) / 4);
        merge_pow2_ue4m3_strip_scales_mxfp8_final_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<uint8_t*>(x_col_sf_or_sc),
            reinterpret_cast<const int32_t*>(d_strip_exp_i32),
            reinterpret_cast<const int32_t*>(d_max_exp_i32),
            reinterpret_cast<float*>(x_col_sdec_out),
            D, M_total_pad, M_strip);
    }
}

} // extern "C"
