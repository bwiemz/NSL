#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v10 Core Kernels
//   - Kernel 10A: rht64_int8_blk64_refl_accum_final_kernel<IS_ACCUM>
//                 (1 half-warp = 16 lanes x 4 elems = 1 exact RHT-64 blk-64; 0 SMEM for RHT-64,
//                  64 B SMEM for CTA cand_sq/err_sq reduction; exact SplitMix32 Reflected SR;
//                  strip-chunked so full FP32 dW [O, I] is NEVER materialized!)
//   - Kernel 10B: finalize_dw_varsub_final_kernel (1 thread, 0 syncs, updates norm_sq & var_sq)

static __device__ __forceinline__ void fwd_rht64_halfwarp_reg_final(float v[4], int lane) {
    // Forward RHT-64: x @ R64^T = (x * s64) H64 / 8
    // 1. Apply _RHT64_SIGNS mask FIRST
    const int j_base = (lane & 15) << 2;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        int j = j_base + t;
        uint32_t neg = (j < 32) ? ((kRHT64_NEG_LO >> j) & 1u) : ((kRHT64_NEG_HI >> (j - 32)) & 1u);
        if (neg) v[t] = -v[t];
    }

    // 2. Stage 0 (stride 1) & Stage 1 (stride 2) in-lane
    float a0 = __fadd_rn(v[0], v[1]);
    float a1 = __fsub_rn(v[0], v[1]);
    float a2 = __fadd_rn(v[2], v[3]);
    float a3 = __fsub_rn(v[2], v[3]);
    v[0] = __fadd_rn(a0, a2);
    v[2] = __fsub_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[3] = __fsub_rn(a1, a3);

    // 3. Stages 2..5 (strides 4, 8, 16, 32) via xor 1, 2, 4, 8 inside half-warp
    #pragma unroll
    for (int m = 1; m <= 8; m <<= 1) {
        bool keep_sum = ((lane & m) == 0);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, v[t], m);
            v[t] = keep_sum ? __fadd_rn(v[t], peer) : __fsub_rn(peer, v[t]);
        }
    }

    // 4. Scale by 1/8 = 0.125f
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        v[t] = __fmul_rn(v[t], 0.125f);
    }
}

template <bool IS_ACCUM>
__global__ __launch_bounds__(256, 4) void rht64_int8_blk64_refl_accum_final_kernel(
    const float* __restrict__ dw_strip,     // [o_len, I] contiguous FP32
    int o0, int o_len, int I, int nb,       // nb = (I + 63) / 64, I_pad = nb * 64
    int8_t* __restrict__ q_int8,            // [O, nb, 64] contiguous INT8 (read+write when IS_ACCUM)
    __nv_bfloat16* __restrict__ sc_bf16,    // [O, nb] contiguous BF16 (read+write when IS_ACCUM)
    float* __restrict__ part_cand,          // [max_grid] zero-atomic deterministic per-CTA partial sum
    float* __restrict__ part_err,           // [max_grid] zero-atomic deterministic per-CTA partial sum
    uint32_t pair_seed,
    int is_odd,
    const uint32_t* __restrict__ d_rng_step)
{
    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    pair_seed ^= step_xor;
    const int tid        = (int)threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int hw_in_cta  = tid >> 4;
    const int j_base     = (lane & 15) << 2;
    const uint64_t total_blks = (uint64_t)o_len * (uint64_t)nb;
    const uint64_t start      = (uint64_t)blockIdx.x * 16ULL + (uint64_t)hw_in_cta;
    const uint64_t stride     = (uint64_t)gridDim.x * 16ULL;
    const bool i_aligned4     = ((I & 3) == 0) && ((((uintptr_t)dw_strip) & 15ULL) == 0ULL);
    constexpr float kInv167   = 1.0f / 127.0f;

    float loc_cand_sq = 0.0f;
    float loc_err_sq  = 0.0f;

    for (uint64_t blk = start; blk < total_blks; blk += stride) {
        const int row_loc = (int)(blk / (uint64_t)nb);
        const int b       = (int)(blk - (uint64_t)row_loc * (uint64_t)nb);
        const int col0    = (b << 6) + j_base;

        float v[4];
        if (i_aligned4 && (col0 + 3) < I) {
            float4 f4 = *reinterpret_cast<const float4*>(dw_strip + (size_t)row_loc * (size_t)I + (size_t)col0);
            v[0] = f4.x; v[1] = f4.y; v[2] = f4.z; v[3] = f4.w;
        } else {
            const float* rptr = dw_strip + (size_t)row_loc * (size_t)I;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int c = col0 + t;
                v[t] = (c < I) ? rptr[c] : 0.0f;
            }
        }

        // Zero-SMEM 6-stage forward RHT-64 in half-warp registers
        fwd_rht64_halfwarp_reg_final(v, lane);

        const uint64_t glob_blk = (uint64_t)(o0 + row_loc) * (uint64_t)nb + (uint64_t)b;
        const uint64_t g_e0     = (glob_blk << 6) + (uint64_t)j_base;

        float cand[4];
        if constexpr (IS_ACCUM) {
            uint32_t prev_raw;
            asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(prev_raw) : "l"(q_int8 + g_e0));
            const float prev_step   = __fmul_rn(__bfloat162float(sc_bf16[glob_blk]), kInv167);
            cand[0] = __fadd_rn(__fmul_rn((float)(int8_t)(prev_raw & 0xFFu), prev_step), v[0]);
            cand[1] = __fadd_rn(__fmul_rn((float)(int8_t)((prev_raw >> 8) & 0xFFu), prev_step), v[1]);
            cand[2] = __fadd_rn(__fmul_rn((float)(int8_t)((prev_raw >> 16) & 0xFFu), prev_step), v[2]);
            cand[3] = __fadd_rn(__fmul_rn((float)(int8_t)((prev_raw >> 24) & 0xFFu), prev_step), v[3]);
        } else {
            cand[0] = v[0]; cand[1] = v[1]; cand[2] = v[2]; cand[3] = v[3];
        }

        loc_cand_sq += cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2] + cand[3] * cand[3];

        const float am4 = fmaxf(fmaxf(fabsf(cand[0]), fabsf(cand[1])), fmaxf(fabsf(cand[2]), fabsf(cand[3])));
        const float amax64 = halfwarp_max_16(am4);
        const __nv_bfloat16 sc_new = ceil_bf16_scale_dev(amax64);
        const float eff = __bfloat162float(sc_new);
        const float inv_eff = (eff > 0.0f) ? __fmul_rn(127.0f, __frcp_rn(fmaxf(eff, 1e-38f))) : 0.0f;
        const float deq_step = __fmul_rn(eff, kInv167);

        uint32_t out_raw = 0u;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float u  = stateless_reflected_u01_dev((uint32_t)(g_e0 + (uint64_t)t), pair_seed, is_odd);
            const float qf = fminf(fmaxf(floorf(__fadd_rn(__fmul_rn(cand[t], inv_eff), u)), -127.0f), 127.0f);
            const uint8_t qb = (uint8_t)(int8_t)(int)qf;
            out_raw |= ((uint32_t)qb) << (t * 8);
            const float err = __fsub_rn(cand[t], __fmul_rn(qf, deq_step));
            loc_err_sq += err * err;
        }

        asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(q_int8 + g_e0), "r"(out_raw) : "memory");
        if ((lane & 15) == 0) {
            uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&sc_new);
            asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(sc_bf16 + glob_blk), "h"(sc_u16) : "memory");
        }
    }

    loc_cand_sq = warp_sum_32(loc_cand_sq);
    loc_err_sq  = warp_sum_32(loc_err_sq);
    __shared__ float sm_cand[8];
    __shared__ float sm_err[8];
    if (lane == 0) {
        sm_cand[warp] = loc_cand_sq;
        sm_err[warp]  = loc_err_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float vc = (lane < 8) ? sm_cand[lane] : 0.0f;
        float ve = (lane < 8) ? sm_err[lane]  : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            vc += __shfl_xor_sync(0xFFFFFFFFu, vc, d);
            ve += __shfl_xor_sync(0xFFFFFFFFu, ve, d);
        }
        if (lane == 0) {
            if (o0 == 0) {
                part_cand[blockIdx.x] = vc;
                part_err[blockIdx.x]  = ve;
            } else {
                part_cand[blockIdx.x] += vc;
                part_err[blockIdx.x]  += ve;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void finalize_dw_varsub_final_kernel(
    const float* __restrict__ part_cand,
    const float* __restrict__ part_err,
    int n_parts,
    float* __restrict__ d_norm_sq,
    float* __restrict__ d_var_sq,
    int is_accum)
{
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float sc = 0.0f, se = 0.0f;
    for (int i = tid; i < n_parts; i += 256) {
        sc += part_cand[i];
        se += part_err[i];
    }
    sc = warp_sum_32(sc);
    se = warp_sum_32(se);
    __shared__ float sm_c[8], sm_e[8];
    if (lane == 0) { sm_c[warp] = sc; sm_e[warp] = se; }
    __syncthreads();
    if (tid == 0) {
        float cand_sq = 0.0f, err_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { cand_sq += sm_c[w]; err_sq += sm_e[w]; }
        if (!is_accum) {
            *d_norm_sq = cand_sq;
            *d_var_sq  = err_sq;
        } else {
            const float var_prev = *d_var_sq;
            const float diff = cand_sq - var_prev;
            *d_norm_sq = isnan(diff) ? diff : (diff > 0.0f ? diff : 0.0f);
            *d_var_sq  = var_prev + err_sq;
        }
    }
}
