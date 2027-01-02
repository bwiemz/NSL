#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v9 Core Kernels
//   - Kernel 9A: os4_dequant_rht16_final_kernel (1 warp = 1 blk-32, reg-LUT __shfl_sync, 0 SMEM)
//   - Kernel 9B: rht16_dual_amax_64x64_final_kernel + rht16_dual_symint4_64x64_final_kernel
//                (64x64 bank-conflict-free BF16 SMEM, 2-lane x 8-elem row RHT-16, dual col RHT-16)
//   - Kernel 9C: dequant_symint4_1d_bf16_final_kernel (1 half-warp = 1 blk-16, 0 SMEM)
//   - Kernel 9D: rht16_rows_bf16_final_kernel (2 lanes x 8 elems = 1 blk-16, 128-bit LDG/STG, 0 SMEM)
//   - Kernel 9E: int8_blk64_dequant_final_kernel (1 warp = 1 blk-64, 0 SMEM, BF16 & FP32)
//   - Kernel 9F: fp8_row_quant_final_kernel & fp8_row_dequant_bf16_final_kernel (single-read fast + generic)

static constexpr uint32_t kRHT16_NEG_V12 = 0x2D46u;

static __device__ __forceinline__ uint8_t ceil_ue4m3_u8_final_dev(float val) {
    if (!(val > 0.0f)) return 0u;
    float cx = fminf(val, 448.0f);
    uint8_t u = cvt_f32_to_ue4m3(cx);
    if (cvt_ue4m3_to_f32(u) < cx && u < 0x7Eu) u += 1u;
    return u;
}

static __device__ __forceinline__ uint32_t fmix32_final(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

static __device__ __forceinline__ float iid_u01_final(uint32_t base_key, uint32_t elem_idx) {
    uint32_t h = fmix32_final(base_key ^ (elem_idx * 0x9E3779B9u));
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}

// 16-element forward RHT-16 across 2 adjacent lanes (8 elements/lane):
// half_idx = (tid & 1): 0 holds indices 0..7, 1 holds indices 8..15.
static __device__ __forceinline__ void rht16_pair8_inwarp_final(float v[8], int half_idx) {
    if (half_idx == 0) {
        v[1] = -v[1]; v[2] = -v[2]; v[6] = -v[6];
    } else {
        v[0] = -v[0]; v[2] = -v[2]; v[3] = -v[3]; v[5] = -v[5];
    }
    // Stride 1
    {
        float a0 = v[0], b0 = v[1]; v[0] = a0 + b0; v[1] = a0 - b0;
        float a1 = v[2], b1 = v[3]; v[2] = a1 + b1; v[3] = a1 - b1;
        float a2 = v[4], b2 = v[5]; v[4] = a2 + b2; v[5] = a2 - b2;
        float a3 = v[6], b3 = v[7]; v[6] = a3 + b3; v[7] = a3 - b3;
    }
    // Stride 2
    {
        float a0 = v[0], b0 = v[2]; v[0] = a0 + b0; v[2] = a0 - b0;
        float a1 = v[1], b1 = v[3]; v[1] = a1 + b1; v[3] = a1 - b1;
        float a2 = v[4], b2 = v[6]; v[4] = a2 + b2; v[6] = a2 - b2;
        float a3 = v[5], b3 = v[7]; v[5] = a3 + b3; v[7] = a3 - b3;
    }
    // Stride 4
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = v[k], b = v[k + 4];
        v[k] = a + b;
        v[k + 4] = a - b;
    }
    // Stride 8 across adjacent lane pair (xor 1) + * 0.25f
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float p = __shfl_xor_sync(0xFFFFFFFFu, v[k], 1);
        v[k] = (half_idx ? (p - v[k]) : (v[k] + p)) * 0.25f;
    }
}

// In-register unscaled 16-point forward RHT-16 (outputs 4 * RHT16(v))
static __device__ __forceinline__ void rht16_unscaled_reg_final(float v[16]) {
    v[1]  = -v[1];  v[2]  = -v[2];  v[6]  = -v[6];  v[8]  = -v[8];
    v[10] = -v[10]; v[11] = -v[11]; v[13] = -v[13];
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float a0 = v[i],     b0 = v[i + 2]; v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        float a1 = v[i + 1], b1 = v[i + 3]; v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = v[j], b = v[j + 8];
        v[j] = a + b;
        v[j + 8] = a - b;
    }
}

static __device__ __forceinline__ void swizzle_cta_m4_final(int& bx, int& by) {
    const int gx = (int)gridDim.x;
    const int gy = (int)gridDim.y;
    const int full_strips = gy & ~3;
    const int linear = (int)blockIdx.y * gx + (int)blockIdx.x;
    if (linear < full_strips * gx) {
        const int strip_sz = gx << 2;
        const int strip_id = linear / strip_sz;
        const int in_strip = linear - strip_id * strip_sz;
        bx = in_strip >> 2;
        by = (strip_id << 2) + (in_strip & 3);
    } else {
        bx = (int)blockIdx.x;
        by = (int)blockIdx.y;
    }
}

// =============================================================================
// Kernel 9A: OS4_B32_16 Weight Decode + Register-LUT __shfl_sync + Optional Warp RHT-16
//   1 warp (32 lanes) = 1 exact OS4_B32_16 blk-32 (= 2 RHT-16 half-warps). 0 B SMEM.
// =============================================================================

template <typename T_OUT, bool APPLY_RHT16>
__global__ __launch_bounds__(256, 4) void os4_dequant_rht16_final_kernel(
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ w_scale_fp16,
    const float* __restrict__ d_nf4,
    T_OUT* __restrict__ out,
    uint64_t n_blks)
{
    const int warp_in_cta = (int)threadIdx.x >> 5;
    const int lane        = (int)threadIdx.x & 31;
    const uint64_t start  = (uint64_t)blockIdx.x * 8ULL + (uint64_t)warp_in_cta;
    const uint64_t stride = (uint64_t)gridDim.x * 8ULL;

    // Load 16-entry OS4_B32_16 codebook ONCE into 1 register per lane (replicated across both half-warps)
    const float lut_val = __ldg(d_nf4 + (lane & 15));
    const int hw_base = lane & 16;

    for (uint64_t blk = start; blk < n_blks; blk += stride) {
        const uint8_t b = w_packed[blk * 16ULL + (uint64_t)(lane >> 1)];
        const int code = (b >> ((lane & 1) << 2)) & 0x0Fu;
        const float sc = __half2float(w_scale_fp16[blk]);
        float w = __shfl_sync(0xFFFFFFFFu, lut_val, hw_base | code) * sc;

        if constexpr (std::is_same<T_OUT, __nv_bfloat16>::value) {
            __nv_bfloat16 w_bf = __float2bfloat16_rn(w);
            if constexpr (APPLY_RHT16) {
                float wr = __bfloat162float(w_bf);
                if ((kRHT16_NEG_V12 >> (lane & 15)) & 1u) wr = -wr;
                #pragma unroll
                for (int d = 1; d <= 8; d <<= 1) {
                    float peer = __shfl_xor_sync(0xFFFFFFFFu, wr, d);
                    wr = (lane & d) ? (peer - wr) : (wr + peer);
                }
                w_bf = __float2bfloat16_rn(wr * 0.25f);
            }
            // Pack 8 BF16s per 8-lane group into uint4 for 128-bit coalesced STG.E.128!
            uint32_t u16_lo = (uint32_t)(*reinterpret_cast<const uint16_t*>(&w_bf));
            uint32_t u16_hi = __shfl_down_sync(0xFFFFFFFFu, u16_lo, 1);
            uint32_t p32    = u16_lo | (u16_hi << 16);
            uint4 v4;
            v4.x = p32;
            v4.y = __shfl_down_sync(0xFFFFFFFFu, p32, 2);
            v4.z = __shfl_down_sync(0xFFFFFFFFu, p32, 4);
            v4.w = __shfl_down_sync(0xFFFFFFFFu, p32, 6);
            if ((lane & 7) == 0) {
                *reinterpret_cast<uint4*>(out + blk * 32ULL + (uint64_t)lane) = v4;
            }
        } else {
            // FP32 output (dequantize_weight(dtype=float32))
            if constexpr (APPLY_RHT16) {
                if ((kRHT16_NEG_V12 >> (lane & 15)) & 1u) w = -w;
                #pragma unroll
                for (int d = 1; d <= 8; d <<= 1) {
                    float peer = __shfl_xor_sync(0xFFFFFFFFu, w, d);
                    w = (lane & d) ? (peer - w) : (w + peer);
                }
                w *= 0.25f;
            }
            out[blk * 32ULL + (uint64_t)lane] = w;
        }
    }
}

// =============================================================================
// Kernel 9B-1: Dual Row & Column RHT-16 Global Amax (64x64 BF16 SMEM, 1 read of A)
// =============================================================================

template <bool NEED_COL>
__global__ __launch_bounds__(256, 4) void rht16_dual_amax_64x64_final_kernel(
    const __nv_bfloat16* __restrict__ A,
    int M, int D,
    float* __restrict__ d_amax_2)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][72];
    __shared__ float sm_r[8];
    __shared__ float sm_c[8];

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64;
    const int d0 = bx * 64;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c8 = (tid & 7) * 8;
    const int r_base = tid >> 3;
    const int half_idx = tid & 1;
    const bool fast_vec = ((D & 7) == 0) && ((((uintptr_t)A) & 15ULL) == 0ULL);

    float max_row = 0.0f;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc = it * 32 + r_base;
        const int row = m0 + r_loc;
        const int col = d0 + c8;
        float v[8];

        if (row < M && (col + 7) < D && fast_vec) {
            uint4 raw = *reinterpret_cast<const uint4*>(A + (size_t)row * (size_t)D + (size_t)col);
            if constexpr (NEED_COL) {
                *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8]) = raw;
            }
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
            v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int cc = col + j;
                __nv_bfloat16 bv = (row < M && cc < D) ? A[(size_t)row * (size_t)D + (size_t)cc] : __float2bfloat16(0.0f);
                if constexpr (NEED_COL) {
                    smem_bf[r_loc][c8 + j] = bv;
                }
                v[j] = __bfloat162float(bv);
            }
        }

        rht16_pair8_inwarp_final(v, half_idx);
        if (row < M) {
            float m8 = fmaxf(
                fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            max_row = fmaxf(max_row, m8);
        }
    }

    float max_col = 0.0f;
    if constexpr (NEED_COL) {
        __syncthreads();
        const int mb = tid >> 6;
        const int d_loc = tid & 63;
        const int m_off = mb * 16;
        if ((d0 + d_loc) < D) {
            float vc[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                vc[k] = __bfloat162float(smem_bf[m_off + k][d_loc]);
            }
            rht16_unscaled_reg_final(vc);
            float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
            float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
            float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
            float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
            max_col = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;
        }
    }

    max_row = warp_max_32(max_row);
    if constexpr (NEED_COL) max_col = warp_max_32(max_col);
    if (lane == 0) {
        sm_r[warp] = max_row;
        if constexpr (NEED_COL) sm_c[warp] = max_col;
    }
    __syncthreads();

    if (warp == 0) {
        float vr = (lane < 8) ? sm_r[lane] : 0.0f;
        vr = warp_max_32(vr);
        if (lane == 0) atomic_max_f32_nonneg(&d_amax_2[0], vr);
        if constexpr (NEED_COL) {
            float vc = (lane < 8) ? sm_c[lane] : 0.0f;
            vc = warp_max_32(vc);
            if (lane == 0) atomic_max_f32_nonneg(&d_amax_2[1], vc);
        }
    }
}

// =============================================================================
// Kernel 9B-2: Dual Row & Column RHT-16 Sym-INT4 Quant+Dequant (64x64 BF16 SMEM)
//   - Row path: writes A_row_rot_bf16 [M, D_pad] (SR_ROW=false fwd, true bwd)
//   - Col path (EMIT_COL=true, always SR + ceil_ue4m3):
//       COL_PACKED_U4=true  -> writes packed uint8 [D, M_pad/2] + scale_u8 [D, M_pad/16] + s_dec [1]
//       COL_PACKED_U4=false -> writes dequantized BF16 [D, M_pad] directly (Bwd dY Wgrad)
// =============================================================================

template <bool SR_ROW, bool EMIT_COL, bool COL_PACKED_U4>
__global__ __launch_bounds__(256, 4) void rht16_dual_symint4_64x64_final_kernel(
    const __nv_bfloat16* __restrict__ A,
    int M, int D, int M_pad, int D_pad,
    const float* __restrict__ d_amax_2,
    __nv_bfloat16* __restrict__ A_row_rot_bf16,
    void* __restrict__ col_out_ptr,      // uint8_t* if COL_PACKED_U4 else __nv_bfloat16*
    uint8_t* __restrict__ col_scale_u8,  // only used if COL_PACKED_U4
    float* __restrict__ col_sdec_out,    // [1], only used if COL_PACKED_U4
    uint32_t row_rng_key,
    uint32_t col_rng_key,
    const uint32_t* __restrict__ d_rng_step)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][72];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    row_rng_key ^= step_xor;
    col_rng_key ^= step_xor;

    const float amax_row = d_amax_2[0];
    const float s_dec_row = amax_row * (1.0f / 448.0f);
    const bool zero_row = !(amax_row > 0.0f);
    const float inv_sdec_row = (s_dec_row > 0.0f) ? (1.0f / fmaxf(s_dec_row, 1e-38f)) : 0.0f;

    float amax_col = 0.0f, s_dec_col = 0.0f, inv_sdec_col = 0.0f;
    bool zero_col = true;
    if constexpr (EMIT_COL) {
        amax_col = d_amax_2[1];
        s_dec_col = amax_col * (1.0f / 448.0f);
        zero_col = !(amax_col > 0.0f);
        inv_sdec_col = (s_dec_col > 0.0f) ? (1.0f / fmaxf(s_dec_col, 1e-38f)) : 0.0f;
        if constexpr (COL_PACKED_U4) {
            if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && col_sdec_out != nullptr) {
                col_sdec_out[0] = s_dec_col;
            }
        }
    }

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64;
    const int d0 = bx * 64;
    const int tid = (int)threadIdx.x;
    const int c8 = (tid & 7) * 8;
    const int r_base = tid >> 3;
    const int half_idx = tid & 1;
    const bool fast_vec_in  = ((D & 7) == 0) && ((((uintptr_t)A) & 15ULL) == 0ULL);
    const bool fast_vec_out = ((D_pad & 7) == 0) && ((((uintptr_t)A_row_rot_bf16) & 15ULL) == 0ULL);

    // Phase 1: Load 64x64 tile -> SMEM + emit Row RHT-16 Sym-INT4 BF16
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc = it * 32 + r_base;
        const int row = m0 + r_loc;
        const int col = d0 + c8;
        float v[8];

        if (row < M && (col + 7) < D && fast_vec_in) {
            uint4 raw = *reinterpret_cast<const uint4*>(A + (size_t)row * (size_t)D + (size_t)col);
            if constexpr (EMIT_COL) {
                *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8]) = raw;
            }
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
            v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int cc = col + j;
                __nv_bfloat16 bv = (row < M && cc < D) ? A[(size_t)row * (size_t)D + (size_t)cc] : __float2bfloat16(0.0f);
                if constexpr (EMIT_COL) {
                    smem_bf[r_loc][c8 + j] = bv;
                }
                v[j] = __bfloat162float(bv);
            }
        }

        rht16_pair8_inwarp_final(v, half_idx);

        float amax8 = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        float amax16 = fmaxf(amax8, __shfl_xor_sync(0xFFFFFFFFu, amax8, 1));

        uint8_t sc_u8 = 0u;
        if (!zero_row) {
            float sc_in = amax16 * inv_sdec_row;
            if constexpr (SR_ROW) {
                sc_u8 = ceil_ue4m3_u8_final_dev(sc_in);
            } else {
                sc_u8 = cvt_f32_to_ue4m3(sc_in);
            }
        }
        float eff = cvt_ue4m3_to_f32(sc_u8) * s_dec_row;
        float inv_eff = (eff > 0.0f) ? (1.0f / fmaxf(eff, 1e-38f)) : 0.0f;
        float dq_step = eff * (1.0f / 7.0f);

        float dq[8];
        if constexpr (SR_ROW) {
            uint32_t ebase = (uint32_t)row * (uint32_t)D_pad + (uint32_t)col;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xn = fminf(fmaxf(v[j] * inv_eff, -1.0f), 1.0f);
                float u = iid_u01_final(row_rng_key, ebase + (uint32_t)j);
                float q = fminf(fmaxf(floorf(xn * 7.0f + u), -7.0f), 7.0f);
                dq[j] = q * dq_step;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xn = fminf(fmaxf(v[j] * inv_eff, -1.0f), 1.0f);
                float q = fminf(fmaxf(rintf(xn * 7.0f), -7.0f), 7.0f);
                dq[j] = q * dq_step;
            }
        }

        if (row < M && col < D_pad) {
            if (fast_vec_out && (col + 7) < D_pad) {
                uint4 out4;
                *reinterpret_cast<__nv_bfloat162*>(&out4.x) = __float22bfloat162_rn(make_float2(dq[0], dq[1]));
                *reinterpret_cast<__nv_bfloat162*>(&out4.y) = __float22bfloat162_rn(make_float2(dq[2], dq[3]));
                *reinterpret_cast<__nv_bfloat162*>(&out4.z) = __float22bfloat162_rn(make_float2(dq[4], dq[5]));
                *reinterpret_cast<__nv_bfloat162*>(&out4.w) = __float22bfloat162_rn(make_float2(dq[6], dq[7]));
                *reinterpret_cast<uint4*>(A_row_rot_bf16 + (size_t)row * (size_t)D_pad + (size_t)col) = out4;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (col + j < D_pad) {
                        A_row_rot_bf16[(size_t)row * (size_t)D_pad + (size_t)(col + j)] = __float2bfloat16_rn(dq[j]);
                    }
                }
            }
        }
    }

    // Phase 2: Column RHT-16 Sym-INT4 SR (always stochastic=True, ceil_ue4m3)
    if constexpr (EMIT_COL) {
        __syncthreads();
        const int mb = tid >> 6;
        const int d_loc = tid & 63;
        const int m_off = mb * 16;
        const int col_g = d0 + d_loc;

        float vc[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            vc[k] = __bfloat162float(smem_bf[m_off + k][d_loc]);
        }
        rht16_unscaled_reg_final(vc);

        float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
        float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
        float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
        float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
        float amax16 = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;

        uint8_t sc_u8 = zero_col ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_sdec_col);
        float eff = cvt_ue4m3_to_f32(sc_u8) * s_dec_col;
        // Fold *0.25f from unscaled RHT-16 into inv_eff
        float inv_eff_q = (eff > 0.0f) ? (0.25f / fmaxf(eff, 1e-38f)) : 0.0f;
        uint32_t cbase = (uint32_t)col_g * (uint32_t)M_pad + (uint32_t)(m0 + m_off);

        if constexpr (COL_PACKED_U4) {
            uint32_t w0 = 0u, w1 = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float xn = fminf(fmaxf(vc[k] * inv_eff_q, -1.0f), 1.0f);
                float u = iid_u01_final(col_rng_key, cbase + (uint32_t)k);
                int qi = (int)fminf(fmaxf(floorf(xn * 7.0f + u), -7.0f), 7.0f) + 7;
                w0 |= ((uint32_t)(qi & 0x0F)) << (k * 4);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float xn = fminf(fmaxf(vc[8 + k] * inv_eff_q, -1.0f), 1.0f);
                float u = iid_u01_final(col_rng_key, cbase + (uint32_t)(8 + k));
                int qi = (int)fminf(fmaxf(floorf(xn * 7.0f + u), -7.0f), 7.0f) + 7;
                w1 |= ((uint32_t)(qi & 0x0F)) << (k * 4);
            }
            *reinterpret_cast<uint2*>(&col_pack[d_loc][mb * 2]) = make_uint2(w0, w1);
            sf_pack[d_loc][mb] = sc_u8;
            __syncthreads();

            uint8_t* col_u8 = reinterpret_cast<uint8_t*>(col_out_ptr);
            const int n_m_blks = M_pad >> 4;
            const bool aligned16 = ((M_pad & 31) == 0) && ((((uintptr_t)col_u8) & 15ULL) == 0ULL);
            if (aligned16) {
                if (tid < 128) {
                    const int r_loc = tid >> 1;
                    const int v4 = tid & 1;
                    const int col = d0 + r_loc;
                    if (col < D && (m0 + v4 * 32) < M_pad) {
                        uint4 qv = *reinterpret_cast<const uint4*>(&col_pack[r_loc][v4 * 4]);
                        *reinterpret_cast<uint4*>(col_u8 + (size_t)col * (size_t)(M_pad >> 1) + (size_t)(m0 >> 1) + (size_t)(v4 * 16)) = qv;
                    }
                } else if (tid < 192) {
                    const int r_loc = tid - 128;
                    const int col = d0 + r_loc;
                    if (col < D) {
                        const int mb0 = m0 >> 4;
                        if ((mb0 + 4) <= n_m_blks && (n_m_blks & 3) == 0 && ((((uintptr_t)col_scale_u8) & 3ULL) == 0ULL)) {
                            uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&sf_pack[r_loc][0]);
                            *reinterpret_cast<uint32_t*>(col_scale_u8 + (size_t)col * (size_t)n_m_blks + (size_t)mb0) = sf4;
                        } else {
                            #pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                if (mb0 + s < n_m_blks) {
                                    col_scale_u8[(size_t)col * (size_t)n_m_blks + (size_t)(mb0 + s)] = sf_pack[r_loc][s];
                                }
                            }
                        }
                    }
                }
            } else {
                // Handles M_pad % 32 == 16 cleanly (8 bytes = 2 x uint32_t per blk-16)
                const int w_idx = tid & 7;
                const int rb = tid >> 3;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int r_loc = it * 32 + rb;
                    const int col = d0 + r_loc;
                    if (col < D && (m0 + w_idx * 8) < M_pad) {
                        *reinterpret_cast<uint32_t*>(
                            col_u8 + (size_t)col * (size_t)(M_pad >> 1) + (size_t)(m0 >> 1) + (size_t)(w_idx * 4)) = col_pack[r_loc][w_idx];
                    }
                }
                if (tid < 64) {
                    const int col = d0 + tid;
                    const int mb0 = m0 >> 4;
                    if (col < D) {
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            if (mb0 + s < n_m_blks) {
                                col_scale_u8[(size_t)col * (size_t)n_m_blks + (size_t)(mb0 + s)] = sf_pack[tid][s];
                            }
                        }
                    }
                }
            }
        } else {
            // Direct BF16 transposed output [D, M_pad] (Bwd dY for Wgrad — skips pack+unpack!)
            float dq_step = eff * (1.0f / 7.0f);
            __nv_bfloat16 dq_bf[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float xn = fminf(fmaxf(vc[k] * inv_eff_q, -1.0f), 1.0f);
                float u = iid_u01_final(col_rng_key, cbase + (uint32_t)k);
                float q = fminf(fmaxf(floorf(xn * 7.0f + u), -7.0f), 7.0f);
                dq_bf[k] = __float2bfloat16_rn(q * dq_step);
            }
            // Wait until all threads finish reading original smem_bf before reusing it for transposed BF16 stores
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                smem_bf[d_loc][m_off + k] = dq_bf[k];
            }
            __syncthreads();

            __nv_bfloat16* col_bf = reinterpret_cast<__nv_bfloat16*>(col_out_ptr);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int r_loc = it * 32 + r_base;
                const int col = d0 + r_loc;
                const int m_col = m0 + c8;
                if (col < D && (m_col + 7) < M_pad) {
                    uint4 out4 = *reinterpret_cast<const uint4*>(&smem_bf[r_loc][c8]);
                    *reinterpret_cast<uint4*>(col_bf + (size_t)col * (size_t)M_pad + (size_t)m_col) = out4;
                }
            }
        }
    }
}

// =============================================================================
// Kernel 9C: Dequantize 1D Packed Sym-INT4 (blk-16) -> BF16 (0 B SMEM, 0 shuffles, 128-bit STG)
//   2 threads per blk-16 (each thread unpacks 4 bytes = 8 nibbles -> 1 x uint4 STG.E.128!)
// =============================================================================

__global__ __launch_bounds__(256, 4) void dequant_symint4_1d_bf16_final_kernel(
    const uint8_t* __restrict__ packed_u8,
    const uint8_t* __restrict__ scale_u8,
    const float* __restrict__ s_dec_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t n_blks)
{
    const float s_dec_7   = (*s_dec_f32) * (1.0f / 7.0f);
    const uint64_t n_half = n_blks << 1;
    const uint64_t start  = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * 256ULL;

    for (uint64_t h = start; h < n_half; h += stride) {
        const uint64_t blk = h >> 1;
        const float step = cvt_ue4m3_to_f32(scale_u8[blk]) * s_dec_7;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(packed_u8 + h * 4ULL);

        float v0 = (float)((int)((w >>  0) & 0xFu) - 7) * step;
        float v1 = (float)((int)((w >>  4) & 0xFu) - 7) * step;
        float v2 = (float)((int)((w >>  8) & 0xFu) - 7) * step;
        float v3 = (float)((int)((w >> 12) & 0xFu) - 7) * step;
        float v4 = (float)((int)((w >> 16) & 0xFu) - 7) * step;
        float v5 = (float)((int)((w >> 20) & 0xFu) - 7) * step;
        float v6 = (float)((int)((w >> 24) & 0xFu) - 7) * step;
        float v7 = (float)((int)((w >> 28) & 0xFu) - 7) * step;

        uint4 out4;
        *reinterpret_cast<__nv_bfloat162*>(&out4.x) = __float22bfloat162_rn(make_float2(v0, v1));
        *reinterpret_cast<__nv_bfloat162*>(&out4.y) = __float22bfloat162_rn(make_float2(v2, v3));
        *reinterpret_cast<__nv_bfloat162*>(&out4.z) = __float22bfloat162_rn(make_float2(v4, v5));
        *reinterpret_cast<__nv_bfloat162*>(&out4.w) = __float22bfloat162_rn(make_float2(v6, v7));
        *reinterpret_cast<uint4*>(out_bf16 + h * 8ULL) = out4;
    }
}

// =============================================================================
// Kernel 9D: Row-Wise RHT-16 on Contiguous BF16 [R, C] (C % 16 == 0, 0 B SMEM)
//   2 adjacent lanes x 8 elems = 1 blk-16 (128-bit LDG.E.128 & STG.E.128)
// =============================================================================

__global__ __launch_bounds__(256, 4) void rht16_rows_bf16_final_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t n_blks16)
{
    const uint64_t tid    = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * 256ULL;
    const uint64_t n_pairs = n_blks16 * 2ULL;
    const int half_idx = (int)threadIdx.x & 1;

    for (uint64_t p = tid; p < n_pairs; p += stride) {
        uint4 raw = *reinterpret_cast<const uint4*>(in_bf16 + p * 8ULL);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
        rht16_pair8_inwarp_final(v, half_idx);
        uint4 out4;
        *reinterpret_cast<__nv_bfloat162*>(&out4.x) = __float22bfloat162_rn(make_float2(v[0], v[1]));
        *reinterpret_cast<__nv_bfloat162*>(&out4.y) = __float22bfloat162_rn(make_float2(v[2], v[3]));
        *reinterpret_cast<__nv_bfloat162*>(&out4.z) = __float22bfloat162_rn(make_float2(v[4], v[5]));
        *reinterpret_cast<__nv_bfloat162*>(&out4.w) = __float22bfloat162_rn(make_float2(v[6], v[7]));
        *reinterpret_cast<uint4*>(out_bf16 + p * 8ULL) = out4;
    }
}

// =============================================================================
// Kernel 9E: INT8 blk-64 FP16/BF16-Scale Dequant -> BF16 or FP32 (0 B SMEM)
//   1 warp (32 lanes x 2 elems) = 1 blk-64. Serves ExemptInt8Linear & TiedInt8Embedding.
// =============================================================================

template <typename T_OUT, typename T_SC>
__global__ __launch_bounds__(256, 4) void int8_blk64_dequant_final_kernel(
    const int8_t* __restrict__ w_int8,
    const T_SC* __restrict__ w_scale,
    T_OUT* __restrict__ out,
    uint64_t n_blk64)
{
    const int warp_in_cta = (int)threadIdx.x >> 5;
    const int lane        = (int)threadIdx.x & 31;
    const uint64_t start  = (uint64_t)blockIdx.x * 8ULL + (uint64_t)warp_in_cta;
    const uint64_t stride = (uint64_t)gridDim.x * 8ULL;
    constexpr float kInv167 = 1.0f / 127.0f;

    for (uint64_t blk = start; blk < n_blk64; blk += stride) {
        float sc;
        if constexpr (std::is_same<T_SC, __half>::value) {
            sc = __half2float(w_scale[blk]);
        } else {
            sc = __bfloat162float(w_scale[blk]);
        }
        // Adjacent 2 int8s per lane -> exact contiguous 64-byte load & 128-bit store!
        const uint64_t base = blk * 64ULL + (uint64_t)(lane * 2);
        const int8_t q0 = w_int8[base];
        const int8_t q1 = w_int8[base + 1ULL];
        const float v0 = ((float)q0 * kInv167) * sc;
        const float v1 = ((float)q1 * kInv167) * sc;

        if constexpr (std::is_same<T_OUT, __nv_bfloat16>::value) {
            __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(v0, v1));
            uint32_t p32 = *reinterpret_cast<const uint32_t*>(&b2);
            uint4 v4;
            v4.x = p32;
            v4.y = __shfl_down_sync(0xFFFFFFFFu, p32, 1);
            v4.z = __shfl_down_sync(0xFFFFFFFFu, p32, 2);
            v4.w = __shfl_down_sync(0xFFFFFFFFu, p32, 3);
            if ((lane & 3) == 0) {
                *reinterpret_cast<uint4*>(out + base) = v4;
            }
        } else {
            out[base]        = v0;
            out[base + 1ULL] = v1;
        }
    }
}

// =============================================================================
// Kernel 9F: FP8 E4M3 Per-Row Quant & Dequant (ExemptInt8Linear Shared Activations)
// =============================================================================

template <int K_ELEMS>
__global__ __launch_bounds__(256, (K_ELEMS >= 16) ? 2 : 4) void fp8_row_quant_bf16_fast_final_kernel(
    const __nv_bfloat16* __restrict__ X,
    int M,
    uint8_t* __restrict__ x_fp8,
    __nv_bfloat16* __restrict__ row_scale_bf16)
{
    constexpr int H = 256 * K_ELEMS;
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, col = tid * K_ELEMS;
    const __nv_bfloat16* x_row = X + (size_t)row * (size_t)H;
    uint8_t* fp8_row = x_fp8 + (size_t)row * (size_t)H;

    float xv[K_ELEMS];
    float am = 0.0f;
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
    for (int k = 0; k < K_ELEMS; ++k) am = fmaxf(am, fabsf(xv[k]));
    am = warp_max_32(am);

    __shared__ float sm_am[8], sm_inv_sc;
    if (lane == 0) sm_am[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float va = warp_max_32((lane < 8) ? sm_am[lane] : 0.0f);
        if (lane == 0) {
            float rsc = fmaxf(va * (1.0f / 448.0f), 1e-30f);
            sm_inv_sc = 1.0f / rsc;
            row_scale_bf16[row] = __float2bfloat16_rn(rsc);
        }
    }
    __syncthreads();
    const float inv_sc = sm_inv_sc;

    if constexpr (K_ELEMS == 2) {
        *reinterpret_cast<uint16_t*>(fp8_row + col) = cvt_f32x2_to_e4m3x2_rtn(xv[0] * inv_sc, xv[1] * inv_sc);
    } else if constexpr (K_ELEMS == 4) {
        uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(xv[0] * inv_sc, xv[1] * inv_sc);
        uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(xv[2] * inv_sc, xv[3] * inv_sc);
        *reinterpret_cast<uint32_t*>(fp8_row + col) = (uint32_t)e0 | ((uint32_t)e1 << 16);
    } else {
        #pragma unroll
        for (int p = 0; p < K_ELEMS; p += 8) {
            uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(xv[p+0]*inv_sc, xv[p+1]*inv_sc);
            uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(xv[p+2]*inv_sc, xv[p+3]*inv_sc);
            uint16_t e2 = cvt_f32x2_to_e4m3x2_rtn(xv[p+4]*inv_sc, xv[p+5]*inv_sc);
            uint16_t e3 = cvt_f32x2_to_e4m3x2_rtn(xv[p+6]*inv_sc, xv[p+7]*inv_sc);
            *reinterpret_cast<uint2*>(fp8_row + col + p) =
                make_uint2((uint32_t)e0 | ((uint32_t)e1 << 16), (uint32_t)e2 | ((uint32_t)e3 << 16));
        }
    }
}

template <typename T_IN>
__global__ __launch_bounds__(256, 4) void fp8_row_quant_generic_final_kernel(
    const T_IN* __restrict__ X, int M, int H,
    uint8_t* __restrict__ x_fp8, __nv_bfloat16* __restrict__ row_scale_bf16)
{
    const int row = (int)blockIdx.x;
    if (row >= M || H <= 0) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const T_IN* x_row = X + (size_t)row * (size_t)H;
    uint8_t* fp8_row = x_fp8 + (size_t)row * (size_t)H;

    float am = 0.0f;
    for (int col = tid; col < H; col += 256) am = fmaxf(am, fabsf(to_f32_dev(x_row[col])));
    am = warp_max_32(am);

    __shared__ float sm_am[8], sm_inv_sc;
    if (lane == 0) sm_am[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float va = warp_max_32((lane < 8) ? sm_am[lane] : 0.0f);
        if (lane == 0) {
            float rsc = fmaxf(va * (1.0f / 448.0f), 1e-30f);
            sm_inv_sc = 1.0f / rsc;
            row_scale_bf16[row] = __float2bfloat16_rn(rsc);
        }
    }
    __syncthreads();
    const float inv_sc = sm_inv_sc;
    for (int col = tid; col < H; col += 256) {
        fp8_row[col] = cvt_f32_to_e4m3_rtn(to_f32_dev(x_row[col]) * inv_sc);
    }
}

__global__ __launch_bounds__(256, 4) void fp8_row_dequant_bf16_final_kernel(
    const uint8_t* __restrict__ x_fp8,
    const __nv_bfloat16* __restrict__ row_scale_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H)
{
    const bool fast8 = ((H & 7) == 0) && ((((uintptr_t)x_fp8) & 7ULL) == 0ULL) && ((((uintptr_t)out_bf16) & 15ULL) == 0ULL);
    const uint64_t tid = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * 256ULL;

    if (fast8) {
        const uint64_t n_vec = ((uint64_t)M * (uint64_t)H) >> 3;
        const int h8 = H >> 3;
        for (uint64_t i = tid; i < n_vec; i += stride) {
            const int row = (int)(i / (uint64_t)h8);
            const float sc = __bfloat162float(row_scale_bf16[row]);
            uint2 e8 = *reinterpret_cast<const uint2*>(x_fp8 + i * 8ULL);
            float2 f0 = e4m3x2_to_f32x2_dev((uint16_t)(e8.x & 0xFFFFu));
            float2 f1 = e4m3x2_to_f32x2_dev((uint16_t)(e8.x >> 16));
            float2 f2 = e4m3x2_to_f32x2_dev((uint16_t)(e8.y & 0xFFFFu));
            float2 f3 = e4m3x2_to_f32x2_dev((uint16_t)(e8.y >> 16));
            uint4 out4;
            *reinterpret_cast<__nv_bfloat162*>(&out4.x) = __float22bfloat162_rn(make_float2(f0.x * sc, f0.y * sc));
            *reinterpret_cast<__nv_bfloat162*>(&out4.y) = __float22bfloat162_rn(make_float2(f1.x * sc, f1.y * sc));
            *reinterpret_cast<__nv_bfloat162*>(&out4.z) = __float22bfloat162_rn(make_float2(f2.x * sc, f2.y * sc));
            *reinterpret_cast<__nv_bfloat162*>(&out4.w) = __float22bfloat162_rn(make_float2(f3.x * sc, f3.y * sc));
            *reinterpret_cast<uint4*>(out_bf16 + i * 8ULL) = out4;
        }
    } else {
        const uint64_t total = (uint64_t)M * (uint64_t)H;
        for (uint64_t i = tid; i < total; i += stride) {
            const int row = (int)(i / (uint64_t)H);
            const float sc = __bfloat162float(row_scale_bf16[row]);
            out_bf16[i] = __float2bfloat16_rn(e4m3_to_f32_dev(x_fp8[i]) * sc);
        }
    }
}
