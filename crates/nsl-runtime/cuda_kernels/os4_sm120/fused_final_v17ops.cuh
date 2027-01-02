#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v17 Phase 3 Path B Core Kernels
// Exact-Format `QMMA.SF` MXFP8 (E4M3 + UE8M0 blk-32, SWIZZLE_32_4_4) via Runtime `libcublasLt.so.13`
//   - Host alpha = 1.0f trick: absorbs s_dec / 7.0f directly into blk-32 UE8M0 scale (252 octaves!)
//   - Zero persistent cudaMalloc workspace (transient PyTorch caching-allocator workspace -> 0.00 MiB unacct!)
//   - Strict cudaStreamIsCapturing autotuner guard + FP32-accum Split-K guard (M <= 1024)
//   - Preserves bit-exact OS4_B32_16 weights (4.50b), RHT-64 INT8/64 dW (8.25b), saved x_col_payload (3.375b)

// =============================================================================
// 1. MXFP8 Device Primitives (UE8M0 blk-32 + SWIZZLE_32_4_4 + E4M3 Pack)
// =============================================================================

static __device__ __forceinline__ size_t swizzle_32_4_4_offset_final(int r, int c, int C_pad) {
    size_t tile_r = (size_t)(r >> 7);
    size_t in_r4  = (size_t)((r >> 5) & 3);
    size_t in_r32 = (size_t)(r & 31);
    size_t tile_c = (size_t)(c >> 2);
    size_t in_c4  = (size_t)(c & 3);
    return tile_r * ((size_t)C_pad * 128ULL) + tile_c * 512ULL + in_r32 * 16ULL + in_r4 * 4ULL + in_c4;
}

static __device__ __forceinline__ void compute_mxfp8_ue8m0_scale_final(
    float amax32, uint32_t& out_e, float& out_inv_s)
{
    if (!(amax32 > 0.0f) || !isfinite(amax32)) {
        out_e = 127u;
        out_inv_s = 0.0f;
        return;
    }
    float req = amax32 * (1.0f / 448.0f);
    uint32_t u = __float_as_uint(req);
    uint32_t e = (u + 0x007FFFFFu) >> 23;
    if (e < 1u) e = 1u;
    if (e > 253u) e = 253u;
    out_e = e;
    out_inv_s = __uint_as_float((254u - e) << 23);
}

static __device__ __forceinline__ uint2 pack8_f32_to_e4m3_u2_final(const float v[8], float inv_s) {
    uint16_t h0 = cvt_f32x2_to_e4m3x2_rtn(v[0] * inv_s, v[1] * inv_s);
    uint16_t h1 = cvt_f32x2_to_e4m3x2_rtn(v[2] * inv_s, v[3] * inv_s);
    uint16_t h2 = cvt_f32x2_to_e4m3x2_rtn(v[4] * inv_s, v[5] * inv_s);
    uint16_t h3 = cvt_f32x2_to_e4m3x2_rtn(v[6] * inv_s, v[7] * inv_s);
    return make_uint2((uint32_t)h0 | ((uint32_t)h1 << 16), (uint32_t)h2 | ((uint32_t)h3 << 16));
}

// Exact zero-bias E4M3 stochastic rounding across full [0, 448] range incl. subnormals (2^-9 quantum)!
static __device__ __forceinline__ float sr_f32_to_e4m3_val_final(float x, uint32_t r20) {
    uint32_t xb  = __float_as_uint(x);
    uint32_t sgn = xb & 0x80000000u;
    float ax     = fminf(__uint_as_float(xb & 0x7FFFFFFFu), 448.0f);
    bool sub     = (ax < 0.015625f);
    float z      = sub ? (ax + 0.015625f) : ax;
    uint32_t zb  = (__float_as_uint(z) + r20) & 0xFFF00000u;
    float q      = __uint_as_float(zb) - (sub ? 0.015625f : 0.0f);
    return __uint_as_float(__float_as_uint(q) | sgn);
}

static __device__ __forceinline__ uint2 pack8_f32_to_e4m3_sr_u2_final(
    const float v[8], float inv_s, uint32_t rng_key, uint32_t idx_base)
{
    uint32_t h0 = fmix32_final(rng_key ^ ((idx_base + 0u) * 0x9E3779B9u));
    uint32_t h1 = fmix32_final(rng_key ^ ((idx_base + 1u) * 0x9E3779B9u));
    uint32_t h2 = fmix32_final(rng_key ^ ((idx_base + 2u) * 0x9E3779B9u));
    uint32_t h3 = fmix32_final(rng_key ^ ((idx_base + 3u) * 0x9E3779B9u));
    uint16_t p0 = cvt_f32x2_to_e4m3x2_rtn(
        sr_f32_to_e4m3_val_final(v[0] * inv_s, (h0 & 0xFFFFu) << 4),
        sr_f32_to_e4m3_val_final(v[1] * inv_s, (h0 >> 16) << 4));
    uint16_t p1 = cvt_f32x2_to_e4m3x2_rtn(
        sr_f32_to_e4m3_val_final(v[2] * inv_s, (h1 & 0xFFFFu) << 4),
        sr_f32_to_e4m3_val_final(v[3] * inv_s, (h1 >> 16) << 4));
    uint16_t p2 = cvt_f32x2_to_e4m3x2_rtn(
        sr_f32_to_e4m3_val_final(v[4] * inv_s, (h2 & 0xFFFFu) << 4),
        sr_f32_to_e4m3_val_final(v[5] * inv_s, (h2 >> 16) << 4));
    uint16_t p3 = cvt_f32x2_to_e4m3x2_rtn(
        sr_f32_to_e4m3_val_final(v[6] * inv_s, (h3 & 0xFFFFu) << 4),
        sr_f32_to_e4m3_val_final(v[7] * inv_s, (h3 >> 16) << 4));
    return make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
}

static __device__ __forceinline__ uint16_t cvt_f16x2_to_e4m3x2_fast_final(__half2 h) {
    uint32_t u = *reinterpret_cast<const uint32_t*>(&h);
    uint16_t packed = 0;
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(packed) : "r"(u));
    return packed;
}

// Zero-shuffle, zero-FSEL FP16x2 unnormalized RHT-16 (exact H_16 * diag(s) on 8 x __half2!)
static __device__ __forceinline__ void rht16_half2_unnorm_final(__half2 h[8]) {
    uint32_t* hu = reinterpret_cast<uint32_t*>(h);
    hu[0] ^= 0x80000000u;
    hu[1] ^= 0x00008000u;
    hu[3] ^= 0x00008000u;
    hu[4] ^= 0x00008000u;
    hu[5] ^= 0x80008000u;
    hu[6] ^= 0x80000000u;

    #define _RHT16_H2_S12_FINAL(A, B) { \
        uint32_t ua = hu[A], ub = hu[B]; \
        uint32_t ev = __byte_perm(ua, ub, 0x5410); \
        uint32_t od = __byte_perm(ua, ub, 0x7632); \
        __half2 s_add = __hadd2(*reinterpret_cast<__half2*>(&ev), *reinterpret_cast<__half2*>(&od)); \
        __half2 s_sub = __hsub2(*reinterpret_cast<__half2*>(&ev), *reinterpret_cast<__half2*>(&od)); \
        uint32_t uadd = *reinterpret_cast<uint32_t*>(&s_add); \
        uint32_t usub = *reinterpret_cast<uint32_t*>(&s_sub); \
        uint32_t p0 = __byte_perm(uadd, usub, 0x5410); \
        uint32_t p1 = __byte_perm(uadd, usub, 0x7632); \
        h[A] = __hadd2(*reinterpret_cast<__half2*>(&p0), *reinterpret_cast<__half2*>(&p1)); \
        h[B] = __hsub2(*reinterpret_cast<__half2*>(&p0), *reinterpret_cast<__half2*>(&p1)); \
    }
    _RHT16_H2_S12_FINAL(0, 1);
    _RHT16_H2_S12_FINAL(2, 3);
    _RHT16_H2_S12_FINAL(4, 5);
    _RHT16_H2_S12_FINAL(6, 7);
    #undef _RHT16_H2_S12_FINAL

    {
        __half2 a0 = h[0], b0 = h[2], a1 = h[1], b1 = h[3];
        h[0] = __hadd2(a0, b0); h[2] = __hsub2(a0, b0);
        h[1] = __hadd2(a1, b1); h[3] = __hsub2(a1, b1);
        __half2 a2 = h[4], b2 = h[6], a3 = h[5], b3 = h[7];
        h[4] = __hadd2(a2, b2); h[6] = __hsub2(a2, b2);
        h[5] = __hadd2(a3, b3); h[7] = __hsub2(a3, b3);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        __half2 a = h[k], b = h[k + 4];
        h[k] = __hadd2(a, b);
        h[k + 4] = __hsub2(a, b);
    }
}

static __device__ __forceinline__ uint4 pack8_half2_to_e4m3_u4_final(const __half2 h[8], __half2 qm2) {
    uint4 out;
    out.x = (uint32_t)cvt_f16x2_to_e4m3x2_fast_final(__hmul2(h[0], qm2))
          | ((uint32_t)cvt_f16x2_to_e4m3x2_fast_final(__hmul2(h[1], qm2)) << 16);
    out.y = (uint32_t)cvt_f16x2_to_e4m3x2_fast_final(__hmul2(h[2], qm2))
          | ((uint32_t)cvt_f16x2_to_e4m3x2_fast_final(__hmul2(h[3], qm2)) << 16);
    out.z = (uint32_t)cvt_f16x2_to_e4m3x2_fast_final(__hmul2(h[4], qm2))
          | ((uint32_t)cvt_f16x2_to_e4m3x2_fast_final(__hmul2(h[5], qm2)) << 16);
    out.w = (uint32_t)cvt_f16x2_to_e4m3x2_fast_final(__hmul2(h[6], qm2))
          | ((uint32_t)cvt_f16x2_to_e4m3x2_fast_final(__hmul2(h[7], qm2)) << 16);
    return out;
}

static __device__ __forceinline__ void rht16_thread16_unnorm_final(float v[16]) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        if ((kRHT16_NEG_V12 >> j) & 1u) v[j] = -v[j];
    }
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 16; j += 4) {
        float a0 = v[j + 0], b0 = v[j + 2]; v[j + 0] = a0 + b0; v[j + 2] = a0 - b0;
        float a1 = v[j + 1], b1 = v[j + 3]; v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 16; j += 8) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float a = v[j + k], b = v[j + k + 4];
            v[j + k] = a + b; v[j + k + 4] = a - b;
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float a = v[k], b = v[k + 8];
        v[k] = a + b; v[k + 8] = a - b;
    }
}

// =============================================================================
// 2. Kernel 17A (v40 0-SHFL Upgrade): OS4_B32_16 -> RHT-16 -> MXFP8 (E4M3 + UE8M0 SWIZZLE_32_4_4)
//    1 thread = 1 full 16-elem RHT-16 block (1 KB half2 SMEM-256 LUT, 1-SHFL amax32,
//    100% coalesced uint2 loads & uint4 stores, 4 CTAs/SM, 0 spills!)
// =============================================================================

__global__ __launch_bounds__(256, 4) void os4_dequant_rht16_mxfp8_final_kernel(
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ w_scale_fp16,
    const float* __restrict__ d_nf4,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int O, int K, int C_pad)
{
    alignas(16) __shared__ __half2 lut2_smem[256];
    const int tid = (int)threadIdx.x;
    lut2_smem[tid] = __floats2half2_rn(__ldg(d_nf4 + (tid & 15)), __ldg(d_nf4 + (tid >> 4)));
    __syncthreads();

    const int k_sf_blks     = K >> 4; // even since K % 32 == 0
    const uint64_t n_blk16  = (uint64_t)O * (uint64_t)k_sf_blks;
    const uint64_t n_loop   = (n_blk16 + 31ULL) & ~31ULL; // warp-uniform bound for xor-1 sync
    const uint64_t start    = (uint64_t)blockIdx.x * 256ULL + (uint64_t)tid;
    const uint64_t stride   = (uint64_t)gridDim.x * 256ULL;

    for (uint64_t blk16 = start; blk16 < n_loop; blk16 += stride) {
        const bool active = (blk16 < n_blk16);
        __half2 h[8];
        float sc = 0.0f;
        float amax16 = 0.0f;

        if (active) {
            const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(w_packed + blk16 * 8ULL));
            sc = __half2float(__ldg(w_scale_fp16 + (blk16 >> 1)));
            h[0] = lut2_smem[raw8.x & 0xFFu];
            h[1] = lut2_smem[(raw8.x >> 8) & 0xFFu];
            h[2] = lut2_smem[(raw8.x >> 16) & 0xFFu];
            h[3] = lut2_smem[(raw8.x >> 24) & 0xFFu];
            h[4] = lut2_smem[raw8.y & 0xFFu];
            h[5] = lut2_smem[(raw8.y >> 8) & 0xFFu];
            h[6] = lut2_smem[(raw8.y >> 16) & 0xFFu];
            h[7] = lut2_smem[(raw8.y >> 24) & 0xFFu];

            rht16_half2_unnorm_final(h);

            __half2 hm = __habs2(h[0]);
            #pragma unroll
            for (int k = 1; k < 8; ++k) hm = __hmax2(hm, __habs2(h[k]));
            float2 fm = __half22float2(hm);
            amax16 = fmaxf(fm.x, fm.y) * (0.25f * fabsf(sc));
        }

        // Single warp shuffle pairs (blk16 & ~1, blk16 | 1) into exact MXFP8 blk-32 amax32!
        const float amax32 = fmaxf(amax16, __shfl_xor_sync(0xFFFFFFFFu, amax16, 1));
        if (active) {
            uint32_t e_w;
            float inv_Ew;
            compute_mxfp8_ue8m0_scale_final(amax32, e_w, inv_Ew);
            const float qm = 0.25f * sc * inv_Ew;
            uint4 v4;
            if (fabsf(qm) <= 32768.0f) {
                v4 = pack8_half2_to_e4m3_u4_final(h, __float2half2_rn(qm));
            } else {
                float vf[16];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float2 f = __half22float2(h[k]);
                    vf[2 * k + 0] = f.x;
                    vf[2 * k + 1] = f.y;
                }
                uint2 p0 = pack8_f32_to_e4m3_u2_final(vf, qm);
                uint2 p1 = pack8_f32_to_e4m3_u2_final(vf + 8, qm);
                v4 = make_uint4(p0.x, p0.y, p1.x, p1.y);
            }
            *reinterpret_cast<uint4*>(out_fp8 + blk16 * 16ULL) = v4;
            if ((blk16 & 1ULL) == 0ULL) {
                const int row = (int)(blk16 / (uint64_t)k_sf_blks);
                const int kb32 = (int)((blk16 - (uint64_t)row * (uint64_t)k_sf_blks) >> 1);
                out_sf[swizzle_32_4_4_offset_final(row, kb32, C_pad)] = (uint8_t)e_w;
            }
        }
    }
}

// =============================================================================
// 3. Kernel 17B (v40 0-SHFL Upgrade): OS4_B32_16 -> SMEM Transpose -> RHT-16 -> MXFP8 (Dgrad Weight!)
//    64(O) x 64(K) tile: 1 KB half2 SMEM-256 LUT + bank-free swizzled smem_bf[64][66] (9.5 KB -> 4 CTAs/SM),
//    1 thread = 1 full 16-elem column RHT-16 + 1-SHFL amax32 + exact unbiased E4M3 SR + uint4 STG.128!
// =============================================================================

__global__ __launch_bounds__(256, 4) void os4_dequant_transpose_rht16_mxfp8_final_kernel(
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ w_scale_fp16,
    const float* __restrict__ d_nf4,
    uint8_t* __restrict__ w_t_fp8,   // [K, O_pad] E4M3
    uint8_t* __restrict__ w_t_sf,    // [round_up(K,128), C_pad_o] UE8M0 SWIZZLE_32_4_4
    int O, int O_pad, int K, int C_pad_o, uint32_t sr_key,
    const uint32_t* __restrict__ d_rng_step)
{
    alignas(16) __shared__ __half2 lut2_smem[256];
    alignas(16) __shared__ __nv_bfloat16 smem[64][66];

    const int tid = (int)threadIdx.x;
    lut2_smem[tid] = __floats2half2_rn(__ldg(d_nf4 + (tid & 15)), __ldg(d_nf4 + (tid >> 4)));
    __syncthreads();

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    sr_key ^= step_xor;

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int o0 = by * 64;
    const int k0 = bx * 64;
    const int n_kblks = K >> 5;

    // Phase 1: 256 threads decode 64(O) x 64(K) = 256 blk-16s (1 uint2/thread, 0 SHFL, 0 bank conflicts!)
    {
        const int r_loc  = tid >> 2; // 0..63
        const int kb_loc = tid & 3;  // 0..3 (16 K-cols each)
        const int o_row  = o0 + r_loc;
        const int k_col0 = k0 + kb_loc * 16;
        const int swz_xor = (r_loc >> 4) * 8;

        if (o_row < O && k_col0 < K) {
            const uint64_t blk16 = (uint64_t)o_row * (uint64_t)(K >> 4) + (uint64_t)(k_col0 >> 4);
            const uint2 raw8     = __ldg(reinterpret_cast<const uint2*>(w_packed + blk16 * 8ULL));
            const float sc       = __half2float(__ldg(w_scale_fp16 + (uint64_t)o_row * (uint64_t)n_kblks + (uint64_t)(k_col0 >> 5)));
            const uint32_t u0 = raw8.x, u1 = raw8.y;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(lut2_smem[(u0 >> (j * 8)) & 0xFFu]);
                const int c_swz = (kb_loc * 16 + j * 2) ^ swz_xor;
                *reinterpret_cast<__nv_bfloat162*>(&smem[r_loc][c_swz]) =
                    __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(lut2_smem[(u1 >> (j * 8)) & 0xFFu]);
                const int c_swz = (kb_loc * 16 + 8 + j * 2) ^ swz_xor;
                *reinterpret_cast<__nv_bfloat162*>(&smem[r_loc][c_swz]) =
                    __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
            }
        } else {
            const __nv_bfloat162 z2 = __float22bfloat162_rn(make_float2(0.0f, 0.0f));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_swz = (kb_loc * 16 + j * 2) ^ swz_xor;
                *reinterpret_cast<__nv_bfloat162*>(&smem[r_loc][c_swz]) = z2;
            }
        }
    }
    __syncthreads();

    // Phase 2: 256 threads transpose 64(K) x 4(ob16) -> FP32 in-thread RHT-16 + 1-SHFL amax32 + SR E4M3 + STG.128!
    {
        const int k_loc  = tid >> 2; // 0..63
        const int ob_loc = tid & 3;  // 0..3 (16 O-cols each; pairs (0,1) & (2,3) form blk-32!)
        const int k_row  = k0 + k_loc;
        const int o_col0 = o0 + ob_loc * 16;
        const bool active = (k_row < K && o_col0 < O_pad);
        const int c_swz   = k_loc ^ (ob_loc * 8);

        float v[16];
        float amax16 = 0.0f;
        if (active) {
            const int r_base = ob_loc * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                v[j] = __bfloat162float(smem[r_base + j][c_swz]);
            }
            rht16_thread16_unnorm_final(v);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                v[j] *= 0.25f;
                amax16 = fmaxf(amax16, fabsf(v[j]));
            }
        }
        const float amax32 = fmaxf(amax16, __shfl_xor_sync(0xFFFFFFFFu, amax16, 1));
        if (active) {
            uint32_t e_w;
            float inv_Ew;
            compute_mxfp8_ue8m0_scale_final(amax32, e_w, inv_Ew);
            const uint32_t idx_base = ((uint32_t)k_row * (uint32_t)O_pad + (uint32_t)o_col0) >> 1;
            uint2 p0 = pack8_f32_to_e4m3_sr_u2_final(v, inv_Ew, sr_key, idx_base);
            uint2 p1 = pack8_f32_to_e4m3_sr_u2_final(v + 8, inv_Ew, sr_key, idx_base + 4u);
            *reinterpret_cast<uint4*>(w_t_fp8 + (size_t)k_row * (size_t)O_pad + (size_t)o_col0) =
                make_uint4(p0.x, p0.y, p1.x, p1.y);
            if ((ob_loc & 1) == 0) {
                w_t_sf[swizzle_32_4_4_offset_final(k_row, o_col0 >> 5, C_pad_o)] = (uint8_t)e_w;
            }
        }
    }
}

// =============================================================================
// 4. Kernel 17C: Dual Row & Column RHT-16 Sym-INT4 -> MXFP8 (Fprop X & Bwd dY!)
//    - Exact 2x blk-16 Sym-INT4 -> 1x blk-32 E4M3 + UE8M0 (Host alpha = 1.0f!)
//    - COL_PACKED_U4=true  (Fprop X): exact bit-identical saved x_col_payload!
//    - COL_PACKED_U4=false (Bwd dY):  ZERO-BARRIER 4-lane-per-col uint4 dY_col_fp8 + dY_col_sf!
// =============================================================================

template <bool SR_ROW, bool EMIT_COL, bool COL_PACKED_U4>
__global__ __launch_bounds__(256, 4) void rht16_dual_symint4_mxfp8_64x64_final_kernel(
    const __nv_bfloat16* __restrict__ A,
    int M, int D, int M_pad, int D_pad,
    int C_pad_row, int C_pad_col,
    const float* __restrict__ d_amax_2,
    uint8_t* __restrict__ A_row_fp8,      // [M_pad, D_pad] E4M3
    uint8_t* __restrict__ A_row_sf,       // [R_pad_m, C_pad_row] UE8M0 SWIZZLE_32_4_4
    uint8_t* __restrict__ col_out_u8,     // [D, M_pad/2] if COL_PACKED_U4 else [D_pad, M_pad] E4M3
    uint8_t* __restrict__ col_sc_or_sf,   // [D, M_pad/16] if COL_PACKED_U4 else [R_pad_d, C_pad_col] UE8M0
    float* __restrict__ col_sdec_out,     // [1] if COL_PACKED_U4
    uint32_t row_rng_key,
    uint32_t col_rng_key,
    const uint32_t* __restrict__ d_rng_step)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][64];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    row_rng_key ^= step_xor;
    col_rng_key ^= step_xor;

    const float amax_row     = d_amax_2[0];
    const float s_dec_row    = amax_row * (1.0f / 448.0f);
    const bool zero_row      = !(amax_row > 0.0f);
    const float inv_sdec_row = (s_dec_row > 0.0f) ? (1.0f / fmaxf(s_dec_row, 1e-38f)) : 0.0f;

    float amax_col = 0.0f, s_dec_col = 0.0f, inv_sdec_col = 0.0f;
    bool zero_col = true;
    if constexpr (EMIT_COL) {
        amax_col     = d_amax_2[1];
        s_dec_col    = amax_col * (1.0f / 448.0f);
        zero_col     = !(amax_col > 0.0f);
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
    const int tid      = (int)threadIdx.x;
    const int c8       = (tid & 7) * 8;
    const int r_base   = tid >> 3;
    const int half_idx = tid & 1;
    const bool fast_vec_in = ((D & 7) == 0) && ((((uintptr_t)A) & 15ULL) == 0ULL);

    // Phase 1: Load 64x64 -> swizzled SMEM + emit Row RHT-16 Sym-INT4 -> MXFP8 blk-32!
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int row    = m0 + r_loc;
        const int col    = d0 + c8;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);
        float v[8];

        if (row < M && (col + 7) < D && fast_vec_in) {
            uint4 raw = *reinterpret_cast<const uint4*>(A + (size_t)row * (size_t)D + (size_t)col);
            if constexpr (EMIT_COL) {
                *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8_swz]) = raw;
            }
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            v[0]=f0.x; v[1]=f0.y; v[2]=f1.x; v[3]=f1.y; v[4]=f2.x; v[5]=f2.y; v[6]=f3.x; v[7]=f3.y;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int cc = col + j;
                __nv_bfloat16 bv = (row < M && cc < D) ? A[(size_t)row * (size_t)D + (size_t)cc] : __float2bfloat16(0.0f);
                if constexpr (EMIT_COL) {
                    smem_bf[r_loc][c8_swz + j] = bv;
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
            if constexpr (SR_ROW) sc_u8 = ceil_ue4m3_u8_final_dev(sc_in);
            else                  sc_u8 = cvt_f32_to_ue4m3(sc_in);
        }
        float eff     = cvt_ue4m3_to_f32(sc_u8) * s_dec_row;
        float inv_eff = (eff > 0.0f) ? (1.0f / fmaxf(eff, 1e-38f)) : 0.0f;
        float dq_step = eff * (1.0f / 7.0f);

        float dq[8];
        float dq_max8 = 0.0f;
        if constexpr (SR_ROW) {
            uint32_t ebase = ((uint32_t)row * (uint32_t)D + (uint32_t)col) >> 1;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t h = fmix32_final(row_rng_key ^ ((ebase + (uint32_t)p) * 0x9E3779B9u));
                float u0 = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                float u1 = (float)(h >> 16) * (1.0f / 65536.0f);
                float xn0 = fminf(fmaxf(v[2*p + 0] * inv_eff, -1.0f), 1.0f);
                float xn1 = fminf(fmaxf(v[2*p + 1] * inv_eff, -1.0f), 1.0f);
                float d0  = fminf(fmaxf(floorf(xn0 * 7.0f + u0), -7.0f), 7.0f) * dq_step;
                float d1  = fminf(fmaxf(floorf(xn1 * 7.0f + u1), -7.0f), 7.0f) * dq_step;
                dq[2*p + 0] = d0; dq[2*p + 1] = d1;
                dq_max8 = fmaxf(dq_max8, fmaxf(fabsf(d0), fabsf(d1)));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xn = fminf(fmaxf(v[j] * inv_eff, -1.0f), 1.0f);
                float q  = fminf(fmaxf(rintf(xn * 7.0f), -7.0f), 7.0f);
                float d  = q * dq_step;
                dq[j]    = d;
                dq_max8  = fmaxf(dq_max8, fabsf(d));
            }
        }

        // 4 adjacent lanes (tid & 3) = 1 exact MXFP8 blk-32 (= 2 Sym-INT4 blk-16!)
        float amax32 = grp4_max_final(dq_max8);
        uint32_t e_r;
        float inv_Er;
        compute_mxfp8_ue8m0_scale_final(amax32, e_r, inv_Er);

        if (row < M_pad && col < D_pad) {
            uint2 out2;
            if constexpr (SR_ROW) {
                uint32_t sr_idx = ((uint32_t)row * (uint32_t)(D_pad >> 1)) + (uint32_t)(col >> 1);
                out2 = pack8_f32_to_e4m3_sr_u2_final(dq, inv_Er, row_rng_key ^ 0x5A5A5A5Au, sr_idx);
            } else {
                out2 = pack8_f32_to_e4m3_u2_final(dq, inv_Er);
            }
            *reinterpret_cast<uint2*>(A_row_fp8 + (size_t)row * (size_t)D_pad + (size_t)col) = out2;
            if ((tid & 3) == 0) {
                A_row_sf[swizzle_32_4_4_offset_final(row, col >> 5, C_pad_row)] = (uint8_t)e_r;
            }
        }
    }

    // Phase 2: Column RHT-16 Sym-INT4 SR
    if constexpr (EMIT_COL) {
        __syncthreads();
        if constexpr (COL_PACKED_U4) {
            // Exact bit-identical saved x_col_payload!
            const int mb    = tid >> 6;
            const int d_loc = tid & 63;
            const int m_off = mb * 16;
            const int col_g = d0 + d_loc;
            const int d_swz = d_loc ^ (mb * 8);

            float vc[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(smem_bf[m_off + k][d_swz]);
            rht16_unscaled_reg_final(vc);

            float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
            float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
            float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
            float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
            float amax16 = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;

            uint8_t sc_u8   = zero_col ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_sdec_col);
            float eff       = cvt_ue4m3_to_f32(sc_u8) * s_dec_col;
            float inv_eff_q = (eff > 0.0f) ? (0.25f / fmaxf(eff, 1e-38f)) : 0.0f;
            uint32_t cbase  = ((uint32_t)col_g * (uint32_t)M_pad + (uint32_t)(m0 + m_off)) >> 1;

            uint32_t w0 = 0u, w1 = 0u;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t h = fmix32_final(col_rng_key ^ ((cbase + (uint32_t)p) * 0x9E3779B9u));
                float u0 = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                float u1 = (float)(h >> 16) * (1.0f / 65536.0f);
                int q0 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[2*p+0] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u0), -7.0f), 7.0f) + 7;
                int q1 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[2*p+1] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u1), -7.0f), 7.0f) + 7;
                w0 |= ((uint32_t)(q0 & 0x0F)) << ((2*p + 0) * 4);
                w0 |= ((uint32_t)(q1 & 0x0F)) << ((2*p + 1) * 4);
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t h = fmix32_final(col_rng_key ^ ((cbase + 4u + (uint32_t)p) * 0x9E3779B9u));
                float u0 = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                float u1 = (float)(h >> 16) * (1.0f / 65536.0f);
                int q0 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[8 + 2*p+0] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u0), -7.0f), 7.0f) + 7;
                int q1 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[8 + 2*p+1] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u1), -7.0f), 7.0f) + 7;
                w1 |= ((uint32_t)(q0 & 0x0F)) << ((2*p + 0) * 4);
                w1 |= ((uint32_t)(q1 & 0x0F)) << ((2*p + 1) * 4);
            }
            *reinterpret_cast<uint2*>(&col_pack[d_loc][mb * 2]) = make_uint2(w0, w1);
            sf_pack[d_loc][mb] = sc_u8;
            __syncthreads();

            const int n_m_blks = M_pad >> 4;
            if (tid < 128) {
                const int r_loc = tid >> 1;
                const int v4    = tid & 1;
                const int cg    = d0 + r_loc;
                if (cg < D && (m0 + v4 * 32) < M_pad) {
                    uint4 qv = *reinterpret_cast<const uint4*>(&col_pack[r_loc][v4 * 4]);
                    *reinterpret_cast<uint4*>(col_out_u8 + (size_t)cg * (size_t)(M_pad >> 1) + (size_t)(m0 >> 1) + (size_t)(v4 * 16)) = qv;
                }
            } else if (tid < 192) {
                const int r_loc = tid - 128;
                const int cg    = d0 + r_loc;
                if (cg < D) {
                    const int mb0 = m0 >> 4;
                    if ((mb0 + 4) <= n_m_blks && (n_m_blks & 3) == 0 && ((((uintptr_t)col_sc_or_sf) & 3ULL) == 0ULL)) {
                        uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&sf_pack[r_loc][0]);
                        *reinterpret_cast<uint32_t*>(col_sc_or_sf + (size_t)cg * (size_t)n_m_blks + (size_t)mb0) = sf4;
                    } else {
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            if (mb0 + s < n_m_blks) col_sc_or_sf[(size_t)cg * (size_t)n_m_blks + (size_t)(mb0 + s)] = sf_pack[r_loc][s];
                        }
                    }
                }
            }
        } else {
            // ZERO-BARRIER 4-lane-per-col MXFP8 emitter for Bwd dY_col_fp8 [D_pad, M_pad]!
            // Adjacent lanes (mb=0,1) and (mb=2,3) own the 2 blk-16 halves of each blk-32!
            const int d_loc = tid >> 2;  // 0..63
            const int mb    = tid & 3;   // 0..3
            const int m_off = mb * 16;
            const int col_g = d0 + d_loc;
            const int m_g   = m0 + m_off;
            const int d_swz = d_loc ^ (mb * 8);

            float dq16[16];
            float a16 = 0.0f;
            if (col_g < D && m_g < M_pad) {
                float vc[16];
                #pragma unroll
                for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(smem_bf[m_off + k][d_swz]);
                rht16_unscaled_reg_final(vc);

                float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
                float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
                float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
                float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
                float amax16 = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;

                uint8_t sc_u8   = zero_col ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_sdec_col);
                float eff       = cvt_ue4m3_to_f32(sc_u8) * s_dec_col;
                float inv_eff_q = (eff > 0.0f) ? (0.25f / fmaxf(eff, 1e-38f)) : 0.0f;
                float dq_step   = eff * (1.0f / 7.0f);
                uint32_t cbase  = ((uint32_t)col_g * (uint32_t)M_pad + (uint32_t)m_g) >> 1;
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    uint32_t h = fmix32_final(col_rng_key ^ ((cbase + (uint32_t)p) * 0x9E3779B9u));
                    float u0 = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                    float u1 = (float)(h >> 16) * (1.0f / 65536.0f);
                    float d0 = fminf(fmaxf(floorf(fminf(fmaxf(vc[2*p+0] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u0), -7.0f), 7.0f) * dq_step;
                    float d1 = fminf(fmaxf(floorf(fminf(fmaxf(vc[2*p+1] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u1), -7.0f), 7.0f) * dq_step;
                    dq16[2*p+0] = d0; dq16[2*p+1] = d1;
                    a16 = fmaxf(a16, fmaxf(fabsf(d0), fabsf(d1)));
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 16; ++k) dq16[k] = 0.0f;
            }

            float a32 = fmaxf(a16, __shfl_xor_sync(0xFFFFFFFFu, a16, 1));
            uint32_t e_c;
            float inv_Ec;
            compute_mxfp8_ue8m0_scale_final(a32, e_c, inv_Ec);

            if (col_g < D_pad && m_g < M_pad) {
                uint32_t sr_idx = ((uint32_t)col_g * (uint32_t)(M_pad >> 1)) + (uint32_t)(m_g >> 1);
                uint32_t sr_k   = col_rng_key ^ 0xA5A5A5A5u;
                uint2 lo2 = pack8_f32_to_e4m3_sr_u2_final(&dq16[0], inv_Ec, sr_k, sr_idx);
                uint2 hi2 = pack8_f32_to_e4m3_sr_u2_final(&dq16[8], inv_Ec, sr_k, sr_idx + 4u);
                *reinterpret_cast<uint4*>(col_out_u8 + (size_t)col_g * (size_t)M_pad + (size_t)m_g) =
                    make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
                if ((mb & 1) == 0) {
                    col_sc_or_sf[swizzle_32_4_4_offset_final(col_g, m_g >> 5, C_pad_col)] = (uint8_t)e_c;
                }
            }
        }
    }
}

// =============================================================================
// 5. Kernel 17D: Saved Sym-INT4 x_col_payload -> MXFP8 (E4M3 + UE8M0) for Wgrad
//    2 adjacent threads = 1 blk-32 (= 2 blk-16 Sym-INT4). 0 B SMEM, 128-bit STG.E.128!
// =============================================================================

__global__ __launch_bounds__(256, 4) void dequant_symint4_to_mxfp8_final_kernel(
    const uint8_t* __restrict__ packed_u8,  // [K, M_pad/2]
    const uint8_t* __restrict__ scale_u8,   // [K, M_pad/16]
    const float* __restrict__ s_dec_f32,    // [1]
    uint8_t* __restrict__ out_fp8,          // [K, M_pad] E4M3
    uint8_t* __restrict__ out_sf,           // [round_up(K,128), C_pad] UE8M0 SWIZZLE_32_4_4
    int K, int M_pad, int C_pad, uint32_t sr_key,
    const uint32_t* __restrict__ d_rng_step)
{
    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    sr_key ^= step_xor;
    const float s_dec     = s_dec_f32[0];
    const int n_b16_row   = M_pad >> 4; // always even (M_pad % 32 == 0)
    const uint64_t total  = (uint64_t)K * (uint64_t)n_b16_row;
    const uint64_t tid    = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * 256ULL;

    for (uint64_t blk16 = tid; blk16 < total; blk16 += stride) {
        const float eff  = cvt_ue4m3_to_f32(scale_u8[blk16]) * s_dec;
        const float step = eff * (1.0f / 7.0f);
        const uint2 p2   = *reinterpret_cast<const uint2*>(packed_u8 + blk16 * 8ULL);

        float val[16];
        int max_aq = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = (int)((p2.x >> (i * 4)) & 0x0Fu) - 7;
            max_aq = max(max_aq, abs(q));
            val[i] = (float)q * step;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = (int)((p2.y >> (i * 4)) & 0x0Fu) - 7;
            max_aq = max(max_aq, abs(q));
            val[8 + i] = (float)q * step;
        }
        const float a16 = (float)max_aq * step;
        const float a32 = fmaxf(a16, __shfl_xor_sync(0xFFFFFFFFu, a16, 1));
        uint32_t e_c;
        float inv_Ec;
        compute_mxfp8_ue8m0_scale_final(a32, e_c, inv_Ec);

        uint32_t sr_idx = (uint32_t)(blk16 * 8ULL);
        uint2 lo2 = pack8_f32_to_e4m3_sr_u2_final(&val[0], inv_Ec, sr_key, sr_idx);
        uint2 hi2 = pack8_f32_to_e4m3_sr_u2_final(&val[8], inv_Ec, sr_key, sr_idx + 4u);
        *reinterpret_cast<uint4*>(out_fp8 + blk16 * 16ULL) = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);

        if ((blk16 & 1ULL) == 0ULL) {
            const int row  = (int)(blk16 / (uint64_t)n_b16_row);
            const int b32  = (int)((blk16 - (uint64_t)row * (uint64_t)n_b16_row) >> 1);
            out_sf[swizzle_32_4_4_offset_final(row, b32, C_pad)] = (uint8_t)e_c;
        }
    }
}

// =============================================================================
// 6. Kernel 17E: Pre-GEMM SwiGLU E2M1 4/6 -> MXFP8 X_row_fp8 + Saved x_col_payload
// =============================================================================

template <bool EMIT_COL>
__global__ __launch_bounds__(256, 4) void swiglu_e2m1_rht16_mxfp8_emit_64x64_final_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int M, int D, int M_pad, int D_pad, int B_row, int C_pad_row,
    const float* __restrict__ d_amax_4,
    uint8_t* __restrict__ g_u8, uint8_t* __restrict__ g_sc, float* __restrict__ g_sdec,
    uint8_t* __restrict__ u_u8, uint8_t* __restrict__ u_sc, float* __restrict__ u_sdec,
    uint8_t* __restrict__ X_row_fp8,
    uint8_t* __restrict__ X_row_sf,
    uint8_t* __restrict__ x_col_u8,
    uint8_t* __restrict__ x_col_sc,
    float* __restrict__ x_col_sdec,
    uint32_t col_rng_key,
    const uint32_t* __restrict__ d_rng_step)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][64];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    col_rng_key ^= step_xor;

    const float amax_g = d_amax_4[0], s_dec_g = amax_g * (1.0f / 2688.0f);
    const float inv_sdec_g = (s_dec_g > 0.0f) ? (1.0f / fmaxf(s_dec_g, 1e-38f)) : 0.0f;
    const float amax_u = d_amax_4[1], s_dec_u = amax_u * (1.0f / 2688.0f);
    const float inv_sdec_u = (s_dec_u > 0.0f) ? (1.0f / fmaxf(s_dec_u, 1e-38f)) : 0.0f;
    const float amax_row = d_amax_4[2], s_dec_row = amax_row * (1.0f / 448.0f);
    const bool zero_row = !(amax_row > 0.0f);
    const float inv_sdec_row = (s_dec_row > 0.0f) ? (1.0f / fmaxf(s_dec_row, 1e-38f)) : 0.0f;

    float amax_col = 0.0f, s_dec_col = 0.0f, inv_sdec_col = 0.0f;
    bool zero_col = true;
    if constexpr (EMIT_COL) {
        amax_col = d_amax_4[3];
        s_dec_col = amax_col * (1.0f / 448.0f);
        zero_col = !(amax_col > 0.0f);
        inv_sdec_col = (s_dec_col > 0.0f) ? (1.0f / fmaxf(s_dec_col, 1e-38f)) : 0.0f;
    }
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        if (g_sdec != nullptr) *g_sdec = s_dec_g;
        if (u_sdec != nullptr) *u_sdec = s_dec_u;
        if constexpr (EMIT_COL) {
            if (x_col_sdec != nullptr) *x_col_sdec = s_dec_col;
        }
    }

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64, d0 = bx * 64;
    const int tid = (int)threadIdx.x;
    const int c8 = (tid & 7) * 8, r_base = tid >> 3, half_idx = tid & 1;
    const bool fast_vec_in = ((D & 7) == 0) && ((((uintptr_t)gate) & 15ULL) == 0ULL) && ((((uintptr_t)up) & 15ULL) == 0ULL);

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int row    = m0 + r_loc;
        const int col    = d0 + c8;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);
        float gv[8], uv[8], av[8];

        if (row < M && (col + 7) < D && fast_vec_in) {
            const size_t off = (size_t)row * (size_t)D + (size_t)col;
            uint4 rg = *reinterpret_cast<const uint4*>(gate + off);
            uint4 ru = *reinterpret_cast<const uint4*>(up + off);
            float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
            float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
            float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.z));
            float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.w));
            float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
            float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
            float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
            float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));
            gv[0]=g0.x; gv[1]=g0.y; gv[2]=g1.x; gv[3]=g1.y; gv[4]=g2.x; gv[5]=g2.y; gv[6]=g3.x; gv[7]=g3.y;
            uv[0]=u0.x; uv[1]=u0.y; uv[2]=u1.x; uv[3]=u1.y; uv[4]=u2.x; uv[5]=u2.y; uv[6]=u3.x; uv[7]=u3.y;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int cc = col + j;
                if (row < M && cc < D) {
                    const size_t idx = (size_t)row * (size_t)D + (size_t)cc;
                    gv[j] = __bfloat162float(gate[idx]);
                    uv[j] = __bfloat162float(up[idx]);
                } else {
                    gv[j] = 0.0f; uv[j] = 0.0f;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float a = (row < M && (col + j) < D) ? ((gv[j] / (1.0f + __expf(-gv[j]))) * uv[j]) : 0.0f;
            av[j] = __bfloat162float(__float2bfloat16_rn(a));
        }
        if constexpr (EMIT_COL) {
            uint4 sm_pack;
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.x) = __float22bfloat162_rn(make_float2(av[0], av[1]));
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.y) = __float22bfloat162_rn(make_float2(av[2], av[3]));
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.z) = __float22bfloat162_rn(make_float2(av[4], av[5]));
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.w) = __float22bfloat162_rn(make_float2(av[6], av[7]));
            *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8_swz]) = sm_pack;
            const int b32_col = col >> 5;
            emit_e2m1_blk32_4over6_grp4_final(gv, amax_g, s_dec_g, inv_sdec_g, row, b32_col, M, B_row, g_u8, g_sc);
            emit_e2m1_blk32_4over6_grp4_final(uv, amax_u, s_dec_u, inv_sdec_u, row, b32_col, M, B_row, u_u8, u_sc);
        }

        rht16_pair8_inwarp_final(av, half_idx);
        float amax8 = fmaxf(
            fmaxf(fmaxf(fabsf(av[0]), fabsf(av[1])), fmaxf(fabsf(av[2]), fabsf(av[3]))),
            fmaxf(fmaxf(fabsf(av[4]), fabsf(av[5])), fmaxf(fabsf(av[6]), fabsf(av[7]))));
        float amax16 = fmaxf(amax8, __shfl_xor_sync(0xFFFFFFFFu, amax8, 1));
        uint8_t sc_u8 = zero_row ? 0u : cvt_f32_to_ue4m3(amax16 * inv_sdec_row);
        float eff     = cvt_ue4m3_to_f32(sc_u8) * s_dec_row;
        float inv_eff = (eff > 0.0f) ? (1.0f / fmaxf(eff, 1e-38f)) : 0.0f;
        float dq_step = eff * (1.0f / 7.0f);

        float dq[8];
        float dq_max8 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xn = fminf(fmaxf(av[j] * inv_eff, -1.0f), 1.0f);
            float d  = fminf(fmaxf(rintf(xn * 7.0f), -7.0f), 7.0f) * dq_step;
            dq[j]    = d;
            dq_max8  = fmaxf(dq_max8, fabsf(d));
        }

        float amax32 = grp4_max_final(dq_max8);
        uint32_t e_r;
        float inv_Er;
        compute_mxfp8_ue8m0_scale_final(amax32, e_r, inv_Er);

        if (row < M_pad && col < D_pad) {
            uint2 out2 = pack8_f32_to_e4m3_u2_final(dq, inv_Er);
            *reinterpret_cast<uint2*>(X_row_fp8 + (size_t)row * (size_t)D_pad + (size_t)col) = out2;
            if ((tid & 3) == 0) {
                X_row_sf[swizzle_32_4_4_offset_final(row, col >> 5, C_pad_row)] = (uint8_t)e_r;
            }
        }
    }

    if constexpr (EMIT_COL) {
        __syncthreads();
        const int mb    = tid >> 6, d_loc = tid & 63, m_off = mb * 16;
        const int col_g = d0 + d_loc;
        const int d_swz = d_loc ^ (mb * 8);

        float vc[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(smem_bf[m_off + k][d_swz]);
        rht16_unscaled_reg_final(vc);

        float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
        float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
        float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
        float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
        float amax16 = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;

        uint8_t sc_u8   = zero_col ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_sdec_col);
        float eff       = cvt_ue4m3_to_f32(sc_u8) * s_dec_col;
        float inv_eff_q = (eff > 0.0f) ? (0.25f / fmaxf(eff, 1e-38f)) : 0.0f;
        uint32_t cbase  = (uint32_t)col_g * (uint32_t)M_pad + (uint32_t)(m0 + m_off);

        uint32_t w0 = 0u, w1 = 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xn = fminf(fmaxf(vc[k] * inv_eff_q, -1.0f), 1.0f);
            float u  = iid_u01_final(col_rng_key, cbase + (uint32_t)k);
            int qi   = (int)fminf(fmaxf(floorf(xn * 7.0f + u), -7.0f), 7.0f) + 7;
            w0 |= ((uint32_t)(qi & 0x0F)) << (k * 4);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xn = fminf(fmaxf(vc[8 + k] * inv_eff_q, -1.0f), 1.0f);
            float u  = iid_u01_final(col_rng_key, cbase + (uint32_t)(8 + k));
            int qi   = (int)fminf(fmaxf(floorf(xn * 7.0f + u), -7.0f), 7.0f) + 7;
            w1 |= ((uint32_t)(qi & 0x0F)) << (k * 4);
        }
        *reinterpret_cast<uint2*>(&col_pack[d_loc][mb * 2]) = make_uint2(w0, w1);
        sf_pack[d_loc][mb] = sc_u8;
        __syncthreads();

        const int n_m_blks = M_pad >> 4;
        if (tid < 128) {
            const int r_loc = tid >> 1, v4 = tid & 1, cg = d0 + r_loc;
            if (cg < D && (m0 + v4 * 32) < M_pad) {
                uint4 qv = *reinterpret_cast<const uint4*>(&col_pack[r_loc][v4 * 4]);
                *reinterpret_cast<uint4*>(x_col_u8 + (size_t)cg * (size_t)(M_pad >> 1) + (size_t)(m0 >> 1) + (size_t)(v4 * 16)) = qv;
            }
        } else if (tid < 192) {
            const int r_loc = tid - 128, cg = d0 + r_loc;
            if (cg < D) {
                const int mb0 = m0 >> 4;
                if ((mb0 + 4) <= n_m_blks && (n_m_blks & 3) == 0 && ((((uintptr_t)x_col_sc) & 3ULL) == 0ULL)) {
                    uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&sf_pack[r_loc][0]);
                    *reinterpret_cast<uint32_t*>(x_col_sc + (size_t)cg * (size_t)n_m_blks + (size_t)mb0) = sf4;
                } else {
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        if (mb0 + s < n_m_blks) x_col_sc[(size_t)cg * (size_t)n_m_blks + (size_t)(mb0 + s)] = sf_pack[r_loc][s];
                    }
                }
            }
        }
    }
}

// =============================================================================
// 7. Kernel 17F: Pre-GEMM FP8SavedRMSNorm -> MXFP8 X_row_fp8 + Saved x_col_payload
// =============================================================================

template <bool EMIT_COL, bool EMIT_NORM_BF16>
__global__ __launch_bounds__(256, 4) void rmsnorm_rht16_dual_mxfp8_64x64_final_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ rstd,
    int M, int H, int M_pad, int H_pad, int C_pad_row,
    const float* __restrict__ d_amax_2,
    __nv_bfloat16* __restrict__ norm_bf16_opt,
    uint8_t* __restrict__ X_row_fp8,
    uint8_t* __restrict__ X_row_sf,
    uint8_t* __restrict__ x_col_u8,
    uint8_t* __restrict__ x_col_sc,
    float* __restrict__ x_col_sdec,
    uint32_t col_rng_key,
    const uint32_t* __restrict__ d_rng_step,
    int zero_centered = 0)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][64];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    col_rng_key ^= step_xor;

    const float amax_row = d_amax_2[0], s_dec_row = amax_row * (1.0f / 448.0f);
    const bool zero_row  = !(amax_row > 0.0f);
    const float inv_sdec_row = (s_dec_row > 0.0f) ? (1.0f / fmaxf(s_dec_row, 1e-38f)) : 0.0f;

    float amax_col = 0.0f, s_dec_col = 0.0f, inv_sdec_col = 0.0f;
    bool zero_col = true;
    if constexpr (EMIT_COL) {
        amax_col     = d_amax_2[1];
        s_dec_col    = amax_col * (1.0f / 448.0f);
        zero_col     = !(amax_col > 0.0f);
        inv_sdec_col = (s_dec_col > 0.0f) ? (1.0f / fmaxf(s_dec_col, 1e-38f)) : 0.0f;
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && x_col_sdec != nullptr) {
            x_col_sdec[0] = s_dec_col;
        }
    }

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64, d0 = bx * 64;
    const int tid = (int)threadIdx.x;
    const int c8 = (tid & 7) * 8, r_base = tid >> 3, half_idx = tid & 1;
    const int col = d0 + c8;
    const bool fast_vec_in = ((H & 7) == 0) && ((((uintptr_t)X) & 15ULL) == 0ULL) && ((((uintptr_t)W) & 15ULL) == 0ULL);

    float wv[8];
    const float w_off = zero_centered ? 1.0f : 0.0f;
    if ((col + 7) < H && fast_vec_in) {
        uint4 rw = *reinterpret_cast<const uint4*>(W + col);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.w));
        wv[0]=f0.x+w_off; wv[1]=f0.y+w_off; wv[2]=f1.x+w_off; wv[3]=f1.y+w_off;
        wv[4]=f2.x+w_off; wv[5]=f2.y+w_off; wv[6]=f3.x+w_off; wv[7]=f3.y+w_off;
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) wv[j] = ((col + j) < H) ? (__bfloat162float(W[col + j]) + w_off) : 0.0f;
    }

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int row    = m0 + r_loc;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);
        const float rs   = (row < M) ? rstd[row] : 0.0f;
        float v[8];

        if (row < M && (col + 7) < H && fast_vec_in) {
            uint4 rx = *reinterpret_cast<const uint4*>(X + (size_t)row * (size_t)H + (size_t)col);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.w));
            v[0]=__bfloat162float(__float2bfloat16_rn(f0.x*rs*wv[0])); v[1]=__bfloat162float(__float2bfloat16_rn(f0.y*rs*wv[1]));
            v[2]=__bfloat162float(__float2bfloat16_rn(f1.x*rs*wv[2])); v[3]=__bfloat162float(__float2bfloat16_rn(f1.y*rs*wv[3]));
            v[4]=__bfloat162float(__float2bfloat16_rn(f2.x*rs*wv[4])); v[5]=__bfloat162float(__float2bfloat16_rn(f2.y*rs*wv[5]));
            v[6]=__bfloat162float(__float2bfloat16_rn(f3.x*rs*wv[6])); v[7]=__bfloat162float(__float2bfloat16_rn(f3.y*rs*wv[7]));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int cc = col + j;
                float y = (row < M && cc < H) ? (__bfloat162float(X[(size_t)row * (size_t)H + (size_t)cc]) * rs * wv[j]) : 0.0f;
                v[j] = __bfloat162float(__float2bfloat16_rn(y));
            }
        }
        if constexpr (EMIT_COL || EMIT_NORM_BF16) {
            uint4 sp;
            *reinterpret_cast<__nv_bfloat162*>(&sp.x) = __float22bfloat162_rn(make_float2(v[0], v[1]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.y) = __float22bfloat162_rn(make_float2(v[2], v[3]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.z) = __float22bfloat162_rn(make_float2(v[4], v[5]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.w) = __float22bfloat162_rn(make_float2(v[6], v[7]));
            if constexpr (EMIT_COL) *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8_swz]) = sp;
            if constexpr (EMIT_NORM_BF16) {
                if (row < M && (col + 7) < H && fast_vec_in) {
                    *reinterpret_cast<uint4*>(norm_bf16_opt + (size_t)row * (size_t)H + (size_t)col) = sp;
                } else if (row < M) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (col + j < H) norm_bf16_opt[(size_t)row * (size_t)H + (size_t)(col + j)] = __float2bfloat16_rn(v[j]);
                    }
                }
            }
        }

        rht16_pair8_inwarp_final(v, half_idx);
        float amax8 = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        float amax16  = fmaxf(amax8, __shfl_xor_sync(0xFFFFFFFFu, amax8, 1));
        uint8_t sc_u8 = zero_row ? 0u : cvt_f32_to_ue4m3(amax16 * inv_sdec_row);
        float eff     = cvt_ue4m3_to_f32(sc_u8) * s_dec_row;
        float inv_eff = (eff > 0.0f) ? (1.0f / fmaxf(eff, 1e-38f)) : 0.0f;
        float dq_step = eff * (1.0f / 7.0f);

        float dq[8];
        float dq_max8 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xn = fminf(fmaxf(v[j] * inv_eff, -1.0f), 1.0f);
            float d  = fminf(fmaxf(rintf(xn * 7.0f), -7.0f), 7.0f) * dq_step;
            dq[j]    = d;
            dq_max8  = fmaxf(dq_max8, fabsf(d));
        }

        float amax32 = grp4_max_final(dq_max8);
        uint32_t e_r;
        float inv_Er;
        compute_mxfp8_ue8m0_scale_final(amax32, e_r, inv_Er);

        if (row < M_pad && col < H_pad) {
            uint2 out2 = pack8_f32_to_e4m3_u2_final(dq, inv_Er);
            *reinterpret_cast<uint2*>(X_row_fp8 + (size_t)row * (size_t)H_pad + (size_t)col) = out2;
            if ((tid & 3) == 0) {
                X_row_sf[swizzle_32_4_4_offset_final(row, col >> 5, C_pad_row)] = (uint8_t)e_r;
            }
        }
    }

    if constexpr (EMIT_COL) {
        __syncthreads();
        const int mb    = tid >> 6, d_loc = tid & 63, m_off = mb * 16;
        const int col_g = d0 + d_loc;
        const int d_swz = d_loc ^ (mb * 8);

        float vc[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(smem_bf[m_off + k][d_swz]);
        rht16_unscaled_reg_final(vc);

        float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
        float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
        float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
        float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
        float amax16 = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;

        uint8_t sc_u8   = zero_col ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_sdec_col);
        float eff       = cvt_ue4m3_to_f32(sc_u8) * s_dec_col;
        float inv_eff_q = (eff > 0.0f) ? (0.25f / fmaxf(eff, 1e-38f)) : 0.0f;
        uint32_t cbase  = (uint32_t)col_g * (uint32_t)M_pad + (uint32_t)(m0 + m_off);

        uint32_t w0 = 0u, w1 = 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xn = fminf(fmaxf(vc[k] * inv_eff_q, -1.0f), 1.0f);
            float u  = iid_u01_final(col_rng_key, cbase + (uint32_t)k);
            int qi   = (int)fminf(fmaxf(floorf(xn * 7.0f + u), -7.0f), 7.0f) + 7;
            w0 |= ((uint32_t)(qi & 0x0F)) << (k * 4);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xn = fminf(fmaxf(vc[8 + k] * inv_eff_q, -1.0f), 1.0f);
            float u  = iid_u01_final(col_rng_key, cbase + (uint32_t)(8 + k));
            int qi   = (int)fminf(fmaxf(floorf(xn * 7.0f + u), -7.0f), 7.0f) + 7;
            w1 |= ((uint32_t)(qi & 0x0F)) << (k * 4);
        }
        *reinterpret_cast<uint2*>(&col_pack[d_loc][mb * 2]) = make_uint2(w0, w1);
        sf_pack[d_loc][mb] = sc_u8;
        __syncthreads();

        const int n_m_blks = M_pad >> 4;
        if (tid < 128) {
            const int r_loc = tid >> 1, v4 = tid & 1, cg = d0 + r_loc;
            if (cg < H && (m0 + v4 * 32) < M_pad) {
                uint4 qv = *reinterpret_cast<const uint4*>(&col_pack[r_loc][v4 * 4]);
                *reinterpret_cast<uint4*>(x_col_u8 + (size_t)cg * (size_t)(M_pad >> 1) + (size_t)(m0 >> 1) + (size_t)(v4 * 16)) = qv;
            }
        } else if (tid < 192) {
            const int r_loc = tid - 128, cg = d0 + r_loc;
            if (cg < H) {
                const int mb0 = m0 >> 4;
                if ((mb0 + 4) <= n_m_blks && (n_m_blks & 3) == 0 && ((((uintptr_t)x_col_sc) & 3ULL) == 0ULL)) {
                    uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&sf_pack[r_loc][0]);
                    *reinterpret_cast<uint32_t*>(x_col_sc + (size_t)cg * (size_t)n_m_blks + (size_t)mb0) = sf4;
                } else {
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        if (mb0 + s < n_m_blks) x_col_sc[(size_t)cg * (size_t)n_m_blks + (size_t)(mb0 + s)] = sf_pack[r_loc][s];
                    }
                }
            }
        }
    }
}

// =============================================================================
// 8. Kernels 17G/H/I: ChunkedInt8CrossEntropy Forward MXFP8 + Strided LSE + 2D Slice
// =============================================================================

// 1 warp (32 lanes) = 1 blk-32 (= half of INT8 blk-64) -> E4M3 + UE8M0 SWIZZLE_32_4_4!
__global__ __launch_bounds__(256, 4) void int8_blk64_to_mxfp8_final_kernel(
    const int8_t* __restrict__ w_int8,
    const __half* __restrict__ w_scale_fp16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int rows, int rows_pad, int cols, int C_pad)
{
    const int warp_in_cta = (int)threadIdx.x >> 5;
    const int lane        = (int)threadIdx.x & 31;
    const int k_blks32    = cols >> 5;
    const int k_blks64    = cols >> 6;
    const uint64_t total  = (uint64_t)rows_pad * (uint64_t)k_blks32;
    const uint64_t start  = (uint64_t)blockIdx.x * 8ULL + (uint64_t)warp_in_cta;
    const uint64_t stride = (uint64_t)gridDim.x * 8ULL;
    constexpr float kInv127 = 1.0f / 127.0f;

    for (uint64_t blk = start; blk < total; blk += stride) {
        const int r  = (int)(blk / (uint64_t)k_blks32);
        const int b32 = (int)(blk - (uint64_t)r * (uint64_t)k_blks32);
        float w = 0.0f;
        if (r < rows) {
            const float sc = __half2float(w_scale_fp16[(size_t)r * (size_t)k_blks64 + (size_t)(b32 >> 1)]);
            const int8_t q = w_int8[(size_t)r * (size_t)cols + (size_t)((b32 << 5) + lane)];
            w = ((float)q * kInv127) * sc;
        }
        float amax32 = warp_max_32(fabsf(w));
        uint32_t e_w;
        float inv_Ew;
        compute_mxfp8_ue8m0_scale_final(amax32, e_w, inv_Ew);

        float ws  = w * inv_Ew;
        float ws1 = __shfl_down_sync(0xFFFFFFFFu, ws, 1);
        uint32_t h0 = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(ws, ws1);
        uint32_t h1 = __shfl_down_sync(0xFFFFFFFFu, h0, 2);
        uint32_t p4 = h0 | (h1 << 16);
        uint4 v4;
        v4.x = p4;
        v4.y = __shfl_down_sync(0xFFFFFFFFu, p4, 4);
        v4.z = __shfl_down_sync(0xFFFFFFFFu, p4, 8);
        v4.w = __shfl_down_sync(0xFFFFFFFFu, p4, 12);
        if ((lane & 15) == 0) {
            *reinterpret_cast<uint4*>(out_fp8 + blk * 32ULL + (uint64_t)lane) = v4;
        }
        if (lane == 0) {
            out_sf[swizzle_32_4_4_offset_final(r, b32, C_pad)] = (uint8_t)e_w;
        }
    }
}

// 1 warp (32 lanes) = 1 blk-32 BF16 -> E4M3 + UE8M0 SWIZZLE_32_4_4!
__global__ __launch_bounds__(256, 4) void bf16_to_mxfp8_final_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int rows, int rows_pad, int cols, int C_pad)
{
    const int warp_in_cta = (int)threadIdx.x >> 5;
    const int lane        = (int)threadIdx.x & 31;
    const int k_blks32    = cols >> 5;
    const uint64_t total  = (uint64_t)rows_pad * (uint64_t)k_blks32;
    const uint64_t start  = (uint64_t)blockIdx.x * 8ULL + (uint64_t)warp_in_cta;
    const uint64_t stride = (uint64_t)gridDim.x * 8ULL;

    for (uint64_t blk = start; blk < total; blk += stride) {
        const int r   = (int)(blk / (uint64_t)k_blks32);
        const int b32 = (int)(blk - (uint64_t)r * (uint64_t)k_blks32);
        float w = (r < rows) ? __bfloat162float(src[(size_t)r * (size_t)cols + (size_t)((b32 << 5) + lane)]) : 0.0f;
        float amax32 = warp_max_32(fabsf(w));
        uint32_t e_w;
        float inv_Ew;
        compute_mxfp8_ue8m0_scale_final(amax32, e_w, inv_Ew);

        float ws  = w * inv_Ew;
        float ws1 = __shfl_down_sync(0xFFFFFFFFu, ws, 1);
        uint32_t h0 = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(ws, ws1);
        uint32_t h1 = __shfl_down_sync(0xFFFFFFFFu, h0, 2);
        uint32_t p4 = h0 | (h1 << 16);
        uint4 v4;
        v4.x = p4;
        v4.y = __shfl_down_sync(0xFFFFFFFFu, p4, 4);
        v4.z = __shfl_down_sync(0xFFFFFFFFu, p4, 8);
        v4.w = __shfl_down_sync(0xFFFFFFFFu, p4, 12);
        if ((lane & 15) == 0) {
            *reinterpret_cast<uint4*>(out_fp8 + blk * 32ULL + (uint64_t)lane) = v4;
        }
        if (lane == 0) {
            out_sf[swizzle_32_4_4_offset_final(r, b32, C_pad)] = (uint8_t)e_w;
        }
    }
}

__global__ __launch_bounds__(256, 4) void ce_chunk_lse_fwd_strided_final_kernel(
    const __nv_bfloat16* __restrict__ logits_v,
    const int64_t* __restrict__ targets,
    int ct, int v0, int v_len, int ld_logits, int V, int64_t ignore_index,
    float* __restrict__ lse_slice,
    float* __restrict__ target_logits_slice)
{
    const int row = (int)blockIdx.x;
    if (row >= ct || v_len <= 0) return;

    const int tid  = (int)threadIdx.x;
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
    const __nv_bfloat16* lrow = logits_v + (size_t)row * (size_t)ld_logits;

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
        } else if (om != -INFINITY) {
            if (m_loc == -INFINITY) { m_loc = om; s_loc = os; }
            else {
                float mn = fmaxf(m_loc, om);
                s_loc = s_loc * expf(m_loc - mn) + os * expf(om - mn);
                m_loc = mn;
            }
        }
    }

    __shared__ float sm_m[8], sm_s[8];
    if (lane == 0) { sm_m[warp] = m_loc; sm_s[warp] = s_loc; }
    __syncthreads();

    if (tid == 0) {
        float bm = -INFINITY, bs = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float wm = sm_m[w], ws = sm_s[w];
            if (isnan(bm) || isnan(wm)) { bm = NAN; bs = NAN; }
            else if (wm != -INFINITY) {
                if (bm == -INFINITY) { bm = wm; bs = ws; }
                else {
                    float mn = fmaxf(bm, wm);
                    bs = bs * expf(bm - mn) + ws * expf(wm - mn);
                    bm = mn;
                }
            }
        }
        float chunk_lse = isnan(bm) ? NAN : (bm + logf(bs));
        float prev_lse  = lse_slice[row];
        if (isnan(prev_lse) || isnan(chunk_lse)) {
            lse_slice[row] = NAN;
        } else if (prev_lse == -INFINITY) {
            lse_slice[row] = chunk_lse;
        } else {
            float hi = fmaxf(prev_lse, chunk_lse);
            float lo = fminf(prev_lse, chunk_lse);
            lse_slice[row] = hi + log1pf(expf(lo - hi));
        }
        int64_t tgt = targets[row];
        if (tgt >= (int64_t)v0 && tgt < (int64_t)(v0 + v_len)) {
            target_logits_slice[row] = __bfloat162float(lrow[tgt - (int64_t)v0]);
        }
    }
}

__global__ __launch_bounds__(256, 4) void slice_2d_bf16_final_kernel(
    const __nv_bfloat16* __restrict__ src, int src_stride,
    __nv_bfloat16* __restrict__ dst, int M, int N)
{
    const size_t total  = (size_t)M * (size_t)N;
    const size_t tid    = (size_t)blockIdx.x * 256ULL + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256ULL;
    for (size_t idx = tid; idx < total; idx += stride) {
        const int r = (int)(idx / (size_t)N);
        const int c = (int)(idx - (size_t)r * (size_t)N);
        dst[idx] = src[(size_t)r * (size_t)src_stride + (size_t)c];
    }
}

// =============================================================================
// 9. Runtime libcublasLt.so.13 MXFP8 Backend (ZERO Persistent Workspace!)
//    - Host alpha = 1.0f, beta = 0.0f/1.0f
//    - All 4 modes (out_is_f32 in {0,1}, has_beta in {0,1})
//    - Strict cudaStreamIsCapturing autotuner guard + Split-K FP32 accum guard
// =============================================================================

namespace {

using fn_lt17_Create = cublasStatus_t (*)(cublasLtHandle_t*);
using fn_lt17_MatmulDescCreate = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
using fn_lt17_MatmulDescDestroy = cublasStatus_t (*)(cublasLtMatmulDesc_t);
using fn_lt17_MatmulDescSetAttr = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
using fn_lt17_LayoutCreate = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
using fn_lt17_LayoutDestroy = cublasStatus_t (*)(cublasLtMatrixLayout_t);
using fn_lt17_LayoutSetAttr = cublasStatus_t (*)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t);
using fn_lt17_PrefCreate = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
using fn_lt17_PrefDestroy = cublasStatus_t (*)(cublasLtMatmulPreference_t);
using fn_lt17_PrefSetAttr = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
using fn_lt17_GetHeuristic = cublasStatus_t (*)(
    cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
    cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int,
    cublasLtMatmulHeuristicResult_t*, int*);
using fn_lt17_AlgoGetAttr = cublasStatus_t (*)(
    const cublasLtMatmulAlgo_t*, cublasLtMatmulAlgoConfigAttributes_t, void*, size_t, size_t*);
using fn_lt17_Matmul = cublasStatus_t (*)(
    cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t,
    const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t,
    void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

struct MxFp8GemmKeyFinal {
    int M, N, K, out_is_f32, has_beta;
    bool operator==(const MxFp8GemmKeyFinal& o) const {
        return M == o.M && N == o.N && K == o.K && out_is_f32 == o.out_is_f32 && has_beta == o.has_beta;
    }
};

struct MxFp8GemmKeyHashFinal {
    size_t operator()(const MxFp8GemmKeyFinal& k) const {
        size_t h = (size_t)k.M * 2654435761ULL;
        h ^= (size_t)k.N * 2246822519ULL + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.K * 3266489917ULL + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (size_t)((k.out_is_f32 << 1) | k.has_beta) * 668265263ULL;
        return h;
    }
};

struct MxFp8PlanFinal {
    cublasLtMatmulDesc_t desc   = nullptr;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layD = nullptr;
    cublasLtMatmulAlgo_t algo;
    size_t workspace_bytes = 0;
    bool valid = false;
};

struct CublasLt13MxFp8ContextFinal {
    void* dl_handle = nullptr;
    cublasLtHandle_t lt = nullptr;
    fn_lt17_Create pCreate = nullptr;
    fn_lt17_MatmulDescCreate pDescCreate = nullptr;
    fn_lt17_MatmulDescDestroy pDescDestroy = nullptr;
    fn_lt17_MatmulDescSetAttr pDescSetAttr = nullptr;
    fn_lt17_LayoutCreate pLayoutCreate = nullptr;
    fn_lt17_LayoutDestroy pLayoutDestroy = nullptr;
    fn_lt17_LayoutSetAttr pLayoutSetAttr = nullptr;
    fn_lt17_PrefCreate pPrefCreate = nullptr;
    fn_lt17_PrefDestroy pPrefDestroy = nullptr;
    fn_lt17_PrefSetAttr pPrefSetAttr = nullptr;
    fn_lt17_GetHeuristic pGetHeuristic = nullptr;
    fn_lt17_AlgoGetAttr pAlgoGetAttr = nullptr;
    fn_lt17_Matmul pMatmul = nullptr;

    std::unordered_map<MxFp8GemmKeyFinal, MxFp8PlanFinal, MxFp8GemmKeyHashFinal> cache;
    std::mutex mu;
    bool initialized = false;

    void init_once() {
        if (initialized) return;
        const char* paths[] = {
            "/opt/cuda/lib64/libcublasLt.so.13",
            "/opt/cuda/lib64/libcublasLt.so",
            "libcublasLt.so.13",
        };
        for (const char* p : paths) {
            dl_handle = dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (dl_handle) break;
        }
        if (!dl_handle) {
            fprintf(stderr, "[fused_final] FATAL: dlopen libcublasLt.so.13 failed: %s\n", dlerror());
            abort();
        }
        auto load = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(dl_handle, name));
            if (!fn) { fprintf(stderr, "[fused_final] FATAL: missing %s\n", name); abort(); }
        };
        load(pCreate, "cublasLtCreate");
        load(pDescCreate, "cublasLtMatmulDescCreate");
        load(pDescDestroy, "cublasLtMatmulDescDestroy");
        load(pDescSetAttr, "cublasLtMatmulDescSetAttribute");
        load(pLayoutCreate, "cublasLtMatrixLayoutCreate");
        load(pLayoutDestroy, "cublasLtMatrixLayoutDestroy");
        load(pLayoutSetAttr, "cublasLtMatrixLayoutSetAttribute");
        load(pPrefCreate, "cublasLtMatmulPreferenceCreate");
        load(pPrefDestroy, "cublasLtMatmulPreferenceDestroy");
        load(pPrefSetAttr, "cublasLtMatmulPreferenceSetAttribute");
        load(pGetHeuristic, "cublasLtMatmulAlgoGetHeuristic");
        load(pAlgoGetAttr, "cublasLtMatmulAlgoConfigGetAttribute");
        load(pMatmul, "cublasLtMatmul");
        if (pCreate(&lt) != CUBLAS_STATUS_SUCCESS) abort();
        initialized = true;
    }

    bool algo_preserves_fp32_accum(const cublasLtMatmulAlgo_t& algo, bool out_is_f32, int M) const {
        int32_t splitk = 1;
        uint32_t red_scheme = CUBLASLT_REDUCTION_SCHEME_NONE;
        size_t sw = 0;
        pAlgoGetAttr(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sw);
        pAlgoGetAttr(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme, sizeof(red_scheme), &sw);
        if (splitk > 1) {
            if (red_scheme == CUBLASLT_REDUCTION_SCHEME_INPLACE) return false;
            if (!out_is_f32 && M <= 1024 && red_scheme == CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE) return false;
        }
        return true;
    }
};

static CublasLt13MxFp8ContextFinal g_lt13_final;

} // namespace
