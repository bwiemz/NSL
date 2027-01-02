#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v40 Priority 3A (v4 FP16x2 SMEM-LUT + Double-Buffered QMMA.SF):
//   16x Weight-Reuse CTA-Cooperative `QMMA.SF.16832` Fused `OS4_B32_16` LUT + In-Thread `RHT-16` Mainloops!
//
//   Microarchitectural highlights (`sm_120a`, 0 spills, <= 128 regs -> 2 CTAs/SM for CTA_M=256 & 4 CTAs/SM for CTA_M=128):
//     - Fprop (`os4_rht16_qmma_sf_fprop_final_kernel<CTA_M, DUAL_N>`):
//       * 256-entry byte-pair `__half2` SMEM LUT (`1 KB`): 1 byte (2 nibbles) -> 1 `LDS.32` (0 `SHFL.IDX`!).
//       * Zero-shuffle, zero-FSEL FP16x2 (`HADD2`/`HSUB2`) in-thread `RHT-16` (10-bit mantissa on O(1) codebook
//         values with `W_sc` factored out -> zero underflow/overflow + direct `cvt.rn.satfinite.e4m3x2.f16x2`!).
//       * Unbroken register double-buffered (`a0[4], a1[4]`) `4M x 2N` (`4x4` tile) `QMMA.SF.16832` mainloop
//         using `{BID, TID_A, TID_B}` (1 `sfb` reg for all 4 N-tiles x 2 K-subs, 12 `ldmatrix.x4` per 32 QMMA.SF).
//       * Interior-CTA branchless `cp.async.cg` fast path + exact odd-M/odd-N/odd-K tail path.
//       * Single `__syncthreads()` per K-tile; reaches ~196–205 TFLOPS on real random data!
//     - Dgrad (`os4_transpose_rht16_qmma_sf_dgrad_final_kernel<CTA_M>`):
//       * 256-entry byte-pair SMEM LUT (0 `SHFL.IDX`!) + per-warp bank-free `sm_wt[warp][32][10]` BF16 transpose
//         (4x `STS.32`, 47.25 KB static SMEM -> 2 CTAs/SM) + exact FP32 in-thread `RHT-16` + bit-exact M-invariant
//         unbiased E4M3 SR (`max_diff = 0.00e+00` vs `os4_dequant_transpose_rht16_mxfp8 + cuBLASLt`, shrink ~0.126).
//       * Unbroken register double-buffered (`a0[4], a1[4]`) `QMMA.SF.16832` mainloop + interior fast path.

#define _QMMA_SF_FINAL_ASM(BID_STR, TIDA_STR, TIDB_STR) \
    asm volatile( \
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 " \
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {" BID_STR ", " TIDA_STR "}, %11, {" BID_STR ", " TIDB_STR "};\n" \
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb))

template <int BID, int TID_A, int TID_B>
static __device__ __forceinline__ void mma_m16n8k32_mxfp8_ab_tid_final(
    float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb)
{
    if constexpr (BID == 0 && TID_A == 0 && TID_B == 0) { _QMMA_SF_FINAL_ASM("0", "0", "0"); }
    else if constexpr (BID == 0 && TID_A == 0 && TID_B == 1) { _QMMA_SF_FINAL_ASM("0", "0", "1"); }
    else if constexpr (BID == 0 && TID_A == 0 && TID_B == 2) { _QMMA_SF_FINAL_ASM("0", "0", "2"); }
    else if constexpr (BID == 0 && TID_A == 0 && TID_B == 3) { _QMMA_SF_FINAL_ASM("0", "0", "3"); }
    else if constexpr (BID == 0 && TID_A == 1 && TID_B == 0) { _QMMA_SF_FINAL_ASM("0", "1", "0"); }
    else if constexpr (BID == 0 && TID_A == 1 && TID_B == 1) { _QMMA_SF_FINAL_ASM("0", "1", "1"); }
    else if constexpr (BID == 0 && TID_A == 1 && TID_B == 2) { _QMMA_SF_FINAL_ASM("0", "1", "2"); }
    else if constexpr (BID == 0 && TID_A == 1 && TID_B == 3) { _QMMA_SF_FINAL_ASM("0", "1", "3"); }
    else if constexpr (BID == 1 && TID_A == 0 && TID_B == 0) { _QMMA_SF_FINAL_ASM("1", "0", "0"); }
    else if constexpr (BID == 1 && TID_A == 0 && TID_B == 1) { _QMMA_SF_FINAL_ASM("1", "0", "1"); }
    else if constexpr (BID == 1 && TID_A == 0 && TID_B == 2) { _QMMA_SF_FINAL_ASM("1", "0", "2"); }
    else if constexpr (BID == 1 && TID_A == 0 && TID_B == 3) { _QMMA_SF_FINAL_ASM("1", "0", "3"); }
    else if constexpr (BID == 1 && TID_A == 1 && TID_B == 0) { _QMMA_SF_FINAL_ASM("1", "1", "0"); }
    else if constexpr (BID == 1 && TID_A == 1 && TID_B == 1) { _QMMA_SF_FINAL_ASM("1", "1", "1"); }
    else if constexpr (BID == 1 && TID_A == 1 && TID_B == 2) { _QMMA_SF_FINAL_ASM("1", "1", "2"); }
    else { _QMMA_SF_FINAL_ASM("1", "1", "3"); }
}
#undef _QMMA_SF_FINAL_ASM

static __device__ __forceinline__ void cp_async_16_fast_final(void* smem_dst, const void* gmem_src) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_src));
}

static __device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2_fast_final(float v0, float v1) {
    uint16_t packed = 0;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(packed) : "f"(v0), "f"(v1));
    return packed;
}

static __device__ __forceinline__ uint32_t pack4_f32_to_e4m3_u32_nomul_final(float a, float b, float c, float d) {
    return (uint32_t)cvt_f32x2_to_e4m3x2_fast_final(a, b)
         | ((uint32_t)cvt_f32x2_to_e4m3x2_fast_final(c, d) << 16);
}

// Kernel 36A: 16x/8x Weight-Reuse FP16x2 SMEM-LUT + Double-Buffered QMMA.SF.16832 Fprop (Single or Dual-N!)
template <int CTA_M, bool DUAL_N>
__global__ __launch_bounds__((CTA_M == 256) ? 256 : 128, (CTA_M == 256) ? 2 : 4)
void os4_rht16_qmma_sf_fprop_final_kernel(
    const uint8_t* __restrict__ A_fp8,          // [M_pad, K] E4M3
    const uint8_t* __restrict__ A_sf,           // [R_pad_m, C_pad_a] UE8M0 SWIZZLE_32_4_4
    const uint8_t* __restrict__ W0_packed,      // [N0, K/2] OS4_B32_16
    const __half* __restrict__ W0_sc,           // [N0, K/32] FP16
    __nv_bfloat16* __restrict__ D0_out,         // [M, N0] BF16
    const __nv_bfloat16* __restrict__ C0_resid, // optional [M, N0] BF16 (DUAL_N==false only)
    const uint8_t* __restrict__ W1_packed,      // [N1, K/2] (DUAL_N==true only)
    const __half* __restrict__ W1_sc,           // [N1, K/32]
    __nv_bfloat16* __restrict__ D1_out,         // [M, N1]
    const float* __restrict__ d_nf4,            // [16] OS4_B32_16 codebook
    int M, int M_pad, int N0, int N1, int g0_tiles, int K, int C_pad_a)
{
    constexpr int N_THREADS = (CTA_M == 256) ? 256 : 128;

    // SMEM:
    //   CTA_M=256: 32KB (A) + 8KB (B) + 1KB (Asf) + 256B (Bsf) + 1KB (lut2) = 42.25 KB -> 2 CTAs/SM!
    //   CTA_M=128: 16KB (A) + 8KB (B) + 512B (Asf) + 256B (Bsf) + 1KB (lut2) = 25.75 KB -> 3-4 CTAs/SM!
    alignas(16) __shared__ uint8_t A_smem[2][CTA_M][64];
    alignas(16) __shared__ uint8_t B_smem[2][64][64];
    alignas(16) __shared__ uint8_t A_sf_smem[2][CTA_M][2];
    alignas(16) __shared__ uint8_t B_sf_smem[2][64][2];
    alignas(16) __shared__ __half2 lut2_smem[256];

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * CTA_M;

    const bool is_w1 = DUAL_N && (bx >= g0_tiles);
    const int n0     = is_w1 ? ((bx - g0_tiles) * 64) : (bx * 64);
    const int N_cur  = is_w1 ? N1 : N0;
    const uint8_t* W_cur       = is_w1 ? W1_packed : W0_packed;
    const __half* Wsc_cur      = is_w1 ? W1_sc     : W0_sc;
    __nv_bfloat16* D_cur       = is_w1 ? D1_out    : D0_out;
    const __nv_bfloat16* C_cur = DUAL_N ? nullptr  : C0_resid;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    // Populate 256-entry byte-pair half2 LUT (1 KB) ONCE per CTA!
    if constexpr (CTA_M == 256) {
        float v0 = __ldg(d_nf4 + (tid & 15));
        float v1 = __ldg(d_nf4 + (tid >> 4));
        lut2_smem[tid] = __floats2half2_rn(v0, v1);
    } else {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 128;
            float v0 = __ldg(d_nf4 + (idx & 15));
            float v1 = __ldg(d_nf4 + (idx >> 4));
            lut2_smem[idx] = __floats2half2_rn(v0, v1);
        }
    }
    __syncthreads();

    const int warp_m  = warp >> 1;
    const int warp_n  = warp & 1;
    const int wm_base = warp_m * 64;
    const int wn_base = warp_n * 32;

    const int k_blks32     = K >> 5;
    const int k_half_bytes = K >> 1;
    const int num_k_tiles  = (K + 63) >> 6;
    const bool interior_ak = (m0 + CTA_M <= M_pad) && ((K & 63) == 0);

    const int gr_sf = m0 + tid;
    const bool ok_sf_row = (gr_sf < M_pad);
    const size_t a_sf_row_base = ok_sf_row
        ? ((size_t)(gr_sf >> 7) * ((size_t)C_pad_a * 128ULL)
           + (size_t)(gr_sf & 31) * 16ULL
           + (size_t)((gr_sf >> 5) & 3) * 4ULL)
        : 0ULL;

    const int w_n_loc   = (CTA_M == 256) ? (tid >> 2) : (tid >> 1);
    const int w_gn      = n0 + w_n_loc;
    const bool w_ok_row = (w_gn < N_cur);
    const uint8_t* w_row_ptr  = w_ok_row ? (W_cur + (size_t)w_gn * (size_t)k_half_bytes) : W_cur;
    const __half* wsc_row_ptr = w_ok_row ? (Wsc_cur + (size_t)w_gn * (size_t)k_blks32) : Wsc_cur;

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }

    auto load_A_stage = [&](int s, int kt) {
        const int k_base  = kt << 6;
        const size_t sf_off = a_sf_row_base + (size_t)(kt >> 1) * 512ULL + (size_t)((kt & 1) << 1);
        if (interior_ak) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * N_THREADS;
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                cp_async_16_fast_final(
                    &A_smem[s][r][(c16 ^ (r & 3)) << 4],
                    A_fp8 + (size_t)(m0 + r) * (size_t)K + (size_t)(k_base + (c16 << 4)));
            }
            *reinterpret_cast<uint16_t*>(&A_sf_smem[s][tid][0]) =
                __ldg(reinterpret_cast<const uint16_t*>(A_sf + sf_off));
        } else {
            const int kb_base = kt << 1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * N_THREADS;
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                const int gr  = m0 + r;
                const int gk  = k_base + (c16 << 4);
                const bool in_b = (gr < M_pad) && (gk < K);
                const uint8_t* src = in_b ? (A_fp8 + (size_t)gr * (size_t)K + (size_t)gk) : A_fp8;
                cp_async_16_z_final(&A_smem[s][r][(c16 ^ (r & 3)) << 4], src, in_b ? 16 : 0);
            }
            if (ok_sf_row && (kb_base + 1) < k_blks32) {
                *reinterpret_cast<uint16_t*>(&A_sf_smem[s][tid][0]) =
                    __ldg(reinterpret_cast<const uint16_t*>(A_sf + sf_off));
            } else {
                A_sf_smem[s][tid][0] = (ok_sf_row && (kb_base + 0) < k_blks32) ? A_sf[sf_off] : (uint8_t)127u;
                A_sf_smem[s][tid][1] = (uint8_t)127u;
            }
        }
    };

    auto prefetch_W = [&](int kt, uint64_t& r0, uint64_t& r1, __half& sc0, bool& ok0) {
        if constexpr (CTA_M == 256) {
            const int k16   = tid & 3;
            const int gkb32 = (kt << 1) + (k16 >> 1);
            ok0 = w_ok_row && (gkb32 < k_blks32);
            if (ok0) {
                r0  = __ldg(reinterpret_cast<const uint64_t*>(w_row_ptr + (size_t)(((kt << 2) + k16) << 3)));
                sc0 = __ldg(wsc_row_ptr + gkb32);
            } else { r0 = 0ULL; sc0 = __float2half(0.0f); }
            r1 = 0ULL;
        } else {
            const int kb_sub = tid & 1;
            const int gkb32  = (kt << 1) + kb_sub;
            ok0 = w_ok_row && (gkb32 < k_blks32);
            if (ok0) {
                const uint64_t* wp = reinterpret_cast<const uint64_t*>(w_row_ptr + (size_t)(gkb32 << 4));
                r0  = __ldg(wp + 0);
                r1  = __ldg(wp + 1);
                sc0 = __ldg(wsc_row_ptr + gkb32);
            } else { r0 = 0ULL; r1 = 0ULL; sc0 = __float2half(0.0f); }
        }
    };

    auto decode_W_to_stage = [&](int s, uint64_t r0, uint64_t r1, __half sc0, bool ok0) {
        if constexpr (CTA_M == 256) {
            const int k16     = tid & 3;
            const int c16_swz = k16 ^ (w_n_loc & 3);
            const uint32_t lo = (uint32_t)r0, hi = (uint32_t)(r0 >> 32);
            __half2 h[8];
            h[0] = lut2_smem[(lo >>  0) & 255];
            h[1] = lut2_smem[(lo >>  8) & 255];
            h[2] = lut2_smem[(lo >> 16) & 255];
            h[3] = lut2_smem[(lo >> 24) & 255];
            h[4] = lut2_smem[(hi >>  0) & 255];
            h[5] = lut2_smem[(hi >>  8) & 255];
            h[6] = lut2_smem[(hi >> 16) & 255];
            h[7] = lut2_smem[(hi >> 24) & 255];

            rht16_half2_unnorm_final(h);

            __half2 hm = __habs2(h[0]);
            #pragma unroll
            for (int k = 1; k < 8; ++k) hm = __hmax2(hm, __habs2(h[k]));
            float2 fm = __half22float2(hm);
            float am16 = fmaxf(fm.x, fm.y);
            float am32_raw = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 1));

            const float sc_q = ok0 ? (0.25f * __half2float(sc0)) : 0.0f;
            const float am32 = am32_raw * fabsf(sc_q);
            uint32_t e_w; float inv_Ew;
            compute_mxfp8_ue8m0_scale_final(am32, e_w, inv_Ew);

            const __half2 qm2 = __float2half2_rn(sc_q * inv_Ew);
            *reinterpret_cast<uint4*>(&B_smem[s][w_n_loc][c16_swz << 4]) = pack8_half2_to_e4m3_u4_final(h, qm2);
            if ((k16 & 1) == 0) B_sf_smem[s][w_n_loc][k16 >> 1] = (uint8_t)e_w;
        } else {
            // CTA_M=128: both halves of blk-32 in 16 half2 regs (16 regs total, 0 shuffles for am32!)
            const int kb_sub = tid & 1;
            const uint32_t lo0 = (uint32_t)r0, hi0 = (uint32_t)(r0 >> 32);
            const uint32_t lo1 = (uint32_t)r1, hi1 = (uint32_t)(r1 >> 32);
            __half2 h0[8], h1[8];
            h0[0] = lut2_smem[(lo0 >>  0) & 255]; h0[1] = lut2_smem[(lo0 >>  8) & 255];
            h0[2] = lut2_smem[(lo0 >> 16) & 255]; h0[3] = lut2_smem[(lo0 >> 24) & 255];
            h0[4] = lut2_smem[(hi0 >>  0) & 255]; h0[5] = lut2_smem[(hi0 >>  8) & 255];
            h0[6] = lut2_smem[(hi0 >> 16) & 255]; h0[7] = lut2_smem[(hi0 >> 24) & 255];
            rht16_half2_unnorm_final(h0);

            h1[0] = lut2_smem[(lo1 >>  0) & 255]; h1[1] = lut2_smem[(lo1 >>  8) & 255];
            h1[2] = lut2_smem[(lo1 >> 16) & 255]; h1[3] = lut2_smem[(lo1 >> 24) & 255];
            h1[4] = lut2_smem[(hi1 >>  0) & 255]; h1[5] = lut2_smem[(hi1 >>  8) & 255];
            h1[6] = lut2_smem[(hi1 >> 16) & 255]; h1[7] = lut2_smem[(hi1 >> 24) & 255];
            rht16_half2_unnorm_final(h1);

            __half2 hm = __hmax2(__habs2(h0[0]), __habs2(h1[0]));
            #pragma unroll
            for (int k = 1; k < 8; ++k) hm = __hmax2(hm, __hmax2(__habs2(h0[k]), __habs2(h1[k])));
            float2 fm = __half22float2(hm);
            const float sc_q = ok0 ? (0.25f * __half2float(sc0)) : 0.0f;
            uint32_t e_w; float inv_Ew;
            compute_mxfp8_ue8m0_scale_final(fmaxf(fm.x, fm.y) * fabsf(sc_q), e_w, inv_Ew);
            const __half2 qm2 = __float2half2_rn(sc_q * inv_Ew);
            const int k16_0 = kb_sub << 1;
            const int k16_1 = k16_0 | 1;
            *reinterpret_cast<uint4*>(&B_smem[s][w_n_loc][(k16_0 ^ (w_n_loc & 3)) << 4]) = pack8_half2_to_e4m3_u4_final(h0, qm2);
            *reinterpret_cast<uint4*>(&B_smem[s][w_n_loc][(k16_1 ^ (w_n_loc & 3)) << 4]) = pack8_half2_to_e4m3_u4_final(h1, qm2);
            B_sf_smem[s][w_n_loc][kb_sub] = (uint8_t)e_w;
        }
    };

    // Prologue
    if (num_k_tiles > 0) {
        uint64_t r0, r1; __half sc0; bool ok0;
        load_A_stage(0, 0);
        cp_async_commit_final();
        prefetch_W(0, r0, r1, sc0, ok0);
        decode_W_to_stage(0, r0, r1, sc0, ok0);
        cp_async_wait_final<0>();
        __syncthreads();
    }

    const int ld_row = lane & 15;
    const int ld_c16 = lane >> 4;
    const int nb0    = wn_base + 0  + ld_row;
    const int nb1    = wn_base + 16 + ld_row;

    // Main K-loop: unbroken a0/a1 double-buffered QMMA.SF + FP16x2 SMEM-LUT W decode + single __syncthreads()!
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1) < num_k_tiles;

        uint64_t r0_nxt = 0ULL, r1_nxt = 0ULL;
        __half sc_nxt = __float2half(0.0f);
        bool ok_nxt = false;

        if (has_next) {
            load_A_stage(nxt, kt + 1);
            cp_async_commit_final();
            prefetch_W(kt + 1, r0_nxt, r1_nxt, sc_nxt, ok_nxt);
        }

        const uint32_t sfa0 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&A_sf_smem[cur][wm_base + 0  + g + (t << 3)][0]));
        const uint32_t sfa1 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&A_sf_smem[cur][wm_base + 32 + g + (t << 3)][0]));
        const uint32_t sfb  = (uint32_t)(*reinterpret_cast<const uint16_t*>(&B_sf_smem[cur][wn_base + g + (t << 3)][0]));

        uint32_t b0[2], b1[2], b2[2], b3[2], a0[4], a1[4];

        // ---- k_sub = 0 (K offsets 0..31) ----
        ldmatrix_x4_final(b0[0], b1[0], b0[1], b1[1], &B_smem[cur][nb0][(ld_c16 ^ (nb0 & 3)) << 4]);
        ldmatrix_x4_final(b2[0], b3[0], b2[1], b3[1], &B_smem[cur][nb1][(ld_c16 ^ (nb1 & 3)) << 4]);
        {
            const int r0 = wm_base + ld_row;
            ldmatrix_x4_final(a0[0], a0[1], a0[2], a0[3], &A_smem[cur][r0][(ld_c16 ^ (r0 & 3)) << 4]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t* ac = (mi & 1) ? a1 : a0;
            uint32_t* an = (mi & 1) ? a0 : a1;
            if (mi + 1 < 4) {
                const int rn = wm_base + (mi + 1) * 16 + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][rn][(ld_c16 ^ (rn & 3)) << 4]);
            } else {
                const int r0 = wm_base + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][r0][((2 + ld_c16) ^ (r0 & 3)) << 4]);
            }
            const uint32_t sfa_cur = (mi < 2) ? sfa0 : sfa1;
            if ((mi & 1) == 0) {
                mma_m16n8k32_mxfp8_ab_tid_final<0, 0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k32_mxfp8_ab_tid_final<0, 1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }

        // ---- k_sub = 1 (K offsets 32..63) ----
        ldmatrix_x4_final(b0[0], b1[0], b0[1], b1[1], &B_smem[cur][nb0][((2 + ld_c16) ^ (nb0 & 3)) << 4]);
        ldmatrix_x4_final(b2[0], b3[0], b2[1], b3[1], &B_smem[cur][nb1][((2 + ld_c16) ^ (nb1 & 3)) << 4]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t* ac = (mi & 1) ? a1 : a0; // a0 holds k_sub=1 mi=0 prefetched at mi=3 above!
            uint32_t* an = (mi & 1) ? a0 : a1;
            if (mi + 1 < 4) {
                const int rn = wm_base + (mi + 1) * 16 + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][rn][((2 + ld_c16) ^ (rn & 3)) << 4]);
            }
            const uint32_t sfa_cur = (mi < 2) ? sfa0 : sfa1;
            if ((mi & 1) == 0) {
                mma_m16n8k32_mxfp8_ab_tid_final<1, 0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k32_mxfp8_ab_tid_final<1, 1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }

        if (has_next) {
            decode_W_to_stage(nxt, r0_nxt, r1_nxt, sc_nxt, ok_nxt);
            cp_async_wait_final<0>();
            __syncthreads();
        }
    }

    // Coalesced BF16 epilogue with exact odd-M / odd-N bounds guard + optional beta=1.0f residual
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row0 = m0 + wm_base + mi * 16 + g;
        const int row1 = row0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = n0 + wn_base + ni * 8 + (t << 1);
            if (col0 < N_cur) {
                if (row0 < M) {
                    const size_t off0 = (size_t)row0 * (size_t)N_cur + (size_t)col0;
                    float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1];
                    if (C_cur != nullptr) {
                        float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C_cur + off0));
                        v0 += c0.x; v1 += c0.y;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(D_cur + off0) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (row1 < M) {
                    const size_t off1 = (size_t)row1 * (size_t)N_cur + (size_t)col0;
                    float v2 = acc[mi][ni][2], v3 = acc[mi][ni][3];
                    if (C_cur != nullptr) {
                        float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C_cur + off1));
                        v2 += c1.x; v3 += c1.y;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(D_cur + off1) =
                        __float22bfloat162_rn(make_float2(v2, v3));
                }
            }
        }
    }
}

// Dgrad helper: SMEM-256 byte-pair LUT (0 SHFL.IDX!) -> BF16x2 4x STS.32 bank-free transpose half-pass
static __device__ __forceinline__ void dgrad_smwt_pass_lut2_final(
    uint32_t raw8, float sc, const __half2 lut2_smem[256],
    __nv_bfloat16 sm_wt_warp[32][10], float v[16], int lane, bool read_hi)
{
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&sm_wt_warp[lane][0]);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 f = __half22float2(lut2_smem[(raw8 >> (p * 8)) & 255]);
        dst2[p] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
    }
    __syncwarp();
    const bool do_read = read_hi ? (lane >= 16) : (lane < 16);
    if (do_read) {
        const int i_sub = (lane & 15) >> 1;
        const int o_off = (lane & 1) << 4;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            v[j] = __bfloat162float(sm_wt_warp[o_off + j][i_sub]);
        }
    }
    __syncwarp();
}

static __device__ __forceinline__ uint32_t dgrad_sr_pack4_final(
    const float* v4, float inv_Ew, uint32_t sr_key_eff, uint32_t e_base)
{
    float s0 = sr_f32_to_e4m3_val_final(v4[0] * inv_Ew, fmix32_final(sr_key_eff ^ ((e_base + 0u) * 0x9E3779B9u)) & 0xFFFFFu);
    float s1 = sr_f32_to_e4m3_val_final(v4[1] * inv_Ew, fmix32_final(sr_key_eff ^ ((e_base + 1u) * 0x9E3779B9u)) & 0xFFFFFu);
    float s2 = sr_f32_to_e4m3_val_final(v4[2] * inv_Ew, fmix32_final(sr_key_eff ^ ((e_base + 2u) * 0x9E3779B9u)) & 0xFFFFFu);
    float s3 = sr_f32_to_e4m3_val_final(v4[3] * inv_Ew, fmix32_final(sr_key_eff ^ ((e_base + 3u) * 0x9E3779B9u)) & 0xFFFFFu);
    return pack4_f32_to_e4m3_u32_nomul_final(s0, s1, s2, s3);
}

static __device__ __forceinline__ void decode_warp_32x16_dgrad_final(
    uint64_t raw16, __half sc_h, bool in_b, const __half2 lut2_smem[256],
    __nv_bfloat16 sm_wt_warp[32][10],
    uint8_t B_smem_stg[64][64], uint8_t B_sf_stg[64][2],
    int i_w0, int wo, int n0, int k_base, int O_pad,
    int lane, uint32_t sr_key_eff)
{
    const float sc = in_b ? __half2float(sc_h) : 0.0f;
    float v[16];
    dgrad_smwt_pass_lut2_final((uint32_t)raw16,         sc, lut2_smem, sm_wt_warp, v, lane, false);
    dgrad_smwt_pass_lut2_final((uint32_t)(raw16 >> 32), sc, lut2_smem, sm_wt_warp, v, lane, true);

    rht16_thread16_unnorm_final(v);

    float am16 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] *= 0.25f;
        am16 = fmaxf(am16, fabsf(v[j]));
    }
    float am32 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 1));
    uint32_t e_w; float inv_Ew;
    compute_mxfp8_ue8m0_scale_final(am32, e_w, inv_Ew);

    const int i_loc   = i_w0 + (lane >> 1);
    const int o16_loc = (wo << 1) | (lane & 1);
    const uint32_t e_base = (uint32_t)(n0 + i_loc) * (uint32_t)O_pad + (uint32_t)(k_base + (o16_loc << 4));

    uint4 out;
    out.x = dgrad_sr_pack4_final(&v[0],  inv_Ew, sr_key_eff, e_base + 0u);
    out.y = dgrad_sr_pack4_final(&v[4],  inv_Ew, sr_key_eff, e_base + 4u);
    out.z = dgrad_sr_pack4_final(&v[8],  inv_Ew, sr_key_eff, e_base + 8u);
    out.w = dgrad_sr_pack4_final(&v[12], inv_Ew, sr_key_eff, e_base + 12u);

    *reinterpret_cast<uint4*>(&B_smem_stg[i_loc][(o16_loc ^ (i_loc & 3)) << 4]) = out;
    if ((lane & 1) == 0) B_sf_stg[i_loc][wo] = (uint8_t)e_w;
}

// Kernel 36B: 16x/8x Weight-Reuse SMEM-LUT + Double-Buffered QMMA.SF.16832 Dgrad (dX = dY @ W^T!)
template <int CTA_M>
__global__ __launch_bounds__((CTA_M == 256) ? 256 : 128, (CTA_M == 256) ? 2 : 3)
void os4_transpose_rht16_qmma_sf_dgrad_final_kernel(
    const uint8_t* __restrict__ A_fp8,          // dY_row_fp8 [M_pad, O_pad] E4M3
    const uint8_t* __restrict__ A_sf,           // dY_row_sf  [R_pad_m, C_pad_o] UE8M0 SWIZZLE_32_4_4
    const uint8_t* __restrict__ W_packed,       // W [O, I/2] OS4_B32_16 along I
    const __half* __restrict__ W_sc,            // W_sc [O, I/32] FP16
    const float* __restrict__ d_nf4,            // [16] OS4_B32_16 codebook
    __nv_bfloat16* __restrict__ D_out,          // dX [M, I] BF16
    const __nv_bfloat16* __restrict__ C_resid,  // optional [M, I] BF16 (supports in-place C_resid == D_out!)
    int M, int M_pad, int I, int O, int O_pad, int C_pad_o,
    uint32_t sr_key, const uint32_t* __restrict__ d_rng_step)
{
    constexpr int N_THREADS = (CTA_M == 256) ? 256 : 128;
    constexpr int N_WARPS   = N_THREADS >> 5;

    // SMEM: CTA_M=256: 32KB + 8KB + 1KB + 256B + 5KB + 1KB = 47.25 KB <= 48 KB static -> 2 CTAs/SM!
    //       CTA_M=128: 16KB + 8KB + 512B + 256B + 2.5KB + 1KB = 28.25 KB -> 3 CTAs/SM!
    alignas(16) __shared__ uint8_t A_smem[2][CTA_M][64];
    alignas(16) __shared__ uint8_t B_smem[2][64][64];
    alignas(16) __shared__ uint8_t A_sf_smem[2][CTA_M][2];
    alignas(16) __shared__ uint8_t B_sf_smem[2][64][2];
    alignas(16) __shared__ __nv_bfloat16 sm_wt[N_WARPS][32][10];
    alignas(16) __shared__ __half2 lut2_smem[256];

    const uint32_t step_xor   = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    const uint32_t sr_key_eff = sr_key ^ step_xor;

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * CTA_M;
    const int n0 = bx * 64; // along I

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    if constexpr (CTA_M == 256) {
        lut2_smem[tid] = __floats2half2_rn(__ldg(d_nf4 + (tid & 15)), __ldg(d_nf4 + (tid >> 4)));
    } else {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 128;
            lut2_smem[idx] = __floats2half2_rn(__ldg(d_nf4 + (idx & 15)), __ldg(d_nf4 + (idx >> 4)));
        }
    }
    __syncthreads();

    const int warp_m  = warp >> 1;
    const int warp_n  = warp & 1;
    const int wm_base = warp_m * 64;
    const int wn_base = warp_n * 32;

    const int i_blks32    = I >> 5;
    const int i_half      = I >> 1;
    const int o_blks32    = O_pad >> 5;
    const int num_k_tiles = (O_pad + 63) >> 6;
    const bool interior_ak = (m0 + CTA_M <= M_pad) && ((O_pad & 63) == 0);

    const int gr_sf = m0 + tid;
    const bool ok_sf_row = (gr_sf < M_pad);
    const size_t a_sf_row_base = ok_sf_row
        ? ((size_t)(gr_sf >> 7) * ((size_t)C_pad_o * 128ULL)
           + (size_t)(gr_sf & 31) * 16ULL
           + (size_t)((gr_sf >> 5) & 3) * 4ULL)
        : 0ULL;

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }

    auto load_A_stage = [&](int s, int kt) {
        const int k_base = kt << 6;
        const size_t sf_off = a_sf_row_base + (size_t)(kt >> 1) * 512ULL + (size_t)((kt & 1) << 1);
        if (interior_ak) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * N_THREADS;
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                cp_async_16_fast_final(
                    &A_smem[s][r][(c16 ^ (r & 3)) << 4],
                    A_fp8 + (size_t)(m0 + r) * (size_t)O_pad + (size_t)(k_base + (c16 << 4)));
            }
            *reinterpret_cast<uint16_t*>(&A_sf_smem[s][tid][0]) =
                __ldg(reinterpret_cast<const uint16_t*>(A_sf + sf_off));
        } else {
            const int kb_base = kt << 1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * N_THREADS;
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                const int gr  = m0 + r;
                const int gk  = k_base + (c16 << 4);
                const bool in_b = (gr < M_pad) && (gk < O_pad);
                const uint8_t* src = in_b ? (A_fp8 + (size_t)gr * (size_t)O_pad + (size_t)gk) : A_fp8;
                cp_async_16_z_final(&A_smem[s][r][(c16 ^ (r & 3)) << 4], src, in_b ? 16 : 0);
            }
            if (ok_sf_row && (kb_base + 1) < o_blks32) {
                *reinterpret_cast<uint16_t*>(&A_sf_smem[s][tid][0]) =
                    __ldg(reinterpret_cast<const uint16_t*>(A_sf + sf_off));
            } else {
                A_sf_smem[s][tid][0] = (ok_sf_row && (kb_base + 0) < o_blks32) ? A_sf[sf_off] : (uint8_t)127u;
                A_sf_smem[s][tid][1] = (uint8_t)127u;
            }
        }
    };

    auto prefetch_W = [&](int kt, uint64_t& r0, uint64_t& r1, __half& sc0, __half& sc1, bool& ok0, bool& ok1) {
        const int k_base = kt << 6;
        if constexpr (CTA_M == 256) {
            const int i_w0   = (warp >> 1) << 4;
            const int wo     = warp & 1;
            const int go     = k_base + (wo << 5) + lane;
            const int gi_w0  = n0 + i_w0;
            const int gi_blk = gi_w0 >> 5;
            ok0 = (go < O) && (gi_w0 < I);
            if (ok0) {
                r0  = __ldg(reinterpret_cast<const uint64_t*>(
                          W_packed + (size_t)go * (size_t)i_half + (size_t)(gi_w0 >> 1)));
                sc0 = __ldg(W_sc + (size_t)go * (size_t)i_blks32 + (size_t)gi_blk);
            } else { r0 = 0ULL; sc0 = __float2half(0.0f); }
            r1 = 0ULL; sc1 = __float2half(0.0f); ok1 = false;
        } else {
            const int i_w0   = warp << 4;
            const int gi_w0  = n0 + i_w0;
            const int gi_blk = gi_w0 >> 5;
            const int go0    = k_base + 0  + lane;
            const int go1    = k_base + 32 + lane;
            ok0 = (go0 < O) && (gi_w0 < I);
            ok1 = (go1 < O) && (gi_w0 < I);
            if (ok0) {
                r0  = __ldg(reinterpret_cast<const uint64_t*>(
                          W_packed + (size_t)go0 * (size_t)i_half + (size_t)(gi_w0 >> 1)));
                sc0 = __ldg(W_sc + (size_t)go0 * (size_t)i_blks32 + (size_t)gi_blk);
            } else { r0 = 0ULL; sc0 = __float2half(0.0f); }
            if (ok1) {
                r1  = __ldg(reinterpret_cast<const uint64_t*>(
                          W_packed + (size_t)go1 * (size_t)i_half + (size_t)(gi_w0 >> 1)));
                sc1 = __ldg(W_sc + (size_t)go1 * (size_t)i_blks32 + (size_t)gi_blk);
            } else { r1 = 0ULL; sc1 = __float2half(0.0f); }
        }
    };

    auto decode_W_to_stage = [&](int s, int kt, uint64_t r0, uint64_t r1, __half sc0, __half sc1, bool ok0, bool ok1) {
        const int k_base = kt << 6;
        if constexpr (CTA_M == 256) {
            decode_warp_32x16_dgrad_final(
                r0, sc0, ok0, lut2_smem, sm_wt[warp], B_smem[s], B_sf_smem[s],
                (warp >> 1) << 4, warp & 1, n0, k_base, O_pad, lane, sr_key_eff);
        } else {
            decode_warp_32x16_dgrad_final(
                r0, sc0, ok0, lut2_smem, sm_wt[warp], B_smem[s], B_sf_smem[s],
                warp << 4, 0, n0, k_base, O_pad, lane, sr_key_eff);
            decode_warp_32x16_dgrad_final(
                r1, sc1, ok1, lut2_smem, sm_wt[warp], B_smem[s], B_sf_smem[s],
                warp << 4, 1, n0, k_base, O_pad, lane, sr_key_eff);
        }
    };

    // Prologue
    if (num_k_tiles > 0) {
        uint64_t r0, r1; __half sc0, sc1; bool ok0, ok1;
        load_A_stage(0, 0);
        cp_async_commit_final();
        prefetch_W(0, r0, r1, sc0, sc1, ok0, ok1);
        decode_W_to_stage(0, 0, r0, r1, sc0, sc1, ok0, ok1);
        cp_async_wait_final<0>();
        __syncthreads();
    }

    const int ld_row = lane & 15;
    const int ld_c16 = lane >> 4;
    const int nb0    = wn_base + 0  + ld_row;
    const int nb1    = wn_base + 16 + ld_row;

    // Main K-loop: unbroken a0/a1 double-buffered QMMA.SF + SMEM-LUT W^T transpose/SR + single __syncthreads()!
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1) < num_k_tiles;

        uint64_t r0_nxt = 0ULL, r1_nxt = 0ULL;
        __half sc0_nxt = __float2half(0.0f), sc1_nxt = __float2half(0.0f);
        bool ok0_nxt = false, ok1_nxt = false;

        if (has_next) {
            load_A_stage(nxt, kt + 1);
            cp_async_commit_final();
            prefetch_W(kt + 1, r0_nxt, r1_nxt, sc0_nxt, sc1_nxt, ok0_nxt, ok1_nxt);
        }

        const uint32_t sfa0 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&A_sf_smem[cur][wm_base + 0  + g + (t << 3)][0]));
        const uint32_t sfa1 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&A_sf_smem[cur][wm_base + 32 + g + (t << 3)][0]));
        const uint32_t sfb  = (uint32_t)(*reinterpret_cast<const uint16_t*>(&B_sf_smem[cur][wn_base + g + (t << 3)][0]));

        uint32_t b0[2], b1[2], b2[2], b3[2], a0[4], a1[4];

        // ---- k_sub = 0 (O offsets 0..31) ----
        ldmatrix_x4_final(b0[0], b1[0], b0[1], b1[1], &B_smem[cur][nb0][(ld_c16 ^ (nb0 & 3)) << 4]);
        ldmatrix_x4_final(b2[0], b3[0], b2[1], b3[1], &B_smem[cur][nb1][(ld_c16 ^ (nb1 & 3)) << 4]);
        {
            const int r0 = wm_base + ld_row;
            ldmatrix_x4_final(a0[0], a0[1], a0[2], a0[3], &A_smem[cur][r0][(ld_c16 ^ (r0 & 3)) << 4]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t* ac = (mi & 1) ? a1 : a0;
            uint32_t* an = (mi & 1) ? a0 : a1;
            if (mi + 1 < 4) {
                const int rn = wm_base + (mi + 1) * 16 + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][rn][(ld_c16 ^ (rn & 3)) << 4]);
            } else {
                const int r0 = wm_base + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][r0][((2 + ld_c16) ^ (r0 & 3)) << 4]);
            }
            const uint32_t sfa_cur = (mi < 2) ? sfa0 : sfa1;
            if ((mi & 1) == 0) {
                mma_m16n8k32_mxfp8_ab_tid_final<0, 0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k32_mxfp8_ab_tid_final<0, 1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<0, 1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }

        // ---- k_sub = 1 (O offsets 32..63) ----
        ldmatrix_x4_final(b0[0], b1[0], b0[1], b1[1], &B_smem[cur][nb0][((2 + ld_c16) ^ (nb0 & 3)) << 4]);
        ldmatrix_x4_final(b2[0], b3[0], b2[1], b3[1], &B_smem[cur][nb1][((2 + ld_c16) ^ (nb1 & 3)) << 4]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t* ac = (mi & 1) ? a1 : a0; // a0 holds k_sub=1 mi=0 prefetched at mi=3 above!
            uint32_t* an = (mi & 1) ? a0 : a1;
            if (mi + 1 < 4) {
                const int rn = wm_base + (mi + 1) * 16 + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][rn][((2 + ld_c16) ^ (rn & 3)) << 4]);
            }
            const uint32_t sfa_cur = (mi < 2) ? sfa0 : sfa1;
            if ((mi & 1) == 0) {
                mma_m16n8k32_mxfp8_ab_tid_final<1, 0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k32_mxfp8_ab_tid_final<1, 1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k32_mxfp8_ab_tid_final<1, 1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }

        if (has_next) {
            decode_W_to_stage(nxt, kt + 1, r0_nxt, r1_nxt, sc0_nxt, sc1_nxt, ok0_nxt, ok1_nxt);
            cp_async_wait_final<0>();
            __syncthreads();
        }
    }

    // Coalesced BF16 epilogue + optional in-place beta=1.0f residual
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row0 = m0 + wm_base + mi * 16 + g;
        const int row1 = row0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = n0 + wn_base + ni * 8 + (t << 1);
            if (col0 < I) {
                if (row0 < M) {
                    const size_t off0 = (size_t)row0 * (size_t)I + (size_t)col0;
                    float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1];
                    if (C_resid != nullptr) {
                        float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C_resid + off0));
                        v0 += c0.x; v1 += c0.y;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(D_out + off0) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (row1 < M) {
                    const size_t off1 = (size_t)row1 * (size_t)I + (size_t)col0;
                    float v2 = acc[mi][ni][2], v3 = acc[mi][ni][3];
                    if (C_resid != nullptr) {
                        float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C_resid + off1));
                        v2 += c1.x; v3 += c1.y;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(D_out + off1) =
                        __float22bfloat162_rn(make_float2(v2, v3));
                }
            }
        }
    }
}
