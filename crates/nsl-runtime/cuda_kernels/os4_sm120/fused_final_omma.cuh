#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v40 Priority 3B (Milestone 2):
//   32x / 16x / 8x Weight-Reuse CTA-Cooperative `OMMA.SF.16864` (`mxf4nvf4`, `scale_vec::4X`, UE4M3)
//   Fused `OS4_B32_16` LUT + In-Thread `RHT-16` Path C Mainloops!
//
//   Hardware-verified on RTX PRO 4500 Blackwell (`sm_120a`, CUDA 13.5):
//     `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
//       - `sfa {0, tid_a}` (`tid_a in {0, 1}`): lane `4*g + 2*tid_a` holds 4 UE4M3 bytes (`k=0..63`) for row `g`,
//         lane `4*g + 2*tid_a + 1` holds 4 UE4M3 bytes for row `g+8` -> 2 `uint32_t` regs cover 64 M-rows/warp!
//       - `sfb {0, tid_b}` (`tid_b in {0, 1, 2, 3}`): lane `4*g + tid_b` holds 4 UE4M3 bytes for col `g`
//         -> 1 single `uint32_t` reg covers ALL 4 N-tiles (32 N-cols/warp)!
//
//   1. `os4_rht16_omma_sf_fprop_512_final_kernel<DUAL_N, USE_MSE46>` (32x weight reuse, 1 RHT-16 vec/thread!):
//      - CTA tile: 512(M) x 64(N) x 128(K), 16 warps (8M x 2N) -> 64M x 32N/warp = 64 acc regs!
//      - 83,968 B opt-in dynamic SMEM (<= 99 KB) -> 1 CTA/SM = 16 warps/SM, 128 regs, 0 spills!
//      - 512 threads decode 64x128 = 512 RHT-16 vecs -> ONLY 1 RHT-16 vec/thread (2x less decode ALU/FLOP!)
//      - Non-volatile fused `cvt.e2m1x2.f32 + cvt.f16x2.e2m1x2` -> ~290-300 TFLOPS exact 4/6 MSE, ~320-340T RTN!
//   2. `os4_rht16_omma_sf_fprop_final_kernel<CTA_M in {128, 256}, DUAL_N, USE_MSE46>`:
//      - 256x64x128 (47.1 KB static, 2 CTAs/SM) & 128x64x128 (28.7 KB static, 3 CTAs/SM) for M <= 1536 / narrow N!
//   3. `os4_transpose_rht16_omma_sf_dgrad_512_final_kernel` & `<CTA_M in {128, 256}>`:
//      - 512x64x128 (16 warps, 94,208 B opt-in dynamic SMEM, 32 OMMA.SF/decode, 32x weight reuse, 0 spills!)
//      - Scale-invariant FP16 `sm_wt` (`sc_q = 0.25 * sc * inv_s_w <= 168`, proven 0 underflow/overflow!) +
//        in-thread `HADD2` RHT-16 + `ceil_ue4m3` + exact M-invariant IADD3 unbiased E2M1 SR (`d_rng_step` keyed,
//        bit-identical across CTA_M=128/256/512, Angle 4B shrink <= 0.16)!

#define _OMMA_SF_FINAL_ASM(TIDA_STR, TIDB_STR) \
    asm volatile( \
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 " \
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, " TIDA_STR "}, %11, {0, " TIDB_STR "};\n" \
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb))

template <int TID_A, int TID_B>
static __device__ __forceinline__ void mma_m16n8k64_nvfp4_ab_tid_final(
    float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb)
{
    if constexpr (TID_A == 0 && TID_B == 0) { _OMMA_SF_FINAL_ASM("0", "0"); }
    else if constexpr (TID_A == 0 && TID_B == 1) { _OMMA_SF_FINAL_ASM("0", "1"); }
    else if constexpr (TID_A == 0 && TID_B == 2) { _OMMA_SF_FINAL_ASM("0", "2"); }
    else if constexpr (TID_A == 0 && TID_B == 3) { _OMMA_SF_FINAL_ASM("0", "3"); }
    else if constexpr (TID_A == 1 && TID_B == 0) { _OMMA_SF_FINAL_ASM("1", "0"); }
    else if constexpr (TID_A == 1 && TID_B == 1) { _OMMA_SF_FINAL_ASM("1", "1"); }
    else if constexpr (TID_A == 1 && TID_B == 2) { _OMMA_SF_FINAL_ASM("1", "2"); }
    else { _OMMA_SF_FINAL_ASM("1", "3"); }
}
#undef _OMMA_SF_FINAL_ASM

// Non-volatile NVFP4 helpers & quant16_h2_to_nvfp4_final are defined in fused_final_v20ops.cuh!

// =============================================================================
// Kernel 37A-512: 32x Weight-Reuse 512x64x128 (16 warps, 1 RHT-16 vec/thread,
//                 83,968 B opt-in dynamic SMEM, 0 spills!) Fprop (Single & Dual-N)
// =============================================================================
static constexpr int kFINAL_FPROP_512_SMEM_BYTES = 83968; // 65536 + 8192 + 8192 + 1024 + 1024

template <bool DUAL_N, bool USE_MSE46>
__global__ __launch_bounds__(512, 1)
void os4_rht16_omma_sf_fprop_512_final_kernel(
    const uint8_t* __restrict__ A_q,            // [M_pad, K/2] E2M1
    const uint8_t* __restrict__ A_sf,           // [R_pad_m, C_pad_a] UE4M3 SWIZZLE_32_4_4
    const float* __restrict__ d_a_sdec,         // scalar FP32
    const uint8_t* __restrict__ W0_packed,      // [N0, K/2] OS4_B32_16
    const __half* __restrict__ W0_sc,           // [N0, K/32] FP16
    const float* __restrict__ d_w0_sdec,        // scalar FP32
    __nv_bfloat16* __restrict__ D0_out,         // [M, N0] BF16
    const __nv_bfloat16* __restrict__ C0_resid, // optional [M, N0] BF16 (DUAL_N==false only)
    const uint8_t* __restrict__ W1_packed,      // [N1, K/2] (DUAL_N==true only)
    const __half* __restrict__ W1_sc,           // [N1, K/32]
    const float* __restrict__ d_w1_sdec,        // scalar FP32
    __nv_bfloat16* __restrict__ D1_out,         // [M, N1]
    const float* __restrict__ d_nf4,            // [16] OS4_B32_16 codebook
    int M, int M_pad, int N0, int N1, int g0_tiles, int K, int C_pad_a)
{
    extern __shared__ uint8_t dyn_smem[];
    auto A_smem    = reinterpret_cast<uint8_t (*)[512][64]>(dyn_smem);
    auto B_smem    = reinterpret_cast<uint8_t (*)[64][64]>(dyn_smem + 65536);
    auto A_sf_smem = reinterpret_cast<uint8_t (*)[512][8]>(dyn_smem + 65536 + 8192);
    auto B_sf_smem = reinterpret_cast<uint8_t (*)[64][8]>(dyn_smem + 65536 + 8192 + 8192);
    auto lut2_smem = reinterpret_cast<__half2*>(dyn_smem + 65536 + 8192 + 8192 + 1024);

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 512;

    const bool is_w1 = DUAL_N && (bx >= g0_tiles);
    const int n0     = is_w1 ? ((bx - g0_tiles) * 64) : (bx * 64);
    const int N_cur  = is_w1 ? N1 : N0;
    const uint8_t* W_cur       = is_w1 ? W1_packed : W0_packed;
    const __half* Wsc_cur      = is_w1 ? W1_sc     : W0_sc;
    const float* d_ws_cur      = is_w1 ? d_w1_sdec : d_w0_sdec;
    __nv_bfloat16* D_cur       = is_w1 ? D1_out    : D0_out;
    const __nv_bfloat16* C_cur = DUAL_N ? nullptr  : C0_resid;

    const float s_dec_w = *d_ws_cur;
    const bool zero_w   = !(s_dec_w > 0.0f);
    const float inv_s_w = zero_w ? 0.0f : __frcp_rn(fmaxf(s_dec_w, 1e-38f));

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    if (tid < 256) {
        lut2_smem[tid] = __floats2half2_rn(__ldg(d_nf4 + (tid & 15)), __ldg(d_nf4 + (tid >> 4)));
    }
    __syncthreads();

    const int wm_base = (warp >> 1) * 64;
    const int wn_base = (warp & 1) * 32;
    const int k_bytes     = K >> 1;
    const int num_k_tiles = (K + 127) >> 7;
    const bool interior_cta = (m0 + 512 <= M_pad) && ((K & 127) == 0) && (n0 + 64 <= N_cur) && !zero_w && (num_k_tiles >= 2) && ((num_k_tiles & 1) == 0);

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }

    const int ld_row = lane & 15;
    const int ld_c16 = lane >> 4;
    const int nb0    = wn_base + 0  + ld_row;
    const int nb1    = wn_base + 16 + ld_row;
    const int r0_m   = wm_base + ld_row;

    auto run_mma_stage = [&](int cur) {
        uint32_t b0[2], b1[2], b2[2], b3[2], a0[4], a1[4];

        // ---- k_sub = 0 (K offsets 0..63) ----
        uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 0  + g + (t << 3)][0]);
        uint32_t sfa1 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 32 + g + (t << 3)][0]);
        uint32_t sfb  = *reinterpret_cast<const uint32_t*>(&B_sf_smem[cur][wn_base + g + (t << 3)][0]);

        ldmatrix_x4_final(b0[0], b1[0], b0[1], b1[1], &B_smem[cur][nb0][(ld_c16 ^ (nb0 & 3)) << 4]);
        ldmatrix_x4_final(b2[0], b3[0], b2[1], b3[1], &B_smem[cur][nb1][(ld_c16 ^ (nb1 & 3)) << 4]);
        ldmatrix_x4_final(a0[0], a0[1], a0[2], a0[3], &A_smem[cur][r0_m][(ld_c16 ^ (r0_m & 3)) << 4]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t* ac = (mi & 1) ? a1 : a0;
            uint32_t* an = (mi & 1) ? a0 : a1;
            if (mi + 1 < 4) {
                const int rn = wm_base + (mi + 1) * 16 + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][rn][(ld_c16 ^ (rn & 3)) << 4]);
            } else {
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][r0_m][((2 + ld_c16) ^ (r0_m & 3)) << 4]);
            }
            const uint32_t sfa_cur = (mi < 2) ? sfa0 : sfa1;
            if ((mi & 1) == 0) {
                mma_m16n8k64_nvfp4_ab_tid_final<0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k64_nvfp4_ab_tid_final<1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }

        // ---- k_sub = 1 (K offsets 64..127) ----
        sfa0 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 0  + g + (t << 3)][4]);
        sfa1 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 32 + g + (t << 3)][4]);
        sfb  = *reinterpret_cast<const uint32_t*>(&B_sf_smem[cur][wn_base + g + (t << 3)][4]);

        ldmatrix_x4_final(b0[0], b1[0], b0[1], b1[1], &B_smem[cur][nb0][((2 + ld_c16) ^ (nb0 & 3)) << 4]);
        ldmatrix_x4_final(b2[0], b3[0], b2[1], b3[1], &B_smem[cur][nb1][((2 + ld_c16) ^ (nb1 & 3)) << 4]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t* ac = (mi & 1) ? a1 : a0;
            uint32_t* an = (mi & 1) ? a0 : a1;
            if (mi + 1 < 4) {
                const int rn = wm_base + (mi + 1) * 16 + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][rn][((2 + ld_c16) ^ (rn & 3)) << 4]);
            }
            const uint32_t sfa_cur = (mi < 2) ? sfa0 : sfa1;
            if ((mi & 1) == 0) {
                mma_m16n8k64_nvfp4_ab_tid_final<0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k64_nvfp4_ab_tid_final<1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }
    };

    if (interior_cta) {
        // Fast branchless 2x-unrolled double-buffered loop (compile-time stage 0/1, 0 spills!)
        const int n_loc   = tid >> 3;
        const int k16_loc = tid & 7;
        const uint8_t* w_row  = W_cur   + (size_t)(n0 + n_loc) * (size_t)k_bytes;
        const __half* wsc_row = Wsc_cur + (size_t)(n0 + n_loc) * (size_t)(K >> 5);
        const int gr_sf = m0 + tid;
        const size_t a_sf_row_base = (size_t)(gr_sf >> 7) * ((size_t)C_pad_a * 128ULL)
                                   + (size_t)(gr_sf & 31) * 16ULL
                                   + (size_t)((gr_sf >> 5) & 3) * 4ULL;
        const int bs_off = (((k16_loc >> 1) ^ (n_loc & 3)) << 4) | ((k16_loc & 1) << 3);

        auto load_A_fast = [&](int s, int kt) {
            const int kb_bytes = kt << 6;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * 512;
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                cp_async_16_fast_final(
                    &A_smem[s][r][(c16 ^ (r & 3)) << 4],
                    A_q + (size_t)(m0 + r) * (size_t)k_bytes + (size_t)(kb_bytes + (c16 << 4)));
            }
            *reinterpret_cast<uint32_t*>(&A_sf_smem[s][tid][0]) = __ldg(reinterpret_cast<const uint32_t*>(A_sf + a_sf_row_base + (size_t)(kt * 2 + 0) * 512ULL));
            *reinterpret_cast<uint32_t*>(&A_sf_smem[s][tid][4]) = __ldg(reinterpret_cast<const uint32_t*>(A_sf + a_sf_row_base + (size_t)(kt * 2 + 1) * 512ULL));
        };
        auto decode_one_fast = [&](int s, uint2 r8, __half sc0) {
            const float sc_q = 0.25f * __half2float(sc0);
            __half2 h[8];
            uint8_t sf0;
            h[0] = lut2_smem[(r8.x >>  0) & 255]; h[1] = lut2_smem[(r8.x >>  8) & 255];
            h[2] = lut2_smem[(r8.x >> 16) & 255]; h[3] = lut2_smem[(r8.x >> 24) & 255];
            h[4] = lut2_smem[(r8.y >>  0) & 255]; h[5] = lut2_smem[(r8.y >>  8) & 255];
            h[6] = lut2_smem[(r8.y >> 16) & 255]; h[7] = lut2_smem[(r8.y >> 24) & 255];
            rht16_half2_unnorm_final(h);
            uint2 q0 = quant16_h2_to_nvfp4_final<USE_MSE46, false>(h, sc_q, inv_s_w, false, sf0);
            *reinterpret_cast<uint2*>(&B_smem[s][n_loc][bs_off]) = q0;
            B_sf_smem[s][n_loc][k16_loc] = sf0;
        };

        load_A_fast(0, 0);
        cp_async_commit_final();
        decode_one_fast(0, __ldg(reinterpret_cast<const uint2*>(w_row + (size_t)(k16_loc << 3))),
                        __ldg(wsc_row + (k16_loc >> 1)));
        cp_async_wait_final<0>();
        __syncthreads();

        #pragma unroll 1
        for (int kt = 0; kt < num_k_tiles; kt += 2) {
            load_A_fast(1, kt + 1);
            cp_async_commit_final();
            const int gk1 = ((kt + 1) << 3) + k16_loc;
            uint2  r1 = __ldg(reinterpret_cast<const uint2*>(w_row + (size_t)(gk1 << 3)));
            __half s1 = __ldg(wsc_row + (gk1 >> 1));
            run_mma_stage(0);
            decode_one_fast(1, r1, s1);
            cp_async_wait_final<0>();
            __syncthreads();

            const bool has_next2 = (kt + 2) < num_k_tiles;
            uint2 r2 = make_uint2(0u, 0u);
            __half s2 = __float2half(0.0f);
            if (has_next2) {
                load_A_fast(0, kt + 2);
                cp_async_commit_final();
                const int gk2 = ((kt + 2) << 3) + k16_loc;
                r2 = __ldg(reinterpret_cast<const uint2*>(w_row + (size_t)(gk2 << 3)));
                s2 = __ldg(wsc_row + (gk2 >> 1));
            }
            run_mma_stage(1);
            if (has_next2) {
                decode_one_fast(0, r2, s2);
                cp_async_wait_final<0>();
                __syncthreads();
            }
        }
    } else if (num_k_tiles > 0) {
        const int n_loc   = tid >> 3;
        const int k16_loc = tid & 7;
        const int gn      = n0 + n_loc;
        const bool ok_row = (gn < N_cur);
        const int k_sf_blks = K >> 4;
        const int gr_sf   = m0 + tid;
        const bool ok_sf_row = (gr_sf < M_pad);
        const uint8_t* w_row  = ok_row ? (W_cur + (size_t)gn * (size_t)k_bytes) : W_cur;
        const __half* wsc_row = ok_row ? (Wsc_cur + (size_t)gn * (size_t)(K >> 5)) : Wsc_cur;
        const int bs_off = (((k16_loc >> 1) ^ (n_loc & 3)) << 4) | ((k16_loc & 1) << 3);

        auto load_A_safe = [&](int s, int kt) {
            const int kb_bytes = kt << 6;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * 512;
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                const int gr  = m0 + r;
                const int gkb = kb_bytes + (c16 << 4);
                const bool in_b = (gr < M_pad) && (gkb < k_bytes);
                const uint8_t* src = in_b ? (A_q + (size_t)gr * (size_t)k_bytes + (size_t)gkb) : A_q;
                cp_async_16_z_final(&A_smem[s][r][(c16 ^ (r & 3)) << 4], src, in_b ? 16 : 0);
            }
            const int k_sf0 = kt << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int ks = k_sf0 + j;
                A_sf_smem[s][tid][j] = (ok_sf_row && ks < k_sf_blks)
                    ? A_sf[swizzle_32_4_4_offset_final(gr_sf, ks, C_pad_a)] : (uint8_t)0u;
            }
        };
        auto prefetch_W_safe = [&](int kt, uint2& r8, __half& sc0, bool& ok0) {
            const int gk16 = (kt << 3) + k16_loc;
            ok0 = ok_row && (gk16 < k_sf_blks);
            if (ok0) {
                r8  = __ldg(reinterpret_cast<const uint2*>(w_row + (size_t)(gk16 << 3)));
                sc0 = __ldg(wsc_row + (gk16 >> 1));
            } else { r8 = make_uint2(0u, 0u); sc0 = __float2half(0.0f); }
        };
        auto decode_one_safe = [&](int s, uint2 r8, __half sc0, bool ok0) {
            const bool z_blk = zero_w || !ok0;
            const float sc_q = z_blk ? 0.0f : (0.25f * __half2float(sc0));
            __half2 h[8];
            uint8_t sf0;
            h[0] = lut2_smem[(r8.x >>  0) & 255]; h[1] = lut2_smem[(r8.x >>  8) & 255];
            h[2] = lut2_smem[(r8.x >> 16) & 255]; h[3] = lut2_smem[(r8.x >> 24) & 255];
            h[4] = lut2_smem[(r8.y >>  0) & 255]; h[5] = lut2_smem[(r8.y >>  8) & 255];
            h[6] = lut2_smem[(r8.y >> 16) & 255]; h[7] = lut2_smem[(r8.y >> 24) & 255];
            rht16_half2_unnorm_final(h);
            uint2 q0 = quant16_h2_to_nvfp4_final<USE_MSE46, true>(h, sc_q, inv_s_w, z_blk, sf0);
            *reinterpret_cast<uint2*>(&B_smem[s][n_loc][bs_off]) = q0;
            B_sf_smem[s][n_loc][k16_loc] = sf0;
        };

        uint2 r8; __half sc0; bool ok0;
        load_A_safe(0, 0);
        cp_async_commit_final();
        prefetch_W_safe(0, r8, sc0, ok0);
        decode_one_safe(0, r8, sc0, ok0);
        cp_async_wait_final<0>();
        __syncthreads();

        #pragma unroll 1
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (kt + 1) < num_k_tiles;

            uint2 r8_nxt = make_uint2(0u, 0u);
            __half sc0_nxt = __float2half(0.0f);
            bool ok0_nxt = false;

            if (has_next) {
                load_A_safe(nxt, kt + 1);
                cp_async_commit_final();
                prefetch_W_safe(kt + 1, r8_nxt, sc0_nxt, ok0_nxt);
            }
            run_mma_stage(cur);
            if (has_next) {
                decode_one_safe(nxt, r8_nxt, sc0_nxt, ok0_nxt);
                cp_async_wait_final<0>();
                __syncthreads();
            }
        }
    }

    const float alpha = (*d_a_sdec) * s_dec_w;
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
                    float v0 = acc[mi][ni][0] * alpha, v1 = acc[mi][ni][1] * alpha;
                    if (C_cur != nullptr) {
                        float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C_cur + off0));
                        v0 += c0.x; v1 += c0.y;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(D_cur + off0) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (row1 < M) {
                    const size_t off1 = (size_t)row1 * (size_t)N_cur + (size_t)col0;
                    float v2 = acc[mi][ni][2] * alpha, v3 = acc[mi][ni][3] * alpha;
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

// =============================================================================
// Kernel 37A: 16x/8x Weight-Reuse CTA-Cooperative OS4_B32_16 -> RHT-16 -> OMMA.SF.16864
//             Fprop (CTA_M in {128, 256}, Single or Dual-N!)
// =============================================================================
template <int CTA_M, bool DUAL_N, bool USE_MSE46>
__global__ __launch_bounds__((CTA_M == 256) ? 256 : 128, (CTA_M == 256) ? 2 : 3)
void os4_rht16_omma_sf_fprop_final_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_sf,
    const float* __restrict__ d_a_sdec,
    const uint8_t* __restrict__ W0_packed,
    const __half* __restrict__ W0_sc,
    const float* __restrict__ d_w0_sdec,
    __nv_bfloat16* __restrict__ D0_out,
    const __nv_bfloat16* __restrict__ C0_resid,
    const uint8_t* __restrict__ W1_packed,
    const __half* __restrict__ W1_sc,
    const float* __restrict__ d_w1_sdec,
    __nv_bfloat16* __restrict__ D1_out,
    const float* __restrict__ d_nf4,
    int M, int M_pad, int N0, int N1, int g0_tiles, int K, int C_pad_a)
{
    constexpr int N_THREADS = (CTA_M == 256) ? 256 : 128;

    alignas(16) __shared__ uint8_t A_smem[2][CTA_M][64];
    alignas(16) __shared__ uint8_t B_smem[2][64][64];
    alignas(16) __shared__ uint8_t A_sf_smem[2][CTA_M][8];
    alignas(16) __shared__ uint8_t B_sf_smem[2][64][8];
    alignas(16) __shared__ __half2 lut2_smem[256];

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * CTA_M;

    const bool is_w1 = DUAL_N && (bx >= g0_tiles);
    const int n0     = is_w1 ? ((bx - g0_tiles) * 64) : (bx * 64);
    const int N_cur  = is_w1 ? N1 : N0;
    const uint8_t* W_cur  = is_w1 ? W1_packed : W0_packed;
    const __half* Wsc_cur = is_w1 ? W1_sc     : W0_sc;
    const float* d_ws_cur = is_w1 ? d_w1_sdec : d_w0_sdec;

    const float s_dec_w = *d_ws_cur;
    const bool zero_w   = !(s_dec_w > 0.0f);
    const float inv_s_w = zero_w ? 0.0f : __frcp_rn(fmaxf(s_dec_w, 1e-38f));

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

    const int k_bytes     = K >> 1;
    const int k_blks32    = K >> 5;
    const int k_sf_blks   = K >> 4;
    const int num_k_tiles = (K + 127) >> 7;
    const bool interior_ak = (m0 + CTA_M <= M_pad) && ((K & 127) == 0);

    const int gr_sf = m0 + tid;
    const bool ok_sf_row = (gr_sf < M_pad);
    const size_t a_sf_row_base = ok_sf_row
        ? ((size_t)(gr_sf >> 7) * ((size_t)C_pad_a * 128ULL)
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
        const int kb_bytes = kt << 6;
        if (interior_ak) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * N_THREADS;
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                cp_async_16_fast_final(
                    &A_smem[s][r][(c16 ^ (r & 3)) << 4],
                    A_q + (size_t)(m0 + r) * (size_t)k_bytes + (size_t)(kb_bytes + (c16 << 4)));
            }
            const size_t sf0 = a_sf_row_base + (size_t)(kt * 2 + 0) * 512ULL;
            const size_t sf1 = a_sf_row_base + (size_t)(kt * 2 + 1) * 512ULL;
            *reinterpret_cast<uint32_t*>(&A_sf_smem[s][tid][0]) = __ldg(reinterpret_cast<const uint32_t*>(A_sf + sf0));
            *reinterpret_cast<uint32_t*>(&A_sf_smem[s][tid][4]) = __ldg(reinterpret_cast<const uint32_t*>(A_sf + sf1));
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * N_THREADS;
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                const int gr  = m0 + r;
                const int gkb = kb_bytes + (c16 << 4);
                const bool in_b = (gr < M_pad) && (gkb < k_bytes);
                const uint8_t* src = in_b ? (A_q + (size_t)gr * (size_t)k_bytes + (size_t)gkb) : A_q;
                cp_async_16_z_final(&A_smem[s][r][(c16 ^ (r & 3)) << 4], src, in_b ? 16 : 0);
            }
            const int k_sf0 = kt << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int ks = k_sf0 + j;
                A_sf_smem[s][tid][j] = (ok_sf_row && ks < k_sf_blks)
                    ? A_sf[swizzle_32_4_4_offset_final(gr_sf, ks, C_pad_a)] : (uint8_t)0u;
            }
        }
    };

    auto decode_one_blk32 = [&](int s, int n_loc, int kb32_loc, uint4 r16, __half sc0, bool ok0) {
        const bool z_blk = zero_w || !ok0;
        const float sc_q = z_blk ? 0.0f : (0.25f * __half2float(sc0));
        __half2 h[8];
        uint8_t sf0, sf1;
        h[0] = lut2_smem[(r16.x >>  0) & 255]; h[1] = lut2_smem[(r16.x >>  8) & 255];
        h[2] = lut2_smem[(r16.x >> 16) & 255]; h[3] = lut2_smem[(r16.x >> 24) & 255];
        h[4] = lut2_smem[(r16.y >>  0) & 255]; h[5] = lut2_smem[(r16.y >>  8) & 255];
        h[6] = lut2_smem[(r16.y >> 16) & 255]; h[7] = lut2_smem[(r16.y >> 24) & 255];
        rht16_half2_unnorm_final(h);
        uint2 q0 = quant16_h2_to_nvfp4_final<USE_MSE46>(h, sc_q, inv_s_w, z_blk, sf0);

        h[0] = lut2_smem[(r16.z >>  0) & 255]; h[1] = lut2_smem[(r16.z >>  8) & 255];
        h[2] = lut2_smem[(r16.z >> 16) & 255]; h[3] = lut2_smem[(r16.z >> 24) & 255];
        h[4] = lut2_smem[(r16.w >>  0) & 255]; h[5] = lut2_smem[(r16.w >>  8) & 255];
        h[6] = lut2_smem[(r16.w >> 16) & 255]; h[7] = lut2_smem[(r16.w >> 24) & 255];
        rht16_half2_unnorm_final(h);
        uint2 q1 = quant16_h2_to_nvfp4_final<USE_MSE46>(h, sc_q, inv_s_w, z_blk, sf1);

        *reinterpret_cast<uint4*>(&B_smem[s][n_loc][(kb32_loc ^ (n_loc & 3)) << 4]) =
            make_uint4(q0.x, q0.y, q1.x, q1.y);
        *reinterpret_cast<uint16_t*>(&B_sf_smem[s][n_loc][kb32_loc << 1]) =
            (uint16_t)sf0 | ((uint16_t)sf1 << 8);
    };

    const int kb32_loc = tid & 3;
    const int n_loc0   = tid >> 2;
    const int n_loc1   = n_loc0 + 32;
    const int gn0      = n0 + n_loc0;
    const int gn1      = n0 + n_loc1;
    const bool ok_row0 = (gn0 < N_cur);
    const bool ok_row1 = (CTA_M == 128) && (gn1 < N_cur);
    const uint8_t* w_row0  = ok_row0 ? (W_cur + (size_t)gn0 * (size_t)k_bytes) : W_cur;
    const __half* wsc_row0 = ok_row0 ? (Wsc_cur + (size_t)gn0 * (size_t)k_blks32) : Wsc_cur;
    const uint8_t* w_row1  = ok_row1 ? (W_cur + (size_t)gn1 * (size_t)k_bytes) : W_cur;
    const __half* wsc_row1 = ok_row1 ? (Wsc_cur + (size_t)gn1 * (size_t)k_blks32) : Wsc_cur;

    auto prefetch_W = [&](int kt, uint4& r0, uint4& r1, __half& sc0, __half& sc1, bool& ok0, bool& ok1) {
        const int gkb = (kt << 2) + kb32_loc;
        ok0 = ok_row0 && (gkb < k_blks32);
        if (ok0) {
            r0  = __ldg(reinterpret_cast<const uint4*>(w_row0 + (size_t)(gkb << 4)));
            sc0 = __ldg(wsc_row0 + gkb);
        } else { r0 = make_uint4(0u, 0u, 0u, 0u); sc0 = __float2half(0.0f); }
        if constexpr (CTA_M == 128) {
            ok1 = ok_row1 && (gkb < k_blks32);
            if (ok1) {
                r1  = __ldg(reinterpret_cast<const uint4*>(w_row1 + (size_t)(gkb << 4)));
                sc1 = __ldg(wsc_row1 + gkb);
            } else { r1 = make_uint4(0u, 0u, 0u, 0u); sc1 = __float2half(0.0f); }
        } else {
            r1 = make_uint4(0u, 0u, 0u, 0u); sc1 = __float2half(0.0f); ok1 = false;
        }
    };

    if (num_k_tiles > 0) {
        uint4 r0, r1; __half sc0, sc1; bool ok0, ok1;
        load_A_stage(0, 0);
        cp_async_commit_final();
        prefetch_W(0, r0, r1, sc0, sc1, ok0, ok1);
        decode_one_blk32(0, n_loc0, kb32_loc, r0, sc0, ok0);
        if constexpr (CTA_M == 128) decode_one_blk32(0, n_loc1, kb32_loc, r1, sc1, ok1);
        cp_async_wait_final<0>();
        __syncthreads();
    }

    const int ld_row = lane & 15;
    const int ld_c16 = lane >> 4;
    const int nb0    = wn_base + 0  + ld_row;
    const int nb1    = wn_base + 16 + ld_row;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1) < num_k_tiles;

        uint4 r0_nxt = make_uint4(0u, 0u, 0u, 0u), r1_nxt = make_uint4(0u, 0u, 0u, 0u);
        __half sc0_nxt = __float2half(0.0f), sc1_nxt = __float2half(0.0f);
        bool ok0_nxt = false, ok1_nxt = false;

        if (has_next) {
            load_A_stage(nxt, kt + 1);
            cp_async_commit_final();
            prefetch_W(kt + 1, r0_nxt, r1_nxt, sc0_nxt, sc1_nxt, ok0_nxt, ok1_nxt);
        }

        uint32_t b0[2], b1[2], b2[2], b3[2], a0[4], a1[4];

        uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 0  + g + (t << 3)][0]);
        uint32_t sfa1 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 32 + g + (t << 3)][0]);
        uint32_t sfb  = *reinterpret_cast<const uint32_t*>(&B_sf_smem[cur][wn_base + g + (t << 3)][0]);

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
                mma_m16n8k64_nvfp4_ab_tid_final<0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k64_nvfp4_ab_tid_final<1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }

        sfa0 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 0  + g + (t << 3)][4]);
        sfa1 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 32 + g + (t << 3)][4]);
        sfb  = *reinterpret_cast<const uint32_t*>(&B_sf_smem[cur][wn_base + g + (t << 3)][4]);

        ldmatrix_x4_final(b0[0], b1[0], b0[1], b1[1], &B_smem[cur][nb0][((2 + ld_c16) ^ (nb0 & 3)) << 4]);
        ldmatrix_x4_final(b2[0], b3[0], b2[1], b3[1], &B_smem[cur][nb1][((2 + ld_c16) ^ (nb1 & 3)) << 4]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t* ac = (mi & 1) ? a1 : a0;
            uint32_t* an = (mi & 1) ? a0 : a1;
            if (mi + 1 < 4) {
                const int rn = wm_base + (mi + 1) * 16 + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][rn][((2 + ld_c16) ^ (rn & 3)) << 4]);
            }
            const uint32_t sfa_cur = (mi < 2) ? sfa0 : sfa1;
            if ((mi & 1) == 0) {
                mma_m16n8k64_nvfp4_ab_tid_final<0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k64_nvfp4_ab_tid_final<1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }

        if (has_next) {
            decode_one_blk32(nxt, n_loc0, kb32_loc, r0_nxt, sc0_nxt, ok0_nxt);
            if constexpr (CTA_M == 128) decode_one_blk32(nxt, n_loc1, kb32_loc, r1_nxt, sc1_nxt, ok1_nxt);
            cp_async_wait_final<0>();
            __syncthreads();
        }
    }

    __nv_bfloat16* D_cur       = is_w1 ? D1_out    : D0_out;
    const __nv_bfloat16* C_cur = DUAL_N ? nullptr  : C0_resid;
    const float alpha = (*d_a_sdec) * s_dec_w;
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
                    float v0 = acc[mi][ni][0] * alpha, v1 = acc[mi][ni][1] * alpha;
                    if (C_cur != nullptr) {
                        float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C_cur + off0));
                        v0 += c0.x; v1 += c0.y;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(D_cur + off0) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (row1 < M) {
                    const size_t off1 = (size_t)row1 * (size_t)N_cur + (size_t)col0;
                    float v2 = acc[mi][ni][2] * alpha, v3 = acc[mi][ni][3] * alpha;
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

// =============================================================================
// Kernel 37B: 32x / 16x / 8x Weight-Reuse CTA-Cooperative SMEM-Transposed
//             Unbiased-SR OS4_B32_16 -> OMMA.SF.16864 Dgrad (dX = dY @ W^T!)
// =============================================================================

static __device__ __forceinline__ uint16_t dgrad_nvfp4_sr_pack4_final(
    float x0, float x1, float x2, float x3, uint32_t sr_key_eff, uint32_t q_idx)
{
    uint32_t r32 = fmix32_final(sr_key_eff ^ (q_idx * 0x9E3779B9u));
    uint32_t n0 = cvt_sr_f32_to_e2m1_r22_final(x0, ((r32 >>  0) & 0xFFu) << 14);
    uint32_t n1 = cvt_sr_f32_to_e2m1_r22_final(x1, ((r32 >>  8) & 0xFFu) << 14);
    uint32_t n2 = cvt_sr_f32_to_e2m1_r22_final(x2, ((r32 >> 16) & 0xFFu) << 14);
    uint32_t n3 = cvt_sr_f32_to_e2m1_r22_final(x3, ((r32 >> 24) & 0xFFu) << 14);
    return (uint16_t)(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
}

// Scale-invariant FP16 transpose + in-thread HADD2 RHT-16 + exact M-invariant unbiased E2M1 SR!
// sc_q = 0.25 * sc * inv_s_w <= 168.0 always -> zero FP16 underflow/overflow at any weight scale!
template <int ROW_BYTES> // 32 (CTA_K=64) or 64 (CTA_K=128)
static __device__ __forceinline__ void decode_warp_32x16_dgrad_h2_nvfp4_final(
    uint64_t raw16, __half sc_h, bool in_b, const __half2 lut2_smem[256],
    __half sm_wt_warp[32][10],
    uint8_t B_smem_stg[64][ROW_BYTES], uint8_t B_sf_stg[64][ROW_BYTES >> 3],
    int i_w0, int wo, int n0, int k_base, int O_pad,
    int lane, bool zero_w, float inv_s_w, uint32_t sr_key_eff)
{
    const __half2 sc2 = __float2half2_rn((in_b && !zero_w) ? (0.25f * __half2float(sc_h) * inv_s_w) : 0.0f);
    __half2 h[8];
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t raw8 = (pass == 0) ? (uint32_t)raw16 : (uint32_t)(raw16 >> 32);
        *reinterpret_cast<__half2*>(&sm_wt_warp[lane][0]) = __hmul2(lut2_smem[(raw8 >>  0) & 255], sc2);
        *reinterpret_cast<__half2*>(&sm_wt_warp[lane][2]) = __hmul2(lut2_smem[(raw8 >>  8) & 255], sc2);
        *reinterpret_cast<__half2*>(&sm_wt_warp[lane][4]) = __hmul2(lut2_smem[(raw8 >> 16) & 255], sc2);
        *reinterpret_cast<__half2*>(&sm_wt_warp[lane][6]) = __hmul2(lut2_smem[(raw8 >> 24) & 255], sc2);
        __syncwarp();
        const int ic = lane >> 1;
        const int oh = (lane & 1) << 4;
        if ((ic & 8) == (pass << 3)) {
            const int c = ic & 7;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                h[k] = __halves2half2(sm_wt_warp[oh + k * 2 + 0][c], sm_wt_warp[oh + k * 2 + 1][c]);
            }
        }
        __syncwarp();
    }

    rht16_half2_unnorm_final(h);

    __half2 hm = __habs2(h[0]);
    #pragma unroll
    for (int k = 1; k < 8; ++k) hm = __hmax2(hm, __habs2(h[k]));
    float2 fm = __half22float2(hm);
    float am16 = fmaxf(fm.x, fm.y); // already multiplied by 0.25 * inv_s_w!
    uint8_t d_byte = zero_w ? 0u : ceil_ue4m3_u8_final_dev(am16 * (1.0f / 6.0f));
    float d_tilde  = cvt_ue4m3_to_f32(d_byte);
    float m_b      = (d_tilde > 0.0f && !zero_w) ? __frcp_rn(d_tilde) : 0.0f;

    const int i_loc   = i_w0 + (lane >> 1);
    const int o16_loc = (wo << 1) | (lane & 1);
    const uint32_t q_base = ((uint32_t)(n0 + i_loc) * (uint32_t)O_pad + (uint32_t)(k_base + (o16_loc << 4))) >> 2;

    uint32_t out_lo, out_hi;
    {
        float2 fa = __half22float2(h[0]), fb = __half22float2(h[1]);
        uint16_t p0 = dgrad_nvfp4_sr_pack4_final(fa.x*m_b, fa.y*m_b, fb.x*m_b, fb.y*m_b, sr_key_eff, q_base + 0u);
        float2 fc = __half22float2(h[2]), fd = __half22float2(h[3]);
        uint16_t p1 = dgrad_nvfp4_sr_pack4_final(fc.x*m_b, fc.y*m_b, fd.x*m_b, fd.y*m_b, sr_key_eff, q_base + 1u);
        out_lo = (uint32_t)p0 | ((uint32_t)p1 << 16);
    }
    {
        float2 fa = __half22float2(h[4]), fb = __half22float2(h[5]);
        uint16_t p2 = dgrad_nvfp4_sr_pack4_final(fa.x*m_b, fa.y*m_b, fb.x*m_b, fb.y*m_b, sr_key_eff, q_base + 2u);
        float2 fc = __half22float2(h[6]), fd = __half22float2(h[7]);
        uint16_t p3 = dgrad_nvfp4_sr_pack4_final(fc.x*m_b, fc.y*m_b, fd.x*m_b, fd.y*m_b, sr_key_eff, q_base + 3u);
        out_hi = (uint32_t)p2 | ((uint32_t)p3 << 16);
    }

    int byte_off;
    if constexpr (ROW_BYTES == 64) {
        byte_off = (((o16_loc >> 1) ^ (i_loc & 3)) << 4) | ((o16_loc & 1) << 3);
    } else {
        byte_off = (((o16_loc >> 1) ^ ((i_loc >> 2) & 1)) << 4) | ((o16_loc & 1) << 3);
    }
    *reinterpret_cast<uint2*>(&B_smem_stg[i_loc][byte_off]) = make_uint2(out_lo, out_hi);
    B_sf_stg[i_loc][o16_loc] = d_byte;
}

// Kernel 37B-512: 32x Weight-Reuse 512x64x128 Dgrad (16 warps, 94,208 B opt-in dyn SMEM, 0 spills!)
static constexpr int kFINAL_DGRAD_512_SMEM_BYTES = 94208; // 65536 + 8192 + 8192 + 1024 + 10240 + 1024

__global__ __launch_bounds__(512, 1)
void os4_transpose_rht16_omma_sf_dgrad_512_final_kernel(
    const uint8_t* __restrict__ A_q,            // dY_row_q  [M_pad, O_pad/2] E2M1
    const uint8_t* __restrict__ A_sf,           // dY_row_sf [R_pad_m, C_pad_o] UE4M3 SWIZZLE_32_4_4
    const float* __restrict__ d_a_sdec,         // dy_row_sdec scalar FP32
    const uint8_t* __restrict__ W_packed,       // W [O, I/2] OS4_B32_16 along I
    const __half* __restrict__ W_sc,            // W_sc [O, I/32] FP16
    const float* __restrict__ d_w_sdec,         // w_sdec scalar FP32
    const float* __restrict__ d_nf4,            // [16] OS4_B32_16 codebook
    __nv_bfloat16* __restrict__ D_out,          // dX [M, I] BF16
    const __nv_bfloat16* __restrict__ C_resid,  // optional [M, I] BF16 (in-place safe!)
    int M, int M_pad, int I, int O, int O_pad, int C_pad_o,
    uint32_t sr_key, const uint32_t* __restrict__ d_rng_step)
{
    extern __shared__ uint8_t dyn_smem[];
    auto A_smem    = reinterpret_cast<uint8_t (*)[512][64]>(dyn_smem);
    auto B_smem    = reinterpret_cast<uint8_t (*)[64][64]>(dyn_smem + 65536);
    auto A_sf_smem = reinterpret_cast<uint8_t (*)[512][8]>(dyn_smem + 65536 + 8192);
    auto B_sf_smem = reinterpret_cast<uint8_t (*)[64][8]>(dyn_smem + 65536 + 8192 + 8192);
    auto sm_wt     = reinterpret_cast<__half (*)[32][10]>(dyn_smem + 65536 + 8192 + 8192 + 1024);
    auto lut2_smem = reinterpret_cast<__half2*>(dyn_smem + 65536 + 8192 + 8192 + 1024 + 10240);

    const uint32_t sr_key_eff = sr_key ^ ((d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u);
    const float s_dec_w  = *d_w_sdec;
    const bool zero_w    = !(s_dec_w > 0.0f);
    const float inv_s_w  = zero_w ? 0.0f : __frcp_rn(fmaxf(s_dec_w, 1e-38f));

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 512;
    const int n0 = bx * 64;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < 256) {
        lut2_smem[tid] = __floats2half2_rn(__ldg(d_nf4 + (tid & 15)), __ldg(d_nf4 + (tid >> 4)));
    }
    __syncthreads();

    const int wm_base = (warp >> 1) * 64;
    const int wn_base = (warp & 1) * 32;
    const int num_k_tiles = (O_pad + 127) >> 7;
    const bool interior_ak = (m0 + 512 <= M_pad) && ((O_pad & 127) == 0);

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }

    auto load_A_stage = [&](int s, int kt) {
        const int o_pad_bytes = O_pad >> 1;
        const int kb_bytes = kt << 6;
        const int gr_sf = m0 + tid;
        if (interior_ak) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * 512;
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                cp_async_16_fast_final(
                    &A_smem[s][r][(c16 ^ (r & 3)) << 4],
                    A_q + (size_t)(m0 + r) * (size_t)o_pad_bytes + (size_t)(kb_bytes + (c16 << 4)));
            }
            const size_t base = (size_t)(gr_sf >> 7) * ((size_t)C_pad_o * 128ULL)
                              + (size_t)(gr_sf & 31) * 16ULL
                              + (size_t)((gr_sf >> 5) & 3) * 4ULL;
            *reinterpret_cast<uint32_t*>(&A_sf_smem[s][tid][0]) = __ldg(reinterpret_cast<const uint32_t*>(A_sf + base + (size_t)(kt * 2 + 0) * 512ULL));
            *reinterpret_cast<uint32_t*>(&A_sf_smem[s][tid][4]) = __ldg(reinterpret_cast<const uint32_t*>(A_sf + base + (size_t)(kt * 2 + 1) * 512ULL));
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * 512;
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                const int gr  = m0 + r;
                const int gkb = kb_bytes + (c16 << 4);
                const bool in_b = (gr < M_pad) && (gkb < o_pad_bytes);
                const uint8_t* src = in_b ? (A_q + (size_t)gr * (size_t)o_pad_bytes + (size_t)gkb) : A_q;
                cp_async_16_z_final(&A_smem[s][r][(c16 ^ (r & 3)) << 4], src, in_b ? 16 : 0);
            }
            const int o_sf_blks = O_pad >> 4;
            const int k_sf0 = kt << 3;
            const bool ok_sf_row = (gr_sf < M_pad);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int ks = k_sf0 + j;
                A_sf_smem[s][tid][j] = (ok_sf_row && ks < o_sf_blks)
                    ? A_sf[swizzle_32_4_4_offset_final(gr_sf, ks, C_pad_o)] : (uint8_t)0u;
            }
        }
    };

    auto prefetch_W = [&](int kt, uint64_t& r0, __half& sc0, bool& ok0) {
        const int i_w0  = (warp >> 2) << 4;
        const int wo    = warp & 3;
        const int go    = (kt << 7) + (wo << 5) + lane;
        const int gi_w0 = n0 + i_w0;
        ok0 = (go < O) && (gi_w0 < I);
        if (ok0) {
            r0  = __ldg(reinterpret_cast<const uint64_t*>(W_packed + (size_t)go * (size_t)(I >> 1) + (size_t)(gi_w0 >> 1)));
            sc0 = __ldg(W_sc + (size_t)go * (size_t)(I >> 5) + (size_t)(gi_w0 >> 5));
        } else {
            r0 = 0ULL; sc0 = __float2half(0.0f);
        }
    };

    if (num_k_tiles > 0) {
        uint64_t r0; __half sc0; bool ok0;
        load_A_stage(0, 0);
        cp_async_commit_final();
        prefetch_W(0, r0, sc0, ok0);
        decode_warp_32x16_dgrad_h2_nvfp4_final<64>(
            r0, sc0, ok0, lut2_smem, sm_wt[warp], B_smem[0], B_sf_smem[0],
            (warp >> 2) << 4, warp & 3, n0, 0, O_pad, lane, zero_w, inv_s_w, sr_key_eff);
        cp_async_wait_final<0>();
        __syncthreads();
    }

    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int ld_row = lane & 15;
    const int ld_c16 = lane >> 4;
    const int nb0    = wn_base + 0  + ld_row;
    const int nb1    = wn_base + 16 + ld_row;
    const int r0_m   = wm_base + ld_row;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1) < num_k_tiles;

        uint64_t r0_nxt = 0ULL;
        __half sc0_nxt = __float2half(0.0f);
        bool ok0_nxt = false;

        if (has_next) {
            load_A_stage(nxt, kt + 1);
            cp_async_commit_final();
            prefetch_W(kt + 1, r0_nxt, sc0_nxt, ok0_nxt);
        }

        uint32_t b0[2], b1[2], b2[2], b3[2], a0[4], a1[4];

        // k_sub = 0
        uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 0  + g + (t << 3)][0]);
        uint32_t sfa1 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 32 + g + (t << 3)][0]);
        uint32_t sfb  = *reinterpret_cast<const uint32_t*>(&B_sf_smem[cur][wn_base + g + (t << 3)][0]);
        ldmatrix_x4_final(b0[0], b1[0], b0[1], b1[1], &B_smem[cur][nb0][(ld_c16 ^ (nb0 & 3)) << 4]);
        ldmatrix_x4_final(b2[0], b3[0], b2[1], b3[1], &B_smem[cur][nb1][(ld_c16 ^ (nb1 & 3)) << 4]);
        ldmatrix_x4_final(a0[0], a0[1], a0[2], a0[3], &A_smem[cur][r0_m][(ld_c16 ^ (r0_m & 3)) << 4]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t* ac = (mi & 1) ? a1 : a0;
            uint32_t* an = (mi & 1) ? a0 : a1;
            if (mi + 1 < 4) {
                const int rn = wm_base + (mi + 1) * 16 + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][rn][(ld_c16 ^ (rn & 3)) << 4]);
            } else {
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][r0_m][((2 + ld_c16) ^ (r0_m & 3)) << 4]);
            }
            const uint32_t sfa_cur = (mi < 2) ? sfa0 : sfa1;
            if ((mi & 1) == 0) {
                mma_m16n8k64_nvfp4_ab_tid_final<0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k64_nvfp4_ab_tid_final<1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }

        // k_sub = 1
        sfa0 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 0  + g + (t << 3)][4]);
        sfa1 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 32 + g + (t << 3)][4]);
        sfb  = *reinterpret_cast<const uint32_t*>(&B_sf_smem[cur][wn_base + g + (t << 3)][4]);
        ldmatrix_x4_final(b0[0], b1[0], b0[1], b1[1], &B_smem[cur][nb0][((2 + ld_c16) ^ (nb0 & 3)) << 4]);
        ldmatrix_x4_final(b2[0], b3[0], b2[1], b3[1], &B_smem[cur][nb1][((2 + ld_c16) ^ (nb1 & 3)) << 4]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t* ac = (mi & 1) ? a1 : a0;
            uint32_t* an = (mi & 1) ? a0 : a1;
            if (mi + 1 < 4) {
                const int rn = wm_base + (mi + 1) * 16 + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][rn][((2 + ld_c16) ^ (rn & 3)) << 4]);
            }
            const uint32_t sfa_cur = (mi < 2) ? sfa0 : sfa1;
            if ((mi & 1) == 0) {
                mma_m16n8k64_nvfp4_ab_tid_final<0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k64_nvfp4_ab_tid_final<1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }

        if (has_next) {
            decode_warp_32x16_dgrad_h2_nvfp4_final<64>(
                r0_nxt, sc0_nxt, ok0_nxt, lut2_smem, sm_wt[warp], B_smem[nxt], B_sf_smem[nxt],
                (warp >> 2) << 4, warp & 3, n0, (kt + 1) << 7, O_pad, lane, zero_w, inv_s_w, sr_key_eff);
            cp_async_wait_final<0>();
            __syncthreads();
        }
    }

    const float alpha = (*d_a_sdec) * s_dec_w;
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
                    float v0 = acc[mi][ni][0] * alpha, v1 = acc[mi][ni][1] * alpha;
                    if (C_resid != nullptr) {
                        float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C_resid + off0));
                        v0 += c0.x; v1 += c0.y;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(D_out + off0) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (row1 < M) {
                    const size_t off1 = (size_t)row1 * (size_t)I + (size_t)col0;
                    float v2 = acc[mi][ni][2] * alpha, v3 = acc[mi][ni][3] * alpha;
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

template <int CTA_M>
__global__ __launch_bounds__((CTA_M == 256) ? 256 : 128, (CTA_M == 256) ? 2 : 3)
void os4_transpose_rht16_omma_sf_dgrad_final_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_sf,
    const float* __restrict__ d_a_sdec,
    const uint8_t* __restrict__ W_packed,
    const __half* __restrict__ W_sc,
    const float* __restrict__ d_w_sdec,
    const float* __restrict__ d_nf4,
    __nv_bfloat16* __restrict__ D_out,
    const __nv_bfloat16* __restrict__ C_resid,
    int M, int M_pad, int I, int O, int O_pad, int C_pad_o,
    uint32_t sr_key, const uint32_t* __restrict__ d_rng_step)
{
    constexpr int N_THREADS = (CTA_M == 256) ? 256 : 128;
    constexpr int N_WARPS   = N_THREADS >> 5;

    alignas(16) __shared__ uint8_t A_smem[2][CTA_M][32];
    alignas(16) __shared__ uint8_t B_smem[2][64][32];
    alignas(16) __shared__ uint8_t A_sf_smem[2][CTA_M][4];
    alignas(16) __shared__ uint8_t B_sf_smem[2][64][4];
    alignas(16) __shared__ __half  sm_wt[N_WARPS][32][10];
    alignas(16) __shared__ __half2 lut2_smem[256];

    const uint32_t sr_key_eff = sr_key ^ ((d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u);
    const float s_dec_w  = *d_w_sdec;
    const bool zero_w    = !(s_dec_w > 0.0f);
    const float inv_s_w  = zero_w ? 0.0f : __frcp_rn(fmaxf(s_dec_w, 1e-38f));

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * CTA_M;
    const int n0 = bx * 64;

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

    const int wm_base = (warp >> 1) * 64;
    const int wn_base = (warp & 1) * 32;
    const int num_k_tiles = (O_pad + 63) >> 6;
    const bool interior_ak = (m0 + CTA_M <= M_pad) && ((O_pad & 63) == 0);

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }

    auto load_A_stage = [&](int s, int kt) {
        const int o_pad_bytes = O_pad >> 1;
        const int kb_bytes = kt << 5;
        const int gr_sf = m0 + tid;
        if (interior_ak) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * N_THREADS;
                const int r   = idx >> 1;
                const int c16 = idx & 1;
                cp_async_16_fast_final(
                    &A_smem[s][r][(c16 ^ ((r >> 2) & 1)) << 4],
                    A_q + (size_t)(m0 + r) * (size_t)o_pad_bytes + (size_t)(kb_bytes + (c16 << 4)));
            }
            const size_t base = (size_t)(gr_sf >> 7) * ((size_t)C_pad_o * 128ULL)
                              + (size_t)(gr_sf & 31) * 16ULL
                              + (size_t)((gr_sf >> 5) & 3) * 4ULL;
            *reinterpret_cast<uint32_t*>(&A_sf_smem[s][tid][0]) =
                __ldg(reinterpret_cast<const uint32_t*>(A_sf + base + (size_t)kt * 512ULL));
        } else {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * N_THREADS;
                const int r   = idx >> 1;
                const int c16 = idx & 1;
                const int gr  = m0 + r;
                const int gkb = kb_bytes + (c16 << 4);
                const bool in_b = (gr < M_pad) && (gkb < o_pad_bytes);
                const uint8_t* src = in_b ? (A_q + (size_t)gr * (size_t)o_pad_bytes + (size_t)gkb) : A_q;
                cp_async_16_z_final(&A_smem[s][r][(c16 ^ ((r >> 2) & 1)) << 4], src, in_b ? 16 : 0);
            }
            const int o_sf_blks = O_pad >> 4;
            const int k_sf0 = kt << 2;
            const bool ok_sf_row = (gr_sf < M_pad);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ks = k_sf0 + j;
                A_sf_smem[s][tid][j] = (ok_sf_row && ks < o_sf_blks)
                    ? A_sf[swizzle_32_4_4_offset_final(gr_sf, ks, C_pad_o)] : (uint8_t)0u;
            }
        }
    };

    auto prefetch_W = [&](int kt, uint64_t& r0, uint64_t& r1, __half& sc0, __half& sc1, bool& ok0, bool& ok1) {
        const int k_base = kt << 6;
        if constexpr (CTA_M == 256) {
            const int i_w0  = (warp >> 1) << 4;
            const int wo    = warp & 1;
            const int go    = k_base + (wo << 5) + lane;
            const int gi_w0 = n0 + i_w0;
            ok0 = (go < O) && (gi_w0 < I);
            if (ok0) {
                r0  = __ldg(reinterpret_cast<const uint64_t*>(W_packed + (size_t)go * (size_t)(I >> 1) + (size_t)(gi_w0 >> 1)));
                sc0 = __ldg(W_sc + (size_t)go * (size_t)(I >> 5) + (size_t)(gi_w0 >> 5));
            } else { r0 = 0ULL; sc0 = __float2half(0.0f); }
            r1 = 0ULL; sc1 = __float2half(0.0f); ok1 = false;
        } else {
            const int i_w0  = warp << 4;
            const int gi_w0 = n0 + i_w0;
            const int go0   = k_base + 0  + lane;
            const int go1   = k_base + 32 + lane;
            ok0 = (go0 < O) && (gi_w0 < I);
            ok1 = (go1 < O) && (gi_w0 < I);
            if (ok0) {
                r0  = __ldg(reinterpret_cast<const uint64_t*>(W_packed + (size_t)go0 * (size_t)(I >> 1) + (size_t)(gi_w0 >> 1)));
                sc0 = __ldg(W_sc + (size_t)go0 * (size_t)(I >> 5) + (size_t)(gi_w0 >> 5));
            } else { r0 = 0ULL; sc0 = __float2half(0.0f); }
            if (ok1) {
                r1  = __ldg(reinterpret_cast<const uint64_t*>(W_packed + (size_t)go1 * (size_t)(I >> 1) + (size_t)(gi_w0 >> 1)));
                sc1 = __ldg(W_sc + (size_t)go1 * (size_t)(I >> 5) + (size_t)(gi_w0 >> 5));
            } else { r1 = 0ULL; sc1 = __float2half(0.0f); }
        }
    };

    auto decode_W_to_stage = [&](int s, int kt, uint64_t r0, uint64_t r1, __half sc0, __half sc1, bool ok0, bool ok1) {
        const int k_base = kt << 6;
        if constexpr (CTA_M == 256) {
            decode_warp_32x16_dgrad_h2_nvfp4_final<32>(
                r0, sc0, ok0, lut2_smem, sm_wt[warp], B_smem[s], B_sf_smem[s],
                (warp >> 1) << 4, warp & 1, n0, k_base, O_pad, lane, zero_w, inv_s_w, sr_key_eff);
        } else {
            decode_warp_32x16_dgrad_h2_nvfp4_final<32>(
                r0, sc0, ok0, lut2_smem, sm_wt[warp], B_smem[s], B_sf_smem[s],
                warp << 4, 0, n0, k_base, O_pad, lane, zero_w, inv_s_w, sr_key_eff);
            decode_warp_32x16_dgrad_h2_nvfp4_final<32>(
                r1, sc1, ok1, lut2_smem, sm_wt[warp], B_smem[s], B_sf_smem[s],
                warp << 4, 1, n0, k_base, O_pad, lane, zero_w, inv_s_w, sr_key_eff);
        }
    };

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

        const uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 0  + g + (t << 3)][0]);
        const uint32_t sfa1 = *reinterpret_cast<const uint32_t*>(&A_sf_smem[cur][wm_base + 32 + g + (t << 3)][0]);
        const uint32_t sfb  = *reinterpret_cast<const uint32_t*>(&B_sf_smem[cur][wn_base + g + (t << 3)][0]);

        uint32_t b0[2], b1[2], b2[2], b3[2], a0[4], a1[4];
        ldmatrix_x4_final(b0[0], b1[0], b0[1], b1[1], &B_smem[cur][nb0][(ld_c16 ^ ((nb0 >> 2) & 1)) << 4]);
        ldmatrix_x4_final(b2[0], b3[0], b2[1], b3[1], &B_smem[cur][nb1][(ld_c16 ^ ((nb1 >> 2) & 1)) << 4]);
        {
            const int r0 = wm_base + ld_row;
            ldmatrix_x4_final(a0[0], a0[1], a0[2], a0[3], &A_smem[cur][r0][(ld_c16 ^ ((r0 >> 2) & 1)) << 4]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t* ac = (mi & 1) ? a1 : a0;
            uint32_t* an = (mi & 1) ? a0 : a1;
            if (mi + 1 < 4) {
                const int rn = wm_base + (mi + 1) * 16 + ld_row;
                ldmatrix_x4_final(an[0], an[1], an[2], an[3], &A_smem[cur][rn][(ld_c16 ^ ((rn >> 2) & 1)) << 4]);
            }
            const uint32_t sfa_cur = (mi < 2) ? sfa0 : sfa1;
            if ((mi & 1) == 0) {
                mma_m16n8k64_nvfp4_ab_tid_final<0, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<0, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            } else {
                mma_m16n8k64_nvfp4_ab_tid_final<1, 0>(acc[mi][0], ac, b0, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 1>(acc[mi][1], ac, b1, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 2>(acc[mi][2], ac, b2, sfa_cur, sfb);
                mma_m16n8k64_nvfp4_ab_tid_final<1, 3>(acc[mi][3], ac, b3, sfa_cur, sfb);
            }
        }

        if (has_next) {
            decode_W_to_stage(nxt, kt + 1, r0_nxt, r1_nxt, sc0_nxt, sc1_nxt, ok0_nxt, ok1_nxt);
            cp_async_wait_final<0>();
            __syncthreads();
        }
    }

    const float alpha = (*d_a_sdec) * s_dec_w;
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
                    float v0 = acc[mi][ni][0] * alpha, v1 = acc[mi][ni][1] * alpha;
                    if (C_resid != nullptr) {
                        float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C_resid + off0));
                        v0 += c0.x; v1 += c0.y;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(D_out + off0) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (row1 < M) {
                    const size_t off1 = (size_t)row1 * (size_t)I + (size_t)col0;
                    float v2 = acc[mi][ni][2] * alpha, v3 = acc[mi][ni][3] * alpha;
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

// 2-CTA single-launch sibling weight scale reduction (w0_sdec & w1_sdec for Dual-N Fprop!)
__global__ __launch_bounds__(256, 4) void reduce_w_scale_fp16_amax_pair_final_kernel(
    const __half* __restrict__ w0_sc, uint64_t n0, float* __restrict__ out0,
    const __half* __restrict__ w1_sc, uint64_t n1, float* __restrict__ out1)
{
    const bool is1       = (blockIdx.x != 0);
    const __half* w_sc   = is1 ? w1_sc : w0_sc;
    const uint64_t n_sc  = is1 ? n1    : n0;
    float* out_sd        = is1 ? out1  : out0;
    const int tid        = (int)threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;

    float loc_max = 0.0f;
    const uint64_t n_vec = n_sc >> 3;
    if ((((uintptr_t)w_sc) & 15ULL) == 0ULL) {
        const uint4* vptr = reinterpret_cast<const uint4*>(w_sc);
        for (uint64_t i = (uint64_t)tid; i < n_vec; i += 256ULL) {
            uint4 r = vptr[i];
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&r.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&r.w));
            loc_max = fmaxf(loc_max, fmaxf(
                fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))));
        }
        for (uint64_t i = (n_vec << 3) + (uint64_t)tid; i < n_sc; i += 256ULL) {
            loc_max = fmaxf(loc_max, fabsf(__half2float(w_sc[i])));
        }
    } else {
        for (uint64_t i = (uint64_t)tid; i < n_sc; i += 256ULL) {
            loc_max = fmaxf(loc_max, fabsf(__half2float(w_sc[i])));
        }
    }

    loc_max = warp_max_32(loc_max);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = loc_max;
    __syncthreads();
    if (tid == 0) {
        float gmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, sm[w]);
        *out_sd = (gmax > 0.0f) ? (gmax * (4.0f / 2688.0f)) : 0.0f;
    }
}
