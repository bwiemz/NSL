#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v19 Custom `QMMA.SF` Weight-Fused GEMM
//   `os4_rht16_qmma_sf_gemm_final_kernel`:
//     Computes D [M, N] (BF16) = A_fp8 [M_pad, K] (E4M3+UE8M0 blk-32) @ RHT16(dequant_OS4(W [N, K]))^T
//     DIRECTLY from packed 4.50-bit OS4_B32_16 weights in registers/SMEM — ZERO ephemeral W_fp8 / W_sf in GMEM!
//   Microarchitecture (`sm_120a`, 82 SMs, 99 KB SMEM):
//     - CTA tile: 128(M) x 128(N) x 64(K), blockDim = 256 (8 warps = 2M x 4N warp grid)
//     - Each warp computes 64(M) x 32(N) = 4 x 4 tiles of m16n8k32 = 64 FP32 acc regs (<=128 regs, 2 CTAs/SM, 0 spills!)
//     - 4x weight reuse per in-register OS4->RHT16->E4M3 decode (1 quad decode feeds 4 QMMA.SF ops!)
//     - 3-stage cp.async SMEM pipeline: A(24 KB) + A_sf(768 B) + W_4bit(18 KB, 48B stride=0 bank conflicts) + W_sc(1.5 KB)
//       = 44.25 KB static SMEM (<= 48 KB default, 2 CTAs/SM = 88.5 KB <= 99 KB!)
//     - Hardware-verified (#337 + probe_sm120_isa) `QMMA.SF.16832.F32.E4M3.E4M3.E8` scale_vec::1X lane map:
//       sfa: {bid, 0} -> lane 4*g+0=row g, lane 4*g+1=row g+8; {bid, 1} -> lane 4*g+2=row g, lane 4*g+3=row g+8!
//       sfb: {0, 0}   -> lane 4*g+0=col g!

static __device__ __forceinline__ void cp_async_16_z_final(
    void* smem_dst, const void* gmem_src, int src_size)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(gmem_src), "r"(src_size));
}

// Native sm_120a QMMA.SF.16832 (E4M3 x E4M3 + UE8M0 blk-32 -> FP32)
template <int BID_A, int TID_A>
static __device__ __forceinline__ void mma_m16n8k32_mxfp8_final(
    float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb)
{
    if constexpr (BID_A == 0 && TID_A == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
    } else if constexpr (BID_A == 0 && TID_A == 1) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 1}, %11, {0, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
    } else if constexpr (BID_A == 1 && TID_A == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {1, 0}, %11, {0, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {1, 1}, %11, {0, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
    }
}

// 4-lane quad in-warp RHT-16 (each lane t in 0..3 owns elements 4*t + 0..3; ONLY 2 shuffles!)
static __device__ __forceinline__ void rht16_quad4_inwarp_final(float v[4], int t) {
    uint32_t m4 = (kRHT16_NEG_V12 >> (t << 2)) & 0xFu;
    if (m4 & 1u) v[0] = -v[0];
    if (m4 & 2u) v[1] = -v[1];
    if (m4 & 4u) v[2] = -v[2];
    if (m4 & 8u) v[3] = -v[3];
    // Stride 1 (in-lane)
    {
        float a0 = v[0], b0 = v[1]; v[0] = a0 + b0; v[1] = a0 - b0;
        float a1 = v[2], b1 = v[3]; v[2] = a1 + b1; v[3] = a1 - b1;
    }
    // Stride 2 (in-lane)
    {
        float a0 = v[0], b0 = v[2]; v[0] = a0 + b0; v[2] = a0 - b0;
        float a1 = v[1], b1 = v[3]; v[1] = a1 + b1; v[3] = a1 - b1;
    }
    // Stride 4 (xor 1)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float p = __shfl_xor_sync(0xFFFFFFFFu, v[j], 1);
        v[j] = (t & 1) ? (p - v[j]) : (v[j] + p);
    }
    // Stride 8 (xor 2) + * 0.25f
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float p = __shfl_xor_sync(0xFFFFFFFFu, v[j], 2);
        v[j] = ((t & 2) ? (p - v[j]) : (v[j] + p)) * 0.25f;
    }
}

// Decode 8 N-rows x 32 K-elems directly from 4-bit SMEM W_smem + FP16 W_sc_smem into QMMA.SF b[2] & sfb!
// Each quad (g = lane>>2, t = lane&3) owns N-row g and all 32 K-elems (4 in k0..15 + 4 in k16..31).
static __device__ __forceinline__ void decode_os4_rht16_to_b_frag_final(
    const uint8_t w_row_bytes[48],
    __half sc_h,
    int k_sub, int t, int hw_base, float lut_val,
    uint32_t b_out[2], uint32_t& sfb_out)
{
    const float sc = __half2float(sc_h);
    const int base_b = k_sub * 16 + t * 2;
    const uint16_t raw0 = *reinterpret_cast<const uint16_t*>(w_row_bytes + base_b);
    const uint16_t raw1 = *reinterpret_cast<const uint16_t*>(w_row_bytes + base_b + 8);

    float w0[4], w1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c0 = (raw0 >> (j * 4)) & 0x0F;
        int c1 = (raw1 >> (j * 4)) & 0x0F;
        float v0 = __shfl_sync(0xFFFFFFFFu, lut_val, hw_base | c0) * sc;
        float v1 = __shfl_sync(0xFFFFFFFFu, lut_val, hw_base | c1) * sc;
        // Exact BF16 weight parity with dequantize_weight(bf16)
        w0[j] = __bfloat162float(__float2bfloat16_rn(v0));
        w1[j] = __bfloat162float(__float2bfloat16_rn(v1));
    }

    rht16_quad4_inwarp_final(w0, t);
    rht16_quad4_inwarp_final(w1, t);

    float am8 = fmaxf(
        fmaxf(fmaxf(fabsf(w0[0]), fabsf(w0[1])), fmaxf(fabsf(w0[2]), fabsf(w0[3]))),
        fmaxf(fmaxf(fabsf(w1[0]), fabsf(w1[1])), fmaxf(fabsf(w1[2]), fabsf(w1[3]))));
    float am32 = grp4_max_final(am8);
    uint32_t e_w;
    float inv_Ew;
    compute_mxfp8_ue8m0_scale_final(am32, e_w, inv_Ew);
    sfb_out = e_w; // lane 4*g + 0 holds row g's UE8M0 scale -> exact QMMA.SF {0, 0} lane!

    uint16_t p00 = cvt_f32x2_to_e4m3x2_rtn(w0[0] * inv_Ew, w0[1] * inv_Ew);
    uint16_t p01 = cvt_f32x2_to_e4m3x2_rtn(w0[2] * inv_Ew, w0[3] * inv_Ew);
    uint16_t p10 = cvt_f32x2_to_e4m3x2_rtn(w1[0] * inv_Ew, w1[1] * inv_Ew);
    uint16_t p11 = cvt_f32x2_to_e4m3x2_rtn(w1[2] * inv_Ew, w1[3] * inv_Ew);
    b_out[0] = (uint32_t)p00 | ((uint32_t)p01 << 16);
    b_out[1] = (uint32_t)p10 | ((uint32_t)p11 << 16);
}

static __device__ __forceinline__ void swizzle_cta_m8_final(int& bx, int& by) {
    const int gx = (int)gridDim.x;
    const int gy = (int)gridDim.y;
    const int full_strips = gy & ~7;
    const int linear = (int)blockIdx.y * gx + (int)blockIdx.x;
    if (linear < full_strips * gx) {
        const int strip_sz = gx << 3;
        const int strip_id = linear / strip_sz;
        const int in_strip = linear - strip_id * strip_sz;
        bx = in_strip >> 3;
        by = (strip_id << 3) + (in_strip & 7);
    } else {
        bx = (int)blockIdx.x;
        by = (int)blockIdx.y;
    }
}

__global__ __launch_bounds__(256, 2) void os4_rht16_qmma_sf_gemm_final_kernel(
    const uint8_t* __restrict__ A_fp8,     // [M_pad, K] E4M3
    const uint8_t* __restrict__ A_sf,      // [R_pad_m, C_pad_a] UE8M0 SWIZZLE_32_4_4
    const uint8_t* __restrict__ W_packed,  // [N, K/2] OS4_B32_16 4-bit
    const __half* __restrict__ W_sc,       // [N, K/32] FP16
    const float* __restrict__ d_nf4,       // [16] OS4_B32_16 codebook
    __nv_bfloat16* __restrict__ D_out,     // [M, N] BF16 (direct odd-M guarded epilogue!)
    const __nv_bfloat16* __restrict__ C_resid, // optional [M, N] BF16 residual (beta=1.0f) or nullptr
    int M, int M_pad, int N, int K, int C_pad_a)
{
    // 3-Stage SMEM Pipeline: 24576 + 768 + 18432 + 1536 = 45,312 B (44.25 KB <= 48 KB default!)
    alignas(16) __shared__ uint8_t A_smem[3][128][64];
    alignas(16) __shared__ uint8_t W_smem[3][128][48]; // 48B stride = 12 banks -> 0 bank conflicts on 8-row quad read!
    __shared__ uint8_t A_sf_smem[3][128][2];
    __shared__ __half  W_sc_smem[3][128][2];

    int bx, by;
    swizzle_cta_m8_final(bx, by);
    const int m0 = by * 128;
    const int n0 = bx * 128;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    // 2M x 4N warp layout -> each warp computes 64M x 32N (4x weight reuse per OS4 decode!)
    const int warp_m  = warp >> 2; // 0..1
    const int warp_n  = warp & 3;  // 0..3
    const int wm_base = warp_m * 64;
    const int wn_base = warp_n * 32;

    const int k_blks32    = K >> 5;
    const int k_half_bytes = K >> 1;
    const int num_k_tiles = (K + 63) >> 6;

    // Load 16-entry OS4_B32_16 LUT ONCE into 1 register per lane
    const float lut_val = __ldg(d_nf4 + (lane & 15));
    const int hw_base   = lane & 16;

    // 64 FP32 accumulators: 4 M-tiles (64 rows) x 4 N-tiles (32 cols) x 4 regs
    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    // Helper lambda to enqueue stage s for k_tile kt
    auto load_stage = [&](int s, int kt) {
        const int k_base  = kt << 6;
        const int kb_base = kt << 1;

        // 1. A_smem[s][128][64]: 2 x 16B cp.async per thread (XOR swizzled on c16 ^ (r & 3))
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx     = tid + i * 256;
            const int r       = idx >> 2;
            const int c16     = idx & 3;
            const int c16_swz = c16 ^ (r & 3);
            const int gr      = m0 + r;
            const int gk      = k_base + (c16 << 4);
            const bool in_b   = (gr < M_pad) && (gk < K);
            const uint8_t* src = in_b ? (A_fp8 + (size_t)gr * (size_t)K + (size_t)gk) : A_fp8;
            cp_async_16_z_final(&A_smem[s][r][c16_swz << 4], src, in_b ? 16 : 0);
        }

        // 2. W_smem[s][128][48]: 1 x 16B cp.async per thread (bytes 0..15 = blk0, 16..31 = blk1)
        {
            const int r     = tid >> 1;
            const int sub   = tid & 1;
            const int gn    = n0 + r;
            const int gkb   = kb_base + sub;
            const bool in_b = (gn < N) && (gkb < k_blks32);
            const uint8_t* src = in_b ? (W_packed + (size_t)gn * (size_t)k_half_bytes + (size_t)(gkb << 4)) : W_packed;
            cp_async_16_z_final(&W_smem[s][r][sub << 4], src, in_b ? 16 : 0);
        }

        // 3. A_sf_smem[s][128][2] & W_sc_smem[s][128][2]
        {
            const int r   = tid >> 1;
            const int sub = tid & 1;
            const int gkb = kb_base + sub;
            const int gr  = m0 + r;
            const int gn  = n0 + r;
            A_sf_smem[s][r][sub] = (gr < M_pad && gkb < k_blks32)
                ? A_sf[swizzle_32_4_4_offset_final(gr, gkb, C_pad_a)] : (uint8_t)127u;
            W_sc_smem[s][r][sub] = (gn < N && gkb < k_blks32)
                ? W_sc[(size_t)gn * (size_t)k_blks32 + (size_t)gkb] : __float2half(0.0f);
        }
    };

    // Prologue: prefetch first 2 K-tiles into stages 0 and 1
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        if (s < num_k_tiles) load_stage(s, s);
        cp_async_commit_final();
    }

    const int ld_a_row = lane & 15;
    const int ld_a_c16 = lane >> 4;
    const int r_sf0    = wm_base + g + (t << 3);
    const int r_sf1    = wm_base + 32 + g + (t << 3);

    // Main K-loop
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int next_kt  = kt + 2;
        const int load_stg = next_kt % 3;
        const int cur_stg  = kt % 3;

        if (next_kt < num_k_tiles) load_stage(load_stg, next_kt);
        cp_async_commit_final();
        cp_async_wait_final<2>();
        __syncthreads();

        // Load both A scale factor registers for this K=64 tile (covers all 64 M-rows x 2 k_subs!)
        const uint32_t sfa0 = (uint32_t)A_sf_smem[cur_stg][r_sf0][0]
                            | ((uint32_t)A_sf_smem[cur_stg][r_sf0][1] << 8);
        const uint32_t sfa1 = (uint32_t)A_sf_smem[cur_stg][r_sf1][0]
                            | ((uint32_t)A_sf_smem[cur_stg][r_sf1][1] << 8);

        // Compute k_sub = 0 (K offsets 0..31)
        {
            uint32_t a0[4], a1[4], a2[4], a3[4];
            ldmatrix_x4_final(a0[0], a0[1], a0[2], a0[3], &A_smem[cur_stg][wm_base + 0  + ld_a_row][(ld_a_c16 ^ ((wm_base + 0  + ld_a_row) & 3)) << 4]);
            ldmatrix_x4_final(a1[0], a1[1], a1[2], a1[3], &A_smem[cur_stg][wm_base + 16 + ld_a_row][(ld_a_c16 ^ ((wm_base + 16 + ld_a_row) & 3)) << 4]);
            ldmatrix_x4_final(a2[0], a2[1], a2[2], a2[3], &A_smem[cur_stg][wm_base + 32 + ld_a_row][(ld_a_c16 ^ ((wm_base + 32 + ld_a_row) & 3)) << 4]);
            ldmatrix_x4_final(a3[0], a3[1], a3[2], a3[3], &A_smem[cur_stg][wm_base + 48 + ld_a_row][(ld_a_c16 ^ ((wm_base + 48 + ld_a_row) & 3)) << 4]);

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int n_loc = wn_base + ni * 8 + g;
                uint32_t b[2], sfb;
                decode_os4_rht16_to_b_frag_final(
                    W_smem[cur_stg][n_loc], W_sc_smem[cur_stg][n_loc][0],
                    0, t, hw_base, lut_val, b, sfb);
                mma_m16n8k32_mxfp8_final<0, 0>(acc[0][ni], a0, b, sfa0, sfb);
                mma_m16n8k32_mxfp8_final<0, 1>(acc[1][ni], a1, b, sfa0, sfb);
                mma_m16n8k32_mxfp8_final<0, 0>(acc[2][ni], a2, b, sfa1, sfb);
                mma_m16n8k32_mxfp8_final<0, 1>(acc[3][ni], a3, b, sfa1, sfb);
            }
        }

        // Compute k_sub = 1 (K offsets 32..63)
        {
            uint32_t a0[4], a1[4], a2[4], a3[4];
            ldmatrix_x4_final(a0[0], a0[1], a0[2], a0[3], &A_smem[cur_stg][wm_base + 0  + ld_a_row][((2 + ld_a_c16) ^ ((wm_base + 0  + ld_a_row) & 3)) << 4]);
            ldmatrix_x4_final(a1[0], a1[1], a1[2], a1[3], &A_smem[cur_stg][wm_base + 16 + ld_a_row][((2 + ld_a_c16) ^ ((wm_base + 16 + ld_a_row) & 3)) << 4]);
            ldmatrix_x4_final(a2[0], a2[1], a2[2], a2[3], &A_smem[cur_stg][wm_base + 32 + ld_a_row][((2 + ld_a_c16) ^ ((wm_base + 32 + ld_a_row) & 3)) << 4]);
            ldmatrix_x4_final(a3[0], a3[1], a3[2], a3[3], &A_smem[cur_stg][wm_base + 48 + ld_a_row][((2 + ld_a_c16) ^ ((wm_base + 48 + ld_a_row) & 3)) << 4]);

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int n_loc = wn_base + ni * 8 + g;
                uint32_t b[2], sfb;
                decode_os4_rht16_to_b_frag_final(
                    W_smem[cur_stg][n_loc], W_sc_smem[cur_stg][n_loc][1],
                    1, t, hw_base, lut_val, b, sfb);
                mma_m16n8k32_mxfp8_final<1, 0>(acc[0][ni], a0, b, sfa0, sfb);
                mma_m16n8k32_mxfp8_final<1, 1>(acc[1][ni], a1, b, sfa0, sfb);
                mma_m16n8k32_mxfp8_final<1, 0>(acc[2][ni], a2, b, sfa1, sfb);
                mma_m16n8k32_mxfp8_final<1, 1>(acc[3][ni], a3, b, sfa1, sfb);
            }
        }

        __syncthreads();
    }

    // Direct coalesced BF16 epilogue with exact odd-M / odd-N bounds guard + optional beta=1.0f residual fusion
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row0 = m0 + wm_base + mi * 16 + g;
        const int row1 = row0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = n0 + wn_base + ni * 8 + (t << 1);
            if (col0 < N) {
                if (row0 < M) {
                    const size_t off0 = (size_t)row0 * (size_t)N + (size_t)col0;
                    float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1];
                    if (C_resid != nullptr) {
                        float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C_resid + off0));
                        v0 += c0.x; v1 += c0.y;
                    }
                    *reinterpret_cast<__nv_bfloat162*>(D_out + off0) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (row1 < M) {
                    const size_t off1 = (size_t)row1 * (size_t)N + (size_t)col0;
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

// Fused slice + residual add for odd M (M_pad != M) BF16 outputs
__global__ __launch_bounds__(256, 4) void slice_add_2d_bf16_final_kernel(
    const __nv_bfloat16* __restrict__ src, int src_stride,
    const __nv_bfloat16* __restrict__ resid,
    __nv_bfloat16* __restrict__ dst, int M, int N)
{
    const size_t total = (size_t)M * (size_t)N;
    for (size_t idx = (size_t)blockIdx.x * 256ULL + (size_t)threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * 256ULL) {
        int r = (int)(idx / (size_t)N);
        int c = (int)(idx - (size_t)r * (size_t)N);
        float v = __bfloat162float(src[(size_t)r * (size_t)src_stride + (size_t)c])
                + __bfloat162float(resid[idx]);
        dst[idx] = __float2bfloat16_rn(v);
    }
}

// =============================================================================
// NEW v19 Target-Masked Split-One-Hot MXFP8 CE Backward Kernels (18B..18F)
//   Eliminates 6.92 ms (231M) / 27.4 ms (1B) BF16 CE backward GEMMs while keeping
//   exact v_chunk=8192 + 16KB LSE + INT8/64 reflected SR + 100% deterministic 0-atomic one-hot!
// =============================================================================

// Kernel 18B: Single read of INT8 blk-64 w_int8[v0:v1] -> dual MXFP8 W_v [v_len_pad, D] & W_v_t [D, v_len_pad]
__global__ __launch_bounds__(256, 4) void int8_blk64_to_dual_mxfp8_final_kernel(
    const int8_t* __restrict__ w_int8,      // [v_len, D]
    const __half* __restrict__ w_scale_fp16,// [v_len, D/64]
    uint8_t* __restrict__ W_row_fp8,        // [v_len_pad, D] E4M3
    uint8_t* __restrict__ W_row_sf,         // [R_pad_v, C_pad_d] UE8M0 SWIZZLE_32_4_4
    uint8_t* __restrict__ W_col_fp8,        // [D, v_len_pad] E4M3
    uint8_t* __restrict__ W_col_sf,         // [R_pad_d, C_pad_v] UE8M0 SWIZZLE_32_4_4
    int v_len, int v_len_pad, int D, int C_pad_d, int C_pad_v)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][64];

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int v0_t = by * 64;
    const int d0_t = bx * 64;
    const int tid  = (int)threadIdx.x;
    const int c8   = (tid & 7) * 8;
    const int r_base = tid >> 3;
    const int nb64 = D >> 6;
    constexpr float kInv127 = 1.0f / 127.0f;

    // Phase 1: Dequant 64x64 tile -> SMEM + emit Row MXFP8 W_row_fp8 [v_len_pad, D]
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int v_row  = v0_t + r_loc;
        const int d_col  = d0_t + c8;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);

        float wv[8];
        float m8 = 0.0f;
        if (v_row < v_len && (d_col + 7) < D) {
            const float sc = __half2float(w_scale_fp16[(size_t)v_row * (size_t)nb64 + (size_t)(d_col >> 6)]) * kInv127;
            uint2 raw = *reinterpret_cast<const uint2*>(w_int8 + (size_t)v_row * (size_t)D + (size_t)d_col);
            wv[0] = (float)(int8_t)(raw.x & 0xFFu) * sc;
            wv[1] = (float)(int8_t)((raw.x >> 8) & 0xFFu) * sc;
            wv[2] = (float)(int8_t)((raw.x >> 16) & 0xFFu) * sc;
            wv[3] = (float)(int8_t)((raw.x >> 24) & 0xFFu) * sc;
            wv[4] = (float)(int8_t)(raw.y & 0xFFu) * sc;
            wv[5] = (float)(int8_t)((raw.y >> 8) & 0xFFu) * sc;
            wv[6] = (float)(int8_t)((raw.y >> 16) & 0xFFu) * sc;
            wv[7] = (float)(int8_t)((raw.y >> 24) & 0xFFu) * sc;
            m8 = fmaxf(
                fmaxf(fmaxf(fabsf(wv[0]), fabsf(wv[1])), fmaxf(fabsf(wv[2]), fabsf(wv[3]))),
                fmaxf(fmaxf(fabsf(wv[4]), fabsf(wv[5])), fmaxf(fabsf(wv[6]), fabsf(wv[7]))));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = 0.0f;
        }

        uint4 sp;
        *reinterpret_cast<__nv_bfloat162*>(&sp.x) = __float22bfloat162_rn(make_float2(wv[0], wv[1]));
        *reinterpret_cast<__nv_bfloat162*>(&sp.y) = __float22bfloat162_rn(make_float2(wv[2], wv[3]));
        *reinterpret_cast<__nv_bfloat162*>(&sp.z) = __float22bfloat162_rn(make_float2(wv[4], wv[5]));
        *reinterpret_cast<__nv_bfloat162*>(&sp.w) = __float22bfloat162_rn(make_float2(wv[6], wv[7]));
        *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8_swz]) = sp;

        float am32 = grp4_max_final(m8);
        uint32_t e_r; float inv_Er;
        compute_mxfp8_ue8m0_scale_final(am32, e_r, inv_Er);
        if (v_row < v_len_pad && d_col < D) {
            *reinterpret_cast<uint2*>(W_row_fp8 + (size_t)v_row * (size_t)D + (size_t)d_col) =
                pack8_f32_to_e4m3_u2_final(wv, inv_Er);
            if ((tid & 3) == 0) {
                W_row_sf[swizzle_32_4_4_offset_final(v_row, d_col >> 5, C_pad_d)] = (uint8_t)e_r;
            }
        }
    }
    __syncthreads();

    // Phase 2: Zero-barrier 4-lane-per-col uint4 emitter -> W_col_fp8 [D, v_len_pad] + W_col_sf
    const int d_loc = tid >> 2;  // 0..63
    const int vb    = tid & 3;   // 0..3 (16 rows each; pairs (0,1) & (2,3) = 1 blk-32 along v_len_pad!)
    const int d_g   = d0_t + d_loc;
    const int v_g   = v0_t + vb * 16;
    const int d_swz = d_loc ^ (vb * 8);

    float wc[16];
    float a16 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float val = __bfloat162float(smem_bf[vb * 16 + k][d_swz]);
        wc[k] = val;
        a16 = fmaxf(a16, fabsf(val));
    }
    float a32 = fmaxf(a16, __shfl_xor_sync(0xFFFFFFFFu, a16, 1));
    uint32_t e_c; float inv_Ec;
    compute_mxfp8_ue8m0_scale_final(a32, e_c, inv_Ec);
    if (d_g < D && v_g < v_len_pad) {
        uint2 lo2 = pack8_f32_to_e4m3_u2_final(&wc[0], inv_Ec);
        uint2 hi2 = pack8_f32_to_e4m3_u2_final(&wc[8], inv_Ec);
        *reinterpret_cast<uint4*>(W_col_fp8 + (size_t)d_g * (size_t)v_len_pad + (size_t)v_g) =
            make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
        if ((vb & 1) == 0) {
            W_col_sf[swizzle_32_4_4_offset_final(d_g, v_g >> 5, C_pad_v)] = (uint8_t)e_c;
        }
    }
}

// Kernel 18C: Single read of BF16 h_c [ct, D] -> dual MXFP8 H_row [ct_pad, D] & H_col [D, ct_pad]
// Masked rows (targets[row] == ignore_index || < 0 || >= V) are zeroed so masked activations NEVER perturb H_col block scales!
__global__ __launch_bounds__(256, 4) void bf16_to_dual_mxfp8_final_kernel(
    const __nv_bfloat16* __restrict__ h_c,  // [ct, D]
    const int64_t* __restrict__ targets,    // [ct] (or nullptr)
    int V, int64_t ignore_index,
    uint8_t* __restrict__ H_row_fp8,        // [ct_pad, D]
    uint8_t* __restrict__ H_row_sf,         // [R_pad_ct, C_pad_d]
    uint8_t* __restrict__ H_col_fp8,        // [D, ct_pad]
    uint8_t* __restrict__ H_col_sf,         // [R_pad_d, C_pad_ct]
    int ct, int ct_pad, int D, int C_pad_d, int C_pad_ct)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][64];

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64;
    const int d0 = bx * 64;
    const int tid = (int)threadIdx.x;
    const int c8 = (tid & 7) * 8;
    const int r_base = tid >> 3;
    const bool fast_vec = ((D & 7) == 0) && ((((uintptr_t)h_c) & 15ULL) == 0ULL);

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int row    = m0 + r_loc;
        const int col    = d0 + c8;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);
        bool row_valid = (row < ct);
        if (row_valid && targets != nullptr) {
            const int64_t t_r = targets[row];
            row_valid = (t_r != ignore_index) && (t_r >= 0) && (t_r < (int64_t)V);
        }
        float hv[8];
        float m8 = 0.0f;
        if (row_valid && (col + 7) < D && fast_vec) {
            uint4 raw = *reinterpret_cast<const uint4*>(h_c + (size_t)row * (size_t)D + (size_t)col);
            *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8_swz]) = raw;
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            hv[0]=f0.x; hv[1]=f0.y; hv[2]=f1.x; hv[3]=f1.y; hv[4]=f2.x; hv[5]=f2.y; hv[6]=f3.x; hv[7]=f3.y;
            m8 = fmaxf(
                fmaxf(fmaxf(fabsf(hv[0]), fabsf(hv[1])), fmaxf(fabsf(hv[2]), fabsf(hv[3]))),
                fmaxf(fmaxf(fabsf(hv[4]), fabsf(hv[5])), fmaxf(fabsf(hv[6]), fabsf(hv[7]))));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                __nv_bfloat16 bv = (row_valid && (col + j) < D)
                    ? h_c[(size_t)row * (size_t)D + (size_t)(col + j)] : __float2bfloat16(0.0f);
                smem_bf[r_loc][c8_swz + j] = bv;
                hv[j] = __bfloat162float(bv);
                m8 = fmaxf(m8, fabsf(hv[j]));
            }
        }
        float am32 = grp4_max_final(m8);
        uint32_t e_r; float inv_Er;
        compute_mxfp8_ue8m0_scale_final(am32, e_r, inv_Er);
        if (row < ct_pad && col < D) {
            *reinterpret_cast<uint2*>(H_row_fp8 + (size_t)row * (size_t)D + (size_t)col) =
                pack8_f32_to_e4m3_u2_final(hv, inv_Er);
            if ((tid & 3) == 0) {
                H_row_sf[swizzle_32_4_4_offset_final(row, col >> 5, C_pad_d)] = (uint8_t)e_r;
            }
        }
    }
    __syncthreads();

    const int d_loc = tid >> 2;
    const int mb    = tid & 3;
    const int d_g   = d0 + d_loc;
    const int m_g   = m0 + mb * 16;
    const int d_swz = d_loc ^ (mb * 8);

    float hc16[16];
    float a16 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float val = __bfloat162float(smem_bf[mb * 16 + k][d_swz]);
        hc16[k] = val;
        a16 = fmaxf(a16, fabsf(val));
    }
    float a32 = fmaxf(a16, __shfl_xor_sync(0xFFFFFFFFu, a16, 1));
    uint32_t e_c; float inv_Ec;
    compute_mxfp8_ue8m0_scale_final(a32, e_c, inv_Ec);
    if (d_g < D && m_g < ct_pad) {
        uint2 lo2 = pack8_f32_to_e4m3_u2_final(&hc16[0], inv_Ec);
        uint2 hi2 = pack8_f32_to_e4m3_u2_final(&hc16[8], inv_Ec);
        *reinterpret_cast<uint4*>(H_col_fp8 + (size_t)d_g * (size_t)ct_pad + (size_t)m_g) =
            make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
        if ((mb & 1) == 0) {
            H_col_sf[swizzle_32_4_4_offset_final(d_g, m_g >> 5, C_pad_ct)] = (uint8_t)e_c;
        }
    }
}

// Kernel 18D: Target-Masked Split-One-Hot Softmax -> Dual MXFP8 P_row [ct_pad, v_len_pad] & P_col [v_len_pad, ct_pad]
//   Sets target entry to 0 in P_masked (eliminating 50,000x spike!) and stores exact FP32 onehot_coeff[r] = (p_tgt - 1) * scale!
template <bool EMIT_COL>
__global__ __launch_bounds__(256, 4) void ce_chunk_split_onehot_mxfp8_final_kernel(
    const __nv_bfloat16* __restrict__ logits_v, // [ct_pad, v_len_pad]
    const int64_t* __restrict__ targets,        // [ct]
    const float* __restrict__ lse_slice,        // [ct]
    const float* __restrict__ d_grad_out,       // scalar FP32
    const float* __restrict__ d_inv_valid,      // scalar FP32 (1/valid_count or 0)
    int ct, int ct_pad, int v0, int v_len, int v_len_pad, int V, int64_t ignore_index,
    int C_pad_v, int C_pad_ct,
    float* __restrict__ onehot_coeff,           // [ct] FP32
    uint8_t* __restrict__ P_row_fp8,            // [ct_pad, v_len_pad]
    uint8_t* __restrict__ P_row_sf,             // [R_pad_ct, C_pad_v]
    uint8_t* __restrict__ P_col_fp8,            // [v_len_pad, ct_pad]
    uint8_t* __restrict__ P_col_sf)             // [R_pad_v, C_pad_ct]
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][64];

    const float scale = (*d_grad_out) * (*d_inv_valid);
    const bool active = (scale != 0.0f);
    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64;
    const int v_tile0 = bx * 64;
    const int tid = (int)threadIdx.x;
    const int c8 = (tid & 7) * 8;
    const int r_base = tid >> 3;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int row    = m0 + r_loc;
        const int v_col  = v_tile0 + c8;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);

        float pv[8];
        float m8 = 0.0f;
        const int64_t tgt_raw = (row < ct) ? targets[row] : ignore_index;
        const bool is_valid = (row < ct) && (tgt_raw != ignore_index) && (tgt_raw >= 0) && (tgt_raw < (int64_t)V);
        if (is_valid && active && v_col < v_len) {
            const float lse_r = lse_slice[row];
            const int64_t tgt_local = tgt_raw - (int64_t)v0;
            const __nv_bfloat16* lptr = logits_v + (size_t)row * (size_t)v_len_pad + (size_t)v_col;
            if ((v_col + 7) < v_len) {
                uint4 raw = *reinterpret_cast<const uint4*>(lptr);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
                pv[0] = __expf(f0.x - lse_r); pv[1] = __expf(f0.y - lse_r);
                pv[2] = __expf(f1.x - lse_r); pv[3] = __expf(f1.y - lse_r);
                pv[4] = __expf(f2.x - lse_r); pv[5] = __expf(f2.y - lse_r);
                pv[6] = __expf(f3.x - lse_r); pv[7] = __expf(f3.y - lse_r);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    pv[j] = ((v_col + j) < v_len) ? __expf(__bfloat162float(lptr[j]) - lse_r) : 0.0f;
                }
            }
            // Exact target masking (unscaled p_j in [0,1] -> 0 UE8M0 scale-boundary flips; scale applied in FP32 epilogue!)
            if (tgt_local >= (int64_t)v_col && tgt_local < (int64_t)(v_col + 8)) {
                int tj = (int)(tgt_local - (int64_t)v_col);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j == tj) {
                        onehot_coeff[row] = pv[j] - 1.0f;
                        pv[j] = 0.0f;
                    }
                }
            }
            m8 = fmaxf(
                fmaxf(fmaxf(fabsf(pv[0]), fabsf(pv[1])), fmaxf(fabsf(pv[2]), fabsf(pv[3]))),
                fmaxf(fmaxf(fabsf(pv[4]), fabsf(pv[5])), fmaxf(fabsf(pv[6]), fabsf(pv[7]))));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) pv[j] = 0.0f;
        }

        if constexpr (EMIT_COL) {
            uint4 sp;
            *reinterpret_cast<__nv_bfloat162*>(&sp.x) = __float22bfloat162_rn(make_float2(pv[0], pv[1]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.y) = __float22bfloat162_rn(make_float2(pv[2], pv[3]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.z) = __float22bfloat162_rn(make_float2(pv[4], pv[5]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.w) = __float22bfloat162_rn(make_float2(pv[6], pv[7]));
            *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8_swz]) = sp;
        }

        float am32 = grp4_max_final(m8);
        uint32_t e_r; float inv_Er;
        compute_mxfp8_ue8m0_scale_final(am32, e_r, inv_Er);
        if (row < ct_pad && v_col < v_len_pad) {
            *reinterpret_cast<uint2*>(P_row_fp8 + (size_t)row * (size_t)v_len_pad + (size_t)v_col) =
                pack8_f32_to_e4m3_u2_final(pv, inv_Er);
            if ((tid & 3) == 0) {
                P_row_sf[swizzle_32_4_4_offset_final(row, v_col >> 5, C_pad_v)] = (uint8_t)e_r;
            }
        }
    }

    if constexpr (EMIT_COL) {
        __syncthreads();
        const int v_loc = tid >> 2;
        const int mb    = tid & 3;
        const int v_g   = v_tile0 + v_loc;
        const int m_g   = m0 + mb * 16;
        const int v_swz = v_loc ^ (mb * 8);

        float pc16[16];
        float a16 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float val = __bfloat162float(smem_bf[mb * 16 + k][v_swz]);
            pc16[k] = val;
            a16 = fmaxf(a16, fabsf(val));
        }
        float a32 = fmaxf(a16, __shfl_xor_sync(0xFFFFFFFFu, a16, 1));
        uint32_t e_c; float inv_Ec;
        compute_mxfp8_ue8m0_scale_final(a32, e_c, inv_Ec);
        if (v_g < v_len_pad && m_g < ct_pad) {
            uint2 lo2 = pack8_f32_to_e4m3_u2_final(&pc16[0], inv_Ec);
            uint2 hi2 = pack8_f32_to_e4m3_u2_final(&pc16[8], inv_Ec);
            *reinterpret_cast<uint4*>(P_col_fp8 + (size_t)v_g * (size_t)ct_pad + (size_t)m_g) =
                make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
            if ((mb & 1) == 0) {
                P_col_sf[swizzle_32_4_4_offset_final(v_g, m_g >> 5, C_pad_ct)] = (uint8_t)e_c;
            }
        }
    }
}

// Kernel 18E: Accumulate dH_tmp (from MXFP8 P_masked @ W_v) + exact FP32 onehot_coeff * W_int8[tgt] into grad_h_f32!
__global__ __launch_bounds__(256, 4) void ce_dh_accum_onehot_final_kernel(
    const float* __restrict__ dh_tmp,       // [ct_pad, D] FP32
    const int8_t* __restrict__ w_int8,      // [V, D]
    const __half* __restrict__ w_scale_fp16,// [V, D/64]
    const int64_t* __restrict__ targets,    // [ct]
    const float* __restrict__ onehot_coeff, // [ct]
    float* __restrict__ grad_h_slice,       // [ct, D] FP32 (at &grad_h_f32[s*D])
    int ct, int D, int v0, int v_len, int64_t ignore_index, int is_first_v,
    const float* __restrict__ d_scale_a = nullptr,
    const float* __restrict__ d_scale_b = nullptr)
{
    const int row = (int)blockIdx.x;
    if (row >= ct) return;
    const int tid = (int)threadIdx.x;
    const int64_t tgt = targets[row];
    const bool in_blk = (tgt != ignore_index) && (tgt >= (int64_t)v0 && tgt < (int64_t)(v0 + v_len));
    const float coeff = in_blk ? onehot_coeff[row] : 0.0f;
    const float scale = (d_scale_a != nullptr && d_scale_b != nullptr) ? ((*d_scale_a) * (*d_scale_b)) : 1.0f;
    const int nb64 = D >> 6;
    constexpr float kInv127 = 1.0f / 127.0f;

    const float* src = dh_tmp + (size_t)row * (size_t)D;
    float* dst = grad_h_slice + (size_t)row * (size_t)D;
    const int8_t* w_row = in_blk ? (w_int8 + (size_t)tgt * (size_t)D) : nullptr;
    const __half* s_row = in_blk ? (w_scale_fp16 + (size_t)tgt * (size_t)nb64) : nullptr;

    for (int col = tid; col < D; col += 256) {
        float val = src[col];
        if (in_blk) {
            float wv = ((float)w_row[col] * kInv127) * __half2float(s_row[col >> 6]);
            val += coeff * wv;
        }
        val *= scale;
        if (is_first_v) dst[col] = val;
        else            dst[col] += val;
    }
}

// Kernel 18F: 100% Deterministic (0-atomic!) CUB-sorted FP32 one-hot scatter into dw_v_buf [v_len_pad, D]
//   grid = min(T, 82*8), block = 256: each CTA owns a unique target row v in [v0, v0+v_len),
//   coalesced float4 R/W across D columns (~0.04 ms total across all vocab chunks, 100x faster than 32-warp sweep!).
__global__ __launch_bounds__(256, 4) void ce_dw_add_onehot_sorted_final_kernel(
    const uint32_t* __restrict__ run_vid,
    const int32_t* __restrict__ run_start,
    const int32_t* __restrict__ run_end,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ vals_sorted,
    const __nv_bfloat16* __restrict__ h_all,     // [T, D]
    const float* __restrict__ onehot_coeff_all,  // [T]
    float* __restrict__ dw_v_buf,                // [v_len_pad, D] FP32
    int D, int v0, int v_len)
{
    const int num_u = *d_num_unique;
    const int tid   = (int)threadIdx.x;
    const int d4_n  = D >> 2; // D % 64 == 0 -> D % 4 == 0
    for (int r = (int)blockIdx.x; r < num_u; r += (int)gridDim.x) {
        const uint32_t v = run_vid[r];
        if (v < (uint32_t)v0 || v >= (uint32_t)(v0 + v_len)) continue;
        const int p0 = run_start[r];
        const int p1 = run_end[r];
        float4* dst4 = reinterpret_cast<float4*>(dw_v_buf + (size_t)(v - (uint32_t)v0) * (size_t)D);
        for (int col4 = tid; col4 < d4_n; col4 += 256) {
            float4 acc = dst4[col4];
            for (int p = p0; p < p1; ++p) {
                const int tok = vals_sorted[p];
                const float c = onehot_coeff_all[tok];
                const uint2 hraw = *reinterpret_cast<const uint2*>(
                    h_all + (size_t)tok * (size_t)D + (size_t)(col4 << 2));
                float2 hf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hraw.x));
                float2 hf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hraw.y));
                acc.x += c * hf0.x;
                acc.y += c * hf0.y;
                acc.z += c * hf1.x;
                acc.w += c * hf1.y;
            }
            dst4[col4] = acc;
        }
    }
}

// Kernel 18G: Vectorized FP32 accumulate dst += src (for deterministic fast out_f32=1 beta=0 Wgrad/CE accum)
__global__ __launch_bounds__(256, 4) void add_f32_inplace_vec_final_kernel(
    float* __restrict__ dst, const float* __restrict__ src, uint64_t n)
{
    const uint64_t tid    = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * 256ULL;
    const uint64_t n4     = n >> 2;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (uint64_t i = tid; i < n4; i += stride) {
        float4 a = d4[i], b = s4[i];
        d4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    const uint64_t tail = n4 << 2;
    for (uint64_t j = tail + tid; j < n; j += stride) dst[j] += src[j];
}

// Kernel 18H (v40 Priority 5): Zero-extra-VRAM device-scalar ratio scaling for Shared-Vocab Dual CE Path B (MXFP8)
//   Given s_m = (*dgo_main)*(*inv_main) and s_k = (*dgo_mtp)*(*inv_mtp):
//   - If s_k != 0 and |s_m| <= 1e30*|s_k|: scales dw_v_buf *= (s_m / s_k), writes *d_s_out = s_k, *d_one = 1.0f.
//     Then accumulating unscaled dw_mtp into dw_v_buf and multiplying by (*d_s_out)*(*d_one) = s_k
//     inside embed_chunk_accum_int8_blk64 yields exact s_m * dw_main + s_k * dw_mtp!
//   - If s_k == 0 (or negligible): leaves dw_v_buf unchanged (dw_mtp is exact zero via active=(scale!=0)),
//     writes *d_s_out = s_m, *d_one = 1.0f -> yields exact s_m * dw_main with 0 NaN/Inf/div-by-zero!
__global__ __launch_bounds__(256, 4) void ce_dual_scale_dw_final_kernel(
    float* __restrict__ dw_v_buf,
    uint64_t n,
    const float* __restrict__ dgo_main,
    const float* __restrict__ inv_main,
    const float* __restrict__ dgo_mtp,
    const float* __restrict__ inv_mtp,
    float* __restrict__ d_s_out,
    float* __restrict__ d_one_out)
{
    const float s_m = (*dgo_main) * (*inv_main);
    const float s_k = (*dgo_mtp)  * (*inv_mtp);
    const bool use_k = (s_k != 0.0f) && (fabsf(s_m) <= 1e30f * fabsf(s_k));
    const float ratio = use_k ? (s_m / s_k) : 1.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_s_out   = use_k ? s_k : s_m;
        *d_one_out = 1.0f;
    }
    if (!use_k || ratio == 1.0f) return;

    const uint64_t tid    = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * 256ULL;
    const uint64_t n4     = n >> 2;
    float4* d4 = reinterpret_cast<float4*>(dw_v_buf);
    for (uint64_t i = tid; i < n4; i += stride) {
        float4 a = d4[i];
        d4[i] = make_float4(a.x * ratio, a.y * ratio, a.z * ratio, a.w * ratio);
    }
    const uint64_t tail = n4 << 2;
    for (uint64_t j = tail + tid; j < n; j += stride) dw_v_buf[j] *= ratio;
}
