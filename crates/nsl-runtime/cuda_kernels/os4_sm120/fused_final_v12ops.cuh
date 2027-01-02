#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v16 Core Kernels (Pre-GEMM Fusion)
//   - Kernel 12A: Fused Sub4BitSwiGLU (E2M1 blk-32 4/6) + Dual RHT-16 Sym-INT4 (down_proj)
//       Eliminates [M, D] BF16 SwiGLU activation intermediate AND separate E2M1 4/6 launch!
//       Pass 1 (`swiglu_e2m1_rht16_amax_64x64_final_kernel`): single read of (gate, up) ->
//         computes global amax of gate, up, row-RHT16(act), col-RHT16(act) into d_amax_4[4].
//       Pass 2 (`swiglu_e2m1_rht16_emit_64x64_final_kernel`): single read of (gate, up) ->
//         emits packed E2M1 blk-32 4/6 (g_u8, g_sc, g_sdec, u_u8, u_sc, u_sdec) via 4-lane
//         exact blk-32 warp shuffles + row X_rot_bf16 + packed col x_col_payload!
//   - Kernel 12B: Fused FP8SavedRMSNorm -> Dual RHT-16 Sym-INT4 (attn_norm & ffn_norm)
//       Pass 1 (`fp8_rmsnorm_rstd_final_kernel`): reads X once -> writes x_fp8, row_scale_bf16, rstd[M]
//         (ZERO [M, H] BF16 norm_out written!).
//       Pass 2 (`rmsnorm_rht16_dual_amax_64x64_final_kernel`) + Pass 3 (`rmsnorm_rht16_dual_symint4_64x64_final_kernel`):
//         recomputes x_norm = X * rstd * W on-the-fly in 64x64 SMEM tile -> emits X_rot_bf16 + x_col_payload!

// Quantize 32 elements held across 4 adjacent lanes (8 elems/lane, lane4 = tid & 3) into E2M1 blk-32 4/6
// using native sm_120a cvt.rn.satfinite.e2m1x2.f32 + cvt.rn.f16x2.e2m1x2 (F2FP.F16.E2M1.UNPACK_B)
// and store packed 16 bytes (uint32 per lane) + 1 scale byte (lane4 == 0).
static __device__ __forceinline__ void emit_e2m1_blk32_4over6_grp4_final(
    const float x[8],
    float amax_g,
    float s_dec,
    float inv_sdec,
    int row, int b32_col, int M, int B_row,
    uint8_t* __restrict__ dst_u8,
    uint8_t* __restrict__ dst_sc)
{
    const int lane4 = (int)threadIdx.x & 3;
    const bool is_zero = !(amax_g > 0.0f);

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

    if (row < M && b32_col < B_row) {
        const size_t blk_id = (size_t)row * (size_t)B_row + (size_t)b32_col;
        *reinterpret_cast<uint32_t*>(dst_u8 + blk_id * 16ULL + (size_t)(lane4 * 4)) = win_p;
        if (lane4 == 0) {
            dst_sc[blk_id] = win_sc;
        }
    }
}

// Pass 1: Single read of (gate, up) -> d_amax_4[0]=amax(gate), [1]=amax(up), [2]=amax(row-RHT16(act)), [3]=amax(col-RHT16(act))
template <bool NEED_COL>
__global__ __launch_bounds__(256, 4) void swiglu_e2m1_rht16_amax_64x64_final_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int M, int D,
    float* __restrict__ d_amax_4)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][72];
    __shared__ float sm_0[8], sm_1[8], sm_2[8], sm_3[8];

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
    const bool fast_vec = ((D & 7) == 0) && ((((uintptr_t)gate) & 15ULL) == 0ULL) && ((((uintptr_t)up) & 15ULL) == 0ULL);

    float max_g = 0.0f, max_u = 0.0f, max_row = 0.0f;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc = it * 32 + r_base;
        const int row = m0 + r_loc;
        const int col = d0 + c8;
        float gv[8], uv[8], av[8];

        if (row < M && (col + 7) < D && fast_vec) {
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
                    gv[j] = 0.0f;
                    uv[j] = 0.0f;
                }
            }
        }

        // Compute exact BF16-rounded SwiGLU act = silu(g) * u (matching unfused Sub4BitSwiGLU BF16 output!)
        uint4 sm_pack;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            max_g = fmaxf(max_g, fabsf(gv[j]));
            max_u = fmaxf(max_u, fabsf(uv[j]));
            float a = (row < M && (col + j) < D) ? ((gv[j] / (1.0f + __expf(-gv[j]))) * uv[j]) : 0.0f;
            av[j] = __bfloat162float(__float2bfloat16_rn(a));
        }
        if constexpr (NEED_COL) {
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.x) = __float22bfloat162_rn(make_float2(av[0], av[1]));
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.y) = __float22bfloat162_rn(make_float2(av[2], av[3]));
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.z) = __float22bfloat162_rn(make_float2(av[4], av[5]));
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.w) = __float22bfloat162_rn(make_float2(av[6], av[7]));
            *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8]) = sm_pack;
        }

        rht16_pair8_inwarp_final(av, half_idx);
        if (row < M) {
            float m8 = fmaxf(
                fmaxf(fmaxf(fabsf(av[0]), fabsf(av[1])), fmaxf(fabsf(av[2]), fabsf(av[3]))),
                fmaxf(fmaxf(fabsf(av[4]), fabsf(av[5])), fmaxf(fabsf(av[6]), fabsf(av[7]))));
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
            for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(smem_bf[m_off + k][d_loc]);
            rht16_unscaled_reg_final(vc);
            float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
            float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
            float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
            float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
            max_col = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;
        }
    }

    max_g   = warp_max_32(max_g);
    max_u   = warp_max_32(max_u);
    max_row = warp_max_32(max_row);
    if constexpr (NEED_COL) max_col = warp_max_32(max_col);

    if (lane == 0) {
        sm_0[warp] = max_g; sm_1[warp] = max_u; sm_2[warp] = max_row;
        if constexpr (NEED_COL) sm_3[warp] = max_col;
    }
    __syncthreads();
    if (warp == 0) {
        float v0 = warp_max_32((lane < 8) ? sm_0[lane] : 0.0f);
        float v1 = warp_max_32((lane < 8) ? sm_1[lane] : 0.0f);
        float v2 = warp_max_32((lane < 8) ? sm_2[lane] : 0.0f);
        if (lane == 0) {
            atomic_max_f32_nonneg(&d_amax_4[0], v0);
            atomic_max_f32_nonneg(&d_amax_4[1], v1);
            atomic_max_f32_nonneg(&d_amax_4[2], v2);
        }
        if constexpr (NEED_COL) {
            float v3 = warp_max_32((lane < 8) ? sm_3[lane] : 0.0f);
            if (lane == 0) atomic_max_f32_nonneg(&d_amax_4[3], v3);
        }
    }
}

// Pass 2: Single read of (gate, up) -> emits E2M1 blk-32 4/6 (gate & up) + X_rot_bf16 + x_col_payload!
template <bool EMIT_COL>
__global__ __launch_bounds__(256, 4) void swiglu_e2m1_rht16_emit_64x64_final_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int M, int D, int M_pad, int D_pad, int B_row,
    const float* __restrict__ d_amax_4,
    uint8_t* __restrict__ g_u8, uint8_t* __restrict__ g_sc, float* __restrict__ g_sdec,
    uint8_t* __restrict__ u_u8, uint8_t* __restrict__ u_sc, float* __restrict__ u_sdec,
    __nv_bfloat16* __restrict__ X_row_rot_bf16,
    uint8_t* __restrict__ x_col_u8,
    uint8_t* __restrict__ x_col_sc,
    float* __restrict__ x_col_sdec,
    uint32_t col_rng_key,
    const uint32_t* __restrict__ d_rng_step)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][72];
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
    const int m0 = by * 64;
    const int d0 = bx * 64;
    const int tid = (int)threadIdx.x;
    const int c8 = (tid & 7) * 8;
    const int r_base = tid >> 3;
    const int half_idx = tid & 1;
    const bool fast_vec_in  = ((D & 7) == 0) && ((((uintptr_t)gate) & 15ULL) == 0ULL) && ((((uintptr_t)up) & 15ULL) == 0ULL);
    const bool fast_vec_out = ((D_pad & 7) == 0) && ((((uintptr_t)X_row_rot_bf16) & 15ULL) == 0ULL);

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc = it * 32 + r_base;
        const int row = m0 + r_loc;
        const int col = d0 + c8;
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
                    gv[j] = 0.0f;
                    uv[j] = 0.0f;
                }
            }
        }

        // Compute BF16-rounded SwiGLU act + store to SMEM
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
            *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8]) = sm_pack;
            // Emit saved E2M1 blk-32 4/6 for gate & up right here (4 lanes = 1 exact blk-32!), freeing gv/uv regs!
            const int b32_col = col >> 5;
            emit_e2m1_blk32_4over6_grp4_final(gv, amax_g, s_dec_g, inv_sdec_g, row, b32_col, M, B_row, g_u8, g_sc);
            emit_e2m1_blk32_4over6_grp4_final(uv, amax_u, s_dec_u, inv_sdec_u, row, b32_col, M, B_row, u_u8, u_sc);
        }

        // Row RHT-16 Sym-INT4 RTN -> X_row_rot_bf16
        rht16_pair8_inwarp_final(av, half_idx);
        float amax8 = fmaxf(
            fmaxf(fmaxf(fabsf(av[0]), fabsf(av[1])), fmaxf(fabsf(av[2]), fabsf(av[3]))),
            fmaxf(fmaxf(fabsf(av[4]), fabsf(av[5])), fmaxf(fabsf(av[6]), fabsf(av[7]))));
        float amax16 = fmaxf(amax8, __shfl_xor_sync(0xFFFFFFFFu, amax8, 1));
        uint8_t sc_u8 = zero_row ? 0u : cvt_f32_to_ue4m3(amax16 * inv_sdec_row);
        float eff = cvt_ue4m3_to_f32(sc_u8) * s_dec_row;
        float inv_eff = (eff > 0.0f) ? (1.0f / fmaxf(eff, 1e-38f)) : 0.0f;
        float dq_step = eff * (1.0f / 7.0f);

        float dq[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xn = fminf(fmaxf(av[j] * inv_eff, -1.0f), 1.0f);
            dq[j] = fminf(fmaxf(rintf(xn * 7.0f), -7.0f), 7.0f) * dq_step;
        }
        if (row < M && col < D_pad) {
            if (fast_vec_out && (col + 7) < D_pad) {
                uint4 out4;
                *reinterpret_cast<__nv_bfloat162*>(&out4.x) = __float22bfloat162_rn(make_float2(dq[0], dq[1]));
                *reinterpret_cast<__nv_bfloat162*>(&out4.y) = __float22bfloat162_rn(make_float2(dq[2], dq[3]));
                *reinterpret_cast<__nv_bfloat162*>(&out4.z) = __float22bfloat162_rn(make_float2(dq[4], dq[5]));
                *reinterpret_cast<__nv_bfloat162*>(&out4.w) = __float22bfloat162_rn(make_float2(dq[6], dq[7]));
                *reinterpret_cast<uint4*>(X_row_rot_bf16 + (size_t)row * (size_t)D_pad + (size_t)col) = out4;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (col + j < D_pad) X_row_rot_bf16[(size_t)row * (size_t)D_pad + (size_t)(col + j)] = __float2bfloat16_rn(dq[j]);
                }
            }
        }
    }

    if constexpr (EMIT_COL) {
        __syncthreads();
        const int mb = tid >> 6;
        const int d_loc = tid & 63;
        const int m_off = mb * 16;
        const int col_g = d0 + d_loc;

        float vc[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(smem_bf[m_off + k][d_loc]);
        rht16_unscaled_reg_final(vc);

        float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
        float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
        float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
        float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
        float amax16 = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;

        uint8_t sc_u8 = zero_col ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_sdec_col);
        float eff = cvt_ue4m3_to_f32(sc_u8) * s_dec_col;
        float inv_eff_q = (eff > 0.0f) ? (0.25f / fmaxf(eff, 1e-38f)) : 0.0f;
        uint32_t cbase = (uint32_t)col_g * (uint32_t)M_pad + (uint32_t)(m0 + m_off);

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

        const int n_m_blks = M_pad >> 4;
        const bool aligned16 = ((M_pad & 31) == 0) && ((((uintptr_t)x_col_u8) & 15ULL) == 0ULL);
        if (aligned16) {
            if (tid < 128) {
                const int r_loc = tid >> 1;
                const int v4 = tid & 1;
                const int col = d0 + r_loc;
                if (col < D && (m0 + v4 * 32) < M_pad) {
                    uint4 qv = *reinterpret_cast<const uint4*>(&col_pack[r_loc][v4 * 4]);
                    *reinterpret_cast<uint4*>(x_col_u8 + (size_t)col * (size_t)(M_pad >> 1) + (size_t)(m0 >> 1) + (size_t)(v4 * 16)) = qv;
                }
            } else if (tid < 192) {
                const int r_loc = tid - 128;
                const int col = d0 + r_loc;
                if (col < D) {
                    const int mb0 = m0 >> 4;
                    if ((mb0 + 4) <= n_m_blks && (n_m_blks & 3) == 0 && ((((uintptr_t)x_col_sc) & 3ULL) == 0ULL)) {
                        uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&sf_pack[r_loc][0]);
                        *reinterpret_cast<uint32_t*>(x_col_sc + (size_t)col * (size_t)n_m_blks + (size_t)mb0) = sf4;
                    } else {
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            if (mb0 + s < n_m_blks) x_col_sc[(size_t)col * (size_t)n_m_blks + (size_t)(mb0 + s)] = sf_pack[r_loc][s];
                        }
                    }
                }
            }
        } else {
            const int w_idx = tid & 7;
            const int rb = tid >> 3;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int r_loc = it * 32 + rb;
                const int col = d0 + r_loc;
                if (col < D && (m0 + w_idx * 8) < M_pad) {
                    *reinterpret_cast<uint32_t*>(
                        x_col_u8 + (size_t)col * (size_t)(M_pad >> 1) + (size_t)(m0 >> 1) + (size_t)(w_idx * 4)) = col_pack[r_loc][w_idx];
                }
            }
            if (tid < 64) {
                const int col = d0 + tid;
                const int mb0 = m0 >> 4;
                if (col < D) {
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        if (mb0 + s < n_m_blks) x_col_sc[(size_t)col * (size_t)n_m_blks + (size_t)(mb0 + s)] = sf_pack[tid][s];
                    }
                }
            }
        }
    }
}

// =============================================================================
// Kernel 12B: Fused FP8SavedRMSNorm -> Dual RHT-16 Sym-INT4 (Zero [M, H] norm_out!)
//   Pass 1: fp8_rmsnorm_rstd_only_final_kernel (writes x_fp8, row_scale_bf16, rstd[M])
//   Pass 2 & 3: rmsnorm_rht16_dual_{amax,symint4}_64x64_final_kernel (on-the-fly x*rstd*W)
// =============================================================================

template <int K_ELEMS>
__global__ __launch_bounds__(256, (K_ELEMS >= 16) ? 2 : 4) void fp8_rmsnorm_rstd_bf16_fast_final_kernel(
    const __nv_bfloat16* __restrict__ X,
    int M, float eps,
    uint8_t* __restrict__ x_fp8,
    __nv_bfloat16* __restrict__ row_scale_bf16,
    float* __restrict__ out_rstd)
{
    constexpr int H = 256 * K_ELEMS;
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, col = tid * K_ELEMS;
    const __nv_bfloat16* x_row = X + (size_t)row * (size_t)H;
    uint8_t* fp8_row = x_fp8 + (size_t)row * (size_t)H;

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

    __shared__ float sm_ss[8], sm_am[8], sm_inv_sc;
    if (lane == 0) { sm_ss[warp] = ss; sm_am[warp] = am; }
    __syncthreads();
    if (warp == 0) {
        float vs = warp_sum_32((lane < 8) ? sm_ss[lane] : 0.0f);
        float va = warp_max_32((lane < 8) ? sm_am[lane] : 0.0f);
        if (lane == 0) {
            out_rstd[row] = rsqrtf(vs * (1.0f / (float)H) + eps);
            float rsc = fmaxf(va * (1.0f / 448.0f), 1e-30f);
            sm_inv_sc = 1.0f / rsc;
            row_scale_bf16[row] = __float2bfloat16_rn(rsc);
        }
    }
    __syncthreads();
    const float inv_sc = sm_inv_sc;

    if constexpr (K_ELEMS == 2) {
        *reinterpret_cast<uint16_t*>(fp8_row + col) = cvt_f32x2_to_e4m3x2_rtn(xv[0]*inv_sc, xv[1]*inv_sc);
    } else if constexpr (K_ELEMS == 4) {
        uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(xv[0]*inv_sc, xv[1]*inv_sc);
        uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(xv[2]*inv_sc, xv[3]*inv_sc);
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

__global__ __launch_bounds__(256, 4) void fp8_rmsnorm_rstd_generic_final_kernel(
    const __nv_bfloat16* __restrict__ X,
    int M, int H, float eps,
    uint8_t* __restrict__ x_fp8,
    __nv_bfloat16* __restrict__ row_scale_bf16,
    float* __restrict__ out_rstd)
{
    const int row = (int)blockIdx.x;
    if (row >= M || H <= 0) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* x_row = X + (size_t)row * (size_t)H;
    uint8_t* fp8_row = x_fp8 + (size_t)row * (size_t)H;

    float ss = 0.0f, am = 0.0f;
    for (int col = tid; col < H; col += 256) {
        float vx = __bfloat162float(x_row[col]);
        ss += vx * vx; am = fmaxf(am, fabsf(vx));
    }
    ss = warp_sum_32(ss); am = warp_max_32(am);
    __shared__ float sm_ss[8], sm_am[8], sm_inv_sc;
    if (lane == 0) { sm_ss[warp] = ss; sm_am[warp] = am; }
    __syncthreads();
    if (warp == 0) {
        float vs = warp_sum_32((lane < 8) ? sm_ss[lane] : 0.0f);
        float va = warp_max_32((lane < 8) ? sm_am[lane] : 0.0f);
        if (lane == 0) {
            out_rstd[row] = rsqrtf(vs / (float)H + eps);
            float rsc = fmaxf(va * (1.0f / 448.0f), 1e-30f);
            sm_inv_sc = 1.0f / rsc;
            row_scale_bf16[row] = __float2bfloat16_rn(rsc);
        }
    }
    __syncthreads();
    const float inv_sc = sm_inv_sc;
    for (int col = tid; col < H; col += 256) {
        fp8_row[col] = cvt_f32_to_e4m3_rtn(__bfloat162float(x_row[col]) * inv_sc);
    }
}

template <bool NEED_COL>
__global__ __launch_bounds__(256, 4) void rmsnorm_rht16_dual_amax_64x64_final_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ rstd,
    int M, int H,
    float* __restrict__ d_amax_2,
    int zero_centered = 0)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][72];
    __shared__ float sm_r[8], sm_c[8];

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64;
    const int d0 = bx * 64;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int c8 = (tid & 7) * 8, r_base = tid >> 3, half_idx = tid & 1;
    const bool fast_vec = ((H & 7) == 0) && ((((uintptr_t)X) & 15ULL) == 0ULL) && ((((uintptr_t)W) & 15ULL) == 0ULL);

    // Load W[d0 + c8 .. d0 + c8 + 7] ONCE into registers (reused across both rows!)
    float wv[8];
    const int col = d0 + c8;
    const float w_off = zero_centered ? 1.0f : 0.0f;
    if ((col + 7) < H && fast_vec) {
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

    float max_row = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc = it * 32 + r_base;
        const int row = m0 + r_loc;
        const float rs = (row < M) ? rstd[row] : 0.0f;
        float v[8];

        if (row < M && (col + 7) < H && fast_vec) {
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
        if constexpr (NEED_COL) {
            uint4 sp;
            *reinterpret_cast<__nv_bfloat162*>(&sp.x) = __float22bfloat162_rn(make_float2(v[0], v[1]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.y) = __float22bfloat162_rn(make_float2(v[2], v[3]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.z) = __float22bfloat162_rn(make_float2(v[4], v[5]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.w) = __float22bfloat162_rn(make_float2(v[6], v[7]));
            *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8]) = sp;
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
        const int mb = tid >> 6, d_loc = tid & 63, m_off = mb * 16;
        if ((d0 + d_loc) < H) {
            float vc[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(smem_bf[m_off + k][d_loc]);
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
    if (lane == 0) { sm_r[warp] = max_row; if constexpr (NEED_COL) sm_c[warp] = max_col; }
    __syncthreads();
    if (warp == 0) {
        float vr = warp_max_32((lane < 8) ? sm_r[lane] : 0.0f);
        if (lane == 0) atomic_max_f32_nonneg(&d_amax_2[0], vr);
        if constexpr (NEED_COL) {
            float vc = warp_max_32((lane < 8) ? sm_c[lane] : 0.0f);
            if (lane == 0) atomic_max_f32_nonneg(&d_amax_2[1], vc);
        }
    }
}

template <bool EMIT_COL, bool EMIT_NORM_BF16>
__global__ __launch_bounds__(256, 4) void rmsnorm_rht16_dual_symint4_64x64_final_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ rstd,
    int M, int H, int M_pad, int H_pad,
    const float* __restrict__ d_amax_2,
    __nv_bfloat16* __restrict__ norm_bf16_opt,
    __nv_bfloat16* __restrict__ X_row_rot_bf16,
    uint8_t* __restrict__ x_col_u8,
    uint8_t* __restrict__ x_col_sc,
    float* __restrict__ x_col_sdec,
    uint32_t col_rng_key,
    const uint32_t* __restrict__ d_rng_step,
    int zero_centered = 0)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][72];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    col_rng_key ^= step_xor;

    const float amax_row = d_amax_2[0], s_dec_row = amax_row * (1.0f / 448.0f);
    const bool zero_row = !(amax_row > 0.0f);
    const float inv_sdec_row = (s_dec_row > 0.0f) ? (1.0f / fmaxf(s_dec_row, 1e-38f)) : 0.0f;

    float amax_col = 0.0f, s_dec_col = 0.0f, inv_sdec_col = 0.0f;
    bool zero_col = true;
    if constexpr (EMIT_COL) {
        amax_col = d_amax_2[1];
        s_dec_col = amax_col * (1.0f / 448.0f);
        zero_col = !(amax_col > 0.0f);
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
    const bool fast_vec_in  = ((H & 7) == 0) && ((((uintptr_t)X) & 15ULL) == 0ULL) && ((((uintptr_t)W) & 15ULL) == 0ULL);
    const bool fast_vec_out = ((H_pad & 7) == 0) && ((((uintptr_t)X_row_rot_bf16) & 15ULL) == 0ULL);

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
        const int r_loc = it * 32 + r_base;
        const int row = m0 + r_loc;
        const float rs = (row < M) ? rstd[row] : 0.0f;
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
        uint4 sp;
        if constexpr (EMIT_COL || EMIT_NORM_BF16) {
            *reinterpret_cast<__nv_bfloat162*>(&sp.x) = __float22bfloat162_rn(make_float2(v[0], v[1]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.y) = __float22bfloat162_rn(make_float2(v[2], v[3]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.z) = __float22bfloat162_rn(make_float2(v[4], v[5]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.w) = __float22bfloat162_rn(make_float2(v[6], v[7]));
            if constexpr (EMIT_COL) *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8]) = sp;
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
        float amax16 = fmaxf(amax8, __shfl_xor_sync(0xFFFFFFFFu, amax8, 1));
        uint8_t sc_u8 = zero_row ? 0u : cvt_f32_to_ue4m3(amax16 * inv_sdec_row);
        float eff = cvt_ue4m3_to_f32(sc_u8) * s_dec_row;
        float inv_eff = (eff > 0.0f) ? (1.0f / fmaxf(eff, 1e-38f)) : 0.0f;
        float dq_step = eff * (1.0f / 7.0f);

        float dq[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xn = fminf(fmaxf(v[j] * inv_eff, -1.0f), 1.0f);
            dq[j] = fminf(fmaxf(rintf(xn * 7.0f), -7.0f), 7.0f) * dq_step;
        }
        if (row < M && col < H_pad) {
            if (fast_vec_out && (col + 7) < H_pad) {
                uint4 out4;
                *reinterpret_cast<__nv_bfloat162*>(&out4.x) = __float22bfloat162_rn(make_float2(dq[0], dq[1]));
                *reinterpret_cast<__nv_bfloat162*>(&out4.y) = __float22bfloat162_rn(make_float2(dq[2], dq[3]));
                *reinterpret_cast<__nv_bfloat162*>(&out4.z) = __float22bfloat162_rn(make_float2(dq[4], dq[5]));
                *reinterpret_cast<__nv_bfloat162*>(&out4.w) = __float22bfloat162_rn(make_float2(dq[6], dq[7]));
                *reinterpret_cast<uint4*>(X_row_rot_bf16 + (size_t)row * (size_t)H_pad + (size_t)col) = out4;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (col + j < H_pad) X_row_rot_bf16[(size_t)row * (size_t)H_pad + (size_t)(col + j)] = __float2bfloat16_rn(dq[j]);
                }
            }
        }
    }

    if constexpr (EMIT_COL) {
        __syncthreads();
        const int mb = tid >> 6, d_loc = tid & 63, m_off = mb * 16;
        const int col_g = d0 + d_loc;
        float vc[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(smem_bf[m_off + k][d_loc]);
        rht16_unscaled_reg_final(vc);

        float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
        float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
        float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
        float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
        float amax16 = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;

        uint8_t sc_u8 = zero_col ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_sdec_col);
        float eff = cvt_ue4m3_to_f32(sc_u8) * s_dec_col;
        float inv_eff_q = (eff > 0.0f) ? (0.25f / fmaxf(eff, 1e-38f)) : 0.0f;
        uint32_t cbase = (uint32_t)col_g * (uint32_t)M_pad + (uint32_t)(m0 + m_off);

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

        const int n_m_blks = M_pad >> 4;
        const bool aligned16 = ((M_pad & 31) == 0) && ((((uintptr_t)x_col_u8) & 15ULL) == 0ULL);
        if (aligned16) {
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
        } else {
            const int w_idx = tid & 7, rb = tid >> 3;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int r_loc = it * 32 + rb, cg = d0 + r_loc;
                if (cg < H && (m0 + w_idx * 8) < M_pad) {
                    *reinterpret_cast<uint32_t*>(
                        x_col_u8 + (size_t)cg * (size_t)(M_pad >> 1) + (size_t)(m0 >> 1) + (size_t)(w_idx * 4)) = col_pack[r_loc][w_idx];
                }
            }
            if (tid < 64) {
                const int cg = d0 + tid, mb0 = m0 >> 4;
                if (cg < H) {
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        if (mb0 + s < n_m_blks) x_col_sc[(size_t)cg * (size_t)n_m_blks + (size_t)(mb0 + s)] = sf_pack[tid][s];
                    }
                }
            }
        }
    }
}
