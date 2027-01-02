#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v30 Non-GEMM Smash Kernels (Stage 5C.1):
//   1. Opt 30A: `fa_fp8_sm120_fwd_o_rht16_final_kernel<D, MODE>` (MODE=1 MXFP8, MODE=2 NVFP4)
//      - Reuses FA2's dead 16/32 KB `smem_raw` after KV loop to emit `O_r, sO_row, M_lse` PLUS
//        `o_proj` Dual RHT-16 (`O_row` + `O_col`) directly using exact `max(|O|) <= max(|V|)` theorem!
//      - Eliminates `[M, H]` BF16 `O_bshd` allocation (-218 MiB on 1B B=52), 7.8 GB GDDR7 traffic,
//        all 18 `reduce_bf16_4x_amax`, and all 18 `rht16_dual_*` calls on `o_proj`!
//   2. Opt 30B: L2-Resident `M_strip = 2048` SwiGLU MLP + Analytic `fmaxf(0.2785f, g) * |u|`
//      + Pow2 `UE4M3` Strip Scale Merge:
//      - `reduce_swiglu_bound_fast_final_kernel` (0 `expf`, 0 `rcp`, `ld_cs_u4_final`, L2-hot!)
//      - `swiglu_e2m1_rht16_nvfp4_emit_strip_final_kernel` (Path C, `st_cs_u4_final`, direct global `x_col`!)
//      - `swiglu_e2m1_rht16_mxfp8_emit_strip_final_kernel` (Path B, `st_cs_u4_final`, direct global `x_col`!)
//      - `merge_pow2_ue4m3_strip_scales_{nvfp4,mxfp8}_final_kernel` (exact mantissa-preserving UE4M3 merge!)

// =============================================================================
// Helper: Round positive float UP to exact power-of-2 (ldexpf(1.0f, e_out))
// =============================================================================
static __device__ __forceinline__ float ceil_pow2_f32_final(float v, int32_t& e_out) {
    if (!(v > 1e-37f) || !isfinite(v)) {
        e_out = -126;
        return 0.0f;
    }
    uint32_t bits = __float_as_uint(v);
    int32_t exp_unb = (int32_t)((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0u) exp_unb += 1;
    if (exp_unb < -125) exp_unb = -125;
    if (exp_unb > 126)  exp_unb = 126;
    e_out = exp_unb;
    uint32_t pbits = (uint32_t)(exp_unb + 127) << 23;
    return __uint_as_float(pbits);
}

// =============================================================================
// Opt 30A: Fused sm_120a FP8 FA2 Forward + Epilogue -> o_proj Dual RHT-16
//   MODE = 1: Path B MXFP8 (`O_row_q` E4M3 + `O_row_sf` UE8M0, `O_col_q` packed u4 + `O_col_sf` UE4M3)
//   MODE = 2: Path C NVFP4 (`O_row_q` E2M1 + `O_row_sf` UE4M3, `O_col_q` E2M1 + `O_col_sf` UE4M3)
//   Preconditions: S % 64 == 0, D in {64, 128}, H = H_q * D (% 64 == 0), M = B * S (% 64 == 0)
//   SMEM: 16 KB (D=64) or 32 KB (D=128) — ZERO increase over fa_fp8_sm120_fwd_final_kernel!
// =============================================================================

template <int D, int MODE>
__global__ __launch_bounds__(128, (D == 64) ? 4 : 2) void fa_fp8_sm120_fwd_o_rht16_final_kernel(
    const uint8_t* __restrict__ Q_r,
    const uint8_t* __restrict__ K_r,
    const uint8_t* __restrict__ V_r,
    const float* __restrict__ s_Q,
    const float* __restrict__ s_K,
    const float* __restrict__ s_V,
    const float* __restrict__ d_v_global_amax,
    uint8_t* __restrict__ O_r,
    __nv_bfloat16* __restrict__ sO_row,
    float* __restrict__ M_lse,
    uint8_t* __restrict__ O_row_q,
    uint8_t* __restrict__ O_row_sf,
    float* __restrict__ o_row_sdec_out,
    uint8_t* __restrict__ O_col_q,
    uint8_t* __restrict__ O_col_sf,
    float* __restrict__ o_col_sdec_out,
    int B, int S, int S_pad, int H_q, int H_kv, float sm_scale,
    int C_pad_row, int C_pad_col,
    int emit_col, uint32_t col_rng_key, const uint32_t* __restrict__ d_rng_step)
{
    constexpr int KC_D  = D >> 5;
    constexpr int DT_16 = D >> 4;
    constexpr int NT_D  = D >> 3;
    constexpr int TILE_BYTES = 64 * D;
    constexpr int CP_ITERS   = (D == 128) ? 4 : 2;
    constexpr int CP_R_SHIFT = (D == 128) ? 3 : 2;
    constexpr int CP_C_MASK  = (D == 128) ? 7 : 3;
    constexpr int CP_R_STEP  = (D == 128) ? 16 : 32;

    const int num_m = (S + 63) >> 6;
    const int pid_m = num_m - 1 - (int)blockIdx.x;
    const int bh_q  = (int)blockIdx.y;
    const int b     = bh_q / H_q;
    const int hq    = bh_q - b * H_q;
    const int hkv   = hq / (H_q / H_kv);
    const int bh_kv = b * H_kv + hkv;
    const int H     = H_q * D;
    const int M     = B * S;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int c4   = lane & 3;
    const int m_cta  = pid_m * 64;
    const int m_warp = m_cta + warp * 16;

    const float qk_scale = sm_scale * s_Q[bh_q] * s_K[bh_kv] * 1.4426950408889634f;
    const float v_scale  = s_V[bh_kv] * (1.0f / 448.0f);

    extern __shared__ uint8_t smem_raw[];

    const uint8_t* Q_base = Q_r + (size_t)bh_q  * (size_t)S_pad * (size_t)D;
    const uint8_t* K_base = K_r + (size_t)bh_kv * (size_t)S_pad * (size_t)D;
    const uint8_t* V_base = V_r + (size_t)bh_kv * (size_t)S_pad * (size_t)D;

    #pragma unroll
    for (int it = 0; it < CP_ITERS; ++it) {
        int r = it * CP_R_STEP + (tid >> CP_R_SHIFT);
        int c16 = tid & CP_C_MASK;
        cp_async_16_final(smem_raw + swz_64xD_final<D>(r, c16), Q_base + (size_t)(m_cta + r) * (size_t)D + (c16 << 4));
    }
    cp_async_commit_final();
    cp_async_wait_final<0>();
    __syncthreads();

    uint32_t q_reg[KC_D][4];
    #pragma unroll
    for (int kc = 0; kc < KC_D; ++kc) {
        int r_ld = warp * 16 + (lane & 15);
        int c16_ld = kc * 2 + (lane >> 4);
        ldmatrix_x4_final(q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3], smem_raw + swz_64xD_final<D>(r_ld, c16_ld));
    }
    __syncthreads();

    auto load_kv_tile = [&](int buf, int n0) {
        uint8_t* sm_k_buf = smem_raw + buf * TILE_BYTES;
        uint8_t* sm_v_buf = smem_raw + 2 * TILE_BYTES + buf * TILE_BYTES;
        #pragma unroll
        for (int it = 0; it < CP_ITERS; ++it) {
            int r = it * CP_R_STEP + (tid >> CP_R_SHIFT);
            int c16 = tid & CP_C_MASK;
            size_t g_off = (size_t)(n0 + r) * (size_t)D + (size_t)(c16 << 4);
            int s_off = swz_64xD_final<D>(r, c16);
            cp_async_16_final(sm_k_buf + s_off, K_base + g_off);
            cp_async_16_final(sm_v_buf + s_off, V_base + g_off);
        }
        cp_async_commit_final();
    };

    const int n_hi = min(m_cta + 64, S);
    const int n_blocks = (n_hi + 63) >> 6;

    float o_acc[NT_D][4];
    #pragma unroll
    for (int d = 0; d < NT_D; ++d) { o_acc[d][0] = 0.f; o_acc[d][1] = 0.f; o_acc[d][2] = 0.f; o_acc[d][3] = 0.f; }
    float m_i[2] = { -INFINITY, -INFINITY };
    float l_i[2] = { 0.f, 0.f };

    if (n_blocks > 0) load_kv_tile(0, 0);

    for (int nb = 0; nb < n_blocks; ++nb) {
        int cur = nb & 1;
        int nxt = cur ^ 1;
        if (nb + 1 < n_blocks) {
            load_kv_tile(nxt, (nb + 1) * 64);
            cp_async_wait_final<1>();
        } else {
            cp_async_wait_final<0>();
        }
        __syncthreads();

        uint8_t* sm_k_cur = smem_raw + cur * TILE_BYTES;
        uint8_t* sm_v_cur = smem_raw + 2 * TILE_BYTES + cur * TILE_BYTES;

        float s_acc[8][4];
        #pragma unroll
        for (int t = 0; t < 8; ++t) { s_acc[t][0] = 0.f; s_acc[t][1] = 0.f; s_acc[t][2] = 0.f; s_acc[t][3] = 0.f; }

        #pragma unroll
        for (int kc = 0; kc < KC_D; ++kc) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1, b2, b3;
                int n_ld = nt * 16 + ((lane >> 4) * 8) + (lane & 7);
                int c16_ld = kc * 2 + ((lane >> 3) & 1);
                ldmatrix_x4_final(b0, b1, b2, b3, sm_k_cur + swz_64xD_final<D>(n_ld, c16_ld));
                uint32_t ba[2] = { b0, b1 }, bb[2] = { b2, b3 };
                mma_m16n8k32_e4m3_final(s_acc[nt * 2 + 0], q_reg[kc], ba);
                mma_m16n8k32_e4m3_final(s_acc[nt * 2 + 1], q_reg[kc], bb);
            }
        }

        const int n0 = nb * 64;
        const bool need_mask = (n0 + 64 > m_warp) || (n0 + 64 > S);
        float m_new[2] = { m_i[0], m_i[1] };

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int col0 = n0 + t * 8 + c4 * 2;
            int col1 = col0 + 1;
            int r0 = m_warp + grp, r1 = r0 + 8;
            s_acc[t][0] *= qk_scale; s_acc[t][1] *= qk_scale;
            s_acc[t][2] *= qk_scale; s_acc[t][3] *= qk_scale;
            if (need_mask) {
                if (col0 > r0 || col0 >= S) s_acc[t][0] = -INFINITY;
                if (col1 > r0 || col1 >= S) s_acc[t][1] = -INFINITY;
                if (col0 > r1 || col0 >= S) s_acc[t][2] = -INFINITY;
                if (col1 > r1 || col1 >= S) s_acc[t][3] = -INFINITY;
            }
            m_new[0] = fmaxf(m_new[0], fmaxf(s_acc[t][0], s_acc[t][1]));
            m_new[1] = fmaxf(m_new[1], fmaxf(s_acc[t][2], s_acc[t][3]));
        }
        m_new[0] = fmaxf(m_new[0], __shfl_xor_sync(0xFFFFFFFFu, m_new[0], 1));
        m_new[0] = fmaxf(m_new[0], __shfl_xor_sync(0xFFFFFFFFu, m_new[0], 2));
        m_new[1] = fmaxf(m_new[1], __shfl_xor_sync(0xFFFFFFFFu, m_new[1], 1));
        m_new[1] = fmaxf(m_new[1], __shfl_xor_sync(0xFFFFFFFFu, m_new[1], 2));

        float alpha0 = (m_i[0] > -INFINITY) ? exp2f(m_i[0] - m_new[0]) : 0.f;
        float alpha1 = (m_i[1] > -INFINITY) ? exp2f(m_i[1] - m_new[1]) : 0.f;
        l_i[0] *= alpha0; l_i[1] *= alpha1;

        #pragma unroll
        for (int d = 0; d < NT_D; ++d) {
            o_acc[d][0] *= alpha0; o_acc[d][1] *= alpha0;
            o_acc[d][2] *= alpha1; o_acc[d][3] *= alpha1;
        }

        float l_add0 = 0.f, l_add1 = 0.f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            s_acc[t][0] = (s_acc[t][0] > -INFINITY) ? exp2f(s_acc[t][0] - m_new[0]) : 0.f;
            s_acc[t][1] = (s_acc[t][1] > -INFINITY) ? exp2f(s_acc[t][1] - m_new[0]) : 0.f;
            s_acc[t][2] = (s_acc[t][2] > -INFINITY) ? exp2f(s_acc[t][2] - m_new[1]) : 0.f;
            s_acc[t][3] = (s_acc[t][3] > -INFINITY) ? exp2f(s_acc[t][3] - m_new[1]) : 0.f;
            l_add0 += s_acc[t][0] + s_acc[t][1];
            l_add1 += s_acc[t][2] + s_acc[t][3];
        }
        l_add0 += __shfl_xor_sync(0xFFFFFFFFu, l_add0, 1);
        l_add0 += __shfl_xor_sync(0xFFFFFFFFu, l_add0, 2);
        l_add1 += __shfl_xor_sync(0xFFFFFFFFu, l_add1, 1);
        l_add1 += __shfl_xor_sync(0xFFFFFFFFu, l_add1, 2);
        l_i[0] += l_add0; l_i[1] += l_add1;
        m_i[0] = m_new[0]; m_i[1] = m_new[1];

        uint32_t p_a0[4], p_a1[4];
        pack_f32_tiles_to_a_e4m3_final(s_acc[0], s_acc[1], s_acc[2], s_acc[3], 448.0f, p_a0);
        pack_f32_tiles_to_a_e4m3_final(s_acc[4], s_acc[5], s_acc[6], s_acc[7], 448.0f, p_a1);

        const int v_r0 = lane;
        const int v_r1 = 32 + lane;
        #pragma unroll
        for (int dt = 0; dt < DT_16; ++dt) {
            uint32_t va[2], vb[2], vc[2], vd[2];
            ldmatrix_b8_x2_trans_to_b2_final(va, vb, sm_v_cur + swz_64xD_final<D>(v_r0, dt));
            mma_m16n8k32_e4m3_final(o_acc[dt * 2 + 0], p_a0, va);
            mma_m16n8k32_e4m3_final(o_acc[dt * 2 + 1], p_a0, vb);

            ldmatrix_b8_x2_trans_to_b2_final(vc, vd, sm_v_cur + swz_64xD_final<D>(v_r1, dt));
            mma_m16n8k32_e4m3_final(o_acc[dt * 2 + 0], p_a1, vc);
            mma_m16n8k32_e4m3_final(o_acc[dt * 2 + 1], p_a1, vd);
        }
        __syncthreads();
    }

    // -------------------------------------------------------------------------
    // Epilogue Stage 1: Emit M_lse, sO_row, saved FP8 O_r AND stage BF16 O[64][D]
    // into the now-dead `smem_raw` (8 KB for D=64, 16 KB for D=128 — 0 extra SMEM!)
    // -------------------------------------------------------------------------
    __nv_bfloat16* sm_o = reinterpret_cast<__nv_bfloat16*>(smem_raw); // [64][D] bank-swizzled per 64-col block

    const float inv_l0 = (l_i[0] > 0.f) ? (v_scale / l_i[0]) : 0.f;
    const float inv_l1 = (l_i[1] > 0.f) ? (v_scale / l_i[1]) : 0.f;
    const int r0_loc = warp * 16 + grp;
    const int r1_loc = r0_loc + 8;
    const int r0 = m_cta + r0_loc;
    const int r1 = m_cta + r1_loc;
    float* M_head = M_lse ? (M_lse + (size_t)bh_q * (size_t)S) : nullptr;
    uint8_t* O_r_head = O_r ? (O_r + (size_t)bh_q * (size_t)S_pad * (size_t)D) : nullptr;
    __nv_bfloat16* sO_head = sO_row ? (sO_row + (size_t)bh_q * (size_t)S) : nullptr;

    if (c4 == 0 && M_head != nullptr) {
        M_head[r0] = (l_i[0] > 0.f) ? (m_i[0] + log2f(fmaxf(l_i[0], 1e-30f))) : 0.f;
        M_head[r1] = (l_i[1] > 0.f) ? (m_i[1] + log2f(fmaxf(l_i[1], 1e-30f))) : 0.f;
    }

    float am0 = 0.f;
    #pragma unroll
    for (int dt = 0; dt < NT_D; ++dt) {
        o_acc[dt][0] *= inv_l0;
        o_acc[dt][1] *= inv_l0;
        am0 = fmaxf(am0, fmaxf(fabsf(o_acc[dt][0]), fabsf(o_acc[dt][1])));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    {
        __nv_bfloat16 sc0_bf = ceil_bf16_scale_dev(fmaxf(am0 * (1.0f / 448.0f), 1e-30f));
        float inv_sc0 = (am0 > 1e-30f) ? (1.0f / __bfloat162float(sc0_bf)) : 0.0f;
        if (c4 == 0 && sO_head != nullptr) sO_head[r0] = sc0_bf;
        uint8_t* or_dst = O_r_head ? (O_r_head + (size_t)r0 * (size_t)D) : nullptr;
        const int swz0 = ((r0_loc >> 4) & 3) * 8;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            int blk64 = col >> 6;
            int c_in  = col & 63;
            int c_swz = blk64 * 64 + (c_in ^ swz0);
            *reinterpret_cast<__nv_bfloat162*>(sm_o + r0_loc * D + c_swz) =
                __float22bfloat162_rn(make_float2(o_acc[dt][0], o_acc[dt][1]));
            if (or_dst != nullptr) {
                *reinterpret_cast<uint16_t*>(or_dst + col) =
                    cvt_f32x2_to_e4m3x2_rtn(o_acc[dt][0] * inv_sc0, o_acc[dt][1] * inv_sc0);
            }
        }
    }

    float am1 = 0.f;
    #pragma unroll
    for (int dt = 0; dt < NT_D; ++dt) {
        o_acc[dt][2] *= inv_l1;
        o_acc[dt][3] *= inv_l1;
        am1 = fmaxf(am1, fmaxf(fabsf(o_acc[dt][2]), fabsf(o_acc[dt][3])));
    }
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    {
        __nv_bfloat16 sc1_bf = ceil_bf16_scale_dev(fmaxf(am1 * (1.0f / 448.0f), 1e-30f));
        float inv_sc1 = (am1 > 1e-30f) ? (1.0f / __bfloat162float(sc1_bf)) : 0.0f;
        if (c4 == 0 && sO_head != nullptr) sO_head[r1] = sc1_bf;
        uint8_t* or_dst = O_r_head ? (O_r_head + (size_t)r1 * (size_t)D) : nullptr;
        const int swz1 = ((r1_loc >> 4) & 3) * 8;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            int blk64 = col >> 6;
            int c_in  = col & 63;
            int c_swz = blk64 * 64 + (c_in ^ swz1);
            *reinterpret_cast<__nv_bfloat162*>(sm_o + r1_loc * D + c_swz) =
                __float22bfloat162_rn(make_float2(o_acc[dt][2], o_acc[dt][3]));
            if (or_dst != nullptr) {
                *reinterpret_cast<uint16_t*>(or_dst + col) =
                    cvt_f32x2_to_e4m3x2_rtn(o_acc[dt][2] * inv_sc1, o_acc[dt][3] * inv_sc1);
            }
        }
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Epilogue Stage 2: Emit o_proj Dual RHT-16 (O_row + optional O_col)
    //   Exact zero-clipping bound: max(|R16(O)|) <= 4.0 * max(|O|) <= 4.0 * max(|V|)
    // -------------------------------------------------------------------------
    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    col_rng_key ^= step_xor;

    const float amax_o = (*d_v_global_amax) * 4.0f;
    const bool zero_o  = !(amax_o > 0.0f);
    const float s_dec_o = (MODE == 2) ? (amax_o * (1.0f / 2688.0f)) : (amax_o * (1.0f / 448.0f));
    const float inv_s_o = zero_o ? 0.0f : __frcp_rn(fmaxf(s_dec_o, 1e-38f));
    const float inv_6s  = inv_s_o * (1.0f / 6.0f);

    if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
        if (o_row_sdec_out != nullptr) *o_row_sdec_out = s_dec_o;
        if (emit_col && o_col_sdec_out != nullptr) *o_col_sdec_out = s_dec_o;
    }

    const int g_m0   = b * S + m_cta;
    const int g_d0   = hq * D;
    const int r_base = tid >> 3;        // 0..15 (16 rows per iter x 4 iters = 64 rows)
    const int c8     = (tid & 7) * 8;   // 0, 8, ..., 56
    const int half_i = tid & 1;
    const int q_lane = tid & 3;
    const int d_sf_blks = (MODE == 2) ? (H >> 4) : (H >> 5);

    // 2A. Row RHT-16 (128 threads -> 4 iters x 16 rows per 64-col block)
    #pragma unroll
    for (int blk64 = 0; blk64 < (D >> 6); ++blk64) {
        const int col_g = g_d0 + blk64 * 64 + c8;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r_loc = it * 16 + r_base;
            const int row_g = g_m0 + r_loc;
            const int c_swz = blk64 * 64 + (c8 ^ (((r_loc >> 4) & 3) * 8));
            uint4 raw = *reinterpret_cast<const uint4*>(sm_o + r_loc * D + c_swz);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            rht16_pair8_inwarp_final(v, half_i);

            float am8 = fmaxf(
                fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            float am16 = fmaxf(am8, __shfl_xor_sync(0xFFFFFFFFu, am8, 1));

            if constexpr (MODE == 2) {
                // Path C NVFP4 E2M1 + UE4M3
                uint8_t d_byte = zero_o ? 0u : cvt_f32_to_ue4m3(am16 * inv_6s);
                float d_tilde  = cvt_ue4m3_to_f32(d_byte);
                float m_b      = (d_tilde > 0.0f && !zero_o) ? (inv_s_o * __frcp_rn(d_tilde)) : 0.0f;
                uint32_t out4  = (uint32_t)cvt_f32x2_to_e2m1x2_rtn_final(v[0]*m_b, v[1]*m_b)
                               | ((uint32_t)cvt_f32x2_to_e2m1x2_rtn_final(v[2]*m_b, v[3]*m_b) << 8)
                               | ((uint32_t)cvt_f32x2_to_e2m1x2_rtn_final(v[4]*m_b, v[5]*m_b) << 16)
                               | ((uint32_t)cvt_f32x2_to_e2m1x2_rtn_final(v[6]*m_b, v[7]*m_b) << 24);
                uint32_t w1 = __shfl_xor_sync(0xFFFFFFFFu, out4, 1);
                uint32_t w2 = __shfl_xor_sync(0xFFFFFFFFu, out4, 2);
                uint32_t w3 = __shfl_xor_sync(0xFFFFFFFFu, out4, 3);
                if (q_lane == 0) {
                    st_cs_u4_final(O_row_q + (size_t)row_g * (size_t)(H >> 1) + (size_t)(col_g >> 1), make_uint4(out4, w1, w2, w3));
                }
                if (half_i == 0) {
                    O_row_sf[swizzle_32_4_4_offset_final(row_g, col_g >> 4, C_pad_row)] = d_byte;
                    if ((col_g + 16) == H) {
                        for (int c = d_sf_blks; c < C_pad_row; ++c) {
                            O_row_sf[swizzle_32_4_4_offset_final(row_g, c, C_pad_row)] = 0u;
                        }
                    }
                }
            } else {
                // Path B exact Sym-INT4 RTN -> MXFP8 blk-32 E4M3 + UE8M0
                uint8_t sc_u8 = zero_o ? 0u : cvt_f32_to_ue4m3(am16 * inv_s_o);
                float eff     = cvt_ue4m3_to_f32(sc_u8) * s_dec_o;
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
                float am32 = grp4_max_final(dq_max8);
                uint32_t e_r; float inv_Er;
                compute_mxfp8_ue8m0_scale_final(am32, e_r, inv_Er);
                uint2 o2 = pack8_f32_to_e4m3_u2_final(dq, inv_Er);
                uint32_t hi_x = __shfl_xor_sync(0xFFFFFFFFu, o2.x, 1);
                uint32_t hi_y = __shfl_xor_sync(0xFFFFFFFFu, o2.y, 1);
                if (half_i == 0) {
                    st_cs_u4_final(O_row_q + (size_t)row_g * (size_t)H + (size_t)col_g, make_uint4(o2.x, o2.y, hi_x, hi_y));
                }
                if (q_lane == 0) {
                    O_row_sf[swizzle_32_4_4_offset_final(row_g, col_g >> 5, C_pad_row)] = (uint8_t)e_r;
                }
            }
        }
    }

    // 2B. Column RHT-16 (when emit_col): 128 threads -> 2 iters x 32 cols per 64-col block!
    // Uses scratch tail of smem_raw (`smem_raw + 64*D*2`) for staging `col_pack[32][8]` (1 KB) + `sf_pack[32][4]` (128 B).
    if (!emit_col) return;

    uint32_t (*col_pack)[8] = reinterpret_cast<uint32_t (*)[8]>(smem_raw + (size_t)64 * (size_t)D * 2ULL);
    uint8_t  (*sf_pack)[4]  = reinterpret_cast<uint8_t  (*)[4]>(smem_raw + (size_t)64 * (size_t)D * 2ULL + 1024ULL);

    const int mb     = tid & 3;         // 0..3 (which 16-row block in 0..63)
    const int d_half = tid >> 2;        // 0..31 (32 cols per iter)
    const int m_off  = mb * 16;
    const int m_g    = g_m0 + m_off;
    const int m_sf_blks = M >> 4;

    #pragma unroll
    for (int blk64 = 0; blk64 < (D >> 6); ++blk64) {
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            const int d_loc = ci * 32 + d_half;
            const int col_g = g_d0 + blk64 * 64 + d_loc;
            const int d_swz = blk64 * 64 + (d_loc ^ (mb * 8));

            float vc[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(sm_o[(m_off + k) * D + d_swz]);
            rht16_unscaled_reg_final(vc);

            float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
            float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
            float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
            float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
            float amax16 = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;

            uint32_t w0, w1;
            uint8_t sc_u8;
            if constexpr (MODE == 2) {
                sc_u8 = zero_o ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_6s);
                float d_t = cvt_ue4m3_to_f32(sc_u8);
                float m_b = (d_t > 0.0f && !zero_o) ? (0.25f * inv_s_o * __frcp_rn(d_t)) : 0.0f;
                uint32_t qbase = ((uint32_t)col_g * (uint32_t)M + (uint32_t)m_g) >> 2;
                uint32_t r0 = fmix32_final(col_rng_key ^ ((qbase + 0u) * 0x9E3779B9u));
                uint32_t r1 = fmix32_final(col_rng_key ^ ((qbase + 1u) * 0x9E3779B9u));
                uint32_t r2 = fmix32_final(col_rng_key ^ ((qbase + 2u) * 0x9E3779B9u));
                uint32_t r3 = fmix32_final(col_rng_key ^ ((qbase + 3u) * 0x9E3779B9u));
                w0 = pack4_sr8_e2m1_final(vc[0]*m_b, vc[1]*m_b, vc[2]*m_b, vc[3]*m_b, r0)
                   | (pack4_sr8_e2m1_final(vc[4]*m_b, vc[5]*m_b, vc[6]*m_b, vc[7]*m_b, r1) << 16);
                w1 = pack4_sr8_e2m1_final(vc[8]*m_b, vc[9]*m_b, vc[10]*m_b, vc[11]*m_b, r2)
                   | (pack4_sr8_e2m1_final(vc[12]*m_b, vc[13]*m_b, vc[14]*m_b, vc[15]*m_b, r3) << 16);
            } else {
                sc_u8 = zero_o ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_s_o);
                float eff = cvt_ue4m3_to_f32(sc_u8) * s_dec_o;
                float inv_eff_q = (eff > 0.0f) ? (0.25f / fmaxf(eff, 1e-38f)) : 0.0f;
                uint32_t cbase = ((uint32_t)col_g * (uint32_t)M + (uint32_t)m_g) >> 1;
                w0 = 0u; w1 = 0u;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t h = fmix32_final(col_rng_key ^ ((cbase + (uint32_t)p) * 0x9E3779B9u));
                    float u0 = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                    float u1 = (float)(h >> 16) * (1.0f / 65536.0f);
                    int q0 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[2*p+0] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u0), -7.0f), 7.0f) + 7;
                    int q1 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[2*p+1] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u1), -7.0f), 7.0f) + 7;
                    w0 |= ((uint32_t)(q0 | (q1 << 4))) << (p * 8);
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t h = fmix32_final(col_rng_key ^ ((cbase + (uint32_t)(4 + p)) * 0x9E3779B9u));
                    float u0 = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                    float u1 = (float)(h >> 16) * (1.0f / 65536.0f);
                    int q0 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[8+2*p+0] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u0), -7.0f), 7.0f) + 7;
                    int q1 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[8+2*p+1] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u1), -7.0f), 7.0f) + 7;
                    w1 |= ((uint32_t)(q0 | (q1 << 4))) << (p * 8);
                }
            }
            col_pack[d_half][mb * 2 + 0] = w0;
            col_pack[d_half][mb * 2 + 1] = w1;
            sf_pack[d_half][mb]          = sc_u8;
            __syncthreads();

            // Coalesced 16-byte STG.E.128 .cs writes: 32 cols x 32 bytes (2 x uint4 per col = 64 threads!)
            if (tid < 64) {
                int c_w = tid >> 1;
                int seg = tid & 1;
                int cg  = g_d0 + blk64 * 64 + ci * 32 + c_w;
                uint4 v16 = *reinterpret_cast<const uint4*>(&col_pack[c_w][seg * 4]);
                st_cs_u4_final(O_col_q + (size_t)cg * (size_t)(M >> 1) + (size_t)((g_m0 >> 1) + seg * 16), v16);
            }
            // Write scales: 32 cols x 4 blocks = 128 threads!
            {
                int cg = g_d0 + blk64 * 64 + ci * 32 + d_half;
                int m_blk = (g_m0 >> 4) + mb;
                if constexpr (MODE == 2) {
                    O_col_sf[swizzle_32_4_4_offset_final(cg, m_blk, C_pad_col)] = sf_pack[d_half][mb];
                    if ((m_blk + 1) == m_sf_blks) {
                        for (int c = m_sf_blks; c < C_pad_col; ++c) {
                            O_col_sf[swizzle_32_4_4_offset_final(cg, c, C_pad_col)] = 0u;
                        }
                    }
                } else {
                    O_col_sf[(size_t)cg * (size_t)(M >> 4) + (size_t)m_blk] = sf_pack[d_half][mb];
                }
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// Opt 30B: L2-Resident M_strip=2048 SwiGLU MLP Kernels
//   1. `reduce_swiglu_bound_fast_final_kernel`:
//      Exact analytic bound |silu(g)*u| <= fmaxf(0.2785f, g) * fabsf(u) (0 expf, 0 rcp!)
// =============================================================================

__global__ __launch_bounds__(256, 4) void reduce_swiglu_bound_fast_final_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int M, int D,
    float* __restrict__ out_amax_4)
{
    const uint64_t n_elems = (uint64_t)M * (uint64_t)D;
    const uint64_t n_vec8  = n_elems >> 3;
    const uint64_t tid_g   = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    const uint64_t stride  = (uint64_t)gridDim.x * 256ULL;

    float mg = 0.0f, mu = 0.0f, my = 0.0f;
    for (uint64_t idx = tid_g; idx < n_vec8; idx += stride) {
        uint4 rg = ld_cs_u4_final(gate + (idx << 3));
        uint4 ru = ld_cs_u4_final(up   + (idx << 3));
        float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
        float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
        float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.z));
        float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.w));
        float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
        float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
        float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
        float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));

        float gv[8] = {g0.x, g0.y, g1.x, g1.y, g2.x, g2.y, g3.x, g3.y};
        float uv[8] = {u0.x, u0.y, u1.x, u1.y, u2.x, u2.y, u3.x, u3.y};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float g = gv[j];
            float au = fabsf(uv[j]);
            mg = fmaxf(mg, fabsf(g));
            mu = fmaxf(mu, au);
            my = fmaxf(my, fmaxf(0.2785f, g) * au);
        }
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    mg = warp_max_32(mg); mu = warp_max_32(mu); my = warp_max_32(my);
    __shared__ float sm[3][8];
    if (lane == 0) { sm[0][warp] = mg; sm[1][warp] = mu; sm[2][warp] = my; }
    __syncthreads();
    if (tid < 3) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[tid][w]);
        if (tid == 2) {
            float y4 = m * 4.0f;
            if (y4 > 0.0f) {
                atomicMax(reinterpret_cast<unsigned int*>(out_amax_4 + 2), __float_as_uint(y4));
                atomicMax(reinterpret_cast<unsigned int*>(out_amax_4 + 3), __float_as_uint(y4));
            }
        } else if (m > 0.0f) {
            atomicMax(reinterpret_cast<unsigned int*>(out_amax_4 + tid), __float_as_uint(m));
        }
    }
}

// =============================================================================
// Opt 30B-2: Strip SwiGLU Emit (Path C NVFP4) -> local act_row + global x_col (pow2 s_dec!)
// =============================================================================

template <bool EMIT_COL>
__global__ __launch_bounds__(256, 4) void swiglu_e2m1_rht16_nvfp4_emit_strip_final_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int m_len, int D, int m_len_pad, int D_pad, int B_row,
    int m0_global, int M_total, int M_total_pad,
    int C_pad_row, int C_pad_col_total,
    int strip_idx,
    const float* __restrict__ d_amax_4,
    int32_t* __restrict__ d_strip_exp_i32,
    int32_t* __restrict__ d_max_exp_i32,
    uint8_t* __restrict__ g_u8, uint8_t* __restrict__ g_sc, float* __restrict__ g_sdec_arr,
    uint8_t* __restrict__ u_u8, uint8_t* __restrict__ u_sc, float* __restrict__ u_sdec_arr,
    uint8_t* __restrict__ X_row_q, uint8_t* __restrict__ X_row_sf, float* __restrict__ x_row_sdec,
    uint8_t* __restrict__ x_col_q_global, uint8_t* __restrict__ x_col_sf_global,
    uint32_t col_rng_key, const uint32_t* __restrict__ d_rng_step)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][64];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    col_rng_key ^= step_xor;

    const float amax_g = d_amax_4[0], amax_u = d_amax_4[1];
    const float amax_r = d_amax_4[2], amax_c = d_amax_4[3];
    const float s_dec_g = amax_g * (1.0f / 2688.0f), s_dec_u = amax_u * (1.0f / 2688.0f);
    const float s_dec_r = amax_r * (1.0f / 2688.0f);
    int32_t e_col = -126;
    const float s_dec_c = EMIT_COL ? ceil_pow2_f32_final(amax_c * (1.0f / 2688.0f), e_col) : 0.0f;

    const bool zero_g = !(amax_g > 0.0f), zero_u = !(amax_u > 0.0f);
    const bool zero_r = !(amax_r > 0.0f), zero_c = !(s_dec_c > 0.0f);
    const float inv_sdec_g = zero_g ? 0.0f : __frcp_rn(fmaxf(s_dec_g, 1e-38f));
    const float inv_sdec_u = zero_u ? 0.0f : __frcp_rn(fmaxf(s_dec_u, 1e-38f));
    const float inv_s_r    = zero_r ? 0.0f : __frcp_rn(fmaxf(s_dec_r, 1e-38f));
    const float inv_6s_r   = inv_s_r * (1.0f / 6.0f);
    const float inv_s_c    = zero_c ? 0.0f : __frcp_rn(fmaxf(s_dec_c, 1e-38f));
    const float inv_6s_c   = inv_s_c * (1.0f / 6.0f);

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        if (x_row_sdec) x_row_sdec[0] = s_dec_r;
        if constexpr (EMIT_COL) {
            if (g_sdec_arr) g_sdec_arr[strip_idx] = s_dec_g;
            if (u_sdec_arr) u_sdec_arr[strip_idx] = s_dec_u;
            if (d_strip_exp_i32) d_strip_exp_i32[strip_idx] = e_col;
            if (d_max_exp_i32) atomicMax(d_max_exp_i32, e_col);
        }
    }

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64, d0 = bx * 64;
    const int tid = (int)threadIdx.x;
    const int c8 = (tid & 7) * 8, r_base = tid >> 3, half_idx = tid & 1, q_lane = tid & 3;
    const int d_sf_blks = D_pad >> 4;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int row_l  = m0 + r_loc;
        const int row_g  = m0_global + row_l;
        const int col    = d0 + c8;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);
        float gv[8], uv[8], yv[8];

        if (row_l < m_len && (col + 7) < D) {
            uint4 rg = ld_cs_u4_final(gate + (size_t)row_l * (size_t)D + (size_t)col);
            uint4 ru = ld_cs_u4_final(up   + (size_t)row_l * (size_t)D + (size_t)col);
            float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
            float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
            float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.z));
            float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.w));
            gv[0]=g0.x; gv[1]=g0.y; gv[2]=g1.x; gv[3]=g1.y; gv[4]=g2.x; gv[5]=g2.y; gv[6]=g3.x; gv[7]=g3.y;
            float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
            float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
            float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
            float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));
            uv[0]=u0.x; uv[1]=u0.y; uv[2]=u1.x; uv[3]=u1.y; uv[4]=u2.x; uv[5]=u2.y; uv[6]=u3.x; uv[7]=u3.y;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) { gv[j] = 0.0f; uv[j] = 0.0f; }
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float g = gv[j];
            yv[j] = (g * __frcp_rn(1.0f + __expf(-g))) * uv[j];
        }

        if constexpr (EMIT_COL) {
            uint4 sp;
            *reinterpret_cast<__nv_bfloat162*>(&sp.x) = __float22bfloat162_rn(make_float2(yv[0], yv[1]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.y) = __float22bfloat162_rn(make_float2(yv[2], yv[3]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.z) = __float22bfloat162_rn(make_float2(yv[4], yv[5]));
            *reinterpret_cast<__nv_bfloat162*>(&sp.w) = __float22bfloat162_rn(make_float2(yv[6], yv[7]));
            *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8_swz]) = sp;

            const int b32_col = col >> 5;
            emit_e2m1_blk32_4over6_grp4_final(gv, amax_g, s_dec_g, inv_sdec_g, row_g, b32_col, M_total, B_row, g_u8, g_sc);
            emit_e2m1_blk32_4over6_grp4_final(uv, amax_u, s_dec_u, inv_sdec_u, row_g, b32_col, M_total, B_row, u_u8, u_sc);
        }

        rht16_pair8_inwarp_final(yv, half_idx);
        float amax8 = fmaxf(
            fmaxf(fmaxf(fabsf(yv[0]), fabsf(yv[1])), fmaxf(fabsf(yv[2]), fabsf(yv[3]))),
            fmaxf(fmaxf(fabsf(yv[4]), fabsf(yv[5])), fmaxf(fabsf(yv[6]), fabsf(yv[7]))));
        float amax16 = fmaxf(amax8, __shfl_xor_sync(0xFFFFFFFFu, amax8, 1));
        uint8_t d_byte = zero_r ? 0u : cvt_f32_to_ue4m3(amax16 * inv_6s_r);
        float d_tilde  = cvt_ue4m3_to_f32(d_byte);
        float m_b      = (d_tilde > 0.0f && !zero_r) ? (inv_s_r * __frcp_rn(d_tilde)) : 0.0f;

        uint32_t out4 = 0u;
        if (row_l < m_len_pad && col < D_pad) {
            out4 = (uint32_t)cvt_f32x2_to_e2m1x2_rtn_final(yv[0]*m_b, yv[1]*m_b)
                 | ((uint32_t)cvt_f32x2_to_e2m1x2_rtn_final(yv[2]*m_b, yv[3]*m_b) << 8)
                 | ((uint32_t)cvt_f32x2_to_e2m1x2_rtn_final(yv[4]*m_b, yv[5]*m_b) << 16)
                 | ((uint32_t)cvt_f32x2_to_e2m1x2_rtn_final(yv[6]*m_b, yv[7]*m_b) << 24);
            if (half_idx == 0) {
                X_row_sf[swizzle_32_4_4_offset_final(row_l, col >> 4, C_pad_row)] = d_byte;
                if ((col + 16) == D_pad) {
                    for (int c = d_sf_blks; c < C_pad_row; ++c) X_row_sf[swizzle_32_4_4_offset_final(row_l, c, C_pad_row)] = 0u;
                }
            }
        }
        uint32_t w1 = __shfl_xor_sync(0xFFFFFFFFu, out4, 1);
        uint32_t w2 = __shfl_xor_sync(0xFFFFFFFFu, out4, 2);
        uint32_t w3 = __shfl_xor_sync(0xFFFFFFFFu, out4, 3);
        if (q_lane == 0 && row_l < m_len_pad && col < D_pad) {
            st_cs_u4_final(X_row_q + (size_t)row_l * (size_t)(D_pad >> 1) + (size_t)(col >> 1), make_uint4(out4, w1, w2, w3));
        }
    }

    if constexpr (EMIT_COL) {
        __syncthreads();
        emit_col_rht16_nvfp4_sr_final(
            smem_bf, col_pack, sf_pack, m0_global + m0, d0, M_total_pad, D_pad, C_pad_col_total,
            zero_c, inv_s_c, inv_6s_c, x_col_q_global, x_col_sf_global, col_rng_key);
    }
}

// =============================================================================
// Opt 30B-3: Strip SwiGLU Emit (Path B MXFP8) -> local act_row + global x_col (pow2 s_dec!)
// =============================================================================

template <bool EMIT_COL>
__global__ __launch_bounds__(256, 4) void swiglu_e2m1_rht16_mxfp8_emit_strip_final_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int m_len, int D, int m_len_pad, int D_pad, int B_row,
    int m0_global, int M_total, int M_total_pad,
    int C_pad_row, int strip_idx,
    const float* __restrict__ d_amax_4,
    int32_t* __restrict__ d_strip_exp_i32,
    int32_t* __restrict__ d_max_exp_i32,
    uint8_t* __restrict__ g_u8, uint8_t* __restrict__ g_sc, float* __restrict__ g_sdec_arr,
    uint8_t* __restrict__ u_u8, uint8_t* __restrict__ u_sc, float* __restrict__ u_sdec_arr,
    uint8_t* __restrict__ X_row_fp8, uint8_t* __restrict__ X_row_sf,
    uint8_t* __restrict__ x_col_u8_global, uint8_t* __restrict__ x_col_sc_global,
    uint32_t col_rng_key, const uint32_t* __restrict__ d_rng_step)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][64];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    col_rng_key ^= step_xor;

    const float amax_g = d_amax_4[0], s_dec_g = amax_g * (1.0f / 2688.0f);
    const float inv_sdec_g = (s_dec_g > 0.0f) ? __frcp_rn(fmaxf(s_dec_g, 1e-38f)) : 0.0f;
    const float amax_u = d_amax_4[1], s_dec_u = amax_u * (1.0f / 2688.0f);
    const float inv_sdec_u = (s_dec_u > 0.0f) ? __frcp_rn(fmaxf(s_dec_u, 1e-38f)) : 0.0f;
    const float amax_row = d_amax_4[2], s_dec_row = amax_row * (1.0f / 448.0f);
    const bool zero_row = !(amax_row > 0.0f);
    const float inv_sdec_row = zero_row ? 0.0f : __frcp_rn(fmaxf(s_dec_row, 1e-38f));

    int32_t e_col = -126;
    const float s_dec_col = EMIT_COL ? ceil_pow2_f32_final(d_amax_4[3] * (1.0f / 448.0f), e_col) : 0.0f;
    const bool zero_col = !(s_dec_col > 0.0f);
    const float inv_sdec_col = zero_col ? 0.0f : __frcp_rn(fmaxf(s_dec_col, 1e-38f));

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        if constexpr (EMIT_COL) {
            if (g_sdec_arr) g_sdec_arr[strip_idx] = s_dec_g;
            if (u_sdec_arr) u_sdec_arr[strip_idx] = s_dec_u;
            if (d_strip_exp_i32) d_strip_exp_i32[strip_idx] = e_col;
            if (d_max_exp_i32) atomicMax(d_max_exp_i32, e_col);
        }
    }

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64, d0 = bx * 64;
    const int tid = (int)threadIdx.x;
    const int c8 = (tid & 7) * 8, r_base = tid >> 3, half_idx = tid & 1, q_lane = tid & 3;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int row_l  = m0 + r_loc;
        const int row_g  = m0_global + row_l;
        const int col    = d0 + c8;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);
        float gv[8], uv[8], av[8];

        if (row_l < m_len && (col + 7) < D) {
            uint4 rg = ld_cs_u4_final(gate + (size_t)row_l * (size_t)D + (size_t)col);
            uint4 ru = ld_cs_u4_final(up   + (size_t)row_l * (size_t)D + (size_t)col);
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
            for (int j = 0; j < 8; ++j) { gv[j] = 0.0f; uv[j] = 0.0f; }
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            av[j] = (gv[j] * __frcp_rn(1.0f + __expf(-gv[j]))) * uv[j];
        }
        if constexpr (EMIT_COL) {
            uint4 sm_pack;
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.x) = __float22bfloat162_rn(make_float2(av[0], av[1]));
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.y) = __float22bfloat162_rn(make_float2(av[2], av[3]));
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.z) = __float22bfloat162_rn(make_float2(av[4], av[5]));
            *reinterpret_cast<__nv_bfloat162*>(&sm_pack.w) = __float22bfloat162_rn(make_float2(av[6], av[7]));
            *reinterpret_cast<uint4*>(&smem_bf[r_loc][c8_swz]) = sm_pack;
            const int b32_col = col >> 5;
            emit_e2m1_blk32_4over6_grp4_final(gv, amax_g, s_dec_g, inv_sdec_g, row_g, b32_col, M_total, B_row, g_u8, g_sc);
            emit_e2m1_blk32_4over6_grp4_final(uv, amax_u, s_dec_u, inv_sdec_u, row_g, b32_col, M_total, B_row, u_u8, u_sc);
        }

        rht16_pair8_inwarp_final(av, half_idx);
        float amax8 = fmaxf(
            fmaxf(fmaxf(fabsf(av[0]), fabsf(av[1])), fmaxf(fabsf(av[2]), fabsf(av[3]))),
            fmaxf(fmaxf(fabsf(av[4]), fabsf(av[5])), fmaxf(fabsf(av[6]), fabsf(av[7]))));
        float amax16 = fmaxf(amax8, __shfl_xor_sync(0xFFFFFFFFu, amax8, 1));
        uint8_t sc_u8 = zero_row ? 0u : cvt_f32_to_ue4m3(amax16 * inv_sdec_row);
        float eff     = cvt_ue4m3_to_f32(sc_u8) * s_dec_row;
        float inv_eff = (eff > 0.0f) ? __frcp_rn(fmaxf(eff, 1e-38f)) : 0.0f;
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
        float am32 = grp4_max_final(dq_max8);
        uint32_t e_r; float inv_Er;
        compute_mxfp8_ue8m0_scale_final(am32, e_r, inv_Er);
        uint2 o2 = make_uint2(0u, 0u);
        if (row_l < m_len_pad && col < D_pad) {
            o2 = pack8_f32_to_e4m3_u2_final(dq, inv_Er);
            if (q_lane == 0) X_row_sf[swizzle_32_4_4_offset_final(row_l, col >> 5, C_pad_row)] = (uint8_t)e_r;
        }
        uint32_t hi_x = __shfl_xor_sync(0xFFFFFFFFu, o2.x, 1);
        uint32_t hi_y = __shfl_xor_sync(0xFFFFFFFFu, o2.y, 1);
        if (half_idx == 0 && row_l < m_len_pad && col < D_pad) {
            st_cs_u4_final(X_row_fp8 + (size_t)row_l * (size_t)D_pad + (size_t)col, make_uint4(o2.x, o2.y, hi_x, hi_y));
        }
    }

    if constexpr (EMIT_COL) {
        __syncthreads();
        const int mb    = tid >> 6;
        const int d_loc = tid & 63;
        const int m_off = mb * 16;
        const int col_g = d0 + d_loc;
        const int m_g   = m0_global + m0 + m_off;
        const int d_swz = d_loc ^ (mb * 8);

        uint32_t w0 = 0u, w1 = 0u;
        uint8_t sc_u8 = 0u;
        if (col_g < D && m_g < M_total_pad) {
            float vc[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(smem_bf[m_off + k][d_swz]);
            rht16_unscaled_reg_final(vc);

            float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
            float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
            float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
            float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
            float amax16 = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;

            sc_u8 = zero_col ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_sdec_col);
            float eff       = cvt_ue4m3_to_f32(sc_u8) * s_dec_col;
            float inv_eff_q = (eff > 0.0f) ? (0.25f / fmaxf(eff, 1e-38f)) : 0.0f;
            uint32_t cbase  = ((uint32_t)col_g * (uint32_t)M_total_pad + (uint32_t)m_g) >> 1;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t h = fmix32_final(col_rng_key ^ ((cbase + (uint32_t)p) * 0x9E3779B9u));
                float u0 = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                float u1 = (float)(h >> 16) * (1.0f / 65536.0f);
                int q0 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[2*p+0] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u0), -7.0f), 7.0f) + 7;
                int q1 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[2*p+1] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u1), -7.0f), 7.0f) + 7;
                w0 |= ((uint32_t)(q0 | (q1 << 4))) << (p * 8);
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t h = fmix32_final(col_rng_key ^ ((cbase + (uint32_t)(4 + p)) * 0x9E3779B9u));
                float u0 = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                float u1 = (float)(h >> 16) * (1.0f / 65536.0f);
                int q0 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[8+2*p+0] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u0), -7.0f), 7.0f) + 7;
                int q1 = (int)fminf(fmaxf(floorf(fminf(fmaxf(vc[8+2*p+1] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u1), -7.0f), 7.0f) + 7;
                w1 |= ((uint32_t)(q0 | (q1 << 4))) << (p * 8);
            }
        }
        col_pack[d_loc][mb * 2 + 0] = w0;
        col_pack[d_loc][mb * 2 + 1] = w1;
        sf_pack[d_loc][mb]          = sc_u8;
        __syncthreads();

        // Coalesced STG.E.128 .cs writes (128 threads: 64 cols x 2 uint4!)
        if (tid < 128) {
            int c_w = tid >> 1;
            int seg = tid & 1;
            int cg  = d0 + c_w;
            int mg0 = m0_global + m0 + seg * 32;
            if (cg < D && mg0 < M_total_pad) {
                uint4 v16 = *reinterpret_cast<const uint4*>(&col_pack[c_w][seg * 4]);
                st_cs_u4_final(x_col_u8_global + (size_t)cg * (size_t)(M_total_pad >> 1) + (size_t)(mg0 >> 1), v16);
            }
        }
        {
            int c_w = tid >> 2;
            int b_m = tid & 3;
            int cg  = d0 + c_w;
            int m_blk = ((m0_global + m0) >> 4) + b_m;
            if (cg < D && (m_blk * 16) < M_total_pad) {
                x_col_sc_global[(size_t)cg * (size_t)(M_total_pad >> 4) + (size_t)m_blk] = sf_pack[c_w][b_m];
            }
        }
    }
}

// =============================================================================
// Opt 30B-4: Exact Power-of-2 UE4M3 Strip Scale Merge (~0.05 ms!)
//   Single global `x_col_sdec = 2^{e_max}` so Wgrad runs as ONE 1-shot GEMM!
// =============================================================================

__global__ __launch_bounds__(256, 4) void merge_pow2_ue4m3_strip_scales_nvfp4_final_kernel(
    uint8_t* __restrict__ x_col_sf,
    const int32_t* __restrict__ d_strip_exp_i32,
    const int32_t* __restrict__ d_max_exp_i32,
    float* __restrict__ x_col_sdec_out,
    int D_pad, int M_total_pad, int C_pad_col, int M_strip)
{
    const int32_t e_max = *d_max_exp_i32;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && x_col_sdec_out != nullptr) {
        *x_col_sdec_out = (e_max > -126) ? __uint_as_float((uint32_t)(e_max + 127) << 23) : 0.0f;
    }
    const int m_blks = M_total_pad >> 4;
    const int m_blk  = (int)blockIdx.x * 4 + ((int)threadIdx.x & 3);
    const int d_row  = (int)blockIdx.y * 64 + ((int)threadIdx.x >> 2);
    if (d_row >= D_pad || m_blk >= m_blks) return;

    const int s_idx = (m_blk << 4) / M_strip;
    const int32_t delta_e = e_max - d_strip_exp_i32[s_idx];
    if (delta_e <= 0) return;

    const size_t off = swizzle_32_4_4_offset_final(d_row, m_blk, C_pad_col);
    const uint8_t b  = x_col_sf[off];
    if (b == 0u) return;
    const float sc = ldexpf(1.0f, -delta_e);
    x_col_sf[off] = ceil_ue4m3_u8_final_dev(cvt_ue4m3_to_f32(b) * sc);
}

__global__ __launch_bounds__(256, 4) void merge_pow2_ue4m3_strip_scales_mxfp8_final_kernel(
    uint8_t* __restrict__ x_col_sc,
    const int32_t* __restrict__ d_strip_exp_i32,
    const int32_t* __restrict__ d_max_exp_i32,
    float* __restrict__ x_col_sdec_out,
    int D, int M_total_pad, int M_strip)
{
    const int32_t e_max = *d_max_exp_i32;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && x_col_sdec_out != nullptr) {
        *x_col_sdec_out = (e_max > -126) ? __uint_as_float((uint32_t)(e_max + 127) << 23) : 0.0f;
    }
    const int m_blks = M_total_pad >> 4;
    const int m_blk  = (int)blockIdx.x * 64 + ((int)threadIdx.x & 63);
    const int d_row  = (int)blockIdx.y * 4 + ((int)threadIdx.x >> 6);
    if (d_row >= D || m_blk >= m_blks) return;

    const int s_idx = (m_blk << 4) / M_strip;
    const int32_t delta_e = e_max - d_strip_exp_i32[s_idx];
    if (delta_e <= 0) return;

    const size_t off = (size_t)d_row * (size_t)m_blks + (size_t)m_blk;
    const uint8_t b  = x_col_sc[off];
    if (b == 0u) return;
    const float sc = ldexpf(1.0f, -delta_e);
    x_col_sc[off] = ceil_ue4m3_u8_final_dev(cvt_ue4m3_to_f32(b) * sc);
}
