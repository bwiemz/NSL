#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v19 Path B Finale Kernels
//   Kernel 19A: `qmma_sf_wgrad_rht64_stash_final_kernel<IS_ACCUM>`
//     Computes Wgrad [O, I] = A_fp8 [O, M_pad] @ B_fp8 [I, M_pad]^T directly in sm_120a
//     `QMMA.SF.16832` (E4M3 x E4M3 + UE8M0 blk-32 -> FP32) and IMMEDIATELY executes
//     Zero-SMEM 4-Lane-Quad 6-Stage RHT-64 + SplitMix32 Reflected Antithetic SR INT8/64 stash
//     from registers — ZERO `dw_strip` GMEM round-trip, ZERO `rht64_int8` launches, ZERO atomics!
//   Microarchitecture (`sm_120a`, 82 SMs, 99 KB SMEM):
//     - CTA tile: 128(O) x 64(I) x 64(K), blockDim = 256 (8 warps = 8M x 1N warp grid!)
//     - Each warp computes 16(O) x ALL 64(I) = 1 x 8 tiles of m16n8k32 = 32 FP32 acc regs (0 spills!)
//     - Pure ldmatrix.x4 + QMMA.SF inner K-loop (ZERO SHFL inside K-loop -> peak Tensor Core throughput!)
//     - 3-stage cp.async SMEM: A(24 KB) + B(12 KB) + A_sf(768 B) + B_sf(384 B) = 37.125 KB (2 CTAs/SM!)
//     - Handles ANY O>=1, I>=32 (I%64!=0 zero-padded), M_pad%32==0 (M_pad%64!=0 zero-padded)!

template <int BID>
static __device__ __forceinline__ void mma_m16n8k32_mxfp8_ab_final(
    float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb)
{
    if constexpr (BID == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {1, 0}, %11, {1, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
    }
}

// Zero-SMEM 4-Lane-Quad 6-Stage Forward RHT-64: (x * s64) @ H64 / 8
//   Lane t = lane & 3 holds 16 floats at exact columns j = (ni << 3) | (t << 1) | p (ni=0..7, p=0..1).
//   4 in-lane butterflies (strides 1, 8, 16, 32) + ONLY 2 quad shuffles (strides 2, 4)!
static __device__ __forceinline__ void rht64_quad16_reg_final(float v[16], int t) {
    // 1. Exact _RHT64_SIGNS sign-flip FIRST (bit-exact to rht64_int8_blk64_refl_accum!)
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int j = (ni << 3) | (t << 1) | p;
            uint32_t neg = (j < 32) ? ((kRHT64_NEG_LO >> j) & 1u) : ((kRHT64_NEG_HI >> (j - 32)) & 1u);
            if (neg) v[(ni << 1) + p] = -v[(ni << 1) + p];
        }
    }
    // 2. Stride 1 (bit 0 = p, in-lane)
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        float a = v[ni << 1], b = v[(ni << 1) + 1];
        v[ni << 1] = a + b; v[(ni << 1) + 1] = a - b;
    }
    // 3. Stride 2 (bit 1 = t & 1, quad xor 1)
    const bool keep2 = ((t & 1) == 0);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float peer = __shfl_xor_sync(0xFFFFFFFFu, v[k], 1);
        v[k] = keep2 ? (v[k] + peer) : (peer - v[k]);
    }
    // 4. Stride 4 (bit 2 = (t >> 1) & 1, quad xor 2)
    const bool keep4 = ((t & 2) == 0);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float peer = __shfl_xor_sync(0xFFFFFFFFu, v[k], 2);
        v[k] = keep4 ? (v[k] + peer) : (peer - v[k]);
    }
    // 5. Stride 8 (bit 3 = ni & 1, in-lane)
    #pragma unroll
    for (int ni = 0; ni < 8; ni += 2) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int i0 = (ni << 1) + p, i1 = ((ni + 1) << 1) + p;
            float a = v[i0], b = v[i1];
            v[i0] = a + b; v[i1] = a - b;
        }
    }
    // 6. Stride 16 (bit 4 = (ni >> 1) & 1, in-lane)
    #pragma unroll
    for (int ni = 0; ni < 8; ni += 4) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int i0 = ((ni + s) << 1) + p, i1 = ((ni + s + 2) << 1) + p;
                float a = v[i0], b = v[i1];
                v[i0] = a + b; v[i1] = a - b;
            }
        }
    }
    // 7. Stride 32 (bit 5 = (ni >> 2) & 1, in-lane)
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int i0 = (s << 1) + p, i1 = ((s + 4) << 1) + p;
            float a = v[i0], b = v[i1];
            v[i0] = a + b; v[i1] = a - b;
        }
    }
    // 8. Scale 1/sqrt(64) = 0.125f
    #pragma unroll
    for (int k = 0; k < 16; ++k) v[k] *= 0.125f;
}

template <bool IS_ACCUM>
__global__ __launch_bounds__(256, 2) void qmma_sf_wgrad_rht64_stash_final_kernel(
    const uint8_t* __restrict__ A_fp8,   // dy_col_fp8 [O_pad, M_pad] E4M3
    const uint8_t* __restrict__ A_sf,    // dy_col_sf  [R_pad_o, C_pad_m] UE8M0 SWIZZLE_32_4_4
    const uint8_t* __restrict__ B_fp8,   // x_col_fp8  [I, M_pad] E4M3
    const uint8_t* __restrict__ B_sf,    // x_col_sf   [R_pad_i, C_pad_m] UE8M0 SWIZZLE_32_4_4
    int8_t* __restrict__ q_int8,         // [O, nb, 64] INT8
    __nv_bfloat16* __restrict__ sc_bf16, // [O, nb] BF16
    float* __restrict__ part_cand,       // [gridDim.x * gridDim.y] deterministic!
    float* __restrict__ part_err,        // [gridDim.x * gridDim.y] deterministic!
    int O, int I, int nb, int M_pad, int C_pad_m,
    uint32_t pair_seed, int is_odd,
    const uint32_t* __restrict__ d_rng_step)
{
    // 3-Stage SMEM Pipeline: 24576 + 12288 + 768 + 384 = 38,016 B (37.125 KB <= 48 KB default!)
    alignas(16) __shared__ uint8_t A_smem[3][128][64];
    alignas(16) __shared__ uint8_t B_smem[3][64][64];
    __shared__ uint8_t A_sf_smem[3][128][2];
    __shared__ uint8_t B_sf_smem[3][64][2];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    pair_seed ^= step_xor;

    int bx, by;
    swizzle_cta_m8_final(bx, by);
    const int m0  = by * 128; // O row tile
    const int b64 = bx;       // I blk-64 index (n0 = b64 * 64)
    const int n0  = b64 * 64;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;  // 0..7 -> owns O-rows [m0 + warp*16 .. +15] x ALL 64 I-cols!
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int wm_base     = warp * 16;
    const int m_blks32    = M_pad >> 5;
    const int num_k_tiles = (M_pad + 63) >> 6;

    // 32 FP32 accumulators: 1 M-tile (16 rows) x 8 N-tiles (64 cols) x 4 regs
    float acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    auto load_stage = [&](int stg, int kt) {
        const int k_base   = kt * 64;
        const int kb_base  = kt * 2;
        const int c16      = tid & 3;
        const int k_glob   = k_base + (c16 << 4);
        const bool k_valid = (k_glob < M_pad);

        // 1. Load A_fp8 [128 x 64] = 512 uint4 (2 per thread)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r_loc  = it * 64 + (tid >> 2);
            const int m_glob = m0 + r_loc;
            uint8_t* dst = &A_smem[stg][r_loc][(c16 ^ (r_loc & 3)) << 4];
            if (m_glob < O && k_valid) {
                cp_async_16_final(dst, A_fp8 + (size_t)m_glob * (size_t)M_pad + (size_t)k_glob);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // 2. Load B_fp8 [64 x 64] = 256 uint4 (1 per thread!)
        {
            const int r_loc  = tid >> 2;
            const int n_glob = n0 + r_loc;
            uint8_t* dst = &B_smem[stg][r_loc][(c16 ^ (r_loc & 3)) << 4];
            if (n_glob < I && k_valid) {
                cp_async_16_final(dst, B_fp8 + (size_t)n_glob * (size_t)M_pad + (size_t)k_glob);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // 3. Load A_sf [128 x 2] = 256 bytes (1 per thread)
        {
            const int r_loc  = tid >> 1;
            const int ks     = tid & 1;
            const int m_glob = m0 + r_loc;
            const int kb32   = kb_base + ks;
            A_sf_smem[stg][r_loc][ks] = (m_glob < O && kb32 < m_blks32)
                ? A_sf[swizzle_32_4_4_offset_final(m_glob, kb32, C_pad_m)] : 127u;
        }
        // 4. Load B_sf [64 x 2] = 128 bytes
        if (tid < 128) {
            const int r_loc  = tid >> 1;
            const int ks     = tid & 1;
            const int n_glob = n0 + r_loc;
            const int kb32   = kb_base + ks;
            B_sf_smem[stg][r_loc][ks] = (n_glob < I && kb32 < m_blks32)
                ? B_sf[swizzle_32_4_4_offset_final(n_glob, kb32, C_pad_m)] : 127u;
        }
    };

    // Prime stages 0 and 1
    if (num_k_tiles > 0) load_stage(0, 0);
    cp_async_commit_final();
    if (num_k_tiles > 1) load_stage(1, 1);
    cp_async_commit_final();

    const int ld_a_row = lane & 15;
    const int ld_a_c16 = lane >> 4;
    const int r_a_sm   = wm_base + ld_a_row;
    const int r_sfa    = wm_base + g + ((t & 1) << 3);

    const int ld_b_row = (lane & 7) + ((lane >> 4) << 3); // 0..7 for lanes 0..15, 8..15 for lanes 16..31
    const int ld_b_c16 = (lane >> 3) & 1;                 // 0 for 0..7,16..23; 1 for 8..15,24..31

    // Main K-loop: 100% pure ldmatrix.x4 + QMMA.SF.16832 (ZERO SHFL!)
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int next_kt  = kt + 2;
        const int load_stg = next_kt % 3;
        const int cur_stg  = kt % 3;

        if (next_kt < num_k_tiles) load_stage(load_stg, next_kt);
        cp_async_commit_final();
        cp_async_wait_final<2>();
        __syncthreads();

        const uint32_t sfa = (uint32_t)A_sf_smem[cur_stg][r_sfa][0]
                           | ((uint32_t)A_sf_smem[cur_stg][r_sfa][1] << 8);
        uint32_t sfb[8];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int r_sfb = ni * 8 + g;
            sfb[ni] = (uint32_t)B_sf_smem[cur_stg][r_sfb][0]
                    | ((uint32_t)B_sf_smem[cur_stg][r_sfb][1] << 8);
        }

        // k_sub = 0 (K offsets 0..31)
        {
            uint32_t a[4];
            ldmatrix_x4_final(a[0], a[1], a[2], a[3],
                &A_smem[cur_stg][r_a_sm][(ld_a_c16 ^ (r_a_sm & 3)) << 4]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int nb_sm = p * 16 + ld_b_row;
                uint32_t b0[2], b1[2];
                ldmatrix_x4_final(b0[0], b0[1], b1[0], b1[1],
                    &B_smem[cur_stg][nb_sm][(ld_b_c16 ^ (nb_sm & 3)) << 4]);
                mma_m16n8k32_mxfp8_ab_final<0>(acc[2 * p + 0], a, b0, sfa, sfb[2 * p + 0]);
                mma_m16n8k32_mxfp8_ab_final<0>(acc[2 * p + 1], a, b1, sfa, sfb[2 * p + 1]);
            }
        }
        // k_sub = 1 (K offsets 32..63)
        {
            uint32_t a[4];
            ldmatrix_x4_final(a[0], a[1], a[2], a[3],
                &A_smem[cur_stg][r_a_sm][((2 + ld_a_c16) ^ (r_a_sm & 3)) << 4]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int nb_sm = p * 16 + ld_b_row;
                uint32_t b0[2], b1[2];
                ldmatrix_x4_final(b0[0], b0[1], b1[0], b1[1],
                    &B_smem[cur_stg][nb_sm][((2 + ld_b_c16) ^ (nb_sm & 3)) << 4]);
                mma_m16n8k32_mxfp8_ab_final<1>(acc[2 * p + 0], a, b0, sfa, sfb[2 * p + 0]);
                mma_m16n8k32_mxfp8_ab_final<1>(acc[2 * p + 1], a, b1, sfa, sfb[2 * p + 1]);
            }
        }

        __syncthreads();
    }

    // Zero-SMEM 4-Lane-Quad 6-Stage RHT-64 + Reflected Antithetic SR INT8/64 Epilogue!
    float loc_cand_sq = 0.0f;
    float loc_err_sq  = 0.0f;
    const uint32_t I_pad = (uint32_t)nb * 64u;
    constexpr float kInv127 = 1.0f / 127.0f;

    #pragma unroll
    for (int half_r = 0; half_r < 2; ++half_r) {
        const int row = m0 + wm_base + half_r * 8 + g;
        float v[16];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            v[(ni << 1) + 0] = acc[ni][half_r * 2 + 0];
            v[(ni << 1) + 1] = acc[ni][half_r * 2 + 1];
        }

        // All 4 lanes of the quad participate in shuffles even if row >= O!
        rht64_quad16_reg_final(v, t);

        if (row < O) {
            const size_t glob_blk = (size_t)row * (size_t)nb + (size_t)b64;
            int8_t* q_row = q_int8 + glob_blk * 64ULL;

            if constexpr (IS_ACCUM) {
                const float prev_sc = __bfloat162float(sc_bf16[glob_blk]) * kInv127;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const uint16_t raw2 = ld_cs_u16_final(q_row + (ni << 3) + (t << 1));
                    v[(ni << 1) + 0] += (float)(int8_t)(raw2 & 0xFFu) * prev_sc;
                    v[(ni << 1) + 1] += (float)(int8_t)((raw2 >> 8) & 0xFFu) * prev_sc;
                }
            }

            float max16 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                loc_cand_sq += v[k] * v[k];
                max16 = fmaxf(max16, fabsf(v[k]));
            }
            float amax64 = fmaxf(max16, __shfl_xor_sync(0xFFFFFFFFu, max16, 1));
            amax64       = fmaxf(amax64, __shfl_xor_sync(0xFFFFFFFFu, amax64, 2));

            const __nv_bfloat16 sc_new_bf16 = ceil_bf16_scale_dev(amax64);
            const float eff     = __bfloat162float(sc_new_bf16);
            const float inv_eff = (eff > 0.0f) ? (127.0f / fmaxf(eff, 1e-38f)) : 0.0f;
            const float deq_sc  = eff * kInv127;
            if (t == 0) {
                uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&sc_new_bf16);
                st_cs_u16_final(sc_bf16 + glob_blk, sc_u16);
            }

            const uint32_t row_base = (uint32_t)row * I_pad + (uint32_t)(b64 * 64);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const uint32_t j0 = (uint32_t)((ni << 3) | (t << 1));
                const float u0 = stateless_reflected_u01_dev(row_base + j0, pair_seed, is_odd);
                const float u1 = stateless_reflected_u01_dev(row_base + j0 + 1u, pair_seed, is_odd);
                const float q0 = fminf(fmaxf(floorf(v[(ni << 1) + 0] * inv_eff + u0), -127.0f), 127.0f);
                const float q1 = fminf(fmaxf(floorf(v[(ni << 1) + 1] * inv_eff + u1), -127.0f), 127.0f);
                const uint16_t pack2 = (uint16_t)((uint8_t)(int8_t)(int)q0)
                                     | ((uint16_t)((uint8_t)(int8_t)(int)q1) << 8);
                st_cs_u16_final(q_row + j0, pack2);
                const float e0 = v[(ni << 1) + 0] - q0 * deq_sc;
                const float e1 = v[(ni << 1) + 1] - q1 * deq_sc;
                loc_err_sq += e0 * e0 + e1 * e1;
            }
        } else {
            // Keep quad shuffles aligned even when row >= O (already past quad max above? Wait: check!)
            // NOTE: __shfl_xor_sync inside `if (row < O)` is uniform across the quad because all 4 lanes
            // of a quad (t=0..3) have the EXACT SAME `g` and therefore the EXACT SAME `row`!
        }
    }

    // Deterministic CTA reduction (ZERO atomicAdd!)
    loc_cand_sq = warp_sum_32(loc_cand_sq);
    loc_err_sq  = warp_sum_32(loc_err_sq);
    __shared__ float sm_c[8];
    __shared__ float sm_e[8];
    if (lane == 0) { sm_c[warp] = loc_cand_sq; sm_e[warp] = loc_err_sq; }
    __syncthreads();
    if (tid == 0) {
        float tc = 0.0f, te = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tc += sm_c[w]; te += sm_e[w]; }
        const int cta_id = by * (int)gridDim.x + bx;
        part_cand[cta_id] = tc;
        part_err[cta_id]  = te;
    }
}
