#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v40 Priority 4:
//   Single-Barrier Upper-Triangle Symmetric `sm_120a` Newton-Schulz Kernels (`PrecondQMCMuonHybrid`)
//
//   Computes ONLY upper-triangle tiles (bi, bj) with 0 <= bi <= bj < T = M / TILE:
//     - TILE=64, STAGES=3, K_MULT=1 (24 KB SMEM, 4 CTAs/SM, 0 spills): 415.3 Te FP8 (1.45x LT) / 222.3 Te BF16 (1.54x LT)
//       Optimal when K * num_tri <= 328 (fits 1 full wave at 4 CTAs/SM, e.g., MLP K=2 1024x3072 = 272 CTAs!)
//     - TILE=64, STAGES=2, K_MULT=2 (32 KB SMEM, 3 CTAs/SM, 0 spills): 428.3 Te FP8 (1.55x LT) / 236.9 Te BF16 (1.84x LT)
//       Optimal when K * num_tri > 328 & K_bytes % 128 == 0 (e.g., SQR K=5 1024x1024, QKV K=3 1024x2048!)
//     - TILE=128, STAGES=2, K_MULT=1 (34.8 KB SMEM, 2 CTAs/SM, 0 spills): fallback/explicit override option.
//     - Diagonal CTAs (bi == bj) load X ONCE (50% less SMEM/L2 traffic on diagonal!).
//     - Single `__syncthreads()` per K-tile, ZERO modulo, unbroken a0/a1 prefetch across all k_sub!
//     - 3-in-1 Zero-Extra-SMEM, Zero-Atomic Epilogue:
//         1. Coalesced BF16x2 store to D[bi, bj] (optional + beta * C[bi, bj] for B = c*(A@A^T) + b*A).
//         2. Bank-free reused-SMEM transpose mirror D[bj, bi] = D[bi, bj]^T (0.00e+00 symmetry error!).
//         3. Optional deterministic block-max reduction into d_part_amax[batch * num_tri + tri_id]
//            (0 atomics -> exact 0.00e+00 200-step Graph==Eager, eliminates muon_bf16_amax_part!).

static __device__ __forceinline__ void cp_async_16_symm_final(void* dst, const void* src) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src));
}
static __device__ __forceinline__ void cp_commit_symm_final() {
    asm volatile("cp.async.commit_group;\n");
}
template <int N>
static __device__ __forceinline__ void cp_wait_symm_final() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
static __device__ __forceinline__ void ldmatrix_x4_symm_final(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
static __device__ __forceinline__ void mma_fp8_16832_symm_final(
    float d[4], const uint32_t a[4], const uint32_t b[2])
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
static __device__ __forceinline__ void mma_bf16_16816_symm_final(
    float d[4], const uint32_t a[4], const uint32_t b[2])
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
static __device__ __forceinline__ void decode_upper_tri_final(
    int tri_id, int T, int& bi, int& bj)
{
    const int N_tri = (T * (T + 1)) >> 1;
    const int rem = (N_tri - 1) - tri_id;
    int k = (int)((__fsqrt_rn((float)(8 * rem + 1)) - 1.0f) * 0.5f);
    while ((k + 1) * (k + 2) <= 2 * rem) ++k;
    while (k * (k + 1) > 2 * rem) --k;
    bi = (T - 1) - k;
    bj = (T - 1) - (rem - ((k * (k + 1)) >> 1));
}

// =============================================================================
// Unified Single-Barrier Upper-Triangle Symmetric GEMM:
//   IS_FP8=true : QMMA.16832 (E4M3 -> FP32 accum -> BF16), D = alpha*(*d_scale)^2*(X@X^T) [+ beta*C]
//   IS_FP8=false: HMMA.16816 (BF16 -> FP32 accum -> BF16), D = alpha*(X@X^T) [+ beta*C]
// =============================================================================
template <int TILE, int STAGES, int K_MULT, bool IS_FP8, bool HAS_BETA, bool EMIT_AMAX>
__global__ __launch_bounds__((TILE == 128) ? 256 : 128, (TILE == 128) ? 2 : ((STAGES * K_MULT <= 3) ? 4 : 3))
void symm_xxt_final_kernel(
    const uint8_t* __restrict__ X,       // [K_batch, M, K_bytes] (FP8: K_bytes=K_dim; BF16: K_bytes=2*K_dim)
    const float* __restrict__ d_scale,   // scalar FP32 (IS_FP8 only)
    float alpha, float beta,
    const __nv_bfloat16* __restrict__ C, // optional [K_batch, M, M] symmetric BF16
    __nv_bfloat16* __restrict__ D,       // [K_batch, M, M] symmetric BF16
    float* __restrict__ d_part_amax,     // optional [K_batch * num_tri] FP32
    int M, int K_bytes)
{
    constexpr int N_THR     = (TILE == 128) ? 256 : 128;
    constexpr int N_WARPS   = N_THR >> 5;
    constexpr int WM        = (TILE == 128) ? 4 : 2;
    constexpr int WN        = 4;
    constexpr int ROW_B     = 64 * K_MULT; // 64 or 128 bytes/row
    constexpr int SLOTS16   = ROW_B / 16;  // 4 or 8
    constexpr int SWZ_MASK  = SLOTS16 - 1; // 3 or 7
    constexpr int K_SUBS    = 2 * K_MULT;  // 2 or 4
    constexpr int TR_STRIDE = TILE + 8;

    union alignas(16) SmemUnion {
        struct {
            uint8_t A[STAGES][TILE][ROW_B];
            uint8_t B[STAGES][TILE][ROW_B];
        } ab;
        struct {
            __nv_bfloat16 tr[TILE][TR_STRIDE];
            float am[N_WARPS];
        } epi;
    };
    __shared__ SmemUnion sm;

    const int T       = M / TILE;
    const int num_tri = (T * (T + 1)) >> 1;
    const int tri_id  = (int)blockIdx.x;
    const int batch   = (int)blockIdx.y;
    int bi, bj;
    decode_upper_tri_final(tri_id, T, bi, bj);
    const int m0       = bi * TILE;
    const int n0       = bj * TILE;
    const bool is_diag = (bi == bj);

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wm   = (TILE == 128) ? ((warp >> 2) * 64) : ((warp >> 1) * 32);
    const int wn   = (TILE == 128) ? ((warp & 3) * 32)  : ((warp & 1) * 32);

    const uint8_t* Xb = X + (size_t)batch * (size_t)M * (size_t)K_bytes;
    const int nk = K_bytes / ROW_B;

    float acc[WM][WN][4];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi)
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }

    constexpr int CP_ITERS = (TILE * ROW_B) / (N_THR * 16);
    constexpr int C16_SH   = (K_MULT == 1) ? 2 : 3;
    auto load_stage = [&](int s, int kt) {
        const int kb = kt * ROW_B;
        #pragma unroll
        for (int i = 0; i < CP_ITERS; ++i) {
            const int idx = tid + i * N_THR;
            const int r   = idx >> C16_SH;
            const int c16 = idx & SWZ_MASK;
            const int swz = (c16 ^ (r & SWZ_MASK)) << 4;
            cp_async_16_symm_final(&sm.ab.A[s][r][swz], Xb + (size_t)(m0 + r) * (size_t)K_bytes + (size_t)(kb + (c16 << 4)));
            if (!is_diag) {
                cp_async_16_symm_final(&sm.ab.B[s][r][swz], Xb + (size_t)(n0 + r) * (size_t)K_bytes + (size_t)(kb + (c16 << 4)));
            }
        }
        cp_commit_symm_final();
    };

    // Single-barrier STAGES ring prologue: load 0..STAGES-2, wait until stage 0 is ready!
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) load_stage(s, s);
        else cp_commit_symm_final();
    }
    cp_wait_symm_final<STAGES - 2>();
    __syncthreads();

    const int lr  = lane & 15;
    const int lc  = lane >> 4;
    const int nb0 = wn + lr;
    const int nb1 = wn + 16 + lr;
    const int r0  = wm + lr;

    auto mma_stage = [&](int cur) {
        const uint8_t (*Bs)[ROW_B] = is_diag ? sm.ab.A[cur] : sm.ab.B[cur];
        uint32_t b0[2], b1[2], b2[2], b3[2], a0[4], a1[4];
        ldmatrix_x4_symm_final(a0[0], a0[1], a0[2], a0[3], &sm.ab.A[cur][r0][(lc ^ (r0 & SWZ_MASK)) << 4]);
        #pragma unroll
        for (int ks = 0; ks < K_SUBS; ++ks) {
            const int co = ks << 1;
            ldmatrix_x4_symm_final(b0[0], b1[0], b0[1], b1[1], &Bs[nb0][((co + lc) ^ (nb0 & SWZ_MASK)) << 4]);
            ldmatrix_x4_symm_final(b2[0], b3[0], b2[1], b3[1], &Bs[nb1][((co + lc) ^ (nb1 & SWZ_MASK)) << 4]);
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                uint32_t* ac = (mi & 1) ? a1 : a0;
                uint32_t* an = (mi & 1) ? a0 : a1;
                if (mi + 1 < WM) {
                    const int rnr = wm + (mi + 1) * 16 + lr;
                    ldmatrix_x4_symm_final(an[0], an[1], an[2], an[3], &sm.ab.A[cur][rnr][((co + lc) ^ (rnr & SWZ_MASK)) << 4]);
                } else if (ks + 1 < K_SUBS) {
                    const int co_n = (ks + 1) << 1;
                    ldmatrix_x4_symm_final(an[0], an[1], an[2], an[3], &sm.ab.A[cur][r0][((co_n + lc) ^ (r0 & SWZ_MASK)) << 4]);
                }
                if constexpr (IS_FP8) {
                    mma_fp8_16832_symm_final(acc[mi][0], ac, b0);
                    mma_fp8_16832_symm_final(acc[mi][1], ac, b1);
                    mma_fp8_16832_symm_final(acc[mi][2], ac, b2);
                    mma_fp8_16832_symm_final(acc[mi][3], ac, b3);
                } else {
                    mma_bf16_16816_symm_final(acc[mi][0], ac, b0);
                    mma_bf16_16816_symm_final(acc[mi][1], ac, b1);
                    mma_bf16_16816_symm_final(acc[mi][2], ac, b2);
                    mma_bf16_16816_symm_final(acc[mi][3], ac, b3);
                }
            }
        }
    };

    int cur = 0;
    int ld_s = STAGES - 1;
    for (int kt = 0; kt < nk; ++kt) {
        if constexpr (STAGES >= 3) {
            if (kt + (STAGES - 1) < nk) load_stage(ld_s, kt + (STAGES - 1));
            else cp_commit_symm_final();
            mma_stage(cur);
            cp_wait_symm_final<STAGES - 2>();
            __syncthreads();
            if (++cur == STAGES) cur = 0;
            if (++ld_s == STAGES) ld_s = 0;
        } else {
            const int nxt = cur ^ 1;
            if (kt + 1 < nk) load_stage(nxt, kt + 1);
            else cp_commit_symm_final();
            mma_stage(cur);
            cp_wait_symm_final<0>();
            __syncthreads();
            cur = nxt;
        }
    }
    if constexpr (STAGES >= 3) {
        cp_wait_symm_final<0>();
    }

    const float eff_alpha   = IS_FP8 ? (alpha * (*d_scale) * (*d_scale)) : alpha;
    __nv_bfloat16* Db       = D + (size_t)batch * (size_t)M * (size_t)M;
    const __nv_bfloat16* Cb = HAS_BETA ? (C + (size_t)batch * (size_t)M * (size_t)M) : nullptr;
    __nv_bfloat162 am_bf2   = __float2bfloat162_rn(0.0f);

    // 1. Coalesced upper-triangle store + bank-free SMEM staging (if !is_diag) + BF16 amax
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        const int r0_l = wm + mi * 16 + g;
        const int r1_l = r0_l + 8;
        const int gr0  = m0 + r0_l;
        const int gr1  = m0 + r1_l;
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            const int c0_l = wn + ni * 8 + (t << 1);
            const int gc0  = n0 + c0_l;
            float v0 = acc[mi][ni][0] * eff_alpha, v1 = acc[mi][ni][1] * eff_alpha;
            float v2 = acc[mi][ni][2] * eff_alpha, v3 = acc[mi][ni][3] * eff_alpha;
            if constexpr (HAS_BETA) {
                float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Cb + (size_t)gr0 * (size_t)M + (size_t)gc0));
                float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Cb + (size_t)gr1 * (size_t)M + (size_t)gc0));
                v0 += beta * c0.x; v1 += beta * c0.y;
                v2 += beta * c1.x; v3 += beta * c1.y;
            }
            __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(v0, v1));
            __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(v2, v3));
            *reinterpret_cast<__nv_bfloat162*>(Db + (size_t)gr0 * (size_t)M + (size_t)gc0) = b01;
            *reinterpret_cast<__nv_bfloat162*>(Db + (size_t)gr1 * (size_t)M + (size_t)gc0) = b23;
            if constexpr (EMIT_AMAX) {
                am_bf2 = __hmax2(am_bf2, __hmax2(__habs2(b01), __habs2(b23)));
            }
            if (!is_diag) {
                *reinterpret_cast<__nv_bfloat162*>(&sm.epi.tr[r0_l][c0_l]) = b01;
                *reinterpret_cast<__nv_bfloat162*>(&sm.epi.tr[r1_l][c0_l]) = b23;
            }
        }
    }

    if constexpr (EMIT_AMAX) {
        float2 af = __bfloat1622float2(am_bf2);
        float am_w = warp_max_32(fmaxf(af.x, af.y));
        if (lane == 0) sm.epi.am[warp] = am_w;
    }

    if (!is_diag || EMIT_AMAX) {
        __syncthreads();
    }

    if constexpr (EMIT_AMAX) {
        if (tid < 32) {
            float v = (tid < N_WARPS) ? sm.epi.am[tid] : 0.0f;
            v = warp_max_32(v);
            if (tid == 0) d_part_amax[(size_t)batch * (size_t)num_tri + (size_t)tri_id] = v;
        }
    }

    // 2. Coalesced 16B transposed mirror D[bj, bi] = D[bi, bj]^T (0.00e+00 symmetry error!)
    if (!is_diag) {
        constexpr int VEC_PER_ROW = TILE / 8;
        constexpr int TOT_VECS    = TILE * VEC_PER_ROW;
        #pragma unroll
        for (int idx = tid; idx < TOT_VECS; idx += N_THR) {
            const int j_loc = idx / VEC_PER_ROW;
            const int i_vec = (idx % VEC_PER_ROW) * 8;
            __nv_bfloat16 vals[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) vals[k] = sm.epi.tr[i_vec + k][j_loc];
            *reinterpret_cast<uint4*>(Db + (size_t)(n0 + j_loc) * (size_t)M + (size_t)(m0 + i_vec)) =
                *reinterpret_cast<const uint4*>(vals);
        }
    }
}
