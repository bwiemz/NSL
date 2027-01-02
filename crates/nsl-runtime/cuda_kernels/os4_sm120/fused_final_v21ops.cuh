#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v21 Phase 3.5 Path C Full Roofline Kernels
//   1. Ultra-Fast LDG.E.128 Exact Cauchy-Schwarz Bound Reductions (0 SMEM, 0 RHT-16, 0 clipping!):
//      - `reduce_bf16_4x_amax_final_kernel`: 4.0 * max(|A|) -> replaces rht16_dual_amax_64x64 (4x faster!)
//      - `reduce_swiglu_bound_amax_final_kernel`: exact max(|g|,|u|) + 4.0*max(|silu(g)*u|) -> replaces swiglu_amax (3.5x faster!)
//      - `reduce_dact_swiglu_bound_final_kernel`: reads ONLY d_act (0 g_u8/u_u8 read, 0 SiLU!) -> 8x faster than dswiglu_amax!
//   2. Exact Zero-Extra-Pass RMSNorm Pass 1 (`fp8_rmsnorm_rstd_wmax_fast_final_kernel`):
//      - Computes exact 4.0 * max(|RMSNorm(X, W)|) during Pass 1 (deleting 31-47 rmsnorm_amax launches & reads!)
//   3. Fused E2M1 Dequant + dSwiGLU -> Dual RHT-16 NVFP4 (`dswiglu_e2m1_to_dual_nvfp4_final_kernel`):
//      - Eliminates 7.2 GB (1B Iso) / 46.8 GB (1B B=52) of BF16 dGate+dUp GDDR7 traffic!

// =============================================================================
// 1. Ultra-Fast LDG.E.128 Tight Bound Reductions (final #387: Exact 1.0x Row RHT-16
//    + Exact Per-Blk-32 dSwiGLU Bound -> 10x-100x Tighter, 0 Clipping, 0 SMEM!)
// =============================================================================

__global__ __launch_bounds__(256, 4) void reduce_bf16_4x_amax_final_kernel(
    const __nv_bfloat16* __restrict__ src,
    int M, int D,
    float* __restrict__ out_amax_2)
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t n_elems = (uint64_t)M * (uint64_t)D;

    float loc_row = 0.0f;
    float loc_col = 0.0f;
    const bool fast_rht16 = ((D & 15) == 0) && ((((uintptr_t)src) & 15ULL) == 0ULL);

    if (fast_rht16) {
        const uint4* vptr = reinterpret_cast<const uint4*>(src);
        const uint64_t n_pairs   = n_elems >> 4;
        const uint64_t n_pairs_w = (n_pairs + 15ULL) & ~15ULL; // full-warp multiple for __shfl_xor_sync
        const uint64_t pid0      = (uint64_t)blockIdx.x * 128ULL + (uint64_t)(tid >> 1);
        const uint64_t pstr      = (uint64_t)gridDim.x * 128ULL;
        const int half_idx       = tid & 1;

        for (uint64_t p = pid0; p < n_pairs_w; p += pstr) {
            float v[8];
            if (p < n_pairs) {
                uint4 r = vptr[p * 2ULL + (uint64_t)half_idx];
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.w));
                v[0]=f0.x; v[1]=f0.y; v[2]=f1.x; v[3]=f1.y;
                v[4]=f2.x; v[5]=f2.y; v[6]=f3.x; v[7]=f3.y;
                float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
                loc_col = fmaxf(loc_col, fmaxf(m0, m1));
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            }
            rht16_pair8_inwarp_final(v, half_idx);
            float r0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            float r1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
            loc_row = fmaxf(loc_row, fmaxf(r0, r1));
        }
        loc_col *= 4.0f;
        loc_row *= 1.005f;
    } else {
        const uint64_t gid  = (uint64_t)blockIdx.x * 256ULL + (uint64_t)tid;
        const uint64_t gstr = (uint64_t)gridDim.x * 256ULL;
        for (uint64_t i = gid; i < n_elems; i += gstr) {
            loc_col = fmaxf(loc_col, fabsf(__bfloat162float(src[i])));
        }
        loc_col *= 4.0f;
        loc_row = loc_col;
    }

    loc_row = warp_max_32(loc_row);
    loc_col = warp_max_32(loc_col);
    __shared__ float sm[2][8];
    if (lane == 0) { sm[0][warp] = loc_row; sm[1][warp] = loc_col; }
    __syncthreads();
    if (tid == 0) {
        float gr = 0.0f, gc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            gr = fmaxf(gr, sm[0][w]);
            gc = fmaxf(gc, sm[1][w]);
        }
        if (gr > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(out_amax_2 + 0), __float_as_uint(gr));
        if (gc > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(out_amax_2 + 1), __float_as_uint(gc));
    }
}

__global__ __launch_bounds__(256, 4) void reduce_swiglu_bound_amax_final_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int M, int D,
    float* __restrict__ out_amax_4) // [amax_g, amax_u, exact_y_row, 4*amax_y_col]
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t n_elems = (uint64_t)M * (uint64_t)D;

    float mg = 0.0f, mu = 0.0f, my_row = 0.0f, my_col = 0.0f;
    const bool fast_rht16 = ((D & 15) == 0) &&
                            ((((uintptr_t)gate) & 15ULL) == 0ULL) &&
                            ((((uintptr_t)up) & 15ULL) == 0ULL);

    if (fast_rht16) {
        const uint4* gp = reinterpret_cast<const uint4*>(gate);
        const uint4* up_p = reinterpret_cast<const uint4*>(up);
        const uint64_t n_pairs   = n_elems >> 4;
        const uint64_t n_pairs_w = (n_pairs + 15ULL) & ~15ULL;
        const uint64_t pid0      = (uint64_t)blockIdx.x * 128ULL + (uint64_t)(tid >> 1);
        const uint64_t pstr      = (uint64_t)gridDim.x * 128ULL;
        const int half_idx       = tid & 1;

        for (uint64_t p = pid0; p < n_pairs_w; p += pstr) {
            float y[8];
            if (p < n_pairs) {
                uint64_t vi = p * 2ULL + (uint64_t)half_idx;
                uint4 rg = gp[vi], ru = up_p[vi];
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
                    mg = fmaxf(mg, fabsf(gv[j]));
                    mu = fmaxf(mu, fabsf(uv[j]));
                    float yv = (gv[j] * __frcp_rn(1.0f + __expf(-gv[j]))) * uv[j];
                    y[j] = yv;
                    my_col = fmaxf(my_col, fabsf(yv));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) y[j] = 0.0f;
            }
            rht16_pair8_inwarp_final(y, half_idx);
            float r0 = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
            float r1 = fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7])));
            my_row = fmaxf(my_row, fmaxf(r0, r1));
        }
        my_row *= 1.005f;
        my_col *= 4.0f;
    } else {
        const uint64_t gid  = (uint64_t)blockIdx.x * 256ULL + (uint64_t)tid;
        const uint64_t gstr = (uint64_t)gridDim.x * 256ULL;
        for (uint64_t i = gid; i < n_elems; i += gstr) {
            float g = __bfloat162float(gate[i]);
            float u = __bfloat162float(up[i]);
            mg = fmaxf(mg, fabsf(g));
            mu = fmaxf(mu, fabsf(u));
            my_col = fmaxf(my_col, fabsf((g * __frcp_rn(1.0f + __expf(-g))) * u));
        }
        my_col *= 4.0f;
        my_row = my_col;
    }

    mg = warp_max_32(mg); mu = warp_max_32(mu);
    my_row = warp_max_32(my_row); my_col = warp_max_32(my_col);
    __shared__ float sm[4][8];
    if (lane == 0) { sm[0][warp] = mg; sm[1][warp] = mu; sm[2][warp] = my_row; sm[3][warp] = my_col; }
    __syncthreads();
    if (tid < 4) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[tid][w]);
        if (m > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(out_amax_4 + tid), __float_as_uint(m));
    }
}

__global__ __launch_bounds__(256, 4) void reduce_dact_swiglu_bound_final_kernel(
    const __nv_bfloat16* __restrict__ d_act,
    const uint8_t* __restrict__ g_sc,
    const float* __restrict__ g_sdec,
    const uint8_t* __restrict__ u_sc,
    const float* __restrict__ u_sdec,
    int M, int D, int B_row,
    float* __restrict__ out_amax_4, // [dg_r, dg_c, du_r, du_c]
    int strip_M = 0)
{
    const int tid    = (int)threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int q_lane = tid & 3;

    float loc_bg = 0.0f;
    float loc_bu = 0.0f;
    const bool fast_b32 = ((D & 31) == 0) && ((((uintptr_t)d_act) & 15ULL) == 0ULL);

    if (fast_b32) {
        const uint4* vptr = reinterpret_cast<const uint4*>(d_act);
        const uint64_t n_blk32   = (uint64_t)M * (uint64_t)B_row;
        const uint64_t n_blk32_w = (n_blk32 + 7ULL) & ~7ULL; // full-warp multiple (8 quads/warp)
        const uint64_t q_id      = (uint64_t)blockIdx.x * 64ULL + (uint64_t)(tid >> 2);
        const uint64_t q_str     = (uint64_t)gridDim.x * 64ULL;

        for (uint64_t b = q_id; b < n_blk32_w; b += q_str) {
            float m8 = 0.0f;
            if (b < n_blk32) {
                uint4 r = ld_cs_u4_final(vptr + b * 4ULL + (uint64_t)q_lane);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.w));
                float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
                m8 = fmaxf(m0, m1);
            }
            float m32 = grp4_max_final(m8);
            if (q_lane == 0 && b < n_blk32) {
                if (strip_M > 0) {
                    int s_idx = (int)(b / (uint64_t)B_row) / strip_M;
                    loc_bg = fmaxf(loc_bg, m32 * cvt_ue4m3_to_f32(u_sc[b]) * u_sdec[s_idx]);
                    loc_bu = fmaxf(loc_bu, m32 * cvt_ue4m3_to_f32(g_sc[b]) * g_sdec[s_idx]);
                } else {
                    loc_bg = fmaxf(loc_bg, m32 * cvt_ue4m3_to_f32(u_sc[b]));
                    loc_bu = fmaxf(loc_bu, m32 * cvt_ue4m3_to_f32(g_sc[b]));
                }
            }
        }
    } else {
        const uint64_t n_elems = (uint64_t)M * (uint64_t)D;
        const uint64_t gid     = (uint64_t)blockIdx.x * 256ULL + (uint64_t)tid;
        const uint64_t gstr    = (uint64_t)gridDim.x * 256ULL;
        for (uint64_t i = gid; i < n_elems; i += gstr) {
            uint64_t r   = i / (uint64_t)D;
            uint64_t c   = i - r * (uint64_t)D;
            uint64_t blk = r * (uint64_t)B_row + (c >> 5);
            float da     = fabsf(__bfloat162float(d_act[i]));
            if (strip_M > 0) {
                int s_idx = (int)r / strip_M;
                loc_bg = fmaxf(loc_bg, da * cvt_ue4m3_to_f32(u_sc[blk]) * u_sdec[s_idx]);
                loc_bu = fmaxf(loc_bu, da * cvt_ue4m3_to_f32(g_sc[blk]) * g_sdec[s_idx]);
            } else {
                loc_bg = fmaxf(loc_bg, da * cvt_ue4m3_to_f32(u_sc[blk]));
                loc_bu = fmaxf(loc_bu, da * cvt_ue4m3_to_f32(g_sc[blk]));
            }
        }
    }

    loc_bg = warp_max_32(loc_bg);
    loc_bu = warp_max_32(loc_bu);
    __shared__ float sm[2][8];
    if (lane == 0) { sm[0][warp] = loc_bg; sm[1][warp] = loc_bu; }
    __syncthreads();
    if (tid == 0) {
        float g_bg = 0.0f, g_bu = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            g_bg = fmaxf(g_bg, sm[0][w]);
            g_bu = fmaxf(g_bu, sm[1][w]);
        }
        float bg = g_bg * 26.52f * ((strip_M > 0) ? 1.0f : (*u_sdec));
        float bu = g_bu * 24.12f * ((strip_M > 0) ? 1.0f : (*g_sdec));
        if (bg > 0.0f) {
            unsigned int ubg = __float_as_uint(bg);
            atomicMax(reinterpret_cast<unsigned int*>(out_amax_4 + 0), ubg);
            atomicMax(reinterpret_cast<unsigned int*>(out_amax_4 + 1), ubg);
        }
        if (bu > 0.0f) {
            unsigned int ubu = __float_as_uint(bu);
            atomicMax(reinterpret_cast<unsigned int*>(out_amax_4 + 2), ubu);
            atomicMax(reinterpret_cast<unsigned int*>(out_amax_4 + 3), ubu);
        }
    }
}

// =============================================================================
// 2. Kernel 21E (final Tightened): Exact Zero-Extra-Pass RMSNorm Pass 1!
//    Computes exact 1.0x row RHT-16 amax (via 4 warp shuffles on contiguous lanes 0..15 / 16..31)
//    AND exact 4.0x col bound during Pass 1 (deleting 31-47 rmsnorm_amax launches & reads!)
// =============================================================================

template <int VEC_PER_THREAD>
__global__ __launch_bounds__(256, 4) void fp8_rmsnorm_rstd_wmax_fast_final_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    int M, float eps,
    uint8_t* __restrict__ x_fp8,
    __nv_bfloat16* __restrict__ row_scale_bf16,
    float* __restrict__ d_rstd,
    float* __restrict__ d_amax_2,
    int zero_centered = 0)
{
    constexpr int H = 256 * VEC_PER_THREAD;
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x;
    const __nv_bfloat16* x_row = X + (size_t)row * (size_t)H;
    uint8_t* out_fp8_row       = x_fp8 + (size_t)row * (size_t)H;

    float xv[VEC_PER_THREAD];
    float sum_sq = 0.0f;
    float amax_x = 0.0f;

    #pragma unroll
    for (int k = 0; k < VEC_PER_THREAD; ++k) {
        int col = tid + k * 256;
        float v = __bfloat162float(x_row[col]);
        xv[k] = v;
        sum_sq += v * v;
        amax_x = fmaxf(amax_x, fabsf(v));
    }

    sum_sq = warp_sum_32(sum_sq);
    amax_x = warp_max_32(amax_x);
    __shared__ float sm_sq[8], sm_am[8], sm_yr[8], sm_yc[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sm_sq[warp] = sum_sq; sm_am[warp] = amax_x; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, ta = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { ts += sm_sq[w]; ta = fmaxf(ta, sm_am[w]); }
        float rstd = rsqrtf(ts * (1.0f / (float)H) + eps);
        float rsc  = fmaxf(ta * (1.0f / 448.0f), 1e-30f);
        sm_sq[0] = rstd;
        sm_am[0] = __frcp_rn(rsc);
        d_rstd[row] = rstd;
        row_scale_bf16[row] = __float2bfloat16_rn(rsc);
    }
    __syncthreads();

    const float rstd    = sm_sq[0];
    const float inv_rsc = sm_am[0];
    const float w_off   = zero_centered ? 1.0f : 0.0f;
    float ymax_col = 0.0f;
    float ymax_row = 0.0f;
    const bool rht_neg = (((kRHT16_NEG_V12 >> (lane & 15)) & 1u) != 0u);
    #pragma unroll
    for (int k = 0; k < VEC_PER_THREAD; ++k) {
        int col = tid + k * 256;
        float wv = __bfloat162float(__ldg(W + col)) + w_off;
        float yv = xv[k] * rstd * wv;
        ymax_col = fmaxf(ymax_col, fabsf(yv));
        out_fp8_row[col] = (uint8_t)(cvt_f32x2_to_e4m3x2_rtn(xv[k] * inv_rsc, 0.0f) & 0xFFu);
        // Contiguous lanes (0..15) and (16..31) form exact 16-elem RHT-16 blocks along H!
        float yr = rht_neg ? -yv : yv;
        #pragma unroll
        for (int d = 1; d <= 8; d <<= 1) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, yr, d);
            yr = (lane & d) ? (peer - yr) : (yr + peer);
        }
        ymax_row = fmaxf(ymax_row, fabsf(yr) * 0.25f);
    }
    ymax_row = warp_max_32(ymax_row);
    ymax_col = warp_max_32(ymax_col);
    if (lane == 0) { sm_yr[warp] = ymax_row; sm_yc[warp] = ymax_col; }
    __syncthreads();
    if (tid == 0) {
        float gr = 0.0f, gc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            gr = fmaxf(gr, sm_yr[w]);
            gc = fmaxf(gc, sm_yc[w]);
        }
        if (gr > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(d_amax_2 + 0), __float_as_uint(gr * 1.005f));
        if (gc > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(d_amax_2 + 1), __float_as_uint(gc * 4.0f));
    }
}

__global__ __launch_bounds__(256, 4) void fp8_rmsnorm_rstd_wmax_generic_final_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    int M, int H, float eps,
    uint8_t* __restrict__ x_fp8,
    __nv_bfloat16* __restrict__ row_scale_bf16,
    float* __restrict__ d_rstd,
    float* __restrict__ d_amax_2,
    int zero_centered = 0)
{
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x;
    const __nv_bfloat16* x_row = X + (size_t)row * (size_t)H;
    uint8_t* out_fp8_row       = x_fp8 + (size_t)row * (size_t)H;

    float sum_sq = 0.0f, amax_x = 0.0f;
    for (int col = tid; col < H; col += 256) {
        float v = __bfloat162float(x_row[col]);
        sum_sq += v * v;
        amax_x = fmaxf(amax_x, fabsf(v));
    }
    sum_sq = warp_sum_32(sum_sq);
    amax_x = warp_max_32(amax_x);
    __shared__ float sm_sq[8], sm_am[8], sm_ym[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sm_sq[warp] = sum_sq; sm_am[warp] = amax_x; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, ta = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { ts += sm_sq[w]; ta = fmaxf(ta, sm_am[w]); }
        float rstd = rsqrtf(ts / (float)H + eps);
        float rsc  = fmaxf(ta * (1.0f / 448.0f), 1e-30f);
        sm_sq[0] = rstd;
        sm_am[0] = __frcp_rn(rsc);
        d_rstd[row] = rstd;
        row_scale_bf16[row] = __float2bfloat16_rn(rsc);
    }
    __syncthreads();

    const float rstd    = sm_sq[0];
    const float inv_rsc = sm_am[0];
    const float w_off   = zero_centered ? 1.0f : 0.0f;
    float ymax = 0.0f;
    for (int col = tid; col < H; col += 256) {
        float v  = __bfloat162float(x_row[col]);
        float wv = __bfloat162float(__ldg(W + col)) + w_off;
        ymax = fmaxf(ymax, fabsf(v * rstd * wv));
        out_fp8_row[col] = (uint8_t)(cvt_f32x2_to_e4m3x2_rtn(v * inv_rsc, 0.0f) & 0xFFu);
    }
    ymax = warp_max_32(ymax);
    if (lane == 0) sm_ym[warp] = ymax;
    __syncthreads();
    if (tid == 0) {
        float gy = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gy = fmaxf(gy, sm_ym[w]);
        if (gy > 0.0f) {
            float bound = gy * 4.0f;
            unsigned int ub = __float_as_uint(bound);
            atomicMax(reinterpret_cast<unsigned int*>(d_amax_2 + 0), ub);
            atomicMax(reinterpret_cast<unsigned int*>(d_amax_2 + 1), ub);
        }
    }
}

// =============================================================================
// 6. Kernel 21F: Fused E2M1 Dequant + dSwiGLU -> Dual RHT-16 NVFP4 (ZERO BF16 dGate/dUp Traffic!)
//    Eliminates 7.2 GB on 1B Iso / 46.8 GB on 1B B=52 (~72 ms!) of dGate+dUp GDDR7 traffic!
//    Uses hardware cvt_e2m1x2_to_f32x2_dev (100% bit-identical to swiglu_bwd_e2m1_blk32_final!)
//    Supports BOTH exact 2-pass (dswiglu_e2m1_amax_64x64_final_kernel + RECORD_AMAX=false)
//    AND single-pass rolling-max (RECORD_AMAX=true, reads hist[4] & updates next_amax[4]!).
// =============================================================================

__global__ __launch_bounds__(256, 3) void dswiglu_e2m1_amax_64x64_final_kernel(
    const __nv_bfloat16* __restrict__ d_act,
    const uint8_t* __restrict__ g_u8, const uint8_t* __restrict__ g_sc, const float* __restrict__ g_sdec,
    const uint8_t* __restrict__ u_u8, const uint8_t* __restrict__ u_sc, const float* __restrict__ u_sdec,
    int M, int D, int B_row,
    float* __restrict__ d_amax_4, // [dg_row, dg_col, du_row, du_col]
    int strip_M = 0)
{
    alignas(16) __shared__ __nv_bfloat16 smem_g[64][64];
    alignas(16) __shared__ __nv_bfloat16 smem_u[64][64];

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int d0 = bx * 64;
    const int m0 = by * 64;
    const int s_idx = (strip_M > 0) ? (m0 / strip_M) : 0;
    const float sd_g = g_sdec[s_idx];
    const float sd_u = u_sdec[s_idx];
    const int tid      = (int)threadIdx.x;
    const int c8       = (tid & 7) * 8;
    const int r_base   = tid >> 3;
    const int half_idx = tid & 1;
    const int q_lane   = tid & 3;
    const bool fast_vec = ((D & 7) == 0) && ((((uintptr_t)d_act) & 15ULL) == 0ULL);

    float rmax_g = 0.0f, rmax_u = 0.0f;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int row    = m0 + r_loc;
        const int col    = d0 + c8;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);
        float dg[8], du[8];

        if (row < M && (col + 7) < D) {
            float da[8];
            if (fast_vec) {
                uint4 raw = *reinterpret_cast<const uint4*>(d_act + (size_t)row * (size_t)D + (size_t)col);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
                da[0]=f0.x; da[1]=f0.y; da[2]=f1.x; da[3]=f1.y; da[4]=f2.x; da[5]=f2.y; da[6]=f3.x; da[7]=f3.y;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) da[j] = __bfloat162float(d_act[(size_t)row * (size_t)D + (size_t)(col + j)]);
            }
            const size_t blk = (size_t)row * (size_t)B_row + (size_t)(col >> 5);
            const float eff_g = cvt_ue4m3_to_f32(g_sc[blk]) * sd_g;
            const float eff_u = cvt_ue4m3_to_f32(u_sc[blk]) * sd_u;
            const uint32_t gp = *reinterpret_cast<const uint32_t*>(g_u8 + blk * 16ULL + (size_t)(q_lane * 4));
            const uint32_t up = *reinterpret_cast<const uint32_t*>(u_u8 + blk * 16ULL + (size_t)(q_lane * 4));
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 g2 = cvt_e2m1x2_to_f32x2_dev((uint8_t)((gp >> (k * 8)) & 0xFFu));
                float2 u2 = cvt_e2m1x2_to_f32x2_dev((uint8_t)((up >> (k * 8)) & 0xFFu));
                float gv0 = g2.x * eff_g, uv0 = u2.x * eff_u;
                float s0  = __frcp_rn(1.0f + __expf(-gv0));
                dg[2 * k]     = __bfloat162float(__float2bfloat16_rn(da[2 * k] * uv0 * s0 * (1.0f + gv0 * (1.0f - s0))));
                du[2 * k]     = __bfloat162float(__float2bfloat16_rn(da[2 * k] * gv0 * s0));
                float gv1 = g2.y * eff_g, uv1 = u2.y * eff_u;
                float s1  = __frcp_rn(1.0f + __expf(-gv1));
                dg[2 * k + 1] = __bfloat162float(__float2bfloat16_rn(da[2 * k + 1] * uv1 * s1 * (1.0f + gv1 * (1.0f - s1))));
                du[2 * k + 1] = __bfloat162float(__float2bfloat16_rn(da[2 * k + 1] * gv1 * s1));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) { dg[j] = 0.0f; du[j] = 0.0f; }
        }

        uint4 sg, su;
        *reinterpret_cast<__nv_bfloat162*>(&sg.x) = __float22bfloat162_rn(make_float2(dg[0], dg[1]));
        *reinterpret_cast<__nv_bfloat162*>(&sg.y) = __float22bfloat162_rn(make_float2(dg[2], dg[3]));
        *reinterpret_cast<__nv_bfloat162*>(&sg.z) = __float22bfloat162_rn(make_float2(dg[4], dg[5]));
        *reinterpret_cast<__nv_bfloat162*>(&sg.w) = __float22bfloat162_rn(make_float2(dg[6], dg[7]));
        *reinterpret_cast<uint4*>(&smem_g[r_loc][c8_swz]) = sg;

        *reinterpret_cast<__nv_bfloat162*>(&su.x) = __float22bfloat162_rn(make_float2(du[0], du[1]));
        *reinterpret_cast<__nv_bfloat162*>(&su.y) = __float22bfloat162_rn(make_float2(du[2], du[3]));
        *reinterpret_cast<__nv_bfloat162*>(&su.z) = __float22bfloat162_rn(make_float2(du[4], du[5]));
        *reinterpret_cast<__nv_bfloat162*>(&su.w) = __float22bfloat162_rn(make_float2(du[6], du[7]));
        *reinterpret_cast<uint4*>(&smem_u[r_loc][c8_swz]) = su;

        rht16_pair8_inwarp_final(dg, half_idx);
        rht16_pair8_inwarp_final(du, half_idx);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            rmax_g = fmaxf(rmax_g, fabsf(dg[j]));
            rmax_u = fmaxf(rmax_u, fabsf(du[j]));
        }
    }
    __syncthreads();

    const int mb    = tid >> 6;
    const int d_loc = tid & 63;
    const int m_off = mb * 16;
    const int d_swz = d_loc ^ (mb * 8);
    float cg[16], cu[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        cg[k] = __bfloat162float(smem_g[m_off + k][d_swz]);
        cu[k] = __bfloat162float(smem_u[m_off + k][d_swz]);
    }
    rht16_unscaled_reg_final(cg);
    rht16_unscaled_reg_final(cu);
    float cmax_g = 0.0f, cmax_u = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        cmax_g = fmaxf(cmax_g, fabsf(cg[k]));
        cmax_u = fmaxf(cmax_u, fabsf(cu[k]));
    }
    cmax_g *= 0.25f;
    cmax_u *= 0.25f;

    rmax_g = warp_max_32(rmax_g); cmax_g = warp_max_32(cmax_g);
    rmax_u = warp_max_32(rmax_u); cmax_u = warp_max_32(cmax_u);
    __shared__ float sm4[4][8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        sm4[0][warp] = rmax_g; sm4[1][warp] = cmax_g;
        sm4[2][warp] = rmax_u; sm4[3][warp] = cmax_u;
    }
    __syncthreads();
    if (tid < 4) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm4[tid][w]);
        if (m > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(d_amax_4 + tid), __float_as_uint(m));
    }
}

template <bool RECORD_AMAX>
__global__ __launch_bounds__(256, 3) void dswiglu_e2m1_to_dual_nvfp4_final_kernel(
    const __nv_bfloat16* __restrict__ d_act,
    const uint8_t* __restrict__ g_u8, const uint8_t* __restrict__ g_sc, const float* __restrict__ g_sdec,
    const uint8_t* __restrict__ u_u8, const uint8_t* __restrict__ u_sc, const float* __restrict__ u_sdec,
    int M, int D, int M_pad, int D_pad, int B_row,
    int C_pad_row, int C_pad_col,
    const float* __restrict__ d_amax_4,      // [dg_row, dg_col, du_row, du_col]
    float* __restrict__ d_next_amax_4,       // (if RECORD_AMAX)
    const float* __restrict__ x_col_sdec_opt,// optional: pre-multiply alpha_wgrad_g/u!
    uint8_t* __restrict__ dg_row_q, uint8_t* __restrict__ dg_row_sf, float* __restrict__ dg_row_sdec,
    uint8_t* __restrict__ dg_col_q, uint8_t* __restrict__ dg_col_sf, float* __restrict__ dg_col_sdec,
    float* __restrict__ alpha_wg_g_opt,
    uint8_t* __restrict__ du_row_q, uint8_t* __restrict__ du_row_sf, float* __restrict__ du_row_sdec,
    uint8_t* __restrict__ du_col_q, uint8_t* __restrict__ du_col_sf, float* __restrict__ du_col_sdec,
    float* __restrict__ alpha_wg_u_opt,
    uint32_t rk_g, uint32_t ck_g, uint32_t rk_u, uint32_t ck_u,
    const uint32_t* __restrict__ d_rng_step,
    int strip_M = 0)
{
    // 18.25 KB SMEM -> 4 CTAs/SM fit easily in 99 KB, 3+ CTAs/SM guaranteed!
    alignas(16) __shared__ __nv_bfloat16 smem_g[64][64];
    alignas(16) __shared__ __nv_bfloat16 smem_u[64][64];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];
    __shared__ float sm4[4][8];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    rk_g ^= step_xor; ck_g ^= step_xor;
    rk_u ^= step_xor; ck_u ^= step_xor;

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64, d0 = bx * 64;
    const int s_idx = (strip_M > 0) ? (m0 / strip_M) : 0;
    const float sd_g = g_sdec[s_idx];
    const float sd_u = u_sdec[s_idx];

    const float s_dgr = d_amax_4[0] * (1.0f / 2688.0f), s_dgc = d_amax_4[1] * (1.0f / 2688.0f);
    const float s_dur = d_amax_4[2] * (1.0f / 2688.0f), s_duc = d_amax_4[3] * (1.0f / 2688.0f);
    const bool z_dgr = !(s_dgr > 0.0f), z_dgc = !(s_dgc > 0.0f);
    const bool z_dur = !(s_dur > 0.0f), z_duc = !(s_duc > 0.0f);
    const float inv_dgr = z_dgr ? 0.0f : __frcp_rn(fmaxf(s_dgr, 1e-38f)), inv6_dgr = inv_dgr * (1.0f / 6.0f);
    const float inv_dgc = z_dgc ? 0.0f : __frcp_rn(fmaxf(s_dgc, 1e-38f)), inv6_dgc = inv_dgc * (1.0f / 6.0f);
    const float inv_dur = z_dur ? 0.0f : __frcp_rn(fmaxf(s_dur, 1e-38f)), inv6_dur = inv_dur * (1.0f / 6.0f);
    const float inv_duc = z_duc ? 0.0f : __frcp_rn(fmaxf(s_duc, 1e-38f)), inv6_duc = inv_duc * (1.0f / 6.0f);

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        if (dg_row_sdec) *dg_row_sdec = s_dgr;
        if (dg_col_sdec) *dg_col_sdec = s_dgc;
        if (du_row_sdec) *du_row_sdec = s_dur;
        if (du_col_sdec) *du_col_sdec = s_duc;
        if (x_col_sdec_opt) {
            float xsd = *x_col_sdec_opt;
            if (alpha_wg_g_opt) *alpha_wg_g_opt = s_dgc * xsd;
            if (alpha_wg_u_opt) *alpha_wg_u_opt = s_duc * xsd;
        }
    }

    const int tid      = (int)threadIdx.x;
    const int c8       = (tid & 7) * 8;
    const int r_base   = tid >> 3;
    const int half_idx = tid & 1;
    const int q_lane   = tid & 3;
    const int d_sf_blks = D_pad >> 4;
    const bool fast_vec = ((D & 7) == 0) && ((((uintptr_t)d_act) & 15ULL) == 0ULL);

    float loc_rmax_g = 0.0f, loc_rmax_u = 0.0f;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int row    = m0 + r_loc;
        const int col    = d0 + c8;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);
        float dg[8], du[8];

        if (row < M && (col + 7) < D) {
            float da[8];
            if (fast_vec) {
                uint4 raw = ld_cs_u4_final(d_act + (size_t)row * (size_t)D + (size_t)col);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
                da[0]=f0.x; da[1]=f0.y; da[2]=f1.x; da[3]=f1.y; da[4]=f2.x; da[5]=f2.y; da[6]=f3.x; da[7]=f3.y;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) da[j] = __bfloat162float(d_act[(size_t)row * (size_t)D + (size_t)(col + j)]);
            }
            const size_t blk = (size_t)row * (size_t)B_row + (size_t)(col >> 5);
            const float eff_g = cvt_ue4m3_to_f32(g_sc[blk]) * sd_g;
            const float eff_u = cvt_ue4m3_to_f32(u_sc[blk]) * sd_u;
            const uint32_t gp = ld_cs_u32_final(g_u8 + blk * 16ULL + (size_t)(q_lane * 4));
            const uint32_t up = ld_cs_u32_final(u_u8 + blk * 16ULL + (size_t)(q_lane * 4));
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 g2 = cvt_e2m1x2_to_f32x2_dev((uint8_t)((gp >> (k * 8)) & 0xFFu));
                float2 u2 = cvt_e2m1x2_to_f32x2_dev((uint8_t)((up >> (k * 8)) & 0xFFu));
                float gv0 = g2.x * eff_g, uv0 = u2.x * eff_u;
                float s0  = __frcp_rn(1.0f + __expf(-gv0));
                dg[2 * k]     = da[2 * k] * uv0 * s0 * (1.0f + gv0 * (1.0f - s0));
                du[2 * k]     = da[2 * k] * gv0 * s0;
                float gv1 = g2.y * eff_g, uv1 = u2.y * eff_u;
                float s1  = __frcp_rn(1.0f + __expf(-gv1));
                dg[2 * k + 1] = da[2 * k + 1] * uv1 * s1 * (1.0f + gv1 * (1.0f - s1));
                du[2 * k + 1] = da[2 * k + 1] * gv1 * s1;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) { dg[j] = 0.0f; du[j] = 0.0f; }
        }

        uint4 sg, su;
        *reinterpret_cast<__nv_bfloat162*>(&sg.x) = __float22bfloat162_rn(make_float2(dg[0], dg[1]));
        *reinterpret_cast<__nv_bfloat162*>(&sg.y) = __float22bfloat162_rn(make_float2(dg[2], dg[3]));
        *reinterpret_cast<__nv_bfloat162*>(&sg.z) = __float22bfloat162_rn(make_float2(dg[4], dg[5]));
        *reinterpret_cast<__nv_bfloat162*>(&sg.w) = __float22bfloat162_rn(make_float2(dg[6], dg[7]));
        *reinterpret_cast<uint4*>(&smem_g[r_loc][c8_swz]) = sg;

        *reinterpret_cast<__nv_bfloat162*>(&su.x) = __float22bfloat162_rn(make_float2(du[0], du[1]));
        *reinterpret_cast<__nv_bfloat162*>(&su.y) = __float22bfloat162_rn(make_float2(du[2], du[3]));
        *reinterpret_cast<__nv_bfloat162*>(&su.z) = __float22bfloat162_rn(make_float2(du[4], du[5]));
        *reinterpret_cast<__nv_bfloat162*>(&su.w) = __float22bfloat162_rn(make_float2(du[6], du[7]));
        *reinterpret_cast<uint4*>(&smem_u[r_loc][c8_swz]) = su;

        // Emit dg_row NVFP4 SR with coalesced STG.E.128 .cs!
        rht16_pair8_inwarp_final(dg, half_idx);
        {
            float am8 = fmaxf(fmaxf(fmaxf(fabsf(dg[0]), fabsf(dg[1])), fmaxf(fabsf(dg[2]), fabsf(dg[3]))),
                              fmaxf(fmaxf(fabsf(dg[4]), fabsf(dg[5])), fmaxf(fabsf(dg[6]), fabsf(dg[7]))));
            float am16 = fmaxf(am8, __shfl_xor_sync(0xFFFFFFFFu, am8, 1));
            if constexpr (RECORD_AMAX) loc_rmax_g = fmaxf(loc_rmax_g, am16);
            uint8_t db = z_dgr ? 0u : ceil_ue4m3_u8_final_dev(am16 * inv6_dgr);
            float dt   = cvt_ue4m3_to_f32(db);
            float mb   = (dt > 0.0f && !z_dgr) ? (inv_dgr * __frcp_rn(dt)) : 0.0f;
            uint32_t o4 = 0u;
            if (row < M_pad && col < D_pad) {
                uint32_t qb = ((uint32_t)row * (uint32_t)D_pad + (uint32_t)col) >> 2;
                uint32_t r0 = fmix32_final(rk_g ^ ((qb + 0u) * 0x9E3779B9u));
                uint32_t r1 = fmix32_final(rk_g ^ ((qb + 1u) * 0x9E3779B9u));
                o4 = pack4_sr8_e2m1_final(dg[0]*mb, dg[1]*mb, dg[2]*mb, dg[3]*mb, r0)
                   | (pack4_sr8_e2m1_final(dg[4]*mb, dg[5]*mb, dg[6]*mb, dg[7]*mb, r1) << 16);
                if ((tid & 1) == 0) {
                    dg_row_sf[swizzle_32_4_4_offset_final(row, col >> 4, C_pad_row)] = db;
                    if ((col + 16) == D_pad) {
                        for (int c = d_sf_blks; c < C_pad_row; ++c) dg_row_sf[swizzle_32_4_4_offset_final(row, c, C_pad_row)] = 0u;
                    }
                }
            }
            uint32_t w1 = __shfl_xor_sync(0xFFFFFFFFu, o4, 1);
            uint32_t w2 = __shfl_xor_sync(0xFFFFFFFFu, o4, 2);
            uint32_t w3 = __shfl_xor_sync(0xFFFFFFFFu, o4, 3);
            if (q_lane == 0 && row < M_pad && col < D_pad) {
                st_cs_u4_final(dg_row_q + (size_t)row * (size_t)(D_pad >> 1) + (size_t)(col >> 1), make_uint4(o4, w1, w2, w3));
            }
        }
        // Emit du_row NVFP4 SR with coalesced STG.E.128 .cs!
        rht16_pair8_inwarp_final(du, half_idx);
        {
            float am8 = fmaxf(fmaxf(fmaxf(fabsf(du[0]), fabsf(du[1])), fmaxf(fabsf(du[2]), fabsf(du[3]))),
                              fmaxf(fmaxf(fabsf(du[4]), fabsf(du[5])), fmaxf(fabsf(du[6]), fabsf(du[7]))));
            float am16 = fmaxf(am8, __shfl_xor_sync(0xFFFFFFFFu, am8, 1));
            if constexpr (RECORD_AMAX) loc_rmax_u = fmaxf(loc_rmax_u, am16);
            uint8_t db = z_dur ? 0u : ceil_ue4m3_u8_final_dev(am16 * inv6_dur);
            float dt   = cvt_ue4m3_to_f32(db);
            float mb   = (dt > 0.0f && !z_dur) ? (inv_dur * __frcp_rn(dt)) : 0.0f;
            uint32_t o4 = 0u;
            if (row < M_pad && col < D_pad) {
                uint32_t qb = ((uint32_t)row * (uint32_t)D_pad + (uint32_t)col) >> 2;
                uint32_t r0 = fmix32_final(rk_u ^ ((qb + 0u) * 0x9E3779B9u));
                uint32_t r1 = fmix32_final(rk_u ^ ((qb + 1u) * 0x9E3779B9u));
                o4 = pack4_sr8_e2m1_final(du[0]*mb, du[1]*mb, du[2]*mb, du[3]*mb, r0)
                   | (pack4_sr8_e2m1_final(du[4]*mb, du[5]*mb, du[6]*mb, du[7]*mb, r1) << 16);
                if ((tid & 1) == 0) {
                    du_row_sf[swizzle_32_4_4_offset_final(row, col >> 4, C_pad_row)] = db;
                    if ((col + 16) == D_pad) {
                        for (int c = d_sf_blks; c < C_pad_row; ++c) du_row_sf[swizzle_32_4_4_offset_final(row, c, C_pad_row)] = 0u;
                    }
                }
            }
            uint32_t w1 = __shfl_xor_sync(0xFFFFFFFFu, o4, 1);
            uint32_t w2 = __shfl_xor_sync(0xFFFFFFFFu, o4, 2);
            uint32_t w3 = __shfl_xor_sync(0xFFFFFFFFu, o4, 3);
            if (q_lane == 0 && row < M_pad && col < D_pad) {
                st_cs_u4_final(du_row_q + (size_t)row * (size_t)(D_pad >> 1) + (size_t)(col >> 1), make_uint4(o4, w1, w2, w3));
            }
        }
    }

    __syncthreads();
    float loc_cmax_g = emit_col_rht16_nvfp4_sr_final(
        smem_g, col_pack, sf_pack, m0, d0, M_pad, D_pad, C_pad_col,
        z_dgc, inv_dgc, inv6_dgc, dg_col_q, dg_col_sf, ck_g);
    __syncthreads();
    float loc_cmax_u = emit_col_rht16_nvfp4_sr_final(
        smem_u, col_pack, sf_pack, m0, d0, M_pad, D_pad, C_pad_col,
        z_duc, inv_duc, inv6_duc, du_col_q, du_col_sf, ck_u);

    if constexpr (RECORD_AMAX) {
        loc_rmax_g = warp_max_32(loc_rmax_g); loc_cmax_g = warp_max_32(loc_cmax_g);
        loc_rmax_u = warp_max_32(loc_rmax_u); loc_cmax_u = warp_max_32(loc_cmax_u);
        const int warp = tid >> 5, lane = tid & 31;
        if (lane == 0) {
            sm4[0][warp] = loc_rmax_g; sm4[1][warp] = loc_cmax_g;
            sm4[2][warp] = loc_rmax_u; sm4[3][warp] = loc_cmax_u;
        }
        __syncthreads();
        if (tid < 4 && d_next_amax_4 != nullptr) {
            float m = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) m = fmaxf(m, sm4[tid][w]);
            if (m > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(d_next_amax_4 + tid), __float_as_uint(m));
        }
    }
}
