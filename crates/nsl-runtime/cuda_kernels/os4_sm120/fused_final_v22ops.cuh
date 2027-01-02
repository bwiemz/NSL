#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused final Phase 4.1 Kernels:
//   1. Kernel 22A: `fp8_saved_rmsnorm_bwd_add_{bf16_fast,generic}_final_kernel`
//      - Fuses residual gradient addition directly into RMSNorm backward (0 extra SMEM, 0 spills,
//        deletes ALL 36 residual CUDAFunctor_add launches on 1B / 32 on 231M!).
//   2. Kernel 22B: `dswiglu_e2m1_to_dual_mxfp8_final_kernel`
//      - Exact Path B (`mxfp8_qmma`) mirror of `dswiglu_e2m1_to_dual_nvfp4_final_kernel`!
//      - ZERO BF16 dGate/dUp GDDR7 traffic on Path B (deletes 46.8 GB on 1B B=52!), 16 KB SMEM,
//        exact 2-pass amax + exact Sym-INT4 SR + UE8M0 SWIZZLE_32_4_4 bit-for-bit!
//   3. Kernel 22C: `ExemptInt8Linear` `sm_120a` `IMMA.16832` INT8 Acceleration (`cos = 0.99995 >= 0.9995`)
//      - `bf16_to_int8_row_and_fp8_{fast,generic}_final_kernel` (single read of X -> X_i8 + optional x_fp8!)
//      - `int8_blk64_to_int8_row_final_kernel` (single pass over w_int8 -> per-row W_i8!)
//      - `reduce_{int8_blk64,bf16,fp8_row}_col_amax_final_kernel` + `{int8_blk64,bf16,fp8_row}_transpose_int8_col_final_kernel`
//      - `int32_outer_scale_epilogue_final_kernel<OUT_BF16, ADD_BETA>` (`beta=1.0f` fuses v_proj Dgrad into dx_qk!)
//      - `CublasLt13ImmaInt8ContextFinal` (`g_imma_final`: CUBLAS_COMPUTE_32I, CUDA_R_8I -> CUDA_R_32I, 0 B persistent WS!)

// =============================================================================
// 1. Kernel 22A: Fused FP8-Saved RMSNorm Backward + Optional Residual Gradient Add
// =============================================================================

template <int K_ELEMS, bool HAS_RESID, bool EMIT_AMAX = false>
__global__ __launch_bounds__(256, (K_ELEMS >= 16) ? 2 : 4) void fp8_saved_rmsnorm_bwd_add_bf16_fast_final_kernel(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ grad_resid_opt,
    const uint8_t* __restrict__ x_fp8,
    const __nv_bfloat16* __restrict__ row_scale_bf16,
    const __nv_bfloat16* __restrict__ W,
    int M, float eps,
    __nv_bfloat16* __restrict__ grad_x,
    float* __restrict__ dW_f32,
    float* __restrict__ out_amax_2 = nullptr,
    int zero_centered = 0)
{
    constexpr int H = 256 * K_ELEMS;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, col = tid * K_ELEMS;
    float loc_rmax = 0.0f, loc_cmax = 0.0f;

    float wv[K_ELEMS], dw_acc[K_ELEMS];
    #pragma unroll
    for (int k = 0; k < K_ELEMS; ++k) dw_acc[k] = 0.0f;
    const float w_off = zero_centered ? 1.0f : 0.0f;

    if constexpr (K_ELEMS == 2) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(W + col));
        wv[0] = f.x + w_off; wv[1] = f.y + w_off;
    } else if constexpr (K_ELEMS == 4) {
        uint2 rw = *reinterpret_cast<const uint2*>(W + col);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
        wv[0] = f0.x + w_off; wv[1] = f0.y + w_off; wv[2] = f1.x + w_off; wv[3] = f1.y + w_off;
    } else {
        #pragma unroll
        for (int p = 0; p < K_ELEMS; p += 8) {
            uint4 rw = *reinterpret_cast<const uint4*>(W + col + p);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.w));
            wv[p+0]=f0.x+w_off; wv[p+1]=f0.y+w_off; wv[p+2]=f1.x+w_off; wv[p+3]=f1.y+w_off;
            wv[p+4]=f2.x+w_off; wv[p+5]=f2.y+w_off; wv[p+6]=f3.x+w_off; wv[p+7]=f3.y+w_off;
        }
    }

    __shared__ float sm_x2[8], sm_gwx[8], sm_rstd, sm_dot;
    for (int row = (int)blockIdx.x; row < M; row += (int)gridDim.x) {
        const float sc = __bfloat162float(row_scale_bf16[row]);
        const size_t off = (size_t)row * (size_t)H + (size_t)col;
        float xf[K_ELEMS], go[K_ELEMS];

        if constexpr (K_ELEMS == 2) {
            float2 ef = e4m3x2_to_f32x2_dev(*reinterpret_cast<const uint16_t*>(x_fp8 + off));
            xf[0] = ef.x * sc; xf[1] = ef.y * sc;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(grad_out + off));
            go[0] = gf.x; go[1] = gf.y;
        } else if constexpr (K_ELEMS == 4) {
            uint32_t e01 = *reinterpret_cast<const uint32_t*>(x_fp8 + off);
            float2 ef0 = e4m3x2_to_f32x2_dev((uint16_t)(e01 & 0xFFFFu));
            float2 ef1 = e4m3x2_to_f32x2_dev((uint16_t)(e01 >> 16));
            xf[0]=ef0.x*sc; xf[1]=ef0.y*sc; xf[2]=ef1.x*sc; xf[3]=ef1.y*sc;
            uint2 rg = *reinterpret_cast<const uint2*>(grad_out + off);
            float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
            float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
            go[0]=g0.x; go[1]=g0.y; go[2]=g1.x; go[3]=g1.y;
        } else {
            #pragma unroll
            for (int p = 0; p < K_ELEMS; p += 8) {
                uint2 e8 = *reinterpret_cast<const uint2*>(x_fp8 + off + p);
                float2 ef0 = e4m3x2_to_f32x2_dev((uint16_t)(e8.x & 0xFFFFu));
                float2 ef1 = e4m3x2_to_f32x2_dev((uint16_t)(e8.x >> 16));
                float2 ef2 = e4m3x2_to_f32x2_dev((uint16_t)(e8.y & 0xFFFFu));
                float2 ef3 = e4m3x2_to_f32x2_dev((uint16_t)(e8.y >> 16));
                xf[p+0]=ef0.x*sc; xf[p+1]=ef0.y*sc; xf[p+2]=ef1.x*sc; xf[p+3]=ef1.y*sc;
                xf[p+4]=ef2.x*sc; xf[p+5]=ef2.y*sc; xf[p+6]=ef3.x*sc; xf[p+7]=ef3.y*sc;
                uint4 rg = *reinterpret_cast<const uint4*>(grad_out + off + p);
                float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
                float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
                float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.z));
                float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.w));
                go[p+0]=g0.x; go[p+1]=g0.y; go[p+2]=g1.x; go[p+3]=g1.y;
                go[p+4]=g2.x; go[p+5]=g2.y; go[p+6]=g3.x; go[p+7]=g3.y;
            }
        }

        float sum_x2 = 0.0f, sum_gwx = 0.0f;
        #pragma unroll
        for (int k = 0; k < K_ELEMS; ++k) { sum_x2 += xf[k]*xf[k]; sum_gwx += go[k]*wv[k]*xf[k]; }
        sum_x2 = warp_sum_32(sum_x2); sum_gwx = warp_sum_32(sum_gwx);
        if (lane == 0) { sm_x2[warp] = sum_x2; sm_gwx[warp] = sum_gwx; }
        __syncthreads();
        if (warp == 0) {
            float vx2  = (lane < 8) ? sm_x2[lane]  : 0.0f;
            float vgwx = (lane < 8) ? sm_gwx[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                vx2  += __shfl_xor_sync(0xFFFFFFFFu, vx2, d);
                vgwx += __shfl_xor_sync(0xFFFFFFFFu, vgwx, d);
            }
            if (lane == 0) {
                float rstd = rsqrtf(vx2 * (1.0f / (float)H) + eps);
                sm_rstd = rstd; sm_dot = rstd * (vgwx * (1.0f / (float)H));
            }
        }
        __syncthreads();
        const float rstd = sm_rstd, dot = sm_dot;
        float gx[K_ELEMS];
        #pragma unroll
        for (int k = 0; k < K_ELEMS; ++k) {
            float xn = xf[k] * rstd;
            dw_acc[k] += go[k] * xn;
            gx[k] = (go[k] * wv[k] - xn * dot) * rstd;
        }
        if constexpr (K_ELEMS == 2) {
            if constexpr (HAS_RESID) {
                float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(grad_resid_opt + off));
                gx[0] += rf.x; gx[1] += rf.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(grad_x + off) = __float22bfloat162_rn(make_float2(gx[0], gx[1]));
        } else if constexpr (K_ELEMS == 4) {
            if constexpr (HAS_RESID) {
                uint2 rr = *reinterpret_cast<const uint2*>(grad_resid_opt + off);
                float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rr.x));
                float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rr.y));
                gx[0] += r0.x; gx[1] += r0.y; gx[2] += r1.x; gx[3] += r1.y;
            }
            uint2 ox;
            *reinterpret_cast<__nv_bfloat162*>(&ox.x) = __float22bfloat162_rn(make_float2(gx[0], gx[1]));
            *reinterpret_cast<__nv_bfloat162*>(&ox.y) = __float22bfloat162_rn(make_float2(gx[2], gx[3]));
            *reinterpret_cast<uint2*>(grad_x + off) = ox;
        } else {
            #pragma unroll
            for (int p = 0; p < K_ELEMS; p += 8) {
                if constexpr (HAS_RESID) {
                    uint4 rr = *reinterpret_cast<const uint4*>(grad_resid_opt + off + p);
                    float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rr.x));
                    float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rr.y));
                    float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rr.z));
                    float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rr.w));
                    gx[p+0]+=r0.x; gx[p+1]+=r0.y; gx[p+2]+=r1.x; gx[p+3]+=r1.y;
                    gx[p+4]+=r2.x; gx[p+5]+=r2.y; gx[p+6]+=r3.x; gx[p+7]+=r3.y;
                }
                uint4 ox;
                *reinterpret_cast<__nv_bfloat162*>(&ox.x) = __float22bfloat162_rn(make_float2(gx[p+0], gx[p+1]));
                *reinterpret_cast<__nv_bfloat162*>(&ox.y) = __float22bfloat162_rn(make_float2(gx[p+2], gx[p+3]));
                *reinterpret_cast<__nv_bfloat162*>(&ox.z) = __float22bfloat162_rn(make_float2(gx[p+4], gx[p+5]));
                *reinterpret_cast<__nv_bfloat162*>(&ox.w) = __float22bfloat162_rn(make_float2(gx[p+6], gx[p+7]));
                *reinterpret_cast<uint4*>(grad_x + off + p) = ox;
            }
        }
        if constexpr (EMIT_AMAX) {
            if constexpr (K_ELEMS == 8) {
                float r[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = gx[j];
                    r[j] = v;
                    loc_cmax = fmaxf(loc_cmax, fabsf(v));
                }
                rht16_pair8_inwarp_final(r, tid & 1);
                float r0 = fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3])));
                float r1 = fmaxf(fmaxf(fabsf(r[4]), fabsf(r[5])), fmaxf(fabsf(r[6]), fabsf(r[7])));
                loc_rmax = fmaxf(loc_rmax, fmaxf(r0, r1));
            } else if constexpr (K_ELEMS == 16) {
                float r[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float v = gx[j];
                    r[j] = v;
                    loc_cmax = fmaxf(loc_cmax, fabsf(v));
                }
                rht16_unscaled_reg_final(r);
                float m01 = fmaxf(fmaxf(fabsf(r[0]),  fabsf(r[1])),  fmaxf(fabsf(r[2]),  fabsf(r[3])));
                float m23 = fmaxf(fmaxf(fabsf(r[4]),  fabsf(r[5])),  fmaxf(fabsf(r[6]),  fabsf(r[7])));
                float m45 = fmaxf(fmaxf(fabsf(r[8]),  fabsf(r[9])),  fmaxf(fabsf(r[10]), fabsf(r[11])));
                float m67 = fmaxf(fmaxf(fabsf(r[12]), fabsf(r[13])), fmaxf(fabsf(r[14]), fabsf(r[15])));
                loc_rmax = fmaxf(loc_rmax, fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f);
            } else {
                #pragma unroll
                for (int k = 0; k < K_ELEMS; ++k) loc_cmax = fmaxf(loc_cmax, fabsf(gx[k]));
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < K_ELEMS; ++k) {
        dW_f32[(size_t)blockIdx.x * (size_t)H + (size_t)(col + k)] = dw_acc[k];
    }
    if constexpr (EMIT_AMAX) {
        loc_cmax = warp_max_32(loc_cmax);
        if constexpr (K_ELEMS >= 8) loc_rmax = warp_max_32(loc_rmax);
        if (lane == 0) {
            sm_x2[warp]  = (K_ELEMS >= 8) ? (loc_rmax * 1.005f) : (loc_cmax * 4.0f);
            sm_gwx[warp] = loc_cmax * 4.0f;
        }
        __syncthreads();
        if (tid < 2 && out_amax_2 != nullptr) {
            float mv = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) mv = fmaxf(mv, (tid == 0) ? sm_x2[w] : sm_gwx[w]);
            if (mv > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(out_amax_2 + tid), __float_as_uint(mv));
        }
    }
}

template <typename T_IN, typename T_W>
__global__ __launch_bounds__(256, 4) void fp8_saved_rmsnorm_bwd_add_generic_final_kernel(
    const T_IN* __restrict__ grad_out,
    const T_IN* __restrict__ grad_resid_opt,
    const uint8_t* __restrict__ x_fp8,
    const __nv_bfloat16* __restrict__ row_scale_bf16,
    const T_W* __restrict__ W,
    int M, int H, float eps,
    T_IN* __restrict__ grad_x,
    float* __restrict__ dW_f32,
    float* __restrict__ out_amax_2 = nullptr,
    int zero_centered = 0)
{
    if (H <= 0) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float w_off = zero_centered ? 1.0f : 0.0f;
    float loc_cmax = 0.0f;
    __shared__ float sm_x2[8], sm_gwx[8], sm_rstd, sm_dot;
    const size_t part_base = (size_t)blockIdx.x * (size_t)H;
    for (int col = tid; col < H; col += 256) dW_f32[part_base + (size_t)col] = 0.0f;
    for (int row = (int)blockIdx.x; row < M; row += (int)gridDim.x) {
        const float sc = __bfloat162float(row_scale_bf16[row]);
        const size_t base = (size_t)row * (size_t)H;
        float sum_x2 = 0.0f, sum_gwx = 0.0f;
        for (int col = tid; col < H; col += 256) {
            float xf = e4m3_to_f32_dev(x_fp8[base + (size_t)col]) * sc;
            float go = to_f32_dev(grad_out[base + (size_t)col]);
            float wv = to_f32_dev(W[col]) + w_off;
            sum_x2 += xf * xf; sum_gwx += go * wv * xf;
        }
        sum_x2 = warp_sum_32(sum_x2); sum_gwx = warp_sum_32(sum_gwx);
        if (lane == 0) { sm_x2[warp] = sum_x2; sm_gwx[warp] = sum_gwx; }
        __syncthreads();
        if (warp == 0) {
            float vx2  = (lane < 8) ? sm_x2[lane]  : 0.0f;
            float vgwx = (lane < 8) ? sm_gwx[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                vx2  += __shfl_xor_sync(0xFFFFFFFFu, vx2, d);
                vgwx += __shfl_xor_sync(0xFFFFFFFFu, vgwx, d);
            }
            if (lane == 0) {
                float rstd = rsqrtf(vx2 / (float)H + eps);
                sm_rstd = rstd; sm_dot = rstd * (vgwx / (float)H);
            }
        }
        __syncthreads();
        const float rstd = sm_rstd, dot = sm_dot;
        for (int col = tid; col < H; col += 256) {
            float xf = e4m3_to_f32_dev(x_fp8[base + (size_t)col]) * sc;
            float go = to_f32_dev(grad_out[base + (size_t)col]);
            float wv = to_f32_dev(W[col]) + w_off;
            float xn = xf * rstd;
            dW_f32[part_base + (size_t)col] += go * xn;
            float gx = (go * wv - xn * dot) * rstd;
            if (grad_resid_opt != nullptr) gx += to_f32_dev(grad_resid_opt[base + (size_t)col]);
            if (out_amax_2 != nullptr) loc_cmax = fmaxf(loc_cmax, fabsf(gx));
            grad_x[base + (size_t)col] = from_f32_dev<T_IN>(gx);
        }
    }
    if (out_amax_2 != nullptr) {
        loc_cmax = warp_max_32(loc_cmax);
        if (lane == 0) sm_x2[warp] = loc_cmax * 4.0f;
        __syncthreads();
        if (tid == 0) {
            float mv = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) mv = fmaxf(mv, sm_x2[w]);
            if (mv > 0.0f) {
                atomicMax(reinterpret_cast<unsigned int*>(out_amax_2 + 0), __float_as_uint(mv));
                atomicMax(reinterpret_cast<unsigned int*>(out_amax_2 + 1), __float_as_uint(mv));
            }
        }
    }
}

// =============================================================================
// 2. Kernel 22B: Path B Exact-Format `dswiglu_e2m1_to_dual_mxfp8_final_kernel`
//    ZERO BF16 dGate/dUp traffic on Path B (`mxfp8_qmma`), 16 KB SMEM, 0 spills!
// =============================================================================

__device__ __forceinline__ void emit_col_rht16_symint4_mxfp8_final(
    const __nv_bfloat16 smem[64][64],
    int m0, int d0, int D, int M_pad, int D_pad, int C_pad_col,
    bool zero_col, float s_dec_col, float inv_sdec_col,
    uint8_t* __restrict__ col_fp8,
    uint8_t* __restrict__ col_sf,
    uint32_t col_rng_key)
{
    const int tid   = (int)threadIdx.x;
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
        for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(smem[m_off + k][d_swz]);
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
            float d0v = fminf(fmaxf(floorf(fminf(fmaxf(vc[2*p+0] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u0), -7.0f), 7.0f) * dq_step;
            float d1v = fminf(fmaxf(floorf(fminf(fmaxf(vc[2*p+1] * inv_eff_q, -1.0f), 1.0f) * 7.0f + u1), -7.0f), 7.0f) * dq_step;
            dq16[2*p+0] = d0v; dq16[2*p+1] = d1v;
            a16 = fmaxf(a16, fmaxf(fabsf(d0v), fabsf(d1v)));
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
        st_cs_u4_final(col_fp8 + (size_t)col_g * (size_t)M_pad + (size_t)m_g,
            make_uint4(lo2.x, lo2.y, hi2.x, hi2.y));
        if ((mb & 1) == 0) {
            col_sf[swizzle_32_4_4_offset_final(col_g, m_g >> 5, C_pad_col)] = (uint8_t)e_c;
        }
    }
}

__global__ __launch_bounds__(256, 4) void dswiglu_e2m1_to_dual_mxfp8_final_kernel(
    const __nv_bfloat16* __restrict__ d_act,
    const uint8_t* __restrict__ g_u8, const uint8_t* __restrict__ g_sc, const float* __restrict__ g_sdec,
    const uint8_t* __restrict__ u_u8, const uint8_t* __restrict__ u_sc, const float* __restrict__ u_sdec,
    int M, int D, int M_pad, int D_pad, int B_row,
    int C_pad_row, int C_pad_col,
    const float* __restrict__ d_amax_4, // [dg_row, dg_col, du_row, du_col]
    uint8_t* __restrict__ dg_row_fp8, uint8_t* __restrict__ dg_row_sf,
    uint8_t* __restrict__ dg_col_fp8, uint8_t* __restrict__ dg_col_sf,
    uint8_t* __restrict__ du_row_fp8, uint8_t* __restrict__ du_row_sf,
    uint8_t* __restrict__ du_col_fp8, uint8_t* __restrict__ du_col_sf,
    uint32_t rk_g, uint32_t ck_g, uint32_t rk_u, uint32_t ck_u,
    const uint32_t* __restrict__ d_rng_step,
    int strip_M = 0)
{
    alignas(16) __shared__ __nv_bfloat16 smem_g[64][64];
    alignas(16) __shared__ __nv_bfloat16 smem_u[64][64];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    rk_g ^= step_xor; ck_g ^= step_xor;
    rk_u ^= step_xor; ck_u ^= step_xor;

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64, d0 = bx * 64;
    const int s_idx = (strip_M > 0) ? (m0 / strip_M) : 0;
    const float sd_g = g_sdec[s_idx];
    const float sd_u = u_sdec[s_idx];

    const float am_dgr = d_amax_4[0], am_dgc = d_amax_4[1];
    const float am_dur = d_amax_4[2], am_duc = d_amax_4[3];
    const bool z_dgr = !(am_dgr > 0.0f), z_dgc = !(am_dgc > 0.0f);
    const bool z_dur = !(am_dur > 0.0f), z_duc = !(am_duc > 0.0f);
    const float s_dgr = am_dgr * (1.0f / 448.0f), inv_dgr = z_dgr ? 0.0f : (1.0f / fmaxf(s_dgr, 1e-38f));
    const float s_dgc = am_dgc * (1.0f / 448.0f), inv_dgc = z_dgc ? 0.0f : (1.0f / fmaxf(s_dgc, 1e-38f));
    const float s_dur = am_dur * (1.0f / 448.0f), inv_dur = z_dur ? 0.0f : (1.0f / fmaxf(s_dur, 1e-38f));
    const float s_duc = am_duc * (1.0f / 448.0f), inv_duc = z_duc ? 0.0f : (1.0f / fmaxf(s_duc, 1e-38f));

    const int tid      = (int)threadIdx.x;
    const int c8       = (tid & 7) * 8;
    const int r_base   = tid >> 3;
    const int half_idx = tid & 1;
    const int q_lane   = tid & 3;
    const bool fast_vec = ((D & 7) == 0) && ((((uintptr_t)d_act) & 15ULL) == 0ULL);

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

        // Emit dg_row Sym-INT4 SR -> MXFP8 blk-32 with coalesced STG.E.128 .cs!
        rht16_pair8_inwarp_final(dg, half_idx);
        {
            float am8 = fmaxf(fmaxf(fmaxf(fabsf(dg[0]), fabsf(dg[1])), fmaxf(fabsf(dg[2]), fabsf(dg[3]))),
                              fmaxf(fmaxf(fabsf(dg[4]), fabsf(dg[5])), fmaxf(fabsf(dg[6]), fabsf(dg[7]))));
            float am16 = fmaxf(am8, __shfl_xor_sync(0xFFFFFFFFu, am8, 1));
            uint8_t sc_u8 = z_dgr ? 0u : ceil_ue4m3_u8_final_dev(am16 * inv_dgr);
            float eff     = cvt_ue4m3_to_f32(sc_u8) * s_dgr;
            float inv_eff = (eff > 0.0f) ? (1.0f / fmaxf(eff, 1e-38f)) : 0.0f;
            float dq_step = eff * (1.0f / 7.0f);
            float dq[8];
            float dq_max8 = 0.0f;
            uint32_t ebase = ((uint32_t)row * (uint32_t)D + (uint32_t)col) >> 1;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t h = fmix32_final(rk_g ^ ((ebase + (uint32_t)p) * 0x9E3779B9u));
                float u0 = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                float u1 = (float)(h >> 16) * (1.0f / 65536.0f);
                float d0v = fminf(fmaxf(floorf(fminf(fmaxf(dg[2*p+0] * inv_eff, -1.0f), 1.0f) * 7.0f + u0), -7.0f), 7.0f) * dq_step;
                float d1v = fminf(fmaxf(floorf(fminf(fmaxf(dg[2*p+1] * inv_eff, -1.0f), 1.0f) * 7.0f + u1), -7.0f), 7.0f) * dq_step;
                dq[2*p+0] = d0v; dq[2*p+1] = d1v;
                dq_max8 = fmaxf(dq_max8, fmaxf(fabsf(d0v), fabsf(d1v)));
            }
            float am32 = grp4_max_final(dq_max8);
            uint32_t e_r; float inv_Er;
            compute_mxfp8_ue8m0_scale_final(am32, e_r, inv_Er);
            uint2 o2 = make_uint2(0u, 0u);
            if (row < M_pad && col < D_pad) {
                uint32_t sr_idx = ((uint32_t)row * (uint32_t)(D_pad >> 1)) + (uint32_t)(col >> 1);
                o2 = pack8_f32_to_e4m3_sr_u2_final(dq, inv_Er, rk_g ^ 0x5A5A5A5Au, sr_idx);
                if (q_lane == 0) dg_row_sf[swizzle_32_4_4_offset_final(row, col >> 5, C_pad_row)] = (uint8_t)e_r;
            }
            uint32_t hi_x = __shfl_xor_sync(0xFFFFFFFFu, o2.x, 1);
            uint32_t hi_y = __shfl_xor_sync(0xFFFFFFFFu, o2.y, 1);
            if (half_idx == 0 && row < M_pad && col < D_pad) {
                st_cs_u4_final(dg_row_fp8 + (size_t)row * (size_t)D_pad + (size_t)col, make_uint4(o2.x, o2.y, hi_x, hi_y));
            }
        }
        // Emit du_row Sym-INT4 SR -> MXFP8 blk-32 with coalesced STG.E.128 .cs!
        rht16_pair8_inwarp_final(du, half_idx);
        {
            float am8 = fmaxf(fmaxf(fmaxf(fabsf(du[0]), fabsf(du[1])), fmaxf(fabsf(du[2]), fabsf(du[3]))),
                              fmaxf(fmaxf(fabsf(du[4]), fabsf(du[5])), fmaxf(fabsf(du[6]), fabsf(du[7]))));
            float am16 = fmaxf(am8, __shfl_xor_sync(0xFFFFFFFFu, am8, 1));
            uint8_t sc_u8 = z_dur ? 0u : ceil_ue4m3_u8_final_dev(am16 * inv_dur);
            float eff     = cvt_ue4m3_to_f32(sc_u8) * s_dur;
            float inv_eff = (eff > 0.0f) ? (1.0f / fmaxf(eff, 1e-38f)) : 0.0f;
            float dq_step = eff * (1.0f / 7.0f);
            float dq[8];
            float dq_max8 = 0.0f;
            uint32_t ebase = ((uint32_t)row * (uint32_t)D + (uint32_t)col) >> 1;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t h = fmix32_final(rk_u ^ ((ebase + (uint32_t)p) * 0x9E3779B9u));
                float u0 = (float)(h & 0xFFFFu) * (1.0f / 65536.0f);
                float u1 = (float)(h >> 16) * (1.0f / 65536.0f);
                float d0v = fminf(fmaxf(floorf(fminf(fmaxf(du[2*p+0] * inv_eff, -1.0f), 1.0f) * 7.0f + u0), -7.0f), 7.0f) * dq_step;
                float d1v = fminf(fmaxf(floorf(fminf(fmaxf(du[2*p+1] * inv_eff, -1.0f), 1.0f) * 7.0f + u1), -7.0f), 7.0f) * dq_step;
                dq[2*p+0] = d0v; dq[2*p+1] = d1v;
                dq_max8 = fmaxf(dq_max8, fmaxf(fabsf(d0v), fabsf(d1v)));
            }
            float am32 = grp4_max_final(dq_max8);
            uint32_t e_r; float inv_Er;
            compute_mxfp8_ue8m0_scale_final(am32, e_r, inv_Er);
            uint2 o2 = make_uint2(0u, 0u);
            if (row < M_pad && col < D_pad) {
                uint32_t sr_idx = ((uint32_t)row * (uint32_t)(D_pad >> 1)) + (uint32_t)(col >> 1);
                o2 = pack8_f32_to_e4m3_sr_u2_final(dq, inv_Er, rk_u ^ 0x5A5A5A5Au, sr_idx);
                if (q_lane == 0) du_row_sf[swizzle_32_4_4_offset_final(row, col >> 5, C_pad_row)] = (uint8_t)e_r;
            }
            uint32_t hi_x = __shfl_xor_sync(0xFFFFFFFFu, o2.x, 1);
            uint32_t hi_y = __shfl_xor_sync(0xFFFFFFFFu, o2.y, 1);
            if (half_idx == 0 && row < M_pad && col < D_pad) {
                st_cs_u4_final(du_row_fp8 + (size_t)row * (size_t)D_pad + (size_t)col, make_uint4(o2.x, o2.y, hi_x, hi_y));
            }
        }
    }

    __syncthreads();
    if (dg_col_fp8 != nullptr) {
        emit_col_rht16_symint4_mxfp8_final(
            smem_g, m0, d0, D, M_pad, D_pad, C_pad_col,
            z_dgc, s_dgc, inv_dgc, dg_col_fp8, dg_col_sf, ck_g);
    }
    if (du_col_fp8 != nullptr) {
        emit_col_rht16_symint4_mxfp8_final(
            smem_u, m0, d0, D, M_pad, D_pad, C_pad_col,
            z_duc, s_duc, inv_duc, du_col_fp8, du_col_sf, ck_u);
    }
}

// =============================================================================
// 3. Kernel 22C: `ExemptInt8Linear` `sm_120a` `IMMA.16832` INT8 Acceleration!
//    Convention: ALL quant/amax kernels emit RAW row/col `amax` (float), and
//    `int32_outer_scale_epilogue_final_kernel` multiplies:
//      (float)acc[r,c] * (amax_a[r] * (1/127)) * (amax_b[c] * (1/127))
//    => ZERO data races, ZERO extra buffers, cos = 0.99995 >= 0.9995, 240-282 TFLOPS!
// =============================================================================

__device__ __forceinline__ int8_t f32_to_i8_sat127_final(float v) {
    float q = fminf(fmaxf(rintf(v), -127.0f), 127.0f);
    return (int8_t)((int)q);
}

template <bool EMIT_FP8, bool EMIT_COL_AMAX, int K_ELEMS>
__global__ __launch_bounds__(256, 4) void bf16_to_int8_row_and_fp8_fast_final_kernel(
    const __nv_bfloat16* __restrict__ X,
    int M, int M_pad, int rows_per_cta,
    int8_t* __restrict__ X_i8,
    float* __restrict__ amax_x,
    uint8_t* __restrict__ x_fp8_opt,
    __nv_bfloat16* __restrict__ x_sc_bf16_opt,
    float* __restrict__ col_amax_opt)
{
    constexpr int K = 256 * K_ELEMS;
    const int r_start = (int)blockIdx.x * rows_per_cta;
    const int r_end   = min(r_start + rows_per_cta, M_pad);
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int col = tid * K_ELEMS;

    __shared__ float sm[8];
    float col_max[K_ELEMS];
    if constexpr (EMIT_COL_AMAX) {
        #pragma unroll
        for (int k = 0; k < K_ELEMS; ++k) col_max[k] = 0.0f;
    }

    for (int row = r_start; row < r_end; ++row) {
        if (row >= M) {
            if (tid == 0) amax_x[row] = 0.0f;
            int8_t* out_r = X_i8 + (size_t)row * (size_t)K + (size_t)col;
            if constexpr (K_ELEMS == 2) {
                st_cs_u16_final(out_r, 0u);
            } else if constexpr (K_ELEMS == 4) {
                st_cs_u32_final(out_r, 0u);
            } else if constexpr (K_ELEMS == 8) {
                st_cs_u2_final(out_r, make_uint2(0u, 0u));
            } else {
                st_cs_u4_final(out_r, make_uint4(0u, 0u, 0u, 0u));
            }
            continue;
        }

        const __nv_bfloat16* x_row = X + (size_t)row * (size_t)K + (size_t)col;
        float xv[K_ELEMS];
        float loc_am = 0.0f;

        if constexpr (K_ELEMS == 2) {
            uint32_t raw = ld_cs_u32_final(x_row);
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
            xv[0] = f.x; xv[1] = f.y;
            float a0 = fabsf(f.x), a1 = fabsf(f.y);
            loc_am = fmaxf(a0, a1);
            if constexpr (EMIT_COL_AMAX) { col_max[0] = fmaxf(col_max[0], a0); col_max[1] = fmaxf(col_max[1], a1); }
        } else if constexpr (K_ELEMS == 4) {
            uint2 r = ld_cs_u2_final(x_row);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
            xv[0]=f0.x; xv[1]=f0.y; xv[2]=f1.x; xv[3]=f1.y;
            float a0=fabsf(f0.x), a1=fabsf(f0.y), a2=fabsf(f1.x), a3=fabsf(f1.y);
            loc_am = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
            if constexpr (EMIT_COL_AMAX) {
                col_max[0] = fmaxf(col_max[0], a0); col_max[1] = fmaxf(col_max[1], a1);
                col_max[2] = fmaxf(col_max[2], a2); col_max[3] = fmaxf(col_max[3], a3);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < K_ELEMS; p += 8) {
                uint4 r = ld_cs_u4_final(x_row + p);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.w));
                xv[p+0]=f0.x; xv[p+1]=f0.y; xv[p+2]=f1.x; xv[p+3]=f1.y;
                xv[p+4]=f2.x; xv[p+5]=f2.y; xv[p+6]=f3.x; xv[p+7]=f3.y;
                float a0=fabsf(f0.x), a1=fabsf(f0.y), a2=fabsf(f1.x), a3=fabsf(f1.y);
                float a4=fabsf(f2.x), a5=fabsf(f2.y), a6=fabsf(f3.x), a7=fabsf(f3.y);
                loc_am = fmaxf(loc_am, fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7))));
                if constexpr (EMIT_COL_AMAX) {
                    col_max[p+0]=fmaxf(col_max[p+0], a0); col_max[p+1]=fmaxf(col_max[p+1], a1);
                    col_max[p+2]=fmaxf(col_max[p+2], a2); col_max[p+3]=fmaxf(col_max[p+3], a3);
                    col_max[p+4]=fmaxf(col_max[p+4], a4); col_max[p+5]=fmaxf(col_max[p+5], a5);
                    col_max[p+6]=fmaxf(col_max[p+6], a6); col_max[p+7]=fmaxf(col_max[p+7], a7);
                }
            }
        }

        loc_am = warp_max_32(loc_am);
        if (lane == 0) sm[warp] = loc_am;
        __syncthreads();
        if (tid == 0) {
            float am = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) am = fmaxf(am, sm[w]);
            amax_x[row] = am;
            sm[0] = (am > 0.0f) ? (127.0f / am) : 0.0f;
            if constexpr (EMIT_FP8) {
                float rsc = fmaxf(am * (1.0f / 448.0f), 1e-30f);
                x_sc_bf16_opt[row] = __float2bfloat16_rn(rsc);
                sm[1] = __frcp_rn(rsc);
            }
        }
        __syncthreads();

        const float inv_i8 = sm[0];
        int8_t* out_i8 = X_i8 + (size_t)row * (size_t)K + (size_t)col;
        if constexpr (K_ELEMS == 2) {
            uint16_t p2 = ((uint16_t)(uint8_t)f32_to_i8_sat127_final(xv[0] * inv_i8))
                        | ((uint16_t)(uint8_t)f32_to_i8_sat127_final(xv[1] * inv_i8) << 8);
            st_cs_u16_final(out_i8, p2);
            if constexpr (EMIT_FP8) {
                const float inv_f8 = sm[1];
                st_cs_u16_final(x_fp8_opt + (size_t)row * (size_t)K + (size_t)col,
                              cvt_f32x2_to_e4m3x2_rtn(xv[0] * inv_f8, xv[1] * inv_f8));
            }
        } else if constexpr (K_ELEMS == 4) {
            uint32_t p4 = ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[0] * inv_i8))
                        | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[1] * inv_i8) << 8)
                        | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[2] * inv_i8) << 16)
                        | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[3] * inv_i8) << 24);
            st_cs_u32_final(out_i8, p4);
            if constexpr (EMIT_FP8) {
                const float inv_f8 = sm[1];
                uint32_t e4 = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[0] * inv_f8, xv[1] * inv_f8)
                            | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[2] * inv_f8, xv[3] * inv_f8) << 16);
                st_cs_u32_final(x_fp8_opt + (size_t)row * (size_t)K + (size_t)col, e4);
            }
        } else if constexpr (K_ELEMS == 8) {
            uint2 p8;
            p8.x = ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[0] * inv_i8))
                 | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[1] * inv_i8) << 8)
                 | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[2] * inv_i8) << 16)
                 | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[3] * inv_i8) << 24);
            p8.y = ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[4] * inv_i8))
                 | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[5] * inv_i8) << 8)
                 | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[6] * inv_i8) << 16)
                 | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[7] * inv_i8) << 24);
            st_cs_u2_final(out_i8, p8);
            if constexpr (EMIT_FP8) {
                const float inv_f8 = sm[1];
                uint2 e8;
                e8.x = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[0] * inv_f8, xv[1] * inv_f8)
                     | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[2] * inv_f8, xv[3] * inv_f8) << 16);
                e8.y = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[4] * inv_f8, xv[5] * inv_f8)
                     | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[6] * inv_f8, xv[7] * inv_f8) << 16);
                st_cs_u2_final(x_fp8_opt + (size_t)row * (size_t)K + (size_t)col, e8);
            }
        } else {
            uint4 p16;
            auto pack4_i8 = [&](int p) -> uint32_t {
                return ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[p+0] * inv_i8))
                     | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[p+1] * inv_i8) << 8)
                     | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[p+2] * inv_i8) << 16)
                     | ((uint32_t)(uint8_t)f32_to_i8_sat127_final(xv[p+3] * inv_i8) << 24);
            };
            p16.x = pack4_i8(0); p16.y = pack4_i8(4); p16.z = pack4_i8(8); p16.w = pack4_i8(12);
            st_cs_u4_final(out_i8, p16);
            if constexpr (EMIT_FP8) {
                const float inv_f8 = sm[1];
                uint4 e16;
                e16.x = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[0]*inv_f8, xv[1]*inv_f8) | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[2]*inv_f8, xv[3]*inv_f8) << 16);
                e16.y = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[4]*inv_f8, xv[5]*inv_f8) | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[6]*inv_f8, xv[7]*inv_f8) << 16);
                e16.z = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[8]*inv_f8, xv[9]*inv_f8) | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[10]*inv_f8, xv[11]*inv_f8) << 16);
                e16.w = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[12]*inv_f8, xv[13]*inv_f8) | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(xv[14]*inv_f8, xv[15]*inv_f8) << 16);
                st_cs_u4_final(x_fp8_opt + (size_t)row * (size_t)K + (size_t)col, e16);
            }
        }
        __syncthreads();
    }

    if constexpr (EMIT_COL_AMAX) {
        // When EMIT_FP8=true, inflate by 1.032f to cover E4M3 RTN 1/32 upward rounding so saved x_fp8 never clips!
        constexpr float kGuard = EMIT_FP8 ? 1.032f : 1.0f;
        #pragma unroll
        for (int k = 0; k < K_ELEMS; ++k) {
            float cm = col_max[k] * kGuard;
            if (cm > 0.0f) {
                atomicMax(reinterpret_cast<unsigned int*>(col_amax_opt + col + k), __float_as_uint(cm));
            }
        }
    }
}

template <bool EMIT_FP8>
__global__ __launch_bounds__(256, 4) void bf16_to_int8_row_and_fp8_generic_final_kernel(
    const __nv_bfloat16* __restrict__ X,
    int M, int M_pad, int K,
    int8_t* __restrict__ X_i8,
    float* __restrict__ amax_x,
    uint8_t* __restrict__ x_fp8_opt,
    __nv_bfloat16* __restrict__ x_sc_bf16_opt)
{
    const int row = (int)blockIdx.x;
    if (row >= M_pad) return;
    const int tid = (int)threadIdx.x;
    int8_t* out_i8 = X_i8 + (size_t)row * (size_t)K;

    if (row >= M) {
        if (tid == 0) amax_x[row] = 0.0f;
        for (int c = tid; c < K; c += 256) out_i8[c] = 0;
        return;
    }

    const __nv_bfloat16* x_row = X + (size_t)row * (size_t)K;
    float loc_am = 0.0f;
    for (int c = tid; c < K; c += 256) {
        loc_am = fmaxf(loc_am, fabsf(__bfloat162float(x_row[c])));
    }
    loc_am = warp_max_32(loc_am);
    __shared__ float sm[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[warp] = loc_am;
    __syncthreads();
    if (tid == 0) {
        float am = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) am = fmaxf(am, sm[w]);
        amax_x[row] = am;
        sm[0] = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if constexpr (EMIT_FP8) {
            float rsc = fmaxf(am * (1.0f / 448.0f), 1e-30f);
            x_sc_bf16_opt[row] = __float2bfloat16_rn(rsc);
            sm[1] = __frcp_rn(rsc);
        }
    }
    __syncthreads();

    const float inv_i8 = sm[0];
    const float inv_f8 = EMIT_FP8 ? sm[1] : 0.0f;
    uint8_t* fp8_row = EMIT_FP8 ? (x_fp8_opt + (size_t)row * (size_t)K) : nullptr;
    for (int c = tid; c < K; c += 256) {
        float v = __bfloat162float(x_row[c]);
        out_i8[c] = f32_to_i8_sat127_final(v * inv_i8);
        if constexpr (EMIT_FP8) {
            fp8_row[c] = (uint8_t)(cvt_f32x2_to_e4m3x2_rtn(v * inv_f8, 0.0f) & 0xFFu);
        }
    }
}

// Single-pass over w_int8 [O, I] (I % 64 == 0): finds exact row_max = max_b(w_scale_fp16[r,b])
// and rescales w_int8 into per-row W_i8 [O, I] + amax_w[O] = row_max!
__global__ __launch_bounds__(256, 4) void int8_blk64_to_int8_row_final_kernel(
    const int8_t* __restrict__ w_int8,
    const __half* __restrict__ w_scale_fp16,
    int O, int I,
    int8_t* __restrict__ W_i8,
    float* __restrict__ amax_w)
{
    const int row = (int)blockIdx.x;
    if (row >= O) return;
    const int tid = (int)threadIdx.x;
    const int nb  = I >> 6;
    const __half* sc_row = w_scale_fp16 + (size_t)row * (size_t)nb;

    float loc_max = 0.0f;
    for (int b = tid; b < nb; b += 256) {
        loc_max = fmaxf(loc_max, fabsf(__half2float(sc_row[b])));
    }
    loc_max = warp_max_32(loc_max);
    __shared__ float sm[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[warp] = loc_max;
    __syncthreads();
    if (tid == 0) {
        float rm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) rm = fmaxf(rm, sm[w]);
        amax_w[row] = rm;
        sm[0] = (rm > 0.0f) ? (1.0f / rm) : 0.0f;
    }
    __syncthreads();

    const float inv_rm = sm[0];
    const int8_t* in_r = w_int8 + (size_t)row * (size_t)I;
    int8_t* out_r      = W_i8   + (size_t)row * (size_t)I;
    const bool fast16  = ((((uintptr_t)in_r) & 15ULL) == 0ULL) && ((((uintptr_t)out_r) & 15ULL) == 0ULL);

    if (fast16) {
        const int n_vec = I >> 4; // 16 bytes per thread, 4 vecs per blk-64!
        const uint4* ip = reinterpret_cast<const uint4*>(in_r);
        uint4* op       = reinterpret_cast<uint4*>(out_r);
        for (int v = tid; v < n_vec; v += 256) {
            float ratio = __half2float(sc_row[v >> 2]) * inv_rm;
            uint4 r = ip[v];
            uint4 o;
            auto pack4 = [&](uint32_t w) -> uint32_t {
                int8_t a0 = (int8_t)(w & 0xFFu);
                int8_t a1 = (int8_t)((w >> 8) & 0xFFu);
                int8_t a2 = (int8_t)((w >> 16) & 0xFFu);
                int8_t a3 = (int8_t)((w >> 24) & 0xFFu);
                return ((uint32_t)(uint8_t)f32_to_i8_sat127_final((float)a0 * ratio))
                     | ((uint32_t)(uint8_t)f32_to_i8_sat127_final((float)a1 * ratio) << 8)
                     | ((uint32_t)(uint8_t)f32_to_i8_sat127_final((float)a2 * ratio) << 16)
                     | ((uint32_t)(uint8_t)f32_to_i8_sat127_final((float)a3 * ratio) << 24);
            };
            o.x = pack4(r.x); o.y = pack4(r.y); o.z = pack4(r.z); o.w = pack4(r.w);
            op[v] = o;
        }
    } else {
        for (int c = tid; c < I; c += 256) {
            float ratio = __half2float(sc_row[c >> 6]) * inv_rm;
            out_r[c] = f32_to_i8_sat127_final((float)in_r[c] * ratio);
        }
    }
}

// Vectorized 8-Col Coalesced Column Amax Reductions (`LDG.E.128/64 .cs`, 8x fewer load insns!)
__global__ __launch_bounds__(256, 4) void reduce_int8_blk64_col_amax_final_kernel(
    const int8_t* __restrict__ w_int8,
    const __half* __restrict__ w_scale_fp16,
    int O, int I,
    float* __restrict__ col_amax)
{
    const int b64   = (int)blockIdx.x;
    const int tid   = (int)threadIdx.x;
    const int c8    = (tid & 7) * 8;
    const int r_id  = tid >> 3; // 0..31
    const int col8  = b64 * 64 + c8;
    const int nb    = I >> 6;

    float lm[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (col8 + 8 <= I) {
        const int r_start = (int)blockIdx.y * 32 + r_id;
        const int r_str   = (int)gridDim.y * 32;
        for (int r = r_start; r < O; r += r_str) {
            float sc = fabsf(__half2float(__ldg(w_scale_fp16 + (size_t)r * (size_t)nb + (size_t)b64))) * (1.0f / 127.0f);
            uint2 raw = ld_cs_u2_final(w_int8 + (size_t)r * (size_t)I + (size_t)col8);
            const uint32_t w0 = raw.x, w1 = raw.y;
            lm[0] = fmaxf(lm[0], fabsf((float)(int8_t)(w0 & 0xFFu)) * sc);
            lm[1] = fmaxf(lm[1], fabsf((float)(int8_t)((w0 >> 8) & 0xFFu)) * sc);
            lm[2] = fmaxf(lm[2], fabsf((float)(int8_t)((w0 >> 16) & 0xFFu)) * sc);
            lm[3] = fmaxf(lm[3], fabsf((float)(int8_t)((w0 >> 24) & 0xFFu)) * sc);
            lm[4] = fmaxf(lm[4], fabsf((float)(int8_t)(w1 & 0xFFu)) * sc);
            lm[5] = fmaxf(lm[5], fabsf((float)(int8_t)((w1 >> 8) & 0xFFu)) * sc);
            lm[6] = fmaxf(lm[6], fabsf((float)(int8_t)((w1 >> 16) & 0xFFu)) * sc);
            lm[7] = fmaxf(lm[7], fabsf((float)(int8_t)((w1 >> 24) & 0xFFu)) * sc);
        }
    }
    __shared__ float sm[32][64];
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm[r_id][c8 + j] = lm[j];
    __syncthreads();
    if (tid < 64) {
        int col = b64 * 64 + tid;
        if (col < I) {
            float cm = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) cm = fmaxf(cm, sm[r][tid]);
            if (cm > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(col_amax + col), __float_as_uint(cm));
        }
    }
}

__global__ __launch_bounds__(256, 4) void reduce_bf16_col_amax_final_kernel(
    const __nv_bfloat16* __restrict__ src,
    int M, int N,
    float* __restrict__ col_amax)
{
    const int tid   = (int)threadIdx.x;
    const int c8    = (tid & 7) * 8;
    const int r_id  = tid >> 3; // 0..31
    const int col8  = (int)blockIdx.x * 64 + c8;

    float lm[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int r_start = (int)blockIdx.y * 32 + r_id;
    const int r_str   = (int)gridDim.y * 32;
    if (col8 + 8 <= N) {
        for (int r = r_start; r < M; r += r_str) {
            uint4 raw = ld_cs_u4_final(src + (size_t)r * (size_t)N + (size_t)col8);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            lm[0] = fmaxf(lm[0], fabsf(f0.x)); lm[1] = fmaxf(lm[1], fabsf(f0.y));
            lm[2] = fmaxf(lm[2], fabsf(f1.x)); lm[3] = fmaxf(lm[3], fabsf(f1.y));
            lm[4] = fmaxf(lm[4], fabsf(f2.x)); lm[5] = fmaxf(lm[5], fabsf(f2.y));
            lm[6] = fmaxf(lm[6], fabsf(f3.x)); lm[7] = fmaxf(lm[7], fabsf(f3.y));
        }
    } else if (col8 < N) {
        for (int r = r_start; r < M; r += r_str) {
            for (int j = 0; j < 8 && (col8 + j) < N; ++j) {
                lm[j] = fmaxf(lm[j], fabsf(__bfloat162float(src[(size_t)r * (size_t)N + (size_t)(col8 + j)])));
            }
        }
    }
    __shared__ float sm[32][64];
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm[r_id][c8 + j] = lm[j];
    __syncthreads();
    if (tid < 64) {
        int col = (int)blockIdx.x * 64 + tid;
        if (col < N) {
            float cm = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) cm = fmaxf(cm, sm[r][tid]);
            if (cm > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(col_amax + col), __float_as_uint(cm));
        }
    }
}

__global__ __launch_bounds__(256, 4) void reduce_fp8_row_col_amax_final_kernel(
    const uint8_t* __restrict__ x_fp8,
    const __nv_bfloat16* __restrict__ x_sc_bf16,
    int M, int N,
    float* __restrict__ col_amax)
{
    const int tid   = (int)threadIdx.x;
    const int c8    = (tid & 7) * 8;
    const int r_id  = tid >> 3; // 0..31
    const int col8  = (int)blockIdx.x * 64 + c8;

    float lm[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int r_start = (int)blockIdx.y * 32 + r_id;
    const int r_str   = (int)gridDim.y * 32;
    if (col8 + 8 <= N) {
        for (int r = r_start; r < M; r += r_str) {
            float sc = fabsf(__bfloat162float(__ldg(x_sc_bf16 + r)));
            uint2 raw = ld_cs_u2_final(x_fp8 + (size_t)r * (size_t)N + (size_t)col8);
            float2 f0 = e4m3x2_to_f32x2_dev((uint16_t)(raw.x & 0xFFFFu));
            float2 f1 = e4m3x2_to_f32x2_dev((uint16_t)(raw.x >> 16));
            float2 f2 = e4m3x2_to_f32x2_dev((uint16_t)(raw.y & 0xFFFFu));
            float2 f3 = e4m3x2_to_f32x2_dev((uint16_t)(raw.y >> 16));
            lm[0] = fmaxf(lm[0], fabsf(f0.x) * sc); lm[1] = fmaxf(lm[1], fabsf(f0.y) * sc);
            lm[2] = fmaxf(lm[2], fabsf(f1.x) * sc); lm[3] = fmaxf(lm[3], fabsf(f1.y) * sc);
            lm[4] = fmaxf(lm[4], fabsf(f2.x) * sc); lm[5] = fmaxf(lm[5], fabsf(f2.y) * sc);
            lm[6] = fmaxf(lm[6], fabsf(f3.x) * sc); lm[7] = fmaxf(lm[7], fabsf(f3.y) * sc);
        }
    } else if (col8 < N) {
        for (int r = r_start; r < M; r += r_str) {
            float sc = fabsf(__bfloat162float(__ldg(x_sc_bf16 + r)));
            for (int j = 0; j < 8 && (col8 + j) < N; ++j) {
                lm[j] = fmaxf(lm[j], fabsf(e4m3_to_f32_dev(x_fp8[(size_t)r * (size_t)N + (size_t)(col8 + j)])) * sc);
            }
        }
    }
    __shared__ float sm[32][64];
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm[r_id][c8 + j] = lm[j];
    __syncthreads();
    if (tid < 64) {
        int col = (int)blockIdx.x * 64 + tid;
        if (col < N) {
            float cm = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) cm = fmaxf(cm, sm[r][tid]);
            if (cm > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(col_amax + col), __float_as_uint(cm));
        }
    }
}

// 64x64 Bank-Conflict-Free SMEM Transpose + Per-Col INT8 Quant (`int8_t sm_q[64][65]`, 0 bank conflicts, `STG.E.128 .cs`!)
__device__ __forceinline__ void store_transposed_64x64_i8_final(
    const int8_t sm_q[64][65],
    int8_t* __restrict__ out_t,
    int r0, int c0, int R_pad, int C)
{
    const int tid   = (int)threadIdx.x;
    const int c_loc = tid >> 2;         // 0..63 (output row!)
    const int r16   = (tid & 3) * 16;   // 0, 16, 32, 48 (output col!)
    const int c_g   = c0 + c_loc;
    const int r_g   = r0 + r16;
    if (c_g < C && r_g < R_pad) {
        uint32_t w[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int k = r16 + g * 4;
            w[g] = ((uint32_t)(uint8_t)sm_q[k + 0][c_loc])
                 | ((uint32_t)(uint8_t)sm_q[k + 1][c_loc] << 8)
                 | ((uint32_t)(uint8_t)sm_q[k + 2][c_loc] << 16)
                 | ((uint32_t)(uint8_t)sm_q[k + 3][c_loc] << 24);
        }
        st_cs_u4_final(out_t + (size_t)c_g * (size_t)R_pad + (size_t)r_g, make_uint4(w[0], w[1], w[2], w[3]));
    }
}

__global__ __launch_bounds__(256, 4) void int8_blk64_transpose_int8_final_kernel(
    const int8_t* __restrict__ w_int8,
    const __half* __restrict__ w_scale_fp16,
    const float* __restrict__ col_amax,
    int O, int O_pad, int I,
    int8_t* __restrict__ W_t_i8) // [I, O_pad]
{
    alignas(16) __shared__ int8_t sm_q[64][65];
    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int b64   = bx;
    const int o0    = by * 64;
    const int i0    = b64 * 64;
    const int c_loc = (int)threadIdx.x & 63;
    const int r_id  = (int)threadIdx.x >> 6;
    const int col   = i0 + c_loc;
    const int nb    = I >> 6;

    const float am    = (col < I) ? __ldg(col_amax + col) : 0.0f;
    const float inv_c = (am > 0.0f) ? (1.0f / am) : 0.0f;

    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int r_loc = it * 4 + r_id;
        const int r_g   = o0 + r_loc;
        int8_t qv = 0;
        if (r_g < O && col < I) {
            float ratio = __half2float(__ldg(w_scale_fp16 + (size_t)r_g * (size_t)nb + (size_t)b64)) * inv_c;
            qv = f32_to_i8_sat127_final((float)__ldg(w_int8 + (size_t)r_g * (size_t)I + (size_t)col) * ratio);
        }
        sm_q[r_loc][c_loc] = qv;
    }
    __syncthreads();
    store_transposed_64x64_i8_final(sm_q, W_t_i8, o0, i0, O_pad, I);
}

__global__ __launch_bounds__(256, 4) void bf16_transpose_int8_col_final_kernel(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ col_amax,
    int M, int M_pad, int N,
    int8_t* __restrict__ dst_t) // [N, M_pad]
{
    alignas(16) __shared__ int8_t sm_q[64][65];
    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int c0    = bx * 64;
    const int m0    = by * 64;
    const int c_loc = (int)threadIdx.x & 63;
    const int r_id  = (int)threadIdx.x >> 6;
    const int col   = c0 + c_loc;

    const float am    = (col < N) ? __ldg(col_amax + col) : 0.0f;
    const float inv_c = (am > 0.0f) ? (127.0f / am) : 0.0f;

    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int r_loc = it * 4 + r_id;
        const int m_g   = m0 + r_loc;
        int8_t qv = 0;
        if (m_g < M && col < N) {
            uint16_t raw = ld_cs_u16_final(src + (size_t)m_g * (size_t)N + (size_t)col);
            qv = f32_to_i8_sat127_final(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw)) * inv_c);
        }
        sm_q[r_loc][c_loc] = qv;
    }
    __syncthreads();
    store_transposed_64x64_i8_final(sm_q, dst_t, m0, c0, M_pad, N);
}

__global__ __launch_bounds__(256, 4) void fp8_row_transpose_int8_col_final_kernel(
    const uint8_t* __restrict__ x_fp8,
    const __nv_bfloat16* __restrict__ x_sc_bf16,
    const float* __restrict__ col_amax,
    int M, int M_pad, int N,
    int8_t* __restrict__ dst_t) // [N, M_pad]
{
    alignas(16) __shared__ int8_t sm_q[64][65];
    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int c0    = bx * 64;
    const int m0    = by * 64;
    const int c_loc = (int)threadIdx.x & 63;
    const int r_id  = (int)threadIdx.x >> 6;
    const int col   = c0 + c_loc;

    const float am    = (col < N) ? __ldg(col_amax + col) : 0.0f;
    const float inv_c = (am > 0.0f) ? (127.0f / am) : 0.0f;

    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int r_loc = it * 4 + r_id;
        const int m_g   = m0 + r_loc;
        int8_t qv = 0;
        if (m_g < M && col < N) {
            float sc = __bfloat162float(__ldg(x_sc_bf16 + m_g));
            float v  = e4m3_to_f32_dev(x_fp8[(size_t)m_g * (size_t)N + (size_t)col]) * sc;
            qv = f32_to_i8_sat127_final(v * inv_c);
        }
        sm_q[r_loc][c_loc] = qv;
    }
    __syncthreads();
    store_transposed_64x64_i8_final(sm_q, dst_t, m0, c0, M_pad, N);
}

// Vectorized 8-Elem (`2 x LDG.E.128 .cs` -> `STG.E.128`) INT32 Outer-Vector Rescale Epilogue!
template <bool OUT_BF16, bool ADD_BETA>
__global__ __launch_bounds__(256, 4) void int32_outer_scale_epilogue_final_kernel(
    const int32_t* __restrict__ acc_i32, // [strip_m, N]
    const float* __restrict__ amax_a,    // [strip_m] (already offset by m0)
    const float* __restrict__ amax_b,    // [N]
    void* __restrict__ out_ptr,          // [strip_m, N] (already offset by m0 * N)
    int strip_m, int N)
{
    constexpr float kInv127Sq = (1.0f / 127.0f) * (1.0f / 127.0f);
    const int n8 = N >> 3;
    const uint64_t total8 = (uint64_t)strip_m * (uint64_t)n8;
    const uint64_t gid    = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    const uint64_t gstr   = (uint64_t)gridDim.x * 256ULL;

    const float4* b4 = reinterpret_cast<const float4*>(amax_b);

    for (uint64_t idx = gid; idx < total8; idx += gstr) {
        const int r  = (int)(idx / (uint64_t)n8);
        const int c8 = (int)(idx - (uint64_t)r * (uint64_t)n8);
        const float sa = __ldg(amax_a + r) * kInv127Sq;
        const float4 b0 = __ldg(b4 + (c8 << 1));
        const float4 b1 = __ldg(b4 + (c8 << 1) + 1);

        const int32_t* ap = acc_i32 + (idx << 3);
        const int4 a0 = ld_cs_i4_final(ap);
        const int4 a1 = ld_cs_i4_final(ap + 4);

        float v0 = (float)a0.x * (sa * b0.x);
        float v1 = (float)a0.y * (sa * b0.y);
        float v2 = (float)a0.z * (sa * b0.z);
        float v3 = (float)a0.w * (sa * b0.w);
        float v4 = (float)a1.x * (sa * b1.x);
        float v5 = (float)a1.y * (sa * b1.y);
        float v6 = (float)a1.z * (sa * b1.z);
        float v7 = (float)a1.w * (sa * b1.w);

        if constexpr (OUT_BF16) {
            uint4* op = reinterpret_cast<uint4*>(out_ptr);
            if constexpr (ADD_BETA) {
                uint4 prev = op[idx];
                float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&prev.x));
                float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&prev.y));
                float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&prev.z));
                float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&prev.w));
                v0 += p0.x; v1 += p0.y; v2 += p1.x; v3 += p1.y;
                v4 += p2.x; v5 += p2.y; v6 += p3.x; v7 += p3.y;
            }
            uint4 o4;
            *reinterpret_cast<__nv_bfloat162*>(&o4.x) = __float22bfloat162_rn(make_float2(v0, v1));
            *reinterpret_cast<__nv_bfloat162*>(&o4.y) = __float22bfloat162_rn(make_float2(v2, v3));
            *reinterpret_cast<__nv_bfloat162*>(&o4.z) = __float22bfloat162_rn(make_float2(v4, v5));
            *reinterpret_cast<__nv_bfloat162*>(&o4.w) = __float22bfloat162_rn(make_float2(v6, v7));
            if constexpr (ADD_BETA) {
                // Keep dx_qk L2-hot for immediately following fp8_saved_rmsnorm_bwd_add!
                op[idx] = o4;
            } else {
                st_cs_u4_final(op + idx, o4);
            }
        } else {
            float4* op = reinterpret_cast<float4*>(out_ptr);
            const uint64_t oidx = idx << 1;
            if constexpr (ADD_BETA) {
                float4 prev0 = op[oidx];
                float4 prev1 = op[oidx + 1];
                v0 += prev0.x; v1 += prev0.y; v2 += prev0.z; v3 += prev0.w;
                v4 += prev1.x; v5 += prev1.y; v6 += prev1.z; v7 += prev1.w;
            }
            op[oidx]     = make_float4(v0, v1, v2, v3);
            op[oidx + 1] = make_float4(v4, v5, v6, v7);
        }
    }
}

// =============================================================================
// 4. Runtime libcublasLt.so.13 `IMMA.16832` INT8 Backend (ZERO Persistent Workspace!)
// =============================================================================

namespace {

struct ImmaInt8KeyFinal {
    int M, N, K;
    bool operator==(const ImmaInt8KeyFinal& o) const { return M == o.M && N == o.N && K == o.K; }
};

struct ImmaInt8KeyHashFinal {
    size_t operator()(const ImmaInt8KeyFinal& k) const {
        size_t h = (size_t)k.M * 2654435761ULL;
        h ^= (size_t)k.N * 2246822519ULL + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.K * 3266489917ULL + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct CublasLt13ImmaInt8ContextFinal {
    std::unordered_map<ImmaInt8KeyFinal, MxFp8PlanFinal, ImmaInt8KeyHashFinal> cache;
    std::mutex mu;
};

static CublasLt13ImmaInt8ContextFinal g_imma_final;

} // namespace
