#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused final Phase 4.4 CE Backward NVFP4 + RHT-16 Kernels
//   1. `reduce_bf16_max_to_sdec_final_kernel`: 128-bit vectorized deterministic max(|H|) -> 4.0/2688 s_dec_h.
//   2. `int8_blk64_to_mxfp8_row_and_rht16_nvfp4_col_final_kernel`: Single read of INT8 blk-64 W[v0:v1] ->
//      exact MXFP8 W_row [v_len_pad, D] (exact ce_recomp!) + RHT-16 Unbiased SR NVFP4 W_col [D, v_len_pad/2]!
//   3. `bf16_to_mxfp8_row_and_rht16_nvfp4_col_final_kernel`: Single read of BF16 H[s:e] ->
//      exact MXFP8 H_row [ct_pad, D] + RHT-16 Unbiased SR NVFP4 H_col [D, ct_pad/2]!
//   4. `ce_chunk_split_onehot_rht16_nvfp4_final_kernel`: Target-Masked Split-One-Hot (#381 exact
//      onehot_coeff = pv[j] - scale) -> RHT-16 Unbiased SR NVFP4 P_row (0.25*scale/2688) & P_col (4.0*scale/2688)
//      + fused device alpha_dh / alpha_dw pre-multiplication (0 extra launches, 0 host syncs!).

__global__ __launch_bounds__(256, 4) void reduce_bf16_max_to_sdec_final_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int64_t* __restrict__ targets,
    int T, int D, int V, int64_t ignore_index,
    float* __restrict__ out_sdec)
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float loc_max = 0.0f;
    const bool fast_vec = ((D & 7) == 0) && ((((uintptr_t)src) & 15ULL) == 0ULL);
    const int d_vec = D >> 3;
    for (int row = (int)blockIdx.x; row < T; row += (int)gridDim.x) {
        if (targets != nullptr) {
            const int64_t t_r = targets[row];
            if (t_r == ignore_index || t_r < 0 || t_r >= (int64_t)V) continue;
        }
        const __nv_bfloat16* rptr = src + (size_t)row * (size_t)D;
        if (fast_vec) {
            const uint4* vptr = reinterpret_cast<const uint4*>(rptr);
            for (int c = tid; c < d_vec; c += 256) {
                uint4 r = vptr[c];
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.w));
                float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
                loc_max = fmaxf(loc_max, fmaxf(m0, m1));
            }
        } else {
            for (int c = tid; c < D; c += 256) {
                loc_max = fmaxf(loc_max, fabsf(__bfloat162float(rptr[c])));
            }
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
        if (gmax > 0.0f) {
            float sd = gmax * (4.0f / 2688.0f);
            atomicMax(reinterpret_cast<unsigned int*>(out_sdec), __float_as_uint(sd));
        }
    }
}

// Kernel 25A: Single read of INT8 blk-64 w_int8[v0:v1] ->
//   Phase 1: exact MXFP8 W_row [v_len_pad, D] (for exact ce_recomp_mxfp8!)
//   Phase 2: RHT-16 (along V) Unbiased SR NVFP4 W_col [D, v_len_pad/2] + UE4M3 SWIZZLE_32_4_4 (for OMMA.SF ce_dh!)
__global__ __launch_bounds__(256, 4) void int8_blk64_to_mxfp8_row_and_rht16_nvfp4_col_final_kernel(
    const int8_t* __restrict__ w_int8,      // [v_len, D]
    const __half* __restrict__ w_scale_fp16,// [v_len, D/64]
    const float* __restrict__ d_w_col_sdec, // scalar FP32 (4.0 * max(w_sc) / 2688.0)
    uint8_t* __restrict__ W_row_fp8,        // [v_len_pad, D] E4M3
    uint8_t* __restrict__ W_row_sf,         // [R_pad_v, C_pad_d] UE8M0 SWIZZLE_32_4_4
    uint8_t* __restrict__ W_col_q,          // [D, v_len_pad/2] E2M1
    uint8_t* __restrict__ W_col_sf,         // [R_pad_d, C_pad_v_nv] UE4M3 SWIZZLE_32_4_4
    int v_len, int v_len_pad, int D, int C_pad_d, int C_pad_v_nv,
    uint32_t col_rng_key,
    const uint32_t* __restrict__ d_rng_step)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][64];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    col_rng_key ^= step_xor;

    const float s_dec_col  = *d_w_col_sdec;
    const bool  zero_col   = !(s_dec_col > 0.0f);
    const float inv_s_col  = zero_col ? 0.0f : __frcp_rn(fmaxf(s_dec_col, 1e-38f));
    const float inv_6s_col = inv_s_col * (1.0f / 6.0f);

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int v0_t = by * 64;
    const int d0_t = bx * 64;
    const int tid    = (int)threadIdx.x;
    const int c8     = (tid & 7) * 8;
    const int r_base = tid >> 3;
    const int nb64   = D >> 6;
    constexpr float kInv127 = 1.0f / 127.0f;

    // Phase 1: Dequant 64x64 tile (exact zero-pad for v_row >= v_len!) -> SMEM + exact MXFP8 W_row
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

    // Phase 2: RHT-16 (along V) Unbiased SR NVFP4 emitter -> W_col_q [D, v_len_pad/2] & W_col_sf
    emit_col_rht16_nvfp4_sr_final(
        smem_bf, col_pack, sf_pack, v0_t, d0_t, v_len_pad, D, C_pad_v_nv,
        zero_col, inv_s_col, inv_6s_col, W_col_q, W_col_sf, col_rng_key);
}

// Kernel 25B: Single read of BF16 h_c [ct, D] ->
//   Phase 1: exact MXFP8 H_row [ct_pad, D] (for exact ce_recomp_mxfp8!)
//   Phase 2: RHT-16 (along ct) Unbiased SR NVFP4 H_col [D, ct_pad/2] + UE4M3 SWIZZLE_32_4_4 (for OMMA.SF ce_dw!)
//   Masked rows (targets[row] == ignore_index || < 0 || >= V) are zeroed so masked activations NEVER perturb RHT-16 H_col!
__global__ __launch_bounds__(256, 4) void bf16_to_mxfp8_row_and_rht16_nvfp4_col_final_kernel(
    const __nv_bfloat16* __restrict__ h_c,  // [ct, D]
    const int64_t* __restrict__ targets,    // [ct] (or nullptr)
    int V, int64_t ignore_index,
    const float* __restrict__ d_h_col_sdec, // scalar FP32 (4.0 * max(|H_valid|) / 2688.0)
    uint8_t* __restrict__ H_row_fp8,        // [ct_pad, D] E4M3
    uint8_t* __restrict__ H_row_sf,         // [R_pad_ct, C_pad_d] UE8M0 SWIZZLE_32_4_4
    uint8_t* __restrict__ H_col_q,          // [D, ct_pad/2] E2M1
    uint8_t* __restrict__ H_col_sf,         // [R_pad_d, C_pad_ct_nv] UE4M3 SWIZZLE_32_4_4
    int ct, int ct_pad, int D, int C_pad_d, int C_pad_ct_nv,
    uint32_t col_rng_key,
    const uint32_t* __restrict__ d_rng_step)
{
    alignas(16) __shared__ __nv_bfloat16 smem_bf[64][64];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    col_rng_key ^= step_xor;

    const float s_dec_col  = *d_h_col_sdec;
    const bool  zero_col   = !(s_dec_col > 0.0f);
    const float inv_s_col  = zero_col ? 0.0f : __frcp_rn(fmaxf(s_dec_col, 1e-38f));
    const float inv_6s_col = inv_s_col * (1.0f / 6.0f);

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0 = by * 64;
    const int d0 = bx * 64;
    const int tid    = (int)threadIdx.x;
    const int c8     = (tid & 7) * 8;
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

    // Phase 2: RHT-16 (along ct) Unbiased SR NVFP4 emitter -> H_col_q [D, ct_pad/2] & H_col_sf
    emit_col_rht16_nvfp4_sr_final(
        smem_bf, col_pack, sf_pack, m0, d0, ct_pad, D, C_pad_ct_nv,
        zero_col, inv_s_col, inv_6s_col, H_col_q, H_col_sf, col_rng_key);
}

// Kernel 25C: Target-Masked Split-One-Hot Softmax (#381 exact!) ->
//   Dual RHT-16 Unbiased SR NVFP4 P_row [ct_pad, v_len_pad/2] & P_col [v_len_pad, ct_pad/2]
//   Exact analytical RHT-16 bounds (#400 Guard A):
//     - P_row (along V): sum_j p_j <= 1 => |(R16 p)_k| <= 0.25 * |scale|  (4x tighter UE4M3, 0 clipping!)
//     - P_col (along ct): sum_t p_t <= 16 => |(R16 p)_k| <= 4.0 * |scale| (0 clipping even on repeated tokens!)
template <bool EMIT_COL>
__global__ __launch_bounds__(256, 4) void ce_chunk_split_onehot_rht16_nvfp4_final_kernel(
    const __nv_bfloat16* __restrict__ logits_v, // [ct_pad, v_len_pad]
    const int64_t* __restrict__ targets,        // [ct]
    const float* __restrict__ lse_slice,        // [ct]
    const float* __restrict__ d_grad_out,       // scalar FP32
    const float* __restrict__ d_w_col_sdec,     // scalar FP32 (for fused alpha_dh!)
    const float* __restrict__ d_h_col_sdec,     // scalar FP32 (for fused alpha_dw, if EMIT_COL)
    const float* __restrict__ d_inv_valid,      // scalar FP32 (1/valid_count or 0)
    int ct, int ct_pad, int v0, int v_len, int v_len_pad, int V, int64_t ignore_index,
    int C_pad_v_nv, int C_pad_ct_nv,
    float* __restrict__ onehot_coeff,           // [ct] FP32
    float* __restrict__ alpha_dh_out,           // scalar FP32 (s_dec_p_row * s_dec_w_col)
    float* __restrict__ alpha_dw_out,           // scalar FP32 (s_dec_p_col * s_dec_h_col)
    uint8_t* __restrict__ P_row_q,              // [ct_pad, v_len_pad/2] E2M1
    uint8_t* __restrict__ P_row_sf,             // [R_pad_ct, C_pad_v_nv] UE4M3 SWIZZLE_32_4_4
    uint8_t* __restrict__ P_col_q,              // [v_len_pad, ct_pad/2] E2M1
    uint8_t* __restrict__ P_col_sf,             // [R_pad_v, C_pad_ct_nv] UE4M3 SWIZZLE_32_4_4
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

    const float scale       = (*d_grad_out) * (*d_inv_valid);
    const float abs_scale   = fabsf(scale);
    const bool  zero_p      = !(abs_scale > 0.0f);
    const float s_dec_p_row = abs_scale * (0.25f / 2688.0f);
    const float s_dec_p_col = abs_scale * (4.0f  / 2688.0f);
    const float inv_s_row   = zero_p ? 0.0f : __frcp_rn(fmaxf(s_dec_p_row, 1e-38f));
    const float inv_6s_row  = inv_s_row * (1.0f / 6.0f);
    const float inv_s_col   = zero_p ? 0.0f : __frcp_rn(fmaxf(s_dec_p_col, 1e-38f));
    const float inv_6s_col  = inv_s_col * (1.0f / 6.0f);

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        if (alpha_dh_out != nullptr) {
            *alpha_dh_out = s_dec_p_row * (*d_w_col_sdec);
        }
        if constexpr (EMIT_COL) {
            if (alpha_dw_out != nullptr && d_h_col_sdec != nullptr) {
                *alpha_dw_out = s_dec_p_col * (*d_h_col_sdec);
            }
        }
    }

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int m0      = by * 64;
    const int v_tile0 = bx * 64;
    const int tid      = (int)threadIdx.x;
    const int c8       = (tid & 7) * 8;
    const int r_base   = tid >> 3;
    const int half_idx = tid & 1;
    const int v_sf_blks = v_len_pad >> 4;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r_loc  = it * 32 + r_base;
        const int row    = m0 + r_loc;
        const int v_col  = v_tile0 + c8;
        const int c8_swz = c8 ^ (((r_loc >> 4) & 3) * 8);

        float pv[8];
        const int64_t tgt_raw = (row < ct) ? targets[row] : ignore_index;
        const bool is_valid = (row < ct) && (tgt_raw != ignore_index) && (tgt_raw >= 0) && (tgt_raw < (int64_t)V);
        if (is_valid && v_col < v_len) {
            const float lse_r = lse_slice[row];
            const int64_t tgt_local = tgt_raw - (int64_t)v0;
            const __nv_bfloat16* lptr = logits_v + (size_t)row * (size_t)v_len_pad + (size_t)v_col;
            if ((v_col + 7) < v_len) {
                uint4 raw = *reinterpret_cast<const uint4*>(lptr);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
                pv[0] = __expf(f0.x - lse_r) * scale; pv[1] = __expf(f0.y - lse_r) * scale;
                pv[2] = __expf(f1.x - lse_r) * scale; pv[3] = __expf(f1.y - lse_r) * scale;
                pv[4] = __expf(f2.x - lse_r) * scale; pv[5] = __expf(f2.y - lse_r) * scale;
                pv[6] = __expf(f3.x - lse_r) * scale; pv[7] = __expf(f3.y - lse_r) * scale;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    pv[j] = ((v_col + j) < v_len) ? (__expf(__bfloat162float(lptr[j]) - lse_r) * scale) : 0.0f;
                }
            }
            // Exact #381 target masking (compile-time unrolled -> 0 local stack!):
            // stores exact FP32 (p_tgt - 1.0) * scale and zeros target entry BEFORE RHT-16!
            if (tgt_local >= (int64_t)v_col && tgt_local < (int64_t)(v_col + 8)) {
                int tj = (int)(tgt_local - (int64_t)v_col);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j == tj) {
                        onehot_coeff[row] = pv[j] - scale;
                        pv[j] = 0.0f;
                    }
                }
            }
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

        // Phase 1: In-warp RHT-16 (along V) + Unbiased SR NVFP4 P_row
        rht16_pair8_inwarp_final(pv, half_idx);
        float amax8 = fmaxf(
            fmaxf(fmaxf(fabsf(pv[0]), fabsf(pv[1])), fmaxf(fabsf(pv[2]), fabsf(pv[3]))),
            fmaxf(fmaxf(fabsf(pv[4]), fabsf(pv[5])), fmaxf(fabsf(pv[6]), fabsf(pv[7]))));
        float amax16 = fmaxf(amax8, __shfl_xor_sync(0xFFFFFFFFu, amax8, 1));
        uint8_t d_byte = zero_p ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_6s_row);
        float d_tilde  = cvt_ue4m3_to_f32(d_byte);
        float m_b      = (d_tilde > 0.0f && !zero_p) ? (inv_s_row * __frcp_rn(d_tilde)) : 0.0f;

        if (row < ct_pad && v_col < v_len_pad) {
            uint32_t qbase = ((uint32_t)row * (uint32_t)v_len_pad + (uint32_t)v_col) >> 2;
            uint32_t r0 = fmix32_final(row_rng_key ^ ((qbase + 0u) * 0x9E3779B9u));
            uint32_t r1 = fmix32_final(row_rng_key ^ ((qbase + 1u) * 0x9E3779B9u));
            uint32_t out4 = pack4_sr8_e2m1_final(pv[0]*m_b, pv[1]*m_b, pv[2]*m_b, pv[3]*m_b, r0)
                          | (pack4_sr8_e2m1_final(pv[4]*m_b, pv[5]*m_b, pv[6]*m_b, pv[7]*m_b, r1) << 16);
            *reinterpret_cast<uint32_t*>(P_row_q + (size_t)row * (size_t)(v_len_pad >> 1) + (size_t)(v_col >> 1)) = out4;
            if ((tid & 1) == 0) {
                P_row_sf[swizzle_32_4_4_offset_final(row, v_col >> 4, C_pad_v_nv)] = d_byte;
                if ((v_col + 16) == v_len_pad) {
                    for (int c = v_sf_blks; c < C_pad_v_nv; ++c) {
                        P_row_sf[swizzle_32_4_4_offset_final(row, c, C_pad_v_nv)] = 0u;
                    }
                }
            }
        }
    }

    if constexpr (EMIT_COL) {
        __syncthreads();
        // Phase 2: RHT-16 (along ct) Unbiased SR NVFP4 emitter -> P_col_q [v_len_pad, ct_pad/2] & P_col_sf
        emit_col_rht16_nvfp4_sr_final(
            smem_bf, col_pack, sf_pack, m0, v_tile0, ct_pad, v_len_pad, C_pad_ct_nv,
            zero_p, inv_s_col, inv_6s_col, P_col_q, P_col_sf, col_rng_key);
    }
}
