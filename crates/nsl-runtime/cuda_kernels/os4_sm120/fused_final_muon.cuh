#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v29 Zero-Master-Weight PrecondQMCMuonHybrid Kernels
//   - Phase 1: `mt_muon_momentum_pack_final_kernel<TRANSPOSED>`
//       De-rotates RHT-64 INT8/64 dW (or loads BF16 dW for ExemptInt8/BF16), applies global *d_clip_s,
//       updates INT8 blk-64 Nesterov momentum m_q/m_sc (8.25 EBPP, SplitMix32 SR, ZERO v/s!),
//       emits BF16 Nesterov g_nest = g + beta * m_new into contiguous [K, min(R,C), max(R,C)]
//       (bank-free 64x64 SMEM transpose if R > C), and emits 0-atomic partial norm_sq!
//   - Norm + Scale: `mt_muon_norm_reduce_final_kernel` + `mt_muon_scale_x_final_kernel` (0 atomics!)
//   - Phase 2: Epilogue-fused batched 5-step Jordan/Keller NS5 via cublasGemmStridedBatchedEx
//       (in fused_final_binding.cpp, strictly <= 48 MiB transient scratchpad!)
//   - Phase 3: `mt_muon_weight_update_final_kernel<TRANSPOSED>`
//       Reads ortho from [K, min(R,C), max(R,C)] (bank-free 64x64 SMEM un-transpose if R > C),
//       applies decoupled WD + -(lr_muon * 0.2 * sqrt(max(R,C))) * ortho, updates FP16 scale via
//       exact _fp16_k2_top_mean_scale_update (pin >= 0.996), and writes OS4_B32_16 / INT8/64 / BF16
//       directly via Golden-Ratio QMC-SR (ZERO FP32 master weights!).

struct alignas(16) MuonMatDescFINAL {
    void*          w_ptr;       // is_exempt=0: uint8_t* w_packed; 1: int8_t* w_int8; 2: __nv_bfloat16* w_bf16
    void*          w_scale;     // is_exempt=0/1: __half* w_scale_fp16; 2: nullptr
    const void*    dw_q;        // is_exempt=0: const int8_t* dw_q_int8; 1/2: const __nv_bfloat16* dw_bf16
    const void*    dw_sc;       // is_exempt=0: const __nv_bfloat16* dw_sc_bf16; 1/2: nullptr
    int8_t*        m_q;         // int8_t[R * C] (blk-64 along C)
    __nv_bfloat16* m_sc;        // __nv_bfloat16[R * (C / 64)]
    uint32_t       layer_seed;
    int32_t        has_state;   // 0 on cold start, 1 otherwise
    int32_t        is_exempt;   // 0 = Sub4BitLinear, 1 = ExemptInt8Linear, 2 = BF16 2D Linear
    int32_t        _pad;
};
static_assert(sizeof(MuonMatDescFINAL) == 64, "MuonMatDescFINAL must be 64 bytes");

// Helper: process one 64-elem row block (half-warp = 16 lanes x 4 elems) for Phase 1
// MUST be called by all 32 lanes of a warp unconditionally so __shfl_xor_sync(0xFFFFFFFFu, ...) stays converged!
static __device__ __forceinline__ void muon_phase1_blk64_final(
    const MuonMatDescFINAL& d,
    int row, int cb, int R, int nb_c, int C,
    int lane, float clip_s, float beta, uint32_t seed_m,
    __nv_bfloat16 out_bf[4], float& sq_acc)
{
    const bool valid = (row < R);
    const int lane_h = lane & 15;
    const uint64_t blk_idx = valid ? ((uint64_t)row * (uint64_t)nb_c + (uint64_t)cb) : 0ULL;
    const uint64_t elem0   = valid ? ((uint64_t)row * (uint64_t)C + (uint64_t)(cb << 6) + (uint64_t)(lane_h << 2)) : 0ULL;
    const float kInv127 = 1.0f / 127.0f;

    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (d.is_exempt == 0) {
        if (valid) {
            const uint32_t raw_dw = ld_cs_u32_final(reinterpret_cast<const uint8_t*>(d.dw_q) + elem0);
            const float dw_sc_val = __fmul_rn(__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(d.dw_sc)[blk_idx]), kInv127);
            g[0] = __fmul_rn((float)(int8_t)(raw_dw & 0xFFu), dw_sc_val);
            g[1] = __fmul_rn((float)(int8_t)((raw_dw >> 8) & 0xFFu), dw_sc_val);
            g[2] = __fmul_rn((float)(int8_t)((raw_dw >> 16) & 0xFFu), dw_sc_val);
            g[3] = __fmul_rn((float)(int8_t)((raw_dw >> 24) & 0xFFu), dw_sc_val);
        }
        // Unconditional half-warp inverse RHT-64 (0xFFFFFFFFu converged!)
        inv_rht64_halfwarp_reg(g, lane);
    } else {
        if (valid) {
            const uint2 raw_bf = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(d.dw_q) + elem0);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_bf.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_bf.y));
            g[0] = f0.x; g[1] = f0.y; g[2] = f1.x; g[3] = f1.y;
        }
    }

    float m_new[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float am4 = 0.0f;
    if (valid) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) g[t] = __fmul_rn(g[t], clip_s);

        if (d.has_state) {
            const uint32_t raw_m = ld_cs_u32_final(reinterpret_cast<const uint8_t*>(d.m_q) + elem0);
            const float m_sc_val = __fmul_rn(__bfloat162float(d.m_sc[blk_idx]), kInv127);
            float mo0 = __fmul_rn((float)(int8_t)(raw_m & 0xFFu), m_sc_val);
            float mo1 = __fmul_rn((float)(int8_t)((raw_m >> 8) & 0xFFu), m_sc_val);
            float mo2 = __fmul_rn((float)(int8_t)((raw_m >> 16) & 0xFFu), m_sc_val);
            float mo3 = __fmul_rn((float)(int8_t)((raw_m >> 24) & 0xFFu), m_sc_val);
            m_new[0] = __fadd_rn(__fmul_rn(beta, mo0), g[0]);
            m_new[1] = __fadd_rn(__fmul_rn(beta, mo1), g[1]);
            m_new[2] = __fadd_rn(__fmul_rn(beta, mo2), g[2]);
            m_new[3] = __fadd_rn(__fmul_rn(beta, mo3), g[3]);
        } else {
            m_new[0] = g[0]; m_new[1] = g[1]; m_new[2] = g[2]; m_new[3] = g[3];
        }
        am4 = fmaxf(fmaxf(fabsf(m_new[0]), fabsf(m_new[1])), fmaxf(fabsf(m_new[2]), fabsf(m_new[3])));
    }

    // Half-warp amax for INT8 blk-64 momentum quantization (unconditional for full-warp shfl!)
    const float amax_m = halfwarp_max_16(am4);
    if (valid) {
        const __nv_bfloat16 m_sc_new = ceil_bf16_scale_dev(amax_m);
        if (lane_h == 0) d.m_sc[blk_idx] = m_sc_new;
        const float eff_m = __bfloat162float(m_sc_new);
        const float inv_m = (eff_m > 0.0f) ? __fmul_rn(127.0f, __frcp_rn(fmaxf(eff_m, 1e-38f))) : 0.0f;

        uint32_t packed_m = 0u;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float u_m = __fmul_rn((float)(fmix32(seed_m ^ (uint32_t)(elem0 + (uint64_t)t)) >> 8), 1.0f / 16777216.0f);
            float qi = clamp_nan_safe(floorf(__fadd_rn(__fmul_rn(m_new[t], inv_m), u_m)), -127.0f, 127.0f);
            int8_t q8 = (int8_t)((int)qi);
            packed_m |= ((uint32_t)(uint8_t)q8) << (t * 8);

            float gn = __fadd_rn(g[t], __fmul_rn(beta, m_new[t]));
            __nv_bfloat16 gn_bf = __float2bfloat16_rn(gn);
            out_bf[t] = gn_bf;
            float gn_q = __bfloat162float(gn_bf);
            sq_acc = __fadd_rn(sq_acc, __fmul_rn(gn_q, gn_q));
        }
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(d.m_q) + elem0) = packed_m;
    } else {
        out_bf[0] = __float2bfloat16_rn(0.0f);
        out_bf[1] = __float2bfloat16_rn(0.0f);
        out_bf[2] = __float2bfloat16_rn(0.0f);
        out_bf[3] = __float2bfloat16_rn(0.0f);
    }
}

// Phase 1A: Non-Transposed (R <= C -> X_buf[K, R, C])
__global__ __launch_bounds__(256, 4) void mt_muon_momentum_pack_notrans_final_kernel(
    const MuonMatDescFINAL* __restrict__ descs,
    int K, int R, int C, int tiles_per_mat,
    const OptHParamsFINAL* __restrict__ d_hp,
    const float* __restrict__ d_clip_s,
    float beta,
    __nv_bfloat16* __restrict__ X_buf,
    float* __restrict__ norm_sq_part)
{
    const int k = (int)blockIdx.y;
    if (k >= K) return;
    const int tile_id = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw   = tid >> 4;
    const int lane_h = lane & 15;

    const MuonMatDescFINAL d = descs[k];
    const float clip_s = *d_clip_s;
    const uint32_t seed_m = fmix32(d.layer_seed ^ d_hp->iid_step_key ^ 0x517CC1B7u);
    const int nb_c = C >> 6;
    const int total_blks = R * nb_c;
    const size_t mat_stride = (size_t)R * (size_t)C;
    __nv_bfloat16* x_mat = X_buf + (size_t)k * mat_stride;

    float sq_acc = 0.0f;
    const int step_blks = tiles_per_mat * 16;
    for (int blk_base = tile_id * 16; blk_base < total_blks; blk_base += step_blks) {
        int blk = blk_base + hw;
        int row = (blk < total_blks) ? (blk / nb_c) : R;
        int cb  = (blk < total_blks) ? (blk - row * nb_c) : 0;
        __nv_bfloat16 out_bf[4];
        muon_phase1_blk64_final(d, row, cb, R, nb_c, C, lane, clip_s, beta, seed_m, out_bf, sq_acc);
        if (row < R) {
            const size_t x_off = (size_t)row * (size_t)C + (size_t)(cb << 6) + (size_t)(lane_h << 2);
            uint2 pack2;
            *reinterpret_cast<__nv_bfloat162*>(&pack2.x) = __halves2bfloat162(out_bf[0], out_bf[1]);
            *reinterpret_cast<__nv_bfloat162*>(&pack2.y) = __halves2bfloat162(out_bf[2], out_bf[3]);
            *reinterpret_cast<uint2*>(x_mat + x_off) = pack2;
        }
    }

    sq_acc = warp_sum_32(sq_acc);
    __shared__ float sm_sq[8];
    if (lane == 0) sm_sq[warp] = sq_acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_sq[tid] : 0.0f;
        v = warp_sum_32(v);
        if (tid == 0) norm_sq_part[(size_t)k * (size_t)tiles_per_mat + (size_t)tile_id] = v;
    }
}

// Phase 1B: Transposed (R > C -> 64x64 bank-free SMEM transpose -> X_buf[K, C, R])
__global__ __launch_bounds__(256, 4) void mt_muon_momentum_pack_trans_final_kernel(
    const MuonMatDescFINAL* __restrict__ descs,
    int K, int R, int C, int nt_r, int nt_c,
    const OptHParamsFINAL* __restrict__ d_hp,
    const float* __restrict__ d_clip_s,
    float beta,
    __nv_bfloat16* __restrict__ X_buf,
    float* __restrict__ norm_sq_part)
{
    const int k = (int)blockIdx.z;
    if (k >= K) return;
    const int tr = (int)blockIdx.y;
    const int tc = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw   = tid >> 4;
    const int lane_h = lane & 15;

    const MuonMatDescFINAL d = descs[k];
    const float clip_s = *d_clip_s;
    const uint32_t seed_m = fmix32(d.layer_seed ^ d_hp->iid_step_key ^ 0x517CC1B7u);
    const int nb_c = C >> 6;
    const int r0 = tr * 64;
    const int c0 = tc * 64;

    __shared__ __nv_bfloat16 sm_tile[64][65];
    float sq_acc = 0.0f;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r_loc = it * 16 + hw;
        int row = r0 + r_loc;
        __nv_bfloat16 out_bf[4];
        muon_phase1_blk64_final(d, row, tc, R, nb_c, C, lane, clip_s, beta, seed_m, out_bf, sq_acc);
        int c_loc = lane_h << 2;
        sm_tile[r_loc][c_loc + 0] = out_bf[0];
        sm_tile[r_loc][c_loc + 1] = out_bf[1];
        sm_tile[r_loc][c_loc + 2] = out_bf[2];
        sm_tile[r_loc][c_loc + 3] = out_bf[3];
    }
    __syncthreads();

    // Coalesced transposed store: X_buf[k, c0..c0+63, r0..r0+63]
    __nv_bfloat16* x_mat = X_buf + (size_t)k * (size_t)C * (size_t)R;
    const int r_base = lane_h << 2;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int c_loc = it * 16 + hw;
        int c_g = c0 + c_loc;
        if (c_g < C) {
            int r_g = r0 + r_base;
            if (((R & 3) == 0) && (r_g + 3 < R)) {
                uint2 pack2;
                *reinterpret_cast<__nv_bfloat162*>(&pack2.x) = __halves2bfloat162(sm_tile[r_base + 0][c_loc], sm_tile[r_base + 1][c_loc]);
                *reinterpret_cast<__nv_bfloat162*>(&pack2.y) = __halves2bfloat162(sm_tile[r_base + 2][c_loc], sm_tile[r_base + 3][c_loc]);
                *reinterpret_cast<uint2*>(x_mat + (size_t)c_g * (size_t)R + (size_t)r_g) = pack2;
            } else {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (r_g + t < R) x_mat[(size_t)c_g * (size_t)R + (size_t)(r_g + t)] = sm_tile[r_base + t][c_loc];
                }
            }
        }
    }

    sq_acc = warp_sum_32(sq_acc);
    __shared__ float sm_sq[8];
    if (lane == 0) sm_sq[warp] = sq_acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_sq[tid] : 0.0f;
        v = warp_sum_32(v);
        if (tid == 0) norm_sq_part[(size_t)k * (size_t)(nt_r * nt_c) + (size_t)(tr * nt_c + tc)] = v;
    }
}

// Deterministic 0-atomic norm_sq reduction -> inv_norm[k] = 1 / (sqrt(sum_sq) + 1e-7)
__global__ __launch_bounds__(256, 4) void mt_muon_norm_reduce_final_kernel(
    const float* __restrict__ norm_sq_part,
    int K, int n_parts,
    float* __restrict__ inv_norm_out)
{
    const int k = (int)blockIdx.x;
    if (k >= K) return;
    const int tid = (int)threadIdx.x;
    const float* src = norm_sq_part + (size_t)k * (size_t)n_parts;
    float acc = 0.0f;
    for (int i = tid; i < n_parts; i += 256) acc += src[i];
    acc = warp_sum_32(acc);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        v = warp_sum_32(v);
        if (tid == 0) {
            inv_norm_out[k] = __frcp_rn(__fadd_rn(__fsqrt_rn(fmaxf(v, 0.0f)), 1e-7f));
        }
    }
}

// Vectorized in-place X_buf[k] *= inv_norm[k]
__global__ __launch_bounds__(256, 4) void mt_muon_scale_x_final_kernel(
    __nv_bfloat16* __restrict__ X_buf,
    const float* __restrict__ inv_norm,
    int K, size_t mat_elems)
{
    const int k = (int)blockIdx.y;
    if (k >= K) return;
    const float sc = inv_norm[k];
    __nv_bfloat16* mat = X_buf + (size_t)k * mat_elems;
    const size_t n_vec8 = mat_elems >> 3;
    const size_t tid_g = (size_t)blockIdx.x * 256ULL + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256ULL;
    for (size_t idx = tid_g; idx < n_vec8; idx += stride) {
        uint4 v = *reinterpret_cast<const uint4*>(mat + (idx << 3));
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        uint4 o;
        *reinterpret_cast<__nv_bfloat162*>(&o.x) = __float22bfloat162_rn(make_float2(__fmul_rn(f0.x, sc), __fmul_rn(f0.y, sc)));
        *reinterpret_cast<__nv_bfloat162*>(&o.y) = __float22bfloat162_rn(make_float2(__fmul_rn(f1.x, sc), __fmul_rn(f1.y, sc)));
        *reinterpret_cast<__nv_bfloat162*>(&o.z) = __float22bfloat162_rn(make_float2(__fmul_rn(f2.x, sc), __fmul_rn(f2.y, sc)));
        *reinterpret_cast<__nv_bfloat162*>(&o.w) = __float22bfloat162_rn(make_float2(__fmul_rn(f3.x, sc), __fmul_rn(f3.y, sc)));
        *reinterpret_cast<uint4*>(mat + (idx << 3)) = o;
    }
    const size_t tail0 = n_vec8 << 3;
    if (blockIdx.x == 0 && tail0 + (size_t)threadIdx.x < mat_elems) {
        size_t i = tail0 + (size_t)threadIdx.x;
        mat[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(mat[i]), sc));
    }
}

// Helper: Phase 3 direct zero-master-weight OS4 / INT8 / BF16 QMC-SR update for one 64-elem row block
// MUST be called by all 32 lanes of a warp unconditionally!
static __device__ __forceinline__ void muon_phase3_blk64_final(
    const MuonMatDescFINAL& d,
    int row, int cb, int R, int nb_c, int C,
    int lane, float step_scale, float wd_factor_muon,
    uint32_t step_off_u, uint32_t seed_r13,
    const float* nf4_lut, const float* nf4_inv_lut,
    const float ortho[4])
{
    const bool valid = (row < R);
    const int lane_h = lane & 15;
    const uint64_t blk64 = valid ? ((uint64_t)row * (uint64_t)nb_c + (uint64_t)cb) : 0ULL;
    const uint64_t elem0 = valid ? ((uint64_t)row * (uint64_t)C + (uint64_t)(cb << 6) + (uint64_t)(lane_h << 2)) : 0ULL;

    if (d.is_exempt == 0) {
        // OS4_B32_16: 2 blk-32 per half-warp -> 8 lanes (grp8) per blk-32!
        const uint64_t w_blk = (blk64 << 1) + (uint64_t)(lane_h >> 3);
        const __half old_sc_h = valid ? reinterpret_cast<const __half*>(d.w_scale)[w_blk] : __float2half(0.0f);
        const float eff_old = __half2float(old_sc_h);
        const uint16_t wp2  = valid ? ld_cs_u16_final(reinterpret_cast<const uint8_t*>(d.w_ptr) + (elem0 >> 1)) : 0u;

        float w_cand[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool was_top_f[4] = {false, false, false, false};
        float am4 = 0.0f, top_sum4 = 0.0f;
        int k_top4 = 0;
        const float thr_top = __fmul_rn(0.999f, eff_old);
        const bool old_pos = valid && (eff_old > 0.0f);

        if (valid) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int c_old = (wp2 >> (t * 4)) & 0x0F;
                float wp  = __fmul_rn(nf4_lut[c_old], eff_old);
                float wc  = __fsub_rn(__fmul_rn(wp, wd_factor_muon), __fmul_rn(step_scale, ortho[t]));
                w_cand[t] = wc;
                float awc = fabsf(wc);
                am4 = fmaxf(am4, awc);
                bool wt = old_pos && (fabsf(wp) >= thr_top);
                was_top_f[t] = wt;
                if (wt) { k_top4 += 1; top_sum4 += awc; }
            }
        }
        const float am      = grp8_max(am4);
        const int k_top     = grp8_sum_i32(k_top4);
        const float top_sum = grp8_sum(top_sum4);

        if (valid) {
            const float top_mean = __fmul_rn(top_sum, __frcp_rn((float)(k_top > 1 ? k_top : 1)));
            const bool big_exp  = (am > __fmul_rn(1.02f, eff_old));
            const bool full_shk = (am > 0.0f) && (am < __fmul_rn(0.72f, eff_old));
            const bool use_tm   = (k_top >= 1) && (top_mean >= __fmul_rn(0.85f, eff_old)) && (!big_exp) && (!full_shk);
            const bool new_c    = (k_top == 0) && (am > eff_old) && (!big_exp) && (!full_shk);
            const float target  = use_tm ? top_mean : am;
            const uint32_t r13  = fmix32(seed_r13 ^ (uint32_t)w_blk) & 0x1FFFu;
            const __half new_sc_h = (big_exp || full_shk)
                ? ceil_fp16_scale_dev(am)
                : ((use_tm || new_c) ? sr_fp16_scale_dev(target, r13) : old_sc_h);
            if ((lane & 7) == 0) reinterpret_cast<__half*>(d.w_scale)[w_blk] = new_sc_h;

            const float eff_blk    = __half2float(new_sc_h);
            const float inv_eff    = (eff_blk > 0.0f) ? __frcp_rn(fmaxf(eff_blk, 1e-38f)) : 0.0f;
            const float thr_pin_tm = __fmul_rn(0.996f, eff_old);
            const float thr_pin_nc = __fsub_rn(am, 1e-12f);

            uint16_t packed_w = 0u;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float wc = w_cand[t];
                float xn = clamp_nan_safe(__fmul_rn(wc, inv_eff), -1.0f, 1.0f);
                int lo = (xn >= nf4_lut[8]) ? 8 : 0;
                lo += (xn >= nf4_lut[lo + 4]) ? 4 : 0;
                lo += (xn >= nf4_lut[lo + 2]) ? 2 : 0;
                lo += (xn >= nf4_lut[lo + 1]) ? 1 : 0;
                if (lo > 14) lo = 14;
                float p = clamp_nan_safe(__fmul_rn(__fsub_rn(xn, nf4_lut[lo]), nf4_inv_lut[lo]), 0.0f, 1.0f);
                uint32_t q32 = qmc_golden_q32_dev((uint32_t)(elem0 + (uint64_t)t), d.layer_seed, step_off_u);
                float u01 = __fmul_rn((float)((q32 >> 10) & 0x3FFFFFu), 1.0f / 4194304.0f);
                uint32_t code = (uint32_t)(lo + ((u01 < p) ? 1 : 0));
                bool pin = (am > 0.0f) && (
                    (use_tm && (k_top <= 2) && was_top_f[t] && (fabsf(wc) >= thr_pin_tm)) ||
                    (new_c && (fabsf(wc) >= thr_pin_nc))
                );
                if (pin) code = (wc >= 0.0f) ? 15u : 0u;
                packed_w |= (uint16_t)((code & 0xFu) << (t * 4));
            }
            st_cs_u16_final(reinterpret_cast<uint8_t*>(d.w_ptr) + (elem0 >> 1), packed_w);
        }
    } else if (d.is_exempt == 1) {
        // ExemptInt8Linear INT8/64: 1 blk-64 per half-warp (16 lanes)!
        const __half old_sc_h = valid ? reinterpret_cast<const __half*>(d.w_scale)[blk64] : __float2half(0.0f);
        const float eff_old   = __half2float(old_sc_h);
        const float kInv127   = 1.0f / 127.0f;
        const uint32_t raw_w  = valid ? ld_cs_u32_final(reinterpret_cast<const uint8_t*>(d.w_ptr) + elem0) : 0u;

        float w_cand[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool was_top_f[4] = {false, false, false, false};
        float am4 = 0.0f, top_sum4 = 0.0f;
        int k_top4 = 0;
        const float thr_top = __fmul_rn(0.999f, eff_old);
        const bool old_pos = valid && (eff_old > 0.0f);
        const float w_sc = __fmul_rn(eff_old, kInv127);

        if (valid) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int8_t wi = (int8_t)((raw_w >> (t * 8)) & 0xFFu);
                float wp  = __fmul_rn((float)wi, w_sc);
                float wc  = __fsub_rn(__fmul_rn(wp, wd_factor_muon), __fmul_rn(step_scale, ortho[t]));
                w_cand[t] = wc;
                float awc = fabsf(wc);
                am4 = fmaxf(am4, awc);
                bool wt = old_pos && (fabsf(wp) >= thr_top);
                was_top_f[t] = wt;
                if (wt) { k_top4 += 1; top_sum4 += awc; }
            }
        }
        const float am      = halfwarp_max_16(am4);
        const int k_top     = halfwarp_sum_i32_16(k_top4);
        const float top_sum = halfwarp_sum_16(top_sum4);

        if (valid) {
            const float top_mean = __fmul_rn(top_sum, __frcp_rn((float)(k_top > 1 ? k_top : 1)));
            const bool big_exp  = (am > __fmul_rn(1.02f, eff_old));
            const bool full_shk = (am > 0.0f) && (am < __fmul_rn(0.72f, eff_old));
            const bool use_tm   = (k_top >= 1) && (top_mean >= __fmul_rn(0.85f, eff_old)) && (!big_exp) && (!full_shk);
            const bool new_c    = (k_top == 0) && (am > eff_old) && (!big_exp) && (!full_shk);
            const float target  = use_tm ? top_mean : am;
            const uint32_t r13  = fmix32(seed_r13 ^ (uint32_t)blk64) & 0x1FFFu;
            const __half new_sc_h = (big_exp || full_shk)
                ? ceil_fp16_scale_dev(am)
                : ((use_tm || new_c) ? sr_fp16_scale_dev(target, r13) : old_sc_h);
            if (lane_h == 0) reinterpret_cast<__half*>(d.w_scale)[blk64] = new_sc_h;

            const float eff_blk    = __half2float(new_sc_h);
            const float inv_eff    = (eff_blk > 0.0f) ? __frcp_rn(fmaxf(eff_blk, 1e-38f)) : 0.0f;
            const float thr_pin_tm = __fmul_rn(0.996f, eff_old);
            const float thr_pin_nc = __fsub_rn(am, 1e-12f);

            uint32_t packed_i8 = 0u;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float wc = w_cand[t];
                float xn = clamp_nan_safe(__fmul_rn(wc, inv_eff), -1.0f, 1.0f);
                uint32_t q32 = qmc_golden_q32_dev((uint32_t)(elem0 + (uint64_t)t), d.layer_seed, step_off_u);
                float u01 = __fmul_rn((float)((q32 >> 10) & 0x3FFFFFu), 1.0f / 4194304.0f);
                float qi  = clamp_nan_safe(floorf(__fadd_rn(__fmul_rn(xn, 127.0f), u01)), -127.0f, 127.0f);
                int8_t q8 = (int8_t)((int)qi);
                bool pin = (am > 0.0f) && (
                    (use_tm && (k_top <= 2) && was_top_f[t] && (fabsf(wc) >= thr_pin_tm)) ||
                    (new_c && (fabsf(wc) >= thr_pin_nc))
                );
                if (pin) q8 = (wc >= 0.0f) ? (int8_t)127 : (int8_t)(-127);
                packed_i8 |= ((uint32_t)(uint8_t)q8) << (t * 8);
            }
            *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(d.w_ptr) + elem0) = packed_i8;
        }
    } else {
        // is_exempt == 2: Native BF16 2D Linear (e.g., ab_proj 4x256 on Micro-Gate) -> exact BF16 QMC-SR!
        if (valid) {
            __nv_bfloat16* w_bf = reinterpret_cast<__nv_bfloat16*>(d.w_ptr) + elem0;
            const uint2 raw_bf = *reinterpret_cast<const uint2*>(w_bf);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_bf.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_bf.y));
            float wp[4] = {f0.x, f0.y, f1.x, f1.y};
            __nv_bfloat16 out_bf[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float wc = clamp_nan_safe(__fsub_rn(__fmul_rn(wp[t], wd_factor_muon), __fmul_rn(step_scale, ortho[t])), -3.3e38f, 3.3e38f);
                uint32_t q32 = qmc_golden_q32_dev((uint32_t)(elem0 + (uint64_t)t), d.layer_seed, step_off_u);
                uint32_t r16 = (q32 >> 16) & 0xFFFFu;
                uint32_t r16_eff = (wc >= 0.0f) ? r16 : (0xFFFFu - r16);
                uint32_t bits = __float_as_uint(wc);
                uint32_t rounded = (bits + r16_eff) & ~0xFFFFu;
                out_bf[t] = __float2bfloat16_rn(__uint_as_float(rounded));
            }
            uint2 pack2;
            *reinterpret_cast<__nv_bfloat162*>(&pack2.x) = __halves2bfloat162(out_bf[0], out_bf[1]);
            *reinterpret_cast<__nv_bfloat162*>(&pack2.y) = __halves2bfloat162(out_bf[2], out_bf[3]);
            *reinterpret_cast<uint2*>(w_bf) = pack2;
        }
    }
}

// Phase 3A: Non-Transposed Direct Weight Update (R <= C -> X_cur[K, R, C])
__global__ __launch_bounds__(256, 4) void mt_muon_weight_update_notrans_final_kernel(
    const MuonMatDescFINAL* __restrict__ descs,
    int K, int R, int C,
    const float* __restrict__ d_consts,
    const OptHParamsFINAL* __restrict__ d_hp,
    const __nv_bfloat16* __restrict__ X_cur)
{
    __shared__ float s_nf4[31];
    const int tid = (int)threadIdx.x;
    if (tid < 31) s_nf4[tid] = d_consts[tid];
    __syncthreads();

    const int k = (int)blockIdx.y;
    if (k >= K) return;
    const int lane   = tid & 31;
    const int hw     = tid >> 4;
    const int lane_h = lane & 15;

    const MuonMatDescFINAL d = descs[k];
    const OptHParamsFINAL hp = *d_hp;
    const float step_scale = __fmul_rn(hp.lr_muon, __fmul_rn(0.2f, __fsqrt_rn((float)(R > C ? R : C))));
    const uint32_t step_off_u = (uint32_t)hp.step_off_i32;
    const uint32_t seed_r13 = fmix32(d.layer_seed ^ hp.iid_step_key ^ (1u * 0x9E3779B9u));

    const int nb_c = C >> 6;
    const int total_blks = R * nb_c;
    const __nv_bfloat16* x_mat = X_cur + (size_t)k * (size_t)R * (size_t)C;

    const int step_blks = (int)gridDim.x * 16;
    for (int blk_base = (int)blockIdx.x * 16; blk_base < total_blks; blk_base += step_blks) {
        int blk = blk_base + hw;
        int row = (blk < total_blks) ? (blk / nb_c) : R;
        int cb  = (blk < total_blks) ? (blk - row * nb_c) : 0;
        float ortho[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row < R) {
            const size_t x_off = (size_t)row * (size_t)C + (size_t)(cb << 6) + (size_t)(lane_h << 2);
            const uint2 raw = *reinterpret_cast<const uint2*>(x_mat + x_off);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            ortho[0] = f0.x; ortho[1] = f0.y; ortho[2] = f1.x; ortho[3] = f1.y;
        }
        muon_phase3_blk64_final(
            d, row, cb, R, nb_c, C, lane, step_scale, hp.wd_factor_muon,
            step_off_u, seed_r13, s_nf4, s_nf4 + 16, ortho);
    }
}

// Phase 3B: Transposed Direct Weight Update (R > C -> 64x64 SMEM un-transpose from X_cur[K, C, R])
__global__ __launch_bounds__(256, 4) void mt_muon_weight_update_trans_final_kernel(
    const MuonMatDescFINAL* __restrict__ descs,
    int K, int R, int C,
    const float* __restrict__ d_consts,
    const OptHParamsFINAL* __restrict__ d_hp,
    const __nv_bfloat16* __restrict__ X_cur)
{
    __shared__ float s_nf4[31];
    __shared__ __nv_bfloat16 sm_tile[64][65];
    const int tid = (int)threadIdx.x;
    if (tid < 31) s_nf4[tid] = d_consts[tid];

    const int k = (int)blockIdx.z;
    if (k >= K) return;
    const int tr = (int)blockIdx.y;
    const int tc = (int)blockIdx.x;
    const int lane   = tid & 31;
    const int hw     = tid >> 4;
    const int lane_h = lane & 15;
    const int r0 = tr * 64;
    const int c0 = tc * 64;

    // Coalesced load of [c0..c0+63, r0..r0+63] from X_cur[k, C, R] into sm_tile[r_loc][c_loc]
    const __nv_bfloat16* x_mat = X_cur + (size_t)k * (size_t)C * (size_t)R;
    const int r_base = lane_h << 2;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int c_loc = it * 16 + hw;
        int c_g = c0 + c_loc;
        int r_g = r0 + r_base;
        if (c_g < C && ((R & 3) == 0) && (r_g + 3 < R)) {
            uint2 raw = *reinterpret_cast<const uint2*>(x_mat + (size_t)c_g * (size_t)R + (size_t)r_g);
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
            sm_tile[r_base + 0][c_loc] = b0.x;
            sm_tile[r_base + 1][c_loc] = b0.y;
            sm_tile[r_base + 2][c_loc] = b1.x;
            sm_tile[r_base + 3][c_loc] = b1.y;
        } else {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                sm_tile[r_base + t][c_loc] = (c_g < C && r_g + t < R)
                    ? x_mat[(size_t)c_g * (size_t)R + (size_t)(r_g + t)]
                    : __float2bfloat16_rn(0.0f);
            }
        }
    }
    __syncthreads();

    const MuonMatDescFINAL d = descs[k];
    const OptHParamsFINAL hp = *d_hp;
    const float step_scale = __fmul_rn(hp.lr_muon, __fmul_rn(0.2f, __fsqrt_rn((float)(R > C ? R : C))));
    const uint32_t step_off_u = (uint32_t)hp.step_off_i32;
    const uint32_t seed_r13 = fmix32(d.layer_seed ^ hp.iid_step_key ^ (1u * 0x9E3779B9u));
    const int nb_c = C >> 6;
    const int c_loc = lane_h << 2;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r_loc = it * 16 + hw;
        int row = r0 + r_loc;
        float ortho[4];
        ortho[0] = __bfloat162float(sm_tile[r_loc][c_loc + 0]);
        ortho[1] = __bfloat162float(sm_tile[r_loc][c_loc + 1]);
        ortho[2] = __bfloat162float(sm_tile[r_loc][c_loc + 2]);
        ortho[3] = __bfloat162float(sm_tile[r_loc][c_loc + 3]);
        muon_phase3_blk64_final(
            d, row, tc, R, nb_c, C, lane, step_scale, hp.wd_factor_muon,
            step_off_u, seed_r13, s_nf4, s_nf4 + 16, ortho);
    }
}

// =============================================================================
// Hybrid FP8-E4M3 TensorWise Helpers for sm_120a NS5 (Steps 0..ns_steps-3)
// 0-atomic amax + vectorized BF16 -> FP8-E4M3 (sym & 64x64 bank-free dual)
// =============================================================================

__global__ __launch_bounds__(256, 4) void muon_bf16_amax_part_final_kernel(
    const __nv_bfloat16* __restrict__ src,
    size_t total_elems,
    float* __restrict__ part_amax)
{
    const size_t n_vec8 = total_elems >> 3;
    const size_t tid_g = (size_t)blockIdx.x * 256ULL + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256ULL;
    float am = 0.0f;
    for (size_t idx = tid_g; idx < n_vec8; idx += stride) {
        uint4 v = *reinterpret_cast<const uint4*>(src + (idx << 3));
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        am = fmaxf(am, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        am = fmaxf(am, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        am = fmaxf(am, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        am = fmaxf(am, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    am = warp_max_32(am);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        v = warp_max_32(v);
        if (tid == 0) part_amax[blockIdx.x] = v;
    }
}

__global__ __launch_bounds__(128, 4) void muon_bf16_amax_final_final_kernel(
    const float* __restrict__ part_amax,
    int n_parts,
    float* __restrict__ d_scale_out,
    float* __restrict__ d_inv_scale_out)
{
    const int tid = (int)threadIdx.x;
    float am = 0.0f;
    for (int i = tid; i < n_parts; i += 128) {
        am = fmaxf(am, part_amax[i]);
    }
    am = warp_max_32(am);
    __shared__ float sm[4];
    if ((tid & 31) == 0) sm[tid >> 5] = am;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 4) ? sm[tid] : 0.0f;
        v = warp_max_32(v);
        if (tid == 0) {
            const float inv448 = 1.0f / 448.0f;
            d_scale_out[0]     = (v > 0.0f) ? fmaxf(__fmul_rn(v, inv448), 1e-12f) : 1e-12f;
            d_inv_scale_out[0] = (v > 0.0f) ? __fmul_rn(448.0f, __frcp_rn(fmaxf(v, 1e-30f))) : 0.0f;
        }
    }
}

__global__ __launch_bounds__(256, 4) void muon_bf16_to_fp8_sym_final_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    const float* __restrict__ d_inv_scale,
    size_t total_elems)
{
    const float inv_s = *d_inv_scale;
    const size_t n_vec8 = total_elems >> 3;
    const size_t tid_g = (size_t)blockIdx.x * 256ULL + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256ULL;
    for (size_t idx = tid_g; idx < n_vec8; idx += stride) {
        uint4 v = *reinterpret_cast<const uint4*>(src + (idx << 3));
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        uint16_t p0 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(f0.x, inv_s), __fmul_rn(f0.y, inv_s)), __NV_SATFINITE, __NV_E4M3);
        uint16_t p1 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(f1.x, inv_s), __fmul_rn(f1.y, inv_s)), __NV_SATFINITE, __NV_E4M3);
        uint16_t p2 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(f2.x, inv_s), __fmul_rn(f2.y, inv_s)), __NV_SATFINITE, __NV_E4M3);
        uint16_t p3 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(f3.x, inv_s), __fmul_rn(f3.y, inv_s)), __NV_SATFINITE, __NV_E4M3);
        uint2 out2;
        out2.x = (uint32_t)p0 | ((uint32_t)p1 << 16);
        out2.y = (uint32_t)p2 | ((uint32_t)p3 << 16);
        *reinterpret_cast<uint2*>(dst_fp8 + (idx << 3)) = out2;
    }
}

// Single-pass 64x64 bank-free dual FP8 quant: BF16 [K, m, n] -> X_row_fp8 [K, m, n] & X_col_fp8 [K, n, m] (m, n % 32 == 0)
__global__ __launch_bounds__(256, 4) void muon_bf16_to_fp8_dual_final_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_row_fp8,
    uint8_t* __restrict__ dst_col_fp8,
    const float* __restrict__ d_inv_scale,
    int K, int m, int n)
{
    const int k  = (int)blockIdx.z;
    if (k >= K) return;
    const int r0 = (int)blockIdx.y * 32;
    const int c0 = (int)blockIdx.x * 32;
    const int tid = (int)threadIdx.x;
    const int hw_r = tid >> 3;     // 0..31 (32 rows)
    const int lane_c = tid & 7;    // 0..7  (4 elems per thread -> 32 cols)
    const float inv_s = *d_inv_scale;

    __shared__ uint8_t sm_q[32][33];

    const size_t mat_stride = (size_t)m * (size_t)n;
    const __nv_bfloat16* s_mat = src + (size_t)k * mat_stride;
    uint8_t* r_mat = dst_row_fp8 + (size_t)k * mat_stride;
    uint8_t* c_mat = dst_col_fp8 + (size_t)k * mat_stride;

    const int rg = r0 + hw_r;
    const int cg = c0 + (lane_c << 2);
    if (rg < m && cg + 3 < n) {
        uint2 raw = *reinterpret_cast<const uint2*>(s_mat + (size_t)rg * (size_t)n + (size_t)cg);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        uint16_t p0 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(f0.x, inv_s), __fmul_rn(f0.y, inv_s)), __NV_SATFINITE, __NV_E4M3);
        uint16_t p1 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(f1.x, inv_s), __fmul_rn(f1.y, inv_s)), __NV_SATFINITE, __NV_E4M3);
        uint32_t q4 = (uint32_t)p0 | ((uint32_t)p1 << 16);
        *reinterpret_cast<uint32_t*>(r_mat + (size_t)rg * (size_t)n + (size_t)cg) = q4;
        sm_q[hw_r][(lane_c << 2) + 0] = (uint8_t)(q4 & 0xFFu);
        sm_q[hw_r][(lane_c << 2) + 1] = (uint8_t)((q4 >> 8) & 0xFFu);
        sm_q[hw_r][(lane_c << 2) + 2] = (uint8_t)((q4 >> 16) & 0xFFu);
        sm_q[hw_r][(lane_c << 2) + 3] = (uint8_t)((q4 >> 24) & 0xFFu);
    }
    __syncthreads();

    // Coalesced transposed write to X_col_fp8[k, n, m]
    const int cg_t = c0 + hw_r;
    const int rg_t = r0 + (lane_c << 2);
    if (cg_t < n && rg_t + 3 < m) {
        const int r_loc = lane_c << 2;
        uint32_t q4_t = (uint32_t)sm_q[r_loc + 0][hw_r]
                      | ((uint32_t)sm_q[r_loc + 1][hw_r] << 8)
                      | ((uint32_t)sm_q[r_loc + 2][hw_r] << 16)
                      | ((uint32_t)sm_q[r_loc + 3][hw_r] << 24);
        *reinterpret_cast<uint32_t*>(c_mat + (size_t)cg_t * (size_t)m + (size_t)rg_t) = q4_t;
    }
}
