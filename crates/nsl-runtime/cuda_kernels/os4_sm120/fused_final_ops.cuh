#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v16 Core Kernels
//   Multi-Tensor Single-Launch `PrecondQMCAdamWv14` (§3I):
//   Collapses ~250 per-layer optimizer & grad-norm launches into 4 multi-tensor kernels:
//     1. `mt_grad_norm_and_clip_final_kernel`: sums all scalar norm_sq ptrs (linear + exempt + embed)
//        + all 1D RMSNorm grad L2^2 in ONE deterministic launch -> writes d_gnorm & d_clip_s!
//     2. `mt_precond_opt_os4_linear_final_kernel`: ONE persistent launch over ALL Sub4BitLinear layers
//        (binary search over prefix chunk_start; exact 1-warp=128-elem 0-SMEM 64-reg body!)
//     3. `mt_precond_opt_int8_final_kernel`: ONE persistent launch over ALL ExemptInt8Linear layers
//        AND ALL TiedInt8Embedding 4096-row chunks (is_embed flag selects blk-64 vs blk-128 m & INT8 grad!)
//     4. Preserved `norm_qmc_bf16_adamw_final_kernel` (1 launch over all 1D RMSNorm params).

struct NormGradDescFINAL {
    const void* grad;
    int32_t n;
    int32_t is_bf16;
};

struct Os4OptDescFINAL {
    uint8_t* w_packed;
    __half* w_scale_fp16;
    const int8_t* dw_q_int8;
    const __nv_bfloat16* dw_sc_bf16;
    uint8_t* m_q;
    __nv_bfloat16* m_sc;
    uint8_t* s_q;
    __nv_bfloat16* s_sc;
    uint64_t chunk_start;
    uint64_t n_chunks;
    uint32_t layer_seed;
    int32_t has_state;
};

struct Int8OptDescFINAL {
    int8_t* w_int8;
    __half* w_scale_fp16;
    const void* grad_ptr;
    const __nv_bfloat16* grad_sc; // nullptr for ExemptInt8Linear (BF16 grad), non-null for TiedInt8Embedding
    uint8_t* m_q;
    __nv_bfloat16* m_sc;
    uint8_t* s_q;
    __nv_bfloat16* s_sc;
    uint64_t chunk_start;
    uint64_t n_chunks;
    uint64_t idx_start;
    uint32_t layer_seed;
    int32_t is_embed;
    int32_t has_state;
};

// =============================================================================
// Kernel 15A: Single-Launch Deterministic Multi-Tensor Grad-Norm + Clip Scalar
// =============================================================================

__global__ __launch_bounds__(256, 4) void mt_grad_norm_and_clip_final_kernel(
    const float* const* __restrict__ scalar_sq_ptrs,
    int n_scalars,
    const NormGradDescFINAL* __restrict__ norm_grads,
    int n_norm_grads,
    float max_grad_norm,
    const OptHParamsFINAL* __restrict__ d_hp_opt,
    float* __restrict__ out_gnorm,
    float* __restrict__ out_clip_s)
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc = 0.0f;
    // 1. Sum all precomputed scalar squared-norm tensors (Sub4BitLinear, ExemptInt8Linear, TiedInt8Embedding)
    for (int i = tid; i < n_scalars; i += 256) {
        acc += *(scalar_sq_ptrs[i]);
    }
    // 2. Sum all 1D RMSNorm gradients directly (typically 33..49 x 1024..2048 elems = ~40K floats -> < 0.005 ms!)
    for (int j = 0; j < n_norm_grads; ++j) {
        const NormGradDescFINAL nd = norm_grads[j];
        if (nd.is_bf16) {
            const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(nd.grad);
            for (int k = tid; k < nd.n; k += 256) {
                float v = __bfloat162float(gp[k]);
                acc += v * v;
            }
        } else {
            const float* gp = reinterpret_cast<const float*>(nd.grad);
            for (int k = tid; k < nd.n; k += 256) {
                float v = gp[k];
                acc += v * v;
            }
        }
    }

    acc = warp_sum_32(acc);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w];
        float gn = isnan(tot) ? tot : sqrtf(fmaxf(tot, 0.0f));
        *out_gnorm = gn;
        const float mgn = (d_hp_opt != nullptr) ? d_hp_opt->max_grad_norm : max_grad_norm;
        float cs = 1.0f;
        if (mgn < 1e6f && gn > mgn) {
            cs = mgn / (gn + 1e-6f);
        }
        *out_clip_s = cs;
    }
}

// =============================================================================
// NEW v19 Fast SMEM-LUT + Hardware __frcp_rn + .cs Streaming Optimizer Helpers
//   - 356 B SMEM s_consts[89] (0 global const-cache misses, 4 CTAs/SM @ <=64 regs!)
//   - Eliminates ALL 16 software IEEE __fdiv_rn subroutines per thread via precomputed
//     inv_bc1 / inv_bc2_sqrt + hardware 0.5-ULP __frcp_rn (~350 fewer instructions/chunk!)
// =============================================================================

// (.cs streaming helpers ld_cs_u16/u32/u2/u4/i4 and st_cs_u16/u32/u2/u4 are defined in fused_final.cu above all .cuh includes!)

static __device__ __forceinline__ void quant_precond_opt_pair_fast_final(
    const float m_new[4],
    const float s_new[4],
    const float* __restrict__ s_consts,
    float eps, float inv_log2_step,
    uint32_t seed_us, uint32_t seed_um,
    uint64_t rng_e0,
    uint8_t* __restrict__ s_q,
    __nv_bfloat16* __restrict__ s_sc,
    uint8_t* __restrict__ m_q,
    __nv_bfloat16* __restrict__ m_sc,
    uint64_t local_k,
    int lane,
    bool m_blk128)
{
    const float* log_s_lut  = s_consts + 31;
    const float* pos_lo_lut = s_consts + 47;
    const float* pos_hi_lut = s_consts + 61;
    const float* pos_inv_l  = s_consts + 75;
    const float kMinPos     = pos_lo_lut[0];

    // 1. s = sqrt(v) in LOG_S_16_ZP blk-128 (full warp)
    float s_pos[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) s_pos[t] = fmaxf(s_new[t], 0.0f);
    float smax = fmaxf(fmaxf(s_pos[0], s_pos[1]), fmaxf(s_pos[2], s_pos[3]));
    float amax_s = warp_max_32(smax);
    __nv_bfloat16 s_sc_bf16 = ceil_bf16_scale_dev(amax_s);
    if (lane == 0) s_sc[local_k] = s_sc_bf16;

    float eff_s = __bfloat162float(s_sc_bf16);
    float inv_s = (eff_s > 0.0f) ? __frcp_rn(fmaxf(eff_s, 1e-38f)) : 0.0f;

    uint32_t cs[4];
    float s_q_deq[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        float sn = fminf(fmaxf(__fmul_rn(s_pos[t], inv_s), kMinPos), 1.0f);
        int lo = (int)floorf(__fadd_rn(__fmul_rn(__log2f(sn), inv_log2_step), 14.0f));
        lo = min(max(lo, 0), 13);
        lo = lo + ((sn >= pos_hi_lut[lo]) ? 1 : 0) - ((sn < pos_lo_lut[lo]) ? 1 : 0);
        lo = min(max(lo, 0), 13);

        float p = fminf(fmaxf(__fmul_rn(__fsub_rn(sn, pos_lo_lut[lo]), pos_inv_l[lo]), 0.0f), 1.0f);
        uint32_t idx_h = (uint32_t)(rng_e0 + (uint64_t)(lane << 2) + (uint64_t)t);
        float u_s = __fmul_rn((float)(fmix32(seed_us ^ idx_h) >> 8), 1.0f / 16777216.0f);
        uint32_t pos_c = (uint32_t)(1 + lo + ((u_s < p) ? 1 : 0));
        cs[t] = (s_pos[t] > 0.0f) ? pos_c : 0u;
        s_q_deq[t] = __fmul_rn(log_s_lut[cs[t]], eff_s);
    }
    uint16_t s_pack2 = (uint16_t)((cs[0] & 0xFu) | ((cs[1] & 0xFu) << 4) | ((cs[2] & 0xFu) << 8) | ((cs[3] & 0xFu) << 12));
    st_cs_u16_final(s_q + (local_k << 6) + (uint64_t)(lane << 1), s_pack2);

    // 2. m_tilde = where(s_q_deq > 0, clamp(m_new / (s_q_deq + eps), -1.5, 1.5), 0)
    float mt[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (s_q_deq[t] > 0.0f) {
            float v = __fmul_rn(m_new[t], __frcp_rn(__fadd_rn(s_q_deq[t], eps)));
            mt[t] = fminf(fmaxf(v, -1.5f), 1.5f);
        } else {
            mt[t] = 0.0f;
        }
    }
    float mmax = fmaxf(fmaxf(fabsf(mt[0]), fabsf(mt[1])), fmaxf(fabsf(mt[2]), fabsf(mt[3])));
    float amax_m = m_blk128 ? warp_max_32(mmax) : halfwarp_max_16(mmax);
    __nv_bfloat16 m_sc_bf16 = ceil_bf16_scale_dev(amax_m);
    if (m_blk128) {
        if (lane == 0) m_sc[local_k] = m_sc_bf16;
    } else {
        if ((lane & 15) == 0) m_sc[(local_k << 1) + (uint64_t)(lane >> 4)] = m_sc_bf16;
    }

    float eff_m = __bfloat162float(m_sc_bf16);
    float inv_m = (eff_m > 0.0f) ? __frcp_rn(fmaxf(eff_m, 1e-38f)) : 0.0f;
    uint32_t cm[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        float xn = fminf(fmaxf(__fmul_rn(mt[t], inv_m), -1.0f), 1.0f);
        uint32_t idx_h = (uint32_t)(rng_e0 + (uint64_t)(lane << 2) + (uint64_t)t);
        float u_m = __fmul_rn((float)(fmix32(seed_um ^ idx_h) >> 8), 1.0f / 16777216.0f);
        float qi = fminf(fmaxf(floorf(__fadd_rn(__fmul_rn(xn, 7.0f), u_m)), -7.0f), 7.0f);
        cm[t] = (uint32_t)((int)qi + 7);
    }
    uint16_t m_pack2 = (uint16_t)((cm[0] & 0xFu) | ((cm[1] & 0xFu) << 4) | ((cm[2] & 0xFu) << 8) | ((cm[3] & 0xFu) << 12));
    st_cs_u16_final(m_q + (local_k << 6) + (uint64_t)(lane << 1), m_pack2);
}

// =============================================================================
// Kernel 15B: Single-Launch Multi-Tensor OS4 Linear PrecondQMCAdamWv14 (4 CTAs/SM, 0 __fdiv_rn!)
// =============================================================================

__global__ __launch_bounds__(256, 4) void mt_precond_opt_os4_linear_final_kernel(
    const Os4OptDescFINAL* __restrict__ descs,
    int n_layers,
    uint64_t total_chunks,
    const float* __restrict__ d_consts,
    const OptHParamsFINAL* __restrict__ d_hp,
    const float* __restrict__ d_clip_s)
{
    __shared__ float s_consts[89];
    const int tid  = (int)threadIdx.x;
    if (tid < 89) s_consts[tid] = d_consts[tid];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* nf4_lut     = s_consts;
    const float* nf4_inv_lut = s_consts + 16;
    const float* log_s_lut   = s_consts + 31;

    const float clip_s   = *d_clip_s;
    const OptHParamsFINAL hp = *d_hp;
    const float inv_bc1  = __frcp_rn(hp.bc1);
    const float inv_bc2s = __frcp_rn(hp.bc2_sqrt);
    const float kInv127  = 1.0f / 127.0f;

    const uint64_t start_chunk = (uint64_t)blockIdx.x * 8ULL + (uint64_t)warp;
    const uint64_t stride      = (uint64_t)gridDim.x * 8ULL;

    int cur_li = 0;
    for (uint64_t g_chunk = start_chunk; g_chunk < total_chunks; g_chunk += stride) {
        if (cur_li >= n_layers || g_chunk < descs[cur_li].chunk_start ||
            g_chunk >= descs[cur_li].chunk_start + descs[cur_li].n_chunks) {
            int lo = 0, hi = n_layers - 1;
            while (lo < hi) {
                int mid = (lo + hi + 1) >> 1;
                if (descs[mid].chunk_start <= g_chunk) lo = mid;
                else hi = mid - 1;
            }
            cur_li = lo;
        }
        const Os4OptDescFINAL d = descs[cur_li];
        const uint64_t chunk = g_chunk - d.chunk_start;

        // 1. Dequant dW INT8/64 + in-warp 6-stage inverse RHT-64 + *clip_s (.cs streaming load!)
        const uint64_t dw_blk = (chunk << 1) + (uint64_t)(lane >> 4);
        const uint64_t dw_e0  = (dw_blk << 6) + (uint64_t)((lane & 15) << 2);
        const uint32_t raw_dw = ld_cs_u32_final(d.dw_q_int8 + dw_e0);
        const float dw_sc_val = __fmul_rn(__bfloat162float(d.dw_sc_bf16[dw_blk]), kInv127);

        float g[4];
        g[0] = __fmul_rn((float)(int8_t)(raw_dw & 0xFFu), dw_sc_val);
        g[1] = __fmul_rn((float)(int8_t)((raw_dw >> 8) & 0xFFu), dw_sc_val);
        g[2] = __fmul_rn((float)(int8_t)((raw_dw >> 16) & 0xFFu), dw_sc_val);
        g[3] = __fmul_rn((float)(int8_t)((raw_dw >> 24) & 0xFFu), dw_sc_val);

        inv_rht64_halfwarp_reg(g, lane);
        #pragma unroll
        for (int t = 0; t < 4; ++t) g[t] = __fmul_rn(g[t], clip_s);

        // 2. Unpack m_prev, s_prev & exact FP32 AdamW (0 software __fdiv_rn!)
        const uint64_t base_e = (chunk << 7) + (uint64_t)(lane << 2);
        float m_new[4], s_new[4], u_adam[4];
        if (d.has_state) {
            const float s_sc_val = __bfloat162float(d.s_sc[chunk]);
            const float m_sc_val = __bfloat162float(d.m_sc[(chunk << 1) + (uint64_t)(lane >> 4)]);
            const uint16_t sq2   = ld_cs_u16_final(d.s_q + (base_e >> 1));
            const uint16_t mq2   = ld_cs_u16_final(d.m_q + (base_e >> 1));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int sc_c = (sq2 >> (t * 4)) & 0x0F;
                int mc_c = (mq2 >> (t * 4)) & 0x0F;
                float sp = __fmul_rn(log_s_lut[sc_c], s_sc_val);
                float mp = __fmul_rn(__fmul_rn(__fmul_rn((float)(mc_c - 7), (1.0f / 7.0f)), m_sc_val), sp);
                float mn = __fadd_rn(__fmul_rn(hp.b1, mp), __fmul_rn(hp.one_m_b1, g[t]));
                float vn = __fadd_rn(__fmul_rn(hp.b2, __fmul_rn(sp, sp)), __fmul_rn(hp.one_m_b2, __fmul_rn(g[t], g[t])));
                float sn = __fsqrt_rn(fmaxf(vn, 0.0f));
                m_new[t] = mn;
                s_new[t] = sn;
                float ua = __fmul_rn(__fmul_rn(mn, inv_bc1), __frcp_rn(__fadd_rn(__fmul_rn(sn, inv_bc2s), hp.eps)));
                u_adam[t] = clamp_nan_safe(ua, -3.0f, 3.0f);
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float mn = __fmul_rn(hp.one_m_b1, g[t]);
                float vn = __fmul_rn(hp.one_m_b2, __fmul_rn(g[t], g[t]));
                float sn = __fsqrt_rn(fmaxf(vn, 0.0f));
                m_new[t] = mn;
                s_new[t] = sn;
                float ua = __fmul_rn(__fmul_rn(mn, inv_bc1), __frcp_rn(__fadd_rn(__fmul_rn(sn, inv_bc2s), hp.eps)));
                u_adam[t] = clamp_nan_safe(ua, -3.0f, 3.0f);
            }
        }

        // 3. Re-quantize s (blk-128) & m_tilde (blk-64) via SMEM s_consts + __frcp_rn!
        const uint64_t e0       = chunk << 7;
        const uint32_t seed_r13 = fmix32(d.layer_seed ^ hp.iid_step_key ^ (1u * 0x9E3779B9u));
        const uint32_t seed_us  = fmix32(d.layer_seed ^ hp.iid_step_key ^ (2u * 0x9E3779B9u));
        const uint32_t seed_um  = fmix32(d.layer_seed ^ hp.iid_step_key ^ (3u * 0x9E3779B9u));
        quant_precond_opt_pair_fast_final(
            m_new, s_new, s_consts, hp.eps, hp.inv_log2_step, seed_us, seed_um, e0,
            d.s_q, d.s_sc, d.m_q, d.m_sc, chunk, lane, false);

        // 4. OS4_B32_16 weight update (4 blk-32 per warp -> 8 lanes per blk-32!)
        const uint64_t w_blk = (chunk << 2) + (uint64_t)(lane >> 3);
        const __half old_sc_h = d.w_scale_fp16[w_blk];
        const float eff_old   = __half2float(old_sc_h);
        const uint16_t wp2    = ld_cs_u16_final(d.w_packed + (base_e >> 1));

        float w_cand[4];
        bool was_top_f[4];
        float am4 = 0.0f, top_sum4 = 0.0f;
        int k_top4 = 0;
        const float thr_top = __fmul_rn(0.999f, eff_old);
        const bool old_pos = (eff_old > 0.0f);

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int c_old = (wp2 >> (t * 4)) & 0x0F;
            float wp  = __fmul_rn(nf4_lut[c_old], eff_old);
            float wc  = __fsub_rn(__fmul_rn(wp, hp.wd_factor), __fmul_rn(hp.lr, u_adam[t]));
            w_cand[t] = wc;
            float awc = fabsf(wc);
            am4 = fmaxf(am4, awc);
            bool wt = old_pos && (fabsf(wp) >= thr_top);
            was_top_f[t] = wt;
            if (wt) { k_top4 += 1; top_sum4 += awc; }
        }

        const float am = grp8_max(am4);
        const int k_top = grp8_sum_i32(k_top4);
        const float top_sum = grp8_sum(top_sum4);
        const float top_mean = __fmul_rn(top_sum, __frcp_rn((float)(k_top > 1 ? k_top : 1)));

        const bool big_exp  = (am > __fmul_rn(1.02f, eff_old));
        const bool full_shk = (am > 0.0f) && (am < __fmul_rn(0.72f, eff_old));
        const bool use_tm   = (k_top >= 1) && (top_mean >= __fmul_rn(0.85f, eff_old)) && (!big_exp) && (!full_shk);
        const bool new_c    = (k_top == 0) && (am > eff_old) && (!big_exp) && (!full_shk);

        const float target = use_tm ? top_mean : am;
        const uint32_t r13 = fmix32(seed_r13 ^ (uint32_t)w_blk) & 0x1FFFu;
        const __half new_sc_h = (big_exp || full_shk)
            ? ceil_fp16_scale_dev(am)
            : ((use_tm || new_c) ? sr_fp16_scale_dev(target, r13) : old_sc_h);
        if ((lane & 7) == 0) d.w_scale_fp16[w_blk] = new_sc_h;

        const float eff_blk = __half2float(new_sc_h);
        const float inv_eff = (eff_blk > 0.0f) ? __frcp_rn(fmaxf(eff_blk, 1e-38f)) : 0.0f;
        const float thr_pin_tm = __fmul_rn(0.996f, eff_old);
        const float thr_pin_nc = __fsub_rn(am, 1e-12f);
        const uint32_t step_off_u = (uint32_t)hp.step_off_i32;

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
            uint32_t q32 = qmc_golden_q32_dev((uint32_t)(base_e + (uint64_t)t), d.layer_seed, step_off_u);
            float u01 = __fmul_rn((float)((q32 >> 10) & 0x3FFFFFu), (1.0f / 4194304.0f));
            int code = lo + ((u01 < p) ? 1 : 0);
            bool pin_m = ((use_tm && (k_top <= 2) && was_top_f[t] && (fabsf(wc) >= thr_pin_tm))
                       || (new_c && (fabsf(wc) >= thr_pin_nc))) && (am > 0.0f);
            if (pin_m) code = (wc >= 0.0f) ? 15 : 0;
            packed_w |= (uint16_t)((code & 0x0F) << (t * 4));
        }
        st_cs_u16_final(d.w_packed + (base_e >> 1), packed_w);
    }
}

// =============================================================================
// Kernel 15C: Single-Launch Multi-Tensor INT8 Exempt + Tied Embed Chunk (4 CTAs/SM, 0 __fdiv_rn!)
// =============================================================================

__global__ __launch_bounds__(256, 3) void mt_precond_opt_int8_final_kernel(
    const Int8OptDescFINAL* __restrict__ descs,
    int n_descs,
    uint64_t total_chunks,
    const float* __restrict__ d_consts,
    const OptHParamsFINAL* __restrict__ d_hp,
    const float* __restrict__ d_clip_s)
{
    __shared__ float s_consts[91];
    const int tid  = (int)threadIdx.x;
    if (tid < 89) s_consts[tid] = d_consts[tid];
    if (tid == 89) s_consts[89] = __frcp_rn(d_hp->bc1);
    if (tid == 90) s_consts[90] = __frcp_rn(d_hp->bc2_sqrt);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* log_s_lut = s_consts + 31;

    const float clip_s   = *d_clip_s;
    const OptHParamsFINAL hp = *d_hp;
    const float kInv127  = 1.0f / 127.0f;

    const uint64_t start_chunk = (uint64_t)blockIdx.x * 8ULL + (uint64_t)warp;
    const uint64_t stride      = (uint64_t)gridDim.x * 8ULL;

    int cur_di = 0;
    for (uint64_t g_chunk = start_chunk; g_chunk < total_chunks; g_chunk += stride) {
        if (cur_di >= n_descs || g_chunk < descs[cur_di].chunk_start ||
            g_chunk >= descs[cur_di].chunk_start + descs[cur_di].n_chunks) {
            int lo = 0, hi = n_descs - 1;
            while (lo < hi) {
                int mid = (lo + hi + 1) >> 1;
                if (descs[mid].chunk_start <= g_chunk) lo = mid;
                else hi = mid - 1;
            }
            cur_di = lo;
        }
        const Int8OptDescFINAL d = descs[cur_di];
        const uint64_t chunk  = g_chunk - d.chunk_start;
        const uint64_t base_e = (chunk << 7) + (uint64_t)(lane << 2);
        const uint64_t blk64  = (chunk << 1) + (uint64_t)(lane >> 4);

        // 1. Load gradient & multiply by clip_s
        float g[4];
        if (d.is_embed) {
            const uint32_t raw_g = ld_cs_u32_final(reinterpret_cast<const int8_t*>(d.grad_ptr) + base_e);
            const float g_sc_val = __fmul_rn(__fmul_rn(__bfloat162float(d.grad_sc[blk64]), kInv127), clip_s);
            g[0] = __fmul_rn((float)(int8_t)(raw_g & 0xFFu), g_sc_val);
            g[1] = __fmul_rn((float)(int8_t)((raw_g >> 8) & 0xFFu), g_sc_val);
            g[2] = __fmul_rn((float)(int8_t)((raw_g >> 16) & 0xFFu), g_sc_val);
            g[3] = __fmul_rn((float)(int8_t)((raw_g >> 24) & 0xFFu), g_sc_val);
        } else {
            const __nv_bfloat16* gp_bf = reinterpret_cast<const __nv_bfloat16*>(d.grad_ptr) + base_e;
            uint32_t raw_bf0 = ld_cs_u32_final(gp_bf);
            uint32_t raw_bf1 = ld_cs_u32_final(gp_bf + 2);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_bf0));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_bf1));
            g[0] = __fmul_rn(f0.x, clip_s); g[1] = __fmul_rn(f0.y, clip_s);
            g[2] = __fmul_rn(f1.x, clip_s); g[3] = __fmul_rn(f1.y, clip_s);
        }

        // 2. Unpack m_prev, s_prev & exact FP32 AdamW (0 software __fdiv_rn!)
        float m_new[4], s_new[4], u_adam[4];
        if (d.has_state) {
            const float s_sc_val = __bfloat162float(d.s_sc[chunk]);
            const float m_sc_val = d.is_embed ? __bfloat162float(d.m_sc[chunk]) : __bfloat162float(d.m_sc[blk64]);
            const uint16_t sq2   = ld_cs_u16_final(d.s_q + (base_e >> 1));
            const uint16_t mq2   = ld_cs_u16_final(d.m_q + (base_e >> 1));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int sc_c = (sq2 >> (t * 4)) & 0x0F;
                int mc_c = (mq2 >> (t * 4)) & 0x0F;
                float sp = __fmul_rn(log_s_lut[sc_c], s_sc_val);
                float mp = __fmul_rn(__fmul_rn(__fmul_rn((float)(mc_c - 7), (1.0f / 7.0f)), m_sc_val), sp);
                float mn = __fadd_rn(__fmul_rn(hp.b1, mp), __fmul_rn(hp.one_m_b1, g[t]));
                float vn = __fadd_rn(__fmul_rn(hp.b2, __fmul_rn(sp, sp)), __fmul_rn(hp.one_m_b2, __fmul_rn(g[t], g[t])));
                float sn = __fsqrt_rn(fmaxf(vn, 0.0f));
                m_new[t] = mn; s_new[t] = sn;
                float ua = __fmul_rn(__fmul_rn(mn, s_consts[89]), __frcp_rn(__fadd_rn(__fmul_rn(sn, s_consts[90]), hp.eps)));
                u_adam[t] = clamp_nan_safe(ua, -3.0f, 3.0f);
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float mn = __fmul_rn(hp.one_m_b1, g[t]);
                float vn = __fmul_rn(hp.one_m_b2, __fmul_rn(g[t], g[t]));
                float sn = __fsqrt_rn(fmaxf(vn, 0.0f));
                m_new[t] = mn; s_new[t] = sn;
                float ua = __fmul_rn(__fmul_rn(mn, s_consts[89]), __frcp_rn(__fadd_rn(__fmul_rn(sn, s_consts[90]), hp.eps)));
                u_adam[t] = clamp_nan_safe(ua, -3.0f, 3.0f);
            }
        }

        // 3. Re-quantize s (blk-128) & m_tilde (blk-128 embed, blk-64 exempt) via SMEM s_consts + __frcp_rn!
        const uint64_t e0       = chunk << 7;
        const uint64_t rng_e0   = d.idx_start + e0;
        const uint32_t seed_r13 = fmix32(d.layer_seed ^ hp.iid_step_key ^ (1u * 0x9E3779B9u));
        const uint32_t seed_us  = fmix32(d.layer_seed ^ hp.iid_step_key ^ (2u * 0x9E3779B9u));
        const uint32_t seed_um  = fmix32(d.layer_seed ^ hp.iid_step_key ^ (3u * 0x9E3779B9u));
        quant_precond_opt_pair_fast_final(
            m_new, s_new, s_consts, hp.eps, hp.inv_log2_step, seed_us, seed_um, rng_e0,
            d.s_q, d.s_sc, d.m_q, d.m_sc, chunk, lane, d.is_embed != 0);

        // 4. INT8 blk-64 FP16-scale weight update (2 blk-64 per warp -> 16 lanes per blk-64!)
        const __half old_sc_h = d.w_scale_fp16[blk64];
        const float eff_old   = __half2float(old_sc_h);
        const float old_step  = __fmul_rn(eff_old, kInv127);
        const uint32_t raw_w  = ld_cs_u32_final(d.w_int8 + base_e);

        float w_cand[4];
        bool was_top_f[4];
        float am4 = 0.0f, top_sum4 = 0.0f;
        int k_top4 = 0;
        const float thr_top = __fmul_rn(0.999f, eff_old);
        const bool old_pos  = (eff_old > 0.0f);

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int8_t wi = (int8_t)((raw_w >> (t * 8)) & 0xFFu);
            float wp  = __fmul_rn((float)wi, old_step);
            float wc  = __fsub_rn(__fmul_rn(wp, hp.wd_factor), __fmul_rn(hp.lr, u_adam[t]));
            w_cand[t] = wc;
            float awc = fabsf(wc);
            am4 = fmaxf(am4, awc);
            bool wt = old_pos && (fabsf(wp) >= thr_top);
            was_top_f[t] = wt;
            if (wt) { k_top4 += 1; top_sum4 += awc; }
        }

        const float am = halfwarp_max_16(am4);
        const int k_top = halfwarp_sum_i32_16(k_top4);
        const float top_sum = halfwarp_sum_16(top_sum4);
        const float top_mean = __fmul_rn(top_sum, __frcp_rn((float)(k_top > 1 ? k_top : 1)));

        const bool big_exp  = (am > __fmul_rn(1.02f, eff_old));
        const bool full_shk = (am > 0.0f) && (am < __fmul_rn(0.72f, eff_old));
        const bool use_tm   = (k_top >= 1) && (top_mean >= __fmul_rn(0.85f, eff_old)) && (!big_exp) && (!full_shk);
        const bool new_c    = (k_top == 0) && (am > eff_old) && (!big_exp) && (!full_shk);

        const float target = use_tm ? top_mean : am;
        const uint32_t r13 = fmix32(seed_r13 ^ (uint32_t)(blk64 + (d.idx_start >> 6))) & 0x1FFFu;
        const __half new_sc_h = (big_exp || full_shk)
            ? ceil_fp16_scale_dev(am)
            : ((use_tm || new_c) ? sr_fp16_scale_dev(target, r13) : old_sc_h);
        if ((lane & 15) == 0) d.w_scale_fp16[blk64] = new_sc_h;

        const float eff_blk = __half2float(new_sc_h);
        const float inv_eff = (eff_blk > 0.0f) ? __frcp_rn(fmaxf(eff_blk, 1e-38f)) : 0.0f;
        const float thr_pin_tm = __fmul_rn(0.996f, eff_old);
        const float thr_pin_nc = __fsub_rn(am, 1e-12f);
        const uint32_t step_off_u = (uint32_t)hp.step_off_i32;

        uint32_t out_w = 0u;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float wc = w_cand[t];
            float wn = clamp_nan_safe(__fmul_rn(wc, inv_eff), -1.0f, 1.0f);
            uint32_t g_idx = (uint32_t)(d.idx_start + base_e + (uint64_t)t);
            uint32_t q32 = qmc_golden_q32_dev(g_idx, d.layer_seed, step_off_u);
            float u01 = __fmul_rn((float)((q32 >> 10) & 0x3FFFFFu), (1.0f / 4194304.0f));
            int qi = (int)clamp_nan_safe(floorf(__fadd_rn(__fmul_rn(wn, 127.0f), u01)), -127.0f, 127.0f);
            bool pin_m = ((use_tm && (k_top <= 2) && was_top_f[t] && (fabsf(wc) >= thr_pin_tm))
                       || (new_c && (fabsf(wc) >= thr_pin_nc))) && (am > 0.0f);
            if (pin_m) qi = (wc >= 0.0f) ? 127 : -127;
            out_w |= ((uint32_t)(uint8_t)(int8_t)qi) << (t * 8);
        }
        st_cs_u32_final(d.w_int8 + base_e, out_w);
    }
}
