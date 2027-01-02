#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v28 Native Forge3D & Gated DeltaNet Kernels
//   1. Zero-Sync Document & MRoPE Utilities (`doc_ids_to_pos`, `mrope_cos_sin`, `mask_cross_doc_targets`)
//   2. Fast Warp-Per-Row H=128 ZeroCentered/Standard FP8SavedRMSNorm (`q_norm`, `k_norm`, `out_norm`)
//   3. Gated GQA QK-Norm Split/Merge + Partial Interleaved MRoPE + `doc_ids`-Isolated `sm_120a` FP8 FA2
//   4. 5-Kernel Native `sm_120a` Fused Chunkwise WY Gated DeltaNet (C=64, D=128, <=48KB SMEM, 0 spills, 0 atomics):
//      - GDN-1A/B: `gdn_conv1d_silu_l2norm_{fwd,bwd}_final_kernel` (doc-isolated 4-tap causal conv1d + SiLU + L2 norm)
//      - GDN-2:    `gdn_wy_prep_fwd_final_kernel` (segmented cumsum + exact FP32 64x64 L^{-1} + HMMA W/U_raw/A_intra)
//      - GDN-3:    `gdn_chunk_state_fwd_final_kernel` (register-resident FP32 S_T[128,64] HMMA recurrence)
//      - GDN-4A/B: `gdn_outnorm_silu_gate_{fwd,bwd}_final_kernel` (ZeroCenteredRMSNorm * silu(z), 0-atomic dW)
//      - GDN-5A/B: `gdn_chunk_state_bwd_final_kernel` + `gdn_wy_bwd_final_kernel` (exact reverse WY + segmented cumsum)

// =============================================================================
// 0. sm_120a BF16 HMMA.16816 & Bank-Free SMEM Swizzle Helpers
// =============================================================================

static __device__ __forceinline__ void mma_m16n8k16_bf16_final(
    float d[4], const uint32_t a[4], const uint32_t b[2])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ void ldmatrix_x4_trans_final(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// Bank-free XOR swizzle for BF16 matrices in SMEM (c8 = 8-BF16 / 16-byte chunk index)
static __device__ __forceinline__ int swz_bf16_16_final(int row, int c8) {
    return row * 16 + ((c8 ^ ((row >> 2) & 1)) << 3);
}
static __device__ __forceinline__ int swz_bf16_32_final(int row, int c8) {
    return row * 32 + ((c8 ^ ((row >> 1) & 3)) << 3);
}
static __device__ __forceinline__ int swz_bf16_64_final(int row, int c8) {
    return row * 64 + ((c8 ^ (row & 7)) << 3);
}
static __device__ __forceinline__ int swz_bf16_128_final(int row, int c8) {
    return row * 128 + ((c8 ^ (row & 7)) << 3);
}
static __device__ __forceinline__ int swz_bf16_elem_16_final(int row, int col) {
    return row * 16 + (((col >> 3) ^ ((row >> 2) & 1)) << 3) + (col & 7);
}
static __device__ __forceinline__ int swz_bf16_elem_32_final(int row, int col) {
    return row * 32 + (((col >> 3) ^ ((row >> 1) & 3)) << 3) + (col & 7);
}
static __device__ __forceinline__ int swz_bf16_elem_64_final(int row, int col) {
    return row * 64 + (((col >> 3) ^ (row & 7)) << 3) + (col & 7);
}
static __device__ __forceinline__ int swz_bf16_elem_128_final(int row, int col) {
    return row * 128 + (((col >> 3) ^ (row & 7)) << 3) + (col & 7);
}

// Helpers to load A/B fragments from swizzled [R, 16/32/64/128] BF16 SMEM
template <int COLS>
static __device__ __forceinline__ int swz_bf16_c_final(int row, int c8) {
    if constexpr (COLS == 16) return swz_bf16_16_final(row, c8);
    else if constexpr (COLS == 32) return swz_bf16_32_final(row, c8);
    else if constexpr (COLS == 64) return swz_bf16_64_final(row, c8);
    else return swz_bf16_128_final(row, c8);
}

template <int COLS>
static __device__ __forceinline__ int swz_bf16_elem_c_final(int row, int col) {
    if constexpr (COLS == 16) return swz_bf16_elem_16_final(row, col);
    else if constexpr (COLS == 32) return swz_bf16_elem_32_final(row, col);
    else if constexpr (COLS == 64) return swz_bf16_elem_64_final(row, col);
    else return swz_bf16_elem_128_final(row, col);
}

// Load A[m0..m0+15, k0..k0+15] from row-major SMEM [*, COLS]
template <int COLS>
static __device__ __forceinline__ void ld_a_bf16_final(
    uint32_t a[4], const __nv_bfloat16* sm, int m0, int k0, int lane)
{
    int r  = m0 + (lane & 15);
    int c8 = (k0 >> 3) + (lane >> 4);
    ldmatrix_x4_final(a[0], a[1], a[2], a[3], sm + swz_bf16_c_final<COLS>(r, c8));
}

// Load A^T[m0..m0+15, k0..k0+15] from row-major SMEM_orig[k0..k0+15, m0..m0+15]
template <int COLS>
static __device__ __forceinline__ void ld_at_bf16_final(
    uint32_t a[4], const __nv_bfloat16* sm, int m0, int k0, int lane)
{
    int k  = k0 + (lane & 15);
    int c8 = (m0 >> 3) + (lane >> 4);
    uint32_t t0, t1, t2, t3;
    ldmatrix_x4_trans_final(t0, t1, t2, t3, sm + swz_bf16_c_final<COLS>(k, c8));
    a[0] = t0; a[1] = t2; a[2] = t1; a[3] = t3;
}

// Load B_row[n0..n0+15, k0..k0+15] (for C = A @ B_row^T) -> ba[2] (n0..n0+7), bb[2] (n0+8..n0+15)
template <int COLS>
static __device__ __forceinline__ void ld_bt_bf16_final(
    uint32_t ba[2], uint32_t bb[2], const __nv_bfloat16* sm, int n0, int k0, int lane)
{
    int n  = n0 + ((lane >> 4) * 8) + (lane & 7);
    int c8 = (k0 >> 3) + ((lane >> 3) & 1);
    ldmatrix_x4_final(ba[0], ba[1], bb[0], bb[1], sm + swz_bf16_c_final<COLS>(n, c8));
}

// Load B_kn[k0..k0+15, n0..n0+15] (for C = A @ B_kn) -> ba[2] (n0..n0+7), bb[2] (n0+8..n0+15)
template <int COLS>
static __device__ __forceinline__ void ld_b_bf16_final(
    uint32_t ba[2], uint32_t bb[2], const __nv_bfloat16* sm, int k0, int n0, int lane)
{
    int k  = k0 + (lane & 15);
    int c8 = (n0 >> 3) + (lane >> 4);
    ldmatrix_x4_trans_final(ba[0], ba[1], bb[0], bb[1], sm + swz_bf16_c_final<COLS>(k, c8));
}

// Store 4-warp [64, COLS] MMA accumulator (each warp owns 16 rows x COLS cols = NT_N n8 tiles) to swizzled SMEM BF16
template <int COLS>
static __device__ __forceinline__ void store_acc_to_swz_bf16_final(
    __nv_bfloat16* sm, float acc[][4], int m_warp, int grp, int c4)
{
    constexpr int NT = COLS >> 3;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int col = nt * 8 + c4 * 2;
        int c8  = col >> 3;
        int r0  = m_warp + grp;
        int r1  = r0 + 8;
        int o0  = swz_bf16_c_final<COLS>(r0, c8) + (col & 7);
        int o1  = swz_bf16_c_final<COLS>(r1, c8) + (col & 7);
        *reinterpret_cast<__nv_bfloat162*>(sm + o0) = __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
        *reinterpret_cast<__nv_bfloat162*>(sm + o1) = __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
    }
}

// Store 4-warp [64, COLS] MMA accumulator directly to contiguous GMEM BF16
template <int COLS>
static __device__ __forceinline__ void store_acc_to_gmem_bf16_final(
    __nv_bfloat16* dst, float acc[][4], int m_warp, int grp, int c4, int row_stride = COLS)
{
    constexpr int NT = COLS >> 3;
    const int r0 = m_warp + grp, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int col = nt * 8 + c4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(dst + (size_t)r0 * (size_t)row_stride + col) =
            __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
        *reinterpret_cast<__nv_bfloat162*>(dst + (size_t)r1 * (size_t)row_stride + col) =
            __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
    }
}

// =============================================================================
// 1. Zero-Sync Document & MRoPE Utilities
// =============================================================================

template <typename DocT>
__global__ __launch_bounds__(256, 4) void doc_ids_to_pos_final_kernel(
    const DocT* __restrict__ doc_ids,
    int64_t* __restrict__ doc_pos_out_opt,
    int32_t* __restrict__ seg_ids_i32_out,
    int B, int S)
{
    const int b = (int)blockIdx.x;
    if (b >= B) return;
    const int tid = (int)threadIdx.x;
    const DocT* src = doc_ids + (size_t)b * (size_t)S;
    int64_t* dst_p  = (doc_pos_out_opt != nullptr) ? (doc_pos_out_opt + (size_t)b * (size_t)S) : nullptr;
    int32_t* dst_d  = seg_ids_i32_out + (size_t)b * (size_t)S;

    __shared__ int64_t sm_doc[256];
    __shared__ int32_t sm_a[256];
    __shared__ int32_t sm_b[256];
    __shared__ int64_t sm_prev_doc;
    __shared__ int32_t sm_prev_start;

    if (tid == 0) {
        sm_prev_doc = 0LL;
        sm_prev_start = 0;
    }
    __syncthreads();

    for (int s0 = 0; s0 < S; s0 += 256) {
        const int t = s0 + tid;
        int64_t d = (t < S) ? (int64_t)src[t] : 0LL;
        sm_doc[tid] = d;
        __syncthreads();

        int64_t prev_d = (tid == 0) ? sm_prev_doc : sm_doc[tid - 1];
        int32_t start_v = -1;
        if (t < S && (t == 0 || d != prev_d)) start_v = t;
        sm_a[tid] = start_v;
        __syncthreads();

        // Exact 8-step inclusive Hillis-Steele max scan across 256 elements (ping-pong -> 0 WAR races)
        #pragma unroll
        for (int off = 1; off < 256; off <<= 1) {
            int32_t v = sm_a[tid];
            if (tid >= off) {
                int32_t o = sm_a[tid - off];
                if (o > v) v = o;
            }
            sm_b[tid] = v;
            __syncthreads();
            sm_a[tid] = sm_b[tid];
            __syncthreads();
        }

        int32_t max_st = sm_a[tid];
        if (sm_prev_start > max_st) max_st = sm_prev_start;
        if (t < S) {
            if (dst_p != nullptr) dst_p[t] = (int64_t)(t - max_st);
            // v33 P1-3: emit monotonic contiguous segment ID `max_st >= 0` (unique per contiguous run, idempotent!)
            dst_d[t] = max_st;
        }
        __syncthreads();
        if (tid == 255) {
            sm_prev_doc = sm_doc[255];
            int32_t end_st = sm_a[255];
            if (sm_prev_start > end_st) end_st = sm_prev_start;
            sm_prev_start = end_st;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 4) void mrope_cos_sin_final_kernel(
    const int64_t* __restrict__ pos_ids_opt,
    const float* __restrict__ inv_freq,
    const int64_t* __restrict__ axis_map,
    float mscale,
    int B_cos, int S, int n_pairs, int pos_ndim,
    float* __restrict__ cos_out,
    float* __restrict__ sin_out)
{
    const int64_t total = (int64_t)B_cos * (int64_t)S * (int64_t)n_pairs;
    for (int64_t idx = (int64_t)blockIdx.x * 256LL + (int64_t)threadIdx.x; idx < total; idx += (int64_t)gridDim.x * 256LL) {
        const int p  = (int)(idx % (int64_t)n_pairs);
        const int64_t bs = idx / (int64_t)n_pairs;
        const int s  = (int)(bs % (int64_t)S);
        const int b  = (int)(bs / (int64_t)S);

        float pos_f;
        if (pos_ids_opt == nullptr || pos_ndim == 0) {
            pos_f = (float)s;
        } else if (pos_ndim == 2) {
            pos_f = (float)pos_ids_opt[(size_t)b * (size_t)S + (size_t)s];
        } else {
            const int ax = (int)axis_map[p];
            pos_f = (float)pos_ids_opt[((size_t)ax * (size_t)B_cos + (size_t)b) * (size_t)S + (size_t)s];
        }
        double angle = (double)pos_f * (double)inv_freq[p];
        double turns = floor(angle * 0.15915494309189533577);
        float rem = (float)(angle - turns * 6.2831853071795864769);
        float sv, cv;
        __sincosf(rem, &sv, &cv);
        cos_out[idx] = cv * mscale;
        sin_out[idx] = sv * mscale;
    }
}

__global__ __launch_bounds__(256, 4) void forge3d_mask_cross_doc_targets_final_kernel(
    const int64_t* __restrict__ labels,
    const int32_t* __restrict__ doc_ids_opt,
    int64_t* __restrict__ targets_out,
    int B, int S, int valid_len, int k_offset, int64_t ignore_index)
{
    const int64_t total = (int64_t)B * (int64_t)valid_len;
    for (int64_t idx = (int64_t)blockIdx.x * 256LL + (int64_t)threadIdx.x; idx < total; idx += (int64_t)gridDim.x * 256LL) {
        const int b = (int)(idx / (int64_t)valid_len);
        const int t = (int)(idx - (int64_t)b * (int64_t)valid_len);
        const size_t base = (size_t)b * (size_t)S;
        int64_t tgt = labels[base + (size_t)(t + k_offset + 1)];
        if (doc_ids_opt != nullptr) {
            const int32_t d0 = doc_ids_opt[base + (size_t)t];
            if (k_offset == 0) {
                if (d0 != doc_ids_opt[base + (size_t)(t + 1)]) tgt = ignore_index;
            } else {
                const int32_t dk  = doc_ids_opt[base + (size_t)(t + k_offset)];
                const int32_t dk1 = doc_ids_opt[base + (size_t)(t + k_offset + 1)];
                if (d0 != dk || d0 != dk1) tgt = ignore_index;
            }
        }
        targets_out[idx] = tgt;
    }
}

// =============================================================================
// 2. Fast Warp-Per-Row H=128 ZeroCentered/Standard RMSNorm + GQA Q/Gate Split/Merge
// =============================================================================

template <bool ZERO_CENTERED>
__global__ __launch_bounds__(256, 4) void gqa_q_split_norm_fwd_final_kernel(
    const __nv_bfloat16* __restrict__ q_gate,   // [M, Hq, 2*D] (D=128)
    const __nv_bfloat16* __restrict__ q_norm_w, // [D] or nullptr
    int M, int Hq, float eps, int has_norm,
    __nv_bfloat16* __restrict__ q_out,          // [M, Hq*D]
    uint8_t* __restrict__ q_pre_fp8,            // [M*Hq, D] or nullptr
    __nv_bfloat16* __restrict__ q_pre_sc,       // [M*Hq] or nullptr
    uint8_t* __restrict__ gate_fp8,             // [M*Hq, D]
    __nv_bfloat16* __restrict__ gate_sc)        // [M*Hq]
{
    const int row = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    const int total_rows = M * Hq;
    if (row >= total_rows) return;

    const int col = lane * 4;
    const size_t src_base = (size_t)row * 256ULL;
    const size_t dst_base = (size_t)row * 128ULL;

    // Load 4 elems of Q and 4 elems of Gate
    uint2 rq = *reinterpret_cast<const uint2*>(q_gate + src_base + (size_t)col);
    uint2 rg = *reinterpret_cast<const uint2*>(q_gate + src_base + 128ULL + (size_t)col);
    float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rq.x));
    float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rq.y));
    float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
    float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));

    // Gate -> per-head-row FP8 E4M3
    float am_g = fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y)));
    am_g = warp_max_32(am_g);
    float rsc_g = fmaxf(am_g * (1.0f / 448.0f), 1e-30f);
    float inv_g = 1.0f / rsc_g;
    if (lane == 0) gate_sc[row] = __float2bfloat16_rn(rsc_g);
    uint16_t ge0 = cvt_f32x2_to_e4m3x2_rtn(g0.x * inv_g, g0.y * inv_g);
    uint16_t ge1 = cvt_f32x2_to_e4m3x2_rtn(g1.x * inv_g, g1.y * inv_g);
    *reinterpret_cast<uint32_t*>(gate_fp8 + dst_base + (size_t)col) = (uint32_t)ge0 | ((uint32_t)ge1 << 16);

    if (has_norm) {
        float ss = q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y;
        float am_q = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q1.x), fabsf(q1.y)));
        ss = warp_sum_32(ss);
        am_q = warp_max_32(am_q);
        float rstd = rsqrtf(ss * (1.0f / 128.0f) + eps);
        if (q_pre_fp8 != nullptr) {
            float rsc_q = fmaxf(am_q * (1.0f / 448.0f), 1e-30f);
            float inv_q = 1.0f / rsc_q;
            if (lane == 0) q_pre_sc[row] = __float2bfloat16_rn(rsc_q);
            uint16_t qe0 = cvt_f32x2_to_e4m3x2_rtn(q0.x * inv_q, q0.y * inv_q);
            uint16_t qe1 = cvt_f32x2_to_e4m3x2_rtn(q1.x * inv_q, q1.y * inv_q);
            *reinterpret_cast<uint32_t*>(q_pre_fp8 + dst_base + (size_t)col) = (uint32_t)qe0 | ((uint32_t)qe1 << 16);
        }
        uint2 rw = *reinterpret_cast<const uint2*>(q_norm_w + col);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
        const float w_off = ZERO_CENTERED ? 1.0f : 0.0f;
        uint2 oq;
        *reinterpret_cast<__nv_bfloat162*>(&oq.x) = __float22bfloat162_rn(make_float2(q0.x * rstd * (w0.x + w_off), q0.y * rstd * (w0.y + w_off)));
        *reinterpret_cast<__nv_bfloat162*>(&oq.y) = __float22bfloat162_rn(make_float2(q1.x * rstd * (w1.x + w_off), q1.y * rstd * (w1.y + w_off)));
        *reinterpret_cast<uint2*>(q_out + dst_base + (size_t)col) = oq;
    } else {
        *reinterpret_cast<uint2*>(q_out + dst_base + (size_t)col) = rq;
    }
}

template <bool ZERO_CENTERED>
__global__ __launch_bounds__(256, 4) void gqa_q_merge_norm_bwd_final_kernel(
    const __nv_bfloat16* __restrict__ dq_normed, // [M*Hq, 128]
    const __nv_bfloat16* __restrict__ dgate,     // [M*Hq, 128]
    const uint8_t* __restrict__ q_pre_fp8,       // [M*Hq, 128] or nullptr
    const __nv_bfloat16* __restrict__ q_pre_sc,  // [M*Hq] or nullptr
    const __nv_bfloat16* __restrict__ q_norm_w,  // [128] or nullptr
    int total_rows, float eps, int has_norm,
    __nv_bfloat16* __restrict__ dq_gate_out,     // [M*Hq, 256]
    float* __restrict__ dw_partial)              // [gridDim.x, 128] or nullptr
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = lane * 4;

    float wv[4] = {1.f, 1.f, 1.f, 1.f};
    float dw_acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (has_norm) {
        uint2 rw = *reinterpret_cast<const uint2*>(q_norm_w + col);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
        const float w_off = ZERO_CENTERED ? 1.0f : 0.0f;
        wv[0] = w0.x + w_off; wv[1] = w0.y + w_off;
        wv[2] = w1.x + w_off; wv[3] = w1.y + w_off;
    }

    for (int row = (int)blockIdx.x * 8 + warp; row < total_rows; row += (int)gridDim.x * 8) {
        const size_t src_base = (size_t)row * 128ULL;
        const size_t dst_base = (size_t)row * 256ULL;
        uint2 rdg = *reinterpret_cast<const uint2*>(dgate + src_base + (size_t)col);
        *reinterpret_cast<uint2*>(dq_gate_out + dst_base + 128ULL + (size_t)col) = rdg;

        uint2 rdq = *reinterpret_cast<const uint2*>(dq_normed + src_base + (size_t)col);
        if (!has_norm) {
            *reinterpret_cast<uint2*>(dq_gate_out + dst_base + (size_t)col) = rdq;
        } else {
            float sc = __bfloat162float(q_pre_sc[row]);
            uint32_t e01 = *reinterpret_cast<const uint32_t*>(q_pre_fp8 + src_base + (size_t)col);
            float2 ef0 = e4m3x2_to_f32x2_dev((uint16_t)(e01 & 0xFFFFu));
            float2 ef1 = e4m3x2_to_f32x2_dev((uint16_t)(e01 >> 16));
            float xf[4] = {ef0.x * sc, ef0.y * sc, ef1.x * sc, ef1.y * sc};
            float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rdq.x));
            float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rdq.y));
            float go[4] = {g0.x, g0.y, g1.x, g1.y};

            float sx2 = xf[0]*xf[0] + xf[1]*xf[1] + xf[2]*xf[2] + xf[3]*xf[3];
            float sgwx = go[0]*wv[0]*xf[0] + go[1]*wv[1]*xf[1] + go[2]*wv[2]*xf[2] + go[3]*wv[3]*xf[3];
            sx2  = warp_sum_32(sx2);
            sgwx = warp_sum_32(sgwx);
            float rstd = rsqrtf(sx2 * (1.0f / 128.0f) + eps);
            float dot  = rstd * (sgwx * (1.0f / 128.0f));
            float gx[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float xn = xf[k] * rstd;
                dw_acc[k] += go[k] * xn;
                gx[k] = (go[k] * wv[k] - xn * dot) * rstd;
            }
            uint2 ox;
            *reinterpret_cast<__nv_bfloat162*>(&ox.x) = __float22bfloat162_rn(make_float2(gx[0], gx[1]));
            *reinterpret_cast<__nv_bfloat162*>(&ox.y) = __float22bfloat162_rn(make_float2(gx[2], gx[3]));
            *reinterpret_cast<uint2*>(dq_gate_out + dst_base + (size_t)col) = ox;
        }
    }

    if (has_norm && dw_partial != nullptr) {
        __shared__ float sm_dw[8][128];
        #pragma unroll
        for (int k = 0; k < 4; ++k) sm_dw[warp][col + k] = dw_acc[k];
        __syncthreads();
        if (tid < 128) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += sm_dw[w][tid];
            dw_partial[(size_t)blockIdx.x * 128ULL + (size_t)tid] = s;
        }
    }
}

// =============================================================================
// 3. Partial Interleaved MRoPE + Gated GQA + `doc_ids`-Isolated sm_120a FP8 FA2
// =============================================================================

template <int D>
__global__ __launch_bounds__(256, 4) void mrope_amax_single_final_kernel(
    const __nv_bfloat16* __restrict__ q_bshd,
    const __nv_bfloat16* __restrict__ k_bshd,
    const __nv_bfloat16* __restrict__ v_bshd,
    const float* __restrict__ cos_tab, // [B_cos, S, rot_pairs] or nullptr (when rotary_dim==0)
    const float* __restrict__ sin_tab,
    int B, int B_cos, int S, int H_q, int H_kv, int rotary_dim, float mscale,
    float* __restrict__ s_Q,
    float* __restrict__ s_K,
    float* __restrict__ s_V)
{
    constexpr int N_VEC8 = D >> 3;
    const int h_idx = (int)blockIdx.x;
    const int b     = (int)blockIdx.y;
    const int tid   = (int)threadIdx.x;

    const bool is_q = (h_idx < H_q);
    const bool is_k = (!is_q) && (h_idx < H_q + H_kv);
    const bool do_rope = (is_q || is_k) && (rotary_dim > 0);
    const int rot_pairs = rotary_dim >> 1;
    const int b_c = (B_cos == 1) ? 0 : b;

    const __nv_bfloat16* src;
    int h_local, row_stride;
    float* dst_sc;
    if (is_q) {
        src = q_bshd; h_local = h_idx; row_stride = H_q * D; dst_sc = s_Q + b * H_q + h_local;
    } else if (is_k) {
        src = k_bshd; h_local = h_idx - H_q; row_stride = H_kv * D; dst_sc = s_K + b * H_kv + h_local;
    } else {
        src = v_bshd; h_local = h_idx - H_q - H_kv; row_stride = H_kv * D; dst_sc = s_V + b * H_kv + h_local;
    }

    const int s_per_iter = 256 / N_VEC8;
    const int s_loc = tid / N_VEC8;
    const int v_loc = tid - s_loc * N_VEC8;
    const int col8  = v_loc * 8;
    const int p4    = v_loc * 4;
    const bool in_rot = do_rope && (col8 < rotary_dim);
    const bool in_nope_tail = do_rope && (col8 >= rotary_dim);

    float lmax = 0.0f;
    for (int s0 = 0; s0 < S; s0 += s_per_iter) {
        int s = s0 + s_loc;
        if (s < S) {
            const size_t off = ((size_t)b * (size_t)S + (size_t)s) * (size_t)row_stride + (size_t)h_local * (size_t)D + (size_t)col8;
            uint4 raw = *reinterpret_cast<const uint4*>(src + off);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            if (in_rot) {
                const size_t coff = ((size_t)b_c * (size_t)S + (size_t)s) * (size_t)rot_pairs + (size_t)p4;
                float4 cv = *reinterpret_cast<const float4*>(cos_tab + coff);
                float4 sv = *reinterpret_cast<const float4*>(sin_tab + coff);
                float y0 = f0.x * cv.x - f0.y * sv.x, y1 = f0.x * sv.x + f0.y * cv.x;
                float y2 = f1.x * cv.y - f1.y * sv.y, y3 = f1.x * sv.y + f1.y * cv.y;
                float y4 = f2.x * cv.z - f2.y * sv.z, y5 = f2.x * sv.z + f2.y * cv.z;
                float y6 = f3.x * cv.w - f3.y * sv.w, y7 = f3.x * sv.w + f3.y * cv.w;
                float m01 = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
                float m23 = fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)));
                lmax = fmaxf(lmax, fmaxf(m01, m23));
            } else {
                const float ms = in_nope_tail ? mscale : 1.0f;
                float m01 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                float m23 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
                lmax = fmaxf(lmax, fmaxf(m01, m23) * ms);
            }
        }
    }

    lmax = warp_max_32(lmax);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        v = warp_max_32(v);
        if (tid == 0) {
            *dst_sc = (v > 1e-30f && isfinite(v)) ? (v * (1.0f / 448.0f)) : 0.0f;
        }
    }
}

template <int D>
__global__ __launch_bounds__(256, 4) void mrope_quant_fp8_single_final_kernel(
    const __nv_bfloat16* __restrict__ q_bshd,
    const __nv_bfloat16* __restrict__ k_bshd,
    const __nv_bfloat16* __restrict__ v_bshd,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const float* __restrict__ s_Q,
    const float* __restrict__ s_K,
    const float* __restrict__ s_V,
    int B, int B_cos, int S, int S_pad, int H_q, int H_kv, int rotary_dim, float mscale,
    uint8_t* __restrict__ Q_r,
    uint8_t* __restrict__ K_r,
    uint8_t* __restrict__ V_r)
{
    constexpr int N_VEC8 = D >> 3;
    const int s0    = (int)blockIdx.x * 64;
    const int h_idx = (int)blockIdx.y;
    const int b     = (int)blockIdx.z;
    const int tid   = (int)threadIdx.x;

    const bool is_q = (h_idx < H_q);
    const bool is_k = (!is_q) && (h_idx < H_q + H_kv);
    const bool do_rope = (is_q || is_k) && (rotary_dim > 0);
    const int rot_pairs = rotary_dim >> 1;
    const int b_c = (B_cos == 1) ? 0 : b;

    const __nv_bfloat16* src;
    uint8_t* dst;
    int h_local, row_stride;
    float sc;
    if (is_q) {
        int bh = b * H_q + h_idx;
        src = q_bshd; h_local = h_idx; row_stride = H_q * D;
        dst = Q_r + (size_t)bh * (size_t)S_pad * (size_t)D;
        sc = s_Q[bh];
    } else if (is_k) {
        h_local = h_idx - H_q; int bh = b * H_kv + h_local;
        src = k_bshd; row_stride = H_kv * D;
        dst = K_r + (size_t)bh * (size_t)S_pad * (size_t)D;
        sc = s_K[bh];
    } else {
        h_local = h_idx - H_q - H_kv; int bh = b * H_kv + h_local;
        src = v_bshd; row_stride = H_kv * D;
        dst = V_r + (size_t)bh * (size_t)S_pad * (size_t)D;
        sc = s_V[bh];
    }
    const float inv_sc = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;

    const int s_per_iter = 256 / N_VEC8;
    const int n_iters    = 64 / s_per_iter;
    const int s_loc = tid / N_VEC8;
    const int v_loc = tid - s_loc * N_VEC8;
    const int col8  = v_loc * 8;
    const int p4    = v_loc * 4;
    const bool in_rot = do_rope && (col8 < rotary_dim);
    const float inv_sc_tail = (do_rope && (col8 >= rotary_dim)) ? (inv_sc * mscale) : inv_sc;

    #pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int s = s0 + it * s_per_iter + s_loc;
        uint2 out8 = make_uint2(0u, 0u);
        if (s < S) {
            const size_t off = ((size_t)b * (size_t)S + (size_t)s) * (size_t)row_stride + (size_t)h_local * (size_t)D + (size_t)col8;
            uint4 raw = *reinterpret_cast<const uint4*>(src + off);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            if (in_rot) {
                const size_t coff = ((size_t)b_c * (size_t)S + (size_t)s) * (size_t)rot_pairs + (size_t)p4;
                float4 cv = *reinterpret_cast<const float4*>(cos_tab + coff);
                float4 sv = *reinterpret_cast<const float4*>(sin_tab + coff);
                float y0 = (f0.x * cv.x - f0.y * sv.x) * inv_sc, y1 = (f0.x * sv.x + f0.y * cv.x) * inv_sc;
                float y2 = (f1.x * cv.y - f1.y * sv.y) * inv_sc, y3 = (f1.x * sv.y + f1.y * cv.y) * inv_sc;
                float y4 = (f2.x * cv.z - f2.y * sv.z) * inv_sc, y5 = (f2.x * sv.z + f2.y * cv.z) * inv_sc;
                float y6 = (f3.x * cv.w - f3.y * sv.w) * inv_sc, y7 = (f3.x * sv.w + f3.y * cv.w) * inv_sc;
                uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(y0, y1);
                uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(y2, y3);
                uint16_t e2 = cvt_f32x2_to_e4m3x2_rtn(y4, y5);
                uint16_t e3 = cvt_f32x2_to_e4m3x2_rtn(y6, y7);
                out8 = make_uint2((uint32_t)e0 | ((uint32_t)e1 << 16), (uint32_t)e2 | ((uint32_t)e3 << 16));
            } else {
                uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(f0.x * inv_sc_tail, f0.y * inv_sc_tail);
                uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(f1.x * inv_sc_tail, f1.y * inv_sc_tail);
                uint16_t e2 = cvt_f32x2_to_e4m3x2_rtn(f2.x * inv_sc_tail, f2.y * inv_sc_tail);
                uint16_t e3 = cvt_f32x2_to_e4m3x2_rtn(f3.x * inv_sc_tail, f3.y * inv_sc_tail);
                out8 = make_uint2((uint32_t)e0 | ((uint32_t)e1 << 16), (uint32_t)e2 | ((uint32_t)e3 << 16));
            }
        }
        *reinterpret_cast<uint2*>(dst + (size_t)s * (size_t)D + (size_t)col8) = out8;
    }
}

template <int D, bool HAS_DOC, bool HAS_GATE>
__global__ __launch_bounds__(128, (D == 64) ? 3 : 2) void fa_fp8_doc_fwd_final_kernel(
    const uint8_t* __restrict__ Q_r,
    const uint8_t* __restrict__ K_r,
    const uint8_t* __restrict__ V_r,
    const float* __restrict__ s_Q,
    const float* __restrict__ s_K,
    const float* __restrict__ s_V,
    const int32_t* __restrict__ doc_ids_opt, // [B, S]
    const uint8_t* __restrict__ gate_fp8,    // [B*S*H_q, D] if HAS_GATE
    const __nv_bfloat16* __restrict__ gate_sc, // [B*S*H_q] if HAS_GATE
    __nv_bfloat16* __restrict__ O_bshd,
    uint8_t* __restrict__ O_r,
    __nv_bfloat16* __restrict__ sO_row,
    float* __restrict__ M_lse,
    int B, int S, int S_pad, int H_q, int H_kv, float sm_scale)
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
    __shared__ int32_t sm_doc_k[64];
    __shared__ int32_t sm_doc_q[64];
    __shared__ int32_t sm_dq_minmax[2];

    const int32_t* doc_row = HAS_DOC ? (doc_ids_opt + (size_t)b * (size_t)S) : nullptr;
    if constexpr (HAS_DOC) {
        if (tid < 64) {
            int rq = m_cta + tid;
            sm_doc_q[tid] = (rq < S) ? doc_row[rq] : -1;
        }
    }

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

    if constexpr (HAS_DOC) {
        if (tid == 0) {
            int dmn = 2147483647, dmx = -1;
            for (int j = 0; j < 64; ++j) {
                int dq = sm_doc_q[j];
                if (dq >= 0) { if (dq < dmn) dmn = dq; if (dq > dmx) dmx = dq; }
            }
            sm_dq_minmax[0] = dmn;
            sm_dq_minmax[1] = dmx;
        }
    }

    const int32_t doc_q0 = HAS_DOC ? sm_doc_q[warp * 16 + grp]     : 0;
    const int32_t doc_q1 = HAS_DOC ? sm_doc_q[warp * 16 + grp + 8] : 0;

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
        const int n0 = nb * 64;
        if constexpr (HAS_DOC) {
            if (tid < 64) {
                int rk = n0 + tid;
                sm_doc_k[tid] = (rk < S) ? doc_row[rk] : -2;
            }
        }
        __syncthreads();

        uint8_t* sm_k_cur = smem_raw + cur * TILE_BYTES;
        uint8_t* sm_v_cur = smem_raw + 2 * TILE_BYTES + cur * TILE_BYTES;

        // Fast O(1) whole-tile skip using hoisted sm_dq_minmax[2]!
        if constexpr (HAS_DOC) {
            int any_match = 0;
            if (tid < 64) {
                int dk = sm_doc_k[tid];
                if (dk >= sm_dq_minmax[0] && dk <= sm_dq_minmax[1]) any_match = 1;
            }
            if (__syncthreads_or(any_match) == 0) {
                continue;
            }
        }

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

        const bool need_mask = HAS_DOC || (n0 + 64 > m_warp) || (n0 + 64 > S);
        float m_new[2] = { m_i[0], m_i[1] };
        const int r0 = m_warp + grp, r1 = r0 + 8;

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int col0 = n0 + t * 8 + c4 * 2;
            int col1 = col0 + 1;
            s_acc[t][0] *= qk_scale; s_acc[t][1] *= qk_scale;
            s_acc[t][2] *= qk_scale; s_acc[t][3] *= qk_scale;
            if (need_mask) {
                int32_t dk0 = HAS_DOC ? sm_doc_k[t * 8 + c4 * 2]     : 0;
                int32_t dk1 = HAS_DOC ? sm_doc_k[t * 8 + c4 * 2 + 1] : 0;
                if (col0 > r0 || col0 >= S || (HAS_DOC && dk0 != doc_q0)) s_acc[t][0] = -INFINITY;
                if (col1 > r0 || col1 >= S || (HAS_DOC && dk1 != doc_q0)) s_acc[t][1] = -INFINITY;
                if (col0 > r1 || col0 >= S || (HAS_DOC && dk0 != doc_q1)) s_acc[t][2] = -INFINITY;
                if (col1 > r1 || col1 >= S || (HAS_DOC && dk1 != doc_q1)) s_acc[t][3] = -INFINITY;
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

    float inv_l0 = (l_i[0] > 0.f) ? (v_scale / l_i[0]) : 0.f;
    float inv_l1 = (l_i[1] > 0.f) ? (v_scale / l_i[1]) : 0.f;
    const int r0 = m_warp + grp, r1 = r0 + 8;
    const int row_stride = H_q * D;
    float* M_head = M_lse ? (M_lse + (size_t)bh_q * (size_t)S) : nullptr;
    uint8_t* O_r_head = O_r ? (O_r + (size_t)bh_q * (size_t)S_pad * (size_t)D) : nullptr;
    __nv_bfloat16* sO_head = sO_row ? (sO_row + (size_t)bh_q * (size_t)S) : nullptr;

    if (c4 == 0 && M_head != nullptr) {
        if (r0 < S) M_head[r0] = (l_i[0] > 0.f) ? (m_i[0] + log2f(fmaxf(l_i[0], 1e-30f))) : 0.f;
        if (r1 < S) M_head[r1] = (l_i[1] > 0.f) ? (m_i[1] + log2f(fmaxf(l_i[1], 1e-30f))) : 0.f;
    }

    // Epilogue row r0
    float am0 = 0.f;
    #pragma unroll
    for (int dt = 0; dt < NT_D; ++dt) {
        o_acc[dt][0] *= inv_l0;
        o_acc[dt][1] *= inv_l0;
        am0 = fmaxf(am0, fmaxf(fabsf(o_acc[dt][0]), fabsf(o_acc[dt][1])));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    if (r0 < S) {
        __nv_bfloat16 sc0_bf = ceil_bf16_scale_dev(fmaxf(am0 * (1.0f / 448.0f), 1e-30f));
        float inv_sc0 = (am0 > 1e-30f) ? (1.0f / __bfloat162float(sc0_bf)) : 0.0f;
        if (c4 == 0 && sO_head != nullptr) sO_head[r0] = sc0_bf;
        const size_t gh_idx0 = ((size_t)b * (size_t)S + (size_t)r0) * (size_t)H_q + (size_t)hq;
        const float gsc0 = HAS_GATE ? __bfloat162float(gate_sc[gh_idx0]) : 1.0f;
        const uint8_t* gptr0 = HAS_GATE ? (gate_fp8 + gh_idx0 * (size_t)D) : nullptr;
        __nv_bfloat16* o_dst = O_bshd + ((size_t)b * (size_t)S + (size_t)r0) * (size_t)row_stride + (size_t)hq * (size_t)D;
        uint8_t* or_dst = O_r_head ? (O_r_head + (size_t)r0 * (size_t)D) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            float v0 = o_acc[dt][0], v1 = o_acc[dt][1];
            if (or_dst != nullptr) {
                *reinterpret_cast<uint16_t*>(or_dst + col) = cvt_f32x2_to_e4m3x2_rtn(v0 * inv_sc0, v1 * inv_sc0);
            }
            if constexpr (HAS_GATE) {
                float2 gf = e4m3x2_to_f32x2_dev(*reinterpret_cast<const uint16_t*>(gptr0 + col));
                v0 *= 1.0f / (1.0f + __expf(-(gf.x * gsc0)));
                v1 *= 1.0f / (1.0f + __expf(-(gf.y * gsc0)));
            }
            *reinterpret_cast<__nv_bfloat162*>(o_dst + col) = __float22bfloat162_rn(make_float2(v0, v1));
        }
    }

    // Epilogue row r1
    float am1 = 0.f;
    #pragma unroll
    for (int dt = 0; dt < NT_D; ++dt) {
        o_acc[dt][2] *= inv_l1;
        o_acc[dt][3] *= inv_l1;
        am1 = fmaxf(am1, fmaxf(fabsf(o_acc[dt][2]), fabsf(o_acc[dt][3])));
    }
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    if (r1 < S) {
        __nv_bfloat16 sc1_bf = ceil_bf16_scale_dev(fmaxf(am1 * (1.0f / 448.0f), 1e-30f));
        float inv_sc1 = (am1 > 1e-30f) ? (1.0f / __bfloat162float(sc1_bf)) : 0.0f;
        if (c4 == 0 && sO_head != nullptr) sO_head[r1] = sc1_bf;
        const size_t gh_idx1 = ((size_t)b * (size_t)S + (size_t)r1) * (size_t)H_q + (size_t)hq;
        const float gsc1 = HAS_GATE ? __bfloat162float(gate_sc[gh_idx1]) : 1.0f;
        const uint8_t* gptr1 = HAS_GATE ? (gate_fp8 + gh_idx1 * (size_t)D) : nullptr;
        __nv_bfloat16* o_dst = O_bshd + ((size_t)b * (size_t)S + (size_t)r1) * (size_t)row_stride + (size_t)hq * (size_t)D;
        uint8_t* or_dst = O_r_head ? (O_r_head + (size_t)r1 * (size_t)D) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            float v0 = o_acc[dt][2], v1 = o_acc[dt][3];
            if (or_dst != nullptr) {
                *reinterpret_cast<uint16_t*>(or_dst + col) = cvt_f32x2_to_e4m3x2_rtn(v0 * inv_sc1, v1 * inv_sc1);
            }
            if constexpr (HAS_GATE) {
                float2 gf = e4m3x2_to_f32x2_dev(*reinterpret_cast<const uint16_t*>(gptr1 + col));
                v0 *= 1.0f / (1.0f + __expf(-(gf.x * gsc1)));
                v1 *= 1.0f / (1.0f + __expf(-(gf.y * gsc1)));
            }
            *reinterpret_cast<__nv_bfloat162*>(o_dst + col) = __float22bfloat162_rn(make_float2(v0, v1));
        }
    }
}

template <int D, bool HAS_GATE>
__global__ __launch_bounds__(256, 4) void fa_bwd_gate_delta_do_amax_final_kernel(
    const uint8_t* __restrict__ O_r,
    const __nv_bfloat16* __restrict__ sO_row,
    const __nv_bfloat16* __restrict__ dO_gated_bshd,
    const uint8_t* __restrict__ gate_fp8,
    const __nv_bfloat16* __restrict__ gate_sc,
    int B, int H_q, int S, int S_pad,
    __nv_bfloat16* __restrict__ dO_pre_bshd, // only written if HAS_GATE
    __nv_bfloat16* __restrict__ dGate_bshd,  // only written if HAS_GATE
    float* __restrict__ Delta,
    float* __restrict__ s_dO)
{
    constexpr int E_PER_T = D >> 5; // 2 for D=64, 4 for D=128
    const int bh = (int)blockIdx.x;
    const int b  = bh / H_q;
    const int hq = bh - b * H_q;
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = lane * E_PER_T;

    const uint8_t* Or_h = O_r + (size_t)bh * (size_t)S_pad * (size_t)D;
    const __nv_bfloat16* sO_h = sO_row + (size_t)bh * (size_t)S;
    float* Del_h = Delta + (size_t)bh * (size_t)S;
    const int row_stride = H_q * D;

    float head_max = 0.0f;
    for (int s = warp; s < S; s += 8) {
        const float so = __bfloat162float(sO_h[s]);
        const size_t o_off  = (size_t)s * (size_t)D + (size_t)col;
        const size_t do_off = ((size_t)b * (size_t)S + (size_t)s) * (size_t)row_stride + (size_t)hq * (size_t)D + (size_t)col;
        const size_t gh_idx = ((size_t)b * (size_t)S + (size_t)s) * (size_t)H_q + (size_t)hq;
        const float gsc     = HAS_GATE ? __bfloat162float(gate_sc[gh_idx]) : 1.0f;
        const uint8_t* gptr = HAS_GATE ? (gate_fp8 + gh_idx * (size_t)D + (size_t)col) : nullptr;

        float dot = 0.0f;
        if constexpr (E_PER_T == 2) {
            float2 ov = e4m3x2_to_f32x2_dev(*reinterpret_cast<const uint16_t*>(Or_h + o_off));
            float2 dv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dO_gated_bshd + do_off));
            ov.x *= so; ov.y *= so;
            if constexpr (HAS_GATE) {
                float2 gf = e4m3x2_to_f32x2_dev(*reinterpret_cast<const uint16_t*>(gptr));
                float s0 = 1.0f / (1.0f + __expf(-(gf.x * gsc)));
                float s1 = 1.0f / (1.0f + __expf(-(gf.y * gsc)));
                float dp0 = dv.x * s0, dp1 = dv.y * s1;
                float dg0 = dv.x * ov.x * s0 * (1.0f - s0), dg1 = dv.y * ov.y * s1 * (1.0f - s1);
                *reinterpret_cast<__nv_bfloat162*>(dO_pre_bshd + do_off) = __float22bfloat162_rn(make_float2(dp0, dp1));
                *reinterpret_cast<__nv_bfloat162*>(dGate_bshd + do_off)  = __float22bfloat162_rn(make_float2(dg0, dg1));
                dv.x = dp0; dv.y = dp1;
            }
            dot = ov.x * dv.x + ov.y * dv.y;
            head_max = fmaxf(head_max, fmaxf(fabsf(dv.x), fabsf(dv.y)));
        } else {
            uint32_t e01 = *reinterpret_cast<const uint32_t*>(Or_h + o_off);
            float2 ov0 = e4m3x2_to_f32x2_dev((uint16_t)(e01 & 0xFFFFu));
            float2 ov1 = e4m3x2_to_f32x2_dev((uint16_t)(e01 >> 16));
            uint2 rd = *reinterpret_cast<const uint2*>(dO_gated_bshd + do_off);
            float2 dv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rd.x));
            float2 dv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rd.y));
            ov0.x *= so; ov0.y *= so; ov1.x *= so; ov1.y *= so;
            if constexpr (HAS_GATE) {
                uint32_t ge01 = *reinterpret_cast<const uint32_t*>(gptr);
                float2 gf0 = e4m3x2_to_f32x2_dev((uint16_t)(ge01 & 0xFFFFu));
                float2 gf1 = e4m3x2_to_f32x2_dev((uint16_t)(ge01 >> 16));
                float s0 = 1.0f / (1.0f + __expf(-(gf0.x * gsc)));
                float s1 = 1.0f / (1.0f + __expf(-(gf0.y * gsc)));
                float s2 = 1.0f / (1.0f + __expf(-(gf1.x * gsc)));
                float s3 = 1.0f / (1.0f + __expf(-(gf1.y * gsc)));
                uint2 odp, odg;
                *reinterpret_cast<__nv_bfloat162*>(&odp.x) = __float22bfloat162_rn(make_float2(dv0.x * s0, dv0.y * s1));
                *reinterpret_cast<__nv_bfloat162*>(&odp.y) = __float22bfloat162_rn(make_float2(dv1.x * s2, dv1.y * s3));
                *reinterpret_cast<__nv_bfloat162*>(&odg.x) = __float22bfloat162_rn(make_float2(dv0.x * ov0.x * s0 * (1.f - s0), dv0.y * ov0.y * s1 * (1.f - s1)));
                *reinterpret_cast<__nv_bfloat162*>(&odg.y) = __float22bfloat162_rn(make_float2(dv1.x * ov1.x * s2 * (1.f - s2), dv1.y * ov1.y * s3 * (1.f - s3)));
                *reinterpret_cast<uint2*>(dO_pre_bshd + do_off) = odp;
                *reinterpret_cast<uint2*>(dGate_bshd + do_off)  = odg;
                dv0.x *= s0; dv0.y *= s1; dv1.x *= s2; dv1.y *= s3;
            }
            dot = ov0.x * dv0.x + ov0.y * dv0.y + ov1.x * dv1.x + ov1.y * dv1.y;
            head_max = fmaxf(head_max, fmaxf(fmaxf(fabsf(dv0.x), fabsf(dv0.y)), fmaxf(fabsf(dv1.x), fabsf(dv1.y))));
        }
        dot = warp_sum_32(dot);
        if (lane == 0) Del_h[s] = dot;
    }

    head_max = warp_max_32(head_max);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = head_max;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        v = warp_max_32(v);
        if (tid == 0) {
            s_dO[bh] = (v > 1e-30f && isfinite(v)) ? (v * (1.0f / 448.0f)) : 0.0f;
        }
    }
}

template <int D, bool HAS_DOC>
__global__ __launch_bounds__(128, 2) void fa_fp8_doc_bwd_dkdv_final_kernel(
    const uint8_t* __restrict__ Q_r,
    const uint8_t* __restrict__ K_r,
    const uint8_t* __restrict__ V_r,
    const uint8_t* __restrict__ dO_r,
    const float* __restrict__ s_Q,
    const float* __restrict__ s_K,
    const float* __restrict__ s_V,
    const float* __restrict__ s_dO,
    const float* __restrict__ M_lse,
    const float* __restrict__ Delta,
    const int32_t* __restrict__ doc_ids_opt,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ dK_bshd,
    __nv_bfloat16* __restrict__ dV_bshd,
    int B, int B_cos, int S, int S_pad, int H_q, int H_kv, int rotary_dim, float mscale, float sm_scale)
{
    constexpr int KC_D  = D >> 5;
    constexpr int DT_16 = D >> 4;
    constexpr int NT_D  = D >> 3;
    constexpr int TILE_BYTES = 64 * D;
    constexpr int CP_ITERS   = (D == 128) ? 4 : 2;
    constexpr int CP_R_SHIFT = (D == 128) ? 3 : 2;
    constexpr int CP_C_MASK  = (D == 128) ? 7 : 3;
    constexpr int CP_R_STEP  = (D == 128) ? 16 : 32;

    const int pid_n  = (int)blockIdx.x;
    const int bh_kv  = (int)blockIdx.y;
    const int b      = bh_kv / H_kv;
    const int hkv    = bh_kv - b * H_kv;
    const int gqa    = H_q / H_kv;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int c4   = lane & 3;
    const int n_cta  = pid_n * 64;
    const int n_warp = n_cta + warp * 16;

    const float sk = s_K[bh_kv];
    const float sv = s_V[bh_kv];

    extern __shared__ uint8_t smem_raw[];
    uint8_t* sm_K  = smem_raw;
    uint8_t* sm_V  = smem_raw + TILE_BYTES;
    uint8_t* sm_Q  = smem_raw + 2 * TILE_BYTES;
    uint8_t* sm_dO = smem_raw + 3 * TILE_BYTES;
    float* sm_M    = reinterpret_cast<float*>(smem_raw + 4 * TILE_BYTES);
    float* sm_Del  = sm_M + 64;
    __shared__ int32_t sm_doc_k[64];
    __shared__ int32_t sm_doc_q[64];
    __shared__ int32_t sm_dk_minmax[2];
    __shared__ __nv_bfloat162 sm_pt[16][128];

    if constexpr (HAS_DOC) {
        if (tid < 64) {
            int rk = n_cta + tid;
            sm_doc_k[tid] = (rk < S) ? doc_ids_opt[(size_t)b * (size_t)S + (size_t)rk] : -1;
        }
    }

    const uint8_t* K_base = K_r + (size_t)bh_kv * (size_t)S_pad * (size_t)D;
    const uint8_t* V_base = V_r + (size_t)bh_kv * (size_t)S_pad * (size_t)D;

    #pragma unroll
    for (int it = 0; it < CP_ITERS; ++it) {
        int r = it * CP_R_STEP + (tid >> CP_R_SHIFT);
        int c16 = tid & CP_C_MASK;
        size_t g_off = (size_t)(n_cta + r) * (size_t)D + (size_t)(c16 << 4);
        int s_off = swz_64xD_final<D>(r, c16);
        cp_async_16_final(sm_K + s_off, K_base + g_off);
        cp_async_16_final(sm_V + s_off, V_base + g_off);
    }
    cp_async_commit_final();
    cp_async_wait_final<0>();
    __syncthreads();

    if constexpr (HAS_DOC) {
        if (tid == 0) {
            int dmn = 2147483647, dmx = -1;
            for (int j = 0; j < 64; ++j) {
                int dk = sm_doc_k[j];
                if (dk >= 0) { if (dk < dmn) dmn = dk; if (dk > dmx) dmx = dk; }
            }
            sm_dk_minmax[0] = dmn;
            sm_dk_minmax[1] = dmx;
        }
        __syncthreads();
    }

    float dv_acc[NT_D][4], dk_acc[NT_D][4];
    #pragma unroll
    for (int d = 0; d < NT_D; ++d) {
        dv_acc[d][0] = 0.f; dv_acc[d][1] = 0.f; dv_acc[d][2] = 0.f; dv_acc[d][3] = 0.f;
        dk_acc[d][0] = 0.f; dk_acc[d][1] = 0.f; dk_acc[d][2] = 0.f; dk_acc[d][3] = 0.f;
    }

    float dv_scale_run = 0.f;
    float dk_scale_run = 0.f;

    const int m_blocks = (S + 63) >> 6;
    for (int g = 0; g < gqa; ++g) {
        const int hq   = hkv * gqa + g;
        const int bh_q = b * H_q + hq;
        const float sq  = s_Q[bh_q];
        const float sdo = s_dO[bh_q];
        if (sdo <= 0.f) continue;

        const float qk_scale = sm_scale * sq * sk * 1.4426950408889634f;
        const float dp_scale = sv * sdo;

        if (sdo > dv_scale_run) {
            if (dv_scale_run > 0.f) {
                float r = dv_scale_run / sdo;
                #pragma unroll
                for (int d = 0; d < NT_D; ++d) {
                    dv_acc[d][0] *= r; dv_acc[d][1] *= r; dv_acc[d][2] *= r; dv_acc[d][3] *= r;
                }
            }
            dv_scale_run = sdo;
        }
        const float p_quant_scale = (dv_scale_run > 1e-30f) ? (448.0f * (sdo / dv_scale_run)) : 0.0f;

        const uint8_t* Q_base  = Q_r  + (size_t)bh_q * (size_t)S_pad * (size_t)D;
        const uint8_t* dO_base = dO_r + (size_t)bh_q * (size_t)S_pad * (size_t)D;
        const float* M_head    = M_lse + (size_t)bh_q * (size_t)S;
        const float* Del_head  = Delta + (size_t)bh_q * (size_t)S;

        for (int mb = pid_n; mb < m_blocks; ++mb) {
            const int m0 = mb * 64;
            if constexpr (HAS_DOC) {
                int any_m = 0;
                if (tid < 64) {
                    int rq = m0 + tid;
                    int dq = (rq < S) ? doc_ids_opt[(size_t)b * (size_t)S + (size_t)rq] : -2;
                    sm_doc_q[tid] = dq;
                    if (dq >= sm_dk_minmax[0] && dq <= sm_dk_minmax[1]) any_m = 1;
                }
                if (__syncthreads_or(any_m) == 0) continue;
            }

            if constexpr (D == 128 && HAS_DOC) {
                #pragma unroll
                for (int it = 0; it < CP_ITERS; ++it) {
                    int r = it * CP_R_STEP + (tid >> CP_R_SHIFT);
                    int c16 = tid & CP_C_MASK;
                    size_t g_off = (size_t)(m0 + r) * (size_t)D + (size_t)(c16 << 4);
                    int s_off = swz_64xD_final<D>(r, c16);
                    cp_async_16_final(sm_Q  + s_off, Q_base  + g_off);
                    cp_async_16_final(sm_dO + s_off, dO_base + g_off);
                }
                if (tid < 64) {
                    int r = m0 + tid;
                    sm_M[tid]   = (r < S) ? M_head[r]   : 0.0f;
                    sm_Del[tid] = (r < S) ? Del_head[r] : 0.0f;
                }
                cp_async_commit_final();
                cp_async_wait_final<0>();
                __syncthreads();
            } else {
                #pragma unroll 1
                for (int it = 0; it < CP_ITERS; ++it) {
                    int r = it * CP_R_STEP + (tid >> CP_R_SHIFT);
                    int c16 = tid & CP_C_MASK;
                    size_t g_off = (size_t)(m0 + r) * (size_t)D + (size_t)(c16 << 4);
                    cp_async_16_final(sm_Q + swz_64xD_final<D>(r, c16), Q_base + g_off);
                }
                cp_async_commit_final();
                #pragma unroll 1
                for (int it = 0; it < CP_ITERS; ++it) {
                    int r = it * CP_R_STEP + (tid >> CP_R_SHIFT);
                    int c16 = tid & CP_C_MASK;
                    size_t g_off = (size_t)(m0 + r) * (size_t)D + (size_t)(c16 << 4);
                    cp_async_16_final(sm_dO + swz_64xD_final<D>(r, c16), dO_base + g_off);
                }
                cp_async_commit_final();
                if (tid < 64) {
                    int r = m0 + tid;
                    sm_M[tid]   = (r < S) ? M_head[r]   : 0.0f;
                    sm_Del[tid] = (r < S) ? Del_head[r] : 0.0f;
                }
                cp_async_wait_final<1>();
                __syncthreads();
            }

            float st_acc[8][4];
            #pragma unroll
            for (int t = 0; t < 8; ++t) { st_acc[t][0]=0.f; st_acc[t][1]=0.f; st_acc[t][2]=0.f; st_acc[t][3]=0.f; }
            #pragma unroll
            for (int kc = 0; kc < KC_D; ++kc) {
                uint32_t kr[4];
                ldmatrix_x4_final(kr[0], kr[1], kr[2], kr[3], sm_K + swz_64xD_final<D>(warp * 16 + (lane & 15), kc * 2 + (lane >> 4)));
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    int m_ld = mt * 16 + ((lane >> 4) * 8) + (lane & 7);
                    int c16_ld = kc * 2 + ((lane >> 3) & 1);
                    uint32_t q0, q1, q2, q3;
                    ldmatrix_x4_final(q0, q1, q2, q3, sm_Q + swz_64xD_final<D>(m_ld, c16_ld));
                    uint32_t qa[2] = { q0, q1 }, qb[2] = { q2, q3 };
                    mma_m16n8k32_e4m3_final(st_acc[mt * 2 + 0], kr, qa);
                    mma_m16n8k32_e4m3_final(st_acc[mt * 2 + 1], kr, qb);
                }
            }

            const int r0 = n_warp + grp, r1 = r0 + 8;
            const int32_t dk_r0 = HAS_DOC ? sm_doc_k[warp * 16 + grp]     : 0;
            const int32_t dk_r1 = HAS_DOC ? sm_doc_k[warp * 16 + grp + 8] : 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                int q_col0 = t * 8 + c4 * 2;
                int q_col1 = q_col0 + 1;
                int q0_g = m0 + q_col0, q1_g = m0 + q_col1;
                float m_q0 = sm_M[q_col0], m_q1 = sm_M[q_col1];
                int32_t dq0 = HAS_DOC ? sm_doc_q[q_col0] : 0;
                int32_t dq1 = HAS_DOC ? sm_doc_q[q_col1] : 0;

                float p0 = (r0 <= q0_g && q0_g < S && r0 < S && (!HAS_DOC || dq0 == dk_r0)) ? exp2f(st_acc[t][0] * qk_scale - m_q0) : 0.f;
                float p1 = (r0 <= q1_g && q1_g < S && r0 < S && (!HAS_DOC || dq1 == dk_r0)) ? exp2f(st_acc[t][1] * qk_scale - m_q1) : 0.f;
                float p2 = (r1 <= q0_g && q0_g < S && r1 < S && (!HAS_DOC || dq0 == dk_r1)) ? exp2f(st_acc[t][2] * qk_scale - m_q0) : 0.f;
                float p3 = (r1 <= q1_g && q1_g < S && r1 < S && (!HAS_DOC || dq1 == dk_r1)) ? exp2f(st_acc[t][3] * qk_scale - m_q1) : 0.f;

                st_acc[t][0] = p0; st_acc[t][1] = p1; st_acc[t][2] = p2; st_acc[t][3] = p3;
                sm_pt[t * 2 + 0][tid] = __float22bfloat162_rn(make_float2(p0, p1));
                sm_pt[t * 2 + 1][tid] = __float22bfloat162_rn(make_float2(p2, p3));
            }

            if constexpr (!(D == 128 && HAS_DOC)) {
                cp_async_wait_final<0>();
                __syncthreads();
            }

            {
                uint32_t pt_a0[4], pt_a1[4];
                pack_f32_tiles_to_a_e4m3_final(st_acc[0], st_acc[1], st_acc[2], st_acc[3], p_quant_scale, pt_a0);
                pack_f32_tiles_to_a_e4m3_final(st_acc[4], st_acc[5], st_acc[6], st_acc[7], p_quant_scale, pt_a1);
                const int tr0 = lane, tr1 = 32 + lane;
                #pragma unroll
                for (int dt = 0; dt < DT_16; ++dt) {
                    uint32_t ba[2], bb[2], bc[2], bd[2];
                    ldmatrix_b8_x2_trans_to_b2_final(ba, bb, sm_dO + swz_64xD_final<D>(tr0, dt));
                    mma_m16n8k32_e4m3_final(dv_acc[dt*2+0], pt_a0, ba);
                    mma_m16n8k32_e4m3_final(dv_acc[dt*2+1], pt_a0, bb);
                    ldmatrix_b8_x2_trans_to_b2_final(bc, bd, sm_dO + swz_64xD_final<D>(tr1, dt));
                    mma_m16n8k32_e4m3_final(dv_acc[dt*2+0], pt_a1, bc);
                    mma_m16n8k32_e4m3_final(dv_acc[dt*2+1], pt_a1, bd);
                }
            }

            #pragma unroll
            for (int t = 0; t < 8; ++t) { st_acc[t][0]=0.f; st_acc[t][1]=0.f; st_acc[t][2]=0.f; st_acc[t][3]=0.f; }
            #pragma unroll
            for (int kc = 0; kc < KC_D; ++kc) {
                uint32_t vr[4];
                ldmatrix_x4_final(vr[0], vr[1], vr[2], vr[3], sm_V + swz_64xD_final<D>(warp * 16 + (lane & 15), kc * 2 + (lane >> 4)));
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    int m_ld = mt * 16 + ((lane >> 4) * 8) + (lane & 7);
                    int c16_ld = kc * 2 + ((lane >> 3) & 1);
                    uint32_t o0, o1, o2, o3;
                    ldmatrix_x4_final(o0, o1, o2, o3, sm_dO + swz_64xD_final<D>(m_ld, c16_ld));
                    uint32_t oa[2] = { o0, o1 }, ob[2] = { o2, o3 };
                    mma_m16n8k32_e4m3_final(st_acc[mt * 2 + 0], vr, oa);
                    mma_m16n8k32_e4m3_final(st_acc[mt * 2 + 1], vr, ob);
                }
            }

            float ds_local_max = 0.f;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                int mc0 = t * 8 + c4 * 2, mc1 = mc0 + 1;
                float del0 = sm_Del[mc0], del1 = sm_Del[mc1];
                float2 p01 = __bfloat1622float2(sm_pt[t * 2 + 0][tid]);
                float2 p23 = __bfloat1622float2(sm_pt[t * 2 + 1][tid]);
                float ds0 = p01.x * (st_acc[t][0] * dp_scale - del0);
                float ds1 = p01.y * (st_acc[t][1] * dp_scale - del1);
                float ds2 = p23.x * (st_acc[t][2] * dp_scale - del0);
                float ds3 = p23.y * (st_acc[t][3] * dp_scale - del1);
                st_acc[t][0] = ds0; st_acc[t][1] = ds1; st_acc[t][2] = ds2; st_acc[t][3] = ds3;
                ds_local_max = fmaxf(ds_local_max, fmaxf(fmaxf(fabsf(ds0), fabsf(ds1)), fmaxf(fabsf(ds2), fabsf(ds3))));
            }

            float ds_wmax = warp_max_32(ds_local_max) * sq;
            float new_dk_scale = fmaxf(dk_scale_run, ds_wmax * (1.0f / 448.0f));
            if (new_dk_scale > dk_scale_run && dk_scale_run > 0.f) {
                float r = dk_scale_run / new_dk_scale;
                #pragma unroll
                for (int d = 0; d < NT_D; ++d) {
                    dk_acc[d][0] *= r; dk_acc[d][1] *= r; dk_acc[d][2] *= r; dk_acc[d][3] *= r;
                }
            }
            dk_scale_run = new_dk_scale;
            float ds_quant_scale = (dk_scale_run > 1e-30f) ? (sq / dk_scale_run) : 0.f;

            {
                uint32_t dsa0[4], dsa1[4];
                pack_f32_tiles_to_a_e4m3_final(st_acc[0], st_acc[1], st_acc[2], st_acc[3], ds_quant_scale, dsa0);
                pack_f32_tiles_to_a_e4m3_final(st_acc[4], st_acc[5], st_acc[6], st_acc[7], ds_quant_scale, dsa1);
                const int tr0 = lane, tr1 = 32 + lane;
                #pragma unroll
                for (int dt = 0; dt < DT_16; ++dt) {
                    uint32_t qa[2], qb[2], qc[2], qd[2];
                    ldmatrix_b8_x2_trans_to_b2_final(qa, qb, sm_Q + swz_64xD_final<D>(tr0, dt));
                    mma_m16n8k32_e4m3_final(dk_acc[dt*2+0], dsa0, qa);
                    mma_m16n8k32_e4m3_final(dk_acc[dt*2+1], dsa0, qb);
                    ldmatrix_b8_x2_trans_to_b2_final(qc, qd, sm_Q + swz_64xD_final<D>(tr1, dt));
                    mma_m16n8k32_e4m3_final(dk_acc[dt*2+0], dsa1, qc);
                    mma_m16n8k32_e4m3_final(dk_acc[dt*2+1], dsa1, qd);
                }
            }
            __syncthreads();
        }
    }

    // Epilogue Pass 1: Store dV FIRST (frees dv_acc's 64 registers before MRoPE pointers/tabs!)
    const float dv_sc = dv_scale_run * (1.0f / 448.0f);
    const int r0 = n_warp + grp, r1 = r0 + 8;
    const int row_stride = H_kv * D;
    if (r0 < S) {
        const size_t base = ((size_t)b * (size_t)S + (size_t)r0) * (size_t)row_stride + (size_t)hkv * (size_t)D;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(dV_bshd + base + col) = __float22bfloat162_rn(make_float2(dv_acc[dt][0] * dv_sc, dv_acc[dt][1] * dv_sc));
        }
    }
    if (r1 < S) {
        const size_t base = ((size_t)b * (size_t)S + (size_t)r1) * (size_t)row_stride + (size_t)hkv * (size_t)D;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(dV_bshd + base + col) = __float22bfloat162_rn(make_float2(dv_acc[dt][2] * dv_sc, dv_acc[dt][3] * dv_sc));
        }
    }

    // Epilogue Pass 2: Inverse Partial Interleaved MRoPE on dK + Store dK
    const float dk_sc = dk_scale_run * sm_scale;
    const int b_c = (B_cos == 1) ? 0 : b;
    const int rot_pairs = rotary_dim >> 1;
    if (r0 < S) {
        const size_t base = ((size_t)b * (size_t)S + (size_t)r0) * (size_t)row_stride + (size_t)hkv * (size_t)D;
        const size_t cbase = ((size_t)b_c * (size_t)S + (size_t)r0) * (size_t)rot_pairs;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            float k0 = dk_acc[dt][0] * dk_sc, k1 = dk_acc[dt][1] * dk_sc;
            float ok0 = k0, ok1 = k1;
            if (rotary_dim > 0) {
                if (col < rotary_dim) {
                    int pi = col >> 1;
                    float cr = cos_tab[cbase + (size_t)pi], sr = sin_tab[cbase + (size_t)pi];
                    ok0 = k0 * cr + k1 * sr; ok1 = -k0 * sr + k1 * cr;
                } else {
                    ok0 = k0 * mscale; ok1 = k1 * mscale;
                }
            }
            *reinterpret_cast<__nv_bfloat162*>(dK_bshd + base + col) = __float22bfloat162_rn(make_float2(ok0, ok1));
        }
    }
    if (r1 < S) {
        const size_t base = ((size_t)b * (size_t)S + (size_t)r1) * (size_t)row_stride + (size_t)hkv * (size_t)D;
        const size_t cbase = ((size_t)b_c * (size_t)S + (size_t)r1) * (size_t)rot_pairs;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            float k0 = dk_acc[dt][2] * dk_sc, k1 = dk_acc[dt][3] * dk_sc;
            float ok0 = k0, ok1 = k1;
            if (rotary_dim > 0) {
                if (col < rotary_dim) {
                    int pi = col >> 1;
                    float cr = cos_tab[cbase + (size_t)pi], sr = sin_tab[cbase + (size_t)pi];
                    ok0 = k0 * cr + k1 * sr; ok1 = -k0 * sr + k1 * cr;
                } else {
                    ok0 = k0 * mscale; ok1 = k1 * mscale;
                }
            }
            *reinterpret_cast<__nv_bfloat162*>(dK_bshd + base + col) = __float22bfloat162_rn(make_float2(ok0, ok1));
        }
    }
}

template <int D, bool HAS_DOC>
__global__ __launch_bounds__(128, (D == 64) ? 4 : 2) void fa_fp8_doc_bwd_dq_final_kernel(
    const uint8_t* __restrict__ Q_r,
    const uint8_t* __restrict__ K_r,
    const uint8_t* __restrict__ V_r,
    const uint8_t* __restrict__ dO_r,
    const float* __restrict__ s_Q,
    const float* __restrict__ s_K,
    const float* __restrict__ s_V,
    const float* __restrict__ s_dO,
    const float* __restrict__ M_lse,
    const float* __restrict__ Delta,
    const int32_t* __restrict__ doc_ids_opt,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ dQ_bshd,
    int B, int B_cos, int S, int S_pad, int H_q, int H_kv, int rotary_dim, float mscale, float sm_scale)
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
    const int b_c   = (B_cos == 1) ? 0 : b;
    const int rot_pairs = rotary_dim >> 1;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int c4   = lane & 3;
    const int m_cta  = pid_m * 64;
    const int m_warp = m_cta + warp * 16;

    const float sq  = s_Q[bh_q];
    const float sk  = s_K[bh_kv];
    const float sv  = s_V[bh_kv];
    const float sdo = s_dO[bh_q];
    const float qk_scale = sm_scale * sq * sk * 1.4426950408889634f;
    const float dp_scale = sdo * sv;

    // v40 Priority 7A: Zero-extra-SMEM 2-stage double-buffered cp.async!
    // sm_Q & sm_dO are loaded into q_reg/do_reg before the nb loop, so all 4 TILE_BYTES hold (K0, V0, K1, V1)!
    extern __shared__ uint8_t smem_raw[];
    uint8_t* sm_Q  = smem_raw;
    uint8_t* sm_dO = smem_raw + TILE_BYTES;
    uint8_t* sm_K0 = smem_raw;
    uint8_t* sm_V0 = smem_raw + TILE_BYTES;
    uint8_t* sm_K1 = smem_raw + 2 * TILE_BYTES;
    uint8_t* sm_V1 = smem_raw + 3 * TILE_BYTES;
    __shared__ int32_t sm_doc_q[64];
    __shared__ int32_t sm_doc_k[2][64];
    __shared__ int32_t sm_dq_minmax[2];

    const int32_t* doc_row = HAS_DOC ? (doc_ids_opt + (size_t)b * (size_t)S) : nullptr;
    if constexpr (HAS_DOC) {
        if (tid < 64) {
            int rq = m_cta + tid;
            sm_doc_q[tid] = (rq < S) ? doc_row[rq] : -1;
        }
    }

    const uint8_t* Q_base  = Q_r  + (size_t)bh_q  * (size_t)S_pad * (size_t)D;
    const uint8_t* dO_base = dO_r + (size_t)bh_q  * (size_t)S_pad * (size_t)D;
    const uint8_t* K_base  = K_r  + (size_t)bh_kv * (size_t)S_pad * (size_t)D;
    const uint8_t* V_base  = V_r  + (size_t)bh_kv * (size_t)S_pad * (size_t)D;

    #pragma unroll
    for (int it = 0; it < CP_ITERS; ++it) {
        int r = it * CP_R_STEP + (tid >> CP_R_SHIFT);
        int c16 = tid & CP_C_MASK;
        size_t g_off = (size_t)(m_cta + r) * (size_t)D + (size_t)(c16 << 4);
        int s_off = swz_64xD_final<D>(r, c16);
        cp_async_16_final(sm_Q  + s_off, Q_base  + g_off);
        cp_async_16_final(sm_dO + s_off, dO_base + g_off);
    }
    cp_async_commit_final();
    cp_async_wait_final<0>();
    __syncthreads();

    if constexpr (HAS_DOC) {
        if (tid == 0) {
            int dmn = 2147483647, dmx = -1;
            for (int j = 0; j < 64; ++j) {
                int dq = sm_doc_q[j];
                if (dq >= 0) { if (dq < dmn) dmn = dq; if (dq > dmx) dmx = dq; }
            }
            sm_dq_minmax[0] = dmn;
            sm_dq_minmax[1] = dmx;
        }
    }

    const int32_t doc_q0 = HAS_DOC ? sm_doc_q[warp * 16 + grp]     : 0;
    const int32_t doc_q1 = HAS_DOC ? sm_doc_q[warp * 16 + grp + 8] : 0;

    uint32_t q_reg[KC_D][4], do_reg[KC_D][4];
    #pragma unroll
    for (int kc = 0; kc < KC_D; ++kc) {
        int r_ld = warp * 16 + (lane & 15);
        int c16_ld = kc * 2 + (lane >> 4);
        ldmatrix_x4_final(q_reg[kc][0],  q_reg[kc][1],  q_reg[kc][2],  q_reg[kc][3],  sm_Q  + swz_64xD_final<D>(r_ld, c16_ld));
        ldmatrix_x4_final(do_reg[kc][0], do_reg[kc][1], do_reg[kc][2], do_reg[kc][3], sm_dO + swz_64xD_final<D>(r_ld, c16_ld));
    }
    __syncthreads();

    const int r0 = m_warp + grp, r1 = r0 + 8;
    const float* M_head   = M_lse + (size_t)bh_q * (size_t)S;
    const float* Del_head = Delta + (size_t)bh_q * (size_t)S;
    const float m_r0 = (r0 < S) ? M_head[r0] : 0.0f;
    const float m_r1 = (r1 < S) ? M_head[r1] : 0.0f;
    const float d_r0 = (r0 < S) ? Del_head[r0] : 0.0f;
    const float d_r1 = (r1 < S) ? Del_head[r1] : 0.0f;

    float dq_acc[NT_D][4];
    #pragma unroll
    for (int d = 0; d < NT_D; ++d) { dq_acc[d][0]=0.f; dq_acc[d][1]=0.f; dq_acc[d][2]=0.f; dq_acc[d][3]=0.f; }

    float dq_scale_run = 0.f;
    const int n_hi = min(m_cta + 64, S);
    const int n_blocks = (n_hi + 63) >> 6;

    auto find_active_nb = [&](int start_nb, int stage) -> int {
        if constexpr (!HAS_DOC) {
            return (start_nb < n_blocks) ? start_nb : -1;
        } else {
            const int dmn = sm_dq_minmax[0];
            const int dmx = sm_dq_minmax[1];
            for (int nb = start_nb; nb < n_blocks; ++nb) {
                int any_m = 0;
                if (tid < 64) {
                    int rk = nb * 64 + tid;
                    int dk = (rk < S) ? doc_row[rk] : -2;
                    sm_doc_k[stage][tid] = dk;
                    if (dk >= dmn && dk <= dmx) any_m = 1;
                }
                if (__syncthreads_or(any_m) != 0) return nb;
            }
            return -1;
        }
    };

    auto prefetch_kv = [&](int nb_idx, uint8_t* dst_k, uint8_t* dst_v) {
        const int n_base = nb_idx * 64;
        #pragma unroll
        for (int it = 0; it < CP_ITERS; ++it) {
            int r = it * CP_R_STEP + (tid >> CP_R_SHIFT);
            int c16 = tid & CP_C_MASK;
            size_t g_off = (size_t)(n_base + r) * (size_t)D + (size_t)(c16 << 4);
            int s_off = swz_64xD_final<D>(r, c16);
            cp_async_16_final(dst_k + s_off, K_base + g_off);
            cp_async_16_final(dst_v + s_off, V_base + g_off);
        }
        cp_async_commit_final();
    };

    if (sdo > 0.f && n_blocks > 0) {
        int cur = 0;
        int nb_cur = find_active_nb(0, 0);
        if (nb_cur >= 0) {
            prefetch_kv(nb_cur, sm_K0, sm_V0);
        }
        while (nb_cur >= 0) {
            const int n0  = nb_cur * 64;
            const int nxt = cur ^ 1;
            int nb_nxt = find_active_nb(nb_cur + 1, nxt);
            if (nb_nxt >= 0) {
                prefetch_kv(nb_nxt, nxt ? sm_K1 : sm_K0, nxt ? sm_V1 : sm_V0);
                cp_async_wait_final<1>();
            } else {
                cp_async_wait_final<0>();
            }
            __syncthreads();

            uint8_t* sm_K = cur ? sm_K1 : sm_K0;
            uint8_t* sm_V = cur ? sm_V1 : sm_V0;

            float s_acc[8][4], dp_acc[8][4];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                s_acc[t][0]=0.f; s_acc[t][1]=0.f; s_acc[t][2]=0.f; s_acc[t][3]=0.f;
                dp_acc[t][0]=0.f; dp_acc[t][1]=0.f; dp_acc[t][2]=0.f; dp_acc[t][3]=0.f;
            }
            #pragma unroll
            for (int kc = 0; kc < KC_D; ++kc) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t k0, k1, k2, k3, v0, v1, v2, v3;
                    int r_ld = nt * 16 + ((lane >> 4) * 8) + (lane & 7);
                    int c16_ld = kc * 2 + ((lane >> 3) & 1);
                    int s_off = swz_64xD_final<D>(r_ld, c16_ld);
                    ldmatrix_x4_final(k0, k1, k2, k3, sm_K + s_off);
                    ldmatrix_x4_final(v0, v1, v2, v3, sm_V + s_off);
                    uint32_t ka[2]={k0,k1}, kb[2]={k2,k3}, va[2]={v0,v1}, vb[2]={v2,v3};
                    mma_m16n8k32_e4m3_final(s_acc[nt*2+0],  q_reg[kc],  ka);
                    mma_m16n8k32_e4m3_final(s_acc[nt*2+1],  q_reg[kc],  kb);
                    mma_m16n8k32_e4m3_final(dp_acc[nt*2+0], do_reg[kc], va);
                    mma_m16n8k32_e4m3_final(dp_acc[nt*2+1], do_reg[kc], vb);
                }
            }

            float ds_tile_max = 0.f;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                int col0 = n0 + t * 8 + c4 * 2;
                int col1 = col0 + 1;
                int32_t dk0 = HAS_DOC ? sm_doc_k[cur][t * 8 + c4 * 2]     : 0;
                int32_t dk1 = HAS_DOC ? sm_doc_k[cur][t * 8 + c4 * 2 + 1] : 0;

                float p0 = (col0 <= r0 && col0 < S && r0 < S && (!HAS_DOC || dk0 == doc_q0)) ? exp2f(s_acc[t][0] * qk_scale - m_r0) : 0.f;
                float p1 = (col1 <= r0 && col1 < S && r0 < S && (!HAS_DOC || dk1 == doc_q0)) ? exp2f(s_acc[t][1] * qk_scale - m_r0) : 0.f;
                float p2 = (col0 <= r1 && col0 < S && r1 < S && (!HAS_DOC || dk0 == doc_q1)) ? exp2f(s_acc[t][2] * qk_scale - m_r1) : 0.f;
                float p3 = (col1 <= r1 && col1 < S && r1 < S && (!HAS_DOC || dk1 == doc_q1)) ? exp2f(s_acc[t][3] * qk_scale - m_r1) : 0.f;

                float ds0 = p0 * (dp_acc[t][0] * dp_scale - d_r0);
                float ds1 = p1 * (dp_acc[t][1] * dp_scale - d_r0);
                float ds2 = p2 * (dp_acc[t][2] * dp_scale - d_r1);
                float ds3 = p3 * (dp_acc[t][3] * dp_scale - d_r1);
                dp_acc[t][0] = ds0; dp_acc[t][1] = ds1; dp_acc[t][2] = ds2; dp_acc[t][3] = ds3;
                ds_tile_max = fmaxf(ds_tile_max, fmaxf(fmaxf(fabsf(ds0), fabsf(ds1)), fmaxf(fabsf(ds2), fabsf(ds3))));
            }
            ds_tile_max = warp_max_32(ds_tile_max);

            if (ds_tile_max > 1e-30f) {
                float ds_s = ds_tile_max * (1.0f / 448.0f);
                if (dq_scale_run == 0.f) dq_scale_run = ds_s;
                float inv_ds = 1.0f / ds_s;
                float dq_mul = ds_s / dq_scale_run;

                uint32_t ds_a0[4], ds_a1[4];
                pack_f32_tiles_to_a_e4m3_final(dp_acc[0], dp_acc[1], dp_acc[2], dp_acc[3], inv_ds, ds_a0);
                pack_f32_tiles_to_a_e4m3_final(dp_acc[4], dp_acc[5], dp_acc[6], dp_acc[7], inv_ds, ds_a1);

                const int kr0 = lane, kr1 = 32 + lane;
                #pragma unroll
                for (int dt = 0; dt < DT_16; ++dt) {
                    float t0[4]={0.f,0.f,0.f,0.f}, t1[4]={0.f,0.f,0.f,0.f};
                    uint32_t ka[2], kb[2], kc[2], kd[2];
                    ldmatrix_b8_x2_trans_to_b2_final(ka, kb, sm_K + swz_64xD_final<D>(kr0, dt));
                    mma_m16n8k32_e4m3_final(t0, ds_a0, ka); mma_m16n8k32_e4m3_final(t1, ds_a0, kb);
                    ldmatrix_b8_x2_trans_to_b2_final(kc, kd, sm_K + swz_64xD_final<D>(kr1, dt));
                    mma_m16n8k32_e4m3_final(t0, ds_a1, kc); mma_m16n8k32_e4m3_final(t1, ds_a1, kd);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dq_acc[dt*2+0][i] += t0[i] * dq_mul;
                        dq_acc[dt*2+1][i] += t1[i] * dq_mul;
                    }
                }
            }
            if (nb_nxt >= 0) __syncthreads();
            nb_cur = nb_nxt;
            cur    = nxt;
        }
    }

    const float dq_sc = dq_scale_run * sk * sm_scale;
    const int row_stride = H_q * D;
    if (r0 < S) {
        const size_t base = ((size_t)b * (size_t)S + (size_t)r0) * (size_t)row_stride + (size_t)hq * (size_t)D;
        const size_t cbase = ((size_t)b_c * (size_t)S + (size_t)r0) * (size_t)rot_pairs;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            float q0 = dq_acc[dt][0] * dq_sc, q1 = dq_acc[dt][1] * dq_sc;
            float oq0 = q0, oq1 = q1;
            if (rotary_dim > 0) {
                if (col < rotary_dim) {
                    int pi = col >> 1;
                    float cr = cos_tab[cbase + (size_t)pi], sr = sin_tab[cbase + (size_t)pi];
                    oq0 = q0 * cr + q1 * sr; oq1 = -q0 * sr + q1 * cr;
                } else {
                    oq0 = q0 * mscale; oq1 = q1 * mscale;
                }
            }
            *reinterpret_cast<__nv_bfloat162*>(dQ_bshd + base + col) = __float22bfloat162_rn(make_float2(oq0, oq1));
        }
    }
    if (r1 < S) {
        const size_t base = ((size_t)b * (size_t)S + (size_t)r1) * (size_t)row_stride + (size_t)hq * (size_t)D;
        const size_t cbase = ((size_t)b_c * (size_t)S + (size_t)r1) * (size_t)rot_pairs;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            float q0 = dq_acc[dt][2] * dq_sc, q1 = dq_acc[dt][3] * dq_sc;
            float oq0 = q0, oq1 = q1;
            if (rotary_dim > 0) {
                if (col < rotary_dim) {
                    int pi = col >> 1;
                    float cr = cos_tab[cbase + (size_t)pi], sr = sin_tab[cbase + (size_t)pi];
                    oq0 = q0 * cr + q1 * sr; oq1 = -q0 * sr + q1 * cr;
                } else {
                    oq0 = q0 * mscale; oq1 = q1 * mscale;
                }
            }
            *reinterpret_cast<__nv_bfloat162*>(dQ_bshd + base + col) = __float22bfloat162_rn(make_float2(oq0, oq1));
        }
    }
}

// =============================================================================
// 4. Native sm_120a 5-Kernel Fused Chunkwise WY Gated DeltaNet (D=128, C=64)
// =============================================================================

// GDN-1A: Doc-Isolated Causal Depthwise Conv1d (K=4) + SiLU + L2-Norm (Q, K) + Per-Head-128 FP8 Save
// v32 Opt 32A-Fwd: BT=64 Forward Sliding-Window (4x less qkv_raw read, 64x fewer conv_w reads, 1024 CTAs!)
// Grid: (N_chunks, 2*Hk + Hv, B), Block: 128 (1 thread per head_dim element d in 0..127!)
__global__ __launch_bounds__(128, 4) void gdn_conv1d_silu_l2norm_fwd_final_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, // [B, S, C_tot] where C_tot = (2*Hk + Hv)*128
    const __nv_bfloat16* __restrict__ conv_w,  // [C_tot, 4]
    const int32_t* __restrict__ doc_ids_opt,   // [B, S] or nullptr
    int B, int S, int S_pad, int Hk, int Hv,
    __nv_bfloat16* __restrict__ Q_n,           // [B, Hk, S_pad, 128]
    __nv_bfloat16* __restrict__ K_n,           // [B, Hk, S_pad, 128]
    __nv_bfloat16* __restrict__ V_out,         // [B, Hv, S_pad, 128]
    float* __restrict__ q_inv_n,               // [B, Hk, S]
    float* __restrict__ k_inv_n,               // [B, Hk, S]
    uint8_t* __restrict__ qkv_fp8,             // [B, S, C_tot] (per-head-128 FP8 save!)
    __nv_bfloat16* __restrict__ qkv_sc)        // [B, S, 2*Hk + Hv]
{
    const int tile  = (int)blockIdx.x;
    const int h_all = (int)blockIdx.y;
    const int b     = (int)blockIdx.z;
    const int d     = (int)threadIdx.x; // 0..127
    const int warp  = d >> 5;
    const int lane  = d & 31;
    const int n_h   = 2 * Hk + Hv;
    const int C_tot = n_h * 128;
    const int ch    = h_all * 128 + d;
    const int t_lo  = tile * 64;
    const int t_end = min(t_lo + 64, S_pad);

    const bool is_q = (h_all < Hk);
    const bool is_k = (!is_q) && (h_all < 2 * Hk);
    __nv_bfloat16* dst;
    int h_loc;
    if (is_q)      { h_loc = h_all;          dst = Q_n   + ((size_t)b * (size_t)Hk + (size_t)h_loc) * (size_t)S_pad * 128ULL; }
    else if (is_k) { h_loc = h_all - Hk;     dst = K_n   + ((size_t)b * (size_t)Hk + (size_t)h_loc) * (size_t)S_pad * 128ULL; }
    else           { h_loc = h_all - 2 * Hk; dst = V_out + ((size_t)b * (size_t)Hv + (size_t)h_loc) * (size_t)S_pad * 128ULL; }

    float* inv_dst = is_q ? (q_inv_n + ((size_t)b * (size_t)Hk + (size_t)h_loc) * (size_t)S)
                          : (k_inv_n + ((size_t)b * (size_t)Hk + (size_t)h_loc) * (size_t)S);

    const size_t b_off = (size_t)b * (size_t)S;

    // Load 4-tap conv weights ONCE per 64-token tile!
    const __nv_bfloat16* cw = conv_w + (size_t)ch * 4ULL;
    const float w0 = __bfloat162float(cw[0]);
    const float w1 = __bfloat162float(cw[1]);
    const float w2 = __bfloat162float(cw[2]);
    const float w3 = __bfloat162float(cw[3]);

    auto load_x = [&](int idx) -> float {
        return (idx >= 0 && idx < S) ? __bfloat162float(qkv_raw[(b_off + (size_t)idx) * (size_t)C_tot + (size_t)ch]) : 0.0f;
    };
    auto load_doc = [&](int idx) -> int32_t {
        return (idx >= 0 && idx < S) ? ((doc_ids_opt != nullptr) ? doc_ids_opt[b_off + (size_t)idx] : 0) : -1;
    };

    float x_m1 = load_x(t_lo - 1), x_m2 = load_x(t_lo - 2), x_m3 = load_x(t_lo - 3);
    int32_t doc_m1 = load_doc(t_lo - 1), doc_m2 = load_doc(t_lo - 2), doc_m3 = load_doc(t_lo - 3);

    __shared__ float sm_red[2][4];
    const bool save_fp8 = (qkv_fp8 != nullptr);
    const bool do_l2    = (is_q || is_k);

    for (int t = t_lo; t < t_end; ++t) {
        if (t >= S) {
            dst[(size_t)t * 128ULL + (size_t)d] = __float2bfloat16_rn(0.0f);
            continue;
        }
        const int32_t doc0 = (doc_ids_opt != nullptr) ? doc_ids_opt[b_off + (size_t)t] : 0;
        const float x0 = __bfloat162float(qkv_raw[(b_off + (size_t)t) * (size_t)C_tot + (size_t)ch]);

        float acc = x0 * w3;
        if (t >= 1 && doc_m1 == doc0) acc += x_m1 * w2;
        if (t >= 2 && doc_m2 == doc0) acc += x_m2 * w1;
        if (t >= 3 && doc_m3 == doc0) acc += x_m3 * w0;

        if (save_fp8) {
            const int slot = do_l2 ? 0 : (t & 1);
            float am = warp_max_32(fabsf(x0));
            if (lane == 0) sm_red[slot][warp] = am;
            __syncthreads();
            float am_all = fmaxf(fmaxf(sm_red[slot][0], sm_red[slot][1]), fmaxf(sm_red[slot][2], sm_red[slot][3]));
            float rsc = fmaxf(am_all * (1.0f / 448.0f), 1e-30f);
            if (d == 0) qkv_sc[(b_off + (size_t)t) * (size_t)n_h + (size_t)h_all] = __float2bfloat16_rn(rsc);
            qkv_fp8[(b_off + (size_t)t) * (size_t)C_tot + (size_t)ch] = cvt_f32_to_e4m3_rtn(x0 * __frcp_rn(rsc));
        }

        float y = acc * __frcp_rn(1.0f + __expf(-acc));

        if (do_l2) {
            const int slot = save_fp8 ? 1 : (t & 1);
            float sq = warp_sum_32(y * y);
            if (lane == 0) sm_red[slot][warp] = sq;
            __syncthreads();
            float tot_sq = sm_red[slot][0] + sm_red[slot][1] + sm_red[slot][2] + sm_red[slot][3];
            float norm_v = sqrtf(tot_sq);
            float inv_n  = __frcp_rn(fmaxf(norm_v, 1e-6f));
            if (d == 0) inv_dst[t] = (norm_v > 1e-6f) ? inv_n : -inv_n;
            y *= inv_n;
        }
        dst[(size_t)t * 128ULL + (size_t)d] = __float2bfloat16_rn(y);

        x_m3 = x_m2; x_m2 = x_m1; x_m1 = x0;
        doc_m3 = doc_m2; doc_m2 = doc_m1; doc_m1 = doc0;
    }
}

// GDN-1B (v32 Opt 32A): Fused BT=64 Reverse Sliding-Window L2-Norm + SiLU + Doc-Isolated Conv1d Backward
// Replaces BOTH gdn_l2norm_silu_bwd + serial gdn_conv1d_bwd:
//   - Grid: (n_tiles=(S+63)/64, 2*Hk + Hv, B) = 1,024 CTAs (vs 64 serial CTAs -> ~15x faster!)
//   - ZERO [B, S, C_tot] du_buf intermediate allocation or GDDR7 traffic!
//   - 1 read of x per token (vs 9 reads before!), double-buffered sm_d[2][4] (1 barrier/token for Q/K, 0 for V!)
//   - 100% deterministic 0-atomic dw_part[B * n_tiles, C_tot, 4] reduced by gdn_reduce_conv_dw_final_kernel!
__global__ __launch_bounds__(128, 4) void gdn_l2norm_silu_conv1d_bwd_final_kernel(
    const __nv_bfloat16* __restrict__ dQ_n,     // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ dK_n,     // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ dV_in,    // [B, Hv, S_pad, 128]
    const __nv_bfloat16* __restrict__ Q_n,      // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ K_n,      // [B, Hk, S_pad, 128]
    const float* __restrict__ q_inv_n,          // [B, Hk, S]
    const float* __restrict__ k_inv_n,          // [B, Hk, S]
    const uint8_t* __restrict__ qkv_fp8,        // [B, S, C_tot]
    const __nv_bfloat16* __restrict__ qkv_sc,   // [B, S, n_h]
    const __nv_bfloat16* __restrict__ conv_w,   // [C_tot, 4]
    const int32_t* __restrict__ doc_ids_opt,    // [B, S]
    int B, int S, int S_pad, int Hk, int Hv, int n_tiles,
    __nv_bfloat16* __restrict__ d_qkv_raw,      // [B, S, C_tot]
    float* __restrict__ dw_part)                // [B * n_tiles, C_tot, 4]
{
    const int tile  = (int)blockIdx.x;
    const int h_all = (int)blockIdx.y;
    const int b     = (int)blockIdx.z;
    const int d     = (int)threadIdx.x; // 0..127
    const int warp  = d >> 5;
    const int lane  = d & 31;

    const int t_lo = tile * 64;
    if (t_lo >= S) return;
    const int t_hi = min(t_lo + 64, S) - 1;
    const int u_hi = min(t_hi + 3, S - 1);

    const int n_h   = 2 * Hk + Hv;
    const int C_tot = n_h * 128;
    const int ch    = h_all * 128 + d;
    const size_t b_off = (size_t)b * (size_t)S;

    const __nv_bfloat16* cw = conv_w + (size_t)ch * 4ULL;
    const float w0 = __bfloat162float(cw[0]);
    const float w1 = __bfloat162float(cw[1]);
    const float w2 = __bfloat162float(cw[2]);
    const float w3 = __bfloat162float(cw[3]);

    const bool is_q = (h_all < Hk);
    const bool is_k = (!is_q) && (h_all < 2 * Hk);
    const bool do_l2 = (is_q || is_k);
    const int h_loc = is_q ? h_all : (is_k ? (h_all - Hk) : (h_all - 2 * Hk));

    const __nv_bfloat16* dQK_base = is_q ? (dQ_n + ((size_t)b * (size_t)Hk + (size_t)h_loc) * (size_t)S_pad * 128ULL)
                                         : (dK_n + ((size_t)b * (size_t)Hk + (size_t)h_loc) * (size_t)S_pad * 128ULL);
    const __nv_bfloat16* QK_base  = is_q ? (Q_n  + ((size_t)b * (size_t)Hk + (size_t)h_loc) * (size_t)S_pad * 128ULL)
                                         : (K_n  + ((size_t)b * (size_t)Hk + (size_t)h_loc) * (size_t)S_pad * 128ULL);
    const float* inv_base         = is_q ? (q_inv_n + ((size_t)b * (size_t)Hk + (size_t)h_loc) * (size_t)S)
                                         : (k_inv_n + ((size_t)b * (size_t)Hk + (size_t)h_loc) * (size_t)S);
    const __nv_bfloat16* dV_base  = dV_in + ((size_t)b * (size_t)Hv + (size_t)h_loc) * (size_t)S_pad * 128ULL;

    auto load_x = [&](int idx) -> float {
        if (idx < 0 || idx >= S) return 0.0f;
        float sc = __bfloat162float(qkv_sc[(b_off + (size_t)idx) * (size_t)n_h + (size_t)h_all]);
        return e4m3_to_f32_dev(qkv_fp8[(b_off + (size_t)idx) * (size_t)C_tot + (size_t)ch]) * sc;
    };
    auto load_doc = [&](int idx) -> int32_t {
        if (idx < 0 || idx >= S) return -1;
        return (doc_ids_opt != nullptr) ? doc_ids_opt[b_off + (size_t)idx] : 0;
    };

    float x0 = load_x(u_hi);
    float x1 = load_x(u_hi - 1);
    float x2 = load_x(u_hi - 2);
    float x3 = load_x(u_hi - 3);
    int32_t doc0 = load_doc(u_hi);
    int32_t doc1 = load_doc(u_hi - 1);
    int32_t doc2 = load_doc(u_hi - 2);
    int32_t doc3 = load_doc(u_hi - 3);

    float du_p1 = 0.0f, du_p2 = 0.0f, du_p3 = 0.0f;
    int32_t doc_p1 = 0, doc_p2 = 0, doc_p3 = 0;
    bool vp1 = false, vp2 = false, vp3 = false;

    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    __shared__ float sm_d[2][4];

    for (int u = u_hi; u >= t_lo; --u) {
        // 1. Recompute u_val = conv1d(x)[u]
        float u_val = x0 * w3;
        if (u >= 1 && doc1 == doc0) u_val += x1 * w2;
        if (u >= 2 && doc2 == doc0) u_val += x2 * w1;
        if (u >= 3 && doc3 == doc0) u_val += x3 * w0;

        // 2. L2-norm backward (for Q, K) or direct dV read (for V)
        float dy;
        if (do_l2) {
            const float dqn = __bfloat162float(dQK_base[(size_t)u * 128ULL + (size_t)d]);
            const float qn  = __bfloat162float(QK_base [(size_t)u * 128ULL + (size_t)d]);
            const float inv_signed = inv_base[u];
            const float inv_n = fabsf(inv_signed);
            float dot = warp_sum_32(dqn * qn);
            const int slot = u & 1;
            if (lane == 0) sm_d[slot][warp] = dot;
            __syncthreads();
            float tot_dot = sm_d[slot][0] + sm_d[slot][1] + sm_d[slot][2] + sm_d[slot][3];
            dy = (inv_signed > 0.0f) ? (inv_n * (dqn - qn * tot_dot)) : (inv_n * dqn);
        } else {
            dy = __bfloat162float(dV_base[(size_t)u * 128ULL + (size_t)d]);
        }

        // 3. SiLU backward -> du0
        float sig = __frcp_rn(1.0f + __expf(-u_val));
        float du0 = dy * sig * (1.0f + u_val * (1.0f - sig));

        // 4. Emit d_qkv_raw[u] & accumulate dw_part ONLY for owned tile [t_lo, t_hi]
        if (u <= t_hi) {
            float dx = du0 * w3;
            dw3 += du0 * x0;
            if (vp1 && doc_p1 == doc0) { dx += du_p1 * w2; dw2 += du_p1 * x0; }
            if (vp2 && doc_p2 == doc0) { dx += du_p2 * w1; dw1 += du_p2 * x0; }
            if (vp3 && doc_p3 == doc0) { dx += du_p3 * w0; dw0 += du_p3 * x0; }
            d_qkv_raw[(b_off + (size_t)u) * (size_t)C_tot + (size_t)ch] = __float2bfloat16_rn(dx);
        }

        // 5. Shift sliding-window registers down by 1
        du_p3 = du_p2; doc_p3 = doc_p2; vp3 = vp2;
        du_p2 = du_p1; doc_p2 = doc_p1; vp2 = vp1;
        du_p1 = du0;   doc_p1 = doc0;   vp1 = true;

        x0 = x1; x1 = x2; x2 = x3;
        doc0 = doc1; doc1 = doc2; doc2 = doc3;
        if (u > t_lo) {
            const int prev3 = u - 4;
            x3   = load_x(prev3);
            doc3 = load_doc(prev3);
        }
    }

    const size_t tile_row = (size_t)b * (size_t)n_tiles + (size_t)tile;
    float* dwp = dw_part + (tile_row * (size_t)C_tot + (size_t)ch) * 4ULL;
    dwp[0] = dw0; dwp[1] = dw1; dwp[2] = dw2; dwp[3] = dw3;
}

// Helper: Exact FP32 64x64 unit lower-triangular inversion T = L^{-1} in SMEM (128 threads, 4 warps!)
// L is [64, 64] FP32 (stride 64), T is [64, 64] FP32 (stride 64).
static __device__ __forceinline__ void invert_unit_lower_64x64_f32_final(
    const float* __restrict__ L, float* __restrict__ T, int tid)
{
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Zero upper triangle & initialize diagonal of T
    for (int idx = tid; idx < 4096; idx += 128) {
        int r = idx >> 6, c = idx & 63;
        T[idx] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // 1. Invert 4 diagonal 16x16 blocks in parallel (1 warp per 16x16 block, lanes 0..15 own columns j=0..15)
    {
        const int b0 = warp * 16;
        if (lane < 16) {
            const int j = b0 + lane;
            for (int ri = lane + 1; ri < 16; ++ri) {
                const int i = b0 + ri;
                float s = 0.0f;
                for (int k = j; k < i; ++k) {
                    s += L[i * 64 + k] * T[k * 64 + j];
                }
                T[i * 64 + j] = -s;
            }
        }
    }
    __syncthreads();

    // 2. Invert two 32x32 blocks: T_10 = -T_11 @ L_10 @ T_00 (warps 0,1) and T_32 = -T_33 @ L_32 @ T_22 (warps 2,3)
    // First compute M_tmp = L_10 @ T_00 into T[b0+16..b0+31, b0..b0+15], then T_10 = -T_11 @ M_tmp
    {
        const int grp2 = warp >> 1;      // 0 or 1
        const int lid  = tid & 63;       // 0..63 (64 threads per 16x16 = 4 elems/thread)
        const int b0   = grp2 * 32;
        float tmp4[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = lid * 4 + e;
            int ri = idx >> 4, cj = idx & 15;
            int i = b0 + 16 + ri, j = b0 + cj;
            float s = 0.0f;
            #pragma unroll
            for (int k = cj; k < 16; ++k) s += L[i * 64 + (b0 + k)] * T[(b0 + k) * 64 + j];
            tmp4[e] = s;
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = lid * 4 + e;
            int ri = idx >> 4, cj = idx & 15;
            T[(b0 + 16 + ri) * 64 + (b0 + cj)] = tmp4[e];
        }
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = lid * 4 + e;
            int ri = idx >> 4, cj = idx & 15;
            int i = b0 + 16 + ri, j = b0 + cj;
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k <= ri; ++k) s += T[i * 64 + (b0 + 16 + k)] * T[(b0 + 16 + k) * 64 + j];
            tmp4[e] = -s;
        }
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = lid * 4 + e;
            int ri = idx >> 4, cj = idx & 15;
            T[(b0 + 16 + ri) * 64 + (b0 + cj)] = tmp4[e];
        }
    }
    __syncthreads();

    // 3. Full 64x64 lower-left 32x32 block: T_BL = -T_BR @ (L_BL @ T_TL) (128 threads, 8 elems/thread)
    {
        float tmp8[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = tid * 8 + e;
            int ri = idx >> 5, cj = idx & 31;
            int i = 32 + ri;
            float s = 0.0f;
            for (int k = cj; k < 32; ++k) s += L[i * 64 + k] * T[k * 64 + cj];
            tmp8[e] = s;
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = tid * 8 + e;
            int ri = idx >> 5, cj = idx & 31;
            T[(32 + ri) * 64 + cj] = tmp8[e];
        }
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = tid * 8 + e;
            int ri = idx >> 5, cj = idx & 31;
            int i = 32 + ri;
            float s = 0.0f;
            for (int k = 0; k <= ri; ++k) s += T[i * 64 + (32 + k)] * T[(32 + k) * 64 + cj];
            tmp8[e] = -s;
        }
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = tid * 8 + e;
            int ri = idx >> 5, cj = idx & 31;
            T[(32 + ri) * 64 + cj] = tmp8[e];
        }
    }
    __syncthreads();
}

// Helper: Load 64x128 BF16 global tile into swizzled SMEM [64, 128] (with optional per-row scalar mul!)
static __device__ __forceinline__ void load_64x128_swz_final(
    __nv_bfloat16* sm, const __nv_bfloat16* gsrc, const float* row_scale_opt, int tid)
{
    // 64 rows * 16 chunks of 8 BF16 = 1024 uint4 loads / 128 threads = 8 loads/thread
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int idx = it * 128 + tid;
        int r   = idx >> 4;
        int c8  = idx & 15;
        uint4 raw = *reinterpret_cast<const uint4*>(gsrc + (size_t)r * 128ULL + (size_t)(c8 << 3));
        if (row_scale_opt != nullptr) {
            float sc = row_scale_opt[r];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            *reinterpret_cast<__nv_bfloat162*>(&raw.x) = __float22bfloat162_rn(make_float2(f0.x * sc, f0.y * sc));
            *reinterpret_cast<__nv_bfloat162*>(&raw.y) = __float22bfloat162_rn(make_float2(f1.x * sc, f1.y * sc));
            *reinterpret_cast<__nv_bfloat162*>(&raw.z) = __float22bfloat162_rn(make_float2(f2.x * sc, f2.y * sc));
            *reinterpret_cast<__nv_bfloat162*>(&raw.w) = __float22bfloat162_rn(make_float2(f3.x * sc, f3.y * sc));
        }
        *reinterpret_cast<uint4*>(sm + swz_bf16_128_final(r, c8)) = raw;
    }
}

static __device__ __forceinline__ void load_64x64_swz_final(
    __nv_bfloat16* sm, const __nv_bfloat16* gsrc, int g_row_stride, int tid)
{
    // 64 rows * 8 chunks of 8 BF16 = 512 uint4 loads / 128 threads = 4 loads/thread
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx = it * 128 + tid;
        int r   = idx >> 3;
        int c8  = idx & 7;
        uint4 raw = *reinterpret_cast<const uint4*>(gsrc + (size_t)r * (size_t)g_row_stride + (size_t)(c8 << 3));
        *reinterpret_cast<uint4*>(sm + swz_bf16_64_final(r, c8)) = raw;
    }
}

// GDN-2 (v32 Opt 32B-1): Segmented Chunkwise WY Preparation
// Dynamic SMEM cut 48 KB -> 32 KB (32,768 + 1,824 = 34.6 KB -> GUARANTEED 2 CTAs/SM!),
// parallel 64-thread expf & coalesced scalar stores, optional ephemeral T_bf_out_opt for bwd!
__global__ __launch_bounds__(128, 2) void gdn_wy_prep_fwd_final_kernel(
    const __nv_bfloat16* __restrict__ Q_n,      // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ K_n,      // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ V_in,     // [B, Hv, S_pad, 128]
    const __nv_bfloat16* __restrict__ ab_raw,   // [B, S, 2*Hv]
    const __nv_bfloat16* __restrict__ A_log,    // [Hv]
    const __nv_bfloat16* __restrict__ dt_bias,  // [Hv]
    const int32_t* __restrict__ doc_ids_opt,    // [B, S]
    int B, int S, int S_pad, int Hk, int Hv, int N_chunks,
    __nv_bfloat16* __restrict__ W_out,          // [B*Hv, N_chunks, 64, 128]
    __nv_bfloat16* __restrict__ U_raw_out,      // [B*Hv, N_chunks, 64, 128]
    __nv_bfloat16* __restrict__ A_intra_out,    // [B*Hv, N_chunks, 64, 64]
    float* __restrict__ G_seg_out,              // [B*Hv, N_chunks, 64]
    float* __restrict__ beta_out,               // [B*Hv, N_chunks, 64]
    float* __restrict__ exp_G_enter_out,        // [B*Hv, N_chunks, 64]
    float* __restrict__ tail_decay_out,         // [B*Hv, N_chunks, 64]
    float* __restrict__ chunk_decay_out,        // [B*Hv, N_chunks]
    __nv_bfloat16* __restrict__ T_bf_out_opt)   // [B*Hv, N_chunks, 64, 64] (ephemeral in bwd, nullptr in fwd!)
{
    const int c   = (int)blockIdx.x;
    const int bh  = (int)blockIdx.y;
    const int b   = bh / Hv;
    const int hv  = bh - b * Hv;
    const int hk  = hv / (Hv / Hk);
    const int bhk = b * Hk + hk;
    const int t0  = c * 64;
    const size_t ch_idx = (size_t)bh * (size_t)N_chunks + (size_t)c;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int c4   = lane & 3;
    const int m_warp = warp * 16;

    // 32 KB dynamic SMEM = 2 x 16 KB slots (fits 2 CTAs/SM with 30 KB headroom!)
    //   Slot A [0..16KB]:  sm_K (Steps 2-4) -> sm_T FP32 (Step 5) -> sm_K (Steps 6-7)
    //   Slot B [16..32KB]: sm_Q (Steps 2-3) -> sm_L FP32 (Steps 4-5) -> sm_T_bf BF16 (8 KB, Steps 5b-7)
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sm_K    = reinterpret_cast<__nv_bfloat16*>(smem_raw);           // 16 KB [64, 128]
    __nv_bfloat16* sm_Q    = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);   // 16 KB [64, 128]
    float*         sm_L    = reinterpret_cast<float*>(smem_raw + 16384);           // aliases sm_Q after Step 3!
    float*         sm_T    = reinterpret_cast<float*>(smem_raw);                   // aliases sm_K after Step 4!
    __nv_bfloat16* sm_T_bf = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);   // aliases sm_L after Step 5!

    __shared__ float   sm_glog[64];
    __shared__ float   sm_beta[64];
    __shared__ float   sm_Gseg[64];
    __shared__ float   sm_expGe[64];
    __shared__ float   sm_rhs_sc[64];
    __shared__ int32_t sm_seg[64];
    __shared__ int32_t sm_doc[64];
    __shared__ int32_t sm_ep_ei_es[3]; // [enter_prev, end_i, end_seg]
    __shared__ float   sm_G_end;

    // 1. Compute g_log, beta, doc, segmented G_seg (prefix on tid==0), parallel expf & stores on tid < 64!
    const float a_exp = expf(__bfloat162float(A_log[hv]));
    const float dt_b  = __bfloat162float(dt_bias[hv]);
    if (tid < 64) {
        const int t = t0 + tid;
        if (t < S) {
            const size_t ab_off = ((size_t)b * (size_t)S + (size_t)t) * (size_t)(2 * Hv);
            float a_r = __bfloat162float(ab_raw[ab_off + (size_t)hv]);
            float b_r = __bfloat162float(ab_raw[ab_off + (size_t)(Hv + hv)]);
            float x_sp = a_r + dt_b;
            float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            sm_glog[tid] = -a_exp * sp;
            sm_beta[tid] = __frcp_rn(1.0f + expf(-b_r));
            sm_doc[tid]  = (doc_ids_opt != nullptr) ? doc_ids_opt[(size_t)b * (size_t)S + (size_t)t] : 0;
        } else {
            sm_glog[tid] = 0.0f;
            sm_beta[tid] = 0.0f;
            sm_doc[tid]  = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int32_t doc_prev = (t0 > 0) ? ((doc_ids_opt != nullptr) ? doc_ids_opt[(size_t)b * (size_t)S + (size_t)(t0 - 1)] : 0) : sm_doc[0];
        const bool enter_prev  = (t0 == 0) || (sm_doc[0] == doc_prev && sm_doc[0] != -1);
        const int end_i = min(63, S - 1 - t0);

        int cur_seg = 0;
        sm_seg[0]  = (sm_doc[0] != -1) ? 0 : -1;
        sm_Gseg[0] = (enter_prev && sm_doc[0] != -1) ? sm_glog[0] : 0.0f;
        for (int i = 1; i < 64; ++i) {
            if (sm_doc[i] == -1) {
                sm_seg[i] = -1;
                sm_Gseg[i] = 0.0f;
            } else if (sm_doc[i] == sm_doc[i - 1]) {
                sm_seg[i] = cur_seg;
                sm_Gseg[i] = sm_Gseg[i - 1] + sm_glog[i];
            } else {
                cur_seg += 1;
                sm_seg[i] = cur_seg;
                sm_Gseg[i] = 0.0f;
            }
        }
        const int end_seg = (end_i >= 0) ? sm_seg[end_i] : -1;
        const float G_end = (end_i >= 0) ? sm_Gseg[end_i] : 0.0f;
        sm_ep_ei_es[0] = enter_prev ? 1 : 0;
        sm_ep_ei_es[1] = end_i;
        sm_ep_ei_es[2] = end_seg;
        sm_G_end = G_end;
        chunk_decay_out[ch_idx] = (enter_prev && end_seg == 0) ? expf(G_end) : 0.0f;
    }
    __syncthreads();

    if (tid < 64) {
        const bool enter_prev = (sm_ep_ei_es[0] != 0);
        const int  end_i      = sm_ep_ei_es[1];
        const int  end_seg    = sm_ep_ei_es[2];
        const float G_end     = sm_G_end;
        const int   si        = sm_seg[tid];
        const float gi        = sm_Gseg[tid];
        const float bi        = sm_beta[tid];
        const float ege = (enter_prev && si == 0) ? expf(gi) : 0.0f;
        const float td  = (tid <= end_i && end_seg >= 0 && si == end_seg) ? expf(fminf(G_end - gi, 0.0f)) : 0.0f;
        sm_expGe[tid]  = ege;
        sm_rhs_sc[tid] = bi * ege;
        const size_t m_base = ch_idx * 64ULL;
        G_seg_out[m_base + (size_t)tid]       = gi;
        beta_out[m_base + (size_t)tid]        = bi;
        exp_G_enter_out[m_base + (size_t)tid] = ege;
        tail_decay_out[m_base + (size_t)tid]  = td;
    }
    __syncthreads();

    // 2. Load K[c] and Q[c] into swizzled SMEM
    const __nv_bfloat16* K_src = K_n + ((size_t)bhk * (size_t)S_pad + (size_t)t0) * 128ULL;
    const __nv_bfloat16* Q_src = Q_n + ((size_t)bhk * (size_t)S_pad + (size_t)t0) * 128ULL;
    load_64x128_swz_final(sm_K, K_src, nullptr, tid);
    load_64x128_swz_final(sm_Q, Q_src, nullptr, tid);
    __syncthreads();

    // 3. Compute QK = Q @ K^T -> mask causal + doc decay -> write A_intra_out [64, 64] BF16
    {
        float qk[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { qk[nt][0]=0.f; qk[nt][1]=0.f; qk[nt][2]=0.f; qk[nt][3]=0.f; }
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            ld_a_bf16_final<128>(a, sm_Q, m_warp, k0, lane);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t ba[2], bb[2];
                ld_bt_bf16_final<128>(ba, bb, sm_K, nb * 16, k0, lane);
                mma_m16n8k16_bf16_final(qk[nb * 2 + 0], a, ba);
                mma_m16n8k16_bf16_final(qk[nb * 2 + 1], a, bb);
            }
        }
        const int r0 = m_warp + grp, r1 = r0 + 8;
        const int s_r0 = sm_seg[r0], s_r1 = sm_seg[r1];
        const float g_r0 = sm_Gseg[r0], g_r1 = sm_Gseg[r1];
        __nv_bfloat16* A_dst = A_intra_out + ch_idx * 4096ULL;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = nt * 8 + c4 * 2, c1 = c0 + 1;
            int s_c0 = sm_seg[c0], s_c1 = sm_seg[c1];
            float g_c0 = sm_Gseg[c0], g_c1 = sm_Gseg[c1];
            float v0 = (c0 <= r0 && s_r0 >= 0 && s_r0 == s_c0) ? (qk[nt][0] * expf(fminf(g_r0 - g_c0, 0.0f))) : 0.0f;
            float v1 = (c1 <= r0 && s_r0 >= 0 && s_r0 == s_c1) ? (qk[nt][1] * expf(fminf(g_r0 - g_c1, 0.0f))) : 0.0f;
            float v2 = (c0 <= r1 && s_r1 >= 0 && s_r1 == s_c0) ? (qk[nt][2] * expf(fminf(g_r1 - g_c0, 0.0f))) : 0.0f;
            float v3 = (c1 <= r1 && s_r1 >= 0 && s_r1 == s_c1) ? (qk[nt][3] * expf(fminf(g_r1 - g_c1, 0.0f))) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(A_dst + r0 * 64 + c0) = __float22bfloat162_rn(make_float2(v0, v1));
            *reinterpret_cast<__nv_bfloat162*>(A_dst + r1 * 64 + c0) = __float22bfloat162_rn(make_float2(v2, v3));
        }
    }
    __syncthreads();

    // 4. Compute KK = K @ K^T -> form unit lower-triangular L = I + M in sm_L (aliases dead sm_Q!)
    {
        float kk[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { kk[nt][0]=0.f; kk[nt][1]=0.f; kk[nt][2]=0.f; kk[nt][3]=0.f; }
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            ld_a_bf16_final<128>(a, sm_K, m_warp, k0, lane);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t ba[2], bb[2];
                ld_bt_bf16_final<128>(ba, bb, sm_K, nb * 16, k0, lane);
                mma_m16n8k16_bf16_final(kk[nb * 2 + 0], a, ba);
                mma_m16n8k16_bf16_final(kk[nb * 2 + 1], a, bb);
            }
        }
        const int r0 = m_warp + grp, r1 = r0 + 8;
        const int s_r0 = sm_seg[r0], s_r1 = sm_seg[r1];
        const float g_r0 = sm_Gseg[r0], g_r1 = sm_Gseg[r1];
        const float b_r0 = sm_beta[r0], b_r1 = sm_beta[r1];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = nt * 8 + c4 * 2, c1 = c0 + 1;
            int s_c0 = sm_seg[c0], s_c1 = sm_seg[c1];
            float g_c0 = sm_Gseg[c0], g_c1 = sm_Gseg[c1];
            sm_L[r0 * 64 + c0] = (c0 == r0) ? 1.0f : ((c0 < r0 && s_r0 >= 0 && s_r0 == s_c0) ? (b_r0 * expf(fminf(g_r0 - g_c0, 0.0f)) * kk[nt][0]) : 0.0f);
            sm_L[r0 * 64 + c1] = (c1 == r0) ? 1.0f : ((c1 < r0 && s_r0 >= 0 && s_r0 == s_c1) ? (b_r0 * expf(fminf(g_r0 - g_c1, 0.0f)) * kk[nt][1]) : 0.0f);
            sm_L[r1 * 64 + c0] = (c0 == r1) ? 1.0f : ((c0 < r1 && s_r1 >= 0 && s_r1 == s_c0) ? (b_r1 * expf(fminf(g_r1 - g_c0, 0.0f)) * kk[nt][2]) : 0.0f);
            sm_L[r1 * 64 + c1] = (c1 == r1) ? 1.0f : ((c1 < r1 && s_r1 >= 0 && s_r1 == s_c1) ? (b_r1 * expf(fminf(g_r1 - g_c1, 0.0f)) * kk[nt][3]) : 0.0f);
        }
    }
    __syncthreads();

    // 5. Exact FP32 triangular inversion T = L^{-1} into sm_T (aliases dead sm_K!)
    invert_unit_lower_64x64_f32_final(sm_L, sm_T, tid);

    // Pack sm_T (FP32 [64, 64]) -> swizzled BF16 [64, 64] into sm_T_bf (aliases dead sm_L!)
    // AND optionally emit linear [64, 64] BF16 T_bf_out_opt in backward (deletes 3rd T=L^-1 recompute!)
    __nv_bfloat16* T_dst = (T_bf_out_opt != nullptr) ? (T_bf_out_opt + ch_idx * 4096ULL) : nullptr;
    for (int idx = tid; idx < 2048; idx += 128) {
        int r = idx >> 5;
        int col = (idx & 31) * 2;
        __nv_bfloat162 p = __float22bfloat162_rn(make_float2(sm_T[r * 64 + col], sm_T[r * 64 + col + 1]));
        *reinterpret_cast<__nv_bfloat162*>(sm_T_bf + swz_bf16_elem_64_final(r, col)) = p;
        if (T_dst != nullptr) {
            *reinterpret_cast<__nv_bfloat162*>(T_dst + r * 64 + col) = p;
        }
    }
    __syncthreads();

    // 6. Reload K scaled by (beta * exp_G_enter) -> compute W = T_bf @ K_scaled -> write W_out [64, 128]
    load_64x128_swz_final(sm_K, K_src, sm_rhs_sc, tid);
    __syncthreads();
    {
        __nv_bfloat16* W_dst = W_out + ((size_t)bh * (size_t)N_chunks + (size_t)c) * 8192ULL;
        for (int n_half = 0; n_half < 2; ++n_half) {
            float acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4];
                ld_a_bf16_final<64>(a, sm_T_bf, m_warp, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<128>(ba, bb, sm_K, k0, n_half * 64 + nb * 16, lane);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
                }
            }
            const int r0 = m_warp + grp, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col = n_half * 64 + nt * 8 + c4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(W_dst + r0 * 128 + col) = __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
                *reinterpret_cast<__nv_bfloat162*>(W_dst + r1 * 128 + col) = __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
            }
        }
    }
    __syncthreads();

    // 7. Load V scaled by beta -> compute U_raw = T_bf @ V_scaled -> write U_raw_out [64, 128]
    const __nv_bfloat16* V_src = V_in + ((size_t)bh * (size_t)S_pad + (size_t)t0) * 128ULL;
    load_64x128_swz_final(sm_K, V_src, sm_beta, tid);
    __syncthreads();
    {
        __nv_bfloat16* U_dst = U_raw_out + ((size_t)bh * (size_t)N_chunks + (size_t)c) * 8192ULL;
        for (int n_half = 0; n_half < 2; ++n_half) {
            float acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4];
                ld_a_bf16_final<64>(a, sm_T_bf, m_warp, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<128>(ba, bb, sm_K, k0, n_half * 64 + nb * 16, lane);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
                }
            }
            const int r0 = m_warp + grp, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col = n_half * 64 + nt * 8 + c4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(U_dst + r0 * 128 + col) = __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
                *reinterpret_cast<__nv_bfloat162*>(U_dst + r1 * 128 + col) = __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
            }
        }
    }
}

// NEW v40 Priority 7B: Coalesced Per-bv Row-Scaled FP8 E4M3 Compression for Adaptive BV in {64, 32, 16}!
//   - Layouts: S_hist_fp8 [B*Hv, N_chunks, N_BV, 128, BV] u8 + S_hist_sc [B*Hv, N_chunks, N_BV, 128] bf16
//              U_c_fp8    [B*Hv, N_chunks, N_BV,  64, BV] u8 + U_c_sc    [B*Hv, N_chunks, N_BV,  64] bf16
//   - 256 B/warp coalesced STG.E.64 .cs & LDG.E.64 for ALL BV in {64, 32, 16}!
template <int ROWS, int BV>
static __device__ __forceinline__ void save_smem_bf16_bv_to_fp8_final(
    const __nv_bfloat16* __restrict__ sm_src,
    uint8_t* __restrict__ fp8_dst,
    __nv_bfloat16* __restrict__ sc_dst,
    int tid)
{
    constexpr int C8_PER_ROW = BV >> 3;           // 8 (BV=64), 4 (BV=32), 2 (BV=16)
    constexpr int ROWS_PER_IT = 128 / C8_PER_ROW; // 16, 32, 64
    constexpr int ITERS = ROWS / ROWS_PER_IT;     // (8,4), (4,2), (2,1)
    const int r_loc = tid / C8_PER_ROW;
    const int c8    = tid & (C8_PER_ROW - 1);
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int r = it * ROWS_PER_IT + r_loc;
        uint4 raw = *reinterpret_cast<const uint4*>(sm_src + swz_bf16_c_final<BV>(r, c8));
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        float m01 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        float m23 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
        float am  = fmaxf(m01, m23);
        if constexpr (C8_PER_ROW >= 2) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
        if constexpr (C8_PER_ROW >= 4) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
        if constexpr (C8_PER_ROW >= 8) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
        __nv_bfloat16 sc_bf = ceil_bf16_scale_dev(fmaxf(am * (1.0f / 448.0f), 1e-30f));
        if (c8 == 0) sc_dst[r] = sc_bf;
        float inv = (am > 1e-30f) ? __frcp_rn(__bfloat162float(sc_bf)) : 0.0f;
        uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(f0.x * inv, f0.y * inv);
        uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(f1.x * inv, f1.y * inv);
        uint16_t e2 = cvt_f32x2_to_e4m3x2_rtn(f2.x * inv, f2.y * inv);
        uint16_t e3 = cvt_f32x2_to_e4m3x2_rtn(f3.x * inv, f3.y * inv);
        uint32_t w0 = (uint32_t)e0 | ((uint32_t)e1 << 16);
        uint32_t w1 = (uint32_t)e2 | ((uint32_t)e3 << 16);
        uint8_t* dst_p = fp8_dst + (size_t)r * (size_t)BV + (size_t)(c8 << 3);
        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                     :: "l"(dst_p), "r"(w0), "r"(w1) : "memory");
    }
}

template <int ROWS, int BV>
static __device__ __forceinline__ void load_fp8_bv_to_smem_bf16_final(
    __nv_bfloat16* __restrict__ sm_dst,
    const uint8_t* __restrict__ fp8_src,
    const __nv_bfloat16* __restrict__ sc_src,
    int tid)
{
    constexpr int C8_PER_ROW  = BV >> 3;
    constexpr int ROWS_PER_IT = 128 / C8_PER_ROW;
    constexpr int ITERS       = ROWS / ROWS_PER_IT;
    const int r_loc = tid / C8_PER_ROW;
    const int c8    = tid & (C8_PER_ROW - 1);
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int r = it * ROWS_PER_IT + r_loc;
        const float sc = __bfloat162float(sc_src[r]);
        uint2 raw = *reinterpret_cast<const uint2*>(fp8_src + (size_t)r * (size_t)BV + (size_t)(c8 << 3));
        float2 f0 = e4m3x2_to_f32x2_dev((uint16_t)(raw.x & 0xFFFFu));
        float2 f1 = e4m3x2_to_f32x2_dev((uint16_t)(raw.x >> 16));
        float2 f2 = e4m3x2_to_f32x2_dev((uint16_t)(raw.y & 0xFFFFu));
        float2 f3 = e4m3x2_to_f32x2_dev((uint16_t)(raw.y >> 16));
        uint4 out_u4;
        *reinterpret_cast<__nv_bfloat162*>(&out_u4.x) = __float22bfloat162_rn(make_float2(f0.x * sc, f0.y * sc));
        *reinterpret_cast<__nv_bfloat162*>(&out_u4.y) = __float22bfloat162_rn(make_float2(f1.x * sc, f1.y * sc));
        *reinterpret_cast<__nv_bfloat162*>(&out_u4.z) = __float22bfloat162_rn(make_float2(f2.x * sc, f2.y * sc));
        *reinterpret_cast<__nv_bfloat162*>(&out_u4.w) = __float22bfloat162_rn(make_float2(f3.x * sc, f3.y * sc));
        *reinterpret_cast<uint4*>(sm_dst + swz_bf16_c_final<BV>(r, c8)) = out_u4;
    }
}

// GDN-3 (v40 Priority 7B): Adaptive BV in {64, 32, 16} Inter-Chunk State Recurrence Forward!
//   Grid: (128/BV, B*Hv), Block: 128, Dynamic SMEM: 48 KB (BV=64) / 36 KB (BV=32) / 30 KB (BV=16)!
template <int BV>
__global__ __launch_bounds__(128, (BV == 16) ? 3 : 2) void gdn_chunk_state_fwd_final_kernel(
    const __nv_bfloat16* __restrict__ Q_n,         // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ K_n,         // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ W_in,        // [B*Hv, N_chunks, 64, 128]
    const __nv_bfloat16* __restrict__ U_raw_in,    // [B*Hv, N_chunks, 64, 128]
    const __nv_bfloat16* __restrict__ A_intra_in,  // [B*Hv, N_chunks, 64, 64]
    const float* __restrict__ exp_G_enter_in,      // [B*Hv, N_chunks, 64]
    const float* __restrict__ tail_decay_in,       // [B*Hv, N_chunks, 64]
    const float* __restrict__ chunk_decay_in,      // [B*Hv, N_chunks]
    int B, int S, int S_pad, int Hk, int Hv, int N_chunks,
    __nv_bfloat16* __restrict__ Y_out,             // [B, S, Hv, 128]
    uint8_t* __restrict__ S_hist_fp8_out,          // [B*Hv, N_chunks, N_BV, 128, BV]
    __nv_bfloat16* __restrict__ S_hist_sc_out,     // [B*Hv, N_chunks, N_BV, 128]
    uint8_t* __restrict__ U_c_fp8_out,             // [B*Hv, N_chunks, N_BV, 64, BV]
    __nv_bfloat16* __restrict__ U_c_sc_out)        // [B*Hv, N_chunks, N_BV, 64]
{
    constexpr int N_BV  = 128 / BV;
    constexpr int NB_BV = BV >> 4;
    constexpr int NT_BV = BV >> 3;
    constexpr size_t SM_S_BYTES = (size_t)(128 * BV * 2);
    constexpr size_t SM_U_BYTES = (size_t)(64 * BV * 2);

    const int bv  = (int)blockIdx.x;
    const int bh  = (int)blockIdx.y;
    const int b   = bh / Hv;
    const int hv  = bh - b * Hv;
    const int hk  = hv / (Hv / Hk);
    const int bhk = b * Hk + hk;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int c4   = lane & 3;
    const int m_warp = warp * 16;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sm_S = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sm_M = reinterpret_cast<__nv_bfloat16*>(smem_raw + SM_S_BYTES);
    __nv_bfloat16* sm_U = reinterpret_cast<__nv_bfloat16*>(smem_raw + SM_S_BYTES + 16384);
    __nv_bfloat16* sm_A = reinterpret_cast<__nv_bfloat16*>(smem_raw + SM_S_BYTES + 16384 + SM_U_BYTES);
    __shared__ float sm_sc[64];

    float S_reg[2][NT_BV][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT_BV; ++nt) {
            S_reg[mt][nt][0] = 0.f; S_reg[mt][nt][1] = 0.f;
            S_reg[mt][nt][2] = 0.f; S_reg[mt][nt][3] = 0.f;
        }

    for (int c = 0; c < N_chunks; ++c) {
        const int t0 = c * 64;
        const size_t ch_idx    = (size_t)bh * (size_t)N_chunks + (size_t)c;
        const size_t ch_bv_idx = ch_idx * (size_t)N_BV + (size_t)bv;

        // 1. Stage S_reg (FP32) -> sm_S [128, BV] BF16
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16 + grp, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < NT_BV; ++nt) {
                int col = nt * 8 + c4 * 2;
                __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(S_reg[mt][nt][0], S_reg[mt][nt][1]));
                __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(S_reg[mt][nt][2], S_reg[mt][nt][3]));
                *reinterpret_cast<__nv_bfloat162*>(sm_S + swz_bf16_elem_c_final<BV>(r0, col)) = p0;
                *reinterpret_cast<__nv_bfloat162*>(sm_S + swz_bf16_elem_c_final<BV>(r1, col)) = p1;
            }
        }
        load_64x128_swz_final(sm_M, W_in + ch_idx * 8192ULL, nullptr, tid);
        __syncthreads();

        if (S_hist_fp8_out != nullptr) {
            save_smem_bf16_bv_to_fp8_final<128, BV>(
                sm_S,
                S_hist_fp8_out + ch_bv_idx * (size_t)(128 * BV),
                S_hist_sc_out  + ch_bv_idx * 128ULL,
                tid);
        }

        // 2. u_c = U_raw[c, :, bv] - W[c] @ S_T
        {
            float ws[NT_BV][4];
            #pragma unroll
            for (int nt = 0; nt < NT_BV; ++nt) { ws[nt][0]=0.f; ws[nt][1]=0.f; ws[nt][2]=0.f; ws[nt][3]=0.f; }
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                uint32_t a[4];
                ld_a_bf16_final<128>(a, sm_M, m_warp, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < NB_BV; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<BV>(ba, bb, sm_S, k0, nb * 16, lane);
                    mma_m16n8k16_bf16_final(ws[nb * 2 + 0], a, ba);
                    mma_m16n8k16_bf16_final(ws[nb * 2 + 1], a, bb);
                }
            }
            const __nv_bfloat16* Ur_src = U_raw_in + ch_idx * 8192ULL + (size_t)(bv * BV);
            const int r0 = m_warp + grp, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < NT_BV; ++nt) {
                int col = nt * 8 + c4 * 2;
                float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Ur_src + (size_t)r0 * 128ULL + col));
                float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Ur_src + (size_t)r1 * 128ULL + col));
                __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(u0.x - ws[nt][0], u0.y - ws[nt][1]));
                __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(u1.x - ws[nt][2], u1.y - ws[nt][3]));
                *reinterpret_cast<__nv_bfloat162*>(sm_U + swz_bf16_elem_c_final<BV>(r0, col)) = p0;
                *reinterpret_cast<__nv_bfloat162*>(sm_U + swz_bf16_elem_c_final<BV>(r1, col)) = p1;
            }
        }
        __syncthreads();

        if (U_c_fp8_out != nullptr) {
            save_smem_bf16_bv_to_fp8_final<64, BV>(
                sm_U,
                U_c_fp8_out + ch_bv_idx * (size_t)(64 * BV),
                U_c_sc_out  + ch_bv_idx * 64ULL,
                tid);
        }

        // 3. Load Q_scaled[c] -> sm_M [64, 128] and A_intra[c] -> sm_A [64, 64]
        if (tid < 64) sm_sc[tid] = exp_G_enter_in[ch_idx * 64ULL + (size_t)tid];
        __syncthreads();
        load_64x128_swz_final(sm_M, Q_n + ((size_t)bhk * (size_t)S_pad + (size_t)t0) * 128ULL, sm_sc, tid);
        load_64x64_swz_final(sm_A, A_intra_in + ch_idx * 4096ULL, 64, tid);
        __syncthreads();

        // 4. Y_c = sm_Q_scaled @ sm_S + sm_A @ sm_U -> write Y_out [b, t, hv, bv*BV..+BV-1]
        {
            float y_acc[NT_BV][4];
            #pragma unroll
            for (int nt = 0; nt < NT_BV; ++nt) { y_acc[nt][0]=0.f; y_acc[nt][1]=0.f; y_acc[nt][2]=0.f; y_acc[nt][3]=0.f; }
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                uint32_t a[4];
                ld_a_bf16_final<128>(a, sm_M, m_warp, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < NB_BV; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<BV>(ba, bb, sm_S, k0, nb * 16, lane);
                    mma_m16n8k16_bf16_final(y_acc[nb * 2 + 0], a, ba);
                    mma_m16n8k16_bf16_final(y_acc[nb * 2 + 1], a, bb);
                }
            }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4];
                ld_a_bf16_final<64>(a, sm_A, m_warp, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < NB_BV; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<BV>(ba, bb, sm_U, k0, nb * 16, lane);
                    mma_m16n8k16_bf16_final(y_acc[nb * 2 + 0], a, ba);
                    mma_m16n8k16_bf16_final(y_acc[nb * 2 + 1], a, bb);
                }
            }
            const int r0 = m_warp + grp, r1 = r0 + 8;
            const int tr0 = t0 + r0, tr1 = t0 + r1;
            const size_t row_stride = (size_t)Hv * 128ULL;
            if (tr0 < S) {
                __nv_bfloat16* yd = Y_out + ((size_t)b * (size_t)S + (size_t)tr0) * row_stride + (size_t)hv * 128ULL + (size_t)(bv * BV);
                #pragma unroll
                for (int nt = 0; nt < NT_BV; ++nt) {
                    *reinterpret_cast<__nv_bfloat162*>(yd + nt * 8 + c4 * 2) = __float22bfloat162_rn(make_float2(y_acc[nt][0], y_acc[nt][1]));
                }
            }
            if (tr1 < S) {
                __nv_bfloat16* yd = Y_out + ((size_t)b * (size_t)S + (size_t)tr1) * row_stride + (size_t)hv * 128ULL + (size_t)(bv * BV);
                #pragma unroll
                for (int nt = 0; nt < NT_BV; ++nt) {
                    *reinterpret_cast<__nv_bfloat162*>(yd + nt * 8 + c4 * 2) = __float22bfloat162_rn(make_float2(y_acc[nt][2], y_acc[nt][3]));
                }
            }
        }
        __syncthreads();

        // 5. Update S_reg = chunk_decay * S_reg + K_tail^T @ sm_U
        if (c + 1 < N_chunks) {
            if (tid < 64) sm_sc[tid] = tail_decay_in[ch_idx * 64ULL + (size_t)tid];
            __syncthreads();
            load_64x128_swz_final(sm_M, K_n + ((size_t)bhk * (size_t)S_pad + (size_t)t0) * 128ULL, sm_sc, tid);
            __syncthreads();

            const float cd = chunk_decay_in[ch_idx];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT_BV; ++nt) {
                    S_reg[mt][nt][0] *= cd; S_reg[mt][nt][1] *= cd;
                    S_reg[mt][nt][2] *= cd; S_reg[mt][nt][3] *= cd;
                }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a0[4], a1[4];
                ld_at_bf16_final<128>(a0, sm_M, warp * 32,      k0, lane);
                ld_at_bf16_final<128>(a1, sm_M, warp * 32 + 16, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < NB_BV; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<BV>(ba, bb, sm_U, k0, nb * 16, lane);
                    mma_m16n8k16_bf16_final(S_reg[0][nb * 2 + 0], a0, ba);
                    mma_m16n8k16_bf16_final(S_reg[0][nb * 2 + 1], a0, bb);
                    mma_m16n8k16_bf16_final(S_reg[1][nb * 2 + 0], a1, ba);
                    mma_m16n8k16_bf16_final(S_reg[1][nb * 2 + 1], a1, bb);
                }
            }
            __syncthreads();
        }
    }
}

// GDN-4A: Fused ZeroCentered/Standard OutNorm(128) * silu(z) Forward (Grid: cdiv(M*Hv, 8), Block: 256)
template <bool ZERO_CENTERED>
__global__ __launch_bounds__(256, 4) void gdn_outnorm_silu_gate_fwd_final_kernel(
    const __nv_bfloat16* __restrict__ Y_in,    // [total_rows, 128]
    const __nv_bfloat16* __restrict__ Z_in,    // [total_rows, 128]
    const __nv_bfloat16* __restrict__ norm_w,  // [128]
    int total_rows, float eps,
    __nv_bfloat16* __restrict__ out,           // [total_rows, 128]
    uint8_t* __restrict__ y_fp8,               // [total_rows, 128] or nullptr
    __nv_bfloat16* __restrict__ y_sc,          // [total_rows] or nullptr
    uint8_t* __restrict__ z_fp8,               // [total_rows, 128] or nullptr
    __nv_bfloat16* __restrict__ z_sc)          // [total_rows] or nullptr
{
    const int row  = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    if (row >= total_rows) return;
    const int col = lane * 4;
    const size_t base = (size_t)row * 128ULL;

    uint2 ry = *reinterpret_cast<const uint2*>(Y_in + base + (size_t)col);
    uint2 rz = *reinterpret_cast<const uint2*>(Z_in + base + (size_t)col);
    uint2 rw = *reinterpret_cast<const uint2*>(norm_w + col);
    float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ry.x));
    float2 y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ry.y));
    float2 z0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rz.x));
    float2 z1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rz.y));
    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));

    float ss   = y0.x*y0.x + y0.y*y0.y + y1.x*y1.x + y1.y*y1.y;
    float am_y = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y1.x), fabsf(y1.y)));
    float am_z = fmaxf(fmaxf(fabsf(z0.x), fabsf(z0.y)), fmaxf(fabsf(z1.x), fabsf(z1.y)));
    ss   = warp_sum_32(ss);
    am_y = warp_max_32(am_y);
    am_z = warp_max_32(am_z);
    float rstd = rsqrtf(ss * (1.0f / 128.0f) + eps);

    if (y_fp8 != nullptr) {
        float scy = fmaxf(am_y * (1.0f / 448.0f), 1e-30f), iy = 1.0f / scy;
        float scz = fmaxf(am_z * (1.0f / 448.0f), 1e-30f), iz = 1.0f / scz;
        if (lane == 0) { y_sc[row] = __float2bfloat16_rn(scy); z_sc[row] = __float2bfloat16_rn(scz); }
        uint16_t ye0 = cvt_f32x2_to_e4m3x2_rtn(y0.x * iy, y0.y * iy);
        uint16_t ye1 = cvt_f32x2_to_e4m3x2_rtn(y1.x * iy, y1.y * iy);
        uint16_t ze0 = cvt_f32x2_to_e4m3x2_rtn(z0.x * iz, z0.y * iz);
        uint16_t ze1 = cvt_f32x2_to_e4m3x2_rtn(z1.x * iz, z1.y * iz);
        *reinterpret_cast<uint32_t*>(y_fp8 + base + (size_t)col) = (uint32_t)ye0 | ((uint32_t)ye1 << 16);
        *reinterpret_cast<uint32_t*>(z_fp8 + base + (size_t)col) = (uint32_t)ze0 | ((uint32_t)ze1 << 16);
    }

    const float w_off = ZERO_CENTERED ? 1.0f : 0.0f;
    auto silu_f = [](float v) { return v / (1.0f + __expf(-v)); };
    uint2 oo;
    *reinterpret_cast<__nv_bfloat162*>(&oo.x) = __float22bfloat162_rn(make_float2(
        y0.x * rstd * (w0.x + w_off) * silu_f(z0.x),
        y0.y * rstd * (w0.y + w_off) * silu_f(z0.y)));
    *reinterpret_cast<__nv_bfloat162*>(&oo.y) = __float22bfloat162_rn(make_float2(
        y1.x * rstd * (w1.x + w_off) * silu_f(z1.x),
        y1.y * rstd * (w1.y + w_off) * silu_f(z1.y)));
    *reinterpret_cast<uint2*>(out + base + (size_t)col) = oo;
}

// =============================================================================
// NEW v34 Priority 1: Fused GDN `OutNorm * SiLU(z) -> o_proj Dual RHT-16`
//   1. `gdn_z_w_amax_final_kernel<ZERO_CENTERED>`:
//      Scans ONLY `Z_in` (L2-hot right after `z_gate_proj`!) + `norm_w[0..127]`, ZERO read of `Y_buf`!
//      Exact zero-clipping bound: |silu(z)| <= (z >= 0) ? z : min(-z, 0.278465f),
//      ||RMSNorm(y)||_2 < sqrt(128) = 11.3137085f -> orthogonal RHT-16 row needs 0 4x inflation!
//   2. `gdn_outnorm_silu_rht16_final_kernel<ZERO_CENTERED, MODE, EMIT_COL>`:
//      Grid=(Hv, M/64), Block=256 (8 warps), 18.25 KB static SMEM (4 CTAs/SM, 0 spills, 0 out_bf)!
//      MODE=1: Path B MXFP8 (Sym-INT4 RTN -> E4M3+UE8M0 blk-32 row, packed u4 Sym-INT4 SR col)
//      MODE=2: Path C NVFP4 (RTN E2M1+UE4M3 blk-16 row, unbiased SR E2M1+UE4M3 col)
// =============================================================================

template <bool ZERO_CENTERED>
__global__ __launch_bounds__(256, 4) void gdn_z_w_amax_final_kernel(
    const __nv_bfloat16* __restrict__ Z_in,    // [B*S*Hv*128]
    const __nv_bfloat16* __restrict__ norm_w,  // [128]
    uint64_t n_elems,
    float* __restrict__ d_zw_out)              // [2]: {max(|silu_bound(z)|), max(|w + w_off|)}
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto silu_bnd = [](float z) -> float {
        return (z >= 0.0f) ? z : fminf(-z, 0.278465f);
    };

    float loc_z = 0.0f;
    const uint64_t n_vec8 = n_elems >> 3;
    const bool fast_vec = ((n_elems & 7ULL) == 0ULL) && ((((uintptr_t)Z_in) & 15ULL) == 0ULL);
    if (fast_vec) {
        const uint4* vptr = reinterpret_cast<const uint4*>(Z_in);
        const uint64_t gid  = (uint64_t)blockIdx.x * 256ULL + (uint64_t)tid;
        const uint64_t gstr = (uint64_t)gridDim.x * 256ULL;
        for (uint64_t idx = gid; idx < n_vec8; idx += gstr) {
            uint4 r = vptr[idx];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.w));
            float m0 = fmaxf(fmaxf(silu_bnd(f0.x), silu_bnd(f0.y)), fmaxf(silu_bnd(f1.x), silu_bnd(f1.y)));
            float m1 = fmaxf(fmaxf(silu_bnd(f2.x), silu_bnd(f2.y)), fmaxf(silu_bnd(f3.x), silu_bnd(f3.y)));
            loc_z = fmaxf(loc_z, fmaxf(m0, m1));
        }
    } else {
        const uint64_t gid  = (uint64_t)blockIdx.x * 256ULL + (uint64_t)tid;
        const uint64_t gstr = (uint64_t)gridDim.x * 256ULL;
        for (uint64_t i = gid; i < n_elems; i += gstr) {
            loc_z = fmaxf(loc_z, silu_bnd(__bfloat162float(Z_in[i])));
        }
    }

    float loc_w = 0.0f;
    if (blockIdx.x == 0 && tid < 128) {
        const float w_off = ZERO_CENTERED ? 1.0f : 0.0f;
        loc_w = fabsf(__bfloat162float(norm_w[tid]) + w_off);
    }

    loc_z = warp_max_32(loc_z);
    loc_w = warp_max_32(loc_w);
    __shared__ float sm_z[8];
    __shared__ float sm_w[8];
    if (lane == 0) {
        sm_z[warp] = loc_z;
        sm_w[warp] = loc_w;
    }
    __syncthreads();
    if (tid == 0) {
        float gz = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gz = fmaxf(gz, sm_z[w]);
        if (gz > 0.0f && isfinite(gz)) {
            atomicMax(reinterpret_cast<unsigned int*>(d_zw_out + 0), __float_as_uint(gz));
        }
        if (blockIdx.x == 0) {
            float gw = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) gw = fmaxf(gw, sm_w[w]);
            d_zw_out[1] = isfinite(gw) ? gw : 0.0f;
        }
    }
}

template <bool ZERO_CENTERED, int MODE, bool EMIT_COL>
__global__ __launch_bounds__(256, 4) void gdn_outnorm_silu_rht16_final_kernel(
    const __nv_bfloat16* __restrict__ Y_in,    // [B*S, Hv, 128]
    const __nv_bfloat16* __restrict__ Z_in,    // [B*S, Hv, 128]
    const __nv_bfloat16* __restrict__ norm_w,  // [128]
    const float* __restrict__ d_zw,            // [2]: {z_max, w_max}
    int M, int Hv, float eps,
    int C_pad_row, int C_pad_col,
    uint8_t* __restrict__ y_fp8,               // [M*Hv, 128] if EMIT_COL
    __nv_bfloat16* __restrict__ y_sc,          // [M*Hv] if EMIT_COL
    uint8_t* __restrict__ z_fp8,               // [M*Hv, 128] if EMIT_COL
    __nv_bfloat16* __restrict__ z_sc,          // [M*Hv] if EMIT_COL
    uint8_t* __restrict__ O_row_q,             // [M, H/2] (MODE==2) or [M, H] (MODE==1)
    uint8_t* __restrict__ O_row_sf,            // SWIZZLE_32_4_4
    float* __restrict__ o_row_sdec_out,        // [1] if MODE==2 else optional
    uint8_t* __restrict__ O_col_q,             // [H, M/2] if EMIT_COL
    uint8_t* __restrict__ O_col_sf,            // SWIZZLE_32_4_4 (MODE==2) or [H, M/16] (MODE==1)
    float* __restrict__ o_col_sdec_out,        // [1] if EMIT_COL
    uint32_t col_rng_key,
    const uint32_t* __restrict__ d_rng_step)
{
    // 18.25 KB static SMEM when EMIT_COL=true (4 CTAs/SM, 0 bank conflicts); stripped by ptxas when EMIT_COL=false!
    alignas(16) __shared__ __nv_bfloat16 sm_o[64][128];
    alignas(16) __shared__ uint32_t col_pack[64][8];
    __shared__ uint8_t sf_pack[64][4];

    const int hv   = (int)blockIdx.x;
    const int m0   = (int)blockIdx.y * 64;
    const int H    = Hv * 128;
    const int g_d0 = hv * 128;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31
    const int col  = lane * 4;  // 0, 4, ..., 124

    const float zw_prod   = d_zw[0] * d_zw[1];
    const bool zero_o     = !(zw_prod > 0.0f) || !isfinite(zw_prod);
    const float bound_row = zero_o ? 0.0f : (11.36f * zw_prod);
    const float bound_col = 4.0f * bound_row;
    const float s_dec_row = (MODE == 2) ? (bound_row * (1.0f / 2688.0f)) : (bound_row * (1.0f / 448.0f));
    const float inv_s_row = zero_o ? 0.0f : __frcp_rn(fmaxf(s_dec_row, 1e-38f));
    const float inv_6s_row = inv_s_row * (1.0f / 6.0f);
    const float s_dec_col = (MODE == 2) ? (bound_col * (1.0f / 2688.0f)) : (bound_col * (1.0f / 448.0f));
    const float inv_s_col = zero_o ? 0.0f : __frcp_rn(fmaxf(s_dec_col, 1e-38f));
    const float inv_6s_col = inv_s_col * (1.0f / 6.0f);

    if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
        if (o_row_sdec_out != nullptr) *o_row_sdec_out = s_dec_row;
        if constexpr (EMIT_COL) {
            if (o_col_sdec_out != nullptr) *o_col_sdec_out = s_dec_col;
        }
    }

    const float w_off = ZERO_CENTERED ? 1.0f : 0.0f;
    uint2 rw = *reinterpret_cast<const uint2*>(norm_w + col);
    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
    const float wv[4] = {w0.x + w_off, w0.y + w_off, w1.x + w_off, w1.y + w_off};

    const int blk64_in = col >> 6;
    const int c_in     = col & 63;

    // Phase 1: 8 passes x 8 warps = 64 rows -> OutNorm * SiLU(z) + saved FP8 y/z + in-warp Row RHT-16!
    #pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        const int r_loc = pass * 8 + warp;
        const int row_g = m0 + r_loc;
        const size_t head_row = (size_t)row_g * (size_t)Hv + (size_t)hv;
        const size_t base     = head_row * 128ULL;

        uint2 ry = *reinterpret_cast<const uint2*>(Y_in + base + (size_t)col);
        uint2 rz = *reinterpret_cast<const uint2*>(Z_in + base + (size_t)col);
        float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ry.x));
        float2 y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ry.y));
        float2 z0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rz.x));
        float2 z1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rz.y));

        float ss = y0.x*y0.x + y0.y*y0.y + y1.x*y1.x + y1.y*y1.y;
        ss = warp_sum_32(ss);
        const float rstd = rsqrtf(ss * (1.0f / 128.0f) + eps);

        if constexpr (EMIT_COL) {
            float am_y = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y1.x), fabsf(y1.y)));
            float am_z = fmaxf(fmaxf(fabsf(z0.x), fabsf(z0.y)), fmaxf(fabsf(z1.x), fabsf(z1.y)));
            am_y = warp_max_32(am_y);
            am_z = warp_max_32(am_z);
            float scy = fmaxf(am_y * (1.0f / 448.0f), 1e-30f), iy = 1.0f / scy;
            float scz = fmaxf(am_z * (1.0f / 448.0f), 1e-30f), iz = 1.0f / scz;
            if (lane == 0) {
                y_sc[head_row] = __float2bfloat16_rn(scy);
                z_sc[head_row] = __float2bfloat16_rn(scz);
            }
            uint16_t ye0 = cvt_f32x2_to_e4m3x2_rtn(y0.x * iy, y0.y * iy);
            uint16_t ye1 = cvt_f32x2_to_e4m3x2_rtn(y1.x * iy, y1.y * iy);
            uint16_t ze0 = cvt_f32x2_to_e4m3x2_rtn(z0.x * iz, z0.y * iz);
            uint16_t ze1 = cvt_f32x2_to_e4m3x2_rtn(z1.x * iz, z1.y * iz);
            *reinterpret_cast<uint32_t*>(y_fp8 + base + (size_t)col) = (uint32_t)ye0 | ((uint32_t)ye1 << 16);
            *reinterpret_cast<uint32_t*>(z_fp8 + base + (size_t)col) = (uint32_t)ze0 | ((uint32_t)ze1 << 16);
        }

        auto silu_f = [](float v) { return v / (1.0f + __expf(-v)); };
        float o[4];
        o[0] = y0.x * rstd * wv[0] * silu_f(z0.x);
        o[1] = y0.y * rstd * wv[1] * silu_f(z0.y);
        o[2] = y1.x * rstd * wv[2] * silu_f(z1.x);
        o[3] = y1.y * rstd * wv[3] * silu_f(z1.y);

        if constexpr (EMIT_COL) {
            const int c_swz = blk64_in * 64 + (c_in ^ (((r_loc >> 4) & 3) * 8));
            uint2 os;
            *reinterpret_cast<__nv_bfloat162*>(&os.x) = __float22bfloat162_rn(make_float2(o[0], o[1]));
            *reinterpret_cast<__nv_bfloat162*>(&os.y) = __float22bfloat162_rn(make_float2(o[2], o[3]));
            *reinterpret_cast<uint2*>(&sm_o[r_loc][c_swz]) = os;
        }

        // In-warp 4-lane quad Row RHT-16 (only 2 warp shuffles!)
        rht16_quad4_inwarp_final(o, lane & 3);
        float am4  = fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3])));
        float am16 = grp4_max_final(am4);

        if constexpr (MODE == 2) {
            // Path C: NVFP4 RTN E2M1 + UE4M3 SWIZZLE_32_4_4
            uint8_t d_byte = zero_o ? 0u : cvt_f32_to_ue4m3(am16 * inv_6s_row);
            float d_tilde  = cvt_ue4m3_to_f32(d_byte);
            float m_b      = (d_tilde > 0.0f && !zero_o) ? (inv_s_row * __frcp_rn(d_tilde)) : 0.0f;
            uint32_t lo16  = (uint32_t)cvt_f32x2_to_e2m1x2_rtn_final(o[0] * m_b, o[1] * m_b)
                           | ((uint32_t)cvt_f32x2_to_e2m1x2_rtn_final(o[2] * m_b, o[3] * m_b) << 8);
            uint32_t hi16  = __shfl_xor_sync(0xFFFFFFFFu, lo16, 1);
            uint32_t w32   = lo16 | (hi16 << 16);
            uint32_t w1_s  = __shfl_xor_sync(0xFFFFFFFFu, w32, 2);
            uint32_t w2_s  = __shfl_xor_sync(0xFFFFFFFFu, w32, 4);
            uint32_t w3_s  = __shfl_xor_sync(0xFFFFFFFFu, w1_s, 4);
            if ((lane & 7) == 0) {
                st_cs_u4_final(O_row_q + (size_t)row_g * (size_t)(H >> 1) + (size_t)((g_d0 + col) >> 1),
                             make_uint4(w32, w1_s, w2_s, w3_s));
            }
            if ((lane & 3) == 0) {
                O_row_sf[swizzle_32_4_4_offset_final(row_g, (g_d0 + col) >> 4, C_pad_row)] = d_byte;
            }
        } else {
            // Path B: Exact Sym-INT4 RTN -> MXFP8 blk-32 E4M3 + UE8M0 SWIZZLE_32_4_4
            uint8_t sc_u8 = zero_o ? 0u : cvt_f32_to_ue4m3(am16 * inv_s_row);
            float eff     = cvt_ue4m3_to_f32(sc_u8) * s_dec_row;
            float inv_eff = (eff > 0.0f) ? (1.0f / fmaxf(eff, 1e-38f)) : 0.0f;
            float dq_step = eff * (1.0f / 7.0f);
            float dq[4];
            float dq_max4 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xn = fminf(fmaxf(o[j] * inv_eff, -1.0f), 1.0f);
                float d  = fminf(fmaxf(rintf(xn * 7.0f), -7.0f), 7.0f) * dq_step;
                dq[j]    = d;
                dq_max4  = fmaxf(dq_max4, fabsf(d));
            }
            float am32 = grp4_max_final(dq_max4);
            am32 = fmaxf(am32, __shfl_xor_sync(0xFFFFFFFFu, am32, 4));
            uint32_t e_r;
            float inv_Er;
            compute_mxfp8_ue8m0_scale_final(am32, e_r, inv_Er);
            uint16_t h0 = cvt_f32x2_to_e4m3x2_rtn(dq[0] * inv_Er, dq[1] * inv_Er);
            uint16_t h1 = cvt_f32x2_to_e4m3x2_rtn(dq[2] * inv_Er, dq[3] * inv_Er);
            uint32_t q4 = (uint32_t)h0 | ((uint32_t)h1 << 16);
            uint32_t w1_s = __shfl_xor_sync(0xFFFFFFFFu, q4, 1);
            uint32_t w2_s = __shfl_xor_sync(0xFFFFFFFFu, q4, 2);
            uint32_t w3_s = __shfl_xor_sync(0xFFFFFFFFu, w1_s, 2);
            if ((lane & 3) == 0) {
                st_cs_u4_final(O_row_q + (size_t)row_g * (size_t)H + (size_t)(g_d0 + col),
                             make_uint4(q4, w1_s, w2_s, w3_s));
            }
            if ((lane & 7) == 0) {
                O_row_sf[swizzle_32_4_4_offset_final(row_g, (g_d0 + col) >> 5, C_pad_row)] = (uint8_t)e_r;
            }
        }
    }

    // Phase 2: Column RHT-16 (when EMIT_COL): 256 threads cover 64 cols x 4 blk-16s per blk64 in {0, 1}!
    if constexpr (!EMIT_COL) return;
    __syncthreads();

    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    col_rng_key ^= step_xor;

    const int mb    = tid >> 6; // 0..3
    const int d_loc = tid & 63; // 0..63
    const int m_off = mb * 16;
    const int m_g   = m0 + m_off;

    #pragma unroll
    for (int blk64 = 0; blk64 < 2; ++blk64) {
        const int col_g = g_d0 + blk64 * 64 + d_loc;
        const int d_swz = blk64 * 64 + (d_loc ^ (mb * 8));

        float vc[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) vc[k] = __bfloat162float(sm_o[m_off + k][d_swz]);
        rht16_unscaled_reg_final(vc);

        float m01 = fmaxf(fmaxf(fabsf(vc[0]),  fabsf(vc[1])),  fmaxf(fabsf(vc[2]),  fabsf(vc[3])));
        float m23 = fmaxf(fmaxf(fabsf(vc[4]),  fabsf(vc[5])),  fmaxf(fabsf(vc[6]),  fabsf(vc[7])));
        float m45 = fmaxf(fmaxf(fabsf(vc[8]),  fabsf(vc[9])),  fmaxf(fabsf(vc[10]), fabsf(vc[11])));
        float m67 = fmaxf(fmaxf(fabsf(vc[12]), fabsf(vc[13])), fmaxf(fabsf(vc[14]), fabsf(vc[15])));
        float amax16 = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)) * 0.25f;

        uint32_t w0, w1;
        uint8_t sc_u8;
        if constexpr (MODE == 2) {
            sc_u8 = zero_o ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_6s_col);
            float d_t = cvt_ue4m3_to_f32(sc_u8);
            float m_b = (d_t > 0.0f && !zero_o) ? (0.25f * inv_s_col * __frcp_rn(d_t)) : 0.0f;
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
            sc_u8 = zero_o ? 0u : ceil_ue4m3_u8_final_dev(amax16 * inv_s_col);
            float eff = cvt_ue4m3_to_f32(sc_u8) * s_dec_col;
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

        *reinterpret_cast<uint2*>(&col_pack[d_loc][mb * 2]) = make_uint2(w0, w1);
        sf_pack[d_loc][mb] = sc_u8;
        __syncthreads();

        // Coalesced 128-bit STG.E.128 .cs writes (Warps 0..3) || 32-bit scale writes (Warps 4..5)
        if (tid < 128) {
            const int r_loc = tid >> 1;
            const int v4    = tid & 1;
            const int cg    = g_d0 + blk64 * 64 + r_loc;
            uint4 qv = *reinterpret_cast<const uint4*>(&col_pack[r_loc][v4 * 4]);
            st_cs_u4_final(O_col_q + (size_t)cg * (size_t)(M >> 1) + (size_t)(m0 >> 1) + (size_t)(v4 * 16), qv);
        } else if (tid < 192) {
            const int r_loc = tid - 128;
            const int cg    = g_d0 + blk64 * 64 + r_loc;
            uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&sf_pack[r_loc][0]);
            if constexpr (MODE == 2) {
                *reinterpret_cast<uint32_t*>(O_col_sf + swizzle_32_4_4_offset_final(cg, m0 >> 4, C_pad_col)) = sf4;
            } else {
                *reinterpret_cast<uint32_t*>(O_col_sf + (size_t)cg * (size_t)(M >> 4) + (size_t)(m0 >> 4)) = sf4;
            }
        }
        __syncthreads();
    }
}

// GDN-4B: Fused ZeroCentered/Standard OutNorm(128) * silu(z) Backward (0-Atomic Partial dW)
template <bool ZERO_CENTERED>
__global__ __launch_bounds__(256, 4) void gdn_outnorm_silu_gate_bwd_final_kernel(
    const __nv_bfloat16* __restrict__ d_out,   // [total_rows, 128]
    const uint8_t* __restrict__ y_fp8,         // [total_rows, 128]
    const __nv_bfloat16* __restrict__ y_sc,    // [total_rows]
    const uint8_t* __restrict__ z_fp8,         // [total_rows, 128]
    const __nv_bfloat16* __restrict__ z_sc,    // [total_rows]
    const __nv_bfloat16* __restrict__ norm_w,  // [128]
    int total_rows, float eps,
    __nv_bfloat16* __restrict__ dY_out,        // [total_rows, 128]
    __nv_bfloat16* __restrict__ dZ_out,        // [total_rows, 128]
    float* __restrict__ dw_partial)            // [gridDim.x, 128]
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = lane * 4;

    uint2 rw = *reinterpret_cast<const uint2*>(norm_w + col);
    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
    const float w_off = ZERO_CENTERED ? 1.0f : 0.0f;
    float wv[4] = {w0.x + w_off, w0.y + w_off, w1.x + w_off, w1.y + w_off};
    float dw_acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int row = (int)blockIdx.x * 8 + warp; row < total_rows; row += (int)gridDim.x * 8) {
        const size_t base = (size_t)row * 128ULL;
        const float scy = __bfloat162float(y_sc[row]);
        const float scz = __bfloat162float(z_sc[row]);
        uint32_t ey = *reinterpret_cast<const uint32_t*>(y_fp8 + base + (size_t)col);
        uint32_t ez = *reinterpret_cast<const uint32_t*>(z_fp8 + base + (size_t)col);
        uint2 rd    = *reinterpret_cast<const uint2*>(d_out + base + (size_t)col);
        float2 yf0 = e4m3x2_to_f32x2_dev((uint16_t)(ey & 0xFFFFu));
        float2 yf1 = e4m3x2_to_f32x2_dev((uint16_t)(ey >> 16));
        float2 zf0 = e4m3x2_to_f32x2_dev((uint16_t)(ez & 0xFFFFu));
        float2 zf1 = e4m3x2_to_f32x2_dev((uint16_t)(ez >> 16));
        float2 do0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rd.x));
        float2 do1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rd.y));

        float y[4]  = {yf0.x*scy, yf0.y*scy, yf1.x*scy, yf1.y*scy};
        float z[4]  = {zf0.x*scz, zf0.y*scz, zf1.x*scz, zf1.y*scz};
        float go[4] = {do0.x, do0.y, do1.x, do1.y};

        float sx2 = y[0]*y[0] + y[1]*y[1] + y[2]*y[2] + y[3]*y[3];
        sx2 = warp_sum_32(sx2);
        float rstd = rsqrtf(sx2 * (1.0f / 128.0f) + eps);

        float dyn[4], dz[4];
        float sgwx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float sig = 1.0f / (1.0f + __expf(-z[k]));
            float sil = z[k] * sig;
            float xn  = y[k] * rstd;
            float yn  = xn * wv[k];
            dz[k]  = go[k] * yn * sig * (1.0f + z[k] * (1.0f - sig));
            dyn[k] = go[k] * sil;
            dw_acc[k] += dyn[k] * xn;
            sgwx += dyn[k] * wv[k] * y[k];
        }
        sgwx = warp_sum_32(sgwx);
        float dot = rstd * (sgwx * (1.0f / 128.0f));

        float dy[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dy[k] = (dyn[k] * wv[k] - (y[k] * rstd) * dot) * rstd;
        }
        uint2 ody, odz;
        *reinterpret_cast<__nv_bfloat162*>(&ody.x) = __float22bfloat162_rn(make_float2(dy[0], dy[1]));
        *reinterpret_cast<__nv_bfloat162*>(&ody.y) = __float22bfloat162_rn(make_float2(dy[2], dy[3]));
        *reinterpret_cast<__nv_bfloat162*>(&odz.x) = __float22bfloat162_rn(make_float2(dz[0], dz[1]));
        *reinterpret_cast<__nv_bfloat162*>(&odz.y) = __float22bfloat162_rn(make_float2(dz[2], dz[3]));
        *reinterpret_cast<uint2*>(dY_out + base + (size_t)col) = ody;
        *reinterpret_cast<uint2*>(dZ_out + base + (size_t)col) = odz;
    }

    __shared__ float sm_dw[8][128];
    #pragma unroll
    for (int k = 0; k < 4; ++k) sm_dw[warp][col + k] = dw_acc[k];
    __syncthreads();
    if (tid < 128) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm_dw[w][tid];
        dw_partial[(size_t)blockIdx.x * 128ULL + (size_t)tid] = s;
    }
}

// GDN-5A (v40 Priority 7B): Adaptive BV in {64, 32, 16} + Segmented L2-Resident Reverse Chunk State Backward!
//   - Single-pass for BV=64 (c_start=0, c_len=N_chunks, dS_carry_inout=nullptr).
//   - Segmented C_SEG=16 pass for BV=32/16 (carries 0.5 MiB dS_carry across segments, keeping partials <=56 MiB inside L2!).
template <int BV>
__global__ __launch_bounds__(128, 2) void gdn_chunk_state_bwd_final_kernel(
    const __nv_bfloat16* __restrict__ dY_in,        // [B, S, Hv, 128]
    const __nv_bfloat16* __restrict__ Q_n,          // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ K_n,          // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ W_in,         // [B*Hv, N_chunks, 64, 128]
    const __nv_bfloat16* __restrict__ A_intra_in,   // [B*Hv, N_chunks, 64, 64]
    const uint8_t* __restrict__ S_hist_fp8_in,      // [B*Hv, N_chunks, N_BV, 128, BV]
    const __nv_bfloat16* __restrict__ S_hist_sc_in, // [B*Hv, N_chunks, N_BV, 128]
    const uint8_t* __restrict__ U_c_fp8_in,         // [B*Hv, N_chunks, N_BV, 64, BV]
    const __nv_bfloat16* __restrict__ U_c_sc_in,    // [B*Hv, N_chunks, N_BV, 64]
    const float* __restrict__ exp_G_enter_in,       // [B*Hv, N_chunks, 64]
    const float* __restrict__ tail_decay_in,        // [B*Hv, N_chunks, 64]
    const float* __restrict__ chunk_decay_in,       // [B*Hv, N_chunks]
    int B, int S, int S_pad, int Hk, int Hv, int N_chunks, int c_start, int c_len,
    float* __restrict__ dS_carry_inout,             // [B*Hv, N_BV, 128, BV] or nullptr
    __nv_bfloat16* __restrict__ dU_raw_out,         // [B*Hv, N_chunks, 64, 128]
    __nv_bfloat16* __restrict__ dA_part_out,        // [B*Hv, c_len, N_BV, 64, 64]
    __nv_bfloat16* __restrict__ dW_part_out,        // [B*Hv, c_len, N_BV, 64, 128]
    __nv_bfloat16* __restrict__ dQs_part_out,       // [B*Hv, c_len, N_BV, 64, 128]
    __nv_bfloat16* __restrict__ dKt_part_out,       // [B*Hv, c_len, N_BV, 64, 128]
    float* __restrict__ d_cd_part_out)              // [B*Hv, c_len, N_BV]
{
    constexpr int N_BV     = 128 / BV;
    constexpr int NB_BV    = BV >> 4;
    constexpr int NT_BV    = BV >> 3;
    constexpr int N_C8     = BV >> 3;
    constexpr int ITERS_DY = (64 * N_C8) / 128;
    constexpr size_t SM_S_BYTES = (size_t)(128 * BV * 2);

    const int bv  = (int)blockIdx.x;
    const int bh  = (int)blockIdx.y;
    const int b   = bh / Hv;
    const int hv  = bh - b * Hv;
    const int hk  = hv / (Hv / Hk);
    const int bhk = b * Hk + hk;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int c4   = lane & 3;
    const int m_warp = warp * 16;

    // Dynamic SMEM: sm_S[128,BV] + sm_M[16KB] + sm_U[8KB: holds 64x64 A_intra/K_t too!] + sm_D[64,BV]
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sm_S = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sm_M = reinterpret_cast<__nv_bfloat16*>(smem_raw + SM_S_BYTES);
    __nv_bfloat16* sm_U = reinterpret_cast<__nv_bfloat16*>(smem_raw + SM_S_BYTES + 16384);
    __nv_bfloat16* sm_D = reinterpret_cast<__nv_bfloat16*>(smem_raw + SM_S_BYTES + 24576);
    __shared__ float sm_sc[64];
    __shared__ float sm_red[4];

    float dS_reg[2][NT_BV][4];
    if (dS_carry_inout != nullptr && (c_start + c_len) < N_chunks) {
        const float* cs = dS_carry_inout + ((size_t)bh * (size_t)N_BV + (size_t)bv) * (size_t)(128 * BV);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16 + grp, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < NT_BV; ++nt) {
                const int col = nt * 8 + c4 * 2;
                dS_reg[mt][nt][0] = cs[r0 * BV + col];
                dS_reg[mt][nt][1] = cs[r0 * BV + col + 1];
                dS_reg[mt][nt][2] = cs[r1 * BV + col];
                dS_reg[mt][nt][3] = cs[r1 * BV + col + 1];
            }
        }
    } else {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT_BV; ++nt) {
                dS_reg[mt][nt][0]=0.f; dS_reg[mt][nt][1]=0.f;
                dS_reg[mt][nt][2]=0.f; dS_reg[mt][nt][3]=0.f;
            }
    }

    const size_t dy_row_stride = (size_t)Hv * 128ULL;

    for (int c = c_start + c_len - 1; c >= c_start; --c) {
        const int t0 = c * 64;
        const size_t ch_idx       = (size_t)bh * (size_t)N_chunks + (size_t)c;
        const size_t hist_idx     = ch_idx * (size_t)N_BV + (size_t)bv;
        const size_t seg_part_idx = ((size_t)bh * (size_t)c_len + (size_t)(c - c_start)) * (size_t)N_BV + (size_t)bv;

        // 1. Load dY_c [64, BV] into sm_D (zero-padded for t >= S) and decompress FP8 U_c & S_hist
        #pragma unroll
        for (int it = 0; it < ITERS_DY; ++it) {
            int idx = it * 128 + tid;
            int r   = idx / N_C8;
            int c8  = idx & (N_C8 - 1);
            int tr  = t0 + r;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (tr < S) {
                raw = *reinterpret_cast<const uint4*>(
                    dY_in + ((size_t)b * (size_t)S + (size_t)tr) * dy_row_stride + (size_t)hv * 128ULL + (size_t)(bv * BV + (c8 << 3)));
            }
            *reinterpret_cast<uint4*>(sm_D + swz_bf16_c_final<BV>(r, c8)) = raw;
        }
        load_fp8_bv_to_smem_bf16_final<64, BV>(
            sm_U,
            U_c_fp8_in + hist_idx * (size_t)(64 * BV),
            U_c_sc_in  + hist_idx * 64ULL,
            tid);
        load_fp8_bv_to_smem_bf16_final<128, BV>(
            sm_S,
            S_hist_fp8_in + hist_idx * (size_t)(128 * BV),
            S_hist_sc_in  + hist_idx * 128ULL,
            tid);
        __syncthreads();

        // 2. dA_part = sm_D @ sm_U^T ([64, 64]) -> write dA_part_out
        {
            float acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
            #pragma unroll
            for (int k0 = 0; k0 < BV; k0 += 16) {
                uint32_t a[4];
                ld_a_bf16_final<BV>(a, sm_D, m_warp, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_bt_bf16_final<BV>(ba, bb, sm_U, nb * 16, k0, lane);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
                }
            }
            store_acc_to_gmem_bf16_final<64>(dA_part_out + seg_part_idx * 4096ULL, acc, m_warp, grp, c4, 64);
        }

        // 3. dQ_s_part = sm_D @ sm_S^T ([64, 128]) -> write dQs_part_out
        {
            __nv_bfloat16* dQs_dst = dQs_part_out + seg_part_idx * 8192ULL;
            for (int n_half = 0; n_half < 2; ++n_half) {
                float acc[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
                #pragma unroll
                for (int k0 = 0; k0 < BV; k0 += 16) {
                    uint32_t a[4];
                    ld_a_bf16_final<BV>(a, sm_D, m_warp, k0, lane);
                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        uint32_t ba[2], bb[2];
                        ld_bt_bf16_final<BV>(ba, bb, sm_S, n_half * 64 + nb * 16, k0, lane);
                        mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                        mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
                    }
                }
                const int r0 = m_warp + grp, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col = n_half * 64 + nt * 8 + c4 * 2;
                    *reinterpret_cast<__nv_bfloat162*>(dQs_dst + r0 * 128 + col) = __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
                    *reinterpret_cast<__nv_bfloat162*>(dQs_dst + r1 * 128 + col) = __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
                }
            }
        }

        // 4. d_chunk_decay_part = sum(dS_reg * sm_S) AND stage dS_reg -> sm_M [128, BV] BF16!
        {
            float d_cd = 0.0f;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = warp * 32 + mt * 16 + grp, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < NT_BV; ++nt) {
                    int col = nt * 8 + c4 * 2;
                    float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm_S + swz_bf16_elem_c_final<BV>(r0, col)));
                    float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm_S + swz_bf16_elem_c_final<BV>(r1, col)));
                    d_cd += dS_reg[mt][nt][0] * s0.x + dS_reg[mt][nt][1] * s0.y
                          + dS_reg[mt][nt][2] * s1.x + dS_reg[mt][nt][3] * s1.y;
                    *reinterpret_cast<__nv_bfloat162*>(sm_M + swz_bf16_elem_c_final<BV>(r0, col)) =
                        __float22bfloat162_rn(make_float2(dS_reg[mt][nt][0], dS_reg[mt][nt][1]));
                    *reinterpret_cast<__nv_bfloat162*>(sm_M + swz_bf16_elem_c_final<BV>(r1, col)) =
                        __float22bfloat162_rn(make_float2(dS_reg[mt][nt][2], dS_reg[mt][nt][3]));
                }
            }
            d_cd = warp_sum_32(d_cd);
            if (lane == 0) sm_red[warp] = d_cd;
            __syncthreads();
            if (tid == 0) {
                d_cd_part_out[seg_part_idx] = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
            }
        }
        __syncthreads();

        // 5. dK_t_part = sm_U @ sm_M^T (u_c @ dS_T^T, [64, 128]) -> write dKt_part_out
        {
            __nv_bfloat16* dKt_dst = dKt_part_out + seg_part_idx * 8192ULL;
            for (int n_half = 0; n_half < 2; ++n_half) {
                float acc[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
                #pragma unroll
                for (int k0 = 0; k0 < BV; k0 += 16) {
                    uint32_t a[4];
                    ld_a_bf16_final<BV>(a, sm_U, m_warp, k0, lane);
                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        uint32_t ba[2], bb[2];
                        ld_bt_bf16_final<BV>(ba, bb, sm_M, n_half * 64 + nb * 16, k0, lane);
                        mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                        mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
                    }
                }
                const int r0 = m_warp + grp, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col = n_half * 64 + nt * 8 + c4 * 2;
                    *reinterpret_cast<__nv_bfloat162*>(dKt_dst + r0 * 128 + col) = __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
                    *reinterpret_cast<__nv_bfloat162*>(dKt_dst + r1 * 128 + col) = __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
                }
            }
        }
        __syncthreads();

        // 6. d_u_c = A_intra^T @ sm_D + K_t @ sm_M (reuse 8 KB sm_U for A_intra & 64-col halves of K_t!)
        {
            load_64x64_swz_final(sm_U, A_intra_in + ch_idx * 4096ULL, 64, tid);
            if (tid < 64) sm_sc[tid] = tail_decay_in[ch_idx * 64ULL + (size_t)tid];
            __syncthreads();

            float du[NT_BV][4];
            #pragma unroll
            for (int nt = 0; nt < NT_BV; ++nt) { du[nt][0]=0.f; du[nt][1]=0.f; du[nt][2]=0.f; du[nt][3]=0.f; }

            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4];
                ld_at_bf16_final<64>(a, sm_U, m_warp, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < NB_BV; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<BV>(ba, bb, sm_D, k0, nb * 16, lane);
                    mma_m16n8k16_bf16_final(du[nb * 2 + 0], a, ba);
                    mma_m16n8k16_bf16_final(du[nb * 2 + 1], a, bb);
                }
            }
            __syncthreads();

            const __nv_bfloat16* K_src = K_n + ((size_t)bhk * (size_t)S_pad + (size_t)t0) * 128ULL;
            for (int kh = 0; kh < 2; ++kh) {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int idx = it * 128 + tid;
                    int r   = idx >> 3;
                    int c8  = idx & 7;
                    float sc = sm_sc[r];
                    uint4 raw = *reinterpret_cast<const uint4*>(K_src + (size_t)r * 128ULL + (size_t)(kh * 64 + (c8 << 3)));
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
                    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
                    *reinterpret_cast<__nv_bfloat162*>(&raw.x) = __float22bfloat162_rn(make_float2(f0.x * sc, f0.y * sc));
                    *reinterpret_cast<__nv_bfloat162*>(&raw.y) = __float22bfloat162_rn(make_float2(f1.x * sc, f1.y * sc));
                    *reinterpret_cast<__nv_bfloat162*>(&raw.z) = __float22bfloat162_rn(make_float2(f2.x * sc, f2.y * sc));
                    *reinterpret_cast<__nv_bfloat162*>(&raw.w) = __float22bfloat162_rn(make_float2(f3.x * sc, f3.y * sc));
                    *reinterpret_cast<uint4*>(sm_U + swz_bf16_64_final(r, c8)) = raw;
                }
                __syncthreads();
                #pragma unroll
                for (int k0 = 0; k0 < 64; k0 += 16) {
                    uint32_t a[4];
                    ld_a_bf16_final<64>(a, sm_U, m_warp, k0, lane);
                    #pragma unroll
                    for (int nb = 0; nb < NB_BV; ++nb) {
                        uint32_t ba[2], bb[2];
                        ld_b_bf16_final<BV>(ba, bb, sm_M, kh * 64 + k0, nb * 16, lane);
                        mma_m16n8k16_bf16_final(du[nb * 2 + 0], a, ba);
                        mma_m16n8k16_bf16_final(du[nb * 2 + 1], a, bb);
                    }
                }
                __syncthreads();
            }

            store_acc_to_swz_bf16_final<BV>(sm_U, du, m_warp, grp, c4);
            store_acc_to_gmem_bf16_final<BV>(dU_raw_out + ch_idx * 8192ULL + (size_t)(bv * BV), du, m_warp, grp, c4, 128);
        }
        __syncthreads();

        // 7. dW_part = -sm_U @ sm_S^T (-d_u_c @ S_T^T, [64, 128]) -> write dW_part_out
        {
            __nv_bfloat16* dW_dst = dW_part_out + seg_part_idx * 8192ULL;
            for (int n_half = 0; n_half < 2; ++n_half) {
                float acc[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
                #pragma unroll
                for (int k0 = 0; k0 < BV; k0 += 16) {
                    uint32_t a[4];
                    ld_a_bf16_final<BV>(a, sm_U, m_warp, k0, lane);
                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        uint32_t ba[2], bb[2];
                        ld_bt_bf16_final<BV>(ba, bb, sm_S, n_half * 64 + nb * 16, k0, lane);
                        mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                        mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
                    }
                }
                const int r0 = m_warp + grp, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col = n_half * 64 + nt * 8 + c4 * 2;
                    *reinterpret_cast<__nv_bfloat162*>(dW_dst + r0 * 128 + col) = __float22bfloat162_rn(make_float2(-acc[nt][0], -acc[nt][1]));
                    *reinterpret_cast<__nv_bfloat162*>(dW_dst + r1 * 128 + col) = __float22bfloat162_rn(make_float2(-acc[nt][2], -acc[nt][3]));
                }
            }
        }
        __syncthreads();

        // 8. Update dS_reg for chunk c - 1 (incl. segment boundary c == c_start > 0!)
        if (c > 0) {
            const float cd = chunk_decay_in[ch_idx];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT_BV; ++nt) {
                    dS_reg[mt][nt][0] *= cd; dS_reg[mt][nt][1] *= cd;
                    dS_reg[mt][nt][2] *= cd; dS_reg[mt][nt][3] *= cd;
                }

            if (tid < 64) sm_sc[tid] = exp_G_enter_in[ch_idx * 64ULL + (size_t)tid];
            __syncthreads();
            load_64x128_swz_final(sm_M, Q_n + ((size_t)bhk * (size_t)S_pad + (size_t)t0) * 128ULL, sm_sc, tid);
            __syncthreads();
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a0[4], a1[4];
                ld_at_bf16_final<128>(a0, sm_M, warp * 32,      k0, lane);
                ld_at_bf16_final<128>(a1, sm_M, warp * 32 + 16, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < NB_BV; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<BV>(ba, bb, sm_D, k0, nb * 16, lane);
                    mma_m16n8k16_bf16_final(dS_reg[0][nb * 2 + 0], a0, ba);
                    mma_m16n8k16_bf16_final(dS_reg[0][nb * 2 + 1], a0, bb);
                    mma_m16n8k16_bf16_final(dS_reg[1][nb * 2 + 0], a1, ba);
                    mma_m16n8k16_bf16_final(dS_reg[1][nb * 2 + 1], a1, bb);
                }
            }
            __syncthreads();

            for (int idx = tid; idx < 32 * BV; idx += 128) {
                __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(sm_U + idx * 2);
                float2 f = __bfloat1622float2(v);
                *reinterpret_cast<__nv_bfloat162*>(sm_U + idx * 2) = __float22bfloat162_rn(make_float2(-f.x, -f.y));
            }
            load_64x128_swz_final(sm_M, W_in + ch_idx * 8192ULL, nullptr, tid);
            __syncthreads();
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a0[4], a1[4];
                ld_at_bf16_final<128>(a0, sm_M, warp * 32,      k0, lane);
                ld_at_bf16_final<128>(a1, sm_M, warp * 32 + 16, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < NB_BV; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<BV>(ba, bb, sm_U, k0, nb * 16, lane);
                    mma_m16n8k16_bf16_final(dS_reg[0][nb * 2 + 0], a0, ba);
                    mma_m16n8k16_bf16_final(dS_reg[0][nb * 2 + 1], a0, bb);
                    mma_m16n8k16_bf16_final(dS_reg[1][nb * 2 + 0], a1, ba);
                    mma_m16n8k16_bf16_final(dS_reg[1][nb * 2 + 1], a1, bb);
                }
            }
            __syncthreads();
        }
    }

    if (dS_carry_inout != nullptr && c_start > 0) {
        float* cs = dS_carry_inout + ((size_t)bh * (size_t)N_BV + (size_t)bv) * (size_t)(128 * BV);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16 + grp, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < NT_BV; ++nt) {
                const int col = nt * 8 + c4 * 2;
                cs[r0 * BV + col]     = dS_reg[mt][nt][0];
                cs[r0 * BV + col + 1] = dS_reg[mt][nt][1];
                cs[r1 * BV + col]     = dS_reg[mt][nt][2];
                cs[r1 * BV + col + 1] = dS_reg[mt][nt][3];
            }
        }
    }
}

// Helper: Load sum of N_BV [64, 128] BF16 partial buffers into swizzled SMEM [64, 128]
template <int N_BV>
static __device__ __forceinline__ void load_sumN_64x128_swz_final(
    __nv_bfloat16* sm, const __nv_bfloat16* p_base, int tid)
{
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int idx = it * 128 + tid;
        int r   = idx >> 4;
        int c8  = idx & 15;
        size_t off = (size_t)r * 128ULL + (size_t)(c8 << 3);
        float2 s0 = make_float2(0.f, 0.f), s1 = make_float2(0.f, 0.f);
        float2 s2 = make_float2(0.f, 0.f), s3 = make_float2(0.f, 0.f);
        #pragma unroll
        for (int bv = 0; bv < N_BV; ++bv) {
            uint4 a = *reinterpret_cast<const uint4*>(p_base + (size_t)bv * 8192ULL + off);
            float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.x));
            float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.y));
            float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.z));
            float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.w));
            s0.x += a0.x; s0.y += a0.y; s1.x += a1.x; s1.y += a1.y;
            s2.x += a2.x; s2.y += a2.y; s3.x += a3.x; s3.y += a3.y;
        }
        uint4 o;
        *reinterpret_cast<__nv_bfloat162*>(&o.x) = __float22bfloat162_rn(s0);
        *reinterpret_cast<__nv_bfloat162*>(&o.y) = __float22bfloat162_rn(s1);
        *reinterpret_cast<__nv_bfloat162*>(&o.z) = __float22bfloat162_rn(s2);
        *reinterpret_cast<__nv_bfloat162*>(&o.w) = __float22bfloat162_rn(s3);
        *reinterpret_cast<uint4*>(sm + swz_bf16_128_final(r, c8)) = o;
    }
}

// GDN-5B (v40 Priority 7B): Parallel WY & Segmented Decay Backward (templated N_BV in {2, 4, 8} + segmented range!)
template <int N_BV>
__global__ __launch_bounds__(128, 2) void gdn_wy_bwd_final_kernel(
    const __nv_bfloat16* __restrict__ Q_n,          // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ K_n,          // [B, Hk, S_pad, 128]
    const __nv_bfloat16* __restrict__ V_in,         // [B, Hv, S_pad, 128]
    const __nv_bfloat16* __restrict__ W_in,         // [B*Hv, N_chunks, 64, 128]
    const __nv_bfloat16* __restrict__ U_raw_in,     // [B*Hv, N_chunks, 64, 128]
    const __nv_bfloat16* __restrict__ A_intra_in,   // [B*Hv, N_chunks, 64, 64]
    const __nv_bfloat16* __restrict__ T_bf_in,      // [B*Hv, N_chunks, 64, 64]
    const __nv_bfloat16* __restrict__ ab_raw,       // [B, S, 2*Hv]
    const __nv_bfloat16* __restrict__ A_log,        // [Hv]
    const __nv_bfloat16* __restrict__ dt_bias,      // [Hv]
    const int32_t* __restrict__ doc_ids_opt,        // [B, S]
    const __nv_bfloat16* __restrict__ dU_raw_in,    // [B*Hv, N_chunks, 64, 128]
    const __nv_bfloat16* __restrict__ dA_part_in,   // [B*Hv, c_len, N_BV, 64, 64]
    const __nv_bfloat16* __restrict__ dW_part_in,   // [B*Hv, c_len, N_BV, 64, 128]
    const __nv_bfloat16* __restrict__ dQs_part_in,  // [B*Hv, c_len, N_BV, 64, 128]
    const __nv_bfloat16* __restrict__ dKt_part_in,  // [B*Hv, c_len, N_BV, 64, 128]
    const float* __restrict__ d_cd_part_in,         // [B*Hv, c_len, N_BV]
    int B, int S, int S_pad, int Hk, int Hv, int N_chunks, int c_start, int c_len,
    __nv_bfloat16* __restrict__ dQ_hv_out,          // [B*Hv, S_pad, 128]
    __nv_bfloat16* __restrict__ dK_hv_out,          // [B*Hv, S_pad, 128]
    __nv_bfloat16* __restrict__ dV_out,             // [B*Hv, S_pad, 128]
    __nv_bfloat16* __restrict__ d_ab_out,           // [B, S, 2*Hv]
    float* __restrict__ d_A_log_part,               // [B*Hv, N_chunks]
    float* __restrict__ d_dt_bias_part)             // [B*Hv, N_chunks]
{
    const int c_loc = (int)blockIdx.x;
    const int c     = c_start + c_loc;
    const int bh    = (int)blockIdx.y;
    const int b     = bh / Hv;
    const int hv    = bh - b * Hv;
    const int hk    = hv / (Hv / Hk);
    const int bhk   = b * Hk + hk;
    const int t0    = c * 64;
    const size_t ch_idx     = (size_t)bh * (size_t)N_chunks + (size_t)c;
    const size_t seg_ch_idx = (size_t)bh * (size_t)c_len    + (size_t)c_loc;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int c4   = lane & 3;
    const int m_warp = warp * 16;

    // 40 KB Dynamic SMEM: sm_0 (16 KB) + sm_1 (16 KB) + sm_2 (8 KB) -> 44.1 KB total -> 2 CTAs/SM!
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sm_0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);          // 16 KB [64, 128]
    __nv_bfloat16* sm_1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);  // 16 KB [64, 128] or FP32 [64, 64]
    __nv_bfloat16* sm_2 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);  //  8 KB [64, 64] BF16

    __shared__ float   sm_glog[64];
    __shared__ float   sm_beta[64];
    __shared__ float   sm_araw[64];
    __shared__ float   sm_Gseg[64];
    __shared__ float   sm_expGe[64];
    __shared__ float   sm_td[64];
    __shared__ float   sm_dbeta[64];
    __shared__ float   sm_dG[64];
    __shared__ float   sm_td_dot[64];
    __shared__ float   sm_dglog[64];
    __shared__ int32_t sm_seg[64];
    __shared__ int32_t sm_doc[64];
    __shared__ int32_t sm_ep_ei_es[3]; // [enter_prev, end_i, end_seg]
    __shared__ float   sm_G_end;
    __shared__ float   sm_w2a[2];
    __shared__ float   sm_w2b[2];

    const float a_exp = expf(__bfloat162float(A_log[hv]));
    const float dt_b  = __bfloat162float(dt_bias[hv]);

    // 1. Recompute chunk scalars (prefix add on tid==0, 64-way parallel expf on tid < 64!)
    if (tid < 64) {
        sm_dbeta[tid] = 0.0f;
        sm_dG[tid]    = 0.0f;
        const int t = t0 + tid;
        if (t < S) {
            const size_t ab_off = ((size_t)b * (size_t)S + (size_t)t) * (size_t)(2 * Hv);
            float a_r = __bfloat162float(ab_raw[ab_off + (size_t)hv]);
            float b_r = __bfloat162float(ab_raw[ab_off + (size_t)(Hv + hv)]);
            float x_sp = a_r + dt_b;
            float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            sm_araw[tid] = a_r;
            sm_glog[tid] = -a_exp * sp;
            sm_beta[tid] = __frcp_rn(1.0f + expf(-b_r));
            sm_doc[tid]  = (doc_ids_opt != nullptr) ? doc_ids_opt[(size_t)b * (size_t)S + (size_t)t] : 0;
        } else {
            sm_araw[tid] = 0.0f;
            sm_glog[tid] = 0.0f;
            sm_beta[tid] = 0.0f;
            sm_doc[tid]  = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int32_t doc_prev = (t0 > 0) ? ((doc_ids_opt != nullptr) ? doc_ids_opt[(size_t)b * (size_t)S + (size_t)(t0 - 1)] : 0) : sm_doc[0];
        const bool enter_prev  = (t0 == 0) || (sm_doc[0] == doc_prev && sm_doc[0] != -1);
        const int end_i = min(63, S - 1 - t0);

        int cur_seg = 0;
        sm_seg[0]  = (sm_doc[0] != -1) ? 0 : -1;
        sm_Gseg[0] = (enter_prev && sm_doc[0] != -1) ? sm_glog[0] : 0.0f;
        for (int i = 1; i < 64; ++i) {
            if (sm_doc[i] == -1) {
                sm_seg[i] = -1; sm_Gseg[i] = 0.0f;
            } else if (sm_doc[i] == sm_doc[i - 1]) {
                sm_seg[i] = cur_seg; sm_Gseg[i] = sm_Gseg[i - 1] + sm_glog[i];
            } else {
                cur_seg += 1; sm_seg[i] = cur_seg; sm_Gseg[i] = 0.0f;
            }
        }
        const int end_seg = (end_i >= 0) ? sm_seg[end_i] : -1;
        const float G_end = (end_i >= 0) ? sm_Gseg[end_i] : 0.0f;
        sm_ep_ei_es[0] = enter_prev ? 1 : 0;
        sm_ep_ei_es[1] = end_i;
        sm_ep_ei_es[2] = end_seg;
        sm_G_end = G_end;
        const float cd = (enter_prev && end_seg == 0) ? expf(G_end) : 0.0f;
        if (end_i >= 0) {
            float d_cd = 0.0f;
            #pragma unroll
            for (int bv = 0; bv < N_BV; ++bv) {
                d_cd += d_cd_part_in[seg_ch_idx * (size_t)N_BV + (size_t)bv];
            }
            sm_dG[end_i] += d_cd * cd;
        }
    }
    __syncthreads();

    if (tid < 64) {
        const bool enter_prev = (sm_ep_ei_es[0] != 0);
        const int  end_i      = sm_ep_ei_es[1];
        const int  end_seg    = sm_ep_ei_es[2];
        const float G_end     = sm_G_end;
        const int   si        = sm_seg[tid];
        const float gi        = sm_Gseg[tid];
        sm_expGe[tid] = (enter_prev && si == 0) ? expf(gi) : 0.0f;
        sm_td[tid]    = (tid <= end_i && end_seg >= 0 && si == end_seg) ? expf(fminf(G_end - gi, 0.0f)) : 0.0f;
    }

    const __nv_bfloat16* K_src = K_n + ((size_t)bhk * (size_t)S_pad + (size_t)t0) * 128ULL;
    const __nv_bfloat16* Q_src = Q_n + ((size_t)bhk * (size_t)S_pad + (size_t)t0) * 128ULL;
    const __nv_bfloat16* V_src = V_in + ((size_t)bh * (size_t)S_pad + (size_t)t0) * 128ULL;
    __nv_bfloat16* dQ_dst = dQ_hv_out + ((size_t)bh * (size_t)S_pad + (size_t)t0) * 128ULL;
    __nv_bfloat16* dK_dst = dK_hv_out + ((size_t)bh * (size_t)S_pad + (size_t)t0) * 128ULL;
    __nv_bfloat16* dV_dst = dV_out    + ((size_t)bh * (size_t)S_pad + (size_t)t0) * 128ULL;

    // 2 & 3a. Load T_bf -> sm_2 (8 KB) AND dU_raw -> sm_1 (16 KB) directly (0 KK/T^-1 recompute!)
    __nv_bfloat16* sm_T_bf = sm_2;
    load_64x64_swz_final(sm_T_bf, T_bf_in + ch_idx * 4096ULL, 64, tid);
    load_64x128_swz_final(sm_1, dU_raw_in + ch_idx * 8192ULL, nullptr, tid);
    __syncthreads();

    // 3. Compute d_rhs_u = T^T @ dU_raw into sm_0 [64, 128] -> emit dV = beta * d_rhs_u & d_beta += dot(d_rhs_u, V)
    //    AND accumulate dM_raw = -d_rhs_u @ U_raw^T into register dM_acc[8][4]!
    float dM_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) { dM_acc[nt][0]=0.f; dM_acc[nt][1]=0.f; dM_acc[nt][2]=0.f; dM_acc[nt][3]=0.f; }

    for (int n_half = 0; n_half < 2; ++n_half) {
        float acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            uint32_t a[4];
            ld_at_bf16_final<64>(a, sm_T_bf, m_warp, k0, lane);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t ba[2], bb[2];
                ld_b_bf16_final<128>(ba, bb, sm_1, k0, n_half * 64 + nb * 16, lane);
                mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
            }
        }
        const int r0 = m_warp + grp, r1 = r0 + 8;
        const float b0 = sm_beta[r0], b1 = sm_beta[r1];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int col = n_half * 64 + nt * 8 + c4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(sm_0 + swz_bf16_elem_128_final(r0, col)) =
                __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
            *reinterpret_cast<__nv_bfloat162*>(sm_0 + swz_bf16_elem_128_final(r1, col)) =
                __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
            *reinterpret_cast<__nv_bfloat162*>(dV_dst + (size_t)r0 * 128ULL + col) =
                __float22bfloat162_rn(make_float2(acc[nt][0] * b0, acc[nt][1] * b0));
            *reinterpret_cast<__nv_bfloat162*>(dV_dst + (size_t)r1 * 128ULL + col) =
                __float22bfloat162_rn(make_float2(acc[nt][2] * b1, acc[nt][3] * b1));
        }
    }
    __syncthreads();

    // 3b. Coalesced 16-lanes-per-row uint4 d_beta[r] += dot(d_rhs_u[r], V[r])!
    {
        const int r_loc = tid >> 4; // 0..7
        const int c8    = tid & 15; // 0..15 (16 contiguous uint4 = full 256 B row!)
        const int col   = c8 << 3;
        #pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            const int r = it * 8 + r_loc;
            uint4 u_dru = *reinterpret_cast<const uint4*>(sm_0 + swz_bf16_128_final(r, c8));
            uint4 u_v   = *reinterpret_cast<const uint4*>(V_src + (size_t)r * 128ULL + (size_t)col);
            float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dru.x));
            float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dru.y));
            float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dru.z));
            float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dru.w));
            float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_v.x));
            float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_v.y));
            float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_v.z));
            float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_v.w));
            float dot = a0.x*b0.x + a0.y*b0.y + a1.x*b1.x + a1.y*b1.y
                      + a2.x*b2.x + a2.y*b2.y + a3.x*b3.x + a3.y*b3.y;
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (c8 == 0) sm_dbeta[r] += dot;
        }
    }

    // 3c. Load U_raw -> sm_1 [64, 128]; accumulate dM_acc += d_rhs_u @ U_raw^T
    load_64x128_swz_final(sm_1, U_raw_in + ch_idx * 8192ULL, nullptr, tid);
    __syncthreads();
    #pragma unroll
    for (int k0 = 0; k0 < 128; k0 += 16) {
        uint32_t a[4];
        ld_a_bf16_final<128>(a, sm_0, m_warp, k0, lane);
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            uint32_t ba[2], bb[2];
            ld_bt_bf16_final<128>(ba, bb, sm_1, nb * 16, k0, lane);
            mma_m16n8k16_bf16_final(dM_acc[nb * 2 + 0], a, ba);
            mma_m16n8k16_bf16_final(dM_acc[nb * 2 + 1], a, bb);
        }
    }
    __syncthreads();

    // 4. Compute d_rhs_w = T^T @ sum_bv(dW_part[bv]) into sm_0 [64, 128]
    load_sumN_64x128_swz_final<N_BV>(
        sm_1,
        dW_part_in + (seg_ch_idx * (size_t)N_BV) * 8192ULL,
        tid);
    __syncthreads();
    for (int n_half = 0; n_half < 2; ++n_half) {
        float acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            uint32_t a[4];
            ld_at_bf16_final<64>(a, sm_T_bf, m_warp, k0, lane);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t ba[2], bb[2];
                ld_b_bf16_final<128>(ba, bb, sm_1, k0, n_half * 64 + nb * 16, lane);
                mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
            }
        }
        const int r0 = m_warp + grp, r1 = r0 + 8;
        const float sc0 = sm_beta[r0] * sm_expGe[r0], sc1 = sm_beta[r1] * sm_expGe[r1];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int col = n_half * 64 + nt * 8 + c4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(sm_0 + swz_bf16_elem_128_final(r0, col)) =
                __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
            *reinterpret_cast<__nv_bfloat162*>(sm_0 + swz_bf16_elem_128_final(r1, col)) =
                __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
            *reinterpret_cast<__nv_bfloat162*>(dK_dst + (size_t)r0 * 128ULL + col) =
                __float22bfloat162_rn(make_float2(acc[nt][0] * sc0, acc[nt][1] * sc0));
            *reinterpret_cast<__nv_bfloat162*>(dK_dst + (size_t)r1 * 128ULL + col) =
                __float22bfloat162_rn(make_float2(acc[nt][2] * sc1, acc[nt][3] * sc1));
        }
    }
    __syncthreads();

    // 4b. Coalesced 16-lanes-per-row uint4 d_beta[r] += expGe * dot(d_rhs_w, K), dG[r] += beta*expGe*dot!
    {
        const int r_loc = tid >> 4;
        const int c8    = tid & 15;
        const int col   = c8 << 3;
        #pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            const int r = it * 8 + r_loc;
            uint4 u_drw = *reinterpret_cast<const uint4*>(sm_0 + swz_bf16_128_final(r, c8));
            uint4 u_k   = *reinterpret_cast<const uint4*>(K_src + (size_t)r * 128ULL + (size_t)col);
            float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_drw.x));
            float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_drw.y));
            float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_drw.z));
            float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_drw.w));
            float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_k.x));
            float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_k.y));
            float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_k.z));
            float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_k.w));
            float dot = a0.x*b0.x + a0.y*b0.y + a1.x*b1.x + a1.y*b1.y
                      + a2.x*b2.x + a2.y*b2.y + a3.x*b3.x + a3.y*b3.y;
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (c8 == 0) {
                const float ege = sm_expGe[r];
                sm_dbeta[r] += ege * dot;
                sm_dG[r]    += (sm_beta[r] * ege) * dot;
            }
        }
    }

    // 4c. Load W -> sm_1 [64, 128]; dM_acc += d_rhs_w @ W^T (now dM_raw = -dM_acc!)
    load_64x128_swz_final(sm_1, W_in + ch_idx * 8192ULL, nullptr, tid);
    __syncthreads();
    #pragma unroll
    for (int k0 = 0; k0 < 128; k0 += 16) {
        uint32_t a[4];
        ld_a_bf16_final<128>(a, sm_0, m_warp, k0, lane);
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            uint32_t ba[2], bb[2];
            ld_bt_bf16_final<128>(ba, bb, sm_1, nb * 16, k0, lane);
            mma_m16n8k16_bf16_final(dM_acc[nb * 2 + 0], a, ba);
            mma_m16n8k16_bf16_final(dM_acc[nb * 2 + 1], a, bb);
        }
    }
    __syncthreads();

    // 5. Compute KK = K @ K^T ONCE -> pack strictly-lower dKK (lower tri) & dGm^T (upper tri)
    //    into SINGLE 16 KB FP32 sm_1! (sm_T_bf in sm_2 is now dead -> sm_2 holds 8 KB sm_sym!)
    load_64x128_swz_final(sm_0, K_src, nullptr, tid);
    __syncthreads();
    {
        float kk[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { kk[nt][0]=0.f; kk[nt][1]=0.f; kk[nt][2]=0.f; kk[nt][3]=0.f; }
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            ld_a_bf16_final<128>(a, sm_0, m_warp, k0, lane);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t ba[2], bb[2];
                ld_bt_bf16_final<128>(ba, bb, sm_0, nb * 16, k0, lane);
                mma_m16n8k16_bf16_final(kk[nb * 2 + 0], a, ba);
                mma_m16n8k16_bf16_final(kk[nb * 2 + 1], a, bb);
            }
        }
        float* sm_pack = reinterpret_cast<float*>(sm_1);
        const int r0 = m_warp + grp, r1 = r0 + 8;
        const int s_r0 = sm_seg[r0], s_r1 = sm_seg[r1];
        const float g_r0 = sm_Gseg[r0], g_r1 = sm_Gseg[r1];
        const float b_r0 = sm_beta[r0], b_r1 = sm_beta[r1];
        float db0 = 0.f, db1 = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = nt * 8 + c4 * 2, c1 = c0 + 1;
            int s_c0 = sm_seg[c0], s_c1 = sm_seg[c1];
            float g_c0 = sm_Gseg[c0], g_c1 = sm_Gseg[c1];
            // (r0, c0)
            if (c0 < r0) {
                float dec0 = (s_r0 >= 0 && s_r0 == s_c0) ? expf(fminf(g_r0 - g_c0, 0.0f)) : 0.f;
                float w0   = (-dM_acc[nt][0]) * dec0;
                db0 += w0 * kk[nt][0];
                sm_pack[r0 * 64 + c0] = b_r0 * w0;
                sm_pack[c0 * 64 + r0] = b_r0 * w0 * kk[nt][0];
            } else if (c0 == r0) {
                sm_pack[r0 * 64 + r0] = 0.0f;
            }
            // (r0, c1)
            if (c1 < r0) {
                float dec1 = (s_r0 >= 0 && s_r0 == s_c1) ? expf(fminf(g_r0 - g_c1, 0.0f)) : 0.f;
                float w1   = (-dM_acc[nt][1]) * dec1;
                db0 += w1 * kk[nt][1];
                sm_pack[r0 * 64 + c1] = b_r0 * w1;
                sm_pack[c1 * 64 + r0] = b_r0 * w1 * kk[nt][1];
            } else if (c1 == r0) {
                sm_pack[r0 * 64 + r0] = 0.0f;
            }
            // (r1, c0)
            if (c0 < r1) {
                float dec2 = (s_r1 >= 0 && s_r1 == s_c0) ? expf(fminf(g_r1 - g_c0, 0.0f)) : 0.f;
                float w2   = (-dM_acc[nt][2]) * dec2;
                db1 += w2 * kk[nt][2];
                sm_pack[r1 * 64 + c0] = b_r1 * w2;
                sm_pack[c0 * 64 + r1] = b_r1 * w2 * kk[nt][2];
            } else if (c0 == r1) {
                sm_pack[r1 * 64 + r1] = 0.0f;
            }
            // (r1, c1)
            if (c1 < r1) {
                float dec3 = (s_r1 >= 0 && s_r1 == s_c1) ? expf(fminf(g_r1 - g_c1, 0.0f)) : 0.f;
                float w3   = (-dM_acc[nt][3]) * dec3;
                db1 += w3 * kk[nt][3];
                sm_pack[r1 * 64 + c1] = b_r1 * w3;
                sm_pack[c1 * 64 + r1] = b_r1 * w3 * kk[nt][3];
            } else if (c1 == r1) {
                sm_pack[r1 * 64 + r1] = 0.0f;
            }
        }
        db0 += __shfl_xor_sync(0xFFFFFFFFu, db0, 1); db0 += __shfl_xor_sync(0xFFFFFFFFu, db0, 2);
        db1 += __shfl_xor_sync(0xFFFFFFFFu, db1, 1); db1 += __shfl_xor_sync(0xFFFFFFFFu, db1, 2);
        if (c4 == 0) { sm_dbeta[r0] += db0; sm_dbeta[r1] += db1; }
        __syncthreads();

        // All 128 threads: dG[i] += sum_{j<i} dGm(i,j) - sum_{k>i} dGm(k,i) using packed upper tri dGm(r,c)=sm_pack[c*64+r]!
        {
            const int i = tid >> 1;
            const int is_col = tid & 1;
            float s = 0.0f;
            if (is_col == 0) {
                for (int j = 0; j < i; ++j) s += sm_pack[j * 64 + i];
            } else {
                for (int k = i + 1; k < 64; ++k) s -= sm_pack[i * 64 + k];
            }
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (is_col == 0) sm_dG[i] += s;
        }
        __syncthreads();

        // Symmetrize strictly-lower dKK into 8 KB swizzled BF16 [64, 64] at sm_2, then dK_dst += sm_sym @ K (sm_0)!
        __nv_bfloat16* sm_sym = sm_2;
        for (int idx = tid; idx < 2048; idx += 128) {
            int r = idx >> 5, col = (idx & 31) * 2;
            float v0 = (r > col)     ? sm_pack[r * 64 + col]     : ((r < col)     ? sm_pack[col * 64 + r]     : 0.0f);
            float v1 = (r > col + 1) ? sm_pack[r * 64 + col + 1] : ((r < col + 1) ? sm_pack[(col + 1) * 64 + r] : 0.0f);
            *reinterpret_cast<__nv_bfloat162*>(sm_sym + swz_bf16_elem_64_final(r, col)) = __float22bfloat162_rn(make_float2(v0, v1));
        }
        __syncthreads();

        for (int n_half = 0; n_half < 2; ++n_half) {
            float acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4];
                ld_a_bf16_final<64>(a, sm_sym, m_warp, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<128>(ba, bb, sm_0, k0, n_half * 64 + nb * 16, lane);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col = n_half * 64 + nt * 8 + c4 * 2;
                float2 o0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dK_dst + (size_t)r0 * 128ULL + col));
                float2 o1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dK_dst + (size_t)r1 * 128ULL + col));
                *reinterpret_cast<__nv_bfloat162*>(dK_dst + (size_t)r0 * 128ULL + col) =
                    __float22bfloat162_rn(make_float2(o0.x + acc[nt][0], o0.y + acc[nt][1]));
                *reinterpret_cast<__nv_bfloat162*>(dK_dst + (size_t)r1 * 128ULL + col) =
                    __float22bfloat162_rn(make_float2(o1.x + acc[nt][2], o1.y + acc[nt][3]));
            }
        }
    }
    __syncthreads();

    // 6. From A_intra = decay_incl * QK: dQK = sum_bv(dA_part[bv]) * decay_incl; dG from dA * A_intra; dQ += dQK @ K; dK += dQK^T @ Q
    {
        const __nv_bfloat16* dA_base = dA_part_in + (seg_ch_idx * (size_t)N_BV) * 4096ULL;
        const __nv_bfloat16* A_i = A_intra_in + ch_idx * 4096ULL;
        float* sm_dGa = reinterpret_cast<float*>(sm_1);
        __nv_bfloat16* sm_dQK = sm_2; // 8 KB swizzled BF16 [64, 64]

        for (int idx = tid; idx < 2048; idx += 128) {
            int r = idx >> 5, c0 = (idx & 31) * 2, c1 = c0 + 1;
            float da0 = 0.0f, da1 = 0.0f;
            #pragma unroll
            for (int bv = 0; bv < N_BV; ++bv) {
                float2 ab = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dA_base + (size_t)bv * 4096ULL + r * 64 + c0));
                da0 += ab.x; da1 += ab.y;
            }
            float2 ai = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(A_i + r * 64 + c0));
            int sr = sm_seg[r];
            float gr = sm_Gseg[r];
            float dec0 = (c0 <= r && sr >= 0 && sr == sm_seg[c0]) ? expf(fminf(gr - sm_Gseg[c0], 0.0f)) : 0.f;
            float dec1 = (c1 <= r && sr >= 0 && sr == sm_seg[c1]) ? expf(fminf(gr - sm_Gseg[c1], 0.0f)) : 0.f;
            sm_dGa[r * 64 + c0] = (c0 < r && sr >= 0 && sr == sm_seg[c0]) ? (da0 * ai.x) : 0.f;
            sm_dGa[r * 64 + c1] = (c1 < r && sr >= 0 && sr == sm_seg[c1]) ? (da1 * ai.y) : 0.f;
            *reinterpret_cast<__nv_bfloat162*>(sm_dQK + swz_bf16_elem_64_final(r, c0)) =
                __float22bfloat162_rn(make_float2(da0 * dec0, da1 * dec1));
        }
        __syncthreads();

        // All 128 threads parallel row_s - col_s reduction!
        {
            const int i = tid >> 1;
            const int is_col = tid & 1;
            float s = 0.0f;
            if (is_col == 0) {
                for (int j = 0; j < i; ++j) s += sm_dGa[i * 64 + j];
            } else {
                for (int k = i + 1; k < 64; ++k) s -= sm_dGa[k * 64 + i];
            }
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (is_col == 0) sm_dG[i] += s;
        }
        __syncthreads();

        // dQ_dst = dQK @ K (sm_0 still holds K!)
        for (int n_half = 0; n_half < 2; ++n_half) {
            float acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4];
                ld_a_bf16_final<64>(a, sm_dQK, m_warp, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<128>(ba, bb, sm_0, k0, n_half * 64 + nb * 16, lane);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
                }
            }
            const int r0 = m_warp + grp, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col = n_half * 64 + nt * 8 + c4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(dQ_dst + (size_t)r0 * 128ULL + col) =
                    __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
                *reinterpret_cast<__nv_bfloat162*>(dQ_dst + (size_t)r1 * 128ULL + col) =
                    __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
            }
        }
        __syncthreads();

        // Load Q -> sm_0; dK_dst += dQK^T @ Q
        load_64x128_swz_final(sm_0, Q_src, nullptr, tid);
        __syncthreads();
        for (int n_half = 0; n_half < 2; ++n_half) {
            float acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { acc[nt][0]=0.f; acc[nt][1]=0.f; acc[nt][2]=0.f; acc[nt][3]=0.f; }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4];
                ld_at_bf16_final<64>(a, sm_dQK, m_warp, k0, lane);
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t ba[2], bb[2];
                    ld_b_bf16_final<128>(ba, bb, sm_0, k0, n_half * 64 + nb * 16, lane);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 0], a, ba);
                    mma_m16n8k16_bf16_final(acc[nb * 2 + 1], a, bb);
                }
            }
            const int r0 = m_warp + grp, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col = n_half * 64 + nt * 8 + c4 * 2;
                float2 o0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dK_dst + (size_t)r0 * 128ULL + col));
                float2 o1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dK_dst + (size_t)r1 * 128ULL + col));
                *reinterpret_cast<__nv_bfloat162*>(dK_dst + (size_t)r0 * 128ULL + col) =
                    __float22bfloat162_rn(make_float2(o0.x + acc[nt][0], o0.y + acc[nt][1]));
                *reinterpret_cast<__nv_bfloat162*>(dK_dst + (size_t)r1 * 128ULL + col) =
                    __float22bfloat162_rn(make_float2(o1.x + acc[nt][2], o1.y + acc[nt][3]));
            }
        }
    }
    __syncthreads();

    // 7. Coalesced 16-lanes-per-row uint4 Q_s and K_t contributions to dQ_dst, dK_dst, and sm_dG!
    {
        const __nv_bfloat16* dQs_base = dQs_part_in + (seg_ch_idx * (size_t)N_BV) * 8192ULL;
        const __nv_bfloat16* dKt_base = dKt_part_in + (seg_ch_idx * (size_t)N_BV) * 8192ULL;
        const int r_loc = tid >> 4;
        const int c8    = tid & 15;
        const int col   = c8 << 3;
        #pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            const int r = it * 8 + r_loc;
            const float ege = sm_expGe[r];
            const size_t off = (size_t)r * 128ULL + (size_t)col;

            float2 s0 = make_float2(0.f, 0.f), s1 = make_float2(0.f, 0.f);
            float2 s2 = make_float2(0.f, 0.f), s3 = make_float2(0.f, 0.f);
            #pragma unroll
            for (int bv = 0; bv < N_BV; ++bv) {
                uint4 u_q = *reinterpret_cast<const uint4*>(dQs_base + (size_t)bv * 8192ULL + off);
                float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_q.x));
                float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_q.y));
                float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_q.z));
                float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_q.w));
                s0.x += q0.x; s0.y += q0.y; s1.x += q1.x; s1.y += q1.y;
                s2.x += q2.x; s2.y += q2.y; s3.x += q3.x; s3.y += q3.y;
            }
            uint4 u_qf  = *reinterpret_cast<const uint4*>(Q_src + off);
            uint4 u_dqc = *reinterpret_cast<const uint4*>(dQ_dst + off);
            float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_qf.x));
            float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_qf.y));
            float2 qf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_qf.z));
            float2 qf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_qf.w));
            float2 dc0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dqc.x));
            float2 dc1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dqc.y));
            float2 dc2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dqc.z));
            float2 dc3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dqc.w));

            float dq_dot = s0.x*qf0.x + s0.y*qf0.y + s1.x*qf1.x + s1.y*qf1.y
                         + s2.x*qf2.x + s2.y*qf2.y + s3.x*qf3.x + s3.y*qf3.y;
            uint4 o_dq;
            *reinterpret_cast<__nv_bfloat162*>(&o_dq.x) = __float22bfloat162_rn(make_float2(dc0.x + ege*s0.x, dc0.y + ege*s0.y));
            *reinterpret_cast<__nv_bfloat162*>(&o_dq.y) = __float22bfloat162_rn(make_float2(dc1.x + ege*s1.x, dc1.y + ege*s1.y));
            *reinterpret_cast<__nv_bfloat162*>(&o_dq.z) = __float22bfloat162_rn(make_float2(dc2.x + ege*s2.x, dc2.y + ege*s2.y));
            *reinterpret_cast<__nv_bfloat162*>(&o_dq.w) = __float22bfloat162_rn(make_float2(dc3.x + ege*s3.x, dc3.y + ege*s3.y));
            *reinterpret_cast<uint4*>(dQ_dst + off) = o_dq;

            dq_dot += __shfl_xor_sync(0xFFFFFFFFu, dq_dot, 8);
            dq_dot += __shfl_xor_sync(0xFFFFFFFFu, dq_dot, 4);
            dq_dot += __shfl_xor_sync(0xFFFFFFFFu, dq_dot, 2);
            dq_dot += __shfl_xor_sync(0xFFFFFFFFu, dq_dot, 1);
            if (c8 == 0) sm_dG[r] += ege * dq_dot;
        }
        #pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            const int r = it * 8 + r_loc;
            const float td = sm_td[r];
            const size_t off = (size_t)r * 128ULL + (size_t)col;

            float2 t0_ = make_float2(0.f, 0.f), t1_ = make_float2(0.f, 0.f);
            float2 t2_ = make_float2(0.f, 0.f), t3_ = make_float2(0.f, 0.f);
            #pragma unroll
            for (int bv = 0; bv < N_BV; ++bv) {
                uint4 u_k = *reinterpret_cast<const uint4*>(dKt_base + (size_t)bv * 8192ULL + off);
                float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_k.x));
                float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_k.y));
                float2 k2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_k.z));
                float2 k3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_k.w));
                t0_.x += k0.x; t0_.y += k0.y; t1_.x += k1.x; t1_.y += k1.y;
                t2_.x += k2.x; t2_.y += k2.y; t3_.x += k3.x; t3_.y += k3.y;
            }
            uint4 u_kf  = *reinterpret_cast<const uint4*>(K_src + off);
            uint4 u_dkc = *reinterpret_cast<const uint4*>(dK_dst + off);
            float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_kf.x));
            float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_kf.y));
            float2 kf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_kf.z));
            float2 kf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_kf.w));
            float2 kc0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dkc.x));
            float2 kc1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dkc.y));
            float2 kc2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dkc.z));
            float2 kc3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_dkc.w));

            float dk_dot = t0_.x*kf0.x + t0_.y*kf0.y + t1_.x*kf1.x + t1_.y*kf1.y
                         + t2_.x*kf2.x + t2_.y*kf2.y + t3_.x*kf3.x + t3_.y*kf3.y;
            uint4 o_dk;
            *reinterpret_cast<__nv_bfloat162*>(&o_dk.x) = __float22bfloat162_rn(make_float2(kc0.x + td*t0_.x, kc0.y + td*t0_.y));
            *reinterpret_cast<__nv_bfloat162*>(&o_dk.y) = __float22bfloat162_rn(make_float2(kc1.x + td*t1_.x, kc1.y + td*t1_.y));
            *reinterpret_cast<__nv_bfloat162*>(&o_dk.z) = __float22bfloat162_rn(make_float2(kc2.x + td*t2_.x, kc2.y + td*t2_.y));
            *reinterpret_cast<__nv_bfloat162*>(&o_dk.w) = __float22bfloat162_rn(make_float2(kc3.x + td*t3_.x, kc3.y + td*t3_.y));
            *reinterpret_cast<uint4*>(dK_dst + off) = o_dk;

            dk_dot += __shfl_xor_sync(0xFFFFFFFFu, dk_dot, 8);
            dk_dot += __shfl_xor_sync(0xFFFFFFFFu, dk_dot, 4);
            dk_dot += __shfl_xor_sync(0xFFFFFFFFu, dk_dot, 2);
            dk_dot += __shfl_xor_sync(0xFFFFFFFFu, dk_dot, 1);
            if (c8 == 0) sm_td_dot[r] = td * dk_dot;
        }
        __syncthreads();
        if (tid < 64) {
            float tv = sm_td_dot[tid];
            sm_dG[tid] -= tv;
            float ws = warp_sum_32(tv);
            if (lane == 0) sm_w2a[warp] = ws;
        }
        __syncthreads();
        if (tid == 0) {
            const int end_i = sm_ep_ei_es[1];
            if (end_i >= 0) sm_dG[end_i] += (sm_w2a[0] + sm_w2a[1]);
        }
    }
    __syncthreads();

    // 8. Exact Reverse Segmented Cumsum sm_dG -> sm_dglog (tid==0, 0 expf!) + 64-way parallel expf & d_ab_out!
    if (tid == 0) {
        const bool enter_prev = (sm_ep_ei_es[0] != 0);
        float acc = 0.0f;
        for (int i = 63; i >= 0; --i) {
            float dg_log_i = 0.0f;
            if (sm_seg[i] < 0) {
                acc = 0.0f;
            } else {
                acc += sm_dG[i];
                bool cont = (i == 0) ? enter_prev : (sm_seg[i] == sm_seg[i - 1]);
                if (cont) {
                    dg_log_i = acc;
                } else {
                    dg_log_i = 0.0f;
                    acc = 0.0f;
                }
            }
            sm_dglog[i] = dg_log_i;
        }
    }
    __syncthreads();

    if (tid < 64) {
        float dA_v = 0.0f, ddt_v = 0.0f;
        const int t = t0 + tid;
        if (t < S) {
            const float dg_log_i = sm_dglog[tid];
            const float b_i      = sm_beta[tid];
            const float db_r     = sm_dbeta[tid] * b_i * (1.0f - b_i);
            const float x_sp     = sm_araw[tid] + dt_b;
            const float sig_s    = __frcp_rn(1.0f + expf(-x_sp));
            const float da_r     = (dg_log_i * (-a_exp)) * sig_s;
            dA_v  = dg_log_i * sm_glog[tid];
            ddt_v = da_r;
            const size_t ab_off = ((size_t)b * (size_t)S + (size_t)t) * (size_t)(2 * Hv);
            d_ab_out[ab_off + (size_t)hv]        = __float2bfloat16_rn(da_r);
            d_ab_out[ab_off + (size_t)(Hv + hv)] = __float2bfloat16_rn(db_r);
        }
        dA_v  = warp_sum_32(dA_v);
        ddt_v = warp_sum_32(ddt_v);
        if (lane == 0) {
            sm_w2a[warp] = dA_v;
            sm_w2b[warp] = ddt_v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        d_A_log_part[ch_idx]   = sm_w2a[0] + sm_w2a[1];
        d_dt_bias_part[ch_idx] = sm_w2b[0] + sm_w2b[1];
    }
}

// Deterministic 0-atomic reduction helpers for GDN backward:
// (a) Sum dQ_hv, dK_hv over n_rep = Hv / Hk -> dQ_n, dK_n [B, Hk, S_pad, 128]
__global__ __launch_bounds__(256, 4) void gdn_reduce_gk_heads_final_kernel(
    const __nv_bfloat16* __restrict__ dQ_hv,
    const __nv_bfloat16* __restrict__ dK_hv,
    __nv_bfloat16* __restrict__ dQ_hk,
    __nv_bfloat16* __restrict__ dK_hk,
    int B, int Hk, int n_rep, int S_pad)
{
    const int64_t total_vec = (int64_t)B * (int64_t)Hk * (int64_t)S_pad * 64LL; // 64 bf16x2 per 128-elem row
    const int64_t row_elems = (int64_t)S_pad * 64LL;
    for (int64_t idx = (int64_t)blockIdx.x * 256LL + (int64_t)threadIdx.x; idx < total_vec; idx += (int64_t)gridDim.x * 256LL) {
        const int64_t bhk = idx / row_elems;
        const int64_t rem = idx - bhk * row_elems;
        const int b  = (int)(bhk / (int64_t)Hk);
        const int hk = (int)(bhk - (int64_t)b * (int64_t)Hk);
        float qx = 0.f, qy = 0.f, kx = 0.f, ky = 0.f;
        for (int r = 0; r < n_rep; ++r) {
            int64_t bhv = (int64_t)b * (int64_t)(Hk * n_rep) + (int64_t)(hk * n_rep + r);
            int64_t src_i = bhv * row_elems + rem;
            float2 q2 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(dQ_hv)[src_i]);
            float2 k2 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(dK_hv)[src_i]);
            qx += q2.x; qy += q2.y; kx += k2.x; ky += k2.y;
        }
        reinterpret_cast<__nv_bfloat162*>(dQ_hk)[idx] = __float22bfloat162_rn(make_float2(qx, qy));
        reinterpret_cast<__nv_bfloat162*>(dK_hk)[idx] = __float22bfloat162_rn(make_float2(kx, ky));
    }
}

// (b) Deterministic reduction of d_A_log_part[B, Hv, N_chunks] and d_dt_bias_part[B, Hv, N_chunks] -> [Hv]
__global__ __launch_bounds__(256, 4) void gdn_reduce_ab_params_final_kernel(
    const float* __restrict__ dA_part,
    const float* __restrict__ ddt_part,
    __nv_bfloat16* __restrict__ dA_out,
    __nv_bfloat16* __restrict__ ddt_out,
    int B, int Hv, int N_chunks)
{
    const int hv = (int)blockIdx.x;
    if (hv >= Hv) return;
    const int tid = (int)threadIdx.x;
    const int tot = B * N_chunks;
    float sA = 0.f, sdt = 0.f;
    for (int i = tid; i < tot; i += 256) {
        int b = i / N_chunks, c = i - b * N_chunks;
        size_t off = ((size_t)b * (size_t)Hv + (size_t)hv) * (size_t)N_chunks + (size_t)c;
        sA  += dA_part[off];
        sdt += ddt_part[off];
    }
    sA = warp_sum_32(sA); sdt = warp_sum_32(sdt);
    __shared__ float smA[8], smdt[8];
    if ((tid & 31) == 0) { smA[tid >> 5] = sA; smdt[tid >> 5] = sdt; }
    __syncthreads();
    if (tid == 0) {
        float tA = 0.f, tdt = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tA += smA[w]; tdt += smdt[w]; }
        dA_out[hv]  = __float2bfloat16_rn(tA);
        ddt_out[hv] = __float2bfloat16_rn(tdt);
    }
}

// (c) Deterministic reduction of dw_part[B, C_tot, 4] -> d_conv_w[C_tot, 4]
__global__ __launch_bounds__(256, 4) void gdn_reduce_conv_dw_final_kernel(
    const float* __restrict__ dw_part,
    __nv_bfloat16* __restrict__ dw_out,
    int B, int C_tot)
{
    const int64_t total = (int64_t)C_tot * 4LL;
    for (int64_t idx = (int64_t)blockIdx.x * 256LL + (int64_t)threadIdx.x; idx < total; idx += (int64_t)gridDim.x * 256LL) {
        float s = 0.0f;
        for (int b = 0; b < B; ++b) {
            s += dw_part[(size_t)b * (size_t)total + (size_t)idx];
        }
        dw_out[idx] = __float2bfloat16_rn(s);
    }
}
