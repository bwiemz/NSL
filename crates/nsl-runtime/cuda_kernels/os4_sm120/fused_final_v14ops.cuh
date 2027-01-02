#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v16 Core Kernels
//   Single-Layout Native Zero-Spill sm_120a FP8 FlashAttention-2 (D=64 & D=128) + Interleaved RoPE
//   - ZERO duplicate transpose storage (no Q_T, K_T, V_T, dO_T!) -> 166 MiB saved attn VRAM on 231M (< 168 MiB unfused!)
//   - On-the-fly SMEM transpose via Blackwell `ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8` (LDSM.8.MT1616.2)
//   - Exact INTERLEAVED RoPE (2i, 2i+1) matching golden_bf16.py:apply_rope (forward & fused backward epilogue!)
//   - Direct BSHD [B, S, H*D] read/write (zero .transpose(1,2).contiguous() allocations!)
//   - Zero atomics in dQ/dK/dV -> 100% bit-identical deterministic even at S=512/1024!

static __device__ __forceinline__ void mma_m16n8k32_e4m3_final(
    float d[4], const uint32_t a[4], const uint32_t b[2])
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ void ldmatrix_x4_final(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// Blackwell sm_120a native 8-bit transposed 16x16x2 ldmatrix (LDSM.8.MT1616.2):
// Loads two 16x16 row-major FP8 tiles (mat0 = k[0..15], mat1 = k[16..31], cols n[0..15])
// and transposes into two m16n8k32 B-matrices: ba = cols[0..7], bb = cols[8..15].
static __device__ __forceinline__ void ldmatrix_b8_x2_trans_to_b2_final(
    uint32_t ba[2], uint32_t bb[2], const void* smem_ptr)
{
    uint32_t r0, r1, r2, r3;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
    // Mapped & verified by probe_sm120_isa (LDSM_B8_MAP):
    ba[0] = r0; ba[1] = r2;
    bb[0] = r1; bb[1] = r3;
}

static __device__ __forceinline__ void cp_async_16_final(void* smem_dst, const void* gmem_src) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_src));
}
static __device__ __forceinline__ void cp_async_commit_final() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
static __device__ __forceinline__ void cp_async_wait_final() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

template <int D>
static __device__ __forceinline__ int swz_64xD_final(int row, int c16) {
    if constexpr (D == 128) {
        return row * 128 + ((c16 ^ (row & 7)) << 4);
    } else {
        return row * 64 + ((c16 ^ (row & 3)) << 4);
    }
}

static __device__ __forceinline__ void pack_f32_tiles_to_a_e4m3_final(
    const float s0[4], const float s1[4], const float s2[4], const float s3[4],
    float scale, uint32_t a[4])
{
    const int lane = (int)threadIdx.x & 31;
    const int base = lane & ~3;
    const int c = lane & 3;
    const int src_lo = base + ((c & 1) << 1);
    const int src_hi = src_lo + 1;
    const int shift  = (c >= 2) ? 16 : 0;

    uint32_t p01_r0 = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(s0[0] * scale, s0[1] * scale)
                    | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(s1[0] * scale, s1[1] * scale) << 16);
    uint32_t p01_r1 = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(s0[2] * scale, s0[3] * scale)
                    | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(s1[2] * scale, s1[3] * scale) << 16);
    uint32_t p23_r0 = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(s2[0] * scale, s2[1] * scale)
                    | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(s3[0] * scale, s3[1] * scale) << 16);
    uint32_t p23_r1 = (uint32_t)cvt_f32x2_to_e4m3x2_rtn(s2[2] * scale, s2[3] * scale)
                    | ((uint32_t)cvt_f32x2_to_e4m3x2_rtn(s3[2] * scale, s3[3] * scale) << 16);

    uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, p01_r0, src_lo) >> shift;
    uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, p01_r0, src_hi) >> shift;
    a[0] = (w0_lo & 0xFFFFu) | ((w0_hi & 0xFFFFu) << 16);

    uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, p01_r1, src_lo) >> shift;
    uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, p01_r1, src_hi) >> shift;
    a[1] = (w1_lo & 0xFFFFu) | ((w1_hi & 0xFFFFu) << 16);

    uint32_t w2_lo = __shfl_sync(0xFFFFFFFFu, p23_r0, src_lo) >> shift;
    uint32_t w2_hi = __shfl_sync(0xFFFFFFFFu, p23_r0, src_hi) >> shift;
    a[2] = (w2_lo & 0xFFFFu) | ((w2_hi & 0xFFFFu) << 16);

    uint32_t w3_lo = __shfl_sync(0xFFFFFFFFu, p23_r1, src_lo) >> shift;
    uint32_t w3_hi = __shfl_sync(0xFFFFFFFFu, p23_r1, src_hi) >> shift;
    a[3] = (w3_lo & 0xFFFFu) | ((w3_hi & 0xFFFFu) << 16);
}

// =============================================================================
// Kernel 14A: Per-Head Post-Interleaved-RoPE Amax for Q, K, V (Direct BSHD Read!)
//   Grid: (H_q + 2 * H_kv, B), Block: 256
// =============================================================================

template <int D>
__global__ __launch_bounds__(256, 4) void rope_amax_single_final_kernel(
    const __nv_bfloat16* __restrict__ q_bshd,
    const __nv_bfloat16* __restrict__ k_bshd,
    const __nv_bfloat16* __restrict__ v_bshd,
    const float* __restrict__ cos_tab, // [max_S, D/2]
    const float* __restrict__ sin_tab, // [max_S, D/2]
    int B, int S, int H_q, int H_kv,
    float* __restrict__ s_Q,
    float* __restrict__ s_K,
    float* __restrict__ s_V,
    float* __restrict__ d_v_global_amax = nullptr)
{
    constexpr int HALF_D = D >> 1;
    constexpr int N_VEC8 = D >> 3; // 8 for D=64, 16 for D=128
    const int h_idx = (int)blockIdx.x;
    const int b     = (int)blockIdx.y;
    const int tid   = (int)threadIdx.x;

    const bool is_q = (h_idx < H_q);
    const bool is_k = (!is_q) && (h_idx < H_q + H_kv);
    const bool do_rope = is_q || is_k;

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

    const int s_per_iter = 256 / N_VEC8; // 32 for D=64, 16 for D=128
    const int s_loc = tid / N_VEC8;
    const int v_loc = tid - s_loc * N_VEC8; // 0..N_VEC8-1 (each covers 8 elems = 4 interleaved pairs)
    const int col8  = v_loc * 8;
    const int p4    = v_loc * 4;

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
            if (do_rope) {
                const size_t coff = (size_t)s * (size_t)HALF_D + (size_t)p4;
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
                float m01 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                float m23 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
                lmax = fmaxf(lmax, fmaxf(m01, m23));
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
            if (!is_q && !is_k && d_v_global_amax != nullptr && v > 0.0f && isfinite(v)) {
                atomicMax(reinterpret_cast<unsigned int*>(d_v_global_amax), __float_as_uint(v));
            }
        }
    }
}

// =============================================================================
// Kernel 14B: Interleaved RoPE + Single-Layout Row-Major FP8 Quant (Q_r, K_r, V_r)
//   Grid: (S_pad / 64, H_q + 2 * H_kv, B), Block: 256
// =============================================================================

template <int D>
__global__ __launch_bounds__(256, 4) void rope_quant_fp8_single_final_kernel(
    const __nv_bfloat16* __restrict__ q_bshd,
    const __nv_bfloat16* __restrict__ k_bshd,
    const __nv_bfloat16* __restrict__ v_bshd,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const float* __restrict__ s_Q,
    const float* __restrict__ s_K,
    const float* __restrict__ s_V,
    int B, int S, int S_pad, int H_q, int H_kv,
    uint8_t* __restrict__ Q_r,
    uint8_t* __restrict__ K_r,
    uint8_t* __restrict__ V_r)
{
    constexpr int HALF_D = D >> 1;
    constexpr int N_VEC8 = D >> 3;
    const int s0    = (int)blockIdx.x * 64;
    const int h_idx = (int)blockIdx.y;
    const int b     = (int)blockIdx.z;
    const int tid   = (int)threadIdx.x;

    const bool is_q = (h_idx < H_q);
    const bool is_k = (!is_q) && (h_idx < H_q + H_kv);
    const bool do_rope = is_q || is_k;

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
    const int n_iters    = 64 / s_per_iter; // 2 for D=64, 4 for D=128
    const int s_loc = tid / N_VEC8;
    const int v_loc = tid - s_loc * N_VEC8;
    const int col8  = v_loc * 8;
    const int p4    = v_loc * 4;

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
            if (do_rope) {
                const size_t coff = (size_t)s * (size_t)HALF_D + (size_t)p4;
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
                uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(f0.x * inv_sc, f0.y * inv_sc);
                uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(f1.x * inv_sc, f1.y * inv_sc);
                uint16_t e2 = cvt_f32x2_to_e4m3x2_rtn(f2.x * inv_sc, f2.y * inv_sc);
                uint16_t e3 = cvt_f32x2_to_e4m3x2_rtn(f3.x * inv_sc, f3.y * inv_sc);
                out8 = make_uint2((uint32_t)e0 | ((uint32_t)e1 << 16), (uint32_t)e2 | ((uint32_t)e3 << 16));
            }
        }
        *reinterpret_cast<uint2*>(dst + (size_t)s * (size_t)D + (size_t)col8) = out8;
    }
}

// =============================================================================
// Kernel 14C: Single-Layout Zero-Spill sm_120a FP8 FA2 Forward (D=64 & D=128)
//   Reads single-layout Q_r, K_r, V_r (transposes V on-the-fly via LDSM.8.MT1616.2!)
//   Writes direct BSHD O_out [B, S, H_q*D] BF16 + saved per-row FP8 O_r & sO_row + M_lse!
// =============================================================================

template <int D>
__global__ __launch_bounds__(128, (D == 64) ? 4 : 2) void fa_fp8_sm120_fwd_final_kernel(
    const uint8_t* __restrict__ Q_r,
    const uint8_t* __restrict__ K_r,
    const uint8_t* __restrict__ V_r,
    const float* __restrict__ s_Q,
    const float* __restrict__ s_K,
    const float* __restrict__ s_V,
    __nv_bfloat16* __restrict__ O_bshd,
    uint8_t* __restrict__ O_r,
    __nv_bfloat16* __restrict__ sO_row,
    float* __restrict__ M_lse,
    int B, int S, int S_pad, int H_q, int H_kv, float sm_scale)
{
    constexpr int KC_D  = D >> 5;  // 2 for D=64, 4 for D=128
    constexpr int DT_16 = D >> 4;  // 4 for D=64, 8 for D=128
    constexpr int NT_D  = D >> 3;  // 8 for D=64, 16 for D=128
    constexpr int TILE_BYTES = 64 * D; // 4096 (D=64) or 8192 (D=128)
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

        // On-the-fly transposed V load via Blackwell LDSM.8.MT1616.2 (ZERO V_T in GMEM!)
        const int v_r0 = lane;          // 0..31 -> mat0 (0..15), mat1 (16..31)
        const int v_r1 = 32 + lane;     // 32..63 -> mat0 (32..47), mat1 (48..63)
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

    // Epilogue row r0: write BSHD BF16 + fused per-row FP8 O_r!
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
        __nv_bfloat16* o_dst = O_bshd + ((size_t)b * (size_t)S + (size_t)r0) * (size_t)row_stride + (size_t)hq * (size_t)D;
        uint8_t* or_dst = O_r_head ? (O_r_head + (size_t)r0 * (size_t)D) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(o_dst + col) = __float22bfloat162_rn(make_float2(o_acc[dt][0], o_acc[dt][1]));
            if (or_dst != nullptr) {
                *reinterpret_cast<uint16_t*>(or_dst + col) = cvt_f32x2_to_e4m3x2_rtn(o_acc[dt][0] * inv_sc0, o_acc[dt][1] * inv_sc0);
            }
        }
    }

    // Epilogue row r1: write BSHD BF16 + fused per-row FP8 O_r!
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
        __nv_bfloat16* o_dst = O_bshd + ((size_t)b * (size_t)S + (size_t)r1) * (size_t)row_stride + (size_t)hq * (size_t)D;
        uint8_t* or_dst = O_r_head ? (O_r_head + (size_t)r1 * (size_t)D) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(o_dst + col) = __float22bfloat162_rn(make_float2(o_acc[dt][2], o_acc[dt][3]));
            if (or_dst != nullptr) {
                *reinterpret_cast<uint16_t*>(or_dst + col) = cvt_f32x2_to_e4m3x2_rtn(o_acc[dt][2] * inv_sc1, o_acc[dt][3] * inv_sc1);
            }
        }
    }
}

// =============================================================================
// Kernel 14D: Backward Delta (from saved FP8 O_r * sO_row) + Per-Head dO Amax + Single-Layout dO_r
// =============================================================================

template <int D>
__global__ __launch_bounds__(256, 4) void fa_bwd_delta_and_do_amax_final_kernel(
    const uint8_t* __restrict__ O_r,
    const __nv_bfloat16* __restrict__ sO_row,
    const __nv_bfloat16* __restrict__ dO_bshd,
    int B, int H_q, int S, int S_pad,
    float* __restrict__ Delta,
    float* __restrict__ s_dO)
{
    constexpr int N_VEC8 = D >> 3; // 8 for D=64, 16 for D=128
    const int bh = (int)blockIdx.x;
    if (bh >= B * H_q) return;
    const int b   = bh / H_q;
    const int hq  = bh - b * H_q;
    const int tid = (int)threadIdx.x;
    const int s_per_iter = 256 / N_VEC8; // 32 for D=64, 16 for D=128
    const int r_in = tid / N_VEC8;
    const int l_d  = tid - r_in * N_VEC8;
    const int row_stride = H_q * D;

    const uint8_t* or_h        = O_r + (size_t)bh * (size_t)S_pad * (size_t)D;
    const __nv_bfloat16* so_h  = sO_row + (size_t)bh * (size_t)S;
    float* del_h               = Delta + (size_t)bh * (size_t)S;

    float lmax = 0.f;
    for (int s0 = 0; s0 < S; s0 += s_per_iter) {
        int s = s0 + r_in;
        float acc = 0.f;
        if (s < S) {
            const float osc = __bfloat162float(so_h[s]);
            const uint2 oe = *reinterpret_cast<const uint2*>(or_h + (size_t)s * (size_t)D + (size_t)(l_d * 8));
            float2 o0 = e4m3x2_to_f32x2_dev((uint16_t)(oe.x & 0xFFFFu));
            float2 o1 = e4m3x2_to_f32x2_dev((uint16_t)(oe.x >> 16));
            float2 o2 = e4m3x2_to_f32x2_dev((uint16_t)(oe.y & 0xFFFFu));
            float2 o3 = e4m3x2_to_f32x2_dev((uint16_t)(oe.y >> 16));

            const size_t do_off = ((size_t)b * (size_t)S + (size_t)s) * (size_t)row_stride + (size_t)hq * (size_t)D + (size_t)(l_d * 8);
            const uint4 rdo = *reinterpret_cast<const uint4*>(dO_bshd + do_off);
            float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rdo.x));
            float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rdo.y));
            float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rdo.z));
            float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rdo.w));

            acc = (o0.x*d0.x + o0.y*d0.y + o1.x*d1.x + o1.y*d1.y
                 + o2.x*d2.x + o2.y*d2.y + o3.x*d3.x + o3.y*d3.y) * osc;
            float m8 = fmaxf(fmaxf(fmaxf(fabsf(d0.x), fabsf(d0.y)), fmaxf(fabsf(d1.x), fabsf(d1.y))),
                             fmaxf(fmaxf(fabsf(d2.x), fabsf(d2.y)), fmaxf(fabsf(d3.x), fabsf(d3.y))));
            lmax = fmaxf(lmax, m8);
        }
        if constexpr (N_VEC8 == 16) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (l_d == 0 && s < S) del_h[s] = acc;
    }

    lmax = warp_max_32(lmax);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.f;
        v = warp_max_32(v);
        if (tid == 0) s_dO[bh] = (v > 1e-30f && isfinite(v)) ? (v * (1.0f / 448.0f)) : 0.0f;
    }
}

template <int D>
__global__ __launch_bounds__(256, 4) void fa_bwd_quant_do_single_final_kernel(
    const __nv_bfloat16* __restrict__ dO_bshd,
    const float* __restrict__ s_dO,
    int B, int H_q, int S, int S_pad,
    uint8_t* __restrict__ dO_r)
{
    constexpr int N_VEC8 = D >> 3;
    const int s0  = (int)blockIdx.x * 64;
    const int bh  = (int)blockIdx.y;
    const int b   = bh / H_q;
    const int hq  = bh - b * H_q;
    const int tid = (int)threadIdx.x;
    const float sc = s_dO[bh];
    const float inv_sc = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
    const int row_stride = H_q * D;

    const int s_per_iter = 256 / N_VEC8;
    const int n_iters    = 64 / s_per_iter;
    const int s_loc = tid / N_VEC8;
    const int col8  = (tid - s_loc * N_VEC8) * 8;
    uint8_t* dst = dO_r + (size_t)bh * (size_t)S_pad * (size_t)D;

    #pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int s = s0 + it * s_per_iter + s_loc;
        uint2 out8 = make_uint2(0u, 0u);
        if (s < S) {
            const size_t off = ((size_t)b * (size_t)S + (size_t)s) * (size_t)row_stride + (size_t)hq * (size_t)D + (size_t)col8;
            uint4 raw = *reinterpret_cast<const uint4*>(dO_bshd + off);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(f0.x * inv_sc, f0.y * inv_sc);
            uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(f1.x * inv_sc, f1.y * inv_sc);
            uint16_t e2 = cvt_f32x2_to_e4m3x2_rtn(f2.x * inv_sc, f2.y * inv_sc);
            uint16_t e3 = cvt_f32x2_to_e4m3x2_rtn(f3.x * inv_sc, f3.y * inv_sc);
            out8 = make_uint2((uint32_t)e0 | ((uint32_t)e1 << 16), (uint32_t)e2 | ((uint32_t)e3 << 16));
        }
        *reinterpret_cast<uint2*>(dst + (size_t)s * (size_t)D + (size_t)col8) = out8;
    }
}

// =============================================================================
// NEW v31 Opt 31A-1: Single-Pass Fused dO Delta + Per-64-Row Tile Amax + FP8 dO_r Emit!
//   - Eliminates 1 full read of dO_bshd (3.9 GB on 1B B=52) + 18 kernel launches!
//   - 16x finer FP8 dO scale granularity (per 64-token tile instead of per 1024-token head)!
//   - 8 KB (D=64) / 16 KB (D=128) SMEM -> 4 CTAs/SM, 0 atomics, 100% deterministic!
// =============================================================================
template <int D>
__global__ __launch_bounds__(256, 4) void fa_bwd_delta_and_quant_do_blk64_final_kernel(
    const uint8_t* __restrict__ O_r,
    const __nv_bfloat16* __restrict__ sO_row,
    const __nv_bfloat16* __restrict__ dO_bshd,
    int B, int H_q, int S, int S_pad,
    float* __restrict__ Delta,
    float* __restrict__ s_dO_blk,
    uint8_t* __restrict__ dO_r)
{
    constexpr int N_VEC8     = D >> 3;          // 8 for D=64, 16 for D=128
    constexpr int S_PER_ITER = 256 / N_VEC8;    // 32 for D=64, 16 for D=128
    constexpr int N_ITERS    = 64 / S_PER_ITER; // 2 for D=64, 4 for D=128

    alignas(16) __shared__ __nv_bfloat16 sm_do[64][D];
    __shared__ float sm_red[8];

    const int m_blk = (int)blockIdx.x;
    const int n_blks = S_pad >> 6;
    const int s0 = m_blk * 64;
    const int bh = (int)blockIdx.y;
    if (bh >= B * H_q) return;
    const int b   = bh / H_q;
    const int hq  = bh - b * H_q;
    const int tid = (int)threadIdx.x;
    const int r_in = tid / N_VEC8;
    const int l_d  = tid - r_in * N_VEC8;
    const int row_stride = H_q * D;

    const uint8_t* or_h       = O_r    + (size_t)bh * (size_t)S_pad * (size_t)D;
    const __nv_bfloat16* so_h = sO_row + (size_t)bh * (size_t)S;
    float* del_h              = Delta  + (size_t)bh * (size_t)S;
    uint8_t* dst_h            = dO_r   + (size_t)bh * (size_t)S_pad * (size_t)D;

    // Pass 1: Single coalesced .cs read of dO_bshd + O_r -> sm_do, Delta, and tile lmax
    float lmax = 0.0f;
    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int r_loc = it * S_PER_ITER + r_in;
        const int s = s0 + r_loc;
        float acc = 0.0f;
        if (s < S) {
            const size_t do_off = ((size_t)b * (size_t)S + (size_t)s) * (size_t)row_stride + (size_t)hq * (size_t)D + (size_t)(l_d * 8);
            const uint4 rdo = ld_cs_u4_final(dO_bshd + do_off);
            *reinterpret_cast<uint4*>(&sm_do[r_loc][l_d * 8]) = rdo;

            const float osc = __bfloat162float(so_h[s]);
            const uint2 oe = ld_cs_u2_final(or_h + (size_t)s * (size_t)D + (size_t)(l_d * 8));
            float2 o0 = e4m3x2_to_f32x2_dev((uint16_t)(oe.x & 0xFFFFu));
            float2 o1 = e4m3x2_to_f32x2_dev((uint16_t)(oe.x >> 16));
            float2 o2 = e4m3x2_to_f32x2_dev((uint16_t)(oe.y & 0xFFFFu));
            float2 o3 = e4m3x2_to_f32x2_dev((uint16_t)(oe.y >> 16));

            float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rdo.x));
            float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rdo.y));
            float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rdo.z));
            float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rdo.w));

            acc = (o0.x*d0.x + o0.y*d0.y + o1.x*d1.x + o1.y*d1.y
                 + o2.x*d2.x + o2.y*d2.y + o3.x*d3.x + o3.y*d3.y) * osc;
            float m8 = fmaxf(fmaxf(fmaxf(fabsf(d0.x), fabsf(d0.y)), fmaxf(fabsf(d1.x), fabsf(d1.y))),
                             fmaxf(fmaxf(fabsf(d2.x), fabsf(d2.y)), fmaxf(fabsf(d3.x), fabsf(d3.y))));
            lmax = fmaxf(lmax, m8);
        } else {
            *reinterpret_cast<uint4*>(&sm_do[r_loc][l_d * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (N_VEC8 == 16) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (l_d == 0 && s < S) del_h[s] = acc;
    }

    lmax = warp_max_32(lmax);
    if ((tid & 31) == 0) sm_red[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) v = fmaxf(v, sm_red[w]);
        float sc = (v > 1e-30f && isfinite(v)) ? (v * (1.0f / 448.0f)) : 0.0f;
        s_dO_blk[(size_t)bh * (size_t)n_blks + (size_t)m_blk] = sc;
        sm_red[0] = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
    }
    __syncthreads();

    // Pass 2: Quantize sm_do -> FP8 dO_r directly from SMEM (ZERO extra global reads!)
    const float inv_sc = sm_red[0];
    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int r_loc = it * S_PER_ITER + r_in;
        const int s = s0 + r_loc;
        uint2 out8 = make_uint2(0u, 0u);
        if (s < S) {
            const uint4 raw = *reinterpret_cast<const uint4*>(&sm_do[r_loc][l_d * 8]);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            uint16_t e0 = cvt_f32x2_to_e4m3x2_rtn(f0.x * inv_sc, f0.y * inv_sc);
            uint16_t e1 = cvt_f32x2_to_e4m3x2_rtn(f1.x * inv_sc, f1.y * inv_sc);
            uint16_t e2 = cvt_f32x2_to_e4m3x2_rtn(f2.x * inv_sc, f2.y * inv_sc);
            uint16_t e3 = cvt_f32x2_to_e4m3x2_rtn(f3.x * inv_sc, f3.y * inv_sc);
            out8 = make_uint2((uint32_t)e0 | ((uint32_t)e1 << 16), (uint32_t)e2 | ((uint32_t)e3 << 16));
        }
        st_cs_u2_final(dst_h + (size_t)s * (size_t)D + (size_t)(l_d * 8), out8);
    }
}

// =============================================================================
// Kernel 14E (Opt 31A): Split-Group cp.async Zero-Spill sm_120a FP8 FA2 BWD dKdV
//   - Group 1: sm_Q -> cp_async_wait<1> overlaps sm_dO global load behind S^T = K@Q^T + exp2f!
//   - Per-64-row block s_dO_blk[bh_q, mb] scale for 16x higher dO FP8 precision!
//   - SMEM: 16.5 KB (D=64, 3 CTAs/SM) / 32.5 KB (D=128, 2 CTAs/SM), ZERO spills, ZERO atomics!
// =============================================================================

template <int D>
__global__ __launch_bounds__(128, (D == 64) ? 3 : 2) void fa_fp8_sm120_bwd_dkdv_final_kernel(
    const uint8_t* __restrict__ Q_r,
    const uint8_t* __restrict__ K_r,
    const uint8_t* __restrict__ V_r,
    const uint8_t* __restrict__ dO_r,
    const float* __restrict__ s_Q, const float* __restrict__ s_K,
    const float* __restrict__ s_V, const float* __restrict__ s_dO_blk,
    const float* __restrict__ M_lse,
    const float* __restrict__ Delta,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ dK_bshd,
    __nv_bfloat16* __restrict__ dV_bshd,
    int B, int S, int S_pad, int H_q, int H_kv, float sm_scale)
{
    constexpr int HALF_D     = D >> 1;
    constexpr int KC_D       = D >> 5;
    constexpr int DT_16      = D >> 4;
    constexpr int NT_D       = D >> 3;
    constexpr int TILE_BYTES = 64 * D;
    constexpr int CP_ITERS   = (D == 128) ? 4 : 2;
    constexpr int CP_R_SHIFT = (D == 128) ? 3 : 2;
    constexpr int CP_C_MASK  = (D == 128) ? 7 : 3;
    constexpr int CP_R_STEP  = (D == 128) ? 16 : 32;

    const int n0    = (int)blockIdx.x * 64;
    const int bh_kv = (int)blockIdx.y;
    const int b     = bh_kv / H_kv;
    const int hkv   = bh_kv - b * H_kv;
    const int gsize = H_q / H_kv;
    const int n_blks = S_pad >> 6;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int c4   = lane & 3;
    const int n_warp = n0 + warp * 16;

    extern __shared__ uint8_t smem_raw[];
    uint8_t* sm_K    = smem_raw;
    uint8_t* sm_V    = smem_raw + TILE_BYTES;
    uint8_t* sm_Q0   = smem_raw + 2 * TILE_BYTES;
    uint8_t* sm_dO0  = smem_raw + 3 * TILE_BYTES;
    uint8_t* sm_Q1   = smem_raw + 4 * TILE_BYTES;
    uint8_t* sm_dO1  = smem_raw + 5 * TILE_BYTES;
    float*   sm_lse  = reinterpret_cast<float*>(smem_raw + 6 * TILE_BYTES);
    float*   sm_del  = reinterpret_cast<float*>(smem_raw + 6 * TILE_BYTES + 256);

    const uint8_t* K_base = K_r + (size_t)bh_kv * (size_t)S_pad * (size_t)D;
    const uint8_t* V_base = V_r + (size_t)bh_kv * (size_t)S_pad * (size_t)D;

    #pragma unroll
    for (int it = 0; it < CP_ITERS; ++it) {
        int r = it * CP_R_STEP + (tid >> CP_R_SHIFT);
        int c16 = tid & CP_C_MASK;
        size_t g_off = (size_t)(n0 + r) * (size_t)D + (size_t)(c16 << 4);
        int s_off = swz_64xD_final<D>(r, c16);
        cp_async_16_final(sm_K + s_off, K_base + g_off);
        cp_async_16_final(sm_V + s_off, V_base + g_off);
    }
    cp_async_commit_final();
    cp_async_wait_final<0>();
    __syncthreads();

    float dk_acc[NT_D][4], dv_acc[NT_D][4];
    #pragma unroll
    for (int d = 0; d < NT_D; ++d) {
        dk_acc[d][0] = 0.f; dk_acc[d][1] = 0.f; dk_acc[d][2] = 0.f; dk_acc[d][3] = 0.f;
        dv_acc[d][0] = 0.f; dv_acc[d][1] = 0.f; dv_acc[d][2] = 0.f; dv_acc[d][3] = 0.f;
    }

    const float sk = s_K[bh_kv], sv = s_V[bh_kv];
    float dk_scale_run = 0.f, dv_scale_run = 0.f;
    const int m_blocks = (S + 63) >> 6;
    const int first_mb = n0 >> 6;

    for (int g = 0; g < gsize; ++g) {
        const int bh_q = b * H_q + hkv * gsize + g;
        const float sq = s_Q[bh_q];
        const float qk_scale = sm_scale * sq * sk * 1.4426950408889634f;

        const uint8_t* Q_base  = Q_r  + (size_t)bh_q * (size_t)S_pad * (size_t)D;
        const uint8_t* dO_base = dO_r + (size_t)bh_q * (size_t)S_pad * (size_t)D;
        const float* M_head    = M_lse + (size_t)bh_q * (size_t)S;
        const float* D_head    = Delta + (size_t)bh_q * (size_t)S;

        auto prefetch_q_do = [&](int mb_idx, uint8_t* dst_q, uint8_t* dst_do) {
            const int m_base = mb_idx * 64;
            #pragma unroll
            for (int it = 0; it < CP_ITERS; ++it) {
                int r = it * CP_R_STEP + (tid >> CP_R_SHIFT);
                int c16 = tid & CP_C_MASK;
                size_t g_off = (size_t)(m_base + r) * (size_t)D + (size_t)(c16 << 4);
                int s_off = swz_64xD_final<D>(r, c16);
                cp_async_16_final(dst_q  + s_off, Q_base  + g_off);
                cp_async_16_final(dst_do + s_off, dO_base + g_off);
            }
            cp_async_commit_final();
        };

        if (first_mb < m_blocks) {
            prefetch_q_do(first_mb, sm_Q0, sm_dO0);
        }

        // v40 Priority 7A: 2-stage cross-mb double-buffered cp.async (overlaps Q+dO[mb+1] behind ALL 4 MMAs, 3->2 barriers!)
        for (int mb = first_mb; mb < m_blocks; ++mb) {
            const int m0  = mb * 64;
            const int cur = (mb - first_mb) & 1;
            uint8_t* sm_Q  = cur ? sm_Q1  : sm_Q0;
            uint8_t* sm_dO = cur ? sm_dO1 : sm_dO0;

            if (tid < 64) {
                int mr = m0 + tid;
                sm_lse[tid] = (mr < S) ? M_head[mr] : 0.f;
                sm_del[tid] = (mr < S) ? D_head[mr] : 0.f;
            }
            if (mb + 1 < m_blocks) {
                prefetch_q_do(mb + 1, cur ? sm_Q0 : sm_Q1, cur ? sm_dO0 : sm_dO1);
                cp_async_wait_final<1>();
            } else {
                cp_async_wait_final<0>();
            }
            __syncthreads();

            const float sdo = __ldg(s_dO_blk + (size_t)bh_q * (size_t)n_blks + (size_t)mb);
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

            const bool need_mask = (mb == first_mb) || (m0 + 64 > S) || (n0 + 64 > S);
            __nv_bfloat162 pt_bf[8][2];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                int mc0 = t * 8 + c4 * 2, mc1 = mc0 + 1;
                int mg0 = m0 + mc0, mg1 = m0 + mc1;
                int nr0 = n_warp + grp, nr1 = nr0 + 8;
                float lse0 = sm_lse[mc0], lse1 = sm_lse[mc1];
                float p0 = exp2f(st_acc[t][0] * qk_scale - lse0);
                float p1 = exp2f(st_acc[t][1] * qk_scale - lse1);
                float p2 = exp2f(st_acc[t][2] * qk_scale - lse0);
                float p3 = exp2f(st_acc[t][3] * qk_scale - lse1);
                if (need_mask) {
                    if (mg0 < nr0 || mg0 >= S || nr0 >= S) p0 = 0.f;
                    if (mg1 < nr0 || mg1 >= S || nr0 >= S) p1 = 0.f;
                    if (mg0 < nr1 || mg0 >= S || nr1 >= S) p2 = 0.f;
                    if (mg1 < nr1 || mg1 >= S || nr1 >= S) p3 = 0.f;
                }
                st_acc[t][0] = p0; st_acc[t][1] = p1; st_acc[t][2] = p2; st_acc[t][3] = p3;
                pt_bf[t][0] = __float22bfloat162_rn(make_float2(p0, p1));
                pt_bf[t][1] = __float22bfloat162_rn(make_float2(p2, p3));
            }

            // dV += P^T @ dO (sm_dO already landed at top-of-iter barrier!)
            {
                uint32_t pa0[4], pa1[4];
                pack_f32_tiles_to_a_e4m3_final(st_acc[0], st_acc[1], st_acc[2], st_acc[3], p_quant_scale, pa0);
                pack_f32_tiles_to_a_e4m3_final(st_acc[4], st_acc[5], st_acc[6], st_acc[7], p_quant_scale, pa1);
                const int m_r0 = lane, m_r1 = 32 + lane;
                #pragma unroll
                for (int dt = 0; dt < DT_16; ++dt) {
                    uint32_t ba0[2], bb0[2], bc0[2], bd0[2];
                    ldmatrix_b8_x2_trans_to_b2_final(ba0, bb0, sm_dO + swz_64xD_final<D>(m_r0, dt));
                    mma_m16n8k32_e4m3_final(dv_acc[dt * 2 + 0], pa0, ba0);
                    mma_m16n8k32_e4m3_final(dv_acc[dt * 2 + 1], pa0, bb0);

                    ldmatrix_b8_x2_trans_to_b2_final(bc0, bd0, sm_dO + swz_64xD_final<D>(m_r1, dt));
                    mma_m16n8k32_e4m3_final(dv_acc[dt * 2 + 0], pa1, bc0);
                    mma_m16n8k32_e4m3_final(dv_acc[dt * 2 + 1], pa1, bd0);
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
                float del0 = sm_del[mc0], del1 = sm_del[mc1];
                float2 p01 = __bfloat1622float2(pt_bf[t][0]);
                float2 p23 = __bfloat1622float2(pt_bf[t][1]);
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

            // dK += dS^T @ Q (on-the-fly transposed Q from sm_Q via LDSM.8.MT1616.2!)
            {
                uint32_t dsa0[4], dsa1[4];
                pack_f32_tiles_to_a_e4m3_final(st_acc[0], st_acc[1], st_acc[2], st_acc[3], ds_quant_scale, dsa0);
                pack_f32_tiles_to_a_e4m3_final(st_acc[4], st_acc[5], st_acc[6], st_acc[7], ds_quant_scale, dsa1);
                const int m_r0 = lane, m_r1 = 32 + lane;
                #pragma unroll
                for (int dt = 0; dt < DT_16; ++dt) {
                    uint32_t qa0[2], qb0[2], qc0[2], qd0[2];
                    ldmatrix_b8_x2_trans_to_b2_final(qa0, qb0, sm_Q + swz_64xD_final<D>(m_r0, dt));
                    mma_m16n8k32_e4m3_final(dk_acc[dt * 2 + 0], dsa0, qa0);
                    mma_m16n8k32_e4m3_final(dk_acc[dt * 2 + 1], dsa0, qb0);

                    ldmatrix_b8_x2_trans_to_b2_final(qc0, qd0, sm_Q + swz_64xD_final<D>(m_r1, dt));
                    mma_m16n8k32_e4m3_final(dk_acc[dt * 2 + 0], dsa1, qc0);
                    mma_m16n8k32_e4m3_final(dk_acc[dt * 2 + 1], dsa1, qd0);
                }
            }
            __syncthreads();
        }
    }

    // Epilogue: Fused Inverse Interleaved RoPE on dK + Direct BSHD Scatter for dK & dV!
    const float dv_final = dv_scale_run * (1.0f / 448.0f);
    const float dk_final = dk_scale_run * sm_scale;
    const int r0 = n_warp + grp, r1 = r0 + 8;
    const int row_stride = H_kv * D;

    if (r0 < S) {
        const size_t base = ((size_t)b * (size_t)S + (size_t)r0) * (size_t)row_stride + (size_t)hkv * (size_t)D;
        const size_t cbase = (size_t)r0 * (size_t)HALF_D;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            int pi  = col >> 1;
            float cr = cos_tab[cbase + (size_t)pi], sr = sin_tab[cbase + (size_t)pi];
            float k0 = dk_acc[dt][0] * dk_final, k1 = dk_acc[dt][1] * dk_final;
            *reinterpret_cast<__nv_bfloat162*>(dK_bshd + base + col) =
                __float22bfloat162_rn(make_float2(k0 * cr + k1 * sr, -k0 * sr + k1 * cr));
            *reinterpret_cast<__nv_bfloat162*>(dV_bshd + base + col) =
                __float22bfloat162_rn(make_float2(dv_acc[dt][0] * dv_final, dv_acc[dt][1] * dv_final));
        }
    }
    if (r1 < S) {
        const size_t base = ((size_t)b * (size_t)S + (size_t)r1) * (size_t)row_stride + (size_t)hkv * (size_t)D;
        const size_t cbase = (size_t)r1 * (size_t)HALF_D;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            int pi  = col >> 1;
            float cr = cos_tab[cbase + (size_t)pi], sr = sin_tab[cbase + (size_t)pi];
            float k0 = dk_acc[dt][2] * dk_final, k1 = dk_acc[dt][3] * dk_final;
            *reinterpret_cast<__nv_bfloat162*>(dK_bshd + base + col) =
                __float22bfloat162_rn(make_float2(k0 * cr + k1 * sr, -k0 * sr + k1 * cr));
            *reinterpret_cast<__nv_bfloat162*>(dV_bshd + base + col) =
                __float22bfloat162_rn(make_float2(dv_acc[dt][2] * dv_final, dv_acc[dt][3] * dv_final));
        }
    }
}

// =============================================================================
// Kernel 14F (Opt 31A): Double-Buffered cp.async Zero-Spill sm_120a FP8 FA2 BWD dQ
//   - 2-stage cp.async pipeline (cp_async_wait<1>) overlapping next K/V tile with 3 MMA passes!
//   - Per-64-row block s_dO_blk[bh_q, pid_m] scale!
//   - SMEM: 24 KB (D=64, 4 CTAs/SM) / 48 KB (D=128, 49,152 B -> 2 CTAs/SM in 99 KB!)
// =============================================================================

template <int D>
__global__ __launch_bounds__(128, (D == 64) ? 4 : 2) void fa_fp8_sm120_bwd_dq_final_kernel(
    const uint8_t* __restrict__ Q_r,
    const uint8_t* __restrict__ K_r,
    const uint8_t* __restrict__ V_r,
    const uint8_t* __restrict__ dO_r,
    const float* __restrict__ s_Q, const float* __restrict__ s_K,
    const float* __restrict__ s_V, const float* __restrict__ s_dO_blk,
    const float* __restrict__ M_lse,
    const float* __restrict__ Delta,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ dQ_bshd,
    int B, int S, int S_pad, int H_q, int H_kv, float sm_scale)
{
    constexpr int HALF_D     = D >> 1;
    constexpr int KC_D       = D >> 5;
    constexpr int DT_16      = D >> 4;
    constexpr int NT_D       = D >> 3;
    constexpr int TILE_BYTES = 64 * D;
    constexpr int CP_ITERS   = (D == 128) ? 4 : 2;
    constexpr int CP_R_SHIFT = (D == 128) ? 3 : 2;
    constexpr int CP_C_MASK  = (D == 128) ? 7 : 3;
    constexpr int CP_R_STEP  = (D == 128) ? 16 : 32;

    const int num_m = (S + 63) >> 6;
    const int n_blks = S_pad >> 6;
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

    const float sq = s_Q[bh_q], sk = s_K[bh_kv], sv = s_V[bh_kv];
    const float sdo = s_dO_blk[(size_t)bh_q * (size_t)n_blks + (size_t)pid_m];
    const float qk_scale = sm_scale * sq * sk * 1.4426950408889634f;
    const float dp_scale = sv * sdo;

    extern __shared__ uint8_t smem_raw[];
    uint8_t* sm_Q  = smem_raw;
    uint8_t* sm_dO = smem_raw + TILE_BYTES;
    uint8_t* sm_K0 = smem_raw + 2 * TILE_BYTES;
    uint8_t* sm_V0 = smem_raw + 3 * TILE_BYTES;
    uint8_t* sm_K1 = smem_raw + 4 * TILE_BYTES;
    uint8_t* sm_V1 = smem_raw + 5 * TILE_BYTES;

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

    const int r0 = m_warp + grp, r1 = r0 + 8;
    const float* M_head = M_lse + (size_t)bh_q * (size_t)S;
    const float* D_head = Delta + (size_t)bh_q * (size_t)S;
    const float lse0 = (r0 < S) ? M_head[r0] : 0.f;
    const float lse1 = (r1 < S) ? M_head[r1] : 0.f;
    const float del0 = (r0 < S) ? D_head[r0] : 0.f;
    const float del1 = (r1 < S) ? D_head[r1] : 0.f;

    float dq_acc[NT_D][4];
    #pragma unroll
    for (int d = 0; d < NT_D; ++d) { dq_acc[d][0]=0.f; dq_acc[d][1]=0.f; dq_acc[d][2]=0.f; dq_acc[d][3]=0.f; }
    float dq_scale_run = 0.f;

    const int n_hi = min(m_cta + 64, S);
    const int n_blocks = (n_hi + 63) >> 6;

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

    if (n_blocks > 0) {
        prefetch_kv(0, sm_K0, sm_V0);
    }

    for (int nb = 0; nb < n_blocks; ++nb) {
        const int n0  = nb * 64;
        const int cur = nb & 1;
        uint8_t* sm_K = cur ? sm_K1 : sm_K0;
        uint8_t* sm_V = cur ? sm_V1 : sm_V0;

        if (nb + 1 < n_blocks) {
            prefetch_kv(nb + 1, cur ? sm_K0 : sm_K1, cur ? sm_V0 : sm_V1);
            cp_async_wait_final<1>();
        } else {
            cp_async_wait_final<0>();
        }
        __syncthreads();

        float acc[8][4];
        #pragma unroll
        for (int t = 0; t < 8; ++t) { acc[t][0]=0.f; acc[t][1]=0.f; acc[t][2]=0.f; acc[t][3]=0.f; }
        #pragma unroll
        for (int kc = 0; kc < KC_D; ++kc) {
            uint32_t qr[4];
            ldmatrix_x4_final(qr[0], qr[1], qr[2], qr[3], sm_Q + swz_64xD_final<D>(warp * 16 + (lane & 15), kc * 2 + (lane >> 4)));
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int n_ld = nt * 16 + ((lane >> 4) * 8) + (lane & 7);
                int c16_ld = kc * 2 + ((lane >> 3) & 1);
                uint32_t k0, k1, k2, k3;
                ldmatrix_x4_final(k0, k1, k2, k3, sm_K + swz_64xD_final<D>(n_ld, c16_ld));
                uint32_t ka[2] = { k0, k1 }, kb[2] = { k2, k3 };
                mma_m16n8k32_e4m3_final(acc[nt * 2 + 0], qr, ka);
                mma_m16n8k32_e4m3_final(acc[nt * 2 + 1], qr, kb);
            }
        }

        const bool need_mask = (n0 + 64 > m_warp) || (n0 + 64 > S);
        __nv_bfloat162 p_bf[8][2];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int col0 = n0 + t * 8 + c4 * 2, col1 = col0 + 1;
            float p0 = exp2f(acc[t][0] * qk_scale - lse0);
            float p1 = exp2f(acc[t][1] * qk_scale - lse0);
            float p2 = exp2f(acc[t][2] * qk_scale - lse1);
            float p3 = exp2f(acc[t][3] * qk_scale - lse1);
            if (need_mask) {
                if (col0 > r0 || col0 >= S || r0 >= S) p0 = 0.f;
                if (col1 > r0 || col1 >= S || r0 >= S) p1 = 0.f;
                if (col0 > r1 || col0 >= S || r1 >= S) p2 = 0.f;
                if (col1 > r1 || col1 >= S || r1 >= S) p3 = 0.f;
            }
            p_bf[t][0] = __float22bfloat162_rn(make_float2(p0, p1));
            p_bf[t][1] = __float22bfloat162_rn(make_float2(p2, p3));
        }

        #pragma unroll
        for (int t = 0; t < 8; ++t) { acc[t][0]=0.f; acc[t][1]=0.f; acc[t][2]=0.f; acc[t][3]=0.f; }
        #pragma unroll
        for (int kc = 0; kc < KC_D; ++kc) {
            uint32_t dor[4];
            ldmatrix_x4_final(dor[0], dor[1], dor[2], dor[3], sm_dO + swz_64xD_final<D>(warp * 16 + (lane & 15), kc * 2 + (lane >> 4)));
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int n_ld = nt * 16 + ((lane >> 4) * 8) + (lane & 7);
                int c16_ld = kc * 2 + ((lane >> 3) & 1);
                uint32_t v0, v1, v2, v3;
                ldmatrix_x4_final(v0, v1, v2, v3, sm_V + swz_64xD_final<D>(n_ld, c16_ld));
                uint32_t va[2] = { v0, v1 }, vb[2] = { v2, v3 };
                mma_m16n8k32_e4m3_final(acc[nt * 2 + 0], dor, va);
                mma_m16n8k32_e4m3_final(acc[nt * 2 + 1], dor, vb);
            }
        }

        float ds_local_max = 0.f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            float2 p01 = __bfloat1622float2(p_bf[t][0]);
            float2 p23 = __bfloat1622float2(p_bf[t][1]);
            float ds0 = p01.x * (acc[t][0] * dp_scale - del0);
            float ds1 = p01.y * (acc[t][1] * dp_scale - del0);
            float ds2 = p23.x * (acc[t][2] * dp_scale - del1);
            float ds3 = p23.y * (acc[t][3] * dp_scale - del1);
            acc[t][0] = ds0; acc[t][1] = ds1; acc[t][2] = ds2; acc[t][3] = ds3;
            ds_local_max = fmaxf(ds_local_max, fmaxf(fmaxf(fabsf(ds0), fabsf(ds1)), fmaxf(fabsf(ds2), fabsf(ds3))));
        }

        float ds_wmax = warp_max_32(ds_local_max);
        float new_dq_scale = fmaxf(dq_scale_run, ds_wmax * (1.0f / 448.0f));
        if (new_dq_scale > dq_scale_run && dq_scale_run > 0.f) {
            float r = dq_scale_run / new_dq_scale;
            #pragma unroll
            for (int d = 0; d < NT_D; ++d) {
                dq_acc[d][0] *= r; dq_acc[d][1] *= r; dq_acc[d][2] *= r; dq_acc[d][3] *= r;
            }
        }
        dq_scale_run = new_dq_scale;
        float ds_qsc = (dq_scale_run > 1e-30f) ? (1.0f / dq_scale_run) : 0.f;

        uint32_t dsa0[4], dsa1[4];
        pack_f32_tiles_to_a_e4m3_final(acc[0], acc[1], acc[2], acc[3], ds_qsc, dsa0);
        pack_f32_tiles_to_a_e4m3_final(acc[4], acc[5], acc[6], acc[7], ds_qsc, dsa1);

        // dQ += dS @ K (on-the-fly transposed K from sm_K via LDSM.8.MT1616.2!)
        const int n_r0 = lane, n_r1 = 32 + lane;
        #pragma unroll
        for (int dt = 0; dt < DT_16; ++dt) {
            uint32_t ka[2], kb[2], kc_[2], kd_[2];
            ldmatrix_b8_x2_trans_to_b2_final(ka, kb, sm_K + swz_64xD_final<D>(n_r0, dt));
            mma_m16n8k32_e4m3_final(dq_acc[dt * 2 + 0], dsa0, ka);
            mma_m16n8k32_e4m3_final(dq_acc[dt * 2 + 1], dsa0, kb);

            ldmatrix_b8_x2_trans_to_b2_final(kc_, kd_, sm_K + swz_64xD_final<D>(n_r1, dt));
            mma_m16n8k32_e4m3_final(dq_acc[dt * 2 + 0], dsa1, kc_);
            mma_m16n8k32_e4m3_final(dq_acc[dt * 2 + 1], dsa1, kd_);
        }
        if (nb + 1 < n_blocks) __syncthreads();
    }

    // Epilogue: Fused Inverse Interleaved RoPE + Direct BSHD Scatter for dQ!
    const float dq_final = dq_scale_run * sk * sm_scale;
    const int row_stride = H_q * D;
    if (r0 < S) {
        const size_t base = ((size_t)b * (size_t)S + (size_t)r0) * (size_t)row_stride + (size_t)hq * (size_t)D;
        const size_t cbase = (size_t)r0 * (size_t)HALF_D;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            int pi  = col >> 1;
            float cr = cos_tab[cbase + (size_t)pi], sr = sin_tab[cbase + (size_t)pi];
            float q0 = dq_acc[dt][0] * dq_final, q1 = dq_acc[dt][1] * dq_final;
            *reinterpret_cast<__nv_bfloat162*>(dQ_bshd + base + col) =
                __float22bfloat162_rn(make_float2(q0 * cr + q1 * sr, -q0 * sr + q1 * cr));
        }
    }
    if (r1 < S) {
        const size_t base = ((size_t)b * (size_t)S + (size_t)r1) * (size_t)row_stride + (size_t)hq * (size_t)D;
        const size_t cbase = (size_t)r1 * (size_t)HALF_D;
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            int col = dt * 8 + c4 * 2;
            int pi  = col >> 1;
            float cr = cos_tab[cbase + (size_t)pi], sr = sin_tab[cbase + (size_t)pi];
            float q0 = dq_acc[dt][2] * dq_final, q1 = dq_acc[dt][3] * dq_final;
            *reinterpret_cast<__nv_bfloat162*>(dQ_bshd + base + col) =
                __float22bfloat162_rn(make_float2(q0 * cr + q1 * sr, -q0 * sr + q1 * cr));
        }
    }
}
