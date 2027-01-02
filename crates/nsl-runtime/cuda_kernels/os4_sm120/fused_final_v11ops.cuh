#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v11 Core Kernels
//   - Kernel 11A: tied_int8_embed_fwd_final_kernel<IdT> (zero-temp gather + INT8/64 FP16 dequant, 0 SMEM)
//   - Kernel 11B: embed_chunk_accum_int8_blk64_final_kernel<IS_ACCUM> (in-place v0..v1 Reflected SR + VarSub)
//   - Kernel 11C: ce_final_loss_final_kernel (single-CTA exact mean(lse - target_logits), 0 syncs)
//   - Kernel 11D: cast_f32_to_bf16_vec_final_kernel (128-bit float4 -> 64-bit bf16x4)

template <typename IdT>
__global__ __launch_bounds__(256, 4) void tied_int8_embed_fwd_final_kernel(
    const IdT* __restrict__ input_ids,
    const int8_t* __restrict__ w_int8,
    const __half* __restrict__ w_scale_fp16,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int V, int D)
{
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int64_t vid = (int64_t)input_ids[t];
    const bool valid  = (vid >= 0 && vid < (int64_t)V);

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb   = D >> 6;
    constexpr float kInv167 = 1.0f / 127.0f;

    __nv_bfloat16* dst_row = out_bf16 + (size_t)t * (size_t)D;
    const int8_t*  src_row = valid ? (w_int8 + (size_t)vid * (size_t)D) : nullptr;
    const __half*  sc_row  = valid ? (w_scale_fp16 + (size_t)vid * (size_t)nb) : nullptr;

    for (int b = warp; b < nb; b += 8) {
        const int col0 = (b << 6) + (lane * 2);
        float v0 = 0.0f, v1 = 0.0f;
        if (valid) {
            const float sc = __half2float(sc_row[b]);
            v0 = ((float)src_row[col0]     * kInv167) * sc;
            v1 = ((float)src_row[col0 + 1] * kInv167) * sc;
        }
        __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(v0, v1));
        uint32_t p32 = *reinterpret_cast<const uint32_t*>(&b2);
        uint4 v4;
        v4.x = p32;
        v4.y = __shfl_down_sync(0xFFFFFFFFu, p32, 1);
        v4.z = __shfl_down_sync(0xFFFFFFFFu, p32, 2);
        v4.w = __shfl_down_sync(0xFFFFFFFFu, p32, 3);
        if ((lane & 3) == 0) {
            *reinterpret_cast<uint4*>(dst_row + col0) = v4;
        }
    }
}

template <bool IS_ACCUM>
__global__ __launch_bounds__(256, 4) void embed_chunk_accum_int8_blk64_final_kernel(
    const float* __restrict__ dw_v_buf,     // [v_len, D] contiguous FP32
    int8_t* __restrict__ g_int8_slice,      // [v_len, D] contiguous INT8 (at &g_int8[v0])
    __nv_bfloat16* __restrict__ g_sc_slice, // [v_len, nb] contiguous BF16 (at &g_sc[v0])
    float* __restrict__ d_var_sq_part,      // [gridDim.x] deterministic per-CTA partial sum (0 atomics!)
    int v_len, int D,
    uint32_t pair_seed, int is_odd,
    const uint32_t* __restrict__ d_rng_step,
    const float* __restrict__ d_scale_a = nullptr,
    const float* __restrict__ d_scale_b = nullptr)
{
    const uint32_t step_xor = (d_rng_step != nullptr) ? ((*d_rng_step) * 0x9E3779B9u) : 0u;
    pair_seed ^= step_xor;
    const float dw_scale = (d_scale_a != nullptr && d_scale_b != nullptr) ? ((*d_scale_a) * (*d_scale_b)) : 1.0f;
    const int tid        = (int)threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int nb         = D >> 6;
    const uint64_t n_blks = (uint64_t)v_len * (uint64_t)nb;
    const uint64_t start  = (uint64_t)blockIdx.x * 8ULL + (uint64_t)warp;
    const uint64_t stride = (uint64_t)gridDim.x * 8ULL;
    constexpr float kInv167 = 1.0f / 127.0f;

    float err_acc = 0.0f;

    for (uint64_t blk = start; blk < n_blks; blk += stride) {
        const uint64_t e0 = (blk << 6) + (uint64_t)(lane * 2);
        float2 dw2 = *reinterpret_cast<const float2*>(dw_v_buf + e0);
        float cand0 = dw2.x * dw_scale;
        float cand1 = dw2.y * dw_scale;

        if constexpr (IS_ACCUM) {
            const float prev_step = __fmul_rn(__bfloat162float(g_sc_slice[blk]), kInv167);
            cand0 = __fadd_rn(__fmul_rn((float)g_int8_slice[e0],     prev_step), cand0);
            cand1 = __fadd_rn(__fmul_rn((float)g_int8_slice[e0 + 1], prev_step), cand1);
        }

        const float amax64 = warp_max_32(fmaxf(fabsf(cand0), fabsf(cand1)));
        const __nv_bfloat16 sc_new = ceil_bf16_scale_dev(amax64);
        const float eff     = __bfloat162float(sc_new);
        const float inv_eff = (eff > 0.0f) ? __fdiv_rn(127.0f, fmaxf(eff, 1e-38f)) : 0.0f;
        const float deq_step = __fmul_rn(eff, kInv167);

        const float u0 = stateless_reflected_u01_dev((uint32_t)e0,          pair_seed, is_odd);
        const float u1 = stateless_reflected_u01_dev((uint32_t)(e0 + 1ULL), pair_seed, is_odd);
        const float q0 = fminf(fmaxf(floorf(__fadd_rn(__fmul_rn(cand0, inv_eff), u0)), -127.0f), 127.0f);
        const float q1 = fminf(fmaxf(floorf(__fadd_rn(__fmul_rn(cand1, inv_eff), u1)), -127.0f), 127.0f);

        const uint16_t q_pack2 = (uint16_t)((uint8_t)(int8_t)(int)q0)
                               | ((uint16_t)((uint8_t)(int8_t)(int)q1) << 8);
        asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(g_int8_slice + e0), "h"(q_pack2) : "memory");
        if (lane == 0) {
            uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&sc_new);
            asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(g_sc_slice + blk), "h"(sc_u16) : "memory");
        }

        const float d0 = __fsub_rn(cand0, __fmul_rn(q0, deq_step));
        const float d1 = __fsub_rn(cand1, __fmul_rn(q1, deq_step));
        err_acc += d0 * d0 + d1 * d1;
    }

    err_acc = warp_sum_32(err_acc);
    __shared__ float sm_err[8];
    if (lane == 0) sm_err[warp] = err_acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_err[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
        if (lane == 0) d_var_sq_part[blockIdx.x] = v;
    }
}

// v33: 100% deterministic 0-atomic reduction accumulating per-CTA partial sums into *d_embed_var_sq
__global__ __launch_bounds__(256, 1) void embed_var_sq_reduce_add_final_kernel(
    const float* __restrict__ part, int n, float* __restrict__ d_embed_var_sq)
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float acc = 0.0f;
    for (int i = tid; i < n; i += 256) acc += part[i];
    acc = warp_sum_32(acc);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
        if (lane == 0 && v != 0.0f) *d_embed_var_sq += v;
    }
}

__global__ __launch_bounds__(256, 4) void ce_final_loss_final_kernel(
    const float* __restrict__ lse,
    const float* __restrict__ target_logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ out_loss,
    float* __restrict__ out_inv_valid,
    const float* __restrict__ inv_denom_override_opt,
    int T, int V, int64_t ignore_index)
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float acc = 0.0f;
    int cnt   = 0;
    for (int i = tid; i < T; i += 256) {
        const int64_t t = targets[i];
        if (t != ignore_index && t >= 0 && t < (int64_t)V) {
            acc += (lse[i] - target_logits[i]);
            cnt += 1;
        }
    }
    acc = warp_sum_32(acc);
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, d);
    __shared__ float sm[8];
    __shared__ int sm_cnt[8];
    if (lane == 0) { sm[warp] = acc; sm_cnt[warp] = cnt; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        int c   = (lane < 8) ? sm_cnt[lane] : 0;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            c += __shfl_xor_sync(0xFFFFFFFFu, c, d);
        }
        if (lane == 0) {
            if (inv_denom_override_opt != nullptr) {
                const float inv_d = *inv_denom_override_opt;
                *out_loss = (c > 0) ? (v * inv_d) : 0.0f;
                if (out_inv_valid != nullptr) {
                    *out_inv_valid = (c > 0) ? inv_d : 0.0f;
                }
            } else {
                *out_loss = (c > 0) ? (v / (float)c) : 0.0f;
                if (out_inv_valid != nullptr) {
                    *out_inv_valid = (c > 0) ? (1.0f / (float)c) : 0.0f;
                }
            }
        }
    }
}

// v33 P1-2: Zero-sync, 0-atomic per-head valid-token accumulator across GA microbatches (Llama & Forge3D Main+MTP)
__global__ __launch_bounds__(256, 4) void ga_count_valid_accum_final_kernel(
    const int64_t* __restrict__ targets,
    const int32_t* __restrict__ seg_ids_opt,
    int64_t* __restrict__ counts_i64,
    int B, int S, int V, int64_t ignore_index, int is_forge3d)
{
    const int h    = (int)blockIdx.x; // 0 = Llama full or Forge3D main; 1..K_mtp = Forge3D MTP depth k=h
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int64_t cnt = 0;
    if (!is_forge3d) {
        const int64_t total = (int64_t)B * (int64_t)S;
        for (int64_t idx = (int64_t)tid; idx < total; idx += 256LL) {
            const int64_t t = targets[idx];
            if (t != ignore_index && t >= 0 && t < (int64_t)V) cnt += 1;
        }
    } else {
        const int k_offset  = h;
        const int valid_len = S - (k_offset + 1);
        if (valid_len > 0) {
            const int64_t total = (int64_t)B * (int64_t)valid_len;
            for (int64_t idx = (int64_t)tid; idx < total; idx += 256LL) {
                const int b = (int)(idx / (int64_t)valid_len);
                const int t = (int)(idx - (int64_t)b * (int64_t)valid_len);
                const size_t base = (size_t)b * (size_t)S;
                const int64_t tgt = targets[base + (size_t)(t + k_offset + 1)];
                if (tgt != ignore_index && tgt >= 0 && tgt < (int64_t)V) {
                    bool ok = true;
                    if (seg_ids_opt != nullptr) {
                        const int32_t d0 = seg_ids_opt[base + (size_t)t];
                        if (k_offset == 0) {
                            ok = (d0 == seg_ids_opt[base + (size_t)(t + 1)]);
                        } else {
                            ok = (d0 == seg_ids_opt[base + (size_t)(t + k_offset)])
                              && (d0 == seg_ids_opt[base + (size_t)(t + k_offset + 1)]);
                        }
                    }
                    if (ok) cnt += 1;
                }
            }
        }
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, d);
    __shared__ int64_t sm_cnt[8];
    if (lane == 0) sm_cnt[warp] = cnt;
    __syncthreads();
    if (warp == 0) {
        int64_t c = (lane < 8) ? sm_cnt[lane] : 0LL;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) c += __shfl_xor_sync(0xFFFFFFFFu, c, d);
        if (lane == 0) counts_i64[h] += c;
    }
}

__global__ __launch_bounds__(32, 1) void ga_counts_to_inv_final_kernel(
    const int64_t* __restrict__ counts_i64,
    float* __restrict__ inv_out_f32,
    int n_heads)
{
    const int h = (int)threadIdx.x;
    if (h < n_heads) {
        const int64_t c = counts_i64[h];
        inv_out_f32[h] = (c > 0) ? (1.0f / (float)c) : 0.0f;
    }
}

__global__ __launch_bounds__(256, 4) void ce_count_valid_final_kernel(
    const int64_t* __restrict__ targets,
    float* __restrict__ out_inv_valid,
    int T, int V, int64_t ignore_index)
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int cnt = 0;
    for (int i = tid; i < T; i += 256) {
        const int64_t t = targets[i];
        if (t != ignore_index && t >= 0 && t < (int64_t)V) cnt += 1;
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, d);
    __shared__ int sm_cnt[8];
    if (lane == 0) sm_cnt[warp] = cnt;
    __syncthreads();
    if (warp == 0) {
        int c = (lane < 8) ? sm_cnt[lane] : 0;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) c += __shfl_xor_sync(0xFFFFFFFFu, c, d);
        if (lane == 0) *out_inv_valid = (c > 0) ? (1.0f / (float)c) : 0.0f;
    }
}

__global__ __launch_bounds__(256, 4) void cast_f32_to_bf16_vec_final_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint64_t n_elems)
{
    const uint64_t tid    = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * 256ULL;
    const bool aligned = ((((uintptr_t)src) & 15ULL) == 0ULL) && ((((uintptr_t)dst) & 7ULL) == 0ULL);
    if (aligned) {
        const uint64_t n4 = n_elems >> 2;
        const float4* sv = reinterpret_cast<const float4*>(src);
        uint2* dv        = reinterpret_cast<uint2*>(dst);
        for (uint64_t i = tid; i < n4; i += stride) {
            float4 f = sv[i];
            uint2 o;
            *reinterpret_cast<__nv_bfloat162*>(&o.x) = __float22bfloat162_rn(make_float2(f.x, f.y));
            *reinterpret_cast<__nv_bfloat162*>(&o.y) = __float22bfloat162_rn(make_float2(f.z, f.w));
            dv[i] = o;
        }
        const uint64_t tail = n4 << 2;
        for (uint64_t j = tail + tid; j < n_elems; j += stride) {
            dst[j] = __float2bfloat16_rn(src[j]);
        }
    } else {
        for (uint64_t j = tid; j < n_elems; j += stride) {
            dst[j] = __float2bfloat16_rn(src[j]);
        }
    }
}
