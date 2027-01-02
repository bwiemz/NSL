#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused final Phase 4.2 Kernels:
//   1. Kernel 23A: `exempt_grad_accum_norm_final_kernel<bool IS_ACCUM>`
//      - Zero-Alloc in-place BF16 grad accumulation + FP32 norm_sq for ExemptInt8Linear across GA=1,2,4,8!
//      - Eliminates per-microbatch temporary FP32/BF16 [O, I] allocations & 3 PyTorch launches/layer/MB!
//      - 32 B SMEM, ~20 regs, 0 spills, 128-bit float4 / 64-bit uint2 vectorized loads/stores.

template <bool IS_ACCUM>
__global__ __launch_bounds__(256, 4) void exempt_grad_accum_norm_final_kernel(
    const float* __restrict__ dw_f32,
    __nv_bfloat16* __restrict__ dw_bf16_inout,
    float* __restrict__ d_norm_sq,
    uint64_t n_elems)
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t gid  = (uint64_t)blockIdx.x * 256ULL + (uint64_t)tid;
    const uint64_t gstr = (uint64_t)gridDim.x * 256ULL;

    float loc_sq = 0.0f;
    const bool aligned = ((((uintptr_t)dw_f32) & 15ULL) == 0ULL) &&
                         ((((uintptr_t)dw_bf16_inout) & 7ULL) == 0ULL);

    if (aligned) {
        const uint64_t n4 = n_elems >> 2;
        const float4* gp = reinterpret_cast<const float4*>(dw_f32);
        uint2* bp        = reinterpret_cast<uint2*>(dw_bf16_inout);
        for (uint64_t i = gid; i < n4; i += gstr) {
            float4 g = gp[i];
            if constexpr (IS_ACCUM) {
                uint2 p = bp[i];
                float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
                float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
                g.x += p0.x; g.y += p0.y; g.z += p1.x; g.w += p1.y;
            }
            loc_sq += g.x * g.x + g.y * g.y + g.z * g.z + g.w * g.w;
            uint2 o;
            *reinterpret_cast<__nv_bfloat162*>(&o.x) = __float22bfloat162_rn(make_float2(g.x, g.y));
            *reinterpret_cast<__nv_bfloat162*>(&o.y) = __float22bfloat162_rn(make_float2(g.z, g.w));
            bp[i] = o;
        }
        for (uint64_t i = (n4 << 2) + gid; i < n_elems; i += gstr) {
            float g = dw_f32[i];
            if constexpr (IS_ACCUM) g += __bfloat162float(dw_bf16_inout[i]);
            loc_sq += g * g;
            dw_bf16_inout[i] = __float2bfloat16_rn(g);
        }
    } else {
        for (uint64_t i = gid; i < n_elems; i += gstr) {
            float g = dw_f32[i];
            if constexpr (IS_ACCUM) g += __bfloat162float(dw_bf16_inout[i]);
            loc_sq += g * g;
            dw_bf16_inout[i] = __float2bfloat16_rn(g);
        }
    }

    loc_sq = warp_sum_32(loc_sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = loc_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w];
        d_norm_sq[blockIdx.x] = tot;
    }
}
