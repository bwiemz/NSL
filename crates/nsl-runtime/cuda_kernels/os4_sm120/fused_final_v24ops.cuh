#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused final Phase 4.3 Kernels:
//   1. Deterministic 0-Atomic Partial-Sum Reductions (Restores 100% Bit-Identical Angle 7 `hash_match=True`
//      across BOTH `model.state_dict()` AND `opt.state_dict()`, ZERO extra launches!):
//      - `reduce_rmsnorm_dw_det_final_kernel`: sums `part_dw[0..grid-1, col]` in fixed ascending CTA order
//        and optionally writes BF16 directly (replacing `cast_f32_to_bf16_1d` -> 0 extra launches!).
//      - `reduce_f32_sum_det_final_kernel`: sums `part_sq[0..grid-1]` in fixed ascending CTA order -> scalar!

__global__ __launch_bounds__(256, 4) void reduce_rmsnorm_dw_det_final_kernel(
    const float* __restrict__ part_dw, // [grid, H]
    float* __restrict__ dW_f32_or_null,
    __nv_bfloat16* __restrict__ dW_bf16_or_null,
    int grid, int H)
{
    const int col = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (col >= H) return;
    float acc = 0.0f;
    for (int g = 0; g < grid; ++g) {
        acc += part_dw[(size_t)g * (size_t)H + (size_t)col];
    }
    if (dW_f32_or_null != nullptr) dW_f32_or_null[col] = acc;
    if (dW_bf16_or_null != nullptr) dW_bf16_or_null[col] = __float2bfloat16_rn(acc);
}

__global__ __launch_bounds__(256, 1) void reduce_f32_sum_det_final_kernel(
    const float* __restrict__ part_sq,
    int grid,
    float* __restrict__ out_scalar)
{
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float acc = 0.0f;
    for (int i = tid; i < grid; i += 256) {
        acc += part_sq[i];
    }
    acc = warp_sum_32(acc);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w];
        *out_scalar = tot;
    }
}
