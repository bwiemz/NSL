#pragma once
// SM120 (RTX PRO 4500 Blackwell) Track B — Fused v16 Core Kernel
//   - Kernel 13A: os4_dequant_transpose_rht16_final_kernel
//       Replaces `os4_dequant -> .t().contiguous() -> rht16_rows` (3 kernels + 2 full [O, K] BF16
//       GDDR7 round-trips) in Sub4BitLinearFunction.backward with ONE 8.3 KB SMEM kernel!
//       Tile: 64 rows (O) x 64 cols (K), zero-bank-conflict BF16 smem[64][66] (stride=33 banks),
//       reg-LUT __shfl_sync, 4-stage warp RHT-16 along transposed O-dimension, 128-bit STG.E.128 to W_t_rot [K, O].

__global__ __launch_bounds__(256, 4) void os4_dequant_transpose_rht16_final_kernel(
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ w_scale_fp16,
    const float* __restrict__ d_nf4,
    __nv_bfloat16* __restrict__ w_t_rot_out, // [K, O] contiguous BF16
    int O, int K)
{
    alignas(16) __shared__ __nv_bfloat16 smem[64][66];

    int bx, by;
    swizzle_cta_m4_final(bx, by);
    const int k0 = bx * 64;
    const int o0 = by * 64;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int hw_base = lane & 16;
    const int n_k_blks = K >> 5; // K % 32 == 0 guaranteed for OS4_B32_16

    // Register-resident 16-entry OS4_B32_16 LUT (0 SMEM bank conflicts!)
    const float lut_val = __ldg(d_nf4 + (lane & 15));

    // Phase 1: Decode 64 rows (O) x 64 cols (K) from OS4_B32_16 -> smem[64][65]
    // Each warp handles 8 rows x 2 blk-32 (64 cols)
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const int r_loc = warp * 8 + rr;
        const int o_g   = o0 + r_loc;
        #pragma unroll
        for (int b_loc = 0; b_loc < 2; ++b_loc) {
            const int c_loc = b_loc * 32 + lane;
            const int k_g   = k0 + c_loc;
            int code = 0;
            float sc = 0.0f;
            const bool valid = (o_g < O) && (k_g < K);
            if (valid) {
                const uint64_t blk = (uint64_t)o_g * (uint64_t)n_k_blks + (uint64_t)(k_g >> 5);
                const uint8_t byte_v = w_packed[blk * 16ULL + (uint64_t)(lane >> 1)];
                code = (byte_v >> ((lane & 1) << 2)) & 0x0Fu;
                sc = __half2float(w_scale_fp16[blk]);
            }
            const float w = __shfl_sync(0xFFFFFFFFu, lut_val, hw_base | code) * sc;
            smem[r_loc][c_loc] = valid ? __float2bfloat16_rn(w) : __float2bfloat16(0.0f);
        }
    }

    __syncthreads();

    // Phase 2: Read transposed column c_loc (= K row), apply 4-stage half-warp RHT-16 along O,
    // pack 8 BF16s into uint4, and write coalesced 128-bit STG.E.128 to W_t_rot [K, O]!
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const int c_loc = warp * 8 + rr;
        const int k_g   = k0 + c_loc;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int o_loc = h * 32 + lane;
            float wr = __bfloat162float(smem[o_loc][c_loc]);
            if ((0x2D46u >> (lane & 15)) & 1u) wr = -wr;
            #pragma unroll
            for (int d = 1; d <= 8; d <<= 1) {
                float peer = __shfl_xor_sync(0xFFFFFFFFu, wr, d);
                wr = (lane & d) ? (peer - wr) : (wr + peer);
            }
            __nv_bfloat16 bf = __float2bfloat16_rn(wr * 0.25f);

            uint32_t u16_lo = (uint32_t)(*reinterpret_cast<const uint16_t*>(&bf));
            uint32_t u16_hi = __shfl_down_sync(0xFFFFFFFFu, u16_lo, 1);
            uint32_t p32    = u16_lo | (u16_hi << 16);
            uint4 v4;
            v4.x = p32;
            v4.y = __shfl_down_sync(0xFFFFFFFFu, p32, 2);
            v4.z = __shfl_down_sync(0xFFFFFFFFu, p32, 4);
            v4.w = __shfl_down_sync(0xFFFFFFFFu, p32, 6);
            const int o_g = o0 + o_loc;
            if ((lane & 7) == 0 && k_g < K && o_g < O) {
                *reinterpret_cast<uint4*>(w_t_rot_out + (size_t)k_g * (size_t)O + (size_t)o_g) = v4;
            }
        }
    }
}
