#![allow(dead_code, unused_imports, unused_variables, clippy::all)]
#![cfg(feature = "cuda")]

#[path = "gpu_suite/add_rmsnorm_gpu.rs"]
mod add_rmsnorm_gpu;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/bf16_storage_copy_gpu.rs"]
mod bf16_storage_copy_gpu;
#[path = "gpu_suite/bf16_storage_gemm_gpu.rs"]
mod bf16_storage_gemm_gpu;
#[path = "gpu_suite/bf16_storage_kernels_gpu.rs"]
mod bf16_storage_kernels_gpu;
#[path = "gpu_suite/cuda_clock.rs"]
mod cuda_clock;
#[path = "gpu_suite/embedding_iota_positions_gpu.rs"]
mod embedding_iota_positions_gpu;
#[path = "gpu_suite/fp8_gpu_device_guard.rs"]
mod fp8_gpu_device_guard;
#[path = "gpu_suite/gpu_dtype_refusal.rs"]
mod gpu_dtype_refusal;
#[path = "gpu_suite/gpu_equal_len_broadcast.rs"]
mod gpu_equal_len_broadcast;
#[path = "gpu_suite/gpu_maxpool2d_argmax_readback.rs"]
mod gpu_maxpool2d_argmax_readback;
#[path = "gpu_suite/gpu_strided_copy_run_parity.rs"]
mod gpu_strided_copy_run_parity;
#[path = "gpu_suite/gpu_strided_view_ops.rs"]
mod gpu_strided_view_ops;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/hwcert_kir_numerics_gpu.rs"]
mod hwcert_kir_numerics_gpu;
#[path = "gpu_suite/kernel_launch_tensors_gpu.rs"]
mod kernel_launch_tensors_gpu;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/matmul_acc_bf16_mode_gpu.rs"]
mod matmul_acc_bf16_mode_gpu;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/matmul_acc_gpu.rs"]
mod matmul_acc_gpu;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/matmul_batch_collapse.rs"]
mod matmul_batch_collapse;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/matmul_bf16_lt.rs"]
mod matmul_bf16_lt;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/matmul_bf16_mode.rs"]
mod matmul_bf16_mode;
#[path = "gpu_suite/matmul_bf16_operand_rounding.rs"]
mod matmul_bf16_operand_rounding;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/matmul_cublas_equivalence.rs"]
mod matmul_cublas_equivalence;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/matmul_cublas_tf32_default_sanity.rs"]
mod matmul_cublas_tf32_default_sanity;
#[path = "gpu_suite/matmul_dispatch_under_tf32.rs"]
mod matmul_dispatch_under_tf32;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/matmul_tf32_lt.rs"]
mod matmul_tf32_lt;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/matmul_tf32_mode.rs"]
mod matmul_tf32_mode;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/matmul_transposed_operand.rs"]
mod matmul_transposed_operand;
#[path = "gpu_suite/mul_scalar_gpu.rs"]
mod mul_scalar_gpu;
#[path = "gpu_suite/mx_quant_gpu.rs"]
mod mx_quant_gpu;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/mx_route_gpu.rs"]
mod mx_route_gpu;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/os4_kernel_parity_gpu.rs"]
mod os4_kernel_parity_gpu;
#[path = "gpu_suite/precision_cast_gpu_dispatch.rs"]
mod precision_cast_gpu_dispatch;
#[path = "gpu_suite/quantize_gpu_device.rs"]
mod quantize_gpu_device;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/rmsnorm_backward_fused_gpu.rs"]
mod rmsnorm_backward_fused_gpu;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "gpu_suite/rmsnorm_dgamma_backward_gpu.rs"]
mod rmsnorm_dgamma_backward_gpu;
#[path = "gpu_suite/rmsnorm_dx_backward_gpu.rs"]
mod rmsnorm_dx_backward_gpu;
#[path = "gpu_suite/rope_fused_gpu.rs"]
mod rope_fused_gpu;
#[path = "gpu_suite/sr_bf16_parity.rs"]
mod sr_bf16_parity;
#[path = "gpu_suite/swiglu_fused_gpu.rs"]
mod swiglu_fused_gpu;
#[path = "gpu_suite/swiglu_round_silu_gpu.rs"]
mod swiglu_round_silu_gpu;
#[path = "gpu_suite/transfer_preserves_dtype_gpu.rs"]
mod transfer_preserves_dtype_gpu;
#[path = "gpu_suite/wgrad_accum_fused.rs"]
mod wgrad_accum_fused;
#[path = "gpu_suite/zero_grad_gpu.rs"]
mod zero_grad_gpu;
