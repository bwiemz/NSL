#![allow(dead_code, unused_imports, unused_variables, clippy::all)]
#![cfg(feature = "cuda")]

#[path = "gpu_suite/flash_attention_backward_gpu.rs"]
mod flash_attention_backward_gpu;
#[path = "gpu_suite/flash_attention_gqa_backward_gpu.rs"]
mod flash_attention_gqa_backward_gpu;
#[path = "gpu_suite/fused_linear_ce_bf16_numerical.rs"]
mod fused_linear_ce_bf16_numerical;
#[path = "gpu_suite/fused_linear_ce_bf16_v49152_numerical.rs"]
mod fused_linear_ce_bf16_v49152_numerical;
#[path = "gpu_suite/fused_linear_ce_fp16_numerical.rs"]
mod fused_linear_ce_fp16_numerical;
#[path = "gpu_suite/fused_linear_ce_fp16_v49152_numerical.rs"]
mod fused_linear_ce_fp16_v49152_numerical;
#[path = "gpu_suite/fused_linear_ce_gemm_numerical.rs"]
mod fused_linear_ce_gemm_numerical;
#[path = "gpu_suite/fused_linear_ce_large_vocab_numerical.rs"]
mod fused_linear_ce_large_vocab_numerical;
#[path = "gpu_suite/fused_linear_ce_numerical.rs"]
mod fused_linear_ce_numerical;
#[path = "gpu_suite/fused_linear_ce_perf_probe.rs"]
mod fused_linear_ce_perf_probe;
#[path = "gpu_suite/matmul_mma_single_mma_e2e.rs"]
mod matmul_mma_single_mma_e2e;
#[path = "gpu_suite/track_b_head_dim_128_repro.rs"]
mod track_b_head_dim_128_repro;
