#![allow(dead_code, unused_imports, unused_variables, clippy::all)]
#![cfg(any(feature = "experimental-all", feature = "bench-internal"))]

#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "experimental_suite/accum_fresh_gpu.rs"]
mod accum_fresh_gpu;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "experimental_suite/lce_grad_in_forward_gpu.rs"]
mod lce_grad_in_forward_gpu;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "experimental_suite/matmul_bf16_cast_cache.rs"]
mod matmul_bf16_cast_cache;
#[path = "experimental_suite/moe_dispatch_v1_gating_weights.rs"]
mod moe_dispatch_v1_gating_weights;
#[path = "experimental_suite/moe_dispatch_v2_real_ffn.rs"]
mod moe_dispatch_v2_real_ffn;
#[path = "experimental_suite/moe_dispatch_v3_paper_faithful_ffn.rs"]
mod moe_dispatch_v3_paper_faithful_ffn;
#[path = "experimental_suite/moe_dispatch_v4_swiglu.rs"]
mod moe_dispatch_v4_swiglu;
#[path = "experimental_suite/pca_rope_ffi_sentinel.rs"]
mod pca_rope_ffi_sentinel;
#[path = "experimental_suite/pca_tier_b_dispatch.rs"]
mod pca_tier_b_dispatch;
#[cfg(feature = "bench-internal")]
#[path = "experimental_suite/pca_tier_b_ffi_sentinel.rs"]
mod pca_tier_b_ffi_sentinel;
