//! # nsl-runtime — the NSL static runtime library
//!
//! This crate compiles to a static library that is linked into every compiled
//! NSL program. The Cranelift-generated code calls into it across a C ABI
//! (`extern "C"`) boundary, so a large fraction of the public surface is raw
//! pointer functions rather than safe Rust.
//!
//! ## FFI safety contract
//!
//! The `#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::missing_safety_doc)]`
//! at the bottom of this comment is deliberate: every `extern "C"` entry point
//! takes raw pointers and would otherwise need an individual `unsafe` marker
//! and `# Safety` section. Rather than repeat that boilerplate on hundreds of
//! call sites, the contract that **all** runtime FFI functions uphold is stated
//! once, here, and individual modules document deviations:
//!
//! - **Ownership:** unless a function's name or docs say otherwise, pointers
//!   passed in are *borrowed* for the duration of the call only; the runtime
//!   does not take ownership and does not free them. Functions that allocate
//!   return a pointer the caller must release with the matching `*_free`.
//! - **Nullability:** input pointers must be non-null and properly aligned for
//!   their element type unless explicitly documented as nullable. Passing null
//!   or a misaligned pointer is undefined behavior.
//! - **Lifetimes:** returned pointers are valid until the corresponding free /
//!   reset call, or until the owning arena is dropped. They must not outlive
//!   the runtime objects they reference.
//! - **Alignment & layout:** tensor data pointers must point at buffers laid
//!   out as the compiler expects (contiguous, element-type aligned). The
//!   compiler (`nsl-codegen`) and this crate are the two halves of one ABI;
//!   they must be built from the same source revision.
//! - **Error behavior:** FFI functions report failure through documented
//!   sentinel return values (e.g. null pointers, negative counts) rather than
//!   panicking across the ABI boundary. Panics are treated as aborts.
//!
//! Fuzz / property tests for the boundary live in `src/fuzz.rs` (cfg(test)).
//!
//! ## Module organization
//!
//! Modules are declared at the crate root (keeping `nsl_runtime::foo` paths
//! stable) and are also grouped under subsystem facade namespaces — see the
//! [`builtins`], [`training`], [`quantization`], [`attention`], [`dataio`],
//! [`inference`], [`distributed`], [`finetune`], [`observability`], [`ffi`],
//! and [`experimental`] modules at the end of this file, plus the feature-gated
//! [`interop`] facade. See `ARCHITECTURE.md` for details.

// Clippy lints we accept as-is at the crate level:
//
// - `not_unsafe_ptr_arg_deref` / `missing_safety_doc`: this crate is the C ABI
//   boundary for Cranelift-emitted code. Every public function takes raw
//   pointers; the safety invariants are documented module-by-module in the
//   compiler/runtime contract, not per-function. Marking each entry point
//   `unsafe` would require touching every Cranelift call site.
// - `doc_overindented_list_items` / `doc_lazy_continuation`: pedantic doc
//   formatting lints new in clippy 1.95 that fire on preexisting ASCII
//   diagrams and continuation lines.
// - `needless_range_loop`: indexed loops with `i` are intentional where the
//   index itself feeds into other buffers in lock-step.
// - `manual_checked_ops` (clippy 1.95+): explicit `if divisor == 0` guards
//   are clearer than `.checked_div(...).unwrap_or(...)` at these call sites.
//   `unknown_lints` is listed first so that compilers older than 1.95 don't
//   error on the unrecognised lint name under `-D warnings`.
#![allow(
    unknown_lints,
    clippy::not_unsafe_ptr_arg_deref,
    clippy::missing_safety_doc,
    clippy::manual_checked_ops,
    clippy::doc_overindented_list_items,
    clippy::doc_lazy_continuation,
    clippy::needless_range_loop
)]

pub mod health;
pub mod profiler;
pub mod print;
pub mod power;
pub mod memory;
pub mod list;
pub mod string;
pub mod string_ops;
pub mod io;
pub mod dict;
pub mod range;
pub mod hof;
pub mod value;
pub mod math;
pub mod assert;
pub mod file_io;
pub mod args;
pub mod events;
pub mod log;
pub mod fatal;
mod abi_check;
pub mod tensor;
pub(crate) mod cpu;
mod par;
pub(crate) mod cuda;
/// MXFP8 GEMM building blocks (E4M3 + per-32 UE8M0 scales through cublasLt).
#[cfg(feature = "cuda")]
pub mod mxfp8;

// Doc-hidden re-exports for cross-crate integration tests
// (see crates/nsl-codegen/tests/csha_cuda_launch_*). Keeping the cuda
// module pub(crate) otherwise avoids leaking the driver API.
#[doc(hidden)]
pub use cuda::{
    nsl_cuda_init,
    nsl_test_cuda_alloc, nsl_test_cuda_free,
    nsl_test_cuda_h2d, nsl_test_cuda_d2h,
    nsl_test_cuda_jit_log,
};
#[doc(hidden)]
#[cfg(feature = "cuda")]
pub use cuda::strided_copy::nsl_test_strided_copy_arm_launches;

// Roadmap A2 step 7: the runtime used to re-export doc-hidden hooks here
// so a parity test could compare its embedded cast PTX against the codegen
// emitter's. Both the copy and the test are gone — the cast kernels are
// built from `nsl_kir::kernels::cast` — and so is the facade.

// G3 fused linear-CE FFIs exposed for cross-crate integration tests.
#[doc(hidden)]
pub use fused_linear_ce::{
    nsl_fused_linear_ce_forward,
    nsl_fused_linear_ce_forward_large,
    nsl_fused_linear_ce_backward,
    nsl_fused_linear_ce_forward_gemm,
    nsl_fused_linear_ce_backward_gemm,
};

// CPKD fused KL-CE FFIs exposed for the GPU numerical validation test
// (`nsl-codegen/tests/cpkd_fused_kl_ce_numerical.rs`).
#[doc(hidden)]
pub use fused_kl_ce::{nsl_fused_kl_ce_backward, nsl_fused_kl_ce_forward};

// CSHA Tier B.1 pre-pass PTX modules (exposed for the GPU validation
// tests in `tests/tier_b1_prepass_gpu.rs`; the orchestration FFI uses
// them internally via `cuda::tier_b1_prepass::launch_*`).
#[doc(hidden)]
#[cfg(feature = "cuda")]
pub use cuda::tier_b1_prepass::{csha_tier_b1_prepass_w_ptx, csha_tier_b1_prepass_x_ptx};

// Test-only re-export: the KV-cache E4M3 dequant module, run on the CTA
// interpreter by `tests/fp8_e4m3_dequant_interp.rs` (no GPU needed).
#[doc(hidden)]
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
pub use cuda::fused_kernels::dequant_fp8_e4m3_f32_ptx;

// Test-only re-export: SM version query for dispatcher tests.
#[cfg(feature = "test-hooks")]
pub use cuda::test_detect_sm_version;

// Test-only re-export: forces the item-9 batch-collapse dispatch decision so
// `tests/matmul_batch_collapse.rs` can drive both arms from one process.
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
pub use cuda::test_set_batch_collapse_disabled;

// Test-only re-export: explicit device sync, required by any test that TIMES
// GPU work (`sync_after_kernel` is a no-op without NSL_CUDA_SYNC=1).
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
pub use cuda::test_cuda_device_synchronize;

// Test-only re-export: forces the opt-in OP_T transposed-operand dispatch,
// which is OFF by default because measurement showed it loses on wide GEMMs.
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
pub use cuda::test_set_transpose_views;

// Test-only re-export: bf16 weight-cast cache observability, so the gate can
// assert hits/recasts against the REAL registration path (the fused AdamW
// extern) rather than a parallel test-only one.
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
pub use cuda::{test_bf16_cast_cache_reset, test_bf16_cast_cache_stats};
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
pub use cuda::{test_lce_logits_probe, test_lt_matmul_reset, test_lt_matmul_stats, test_lt_matmul_tf32_stats, test_storage_copy_regional_count};
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
pub use cuda::{test_kernel_launch_census_arm, test_kernel_launch_count};
// Test-only re-export: the fused RMSNorm backward and the three-kernel gamma
// gradient at a caller-chosen chunking (bit-identity gates, timing).
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
pub use cuda::{test_rmsnorm_backward_fused_chunked, test_rmsnorm_dgamma_chunked};

// Compile-time GPU-database lookup key for nsl-codegen (None on GPU-less
// machines / non-cuda builds — non-panicking by design).
pub use cuda::cuda_device_name;
// Driver-reported device identity for the @autotune cache key (item 10).
pub use cuda::{cuda_device_identity, CudaDeviceIdentity, CUDA_SUPPORT_COMPILED};

pub mod autodiff;
pub mod checkpoint;
pub mod inspect;
pub mod host_profile;
/// Milestone C p2 Stage-2B/2C: the placed transient arena.
pub mod device_region;
pub mod transient_arena;
pub mod tokenizer;
pub mod tokenizer_bpe;
pub mod tokenizer_fast;
pub mod quantize;
pub mod fp8;
pub mod awq;
pub mod fase_bc;
pub mod fase_step;
pub mod accum_fresh;
pub mod optim_groups;
pub mod muon;
pub mod muon_batch;
/// The CUDA engine's entry point at the crate root, so `nsl_muon_step_batch`
/// has one path under both feature sets (the ABI table names it).
#[cfg(feature = "cuda")]
pub use muon_batch::nsl_muon_step_batch;
/// Non-CUDA stub: `--muon-batch-ns` is a GPU perf opt-in; a CPU-only build
/// reaching it is a hard precondition failure, not a silent fallback.
#[cfg(not(feature = "cuda"))]
#[unsafe(no_mangle)]
pub extern "C" fn nsl_muon_step_batch(
    _params: i64,
    _grads: i64,
    _m: i64,
    _routes: i64,
    _lr: f64,
    _momentum: f64,
    _weight_decay: f64,
    _nesterov: i64,
    _ns_steps: f64,
) {
    crate::nsl_log!(ERROR, "nsl", "nsl: --muon-batch-ns requires a CUDA-enabled build/GPU");
    std::process::abort();
}
pub mod muon_prof;

pub mod sr_bf16;
// bf16 parameter storage on the normal schedule (`param_dtype=`).
pub mod param_storage;
pub mod rope;
pub mod storage_dt;
// Fused SwiGLU (source AD's `swiglu` op and its adjoint).
pub mod swiglu;
// The pre-norm residual add and its RMSNorm in one launch (round-2 item 6).
pub mod residual_norm;
pub mod csla_stat;
pub mod grad_integrity;
pub mod weight_stream;
/// Item 3: cross-checks the compiled ParameterPlan against the three
/// residency tables (`weight_stream` / `zero` / `sr_bf16`) at run time.
pub mod param_plan;
pub use awq::{nsl_calib_write_sidecar, AwqProjectionDescriptor, WggoLayerDescriptor};
pub mod gptq;

// Calibration-data loader: .bin and .safetensors dispatch (unconditional)
pub mod calibration_data;
pub use calibration_data::{
    nsl_calibration_load, nsl_calibration_batch_at,
    nsl_calibration_count, nsl_calibration_free,
};

// M18b: Interop modules (feature-gated)
#[cfg(feature = "interop")]
pub mod safetensors_io;
#[cfg(feature = "interop")]
pub mod huggingface;
#[cfg(feature = "interop")]
pub mod weight_map;
#[cfg(feature = "interop")]
pub mod trace;
#[cfg(feature = "interop")]
pub mod onnx;
#[cfg(feature = "interop")]
pub mod onnx_proto;
#[cfg(feature = "onnx-rt-op")]
pub mod onnx_rt_op;

// Stubs for interop FFI symbols when feature is disabled.
// The codegen always declares these as external imports, so the linker
// needs them even if the program never calls interop functions.
#[cfg(not(feature = "interop"))]
pub(crate) mod interop_stubs;

pub mod sampling;
pub mod rng_state;
pub mod data_source;
pub mod packing;
pub mod dataloader;
pub mod weight_provider;
pub mod weights_file;
pub mod paged_kv;
pub mod profiling;
pub mod kernel_profiler;
pub mod flash_attention;
pub mod sdpa_gqa;
#[cfg(feature = "cuda")]
pub(crate) mod attention_tc;
#[cfg(feature = "cuda")]
pub(crate) mod attn_layout;
pub mod pca_tier_b_runtime;
pub mod pca_rope_runtime;
pub mod serving;
pub mod tensor_parallel;
pub mod moe;
pub mod speculative;
pub mod context_parallel;
pub mod slab;
pub mod disaggregated;
pub mod elastic;
pub mod kv_compress;
pub mod grammar;
pub mod token_alignment;
pub mod grad_context;
pub mod vmap_runtime;
pub mod backward_context;
pub mod pipeline;
pub mod data;
pub mod zero;
pub mod tensor_trace;
pub mod trace_diff;
pub mod deterministic_ops;
pub mod matmul_config;
pub mod env_record;
pub mod exec_fingerprint;
pub mod train_config_record;
pub mod multimodal;
pub mod cfie;
pub mod cpdt;

// WRGA B.3 Task 4: fused LoRA/IA³ adapter FFIs
pub mod fused_adapter;

// G3: Fused linear + cross-entropy kernel (separator-skip v1)
pub mod fused_linear_ce;

// CPKD: fused KL-CE distillation loss (teacher+student LM heads + KL + CE in one kernel)
pub mod fused_kl_ce;

// M62: Legacy Interop — DLPack bridge + C API
pub mod dlpack;
pub mod c_api;

#[cfg(test)]
mod fuzz;

// ===========================================================================
// Subsystem facade namespaces
//
// These re-export the modules above under architecture-oriented namespaces so
// the FFI/runtime surface is navigable. The crate-root paths remain available
// for backward compatibility; new code is encouraged to import via the facades.
// `cpu`/`cuda` are intentionally excluded (kept `pub(crate)` to avoid leaking
// the device driver API).
// ===========================================================================

// Facade names are chosen to avoid colliding with real crate-root modules
// (`autodiff`, `data`, `serving`) and with the `core` extern-prelude
// crate.

/// Language builtins and the base runtime: scalars, strings, containers,
/// tensors, memory, and process I/O.
pub mod builtins {
    pub use crate::{
        args, assert, dict, file_io, hof, io, list, math, memory, power, print,
        range, slab, string, string_ops, tensor,
    };
}

/// Automatic differentiation and training-time runtime support.
pub mod training {
    pub use crate::{
        autodiff, backward_context, checkpoint, fused_linear_ce, grad_context,
        vmap_runtime, zero,
    };
}

/// Quantization and reduced-precision execution.
pub mod quantization {
    pub use crate::{awq, fase_bc, fp8, gptq, packing, quantize};
}

/// Attention runtime kernels.
pub mod attention {
    pub use crate::{flash_attention, pca_rope_runtime, pca_tier_b_runtime};
}

/// Data loading, tokenization, sampling, and calibration ingest.
pub mod dataio {
    pub use crate::{
        calibration_data, data, data_source, dataloader, grammar, sampling,
        token_alignment, tokenizer,
    };
}

/// Inference serving: paged KV cache, speculative decoding, disaggregation,
/// elasticity, and KV compression.
pub mod inference {
    pub use crate::{
        disaggregated, elastic, kv_compress, paged_kv, serving, speculative,
    };
}

/// Distributed execution and parallelism strategies.
pub mod distributed {
    pub use crate::{context_parallel, moe, pipeline, tensor_parallel};
}

/// Parameter-efficient fine-tuning adapters (LoRA / IA³ / gated-LoRA).
pub mod finetune {
    pub use crate::fused_adapter;
}

/// Observability: profiling, tensor tracing, health monitoring, and
/// deterministic-op verification.
pub mod observability {
    pub use crate::{
        deterministic_ops, health, inspect, kernel_profiler, profiler, profiling,
        tensor_trace, trace_diff,
    };
}

/// Foreign-function / framework interop that is always compiled in: the DLPack
/// bridge, the legacy C API, and weight provisioning.
pub mod ffi {
    pub use crate::{c_api, dlpack, weight_provider};
}

/// Optional framework interop (enabled with the `interop` feature):
/// safetensors, Hugging Face, ONNX, and weight-map bridges.
#[cfg(feature = "interop")]
pub mod interop {
    pub use crate::{huggingface, onnx, onnx_proto, safetensors_io, trace, weight_map};
}

/// Experimental research subsystems. **APIs here are unstable** and may change
/// or be removed between releases.
pub mod experimental {
    pub use crate::{cfie, cpdt, multimodal};
}
