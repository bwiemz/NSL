#![allow(dead_code, unused_imports, unused_variables, clippy::all)]
#![cfg(feature = "test-helpers")]

#[path = "test_helpers_suite/fp8_source_ad_refusal.rs"]
mod fp8_source_ad_refusal;
#[path = "test_helpers_suite/fused_linear_ce_precision_cast_lowering.rs"]
mod fused_linear_ce_precision_cast_lowering;
#[path = "test_helpers_suite/fused_lm_ce_activation_end_to_end.rs"]
mod fused_lm_ce_activation_end_to_end;
#[path = "test_helpers_suite/fused_lm_ce_decorator_vs_explicit_call_equivalence.rs"]
mod fused_lm_ce_decorator_vs_explicit_call_equivalence;
#[path = "test_helpers_suite/fused_lm_ce_e2e_bf16_activation.rs"]
mod fused_lm_ce_e2e_bf16_activation;
#[path = "test_helpers_suite/fused_lm_ce_e2e_fp16_activation.rs"]
mod fused_lm_ce_e2e_fp16_activation;
#[path = "test_helpers_suite/grad_integrity_unresolved_input.rs"]
mod grad_integrity_unresolved_input;
#[path = "test_helpers_suite/health_codegen.rs"]
mod health_codegen;
#[path = "test_helpers_suite/profile_hook_emission.rs"]
mod profile_hook_emission;
#[path = "test_helpers_suite/profile_kernels_pre_pass.rs"]
mod profile_kernels_pre_pass;
#[path = "test_helpers_suite/profile_source_fallback.rs"]
mod profile_source_fallback;
#[path = "test_helpers_suite/sinks_v1_backward_refusal.rs"]
mod sinks_v1_backward_refusal;
#[path = "test_helpers_suite/sinks_v1_smem_budget.rs"]
mod sinks_v1_smem_budget;
#[path = "test_helpers_suite/sinks_v1a_byte_identity.rs"]
mod sinks_v1a_byte_identity;
