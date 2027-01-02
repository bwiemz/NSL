#![allow(dead_code, unused_imports, unused_variables, clippy::all)]

#[path = "core_suite/activation_contract_static_gate.rs"]
mod activation_contract_static_gate;
#[path = "core_suite/adjoint_id_space_gate.rs"]
mod adjoint_id_space_gate;
#[path = "core_suite/adjoint_primal_id_namespace.rs"]
mod adjoint_primal_id_namespace;
#[path = "core_suite/autotune_cache_identity.rs"]
mod autotune_cache_identity;
#[path = "core_suite/autotune_frozen_db.rs"]
mod autotune_frozen_db;
#[path = "core_suite/block_reduce_kir_equivalence.rs"]
mod block_reduce_kir_equivalence;
#[path = "core_suite/bmm_kir_equivalence.rs"]
mod bmm_kir_equivalence;
#[path = "core_suite/c_header_agreement.rs"]
mod c_header_agreement;
#[path = "core_suite/c_header_compiles.rs"]
mod c_header_compiles;
#[path = "core_suite/c_header_snapshot.rs"]
mod c_header_snapshot;
#[path = "core_suite/ce_bwd_kir_equivalence.rs"]
mod ce_bwd_kir_equivalence;
#[path = "core_suite/checkpoint_cycle11_structural.rs"]
mod checkpoint_cycle11_structural;
#[path = "core_suite/clamp_backward_kir_equivalence.rs"]
mod clamp_backward_kir_equivalence;
#[path = "core_suite/common_nslm_reader_test.rs"]
mod common_nslm_reader_test;
#[path = "core_suite/conv2d_kir_equivalence.rs"]
mod conv2d_kir_equivalence;
#[path = "core_suite/cycle15_backward_prelude_rope.rs"]
mod cycle15_backward_prelude_rope;
#[path = "core_suite/cycle16_g16_1_witnesses.rs"]
mod cycle16_g16_1_witnesses;
#[path = "core_suite/data_movement_kir_equivalence.rs"]
mod data_movement_kir_equivalence;
#[path = "core_suite/det_scatter_kir_equivalence.rs"]
mod det_scatter_kir_equivalence;
#[path = "core_suite/det_sum_kir_equivalence.rs"]
mod det_sum_kir_equivalence;
#[path = "core_suite/dropout_kir_equivalence.rs"]
mod dropout_kir_equivalence;
#[path = "core_suite/dropout_lion_kir_exec_gate.rs"]
mod dropout_lion_kir_exec_gate;
#[path = "core_suite/dropout_regen_kir_equivalence.rs"]
mod dropout_regen_kir_equivalence;
#[path = "core_suite/elementwise_backward_kir_equivalence.rs"]
mod elementwise_backward_kir_equivalence;
#[path = "core_suite/elementwise_binary_kir_equivalence.rs"]
mod elementwise_binary_kir_equivalence;
#[path = "core_suite/elementwise_rn_kir_equivalence.rs"]
mod elementwise_rn_kir_equivalence;
#[path = "core_suite/elementwise_scalar_kir_equivalence.rs"]
mod elementwise_scalar_kir_equivalence;
#[path = "core_suite/elementwise_unary_kir_equivalence.rs"]
mod elementwise_unary_kir_equivalence;
#[path = "core_suite/embedding_bwd_kir_equivalence.rs"]
mod embedding_bwd_kir_equivalence;
#[path = "core_suite/ew_chain_kir_equivalence.rs"]
mod ew_chain_kir_equivalence;
#[path = "core_suite/ew_chain_ptxas.rs"]
mod ew_chain_ptxas;
#[path = "core_suite/export_table_runtime_ffis.rs"]
mod export_table_runtime_ffis;
#[path = "core_suite/exported_symbols_are_dlsym_findable.rs"]
mod exported_symbols_are_dlsym_findable;
#[path = "core_suite/fa_bwd_multiwarp_killswitch.rs"]
mod fa_bwd_multiwarp_killswitch;
#[path = "core_suite/fa_bwd_multiwarp_ptxas.rs"]
mod fa_bwd_multiwarp_ptxas;
#[path = "core_suite/fa_mma_forward_kill_switch.rs"]
mod fa_mma_forward_kill_switch;
#[path = "core_suite/fa_mma_forward_validation.rs"]
mod fa_mma_forward_validation;
#[path = "core_suite/fa_v2_validation.rs"]
mod fa_v2_validation;
#[path = "core_suite/ffi_ownership_drift.rs"]
mod ffi_ownership_drift;
#[path = "core_suite/flash_attention_ptx_lint.rs"]
mod flash_attention_ptx_lint;
#[path = "core_suite/flash_attn_kir_exec_gate.rs"]
mod flash_attn_kir_exec_gate;
#[path = "core_suite/flash_lse_kir_equivalence.rs"]
mod flash_lse_kir_equivalence;
#[path = "core_suite/fused_ew_ptx_pin.rs"]
mod fused_ew_ptx_pin;
#[path = "core_suite/fused_lce_cpu_f64_helper_tests.rs"]
mod fused_lce_cpu_f64_helper_tests;
#[path = "core_suite/fused_lce_decline_reasons.rs"]
mod fused_lce_decline_reasons;
#[path = "core_suite/fused_linear_ce_bf16_ptxas.rs"]
mod fused_linear_ce_bf16_ptxas;
#[path = "core_suite/fused_linear_ce_bwd_kir_equivalence.rs"]
mod fused_linear_ce_bwd_kir_equivalence;
#[path = "core_suite/fused_linear_ce_dtype_activation.rs"]
mod fused_linear_ce_dtype_activation;
#[path = "core_suite/fused_linear_ce_fp16_ptxas.rs"]
mod fused_linear_ce_fp16_ptxas;
#[path = "core_suite/fused_linear_ce_fwd_kir_equivalence.rs"]
mod fused_linear_ce_fwd_kir_equivalence;
#[path = "core_suite/fused_linear_ce_large_kir_equivalence.rs"]
mod fused_linear_ce_large_kir_equivalence;
#[path = "core_suite/fused_linear_ce_large_vocab_ptxas.rs"]
mod fused_linear_ce_large_vocab_ptxas;
#[path = "core_suite/fused_linear_ce_lowering_end_to_end.rs"]
mod fused_linear_ce_lowering_end_to_end;
#[path = "core_suite/fused_linear_ce_v1_byte_identity.rs"]
mod fused_linear_ce_v1_byte_identity;
#[path = "core_suite/fused_lm_ce_decorator_dtype_plumbing.rs"]
mod fused_lm_ce_decorator_dtype_plumbing;
#[path = "core_suite/inspect_codegen.rs"]
mod inspect_codegen;
#[path = "core_suite/inspect_predicate.rs"]
mod inspect_predicate;
#[path = "core_suite/kernel_block_ptxas.rs"]
mod kernel_block_ptxas;
#[path = "core_suite/kir_async_copy_ptxas.rs"]
mod kir_async_copy_ptxas;
#[path = "core_suite/kir_block_params_ptxas.rs"]
mod kir_block_params_ptxas;
#[path = "core_suite/kir_mma_ptxas.rs"]
mod kir_mma_ptxas;
#[path = "core_suite/kir_scalar_isa_ptxas.rs"]
mod kir_scalar_isa_ptxas;
#[path = "core_suite/lce_chunk_kir_equivalence.rs"]
mod lce_chunk_kir_equivalence;
#[path = "core_suite/lce_finalize_kir_equivalence.rs"]
mod lce_finalize_kir_equivalence;
#[path = "core_suite/lce_rows_kir_interp.rs"]
mod lce_rows_kir_interp;
#[path = "core_suite/lookup_kir_equivalence.rs"]
mod lookup_kir_equivalence;
#[path = "core_suite/maxpool_kir_equivalence.rs"]
mod maxpool_kir_equivalence;
#[path = "core_suite/muon_batch_kir_equivalence.rs"]
mod muon_batch_kir_equivalence;
#[path = "core_suite/muon_route_contract_drift.rs"]
mod muon_route_contract_drift;
#[path = "core_suite/norm_kir_equivalence.rs"]
mod norm_kir_equivalence;
#[path = "core_suite/precision_cast_kir_equivalence.rs"]
mod precision_cast_kir_equivalence;
#[path = "core_suite/precision_cast_ptxas.rs"]
mod precision_cast_ptxas;
#[path = "core_suite/profile_captures.rs"]
mod profile_captures;
#[path = "core_suite/profiling_types.rs"]
mod profiling_types;
#[path = "core_suite/profiling_walker.rs"]
mod profiling_walker;
#[path = "core_suite/ptx_metadata_public_api.rs"]
mod ptx_metadata_public_api;
#[path = "core_suite/rmsnorm_dgamma_kir_equivalence.rs"]
mod rmsnorm_dgamma_kir_equivalence;
#[path = "core_suite/rmsnorm_dx_kir_equivalence.rs"]
mod rmsnorm_dx_kir_equivalence;
#[path = "core_suite/rotate_half_kir_equivalence.rs"]
mod rotate_half_kir_equivalence;
#[path = "core_suite/sdpa_fused_backward_interp.rs"]
mod sdpa_fused_backward_interp;
#[cfg(target_os = "linux")]
#[path = "core_suite/shared_lib_keeps_no_threads.rs"]
mod shared_lib_keeps_no_threads;
#[path = "core_suite/sinks_v1_cross_axis_matrix.rs"]
mod sinks_v1_cross_axis_matrix;
#[path = "core_suite/snapshot_tests.rs"]
mod snapshot_tests;
#[path = "core_suite/softmax_kir_equivalence.rs"]
mod softmax_kir_equivalence;
#[path = "core_suite/source_ad_diagnostics.rs"]
mod source_ad_diagnostics;
#[path = "core_suite/sr_bf16_kir_equivalence.rs"]
mod sr_bf16_kir_equivalence;
#[path = "core_suite/storage_plan_generalized.rs"]
mod storage_plan_generalized;
#[path = "core_suite/strided_copy_kir_equivalence.rs"]
mod strided_copy_kir_equivalence;
#[path = "core_suite/sum_sq_kir_equivalence.rs"]
mod sum_sq_kir_equivalence;
#[path = "core_suite/tanh_gelu_backward_kir_equivalence.rs"]
mod tanh_gelu_backward_kir_equivalence;
#[path = "core_suite/tape_access_drift.rs"]
mod tape_access_drift;
#[path = "core_suite/tensor_method_ownership.rs"]
mod tensor_method_ownership;
#[path = "core_suite/tensor_stats_kir_equivalence.rs"]
mod tensor_stats_kir_equivalence;
#[path = "core_suite/train_pass_order.rs"]
mod train_pass_order;
#[path = "core_suite/train_plan_emit_state.rs"]
mod train_plan_emit_state;
