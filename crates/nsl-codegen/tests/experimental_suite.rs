#![allow(dead_code, unused_imports, unused_variables, clippy::all)]
#![cfg(feature = "experimental-all")]

#[path = "experimental_suite/ad_csha_fallback.rs"]
mod ad_csha_fallback;
#[path = "experimental_suite/ad_csha_reverse_walk_wiring.rs"]
mod ad_csha_reverse_walk_wiring;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/attention_sink_decorator_integration.rs"]
mod attention_sink_decorator_integration;
#[cfg(all(feature = "cuda", feature = "debug_kernel_instrumentation"))]
#[path = "experimental_suite/bench_cli_smoke.rs"]
mod bench_cli_smoke;
#[cfg(all(feature = "cuda", feature = "debug_kernel_instrumentation"))]
#[path = "experimental_suite/bench_fixtures.rs"]
mod bench_fixtures;
#[cfg(all(feature = "cuda", feature = "debug_kernel_instrumentation"))]
#[path = "experimental_suite/bench_output_format.rs"]
mod bench_output_format;
#[cfg(all(feature = "cuda", feature = "debug_kernel_instrumentation"))]
#[path = "experimental_suite/bench_sensitivity_fixtures.rs"]
mod bench_sensitivity_fixtures;
#[path = "experimental_suite/cep_extract_realmodels.rs"]
mod cep_extract_realmodels;
#[path = "experimental_suite/cfie_decode_attn_kir_equivalence.rs"]
mod cfie_decode_attn_kir_equivalence;
#[path = "experimental_suite/cfie_decode_attn_ptxas.rs"]
mod cfie_decode_attn_ptxas;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/cfie_decode_block_gpu_parity.rs"]
mod cfie_decode_block_gpu_parity;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/cfie_fused_sample_gpu_parity.rs"]
mod cfie_fused_sample_gpu_parity;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/cfie_generate_gpu_e2e.rs"]
mod cfie_generate_gpu_e2e;
#[path = "experimental_suite/cfie_persistent_kir_equivalence.rs"]
mod cfie_persistent_kir_equivalence;
#[path = "experimental_suite/cfie_ptx_headers_ptxas.rs"]
mod cfie_ptx_headers_ptxas;
#[path = "experimental_suite/cfie_sample_kir_equivalence.rs"]
mod cfie_sample_kir_equivalence;
#[path = "experimental_suite/cfie_sampling_distribution.rs"]
mod cfie_sampling_distribution;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/cfie_serve_binary_gpu_e2e.rs"]
mod cfie_serve_binary_gpu_e2e;
#[path = "experimental_suite/cfie_serve_end_to_end.rs"]
mod cfie_serve_end_to_end;
#[path = "experimental_suite/cfie_spec_sampler_kir_equivalence.rs"]
mod cfie_spec_sampler_kir_equivalence;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/cfie_speculative_generate_gpu_e2e.rs"]
mod cfie_speculative_generate_gpu_e2e;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/cfie_weight_binding_gpu_parity.rs"]
mod cfie_weight_binding_gpu_parity;
#[path = "experimental_suite/checkpoint_v1_integration.rs"]
mod checkpoint_v1_integration;
#[path = "experimental_suite/cpdt_expert_prune.rs"]
mod cpdt_expert_prune;
#[path = "experimental_suite/cpdt_part3_v2_6_hf_mixtral_pack.rs"]
mod cpdt_part3_v2_6_hf_mixtral_pack;
#[path = "experimental_suite/cpdt_pipeline_integration.rs"]
mod cpdt_pipeline_integration;
#[path = "experimental_suite/cpdt_precision_fp16_weights_gen.rs"]
mod cpdt_precision_fp16_weights_gen;
#[path = "experimental_suite/cpdt_precision_optim_numerical.rs"]
mod cpdt_precision_optim_numerical;
#[path = "experimental_suite/cpdt_sensitivity_adversarial.rs"]
mod cpdt_sensitivity_adversarial;
#[path = "experimental_suite/cpdt_sensitivity_disagreement.rs"]
mod cpdt_sensitivity_disagreement;
#[path = "experimental_suite/cpdt_sensitivity_primitives.rs"]
mod cpdt_sensitivity_primitives;
#[path = "experimental_suite/cpdt_sensitivity_snapshot.rs"]
mod cpdt_sensitivity_snapshot;
#[path = "experimental_suite/cpdt_stochastic_rounding_paper.rs"]
mod cpdt_stochastic_rounding_paper;
#[path = "experimental_suite/cpdt_tier_agreement.rs"]
mod cpdt_tier_agreement;
#[path = "experimental_suite/cpdt_validate_body.rs"]
mod cpdt_validate_body;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/cpdt_weight_aware_opt_out.rs"]
mod cpdt_weight_aware_opt_out;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/cpkd_fused_kl_ce_numerical.rs"]
mod cpkd_fused_kl_ce_numerical;
#[path = "experimental_suite/cpkd_fused_kl_ce_ptxas.rs"]
mod cpkd_fused_kl_ce_ptxas;
#[path = "experimental_suite/cpkd_fused_loss_kir_equivalence.rs"]
mod cpkd_fused_loss_kir_equivalence;
#[path = "experimental_suite/csha_backward_out_ptr_threaded.rs"]
mod csha_backward_out_ptr_threaded;
#[path = "experimental_suite/csha_checkpoint_full_save_suppression.rs"]
mod csha_checkpoint_full_save_suppression;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_checkpoint_recompute_gpu.rs"]
mod csha_checkpoint_recompute_gpu;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_cuda_backward.rs"]
mod csha_cuda_backward;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_cuda_launch_classic.rs"]
mod csha_cuda_launch_classic;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_cuda_launch_fused.rs"]
mod csha_cuda_launch_fused;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_cuda_training_config.rs"]
mod csha_cuda_training_config;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_cycle15_bug1_ablations.rs"]
mod csha_cycle15_bug1_ablations;
#[path = "experimental_suite/csha_cycle16_g16_2_g16_3_triage.rs"]
mod csha_cycle16_g16_2_g16_3_triage;
#[path = "experimental_suite/csha_cycle19_qload_rope_numerical.rs"]
mod csha_cycle19_qload_rope_numerical;
#[path = "experimental_suite/csha_cycle19_qload_rope_partner.rs"]
mod csha_cycle19_qload_rope_partner;
#[path = "experimental_suite/csha_cycle20_nonfused_save_correctness.rs"]
mod csha_cycle20_nonfused_save_correctness;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_dx_norm_readback_diag.rs"]
mod csha_dx_norm_readback_diag;
#[path = "experimental_suite/csha_f64_reference.rs"]
mod csha_f64_reference;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_forward_saves_diag.rs"]
mod csha_forward_saves_diag;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/csha_fused_forward_under_source_ad.rs"]
mod csha_fused_forward_under_source_ad;
#[path = "experimental_suite/csha_gap_a_forward_saves.rs"]
mod csha_gap_a_forward_saves;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/csha_gap_b_ptx_context.rs"]
mod csha_gap_b_ptx_context;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/csha_gap_c_multiresult_primitive.rs"]
mod csha_gap_c_multiresult_primitive;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/csha_gap_d_emit_fused.rs"]
mod csha_gap_d_emit_fused;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/csha_gap_f_decorator.rs"]
mod csha_gap_f_decorator;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/csha_gap_g_ffi_scale_bits.rs"]
mod csha_gap_g_ffi_scale_bits;
#[path = "experimental_suite/csha_orchestrator_softmax_save_gate.rs"]
mod csha_orchestrator_softmax_save_gate;
#[path = "experimental_suite/csha_pipeline_cost_model_snapshot.rs"]
mod csha_pipeline_cost_model_snapshot;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/csha_ptx_ptxas_backward_validation.rs"]
mod csha_ptx_ptxas_backward_validation;
#[path = "experimental_suite/csha_ptx_ptxas_validation.rs"]
mod csha_ptx_ptxas_validation;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_r13_n1p0_refusal.rs"]
mod csha_r13_n1p0_refusal;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_r7_checkpoint_rope_q_refusal.rs"]
mod csha_r7_checkpoint_rope_q_refusal;
#[path = "experimental_suite/csha_reference.rs"]
mod csha_reference;
#[path = "experimental_suite/csha_save_softmax_state_gate_test.rs"]
mod csha_save_softmax_state_gate_test;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/csha_training_withheld.rs"]
mod csha_training_withheld;
#[path = "experimental_suite/dump_gatedlora_ptx.rs"]
mod dump_gatedlora_ptx;
#[path = "experimental_suite/fa_v2_snapshots.rs"]
mod fa_v2_snapshots;
#[path = "experimental_suite/fase_adamw_mbf16_reference.rs"]
mod fase_adamw_mbf16_reference;
#[path = "experimental_suite/fase_adamw_multi_bf16sr_kir_equivalence.rs"]
mod fase_adamw_multi_bf16sr_kir_equivalence;
#[path = "experimental_suite/fase_adamw_multi_kir_equivalence.rs"]
mod fase_adamw_multi_kir_equivalence;
#[path = "experimental_suite/fase_adamw_param_multi_reference.rs"]
mod fase_adamw_param_multi_reference;
#[path = "experimental_suite/fase_adamw_step_kir_equivalence.rs"]
mod fase_adamw_step_kir_equivalence;
#[path = "experimental_suite/fase_codegen_phase2.rs"]
mod fase_codegen_phase2;
#[path = "experimental_suite/fase_deferred_smoke.rs"]
mod fase_deferred_smoke;
#[path = "experimental_suite/fase_mixed_clip_equivalence.rs"]
mod fase_mixed_clip_equivalence;
#[path = "experimental_suite/fase_numerical_validation.rs"]
mod fase_numerical_validation;
#[path = "experimental_suite/fase_optim_step_dispatch.rs"]
mod fase_optim_step_dispatch;
#[path = "experimental_suite/fase_pca_composition.rs"]
mod fase_pca_composition;
#[path = "experimental_suite/fase_peak_memory.rs"]
mod fase_peak_memory;
#[cfg(feature = "test-hooks")]
#[path = "experimental_suite/fase_peak_memory_impl.rs"]
mod fase_peak_memory_impl;
#[path = "experimental_suite/fused_linear_ce_auto_substitution.rs"]
mod fused_linear_ce_auto_substitution;
#[path = "experimental_suite/fused_lm_ce_decorator_plumbing.rs"]
mod fused_lm_ce_decorator_plumbing;
#[path = "experimental_suite/inspect_memory_pin.rs"]
mod inspect_memory_pin;
#[path = "experimental_suite/offload_precision_composition.rs"]
mod offload_precision_composition;
#[path = "experimental_suite/pass_bus_drift.rs"]
mod pass_bus_drift;
#[path = "experimental_suite/pass_bus_unit.rs"]
mod pass_bus_unit;
#[path = "experimental_suite/pass_manager_drift.rs"]
mod pass_manager_drift;
#[path = "experimental_suite/pass_manager_unit.rs"]
mod pass_manager_unit;
#[path = "experimental_suite/pass_registry_drift.rs"]
mod pass_registry_drift;
#[path = "experimental_suite/pass_scheduler.rs"]
mod pass_scheduler;
#[path = "experimental_suite/pass_scheduler_coverage.rs"]
mod pass_scheduler_coverage;
#[path = "experimental_suite/pass_trace_unit.rs"]
mod pass_trace_unit;
#[path = "experimental_suite/pca_backward_kernel_snapshot.rs"]
mod pca_backward_kernel_snapshot;
#[path = "experimental_suite/pca_forward_kernel_snapshot.rs"]
mod pca_forward_kernel_snapshot;
#[path = "experimental_suite/pca_masked_sdpa.rs"]
mod pca_masked_sdpa;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/pca_per_doc_cta_backward_correctness.rs"]
mod pca_per_doc_cta_backward_correctness;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/pca_per_doc_cta_ffi_dispatch.rs"]
mod pca_per_doc_cta_ffi_dispatch;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/pca_per_doc_cta_forward_correctness.rs"]
mod pca_per_doc_cta_forward_correctness;
#[path = "experimental_suite/pca_rope_activation_call_sites.rs"]
mod pca_rope_activation_call_sites;
#[path = "experimental_suite/pca_rope_emission.rs"]
mod pca_rope_emission;
#[path = "experimental_suite/pca_rope_ffi_decls.rs"]
mod pca_rope_ffi_decls;
#[path = "experimental_suite/pca_rope_numerical.rs"]
mod pca_rope_numerical;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/pca_rope_on_gpu_smoke.rs"]
mod pca_rope_on_gpu_smoke;
#[path = "experimental_suite/pca_sass_byte_identity.rs"]
mod pca_sass_byte_identity;
#[path = "experimental_suite/pca_segment_mask_caller_context_independence.rs"]
mod pca_segment_mask_caller_context_independence;
#[path = "experimental_suite/pca_segment_mask_snapshot.rs"]
mod pca_segment_mask_snapshot;
#[path = "experimental_suite/pca_stage_c_segment_kernels.rs"]
mod pca_stage_c_segment_kernels;
#[path = "experimental_suite/pca_tier_a_activation_detect.rs"]
mod pca_tier_a_activation_detect;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/pca_tier_a_backward_correctness.rs"]
mod pca_tier_a_backward_correctness;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/pca_tier_a_forward_correctness.rs"]
mod pca_tier_a_forward_correctness;
#[cfg(feature = "test-helpers")]
#[path = "experimental_suite/pca_tier_b2_ptxas_probe.rs"]
mod pca_tier_b2_ptxas_probe;
#[path = "experimental_suite/pca_tier_b_emission.rs"]
mod pca_tier_b_emission;
#[path = "experimental_suite/pca_tier_b_layout_api.rs"]
mod pca_tier_b_layout_api;
#[path = "experimental_suite/pca_tier_b_m3_parity.rs"]
mod pca_tier_b_m3_parity;
#[path = "experimental_suite/pca_tier_b_preamble_isolation.rs"]
mod pca_tier_b_preamble_isolation;
#[path = "experimental_suite/pca_tier_b_predicate_isolation.rs"]
mod pca_tier_b_predicate_isolation;
#[path = "experimental_suite/pca_tier_b_sass_baselines.rs"]
mod pca_tier_b_sass_baselines;
#[path = "experimental_suite/pca_tier_b_skeleton.rs"]
mod pca_tier_b_skeleton;
#[path = "experimental_suite/pca_tier_b_writeback_isolation.rs"]
mod pca_tier_b_writeback_isolation;
#[path = "experimental_suite/pca_tile_config_identity.rs"]
mod pca_tile_config_identity;
#[path = "experimental_suite/pca_user_strategy_plumbing.rs"]
mod pca_user_strategy_plumbing;
#[path = "experimental_suite/profiling_instrument.rs"]
mod profiling_instrument;
#[path = "experimental_suite/profiling_memory_timeline.rs"]
mod profiling_memory_timeline;
#[path = "experimental_suite/ptx_scale_sweep.rs"]
mod ptx_scale_sweep;
#[path = "experimental_suite/quant_kir_exec_gate.rs"]
mod quant_kir_exec_gate;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/sdpa_fused_forward_gpu_parity.rs"]
mod sdpa_fused_forward_gpu_parity;
#[path = "experimental_suite/sdpa_fused_forward_interp.rs"]
mod sdpa_fused_forward_interp;
#[cfg(all(feature = "cuda", feature = "test-hooks"))]
#[path = "experimental_suite/sdpa_fused_packed_gpu_parity.rs"]
mod sdpa_fused_packed_gpu_parity;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/sdpa_mma_forward_gpu_parity.rs"]
mod sdpa_mma_forward_gpu_parity;
#[path = "experimental_suite/source_ad_fused_gatedlora.rs"]
mod source_ad_fused_gatedlora;
#[path = "experimental_suite/tape_reference_discipline.rs"]
mod tape_reference_discipline;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/tier_b_bii_smem_probe.rs"]
mod tier_b_bii_smem_probe;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/tier_b_tile_skip_gpu_parity.rs"]
mod tier_b_tile_skip_gpu_parity;
#[path = "experimental_suite/train_clif_snapshots.rs"]
mod train_clif_snapshots;
#[path = "experimental_suite/train_plan_handle_free.rs"]
mod train_plan_handle_free;
#[path = "experimental_suite/training_report_test.rs"]
mod training_report_test;
#[path = "experimental_suite/wggo_cfie_inference_decisions.rs"]
mod wggo_cfie_inference_decisions;
#[path = "experimental_suite/wggo_decision_trace.rs"]
mod wggo_decision_trace;
#[path = "experimental_suite/wggo_prune_diagnostics_test.rs"]
mod wggo_prune_diagnostics_test;
#[path = "experimental_suite/wggo_prune_rewrite.rs"]
mod wggo_prune_rewrite;
#[path = "experimental_suite/wggo_prune_skeleton_test.rs"]
mod wggo_prune_skeleton_test;
#[path = "experimental_suite/wggo_prune_variants_test.rs"]
mod wggo_prune_variants_test;
#[path = "experimental_suite/wggo_reference.rs"]
mod wggo_reference;
#[path = "experimental_suite/wrga_adapter_runtime.rs"]
mod wrga_adapter_runtime;
#[path = "experimental_suite/wrga_compiler_ctx.rs"]
mod wrga_compiler_ctx;
#[path = "experimental_suite/wrga_fold_allocations_flag.rs"]
mod wrga_fold_allocations_flag;
#[path = "experimental_suite/wrga_freeze_end_to_end.rs"]
mod wrga_freeze_end_to_end;
#[path = "experimental_suite/wrga_fused_ptx_ptxas.rs"]
mod wrga_fused_ptx_ptxas;
#[path = "experimental_suite/wrga_fusion_groups.rs"]
mod wrga_fusion_groups;
#[path = "experimental_suite/wrga_inputs_threading.rs"]
mod wrga_inputs_threading;
#[path = "experimental_suite/wrga_memory_hints.rs"]
mod wrga_memory_hints;
#[path = "experimental_suite/wrga_run_invoked.rs"]
mod wrga_run_invoked;
