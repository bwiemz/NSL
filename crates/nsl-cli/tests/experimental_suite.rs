#![allow(dead_code, unused_imports, unused_variables, clippy::all)]
#![cfg(feature = "experimental-all")]

#[path = "experimental_suite/cep_cli.rs"]
mod cep_cli;
#[path = "experimental_suite/cep_emit_source_cli.rs"]
mod cep_emit_source_cli;
#[path = "experimental_suite/cep_g6_1_2_source_ad_nested_cli.rs"]
mod cep_g6_1_2_source_ad_nested_cli;
#[path = "experimental_suite/cep_g6_recovery_ft_cli.rs"]
mod cep_g6_recovery_ft_cli;
#[path = "experimental_suite/cep_joint_cli.rs"]
mod cep_joint_cli;
#[path = "experimental_suite/cep_pruned_model_runs.rs"]
mod cep_pruned_model_runs;
#[path = "experimental_suite/cep_slice_cli.rs"]
mod cep_slice_cli;
#[path = "experimental_suite/codegen_error_rendering.rs"]
mod codegen_error_rendering;
#[path = "experimental_suite/cpdt_cli.rs"]
mod cpdt_cli;
#[path = "experimental_suite/cpdt_decorator_activation_gate.rs"]
mod cpdt_decorator_activation_gate;
#[path = "experimental_suite/cpdt_model_facts_gate.rs"]
mod cpdt_model_facts_gate;
#[path = "experimental_suite/cpdt_moment_precision_gate.rs"]
mod cpdt_moment_precision_gate;
#[path = "experimental_suite/cpdt_part3_no_silent_v1.rs"]
mod cpdt_part3_no_silent_v1;
#[path = "experimental_suite/cpdt_part3_v2_10_weight_prefix_shape_validation.rs"]
mod cpdt_part3_v2_10_weight_prefix_shape_validation;
#[path = "experimental_suite/cpdt_part3_v2_12_v3_bias_source_activation.rs"]
mod cpdt_part3_v2_12_v3_bias_source_activation;
#[path = "experimental_suite/cpdt_part3_v2_14_v4_bias_source_activation.rs"]
mod cpdt_part3_v2_14_v4_bias_source_activation;
#[path = "experimental_suite/cpdt_part3_v2_15_hf_bias_auto_pack.rs"]
mod cpdt_part3_v2_15_hf_bias_auto_pack;
#[path = "experimental_suite/cpdt_part3_v2_16_hf_bias_suffix_and_orphans.rs"]
mod cpdt_part3_v2_16_hf_bias_suffix_and_orphans;
#[path = "experimental_suite/cpdt_part3_v2_18_hf_multi_block_composition.rs"]
mod cpdt_part3_v2_18_hf_multi_block_composition;
#[path = "experimental_suite/cpdt_part3_v2_19_multi_model_moe_composition.rs"]
mod cpdt_part3_v2_19_multi_model_moe_composition;
#[path = "experimental_suite/cpdt_part3_v2_3_moe_dispatch_ffn.rs"]
mod cpdt_part3_v2_3_moe_dispatch_ffn;
#[path = "experimental_suite/cpdt_part3_v2_5_moe_dispatch_swiglu.rs"]
mod cpdt_part3_v2_5_moe_dispatch_swiglu;
#[path = "experimental_suite/cpdt_part3_v2_7_hf_mixtral_auto_pack.rs"]
mod cpdt_part3_v2_7_hf_mixtral_auto_pack;
#[path = "experimental_suite/cpdt_part3_v2_8_geglu_reglu_activations.rs"]
mod cpdt_part3_v2_8_geglu_reglu_activations;
#[path = "experimental_suite/cpdt_weights_cli.rs"]
mod cpdt_weights_cli;
#[path = "experimental_suite/cpkd_design_cli.rs"]
mod cpkd_design_cli;
#[path = "experimental_suite/cpkd_distill_e2e.rs"]
mod cpkd_distill_e2e;
#[path = "experimental_suite/cpkd_distill_loss_gate.rs"]
mod cpkd_distill_loss_gate;
#[path = "experimental_suite/csha_check_report_cli.rs"]
mod csha_check_report_cli;
#[path = "experimental_suite/csha_checkpoint_decorator_cli_e2e.rs"]
mod csha_checkpoint_decorator_cli_e2e;
#[path = "experimental_suite/csha_decorator_free_report_gate.rs"]
mod csha_decorator_free_report_gate;
#[cfg(feature = "cuda")]
#[path = "experimental_suite/csha_gap_gpu_e2e_smoke.rs"]
mod csha_gap_gpu_e2e_smoke;
#[path = "experimental_suite/csha_toy_pretrain_gate.rs"]
mod csha_toy_pretrain_gate;
#[path = "experimental_suite/events_stream_gate.rs"]
mod events_stream_gate;
#[path = "experimental_suite/exec_fingerprint_resume_gate.rs"]
mod exec_fingerprint_resume_gate;
#[path = "experimental_suite/freeze_decorator_gate.rs"]
mod freeze_decorator_gate;
#[path = "experimental_suite/pretrain_prod_agreement_gate.rs"]
mod pretrain_prod_agreement_gate;
#[path = "experimental_suite/ws_asyncwb_gate.rs"]
mod ws_asyncwb_gate;
#[path = "experimental_suite/ws_callback_residency_gate.rs"]
mod ws_callback_residency_gate;
#[path = "experimental_suite/ws_prefetch_gate.rs"]
mod ws_prefetch_gate;
#[path = "experimental_suite/fase_decorator_activation_gate.rs"]
mod fase_decorator_activation_gate;
#[path = "experimental_suite/fase_fused_step_gpu_gate.rs"]
mod fase_fused_step_gpu_gate;
#[path = "experimental_suite/feature_composition_gate.rs"]
mod feature_composition_gate;
#[path = "experimental_suite/fused_lm_ce_hint_pin_gate.rs"]
mod fused_lm_ce_hint_pin_gate;
#[path = "experimental_suite/grad_integrity_gate.rs"]
mod grad_integrity_gate;
#[path = "experimental_suite/honest_flags_gate.rs"]
mod honest_flags_gate;
#[path = "experimental_suite/lora_adapter_training_gate.rs"]
mod lora_adapter_training_gate;
#[path = "experimental_suite/m34_v1_context_parallel_single_node.rs"]
mod m34_v1_context_parallel_single_node;
#[path = "experimental_suite/monitor_fase_gate.rs"]
mod monitor_fase_gate;
#[path = "experimental_suite/mxfp8_gemm_gate.rs"]
mod mxfp8_gemm_gate;
#[path = "experimental_suite/os4_training_gate.rs"]
mod os4_training_gate;
#[path = "experimental_suite/onnx_export_gate.rs"]
mod onnx_export_gate;
#[path = "experimental_suite/param_coverage_gate.rs"]
mod param_coverage_gate;
#[path = "experimental_suite/pass_bus_gate.rs"]
mod pass_bus_gate;
#[path = "experimental_suite/pass_manager_gate.rs"]
mod pass_manager_gate;
#[path = "experimental_suite/pass_scheduler_gate.rs"]
mod pass_scheduler_gate;
#[path = "experimental_suite/pass_trace_gate.rs"]
mod pass_trace_gate;
#[path = "experimental_suite/pretrain_optimized_flag.rs"]
mod pretrain_optimized_flag;
#[path = "experimental_suite/quant_packed_e2e_gate.rs"]
mod quant_packed_e2e_gate;
#[path = "experimental_suite/run_pca_per_doc_gate.rs"]
mod run_pca_per_doc_gate;
#[path = "experimental_suite/run_wggo_cli.rs"]
mod run_wggo_cli;
#[path = "experimental_suite/serve_disaggregated_body_gate.rs"]
mod serve_disaggregated_body_gate;
#[path = "experimental_suite/stage_c_packed_parity.rs"]
mod stage_c_packed_parity;
#[path = "experimental_suite/wggo_devices_cli.rs"]
mod wggo_devices_cli;
#[path = "experimental_suite/wggo_explain.rs"]
mod wggo_explain;
#[path = "experimental_suite/wggo_layer_prune_gate.rs"]
mod wggo_layer_prune_gate;
#[path = "experimental_suite/wggo_model_shape_gate.rs"]
mod wggo_model_shape_gate;
#[path = "experimental_suite/wggo_packed_pretrain_e2e.rs"]
mod wggo_packed_pretrain_e2e;
#[path = "experimental_suite/wggo_packing_consumption.rs"]
mod wggo_packing_consumption;
#[path = "experimental_suite/wggo_plan_reachability.rs"]
mod wggo_plan_reachability;
#[path = "experimental_suite/wggo_prepass_consumption.rs"]
mod wggo_prepass_consumption;
#[path = "experimental_suite/wrga_ablate_cli.rs"]
mod wrga_ablate_cli;
#[path = "experimental_suite/wrga_adapter_gradients_gate.rs"]
mod wrga_adapter_gradients_gate;
#[path = "experimental_suite/wrga_adapter_runtime_equivalence.rs"]
mod wrga_adapter_runtime_equivalence;
#[path = "experimental_suite/wrga_adapter_targets_gate.rs"]
mod wrga_adapter_targets_gate;
#[path = "experimental_suite/wrga_analyze_cli.rs"]
mod wrga_analyze_cli;
#[path = "experimental_suite/wrga_b32_per_op_breakdown.rs"]
mod wrga_b32_per_op_breakdown;
#[path = "experimental_suite/wrga_compare_cli.rs"]
mod wrga_compare_cli;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[path = "experimental_suite/wrga_gatedlora_backward_trigger.rs"]
mod wrga_gatedlora_backward_trigger;
#[path = "experimental_suite/wrga_mode_and_rank_gate.rs"]
mod wrga_mode_and_rank_gate;
#[path = "experimental_suite/wrga_report_cli.rs"]
mod wrga_report_cli;
#[path = "experimental_suite/attn_layout_gate.rs"]
mod attn_layout_gate;
#[path = "experimental_suite/bf16_activation_storage_gate.rs"]
mod bf16_activation_storage_gate;
#[path = "experimental_suite/ccr_budget_gate.rs"]
mod ccr_budget_gate;
#[path = "experimental_suite/ccr_periodic_stride_gate.rs"]
mod ccr_periodic_stride_gate;
#[path = "experimental_suite/csla_layerwise_gate.rs"]
mod csla_layerwise_gate;
#[path = "experimental_suite/dropout_regen_gate.rs"]
mod dropout_regen_gate;
#[path = "experimental_suite/elementwise_chain_fusion_gate.rs"]
mod elementwise_chain_fusion_gate;
#[path = "experimental_suite/first_moment_bf16_gate.rs"]
mod first_moment_bf16_gate;
#[path = "experimental_suite/fused_ew_prod_recipe_gate.rs"]
mod fused_ew_prod_recipe_gate;
#[path = "experimental_suite/lm_head_inference_gate.rs"]
mod lm_head_inference_gate;
#[path = "experimental_suite/multi_adamw_gate.rs"]
mod multi_adamw_gate;
#[path = "experimental_suite/muon_state_gate.rs"]
mod muon_state_gate;
#[path = "experimental_suite/norm_bwd_fusion_gate.rs"]
mod norm_bwd_fusion_gate;
#[path = "experimental_suite/packed_flash_attention_refusal_gate.rs"]
mod packed_flash_attention_refusal_gate;
#[path = "experimental_suite/param_plan_gate.rs"]
mod param_plan_gate;
#[path = "experimental_suite/param_storage_gate.rs"]
mod param_storage_gate;
#[path = "experimental_suite/resid_norm_fusion_gate.rs"]
mod resid_norm_fusion_gate;
#[path = "experimental_suite/rmsnorm_residual_fold_gate.rs"]
mod rmsnorm_residual_fold_gate;
#[path = "experimental_suite/sr_bf16_gate.rs"]
mod sr_bf16_gate;
#[path = "experimental_suite/training_reference_gate.rs"]
mod training_reference_gate;
#[path = "experimental_suite/transient_arena_gpu_gate.rs"]
mod transient_arena_gpu_gate;
#[path = "experimental_suite/wgrad_accum_fusion_gate.rs"]
mod wgrad_accum_fusion_gate;
#[path = "experimental_suite/ws_arena_gate.rs"]
mod ws_arena_gate;
#[path = "experimental_suite/zero3_gate.rs"]
mod zero3_gate;
#[path = "experimental_suite/zero_gpu_collectives_gate.rs"]
mod zero_gpu_collectives_gate;
#[path = "experimental_suite/zero_spmd_gate.rs"]
mod zero_spmd_gate;
