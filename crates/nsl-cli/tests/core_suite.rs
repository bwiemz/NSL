#![allow(dead_code, unused_imports, unused_variables, clippy::all)]

#[path = "core_suite/accum_overwrite_gate.rs"]
mod accum_overwrite_gate;
#[path = "core_suite/accumulation_full_buffer_gate.rs"]
mod accumulation_full_buffer_gate;
#[path = "core_suite/activation_contract_gate.rs"]
mod activation_contract_gate;
#[path = "core_suite/agents_removed.rs"]
mod agents_removed;
#[path = "core_suite/array_ops.rs"]
mod array_ops;
#[path = "core_suite/assign_temp_drain_gate.rs"]
mod assign_temp_drain_gate;
#[path = "core_suite/attention_intermediates_gate.rs"]
mod attention_intermediates_gate;
#[path = "core_suite/autotune_measure_gate.rs"]
mod autotune_measure_gate;
#[path = "core_suite/batched_transformer_gate.rs"]
mod batched_transformer_gate;
#[path = "core_suite/benchmark_exactness_gate.rs"]
mod benchmark_exactness_gate;
#[path = "core_suite/binding_scope_gate.rs"]
mod binding_scope_gate;
#[path = "core_suite/block_expr_temporaries_gate.rs"]
mod block_expr_temporaries_gate;
#[cfg(target_os = "linux")]
#[path = "core_suite/buffer_cache_gate.rs"]
mod buffer_cache_gate;
#[path = "core_suite/build_without_cargo.rs"]
mod build_without_cargo;
#[path = "core_suite/builtin_calls_gate.rs"]
mod builtin_calls_gate;
#[path = "core_suite/builtin_shadow_dispatch.rs"]
mod builtin_shadow_dispatch;
#[path = "core_suite/cast_ownership_gate.rs"]
mod cast_ownership_gate;
#[path = "core_suite/ccr_checkpoint_activation_parity.rs"]
mod ccr_checkpoint_activation_parity;
#[path = "core_suite/ccr_checkpoint_activation_parity_gpu.rs"]
mod ccr_checkpoint_activation_parity_gpu;
#[path = "core_suite/ccr_checkpoint_parity.rs"]
mod ccr_checkpoint_parity;
#[path = "core_suite/ccr_random_draw_gate.rs"]
mod ccr_random_draw_gate;
#[path = "core_suite/ccr_reference_gradient_gate.rs"]
mod ccr_reference_gradient_gate;
#[path = "core_suite/ccr_segment_early_free_gate.rs"]
mod ccr_segment_early_free_gate;
#[path = "core_suite/check_perf_cli.rs"]
mod check_perf_cli;
#[path = "core_suite/checkpoint_views_e2e.rs"]
mod checkpoint_views_e2e;
#[path = "core_suite/clone_elision_alias_corruption_e2e.rs"]
mod clone_elision_alias_corruption_e2e;
#[path = "core_suite/closure_values.rs"]
mod closure_values;
#[path = "core_suite/container_crash_gate.rs"]
mod container_crash_gate;
#[path = "core_suite/container_ownership_gate.rs"]
mod container_ownership_gate;
#[path = "core_suite/conv2d_source_ad_grad_e2e.rs"]
mod conv2d_source_ad_grad_e2e;
#[path = "core_suite/conv_kernels_gate.rs"]
mod conv_kernels_gate;
#[path = "core_suite/corpus_manifest_gate.rs"]
mod corpus_manifest_gate;
#[path = "core_suite/counted_slot_gate.rs"]
mod counted_slot_gate;
#[path = "core_suite/cpu_reduction_precision_gate.rs"]
mod cpu_reduction_precision_gate;
#[path = "core_suite/cpu_strided_and_edge_ops_gate.rs"]
mod cpu_strided_and_edge_ops_gate;
#[path = "core_suite/cpu_threads_and_allocator_gate.rs"]
mod cpu_threads_and_allocator_gate;
#[path = "core_suite/cuda_graph_gate.rs"]
mod cuda_graph_gate;
#[path = "core_suite/data_pipeline_gate.rs"]
mod data_pipeline_gate;
#[path = "core_suite/dataloader_kwargs_contract_gate.rs"]
mod dataloader_kwargs_contract_gate;
#[path = "core_suite/deferred_free_gpu_gate.rs"]
mod deferred_free_gpu_gate;
#[path = "core_suite/deterministic_flash_backward_gate.rs"]
mod deterministic_flash_backward_gate;
#[path = "core_suite/dict_dot_access_gate.rs"]
mod dict_dot_access_gate;
#[path = "core_suite/dict_local_lifetime_gate.rs"]
mod dict_local_lifetime_gate;
#[path = "core_suite/dict_release_gate.rs"]
mod dict_release_gate;
#[path = "core_suite/differential.rs"]
mod differential;
#[path = "core_suite/dispatch_ownership_gate.rs"]
mod dispatch_ownership_gate;
#[path = "core_suite/dropout_backward_parity_gate.rs"]
mod dropout_backward_parity_gate;
#[path = "core_suite/dropout_elision_gate.rs"]
mod dropout_elision_gate;
#[path = "core_suite/dtype_creation_follows_checker.rs"]
mod dtype_creation_follows_checker;
#[path = "core_suite/dtype_mixed_refusal.rs"]
mod dtype_mixed_refusal;
#[path = "core_suite/emit_obj_output.rs"]
mod emit_obj_output;
#[path = "core_suite/env_cli.rs"]
mod env_cli;
#[path = "core_suite/env_record_resume_gate.rs"]
mod env_record_resume_gate;
#[path = "core_suite/escape_walk_gate.rs"]
mod escape_walk_gate;
#[cfg(feature = "tokenizer-onig")]
#[path = "core_suite/fast_encoder_parity_gate.rs"]
mod fast_encoder_parity_gate;
#[path = "core_suite/field_store_leak_gate.rs"]
mod field_store_leak_gate;
#[path = "core_suite/flash_attention_launch_block_gate.rs"]
mod flash_attention_launch_block_gate;
#[path = "core_suite/flash_attention_ragged_seq_gate.rs"]
mod flash_attention_ragged_seq_gate;
#[path = "core_suite/float_param_width_gate.rs"]
mod float_param_width_gate;
#[path = "core_suite/fmt_roundtrip.rs"]
mod fmt_roundtrip;
#[path = "core_suite/fn_lifetime_leak_gate.rs"]
mod fn_lifetime_leak_gate;
#[path = "core_suite/fstring_tensor_gate.rs"]
mod fstring_tensor_gate;
#[path = "core_suite/function_value_ownership.rs"]
mod function_value_ownership;
#[path = "core_suite/fused_kl_ce_hint_pin_gate.rs"]
mod fused_kl_ce_hint_pin_gate;
#[path = "core_suite/fused_lce_routing_gate.rs"]
mod fused_lce_routing_gate;
#[path = "core_suite/fused_lm_ce_decline_gate.rs"]
mod fused_lm_ce_decline_gate;
#[path = "core_suite/fused_lm_ce_e2e_nsl_source.rs"]
mod fused_lm_ce_e2e_nsl_source;
#[path = "core_suite/fused_loss_gradient_cert_gpu.rs"]
mod fused_loss_gradient_cert_gpu;
#[path = "core_suite/gelu_definition_gate.rs"]
mod gelu_definition_gate;
#[path = "core_suite/gpt2_example_gate.rs"]
mod gpt2_example_gate;
#[path = "core_suite/gpu_gate_inventory_scanner.rs"]
mod gpu_gate_inventory_scanner;
#[cfg(target_os = "linux")]
#[path = "core_suite/gpu_tier_gate.rs"]
mod gpu_tier_gate;
#[path = "core_suite/grad_scope_release_gate.rs"]
mod grad_scope_release_gate;
#[path = "core_suite/half_precision_e2e.rs"]
mod half_precision_e2e;
#[path = "core_suite/health_monitor.rs"]
mod health_monitor;
#[path = "core_suite/imported_decorated_fn_gate.rs"]
mod imported_decorated_fn_gate;
#[path = "core_suite/imported_main_gate.rs"]
mod imported_main_gate;
#[path = "core_suite/imported_verdict_gate.rs"]
mod imported_verdict_gate;
#[path = "core_suite/incremental_compile_gate.rs"]
mod incremental_compile_gate;
#[path = "core_suite/inference_loop_leak_gate.rs"]
mod inference_loop_leak_gate;
#[path = "core_suite/inspect_cli.rs"]
mod inspect_cli;
#[path = "core_suite/inspect_loss_predicate_e2e.rs"]
mod inspect_loss_predicate_e2e;
#[path = "core_suite/instance_call_gate.rs"]
mod instance_call_gate;
#[path = "core_suite/int_division_gate.rs"]
mod int_division_gate;
#[path = "core_suite/int_param_width_gate.rs"]
mod int_param_width_gate;
#[path = "core_suite/kernel_profile_timing_gate.rs"]
mod kernel_profile_timing_gate;
#[path = "core_suite/kernel_refusal_e2e.rs"]
mod kernel_refusal_e2e;
#[path = "core_suite/lambda_float_abi.rs"]
mod lambda_float_abi;
#[path = "core_suite/language.rs"]
mod language;
#[path = "core_suite/lce_grad_in_forward_gate.rs"]
mod lce_grad_in_forward_gate;
#[path = "core_suite/lend_read_gate.rs"]
mod lend_read_gate;
#[path = "core_suite/lent_copy_gate.rs"]
mod lent_copy_gate;
#[path = "core_suite/linear_3d_gate.rs"]
mod linear_3d_gate;
#[path = "core_suite/lion_optimizer_e2e.rs"]
mod lion_optimizer_e2e;
#[path = "core_suite/list_alias_gate.rs"]
mod list_alias_gate;
#[path = "core_suite/list_release_gate.rs"]
mod list_release_gate;
#[path = "core_suite/list_slot_release_gate.rs"]
mod list_slot_release_gate;
#[path = "core_suite/local_shadow_dispatch.rs"]
mod local_shadow_dispatch;
#[path = "core_suite/long_run_drift_gpu_gate.rs"]
mod long_run_drift_gpu_gate;
#[path = "core_suite/loop_binding_leak_gate.rs"]
mod loop_binding_leak_gate;
#[path = "core_suite/loop_list_release_gate.rs"]
mod loop_list_release_gate;
#[path = "core_suite/loop_name_gate.rs"]
mod loop_name_gate;
#[path = "core_suite/loop_variable_retype_gate.rs"]
mod loop_variable_retype_gate;
#[path = "core_suite/math_builtin_numbers_gate.rs"]
mod math_builtin_numbers_gate;
#[path = "core_suite/matmul_mode_runtime_env_gate.rs"]
mod matmul_mode_runtime_env_gate;
#[path = "core_suite/method_receiver_gate.rs"]
mod method_receiver_gate;
#[path = "core_suite/model_array_index_gate.rs"]
mod model_array_index_gate;
#[path = "core_suite/model_config_drift.rs"]
mod model_config_drift;
#[path = "core_suite/model_init_temporaries_gate.rs"]
mod model_init_temporaries_gate;
#[path = "core_suite/module_const_gate.rs"]
mod module_const_gate;
#[path = "core_suite/module_facts_gate.rs"]
mod module_facts_gate;
#[path = "core_suite/module_names_gate.rs"]
mod module_names_gate;
#[path = "core_suite/module_tensor_alias_gate.rs"]
mod module_tensor_alias_gate;
#[path = "core_suite/monitor.rs"]
mod monitor;
#[path = "core_suite/monitor_e2e.rs"]
mod monitor_e2e;
#[path = "core_suite/monitor_train_verifier_e2e.rs"]
mod monitor_train_verifier_e2e;
#[path = "core_suite/mse_leak_gate.rs"]
mod mse_leak_gate;
#[path = "core_suite/multidim_subscript_e2e.rs"]
mod multidim_subscript_e2e;
#[path = "core_suite/muon_batch_gate.rs"]
mod muon_batch_gate;
#[path = "core_suite/muon_optimizer_gate.rs"]
mod muon_optimizer_gate;
#[path = "core_suite/muon_p1_gate.rs"]
mod muon_p1_gate;
#[path = "core_suite/named_argument_order_gate.rs"]
mod named_argument_order_gate;
#[path = "core_suite/nan_and_bad_index_gate.rs"]
mod nan_and_bad_index_gate;
#[path = "core_suite/native_optim_gate.rs"]
mod native_optim_gate;
#[path = "core_suite/nested_arg_temporaries_gate.rs"]
mod nested_arg_temporaries_gate;
#[path = "core_suite/nested_cargo_env_gate.rs"]
mod nested_cargo_env_gate;
#[path = "core_suite/nested_list_comp_e2e.rs"]
mod nested_list_comp_e2e;
#[path = "core_suite/optim_config_contract_gate.rs"]
mod optim_config_contract_gate;
#[path = "core_suite/optim_defaults_gate.rs"]
mod optim_defaults_gate;
#[path = "core_suite/owned_locals_gate.rs"]
mod owned_locals_gate;
#[path = "core_suite/packing_separator_gate.rs"]
mod packing_separator_gate;
#[path = "core_suite/pair_loop_gate.rs"]
mod pair_loop_gate;
#[path = "core_suite/path_borrow_gate.rs"]
mod path_borrow_gate;
#[path = "core_suite/pipeline_train_refusal_gate.rs"]
mod pipeline_train_refusal_gate;
#[path = "core_suite/posture_certificate_gpu.rs"]
mod posture_certificate_gpu;
#[path = "core_suite/print_untyped_tensor_gate.rs"]
mod print_untyped_tensor_gate;
#[path = "core_suite/profile_cmd.rs"]
mod profile_cmd;
#[path = "core_suite/profile_real_path.rs"]
mod profile_real_path;
#[path = "core_suite/phase2_ergonomics_gate.rs"]
mod phase2_ergonomics_gate;
#[path = "core_suite/programs_compile_gate.rs"]
mod programs_compile_gate;
#[path = "core_suite/qat_fake_quant_gate.rs"]
mod qat_fake_quant_gate;
#[path = "core_suite/quant_block_gate.rs"]
mod quant_block_gate;
#[path = "core_suite/rebound_param_gate.rs"]
mod rebound_param_gate;
#[path = "core_suite/repo_hygiene.rs"]
mod repo_hygiene;
#[path = "core_suite/result_temporaries_leak_gate.rs"]
mod result_temporaries_leak_gate;
#[path = "core_suite/return_and_self_gate.rs"]
mod return_and_self_gate;
#[path = "core_suite/return_sweep_gate.rs"]
mod return_sweep_gate;
#[path = "core_suite/returned_container_gate.rs"]
mod returned_container_gate;
#[path = "core_suite/rmsnorm_dx_parity_gate.rs"]
mod rmsnorm_dx_parity_gate;
#[path = "core_suite/rope_cache_gate.rs"]
mod rope_cache_gate;
#[path = "core_suite/rope_neg_fold_gate.rs"]
mod rope_neg_fold_gate;
#[path = "core_suite/run_stdout_is_program_output_only.rs"]
mod run_stdout_is_program_output_only;
#[path = "core_suite/runtime_operand_gate.rs"]
mod runtime_operand_gate;
#[path = "core_suite/sampling_device_gate.rs"]
mod sampling_device_gate;
#[path = "core_suite/sampling_distribution_gate.rs"]
mod sampling_distribution_gate;
#[path = "core_suite/sampling_temperature_zero_gate.rs"]
mod sampling_temperature_zero_gate;
#[path = "core_suite/scalar_divmod_gate.rs"]
mod scalar_divmod_gate;
#[path = "core_suite/scalar_immediate_fold_gate.rs"]
mod scalar_immediate_fold_gate;
#[path = "core_suite/schedule_unit_gate.rs"]
mod schedule_unit_gate;
#[path = "core_suite/scheduler_lr_applied_gate.rs"]
mod scheduler_lr_applied_gate;
#[path = "core_suite/scratch_cleanup_gate.rs"]
mod scratch_cleanup_gate;
#[path = "core_suite/sdpa_causal_contract_gate.rs"]
mod sdpa_causal_contract_gate;
#[path = "core_suite/sdpa_decorator_free_gpu_backward.rs"]
mod sdpa_decorator_free_gpu_backward;
#[path = "core_suite/sdpa_native_gqa_gate.rs"]
mod sdpa_native_gqa_gate;
#[path = "core_suite/seed_gate.rs"]
mod seed_gate;
#[path = "core_suite/sgd_accumulation_refusal_gate.rs"]
mod sgd_accumulation_refusal_gate;
#[path = "core_suite/shape_debug.rs"]
mod shape_debug;
#[path = "core_suite/shared_lib_refuses_runtime_symbol_shadowing.rs"]
mod shared_lib_refuses_runtime_symbol_shadowing;
#[path = "core_suite/silent_gradient_gate.rs"]
mod silent_gradient_gate;
#[path = "core_suite/silu_source_ad_forward_preserve_e2e.rs"]
mod silu_source_ad_forward_preserve_e2e;
#[path = "core_suite/source_ad_block_semantics_gate.rs"]
mod source_ad_block_semantics_gate;
#[path = "core_suite/source_ad_broadcast_backward_gate.rs"]
mod source_ad_broadcast_backward_gate;
#[path = "core_suite/source_ad_constant_release_gate.rs"]
mod source_ad_constant_release_gate;
#[path = "core_suite/source_ad_loss_broadcast_gate.rs"]
mod source_ad_loss_broadcast_gate;
#[path = "core_suite/source_ad_mean_backward_gate.rs"]
mod source_ad_mean_backward_gate;
#[path = "core_suite/source_ad_non_literal_argument_gate.rs"]
mod source_ad_non_literal_argument_gate;
#[path = "core_suite/source_ad_norm_field_eps_gate.rs"]
mod source_ad_norm_field_eps_gate;
#[path = "core_suite/source_ad_numbers_gate.rs"]
mod source_ad_numbers_gate;
#[path = "core_suite/source_ad_rule_cert.rs"]
mod source_ad_rule_cert;
#[path = "core_suite/source_ad_user_fn_inline_gate.rs"]
mod source_ad_user_fn_inline_gate;
#[path = "core_suite/sparse_tensors_removed.rs"]
mod sparse_tensors_removed;
#[path = "core_suite/stdlib_foundation_gate.rs"]
mod stdlib_foundation_gate;
#[path = "core_suite/stdlib_quant_ops_gate.rs"]
mod stdlib_quant_ops_gate;
#[path = "core_suite/stmt_hold_gate.rs"]
mod stmt_hold_gate;
#[path = "core_suite/str_accumulator_gate.rs"]
mod str_accumulator_gate;
#[path = "core_suite/str_temporaries_gate.rs"]
mod str_temporaries_gate;
#[path = "core_suite/stream_migration_gpu_gate.rs"]
mod stream_migration_gpu_gate;
#[path = "core_suite/stream_ordering_gpu_gate.rs"]
mod stream_ordering_gpu_gate;
#[path = "core_suite/swiglu_fusion_gate.rs"]
mod swiglu_fusion_gate;
#[path = "core_suite/tape_clone_gate.rs"]
mod tape_clone_gate;
#[path = "core_suite/tape_dataloader_train_gate.rs"]
mod tape_dataloader_train_gate;
#[path = "core_suite/tape_element_write_gate.rs"]
mod tape_element_write_gate;
#[path = "core_suite/tape_fused_chain_gate.rs"]
mod tape_fused_chain_gate;
#[path = "core_suite/tape_gradient_gate.rs"]
mod tape_gradient_gate;
#[path = "core_suite/temp_scratch_cleanup_gate.rs"]
mod temp_scratch_cleanup_gate;
#[path = "core_suite/temporary_leak_gate.rs"]
mod temporary_leak_gate;
#[path = "core_suite/temporary_release_gate.rs"]
mod temporary_release_gate;
#[path = "core_suite/tensor_compound_assign_gate.rs"]
mod tensor_compound_assign_gate;
#[path = "core_suite/tensor_index_gate.rs"]
mod tensor_index_gate;
#[path = "core_suite/tensor_scalar_value_gate.rs"]
mod tensor_scalar_value_gate;
#[path = "core_suite/tied_embed_inplace_gate.rs"]
mod tied_embed_inplace_gate;
#[cfg(feature = "tokenizer-onig")]
#[path = "core_suite/tokbench_reference_encoder_gate.rs"]
mod tokbench_reference_encoder_gate;
#[path = "core_suite/toolchain_pin.rs"]
mod toolchain_pin;
#[path = "core_suite/trace_ops_gate.rs"]
mod trace_ops_gate;
#[path = "core_suite/train_block_nesting_gate.rs"]
mod train_block_nesting_gate;
#[path = "core_suite/train_checkpoint_gate.rs"]
mod train_checkpoint_gate;
#[path = "core_suite/train_checkpoint_resume_gpu.rs"]
mod train_checkpoint_resume_gpu;
#[path = "core_suite/train_config_contract_gate.rs"]
mod train_config_contract_gate;
#[path = "core_suite/train_config_resume_gate.rs"]
mod train_config_resume_gate;
#[path = "core_suite/train_on_step_loss_gate.rs"]
mod train_on_step_loss_gate;
#[path = "core_suite/train_outer_loss_gate.rs"]
mod train_outer_loss_gate;
#[path = "core_suite/train_param_assign_gate.rs"]
mod train_param_assign_gate;
#[path = "core_suite/train_resume_dataloader_gate.rs"]
mod train_resume_dataloader_gate;
#[path = "core_suite/train_sections_e2e.rs"]
mod train_sections_e2e;
#[path = "core_suite/train_step_counter_2p16_gate.rs"]
mod train_step_counter_2p16_gate;
#[path = "core_suite/train_step_model_field_alias_e2e.rs"]
mod train_step_model_field_alias_e2e;
#[path = "core_suite/train_unset_field_gate.rs"]
mod train_unset_field_gate;
#[path = "core_suite/tuple_passthrough_train_e2e.rs"]
mod tuple_passthrough_train_e2e;
#[path = "core_suite/untyped_float_gate.rs"]
mod untyped_float_gate;
#[path = "core_suite/untyped_member_access_gate.rs"]
mod untyped_member_access_gate;
#[path = "core_suite/untyped_model_param_gate.rs"]
mod untyped_model_param_gate;
#[path = "core_suite/untyped_ownership_gate.rs"]
mod untyped_ownership_gate;
#[path = "core_suite/untyped_result_keep_gate.rs"]
mod untyped_result_keep_gate;
#[path = "core_suite/untyped_store_gate.rs"]
mod untyped_store_gate;
#[path = "core_suite/view_chain_leak_gate.rs"]
mod view_chain_leak_gate;
#[path = "core_suite/view_consumers_gate.rs"]
mod view_consumers_gate;
#[path = "core_suite/view_release_gate.rs"]
mod view_release_gate;
#[path = "core_suite/vmath_threads_gate.rs"]
mod vmath_threads_gate;
#[path = "core_suite/walked_dict_gate.rs"]
mod walked_dict_gate;
#[path = "core_suite/walked_rebind_gate.rs"]
mod walked_rebind_gate;
#[path = "core_suite/weight_aware_sparse_weight_gate.rs"]
mod weight_aware_sparse_weight_gate;
#[path = "core_suite/weight_decay_groups_gate.rs"]
mod weight_decay_groups_gate;
#[path = "core_suite/weights_flag_binds_model_gate.rs"]
mod weights_flag_binds_model_gate;
