#![allow(dead_code, unused_imports, unused_variables, clippy::all)]

#[path = "core_suite/alloc_pool_guard.rs"]
mod alloc_pool_guard;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/backward_does_not_consult_live_tape.rs"]
mod backward_does_not_consult_live_tape;
#[path = "core_suite/ccr_compress_dtype_refusal.rs"]
mod ccr_compress_dtype_refusal;
#[path = "core_suite/checkpoint_views.rs"]
mod checkpoint_views;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/cross_thread_backward.rs"]
mod cross_thread_backward;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/desc_tape_id_roundtrip.rs"]
mod desc_tape_id_roundtrip;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/double_backward_returns_typed_error.rs"]
mod double_backward_returns_typed_error;
#[path = "core_suite/export_registry_populates_eagerly.rs"]
mod export_registry_populates_eagerly;
#[path = "core_suite/export_tuple_marshaling.rs"]
mod export_tuple_marshaling;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/forward_in_progress_returned_on_reentry.rs"]
mod forward_in_progress_returned_on_reentry;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/fp8_cast.rs"]
mod fp8_cast;
#[path = "core_suite/fused_ew_fallback.rs"]
mod fused_ew_fallback;
#[path = "core_suite/grad_context_magic_validation.rs"]
mod grad_context_magic_validation;
#[path = "core_suite/grad_context_struct_basics.rs"]
mod grad_context_struct_basics;
#[path = "core_suite/half_precision_ops.rs"]
mod half_precision_ops;
#[path = "core_suite/health_collector.rs"]
mod health_collector;
#[path = "core_suite/health_ffi.rs"]
mod health_ffi;
#[path = "core_suite/inspect_ffi.rs"]
mod inspect_ffi;
#[path = "core_suite/inspect_format.rs"]
mod inspect_format;
#[path = "core_suite/mixed_dtype_refusal.rs"]
mod mixed_dtype_refusal;
#[path = "core_suite/model_checkpoint_dtype_tags.rs"]
mod model_checkpoint_dtype_tags;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/multi_context_in_flight.rs"]
mod multi_context_in_flight;
#[path = "core_suite/operand_size_refusal.rs"]
mod operand_size_refusal;
#[path = "core_suite/profiler_collector.rs"]
mod profiler_collector;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/raii_guard_clears_tape_on_panic.rs"]
mod raii_guard_clears_tape_on_panic;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/run_backward_core_matches_tape_backward.rs"]
mod run_backward_core_matches_tape_backward;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/tape_activity_pruning.rs"]
mod tape_activity_pruning;
#[cfg(feature = "test-hooks")]
#[path = "core_suite/tape_backward_memory.rs"]
mod tape_backward_memory;
#[path = "core_suite/tensor_handle_magic_gate.rs"]
mod tensor_handle_magic_gate;
#[path = "core_suite/thread_local_inventory_drift.rs"]
mod thread_local_inventory_drift;
