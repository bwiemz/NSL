//! Cold abort stubs for optional interop and experimental FFI symbols.
//!
//! When an optional Cargo feature (`interop-hub`, `interop-onnx`,
//! `experimental-*`) is disabled, the runtime strips those modules and provides
//! lightweight `#[cold]` stubs here so `nsl-abi` signature checks and linker
//! symbol resolution stay intact without pulling heavy crates or research
//! subsystems into default builds.

#[cold]
#[inline(never)]
fn feature_stub_abort(feature: &str, symbol: &str) -> ! {
    crate::nsl_log!(
        ERROR,
        "interop-stubs",
        "error: '{symbol}' requires building nsl-runtime with '--features {feature}'."
    );
    std::process::exit(1);
}

#[cfg(not(feature = "interop-hub"))]
#[unsafe(no_mangle)]
pub extern "C" fn nsl_hf_load(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64, _f: i64) -> i64 {
    feature_stub_abort("interop-hub", "nsl_hf_load");
}

#[cfg(not(feature = "interop-onnx"))]
pub mod onnx_stubs {
    use super::feature_stub_abort;

    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_trace_start() {
        feature_stub_abort("interop-onnx", "nsl_trace_start");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_trace_register_input(_a: i64, _b: i64) {
        feature_stub_abort("interop-onnx", "nsl_trace_register_input");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_trace_register_output(_a: i64, _b: i64) {
        feature_stub_abort("interop-onnx", "nsl_trace_register_output");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_trace_stop() -> i64 {
        feature_stub_abort("interop-onnx", "nsl_trace_stop");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_onnx_export(_a: i64, _b: i64, _c: i64) {
        feature_stub_abort("interop-onnx", "nsl_onnx_export");
    }
}
#[cfg(not(feature = "interop-onnx"))]
pub use onnx_stubs::*;

#[cfg(not(feature = "experimental-wrga"))]
pub mod wrga_stubs {
    use super::feature_stub_abort;

    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_adapter_fused_lora_matmul(
        _a: i64,
        _b: i64,
        _c: i64,
        _d: i64,
        _e: f64,
        _f: i64,
    ) -> i64 {
        feature_stub_abort("experimental-wrga", "nsl_adapter_fused_lora_matmul");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_adapter_fused_ia3_matmul(_a: i64, _b: i64, _c: i64, _d: i64) -> i64 {
        feature_stub_abort("experimental-wrga", "nsl_adapter_fused_ia3_matmul");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_adapter_fused_gatedlora_matmul(
        _a: i64,
        _b: i64,
        _c: i64,
        _d: i64,
        _e: f64,
        _f: i64,
        _g: i64,
    ) -> i64 {
        feature_stub_abort("experimental-wrga", "nsl_adapter_fused_gatedlora_matmul");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_wrga_register_fused_ptx(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64) {
        feature_stub_abort("experimental-wrga", "nsl_wrga_register_fused_ptx");
    }
}
#[cfg(not(feature = "experimental-wrga"))]
pub use wrga_stubs::*;

#[cfg(not(feature = "experimental-cpkd"))]
pub mod cpkd_stubs {
    use super::feature_stub_abort;

    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_fused_kl_ce_forward(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64,
        _a5: i64, _a6: i64, _a7: i64, _a8: i64, _a9: i64,
        _a10: i64, _a11: i64, _a12: i64, _a13: i64, _a14: i64,
        _a15: i64, _a16: i64, _a17: i64, _a18: i64, _a19: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cpkd", "nsl_fused_kl_ce_forward");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_fused_kl_ce_backward(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64,
        _a5: i64, _a6: i64, _a7: i64, _a8: i64, _a9: i64,
        _a10: i64, _a11: i64, _a12: i64, _a13: i64, _a14: i64,
        _a15: i64, _a16: i64, _a17: i64, _a18: i64, _a19: i64,
        _a20: i64, _a21: i64, _a22: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cpkd", "nsl_fused_kl_ce_backward");
    }
}
#[cfg(not(feature = "experimental-cpkd"))]
pub use cpkd_stubs::*;

#[cfg(not(feature = "experimental-cfie"))]
pub mod cfie_stubs {
    use super::feature_stub_abort;

    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_disagg_init(_a: i64, _b: i64, _c: i64, _d: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_disagg_init");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_disagg_get_role() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_disagg_get_role");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_disagg_get_rank() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_disagg_get_rank");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_disagg_destroy() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_disagg_destroy");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_disagg_worker_init(_a: i64, _b: i64, _c: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_disagg_worker_init");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_disagg_worker_destroy() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_disagg_worker_destroy");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_disagg_prefill_loop(_a: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_disagg_prefill_loop");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_disagg_decode_loop(_a: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_disagg_decode_loop");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_transfer_init(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_transfer_init");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_transfer_send(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_transfer_send");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_transfer_recv(_a: i64, _b: i64, _c: i64, _d: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_transfer_recv");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_transfer_destroy() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_transfer_destroy");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_init(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_init");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_init_gpu(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_init_gpu");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_alloc_seq(_a: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_alloc_seq");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_append(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_append");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_k_ptr(_a: i64, _b: i64, _c: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_k_ptr");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_v_ptr(_a: i64, _b: i64, _c: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_v_ptr");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_free_seq(_a: i64, _b: i64) {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_free_seq");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_seq_len(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_seq_len");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_seq_blocks(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_seq_blocks");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_seq_num_blocks(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_seq_num_blocks");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_utilization(_a: i64) -> f64 {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_utilization");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_kv_cache_destroy(_a: i64) {
        feature_stub_abort("experimental-cfie", "nsl_kv_cache_destroy");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_serve_init(_a: i64, _b: i64, _c: i64, _d: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_serve_init");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_serve_destroy() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_serve_destroy");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_kv_slots_init(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_kv_slots_init");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_kv_slot_acquire() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_kv_slot_acquire");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_kv_slot_release(_a: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_kv_slot_release");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_kv_slot_advance(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_kv_slot_advance");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_kv_slot_rollback(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_kv_slot_rollback");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_register_kernel(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64,
        _a5: i64, _a6: i64, _a7: i64, _a8: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_register_kernel");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_kv_pool_alloc(_a: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_kv_pool_alloc");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_engine_finalize() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_engine_finalize");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_engine_destroy() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_engine_destroy");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_upload_weight_f16(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_upload_weight_f16");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_upload_weight_f32(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_upload_weight_f32");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_weights_reset() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_weights_reset");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_launch_fused_sample(
        _a: i64, _b: i64, _c: i64, _d: i64, _e: i64, _f: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_launch_fused_sample");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_launch_decode_block(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64, _a6: i64,
        _a7: i64, _a8: i64, _a9: i64, _a10: i64, _a11: i64, _a12: i64, _a13: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_launch_decode_block");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_decode_step(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64,
        _a6: i64, _a7: i64, _a8: i64, _a9: i64, _a10: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_decode_step");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_bind_model(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64, _a6: i64, _a7: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_bind_model");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_generate(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64, _a6: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_generate");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_generate_reset() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_generate_reset");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_tokens_to_tensor(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_tokens_to_tensor");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_tensor_to_tokens(_a: i64, _b: i64, _c: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_tensor_to_tokens");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_bind_draft_model(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64, _a6: i64, _a7: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_bind_draft_model");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_draft_pool_alloc(_a: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_draft_pool_alloc");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_draft_reset() -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_draft_reset");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_launch_draft_block(_a: i64, _b: i64, _c: i64, _d: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_launch_draft_block");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_launch_draft_sample(_a: i64, _b: i64, _c: i64, _d: i64) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_launch_draft_sample");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_cfie_speculative_generate(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64, _a6: i64, _a7: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_cfie_speculative_generate");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_speculative_decode_step(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64, _a6: i64, _a7: i64, _a8: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cfie", "nsl_speculative_decode_step");
    }
}
#[cfg(not(feature = "experimental-cfie"))]
pub use cfie_stubs::*;

#[cfg(not(feature = "experimental-cpdt"))]
pub mod cpdt_stubs {
    use super::feature_stub_abort;

    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero3_reduce_grad_slot(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero3_reduce_grad_slot");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_tp_init() -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_tp_init");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_tp_rank() -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_tp_rank");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_tp_world_size() -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_tp_world_size");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_tp_all_reduce_sum(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_tp_all_reduce_sum");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_tp_all_gather(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_tp_all_gather");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_tp_broadcast(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_tp_broadcast");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_tp_barrier() -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_tp_barrier");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_tp_destroy() -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_tp_destroy");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_pipeline_init(_a: i64, _b: i64, _c: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_pipeline_init");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_pipeline_send(_a: i64, _b: i64, _c: i64, _d: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_pipeline_send");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_pipeline_recv(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64, _f: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_pipeline_recv");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_pipeline_send_grad(_a: i64, _b: i64, _c: i64, _d: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_pipeline_send_grad");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_pipeline_recv_grad(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64, _f: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_pipeline_recv_grad");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_pipeline_barrier() -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_pipeline_barrier");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_pipeline_destroy() -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_pipeline_destroy");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero_init(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero_init");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero_partition_bytes(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero_partition_bytes");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero_destroy() -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero_destroy");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero_reduce_grads(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero_reduce_grads");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero_step() -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero_step");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero_sync_params(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero_sync_params");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero_owns_param(_a: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero_owns_param");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero_owned_step_indices(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero_owned_step_indices");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero3_enable() -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero3_enable");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero3_note_param(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero3_note_param");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero3_mark_elementwise(_a: i64, _b: i64, _c: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero3_mark_elementwise");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero3_alloc_elem_moment(_a: i64, _b: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero3_alloc_elem_moment");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero3_elem_adamw_step(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64,
        _f0: f64, _f1: f64, _f2: f64, _f3: f64, _f4: f64, _f5: f64, _f6: f64, _f7: f64, _f8: f64,
    ) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero3_elem_adamw_step");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero3_elem_sr_adamw_step(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64,
        _f0: f64, _f1: f64, _f2: f64, _f3: f64, _f4: f64, _f5: f64, _f6: f64, _f7: f64, _f8: f64,
        _a4: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero3_elem_sr_adamw_step");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero_note_optim_alloc(_a: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero_note_optim_alloc");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_zero_note_replicated_optim_alloc(_a: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_zero_note_replicated_optim_alloc");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_moe_scatter(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64, _f: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_moe_scatter");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_moe_gather(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64, _a6: i64, _a7: i64, _a8: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_moe_gather");
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_moe_dispatch_full(_a: i64, _b: i64, _c: i64, _d: i64, _e: i64) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_moe_dispatch_full");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_moe_dispatch_full_v2(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64, _a6: i64, _a7: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_moe_dispatch_full_v2");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_moe_dispatch_full_v3(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64,
        _a6: i64, _a7: i64, _a8: i64, _a9: i64, _a10: i64, _a11: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_moe_dispatch_full_v3");
    }
    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub extern "C" fn nsl_moe_dispatch_full_v4(
        _a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64, _a6: i64,
        _a7: i64, _a8: i64, _a9: i64, _a10: i64, _a11: i64, _a12: i64, _a13: i64,
    ) -> i64 {
        feature_stub_abort("experimental-cpdt", "nsl_moe_dispatch_full_v4");
    }
}
#[cfg(not(feature = "experimental-cpdt"))]
pub use cpdt_stubs::*;
