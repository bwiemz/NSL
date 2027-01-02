#![allow(dead_code, unused_imports, unused_variables, clippy::all)]

#[cfg(feature = "interop")]
#[path = "interop_suite/auto_generated_model_create_populates_registry.rs"]
mod auto_generated_model_create_populates_registry;
#[cfg(feature = "interop")]
#[path = "interop_suite/dlpack_unsupported_dtype_refusal.rs"]
mod dlpack_unsupported_dtype_refusal;
#[cfg(feature = "interop")]
#[path = "interop_suite/forward_wrapper_matches_named_call.rs"]
mod forward_wrapper_matches_named_call;
#[cfg(feature = "interop")]
#[path = "interop_suite/model_call_dispatches_to_named_export.rs"]
mod model_call_dispatches_to_named_export;
#[cfg(feature = "interop")]
#[path = "interop_suite/model_call_returns_error_on_unknown_name.rs"]
mod model_call_returns_error_on_unknown_name;
#[cfg(feature = "interop")]
#[path = "interop_suite/model_create_populates_registry.rs"]
mod model_create_populates_registry;
#[cfg(feature = "interop")]
#[path = "interop_suite/model_lookup_function_returns_same_pointer.rs"]
mod model_lookup_function_returns_same_pointer;
#[cfg(feature = "onnx-rt-op")]
#[path = "interop_suite/onnx_rt_compute_bridge.rs"]
mod onnx_rt_compute_bridge;
#[cfg(feature = "onnx-rt-op")]
#[path = "interop_suite/onnx_rt_register_custom_ops.rs"]
mod onnx_rt_register_custom_ops;
