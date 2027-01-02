//! Per-`@export` C-ABI wrapper emission.
//!
//! See docs/superpowers/specs/2026-04-15-m62-c-wrappers-design.md.

use crate::c_header::{ExportDtype, ExportInfo, ExportTypeInfo};
use crate::error::CodegenError;
use cranelift_codegen::ir::{types, AbiParam, Signature};
use cranelift_codegen::isa::CallConv;
use cranelift_module::FuncId;

#[derive(Clone, Debug)]
pub struct ExportWrapper {
    pub impl_func_id: FuncId,
    pub impl_sig: Signature,
    pub wrapper_func_id: FuncId,
    /// Non-preemptible sibling of `wrapper_func_id` (`Linkage::Local`,
    /// symbol `__nsl_typed_local_<name>`) holding the REAL typed-wrapper
    /// body; the exported `<name>` is a thin forwarder to it. Every
    /// INTERNAL call (the dispatch wrapper) targets this one: a call to the
    /// exported name goes through the PLT because default-visibility ELF
    /// symbols are preemptible, and BOTH directions of that preemption were
    /// observed as live bugs — libm's `gamma(3)` capturing an export named
    /// `gamma` inside a Python process, and (with -Bsymbolic-functions as
    /// the attempted fix) an export named `log` capturing the statically
    /// linked runtime's own libm `log` calls. Local symbols bind at static
    /// link time and are immune in both directions.
    pub local_func_id: FuncId,
    pub raw_name: String,
    pub export_info: ExportInfo,
    /// True if this wraps a model method — wrapper must thread
    /// model.weight_ptrs + num_weights into the impl call.
    pub is_model_method: bool,
}

/// The ABI slot a scalar `@export` parameter occupies.
///
/// Everything that is not exactly I32/I64/F32/F64 is widened to a 64-bit
/// slot. `c_header::c_type_for_scalar` DERIVES the header's spelling from this
/// function rather than mapping `ExportDtype` a second time — the two used to
/// map independently, so `u8` was declared `uint8_t` in the header against a
/// callee reading a full 64-bit register whose upper half the C caller never
/// set.
pub(crate) fn cranelift_type_for_scalar(dtype: ExportDtype) -> cranelift_codegen::ir::Type {
    match dtype {
        ExportDtype::I32 => types::I32,
        ExportDtype::I64 => types::I64,
        ExportDtype::F32 => types::F32,
        ExportDtype::F64 => types::F64,
        _ => types::I64,
    }
}

pub fn build_c_abi_wrapper_signature(
    export_info: &ExportInfo,
    call_conv: CallConv,
) -> Signature {
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(types::I64)); // NslModel*

    for param in &export_info.params {
        match &param.ty {
            ExportTypeInfo::Tensor { .. } => sig.params.push(AbiParam::new(types::I64)),
            ExportTypeInfo::Scalar(dt) => {
                sig.params.push(AbiParam::new(cranelift_type_for_scalar(*dt)))
            }
            // Two slots, matching the C header's
            // `const NslTensorDesc* {name}_items, int32_t {name}_count`.
            // (Safe ABI change: tuple-param wrappers were previously refused
            // at compile time, so no existing binary links against the old
            // single-slot shape.)
            ExportTypeInfo::Tuple(_) => {
                sig.params.push(AbiParam::new(types::I64));
                sig.params.push(AbiParam::new(types::I32));
            }
        }
    }

    match &export_info.return_type {
        ExportTypeInfo::Tensor { .. } | ExportTypeInfo::Scalar(_) => {
            sig.params.push(AbiParam::new(types::I64));
        }
        ExportTypeInfo::Tuple(_) => {
            sig.params.push(AbiParam::new(types::I64));
            sig.params.push(AbiParam::new(types::I64));
        }
    }

    sig.returns.push(AbiParam::new(types::I32));
    sig
}

use crate::compiler::Compiler;
use cranelift_codegen::ir::{
    condcodes::IntCC, types as cw_types, AbiParam as CwAbiParam, Function, InstBuilder, MemFlagsData,
    Signature as CwSignature, UserFuncName,
};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{DataDescription, Linkage as ModuleLinkage, Module};

/// Size of the C-ABI `NslTensorDesc` struct in bytes — `sizeof` of the
/// `repr(C)` struct itself (`nsl_abi::wire::tensor_desc`, roadmap A3), so
/// the per-element pointer offsets the packed-array dispatch wrapper
/// computes and the scratch stack slots it allocates cannot drift from the
/// layout the runtime implements. The layout (48 bytes, 8-byte aligned;
/// `tape_id: i64` at offset 40 for the Spec B per-call grad context) is
/// documented and constant-asserted there; `c_header_snapshot` pins the
/// emitted C header to it and `c_header_compiles` re-checks it from C.
pub(crate) const NSL_TENSOR_DESC_SIZE: i64 = nsl_abi::wire::tensor_desc::SIZE as i64;

pub fn emit_c_abi_wrapper(
    compiler: &mut Compiler,
    wrapper: &ExportWrapper,
) -> Result<(), CodegenError> {
    // GRAD SCOPE: @export dispatch is INFERENCE-ONLY. The wrapper does NOT
    // start a tape over weight_ptrs or record any per-call grad state.
    // Spec B T8 removed the previous model-level grad slots
    // (`grad_enabled`, `last_forward_outputs`, `nsl_model_enable_grad`); the
    // backward pass now reads from a `GradContext` produced by the
    // grad-context bridge (see `grad_context.rs`). An @export wrapper still
    // can't drive training autograd today because the inputs are wrapped via
    // `nsl_desc_to_tensor` into fresh tensors whose tape_ids do not match
    // the model's weight tensors — closing that remains a follow-up.
    let call_conv = compiler.module.target_config().default_call_conv;
    let wrapper_sig = build_c_abi_wrapper_signature(&wrapper.export_info, call_conv);

    let mut ctx = Context::for_function(Function::with_name_signature(
        UserFuncName::user(0, compiler.next_func_index()),
        wrapper_sig,
    ));
    let mut fn_builder_ctx = FunctionBuilderContext::new();

    {
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fn_builder_ctx);

        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        builder.seal_block(entry);

        let params: Vec<_> = builder.block_params(entry).to_vec();
        let model_ptr = params[0];

        // ── Null-check NslModel* ──────────────────────────────────────────────
        let err_block = builder.create_block();
        let ok_block = builder.create_block();
        let zero_i64 = builder.ins().iconst(cw_types::I64, 0);
        let is_null = builder.ins().icmp(IntCC::Equal, model_ptr, zero_i64);
        builder.ins().brif(is_null, err_block, &[], ok_block, &[]);

        // Error path
        builder.switch_to_block(err_block);
        builder.seal_block(err_block);
        emit_set_error(&mut builder, &mut compiler.module, "null model pointer")?;
        let neg_one = builder.ins().iconst(cw_types::I32, -1);
        builder.ins().return_(&[neg_one]);

        // Happy path
        builder.switch_to_block(ok_block);
        builder.seal_block(ok_block);

        // ── If model method, extract weight_ptrs + num_weights and prepend ───
        let mut leading_args: Vec<cranelift_codegen::ir::Value> = Vec::new();
        if wrapper.is_model_method {
            let w_ptrs =
                call_model_get_weight_ptrs(&mut builder, &mut compiler.module, model_ptr)?;
            let n_weights =
                call_model_get_num_weights(&mut builder, &mut compiler.module, model_ptr)?;
            leading_args.push(w_ptrs);
            leading_args.push(n_weights);
        }

        // ── Convert tensor inputs; pass scalars through ───────────────────────
        // `param_cursor` walks the wrapper's C-ABI slots explicitly because a
        // tuple parameter occupies TWO slots (items ptr + i32 count).
        let mut internal_args: Vec<cranelift_codegen::ir::Value> = leading_args;
        let mut tensor_inputs_to_free: Vec<cranelift_codegen::ir::Value> = Vec::new();
        let mut lists_to_free: Vec<cranelift_codegen::ir::Value> = Vec::new();
        let mut param_cursor = 1usize; // params[0] is NslModel*

        for param in wrapper.export_info.params.iter() {
            match &param.ty {
                ExportTypeInfo::Tensor { dtype, device, .. } => {
                    let arg_val = params[param_cursor];
                    param_cursor += 1;
                    let tensor = call_desc_to_tensor_expect(
                        &mut builder,
                        &mut compiler.module,
                        arg_val,
                        *dtype,
                        *device,
                    )?;
                    let msg = format!("parameter '{}' of '{}'", param.name, wrapper.raw_name);
                    emit_null_tensor_guard(
                        &mut builder,
                        &mut compiler.module,
                        tensor,
                        &msg,
                        &tensor_inputs_to_free,
                        &lists_to_free,
                    )?;
                    internal_args.push(tensor);
                    tensor_inputs_to_free.push(tensor);
                }
                ExportTypeInfo::Scalar(_) => {
                    internal_args.push(params[param_cursor]);
                    param_cursor += 1;
                }
                ExportTypeInfo::Tuple(elems) => {
                    // v1 scope: every element must be a tensor — the C ABI
                    // types the items array as NslTensorDesc*.
                    if elems
                        .iter()
                        .any(|e| !matches!(e, ExportTypeInfo::Tensor { .. }))
                    {
                        return Err(CodegenError::new(format!(
                            "@export tuple parameter for '{}' may only contain \
                             tensors (the C ABI passes an NslTensorDesc array); \
                             pass scalars as separate parameters",
                            wrapper.raw_name
                        )));
                    }
                    let items_ptr = params[param_cursor];
                    let count_val = params[param_cursor + 1];
                    param_cursor += 2;

                    // Runtime arity guard: the caller's count must match the
                    // compile-time tuple arity or unpacking would read past
                    // the caller's array.
                    let arity_i32 = builder.ins().iconst(cw_types::I32, elems.len() as i64);
                    let count_err = builder.create_block();
                    let count_ok = builder.create_block();
                    let count_bad =
                        builder
                            .ins()
                            .icmp(IntCC::NotEqual, count_val, arity_i32);
                    builder.ins().brif(count_bad, count_err, &[], count_ok, &[]);
                    builder.switch_to_block(count_err);
                    builder.seal_block(count_err);
                    let msg = format!(
                        "tuple parameter count mismatch for '{}' (expected {})",
                        wrapper.raw_name,
                        elems.len()
                    );
                    emit_set_error(&mut builder, &mut compiler.module, &msg)?;
                    let neg_one = builder.ins().iconst(cw_types::I32, -1);
                    builder.ins().return_(&[neg_one]);
                    builder.switch_to_block(count_ok);
                    builder.seal_block(count_ok);

                    // Unpack each desc into a tensor and collect them into the
                    // NslList that IS the tuple's runtime representation.
                    let list = call_nsl_list_new(&mut builder, &mut compiler.module)?;
                    for (k, elem) in elems.iter().enumerate() {
                        let off = (k as i64) * NSL_TENSOR_DESC_SIZE;
                        let desc_ptr = if off == 0 {
                            items_ptr
                        } else {
                            builder.ins().iadd_imm_s(items_ptr, off)
                        };
                        let ExportTypeInfo::Tensor { dtype, device, .. } = elem else {
                            unreachable!("checked above: every tuple element is a tensor");
                        };
                        let tensor = call_desc_to_tensor_expect(
                            &mut builder,
                            &mut compiler.module,
                            desc_ptr,
                            *dtype,
                            *device,
                        )?;
                        let msg = format!(
                            "tuple parameter '{}' element {} of '{}'",
                            param.name, k, wrapper.raw_name
                        );
                        // `list` is live but not yet in `lists_to_free`; pass it
                        // explicitly so the refusal path releases it too.
                        let mut lists_live = lists_to_free.clone();
                        lists_live.push(list);
                        emit_null_tensor_guard(
                            &mut builder,
                            &mut compiler.module,
                            tensor,
                            &msg,
                            &tensor_inputs_to_free,
                            &lists_live,
                        )?;
                        call_nsl_list_push(&mut builder, &mut compiler.module, list, tensor)?;
                        tensor_inputs_to_free.push(tensor);
                    }
                    internal_args.push(list);
                    lists_to_free.push(list);
                }
            }
        }

        // ── Call the internal implementation ──────────────────────────────────
        let impl_ref = compiler
            .module
            .declare_func_in_func(wrapper.impl_func_id, builder.func);
        let call_inst = builder.ins().call(impl_ref, &internal_args);
        let impl_rets = builder.inst_results(call_inst).to_vec();

        // ── Write result into caller's __ret(s) ───────────────────────────────
        // NOTE: nsl_tensor_to_desc_ffi copies raw data/shape/strides pointers into
        // the caller's NslTensorDesc — it does NOT deep-copy the buffer. The result
        // NslTensor struct leaks (~80 bytes/call). Same pattern as nsl_model_forward.
        // A proper fix (memcpy + free, or caller-side nsl_desc_free_data) is deferred.
        match &wrapper.export_info.return_type {
            ExportTypeInfo::Tensor { dtype, device, .. } => {
                let ret_desc_ptr = params[param_cursor];
                let result_tensor = impl_rets[0];
                let ctx = format!("the result of '{}'", wrapper.raw_name);
                emit_result_check(
                    &mut builder,
                    &mut compiler.module,
                    result_tensor,
                    *dtype,
                    *device,
                    &ctx,
                    &tensor_inputs_to_free,
                    &lists_to_free,
                )?;
                call_tensor_to_desc_ffi(
                    &mut builder,
                    &mut compiler.module,
                    result_tensor,
                    ret_desc_ptr,
                )?;
            }
            ExportTypeInfo::Scalar(_) => {
                let ret_ptr = params[param_cursor];
                let scalar_val = impl_rets[0];
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), scalar_val, ret_ptr, 0);
            }
            ExportTypeInfo::Tuple(elems) => {
                // v1 scope mirrors tuple params: all elements must be tensors
                // (the C ABI's __rets is an NslTensorDesc array).
                if elems
                    .iter()
                    .any(|e| !matches!(e, ExportTypeInfo::Tensor { .. }))
                {
                    return Err(CodegenError::new(format!(
                        "@export tuple return for '{}' may only contain tensors \
                         (the C ABI writes an NslTensorDesc array)",
                        wrapper.raw_name
                    )));
                }
                let rets_ptr = params[param_cursor];
                let num_rets_ptr = params[param_cursor + 1];
                // The impl returns the tuple as one NslList handle.
                let list = impl_rets[0];

                // Defensive arity guard: a mismatched list would over/under-run
                // the caller's __rets array.
                let list_len = call_nsl_list_len(&mut builder, &mut compiler.module, list)?;
                let arity_i64 = builder.ins().iconst(cw_types::I64, elems.len() as i64);
                let len_err = builder.create_block();
                let len_ok = builder.create_block();
                let len_bad = builder.ins().icmp(IntCC::NotEqual, list_len, arity_i64);
                builder.ins().brif(len_bad, len_err, &[], len_ok, &[]);
                builder.switch_to_block(len_err);
                builder.seal_block(len_err);
                let msg = format!(
                    "tuple return arity mismatch for '{}' (expected {})",
                    wrapper.raw_name,
                    elems.len()
                );
                emit_set_error(&mut builder, &mut compiler.module, &msg)?;
                let neg_one = builder.ins().iconst(cw_types::I32, -1);
                builder.ins().return_(&[neg_one]);
                builder.switch_to_block(len_ok);
                builder.seal_block(len_ok);

                // Every element is checked before any is written, so a refused
                // result leaves the caller's __rets untouched.
                let mut elems_out = Vec::with_capacity(elems.len());
                for (k, decl) in elems.iter().enumerate() {
                    let idx = builder.ins().iconst(cw_types::I64, k as i64);
                    let elem =
                        call_nsl_list_get(&mut builder, &mut compiler.module, list, idx)?;
                    let ExportTypeInfo::Tensor { dtype, device, .. } = decl else {
                        unreachable!("checked above: every tuple element is a tensor");
                    };
                    let ctx = format!("element {k} of the result of '{}'", wrapper.raw_name);
                    emit_result_check(
                        &mut builder,
                        &mut compiler.module,
                        elem,
                        *dtype,
                        *device,
                        &ctx,
                        &tensor_inputs_to_free,
                        &lists_to_free,
                    )?;
                    elems_out.push(elem);
                }
                for (k, elem) in elems_out.into_iter().enumerate() {
                    let off = (k as i64) * NSL_TENSOR_DESC_SIZE;
                    let dst = if off == 0 {
                        rets_ptr
                    } else {
                        builder.ins().iadd_imm_s(rets_ptr, off)
                    };
                    // NOTE: like the single-Tensor return above, the element
                    // NslTensor structs intentionally leak (~80 bytes each) —
                    // the descs alias their buffers, so freeing here would
                    // dangle the caller's data pointers.
                    call_tensor_to_desc_ffi(&mut builder, &mut compiler.module, elem, dst)?;
                }
                // Free the list container itself (just the i64 vec, not the
                // element tensors).
                call_nsl_list_free(&mut builder, &mut compiler.module, list)?;
                let arity_out = builder.ins().iconst(cw_types::I32, elems.len() as i64);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), arity_out, num_rets_ptr, 0);
            }
        }

        // ── Free wrapper tensor structs ───────────────────────────────────────
        for t in tensor_inputs_to_free {
            call_nsl_tensor_free(&mut builder, &mut compiler.module, t)?;
        }
        for l in lists_to_free {
            call_nsl_list_free(&mut builder, &mut compiler.module, l)?;
        }

        let zero_ret = builder.ins().iconst(cw_types::I32, 0);
        builder.ins().return_(&[zero_ret]);
        builder.finalize(compiler.module.target_config());
    }

    // The REAL body lands in the non-preemptible local sibling; internal
    // callers (the dispatch wrapper) target it directly. See
    // `ExportWrapper::local_func_id` for the two live interposition bugs
    // this split closes.
    compiler
        .module
        .define_function(wrapper.local_func_id, &mut ctx)
        .map_err(|e| CodegenError::new(format!("define local wrapper fn: {e:?}")))?;

    emit_export_forwarder(compiler, wrapper)?;
    Ok(())
}

/// Define the EXPORTED `<name>` symbol as a thin forwarder into the local
/// sibling that holds the real typed-wrapper body. External hosts keep the
/// exact ABI and symbol they always had; only the symbol's body changed
/// from "the wrapper" to "call the wrapper".
fn emit_export_forwarder(
    compiler: &mut Compiler,
    wrapper: &ExportWrapper,
) -> Result<(), CodegenError> {
    let call_conv = compiler.module.target_config().default_call_conv;
    let sig = build_c_abi_wrapper_signature(&wrapper.export_info, call_conv);
    let mut ctx = Context::for_function(Function::with_name_signature(
        UserFuncName::user(0, compiler.next_func_index()),
        sig,
    ));
    let mut fb_ctx = FunctionBuilderContext::new();
    {
        let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = fb.create_block();
        fb.append_block_params_for_function_params(entry);
        fb.switch_to_block(entry);
        fb.seal_block(entry);
        let args: Vec<_> = fb.block_params(entry).to_vec();
        let local_ref = compiler
            .module
            .declare_func_in_func(wrapper.local_func_id, fb.func);
        let call = fb.ins().call(local_ref, &args);
        let rets = fb.inst_results(call).to_vec();
        fb.ins().return_(&rets);
        fb.finalize(compiler.module.target_config());
    }
    compiler
        .module
        .define_function(wrapper.wrapper_func_id, &mut ctx)
        .map_err(|e| CodegenError::new(format!("define export forwarder: {e:?}")))?;
    Ok(())
}

/// Build the signature for the packed-array dispatch wrapper:
///
///   `fn <name>__nsl_dispatch(
///        model_ptr: i64,
///        inputs_desc_ptr: i64,
///        num_inputs: i64,
///        outputs_desc_ptr: i64,
///        num_outputs: i64,
///    ) -> i64`
///
/// This is the signature `ExportRegistry::lookup` consumers expect
/// (matches `ExportFnPtr` in `nsl-runtime/src/c_api/exports.rs`).
pub fn build_dispatch_wrapper_signature(call_conv: CallConv) -> Signature {
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(types::I64)); // model_ptr
    sig.params.push(AbiParam::new(types::I64)); // inputs_desc_ptr
    sig.params.push(AbiParam::new(types::I64)); // num_inputs
    sig.params.push(AbiParam::new(types::I64)); // outputs_desc_ptr
    sig.params.push(AbiParam::new(types::I64)); // num_outputs
    sig.returns.push(AbiParam::new(types::I64));
    sig
}

/// Emit the packed-array sibling wrapper `<symbol>__nsl_dispatch`.
///
/// This wrapper consumes the `nsl_model_call` ABI (model + input/output
/// descriptor arrays + counts) and forwards into the existing typed
/// individual-arg wrapper (`emit_c_abi_wrapper`'s output). Semantics are
/// identical to the typed wrapper; only the entry ABI differs.
///
/// Only tensor-typed parameters and a single-tensor (or single-scalar)
/// return are supported. Other shapes (scalar params, tuple returns)
/// fall back to an error stub that sets the thread-local error and
/// returns -1 — the registry will still find the symbol, so dispatch
/// callers get a clear runtime error rather than a missing-symbol
/// dlopen failure.
pub fn emit_c_abi_dispatch_wrapper(
    compiler: &mut Compiler,
    wrapper: &ExportWrapper,
) -> Result<(), CodegenError> {
    let call_conv = compiler.module.target_config().default_call_conv;
    let dispatch_sig = build_dispatch_wrapper_signature(call_conv);
    let dispatch_symbol = format!("{}__nsl_dispatch", wrapper.export_info.symbol_name);

    let dispatch_fn_id = compiler
        .module
        .declare_function(&dispatch_symbol, ModuleLinkage::Export, &dispatch_sig)
        .map_err(|e| {
            CodegenError::new(format!(
                "declare dispatch wrapper '{dispatch_symbol}': {e:?}"
            ))
        })?;

    // Determine whether this signature is dispatch-compatible.
    //   - All params must be tensors (packed-array ABI has no scalar slots).
    //   - Return must be a single Tensor, or a Scalar(f64) (single output
    //     desc). Non-f64 scalar returns are routed to the refusal stub: the
    //     scalar apply helper stores exactly 8 f64 bits and tags the desc
    //     dtype 0, so any other width/interpretation would mislabel the
    //     caller's read. (Before item 7 EVERY scalar return here was worse
    //     than unsupported — the typed wrapper stores the scalar bits where
    //     the scratch desc's data POINTER lives, and the old flow handed
    //     that desc to `nsl_dispatch_apply_result`, which memcpy'd FROM the
    //     value-reinterpreted-as-address: a wild read on every call.)
    let all_tensor_params = wrapper
        .export_info
        .params
        .iter()
        .all(|p| matches!(p.ty, ExportTypeInfo::Tensor { .. }));
    let scalar_f64_return = matches!(
        wrapper.export_info.return_type,
        ExportTypeInfo::Scalar(crate::c_header::ExportDtype::F64)
    );
    let single_output = matches!(
        wrapper.export_info.return_type,
        ExportTypeInfo::Tensor { .. }
    ) || scalar_f64_return;
    let supported = all_tensor_params && single_output;

    let expected_inputs = wrapper.export_info.params.len() as i64;
    let expected_outputs: i64 = 1; // tuple returns not supported in v1

    let mut ctx = Context::for_function(Function::with_name_signature(
        UserFuncName::user(0, compiler.next_func_index()),
        dispatch_sig,
    ));
    let mut fn_builder_ctx = FunctionBuilderContext::new();

    {
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fn_builder_ctx);

        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        builder.seal_block(entry);

        let params: Vec<_> = builder.block_params(entry).to_vec();
        let model_ptr = params[0];
        let inputs_ptr = params[1];
        let num_inputs = params[2];
        let outputs_ptr = params[3];
        let num_outputs = params[4];

        if !supported {
            // Emit a stub that sets the thread-local error and returns -1.
            // The symbol still exists so the registry's dlsym succeeds, but
            // any call routes to a clear error rather than miscompiling.
            let msg = format!(
                "export '{}' has a signature unsupported by nsl_model_call \
                 (only all-Tensor params + single Tensor/Scalar-f64 return are \
                 dispatchable)",
                wrapper.export_info.raw_name
            );
            emit_set_error(&mut builder, &mut compiler.module, &msg)?;
            let neg_one = builder.ins().iconst(cw_types::I64, -1);
            builder.ins().return_(&[neg_one]);
            builder.finalize(compiler.module.target_config());

            compiler
                .module
                .define_function(dispatch_fn_id, &mut ctx)
                .map_err(|e| CodegenError::new(format!("define dispatch wrapper stub: {e:?}")))?;
            return Ok(());
        }

        // ── Validate arity ───────────────────────────────────────────────
        let err_block = builder.create_block();
        let check_outputs_block = builder.create_block();
        let dispatch_block = builder.create_block();

        let expected_in_val = builder.ins().iconst(cw_types::I64, expected_inputs);
        let in_eq = builder
            .ins()
            .icmp(IntCC::Equal, num_inputs, expected_in_val);
        builder
            .ins()
            .brif(in_eq, check_outputs_block, &[], err_block, &[]);

        builder.switch_to_block(check_outputs_block);
        builder.seal_block(check_outputs_block);
        let expected_out_val = builder.ins().iconst(cw_types::I64, expected_outputs);
        let out_eq = builder
            .ins()
            .icmp(IntCC::Equal, num_outputs, expected_out_val);
        builder
            .ins()
            .brif(out_eq, dispatch_block, &[], err_block, &[]);

        // Error path: set error, return -1.
        builder.switch_to_block(err_block);
        builder.seal_block(err_block);
        let arity_msg = format!(
            "export '{}' arity mismatch (expected {} inputs, {} outputs)",
            wrapper.export_info.raw_name, expected_inputs, expected_outputs
        );
        emit_set_error(&mut builder, &mut compiler.module, &arity_msg)?;
        let neg_one = builder.ins().iconst(cw_types::I64, -1);
        builder.ins().return_(&[neg_one]);

        // Dispatch path: unpack descriptor pointers, stage a scratch output
        // desc, call the typed wrapper, then fold scratch into the caller's
        // preallocated output desc (memcpy data, mirror metadata).
        builder.switch_to_block(dispatch_block);
        builder.seal_block(dispatch_block);

        // Stack-allocate a scratch NslTensorDesc for the single output. The
        // typed wrapper writes its result tensor's metadata here (and we
        // don't want it overwriting the caller's `data` ptr — that's the
        // preallocated buffer we need to memcpy into below).
        let scratch_slot = builder.create_sized_stack_slot(
            cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                NSL_TENSOR_DESC_SIZE as u32,
                3, // align: 2^3 = 8 bytes (NslTensorDesc is 8-byte aligned)
            ),
        );
        let scratch_ptr = builder
            .ins()
            .stack_addr(cw_types::I64, scratch_slot, 0);
        // Zero-init scratch — typed wrapper will overwrite all 7 metadata
        // fields, but zeroing first guards against any field being skipped.
        let zero_i64_init = builder.ins().iconst(cw_types::I64, 0);
        for off in (0..NSL_TENSOR_DESC_SIZE).step_by(8) {
            builder
                .ins()
                .store(MemFlagsData::trusted(), zero_i64_init, scratch_ptr, off as i32);
        }

        // Call the LOCAL sibling, never the exported name: the exported
        // symbol is preemptible (see `ExportWrapper::local_func_id` — an
        // export named `gamma` was observed bound to libm's gamma(3) here).
        let typed_ref = compiler
            .module
            .declare_func_in_func(wrapper.local_func_id, builder.func);

        let mut typed_args: Vec<cranelift_codegen::ir::Value> = Vec::new();
        typed_args.push(model_ptr);

        // One pointer per tensor input: inputs_ptr + i * sizeof(NslTensorDesc).
        for i in 0..wrapper.export_info.params.len() {
            let off = (i as i64) * NSL_TENSOR_DESC_SIZE;
            let desc_ptr = if off == 0 {
                inputs_ptr
            } else {
                builder.ins().iadd_imm_s(inputs_ptr, off)
            };
            typed_args.push(desc_ptr);
        }

        // Single output: typed wrapper writes into scratch (not caller's
        // desc); we fold scratch back below. The arity check above
        // already verified num_outputs == 1, so passing one scratch
        // ret-desc slot is correct. (Tuple-return exports are routed to
        // the unsupported-stub branch.)
        typed_args.push(scratch_ptr);

        let call_inst = builder.ins().call(typed_ref, &typed_args);
        let rc_i32 = builder.inst_results(call_inst)[0];

        // If the typed wrapper failed, skip the copy and return its code.
        let fail_block = builder.create_block();
        let copy_block = builder.create_block();
        let zero_i32 = builder.ins().iconst(cw_types::I32, 0);
        let typed_ok = builder.ins().icmp(IntCC::Equal, rc_i32, zero_i32);
        builder.ins().brif(typed_ok, copy_block, &[], fail_block, &[]);

        builder.switch_to_block(fail_block);
        builder.seal_block(fail_block);
        let fail_rc = builder.ins().sextend(cw_types::I64, rc_i32);
        builder.ins().return_(&[fail_rc]);

        builder.switch_to_block(copy_block);
        builder.seal_block(copy_block);

        // Fold scratch → caller's preallocated output desc. Scalar returns
        // use the scalar sibling: the typed wrapper stored the raw f64 bits
        // at scratch offset 0 (the desc's data-pointer storage), so the
        // tensor apply helper must never see this desc — it would memcpy
        // FROM the scalar value reinterpreted as an address (the item-7
        // wild-read fix; see `nsl_dispatch_apply_scalar_result`).
        let apply_fn_name = if scalar_f64_return {
            "nsl_dispatch_apply_scalar_result"
        } else {
            "nsl_dispatch_apply_result"
        };
        let apply_fid = declare_runtime_fn(
            &mut compiler.module,
            apply_fn_name,
            &[cw_types::I64, cw_types::I64],
            &[cw_types::I64],
        )?;
        let apply_ref = compiler
            .module
            .declare_func_in_func(apply_fid, builder.func);
        let apply_call = builder
            .ins()
            .call(apply_ref, &[scratch_ptr, outputs_ptr]);
        let apply_rc = builder.inst_results(apply_call)[0];
        builder.ins().return_(&[apply_rc]);

        builder.finalize(compiler.module.target_config());
    }

    compiler
        .module
        .define_function(dispatch_fn_id, &mut ctx)
        .map_err(|e| CodegenError::new(format!("define dispatch wrapper fn: {e:?}")))?;
    Ok(())
}

// ── Runtime-call helpers ──────────────────────────────────────────────────

fn declare_runtime_fn(
    module: &mut cranelift_object::ObjectModule,
    name: &str,
    params: &[cranelift_codegen::ir::Type],
    returns: &[cranelift_codegen::ir::Type],
) -> Result<cranelift_module::FuncId, CodegenError> {
    let call_conv = module.target_config().default_call_conv;
    let mut sig = CwSignature::new(call_conv);
    for p in params {
        sig.params.push(CwAbiParam::new(*p));
    }
    for r in returns {
        sig.returns.push(CwAbiParam::new(*r));
    }
    module
        .declare_function(name, ModuleLinkage::Import, &sig)
        .map_err(|e| CodegenError::new(format!("declare {name}: {e:?}")))
}

/// Call `nsl_desc_to_tensor_expect(desc_ptr, tag, device) -> i64` — the
/// import, held to the declared dtype tag (`-1` = none) and device (`-1` = any).
fn call_desc_to_tensor_expect(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    desc_ptr: cranelift_codegen::ir::Value,
    dtype: crate::c_header::ExportDtype,
    device: crate::c_header::ExportDevice,
) -> Result<cranelift_codegen::ir::Value, CodegenError> {
    let fid = declare_runtime_fn(
        module,
        "nsl_desc_to_tensor_expect",
        &[cw_types::I64, cw_types::I64, cw_types::I64],
        &[cw_types::I64],
    )?;
    let fref = module.declare_func_in_func(fid, builder.func);
    let tag = builder.ins().iconst(cw_types::I64, dtype.capi_tag().unwrap_or(-1));
    let dev = builder.ins().iconst(cw_types::I64, device.capi_device());
    let call = builder.ins().call(fref, &[desc_ptr, tag, dev]);
    Ok(builder.inst_results(call)[0])
}

/// Call `nsl_list_new() -> i64` — allocates the NslList used as the runtime
/// representation of a tuple.
fn call_nsl_list_new(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
) -> Result<cranelift_codegen::ir::Value, CodegenError> {
    let fid = declare_runtime_fn(module, "nsl_list_new", &[], &[cw_types::I64])?;
    let fref = module.declare_func_in_func(fid, builder.func);
    let call = builder.ins().call(fref, &[]);
    Ok(builder.inst_results(call)[0])
}

/// Call `nsl_list_push(list: i64, value: i64)`.
fn call_nsl_list_push(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    list: cranelift_codegen::ir::Value,
    value: cranelift_codegen::ir::Value,
) -> Result<(), CodegenError> {
    let fid = declare_runtime_fn(module, "nsl_list_push", &[cw_types::I64, cw_types::I64], &[])?;
    let fref = module.declare_func_in_func(fid, builder.func);
    builder.ins().call(fref, &[list, value]);
    Ok(())
}

/// Call `nsl_list_get(list: i64, index: i64) -> i64`.
fn call_nsl_list_get(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    list: cranelift_codegen::ir::Value,
    index: cranelift_codegen::ir::Value,
) -> Result<cranelift_codegen::ir::Value, CodegenError> {
    let fid = declare_runtime_fn(
        module,
        "nsl_list_get",
        &[cw_types::I64, cw_types::I64],
        &[cw_types::I64],
    )?;
    let fref = module.declare_func_in_func(fid, builder.func);
    let call = builder.ins().call(fref, &[list, index]);
    Ok(builder.inst_results(call)[0])
}

/// Call `nsl_list_len(list: i64) -> i64`.
fn call_nsl_list_len(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    list: cranelift_codegen::ir::Value,
) -> Result<cranelift_codegen::ir::Value, CodegenError> {
    let fid = declare_runtime_fn(module, "nsl_list_len", &[cw_types::I64], &[cw_types::I64])?;
    let fref = module.declare_func_in_func(fid, builder.func);
    let call = builder.ins().call(fref, &[list]);
    Ok(builder.inst_results(call)[0])
}

/// Call `nsl_list_free(list: i64)` — frees the i64 vec only, not the values.
fn call_nsl_list_free(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    list: cranelift_codegen::ir::Value,
) -> Result<(), CodegenError> {
    let fid = declare_runtime_fn(module, "nsl_list_free", &[cw_types::I64], &[])?;
    let fref = module.declare_func_in_func(fid, builder.func);
    builder.ins().call(fref, &[list]);
    Ok(())
}

/// Call `nsl_tensor_to_desc_ffi(tensor: i64, desc: i64)` — C-ABI export in nsl-runtime.
fn call_tensor_to_desc_ffi(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    tensor: cranelift_codegen::ir::Value,
    desc_ptr: cranelift_codegen::ir::Value,
) -> Result<(), CodegenError> {
    let fid = declare_runtime_fn(module, "nsl_tensor_to_desc_ffi", &[cw_types::I64, cw_types::I64], &[])?;
    let fref = module.declare_func_in_func(fid, builder.func);
    builder.ins().call(fref, &[tensor, desc_ptr]);
    Ok(())
}

/// Call `nsl_tensor_free(tensor: i64)` — C-ABI export in nsl-runtime.
fn call_nsl_tensor_free(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    tensor: cranelift_codegen::ir::Value,
) -> Result<(), CodegenError> {
    let fid = declare_runtime_fn(module, "nsl_tensor_free", &[cw_types::I64], &[])?;
    let fref = module.declare_func_in_func(fid, builder.func);
    builder.ins().call(fref, &[tensor]);
    Ok(())
}

/// Call `nsl_model_get_weight_ptrs(model: i64) -> i64` — returns `*const i64`
/// (pointer to the weight pointers array) or 0 on null model.
fn call_model_get_weight_ptrs(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    model_ptr: cranelift_codegen::ir::Value,
) -> Result<cranelift_codegen::ir::Value, CodegenError> {
    let fid = declare_runtime_fn(
        module,
        "nsl_model_get_weight_ptrs",
        &[cw_types::I64],
        &[cw_types::I64],
    )?;
    let fref = module.declare_func_in_func(fid, builder.func);
    let call = builder.ins().call(fref, &[model_ptr]);
    Ok(builder.inst_results(call)[0])
}

/// Call `nsl_model_get_num_weights(model: i64) -> i64`.
fn call_model_get_num_weights(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    model_ptr: cranelift_codegen::ir::Value,
) -> Result<cranelift_codegen::ir::Value, CodegenError> {
    let fid = declare_runtime_fn(
        module,
        "nsl_model_get_num_weights",
        &[cw_types::I64],
        &[cw_types::I64],
    )?;
    let fref = module.declare_func_in_func(fid, builder.func);
    let call = builder.ins().call(fref, &[model_ptr]);
    Ok(builder.inst_results(call)[0])
}

/// Embed a null-terminated error string as a data object and call
/// `nsl_set_error_cstr` with a pointer to it.
fn emit_set_error(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    msg: &str,
) -> Result<(), CodegenError> {
    emit_cstr_error_call(builder, module, msg, "nsl_set_error_cstr")
}

/// Put `ctx` in front of the error the runtime just set
/// (`nsl_error_add_context_cstr`), keeping the runtime's reason.
fn emit_error_context(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    ctx: &str,
) -> Result<(), CodegenError> {
    emit_cstr_error_call(builder, module, ctx, "nsl_error_add_context_cstr")
}

fn emit_cstr_error_call(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    msg: &str,
    runtime_fn: &str,
) -> Result<(), CodegenError> {
    let mut bytes = msg.as_bytes().to_vec();
    bytes.push(0u8); // null terminator

    let sym = format!("__nsl_wrapper_errstr_{:016x}", fnv1a_hash(msg));
    let data_id = module
        .declare_data(&sym, ModuleLinkage::Local, false, false)
        .map_err(|e| CodegenError::new(format!("declare errstr data: {e:?}")))?;
    let mut desc = DataDescription::new();
    desc.define(bytes.into_boxed_slice());
    // Ignore duplicate-definition errors so the same message can be reused
    // across multiple wrappers without a hard error.
    let _ = module.define_data(data_id, &desc);

    let gv = module.declare_data_in_func(data_id, builder.func);
    let str_ptr = builder.ins().symbol_value(cw_types::I64, gv);

    let fid = declare_runtime_fn(module, runtime_fn, &[cw_types::I64], &[])?;
    let fref = module.declare_func_in_func(fid, builder.func);
    builder.ins().call(fref, &[str_ptr]);
    Ok(())
}

/// Emit `if tensor == 0 { free what we already imported; add msg to the
/// error; return -1 }`.
///
/// The import (`nsl_desc_to_tensor_expect`) returns 0 with the reason set
/// when the descriptor is malformed or differs from the declaration, so
/// every emitted call site is a null site. Without this guard the wrapper
/// would hand the 0 to the impl function, which dereferences it — trading a
/// loud abort for a segfault, which is strictly worse. `msg` names the
/// parameter; the runtime's reason follows it.
///
/// Leaves the builder positioned in a fresh, sealed continuation block.
fn emit_null_tensor_guard(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    tensor: cranelift_codegen::ir::Value,
    msg: &str,
    tensors_to_free: &[cranelift_codegen::ir::Value],
    lists_to_free: &[cranelift_codegen::ir::Value],
) -> Result<(), CodegenError> {
    let null_block = builder.create_block();
    let cont_block = builder.create_block();
    let zero = builder.ins().iconst(cw_types::I64, 0);
    let is_null = builder.ins().icmp(IntCC::Equal, tensor, zero);
    builder.ins().brif(is_null, null_block, &[], cont_block, &[]);

    builder.switch_to_block(null_block);
    builder.seal_block(null_block);
    // Release everything imported before the bad desc so a refusal is not
    // also a leak. The failing conversion itself allocated nothing.
    for t in tensors_to_free {
        call_nsl_tensor_free(builder, module, *t)?;
    }
    for l in lists_to_free {
        call_nsl_list_free(builder, module, *l)?;
    }
    // The runtime set the reason; `msg` names the parameter in front of it.
    emit_error_context(builder, module, msg)?;
    let neg_one = builder.ins().iconst(cw_types::I32, -1);
    builder.ins().return_(&[neg_one]);

    builder.switch_to_block(cont_block);
    builder.seal_block(cont_block);
    Ok(())
}

/// Refuse an implementation result whose tag or device differs from the
/// declaration (`nsl_export_check_result`), before the desc reaches the
/// caller. On refusal the imported inputs are freed and the wrapper returns
/// -1 with `ctx` in front of the runtime's reason. The result itself is not
/// freed: it may be one of the inputs (`return x`), and results leak by
/// design on the success path too (see the note at the call site).
#[allow(clippy::too_many_arguments)]
fn emit_result_check(
    builder: &mut FunctionBuilder,
    module: &mut cranelift_object::ObjectModule,
    result: cranelift_codegen::ir::Value,
    dtype: crate::c_header::ExportDtype,
    device: crate::c_header::ExportDevice,
    ctx: &str,
    tensors_to_free: &[cranelift_codegen::ir::Value],
    lists_to_free: &[cranelift_codegen::ir::Value],
) -> Result<(), CodegenError> {
    let fid = declare_runtime_fn(
        module,
        "nsl_export_check_result",
        &[cw_types::I64, cw_types::I64, cw_types::I64],
        &[cw_types::I64],
    )?;
    let fref = module.declare_func_in_func(fid, builder.func);
    let tag = builder.ins().iconst(cw_types::I64, dtype.capi_tag().unwrap_or(-1));
    let dev = builder.ins().iconst(cw_types::I64, device.capi_device());
    let call = builder.ins().call(fref, &[result, tag, dev]);
    let rc = builder.inst_results(call)[0];
    let bad_block = builder.create_block();
    let ok_block = builder.create_block();
    builder.ins().brif(rc, bad_block, &[], ok_block, &[]);
    builder.switch_to_block(bad_block);
    builder.seal_block(bad_block);
    for t in tensors_to_free {
        call_nsl_tensor_free(builder, module, *t)?;
    }
    for l in lists_to_free {
        call_nsl_list_free(builder, module, *l)?;
    }
    emit_error_context(builder, module, ctx)?;
    let neg_one = builder.ins().iconst(cw_types::I32, -1);
    builder.ins().return_(&[neg_one]);
    builder.switch_to_block(ok_block);
    builder.seal_block(ok_block);
    Ok(())
}

pub(crate) fn fnv1a_hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::c_header::{ExportDevice, ExportDtype, ExportInfo, ExportParamInfo, ExportTypeInfo};
    use cranelift_codegen::ir::types::{F32, I32, I64};
    use cranelift_codegen::isa::CallConv;

    fn tensor_param(name: &str, dtype: ExportDtype) -> ExportParamInfo {
        ExportParamInfo {
            name: name.into(),
            ty: ExportTypeInfo::Tensor {
                shape: vec!["4".into()],
                dtype,
                device: ExportDevice::Cpu,
            },
        }
    }

    #[test]
    fn wrapper_signature_for_tensor_inputs_produces_correct_shape() {
        let info = ExportInfo {
            symbol_name: "add".into(),
            raw_name: "add".into(),
            params: vec![
                tensor_param("a", ExportDtype::F32),
                tensor_param("b", ExportDtype::F32),
            ],
            return_type: ExportTypeInfo::Tensor {
                shape: vec!["4".into()],
                dtype: ExportDtype::F32,
                device: ExportDevice::Cpu,
            },
        };
        let sig = build_c_abi_wrapper_signature(&info, CallConv::SystemV);
        // [i64 model, i64 a_desc, i64 b_desc, i64 ret_desc] -> i32
        assert_eq!(sig.params.len(), 4);
        for p in &sig.params {
            assert_eq!(p.value_type, I64);
        }
        assert_eq!(sig.returns.len(), 1);
        assert_eq!(sig.returns[0].value_type, I32);
    }

    #[test]
    fn wrapper_signature_for_scalar_input_uses_scalar_type() {
        let info = ExportInfo {
            symbol_name: "scale".into(),
            raw_name: "scale".into(),
            params: vec![
                tensor_param("x", ExportDtype::F32),
                ExportParamInfo {
                    name: "factor".into(),
                    ty: ExportTypeInfo::Scalar(ExportDtype::F32),
                },
            ],
            return_type: ExportTypeInfo::Tensor {
                shape: vec!["4".into()],
                dtype: ExportDtype::F32,
                device: ExportDevice::Cpu,
            },
        };
        let sig = build_c_abi_wrapper_signature(&info, CallConv::SystemV);
        // [i64 model, i64 x_desc, F32 factor, i64 ret_desc] -> i32
        assert_eq!(sig.params.len(), 4);
        assert_eq!(sig.params[0].value_type, I64);
        assert_eq!(sig.params[1].value_type, I64);
        assert_eq!(sig.params[2].value_type, F32);
        assert_eq!(sig.params[3].value_type, I64);
    }

    /// Source-scan guard: verifies that the weight-ptr helper calls and the
    /// is_model_method gate are all present in the source. This is intentionally
    /// a textual check — building a full ObjectModule/Compiler in a unit test
    /// requires an ISA + interner + type_map + ~20 other fields, so we document
    /// the cross-pass invariant as a source assertion instead. The IR-level
    /// correctness is validated by the integration tests in tests/c_wrapper_*.rs.
    #[test]
    fn emit_c_abi_wrapper_source_contains_weight_ptr_helpers() {
        let src = include_str!("c_wrapper.rs");
        assert!(
            src.contains("call_model_get_weight_ptrs"),
            "wrapper emission must call the weight-ptrs helper"
        );
        assert!(
            src.contains("call_model_get_num_weights"),
            "wrapper emission must call the num-weights helper"
        );
        assert!(
            src.contains("if wrapper.is_model_method"),
            "wrapper emission must gate the weight-ptr calls on is_model_method"
        );
    }

    /// Guard: the C-ABI signature presented to callers is independent of
    /// is_model_method. The weight_ptrs/num_weights threading only affects
    /// the internal impl call, not the external ABI.
    #[test]
    fn build_c_abi_wrapper_signature_ignores_is_model_method() {
        // Construct the same ExportInfo twice and confirm the signature is
        // identical. (build_c_abi_wrapper_signature doesn't even take
        // is_model_method — this test documents that contract explicitly.)
        let info = ExportInfo {
            symbol_name: "predict".into(),
            raw_name: "predict".into(),
            params: vec![tensor_param("x", ExportDtype::F32)],
            return_type: ExportTypeInfo::Tensor {
                shape: vec!["4".into()],
                dtype: ExportDtype::F32,
                device: crate::c_header::ExportDevice::Cpu,
            },
        };
        let sig_a = build_c_abi_wrapper_signature(&info, CallConv::SystemV);
        let sig_b = build_c_abi_wrapper_signature(&info, CallConv::SystemV);
        assert_eq!(
            sig_a.params.len(),
            sig_b.params.len(),
            "signature param count must not vary by is_model_method"
        );
        assert_eq!(
            sig_a.returns.len(),
            sig_b.returns.len(),
            "signature return count must not vary by is_model_method"
        );
    }

    #[test]
    fn wrapper_signature_for_tuple_param_has_items_and_count() {
        let info = ExportInfo {
            symbol_name: "fuse".into(),
            raw_name: "fuse".into(),
            params: vec![ExportParamInfo {
                name: "pair".into(),
                ty: ExportTypeInfo::Tuple(vec![
                    ExportTypeInfo::Tensor {
                        shape: vec!["2".into()],
                        dtype: ExportDtype::F32,
                        device: ExportDevice::Cpu,
                    },
                    ExportTypeInfo::Tensor {
                        shape: vec!["2".into()],
                        dtype: ExportDtype::F32,
                        device: ExportDevice::Cpu,
                    },
                ]),
            }],
            return_type: ExportTypeInfo::Tensor {
                shape: vec!["2".into()],
                dtype: ExportDtype::F32,
                device: ExportDevice::Cpu,
            },
        };
        let sig = build_c_abi_wrapper_signature(&info, CallConv::SystemV);
        // [i64 model, i64 pair_items, i32 pair_count, i64 ret_desc] -> i32
        // — matches the C header's `const NslTensorDesc* pair_items,
        // int32_t pair_count` two-arg tuple-param ABI.
        assert_eq!(sig.params.len(), 4);
        assert_eq!(sig.params[0].value_type, I64);
        assert_eq!(sig.params[1].value_type, I64);
        assert_eq!(sig.params[2].value_type, I32);
        assert_eq!(sig.params[3].value_type, I64);
        assert_eq!(sig.returns.len(), 1);
        assert_eq!(sig.returns[0].value_type, I32);
    }

    #[test]
    fn wrapper_signature_for_tuple_return_has_rets_and_num_rets() {
        let info = ExportInfo {
            symbol_name: "split".into(),
            raw_name: "split".into(),
            params: vec![tensor_param("x", ExportDtype::F32)],
            return_type: ExportTypeInfo::Tuple(vec![
                ExportTypeInfo::Tensor {
                    shape: vec!["2".into()],
                    dtype: ExportDtype::F32,
                    device: ExportDevice::Cpu,
                },
                ExportTypeInfo::Tensor {
                    shape: vec!["2".into()],
                    dtype: ExportDtype::F32,
                    device: ExportDevice::Cpu,
                },
            ]),
        };
        let sig = build_c_abi_wrapper_signature(&info, CallConv::SystemV);
        // [i64 model, i64 x_desc, i64 rets_array, i64 num_rets_ptr] -> i32
        assert_eq!(sig.params.len(), 4);
        assert_eq!(sig.params[0].value_type, I64);
        assert_eq!(sig.params[1].value_type, I64);
        assert_eq!(sig.params[2].value_type, I64);
        assert_eq!(sig.params[3].value_type, I64);
        assert_eq!(sig.returns.len(), 1);
        assert_eq!(sig.returns[0].value_type, I32);
    }
}
