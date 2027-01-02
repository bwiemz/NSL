use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use nsl_ast::operator::BinOp;
use nsl_ast::stmt::StmtKind;
use nsl_ast::expr::ExprKind;
use nsl_ast::ExprId;
use nsl_semantic::types::Type;

use super::array_ops::is_none_literal;
use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::types::{is_float_type, is_int_type, nsl_type_to_cl, pointer_type};

/// A function value being called (see [`crate::closure`]).
pub(crate) struct Callee {
    /// The value itself, which its code takes after the arguments.
    value: Value,
    code: Value,
    params: Vec<Type>,
    ret: Type,
}

fn tensor_unary_runtime_alias(func_name: &str, arity: usize) -> Option<&'static str> {
    if arity != 1 {
        return None;
    }
    match func_name {
        "relu" => Some("nsl_tensor_relu"),
        "sigmoid" => Some("nsl_tensor_sigmoid"),
        // The extern's spelling carries an `_act` suffix — the bare name
        // resolved to NOTHING here (runtime_fns lookup miss -> "undefined
        // function" instead of the fallback), found by the
        // ffi_ownership_drift extern binding, 2026-07-29.
        "tanh" => Some("nsl_tensor_tanh_act"),
        "exp" => Some("nsl_tensor_exp"),
        "log" => Some("nsl_tensor_log"),
        "sqrt" => Some("nsl_tensor_sqrt"),
        "abs" => Some("nsl_tensor_abs"),
        "sin" => Some("nsl_tensor_sin"),
        "cos" => Some("nsl_tensor_cos"),
        "gelu" => Some("nsl_tensor_gelu"),
        "silu" => Some("nsl_tensor_silu"),
        _ => None,
    }
}

fn static_dim_value(dim: &nsl_semantic::types::Dim) -> Option<i64> {
    match dim {
        nsl_semantic::types::Dim::Concrete(value) => Some(*value),
        nsl_semantic::types::Dim::Named { size, .. } => static_dim_value(size),
        nsl_semantic::types::Dim::Symbolic(_)
        | nsl_semantic::types::Dim::Bounded { .. }
        | nsl_semantic::types::Dim::Wildcard => None,
    }
}

fn static_tensor_numel(ty: &Type) -> Option<i64> {
    let (shape, _, _) = ty.as_tensor_parts()?;
    if shape.dims.is_empty() {
        return Some(1);
    }

    let mut total = 1_i64;
    for dim in &shape.dims {
        total = total.checked_mul(static_dim_value(dim)?)?;
    }
    Some(total)
}

// CPDT Part III v2.19 introduced the per-model decorator-config
// resolver to fix multi-model `@moe` composition; v2.20 generalized
// the resolver to `crate::moe::resolve_decorator_config_for_call_site`
// and applied it to `@context_parallel` + `@speculative` too. See
// that function's rustdoc for the resolution rules.

impl Compiler<'_> {
    pub(crate) fn compile_call(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        callee: ExprId,
        args: &[nsl_ast::expr::Arg],
        call_expr: ExprId,
    ) -> Result<Value, CodegenError> {
        // Intercept method calls (e.g., s.upper()) before extracting func_name
        if let ExprKind::MemberAccess { object, member } = *self.arena.expr_kind(callee) {
            let member_name = self.resolve_sym(member).to_string();
            let obj_type = self.node_type(self.arena.expr_id(object)).clone();
            // Module alias call: math.clamp(...) -> call "clamp"
            if matches!(obj_type, Type::Module { .. }) {
                let mut arg_vals = Vec::new();
                for (i, arg) in args.iter().enumerate() {
                    let v = self.compile_expr(builder, state, arg.value)?;
                    self.hold_if_kept(builder, state, &member_name, i, arg.value, v)?;
                    arg_vals.push(self.narrow_int_param(builder, &member_name, i, arg.value, v));
                }
                let result = self.compile_call_by_name(builder, &member_name, &arg_vals)?;
                self.register_ffi_result_ownership(
                    builder,
                    state,
                    &member_name,
                    result,
                    &arg_vals,
                );
                return Ok(result);
            }
            if self.expr_is_dataloader_handle(state, object) {
                return Err(CodegenError::new(format!(
                    "a data loader has no method `{member_name}`; iterate it with `for batch in loader:`"
                )));
            }
            if matches!(obj_type, Type::Str) {
                return self.compile_str_method_call(builder, state, object, &member_name, args);
            }
            if matches!(obj_type, Type::List(_)) {
                return self.compile_list_method_call(builder, state, object, &member_name, args);
            }
            if obj_type.is_tensor() {
                return self.compile_tensor_method_call(builder, state, object, &member_name, args);
            }
            if let Type::Model { name, .. } = &obj_type {
                let model_name = self.resolve_sym(*name).to_string();
                // m.to(device): transfer all tensor fields, recurse into sub-models
                if member_name == "to" && args.len() == 1 {
                    let model_val = self.compile_expr(builder, state, object)?;
                    let device_val = self.compile_nested_expr(builder, state, args[0].value)?;
                    // A1: model weights are allocated on the device here, OUTSIDE
                    // the train block's surface brackets, so without this they
                    // land in `other`. Tag the whole (recursive) transfer as
                    // Weights, restoring the caller's surface after (get/set is
                    // nesting-safe). Harmless for `.to(cpu)` — no device allocs.
                    let surface_prev =
                        self.compile_call_by_name(builder, "nsl_gpu_get_alloc_surface", &[])?;
                    let surface_weights =
                        builder.ins().iconst(cl_types::I8, crate::stmt::SURFACE_WEIGHTS);
                    self.compile_call_by_name(
                        builder,
                        "nsl_gpu_set_alloc_surface",
                        &[surface_weights],
                    )?;
                    self.emit_model_to_device(builder, &model_name, model_val, device_val)?;
                    self.compile_call_by_name(
                        builder,
                        "nsl_gpu_set_alloc_surface",
                        &[surface_prev],
                    )?;
                    return Ok(model_val);
                }
                return self.compile_model_method_call(
                    builder,
                    state,
                    object,
                    &model_name,
                    &member_name,
                    args,
                );
            }
            // Fallback for model array loop variables (type is Unknown but var was bound from model array).
            // An Error-typed receiver takes the same path, without the warning below.
            if matches!(obj_type, Type::Unknown | Type::Error) {
                if let ExprKind::Ident(obj_sym) = *self.arena.expr_kind(object)
                    && let Some(model_name) = self.models.model_var_types.get(&obj_sym).cloned()
                {
                    return self.compile_model_method_call(
                        builder,
                        state,
                        object,
                        &model_name,
                        &member_name,
                        args,
                    );
                }
                // Only warn for Unknown.
                if matches!(obj_type, Type::Unknown) {
                    nsl_log::nsl_log!(WARN, "nsl-codegen", 
                        "[nsl-codegen] warning: method '.{member_name}()' called on Unknown-typed \
                         object — defaulting to tensor dispatch. This may indicate a type inference gap."
                    );
                }
                let result =
                    self.compile_tensor_method_call(builder, state, object, &member_name, args);
                if matches!(obj_type, Type::Unknown)
                    && let Err(e) = result
                {
                    // Generic (untyped) value whose method didn't resolve —
                    // e.g. `.forward()` on a model passed as an untyped fn
                    // parameter. Generic model-method dispatch is not yet
                    // implemented, so refuse with the workaround named
                    // (deferral-must-refuse) instead of the bare
                    // "unknown tensor method" the tensor fallback produces.
                    return Err(CodegenError::new(format!(
                        "cannot dispatch '.{member_name}()' on a generic (untyped) \
                             value here ({e}); generic model-method dispatch is not yet \
                             supported — call the method where the object's concrete \
                             model type is known (e.g. on the model variable itself), \
                             or annotate the parameter with a concrete type"
                    )));
                }
                return result;
            }
        }

        let func_name = match self.expr_as_func_name(callee) {
            Some(name) => name,
            None => {
                // Try indirect call (e.g., variable holding a lambda)
                return self.compile_indirect_call(builder, state, callee, args);
            }
        };

        // A LOCAL binding holding a function value (nested `fn`, lambda
        // `let f = |x| ...`, or a fn-typed parameter) shadows any builtin
        // dispatch arm sharing its name. The registry guards added for
        // the sampling arms (PR #429) cover MODULE-LEVEL user fns via
        // `registry.functions`, but nested fns are REMOVED from the
        // registry right after their body compiles (StmtKind::FnDef
        // restores the previous entry) and lambdas never enter it — so a
        // nested `fn topk` fell through to the BUILTIN arm while the
        // checker had typed the user fn: a runtime magic-abort or a
        // cranelift ICE ("declared type of variable doesn't match",
        // bugs.md 2026-07-28), depending on arity.
        //
        // The binding lookup MUST be `live_fn_bindings`, not
        // `state.variables`: the flat variables map never unbinds, but
        // the CHECKER is block-scoped — after an if-arm that declared a
        // nested `fn sum` exits, a later `sum(t)` resolves to the
        // BUILTIN, and trusting the stale flat entry rerouted it into a
        // dead function pointer (review HIGH on 371ee02f, four
        // runtime-confirmed crashes). `live_fn_bindings` mirrors the
        // checker's scoping via push/pop at every arm/body lowering.
        //
        // Route to the indirect call ONLY for Function-typed callees: a
        // tensor local named `sum` keeps builtin dispatch exactly as
        // before (rerouting it through an integer-as-pointer jump would
        // be worse than the status quo in every way).
        //
        // A variable or parameter named like a function or a builtin no
        // longer gets here: the front end writes its call `(f)(x)`, whatever
        // bound it (`Rewrite::CallValue`), which also covers loop, match and
        // tuple names, and values that are not functions.
        if let ExprKind::Ident(sym) = *self.arena.expr_kind(callee)
            && state.live_fn_bindings.contains_key(&sym)
            && state.variables.contains_key(&sym)
            && matches!(self.node_type(self.arena.expr_id(callee)), Type::Function { .. })
        {
            return self.compile_indirect_call(builder, state, callee, args);
        }
        self.refuse_hidden_module_binding(state, callee)?;

        // M39b: matmul rewrite dispatch — VmapTransformer records (NodeId → target_name)
        // for matmul call sites that need batched semantics.  "batched_matmul" and
        // "batched_matmul_right" are logical names; both currently lower to
        // nsl_tensor_matmul which handles broadcast/batched shapes natively.
        // Future milestones (M39c+) will wire specialised batched kernels here.
        let call_node_id = self.arena.expr_id(call_expr);
        if let Some(rewrite_target) = self.vmap.matmul_rewrites.get(&call_node_id).cloned() {
            let rt_name = match rewrite_target.as_str() {
                "batched_matmul" | "batched_matmul_right" => "nsl_tensor_matmul",
                other => other, // forward any future named variants unchanged
            };
            if args.len() < 2 {
                return Err(CodegenError::new(
                    "matmul rewrite: expected at least 2 arguments",
                ));
            }
            let lhs = self.compile_nested_expr(builder, state, args[0].value)?;
            let rhs = self.compile_nested_expr(builder, state, args[1].value)?;
            // ELTLS (FBIP-3): nsl_tensor_matmul takes a flags byte.
            let flags_zero = builder.ins().iconst(cl_types::I8, 0);
            return self.compile_traced_call(builder, rt_name, &[lhs, rhs, flags_zero]);
        }

        // Check if this is a kernel call (compiled GPU kernel)
        if let Some((ptx_data_id, name_data_id)) =
            self.kernels.kernel_ptx_data.get(&func_name).cloned()
        {
            return self.compile_kernel_call(
                builder,
                state,
                &func_name.clone(),
                args,
                ptx_data_id,
                name_data_id,
                call_node_id,
                self.arena.expr_span(call_expr),
            );
        }

        // @fuse decorated function: emit fused elementwise kernel launch
        if let Some((op_chain, num_inputs)) = self.fusion.fused_fns.get(&func_name).cloned()
            && !self.fusion.disabled && !state.flags.in_tape_region
        {
            let op_refs: Vec<&str> = op_chain.iter().map(|s| s.as_str()).collect();
            if let Some(kernel) = crate::fusion::try_synthesize_fused(&op_refs, num_inputs) {
                // Compile input arguments
                let mut compiled_args = Vec::new();
                for arg in args {
                    compiled_args.push(self.compile_expr(builder, state, arg.value)?);
                }

                // Build op-codes list for nsl_fused_elementwise_N
                let op_codes: Vec<i64> = op_chain
                    .iter()
                    .filter_map(|op| match op.as_str() {
                        "add" => Some(0),
                        "mul" => Some(1),
                        "sub" => Some(2),
                        "div" => Some(3),
                        "relu" => Some(4),
                        "sigmoid" => Some(5),
                        "tanh" => Some(6),
                        "neg" => Some(7),
                        "exp" => Some(8),
                        "log" => Some(9),
                        "sqrt" => Some(10),
                        "abs" => Some(11),
                        "gelu" => Some(12),
                        "silu" => Some(13),
                        _ => None,
                    })
                    .collect();

                if op_codes.len() == op_chain.len() && !compiled_args.is_empty() {
                    let ops_list = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
                    for &code in &op_codes {
                        let code_val = builder.ins().iconst(cl_types::I64, code);
                        self.compile_call_by_name(
                            builder,
                            "nsl_list_push",
                            &[ops_list, code_val],
                        )?;
                    }
                    let num_ops = builder.ins().iconst(cl_types::I64, op_codes.len() as i64);

                    let result = if compiled_args.len() >= 2 {
                        self.compile_call_by_name(
                            builder,
                            "nsl_fused_elementwise_2",
                            &[compiled_args[0], compiled_args[1], ops_list, num_ops],
                        )?
                    } else {
                        self.compile_call_by_name(
                            builder,
                            "nsl_fused_elementwise_1",
                            &[compiled_args[0], ops_list, num_ops],
                        )?
                    };
                    self.compile_call_by_name(builder, "nsl_list_free", &[ops_list])?;

                    let _ = kernel; // PTX is synthesized but dispatch uses runtime fused ops
                    return Ok(result);
                }
            }
        }
        // Fall through to normal call if fusion disabled or synthesis failed

        // Dispatch-arm audit (2026-07-29): the checker resolves a call to
        // a registered fn (module-level user fn, imported stdlib fn,
        // struct constructor) whenever one with this name exists — but
        // the builtin dispatch arms below claimed the name first unless
        // they carried an individual `!registry.functions.contains_key`
        // guard. 37 arms did; the other ~50 silently misdispatched: a
        // module-level `fn sum` printed the BUILTIN's result, exit 0.
        // One hoisted check makes codegen follow the checker for every
        // arm at once. Placement is load-bearing:
        //   - AFTER the local-binding route (#435): locals shadow module
        //     fns, matching checker scoping.
        //   - AFTER the vmap matmul-rewrite (node-keyed — it IS this
        //     call), the kernel dispatch (its own namespace), and the
        //     @fuse arm (@fuse fns live in registry.functions; hoisting
        //     above it would silently disable their fusion).
        //   - The one stdlib collision is `generate`
        //     (stdlib/nsl/inference/generate.nsl): UNIMPORTED, the CFIE
        //     serve arm below still owns the name (registry miss);
        //     imported, the user asked for the NSL loop and the checker
        //     resolved to it — the import wins, including inside serve.
        // The per-arm guards below are now redundant but harmless; they
        // stay so each arm remains correct in isolation.
        if self.registry.functions.contains_key(&func_name) {
            return self.compile_registered_fn_call(builder, state, &func_name, args);
        }

        if func_name == "print" {
            return self.compile_print_call(builder, state, args);
        }
        // Before the scalar builtins: `max(t, 0)` is a reduction, not the
        // larger of two values.
        if let Some(value) = self.compile_array_builtin(builder, state, &func_name, call_expr, args)? {
            return Ok(value);
        }
        if let Some(value) = self.compile_scalar_builtin(builder, state, &func_name, call_expr, args)? {
            return Ok(value);
        }
        if func_name == "range" {
            return self.compile_range_list(builder, state, call_expr);
        }
        // Benchmarking intrinsics: clock(), alloc_reset(), alloc_count(), alloc_bytes()
        if func_name == "clock" && args.is_empty() {
            return self.compile_call_by_name(builder, "nsl_clock", &[]);
        }
        if func_name == "alloc_reset" && args.is_empty() {
            return self.compile_call_by_name(builder, "nsl_alloc_reset", &[]);
        }
        if func_name == "alloc_count" && args.is_empty() {
            return self.compile_call_by_name(builder, "nsl_alloc_count", &[]);
        }
        if func_name == "alloc_bytes" && args.is_empty() {
            return self.compile_call_by_name(builder, "nsl_alloc_bytes", &[]);
        }
        // A1 GPU memory-accounting intrinsics (numeric VRAM getters).
        if func_name == "gpu_peak_bytes" && args.is_empty() {
            return self.compile_call_by_name(builder, "nsl_gpu_peak_allocated_bytes", &[]);
        }
        // M46: deterministic flash-backward routing counter. Lets a fixture
        // prove the CPU-reference route actually fired, instead of the gate
        // scraping an NSL_FLASH_DEBUG stderr line for it.
        if func_name == "flash_bwd_det_routed_count" && args.is_empty() {
            return self.compile_call_by_name(builder, "nsl_flash_bwd_det_routed_count", &[]);
        }
        if func_name == "gpu_alloc_count" && args.is_empty() {
            return self.compile_call_by_name(builder, "nsl_gpu_cumulative_alloc_count", &[]);
        }
        if func_name == "gpu_reset_mem_stats" && args.is_empty() {
            return self.compile_call_by_name(builder, "nsl_gpu_reset_mem_stats", &[]);
        }
        // CSLA tape-carry gate intrinsic: fused-SDPA FORWARD launch counter
        // (variant 0 = base kernel, 1 = Tier-B tile-skip) — lets parity
        // fixtures assert the fused kernel actually fired instead of the
        // decomposed path.
        if func_name == "sdpa_fused_launch_count" && args.len() == 1 {
            let variant = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_sdpa_fused_launch_count", &[variant]);
        }
        // Fused-CE tape-carry twin: kind 0 = forward, 1 = forward_large,
        // 2 = backward.
        if func_name == "fused_lce_launch_count" && args.len() == 1 {
            let kind = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_fused_lce_launch_count", &[kind]);
        }
        // Milestone B: weight-stream stat surface — kinds documented on the
        // runtime `nsl_weight_stream_stat`. Lets a training program assert
        // its own residency posture and weight-traffic bill in-process.
        if func_name == "weight_stream_stat" && args.len() == 1 {
            let kind = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_weight_stream_stat", &[kind]);
        }
        if matches!(func_name.as_str(), "gpu_surface_peak_bytes" | "gpu_surface_at_peak_bytes")
            && args.len() == 1
        {
            // NSL Int arg (i64) → FFI u8 surface tag.
            let tag = self.compile_nested_expr(builder, state, args[0].value)?;
            let tag_i8 = builder.ins().ireduce(cl_types::I8, tag);
            let ffi = if func_name == "gpu_surface_peak_bytes" {
                "nsl_gpu_surface_peak_bytes"
            } else {
                "nsl_gpu_surface_at_peak_bytes"
            };
            return self.compile_call_by_name(builder, ffi, &[tag_i8]);
        }
        if matches!(func_name.as_str(), "int" | "float" | "str" | "bool") {
            return self.compile_type_conversion(builder, state, &func_name, args);
        }
        // Higher-order functions: map(fn, list), filter(fn, list)
        if matches!(func_name.as_str(), "map" | "filter") {
            return self.compile_higher_order_call(
                builder,
                state,
                self.arena.expr_id(callee),
                &func_name,
                args,
            );
        }
        // Paged KV cache builtins (M25) -- dispatch nsl_kv_cache_* and nsl_profiler_*
        if matches!(
            func_name.as_str(),
            "kv_cache_init"
                | "kv_cache_init_gpu"
                | "kv_cache_alloc_seq"
                | "kv_cache_append"
                | "kv_cache_k_ptr"
                | "kv_cache_v_ptr"
                | "kv_cache_free_seq"
                | "kv_cache_seq_len"
                | "kv_cache_seq_blocks"
                | "kv_cache_seq_num_blocks"
                | "kv_cache_utilization"
                | "kv_cache_destroy"
                | "profiler_start"
                | "profiler_stop"
                | "profiler_peak"
                | "kernel_profiler_start"
                | "kernel_profiler_stop"
        ) {
            let mut arg_vals = Vec::new();
            for arg in args {
                arg_vals.push(self.compile_expr(builder, state, arg.value)?);
            }
            let rt_name = format!("nsl_{func_name}");
            return self.compile_call_by_name(builder, &rt_name, &arg_vals);
        }
        // Direct runtime builtins: enumerate, zip, sorted, reversed
        if matches!(
            func_name.as_str(),
            "enumerate" | "zip" | "sorted" | "reversed"
        ) {
            for arg in args {
                self.refuse_loader_value(state, arg.value, &format!("given to `{func_name}`"))?;
            }
            if func_name == "sorted" {
                return self.compile_sorted(builder, state, args);
            }
            let mut arg_vals = Vec::new();
            for arg in args {
                arg_vals.push(self.compile_expr(builder, state, arg.value)?);
            }
            let rt_name = format!("nsl_{func_name}");
            return self.compile_call_by_name(builder, &rt_name, &arg_vals);
        }

        // Assert
        if func_name == "assert" {
            if args.is_empty() {
                return Err(CodegenError::new("assert() requires at least 1 argument"));
            }
            let cond_i8 = self.compile_condition(builder, state, args[0].value)?;
            let msg = if args.len() > 1 {
                self.compile_nested_expr(builder, state, args[1].value)?
            } else {
                self.intern_string("assertion failed")?;
                self.compile_string_literal(builder, "assertion failed")?
            };
            let fid = self.registry.runtime_fns["nsl_assert"].0;
            let fref = self.module.declare_func_in_func(fid, builder.func);
            builder.ins().call(fref, &[cond_i8, msg]);
            return Ok(builder.ins().iconst(cl_types::I64, 0));
        }
        // assert_eq(a, b)
        if func_name == "assert_eq" {
            if args.len() != 2 {
                return Err(CodegenError::new("assert_eq() takes exactly 2 arguments"));
            }
            let a = self.compile_nested_expr(builder, state, args[0].value)?;
            let b = self.compile_nested_expr(builder, state, args[1].value)?;
            let a_type = self.node_type(self.arena.expr_id(args[0].value)).clone();
            let b_type = self.node_type(self.arena.expr_id(args[1].value)).clone();
            if !(is_float_type(&a_type) || is_int_type(&a_type))
                || !(is_float_type(&b_type) || is_int_type(&b_type))
            {
                // Strings and containers compare by contents.
                let equal = self.compile_scalar_binop(
                    builder, state, BinOp::Eq, a, b, &a_type, true,
                )?;
                self.intern_string("assert_eq")?;
                let msg = self.compile_string_literal(builder, "assert_eq")?;
                return self.compile_call_by_name(builder, "nsl_assert", &[equal, msg]);
            }
            let is_float = is_float_type(&a_type) || is_float_type(&b_type);

            let msg_str = "assert_eq";
            self.intern_string(msg_str)?;
            let msg_ptr = self.compile_string_literal(builder, msg_str)?;
            let msg_len = builder.ins().iconst(cl_types::I64, msg_str.len() as i64);
            let rt_name = if is_float { "nsl_assert_eq_float" } else { "nsl_assert_eq_int" };
            return self.compile_call_by_name(builder, rt_name, &[a, b, msg_ptr, msg_len]);
        }
        // assert_close(a, b[, tol]) or assert_close(a, b, rtol, atol)
        if func_name == "assert_close" {
            if !(2..=4).contains(&args.len()) {
                return Err(CodegenError::new(
                    "assert_close() takes 2 to 4 arguments (tensor, tensor[, tol] or rtol, atol)",
                ));
            }
            let a = self.compile_nested_expr(builder, state, args[0].value)?;
            let b = self.compile_nested_expr(builder, state, args[1].value)?;
            let (rtol, atol) = match args.len() {
                2 => (
                    builder.ins().f64const(1e-5),
                    builder.ins().f64const(1e-5),
                ),
                3 => {
                    let raw = self.compile_nested_expr(builder, state, args[2].value)?;
                    let tol = self.coerce_arg(builder, raw, cl_types::F64);
                    (tol, tol)
                }
                _ => {
                    let raw_r = self.compile_nested_expr(builder, state, args[2].value)?;
                    let raw_a = self.compile_nested_expr(builder, state, args[3].value)?;
                    (
                        self.coerce_arg(builder, raw_r, cl_types::F64),
                        self.coerce_arg(builder, raw_a, cl_types::F64),
                    )
                }
            };

            let msg_str = "assert_close";
            self.intern_string(msg_str)?;
            let msg_ptr = self.compile_string_literal(builder, msg_str)?;
            let msg_len = builder.ins().iconst(cl_types::I64, msg_str.len() as i64);

            return self.compile_call_by_name(
                builder,
                "nsl_assert_close",
                &[a, b, rtol, atol, msg_ptr, msg_len],
            );
        }
        // Exit
        if func_name == "exit" {
            if args.len() != 1 {
                return Err(CodegenError::new("exit() takes exactly 1 argument"));
            }
            let code_val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_exit", &[code_val]);
        }
        // Stdin I/O
        if func_name == "read_line" && !self.registry.functions.contains_key(&func_name) {
            if !args.is_empty() {
                return Err(CodegenError::new("read_line() takes no arguments"));
            }
            return self.compile_call_by_name(builder, "nsl_read_line", &[]);
        }
        // File I/O
        if matches!(
            func_name.as_str(),
            "read_file" | "write_file" | "append_file" | "file_exists"
        ) {
            let mut arg_vals = Vec::new();
            for arg in args {
                arg_vals.push(self.compile_expr(builder, state, arg.value)?);
            }
            let rt_name = format!("nsl_{func_name}");
            // `write_file` and `append_file` return nothing.
            let result = self.compile_call_by_name(builder, &rt_name, &arg_vals)?;
            // None of the four keeps a str it is given.
            for (arg, value) in args.iter().zip(arg_vals) {
                self.free_consumed_str(builder, state, arg.value, value)?;
            }
            return Ok(result);
        }
        // Command-line args
        if func_name == "args" {
            return self.compile_call_by_name(builder, "nsl_args", &[]);
        }
        // Training mode
        if func_name == "is_training" {
            return self.compile_call_by_name(builder, "nsl_is_training", &[]);
        }
        if func_name == "set_training_mode" {
            if args.len() != 1 {
                return Err(CodegenError::new(
                    "set_training_mode() takes exactly 1 argument (bool)",
                ));
            }
            let mode_val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_set_training_mode", &[mode_val]);
        }
        // Tensor creation builtins
        if matches!(func_name.as_str(), "zeros" | "ones" | "rand" | "randn" | "empty") {
            if args.len() != 1 {
                return Err(CodegenError::new(format!(
                    "{func_name}() takes exactly 1 argument (shape list)"
                )));
            }
            let shape_val = self.compile_nested_expr(builder, state, args[0].value)?;
            // `empty`'s values are unspecified, so zeros will do.
            let fill = if func_name == "empty" { "zeros" } else { func_name.as_str() };
            let result = if self.creation_is_f64(call_expr) {
                let f64_tag = builder.ins().iconst(cl_types::I64, 0);
                let rt_name = format!("nsl_tensor_{fill}_dtype");
                self.compile_call_by_name(builder, &rt_name, &[shape_val, f64_tag])?
            } else {
                let rt_name = format!("nsl_tensor_{fill}");
                self.compile_call_by_name(builder, &rt_name, &[shape_val])?
            };
            self.free_shape_literal(builder, args[0].value, shape_val)?;
            return Ok(result);
        }
        if func_name == "full" {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "full() takes exactly 2 arguments (shape, value)",
                ));
            }
            let shape_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let fill_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let result = if self.creation_is_f64(call_expr) {
                let f64_tag = builder.ins().iconst(cl_types::I64, 0);
                self.compile_call_by_name(
                    builder,
                    "nsl_tensor_full_dtype",
                    &[shape_val, fill_val, f64_tag],
                )?
            } else {
                self.compile_call_by_name(builder, "nsl_tensor_full", &[shape_val, fill_val])?
            };
            self.free_shape_literal(builder, args[0].value, shape_val)?;
            return Ok(result);
        }
        if func_name == "arange" {
            if args.is_empty() || args.len() > 3 {
                return Err(CodegenError::new(
                    "arange() takes 1-3 arguments (stop) or (start, stop[, step])",
                ));
            }
            let (start, stop, step) = match args.len() {
                1 => {
                    let stop_val = self.compile_nested_expr(builder, state, args[0].value)?;
                    let zero = builder.ins().f64const(0.0);
                    let one = builder.ins().f64const(1.0);
                    (zero, stop_val, one)
                }
                2 => {
                    let start_val = self.compile_nested_expr(builder, state, args[0].value)?;
                    let stop_val = self.compile_nested_expr(builder, state, args[1].value)?;
                    let one = builder.ins().f64const(1.0);
                    (start_val, stop_val, one)
                }
                3 => {
                    let start_val = self.compile_nested_expr(builder, state, args[0].value)?;
                    let stop_val = self.compile_nested_expr(builder, state, args[1].value)?;
                    let step_val = self.compile_nested_expr(builder, state, args[2].value)?;
                    (start_val, stop_val, step_val)
                }
                _ => unreachable!(),
            };
            if self.creation_is_f64(call_expr) {
                let f64_tag = builder.ins().iconst(cl_types::I64, 0);
                return self.compile_call_by_name(
                    builder,
                    "nsl_tensor_arange_dtype",
                    &[start, stop, step, f64_tag],
                );
            }
            return self.compile_call_by_name(builder, "nsl_tensor_arange", &[start, stop, step]);
        }

        // Element-wise tensor builtins (M14)
        // Skip if there's a user-defined function with the same name (e.g., nsl.math.sign)
        if matches!(
            func_name.as_str(),
            "exp" | "log" | "sqrt" | "sin" | "cos" | "abs" | "sign" | "neg"
        ) && !self.registry.functions.contains_key(&func_name)
        {
            if args.len() != 1 {
                return Err(CodegenError::new(format!(
                    "{func_name}() takes exactly 1 argument"
                )));
            }
            let val = self.compile_nested_expr(builder, state, args[0].value)?;
            // A float the checker could not type is still a number.
            if builder.func.dfg.value_type(val) == cl_types::F64 {
                match func_name.as_str() {
                    "sqrt" => return Ok(builder.ins().sqrt(val)),
                    "abs" => return Ok(builder.ins().fabs(val)),
                    "neg" => return Ok(builder.ins().fneg(val)),
                    "exp" | "log" | "sin" | "cos" => {
                        return self.compile_call_by_name(builder, &format!("nsl_{func_name}"), &[val]);
                    }
                    _ => {}
                }
            }
            // FBIP Phase 2: emit inplace variant when arg is single-use
            let rt_name = self.fbip_select_variant(state, args[0].value, &func_name);
            return self.compile_traced_call(builder, &rt_name, &[val]);
        }
        // Activation functions (M15): relu, gelu, silu, sigmoid -- single tensor arg
        if matches!(func_name.as_str(), "relu" | "gelu" | "silu" | "sigmoid")
            && !self.registry.functions.contains_key(&func_name)
        {
            if args.len() != 1 {
                return Err(CodegenError::new(format!(
                    "{func_name}() takes exactly 1 argument"
                )));
            }
            let val = self.compile_nested_expr(builder, state, args[0].value)?;
            // FBIP Phase 2: emit inplace variant when arg is single-use
            let rt_name = self.fbip_select_variant(state, args[0].value, &func_name);
            return self.compile_traced_call(builder, &rt_name, &[val]);
        }
        // Tensor trig: tensor_sin, tensor_cos (RoPE support)
        if matches!(func_name.as_str(), "tensor_sin" | "tensor_cos")
            && !self.registry.functions.contains_key(&func_name)
        {
            if args.len() != 1 {
                return Err(CodegenError::new(format!(
                    "{func_name}() takes exactly 1 argument"
                )));
            }
            let val = self.compile_nested_expr(builder, state, args[0].value)?;
            let rt_name = format!("nsl_{func_name}");
            return self.compile_traced_call(builder, &rt_name, &[val]);
        }
        // Fused RoPE: rope(x, cos, sin) = x * cos + rotate_half(x) * sin
        if func_name == "rope" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 3 {
                return Err(CodegenError::new("rope() takes exactly 3 arguments: x, cos, sin"));
            }
            let x = self.compile_nested_expr(builder, state, args[0].value)?;
            let c = self.compile_nested_expr(builder, state, args[1].value)?;
            let s = self.compile_nested_expr(builder, state, args[2].value)?;
            return self.compile_traced_call(builder, "nsl_tensor_rope", &[x, c, s]);
        }

        // Fused rotate_half for RoPE
        if func_name == "rotate_half" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 1 {
                return Err(CodegenError::new("rotate_half() takes exactly 1 argument"));
            }
            let val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_traced_call(builder, "nsl_tensor_rotate_half", &[val]);
        }
        // tanh activation: maps NSL name "tanh" to runtime "nsl_tensor_tanh_act"
        if func_name == "tanh" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 1 {
                return Err(CodegenError::new("tanh() takes exactly 1 argument"));
            }
            let val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_tensor_tanh_act", &[val]);
        }
        // softmax(tensor, dim) -- two args
        if func_name == "softmax" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "softmax() takes exactly 2 arguments (tensor, dim)",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let dim_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_traced_call(builder, "nsl_tensor_softmax", &[tensor_val, dim_val]);
        }
        // log_softmax(tensor, dim) -- two args
        if func_name == "log_softmax" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "log_softmax() takes exactly 2 arguments (tensor, dim)",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let dim_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_traced_call(
                builder,
                "nsl_tensor_logsoftmax",
                &[tensor_val, dim_val],
            );
        }
        if func_name == "clamp" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 3 {
                return Err(CodegenError::new(
                    "clamp() takes exactly 3 arguments (tensor, min, max)",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let min_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let max_val = self.compile_nested_expr(builder, state, args[2].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_clamp",
                &[tensor_val, min_val, max_val],
            );
        }
        if func_name == "copy_data" {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "copy_data() takes exactly 2 arguments (dest, src)",
                ));
            }
            let dest = self.compile_nested_expr(builder, state, args[0].value)?;
            let src = self.compile_nested_expr(builder, state, args[1].value)?;
            self.compile_call_by_name(builder, "nsl_tensor_copy_data", &[dest, src])?;
            return Ok(dest);
        }
        if func_name == "add_inplace" {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "add_inplace() takes exactly 2 arguments (dest, src)",
                ));
            }
            let dest = self.compile_nested_expr(builder, state, args[0].value)?;
            let src = self.compile_nested_expr(builder, state, args[1].value)?;
            self.compile_call_by_name(builder, "nsl_tensor_add_inplace", &[dest, src])?;
            return Ok(dest);
        }
        if func_name == "zero_inplace" {
            if args.len() != 1 {
                return Err(CodegenError::new("zero_inplace() takes exactly 1 argument"));
            }
            let val = self.compile_nested_expr(builder, state, args[0].value)?;
            self.compile_call_by_name(builder, "nsl_tensor_zero_inplace", &[val])?;
            return Ok(val);
        }
        if func_name == "zeros_like" {
            if args.len() != 1 {
                return Err(CodegenError::new("zeros_like() takes exactly 1 argument"));
            }
            let val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_tensor_zeros_like", &[val]);
        }
        if func_name == "reduce_max" {
            if args.len() != 3 {
                return Err(CodegenError::new(
                    "reduce_max() takes exactly 3 arguments (tensor, dim, keepdim)",
                ));
            }
            let t = self.compile_nested_expr(builder, state, args[0].value)?;
            let listed = self.listed_dims(state, Some(args[1].value));
            let dim = self.compile_nested_expr(builder, state, args[1].value)?;
            let keepdim = self.compile_nested_expr(builder, state, args[2].value)?;
            if let Some(written) = listed {
                return self.compile_reduction_over(
                    builder,
                    &func_name,
                    t,
                    (written, dim),
                    Some(keepdim),
                );
            }
            // `dim=none` is no dim at all, not dim 0.
            if is_none_literal(&self.arena, args[1].value) {
                return self.compile_reduction(
                    builder,
                    &func_name,
                    false,
                    t,
                    None,
                    None,
                    Some(keepdim),
                );
            }
            return self.compile_call_by_name(builder, "nsl_tensor_reduce_max", &[t, dim, keepdim]);
        }
        if func_name == "gather" {
            if args.len() != 3 {
                return Err(CodegenError::new(
                    "gather() takes exactly 3 arguments (tensor, dim, indices)",
                ));
            }
            let t = self.compile_nested_expr(builder, state, args[0].value)?;
            let dim = self.compile_nested_expr(builder, state, args[1].value)?;
            let indices = self.compile_nested_expr(builder, state, args[2].value)?;
            return self.compile_call_by_name(builder, "nsl_tensor_gather", &[t, dim, indices]);
        }
        // layernorm(input, weight, bias, eps) -> tensor
        if func_name == "layernorm" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 4 {
                return Err(CodegenError::new(
                    "layernorm() takes exactly 4 arguments (input, weight, bias, eps)",
                ));
            }
            let input_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let weight_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let bias_val = self.compile_nested_expr(builder, state, args[2].value)?;
            let eps_val = self.compile_nested_expr(builder, state, args[3].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_layernorm",
                &[input_val, weight_val, bias_val, eps_val],
            );
        }
        // rmsnorm(input, weight, eps) -> tensor
        if func_name == "rmsnorm" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 3 {
                return Err(CodegenError::new(
                    "rmsnorm() takes exactly 3 arguments (input, weight, eps)",
                ));
            }
            let input_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let weight_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let eps_val = self.compile_nested_expr(builder, state, args[2].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_rmsnorm",
                &[input_val, weight_val, eps_val],
            );
        }
        // dropout(tensor, p, training) -> tensor
        if func_name == "dropout" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 3 {
                return Err(CodegenError::new(
                    "dropout() takes exactly 3 arguments (tensor, p, training)",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let p_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let training_val = self.compile_nested_expr(builder, state, args[2].value)?;
            let training_i8 = {
                let vt = builder.func.dfg.value_type(training_val);
                if vt == cl_types::I8 {
                    training_val
                } else {
                    builder.ins().ireduce(cl_types::I8, training_val)
                }
            };
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_dropout",
                &[tensor_val, p_val, training_i8],
            );
        }
        // conv2d(input, weight, bias, stride_h, stride_w, pad_h, pad_w) -> tensor
        if func_name == "conv2d" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 7 {
                return Err(CodegenError::new("conv2d() takes exactly 7 arguments (input, weight, bias, stride_h, stride_w, pad_h, pad_w)"));
            }
            let input_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let weight_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let bias_val = self.compile_nested_expr(builder, state, args[2].value)?;
            let stride_h = self.compile_nested_expr(builder, state, args[3].value)?;
            let stride_w = self.compile_nested_expr(builder, state, args[4].value)?;
            let pad_h = self.compile_nested_expr(builder, state, args[5].value)?;
            let pad_w = self.compile_nested_expr(builder, state, args[6].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_conv2d",
                &[
                    input_val, weight_val, bias_val, stride_h, stride_w, pad_h, pad_w,
                ],
            );
        }
        // maxpool2d(input, kernel_h, kernel_w, stride, padding) -> tensor
        if func_name == "maxpool2d" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 5 {
                return Err(CodegenError::new("maxpool2d() takes exactly 5 arguments (input, kernel_h, kernel_w, stride, padding)"));
            }
            let input_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let kernel_h = self.compile_nested_expr(builder, state, args[1].value)?;
            let kernel_w = self.compile_nested_expr(builder, state, args[2].value)?;
            let stride_val = self.compile_nested_expr(builder, state, args[3].value)?;
            let padding_val = self.compile_nested_expr(builder, state, args[4].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_maxpool2d",
                &[input_val, kernel_h, kernel_w, stride_val, padding_val],
            );
        }
        // muon_orthogonalize_fast(g, ns_steps) -> tensor
        // P1 Muon items 8+10: the planned runtime Newton-Schulz primitive.
        // The stdlib muon_step calls this; the NSL-level muon_orthogonalize
        // in muon.nsl stays as the pinned reference implementation.
        if func_name == "muon_orthogonalize_fast"
            && !self.registry.functions.contains_key(&func_name)
        {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "muon_orthogonalize_fast() takes exactly 2 arguments (g, ns_steps)",
                ));
            }
            let g_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let steps_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_muon_orthogonalize",
                &[g_val, steps_val],
            );
        }
        // embedding_lookup(weight, indices) -> tensor
        if func_name == "embedding_lookup" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "embedding_lookup() takes exactly 2 arguments (weight, indices)",
                ));
            }
            // The weight is only read: a dict's is lent, not copied.
            let weight_val =
                self.compile_operand(builder, state, args[0].value, &[args[1].value])?;
            let indices_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_embedding_lookup",
                &[weight_val, indices_val],
            );
        }
        // bias_add(tensor, bias) -> tensor -- a 1-D bias along the last dim of [..., C]
        if func_name == "bias_add" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "bias_add() takes exactly 2 arguments (tensor, bias)",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let bias_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_bias_add",
                &[tensor_val, bias_val],
            );
        }
        // tensor_slice(tensor, dim, start, end) -> tensor (alias `slice`)
        if func_name == "tensor_slice"
            || (func_name == "slice" && !self.registry.functions.contains_key(&func_name))
        {
            if args.len() != 4 {
                return Err(CodegenError::new(format!(
                    "{func_name}() takes exactly 4 arguments (tensor, dim, start, end)"
                )));
            }
            let t = self.compile_nested_expr(builder, state, args[0].value)?;
            let dim = self.compile_nested_expr(builder, state, args[1].value)?;
            let start = self.compile_nested_expr(builder, state, args[2].value)?;
            let end = self.compile_nested_expr(builder, state, args[3].value)?;
            return self.compile_call_by_name(builder, "nsl_tensor_slice", &[t, dim, start, end]);
        }
        // matmul(a, b) -> identical to a @ b (free-function form)
        if func_name == "matmul" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "matmul() takes exactly 2 arguments (a, b)",
                ));
            }
            return self.compile_binary_op(
                builder,
                state,
                args[0].value,
                BinOp::MatMul,
                args[1].value,
                call_expr,
            );
        }
        // tensor_cat(list_of_tensors, dim) -> tensor (alias `cat`)
        if func_name == "tensor_cat"
            || (func_name == "cat" && !self.registry.functions.contains_key(&func_name))
        {
            if args.len() != 2 {
                return Err(CodegenError::new(format!(
                    "{func_name}() takes exactly 2 arguments (tensor_list, dim)"
                )));
            }
            let list = self.compile_read_only_list(builder, state, args[0].value)?;
            let dim = self.compile_nested_expr(builder, state, args[1].value)?;
            let result = self.compile_call_by_name(builder, "nsl_tensor_cat", &[list, dim])?;
            self.free_read_only_list(builder, state, args[0].value, list)?;
            return Ok(result);
        }
        // reshape(tensor, shape) -- free function form
        if func_name == "reshape" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "reshape() takes exactly 2 arguments (tensor, shape)",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let shape_val = self.compile_expr(builder, state, args[1].value)?;
            let result =
                self.compile_call_by_name(builder, "nsl_tensor_reshape", &[tensor_val, shape_val])?;
            self.free_shape_literal(builder, args[1].value, shape_val)?;
            return Ok(result);
        }
        // transpose(tensor, dim0, dim1) -- free function form
        if func_name == "transpose" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 3 {
                return Err(CodegenError::new(
                    "transpose() takes exactly 3 arguments (tensor, dim0, dim1)",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let d0 = self.compile_nested_expr(builder, state, args[1].value)?;
            let d1 = self.compile_nested_expr(builder, state, args[2].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_transpose",
                &[tensor_val, d0, d1],
            );
        }
        // squeeze(tensor[, dim]) -- free function form
        if func_name == "squeeze" && !self.registry.functions.contains_key(&func_name) {
            if args.is_empty() || args.len() > 2 {
                return Err(CodegenError::new(
                    "squeeze() takes 1 or 2 arguments (tensor[, dim])",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let dim_val = if args.len() == 2 {
                self.compile_nested_expr(builder, state, args[1].value)?
            } else {
                builder.ins().iconst(cl_types::I64, i64::MIN)
            };
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_squeeze",
                &[tensor_val, dim_val],
            );
        }
        // M18a: unsqueeze(tensor, dim) -- free function form
        if func_name == "unsqueeze" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "unsqueeze() takes exactly 2 arguments (tensor, dim)",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let dim_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_unsqueeze",
                &[tensor_val, dim_val],
            );
        }
        // M18a: stack(list_of_tensors, dim) -> tensor
        if func_name == "stack" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "stack() takes exactly 2 arguments (tensor_list, dim)",
                ));
            }
            let list_val = self.compile_read_only_list(builder, state, args[0].value)?;
            let dim_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let result =
                self.compile_call_by_name(builder, "nsl_tensor_stack", &[list_val, dim_val])?;
            self.free_read_only_list(builder, state, args[0].value, list_val)?;
            return Ok(result);
        }
        // contiguous(tensor) -> tensor — materialize non-contiguous views
        if func_name == "contiguous" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 1 {
                return Err(CodegenError::new(
                    "contiguous() takes exactly 1 argument (tensor)",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_tensor_contiguous", &[tensor_val]);
        }
        // M18a: causal_mask(seq_len) -> tensor
        if func_name == "causal_mask" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 1 {
                return Err(CodegenError::new(
                    "causal_mask() takes exactly 1 argument (seq_len)",
                ));
            }
            let seq_len_val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_tensor_causal_mask", &[seq_len_val]);
        }
        // PCA Stage B: scaled_dot_product_attention_masked(Q, K, V, scale, mask)
        // Additive-mask attention for packed sequences. Always the naive
        // path: softmax((Q @ K.T) * scale + mask) @ V. The mask REPLACES
        // the causal mask (a packed block-diagonal mask already encodes
        // within-doc causality), and the fused flash FFI has no mask slot —
        // so a @flash_attention context deliberately does NOT divert this
        // call (warned below); masked flash kernels are the Stage C work.
        if func_name == "scaled_dot_product_attention_masked"
            && !self.registry.functions.contains_key(&func_name)
        {
            if args.len() != 5 {
                return Err(CodegenError::new(
                    "scaled_dot_product_attention_masked() requires exactly 5 arguments \
                     (Q, K, V, scale, mask)",
                ));
            }
            if self.kernels.flash_attention_context.is_some() {
                nsl_log::nsl_log!(WARN, "nsl", 
                    "[nsl] note: scaled_dot_product_attention_masked ignores the \
                     @flash_attention context — the fused kernel has no additive-mask \
                     slot; using the naive masked path (masked flash kernels are \
                     planned work)."
                );
            }
            let q_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let k_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let v_val = self.compile_nested_expr(builder, state, args[2].value)?;
            let scale_val = self.compile_nested_expr(builder, state, args[3].value)?;
            let mask_val = self.compile_nested_expr(builder, state, args[4].value)?;
            // Grouped K/V is refused with a message (the naive chain reads K
            // and V with Q's head count).
            let which_masked = builder.ins().iconst(cl_types::I64, 1);
            self.compile_call_by_name(
                builder,
                "nsl_sdpa_require_equal_kv_heads",
                &[q_val, k_val, v_val, which_masked],
            )?;

            let dim_m2 = builder.ins().iconst(cl_types::I64, -2_i64);
            let dim_m1 = builder.ins().iconst(cl_types::I64, -1_i64);
            let k_t = self.compile_call_by_name(
                builder,
                "nsl_tensor_transpose",
                &[k_val, dim_m2, dim_m1],
            )?;
            let flags0 = builder.ins().iconst(cl_types::I8, 0);
            let scores =
                self.compile_traced_call(builder, "nsl_tensor_matmul", &[q_val, k_t, flags0])?;
            // Each intermediate is released after its last use, as in the
            // plain chain: see the comment there. `mask_val` is the CALLER's
            // mask argument, so it is not released here.
            self.release_chain_tensors(builder, &[k_t])?;
            let scaled = self.compile_traced_call(
                builder,
                "nsl_tensor_mul_scalar",
                &[scores, scale_val, flags0],
            )?;
            self.release_chain_tensors(builder, &[scores])?;
            let masked =
                self.compile_traced_call(builder, "nsl_tensor_add", &[scaled, mask_val, flags0])?;
            self.release_chain_tensors(builder, &[scaled])?;
            let dim_neg1 = builder.ins().iconst(cl_types::I64, -1_i64);
            let attn =
                self.compile_traced_call(builder, "nsl_tensor_softmax", &[masked, dim_neg1])?;
            self.release_chain_tensors(builder, &[masked])?;
            let out = self.compile_traced_call(
                builder,
                "nsl_tensor_matmul",
                &[attn, v_val, flags0],
            )?;
            self.release_chain_tensors(builder, &[attn])?;
            return Ok(out);
        }

        // PCA Stage C: scaled_dot_product_attention_packed(Q, K, V, scale,
        // segment_ids) on the TAPE path — always the naive additive-mask
        // chain (identical numerics to the fused/source-AD path). The dense
        // [b,1,s,s] mask is DERIVED from segment_ids at runtime
        // (`nsl_packed_mask_from_segment_ids` — the DataLoader no longer
        // ships it); the fused segment kernel family remains a
        // source-AD-only dispatch (WGGO consumption requires source AD
        // anyway), so tape replay through primitive ops needs no segment
        // awareness beyond the derived mask.
        if func_name == "scaled_dot_product_attention_packed"
            && !self.registry.functions.contains_key(&func_name)
        {
            if args.len() != 5 {
                return Err(CodegenError::new(
                    "scaled_dot_product_attention_packed() requires exactly 5 arguments \
                     (Q, K, V, scale, segment_ids)",
                ));
            }
            let q_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let k_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let v_val = self.compile_nested_expr(builder, state, args[2].value)?;
            let scale_val = self.compile_nested_expr(builder, state, args[3].value)?;
            let seg_val = self.compile_nested_expr(builder, state, args[4].value)?;
            // Grouped K/V is refused with a message, as on the source-AD path.
            let which_packed = builder.ins().iconst(cl_types::I64, 0);
            self.compile_call_by_name(
                builder,
                "nsl_sdpa_require_equal_kv_heads",
                &[q_val, k_val, v_val, which_packed],
            )?;
            let mask_val = self.compile_call_by_name(
                builder,
                "nsl_packed_mask_from_segment_ids",
                &[seg_val],
            )?;

            let dim_m2 = builder.ins().iconst(cl_types::I64, -2_i64);
            let dim_m1 = builder.ins().iconst(cl_types::I64, -1_i64);
            let k_t = self.compile_call_by_name(
                builder,
                "nsl_tensor_transpose",
                &[k_val, dim_m2, dim_m1],
            )?;
            let flags0 = builder.ins().iconst(cl_types::I8, 0);
            let scores =
                self.compile_traced_call(builder, "nsl_tensor_matmul", &[q_val, k_t, flags0])?;
            // Each intermediate is released after its last use, as in the
            // plain chain: see the comment there.
            self.release_chain_tensors(builder, &[k_t])?;
            let scaled = self.compile_traced_call(
                builder,
                "nsl_tensor_mul_scalar",
                &[scores, scale_val, flags0],
            )?;
            self.release_chain_tensors(builder, &[scores])?;
            let like_mask = self.compile_call_by_name(
                builder,
                "nsl_tensor_cast_like",
                &[mask_val, scaled],
            )?;
            let masked =
                self.compile_traced_call(builder, "nsl_tensor_add", &[scaled, like_mask, flags0])?;
            // The derived mask is this call site's own allocation, and so is
            // what `cast_like` returns (a second reference to the mask where
            // the dtypes agree).
            self.release_chain_tensors(builder, &[scaled, like_mask, mask_val])?;
            let dim_neg1 = builder.ins().iconst(cl_types::I64, -1_i64);
            let attn =
                self.compile_traced_call(builder, "nsl_tensor_softmax", &[masked, dim_neg1])?;
            self.release_chain_tensors(builder, &[masked])?;
            let out = self.compile_traced_call(
                builder,
                "nsl_tensor_matmul",
                &[attn, v_val, flags0],
            )?;
            self.release_chain_tensors(builder, &[attn])?;
            return Ok(out);
        }

        // M27: scaled_dot_product_attention(Q, K, V, scale, causal=false)
        // Naive path: softmax((Q @ K.T) * scale [+ causal_mask]) @ V
        // Flash path: PTX dispatch via nsl_flash_attention when @flash_attention decorator is present
        if func_name == "scaled_dot_product_attention"
            && !self.registry.functions.contains_key(&func_name)
        {
            if args.len() < 4 {
                return Err(CodegenError::new(
                    "scaled_dot_product_attention() requires at least 4 arguments (Q, K, V, scale)",
                ));
            }

            let q_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let k_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let v_val = self.compile_nested_expr(builder, state, args[2].value)?;
            let scale_val = self.compile_nested_expr(builder, state, args[3].value)?;

            // Causal flag: POSITIONAL arg 5 or named `causal=`, defaulting to
            // TRUE when absent — the same contract source AD reads
            // (`source_ad.rs`'s ScaledDotProductAttention arm inspects
            // `input_vars[4]` positionally and defaults to causal) and the
            // same default `@flash_attention` documents.
            //
            // This path previously honoured ONLY the named spelling and
            // defaulted to FALSE, so the two AD modes disagreed on both
            // conventions at once. The stdlib GQA passes the flag
            // POSITIONALLY (`scaled_dot_product_attention(q, k, v, scale,
            // true)` in nsl/nn/gqa.nsl), which meant every tape-mode causal
            // LM — including the 50M coder model — silently trained with
            // BIDIRECTIONAL attention: each position could read its own
            // future tokens. It shows up as a systematically LOWER tape loss
            // (label leakage helps once training starts), which is exactly
            // the residual the item-5 AD differential could not explain.
            // `causal` is a COMPILE-TIME branch here (it decides whether the
            // mask is built at all, below), so anything this path cannot
            // resolve to a literal must REFUSE rather than fall back to the
            // default: a silent default compiles a different attention
            // function than the source says, which is the whole bug class
            // this contract exists to close (deferral-must-refuse; the
            // unresolved-dropout-p refusal in `source_ad.rs` is the
            // precedent). Refusing is also what keeps the two AD modes
            // honest: source AD resolves `let`-bound constants through the
            // Wengert graph and this path cannot, so a program that differs
            // between them fails loudly instead of training two different
            // models.
            let mut causal = true;
            let mut explicit_causal: Option<bool> = None;
            let mut positional_seen = false;
            for arg in args.iter().skip(4) {
                match arg.name {
                    Some(name_sym) => {
                        let name = self.resolve_sym(name_sym).to_string();
                        if name != "causal" {
                            return Err(CodegenError::new(format!(
                                "scaled_dot_product_attention() has no keyword argument \
                                 '{name}' (the only optional argument is `causal`). \
                                 Source AD reads this slot POSITIONALLY, so a \
                                 misspelled keyword would silently mean different \
                                 things in the two AD modes"
                            )));
                        }
                    }
                    None => {
                        if positional_seen {
                            return Err(CodegenError::new(
                                "scaled_dot_product_attention() takes at most 5 arguments \
                                 (Q, K, V, scale, causal)",
                            ));
                        }
                        positional_seen = true;
                    }
                }
                match *self.arena.expr_kind(arg.value) {
                    ExprKind::BoolLiteral(b) => {
                        causal = b;
                        explicit_causal = Some(b);
                    }
                    _ => {
                        return Err(CodegenError::new(
                            "scaled_dot_product_attention()'s `causal` argument must be a \
                             bool literal (`true` / `false`): it selects the attention \
                             function at COMPILE time, so a variable, config field or \
                             non-bool literal cannot be honoured here. Write the literal \
                             at the call site, or branch on the flag in NSL and call \
                             scaled_dot_product_attention() with a literal in each arm",
                        ));
                    }
                }
            }

            // Check if the enclosing function has @flash_attention decorator
            if let Some(fa_ctx) = self.kernels.flash_attention_context.as_ref() {
                // The decorator, not the call site, governs causality on this
                // path (the flag is baked into the synthesized kernel name).
                // Source AD honours the CALL SITE for the same program, so a
                // disagreement is the same silent two-functions-one-program
                // split this contract closes — refuse instead of letting the
                // decorator quietly win.
                let decorator_causal = fa_ctx.config.causal;
                if let Some(site) = explicit_causal
                    && site != decorator_causal
                {
                    return Err(CodegenError::new(format!(
                        "scaled_dot_product_attention(causal = {site}) contradicts the \
                             enclosing @flash_attention(causal = {decorator_causal}) \
                             decorator, whose value is baked into the synthesized kernel. \
                             Make them agree, or drop the decorator to take the naive path"
                    )));
                }
                // The decorated kernels read K/V with Q's head count: grouped
                // K/V reaches them expanded (on a live tape the expansion is
                // recorded, so its gradient is summed back over each group).
                let (k_use, v_use, expanded) =
                    self.emit_sdpa_expand_kv(builder, q_val, k_val, v_val)?;
                // The decorated kernels read their operands' memory as
                // contiguous `[b, h, s, d]`. The stdlib hands them head views
                // (`x.reshape([b, s, h, d]).transpose(1, 2)` of a projection,
                // and RoPE keeps that layout), so each operand is made
                // contiguous first: a copy for a view (recorded on a live
                // tape, so its gradient reaches the view), the tensor itself
                // otherwise.
                let mut contiguous = Vec::with_capacity(3);
                for t in [q_val, k_use, v_use] {
                    contiguous.push(self.compile_call_by_name(builder, "nsl_tensor_contiguous", &[t])?);
                }
                let out = self.compile_flash_attention_call(
                    builder,
                    state,
                    contiguous[0],
                    contiguous[1],
                    contiguous[2],
                    scale_val,
                )?;
                for t in contiguous.into_iter().chain(expanded) {
                    self.compile_call_by_name(builder, "nsl_tensor_free_transient", &[t])?;
                }
                return Ok(out);
            }

            // M34: `@context_parallel` decorator (ring attention).
            //
            // There is no ring: a program runs on one device and this call
            // falls through to the naive attention path. `ring_size == 1` is
            // plain attention, so only a larger ring warns.
            #[cfg(feature = "experimental-cpdt")]
            let cp_config = crate::moe::resolve_decorator_config_for_call_site(
                self.current_method_model_name.as_deref(),
                &self.features.context_parallel_configs,
            )
            .map(|(_, info)| info);
            #[cfg(not(feature = "experimental-cpdt"))]
            let cp_config: Option<&crate::context_parallel::ContextParallelInfo> = None;

            if let Some(cp_info) = cp_config
                && cp_info.ring_size >= 2
            {
                nsl_log::nsl_log!(WARN, "nsl", 
                    "[nsl] warning: @context_parallel(ring_size={}) — ring attention is not implemented: there is no multi-device distribution (send/recv, NCCL). The forward runs on this device without sharding K/V across ranks.",
                    cp_info.ring_size
                );
            }
            // Naive path: softmax(apply_causal_mask((Q @ K.T) * scale)) @ V,
            // on K/V expanded to Q's head count when they are grouped (the
            // expansion is recorded on a live tape like the ops `nsl.nn.gqa`
            // used to write out, so the backward sums each group).
            let (k_val, v_val, kv_expanded) =
                self.emit_sdpa_expand_kv(builder, q_val, k_val, v_val)?;
            let dim_m2 = builder.ins().iconst(cl_types::I64, -2_i64);
            let dim_m1 = builder.ins().iconst(cl_types::I64, -1_i64);
            let k_t = self.compile_call_by_name(
                builder,
                "nsl_tensor_transpose",
                &[k_val, dim_m2, dim_m1],
            )?;
            // Each intermediate is released right after the last op that
            // reads it: the chain's tensors are never named in NSL source and
            // none is reachable from the result. A recording tape keeps a
            // reference of its own to what its backward reads (both operands
            // of each matmul, the softmax output) and names everything else by
            // id, so a release here never frees under it. Holding them until
            // the tape stopped cost four S x S tensors per layer through the
            // backward, and without a tape all of them lived until the chain
            // ended.
            //
            // ELTLS (FBIP-3): nsl_tensor_matmul takes a flags byte.
            let matmul_flags0 = builder.ins().iconst(cl_types::I8, 0);
            let scores = self.compile_traced_call(builder, "nsl_tensor_matmul", &[q_val, k_t, matmul_flags0])?;
            // `kv_expanded` is 0 where K and V came with Q's head count, and
            // releasing 0 does nothing. `k_t` holds the data of the expanded K
            // until it is released itself.
            let [k_expanded, v_expanded] = kv_expanded;
            self.release_chain_tensors(builder, &[k_t, k_expanded])?;
            let scaled =
                self.compile_traced_call(builder, "nsl_tensor_mul_scalar", &[scores, scale_val, matmul_flags0])?;
            self.release_chain_tensors(builder, &[scores])?;

            let masked = if causal {
                let dim_neg2 = builder.ins().iconst(cl_types::I64, -2_i64);
                let seq_len =
                    self.compile_call_by_name(builder, "nsl_tensor_shape_dim", &[q_val, dim_neg2])?;
                let f32_mask =
                    self.compile_call_by_name(builder, "nsl_tensor_causal_mask", &[seq_len])?;
                // In the scores' dtype: f16 and bf16 scores take no f32 mask.
                // Where the dtypes agree this is a second reference to
                // `f32_mask`, so both are released.
                let mask = self.compile_call_by_name(
                    builder,
                    "nsl_tensor_cast_like",
                    &[f32_mask, scaled],
                )?;
                // ELTLS (FBIP-3): nsl_tensor_add takes flags=0 here.
                let flags_zero = builder.ins().iconst(cl_types::I8, 0);
                let masked = self.compile_traced_call(builder, "nsl_tensor_add", &[scaled, mask, flags_zero])?;
                self.release_chain_tensors(builder, &[scaled, f32_mask, mask])?;
                masked
            } else {
                // Not masked: `scaled` itself, released once below.
                scaled
            };

            let dim_neg1 = builder.ins().iconst(cl_types::I64, -1_i64);
            let attn_weights =
                self.compile_traced_call(builder, "nsl_tensor_softmax", &[masked, dim_neg1])?;
            self.release_chain_tensors(builder, &[masked])?;
            // ELTLS (FBIP-3): nsl_tensor_matmul takes a flags byte.
            let final_matmul_flags0 = builder.ins().iconst(cl_types::I8, 0);
            let attn_out = self.compile_traced_call(
                builder,
                "nsl_tensor_matmul",
                &[attn_weights, v_val, final_matmul_flags0],
            )?;
            self.release_chain_tensors(builder, &[attn_weights, v_expanded])?;
            return Ok(attn_out);
        }

        // sum/mean with dim args -- overload: sum(tensor) or sum(tensor, dim, keepdim)
        if matches!(func_name.as_str(), "sum" | "mean") {
            if args.len() == 1 {
                // M46: Full reductions (no dim arg) don't have 1-arg deterministic variants;
                // deterministic swap only applies to the 3-arg sum_dim/mean_dim below.
                let val = self.compile_nested_expr(builder, state, args[0].value)?;
                let rt_name = format!("nsl_tensor_{func_name}");
                return self.compile_traced_call(builder, &rt_name, &[val]);
            } else if args.len() == 3 {
                let t = self.compile_nested_expr(builder, state, args[0].value)?;
                let listed = self.listed_dims(state, Some(args[1].value));
                let dim = self.compile_nested_expr(builder, state, args[1].value)?;
                let keepdim = self.compile_nested_expr(builder, state, args[2].value)?;
                if let Some(written) = listed {
                    return self.compile_reduction_over(
                        builder,
                        &func_name,
                        t,
                        (written, dim),
                        Some(keepdim),
                    );
                }
                if is_none_literal(&self.arena, args[1].value) {
                    return self.compile_reduction(
                        builder,
                        &func_name,
                        false,
                        t,
                        None,
                        None,
                        Some(keepdim),
                    );
                }
                // To the user `-1` is the LAST dim, as for reduce_max and
                // softmax (and source AD's lowering); to nsl_tensor_sum_dim
                // and mean_dim it is the GLOBAL-reduction sentinel, so
                // `sum(x, -1, 0)` summed everything. Resolve a negative dim
                // against the rank before the call.
                let dim = self.compile_call_by_name(builder, "nsl_tensor_resolve_dim", &[t, dim])?;
                // M46: Swap to deterministic kernel variants when deterministic mode is active
                let rt_name = if self.compile_options.determinism.enabled {
                    match func_name.as_str() {
                        "sum" => "nsl_tensor_reduce_sum_deterministic".to_string(),
                        "mean" => "nsl_tensor_reduce_mean_deterministic".to_string(),
                        _ => format!("nsl_tensor_{func_name}_dim"),
                    }
                } else {
                    format!("nsl_tensor_{func_name}_dim")
                };
                return self.compile_traced_call(builder, &rt_name, &[t, dim, keepdim]);
            } else {
                return Err(CodegenError::new(format!(
                    "{func_name}() takes 1 or 3 arguments"
                )));
            }
        }

        // Tokenizer functions (M15)
        if func_name == "byte_tokenizer_new" {
            return self.compile_call_by_name(builder, "nsl_byte_tokenizer_new", &[]);
        }
        if func_name == "bpe_train" {
            if args.len() != 4 {
                return Err(CodegenError::new("bpe_train() takes exactly 4 arguments (corpus_path, vocab_size, min_freq, special_tokens)"));
            }
            let path_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let vocab_size = self.compile_nested_expr(builder, state, args[1].value)?;
            let min_freq = self.compile_nested_expr(builder, state, args[2].value)?;
            let special_tokens = self.compile_nested_expr(builder, state, args[3].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_bpe_train",
                &[path_val, vocab_size, min_freq, special_tokens],
            );
        }
        if func_name == "tokenizer_load" {
            if args.len() != 1 {
                return Err(CodegenError::new(
                    "tokenizer_load() takes exactly 1 argument (path)",
                ));
            }
            let path_val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_tokenizer_load", &[path_val]);
        }
        if func_name == "tokenizer_save" {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "tokenizer_save() takes exactly 2 arguments (handle, path)",
                ));
            }
            let handle = self.compile_nested_expr(builder, state, args[0].value)?;
            let path_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(builder, "nsl_tokenizer_save", &[handle, path_val]);
        }
        if func_name == "tokenizer_encode" {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "tokenizer_encode() takes exactly 2 arguments (handle, text)",
                ));
            }
            let handle = self.compile_nested_expr(builder, state, args[0].value)?;
            let text_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(builder, "nsl_tokenizer_encode", &[handle, text_val]);
        }
        if func_name == "tokenizer_decode" {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "tokenizer_decode() takes exactly 2 arguments (handle, tensor)",
                ));
            }
            let handle = self.compile_nested_expr(builder, state, args[0].value)?;
            let tensor_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tokenizer_decode",
                &[handle, tensor_val],
            );
        }
        if func_name == "tokenizer_vocab_size" {
            if args.len() != 1 {
                return Err(CodegenError::new(
                    "tokenizer_vocab_size() takes exactly 1 argument (handle)",
                ));
            }
            let handle = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_tokenizer_vocab_size", &[handle]);
        }
        if func_name == "tokenizer_encode_batch" {
            if args.len() != 5 {
                return Err(CodegenError::new("tokenizer_encode_batch() takes exactly 5 arguments (handle, texts, padding, truncation, max_len)"));
            }
            let handle = self.compile_nested_expr(builder, state, args[0].value)?;
            let texts = self.compile_nested_expr(builder, state, args[1].value)?;
            let padding = self.compile_nested_expr(builder, state, args[2].value)?;
            let padding_i8 = if builder.func.dfg.value_type(padding) == cl_types::I8 {
                padding
            } else {
                builder.ins().ireduce(cl_types::I8, padding)
            };
            let truncation = self.compile_nested_expr(builder, state, args[3].value)?;
            let truncation_i8 = if builder.func.dfg.value_type(truncation) == cl_types::I8 {
                truncation
            } else {
                builder.ins().ireduce(cl_types::I8, truncation)
            };
            let max_len = self.compile_nested_expr(builder, state, args[4].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tokenizer_encode_batch",
                &[handle, texts, padding_i8, truncation_i8, max_len],
            );
        }

        // Quantization functions (M16)
        if func_name == "nsl_qtensor_quantize" && !self.registry.functions.contains_key(&func_name)
        {
            if args.len() != 5 {
                return Err(CodegenError::new("nsl_qtensor_quantize() takes exactly 5 arguments (tensor, dtype, granularity, axis, group_size)"));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let dtype_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let gran_val = self.compile_nested_expr(builder, state, args[2].value)?;
            let axis_val = self.compile_nested_expr(builder, state, args[3].value)?;
            let group_val = self.compile_nested_expr(builder, state, args[4].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_qtensor_quantize",
                &[tensor_val, dtype_val, gran_val, axis_val, group_val],
            );
        }
        if func_name == "nsl_qtensor_dequantize"
            && !self.registry.functions.contains_key(&func_name)
        {
            if args.len() != 1 {
                return Err(CodegenError::new(
                    "nsl_qtensor_dequantize() takes exactly 1 argument (qtensor)",
                ));
            }
            let qt_val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_qtensor_dequantize", &[qt_val]);
        }
        if func_name == "nsl_qtensor_matmul_mixed"
            && !self.registry.functions.contains_key(&func_name)
        {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "nsl_qtensor_matmul_mixed() takes exactly 2 arguments (tensor, qtensor)",
                ));
            }
            let x_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let qw_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_qtensor_matmul_mixed",
                &[x_val, qw_val],
            );
        }
        if func_name == "nsl_qtensor_dtype" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 1 {
                return Err(CodegenError::new(
                    "nsl_qtensor_dtype() takes exactly 1 argument (qtensor)",
                ));
            }
            let qt_val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_qtensor_dtype", &[qt_val]);
        }
        if func_name == "nsl_qtensor_shape" && !self.registry.functions.contains_key(&func_name) {
            if args.len() != 1 {
                return Err(CodegenError::new(
                    "nsl_qtensor_shape() takes exactly 1 argument (qtensor)",
                ));
            }
            let qt_val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_qtensor_shape", &[qt_val]);
        }

        // HuggingFace model loading intrinsic: from_hf("repo_id", model_var)
        if func_name == "from_hf" {
            return self.compile_from_hf(builder, state, args);
        }

        // ONNX export intrinsic: to_onnx(model, input, "output.onnx")
        if func_name == "to_onnx" {
            return self.compile_to_onnx(builder, state, args);
        }

        // Checkpoint I/O: model_save(model, "path.nslm")
        if func_name == "model_save" {
            return self.compile_model_save(builder, state, args);
        }

        // Checkpoint I/O: model_load(model, "path.nslm")
        if func_name == "model_load" {
            return self.compile_model_load(builder, state, args);
        }

        // Safetensors load intrinsic: load_safetensors(path, device=0)
        // Optional second arg: device (0=CPU default, 1=CUDA)
        if func_name == "load_safetensors" {
            if args.is_empty() || args.len() > 2 {
                return Err(CodegenError::new(
                    "load_safetensors() takes 1-2 arguments (path, device=0)",
                ));
            }
            let path_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let path_len = match *self.arena.expr_kind(args[0].value) {
                ExprKind::StringLiteral(s) => {
                    builder.ins().iconst(cl_types::I64, self.arena.str(s).len() as i64)
                }
                _ => self.compile_call_by_name(builder, "nsl_str_len", &[path_val])?,
            };
            let device_val = if args.len() > 1 {
                self.compile_nested_expr(builder, state, args[1].value)?
            } else {
                builder.ins().iconst(cl_types::I64, 0)
            };
            return self.compile_call_by_name(
                builder,
                "nsl_safetensors_load",
                &[path_val, path_len, device_val],
            );
        }

        // Safetensors save intrinsic: save_safetensors(weights_dict, path)
        if func_name == "save_safetensors" {
            if args.len() != 2 {
                return Err(CodegenError::new(
                    "save_safetensors() takes exactly 2 arguments (weights_dict, path)",
                ));
            }
            let dict_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let path_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let path_len = match *self.arena.expr_kind(args[1].value) {
                ExprKind::StringLiteral(s) => {
                    builder.ins().iconst(cl_types::I64, self.arena.str(s).len() as i64)
                }
                _ => self.compile_call_by_name(builder, "nsl_str_len", &[path_val])?,
            };
            return self.compile_call_by_name(
                builder,
                "nsl_safetensors_save",
                &[dict_val, path_val, path_len],
            );
        }

        // CPDT Part III v2.5 SwiGLU MoE FFN lowering:
        // `moe_dispatch_swiglu(tokens, logits, experts_gate, experts_up,
        // experts_down)` is the 5-arg variant that emits
        // `nsl_moe_dispatch_full_v4` (Mixtral's default FFN structure).
        // Coexists with v2 `moe_dispatch` and v3 `moe_dispatch_ffn`;
        // users opt in by switching intrinsics.
        //
        // No silent fallback to v3/v2 — users that call this intrinsic
        // explicitly want SwiGLU. Failure is loud, message lists the
        // expected WeightMap keys.
        if func_name == "moe_dispatch_swiglu" {
            #[cfg(not(feature = "experimental-cpdt"))]
            {
                return Err(crate::error::CodegenError::new(
                    "moe_dispatch_swiglu() requires `--features experimental-cpdt`",
                ));
            }
            #[cfg(feature = "experimental-cpdt")]
            {
            if args.len() != 5 && args.len() != 8 {
                // v2.14 fix F7 (IMPORTANT adversarial review): cite a
                // concrete biased-v4 family. v3's F7 names GPT-2/OPT
                // for the bias case (well-known); v4 biased variants
                // are rarer but T5-style models with SwiGLU + bias do
                // exist (and any NSL-converted GeGLU/ReGLU MoE could
                // ship biases). Naming the convention makes the
                // 8-arg form recognizable.
                return Err(crate::error::CodegenError::new(
                    "moe_dispatch_swiglu() takes 5 arguments (tokens, router_logits, experts_gate, \
                     experts_up, experts_down) OR 8 arguments (..., experts_gate_bias, \
                     experts_up_bias, experts_down_bias). The 8-arg form is required when the \
                     loaded weight bundle has v4 FFN biases — all 3 (gate, up, down) are \
                     required if any are present (v4 paper convention; mirrors v3's GPT-2 / OPT \
                     pattern but with 3 directions instead of 2). The 5-arg form is the default \
                     for the Mixtral / DeepSeek convention which omits FFN bias.",
                ));
            }
            let tokens_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let logits_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let experts_gate_val = self.compile_nested_expr(builder, state, args[2].value)?;
            let experts_up_val = self.compile_nested_expr(builder, state, args[3].value)?;
            let experts_down_val = self.compile_nested_expr(builder, state, args[4].value)?;
            // v2.14: 8-arg form compiles 3 bias expressions; 5-arg
            // leaves bias_vals = None and emits iconst(0)/iconst(0)/
            // iconst(0) at the call site (preserves v2.5/v2.7 v4
            // emission byte-identical for bias-free MoE).
            let bias_vals: Option<(_, _, _)> = if args.len() == 8 {
                let g = self.compile_nested_expr(builder, state, args[5].value)?;
                let u = self.compile_nested_expr(builder, state, args[6].value)?;
                let d = self.compile_nested_expr(builder, state, args[7].value)?;
                Some((g, u, d))
            } else {
                None
            };

            // CPDT Part III v2.19 — use the model-method-aware helper
            // so multi-model `@moe` builds resolve each call site to
            // its own model's MoE config. Multi-MoE-PER-model is the
            // documented v2.next deferral (helper returns None and
            // the call site falls into the hard-error path).
            let config_with_key = crate::moe::resolve_decorator_config_for_call_site(
                self.current_method_model_name.as_deref(),
                &self.features.moe_configs,
            );
            let (cfg_key, num_experts, top_k, capacity_factor, activation, weight_prefix) =
                match &config_with_key {
                    Some((k, info)) => (
                        Some(k.clone()),
                        info.num_experts,
                        info.top_k,
                        info.capacity_factor,
                        info.activation,
                        info.weight_prefix.clone(),
                    ),
                    // Fallback path is unreachable when v4 dims resolve
                    // (config_with_key=None ⇒ lookup_key=None ⇒
                    // v4_dims=None ⇒ hard error before activation is
                    // consumed). Mirrors the v3 arm's use of
                    // MoeActivation::default() so a future flip of the
                    // default can't silently diverge v3 vs v4 fallbacks.
                    None => (None, 8, 2, 1.25f32, crate::moe::MoeActivation::default(), None),
                };

            // CPDT Part III v2.8 — gate-activation selection.
            // v4 now accepts gate_activation_kind ∈ {1, 2, 3}
            // (SwiGLU/GeGLU/ReGLU). `@moe(activation="…")` is the source
            // of truth, mapping silu→1, gelu→2, relu→3.
            //
            // Identity is REFUSED at the codegen boundary (matching the
            // runtime FFI's upfront gate). A GLU with identity gate
            // degenerates to `gate * up @ down`, which is structurally
            // non-Mixtral; callers that genuinely want no gate should
            // use `moe_dispatch_ffn` (v3 FFI, 2-weight FFN) with
            // `@moe(activation="identity")`, not v4.
            if activation == crate::moe::MoeActivation::Identity {
                return Err(crate::error::CodegenError::new(
                    "moe_dispatch_swiglu: @moe(activation=\"identity\") is invalid \
                     for the SwiGLU FFI — a GLU with identity gate degenerates to \
                     `gate * up @ down`, which is not a known production MoE \
                     structure. Use `moe_dispatch_ffn` (v3 FFI) for a 2-weight FFN \
                     without a gate activation. Valid v4 activations: silu \
                     (SwiGLU, default), gelu (GeGLU), relu (ReGLU)."
                        .to_string(),
                ));
            }

            let num_experts_val = builder
                .ins()
                .iconst(cranelift_codegen::ir::types::I64, num_experts as i64);
            let top_k_val = builder
                .ins()
                .iconst(cranelift_codegen::ir::types::I64, top_k as i64);
            let cap_bits = builder.ins().iconst(
                cranelift_codegen::ir::types::I64,
                capacity_factor.to_bits() as i64,
            );
            let gate_activation_val = builder
                .ins()
                .iconst(cranelift_codegen::ir::types::I64, activation as i64);

            // CPDT Part III v2.7 — `@moe(weight_prefix="…")` overrides
            // the moe_configs key for WeightMap lookups. When Some,
            // the v4 arm derives dims under that prefix (so a user
            // running against an HF Mixtral safetensors file can say
            // `weight_prefix="model.layers.0.block_sparse_moe"` even
            // though NSL field names cannot contain `.`).
            let lookup_key = weight_prefix.as_ref().or(cfg_key.as_ref()).cloned();
            let v4_dims = if let (Some(key), Some(weight_map)) =
                (lookup_key.as_ref(), self.features.weight_map.as_ref())
            {
                crate::moe::derive_v4_dims(weight_map, key, num_experts)
            } else {
                None
            };

            // CPDT Part III v2.14 fix F1 (IMPORTANT adversarial review):
            // orphan-bias pre-pass for v4, symmetric to v2.12 F2 for v3.
            // If bias entries are present but the weight dims fail to
            // resolve (e.g., malformed bundle: biases present but
            // missing or mis-shaped weight tensors), surface a bias-
            // aware error BEFORE falling through to the generic v4-
            // dims-not-resolvable diagnostic. Without this gate the
            // user only sees "missing experts.gate/up/down.weight"
            // with no hint that orphan v4 biases also exist in the
            // bundle and would have activated with the right weight
            // pack.
            if v4_dims.is_none()
                && let (Some(key), Some(weight_map)) =
                    (lookup_key.as_ref(), self.features.weight_map.as_ref())
                && crate::moe::any_v4_bias_entry_present(weight_map, key)
            {
                return Err(crate::error::CodegenError::new(format!(
                    "moe_dispatch_swiglu: WeightMap under '{key}' contains v4 bias \
                             entries (`experts.gate.bias` and/or `experts.up.bias` and/or \
                             `experts.down.bias`) BUT the v4 weight dimensions could not \
                             be resolved (missing or mis-shaped `experts.gate.weight` / \
                             `experts.up.weight` / `experts.down.weight`). This is an \
                             orphaned-bias bundle: the biases would never activate \
                             because their parent projections are absent. Fix the bundle \
                             by adding the missing weight tensors (and re-running any \
                             auto-pack step), or remove the orphaned biases."
                )));
            }

            if let Some((hidden_dim, intermediate_dim)) = v4_dims {
                let block = num_experts * hidden_dim * intermediate_dim;
                self.refuse_bad_moe_weight_operands(
                    "moe_dispatch_swiglu",
                    &[
                        (args[2].value, "third (experts_gate)", block),
                        (args[3].value, "fourth (experts_up)", block),
                        (args[4].value, "fifth (experts_down)", block),
                    ],
                )?;
                // CPDT Part III v2.14 source-activation gate. Mirrors
                // v3's v2.12 detection: when the WeightMap has v4
                // biases, the source MUST use the 8-arg form so the
                // bias pointers reach the FFI; the 5-arg form would
                // silently drop them. Partial / mis-shaped biases
                // also refuse here with actionable element counts.
                let weight_map_has_biases = if let (Some(key), Some(weight_map)) =
                    (lookup_key.as_ref(), self.features.weight_map.as_ref())
                {
                    match crate::moe::detect_v4_biases(
                        weight_map,
                        key,
                        num_experts,
                        hidden_dim,
                        intermediate_dim,
                    ) {
                        Ok(opt) => opt.is_some(),
                        Err(msg) => {
                            return Err(crate::error::CodegenError::new(format!(
                                "moe_dispatch_swiglu: {msg}"
                            )));
                        }
                    }
                } else {
                    false
                };
                if weight_map_has_biases && bias_vals.is_none() {
                    return Err(crate::error::CodegenError::new(format!(
                        "moe_dispatch_swiglu: WeightMap under '{}' has v4 FFN biases \
                         (`experts.gate.bias` + `experts.up.bias` + `experts.down.bias`), but \
                         the call site uses the 5-arg form (no bias). To activate the loaded \
                         biases, add the bias model fields and call the 8-arg form: \
                         `moe_dispatch_swiglu(tokens, logits, experts_gate, experts_up, \
                         experts_down, experts_gate_bias, experts_up_bias, experts_down_bias)`. \
                         Or, to drop the loaded biases, remove them from the weight bundle.",
                        lookup_key.as_deref().unwrap_or("?")
                    )));
                }

                let hidden_val = builder.ins().iconst(
                    cranelift_codegen::ir::types::I64,
                    hidden_dim as i64,
                );
                let intermediate_val = builder.ins().iconst(
                    cranelift_codegen::ir::types::I64,
                    intermediate_dim as i64,
                );
                // v2.14: bias args. The 5-arg form emits 3 separate
                // iconst(0) values (matches v2.12 F1 Cranelift IR
                // hygiene — no Value reuse across arg slots). The
                // 8-arg form threads the compiled bias expressions.
                let (bias_gate_arg, bias_up_arg, bias_down_arg) = match bias_vals {
                    Some((g, u, d)) => (g, u, d),
                    None => {
                        let zg = builder
                            .ins()
                            .iconst(cranelift_codegen::ir::types::I64, 0_i64);
                        let zu = builder
                            .ins()
                            .iconst(cranelift_codegen::ir::types::I64, 0_i64);
                        let zd = builder
                            .ins()
                            .iconst(cranelift_codegen::ir::types::I64, 0_i64);
                        (zg, zu, zd)
                    }
                };
                let result = self.compile_call_by_name(
                    builder,
                    "nsl_moe_dispatch_full_v4",
                    &[
                        tokens_val,
                        logits_val,
                        experts_gate_val,
                        experts_up_val,
                        experts_down_val,
                        num_experts_val,
                        top_k_val,
                        cap_bits,
                        hidden_val,
                        intermediate_val,
                        gate_activation_val,
                        bias_gate_arg,
                        bias_up_arg,
                        bias_down_arg,
                    ],
                )?;
                self.assert_moe_dispatch_result(
                    builder,
                    result,
                    &format!(
                        "moe_dispatch_swiglu (--cpdt full): nsl_moe_dispatch_full_v4 refused its \
                         operands; each expert projection must hold {} elements \
                         ({num_experts} experts of {hidden_dim} x {intermediate_dim}, from the \
                         weights file) in the tokens' dtype, and top_k must be 1 or 2",
                        num_experts * hidden_dim * intermediate_dim
                    ),
                )?;
                return Ok(result);
            }

            // No silent fallback. SwiGLU is opt-in.
            return Err(crate::error::CodegenError::new(format!(
                "moe_dispatch_swiglu: v4 (SwiGLU) requires resolvable router + \
                 experts.gate + experts.up + experts.down entries in the WeightMap. \
                 None of the standard names resolved under the lookup prefix{}, or \
                 their shapes were inconsistent (router must be [hidden, num_experts]; \
                 each of experts.gate / experts.up must be [num_experts, hidden * \
                 intermediate]; experts.down must be [num_experts, intermediate * \
                 hidden]; all three projections must agree on intermediate). Pass \
                 --weights with a safetensors bundle containing <prefix>.router.weight \
                 AND <prefix>.experts.gate.weight AND <prefix>.experts.up.weight AND \
                 <prefix>.experts.down.weight (with `.weight` suffix optional). Raw HF \
                 Mixtral safetensors use per-expert experts.{{e}}.w1/w2/w3 — v2.6's \
                 packing primitive (auto-run at WeightMap::load since v2.7) rewrites \
                 them in place under the HF prefix; declare `@moe(weight_prefix=\"...\")` \
                 in source to point this lookup at that prefix. For biased v4 \
                 checkpoints, also include <prefix>.experts.{{gate,up,down}}.bias and \
                 call the 8-arg form of moe_dispatch_swiglu (v2.14).",
                lookup_key
                    .as_deref()
                    .map(|k| format!(" '{}'", k))
                    .unwrap_or_default(),
            )));
            }
        }

        // CPDT Part III v2.3 paper-faithful MoE FFN lowering:
        // `moe_dispatch_ffn(tokens, logits, experts_up, experts_down)` is
        // the opt-in 4-arg variant that emits `nsl_moe_dispatch_full_v3`.
        // It coexists with the 3-arg `moe_dispatch` (v1/v2 path) — users
        // opt into v3 by switching source intrinsics; existing v1/v2
        // callers are unaffected.
        //
        // Shape-derivation rules (mirror v1/v2 with the up/down split):
        //   - cpdt_mode == Full → require both router AND experts.up AND
        //     experts.down to resolve in the WeightMap under the matching
        //     MoeConfig key with consistent dims. None → hard CodegenError.
        //   - cpdt_mode != Full → if v3 dims resolve, emit v3; otherwise
        //     return an error (no silent v2 fallback from this site —
        //     callers using moe_dispatch_ffn explicitly want v3).
        //
        // Activation: hardcoded SiLU (activation_kind=1) for v2.3.
        // Per-decorator `@moe(activation="gelu" | "swiglu" | ...)` is a
        // v2.4 deferral — when added it threads through the existing
        // `extract_moe_decorator` path in moe.rs.
        if func_name == "moe_dispatch_ffn" {
            #[cfg(not(feature = "experimental-cpdt"))]
            {
                return Err(crate::error::CodegenError::new(
                    "moe_dispatch_ffn() requires `--features experimental-cpdt`",
                ));
            }
            #[cfg(feature = "experimental-cpdt")]
            {
            if args.len() != 4 && args.len() != 6 {
                return Err(crate::error::CodegenError::new(
                    "moe_dispatch_ffn() takes 4 arguments (tokens, router_logits, \
                     experts_up, experts_down) OR 6 arguments (..., experts_up_bias, \
                     experts_down_bias). The 6-arg form is required when the loaded \
                     weight bundle has FFN biases (GPT-2 / OPT convention); the 4-arg \
                     form is required when it does not (Llama-1+ / Mixtral).",
                ));
            }
            let tokens_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let logits_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let experts_up_val = self.compile_nested_expr(builder, state, args[2].value)?;
            let experts_down_val = self.compile_nested_expr(builder, state, args[3].value)?;
            // v2.12: 6-arg form compiles the bias expressions. The
            // 4-arg form leaves these as None and emits `iconst(0)` at
            // the call site below (preserves v2.5/v2.7 byte-identical
            // emission for bias-free MoE).
            let bias_vals: Option<(_, _)> = if args.len() == 6 {
                let bias_up_val = self.compile_nested_expr(builder, state, args[4].value)?;
                let bias_down_val = self.compile_nested_expr(builder, state, args[5].value)?;
                Some((bias_up_val, bias_down_val))
            } else {
                None
            };

            // CPDT Part III v2.19 — multi-model `@moe` composition.
            // The helper picks the call site's MoE config under the
            // current method's model. Multi-MoE-per-MODEL (≥2 `@moe`
            // decorators on one model) remains the documented v2.next
            // deferral and surfaces as `None` here, hitting the v3
            // hard-error path below.
            let config_with_key = crate::moe::resolve_decorator_config_for_call_site(
                self.current_method_model_name.as_deref(),
                &self.features.moe_configs,
            );
            let (cfg_key, num_experts, top_k, capacity_factor, activation, weight_prefix) =
                match &config_with_key {
                    Some((k, info)) => (
                        Some(k.clone()),
                        info.num_experts,
                        info.top_k,
                        info.capacity_factor,
                        info.activation,
                        info.weight_prefix.clone(),
                    ),
                    // No MoeConfig matched. Fall back to single-MoE defaults
                    // for the numeric fields and the default activation
                    // (SiLU). The error path below still fires loud when v3
                    // dims can't be derived.
                    None => (
                        None,
                        8,
                        2,
                        1.25f32,
                        crate::moe::MoeActivation::default(),
                        None,
                    ),
                };

            let num_experts_val = builder
                .ins()
                .iconst(cranelift_codegen::ir::types::I64, num_experts as i64);
            let top_k_val = builder
                .ins()
                .iconst(cranelift_codegen::ir::types::I64, top_k as i64);
            let cap_bits = builder.ins().iconst(
                cranelift_codegen::ir::types::I64,
                capacity_factor.to_bits() as i64,
            );

            // CPDT Part III v2.7 — `@moe(weight_prefix="…")` overrides
            // the moe_configs key for WeightMap lookups (same pattern as
            // the v4 arm above). Lets a user point the v3 lowering at
            // an HF-style prefix that contains `.` (NSL field names
            // can't).
            let lookup_key = weight_prefix.as_ref().or(cfg_key.as_ref()).cloned();
            let v3_dims = if let (Some(key), Some(weight_map)) =
                (lookup_key.as_ref(), self.features.weight_map.as_ref())
            {
                crate::moe::derive_v3_dims(weight_map, key, num_experts)
            } else {
                None
            };

            // CPDT Part III v2.12 fix F2 (HIGH adversarial review): if
            // bias entries are present but the weight dims fail to
            // resolve (e.g., the user shipped a malformed bundle with
            // biases but missing weights), surface a bias-aware error
            // BEFORE falling through to the generic v3-dims-not-
            // resolvable diagnostic. Otherwise the user sees only
            // "missing experts.up.weight" and never realizes their
            // bundle also has orphaned bias entries that would have
            // activated with the right weight pack.
            if v3_dims.is_none()
                && let (Some(key), Some(weight_map)) =
                    (lookup_key.as_ref(), self.features.weight_map.as_ref())
                && crate::moe::any_v3_bias_entry_present(weight_map, key)
            {
                return Err(crate::error::CodegenError::new(format!(
                    "moe_dispatch_ffn: WeightMap under '{key}' contains v3 bias \
                             entries (`experts.up.bias` and/or `experts.down.bias`) BUT \
                             the v3 weight dimensions could not be resolved (missing or \
                             mis-shaped `experts.up.weight` / `experts.down.weight`). \
                             This is an orphaned-bias bundle: the biases would never \
                             activate because their parent projections are absent. Fix \
                             the bundle by adding the missing weight tensors (and \
                             re-running any auto-pack step), or remove the orphaned \
                             biases."
                )));
            }

            if let Some((hidden_dim, intermediate_dim)) = v3_dims {
                let block = num_experts * hidden_dim * intermediate_dim;
                self.refuse_bad_moe_weight_operands(
                    "moe_dispatch_ffn",
                    &[
                        (args[2].value, "third (experts_up)", block),
                        (args[3].value, "fourth (experts_down)", block),
                    ],
                )?;
                // CPDT Part III v2.12 source-activation gate. When the
                // WeightMap has v3 biases, the source MUST use the 6-arg
                // form so the bias pointers reach the FFI; the 4-arg
                // form would silently drop them. Partial / mis-shaped
                // biases also refuse here so the diagnostic lands at
                // codegen with the actionable element counts.
                let weight_map_has_biases = if let (Some(key), Some(weight_map)) =
                    (lookup_key.as_ref(), self.features.weight_map.as_ref())
                {
                    match crate::moe::detect_v3_biases(
                        weight_map,
                        key,
                        num_experts,
                        hidden_dim,
                        intermediate_dim,
                    ) {
                        Ok(opt) => opt.is_some(),
                        Err(msg) => {
                            return Err(crate::error::CodegenError::new(format!(
                                "moe_dispatch_ffn: {msg}"
                            )));
                        }
                    }
                } else {
                    false
                };
                if weight_map_has_biases && bias_vals.is_none() {
                    return Err(crate::error::CodegenError::new(format!(
                        "moe_dispatch_ffn: WeightMap under '{}' has v3 FFN biases \
                         (`experts.up.bias` + `experts.down.bias`), but the call site \
                         uses the 4-arg form (no bias). To activate the loaded biases, \
                         add the bias model fields and call the 6-arg form: \
                         `moe_dispatch_ffn(tokens, logits, experts_up, experts_down, \
                         experts_up_bias, experts_down_bias)`. Or, to drop the loaded \
                         biases, remove them from the weight bundle.",
                        lookup_key.as_deref().unwrap_or("?")
                    )));
                }
                let hidden_val = builder.ins().iconst(
                    cranelift_codegen::ir::types::I64,
                    hidden_dim as i64,
                );
                let intermediate_val = builder.ins().iconst(
                    cranelift_codegen::ir::types::I64,
                    intermediate_dim as i64,
                );
                // CPDT Part III v2.4: activation_kind sourced from
                // MoeInfo.activation (the @moe(activation="…") kwarg
                // or the SiLU default). The enum's `repr(i64)` matches
                // the runtime FFI's literal switch on 0/1/2/3 — pinned
                // by `moe_activation_repr_matches_ffi_contract` in
                // moe.rs tests.
                let activation_kind_val = builder
                    .ins()
                    .iconst(cranelift_codegen::ir::types::I64, activation as i64);
                // CPDT Part III v2.12 — bias args. The runtime FFI's
                // experts_up_bias_ptr + experts_down_bias_ptr (null=0
                // means no bias). The 4-arg `moe_dispatch_ffn` form
                // emits `iconst(0)` here so v2.5/v2.7 v3 emission stays
                // byte-identical for bias-free MoE. The 6-arg form
                // threads the compiled bias expressions through the
                // FFI; v2.11's upfront-dtype + device-CPU + len gates
                // validate them at runtime entry.
                let (bias_up_arg, bias_down_arg) = match bias_vals {
                    Some((u, d)) => (u, d),
                    None => {
                        // v2.12 fix F1 (HIGH adversarial review): emit
                        // two separate `iconst(0)` Values rather than
                        // aliasing one Value into two call-arg slots.
                        // Cranelift's IR technically permits a Value to
                        // be reused across arg positions, but the
                        // verifier in debug builds has flagged this
                        // pattern in past Cranelift versions. Two
                        // iconsts cost zero (constant-folded by the
                        // backend) and eliminate the brittleness.
                        let zero_up = builder
                            .ins()
                            .iconst(cranelift_codegen::ir::types::I64, 0_i64);
                        let zero_down = builder
                            .ins()
                            .iconst(cranelift_codegen::ir::types::I64, 0_i64);
                        (zero_up, zero_down)
                    }
                };
                let result = self.compile_call_by_name(
                    builder,
                    "nsl_moe_dispatch_full_v3",
                    &[
                        tokens_val,
                        logits_val,
                        experts_up_val,
                        experts_down_val,
                        num_experts_val,
                        top_k_val,
                        cap_bits,
                        hidden_val,
                        intermediate_val,
                        activation_kind_val,
                        bias_up_arg,
                        bias_down_arg,
                    ],
                )?;
                self.assert_moe_dispatch_result(
                    builder,
                    result,
                    &format!(
                        "moe_dispatch_ffn (--cpdt full): nsl_moe_dispatch_full_v3 refused its \
                         operands; each expert projection must hold {} elements \
                         ({num_experts} experts of {hidden_dim} x {intermediate_dim}, from the \
                         weights file) in the tokens' dtype, and top_k must be 1 or 2",
                        num_experts * hidden_dim * intermediate_dim
                    ),
                )?;
                return Ok(result);
            }

            // No silent fallback from moe_dispatch_ffn. Users that call
            // this intrinsic explicitly want v3; if v3 dims can't
            // resolve, the build fails loudly. This is stricter than
            // moe_dispatch's v1-fallback for non-CPDT — that fallback
            // exists for source-API backward compat, which isn't a
            // concern here (moe_dispatch_ffn is a new entry point).
            return Err(crate::error::CodegenError::new(format!(
                "moe_dispatch_ffn: v3 (paper-faithful FFN) requires resolvable router + \
                 experts.up + experts.down entries in the WeightMap. None of the standard \
                 names resolved under the lookup prefix{}, or their shapes were inconsistent \
                 (router must be [hidden, num_experts]; experts.up must be [num_experts, \
                 hidden * intermediate]; experts.down must be [num_experts, intermediate * \
                 hidden]; up- and down-derived intermediate dims must agree). Pass --weights \
                 with a safetensors bundle that contains <prefix>.router.weight AND \
                 <prefix>.experts.up.weight AND <prefix>.experts.down.weight (with `.weight` \
                 suffix optional). Declare `@moe(weight_prefix=\"...\")` in source to point \
                 this lookup at a non-NSL-identifier prefix (e.g., an HF Mixtral path \
                 segment with dots). For GPT-2 / OPT FFN-bias checkpoints, also include \
                 <prefix>.experts.up.bias + <prefix>.experts.down.bias and call the 6-arg \
                 form of moe_dispatch_ffn (v2.12).",
                lookup_key
                    .as_deref()
                    .map(|k| format!(" '{}'", k))
                    .unwrap_or_default(),
            )));
            }
        }

        // M32: MoE dispatch intrinsic
        //
        // CPDT Part III v1 production-forward (M32 gap closure): when an
        // expert WeightMap entry is resolvable AND its shape implies a
        // well-formed `(hidden_dim, intermediate_dim)` split, emit
        // `nsl_moe_dispatch_full_v2` against the real expert weight tensor
        // (replaces the M32 identity skeleton `nsl_moe_dispatch_full` in
        // nsl-runtime/src/moe/ffi.rs; that v1 gather is gating-weighted, so
        // top_k=2 combines instead of double-counting). Otherwise fall
        // through to the v1 identity emission — silent-fallback to be
        // hard-erred in S4.
        if func_name == "moe_dispatch" {
            #[cfg(not(feature = "experimental-cpdt"))]
            {
                return Err(crate::error::CodegenError::new(
                    "moe_dispatch() requires `--features experimental-cpdt`",
                ));
            }
            #[cfg(feature = "experimental-cpdt")]
            {
            if args.len() != 3 {
                return Err(crate::error::CodegenError::new(
                    "moe_dispatch() takes 3 arguments (tokens, router_logits, experts)",
                ));
            }
            let tokens_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let logits_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let experts_val = self.compile_nested_expr(builder, state, args[2].value)?;

            // CPDT Part III v2.19 — multi-model `@moe` composition.
            // The helper picks the call site's MoE config under the
            // current method's model (`self.current_method_model_name`),
            // filtered by `"{model}."` prefix to scope the WeightMap
            // lookup identically to `cpdt_expert_prune::prune_moe_weights_in_map`.
            //
            // Multi-MoE-per-MODEL (≥2 `@moe` decorators on different
            // fields of ONE model) remains the documented v2.next
            // deferral: the helper returns `None`, the v2 fallback
            // below kicks in with default `num_experts=8`/`top_k=2`,
            // and `cfg_key=None`. Subsequent behaviour depends on
            // `cpdt_mode`: under `CpdtMode::Full` the v2-dims gate
            // below raises a hard codegen error; outside CPDT Full
            // the v1 fallback (`nsl_moe_dispatch_full`) emits the
            // M32 identity skeleton without diagnostic. Both
            // sub-cases match pre-v2.19 behaviour for the deferral.
            let config_with_key = crate::moe::resolve_decorator_config_for_call_site(
                self.current_method_model_name.as_deref(),
                &self.features.moe_configs,
            );
            let (cfg_key, num_experts, top_k, capacity_factor) = match &config_with_key {
                Some((k, info)) => {
                    (Some(k.clone()), info.num_experts, info.top_k, info.capacity_factor)
                }
                None => (None, 8, 2, 1.25f32), // defaults
            };

            let num_experts_val = builder
                .ins()
                .iconst(cranelift_codegen::ir::types::I64, num_experts as i64);
            let top_k_val = builder
                .ins()
                .iconst(cranelift_codegen::ir::types::I64, top_k as i64);
            let cap_bits = builder.ins().iconst(
                cranelift_codegen::ir::types::I64,
                capacity_factor.to_bits() as i64,
            );

            // CPDT Part III v1: derive (hidden_dim, intermediate_dim) from
            // the WeightMap router/experts shapes via the shared helper
            // `crate::moe::derive_v2_dims`. None → silent v1 fallback (S4
            // promotes that path to a hard compile error for cpdt_mode=Full).
            let v2_dims = if let (Some(key), Some(weight_map)) =
                (cfg_key.as_ref(), self.features.weight_map.as_ref())
            {
                crate::moe::derive_v2_dims(weight_map, key, num_experts)
            } else {
                None
            };

            if let Some((hidden_dim, intermediate_dim)) = v2_dims {
                self.refuse_bad_moe_weight_operands(
                    "moe_dispatch",
                    &[(args[2].value, "third (experts)", num_experts * hidden_dim * intermediate_dim)],
                )?;
                let hidden_val = builder.ins().iconst(
                    cranelift_codegen::ir::types::I64,
                    hidden_dim as i64,
                );
                let intermediate_val = builder.ins().iconst(
                    cranelift_codegen::ir::types::I64,
                    intermediate_dim as i64,
                );
                let result = self.compile_call_by_name(
                    builder,
                    "nsl_moe_dispatch_full_v2",
                    &[
                        tokens_val,
                        logits_val,
                        experts_val,
                        num_experts_val,
                        top_k_val,
                        cap_bits,
                        hidden_val,
                        intermediate_val,
                    ],
                )?;
                self.assert_moe_dispatch_result(
                    builder,
                    result,
                    &format!(
                        "moe_dispatch (--cpdt full): nsl_moe_dispatch_full_v2 refused its operands; \
                         the experts tensor must hold {} elements ({num_experts} experts of \
                         {hidden_dim} x {intermediate_dim}, from the weights file) in the tokens' \
                         dtype, and top_k must be 1 or 2",
                        num_experts * hidden_dim * intermediate_dim
                    ),
                )?;
                return Ok(result);
            }

            // CPDT Part III v1 (S4) — no silent v1 fallback when CPDT is
            // active. When `cpdt_mode == Full` AND v2 emission failed, raise
            // a hard compile error so the running program does not silently
            // route through the M32 identity skeleton (which would mask a
            // broken WeightMap / mismatched router/experts shapes).
            // Non-CPDT consumers still get v1 (the M32 fallback) since they
            // have no expectation of the production-forward path.
            if matches!(self.cpdt_mode, crate::cpdt::CpdtMode::Full) {
                return Err(crate::error::CodegenError::new(format!(
                    "moe_dispatch: CPDT Full mode requires resolvable router + experts \
                     entries in the WeightMap. None of the standard names resolved under \
                     the MoeConfig key{}, or their shapes were inconsistent (router must be \
                     [hidden, num_experts]; experts must be [num_experts, hidden * \
                     intermediate]). Pass --weights with a safetensors bundle that \
                     contains <key>.router.weight (or gate.weight / router / gate) AND \
                     <key>.experts.weight (or experts).",
                    cfg_key
                        .as_deref()
                        .map(|k| format!(" '{}'", k))
                        .unwrap_or_default(),
                )));
            }

            // Non-CPDT fallback: emit v1 (M32 identity skeleton). Kept for
            // backward compatibility with consumers that don't supply a
            // WeightMap and don't activate CPDT.
            let result = self.compile_call_by_name(
                builder,
                "nsl_moe_dispatch_full",
                &[tokens_val, logits_val, num_experts_val, top_k_val, cap_bits],
            )?;

            return Ok(result);
            }
        }

        // M33: Speculative decode step intrinsic
        if func_name == "speculative_decode" {
            #[cfg(not(feature = "experimental-cfie"))]
            {
                return Err(crate::error::CodegenError::new(
                    "speculative_decode() requires `--features experimental-cfie`",
                ));
            }
            #[cfg(feature = "experimental-cfie")]
            {
            if args.len() != 4 {
                return Err(crate::error::CodegenError::new(
                    "speculative_decode() takes 4 arguments (draft_tokens, draft_logits, verifier_logits, vocab_size)",
                ));
            }
            let draft_tokens = self.compile_nested_expr(builder, state, args[0].value)?;
            let draft_logits = self.compile_nested_expr(builder, state, args[1].value)?;
            let verifier_logits = self.compile_nested_expr(builder, state, args[2].value)?;
            let vocab_size = self.compile_nested_expr(builder, state, args[3].value)?;

            // CPDT Part III v2.20 — multi-model `@speculative`
            // composition. Pre-v2.20 used the same broken
            // `current_function_name.split("__").next()` pattern as the
            // MoE sites (fixed in v2.19): `current_function_name` is
            // None for model methods, so the lookup always returned
            // None and `speculative_decode` silently fell through to
            // hard-coded defaults (`temperature=0.0`, `num_tokens=5`,
            // `method=Draft`, `tree_width=4`) regardless of user
            // `@speculative(...)` values — making the decorator a no-op
            // inside any model method body.
            let config = crate::moe::resolve_decorator_config_for_call_site(
                self.current_method_model_name.as_deref(),
                &self.features.speculative_configs,
            )
            .map(|(_, info)| info);

            let (temperature, num_tokens, method_id, tree_width) = match &config {
                Some(info) => (
                    info.temperature,
                    info.num_tokens as i64,
                    match info.method {
                        crate::speculative::SpeculativeMethod::Draft => 0i64,
                        crate::speculative::SpeculativeMethod::Medusa => 1,
                        crate::speculative::SpeculativeMethod::Eagle2 => 2,
                        crate::speculative::SpeculativeMethod::Lookahead => 3,
                    },
                    info.tree_width as i64,
                ),
                None => (0.0f32, 5i64, 0i64, 4i64), // defaults
            };

            // Get num_draft_tokens from draft_tokens tensor length
            let draft_len = builder.ins().load(
                cranelift_codegen::ir::types::I64,
                cranelift_codegen::ir::MemFlagsData::trusted(),
                draft_tokens,
                cranelift_codegen::ir::immediates::Offset32::new(40), // NslTensor.len offset (magic:0 + pad:4 + data:8 + shape:16 + strides:24 + ndim:32 → len:40)
            );
            let temp_bits = builder.ins().iconst(
                cranelift_codegen::ir::types::I64,
                temperature.to_bits() as i64,
            );
            let num_tokens_val = builder
                .ins()
                .iconst(cranelift_codegen::ir::types::I64, num_tokens);
            let method_val = builder
                .ins()
                .iconst(cranelift_codegen::ir::types::I64, method_id);
            let tree_width_val = builder
                .ins()
                .iconst(cranelift_codegen::ir::types::I64, tree_width);

            let result = self.compile_call_by_name(
                builder,
                "nsl_speculative_decode_step",
                &[
                    draft_tokens,
                    draft_logits,
                    verifier_logits,
                    draft_len,
                    vocab_size,
                    temp_bits,
                    num_tokens_val,
                    method_val,
                    tree_width_val,
                ],
            )?;
            return Ok(result);
            }
        }

        // M19: Sampling intrinsics

        // manual_seed(seed)
        if func_name == "manual_seed" && !self.registry.functions.contains_key(&func_name) {
            let seed_val = self.compile_nested_expr(builder, state, args[0].value)?;
            return self.compile_call_by_name(builder, "nsl_manual_seed", &[seed_val]);
        }

        // topk(tensor, k, dim=-1)
        if func_name == "topk" && !self.registry.functions.contains_key(&func_name) {
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let k_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let dim_val = if args.len() > 2 {
                self.compile_nested_expr(builder, state, args[2].value)?
            } else {
                builder.ins().iconst(cl_types::I64, -1_i64)
            };
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_topk",
                &[tensor_val, k_val, dim_val],
            );
        }

        // multinomial(tensor, num_samples)
        if func_name == "multinomial" && !self.registry.functions.contains_key(&func_name) {
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let n_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_multinomial",
                &[tensor_val, n_val],
            );
        }

        // CFIE Cycle 11: generate(target_model, prompt_tokens, params).
        //
        // In a CFIE-active serve context (`self.cfie_serve_gen` is set by
        // the serve-init emission after `nsl_cfie_engine_finalize`), this
        // drives the GPU-proven decode loop:
        //   out_ptr = nsl_alloc(max_new_tokens * 8)   // host i64 buffer
        //   rc = nsl_cfie_generate(prompt_ptr, prompt_len, max_new_tokens,
        //                          eos_token_id, rng_seed, out_ptr, out_cap)
        //   return rc                                 // tokens generated
        //
        // `target_model` is accepted for source compatibility with the
        // paper's `generate(model, ...)` syntax, but the SERVED model is
        // the one bound at serve init from `--weights` / the `weights:`
        // key (there is no runtime model VALUE to resolve — model defs
        // are compile-time metadata).  Likewise the sampling params
        // (temperature/top_k/top_p) are already baked into the fused
        // sample kernel at plan time; `generate()`'s `params` arg is not
        // re-plumbed in v1 (documented).
        //
        // `prompt_tokens` (the endpoint's first param) was bound at serve
        // init to the prompt HOST i64 ARRAY pointer — Cycle 12: the
        // runtime-tokenizer-encoded buffer when tokenizer + prompt are
        // configured (with a runtime select falling back to the baked
        // ids), else the baked array — so we pass its value straight
        // through as `prompt_ptr`.  The runtime ABI is a host i64 array,
        // NOT an f64 tokenizer tensor.
        //
        // generate() returns the generated token COUNT (i64) — type
        // stability with Cycle 11.  Cycle 12 adds the TEXT tail: when a
        // tokenizer is configured, the emission below ALSO decodes the
        // out-buffer (nsl_cfie_tokens_to_tensor -> nsl_tokenizer_decode)
        // and prints the text to stdout.  The tail lives HERE (not in the
        // endpoint epilogue) because `out_ptr`/`rc` are locals of this
        // emission — the epilogue would need them re-plumbed through
        // FuncState for zero benefit (documented decision).
        if func_name == "generate" {
            #[cfg(not(feature = "experimental-cfie"))]
            {
                return Err(CodegenError::new(
                    "generate() requires `--features experimental-cfie`",
                ));
            }
            #[cfg(feature = "experimental-cfie")]
            {
            let Some(serve_gen) = self.bus.cfie_serve_gen() else {
                // OUTSIDE a CFIE serve context there is no bound model to
                // drive.  Refuse cleanly: the request queue it once fell
                // back to had no engine behind it.
                return Err(CodegenError::new(
                    "generate() is only supported inside a CFIE-active serve \
                     block (its model is bound at serve init from --weights / \
                     the serve `weights:` key). Add CFIE serve config (e.g. \
                     `kv_layout: \"static\"`).",
                ));
            };
            if let Some(why) = serve_gen.refusal.as_deref() {
                // The serve block is CFIE-active but this build has no
                // decode path.  The runtime would refuse every call, so
                // refuse here, with the reason.
                return Err(CodegenError::new(format!(
                    "generate() cannot run in this serve block: {why}. (The runtime decode \
                     loop needs both kernels; this used to build a binary whose generate() \
                     always refused.)"
                )));
            }
            if args.len() < 2 {
                return Err(CodegenError::new(
                    "generate() requires at least 2 arguments (target_model, prompt)",
                ));
            }
            let max_new_tokens = serve_gen.max_new_tokens;
            let eos_token_id = serve_gen.eos_token_id;
            let rng_seed = serve_gen.rng_seed;
            let prompt_len = serve_gen.prompt_len;
            // Cycle 12 wiring (Values are Copy; snapshot before the
            // mutable-borrow compiles below).
            let prompt_len_val = serve_gen.prompt_len_val;
            let tok_handle = serve_gen.tok_handle;
            // Cycle 13 (G15): Some(k) when a speculative draft model is
            // compiled into this binary — generate() then drives the
            // speculative decode loop instead of the plain one.
            let speculative_k = serve_gen.speculative_k;

            // target_model (arg 0) is accepted for source compatibility;
            // compile it so any side effects hold, but the value is unused
            // (the served model is the serve-init-bound one).
            let _model_val = self.compile_nested_expr(builder, state, args[0].value)?;
            // prompt (arg 1) resolves to the baked prompt host i64 array
            // pointer bound at serve init.
            let prompt_ptr = self.compile_nested_expr(builder, state, args[1].value)?;

            // Allocate the output host i64 buffer (capacity = max_new_tokens).
            let out_cap = builder.ins().iconst(cl_types::I64, max_new_tokens);
            let alloc_bytes = builder.ins().iconst(cl_types::I64, max_new_tokens * 8);
            let out_ptr = self.compile_call_by_name(builder, "nsl_alloc", &[alloc_bytes])?;

            // Cycle 12: the prompt length is the serve-init-selected
            // runtime value (tokenizer-encoded count with baked fallback)
            // when present, else the baked compile-time constant.
            let v_prompt_len = prompt_len_val
                .unwrap_or_else(|| builder.ins().iconst(cl_types::I64, prompt_len));
            let v_max_new = builder.ins().iconst(cl_types::I64, max_new_tokens);
            let v_eos = builder.ins().iconst(cl_types::I64, eos_token_id);
            // The configured seed (`sampling: seed:`, default 0).  The
            // runtime keys the request's draws by this, the request's
            // index in the process and each token's position, so neither
            // two tokens nor two generate() calls share a draw.
            let v_seed = builder.ins().iconst(cl_types::I64, rng_seed);

            // With a compiled-in draft model, generate() drives
            // nsl_cfie_speculative_generate (the draft proposes K tokens
            // per round and the target's own sampler confirms or
            // corrects them), k_tokens from the speculative config.
            // Without a draft the plain driver is emitted.
            let rc = if let Some(k) = speculative_k {
                let v_k = builder.ins().iconst(cl_types::I64, k);
                self.compile_call_by_name(
                    builder,
                    "nsl_cfie_speculative_generate",
                    &[
                        prompt_ptr,
                        v_prompt_len,
                        v_max_new,
                        v_eos,
                        v_seed,
                        v_k,
                        out_ptr,
                        out_cap,
                    ],
                )?
            } else {
                self.compile_call_by_name(
                    builder,
                    "nsl_cfie_generate",
                    &[
                        prompt_ptr,
                        v_prompt_len,
                        v_max_new,
                        v_eos,
                        v_seed,
                        out_ptr,
                        out_cap,
                    ],
                )?
            };

            // Cycle 12 decode-and-print tail, emitted only when a
            // tokenizer was loaded at serve init:
            //   count = min(rc, out_cap)   // rc > cap means truncation;
            //                              // rc < 0 (failure) flows into
            //                              // tokens_to_tensor's count<=0
            //                              // refusal -> tensor 0 -> skip
            //   t = nsl_cfie_tokens_to_tensor(out_ptr, count)
            //   if t != 0:
            //       text = nsl_tokenizer_decode(tok, t); print; free both
            // The branch is REQUIRED (not a select): decoding a null
            // tensor would crash, and on a generate refusal the honest
            // outcome is "no text printed" (the runtime already put the
            // refusal on stderr).  Block plumbing mirrors the null-guard
            // precedent in expr/access.rs (state.current_block sync).
            if let Some(tok) = tok_handle {
                let rc_over_cap =
                    builder.ins().icmp(IntCC::SignedGreaterThan, rc, out_cap);
                let count = builder.ins().select(rc_over_cap, out_cap, rc);
                let out_tensor = self.compile_call_by_name(
                    builder,
                    "nsl_cfie_tokens_to_tensor",
                    &[out_ptr, count],
                )?;
                let decode_blk = builder.create_block();
                let merge_blk = builder.create_block();
                let t_is_null = builder.ins().icmp_imm_s(IntCC::Equal, out_tensor, 0);
                builder.ins().brif(t_is_null, merge_blk, &[], decode_blk, &[]);

                builder.switch_to_block(decode_blk);
                builder.seal_block(decode_blk);
                state.current_block = Some(decode_blk);
                let text = self.compile_call_by_name(
                    builder,
                    "nsl_tokenizer_decode",
                    &[tok, out_tensor],
                )?;
                self.compile_call_by_name(builder, "nsl_print_str", &[text])?;
                // Free the decode string + the bridge tensor on the only
                // path that created text; the tensor is also freed here
                // (the null branch never allocated one).
                self.compile_call_by_name(builder, "nsl_string_free", &[text])?;
                self.compile_call_by_name(builder, "nsl_tensor_free", &[out_tensor])?;
                builder.ins().jump(merge_blk, &[]);

                builder.switch_to_block(merge_blk);
                builder.seal_block(merge_blk);
                state.current_block = Some(merge_blk);
            }
            // The token buffer is this call's alone: the drivers write into
            // it during the call and `nsl_cfie_tokens_to_tensor` copies out
            // of it. It used to be left allocated, one buffer per call.
            self.compile_call_by_name(builder, "nsl_free", &[out_ptr])?;
            return Ok(rc);
            }
        }

        // argmax(tensor, dim=-1)
        if func_name == "argmax" && !self.registry.functions.contains_key(&func_name) {
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let dim_val = if args.len() > 1 {
                self.compile_nested_expr(builder, state, args[1].value)?
            } else {
                builder.ins().iconst(cl_types::I64, -1_i64)
            };
            return self.compile_call_by_name(builder, "nsl_tensor_argmax", &[tensor_val, dim_val]);
        }

        // cumsum(tensor, dim)
        if func_name == "cumsum" && !self.registry.functions.contains_key(&func_name) {
            // Arity-check instead of indexing: a module-level `let cumsum =
            // <lambda>` is checker-visible inside a fn body but not in this
            // FuncState's bindings, so the call lands here — args[1] then
            // panicked the compiler (review LOW on 44c011c1). Refusing is
            // still a checker/codegen visibility gap, but a diagnosed one.
            if args.len() < 2 {
                return Err(CodegenError::new(
                    "cumsum() takes 2 arguments (tensor, dim); if you meant a \
                     module-level binding named `cumsum`, it is not reachable \
                     from inside a function body",
                ));
            }
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let dim_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(builder, "nsl_tensor_cumsum", &[tensor_val, dim_val]);
        }

        // lt_scalar(tensor, scalar)
        if func_name == "lt_scalar" && !self.registry.functions.contains_key(&func_name) {
            let tensor_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let scalar_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_tensor_lt_scalar",
                &[tensor_val, scalar_val],
            );
        }

        // M19: Data source intrinsics

        // load_jsonl("path", "field")
        if func_name == "load_jsonl" {
            let path_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let path_len = if let ExprKind::StringLiteral(s) = *self.arena.expr_kind(args[0].value) {
                builder.ins().iconst(cl_types::I64, self.arena.str(s).len() as i64)
            } else {
                self.compile_call_by_name(builder, "nsl_str_len", &[path_val])?
            };
            let field_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let field_len = if let ExprKind::StringLiteral(s) = *self.arena.expr_kind(args[1].value) {
                builder.ins().iconst(cl_types::I64, self.arena.str(s).len() as i64)
            } else {
                self.compile_call_by_name(builder, "nsl_str_len", &[field_val])?
            };
            return self.compile_call_by_name(
                builder,
                "nsl_load_jsonl",
                &[path_val, path_len, field_val, field_len],
            );
        }

        // load_csv("path", col_idx, has_header=1)
        if func_name == "load_csv" {
            let path_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let path_len = if let ExprKind::StringLiteral(s) = *self.arena.expr_kind(args[0].value) {
                builder.ins().iconst(cl_types::I64, self.arena.str(s).len() as i64)
            } else {
                self.compile_call_by_name(builder, "nsl_str_len", &[path_val])?
            };
            let col_val = self.compile_nested_expr(builder, state, args[1].value)?;
            let header_val = if args.len() > 2 {
                self.compile_nested_expr(builder, state, args[2].value)?
            } else {
                builder.ins().iconst(cl_types::I64, 1)
            };
            return self.compile_call_by_name(
                builder,
                "nsl_load_csv",
                &[path_val, path_len, col_val, header_val],
            );
        }

        // load_csv_tensor("path", has_header=) -> f32 [rows, cols]
        if func_name == "load_csv_tensor" {
            return self.compile_load_csv_tensor(builder, state, args);
        }

        // load_mmap("path", dtype)
        if func_name == "load_mmap" {
            let path_val = self.compile_nested_expr(builder, state, args[0].value)?;
            let path_len = if let ExprKind::StringLiteral(s) = *self.arena.expr_kind(args[0].value) {
                builder.ins().iconst(cl_types::I64, self.arena.str(s).len() as i64)
            } else {
                self.compile_call_by_name(builder, "nsl_str_len", &[path_val])?
            };
            let dtype_val = self.compile_nested_expr(builder, state, args[1].value)?;
            return self.compile_call_by_name(
                builder,
                "nsl_load_mmap",
                &[path_val, path_len, dtype_val],
            );
        }

        // A new loader is a handle, not the list its type says: it may only
        // stand where `compile_loader_handle` allows one. Taking the flag also
        // keeps it from covering the constructor's arguments.
        if (func_name == "DataLoader" || func_name == "TensorLoader")
            && !std::mem::take(&mut state.flags.loader_handle_ok)
        {
            return Err(CodegenError::new(format!(
                "a data loader cannot be stored in a value; bind it with \
                 `let loader = {func_name}(...)` and iterate it with `for batch in loader:`"
            )));
        }

        // TensorLoader(x, y, batch_size=, shuffle=, drop_last=, seed=)
        if func_name == "TensorLoader" {
            return self.compile_tensor_loader(builder, state, args);
        }

        // M19: DataLoader intrinsic

        // DataLoader(data, batch_size=32, seq_len=128, ...)
        if func_name == "DataLoader" {
            if state.flags.conditional_depth > 0
                || state.flags.in_dataloader_batch_scope
                || !state.loop_stack.is_empty()
            {
                return Err(CodegenError::new(
                    "DataLoader creation is only supported in straight-line function scope; move it out of conditionals, loops and train callbacks",
                ));
            }
            let data_expr = args[0].value;
            let data_ty = self.node_type(self.arena.expr_id(data_expr)).clone();
            if !data_ty.is_tensor() && !data_ty.is_indeterminate() {
                return Err(CodegenError::new(format!(
                    "DataLoader(): data must be a tensor, got {}",
                    nsl_semantic::types::display_type(&data_ty)
                )));
            }

            let data_val = self.compile_expr(builder, state, data_expr)?;
            let mut labels_arg: Option<ExprId> = None;

            // Build JSON config from keyword args at compile time
            let mut config = serde_json::Map::new();
            for arg in args.iter().skip(1) {
                if let Some(name_sym) = arg.name {
                    let key = self.resolve_sym(name_sym).to_string();
                    if key == "labels" {
                        if labels_arg.is_some() {
                            return Err(CodegenError::new(
                                "DataLoader(): labels provided more than once",
                            ));
                        }
                        labels_arg = Some(arg.value);
                        continue;
                    }
                    // The key set is CLOSED and each key has one literal
                    // type. The runtime reads the config with
                    // `as_u64()`/`as_bool()` and a default, so before this
                    // check a misspelt key or a literal of the wrong type
                    // was not an error — it was the default: `seq_len =
                    // 2048.0` trained at seq_len 128, `shuffle = 1` did not
                    // shuffle, `seqlen = 2048` was ignored.
                    const INT_KEYS: [&str; 7] = [
                        "batch_size", "seq_len", "num_workers", "prefetch",
                        "pack_separator", "world_size", "seed",
                    ];
                    const BOOL_KEYS: [&str; 6] = [
                        "shuffle", "drop_last", "packing", "pin_memory",
                        "emit_attention_mask", "shard_by_rank",
                    ];
                    if config.contains_key(&key) {
                        return Err(CodegenError::new(format!(
                            "DataLoader(): keyword argument '{key}' given more than once"
                        )));
                    }
                    let wants_int = INT_KEYS.contains(&key.as_str());
                    let wants_bool = BOOL_KEYS.contains(&key.as_str());
                    if !wants_int && !wants_bool {
                        return Err(CodegenError::new(format!(
                            "DataLoader(): unknown keyword argument '{key}' (known: labels, {}, {})",
                            INT_KEYS.join(", "),
                            BOOL_KEYS.join(", ")
                        )));
                    }
                    let folded = self.folded_constant(arg.value);
                    let arg_kind = self.arena.expr_kind(arg.value);
                    match folded.as_ref().unwrap_or(arg_kind) {
                        ExprKind::IntLiteral(v) if wants_int => {
                            if *v < 0 {
                                return Err(CodegenError::new(format!(
                                    "DataLoader(): '{key}' must not be negative, got {v}"
                                )));
                            }
                            config.insert(
                                key,
                                serde_json::Value::Number(serde_json::Number::from(*v)),
                            );
                        }
                        ExprKind::BoolLiteral(v) if wants_bool => {
                            config.insert(key, serde_json::Value::Bool(*v));
                        }
                        ExprKind::IntLiteral(_)
                        | ExprKind::BoolLiteral(_)
                        | ExprKind::FloatLiteral(_) => {
                            return Err(CodegenError::new(format!(
                                "DataLoader(): keyword argument '{key}' takes {} literal",
                                if wants_int { "an integer" } else { "a `true`/`false`" }
                            )));
                        }
                        _ => {
                            return Err(CodegenError::new(format!(
                                "DataLoader(): keyword argument '{}' must be a compile-time constant", key
                            )));
                        }
                    }
                } else if labels_arg.is_none() {
                    labels_arg = Some(arg.value);
                } else {
                    return Err(CodegenError::new(
                        "DataLoader(): only one optional labels tensor is allowed after data",
                    ));
                }
            }

            // Packing needs to be told which token ends a document. The
            // runtime's default was 0, and id 0 is an ordinary token: in the
            // shipped tokenizers it is "!". A packed loader built without
            // `pack_separator` therefore cut attention, reset positions and
            // dropped the next-token target after every "!" in the corpus,
            // with nothing printed.
            let packing_on = config.get("packing").and_then(|v| v.as_bool()) == Some(true);
            if packing_on && !config.contains_key("pack_separator") {
                return Err(CodegenError::new(
                    "DataLoader(): `packing = true` needs `pack_separator = <token id>`, \
                     the id of the token that ends a document (for example the \
                     tokenizer's <|endoftext|>). There is no default: id 0 is an \
                     ordinary token in most vocabularies, and packing on it splits \
                     documents at every occurrence",
                ));
            }
            // Segment-masked CSHA kernels (a `dataset` block with
            // `packing = true` on a `@flash_attention` model) cannot read
            // what a packing loader produces; see the message. Kernel
            // synthesis runs before any statement is lowered, so the
            // answer is known here.
            if packing_on && self.module_has_segment_masked_csha_kernels() {
                return Err(CodegenError::new(format!(
                    "DataLoader(): {}",
                    crate::stmt::PACKED_BATCH_TO_MASKED_CSHA_MESSAGE
                )));
            }
            // A packed batch derives its labels from the token stream (the
            // next token, with -100 across a document boundary), so a
            // `labels` tensor would be read by nothing. An explicit `None`
            // is not a tensor and is dropped further down.
            let labels_is_none = labels_arg.is_some_and(|e| {
                matches!(self.node_type(self.arena.expr_id(e)).strip_borrow(), Type::NoneType)
            });
            if packing_on && labels_arg.is_some() && !labels_is_none {
                return Err(CodegenError::new(
                    "DataLoader(): `labels` cannot be combined with `packing = true`: \
                     a packed batch computes its own next-token labels from the data \
                     stream and would ignore the tensor given",
                ));
            }

            // pin_memory is accepted but currently a no-op (actual memory
            // pinning deferred to tensor allocator integration).

            // Default drop_last to true when unspecified.
            if config.get("drop_last").and_then(|v| v.as_bool()).is_none() {
                config.insert("drop_last".to_string(), serde_json::Value::Bool(true));
            }

            // D3 v3 (ZeRO-1 data-parallel): bake the DP world_size so the
            // runtime loader shards data per rank (rank r takes the global
            // batches at slots where slot % world_size == r), making the ZeRO
            // all-reduce average over the true global batch instead of
            // replicated data. Gated on --zero-stage >= 1 (where that all-reduce
            // is emitted); otherwise the loader stays rank-blind (world_size
            // defaults to 1 = unchanged single-rank behavior). Baking from
            // self.features.world_size keeps it the SINGLE source of truth with
            // nsl_zero_init's baked world_size (stmt.rs) — a runtime env-read
            // could disagree with the compiled ZeRO world_size and deadlock.
            if self.features.zero_stage.filter(|&s| s >= 1).is_some() {
                let ws = self.features.world_size.max(1) as u64;
                config.insert(
                    "world_size".to_string(),
                    serde_json::Value::Number(serde_json::Number::from(ws)),
                );
            }

            // Packing is accepted; the runtime builds packed batches with
            // segment_ids/doc_starts/position_ids metadata. The dense
            // [b,s,s] attention_mask is OPT-IN via the
            // `emit_attention_mask=true` named arg (flows through the
            // generic named-arg -> JSON path above, like `packing`) —
            // only Stage-B `forward_masked` consumers need it; the packed
            // attention path keys off segment_ids.

            if let Some(labels_expr) = labels_arg {
                let labels_ty = self.node_type(self.arena.expr_id(labels_expr)).clone();
                if matches!(labels_ty.strip_borrow(), Type::NoneType) {
                    labels_arg = None;
                } else if !labels_ty.is_tensor() && !labels_ty.is_indeterminate() {
                    return Err(CodegenError::new(format!(
                        "DataLoader(): labels must be a tensor, got {}",
                        nsl_semantic::types::display_type(&labels_ty)
                    )));
                } else if let (Some(data_numel), Some(labels_numel)) = (
                    static_tensor_numel(&data_ty),
                    static_tensor_numel(&labels_ty),
                )
                    && data_numel != labels_numel
                {
                    return Err(CodegenError::new(format!(
                        "DataLoader(): data and labels must have the same number of elements ({} vs {})",
                        data_numel, labels_numel
                    )));
                }
            }

            let config_json = serde_json::Value::Object(config).to_string();

            // Intern the config string as data
            let config_data_id = self.intern_string(&config_json)?;
            let config_gv = self
                .module
                .declare_data_in_func(config_data_id, builder.func);
            let config_ptr = builder.ins().symbol_value(pointer_type(), config_gv);
            let config_len = builder
                .ins()
                .iconst(cl_types::I64, config_json.len() as i64);

            // Normalize loader inputs to CPU-contiguous tensors and let the runtime keep them alive.
            let cpu_device = builder.ins().iconst(cl_types::I64, 0);
            let data_cpu = self.compile_call_by_name(
                builder,
                "nsl_tensor_to_device",
                &[data_val, cpu_device],
            )?;
            let data_tensor =
                self.compile_call_by_name(builder, "nsl_tensor_contiguous", &[data_cpu])?;
            self.compile_call_by_name(builder, "nsl_tensor_free", &[data_cpu])?;

            let zero = builder.ins().iconst(cl_types::I64, 0);
            let labels_tensor = if let Some(labels_expr) = labels_arg {
                let labels_val = self.compile_expr(builder, state, labels_expr)?;
                let labels_cpu = self.compile_call_by_name(
                    builder,
                    "nsl_tensor_to_device",
                    &[labels_val, cpu_device],
                )?;
                let labels_tensor =
                    self.compile_call_by_name(builder, "nsl_tensor_contiguous", &[labels_cpu])?;
                self.compile_call_by_name(builder, "nsl_tensor_free", &[labels_cpu])?;
                labels_tensor
            } else {
                zero
            };

            let dl_ptr = self.compile_call_by_name(
                builder,
                "nsl_dataloader_create",
                &[data_tensor, labels_tensor, config_ptr, config_len],
            )?;
            self.compile_call_by_name(builder, "nsl_dataloader_start", &[dl_ptr])?;
            state.cleanup.dataloader_vars.push(dl_ptr);
            return Ok(dl_ptr);
        }

        // Check if it's a known function or variable holding a function pointer
        if self.registry.functions.contains_key(&func_name)
            || self.registry.runtime_fns.contains_key(&func_name)
        {
            return self.compile_registered_fn_call(builder, state, &func_name, args);
        }

        // Forward dispatch: if callee is a model instance, invoke its forward method
        let callee_type = self.node_type(self.arena.expr_id(callee)).clone();
        if let Type::Model { name, .. } = &callee_type {
            let model_name = self.resolve_sym(*name).to_string();
            return self.compile_model_method_call(
                builder,
                state,
                callee,
                &model_name,
                "forward",
                args,
            );
        }

        // Fall through to indirect call for variables holding function pointers
        self.compile_indirect_call(builder, state, callee, args)
    }

    pub(crate) fn compile_call_by_name(
        &mut self,
        builder: &mut FunctionBuilder,
        func_name: &str,
        arg_vals: &[Value],
    ) -> Result<Value, CodegenError> {
        // M39c: Vmap dispatch — check if function has a compiled batched variant.
        // Since @vmap is an explicit opt-in decorator, we dispatch to the batched
        // variant whenever it has been successfully compiled.  The VmapTransformer
        // has already validated that the function body is batchable during the
        // transform pass.  If compilation of the batched variant failed (non-fatal),
        // the function won't be in self.registry.functions and we fall through to the original.
        let effective_name: &str =
            if let Some(batched_name) = self.vmap.batched_fn_names.get(func_name) {
                if self.registry.functions.contains_key(batched_name.as_str()) {
                    // Batched variant exists and is compiled — dispatch to it.
                    batched_name.as_str()
                } else {
                    // Batched variant declared but not compiled — use original
                    func_name
                }
            } else {
                func_name
            };

        // `emitted_name` is the symbol actually called — for the unary alias
        // fallback that is the runtime EXTERN (`tanh` emits
        // `nsl_tensor_tanh_act`), which is also the name the ffi_ownership
        // table classifies, so the dispatch-boundary registration below
        // covers alias-path calls for free.
        let (func_id, sig, emitted_name) =
            if let Some(e) = self.registry.functions.get(effective_name) {
                let (id, sig) = e.clone();
                (id, sig, effective_name)
            } else if let Some(e) = self.registry.runtime_fns.get(effective_name) {
                let (id, sig) = e.clone();
                (id, sig, effective_name)
            } else if let Some(alias) = tensor_unary_runtime_alias(effective_name, arg_vals.len()) {
                let (id, sig) = self
                    .registry
                    .runtime_fns
                    .get(alias)
                    .cloned()
                    .ok_or_else(|| {
                        CodegenError::new(format!("undefined function '{effective_name}'"))
                    })?;
                (id, sig, alias)
            } else {
                return Err(CodegenError::new(format!(
                    "undefined function '{effective_name}'"
                )));
            };

        let func_ref = self.module.declare_func_in_func(func_id, builder.func);
        let arg_vals: Vec<Value> = arg_vals
            .iter()
            .enumerate()
            .map(|(i, v)| match sig.params.get(i) {
                Some(param) => self.coerce_arg(builder, *v, param.value_type),
                None => *v,
            })
            .collect();
        let call = builder.ins().call(func_ref, &arg_vals);
        if sig.returns.is_empty() {
            Ok(builder.ins().iconst(cl_types::I64, 0))
        } else {
            let result = builder.inst_results(call)[0];
            // ELTLS v2a: note the emission so the dispatch boundary can
            // classify the arm's result from the ffi_ownership table.
            // Non-void calls only — a void call's synthesized iconst 0
            // must never be classifiable.
            self.last_ffi_emission = Some((emitted_name.to_string(), result));
            self.ffi_emission_counter += 1;
            Ok(result)
        }
    }

    /// Look up a custom dtype name in the registry and return its numeric id.
    pub(crate) fn resolve_custom_dtype(&self, name: &str) -> Option<u16> {
        self.types.custom_dtype_ids.get(name).copied()
    }

    /// ELTLS: register the ownership of a tensor value produced by a known
    /// runtime FFI. Consults the ffi_ownership table and routes the result
    /// through set_ownership / Borrowed propagation / NotATensor skip.
    /// Un-listed FFIs bump the unknown-ownership counter for rollout
    /// measurement (spec §6.2).
    pub(crate) fn register_ffi_result_ownership(
        &self,
        builder: &FunctionBuilder,
        state: &mut FuncState,
        fn_name: &str,
        result: Value,
        arg_vals: &[Value],
    ) {
        use crate::ffi_ownership::{ffi_ownership_kind, FfiOwnershipKind};
        use crate::ownership_expr::Ownership;

        // Only consult the table for runtime FFIs; user-defined functions
        // have their ownership resolved at the callee's return site.
        if !self.registry.runtime_fns.contains_key(fn_name) {
            return;
        }
        match ffi_ownership_kind(fn_name) {
            Some(FfiOwnershipKind::OwnedNewResult) => {
                self.set_ownership(builder, state, result, Ownership::Owned);
            }
            Some(FfiOwnershipKind::BorrowedFromInput(idx)) => {
                if let Some(&src_val) = arg_vals.get(idx) {
                    let src_own = self.get_ownership(state, src_val);
                    self.set_ownership(builder, state, result, src_own);
                }
            }
            Some(FfiOwnershipKind::Lent) => {
                self.set_ownership(builder, state, result, Ownership::Lent);
            }
            Some(FfiOwnershipKind::NotATensor) => {
                // Scalar result — no tracking.
            }
            None => {
                // Un-listed FFI — record the fallback hit so the
                // instrumentation counter surfaces migration gaps.
                self.note_unknown_fallback(state, result);
            }
        }
    }

    /// ELTLS v2a (spec §6.2): dispatch-boundary ownership registration.
    /// Called once, at the `compile_expr` Call arm, after `compile_call`
    /// returns. Classifies the dispatch result from the ffi_ownership
    /// table when — and only when — the returned value is PROVABLY the
    /// fresh output of the FFI the dispatch just emitted:
    ///
    ///   - the emission counter advanced during this dispatch (so
    ///     `last_ffi_emission` was written during it — stale records
    ///     from earlier statements or earlier function bodies cannot
    ///     match), AND
    ///   - the recorded result Value is identical to the value the arm
    ///     returned (an arm that post-processes, frees temps last, or
    ///     returns an input unchanged simply misses — status quo, in the
    ///     leak-not-crash direction).
    ///
    /// This closes the recurring allowlist-drift leak class at its root
    /// for every arm whose terminal call is a table-classified FFI: the
    /// arm no longer needs a hand-added entry in
    /// `expr_result_is_owned_temporary` for its result to be tracked
    /// (see `dispatch_fresh` in TensorCleanupState).
    ///
    /// Deliberate refusals:
    ///   - inside tape regions nothing registers. This dates from when a
    ///     region retained each unregistered operand until its end; it no
    ///     longer does, but the train step's own variable sweep has not
    ///     been checked against more registrations.
    ///   - an existing expr_ownership entry wins (arms that classify
    ///     their own results — tensor operators, Borrowed propagation —
    ///     are never second-guessed).
    ///   - blanket registration inside `compile_call_by_name` itself
    ///     (the "thread state through all 867 sites" v2 sketch) is
    ///     UNSOUND and was rejected: stmt.rs/func.rs machinery emits
    ///     table-listed FFIs (clone, to_device) whose lifetimes it
    ///     manages manually, and registering those Owned would free them
    ///     twice. The dispatch boundary is exactly the layer whose
    ///     results are handed to expression consumers, so ownership
    ///     claims here are safe by construction.
    pub(crate) fn register_dispatch_result_ownership(
        &self,
        builder: &FunctionBuilder,
        state: &mut FuncState,
        result: Value,
        counter_before: u64,
    ) {
        use crate::ffi_ownership::{ffi_ownership_kind, FfiOwnershipKind};
        use crate::ownership_expr::Ownership;

        if builder.func.dfg.value_type(result) != cl_types::I64 {
            return;
        }
        if state.flags.in_tape_region {
            return;
        }
        if state.cleanup.expr_ownership.contains_key(&result) {
            return;
        }
        if self.ffi_emission_counter == counter_before {
            return;
        }
        let Some((emitted_name, emitted_val)) = &self.last_ffi_emission else {
            return;
        };
        if *emitted_val != result {
            return;
        }
        if matches!(
            ffi_ownership_kind(emitted_name),
            Some(FfiOwnershipKind::OwnedNewResult)
        ) {
            self.set_ownership(builder, state, result, Ownership::Owned);
            state.cleanup.dispatch_fresh.insert(result);
        }
    }

    pub(crate) fn compile_print_call(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        args: &[nsl_ast::expr::Arg],
    ) -> Result<Value, CodegenError> {
        for arg in args {
            self.refuse_loader_value(state, arg.value, "printed")?;
        }
        let [arg] = args else {
            // Several values print on one line, separated by spaces.
            // Every partial line and every converted value is this call's
            // own and is freed once copied or printed.
            let mut line = self.compile_string_literal(builder, "")?;
            let mut line_fresh = false;
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    let space = self.compile_string_literal(builder, " ")?;
                    let joined =
                        self.compile_call_by_name(builder, "nsl_str_concat", &[line, space])?;
                    self.free_string_if(builder, line, line_fresh)?;
                    (line, line_fresh) = (joined, true);
                }
                let val = self.compile_nested_expr(builder, state, arg.value)?;
                let ty = self.node_type(self.arena.expr_id(arg.value)).clone();
                let text = self.value_to_string(builder, val, &ty)?;
                let text_fresh = text != val || self.string_expr_is_fresh(state, arg.value);
                let joined = self.compile_call_by_name(builder, "nsl_str_concat", &[line, text])?;
                self.free_string_if(builder, line, line_fresh)?;
                self.free_string_if(builder, text, text_fresh)?;
                (line, line_fresh) = (joined, true);
            }
            let printed = self.compile_call_by_name(builder, "nsl_print_str", &[line])?;
            self.free_string_if(builder, line, line_fresh)?;
            return Ok(printed);
        };

        // Nested compile so an owning arg result (`print(y.sum())`) is
        // registered as a temporary and freed at statement end.
        let val = self.compile_nested_expr(builder, state, arg.value)?;
        let arg_type = self.node_type(self.arena.expr_id(arg.value)).clone();

        let rt_fn = match &arg_type {
            Type::Int | Type::Int64 | Type::Int32 | Type::Int16 | Type::Int8 => "nsl_print_int",
            Type::Float | Type::F64 | Type::F32 => "nsl_print_float",
            Type::Str => "nsl_print_str",
            Type::Bool => "nsl_print_bool",
            t if t.is_tensor() => "nsl_tensor_print",
            Type::List(_) | Type::Tuple(_) | Type::Dict(..) | Type::FixedTensorArray { .. } => {
                let text = self.value_to_string(builder, val, &arg_type)?;
                let printed = self.compile_call_by_name(builder, "nsl_print_str", &[text])?;
                self.free_string_if(builder, text, text != val)?;
                return Ok(printed);
            }
            _ => {
                // For Unknown types, check the Cranelift value type
                let cl_type = builder.func.dfg.value_type(val);
                if cl_type == cl_types::F64 || cl_type == cl_types::F32 {
                    "nsl_print_float"
                } else if arg_type.is_indeterminate()
                    && self.expr_result_is_owned_tensor(builder, state, arg.value, val)
                {
                    // The checker could not type the expression, but the
                    // emission can: the value is the fresh result of a
                    // tensor-returning call (`block.w.sum()` on a receiver
                    // of unknown type). Printing it as an integer printed
                    // the tensor's handle.
                    "nsl_tensor_print"
                } else {
                    if arg_type.is_indeterminate() {
                        // Nothing says what this 64-bit value is. It is
                        // printed as an integer, which for a tensor is its
                        // handle; say so rather than print a pointer
                        // without comment.
                        nsl_log::nsl_log!(WARN, "nsl",
                            "warning: print() argument has no type known at compile time and \
                             is printed as an integer. If it is a tensor, the number shown \
                             is its handle, not its value: bind it first with an explicit \
                             type (`let t: Tensor = <expr>`) and print that."
                        );
                    }
                    "nsl_print_int"
                }
            }
        };

        let printed = self.compile_call_by_name(builder, rt_fn, &[val])?;
        // `print(f"step {i}")`: the text is this call's own.
        if rt_fn == "nsl_print_str" {
            let fresh = self.string_expr_is_fresh(state, arg.value);
            self.free_string_if(builder, val, fresh)?;
        }
        Ok(printed)
    }

    /// Free a list written in place for a call that only reads it, once that
    /// call has returned: a shape, as in `zeros([4, 4])` or
    /// `x.reshape([2, 8])`, the numbers given to `tensor`, or the tensors
    /// given to `stack` and `tensor_cat`. The runtime copies what it needs and
    /// keeps nothing, so nothing else can reach the list; it used to leak on
    /// every call. What a list holds is not released here.
    pub(crate) fn free_shape_literal(
        &mut self,
        builder: &mut FunctionBuilder,
        shape: ExprId,
        shape_val: Value,
    ) -> Result<(), CodegenError> {
        if matches!(
            *self.arena.expr_kind(shape),
            ExprKind::ListLiteral(_) | ExprKind::ListComp { .. }
        ) {
            self.compile_call_by_name(builder, "nsl_list_free", &[shape_val])?;
        }
        Ok(())
    }

    /// A constructor, or a function that returns a container holding its
    /// argument, gets a tensor the container can keep; see
    /// [`crate::stored_refs`]. A function that hands its argument on to a
    /// function value gets a cast's result it can keep; see
    /// [`Self::hold_cast_for_function_value`].
    pub(crate) fn hold_if_kept(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        callee: &str,
        index: usize,
        arg: ExprId,
        val: Value,
    ) -> Result<(), CodegenError> {
        // A function declared inside another calls itself by name, with no
        // entry of its own for `keeps` to read.
        let nested = self
            .registry
            .functions
            .get(callee)
            .and_then(|(code, _)| self.registry.nested_masks.get(code))
            .is_some_and(|mask| mask & crate::stored_refs::mask_bit(index) != 0);
        if nested || self.stored_refs.keeps(callee, index) {
            let outlives = self.stored_refs.outlives(self.arena.expr_id(arg));
            self.store_in_new_container(builder, state, arg, val, outlives);
        } else if self.escape.param_reaches_value(callee, index) {
            self.hold_cast_for_function_value(builder, arg, val)?;
        }
        Ok(())
    }

    /// The statement releases a cast's result, and a function value may keep
    /// what it is given without taking a reference of its own, so the result
    /// gets one first. A converted tensor has no other holder. A receiver
    /// that already had the dtype stays its variable's or field's, and
    /// counting it again would strand it; a receiver that is itself a
    /// temporary is released with the statement, so it is always counted.
    pub(crate) fn hold_cast_for_function_value(
        &mut self,
        builder: &mut FunctionBuilder,
        arg: ExprId,
        val: Value,
    ) -> Result<(), CodegenError> {
        if let Some(receiver_is_held) = self.cast_receiver_is_held(arg) {
            let retain = if receiver_is_held {
                "nsl_tensor_retain_if_sole"
            } else {
                "nsl_tensor_retain"
            };
            self.compile_call_by_name(builder, retain, &[val])?;
        }
        Ok(())
    }

    /// For an expression whose value may be a tensor `.to()` result: whether
    /// every receiver it casts is held by a variable or a field. `None` when
    /// it casts nothing.
    fn cast_receiver_is_held(&self, expr: ExprId) -> Option<bool> {
        match *self.arena.expr_kind(expr) {
            ExprKind::Paren(inner) => self.cast_receiver_is_held(inner),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                match (
                    self.cast_receiver_is_held(then_expr),
                    self.cast_receiver_is_held(else_expr),
                ) {
                    (Some(a), Some(b)) => Some(a && b),
                    (a, b) => a.or(b),
                }
            }
            ExprKind::BlockExpr(block) => {
                let last = *self.arena.stmts(block.stmts).last()?;
                match *self.arena.stmt_kind(last) {
                    StmtKind::Expr(last_expr) => self.cast_receiver_is_held(last_expr),
                    _ => None,
                }
            }
            ExprKind::Call { callee, .. } => {
                let ExprKind::MemberAccess { object, member } = *self.arena.expr_kind(callee) else {
                    return None;
                };
                // A model's `.to()` returns the model, not a tensor.
                (self.resolve_sym(member) == "to" && self.node_type(self.arena.expr_id(expr)).is_tensor())
                    .then(|| self.is_held_value(object))
            }
            _ => None,
        }
    }

    /// A variable, or a field or element of something that is not a tensor
    /// (indexing a tensor makes a new one).
    fn is_held_value(&self, expr: ExprId) -> bool {
        match *self.arena.expr_kind(expr) {
            ExprKind::Paren(inner) => self.is_held_value(inner),
            ExprKind::Ident(_) => true,
            ExprKind::MemberAccess { object, .. } | ExprKind::Subscript { object, .. } => {
                !self.node_type(self.arena.expr_id(object)).is_tensor()
            }
            _ => false,
        }
    }

    /// The literal a module `const` argument names, for the loader
    /// constructors, whose options are compile-time constants.
    fn folded_constant(&self, expr: ExprId) -> Option<ExprKind> {
        let ExprKind::Ident(sym) = *self.arena.expr_kind(expr) else {
            return None;
        };
        Some(match self.types.module_consts.get(&sym)? {
            crate::compiler::ModuleConst::Int(v) => ExprKind::IntLiteral(*v),
            crate::compiler::ModuleConst::Bool(v) => ExprKind::BoolLiteral(*v),
            crate::compiler::ModuleConst::Float(v) => ExprKind::FloatLiteral(*v),
            _ => return None,
        })
    }

    fn compile_load_csv_tensor(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        args: &[nsl_ast::expr::Arg],
    ) -> Result<Value, CodegenError> {
        let error = |message: &str| CodegenError::new(format!("load_csv_tensor(): {message}"));
        let (path, header) = match args {
            [path] if path.name.is_none() => (path.value, None),
            [path, header]
                if path.name.is_none()
                    && header.name.is_none_or(|n| self.resolve_sym(n) == "has_header") =>
            {
                (path.value, Some(header.value))
            }
            _ => return Err(error("takes a path and an optional `has_header=true|false`")),
        };
        if !matches!(self.node_type(self.arena.expr_id(path)).strip_borrow(), Type::Str) {
            return Err(error("the path must be a string"));
        }
        let path_val = self.compile_nested_expr(builder, state, path)?;
        let path_len = self.compile_call_by_name(builder, "nsl_str_len", &[path_val])?;
        let header_val = match header {
            None => builder.ins().iconst(cl_types::I64, -1),
            Some(expr) => {
                if !matches!(self.node_type(self.arena.expr_id(expr)).strip_borrow(), Type::Bool) {
                    return Err(error("`has_header` must be true or false"));
                }
                let flag = self.compile_expr(builder, state, expr)?;
                if builder.func.dfg.value_type(flag) == cl_types::I64 {
                    flag
                } else {
                    builder.ins().uextend(cl_types::I64, flag)
                }
            }
        };
        self.compile_call_by_name(builder, "nsl_load_csv_tensor", &[path_val, path_len, header_val])
    }

    /// `TensorLoader(x, y, batch_size=, shuffle=, drop_last=, seed=)`: batches
    /// of rows of `x` (and `y`) along dim 0, as dicts `{x, y}`.
    fn compile_tensor_loader(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        args: &[nsl_ast::expr::Arg],
    ) -> Result<Value, CodegenError> {
        let error = |message: String| CodegenError::new(format!("TensorLoader(): {message}"));
        if state.flags.conditional_depth > 0
            || state.flags.in_dataloader_batch_scope
            || !state.loop_stack.is_empty()
        {
            return Err(CodegenError::new(
                "TensorLoader creation is only supported in straight-line function scope; move it out of conditionals, loops and train callbacks",
            ));
        }

        let mut tensors: [Option<ExprId>; 2] = [None, None];
        let mut config = serde_json::Map::new();
        config.insert("rows".into(), true.into());
        let mut positional = 0;
        for arg in args {
            let key = match arg.name {
                Some(name) => self.resolve_sym(name).to_string(),
                None => {
                    let key = ["x", "y"].get(positional).ok_or_else(|| {
                        error("takes at most two tensors, `x` and `y`; name the options".into())
                    })?;
                    positional += 1;
                    key.to_string()
                }
            };
            if let Some(slot) = ["x", "y"].iter().position(|k| *k == key) {
                if tensors[slot].replace(arg.value).is_some() {
                    return Err(error(format!("`{key}` given more than once")));
                }
                continue;
            }
            if config.contains_key(&key) {
                return Err(error(format!("keyword argument '{key}' given more than once")));
            }
            let folded = self.folded_constant(arg.value);
            let arg_kind = self.arena.expr_kind(arg.value);
            let kind = folded.as_ref().unwrap_or(arg_kind);
            let value: serde_json::Value = match (key.as_str(), kind) {
                ("batch_size", ExprKind::IntLiteral(v)) if *v >= 1 => (*v).into(),
                ("seed", ExprKind::IntLiteral(v)) => (*v).into(),
                ("shuffle" | "drop_last", ExprKind::BoolLiteral(v)) => (*v).into(),
                ("batch_size", _) => {
                    return Err(error("`batch_size` takes a positive integer constant".into()));
                }
                ("seed", _) => return Err(error("`seed` takes an integer constant".into())),
                ("shuffle" | "drop_last", _) => {
                    return Err(error(format!("`{key}` takes `true` or `false`")));
                }
                _ => {
                    return Err(error(format!(
                        "unknown keyword argument '{key}' (known: x, y, batch_size, shuffle, drop_last, seed)"
                    )));
                }
            };
            config.insert(key, value);
        }
        if !config.contains_key("batch_size") {
            return Err(error("needs `batch_size=`".into()));
        }
        if tensors[0].is_none() {
            return Err(error("needs the tensor `x`".into()));
        }

        // The runtime takes its own references, so a temporary argument is
        // released at the end of this statement as usual.
        let mut values = [builder.ins().iconst(cl_types::I64, 0); 2];
        for (slot, (name, tensor)) in ["x", "y"].into_iter().zip(tensors).enumerate() {
            let Some(expr) = tensor else { continue };
            let ty = self.node_type(self.arena.expr_id(expr)).strip_borrow().clone();
            if matches!(ty, Type::NoneType) && name == "y" {
                continue;
            }
            if !ty.is_tensor() && !ty.is_indeterminate() {
                return Err(error(format!(
                    "`{name}` must be a tensor, got {}",
                    nsl_semantic::types::display_type(&ty)
                )));
            }
            values[slot] = self.compile_nested_expr(builder, state, expr)?;
        }

        let config_json = serde_json::Value::Object(config).to_string();
        let config_ptr = self.compile_string_literal(builder, &config_json)?;
        let config_len = builder.ins().iconst(cl_types::I64, config_json.len() as i64);
        let loader = self.compile_call_by_name(
            builder,
            "nsl_dataloader_create",
            &[values[0], values[1], config_ptr, config_len],
        )?;
        self.compile_call_by_name(builder, "nsl_dataloader_start", &[loader])?;
        state.cleanup.dataloader_vars.push(loader);
        state.cleanup.row_loader_vars.insert(loader);
        Ok(loader)
    }

    /// Refuse `what` on a data loader handle. The handle is not the list its
    /// static type says it is, so reading it as one crashed or printed
    /// garbage.
    pub(crate) fn refuse_loader_value(
        &self,
        state: &FuncState,
        expr: ExprId,
        what: &str,
    ) -> Result<(), CodegenError> {
        if self.expr_is_dataloader_handle(state, expr) {
            return Err(CodegenError::new(format!(
                "a data loader cannot be {what}; iterate it with `for batch in loader:` in the \
                 function that creates it (`len(loader)` is its number of batches)"
            )));
        }
        Ok(())
    }

    /// Compile `expr` where a data loader handle may stand (see
    /// `loader_handle_ok`). Anywhere else a handle is refused: it would be
    /// stored or passed on as the list it is not.
    pub(crate) fn compile_loader_handle(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
    ) -> Result<Value, CodegenError> {
        let saved = state.flags.loader_handle_ok;
        state.flags.loader_handle_ok = self.expr_is_dataloader_handle(state, expr);
        let value = self.compile_expr(builder, state, expr);
        state.flags.loader_handle_ok = saved;
        value
    }

    /// Compile a call to a name present in `registry.functions` (user
    /// fns, imported stdlib fns, struct constructors, @vmap variants) or
    /// `registry.runtime_fns` — escape-aware argument lowering + the
    /// ffi_ownership registration. Extracted from compile_call's
    /// fall-through so the dispatch-arm hoist can reach it from the top.
    fn compile_registered_fn_call(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        func_name: &str,
        args: &[nsl_ast::expr::Arg],
    ) -> Result<Value, CodegenError> {
        let mut arg_vals = Vec::new();
        // Closures made for this call that the callee does not keep.
        let mut closures = Vec::new();
        for (i, arg) in args.iter().enumerate() {
            self.refuse_loader_value(state, arg.value, "passed to a function")?;
            // A fresh argument may only be released at statement end when
            // the callee's matching parameter is PROVEN not to escape —
            // otherwise a member-assign / nsl_list_push inside the callee
            // stores the raw pointer with no retain and the statement-end
            // free becomes a use-after-free on the stored copy. Neither
            // verdict (`releases_argument`) proves anything of an unknown
            // callee, so an un-analysed function keeps the blanket refusal.
            let captive = self.releases_argument(func_name, i, arg.value);
            let v = if captive {
                self.compile_nested_expr(builder, state, arg.value)?
            } else {
                self.compile_expr(builder, state, arg.value)?
            };
            if captive && self.expr_is_new_closure(state, arg.value) {
                closures.push(v);
            }
            self.hold_if_kept(builder, state, func_name, i, arg.value, v)?;
            arg_vals.push(self.narrow_int_param(builder, func_name, i, arg.value, v));
        }
        let result = self.compile_call_by_name(builder, func_name, &arg_vals)?;
        self.register_ffi_result_ownership(builder, state, func_name, result, &arg_vals);
        for closure in closures {
            self.release_closure(builder, closure)?;
        }
        Ok(result)
    }

    /// An argument as the parameter type of the call it is passed to: an
    /// integer widens, to a float if that is what the parameter is, and a
    /// float takes the parameter's width (an `f32` or `bf16` parameter is
    /// narrower than `float`). No integer narrows here, where a value's type
    /// in the program is not known (see [`Self::narrow_int_arg`]), and no float
    /// becomes an integer -- those still fail loudly in Cranelift's verifier.
    pub(crate) fn coerce_arg(&self, builder: &mut FunctionBuilder, val: Value, to: cranelift_codegen::ir::Type) -> Value {
        let from = builder.func.dfg.value_type(val);
        if (from.is_int() && (to.is_float() || to.bits() > from.bits()))
            || (from.is_float() && to.is_float() && to != from)
        {
            self.coerce(builder, val, to)
        } else {
            val
        }
    }

    /// An argument of type `ty` as a narrower integer parameter (`int32` or
    /// `int16`), as `let x: int32 = n` converts it. Only what the checker types
    /// as an integer: a value of unknown type may be an address, which must not
    /// be cut short. Not to 8 bits, where a `uint8` over 127 reads back as a
    /// negative number: that still fails in Cranelift's verifier.
    pub(crate) fn narrow_int_arg(
        &self,
        builder: &mut FunctionBuilder,
        ty: &Type,
        val: Value,
        to: cranelift_codegen::ir::Type,
    ) -> Value {
        let from = builder.func.dfg.value_type(val);
        if is_int_type(ty) && from.is_int() && to.is_int() && to.bits() > 8 && to.bits() < from.bits() {
            self.coerce(builder, val, to)
        } else {
            val
        }
    }

    /// [`Self::narrow_int_arg`] for parameter `index` of the program's function
    /// `name`, the receiver of a method being parameter 0.
    pub(crate) fn narrow_int_param(
        &self,
        builder: &mut FunctionBuilder,
        name: &str,
        index: usize,
        arg: ExprId,
        val: Value,
    ) -> Value {
        let param = self.registry.functions.get(name).and_then(|(_, sig)| sig.params.get(index));
        match param {
            Some(param) => self.narrow_int_arg(builder, self.node_type(self.arena.expr_id(arg)), val, param.value_type),
            None => val,
        }
    }

    /// [`Self::narrow_int_arg`] for a list's element of type `elem`, given to
    /// a `function` of one parameter.
    fn narrow_int_element(
        &self,
        builder: &mut FunctionBuilder,
        function: &Callee,
        elem: &Type,
        val: Value,
    ) -> Value {
        match function.params.first() {
            Some(param) => self.narrow_int_arg(builder, elem, val, nsl_type_to_cl(param)),
            None => val,
        }
    }

    /// Evaluate an expression that is called as a function.
    pub(crate) fn compile_callee(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        callee: ExprId,
    ) -> Result<Callee, CodegenError> {
        let callee_node_id = self.arena.expr_id(callee);
        let Type::Function { params, ret, .. } = self.node_type(callee_node_id).clone() else {
            return Err(CodegenError::new(match self.node_type(callee_node_id) {
                // Among others, a call the front end did not write out as
                // `.forward`: see `apply_rewrites` in `nsl-cli`.
                Type::Model { name, .. } => {
                    let model = self.resolve_sym(*name);
                    format!(
                        "cannot call this expression of model {model}; call `.forward(...)` on an instance \
                         (it is not written out where the program takes the class {model} as a value)"
                    )
                }
                ty => match Self::called_variable(&self.arena, state, callee) {
                    Some(sym) => {
                        let name = self.resolve_sym(sym);
                        let what = if ty.is_indeterminate() {
                            "its type is not known".to_string()
                        } else {
                            format!("it is a {ty:?}")
                        };
                        format!(
                            "cannot call `{name}`: it is a variable or parameter here, not a function \
                             or builtin of that name, and {what}. Annotate it with its function type, \
                             such as `(int) -> int`, or rename it"
                        )
                    }
                    None => format!("cannot call expression of type {ty:?}"),
                },
            }));
        };
        let value = self.compile_expr(builder, state, callee)?;
        let code = builder
            .ins()
            .load(cl_types::I64, MemFlagsData::trusted(), value, crate::closure::CODE);
        Ok(Callee { value, code, params, ret: *ret })
    }

    /// The variable that `(f)(x)` calls: how the front end writes the call of
    /// a value that hides another meaning of its name.
    pub(crate) fn called_variable(
        arena: &nsl_ast::arena::AstArena,
        state: &FuncState,
        callee: ExprId,
    ) -> Option<nsl_ast::Symbol> {
        let ExprKind::Paren(inner) = *arena.expr_kind(callee) else {
            return None;
        };
        match *arena.expr_kind(crate::tuple_ownership::unparen(arena, inner)) {
            ExprKind::Ident(sym) if state.variables.contains_key(&sym) => Some(sym),
            _ => None,
        }
    }

    pub(crate) fn call_callee(
        &mut self,
        builder: &mut FunctionBuilder,
        callee: &Callee,
        args: &[Value],
    ) -> Value {
        let mut sig = self.module.make_signature();
        sig.call_conv = self.call_conv;
        let mut values = Vec::with_capacity(args.len() + 1);
        for (param, &arg) in callee.params.iter().zip(args) {
            let ty = nsl_type_to_cl(param);
            sig.params.push(AbiParam::new(ty));
            values.push(self.coerce_arg(builder, arg, ty));
        }
        sig.params.push(AbiParam::new(pointer_type()));
        values.push(callee.value);
        let is_void = matches!(callee.ret, Type::Void);
        if !is_void {
            sig.returns.push(AbiParam::new(nsl_type_to_cl(&callee.ret)));
        }
        let sig = builder.import_signature(sig);
        let call = builder.ins().call_indirect(sig, callee.code, &values);
        if is_void {
            builder.ins().iconst(cl_types::I64, 0)
        } else {
            builder.inst_results(call)[0]
        }
    }

    pub(crate) fn compile_indirect_call(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        callee: ExprId,
        args: &[nsl_ast::expr::Arg],
    ) -> Result<Value, CodegenError> {
        let function = self.compile_callee(builder, state, callee)?;
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            let value = self.compile_expr(builder, state, arg.value)?;
            values.push((arg.value, value));
        }
        self.finish_indirect_call(builder, state, callee, &function, &values)
    }

    /// The call itself, once the callee and the arguments have values.
    pub(crate) fn finish_indirect_call(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        callee: ExprId,
        function: &Callee,
        args: &[(ExprId, Value)],
    ) -> Result<Value, CodegenError> {
        if args.len() != function.params.len() {
            return Err(CodegenError::new(format!(
                "this function takes {} arguments, not {}",
                function.params.len(),
                args.len()
            )));
        }
        let values: Vec<Value> = args
            .iter()
            .zip(&function.params)
            .map(|(&(arg, value), param)| {
                self.narrow_int_arg(
                    builder,
                    self.node_type(self.arena.expr_id(arg)),
                    value,
                    nsl_type_to_cl(param),
                )
            })
            .collect();
        let result = self.call_callee(builder, function, &values);
        let callee_node_id = self.arena.expr_id(callee);
        self.registry.indirect_callees.insert(callee_node_id);
        // A closure made to be called once, as in `make(k)(x)`.
        let once = self.expr_is_new_closure(state, callee);
        // Before any closure or temporary is released.
        if self.releasing.calls.contains_key(&callee_node_id) {
            // A function whose result is claimed keeps nothing it is given.
            self.claim_result(builder, state, callee_node_id, args, result)?;
        } else {
            self.hold_kept_arguments(builder, function.value, args)?;
            // A closure that dies with this call, or one whose result
            // outlasts the statement, stays for what it captured.
            if once || self.stored_refs.escaping_call(callee_node_id) {
                self.keep_if_captures_held(builder, function.value)?;
            }
            self.hold_lent_argument(builder, state, callee, args, result)?;
        }
        if once {
            self.release_closure(builder, function.value)?;
        }
        Ok(result)
    }

    /// After a call through a function value, for the arguments its result
    /// keeps: one to a temporary, which the statement is about to release,
    /// and to a value somebody holds where the result may outlast that. What
    /// a direct call does with `hold_if_kept`.
    fn hold_kept_arguments(
        &mut self,
        builder: &mut FunctionBuilder,
        function: Value,
        args: &[(ExprId, Value)],
    ) -> Result<(), CodegenError> {
        for (i, &(arg, value)) in args.iter().enumerate() {
            if self.may_be_tensor(arg)
                && (!self.is_held_value(arg) || self.stored_refs.escaping_arg(self.arena.expr_id(arg)))
            {
                self.hold_if_value_keeps(builder, function, i, value)?;
            }
        }
        Ok(())
    }

    fn may_be_tensor(&self, expr: ExprId) -> bool {
        let ty = self.node_type(self.arena.expr_id(expr));
        ty.is_tensor()
            || ty.is_indeterminate()
            || matches!(ty, Type::Optional(inner) if inner.is_tensor())
    }

    /// Whether calling `callee` goes through a function value in a local,
    /// whatever else its name may mean.
    pub(crate) fn is_local_function_value(&self, state: &FuncState, callee: ExprId) -> bool {
        matches!(*self.arena.expr_kind(callee), ExprKind::Ident(sym)
            if state.live_fn_bindings.contains_key(&sym)
                && state.variables.contains_key(&sym)
                && matches!(self.node_type(self.arena.expr_id(callee)), Type::Function { .. }))
    }

    /// `map(f, xs)` and `filter(f, xs)`.
    pub(crate) fn compile_higher_order_call(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        callee: nsl_ast::NodeId,
        func_name: &str,
        args: &[nsl_ast::expr::Arg],
    ) -> Result<Value, CodegenError> {
        let [function, list] = args else {
            return Err(CodegenError::new(format!("{func_name}() takes exactly 2 arguments")));
        };
        // A lambda written in the call is released when the loop is done.
        let temporary = self.expr_is_new_closure(state, function.value);
        let function = self.compile_callee(builder, state, function.value)?;
        // The new list may hold the element it was given, where the list it
        // came from is dropped or this one is kept. A list written in the
        // call never frees what it holds.
        let written = matches!(
            *self.arena.expr_kind(list.value),
            ExprKind::ListLiteral(_) | ExprKind::ListComp { .. }
        );
        let list_node_id = self.arena.expr_id(list.value);
        let may_hold = !(written || self.is_held_value(list.value))
            || self.stored_refs.escaping_arg(list_node_id);
        if temporary || self.stored_refs.escaping_call(callee) {
            self.keep_if_captures_held(builder, function.value)?;
        }
        let elem = match self.node_type(list_node_id).strip_borrow() {
            Type::List(elem) => elem.as_ref().clone(),
            _ => Type::Unknown,
        };
        let it = self.begin_iteration(builder, state, list.value)?;
        let result = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        self.for_each(builder, state, &it, |this, builder, state, element, next| {
            let given = this.narrow_int_element(builder, &function, &elem, element);
            let returned = this.call_callee(builder, &function, &[given]);
            let kept = if func_name == "map" {
                if may_hold {
                    this.hold_if_value_keeps(builder, function.value, 0, element)?;
                }
                returned
            } else {
                let holds = this.truth(builder, state, returned, &function.ret)?;
                // A tensor a predicate returns is its caller's to free.
                if function.ret.is_tensor() {
                    this.compile_call_by_name(builder, "nsl_tensor_free", &[returned])?;
                }
                let accepted = builder.create_block();
                builder.ins().brif(holds, accepted, &[], next, &[]);
                builder.switch_to_block(accepted);
                builder.seal_block(accepted);
                state.current_block = Some(accepted);
                element
            };
            let slot = this.to_slot(builder, kept);
            this.compile_call_by_name(builder, "nsl_list_push", &[result, slot])?;
            Ok(())
        })?;
        self.release_made_list(builder, state, &it)?;
        if temporary {
            self.release_closure(builder, function.value)?;
        }
        Ok(result)
    }

    /// `sorted(xs, key=f, reverse=b)`. `f` is called once with each element,
    /// in the list's order, and the elements are ordered by what it returned.
    pub(crate) fn compile_sorted(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        args: &[nsl_ast::expr::Arg],
    ) -> Result<Value, CodegenError> {
        let usage = || CodegenError::new("`sorted` takes one list, then `key=` and `reverse=`");
        let first = args.first().filter(|a| a.name.is_none()).ok_or_else(usage)?;
        let elem = match self.node_type(self.arena.expr_id(first.value)).strip_borrow() {
            Type::List(elem) => elem.as_ref().clone(),
            Type::Tuple(items) => items.first().cloned().unwrap_or(Type::Unknown),
            _ => Type::Unknown,
        };
        // Each argument in the order written.
        let list = self.compile_expr(builder, state, first.value)?;
        let mut key = None;
        let mut reverse = None;
        for arg in &args[1..] {
            match arg.name.map(|name| self.resolve_sym(name).to_string()).as_deref() {
                Some("key") => {
                    // A lambda written in the call is released after it.
                    let temporary = self.expr_is_new_closure(state, arg.value);
                    key = Some((self.compile_callee(builder, state, arg.value)?, temporary));
                }
                Some("reverse") => {
                    let value = self.compile_expr(builder, state, arg.value)?;
                    reverse = Some(self.coerce(builder, value, cl_types::I64));
                }
                _ => return Err(usage()),
            }
        }
        let Some((function, temporary)) = key else {
            let desc = self.compile_type_descriptor(builder, &elem)?;
            return match reverse {
                None => self.compile_call_by_name(builder, "nsl_sorted", &[list, desc]),
                Some(reverse) => {
                    let none = self.int_const(builder, 0);
                    self.compile_call_by_name(
                        builder,
                        "nsl_sorted_by",
                        &[list, none, desc, reverse],
                    )
                }
            };
        };
        let keys = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        let it = self.list_iteration(builder, list, elem.clone())?;
        self.for_each(builder, state, &it, |this, builder, _, element, _| {
            let given = this.narrow_int_element(builder, &function, &elem, element);
            let key = this.call_callee(builder, &function, &[given]);
            let slot = this.to_slot(builder, key);
            this.compile_call_by_name(builder, "nsl_list_push", &[keys, slot])?;
            Ok(())
        })?;
        let desc = self.compile_type_descriptor(builder, &function.ret)?;
        let reverse = reverse.unwrap_or_else(|| self.int_const(builder, 0));
        let result =
            self.compile_call_by_name(builder, "nsl_sorted_by", &[list, keys, desc, reverse])?;
        // A key that is a tuple came with a reference to it.
        if matches!(function.ret, Type::Tuple(_)) {
            let made = self.list_iteration(builder, keys, function.ret.clone())?;
            self.for_each(builder, state, &made, |this, builder, _, key, _| {
                this.compile_call_by_name(builder, "nsl_tuple_release", &[key])?;
                Ok(())
            })?;
        }
        self.compile_call_by_name(builder, "nsl_list_free", &[keys])?;
        if temporary {
            self.release_closure(builder, function.value)?;
        }
        Ok(result)
    }

    pub(crate) fn compile_kernel_call(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        kernel_name: &str,
        args: &[nsl_ast::expr::Arg],
        ptx_data_id: cranelift_module::DataId,
        name_data_id: cranelift_module::DataId,
        origin_node: nsl_ast::NodeId,
        span: nsl_errors::Span,
    ) -> Result<Value, CodegenError> {
        // Separate positional args (tensor params) from named args (grid, block)
        let mut tensor_args: Vec<Value> = Vec::new();
        let mut grid_val: Option<Value> = None;
        let mut block_val: Option<Value> = None;

        for arg in args {
            if let Some(name_sym) = arg.name {
                let name = self.resolve_sym(name_sym).to_string();
                match name.as_str() {
                    "grid" => {
                        grid_val = Some(self.compile_expr(builder, state, arg.value)?);
                    }
                    "block" => {
                        block_val = Some(self.compile_expr(builder, state, arg.value)?);
                    }
                    _ => {
                        tensor_args.push(self.compile_expr(builder, state, arg.value)?);
                    }
                }
            } else {
                tensor_args.push(self.compile_expr(builder, state, arg.value)?);
            }
        }

        let grid_x = grid_val.unwrap_or_else(|| builder.ins().iconst(cl_types::I64, 1));
        let grid_y = builder.ins().iconst(cl_types::I64, 1);
        let grid_z = builder.ins().iconst(cl_types::I64, 1);
        let block_x = block_val.unwrap_or_else(|| builder.ins().iconst(cl_types::I64, 256));
        let block_y = builder.ins().iconst(cl_types::I64, 1);
        let block_z = builder.ins().iconst(cl_types::I64, 1);

        // Get PTX pointer from .rodata
        let ptx_gv = self.module.declare_data_in_func(ptx_data_id, builder.func);
        let ptx_ptr = builder.ins().symbol_value(pointer_type(), ptx_gv);

        // Get kernel name pointer from .rodata
        let name_gv = self.module.declare_data_in_func(name_data_id, builder.func);
        let name_ptr = builder.ins().symbol_value(pointer_type(), name_gv);

        // Dev Tools Phase 2, Task 5: reserve a kernel_id and emit
        // `nsl_profile_kernel_begin` / `_end` around the launch when the
        // profile pre-pass populated `manifest_builder`.  When profile_kernels
        // is disabled, `kernel_id` stays `None` and codegen is byte-identical
        // to the pre-Phase-2 path.
        let kernel_id = if self.manifest_builder.is_some() {
            // Resolve fusion constituents and aggregate predicted cost
            // BEFORE taking a mutable borrow of `manifest_builder`.
            let constituents = self.fusion_constituents(origin_node);
            let mut total_us = 0.0_f64;
            let mut total_flops = 0u64;
            let mut total_hbm = 0u64;
            for nid in &constituents {
                if let Some(p) = self.prediction_map.get(nid) {
                    total_us += p.estimated_time_us;
                    total_flops = total_flops.saturating_add(p.flops);
                    total_hbm = total_hbm
                        .saturating_add(p.bytes_read)
                        .saturating_add(p.bytes_written);
                }
            }
            let span_json = crate::profiling::instrument::SourceSpanJson::from_span(
                span,
                &self.source_file_name,
                &self.source_text,
            );
            // Split the is_some / as_mut so the earlier immutable uses of
            // `self` don't collide with the mutable borrow — the `expect`
            // form matches that control-flow shape more clearly than an
            // `if let Some(...)` refactor here.
            #[allow(clippy::unnecessary_unwrap)]
            let mb = self
                .manifest_builder
                .as_mut()
                .expect("manifest_builder presence checked above");
            let id = mb.reserve_id();
            mb.record_kernel_at(id, kernel_name, span_json, total_us, total_flops, total_hbm);
            Some(id)
        } else {
            None
        };

        if let Some(id) = kernel_id {
            let id_val = builder.ins().iconst(cl_types::I32, id as i64);
            self.compile_call_by_name(builder, "nsl_profile_kernel_begin", &[id_val])?;
        }

        // Build args array on stack: each tensor arg is an i64 (pointer)
        let num_args = tensor_args.len();
        let launch_result = if num_args == 0 {
            // No tensor args -- pass null pointer and 0 count
            let null_ptr = builder.ins().iconst(cl_types::I64, 0);
            let num_args_val = builder.ins().iconst(cl_types::I64, 0);
            let shared_mem = builder.ins().iconst(cl_types::I64, 0);
            self.compile_call_by_name(
                builder,
                "nsl_kernel_launch_tensors",
                &[
                    ptx_ptr,
                    name_ptr,
                    grid_x,
                    grid_y,
                    grid_z,
                    block_x,
                    block_y,
                    block_z,
                    null_ptr,
                    num_args_val,
                    shared_mem,
                ],
            )?
        } else {
            let slot_size = (num_args * 8) as u32;
            let ss = builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                slot_size,
                8,
            ));

            for (i, arg_val) in tensor_args.iter().enumerate() {
                let offset = (i * 8) as i32;
                builder.ins().stack_store(cl_types::I64, *arg_val, ss, offset);
            }

            let args_ptr = builder.ins().stack_addr(cl_types::I64, ss, 0);
            let num_args_val = builder.ins().iconst(cl_types::I64, num_args as i64);
            let shared_mem = builder.ins().iconst(cl_types::I64, 0);

            // Call nsl_kernel_launch_tensors(ptx_ptr, name_ptr, grid_x, grid_y,
            //   grid_z, block_x, block_y, block_z, args_ptr, num_args, shared_mem).
            // args_ptr is an array of NslTensor handles; the runtime extracts
            // each `.data` device pointer and builds the kernelParams array.
            // (Passing the handles straight to `nsl_kernel_launch` made
            // cuLaunchKernel dereference host struct pointers as device
            // addresses -> CUDA_ERROR_ILLEGAL_ADDRESS.)
            self.compile_call_by_name(
                builder,
                "nsl_kernel_launch_tensors",
                &[
                    ptx_ptr,
                    name_ptr,
                    grid_x,
                    grid_y,
                    grid_z,
                    block_x,
                    block_y,
                    block_z,
                    args_ptr,
                    num_args_val,
                    shared_mem,
                ],
            )?
        };

        if let Some(id) = kernel_id {
            let id_val = builder.ins().iconst(cl_types::I32, id as i64);
            self.compile_call_by_name(builder, "nsl_profile_kernel_end", &[id_val])?;
        }

        Ok(launch_result)
    }
}

impl Compiler<'_> {
    /// The expert-weight operands of a production MoE dispatch
    /// (`nsl_moe_dispatch_full_v2/_v3/_v4`, chosen under `--cpdt full` when
    /// the weights file resolves the layer's shapes) are multiplied as
    /// tensors of `want_numel` elements. Refuse an operand the checker typed
    /// as something else -- the M32 spelling passes an int field
    /// (`experts: int = 2`, which the identity dispatch ignores), and the
    /// production FFI dereferenced that 2 as a tensor handle -- or as a
    /// tensor of another size. Only a shape with dimensions is compared: an
    /// unannotated `Tensor` has none, which the checker cannot tell from a
    /// scalar's, and is left to the FFI's run-time refusal.
    #[cfg(feature = "experimental-cpdt")]
    fn refuse_bad_moe_weight_operands(
        &self,
        intrinsic: &str,
        operands: &[(ExprId, &str, usize)],
    ) -> Result<(), CodegenError> {
        for &(expr, role, want_numel) in operands {
            let ty = self.node_type(self.arena.expr_id(expr));
            if ty.is_indeterminate() {
                continue;
            }
            if !ty.is_tensor() {
                return Err(CodegenError::new(format!(
                    "{intrinsic}: under --cpdt full the {role} argument is multiplied as the \
                     expert weights, a tensor of {want_numel} elements (shape from the weights \
                     file), but it is {ty:?}. Pass the expert weight tensor, or build without \
                     --cpdt full for the identity dispatch."
                )));
            }
            let has_dims = ty.as_tensor_parts().is_some_and(|(shape, _, _)| !shape.dims.is_empty());
            if has_dims
                && let Some(numel) = static_tensor_numel(ty)
                && numel != want_numel as i64
            {
                return Err(CodegenError::new(format!(
                    "{intrinsic}: the {role} argument has {numel} elements, but the weights file \
                     gives this layer {want_numel} (num_experts x the per-expert block)."
                )));
            }
        }
        Ok(())
    }

    /// A production MoE dispatch FFI returns 0 when it refuses its operands
    /// (an expert-weight tensor of the wrong length or dtype, a `top_k`
    /// outside {1, 2}). Abort with `message` there instead of handing 0 on
    /// as a tensor handle.
    #[cfg(feature = "experimental-cpdt")]
    fn assert_moe_dispatch_result(
        &mut self,
        builder: &mut FunctionBuilder,
        result: Value,
        message: &str,
    ) -> Result<(), CodegenError> {
        let ok = builder.ins().icmp_imm_s(IntCC::NotEqual, result, 0);
        self.intern_string(message)?;
        let msg = self.compile_string_literal(builder, message)?;
        self.compile_call_by_name(builder, "nsl_assert", &[ok, msg])?;
        Ok(())
    }

    /// Whether the checker typed a creation builtin call f64 -- which it does
    /// only when an annotation on the declaration chose f64 (C5 step 3);
    /// the default, f32, keeps the plain creation FFIs.
    pub(crate) fn creation_is_f64(&self, call_expr: ExprId) -> bool {
        matches!(
            self.node_type(self.arena.expr_id(call_expr)).as_tensor_parts(),
            Some((_, nsl_semantic::types::DType::F64, _))
        )
    }

    /// Drop this lowering's reference to each tensor in `tensors`, in order:
    /// intermediates of a builtin's op chain that no later op of it reads. A
    /// recording tape holds its own reference to whatever its backward reads.
    /// A 0 releases nothing.
    fn release_chain_tensors(
        &mut self,
        builder: &mut FunctionBuilder,
        tensors: &[Value],
    ) -> Result<(), CodegenError> {
        for &t in tensors {
            self.compile_call_by_name(builder, "nsl_tensor_free", &[t])?;
        }
        Ok(())
    }

    /// K and V of a `scaled_dot_product_attention` for a path that computes
    /// on K/V with Q's head count (the decomposed chain, the
    /// `@flash_attention` launch): grouped K/V (`kv_heads` dividing `heads`)
    /// is expanded by `nsl_sdpa_expand_kv`, with the op chain `nsl.nn.gqa`
    /// used to write out, so the path computes what it did when the stdlib
    /// expanded them. Returns the operands to use and the two expansion
    /// handles (0 where nothing was expanded), which the caller releases
    /// after the attention; releasing 0 is a no-op.
    pub(crate) fn emit_sdpa_expand_kv(
        &mut self,
        builder: &mut FunctionBuilder,
        q: Value,
        k: Value,
        v: Value,
    ) -> Result<(Value, Value, [Value; 2]), CodegenError> {
        let ke = self.compile_call_by_name(builder, "nsl_sdpa_expand_kv", &[k, q])?;
        let ve = self.compile_call_by_name(builder, "nsl_sdpa_expand_kv", &[v, q])?;
        let k_made = builder.ins().icmp_imm_s(IntCC::NotEqual, ke, 0);
        let k_use = builder.ins().select(k_made, ke, k);
        let v_made = builder.ins().icmp_imm_s(IntCC::NotEqual, ve, 0);
        let v_use = builder.ins().select(v_made, ve, v);
        Ok((k_use, v_use, [ke, ve]))
    }
}
