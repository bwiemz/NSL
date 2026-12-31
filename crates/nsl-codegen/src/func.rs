use cranelift_codegen::ir::{types as cl_types, Function, InstBuilder, UserFuncName};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::Module;

use nsl_ast::decl::FnDef;
use nsl_ast::types::{DimExpr as AstDimExpr, TypeExprKind};

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;

impl Compiler<'_> {
    /// `@no_grad`: stop recording at the entry of a function or method. Every
    /// way out of it resumes: each `return` (`flags.is_no_grad`), and the
    /// caller of this before the implicit one.
    pub(crate) fn pause_if_no_grad(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        fn_def: &FnDef,
    ) -> Result<bool, CodegenError> {
        let is_no_grad = self.registry.no_grad_defs.contains(&fn_def.span);
        if is_no_grad {
            state.flags.is_no_grad = true;
            self.compile_call_by_name(builder, "nsl_tape_pause", &[])?;
        }
        Ok(is_no_grad)
    }

    /// What a method that runs off its end releases: the names it took a
    /// reference for, and its containers.
    pub(crate) fn free_method_end(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
    ) -> Result<(), CodegenError> {
        if !state.rebound_params.is_empty() && !state.flags.in_tape_region {
            let rebound = state.rebound_params.clone();
            self.emit_local_sweep(builder, state, Some(&rebound), None);
        }
        self.free_owned(builder, state, None)
    }

    pub fn compile_fn_def(&mut self, fn_def: &FnDef) -> Result<(), CodegenError> {
        self.compile_fn_def_named(fn_def, None)
    }

    pub fn compile_fn_def_named(
        &mut self,
        fn_def: &FnDef,
        name_override: Option<&str>,
    ) -> Result<(), CodegenError> {
        let name = if let Some(override_name) = name_override {
            override_name.to_string()
        } else {
            self.resolve_sym(fn_def.name).to_string()
        };
        let (func_id, sig) = self.registry.functions[&name].clone();

        let mut ctx = Context::for_function(Function::with_name_signature(
            UserFuncName::user(0, self.next_func_index()),
            sig.clone(),
        ));
        let mut fn_builder_ctx = FunctionBuilderContext::new();

        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fn_builder_ctx);
            let mut state = FuncState::new();

            let entry = builder.create_block();
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);
            builder.seal_block(entry);
            state.current_block = Some(entry);

            for (i, param) in fn_def.params.iter().enumerate() {
                let param_val = builder.block_params(entry)[i];
                let cl_type = if i < sig.params.len() {
                    sig.params[i].value_type
                } else {
                    cl_types::I64
                };
                let var = builder.declare_var(cl_type);
                builder.def_var(var, param_val);
                state.variables.insert(param.name, (var, cl_type));
                state.param_symbols.insert(param.name);
                if let Some(TypeExprKind::Named(ty)) = param.type_ann.as_ref().map(|t| &t.kind)
                    && matches!(self.resolve_sym(*ty), "int" | "float" | "bool")
                {
                    state.scalar_slots.insert(var.as_u32());
                }
                // Params are function-root bindings for the
                // shadow-dispatch guard (no open scope here, so they
                // stay live for the whole body — the checker's scoping
                // too). The guard's Function-type check filters non-fn
                // params; registering unconditionally keeps this site
                // free of type plumbing.
                state.register_fn_binding(param.name);
            }

            // M28: emit runtime assertions for symbolic/bounded dimensions
            for (i, param) in fn_def.params.iter().enumerate() {
                let shape = match param.type_ann.as_ref().map(|t| &t.kind) {
                    Some(TypeExprKind::Tensor { shape, .. })
                    | Some(TypeExprKind::Param { shape, .. })
                    | Some(TypeExprKind::Buffer { shape, .. }) => shape,
                    _ => continue,
                };
                let param_val = builder.block_params(entry)[i];
                for (dim_idx, dim_expr) in shape.iter().enumerate() {
                    let dim_idx_val = builder.ins().iconst(cl_types::I64, dim_idx as i64);
                    match dim_expr {
                        AstDimExpr::Symbolic(sym) => {
                            if !state.symbolic_dims.is_resolved(sym) {
                                let neg1 = builder.ins().iconst(cl_types::I64, -1);
                                let actual = self.compile_call_by_name(
                                    &mut builder,
                                    "nsl_tensor_assert_dim",
                                    &[param_val, dim_idx_val, neg1],
                                )?;
                                state.symbolic_dims.resolve(*sym, actual);
                            } else {
                                let expected = state.symbolic_dims.get(sym).unwrap();
                                self.compile_call_by_name(
                                    &mut builder,
                                    "nsl_tensor_assert_dim",
                                    &[param_val, dim_idx_val, expected],
                                )?;
                            }
                        }
                        AstDimExpr::Bounded { name, upper_bound } => {
                            if !state.symbolic_dims.is_resolved(name) {
                                let neg1 = builder.ins().iconst(cl_types::I64, -1);
                                let actual = self.compile_call_by_name(
                                    &mut builder,
                                    "nsl_tensor_assert_dim",
                                    &[param_val, dim_idx_val, neg1],
                                )?;
                                state.symbolic_dims.resolve(*name, actual);
                            } else {
                                let expected = state.symbolic_dims.get(name).unwrap();
                                self.compile_call_by_name(
                                    &mut builder,
                                    "nsl_tensor_assert_dim",
                                    &[param_val, dim_idx_val, expected],
                                )?;
                            }
                            let ub_val = builder.ins().iconst(cl_types::I64, *upper_bound);
                            self.compile_call_by_name(
                                &mut builder,
                                "nsl_tensor_assert_dim_bound",
                                &[param_val, dim_idx_val, ub_val],
                            )?;
                        }
                        _ => {}
                    }
                }
            }

            let is_no_grad = self.pause_if_no_grad(&mut builder, &mut state, fn_def)?;

            // @fp8_compute: use FP8 training matmul for E5M2 backward
            if self.features.fp8_compute_fns.contains(&name) {
                state.flags.is_fp8_compute = true;
            }

            // M44: Record current function name for @grammar decorator lookup in generate() calls
            state.current_function_name = Some(name.clone());

            // FBIP Phase 2: Pre-compute use counts for single-use optimizations
            // (clone elision, in-place op emission). P1.7 --training-reference
            // disables FBIP entirely (no in-place op emission) — leaving
            // use_counts None takes the plain, out-of-place path.
            state.use_counts = if self.compile_options.diagnostics.training_reference {
                None
            } else {
                Some(crate::use_count::analyze_use_counts(&fn_def.body))
            };

            // Dict-local tensor lifetime: arm the return sweep's
            // nsl_dict_free_tensor_values pass (and the loop-rebind clear)
            // for dict locals the usage scan proves safe (dict_lifetime.rs).
            let dict_plan = crate::dict_lifetime::collect_sweepable_dict_locals(
                &fn_def.body,
                |id| self.node_type(id).clone(),
                |s| self.resolve_sym(s).to_string(),
            );
            state.sweepable_dict_locals = dict_plan.at_exit;
            state.dict_loop_rebind = dict_plan.loop_rebind;

            // M38b: Set up ownership lowering for this function.
            // When --linear-types is active and the semantic pass produced ownership
            // metadata for this function, create an OwnershipLowering tracker and
            // install it in the function state. During expr codegen, variable use
            // compilation can consult `state.ownership.lowering` to decide whether
            // to emit `nsl_tensor_free` at consumption point (linear bindings) or
            // skip refcount ops entirely.
            if self.features.linear_types_enabled
                && let Some(fn_ownership) = self.features.ownership_info.get(&name)
            {
                let mut lowering = crate::ownership::OwnershipLowering::new();
                for sym in &fn_ownership.linear_params {
                    lowering.mark_linear(*sym);
                }
                for sym in &fn_ownership.shared_params {
                    lowering.mark_shared(*sym);
                }
                state.ownership.lowering = Some(lowering);
            }

            state.tuples.returns_tuple =
                crate::tuple_ownership::declares_tuple(fn_def.return_type.as_ref());
            state.returns_tensor =
                self.declares_tensor(fn_def.return_type.as_ref());
            self.note_return_sources(&mut builder, &mut state, &fn_def.params, &fn_def.body.stmts);

            // A stdlib optimizer step: try the native kernel first. Such a
            // module is this one function, so there is no other to mistake
            // for it.
            if let Some(kernel) = self.native_step {
                self.emit_native_step(&mut builder, &mut state, entry, kernel)?;
            }

            self.open_owned_slots(&mut builder, &mut state, &fn_def.body.stmts);
            self.own_rebound_params(&mut builder, &mut state, &fn_def.params, &fn_def.body.stmts)?;
            for stmt in &fn_def.body.stmts {
                self.compile_stmt(&mut builder, &mut state, stmt)?;
            }

            let current = state.current_block.unwrap_or(entry);
            if !crate::types::is_block_filled(&builder, current) {
                // Free intermediate tensor temporaries before implicit return
                self.free_tensor_temporaries(&mut builder, &mut state, None);
                // M38b: Free linear tensors consumed during the function body
                self.free_linear_consumes(&mut builder, &mut state, None);
                // Free all I64-typed local variables (potential tensors) that are
                // not function parameters — shared with the explicit-Return arm
                // (see emit_return_local_sweep; filters on state.param_symbols,
                // populated from fn_def.params at function entry above).
                self.emit_return_local_sweep(&mut builder, &mut state);
                self.free_owned(&mut builder, &state, None)?;
                // Stop and free any DataLoaders before implicit function return
                self.teardown_dataloaders(&mut builder, &mut state);
                // @no_grad: resume tape before implicit return
                if is_no_grad {
                    self.compile_call_by_name(&mut builder, "nsl_tape_resume", &[])?;
                }
                if sig.returns.is_empty() {
                    builder.ins().return_(&[]);
                } else {
                    // The function has a return type but control flow reached the
                    // end without an explicit `return`.  For scalar types (F64/F32/
                    // integers) returning zero is safe.  For pointer-sized types
                    // (I64) this would produce a null pointer — emit a trap instead
                    // so we get a clear runtime abort rather than a segfault.
                    let ret_type = sig.returns[0].value_type;
                    if ret_type == cl_types::F64 {
                        let zero = builder.ins().f64const(0.0);
                        builder.ins().return_(&[zero]);
                    } else if ret_type == cl_types::F32 {
                        let zero = builder.ins().f32const(0.0);
                        builder.ins().return_(&[zero]);
                    } else if ret_type == cl_types::I64 {
                        // I64 is used for tensor/list/string pointers — returning 0
                        // would be a null pointer.  Trap instead.
                        builder
                            .ins()
                            .trap(cranelift_codegen::ir::TrapCode::unwrap_user(2));
                    } else {
                        let zero = builder.ins().iconst(ret_type, 0);
                        builder.ins().return_(&[zero]);
                    }
                }
            }

            builder.finalize(self.module.target_config());
        }

        self.record_ir(format_args!("fn '{name}'"), &ctx.func);

        self.module
            .define_function(func_id, &mut ctx)
            .map_err(|e| CodegenError::new(format!("failed to define fn '{name}': {e:?}")))?;
        Ok(())
    }
}
