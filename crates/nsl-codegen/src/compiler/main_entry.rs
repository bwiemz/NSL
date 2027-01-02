use cranelift_codegen::ir::{types as cl_types, AbiParam, Function, InstBuilder, UserFuncName};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{Linkage, Module};

use nsl_ast::decl::ImportItems;
use nsl_ast::expr::ExprKind;
use nsl_ast::stmt::StmtKind;
use nsl_ast::visitor::{walk_expr, Visitor};
use nsl_ast::{AstArena, ExprId, StmtId};

use super::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;

impl Compiler<'_> {
    // ── Pass 3: Compile top-level stmts into main() ─────────────────

    pub fn compile_main(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        let _phase = crate::pass_trace::enter_phase(
            crate::pass_registry::CompilePhase::TrainBlock,
        );
        self.resolve_program_precision(stmts)?;
        let top_level: Vec<StmtId> = stmts
            .iter()
            .copied()
            .filter(|&s| {
                if let StmtKind::Decorated { stmt, .. } = *self.arena.stmt_kind(s)
                    && matches!(*self.arena.stmt_kind(stmt), StmtKind::FnDef(_))
                {
                    return false;
                }
                !matches!(
                    *self.arena.stmt_kind(s),
                    StmtKind::FnDef(_)
                        | StmtKind::StructDef(_)
                        | StmtKind::ModelDef(_)
                        | StmtKind::EnumDef(_)
                        | StmtKind::Import(_)
                        | StmtKind::FromImport(_)
                        | StmtKind::DatasetDef(_)
                        | StmtKind::KernelDef(_)
                        | StmtKind::DatatypeDef(_)
                )
            })
            .collect();

        // A library has no program to run.
        if top_level.is_empty() && self.compile_options.export.shared_lib {
            return Ok(());
        }
        let runs_main_fn = self.runs_fn_main(stmts, &top_level)?;

        let mut sig = self.module.make_signature();
        sig.call_conv = self.call_conv;
        sig.params.push(AbiParam::new(cl_types::I32)); // argc
        sig.params.push(AbiParam::new(cl_types::I64)); // argv
        sig.returns.push(AbiParam::new(cl_types::I32));

        let main_id = self
            .module
            .declare_function("main", Linkage::Export, &sig)
            .map_err(|e| CodegenError::new(format!("failed to declare main: {e}")))?;

        let mut ctx = Context::for_function(Function::with_name_signature(
            UserFuncName::user(0, self.next_func_index()),
            sig,
        ));
        let mut fn_builder_ctx = FunctionBuilderContext::new();

        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fn_builder_ctx);
            let mut state = FuncState::new();
            state.in_main = true;

            // Run use-count analysis on the main body for FBIP protection
            // Disable FBIP in debug_training mode to prevent in-place mutation
            // of tensors needed by backward pass
            if !self.compile_options.diagnostics.debug_training {
                state.use_counts = Some(crate::use_count::analyze_use_counts_stmts(
                    &self.arena,
                    &top_level,
                ));
            }
            // Dict-local tensor lifetime: arm the return sweep's
            // nsl_dict_free_tensor_values pass (and the loop-rebind clear)
            // for script-scope dict locals the usage scan proves safe
            // (see dict_lifetime.rs).
            let dict_plan = crate::dict_lifetime::collect_sweepable_dict_locals_stmts(
                &self.arena,
                &top_level,
                |id| self.node_type(id).clone(),
                |s| self.resolve_sym(s).to_string(),
            );
            state.sweepable_dict_locals = dict_plan.at_exit;
            state.dict_loop_rebind = dict_plan.loop_rebind;

            let entry = builder.create_block();
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);
            builder.seal_block(entry);
            state.current_block = Some(entry);

            // Initialize command-line args for args() support
            let argc_val = builder.block_params(entry)[0];
            let argv_val = builder.block_params(entry)[1];
            let init_id = self.registry.runtime_fns["nsl_args_init"].0;
            let init_ref = self.module.declare_func_in_func(init_id, builder.func);
            builder.ins().call(init_ref, &[argc_val, argv_val]);

            // B.3 Task 5.6: register synthesized fused PTX kernels with the
            // runtime registry so `NSL_WRGA_FUSED_CUDA=1` can launch them.
            self.emit_fused_ptx_registration(&mut builder)?;

            // Execution fingerprint: record the compile flags that decide
            // training arithmetic, BEFORE any user statement runs. Emitted
            // unconditionally — unlike --deterministic, whose call is skipped
            // when the flag is off, an absent fingerprint is indistinguishable
            // from a build that predates the feature, and the resume guard
            // treats that as "unknown" rather than as a mismatch. A default
            // build must therefore still say so explicitly.
            {
                let mut fp = self.compile_options.exec_fingerprint();
                // bf16 activation storage is arithmetic. Emitted only when on,
                // like the prune keys: an f32 build and a checkpoint written
                // before the key existed agree by both lacking it.
                if self.activation_bf16 {
                    fp.push_str(",act=bf16");
                }
                // `param_dtype=` (bf16 parameter storage) is arithmetic, and the
                // optimizer state differs per mode: a resume across it refuses.
                // Emitted only when not f32, like `act`.
                if let Some(key) = self
                    .param_storage
                    .and_then(crate::stmt_train::config::param_storage_fingerprint)
                {
                    fp.push_str(key);
                }
                // `gemm_dtype="fp8"|"mxfp8"|"nvfp4"` (or `NSL_MXFP8_GEMMS=1`):
                // the projection GEMMs' operand format is arithmetic. Emitted
                // only when non-bf16, like `act`.
                match self.program_declared_gemm_dtype(stmts) {
                    Some(nsl_semantic::train_config::GemmDtype::Fp8) => fp.push_str(",gemm=fp8"),
                    Some(nsl_semantic::train_config::GemmDtype::Mxfp8) => fp.push_str(",gemm=mxfp8"),
                    Some(nsl_semantic::train_config::GemmDtype::Nvfp4) => fp.push_str(",gemm=nvfp4"),
                    Some(nsl_semantic::train_config::GemmDtype::Bf16) | None => {}
                }
                // What the program was specialized on, when it was: emitted
                // only then, like the layer-prune keys, so that a build with
                // no value-dependent rewrite and an older checkpoint agree by
                // both lacking it.
                if let Some(key) = self.weight_fingerprint_key() {
                    fp.push(',');
                    fp.push_str(&key);
                }
                // `first_moment_dtype="bf16"` is optimizer state, not a flag:
                // read it off the program's train blocks (all of `stmts`, so a
                // block inside a function counts too). Emitted only when asked
                // for, like the keys above, so an f32 build and every older
                // checkpoint agree by both lacking it.
                if self.features.program_first_moment_bf16
                    || crate::stmt_train::contract::program_requests_bf16_first_moment(
                        &self.arena,
                        stmts,
                        &|sym| self.resolve_sym(sym).to_string(),
                    )
                {
                    fp.push_str(",m1=bf16");
                    self.features.program_first_moment_bf16 = true;
                }
                let fp_len = fp.len() as i64;
                let fp_data_id = self.intern_string(&fp)?;
                let fp_gv = self.module.declare_data_in_func(fp_data_id, builder.func);
                let fp_ptr = builder.ins().symbol_value(cl_types::I64, fp_gv);
                let fp_len_val = builder.ins().iconst(cl_types::I64, fp_len);
                self.compile_call_by_name(
                    &mut builder,
                    "nsl_set_exec_fingerprint",
                    &[fp_ptr, fp_len_val],
                )?;
            }

            // `-w`: open the weights file and check what the compile
            // specialized on, before any constructor loads from it.
            self.emit_weight_file_bind(&mut builder)?;

            // Item 4: install the matmul arithmetic alongside the fingerprint,
            // from the SAME clamped compile options that were just rendered
            // into it. Emitted unconditionally for the reason the fingerprint
            // is: an absent call is indistinguishable from a build predating
            // the feature, so a default build must still say so explicitly.
            {
                use crate::{Bf16Rounding, MatmulMode, MATMUL_MODE_EXPLICIT};
                let mm = self.compile_options.matmul.clamped();
                let mode = match mm.mode {
                    MatmulMode::Tf32 => 0i64,
                    MatmulMode::Bf16 => 1,
                    MatmulMode::F32 => 2,
                };
                // An explicit `--matmul-mode` is the program's arithmetic: the
                // flag bit tells the runtime not to apply its environment
                // overrides. A default build emits the same constant as before.
                let mode = if mm.mode_explicit { mode | MATMUL_MODE_EXPLICIT } else { mode };
                let round = match mm.bf16_rounding {
                    Bf16Rounding::Rne => 0i64,
                    Bf16Rounding::Sr => 1,
                };
                let b = |v: bool| if v { 1i64 } else { 0 };
                let args = [
                    builder.ins().iconst(cl_types::I64, mode),
                    builder.ins().iconst(cl_types::I64, round),
                    builder.ins().f64const(mm.bf16_min_ratio),
                    builder.ins().iconst(cl_types::I64, b(mm.bf16_cast_cache)),
                    builder.ins().iconst(cl_types::I64, b(mm.bf16_lt)),
                    builder
                        .ins()
                        .iconst(cl_types::I64, mm.bf16_lt_workspace_mib as i64),
                    builder.ins().iconst(cl_types::I64, b(mm.bf16_lt_tune)),
                ];
                self.compile_call_by_name(&mut builder, "nsl_set_matmul_config", &args)?;
                if self.activation_bf16 {
                    // The runtime's banner beside the math mode's, which the
                    // perfcheck harness asserts for a bf16-storage arm.
                    let bf16 = builder.ins().iconst(cl_types::I64, 3);
                    self.compile_call_by_name(&mut builder, "nsl_set_activation_storage", &[bf16])?;
                }
                // `param_dtype=`: the parameter-storage banner, which the
                // perfcheck harness asserts for a bf16-parameter arm.
                if let Some(code) = self
                    .param_storage
                    .and_then(crate::stmt_train::config::param_storage_wire)
                {
                    let code = builder.ins().iconst(cl_types::I64, code);
                    self.compile_call_by_name(&mut builder, "nsl_set_param_storage", &[code])?;
                }
                // Low-precision projection GEMMs (`fp8`, `mxfp8`, `nvfp4`):
                // declare the exact wire format to the runtime at startup.
                if let Some(wire_code) = self.program_declared_gemm_dtype(stmts).and_then(|g| {
                    use nsl_semantic::train_config::GemmDtype;
                    match g {
                        GemmDtype::Bf16 => None,
                        GemmDtype::Mxfp8 => Some(nsl_abi::wire::gemm_dtype::MXFP8),
                        GemmDtype::Fp8 => Some(nsl_abi::wire::gemm_dtype::FP8),
                        GemmDtype::Nvfp4 => Some(nsl_abi::wire::gemm_dtype::NVFP4),
                    }
                }) {
                    let code = builder.ins().iconst(cl_types::I64, wire_code);
                    self.compile_call_by_name(&mut builder, "nsl_set_gemm_dtype", &[code])?;
                }
            }

            // M46: Set global deterministic mode flag + seed RNG at program
            // start. P0 certification: --seed overrides the historical 42
            // and also seeds NON-deterministic runs (distinct reproducible
            // inits for multi-seed campaigns; device bit-reproducibility
            // still requires --deterministic).
            if self.compile_options.determinism.enabled {
                let one = builder.ins().iconst(cl_types::I64, 1);
                self.compile_call_by_name(&mut builder, "nsl_set_deterministic", &[one])?;
                let seed_val = self.compile_options.determinism.seed.unwrap_or(42);
                let seed = builder.ins().iconst(cl_types::I64, seed_val as i64);
                self.compile_call_by_name(&mut builder, "nsl_rng_seed", &[seed])?;
            } else if let Some(seed_val) = self.compile_options.determinism.seed {
                let seed = builder.ins().iconst(cl_types::I64, seed_val as i64);
                self.compile_call_by_name(&mut builder, "nsl_rng_seed", &[seed])?;
            }

            if self.compile_options.diagnostics.trace_ops {
                self.compile_call_by_name(&mut builder, "nsl_trace_init", &[])?;
            }

            // Register custom dtypes before user code runs
            self.emit_dtype_registration(&mut builder, stmts)?;

            // M36: Initialize GPU memory slab if the planner computed a layout
            let slab_ptr_var = if let Some(ref plan) = self.memory.slab_plan {
                if plan.total_bytes > 0 {
                    let total = builder.ins().iconst(cl_types::I64, plan.total_bytes as i64);
                    let slab_ptr =
                        self.compile_call_by_name(&mut builder, "nsl_gpu_slab_init", &[total])?;
                    // Store slab_ptr in a variable for slab_offset calls
                    let var = builder.declare_var(cl_types::I64);
                    builder.def_var(var, slab_ptr);
                    state.slab_ptr_var = Some(var);
                    Some(var)
                } else {
                    None
                }
            } else {
                None
            };

            self.open_owned_slots(&mut builder, &mut state, &top_level);
            state.number_names = self.number_names(&[], &top_level);
            for &stmt in &top_level {
                self.compile_stmt(&mut builder, &mut state, stmt)?;
            }
            if runs_main_fn {
                self.run_fn_main(&mut builder)?;
            }

            let current = state.current_block.unwrap_or(entry);
            if !crate::types::is_block_filled(&builder, current) {
                // Stop and free any DataLoaders before implicit main() return
                self.teardown_dataloaders(&mut builder, &mut state);
                // Top-level `let`-bound tensors: main is a function body like
                // any other — without this sweep every script-scope tensor
                // (inputs, the last loop iteration's activations) strands.
                // Runs after loader teardown (its frees poison batch-derived
                // boxes, so the sweep's free_if_valid no-ops on them) and
                // before slab destroy (slab-managed tensors must be freed
                // while the slab is alive).
                self.emit_return_local_sweep(&mut builder, &mut state);
                self.free_owned(&mut builder, &state, None)?;
                // M36: Destroy GPU memory slab before exit
                if slab_ptr_var.is_some() {
                    let _ = self.compile_call_by_name(&mut builder, "nsl_gpu_slab_destroy", &[]);
                }
                let _ = self.compile_call_by_name(&mut builder, "nsl_cuda_shutdown", &[]);
                if self.compile_options.diagnostics.trace_ops {
                    self.compile_call_by_name(&mut builder, "nsl_trace_flush", &[])?;
                }
                self.compile_call_by_name(&mut builder, "nsl_error_abort_if_uncaught", &[])?;
                let zero = builder.ins().iconst(cl_types::I32, 0);
                builder.ins().return_(&[zero]);
            }

            builder.finalize(self.module.target_config());
        }

        self.record_ir(format_args!("main"), &ctx.func);

        self.module
            .define_function(main_id, &mut ctx)
            // Debug-format: Display for ModuleError::Compilation(Verifier(..))
            // is just "Verifier errors", swallowing the per-instruction list
            // that makes these actionable.
            .map_err(|e| CodegenError::new(format!("failed to define main: {e:?}")))?;
        // Item 7 (`--fuse-wgrad-accum`): every train block in this program has
        // been lowered by now, so "did the flag do anything ANYWHERE" is
        // finally decidable. Deliberately after `define_function` rather than
        // before it — a compile that is going to fail for a real reason should
        // fail with that reason, not with an optimization-admission note.
        self.finish_wgrad_admission()?;
        Ok(())
    }

    /// Compile a test-dispatch main() that reads `--run <name>` from argv and
    /// calls the corresponding @test function. Used by `nsl test`.
    pub fn compile_test_main(&mut self) -> Result<(), CodegenError> {
        self.compile_test_main_subset(None)
    }

    /// Compile a test-dispatch main() covering either all registered `@test`
    /// functions (`subset = None`) or only those listed in `subset`.
    pub fn compile_test_main_subset(
        &mut self,
        subset: Option<&[String]>,
    ) -> Result<(), CodegenError> {
        let test_fns: Vec<String> = match subset {
            Some(allowed) => self
                .registry
                .test_fns
                .iter()
                .filter(|name| allowed.iter().any(|a| a == *name))
                .cloned()
                .collect(),
            None => self.registry.test_fns.clone(),
        };
        if test_fns.is_empty() {
            return Err(CodegenError::new("no @test functions found".to_string()));
        }

        // Ensure test function name strings are in the string pool
        let run_flag = "--run".to_string();
        self.intern_string(&run_flag)?;
        for name in &test_fns {
            self.intern_string(name)?;
        }

        let mut sig = self.module.make_signature();
        sig.call_conv = self.call_conv;
        sig.params.push(AbiParam::new(cl_types::I32)); // argc
        sig.params.push(AbiParam::new(cl_types::I64)); // argv
        sig.returns.push(AbiParam::new(cl_types::I32));

        let main_id = self
            .module
            .declare_function("main", Linkage::Export, &sig)
            .map_err(|e| CodegenError::new(format!("failed to declare main: {e}")))?;

        let mut ctx = Context::for_function(Function::with_name_signature(
            UserFuncName::user(0, self.next_func_index()),
            sig,
        ));
        let mut fn_builder_ctx = FunctionBuilderContext::new();

        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fn_builder_ctx);

            let entry = builder.create_block();
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);
            builder.seal_block(entry);

            // Initialize args
            let argc_val = builder.block_params(entry)[0];
            let argv_val = builder.block_params(entry)[1];
            let init_id = self.registry.runtime_fns["nsl_args_init"].0;
            let init_ref = self.module.declare_func_in_func(init_id, builder.func);
            builder.ins().call(init_ref, &[argc_val, argv_val]);

            // Get args list
            let args_id = self.registry.runtime_fns["nsl_args"].0;
            let args_ref = self.module.declare_func_in_func(args_id, builder.func);
            let args_call = builder.ins().call(args_ref, &[]);
            let args_list = builder.inst_results(args_call)[0];

            // Get list length
            let len_id = self.registry.runtime_fns["nsl_list_len"].0;
            let len_ref = self.module.declare_func_in_func(len_id, builder.func);
            let len_call = builder.ins().call(len_ref, &[args_list]);
            let args_len = builder.inst_results(len_call)[0];

            // Check argc >= 3 (program, --run, test_name)
            let three = builder.ins().iconst(cl_types::I64, 3);
            let has_args = builder.ins().icmp(
                cranelift_codegen::ir::condcodes::IntCC::SignedGreaterThanOrEqual,
                args_len,
                three,
            );

            let dispatch_block = builder.create_block();
            let exit_one_block = builder.create_block();

            builder
                .ins()
                .brif(has_args, dispatch_block, &[], exit_one_block, &[]);

            // exit(1) block — no --run flag
            builder.switch_to_block(exit_one_block);
            builder.seal_block(exit_one_block);
            let one = builder.ins().iconst(cl_types::I32, 1);
            builder.ins().return_(&[one]);

            // Dispatch block: check argv[1] == "--run"
            builder.switch_to_block(dispatch_block);
            builder.seal_block(dispatch_block);

            let get_id = self.registry.runtime_fns["nsl_list_get"].0;
            let get_ref = self.module.declare_func_in_func(get_id, builder.func);
            let eq_id = self.registry.runtime_fns["nsl_str_eq"].0;
            let eq_ref = self.module.declare_func_in_func(eq_id, builder.func);

            // argv[1]
            let idx1 = builder.ins().iconst(cl_types::I64, 1);
            let get_call1 = builder.ins().call(get_ref, &[args_list, idx1]);
            let arg1 = builder.inst_results(get_call1)[0];

            // "--run" string constant
            let run_data_id = self.string_pool[&run_flag];
            let run_gv = self.module.declare_data_in_func(run_data_id, builder.func);
            let run_ptr = builder.ins().symbol_value(cl_types::I64, run_gv);

            let eq_call = builder.ins().call(eq_ref, &[arg1, run_ptr]);
            let is_run = builder.inst_results(eq_call)[0];
            let zero_i64 = builder.ins().iconst(cl_types::I64, 0);
            let run_check = builder.ins().icmp(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                is_run,
                zero_i64,
            );

            let name_check_block = builder.create_block();
            let exit_one_block2 = builder.create_block();

            builder
                .ins()
                .brif(run_check, name_check_block, &[], exit_one_block2, &[]);

            builder.switch_to_block(exit_one_block2);
            builder.seal_block(exit_one_block2);
            let one2 = builder.ins().iconst(cl_types::I32, 1);
            builder.ins().return_(&[one2]);

            // Name check block: get argv[2] and match against test names
            builder.switch_to_block(name_check_block);
            builder.seal_block(name_check_block);

            let idx2 = builder.ins().iconst(cl_types::I64, 2);
            let get_call2 = builder.ins().call(get_ref, &[args_list, idx2]);
            let arg2 = builder.inst_results(get_call2)[0];

            // Build chain: if arg2 == "test_name" { call test_name(); return 0; }
            let exit_fail_block = builder.create_block();

            for (i, test_name) in test_fns.iter().enumerate() {
                let match_block = builder.create_block();
                let next_block = if i + 1 < test_fns.len() {
                    builder.create_block()
                } else {
                    exit_fail_block
                };

                // Compare arg2 with test_name string constant
                let name_data_id = self.string_pool[test_name];
                let name_gv = self.module.declare_data_in_func(name_data_id, builder.func);
                let name_ptr = builder.ins().symbol_value(cl_types::I64, name_gv);
                let eq_ref2 = self.module.declare_func_in_func(eq_id, builder.func);
                let eq_call2 = builder.ins().call(eq_ref2, &[arg2, name_ptr]);
                let is_match = builder.inst_results(eq_call2)[0];
                let zero2 = builder.ins().iconst(cl_types::I64, 0);
                let match_check = builder.ins().icmp(
                    cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                    is_match,
                    zero2,
                );

                builder
                    .ins()
                    .brif(match_check, match_block, &[], next_block, &[]);

                // Match block: call the test function and return 0
                builder.switch_to_block(match_block);
                builder.seal_block(match_block);

                let (func_id, _) = &self.registry.functions[test_name];
                let fn_ref = self.module.declare_func_in_func(*func_id, builder.func);
                builder.ins().call(fn_ref, &[]);
                let abort_id = self.registry.runtime_fns["nsl_error_abort_if_uncaught"].0;
                let abort_ref = self.module.declare_func_in_func(abort_id, builder.func);
                builder.ins().call(abort_ref, &[]);
                let zero_ret = builder.ins().iconst(cl_types::I32, 0);
                builder.ins().return_(&[zero_ret]);

                if i + 1 < test_fns.len() {
                    builder.switch_to_block(next_block);
                    builder.seal_block(next_block);
                }
            }

            // No match — exit with code 2
            builder.switch_to_block(exit_fail_block);
            builder.seal_block(exit_fail_block);
            let two = builder.ins().iconst(cl_types::I32, 2);
            builder.ins().return_(&[two]);

            builder.finalize(self.module.target_config());
        }

        self.record_ir(format_args!("main (test dispatch)"), &ctx.func);

        self.module
            .define_function(main_id, &mut ctx)
            .map_err(|e| CodegenError::new(format!("failed to define test main: {e}")))?;
        Ok(())
    }

    /// B.3 Task 5.6: emit `nsl_wrga_register_fused_ptx(handle, ptx_ptr,
    /// ptx_len, name_ptr, name_len)` calls at program start, one per unique
    /// fused-LoRA kernel in `self.fused_ptx_kernels`.  The handle assigned
    /// here MUST match the one embedded in each rewritten adapter Call —
    /// both sides sort by the same `(m, n, k, rank, target_sm)` tuple used
    /// by the AST rewrite's `fused_kernel_order`.
    ///
    /// No-op when the map is empty (non-WRGA compiles or non-sm_80 targets).
    fn emit_fused_ptx_registration(
        &mut self,
        builder: &mut FunctionBuilder,
    ) -> Result<(), CodegenError> {
        if self.fused_ptx_kernels.is_empty()
            && self.fused_gatedlora_ptx_kernels.is_empty()
            && self.fused_ia3_ptx_kernels.is_empty()
        {
            return Ok(());
        }

        // Deterministic order — must match wrga_adapter_rewrite's
        // `fused_kernel_order` (sorted by the same key tuple).
        let mut order: Vec<(crate::wrga_fused_ptx::LoraKernelKey, String)> = self
            .fused_ptx_kernels
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        order.sort_by_key(|(k, _)| (k.m, k.n, k.k, k.rank, k.target_sm));

        // B.3.1 Task 5.0.c: GatedLoRA kernels get handles starting at
        // lora_count so there is no overlap with LoRA handles.  Must match
        // the offset baked into each GatedLoRA call site by
        // `synthesize_gatedlora_fused_call`.
        let lora_count = order.len();
        let mut gl_order: Vec<(crate::wrga_fused_ptx::LoraKernelKey, String)> = self
            .fused_gatedlora_ptx_kernels
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        gl_order.sort_by_key(|(k, _)| (k.m, k.n, k.k, k.rank, k.target_sm));

        // IA³ kernels follow the gated-LoRA ones, the offset
        // `wrga_adapter_rewrite::ia3_kernel_handle` bakes into each call.
        let gl_count = gl_order.len();
        let mut ia3_order: Vec<(crate::wrga_fused_ptx::LoraKernelKey, String)> = self
            .fused_ia3_ptx_kernels
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        ia3_order.sort_by_key(|(k, _)| (k.m, k.n, k.k, k.rank, k.target_sm));

        let register_id = self.registry.runtime_fns["nsl_wrga_register_fused_ptx"].0;
        let register_ref = self
            .module
            .declare_func_in_func(register_id, builder.func);

        /// Emit one `nsl_wrga_register_fused_ptx` call.
        ///
        /// `tag` is `"lora"` or `"gatedlora"` — used in the Cranelift data
        /// symbol names so that LoRA and GatedLoRA symbols are distinct
        /// (Cranelift rejects duplicate data-section symbol names).
        fn emit_one_registration(
            module: &mut cranelift_object::ObjectModule,
            builder: &mut FunctionBuilder<'_>,
            register_ref: cranelift_codegen::ir::FuncRef,
            handle: usize,
            key: &crate::wrga_fused_ptx::LoraKernelKey,
            ptx: &str,
            kernel_name: &str,
            tag: &str,
        ) -> Result<(), CodegenError> {
            // PTX bytes + null terminator (cudarc's load_ptx needs a C string).
            let mut ptx_bytes = ptx.as_bytes().to_vec();
            ptx_bytes.push(0);
            let ptx_len = (ptx_bytes.len() - 1) as i64; // length excludes NUL
            let ptx_label = format!(
                "__nsl_wrga_{}_ptx_m{}n{}k{}r{}sm{}",
                tag, key.m, key.n, key.k, key.rank, key.target_sm
            );
            let ptx_data_id = module
                .declare_data(&ptx_label, cranelift_module::Linkage::Local, false, false)
                .map_err(|e| {
                    CodegenError::new(format!(
                        "failed to declare fused-PTX data '{ptx_label}': {e}"
                    ))
                })?;
            let mut ptx_desc = cranelift_module::DataDescription::new();
            ptx_desc.define(ptx_bytes.into_boxed_slice());
            module
                .define_data(ptx_data_id, &ptx_desc)
                .map_err(|e| {
                    CodegenError::new(format!(
                        "failed to define fused-PTX data '{ptx_label}': {e}"
                    ))
                })?;

            let name_len = kernel_name.len() as i64;
            let mut name_bytes = kernel_name.as_bytes().to_vec();
            name_bytes.push(0);
            let name_label = format!(
                "__nsl_wrga_{}_name_m{}n{}k{}r{}sm{}",
                tag, key.m, key.n, key.k, key.rank, key.target_sm
            );
            let name_data_id = module
                .declare_data(&name_label, cranelift_module::Linkage::Local, false, false)
                .map_err(|e| {
                    CodegenError::new(format!(
                        "failed to declare fused-PTX name data '{name_label}': {e}"
                    ))
                })?;
            let mut name_desc = cranelift_module::DataDescription::new();
            name_desc.define(name_bytes.into_boxed_slice());
            module
                .define_data(name_data_id, &name_desc)
                .map_err(|e| {
                    CodegenError::new(format!(
                        "failed to define fused-PTX name data '{name_label}': {e}"
                    ))
                })?;

            // Emit the call: nsl_wrga_register_fused_ptx(handle, ptx_ptr,
            //   ptx_len, name_ptr, name_len)
            let ptx_gv = module.declare_data_in_func(ptx_data_id, builder.func);
            let ptx_ptr = builder.ins().symbol_value(cl_types::I64, ptx_gv);
            let name_gv = module.declare_data_in_func(name_data_id, builder.func);
            let name_ptr = builder.ins().symbol_value(cl_types::I64, name_gv);
            let handle_val = builder.ins().iconst(cl_types::I64, handle as i64);
            let ptx_len_val = builder.ins().iconst(cl_types::I64, ptx_len);
            let name_len_val = builder.ins().iconst(cl_types::I64, name_len);
            builder.ins().call(
                register_ref,
                &[handle_val, ptx_ptr, ptx_len_val, name_ptr, name_len_val],
            );
            Ok(())
        }

        // ── LoRA kernels (handles 0..lora_count) ─────────────────────────
        for (handle, (key, ptx)) in order.into_iter().enumerate() {
            // Kernel entry symbol name — must match `.visible .entry` in PTX.
            let kernel_name = format!(
                "nsl_wrga_fused_lora_m{}n{}k{}r{}",
                key.m, key.n, key.k, key.rank
            );
            emit_one_registration(
                &mut self.module,
                builder,
                register_ref,
                handle,
                &key,
                &ptx,
                &kernel_name,
                "fused_lora",
            )?;
        }

        // ── GatedLoRA kernels (handles lora_count..lora_count+gl_count) ──
        for (gl_idx, (key, ptx)) in gl_order.into_iter().enumerate() {
            // Kernel entry symbol name — must match `.visible .entry` in PTX
            // emitted by `synthesize_fused_gatedlora_ptx`.
            let kernel_name = format!(
                "nsl_wrga_fused_gatedlora_m{}n{}k{}r{}",
                key.m, key.n, key.k, key.rank
            );
            emit_one_registration(
                &mut self.module,
                builder,
                register_ref,
                lora_count + gl_idx,
                &key,
                &ptx,
                &kernel_name,
                "fused_gatedlora",
            )?;
        }

        // ── IA³ kernels (handles after the LoRA and gated-LoRA ones) ─────
        for (idx, (key, ptx)) in ia3_order.into_iter().enumerate() {
            // Must match the entry name `synthesize_fused_ia3_ptx` emits.
            let kernel_name = format!("nsl_wrga_fused_ia3_m{}n{}k{}", key.m, key.n, key.k);
            emit_one_registration(
                &mut self.module,
                builder,
                register_ref,
                lora_count + gl_count + idx,
                &key,
                &ptx,
                &kernel_name,
                "fused_ia3",
            )?;
        }

        Ok(())
    }

    /// M39b: Apply vmap AST transformations to produce batched function variants.
    ///
    /// For each function with a @vmap config, clones the FnDef, runs the
    /// VmapTransformer, and returns full [`VmapResult`]s (batched FnDef +
    /// batched name + matmul rewrites).
    /// Must be called before compile_user_functions().
    pub fn apply_vmap_transforms(
        &mut self,
        module: &nsl_ast::Module,
    ) -> Result<Vec<crate::vmap::VmapResult>, CodegenError> {
        let mut results = Vec::new();
        let mut targets = Vec::new();

        for &stmt in module.stmts() {
            let fn_def = match *self.arena.stmt_kind(stmt) {
                StmtKind::FnDef(ref f) => Some(f),
                StmtKind::Decorated { stmt, .. } => {
                    if let StmtKind::FnDef(ref f) = *self.arena.stmt_kind(stmt) {
                        Some(f)
                    } else {
                        None
                    }
                }
                _ => None,
            };

            if let Some(fn_def) = fn_def {
                let name = self.resolve_sym(fn_def.name).to_string();
                if let Some(config) = self.features.vmap_configs.get(&name).cloned() {
                    targets.push((name, fn_def.clone(), config));
                }
            }
        }

        if targets.is_empty() {
            return Ok(results);
        }

        let interner = self.interner;
        let type_map = self.type_map;
        let arena = self.arena.to_mut();
        for (name, fn_def, config) in targets {
            let listed = |e: ExprId, a: &AstArena| {
                use nsl_semantic::types::Type;
                matches!(
                    type_map
                        .get(&a.expr_id(e))
                        .unwrap_or(&Type::Unknown)
                        .strip_borrow(),
                    Type::List(_) | Type::Tuple(_)
                )
            };
            let mut transformer = crate::vmap::VmapTransformer::new(arena, interner, &config);
            transformer.listed = Some(&listed);
            let result = transformer
                .transform(&fn_def)
                .map_err(|e| CodegenError::new(format!("`{name}`: {e}")).with_span(e.span()))?;
            results.push(result);
        }

        Ok(results)
    }

    /// M39b: Register batched function variants produced by [`apply_vmap_transforms`].
    ///
    /// For each `VmapResult`, declares the batched function in the Cranelift module
    /// (using the original function's signature), records the original→batched name
    /// mapping, and stores matmul rewrite targets.
    ///
    /// Body compilation is deferred — the functions are declared (have a `FuncId`)
    /// but their bodies are not yet compiled.  Call-site dispatch will fall back to
    /// the original function if the batched variant has no compiled body.
    pub fn register_batched_functions(&mut self, results: &[crate::vmap::VmapResult]) {
        for result in results {
            let batched_name = &result.batched_name;
            let original_name = batched_name.trim_end_matches("_batched");

            if let Some((_, sig)) = self.registry.functions.get(original_name) {
                let sig_clone = sig.clone();
                let mangled = super::mangle_name(&self.module_prefix, batched_name);
                match self
                    .module
                    .declare_function(&mangled, Linkage::Local, &sig_clone)
                {
                    Ok(func_id) => {
                        self.registry
                            .functions
                            .insert(batched_name.clone(), (func_id, sig_clone));
                        self.vmap
                            .batched_fn_names
                            .insert(original_name.to_string(), batched_name.clone());
                    }
                    Err(e) => {
                        nsl_log::nsl_log!(ERROR, "nsl", "[nsl] vmap: failed to declare '{}': {}", batched_name, e);
                    }
                }
            }

            // Store matmul rewrites for later use during call-site dispatch
            for (node_id, target) in &result.matmul_rewrites {
                self.vmap.matmul_rewrites.insert(*node_id, target.clone());
            }
        }
    }

    /// M39c: Compile batched function bodies using name_override to bypass
    /// the placeholder Symbol in fn_def.name.
    ///
    /// For each VmapResult whose batched function has been declared (present in
    /// `self.registry.functions`), compiles the batched FnDef body via
    /// `compile_fn_def_named`. Failures are non-fatal — the original function
    /// still works via dispatch fallback.
    pub fn compile_batched_functions(
        &mut self,
        results: &[crate::vmap::VmapResult],
    ) -> Result<(), CodegenError> {
        for result in results {
            let batched_name = &result.batched_name;
            // Only compile if the function was successfully declared during registration
            if self.registry.functions.contains_key(batched_name) {
                match self.compile_fn_def_named(&result.batched_fn, Some(batched_name)) {
                    Ok(()) => {}
                    Err(e) => {
                        nsl_log::nsl_log!(ERROR, "nsl", 
                            "[nsl] vmap: failed to compile batched variant '{}': {}",
                            batched_name, e
                        );
                        // Non-fatal — original function still works via dispatch fallback
                    }
                }
            }
        }
        Ok(())
    }

    /// Resolve the program-wide projection-GEMM operand format declared by
    /// top-level `train(..., gemm_dtype=...)` blocks, falling back to
    /// `GemmDtype::Mxfp8` when `self.gemm_mxfp8` was activated via env.
    fn program_declared_gemm_dtype(
        &self,
        stmts: &[StmtId],
    ) -> Option<nsl_semantic::train_config::GemmDtype> {
        use nsl_ast::expr::ExprKind;
        use nsl_semantic::train_config::GemmDtype;
        for &stmt in stmts {
            let inner = match *self.arena.stmt_kind(stmt) {
                StmtKind::Decorated { stmt: inner, .. } => self.arena.stmt_kind(inner),
                ref other => other,
            };
            if let StmtKind::TrainBlock(tb) = inner {
                for arg in self.arena.args(tb.config) {
                    if let Some(name) = arg.name
                        && self.resolve_sym(name) == "gemm_dtype"
                        && let ExprKind::StringLiteral(s) = *self.arena.expr_kind(arg.value)
                    {
                        match self.arena.str(s) {
                            "fp8" => return Some(GemmDtype::Fp8),
                            "mxfp8" => return Some(GemmDtype::Mxfp8),
                            "nvfp4" => return Some(GemmDtype::Nvfp4),
                            "bf16" => return Some(GemmDtype::Bf16),
                            _ => {}
                        }
                    }
                }
            }
        }
        if self.gemm_mxfp8 {
            Some(GemmDtype::Mxfp8)
        } else {
            None
        }
    }

    pub(crate) fn runs_fn_main(&self, stmts: &[StmtId], top_level: &[StmtId]) -> Result<bool, CodegenError> {
        if self.compile_options.export.shared_lib {
            return Ok(false);
        }
        let own_main = |&s: &StmtId| matches!(*self.arena.stmt_kind(undecorated(&self.arena, s)), StmtKind::FnDef(ref f) if self.resolve_sym(f.name) == "main");
        let own = stmts.iter().any(own_main);
        let named = stmts.iter().filter(|s| !own_main(s)).any(|&s| self.refers_to_main(s));
        if (top_level.is_empty() && (own || stmts.iter().any(|&s| self.imports_main(s))))
            || (own && !named && top_level.iter().all(|&s| is_binding_only(&self.arena, s)))
        {
            return Ok(true);
        }
        if own && !named && !top_level.is_empty() {
            return Err(CodegenError::new(
                "`fn main` is never called: a program with statements outside its definitions runs \
                 those, not `main`. Call `main()` from them, or move them into `main`",
            ));
        }
        Ok(false)
    }

    /// Call `fn main()`, if the program has one.
    pub(crate) fn run_fn_main(&mut self, builder: &mut FunctionBuilder) -> Result<(), CodegenError> {
        if let Some((_, sig)) = self.registry.functions.get("main") {
            if !sig.params.is_empty() {
                return Err(CodegenError::new(
                    "nothing calls `fn main`: the program has no statements of its own, and `main` takes arguments",
                ));
            }
            self.compile_call_by_name(builder, "main", &[])?;
        }
        Ok(())
    }

    /// Whether `stmt` is a `from .. import` that binds the name `main`.
    fn imports_main(&self, stmt: StmtId) -> bool {
        let StmtKind::FromImport(ref import) = *self.arena.stmt_kind(stmt) else {
            return false;
        };
        let ImportItems::Named(items) = import.items else {
            return false;
        };
        self.arena.import_items(items).iter().any(|item| self.resolve_sym(item.alias.unwrap_or(item.name)) == "main")
    }

    /// Whether any expression in `stmt`, at any depth, names `main`.
    fn refers_to_main(&self, stmt: StmtId) -> bool {
        struct Names<'a, 'b> {
            compiler: &'a Compiler<'b>,
            found: bool,
        }
        impl Visitor for Names<'_, '_> {
            fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
                match *arena.expr_kind(expr) {
                    ExprKind::Ident(sym) if self.compiler.resolve_sym(sym) == "main" => self.found = true,
                    _ => walk_expr(self, arena, expr),
                }
            }
        }
        let mut names = Names { compiler: self, found: false };
        names.visit_stmt(&self.arena, stmt);
        names.found
    }
}

fn undecorated(arena: &AstArena, stmt: StmtId) -> StmtId {
    match *arena.stmt_kind(stmt) {
        StmtKind::Decorated { stmt, .. } => undecorated(arena, stmt),
        _ => stmt,
    }
}

/// A statement that only makes a name: a `const`, or a decorated definition.
fn is_binding_only(arena: &AstArena, stmt: StmtId) -> bool {
    matches!(
        *arena.stmt_kind(undecorated(arena, stmt)),
        StmtKind::VarDecl { is_const: true, .. }
            | StmtKind::FnDef(_)
            | StmtKind::StructDef(_)
            | StmtKind::ModelDef(_)
            | StmtKind::EnumDef(_)
    )
}
