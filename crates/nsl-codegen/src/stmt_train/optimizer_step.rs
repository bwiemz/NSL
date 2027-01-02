//! Sections 7e4–7g of the train block: the optimizer step. The
//! gradient-accumulation gate (`should_step`), the three step arms — the
//! WGGO mode-table dispatch, the FASE-deferred fused step, and the stdlib
//! per-parameter loop (with Muon's batched Newton-Schulz call ahead of it)
//! — the ZeRO gradient reduce before and the parameter sync after, and the
//! post-optimizer cleanup that zeroes the accumulation buffers or frees the
//! direct gradients.
//!
//! Moved out of `compile_train_block_inner` byte-for-byte (roadmap A1):
//! 986 lines, thirty-two inputs ([`OptimizerStepInputs`]), no escaping
//! binding. The train-block CLIF snapshots (`tests/train_clif_snapshots.rs`)
//! pin the emitted step on every fixture (the accumulation gate on the
//! `*_accum` variants, the FASE arm on the `*_fase` ones, the stdlib loop
//! everywhere else); the refusal texts are found by the CLI composition
//! gate's wholesale sweep of `crates/nsl-codegen/src`.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::{FunctionBuilder, Variable};

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::stmt_train::emit_state::EmitState;
use crate::stmt_train::plan::TrainPlan;

/// Every binding of `compile_train_block_inner` the optimizer step reads;
/// names are the driver's.
pub(crate) struct OptimizerStepInputs<'a> {
    /// The block's planning-time facts (roadmap A1, TrainPlan step 1).
    pub(crate) plan: &'a TrainPlan,
    /// The setup handles (roadmap A1, TrainPlan step 3).
    pub(crate) emit: &'a EmitState,
    pub(crate) fase_hook_active: bool,
    /// The direct gradient list (a null sentinel when the FASE hook consumed them).
    pub(crate) grads_list: Value,
    /// Computed once before the accumulation loop; read at the gate.
    pub(crate) should_step_var: Variable,
}

impl Compiler<'_> {
    /// Emit `m_partial += accum_scale * grad` for a single parameter
    /// (shared by core FullBuffer accumulation and FASE Deferred accumulation).
    pub(crate) fn fase_emit_accumulate(
        &mut self,
        builder: &mut FunctionBuilder,
        m_partial_ptr: Value,
        grad_ptr: Value,
        accum_scale: f64,
        wrap_offload: bool,
    ) -> Result<(), crate::error::CodegenError> {
        if wrap_offload {
            let work_mp = self.compile_call_by_name(
                builder,
                "nsl_tensor_to_device_like",
                &[m_partial_ptr, grad_ptr],
            )?;
            let scale_val = builder.ins().f64const(accum_scale);
            self.compile_call_by_name(
                builder,
                "nsl_tensor_scalar_mul_add_inplace",
                &[work_mp, grad_ptr, scale_val],
            )?;
            self.compile_call_by_name(builder, "nsl_tensor_copy_data", &[m_partial_ptr, work_mp])?;
            self.compile_call_by_name(builder, "nsl_tensor_free", &[work_mp])?;
            return Ok(());
        }

        let grad_migrated =
            self.compile_call_by_name(builder, "nsl_grad_migrate_like", &[grad_ptr, m_partial_ptr])?;
        let scale_val = builder.ins().f64const(accum_scale);
        self.compile_call_by_name(
            builder,
            "nsl_tensor_scalar_mul_add_inplace",
            &[m_partial_ptr, grad_migrated, scale_val],
        )?;
        self.compile_call_by_name(builder, "nsl_tensor_free", &[grad_migrated])?;
        Ok(())
    }

    /// Emit the optimizer step (see the module header).
    pub(crate) fn emit_optimizer_step(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        inputs: OptimizerStepInputs<'_>,
    ) -> Result<(), CodegenError> {
        let OptimizerStepInputs {
            plan,
            fase_hook_active,
            grads_list,
            should_step_var,
            emit,
        } = inputs;
        let EmitState {
            accum_list,
            cpdt_precision_dtypes,
            decay_exempt_list,
            lr_var,
            step_count_var,
            mode_table_base,
            muon_route_list,
            num_params_val,
            // What this phase steps and syncs.
            optim_params: param_list,
            state_list_1,
            state_list_2,
            source_ad_hook,
            ..
        } = *emit;
        // TrainPlan step 1 (roadmap A1): the facts this phase used to receive
        // as copied fields, read from the carrier under their old names so
        // the body below is unchanged.
        let adamw_lr_value = plan.spec.adamw_lr_value;
        let lr_value = plan.spec.lr_value;
        let beta1_value = plan.spec.beta1_value;
        let beta2_value = plan.spec.beta2_value;
        let dampening_value = plan.spec.dampening_value;
        let eps_value = plan.spec.eps_value;
        let momentum_value = plan.spec.momentum_value;
        let weight_decay_value = plan.spec.weight_decay_value;
        let ns_steps_value = plan.spec.ns_steps_value;
        let nesterov_value = plan.spec.nesterov_value;
        let grad_clip = plan.spec.grad_clip;
        let csla_active = plan.spec.csla_active;
        let fase_deferred = plan.spec.fase_deferred;
        let fase_plan = plan.spec.fase_plan.clone();
        let grad_accumulation_steps = plan.schedule.grad_accumulation_steps;
        let no_decay_scope = plan.spec.no_decay_scope.clone();
        let num_state_buffers = plan.params.num_state_buffers;
        let optimizer_name = plan.spec.optimizer_name.clone();


        // 7e4. Gradient accumulation gate: only step optimizer every N batches
        let optimizer_block = builder.create_block();
        let post_optimizer_block = builder.create_block();

        if grad_accumulation_steps > 1 {
            // Reuse the already-computed should_step value (defined above).
            let should_step = builder.use_var(should_step_var);
            builder
                .ins()
                .brif(should_step, optimizer_block, &[], post_optimizer_block, &[]);

            builder.switch_to_block(optimizer_block);
            builder.seal_block(optimizer_block);
            state.current_block = Some(optimizer_block);
        } else {
            // No accumulation — always step
            builder.ins().jump(optimizer_block, &[]);
            builder.switch_to_block(optimizer_block);
            builder.seal_block(optimizer_block);
            state.current_block = Some(optimizer_block);
        }

        // NSL_PHASE_TIMING: optimizer-phase start (fires only on accumulation
        // boundaries — this block is skipped on non-step micro-batches). The
        // matching report is emitted before each of the three
        // post_optimizer_block jumps below.
        let phase_timing_opt =
            std::env::var("NSL_PHASE_TIMING").ok().as_deref() == Some("1");
        let phase_opt_t0 = if phase_timing_opt {
            self.compile_call_by_name(builder, "nsl_cuda_device_synchronize", &[])?;
            Some(self.compile_call_by_name(builder, "nsl_clock", &[])?)
        } else {
            None
        };

        // 7f. Optimizer step: for each param, call optimizer step function
        // FASE Deferred: emit fused per-parameter step; otherwise use existing path.
        //
        // FASE Codegen Phase 2: Optimizer step dispatch is at outer scope here
        // (the `if fase_deferred { Deferred loops } else { per-optimizer stdlib
        // step }` shape can't be split per-param without hoisting a runtime
        // branch through two structurally different optimizer-step emission
        // paths — the Deferred side uses `fase_emit_final_step` on m_partial,
        // the FullBuffer side dispatches to optimizer-specific stdlib functions
        // (adam_step/sgd_step/...) with different calling conventions.
        //
        // Deferring per-param optimizer dispatch to a follow-up plan. WGGO's
        // per-layer signal still influences accumulation behavior via the
        // mode-table dispatch in ga_body (Task 4b), which is the dominant
        // memory-cost decision. The optimizer step's compute cost is identical
        // between modes — only accumulation buffer shape differs.
        //
        // FASE Optim-Step Dispatch Task 5: shared locals hoisted from the
        // fallback `else` arm so the new `if let Some(mtb)` branch can
        // reference them. Cranelift DCE ensures constants unused by the
        // Deferred arm don't affect emitted code for that path.
        let opt_grads = if let Some(accum) = accum_list {
            accum
        } else {
            grads_list
        };

        // H.2: mangling convention is `{module_prefix}__{fn_name}` where
        // `module_prefix` is the dotted stdlib path with `.` -> `_`
        // (single underscore per path separator). So `nsl.optim.sgd` ->
        // `nsl_optim_sgd`, and the step fn becomes
        // `nsl_optim_sgd__sgd_step`. Pre-H.2 this site emitted
        // `nsl__optim__sgd__sgd_step` (double underscores between every
        // path part) which did not match `stdlib_loader::module_prefix_for`
        // output — `compile_entry` failed with "undefined function".
        let optimizer_fn_name = match optimizer_name.as_str() {
            "sgd" => "nsl_optim_sgd__sgd_step",
            "adam" => "nsl_optim_adam__adam_step",
            "adamw" => "nsl_optim_adamw__adamw_step",
            "lion" => "nsl_optim_lion__lion_step",
            "muon" => "nsl_optim_muon__muon_step",
            "soap" => "nsl_optim_soap__soap_step",
            _ => {
                return Err(CodegenError::new(format!(
                    "unsupported optimizer '{}' in train block",
                    optimizer_name
                )));
            }
        };

        // Check if optimizer function exists, try fallback name patterns
        let opt_fn = if self.registry.functions.contains_key(optimizer_fn_name) {
            optimizer_fn_name.to_string()
        } else {
            // Try simpler name: e.g. "sgd_step"
            let simple = format!("{}_step", optimizer_name);
            if self.registry.functions.contains_key(&simple) {
                simple
            } else if self.registry.runtime_fns.contains_key(optimizer_fn_name) {
                optimizer_fn_name.to_string()
            } else if self.registry.runtime_fns.contains_key(&simple) {
                simple
            } else {
                // Register as runtime function so it can be resolved at link time
                optimizer_fn_name.to_string()
            }
        };

        let lr = builder.use_var(lr_var);
        let momentum_const = builder.ins().f64const(momentum_value);
        let dampening_const = builder.ins().f64const(dampening_value);
        let weight_decay_const = builder.ins().f64const(weight_decay_value);
        let nesterov_const = builder
            .ins()
            .iconst(cl_types::I8, if nesterov_value { 1 } else { 0 });
        let beta1_const = builder.ins().f64const(beta1_value);
        let beta2_const = builder.ins().f64const(beta2_value);
        let eps_const = builder.ins().f64const(eps_value);

        // M43b: ZeRO Stage 1+ — all-reduce gradients before optimizer step.
        // The rc is asserted: a mid-run collective failure (capacity -4,
        // GPU-placement refusal -5, dtype -1) must abort, not continue with
        // un-reduced gradients (review: discarded rc -> silent wrong train).
        // P3 ZeRO-3: stage 3 reduces PER LAYER GROUP inside the (csla)
        // window backward — the monolithic all-param reduce here would run
        // on the window's already-nulled accum slots, so it is stages 1/2
        // only.
        let zero_enabled = self.features.zero_stage.filter(|&s| s >= 1).is_some();
        let zero_monolithic =
            self.features.zero_stage.filter(|&s| (1..=2).contains(&s)).is_some();
        if zero_monolithic {
            let rc = self.compile_call_by_name(
                builder,
                "nsl_zero_reduce_grads",
                &[opt_grads, num_params_val],
            )?;
            let z = builder.ins().iconst(cl_types::I64, 0);
            let ok = builder.ins().icmp(IntCC::Equal, rc, z);
            let m = "nsl: ZeRO gradient reduction failed (see message above) — aborting";
            self.intern_string(m)?;
            let mp = self.compile_string_literal(builder, m)?;
            self.compile_call_by_name(builder, "nsl_assert", &[ok, mp])?;
        }

        // Global-norm clip of an accumulated window that the two-phase clip
        // does not own (a FullBuffer plan). The buffers hold the window
        // mean, which is the gradient `clip_grad_norm` is defined on; the
        // per-micro-batch clip in the driver is skipped for these plans.
        if grad_accumulation_steps > 1
            && !fase_plan.two_phase_clip
            && grad_clip < f64::MAX
            && self.param_storage != Some(nsl_semantic::train_config::ParamDtype::Os4)
            && let Some(accum) = accum_list
        {
            let max_norm_val = builder.ins().f64const(grad_clip);
            self.compile_call_by_name(builder, "nsl_clip_grad_norm", &[accum, max_norm_val])?;
        }

        // `param_dtype=`: the bf16 parameters are stepped only by the fused
        // multi-tensor AdamW launch (the runtime routes each stored
        // parameter to the kernel of its storage); `param_dtype="os4"` steps
        // through its own zero-master PrecondQMCAdamW / PrecondQMCMuonHybrid
        // entry point (`nsl_os4_opt_step`).
        let param_storage = self
            .param_storage
            .filter(|p| *p != nsl_semantic::train_config::ParamDtype::F32);
        if param_storage == Some(nsl_semantic::train_config::ParamDtype::Os4) {
            if mode_table_base.is_some()
                || csla_active
                || zero_enabled
                || !matches!(optimizer_name.as_str(), "adamw" | "adam" | "muon")
            {
                return Err(CodegenError::new(format!(
                    "param_dtype=\"os4\" supports AdamW, Adam, or Muon on a single GPU without \
                     sharded, layerwise, or per-layer WGGO optimizer overrides (got optimizer \
                     '{optimizer_name}')"
                )));
            }
            let is_muon = optimizer_name == "muon";
            let ns_steps_i64 = if is_muon {
                let n = ns_steps_value.round() as i64;
                if n < 1 {
                    return Err(CodegenError::new(format!(
                        "param_dtype=\"os4\" with Muon requires ns_steps >= 1 (got {ns_steps_value})"
                    )));
                }
                n
            } else {
                5
            };
            let opt_kind_v = builder.ins().iconst(cl_types::I64, i64::from(is_muon));
            let (lr_adamw, lr_muon_v) = if is_muon {
                let ratio = adamw_lr_value.map(|a| a / lr_value).unwrap_or(1.0);
                let ratio_c = builder.ins().f64const(ratio);
                let adamw_lr = builder.ins().fmul(lr, ratio_c);
                (adamw_lr, lr)
            } else {
                (lr, builder.ins().f64const(-1.0))
            };
            let wd_eff = if optimizer_name == "adam" {
                builder.ins().f64const(0.0)
            } else {
                weight_decay_const
            };
            let grad_clip_v = builder.ins().f64const(grad_clip);
            let null_zero = builder.ins().iconst(cl_types::I64, 0);
            let exempt_v = decay_exempt_list.unwrap_or(null_zero);
            let ns_steps_v = builder.ins().iconst(cl_types::I64, ns_steps_i64);
            let exempt_nr2_v = builder.ins().iconst(
                cl_types::I64,
                i64::from(no_decay_scope.exempt_non_rank2),
            );
            self.compile_call_by_name(
                builder,
                "nsl_os4_opt_step",
                &[
                    param_list,
                    null_zero,
                    lr_adamw,
                    beta1_const,
                    beta2_const,
                    eps_const,
                    wd_eff,
                    grad_clip_v,
                    lr_muon_v,
                    opt_kind_v,
                    exempt_v,
                    momentum_const,
                    ns_steps_v,
                    exempt_nr2_v,
                ],
            )?;
            if let Some(t0) = phase_opt_t0 {
                self.compile_call_by_name(builder, "nsl_cuda_device_synchronize", &[])?;
                let t3 = self.compile_call_by_name(builder, "nsl_clock", &[])?;
                let opt = builder.ins().fsub(t3, t0);
                self.compile_call_by_name(builder, "nsl_phase_optim_report", &[opt])?;
            }
            builder.ins().jump(post_optimizer_block, &[]);
            builder.switch_to_block(post_optimizer_block);
            builder.seal_block(post_optimizer_block);
            state.current_block = Some(post_optimizer_block);
            return Ok(());
        }
        if let Some(pd) = param_storage
            && (mode_table_base.is_some() || !fase_deferred || csla_active || accum_list.is_none())
        {
            return Err(CodegenError::new(format!(
                "param_dtype=\"{}\" needs the fused multi-tensor AdamW/Adam step (FASE Deferred: AdamW or Adam, \
                 grad_accumulation >= 2, no WGGO per-layer mode table, no --layerwise-accum), which is the only \
                 optimizer path that steps bf16-stored parameters. This train block takes another. Drop \
                 param_dtype=, or train with AdamW/Adam and gradient accumulation",
                pd.as_str()
            )));
        }

        if let Some(mtb) = mode_table_base {
            // D3 v1: the unified mode-table dispatch has its own per-param
            // update kernel selection — owner-gating inside it is untested
            // territory. Refuse the composition loudly.
            if zero_enabled {
                return Err(CodegenError::new(
                    "--zero-stage is not supported with a WGGO per-param mode \
                     table yet: the sharded update gate is lowered only for \
                     the monolithic Deferred and FullBuffer optimizer arms. \
                     Drop --wggo mode overrides or --zero-stage",
                ));
            }
            self.emit_unified_optim_step_dispatch(
                builder,
                state,
                mtb,
                num_params_val,
                param_list,
                state_list_1,
                state_list_2,
                num_state_buffers,
                accum_list,
                opt_grads,
                fase_hook_active,
                step_count_var,
                &fase_plan,
                optimizer_name.as_str(),
                &opt_fn,
                lr,
                momentum_const,
                dampening_const,
                weight_decay_const,
                nesterov_const,
                beta1_const,
                beta2_const,
                eps_const,
                grad_accumulation_steps,
                grad_clip,
                cpdt_precision_dtypes,
                decay_exempt_list.map(|l| (l, no_decay_scope.exempt_non_rank2)),
            )?;

            // M43b: ZeRO Stage 1+ — all-gather updated params after optimizer step
            if zero_enabled {
                self.compile_call_by_name(builder, "nsl_zero_step", &[])?;
            }

            // Jump to post-optimizer block (merges optimizer and skip paths)
            if let Some(t0) = phase_opt_t0 {
                self.compile_call_by_name(builder, "nsl_cuda_device_synchronize", &[])?;
                let t3 = self.compile_call_by_name(builder, "nsl_clock", &[])?;
                let opt = builder.ins().fsub(t3, t0);
                self.compile_call_by_name(builder, "nsl_phase_optim_report", &[opt])?;
            }
            builder.ins().jump(post_optimizer_block, &[]);
            builder.switch_to_block(post_optimizer_block);
            builder.seal_block(post_optimizer_block);
            state.current_block = Some(post_optimizer_block);
        } else if fase_deferred {
            // CSLA (D1b): every parameter was already updated inside the
            // window backward region (per-layer groups + the epilogue group,
            // with the same bias-correction pair this site would compute) —
            // the monolithic loop below must not run on the NULL accumulator
            // slots. Emit only the pass-through to post_optimizer_block.
            if csla_active {
                if let Some(t0) = phase_opt_t0 {
                    self.compile_call_by_name(builder, "nsl_cuda_device_synchronize", &[])?;
                    let t3 = self.compile_call_by_name(builder, "nsl_clock", &[])?;
                    let opt = builder.ins().fsub(t3, t0);
                    self.compile_call_by_name(builder, "nsl_phase_optim_report", &[opt])?;
                }
                builder.ins().jump(post_optimizer_block, &[]);
                builder.switch_to_block(post_optimizer_block);
                builder.seal_block(post_optimizer_block);
                state.current_block = Some(post_optimizer_block);
            } else if let Some(accum) = accum_list {
                // ── FASE Deferred: compute bias-correction scalars once per step ──
                // opt_step = (step_count + 1) / grad_accumulation_steps
                // bc_inv = nsl_bias_correction_inv(β, opt_step)
                let sc_val = builder.use_var(step_count_var);
                let one_i64 = builder.ins().iconst(cl_types::I64, 1);
                let sc_plus_one = builder.ins().iadd(sc_val, one_i64);
                let grad_accum_const = builder.ins().iconst(cl_types::I64, grad_accumulation_steps);
                let opt_step = builder.ins().sdiv(sc_plus_one, grad_accum_const);

                let beta1_const = builder.ins().f64const(fase_plan.recipe.beta1);
                let beta2_const = builder.ins().f64const(fase_plan.recipe.beta2);
                let bc1_inv = self.compile_call_by_name(
                    builder,
                    "nsl_bias_correction_inv",
                    &[beta1_const, opt_step],
                )?;
                let bc2_inv = self.compile_call_by_name(
                    builder,
                    "nsl_bias_correction_inv",
                    &[beta2_const, opt_step],
                )?;

                // Fusion item 1 admission, shared by BOTH arms below: when
                // every param would take the fused AdamW path (exact
                // structural match, no envelopes, no ZeRO gating, no
                // offload staging), the per-param final-step loop collapses
                // into ONE multi-tensor pointer-table launch. The clip arm
                // additionally folds its Phase B pre-scale into the same
                // launch via the kernel's mp_scale argument (bit-identical
                // to scale-then-step; see nsl_kir::kernels::optim::build_fase_adamw_multi).
                // Kill-switches NSL_FASE_FUSED_STEP=0 / NSL_FASE_MULTI_STEP=0
                // (compile-time).
                let multi_scalars = if cpdt_precision_dtypes.is_none()
                    && !self.compile_options.diagnostics.training_reference
                    && std::env::var("NSL_FASE_FUSED_STEP").ok().as_deref() != Some("0")
                    && std::env::var("NSL_FASE_MULTI_STEP").ok().as_deref() != Some("0")
                    // ZeRO 1/2 no longer excludes: the launch below goes
                    // through the OWNER SUBSET (see
                    // `emit_fused_multi_launch`). It used to, which meant
                    // every `--zero-stage` run silently reverted the item-8
                    // batching to the per-param loop with no diagnostic
                    // anywhere — a shipped optimization that was 100% off in
                    // a supported configuration.
                    && !self.compile_options.train.optim_state_offload
                    // Belt only: bf16-sr structurally cannot reach this
                    // FullBuffer path (it requires --weight-stream, which
                    // clap-requires --layerwise-accum, so SR always takes the
                    // CSLA schedule and its SR multi_idx arm — item 8). Kept
                    // so a future envelope change fails safe into the
                    // per-param loop instead of silently mis-batching.
                    && !self.features.param_dtype_bf16sr
                    && num_state_buffers >= 2
                {
                    #[cfg(feature = "experimental-fase")]
                    {
                        Self::match_adamw_program(&crate::fase_optimizer::emit_final_step(
                            &fase_plan.recipe,
                        ))
                    }
                    #[cfg(not(feature = "experimental-fase"))]
                    {
                        match fase_plan.recipe.optimizer {
                            crate::fase::FaseOptimizer::AdamW
                            | crate::fase::FaseOptimizer::Adam => {
                                Some(crate::stmt_fase::FusedAdamwScalars {
                                    wd: fase_plan.recipe.weight_decay,
                                    beta1: fase_plan.recipe.beta1,
                                    one_minus_beta1: fase_plan.recipe.one_minus_beta1,
                                    beta2: fase_plan.recipe.beta2,
                                    one_minus_beta2: fase_plan.recipe.one_minus_beta2,
                                    eps: fase_plan.recipe.eps,
                                })
                            }
                            _ => None,
                        }
                    }
                } else {
                    None
                };
                if let Some(pd) = param_storage
                    && multi_scalars.is_none()
                {
                    return Err(CodegenError::new(format!(
                        "param_dtype=\"{}\" needs the fused multi-tensor AdamW step, and this train block does not \
                         take it: a CPDT precision plan turns it off, or the optimizer is not plain AdamW/Adam (the \
                         switches and flags that also turn it off are refused by name before this point). Drop \
                         param_dtype=, or the plan or optimizer that disables the fused step",
                        pd.as_str()
                    )));
                }

                // Fresh accumulators (`nsl_runtime::accum_fresh`): the multi
                // step leaves the buffers in place and marks them, and the next
                // window's first writes overwrite them. Before anything here
                // reads them (the clip's sum of squares, the step), whatever is
                // still marked, a parameter no gradient reached this window, is
                // zeroed, so every reader sees what the zeroing step gave.
                // The block's own hook status, not `fase_hook_active`: the
                // trailing-window flush re-enters here with that flag set (its
                // gradients are already in the buffers) for any block, and must
                // take the same decision as the block's steps.
                let keep_mp = multi_scalars.is_some()
                    && self.accum_keep_mp_admitted(source_ad_hook, csla_active, zero_enabled);
                self.accum_keep_mp = keep_mp;
                if keep_mp {
                    self.compile_call_by_name(builder, "nsl_accum_materialize", &[accum])?;
                }

                if fase_plan.two_phase_clip {
                    if plan.spec.precision_bf16
                        && let Some(ref sc) = multi_scalars
                        && !zero_monolithic
                        && fase_hook_active
                        && std::env::var("NSL_FASE_BATCH_SUMSQ").ok().as_deref() != Some("0")
                    {
                        let exempt_list_v = decay_exempt_list
                            .unwrap_or_else(|| builder.ins().iconst(cl_types::I64, 0));
                        let exempt_nr2_v = builder.ins().iconst(
                            cl_types::I64,
                            i64::from(no_decay_scope.exempt_non_rank2),
                        );
                        let max_norm_v = builder.ins().f64const(grad_clip);
                        self.emit_clip_and_adamw_multi_launch(
                            builder,
                            (param_list, state_list_1, state_list_2, accum),
                            sc,
                            lr,
                            (bc1_inv, bc2_inv),
                            (exempt_list_v, exempt_nr2_v),
                            max_norm_v,
                            keep_mp,
                        )?;
                    } else {
                    // Phase A batching: ONE `nsl_fase_sum_sq_list` call (a
                    // single pipeline drain) instead of one synchronously
                    // read-back `nsl_tensor_sum_sq` per parameter — 74
                    // drains/step at Coder-50M. The f64-vs-f32 accumulation
                    // note lives on the FFI. Kill-switch
                    // NSL_FASE_BATCH_SUMSQ=0 (compile-time, like
                    // NSL_FASE_FUSED_STEP).
                    let batch_sumsq =
                        std::env::var("NSL_FASE_BATCH_SUMSQ").ok().as_deref() != Some("0");
                    // ── Phase A: fused accumulation + sum_sq loop ──
                    // Accumulate the final micro-batch's gradients into m_partial
                    // (the standard accumulation loop was skipped for this batch),
                    // and simultaneously accumulate sum(||g_i||^2) for the global
                    // L2 norm. When the hook already accumulated during adjoint
                    // lowering AND the norm is batched, there is nothing left
                    // for the loop to do — skip emitting it entirely.
                    let pa_tot_var = builder.declare_var(cl_types::F64);
                    let pa_zero_f = builder.ins().f64const(0.0);
                    builder.def_var(pa_tot_var, pa_zero_f);

                    if !(fase_hook_active && batch_sumsq) {
                    let pa_i_var = builder.declare_var(cl_types::I64);
                    let pa_i_zero = builder.ins().iconst(cl_types::I64, 0);
                    builder.def_var(pa_i_var, pa_i_zero);

                    let pa_hdr = builder.create_block();
                    let pa_body = builder.create_block();
                    let pa_exit = builder.create_block();
                    builder.ins().jump(pa_hdr, &[]);
                    builder.switch_to_block(pa_hdr);
                    let pa_i = builder.use_var(pa_i_var);
                    let pa_cont =
                        builder.ins().icmp(IntCC::SignedLessThan, pa_i, num_params_val);
                    builder.ins().brif(pa_cont, pa_body, &[], pa_exit, &[]);
                    builder.switch_to_block(pa_body);
                    builder.seal_block(pa_body);

                    let pa_mpart =
                        self.compile_call_by_name(builder, "nsl_list_get", &[accum, pa_i])?;
                    // Monolithic Phase A: this branch only runs when NO mode
                    // table exists (no WGGO overrides), so every param is
                    // globally Deferred — no mode dispatch needed. Mixed
                    // tables take the emit_unified_optim_step_dispatch path,
                    // whose Phase A mirrors this fused accumulate.
                    //
                    // When FASE hook is active, accumulation already happened
                    // during adjoint lowering — skip the grads_list read + accumulate.
                    if !fase_hook_active {
                        let pa_grad = self.compile_call_by_name(
                            builder,
                            "nsl_list_get",
                            &[grads_list, pa_i],
                        )?;
                        let off = self.compile_options.train.optim_state_offload;
                        self.fase_emit_accumulate(
                            builder,
                            pa_mpart,
                            pa_grad,
                            fase_plan.recipe.accum_scale,
                            off,
                        )?;
                        self.compile_call_by_name(builder, "nsl_tensor_free", &[pa_grad])?;
                    }
                    if !batch_sumsq {
                        let pa_sq = self.compile_call_by_name(
                            builder,
                            "nsl_tensor_sum_sq",
                            &[pa_mpart],
                        )?;
                        let pa_tot_cur = builder.use_var(pa_tot_var);
                        let pa_tot_new = builder.ins().fadd(pa_tot_cur, pa_sq);
                        builder.def_var(pa_tot_var, pa_tot_new);
                    }
                    let pa_i_next = builder.ins().iadd_imm_s(pa_i, 1);
                    builder.def_var(pa_i_var, pa_i_next);
                    builder.ins().jump(pa_hdr, &[]);

                    builder.switch_to_block(pa_exit);
                    builder.seal_block(pa_hdr);
                    builder.seal_block(pa_exit);
                    }

                    // Free grads_list wrapper — skip when hook active (null sentinel).
                    if !fase_hook_active {
                        self.compile_call_by_name(builder, "nsl_list_free", &[grads_list])?;
                    }

                    // ── Scalar: clip_factor = min(1, grad_clip / (sqrt(total_sq) + 1e-6)) ──
                    // `grad_clip` is the raw f64 from the train-block config
                    // (f64::MAX when not set, but two_phase_clip is only true when it IS set).
                    let grad_clip_threshold = grad_clip;
                    let total_sq = if batch_sumsq {
                        self.compile_call_by_name(builder, "nsl_fase_sum_sq_list", &[accum])?
                    } else {
                        builder.use_var(pa_tot_var)
                    };
                    let norm = builder.ins().sqrt(total_sq);
                    let eps_v = builder.ins().f64const(1e-6_f64);
                    let denom = builder.ins().fadd(norm, eps_v);
                    let tau_v = builder.ins().f64const(grad_clip_threshold);
                    let ratio = builder.ins().fdiv(tau_v, denom);
                    let one_f = builder.ins().f64const(1.0_f64);
                    let clip_factor = builder.ins().fmin(one_f, ratio);

                    // ── Phase B, multi arm: ONE pointer-table launch with the
                    // clip factor folded into the m_partial read. Replaces
                    // 74 nsl_tensor_mul_scalar_inplace + 74 fused-step
                    // launches (+ the per-param list traffic) at Coder-50M.
                    if let Some(sc) = multi_scalars {
                        // The parameter-group arguments are as load-bearing here
                        // as in the unclipped arm below. Omitting them does not
                        // fail to compile — it shifts `clip_factor` into the
                        // `wd_exempt_list` slot, so the runtime would read a
                        // float bit-pattern as an NslList pointer while the clip
                        // silently stopped being applied. (Passing them through
                        // one shared emitter is now what keeps that true.)
                        let exempt_list_v = decay_exempt_list
                            .unwrap_or_else(|| builder.ins().iconst(cl_types::I64, 0));
                        let exempt_nr2_v = builder.ins().iconst(
                            cl_types::I64,
                            i64::from(no_decay_scope.exempt_non_rank2),
                        );
                        self.emit_fused_multi_launch(
                            builder,
                            zero_monolithic,
                            num_params_val,
                            (param_list, state_list_1, state_list_2, accum),
                            &sc,
                            lr,
                            (bc1_inv, bc2_inv),
                            (exempt_list_v, exempt_nr2_v),
                            // mp_scale: the clip factor, folded into the
                            // m_partial read in-kernel.
                            clip_factor,
                            keep_mp,
                        )?;
                    } else {
                    // ── Phase B: scale m_partial in place, then fused optimizer step ──
                    let pb_i_var = builder.declare_var(cl_types::I64);
                    let pb_i_zero = builder.ins().iconst(cl_types::I64, 0);
                    builder.def_var(pb_i_var, pb_i_zero);

                    let pb_hdr = builder.create_block();
                    let pb_body = builder.create_block();
                    let pb_exit = builder.create_block();
                    builder.ins().jump(pb_hdr, &[]);
                    builder.switch_to_block(pb_hdr);
                    let pb_i = builder.use_var(pb_i_var);
                    let pb_cont =
                        builder.ins().icmp(IntCC::SignedLessThan, pb_i, num_params_val);
                    builder.ins().brif(pb_cont, pb_body, &[], pb_exit, &[]);
                    builder.switch_to_block(pb_body);
                    builder.seal_block(pb_body);

                    let pb_mpart =
                        self.compile_call_by_name(builder, "nsl_list_get", &[accum, pb_i])?;
                    // D3 (ZeRO-1): only the owner rank updates this param.
                    // Non-owners must still ZERO m_partial (the update
                    // normally does it) or the next window accumulates onto
                    // stale gradients.
                    let pb_zero_blocks = if zero_enabled {
                        let owns = self
                            .compile_call_by_name(builder, "nsl_zero_owns_param", &[pb_i])?;
                        let one_i = builder.ins().iconst(cl_types::I64, 1);
                        let owned = builder.ins().icmp(IntCC::Equal, owns, one_i);
                        let pb_do = builder.create_block();
                        let pb_skip = builder.create_block();
                        let pb_join = builder.create_block();
                        builder.ins().brif(owned, pb_do, &[], pb_skip, &[]);
                        builder.switch_to_block(pb_skip);
                        builder.seal_block(pb_skip);
                        // L8 hygiene: a true zero-fill, NOT mul-by-0.0 — if
                        // a diverging window left Inf/NaN in m_partial,
                        // x*0.0 is NaN and the buffer never recovers.
                        self.compile_call_by_name(
                            builder,
                            "nsl_tensor_zero_inplace",
                            &[pb_mpart],
                        )?;
                        builder.ins().jump(pb_join, &[]);
                        builder.switch_to_block(pb_do);
                        builder.seal_block(pb_do);
                        Some(pb_join)
                    } else {
                        None
                    };
                    self.compile_call_by_name(
                        builder,
                        "nsl_tensor_mul_scalar_inplace",
                        &[pb_mpart, clip_factor],
                    )?;
                    let pb_theta = self.compile_call_by_name(
                        builder,
                        "nsl_list_get",
                        &[param_list, pb_i],
                    )?;
                    let pb_m = self.compile_call_by_name(
                        builder,
                        "nsl_list_get",
                        &[state_list_1, pb_i],
                    )?;
                    let pb_v = if num_state_buffers >= 2 {
                        self.compile_call_by_name(
                            builder,
                            "nsl_list_get",
                            &[state_list_2, pb_i],
                        )?
                    } else {
                        pb_m
                    };
                    let wrap_precision = cpdt_precision_dtypes.is_some();
                    // Through the grouped step, as the non-clip arm below
                    // does: this site called `fase_emit_final_step` with the
                    // plan's recipe directly, so `no_decay = [...]` was
                    // honoured by the fused launch and ignored by this
                    // per-parameter fallback (`--training-reference`,
                    // `NSL_FASE_MULTI_STEP=0`, offload, reduced-precision
                    // moments) whenever `grad_clip` was set.
                    let pb_wd_join = self.emit_deferred_step_with_groups(
                        builder,
                        decay_exempt_list.map(|l| (l, no_decay_scope.exempt_non_rank2)),
                        pb_i,
                        pb_theta,
                        pb_m,
                        pb_mpart,
                        pb_v,
                        &fase_plan.recipe,
                        lr,
                        (bc1_inv, bc2_inv),
                        wrap_precision,
                        Some(opt_step),
                    )?;
                    if let Some(join) = pb_wd_join {
                        builder.ins().jump(join, &[]);
                        builder.switch_to_block(join);
                        builder.seal_block(join);
                    }
                    if let Some(pb_join) = pb_zero_blocks {
                        builder.ins().jump(pb_join, &[]);
                        builder.switch_to_block(pb_join);
                        builder.seal_block(pb_join);
                    }
                    let pb_i_next = builder.ins().iadd_imm_s(pb_i, 1);
                    builder.def_var(pb_i_var, pb_i_next);
                    builder.ins().jump(pb_hdr, &[]);

                    builder.switch_to_block(pb_exit);
                    builder.seal_block(pb_hdr);
                    builder.seal_block(pb_exit);
                    state.current_block = Some(pb_exit);
                    }
                    }
                    // Offload P0.2: one drain per optimizer step (transfer-
                    // stream sync + deferred frees of the staged tensors).
                    // (Unreachable from the multi arm: its admission requires
                    // optim_state_offload == false.)
                    if self.compile_options.train.optim_state_offload {
                        self.compile_call_by_name(builder, "nsl_offload_drain", &[])?;
                    }
                } else {
                    // ── Non-clip Deferred path: per-parameter fused final step ──
                    // accum_list is m_partial.  state_list_1 = m, state_list_2 = v.
                    //
                    // Fusion item 1: when EVERY param would take the fused
                    // AdamW path, the whole loop collapses into ONE
                    // multi-tensor pointer-table launch — bit-identical per
                    // element (the multi kernel is the single kernel's body
                    // with table addressing, and it folds the shared tail's
                    // m_partial zero). Admission (`multi_scalars`) is hoisted
                    // above the clip fork and shared with the clip arm.
                    if plan.spec.precision_bf16
                        && let Some(ref sc) = multi_scalars
                        && !zero_monolithic
                        && fase_hook_active
                    {
                        let exempt_list_v = decay_exempt_list
                            .unwrap_or_else(|| builder.ins().iconst(cl_types::I64, 0));
                        let exempt_nr2_v = builder.ins().iconst(
                            cl_types::I64,
                            i64::from(no_decay_scope.exempt_non_rank2),
                        );
                        let max_norm_v = builder.ins().f64const(f64::MAX);
                        self.emit_clip_and_adamw_multi_launch(
                            builder,
                            (param_list, state_list_1, state_list_2, accum),
                            sc,
                            lr,
                            (bc1_inv, bc2_inv),
                            (exempt_list_v, exempt_nr2_v),
                            max_norm_v,
                            keep_mp,
                        )?;
                    } else if let Some(sc) = multi_scalars {
                        // The recipe constants are materialized inside
                        // `emit_fused_multi_launch` now — emitting them here
                        // too would leave four dead Cranelift values and a
                        // `-D warnings` clippy failure.
                        let exempt_list_v = decay_exempt_list
                            .unwrap_or_else(|| builder.ins().iconst(cl_types::I64, 0));
                        let exempt_nr2_v = builder.ins().iconst(
                            cl_types::I64,
                            i64::from(no_decay_scope.exempt_non_rank2),
                        );
                        // mp_scale = 1.0: unclipped path (the kernel branches
                        // around the multiply, keeping exact bit-identity).
                        let one_scale = builder.ins().f64const(1.0);
                        self.emit_fused_multi_launch(
                            builder,
                            zero_monolithic,
                            num_params_val,
                            (param_list, state_list_1, state_list_2, accum),
                            &sc,
                            lr,
                            (bc1_inv, bc2_inv),
                            // AdamW parameter groups. 0 = no no_decay, in
                            // which case the runtime takes `wd` for every
                            // param exactly as before.
                            (exempt_list_v, exempt_nr2_v),
                            one_scale,
                            keep_mp,
                        )?;
                    } else {
                    let fs_i_var = builder.declare_var(cl_types::I64);
                    let fs_zero = builder.ins().iconst(cl_types::I64, 0);
                    builder.def_var(fs_i_var, fs_zero);
                    let fs_hdr = builder.create_block();
                    let fs_body = builder.create_block();
                    let fs_exit = builder.create_block();
                    builder.ins().jump(fs_hdr, &[]);
                    builder.switch_to_block(fs_hdr);
                    let fs_i = builder.use_var(fs_i_var);
                    let fs_cont =
                        builder.ins().icmp(IntCC::SignedLessThan, fs_i, num_params_val);
                    builder.ins().brif(fs_cont, fs_body, &[], fs_exit, &[]);
                    builder.switch_to_block(fs_body);
                    builder.seal_block(fs_body);
                    // D3 (ZeRO-1): owner-gated update; non-owners zero
                    // m_partial (see the clip-path comment).
                    let fs_zero_blocks = if zero_enabled {
                        let mp = self
                            .compile_call_by_name(builder, "nsl_list_get", &[accum, fs_i])?;
                        let owns = self
                            .compile_call_by_name(builder, "nsl_zero_owns_param", &[fs_i])?;
                        let one_i = builder.ins().iconst(cl_types::I64, 1);
                        let owned = builder.ins().icmp(IntCC::Equal, owns, one_i);
                        let fs_do = builder.create_block();
                        let fs_skip = builder.create_block();
                        let fs_join = builder.create_block();
                        builder.ins().brif(owned, fs_do, &[], fs_skip, &[]);
                        builder.switch_to_block(fs_skip);
                        builder.seal_block(fs_skip);
                        // L8 hygiene: true zero-fill (see the clip-path
                        // comment — mul-by-0.0 keeps NaN/Inf alive).
                        self.compile_call_by_name(
                            builder,
                            "nsl_tensor_zero_inplace",
                            &[mp],
                        )?;
                        builder.ins().jump(fs_join, &[]);
                        builder.switch_to_block(fs_do);
                        builder.seal_block(fs_do);
                        Some(fs_join)
                    } else {
                        None
                    };
                    let theta =
                        self.compile_call_by_name(builder, "nsl_list_get", &[param_list, fs_i])?;
                    let m =
                        self.compile_call_by_name(builder, "nsl_list_get", &[state_list_1, fs_i])?;
                    let m_partial =
                        self.compile_call_by_name(builder, "nsl_list_get", &[accum, fs_i])?;
                    let v = if num_state_buffers >= 2 {
                        self.compile_call_by_name(builder, "nsl_list_get", &[state_list_2, fs_i])?
                    } else {
                        // SGD has no v state — pass m as a placeholder (not used by SgdUpdate recipe)
                        m
                    };
                    let wrap_precision = cpdt_precision_dtypes.is_some();
                    // AdamW parameter groups. `fase_emit_final_step` bakes λ
                    // into the emitted update program at COMPILE time (it
                    // elides the `wd·θ` term entirely when λ == 0), so a
                    // runtime λ cannot be handed to it. Branch between two
                    // compile-time recipes instead: each arm is then
                    // byte-identical to what this site emitted before the
                    // feature, at its own λ. Multiplying θ by a runtime 0
                    // would have been the smaller diff and is NOT used —
                    // this file already documents why mul-by-0.0 is not a
                    // zeroing idiom here (it keeps NaN/Inf alive).
                    let fs_wd_join = self.emit_deferred_step_with_groups(
                        builder,
                        decay_exempt_list.map(|l| (l, no_decay_scope.exempt_non_rank2)),
                        fs_i,
                        theta,
                        m,
                        m_partial,
                        v,
                        &fase_plan.recipe,
                        lr,
                        (bc1_inv, bc2_inv),
                        wrap_precision,
                        Some(opt_step),
                    )?;
                    if let Some(join) = fs_wd_join {
                        builder.ins().jump(join, &[]);
                        builder.switch_to_block(join);
                        builder.seal_block(join);
                    }
                    // fase_emit_final_step zeroed m_partial already — no Site E needed.
                    if let Some(fs_join) = fs_zero_blocks {
                        builder.ins().jump(fs_join, &[]);
                        builder.switch_to_block(fs_join);
                        builder.seal_block(fs_join);
                    }
                    let fs_one = builder.ins().iconst(cl_types::I64, 1);
                    let fs_next = builder.ins().iadd(fs_i, fs_one);
                    builder.def_var(fs_i_var, fs_next);
                    builder.ins().jump(fs_hdr, &[]);
                    builder.seal_block(fs_hdr);
                    builder.switch_to_block(fs_exit);
                    builder.seal_block(fs_exit);
                    state.current_block = Some(fs_exit);
                    }
                    // Offload P0.2: one drain per optimizer step (transfer-
                    // stream sync + deferred frees of the staged tensors).
                    // (Structurally unreachable on the multi path — offload
                    // is excluded from its admission — kept outside the
                    // else for byte-stability of the legacy arm.)
                    if self.compile_options.train.optim_state_offload {
                        self.compile_call_by_name(builder, "nsl_offload_drain", &[])?;
                    }
                }

                // D3 (ZeRO-1): broadcast every param from its owner so
                // all ranks hold the full updated model — the post-step
                // sync both Deferred sub-arms converge on. Fixes the
                // pre-existing gap where this arm emitted no post-step
                // ZeRO call at all.
                if zero_enabled {
                    let rc = self.compile_call_by_name(
                        builder,
                        "nsl_zero_sync_params",
                        &[param_list, num_params_val],
                    )?;
                    let z = builder.ins().iconst(cl_types::I64, 0);
                    let ok = builder.ins().icmp(IntCC::Equal, rc, z);
                    let m = "nsl: ZeRO param sync failed (see message above) — aborting";
                    self.intern_string(m)?;
                    let mp = self.compile_string_literal(builder, m)?;
                    self.compile_call_by_name(builder, "nsl_assert", &[ok, mp])?;
                }
                // Jump to post-optimizer block (merges optimizer and skip paths)
                if let Some(t0) = phase_opt_t0 {
                self.compile_call_by_name(builder, "nsl_cuda_device_synchronize", &[])?;
                let t3 = self.compile_call_by_name(builder, "nsl_clock", &[])?;
                let opt = builder.ins().fsub(t3, t0);
                self.compile_call_by_name(builder, "nsl_phase_optim_report", &[opt])?;
            }
            builder.ins().jump(post_optimizer_block, &[]);
                builder.switch_to_block(post_optimizer_block);
                builder.seal_block(post_optimizer_block);
                state.current_block = Some(post_optimizer_block);
            }
        } else {

        // 7f. Optimizer step loop: for i in 0..num_params (runtime loop)
        {
            // Muon perf campaign (`--muon-batch-ns`): ONE batched call
            // handles every Muon-routed rank-2 param (momentum update +
            // shape-grouped Newton-Schulz + parameter update, all on
            // device); the per-param loop below then SKIPS those params and
            // keeps the stdlib call — bit-for-bit — for the AdamW-routed
            // and non-rank-2 remainder. Combos that would break this split
            // (CSLA, offload, ZeRO, bf16 momentum, non-muon) were refused
            // at parse time above.
            let muon_batch_active =
                self.compile_options.muon.batch_ns && optimizer_name == "muon";
            let muon_adamw_multi = muon_batch_active
                && !self.compile_options.diagnostics.training_reference
                && std::env::var("NSL_FASE_FUSED_STEP").ok().as_deref() != Some("0")
                && std::env::var("NSL_FASE_MULTI_STEP").ok().as_deref() != Some("0")
                && !zero_enabled
                && !self.compile_options.train.optim_state_offload
                && num_state_buffers >= 2;
            if muon_batch_active {
                let route_list = muon_route_list.ok_or_else(|| {
                    CodegenError::new(
                        "--muon-batch-ns: muon route list missing (internal)",
                    )
                })?;
                let mom_c = builder.ins().f64const(momentum_value);
                let wd_c = builder.ins().f64const(weight_decay_value);
                let nest_c = builder
                    .ins()
                    .iconst(cl_types::I64, i64::from(nesterov_value));
                let ns_c = builder.ins().f64const(ns_steps_value);
                self.compile_call_by_name(
                    builder,
                    "nsl_muon_step_batch",
                    &[
                        param_list,
                        opt_grads,
                        state_list_1,
                        route_list,
                        lr,
                        mom_c,
                        wd_c,
                        nest_c,
                        ns_c,
                    ],
                )?;

                // Muon's AdamW arm (1D norms, biases, embeddings, LM head):
                // collect the exact complement of `nsl_muon_step_batch`'s
                // predicate into `idx_list` and launch ONE fused multi-tensor
                // AdamW step via `nsl_fase_fused_adamw_step_multi_idx` instead
                // of looping per-parameter through stdlib `muon_step`.
                if muon_adamw_multi {
                    let idx_list = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
                    let ci_var = builder.declare_var(cl_types::I64);
                    let zero_c = builder.ins().iconst(cl_types::I64, 0);
                    builder.def_var(ci_var, zero_c);
                    let c_hdr = builder.create_block();
                    let c_body = builder.create_block();
                    let c_push = builder.create_block();
                    let c_next_blk = builder.create_block();
                    let c_exit = builder.create_block();
                    builder.ins().jump(c_hdr, &[]);
                    builder.switch_to_block(c_hdr);
                    let ci = builder.use_var(ci_var);
                    let cond = builder.ins().icmp(IntCC::SignedLessThan, ci, num_params_val);
                    builder.ins().brif(cond, c_body, &[], c_exit, &[]);
                    builder.switch_to_block(c_body);
                    builder.seal_block(c_body);
                    let pv = self.compile_call_by_name(builder, "nsl_list_get", &[param_list, ci])?;
                    let is_muon = self.emit_muon_route_predicate(builder, route_list, ci, pv)?;
                    builder.ins().brif(is_muon, c_next_blk, &[], c_push, &[]);
                    builder.switch_to_block(c_push);
                    builder.seal_block(c_push);
                    self.compile_call_by_name(builder, "nsl_list_push", &[idx_list, ci])?;
                    builder.ins().jump(c_next_blk, &[]);
                    builder.switch_to_block(c_next_blk);
                    builder.seal_block(c_next_blk);
                    let ci_next = builder.ins().iadd_imm_s(ci, 1);
                    builder.def_var(ci_var, ci_next);
                    builder.ins().jump(c_hdr, &[]);
                    builder.seal_block(c_hdr);
                    builder.switch_to_block(c_exit);
                    builder.seal_block(c_exit);
                    state.current_block = Some(c_exit);

                    let sc = builder.use_var(step_count_var);
                    let sc_plus_one = builder.ins().iadd_imm_s(sc, 1);
                    let opt_step = if grad_accumulation_steps > 1 {
                        let n = builder.ins().iconst(cl_types::I64, grad_accumulation_steps);
                        builder.ins().sdiv(sc_plus_one, n)
                    } else {
                        sc_plus_one
                    };
                    let bc1_inv = self.compile_call_by_name(
                        builder,
                        "nsl_bias_correction_inv",
                        &[beta1_const, opt_step],
                    )?;
                    let bc2_inv = self.compile_call_by_name(
                        builder,
                        "nsl_bias_correction_inv",
                        &[beta2_const, opt_step],
                    )?;
                    let ratio = adamw_lr_value.map(|a| a / lr_value).unwrap_or(1.0);
                    let ratio_c = builder.ins().f64const(ratio);
                    let adamw_lr = builder.ins().fmul(lr, ratio_c);
                    let omb1_c = builder.ins().f64const(1.0 - beta1_value);
                    let omb2_c = builder.ins().f64const(1.0 - beta2_value);
                    let exempt_list_v = decay_exempt_list
                        .unwrap_or_else(|| builder.ins().iconst(cl_types::I64, 0));
                    let exempt_nr2_v = builder.ins().iconst(
                        cl_types::I64,
                        i64::from(no_decay_scope.exempt_non_rank2),
                    );
                    let one_scale = builder.ins().f64const(1.0);
                    self.compile_call_by_name(
                        builder,
                        "nsl_fase_fused_adamw_step_multi_idx",
                        &[
                            param_list,
                            state_list_1,
                            state_list_2,
                            opt_grads,
                            idx_list,
                            adamw_lr,
                            beta1_const,
                            omb1_c,
                            beta2_const,
                            omb2_c,
                            eps_const,
                            weight_decay_const,
                            bc1_inv,
                            bc2_inv,
                            exempt_list_v,
                            exempt_nr2_v,
                            one_scale,
                        ],
                    )?;
                    self.compile_call_by_name(builder, "nsl_list_free", &[idx_list])?;
                }
            }

            // Fused multi-tensor Lion (`nsl_fase_fused_lion_step_multi`):
            // fires for accumulated Lion (`accum_list.is_some()`) or
            // `first_moment_dtype="bf16"`, collapsing the entire per-param
            // stdlib Lion loop into ONE flat-grid GPU KIR launch with
            // per-bucket `no_decay` weight decay.
            let lion_multi_active = crate::stmt_train::contract::lion_multi_tensor_eligible(
                optimizer_name.as_str(),
                self.compile_options.diagnostics.training_reference,
                std::env::var("NSL_FASE_FUSED_STEP").ok().as_deref() != Some("0"),
                std::env::var("NSL_FASE_MULTI_STEP").ok().as_deref() != Some("0"),
                self.compile_options.train.optim_state_offload,
                self.compile_options.train.layerwise_accum,
                zero_enabled,
                mode_table_base.is_some(),
                cpdt_precision_dtypes.is_some(),
            ) && (accum_list.is_some() || self.features.first_moment_bf16);
            if lion_multi_active {
                let exempt_list_v = decay_exempt_list
                    .unwrap_or_else(|| builder.ins().iconst(cl_types::I64, 0));
                let exempt_nr2_v = builder.ins().iconst(
                    cl_types::I64,
                    i64::from(no_decay_scope.exempt_non_rank2),
                );
                let one_scale = builder.ins().f64const(1.0);
                // Keep opt_grads intact for 7g cleanup (which zeroes accum or frees grads).
                let zero_mp_c = builder.ins().iconst(cl_types::I64, 0);
                self.compile_call_by_name(
                    builder,
                    "nsl_fase_fused_lion_step_multi",
                    &[
                        param_list,
                        state_list_1,
                        opt_grads,
                        lr,
                        beta1_const,
                        beta2_const,
                        weight_decay_const,
                        exempt_list_v,
                        exempt_nr2_v,
                        one_scale,
                        zero_mp_c,
                    ],
                )?;
            }

            if !muon_adamw_multi && !lion_multi_active {
            // Bias-correction step for Adam / SOAP / Muon's AdamW route:
            // the number of OPTIMIZER steps taken, `(step_count + 1) / N`.
            // `step_count` counts micro-batches, and passing it through made
            // the corrections decay N times too fast: at the default eps the
            // first updates of an accumulated run were about a third too
            // small. With N == 1 the two counts agree and the stdlib call
            // derives it itself.
            let window_t = if grad_accumulation_steps > 1 {
                let sc = builder.use_var(step_count_var);
                let one = builder.ins().iconst(cl_types::I64, 1);
                let sc_plus_one = builder.ins().iadd(sc, one);
                let n = builder.ins().iconst(cl_types::I64, grad_accumulation_steps);
                let opt_step = builder.ins().sdiv(sc_plus_one, n);
                Some(builder.ins().fcvt_from_sint(cl_types::F64, opt_step))
            } else {
                None
            };

            let opt_i_var = builder.declare_var(cl_types::I64);
            let opt_zero = builder.ins().iconst(cl_types::I64, 0);
            builder.def_var(opt_i_var, opt_zero);

            let opt_header = builder.create_block();
            let opt_body = builder.create_block();
            let opt_exit = builder.create_block();

            builder.ins().jump(opt_header, &[]);
            builder.switch_to_block(opt_header);
            state.current_block = Some(opt_header);

            let idx = builder.use_var(opt_i_var);
            let opt_cond = builder
                .ins()
                .icmp(IntCC::SignedLessThan, idx, num_params_val);
            builder.ins().brif(opt_cond, opt_body, &[], opt_exit, &[]);

            builder.switch_to_block(opt_body);
            builder.seal_block(opt_body);
            state.current_block = Some(opt_body);

            // D3 (ZeRO-1): owner-gated update. FullBuffer accum cleanup
            // (7g below) zeroes every accum slot unconditionally, so the
            // skip path needs no manual m_partial zero here.
            let opt_zero_blocks = if zero_enabled {
                let owns =
                    self.compile_call_by_name(builder, "nsl_zero_owns_param", &[idx])?;
                let one_i = builder.ins().iconst(cl_types::I64, 1);
                let owned = builder.ins().icmp(IntCC::Equal, owns, one_i);
                let z_do = builder.create_block();
                let z_join = builder.create_block();
                builder.ins().brif(owned, z_do, &[], z_join, &[]);
                builder.switch_to_block(z_do);
                builder.seal_block(z_do);
                Some(z_join)
            } else {
                None
            };

            // Get param, gradient, state buffers via runtime list indexing
            let param_val =
                self.compile_call_by_name(builder, "nsl_list_get", &[param_list, idx])?;
            let grad_val = self.compile_call_by_name(builder, "nsl_list_get", &[opt_grads, idx])?;
            let s1 = self.compile_call_by_name(builder, "nsl_list_get", &[state_list_1, idx])?;

            let s2 = if num_state_buffers >= 2 {
                self.compile_call_by_name(builder, "nsl_list_get", &[state_list_2, idx])?
            } else {
                s1 // placeholder for non-Adam/SOAP optimizers (ignored by helper)
            };
            // P5 Muon: per-param routing flag (parameter-role classification,
            // see 4a / param_roles.rs) + Newton-Schulz depth + the AdamW-arm
            // lr as a fixed ratio of the (possibly scheduled) lr.
            let muon_extra = if let Some(route_list) = muon_route_list {
                let flag_i =
                    self.compile_call_by_name(builder, "nsl_list_get", &[route_list, idx])?;
                let flag_f = builder.ins().fcvt_from_sint(cl_types::F64, flag_i);
                let ns_steps_const = builder.ins().f64const(ns_steps_value);
                let ratio = adamw_lr_value.map(|a| a / lr_value).unwrap_or(1.0);
                let ratio_const = builder.ins().f64const(ratio);
                let adamw_lr = builder.ins().fmul(lr, ratio_const);
                Some((flag_f, ns_steps_const, adamw_lr))
            } else {
                None
            };
            // --muon-batch-ns: params the pre-loop batch call already
            // updated are skipped here. Eligibility must mirror
            // nsl_muon_step_batch's filter EXACTLY (route flag 0 AND
            // runtime rank 2) or a param would be double-stepped/dropped —
            // the shared predicate IS that mirror (see its doc for why the
            // runtime side must abort, never skip, past those two tests).
            let batch_skip_join = if muon_batch_active {
                let route_list = muon_route_list.expect("refused above when None");
                let both =
                    self.emit_muon_route_predicate(builder, route_list, idx, param_val)?;
                let do_block = builder.create_block();
                let join = builder.create_block();
                builder.ins().brif(both, join, &[], do_block, &[]);
                builder.switch_to_block(do_block);
                builder.seal_block(do_block);
                state.current_block = Some(do_block);
                Some(join)
            } else {
                None
            };
            // FullBuffer-global path (no mode table, no WGGO). The CPDT
            // PrecisionPlan gate (`precision_active`'s 4th condition
            // requires `fase_deferred=true`) suppresses cpdt_precision_dtypes
            // construction here, so wrap_precision is always structurally
            // false at this call site. Threaded through for signature
            // uniformity with the unified-dispatch site.
            // AdamW parameter groups: per-param decay. Identity (no emitted
            // IR) when no_decay was not configured.
            let param_wd = self.emit_param_wd(
                builder,
                decay_exempt_list.map(|l| (l, no_decay_scope.exempt_non_rank2)),
                idx,
                param_val,
                weight_decay_const,
            )?;

            self.emit_stdlib_optim_call(
                builder,
                optimizer_name.as_str(),
                &opt_fn,
                param_val,
                grad_val,
                s1,
                s2,
                lr,
                momentum_const,
                dampening_const,
                param_wd,
                nesterov_const,
                beta1_const,
                beta2_const,
                eps_const,
                step_count_var,
                false,
                window_t,
                self.compile_options.train.optim_state_offload,
                muon_extra,
            )?;

            if let Some(join) = batch_skip_join {
                builder.ins().jump(join, &[]);
                builder.switch_to_block(join);
                builder.seal_block(join);
                state.current_block = Some(join);
            }

            if let Some(z_join) = opt_zero_blocks {
                builder.ins().jump(z_join, &[]);
                builder.switch_to_block(z_join);
                builder.seal_block(z_join);
            }
            let one_opt = builder.ins().iconst(cl_types::I64, 1);
            let next_opt = builder.ins().iadd(idx, one_opt);
            builder.def_var(opt_i_var, next_opt);
            builder.ins().jump(opt_header, &[]);
            builder.seal_block(opt_header);

            builder.switch_to_block(opt_exit);
            builder.seal_block(opt_exit);
            state.current_block = Some(opt_exit);
            }

            // Offload P0.2: one drain per optimizer step (transfer-stream
            // sync + deferred frees of the staged tensors).
            if self.compile_options.train.optim_state_offload {
                self.compile_call_by_name(builder, "nsl_offload_drain", &[])?;
            }
        }

        // D3 (ZeRO-1): broadcast every param from its owner — the real
        // post-step sync (nsl_zero_step retained as a no-op for ABI compat).
        if zero_enabled {
            self.compile_call_by_name(builder, "nsl_zero_step", &[])?;
            let rc = self.compile_call_by_name(
                builder,
                "nsl_zero_sync_params",
                &[param_list, num_params_val],
            )?;
            let z = builder.ins().iconst(cl_types::I64, 0);
            let ok = builder.ins().icmp(IntCC::Equal, rc, z);
            let m = "nsl: ZeRO param sync failed (see message above) — aborting";
            self.intern_string(m)?;
            let mp = self.compile_string_literal(builder, m)?;
            self.compile_call_by_name(builder, "nsl_assert", &[ok, mp])?;
        }

        // 7g. Post-optimizer cleanup: zero accum buffers or free direct grads
        // Runtime loop over num_params_val
        if let Some(accum) = accum_list {
            let cleanup_i_var = builder.declare_var(cl_types::I64);
            let c_zero = builder.ins().iconst(cl_types::I64, 0);
            builder.def_var(cleanup_i_var, c_zero);
            let c_header = builder.create_block();
            let c_body = builder.create_block();
            let c_exit = builder.create_block();
            builder.ins().jump(c_header, &[]);
            builder.switch_to_block(c_header);
            let ci = builder.use_var(cleanup_i_var);
            let cc = builder
                .ins()
                .icmp(IntCC::SignedLessThan, ci, num_params_val);
            builder.ins().brif(cc, c_body, &[], c_exit, &[]);
            builder.switch_to_block(c_body);
            builder.seal_block(c_body);
            let buf = self.compile_call_by_name(builder, "nsl_list_get", &[accum, ci])?;
            let n_elems = self.compile_call_by_name(builder, "nsl_tensor_len", &[buf])?;
            self.compile_call_by_name(builder, "nsl_grad_zero", &[buf, n_elems])?;
            let c_one = builder.ins().iconst(cl_types::I64, 1);
            let c_next = builder.ins().iadd(ci, c_one);
            builder.def_var(cleanup_i_var, c_next);
            builder.ins().jump(c_header, &[]);
            builder.seal_block(c_header);
            builder.switch_to_block(c_exit);
            builder.seal_block(c_exit);
            state.current_block = Some(c_exit);
        } else if !fase_hook_active {
            // No accumulation — free gradient tensors and grads_list every batch.
            // Skip when FASE hook is active: grads are already freed during
            // adjoint lowering, and grads_list is a null sentinel.
            let cleanup_i_var = builder.declare_var(cl_types::I64);
            let c_zero = builder.ins().iconst(cl_types::I64, 0);
            builder.def_var(cleanup_i_var, c_zero);
            let c_header = builder.create_block();
            let c_body = builder.create_block();
            let c_exit = builder.create_block();
            builder.ins().jump(c_header, &[]);
            builder.switch_to_block(c_header);
            let ci = builder.use_var(cleanup_i_var);
            let cc = builder
                .ins()
                .icmp(IntCC::SignedLessThan, ci, num_params_val);
            builder.ins().brif(cc, c_body, &[], c_exit, &[]);
            builder.switch_to_block(c_body);
            builder.seal_block(c_body);
            let grad_val = self.compile_call_by_name(builder, "nsl_list_get", &[grads_list, ci])?;
            self.compile_call_by_name(builder, "nsl_tensor_free", &[grad_val])?;
            let c_one = builder.ins().iconst(cl_types::I64, 1);
            let c_next = builder.ins().iadd(ci, c_one);
            builder.def_var(cleanup_i_var, c_next);
            builder.ins().jump(c_header, &[]);
            builder.seal_block(c_header);
            builder.switch_to_block(c_exit);
            builder.seal_block(c_exit);
            state.current_block = Some(c_exit);
            self.compile_call_by_name(builder, "nsl_list_free", &[grads_list])?;
        }

        // Jump to post-optimizer block (merges optimizer and skip paths)
        if let Some(t0) = phase_opt_t0 {
                self.compile_call_by_name(builder, "nsl_cuda_device_synchronize", &[])?;
                let t3 = self.compile_call_by_name(builder, "nsl_clock", &[])?;
                let opt = builder.ins().fsub(t3, t0);
                self.compile_call_by_name(builder, "nsl_phase_optim_report", &[opt])?;
            }
            builder.ins().jump(post_optimizer_block, &[]);
        builder.switch_to_block(post_optimizer_block);
        builder.seal_block(post_optimizer_block);
        state.current_block = Some(post_optimizer_block);
        } // end else (non-FASE-Deferred optimizer path)

        Ok(())
    }

    /// Whether this train block's multi-tensor AdamW step may leave its
    /// accumulators in place and mark them fresh (`nsl_runtime::accum_fresh`)
    /// instead of zeroing them. The protocol is only as sound as its writers:
    /// every write into a buffer must take its mark, and every read before
    /// the step must come after `nsl_accum_materialize`. So it is admitted
    /// only where the writers are the ones that do:
    ///
    /// - the source-AD FASE hook (`fase_hook_active`): the fused weight
    ///   gradient, the scaled add of a materialised gradient, the tied
    ///   embedding's scatter and the LM head's in-place weight gradient;
    /// - not the layer-major window (`csla_active`), which allocates and
    ///   frees its accumulators per group;
    /// - not ZeRO, whose reduction reads the buffers before the step and
    ///   whose non-owners zero them outside it;
    /// - not optimizer-state offload, whose accumulators live on the host
    ///   and are written by copies;
    /// - not CUDA graphs, where a captured GEMM would replay its first beta;
    /// - not `--grad-integrity`, which observes gradients the fused writers
    ///   never materialise (they refuse it already).
    ///
    /// `NSL_ACCUM_OVERWRITE=0` (compile time) keeps the zeroing step.
    pub(crate) fn accum_keep_mp_admitted(
        &self,
        fase_hook_active: bool,
        csla_active: bool,
        zero_enabled: bool,
    ) -> bool {
        fase_hook_active
            && !csla_active
            && !zero_enabled
            && !self.compile_options.train.optim_state_offload
            && !self.compile_options.train.cuda_graphs
            && !self.compile_options.diagnostics.grad_integrity
            && std::env::var("NSL_ACCUM_OVERWRITE").ok().as_deref() != Some("0")
    }

    /// Step once more, after the epoch loop, on a trailing partial
    /// accumulation window.
    ///
    /// The step fires when `(step_count + 1) % N == 0`, so a run whose
    /// micro-batch count is not a multiple of `N` used to end with up to
    /// `N - 1` gradients computed, accumulated and then freed with the
    /// buffers: 10 micro-batches at `grad_accumulation = 4` ended with the
    /// weights of 8, with no message.
    ///
    /// The buffers hold `sum(g_i) / N` over the `k` pending micro-batches
    /// (every accumulation site scales by the recipe's `1/N`), so one
    /// in-place multiply by `N / k` makes them the mean over what the window
    /// actually holds. The ordinary optimizer step is then emitted a second
    /// time on that mean: same clip of the mean, same parameter groups, and
    /// a bias-correction count one past the last full window. The learning
    /// rate is the one the last micro-batch ran at.
    ///
    /// Under `--zero-stage` 1 or 2 the step is the same on every rank: the
    /// ranks run the same number of micro-batches, so each reaches this
    /// point with the same remainder and enters the step's collectives
    /// together, as it does for a step inside the loop.
    ///
    /// The layer-major window schedule (`--layerwise-accum`, and with it
    /// `--zero-stage 3`) cannot do this: it keeps saved activations, not
    /// gradients, between micro-batches, and its window backward is built
    /// for exactly `N` of them. It prints a warning at run time instead
    /// and its pending micro-batches are not applied. So a run that ends
    /// inside a window is the one case where `--layerwise-accum` is not
    /// bit-identical to the interleaved schedule. `NSL_FASE_FLUSH_TAIL=0`
    /// (read at compile time) makes the interleaved schedule drop the tail
    /// too, with the same warning, which is what a comparison of the two
    /// schedules on such a run needs.
    ///
    /// The step comes after the last epoch has closed, so the final epoch's
    /// `on_epoch` callback runs before it: a callback that evaluates or
    /// saves the model there sees the weights without this step, and code
    /// after the train block sees them with it. `on_step` is not called
    /// for it.
    ///
    /// Runs with the epoch loop's exit block current; must precede the
    /// teardown, which frees the lists the step reads.
    pub(crate) fn emit_trailing_window_flush(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        plan: &TrainPlan,
        emit: &EmitState,
    ) -> Result<(), CodegenError> {
        let window = plan.schedule.grad_accumulation_steps;
        if window <= 1 {
            return Ok(());
        }
        let EmitState { accum_list, num_params_val, step_count_var, .. } = *emit;

        let sc = builder.use_var(step_count_var);
        let window_c = builder.ins().iconst(cl_types::I64, window);
        let pending = builder.ins().srem(sc, window_c);
        let has_pending = builder.ins().icmp_imm_s(IntCC::SignedGreaterThan, pending, 0);
        let flush_block = builder.create_block();
        let join_block = builder.create_block();
        builder.ins().brif(has_pending, flush_block, &[], join_block, &[]);
        builder.switch_to_block(flush_block);
        builder.seal_block(flush_block);
        state.current_block = Some(flush_block);

        // Why the window is dropped, when it is: the runtime's message
        // names the cause (`partial_window_dropped_message`, `fase_bc.rs`).
        let dropped_because = if plan.spec.csla_active {
            Some(0)
        } else if std::env::var("NSL_FASE_FLUSH_TAIL").ok().as_deref() == Some("0") {
            Some(1)
        } else {
            None
        };
        match accum_list.filter(|_| dropped_because.is_none()) {
            None => {
                let reason = builder.ins().iconst(cl_types::I64, dropped_because.unwrap_or(0));
                self.compile_call_by_name(
                    builder,
                    "nsl_train_partial_window_dropped",
                    &[pending, window_c, reason],
                )?;
            }
            Some(accum) => {
                // The rescale reads every buffer: zero the ones still fresh
                // (`nsl_runtime::accum_fresh`) first.
                if self.accum_keep_mp {
                    self.compile_call_by_name(builder, "nsl_accum_materialize", &[accum])?;
                }
                // sum(g)/N  ->  sum(g)/k.
                let window_f = builder.ins().f64const(window as f64);
                let pending_f = builder.ins().fcvt_from_sint(cl_types::F64, pending);
                let rescale = builder.ins().fdiv(window_f, pending_f);
                let i_var = builder.declare_var(cl_types::I64);
                let zero = builder.ins().iconst(cl_types::I64, 0);
                builder.def_var(i_var, zero);
                let hdr = builder.create_block();
                let body = builder.create_block();
                let exit = builder.create_block();
                builder.ins().jump(hdr, &[]);
                builder.switch_to_block(hdr);
                let i = builder.use_var(i_var);
                let more = builder.ins().icmp(IntCC::SignedLessThan, i, num_params_val);
                builder.ins().brif(more, body, &[], exit, &[]);
                builder.switch_to_block(body);
                builder.seal_block(body);
                let buf = self.compile_call_by_name(builder, "nsl_list_get", &[accum, i])?;
                self.compile_call_by_name(
                    builder,
                    "nsl_tensor_mul_scalar_inplace",
                    &[buf, rescale],
                )?;
                let next = builder.ins().iadd_imm_s(i, 1);
                builder.def_var(i_var, next);
                builder.ins().jump(hdr, &[]);
                builder.seal_block(hdr);
                builder.switch_to_block(exit);
                builder.seal_block(exit);
                state.current_block = Some(exit);

                // The step derives its optimizer-step count as
                // `(step_count + 1) / N`. Hand it the count of the micro-batch
                // that would have closed this window, so the flush is step
                // `full windows + 1`; the block's own counter is not touched.
                let closing = builder.ins().isub(sc, pending);
                let closing = builder.ins().iadd_imm_s(closing, window - 1);
                let flush_step_var = builder.declare_var(cl_types::I64);
                builder.def_var(flush_step_var, closing);
                let always_var = builder.declare_var(cl_types::I8);
                let always = builder.ins().iconst(cl_types::I8, 1);
                builder.def_var(always_var, always);
                let flush_emit = EmitState { step_count_var: flush_step_var, ..*emit };
                // Every pending gradient is already in the buffers (the
                // per-micro-batch accumulation ran for each of them), which
                // is the state the step expects when the source-AD hook has
                // accumulated: no gradient list to fold in or free.
                let no_grads = builder.ins().iconst(cl_types::I64, 0);
                self.emit_optimizer_step(
                    builder,
                    state,
                    OptimizerStepInputs {
                        plan,
                        emit: &flush_emit,
                        fase_hook_active: true,
                        grads_list: no_grads,
                        should_step_var: always_var,
                    },
                )?;
            }
        }

        builder.ins().jump(join_block, &[]);
        builder.switch_to_block(join_block);
        builder.seal_block(join_block);
        state.current_block = Some(join_block);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_stdlib_optim_call(
        &mut self,
        builder: &mut cranelift_frontend::FunctionBuilder,
        optimizer_name: &str,
        opt_fn: &str,
        param_val: cranelift_codegen::ir::Value,
        grad_val: cranelift_codegen::ir::Value,
        s1: cranelift_codegen::ir::Value,
        s2: cranelift_codegen::ir::Value,
        lr: cranelift_codegen::ir::Value,
        momentum_const: cranelift_codegen::ir::Value,
        dampening_const: cranelift_codegen::ir::Value,
        weight_decay_const: cranelift_codegen::ir::Value,
        nesterov_const: cranelift_codegen::ir::Value,
        beta1_const: cranelift_codegen::ir::Value,
        beta2_const: cranelift_codegen::ir::Value,
        eps_const: cranelift_codegen::ir::Value,
        step_count_var: cranelift_frontend::Variable,
        wrap_precision: bool,
        t_override: Option<cranelift_codegen::ir::Value>,
        wrap_offload: bool,
        muon_extra: Option<(
            cranelift_codegen::ir::Value,
            cranelift_codegen::ir::Value,
            cranelift_codegen::ir::Value,
        )>,
    ) -> Result<(), crate::error::CodegenError> {
        use cranelift_codegen::ir::BlockArg;
        let offload_combined = wrap_precision && wrap_offload;
        let wrap_precision = wrap_precision && !offload_combined;
        let orig_s1 = s1;
        let orig_s2 = s2;
        let wrap_s2 = wrap_precision && s1 != s2;
        let (s1, s2) = if wrap_precision {
            let f32_code = builder.ins().iconst(cl_types::I64, 1);
            let ws1 = self.compile_call_by_name(builder, "nsl_tensor_cast", &[s1, f32_code])?;
            let ws2 = if wrap_s2 {
                self.compile_call_by_name(builder, "nsl_tensor_cast", &[s2, f32_code])?
            } else {
                ws1
            };
            (ws1, ws2)
        } else {
            (s1, s2)
        };
        let offload_only = wrap_offload && !offload_combined;
        let offload_s2 = offload_only && orig_s1 != orig_s2;
        let muon_resident_cond = if offload_only
            && self.compile_options.muon.resident_momentum
            && optimizer_name == "muon"
        {
            use cranelift_codegen::ir::condcodes::FloatCC;
            let (flag_f, _, _) = muon_extra.ok_or_else(|| {
                crate::error::CodegenError::new(
                    "muon_extra is required for muon (resident-momentum envelope)",
                )
            })?;
            let half = builder.ins().f64const(0.5);
            let is_muon = builder.ins().fcmp(FloatCC::LessThan, flag_f, half);
            Some(self.emit_muon_route_and_rank2(builder, is_muon, param_val)?)
        } else {
            None
        };
        let (s1, s2) = if offload_only {
            if let Some(resident) = muon_resident_cond {
                use cranelift_codegen::ir::InstBuilder as _;
                let stage_b = builder.create_block();
                let merge_b = builder.create_block();
                builder.append_block_param(merge_b, cl_types::I64);
                builder.append_block_param(merge_b, cl_types::I64);
                builder.ins().brif(resident, merge_b, &[BlockArg::Value(s1), BlockArg::Value(s2)], stage_b, &[]);

                builder.switch_to_block(stage_b);
                builder.seal_block(stage_b);
                let prof_in = builder.ins().iconst(cl_types::I64, 0);
                self.compile_call_by_name(builder, "nsl_muon_prof_begin", &[prof_in])?;
                let ws1 = self.compile_call_by_name(
                    builder, "nsl_tensor_to_device_like", &[s1, param_val],
                )?;
                let ws2 = if offload_s2 {
                    self.compile_call_by_name(
                        builder, "nsl_tensor_to_device_like", &[s2, param_val],
                    )?
                } else {
                    ws1
                };
                self.compile_call_by_name(builder, "nsl_muon_prof_end", &[prof_in])?;
                builder.ins().jump(merge_b, &[BlockArg::Value(ws1), BlockArg::Value(ws2)]);

                builder.switch_to_block(merge_b);
                builder.seal_block(merge_b);
                let ps = builder.block_params(merge_b);
                (ps[0], ps[1])
            } else {
                let prof = if optimizer_name == "muon" {
                    let prof_in = builder.ins().iconst(cl_types::I64, 0);
                    self.compile_call_by_name(builder, "nsl_muon_prof_begin", &[prof_in])?;
                    Some(prof_in)
                } else {
                    None
                };
                let ws1 = self.compile_call_by_name(
                    builder, "nsl_tensor_to_device_like", &[s1, param_val],
                )?;
                let ws2 = if offload_s2 {
                    self.compile_call_by_name(
                        builder, "nsl_tensor_to_device_like", &[s2, param_val],
                    )?
                } else {
                    ws1
                };
                if let Some(prof_in) = prof {
                    self.compile_call_by_name(builder, "nsl_muon_prof_end", &[prof_in])?;
                }
                (ws1, ws2)
            }
        } else {
            (s1, s2)
        };
        let combined_s2 = offload_combined && orig_s1 != orig_s2;
        let (s1, s2) = if offload_combined {
            let ws1 = self.compile_call_by_name(
                builder, "nsl_tensor_cast_from_host", &[orig_s1, param_val],
            )?;
            let ws2 = if combined_s2 {
                self.compile_call_by_name(
                    builder, "nsl_tensor_cast_from_host", &[orig_s2, param_val],
                )?
            } else {
                ws1
            };
            (ws1, ws2)
        } else {
            (s1, s2)
        };
        match optimizer_name {
            "sgd" => {
                self.compile_call_by_name(
                    builder,
                    opt_fn,
                    &[
                        param_val, grad_val, s1,
                        lr, momentum_const, dampening_const, weight_decay_const, nesterov_const,
                    ],
                )?;
            }
            "adam" | "adamw" => {
                let t_float = if let Some(t) = t_override {
                    t
                } else {
                    let t_val = builder.use_var(step_count_var);
                    let one = builder.ins().iconst(cl_types::I64, 1);
                    let t_plus_one = builder.ins().iadd(t_val, one);
                    builder.ins().fcvt_from_sint(cl_types::F64, t_plus_one)
                };
                self.compile_call_by_name(
                    builder,
                    opt_fn,
                    &[
                        param_val, grad_val, s1, s2,
                        lr, beta1_const, beta2_const, eps_const, weight_decay_const, t_float,
                    ],
                )?;
            }
            "lion" => {
                self.compile_call_by_name(
                    builder,
                    opt_fn,
                    &[
                        param_val, grad_val, s1,
                        lr, beta1_const, beta2_const, weight_decay_const,
                    ],
                )?;
            }
            "muon" => {
                let (route_flag, ns_steps, adamw_lr) = muon_extra.ok_or_else(|| {
                    crate::error::CodegenError::new(
                        "internal: muon optimizer call emitted without routing \
                         flags (muon_extra) — this call site is not wired for \
                         the mixed Muon/AdamW step",
                    )
                })?;
                let t_float = if let Some(t) = t_override {
                    t
                } else {
                    let t_val = builder.use_var(step_count_var);
                    let one = builder.ins().iconst(cl_types::I64, 1);
                    let t_plus_one = builder.ins().iadd(t_val, one);
                    builder.ins().fcvt_from_sint(cl_types::F64, t_plus_one)
                };
                self.compile_call_by_name(
                    builder,
                    opt_fn,
                    &[
                        param_val, grad_val, s1, s2, route_flag,
                        lr, adamw_lr, momentum_const, beta1_const, beta2_const,
                        eps_const, weight_decay_const, nesterov_const, ns_steps, t_float,
                    ],
                )?;
            }
            "soap" => {
                let t_float_s = if let Some(t) = t_override {
                    t
                } else {
                    let t_val_s = builder.use_var(step_count_var);
                    let one_s = builder.ins().iconst(cl_types::I64, 1);
                    let t_plus_s = builder.ins().iadd(t_val_s, one_s);
                    builder.ins().fcvt_from_sint(cl_types::F64, t_plus_s)
                };
                self.compile_call_by_name(
                    builder,
                    opt_fn,
                    &[
                        param_val, grad_val, s1, s2,
                        lr, beta1_const, beta2_const, eps_const, t_float_s,
                    ],
                )?;
            }
            _ => {
                return Err(crate::error::CodegenError::new(format!(
                    "unsupported optimizer '{}' in train block",
                    optimizer_name
                )));
            }
        }
        if wrap_precision {
            self.compile_call_by_name(builder, "nsl_tensor_cast_into", &[orig_s1, s1])?;
            self.compile_call_by_name(builder, "nsl_tensor_free", &[s1])?;
            if wrap_s2 {
                self.compile_call_by_name(builder, "nsl_tensor_cast_into", &[orig_s2, s2])?;
                self.compile_call_by_name(builder, "nsl_tensor_free", &[s2])?;
            }
        }
        if offload_only {
            if let Some(resident) = muon_resident_cond {
                use cranelift_codegen::ir::InstBuilder as _;
                let wb_b = builder.create_block();
                let done_b = builder.create_block();
                builder.ins().brif(resident, done_b, &[], wb_b, &[]);

                builder.switch_to_block(wb_b);
                builder.seal_block(wb_b);
                let prof_wb = builder.ins().iconst(cl_types::I64, 10);
                self.compile_call_by_name(builder, "nsl_muon_prof_begin", &[prof_wb])?;
                self.compile_call_by_name(builder, "nsl_tensor_copy_data_async", &[orig_s1, s1])?;
                if offload_s2 {
                    self.compile_call_by_name(builder, "nsl_tensor_copy_data_async", &[orig_s2, s2])?;
                }
                self.compile_call_by_name(builder, "nsl_muon_prof_end", &[prof_wb])?;
                builder.ins().jump(done_b, &[]);

                builder.switch_to_block(done_b);
                builder.seal_block(done_b);
            } else {
                let prof = if optimizer_name == "muon" {
                    let prof_wb = builder.ins().iconst(cl_types::I64, 10);
                    self.compile_call_by_name(builder, "nsl_muon_prof_begin", &[prof_wb])?;
                    Some(prof_wb)
                } else {
                    None
                };
                self.compile_call_by_name(builder, "nsl_tensor_copy_data_async", &[orig_s1, s1])?;
                if offload_s2 {
                    self.compile_call_by_name(builder, "nsl_tensor_copy_data_async", &[orig_s2, s2])?;
                }
                if let Some(prof_wb) = prof {
                    self.compile_call_by_name(builder, "nsl_muon_prof_end", &[prof_wb])?;
                }
            }
        }
        if offload_combined {
            self.compile_call_by_name(builder, "nsl_tensor_cast_to_host_into", &[orig_s1, s1])?;
            if combined_s2 {
                self.compile_call_by_name(builder, "nsl_tensor_cast_to_host_into", &[orig_s2, s2])?;
            }
        }
        Ok(())
    }

    pub(crate) fn emit_param_wd(
        &mut self,
        builder: &mut FunctionBuilder,
        groups: Option<(Value, bool)>,
        idx: Value,
        param_val: Value,
        weight_decay_const: Value,
    ) -> Result<Value, CodegenError> {
        let Some((exempt_list, exempt_non_rank2)) = groups else {
            return Ok(weight_decay_const);
        };
        let flag = self.compile_call_by_name(builder, "nsl_list_get", &[exempt_list, idx])?;
        let nr2 = builder
            .ins()
            .iconst(cl_types::I64, i64::from(exempt_non_rank2));
        self.compile_call_by_name(
            builder,
            "nsl_optim_param_wd",
            &[param_val, flag, nr2, weight_decay_const],
        )
    }
}
