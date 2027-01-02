//! The `grad` block drivers: `compile_grad_block` (the dispatch between the
//! source-AD and tape-AD arms), `compile_source_ad_grad_block` (the
//! compile-time backward: extract the step body's Wengert list, lower the
//! primal, generate and lower the adjoint, build the gradient list) and
//! `compile_tape_grad_block` / `compile_tape_backward` (the runtime tape
//! backward the train block's tape-AD arm shares).
//!
//! Moved out of `stmt.rs` whole, byte-for-byte (roadmap A1), after the
//! control-flow and assignment lowerings; the statement dispatch
//! (`stmt.rs::compile_stmt_dispatch`) still calls `compile_grad_block`, and
//! the train block's tape-AD arm still calls `compile_tape_backward`.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{BlockArg, InstBuilder, Opcode, ValueDef};
use cranelift_frontend::FunctionBuilder;

use nsl_ast::expr::ExprKind;

use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::StmtKind;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::ownership_expr::Ownership;

use cranelift_codegen::ir::Value;
/// A `grad` block or train step written inside another that records on the
/// tape. Reached through a call instead, `nsl_tape_begin` refuses it.
pub(crate) fn refuse_nested_tape(state: &FuncState) -> Result<(), CodegenError> {
    if state.flags.in_tape_region {
        return Err(CodegenError::new(
            "a `grad` block or train step cannot run inside another one: the inner one would \
             discard what the outer one recorded, leaving the outer gradient zero. Compute the \
             inner gradient before the outer block and use it there",
        ));
    }
    Ok(())
}

impl Compiler<'_> {
    /// Emit the tape-based AD backward pass: tape_start, compile forward,
    /// find loss, tape_backward, tape_stop. Returns `(grads_list, loss_val)`.
    pub(crate) fn compile_tape_backward(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        step_body: &nsl_ast::stmt::Block,
        param_list: Value,
    ) -> Result<(Value, Value), CodegenError> {
        refuse_nested_tape(state)?;
        // Set training mode = true, then start tape recording
        let true_val = builder.ins().iconst(cl_types::I8, 1);
        self.compile_call_by_name(builder, "nsl_set_training_mode", &[true_val])?;
        self.compile_call_by_name(builder, "nsl_tape_assert_idle", &[])?;
        self.compile_call_by_name(builder, "nsl_tape_begin", &[param_list])?;

        // Compile step body stmts
        state.flags.in_tape_region = true;
        let stmts = self.arena.stmts(step_body.stmts).to_vec();
        let mut returned_loss: Option<Value> = None;
        let last_idx = stmts.len().saturating_sub(1);
        for (idx, stmt) in stmts.into_iter().enumerate() {
            if idx == last_idx
                && let StmtKind::Return(Some(loss_expr)) = *self.arena.stmt_kind(stmt)
            {
                let loss_val = self.compile_expr(builder, state, loss_expr)?;
                self.free_tensor_temporaries(builder, state, Some(loss_val));
                self.free_linear_consumes(builder, state, Some(loss_val));
                returned_loss = Some(loss_val);
                break;
            }
            self.compile_stmt(builder, state, stmt)?;
        }
        state.flags.in_tape_region = false;

        // Find loss variable — trailing `return <expr>` or `"loss"` in state.variables
        let loss_val = if let Some(val) = returned_loss {
            val
        } else {
            let mut found = None;
            for (sym, (var, _)) in &state.variables {
                if self.resolve_sym(*sym) == "loss" {
                    found = Some(builder.use_var(*var));
                    break;
                }
            }
            found.ok_or_else(|| {
                CodegenError::new("train step body must return loss or assign to a variable named 'loss'")
            })?
        };

        // Run backward pass — the TRAIN entry arms the disconnection
        // backstop (all-params-zeros aborts instead of silently training
        // on weight decay alone). Grad blocks keep plain nsl_tape_backward.
        let grads_list = self
            .compile_call_by_name(builder, "nsl_tape_backward_train", &[loss_val, param_list])?;

        // Stop tape and restore eval mode
        self.compile_call_by_name(builder, "nsl_tape_stop", &[])?;
        let false_val = builder.ins().iconst(cl_types::I8, 0);
        self.compile_call_by_name(builder, "nsl_set_training_mode", &[false_val])?;

        Ok((grads_list, loss_val))
    }

    /// Whether this block is differentiated at compile time. Not one whose
    /// body rebinds the name of the target: source AD takes a name for its
    /// latest value, and the gradient is that of the value on entry.
    pub(crate) fn grad_uses_source_ad(&self, grad: &nsl_ast::block::GradBlock) -> bool {
        let mut target = grad.targets;
        while let ExprKind::Paren(inner)
        | ExprKind::MemberAccess { object: inner, .. }
        | ExprKind::Subscript { object: inner, .. } = *self.arena.expr_kind(target)
        {
            target = inner;
        }
        let mut rebound = std::collections::HashSet::new();
        self.collect_assignment_targets_from_block(&grad.body, &mut rebound);
        self.features.source_ad_enabled
            && !matches!(*self.arena.expr_kind(target), ExprKind::Ident(name) if rebound.contains(&name))
    }

    pub(crate) fn compile_grad_block(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        grad: &nsl_ast::block::GradBlock,
    ) -> Result<(), CodegenError> {
        // 1. Compile targets expression to get param tensor ptr
        let targets_val = match self.compile_dict_entry(builder, state, grad.targets)? {
            Some(stored) => stored,
            None => self.compile_expr(builder, state, grad.targets)?,
        };
        // The block's own reference: the body may rebind the name the target
        // came from, or free the temporary it is, before the backward pass
        // is done with it.
        let ty = self.node_type(self.arena.expr_id(grad.targets));
        let held = builder.func.dfg.value_type(targets_val) == cl_types::I64
            && (ty.is_tensor() || ty.is_indeterminate());
        if held {
            self.compile_call_by_name(builder, "nsl_tensor_retain", &[targets_val])?;
        }

        let (loss_tensor, grad_tensor) = if self.grad_uses_source_ad(grad) {
            match self.compile_source_ad_grad_block(builder, state, grad, targets_val)? {
                Some(source_ad) => source_ad,
                None => self.compile_tape_grad_block(builder, state, grad, targets_val)?,
            }
        } else {
            self.compile_tape_grad_block(builder, state, grad, targets_val)?
        };
        if held {
            self.compile_call_by_name(builder, "nsl_tensor_free", &[targets_val])?;
        }

        // 8. Bind the outputs. Both arms hand back the loss and the gradient
        //    with a reference of their own: the name releases it when it is
        //    bound again, and an output with no name is released here.
        //    loss is bound as scalar tensor ptr (I64) — use .item() for f64
        match grad.outputs.map(|pattern| *self.arena.pattern_kind(pattern)) {
            Some(PatternKind::Tuple(parts_slice)) => {
                let parts = self.arena.patterns(parts_slice).to_vec();
                if parts.len() == 2 {
                    self.bind_grad_output(builder, state, parts[0], loss_tensor)?;
                    self.bind_grad_output(builder, state, parts[1], grad_tensor)?;
                } else {
                    return Err(CodegenError::new(
                        "grad block output must be `let (loss, grads) = grad(...):`",
                    ));
                }
            }
            Some(_) => {
                return Err(CodegenError::new(
                    "grad block output must be `let (loss, grads) = grad(...):`",
                ));
            }
            None => {
                self.compile_call_by_name(builder, "nsl_tensor_free", &[loss_tensor])?;
                self.compile_call_by_name(builder, "nsl_tensor_free", &[grad_tensor])?;
            }
        }

        // Gap I.B: drop stale CSHA per-function cache entries so a
        // subsequent train/grad block in the same module gets a clean
        // slate (Cranelift `Value` IDs reset per function and would
        // otherwise alias against leftover keys).
        self.clear_csha_per_function_caches();

        Ok(())
    }

    pub(crate) fn compile_source_ad_grad_block(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        grad: &nsl_ast::block::GradBlock,
        targets_val: Value,
    ) -> Result<Option<(Value, Value)>, CodegenError> {
        nsl_log::nsl_log!(INFO, "nsl", "[nsl] Using source-to-source AD for grad block");

        // Cycle-10 §5.3 Task 6 wire-up (grad block): route per-fn
        // @checkpoint(policy=...) policies into the extractor. Empty map
        // = byte-identity preserved.
        let mut extractor = crate::source_ad::WengertExtractor::new(self.interner)
            .with_checkpoint_policies(if self.compile_options.diagnostics.training_reference {
                    Default::default() // P1.7: ignore @checkpoint decorators in the reference path
                } else {
                    self.compile_options.checkpoint.policies.clone()
                });
        extractor.set_model_method_bodies(
            self.models.model_method_bodies.clone(),
            self.models.model_arenas.clone(),
        );
        extractor.set_no_grad_defs(self.registry.no_grad_defs.clone());
        // Free functions the block may call: inlined, so a loss written as a
        // function is differentiated here rather than sent to the tape.
        extractor.set_user_fn_bodies(
            self.free_fn_bodies.clone(),
            self.compile_options.imported_model.functions.clone(),
        );
        extractor.set_type_map(self.type_map);
        extractor.set_type_overrides(self.type_overrides.clone());
        extractor.set_model_field_types(self.models.model_field_types.clone());
        // WRGA B.3.2 Option 3: plumb synth overrides so the extractor
        // resolves sentinel-Ident callees/members emitted by the adapter
        // rewrite.
        extractor.set_synth_call_names(self.synth_call_names.clone());
        extractor.set_synth_member_names(self.synth_member_names.clone());
        self.register_source_ad_model_instances(&mut extractor, state);
        self.begin_source_ad_block(&mut extractor, state, None);

        let body_stmts = self.arena.stmts(grad.body.stmts);
        if !matches!(body_stmts.last().map(|&s| self.arena.stmt_kind(s)), Some(StmtKind::Expr(_))) {
            return Err(CodegenError::new("grad block must end with an expression (the loss)"));
        }
        let Some(loss_var_id) = extractor.extract_block_value(&self.arena, body_stmts) else {
            // Same contract as the train-block site: a recorded refusal
            // (e.g. unresolvable dropout probability) aborts the compile —
            // the tape fallback would silently reintroduce the default the
            // refusal exists to prevent.
            if let Some(msg) = extractor.pending_refusal() {
                return Err(CodegenError::new(format!(
                    "source-AD extraction refused: {msg}"
                )));
            }
            nsl_log::nsl_log!(WARN, "nsl", 
                "[nsl] source AD extraction failed in grad block, falling back to tape-based AD"
            );
            return Ok(None);
        };
        extractor.set_output(loss_var_id);

        let target_var_id = match *self.arena.expr_kind(grad.targets) {
            ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => {
                self.resolve_source_ad_expr_var_id(&extractor, grad.targets)
            }
            _ => {
                nsl_log::nsl_log!(WARN, "nsl", 
                    "[nsl] source AD does not yet resolve this grad target shape, falling back to tape-based AD"
                );
                return Ok(None);
            }
        };
        let Some(target_var_id) = target_var_id else {
            nsl_log::nsl_log!(WARN, "nsl", 
                "[nsl] source AD could not resolve grad target, falling back to tape-based AD"
            );
            return Ok(None);
        };
        // `silu(g) * u` -> one `swiglu` op, as in the train block's arm
        // (`fork_wrga_and_plan_ccr`). The target and every named local keep
        // their producers.
        {
            let mut keep: std::collections::HashSet<crate::wengert::VarId> =
                extractor.symbol_var_map().values().copied().collect();
            keep.insert(target_var_id);
            let fused = crate::source_ad::fuse_swiglu_forward(extractor.wengert_list_mut(), &keep);
            if fused > 0 {
                nsl_log::nsl_log!(INFO, "fuse", "[fuse] swiglu forward: {fused}");
            }
        }

        // Both walks in name order, as in the train block's source-AD
        // arm: `use_var` numbers a value per call (see
        // `variables_in_name_order`).
        let state_vars_by_name: std::collections::HashMap<String, Value> = self
            .variables_in_name_order(state)
            .into_iter()
            .map(|sym| {
                let (cvar, _) = state.variables[&sym];
                (self.resolve_sym(sym).to_string(), builder.use_var(cvar))
            })
            .collect();
        let mut primal_vars = crate::wengert_lower::VarMap::new();

        // Only leaves take values from outside, under the name they were read
        // by. A local or a constant that shares an outer variable's name, or
        // names another's value (`let a = w`), is computed by the graph.
        for op in extractor.wengert_list().iter() {
            if let crate::wengert::PrimalOp::Input(name) = op.op {
                if primal_vars.contains_key(&op.result) {
                    continue;
                }
                if let Some(&val) = state_vars_by_name.get(name) {
                    primal_vars.insert(op.result, val);
                }
            }
        }

        // A field the block computes with but that cannot be loaded through
        // the variable it is rooted at (decided before anything is emitted).
        let unloadable = extractor.named_param_var_ids().iter().find(|(name, vid)| {
            extractor.wengert_list().iter().any(|op| op.inputs.contains(vid))
                && !self
                    .plan_source_ad_named_param(state, name)
                    .is_some_and(|(_, plan)| plan.resolved)
        });
        if let Some((name, _)) = unloadable {
            nsl_log::nsl_log!(WARN, "nsl",
                "[nsl] source AD cannot load `{name}` in grad block, falling back to tape-based AD"
            );
            return Ok(None);
        }
        for (compound_name, vid) in extractor.named_param_var_ids() {
            if primal_vars.contains_key(vid) {
                continue;
            }
            if let Some(val) = self.load_source_ad_named_param(builder, state, compound_name) {
                primal_vars.insert(*vid, val);
            }
        }

        // Preserve primal inputs for the adjoint (see `emit_inplace_suppress`).
        self.emit_inplace_suppress(builder, true)?;
        let full_lowered = crate::wengert_lower::compile_wengert_ops(
            self,
            builder,
            state,
            extractor.wengert_list(),
            &primal_vars,
            None, // FASE on_param_grad hook — wired in Task 3
        )?;
        self.emit_inplace_suppress(builder, false)?;

        let full_vars = &full_lowered.var_map;

        let loss_tensor = *full_vars.get(&loss_var_id).ok_or_else(|| {
            CodegenError::new("source AD: loss VarId not found in compiled grad graph")
        })?;

        let mut retained_full_vars = std::collections::HashSet::new();
        retained_full_vars.insert(loss_var_id);
        // A loss that is a value from outside the block is borrowed: take a
        // reference for whatever it is bound to. Before the frees below,
        // which may drop the only other one.
        if !Self::wengert_owns(&full_lowered.owned_values, loss_var_id, loss_tensor) {
            self.compile_call_by_name(builder, "nsl_tensor_retain", &[loss_tensor])?;
        }

        let mut grad_tensor =
            self.compile_call_by_name(builder, "nsl_tensor_zeros_like", &[targets_val])?;

        let start_var = extractor.next_var_id();
        let mut generator = crate::source_ad::AdjointGenerator::new(start_var);
        let mut adjoint = generator.generate(extractor.wengert_list());

        // The gradient is that of the tensor, whatever the block calls it: an
        // alias bound outside (`let v = w`, a field, a dict entry) is another
        // leaf here, and one object on the tape. So the adjoint of every
        // tensor leaf is computed, and those found at run time to hold the
        // target are added up.
        let leaves: Vec<(crate::wengert::VarId, crate::wengert::VarId)> = extractor
            .tensor_leaves()
            .into_iter()
            .chain([target_var_id])
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .filter_map(|leaf| generator.adjoint_of(leaf).map(|adj| (leaf, adj)))
            .collect();
        if !leaves.is_empty() {
            let needed: std::collections::HashSet<crate::wengert::VarId> =
                leaves.iter().map(|&(_, adj)| adj).collect();
            crate::source_ad::eliminate_dead_gradients(&mut adjoint, &needed);
            // P5 item 20 slice B (bit-exact SwiGLU gate fusion; also applied
            // on the train path).
            let swiglu_fused = crate::source_ad::fuse_swiglu_gate_backward(&mut adjoint, &needed);
            if swiglu_fused > 0 {
                nsl_log::nsl_log!(INFO, "fuse", "[fuse] swiglu gate-backward pairs: {swiglu_fused}");
            }
            // P5 slice C (residual fold — see the train path).
            crate::source_ad::fuse_rmsnorm_dx_residual(&mut adjoint, &needed);

            if !adjoint.is_empty() {
                // P0.2: arm the gradient-integrity guard for the `grad` block's
                // adjoint (a live op that cannot resolve an input silently
                // drops the gradient — see #396), then disarm before the match.
                self.grad_live_results =
                    Some(crate::source_ad::reachable_result_vars(&adjoint, &needed));
                let grad_block_lowered = crate::wengert_lower::compile_wengert_ops(
                    self, builder, state, &adjoint, full_vars,
                    None, // FASE on_param_grad hook — wired in Task 3
                );
                self.grad_live_results = None;
                let grad_lowered = match grad_block_lowered {
                    Ok(gv) => gv,
                    Err(e) => {
                        nsl_log::nsl_log!(ERROR, "nsl", 
                            "[nsl] source AD lowering failed ({}) in grad block; rerun without --source-ad",
                            e
                        );
                        return Err(e);
                    }
                };

                let mut retained_adjoint_vars = std::collections::HashSet::new();
                if let [(leaf, adj)] = leaves[..] && leaf == target_var_id {
                    // The target and no other leaf: its adjoint is the answer.
                    if let Some(grad_val) = grad_lowered.var_map.get(&adj).copied() {
                        self.compile_call_by_name(builder, "nsl_tensor_free", &[grad_tensor])?;
                        grad_tensor = grad_val;
                        retained_adjoint_vars.insert(adj);
                        // As for the loss: an adjoint can be a value the
                        // backward pass did not make.
                        if !Self::wengert_owns(&grad_lowered.owned_values, adj, grad_val) {
                            self.compile_call_by_name(builder, "nsl_tensor_retain", &[grad_val])?;
                        }
                    }
                } else {
                    // Sums of our own, so that no adjoint, which the cleanup
                    // below frees and two leaves may share, changes hands.
                    for &(leaf, adj) in &leaves {
                        let (Some(&value), Some(&leaf_grad)) =
                            (full_vars.get(&leaf), grad_lowered.var_map.get(&adj))
                        else {
                            continue;
                        };
                        // The target's own leaf needs no run-time check.
                        let target = if leaf == target_var_id { value } else { targets_val };
                        grad_tensor = self.emit_add_if_same_tensor(
                            builder,
                            state,
                            target,
                            value,
                            grad_tensor,
                            leaf_grad,
                        )?;
                    }
                }
                self.free_wengert_owned_values(
                    builder,
                    &grad_lowered.owned_values,
                    &retained_adjoint_vars,
                )?;
                let none = std::collections::HashSet::new();
                self.free_constant_tensors(builder, &adjoint, full_vars, &grad_lowered, &none)?;
            }
        }

        self.free_wengert_owned_values(builder, &full_lowered.owned_values, &retained_full_vars)?;
        let none = std::collections::HashSet::new();
        self.free_constant_tensors(
            builder,
            extractor.wengert_list(),
            &primal_vars,
            &full_lowered,
            &none,
        )?;
        Ok(Some((loss_tensor, grad_tensor)))
    }

    /// Free the scalar tensors a lowering of `list` made for its constants (a
    /// literal, the adjoint's seed). They are in no owned set, so each was
    /// kept, once every time the block ran. `seeded` holds what the lowering
    /// was handed, and `skip` what is not to be freed here. Whoever else keeps
    /// one of these (as the loss or the gradient) has taken its own reference.
    /// Returns the values freed.
    pub(crate) fn free_constant_tensors(
        &mut self,
        builder: &mut FunctionBuilder,
        list: &crate::wengert::WengertTape,
        seeded: &crate::wengert_lower::VarMap,
        lowered: &crate::wengert_lower::LoweredWengert,
        skip: &std::collections::HashSet<crate::wengert::VarId>,
    ) -> Result<Vec<Value>, CodegenError> {
        let mut freed = Vec::new();
        for op_view in list.iter() {
            if !matches!(op_view.op, crate::wengert::PrimalOp::Constant(_))
                || seeded.contains_key(&op_view.result)
                || skip.contains(&op_view.result)
            {
                continue;
            }
            let Some(&value) = lowered.var_map.get(&op_view.result) else {
                continue;
            };
            // A tensor is the result of a call; a number, of a constant.
            let tensor = matches!(
                builder.func.dfg.value_def(value),
                ValueDef::Result(inst, _) if builder.func.dfg.insts[inst].opcode() == Opcode::Call
            );
            if tensor && !lowered.owned_values.iter().any(|&(_, owned, _)| owned == value) {
                self.compile_call_by_name(builder, "nsl_tensor_free", &[value])?;
                freed.push(value);
            }
        }
        Ok(freed)
    }

    /// `sum + grad` where `value` is the tensor `target`, else `sum`; frees
    /// the `sum` it replaces.
    fn emit_add_if_same_tensor(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        target: Value,
        value: Value,
        sum: Value,
        grad: Value,
    ) -> Result<Value, CodegenError> {
        let add = builder.create_block();
        let done = builder.create_block();
        builder.append_block_param(done, cl_types::I64);
        let same = builder.ins().icmp(IntCC::Equal, value, target);
        builder.ins().brif(same, add, &[], done, &[BlockArg::Value(sum)]);
        builder.switch_to_block(add);
        builder.seal_block(add);
        let flags = builder.ins().iconst(cl_types::I8, 0);
        let added = self.compile_call_by_name(builder, "nsl_tensor_add", &[sum, grad, flags])?;
        self.compile_call_by_name(builder, "nsl_tensor_free", &[sum])?;
        builder.ins().jump(done, &[BlockArg::Value(added)]);
        builder.switch_to_block(done);
        builder.seal_block(done);
        state.current_block = Some(done);
        Ok(builder.block_params(done)[0])
    }

    /// Whether a lowering made `value` for `var`, so that whoever keeps it out
    /// of the cleanup already holds its reference.
    fn wengert_owns(
        owned: &[(crate::wengert::VarId, Value, crate::wengert::WengertType)],
        var: crate::wengert::VarId,
        value: Value,
    ) -> bool {
        owned.iter().any(|(id, val, ty)| {
            *id == var && *val == value && matches!(ty, crate::wengert::WengertType::Tensor)
        })
    }

    pub(crate) fn compile_tape_grad_block(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        grad: &nsl_ast::block::GradBlock,
        targets_val: Value,
    ) -> Result<(Value, Value), CodegenError> {
        // 2. Wrap single tensor in a 1-element list for the tape API
        let param_list = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        self.compile_call_by_name(builder, "nsl_list_push", &[param_list, targets_val])?;

        // 3. Start tape recording
        refuse_nested_tape(state)?;
        self.compile_call_by_name(builder, "nsl_tape_begin", &[param_list])?;

        // 4. Compile body — all tensor ops auto-record on the global tape.
        //    The last expression is the loss (a scalar tensor).
        state.flags.in_tape_region = true;
        let mut loss_val = None;
        // The grad body is checker-scoped (check_block ScopeKind::Block)
        // but compiles in the SAME FuncState with no variables restore —
        // a nested fn declared here must not stay a live fn-binding
        // after the block (review MEDIUM on 682641ca: a post-block call
        // the checker resolved to the builtin rerouted into the grad
        // body's dead nested fn — misaligned-deref abort).
        state.push_fn_binding_scope();
        let body_stmts = self.arena.stmts(grad.body.stmts).to_vec();
        let last_idx = body_stmts.len().saturating_sub(1);
        for (i, &stmt) in body_stmts.iter().enumerate() {
            if i == last_idx {
                if let StmtKind::Expr(expr) = *self.arena.stmt_kind(stmt) {
                    let holds = self.begin_statement_holds(state, stmt);
                    let base = state.cleanup.tensor_temporaries.len();
                    let loss = self.compile_expr(builder, state, expr)?;
                    // The loss outlives this statement: `a.sum() * 2.0` is
                    // not a temporary of it. One that is a name or an element
                    // is borrowed, and takes a reference for the output.
                    if !matches!(self.get_ownership(state, loss), Ownership::Owned)
                        && !state.cleanup.tensor_temporaries.contains(&loss)
                        && !self.expr_call_returns_owning_ref(expr)
                    {
                        self.compile_call_by_name(builder, "nsl_tensor_retain", &[loss])?;
                    }
                    self.consume_ownership(state, loss);
                    // What computing the loss left behind is freed here: a
                    // later statement may be outside the block this one is in,
                    // as after a `grad` inside an `if`.
                    self.free_condition_temporaries(builder, state, base, loss);
                    self.end_statement_holds(builder, state, holds)?;
                    loss_val = Some(loss);
                } else {
                    self.compile_stmt(builder, state, stmt)?;
                }
            } else {
                self.compile_stmt(builder, state, stmt)?;
            }
        }
        state.pop_fn_binding_scope();
        state.flags.in_tape_region = false;

        let loss_tensor = loss_val.ok_or_else(|| {
            CodegenError::new("grad block must end with an expression (the loss)")
        })?;

        // 5. Run backward pass
        let grads_list =
            self.compile_call_by_name(builder, "nsl_tape_backward", &[loss_tensor, param_list])?;

        // 6. Stop tape (cleans up saved tensor refcounts)
        self.compile_call_by_name(builder, "nsl_tape_stop", &[])?;

        // 7. Get gradient for the single param (index 0)
        let zero = builder.ins().iconst(cl_types::I64, 0);
        let grad_tensor =
            self.compile_call_by_name(builder, "nsl_list_get", &[grads_list, zero])?;

        // 7b. Free the temporary lists (grad_tensor was extracted, still alive)
        self.compile_call_by_name(builder, "nsl_list_free", &[grads_list])?;
        self.compile_call_by_name(builder, "nsl_list_free", &[param_list])?;

        Ok((loss_tensor, grad_tensor))
    }
}
