//! The control-flow statement lowerings: `if`, `while`, `while let`,
//! `for` (over ranges and lists, over model arrays, over a DataLoader) and
//! `match`, with the two helpers that give non-owning aliases a reference
//! before a branch or a loop so the ownership sweep sees one owner per
//! tensor on every path.
//!
//! Moved out of `stmt.rs` whole, byte-for-byte (roadmap A1): the file was
//! the dispatch, these lowerings, the assignment lowering and the train /
//! grad / quant / distill block drivers in one 10k-line module; the
//! statement dispatch (`stmt.rs::compile_stmt_dispatch`) still calls
//! every entry point here.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{InstBuilder, MemFlagsData};
use cranelift_frontend::FunctionBuilder;
use nsl_ast::arena::{ElifSlice, MatchArmSlice};
use nsl_ast::ExprId;
use nsl_ast::operator::BinOp;
use nsl_ast::pattern::PatternKind;
use nsl_ast::PatternId;
use nsl_ast::stmt::Block;
use nsl_semantic::types::Type;
use crate::compiler::Compiler;
use crate::context::{FuncState, LoopContext};
use crate::error::CodegenError;
use crate::tuple_ownership::unparen;
use crate::types::is_block_filled;
use cranelift_codegen::ir::Value;

/// `sym` was given a reference of its own ahead of the statement that is
/// about to split into paths, so it owns on each of them.
fn took_reference(state: &mut FuncState, sym: nsl_ast::Symbol) {
    state.non_owning_symbols.remove(&sym);
    if let Some(lent) = state.lent_paths.last_mut() {
        lent.remove(&sym);
    }
}

impl Compiler<'_> {
    /// Before an `if` or `match`: each borrowed tensor name that a branch
    /// assigns takes its own reference, so that it owns on every path. A
    /// reference, not a copy: the name stays the tensor it was bound to, to
    /// later writes and to the tape.
    ///
    /// Only a name a pattern also binds can still be borrowed here; the others
    /// own from their first binding (see [`crate::branch_bindings`]).
    pub(crate) fn materialize_non_owning_aliases_before_branch(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        branches: &[&nsl_ast::stmt::Block],
    ) -> Result<(), CodegenError> {
        // Dtype method bodies run on scalar slots.
        if state.flags.in_dtype_method {
            return Ok(());
        }
        let mut assigned_symbols = std::collections::HashSet::new();
        for block in branches {
            self.collect_assignment_targets_from_block(block, &mut assigned_symbols);
        }

        let mut materialize: Vec<_> = assigned_symbols
            .into_iter()
            .filter(|sym| state.non_owning_symbols.contains(sym))
            // The caller owns a parameter: a retain here is never released.
            .filter(|sym| !state.param_symbols.contains(sym))
            .filter_map(|sym| {
                let is_tensor = state
                    .variable_types
                    .get(&sym)
                    .map(|ty| ty.is_tensor())
                    .unwrap_or(false);
                if !is_tensor {
                    return None;
                }
                state.variables.get(&sym).and_then(|(var, cl_type)| {
                    (*cl_type == cl_types::I64).then_some((sym, *var))
                })
            })
            .collect();
        materialize.sort_by_key(|&(sym, _)| self.resolve_sym(sym));

        for (sym, var) in materialize {
            let current_val = builder.use_var(var);
            self.compile_call_by_name(builder, "nsl_tensor_retain", &[current_val])?;
            took_reference(state, sym);
            self.note_slot(builder, state, sym, false);
        }

        Ok(())
    }

    /// Loop twin of `materialize_non_owning_aliases_before_branch`.
    ///
    /// `state.non_owning_symbols` is flow-INSENSITIVE, but a loop body is
    /// generated exactly once. So the compile-time state seen at the body's
    /// single `eltls_clear_old_slot` site is the FIRST-iteration state. A
    /// local seeded from a borrow — `let h = x` where `x` is a parameter or a
    /// model field — is non-owning at that moment, the rebind free is skipped,
    /// and because the site is only emitted once it is skipped for EVERY
    /// iteration. `h = block.forward(h)` then strands one owned activation per
    /// iteration, forever. The same veto at `emit_return_local_sweep` strands
    /// the last one too.
    ///
    /// Measured on `main` before this fix (Coder-50M, `[2,1024]`, RTX 5070 Ti):
    /// **+1.81 GB retained per forward**, ~40 transient segments per forward,
    /// OOM by the 8th call — and `@no_grad` did not change a single byte,
    /// because the leak is ownership bookkeeping, not tape retention.
    ///
    /// Fix: before entering the loop, give each such alias its own reference
    /// (`nsl_tensor_retain`, O(1) — a refcount bump, NOT a data copy) and drop
    /// it from `non_owning_symbols`. From the loop's point of view the symbol
    /// is now an ordinary owned local: the first rebind's `free_if_valid`
    /// releases the reference we just took — the lender's own reference keeps
    /// the storage alive — and every later rebind frees that iteration's
    /// value. If the loop body never runs, the return sweep releases it.
    ///
    /// Conservative guard: only materialize when EVERY binding of the symbol
    /// inside the body is owning (`sym_bindings_all_owning_in_block`, the same
    /// predicate that arms the loop-let predeclare). A body that sometimes
    /// rebinds the slot to another borrow cannot be handled by a single
    /// statically-placed free, so those are left alone — leaking, but sound.
    pub(crate) fn materialize_non_owning_aliases_before_loop(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        body: &Block,
        loop_pattern: Option<PatternId>,
    ) -> Result<(), CodegenError> {
        // The sweep only runs where a release can actually pair with the
        // retain. `emit_return_local_sweep` is skipped inside dtype methods
        // and tape regions, so materializing there would leak the refcount we
        // are about to take whenever the loop body runs zero times.
        if state.flags.in_dtype_method || state.flags.in_tape_region {
            return Ok(());
        }

        let mut assigned_symbols = std::collections::HashSet::new();
        self.collect_assignment_targets_from_block(body, &mut assigned_symbols);

        let materialize: Vec<_> = assigned_symbols
            .into_iter()
            // Only aliases the veto currently disarms.
            .filter(|sym| state.non_owning_symbols.contains(sym))
            // Never a parameter: the caller owns it, `eltls_clear_old_slot`
            // and the return sweep both skip params, so a retain here would
            // never be released.
            .filter(|sym| !state.param_symbols.contains(sym))
            // DataLoader handles are freed by loader teardown, not by us.
            .filter(|sym| !state.borrowed_batch_symbols.contains(sym))
            .filter(|sym| !state.dataloader_symbols.contains(sym))
            // NEVER the loop's OWN induction/pattern binding.
            //
            // Every loop lowering re-declares its pattern symbol and def's it
            // to ZERO before this hook runs, then rebinds it per iteration to
            // a BORROW taken with no retain (`nsl_list_get`, the dataloader's
            // `next_batch`, a model-array slot). If the pattern name shadows a
            // symbol already in `non_owning_symbols` —
            //
            //     let h = x          # x a param/field, so h is non-owning
            //     for h in items:    # h's slot is re-declared and zeroed
            //         h = f(h)       # owning RHS, so the veto below passes
            //
            // — then `use_var` reads the freshly zeroed slot and the retain is
            // a silent no-op (`nsl_tensor_retain(0)` returns immediately),
            // while the `non_owning_symbols.remove` below still lands. From
            // then on `eltls_clear_old_slot` fires once per iteration on a
            // borrowed container element that nothing ever retained: an
            // UNPAIRED free, i.e. a negative net refcount and a box handed
            // back to the allocator while the container still points at it.
            // A later `free_if_valid` magic probe then hits a recycled box and
            // decrements a DIFFERENT live tensor.
            //
            // `sym_bindings_all_owning_in_block` already rejects *nested*
            // pattern binders, but the loop's own pattern is not part of the
            // body it inspects — it has to be excluded here.
            .filter(|sym| {
                loop_pattern.is_none_or(|p| !self.pattern_binds_sym(p, *sym))
            })
            // Every in-body binding must be owning (see doc comment).
            .filter(|sym| self.sym_bindings_all_owning_in_block(state, body, *sym))
            .filter_map(|sym| {
                let is_tensor = state
                    .variable_types
                    .get(&sym)
                    .map(|ty| ty.is_tensor())
                    .unwrap_or(false);
                if !is_tensor {
                    return None;
                }
                state.variables.get(&sym).and_then(|(var, cl_type)| {
                    (*cl_type == cl_types::I64).then_some((sym, *var))
                })
            })
            .collect();

        for (sym, var) in materialize {
            let current_val = builder.use_var(var);
            let _ = self.compile_call_by_name(builder, "nsl_tensor_retain", &[current_val])?;
            took_reference(state, sym);
            self.note_slot(builder, state, sym, false);
        }

        Ok(())
    }

    pub(crate) fn compile_if_stmt(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        condition: ExprId,
        then_block: &Block,
        elif_clauses: ElifSlice,
        else_block: Option<&Block>,
    ) -> Result<(), CodegenError> {
        let elifs = self.arena.elifs(elif_clauses).to_vec();
        let branches: Vec<_> = std::iter::once(then_block)
            .chain(elifs.iter().map(|elif| &elif.1))
            .chain(else_block)
            .collect();
        self.begin_paths(state);
        self.materialize_non_owning_aliases_before_branch(builder, state, &branches)?;
        let merge_block = builder.create_block();
        state.flags.conditional_depth += 1;
        let cond_val = self.compile_condition(builder, state, condition);
        state.flags.conditional_depth -= 1;
        let cond_val = cond_val?;
        let incoming_loader_symbols = state.dataloader_symbols.clone();
        let mut reaching_loader_sets: Vec<std::collections::HashSet<nsl_ast::Symbol>> = Vec::new();
        let incoming_loader_vars = state.cleanup.dataloader_vars.clone();
        let mut reaching_loader_var_sets: Vec<Vec<Value>> = Vec::new();

        let then_bb = builder.create_block();
        let next_bb = if !elifs.is_empty() || else_block.is_some() {
            builder.create_block()
        } else {
            merge_block
        };
        builder.ins().brif(cond_val, then_bb, &[], next_bb, &[]);

        builder.switch_to_block(then_bb);
        builder.seal_block(then_bb);
        state.current_block = Some(then_bb);
        state.dataloader_symbols = incoming_loader_symbols.clone();
        state.cleanup.dataloader_vars = incoming_loader_vars.clone();
        state.flags.conditional_depth += 1;
        state.push_fn_binding_scope();
        let then_stmts = self.arena.stmts(then_block.stmts).to_vec();
        for s in then_stmts {
            self.compile_stmt(builder, state, s)?;
        }
        state.pop_fn_binding_scope();
        state.flags.conditional_depth -= 1;
        let current = state.current_block.unwrap_or(then_bb);
        if !is_block_filled(builder, current) {
            reaching_loader_sets.push(state.dataloader_symbols.clone());
            reaching_loader_var_sets.push(state.cleanup.dataloader_vars.clone());
            builder.ins().jump(merge_block, &[]);
        }

        let mut current_else = next_bb;
        for (i, elif) in elifs.iter().enumerate() {
            builder.switch_to_block(current_else);
            builder.seal_block(current_else);
            state.current_block = Some(current_else);
            let elif_cond_val = self.compile_condition(builder, state, elif.0)?;

            let elif_then = builder.create_block();
            let elif_next = if i + 1 < elifs.len() || else_block.is_some() {
                builder.create_block()
            } else {
                merge_block
            };
            builder
                .ins()
                .brif(elif_cond_val, elif_then, &[], elif_next, &[]);

            builder.switch_to_block(elif_then);
            builder.seal_block(elif_then);
            state.current_block = Some(elif_then);
            self.keep_lent(state);
            state.dataloader_symbols = incoming_loader_symbols.clone();
            state.cleanup.dataloader_vars = incoming_loader_vars.clone();
            state.flags.conditional_depth += 1;
            state.push_fn_binding_scope();
            let elif_stmts = self.arena.stmts(elif.1.stmts).to_vec();
            for s in elif_stmts {
                self.compile_stmt(builder, state, s)?;
            }
            state.pop_fn_binding_scope();
            state.flags.conditional_depth -= 1;
            let current = state.current_block.unwrap_or(elif_then);
            if !is_block_filled(builder, current) {
                reaching_loader_sets.push(state.dataloader_symbols.clone());
                reaching_loader_var_sets.push(state.cleanup.dataloader_vars.clone());
                builder.ins().jump(merge_block, &[]);
            }

            current_else = elif_next;
        }

        if let Some(else_body) = else_block {
            builder.switch_to_block(current_else);
            builder.seal_block(current_else);
            state.current_block = Some(current_else);
            self.keep_lent(state);
            state.dataloader_symbols = incoming_loader_symbols.clone();
            state.cleanup.dataloader_vars = incoming_loader_vars.clone();
            state.flags.conditional_depth += 1;
            state.push_fn_binding_scope();
            let else_stmts = self.arena.stmts(else_body.stmts).to_vec();
            for s in else_stmts {
                self.compile_stmt(builder, state, s)?;
            }
            state.pop_fn_binding_scope();
            state.flags.conditional_depth -= 1;
            let current = state.current_block.unwrap_or(current_else);
            if !is_block_filled(builder, current) {
                reaching_loader_sets.push(state.dataloader_symbols.clone());
                reaching_loader_var_sets.push(state.cleanup.dataloader_vars.clone());
                builder.ins().jump(merge_block, &[]);
            }
        } else if current_else != merge_block {
            builder.switch_to_block(current_else);
            builder.seal_block(current_else);
            state.current_block = Some(current_else);
            reaching_loader_sets.push(incoming_loader_symbols.clone());
            reaching_loader_var_sets.push(incoming_loader_vars.clone());
            builder.ins().jump(merge_block, &[]);
        }

        state.dataloader_symbols = if let Some(first) = reaching_loader_sets.first().cloned() {
            reaching_loader_sets
                .into_iter()
                .skip(1)
                .fold(first, |acc, branch_set| {
                    acc.into_iter()
                        .filter(|sym| branch_set.contains(sym))
                        .collect()
                })
        } else {
            incoming_loader_symbols
        };
        state.cleanup.dataloader_vars =
            if let Some(first) = reaching_loader_var_sets.first().cloned() {
                reaching_loader_var_sets
                    .into_iter()
                    .skip(1)
                    .fold(first, |acc, branch_vec| {
                        acc.into_iter()
                            .filter(|value| branch_vec.contains(value))
                            .collect()
                    })
            } else {
                incoming_loader_vars
            };

        builder.switch_to_block(merge_block);
        builder.seal_block(merge_block);
        state.current_block = Some(merge_block);
        self.end_paths(state);
        Ok(())
    }

    pub(crate) fn compile_while(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        condition: ExprId,
        body: &Block,
    ) -> Result<(), CodegenError> {
        let header_block = builder.create_block();
        let body_block = builder.create_block();
        let exit_block = builder.create_block();

        // ELTLS Task 16.1: pre-declare top-level let-ident symbols from the
        // body so the second-and-later rebinds fire eltls_clear_old_slot
        // and free the previous iteration's tensor. MUST be emitted in the
        // pre-loop block: a def inside the body re-zeroes the slot every
        // iteration, so the rebind free only ever sees 0 and the previous
        // iteration's tensor strands.
        // Loop-carried locals seeded from a borrow (`let h = x`) are vetoed
        // by the flow-insensitive non_owning_symbols set, so their single
        // generated rebind-free site never fires. Give them their own
        // reference first — see materialize_non_owning_aliases_before_loop.
        self.begin_paths(state);
        self.materialize_non_owning_aliases_before_loop(builder, state, body, None)?;
        let predecl_syms = self.eltls_predeclare_loop_lets_checked(builder, state, body);

        builder.ins().jump(header_block, &[]);

        builder.switch_to_block(header_block);
        state.current_block = Some(header_block);
        // `compile_condition` frees each evaluation's temporaries INSIDE the
        // header block, before the brif. The condition re-evaluates every
        // iteration, so a free at the end of the While statement (the exit
        // block) would reach only the last evaluation's values and strand
        // every earlier one. The brif consumes only the extracted scalar,
        // never the freed handles.
        let cond_val = self.compile_condition(builder, state, condition)?;
        builder
            .ins()
            .brif(cond_val, body_block, &[], exit_block, &[]);

        builder.switch_to_block(body_block);
        builder.seal_block(body_block);
        state.current_block = Some(body_block);

        let context = LoopContext { continue_block: header_block, exit_block, batch_var: None };
        self.compile_loop_body(builder, state, body, context, &predecl_syms)?;

        builder.seal_block(header_block);
        builder.switch_to_block(exit_block);
        builder.seal_block(exit_block);
        state.current_block = Some(exit_block);
        self.free_loop_lets(builder, state, &predecl_syms);
        self.end_paths(state);
        Ok(())
    }

    pub(crate) fn compile_while_let(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
        expr: ExprId,
        body: &Block,
    ) -> Result<(), CodegenError> {
        // Pre-declare the pattern variable before the loop (once per function, not per iteration)
        let mut carried = Vec::new();
        let bound = match *self.arena.pattern_kind(pattern) {
            PatternKind::Ident(sym) => {
                carried = self.predeclare_pattern(builder, state, pattern);
                Some(sym)
            }
            PatternKind::Wildcard => None,
            _ => {
                return Err(CodegenError::new(
                    "only ident or wildcard patterns in while-let",
                ))
            }
        };
        // Whether the body ran at all.
        let ran = builder.declare_var(cl_types::I8);
        if !carried.is_empty() {
            let no = builder.ins().iconst(cl_types::I8, 0);
            builder.def_var(ran, no);
        }

        let header_block = builder.create_block();
        let body_block = builder.create_block();
        let exit_block = builder.create_block();

        // ELTLS Task 16.1: pre-declare top-level let-ident symbols from
        // the body so rebinds across iterations free the previous value.
        // Pre-loop block on purpose — see compile_while.
        // Loop-carried locals seeded from a borrow (`let h = x`) are vetoed
        // by the flow-insensitive non_owning_symbols set, so their single
        // generated rebind-free site never fires. Give them their own
        // reference first — see materialize_non_owning_aliases_before_loop.
        self.begin_paths(state);
        self.materialize_non_owning_aliases_before_loop(builder, state, body, Some(pattern))?;
        let predecl_syms = self.eltls_predeclare_loop_lets_checked(builder, state, body);

        builder.ins().jump(header_block, &[]);

        // Header: evaluate expression, check truthiness (non-zero = continue)
        builder.switch_to_block(header_block);
        state.current_block = Some(header_block);
        let expr_base = state.cleanup.tensor_temporaries.len();
        let header_holds = state.holds.mark();
        let val = self.compile_expr(builder, state, expr)?;
        // Per-evaluation sub-temporaries of the while-let expression free
        // in the header, same as compile_while. `val` itself is excluded
        // by free_condition_temporaries' keep parameter — it is bound to
        // the pattern variable and read throughout the body (top-level
        // compile_expr results are not tracked today, so the exclusion is
        // defensive, but a tracked `val` would otherwise be a
        // freed-then-read bug, not a leak).
        self.free_condition_temporaries(builder, state, expr_base, val);
        let expr_node_id = self.arena.expr_id(expr);
        let ty = self.node_type(expr_node_id).clone();
        let cond = if ty.is_tensor() {
            // `while let` asks whether there is a value, not what it holds.
            builder.ins().icmp_imm_s(IntCC::NotEqual, val, 0)
        } else {
            self.truth(builder, state, val, &ty)?
        };
        builder.ins().brif(cond, body_block, &[], exit_block, &[]);

        // Body: update pattern variable with current value, execute body
        builder.switch_to_block(body_block);
        builder.seal_block(body_block);
        state.current_block = Some(body_block);

        if let Some(sym) = bound {
            let ty = builder.func.dfg.value_type(val);
            let var = builder.declare_var(ty);
            builder.def_var(var, val);
            state.variables.insert(sym, (var, ty));
            let value_ty = self.node_type(expr_node_id).clone();
            self.mark_borrowed_binding(state, sym, &value_ty);
            self.note_slot(builder, state, sym, true);
            state.pattern_bound_symbols.insert(sym);
        }
        if !carried.is_empty() {
            self.bind_carried(builder, state, &carried);
            let yes = builder.ins().iconst(cl_types::I8, 1);
            builder.def_var(ran, yes);
        }

        // What the header held is held through the body. A turn that goes
        // round gives it up on the way back; the one that leaves the loop, at
        // the end of this statement.
        let latch = (state.holds.mark() > header_holds).then(|| builder.create_block());
        let continue_block = latch.unwrap_or(header_block);
        let context = LoopContext { continue_block, exit_block, batch_var: None };
        self.compile_loop_body(builder, state, body, context, &predecl_syms)?;
        if let Some(latch) = latch {
            builder.switch_to_block(latch);
            builder.seal_block(latch);
            state.current_block = Some(latch);
            self.emit_hold_releases(builder, state, header_holds)?;
            builder.ins().jump(header_block, &[]);
        }

        builder.seal_block(header_block);
        builder.switch_to_block(exit_block);
        builder.seal_block(exit_block);
        state.current_block = Some(exit_block);
        self.free_loop_lets(builder, state, &predecl_syms);
        if !carried.is_empty() {
            let ran = builder.use_var(ran);
            self.hold_unbound(builder, state, &carried, ran)?;
        }
        self.return_carried(builder, state, &carried);
        self.end_paths(state);
        Ok(())
    }

    pub(crate) fn compile_for(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
        iterable: ExprId,
        body: &Block,
    ) -> Result<(), CodegenError> {
        let base = state.cleanup.tensor_temporaries.len();
        self.begin_paths(state);
        self.compile_for_form(builder, state, pattern, iterable, body)?;
        self.end_paths(state);
        // What evaluating the iterable left listed is freed here: a later
        // statement may be outside the block this one is in.
        let base = base.min(state.cleanup.tensor_temporaries.len());
        for temp in state.cleanup.tensor_temporaries.split_off(base) {
            self.compile_call_by_name(builder, "nsl_tensor_free", &[temp])?;
        }
        Ok(())
    }

    fn compile_for_form(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
        iterable: ExprId,
        body: &Block,
    ) -> Result<(), CodegenError> {
        // Check if iterating over a fixed model array
        let iter_type = self.node_type(self.arena.expr_id(iterable)).clone();
        if let Type::FixedModelArray {
            element_model,
            size,
        } = &iter_type
        {
            return self.compile_for_model_array(
                builder,
                state,
                pattern,
                iterable,
                body,
                *element_model,
                *size,
            );
        }

        // DataLoader iteration uses an opaque runtime handle, not a real list.
        // Route to the loader protocol only for expressions proven to come from DataLoader(...).
        if self.is_dataloader_iterable(state, iterable) {
            return self.compile_for_dataloader(builder, state, pattern, iterable, body);
        }
        if matches!(iter_type, Type::Unknown) {
            nsl_log::nsl_log!(WARN, "nsl-codegen", 
                "[nsl-codegen] warning: for-loop iterable has Unknown type — compiling as list iteration. \
                 If this is a DataLoader, ensure the variable type is inferred correctly."
            );
        }

        let iteration = self.begin_pattern_iteration(builder, state, pattern, iterable)?;
        // The rows of a tensor are owned by the loop's name, like a `let` of
        // the body; any other element is a borrow from the list.
        let row = match *self.arena.pattern_kind(pattern) {
            PatternKind::Ident(name) if iteration.makes_rows() => Some(name),
            PatternKind::Wildcard => None,
            _ if iteration.makes_rows() => {
                return Err(CodegenError::new(
                    "a tensor's row cannot be unpacked; name it and index it",
                ));
            }
            _ => None,
        };
        let carried = if row.is_none() {
            self.predeclare_pattern(builder, state, pattern)
        } else {
            Vec::new()
        };
        if !carried.is_empty() {
            let any = self.iteration_has_next(builder, &iteration);
            self.hold_unbound(builder, state, &carried, any)?;
        }

        let header_block = builder.create_block();
        let body_block = builder.create_block();
        let increment_block = builder.create_block();
        let exit_block = builder.create_block();

        // ELTLS Task 16.1: pre-declare top-level let-ident symbols from the
        // body so the second-and-later rebinds fire eltls_clear_old_slot.
        // Pre-loop block on purpose — see compile_while.
        // Loop-carried locals seeded from a borrow (`let h = x`) are vetoed
        // by the flow-insensitive non_owning_symbols set, so their single
        // generated rebind-free site never fires. Give them their own
        // reference first — see materialize_non_owning_aliases_before_loop.
        self.materialize_non_owning_aliases_before_loop(builder, state, body, Some(pattern))?;
        let mut predecl_syms = self.eltls_predeclare_loop_lets_checked(builder, state, body);
        if let Some(name) = row {
            if self.sym_bindings_all_owning_in_block(state, body, name) {
                if !state.variables.contains_key(&name) {
                    state.loop_only_names.insert(name);
                }
                predecl_syms.extend(self.eltls_predeclare_loop_lets(builder, state, &[name]));
            } else if !state.variables.contains_key(&name) {
                self.predeclare_pattern(builder, state, pattern);
            }
        }

        builder.ins().jump(header_block, &[]);

        builder.switch_to_block(header_block);
        state.current_block = Some(header_block);
        let more = self.iteration_has_next(builder, &iteration);
        builder.ins().brif(more, body_block, &[], exit_block, &[]);

        builder.switch_to_block(body_block);
        builder.seal_block(body_block);
        state.current_block = Some(body_block);
        let element = self.iteration_element(builder, &iteration)?;
        match row {
            Some(name) => self.bind_row(builder, state, name, &iteration, element),
            None if iteration.makes_rows() => {
                self.compile_call_by_name(builder, "nsl_tensor_free", &[element])?;
            }
            None => self.bind_iteration_element(builder, state, pattern, &iteration, element)?,
        }
        self.bind_carried(builder, state, &carried);

        let context = LoopContext { continue_block: increment_block, exit_block, batch_var: None };
        self.compile_loop_body(builder, state, body, context, &predecl_syms)?;

        // `continue` lands here, not on the header, so it still advances.
        builder.switch_to_block(increment_block);
        builder.seal_block(increment_block);
        state.current_block = Some(increment_block);
        self.advance_iteration(builder, &iteration);
        builder.ins().jump(header_block, &[]);

        builder.seal_block(header_block);
        builder.switch_to_block(exit_block);
        builder.seal_block(exit_block);
        state.current_block = Some(exit_block);
        self.free_loop_lets(builder, state, &predecl_syms);
        self.return_carried(builder, state, &carried);
        self.end_iteration(builder, state, &iteration)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compile_for_model_array(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
        iterable: ExprId,
        body: &Block,
        element_model: nsl_ast::Symbol,
        size: i64,
    ) -> Result<(), CodegenError> {
        // Compile iterable to get base address of the array
        let base_val = self.compile_expr(builder, state, iterable)?;

        // Declare loop variable
        let loop_var_sym = match *self.arena.pattern_kind(pattern) {
            PatternKind::Ident(sym) => sym,
            _ => {
                return Err(CodegenError::new(
                    "only ident patterns supported in model array for-loops",
                ))
            }
        };
        let zero = builder.ins().iconst(cl_types::I64, 0);
        let elem_var = builder.declare_var(cl_types::I64);
        builder.def_var(elem_var, zero);
        let shadowed_var = state
            .variables
            .insert(loop_var_sym, (elem_var, cl_types::I64));

        // Register the loop variable's model type for method dispatch. Both
        // bindings end with the loop: the name may be another model's, and
        // `model_var_types` is one map for every function.
        let model_name = self.resolve_sym(element_model).to_string();
        let shadowed_type = self.models.model_var_types.insert(loop_var_sym, model_name);

        // Counter variable
        let counter_var = builder.declare_var(cl_types::I64);
        builder.def_var(counter_var, zero);

        let header_block = builder.create_block();
        let body_block = builder.create_block();
        let increment_block = builder.create_block();
        let exit_block = builder.create_block();

        // ELTLS Task 16.1: pre-declare top-level let-ident symbols from body.
        // Pre-loop block on purpose — see compile_while.
        // Loop-carried locals seeded from a borrow (`let h = x`) are vetoed
        // by the flow-insensitive non_owning_symbols set, so their single
        // generated rebind-free site never fires. Give them their own
        // reference first — see materialize_non_owning_aliases_before_loop.
        self.materialize_non_owning_aliases_before_loop(builder, state, body, Some(pattern))?;
        let predecl_syms = self.eltls_predeclare_loop_lets_checked(builder, state, body);

        builder.ins().jump(header_block, &[]);

        // Header: check i < size
        builder.switch_to_block(header_block);
        state.current_block = Some(header_block);
        let counter = builder.use_var(counter_var);
        let limit = builder.ins().iconst(cl_types::I64, size);
        let cond = builder.ins().icmp(IntCC::SignedLessThan, counter, limit);
        builder.ins().brif(cond, body_block, &[], exit_block, &[]);

        // Body: load element pointer from base_val + i*8
        builder.switch_to_block(body_block);
        builder.seal_block(body_block);
        state.current_block = Some(body_block);
        let counter = builder.use_var(counter_var);
        let eight = builder.ins().iconst(cl_types::I64, 8);
        let elem_offset = builder.ins().imul(counter, eight);
        let addr = builder.ins().iadd(base_val, elem_offset);
        let elem_ptr = builder
            .ins()
            .load(cl_types::I64, MemFlagsData::trusted(), addr, 0);
        builder.def_var(elem_var, elem_ptr);

        let context = LoopContext { continue_block: increment_block, exit_block, batch_var: None };
        self.compile_loop_body(builder, state, body, context, &predecl_syms)?;

        // Increment: counter++ then jump to header
        builder.switch_to_block(increment_block);
        builder.seal_block(increment_block);
        state.current_block = Some(increment_block);
        let counter = builder.use_var(counter_var);
        let one = builder.ins().iconst(cl_types::I64, 1);
        let next = builder.ins().iadd(counter, one);
        builder.def_var(counter_var, next);
        builder.ins().jump(header_block, &[]);

        builder.seal_block(header_block);
        builder.switch_to_block(exit_block);
        builder.seal_block(exit_block);
        state.current_block = Some(exit_block);
        self.free_loop_lets(builder, state, &predecl_syms);
        if let Some(outer) = shadowed_var {
            state.variables.insert(loop_var_sym, outer);
        }
        match shadowed_type {
            Some(name) => self.models.model_var_types.insert(loop_var_sym, name),
            None => self.models.model_var_types.remove(&loop_var_sym),
        };
        Ok(())
    }

    // ── DataLoader for-loop ──────────────────────────────────────────

    pub(crate) fn compile_for_dataloader(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
        iterable: ExprId,
        body: &Block,
    ) -> Result<(), CodegenError> {
        let dl_val = self.compile_loader_handle(builder, state, iterable)?;

        // Extract loop variable symbol (must be simple ident)
        let loop_var_sym = match *self.arena.pattern_kind(pattern) {
            PatternKind::Ident(sym) => sym,
            _ => {
                return Err(CodegenError::new(
                    "a data loader's loop binds one name: write `for batch in loader:` and take \
                     it apart inside, with `let (x, y) = batch`",
                ))
            }
        };

        // This loop's own iteration: a TensorLoader loop has a position and
        // row order of its own, so loops nest and leave a train block's epoch
        // alone. A token loader's loops share its stream.
        let iteration = self.compile_call_by_name(builder, "nsl_dataloader_iter_begin", &[dl_val])?;
        let index_var = builder.declare_var(cl_types::I64);
        let first = builder.ins().iconst(cl_types::I64, 0);
        builder.def_var(index_var, first);

        // Declare cranelift variable for the batch pointer
        let batch_var = builder.declare_var(cl_types::I64);
        let zero = builder.ins().iconst(cl_types::I64, 0);
        builder.def_var(batch_var, zero);
        let prev_binding = state
            .variables
            .insert(loop_var_sym, (batch_var, cl_types::I64));
        let prev_var_type = state.variable_types.get(&loop_var_sym).cloned();
        let prev_loader_symbol = state.dataloader_symbols.contains(&loop_var_sym);
        let prev_borrowed_symbol = state.borrowed_batch_symbols.contains(&loop_var_sym);
        // In the body the name is a batch, whatever it named outside.
        state.dataloader_symbols.remove(&loop_var_sym);

        // Create blocks: header, body, cleanup, break_exit, exhausted_exit, exit
        let header_block = builder.create_block();
        let body_block = builder.create_block();
        let cleanup_block = builder.create_block();
        let break_exit_block = builder.create_block();
        let exhausted_exit_block = builder.create_block();
        let exit_block = builder.create_block();

        // ELTLS Task 16.1: pre-declare top-level let-ident symbols from body.
        // THIS IS THE PRIMARY FIX FOR THE TRAINING-LOOP LEAK:
        //   for batch in dataloader:
        //       let y = model(batch)     # previously leaked y each iteration
        //       let loss = loss_fn(y, batch["labels"])
        //       ...
        // By pre-declaring y and loss in the pre-loop scope with zero init,
        // each subsequent rebind is detected as a reassignment and
        // eltls_clear_old_slot fires nsl_tensor_free_if_valid on the
        // previous iteration's tensor. The zero-def MUST live in the
        // pre-loop block — inside the body it re-zeroes the slot every
        // iteration and the free only ever sees 0.
        // Loop-carried locals seeded from a borrow (`let h = x`) are vetoed
        // by the flow-insensitive non_owning_symbols set, so their single
        // generated rebind-free site never fires. Give them their own
        // reference first — see materialize_non_owning_aliases_before_loop.
        self.materialize_non_owning_aliases_before_loop(builder, state, body, Some(pattern))?;
        let predecl_syms = self.eltls_predeclare_loop_lets_checked(builder, state, body);

        builder.ins().jump(header_block, &[]);

        // Header: fetch the loop's next batch, branch on null
        builder.switch_to_block(header_block);
        state.current_block = Some(header_block);
        let index = builder.use_var(index_var);
        let batch_ptr = self.compile_call_by_name(
            builder,
            "nsl_dataloader_iter_next",
            &[dl_val, iteration, index],
        )?;
        builder.def_var(batch_var, batch_ptr);
        let is_null = builder.ins().icmp_imm_s(IntCC::Equal, batch_ptr, 0);
        builder
            .ins()
            .brif(is_null, exhausted_exit_block, &[], body_block, &[]);

        // Body: compile loop body statements
        // break → break_exit_block (frees batch, then stops DL)
        // continue → cleanup_block (frees batch, loops back)
        builder.switch_to_block(body_block);
        builder.seal_block(body_block);
        state.current_block = Some(body_block);

        // Rely on codegen-level tensor_temporaries for per-statement cleanup.
        // Do NOT use scope_begin/scope_end — it double-frees tensors that are
        // already freed by free_tensor_temporaries in called functions.
        state.borrowed_batch_symbols.insert(loop_var_sym);
        let context = LoopContext {
            continue_block: cleanup_block,
            exit_block: break_exit_block,
            batch_var: Some(batch_var),
        };
        self.compile_loop_body(builder, state, body, context, &predecl_syms)?;
        state.borrowed_batch_symbols.remove(&loop_var_sym);

        // Cleanup: free batch dict, loop back
        builder.switch_to_block(cleanup_block);
        builder.seal_block(cleanup_block);
        state.current_block = Some(cleanup_block);
        let batch_to_free = builder.use_var(batch_var);
        self.compile_call_by_name(builder, "nsl_dict_free_tensor_values", &[batch_to_free])?;
        let index = builder.use_var(index_var);
        let next = builder.ins().iadd_imm_s(index, 1);
        builder.def_var(index_var, next);
        builder.ins().jump(header_block, &[]);

        // Break exit: end tensor scope, free the current batch dict, then end the iteration
        builder.switch_to_block(break_exit_block);
        builder.seal_block(break_exit_block);
        state.current_block = Some(break_exit_block);
        let batch_to_free = builder.use_var(batch_var);
        self.compile_call_by_name(builder, "nsl_dict_free_tensor_values", &[batch_to_free])?;
        self.compile_call_by_name(builder, "nsl_dataloader_iter_end", &[dl_val, iteration])?;
        builder.ins().jump(exit_block, &[]);

        // Exit on natural exhaustion
        builder.seal_block(header_block);
        builder.switch_to_block(exhausted_exit_block);
        builder.seal_block(exhausted_exit_block);
        state.current_block = Some(exhausted_exit_block);
        self.compile_call_by_name(builder, "nsl_dataloader_iter_end", &[dl_val, iteration])?;
        builder.ins().jump(exit_block, &[]);

        builder.seal_block(exit_block);
        builder.switch_to_block(exit_block);
        state.current_block = Some(exit_block);
        self.free_loop_lets(builder, state, &predecl_syms);

        if let Some(prev_binding) = prev_binding {
            state.variables.insert(loop_var_sym, prev_binding);
        } else {
            state.variables.remove(&loop_var_sym);
        }
        if let Some(prev_var_type) = prev_var_type {
            state.variable_types.insert(loop_var_sym, prev_var_type);
        } else {
            state.variable_types.remove(&loop_var_sym);
        }
        if prev_loader_symbol {
            state.dataloader_symbols.insert(loop_var_sym);
        } else {
            state.dataloader_symbols.remove(&loop_var_sym);
        }
        if prev_borrowed_symbol {
            state.borrowed_batch_symbols.insert(loop_var_sym);
        } else {
            state.borrowed_batch_symbols.remove(&loop_var_sym);
        }

        Ok(())
    }

    // ── Match/case ──────────────────────────────────────────────────

    /// Arms are tried in order: an arm runs when its pattern accepts the
    /// subject and its guard, if it has one, is true. Otherwise the next arm
    /// is tried, and a subject no arm accepts falls out of the match.
    pub(crate) fn compile_match(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        subject: ExprId,
        arms_slice: MatchArmSlice,
    ) -> Result<(), CodegenError> {
        let arms = self.arena.match_arms(arms_slice).to_vec();
        let branches: Vec<_> = arms.iter().map(|arm| &arm.body).collect();
        self.begin_paths(state);
        self.materialize_non_owning_aliases_before_branch(builder, state, &branches)?;
        let subject_ty = self.node_type(self.arena.expr_id(subject)).clone();
        let subject_val = self.compile_expr(builder, state, subject)?;
        // A subject made for this statement (`match x * 2.0:`) lives until
        // the arms are done with it, not until their first statement ends.
        let outer_floor = state.cleanup.temp_floor;
        state.cleanup.temp_floor = state.cleanup.tensor_temporaries.len();
        let merge_block = builder.create_block();

        let mut exhausted = false;
        for arm in &arms {
            let test =
                self.compile_pattern_test(builder, state, arm.pattern, subject_val, &subject_ty)?;
            exhausted = test.is_none() && arm.guard.is_none();
            // Where a failed pattern or guard goes; an arm that accepts
            // everything has no such place.
            let next_block = (!exhausted).then(|| builder.create_block());

            if let (Some(accepts), Some(next)) = (test, next_block) {
                self.branch_or_skip(builder, state, accepts, next);
            }
            self.keep_lent(state);
            // The arm's name is the arm's own: what it meant before comes
            // back afterwards.
            let mut shadowed = None;
            let mut lent_before = None;
            let mut lent_subject = None;
            if let PatternKind::Ident(name) = *self.arena.pattern_kind(arm.pattern)
                && test.is_none()
            {
                lent_subject = self.lend_subject(state, subject, &subject_ty, name, arm);
                // A subject made for this statement is freed after the arms.
                // The name is not that temporary: what stores it or loops
                // over it takes a reference of its own, as from any name.
                let made_here = state.cleanup.tensor_temporaries.contains(&subject_val);
                let value = if made_here {
                    let alias = builder.ins().iadd_imm_s(subject_val, 0);
                    state.cleanup.match_aliases.insert(alias);
                    alias
                } else {
                    subject_val
                };
                let ty = builder.func.dfg.value_type(value);
                let var = builder.declare_var(ty);
                builder.def_var(var, value);
                shadowed = state.variables.insert(name, (var, ty)).map(|before| {
                    (name, before, state.variable_types.get(&name).cloned())
                });
                // It holds no reference to the subject.
                self.mark_borrowed_binding(state, name, &subject_ty);
                self.note_slot(builder, state, name, true);
                state.pattern_bound_symbols.insert(name);
                lent_before = Some((name, state.non_owning_symbols.contains(&name)));
                // A value of unknown type gets no reference where it goes, so
                // the names bound from this one are borrows too. Where the
                // arm may keep a temporary one, it is never freed (a leak).
                if subject_ty.is_indeterminate() {
                    state.non_owning_symbols.insert(name);
                    if made_here && self.arm_may_keep(state, name, arm) {
                        self.compile_call_by_name(builder, "nsl_tensor_retain", &[value])?;
                    }
                }
            }
            if let (Some(guard), Some(next)) = (arm.guard, next_block) {
                // Freed where the guard ran: a later arm does not pass
                // through here.
                let base = state.cleanup.tensor_temporaries.len();
                let holds = self.compile_condition(builder, state, guard)?;
                self.free_condition_temporaries(builder, state, base, holds);
                self.branch_or_skip(builder, state, holds, next);
            }

            state.flags.conditional_depth += 1;
            state.push_fn_binding_scope();
            let arm_stmts = self.arena.stmts(arm.body.stmts).to_vec();
            for s in arm_stmts {
                self.compile_stmt(builder, state, s)?;
            }
            state.pop_fn_binding_scope();
            state.flags.conditional_depth -= 1;
            if let Some((name, before, ty)) = shadowed {
                state.variables.insert(name, before);
                match ty {
                    Some(ty) => state.variable_types.insert(name, ty),
                    None => state.variable_types.remove(&name),
                };
            }
            if let Some((name, lent)) = lent_before {
                if lent {
                    state.non_owning_symbols.insert(name);
                } else {
                    state.non_owning_symbols.remove(&name);
                }
            }
            if let Some(subject) = lent_subject
                && self.sym_bindings_all_owning_in_block(state, &arm.body, subject)
            {
                state.non_owning_symbols.remove(&subject);
            }
            if let Some(block) = state.current_block
                && !is_block_filled(builder, block)
            {
                builder.ins().jump(merge_block, &[]);
            }

            let Some(next) = next_block else { break };
            builder.switch_to_block(next);
            builder.seal_block(next);
            state.current_block = Some(next);
        }
        if !exhausted {
            builder.ins().jump(merge_block, &[]);
        }

        builder.switch_to_block(merge_block);
        builder.seal_block(merge_block);
        state.current_block = Some(merge_block);
        // What an arm left listed was made on that arm's path only.
        state.cleanup.tensor_temporaries.truncate(state.cleanup.temp_floor);
        state.cleanup.temp_floor = outer_floor;
        self.free_tensor_temporaries(builder, state, None);
        self.end_paths(state);
        Ok(())
    }

    /// `match d:` where `d` has no known type, in an arm that binds `name` to
    /// it and binds `d` again while `name` is still of use: no statement hold
    /// keeps the tensor for `name`, so `d` is a borrow as the arm starts and
    /// its first rebinding releases nothing (the tensor is stranded). Returns
    /// `d` if it was an owner.
    fn lend_subject(
        &self,
        state: &mut FuncState,
        subject: ExprId,
        subject_ty: &Type,
        name: nsl_ast::Symbol,
        arm: &nsl_ast::expr::MatchArm,
    ) -> Option<nsl_ast::Symbol> {
        let nsl_ast::expr::ExprKind::Ident(subject) =
            *self.arena.expr_kind(unparen(&self.arena, subject))
        else {
            return None;
        };
        if subject == name || !subject_ty.is_indeterminate() {
            return None;
        }
        let lent = self.arm_needs_subject(state, name, subject, arm)
            && state.non_owning_symbols.insert(subject);
        lent.then_some(subject)
    }

    /// Continue in a fresh block if `cond` holds, else go to `otherwise`.
    fn branch_or_skip(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        cond: Value,
        otherwise: cranelift_codegen::ir::Block,
    ) {
        let taken = builder.create_block();
        builder.ins().brif(cond, taken, &[], otherwise, &[]);
        builder.switch_to_block(taken);
        builder.seal_block(taken);
        state.current_block = Some(taken);
    }

    /// Whether `pattern` accepts `subject`, or `None` if it accepts anything.
    fn compile_pattern_test(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
        subject: Value,
        subject_ty: &Type,
    ) -> Result<Option<Value>, CodegenError> {
        let variant = match *self.arena.pattern_kind(pattern) {
            PatternKind::Wildcard => return Ok(None),
            PatternKind::Literal(literal) => {
                let value = self.compile_expr(builder, state, literal)?;
                let ty = if subject_ty.is_indeterminate() {
                    self.node_type(self.arena.expr_id(literal)).clone()
                } else {
                    subject_ty.clone()
                };
                return self
                    .compile_scalar_binop(builder, state, BinOp::Eq, subject, value, &ty, true)
                    .map(Some);
            }
            PatternKind::Or(alternatives_slice) => {
                let alternatives = self.arena.patterns(alternatives_slice).to_vec();
                let mut any: Option<Value> = None;
                for alternative in alternatives {
                    let Some(test) =
                        self.compile_pattern_test(builder, state, alternative, subject, subject_ty)?
                    else {
                        return Ok(None);
                    };
                    any = Some(match any {
                        Some(earlier) => builder.ins().bor(earlier, test),
                        None => test,
                    });
                }
                return Ok(any);
            }
            // A bare name is a variant of the subject's enum if it has one of
            // that name, and otherwise binds the subject.
            PatternKind::Ident(name) => match self.variant_tag(subject_ty, &[name]) {
                Some(tag) => tag,
                None => return Ok(None),
            },
            PatternKind::Constructor { path, .. } => {
                let path_syms = self.arena.symbols(path);
                self.variant_tag(subject_ty, path_syms).ok_or_else(|| {
                    let name = path_syms.last().map_or("", |s| self.resolve_sym(*s));
                    CodegenError::new(format!("unknown enum variant '{name}' in match"))
                })?
            }
            _ => return Err(CodegenError::new("unsupported pattern in match arm")),
        };
        Ok(Some(builder.ins().icmp_imm_s(IntCC::Equal, subject, variant)))
    }

    /// The tag of a variant named `Variant` or `Enum.Variant`. The enum is
    /// the one named, else the subject's; two enums may share a variant name.
    fn variant_tag(&self, subject_ty: &Type, path: &[nsl_ast::Symbol]) -> Option<i64> {
        let variant = self.resolve_sym(*path.last()?);
        let owner = match (path, subject_ty) {
            ([.., owner, _], _) => Some(self.resolve_sym(*owner)),
            (_, Type::Enum { name, .. }) => Some(self.resolve_sym(*name)),
            (_, ty) if ty.is_indeterminate() => None,
            _ => return None,
        };
        match owner {
            Some(owner) => self.lookup_qualified_variant(owner, variant),
            None => self.lookup_enum_variant_tag(variant),
        }
    }

    /// Compile a loop's body and jump to its `continue` block.
    fn compile_loop_body(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        body: &Block,
        context: LoopContext,
        predeclared: &[nsl_ast::Symbol],
    ) -> Result<(), CodegenError> {
        let continue_block = context.continue_block;
        state
            .cleanup
            .temp_scope_stack
            .push(state.cleanup.tensor_temporaries.len());
        state.loop_stack.push(context);
        state.holds.enter_loop();
        state.push_fn_binding_scope();
        let stmts = self.arena.stmts(body.stmts).to_vec();
        for s in stmts {
            self.compile_stmt(builder, state, s)?;
        }
        state.pop_fn_binding_scope();
        state.holds.leave_loop();
        state.loop_stack.pop();
        for sym in predeclared {
            state.eltls_loop_predeclared.remove(sym);
        }
        if let Some(current) = state.current_block
            && !is_block_filled(builder, current)
        {
            self.cleanup_loop_scope(builder, state);
            builder.ins().jump(continue_block, &[]);
        } else if let Some(mark) = state.cleanup.temp_scope_stack.pop() {
            // The body jumped away, having freed what it listed; nothing
            // after the loop can reach those values.
            state.cleanup.tensor_temporaries.truncate(mark);
        }
        Ok(())
    }
}
