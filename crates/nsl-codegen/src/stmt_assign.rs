//! The assignment lowering and the binding facts it rests on: `compile_assign`
//! (simple, subscript, field, augmented and destructuring targets, with the
//! slab-tensor fast path), the destructuring-pattern lowering and its
//! element / rest / field typing, the pattern-bound-symbol and
//! assignment-target collectors the control-flow lowerings consult, the
//! non-owning-binding update, and the "are all bindings of this symbol
//! owning" facts (`sym_bindings_all_owning_in_*`, `pattern_binds_sym`,
//! `loop_binding_rhs_is_owning`) the ownership sweep and the alias
//! materialization read.
//!
//! Moved out of `stmt.rs` whole, byte-for-byte (roadmap A1), after the
//! control-flow lowerings went to `stmt_control.rs`; the statement dispatch
//! (`stmt.rs::compile_stmt_dispatch`) still calls `compile_assign`.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::InstBuilder;
use cranelift_codegen::ir::MemFlagsData;
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use nsl_ast::expr::{ExprKind, SubscriptKind};
use nsl_ast::ExprId;
use nsl_ast::operator::AssignOp;
use nsl_ast::pattern::PatternKind;
use nsl_ast::PatternId;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::StmtId;
use nsl_semantic::types::Type;
use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::tuple_ownership::unparen;
use cranelift_codegen::ir::Value;
impl Compiler<'_> {
    pub(crate) fn collect_pattern_bound_symbols(
        &self,
        pattern: PatternId,
        targets: &mut std::collections::HashSet<nsl_ast::Symbol>,
    ) {
        match *self.arena.pattern_kind(pattern) {
            PatternKind::Ident(sym) => {
                targets.insert(sym);
            }
            PatternKind::Tuple(items)
            | PatternKind::List(items)
            | PatternKind::Or(items)
            | PatternKind::Constructor { args: items, .. } => {
                for &item in self.arena.patterns(items) {
                    self.collect_pattern_bound_symbols(item, targets);
                }
            }
            PatternKind::Rest(Some(sym)) => {
                targets.insert(sym);
            }
            PatternKind::Wildcard
            | PatternKind::Literal(_)
            | PatternKind::Rest(None) => {}
        }
    }

    pub(crate) fn collect_assignment_targets_from_block(
        &self,
        block: &Block,
        targets: &mut std::collections::HashSet<nsl_ast::Symbol>,
    ) {
        for &stmt in self.arena.stmts(block.stmts) {
            self.collect_assignment_targets_from_stmt(stmt, targets);
        }
    }

    pub(crate) fn collect_assignment_targets_from_stmt(
        &self,
        stmt: StmtId,
        targets: &mut std::collections::HashSet<nsl_ast::Symbol>,
    ) {
        match *self.arena.stmt_kind(stmt) {
            StmtKind::VarDecl { pattern, .. } => {
                self.collect_pattern_bound_symbols(pattern, targets);
            }
            StmtKind::Assign { target, .. } => {
                if let ExprKind::Ident(sym) = *self.arena.expr_kind(target) {
                    targets.insert(sym);
                }
            }
            StmtKind::If {
                then_block,
                elif_clauses,
                else_block,
                ..
            } => {
                self.collect_assignment_targets_from_block(&then_block, targets);
                for &(_, elif_body) in self.arena.elifs(elif_clauses) {
                    self.collect_assignment_targets_from_block(&elif_body, targets);
                }
                if let Some(block) = &else_block {
                    self.collect_assignment_targets_from_block(block, targets);
                }
            }
            StmtKind::For { pattern, body, .. } => {
                self.collect_pattern_bound_symbols(pattern, targets);
                self.collect_assignment_targets_from_block(&body, targets);
            }
            StmtKind::While { body, .. } => {
                self.collect_assignment_targets_from_block(&body, targets);
            }
            StmtKind::WhileLet { pattern, body, .. } => {
                self.collect_pattern_bound_symbols(pattern, targets);
                self.collect_assignment_targets_from_block(&body, targets);
            }
            StmtKind::Match { arms, .. } => {
                for arm in self.arena.match_arms(arms) {
                    self.collect_assignment_targets_from_block(&arm.body, targets);
                }
            }
            StmtKind::Decorated { stmt, .. } => {
                self.collect_assignment_targets_from_stmt(stmt, targets);
            }
            StmtKind::GradBlock(grad) => {
                if let Some(pattern) = grad.outputs {
                    self.collect_pattern_bound_symbols(pattern, targets);
                }
                self.collect_assignment_targets_from_block(&grad.body, targets);
            }
            _ => {}
        }
    }

    pub(crate) fn update_non_owning_binding(
        &self,
        state: &mut FuncState,
        target_sym: nsl_ast::Symbol,
        value: Option<ExprId>,
    ) {
        // An owning name was given a reference of its own for a borrow.
        if value.is_some_and(|expr| {
            self.binding_borrows(state, expr)
                && !self.owning_name_takes_reference(state, target_sym, expr)
        }) {
            state.non_owning_symbols.insert(target_sym);
        } else {
            state.non_owning_symbols.remove(&target_sym);
        }
    }

    /// Whether `expr` is a call that may hand back an argument of unknown
    /// type: see [`crate::lent_results`], and `min` and `max` of values.
    pub(crate) fn may_hand_back_unknown(&self, expr: ExprId) -> bool {
        match *self.arena.expr_kind(unparen(&self.arena, expr)) {
            ExprKind::Call { callee, args } => {
                self.lent_calls.lends(self.arena.expr_id(callee))
                    || matches!(*self.arena.expr_kind(callee), ExprKind::Ident(name)
                        if !self.registry.functions.contains_key(self.resolve_sym(name))
                            && self.extremum_hands_back(self.resolve_sym(name), self.arena.args(args)))
            }
            ExprKind::Pipe { right, .. } => {
                let target = match *self.arena.expr_kind(right) {
                    ExprKind::Call { callee, .. } => callee,
                    _ => right,
                };
                self.lent_calls.lends(self.arena.expr_id(target))
            }
            _ => false,
        }
    }

    /// Whether `expr` hands out a tensor somebody else owns, with no reference
    /// for the name bound to it.
    pub(crate) fn binding_borrows(&self, state: &FuncState, expr: ExprId) -> bool {
        // Recorded where the `if` was compiled, see `compile_if_expr`.
        let bare = unparen(&self.arena, expr);
        if state.borrowed_ifs.contains(&self.arena.expr_id(bare))
            || self.may_hand_back_unknown(bare)
        {
            return true;
        }

        if let ExprKind::Ident(source_sym) = *self.arena.expr_kind(expr)
            && (state.param_symbols.contains(&source_sym)
                || state.non_owning_symbols.contains(&source_sym)
                || state.borrowed_batch_symbols.contains(&source_sym))
        {
            return true;
        }

        // A non-Dict subscript hands out a BORROWED element: `compile_subscript`
        // lowers lists/tuples through `nsl_list_get`, which returns the stored
        // raw pointer with no retain. `let t = items[0]` therefore aliases an
        // element the container still owns, and treating it as owning let the
        // return sweep free a live element. Dict reads are the exception the
        // rest of this file already carves out (`loop_binding_rhs_is_owning`
        // encodes exactly this rule for the loop-rebind free).
        if let ExprKind::Subscript { object, .. } = *self.arena.expr_kind(expr)
            && !self.is_tensor_copy_subscript(expr)
        {
            let is_dict = matches!(
                self.node_type(self.arena.expr_id(object)),
                nsl_semantic::types::Type::Dict(_, _)
            );
            // So does a tensor read out of a tuple, which takes a
            // reference.
            if !is_dict
                && !self.reads_tuple_tensor(&self.arena, expr)
                && !self.reads_list_tensor_for_a_name(state, expr)
            {
                return true;
            }
        }

        // A name that took its own reference to a field's tensor owns it.
        if self.field_read_takes_reference(expr) {
            return false;
        }

        // A bare member access on a model instance hands out the model's own
        // field handle (no retain) — e.g. `let alias = m.w`. The binding is a
        // borrow: freeing it would free the weight itself. Marking it
        // non-owning makes the step-end cleanup skip it, makes ELTLS rebind
        // skip the old-value free, and leaves the weight its one holder.
        matches!(*self.arena.expr_kind(expr), ExprKind::MemberAccess { object, .. }
            if matches!(self.node_type(self.arena.expr_id(object)), nsl_semantic::types::Type::Model { .. }))
    }

    /// Whether a name bound to `expr`, a read of a tensor field, takes its own
    /// reference to the tensor. A struct's field always gives one. A model's
    /// field gives one when the program stores into a field of that name: the
    /// store releases what the field held, while `let old = self.h` may still
    /// be in use. Any other model field stays a borrow (see
    /// `update_non_owning_binding`).
    pub(crate) fn field_read_takes_reference(&self, expr: ExprId) -> bool {
        match *self.arena.expr_kind(expr) {
            ExprKind::Paren(inner) => self.field_read_takes_reference(inner),
            ExprKind::MemberAccess { object, member } => {
                self.node_type(self.arena.expr_id(expr)).is_tensor()
                    && match self.node_type(self.arena.expr_id(object)).strip_borrow() {
                        Type::Struct { .. } => true,
                        Type::Model { .. } => {
                            self.stored_refs.field_reassigned(self.resolve_sym(member))
                        }
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// M36: Try to compile a tensor creation as a slab-managed allocation.
    /// Returns Ok(Some(value)) if the variable is slab-planned and the RHS is a
    /// tensor creation (zeros, ones, etc.). Returns Ok(None) to fall through to normal codegen.
    pub(crate) fn try_compile_slab_tensor(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        sym: &nsl_ast::Symbol,
        expr: ExprId,
    ) -> Result<Option<Value>, CodegenError> {
        // Check if slab is active and this variable is planned
        let slab_var = match state.slab_ptr_var {
            Some(v) => v,
            None => return Ok(None),
        };
        let var_name = match self.interner.resolve(sym.0) {
            Some(n) => n.to_string(),
            None => return Ok(None),
        };
        let offset = match self.memory.slab_name_offsets.get(&var_name) {
            Some(&o) => o,
            None => return Ok(None),
        };

        // Check if the RHS is a tensor creation call (zeros, ones, rand, zeros_on)
        let is_tensor_creation = match *self.arena.expr_kind(expr) {
            ExprKind::Call { callee, .. } => match *self.arena.expr_kind(callee) {
                ExprKind::Ident(func_sym) => {
                    let func_name = self.interner.resolve(func_sym.0).unwrap_or("");
                    matches!(
                        func_name,
                        "zeros" | "ones" | "rand" | "randn" | "zeros_like"
                    )
                }
                _ => false,
            },
            // zeros_on is typically a method call: Tensor.zeros_on(shape, device)
            _ => false,
        };

        if !is_tensor_creation {
            return Ok(None);
        }

        // Extract the shape argument from the call
        let shape_val = if let ExprKind::Call { args, .. } = *self.arena.expr_kind(expr) {
            let args = self.arena.args(args);
            if args.is_empty() {
                return Ok(None);
            }
            let first_arg = args[0].value;
            self.compile_expr(builder, state, first_arg)?
        } else {
            return Ok(None);
        };

        // Compute data pointer: slab_base + offset
        let slab_ptr = builder.use_var(slab_var);
        let offset_val = builder.ins().iconst(cl_types::I64, offset as i64);
        let data_ptr =
            self.compile_call_by_name(builder, "nsl_slab_offset", &[slab_ptr, offset_val])?;

        // Determine device and dtype from the expression type
        let (device, dtype) = if let Some(ty) = self.type_map.get(&self.arena.expr_id(expr)) {
            if let Some((_shape, dt, dev)) = ty.as_tensor_parts() {
                let dev_val = match dev {
                    nsl_semantic::types::Device::Cuda(_) => 1i64,
                    nsl_semantic::types::Device::Cpu => 0i64,
                    _ => 0i64,
                };
                let dt_val = match dt {
                    nsl_semantic::types::DType::F32 => 1i64,
                    nsl_semantic::types::DType::F64 => 0i64,
                    _ => 1i64, // default GPU dtype
                };
                (dev_val, dt_val)
            } else {
                (0, 1) // fallback
            }
        } else {
            (0, 1)
        };

        let device_val = builder.ins().iconst(cl_types::I64, device);
        let dtype_val = builder.ins().iconst(cl_types::I64, dtype);

        let tensor = self.compile_call_by_name(
            builder,
            "nsl_tensor_from_slab",
            &[data_ptr, shape_val, device_val, dtype_val],
        )?;

        Ok(Some(tensor))
    }

    pub(crate) fn destructure_element_type(
        &self,
        container_ty: Option<&Type>,
        index: usize,
        rest_index: Option<usize>,
        total_patterns: usize,
    ) -> Option<Type> {
        match container_ty? {
            Type::Tuple(items) => {
                let actual_index = match rest_index {
                    Some(rest_pos) if index > rest_pos => {
                        let tail_count = total_patterns.saturating_sub(index);
                        items.len().checked_sub(tail_count)?
                    }
                    _ => index,
                };
                items.get(actual_index).cloned()
            }
            Type::List(elem_ty) => Some((**elem_ty).clone()),
            // A data loader's batch (see `compile_batch_unpack`): each name
            // takes a tensor of its own.
            Type::Dict(_, value) if value.is_tensor() => Some((**value).clone()),
            _ => None,
        }
    }

    pub(crate) fn destructure_rest_type(
        &self,
        container_ty: Option<&Type>,
        rest_index: usize,
        total_patterns: usize,
    ) -> Option<Type> {
        match container_ty? {
            Type::Tuple(items) => {
                let trailing_patterns = total_patterns.saturating_sub(rest_index + 1);
                let end = items.len().saturating_sub(trailing_patterns);
                let start = rest_index.min(end);
                Some(Type::Tuple(items[start..end].to_vec()))
            }
            Type::List(elem_ty) => Some(Type::List(Box::new((**elem_ty).clone()))),
            _ => None,
        }
    }

    /// Bind `sym` to a container slot read back as `ty`.
    pub(crate) fn bind_slot(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        sym: nsl_ast::Symbol,
        slot: Value,
        ty: Option<Type>,
        keeps_var: bool,
    ) {
        let val = self.read_slot(builder, slot, ty.as_ref().unwrap_or(&Type::Unknown));
        let cl_type = builder.func.dfg.value_type(val);
        // For a `let` (`keeps_var`), a name bound again keeps its variable:
        // with a new one, a path around the `let` would read it unset. Not
        // for a loop's names, which `predeclare_pattern` gave one to share.
        let var = match state.variables.get(&sym) {
            Some(&(var, held)) if keeps_var && held == cl_type => var,
            _ => builder.declare_var(cl_type),
        };
        builder.def_var(var, val);
        state.variables.insert(sym, (var, cl_type));
        state.pattern_bound_symbols.insert(sym);
        if let Some(ty) = ty {
            state.variable_types.insert(sym, ty);
        }
        self.note_slot(builder, state, sym, true);
    }

    /// Recursively destructure patterns from a list/tuple value.
    /// Each `PatternKind::Ident` binds a variable, `Wildcard` is skipped and
    /// `Tuple`/`List` recurse into nested `nsl_list_get` calls. With `owning`
    /// (a `let`) each name takes a reference of its own, see
    /// [`crate::tuple_ownership`]; otherwise (a `for`) the names borrow.
    pub(crate) fn compile_destructure_patterns(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        patterns: &[PatternId],
        container_val: cranelift_codegen::ir::Value,
        container_ty: Option<&Type>,
        owning: bool,
    ) -> Result<(), CodegenError> {
        if matches!(container_ty.map(Type::strip_borrow), Some(Type::Dict(..))) {
            return Err(CodegenError::new(
                "a dict cannot be unpacked: read its entries by key, as in `d[\"name\"]`. Only the \
                 batch a data loader's loop or a train step is given unpacks into its two fields",
            ));
        }
        let get_id = self.registry.runtime_fns["nsl_list_get"].0;
        let get_ref = self.module.declare_func_in_func(get_id, builder.func);
        let rest_positions: Vec<usize> = patterns
            .iter()
            .enumerate()
            .filter_map(|(i, &pat)| matches!(*self.arena.pattern_kind(pat), PatternKind::Rest(_)).then_some(i))
            .collect();
        if rest_positions.len() > 1 {
            return Err(CodegenError::new(
                "multiple rest patterns in a single destructuring pattern are not supported",
            ));
        }
        let rest_index = rest_positions.first().copied();
        let container_len = if rest_index.is_some() {
            Some(self.compile_call_by_name(builder, "nsl_list_len", &[container_val])?)
        } else {
            None
        };

        for (i, &sub_pat) in patterns.iter().enumerate() {
            let idx = match rest_index {
                Some(rest_pos) if i > rest_pos => {
                    let tail_count = builder
                        .ins()
                        .iconst(cl_types::I64, patterns.len().saturating_sub(i) as i64);
                    builder.ins().isub(container_len.unwrap(), tail_count)
                }
                _ => builder.ins().iconst(cl_types::I64, i as i64),
            };
            match *self.arena.pattern_kind(sub_pat) {
                PatternKind::Ident(sym) => {
                    let call = builder.ins().call(get_ref, &[container_val, idx]);
                    let elem = builder.inst_results(call)[0];
                    let ty = self.destructure_element_type(container_ty, i, rest_index, patterns.len());
                    if owning {
                        self.bind_element(builder, state, sym, self.arena.pattern_id(sub_pat), elem, ty)?;
                    } else {
                        self.bind_slot(builder, state, sym, elem, ty, false);
                    }
                }
                PatternKind::Wildcard => {}
                PatternKind::Tuple(nested) | PatternKind::List(nested) => {
                    // Extract the i-th element, then recurse into it
                    let call = builder.ins().call(get_ref, &[container_val, idx]);
                    let nested_val = builder.inst_results(call)[0];
                    let nested_ty =
                        self.destructure_element_type(container_ty, i, rest_index, patterns.len());
                    let nested_pats = self.arena.patterns(nested).to_vec();
                    self.compile_destructure_patterns(
                        builder,
                        state,
                        &nested_pats,
                        nested_val,
                        nested_ty.as_ref(),
                        owning,
                    )?;
                }
                PatternKind::Rest(rest_sym) => {
                    let lo = builder.ins().iconst(cl_types::I64, i as i64);
                    let hi = if i + 1 < patterns.len() {
                        let trailing = builder
                            .ins()
                            .iconst(cl_types::I64, patterns.len().saturating_sub(i + 1) as i64);
                        builder.ins().isub(container_len.unwrap(), trailing)
                    } else {
                        container_len.unwrap()
                    };
                    let step = builder.ins().iconst(cl_types::I64, 1);
                    let rest_val = self.compile_call_by_name(
                        builder,
                        "nsl_list_slice",
                        &[container_val, lo, hi, step],
                    )?;

                    if let Some(sym) = rest_sym {
                        let ty = self.destructure_rest_type(container_ty, i, patterns.len());
                        if owning {
                            self.bind_rest(builder, state, sym, self.arena.pattern_id(sub_pat), rest_val, ty)?;
                        } else {
                            self.bind_slot(builder, state, sym, rest_val, ty, false);
                        }
                    } else {
                        // With the references the slice took.
                        self.compile_call_by_name(builder, "nsl_tuple_release", &[rest_val])?;
                    }
                }
                _ => {
                    return Err(CodegenError::new(format!(
                        "unsupported pattern kind in destructuring at position {}",
                        i
                    )));
                }
            }
        }
        Ok(())
    }

    /// Shared exit for every non-Ident assignment target (dict/list set,
    /// tensor multi-dim set, struct/model field stores, adapter
    /// side-table stores): drain the statement's temporaries with the
    /// just-stored value excluded, mirroring the Ident arm's tail.
    /// These arms previously had NO drain at all (PR #433 review LOW-2),
    /// which broke in two ways:
    ///
    /// - The stored value: an OWNED temp (`d["k"] = t * 2.0`) stayed in
    ///   `tensor_temporaries`, so the NEXT statement's sweep freed it
    ///   while the container still held the raw handle — dict reads
    ///   cloned a freed tensor, list reads handed out the dangling
    ///   pointer itself, and the adapter side-table's free-on-overwrite
    ///   became a double free. `free_tensor_temporaries` DRAINS the
    ///   list (`split_off`) and skips freeing `keep`, so passing the
    ///   stored value as `keep` IS the ownership transfer into the
    ///   container: the handle leaves the sweep's reach unfree'd.
    ///   Nothing is retained for borrowed stores — per the borrow-store
    ///   convention (dict_lifetime.rs) no machinery ever releases a
    ///   container-stored borrow, so a retain would strand one
    ///   reference per store.
    /// - Sub-expression temporaries (`d["k"] = t * 2.0 + 1.0` leaves
    ///   the inner `t * 2.0`) otherwise straddle past the statement;
    ///   a region that frees the temporaries list without draining it —
    ///   the train-block step loop — then freed the straddler once per
    ///   step: double free at step 2.
    pub(crate) fn assign_container_store_tail(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        stored_val: Value,
    ) {
        self.free_tensor_temporaries(builder, state, Some(stored_val));
        self.free_linear_consumes(builder, state, Some(stored_val));
    }

    /// Tensor element write `t[i, j, ...] op= v` (`new_val` is `v`,
    /// compiled). The runtime validates arity and bounds and applies the
    /// strides. `=` stores through `nsl_tensor_set`; a compound form reads
    /// the element, computes in f64, and stores through
    /// `nsl_tensor_set_compound` with the derivative of the stored value
    /// with respect to the element it replaces (1 for `+=`/`-=`, `v` for
    /// `*=`, `1/v` for `/=`), which the tape needs: a plain store would
    /// tell it the element's old value no longer matters.
    #[allow(clippy::too_many_arguments)]
    fn compile_tensor_element_store(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        obj_val: Value,
        idx_exprs: &[ExprId],
        op: AssignOp,
        new_val: Value,
    ) -> Result<(), CodegenError> {
        let indices_list = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        for &idx_expr in idx_exprs {
            let idx_raw = self.compile_expr(builder, state, idx_expr)?;
            let idx_val = if matches!(
                self.node_type(self.arena.expr_id(idx_expr)),
                nsl_semantic::types::Type::Float
            ) {
                builder.ins().fcvt_to_sint(cl_types::I64, idx_raw)
            } else {
                idx_raw
            };
            self.compile_call_by_name(builder, "nsl_list_push", &[indices_list, idx_val])?;
        }
        let rhs_f64 = self.coerce(builder, new_val, cl_types::F64);
        let final_val = if matches!(op, AssignOp::Assign) {
            self.compile_call_by_name(builder, "nsl_tensor_set", &[obj_val, indices_list, rhs_f64])?;
            rhs_f64
        } else {
            // Read-modify-write on the element in f64.
            let old_val =
                self.compile_call_by_name(builder, "nsl_tensor_get", &[obj_val, indices_list])?;
            let one = builder.ins().f64const(1.0);
            let (stored, keep) = match op {
                AssignOp::AddAssign => (builder.ins().fadd(old_val, rhs_f64), one),
                AssignOp::SubAssign => (builder.ins().fsub(old_val, rhs_f64), one),
                AssignOp::MulAssign => (builder.ins().fmul(old_val, rhs_f64), rhs_f64),
                AssignOp::DivAssign => {
                    let inv = builder.ins().fdiv(one, rhs_f64);
                    (builder.ins().fdiv(old_val, rhs_f64), inv)
                }
                AssignOp::Assign | AssignOp::FloorDivAssign | AssignOp::ModAssign => {
                    return Err(CodegenError::new(
                        "a tensor element supports =, +=, -=, *= and /=",
                    ));
                }
            };
            self.compile_call_by_name(
                builder,
                "nsl_tensor_set_compound",
                &[obj_val, indices_list, stored, keep],
            )?;
            stored
        };
        self.compile_call_by_name(builder, "nsl_list_free", &[indices_list])?;
        // Stored value is a scalar; the drain covers index-expression and
        // RHS temporaries.
        self.assign_container_store_tail(builder, state, final_val);
        Ok(())
    }

    /// `old op new`, for a list element, dict value or field being updated in
    /// place. The value has the place's type `ty`.
    #[allow(clippy::too_many_arguments)]
    fn compile_update(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        old: Value,
        op: nsl_ast::operator::BinOp,
        new: Value,
        ty: &Type,
        value: ExprId,
    ) -> Result<Value, CodegenError> {
        let value_is_tensor = self.node_type(self.arena.expr_id(value)).is_tensor();
        if ty.is_tensor() || value_is_tensor {
            let flags = builder.ins().iconst(cl_types::I8, 0);
            return self.compile_tensor_binary_op(
                builder, state, old, new, flags, op, ty.is_tensor(), value_is_tensor,
            );
        }
        if matches!((ty, op), (Type::Str, nsl_ast::operator::BinOp::Add)) {
            let joined = self.compile_call_by_name(builder, "nsl_str_concat", &[old, new])?;
            // `old` is still the element's; only a new right-hand side is this
            // statement's own.
            let fresh = self.string_expr_is_fresh(state, value);
            self.free_string_if(builder, new, fresh)?;
            return Ok(joined);
        }
        self.compile_scalar_binop(builder, state, op, old, new, ty, true)
    }

    /// Store into a struct or model field, at `(object, offset, type)`.
    #[allow(clippy::too_many_arguments)]
    fn compile_field_store(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        (object, offset, cl_type): (Value, i32, cranelift_codegen::ir::Type),
        op: AssignOp,
        new_val: Value,
        target: ExprId,
        value: ExprId,
    ) -> Result<(), CodegenError> {
        let trusted = cranelift_codegen::ir::MemFlagsData::trusted();
        let target_node_id = self.arena.expr_id(target);
        let val = match op.binary() {
            None => new_val,
            Some(op) => {
                let old = builder.ins().load(cl_type, trusted, object, offset);
                let ty = self.node_type(target_node_id).clone();
                self.compile_update(builder, state, old, op, new_val, &ty, value)?
            }
        };
        let val = self.coerce(builder, val, cl_type);
        if self.node_type(target_node_id).is_tensor() && cl_type == cl_types::I64 {
            self.hold_in_field(builder, state, (object, offset), value, val, op)?;
        }
        builder.ins().store(trusted, val, object, offset);
        self.assign_container_store_tail(builder, state, val);
        if self.node_type(target_node_id).is_tensor()
            && cl_type == cl_types::I64
            && self.stored_into_model(target)
        {
            let slot = builder.ins().iadd_imm_s(object, i64::from(offset));
            let compound = op.binary().is_some();
            self.emit_param_written(builder, state, slot, target, value, compound)?;
        }
        Ok(())
    }

    /// Whether `target` is a field of a model.
    fn stored_into_model(&self, target: ExprId) -> bool {
        matches!(*self.arena.expr_kind(target), ExprKind::MemberAccess { object, .. }
            if matches!(self.node_type(self.arena.expr_id(object)).strip_borrow(), Type::Model { .. }))
    }

    /// Whether `val`, compiled from `value`, is a tensor no name holds, so
    /// that what it is stored in gets the one reference there is.
    fn stores_computed_tensor(
        &mut self,
        state: &mut FuncState,
        value: ExprId,
        val: Value,
    ) -> bool {
        matches!(self.get_ownership(state, val), crate::ownership_expr::Ownership::Owned)
            || self.expr_call_returns_owning_ref(value)
            || state.cleanup.tensor_temporaries.contains(&val)
    }

    /// A field keeps the tensor stored in it. A computed tensor is moved in.
    /// A named one gets a reference for the field, which the next store to
    /// the field releases, so a loop that updates a field neither reads a
    /// freed tensor nor strands the one it replaced. A computed one is released
    /// by the next store too where it is sure to be the field's alone.
    fn hold_in_field(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        (object, offset): (Value, i32),
        value: ExprId,
        val: Value,
        op: AssignOp,
    ) -> Result<(), CodegenError> {
        // `nsl_tensor_slot_hold`: 1 retains, 2 moves in, 3 hands over a
        // reference that may be a second one to what the field holds, 4 is a
        // function's result that is not known to be new, 0 is not known to be
        // the field's alone.
        let how = if op.binary().is_some() {
            2
        } else if !self.stores_computed_tensor(state, value, val) {
            1
        } else if self.hands_over_reference(state, value) {
            3
        } else if self.expr_call_returns_owning_ref(value) {
            4
        } else {
            0
        };
        let slot = builder.ins().iadd_imm_s(object, i64::from(offset));
        let how = builder.ins().iconst(cl_types::I8, how);
        self.compile_call_by_name(builder, "nsl_tensor_slot_hold", &[slot, val, how])?;
        Ok(())
    }

    pub(crate) fn compile_assign(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        target: ExprId,
        op: AssignOp,
        value: ExprId,
    ) -> Result<(), CodegenError> {
        if self.expr_is_borrowed_batch_handle(state, value) {
            return Err(CodegenError::new(
                "cannot assign a DataLoader batch handle directly; access batch fields instead",
            ));
        }
        // `t op= e` on a name is `t = t op e`, through the lowering every
        // other binary operator takes: conversion between int and float,
        // string concatenation, and for a tensor broadcasting, the tape
        // record and ownership of the result.
        let target_kind = *self.arena.expr_kind(target);
        if let (Some(op), ExprKind::Ident(_)) = (op.binary(), target_kind) {
            // The node id is the target's: the checker typed the target as
            // the type this expression produces.
            let target_id = self.arena.expr_id(target);
            let target_span = self.arena.expr_span(target);
            let desugared = self.arena.to_mut().alloc_expr_with_id(
                target_id,
                ExprKind::BinaryOp {
                    left: target,
                    op,
                    right: value,
                },
                target_span,
            );
            return self.compile_assign(builder, state, target, AssignOp::Assign, desugared);
        }
        let new_val = self.compile_loader_handle(builder, state, value)?;
        match target_kind {
            nsl_ast::expr::ExprKind::Ident(sym) => {
                let (var, cl_type) = *state.variables.get(&sym).ok_or_else(|| {
                    CodegenError::new(format!(
                        "undefined variable '{}' in assignment",
                        self.resolve_sym(sym)
                    ))
                })?;

                if state.dataloader_symbols.contains(&sym) {
                    return Err(CodegenError::new(format!(
                        "reassigning DataLoader handle '{}' is unsupported; create a new loader symbol instead",
                        self.resolve_sym(sym)
                    )));
                }

                let final_val = self.coerce(builder, new_val, cl_type);
                // The name is being assigned the value it already holds, as
                // by `x = x`, or `x = v` after `case v:`.
                let same_value = builder.use_var(var) == final_val;
                let mut took_reference = false;

                // ELTLS §6.5: consult RHS ownership for Assign and emit the
                // correct transfer/retain path for tensor-typed values.
                // Require the Cranelift value to be I64 AND semantic type to
                // be a real tensor (NOT indeterminate). Also skip inside
                // dtype methods where slot contents may be scalars.
                let value_node_id = self.arena.expr_id(value);
                if matches!(op, AssignOp::Assign) {
                    let rhs_ty = self.node_type(value_node_id).clone();
                    let val_is_ptr = builder.func.dfg.value_type(final_val) == cl_types::I64;
                    if val_is_ptr && rhs_ty.is_tensor() && !state.flags.in_dtype_method {
                        use crate::ownership_expr::Ownership;
                        // Upgrade Unknown to Owned when the RHS is a call
                        // contractually returning an owning ref — the exact
                        // twin of the Return handler's upgrade above (ELTLS
                        // §6.5). Without it, `x = self.norm.forward(x)`
                        // (model-method results carry no ELTLS registration)
                        // took the conservative retain below and double-owned
                        // the result: the variable's single release left one
                        // reference behind — one stranded block per
                        // assignment, measured as the final-norm strand on
                        // every Coder-50M forward (the `x = ...` twin of the
                        // `return rmsnorm(...)` leak).
                        let mut own = self.get_ownership(state, final_val);
                        if matches!(own, Ownership::Unknown)
                            && self.expr_call_returns_owning_ref(value)
                        {
                            own = Ownership::Owned;
                        }
                        took_reference = true;
                        match own {
                            Ownership::Owned => {
                                self.consume_ownership(state, final_val);
                            }
                            // A lent value is an operator's operand and
                            // does not get here; it would be shared.
                            Ownership::BorrowedFromVar(_)
                            | Ownership::BorrowedWeight
                            | Ownership::Lent => {
                                let _ = self.compile_call_by_name(
                                    builder,
                                    "nsl_tensor_retain",
                                    &[final_val],
                                );
                            }
                            Ownership::Unknown => {
                                let _ = self.compile_call_by_name(
                                    builder,
                                    "nsl_tensor_retain",
                                    &[final_val],
                                );
                                self.note_unknown_fallback(state, final_val);
                            }
                        }
                    }
                }
                // `q = z` of unknown type: as `let q = z`, both names release
                // what they hold.
                if matches!(op, AssignOp::Assign)
                    && builder.func.dfg.value_type(final_val) == cl_types::I64
                    && self.node_type(value_node_id).is_indeterminate()
                    && Self::names_releasing_local(&self.arena, state, value)
                {
                    self.retain_unknown(builder, final_val)?;
                    took_reference = true;
                }
                // ELTLS §6.5: release the old value before overwriting it --
                // after the new one has its reference, since they may be one
                // tensor. A value of unknown type that no name releases gets
                // no reference, so where it is the old one, that keeps its
                // own.
                took_reference |= self.hands_its_own_reference(value);
                if took_reference || !same_value {
                    let incoming = (!took_reference && self.may_hand_back_unknown(value))
                        .then_some(final_val);
                    self.eltls_clear_old_slot_unless(builder, state, sym, incoming);
                }
                builder.def_var(var, final_val);
                if matches!(op, AssignOp::Assign) {
                    if self.expr_is_dataloader_handle(state, value) {
                        state.dataloader_symbols.insert(sym);
                    } else {
                        state.dataloader_symbols.remove(&sym);
                    }
                    // `q = (p)` borrows as `q = p` does, unless a reference
                    // was taken above: that one is the name's to release.
                    let source = if took_reference {
                        value
                    } else {
                        unparen(&self.arena, value)
                    };
                    self.update_non_owning_binding(state, sym, Some(source));
                }
                // `+=` and its kin always make a new value.
                let assigned = matches!(op, AssignOp::Assign).then_some(value);
                self.note_binding(builder, state, sym, assigned, took_reference);
                // Free intermediate tensor temporaries (keep final_val which is now owned by the variable)
                self.free_tensor_temporaries(builder, state, Some(final_val));
                // M38b: Free linear tensors consumed during this assignment's RHS
                self.free_linear_consumes(builder, state, Some(final_val));
            }
            nsl_ast::expr::ExprKind::Subscript { object, index } => {
                if self.expr_is_borrowed_batch_handle(state, object) {
                    return Err(CodegenError::new(
                        "cannot mutate a DataLoader batch dict directly; bind or replace batch fields instead",
                    ));
                }
                let obj_val = self.compile_expr(builder, state, object)?;
                let obj_type = self.node_type(self.arena.expr_id(object)).clone();
                let sub_kind = *self.arena.subscript(index);
                match sub_kind {
                    // `t[i] = v` on a tensor is the one-index element write.
                    // It fell through to `nsl_list_set` below, whose value
                    // operand is an integer: a float value failed Cranelift's
                    // verifier, and an integer one read the tensor header as
                    // a list (a misaligned-pointer panic in `list.rs`).
                    SubscriptKind::Index(idx_expr) if obj_type.is_tensor() => {
                        self.compile_tensor_element_store(
                            builder,
                            state,
                            obj_val,
                            &[idx_expr],
                            op,
                            new_val,
                        )?;
                    }
                    // `blocks[i] = block` on a `[Block; N]` field: N inline
                    // element pointers, as `compile_subscript` reads them. The
                    // list path below took the array for a list header.
                    SubscriptKind::Index(idx_expr)
                        if matches!(obj_type.strip_borrow(), Type::FixedModelArray { .. }) =>
                    {
                        let Type::FixedModelArray { size, .. } = obj_type.strip_borrow() else {
                            unreachable!("guarded above");
                        };
                        let size = *size;
                        if op.binary().is_some() {
                            return Err(CodegenError::new(
                                "a model array element cannot be updated with an operator; assign a model to it",
                            ));
                        }
                        if let ExprKind::IntLiteral(i) = *self.arena.expr_kind(idx_expr)
                            && !(0..size).contains(&i)
                        {
                            return Err(CodegenError::new(format!(
                                "index {i} is out of range for a model array of {size} element(s)"
                            )));
                        }
                        let idx_val = self.compile_expr(builder, state, idx_expr)?;
                        // An `int32` index, at the width of the address.
                        let idx_val = self.coerce_arg(builder, idx_val, cl_types::I64);
                        let zero = builder.ins().iconst(cl_types::I64, 0);
                        let limit = builder.ins().iconst(cl_types::I64, size);
                        let non_negative =
                            builder.ins().icmp(IntCC::SignedGreaterThanOrEqual, idx_val, zero);
                        let below_limit = builder.ins().icmp(IntCC::SignedLessThan, idx_val, limit);
                        let in_range = builder.ins().band(non_negative, below_limit);
                        let message = "nsl: model array index out of range";
                        self.intern_string(message)?;
                        let message_ptr = self.compile_string_literal(builder, message)?;
                        self.compile_call_by_name(builder, "nsl_assert", &[in_range, message_ptr])?;
                        let offset = builder.ins().imul_imm_s(idx_val, 8);
                        let addr = builder.ins().iadd(obj_val, offset);
                        builder.ins().store(MemFlagsData::trusted(), new_val, addr, 0);
                        self.assign_container_store_tail(builder, state, new_val);
                    }
                    // Reads of a `[Tensor; N]` element borrow it for as long as
                    // the model lives, so no store may release it.
                    SubscriptKind::Index(_)
                        if matches!(obj_type.strip_borrow(), Type::FixedTensorArray { .. }) =>
                    {
                        return Err(CodegenError::new(
                            "an element of a `[Tensor; N]` field cannot be assigned; write into the \
                             tensor it holds (`x[i][j] = v`), or keep tensors that change in separate \
                             fields or a list",
                        ));
                    }
                    SubscriptKind::Index(idx_expr) => {
                        let idx_val = self.compile_expr(builder, state, idx_expr)?;
                        let is_dict = matches!(obj_type, nsl_semantic::types::Type::Dict { .. });

                        let elem_ty = match &obj_type {
                            Type::List(elem) | Type::Dict(_, elem) => elem.as_ref().clone(),
                            _ => Type::Unknown,
                        };
                        let (get, set) = if is_dict {
                            // A tensor is only computed with: the dict may
                            // go on to release it.
                            let get = if elem_ty.is_tensor() {
                                "nsl_dict_peek_str"
                            } else {
                                "nsl_dict_get_str"
                            };
                            (get, "nsl_dict_set_str")
                        } else {
                            ("nsl_list_get", "nsl_list_set")
                        };
                        // A list freed with its tensors holds a reference
                        // to each, and gives up the one it replaces.
                        let holds = state.owned.holds_tensors(&self.arena, object);
                        // Another list of tensors may give up the reference it
                        // has to a slot's, see `list_may_release`.
                        let releasing_list = !holds
                            && matches!(obj_type.strip_borrow(), Type::List(e) if e.is_tensor())
                            && self.containers_release_here(state);
                        let final_val = match op.binary() {
                            None => new_val,
                            Some(op) => {
                                // Read with a reference of the statement's,
                                // so that the slot keeps the list's own.
                                let counted = releasing_list && state.holds.within_statement();
                                let get = if counted { "nsl_list_get_tensor" } else { get };
                                let slot =
                                    self.compile_call_by_name(builder, get, &[obj_val, idx_val])?;
                                let old = self.read_slot(builder, slot, &elem_ty);
                                if counted {
                                    state.holds.push(old);
                                }
                                self.compile_update(builder, state, old, op, new_val, &elem_ty, value)?
                            }
                        };
                        // Whether a dict may release what it is now given.
                        // An operator's result is new, and the dict takes
                        // this statement's reference to it.
                        let mut owned = op.binary().is_some()
                            && elem_ty.is_tensor()
                            && ((is_dict && self.containers_release_here(state)) || releasing_list);
                        if holds && op.binary().is_some() {
                            // The operator's result is new and only this
                            // statement's: the list takes that reference.
                            self.consume_ownership(state, final_val);
                        } else if holds {
                            self.hand_to_tensor_list(builder, state, value, final_val)?;
                        } else if op.binary().is_none() {
                            let handed = self.hand_to_container(builder, state, value, final_val);
                            owned = if is_dict {
                                self.dict_may_release(state, value, handed)
                            } else {
                                releasing_list && self.list_may_release(state, value, handed)
                            };
                        }
                        let slot = self.element_slot(builder, final_val, &elem_ty);
                        let set = match (holds, owned) {
                            (true, _) => "nsl_list_replace_tensor",
                            (false, true) if is_dict => "nsl_dict_set_owned",
                            (false, true) => "nsl_list_set_owned",
                            (false, false) => set,
                        };
                        // As for `append`, see `compile_list_method_call`.
                        let set = if state.owned.counts_store(self.arena.expr_id(value)) {
                            "nsl_list_set_shared"
                        } else {
                            debug_assert!(
                                !state.owned.frees_list(&self.arena, value),
                                "a freed list was lent"
                            );
                            set
                        };
                        self.compile_call_by_name(builder, set, &[obj_val, idx_val, slot])?;
                        if is_dict {
                            // The dict copied a key made for this store.
                            self.free_consumed_str(builder, state, idx_expr, idx_val)?;
                        }
                        if holds {
                            // The list has its own, so the value's temporary
                            // is released like any other.
                            self.free_tensor_temporaries(builder, state, None);
                        } else {
                            self.assign_container_store_tail(builder, state, final_val);
                        }
                    }
                    SubscriptKind::MultiDim(dims) => {
                        if !obj_type.is_tensor() && !obj_type.is_indeterminate() {
                            return Err(CodegenError::new(format!(
                                "multi-dim subscript assignment requires a tensor, got {obj_type:?}"
                            )));
                        }
                        let dim_ids = self.arena.subscript_slice(dims).to_vec();
                        let mut idx_exprs = Vec::with_capacity(dim_ids.len());
                        for dim_id in dim_ids {
                            let SubscriptKind::Index(idx_expr) = *self.arena.subscript(dim_id) else {
                                return Err(CodegenError::new(
                                    "mixed index/slice in multi-dim tensor subscript \
                                     assignment is not supported",
                                ));
                            };
                            idx_exprs.push(idx_expr);
                        }
                        self.compile_tensor_element_store(
                            builder, state, obj_val, &idx_exprs, op, new_val,
                        )?;
                    }
                    _ => return Err(CodegenError::new("only simple index assignment supported")),
                }
            }
            nsl_ast::expr::ExprKind::MemberAccess { object, member } => {
                // The slot is the first of the array's element pointers, not a
                // pointer to an array: a store here would replace element 0
                // with the address of the other array.
                let target_node_id = self.arena.expr_id(target);
                if matches!(
                    self.node_type(target_node_id).strip_borrow(),
                    Type::FixedModelArray { .. }
                ) {
                    return Err(CodegenError::new(format!(
                        "a whole model array cannot be assigned; assign its elements (`{}[i] = ...`)",
                        self.resolve_sym(member)
                    )));
                }
                if matches!(
                    self.node_type(target_node_id).strip_borrow(),
                    Type::FixedTensorArray { .. }
                ) {
                    return Err(CodegenError::new(format!(
                        "`{}` is a `[Tensor; N]` field and cannot be assigned",
                        self.resolve_sym(member)
                    )));
                }
                let obj_val = self.compile_expr(builder, state, object)?;
                let member_name = self.resolve_sym(member).to_string();
                let obj_type = self.node_type(self.arena.expr_id(object)).clone();
                if let nsl_semantic::types::Type::Struct { name, .. } = &obj_type {
                    let struct_name = self.resolve_sym(*name).to_string();
                    if let Some(layout) = self.types.struct_layouts.get(&struct_name).cloned() {
                        for field in &layout.fields {
                            if field.name == member_name {
                                let place = (obj_val, field.offset as i32, field.cl_type);
                                return self.compile_field_store(
                                    builder, state, place, op, new_val, target, value,
                                );
                            }
                        }
                        return Err(CodegenError::new(format!(
                            "struct '{struct_name}' has no field '{member_name}'"
                        )));
                    }
                }
                if let nsl_semantic::types::Type::Model { name, .. } = &obj_type {
                    let model_name = self.resolve_sym(*name).to_string();
                    // B.2.1 Task 5.5: synthesized adapter field assignment —
                    // store the new tensor pointer into the model's
                    // side-table slot rather than a struct field. Mirrors
                    // the read-through in `expr/access.rs`.
                    if crate::expr::access::is_synthesized_adapter_field_name(&member_name) {
                        if matches!(op, AssignOp::Assign)
                            && let Some(layout) =
                                self.types.struct_layouts.get(&model_name).cloned()
                            && let Some(slot_off) = layout.adapter_sidetable_offset
                        {
                            let index = self
                                .adapter_field_index(&model_name, &member_name)
                                .ok_or_else(|| {
                                    CodegenError::new(format!(
                                        "synthesized adapter field '{member_name}' \
                                                 not found for model '{model_name}' in \
                                                 current WRGA plan"
                                    ))
                                })?;
                            let table_ptr = builder.ins().load(
                                cl_types::I64,
                                cranelift_codegen::ir::MemFlagsData::trusted(),
                                obj_val,
                                slot_off as i32,
                            );
                            let byte_off = (index * 8) as i32;
                            // Free the existing tensor in the slot
                            // before overwriting (side-table owns
                            // the tensors it holds). A named value
                            // stays its name's too, so the table takes
                            // a reference of its own, first: the value
                            // may be what the slot already holds.
                            if !self.stores_computed_tensor(state, value, new_val) {
                                self.compile_call_by_name(
                                    builder,
                                    "nsl_tensor_retain",
                                    &[new_val],
                                )?;
                            }
                            let old_ptr = builder.ins().load(
                                cl_types::I64,
                                cranelift_codegen::ir::MemFlagsData::trusted(),
                                table_ptr,
                                byte_off,
                            );
                            self.compile_call_by_name(
                                builder,
                                "nsl_tensor_free_if_valid",
                                &[old_ptr],
                            )?;
                            builder.ins().store(
                                cranelift_codegen::ir::MemFlagsData::trusted(),
                                new_val,
                                table_ptr,
                                byte_off,
                            );
                            // The side-table owns its tensors and
                            // frees the old slot on overwrite — a
                            // swept owned temp here became a later
                            // double free.
                            self.assign_container_store_tail(builder, state, new_val);
                            let slot = builder.ins().iadd_imm_s(table_ptr, i64::from(byte_off));
                            self.emit_param_written(builder, state, slot, target, value, false)?;
                            return Ok(());
                        }
                        return Err(CodegenError::new(format!(
                            "compound-assign to synthesized adapter field \
                             '{member_name}' is not supported"
                        )));
                    }
                    if let Some(layout) = self.types.struct_layouts.get(&model_name).cloned() {
                        for field in &layout.fields {
                            if field.name == member_name {
                                let place = (obj_val, field.offset as i32, field.cl_type);
                                return self.compile_field_store(
                                    builder, state, place, op, new_val, target, value,
                                );
                            }
                        }
                        return Err(CodegenError::new(format!(
                            "model '{model_name}' has no field '{member_name}'"
                        )));
                    }
                }
                return Err(CodegenError::new(format!(
                    "member assignment not supported for .{member_name}"
                )));
            }
            _ => {
                return Err(CodegenError::new(
                    "only variable/subscript/member assignment supported in M4",
                ))
            }
        }
        Ok(())
    }

    /// True when every VarDecl/Assign binding of `sym` in the block —
    /// including nested if/loop/match blocks, which rebind the SAME slot
    /// (this lowering has no block-level scoping) — has an owning RHS.
    pub(crate) fn sym_bindings_all_owning_in_block(
        &self,
        state: &FuncState,
        block: &Block,
        sym: nsl_ast::Symbol,
    ) -> bool {
        self.arena
            .stmts(block.stmts)
            .iter()
            .all(|&s| self.sym_bindings_all_owning_in_stmt(state, s, sym))
    }

    pub(crate) fn pattern_binds_sym(&self, pattern: PatternId, sym: nsl_ast::Symbol) -> bool {
        let mut bound = std::collections::HashSet::new();
        self.collect_pattern_bound_symbols(pattern, &mut bound);
        bound.contains(&sym)
    }

    pub(crate) fn sym_bindings_all_owning_in_stmt(
        &self,
        state: &FuncState,
        stmt: StmtId,
        sym: nsl_ast::Symbol,
    ) -> bool {
        match *self.arena.stmt_kind(stmt) {
            StmtKind::VarDecl { pattern, value, .. } => {
                if let nsl_ast::pattern::PatternKind::Ident(s) = *self.arena.pattern_kind(pattern) {
                    if s == sym {
                        // The RHS must be owning AND tensor-typed: an armed
                        // clear on an INT slot hands the integer to
                        // free_if_valid, whose magic probe dereferences any
                        // 8-aligned value >= 0x10000.
                        return value.is_none_or(|e| {
                            self.loop_binding_rhs_is_owning(Some(state), e)
                                && matches!(self.node_type(self.arena.expr_id(e)),
                                            ty if ty.is_tensor() || ty.is_indeterminate())
                        });
                    }
                    return true;
                }
                // Destructuring (`let (y, z) = value`): owning where the
                // name takes a reference of its own, see `tuple_ownership`.
                if !self.pattern_binds_sym(pattern, sym) {
                    return true;
                }
                let (nsl_ast::pattern::PatternKind::Tuple(patterns)
                | nsl_ast::pattern::PatternKind::List(patterns)) = *self.arena.pattern_kind(pattern)
                else {
                    return false;
                };
                let ty = value.map(|e| self.node_type(self.arena.expr_id(e)));
                let patterns_vec = self.arena.patterns(patterns).to_vec();
                let mut leaves = Vec::new();
                crate::tuple_ownership::pattern_leaves(self, &patterns_vec, ty, &mut leaves);
                let mut named = leaves.iter().filter(|(s, ..)| *s == sym).peekable();
                // Not a leaf: a `*rest` name, which takes a list.
                named.peek().is_some()
                    && named.all(|(_, id, ty)| {
                        ty.as_ref().is_some_and(Type::is_tensor)
                            && self.stored_refs.releases_on_rebind(*id)
                    })
            }
            StmtKind::Assign { target, value, .. } => {
                if let ExprKind::Ident(s) = *self.arena.expr_kind(target)
                    && s == sym
                {
                    return self.loop_binding_rhs_is_owning(Some(state), value)
                        && matches!(self.node_type(self.arena.expr_id(value)),
                                    ty if ty.is_tensor() || ty.is_indeterminate());
                }
                true
            }
            StmtKind::If {
                then_block,
                elif_clauses,
                else_block,
                ..
            } => {
                self.sym_bindings_all_owning_in_block(state, &then_block, sym)
                    && self
                        .arena
                        .elifs(elif_clauses)
                        .iter()
                        .all(|elif| self.sym_bindings_all_owning_in_block(state, &elif.1, sym))
                    && else_block
                        .as_ref()
                        .is_none_or(|b| self.sym_bindings_all_owning_in_block(state, b, sym))
            }
            // Loop/while-let/match patterns bind borrowed elements (list
            // members via nsl_list_get, match subjects) into the SAME slot
            // when the name shadows an armed sym — that's a non-owning
            // binding of `sym`.
            StmtKind::For { pattern, body, .. } | StmtKind::WhileLet { pattern, body, .. } => {
                !self.pattern_binds_sym(pattern, sym)
                    && self.sym_bindings_all_owning_in_block(state, &body, sym)
            }
            StmtKind::While { body, .. } => self.sym_bindings_all_owning_in_block(state, &body, sym),
            StmtKind::Match { arms, .. } => self.arena.match_arms(arms).iter().all(|arm| {
                !self.pattern_binds_sym(arm.pattern, sym)
                    && self.sym_bindings_all_owning_in_block(state, &arm.body, sym)
            }),
            StmtKind::Decorated { stmt, .. } => self.sym_bindings_all_owning_in_stmt(state, stmt, sym),
            // A grad block binds its outputs, each a reference of its own,
            // and whatever its body's statements bind.
            StmtKind::GradBlock(grad) => {
                let outputs = match grad.outputs {
                    Some(pattern) if self.pattern_binds_sym(pattern, sym) => {
                        match *self.arena.pattern_kind(pattern) {
                            nsl_ast::pattern::PatternKind::Tuple(parts) => self
                                .arena
                                .patterns(parts)
                                .iter()
                                .filter(|&&p| self.pattern_binds_sym(p, sym))
                                .all(|&p| {
                                    self.stored_refs
                                        .releases_on_rebind(self.arena.pattern_id(p))
                                }),
                            _ => false,
                        }
                    }
                    _ => true,
                };
                outputs && self.sym_bindings_all_owning_in_block(state, &grad.body, sym)
            }
            // Opaque block constructs compile their bodies against the SAME
            // FuncState but through their own lowering — this walker cannot
            // see their bindings. Presence of one vetoes the sym.
            StmtKind::TrainBlock(_)
            | StmtKind::DistillBlock(_)
            | StmtKind::QuantBlock(_)
            | StmtKind::ServeBlock(_) => false,
            _ => true,
        }
    }

    /// Does this RHS hand back a reference the binding OWNS?
    /// False for the raw-pointer-copy forms: ident references (no retain),
    /// member access that shares the stored handle (see
    /// `field_read_takes_reference`), and subscripts of a list, a tuple or a value of unknown
    /// type — compile_subscript lowers those through nsl_list_get, which
    /// shares the stored element with no retain. A dict subscript clones a
    /// tensor, and a tensor subscript makes one. Match/block expressions do
    /// not retain their arm results (unlike if-expressions, which do), so
    /// they are vetoed too. Calls, method calls, and operators produce
    /// fresh results.
    pub(crate) fn loop_binding_rhs_is_owning(
        &self,
        state: Option<&FuncState>,
        expr: ExprId,
    ) -> bool {
        match *self.arena.expr_kind(expr) {
            ExprKind::Ident(_) => false,
            // `x.T` hands back a view of its own, and `batch.x` on a dict clones
            // the entry, as `batch["x"]` does.
            ExprKind::MemberAccess { object, .. } => {
                self.is_tensor_transpose_property(expr)
                    || self.field_read_takes_reference(expr)
                    || (matches!(
                        self.node_type(self.arena.expr_id(object)),
                        nsl_semantic::types::Type::Dict(_, _)
                    ) && self.node_type(self.arena.expr_id(expr)).is_tensor())
            }
            ExprKind::BlockExpr(_) => false,
            ExprKind::Call { .. } | ExprKind::Pipe { .. } => !self.may_hand_back_unknown(expr),
            ExprKind::Paren(inner) => self.loop_binding_rhs_is_owning(state, inner),
            ExprKind::IfExpr {
                then_expr,
                else_expr,
                ..
            } => {
                self.hands_its_own_reference(expr)
                    || (self.loop_binding_rhs_is_owning(state, then_expr)
                        && self.loop_binding_rhs_is_owning(state, else_expr))
            }
            ExprKind::Subscript { object, .. } => {
                matches!(
                    self.node_type(self.arena.expr_id(object)),
                    nsl_semantic::types::Type::Dict(_, _)
                ) || self.is_tensor_copy_subscript(expr)
                    || self.reads_tuple_tensor(&self.arena, expr)
                    || state.is_some_and(|s| self.reads_list_tensor_for_a_name(s, expr))
            }
            _ => true,
        }
    }
}
