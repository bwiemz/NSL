use cranelift_codegen::ir::{types as cl_types, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;
use nsl_abi::format_spec::{FormatSpec, ValueClass};

use nsl_ast::arena::ExprId;
use nsl_ast::expr::{CompGenerator, ExprKind, FStringPart, SubscriptKind};
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::new_tensors::Rests;
use crate::tuple_ownership::unparen;
use crate::types::{is_float_type, is_int_type, pointer_type};

/// What reference a comprehension's list takes to each element.
#[derive(Clone, Copy)]
pub(super) enum Elements {
    /// As any list: a computed tensor moves in and a named one is retained,
    /// and nothing releases them.
    Stored,
    /// The list is freed with its tensors, so it holds one to each.
    Held,
    /// The argument of `stack` or `tensor_cat`, released with its tensors
    /// once the call returns.
    ForOneCall,
}

/// What [`Compiler::hand_to_container`] did for the container.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Handed {
    /// No reference: not a tensor, or one the container only borrows.
    Nothing,
    /// The statement's own reference is now the container's.
    Moved,
    /// A second reference was taken for the container.
    Retained,
}

impl Compiler<'_> {
    pub(crate) fn compile_string_literal(
        &mut self,
        builder: &mut FunctionBuilder,
        s: &str,
    ) -> Result<Value, CodegenError> {
        // Auto-intern if not already in pool (handles strings inside train blocks,
        // callbacks, and dict member access keys that the collection pass missed)
        if !self.string_pool.contains_key(s) {
            self.intern_string(s)?;
        }
        let data_id = self.string_pool[s];
        let gv = self.module.declare_data_in_func(data_id, builder.func);
        Ok(builder.ins().symbol_value(pointer_type(), gv))
    }

    /// `takes_tensors`: the list is freed with its tensors, so it takes a
    /// reference of its own to each.
    pub(crate) fn compile_list_literal(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        elements: &[ExprId],
        list_ty: &Type,
        takes_tensors: bool,
    ) -> Result<Value, CodegenError> {
        // `[1, 2.5]` is a list of floats: each element is stored as the
        // list's element type, not as its own.
        let elem_ty = match list_ty {
            Type::List(elem) => elem.as_ref().clone(),
            _ => Type::Unknown,
        };
        let new_id = self.registry.runtime_fns["nsl_list_new"].0;
        let new_ref = self.module.declare_func_in_func(new_id, builder.func);
        let call = builder.ins().call(new_ref, &[]);
        let list_ptr = builder.inst_results(call)[0];

        let push_id = self.registry.runtime_fns["nsl_list_push"].0;
        let push_ref = self.module.declare_func_in_func(push_id, builder.func);
        for &elem in elements {
            let val = self.compile_expr(builder, state, elem)?;
            let slot = self.element_slot(builder, val, &elem_ty);
            if takes_tensors {
                builder.ins().call(push_ref, &[list_ptr, slot]);
                self.hand_to_tensor_list(builder, state, elem, val)?;
                continue;
            }
            // A computed tensor moves into the list: the statement-end sweep
            // freed it under the list and reads then hit freed memory. A
            // named one is retained only when the list outlives the name.
            let outlives = self.stored_refs.outlives(self.arena.expr_id(elem));
            let handed = self.store_in_new_container(builder, state, elem, val, outlives);
            if self.list_may_release(state, elem, handed) {
                self.compile_call_by_name(builder, "nsl_list_push_owned", &[list_ptr, slot])?;
            } else {
                builder.ins().call(push_ref, &[list_ptr, slot]);
            }
        }
        Ok(list_ptr)
    }

    /// The list argument of `stack` and `tensor_cat`, which only read it. A
    /// tensor computed for a literal written there (`x.to(f32)`, `a * 2.0`)
    /// is the statement's to free: moved into the list it was never released,
    /// since nothing releases what a list holds. A comprehension of tensors
    /// written there holds a reference to each. The caller gives the list up
    /// after the call with [`Self::free_read_only_list`]. Any other
    /// expression is compiled as it is.
    pub(crate) fn compile_read_only_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        list: ExprId,
    ) -> Result<Value, CodegenError> {
        if let Some((element, generators)) = self.tensor_comprehension(state, list) {
            let takes = Elements::ForOneCall;
            return self.compile_list_comp(builder, state, element, &generators, takes);
        }
        let ExprKind::ListLiteral(elements) = *self.arena.expr_kind(list) else {
            return self.compile_nested_expr(builder, state, list);
        };
        let elements = self.arena.exprs(elements).to_vec();
        let list_ptr = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        for elem in elements {
            let val = self.compile_nested_expr(builder, state, elem)?;
            self.compile_call_by_name(builder, "nsl_list_push", &[list_ptr, val])?;
        }
        Ok(list_ptr)
    }

    /// Give up the list [`Self::compile_read_only_list`] made for `list`,
    /// once the call that read it has returned.
    pub(crate) fn free_read_only_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
        list: ExprId,
        list_val: Value,
    ) -> Result<(), CodegenError> {
        if self.tensor_comprehension(state, list).is_some() {
            self.compile_call_by_name(builder, "nsl_list_release_tensors", &[list_val])?;
            return Ok(());
        }
        self.free_shape_literal(builder, list, list_val)
    }

    /// The parts of `expr`, when it is a comprehension of tensors.
    fn tensor_comprehension(
        &self,
        state: &FuncState,
        expr: ExprId,
    ) -> Option<(ExprId, Vec<CompGenerator>)> {
        match *self.arena.expr_kind(unparen(&self.arena, expr)) {
            // In a dtype method a value typed as a tensor may be one element.
            ExprKind::ListComp {
                element,
                generators,
            } if self.node_type(self.arena.expr_id(element)).is_tensor()
                && !state.flags.in_dtype_method =>
            {
                Some((element, self.arena.comp_gens(generators).to_vec()))
            }
            _ => None,
        }
    }

    fn hand_to_call_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        element: ExprId,
        val: Value,
    ) -> Result<(), CodegenError> {
        use crate::ownership_expr::Ownership;
        if self.hands_over_reference(state, element)
            && (matches!(self.get_ownership(state, val), Ownership::Owned)
                || self.expr_call_returns_owning_ref(element))
        {
            self.consume_ownership(state, val);
            return Ok(());
        }
        self.hand_to_tensor_list(builder, state, element, val)
    }

    pub(crate) fn hands_over_reference(&self, state: &FuncState, expr: ExprId) -> bool {
        let mut rests = Rests::default();
        let new = self.with_values(|values| values.is_new(&self.arena, expr, &mut rests));
        self.expr_is_owning_tensor_method_call(expr)
            || (new
                && rests.functions.iter().all(|f| self.handle_returns.contains(f))
                // A local of a builtin's name is called instead of it.
                && rests.names.iter().all(|name| !state.variables.contains_key(name)))
    }

    pub(crate) fn dict_may_release(&self, state: &FuncState, expr: ExprId, handed: Handed) -> bool {
        if handed == Handed::Nothing || !self.containers_release_here(state) {
            return false;
        }
        if let ExprKind::Ident(name) = *self.arena.expr_kind(unparen(&self.arena, expr)) {
            // The name keeps its reference, so the dict needs its own.
            return handed == Handed::Retained && state.owned.releases_from_dict(name);
        }
        self.is_made_here(state, expr)
    }

    pub(crate) fn list_may_release(&self, state: &FuncState, expr: ExprId, handed: Handed) -> bool {
        if handed == Handed::Nothing || !self.containers_release_here(state) {
            return false;
        }
        if let ExprKind::Ident(name) = *self.arena.expr_kind(unparen(&self.arena, expr)) {
            return handed == Handed::Retained && state.owned.releases_from_list(name);
        }
        self.is_made_here(state, expr)
    }

    fn reads_releasing_list(&self, state: &FuncState, expr: ExprId) -> bool {
        matches!(*self.arena.expr_kind(expr), ExprKind::Subscript { object, index }
            if matches!(self.arena.subscript(index), SubscriptKind::Index(_))
                && matches!(self.node_type(self.arena.expr_id(object)).strip_borrow(), Type::List(e) if e.is_tensor())
                && !state.owned.holds_tensors(&self.arena, object))
            && self.node_type(self.arena.expr_id(expr)).is_tensor()
            && self.containers_release_here(state)
    }

    pub(crate) fn reads_list_tensor_for_a_name(&self, state: &FuncState, expr: ExprId) -> bool {
        let expr = unparen(&self.arena, expr);
        state.owned.reads_for_a_name(self.arena.expr_id(expr))
            && self.reads_releasing_list(state, expr)
    }

    pub(crate) fn reads_list_tensor_for_the_statement(&self, state: &FuncState, expr: ExprId) -> bool {
        state.owned.reads_for_the_statement(self.arena.expr_id(expr))
            && state.holds.within_statement()
            && self.reads_releasing_list(state, expr)
    }

    fn is_made_here(&self, state: &FuncState, expr: ExprId) -> bool {
        let mut rests = Rests::default();
        self.with_values(|values| values.is_new(&self.arena, expr, &mut rests))
            && rests.functions.iter().all(|f| self.new_returns.contains(f))
            // A local of a builtin's name is called instead of it.
            && rests.names.iter().all(|name| !state.variables.contains_key(name))
    }

    pub(crate) fn containers_release_here(&self, state: &FuncState) -> bool {
        !(state.flags.in_ad_block
            || state.flags.in_dtype_method
            || self.features.linear_types_enabled
            || self.features.source_ad_enabled)
    }

    fn holds_itself(&self, state: &FuncState, expr: ExprId) -> bool {
        let ExprKind::Ident(name) = *self.arena.expr_kind(unparen(&self.arena, expr)) else {
            return true;
        };
        state.variables.contains_key(&name)
            && !state.param_symbols.contains(&name)
            && !state.non_owning_symbols.contains(&name)
            && !state.borrowed_batch_symbols.contains(&name)
    }

    pub(crate) fn store_in_new_container(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
        val: Value,
        outlives: bool,
    ) -> Handed {
        use crate::ownership_expr::Ownership;
        let ty = self.node_type(self.arena.expr_id(expr));
        let tensor = ty.is_tensor();
        let optional = matches!(ty, Type::Optional(inner) if inner.is_tensor());
        // The reference taken for a borrowed value is not one the container
        // may give up.
        if self.retain_borrowed_value(builder, expr, val) {
            return Handed::Nothing;
        }
        if !(tensor || optional) || builder.func.dfg.value_type(val) != cl_types::I64 {
            self.retain_kept_unknown(builder, state, expr, val);
            return Handed::Nothing;
        }
        if tensor
            && (outlives
                || matches!(self.get_ownership(state, val), Ownership::Owned)
                || self.expr_call_returns_owning_ref(expr)
                || state.cleanup.tensor_temporaries.contains(&val)
                || state.cleanup.match_aliases.contains(&val))
        {
            return self.hand_to_container(builder, state, expr, val);
        }
        if !(state.flags.in_dtype_method
            || self.stored_refs.only_read(self.arena.expr_id(expr)) && self.holds_itself(state, expr))
        {
            // In a dtype method a value typed as a tensor may be one element.
            let _ = self.compile_call_by_name(builder, "nsl_tensor_lend_uncounted", &[val]);
        }
        Handed::Nothing
    }

    pub(crate) fn hand_to_container(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
        val: Value,
    ) -> Handed {
        use crate::ownership_expr::Ownership;
        // The reference taken for a borrowed value is not one the container
        // may give up.
        if self.retain_borrowed_value(builder, expr, val) {
            return Handed::Nothing;
        }
        if !self.node_type(self.arena.expr_id(expr)).is_tensor()
            || builder.func.dfg.value_type(val) != cl_types::I64
        {
            self.retain_kept_unknown(builder, state, expr, val);
            return Handed::Nothing;
        }
        let ownership = self.get_ownership(state, val);
        if matches!(ownership, Ownership::Owned) || self.expr_call_returns_owning_ref(expr) {
            self.consume_ownership(state, val);
            return Handed::Moved;
        }
        let _ = self.compile_call_by_name(builder, "nsl_tensor_retain", &[val]);
        if matches!(ownership, Ownership::Unknown) {
            self.note_unknown_fallback(state, val);
        }
        Handed::Retained
    }

    fn retain_kept_unknown(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
        expr: ExprId,
        val: Value,
    ) {
        if builder.func.dfg.value_type(val) != cl_types::I64
            || !self.node_type(self.arena.expr_id(expr)).is_indeterminate()
        {
            return;
        }
        let released_here = state.cleanup.tensor_temporaries.contains(&val)
            || match *self.arena.expr_kind(unparen(&self.arena, expr)) {
                // A parameter is the caller's to release. One that is
                // assigned to is no longer counted as a parameter.
                ExprKind::Ident(name) => !state.param_symbols.contains(&name),
                // An element or a field is its container's.
                ExprKind::Subscript { .. } | ExprKind::MemberAccess { .. } => false,
                _ => true,
            };
        if released_here {
            let _ = self.compile_call_by_name(builder, "nsl_value_retain", &[val]);
        }
    }

    fn retain_borrowed_value(
        &mut self,
        builder: &mut FunctionBuilder,
        expr: ExprId,
        val: Value,
    ) -> bool {
        let borrowed = self.takes_lent_value(builder, expr, val);
        if borrowed {
            let _ = self.compile_call_by_name(builder, "nsl_value_retain", &[val]);
        }
        borrowed
    }

    pub(crate) fn takes_lent_value(
        &self,
        builder: &FunctionBuilder,
        expr: ExprId,
        val: Value,
    ) -> bool {
        builder.func.dfg.value_type(val) == cl_types::I64 && self.may_be_lent(expr)
    }

    pub(crate) fn may_be_lent(&self, expr: ExprId) -> bool {
        let ty = self.node_type(self.arena.expr_id(expr));
        let unknown = ty.is_indeterminate()
            || matches!(ty, Type::Optional(inner) if inner.is_tensor());
        unknown && self.stored_refs.borrowed_element(self.arena.expr_id(expr))
    }

    pub(crate) fn hand_to_tensor_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
        val: Value,
    ) -> Result<(), CodegenError> {
        use crate::ownership_expr::Ownership;
        if self.retain_borrowed_value(builder, expr, val)
            || !self.node_type(self.arena.expr_id(expr)).is_tensor()
            || builder.func.dfg.value_type(val) != cl_types::I64
        {
            return Ok(());
        }
        if self.is_new_tensor(expr)
            && (matches!(self.get_ownership(state, val), Ownership::Owned)
                || self.expr_call_returns_owning_ref(expr))
        {
            self.consume_ownership(state, val);
            return Ok(());
        }
        if matches!(
            self.arena.expr_kind(unparen(&self.arena, expr)),
            ExprKind::Call { .. } | ExprKind::IfExpr { .. }
        ) {
            self.consume_ownership(state, val);
        }
        self.compile_call_by_name(builder, "nsl_tensor_retain", &[val])?;
        Ok(())
    }

    pub(crate) fn compile_tuple_literal(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        elements: &[ExprId],
        tuple_ty: &Type,
    ) -> Result<Value, CodegenError> {
        let elem_tys = match tuple_ty {
            Type::Tuple(elems) if elems.len() == elements.len() => elems.clone(),
            _ => vec![Type::Unknown; elements.len()],
        };
        let new_id = self.registry.runtime_fns["nsl_list_new"].0;
        let new_ref = self.module.declare_func_in_func(new_id, builder.func);
        let call = builder.ins().call(new_ref, &[]);
        let tuple_ptr = builder.inst_results(call)[0];

        let push_id = self.registry.runtime_fns["nsl_list_push"].0;
        let push_ref = self.module.declare_func_in_func(push_id, builder.func);
        let mut pushed = Vec::with_capacity(elements.len());
        for (&elem, elem_ty) in elements.iter().zip(&elem_tys) {
            let val = self.compile_expr(builder, state, elem)?;
            let slot = self.element_slot(builder, val, elem_ty);
            builder.ins().call(push_ref, &[tuple_ptr, slot]);
            self.hand_to_tuple(builder, state, elem, val)?;
            pushed.push((elem, val));
        }
        self.mark_tuple(builder, tuple_ptr, &pushed)?;
        Ok(tuple_ptr)
    }

    pub(crate) fn compile_dict_literal(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pairs: &[(ExprId, ExprId)],
        dict_ty: &Type,
    ) -> Result<Value, CodegenError> {
        let value_ty = match dict_ty {
            Type::Dict(_, value) => value.as_ref().clone(),
            _ => Type::Unknown,
        };
        let new_id = self.registry.runtime_fns["nsl_dict_new"].0;
        let new_ref = self.module.declare_func_in_func(new_id, builder.func);
        let call = builder.ins().call(new_ref, &[]);
        let dict_ptr = builder.inst_results(call)[0];

        for &(key_expr, val_expr) in pairs {
            // Bare ident keys are treated as string literals (matching checker behavior)
            let key_val = match *self.arena.expr_kind(key_expr) {
                ExprKind::Ident(sym) => {
                    let name = self.resolve_sym(sym).to_string();
                    self.compile_string_literal(builder, &name)?
                }
                _ => self.compile_expr(builder, state, key_expr)?,
            };
            let val_val = self.compile_expr(builder, state, val_expr)?;
            let slot = self.element_slot(builder, val_val, &value_ty);
            let outlives = self.stored_refs.outlives(self.arena.expr_id(val_expr));
            let handed = self.store_in_new_container(builder, state, val_expr, val_val, outlives);
            let set = if self.dict_may_release(state, val_expr, handed) {
                "nsl_dict_set_owned"
            } else {
                "nsl_dict_set_str"
            };
            self.compile_call_by_name(builder, set, &[dict_ptr, key_val, slot])?;
            self.free_consumed_str(builder, state, key_expr, key_val)?;
        }
        Ok(dict_ptr)
    }

    pub(crate) fn compile_fstring(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        parts: &[FStringPart],
    ) -> Result<Value, CodegenError> {
        if parts.is_empty() {
            return self.compile_string_literal(builder, "");
        }

        let mut result: Option<(Value, bool)> = None;

        let mut parts = parts.iter().peekable();
        while let Some(&part) = parts.next() {
            let (part_str, part_fresh) = match part {
                FStringPart::Text(s) => {
                    let text = self.arena.str(s).to_string();
                    (self.compile_string_literal(builder, &text)?, false)
                }
                FStringPart::Spec(_) => continue,
                FStringPart::Expr(expr) => {
                    self.refuse_loader_value(state, expr, "formatted into a string")?;
                    let val = self.compile_nested_expr(builder, state, expr)?;
                    let expr_type = self.node_type(self.arena.expr_id(expr)).clone();
                    let owned_tensor = expr_type.is_indeterminate()
                        && self.expr_result_is_owned_tensor(builder, state, expr, val);
                    if let Some(&FStringPart::Spec(spec_id)) = parts.peek() {
                        parts.next();
                        let spec = self.arena.str(*spec_id).to_string();
                        let text = self.compile_formatted(builder, val, &expr_type, owned_tensor, &spec)?;
                        if *expr_type.strip_borrow() == Type::Str && self.string_expr_is_fresh(state, expr) {
                            self.compile_call_by_name(builder, "nsl_string_free", &[val])?;
                        }
                        (text, true)
                    } else {
                        let text = if owned_tensor {
                            self.compile_call_by_name(builder, "nsl_tensor_to_str", &[val])?
                        } else {
                            self.value_to_string(builder, val, &expr_type)?
                        };
                        (text, text != val || self.string_expr_is_fresh(state, expr))
                    }
                }
            };

            result = Some(match result {
                None => (part_str, part_fresh),
                Some((prev, prev_fresh)) => {
                    let joined =
                        self.compile_call_by_name(builder, "nsl_str_concat", &[prev, part_str])?;
                    self.free_string_if(builder, prev, prev_fresh)?;
                    self.free_string_if(builder, part_str, part_fresh)?;
                    (joined, true)
                }
            });
        }
        Ok(result.expect("parts is not empty").0)
    }

    /// `{value:spec}`: a new string.
    fn compile_formatted(
        &mut self,
        builder: &mut FunctionBuilder,
        val: Value,
        ty: &Type,
        owned_tensor: bool,
        spec: &str,
    ) -> Result<Value, CodegenError> {
        let error = |why: String| CodegenError::new(format!("f-string: {why}"));
        let parsed = FormatSpec::parse(spec).map_err(error)?;
        let ty = ty.strip_borrow();
        let spec_ptr = self.compile_string_literal(builder, spec)?;
        let (function, value) = if ty.is_tensor() || owned_tensor {
            ("nsl_format_tensor", val)
        } else if is_int_type(ty) {
            parsed.check(ValueClass::Int).map_err(error)?;
            ("nsl_format_int", self.coerce(builder, val, cl_types::I64))
        } else if is_float_type(ty) {
            parsed.check(ValueClass::Float).map_err(error)?;
            ("nsl_format_float", self.coerce(builder, val, cl_types::F64))
        } else if *ty == Type::Str {
            parsed.check(ValueClass::Str).map_err(error)?;
            ("nsl_format_str", val)
        } else if *ty == Type::Bool {
            parsed.check(ValueClass::Bool).map_err(error)?;
            if parsed.kind == Some('d') {
                ("nsl_format_int", builder.ins().uextend(cl_types::I64, val))
            } else {
                let text = self.compile_call_by_name(builder, "nsl_bool_to_str", &[val])?;
                let formatted =
                    self.compile_call_by_name(builder, "nsl_format_str", &[text, spec_ptr])?;
                self.compile_call_by_name(builder, "nsl_string_free", &[text])?;
                return Ok(formatted);
            }
        } else {
            return Err(error(format!(
                "a format spec formats a number, a string or a one-element tensor, not {}; \
                 convert the value first, e.g. `{{float(v):{spec}}}`",
                nsl_semantic::types::display_type(ty)
            )));
        };
        self.compile_call_by_name(builder, function, &[value, spec_ptr])
    }

    /// True when `expr` always evaluates to a new string that nothing but
    /// its consumer can reach (see `makes_new_str`). A consumer that only
    /// reads it (a further concatenation, `print`, a comparison) frees it
    /// afterwards.
    pub(crate) fn string_expr_is_fresh(&self, state: &FuncState, expr: ExprId) -> bool {
        crate::owned_locals::makes_new_str(
            &self.arena,
            expr,
            &|id| self.node_type(id).clone(),
            &|sym| self.resolve_sym(sym).to_string(),
            &|sym, name| self.calls_builtin_here(state, sym, name),
        )
    }

    fn temporary_list_free(&self, state: &FuncState, expr: ExprId) -> Option<&'static str> {
        let plain = |value: &ExprId| {
            let ty = self.node_type(self.arena.expr_id(*value)).strip_borrow();
            is_int_type(ty) || is_float_type(ty) || matches!(ty, Type::Bool | Type::Str)
        };
        if !self.containers_release_here(state) {
            return None;
        }
        match *self.arena.expr_kind(expr) {
            ExprKind::Paren(inner) => self.temporary_list_free(state, inner),
            ExprKind::Call { callee, .. } => match *self.arena.expr_kind(callee) {
                ExprKind::MemberAccess { object, member }
                    if *self.node_type(self.arena.expr_id(object)) == Type::Str
                        && self.resolve_sym(member) == "split" =>
                {
                    Some("nsl_list_free_strs")
                }
                _ => None,
            },
            ExprKind::ListComp { element, .. } if self.string_expr_is_fresh(state, element) => {
                Some("nsl_list_free_strs")
            }
            ExprKind::ListComp { element, .. } => plain(&element).then_some("nsl_list_free"),
            ExprKind::ListLiteral(items) => self.arena.exprs(items).iter().all(plain).then_some("nsl_list_free"),
            _ => None,
        }
    }

    /// Free `list`, the value of `expr`, once a consumer that only read it is
    /// done with it, when `expr` made it for that consumer.
    pub(crate) fn free_consumed_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
        expr: ExprId,
        list: Value,
    ) -> Result<(), CodegenError> {
        if let Some(free) = self.temporary_list_free(state, expr) {
            self.compile_call_by_name(builder, free, &[list])?;
        }
        Ok(())
    }

    pub(crate) fn defines_callable(&self, name: &str) -> bool {
        self.registry.functions.contains_key(name)
            || self.registry.nested_fns.contains(name)
            || self.kernels.kernel_ptx_data.contains_key(name)
    }

    fn calls_builtin_here(&self, state: &FuncState, sym: nsl_ast::Symbol, name: &str) -> bool {
        self.resolve_sym(sym) == name
            && !state.variables.contains_key(&sym)
            && !self.defines_callable(name)
    }

    pub(crate) fn free_consumed_str(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
        expr: ExprId,
        text: Value,
    ) -> Result<(), CodegenError> {
        let fresh = self.string_expr_is_fresh(state, expr);
        self.free_string_if(builder, text, fresh)
    }

    /// Free `text` when `fresh` says this expression alone owns it.
    pub(crate) fn free_string_if(
        &mut self,
        builder: &mut FunctionBuilder,
        text: Value,
        fresh: bool,
    ) -> Result<(), CodegenError> {
        if fresh {
            self.compile_call_by_name(builder, "nsl_string_free", &[text])?;
        }
        Ok(())
    }

    pub(crate) fn value_to_string(
        &mut self,
        builder: &mut FunctionBuilder,
        val: Value,
        ty: &Type,
    ) -> Result<Value, CodegenError> {
        let rt_fn = match ty.strip_borrow() {
            Type::Str => return Ok(val),
            Type::Bool => "nsl_bool_to_str",
            // The tensor's contents, as `print(t)` shows them.
            t if t.is_tensor() => "nsl_tensor_to_str",
            Type::List(_) | Type::Tuple(_) | Type::Dict(..) => {
                let desc = self.compile_type_descriptor(builder, ty)?;
                return self.compile_call_by_name(builder, "nsl_value_to_str", &[val, desc]);
            }
            // Its value is an address, which says nothing about the tensors.
            Type::FixedTensorArray { .. } => {
                return Err(CodegenError::new(
                    "a `[Tensor; N]` field cannot be printed as a whole; print its elements",
                ));
            }
            // By the value itself, which also covers an expression the
            // checker could not type.
            _ if builder.func.dfg.value_type(val).is_float() => "nsl_float_to_str",
            _ => "nsl_int_to_str",
        };
        self.compile_call_by_name(builder, rt_fn, &[val])
    }

    pub(super) fn compile_list_comp(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        element: ExprId,
        generators: &[CompGenerator],
        takes: Elements,
    ) -> Result<Value, CodegenError> {
        if generators.is_empty() {
            return Err(CodegenError::new(
                "list comprehension needs at least one generator",
            ));
        }
        let result_list = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        // The names a comprehension binds are its own: what they meant before
        // comes back afterwards.
        let mut names = std::collections::HashSet::new();
        for generator in generators {
            crate::dict_lifetime::collect_pattern_syms(&self.arena, generator.pattern, &mut names);
        }
        let outer: Vec<_> = names.into_iter().map(|name| NameState::of(state, name)).collect();
        self.compile_generators(builder, state, element, generators, result_list, takes)?;
        for name in outer {
            name.restore(state);
        }
        Ok(result_list)
    }

    /// Lower a comprehension's generators as nested loops, outermost first.
    /// Each iterable is compiled inside the loop before it, so it may use the
    /// names bound there: `[y for x in nested for y in x]`.
    fn compile_generators(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        element: ExprId,
        generators: &[CompGenerator],
        result: Value,
        takes: Elements,
    ) -> Result<(), CodegenError> {
        let Some((generator, inner)) = generators.split_first() else {
            let val = self.compile_expr(builder, state, element)?;
            let mut push = "nsl_list_push";
            match takes {
                Elements::Stored => {
                    let handed = self.hand_to_container(builder, state, element, val);
                    if self.list_may_release(state, element, handed) {
                        push = "nsl_list_push_owned";
                    }
                }
                Elements::Held => self.hand_to_tensor_list(builder, state, element, val)?,
                Elements::ForOneCall => self.hand_to_call_list(builder, state, element, val)?,
            }
            let slot = self.to_slot(builder, val);
            self.compile_call_by_name(builder, push, &[result, slot])?;
            return Ok(());
        };
        let (pattern, iterable) = (generator.pattern, generator.iterable);
        let it = self.begin_pattern_iteration(builder, state, pattern, iterable)?;
        self.predeclare_pattern(builder, state, pattern);
        let conditions = self.arena.exprs(generator.conditions).to_vec();
        self.for_each(builder, state, &it, |this, builder, state, value, next| {
            // What one element reads is held for that element only.
            let held = state.holds.mark();
            this.bind_iteration_element(builder, state, pattern, &it, value)?;
            // A row of a tensor is this loop's to free, once nothing the
            // comprehension built can still refer to it: a list or tuple of
            // rows keeps them.
            let elem_holds_handles = this.node_type(this.arena.expr_id(element)).holds_handles();
            let next = if it.makes_rows() && !elem_holds_handles {
                builder.create_block()
            } else {
                next
            };
            for &condition in &conditions {
                let temporaries = state.cleanup.tensor_temporaries.len();
                let holds = this.compile_condition(builder, state, condition)?;
                this.free_condition_temporaries(builder, state, temporaries, holds);
                let accepted = builder.create_block();
                builder.ins().brif(holds, accepted, &[], next, &[]);
                builder.switch_to_block(accepted);
                builder.seal_block(accepted);
                state.current_block = Some(accepted);
            }
            // What one element's expression allocates is freed before the
            // next element, not at the end of the statement.
            state.cleanup.temp_scope_stack.push(state.cleanup.tensor_temporaries.len());
            this.compile_generators(builder, state, element, inner, result, takes)?;
            this.cleanup_loop_scope(builder, state);
            this.release_holds(builder, state, held)?;
            if it.makes_rows() && !elem_holds_handles {
                builder.ins().jump(next, &[]);
                builder.switch_to_block(next);
                builder.seal_block(next);
                state.current_block = Some(next);
                this.compile_call_by_name(builder, "nsl_tensor_free", &[value])?;
            }
            Ok(())
        })?;
        self.end_iteration(builder, state, &it)
    }
}

/// What a function knows about one name.
struct NameState {
    name: nsl_ast::Symbol,
    variable: Option<(cranelift_frontend::Variable, cl_types::Type)>,
    ty: Option<Type>,
    non_owning: bool,
    pattern_bound: bool,
    dataloader: bool,
    borrowed_batch: bool,
}

impl NameState {
    fn of(state: &FuncState, name: nsl_ast::Symbol) -> Self {
        NameState {
            name,
            variable: state.variables.get(&name).copied(),
            ty: state.variable_types.get(&name).cloned(),
            non_owning: state.non_owning_symbols.contains(&name),
            pattern_bound: state.pattern_bound_symbols.contains(&name),
            dataloader: state.dataloader_symbols.contains(&name),
            borrowed_batch: state.borrowed_batch_symbols.contains(&name),
        }
    }

    fn restore(self, state: &mut FuncState) {
        let name = self.name;
        match self.variable {
            Some(variable) => state.variables.insert(name, variable),
            None => state.variables.remove(&name),
        };
        match self.ty {
            Some(ty) => state.variable_types.insert(name, ty),
            None => state.variable_types.remove(&name),
        };
        for (names, held) in [
            (&mut state.non_owning_symbols, self.non_owning),
            (&mut state.pattern_bound_symbols, self.pattern_bound),
            (&mut state.dataloader_symbols, self.dataloader),
            (&mut state.borrowed_batch_symbols, self.borrowed_batch),
        ] {
            if held {
                names.insert(name);
            } else {
                names.remove(&name);
            }
        }
    }
}
