use cranelift_codegen::ir::{types as cl_types, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;
use nsl_abi::format_spec::{FormatSpec, ValueClass};

use nsl_ast::expr::{SubscriptKind, Expr, ExprKind, FStringPart};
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
        elements: &[Expr],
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
        for elem in elements {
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
            let outlives = self.stored_refs.outlives(elem.id);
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
        list: &Expr,
    ) -> Result<Value, CodegenError> {
        if let Some((element, generators)) = self.tensor_comprehension(state, list) {
            let takes = Elements::ForOneCall;
            return self.compile_list_comp(builder, state, element, generators, takes);
        }
        let ExprKind::ListLiteral(elements) = &list.kind else {
            return self.compile_nested_expr(builder, state, list);
        };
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
        list: &Expr,
        list_val: Value,
    ) -> Result<(), CodegenError> {
        if self.tensor_comprehension(state, list).is_some() {
            self.compile_call_by_name(builder, "nsl_list_release_tensors", &[list_val])?;
            return Ok(());
        }
        self.free_shape_literal(builder, list, list_val)
    }

    /// The parts of `expr`, when it is a comprehension of tensors.
    fn tensor_comprehension<'e>(
        &self,
        state: &FuncState,
        expr: &'e Expr,
    ) -> Option<(&'e Expr, &'e [nsl_ast::expr::CompGenerator])> {
        match &unparen(expr).kind {
            // In a dtype method a value typed as a tensor may be one element.
            ExprKind::ListComp {
                element,
                generators,
            } if self.node_type(element.id).is_tensor() && !state.flags.in_dtype_method => {
                Some((element, generators))
            }
            _ => None,
        }
    }

    /// [`Self::hand_to_tensor_list`] for a list that one call reads and that
    /// is then released. The statement's reference also moves in where the
    /// element is a view (`reshape`, `transpose`), or comes from a function
    /// every return of which has a reference of its own: taking another would
    /// strand one for each element. Any other gets another, and so leaks
    /// rather than be freed early.
    fn hand_to_call_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        element: &Expr,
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

    /// Whether the value of `expr` is sure to come with a reference that is
    /// this statement's alone: a new tensor, a view, or the result of a
    /// function every return of which has a reference of its own.
    pub(crate) fn hands_over_reference(&self, state: &FuncState, expr: &Expr) -> bool {
        let mut rests = Rests::default();
        let new = self.with_values(|values| values.is_new(expr, &mut rests));
        self.expr_is_owning_tensor_method_call(expr)
            || (new
                && rests.functions.iter().all(|f| self.handle_returns.contains(f))
                // A local of a builtin's name is called instead of it.
                && rests.names.iter().all(|name| !state.variables.contains_key(name)))
    }

    /// Whether a dict that `handed` just gave a reference to the tensor `expr`
    /// is may release it: nothing else can hold that tensor without a
    /// reference of its own.
    pub(crate) fn dict_may_release(&self, state: &FuncState, expr: &Expr, handed: Handed) -> bool {
        if handed == Handed::Nothing || !self.containers_release_here(state) {
            return false;
        }
        if let ExprKind::Ident(name) = unparen(expr).kind {
            // The name keeps its reference, so the dict needs its own.
            return handed == Handed::Retained && state.owned.releases_from_dict(name);
        }
        self.is_made_here(state, expr)
    }

    /// The same for a slot of a list: whether the list may give up the
    /// reference `handed` gave it, when the slot is written over or the list
    /// is freed.
    pub(crate) fn list_may_release(&self, state: &FuncState, expr: &Expr, handed: Handed) -> bool {
        if handed == Handed::Nothing || !self.containers_release_here(state) {
            return false;
        }
        if let ExprKind::Ident(name) = unparen(expr).kind {
            return handed == Handed::Retained && state.owned.releases_from_list(name);
        }
        self.is_made_here(state, expr)
    }

    /// Whether `expr` is `xs[i]`, a tensor of a list that may hold a
    /// reference of its own to it: a read of one takes a reference rather
    /// than make the list forfeit its.
    fn reads_releasing_list(&self, state: &FuncState, expr: &Expr) -> bool {
        matches!(&expr.kind, ExprKind::Subscript { object, index }
            if matches!(**index, SubscriptKind::Index(_))
                && matches!(self.node_type(object.id).strip_borrow(), Type::List(e) if e.is_tensor())
                && !state.owned.holds_tensors(object))
            && self.node_type(expr.id).is_tensor()
            && self.containers_release_here(state)
    }

    /// `name = xs[i]`, where the name takes a reference of its own.
    pub(crate) fn reads_list_tensor_for_a_name(&self, state: &FuncState, expr: &Expr) -> bool {
        let expr = unparen(expr);
        state.owned.reads_for_a_name(expr.id) && self.reads_releasing_list(state, expr)
    }

    /// `xs[i]` whose value is done with when the statement ends, which holds
    /// a reference to it until then.
    pub(crate) fn reads_list_tensor_for_the_statement(&self, state: &FuncState, expr: &Expr) -> bool {
        state.owned.reads_for_the_statement(expr.id)
            && state.holds.within_statement()
            && self.reads_releasing_list(state, expr)
    }

    /// [`Self::is_new_tensor`], where no local is called instead of a builtin.
    fn is_made_here(&self, state: &FuncState, expr: &Expr) -> bool {
        let mut rests = Rests::default();
        self.with_values(|values| values.is_new(expr, &mut rests))
            && rests.functions.iter().all(|f| self.new_returns.contains(f))
            // A local of a builtin's name is called instead of it.
            && rests.names.iter().all(|name| !state.variables.contains_key(name))
    }

    /// Whether dicts and lists release tensors stored by this code. Not in a
    /// `grad`, `train` or `distill` block, or where this compiler does not
    /// count the references (dtype methods, `--linear-types`, `--source-ad`).
    pub(crate) fn containers_release_here(&self, state: &FuncState) -> bool {
        !(state.flags.in_ad_block
            || state.flags.in_dtype_method
            || self.features.linear_types_enabled
            || self.features.source_ad_enabled)
    }

    /// Whether what keeps the value of `expr` alive is not a field a store
    /// could release: it is read from one, which the statement holds, or a
    /// name with a reference of its own.
    fn holds_itself(&self, state: &FuncState, expr: &Expr) -> bool {
        let ExprKind::Ident(name) = crate::tuple_ownership::unparen(expr).kind else {
            return true;
        };
        state.variables.contains_key(&name)
            && !state.param_symbols.contains(&name)
            && !state.non_owning_symbols.contains(&name)
            && !state.borrowed_batch_symbols.contains(&name)
    }

    /// An argument or element of a struct, model, list or dict being built,
    /// `val` being the value of `expr`. A computed tensor is moved in, so the
    /// statement's cleanup leaves it alone. A named one is retained when the
    /// container `outlives` the name; otherwise it is only borrowed, and a
    /// reference taken here would never be released. A borrowed one that a
    /// field releases is marked as lent (see `nsl_tensor_lend_uncounted`):
    /// the container may yet reach somewhere the analysis does not follow.
    pub(crate) fn store_in_new_container(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        val: Value,
        outlives: bool,
    ) -> Handed {
        use crate::ownership_expr::Ownership;
        let ty = self.node_type(expr.id);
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
            || self.stored_refs.only_read(expr.id) && self.holds_itself(state, expr))
        {
            // In a dtype method a value typed as a tensor may be one element.
            let _ = self.compile_call_by_name(builder, "nsl_tensor_lend_uncounted", &[val]);
        }
        Handed::Nothing
    }

    /// Give a container its own reference to `val`, the value of `expr`, if it
    /// is a tensor. A temporary (`x * 2.0`) is moved into the container, so
    /// the statement's cleanup no longer frees it. Anything a name, a model or
    /// another container also holds is retained: the name may be rebound, or
    /// go out of scope, while the container is still in use.
    pub(crate) fn hand_to_container(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        val: Value,
    ) -> Handed {
        use crate::ownership_expr::Ownership;
        // The reference taken for a borrowed value is not one the container
        // may give up.
        if self.retain_borrowed_value(builder, expr, val) {
            return Handed::Nothing;
        }
        if !self.node_type(expr.id).is_tensor() || builder.func.dfg.value_type(val) != cl_types::I64 {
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

    /// A value of unknown type may be a tensor (`f(y) - y`) that this
    /// function releases, with the statement or with the name that holds it,
    /// while the container it goes in still has it. Take a reference for the
    /// container if it is a tensor. No container releases it, so at worst it
    /// is never freed.
    fn retain_kept_unknown(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
        expr: &Expr,
        val: Value,
    ) {
        if builder.func.dfg.value_type(val) != cl_types::I64
            || !self.node_type(expr.id).is_indeterminate()
        {
            return;
        }
        let released_here = state.cleanup.tensor_temporaries.contains(&val)
            || match &unparen(expr).kind {
                // A parameter is the caller's to release. One that is
                // assigned to is no longer counted as a parameter.
                ExprKind::Ident(name) => !state.param_symbols.contains(name),
                // An element or a field is its container's.
                ExprKind::Subscript { .. } | ExprKind::MemberAccess { .. } => false,
                _ => true,
            };
        if released_here {
            let _ = self.compile_call_by_name(builder, "nsl_value_retain", &[val]);
        }
    }

    /// A value of unknown type that a lambda or a nested function was lent,
    /// going where only it can take a reference: take one if it is a tensor.
    /// Whether it was such a value.
    fn retain_borrowed_value(
        &mut self,
        builder: &mut FunctionBuilder,
        expr: &Expr,
        val: Value,
    ) -> bool {
        let borrowed = self.takes_lent_value(builder, expr, val);
        if borrowed {
            let _ = self.compile_call_by_name(builder, "nsl_value_retain", &[val]);
        }
        borrowed
    }

    /// Whether `val`, the value of `expr`, is one a container that it goes in
    /// takes a reference to if it turns out to be a tensor.
    pub(crate) fn takes_lent_value(
        &self,
        builder: &FunctionBuilder,
        expr: &Expr,
        val: Value,
    ) -> bool {
        builder.func.dfg.value_type(val) == cl_types::I64 && self.may_be_lent(expr)
    }

    /// [`Self::takes_lent_value`], before there is a value to look at.
    pub(crate) fn may_be_lent(&self, expr: &Expr) -> bool {
        let ty = self.node_type(expr.id);
        let unknown = ty.is_indeterminate()
            || matches!(ty, Type::Optional(inner) if inner.is_tensor());
        unknown && self.stored_refs.borrowed_element(expr.id)
    }

    /// Give a list that is freed with its tensors its reference to `val`, the
    /// value of `expr`, stored in it. Only a new tensor this statement holds is
    /// moved in. Everything else is retained: a name may still be registered as
    /// owned by the statement that bound it, and an element of another list
    /// stays that list's.
    pub(crate) fn hand_to_tensor_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        val: Value,
    ) -> Result<(), CodegenError> {
        use crate::ownership_expr::Ownership;
        if self.retain_borrowed_value(builder, expr, val)
            || !self.node_type(expr.id).is_tensor()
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
        // The result of a call or an `if` may be due to be released as a
        // temporary: the list's reference is not that one.
        if matches!(
            unparen(expr).kind,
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
        elements: &[Expr],
        tuple_ty: &Type,
    ) -> Result<Value, CodegenError> {
        // `let p: (float, int) = (1, 2)` holds a float first: each element is
        // stored as the tuple's type says, not as its own.
        let elem_tys = match tuple_ty {
            Type::Tuple(elems) if elems.len() == elements.len() => elems.clone(),
            _ => vec![Type::Unknown; elements.len()],
        };
        // Tuples reuse list representation (heap-allocated i64 array)
        let new_id = self.registry.runtime_fns["nsl_list_new"].0;
        let new_ref = self.module.declare_func_in_func(new_id, builder.func);
        let call = builder.ins().call(new_ref, &[]);
        let tuple_ptr = builder.inst_results(call)[0];

        let push_id = self.registry.runtime_fns["nsl_list_push"].0;
        let push_ref = self.module.declare_func_in_func(push_id, builder.func);
        let mut pushed = Vec::with_capacity(elements.len());
        for (elem, elem_ty) in elements.iter().zip(&elem_tys) {
            let val = self.compile_expr(builder, state, elem)?;
            let slot = self.element_slot(builder, val, elem_ty);
            builder.ins().call(push_ref, &[tuple_ptr, slot]);
            // The tuple's reference, given up with its last holder's.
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
        pairs: &[(Expr, Expr)],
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

        for (key_expr, val_expr) in pairs {
            // Bare ident keys are treated as string literals (matching checker behavior)
            let key_val = match &key_expr.kind {
                ExprKind::Ident(sym) => {
                    let name = self.resolve_sym(*sym).to_string();
                    self.compile_string_literal(builder, &name)?
                }
                _ => self.compile_expr(builder, state, key_expr)?,
            };
            let val_val = self.compile_expr(builder, state, val_expr)?;
            let slot = self.element_slot(builder, val_val, &value_ty);
            // As for list elements above.
            let outlives = self.stored_refs.outlives(val_expr.id);
            let handed = self.store_in_new_container(builder, state, val_expr, val_val, outlives);
            let set = if self.dict_may_release(state, val_expr, handed) {
                "nsl_dict_set_owned"
            } else {
                "nsl_dict_set_str"
            };
            self.compile_call_by_name(builder, set, &[dict_ptr, key_val, slot])?;
            // The dict copied it.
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

        // Each piece and each partial result is freed as soon as the next
        // concatenation has copied it, when nothing else can hold it: a
        // number's text, a nested f-string. A string the program already
        // holds, and the literal pieces, are left alone.
        let mut result: Option<(Value, bool)> = None;

        let mut parts = parts.iter().peekable();
        while let Some(part) = parts.next() {
            let (part_str, part_fresh) = match part {
                FStringPart::Text(s) => (self.compile_string_literal(builder, s)?, false),
                // Taken with the expression it follows.
                FStringPart::Spec(_) => continue,
                FStringPart::Expr(expr) => {
                    self.refuse_loader_value(state, expr, "formatted into a string")?;
                    // Nested, so an owning result (`f"{t.sum()}"`) is freed
                    // at the end of the statement, as `print` does.
                    let val = self.compile_nested_expr(builder, state, expr)?;
                    let expr_type = self.node_type(expr.id).clone();
                    // An expression the checker could not type but the
                    // emission can (the fresh result of a tensor-returning
                    // call): the same rescue `print` makes.
                    let owned_tensor = expr_type.is_indeterminate()
                        && self.expr_result_is_owned_tensor(builder, state, expr, val);
                    if let Some(FStringPart::Spec(spec)) = parts.peek() {
                        parts.next();
                        let text = self.compile_formatted(builder, val, &expr_type, owned_tensor, spec)?;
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
    pub(crate) fn string_expr_is_fresh(&self, state: &FuncState, expr: &Expr) -> bool {
        crate::owned_locals::makes_new_str(
            expr,
            &|id| self.node_type(id).clone(),
            &|sym| self.resolve_sym(sym).to_string(),
            &|sym, name| self.calls_builtin_here(state, sym, name),
        )
    }

    /// The call that frees the list `expr` makes once the one thing that reads
    /// it, `len`, `join` or `in`, is done. A list of `split`'s parts, or of
    /// strs a comprehension makes, takes them with it; any other literal or
    /// comprehension of numbers and strs leaves its elements, which may be
    /// held elsewhere. None for anything else, whose list somebody may hold.
    fn temporary_list_free(&self, state: &FuncState, expr: &Expr) -> Option<&'static str> {
        let plain = |value: &Expr| {
            let ty = self.node_type(value.id).strip_borrow();
            is_int_type(ty) || is_float_type(ty) || matches!(ty, Type::Bool | Type::Str)
        };
        if !self.containers_release_here(state) {
            return None;
        }
        match &expr.kind {
            ExprKind::Paren(inner) => self.temporary_list_free(state, inner),
            ExprKind::Call { callee, .. } => match &callee.kind {
                ExprKind::MemberAccess { object, member }
                    if *self.node_type(object.id) == Type::Str
                        && self.resolve_sym(*member) == "split" =>
                {
                    Some("nsl_list_free_strs")
                }
                _ => None,
            },
            ExprKind::ListComp { element, .. } if self.string_expr_is_fresh(state, element) => {
                Some("nsl_list_free_strs")
            }
            ExprKind::ListComp { element, .. } => plain(element).then_some("nsl_list_free"),
            ExprKind::ListLiteral(items) => items.iter().all(plain).then_some("nsl_list_free"),
            _ => None,
        }
    }

    /// Free `list`, the value of `expr`, once a consumer that only read it is
    /// done with it, when `expr` made it for that consumer.
    pub(crate) fn free_consumed_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
        expr: &Expr,
        list: Value,
    ) -> Result<(), CodegenError> {
        if let Some(free) = self.temporary_list_free(state, expr) {
            self.compile_call_by_name(builder, free, &[list])?;
        }
        Ok(())
    }

    /// Whether the program has something to call by the name `name`: a function
    /// or constructor, a nested function anywhere in the module, or a kernel.
    /// A nested function leaves `registry.functions` once its body is compiled.
    pub(crate) fn defines_callable(&self, name: &str) -> bool {
        self.registry.functions.contains_key(name)
            || self.registry.nested_fns.contains(name)
            || self.kernels.kernel_ptx_data.contains_key(name)
    }

    /// Whether a call of `sym` is the builtin `name`: not a local, a function
    /// or a kernel of the program's that is so called.
    fn calls_builtin_here(&self, state: &FuncState, sym: nsl_ast::Symbol, name: &str) -> bool {
        self.resolve_sym(sym) == name
            && !state.variables.contains_key(&sym)
            && !self.defines_callable(name)
    }

    /// Free `text`, the value of `expr`, once a consumer that only read it is
    /// done with it, when `expr` made it for that consumer.
    pub(crate) fn free_consumed_str(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
        expr: &Expr,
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
        element: &Expr,
        generators: &[nsl_ast::expr::CompGenerator],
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
            self.collect_pattern_bound_symbols(&generator.pattern, &mut names);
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
        element: &Expr,
        generators: &[nsl_ast::expr::CompGenerator],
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
        let (pattern, iterable) = (&generator.pattern, &generator.iterable);
        let it = self.begin_pattern_iteration(builder, state, pattern, iterable)?;
        self.predeclare_pattern(builder, state, pattern);
        self.for_each(builder, state, &it, |this, builder, state, value, next| {
            // What one element reads is held for that element only.
            let held = state.holds.mark();
            this.bind_iteration_element(builder, state, &generator.pattern, &it, value)?;
            // A row of a tensor is this loop's to free, once nothing the
            // comprehension built can still refer to it: a list or tuple of
            // rows keeps them.
            let next = if it.makes_rows() && !this.node_type(element.id).holds_handles() {
                builder.create_block()
            } else {
                next
            };
            for condition in &generator.conditions {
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
            if it.makes_rows() && !this.node_type(element.id).holds_handles() {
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
