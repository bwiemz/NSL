use cranelift_codegen::ir::{types as cl_types, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;
use nsl_abi::format_spec::{FormatSpec, ValueClass};

use nsl_ast::expr::{Expr, ExprKind, FStringPart};
use nsl_ast::operator::{BinOp, UnaryOp};
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::expr::{builtin_returns_owned_ref, tensor_method_returns_owned_ref};
use crate::tuple_ownership::unparen;
use crate::types::{is_float_type, is_int_type, pointer_type};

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
            builder.ins().call(push_ref, &[list_ptr, slot]);
            if takes_tensors {
                self.hand_to_tensor_list(builder, state, elem, val)?;
                continue;
            }
            // A computed tensor moves into the list: the statement-end sweep
            // freed it under the list and reads then hit freed memory. A
            // named one is retained only when the list outlives the name,
            // since nothing releases what such a list holds.
            let outlives = self.stored_refs.outlives(elem.id);
            self.store_in_new_container(builder, state, elem, val, outlives);
        }
        Ok(list_ptr)
    }

    /// The list argument of `stack` and `tensor_cat`, which only read it. A
    /// tensor computed for a literal written there (`x.to(f32)`, `a * 2.0`)
    /// is the statement's to free: moved into the list it was never released,
    /// since nothing releases what a list holds. The caller frees the list
    /// after the call. Any other expression is compiled as it is.
    pub(crate) fn compile_read_only_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        list: &Expr,
    ) -> Result<Value, CodegenError> {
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

    /// An argument or element of a struct, model, list or dict being built,
    /// `val` being the value of `expr`. A computed tensor is moved in, so the
    /// statement's cleanup leaves it alone. A named one is retained when the
    /// container `outlives` the name; otherwise it is only borrowed, and a
    /// reference taken here would never be released.
    pub(crate) fn store_in_new_container(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        val: Value,
        outlives: bool,
    ) {
        use crate::ownership_expr::Ownership;
        if !self.node_type(expr.id).is_tensor() || builder.func.dfg.value_type(val) != cl_types::I64 {
            return;
        }
        if outlives
            || matches!(self.get_ownership(state, val), Ownership::Owned)
            || self.expr_call_returns_owning_ref(expr)
            || state.cleanup.tensor_temporaries.contains(&val)
        {
            self.hand_to_container(builder, state, expr, val);
        }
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
    ) {
        use crate::ownership_expr::Ownership;
        if !self.node_type(expr.id).is_tensor() || builder.func.dfg.value_type(val) != cl_types::I64 {
            return;
        }
        let ownership = self.get_ownership(state, val);
        if matches!(ownership, Ownership::Owned) || self.expr_call_returns_owning_ref(expr) {
            self.consume_ownership(state, val);
            return;
        }
        let _ = self.compile_call_by_name(builder, "nsl_tensor_retain", &[val]);
        if matches!(ownership, Ownership::Unknown) {
            self.note_unknown_fallback(state, val);
        }
    }

    /// Give a list that is freed with its tensors its reference to `val`, the
    /// value of `expr`, stored in it. Only a value this statement made and
    /// alone holds is moved in. Everything else is retained: a name may still
    /// be registered as owned by the statement that bound it, and a call of a
    /// function value, or of a function that only lends, may hand back a
    /// tensor with no reference for its caller.
    pub(crate) fn hand_to_tensor_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        val: Value,
    ) -> Result<(), CodegenError> {
        use crate::ownership_expr::Ownership;
        if !self.node_type(expr.id).is_tensor() || builder.func.dfg.value_type(val) != cl_types::I64 {
            return Ok(());
        }
        if self.hands_over_reference(state, expr)
            && (matches!(self.get_ownership(state, val), Ownership::Owned)
                || self.expr_call_returns_owning_ref(expr))
        {
            self.consume_ownership(state, val);
            return Ok(());
        }
        // The result of a call or an `if` may be due to be released as a
        // temporary although it was only lent: it keeps what it came with.
        if matches!(
            unparen(expr).kind,
            ExprKind::Call { .. }
                | ExprKind::Pipe { .. }
                | ExprKind::IfExpr { .. }
                | ExprKind::BlockExpr(_)
        ) {
            self.consume_ownership(state, val);
        }
        self.compile_call_by_name(builder, "nsl_tensor_retain", &[val])?;
        Ok(())
    }

    /// Whether the value of `expr` is a reference that the statement holds and
    /// nothing else does: a new tensor, or what a call is sure to hand over.
    fn hands_over_reference(&self, state: &FuncState, expr: &Expr) -> bool {
        match &unparen(expr).kind {
            ExprKind::BinaryOp { op, .. } => !matches!(op, BinOp::And | BinOp::Or),
            ExprKind::UnaryOp { op: UnaryOp::Neg, .. } => true,
            ExprKind::Call { callee, .. } => self.call_hands_own_reference(state, callee),
            ExprKind::MemberAccess { .. } => self.is_tensor_transpose_property(expr),
            ExprKind::Subscript { .. } => self.is_tensor_copy_subscript(unparen(expr)),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                !self.may_be_lent(state, then_expr) && !self.may_be_lent(state, else_expr)
            }
            _ => false,
        }
    }

    /// Whether the value of an `if` arm may come with no reference of its own.
    fn may_be_lent(&self, state: &FuncState, expr: &Expr) -> bool {
        match &unparen(expr).kind {
            ExprKind::Call { callee, .. } => !self.call_hands_own_reference(state, callee),
            ExprKind::Pipe { .. } | ExprKind::BlockExpr(_) => true,
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.may_be_lent(state, then_expr) || self.may_be_lent(state, else_expr)
            }
            _ => false,
        }
    }

    /// Whether a call of `callee` is sure to hand its caller a reference to
    /// the tensor it returns: a builtin or tensor method that does, or a
    /// function of the program all of whose returns do.
    fn call_hands_own_reference(&self, state: &FuncState, callee: &Expr) -> bool {
        // A function value may be any function.
        if self.registry.indirect_callees.contains(&callee.id) {
            return false;
        }
        let model = |ty: &Type| match ty.strip_borrow() {
            Type::Model { name, .. } => Some(self.resolve_sym(*name).to_string()),
            _ => None,
        };
        let own = |model: &str, method: &str| {
            self.stored_refs.hands_own_reference(&crate::escape::method_key(model, method))
        };
        // `m(x)` runs the model's `forward`.
        if let Some(name) = model(self.node_type(callee.id)) {
            return own(&name, "forward");
        }
        match &unparen(callee).kind {
            ExprKind::Ident(sym) => {
                let name = self.resolve_sym(*sym);
                if state.variables.contains_key(sym) {
                    false
                } else if self.registry.functions.contains_key(name) {
                    self.stored_refs.hands_own_reference(name)
                } else {
                    builtin_returns_owned_ref(name)
                }
            }
            ExprKind::MemberAccess { object, member } => {
                let ty = self.node_type(object.id);
                let method = self.resolve_sym(*member);
                if ty.is_tensor()
                    || (ty.is_indeterminate()
                        && self.indeterminate_receiver_takes_tensor_dispatch(object))
                {
                    tensor_method_returns_owned_ref(method) == Some(true)
                } else {
                    model(ty).is_some_and(|name| own(&name, method))
                }
            }
            _ => false,
        }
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

        let set_id = self.registry.runtime_fns["nsl_dict_set_str"].0;
        let set_ref = self.module.declare_func_in_func(set_id, builder.func);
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
            builder.ins().call(set_ref, &[dict_ptr, key_val, slot]);
            // As for list elements above.
            let outlives = self.stored_refs.outlives(val_expr.id);
            self.store_in_new_container(builder, state, val_expr, val_val, outlives);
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
    /// its consumer can reach: a concatenation, an f-string that builds one,
    /// or `str()` of something that is not a string already. A consumer that
    /// only reads it (a further concatenation, `print`) frees it afterwards.
    pub(crate) fn string_expr_is_fresh(&self, state: &FuncState, expr: &Expr) -> bool {
        // Converting a value that is not a string makes a new one; a string
        // is passed through as it is.
        let converted = |value: &Expr| {
            *self.node_type(value.id).strip_borrow() != Type::Str
                || self.string_expr_is_fresh(state, value)
        };
        match &expr.kind {
            ExprKind::Paren(inner) => self.string_expr_is_fresh(state, inner),
            ExprKind::FString(parts) => match parts.as_slice() {
                [FStringPart::Expr(value)] => converted(value),
                _ => parts.len() >= 2,
            },
            ExprKind::BinaryOp { left, op: nsl_ast::operator::BinOp::Add, right } => {
                self.node_type(left.id) == &Type::Str || self.node_type(right.id) == &Type::Str
            }
            ExprKind::Call { callee, args } => {
                // The builtin `str`, not a local or a function of that name.
                matches!(&callee.kind, ExprKind::Ident(sym)
                    if self.resolve_sym(*sym) == "str" && !state.variables.contains_key(sym))
                    && !self.registry.functions.contains_key("str")
                    && matches!(args.as_slice(), [arg] if converted(&arg.value))
            }
            _ => false,
        }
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
            // By the value itself, which also covers an expression the
            // checker could not type.
            _ if builder.func.dfg.value_type(val).is_float() => "nsl_float_to_str",
            _ => "nsl_int_to_str",
        };
        self.compile_call_by_name(builder, rt_fn, &[val])
    }

    pub(crate) fn compile_list_comp(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        element: &Expr,
        generators: &[nsl_ast::expr::CompGenerator],
        takes_tensors: bool,
    ) -> Result<Value, CodegenError> {
        if generators.is_empty() {
            return Err(CodegenError::new(
                "list comprehension needs at least one generator",
            ));
        }
        let result_list = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        self.compile_generators(builder, state, element, generators, result_list, takes_tensors)?;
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
        takes_tensors: bool,
    ) -> Result<(), CodegenError> {
        let Some((generator, inner)) = generators.split_first() else {
            let val = self.compile_expr(builder, state, element)?;
            if takes_tensors {
                self.hand_to_tensor_list(builder, state, element, val)?;
            } else {
                self.hand_to_container(builder, state, element, val);
            }
            let slot = self.to_slot(builder, val);
            self.compile_call_by_name(builder, "nsl_list_push", &[result, slot])?;
            return Ok(());
        };
        let it = self.begin_iteration(builder, state, &generator.iterable)?;
        self.predeclare_pattern(builder, state, &generator.pattern);
        self.for_each(builder, state, &it, |this, builder, state, value, next| {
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
            this.compile_generators(builder, state, element, inner, result, takes_tensors)?;
            this.cleanup_loop_scope(builder, state);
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
