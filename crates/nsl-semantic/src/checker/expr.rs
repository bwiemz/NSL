use super::*;

/// The layer names a PyTorch user reaches for that are not builtins: where the
/// stdlib has one, and that it does not where it has none.
fn missing_layer_note(name: &str) -> Option<String> {
    let module = match name {
        "Linear" | "Embedding" => "nsl.nn.layers",
        "LayerNorm" => "nsl.nn.norms",
        "Dropout" => "nsl.nn.dropout",
        "Conv1d" | "Conv2d" | "BatchNorm" | "MultiheadAttention" => {
            return Some(format!("`{name}` is not implemented; NSL has no such layer"));
        }
        _ => return None,
    };
    Some(format!("`{name}` is a stdlib layer: `from {module} import {name}`"))
}

impl<'a> TypeChecker<'a> {
    // ===== Expression checking =====

    /// `expected` types the parameters that have no annotation.
    pub(crate) fn check_lambda(
        &mut self,
        params: &[LambdaParam],
        body: &Expr,
        expected: &[Type],
    ) -> Type {
        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Lambda);
        let prev = std::mem::replace(&mut self.current_scope, scope);
        let params = params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let ty = match &p.type_ann {
                    Some(ann) => self.resolve_type(ann),
                    None => expected.get(i).cloned().unwrap_or(Type::Unknown),
                };
                self.declare_symbol(p.name, ty.clone(), p.span, false, true);
                if p.type_ann.is_none() && expected.get(i).is_none() {
                    self.untyped_params.insert((self.current_scope, p.name), true);
                }
                ty
            })
            .collect();
        let ret = self.check_expr(body);
        self.current_scope = prev;
        Type::Function {
            params,
            ret: Box::new(ret),
        }
    }

    /// Check `expr` where a `wanted` is called for: a lambda's unannotated
    /// parameters take their types from it.
    pub(crate) fn check_expr_as(&mut self, expr: &Expr, wanted: Option<&Type>) -> Type {
        if let (ExprKind::Lambda { params, body }, Some(Type::Function { params: wanted, .. })) =
            (&expr.kind, wanted)
        {
            let ty = self.check_lambda(params, body, wanted);
            self.type_map.insert(expr.id, ty.clone());
            return ty;
        }
        self.check_expr(expr)
    }

    /// The format spec of an f-string field must parse and suit its value.
    /// The compiler checks values whose type is not known here.
    fn check_format_spec(&mut self, spec: &str, ty: &Type, span: nsl_errors::Span) {
        use nsl_abi::format_spec::{FormatSpec, ValueClass};
        let mut ty = ty;
        while let Type::Borrow(inner) = ty {
            ty = inner;
        }
        let class = match ty {
            Type::Int | Type::Int4 | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 => {
                Some(ValueClass::Int)
            }
            Type::Float | Type::F32 | Type::F64 => Some(ValueClass::Float),
            Type::Str => Some(ValueClass::Str),
            Type::Bool => Some(ValueClass::Bool),
            _ => None,
        };
        let checked = FormatSpec::parse(spec).and_then(|parsed| match class {
            Some(class) => parsed.check(class),
            None => Ok(()),
        });
        if let Err(why) = checked {
            self.diagnostics
                .push(Diagnostic::error(why).with_label(span, "formatted here"));
        }
    }

    pub fn check_expr(&mut self, expr: &Expr) -> Type {
        let ty = match &expr.kind {
            ExprKind::IntLiteral(_) => Type::Int,
            ExprKind::FloatLiteral(_) => Type::Float,
            ExprKind::StringLiteral(_) => Type::Str,
            ExprKind::BoolLiteral(_) => Type::Bool,
            ExprKind::NoneLiteral => Type::NoneType,
            ExprKind::FString(parts) => {
                let mut field = None;
                for part in parts {
                    match part {
                        FStringPart::Expr(e) => {
                            field = Some((self.check_expr(e), e.span));
                            self.note_element_read(e);
                        }
                        FStringPart::Spec(spec) => {
                            if let Some((ty, span)) = &field {
                                self.check_format_spec(spec, ty, *span);
                            }
                        }
                        FStringPart::Text(_) => {}
                    }
                }
                Type::Str
            }
            ExprKind::Ident(sym) => {
                if let Some((sid, info)) = self.scopes.lookup(self.current_scope, *sym) {
                    let ty = info.ty.clone();
                    self.refuse_retyped_use(sid, *sym, &ty, expr.span);
                    self.refuse_unseen_value(*sym, expr.span);
                    if self.class_bindings.contains(&(sid, *sym)) {
                        self.note_class_value(expr.id, *sym, &ty);
                    }
                    ty
                } else {
                    let name = self.resolve_name(*sym);
                    let mut error = Diagnostic::error(format!("undefined variable `{name}`"))
                        .with_label(expr.span, "not found in scope");
                    if let Some(note) = missing_layer_note(&name) {
                        error = error.with_note(note);
                    }
                    self.diagnostics.push(error);
                    Type::Error
                }
            }
            ExprKind::SelfRef => {
                let self_sym = Symbol(self.interner.get_or_intern_static("self"));
                if let Some((_sid, info)) = self.scopes.lookup(self.current_scope, self_sym) {
                    info.ty.clone()
                } else {
                    self.diagnostics.push(
                        Diagnostic::error("`self` outside of model method")
                            .with_label(expr.span, "not inside a method"),
                    );
                    Type::Error
                }
            }
            ExprKind::BinaryOp { left, op, right } => {
                self.check_binary_op(left, *op, right, expr.span)
            }
            ExprKind::UnaryOp { op, operand } => self.check_unary_op(*op, operand, expr.span),
            ExprKind::Call { callee, args } => self.check_call(callee, args, expr.span),
            ExprKind::MemberAccess { object, member } => {
                let of_a_member = self.member_object;
                self.member_object = Some(object.id);
                let ty = self.check_member_access(object, *member, expr.span);
                self.member_object = of_a_member;
                // `d.key` reads an entry, where it is not a method or a store.
                if self.callee != Some(expr.id) && self.store_target != Some(expr.id) {
                    self.note_element_read(object);
                    // Generated code takes a float entry's bits for the number
                    // here, typed or not.
                    let object_ty = self.type_map.get(&object.id).map(Type::strip_borrow);
                    if is_float_scalar(&ty) && matches!(object_ty, Some(Type::Dict(..))) {
                        self.float_member_reads += 1;
                    }
                }
                // A module exports the models it declares, never instances.
                if matches!(ty, Type::Model { .. })
                    && matches!(self.type_map.get(&object.id), Some(Type::Module { .. }))
                {
                    self.note_class_value(expr.id, *member, &ty);
                }
                if self.callee != Some(expr.id)
                    && self.refuse_read_of_untyped(object, *member, expr.span)
                {
                    Type::Error
                } else {
                    ty
                }
            }
            ExprKind::Subscript { object, index } => {
                let obj_ty = self.check_expr(object);
                // Type-check the index expression(s)
                self.check_subscript_kind(index);
                if self.store_target != Some(expr.id) {
                    self.note_element_read(object);
                }
                // A position in a sequence is an int (a dict key is any
                // value). A float index used to be truncated (`xs[7 / 2]`
                // read element 3) or to fail Cranelift's verifier.
                if matches!(
                    obj_ty,
                    Type::List(_)
                        | Type::Str
                        | Type::Tuple(_)
                        | Type::FixedModelArray { .. }
                        | Type::FixedTensorArray { .. }
                ) || obj_ty.is_tensor()
                {
                    self.refuse_float_subscript(index);
                    self.refuse_tensor_positions(index, obj_ty.is_tensor());
                }
                if let Type::Dict(..) = obj_ty.strip_borrow() {
                    match index.as_ref() {
                        SubscriptKind::Index(key) => {
                            let ty = self.type_map.get(&key.id).cloned().unwrap_or(Type::Unknown);
                            self.refuse_non_str_key(&ty, key.span);
                        }
                        _ => {
                            self.error(
                                "a dict is read by one str key",
                                expr.span,
                                "it has no positions to slice",
                            );
                        }
                    }
                }
                match &obj_ty {
                    // A slice of a sequence is one of the same kind.
                    Type::List(_) if matches!(index.as_ref(), SubscriptKind::Slice { .. }) => {
                        obj_ty.clone()
                    }
                    Type::List(elem) => *elem.clone(),
                    Type::Dict(_, val) => *val.clone(),
                    Type::Str => Type::Str,
                    Type::Tuple(elems) => self.tuple_element(elems, index, expr.span),
                    // G6.1 — paper §3.2 closure: subscript on a `[Model; N]` array
                    // resolves to the element Model type so downstream `.field`
                    // access (`self.blocks[0].attn.wq`) can resolve through the
                    // recognizer-canonical path. Without this, the subscript
                    // returns `Unknown` and every subsequent field access falls
                    // through to the dict-lookup path — source-AD then can't
                    // extract a static Wengert tape and falls back to tape-AD,
                    // which works at runtime but disables WRGA's compile-time
                    // eliminator (`--wrga-report` silently no-ops).
                    //
                    // Every model of the module is typed before any statement
                    // is checked (`collect_model_signatures`), so an element
                    // model declared AFTER the enclosing model resolves here
                    // too. The bare-Model fallback below is for a lookup that
                    // finds no `Type::Model` (an element type the module does
                    // not define); member access on a fields-empty Model is
                    // lenient (`checker::ops.rs`), as in the for-loop arm.
                    Type::FixedModelArray { element_model, .. } => self.element_model_type(*element_model),
                    Type::FixedTensorArray { element, .. }
                        if matches!(index.as_ref(), SubscriptKind::Index(_)) =>
                    {
                        *element.clone()
                    }
                    Type::FixedTensorArray { .. } => {
                        self.error(
                            "a tensor array is read by one index",
                            expr.span,
                            "loop over it, or name the elements one by one",
                        );
                        Type::Error
                    }
                    ty if ty.is_tensor() => self.tensor_subscript(&obj_ty, index, expr.span),
                    _ => Type::Unknown,
                }
            }
            // `x |> sin` is `sin(x)`: the front end writes the call out, so
            // that a builtin is typed, checked and compiled one way. (Into a
            // builtin, a pipe was compiled as a call of the runtime function
            // of that name, whatever the builtin takes and hands back.)
            ExprKind::Pipe { left, right } if self.builtin_pipe_target(right).is_some() => {
                let Some((callee, rest)) = self.builtin_pipe_target(right) else { return Type::Error };
                let mut args = vec![Arg { name: None, value: (**left).clone(), span: left.span }];
                args.extend_from_slice(rest);
                self.rewrites.insert(expr.id, crate::Rewrite::PipeCall);
                self.check_call(callee, &args, expr.span)
            }
            ExprKind::Pipe { left, right } => {
                let left_ty = self.check_expr(left);
                let right_ty = self.check_expr(right);
                self.record_model_arguments(right, std::slice::from_ref(&left_ty));
                if matches!(left_ty.strip_borrow(), Type::FixedTensorArray { .. }) {
                    self.refuse_tensor_array_argument(0, left.span, &left_ty);
                }
                match &right_ty {
                    Type::Function { ret, .. } => *ret.clone(),
                    _ => {
                        // Could be a callable model or unknown function
                        let _ = left_ty;
                        Type::Unknown
                    }
                }
            }
            ExprKind::ListLiteral(items) => {
                if items.is_empty() {
                    Type::List(Box::new(Type::Unknown))
                } else {
                    let types: Vec<Type> = items.iter().map(|e| self.check_expr(e)).collect();
                    let elem_ty = self.common_element(items.iter(), &types, "list elements");
                    Type::List(Box::new(elem_ty))
                }
            }
            ExprKind::TupleLiteral(items) => {
                let types: Vec<Type> = items.iter().map(|e| self.check_expr(e)).collect();
                Type::Tuple(types)
            }
            ExprKind::DictLiteral(entries) => {
                if entries.is_empty() {
                    Type::Dict(Box::new(Type::Unknown), Box::new(Type::Unknown))
                } else {
                    // Dict literal keys that are bare identifiers are treated as
                    // string-like keys (e.g. { vocab_size: 50257 }), not variable lookups.
                    let mut key_ty = Type::Str;
                    for (i, (k, _)) in entries.iter().enumerate() {
                        if matches!(k.kind, ExprKind::Ident(_)) {
                            continue;
                        }
                        let ty = self.check_expr(k);
                        self.refuse_non_str_key(&ty, k.span);
                        if i == 0 && ty.is_indeterminate() {
                            key_ty = ty;
                        }
                    }
                    let values = entries.iter().map(|(_, v)| v);
                    let types: Vec<Type> = values.clone().map(|v| self.check_expr(v)).collect();
                    let val_ty = self.common_element(values, &types, "dict values");
                    Type::Dict(Box::new(key_ty), Box::new(val_ty))
                }
            }
            ExprKind::Lambda { params, body } => self.check_lambda(params, body, &[]),
            ExprKind::BlockExpr(block) => self.check_block_expr(block),
            ExprKind::ListComp {
                element,
                generators,
            } => {
                let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                let prev = self.current_scope;
                self.current_scope = scope;
                for generator in generators {
                    let iter_ty = self.check_expr(&generator.iterable);
                    self.note_element_read(&generator.iterable);
                    let elem_ty = self.iterated_type(&iter_ty, generator.iterable.span);
                    self.declare_pattern(&generator.pattern, &elem_ty);
                    for cond in &generator.conditions {
                        self.check_expr(cond);
                    }
                }
                let elem_ty = self.check_expr(element);
                self.current_scope = prev;
                Type::List(Box::new(elem_ty))
            }
            ExprKind::IfExpr {
                condition,
                then_expr,
                else_expr,
            } => {
                self.check_expr(condition);
                let then_ty = self.check_expr(then_expr);
                let else_ty = self.check_expr(else_expr);

                let is_parser_placeholder = |branch: &Expr| {
                    matches!(branch.kind, ExprKind::NoneLiteral) && branch.span.is_empty()
                };

                let branch_missing_value = |branch: &Expr| match &branch.kind {
                    ExprKind::BlockExpr(block) => !Self::block_expr_has_reachable_value(block),
                    _ => false,
                };

                if is_parser_placeholder(then_expr) || branch_missing_value(then_expr) {
                    self.diagnostics.push(
                        Diagnostic::error("if-expression then-branch must end with a value")
                            .with_label(then_expr.span, "this branch does not yield a value"),
                    );
                }

                if is_parser_placeholder(else_expr) {
                    self.diagnostics.push(
                        Diagnostic::error("if-expression requires an else branch that yields a value")
                            .with_label(expr.span, "add an else branch with a value"),
                    );
                }

                if branch_missing_value(else_expr) {
                    self.diagnostics.push(
                        Diagnostic::error("if-expression else-branch must end with a value")
                            .with_label(else_expr.span, "this branch does not yield a value"),
                    );
                }

                if is_parser_placeholder(then_expr)
                    || branch_missing_value(then_expr)
                    || is_parser_placeholder(else_expr)
                    || branch_missing_value(else_expr)
                {
                    Type::Unknown
                } else if matches!(then_ty, Type::Unknown) {
                    else_ty
                } else if matches!(else_ty, Type::Unknown) {
                    then_ty
                } else if is_assignable(&then_ty, &else_ty) {
                    if matches!(else_ty, Type::Function { .. }) {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "if-expression function values are not supported yet"
                            )
                            .with_label(
                                expr.span,
                                "lift the function selection into a statement or bind each branch separately",
                            ),
                        );
                        Type::Unknown
                    } else {
                        else_ty
                    }
                } else if is_assignable(&else_ty, &then_ty) {
                    if matches!(then_ty, Type::Function { .. }) {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "if-expression function values are not supported yet"
                            )
                            .with_label(
                                expr.span,
                                "lift the function selection into a statement or bind each branch separately",
                            ),
                        );
                        Type::Unknown
                    } else {
                        then_ty
                    }
                } else {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "if-expression branch type mismatch: then branch has type {}, else branch has type {}",
                            display_type(&then_ty),
                            display_type(&else_ty)
                        ))
                        .with_label(
                            then_expr.span,
                            format!("then branch is {}", display_type(&then_ty)),
                        )
                        .with_label(
                            else_expr.span,
                            format!("else branch is {}", display_type(&else_ty)),
                        ),
                    );
                    Type::Unknown
                }
            }
            ExprKind::Range { start, end, .. } => {
                for bound in [start, end].into_iter().flatten() {
                    let ty = self.check_expr(bound);
                    self.refuse_float_where_int("a range bound", bound, &ty);
                    self.refuse_tensor_where_number("a range bound", bound, &ty);
                }
                Type::List(Box::new(Type::Int))
            }
            ExprKind::Paren(inner) => self.check_expr(inner),
            ExprKind::Error => Type::Error,
        };

        self.type_map.insert(expr.id, ty.clone());
        ty
    }
}

impl<'a> TypeChecker<'a> {
    fn check_block_expr(&mut self, block: &Block) -> Type {
        self.check_block_expr_shadowing(block, self.current_scope);

        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
        let prev = self.current_scope;
        self.current_scope = scope;

        for stmt in &block.stmts {
            self.check_stmt(stmt);
        }

        let result_ty = if Self::block_expr_has_reachable_value(block) {
            let last = block.stmts.last().expect("reachable block expression must have a tail statement");
            if let StmtKind::Expr(expr) = &last.kind {
                self.type_map.get(&expr.id).cloned().unwrap_or(Type::Unknown)
            } else {
                Type::Unknown
            }
        } else {
            Type::Unknown
        };

        self.current_scope = prev;
        result_ty
    }

    fn block_expr_has_reachable_value(block: &Block) -> bool {
        let Some(last) = block.stmts.last() else {
            return false;
        };

        if !matches!(last.kind, StmtKind::Expr(_)) {
            return false;
        }

        block.stmts[..block.stmts.len().saturating_sub(1)]
            .iter()
            .all(|stmt| !Self::stmt_terminates_control_flow(stmt))
    }

    fn stmt_terminates_control_flow(stmt: &Stmt) -> bool {
        match &stmt.kind {
            StmtKind::Return(_) | StmtKind::Break | StmtKind::Continue => {
                true
            }
            StmtKind::If {
                then_block,
                elif_clauses,
                else_block,
                ..
            } => {
                Self::block_terminates_control_flow(then_block)
                    && elif_clauses
                        .iter()
                        .all(|(_, block)| Self::block_terminates_control_flow(block))
                    && else_block
                        .as_ref()
                        .is_some_and(Self::block_terminates_control_flow)
            }
            StmtKind::Match { arms, .. } => {
                !arms.is_empty()
                    && arms
                        .iter()
                        .all(|arm| Self::block_terminates_control_flow(&arm.body))
            }
            _ => false,
        }
    }

    fn block_terminates_control_flow(block: &Block) -> bool {
        block.stmts
            .last()
            .is_some_and(Self::stmt_terminates_control_flow)
    }

    fn check_block_expr_shadowing(&mut self, block: &Block, outer_scope: ScopeId) {
        let mut visible = std::collections::HashSet::new();
        for stmt in &block.stmts {
            self.check_block_expr_stmt_shadowing(stmt, outer_scope, &mut visible);
        }
    }

    fn check_block_expr_stmt_shadowing(
        &mut self,
        stmt: &Stmt,
        outer_scope: ScopeId,
        visible: &mut std::collections::HashSet<Symbol>,
    ) {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, .. } => {
                self.check_block_expr_pattern_shadowing(pattern, outer_scope, visible);
            }
            StmtKind::If {
                then_block,
                elif_clauses,
                else_block,
                ..
            } => {
                let mut then_visible = visible.clone();
                self.check_block_expr_shadowing_with_visible(then_block, outer_scope, &mut then_visible);
                for (_, block) in elif_clauses {
                    let mut elif_visible = visible.clone();
                    self.check_block_expr_shadowing_with_visible(block, outer_scope, &mut elif_visible);
                }
                if let Some(block) = else_block {
                    let mut else_visible = visible.clone();
                    self.check_block_expr_shadowing_with_visible(block, outer_scope, &mut else_visible);
                }
            }
            StmtKind::For { pattern, body, .. } => {
                self.check_block_expr_pattern_shadowing(pattern, outer_scope, visible);
                let mut body_visible = visible.clone();
                self.check_block_expr_shadowing_with_visible(body, outer_scope, &mut body_visible);
            }
            StmtKind::While { body, .. } => {
                let mut body_visible = visible.clone();
                self.check_block_expr_shadowing_with_visible(body, outer_scope, &mut body_visible);
            }
            StmtKind::WhileLet { pattern, body, .. } => {
                self.check_block_expr_pattern_shadowing(pattern, outer_scope, visible);
                let mut body_visible = visible.clone();
                self.check_block_expr_shadowing_with_visible(body, outer_scope, &mut body_visible);
            }
            StmtKind::Match { arms, .. } => {
                for arm in arms {
                    let mut arm_visible = visible.clone();
                    self.check_block_expr_pattern_shadowing(&arm.pattern, outer_scope, &mut arm_visible);
                    self.check_block_expr_shadowing_with_visible(&arm.body, outer_scope, &mut arm_visible);
                }
            }
            _ => {}
        }
    }

    fn check_block_expr_shadowing_with_visible(
        &mut self,
        block: &Block,
        outer_scope: ScopeId,
        visible: &mut std::collections::HashSet<Symbol>,
    ) {
        for stmt in &block.stmts {
            self.check_block_expr_stmt_shadowing(stmt, outer_scope, visible);
        }
    }

    fn check_block_expr_pattern_shadowing(
        &mut self,
        pattern: &Pattern,
        outer_scope: ScopeId,
        visible: &mut std::collections::HashSet<Symbol>,
    ) {
        match &pattern.kind {
            PatternKind::Ident(sym) => {
                if visible.contains(sym) || self.scopes.lookup(outer_scope, *sym).is_some() {
                    let name = self.resolve_name(*sym);
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "shadowing outer binding `{name}` inside an if-expression block is not supported yet"
                        ))
                        .with_label(pattern.span, "rename this binding or lift it out of the if-expression"),
                    );
                }
                visible.insert(*sym);
            }
            PatternKind::Tuple(items) | PatternKind::List(items) => {
                for item in items {
                    self.check_block_expr_pattern_shadowing(item, outer_scope, visible);
                }
            }
            PatternKind::Constructor { args, .. } | PatternKind::Or(args) => {
                for arg in args {
                    self.check_block_expr_pattern_shadowing(arg, outer_scope, visible);
                }
            }
            PatternKind::Rest(Some(sym)) => {
                if visible.contains(sym) || self.scopes.lookup(outer_scope, *sym).is_some() {
                    let name = self.resolve_name(*sym);
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "shadowing outer binding `{name}` inside an if-expression block is not supported yet"
                        ))
                        .with_label(pattern.span, "rename this binding or lift it out of the if-expression"),
                    );
                }
                visible.insert(*sym);
            }
            _ => {}
        }
    }
}
