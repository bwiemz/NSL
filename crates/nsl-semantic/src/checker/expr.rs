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
        params: nsl_ast::LambdaParamSlice,
        body: ExprId,
        expected: &[Type],
    ) -> Type {
        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Lambda);
        let prev = std::mem::replace(&mut self.current_scope, scope);
        let params_raw: Vec<LambdaParam> = self.arena.lambda_params(params).to_vec();
        let params = params_raw
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                let ty = match p.type_ann {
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
    pub(crate) fn check_expr_as(&mut self, expr: ExprId, wanted: Option<&Type>) -> Type {
        if let (ExprKind::Lambda { params, body }, Some(Type::Function { params: wanted, .. })) =
            (*self.arena.expr_kind(expr), wanted)
        {
            let ty = self.check_lambda(params, body, wanted);
            self.type_map.insert(self.arena.expr_id(expr), ty.clone());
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

    pub fn check_expr(&mut self, expr: ExprId) -> Type {
        let expr_id = self.arena.expr_id(expr);
        let expr_span = self.arena.expr_span(expr);
        let ty = match *self.arena.expr_kind(expr) {
            ExprKind::IntLiteral(_) => Type::Int,
            ExprKind::FloatLiteral(_) => Type::Float,
            ExprKind::StringLiteral(_) => Type::Str,
            ExprKind::BoolLiteral(_) => Type::Bool,
            ExprKind::NoneLiteral => Type::NoneType,
            ExprKind::FString(parts) => {
                let mut field = None;
                let raw_parts: Vec<FStringPart> = self.arena.fstring_parts(parts).to_vec();
                for part in raw_parts {
                    match part {
                        FStringPart::Expr(e) => {
                            field = Some((self.check_expr(e), self.arena.expr_span(e)));
                        }
                        FStringPart::Spec(spec) => {
                            if let Some((ty, span)) = &field {
                                let spec = self.arena.str(spec).to_owned();
                                self.check_format_spec(&spec, ty, *span);
                            }
                        }
                        FStringPart::Text(_) => {}
                    }
                }
                Type::Str
            }
            ExprKind::Ident(sym) => {
                if let Some((sid, info)) = self.scopes.lookup(self.current_scope, sym) {
                    let ty = info.ty.clone();
                    self.refuse_retyped_use(sid, sym, &ty, expr_span);
                    self.refuse_unseen_value(sym, expr_span);
                    if self.class_bindings.contains(&(sid, sym)) {
                        self.note_class_value(expr_id, sym, &ty);
                    }
                    ty
                } else {
                    let name = self.resolve_name(sym);
                    let mut error = Diagnostic::error(format!("undefined variable `{name}`"))
                        .with_label(expr_span, "not found in scope");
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
                            .with_label(expr_span, "not inside a method"),
                    );
                    Type::Error
                }
            }
            ExprKind::BinaryOp { left, op, right } => {
                self.check_binary_op(left, op, right, expr_span)
            }
            ExprKind::UnaryOp { op, operand } => self.check_unary_op(op, operand, expr_span),
            ExprKind::Call { callee, args } => {
                self.check_call(callee, self.arena.args(args), expr_span)
            }
            ExprKind::MemberAccess { object, member } => {
                let obj_node_id = self.arena.expr_id(object);
                let of_a_member = self.member_object;
                self.member_object = Some(obj_node_id);
                let ty = self.check_member_access(object, member, expr_span);
                self.member_object = of_a_member;
                if matches!(ty, Type::Model { .. })
                    && matches!(self.type_map.get(&obj_node_id), Some(Type::Module { .. }))
                {
                    self.note_class_value(expr_id, member, &ty);
                }
                if self.callee != Some(expr_id)
                    && self.refuse_read_of_untyped(object, member, expr_span)
                {
                    Type::Error
                } else {
                    ty
                }
            }
            ExprKind::Subscript { object, index } => {
                let obj_ty = self.check_expr(object);
                self.check_subscript_kind(index);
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
                    match *self.arena.subscript(index) {
                        SubscriptKind::Index(key) => {
                            let ty = self
                                .type_map
                                .get(&self.arena.expr_id(key))
                                .cloned()
                                .unwrap_or(Type::Unknown);
                            self.refuse_non_str_key(&ty, self.arena.expr_span(key));
                        }
                        _ => {
                            self.error(
                                "a dict is read by one str key",
                                expr_span,
                                "it has no positions to slice",
                            );
                        }
                    }
                }
                match &obj_ty {
                    Type::List(_)
                        if matches!(*self.arena.subscript(index), SubscriptKind::Slice { .. }) =>
                    {
                        obj_ty.clone()
                    }
                    Type::List(elem) => *elem.clone(),
                    Type::Dict(_, val) => *val.clone(),
                    Type::Str => Type::Str,
                    Type::Tuple(elems) => self.tuple_element(elems, index, expr_span),
                    Type::FixedModelArray { element_model, .. } => {
                        self.element_model_type(*element_model)
                    }
                    Type::FixedTensorArray { element, .. }
                        if matches!(*self.arena.subscript(index), SubscriptKind::Index(_)) =>
                    {
                        *element.clone()
                    }
                    Type::FixedTensorArray { .. } => {
                        self.error(
                            "a tensor array is read by one index",
                            expr_span,
                            "loop over it, or name the elements one by one",
                        );
                        Type::Error
                    }
                    ty if ty.is_tensor() => self.tensor_subscript(&obj_ty, index, expr_span),
                    _ => Type::Unknown,
                }
            }
            ExprKind::Pipe { left, right } if self.builtin_pipe_target(right).is_some() => {
                let Some((callee, rest)) = self.builtin_pipe_target(right) else {
                    return Type::Error;
                };
                let mut args = vec![Arg {
                    name: None,
                    value: left,
                    span: self.arena.expr_span(left),
                }];
                args.extend_from_slice(rest);
                self.rewrites.insert(expr_id, crate::Rewrite::PipeCall);
                self.check_call(callee, &args, expr_span)
            }
            ExprKind::Pipe { left, right } => {
                let left_ty = self.check_expr(left);
                let right_ty = self.check_expr(right);
                self.record_model_arguments(right, std::slice::from_ref(&left_ty));
                if matches!(left_ty.strip_borrow(), Type::FixedTensorArray { .. }) {
                    self.refuse_tensor_array_argument(0, self.arena.expr_span(left), &left_ty);
                }
                match &right_ty {
                    Type::Function { ret, .. } => *ret.clone(),
                    _ => {
                        let _ = left_ty;
                        Type::Unknown
                    }
                }
            }
            ExprKind::ListLiteral(items) => {
                let items = self.arena.exprs(items);
                if items.is_empty() {
                    Type::List(Box::new(Type::Unknown))
                } else {
                    let types: Vec<Type> = items.iter().map(|&e| self.check_expr(e)).collect();
                    let elem_ty = self.common_element(items.iter().copied(), &types, "list elements");
                    Type::List(Box::new(elem_ty))
                }
            }
            ExprKind::TupleLiteral(items) => {
                let types: Vec<Type> = self
                    .arena
                    .exprs(items)
                    .iter()
                    .map(|&e| self.check_expr(e))
                    .collect();
                Type::Tuple(types)
            }
            ExprKind::DictLiteral(entries) => {
                let entries = self.arena.pair_exprs(entries);
                if entries.is_empty() {
                    Type::Dict(Box::new(Type::Unknown), Box::new(Type::Unknown))
                } else {
                    let mut key_ty = Type::Str;
                    for (i, &(k, _)) in entries.iter().enumerate() {
                        if matches!(*self.arena.expr_kind(k), ExprKind::Ident(_)) {
                            continue;
                        }
                        let ty = self.check_expr(k);
                        self.refuse_non_str_key(&ty, self.arena.expr_span(k));
                        if i == 0 && ty.is_indeterminate() {
                            key_ty = ty;
                        }
                    }
                    let values: Vec<ExprId> = entries.iter().map(|&(_, v)| v).collect();
                    let types: Vec<Type> = values.iter().map(|&v| self.check_expr(v)).collect();
                    let val_ty = self.common_element(values.into_iter(), &types, "dict values");
                    Type::Dict(Box::new(key_ty), Box::new(val_ty))
                }
            }
            ExprKind::Lambda { params, body } => self.check_lambda(params, body, &[]),
            ExprKind::BlockExpr(block) => self.check_block_expr(&block),
            ExprKind::ListComp {
                element,
                generators,
            } => {
                let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                let prev = self.current_scope;
                self.current_scope = scope;
                let gens: Vec<CompGenerator> = self.arena.comp_gens(generators).to_vec();
                for generator in gens {
                    let iter_ty = self.check_expr(generator.iterable);
                    let elem_ty =
                        self.iterated_type(&iter_ty, self.arena.expr_span(generator.iterable));
                    self.declare_pattern(generator.pattern, &elem_ty);
                    for &cond in self.arena.exprs(generator.conditions) {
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

                let is_parser_placeholder = |arena: &AstArena, branch: ExprId| {
                    matches!(*arena.expr_kind(branch), ExprKind::NoneLiteral)
                        && arena.expr_span(branch).is_empty()
                };

                let branch_missing_value = |arena: &AstArena, branch: ExprId| match *arena.expr_kind(branch) {
                    ExprKind::BlockExpr(block) => !Self::block_expr_has_reachable_value(arena, &block),
                    _ => false,
                };

                let then_span = self.arena.expr_span(then_expr);
                let else_span = self.arena.expr_span(else_expr);

                if is_parser_placeholder(self.arena, then_expr)
                    || branch_missing_value(self.arena, then_expr)
                {
                    self.diagnostics.push(
                        Diagnostic::error("if-expression then-branch must end with a value")
                            .with_label(then_span, "this branch does not yield a value"),
                    );
                }

                if is_parser_placeholder(self.arena, else_expr) {
                    self.diagnostics.push(
                        Diagnostic::error("if-expression requires an else branch that yields a value")
                            .with_label(expr_span, "add an else branch with a value"),
                    );
                }

                if branch_missing_value(self.arena, else_expr) {
                    self.diagnostics.push(
                        Diagnostic::error("if-expression else-branch must end with a value")
                            .with_label(else_span, "this branch does not yield a value"),
                    );
                }

                if is_parser_placeholder(self.arena, then_expr)
                    || branch_missing_value(self.arena, then_expr)
                    || is_parser_placeholder(self.arena, else_expr)
                    || branch_missing_value(self.arena, else_expr)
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
                                expr_span,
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
                                expr_span,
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
                            then_span,
                            format!("then branch is {}", display_type(&then_ty)),
                        )
                        .with_label(
                            else_span,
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
            ExprKind::TryPropagate(inner) => {
                let inner_ty = self.check_expr(inner);
                if self.current_fails.is_none()
                    && self.scopes.enclosing_function(self.current_scope).is_some()
                {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "`?` cannot propagate failures from a function without a `fails { ... }` clause",
                        )
                        .with_code("E0410")
                        .with_rule("fails.propagate_without_clause")
                        .with_label(expr_span, "enclosing function does not declare `fails { ... }`")
                        .with_suggestion(nsl_errors::Suggestion::new(
                            expr_span,
                            "catch { err => ... }",
                            "declare `fails { ... }` on the function signature or handle locally with `catch { ... }`",
                        )),
                    );
                }
                if let ExprKind::Call { callee, .. } = *self.arena.expr_kind(inner)
                    && let ExprKind::Ident(callee_sym) = *self.arena.expr_kind(callee)
                    && let Some(callee_fails) = self.fn_fails.get(&callee_sym).cloned()
                    && let Some(caller_fails) = &self.current_fails
                {
                    for err_sym in callee_fails {
                        if !caller_fails.contains(&err_sym) {
                            let err_name = self.resolve_name(err_sym);
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`?` may fail with `{err_name}`, which is not declared in enclosing `fails {{ ... }}`"
                                ))
                                .with_code("E0413")
                                .with_rule("fails.undeclared_error_type")
                                .with_label(expr_span, format!("propagate `{err_name}`"))
                                .with_suggestion(nsl_errors::Suggestion::new(expr_span, format!("fails {{ ..., {err_name} }}"), "add error type to `fails`")),
                            );
                        }
                    }
                }
                match inner_ty {
                    Type::Optional(t) => *t,
                    other => other,
                }
            }
            ExprKind::Catch { expr: inner, arms } => {
                let expr_ty = self.check_expr(inner);
                let arms_raw: Vec<CatchArm> = self.arena.catch_arms(arms).to_vec();
                let mut result_ty = expr_ty.clone();
                for arm in arms_raw {
                    let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                    let prev = self.current_scope;
                    self.current_scope = scope;
                    self.check_catch_pattern(arm.pattern);
                    let arm_ty = self.check_expr(arm.body);
                    self.current_scope = prev;
                    if result_ty.is_indeterminate() && !arm_ty.is_indeterminate() {
                        result_ty = arm_ty;
                    } else if !expr_ty.is_indeterminate()
                        && !arm_ty.is_indeterminate()
                        && !is_assignable(&arm_ty, &expr_ty)
                    {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "`catch` arm returns {}, expected {}",
                                display_type(&arm_ty),
                                display_type(&expr_ty),
                            ))
                            .with_code("E0412")
                            .with_rule("fails.catch_arm_mismatch")
                            .with_label(arm.span, format!("expected {}", display_type(&expr_ty))),
                        );
                    }
                }
                result_ty
            }
            ExprKind::Coalesce { lhs, rhs } => {
                let l_ty = self.check_expr(lhs);
                let r_ty = self.check_expr(rhs);
                match l_ty {
                    Type::Optional(inner) => {
                        if !r_ty.is_indeterminate()
                            && !inner.is_indeterminate()
                            && !is_assignable(&r_ty, &inner)
                        {
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`??` fallback has type {}, expected {}",
                                    display_type(&r_ty),
                                    display_type(&inner),
                                ))
                                .with_code("E0415")
                                .with_rule("fails.coalesce_mismatch")
                                .with_label(self.arena.expr_span(rhs), format!("expected {}", display_type(&inner))),
                            );
                        }
                        *inner
                    }
                    Type::NoneType => r_ty,
                    Type::Unknown | Type::Error => {
                        if r_ty.is_indeterminate() { l_ty } else { r_ty }
                    }
                    other => other,
                }
            }
            ExprKind::Paren(inner) => self.check_expr(inner),
            ExprKind::Error => Type::Error,
        };

        self.type_map.insert(expr_id, ty.clone());
        ty
    }
}

impl<'a> TypeChecker<'a> {
    fn check_block_expr(&mut self, block: &Block) -> Type {
        self.check_block_expr_shadowing(block, self.current_scope);

        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
        let prev = self.current_scope;
        self.current_scope = scope;

        for &stmt in self.arena.stmts(block.stmts) {
            self.check_stmt(stmt);
        }

        let result_ty = if Self::block_expr_has_reachable_value(self.arena, block) {
            let last = *self
                .arena
                .stmts(block.stmts)
                .last()
                .expect("reachable block expression must have a tail statement");
            if let StmtKind::Expr(expr) = *self.arena.stmt_kind(last) {
                self.type_map
                    .get(&self.arena.expr_id(expr))
                    .cloned()
                    .unwrap_or(Type::Unknown)
            } else {
                Type::Unknown
            }
        } else {
            Type::Unknown
        };

        self.current_scope = prev;
        result_ty
    }

    fn block_expr_has_reachable_value(arena: &AstArena, block: &Block) -> bool {
        let stmts = arena.stmts(block.stmts);
        let Some(&last) = stmts.last() else {
            return false;
        };

        if !matches!(*arena.stmt_kind(last), StmtKind::Expr(_)) {
            return false;
        }

        stmts[..stmts.len().saturating_sub(1)]
            .iter()
            .all(|&stmt| !Self::stmt_terminates_control_flow(arena, stmt))
    }

    fn stmt_terminates_control_flow(arena: &AstArena, stmt: StmtId) -> bool {
        match *arena.stmt_kind(stmt) {
            StmtKind::Return(_) | StmtKind::Break | StmtKind::Continue => true,
            StmtKind::If {
                then_block,
                elif_clauses,
                else_block,
                ..
            } => {
                Self::block_terminates_control_flow(arena, &then_block)
                    && arena
                        .elifs(elif_clauses)
                        .iter()
                        .all(|(_, block)| Self::block_terminates_control_flow(arena, block))
                    && else_block
                        .as_ref()
                        .is_some_and(|b| Self::block_terminates_control_flow(arena, b))
            }
            StmtKind::Match { arms, .. } => {
                let arms = arena.match_arms(arms);
                !arms.is_empty()
                    && arms
                        .iter()
                        .all(|arm| Self::block_terminates_control_flow(arena, &arm.body))
            }
            _ => false,
        }
    }

    fn block_terminates_control_flow(arena: &AstArena, block: &Block) -> bool {
        arena
            .stmts(block.stmts)
            .last()
            .is_some_and(|&s| Self::stmt_terminates_control_flow(arena, s))
    }

    fn check_block_expr_shadowing(&mut self, block: &Block, outer_scope: ScopeId) {
        let mut visible = std::collections::HashSet::new();
        for &stmt in self.arena.stmts(block.stmts) {
            self.check_block_expr_stmt_shadowing(stmt, outer_scope, &mut visible);
        }
    }

    fn check_block_expr_stmt_shadowing(
        &mut self,
        stmt: StmtId,
        outer_scope: ScopeId,
        visible: &mut std::collections::HashSet<Symbol>,
    ) {
        match *self.arena.stmt_kind(stmt) {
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
                self.check_block_expr_shadowing_with_visible(&then_block, outer_scope, &mut then_visible);
                for (_, block) in self.arena.elifs(elif_clauses) {
                    let mut elif_visible = visible.clone();
                    self.check_block_expr_shadowing_with_visible(block, outer_scope, &mut elif_visible);
                }
                if let Some(block) = else_block {
                    let mut else_visible = visible.clone();
                    self.check_block_expr_shadowing_with_visible(&block, outer_scope, &mut else_visible);
                }
            }
            StmtKind::For { pattern, body, .. } => {
                self.check_block_expr_pattern_shadowing(pattern, outer_scope, visible);
                let mut body_visible = visible.clone();
                self.check_block_expr_shadowing_with_visible(&body, outer_scope, &mut body_visible);
            }
            StmtKind::While { body, .. } => {
                let mut body_visible = visible.clone();
                self.check_block_expr_shadowing_with_visible(&body, outer_scope, &mut body_visible);
            }
            StmtKind::WhileLet { pattern, body, .. } => {
                self.check_block_expr_pattern_shadowing(pattern, outer_scope, visible);
                let mut body_visible = visible.clone();
                self.check_block_expr_shadowing_with_visible(&body, outer_scope, &mut body_visible);
            }
            StmtKind::Match { arms, .. } => {
                for arm in self.arena.match_arms(arms) {
                    let mut arm_visible = visible.clone();
                    self.check_block_expr_pattern_shadowing(arm.pattern, outer_scope, &mut arm_visible);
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
        for &stmt in self.arena.stmts(block.stmts) {
            self.check_block_expr_stmt_shadowing(stmt, outer_scope, visible);
        }
    }

    fn check_block_expr_pattern_shadowing(
        &mut self,
        pattern: PatternId,
        outer_scope: ScopeId,
        visible: &mut std::collections::HashSet<Symbol>,
    ) {
        let pat_span = self.arena.pattern_span(pattern);
        match *self.arena.pattern_kind(pattern) {
            PatternKind::Ident(sym) => {
                if visible.contains(&sym) || self.scopes.lookup(outer_scope, sym).is_some() {
                    let name = self.resolve_name(sym);
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "shadowing outer binding `{name}` inside an if-expression block is not supported yet"
                        ))
                        .with_label(pat_span, "rename this binding or lift it out of the if-expression"),
                    );
                }
                visible.insert(sym);
            }
            PatternKind::Tuple(items) | PatternKind::List(items) => {
                for &item in self.arena.patterns(items) {
                    self.check_block_expr_pattern_shadowing(item, outer_scope, visible);
                }
            }
            PatternKind::Constructor { args, .. } | PatternKind::Or(args) => {
                for &arg in self.arena.patterns(args) {
                    self.check_block_expr_pattern_shadowing(arg, outer_scope, visible);
                }
            }
            PatternKind::Rest(Some(sym)) => {
                if visible.contains(&sym) || self.scopes.lookup(outer_scope, sym).is_some() {
                    let name = self.resolve_name(sym);
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "shadowing outer binding `{name}` inside an if-expression block is not supported yet"
                        ))
                        .with_label(pat_span, "rename this binding or lift it out of the if-expression"),
                    );
                }
                visible.insert(sym);
            }
            _ => {}
        }
    }

    fn check_catch_pattern(&mut self, pattern: nsl_ast::PatternId) {
        let pat_span = self.arena.pattern_span(pattern);
        match *self.arena.pattern_kind(pattern) {
            PatternKind::Wildcard => {}
            PatternKind::Ident(sym) => {
                if let Some((_, info)) = self.scopes.lookup(self.current_scope, sym)
                    && matches!(info.ty, Type::Struct { .. } | Type::Enum { .. })
                {
                    return;
                }
                let err_sym = Symbol(self.interner.get_or_intern("Error"));
                let err_ty = self
                    .scopes
                    .lookup(self.current_scope, err_sym)
                    .map(|(_, info)| info.ty.clone())
                    .unwrap_or(Type::Unknown);
                self.declare_pattern(pattern, &err_ty);
            }
            PatternKind::Constructor { path, args } => {
                let path_syms = self.arena.symbols(path).to_vec();
                let mut field_ty = Type::Str;
                if let Some(&ty_sym) = path_syms.last() {
                    if let Some((_, info)) = self.scopes.lookup(self.current_scope, ty_sym) {
                        if let Type::Struct { fields, .. } = &info.ty
                            && let Some((_, ft)) = fields.first()
                        {
                            field_ty = ft.clone();
                        }
                    } else {
                        let name = self.resolve_name(ty_sym);
                        self.diagnostics.push(
                            Diagnostic::error(format!("unknown error type `{name}` in `catch` pattern"))
                                .with_code("E0414")
                                .with_rule("fails.unknown_catch_type")
                                .with_label(pat_span, format!("`{name}` is not a known error type")),
                        );
                    }
                }
                for &arg_pat in &self.arena.patterns(args).to_vec() {
                    match *self.arena.pattern_kind(arg_pat) {
                        PatternKind::Wildcard | PatternKind::Rest(_) => {}
                        PatternKind::Ident(_) => self.declare_pattern(arg_pat, &field_ty),
                        _ => self.check_catch_pattern(arg_pat),
                    }
                }
            }
            PatternKind::Or(patterns) => {
                for &p in &self.arena.patterns(patterns).to_vec() {
                    self.check_catch_pattern(p);
                }
            }
            _ => self.check_match_pattern(pattern, &Type::Unknown, false),
        }
    }
}
