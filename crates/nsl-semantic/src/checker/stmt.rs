use super::*;

impl<'a> TypeChecker<'a> {
    // ===== Statement checking =====

    /// A `grad` target is one stored tensor. The backward finds its gradient
    /// by identity, so a computed tensor, which the block cannot name, got
    /// zeros; a list, tuple, model or number is no tensor and aborted.
    fn check_grad_target(&mut self, target: ExprId, ty: &Type) {
        let mut expr = target;
        while let ExprKind::Paren(inner) = *self.arena.expr_kind(expr) {
            expr = inner;
        }
        let stored = match *self.arena.expr_kind(expr) {
            ExprKind::Ident(_) | ExprKind::SelfRef => true,
            // A field or a dict entry. A tensor's attributes are not stored.
            ExprKind::MemberAccess { object, .. } => !self.is_tensor_node(object),
            // An element of a list, tuple or dict. Indexing a tensor copies.
            ExprKind::Subscript { object, index } => {
                matches!(*self.arena.subscript(index), SubscriptKind::Index(_))
                    && !self.is_tensor_node(object)
            }
            _ => false,
        };
        let problem = if !stored {
            "a `grad` target must be a tensor the block can read by the same name: a variable, \
             a field, or an element of a list, tuple or dict. A computed tensor is new, so the \
             block never reads it and its gradient is zero; bind it with `let` first and use \
             that name in the block"
                .to_string()
        } else if !may_be_tensor(ty) {
            format!(
                "a `grad` target must be one tensor, and this is `{}`. Differentiate one tensor \
                 per `grad` block",
                display_type(ty)
            )
        } else {
            return;
        };
        self.diagnostics.push(
            Diagnostic::error(problem)
                .with_label(self.arena.expr_span(target), "not a tensor the block reads"),
        );
    }

    fn is_tensor_node(&self, expr: ExprId) -> bool {
        self.type_map
            .get(&self.arena.expr_id(expr))
            .is_some_and(Type::is_tensor)
    }

    pub(crate) fn check_stmt(&mut self, stmt: StmtId) {
        let stmt_span = self.arena.stmt_span(stmt);
        match *self.arena.stmt_kind(stmt) {
            StmtKind::VarDecl {
                is_const,
                pattern,
                type_ann,
                value,
            } => self.check_var_decl(is_const, pattern, type_ann, value, stmt_span),
            StmtKind::FnDef(fn_def) => self.check_fn_def(&fn_def),
            StmtKind::ModelDef(model_def) => self.check_model_def(&model_def),
            StmtKind::StructDef(struct_def) => self.check_struct_def(&struct_def),
            StmtKind::EnumDef(enum_def) => self.check_enum_def(&enum_def),
            StmtKind::If {
                condition,
                then_block,
                elif_clauses,
                else_block,
            } => {
                self.check_expr(condition);
                self.check_block(&then_block, ScopeKind::Block);
                for &(cond, block) in self.arena.elifs(elif_clauses).to_vec().iter() {
                    self.check_expr(cond);
                    self.check_block(&block, ScopeKind::Block);
                }
                if let Some(else_block) = else_block {
                    self.check_block(&else_block, ScopeKind::Block);
                }
            }
            StmtKind::For {
                pattern,
                iterable,
                body,
            } => {
                let iter_ty = self.check_expr(iterable);
                let elem_ty = self.iterated_type(&iter_ty, self.arena.expr_span(iterable));
                let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Loop);
                let prev = self.current_scope;
                self.current_scope = scope;
                self.declare_pattern(pattern, &elem_ty);
                self.note_own_bindings();
                self.note_retyping_by_loop(pattern);
                for &s in self.arena.stmts(body.stmts) {
                    self.check_stmt(s);
                }
                self.current_scope = prev;
            }
            StmtKind::While { condition, body } => {
                self.check_expr(condition);
                self.check_block(&body, ScopeKind::Loop);
            }
            StmtKind::WhileLet {
                pattern,
                expr,
                body,
            } => {
                let ty = self.check_expr(expr);
                let inner_ty = match &ty {
                    Type::Optional(inner) => *inner.clone(),
                    _ => ty,
                };
                let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Loop);
                let prev = self.current_scope;
                self.current_scope = scope;
                self.declare_pattern(pattern, &inner_ty);
                self.note_own_bindings();
                self.note_retyping_by_loop(pattern);
                for &s in self.arena.stmts(body.stmts) {
                    self.check_stmt(s);
                }
                self.current_scope = prev;
            }
            StmtKind::Match { subject, arms } => {
                let subject_ty = self.check_expr(subject);
                let arms_raw: Vec<MatchArm> = self.arena.match_arms(arms).to_vec();
                for arm in arms_raw {
                    let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                    let prev = self.current_scope;
                    self.current_scope = scope;
                    self.check_match_pattern(arm.pattern, &subject_ty, false);
                    self.note_own_bindings();
                    if let Some(guard) = arm.guard {
                        self.check_expr(guard);
                    }
                    for &s in self.arena.stmts(arm.body.stmts) {
                        self.check_stmt(s);
                    }
                    self.current_scope = prev;
                }
            }
            StmtKind::Return(expr) => {
                self.refuse_leaving_tape("return", false, stmt_span);
                if self.leaves_train_block(false) {
                    self.refuse_leaving_train_block("return", stmt_span);
                } else if self.scopes.enclosing_function(self.current_scope).is_none() {
                    self.diagnostics.push(
                        Diagnostic::error("`return` outside of function")
                            .with_label(stmt_span, "not inside a function"),
                    );
                }
                if expr.is_none()
                    && let Some(declared) = &self.current_return_type
                    && !matches!(declared, Type::Void | Type::Optional(_) | Type::NoneType)
                    && !declared.is_indeterminate()
                {
                    let message = format!(
                        "`return` gives no value, but the return type is {}",
                        display_type(declared)
                    );
                    self.diagnostics
                        .push(Diagnostic::error(message).with_label(stmt_span, "add the value"));
                }
                if let Some(expr) = expr {
                    let expr_span = self.arena.expr_span(expr);
                    let mut ty = self.check_expr(expr);
                    let expected = self.current_return_type.clone();
                    if let Some(expected) = &expected {
                        ty = self.adapt_literal(expr, ty, expected);
                    }
                    if let Some(expected) = &expected
                        && !is_assignable(&ty, expected)
                    {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "return type mismatch: expected {}, got {}",
                                display_type(expected), display_type(&ty)
                            ))
                            .with_label(expr_span, "wrong type"),
                        );
                    } else if matches!(expected, Some(Type::Void))
                        && ty != Type::Error
                        && let Some(function) =
                            self.scopes.enclosing_function(self.current_scope)
                    {
                        let what = match self.scopes.kind(function) {
                            ScopeKind::Function => Some("function"),
                            ScopeKind::Method if ty != Type::Void => Some("method"),
                            _ => None,
                        };
                        if let Some(what) = what {
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "this {what} returns a value but declares no return type"
                                ))
                                .with_label(
                                    expr_span,
                                    "add one to the signature, such as `-> Tensor`",
                                ),
                            );
                        }
                    }
                }
            }
            StmtKind::Break => {
                self.refuse_leaving_tape("break", true, stmt_span);
                if self.leaves_train_block(true) {
                    self.refuse_leaving_train_block("break", stmt_span);
                } else if !self.scopes.is_in_loop(self.current_scope) {
                    self.diagnostics.push(
                        Diagnostic::error("`break` outside of loop")
                            .with_label(stmt_span, "not inside a loop"),
                    );
                }
            }
            StmtKind::Continue => {
                self.refuse_leaving_tape("continue", true, stmt_span);
                if self.leaves_train_block(true) {
                    self.refuse_leaving_train_block("continue", stmt_span);
                } else if !self.scopes.is_in_loop(self.current_scope) {
                    self.diagnostics.push(
                        Diagnostic::error("`continue` outside of loop")
                            .with_label(stmt_span, "not inside a loop"),
                    );
                }
            }
            StmtKind::Assign { target, op, value } => {
                let target_ty = self.check_expr(target);
                let target_ty = self.tensor_element_target(target).unwrap_or(target_ty);
                let target_id = self.arena.expr_id(target);
                let target_span = self.arena.expr_span(target);
                let value_span = self.arena.expr_span(value);
                if let ExprKind::MemberAccess { object, member } = *self.arena.expr_kind(target)
                    && matches!(self.type_map.get(&self.arena.expr_id(object)), Some(Type::Dict(..)))
                {
                    self.rewrites.insert(target_id, crate::Rewrite::DictKey(member));
                }
                let value_ty = self.check_expr(value);

                // Check const violation & immutable borrow mutation protection
                if let ExprKind::Ident(sym) = *self.arena.expr_kind(target)
                    && let Some((_sid, info)) = self.scopes.lookup(self.current_scope, sym)
                {
                    if matches!(info.ty, Type::Borrow(_)) {
                        let name = self.resolve_name(sym);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot mutate borrowed value `{name}` (`{}`)",
                                display_type(&info.ty)
                            ))
                            .with_code("E0420")
                            .with_rule("borrow.mutate_borrowed")
                            .with_label(target_span, "borrowed `&T` is read-only")
                            .with_suggestion(nsl_errors::Suggestion::new(
                                target_span,
                                format!("let {name}_owned = {name}.clone()"),
                                "clone before mutating or take an owned parameter",
                            )),
                        );
                    }
                    if info.is_const {
                        let name = self.resolve_name(sym);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot assign to `{name}`: declared as const"
                            ))
                            .with_label(target_span, "const binding")
                            .with_label(info.def_span, "declared here"),
                        );
                    }
                } else if let ExprKind::MemberAccess { object, .. } = *self.arena.expr_kind(target)
                    && let Some(obj_ty) = self.type_map.get(&self.arena.expr_id(object))
                    && matches!(obj_ty, Type::Borrow(_))
                {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot mutate field through borrowed `{}`",
                            display_type(obj_ty)
                        ))
                        .with_code("E0420")
                        .with_rule("borrow.mutate_borrowed")
                        .with_label(target_span, "borrowed `&T` is read-only"),
                    );
                }

                // Check type compatibility
                if op == AssignOp::Assign {
                    self.learn_element_type(target, &value_ty);
                    let value_ty = self.adapt_literal(value, value_ty, &target_ty);
                    if !is_assignable(&value_ty, &target_ty) && !target_ty.is_indeterminate() {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "type mismatch in assignment: expected {}, got {}",
                                display_type(&target_ty), display_type(&value_ty)
                            ))
                            .with_label(value_span, "wrong type"),
                        );
                    }
                } else {
                    self.check_compound_assign(&target_ty, op, &value_ty, value_span);
                }
            }
            StmtKind::Import(_) | StmtKind::FromImport(_) => {}
            StmtKind::Expr(expr) => {
                self.check_expr(expr);
            }
            StmtKind::Decorated { decorators, stmt: inner_stmt } => {
                let decos_raw: Vec<Decorator> = self.arena.decorators(decorators).to_vec();
                let inner_id = self.arena.stmt_id(inner_stmt);
                let inner_kind = *self.arena.stmt_kind(inner_stmt);
                for deco in &decos_raw {
                    let deco_syms = self.arena.symbols(deco.name);
                    if deco_syms.len() == 1 {
                        let dname = self.interner.resolve(deco_syms[0].0).unwrap_or("").to_string();
                        if dname == "test" {
                            if let StmtKind::FnDef(fn_def) = inner_kind {
                                if !fn_def.params.is_empty() {
                                    self.diagnostics.push(
                                        Diagnostic::error("@test function must have no parameters")
                                            .with_label(fn_def.span, "has parameters"),
                                    );
                                }
                                if fn_def.return_type.is_some() {
                                    self.diagnostics.push(
                                        Diagnostic::error("@test function must not have a return type")
                                            .with_label(fn_def.span, "has return type"),
                                    );
                                }
                            } else {
                                self.diagnostics.push(
                                    Diagnostic::error("@test can only decorate a function definition")
                                        .with_label(deco.span, "invalid @test target"),
                                );
                            }
                        }

                        if dname == "quantize" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner.resolve(s.0).unwrap_or("").to_string()
                            };
                            crate::quant_requests::validate_quantize_decorator(
                                self.arena,
                                deco,
                                &resolve,
                                &mut self.diagnostics,
                            );
                        }

                        if dname == "fp8_compute" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner.resolve(s.0).unwrap_or("").to_string()
                            };
                            crate::fp8::validate_fp8_compute_decorator(
                                self.arena,
                                deco,
                                &resolve,
                                &mut self.diagnostics,
                            );
                        }

                        if dname == "fuse" {
                            match inner_kind {
                                StmtKind::FnDef(_) => {}
                                StmtKind::KernelDef(_) => {
                                    self.diagnostics.push(
                                        Diagnostic::error("@fuse cannot be applied to kernel blocks (kernel blocks are already single PTX kernels)")
                                            .with_label(deco.span, "invalid @fuse target")
                                    );
                                }
                                StmtKind::ModelDef(_) => {
                                    self.diagnostics.push(
                                        Diagnostic::error("@fuse cannot be applied to model methods; extract the fusible logic into a standalone fn")
                                            .with_label(deco.span, "invalid @fuse target")
                                    );
                                }
                                _ => {
                                    self.diagnostics.push(
                                        Diagnostic::error("@fuse can only be applied to fn declarations")
                                            .with_label(deco.span, "invalid @fuse target")
                                    );
                                }
                            }
                        }

                        if dname == "inspect" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner.resolve(s.0).unwrap_or("").to_string()
                            };
                            crate::inspect::validate_inspect_decorator(
                                self.arena,
                                deco,
                                &resolve,
                                &mut self.diagnostics,
                            );
                        }

                        #[cfg(feature = "experimental-cfie")]
                        if dname == "cfie" {
                            if matches!(inner_kind, StmtKind::ServeBlock(_)) {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner.resolve(s.0).unwrap_or("").to_string()
                                };
                                crate::cfie::validate_cfie_decorator(
                                    self.arena,
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            } else {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "@cfie can only be applied to serve blocks".to_string(),
                                    )
                                    .with_label(deco.span, "invalid @cfie target"),
                                );
                            }
                        }

                        #[cfg(feature = "experimental-cpdt")]
                        if dname == "cpdt" {
                            if let Some(prev_span) = self.cpdt_decorator_span {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "@cpdt may appear at most once per program (Phase 1 restriction)".to_string(),
                                    )
                                    .with_label(deco.span, "duplicate @cpdt decorator")
                                    .with_label(prev_span, "previous @cpdt decorator here"),
                                );
                            } else {
                                self.cpdt_decorator_span = Some(deco.span);
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner.resolve(s.0).unwrap_or("").to_string()
                                };
                                crate::cpdt::validate_cpdt_decorator(
                                    self.arena,
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                        }

                        #[cfg(feature = "experimental-cep")]
                        if dname == "cep_prune" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner.resolve(s.0).unwrap_or("").to_string()
                            };
                            crate::cep::validate_cep_prune_decorator(
                                self.arena,
                                deco,
                                &resolve,
                                &mut self.diagnostics,
                            );
                        }
                        #[cfg(feature = "experimental-cep")]
                        if dname == "cep_search" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner.resolve(s.0).unwrap_or("").to_string()
                            };
                            crate::cep::validate_cep_search_decorator(
                                self.arena,
                                deco,
                                &resolve,
                                &mut self.diagnostics,
                            );
                        }

                        #[cfg(feature = "experimental-csha")]
                        if dname == "csha" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner.resolve(s.0).unwrap_or("").to_string()
                            };
                            if let Some(cfg) = crate::csha::validate_csha_decorator(
                                self.arena,
                                deco,
                                &resolve,
                                &mut self.diagnostics,
                            ) {
                                let model_name: Option<String> = match inner_kind {
                                    StmtKind::ModelDef(model_def) => Some(
                                        self.interner
                                            .resolve(model_def.name.0)
                                            .unwrap_or("")
                                            .to_string(),
                                    ),
                                    StmtKind::VarDecl { pattern, .. } => {
                                        if let nsl_ast::pattern::PatternKind::Ident(sym)
                                            = *self.arena.pattern_kind(pattern)
                                        {
                                            Some(
                                                self.interner
                                                    .resolve(sym.0)
                                                    .unwrap_or("")
                                                    .to_string(),
                                            )
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                };
                                if let Some(name) = model_name
                                    && !name.is_empty()
                                {
                                    self.csha_configs.push((name, cfg));
                                }
                            }
                        }

                        if dname == "fase" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner.resolve(s.0).unwrap_or("").to_string()
                            };
                            crate::cftp::validate_fase_decorator(
                                self.arena,
                                deco,
                                &resolve,
                                &mut self.diagnostics,
                            );
                        }
                        if dname == "pca" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner.resolve(s.0).unwrap_or("").to_string()
                            };
                            if let Some(cfg) = crate::cftp::validate_pca_decorator(
                                self.arena,
                                deco,
                                &resolve,
                                &mut self.diagnostics,
                            ) {
                                self.pca_configs.push(cfg);
                            }
                        }
                        if dname == "fused_lm_ce" {
                            if !matches!(inner_kind, StmtKind::TrainBlock(_)) {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "@fused_lm_ce may only be applied to a `train` block"
                                            .to_string(),
                                    )
                                    .with_label(deco.span, "invalid @fused_lm_ce target"),
                                );
                            } else if self
                                .fused_ce_configs
                                .iter()
                                .any(|c| c.train_block_stmt_id == inner_id)
                            {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "@fused_lm_ce: at most one decorator per `train` \
                                         block (this train block already has one)."
                                            .to_string(),
                                    )
                                    .with_label(deco.span, "duplicate @fused_lm_ce decorator"),
                                );
                            } else {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner.resolve(s.0).unwrap_or("").to_string()
                                };
                                if let Some(mut cfg) = crate::cftp::validate_fused_ce_decorator(
                                    self.arena,
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                ) {
                                    cfg.train_block_stmt_id = inner_id;
                                    self.fused_ce_configs.push(cfg);
                                }
                            }
                        }

                        #[cfg(feature = "experimental-cpkd")]
                        if dname == "fused_kl_ce" {
                            if !matches!(inner_kind, StmtKind::DistillBlock(_)) {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "@fused_kl_ce may only be applied to a `distill` block"
                                            .to_string(),
                                    )
                                    .with_label(deco.span, "invalid @fused_kl_ce target"),
                                );
                            } else if self
                                .fused_kl_ce_configs
                                .iter()
                                .any(|c| c.distill_block_stmt_id == inner_id)
                            {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "@fused_kl_ce: at most one decorator per `distill` \
                                         block (this distill block already has one)."
                                            .to_string(),
                                    )
                                    .with_label(deco.span, "duplicate @fused_kl_ce decorator"),
                                );
                            } else {
                                #[cfg(feature = "experimental-cpkd")]
                                {
                                    let resolve = |s: nsl_ast::Symbol| -> String {
                                        self.interner.resolve(s.0).unwrap_or("").to_string()
                                    };
                                    if let Some(mut cfg) =
                                        crate::cpkd::validate_fused_kl_ce_decorator(
                                            self.arena,
                                            deco,
                                            &resolve,
                                            &mut self.diagnostics,
                                        )
                                    {
                                        cfg.distill_block_stmt_id = inner_id;
                                        self.fused_kl_ce_configs.push(cfg);
                                    }
                                }
                            }
                        }

                        #[cfg(feature = "experimental-wrga")]
                        if dname == "wrga" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner.resolve(s.0).unwrap_or("").to_string()
                            };
                            if let Some(cfg) = crate::wrga::validate_wrga_decorator(
                                self.arena,
                                deco,
                                &resolve,
                                &mut self.diagnostics,
                            ) {
                                self.wrga_configs.push(cfg);
                            }
                        }
                        #[cfg(feature = "experimental-wrga")]
                        if dname == "freeze" {
                            if !is_model_target(self.arena, &inner_kind) {
                                self.diagnostics.push(
                                    Diagnostic::error("@freeze can only be applied to a model (or a let-binding whose RHS is a model)")
                                        .with_label(deco.span, "invalid @freeze target"),
                                );
                            } else {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner.resolve(s.0).unwrap_or("").to_string()
                                };
                                let mut cfg = crate::wrga::validate_freeze_decorator(
                                    self.arena,
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                                cfg.target = match inner_kind {
                                    StmtKind::ModelDef(md) => {
                                        Some(crate::wrga::FreezeTarget::Model(resolve(md.name)))
                                    }
                                    StmtKind::VarDecl { pattern, .. } => {
                                        match *self.arena.pattern_kind(pattern) {
                                            nsl_ast::pattern::PatternKind::Ident(sym) => {
                                                Some(crate::wrga::FreezeTarget::Binding {
                                                    name: resolve(sym),
                                                    stmt: inner_id,
                                                })
                                            }
                                            _ => None,
                                        }
                                    }
                                    _ => None,
                                };
                                if cfg.target.is_none() {
                                    self.diagnostics.push(
                                        Diagnostic::error(
                                            "@freeze on a let-binding must bind a single name"
                                                .to_string(),
                                        )
                                        .with_label(deco.span, "cannot tell which model this freezes"),
                                    );
                                }
                                self.freeze_configs.push(cfg);
                            }
                        }
                        #[cfg(feature = "experimental-wrga")]
                        if dname == "adapter" {
                            if !is_model_target(self.arena, &inner_kind) {
                                self.diagnostics.push(
                                    Diagnostic::error("@adapter can only be applied to a model (or a let-binding whose RHS is a model)")
                                        .with_label(deco.span, "invalid @adapter target"),
                                );
                            } else {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner.resolve(s.0).unwrap_or("").to_string()
                                };
                                if let Some(cfg) = crate::wrga::validate_adapter_decorator(
                                    self.arena,
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                ) {
                                    self.adapter_configs.push(cfg);
                                }
                            }
                        }

                        if dname == "vmap" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner
                                    .resolve(s.0)
                                    .unwrap_or("")
                                    .to_string()
                            };
                            crate::vmap::validate_vmap_decorator(
                                self.arena,
                                deco,
                                &resolve,
                                &mut self.diagnostics,
                            );
                        }

                        if dname == "deterministic"
                            && let StmtKind::FnDef(fn_def) = inner_kind
                        {
                            let fn_name = self.interner.resolve(fn_def.name.0).unwrap_or("?").to_string();
                            self.effect_checker.mark_deterministic(&fn_name);
                        }

                        if dname == "pure"
                            && let StmtKind::FnDef(fn_def) = inner_kind
                        {
                            let fn_name = self.interner.resolve(fn_def.name.0).unwrap_or("?").to_string();
                            self.effect_checker.mark_pure(&fn_name);
                        }

                        if dname == "checkpoint"
                            && matches!(inner_kind, StmtKind::ModelDef(_))
                        {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "@checkpoint is not supported on a model: it applies to a top-level function. For block checkpointing of a train block use --checkpoint-blocks and the other --checkpoint-* flags".to_string(),
                                )
                                .with_label(deco.span, "unsupported @checkpoint target"),
                            );
                        }
                        if dname == "checkpoint"
                            && let StmtKind::FnDef(fn_def) = inner_kind
                        {
                            let fn_name = self.interner.resolve(fn_def.name.0).unwrap_or("?").to_string();

                            let mut explicit_policy: Option<&str> = None;
                            let mut policy_arg_span: Option<nsl_ast::Span> = None;
                            let mut had_args = false;
                            if let Some(args) = deco.args {
                                for arg in self.arena.args(args) {
                                    had_args = true;
                                    let Some(name_sym) = arg.name else {
                                        self.diagnostics.push(
                                            Diagnostic::error(
                                                "@checkpoint: positional arguments are not allowed".to_string(),
                                            )
                                            .with_label(arg.span, "expected `policy = \"...\"`")
                                        );
                                        continue;
                                    };
                                    let aname = self.interner.resolve(name_sym.0).unwrap_or("").to_string();
                                    if aname != "policy" {
                                        self.diagnostics.push(
                                            Diagnostic::error(format!(
                                                "@checkpoint: unknown argument '{aname}'"
                                            ))
                                            .with_label(arg.span, "unknown argument")
                                        );
                                        continue;
                                    }
                                    match *self.arena.expr_kind(arg.value) {
                                        ExprKind::StringLiteral(s) => {
                                            let s = self.arena.str(s);
                                            explicit_policy = Some(match s {
                                                "full" => "full",
                                                "none" => "none",
                                                "selective" => "selective",
                                                "selective_postnorm" => "selective_postnorm",
                                                "custom" => "custom",
                                                _ => "__invalid__",
                                            });
                                            if explicit_policy == Some("__invalid__") {
                                                self.diagnostics.push(
                                                    Diagnostic::error(format!(
                                                        "@checkpoint policy must be one of: \"full\", \"none\", \"selective\" (refused), \"selective_postnorm\" (refused), \"custom\" (refused); got \"{s}\""
                                                    ))
                                                    .with_label(arg.span, "invalid policy value")
                                                );
                                            }
                                            policy_arg_span = Some(arg.span);
                                        }
                                        _ => {
                                            self.diagnostics.push(
                                                Diagnostic::error(
                                                    "@checkpoint policy must be a string literal".to_string(),
                                                )
                                                .with_label(arg.span, "expected string literal")
                                            );
                                        }
                                    }
                                }
                            }

                            match explicit_policy {
                                Some("full") => {
                                    self.effect_checker.mark_checkpointed(&fn_name);
                                    self.effect_checker.mark_checkpointed_with_policy(
                                        &fn_name,
                                        crate::effects::CheckpointPolicy::Full,
                                    );
                                }
                                Some("none") => {
                                    self.effect_checker.mark_checkpointed(&fn_name);
                                }
                                Some("selective") => {
                                    self.diagnostics.push(
                                        Diagnostic::error(
                                            "@checkpoint(policy=\"selective\") is not supported: the selective recompute policy applies to a whole train block and cannot be chosen per function. Pass --checkpoint-blocks --checkpoint-selective instead".to_string(),
                                        )
                                        .with_label(policy_arg_span.unwrap_or(deco.span), "unsupported policy")
                                    );
                                }
                                Some("selective_postnorm") => {
                                    self.diagnostics.push(
                                        Diagnostic::error(
                                            "@checkpoint(policy=\"selective_postnorm\") reserved for §5.3-v2/v3; not implemented in v1".to_string(),
                                        )
                                        .with_label(policy_arg_span.unwrap_or(deco.span), "reserved policy")
                                    );
                                }
                                Some("custom") => {
                                    self.diagnostics.push(
                                        Diagnostic::error(
                                            "@checkpoint(policy=\"custom\") reserved for §5.3-v2/v3; not implemented in v1".to_string(),
                                        )
                                        .with_label(policy_arg_span.unwrap_or(deco.span), "reserved policy")
                                    );
                                }
                                Some("__invalid__") => {}
                                Some(_) => unreachable!(),
                                None => {
                                    if !had_args {
                                        let file_id = deco.span.file_id;
                                        if self.effect_checker.emitted_checkpoint_deprecation.insert(file_id) {
                                            self.diagnostics.push(
                                                Diagnostic::warning(
                                                    "@checkpoint without policy= is deprecated; specify policy=\"full\" (shipped) or policy=\"none\" (no-op). Hard refusal in cycle 11.".to_string(),
                                                )
                                                .with_label(deco.span, "bare @checkpoint")
                                            );
                                        }
                                        self.effect_checker.mark_checkpointed(&fn_name);
                                    } else {
                                        self.effect_checker.mark_checkpointed(&fn_name);
                                    }
                                }
                            }
                        }

                        if dname == "flash_attention" {
                            match inner_kind {
                                StmtKind::FnDef(_) => {
                                    if let Some(args) = deco.args {
                                        for arg in self.arena.args(args) {
                                            if let Some(name_sym) = arg.name {
                                                let aname = self.interner.resolve(name_sym.0).unwrap_or("").to_string();
                                                if aname == "causal" {
                                                    if !matches!(*self.arena.expr_kind(arg.value), ExprKind::BoolLiteral(_)) {
                                                        self.diagnostics.push(
                                                            Diagnostic::error("@flash_attention 'causal' argument must be a bool literal")
                                                                .with_label(arg.span, "expected bool")
                                                        );
                                                    }
                                                } else {
                                                    self.diagnostics.push(
                                                        Diagnostic::error(format!("@flash_attention unknown argument '{}'", aname))
                                                            .with_label(arg.span, "unknown argument")
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                _ => {
                                    self.diagnostics.push(
                                        Diagnostic::error("@flash_attention can only be applied to fn declarations")
                                            .with_label(deco.span, "invalid @flash_attention target")
                                    );
                                }
                            }
                        }

                        let has_flash_deco = decos_raw.iter().any(|d| {
                            let syms = self.arena.symbols(d.name);
                            syms.len() == 1 && self.interner.resolve(syms[0].0).unwrap_or("") == "flash_attention"
                        });

                        if dname == "gqa" {
                            if !has_flash_deco {
                                self.diagnostics.push(
                                    Diagnostic::error("@gqa requires @flash_attention on the same function")
                                        .with_label(deco.span, "missing @flash_attention")
                                );
                            }
                            if let Some(args) = deco.args {
                                let mut found_groups = false;
                                for arg in self.arena.args(args) {
                                    if let Some(name_sym) = arg.name {
                                        let aname = self.interner.resolve(name_sym.0).unwrap_or("").to_string();
                                        if aname == "groups" {
                                            found_groups = true;
                                            if let ExprKind::IntLiteral(n) = *self.arena.expr_kind(arg.value) {
                                                if n <= 0 {
                                                    self.diagnostics.push(
                                                        Diagnostic::error("@gqa 'groups' must be a positive integer")
                                                            .with_label(arg.span, "must be > 0")
                                                    );
                                                }
                                            } else {
                                                self.diagnostics.push(
                                                    Diagnostic::error("@gqa 'groups' argument must be an integer literal")
                                                        .with_label(arg.span, "expected integer")
                                                );
                                            }
                                        } else {
                                            self.diagnostics.push(
                                                Diagnostic::error(format!("@gqa unknown argument '{}'", aname))
                                                    .with_label(arg.span, "unknown argument")
                                            );
                                        }
                                    }
                                }
                                if !found_groups {
                                    self.diagnostics.push(
                                        Diagnostic::error("@gqa requires 'groups' argument")
                                            .with_label(deco.span, "missing 'groups'")
                                    );
                                }
                            } else {
                                self.diagnostics.push(
                                    Diagnostic::error("@gqa requires 'groups' argument")
                                        .with_label(deco.span, "missing 'groups'")
                                );
                            }
                        }

                        if dname == "attention_sink" {
                            if !has_flash_deco {
                                self.diagnostics.push(
                                    Diagnostic::error("@attention_sink requires @flash_attention on the same function")
                                        .with_label(deco.span, "missing @flash_attention")
                                );
                            }
                            if let Some(args) = deco.args {
                                for arg in self.arena.args(args) {
                                    if let Some(name_sym) = arg.name {
                                        let aname = self.interner.resolve(name_sym.0).unwrap_or("").to_string();
                                        if aname == "tokens" {
                                            if let ExprKind::IntLiteral(n) = *self.arena.expr_kind(arg.value) {
                                                if n <= 0 {
                                                    self.diagnostics.push(
                                                        Diagnostic::error("@attention_sink 'tokens' must be a positive integer")
                                                            .with_label(arg.span, "must be > 0")
                                                    );
                                                }
                                            } else {
                                                self.diagnostics.push(
                                                    Diagnostic::error("@attention_sink 'tokens' argument must be an integer literal")
                                                        .with_label(arg.span, "expected integer")
                                                );
                                            }
                                        } else {
                                            self.diagnostics.push(
                                                Diagnostic::error(format!("@attention_sink unknown argument '{}' at function scope (only 'tokens' is recognised here)", aname))
                                                    .with_label(arg.span, "unknown argument")
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        if dname == "autotune" {
                            match inner_kind {
                                StmtKind::KernelDef(_) => {
                                    if let Some(args) = deco.args {
                                        for arg in self.arena.args(args) {
                                            if let Some(name_sym) = arg.name {
                                                let _aname = self.interner.resolve(name_sym.0).unwrap_or("").to_string();
                                                match *self.arena.expr_kind(arg.value) {
                                                    ExprKind::ListLiteral(items) => {
                                                        let items = self.arena.exprs(items);
                                                        if items.is_empty() {
                                                            self.diagnostics.push(
                                                                Diagnostic::error("@autotune parameter value list must not be empty")
                                                                    .with_label(self.arena.expr_span(arg.value), "expected at least one candidate value")
                                                            );
                                                        }
                                                        for &item in items {
                                                            if !matches!(*self.arena.expr_kind(item), ExprKind::IntLiteral(_)) {
                                                                self.diagnostics.push(
                                                                    Diagnostic::error("@autotune parameter values must be integer literals")
                                                                        .with_label(self.arena.expr_span(item), "expected integer")
                                                                );
                                                            }
                                                        }
                                                    }
                                                    _ => {
                                                        self.diagnostics.push(
                                                            Diagnostic::error("@autotune parameters must be lists of integers (e.g., [64, 128, 256])")
                                                                .with_label(arg.span, "expected list")
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        self.diagnostics.push(
                                            Diagnostic::error("@autotune requires at least one tuning parameter")
                                                .with_label(deco.span, "missing parameters")
                                        );
                                    }
                                }
                                StmtKind::FnDef(_) => {
                                    if !has_flash_deco {
                                        self.diagnostics.push(
                                            Diagnostic::error("@autotune on fn requires @flash_attention")
                                                .with_label(deco.span, "requires @flash_attention")
                                        );
                                    } else if let Some(args) = deco.args {
                                        for arg in self.arena.args(args) {
                                            if let Some(name_sym) = arg.name {
                                                let _aname = self.interner.resolve(name_sym.0).unwrap_or("").to_string();
                                                match *self.arena.expr_kind(arg.value) {
                                                    ExprKind::ListLiteral(items) => {
                                                        let items = self.arena.exprs(items);
                                                        if items.is_empty() {
                                                            self.diagnostics.push(
                                                                Diagnostic::error("@autotune parameter value list must not be empty")
                                                                    .with_label(self.arena.expr_span(arg.value), "expected at least one candidate value")
                                                            );
                                                        }
                                                        for &item in items {
                                                            if !matches!(*self.arena.expr_kind(item), ExprKind::IntLiteral(_)) {
                                                                self.diagnostics.push(
                                                                    Diagnostic::error("@autotune parameter values must be integer literals")
                                                                        .with_label(self.arena.expr_span(item), "expected integer")
                                                                );
                                                            }
                                                        }
                                                    }
                                                    _ => {
                                                        self.diagnostics.push(
                                                            Diagnostic::error("@autotune parameters must be lists of integers (e.g., [64, 128, 256])")
                                                                .with_label(arg.span, "expected list")
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        self.diagnostics.push(
                                            Diagnostic::error("@autotune requires at least one tuning parameter")
                                                .with_label(deco.span, "missing parameters")
                                        );
                                    }
                                }
                                _ => {
                                    self.diagnostics.push(
                                        Diagnostic::error("@autotune can only be applied to kernel blocks or @flash_attention functions")
                                            .with_label(deco.span, "invalid @autotune target")
                                    );
                                }
                            }
                        }
                    }
                }
                self.check_stmt(inner_stmt);
            }
            StmtKind::TrainBlock(train) => {
                let outside = self.train_block.replace(self.current_scope);
                self.check_train_block(&train);
                self.train_block = outside;
            }
            StmtKind::DistillBlock(distill) => {
                let outside = self.train_block.replace(self.current_scope);
                self.check_distill_block(&distill);
                self.train_block = outside;
            }
            StmtKind::GradBlock(grad) => {
                let target_ty = self.check_expr(grad.targets);
                self.check_grad_target(grad.targets, &target_ty);
                let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                let prev = self.current_scope;
                self.current_scope = scope;
                self.tape_scopes.push((scope, "grad block"));
                let body_stmts = self.arena.stmts(grad.body.stmts).to_vec();
                for &s in &body_stmts {
                    self.check_stmt(s);
                }
                match body_stmts.last().map(|&s| (s, self.arena.stmt_kind(s).clone())) {
                    Some((_, StmtKind::Expr(_))) => {}
                    Some((last_s, StmtKind::VarDecl { pattern, .. })) => {
                        let last_span = self.arena.stmt_span(last_s);
                        let vname = match *self.arena.pattern_kind(pattern) {
                            PatternKind::Ident(sym) => {
                                self.interner.resolve(sym.0).unwrap_or("loss").to_string()
                            }
                            _ => "loss".to_string(),
                        };
                        self.diagnostics.push(
                            Diagnostic::error("grad block must end with an expression (the scalar loss)")
                                .with_code("E0211")
                                .with_rule("grad.missing_trailing_expr")
                                .with_label(
                                    last_span,
                                    "ends with a `let` binding instead of the scalar loss expression",
                                )
                                .with_suggestion(nsl_errors::Suggestion::new(
                                    last_span,
                                    format!("remove `let {vname} = ` or add `{vname}` on the next line"),
                                    "end the `grad` block with a bare scalar tensor expression",
                                )),
                        );
                    }
                    Some((last_s, StmtKind::Return(_))) => {
                        let last_span = self.arena.stmt_span(last_s);
                        self.diagnostics.push(
                            Diagnostic::error("grad block must end with an expression (the scalar loss)")
                                .with_code("E0211")
                                .with_rule("grad.missing_trailing_expr")
                                .with_label(
                                    last_span,
                                    "ends with `return` instead of a bare loss expression",
                                )
                                .with_suggestion(nsl_errors::Suggestion::new(
                                    last_span,
                                    "drop `return `",
                                    "end the `grad` block with a bare scalar tensor expression",
                                )),
                        );
                    }
                    _ => {
                        self.diagnostics.push(
                            Diagnostic::error("grad block must end with an expression (the scalar loss)")
                                .with_code("E0211")
                                .with_rule("grad.missing_trailing_expr")
                                .with_label(grad.span, "expected trailing scalar tensor loss expression"),
                        );
                    }
                }
                self.current_scope = prev;

                if let Some(pattern) = grad.outputs {
                    let unknown_tensor = Type::Tensor {
                        shape: crate::types::Shape::unknown(),
                        dtype: crate::types::DType::Unknown,
                        device: crate::types::Device::Unknown,
                    };
                    match *self.arena.pattern_kind(pattern) {
                        PatternKind::Tuple(pats) => {
                            for &p in self.arena.patterns(pats) {
                                if let PatternKind::Ident(sym) = *self.arena.pattern_kind(p) {
                                    self.declare_symbol(sym, unknown_tensor.clone(), self.arena.pattern_span(p), false, true);
                                }
                            }
                        }
                        PatternKind::Ident(sym) => {
                            self.declare_symbol(sym, unknown_tensor, self.arena.pattern_span(pattern), false, true);
                        }
                        _ => {}
                    }
                }
            }
            StmtKind::QuantBlock(quant) => {
                let source_ty = if let Some((_sid, info)) =
                    self.scopes.lookup(self.current_scope, quant.source)
                {
                    info.ty.clone()
                } else {
                    let source_name = self.interner.resolve(quant.source.0).unwrap_or("<unknown>").to_string();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "quant source '{source_name}' is not defined"
                        ))
                        .with_label(quant.span, "undefined source"),
                    );
                    Type::Error
                };

                let model_fields = match &source_ty {
                    Type::Model { fields, .. } => fields.clone(),
                    Type::Error | Type::Unknown => Vec::new(),
                    _ => {
                        let source_name = self.interner.resolve(quant.source.0).unwrap_or("<unknown>").to_string();
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "quant source '{source_name}' is not a model type"
                            ))
                            .with_label(quant.span, "expected model type"),
                        );
                        Vec::new()
                    }
                };

                let excluded_fields: Vec<String> = if !quant.exclude.is_empty() {
                    let field_names: Vec<String> = model_fields
                        .iter()
                        .map(|(sym, _)| {
                            self.interner.resolve(sym.0).unwrap_or("").to_string()
                        })
                        .collect();
                    let excl = self.arena.strs(quant.exclude);
                    field_names
                        .iter()
                        .filter(|name| {
                            excl.iter().any(|&p| glob_match(self.arena.str(p), name))
                        })
                        .cloned()
                        .collect()
                } else {
                    Vec::new()
                };

                crate::quant_requests::check_quant_block_requests(&quant, &mut self.diagnostics);

                let quantized_fields: Vec<(nsl_ast::Symbol, Type)> = model_fields
                    .iter()
                    .map(|(sym, ty)| {
                        let field_name = self.interner.resolve(sym.0).unwrap_or("").to_string();
                        let is_excluded = excluded_fields.contains(&field_name);
                        if !is_excluded && ty.is_tensor() {
                            (*sym, Type::QuantizedTensor)
                        } else {
                            (*sym, ty.clone())
                        }
                    })
                    .collect();

                let model_methods = match &source_ty {
                    Type::Model { methods, .. } => methods.clone(),
                    _ => Vec::new(),
                };

                let quant_model_ty = Type::Model {
                    name: quant.name,
                    fields: quantized_fields,
                    methods: model_methods,
                };
                self.declare_symbol(quant.name, quant_model_ty, quant.span, true, false);
            }
            StmtKind::KernelDef(kernel) => {
                self.declare_symbol(kernel.name, Type::Unknown, kernel.span, true, false);
                let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Function);
                let prev_scope = self.current_scope;
                self.current_scope = scope;
                for param in self.arena.params(kernel.params) {
                    self.declare_symbol(param.name, Type::Unknown, param.span, false, true);
                }
                for &s in self.arena.stmts(kernel.body.stmts) {
                    self.check_stmt(s);
                }
                self.current_scope = prev_scope;
            }
            StmtKind::DatasetDef(ds) => {
                self.check_dataset_def(&ds);
            }
            StmtKind::DatatypeDef(def) => {
                if def.bits.is_none() {
                    self.diagnostics.push(
                        Diagnostic::error("datatype block must declare 'bits'")
                            .with_label(def.span, "missing 'bits' declaration"),
                    );
                }

                let methods = self.arena.datatype_methods(def.methods);
                let has_pack = methods.iter().any(|m| m.kind == DatatypeMethodKind::Pack);
                let has_unpack = methods.iter().any(|m| m.kind == DatatypeMethodKind::Unpack);
                if !has_pack {
                    self.diagnostics.push(
                        Diagnostic::error("datatype block must define @pack method")
                            .with_label(def.span, "missing @pack"),
                    );
                }
                if !has_unpack {
                    self.diagnostics.push(
                        Diagnostic::error("datatype block must define @unpack method")
                            .with_label(def.span, "missing @unpack"),
                    );
                }

                if let Some(bs) = def.block_size
                    && bs == 0
                {
                    self.diagnostics.push(
                        Diagnostic::error("block_size must be > 0")
                            .with_label(def.span, "zero block_size"),
                    );
                }
            }
            StmtKind::Fail(error) => {
                let err_ty = self.check_expr(error);
                if let Some(allowed) = &self.current_fails {
                    let err_sym = match &err_ty {
                        Type::Struct { name, .. } | Type::Enum { name, .. } => Some(*name),
                        _ => None,
                    };
                    if let Some(sym) = err_sym
                        && !allowed.contains(&sym)
                    {
                        let ename = self.resolve_name(sym);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "`fail` raises `{ename}`, which is not declared in `fails {{ ... }}`"
                            ))
                            .with_code("E0413")
                            .with_rule("fails.undeclared_error_type")
                            .with_label(stmt_span, format!("add `{ename}` to `fails {{ ... }}`"))
                            .with_suggestion(nsl_errors::Suggestion::new(stmt_span, format!("fails {{ ..., {ename} }}"), "declare error type in `fails`")),
                        );
                    }
                } else if self.scopes.enclosing_function(self.current_scope).is_some() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "`fail` used in a function without a `fails { ... }` clause",
                        )
                        .with_code("E0411")
                        .with_rule("fails.fail_without_clause")
                        .with_label(stmt_span, "function does not declare `fails { ... }`")
                        .with_suggestion(nsl_errors::Suggestion::new(stmt_span, "fails { RuntimeError }", "add `fails { Error }` after return type")),
                    );
                }
            }
            StmtKind::Provide { providers, body } => {
                let mut added = crate::effects::EffectSet::PURE;
                let prov_slice: Vec<Provider> = self.arena.providers(providers).to_vec();
                for prov in prov_slice {
                    let eff_name = self.resolve_name(prov.name);
                    if let Some(eff) = crate::effects::EffectSet::parse(&eff_name) {
                        added |= eff;
                    } else {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "unknown effect `{eff_name}` in `provide`; expected Io, Fs, Random, Mutation, Gpu, Grad, or Comm"
                            ))
                            .with_code("E0402")
                            .with_rule("effects.unknown_effect")
                            .with_label(prov.span, "unknown capability"),
                        );
                    }
                    for arg in self.arena.args(prov.args) {
                        self.check_expr(arg.value);
                    }
                }
                let prev_provides = self.active_provides;
                self.active_provides |= added;
                self.check_block(&body, ScopeKind::Block);
                self.active_provides = prev_provides;
            }
            StmtKind::WithGrad { enabled, body } => {
                if enabled {
                    let masked_grad = crate::effects::EffectSet::GRAD.without(self.active_provides);
                    self.current_local_effects |= masked_grad;
                    let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                    let prev = self.current_scope;
                    self.current_scope = scope;
                    self.tape_scopes.push((scope, "with grad block"));
                    for &s in self.arena.stmts(body.stmts) {
                        self.check_stmt(s);
                    }
                    self.current_scope = prev;
                } else {
                    self.check_block(&body, ScopeKind::Block);
                }
            }
            StmtKind::ServeBlock(serve) => self.check_serve_block(&serve),
        }
    }
}

#[cfg(feature = "experimental-wrga")]
fn is_model_target(arena: &AstArena, kind: &StmtKind) -> bool {
    match kind {
        StmtKind::ModelDef(_) => true,
        StmtKind::VarDecl { value: Some(expr), .. } => {
            matches!(
                *arena.expr_kind(*expr),
                ExprKind::Call { .. }
                    | ExprKind::Ident(_)
                    | ExprKind::MemberAccess { .. }
            )
        }
        _ => false,
    }
}

/// Whether a value of type `ty` can be a tensor. An undetermined type is left
/// to the runtime, which refuses a handle that is no tensor.
fn may_be_tensor(ty: &Type) -> bool {
    match ty {
        Type::Tensor { .. }
        | Type::QuantizedTensor
        | Type::Unknown
        | Type::Error => true,
        Type::Borrow(inner) | Type::Optional(inner) => may_be_tensor(inner),
        _ => false,
    }
}
