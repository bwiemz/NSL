use super::*;

impl<'a> TypeChecker<'a> {
    pub(crate) fn check_var_decl(
        &mut self,
        is_const: bool,
        pattern: PatternId,
        type_ann: Option<TypeExprId>,
        value: Option<ExprId>,
        _span: Span,
    ) {
        let ann_ty = type_ann.map(|t| self.resolve_type(t));
        let val_ty = value.map(|v| {
            let ty = self.check_expr_as(v, ann_ty.as_ref());
            let ty = self.creation_dtype_from_annotation(v, ty, ann_ty.as_ref());
            match &ann_ty {
                Some(ann) => self.adapt_literal(v, ty, ann),
                None => ty,
            }
        });

        let ty = match (&ann_ty, &val_ty) {
            (Some(ann), Some(val)) => {
                if !is_assignable(val, ann) {
                    let val_span = self.arena.expr_span(value.unwrap());
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "type mismatch: annotation is {}, but value has type {}",
                            display_type(ann), display_type(val)
                        ))
                        .with_label(
                            val_span,
                            format!("expected {}", display_type(ann)),
                        ),
                    );
                }
                ann.clone()
            }
            (Some(ann), None) => ann.clone(),
            (None, Some(val)) => val.clone(),
            (None, None) => Type::Unknown,
        };

        let pat_span = self.arena.pattern_span(pattern);
        let pat_kind = *self.arena.pattern_kind(pattern);
        if let PatternKind::Ident(name) = pat_kind {
            self.refuse_retyping_outer(name, &ty, pat_span);
        }
        self.declare_pattern_with_const(pattern, &ty, is_const);
        if !matches!(pat_kind, PatternKind::Ident(_)) {
            self.refuse_retyping_by_pattern(pattern);
        }
    }

    pub(crate) fn creation_dtype_from_annotation(
        &mut self,
        value: ExprId,
        val_ty: Type,
        ann_ty: Option<&Type>,
    ) -> Type {
        let Some(Type::Tensor { dtype: ann_dtype, .. }) = ann_ty else {
            return val_ty;
        };
        if !matches!(ann_dtype, DType::F32 | DType::F64) {
            return val_ty;
        }
        let ExprKind::Call { callee, .. } = *self.arena.expr_kind(value) else {
            return val_ty;
        };
        let ExprKind::Ident(sym) = *self.arena.expr_kind(callee) else {
            return val_ty;
        };
        let builtin = self
            .scopes
            .lookup(self.current_scope, sym)
            .is_none_or(|(_, info)| info.is_builtin);
        let name = self.interner.resolve(sym.0).unwrap_or("");
        let creation = matches!(
            name,
            "zeros" | "ones" | "rand" | "randn" | "empty" | "full" | "arange" | "tensor" | "eye" | "linspace"
        );
        let Type::Tensor { shape, device, .. } = &val_ty else {
            return val_ty;
        };
        if !(builtin && creation) {
            return val_ty;
        }
        let retyped = Type::Tensor {
            shape: shape.clone(),
            dtype: *ann_dtype,
            device: device.clone(),
        };
        self.type_map.insert(self.arena.expr_id(value), retyped.clone());
        retyped
    }

    /// C5: a model field whose initializer's dtype is known and differs from
    /// the field's annotation (both stored at run time) is an error -- the
    /// field would claim one dtype and hold another. The same for a known
    /// device (step 5): a creation builtin makes a host tensor, so a field
    /// annotated `cuda` would hold a cpu tensor until the model is moved. A
    /// symbolic shape built from the model's parameters is not compared here.
    pub(crate) fn check_field_init_dtype(&mut self, field: Symbol, ann: &Type, init: &Type, span: Span) {
        let (Some((_, ad, adev)), Some((_, vd, vdev))) = (ann.as_tensor_parts(), init.as_tensor_parts()) else {
            if dtype_rank(ann).0 != 0 && !is_assignable(init, ann) {
                let name = self.resolve_name(field);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "field `{name}` is {}, but its initializer is {}",
                        display_type(ann),
                        display_type(init)
                    ))
                    .with_label(span, "wrong type"),
                );
            }
            return;
        };
        if !matches!(adev, Device::Unknown) && !matches!(vdev, Device::Unknown) && adev != vdev {
            let name = self.resolve_name(field);
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "field `{name}` is annotated on {}, but its initializer makes a {} tensor",
                    display_device(&adev),
                    display_device(&vdev)
                ))
                .with_label(span, "drop the device from the annotation and move the model with `.to(...)`"),
            );
            return;
        }
        if ad == vd || !super::ops::stored_at_run_time(*ad) || !super::ops::stored_at_run_time(*vd) {
            return;
        }
        let name = self.resolve_name(field);
        self.diagnostics.push(
            Diagnostic::error(format!(
                "field `{name}` is annotated {}, but its initializer makes {}",
                display_dtype(ad),
                display_dtype(vd)
            ))
            .with_label(span, super::ops::conversion_hint(*vd, *ad)),
        );
    }

    pub(crate) fn resolve_effect_list(&mut self, effects: nsl_ast::SymbolSlice) -> crate::effects::EffectSet {
        let mut set = crate::effects::EffectSet::PURE;
        for &sym in self.arena.symbols(effects) {
            let name = self.resolve_name(sym);
            if let Some(eff) = crate::effects::EffectSet::parse(&name) {
                set |= eff;
            } else {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "unknown effect `{name}`; expected one of Io, Fs, Random, Mutation, Gpu, Grad, Comm"
                    ))
                    .with_code("E0402")
                    .with_rule("effects.unknown_effect"),
                );
            }
        }
        set
    }

    pub(crate) fn resolve_fails_list(&mut self, fails: nsl_ast::TypeExprSlice) -> Vec<Symbol> {
        let mut syms = Vec::new();
        for &tid in self.arena.types(fails) {
            let ty = self.resolve_type(tid);
            match &ty {
                Type::Struct { name, .. } | Type::Enum { name, .. } => {
                    syms.push(*name);
                }
                _ => {
                    if let TypeExprKind::Named(sym) = *self.arena.type_kind(tid) {
                        let name = self.resolve_name(sym);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "unknown error type `{name}` in `fails {{ ... }}`"
                            ))
                            .with_code("E0414")
                            .with_rule("fails.unknown_error_type")
                            .with_label(self.arena.type_span(tid), "not a declared error type"),
                        );
                        syms.push(sym);
                    }
                }
            }
        }
        syms
    }

    pub(crate) fn check_fn_def(&mut self, fn_def: &FnDef) {
        let fn_ty = self.build_fn_type(fn_def);

        // Resolves a pre-declared module function; shadows an outer name (or a
        // builtin) in a block.
        self.declare_symbol(fn_def.name, fn_ty.clone(), fn_def.span, true, false);
        self.fn_bindings.insert((self.current_scope, fn_def.name));

        // Push function scope
        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Function);
        let prev_scope = self.current_scope;
        let prev_return = self.current_return_type.take();
        self.current_scope = scope;
        self.fn_bodies.insert(scope, fn_def.name);

        // Set expected return type
        if let Type::Function { ret, .. } = &fn_ty {
            self.current_return_type = Some(*ret.clone());
        }

        // Declare params
        for param in self.arena.params(fn_def.params) {
            // `fn f(x, self)` failed Cranelift's verifier: the checker took
            // `self` for a receiver and code generation passed it.
            if self.resolve_name(param.name) == "self" {
                let name = self.resolve_name(fn_def.name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "`self` is the model a method is called on, and `{name}` is not a method: \
                         give this parameter another name"
                    ))
                    .with_label(param.span, "not in a model method"),
                );
            }
        }
        self.declare_params_from_signature(fn_def, &fn_ty);

        let fn_name = self.interner.resolve(fn_def.name.0).unwrap_or("?").to_string();

        // Check body (track callees + provide masks + fails contract)
        let prev_callees = std::mem::take(&mut self.current_callees);
        let prev_masked = std::mem::take(&mut self.fn_callees_masked);
        let prev_local_eff = std::mem::replace(
            &mut self.current_local_effects,
            crate::effects::EffectSet::PURE,
        );
        let prev_provides = std::mem::replace(
            &mut self.active_provides,
            crate::effects::EffectSet::PURE,
        );
        let prev_fails = self.current_fails.take();

        if let Some(ns) = fn_def.needs_span {
            let needs = self.resolve_effect_list(fn_def.needs);
            self.effect_checker.declare_needs(&fn_name, needs, ns);
        }
        if fn_def.fails_span.is_some() {
            let fails_syms = self.resolve_fails_list(fn_def.fails);
            self.fn_fails.insert(fn_def.name, fails_syms.clone());
            self.current_fails = Some(fails_syms);
        }

        for &s in self.arena.stmts(fn_def.body.stmts) {
            self.check_stmt(s);
        }
        let callees = std::mem::replace(&mut self.current_callees, prev_callees);
        let masked_callees = std::mem::replace(&mut self.fn_callees_masked, prev_masked);
        let local_effects = std::mem::replace(&mut self.current_local_effects, prev_local_eff);
        self.active_provides = prev_provides;
        self.current_fails = prev_fails;

        let _ = callees;
        if let Type::Function { ret, .. } = &fn_ty {
            self.check_missing_return("function", &fn_name, fn_def, ret);
        }

        // M51: Register function with effect checker for propagation/validation.
        // Do not pre-classify calls here: `EffectChecker::propagate()` resolves
        // declared user functions/methods via `fn_effects` first, falling back to
        // `classify_builtin_effects` only for builtins/unknown callees.
        self.effect_checker
            .register_function_with_provides(&fn_name, local_effects, masked_callees);

        self.current_scope = prev_scope;
        self.current_return_type = prev_return;
    }

    pub(crate) fn check_struct_def(&mut self, struct_def: &StructDef) {
        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
        let prev_scope = self.current_scope;
        self.current_scope = scope;
        let mut fields: Vec<(Symbol, Type)> = Vec::new();
        for field in self.arena.struct_fields(struct_def.fields) {
            let ty = self.resolve_type(field.type_ann);
            fields.push((field.name, ty));
            if let Some(default) = field.default {
                self.check_expr(default);
            }
        }

        self.current_scope = prev_scope;

        let struct_ty = Type::Struct {
            name: struct_def.name,
            fields,
        };
        if let Some(info) = self.scopes.lookup_mut(self.current_scope, struct_def.name) {
            info.ty = struct_ty;
        } else {
            self.declare_symbol(struct_def.name, struct_ty, struct_def.span, true, false);
        }
    }

    pub(crate) fn check_enum_def(&mut self, enum_def: &EnumDef) {
        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
        let prev_scope = self.current_scope;
        self.current_scope = scope;
        let mut variants: Vec<(Symbol, Vec<Type>)> = Vec::new();
        let mut seen_names: std::collections::HashSet<Symbol> = std::collections::HashSet::new();
        for variant in self.arena.enum_variants(enum_def.variants) {
            if !seen_names.insert(variant.name) {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "duplicate variant '{}' in enum '{}'",
                        self.resolve_name(variant.name),
                        self.resolve_name(enum_def.name),
                    ))
                    .with_label(variant.span, "duplicate variant"),
                );
            }
            let field_types: Vec<Type> = self
                .arena
                .types(variant.fields)
                .iter()
                .map(|&t| self.resolve_type(t))
                .collect();
            variants.push((variant.name, field_types.clone()));
        }

        self.current_scope = prev_scope;

        let enum_ty = Type::Enum {
            name: enum_def.name,
            variants: variants.clone(),
        };
        // Each variant is also a name: a value, or a function making one.
        for (variant, (name, fields)) in self.arena.enum_variants(enum_def.variants).iter().zip(variants) {
            let ty = if fields.is_empty() {
                enum_ty.clone()
            } else {
                Type::Function {
                    params: fields,
                    ret: Box::new(enum_ty.clone()),
                }
            };
            self.declare_symbol(name, ty, variant.span, true, false);
        }
        if let Some(info) = self.scopes.lookup_mut(self.current_scope, enum_def.name) {
            info.ty = enum_ty;
        } else {
            self.declare_symbol(enum_def.name, enum_ty, enum_def.span, true, false);
        }
    }

    pub(crate) fn check_import(&mut self, import: &ImportStmt) {
        // Handle `import nsl.math as math` — alias imports
        if let Some(alias) = import.alias {
            let ty = self.import_types.get(&alias).cloned().unwrap_or(Type::Unknown);
            self.declare_symbol(alias, ty, import.span, true, false);
            return;
        }

        match &import.items {
            ImportItems::Module => {
                // `import nsl.nn` — declare last path segment
                if let Some(last) = self.arena.symbols(import.path).last() {
                    let ty = self.import_types.get(last).cloned().unwrap_or(Type::Unknown);
                    self.declare_symbol(*last, ty, import.span, true, false);
                }
            }
            ImportItems::Named(items) => {
                for item in self.arena.import_items(*items) {
                    let local_name = item.alias.unwrap_or(item.name);
                    // Look up by original name first (import_types is keyed by export name),
                    // then fall back to alias name for compatibility.
                    let ty = self.import_types.get(&item.name)
                        .or_else(|| self.import_types.get(&local_name))
                        .cloned()
                        .unwrap_or(Type::Unknown);
                    self.declare_import(local_name, ty, item.span);
                }
            }
            ImportItems::Glob => {
                // For glob imports, all import_types have been pre-populated by the loader
                let entries: Vec<_> = self.import_types.iter()
                    .map(|(sym, ty)| (*sym, ty.clone()))
                    .collect();
                for (sym, ty) in entries {
                    self.declare_import(sym, ty, import.span);
                }
            }
        }
    }

    /// Declare a name an import brought in.
    fn declare_import(&mut self, name: Symbol, ty: Type, span: Span) {
        let is_model = matches!(ty, Type::Model { .. });
        self.declare_symbol(name, ty, span, true, false);
        self.fn_bindings.insert((self.current_scope, name));
        if is_model {
            self.imported_models.insert(name);
            self.class_bindings.insert((self.current_scope, name));
        }
    }

    pub(crate) fn check_from_import(&mut self, import: &FromImportStmt) {
        match &import.items {
            ImportItems::Module => {}
            ImportItems::Named(items) => {
                for item in self.arena.import_items(*items) {
                    let local_name = item.alias.unwrap_or(item.name);
                    let ty = self.import_types.get(&item.name)
                        .or_else(|| self.import_types.get(&local_name))
                        .cloned()
                        .unwrap_or(Type::Unknown);
                    self.declare_import(local_name, ty, item.span);
                }
            }
            ImportItems::Glob => {
                // For glob imports, all import_types have been pre-populated by the loader
                let entries: Vec<_> = self.import_types.iter()
                    .map(|(sym, ty)| (*sym, ty.clone()))
                    .collect();
                for (sym, ty) in entries {
                    self.declare_import(sym, ty, import.span);
                }
            }
        }
    }
}
