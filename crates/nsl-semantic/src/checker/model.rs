use super::*;

impl<'a> TypeChecker<'a> {
    pub(crate) fn check_model_def(&mut self, model_def: &ModelDef) {
        // Push model scope
        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Model);
        let prev = self.current_scope;
        self.current_scope = scope;

        // Declare constructor params
        for param in self.arena.params(model_def.params) {
            let param_ty = param
                .type_ann
                .map(|t| self.resolve_type(t))
                .unwrap_or(Type::Unknown);
            self.declare_symbol(param.name, param_ty, param.span, false, true);
        }

        // Two-pass approach: first collect ALL fields and method signatures,
        // then check method bodies with a complete `self` type.
        let mut fields: Vec<(Symbol, Type)> = Vec::new();
        let mut methods: Vec<(Symbol, Type)> = Vec::new();

        // Pass 1: Collect fields and method signatures
        for member in self.arena.model_members(model_def.members) {
            match *member {
                ModelMember::LayerDecl {
                    modifier,
                    name,
                    type_ann,
                    init,
                    decorators,
                    span,
                } => {
                    let ty = self.resolve_field_type(type_ann);
                    let fname = self.resolve_name(name);
                    match modifier {
                        FieldModifier::Param => {
                            let valid = ty.is_tensor()
                                || matches!(
                                    ty,
                                    Type::FixedTensorArray { .. }
                                        | Type::Model { .. }
                                        | Type::FixedModelArray { .. }
                                )
                                || ty.is_indeterminate();
                            if !valid {
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "`param` field `{fname}` must have a tensor or model type, got {}",
                                        display_type(&ty)
                                    ))
                                    .with_code("E0203")
                                    .with_rule("model.invalid_param_field")
                                    .with_label(span, "expected tensor or submodule field")
                                    .with_suggestion(nsl_errors::Suggestion::new(
                                        span,
                                        format!("{fname}: {}", display_type(&ty)),
                                        "remove `param` for non-trainable scalar/config fields",
                                    )),
                                );
                            }
                        }
                        FieldModifier::Buffer => {
                            let valid = ty.is_tensor()
                                || matches!(ty, Type::FixedTensorArray { .. })
                                || ty.is_indeterminate();
                            if !valid {
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "`buffer` field `{fname}` must have a tensor type, got {}",
                                        display_type(&ty)
                                    ))
                                    .with_code("E0206")
                                    .with_rule("model.invalid_buffer_field")
                                    .with_label(span, "expected tensor buffer field")
                                    .with_suggestion(nsl_errors::Suggestion::new(
                                        span,
                                        format!("{fname}: {}", display_type(&ty)),
                                        "remove `buffer` for non-tensor fields",
                                    )),
                                );
                            }
                        }
                        FieldModifier::Plain => {
                            if ty.is_tensor() || matches!(ty, Type::FixedTensorArray { .. }) {
                                self.diagnostics.push(
                                    Diagnostic::warning(format!(
                                        "model tensor field `{fname}` should declare `param` or `buffer`"
                                    ))
                                    .with_code("W0204")
                                    .with_rule("model.missing_field_modifier")
                                    .with_label(span, "add `param` or `buffer` modifier")
                                    .with_suggestion(nsl_errors::Suggestion::new(
                                        span,
                                        format!("param {fname}: {}", display_type(&ty)),
                                        "mark trainable parameters with `param` or non-trainable state with `buffer`",
                                    )),
                                );
                            }
                        }
                    }
                    self.declare_symbol(name, ty.clone(), span, false, false);
                    fields.push((name, ty.clone()));
                    if let Some(init_expr) = init {
                        let init_ty = self.check_expr(init_expr);
                        let init_ty = self.creation_dtype_from_annotation(init_expr, init_ty, Some(&ty));
                        self.check_field_init_dtype(name, &ty, &init_ty, self.arena.expr_span(init_expr));
                        match &ty {
                            Type::FixedModelArray { element_model, size } => {
                                self.check_model_array_init(*element_model, *size, init_expr);
                            }
                            Type::FixedTensorArray { size, .. } => {
                                self.check_tensor_array_init(name, *size, init_expr);
                            }
                            _ => {}
                        }
                    }
                    for deco in self.arena.decorators(decorators) {
                        let dsyms = self.arena.symbols(deco.name);
                        if dsyms.len() == 1 {
                            let dname = self
                                .interner
                                .resolve(dsyms[0].0)
                                .unwrap_or("")
                                .to_string();
                            #[cfg(feature = "experimental-cpdt")]
                            if dname == "moe" {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner
                                        .resolve(s.0)
                                        .unwrap_or("")
                                        .to_string()
                                };
                                crate::moe::validate_moe_decorator(
                                    self.arena,
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                            #[cfg(feature = "experimental-cfie")]
                            if dname == "speculative" {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner
                                        .resolve(s.0)
                                        .unwrap_or("")
                                        .to_string()
                                };
                                crate::speculative::validate_speculative_decorator(
                                    self.arena,
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                            #[cfg(feature = "experimental-cpdt")]
                            if dname == "context_parallel" {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner
                                        .resolve(s.0)
                                        .unwrap_or("")
                                        .to_string()
                                };
                                crate::context_parallel::validate_context_parallel_decorator(
                                    self.arena,
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                            if dname == "fp8_compute" {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner
                                        .resolve(s.0)
                                        .unwrap_or("")
                                        .to_string()
                                };
                                crate::fp8::validate_fp8_compute_decorator(
                                    self.arena,
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                            #[cfg(feature = "experimental-cpdt")]
                            if dname == "pipeline" {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner
                                        .resolve(s.0)
                                        .unwrap_or("")
                                        .to_string()
                                };
                                crate::pipeline::validate_pipeline_decorator(
                                    self.arena,
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                        }
                    }
                }
                ModelMember::Method(fn_def, decos) => {
                    if self.resolve_name(fn_def.name) == "__init__" {
                        let model = self.resolve_name(model_def.name);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "`fn __init__` is not a constructor in NSL: a model is built from \
                                 its parameter list and field initialisers, as in `model {model}(k: \
                                 float):` with `w: Tensor = full([2, 2], k)`"
                            ))
                            .with_label(fn_def.span, "not a constructor"),
                        );
                    }
                    if let Some(param) = self
                        .arena
                        .params(fn_def.params)
                        .iter()
                        .skip(1)
                        .find(|p| self.resolve_name(p.name) == "self")
                    {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "`self` is the model the method is called on: declare it first, \
                                 or leave it out",
                            )
                            .with_label(param.span, "not the first parameter"),
                        );
                    }
                    let method_ty = self.build_fn_type(&fn_def);
                    methods.push((fn_def.name, method_ty));

                    for deco in self.arena.decorators(decos) {
                        let dsyms = self.arena.symbols(deco.name);
                        if dsyms.len() != 1 {
                            continue;
                        }
                        let dname = self
                            .interner
                            .resolve(dsyms[0].0)
                            .unwrap_or("")
                            .to_string();
                        if dname == "checkpoint" {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "@checkpoint is not supported on a model method: it applies to a top-level function. For block checkpointing of a train block use --checkpoint-blocks and the other --checkpoint-* flags".to_string(),
                                )
                                .with_label(deco.span, "unsupported @checkpoint target"),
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
                    }
                }
            }
        }

        // Build complete self type with all fields and methods
        let complete_self_type = Type::Model {
            name: model_def.name,
            fields: fields.clone(),
            methods: methods.clone(),
        };

        // Pass 2: Check method bodies with complete self type.
        let mut method_types = methods.iter().map(|(_, ty)| ty.clone());
        for member in self.arena.model_members(model_def.members) {
            if let ModelMember::Method(fn_def, _decos) = *member {
                let method_ty = method_types.next().unwrap_or(Type::Unknown);

                let method_scope =
                    self.scopes.push_scope(self.current_scope, ScopeKind::Method);
                let prev_method = self.current_scope;
                let prev_return = self.current_return_type.take();
                self.current_scope = method_scope;

                let self_sym = Symbol(self.interner.get_or_intern_static("self"));
                self.declare_symbol(self_sym, complete_self_type.clone(), fn_def.span, false, true);

                if let Type::Function { ret, .. } = &method_ty {
                    self.current_return_type = Some(*ret.clone());
                }

                self.declare_params_from_signature(&fn_def, &method_ty);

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

                let method_full_name = format!(
                    "{}.{}",
                    self.resolve_name(model_def.name),
                    self.resolve_name(fn_def.name)
                );
                if let Some(ns) = fn_def.needs_span {
                    let needs = self.resolve_effect_list(fn_def.needs);
                    self.effect_checker.declare_needs(&method_full_name, needs, ns);
                }
                if fn_def.fails_span.is_some() {
                    let fails_syms = self.resolve_fails_list(fn_def.fails);
                    self.current_fails = Some(fails_syms);
                }

                for &s in self.arena.stmts(fn_def.body.stmts) {
                    self.check_stmt(s);
                }
                if let Type::Function { ret, .. } = &method_ty {
                    self.check_missing_return("method", &method_full_name, &fn_def, ret);
                }

                let masked_callees = std::mem::replace(&mut self.fn_callees_masked, prev_masked);
                let _ = std::mem::replace(&mut self.current_callees, prev_callees);
                let local_effects = std::mem::replace(&mut self.current_local_effects, prev_local_eff);
                self.active_provides = prev_provides;
                self.current_fails = prev_fails;
                self.effect_checker.register_function_with_provides(
                    &method_full_name,
                    local_effects,
                    masked_callees,
                );

                self.current_scope = prev_method;
                self.current_return_type = prev_return;
            }
        }

        self.current_scope = prev;

        // Build and register the model type
        let model_ty = Type::Model {
            name: model_def.name,
            fields,
            methods,
        };
        if let Some(info) = self.scopes.lookup_mut(self.current_scope, model_def.name) {
            info.ty = model_ty;
        } else {
            self.declare_symbol(model_def.name, model_ty, model_def.span, true, false);
        }
        self.class_bindings.insert((self.current_scope, model_def.name));
    }

    fn check_tensor_array_init(&mut self, field: Symbol, size: i64, init: ExprId) {
        let name = self.resolve_name(field);
        let items: Vec<ExprId> = match *self.arena.expr_kind(init) {
            ExprKind::ListLiteral(items) => {
                let slice = self.arena.exprs(items);
                if slice.len() as i64 != size {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "field `{name}` holds {size} tensors; this list has {}",
                            slice.len()
                        ))
                        .with_label(self.arena.expr_span(init), format!("expected {size} elements")),
                    );
                    return;
                }
                slice.to_vec()
            }
            _ => vec![init],
        };
        for item in items {
            let item_ty = self
                .type_map
                .get(&self.arena.expr_id(item))
                .cloned()
                .unwrap_or(Type::Unknown);
            let unset = matches!(item_ty, Type::NoneType);
            if !(item_ty.is_tensor() || item_ty.is_indeterminate() || unset) {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "an element of field `{name}` must be a tensor, found {}",
                        display_type(&item_ty)
                    ))
                    .with_label(self.arena.expr_span(item), "not a tensor"),
                );
            }
        }
    }

    fn check_model_array_init(&mut self, element_model: Symbol, size: i64, init: ExprId) {
        let model = self.resolve_name(element_model);
        let elements: Vec<ExprId> = match *self.arena.expr_kind(init) {
            ExprKind::ListLiteral(items) => {
                let slice = self.arena.exprs(items);
                if slice.len() as i64 != size {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "a `[{model}; {size}]` field initialised with a list needs {size} \
                             elements, one per array element; this list has {}",
                            slice.len()
                        ))
                        .with_label(self.arena.expr_span(init), format!("expected {size} elements")),
                    );
                    return;
                }
                slice.to_vec()
            }
            _ => vec![init],
        };
        for element in elements {
            let element_ty = self
                .type_map
                .get(&self.arena.expr_id(element))
                .cloned()
                .unwrap_or(Type::Unknown);
            let fits = match &element_ty {
                Type::Model { name, .. } => *name == element_model,
                other => other.is_indeterminate(),
            };
            if !fits {
                let found = match &element_ty {
                    Type::Model { name, .. } => format!("a `{}`", self.resolve_name(*name)),
                    other => display_type(other),
                };
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "an element of a `[{model}; {size}]` field must be a `{model}`, found \
                         {found}; initialise the field with `{model}(...)` (one constructor call \
                         per element) or a list of {size} of them"
                    ))
                    .with_label(self.arena.expr_span(element), format!("not a `{model}`")),
                );
            }
        }
    }
}
