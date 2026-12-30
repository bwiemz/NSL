use super::*;

impl<'a> TypeChecker<'a> {
    pub(crate) fn check_model_def(&mut self, model_def: &ModelDef) {
        // Push model scope
        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Model);
        let prev = self.current_scope;
        self.current_scope = scope;

        // Declare constructor params
        for param in &model_def.params {
            let param_ty = param
                .type_ann
                .as_ref()
                .map(|t| self.resolve_type(t))
                .unwrap_or(Type::Unknown);
            self.declare_symbol(param.name, param_ty, param.span, false, true);
        }

        // Two-pass approach: first collect ALL fields and method signatures,
        // then check method bodies with a complete `self` type.
        let mut fields: Vec<(Symbol, Type)> = Vec::new();
        let mut methods: Vec<(Symbol, Type)> = Vec::new();

        // Pass 1: Collect fields and method signatures
        for member in &model_def.members {
            match member {
                ModelMember::LayerDecl {
                    name,
                    type_ann,
                    init,
                    decorators,
                    span,
                } => {
                    let ty = self.resolve_field_type(type_ann);
                    self.declare_symbol(*name, ty.clone(), *span, false, false);
                    fields.push((*name, ty.clone()));
                    if let Some(init_expr) = init {
                        // C5: an annotated field's creation initializer stores
                        // the annotation's f32/f64 dtype, as a `let` does (step
                        // 3); any other dtype the initializer is known to make
                        // differs from what the field claims to hold (step 5's
                        // field check, on the dtype only).
                        let init_ty = self.check_expr(init_expr);
                        let init_ty = self.creation_dtype_from_annotation(init_expr, init_ty, Some(&ty));
                        self.check_field_init_dtype(*name, &ty, &init_ty, init_expr.span);
                        match &ty {
                            Type::FixedModelArray { element_model, size } => {
                                self.check_model_array_init(*element_model, *size, init_expr);
                            }
                            Type::FixedTensorArray { size, .. } => {
                                self.check_tensor_array_init(*name, *size, init_expr);
                            }
                            _ => {}
                        }
                    }
                    for deco in decorators {
                        if deco.name.len() == 1 {
                            let dname = self
                                .interner
                                .resolve(deco.name[0].0)
                                .unwrap_or("")
                                .to_string();
                            // M32: @moe decorator validation
                            if dname == "moe" {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner
                                        .resolve(s.0)
                                        .unwrap_or("")
                                        .to_string()
                                };
                                crate::moe::validate_moe_decorator(
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                            // M33: @speculative decorator validation
                            if dname == "speculative" {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner
                                        .resolve(s.0)
                                        .unwrap_or("")
                                        .to_string()
                                };
                                crate::speculative::validate_speculative_decorator(
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                            // M34: @context_parallel decorator validation
                            if dname == "context_parallel" {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner
                                        .resolve(s.0)
                                        .unwrap_or("")
                                        .to_string()
                                };
                                crate::context_parallel::validate_context_parallel_decorator(
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                            // M35: @fp8_compute decorator validation
                            if dname == "fp8_compute" {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner
                                        .resolve(s.0)
                                        .unwrap_or("")
                                        .to_string()
                                };
                                crate::fp8::validate_fp8_compute_decorator(
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                            // M43: @pipeline decorator validation
                            if dname == "pipeline" {
                                let resolve = |s: nsl_ast::Symbol| -> String {
                                    self.interner
                                        .resolve(s.0)
                                        .unwrap_or("")
                                        .to_string()
                                };
                                crate::pipeline::validate_pipeline_decorator(
                                    deco,
                                    &resolve,
                                    &mut self.diagnostics,
                                );
                            }
                        }
                    }
                }
                ModelMember::Method(fn_def, decos) => {
                    // A model's constructor is its parameter list and its
                    // field initialisers (spec §4). `fn __init__` was
                    // compiled as an ordinary method nothing calls, and a
                    // call passing it arguments failed Cranelift's verifier
                    // on the argument count.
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
                    // Spec §4 declares methods with or without `self`.
                    // Anywhere but first it was skipped by name here and in
                    // code generation, but counted by position elsewhere.
                    if let Some(param) =
                        fn_def.params.iter().skip(1).find(|p| self.resolve_name(p.name) == "self")
                    {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "`self` is the model the method is called on: declare it first, \
                                 or leave it out",
                            )
                            .with_label(param.span, "not the first parameter"),
                        );
                    }
                    let method_ty = self.build_fn_type(fn_def);
                    methods.push((fn_def.name, method_ty));

                    for deco in decos {
                        if deco.name.len() != 1 {
                            continue;
                        }
                        let dname = self
                            .interner
                            .resolve(deco.name[0].0)
                            .unwrap_or("")
                            .to_string();
                        // `@checkpoint` is read on top-level functions
                        // only (`checker/stmt.rs`). On a method it used to
                        // be accepted with any arguments and do nothing.
                        if dname == "checkpoint" {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "@checkpoint is not supported on a model method: it applies to a top-level function. For block checkpointing of a train block use --checkpoint-blocks and the other --checkpoint-* flags".to_string(),
                                )
                                .with_label(deco.span, "unsupported @checkpoint target"),
                            );
                        }
                        // `@fp8_compute` on a method is what codegen reads
                        // (compiler/functions.rs); validate it here too.
                        if dname == "fp8_compute" {
                            let resolve = |s: nsl_ast::Symbol| -> String {
                                self.interner.resolve(s.0).unwrap_or("").to_string()
                            };
                            crate::fp8::validate_fp8_compute_decorator(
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

        // Pass 2: Check method bodies with complete self type. The method's
        // signature is the one pass 1 resolved (resolving it again
        // reported its errors again).
        let mut method_types = methods.iter().map(|(_, ty)| ty.clone());
        for member in &model_def.members {
            if let ModelMember::Method(fn_def, _decos) = member {
                // Pass 1 pushed one signature per method, in member order.
                let method_ty = method_types.next().unwrap_or(Type::Unknown);

                let method_scope =
                    self.scopes.push_scope(self.current_scope, ScopeKind::Method);
                let prev_method = self.current_scope;
                let prev_return = self.current_return_type.take();
                self.current_scope = method_scope;

                // Declare self with complete model type
                let self_sym = Symbol(self.interner.get_or_intern_static("self"));
                self.declare_symbol(self_sym, complete_self_type.clone(), fn_def.span, false, true);

                // Set return type
                if let Type::Function { ret, .. } = &method_ty {
                    self.current_return_type = Some(*ret.clone());
                }

                // Declare params (skip self)
                self.declare_params_from_signature(fn_def, &method_ty);

                // Check method body
                for s in &fn_def.body.stmts {
                    self.check_stmt(s);
                }
                if let Type::Function { ret, .. } = &method_ty {
                    let name = format!(
                        "{}.{}",
                        self.resolve_name(model_def.name),
                        self.resolve_name(fn_def.name)
                    );
                    self.check_missing_return("method", &name, fn_def, ret);
                }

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

    /// A `[Tensor; N]` field takes a list of `N` tensors, or one initializer
    /// that is run for each element.
    fn check_tensor_array_init(&mut self, field: Symbol, size: i64, init: &Expr) {
        let name = self.resolve_name(field);
        let items: Vec<&Expr> = match &init.kind {
            ExprKind::ListLiteral(items) => {
                if items.len() as i64 != size {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "field `{name}` holds {size} tensors; this list has {}",
                            items.len()
                        ))
                        .with_label(init.span, format!("expected {size} elements")),
                    );
                    return;
                }
                items.iter().collect()
            }
            _ => vec![init],
        };
        for item in items {
            let item_ty = self.type_map.get(&item.id).cloned().unwrap_or(Type::Unknown);
            let unset = matches!(item_ty, Type::NoneType);
            if !(item_ty.is_tensor() || item_ty.is_indeterminate() || unset) {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "an element of field `{name}` must be a tensor, found {}",
                        display_type(&item_ty)
                    ))
                    .with_label(item.span, "not a tensor"),
                );
            }
        }
    }

    /// The initialiser of a `[M; n]` field is either one expression the
    /// constructor evaluates once per element (`= M()`), or a list of `n`
    /// expressions, element `i` from item `i` (`= [M(1), M(2)]`). Each
    /// element must be an `M`. Codegen stores one pointer per element; a
    /// list or a value of another model stored there was read later as an
    /// `M` ("invalid tensor handle" on `block.w`).
    fn check_model_array_init(&mut self, element_model: Symbol, size: i64, init: &Expr) {
        let model = self.resolve_name(element_model);
        let elements: Vec<&Expr> = match &init.kind {
            ExprKind::ListLiteral(items) => {
                if items.len() as i64 != size {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "a `[{model}; {size}]` field initialised with a list needs {size} \
                             elements, one per array element; this list has {}",
                            items.len()
                        ))
                        .with_label(init.span, format!("expected {size} elements")),
                    );
                    return;
                }
                items.iter().collect()
            }
            _ => vec![init],
        };
        for element in elements {
            let element_ty = self.type_map.get(&element.id).cloned().unwrap_or(Type::Unknown);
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
                    .with_label(element.span, format!("not a `{model}`")),
                );
            }
        }
    }
}
