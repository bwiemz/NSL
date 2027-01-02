use super::containers::{sequence_element, tensor_with_dims};
use super::*;

/// What a call reaches, for holding its arguments to the parameters.
#[derive(Clone, Copy, PartialEq)]
enum Callee {
    Builtin,
    /// A function of the program, or a function value.
    Function,
    /// A model's method or an imported module's function.
    Member,
    /// `m(x)`, which runs `forward` without being held to its types.
    Instance,
}

/// Whether a value of type `arg` cannot be passed for a parameter of type
/// `param` at all: code generation turns an int into a float and nothing
/// back, and passes an address as it is.
fn cannot_be_passed(arg: &Type, param: &Type) -> bool {
    let (arg, param) = (arg.strip_borrow(), param.strip_borrow());
    let address = arg.is_tensor()
        || matches!(arg, Type::Str | Type::List(_) | Type::Tuple(_) | Type::Dict(..));
    (crate::checker::is_float_scalar(arg) && !crate::checker::is_float_scalar(param))
        || (dtype_rank(arg).0 == 1 && matches!(param, Type::Bool))
        // The address would be read as the number.
        || (address && is_number(param))
}

impl<'a> TypeChecker<'a> {
    pub(crate) fn check_binary_op(&mut self, left: ExprId, op: BinOp, right: ExprId, span: Span) -> Type {
        let lty = self.check_expr(left);
        let rty = self.check_expr(right);

        if lty.is_indeterminate() || rty.is_indeterminate() {
            return if matches!(lty, Type::Error) || matches!(rty, Type::Error) {
                Type::Error
            } else {
                Type::Unknown
            };
        }

        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::FloorDiv | BinOp::Mod | BinOp::Pow => {
                self.check_arithmetic(&lty, &rty, op, span)
            }
            BinOp::MatMul => self.check_matmul_op(&lty, &rty, span),
            BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq => {
                if let (Some((_, ld, _)), Some((_, rd, _))) = (lty.as_tensor_parts(), rty.as_tensor_parts())
                    && !self.check_same_dtype(op, *ld, *rd, span)
                {
                    return Type::Error;
                }
                if (lty.is_tensor() || rty.is_tensor())
                    && let Some(mask) = self.tensor_comparison(&lty, &rty, span)
                {
                    return mask;
                }
                self.check_comparable(&lty, op, &rty, span);
                Type::Bool
            }
            BinOp::And | BinOp::Or => Type::Bool,
            BinOp::In => {
                self.check_membership(&lty, &rty, span);
                Type::Bool
            }
            BinOp::Is => {
                self.diagnostics.push(
                    Diagnostic::error("NSL has no `is` operator")
                        .with_label(span, "use `==`, which compares by value"),
                );
                Type::Bool
            }
            BinOp::BitOr | BinOp::BitAnd => self.check_bitwise(&lty, &rty, op, span),
        }
    }

    /// C5 step 4: an op on two tensors whose dtypes are both known and differ
    /// is an error -- NSL converts only by an explicit `.to()`, and the
    /// runtime refuses the same op. Only dtypes the runtime stores take part:
    /// `Unknown` matches anything (the runtime refuses what the checker cannot
    /// see); custom (BYOD) dtypes are formats with kernels of their own; and `bool`, `int64`, `int16`, `uint8`, `int4` have no runtime
    /// tag -- such an annotation does not describe storage, so it cannot
    /// prove a mismatch. Returns whether the dtypes agree.
    pub(crate) fn check_same_dtype(&mut self, op: BinOp, ld: DType, rd: DType, span: Span) -> bool {
        if ld == rd || !stored_at_run_time(ld) || !stored_at_run_time(rd) {
            return true;
        }
        let (l, r) = (display_dtype(&ld), display_dtype(&rd));
        self.diagnostics.push(
            Diagnostic::error(format!(
                "`{}` on tensors of different dtypes, {l} and {r}",
                binop_symbol(op)
            ))
            .with_label(span, conversion_hint(ld, rd)),
        );
        false
    }

    /// `|` / `&` on tensors are elementwise (used for boolean masks) and
    /// must be shape/device-checked exactly like arithmetic ops; on scalars
    /// they fall back to the left operand's type as before.
    pub(crate) fn check_bitwise(&mut self, lty: &Type, rty: &Type, op: BinOp, span: Span) -> Type {
        if lty.is_tensor() && rty.is_tensor() {
            // Every tensor-family type has dense parts; the else arm is a
            // backstop for a type that one day does not.
            let (Some((ls, ld, ldev)), Some((rs, rd, rdev))) = (lty.as_tensor_parts(), rty.as_tensor_parts())
            else {
                return Type::Unknown;
            };
            if !self.check_same_dtype(op, *ld, *rd, span) {
                return Type::Error;
            }
            if ldev != rdev && !matches!(ldev, Device::Unknown) && !matches!(rdev, Device::Unknown) {
                self.diagnostics.push(
                    Diagnostic::error("cannot operate on tensors on different devices")
                        .with_label(span, format!("{} vs {}", display_device(&ldev), display_device(&rdev))),
                );
            }
            return match shapes::check_elementwise(ls, rs, span) {
                Ok(result_shape) => Type::Tensor {
                    shape: result_shape,
                    dtype: *ld,
                    device: ldev,
                },
                Err(diag) => {
                    self.diagnostics.push(diag);
                    Type::Error
                }
            };
        }
        lty.clone()
    }

    pub(crate) fn check_arithmetic(&mut self, lty: &Type, rty: &Type, op: BinOp, span: Span) -> Type {
        match (lty, rty) {
            (Type::Int, Type::Int) => {
                if matches!(op, BinOp::Div) {
                    Type::Float
                } else {
                    Type::Int
                }
            }
            (Type::Float, Type::Float)
            | (Type::Int, Type::Float)
            | (Type::Float, Type::Int) => Type::Float,
            // Tensor element-wise ops (includes Param/Buffer)
            (l, r) if l.is_tensor() && r.is_tensor() => {
                // Every tensor-family type has dense parts; the else arm is
                // a backstop for a type that one day does not.
                let (Some((ls, ld, ldev)), Some((rs, rd, rdev))) = (l.as_tensor_parts(), r.as_tensor_parts())
                else {
                    return Type::Unknown;
                };
                if !self.check_same_dtype(op, *ld, *rd, span) {
                    return Type::Error;
                }
                if ldev != rdev
                    && !matches!(ldev, Device::Unknown)
                    && !matches!(rdev, Device::Unknown)
                {
                    self.diagnostics.push(
                        Diagnostic::error("cannot operate on tensors on different devices")
                            .with_label(span, format!("{} vs {}", display_device(&ldev), display_device(&rdev))),
                    );
                }
                match shapes::check_elementwise(ls, rs, span) {
                    Ok(result_shape) => Type::Tensor {
                        shape: result_shape,
                        dtype: wider_dtype(*ld, *rd),
                        device: ldev,
                    },
                    Err(diag) => {
                        self.diagnostics.push(diag);
                        Type::Error
                    }
                }
            }
            // Scalar + tensor (includes Param/Buffer)
            (l, Type::Int | Type::Float) if l.is_tensor() => lty.clone(),
            (Type::Int | Type::Float, r) if r.is_tensor() => rty.clone(),
            // String concatenation
            (Type::Str, Type::Str) if matches!(op, BinOp::Add) => Type::Str,
            // String repeat
            (Type::Str, Type::Int) if matches!(op, BinOp::Mul) => Type::Str,
            (Type::Int, Type::Str) if matches!(op, BinOp::Mul) => Type::Str,
            // Specific numeric types (e.g. f32 + f32, int32 + int32)
            (l, r) if dtype_rank(l).0 > 0 && dtype_rank(r).0 > 0 => {
                let (lf, lr) = dtype_rank(l);
                let (rf, rr) = dtype_rank(r);
                // `/` is true division for every integer width, as for
                // `int`: `int64 / int64` stayed an integer and codegen
                // emitted `sdiv`, so `/` meant two things.
                if matches!(op, BinOp::Div) && lf == 1 && rf == 1 {
                    return Type::Float;
                }
                if lf == rf {
                    // Same family: return the wider type
                    if lr >= rr { l.clone() } else { r.clone() }
                } else {
                    // Mixed int/float: promote to float side
                    if lf == 2 { l.clone() } else { r.clone() }
                }
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "unsupported operand types for `{}`: {} and {}",
                        binop_symbol(op), display_type(lty), display_type(rty)
                    ))
                    .with_label(span, "type error"),
                );
                Type::Error
            }
        }
    }

    pub(crate) fn check_matmul_op(&mut self, lty: &Type, rty: &Type, span: Span) -> Type {
        // Normalize Param/Buffer to Tensor for type-checking
        match (lty.as_tensor_parts(), rty.as_tensor_parts()) {
            (Some((ls, ld, ldev)), Some((rs, rd, rdev))) => {
                if !self.check_same_dtype(BinOp::MatMul, *ld, *rd, span) {
                    return Type::Error;
                }
                if ldev != rdev
                    && !matches!(ldev, Device::Unknown)
                    && !matches!(rdev, Device::Unknown)
                {
                    self.diagnostics.push(
                        Diagnostic::error("matmul: device mismatch")
                            .with_label(span, format!("{} vs {}", display_device(&ldev), display_device(&rdev))),
                    );
                }
                match shapes::check_matmul(ls, rs, span) {
                    Ok(result_shape) => Type::Tensor {
                        shape: result_shape,
                        dtype: wider_dtype(*ld, *rd),
                        device: ldev,
                    },
                    Err(diag) => {
                        self.diagnostics.push(diag);
                        Type::Error
                    }
                }
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error("@ (matmul) requires tensor operands")
                        .with_label(span, "not a tensor"),
                );
                Type::Error
            }
        }
    }

    pub(crate) fn check_unary_op(&mut self, op: UnaryOp, operand: ExprId, _span: Span) -> Type {
        let ty = self.check_expr(operand);
        match op {
            UnaryOp::Neg => match &ty {
                Type::Int => Type::Int,
                Type::Float => Type::Float,
                Type::Tensor { .. } => ty,
                _ => ty,
            },
            UnaryOp::Not => Type::Bool,
        }
    }

    /// The device a `.to(...)` argument names: `cuda`, `cuda(n)` or `cpu`,
    /// unless a user binding shadows the name.
    fn device_operand(&self, arg: ExprId) -> Option<Device> {
        let (sym, called) = match *self.arena.expr_kind(arg) {
            ExprKind::Ident(sym) => (sym, false),
            ExprKind::Call { callee, .. } => match *self.arena.expr_kind(callee) {
                ExprKind::Ident(sym) => (sym, true),
                _ => return None,
            },
            _ => return None,
        };
        let builtin = self
            .scopes
            .lookup(self.current_scope, sym)
            .is_none_or(|(_, info)| info.is_builtin);
        match (self.resolve_name(sym).as_str(), called) {
            _ if !builtin => None,
            ("cuda", _) => Some(Device::Cuda(None)),
            ("cpu", false) => Some(Device::Cpu),
            _ => None,
        }
    }

    /// Refuse `x.to(device)` when the (device, dtype) table refuses x's
    /// dtype there. For a model, every tensor field, through sub-models and
    /// model arrays, is what moves.
    fn check_device_move(&mut self, object: ExprId, device: &Device, span: Span) {
        let Some(ty) = self.type_map.get(&self.arena.expr_id(object)).cloned() else { return };
        if let Some((_, dtype, _)) = ty.as_tensor_parts() {
            if let Some(msg) = device_refusal(device, *dtype) {
                self.diagnostics.push(Diagnostic::error(msg).with_label(span, "moved here"));
            }
            return;
        }
        let mut refused = Vec::new();
        self.collect_refused_fields(&ty, device, "", &mut refused, 0);
        if let Some((field, dtype)) = refused.first() {
            let more = match refused.len() {
                1 => String::new(),
                n => format!(" (and {} more)", n - 1),
            };
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "model field `{field}`{more} is {}: {}",
                    display_dtype(dtype),
                    device_refusal(device, *dtype).unwrap_or_default()
                ))
                .with_label(span, "the model is moved here"),
            );
        }
    }

    fn collect_refused_fields(
        &self,
        ty: &Type,
        device: &Device,
        prefix: &str,
        out: &mut Vec<(String, DType)>,
        depth: usize,
    ) {
        // Models nest a handful of levels; the bound only guards a cycle
        // through a malformed registry.
        if depth > 32 {
            return;
        }
        let fields = match ty {
            Type::Model { fields, .. } => fields.clone(),
            Type::FixedModelArray { element_model, .. } => match self
                .scopes
                .lookup(self.current_scope, *element_model)
                .map(|(_, info)| info.ty.clone())
            {
                Some(Type::Model { fields, .. }) => fields,
                _ => return,
            },
            _ => return,
        };
        for (name, field_ty) in &fields {
            let path = match prefix {
                "" => self.resolve_name(*name),
                p => format!("{p}.{}", self.resolve_name(*name)),
            };
            match field_ty.as_tensor_parts() {
                Some((_, dtype, _)) => {
                    if device_refusal(device, *dtype).is_some() {
                        out.push((path, *dtype));
                    }
                }
                None => self.collect_refused_fields(field_ty, device, &path, out, depth + 1),
            }
        }
    }

    /// Arguments are bound by POSITION: codegen ignores an argument's name.
    /// `f(b = 1.0, a = 10.0)` therefore ran as `f(a = 1.0, b = 10.0)`, with
    /// no diagnostic, for functions, methods and model constructors alike.
    /// Until calls bind by name, a named argument must sit in the position
    /// of the parameter it names; anything else is refused here, where the
    /// declaration's parameter names are known: a function or model declared
    /// in this module or imported into it (`from m import f`, `import m as
    /// a` then `a.f(...)`), or a method called on a value whose type is such
    /// a model. Every other call (builtins, receivers of unknown type) is
    /// left alone — its parameter names are not visible here.
    fn check_named_argument_order(&mut self, callee: ExprId, args: &[Arg]) {
        if args.iter().all(|a| a.name.is_none()) {
            return;
        }
        let callee_id = self.arena.expr_id(callee);
        let callee_kind = *self.arena.expr_kind(callee);
        if let ExprKind::Ident(sym) = callee_kind
            && self.calls_shadowing_value(sym)
            && !matches!(self.type_map.get(&callee_id), Some(Type::Function { .. }))
        {
            return;
        }
        let forward = Symbol(self.interner.get_or_intern_static("forward"));
        let mut instance = false;
        let (names, callable) = match callee_kind {
            ExprKind::Ident(sym)
                if !self.model_ctor_params.contains_key(&sym)
                    && !self.imported_models.contains(&sym)
                    && matches!(self.type_map.get(&callee_id), Some(Type::Model { .. })) =>
            {
                let Some(Type::Model { name, .. }) = self.type_map.get(&callee_id) else {
                    return;
                };
                instance = true;
                (self.method_param_names(*name, forward), sym)
            }
            ExprKind::Ident(sym) => {
                let key = (None, sym);
                let names = self
                    .call_param_names
                    .get(&key)
                    .or_else(|| self.import_param_names.direct.get(&key))
                    .cloned();
                let fields = || match self.type_map.get(&callee_id) {
                    Some(Type::Struct { fields, .. }) => {
                        Some(fields.iter().map(|(name, _)| *name).collect())
                    }
                    _ => None,
                };
                (names.or_else(fields), sym)
            }
            ExprKind::MemberAccess { object, member } => {
                match self.type_map.get(&self.arena.expr_id(object)) {
                    Some(Type::Model { name, .. }) => (self.method_param_names(*name, member), member),
                    Some(Type::Module { .. }) => {
                        let names = match *self.arena.expr_kind(object) {
                            ExprKind::Ident(alias) => self
                                .import_param_names
                                .modules
                                .get(&alias)
                                .and_then(|table| table.get(&(None, member))),
                            _ => None,
                        };
                        (names.cloned(), member)
                    }
                    _ => return,
                }
            }
            _ => return,
        };
        let Some(names) = names else {
            return;
        };
        let misplaced = |i: usize, n: Symbol| {
            names.get(i) != Some(&n) && (!instance || names.contains(&n))
        };
        let Some((index, arg)) =
            args.iter().enumerate().find(|(i, a)| a.name.is_some_and(|n| misplaced(*i, n)))
        else {
            return;
        };
        if let ExprKind::Ident(sym) = callee_kind
            && self.calls_shadowing_variable(sym)
        {
            let name = self.resolve_name(sym);
            self.diagnostics.push(
                Diagnostic::error(format!("`{name}` is a value here, whose parameters have no names"))
                    .with_label(arg.span, "pass the arguments by position"),
            );
            return;
        }
        let given = self.resolve_name(arg.name.expect("found by is_some_and"));
        let binds = match names.get(index) {
            Some(n) => format!("parameter `{}`", self.resolve_name(*n)),
            None => "no parameter".to_string(),
        };
        let callable = self.resolve_name(callable);
        self.diagnostics.push(
            Diagnostic::error(format!(
                "argument `{given}` of `{callable}` is passed in position {}, which binds {binds}",
                index + 1
            ))
            .with_label(
                arg.span,
                "arguments are bound by position, not by name: pass them in declaration order",
            ),
        );
    }

    /// The declared parameter names of `model`'s `method`. A model of this
    /// module and an imported model can share a declared name (the import
    /// carries an alias); the receiver's type does not say which one it is, so
    /// when their lists differ the call is not judged.
    fn method_param_names(&self, model: Symbol, method: Symbol) -> Option<Vec<Symbol>> {
        let key = (Some(model), method);
        let local = self.call_param_names.get(&key);
        let imported = self.import_param_names.direct.get(&key);
        match (local, imported) {
            (Some(l), Some(i)) if l != i => None,
            (Some(l), _) => Some(l.clone()),
            (None, i) => i.cloned(),
        }
    }

    /// `fused_kl_ce(..., alpha, temperature)`: where the two weights are
    /// numeric literals they have a range, whatever block the call is in.
    /// `alpha` weights the hard-label cross-entropy and `1 - alpha` the KL
    /// term, so outside [0, 1] one of them is negative; the logits are
    /// divided by `temperature`. A distill block's `loss:` section checked
    /// these only when it restated them, so `fused_kl_ce(..., 1.7, 0.0)`
    /// passed. A function of that name declared in this module is the
    /// user's own and is left alone.
    fn check_kl_ce_literals(&mut self, callee: ExprId, args: &[Arg]) {
        let ExprKind::Ident(sym) = *self.arena.expr_kind(callee) else {
            return;
        };
        if args.len() != 9
            || self.call_param_names.contains_key(&(None, sym))
            || self.resolve_name(sym) != "fused_kl_ce"
        {
            return;
        }
        fn literal(arena: &AstArena, e: ExprId) -> Option<f64> {
            match *arena.expr_kind(e) {
                ExprKind::FloatLiteral(v) => Some(v),
                ExprKind::IntLiteral(v) => Some(v as f64),
                ExprKind::Paren(inner) => literal(arena, inner),
                ExprKind::UnaryOp { op: nsl_ast::operator::UnaryOp::Neg, operand } => {
                    literal(arena, operand).map(|v| -v)
                }
                _ => None,
            }
        }
        if let Some(alpha) = literal(self.arena, args[7].value)
            && !(0.0..=1.0).contains(&alpha)
        {
            self.diagnostics.push(
                Diagnostic::error(format!("fused_kl_ce: alpha = {alpha} is outside [0, 1]"))
                    .with_label(
                        self.arena.expr_span(args[7].value),
                        "alpha weights the cross-entropy and 1 - alpha the KL term",
                    ),
            );
        }
        if let Some(temperature) = literal(self.arena, args[8].value)
            && temperature <= 0.0
        {
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "fused_kl_ce: temperature = {temperature} is not positive"
                ))
                .with_label(
                    self.arena.expr_span(args[8].value),
                    "the logits are divided by the temperature",
                ),
            );
        }
    }

    /// Check argument `i` of a call against the parameter it is passed to.
    fn check_argument(&mut self, i: usize, arg: &Arg, ty: &Type, param: &Type) {
        let ty = self.adapt_literal(arg.value, ty.clone(), param);
        if is_assignable(&ty, param) {
            return;
        }
        let label = if is_float_scalar(&ty) && dtype_rank(param).0 == 1 {
            float_where_int_hint(self.arena, arg.value)
        } else {
            "type mismatch"
        };
        self.diagnostics.push(
            Diagnostic::error(format!(
                "argument {}: expected {}, got {}",
                i + 1,
                self.describe(param),
                self.describe(&ty)
            ))
            .with_label(arg.span, label),
        );
    }

    pub(crate) fn builtin_pipe_target(&self, right: ExprId) -> Option<(ExprId, &'a [Arg])> {
        let (callee, rest): (ExprId, &'a [Arg]) = match *self.arena.expr_kind(right) {
            ExprKind::Call { callee, args } => (callee, self.arena.args(args)),
            _ => (right, &[]),
        };
        let ExprKind::Ident(sym) = *self.arena.expr_kind(callee) else { return None };
        let field = self.interner.get("self").is_some_and(|raw_self| {
            let self_sym = Symbol(raw_self);
            self.scopes.lookup(self.current_scope, self_sym).is_some_and(|(_, info)| {
                matches!(&info.ty, Type::Model { fields, .. }
                    if fields.iter().any(|(field, ty)| *field == sym && ty.is_tensor()))
            })
        });
        let builtin = self.scopes.lookup(self.current_scope, sym).is_some_and(|(_, info)| info.is_builtin);
        ((builtin || self.calls_shadowing_value(sym)) && !field).then_some((callee, rest))
    }

    /// Does `sym` name a builtin here, not a declaration of the program's own?
    fn names_builtin(&self, sym: Symbol) -> bool {
        self.scopes
            .lookup(self.current_scope, sym)
            .is_none_or(|(_, info)| info.is_builtin)
    }

    /// Note that `expr`, naming the class of a model, takes the class as a
    /// value, unless it is called (a constructor) or a member is taken of it
    /// ([`crate::AnalysisResult::class_values`]).
    pub(crate) fn note_class_value(&mut self, expr: NodeId, name: Symbol, ty: &Type) {
        if self.callee == Some(expr) || self.member_object == Some(expr) {
            return;
        }
        // The type is not yet known where the model is declared further down.
        self.class_values.insert(name);
        if let Type::Model { name, .. } = ty {
            self.class_values.insert(*name);
        }
    }

    /// Note a call of a module-level or imported function with a model among
    /// its arguments ([`crate::ModelArgCall`]).
    pub(crate) fn record_model_arguments(&mut self, callee: ExprId, arg_types: &[Type]) {
        let models: Vec<(usize, Type)> = arg_types
            .iter()
            .map(Type::strip_borrow)
            .enumerate()
            .filter(|(_, ty)| matches!(ty, Type::Model { .. }))
            .map(|(i, ty)| (i, ty.clone()))
            .collect();
        if models.is_empty() {
            return;
        }
        let (function, module) = match *self.arena.expr_kind(callee) {
            ExprKind::Ident(sym) => match self.scopes.lookup(self.current_scope, sym) {
                Some((ScopeId::ROOT, info)) if !info.is_builtin && matches!(info.ty, Type::Function { .. }) => {
                    (sym, None)
                }
                _ => return,
            },
            ExprKind::MemberAccess { object, member } => match *self.arena.expr_kind(object) {
                ExprKind::Ident(alias)
                    if matches!(self.type_map.get(&self.arena.expr_id(object)), Some(Type::Module { .. })) =>
                {
                    (member, Some(alias))
                }
                _ => return,
            },
            _ => return,
        };
        self.model_calls.push(crate::ModelArgCall {
            callee: self.arena.expr_id(callee),
            function,
            module,
            args: models,
        });
    }

    fn calls_forward_of(&self, callee: ExprId) -> bool {
        match *self.arena.expr_kind(callee) {
            ExprKind::Ident(sym) => self.calls_shadowing_value(sym),
            ExprKind::MemberAccess { object, .. } => {
                !matches!(self.type_map.get(&self.arena.expr_id(object)), Some(Type::Module { .. }))
            }
            _ => true,
        }
    }

    fn forward_return_type(&self, methods: &[(Symbol, Type)]) -> Type {
        match methods.iter().find(|(method, _)| self.resolve_name(*method) == "forward") {
            Some((_, Type::Function { ret, .. })) if **ret != Type::Void => ret.as_ref().clone(),
            _ => Type::Unknown,
        }
    }

    fn instance_forward(&self, callee: ExprId, callee_ty: &Type) -> Option<Vec<Type>> {
        let ExprKind::Ident(sym) = *self.arena.expr_kind(callee) else { return None };
        if self.model_ctor_params.contains_key(&sym) || self.imported_models.contains(&sym) {
            return None;
        }
        let Type::Model { methods, .. } = callee_ty else { return None };
        match methods.iter().find(|(method, _)| self.resolve_name(*method) == "forward") {
            Some((_, Type::Function { params, .. })) => Some(params.clone()),
            _ => None,
        }
    }

    fn callee_kind(&self, callee: ExprId) -> Callee {
        match *self.arena.expr_kind(callee) {
            ExprKind::Ident(sym) if !self.names_builtin(sym) => Callee::Function,
            ExprKind::MemberAccess { object, .. }
                if matches!(
                    self.type_map.get(&self.arena.expr_id(object)).map(Type::strip_borrow),
                    Some(Type::Model { .. } | Type::Module { .. })
                ) =>
            {
                Callee::Member
            }
            _ => Callee::Builtin,
        }
    }

    /// The count and types of a call's arguments. A builtin with an untyped
    /// parameter may take any number; what the program declares takes what it
    /// declares. A method's call with the wrong count used to reach code
    /// generation and fail Cranelift's verifier.
    fn check_arguments(
        &mut self,
        args: &[Arg],
        arg_types: &[Type],
        params: &[Type],
        callee: Callee,
        span: Span,
    ) {
        let is_variadic =
            callee == Callee::Builtin && params.iter().any(|p| matches!(p, Type::Unknown));
        if arg_types.len() != params.len() && !is_variadic {
            let (many, label) = if arg_types.len() > params.len() {
                ("many", "extra arguments")
            } else {
                ("few", "missing arguments")
            };
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "too {many} arguments: expected {}, got {}",
                    params.len(),
                    arg_types.len()
                ))
                .with_label(span, label),
            );
        }
        for (i, (arg_ty, param_ty)) in arg_types.iter().zip(params.iter()).enumerate() {
            // `m(x)` was never held to `forward`'s types, and programs that
            // run pass a float tensor for `int32`, another shape, or a `T`
            // for `Optional<T>`.
            if callee == Callee::Instance && !cannot_be_passed(arg_ty, param_ty) {
                self.adapt_literal(args[i].value, arg_ty.clone(), param_ty);
                continue;
            }
            self.check_argument(i, &args[i], arg_ty, param_ty);
            let held = match callee {
                Callee::Function => true,
                Callee::Member | Callee::Instance => {
                    crate::checker::is_float_scalar(arg_ty.strip_borrow())
                }
                Callee::Builtin => false,
            };
            if matches!(param_ty, Type::Unknown) {
                if callee != Callee::Builtin && matches!(arg_ty.strip_borrow(), Type::FixedTensorArray { .. }) {
                    self.refuse_tensor_array_argument(i, args[i].span, arg_ty);
                } else if held {
                    self.check_untyped_argument(i, &args[i], arg_ty);
                }
            }
        }
    }

    pub(crate) fn check_call(&mut self, callee: ExprId, args: &[Arg], span: Span) -> Type {
        let callee_id = self.arena.expr_id(callee);
        let callee_kind = *self.arena.expr_kind(callee);
        let callee_span = self.arena.expr_span(callee);
        self.callee = Some(callee_id);
        let callee_ty = self.check_expr(callee);

        let builtin = match callee_kind {
            ExprKind::Ident(sym) if self.names_builtin(sym) => self.resolve_name(sym),
            _ => String::new(),
        };
        let forward = self.instance_forward(callee, &callee_ty);
        let arg_types: Vec<Type> = if matches!(builtin.as_str(), "map" | "filter") {
            self.check_map_arguments(args, span)
        } else if builtin == "sorted" {
            self.check_sorted_arguments(args, span)
        } else {
            let wanted: &[Type] = match &callee_ty {
                Type::Function { params, .. } => params,
                _ => forward.as_deref().unwrap_or_default(),
            };
            args.iter()
                .enumerate()
                .map(|(i, a)| self.check_expr_as(a.value, wanted.get(i)))
                .collect()
        };
        self.note_diverging_call(callee_id, &builtin, args);
        self.check_named_argument_order(callee, args);
        self.check_kl_ce_literals(callee, args);
        self.record_model_arguments(callee, &arg_types);

        if let ExprKind::MemberAccess { object, member } = callee_kind
            && self
                .type_map
                .get(&self.arena.expr_id(object))
                .is_some_and(|t| *t.strip_borrow() == Type::Str)
        {
            let method = self.resolve_name(member);
            self.check_str_method(&method, args, &arg_types, span);
        }

        if let (ExprKind::MemberAccess { object, member }, [arg]) = (callee_kind, args)
            && let Some(Type::List(elem)) = self.type_map.get(&self.arena.expr_id(object)).cloned()
            && matches!(self.resolve_name(member).as_str(), "append" | "push")
        {
            self.check_append(object, &elem, arg, &arg_types[0]);
        }

        if let ExprKind::MemberAccess { object, member } = callee_kind
            && self.resolve_name(member) == "to"
            && let [arg] = args
            && let Some(device) = self.device_operand(arg.value)
        {
            if matches!(device, Device::Cuda(_)) {
                self.current_local_effects |=
                    crate::effects::EffectSet::GPU.without(self.active_provides);
            }
            self.check_device_move(object, &device, span);
        }

        if let ExprKind::MemberAccess { object, member } = callee_kind
            && self.resolve_name(member) == "to"
            && let [arg] = args
            && let ExprKind::Ident(target) = *self.arena.expr_kind(arg.value)
            && let Some((shape, dtype, device)) =
                self.type_map.get(&self.arena.expr_id(object)).and_then(|t| t.as_tensor_parts())
        {
            let converted = match self.resolve_name(target).as_str() {
                "f64" => Some((DType::F64, device)),
                "f32" | "float" => Some((DType::F32, device)),
                "fp16" | "f16" => Some((DType::Fp16, device)),
                "bf16" => Some((DType::Bf16, device)),
                "cpu" | "cuda" => Some((*dtype, Device::Unknown)),
                _ => None,
            };
            if let Some((dtype, device)) = converted {
                return Type::Tensor { shape: shape.clone(), dtype, device };
            }
        }

        // M51: Track callee names for effect call graph construction
        let mut named = callee;
        while let ExprKind::Paren(inner) = *self.arena.expr_kind(named) {
            named = inner;
        }
        match *self.arena.expr_kind(named) {
            ExprKind::Ident(sym) => {
                let callee_name = self.interner.resolve(sym.0).unwrap_or("").to_string();
                let looked = self.scopes.lookup(self.current_scope, sym);
                let is_class = looked.is_some_and(|(sid, _)| self.class_bindings.contains(&(sid, sym)));
                let value = looked.is_some_and(|(sid, info)| {
                    !info.is_builtin && !self.fn_bindings.contains(&(sid, sym)) && !is_class
                });
                if is_class {
                    // Model/struct constructor call: pure allocation unless field init has effects.
                } else if value {
                    if let Some((_, info)) = looked
                        && let Type::Model { name, .. } = &info.ty
                    {
                        let mname = format!("{}.forward", self.resolve_name(*name));
                        self.fn_callees_masked.push((mname.clone(), self.active_provides));
                        self.current_callees.push(mname);
                    } else {
                        let tag = format!("<value {callee_name}>");
                        self.fn_callees_masked.push((tag.clone(), self.active_provides));
                        self.current_callees.push(tag);
                    }
                } else if !callee_name.is_empty() {
                    self.fn_callees_masked.push((callee_name.clone(), self.active_provides));
                    self.current_callees.push(callee_name);
                }
            }
            ExprKind::MemberAccess { object, member } => {
                match self.type_map.get(&self.arena.expr_id(object)) {
                    Some(Type::Model { name, .. }) => {
                        let mname = self.resolve_name(member);
                        if mname != "to" {
                            let full = format!("{}.{}", self.resolve_name(*name), mname);
                            self.fn_callees_masked.push((full.clone(), self.active_provides));
                            self.current_callees.push(full);
                        }
                    }
                    Some(Type::Module { exports }) => {
                        if let Some(boxed_ty) = exports.get(&member)
                            && !matches!(**boxed_ty, Type::Model { .. } | Type::Struct { .. })
                        {
                            let mname = self.resolve_name(member);
                            self.fn_callees_masked.push((mname.clone(), self.active_provides));
                            self.current_callees.push(mname);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }

        // Special type inference for enumerate(list) -> List(Tuple(Int, T))
        if let ExprKind::Ident(sym) = callee_kind {
            let user_declared = !self.names_builtin(sym);
            if !user_declared {
            let name = self.interner.resolve(sym.0).unwrap_or("").to_string();
            if let Some(ty) = self.check_array_builtin(&name, args, &arg_types, span) {
                return ty;
            }
            if matches!(name.as_str(), "len" | "abs" | "min" | "max" | "sum" | "mean")
                && let Some(ty) = self.check_reduction(&name, &arg_types, span)
            {
                return ty;
            }
            if matches!(name.as_str(), "enumerate" | "zip" | "reversed") {
                self.check_sequence_arguments(&name, args, &arg_types, span);
            }
            if name == "enumerate"
                && let Some(Type::List(elem_ty)) = arg_types.first()
            {
                return Type::List(Box::new(Type::Tuple(vec![Type::Int, *elem_ty.clone()])));
            }
            if name == "zip" && arg_types.len() >= 2 {
                let a = match &arg_types[0] {
                    Type::List(t) => *t.clone(),
                    _ => Type::Unknown,
                };
                let b = match &arg_types[1] {
                    Type::List(t) => *t.clone(),
                    _ => Type::Unknown,
                };
                return Type::List(Box::new(Type::Tuple(vec![a, b])));
            }

            if matches!(name.as_str(), "reversed" | "filter")
                && let Some(list @ Type::List(_)) = arg_types.last()
            {
                return list.clone();
            }
            // `sorted` names its list first.
            if name == "sorted"
                && let Some(elem) = arg_types.first().and_then(sequence_element)
            {
                return Type::List(Box::new(elem));
            }
            // `filter` over a tensor's rows, a str's characters or a dict's
            // keys makes a list of them.
            if name == "filter"
                && let Some(over) = arg_types.last()
            {
                match over.strip_borrow() {
                    t if t.is_tensor() => {
                        let row = tensor_with_dims(t, |dims| {
                            dims.remove(0);
                        });
                        return Type::List(Box::new(row));
                    }
                    Type::Str | Type::Dict(..) => return Type::List(Box::new(Type::Str)),
                    _ => {}
                }
            }
            if name == "map"
                && let Some(Type::Function { ret, .. }) = arg_types.first()
            {
                return Type::List(ret.clone());
            }

            self.refuse_wrong_builtin_arguments(&name, args, &arg_types, span);
            if let Some(ty) = self.check_math_builtin(&name, args, &arg_types, span) {
                return ty;
            }

            // `range` takes ints. Its parameters are typed `Unknown` (it is
            // variadic), so a float bound passed the checker and reached
            // `nsl_range` as an f64: a verifier error with no span.
            if name == "range" {
                for (arg, ty) in args.iter().zip(&arg_types) {
                    self.refuse_float_where_int("a range() argument", arg.value, ty);
                }
            }

            // Tensor creation shape inference. f32 is the default float dtype
            // (C5 step 3), what the runtime makes; an annotation on the
            // declaration can choose f64 (`check_var_decl`).
            if matches!(name.as_str(), "zeros" | "ones" | "rand" | "randn" | "empty") {
                self.check_shape_list_dims(name.as_str(), args, span);
                let shape = self.extract_shape_from_args(args);
                return Type::Tensor {
                    shape,
                    dtype: DType::F32,
                    device: Device::Cpu,
                };
            }
            if name == "full" {
                self.check_shape_list_dims("full", args, span);
                let shape = self.extract_shape_from_args(args);
                return Type::Tensor {
                    shape,
                    dtype: DType::F32,
                    device: Device::Cpu,
                };
            }
            if name == "arange" {
                return Type::Tensor {
                    shape: Shape::unknown(),
                    dtype: DType::F32,
                    device: Device::Cpu,
                };
            }

            // Math builtins (exp, log, sqrt, sin, cos, abs) — when called with tensor or
            // unknown args, return the arg type (tensor) instead of Float.
            if matches!(name.as_str(), "exp" | "log" | "sqrt" | "sin" | "cos" | "abs" | "neg" | "floor")
                && let Some(first_arg_ty) = arg_types.first()
                && (first_arg_ty.is_tensor() || first_arg_ty.is_indeterminate())
            {
                return first_arg_ty.clone();
            }

            // Tensor reduction / manipulation builtins — always return tensor-like
            if name == "gather"
                && let Some(first_arg_ty) = arg_types.first()
                && first_arg_ty.is_tensor()
            {
                return Self::view_result_type(first_arg_ty);
            }
            if matches!(name.as_str(), "mean" | "sum" | "reduce_max" | "gather" | "clamp" | "neg")
                && let Some(first_arg_ty) = arg_types.first()
                && (first_arg_ty.is_tensor() || first_arg_ty.is_indeterminate())
            {
                // `clamp` and `neg` keep the shape of their input. The others
                // do not, and `gather` has one its indices decide at run time.
                if !matches!(name.as_str(), "clamp" | "neg")
                    && let Some((shape, dtype, device)) = first_arg_ty.as_tensor_parts()
                {
                    let shape = match name.as_str() {
                        "gather" => Shape::unknown(),
                        _ => reduced_shape(self.arena, shape, args),
                    };
                    return Type::Tensor { shape, dtype: *dtype, device };
                }
                return first_arg_ty.clone();
            }
            } // end !user_declared — by-name special cases yield to user declarations
        }

        // Tensor method shape inference (reshape, transpose)
        if let ExprKind::MemberAccess { object, member } = callee_kind {
            let obj_ty = self
                .type_map
                .get(&self.arena.expr_id(object))
                .cloned()
                .unwrap_or(Type::Unknown);
            if obj_ty.is_tensor() {
                let method_name = self.interner.resolve(member.0).unwrap_or("").to_string();
                if let Some(ty) = self.check_array_method(&obj_ty, &method_name, args, &arg_types, span) {
                    return ty;
                }
                if let Type::Tensor { dtype, device, .. } = &obj_ty {
                    match method_name.as_str() {
                        "reshape" => {
                            self.check_shape_list_dims("reshape", args, span);
                            let target_shape = self.extract_shape_from_args(args);
                            if let Type::Tensor { shape: source_shape, .. } = &obj_ty
                                && let Some((from, to)) =
                                    crate::shapes::reshape_mismatch(source_shape, &target_shape)
                            {
                                self.diagnostics.push(
                                    Diagnostic::warning(format!(
                                        "reshape changes the number of elements: {} to {}",
                                        crate::shapes::fmt_shape(source_shape),
                                        crate::shapes::fmt_shape(&target_shape),
                                    ))
                                    .with_label(callee_span, format!("{from} elements cannot fill {to}")),
                                );
                            }
                            return Type::Tensor {
                                shape: target_shape,
                                dtype: *dtype,
                                device: device.clone(),
                            };
                        }
                        "expand" => {
                            self.check_shape_list_dims("expand", args, span);
                            let target_shape = self.extract_shape_from_args(args);
                            return Type::Tensor {
                                shape: target_shape,
                                dtype: *dtype,
                                device: device.clone(),
                            };
                        }
                        "transpose" => {
                            for (arg, ty) in args.iter().zip(&arg_types) {
                                self.refuse_tensor_where_number("a transpose() dimension", arg.value, ty);
                                self.refuse_float_where_int("a transpose() dimension", arg.value, ty);
                            }
                            if let Type::Tensor { shape, dtype, device } = &obj_ty {
                                if shape.rank() >= 2 && args.len() >= 2 {
                                    let d0 = match *self.arena.expr_kind(args[0].value) {
                                        ExprKind::IntLiteral(n) => Some(n as usize),
                                        _ => None,
                                    };
                                    let d1 = match *self.arena.expr_kind(args[1].value) {
                                        ExprKind::IntLiteral(n) => Some(n as usize),
                                        _ => None,
                                    };
                                    if let (Some(d0), Some(d1)) = (d0, d1)
                                        && d0 < shape.rank() && d1 < shape.rank()
                                    {
                                        let mut new_dims = shape.dims.clone();
                                        new_dims.swap(d0, d1);
                                        return Type::Tensor {
                                            shape: Shape { dims: new_dims },
                                            dtype: *dtype,
                                            device: device.clone(),
                                        };
                                    }
                                }
                                return Type::Tensor {
                                    shape: Shape::unknown(),
                                    dtype: *dtype,
                                    device: device.clone(),
                                };
                            }
                        }
                        "squeeze" => {
                            for (arg, ty) in args.iter().zip(&arg_types) {
                                self.refuse_tensor_where_number("a squeeze() dimension", arg.value, ty);
                                self.refuse_float_where_int("a squeeze() dimension", arg.value, ty);
                            }
                            return Type::Tensor {
                                shape: Shape::unknown(),
                                dtype: *dtype,
                                device: device.clone(),
                            };
                        }
                        _ => {}
                    }
                }
            }
        }

        // Free-function `reshape(x, shape)`, `transpose(x, d0, d1)`, `squeeze(x[, dim])`
        if let ExprKind::Ident(sym) = callee_kind
            && self.names_builtin(sym)
        {
            match self.resolve_name(sym).as_str() {
                "matmul" if args.len() == 2 => {
                    return self.check_matmul_op(&arg_types[0], &arg_types[1], span);
                }
                "reshape" if args.len() == 2 => {
                    let input_ty = arg_types[0].clone();
                    if let Type::Tensor { dtype, device, .. } = &input_ty {
                        self.check_shape_list_dims("reshape", &args[1..], span);
                        let target_shape = self.extract_shape_from_args(&args[1..]);
                        return Type::Tensor {
                            shape: target_shape,
                            dtype: *dtype,
                            device: device.clone(),
                        };
                    }
                }
                "transpose" if args.len() == 3 => {
                    for (arg, ty) in args[1..].iter().zip(&arg_types[1..]) {
                        self.refuse_tensor_where_number("a transpose() dimension", arg.value, ty);
                        self.refuse_float_where_int("a transpose() dimension", arg.value, ty);
                    }
                    if let Type::Tensor { shape, dtype, device } = &arg_types[0] {
                        if shape.rank() >= 2 {
                            let d0 = match *self.arena.expr_kind(args[1].value) {
                                ExprKind::IntLiteral(n) => Some(n as usize),
                                _ => None,
                            };
                            let d1 = match *self.arena.expr_kind(args[2].value) {
                                ExprKind::IntLiteral(n) => Some(n as usize),
                                _ => None,
                            };
                            if let (Some(d0), Some(d1)) = (d0, d1)
                                && d0 < shape.rank()
                                && d1 < shape.rank()
                            {
                                let mut new_dims = shape.dims.clone();
                                new_dims.swap(d0, d1);
                                return Type::Tensor {
                                    shape: Shape { dims: new_dims },
                                    dtype: *dtype,
                                    device: device.clone(),
                                };
                            }
                        }
                        return Type::Tensor {
                            shape: Shape::unknown(),
                            dtype: *dtype,
                            device: device.clone(),
                        };
                    }
                }
                "squeeze" => {
                    if args.is_empty() || args.len() > 2 {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "squeeze() takes 1 or 2 arguments (tensor[, dim]), got {}",
                                args.len()
                            ))
                            .with_label(span, "wrong number of arguments"),
                        );
                    }
                    if args.len() == 2 {
                        self.refuse_tensor_where_number("a squeeze() dimension", args[1].value, &arg_types[1]);
                        self.refuse_float_where_int("a squeeze() dimension", args[1].value, &arg_types[1]);
                    }
                    if let Some(Type::Tensor { dtype, device, .. }) = arg_types.first() {
                        return Type::Tensor {
                            shape: Shape::unknown(),
                            dtype: *dtype,
                            device: device.clone(),
                        };
                    }
                    return Type::Tensor {
                        shape: Shape::unknown(),
                        dtype: DType::Unknown,
                        device: Device::Unknown,
                    };
                }
                "assert_close" => {
                    if !(2..=4).contains(&args.len()) {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "assert_close() takes 2 to 4 arguments (a, b[, tol] or a, b, rtol, atol), got {}",
                                args.len()
                            ))
                            .with_label(span, "wrong number of arguments"),
                        );
                        return Type::Void;
                    }
                    let tensor_param = Type::Tensor {
                        shape: Shape::unknown(),
                        dtype: DType::Unknown,
                        device: Device::Unknown,
                    };
                    for i in 0..2 {
                        self.check_argument(i, &args[i], &arg_types[i], &tensor_param);
                    }
                    for i in 2..args.len() {
                        let ty = &arg_types[i];
                        self.refuse_tensor_where_number(
                            "this assert_close() tolerance argument",
                            args[i].value,
                            ty,
                        );
                        if never_a_number(ty) {
                            let got = self.describe(ty);
                            self.error(
                                format!("this assert_close() tolerance argument must be a number, not a {got}"),
                                self.arena.expr_span(args[i].value),
                                format!("this is a {got}"),
                            );
                        }
                    }
                    return Type::Void;
                }
                _ => {}
            }
        }

        if let Type::Model { methods, .. } = callee_ty.strip_borrow()
            && self.calls_forward_of(callee)
        {
            self.rewrites.insert(callee_id, crate::Rewrite::CallForward);
            return self.forward_return_type(methods);
        }

        if let ExprKind::Ident(sym) = callee_kind
            && !matches!(callee_ty, Type::Error)
            && self.calls_shadowing_value(sym)
        {
            self.rewrites.insert(callee_id, crate::Rewrite::CallValue);
        }

        match &callee_ty {
            Type::Function { params, ret } => {
                let kind = self.callee_kind(callee);
                self.check_arguments(args, &arg_types, params, kind, span);
                *ret.clone()
            }
            Type::Model { name, methods, .. } => {
                if let Some(params) = &forward {
                    self.check_arguments(args, &arg_types, params, Callee::Instance, span);
                    return self.forward_return_type(methods);
                }
                if let ExprKind::Ident(sym) = callee_kind
                    && sym == *name
                    && let Some(&(expected, has_default)) = self.model_ctor_params.get(&sym)
                    && args.len() != expected
                {
                    let model = self.resolve_name(*name);
                    let note = if has_default && args.len() < expected {
                        " (default values of model parameters are not supported: pass every argument)"
                    } else {
                        ""
                    };
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "model '{model}' takes {expected} constructor argument(s), got {}{note}",
                            args.len()
                        ))
                        .with_label(span, "wrong number of arguments"),
                    );
                }
                callee_ty.clone()
            }
            // `Point(x = 1, y = 2)`: one argument per field, in order.
            Type::Struct { fields, .. } => {
                if args.len() != fields.len() {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "{} has {} fields, but {} were given",
                            self.describe(&callee_ty),
                            fields.len(),
                            args.len()
                        ))
                        .with_label(span, "wrong number of fields"),
                    );
                }
                for (i, (arg, (_, field_ty))) in args.iter().zip(fields).enumerate() {
                    self.check_argument(i, arg, &arg_types[i], field_ty);
                }
                callee_ty.clone()
            }
            Type::Error => Type::Error,
            Type::Unknown => Type::Unknown,
            _ => {
                self.diagnostics.push(
                    Diagnostic::error("expression is not callable")
                        .with_label(span, format!("type {} is not callable", display_type(&callee_ty))),
                );
                Type::Error
            }
        }
    }

    /// A shape is an int, or a list or tuple of ints: `zeros(4)` is
    /// `zeros([4])`, as in NumPy and PyTorch. Anything else was read as the
    /// list's address at run time. A float dimension (`c / nh`, where `/` is
    /// true division) was converted to an int on the way into the list,
    /// truncating 3.5 to 3 without a word; it is an error that names `//`.
    /// The list may be written in place or arrive in a variable
    /// (`let s = [n / 2, 4]`, then `x.reshape(s)`): a list whose elements
    /// the checker types as floats is refused either way.
    pub(crate) fn check_shape_list_dims(&mut self, func: &str, args: &[Arg], span: Span) {
        let takes = if func == "full" { 2 } else { 1 };
        if args.len() != takes {
            let takes = if func == "full" { "2 arguments (shape, value)" } else { "1 argument (shape list)" };
            let mut error = Diagnostic::error(format!("{func}() takes exactly {takes}"))
                .with_label(span, format!("{} given", args.len()));
            if args.len() > 1 && func != "full" {
                error = error.with_note(format!("write the dimensions as a list: `{func}([2, 3])`"));
            }
            self.diagnostics.push(error);
            return;
        }
        let first = &args[0];
        let first_id = self.arena.expr_id(first.value);
        let first_span = self.arena.expr_span(first.value);
        let what = format!("{func}(): a shape dimension");
        if let ExprKind::ListLiteral(elems) | ExprKind::TupleLiteral(elems) = *self.arena.expr_kind(first.value) {
            for &elem in self.arena.exprs(elems) {
                let ty = self
                    .type_map
                    .get(&self.arena.expr_id(elem))
                    .cloned()
                    .unwrap_or(Type::Unknown);
                self.refuse_tensor_where_number(&what, elem, &ty);
                if is_float_scalar(&ty) {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "{func}(): a shape dimension is a float, not an int"
                        ))
                        .with_label(self.arena.expr_span(elem), float_where_int_hint(self.arena, elem)),
                    );
                } else {
                    self.refuse_non_dimension(&what, elem, &ty);
                }
            }
            return;
        }
        let shape_ty = self.type_map.get(&first_id).cloned().unwrap_or(Type::Unknown);
        self.refuse_tensor_where_number(&format!("{func}(): a shape"), first.value, &shape_ty);
        let dims: &[Type] = match shape_ty.strip_borrow() {
            Type::List(elem) => std::slice::from_ref(elem.as_ref()),
            Type::Tuple(elems) => elems,
            ty if is_float_scalar(ty) => {
                self.diagnostics.push(
                    Diagnostic::error(format!("{func}(): the shape is a float, not an int"))
                        .with_label(first_span, float_where_int_hint(self.arena, first.value)),
                );
                return;
            }
            ty if dtype_rank(ty).0 == 1 => {
                self.rewrites.insert(first_id, crate::Rewrite::ListOfOne);
                return;
            }
            ty => {
                if matches!(ty, Type::Bool) || never_a_number(ty) {
                    let got = self.describe(ty);
                    self.error(
                        format!("{func}(): a shape is an int or a list of ints, not a {got}"),
                        first_span,
                        format!("this is a {got}"),
                    );
                }
                return;
            }
        };
        for dim in dims {
            self.refuse_tensor_where_number(&what, first.value, dim);
            if is_float_scalar(dim) {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "{func}(): the shape is a list of floats, not of ints"
                    ))
                    .with_label(
                        first_span,
                        "a dimension must be an int: `/` is true division; use `//` for integer \
                         division, or `int(...)`",
                    ),
                );
                return;
            }
            self.refuse_non_dimension(&what, first.value, dim);
        }
    }

    /// Refuse a dimension that is a bool, a str, a container or the like.
    fn refuse_non_dimension(&mut self, what: &str, expr: ExprId, ty: &Type) {
        if matches!(ty.strip_borrow(), Type::Bool) || never_a_number(ty) {
            let got = self.describe(ty);
            self.error(
                format!("{what} must be an int, not a {got}"),
                self.arena.expr_span(expr),
                format!("this is a {got}"),
            );
        }
    }

    /// Refuse a float where an int is required (`what` names the position).
    pub(crate) fn refuse_float_where_int(&mut self, what: &str, expr: ExprId, ty: &Type) {
        if is_float_scalar(ty) {
            self.diagnostics.push(
                Diagnostic::error(format!("{what} must be an int, not a float"))
                    .with_label(self.arena.expr_span(expr), float_where_int_hint(self.arena, expr)),
            );
        }
    }

    pub(crate) fn refuse_tensor_where_number(&mut self, what: &str, expr: ExprId, ty: &Type) {
        if ty.is_tensor() {
            self.diagnostics.push(
                Diagnostic::error(format!("{what} must be a number, not a tensor")).with_label(
                    self.arena.expr_span(expr),
                    "for a tensor of one element, take its value first: `int(t)` or `t.item()`",
                ),
            );
        }
    }

    /// The arguments of a builtin that are plain numbers or tensors but whose
    /// parameter is untyped (the builtin is variadic, or also takes tensors).
    /// What is neither was read by the runtime as one of them: garbage, or a
    /// crash.
    fn refuse_wrong_builtin_arguments(&mut self, name: &str, args: &[Arg], arg_types: &[Type], span: Span) {
        // How many arguments these take; the checker knows the others' from
        // their declared parameters.
        let takes: Option<std::ops::RangeInclusive<usize>> = match name {
            "argmax" | "argmin" => Some(1..=2),
            "manual_seed" => Some(1..=1),
            "topk" => Some(2..=3),
            "multinomial" | "lt_scalar" | "copy_data" => Some(2..=2),
            _ => None,
        };
        if let Some(takes) = takes
            && !takes.contains(&args.len())
        {
            let wanted = if takes.start() == takes.end() {
                takes.start().to_string()
            } else {
                format!("{} to {}", takes.start(), takes.end())
            };
            self.error(
                format!("{name}() takes {wanted} arguments, not {}", args.len()),
                span,
                "wrong number of arguments",
            );
            return;
        }
        if name == "copy_data"
            && let Some(dest) = args.first()
            && self.is_copy_of_part(dest.value)
        {
            self.diagnostics.push(
                Diagnostic::error("copy_data() would write into a temporary copy, and the write would be lost")
                    .with_label(self.arena.expr_span(dest.value), "a tensor index, `.slice()` and a dict entry read as a new tensor")
                    .with_note("copy into the tensor itself, write one element with `t[i, j] = v`, or replace a dict entry with `d[\"k\"] = v`"),
            );
            return;
        }
        let tensors: &[usize] = match name {
            "argmax" | "argmin" | "cumsum" | "topk" | "multinomial" | "lt_scalar" => &[0],
            "copy_data" => &[0, 1],
            "gather" => &[0, 2],
            _ => &[],
        };
        for &i in tensors {
            if let (Some(arg), Some(ty)) = (args.get(i), arg_types.get(i))
                && (is_number(ty) || never_a_number(ty))
            {
                let got = self.describe(ty);
                self.error(
                    format!("`{name}` takes a tensor, not a {got}"),
                    self.arena.expr_span(arg.value),
                    format!("this is a {got}"),
                );
            }
        }
        let numbers: std::ops::Range<usize> = match name {
            "range" | "arange" | "linspace" | "eye" | "randperm" => 0..args.len(),
            "manual_seed" => 0..1,
            "full" | "argmax" | "cumsum" | "lt_scalar" | "topk" | "multinomial" | "gather" => 1..2,
            "sum" | "mean" | "reduce_max" | "clamp" => 1..3,
            "assert_eq" => {
                if arg_types.iter().any(Type::is_tensor) {
                    let at = self
                        .arena
                        .expr_span(args[0].value)
                        .merge(self.arena.expr_span(args[args.len() - 1].value));
                    self.diagnostics.push(
                        Diagnostic::error("assert_eq() cannot compare tensors".to_string()).with_label(
                            at,
                            "use `assert_close` for tensors, or `t.item()` for a tensor of one element",
                        ),
                    );
                }
                return;
            }
            _ => return,
        };
        let lists_allowed = matches!(name, "sum" | "mean" | "reduce_max");
        for i in numbers {
            if let (Some(arg), Some(ty)) = (args.get(i), arg_types.get(i)) {
                self.refuse_tensor_where_number(&format!("this {name}() argument"), arg.value, ty);
                if never_a_number(ty) && !lists_allowed {
                    let got = self.describe(ty);
                    self.error(
                        format!("this {name}() argument must be a number, not a {got}"),
                        self.arena.expr_span(arg.value),
                        format!("this is a {got}"),
                    );
                }
            }
        }
    }

    fn is_copy_of_part(&self, expr: ExprId) -> bool {
        let tensor = |e: ExprId| self.type_map.get(&self.arena.expr_id(e)).is_some_and(Type::is_tensor);
        let dict = |e: ExprId| matches!(self.type_map.get(&self.arena.expr_id(e)), Some(Type::Dict(_, _)));
        match *self.arena.expr_kind(expr) {
            ExprKind::Paren(inner) => self.is_copy_of_part(inner),
            ExprKind::Subscript { object, .. } => tensor(object) || (dict(object) && tensor(expr)),
            ExprKind::MemberAccess { object, member } => {
                (dict(object) && tensor(expr))
                    || (tensor(object) && self.resolve_name(member) == "T" && self.is_copy_of_part(object))
            }
            ExprKind::Call { callee, args } => {
                let args = self.arena.args(args);
                match *self.arena.expr_kind(callee) {
                    ExprKind::MemberAccess { object, member } if tensor(object) => {
                        match self.resolve_name(member).as_str() {
                            "slice" | "select" => true,
                            "reshape" | "contiguous" => self.is_copy_of_part(object) || self.is_transposed(object),
                            "transpose" | "unsqueeze" | "expand" => self.is_copy_of_part(object),
                            _ => false,
                        }
                    }
                    ExprKind::Ident(sym) if self.names_builtin(sym) => match self.resolve_name(sym).as_str() {
                        "tensor_slice" | "slice" => true,
                        "unsqueeze" | "squeeze" | "transpose" => {
                            args.first().is_some_and(|a| self.is_copy_of_part(a.value))
                        }
                        "reshape" | "contiguous" => args
                            .first()
                            .is_some_and(|a| self.is_copy_of_part(a.value) || self.is_transposed(a.value)),
                        _ => false,
                    },
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn is_transposed(&self, expr: ExprId) -> bool {
        match *self.arena.expr_kind(expr) {
            ExprKind::Paren(inner) => self.is_transposed(inner),
            ExprKind::MemberAccess { object, member } if self.resolve_name(member) == "T" => {
                let vector = self
                    .type_map
                    .get(&self.arena.expr_id(object))
                    .and_then(Type::as_tensor_parts)
                    .is_some_and(|(shape, ..)| shape.rank() == 1);
                !vector || self.is_transposed(object)
            }
            ExprKind::Call { callee, args } => {
                let args = self.arena.args(args);
                match *self.arena.expr_kind(callee) {
                    ExprKind::MemberAccess { object, member } => match self.resolve_name(member).as_str() {
                        "transpose" => true,
                        "unsqueeze" | "expand" => self.is_transposed(object),
                        _ => false,
                    },
                    ExprKind::Ident(sym) if self.names_builtin(sym) && self.resolve_name(sym) == "unsqueeze" => {
                        args.first().is_some_and(|a| self.is_transposed(a.value))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// The element-wise math builtins take a tensor, and most also take a
    /// number. Their declared signature takes anything, and code generation
    /// handed whatever was not a number to the tensor runtime as a tensor.
    /// The result of `neg` and `clamp` of numbers, `Type::Error` for an
    /// argument that is neither, and None where the other rules decide.
    fn check_math_builtin(&mut self, name: &str, args: &[Arg], arg_types: &[Type], span: Span) -> Option<Type> {
        let takes_numbers = match name {
            "exp" | "log" | "sqrt" | "sin" | "cos" | "abs" | "neg" | "clamp" | "floor" | "ceil" | "round" => true,
            "reduce_max" | "gather" => false,
            _ => return None,
        };
        let most = if name == "round" { 2 } else { 1 };
        if matches!(name, "floor" | "ceil" | "round") && !(1..=most).contains(&args.len()) {
            let wanted = if most == 2 { "a number and optionally a count of digits" } else { "one argument" };
            self.error(format!("{name}() takes {wanted}"), span, "wrong number of arguments");
            return Some(Type::Error);
        }
        let subject = arg_types.first()?;
        if name == "clamp" {
            // Arguments are bound by position, so `max=` written before
            // `min=` would swap the bounds without a word.
            let misplaced = args.iter().enumerate().find(|(i, arg)| {
                arg.name.is_some_and(|n| {
                    matches!((self.resolve_name(n).as_ref(), *i), ("min", 0 | 2..) | ("max", 0 | 1 | 3..))
                })
            });
            if let Some((_, arg)) = misplaced {
                self.diagnostics.push(
                    Diagnostic::error("clamp() takes its arguments in order: `clamp(x, min, max)`")
                        .with_label(arg.span, "arguments are bound by position, not by name"),
                );
                return Some(Type::Error);
            }
        }
        let number = is_number;
        // `x: Tensor?` may hold a tensor, which its users are trusted to know.
        let tensor = |t: &Type| {
            t.is_tensor() || matches!(t.strip_borrow(), Type::Optional(inner) if inner.is_tensor())
        };
        if subject.is_indeterminate() || tensor(subject) {
            // `clamp`'s bounds are numbers whatever it clamps (a tensor
            // there is already refused).
            if name == "clamp" {
                for (arg, ty) in args.iter().zip(arg_types).skip(1) {
                    if !(number(ty) || ty.is_indeterminate() || ty.is_tensor()) {
                        self.refuse_math_argument(name, "a number", self.arena.expr_span(arg.value), ty);
                    }
                }
            }
            return None;
        }
        let negates = matches!(name, "neg" | "clamp");
        if !takes_numbers || !number(subject) || (negates && matches!(subject.strip_borrow(), Type::Bool)) {
            let wanted = if takes_numbers { "a tensor or a number" } else { "a tensor" };
            self.refuse_math_argument(name, wanted, self.arena.expr_span(args[0].value), subject);
            return Some(Type::Error);
        }
        let whole = |t: &Type| !matches!(t.strip_borrow(), Type::Float | Type::F32 | Type::F64);
        match name {
            "neg" => Some(subject.strip_borrow().clone()),
            "round" if args.len() == 2 => {
                let digits = &arg_types[1];
                if !(digits.is_indeterminate() || is_number(digits) && whole(digits)) {
                    let got = self.describe(digits);
                    self.error(
                        format!("round() takes an int count of digits, not a {got}"),
                        self.arena.expr_span(args[1].value),
                        format!("this is a {got}"),
                    );
                    return Some(Type::Error);
                }
                Some(if whole(subject) { Type::Int } else { Type::Float })
            }
            "clamp" => {
                if args.len() != 3 {
                    self.error("clamp() takes exactly 3 arguments (x, min, max)", span, "wrong number of arguments");
                    return Some(Type::Error);
                }
                let mut all_whole = true;
                for (arg, ty) in args.iter().zip(arg_types) {
                    if !(number(ty) && !matches!(ty.strip_borrow(), Type::Bool) || ty.is_indeterminate() || ty.is_tensor())
                    {
                        self.refuse_math_argument(name, "a number", self.arena.expr_span(arg.value), ty);
                        return Some(Type::Error);
                    }
                    all_whole &= whole(ty);
                }
                Some(if all_whole { Type::Int } else { Type::Float })
            }
            _ => None,
        }
    }

    fn refuse_math_argument(&mut self, name: &str, wanted: &str, at: Span, got: &Type) {
        if got.is_indeterminate() {
            return;
        }
        let got = self.describe(got);
        self.error(format!("`{name}` takes {wanted}, not a {got}"), at, format!("this is a {got}"));
    }

    pub(crate) fn refuse_tensor_positions(
        &mut self,
        kind: nsl_ast::SubscriptId,
        tensor_object: bool,
    ) {
        use nsl_ast::expr::SubscriptKind;
        let positions: Vec<ExprId> = match *self.arena.subscript(kind) {
            SubscriptKind::Index(e) if !tensor_object => vec![e],
            SubscriptKind::Index(_) => vec![],
            SubscriptKind::Slice { lower, upper, step } => {
                [lower, upper, step].into_iter().flatten().collect()
            }
            SubscriptKind::MultiDim(dims) => {
                for &d in self.arena.subscript_slice(dims) {
                    self.refuse_tensor_positions(d, tensor_object);
                }
                vec![]
            }
        };
        for e in positions {
            let ty = self
                .type_map
                .get(&self.arena.expr_id(e))
                .cloned()
                .unwrap_or(Type::Unknown);
            self.refuse_tensor_where_number("an index", e, &ty);
        }
    }

    pub(crate) fn refuse_float_subscript(&mut self, kind: nsl_ast::SubscriptId) {
        use nsl_ast::expr::SubscriptKind;
        match *self.arena.subscript(kind) {
            SubscriptKind::Index(e) => {
                let ty = self.type_map.get(&self.arena.expr_id(e)).cloned().unwrap_or(Type::Unknown);
                self.refuse_float_where_int("an index", e, &ty);
            }
            SubscriptKind::Slice { lower, upper, step } => {
                for e in [lower, upper, step].into_iter().flatten() {
                    let ty = self.type_map.get(&self.arena.expr_id(e)).cloned().unwrap_or(Type::Unknown);
                    self.refuse_float_where_int("an index", e, &ty);
                }
            }
            SubscriptKind::MultiDim(dims) => {
                for &d in self.arena.subscript_slice(dims) {
                    self.refuse_float_subscript(d);
                }
            }
        }
    }

    pub(crate) fn extract_shape_from_args(&self, args: &[Arg]) -> Shape {
        if args.is_empty() {
            return Shape::unknown();
        }
        match *self.arena.expr_kind(args[0].value) {
            ExprKind::ListLiteral(elems) => {
                let mut dims = Vec::new();
                for &elem in self.arena.exprs(elems) {
                    match *self.arena.expr_kind(elem) {
                        ExprKind::IntLiteral(n) => dims.push(Dim::Concrete(n)),
                        ExprKind::Ident(sym) => dims.push(Dim::Symbolic(sym)),
                        _ => return Shape::unknown(),
                    }
                }
                Shape { dims }
            }
            _ => Shape::unknown(),
        }
    }

    pub(crate) fn check_subscript_kind(&mut self, kind: nsl_ast::SubscriptId) {
        match *self.arena.subscript(kind) {
            nsl_ast::expr::SubscriptKind::Index(expr) => {
                self.check_expr(expr);
            }
            nsl_ast::expr::SubscriptKind::Slice { lower, upper, step } => {
                if let Some(e) = lower { self.check_expr(e); }
                if let Some(e) = upper { self.check_expr(e); }
                if let Some(e) = step { self.check_expr(e); }
            }
            nsl_ast::expr::SubscriptKind::MultiDim(dims) => {
                for &d in self.arena.subscript_slice(dims) {
                    self.check_subscript_kind(d);
                }
            }
        }
    }

    /// `x.T`: a matrix's sizes swapped, a vector's or a scalar's as they are.
    fn transposed_type(obj_ty: &Type) -> Type {
        match obj_ty.as_tensor_parts() {
            Some((shape, dtype, device)) if shape.dims.len() <= 2 => {
                let mut dims = shape.dims.clone();
                dims.reverse();
                Type::Tensor { shape: Shape { dims }, dtype: *dtype, device }
            }
            _ => Self::view_result_type(obj_ty),
        }
    }

    /// Result type of a shape-CHANGING tensor view method (`expand`,
    /// `unsqueeze`, `select`, `slice`): tensor-like, receiver's dtype and
    /// device, unknown shape. Param/Buffer receivers keep their wrapper type
    /// whole (with the receiver's — now stale — shape), which is the existing
    /// `reshape` convention; shape fidelity is not load-bearing there, but
    /// NOT being `Type::Unknown` is (codegen ownership tracking filters on
    /// the result type).
    fn view_result_type(obj_ty: &Type) -> Type {
        match obj_ty {
            Type::Tensor { dtype, device, .. } => Type::Tensor {
                shape: crate::types::Shape::unknown(),
                dtype: *dtype,
                device: device.clone(),
            },
            other => other.clone(),
        }
    }

    /// Refuse to read a property or a field of a parameter that has no
    /// type: what it holds is not known, so the read cannot be compiled. A
    /// parameter a dict may reach still has its keys read by name.
    pub(crate) fn refuse_read_of_untyped(
        &mut self,
        object: ExprId,
        member: Symbol,
        span: Span,
    ) -> bool {
        let mut object = object;
        while let ExprKind::Paren(inner) = *self.arena.expr_kind(object) {
            object = inner;
        }
        let ExprKind::Ident(sym) = *self.arena.expr_kind(object) else {
            return false;
        };
        let Some((scope, _)) = self.scopes.lookup(self.current_scope, sym) else {
            return false;
        };
        let Some(&no_dict) = self.untyped_params.get(&(scope, sym)) else {
            return false;
        };
        let name = self.resolve_name(sym).to_string();
        let member = self.resolve_name(member).to_string();
        let tensor = matches!(member.as_str(), "T" | "shape" | "ndim" | "data" | "dtype" | "device");
        if !tensor && !no_dict {
            return false;
        }
        let annotate = if tensor {
            format!("annotate the parameter: `{name}: Tensor`")
        } else {
            format!("annotate `{name}` with the model or struct it holds")
        };
        self.diagnostics.push(
            Diagnostic::error(format!(
                "cannot read `{name}.{member}`: parameter `{name}` has no type annotation"
            ))
            .with_label(span, annotate),
        );
        true
    }

    pub(crate) fn check_member_access(&mut self, object: ExprId, member: Symbol, span: Span) -> Type {
        let obj_ty = self.check_expr(object);

        match &obj_ty {
            Type::Module { exports } => {
                if let Some(ty) = exports.get(&member) {
                    return *ty.clone();
                }
                let name = self.resolve_name(member);
                self.diagnostics.push(
                    Diagnostic::error(format!("module has no export `{name}`"))
                        .with_label(span, "not found in module"),
                );
                Type::Error
            }
            Type::Struct { fields, .. } => {
                if let Some((_, field_ty)) = fields.iter().find(|(name, _)| *name == member) {
                    field_ty.clone()
                } else {
                    let name = self.resolve_name(member);
                    self.diagnostics.push(
                        Diagnostic::error(format!("no field `{name}` on struct"))
                            .with_label(span, "unknown field"),
                    );
                    Type::Error
                }
            }
            Type::Enum { variants, .. } => match variants.iter().find(|(name, _)| *name == member) {
                Some((_, fields)) if !fields.is_empty() => Type::Function {
                    params: fields.clone(),
                    ret: Box::new(obj_ty.clone()),
                },
                Some(_) => obj_ty.clone(),
                None => {
                    let name = self.resolve_name(member);
                    self.diagnostics.push(
                        Diagnostic::error(format!("`{}` has no variant `{name}`", self.describe(&obj_ty)))
                            .with_label(span, "unknown variant"),
                    );
                    Type::Error
                }
            },
            Type::Model { fields, methods, .. } => {
                if let Some((_, field_ty)) = fields.iter().find(|(name, _)| *name == member) {
                    return field_ty.clone();
                }
                if let Some((_, method_ty)) = methods.iter().find(|(name, _)| *name == member) {
                    return method_ty.clone();
                }
                // The tensors an `@adapter` adds to a model (`lora_A_<site>`,
                // `lora_B_<site>`, `ia3_scale_<site>`, `gate_<site>`) are not
                // declared fields, so they have no entry above; they are
                // tensors all the same. Left untyped, `m.lora_A_... .sum()`
                // was an expression of unknown type and `print` wrote its
                // handle as an integer.
                #[cfg(feature = "experimental-wrga")]
                if crate::wrga::is_adapter_tensor_name(&self.resolve_name(member)) {
                    return Type::Tensor {
                        shape: crate::types::Shape::unknown(),
                        dtype: crate::types::DType::Unknown,
                        device: crate::types::Device::Unknown,
                    };
                }
                // Models have many dynamic attributes, be lenient
                Type::Unknown
            }
            Type::Tensor { .. } => {
                // Tensors have built-in attributes
                let name = self.resolve_name(member);
                match name.as_str() {
                    "shape" => Type::List(Box::new(Type::Int)),
                    "ndim" => Type::Int,
                    "dtype" | "device" => Type::Unknown,
                    "T" => Self::transposed_type(&obj_ty),
                    "sum" => Type::Function {
                        params: vec![],
                        ret: Box::new(Type::Tensor {
                            shape: crate::types::Shape::unknown(),
                            dtype: crate::types::DType::Unknown,
                            device: crate::types::Device::Unknown,
                        }),
                    },
                    "mean" => Type::Function {
                        params: vec![],
                        ret: Box::new(Type::Tensor {
                            shape: crate::types::Shape::unknown(),
                            dtype: crate::types::DType::Unknown,
                            device: crate::types::Device::Unknown,
                        }),
                    },
                    "reshape" => Type::Function {
                        params: vec![Type::List(Box::new(Type::Int))],
                        ret: Box::new(obj_ty.clone()),
                    },
                    "transpose" => Type::Function {
                        params: vec![Type::Int, Type::Int],
                        ret: Box::new(obj_ty.clone()),
                    },
                    // ── Rest of the shape/view method family (roadmap item 1
                    // residual, 2026-07-28). ──
                    //
                    // These were absent, so a call on any of them fell to the
                    // `_ => Type::Unknown` arm below and every LATER link of a
                    // method chain was typed Unknown. An Unknown-typed chain
                    // link is invisible to codegen ownership tracking
                    // (`track_owned_tensor_expr_result` filters on the result
                    // type), so the link's handle stranded — measured 4 GPU
                    // blocks per `GroupedQueryAttention::forward` call, 2 per
                    // `expand(..).contiguous().reshape(..)` chain: the expand
                    // view pinning the RoPE output block, plus the contiguous
                    // materialisation itself.
                    //
                    // Arity mirrors the codegen dispatch arms in
                    // `compile_tensor_method_call` (nsl-codegen/src/expr/
                    // advanced.rs), which reject other counts at compile time.
                    //
                    // `contiguous` and `cumsum` preserve shape, dtype and
                    // device exactly, so they return the receiver's own type —
                    // same convention as `reshape`/`transpose` above.
                    "contiguous" => Type::Function {
                        params: vec![],
                        ret: Box::new(obj_ty.clone()),
                    },
                    "cumsum" => Type::Function {
                        params: vec![Type::Int],
                        ret: Box::new(obj_ty.clone()),
                    },
                    // Shape-changing: the result is tensor-like with the
                    // receiver's dtype/device but an unknown shape. (`expand`
                    // gets its exact target shape at the call site — the
                    // "Tensor method shape inference" block in `check_call` —
                    // exactly as `reshape` does.) For Param/Buffer receivers,
                    // fall back to the receiver type whole, preserving the
                    // wrapper as `reshape` has always done.
                    "expand" => Type::Function {
                        params: vec![Type::List(Box::new(Type::Int))],
                        ret: Box::new(Self::view_result_type(&obj_ty)),
                    },
                    "unsqueeze" => Type::Function {
                        params: vec![Type::Int],
                        ret: Box::new(Self::view_result_type(&obj_ty)),
                    },
                    "squeeze" => Type::Function {
                        params: vec![Type::Unknown],
                        ret: Box::new(Self::view_result_type(&obj_ty)),
                    },
                    "select" => Type::Function {
                        params: vec![Type::Int, Type::Int],
                        ret: Box::new(Self::view_result_type(&obj_ty)),
                    },
                    "slice" => Type::Function {
                        params: vec![Type::Int, Type::Int, Type::Int],
                        ret: Box::new(Self::view_result_type(&obj_ty)),
                    },
                    "clone" => Type::Function {
                        params: vec![],
                        ret: Box::new(obj_ty.clone()),
                    },
                    "item" => Type::Function {
                        params: vec![],
                        ret: Box::new(Type::Float),
                    },
                    "to" => Type::Function {
                        params: vec![Type::Int],
                        ret: Box::new(Type::Tensor {
                            shape: crate::types::Shape::unknown(),
                            dtype: crate::types::DType::Unknown,
                            device: crate::types::Device::Unknown,
                        }),
                    },
                    _ => Type::Unknown,    // tensor methods
                }
            }
            Type::Str => {
                let name = self.resolve_name(member);
                match name.as_str() {
                    // String methods that return strings
                    "upper" | "lower" | "strip" | "replace" | "join" => Type::Function {
                        params: vec![Type::Unknown],
                        ret: Box::new(Type::Str),
                    },
                    // String methods that return lists
                    "split" => Type::Function {
                        params: vec![Type::Unknown],
                        ret: Box::new(Type::List(Box::new(Type::Str))),
                    },
                    // String methods that return int
                    "find" => Type::Function {
                        params: vec![Type::Unknown],
                        ret: Box::new(Type::Int),
                    },
                    // String methods that return bool
                    "startswith" | "endswith" | "contains" => Type::Function {
                        params: vec![Type::Unknown],
                        ret: Box::new(Type::Bool),
                    },
                    _ => Type::Unknown,
                }
            }
            Type::List(_) => {
                let name = self.resolve_name(member);
                match name.as_str() {
                    "append" | "push" => Type::Function {
                        params: vec![Type::Unknown],
                        ret: Box::new(Type::Void),
                    },
                    "len" => Type::Function {
                        params: vec![],
                        ret: Box::new(Type::Int),
                    },
                    _ => Type::Unknown,
                }
            }
            // Dict member access: batch.input_ids → returns the value type
            Type::Dict(_key, val) => *val.clone(),
            Type::Error => Type::Error,
            Type::Unknown => Type::Unknown,
            _ => Type::Unknown,
        }
    }
}

/// A bool or a number, borrowed or not.
fn is_number(ty: &Type) -> bool {
    matches!(ty.strip_borrow(), Type::Bool) || dtype_rank(ty).0 > 0
}

/// A type none of whose values is a number or a tensor.
fn never_a_number(ty: &Type) -> bool {
    matches!(
        ty.strip_borrow(),
        Type::Str
            | Type::Void
            | Type::NoneType
            | Type::List(_)
            | Type::Dict(..)
            | Type::Tuple(_)
            | Type::Struct { .. }
            | Type::Model { .. }
            | Type::Function { .. }
            | Type::Module { .. }
            | Type::FixedModelArray { .. }
            | Type::FixedTensorArray { .. }
            | Type::QuantizedTensor
    )
}

/// The source spelling of a binary operator, for diagnostics.
pub(crate) fn binop_symbol(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::FloorDiv => "//",
        BinOp::Mod => "%",
        BinOp::Pow => "**",
        BinOp::MatMul => "@",
        BinOp::Eq => "==",
        BinOp::NotEq => "!=",
        BinOp::Lt => "<",
        BinOp::Gt => ">",
        BinOp::LtEq => "<=",
        BinOp::GtEq => ">=",
        BinOp::And => "and",
        BinOp::Or => "or",
        BinOp::Is => "is",
        BinOp::In => "in",
        BinOp::BitOr => "|",
        BinOp::BitAnd => "&",
    }
}

/// Whether a tensor annotated `d` has that dtype in memory: the runtime has a
/// tag for it (`nsl_abi::wire::dtype`).
pub(crate) fn stored_at_run_time(d: DType) -> bool {
    matches!(
        d,
        DType::F64
            | DType::F32
            | DType::Fp16
            | DType::Bf16
            | DType::Fp8E4m3
            | DType::Fp8E5m2
            | DType::Int8
            | DType::Int32
    )
}

/// The label of a dtype-mismatch error: the `.to()` conversions that exist
/// between `a` and `b` (codegen converts to f64, f32, fp16 and bf16 only).
pub(crate) fn conversion_hint(a: DType, b: DType) -> String {
    let convertible = |d: DType| matches!(d, DType::F64 | DType::F32 | DType::Fp16 | DType::Bf16);
    let to: Vec<String> = [a, b]
        .into_iter()
        .filter(|d| convertible(*d))
        .map(|d| format!("`.to({})`", display_dtype(&d)))
        .collect();
    match to.as_slice() {
        [] => format!("NSL has no conversion between {} and {}", display_dtype(&a), display_dtype(&b)),
        [one] => format!("convert the other operand: {one}"),
        [x, y] => format!("convert one operand: {x} or {y}"),
        _ => unreachable!("two dtypes give at most two conversions"),
    }
}

/// The shape of `sum`, `mean` or `reduce_max` of a tensor of `shape`, called
/// with `args`: `(tensor)` reduces every axis, `(tensor, dim, keepdim)` one.
/// Unknown when it depends on a value that is not written out in the call.
fn reduced_shape(arena: &AstArena, shape: &Shape, args: &[Arg]) -> Shape {
    let [_, dim, keepdim] = args else {
        return Shape::unknown();
    };
    let axis = match *arena.expr_kind(dim.value) {
        ExprKind::IntLiteral(n) => usize::try_from(n).ok(),
        ExprKind::UnaryOp { op: UnaryOp::Neg, operand } => match *arena.expr_kind(operand) {
            // Counted from the end.
            ExprKind::IntLiteral(n) => {
                usize::try_from(n).ok().and_then(|n| shape.rank().checked_sub(n))
            }
            _ => None,
        },
        _ => None,
    };
    let keep = match *arena.expr_kind(keepdim.value) {
        ExprKind::BoolLiteral(keep) => Some(keep),
        ExprKind::IntLiteral(n) => Some(n != 0),
        _ => None,
    };
    let (Some(axis), Some(keep)) = (axis.filter(|&axis| axis < shape.rank()), keep) else {
        return Shape::unknown();
    };
    let mut dims = shape.dims.clone();
    if keep {
        dims[axis] = Dim::Concrete(1);
    } else {
        dims.remove(axis);
    }
    Shape { dims }
}
