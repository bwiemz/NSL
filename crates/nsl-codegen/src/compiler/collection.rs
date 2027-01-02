use std::collections::HashMap;

use cranelift_codegen::ir::types as cl_types;

use nsl_ast::decl::ModelMember;
use nsl_ast::expr::ExprKind;
use nsl_ast::stmt::StmtKind;
use nsl_ast::types::TypeExprKind;
use nsl_ast::{AstArena, ExprId, StmtId, TypeExprId};
use nsl_semantic::types::Type;

use super::Compiler;
use crate::context::FieldKind;
use crate::context::StructField;
use crate::context::StructLayout;
use crate::error::CodegenError;
use crate::types::nsl_type_to_cl;

/// The kind of a field declared with the annotation `ty`, by the meaning the
/// semantic resolver (`nsl_semantic::resolve::TypeResolver::resolve`) gives
/// it: the tensor family by its type constructor or bare builtin name
/// (`Tensor`/`Param`/`Buffer`), the scalar builtins by name, and any other
/// name (a model, struct or enum) as something to descend into.
///
/// A declaration that can hold a tensor without saying which kind
/// (`_`, `Optional<Tensor>`, `Tensor | int`) stays a tensor: that is what
/// every `I64` slot was taken for before kinds existed, so it changes nothing.
pub(crate) fn field_kind_of_annotation(
    arena: &AstArena,
    ty: TypeExprId,
    resolve: &dyn Fn(nsl_ast::Symbol) -> String,
) -> FieldKind {
    match *arena.type_kind(ty) {
        TypeExprKind::Tensor { .. } => FieldKind::Tensor,
        TypeExprKind::FixedArray { .. } => FieldKind::Nested,
        TypeExprKind::Borrow(inner) => field_kind_of_annotation(arena, inner, resolve),
        TypeExprKind::Named(sym) => match resolve(sym).as_str() {
            "Tensor" => FieldKind::Tensor,
            name if is_scalar_builtin_type_name(name) => FieldKind::Scalar,
            _ => FieldKind::Nested,
        },
        TypeExprKind::Wildcard => FieldKind::Tensor,
        // `resolve_generic`'s builtins; any other name is a user generic
        // struct or model (`Foo<T>`).
        TypeExprKind::Generic { name, args } => match resolve(name).as_str() {
            "Optional" => arena
                .types(args)
                .first()
                .map_or(FieldKind::Scalar, |&inner| field_kind_of_annotation(arena, inner, resolve)),
            "list" | "List" | "dict" | "Dict" => FieldKind::Scalar,
            _ => FieldKind::Nested,
        },
        TypeExprKind::Tuple(_) | TypeExprKind::Function { .. } => FieldKind::Scalar,
    }
}

/// [`field_kind_of_annotation`] for a type the checker already resolved.
pub(crate) fn field_kind_of_type(ty: &Type) -> FieldKind {
    match ty {
        Type::Tensor { .. } | Type::QuantizedTensor => FieldKind::Tensor,
        Type::Model { .. }
        | Type::Struct { .. }
        | Type::FixedModelArray { .. }
        | Type::FixedTensorArray { .. } => FieldKind::Nested,
        Type::Borrow(inner) | Type::Optional(inner) => field_kind_of_type(inner),
        // Undetermined: as before kinds, a pointer-sized slot is a tensor.
        Type::Unknown | Type::Error => FieldKind::Tensor,
        _ => FieldKind::Scalar,
    }
}

/// The scalar type names `nsl_semantic::resolve` resolves without a scope
/// lookup (`resolve_named`): never a tensor, never something to descend into.
fn is_scalar_builtin_type_name(name: &str) -> bool {
    matches!(
        name,
        "int" | "float" | "bool" | "str" | "void" | "f32" | "f64" | "fp16" | "bf16" | "fp8_e4m3"
            | "fp8_e5m2" | "int8" | "int16" | "int32" | "int64" | "i8" | "i16" | "i32" | "i64"
            | "int4" | "uint8"
    )
}

impl Compiler<'_> {
    // ── Pass 0: Collect string literals ─────────────────────────────

    pub fn collect_strings(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        for &stmt in stmts {
            self.collect_strings_in_stmt(stmt)?;
        }
        Ok(())
    }

    fn collect_strings_in_stmt(&mut self, stmt: StmtId) -> Result<(), CodegenError> {
        match self.arena.stmt_kind(stmt).clone() {
            StmtKind::VarDecl {
                value: Some(expr), ..
            } => self.collect_strings_in_expr(expr),
            StmtKind::FnDef(fn_def) => {
                for s in self.arena.stmts(fn_def.body.stmts).to_vec() {
                    self.collect_strings_in_stmt(s)?;
                }
                Ok(())
            }
            StmtKind::If {
                condition,
                then_block,
                elif_clauses,
                else_block,
            } => {
                self.collect_strings_in_expr(condition)?;
                for s in self.arena.stmts(then_block.stmts).to_vec() {
                    self.collect_strings_in_stmt(s)?;
                }
                for (cond, block) in self.arena.elifs(elif_clauses).to_vec() {
                    self.collect_strings_in_expr(cond)?;
                    for s in self.arena.stmts(block.stmts).to_vec() {
                        self.collect_strings_in_stmt(s)?;
                    }
                }
                if let Some(block) = else_block {
                    for s in self.arena.stmts(block.stmts).to_vec() {
                        self.collect_strings_in_stmt(s)?;
                    }
                }
                Ok(())
            }
            StmtKind::For { iterable, body, .. } => {
                self.collect_strings_in_expr(iterable)?;
                for s in self.arena.stmts(body.stmts).to_vec() {
                    self.collect_strings_in_stmt(s)?;
                }
                Ok(())
            }
            StmtKind::While { condition, body } => {
                self.collect_strings_in_expr(condition)?;
                for s in self.arena.stmts(body.stmts).to_vec() {
                    self.collect_strings_in_stmt(s)?;
                }
                Ok(())
            }
            StmtKind::WhileLet { expr, body, .. } => {
                self.collect_strings_in_expr(expr)?;
                for s in self.arena.stmts(body.stmts).to_vec() {
                    self.collect_strings_in_stmt(s)?;
                }
                Ok(())
            }
            StmtKind::Match { subject, arms } => {
                self.collect_strings_in_expr(subject)?;
                for arm in self.arena.match_arms(arms).to_vec() {
                    if let nsl_ast::pattern::PatternKind::Literal(lit) = *self.arena.pattern_kind(arm.pattern) {
                        self.collect_strings_in_expr(lit)?;
                    }
                    for s in self.arena.stmts(arm.body.stmts).to_vec() {
                        self.collect_strings_in_stmt(s)?;
                    }
                }
                Ok(())
            }
            StmtKind::ModelDef(md) => {
                for member in self.arena.model_members(md.members).to_vec() {
                    match member {
                        ModelMember::LayerDecl {
                            init: Some(expr), ..
                        } => {
                            self.collect_strings_in_expr(expr)?;
                        }
                        ModelMember::Method(fn_def, _decos) => {
                            for s in self.arena.stmts(fn_def.body.stmts).to_vec() {
                                self.collect_strings_in_stmt(s)?;
                            }
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
            StmtKind::Decorated { stmt, .. } => self.collect_strings_in_stmt(stmt),
            StmtKind::Return(Some(expr)) => self.collect_strings_in_expr(expr),
            StmtKind::Assign { value, .. } => self.collect_strings_in_expr(value),
            StmtKind::Expr(expr) => self.collect_strings_in_expr(expr),
            StmtKind::GradBlock(grad) => {
                self.collect_strings_in_expr(grad.targets)?;
                for s in self.arena.stmts(grad.body.stmts).to_vec() {
                    self.collect_strings_in_stmt(s)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn collect_strings_in_expr(&mut self, expr: ExprId) -> Result<(), CodegenError> {
        match self.arena.expr_kind(expr).clone() {
            ExprKind::StringLiteral(sid) => {
                let s = self.arena.str(sid).to_owned();
                self.intern_string(&s)?;
                Ok(())
            }
            ExprKind::FString(parts) => {
                for part in self.arena.fstring_parts(parts).to_vec() {
                    match part {
                        nsl_ast::expr::FStringPart::Text(sid)
                        | nsl_ast::expr::FStringPart::Spec(sid) => {
                            let s = self.arena.str(sid).to_owned();
                            self.intern_string(&s)?;
                        }
                        nsl_ast::expr::FStringPart::Expr(e) => {
                            self.collect_strings_in_expr(e)?;
                        }
                    }
                }
                Ok(())
            }
            ExprKind::BinaryOp { left, right, .. } | ExprKind::Pipe { left, right } => {
                self.collect_strings_in_expr(left)?;
                self.collect_strings_in_expr(right)
            }
            ExprKind::UnaryOp { operand, .. } => self.collect_strings_in_expr(operand),
            ExprKind::Call { callee, args } => {
                self.collect_strings_in_expr(callee)?;
                for arg in self.arena.args(args).to_vec() {
                    self.collect_strings_in_expr(arg.value)?;
                }
                Ok(())
            }
            ExprKind::ListLiteral(elems) => {
                for e in self.arena.exprs(elems).to_vec() {
                    self.collect_strings_in_expr(e)?;
                }
                Ok(())
            }
            ExprKind::MemberAccess { object, .. } | ExprKind::Paren(object) => {
                self.collect_strings_in_expr(object)
            }
            ExprKind::BlockExpr(block) => {
                for stmt in self.arena.stmts(block.stmts).to_vec() {
                    self.collect_strings_in_stmt(stmt)?;
                }
                Ok(())
            }
            ExprKind::IfExpr {
                condition,
                then_expr,
                else_expr,
            } => {
                self.collect_strings_in_expr(condition)?;
                self.collect_strings_in_expr(then_expr)?;
                self.collect_strings_in_expr(else_expr)
            }
            ExprKind::Subscript { object, index } => {
                self.collect_strings_in_expr(object)?;
                let mut sub_exprs = Vec::new();
                fn collect_sub(arena: &nsl_ast::AstArena, sub: nsl_ast::SubscriptId, out: &mut Vec<nsl_ast::ExprId>) {
                    match *arena.subscript(sub) {
                        nsl_ast::expr::SubscriptKind::Index(e) => out.push(e),
                        nsl_ast::expr::SubscriptKind::Slice { lower, upper, step } => {
                            out.extend([lower, upper, step].into_iter().flatten());
                        }
                        nsl_ast::expr::SubscriptKind::MultiDim(parts) => {
                            for &p in arena.subscript_slice(parts) {
                                collect_sub(arena, p, out);
                            }
                        }
                    }
                }
                collect_sub(&self.arena, index, &mut sub_exprs);
                for e in sub_exprs {
                    self.collect_strings_in_expr(e)?;
                }
                Ok(())
            }
            ExprKind::ListComp {
                element,
                generators,
            } => {
                self.collect_strings_in_expr(element)?;
                for generator in self.arena.comp_gens(generators).to_vec() {
                    self.collect_strings_in_expr(generator.iterable)?;
                    for cond in self.arena.exprs(generator.conditions).to_vec() {
                        self.collect_strings_in_expr(cond)?;
                    }
                }
                Ok(())
            }
            ExprKind::DictLiteral(pairs) => {
                for (k, v) in self.arena.pair_exprs(pairs).to_vec() {
                    match *self.arena.expr_kind(k) {
                        ExprKind::Ident(sym) => {
                            let name = self.resolve_sym(sym).to_string();
                            self.intern_string(&name)?;
                        }
                        _ => {
                            self.collect_strings_in_expr(k)?;
                        }
                    }
                    self.collect_strings_in_expr(v)?;
                }
                Ok(())
            }
            ExprKind::TupleLiteral(elems) => {
                for e in self.arena.exprs(elems).to_vec() {
                    self.collect_strings_in_expr(e)?;
                }
                Ok(())
            }
            ExprKind::Lambda { body, .. } => self.collect_strings_in_expr(body),
            ExprKind::Range { start, end, .. } => {
                if let Some(s) = start {
                    self.collect_strings_in_expr(s)?;
                }
                if let Some(e) = end {
                    self.collect_strings_in_expr(e)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    // ── Pass 0.5a: Collect enum definitions ─────────────────────────

    pub fn collect_enums(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        for &stmt in stmts {
            if let StmtKind::EnumDef(ref ed) = *self.arena.stmt_kind(stmt) {
                let enum_name = self.resolve_sym(ed.name).to_string();
                let mut variants = Vec::new();
                for (i, variant) in self.arena.enum_variants(ed.variants).iter().enumerate() {
                    let variant_name = self.resolve_sym(variant.name).to_string();
                    let tag = i as i64;
                    // Store qualified name (always unique)
                    let qualified = format!("{}.{}", enum_name, variant_name);
                    self.types.enum_variants.insert(qualified, tag);
                    // Store bare name (may collide, last-write-wins for unqualified use)
                    self.types.enum_variants.insert(variant_name.clone(), tag);
                    variants.push((variant_name, tag));
                }
                self.types.enum_defs.insert(enum_name, variants);
            }
        }
        Ok(())
    }

    // ── Pass 0.5a': Collect module-level compile-time constants ─────

    /// Record every top-level `const NAME = <expr>` whose value folds to a
    /// literal: a literal, a negation, `+ - * / // %` of such values, or an
    /// earlier constant. `/` of two integers is true division, as the checker
    /// types it. A `const` whose value does not fold (a tensor, a call) is
    /// left out: it stays a variable of `main` only.
    pub fn collect_module_consts(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        for &stmt in stmts {
            let StmtKind::VarDecl { is_const, pattern, value, .. } = *self.arena.stmt_kind(stmt) else {
                continue;
            };
            let nsl_ast::pattern::PatternKind::Ident(sym) = *self.arena.pattern_kind(pattern) else {
                continue;
            };
            let stmt_span = self.arena.stmt_span(stmt);
            self.types
                .module_bindings
                .entry((stmt_span.file_id, sym))
                .or_insert(stmt_span.start);
            if is_const
                && let Some(value) = value
                && let Some(v) = self.fold_module_const(value)
            {
                self.types.module_consts.insert(sym, v);
            }
        }
        Ok(())
    }

    fn fold_module_const(&self, expr: ExprId) -> Option<crate::compiler::ModuleConst> {
        use crate::compiler::ModuleConst as C;
        use nsl_ast::operator::{BinOp, UnaryOp};
        match *self.arena.expr_kind(expr) {
            ExprKind::IntLiteral(v) => Some(C::Int(v)),
            ExprKind::FloatLiteral(v) => Some(C::Float(v)),
            ExprKind::BoolLiteral(v) => Some(C::Bool(v)),
            ExprKind::StringLiteral(v) => Some(C::Str(self.arena.str(v).to_owned())),
            ExprKind::Ident(sym) => self.types.module_consts.get(&sym).cloned(),
            ExprKind::Paren(inner) => self.fold_module_const(inner),
            ExprKind::UnaryOp { op: UnaryOp::Neg, operand } => match self.fold_module_const(operand)? {
                C::Int(v) => v.checked_neg().map(C::Int),
                C::Float(v) => Some(C::Float(-v)),
                _ => None,
            },
            ExprKind::BinaryOp { left, op, right } => {
                let (l, r) = (self.fold_module_const(left)?, self.fold_module_const(right)?);
                match (l, r) {
                    (C::Int(a), C::Int(b)) => match op {
                        BinOp::Add => a.checked_add(b).map(C::Int),
                        BinOp::Sub => a.checked_sub(b).map(C::Int),
                        BinOp::Mul => a.checked_mul(b).map(C::Int),
                        BinOp::Div if b != 0 => Some(C::Float(a as f64 / b as f64)),
                        // Python's: the quotient rounds toward -inf and
                        // the remainder takes the divisor's sign, as the
                        // emitted `//` and `%` do.
                        BinOp::FloorDiv if b != 0 => {
                            let q = a.checked_div(b)?;
                            Some(C::Int(if a % b != 0 && ((a < 0) != (b < 0)) { q - 1 } else { q }))
                        }
                        BinOp::Mod if b != 0 => {
                            let r = a.checked_rem(b)?;
                            Some(C::Int(if r != 0 && ((r < 0) != (b < 0)) { r + b } else { r }))
                        }
                        _ => None,
                    },
                    (l, r) => {
                        let as_f = |c: C| match c {
                            C::Int(v) => Some(v as f64),
                            C::Float(v) => Some(v),
                            _ => None,
                        };
                        let (a, b) = (as_f(l)?, as_f(r)?);
                        match op {
                            BinOp::Add => Some(C::Float(a + b)),
                            BinOp::Sub => Some(C::Float(a - b)),
                            BinOp::Mul => Some(C::Float(a * b)),
                            BinOp::Div => Some(C::Float(a / b)),
                            _ => None,
                        }
                    }
                }
            }
            _ => None,
        }
    }

    /// Look up an enum variant by name and return its integer tag.
    /// Accepts both bare names ("Red") and qualified names ("Color.Red").
    pub fn lookup_enum_variant_tag(&self, name: &str) -> Option<i64> {
        self.types.enum_variants.get(name).copied()
    }

    /// Look up with qualified enum name (EnumName.VariantName).
    pub fn lookup_qualified_variant(&self, enum_name: &str, variant_name: &str) -> Option<i64> {
        let qualified = format!("{}.{}", enum_name, variant_name);
        self.types.enum_variants.get(&qualified).copied()
    }

    // ── Pass 0.5b: Collect struct definitions ─────────────────────────

    pub fn collect_structs(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        for &stmt in stmts {
            if let StmtKind::StructDef(ref sd) = *self.arena.stmt_kind(stmt) {
                let name = self.resolve_sym(sd.name).to_string();
                let mut fields = Vec::new();
                let mut offset = 0usize;

                let struct_type = self.node_type(self.arena.stmt_id(stmt)).clone();
                if let Type::Struct {
                    fields: type_fields,
                    ..
                } = &struct_type
                {
                    for (field_sym, field_type) in type_fields {
                        let field_name = self.resolve_sym(*field_sym).to_string();
                        let cl_type = nsl_type_to_cl(field_type);
                        let size = cl_type.bytes() as usize;
                        let align = size.max(1);
                        offset = (offset + align - 1) & !(align - 1);
                        fields.push(StructField {
                            name: field_name,
                            cl_type,
                            offset,
                            kind: field_kind_of_type(field_type),
                            may_be_unset: matches!(field_type, Type::Optional(_)),
                        });
                        offset += size;
                    }
                } else {
                    for field in self.arena.struct_fields(sd.fields) {
                        let field_name = self.resolve_sym(field.name).to_string();
                        let cl_type = match *self.arena.type_kind(field.type_ann) {
                            TypeExprKind::Named(sym) => self.resolve_type_name_to_cl(sym),
                            _ => cl_types::I64,
                        };
                        let size = cl_type.bytes() as usize;
                        let align = size.max(1);
                        offset = (offset + align - 1) & !(align - 1);
                        let kind = field_kind_of_annotation(&self.arena, field.type_ann, &|s| {
                            self.resolve_sym(s).to_string()
                        });
                        let may_be_unset = matches!(
                            *self.arena.type_kind(field.type_ann),
                            TypeExprKind::Generic { name, .. } if self.resolve_sym(name) == "Optional"
                        );
                        fields.push(StructField {
                            name: field_name,
                            cl_type,
                            offset,
                            kind,
                            may_be_unset,
                        });
                        offset += size;
                    }
                }

                self.types.struct_layouts.insert(
                    name.clone(),
                    StructLayout {
                        name,
                        fields,
                        total_size: offset,
                        adapter_sidetable_offset: None,
                    },
                );
            }
        }
        // Register prelude error structs (`Error`, `ValueError`, etc.) so
        // constructor calls like `ValueError("...")` and `.message` field
        // accesses compile when not explicitly declared in user source.
        for err_name in [
            "Error",
            "IoError",
            "ShapeMismatch",
            "ParseError",
            "KeyError",
            "ValueError",
            "RuntimeError",
            "GradError",
            "DeviceError",
        ] {
            self.types
                .struct_layouts
                .entry(err_name.to_string())
                .or_insert_with(|| StructLayout {
                    name: err_name.to_string(),
                    fields: vec![StructField {
                        name: "message".to_string(),
                        cl_type: cl_types::I64,
                        offset: 0,
                        kind: FieldKind::Scalar,
                        may_be_unset: false,
                    }],
                    total_size: 8,
                    adapter_sidetable_offset: None,
                });
        }
        Ok(())
    }

    // ── Pass 0.5c: Collect model definitions ─────────────────────────

    pub fn collect_models(&mut self, stmts: &[StmtId]) -> Result<(), CodegenError> {
        for &stmt in stmts {
            let model_def = match *self.arena.stmt_kind(stmt) {
                StmtKind::ModelDef(ref md) => Some(md.clone()),
                StmtKind::Decorated { stmt: inner, .. } => match *self.arena.stmt_kind(inner) {
                    StmtKind::ModelDef(ref md) => Some(md.clone()),
                    _ => None,
                },
                _ => None,
            };

            if let Some(md) = model_def {
                let name = self.resolve_sym(md.name).to_string();
                self.models.model_arenas.remove(&name);
                let mut fields = Vec::new();
                let mut offset = 0usize;
                let mut field_type_map: HashMap<String, String> = HashMap::new();
                let containers =
                    crate::container_fields(&self.arena, &md, &|s| self.resolve_sym(s).to_string());
                self.models.model_container_fields.insert(name.clone(), containers);

                // Extract fields from AST LayerDecl members (type_map may not have stmt types)
                for member in self.arena.model_members(md.members).to_vec() {
                    if let nsl_ast::decl::ModelMember::LayerDecl {
                        modifier,
                        name: field_sym,
                        type_ann,
                        init,
                        ..
                    } = member
                    {
                        let field_name = self.resolve_sym(field_sym).to_string();
                        if modifier == nsl_ast::decl::FieldModifier::Buffer {
                            self.models
                                .model_buffer_fields
                                .insert((name.clone(), field_name.clone()));
                        }
                        let may_be_unset = init.is_none_or(|init| {
                            matches!(*self.arena.expr_kind(init), nsl_ast::expr::ExprKind::NoneLiteral)
                                || matches!(self.node_type(self.arena.expr_id(init)), Type::Optional(_))
                        }) || matches!(
                            *self.arena.type_kind(type_ann),
                            nsl_ast::types::TypeExprKind::Generic { name, .. }
                                if self.resolve_sym(name) == "Optional"
                        );
                        if let nsl_ast::types::TypeExprKind::Named(type_sym) = *self.arena.type_kind(type_ann) {
                            let tname = self.resolve_sym(type_sym).to_string();
                            if tname == "Tensor" {
                                let mut derived_dims = false;
                                if let Some(init_expr) = init
                                    && let Some(shape) =
                                        extract_shape_from_tensor_init(&self.arena, init_expr, &|s| {
                                            self.resolve_sym(s).to_string()
                                        })
                                {
                                    if shape.len() == 2 {
                                        let type_str = format!(
                                            "Tensor<[{}, {}], f32>",
                                            shape[0], shape[1]
                                        );
                                        self.models
                                            .model_tensor_field_shapes
                                            .entry(name.clone())
                                            .or_default()
                                            .insert(field_name.clone(), type_str);
                                    }
                                    if !shape.is_empty() {
                                        self.models
                                            .model_field_ranks
                                            .entry(name.clone())
                                            .or_default()
                                            .insert(field_name.clone(), shape.len());
                                        self.models
                                            .model_field_dims
                                            .entry(name.clone())
                                            .or_default()
                                            .insert(field_name.clone(), shape.clone());
                                        derived_dims = true;
                                    }
                                }
                                if !derived_dims {
                                    self.models
                                        .tensor_fields_without_dims
                                        .insert(field_name.clone());
                                }
                            }
                        }

                        if let nsl_ast::types::TypeExprKind::Tensor { shape, .. } =
                            *self.arena.type_kind(type_ann)
                            && !self.arena.dims(shape).is_empty()
                        {
                            self.models
                                .model_field_ranks
                                .entry(name.clone())
                                .or_default()
                                .entry(field_name.clone())
                                .or_insert(self.arena.dims(shape).len());
                        }

                        // Check if this is a FixedArray type
                        if let nsl_ast::types::TypeExprKind::FixedArray { element_type, size } =
                            *self.arena.type_kind(type_ann)
                        {
                            let align = 8usize;
                            offset = (offset + align - 1) & !(align - 1);
                            // Store a single StructField pointing to the base of the array
                            fields.push(StructField {
                                name: field_name.clone(),
                                cl_type: cl_types::I64,
                                offset,
                                kind: FieldKind::Nested,
                                may_be_unset,
                            });
                            offset += (size as usize) * 8;

                            // Record array marker in field_type_map
                            if let nsl_ast::types::TypeExprKind::Named(elem_sym) =
                                *self.arena.type_kind(element_type)
                            {
                                let elem_name = self.resolve_sym(elem_sym).to_string();
                                field_type_map
                                    .insert(field_name, format!("[{};{}]", elem_name, size));
                            }
                            continue;
                        }

                        let cl_type = match *self.arena.type_kind(type_ann) {
                            nsl_ast::types::TypeExprKind::Named(sym) => {
                                self.resolve_type_name_to_cl(sym)
                            }
                            _ => cl_types::I64,
                        };
                        let size = cl_type.bytes() as usize;
                        let align = size.max(1);
                        offset = (offset + align - 1) & !(align - 1);
                        let kind = match modifier {
                            nsl_ast::decl::FieldModifier::Buffer => FieldKind::Buffer,
                            _ => field_kind_of_annotation(&self.arena, type_ann, &|s| {
                                self.resolve_sym(s).to_string()
                            }),
                        };
                        fields.push(StructField {
                            name: field_name.clone(),
                            cl_type,
                            offset,
                            kind,
                            may_be_unset,
                        });
                        offset += size;

                        if let nsl_ast::types::TypeExprKind::Named(type_sym) = *self.arena.type_kind(type_ann) {
                            let type_name = self.resolve_sym(type_sym).to_string();
                            let is_builtin_named = matches!(
                                type_name.as_str(),
                                "Tensor" | "int" | "float" | "bool" | "str"
                            );
                            if !is_builtin_named {
                                field_type_map.insert(field_name, type_name);
                            }
                        }
                    }
                }

                // Check for layer decorators on members
                for member in self.arena.model_members(md.members).to_vec() {
                    if let nsl_ast::decl::ModelMember::LayerDecl {
                        name: field_sym,
                        decorators,
                        ..
                    } = member
                    {
                        for deco in self.arena.decorators(decorators).to_vec() {
                            let deco_name = self.arena.symbols(deco.name).to_vec();
                            #[cfg(feature = "experimental-cpdt")]
                            if deco_name.len() == 1 && self.resolve_sym(deco_name[0]) == "moe" {
                                let extracted = crate::moe::extract_moe_decorator(
                                    &self.arena,
                                    std::slice::from_ref(&deco),
                                    &|sym| self.resolve_sym(sym),
                                )
                                .map_err(crate::error::CodegenError::new)?;
                                if let Some(info) = extracted {
                                    let model_name = self.resolve_sym(md.name).to_string();
                                    let layer_name_str = self.resolve_sym(field_sym).to_string();
                                    let layer_key = format!("{}.{}", model_name, layer_name_str);
                                    self.features.moe_configs.insert(layer_key, info);
                                }
                            }
                            if deco_name.len() == 1 && self.resolve_sym(deco_name[0]) == "param_role"
                            {
                                let role = deco
                                    .args
                                    .and_then(|args| self.arena.args(args).first().copied())
                                    .and_then(|a| match *self.arena.expr_kind(a.value) {
                                        nsl_ast::expr::ExprKind::StringLiteral(s) => {
                                            Some(self.arena.str(s).to_owned())
                                        }
                                        _ => None,
                                    })
                                    .ok_or_else(|| {
                                        crate::error::CodegenError::new(
                                            "@param_role requires a string argument: \
                                             @param_role(\"embedding\"), \
                                             @param_role(\"head\"), or \
                                             @param_role(\"hidden\")",
                                        )
                                    })?;
                                if !matches!(role.as_str(), "embedding" | "head" | "hidden") {
                                    return Err(crate::error::CodegenError::new(format!(
                                        "@param_role(\"{role}\") is not a recognized \
                                         parameter role; expected \"embedding\", \
                                         \"head\", or \"hidden\""
                                    )));
                                }
                                let model_name = self.resolve_sym(md.name).to_string();
                                let layer_name_str = self.resolve_sym(field_sym).to_string();
                                self.models
                                    .model_field_roles
                                    .entry(model_name)
                                    .or_default()
                                    .insert(layer_name_str, role);
                            }
                            // M34: @context_parallel decorator extraction
                            #[cfg(feature = "experimental-cpdt")]
                            if deco_name.len() == 1
                                && self.resolve_sym(deco_name[0]) == "context_parallel"
                                && let Some(info) =
                                    crate::context_parallel::extract_context_parallel_decorator(
                                        &self.arena,
                                        std::slice::from_ref(&deco),
                                        &|sym| self.resolve_sym(sym),
                                    )
                            {
                                let model_name = self.resolve_sym(md.name).to_string();
                                let layer_name_str = self.resolve_sym(field_sym).to_string();
                                let layer_key = format!("{}.{}", model_name, layer_name_str);
                                self.features
                                    .context_parallel_configs
                                    .insert(layer_key, info);
                            }
                            // M33: @speculative decorator extraction
                            #[cfg(feature = "experimental-cfie")]
                            if deco_name.len() == 1
                                && self.resolve_sym(deco_name[0]) == "speculative"
                                && let Some(info) =
                                    crate::speculative::extract_speculative_decorator(
                                        &self.arena,
                                        std::slice::from_ref(&deco),
                                        &|sym| self.resolve_sym(sym),
                                    )
                            {
                                let model_name = self.resolve_sym(md.name).to_string();
                                let layer_name_str = self.resolve_sym(field_sym).to_string();
                                let layer_key = format!("{}.{}", model_name, layer_name_str);
                                self.features.speculative_configs.insert(layer_key, info);
                            }
                            // M43b: @pipeline decorator extraction
                            if deco_name.len() == 1 && self.resolve_sym(deco_name[0]) == "pipeline"
                            {
                                let mut stages = 4usize; // default
                                let mut schedule_type = crate::pipeline::ScheduleType::OneF1B;
                                let mut checkpoint_stages = true;
                                if let Some(args) = deco.args {
                                    for arg in self.arena.args(args) {
                                        if let Some(name_sym) = arg.name {
                                            let key = self.resolve_sym(name_sym).to_string();
                                            match key.as_str() {
                                                "stages" => {
                                                    if let nsl_ast::expr::ExprKind::IntLiteral(v) =
                                                        *self.arena.expr_kind(arg.value)
                                                    {
                                                        stages = v as usize;
                                                    }
                                                }
                                                "schedule" => {
                                                    if let nsl_ast::expr::ExprKind::StringLiteral(
                                                        s,
                                                    ) = *self.arena.expr_kind(arg.value)
                                                    {
                                                        schedule_type = match self.arena.str(s) {
                                                            "gpipe" => crate::pipeline::ScheduleType::GPipe,
                                                            _ => crate::pipeline::ScheduleType::OneF1B,
                                                        };
                                                    }
                                                }
                                                "checkpoint_stages" => {
                                                    if let nsl_ast::expr::ExprKind::BoolLiteral(b) =
                                                        *self.arena.expr_kind(arg.value)
                                                    {
                                                        checkpoint_stages = b;
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                                self.features.pipeline_config =
                                    Some(crate::pipeline::PipelineConfig {
                                        num_stages: stages,
                                        schedule_type,
                                        checkpoint_stages,
                                    });
                            }
                        }
                    }
                }

                if !field_type_map.is_empty() {
                    self.models
                        .model_field_types
                        .insert(name.clone(), field_type_map);
                }
                // B.2.1: Reserve an adapter-sidetable pointer slot whenever
                // this compile carries any `@adapter(...)` decorator. The slot
                // holds an i64 pointer (8 bytes, 8-byte aligned) to a heap
                // table of adapter-tensor pointers. At construction time the
                // slot is zero-initialised; actual tensor allocation happens
                // in a later pass (after `invoke_wrga_if_enabled` populates
                // `bus.wrga_plan`). Field access for synthesized adapter
                // names routes through this slot — see
                // `expr/access.rs::is_synthesized_adapter_field_name`.
                let adapter_sidetable_offset = if self
                    .wrga_inputs
                    .as_ref()
                    .map(|w| !w.adapter.is_empty())
                    .unwrap_or(false)
                {
                    let aligned = (offset + 7) & !7usize;
                    let slot = aligned;
                    offset = aligned + 8;
                    Some(slot)
                } else {
                    None
                };

                self.types.struct_layouts.insert(
                    name.clone(),
                    StructLayout {
                        name,
                        fields,
                        total_size: offset,
                        adapter_sidetable_offset,
                    },
                );
            }
        }
        Ok(())
    }
}

/// B.2.1 Task 5.5: extract a shape `Vec<i64>` from tensor-init call exprs
/// like `zeros([H, W])`, `ones([H, W])`, `randn([H, W])`, `full([H, W], v)`.
/// Returns `None` if the initializer is not a recognised shape-bearing call
/// or the shape list contains non-integer literals.
fn extract_shape_from_tensor_init<F>(arena: &AstArena, expr: ExprId, resolve: &F) -> Option<Vec<i64>>
where
    F: Fn(nsl_ast::Symbol) -> String,
{
    if let ExprKind::BinaryOp { op, left, right } = *arena.expr_kind(expr) {
        use nsl_ast::operator::BinOp;
        if !matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Pow
        ) {
            return None;
        }
        let is_scalar_side = |e: ExprId| {
            matches!(*arena.expr_kind(e), ExprKind::IntLiteral(_) | ExprKind::FloatLiteral(_))
                || extract_shape_from_tensor_init(arena, e, resolve)
                    .is_some_and(|s| s.iter().product::<i64>() == 1)
        };
        if is_scalar_side(right) {
            return extract_shape_from_tensor_init(arena, left, resolve);
        }
        if is_scalar_side(left) {
            return extract_shape_from_tensor_init(arena, right, resolve);
        }
        return None;
    }
    let ExprKind::Call { callee, args } = *arena.expr_kind(expr) else {
        return None;
    };
    let ExprKind::Ident(sym) = *arena.expr_kind(callee) else {
        return None;
    };
    let fname = resolve(sym);
    if !matches!(
        fname.as_str(),
        "zeros" | "ones" | "randn" | "rand" | "full" | "arange"
    ) {
        return None;
    }
    let first = arena.args(args).first()?;
    let ExprKind::ListLiteral(items) = *arena.expr_kind(first.value) else {
        return None;
    };
    let item_slice = arena.exprs(items);
    let mut shape = Vec::with_capacity(item_slice.len());
    for &item in item_slice {
        if let ExprKind::IntLiteral(n) = *arena.expr_kind(item) {
            shape.push(n);
        } else {
            return None;
        }
    }
    Some(shape)
}
