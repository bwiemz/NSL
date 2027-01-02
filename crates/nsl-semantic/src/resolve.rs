use nsl_ast::expr::ExprKind;
use nsl_ast::types::{DeviceExpr, DimExpr as AstDimExpr, DimValue, TypeExprKind};
use nsl_ast::{AstArena, ExprId, Symbol, TypeExprId};
use nsl_errors::{Diagnostic, Span};
use nsl_lexer::Interner;

use crate::scope::{ScopeId, ScopeMap};
use crate::types::*;

pub struct TypeResolver<'a> {
    pub arena: &'a AstArena,
    pub interner: &'a Interner,
    pub scopes: &'a ScopeMap,
    pub diagnostics: &'a mut Vec<Diagnostic>,
}

impl<'a> TypeResolver<'a> {
    /// Resolve a parsed TypeExpr into a semantic Type.
    pub fn resolve(&mut self, type_expr: TypeExprId, scope: ScopeId) -> Type {
        let span = self.arena.type_span(type_expr);
        match *self.arena.type_kind(type_expr) {
            TypeExprKind::Named(sym) => self.resolve_named(sym, span, scope),
            TypeExprKind::Generic { name, args } => {
                self.resolve_generic(name, self.arena.types(args), span, scope)
            }
            TypeExprKind::Tensor {
                shape,
                dtype,
                device,
            } => {
                let dtype = self.resolve_known_dtype(dtype, span, scope);
                let device = self.resolve_device(&device);
                // C5 step 5: a type naming a (device, dtype) pair the device
                // cannot hold describes no tensor that can exist.
                // A function's annotations are resolved more than once (its
                // type is built at pre-declaration and again at the body), so
                // the refusal is reported once per annotation.
                if let Some(msg) = device_refusal(&device, dtype)
                    && !self
                        .diagnostics
                        .iter()
                        .any(|d| d.message == msg && d.labels.iter().any(|l| l.span == span))
                {
                    self.diagnostics.push(
                        Diagnostic::error(msg).with_label(span, "not a tensor the device can hold"),
                    );
                }
                Type::Tensor { shape: self.resolve_shape(self.arena.dims(shape)), dtype, device }
            }
            TypeExprKind::Function { params, ret } => {
                let params: Vec<Type> = self.arena.types(params).iter().map(|&p| self.resolve(p, scope)).collect();
                Type::Function {
                    params,
                    ret: Box::new(self.resolve(ret, scope)),
                }
            }
            TypeExprKind::Tuple(types) => {
                Type::Tuple(self.arena.types(types).iter().map(|&t| self.resolve(t, scope)).collect())
            }
            TypeExprKind::Wildcard => Type::Unknown,
            TypeExprKind::FixedArray { element_type, size } => {
                let elem = self.resolve(element_type, scope);
                if let Type::Model { name, .. } = &elem {
                    Type::FixedModelArray { element_model: *name, size }
                } else {
                    // Only a model holds other arrays inline
                    // (`resolve_field_type`); elsewhere a list is there.
                    Type::Unknown
                }
            }
            TypeExprKind::Borrow(inner) => {
                let inner_ty = self.resolve(inner, scope);
                Type::Borrow(Box::new(inner_ty))
            }
        }
    }

    fn resolve_named(&mut self, sym: Symbol, span: Span, scope: ScopeId) -> Type {
        let name = self.interner.resolve(sym.0).unwrap_or("");
        match name {
            "int" => Type::Int,
            "float" => Type::Float,
            "bool" => Type::Bool,
            "str" => Type::Str,
            "void" => Type::Void,
            "f32" => Type::F32,
            "f64" => Type::F64,
            "fp16" => Type::Fp16,
            "bf16" => Type::Bf16,
            "fp8_e4m3" => Type::Fp8E4m3,
            "fp8_e5m2" => Type::Fp8E5m2,
            "int8" => Type::Int8,
            "int16" => Type::Int16,
            "int32" => Type::Int32,
            "int64" => Type::Int64,
            // M57.1 §3.1: short-form aliases. Codebase consistency with
            // export.rs (which already emits the short form).
            "i8" => Type::Int8,
            "i16" => Type::Int16,
            "i32" => Type::Int32,
            "i64" => Type::Int64,
            "int4" => Type::Int4,
            "uint8" => Type::Uint8,
            // Unparameterized tensor family: bare `Tensor`
            "Tensor" => Type::Tensor {
                shape: Shape::unknown(),
                dtype: DType::Unknown,
                device: Device::Unknown,
            },
            "Param" => {
                self.diagnostics.push(
                    Diagnostic::error("`Param<...>` type was removed; use `param field: Tensor<...>` on a model field instead")
                        .with_code("E0202")
                        .with_rule("type.removed_param")
                        .with_label(span, "removed Param type")
                        .with_suggestion(nsl_errors::Suggestion::new(span, "Tensor", "use `param field: Tensor<...>`")),
                );
                Type::Error
            }
            "Buffer" => {
                self.diagnostics.push(
                    Diagnostic::error("`Buffer<...>` type was removed; use `buffer field: Tensor<...>` on a model field instead")
                        .with_code("E0202")
                        .with_rule("type.removed_buffer")
                        .with_label(span, "removed Buffer type")
                        .with_suggestion(nsl_errors::Suggestion::new(span, "Tensor", "use `buffer field: Tensor<...>`")),
                );
                Type::Error
            }
            // What `nsl_qtensor_quantize` returns. The checker had the type
            // (`builtins.rs`) but no name for it, so `stdlib/nsl/quant/ops.nsl`,
            // whose signatures spell it, failed to type-check on import.
            "QuantizedTensor" => Type::QuantizedTensor,
            _ => {
                // Look up in scope for user-defined types
                if let Some((_sid, info)) = self.scopes.lookup(scope, sym) {
                    info.ty.clone()
                } else if name == "Sparse" {
                    // A bare `Sparse` (no `<...>`): the parser refuses the
                    // spelled-out form; this is the same refusal.
                    self.diagnostics.push(
                        Diagnostic::error(nsl_ast::types::SPARSE_TYPE_REMOVED).with_label(span, "removed type"),
                    );
                    Type::Error
                } else {
                    self.diagnostics.push(
                        Diagnostic::error(format!("undefined type `{name}`"))
                            .with_label(span, "not found in scope"),
                    );
                    Type::Error
                }
            }
        }
    }

    fn resolve_generic(
        &mut self,
        name: Symbol,
        args: &[TypeExprId],
        span: Span,
        scope: ScopeId,
    ) -> Type {
        let name_str = self.interner.resolve(name.0).unwrap_or("").to_string();
        match name_str.as_str() {
            "list" | "List" => {
                if args.len() == 1 {
                    Type::List(Box::new(self.resolve(args[0], scope)))
                } else {
                    self.diagnostics.push(
                        Diagnostic::error("list<T> expects exactly 1 type argument")
                            .with_label(span, "wrong number of type arguments"),
                    );
                    Type::Error
                }
            }
            "dict" | "Dict" => {
                if args.len() == 2 {
                    let key = self.resolve(args[0], scope);
                    if !(matches!(key, Type::Str) || key.is_indeterminate()) {
                        let key_span = self.arena.type_span(args[0]);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "a dict's keys are strs, not {}",
                                crate::types::display_type(&key)
                            ))
                            .with_label(key_span, "write `str`"),
                        );
                    }
                    Type::Dict(Box::new(key), Box::new(self.resolve(args[1], scope)))
                } else {
                    self.diagnostics.push(
                        Diagnostic::error("dict<K, V> expects exactly 2 type arguments")
                            .with_label(span, "wrong number of type arguments"),
                    );
                    Type::Error
                }
            }
            "Optional" => {
                if args.len() == 1 {
                    Type::Optional(Box::new(self.resolve(args[0], scope)))
                } else {
                    self.diagnostics.push(
                        Diagnostic::error("Optional<T> expects exactly 1 type argument")
                            .with_label(span, "wrong number of type arguments"),
                    );
                    Type::Error
                }
            }
            _ => {
                let base = self.resolve_named(name, span, scope);
                if base.is_indeterminate() {
                    return base;
                }
                self.diagnostics.push(
                    Diagnostic::error(format!("type `{name_str}` takes no type arguments"))
                        .with_label(span, "unexpected type arguments"),
                );
                Type::Error
            }
        }
    }

    fn resolve_shape(&self, dims: &[AstDimExpr]) -> Shape {
        Shape {
            dims: dims.iter().map(|d| self.resolve_dim(d)).collect(),
        }
    }

    fn resolve_dim(&self, dim: &AstDimExpr) -> Dim {
        match dim {
            AstDimExpr::Concrete(n) => Dim::Concrete(*n),
            AstDimExpr::Symbolic(sym) => Dim::Symbolic(*sym),
            AstDimExpr::Named { name, value } => {
                let size = match value {
                    DimValue::Int(n) => Dim::Concrete(*n),
                };
                Dim::Named {
                    name: *name,
                    size: Box::new(size),
                }
            }
            AstDimExpr::Bounded { name, upper_bound } => {
                Dim::Bounded { name: *name, upper_bound: *upper_bound }
            }
            AstDimExpr::Wildcard => Dim::Wildcard,
        }
    }

    /// [`Self::resolve_dtype`], refusing a name that is no dtype. `Unknown`
    /// matches every dtype, so a misspelled one would switch the dtype checks
    /// off for that tensor. `_` asks for that; a `datatype` the program
    /// declares has no compile-time tag yet and resolves to it too.
    fn resolve_known_dtype(&mut self, sym: Symbol, span: Span, scope: ScopeId) -> DType {
        let dtype = self.resolve_dtype(sym);
        let name = self.interner.resolve(sym.0).unwrap_or("");
        if dtype == DType::Unknown && name != "_" && self.scopes.lookup(scope, sym).is_none() {
            let msg = format!(
                "unknown dtype `{name}`: expected f32, f64, fp16, bf16, fp8_e4m3, fp8_e5m2, int4, int8, \
                 int16, int32, int64, uint8, bool, a declared `datatype`, or `_` for any"
            );
            // Once per annotation: a function's are resolved more than once.
            if !self.diagnostics.iter().any(|d| d.message == msg && d.labels.iter().any(|l| l.span == span)) {
                self.diagnostics.push(Diagnostic::error(msg).with_label(span, "not a dtype"));
            }
        }
        dtype
    }

    pub fn resolve_dtype(&self, sym: Symbol) -> DType {
        let name = self.interner.resolve(sym.0).unwrap_or("");
        match name {
            "f64" | "fp64" => DType::F64,
            "f32" | "fp32" => DType::F32,
            "fp16" | "f16" => DType::Fp16,
            "bf16" => DType::Bf16,
            "fp8_e4m3" => DType::Fp8E4m3,
            "fp8_e5m2" => DType::Fp8E5m2,
            "int64" => DType::Int64,
            "int32" => DType::Int32,
            "int16" => DType::Int16,
            "int8" => DType::Int8,
            // M57.1 §3.1: short-form aliases.
            "i64" => DType::Int64,
            "i32" => DType::Int32,
            "i16" => DType::Int16,
            "i8" => DType::Int8,
            "int4" => DType::Int4,
            "uint8" => DType::Uint8,
            "bool" => DType::Bool,
            _ => DType::Unknown,
        }
    }

    fn resolve_device(&self, device: &Option<DeviceExpr>) -> Device {
        match device {
            None => Device::Unknown,
            Some(DeviceExpr::Cpu) => Device::Cpu,
            Some(DeviceExpr::Cuda(None)) => Device::Cuda(None),
            Some(DeviceExpr::Cuda(Some(idx_expr))) => {
                Device::Cuda(self.extract_device_index(*idx_expr))
            }
            Some(DeviceExpr::Metal) => Device::Metal,
            Some(DeviceExpr::Rocm(None)) => Device::Rocm(None),
            Some(DeviceExpr::Rocm(Some(idx_expr))) => {
                Device::Rocm(self.extract_device_index(*idx_expr))
            }
            Some(DeviceExpr::Npu(sym)) => Device::Npu(*sym),
        }
    }

    fn extract_device_index(&self, expr: ExprId) -> Option<u32> {
        if let ExprKind::IntLiteral(n) = self.arena.expr_kind(expr) {
            Some(*n as u32)
        } else {
            None
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------------------------------------------------------------------
    // M57.1 §3.1 — short-form dtype aliases (i8/i16/i32/i64).
    //
    // Codebase consistency: crates/nsl-semantic/src/export.rs already uses
    // the short form; the resolver previously only accepted
    // long-form (int8/int16/...). These aliases are purely additive — Q4
    // decision: long-form entries remain.
    // ---------------------------------------------------------------------

    fn resolve_named_fresh(name: &str) -> Type {
        let mut interner = nsl_lexer::Interner::new();
        let sym = Symbol(interner.get_or_intern(name));
        let scopes = ScopeMap::new();
        let arena = AstArena::new();
        let mut diagnostics: Vec<Diagnostic> = Vec::new();
        let mut resolver = TypeResolver {
            arena: &arena,
            interner: &interner,
            scopes: &scopes,
            diagnostics: &mut diagnostics,
        };
        resolver.resolve_named(sym, Span::DUMMY, ScopeId::ROOT)
    }

    fn resolve_dtype_fresh(name: &str) -> DType {
        let mut interner = nsl_lexer::Interner::new();
        let sym = Symbol(interner.get_or_intern(name));
        let scopes = ScopeMap::new();
        let arena = AstArena::new();
        let mut diagnostics: Vec<Diagnostic> = Vec::new();
        let resolver = TypeResolver {
            arena: &arena,
            interner: &interner,
            scopes: &scopes,
            diagnostics: &mut diagnostics,
        };
        resolver.resolve_dtype(sym)
    }

    #[test]
    fn resolve_dtype_shorthand_i8_to_type_int8() {
        // i8 is the canonical short form used by the M57 spec/plan/fixture.
        // The codebase already uses `i8` in export.rs (M57.1 §3.1).
        assert_eq!(resolve_named_fresh("i8"), Type::Int8);
        assert_eq!(resolve_named_fresh("i16"), Type::Int16);
        assert_eq!(resolve_named_fresh("i32"), Type::Int32);
        assert_eq!(resolve_named_fresh("i64"), Type::Int64);
    }

    #[test]
    fn resolve_dtype_shorthand_i8_to_dtype_int8() {
        assert_eq!(resolve_dtype_fresh("i8"), DType::Int8);
        assert_eq!(resolve_dtype_fresh("i16"), DType::Int16);
        assert_eq!(resolve_dtype_fresh("i32"), DType::Int32);
        assert_eq!(resolve_dtype_fresh("i64"), DType::Int64);
    }

    #[test]
    fn resolve_dtype_long_form_still_works() {
        // Q4 decision: aliases are purely additive; long-form entries preserved.
        assert_eq!(resolve_named_fresh("int8"), Type::Int8);
        assert_eq!(resolve_named_fresh("int16"), Type::Int16);
        assert_eq!(resolve_dtype_fresh("int8"), DType::Int8);
        assert_eq!(resolve_dtype_fresh("int16"), DType::Int16);
    }
}
