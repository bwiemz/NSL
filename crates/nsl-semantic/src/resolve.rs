use nsl_ast::expr::{Expr, ExprKind};
use nsl_ast::types::{DeviceExpr, DimExpr as AstDimExpr, DimValue, TypeExpr, TypeExprKind};
use nsl_ast::Symbol;
use nsl_errors::{Diagnostic, Span};
use nsl_lexer::Interner;

use crate::scope::{ScopeId, ScopeMap};
use crate::types::*;

pub struct TypeResolver<'a> {
    pub interner: &'a Interner,
    pub scopes: &'a ScopeMap,
    pub diagnostics: &'a mut Vec<Diagnostic>,
}

impl<'a> TypeResolver<'a> {
    /// Resolve a parsed TypeExpr into a semantic Type.
    pub fn resolve(&mut self, type_expr: &TypeExpr, scope: ScopeId) -> Type {
        match &type_expr.kind {
            TypeExprKind::Named(sym) => self.resolve_named(*sym, type_expr.span, scope),
            TypeExprKind::Generic { name, args } => {
                self.resolve_generic(*name, args, type_expr.span, scope)
            }
            TypeExprKind::Tensor {
                shape,
                dtype,
                device,
            } => {
                let dtype = self.resolve_known_dtype(*dtype, type_expr.span, scope);
                let device = self.resolve_device(device);
                // C5 step 5: a type naming a (device, dtype) pair the device
                // cannot hold describes no tensor that can exist.
                // A function's annotations are resolved more than once (its
                // type is built at pre-declaration and again at the body), so
                // the refusal is reported once per annotation.
                if let Some(msg) = device_refusal(&device, dtype)
                    && !self
                        .diagnostics
                        .iter()
                        .any(|d| d.message == msg && d.labels.iter().any(|l| l.span == type_expr.span))
                {
                    self.diagnostics.push(
                        Diagnostic::error(msg).with_label(type_expr.span, "not a tensor the device can hold"),
                    );
                }
                Type::Tensor { shape: self.resolve_shape(shape), dtype, device }
            }
            TypeExprKind::Param { shape, dtype } => Type::Param {
                shape: self.resolve_shape(shape),
                dtype: self.resolve_known_dtype(*dtype, type_expr.span, scope),
            },
            TypeExprKind::Buffer { shape, dtype } => Type::Buffer {
                shape: self.resolve_shape(shape),
                dtype: self.resolve_known_dtype(*dtype, type_expr.span, scope),
            },
            TypeExprKind::Function { params, ret } => Type::Function {
                params: params.iter().map(|p| self.resolve(p, scope)).collect(),
                ret: Box::new(self.resolve(ret, scope)),
            },
            TypeExprKind::Tuple(types) => {
                Type::Tuple(types.iter().map(|t| self.resolve(t, scope)).collect())
            }
            TypeExprKind::Wildcard => Type::Unknown,
            TypeExprKind::FixedArray { element_type, size } => {
                let elem = self.resolve(element_type, scope);
                if let Type::Model { name, .. } = &elem {
                    Type::FixedModelArray { element_model: *name, size: *size }
                } else {
                    // For now, only model arrays supported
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
            // M35.1 BitNet ternary dtypes (spec §1.1).
            // Mirror the bf16 pattern: dtype names are identifiers resolved here,
            // not lexer keywords. `ternary` is packed (2 bits/trit); `ternary_unpacked`
            // is unpacked (one trit per i8 slot).
            "ternary" => Type::TernaryPacked,
            "ternary_unpacked" => Type::TernaryUnpacked,
            // Unparameterized tensor family: bare `Tensor`, `Param`, `Buffer`
            "Tensor" => Type::Tensor {
                shape: Shape::unknown(),
                dtype: DType::Unknown,
                device: Device::Unknown,
            },
            "Param" => Type::Param {
                shape: Shape::unknown(),
                dtype: DType::Unknown,
            },
            "Buffer" => Type::Buffer {
                shape: Shape::unknown(),
                dtype: DType::Unknown,
            },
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
        args: &[TypeExpr],
        span: Span,
        scope: ScopeId,
    ) -> Type {
        let name_str = self.interner.resolve(name.0).unwrap_or("").to_string();
        match name_str.as_str() {
            "list" | "List" => {
                if args.len() == 1 {
                    Type::List(Box::new(self.resolve(&args[0], scope)))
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
                    Type::Dict(
                        Box::new(self.resolve(&args[0], scope)),
                        Box::new(self.resolve(&args[1], scope)),
                    )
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
                    Type::Optional(Box::new(self.resolve(&args[0], scope)))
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
                    DimValue::String(_) => Dim::Wildcard,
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
            // M35.1 BitNet ternary dtypes (spec §1.1 + §2).
            // `ternary` is the packed at-rest format used inside `Tensor<..., ternary>`;
            // `ternary_unpacked` is the compute-time format produced by `nsl.quant.ternary.unpack`.
            "ternary" => DType::TernaryPacked,
            "ternary_unpacked" => DType::TernaryUnpacked,
            _ => DType::Unknown,
        }
    }

    fn resolve_device(&self, device: &Option<DeviceExpr>) -> Device {
        match device {
            None => Device::Unknown,
            Some(DeviceExpr::Cpu) => Device::Cpu,
            Some(DeviceExpr::Cuda(None)) => Device::Cuda(None),
            Some(DeviceExpr::Cuda(Some(idx_expr))) => {
                Device::Cuda(self.extract_device_index(idx_expr))
            }
            Some(DeviceExpr::Metal) => Device::Metal,
            Some(DeviceExpr::Rocm(None)) => Device::Rocm(None),
            Some(DeviceExpr::Rocm(Some(idx_expr))) => {
                Device::Rocm(self.extract_device_index(idx_expr))
            }
            Some(DeviceExpr::Npu(sym)) => Device::Npu(*sym),
        }
    }

    fn extract_device_index(&self, expr: &Expr) -> Option<u32> {
        if let ExprKind::IntLiteral(n) = &expr.kind {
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
        let mut diagnostics: Vec<Diagnostic> = Vec::new();
        let mut resolver = TypeResolver {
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
        let mut diagnostics: Vec<Diagnostic> = Vec::new();
        let resolver = TypeResolver {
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
