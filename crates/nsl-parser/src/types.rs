use nsl_ast::types::*;
use nsl_ast::{ExprId, Span, Symbol, TypeExprId};
use nsl_lexer::TokenKind;

use crate::parser::Parser;

/// Parse a type expression.
///
/// `A | B` is refused: no value had a union type (an `int` could not be
/// passed to an `int | float` parameter), so an annotation that used one
/// could only make its line an error.
pub fn parse_type(p: &mut Parser) -> TypeExprId {
    let ty = parse_primary_type(p);
    if p.at(&TokenKind::Bar) {
        let bar = p.current_span();
        while p.eat(&TokenKind::Bar) {
            parse_primary_type(p);
        }
        p.error("NSL has no union types", bar, "write one type; `Optional<T>` allows `none`");
    }
    ty
}

/// A type that stops at a `|`, which closes the parameter list of a lambda.
///
/// Every nested type (`[T]`, `&T`, generic arguments, ...) comes back
/// through here, so this is where type nesting is counted.
pub fn parse_primary_type(p: &mut Parser) -> TypeExprId {
    if !p.enter_nesting("type") {
        let span = p.current_span();
        return error_type(p, span);
    }
    let start = p.current_span();
    let kind = parse_type_kind(p, start);
    p.leave_nesting();
    let span = p.since(start);
    p.ty(kind, span)
}

fn error_type(p: &mut Parser, span: Span) -> TypeExprId {
    let name = p.intern("error");
    p.ty(TypeExprKind::Named(name), span)
}

fn parse_type_kind(p: &mut Parser, start: Span) -> TypeExprKind {
    match p.peek() {
        TokenKind::Ident(sym) => {
            let name: Symbol = (*sym).into();
            let text = p.interner.resolve(*sym).unwrap_or("").to_string();
            p.advance();
            if !p.eat(&TokenKind::Lt) {
                // `_` is a type left for the checker to infer.
                return if text == "_" { TypeExprKind::Wildcard } else { TypeExprKind::Named(name) };
            }
            match text.as_str() {
                "Tensor" => parse_tensor_type(p),
                "Param" | "Buffer" => parse_legacy_param_or_buffer(p, &text, start),
                "Sparse" => refuse_sparse_type(p, start),
                _ => {
                    let args = p.comma_list(&TokenKind::Gt, parse_type);
                    p.expect(&TokenKind::Gt);
                    let args = p.arena.alloc_types(args);
                    TypeExprKind::Generic { name, args }
                }
            }
        }

        TokenKind::SelfKw => {
            p.advance();
            TypeExprKind::Named(p.intern("self"))
        }

        // Immutable borrow: &Type
        TokenKind::Ampersand => {
            p.advance();
            if p.word() == "mut" {
                p.advance();
                p.error(
                    "mutable borrows (`&mut T`) are not supported — use `&T` for read-only borrowing",
                    p.since(start),
                    "use `&T` instead of `&mut T`",
                );
            }
            let inner = parse_primary_type(p);
            if matches!(p.arena.type_kind(inner), TypeExprKind::Borrow(_)) {
                let inner_span = p.arena.type_span(inner);
                p.error(
                    "nested borrows (`&&T`) are not supported — use a single `&T` borrow",
                    start.merge(inner_span),
                    "remove the extra `&`",
                );
            }
            TypeExprKind::Borrow(inner)
        }

        // Tuple `(A, B)` or function `(A, B) -> C`
        TokenKind::LeftParen => {
            p.advance();
            let params = p.comma_list(&TokenKind::RightParen, parse_type);
            p.expect(&TokenKind::RightParen);
            let params = p.arena.alloc_types(params);
            if p.eat(&TokenKind::Arrow) {
                TypeExprKind::Function { params, ret: parse_type(p) }
            } else {
                TypeExprKind::Tuple(params)
            }
        }

        // Fixed-size array: [Type; N]
        TokenKind::LeftBracket => {
            p.advance();
            let element_type = parse_type(p);
            p.expect(&TokenKind::Semicolon);
            let size = match p.peek() {
                TokenKind::IntLiteral(n) => {
                    let n = *n;
                    p.advance();
                    n
                }
                _ => {
                    p.error(
                        "expected integer literal in fixed array size",
                        p.current_span(),
                        "expected integer",
                    );
                    1
                }
            };
            p.expect(&TokenKind::RightBracket);
            TypeExprKind::FixedArray { element_type, size }
        }

        _ => {
            p.error_expected("type", "expected type");
            p.advance();
            TypeExprKind::Named(p.intern("error"))
        }
    }
}

/// `Tensor<[shape], dtype, device>` after the `<`.
fn parse_tensor_type(p: &mut Parser) -> TypeExprKind {
    p.expect(&TokenKind::LeftBracket);
    let shape = p.comma_list(&TokenKind::RightBracket, parse_dim);
    p.expect(&TokenKind::RightBracket);
    p.expect(&TokenKind::Comma);
    let (dtype, _) = p.expect_ident();
    let device = p.eat(&TokenKind::Comma).then(|| parse_device(p));
    p.expect(&TokenKind::Gt);
    let shape = p.arena.alloc_dims(shape);
    TypeExprKind::Tensor { shape, dtype, device }
}

/// Refuse legacy `Param<[shape], dtype>` and `Buffer<[shape], dtype>` with an
/// actionable suggestion, recovering as `Tensor<[shape], dtype>`.
fn parse_legacy_param_or_buffer(p: &mut Parser, kind: &str, start: Span) -> TypeExprKind {
    let ty = parse_tensor_type(p);
    let full_span = p.since(start);
    let modifier = if kind == "Param" { "param" } else { "buffer" };
    p.error_with(
        "E0202",
        "syntax.removed_param_buffer_type",
        format!(
            "`{kind}<...>` was replaced by canonical `Tensor<[...], dtype>` with `{modifier}` field modifier in `model`"
        ),
        full_span,
        &format!("use `{modifier} name: Tensor<...>` in models or `Tensor<...>` in signatures"),
        Some(nsl_errors::Suggestion::new(
            start,
            "Tensor",
            format!("replace `{kind}` with `Tensor` (and `{modifier}` on model fields)"),
        )),
    );
    ty
}

/// `Sparse<[shape], dtype, format>` was a type no value could have: the
/// language had no way to construct a sparse tensor. The type, its codegen
/// and the runtime library behind it were removed (tag
/// `attic/sparse-tensors-2026-11`). The spelling is refused here, with one
/// error that names the removal, so that an old annotation fails loudly
/// instead of reparsing as a user generic called `Sparse`.
///
/// The arguments are skipped to the matching `>` and the annotation becomes
/// a wildcard, so the rest of the declaration parses and nothing downstream
/// reports a second error about the same annotation.
fn refuse_sparse_type(p: &mut Parser, start: Span) -> TypeExprKind {
    p.error(SPARSE_TYPE_REMOVED, start, "removed type");
    let mut depth = 1usize;
    while depth > 0 && !p.at_any(&[TokenKind::Eof, TokenKind::Newline]) {
        match p.advance().kind {
            TokenKind::Lt => depth += 1,
            TokenKind::Gt => depth -= 1,
            _ => {}
        }
    }
    TypeExprKind::Wildcard
}

/// `768`, `batch`, `heads=12`, `seq < 4096` or `_`
fn parse_dim(p: &mut Parser) -> DimExpr {
    let start = p.current_span();
    let token = p.peek();
    match token {
        TokenKind::IntLiteral(v) => {
            p.advance();
            DimExpr::Concrete(*v)
        }
        TokenKind::Ident(sym) => {
            let name: Symbol = (*sym).into();
            p.advance();
            if name == p.intern("_") {
                return DimExpr::Wildcard;
            }
            if p.eat(&TokenKind::Eq) {
                match p.peek() {
                    TokenKind::StringLiteral(s) => {
                        let s = s.clone();
                        let replacement = if s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !s.is_empty() {
                            s.clone()
                        } else {
                            p.interner.resolve(name.0).unwrap_or("D").to_string()
                        };
                        p.advance();
                        let span = p.since(start);
                        p.error_with(
                            "E0201",
                            "syntax.legacy_string_dim",
                            "string-named dimensions (`dim=\"Name\"`) were removed; use a bare symbolic dimension like `B` or `S`",
                            span,
                            "legacy string dimension",
                            Some(nsl_errors::Suggestion::new(
                                span,
                                replacement.clone(),
                                "replace with bare symbolic dimension",
                            )),
                        );
                        DimExpr::Symbolic(p.intern(&replacement))
                    }
                    TokenKind::IntLiteral(v) => {
                        let v = *v;
                        p.advance();
                        DimExpr::Named { name, value: DimValue::Int(v) }
                    }
                    _ => {
                        p.error_expected("integer after '=' in dimension", "expected value");
                        p.advance();
                        DimExpr::Symbolic(name)
                    }
                }
            } else if p.eat(&TokenKind::Lt) {
                let bound = match p.peek() {
                    TokenKind::IntLiteral(v) => Some(*v),
                    _ => {
                        p.error_expected("integer literal after '<' in bounded dimension", "expected integer");
                        None
                    }
                };
                p.advance();
                bound.map_or(DimExpr::Symbolic(name), |upper_bound| DimExpr::Bounded { name, upper_bound })
            } else {
                DimExpr::Symbolic(name)
            }
        }
        _ => {
            p.error_expected("dimension (integer, identifier, or _)", "expected dimension");
            p.advance();
            DimExpr::Wildcard
        }
    }
}

/// `cpu`, `cuda`, `cuda(0)`, `metal`, `rocm`, `npu<Target>`
fn parse_device(p: &mut Parser) -> DeviceExpr {
    fn index(p: &mut Parser) -> Option<ExprId> {
        p.eat(&TokenKind::LeftParen).then(|| {
            let index = crate::expr::parse_expr(p);
            p.expect(&TokenKind::RightParen);
            index
        })
    }

    let TokenKind::Ident(sym) = p.peek() else {
        p.error_expected("device", "expected device");
        return DeviceExpr::Cpu;
    };
    let sym = *sym;
    let name = p.word().to_string();
    p.advance();
    match name.as_str() {
        "cpu" => DeviceExpr::Cpu,
        "metal" => DeviceExpr::Metal,
        "cuda" => DeviceExpr::Cuda(index(p)),
        "rocm" => DeviceExpr::Rocm(index(p)),
        // `npu<Target>`; any other name is taken for the target itself.
        _ => DeviceExpr::Npu(if p.eat(&TokenKind::Lt) {
            let (target, _) = p.expect_ident();
            p.expect(&TokenKind::Gt);
            target
        } else {
            sym.into()
        }),
    }
}

/// Parse a type expression, but reject borrow types (`&T`) with an error.
/// Used for return type positions where borrows cannot escape.
pub fn parse_type_no_borrow(p: &mut Parser) -> TypeExprId {
    let ty = parse_type(p);
    reject_borrow_in_type(ty, p);
    ty
}

/// Refuse a borrow anywhere in `ty`, so that `(int, &str)` or `() -> &int` in
/// return position is caught too. The parameters of a function type may be
/// borrows.
fn reject_borrow_in_type(ty: TypeExprId, p: &mut Parser) {
    let kind = *p.arena.type_kind(ty);
    let span = p.arena.type_span(ty);
    match kind {
        TypeExprKind::Borrow(_) => p.error(
            "borrow types (`&T`) cannot appear in return position — borrows cannot escape function scope",
            span,
            "borrow in return type",
        ),
        TypeExprKind::Tuple(types) | TypeExprKind::Generic { args: types, .. } => {
            let items: Vec<TypeExprId> = p.arena.types(types).to_vec();
            for t in items {
                reject_borrow_in_type(t, p);
            }
        }
        TypeExprKind::Function { ret, .. } => reject_borrow_in_type(ret, p),
        TypeExprKind::FixedArray { element_type, .. } => reject_borrow_in_type(element_type, p),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_ast::AstArena;
    use nsl_ast::types::TypeExprKind;
    use nsl_errors::FileId;
    use nsl_lexer;

    fn parse_type_str(src: &str) -> (AstArena, TypeExprId, Vec<nsl_errors::Diagnostic>) {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize(src, FileId(0), &mut interner);
        let mut p = crate::parser::Parser::new(&tokens, &mut interner);
        let ty = parse_type(&mut p);
        let arena = std::mem::take(&mut p.arena);
        let diags = p.finish();
        (arena, ty, diags)
    }

    #[test]
    fn test_parse_borrow_named_type() {
        let (arena, ty, diags) = parse_type_str("&int");
        assert!(diags.is_empty(), "unexpected diagnostics: {:?}", diags);
        match arena.type_kind(ty) {
            TypeExprKind::Borrow(inner) => {
                assert!(matches!(arena.type_kind(*inner), TypeExprKind::Named(_)));
            }
            other => panic!("expected Borrow, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_borrow_tensor_type() {
        let (arena, ty, diags) = parse_type_str("&Tensor<[4], f32>");
        assert!(diags.is_empty(), "unexpected diagnostics: {:?}", diags);
        match arena.type_kind(ty) {
            TypeExprKind::Borrow(inner) => {
                assert!(matches!(arena.type_kind(*inner), TypeExprKind::Tensor { .. }));
            }
            other => panic!("expected Borrow(Tensor), got {:?}", other),
        }
    }

    #[test]
    fn test_parse_non_borrow_type() {
        let (arena, ty, diags) = parse_type_str("Tensor<[4], f32>");
        assert!(diags.is_empty(), "unexpected diagnostics: {:?}", diags);
        assert!(matches!(arena.type_kind(ty), TypeExprKind::Tensor { .. }));
    }

    #[test]
    fn test_borrow_return_type_error() {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize("&Tensor<[4], f32>", FileId(0), &mut interner);
        let mut p = crate::parser::Parser::new(&tokens, &mut interner);
        let ty = parse_type_no_borrow(&mut p);
        assert!(
            matches!(p.arena.type_kind(ty), TypeExprKind::Borrow(_)),
            "should still parse the borrow"
        );
        assert!(
            !p.diagnostics.is_empty(),
            "should produce a diagnostic for borrow in return position"
        );
        assert!(
            format!("{:?}", p.diagnostics[0]).contains("borrow"),
            "diagnostic should mention 'borrow', got: {:?}",
            p.diagnostics[0]
        );
    }
}
