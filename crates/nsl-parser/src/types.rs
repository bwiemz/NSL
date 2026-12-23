use nsl_ast::types::*;
use nsl_ast::{Span, Symbol};
use nsl_lexer::TokenKind;

use crate::parser::Parser;

/// Parse a type expression.
///
/// `A | B` is refused: no value had a union type (an `int` could not be
/// passed to an `int | float` parameter), so an annotation that used one
/// could only make its line an error.
pub fn parse_type(p: &mut Parser) -> TypeExpr {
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
pub fn parse_primary_type(p: &mut Parser) -> TypeExpr {
    if !p.enter_nesting("type") {
        return error_type(p, p.current_span());
    }
    let start = p.current_span();
    let kind = parse_type_kind(p, start);
    p.leave_nesting();
    p.ty(kind, p.since(start))
}

fn error_type(p: &mut Parser, span: Span) -> TypeExpr {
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
                "Tensor" | "Param" | "Buffer" => parse_tensor_type(p, &text),
                "Sparse" => refuse_sparse_type(p, start),
                _ => {
                    let args = p.comma_list(&TokenKind::Gt, parse_type);
                    p.expect(&TokenKind::Gt);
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
            if matches!(inner.kind, TypeExprKind::Borrow(_)) {
                p.error(
                    "nested borrows (`&&T`) are not supported — use a single `&T` borrow",
                    start.merge(inner.span),
                    "remove the extra `&`",
                );
            }
            TypeExprKind::Borrow(Box::new(inner))
        }

        // Tuple `(A, B)` or function `(A, B) -> C`
        TokenKind::LeftParen => {
            p.advance();
            let params = p.comma_list(&TokenKind::RightParen, parse_type);
            p.expect(&TokenKind::RightParen);
            if p.eat(&TokenKind::Arrow) {
                TypeExprKind::Function { params, ret: Box::new(parse_type(p)) }
            } else {
                TypeExprKind::Tuple(params)
            }
        }

        // Fixed-size array: [Type; N]
        TokenKind::LeftBracket => {
            p.advance();
            let element_type = Box::new(parse_type(p));
            p.expect(&TokenKind::Semicolon);
            let size = match p.peek() {
                TokenKind::IntLiteral(n) => {
                    p.advance();
                    *n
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

/// `Tensor<[shape], dtype, device>`, `Param<[shape], dtype>` or
/// `Buffer<[shape], dtype>`, after the `<`.
fn parse_tensor_type(p: &mut Parser, name: &str) -> TypeExprKind {
    p.expect(&TokenKind::LeftBracket);
    let shape = p.comma_list(&TokenKind::RightBracket, parse_dim);
    p.expect(&TokenKind::RightBracket);
    p.expect(&TokenKind::Comma);
    let (dtype, _) = p.expect_ident();
    let device = (name == "Tensor" && p.eat(&TokenKind::Comma)).then(|| parse_device(p));
    p.expect(&TokenKind::Gt);
    match name {
        "Tensor" => TypeExprKind::Tensor { shape, dtype, device },
        "Param" => TypeExprKind::Param { shape, dtype },
        _ => TypeExprKind::Buffer { shape, dtype },
    }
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

/// `768`, `batch`, `heads=12`, `batch="B"`, `seq < 4096` or `_`
fn parse_dim(p: &mut Parser) -> DimExpr {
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
                let value = match p.peek() {
                    TokenKind::StringLiteral(s) => Some(DimValue::String(s.clone())),
                    TokenKind::IntLiteral(v) => Some(DimValue::Int(*v)),
                    _ => {
                        p.error_expected("string or integer after '=' in dimension", "expected value");
                        None
                    }
                };
                p.advance();
                value.map_or(DimExpr::Symbolic(name), |value| DimExpr::Named { name, value })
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
    fn index(p: &mut Parser) -> Option<Box<nsl_ast::expr::Expr>> {
        p.eat(&TokenKind::LeftParen).then(|| {
            let index = crate::expr::parse_expr(p);
            p.expect(&TokenKind::RightParen);
            Box::new(index)
        })
    }

    let TokenKind::Ident(sym) = p.peek() else {
        p.error_expected("device", "expected device");
        return DeviceExpr::Cpu;
    };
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
            (*sym).into()
        }),
    }
}

/// Parse a type expression, but reject borrow types (`&T`) with an error.
/// Used for return type positions where borrows cannot escape.
pub fn parse_type_no_borrow(p: &mut Parser) -> TypeExpr {
    let ty = parse_type(p);
    reject_borrow_in_type(&ty, p);
    ty
}

/// Refuse a borrow anywhere in `ty`, so that `(int, &str)` or `() -> &int` in
/// return position is caught too. The parameters of a function type may be
/// borrows.
fn reject_borrow_in_type(ty: &TypeExpr, p: &mut Parser) {
    match &ty.kind {
        TypeExprKind::Borrow(_) => p.error(
            "borrow types (`&T`) cannot appear in return position — borrows cannot escape function scope",
            ty.span,
            "borrow in return type",
        ),
        TypeExprKind::Tuple(types) | TypeExprKind::Generic { args: types, .. } => {
            for ty in types {
                reject_borrow_in_type(ty, p);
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
    use nsl_ast::types::TypeExprKind;
    use nsl_errors::FileId;
    use nsl_lexer;

    fn parse_type_str(src: &str) -> (TypeExpr, Vec<nsl_errors::Diagnostic>) {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize(src, FileId(0), &mut interner);
        let mut p = crate::parser::Parser::new(&tokens, &mut interner);
        let ty = parse_type(&mut p);
        let diags = p.diagnostics;
        (ty, diags)
    }

    #[test]
    fn test_parse_borrow_named_type() {
        let (ty, diags) = parse_type_str("&int");
        assert!(diags.is_empty(), "unexpected diagnostics: {:?}", diags);
        match &ty.kind {
            TypeExprKind::Borrow(inner) => {
                assert!(matches!(inner.kind, TypeExprKind::Named(_)));
            }
            other => panic!("expected Borrow, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_borrow_tensor_type() {
        let (ty, diags) = parse_type_str("&Tensor<[4], f32>");
        assert!(diags.is_empty(), "unexpected diagnostics: {:?}", diags);
        match &ty.kind {
            TypeExprKind::Borrow(inner) => {
                assert!(matches!(inner.kind, TypeExprKind::Tensor { .. }));
            }
            other => panic!("expected Borrow(Tensor), got {:?}", other),
        }
    }

    #[test]
    fn test_parse_non_borrow_type() {
        let (ty, diags) = parse_type_str("Tensor<[4], f32>");
        assert!(diags.is_empty(), "unexpected diagnostics: {:?}", diags);
        assert!(matches!(ty.kind, TypeExprKind::Tensor { .. }));
    }

    #[test]
    fn test_borrow_return_type_error() {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize("&Tensor<[4], f32>", FileId(0), &mut interner);
        let mut p = crate::parser::Parser::new(&tokens, &mut interner);
        let ty = parse_type_no_borrow(&mut p);
        assert!(
            matches!(ty.kind, TypeExprKind::Borrow(_)),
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
