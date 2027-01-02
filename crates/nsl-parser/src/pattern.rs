use nsl_ast::expr::ExprKind;
use nsl_ast::pattern::*;
use nsl_ast::{PatternId, Span};
use nsl_lexer::TokenKind;

use crate::expr::literal;
use crate::parser::Parser;

/// Parse a pattern (used in let, for, match, destructuring).
pub fn parse_pattern(p: &mut Parser) -> PatternId {
    let first = parse_primary_pattern(p);
    if !p.at(&TokenKind::Bar) {
        return first;
    }
    // Or pattern: a | b
    let start = p.arena.pattern_span(first);
    let mut patterns = vec![first];
    while p.eat(&TokenKind::Bar) {
        patterns.push(parse_primary_pattern(p));
    }
    let slice = p.arena.alloc_patterns(patterns);
    let span = p.since(start);
    p.pattern(PatternKind::Or(slice), span)
}

/// Every nested pattern (tuple, list and enum payloads) comes back through
/// here, so this is where pattern nesting is counted.
fn parse_primary_pattern(p: &mut Parser) -> PatternId {
    if !p.enter_nesting("pattern") {
        let span = p.current_span();
        return p.pattern(PatternKind::Wildcard, span);
    }
    let start = p.current_span();
    let kind = parse_primary_pattern_kind(p, start);
    p.leave_nesting();
    let span = p.since(start);
    p.pattern(kind, span)
}

fn parse_primary_pattern_kind(p: &mut Parser, start: Span) -> PatternKind {
    let literal_pattern = |p: &mut Parser, kind: ExprKind| {
        let span = p.since(start);
        let e = p.expr(kind, span);
        PatternKind::Literal(e)
    };

    let token = p.peek().clone();
    if let Some(kind) = literal(p, &token) {
        p.advance();
        return literal_pattern(p, kind);
    }

    match p.peek() {
        // Negative literals: -1, -3.14
        TokenKind::Minus => {
            p.advance();
            let kind = match p.peek() {
                TokenKind::IntLiteral(v) => ExprKind::IntLiteral(-*v),
                TokenKind::FloatLiteral(v) => ExprKind::FloatLiteral(-*v),
                _ => {
                    p.error("expected number after '-' in pattern", start, "expected numeric literal");
                    return PatternKind::Wildcard;
                }
            };
            p.advance();
            literal_pattern(p, kind)
        }

        // A binding `x`, or a variant: `Some(a)`, `Color.Red`, `Shape.Circle(r)`,
        // or struct/error pattern `ValueError { ... }`, `ValueError { message }`;
        // a lone `_` matches anything and binds nothing.
        TokenKind::Ident(_) => {
            let mut path = vec![p.expect_ident().0];
            while p.eat(&TokenKind::Dot) {
                path.push(p.expect_ident().0);
            }
            if p.eat(&TokenKind::LeftBrace) {
                let mut args = Vec::new();
                while !matches!(p.peek(), TokenKind::RightBrace | TokenKind::Eof) {
                    if p.eat(&TokenKind::DotDot) || p.eat(&TokenKind::Dot) {
                        while p.eat(&TokenKind::Dot) {}
                        args.push(p.pattern(PatternKind::Wildcard, p.current_span()));
                    } else if matches!(p.peek(), TokenKind::Ident(_)) {
                        let (field_sym, fspan) = p.expect_ident();
                        if p.eat(&TokenKind::Colon) {
                            args.push(parse_pattern(p));
                        } else {
                            args.push(p.pattern(PatternKind::Ident(field_sym), fspan));
                        }
                    } else {
                        break;
                    }
                    if !p.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                p.expect(&TokenKind::RightBrace);
                return PatternKind::Constructor {
                    path: p.arena.alloc_symbols(path),
                    args: p.arena.alloc_patterns(args),
                };
            }
            let underscore = p.intern("_");
            match p.optional_args(parse_pattern) {
                None if path == [underscore] => PatternKind::Wildcard,
                None if path.len() == 1 => PatternKind::Ident(path[0]),
                args => PatternKind::Constructor {
                    path: p.arena.alloc_symbols(path),
                    args: p.arena.alloc_patterns(args.unwrap_or_default()),
                },
            }
        }

        // Tuple: (a, b, c)
        TokenKind::LeftParen => {
            let items = p.optional_args(parse_pattern).unwrap_or_default();
            PatternKind::Tuple(p.arena.alloc_patterns(items))
        }

        // List: [a, b, c]
        TokenKind::LeftBracket => {
            p.advance();
            let patterns = p.comma_list(&TokenKind::RightBracket, parse_pattern);
            p.expect(&TokenKind::RightBracket);
            PatternKind::List(p.arena.alloc_patterns(patterns))
        }

        // Rest/spread: *name
        TokenKind::Star => {
            p.advance();
            PatternKind::Rest(match p.peek() {
                TokenKind::Ident(_) => Some(p.expect_ident().0),
                _ => None,
            })
        }

        _ => {
            p.error_expected("pattern", "expected pattern");
            p.advance();
            PatternKind::Wildcard
        }
    }
}
