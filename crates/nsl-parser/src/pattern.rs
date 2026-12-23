use nsl_ast::expr::ExprKind;
use nsl_ast::pattern::*;
use nsl_ast::Span;
use nsl_lexer::TokenKind;

use crate::expr::literal;
use crate::parser::Parser;

/// Parse a pattern (used in let, for, match, destructuring).
pub fn parse_pattern(p: &mut Parser) -> Pattern {
    let first = parse_primary_pattern(p);
    if !p.at(&TokenKind::Bar) {
        return first;
    }
    // Or pattern: a | b
    let start = first.span;
    let mut patterns = vec![first];
    while p.eat(&TokenKind::Bar) {
        patterns.push(parse_primary_pattern(p));
    }
    p.pattern(PatternKind::Or(patterns), p.since(start))
}

/// Every nested pattern (tuple, list and enum payloads) comes back through
/// here, so this is where pattern nesting is counted.
fn parse_primary_pattern(p: &mut Parser) -> Pattern {
    if !p.enter_nesting("pattern") {
        return p.pattern(PatternKind::Wildcard, p.current_span());
    }
    let start = p.current_span();
    let kind = parse_primary_pattern_kind(p, start);
    p.leave_nesting();
    p.pattern(kind, p.since(start))
}

fn parse_primary_pattern_kind(p: &mut Parser, start: Span) -> PatternKind {
    let literal_pattern =
        |p: &Parser, kind: ExprKind| PatternKind::Literal(Box::new(p.expr(kind, p.since(start))));

    let token = p.peek();
    if let Some(kind) = literal(token) {
        p.advance();
        return literal_pattern(p, kind);
    }

    match token {
        // Negative literals: -1, -3.14
        TokenKind::Minus => {
            p.advance();
            let kind = match p.peek() {
                TokenKind::IntLiteral(v) => ExprKind::IntLiteral(-v),
                TokenKind::FloatLiteral(v) => ExprKind::FloatLiteral(-v),
                _ => {
                    p.error("expected number after '-' in pattern", start, "expected numeric literal");
                    return PatternKind::Wildcard;
                }
            };
            p.advance();
            literal_pattern(p, kind)
        }

        // A binding `x`, or a variant: `Some(a)`, `Color.Red`, `Shape.Circle(r)`;
        // a lone `_` matches anything and binds nothing.
        TokenKind::Ident(_) => {
            let mut path = vec![p.expect_ident().0];
            while p.eat(&TokenKind::Dot) {
                path.push(p.expect_ident().0);
            }
            let underscore = p.intern("_");
            match p.optional_args(parse_pattern) {
                None if path == [underscore] => PatternKind::Wildcard,
                None if path.len() == 1 => PatternKind::Ident(path[0]),
                args => PatternKind::Constructor { path, args: args.unwrap_or_default() },
            }
        }

        // Tuple: (a, b, c)
        TokenKind::LeftParen => {
            PatternKind::Tuple(p.optional_args(parse_pattern).unwrap_or_default())
        }

        // List: [a, b, c]
        TokenKind::LeftBracket => {
            p.advance();
            let patterns = p.comma_list(&TokenKind::RightBracket, parse_pattern);
            p.expect(&TokenKind::RightBracket);
            PatternKind::List(patterns)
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
