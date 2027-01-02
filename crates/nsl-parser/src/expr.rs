use nsl_ast::expr::*;
use nsl_ast::operator::{BinOp, UnaryOp};
use nsl_ast::{ArgSlice, ExprId, Span, SubscriptId};
use nsl_lexer::TokenKind;

use crate::parser::Parser;
use crate::pratt;

/// Parse an expression with minimum binding power 0.
pub fn parse_expr(p: &mut Parser) -> ExprId {
    parse_expr_bp(p, 0)
}

/// An expression that stops at a trailing `if`: the iterable and conditions of
/// a comprehension, where `if` starts the next clause.
fn parse_expr_before_if(p: &mut Parser) -> ExprId {
    parse_expr_bp(p, 1)
}

/// Parse an expression using Pratt parsing with the given minimum binding power.
///
/// Every recursive entry into the expression grammar — parenthesised or
/// bracketed operands, prefix operands, right-hand sides, lambda bodies —
/// comes through here, so this is where expression nesting is counted.
fn parse_expr_bp(p: &mut Parser, min_bp: u8) -> ExprId {
    if !p.enter_nesting("expression") {
        let span = p.current_span();
        return p.expr(ExprKind::Error, span);
    }
    let mut lhs = parse_prefix_or_atom(p);
    while let Some(next) = parse_operator(p, &mut lhs, min_bp) {
        lhs = next;
    }
    p.leave_nesting();
    lhs
}

/// One operator applied to `lhs`, which is taken when there is one that binds
/// at least as tightly as `min_bp`.
fn parse_operator(p: &mut Parser, lhs: &mut ExprId, min_bp: u8) -> Option<ExprId> {
    let start = p.arena.expr_span(*lhs);
    let token = p.peek();

    // `x.name`, `x[i]`, `x(args)` bind tighter than any operator.
    match token {
        TokenKind::Dot => {
            let object = *lhs;
            p.advance();
            let (member, _) = p.expect_name();
            let span = p.since(start);
            return Some(p.expr(ExprKind::MemberAccess { object, member }, span));
        }
        TokenKind::LeftBracket => {
            let object = *lhs;
            p.advance();
            let index = parse_subscript(p);
            p.expect(&TokenKind::RightBracket);
            let span = p.since(start);
            return Some(p.expr(ExprKind::Subscript { object, index }, span));
        }
        TokenKind::LeftParen => {
            let callee = *lhs;
            p.advance();
            let args = parse_args(p);
            p.expect(&TokenKind::RightParen);
            let span = p.since(start);
            return Some(p.expr(ExprKind::Call { callee, args }, span));
        }
        // `x?` error / optional propagation
        TokenKind::Question => {
            let inner = *lhs;
            p.advance();
            let span = p.since(start);
            return Some(p.expr(ExprKind::TryPropagate(inner), span));
        }
        // `x catch { Pat => fallback, ... }`
        TokenKind::Ident(_) if p.word() == "catch" && matches!(p.peek_at(1), TokenKind::LeftBrace) => {
            let expr = *lhs;
            p.advance(); // catch
            p.advance(); // {
            let mut arms = Vec::new();
            while !matches!(p.peek(), TokenKind::RightBrace | TokenKind::Eof) {
                let arm_start = p.current_span();
                let pattern = crate::pattern::parse_pattern(p);
                p.expect(&TokenKind::FatArrow);
                let body = parse_expr(p);
                let arm_span = p.since(arm_start);
                arms.push(CatchArm { pattern, body, span: arm_span });
                let _ = p.eat(&TokenKind::Comma);
            }
            p.expect(&TokenKind::RightBrace);
            let arms = p.arena.alloc_catch_arms(arms);
            let span = p.since(start);
            return Some(p.expr(ExprKind::Catch { expr, arms }, span));
        }
        // `a if condition else b`, looser than every operator.
        TokenKind::If if min_bp == 0 => {
            let then_expr = *lhs;
            p.advance();
            let condition = parse_expr_before_if(p);
            p.expect(&TokenKind::Else);
            let else_expr = parse_expr(p);
            let kind = ExprKind::IfExpr { condition, then_expr, else_expr };
            let span = p.since(start);
            return Some(p.expr(kind, span));
        }
        _ => {}
    }

    // `not in` is one operator.
    let negated = matches!((token, p.peek_at(1)), (TokenKind::Not, TokenKind::In));
    let token = if negated { &TokenKind::In } else { token };
    let (l_bp, r_bp) = pratt::infix_binding_power(token)?;
    if l_bp < min_bp {
        return None;
    }
    let left = *lhs;
    p.advance();
    if negated {
        p.advance();
    }

    // The end of a range is optional.
    if let TokenKind::DotDot | TokenKind::DotDotEq = token {
        let end = can_start_expr(p.peek()).then(|| parse_expr_bp(p, r_bp));
        let span = end.map_or(start, |e| start.merge(p.arena.expr_span(e)));
        let inclusive = matches!(token, TokenKind::DotDotEq);
        return Some(p.expr(ExprKind::Range { start: Some(left), end, inclusive }, span));
    }

    let right = parse_expr_bp(p, r_bp);
    let span = start.merge(p.arena.expr_span(right));
    let expr = if matches!(token, TokenKind::QuestionQuestion) {
        p.expr(ExprKind::Coalesce { lhs: left, rhs: right }, span)
    } else {
        match pratt::token_to_binop(token) {
            // `a < b < c` is `a < b and b < c`; `not in` negates afterwards, so it
            // does not chain.
            Some(op) if !negated => parse_comparison_chain(p, left, op, right),
            Some(op) => p.expr(ExprKind::BinaryOp { left, op, right }, span),
            None => p.expr(ExprKind::Pipe { left, right }, span),
        }
    };
    Some(if negated {
        p.expr(ExprKind::UnaryOp { op: UnaryOp::Not, operand: expr }, span)
    } else {
        expr
    })
}

fn binary(p: &mut Parser, left: ExprId, op: BinOp, right: ExprId) -> ExprId {
    let span = p.arena.expr_span(left).merge(p.arena.expr_span(right));
    p.expr(ExprKind::BinaryOp { left, op, right }, span)
}

/// `lhs op rhs`, where `a < b < c` is `a < b and b < c`.
fn parse_comparison_chain(p: &mut Parser, lhs: ExprId, op: BinOp, rhs: ExprId) -> ExprId {
    let Some(middle) = chained_operand(p, lhs).filter(|_| op.is_comparison()) else {
        return binary(p, lhs, op, rhs);
    };
    let Some(middle_copy) = duplicate(p, middle) else {
        let span = p.arena.expr_span(middle);
        p.error(
            "the middle of a chained comparison must be a simple value",
            span,
            "it is compared twice: bind it to a name first",
        );
        return binary(p, lhs, op, rhs);
    };
    let next = binary(p, middle_copy, op, rhs);
    binary(p, lhs, BinOp::And, next)
}

/// The operand a comparison following `lhs` shares with it, when `lhs` is a
/// comparison or a chain of them. `(a < b) < c` is not a chain. An `and` can
/// only be the left side of a comparison when a chain built it, as `and`
/// binds more loosely.
fn chained_operand(p: &Parser, lhs: ExprId) -> Option<ExprId> {
    match *p.arena.expr_kind(lhs) {
        ExprKind::BinaryOp { op, right, .. } if op.is_comparison() => Some(right),
        ExprKind::BinaryOp { op: BinOp::And, right, .. } => chained_operand(p, right),
        _ => None,
    }
}

/// A copy, with node ids of its own, of an expression that is cheap and free
/// of side effects to evaluate twice; `None` for any other.
fn duplicate(p: &mut Parser, expr: ExprId) -> Option<ExprId> {
    let kind = *p.arena.expr_kind(expr);
    let span = p.arena.expr_span(expr);
    let new_kind = match kind {
        ExprKind::IntLiteral(_)
        | ExprKind::FloatLiteral(_)
        | ExprKind::StringLiteral(_)
        | ExprKind::BoolLiteral(_)
        | ExprKind::NoneLiteral
        | ExprKind::Ident(_)
        | ExprKind::SelfRef => kind,
        ExprKind::Paren(inner) => ExprKind::Paren(duplicate(p, inner)?),
        ExprKind::UnaryOp { op, operand } => ExprKind::UnaryOp {
            op,
            operand: duplicate(p, operand)?,
        },
        // Arithmetic only: a chain inside a chain would double at each level.
        ExprKind::BinaryOp { left, op, right }
            if !op.is_comparison() && !matches!(op, BinOp::And | BinOp::Or) =>
        {
            ExprKind::BinaryOp {
                left: duplicate(p, left)?,
                op,
                right: duplicate(p, right)?,
            }
        }
        ExprKind::MemberAccess { object, member } => ExprKind::MemberAccess {
            object: duplicate(p, object)?,
            member,
        },
        ExprKind::Subscript { object, index } => {
            let SubscriptKind::Index(i) = *p.arena.subscript(index) else {
                return None;
            };
            let new_obj = duplicate(p, object)?;
            let new_i = duplicate(p, i)?;
            let new_sub = p.arena.alloc_subscript(SubscriptKind::Index(new_i));
            ExprKind::Subscript {
                object: new_obj,
                index: new_sub,
            }
        }
        _ => return None,
    };
    Some(p.expr(new_kind, span))
}

fn parse_prefix_or_atom(p: &mut Parser) -> ExprId {
    let start = p.current_span();
    let token = p.peek();

    if let Some((op, bp)) = pratt::prefix_operator(token) {
        p.advance();
        let operand = parse_expr_bp(p, bp);
        let span = p.since(start);
        return p.expr(ExprKind::UnaryOp { op, operand }, span);
    }

    if let Some(kind) = literal(p, token) {
        p.advance();
        return p.expr(kind, start);
    }

    match token {
        TokenKind::Ident(sym) => {
            let sym = *sym;
            p.advance();
            p.expr(ExprKind::Ident(sym.into()), start)
        }
        TokenKind::SelfKw => {
            p.advance();
            p.expr(ExprKind::SelfRef, start)
        }
        TokenKind::FStringStart => parse_fstring(p),
        TokenKind::LeftParen => parse_paren_or_tuple(p),
        TokenKind::LeftBracket => parse_list_or_comp(p),
        TokenKind::LeftBrace => parse_dict(p),
        TokenKind::Bar => parse_lambda(p),
        TokenKind::If => parse_if_expr(p),
        _ => {
            p.error_expected("expression", "expected expression");
            p.advance();
            p.expr(ExprKind::Error, start)
        }
    }
}

/// The value of a token that is a whole literal, in an expression or a pattern.
pub fn literal(p: &mut Parser, token: &TokenKind) -> Option<ExprKind> {
    Some(match token {
        TokenKind::IntLiteral(v) => ExprKind::IntLiteral(*v),
        TokenKind::FloatLiteral(v) => ExprKind::FloatLiteral(*v),
        TokenKind::StringLiteral(s) => ExprKind::StringLiteral(p.intern_str(s)),
        TokenKind::True => ExprKind::BoolLiteral(true),
        TokenKind::False => ExprKind::BoolLiteral(false),
        TokenKind::None => ExprKind::NoneLiteral,
        _ => return None,
    })
}

/// `i`, `a:b`, `a:b:c`, or several of them separated by commas.
fn parse_subscript(p: &mut Parser) -> SubscriptId {
    let mut dims = vec![parse_single_subscript(p)];
    while p.eat(&TokenKind::Comma) {
        dims.push(parse_single_subscript(p));
    }
    if dims.len() == 1 {
        dims.pop().unwrap()
    } else {
        let slice = p.arena.alloc_subscripts(dims);
        p.arena.alloc_subscript(SubscriptKind::MultiDim(slice))
    }
}

fn parse_single_subscript(p: &mut Parser) -> SubscriptId {
    fn bound(p: &mut Parser) -> Option<ExprId> {
        can_start_expr(p.peek()).then(|| parse_expr(p))
    }

    let lower = if p.at(&TokenKind::Colon) { None } else { Some(parse_expr(p)) };
    if !p.eat(&TokenKind::Colon) {
        return p.arena.alloc_subscript(SubscriptKind::Index(lower.expect("no colon, so an index")));
    }
    let upper = bound(p);
    let step = if p.eat(&TokenKind::Colon) { bound(p) } else { None };
    p.arena.alloc_subscript(SubscriptKind::Slice { lower, upper, step })
}

/// Call arguments, up to the closing parenthesis: `value`, `name: value`, or `name=value`.
pub fn parse_args(p: &mut Parser) -> ArgSlice {
    let args = p.comma_list(&TokenKind::RightParen, |p| {
        let start = p.current_span();
        let name = match (p.peek(), p.peek_at(1)) {
            (TokenKind::Ident(sym), TokenKind::Eq | TokenKind::Colon) => {
                let sym = *sym;
                p.advance();
                p.advance();
                Some(sym.into())
            }
            _ => None,
        };
        let value = parse_expr(p);
        let span = start.merge(p.arena.expr_span(value));
        Arg { name, value, span }
    });
    p.arena.alloc_args(args)
}

fn parse_paren_or_tuple(p: &mut Parser) -> ExprId {
    let start = p.advance().span; // (
    let mut items = Vec::new();
    let mut is_tuple = p.at(&TokenKind::RightParen);
    while !p.at_any(&[TokenKind::RightParen, TokenKind::Eof]) {
        items.push(parse_expr(p));
        if !p.eat(&TokenKind::Comma) {
            break;
        }
        is_tuple = true;
    }
    p.expect(&TokenKind::RightParen);
    let kind = if items.len() == 1 && !is_tuple {
        ExprKind::Paren(items[0])
    } else {
        ExprKind::TupleLiteral(p.arena.alloc_exprs(items))
    };
    let span = p.since(start);
    p.expr(kind, span)
}

fn parse_list_or_comp(p: &mut Parser) -> ExprId {
    let start = p.advance().span; // [
    let mut items = p.comma_list(&TokenKind::RightBracket, parse_expr);
    let kind = if items.len() == 1 && p.at(&TokenKind::For) {
        let element = items.remove(0);
        let generators = parse_comp_generators(p);
        ExprKind::ListComp {
            element,
            generators: p.arena.alloc_comp_gens(generators),
        }
    } else {
        ExprKind::ListLiteral(p.arena.alloc_exprs(items))
    };
    p.expect(&TokenKind::RightBracket);
    let span = p.since(start);
    p.expr(kind, span)
}

fn parse_comp_generators(p: &mut Parser) -> Vec<CompGenerator> {
    let mut generators = Vec::new();
    while p.eat(&TokenKind::For) {
        let pattern = crate::pattern::parse_pattern(p);
        p.expect(&TokenKind::In);
        let iterable = parse_expr_before_if(p);
        let mut conditions = Vec::new();
        while p.eat(&TokenKind::If) {
            conditions.push(parse_expr_before_if(p));
        }
        generators.push(CompGenerator {
            pattern,
            iterable,
            conditions: p.arena.alloc_exprs(conditions),
        });
    }
    generators
}

fn parse_dict(p: &mut Parser) -> ExprId {
    let start = p.advance().span; // {
    let entries = p.comma_list(&TokenKind::RightBrace, |p| {
        let key = parse_expr(p);
        p.expect(&TokenKind::Colon);
        (key, parse_expr(p))
    });
    p.expect(&TokenKind::RightBrace);
    let slice = p.arena.alloc_pair_exprs(entries);
    let span = p.since(start);
    p.expr(ExprKind::DictLiteral(slice), span)
}

/// `|x, y: int| body`
fn parse_lambda(p: &mut Parser) -> ExprId {
    let start = p.advance().span; // |
    let params = p.comma_list(&TokenKind::Bar, |p| {
        let (name, span) = p.expect_ident();
        let type_ann = p
            .eat(&TokenKind::Colon)
            .then(|| crate::types::parse_primary_type(p));
        LambdaParam { name, type_ann, span }
    });
    p.expect(&TokenKind::Bar);
    let body = parse_expr(p);
    let params = p.arena.alloc_lambda_params(params);
    let span = p.since(start);
    p.expr(ExprKind::Lambda { params, body }, span)
}

/// `if c:` and `else:` blocks whose last statements are the value.
///
/// The whole blocks are kept, so that the later stages can check that each
/// ends in a value without losing the statements before it.
fn parse_if_expr(p: &mut Parser) -> ExprId {
    fn branch(p: &mut Parser) -> ExprId {
        let block = p.colon_block();
        let span = block.span;
        p.expr(ExprKind::BlockExpr(block), span)
    }

    let start = p.advance().span; // if
    let condition = parse_expr(p);
    let then_expr = branch(p);
    let mut span = start.merge(p.arena.expr_span(then_expr));
    let else_expr = if p.eat(&TokenKind::Else) {
        let expr = branch(p);
        span = start.merge(p.arena.expr_span(expr));
        expr
    } else {
        // An empty span tells this placeholder from a `none` in the source;
        // the checker refuses it where the expression is used as a value.
        p.expr(ExprKind::NoneLiteral, Span::new(start.file_id, start.start, start.start))
    };
    p.expr(ExprKind::IfExpr { condition, then_expr, else_expr }, span)
}

fn parse_fstring(p: &mut Parser) -> ExprId {
    let start = p.advance().span; // f"
    let mut parts = Vec::new();
    loop {
        match p.peek() {
            TokenKind::FStringText(text) => {
                let text = text.clone();
                p.advance();
                parts.push(FStringPart::Text(p.intern_str(&text)));
            }
            TokenKind::FStringExprStart => {
                p.advance();
                parts.push(FStringPart::Expr(parse_expr(p)));
                if let TokenKind::FStringFormatSpec(spec) = p.peek() {
                    let spec = spec.clone();
                    p.advance();
                    // `{x:}` is `{x}`.
                    if !spec.is_empty() {
                        parts.push(FStringPart::Spec(p.intern_str(&spec)));
                    }
                }
                p.expect(&TokenKind::FStringExprEnd);
            }
            TokenKind::FStringEnd => {
                p.advance();
                let parts = p.arena.alloc_fstring_parts(parts);
                let span = p.since(start);
                return p.expr(ExprKind::FString(parts), span);
            }
            _ => {
                p.error("unexpected token in f-string", p.current_span(), "here");
                return p.expr(ExprKind::Error, start);
            }
        }
    }
}

fn can_start_expr(kind: &TokenKind) -> bool {
    pratt::prefix_operator(kind).is_some()
        || matches!(
            kind,
            TokenKind::IntLiteral(_)
                | TokenKind::FloatLiteral(_)
                | TokenKind::StringLiteral(_)
                | TokenKind::True
                | TokenKind::False
                | TokenKind::None
                | TokenKind::FStringStart
                | TokenKind::Ident(_)
                | TokenKind::SelfKw
                | TokenKind::LeftParen
                | TokenKind::LeftBracket
                | TokenKind::LeftBrace
                | TokenKind::Bar
                | TokenKind::If
        )
}
