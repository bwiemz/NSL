use nsl_ast::expr::*;
use nsl_ast::operator::{BinOp, UnaryOp};
use nsl_ast::Span;
use nsl_lexer::TokenKind;

use crate::parser::Parser;
use crate::pratt;

/// Parse an expression with minimum binding power 0.
pub fn parse_expr(p: &mut Parser) -> Expr {
    parse_expr_bp(p, 0)
}

/// An expression that stops at a trailing `if`: the iterable and conditions of
/// a comprehension, where `if` starts the next clause.
fn parse_expr_before_if(p: &mut Parser) -> Expr {
    parse_expr_bp(p, 1)
}

/// Parse an expression using Pratt parsing with the given minimum binding power.
///
/// Every recursive entry into the expression grammar — parenthesised or
/// bracketed operands, prefix operands, right-hand sides, lambda bodies —
/// comes through here, so this is where expression nesting is counted.
fn parse_expr_bp(p: &mut Parser, min_bp: u8) -> Expr {
    if !p.enter_nesting("expression") {
        return p.expr(ExprKind::Error, p.current_span());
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
fn parse_operator(p: &mut Parser, lhs: &mut Expr, min_bp: u8) -> Option<Expr> {
    let start = lhs.span;
    let mut take = |p: &Parser| std::mem::replace(lhs, p.expr(ExprKind::Error, start));
    let token = p.peek();

    // `x.name`, `x[i]`, `x(args)` bind tighter than any operator.
    match token {
        TokenKind::Dot => {
            let object = Box::new(take(p));
            p.advance();
            let (member, _) = p.expect_name();
            return Some(p.expr(ExprKind::MemberAccess { object, member }, p.since(start)));
        }
        TokenKind::LeftBracket => {
            let object = Box::new(take(p));
            p.advance();
            let index = Box::new(parse_subscript(p));
            p.expect(&TokenKind::RightBracket);
            return Some(p.expr(ExprKind::Subscript { object, index }, p.since(start)));
        }
        TokenKind::LeftParen => {
            let callee = Box::new(take(p));
            p.advance();
            let args = parse_args(p);
            p.expect(&TokenKind::RightParen);
            return Some(p.expr(ExprKind::Call { callee, args }, p.since(start)));
        }
        // `a if condition else b`, looser than every operator.
        TokenKind::If if min_bp == 0 => {
            let then_expr = Box::new(take(p));
            p.advance();
            let condition = Box::new(parse_expr_before_if(p));
            p.expect(&TokenKind::Else);
            let else_expr = Box::new(parse_expr(p));
            let kind = ExprKind::IfExpr { condition, then_expr, else_expr };
            return Some(p.expr(kind, p.since(start)));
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
    let left = Box::new(take(p));
    p.advance();
    if negated {
        p.advance();
    }

    // The end of a range is optional.
    if let TokenKind::DotDot | TokenKind::DotDotEq = token {
        let end = can_start_expr(p.peek()).then(|| Box::new(parse_expr_bp(p, r_bp)));
        let span = end.as_ref().map_or(start, |e| start.merge(e.span));
        let inclusive = matches!(token, TokenKind::DotDotEq);
        return Some(p.expr(ExprKind::Range { start: Some(left), end, inclusive }, span));
    }

    let right = parse_expr_bp(p, r_bp);
    let span = start.merge(right.span);
    let expr = match pratt::token_to_binop(token) {
        // `a < b < c` is `a < b and b < c`; `not in` negates afterwards, so it
        // does not chain.
        Some(op) if !negated => parse_comparison_chain(p, *left, op, right),
        Some(op) => p.expr(ExprKind::BinaryOp { left, op, right: Box::new(right) }, span),
        None => p.expr(ExprKind::Pipe { left, right: Box::new(right) }, span),
    };
    Some(if negated {
        p.expr(ExprKind::UnaryOp { op: UnaryOp::Not, operand: Box::new(expr) }, span)
    } else {
        expr
    })
}

fn binary(p: &Parser, left: Expr, op: BinOp, right: Expr) -> Expr {
    let span = left.span.merge(right.span);
    p.expr(ExprKind::BinaryOp { left: Box::new(left), op, right: Box::new(right) }, span)
}

/// `lhs op rhs`, where `a < b < c` is `a < b and b < c`.
fn parse_comparison_chain(p: &mut Parser, lhs: Expr, op: BinOp, rhs: Expr) -> Expr {
    let Some(middle) = chained_operand(&lhs).filter(|_| op.is_comparison()) else {
        return binary(p, lhs, op, rhs);
    };
    let Some(middle) = duplicate(p, middle) else {
        p.error(
            "the middle of a chained comparison must be a simple value",
            middle.span,
            "it is compared twice: bind it to a name first",
        );
        return binary(p, lhs, op, rhs);
    };
    let next = binary(p, middle, op, rhs);
    binary(p, lhs, BinOp::And, next)
}

/// The operand a comparison following `lhs` shares with it, when `lhs` is a
/// comparison or a chain of them. `(a < b) < c` is not a chain. An `and` can
/// only be the left side of a comparison when a chain built it, as `and`
/// binds more loosely.
fn chained_operand(lhs: &Expr) -> Option<&Expr> {
    match &lhs.kind {
        ExprKind::BinaryOp { op, right, .. } if op.is_comparison() => Some(right),
        ExprKind::BinaryOp { op: BinOp::And, right, .. } => chained_operand(right),
        _ => None,
    }
}

/// A copy, with node ids of its own, of an expression that is cheap and free
/// of side effects to evaluate twice; `None` for any other.
fn duplicate(p: &Parser, expr: &Expr) -> Option<Expr> {
    let copy = |e: &Expr| duplicate(p, e).map(Box::new);
    let kind = match &expr.kind {
        ExprKind::IntLiteral(_)
        | ExprKind::FloatLiteral(_)
        | ExprKind::StringLiteral(_)
        | ExprKind::BoolLiteral(_)
        | ExprKind::NoneLiteral
        | ExprKind::Ident(_)
        | ExprKind::SelfRef => expr.kind.clone(),
        ExprKind::Paren(inner) => ExprKind::Paren(copy(inner)?),
        ExprKind::UnaryOp { op, operand } => ExprKind::UnaryOp {
            op: *op,
            operand: copy(operand)?,
        },
        // Arithmetic only: a chain inside a chain would double at each level.
        ExprKind::BinaryOp { left, op, right }
            if !op.is_comparison() && !matches!(op, BinOp::And | BinOp::Or) =>
        {
            ExprKind::BinaryOp {
                left: copy(left)?,
                op: *op,
                right: copy(right)?,
            }
        }
        ExprKind::MemberAccess { object, member } => ExprKind::MemberAccess {
            object: copy(object)?,
            member: *member,
        },
        ExprKind::Subscript { object, index } => {
            let SubscriptKind::Index(i) = index.as_ref() else {
                return None;
            };
            ExprKind::Subscript {
                object: copy(object)?,
                index: Box::new(SubscriptKind::Index(*copy(i)?)),
            }
        }
        _ => return None,
    };
    Some(p.expr(kind, expr.span))
}

fn parse_prefix_or_atom(p: &mut Parser) -> Expr {
    let start = p.current_span();
    let token = p.peek();

    if let Some((op, bp)) = pratt::prefix_operator(token) {
        p.advance();
        let operand = Box::new(parse_expr_bp(p, bp));
        return p.expr(ExprKind::UnaryOp { op, operand }, p.since(start));
    }

    if let Some(kind) = literal(token) {
        p.advance();
        return p.expr(kind, start);
    }

    match token {
        TokenKind::Ident(sym) => {
            p.advance();
            p.expr(ExprKind::Ident((*sym).into()), start)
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
pub fn literal(token: &TokenKind) -> Option<ExprKind> {
    Some(match token {
        TokenKind::IntLiteral(v) => ExprKind::IntLiteral(*v),
        TokenKind::FloatLiteral(v) => ExprKind::FloatLiteral(*v),
        TokenKind::StringLiteral(s) => ExprKind::StringLiteral(s.clone()),
        TokenKind::True => ExprKind::BoolLiteral(true),
        TokenKind::False => ExprKind::BoolLiteral(false),
        TokenKind::None => ExprKind::NoneLiteral,
        _ => return None,
    })
}

/// `i`, `a:b`, `a:b:c`, or several of them separated by commas.
fn parse_subscript(p: &mut Parser) -> SubscriptKind {
    let mut dims = vec![parse_single_subscript(p)];
    while p.eat(&TokenKind::Comma) {
        dims.push(parse_single_subscript(p));
    }
    match dims.pop() {
        Some(only) if dims.is_empty() => only,
        last => {
            dims.extend(last);
            SubscriptKind::MultiDim(dims)
        }
    }
}

fn parse_single_subscript(p: &mut Parser) -> SubscriptKind {
    fn bound(p: &mut Parser) -> Option<Expr> {
        can_start_expr(p.peek()).then(|| parse_expr(p))
    }

    let lower = if p.at(&TokenKind::Colon) { None } else { Some(parse_expr(p)) };
    if !p.eat(&TokenKind::Colon) {
        return SubscriptKind::Index(lower.expect("no colon, so an index"));
    }
    let upper = bound(p);
    let step = if p.eat(&TokenKind::Colon) { bound(p) } else { None };
    SubscriptKind::Slice { lower, upper, step }
}

/// Call arguments, up to the closing parenthesis: `value` or `name=value`.
pub fn parse_args(p: &mut Parser) -> Vec<Arg> {
    p.comma_list(&TokenKind::RightParen, |p| {
        let start = p.current_span();
        let name = match (p.peek(), p.peek_at(1)) {
            (TokenKind::Ident(sym), TokenKind::Eq) => {
                p.advance();
                p.advance();
                Some((*sym).into())
            }
            _ => None,
        };
        let value = parse_expr(p);
        let span = start.merge(value.span);
        Arg { name, value, span }
    })
}

fn parse_paren_or_tuple(p: &mut Parser) -> Expr {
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
    let kind = match items.pop() {
        Some(inner) if !is_tuple => ExprKind::Paren(Box::new(inner)),
        last => {
            items.extend(last);
            ExprKind::TupleLiteral(items)
        }
    };
    p.expr(kind, p.since(start))
}

fn parse_list_or_comp(p: &mut Parser) -> Expr {
    let start = p.advance().span; // [
    let mut items = p.comma_list(&TokenKind::RightBracket, parse_expr);
    let kind = if items.len() == 1 && p.at(&TokenKind::For) {
        ExprKind::ListComp {
            element: Box::new(items.remove(0)),
            generators: parse_comp_generators(p),
        }
    } else {
        ExprKind::ListLiteral(items)
    };
    p.expect(&TokenKind::RightBracket);
    p.expr(kind, p.since(start))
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
        generators.push(CompGenerator { pattern, iterable, conditions });
    }
    generators
}

fn parse_dict(p: &mut Parser) -> Expr {
    let start = p.advance().span; // {
    let entries = p.comma_list(&TokenKind::RightBrace, |p| {
        let key = parse_expr(p);
        p.expect(&TokenKind::Colon);
        (key, parse_expr(p))
    });
    p.expect(&TokenKind::RightBrace);
    p.expr(ExprKind::DictLiteral(entries), p.since(start))
}

/// `|x, y: int| body`
fn parse_lambda(p: &mut Parser) -> Expr {
    let start = p.advance().span; // |
    let params = p.comma_list(&TokenKind::Bar, |p| {
        let (name, span) = p.expect_ident();
        let type_ann = p
            .eat(&TokenKind::Colon)
            .then(|| crate::types::parse_primary_type(p));
        LambdaParam { name, type_ann, span }
    });
    p.expect(&TokenKind::Bar);
    let body = Box::new(parse_expr(p));
    p.expr(ExprKind::Lambda { params, body }, p.since(start))
}

/// `if c:` and `else:` blocks whose last statements are the value.
///
/// The whole blocks are kept, so that the later stages can check that each
/// ends in a value without losing the statements before it.
fn parse_if_expr(p: &mut Parser) -> Expr {
    fn branch(p: &mut Parser) -> Expr {
        let block = p.colon_block();
        let span = block.span;
        p.expr(ExprKind::BlockExpr(block), span)
    }

    let start = p.advance().span; // if
    let condition = Box::new(parse_expr(p));
    let then_expr = Box::new(branch(p));
    let mut span = start.merge(then_expr.span);
    let else_expr = Box::new(if p.eat(&TokenKind::Else) {
        let expr = branch(p);
        span = start.merge(expr.span);
        expr
    } else {
        // An empty span tells this placeholder from a `none` in the source;
        // the checker refuses it where the expression is used as a value.
        p.expr(ExprKind::NoneLiteral, Span::new(start.file_id, start.start, start.start))
    });
    p.expr(ExprKind::IfExpr { condition, then_expr, else_expr }, span)
}

fn parse_fstring(p: &mut Parser) -> Expr {
    let start = p.advance().span; // f"
    let mut parts = Vec::new();
    loop {
        match p.peek() {
            TokenKind::FStringText(text) => {
                p.advance();
                parts.push(FStringPart::Text(text.clone()));
            }
            TokenKind::FStringExprStart => {
                p.advance();
                parts.push(FStringPart::Expr(parse_expr(p)));
                if let TokenKind::FStringFormatSpec(spec) = p.peek() {
                    let spec = spec.clone();
                    p.advance();
                    // `{x:}` is `{x}`.
                    if !spec.is_empty() {
                        parts.push(FStringPart::Spec(spec));
                    }
                }
                p.expect(&TokenKind::FStringExprEnd);
            }
            TokenKind::FStringEnd => {
                p.advance();
                return p.expr(ExprKind::FString(parts), p.since(start));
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
        || literal(kind).is_some()
        || matches!(
            kind,
            TokenKind::FStringStart
                | TokenKind::Ident(_)
                | TokenKind::SelfKw
                | TokenKind::LeftParen
                | TokenKind::LeftBracket
                | TokenKind::LeftBrace
                | TokenKind::Bar
                | TokenKind::If
        )
}
