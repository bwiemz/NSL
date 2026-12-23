use nsl_ast::block::GradBlock;
use nsl_ast::decl::Decorator;
use nsl_ast::expr::{Expr, ExprKind, MatchArm};
use nsl_ast::operator::AssignOp;
use nsl_ast::pattern::Pattern;
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::Span;
use nsl_lexer::TokenKind;

use crate::expr::{parse_args, parse_expr};
use crate::parser::Parser;
use crate::{block, decl};

/// Parse a single statement.
///
/// Every statement — top-level, in a block, in a `train:`/`distill:` body,
/// in a `datatype` method — comes through here, so this is where statement
/// nesting is counted; `Parser::block` counts the blocks between statements,
/// and the two together bound every statement-level recursion.
pub fn parse_stmt(p: &mut Parser) -> Stmt {
    if !p.enter_nesting("statement") {
        let span = p.current_span();
        return p.stmt(StmtKind::Expr(p.expr(ExprKind::Error, span)), span);
    }
    let start = p.current_span();
    let (kind, is_line) = parse_stmt_kind(p);
    let span = match &kind {
        StmtKind::Decorated { stmt, .. } => start.merge(stmt.span),
        _ => p.since(start),
    };
    let stmt = p.stmt(kind, span);
    if is_line {
        p.expect_end_of_stmt();
    }
    p.leave_nesting();
    stmt
}

/// A statement, and whether it is one line rather than a header and a body:
/// a line must be followed by the end of the line.
fn parse_stmt_kind(p: &mut Parser) -> (StmtKind, bool) {
    let block = |kind| (kind, false);
    let line = |kind| (kind, true);
    match p.peek() {
        TokenKind::At => {
            let decorators = parse_decorators(p);
            let stmt = Box::new(parse_stmt(p));
            block(StmtKind::Decorated { decorators, stmt })
        }
        TokenKind::Let | TokenKind::Const => parse_var_decl(p),
        TokenKind::Fn => block(StmtKind::FnDef(decl::parse_fn_def(p))),
        TokenKind::Struct => block(decl::parse_struct_def(p)),
        TokenKind::Enum => block(decl::parse_enum_def(p)),
        TokenKind::If => block(parse_if(p)),
        TokenKind::For => block(parse_for(p)),
        TokenKind::While => block(parse_while(p)),
        TokenKind::Match => block(parse_match(p)),
        TokenKind::Import => line(decl::parse_import(p)),
        TokenKind::From => line(decl::parse_from_import(p)),
        TokenKind::Return => {
            p.advance();
            line(StmtKind::Return((!p.at_line_end()).then(|| parse_expr(p))))
        }
        TokenKind::Break => {
            p.advance();
            line(StmtKind::Break)
        }
        TokenKind::Continue => {
            p.advance();
            line(StmtKind::Continue)
        }
        // An empty statement. A bare name does nothing either, so this
        // takes no meaning from a variable called `pass`.
        TokenKind::Ident(_) if p.word() == "pass" && p.is_last_on_line() => {
            let span = p.advance().span;
            line(StmtKind::Expr(p.expr(ExprKind::NoneLiteral, span)))
        }
        TokenKind::Ident(_) => match parse_word_stmt(p) {
            Some(kind) => block(kind),
            None => line(parse_expr_or_assign(p)),
        },
        _ => line(parse_expr_or_assign(p)),
    }
}

/// A statement headed by a word that is a keyword only there: `model Net:`,
/// `train(...):`. `None` when the word is a name after all.
fn parse_word_stmt(p: &mut Parser) -> Option<StmtKind> {
    // `word Name` is never an expression, and neither is `word:`.
    let before_name = matches!(p.peek_at(1), TokenKind::Ident(_));
    let named = before_name || matches!(p.peek_at(1), TokenKind::Colon);
    let parse: fn(&mut Parser) -> StmtKind = match p.word() {
        "model" if named => decl::parse_model_def,
        "kernel" if named => block::parse_kernel_def,
        "quant" if named => block::parse_quant_block,
        "dataset" if named => block::parse_dataset_def,
        "datatype" if named => block::parse_datatype_def,
        "serve" if named => block::parse_serve_block,
        "train" if before_name || p.at_block_header() => block::parse_train_block,
        "distill" if before_name || p.at_block_header() => block::parse_distill_block,
        "grad" if p.at_block_header() => |p| parse_grad_block(p, p.current_span(), None),
        word => {
            let reason = removed_word(word)?;
            let next = p.peek_at(1);
            if !named && next.keyword().is_none() && crate::expr::literal(next).is_none() {
                return None;
            }
            let word = word.to_string();
            return Some(refuse_removed_word(p, &word, reason));
        }
    };
    Some(parse(p))
}

/// Why a statement that starts with `word` is refused. These were keywords,
/// and a program that still uses one gets the reason rather than the syntax
/// error that an unknown name followed by another would give.
fn removed_word(word: &str) -> Option<&'static str> {
    Some(match word {
        "agent" => {
            "`agent` blocks were removed with the agents subsystem (M56) in the \
             Phase 0.6 scope freeze; the code is preserved at tag \
             `attic/scope-freeze-2026-10`. Remove the block"
        }
        "tokenizer" => {
            "`tokenizer` blocks were removed: nothing read them, so the tokenizer a \
             program described was never built. Import `nsl.tokenize.tokenizer` instead"
        }
        "trait" => {
            "`trait` was removed: nothing could implement or use one. Remove the block"
        }
        "async" => {
            "`async` functions were removed: a call to one ran to completion before it \
             returned, like any other. Remove the word"
        }
        "yield" => "`yield` was removed: it never compiled. Return a list instead",
        "pub" | "priv" => {
            "`pub` and `priv` were removed: they had no effect, and every top-level \
             name of a module can be imported. Remove the word"
        }
        _ => return None,
    })
}

fn refuse_removed_word(p: &mut Parser, word: &str, reason: &str) -> StmtKind {
    let start = p.current_span();
    p.error(reason, start, &format!("`{word}` is no longer part of the language"));
    p.advance();
    if let "pub" | "priv" | "async" = word {
        // The rest is an ordinary declaration.
        return parse_stmt(p).kind;
    }
    // The header and its indented body are one refused construct. Dropping
    // both keeps every field and method in the body from reporting an error
    // of its own, and leaves the parser on the statement after the block.
    p.skip_to_next_line();
    StmtKind::Expr(p.expr(ExprKind::Error, p.since(start)))
}

fn parse_var_decl(p: &mut Parser) -> (StmtKind, bool) {
    let start = p.current_span();
    let is_const = matches!(p.advance().kind, TokenKind::Const);
    if p.word() == "mut" && matches!(p.peek_at(1), TokenKind::Ident(_)) {
        let span = p.advance().span;
        p.error("`let` variables are mutable already", span, "remove `mut`");
    }
    let pattern = crate::pattern::parse_pattern(p);
    let type_ann = p
        .eat(&TokenKind::Colon)
        .then(|| crate::types::parse_type(p));
    let mut value = None;
    if p.eat(&TokenKind::Eq) {
        // `let loss, grads = grad(targets):`
        if p.word() == "grad" && p.at_block_header() {
            return (parse_grad_block(p, start, Some(pattern)), false);
        }
        value = Some(parse_expr(p));
    }
    (StmtKind::VarDecl { is_const, pattern, type_ann, value }, true)
}

/// `grad(targets):` and a body, with the names `let` binds its results to.
fn parse_grad_block(p: &mut Parser, start: Span, outputs: Option<Pattern>) -> StmtKind {
    p.advance(); // grad
    p.expect(&TokenKind::LeftParen);
    let targets = parse_expr(p);
    p.expect(&TokenKind::RightParen);
    let body = p.colon_block();
    StmtKind::GradBlock(GradBlock { outputs, targets, span: start.merge(body.span), body })
}

fn parse_if(p: &mut Parser) -> StmtKind {
    p.advance(); // if
    let condition = parse_expr(p);
    let then_block = p.colon_block();

    let mut elif_clauses = Vec::new();
    while p.eat_on_next_line(&TokenKind::Elif) {
        let condition = parse_expr(p);
        elif_clauses.push((condition, p.colon_block()));
    }
    let else_block = p
        .eat_on_next_line(&TokenKind::Else)
        .then(|| p.colon_block());
    StmtKind::If { condition, then_block, elif_clauses, else_block }
}

fn parse_for(p: &mut Parser) -> StmtKind {
    p.advance(); // for
    let pattern = crate::pattern::parse_pattern(p);
    p.expect(&TokenKind::In);
    let iterable = parse_expr(p);
    StmtKind::For { pattern, iterable, body: p.colon_block() }
}

fn parse_while(p: &mut Parser) -> StmtKind {
    p.advance(); // while
    if p.eat(&TokenKind::Let) {
        let pattern = crate::pattern::parse_pattern(p);
        p.expect(&TokenKind::Eq);
        let expr = parse_expr(p);
        return StmtKind::WhileLet { pattern, expr, body: p.colon_block() };
    }
    let condition = parse_expr(p);
    StmtKind::While { condition, body: p.colon_block() }
}

fn parse_match(p: &mut Parser) -> StmtKind {
    p.advance(); // match
    let subject = parse_expr(p);
    p.expect(&TokenKind::Colon);
    p.skip_newlines();
    p.expect(&TokenKind::Indent);
    p.skip_newlines();

    let mut arms = Vec::new();
    while p.at(&TokenKind::Case) {
        let start = p.advance().span;
        let pattern = crate::pattern::parse_pattern(p);
        let guard = p.eat(&TokenKind::If).then(|| parse_expr(p));
        let body = p.colon_block();
        arms.push(MatchArm { pattern, guard, body, span: p.since(start) });
        p.skip_newlines();
    }
    p.eat(&TokenKind::Dedent);
    StmtKind::Match { subject, arms }
}

/// Check whether an expression is a valid assignment target.
fn is_valid_assign_target(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Ident(_) | ExprKind::MemberAccess { .. } | ExprKind::Subscript { .. } => true,
        ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items) => {
            items.iter().all(is_valid_assign_target)
        }
        _ => false,
    }
}

fn parse_expr_or_assign(p: &mut Parser) -> StmtKind {
    let target = parse_expr(p);
    let op = match p.peek() {
        TokenKind::Eq => AssignOp::Assign,
        TokenKind::PlusEq => AssignOp::AddAssign,
        TokenKind::MinusEq => AssignOp::SubAssign,
        TokenKind::StarEq => AssignOp::MulAssign,
        TokenKind::SlashEq => AssignOp::DivAssign,
        TokenKind::DoubleSlashEq => AssignOp::FloorDivAssign,
        TokenKind::PercentEq => AssignOp::ModAssign,
        _ => return StmtKind::Expr(target),
    };
    if !is_valid_assign_target(&target) {
        p.error("invalid assignment target", target.span, "not assignable");
    }
    p.advance();
    StmtKind::Assign { target, op, value: parse_expr(p) }
}

/// `@name(args)` lines, each on its own line above what they decorate.
pub fn parse_decorators(p: &mut Parser) -> Vec<Decorator> {
    let mut decorators = Vec::new();
    while p.at(&TokenKind::At) {
        let start = p.advance().span;
        let mut name = vec![p.expect_ident().0];
        while p.eat(&TokenKind::Dot) {
            name.push(p.expect_name().0);
        }
        let args = p.eat(&TokenKind::LeftParen).then(|| {
            let args = parse_args(p);
            p.expect(&TokenKind::RightParen);
            args
        });
        decorators.push(Decorator { name, args, span: p.since(start) });
        p.skip_newlines();
    }
    decorators
}
