use nsl_ast::block::GradBlock;
use nsl_ast::decl::Decorator;
use nsl_ast::expr::{Arg, ExprKind, MatchArm};
use nsl_ast::operator::AssignOp;
use nsl_ast::stmt::{Provider, StmtKind};
use nsl_ast::{DecoratorSlice, ExprId, PatternId, Span, StmtId};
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
pub fn parse_stmt(p: &mut Parser) -> StmtId {
    if !p.enter_nesting("statement") {
        let span = p.current_span();
        let err = p.expr(ExprKind::Error, span);
        return p.stmt(StmtKind::Expr(err), span);
    }
    let start = p.current_span();
    let (kind, is_line) = parse_stmt_kind(p);
    let span = match kind {
        StmtKind::Decorated { stmt, .. } => start.merge(p.arena.stmt_span(stmt)),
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
            let stmt = parse_stmt(p);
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
            let e = p.expr(ExprKind::NoneLiteral, span);
            line(StmtKind::Expr(e))
        }
        TokenKind::Ident(_)
            if p.word() == "fail"
                && !matches!(
                    p.peek_at(1),
                    TokenKind::Eq
                        | TokenKind::PlusEq
                        | TokenKind::MinusEq
                        | TokenKind::StarEq
                        | TokenKind::SlashEq
                        | TokenKind::DoubleSlashEq
                        | TokenKind::PercentEq
                        | TokenKind::LeftParen
                        | TokenKind::Dot
                        | TokenKind::LeftBracket
                        | TokenKind::Colon
                        | TokenKind::Newline
                        | TokenKind::Dedent
                        | TokenKind::Eof
                ) =>
        {
            p.advance();
            line(StmtKind::Fail(parse_expr(p)))
        }
        TokenKind::Ident(_)
            if p.word() == "assert"
                && !matches!(
                    p.peek_at(1),
                    TokenKind::Eq
                        | TokenKind::PlusEq
                        | TokenKind::MinusEq
                        | TokenKind::StarEq
                        | TokenKind::SlashEq
                        | TokenKind::DoubleSlashEq
                        | TokenKind::PercentEq
                        | TokenKind::LeftParen
                        | TokenKind::Dot
                        | TokenKind::LeftBracket
                        | TokenKind::Colon
                        | TokenKind::Newline
                        | TokenKind::Dedent
                        | TokenKind::Eof
                ) =>
        {
            let assert_tok = p.advance();
            let assert_sym = match assert_tok.kind {
                TokenKind::Ident(s) => s.into(),
                _ => unreachable!(),
            };
            let assert_span = assert_tok.span;
            let cond = parse_expr(p);
            let cond_span = p.arena.expr_span(cond);
            let mut args = vec![Arg { name: None, value: cond, span: cond_span }];
            if p.eat(&TokenKind::Comma) {
                let msg = parse_expr(p);
                let msg_span = p.arena.expr_span(msg);
                args.push(Arg { name: None, value: msg, span: msg_span });
            }
            let callee = p.expr(ExprKind::Ident(assert_sym), assert_span);
            let args = p.arena.alloc_args(args);
            let call = p.expr(ExprKind::Call { callee, args }, p.since(assert_span));
            line(StmtKind::Expr(call))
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
        "provide" if matches!(p.peek_at(1), TokenKind::LeftBrace) => parse_provide_stmt,
        "with"
            if matches!(p.peek_at(1), TokenKind::Ident(_))
                && matches!(p.peek_at(2), TokenKind::Colon)
                && matches!(
                    match p.peek_at(1) {
                        TokenKind::Ident(s) => p.interner.resolve(*s).unwrap_or(""),
                        _ => "",
                    },
                    "grad" | "no_grad"
                ) =>
        {
            parse_with_grad_stmt
        }
        word => {
            let reason = removed_word(word)?;
            let next = p.peek_at(1);
            if !named && next.keyword().is_none() && !matches!(
                next,
                TokenKind::IntLiteral(_)
                    | TokenKind::FloatLiteral(_)
                    | TokenKind::StringLiteral(_)
                    | TokenKind::True
                    | TokenKind::False
                    | TokenKind::None
            ) {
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
        let s = parse_stmt(p);
        return *p.arena.stmt_kind(s);
    }
    // The header and its indented body are one refused construct. Dropping
    // both keeps every field and method in the body from reporting an error
    // of its own, and leaves the parser on the statement after the block.
    p.skip_to_next_line();
    let span = p.since(start);
    let err = p.expr(ExprKind::Error, span);
    StmtKind::Expr(err)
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

/// `provide { Gpu(0), Seed(42) }:` and a body.
fn parse_provide_stmt(p: &mut Parser) -> StmtKind {
    p.advance(); // provide
    p.expect(&TokenKind::LeftBrace);
    let providers = p.comma_list(&TokenKind::RightBrace, |p| {
        let start = p.current_span();
        let (name, _) = p.expect_ident();
        let args = p
            .eat(&TokenKind::LeftParen)
            .then(|| {
                let a = parse_args(p);
                p.expect(&TokenKind::RightParen);
                a
            })
            .unwrap_or(nsl_ast::ArgSlice::EMPTY);
        Provider {
            name,
            args,
            span: p.since(start),
        }
    });
    p.expect(&TokenKind::RightBrace);
    let body = p.colon_block();
    StmtKind::Provide {
        providers: p.arena.alloc_providers(providers),
        body,
    }
}

/// `with grad:` or `with no_grad:` and a body.
fn parse_with_grad_stmt(p: &mut Parser) -> StmtKind {
    p.advance(); // with
    let enabled = p.word() == "grad";
    p.advance(); // grad | no_grad
    let body = p.colon_block();
    StmtKind::WithGrad { enabled, body }
}

/// `grad(targets):` and a body, with the names `let` binds its results to.
fn parse_grad_block(p: &mut Parser, start: Span, outputs: Option<PatternId>) -> StmtKind {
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
    StmtKind::If {
        condition,
        then_block,
        elif_clauses: p.arena.alloc_elifs(elif_clauses),
        else_block,
    }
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
    StmtKind::Match { subject, arms: p.arena.alloc_match_arms(arms) }
}

/// Check whether an expression is a valid assignment target.
fn is_valid_assign_target(arena: &nsl_ast::AstArena, expr: ExprId) -> bool {
    match *arena.expr_kind(expr) {
        ExprKind::Ident(_) | ExprKind::MemberAccess { .. } | ExprKind::Subscript { .. } => true,
        ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items) => {
            arena.exprs(items).iter().all(|&item| is_valid_assign_target(arena, item))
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
    if !is_valid_assign_target(&p.arena, target) {
        let span = p.arena.expr_span(target);
        p.error("invalid assignment target", span, "not assignable");
    }
    p.advance();
    StmtKind::Assign { target, op, value: parse_expr(p) }
}

/// `@name(args)` lines, each on its own line above what they decorate.
pub fn parse_decorators(p: &mut Parser) -> DecoratorSlice {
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
        let name = p.arena.alloc_symbols(name);
        decorators.push(Decorator { name, args, span: p.since(start) });
        p.skip_newlines();
    }
    p.arena.alloc_decorators(decorators)
}
