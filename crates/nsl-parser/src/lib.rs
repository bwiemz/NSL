pub mod block;
pub mod decl;
pub mod expr;
pub mod parser;
pub mod pattern;
pub mod pratt;
pub mod stmt;
pub mod types;

use nsl_ast::Module;
use nsl_errors::{Diagnostic, Span};
use nsl_lexer::{Interner, Token, TokenKind};

pub struct ParseResult {
    pub module: Module,
    pub diagnostics: Vec<Diagnostic>,
}

/// Parse a stream of tokens into an AST Module.
pub fn parse(tokens: &[Token], interner: &mut Interner) -> ParseResult {
    let mut p = parser::Parser::new(tokens, interner);
    p.skip_newlines();

    let mut stmts = Vec::new();
    while !p.at(&TokenKind::Eof) {
        stmts.push(stmt::parse_stmt(&mut p));
        p.skip_newlines();
    }

    let span = match (stmts.first(), stmts.last()) {
        (Some(&first), Some(&last)) => p.arena.stmt_span(first).merge(p.arena.stmt_span(last)),
        _ => Span::DUMMY,
    };

    let stmts = p.arena.alloc_stmts(stmts);
    let arena = std::mem::take(&mut p.arena);
    ParseResult {
        module: Module::new(arena, stmts, span),
        diagnostics: p.finish(),
    }
}
