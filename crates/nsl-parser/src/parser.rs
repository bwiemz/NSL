use nsl_ast::expr::ExprKind;
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::types::TypeExprKind;
use nsl_ast::{AstArena, ExprId, PatternId, Span, StmtId, StrId, Symbol, TypeExprId};
use nsl_errors::Diagnostic;
use nsl_lexer::{Interner, Token, TokenKind};

/// Sentinel for an empty token stream, or one that does not end in `Eof`.
///
/// Its span is `Span::DUMMY`, which is in `FileId(0)` — merging it with a
/// span from any other file panics — so the parser must not otherwise
/// reach it: the lexer ends every stream with an `Eof` token, and
/// `advance` never steps past it.
const EOF_TOKEN: Token = Token {
    kind: TokenKind::Eof,
    span: Span::DUMMY,
};

/// The deepest nesting the parser accepts: statements, expressions,
/// blocks, types and patterns together, the outermost counting as level
/// one, so a nested `if` costs two levels (the statement and its block)
/// and a parenthesis one. One level more is refused with a diagnostic and
/// parsing stops.
///
/// The parser is recursive descent, so every level costs a few stack
/// frames and nothing else bounds it; at two thousand levels — found by
/// the parse fuzz target — it segfaults. The budget is set by the tightest
/// stack the parser runs on, `cargo test`'s 2 MB threads with the debug
/// build (`nsl` itself runs on a 16 MB thread): at this limit the
/// hungriest shape, nested tuple patterns, uses about 1 MB of that and
/// the others 200–700 KB; the release build needs at most 210 KB for any
/// shape. `tests/nesting_limit.rs` parses every nesting shape at the
/// limit on such a thread, so the margin is checked on every platform CI
/// runs, not assumed. When the limit was set, the deepest of the 418
/// tracked `.nsl` files (`stdlib/nsl/optim/muon.nsl`) nested 13 levels.
///
/// This bounds the parser's recursion, which is also the depth of any
/// *nested* construct in the tree. A flat chain — `a + b + c + …`, `x.a.b.c`,
/// `x |> f |> g` — parses in a loop and builds a tree as deep as the chain
/// is long without ever nesting; later passes that recurse over the tree
/// have no such bound.
pub const MAX_NESTING: u32 = 128;

fn ends_line(kind: &TokenKind) -> bool {
    matches!(kind, TokenKind::Newline | TokenKind::Dedent | TokenKind::Eof)
}

/// The core parser state.
pub struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    pub diagnostics: Vec<Diagnostic>,
    pub interner: &'a mut Interner,
    pub arena: AstArena,
    /// Current nesting level; see `enter_nesting`.
    depth: u32,
    /// Index in `diagnostics` of the nesting-limit error, once it has been
    /// reported.
    nesting_overflow: Option<usize>,
}

impl<'a> Parser<'a> {
    pub fn new(tokens: &'a [Token], interner: &'a mut Interner) -> Self {
        Self {
            tokens,
            pos: 0,
            diagnostics: Vec::new(),
            interner,
            arena: AstArena::new(),
            depth: 0,
            nesting_overflow: None,
        }
    }

    /// The diagnostics to report, once parsing is finished.
    ///
    /// After the nesting limit was hit, the recursion unwinds through every
    /// open construct, and each would report a bogus "expected `)`, found
    /// end of file"; those are dropped, keeping everything reported before
    /// the limit and the limit error itself. A check that runs on a
    /// construct *after* its inner parse returns (the `&&T` borrow errors
    /// in `types.rs`) goes with the cascade when that inner parse is the
    /// one that hit the limit; it fires again once the nesting is reduced.
    pub fn finish(self) -> Vec<Diagnostic> {
        let mut diagnostics = self.diagnostics;
        if let Some(at) = self.nesting_overflow {
            diagnostics.truncate(at + 1);
        }
        diagnostics
    }

    // === Token inspection ===

    pub fn peek(&self) -> &'a TokenKind {
        self.peek_at(0)
    }

    pub fn peek_at(&self, offset: usize) -> &'a TokenKind {
        &self.tokens.get(self.pos + offset).unwrap_or(&EOF_TOKEN).kind
    }

    pub fn at(&self, kind: &TokenKind) -> bool {
        std::mem::discriminant(self.peek()) == std::mem::discriminant(kind)
    }

    pub fn at_any(&self, kinds: &[TokenKind]) -> bool {
        kinds.iter().any(|k| self.at(k))
    }

    pub fn current_span(&self) -> Span {
        self.tokens.get(self.pos).unwrap_or(&EOF_TOKEN).span
    }

    pub fn prev_span(&self) -> Span {
        match self.pos {
            0 => Span::DUMMY,
            pos => self.tokens[pos - 1].span,
        }
    }

    /// The identifier under the cursor, or `""` when it is another token.
    ///
    /// Block keywords (`model`, `train`, `kernel`, ...), section names and
    /// decorator names are ordinary identifiers to the lexer, so that
    /// `cfg.model` or a parameter called `device` need no escape; the
    /// parser recognises them by their text where they mean something.
    pub fn word(&self) -> &str {
        match self.peek() {
            TokenKind::Ident(sym) => self.interner.resolve(*sym).unwrap_or(""),
            _ => "",
        }
    }

    /// Whether the word under the cursor heads a block: `word:` or
    /// `word(...):`. A header whose colon is missing counts when an indented
    /// body follows, so that the error is about the colon.
    pub fn at_block_header(&self) -> bool {
        let mut i = 1;
        if matches!(self.peek_at(i), TokenKind::LeftParen) {
            let mut depth = 0u32;
            loop {
                match self.peek_at(i) {
                    TokenKind::LeftParen => depth += 1,
                    TokenKind::RightParen => depth -= 1,
                    TokenKind::Eof => return false,
                    _ => {}
                }
                i += 1;
                if depth == 0 {
                    break;
                }
            }
        }
        match self.peek_at(i) {
            TokenKind::Colon => true,
            TokenKind::Newline => matches!(self.peek_at(i + 1), TokenKind::Indent),
            _ => false,
        }
    }

    // === Token consumption ===

    /// Consume and return the current token.
    ///
    /// Never steps past an `Eof` token: consuming it again returns it
    /// again. Stepping past it would leave the cursor on the sentinel
    /// `EOF_TOKEN`, whose `Span::DUMMY` is in `FileId(0)`, and the next
    /// `Span::merge` with a span of any other file — every imported module
    /// — would panic. Unclosed brackets reached that state on
    /// `let x = f(` followed by a newline (found by the parse fuzz
    /// target).
    pub fn advance(&mut self) -> &'a Token {
        let Some(tok) = self.tokens.get(self.pos) else {
            return &EOF_TOKEN;
        };
        if !matches!(tok.kind, TokenKind::Eof) {
            self.pos += 1;
        }
        tok
    }

    pub fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.at(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    pub fn error(&mut self, message: impl Into<String>, span: Span, label: &str) {
        self.diagnostics.push(
            Diagnostic::error(message)
                .with_code("E0200")
                .with_rule("syntax.parse_error")
                .with_label(span, label),
        );
    }

    pub fn error_with(
        &mut self,
        code: &'static str,
        rule: &'static str,
        message: impl Into<String>,
        span: Span,
        label: &str,
        suggestion: Option<nsl_errors::Suggestion>,
    ) {
        let mut diag = Diagnostic::error(message)
            .with_code(code)
            .with_rule(rule)
            .with_label(span, label);
        if let Some(s) = suggestion {
            diag = diag.with_suggestion(s);
        }
        self.diagnostics.push(diag);
    }

    /// Report that `expected` was not what the source has here. `label`
    /// repeats it at the token.
    pub fn error_expected(&mut self, expected: &str, label: &str) {
        let found = self.peek();
        self.error(
            format!("expected {expected}, found {found}"),
            self.current_span(),
            label,
        );
    }

    /// Consume `kind`, or report what is there instead and step over it, so
    /// that a loop around this call makes progress.
    pub fn expect(&mut self, kind: &TokenKind) -> Span {
        if !self.at(kind) {
            let name = kind.to_string();
            self.error_expected(&name, &format!("expected {name}"));
        }
        self.advance().span
    }

    pub fn expect_ident(&mut self) -> (Symbol, Span) {
        if let TokenKind::Ident(sym) = self.peek() {
            return ((*sym).into(), self.advance().span);
        }
        self.error_expected("identifier", "expected identifier");
        (self.intern("<error>"), self.advance().span)
    }

    /// A name after a dot, or a segment of an import path: no keyword can
    /// start a construct there, so any of them is a name (`node.match`,
    /// `import nsl.struct`).
    pub fn expect_name(&mut self) -> (Symbol, Span) {
        match self.peek().keyword() {
            Some(text) => (self.intern(text), self.advance().span),
            None => self.expect_ident(),
        }
    }

    /// Consume newlines and doc comments (skip over them).
    pub fn skip_newlines(&mut self) {
        while let TokenKind::Newline | TokenKind::DocComment(_) = self.peek() {
            self.advance();
        }
    }

    /// Expect a newline or EOF or DEDENT (end of statement).
    pub fn expect_end_of_stmt(&mut self) {
        let previous_was_dedent = self.pos > 0
            && matches!(self.tokens[self.pos - 1].kind, TokenKind::Dedent);

        if !self.at_line_end() && !previous_was_dedent {
            self.error_expected("newline or end of statement", "here");
            // Try to recover by skipping to next newline
            self.synchronize();
        }
        self.eat(&TokenKind::Newline);
    }

    pub fn at_line_end(&self) -> bool {
        ends_line(self.peek())
    }

    /// Whether the token under the cursor is the last on its line.
    pub fn is_last_on_line(&self) -> bool {
        ends_line(self.peek_at(1))
    }

    /// Consume `kind` if it is the next token after any blank and comment
    /// lines: the `else` of an `if` whose body has ended.
    pub fn eat_on_next_line(&mut self, kind: &TokenKind) -> bool {
        let start = self.pos;
        self.skip_newlines();
        if self.eat(kind) {
            return true;
        }
        self.pos = start;
        false
    }

    // === Nesting ===

    /// Enter one level of nesting: a statement, expression, block, type or
    /// pattern.
    ///
    /// Returns `false` when that would exceed `MAX_NESTING`; the caller then
    /// returns an error node without recursing. The first time this
    /// happens the overflow is reported and the parser is moved onto the
    /// input's `Eof` token, so the open constructs unwind against `Eof` —
    /// a state every truncated input already puts the parser in — and
    /// nothing after the limit is parsed. On `true`, pair with
    /// `leave_nesting`.
    pub fn enter_nesting(&mut self, what: &str) -> bool {
        if self.depth >= MAX_NESTING {
            if self.nesting_overflow.is_none() {
                let span = self.current_span();
                self.nesting_overflow = Some(self.diagnostics.len());
                self.error(
                    format!("{what} nested more than {MAX_NESTING} levels deep"),
                    span,
                    "nesting limit reached here; the rest of the file was not parsed",
                );
                // Onto the trailing `Eof` token, not past it: past it is
                // the `EOF_TOKEN` sentinel, whose span is in `FileId(0)`.
                self.pos = self.tokens.len().saturating_sub(1);
            }
            return false;
        }
        self.depth += 1;
        true
    }

    pub fn leave_nesting(&mut self) {
        self.depth -= 1;
    }

    // === Lists and bodies ===

    /// `item, item, ...` up to `close`, which is left for the caller. A
    /// trailing comma is fine, and so are line breaks.
    pub fn comma_list<T>(
        &mut self,
        close: &TokenKind,
        mut item: impl FnMut(&mut Self) -> T,
    ) -> Vec<T> {
        let mut items = Vec::new();
        self.skip_newlines();
        while !self.at(close) && !self.at(&TokenKind::Eof) {
            items.push(item(self));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
            self.skip_newlines();
        }
        self.skip_newlines();
        items
    }

    /// `(item, item, ...)`, nothing when there is no `(`.
    pub fn optional_args<T>(&mut self, item: impl FnMut(&mut Self) -> T) -> Option<Vec<T>> {
        self.eat(&TokenKind::LeftParen).then(|| {
            let items = self.comma_list(&TokenKind::RightParen, item);
            self.expect(&TokenKind::RightParen);
            items
        })
    }

    /// `:` and an indented body, calling `entry` at the start of each entry.
    /// `entry` must consume at least one token.
    pub fn body(&mut self, entry: impl FnMut(&mut Self)) {
        self.expect(&TokenKind::Colon);
        self.indented(entry);
    }

    /// The indented lines of a body whose header has been consumed.
    pub fn indented(&mut self, mut entry: impl FnMut(&mut Self)) {
        self.skip_newlines();
        self.expect(&TokenKind::Indent);
        self.skip_newlines();
        while !self.at_any(&[TokenKind::Dedent, TokenKind::Eof]) {
            entry(self);
            self.skip_newlines();
        }
        self.eat(&TokenKind::Dedent);
    }

    /// `:` and an indented block of statements.
    pub fn colon_block(&mut self) -> Block {
        self.expect(&TokenKind::Colon);
        self.block()
    }

    pub fn block(&mut self) -> Block {
        self.skip_newlines();
        let start = self.current_span();
        let mut stmts = Vec::new();
        if self.enter_nesting("block") {
            self.indented(|p| stmts.push(crate::stmt::parse_stmt(p)));
            self.leave_nesting();
        }
        let span = self.since(start);
        let stmts = self.arena.alloc_stmts(stmts);
        Block { stmts, span }
    }

    // === Error recovery ===

    pub fn synchronize(&mut self) {
        loop {
            match self.peek() {
                TokenKind::Newline
                | TokenKind::Dedent
                | TokenKind::Eof
                | TokenKind::Let
                | TokenKind::Const
                | TokenKind::Fn
                | TokenKind::Struct
                | TokenKind::Enum
                | TokenKind::If
                | TokenKind::For
                | TokenKind::While
                | TokenKind::Match
                | TokenKind::Return
                | TokenKind::Import
                | TokenKind::From => return,
                _ => self.advance(),
            };
        }
    }

    /// Recovery for a body loop that does not parse statements (dataset
    /// fields, quant config, key-value blocks): drop the rest of the current line, its
    /// newline, and the indented suite that follows it, if any — `if b:`
    /// and its block are one bad line to such a loop, not one bad line
    /// and then an `Indent` it has no arm for.
    ///
    /// `synchronize` stops *before* a statement keyword so that a statement
    /// parser can pick it up. A loop that only accepts `key = value` lines
    /// never does, so calling `synchronize` on a line such as `if b` left
    /// the parser on `if`, and the loop pushed the same diagnostic forever
    /// (found by the parse fuzz target). This always consumes up to a
    /// `Newline`, `Dedent` or `Eof` and never a `Dedent` of the enclosing
    /// body, so a loop that calls it on every iteration terminates and
    /// still sees the end of its body.
    pub fn skip_to_next_line(&mut self) {
        while !self.at_line_end() {
            self.advance();
        }
        if !self.eat(&TokenKind::Newline) {
            return;
        }
        self.skip_newlines();
        if !self.at(&TokenKind::Indent) {
            return;
        }
        // The suite, tokens only: it is not parsed, so it reports nothing.
        let mut depth = 0u32;
        while !self.at(&TokenKind::Eof) {
            match self.peek() {
                TokenKind::Indent => depth += 1,
                TokenKind::Dedent => depth -= 1,
                _ => {}
            }
            self.advance();
            if depth == 0 {
                break;
            }
        }
    }

    // === Nodes ===

    pub fn expr(&mut self, kind: ExprKind, span: Span) -> ExprId {
        self.arena.alloc_expr(kind, span)
    }

    pub fn stmt(&mut self, kind: StmtKind, span: Span) -> StmtId {
        self.arena.alloc_stmt(kind, span)
    }

    pub fn pattern(&mut self, kind: PatternKind, span: Span) -> PatternId {
        self.arena.alloc_pattern(kind, span)
    }

    pub fn ty(&mut self, kind: TypeExprKind, span: Span) -> TypeExprId {
        self.arena.alloc_type(kind, span)
    }

    pub fn intern_str(&mut self, s: &str) -> StrId {
        self.arena.intern_str(s)
    }

    /// From `start` to the end of the last token consumed.
    pub fn since(&self, start: Span) -> Span {
        start.merge(self.prev_span())
    }

    pub fn intern(&mut self, s: &str) -> Symbol {
        self.interner.get_or_intern(s).into()
    }
}
