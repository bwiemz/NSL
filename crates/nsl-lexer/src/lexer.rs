use crate::cursor::Cursor;
use crate::indent::IndentTracker;
use crate::keywords::lookup_keyword;
use crate::numbers::lex_number;
use crate::strings::lex_string;
use crate::token::{Token, TokenKind};
use crate::Interner;
use nsl_errors::{BytePos, Diagnostic, FileId, Span};

/// The main lexer. Tokenizes NSL source code into a stream of tokens.
pub struct Lexer<'a> {
    cursor: Cursor<'a>,
    indent: IndentTracker,
    interner: &'a mut Interner,
    diagnostics: Vec<Diagnostic>,
    tokens: Vec<Token>,
    /// Whether we are at the start of a logical line (need to process indentation).
    at_line_start: bool,
    /// Whether the previous line ended with a line continuation `\`.
    line_continuation: bool,
    /// F-string nesting state: each entry is the brace depth within an f-string expression.
    /// Stack of (brace_depth, quote_char, is_triple_quoted, bracket depth at the
    /// expression's start) for nested f-string expressions.
    fstring_stack: Vec<(u32, char, bool, u32)>,
}

impl<'a> Lexer<'a> {
    pub fn new(source: &'a str, file_id: FileId, interner: &'a mut Interner) -> Self {
        Self {
            cursor: Cursor::new(source, file_id),
            indent: IndentTracker::new(),
            interner,
            diagnostics: Vec::new(),
            tokens: Vec::new(),
            at_line_start: true,
            line_continuation: false,
            fstring_stack: Vec::new(),
        }
    }

    pub fn tokenize(mut self) -> (Vec<Token>, Vec<Diagnostic>) {
        while !self.cursor.is_eof() {
            self.scan_token();
        }

        // Emit final newline if last line didn't end with one (or if source was empty)
        let needs_newline = match self.tokens.last() {
            None => true,
            Some(t) => t.kind != TokenKind::Newline,
        };
        if needs_newline {
            self.tokens.push(Token {
                kind: TokenKind::Newline,
                span: self.eof_span(),
            });
        }

        // Emit remaining DEDENTs
        let dedents = self.indent.finalize(self.eof_span());
        self.tokens.extend(dedents);

        // Emit EOF
        self.tokens.push(Token {
            kind: TokenKind::Eof,
            span: self.eof_span(),
        });

        (self.tokens, self.diagnostics)
    }

    fn eof_span(&self) -> Span {
        let pos = self.cursor.pos();
        Span::new(self.cursor.file_id(), pos, pos)
    }

    fn scan_token(&mut self) {
        // Process indentation at line start
        if self.at_line_start {
            self.at_line_start = false;
            self.process_line_indentation();
            if self.cursor.is_eof() {
                return;
            }
        }

        // Skip spaces (not at line start — those were handled by indentation)
        while self.cursor.peek() == Some(' ') {
            self.cursor.advance();
        }

        if self.cursor.is_eof() {
            return;
        }

        let start = self.cursor.pos();
        let ch = self.cursor.peek().unwrap();

        // Handle f-string expression mode
        if let Some(&(depth, quote, is_triple, brackets)) = self.fstring_stack.last() {
            match ch {
                '}' if depth == 0 => {
                    // End of f-string expression — resume text with the correct quote char
                    self.cursor.advance();
                    self.push_token(TokenKind::FStringExprEnd, start);
                    self.fstring_stack.pop();
                    // Continue lexing the rest of the f-string text with the original quote
                    self.lex_fstring_text_with_quote(quote, is_triple);
                    return;
                }
                // A `:` of the field itself, not one inside brackets
                // (`t[1:3]`, `{"a": 1}`), starts the format spec.
                ':' if depth == 0 && self.indent.depth() == brackets => {
                    self.lex_format_spec(quote);
                    return;
                }
                // Nested braces in the expression; fall through to the
                // normal handling of the character.
                '{' | '}' => {
                    if let Some(entry) = self.fstring_stack.last_mut() {
                        entry.0 = if ch == '{' { depth + 1 } else { depth - 1 };
                    }
                }
                _ => {}
            }
        }

        match ch {
            // Newlines
            '\n' => {
                self.cursor.advance();
                if !self.line_continuation && !self.indent.in_brackets() {
                    self.push_token(TokenKind::Newline, start);
                }
                // Note: line_continuation is cleared in process_line_indentation,
                // not here, so it survives until the indentation check runs.
                self.at_line_start = true;
            }
            '\r' => {
                self.cursor.advance();
                self.cursor.eat('\n'); // consume optional \r\n
                if !self.line_continuation && !self.indent.in_brackets() {
                    self.push_token(TokenKind::Newline, start);
                }
                self.at_line_start = true;
            }

            // Tab (error in NSL)
            '\t' => {
                self.cursor.advance();
                self.diagnostics.push(
                    Diagnostic::error("tabs are not allowed; use 4 spaces for indentation")
                        .with_label(self.cursor.span_from(start), "tab character here"),
                );
            }

            // Comments
            '#' => {
                if self.cursor.peek_at(1) == Some('#') {
                    // Doc comment
                    self.cursor.advance(); // first #
                    self.cursor.advance(); // second #
                    // Skip optional space after ##
                    if self.cursor.peek() == Some(' ') {
                        self.cursor.advance();
                    }
                    let text = self.cursor.eat_while(|c| c != '\n').to_string();
                    // After code on the same line it documents nothing and
                    // reads as a plain comment.
                    let own_line = matches!(
                        self.tokens.last().map(|t| &t.kind),
                        None | Some(
                            TokenKind::Newline
                                | TokenKind::Indent
                                | TokenKind::Dedent
                                | TokenKind::DocComment(_)
                        )
                    );
                    if own_line {
                        self.push_token(TokenKind::DocComment(text), start);
                    }
                } else if self.cursor.peek_at(1) == Some('[') {
                    // Attribute: #[cfg(...)]
                    // For now, skip the whole line as we don't handle attributes in the lexer
                    self.cursor.eat_while(|c| c != '\n');
                } else {
                    // Line comment — skip to end of line
                    self.cursor.eat_while(|c| c != '\n');
                }
            }

            // Line continuation
            '\\' if matches!(self.cursor.peek_at(1), Some('\n' | '\r')) => {
                self.cursor.advance();
                self.line_continuation = true;
            }

            // String literals
            '"' | '\'' => {
                let kind = lex_string(&mut self.cursor, ch, start, &mut self.diagnostics);
                self.push_token(kind, start);
            }

            // Numbers: `2`, `2.5`, `.5`
            '0'..='9' => {
                let kind = lex_number(&mut self.cursor, start, &mut self.diagnostics);
                self.push_token(kind, start);
            }
            '.' if matches!(self.cursor.peek_at(1), Some('0'..='9')) => {
                let kind = lex_number(&mut self.cursor, start, &mut self.diagnostics);
                self.push_token(kind, start);
            }

            // Identifiers, keywords, and f-strings
            'a'..='z' | 'A'..='Z' | '_' => {
                // Check for f-string
                if ch == 'f' && matches!(self.cursor.peek_at(1), Some('"') | Some('\'')) {
                    self.cursor.advance(); // consume 'f'
                    let quote = self.cursor.peek().unwrap();
                    self.cursor.advance(); // consume opening quote
                    let is_triple = self.cursor.peek() == Some(quote)
                        && self.cursor.peek_at(1) == Some(quote);
                    if is_triple {
                        self.cursor.advance();
                        self.cursor.advance();
                    }
                    self.push_token(TokenKind::FStringStart, start);
                    self.lex_fstring_text_with_quote(quote, is_triple);
                    return;
                }

                let ident = self.cursor.eat_while(|c| c.is_alphanumeric() || c == '_');
                let kind = lookup_keyword(ident)
                    .unwrap_or_else(|| TokenKind::Ident(self.interner.get_or_intern(ident)));
                self.push_token(kind, start);
            }

            _ => {
                if let Some((len, kind)) = punctuation(self.cursor.remaining()) {
                    match kind {
                        TokenKind::LeftParen | TokenKind::LeftBracket | TokenKind::LeftBrace => {
                            self.indent.open_bracket()
                        }
                        TokenKind::RightParen | TokenKind::RightBracket | TokenKind::RightBrace => {
                            self.indent.close_bracket()
                        }
                        _ => {}
                    }
                    self.cursor.skip_bytes(len);
                    self.push_token(kind, start);
                    return;
                }
                self.cursor.advance();
                let hint = if ch == '!' { "; did you mean 'not'?" } else { "" };
                self.diagnostics.push(
                    Diagnostic::error(format!("unexpected character: '{ch}'{hint}"))
                        .with_label(self.cursor.span_from(start), "here"),
                );
                self.push_token(TokenKind::Error(format!("unexpected '{ch}'")), start);
            }
        }
    }

    fn process_line_indentation(&mut self) {
        if self.line_continuation {
            self.line_continuation = false;
            // Skip indentation on continuation lines
            while self.cursor.peek() == Some(' ') {
                self.cursor.advance();
            }
            return;
        }

        // Count leading spaces
        let mut level = 0u32;
        while self.cursor.peek() == Some(' ') {
            self.cursor.advance();
            level += 1;
        }

        // Skip blank lines and comment-only lines
        match self.cursor.peek() {
            None | Some('\n') | Some('\r') => return,
            Some('#') => return, // comment-only line, don't change indent
            Some('\t') => {
                // Tab in indentation — error
                let start = self.cursor.pos();
                self.cursor.advance();
                self.diagnostics.push(
                    Diagnostic::error("tabs are not allowed; use 4 spaces for indentation")
                        .with_label(self.cursor.span_from(start), "tab character here"),
                );
                return;
            }
            _ => {}
        }

        let span = self.eof_span();
        match self.indent.process_indent(level, span) {
            Ok(tokens) => self.tokens.extend(tokens),
            Err(msg) => {
                self.diagnostics.push(
                    Diagnostic::error(msg).with_label(span, "invalid indentation"),
                );
            }
        }
    }

    fn lex_fstring_text_with_quote(&mut self, quote: char, is_triple: bool) {
        let start = self.cursor.pos();
        let mut text = String::new();

        loop {
            match self.cursor.peek() {
                None => {
                    if !text.is_empty() {
                        self.push_token(TokenKind::FStringText(text), start);
                    }
                    self.push_token(TokenKind::FStringEnd, start);
                    self.diagnostics.push(
                        Diagnostic::error("unterminated f-string")
                            .with_label(self.cursor.span_from(start), "f-string starts here"),
                    );
                    return;
                }
                Some('\n') | Some('\r') if !is_triple => {
                    if !text.is_empty() {
                        self.push_token(TokenKind::FStringText(text), start);
                    }
                    self.push_token(TokenKind::FStringEnd, start);
                    self.diagnostics.push(
                        Diagnostic::error("unterminated f-string")
                            .with_label(self.cursor.span_from(start), "f-string starts here"),
                    );
                    return;
                }
                Some(c)
                    if is_triple
                        && c == quote
                        && self.cursor.peek_at(1) == Some(quote)
                        && self.cursor.peek_at(2) == Some(quote) =>
                {
                    self.cursor.advance();
                    self.cursor.advance();
                    self.cursor.advance();
                    if !text.is_empty() {
                        self.push_token(TokenKind::FStringText(text), start);
                    }
                    self.push_token(TokenKind::FStringEnd, start);
                    return;
                }
                Some(c) if !is_triple && c == quote => {
                    self.cursor.advance();
                    if !text.is_empty() {
                        self.push_token(TokenKind::FStringText(text), start);
                    }
                    self.push_token(TokenKind::FStringEnd, start);
                    return;
                }
                Some('{') => {
                    if self.cursor.peek_at(1) == Some('{') {
                        // Escaped brace {{ -> literal {
                        self.cursor.advance();
                        self.cursor.advance();
                        text.push('{');
                    } else {
                        // Start of expression
                        if !text.is_empty() {
                            self.push_token(TokenKind::FStringText(text.clone()), start);
                            text.clear();
                        }
                        let brace_start = self.cursor.pos();
                        self.cursor.advance(); // consume {
                        self.push_token(TokenKind::FStringExprStart, brace_start);
                        // Push f-string state with brace depth 0 and the source quoting mode.
                        self.fstring_stack.push((0, quote, is_triple, self.indent.depth()));
                        return; // Return to main scan loop to lex the expression
                    }
                }
                Some('}') => {
                    if self.cursor.peek_at(1) == Some('}') {
                        // Escaped brace }} -> literal }
                        self.cursor.advance();
                        self.cursor.advance();
                        text.push('}');
                    } else {
                        // Unexpected }
                        self.cursor.advance();
                        text.push('}');
                    }
                }
                Some('\\') => {
                    self.cursor.advance();
                    match self.cursor.peek() {
                        Some('n') => { self.cursor.advance(); text.push('\n'); }
                        Some('t') => { self.cursor.advance(); text.push('\t'); }
                        Some('\\') => { self.cursor.advance(); text.push('\\'); }
                        Some(c) if c == quote => { self.cursor.advance(); text.push(c); }
                        Some(c) => { self.cursor.advance(); text.push('\\'); text.push(c); }
                        None => { text.push('\\'); }
                    }
                }
                Some(c) => {
                    self.cursor.advance();
                    text.push(c);
                }
            }
        }
    }

    /// `:spec}` after an f-string expression: the text up to the closing
    /// brace, left for the next token.
    fn lex_format_spec(&mut self, quote: char) {
        let start = self.cursor.pos();
        self.cursor.advance(); // consume ':'
        let spec = self
            .cursor
            .eat_while(|c| !matches!(c, '{' | '}' | '\n' | '\r') && c != quote)
            .to_string();
        self.push_token(TokenKind::FStringFormatSpec(spec), start);
        if self.cursor.peek() != Some('}') {
            self.diagnostics.push(
                Diagnostic::error("a format spec ends at `}` and cannot contain `{}`")
                    .with_label(self.cursor.span_from(start), "format spec starts here"),
            );
        }
    }

    fn push_token(&mut self, kind: TokenKind, start: BytePos) {
        let span = self.cursor.span_from(start);
        self.tokens.push(Token { kind, span });
    }
}

/// The operator or delimiter `rest` starts with, and its length: the longest
/// that matches.
fn punctuation(rest: &str) -> Option<(usize, TokenKind)> {
    Some(match rest.as_bytes() {
        [b'.', b'.', b'=', ..] => (3, TokenKind::DotDotEq),
        [b'.', b'.', ..] => (2, TokenKind::DotDot),
        [b'*', b'*', ..] => (2, TokenKind::DoubleStar),
        [b'/', b'/', b'=', ..] => (3, TokenKind::DoubleSlashEq),
        [b'/', b'/', ..] => (2, TokenKind::DoubleSlash),
        [b'-', b'>', ..] => (2, TokenKind::Arrow),
        [b'=', b'>', ..] => (2, TokenKind::FatArrow),
        [b'?', b'?', ..] => (2, TokenKind::QuestionQuestion),
        [b'?', ..] => (1, TokenKind::Question),
        [b'|', b'>', ..] => (2, TokenKind::Pipe),
        [b'=', b'=', ..] => (2, TokenKind::EqEq),
        [b'!', b'=', ..] => (2, TokenKind::NotEq),
        [b'<', b'=', ..] => (2, TokenKind::LtEq),
        [b'>', b'=', ..] => (2, TokenKind::GtEq),
        [b'+', b'=', ..] => (2, TokenKind::PlusEq),
        [b'-', b'=', ..] => (2, TokenKind::MinusEq),
        [b'*', b'=', ..] => (2, TokenKind::StarEq),
        [b'/', b'=', ..] => (2, TokenKind::SlashEq),
        [b'%', b'=', ..] => (2, TokenKind::PercentEq),
        [first, ..] => (
            1,
            match first {
                b'+' => TokenKind::Plus,
                b'-' => TokenKind::Minus,
                b'*' => TokenKind::Star,
                b'/' => TokenKind::Slash,
                b'%' => TokenKind::Percent,
                b'@' => TokenKind::At,
                b'=' => TokenKind::Eq,
                b'<' => TokenKind::Lt,
                b'>' => TokenKind::Gt,
                b'|' => TokenKind::Bar,
                b'&' => TokenKind::Ampersand,
                b'.' => TokenKind::Dot,
                b',' => TokenKind::Comma,
                b':' => TokenKind::Colon,
                b';' => TokenKind::Semicolon,
                b'(' => TokenKind::LeftParen,
                b')' => TokenKind::RightParen,
                b'[' => TokenKind::LeftBracket,
                b']' => TokenKind::RightBracket,
                b'{' => TokenKind::LeftBrace,
                b'}' => TokenKind::RightBrace,
                _ => return None,
            },
        ),
        [] => return None,
    })
}
