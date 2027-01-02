use nsl_errors::Span;
use string_interner::DefaultSymbol;

pub type Symbol = DefaultSymbol;

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // === Literals ===
    IntLiteral(i64),
    FloatLiteral(f64),
    StringLiteral(String),
    FStringStart,
    FStringText(String),
    FStringExprStart,
    FStringExprEnd,
    /// The format spec after `:` in an f-string field (`.4f` in `{x:.4f}`).
    FStringFormatSpec(String),
    FStringEnd,

    // === Identifiers ===
    Ident(Symbol),

    // === Keywords ===
    //
    // Words with a meaning in every position. The names of the domain
    // blocks (`model`, `train`, `kernel`, `quant`, ...) are identifiers: the
    // parser reads them as keywords only where they head a block.
    Let,
    Const,
    Fn,
    Return,
    If,
    Elif,
    Else,
    For,
    In,
    While,
    Break,
    Continue,
    Match,
    Case,
    Import,
    From,
    As,
    True,
    False,
    None,
    And,
    Or,
    Not,
    Is,
    Struct,
    Enum,
    SelfKw,

    // === Operators: Arithmetic ===
    Plus,
    Minus,
    Star,
    Slash,
    DoubleSlash,
    Percent,
    DoubleStar,
    At,

    // === Operators: Comparison ===
    EqEq,
    NotEq,
    Lt,
    Gt,
    LtEq,
    GtEq,

    // === Operators: Assignment ===
    Eq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    DoubleSlashEq,
    PercentEq,

    // === Operators: Pipe & Bitwise ===
    Pipe,       // |>
    Bar,        // |
    Ampersand,  // &

    // === Operators: Range ===
    DotDot,     // ..
    DotDotEq,   // ..=

    Arrow,      // ->
    FatArrow,   // =>

    // === Operators: Error / Optional ===
    Question,         // ?
    QuestionQuestion, // ??

    // === Delimiters ===
    LeftParen,
    RightParen,
    LeftBracket,
    RightBracket,
    LeftBrace,
    RightBrace,

    // === Punctuation ===
    Dot,
    Comma,
    Colon,
    Semicolon,

    // === Indentation (synthetic) ===
    Newline,
    Indent,
    Dedent,

    // === Special ===
    DocComment(String),
    Eof,
    Error(String),
}

impl TokenKind {
    /// How the source spells a token that is always spelled the same way.
    fn text(&self) -> Option<&'static str> {
        use TokenKind::*;
        Option::Some(match self {
            Plus => "+",
            Minus => "-",
            Star => "*",
            Slash => "/",
            DoubleSlash => "//",
            Percent => "%",
            DoubleStar => "**",
            At => "@",
            EqEq => "==",
            NotEq => "!=",
            Lt => "<",
            Gt => ">",
            LtEq => "<=",
            GtEq => ">=",
            Eq => "=",
            PlusEq => "+=",
            MinusEq => "-=",
            StarEq => "*=",
            SlashEq => "/=",
            DoubleSlashEq => "//=",
            PercentEq => "%=",
            Pipe => "|>",
            Bar => "|",
            Ampersand => "&",
            DotDot => "..",
            DotDotEq => "..=",
            Arrow => "->",
            FatArrow => "=>",
            Question => "?",
            QuestionQuestion => "??",
            LeftParen => "(",
            RightParen => ")",
            LeftBracket => "[",
            RightBracket => "]",
            LeftBrace => "{",
            RightBrace => "}",
            Dot => ".",
            Comma => ",",
            Colon => ":",
            Semicolon => ";",
            _ => return self.keyword(),
        })
    }

    /// The spelling of a keyword; `None` for any other token.
    pub fn keyword(&self) -> Option<&'static str> {
        use TokenKind::*;
        Option::Some(match self {
            Let => "let",
            Const => "const",
            Fn => "fn",
            Return => "return",
            If => "if",
            Elif => "elif",
            Else => "else",
            For => "for",
            In => "in",
            While => "while",
            Break => "break",
            Continue => "continue",
            Match => "match",
            Case => "case",
            Import => "import",
            From => "from",
            As => "as",
            True => "true",
            False => "false",
            TokenKind::None => "none",
            And => "and",
            Or => "or",
            Not => "not",
            Is => "is",
            Struct => "struct",
            Enum => "enum",
            SelfKw => "self",
            _ => return Option::None,
        })
    }
}

impl std::fmt::Display for TokenKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(text) = self.text() {
            return f.write_str(text);
        }
        match self {
            TokenKind::IntLiteral(v) => write!(f, "{v}"),
            TokenKind::FloatLiteral(v) => write!(f, "{v}"),
            TokenKind::StringLiteral(s) => write!(f, "\"{s}\""),
            TokenKind::Ident(_) => f.write_str("identifier"),
            TokenKind::Newline => f.write_str("newline"),
            TokenKind::Indent => f.write_str("INDENT"),
            TokenKind::Dedent => f.write_str("DEDENT"),
            TokenKind::Eof => f.write_str("EOF"),
            TokenKind::Error(msg) => write!(f, "error: {msg}"),
            _ => write!(f, "{self:?}"),
        }
    }
}
