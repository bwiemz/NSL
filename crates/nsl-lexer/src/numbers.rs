use crate::cursor::Cursor;
use crate::token::TokenKind;
use nsl_errors::{BytePos, Diagnostic};

/// Lex a number literal: `42`, `1_000`, `0xff`, `0o7`, `0b101`, `2.5`, `2.`,
/// `.5`, `1e-3`. The cursor is on its first digit, or on the dot of `.5`.
pub fn lex_number(cursor: &mut Cursor, start: BytePos, diagnostics: &mut Vec<Diagnostic>) -> TokenKind {
    let radix = match (cursor.peek(), cursor.peek_at(1)) {
        (Some('0'), Some('x' | 'X')) => Some((16, "hex", "0x")),
        (Some('0'), Some('o' | 'O')) => Some((8, "octal", "0o")),
        (Some('0'), Some('b' | 'B')) => Some((2, "binary", "0b")),
        _ => None,
    };
    let result = match radix {
        Some((radix, name, prefix)) => {
            cursor.skip_bytes(2);
            let digits = eat_digits(cursor, radix);
            if digits.is_empty() {
                Err(format!("expected {name} digits after '{prefix}'"))
            } else {
                i64::from_str_radix(&digits, radix)
                    .map(TokenKind::IntLiteral)
                    .map_err(|_| format!("{name} literal too large"))
            }
        }
        None => lex_decimal(cursor),
    };
    result.unwrap_or_else(|message| {
        diagnostics.push(Diagnostic::error(&message).with_label(cursor.span_from(start), "here"));
        TokenKind::Error(message)
    })
}

fn lex_decimal(cursor: &mut Cursor) -> Result<TokenKind, String> {
    let mut text = eat_digits(cursor, 10);
    let mut is_float = false;

    // A fraction, but not the `..` of a range or the `.` of `1.method`.
    if cursor.peek() == Some('.')
        && !cursor.peek_at(1).is_some_and(|c| c == '.' || c == '_' || c.is_alphabetic())
    {
        is_float = true;
        cursor.advance();
        text.push('.');
        text.push_str(&eat_digits(cursor, 10));
    }

    // An exponent only when digits follow: `123east` is `123` and a name.
    let exponent_digit = match cursor.peek_at(1) {
        Some('+' | '-') => cursor.peek_at(2),
        next => next,
    };
    if matches!(cursor.peek(), Some('e' | 'E')) && exponent_digit.is_some_and(|c| c.is_ascii_digit()) {
        is_float = true;
        text.push('e');
        cursor.advance();
        if cursor.eat('-') {
            text.push('-');
        } else {
            cursor.eat('+');
        }
        text.push_str(&eat_digits(cursor, 10));
    }

    if is_float {
        text.parse()
            .map(TokenKind::FloatLiteral)
            .map_err(|_| "invalid float literal".into())
    } else {
        text.parse()
            .map(TokenKind::IntLiteral)
            .map_err(|_| "integer literal too large".into())
    }
}

/// The digits at the cursor, without the `_` that may separate them.
fn eat_digits(cursor: &mut Cursor, radix: u32) -> String {
    cursor
        .eat_while(|c| c.is_digit(radix) || c == '_')
        .replace('_', "")
}
