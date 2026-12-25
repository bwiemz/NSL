//! The format spec of an f-string field (`f"{loss:.4f}"`): the part of
//! Python's mini-language NSL supports,
//! `[[fill]align][sign][0][width][,][.precision][type]`, with types
//! `f F e E g G d % s`.
//!
//! The checker and the compiler refuse a spec that does not parse or does not
//! fit the value's type; the runtime parses it again to apply it.

/// Widest field and longest precision accepted; a larger one is a typo.
const MAX_WIDTH: usize = 10_000;
const MAX_PRECISION: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Right,
    Center,
    /// `=`: padding goes between the sign and the digits.
    AfterSign,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sign {
    Plus,
    Minus,
    Space,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatSpec {
    pub fill: Option<char>,
    pub align: Option<Align>,
    pub sign: Option<Sign>,
    /// The `0` flag: pad with zeros after the sign.
    pub zero: bool,
    pub width: usize,
    /// `,` between groups of three integer digits.
    pub comma: bool,
    pub precision: Option<usize>,
    /// One of `f F e E g G d % s`.
    pub kind: Option<char>,
}

/// What is being formatted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueClass {
    Int,
    Float,
    Bool,
    Str,
}

impl FormatSpec {
    pub fn parse(spec: &str) -> Result<FormatSpec, String> {
        let chars: Vec<char> = spec.chars().collect();
        let mut at = 0;
        let align_of = |c: char| match c {
            '<' => Some(Align::Left),
            '>' => Some(Align::Right),
            '^' => Some(Align::Center),
            '=' => Some(Align::AfterSign),
            _ => None,
        };
        let mut out = FormatSpec {
            fill: None,
            align: None,
            sign: None,
            zero: false,
            width: 0,
            comma: false,
            precision: None,
            kind: None,
        };
        let bad = |why: &str| Err(format!("format spec `{spec}`: {why}"));

        if let Some(align) = chars.get(1).copied().and_then(align_of) {
            (out.fill, out.align, at) = (Some(chars[0]), Some(align), 2);
        } else if let Some(align) = chars.first().copied().and_then(align_of) {
            (out.align, at) = (Some(align), 1);
        }
        out.sign = match chars.get(at) {
            Some('+') => Some(Sign::Plus),
            Some('-') => Some(Sign::Minus),
            Some(' ') => Some(Sign::Space),
            _ => None,
        };
        at += usize::from(out.sign.is_some());
        if chars.get(at) == Some(&'0') {
            out.zero = true;
            at += 1;
        }
        let number = |at: &mut usize, max: usize| -> Option<Option<usize>> {
            let start = *at;
            let mut value = 0usize;
            while let Some(d) = chars.get(*at).and_then(|c| c.to_digit(10)) {
                value = value * 10 + d as usize;
                if value > max {
                    return None;
                }
                *at += 1;
            }
            Some((*at > start).then_some(value))
        };
        match number(&mut at, MAX_WIDTH) {
            Some(width) => out.width = width.unwrap_or(0),
            None => return bad("the width is too large"),
        }
        if chars.get(at) == Some(&',') {
            out.comma = true;
            at += 1;
        }
        if chars.get(at) == Some(&'.') {
            at += 1;
            match number(&mut at, MAX_PRECISION) {
                Some(Some(precision)) => out.precision = Some(precision),
                Some(None) => return bad("`.` needs a number of digits after it"),
                None => return bad("the precision is too large"),
            }
        }
        if let Some(&kind) = chars.get(at) {
            if !matches!(kind, 'f' | 'F' | 'e' | 'E' | 'g' | 'G' | 'd' | '%' | 's') {
                return bad(&format!("`{kind}` is not supported (types: f F e E g G d % s)"));
            }
            out.kind = Some(kind);
            at += 1;
        }
        if at != chars.len() {
            return bad("unexpected text after the type");
        }
        Ok(out)
    }

    /// Whether this spec can format a value of `class`.
    pub fn check(&self, class: ValueClass) -> Result<(), String> {
        use ValueClass::*;
        let float_kind = matches!(self.kind, Some('f' | 'F' | 'e' | 'E' | 'g' | 'G' | '%'));
        match class {
            Int => match self.kind {
                Some('s') => Err("`s` formats a string, not an integer".into()),
                None | Some('d') if self.precision.is_some() => {
                    Err("an integer takes no precision".into())
                }
                _ => Ok(()),
            },
            Float => match self.kind {
                Some('d' | 's') => Err(format!(
                    "`{}` does not format a float (use f, e, g or %)",
                    self.kind.unwrap_or_default()
                )),
                None if self.precision.is_some() => {
                    Err("a float with a precision needs a type: `.3f`, `.3e` or `.3g`".into())
                }
                _ => Ok(()),
            },
            // A bool is its text, or with `d` the number 0 or 1.
            Bool => match self.kind {
                Some('d') => self.check(Int),
                None | Some('s') => self.check(Str),
                _ => Err("a bool takes `d` or `s`".into()),
            },
            Str => {
                if float_kind || self.kind == Some('d') {
                    Err(format!(
                        "`{}` formats a number, not a string",
                        self.kind.unwrap_or_default()
                    ))
                } else if self.sign.is_some() || self.comma || self.align == Some(Align::AfterSign) {
                    Err("a string takes no sign, `,` or `=`".into())
                } else {
                    Ok(())
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_field_parses() {
        let spec = FormatSpec::parse("*^+012,.3f").unwrap();
        assert_eq!(spec.fill, Some('*'));
        assert_eq!(spec.align, Some(Align::Center));
        assert_eq!(spec.sign, Some(Sign::Plus));
        assert!(spec.zero && spec.comma);
        assert_eq!((spec.width, spec.precision, spec.kind), (12, Some(3), Some('f')));
        assert_eq!(FormatSpec::parse(">8").unwrap().align, Some(Align::Right));
        // The fill may itself be an align character.
        assert_eq!(FormatSpec::parse("<>8").unwrap().fill, Some('<'));
    }

    #[test]
    fn malformed_specs_say_why() {
        for (spec, why) in [
            (".f", "number of digits"),
            (".4q", "not supported"),
            ("4f ", "after the type"),
            ("99999", "width is too large"),
            (".999f", "precision is too large"),
        ] {
            let error = FormatSpec::parse(spec).unwrap_err();
            assert!(error.contains(why), "{spec}: {error}");
        }
    }

    #[test]
    fn a_spec_must_fit_the_value() {
        let check = |spec: &str, class| FormatSpec::parse(spec).unwrap().check(class);
        assert!(check(".4f", ValueClass::Float).is_ok());
        assert!(check(".2f", ValueClass::Int).is_ok());
        assert!(check("5d", ValueClass::Int).is_ok());
        assert!(check("d", ValueClass::Float).is_err());
        assert!(check(".3", ValueClass::Float).is_err());
        assert!(check(".2d", ValueClass::Int).is_err());
        assert!(check(".2f", ValueClass::Str).is_err());
        assert!(check("+8", ValueClass::Str).is_err());
        assert!(check("d", ValueClass::Bool).is_ok());
        assert!(check(".2f", ValueClass::Bool).is_err());
    }
}
