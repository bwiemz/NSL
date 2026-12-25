//! Applying an f-string format spec (`f"{loss:.4f}"`) to a value. The
//! results are those of Python's `format`; a spec with no type shows the
//! digits NSL shows without one.

use std::ffi::CStr;

use nsl_abi::format_spec::{Align, FormatSpec, Sign, ValueClass};

use crate::string::nsl_str_from_rust;
use crate::tensor::{DTYPE_I32, DTYPE_U16_TOKEN, NslTensor};

/// A number split for grouping and padding: whether it is negative, its
/// leading digits, and everything after them.
struct Number {
    negative: bool,
    digits: String,
    rest: String,
}

impl Number {
    fn new(negative: bool, body: String) -> Number {
        let at = body.find(|c: char| !c.is_ascii_digit()).unwrap_or(body.len());
        Number { negative, digits: body[..at].to_string(), rest: body[at..].to_string() }
    }
}

/// `1234567` as `1,234,567`.
fn grouped(digits: &str) -> String {
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// `text` padded to `width` characters.
fn pad(text: &str, width: usize, fill: char, align: Align) -> String {
    let missing = width.saturating_sub(text.chars().count());
    let left = match align {
        Align::Left => 0,
        Align::Center => missing / 2,
        Align::Right | Align::AfterSign => missing,
    };
    let mut out = String::new();
    out.extend(std::iter::repeat_n(fill, left));
    out.push_str(text);
    out.extend(std::iter::repeat_n(fill, missing - left));
    out
}

fn assemble(spec: &FormatSpec, number: Number) -> String {
    let Number { negative, mut digits, rest } = number;
    let sign = match (negative, spec.sign) {
        (true, _) => "-",
        (false, Some(Sign::Plus)) => "+",
        (false, Some(Sign::Space)) => " ",
        (false, _) => "",
    };
    let fill = spec.fill.unwrap_or(if spec.zero { '0' } else { ' ' });
    let align = spec
        .align
        .unwrap_or(if spec.zero { Align::AfterSign } else { Align::Right });
    // Zeros that pad a grouped number are grouped with it. `inf` and `nan`
    // have no digits to group.
    let group = spec.comma && !digits.is_empty();
    if group && align == Align::AfterSign && fill == '0' {
        let fixed = sign.len() + rest.len();
        while fixed + digits.len() + digits.len().saturating_sub(1) / 3 < spec.width {
            digits.insert(0, '0');
        }
    }
    if group {
        digits = grouped(&digits);
    }
    if align == Align::AfterSign {
        let body = digits + &rest;
        let width = spec.width.saturating_sub(sign.len());
        format!("{sign}{}", pad(&body, width, fill, Align::Right))
    } else {
        pad(&format!("{sign}{digits}{rest}"), spec.width, fill, align)
    }
}

/// `1.5e3` (Rust) as `1.5e+03` (Python).
fn exponent_form(rust: &str) -> (&str, i32) {
    let (mantissa, exponent) = rust.split_once('e').unwrap_or((rust, "0"));
    (mantissa, exponent.parse().unwrap_or(0))
}

fn scientific(mantissa: &str, exponent: i32) -> String {
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs())
}

fn without_trailing_zeros(text: &str) -> &str {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        text
    }
}

/// The digits of a finite or infinite magnitude under `spec`'s type;
/// `plain` is what it shows with no type.
fn float_body(spec: &FormatSpec, magnitude: f64, plain: impl FnOnce(f64) -> String) -> String {
    let Some(kind) = spec.kind else {
        return plain(magnitude);
    };
    let body = if magnitude.is_finite() {
        match kind.to_ascii_lowercase() {
            'f' => format!("{magnitude:.*}", spec.precision.unwrap_or(6)),
            '%' => format!("{:.*}%", spec.precision.unwrap_or(6), magnitude * 100.0),
            'e' => {
                let rust = format!("{magnitude:.*e}", spec.precision.unwrap_or(6));
                let (mantissa, exponent) = exponent_form(&rust);
                scientific(mantissa, exponent)
            }
            // `g`: `precision` significant digits, in whichever of the two
            // forms is the shorter for the size, without trailing zeros.
            _ => {
                let digits = spec.precision.unwrap_or(6).max(1);
                let rust = format!("{magnitude:.*e}", digits - 1);
                let (mantissa, exponent) = exponent_form(&rust);
                if exponent < -4 || exponent >= digits as i32 {
                    scientific(without_trailing_zeros(mantissa), exponent)
                } else {
                    let decimals = (digits as i32 - 1 - exponent) as usize;
                    without_trailing_zeros(&format!("{magnitude:.decimals$}")).to_string()
                }
            }
        }
    } else {
        let word = if magnitude.is_nan() { "nan" } else { "inf" };
        if kind == '%' { format!("{word}%") } else { word.to_string() }
    };
    if kind.is_ascii_uppercase() { body.to_ascii_uppercase() } else { body }
}

fn format_float_with(spec: &FormatSpec, value: f64, plain: impl FnOnce(f64) -> String) -> String {
    let negative = value.is_sign_negative() && !value.is_nan();
    assemble(spec, Number::new(negative, float_body(spec, value.abs(), plain)))
}

pub(crate) fn format_float(spec: &FormatSpec, value: f64) -> String {
    format_float_with(spec, value, crate::print::format_float)
}

pub(crate) fn format_int(spec: &FormatSpec, value: i64) -> String {
    match spec.kind {
        None | Some('d') => {
            assemble(spec, Number::new(value < 0, value.unsigned_abs().to_string()))
        }
        _ => format_float(spec, value as f64),
    }
}

pub(crate) fn format_str(spec: &FormatSpec, value: &str) -> String {
    let text: String = value.chars().take(spec.precision.unwrap_or(usize::MAX)).collect();
    let fill = spec.fill.unwrap_or(if spec.zero { '0' } else { ' ' });
    pad(&text, spec.width, fill, spec.align.unwrap_or(Align::Left))
}

/// The spec of an f-string field, checked against the value's class. The
/// compiler checks both where the types are known.
fn spec_for(spec_ptr: i64, class: ValueClass) -> FormatSpec {
    let text = unsafe { CStr::from_ptr(spec_ptr as *const std::ffi::c_char) }.to_string_lossy();
    FormatSpec::parse(&text)
        .and_then(|spec| spec.check(class).map(|()| spec))
        .unwrap_or_else(|why| {
            crate::nsl_log!(ERROR, "nsl", "nsl: f-string: {why}");
            std::process::abort();
        })
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_format_int(value: i64, spec: i64) -> i64 {
    nsl_str_from_rust(&format_int(&spec_for(spec, ValueClass::Int), value))
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_format_float(value: f64, spec: i64) -> i64 {
    nsl_str_from_rust(&format_float(&spec_for(spec, ValueClass::Float), value))
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_format_str(value: i64, spec: i64) -> i64 {
    let value = unsafe { CStr::from_ptr(value as *const std::ffi::c_char) }.to_string_lossy();
    nsl_str_from_rust(&format_str(&spec_for(spec, ValueClass::Str), &value))
}

/// A tensor holding one value (a loss, a metric) formats as that number.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_format_tensor(tensor_ptr: i64, spec: i64) -> i64 {
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);
    if tensor.len != 1 {
        crate::nsl_log!(ERROR, "nsl", "nsl: f-string: a format spec takes one value, but the tensor has {} \
             elements; reduce it first or format the elements",
            tensor.len
        );
        std::process::abort();
    }
    // Read on the host: a GPU tensor is downloaded first.
    let host = if tensor.device != 0 {
        crate::tensor::nsl_tensor_to_device(tensor_ptr, 0)
    } else {
        tensor_ptr
    };
    let value = NslTensor::from_ptr_ref(host).read_scalar_as_f64(0);
    let dtype = tensor.dtype;
    let text = if matches!(dtype, DTYPE_I32 | DTYPE_U16_TOKEN) {
        format_int(&spec_for(spec, ValueClass::Int), value as i64)
    } else {
        let spec = spec_for(spec, ValueClass::Float);
        format_float_with(&spec, value, |m| crate::tensor::element_text(dtype, m))
    };
    if host != tensor_ptr {
        crate::tensor::nsl_tensor_free(host);
    }
    nsl_str_from_rust(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(text: &str) -> FormatSpec {
        FormatSpec::parse(text).unwrap()
    }

    // Every expected string is what CPython's `format` gives.
    #[test]
    fn floats_format_as_python_does() {
        let cases: &[(f64, &str, &str)] = &[
            (0.123456, ".4f", "0.1235"),
            (-2.5, ".0f", "-2"),
            (3.0, "f", "3.000000"),
            (-0.001, ".2f", "-0.00"),
            (1234567.891, ",.2f", "1,234,567.89"),
            (1234.5, "010,.1f", "0,001,234.5"),
            (-12.5, "08.2f", "-0012.50"),
            (12.5, "+9.3f", "  +12.500"),
            (12.5, " .1f", " 12.5"),
            (0.5, "^10.1%", "  50.0%   "),
            (-7.0, "*<8.1f", "-7.0****"),
            (-7.0, "=8.1f", "-    7.0"),
            (12345.678, ".3e", "1.235e+04"),
            (0.000012, "E", "1.200000E-05"),
            (0.0, ".2e", "0.00e+00"),
            (1234567.0, "g", "1.23457e+06"),
            (0.0001, "g", "0.0001"),
            (0.00001234, "g", "1.234e-05"),
            (100.0, "g", "100"),
            (999999.5, "g", "1e+06"),
            (3.14159, ".3G", "3.14"),
            (0.0, "g", "0"),
            (f64::INFINITY, ".2f", "inf"),
            (f64::NEG_INFINITY, "8.2F", "    -INF"),
            (f64::NAN, ".3f", "nan"),
            (f64::INFINITY, "010,.2f", "0000000inf"),
        ];
        for &(value, text, want) in cases {
            assert_eq!(format_float(&spec(text), value), want, "{value} {text}");
        }
    }

    #[test]
    fn integers_and_strings_format_as_python_does() {
        let ints: &[(i64, &str, &str)] = &[
            (5, "d", "5"),
            (-5, "04d", "-005"),
            (42, "<6", "42    "),
            (1234567, ",", "1,234,567"),
            (1234, "08,", "0,001,234"),
            (7, ".2f", "7.00"),
            (i64::MIN, "d", "-9223372036854775808"),
        ];
        for &(value, text, want) in ints {
            assert_eq!(format_int(&spec(text), value), want, "{value} {text}");
        }
        for (value, text, want) in [
            ("train", "8", "train   "),
            ("train", ">8", "   train"),
            ("train", "^9s", "  train  "),
            ("train", ".3", "tra"),
            ("é", "-<3", "é--"),
        ] {
            assert_eq!(format_str(&spec(text), value), want, "{value} {text}");
        }
    }
}
