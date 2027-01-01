use std::ffi::CStr;
use std::os::raw::c_char;

use crate::list::{nsl_list_new, nsl_list_push};
use crate::memory::checked_alloc;

/// Helper: convert i64 pointer to &CStr
unsafe fn as_cstr(ptr: i64) -> &'static CStr {
    unsafe { CStr::from_ptr(ptr as *const c_char) }
}

/// Helper: allocate a C string copy. A str cannot hold a zero byte: one that
/// would is empty instead.
fn alloc_cstring(s: &str) -> i64 {
    let bytes = s.as_bytes();
    alloc_bytes(if bytes.contains(&0) { b"" } else { bytes })
}

/// Helper: allocate a copy of a byte slice as C string
fn alloc_bytes(bytes: &[u8]) -> i64 {
    let ptr = checked_alloc(bytes.len() + 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        *ptr.add(bytes.len()) = 0; // null terminator
    }
    ptr as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_concat(a: i64, b: i64) -> i64 {
    let sa = unsafe { as_cstr(a) }.to_bytes();
    let sb = unsafe { as_cstr(b) }.to_bytes();
    let len = sa.len() + sb.len();
    let ptr = checked_alloc(len + 1);
    // SAFETY: `ptr` has room for both and the zero byte, and is new.
    unsafe {
        std::ptr::copy_nonoverlapping(sa.as_ptr(), ptr, sa.len());
        std::ptr::copy_nonoverlapping(sb.as_ptr(), ptr.add(sa.len()), sb.len());
        *ptr.add(len) = 0;
    }
    ptr as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_int_to_str(value: i64) -> i64 {
    // Written from the last digit back, without a `format!` and its String.
    // 20 bytes hold the longest, `i64::MIN`.
    let mut text = [0u8; 20];
    let mut at = text.len();
    let mut left = value.unsigned_abs();
    loop {
        at -= 1;
        text[at] = b'0' + (left % 10) as u8;
        left /= 10;
        if left == 0 {
            break;
        }
    }
    if value < 0 {
        at -= 1;
        text[at] = b'-';
    }
    alloc_bytes(&text[at..])
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_float_to_str(value: f64) -> i64 {
    alloc_cstring(&crate::print::format_float(value))
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_bool_to_str(value: i8) -> i64 {
    if value != 0 {
        alloc_cstring("true")
    } else {
        alloc_cstring("false")
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_to_int(s: i64) -> i64 {
    let cstr = unsafe { as_cstr(s) };
    let text = cstr.to_str().unwrap_or("");
    match text.trim().parse::<i64>() {
        Ok(v) => v,
        Err(_) => {
            crate::nsl_log!(ERROR, "nsl", "nsl: invalid int conversion from string '{}'", text);
            std::process::abort();
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_to_float(s: i64) -> f64 {
    let cstr = unsafe { as_cstr(s) };
    let text = cstr.to_str().unwrap_or("");
    match text.trim().parse::<f64>() {
        Ok(v) => v,
        Err(_) => {
            crate::nsl_log!(ERROR, "nsl", "nsl: invalid float conversion from string '{}'", text);
            std::process::abort();
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_len(s: i64) -> i64 {
    unsafe { as_cstr(s) }.to_string_lossy().chars().count() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_upper(s: i64) -> i64 {
    let cstr = unsafe { as_cstr(s) };
    let text = cstr.to_str().unwrap_or("");
    alloc_cstring(&text.to_uppercase())
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_lower(s: i64) -> i64 {
    let cstr = unsafe { as_cstr(s) };
    let text = cstr.to_str().unwrap_or("");
    alloc_cstring(&text.to_lowercase())
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_strip(s: i64) -> i64 {
    let cstr = unsafe { as_cstr(s) };
    let text = cstr.to_str().unwrap_or("");
    alloc_cstring(text.trim())
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_split(s: i64, sep: i64) -> i64 {
    let text = unsafe { as_cstr(s) }.to_str().unwrap_or("");
    let separator = unsafe { as_cstr(sep) }.to_str().unwrap_or("");
    let result = nsl_list_new();

    if separator.is_empty() {
        // Split into individual characters
        for ch in text.chars() {
            let cs = alloc_cstring(&ch.to_string());
            nsl_list_push(result, cs);
        }
    } else {
        for part in text.split(separator) {
            let cs = alloc_cstring(part);
            nsl_list_push(result, cs);
        }
    }
    result
}

/// Python's `str.isspace()`: Unicode white space and the four information
/// separators.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `s.split(sep, maxsplit)`: at most `maxsplit` splits, every one when it is
/// negative. With no `sep` (0) the parts are what runs of white space
/// separate, and none of them is empty.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_split_max(s: i64, sep: i64, maxsplit: i64) -> i64 {
    let text = unsafe { as_cstr(s) }.to_str().unwrap_or("");
    let limit = usize::try_from(maxsplit).unwrap_or(usize::MAX);
    let result = nsl_list_new();
    let push = |part: &str| nsl_list_push(result, alloc_cstring(part));
    if sep == 0 {
        let mut rest = text.trim_start_matches(is_space);
        let mut splits = 0;
        while !rest.is_empty() {
            let at = if splits < limit { rest.find(is_space) } else { None };
            let Some(at) = at else {
                push(rest);
                break;
            };
            push(&rest[..at]);
            rest = rest[at..].trim_start_matches(is_space);
            splits += 1;
        }
    } else {
        let separator = unsafe { as_cstr(sep) }.to_str().unwrap_or("");
        if separator.is_empty() {
            crate::nsl_log!(ERROR, "nsl", "nsl: split(): the separator is empty");
            std::process::abort();
        }
        text.splitn(limit.saturating_add(1), separator).for_each(push);
    }
    result
}

/// `s.strip(chars)`: without the leading and trailing characters that are in
/// `chars`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_strip_chars(s: i64, chars: i64) -> i64 {
    // `strip(none)`.
    if chars == 0 {
        return nsl_str_strip(s);
    }
    let text = unsafe { as_cstr(s) }.to_str().unwrap_or("");
    let chars = unsafe { as_cstr(chars) }.to_str().unwrap_or("");
    alloc_cstring(text.trim_matches(|c| chars.contains(c)))
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_join(sep: i64, list_ptr: i64) -> i64 {
    let separator = unsafe { as_cstr(sep) }.to_str().unwrap_or("");
    let list = crate::list::NslList::from_ptr(list_ptr);

    let mut parts: Vec<String> = Vec::new();
    for i in 0..list.len {
        let elem_ptr = list.peek(i as usize);
        let elem = unsafe { as_cstr(elem_ptr) }.to_str().unwrap_or("");
        parts.push(elem.to_string());
    }
    alloc_cstring(&parts.join(separator))
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_replace(s: i64, old_s: i64, new_s: i64) -> i64 {
    let text = unsafe { as_cstr(s) }.to_str().unwrap_or("");
    let old = unsafe { as_cstr(old_s) }.to_str().unwrap_or("");
    let new = unsafe { as_cstr(new_s) }.to_str().unwrap_or("");

    if old.is_empty() {
        return alloc_cstring(text);
    }
    alloc_cstring(&text.replace(old, new))
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_find(s: i64, sub: i64) -> i64 {
    let text = unsafe { as_cstr(s) }.to_str().unwrap_or("");
    let substr = unsafe { as_cstr(sub) }.to_str().unwrap_or("");
    match text.find(substr) {
        Some(pos) => pos as i64,
        None => -1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_startswith(s: i64, prefix: i64) -> i8 {
    let text = unsafe { as_cstr(s) }.to_str().unwrap_or("");
    let pfx = unsafe { as_cstr(prefix) }.to_str().unwrap_or("");
    if text.starts_with(pfx) { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_endswith(s: i64, suffix: i64) -> i8 {
    let text = unsafe { as_cstr(s) }.to_str().unwrap_or("");
    let sfx = unsafe { as_cstr(suffix) }.to_str().unwrap_or("");
    if text.ends_with(sfx) { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_contains(s: i64, sub: i64) -> i8 {
    let text = unsafe { as_cstr(s) }.to_str().unwrap_or("");
    let substr = unsafe { as_cstr(sub) }.to_str().unwrap_or("");
    if text.contains(substr) { 1 } else { 0 }
}

/// Create a NUL-terminated C string from a Rust &str. Returns pointer as i64.
pub fn nsl_str_from_rust(s: &str) -> i64 {
    let ptr = crate::memory::checked_alloc(s.len() + 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), ptr, s.len());
        *ptr.add(s.len()) = 0; // NUL terminator
    }
    ptr as i64
}

/// Free a dynamically allocated string (allocated by checked_alloc).
/// Used for tokenizer decode return values and other dynamic strings.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_string_free(ptr: i64) {
    if ptr == 0 { return; }
    // Strings are null-terminated C strings allocated via checked_alloc.
    // We need to find the length to free the right amount.
    let cstr = unsafe { CStr::from_ptr(ptr as *const c_char) };
    let len = cstr.to_bytes_with_nul().len();
    unsafe { crate::memory::checked_free(ptr as *mut u8, len); }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &str) -> i64 {
        alloc_cstring(v)
    }

    fn parts(list: i64) -> Vec<String> {
        crate::list::NslList::from_ptr(list)
            .peek_all()
            .iter()
            .map(|&item| unsafe { as_cstr(item) }.to_string_lossy().into_owned())
            .collect()
    }

    fn text(value: i64) -> &'static str {
        unsafe { as_cstr(value) }.to_str().unwrap()
    }

    #[test]
    fn int_to_str_writes_what_display_does() {
        for value in [0, 7, -7, 9, 10, -10, 100, 1_000_000_007, i64::MAX, i64::MIN + 1, i64::MIN] {
            let written = nsl_int_to_str(value);
            assert_eq!(text(written), value.to_string());
            nsl_string_free(written);
        }
    }

    #[test]
    fn concat_copies_both_and_a_str_holds_no_zero_byte() {
        for (a, b) in [("", ""), ("ab", ""), ("", "é"), ("abcdefg", "h"), ("a longer one, ", "and more")] {
            let joined = nsl_str_concat(s(a), s(b));
            assert_eq!(text(joined), format!("{a}{b}"));
            nsl_string_free(joined);
        }
        assert_eq!(text(alloc_cstring("a\0b")), "");
    }

    /// Python 3's answers.
    #[test]
    fn split_with_a_limit_and_on_white_space() {
        let text = "  a b\t c  ";
        let split = |sep: i64, max| parts(nsl_str_split_max(s(text), sep, max));
        assert_eq!(split(0, -1), ["a", "b", "c"]);
        assert_eq!(split(0, 0), ["a b\t c  "]);
        assert_eq!(split(0, 1), ["a", "b\t c  "]);
        assert_eq!(split(s(" "), -1), ["", "", "a", "b\t", "c", "", ""]);
        assert_eq!(split(s(" "), 2), ["", "", "a b\t c  "]);
        assert_eq!(parts(nsl_str_split_max(s(""), 0, -1)), [""; 0]);
        assert_eq!(parts(nsl_str_split_max(s("\u{1c}x\u{a0}y"), 0, -1)), ["x", "y"]);
    }

    #[test]
    fn strip_takes_the_characters_given() {
        let strip = |text, chars: i64| {
            unsafe { as_cstr(nsl_str_strip_chars(s(text), chars)) }.to_string_lossy().into_owned()
        };
        assert_eq!(strip("xyhixyx", s("yx")), "hi");
        assert_eq!(strip("héllo é", s("é o")), "héll");
        assert_eq!(strip("  a  ", s("")), "  a  ");
        assert_eq!(strip("  a  ", 0), "a");
    }
}
