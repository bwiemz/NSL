use std::ffi::CStr;
use std::os::raw::c_char;

use crate::memory::checked_alloc;

unsafe fn as_cstr(ptr: i64) -> &'static CStr {
    unsafe { CStr::from_ptr(ptr as *const c_char) }
}

fn alloc_bytes(bytes: &[u8]) -> i64 {
    let ptr = checked_alloc(bytes.len() + 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        *ptr.add(bytes.len()) = 0;
    }
    ptr as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_repeat(s: i64, n: i64) -> i64 {
    let bytes = unsafe { as_cstr(s) }.to_bytes();
    if n <= 0 || bytes.is_empty() {
        return alloc_bytes(b"");
    }
    let repeated: Vec<u8> = bytes.repeat(n as usize);
    alloc_bytes(&repeated)
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_eq(a: i64, b: i64) -> i64 {
    if a == b {
        return 1;
    }
    if a == 0 || b == 0 {
        return 0;
    }
    let sa = unsafe { as_cstr(a) }.to_bytes();
    let sb = unsafe { as_cstr(b) }.to_bytes();
    if sa == sb { 1 } else { 0 }
}

/// `s[lo:hi:step]`, counted in characters. `i64::MIN` is an omitted bound.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_slice(s: i64, lo: i64, hi: i64, step: i64) -> i64 {
    if s == 0 {
        return alloc_bytes(b"");
    }
    let text = unsafe { as_cstr(s) }.to_string_lossy();
    let step = if step == i64::MIN { 1 } else { step };
    if step == 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: slice step cannot be zero");
        std::process::abort();
    }
    let len = if text.is_ascii() { text.len() } else { text.chars().count() } as i64;
    // Where a walk in this direction starts and stops when nothing is said,
    // and the range a given bound is clamped to.
    let (first, last) = if step > 0 { (0, len) } else { (len - 1, -1) };
    let bound = |given: i64, omitted: i64| match given {
        i64::MIN => omitted,
        n if n < 0 => (n + len).clamp(first.min(last), first.max(last)),
        n => n.clamp(first.min(last), first.max(last)),
    };
    let (lo, hi) = (bound(lo, first), bound(hi, last));
    if text.is_ascii() {
        let bytes = text.as_bytes();
        if step == 1 {
            return alloc_bytes(&bytes[lo as usize..hi.max(lo) as usize]);
        }
        return alloc_bytes(&walk(lo, hi, step).map(|i| bytes[i]).collect::<Vec<u8>>());
    }
    let chars: Vec<char> = text.chars().collect();
    alloc_bytes(walk(lo, hi, step).map(|i| chars[i]).collect::<String>().as_bytes())
}

fn walk(lo: i64, hi: i64, step: i64) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(lo), move |i| i.checked_add(step))
        .take_while(move |&i| if step > 0 { i < hi } else { i > hi })
        .map(|i| i as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_count_characters_and_clamp() {
        const NONE: i64 = i64::MIN;
        let cases = [
            ("hello", 1, 3, NONE, "el"),
            ("hello", -3, NONE, NONE, "llo"),
            ("hello", NONE, NONE, -1, "olleh"),
            ("hello", 3, 0, -1, "lle"),
            ("hello", NONE, NONE, 2, "hlo"),
            ("hello", 4, 2, NONE, ""),
            ("hello", 2, 99, NONE, "llo"),
            ("hello", 9, 12, NONE, ""),
            ("hello", 99, NONE, -2, "olh"),
            ("", NONE, NONE, NONE, ""),
            ("", NONE, NONE, -1, ""),
            ("n\u{e9}e!", 1, 3, NONE, "\u{e9}e"),
            ("n\u{e9}e!", NONE, NONE, -1, "!e\u{e9}n"),
        ];
        for (text, lo, hi, step, want) in cases {
            let text = std::ffi::CString::new(text).unwrap();
            let got = nsl_str_slice(text.as_ptr() as i64, lo, hi, step);
            assert_eq!(unsafe { as_cstr(got) }.to_str().unwrap(), want, "{text:?}[{lo}:{hi}:{step}]");
        }
    }
}
