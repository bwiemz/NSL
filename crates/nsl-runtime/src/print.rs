use std::ffi::CStr;
use std::os::raw::c_char;

#[unsafe(no_mangle)]
pub extern "C" fn nsl_print_int(value: i64) {
    println!("{}", value);
}

/// The text of a float, wherever NSL shows one: like C's `%g`, a whole number
/// has no decimal point.
pub(crate) fn format_float(value: f64) -> String {
    if value == value.floor() && value.abs() < 1e15 {
        (value as i64).to_string()
    } else {
        value.to_string()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_print_float(value: f64) {
    println!("{}", format_float(value));
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_print_str(value: i64) {
    if value == 0 {
        println!("(null)");
        return;
    }
    let ptr = value as *const c_char;
    let cstr = unsafe { CStr::from_ptr(ptr) };
    match cstr.to_str() {
        Ok(s) => println!("{}", s),
        Err(_) => println!("(invalid utf-8)"),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_print_bool(value: i8) {
    if value != 0 {
        println!("true");
    } else {
        println!("false");
    }
}
