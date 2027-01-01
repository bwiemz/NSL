use std::ffi::CStr;
use std::os::raw::c_char;

use crate::memory::checked_alloc;

unsafe fn as_cstr(ptr: i64) -> &'static CStr {
    unsafe { CStr::from_ptr(ptr as *const c_char) }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_read_file(path: i64) -> i64 {
    let path_str = unsafe { as_cstr(path) }.to_str().unwrap_or("");
    match std::fs::read(path_str) {
        Ok(contents) => {
            // A str ends at its first zero byte, and `nsl_string_free` takes
            // its size from there, so no more than that is allocated.
            let len = CStr::from_bytes_until_nul(&contents)
                .map_or(contents.len(), |text| text.to_bytes().len());
            let ptr = checked_alloc(len + 1);
            unsafe {
                std::ptr::copy_nonoverlapping(contents.as_ptr(), ptr, len);
                *ptr.add(len) = 0;
            }
            ptr as i64
        }
        Err(_) => {
            crate::nsl_log!(ERROR, "nsl", "nsl: could not open file '{}' for reading", path_str);
            std::process::abort();
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_write_file(path: i64, content: i64) {
    let path_str = unsafe { as_cstr(path) }.to_str().unwrap_or("");
    let content_str = unsafe { as_cstr(content) }.to_str().unwrap_or("");
    crate::mapped_files::detach(path_str);
    if std::fs::write(path_str, content_str).is_err() {
        crate::nsl_log!(ERROR, "nsl", "nsl: could not open file '{}' for writing", path_str);
        std::process::abort();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_append_file(path: i64, content: i64) {
    use std::io::Write;
    let path_str = unsafe { as_cstr(path) }.to_str().unwrap_or("");
    let content_str = unsafe { as_cstr(content) }.to_str().unwrap_or("");
    let mut file = match std::fs::OpenOptions::new().append(true).create(true).open(path_str) {
        Ok(f) => f,
        Err(_) => {
            crate::nsl_log!(ERROR, "nsl", "nsl: could not open file '{}' for appending", path_str);
            std::process::abort();
        }
    };
    if file.write_all(content_str.as_bytes()).is_err() {
        crate::nsl_log!(ERROR, "nsl", "nsl: could not write to file '{}'", path_str);
        std::process::abort();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_file_exists(path: i64) -> i8 {
    let path_str = unsafe { as_cstr(path) }.to_str().unwrap_or("");
    if std::path::Path::new(path_str).exists() { 1 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::stats;

    /// `nsl_string_free` takes a str's size from its first zero byte, so that
    /// is all that reading a file may allocate.
    #[test]
    fn a_file_with_a_zero_byte_allocates_what_freeing_it_gives_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("zero");
        let mut contents = b"abc\0".to_vec();
        contents.resize(2 << 20, b'x');
        std::fs::write(&path, &contents).unwrap();
        let path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        stats::reset();
        let text = nsl_read_file(path.as_ptr() as i64);
        assert_eq!(unsafe { as_cstr(text) }.to_bytes(), b"abc");
        crate::string::nsl_string_free(text);
        assert_eq!((stats::alloc_bytes(), stats::free_bytes()), (4, 4));
    }
}
