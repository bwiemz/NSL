//! Data source readers: JSONL, CSV, and memory-mapped binary files.
//!
//! These are small-data utilities for loading datasets into NSL programs.
//! For large-scale training data, prefer the streaming DataLoader pipeline.

use std::ffi::c_void;
use std::fs;
use std::io::{BufRead, BufReader};

use crate::cpu::create_tensor_with_shape_rs_dtype;
use crate::list::{nsl_list_new, nsl_list_push};
use crate::memory::checked_alloc;
use crate::string::nsl_str_from_rust;
use crate::tensor::{DTYPE_F32, DTYPE_U16_TOKEN, NslTensor};

/// Convert a (ptr, len) pair from the NSL ABI into a Rust `String`.
unsafe fn str_from_ptr_len(ptr: i64, len: i64) -> String {
    let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) };
    String::from_utf8_lossy(slice).into_owned()
}

/// Create an NslTensor with manually specified data pointer, length, dtype, and ownership.
fn create_mmap_tensor(data: *mut c_void, len: i64, dtype: u16, owns_data: u8) -> i64 {
    let shape_ptr = checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
    unsafe { *shape_ptr = len };
    let strides = NslTensor::compute_strides(shape_ptr, 1);

    let tensor = Box::new(NslTensor::new(
        data,
        shape_ptr,
        strides,
        1,
        len,
        0,
        dtype,
        owns_data,
        0,
    ));
    Box::into_raw(tensor) as i64
}

// ---------------------------------------------------------------------------
// JSONL reader
// ---------------------------------------------------------------------------

/// Load a JSONL file, extracting a named field from each line as a string.
///
/// Returns an NslList of NSL string pointers.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_load_jsonl(
    path_ptr: i64,
    path_len: i64,
    field_ptr: i64,
    field_len: i64,
) -> i64 {
    let path = unsafe { str_from_ptr_len(path_ptr, path_len) };
    let field = unsafe { str_from_ptr_len(field_ptr, field_len) };

    let file = match fs::File::open(&path) {
        Ok(f) => f,
        Err(e) => {
            crate::nsl_log!(WARN, "nsl", "nsl: nsl_load_jsonl: cannot open '{}': {}", path, e);
            return nsl_list_new();
        }
    };

    let list = nsl_list_new();
    let reader = BufReader::new(file);

    for (line_no, line_result) in reader.lines().enumerate() {
        let line = match line_result {
            Ok(l) => l,
            Err(e) => {
                crate::nsl_log!(WARN, "nsl", "nsl: nsl_load_jsonl: read error at line {}: {}", line_no + 1, e);
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let obj: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                crate::nsl_log!(WARN, "nsl", "nsl: nsl_load_jsonl: malformed JSON at line {}: {}",
                    line_no + 1,
                    e
                );
                continue;
            }
        };
        if let Some(val) = obj.get(&field) {
            let s = match val {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let nsl_s = nsl_str_from_rust(&s);
            nsl_list_push(list, nsl_s);
        }
    }

    list
}

// ---------------------------------------------------------------------------
// CSV reader
// ---------------------------------------------------------------------------

/// Parse a single CSV line, handling double-quoted fields and escaped quotes.
fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    // escaped quote
                    chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == ',' {
            fields.push(std::mem::take(&mut current));
        } else {
            current.push(ch);
        }
    }
    fields.push(current);
    fields
}

/// Load a CSV file, extracting a column by index.
///
/// `has_header`: 1 = skip first line, 0 = no header.
/// Returns an NslList of NSL string pointers.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_load_csv(
    path_ptr: i64,
    path_len: i64,
    col_idx: i64,
    has_header: i64,
) -> i64 {
    let path = unsafe { str_from_ptr_len(path_ptr, path_len) };

    let file = match fs::File::open(&path) {
        Ok(f) => f,
        Err(e) => {
            crate::nsl_log!(WARN, "nsl", "nsl: nsl_load_csv: cannot open '{}': {}", path, e);
            return nsl_list_new();
        }
    };

    let list = nsl_list_new();
    let reader = BufReader::new(file);
    let col = col_idx as usize;

    for (line_no, line_result) in reader.lines().enumerate() {
        // Skip header row
        if has_header == 1 && line_no == 0 {
            // consume and discard
            let _ = line_result;
            continue;
        }
        let line = match line_result {
            Ok(l) => l,
            Err(e) => {
                crate::nsl_log!(WARN, "nsl", "nsl: nsl_load_csv: read error at line {}: {}", line_no + 1, e);
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let fields = parse_csv_line(trimmed);
        if col < fields.len() {
            let nsl_s = nsl_str_from_rust(&fields[col]);
            nsl_list_push(list, nsl_s);
        }
    }

    list
}

// ---------------------------------------------------------------------------
// CSV matrix
// ---------------------------------------------------------------------------

/// The f32 value of one CSV field, or why it has none.
fn csv_number(field: &str) -> Result<f32, &'static str> {
    let text = field.trim();
    if text.is_empty() {
        return Err("is empty");
    }
    let value: f32 = text.parse().map_err(|_| "is not a number")?;
    // `parse` returns infinity for a finite number too large for f32.
    let digits = text.trim_start_matches(['+', '-']);
    if value.is_infinite() && digits.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
        return Err("does not fit in f32");
    }
    Ok(value)
}

/// The fields of a numeric CSV's row. A number cannot hold a comma, so the
/// line splits at every comma and a field may be quoted whole. Any other quote
/// stays in its field, which is then not a number (`parse_csv_line` would drop
/// it and read `1"2"` as 12).
fn csv_row_fields(line: &str) -> impl Iterator<Item = &str> {
    line.split(',').map(|field| {
        let field = field.trim();
        field
            .strip_prefix('"')
            .and_then(|inner| inner.strip_suffix('"'))
            .unwrap_or(field)
    })
}

/// Whether the first line of a CSV is a header, when the caller did not say.
fn csv_has_header(line: &str) -> Result<bool, String> {
    // A header's names may be quoted and hold commas.
    let fields: Vec<String> = parse_csv_line(line)
        .iter()
        .map(|f| f.trim().to_string())
        .collect();
    let numbers = fields.iter().filter(|f| f.parse::<f32>().is_ok()).count();
    if numbers == 0 {
        return Ok(true);
    }
    // What a table with unnamed columns is written with: a header that would
    // otherwise be read as one more row of data.
    let column_numbers =
        fields.len() >= 3 && fields.iter().enumerate().all(|(i, f)| *f == i.to_string());
    if numbers == fields.len() && !column_numbers {
        return Ok(false);
    }
    let why = if column_numbers {
        "looks like column numbers"
    } else {
        "is partly numeric"
    };
    Err(format!(
        "the first line {why}, so it may be a header or a row; pass has_header=true or has_header=false"
    ))
}

/// Parse a numeric CSV into its values, row-major, and its column count.
/// `has_header`: `None` detects it (see `csv_has_header`).
fn parse_csv_matrix(text: &str, has_header: Option<bool>) -> Result<(Vec<f32>, usize, usize), String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = text
        .lines()
        .enumerate()
        .map(|(i, line)| (i + 1, line))
        .filter(|(_, line)| !line.trim().is_empty())
        .peekable();
    if let Some(&(_, first)) = lines.peek() {
        let header = match has_header {
            Some(header) => header,
            None => csv_has_header(first)?,
        };
        if header {
            lines.next();
        }
    }

    let mut values = Vec::new();
    let (mut rows, mut cols, mut first_row) = (0, 0, 0);
    for (line_no, line) in lines {
        let mut n = 0;
        for field in csv_row_fields(line) {
            n += 1;
            values.push(csv_number(field).map_err(|why| {
                format!("line {line_no}, column {n}: `{}` {why}", field.trim())
            })?);
        }
        if rows == 0 {
            (cols, first_row) = (n, line_no);
        } else if n != cols {
            return Err(format!(
                "line {line_no} has {n} field(s), but line {first_row} has {cols}"
            ));
        }
        rows += 1;
    }
    if rows == 0 {
        return Err("has no rows of data".to_string());
    }
    Ok((values, rows, cols))
}

/// `load_csv_tensor(path, has_header=)`: a numeric CSV as an f32 tensor of
/// shape `[rows, columns]`. Any problem with the file ends the program: a
/// partial or padded matrix would train on wrong data.
///
/// `has_header`: 1 = the first line is a header, 0 = it is data, -1 = detect.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_load_csv_tensor(path_ptr: i64, path_len: i64, has_header: i64) -> i64 {
    let path = unsafe { str_from_ptr_len(path_ptr, path_len) };
    let has_header = (has_header >= 0).then_some(has_header != 0);
    let parsed = fs::read_to_string(&path)
        .map_err(|e| format!("cannot read it: {e}"))
        .and_then(|text| parse_csv_matrix(&text, has_header));
    let (values, rows, cols) = parsed.unwrap_or_else(|why| {
        crate::nsl_log!(ERROR, "nsl", "nsl: load_csv_tensor: '{path}': {why}");
        std::process::abort();
    });

    let tensor = create_tensor_with_shape_rs_dtype(&[rows as i64, cols as i64], DTYPE_F32);
    let data = NslTensor::from_ptr(tensor).data as *mut f32;
    unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), data, values.len()) };
    tensor
}

// ---------------------------------------------------------------------------
// Memory-mapped binary reader
// ---------------------------------------------------------------------------

/// Keep `mmap`, a map of `file`, for the life of the process, and say where it
/// is. It is recorded for the writers, which detach it before they truncate.
fn keep_mapped(file: &fs::File, mmap: memmap2::Mmap) -> *mut c_void {
    let map: &'static memmap2::Mmap = Box::leak(Box::new(mmap));
    crate::mapped_files::record(file, map);
    map.as_ptr() as *mut c_void
}

/// Memory-map a binary file as a flat 1D tensor.
///
/// `dtype`: 0 = f64, 1 = f32, 2 = i32, 3 = u16 token IDs.
///
/// For f64 and f32, the tensor data points directly into the mmap region (zero-copy).
/// For i32 and u16, values are converted to f64 and stored in a heap-allocated buffer.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_load_mmap(path_ptr: i64, path_len: i64, dtype: i64) -> i64 {
    let path = unsafe { str_from_ptr_len(path_ptr, path_len) };

    let file = match fs::File::open(&path) {
        Ok(f) => f,
        Err(e) => {
            crate::nsl_log!(ERROR, "nsl", "nsl: nsl_load_mmap: cannot open '{}': {}", path, e);
            std::process::abort();
        }
    };

    let mmap = match unsafe { memmap2::Mmap::map(&file) } {
        Ok(m) => m,
        Err(e) => {
            crate::nsl_log!(ERROR, "nsl", "nsl: nsl_load_mmap: mmap failed for '{}': {}", path, e);
            std::process::abort();
        }
    };

    let byte_len = mmap.len();

    match dtype {
        0 => {
            // f64: zero-copy
            let elem_size = std::mem::size_of::<f64>();
            let n_elements = byte_len / elem_size;
            create_mmap_tensor(keep_mapped(&file, mmap), n_elements as i64, 0, 0)
        }
        1 => {
            // f32: zero-copy
            let elem_size = std::mem::size_of::<f32>();
            let n_elements = byte_len / elem_size;
            create_mmap_tensor(keep_mapped(&file, mmap), n_elements as i64, 1, 0)
        }
        2 => {
            // i32 -> f64 conversion
            let elem_size = std::mem::size_of::<i32>();
            let n_elements = byte_len / elem_size;
            let out_buf = checked_alloc(n_elements * std::mem::size_of::<f64>()) as *mut f64;
            let src = mmap.as_ptr() as *const i32;
            for i in 0..n_elements {
                unsafe {
                    *out_buf.add(i) = *src.add(i) as f64;
                }
            }
            create_mmap_tensor(out_buf as *mut c_void, n_elements as i64, 0, 1)
        }
        3 => {
            // u16: zero-copy mmap (pre-tokenized LLM datasets).
            // Conversion to f64/f32 happens lazily per-batch in the DataLoader.
            // Preserve the public load_mmap(..., 3) API, but store a distinct
            // internal dtype so runtime scalar helpers do not alias BF16.
            let elem_size = std::mem::size_of::<u16>();
            let n_elements = byte_len / elem_size;
            create_mmap_tensor(keep_mapped(&file, mmap), n_elements as i64, DTYPE_U16_TOKEN, 0)
        }
        _ => {
            crate::nsl_log!(ERROR, "nsl", "nsl: nsl_load_mmap: unsupported dtype {}", dtype);
            std::process::abort();
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn matrix(text: &str, has_header: Option<bool>) -> (Vec<f32>, usize, usize) {
        parse_csv_matrix(text, has_header).unwrap()
    }

    fn refusal(text: &str, has_header: Option<bool>) -> String {
        parse_csv_matrix(text, has_header).unwrap_err()
    }

    #[test]
    fn csv_matrix_reads_rows_and_detects_the_header() {
        let want = (vec![1.0, 2.5, -3.0, 4e3], 2, 2);
        assert_eq!(matrix("1,2.5\n-3,4e3\n", None), want);
        // Named columns, CRLF, a BOM, blank lines, spaces and quotes.
        assert_eq!(matrix("\u{feff}a,b\r\n\r\n 1 , 2.5\r\n\"-3\",\"4e3\"\r\n\r\n", None), want);
        // Saying so wins over detection.
        assert_eq!(matrix("1,2\n3,4\n", Some(true)), (vec![3.0, 4.0], 1, 2));
        assert_eq!(matrix("0,1,2\n3,4,5\n", Some(false)).1, 2);
        // One column is still a matrix.
        assert_eq!(matrix("y\n1\n0\n", None), (vec![1.0, 0.0], 2, 1));
        assert!(matrix("nan,inf\n", Some(false)).0[0].is_nan());
    }

    #[test]
    fn csv_matrix_refuses_what_it_cannot_read_exactly() {
        assert_eq!(refusal("a,b\n1,2\n3\n", None), "line 3 has 1 field(s), but line 2 has 2");
        assert_eq!(refusal("1,2\n3,x\n", None), "line 2, column 2: `x` is not a number");
        assert_eq!(refusal("1,2\n3,\n", None), "line 2, column 2: `` is empty");
        assert_eq!(refusal("1\n1e39\n", None), "line 2, column 1: `1e39` does not fit in f32");
        assert_eq!(refusal("a,b\n", None), "has no rows of data");
        assert_eq!(refusal("", None), "has no rows of data");
        assert!(refusal("id,2020\n1,2\n", None).contains("is partly numeric"));
        assert!(refusal("0,1,2\n3,4,5\n", None).contains("looks like column numbers"));
        assert_eq!(refusal("a,b\n1,2\n", Some(false)), "line 1, column 1: `a` is not a number");
        // A stray quote is not dropped, joining the digits around it.
        assert_eq!(refusal("1\n1\"2\"\n", None), "line 2, column 1: `1\"2\"` is not a number");
        assert_eq!(refusal("1\n\"1\"2\n", None), "line 2, column 1: `\"1\"2` is not a number");
        assert_eq!(refusal("1,2\n\"1,5\",2\n", None), "line 2, column 1: `\"1` is not a number");
    }

    #[test]
    fn csv_tensor_has_the_files_shape_and_values() {
        let dir = std::env::temp_dir().join(format!("nsl_test_csv_matrix_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.csv");
        fs::write(&path, "x0,x1,y\n0.1,2,0\n-3.5,4,1\n").unwrap();
        let path = path.to_str().unwrap();

        let tensor_ptr =
            nsl_load_csv_tensor(path.as_ptr() as i64, path.len() as i64, -1);
        let t = NslTensor::from_ptr(tensor_ptr);
        assert_eq!((t.ndim, t.len, t.dtype), (2, 6, DTYPE_F32));
        assert_eq!(unsafe { (*t.shape, *t.shape.add(1)) }, (2, 3));
        let values = unsafe { std::slice::from_raw_parts(t.data as *const f32, 6) };
        assert_eq!(values, [0.1, 2.0, 0.0, -3.5, 4.0, 1.0]);
        crate::tensor::nsl_tensor_free(tensor_ptr);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn test_load_jsonl() {
        let dir = std::env::temp_dir().join("nsl_test_jsonl");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test.jsonl");
        {
            let mut f = fs::File::create(&path).unwrap();
            writeln!(f, r#"{{"text": "hello", "label": 1}}"#).unwrap();
            writeln!(f, r#"{{"text": "world", "label": 2}}"#).unwrap();
            writeln!(f, r#"{{"text": "foo", "label": 3}}"#).unwrap();
        }

        let path_str = path.to_str().unwrap();
        let field = "text";
        let list = nsl_load_jsonl(
            path_str.as_ptr() as i64,
            path_str.len() as i64,
            field.as_ptr() as i64,
            field.len() as i64,
        );
        assert_eq!(crate::list::nsl_list_len(list), 3);
    }

    #[test]
    fn test_load_csv() {
        let dir = std::env::temp_dir().join("nsl_test_csv");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test.csv");
        {
            let mut f = fs::File::create(&path).unwrap();
            writeln!(f, "name,age,city").unwrap();
            writeln!(f, "Alice,30,NYC").unwrap();
            writeln!(f, "Bob,25,LA").unwrap();
        }

        let path_str = path.to_str().unwrap();
        let list = nsl_load_csv(
            path_str.as_ptr() as i64,
            path_str.len() as i64,
            0, // column 0 = name
            1, // has header
        );
        assert_eq!(crate::list::nsl_list_len(list), 2);
    }

    #[test]
    fn test_load_mmap_f64() {
        let dir = std::env::temp_dir().join("nsl_test_mmap");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test_f64.bin");
        {
            let data: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(data.as_ptr() as *const u8, 4 * std::mem::size_of::<f64>())
            };
            fs::write(&path, bytes).unwrap();
        }

        let path_str = path.to_str().unwrap();
        let tensor_ptr = nsl_load_mmap(
            path_str.as_ptr() as i64,
            path_str.len() as i64,
            0, // dtype = f64
        );
        let tensor = NslTensor::from_ptr(tensor_ptr);
        assert_eq!(tensor.len, 4);
        assert_eq!(tensor.owns_data, 0);
        assert_eq!(tensor.dtype, 0);
    }

    #[test]
    fn test_load_mmap_u16() {
        let dir = std::env::temp_dir().join("nsl_test_mmap");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test_u16.bin");
        {
            let data: [u16; 4] = [100, 200, 50256, 42];
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    data.as_ptr() as *const u8,
                    4 * std::mem::size_of::<u16>(),
                )
            };
            fs::write(&path, bytes).unwrap();
        }

        let path_str = path.to_str().unwrap();
        let tensor_ptr = nsl_load_mmap(
            path_str.as_ptr() as i64,
            path_str.len() as i64,
            3, // dtype = u16
        );
        let tensor = NslTensor::from_ptr(tensor_ptr);
        assert_eq!(tensor.len, 4);
        assert_eq!(tensor.owns_data, 0); // mmap'd data — tensor does not own the buffer
        assert_eq!(tensor.dtype, DTYPE_U16_TOKEN);
        // Verify raw u16 data is accessible
        unsafe {
            let data = tensor.data as *const u16;
            assert_eq!(*data.add(2), 50256u16);
        }

        crate::tensor::nsl_tensor_free(tensor_ptr);
    }

    #[test]
    fn test_load_mmap_u16_slice_preserves_dtype_and_values() {
        let dir = std::env::temp_dir().join("nsl_test_mmap");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test_u16_slice.bin");
        {
            let data: [u16; 5] = [100, 200, 50256, 42, 7];
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    data.as_ptr() as *const u8,
                    data.len() * std::mem::size_of::<u16>(),
                )
            };
            fs::write(&path, bytes).unwrap();
        }

        let path_str = path.to_str().unwrap();
        let tensor_ptr = nsl_load_mmap(
            path_str.as_ptr() as i64,
            path_str.len() as i64,
            3, // dtype = u16
        );

        let slice_ptr = crate::tensor::nsl_tensor_slice(tensor_ptr, 0, 1, 4);
        let slice = NslTensor::from_ptr(slice_ptr);
        assert_eq!(slice.len, 3);
        assert_eq!(slice.dtype, DTYPE_U16_TOKEN);
        assert_eq!(slice.owns_data, 1);

        unsafe {
            let data = slice.data as *const u16;
            assert_eq!(*data.add(0), 200u16);
            assert_eq!(*data.add(1), 50256u16);
            assert_eq!(*data.add(2), 42u16);
        }

        assert_eq!(slice.read_index(1), 50256);

        let item_ptr = crate::tensor::nsl_tensor_slice(tensor_ptr, 0, 2, 3);
        assert_eq!(crate::tensor::nsl_tensor_item(item_ptr), 50256.0);

        crate::tensor::nsl_tensor_free(item_ptr);
        crate::tensor::nsl_tensor_free(slice_ptr);
        crate::tensor::nsl_tensor_free(tensor_ptr);
    }

    #[test]
    fn test_mmap_u16_reshape_view_remains_borrowed() {
        let dir = std::env::temp_dir().join("nsl_test_mmap");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test_u16_view.bin");
        {
            let data: [u16; 4] = [100, 200, 50256, 42];
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    data.as_ptr() as *const u8,
                    data.len() * std::mem::size_of::<u16>(),
                )
            };
            fs::write(&path, bytes).unwrap();
        }

        let path_str = path.to_str().unwrap();
        let tensor_ptr = nsl_load_mmap(
            path_str.as_ptr() as i64,
            path_str.len() as i64,
            3,
        );

        let shape = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape, 2);
        crate::list::nsl_list_push(shape, 2);

        let view_ptr = crate::tensor::nsl_tensor_reshape(tensor_ptr, shape);
        let view = NslTensor::from_ptr(view_ptr);
        assert!(!view.has_writable_storage());

        crate::list::nsl_list_free(shape);
        crate::tensor::nsl_tensor_free(view_ptr);
        crate::tensor::nsl_tensor_free(tensor_ptr);
    }
}
