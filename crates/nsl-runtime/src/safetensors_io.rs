// M18b: Safetensors read/write FFI

use std::ffi::c_void;

use crate::dict::{nsl_dict_keys, nsl_dict_new, nsl_dict_set_str};
use crate::list::NslList;
use crate::memory::checked_alloc;
use crate::tensor::{NslTensor, DTYPE_BF16, DTYPE_F32, DTYPE_F64, DTYPE_FP16};

// ─────────────────────────────────────────────────────────────────────────────
// Helper: allocate a NUL-terminated C string
// ─────────────────────────────────────────────────────────────────────────────
pub(crate) fn alloc_c_string(s: &str) -> *mut u8 {
    let bytes = s.as_bytes();
    let ptr = checked_alloc(bytes.len() + 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        *ptr.add(bytes.len()) = 0;
    }
    ptr
}

/// An integer of a weights file as f32, refused when f32 cannot hold it: every
/// integer up to 2^24 in magnitude fits, a larger one only if it has few enough
/// significant bits. Rounding one gave a different id, count or offset.
pub fn int_to_f32(v: i64) -> Result<f32, String> {
    let f = v as f32;
    // i128: `i64::MAX as f32` is 2^63, which saturates back to `i64::MAX`.
    if f as i128 == i128::from(v) {
        Ok(f)
    } else {
        Err(format!(
            "the integer {v} cannot be held exactly by an f32 tensor (integers up to 2^24 can)"
        ))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: convert safetensors dtype bytes → Vec<f32>
// ─────────────────────────────────────────────────────────────────────────────
/// Refuse-loudly: an unsupported dtype returns `Err` naming the dtype and the
/// supported list instead of silently producing zeros (which corrupted loads).
pub fn convert_to_f32(dtype: safetensors::Dtype, data: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        safetensors::Dtype::F32 => {
            // Interpret bytes directly as f32
            let count = data.len() / 4;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let bytes: [u8; 4] = data[i * 4..(i + 1) * 4].try_into().unwrap();
                out.push(f32::from_le_bytes(bytes));
            }
            Ok(out)
        }
        safetensors::Dtype::F64 => {
            let count = data.len() / 8;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let bytes: [u8; 8] = data[i * 8..(i + 1) * 8].try_into().unwrap();
                let v = f64::from_le_bytes(bytes);
                out.push(v as f32);
            }
            Ok(out)
        }
        safetensors::Dtype::F16 => {
            let count = data.len() / 2;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let bytes: [u8; 2] = data[i * 2..(i + 1) * 2].try_into().unwrap();
                let v = half::f16::from_le_bytes(bytes);
                out.push(f32::from(v));
            }
            Ok(out)
        }
        safetensors::Dtype::BF16 => {
            let count = data.len() / 2;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let bytes: [u8; 2] = data[i * 2..(i + 1) * 2].try_into().unwrap();
                let v = half::bf16::from_le_bytes(bytes);
                out.push(f32::from(v));
            }
            Ok(out)
        }
        safetensors::Dtype::I32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| int_to_f32(i32::from_le_bytes(bytes).into()))
            .collect(),
        safetensors::Dtype::I64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&bytes| int_to_f32(i64::from_le_bytes(bytes)))
            .collect(),
        other => Err(format!(
            "unsupported dtype {:?}; supported dtypes: F32, F64, F16, BF16, I32, I64",
            other
        )),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: build an NslTensor (f32, device) from a Vec<f32> and shape
// ─────────────────────────────────────────────────────────────────────────────
pub(crate) fn allocate_f32_tensor(
    f32_data: &[f32],
    shape: &[usize],
    ndim: i64,
    len: i64,
    device: u8,
) -> NslTensor {
    // Allocate and copy shape
    let shape_ptr = checked_alloc((ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
    for (i, &d) in shape.iter().enumerate() {
        unsafe { *shape_ptr.add(i) = d as i64 };
    }

    let strides_ptr = NslTensor::compute_strides(shape_ptr, ndim);

    let data_ptr: *mut c_void = if device == 0 {
        // CPU path
        let raw = checked_alloc((len as usize) * std::mem::size_of::<f32>()) as *mut f32;
        unsafe {
            std::ptr::copy_nonoverlapping(f32_data.as_ptr(), raw, len as usize);
        }
        raw as *mut c_void
    } else {
        // GPU path (cuda feature)
        #[cfg(feature = "cuda")]
        {
            let data_size = (len as usize) * std::mem::size_of::<f32>();
            let raw = crate::cuda::inner::alloc_managed(data_size);
            // Device memory: copy from host via explicit memcpy
            crate::cuda::inner::memcpy_htod(
                raw,
                f32_data.as_ptr() as *const std::ffi::c_void,
                data_size,
            );
            raw
        }
        #[cfg(not(feature = "cuda"))]
        {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_load: device>0 requires CUDA feature");
            std::process::abort();
        }
    };

    NslTensor::new(
        data_ptr,
        shape_ptr,
        strides_ptr,
        ndim,
        len,
        device,
        1, // f32
        1,
        0,
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// FFI: nsl_safetensors_load
// ─────────────────────────────────────────────────────────────────────────────

/// Load a .safetensors file and return an NslDict (i64 ptr) of name → NslTensor.
/// All tensors are loaded as f32 (dtype=1).
/// `device`: 0 = CPU, 1+ = CUDA device
#[unsafe(no_mangle)]
pub extern "C" fn nsl_safetensors_load(path_ptr: i64, path_len: i64, device: i64) -> i64 {
    let path = unsafe {
        let slice = std::slice::from_raw_parts(path_ptr as *const u8, path_len as usize);
        std::str::from_utf8(slice).unwrap_or_else(|_| {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_load: path is not valid UTF-8");
            std::process::abort();
        })
    };

    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_load: cannot read '{}': {}", path, e);
            std::process::abort();
        }
    };

    let tensors = match safetensors::SafeTensors::deserialize(&bytes) {
        Ok(t) => t,
        Err(e) => {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_load: parse error in '{}': {}", path, e);
            std::process::abort();
        }
    };

    let dict = nsl_dict_new();

    // `tensors()` walks a hash map, whose order differs on every run, and a
    // program sees it: the dict iterates in the order of its insertions.
    let mut named = tensors.tensors();
    named.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    for (name, view) in named {
        let shape_usize: Vec<usize> = view.shape().to_vec();
        let ndim = shape_usize.len() as i64;
        let len: i64 = if shape_usize.is_empty() {
            1
        } else {
            shape_usize.iter().map(|&d| d as i64).product()
        };

        // Refuse-loudly: never zero-fill an unsupported dtype (silently corrupt
        // model loads). Matches the abort convention of the other error paths
        // above. NOTE: no zero-pad fallback is needed for supported dtypes —
        // SafeTensors::deserialize validates buffer length against dtype/shape,
        // so `convert_to_f32` output length always matches `len` on success.
        let f32_data = match convert_to_f32(view.dtype(), view.data()) {
            Ok(d) => d,
            Err(e) => {
                crate::nsl_log!(ERROR, "nsl", 
                    "[nsl] safetensors_load: tensor '{}' in '{}': {}",
                    name, path, e
                );
                std::process::abort();
            }
        };

        let nsl_tensor = allocate_f32_tensor(&f32_data, &shape_usize, ndim, len, device as u8);

        // Box and leak into i64 pointer
        let tensor_ptr = Box::into_raw(Box::new(nsl_tensor)) as i64;

        // Insert into dict with a C-string key
        let key_ptr = alloc_c_string(&name) as i64;
        nsl_dict_set_str(dict, key_ptr, tensor_ptr);
    }

    dict
}

/// The elements of the row-major host tensor `t` as a file stores them.
fn file_bytes(t: &NslTensor) -> (safetensors::Dtype, Vec<u8>) {
    let len = t.len as usize;
    match t.dtype {
        DTYPE_F32 => {
            // SAFETY: a row-major f32 tensor holds `len` of them.
            let slice = unsafe { std::slice::from_raw_parts(t.data_f32(), len) };
            let bytes = slice.iter().flat_map(|v| v.to_le_bytes()).collect();
            (safetensors::Dtype::F32, bytes)
        }
        DTYPE_F64 => {
            // SAFETY: as above.
            let slice = unsafe { std::slice::from_raw_parts(t.data_f64(), len) };
            let bytes = slice.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
            (safetensors::Dtype::F32, bytes)
        }
        half @ (DTYPE_FP16 | DTYPE_BF16) => {
            // SAFETY: as above, two bytes an element.
            let slice = unsafe { std::slice::from_raw_parts(t.data as *const u16, len) };
            let bytes = slice.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dtype = if half == DTYPE_FP16 {
                safetensors::Dtype::F16
            } else {
                safetensors::Dtype::BF16
            };
            (dtype, bytes)
        }
        other => {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_save: unknown dtype {other}");
            std::process::abort();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// FFI: nsl_safetensors_save
// ─────────────────────────────────────────────────────────────────────────────

/// Save an NslDict of name → NslTensor to a .safetensors file.
/// f16 and bf16 tensors are written as they are, f32 and f64 ones as F32.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_safetensors_save(dict_ptr: i64, path_ptr: i64, path_len: i64) {
    use std::collections::HashMap;

    let path = unsafe {
        let slice = std::slice::from_raw_parts(path_ptr as *const u8, path_len as usize);
        std::str::from_utf8(slice).unwrap_or_else(|_| {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_save: path is not valid UTF-8");
            std::process::abort();
        })
    };

    // Collect key list from dict
    let keys_list_ptr = nsl_dict_keys(dict_ptr);
    let keys_list = NslList::from_ptr(keys_list_ptr);

    // Build the Vec<(name, TensorView)> that safetensors::serialize_to_file expects.
    // We collect data into owned Vecs first, then pass views.
    let mut owned: Vec<(String, safetensors::Dtype, Vec<u8>, Vec<usize>)> = Vec::new();

    for i in 0..keys_list.len as usize {
        let key_i64 = unsafe { *keys_list.data.add(i) };

        let name = unsafe {
            std::ffi::CStr::from_ptr(key_i64 as *const std::os::raw::c_char)
                .to_str()
                .unwrap_or("?")
                .to_owned()
        };

        // Get tensor pointer from dict
        let tensor_ptr = crate::dict::nsl_dict_get_str(dict_ptr, key_i64);
        let tensor = NslTensor::from_ptr(tensor_ptr);

        let shape: Vec<usize> = (0..tensor.ndim as usize)
            .map(|d| unsafe { *tensor.shape.add(d) as usize })
            .collect();

        // The file holds row-major data, which a transposed, stepped or
        // expanded view's buffer is not.
        let (dtype, bytes) = crate::tensor::with_host_row_major([tensor_ptr], |[rows]| {
            file_bytes(NslTensor::from_ptr_ref(rows))
        });

        owned.push((name, dtype, bytes, shape));
    }

    // Build the metadata HashMap<String, TensorView> for safetensors
    // safetensors::serialize_to_file takes Iterator<Item = (&str, &TensorView)>
    // We use the low-level serialize + write approach instead.
    let data: HashMap<String, safetensors::tensor::TensorView<'_>> = owned
        .iter()
        .map(|(name, dtype, bytes, shape)| {
            let view = safetensors::tensor::TensorView::new(
                *dtype,
                shape.clone(),
                bytes.as_slice(),
            )
            .unwrap_or_else(|e| {
                crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_save: TensorView error for '{}': {}", name, e);
                std::process::abort();
            });
            (name.clone(), view)
        })
        .collect();

    // Serialize to bytes and write file manually for better error messages
    let serialized = match safetensors::tensor::serialize(data, None) {
        Ok(b) => b,
        Err(e) => {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_save: serialize error: {}", e);
            std::process::abort();
        }
    };

    if let Err(e) = std::fs::write(path, &serialized) {
        crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_save: write error for '{}': {}", path, e);
        std::process::abort();
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::Write;

    // Helper: write a minimal safetensors file to a temp path and return the path
    fn write_temp_safetensors(
        name: &str,
        shape: &[usize],
        data_f32: &[f32],
    ) -> tempfile::TempPath {
        let bytes: Vec<u8> = data_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = safetensors::tensor::TensorView::new(
            safetensors::Dtype::F32,
            shape.to_vec(),
            &bytes,
        )
        .unwrap();
        let mut map = HashMap::new();
        map.insert(name.to_string(), view);
        let serialized = safetensors::tensor::serialize(map, None).unwrap();

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&serialized).unwrap();
        tmp.into_temp_path()
    }

    fn write_temp_safetensors_f16(
        name: &str,
        shape: &[usize],
        data_f16: &[half::f16],
    ) -> tempfile::TempPath {
        let bytes: Vec<u8> = data_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = safetensors::tensor::TensorView::new(
            safetensors::Dtype::F16,
            shape.to_vec(),
            &bytes,
        )
        .unwrap();
        let mut map = HashMap::new();
        map.insert(name.to_string(), view);
        let serialized = safetensors::tensor::serialize(map, None).unwrap();

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&serialized).unwrap();
        tmp.into_temp_path()
    }

    // ── test 1 ──────────────────────────────────────────────────────────────
    #[test]
    fn test_load_safetensors_single_tensor() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let path = write_temp_safetensors("weight", &[2, 2], &data);
        let path_str = path.to_str().unwrap();

        let dict = nsl_safetensors_load(
            path_str.as_ptr() as i64,
            path_str.len() as i64,
            0, // CPU
        );

        let count = crate::dict::nsl_dict_len(dict);
        assert_eq!(count, 1, "expected 1 entry in dict");

        // Retrieve the tensor by name
        let key = alloc_c_string("weight");
        let tensor_ptr = crate::dict::nsl_dict_get_str(dict, key as i64);
        let tensor = NslTensor::from_ptr(tensor_ptr);

        assert_eq!(tensor.dtype, 1, "dtype should be f32 (1)");
        assert_eq!(tensor.ndim, 2);
        assert_eq!(tensor.len, 4);
        unsafe {
            assert_eq!(*tensor.data_f32().add(0), 1.0f32);
            assert_eq!(*tensor.data_f32().add(3), 4.0f32);
        }
    }

    // ── test 2 ──────────────────────────────────────────────────────────────
    #[test]
    fn test_load_safetensors_f16_conversion() {
        let data_f16: Vec<half::f16> = vec![
            half::f16::from_f32(1.5),
            half::f16::from_f32(2.5),
            half::f16::from_f32(3.5),
        ];
        let path = write_temp_safetensors_f16("bias", &[3], &data_f16);
        let path_str = path.to_str().unwrap();

        let dict = nsl_safetensors_load(
            path_str.as_ptr() as i64,
            path_str.len() as i64,
            0,
        );

        let key = alloc_c_string("bias");
        let tensor_ptr = crate::dict::nsl_dict_get_str(dict, key as i64);
        let tensor = NslTensor::from_ptr(tensor_ptr);

        assert_eq!(tensor.dtype, 1, "dtype should be f32 (1)");
        assert_eq!(tensor.len, 3);

        let v0 = unsafe { *tensor.data_f32().add(0) };
        let v2 = unsafe { *tensor.data_f32().add(2) };
        assert!((v0 - 1.5f32).abs() < 0.01, "v0={v0}");
        assert!((v2 - 3.5f32).abs() < 0.01, "v2={v2}");
    }

    // ── test 3 ──────────────────────────────────────────────────────────────
    #[test]
    fn test_safetensors_round_trip() {
        // Create a dict with two tensors, save, reload, verify count matches.
        let data_a = vec![1.0f32, 2.0, 3.0];
        let data_b = vec![4.0f32, 5.0, 6.0, 7.0, 8.0, 9.0];

        let path_a = write_temp_safetensors("a", &[3], &data_a);
        let path_b = write_temp_safetensors("b", &[2, 3], &data_b);

        // Load both into a single dict by loading separately and combining
        let path_a_str = path_a.to_str().unwrap();
        let path_b_str = path_b.to_str().unwrap();

        let dict_a = nsl_safetensors_load(
            path_a_str.as_ptr() as i64,
            path_a_str.len() as i64,
            0,
        );
        let dict_b = nsl_safetensors_load(
            path_b_str.as_ptr() as i64,
            path_b_str.len() as i64,
            0,
        );

        // Build a combined safetensors file with both tensors for round-trip
        let key_a_ptr = alloc_c_string("a");
        let key_b_ptr = alloc_c_string("b");
        let tensor_a_ptr = crate::dict::nsl_dict_get_str(dict_a, key_a_ptr as i64);
        let tensor_b_ptr = crate::dict::nsl_dict_get_str(dict_b, key_b_ptr as i64);

        // Create combined dict
        let combined = nsl_dict_new();
        nsl_dict_set_str(combined, key_a_ptr as i64, tensor_a_ptr);
        nsl_dict_set_str(combined, key_b_ptr as i64, tensor_b_ptr);

        assert_eq!(crate::dict::nsl_dict_len(combined), 2);

        // Save to temp file
        let out_tmp = tempfile::NamedTempFile::new().unwrap();
        let out_path = out_tmp.path().to_str().unwrap().to_owned();
        nsl_safetensors_save(
            combined,
            out_path.as_ptr() as i64,
            out_path.len() as i64,
        );

        // Reload and verify count
        let reloaded = nsl_safetensors_load(
            out_path.as_ptr() as i64,
            out_path.len() as i64,
            0,
        );
        let reloaded_count = crate::dict::nsl_dict_len(reloaded);
        assert_eq!(reloaded_count, 2, "round-trip should have 2 entries");

        // Verify values survived
        let key_a2 = alloc_c_string("a");
        let ta2 = NslTensor::from_ptr(crate::dict::nsl_dict_get_str(reloaded, key_a2 as i64));
        assert_eq!(ta2.len, 3);
        let v = unsafe { *ta2.data_f32().add(0) };
        assert!((v - 1.0f32).abs() < 1e-5, "a[0] should be 1.0, got {v}");
    }

    // ── test 4 ──────────────────────────────────────────────────────────────
    // Refuse-loudly: unsupported dtypes must return Err naming the dtype and
    // the supported list — never silently produce zeros. The FFI wrapper's
    // abort path is intentionally not exercised in-process (same as the file's
    // other abort paths); the Result-returning helper carries the contract.
    #[test]
    fn test_convert_to_f32_unsupported_dtype_errors() {
        let err = convert_to_f32(safetensors::Dtype::U8, &[1u8, 2, 3]).unwrap_err();
        assert!(err.contains("U8"), "error must name the dtype: {err}");
        for supported in ["F32", "F64", "F16", "BF16", "I32", "I64"] {
            assert!(
                err.contains(supported),
                "error must list supported dtype {supported}: {err}"
            );
        }

        let err_bool = convert_to_f32(safetensors::Dtype::BOOL, &[0u8, 1]).unwrap_err();
        assert!(err_bool.contains("BOOL"), "error must name the dtype: {err_bool}");
    }

    // ── test 5 ──────────────────────────────────────────────────────────────
    #[test]
    fn test_convert_to_f32_supported_dtypes_ok() {
        let f32_out = convert_to_f32(safetensors::Dtype::F32, &1.5f32.to_le_bytes()).unwrap();
        assert_eq!(f32_out, vec![1.5f32]);

        let i32_out = convert_to_f32(safetensors::Dtype::I32, &(-3i32).to_le_bytes()).unwrap();
        assert_eq!(i32_out, vec![-3.0f32]);

        let i64_out = convert_to_f32(safetensors::Dtype::I64, &7i64.to_le_bytes()).unwrap();
        assert_eq!(i64_out, vec![7.0f32]);
    }

    // ── test 6 ──────────────────────────────────────────────────────────────
    #[test]
    fn an_integer_is_converted_only_when_f32_holds_it() {
        for v in [0, 1 << 24, -(1 << 24), 1 << 25, (1 << 24) + 2, i64::MIN] {
            assert_eq!(int_to_f32(v).map(|f| f as i128), Ok(i128::from(v)), "{v}");
        }
        for v in [(1 << 24) + 1, -(1 << 24) - 1, (1 << 53) + 1, i64::MAX] {
            let err = int_to_f32(v).unwrap_err();
            assert!(err.contains(&v.to_string()), "error must name the value: {err}");
        }
        let two: Vec<u8> = [3i64, 16_777_217].iter().flat_map(|v| v.to_le_bytes()).collect();
        let err = convert_to_f32(safetensors::Dtype::I64, &two).unwrap_err();
        assert!(err.contains("16777217"), "{err}");
        let err = convert_to_f32(safetensors::Dtype::I32, &16_777_217i32.to_le_bytes()).unwrap_err();
        assert!(err.contains("16777217"), "{err}");
    }
}
