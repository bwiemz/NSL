// M18b + Quantization Overhaul: Safetensors read/write FFI
//
// Supports F32, F64, F16, BF16, F8_E4M3, F8_E5M2, F4 (E2M1), I8, U8, I32, I64
// as well as quantized model persistence (`nsl_save_quantized_safetensors` /
// `nsl_load_quantized_safetensors` using `*.qweight`, `*.scales`, `*.zeros`,
// optional `*.awq_scales`, and `__metadata__["nsl_quant_schema"]`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;

use crate::dict::{nsl_dict_get_str, nsl_dict_keys, nsl_dict_new, nsl_dict_set_str};
use crate::list::NslList;
use crate::memory::checked_alloc;
use crate::quantize::{
    DTYPE_AWQ4 as QDTYPE_AWQ4, DTYPE_FP8_E4M3 as QDTYPE_FP8_E4M3, DTYPE_INT4 as QDTYPE_INT4,
    DTYPE_INT8 as QDTYPE_INT8, QuantizedTensor, e2m1_to_f32, e4m3_to_f32, e5m2_to_f32,
    from_raw_parts_cpu, is_qtensor, nsl_qtensor_release, nsl_qtensor_to_device,
};
use crate::tensor::{
    DTYPE_BF16, DTYPE_F32, DTYPE_F64, DTYPE_FP16, DTYPE_FP8E4M3, DTYPE_FP8E5M2, DTYPE_I32,
    DTYPE_INT8, NslTensor, nsl_tensor_free, nsl_tensor_to_device,
};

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

// ─────────────────────────────────────────────────────────────────────────────
// Helper: convert safetensors dtype bytes → Vec<f32>
// ─────────────────────────────────────────────────────────────────────────────
/// Refuse-loudly: an unsupported dtype returns `Err` naming the dtype and the
/// supported list instead of silently producing zeros (which corrupted loads).
pub(crate) fn convert_to_f32(dtype: safetensors::Dtype, data: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        safetensors::Dtype::F32 => {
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
                out.push(f64::from_le_bytes(bytes) as f32);
            }
            Ok(out)
        }
        safetensors::Dtype::F16 => {
            let count = data.len() / 2;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let bytes: [u8; 2] = data[i * 2..(i + 1) * 2].try_into().unwrap();
                out.push(f32::from(half::f16::from_le_bytes(bytes)));
            }
            Ok(out)
        }
        safetensors::Dtype::BF16 => {
            let count = data.len() / 2;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let bytes: [u8; 2] = data[i * 2..(i + 1) * 2].try_into().unwrap();
                out.push(f32::from(half::bf16::from_le_bytes(bytes)));
            }
            Ok(out)
        }
        safetensors::Dtype::F8_E4M3 => Ok(data.iter().map(|&b| e4m3_to_f32(b)).collect()),
        safetensors::Dtype::F8_E5M2 => Ok(data.iter().map(|&b| e5m2_to_f32(b)).collect()),
        safetensors::Dtype::F4 => {
            // Packed OCP FP4 E2M1: 2 nibbles/byte, low nibble first.
            let mut out = Vec::with_capacity(data.len() * 2);
            for &byte in data {
                out.push(e2m1_to_f32(byte & 0x0F));
                out.push(e2m1_to_f32((byte >> 4) & 0x0F));
            }
            Ok(out)
        }
        safetensors::Dtype::I8 => Ok(data.iter().map(|&b| (b as i8) as f32).collect()),
        safetensors::Dtype::U8 => Ok(data.iter().map(|&b| b as f32).collect()),
        safetensors::Dtype::I32 => {
            let count = data.len() / 4;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let bytes: [u8; 4] = data[i * 4..(i + 1) * 4].try_into().unwrap();
                out.push(i32::from_le_bytes(bytes) as f32);
            }
            Ok(out)
        }
        safetensors::Dtype::I64 => {
            let count = data.len() / 8;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let bytes: [u8; 8] = data[i * 8..(i + 1) * 8].try_into().unwrap();
                out.push(i64::from_le_bytes(bytes) as f32);
            }
            Ok(out)
        }
        other => Err(format!(
            "unsupported dtype {:?}; supported dtypes: F32, F64, F16, BF16, F8_E4M3, F8_E5M2, F4, I8, U8, I32, I64",
            other
        )),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: build an NslTensor from raw bytes and NSL dtype tag
// ─────────────────────────────────────────────────────────────────────────────
fn allocate_typed_tensor(
    raw_bytes: &[u8],
    shape: &[usize],
    ndim: i64,
    len: i64,
    device: u8,
    dtype: u16,
) -> NslTensor {
    let shape_ptr = checked_alloc((ndim as usize).max(1) * std::mem::size_of::<i64>()) as *mut i64;
    for (i, &d) in shape.iter().enumerate() {
        unsafe { *shape_ptr.add(i) = d as i64 };
    }
    let strides_ptr = NslTensor::compute_strides(shape_ptr, ndim);
    let data_size = raw_bytes.len();

    let data_ptr: *mut c_void = if device == 0 {
        let raw = checked_alloc(data_size.max(1));
        if data_size > 0 {
            unsafe { std::ptr::copy_nonoverlapping(raw_bytes.as_ptr(), raw, data_size) };
        }
        raw as *mut c_void
    } else {
        #[cfg(feature = "cuda")]
        {
            let raw = crate::cuda::inner::alloc_managed(data_size.max(1));
            if data_size > 0 {
                crate::cuda::inner::memcpy_htod(raw, raw_bytes.as_ptr() as *const c_void, data_size);
            }
            raw
        }
        #[cfg(not(feature = "cuda"))]
        {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_load: device>0 requires CUDA feature");
            std::process::abort();
        }
    };

    NslTensor::new(data_ptr, shape_ptr, strides_ptr, ndim, len, device, dtype, 1, 0)
}

pub(crate) fn allocate_f32_tensor(
    f32_data: &[f32],
    shape: &[usize],
    ndim: i64,
    len: i64,
    device: u8,
) -> NslTensor {
    let byte_slice = unsafe {
        std::slice::from_raw_parts(
            f32_data.as_ptr() as *const u8,
            std::mem::size_of_val(f32_data),
        )
    };
    allocate_typed_tensor(byte_slice, shape, ndim, len, device, DTYPE_F32)
}

/// Extract host bytes, safetensors dtype, and shape from a live `NslTensor`.
fn tensor_to_safetensors_bytes(tensor_ptr: i64) -> (safetensors::Dtype, Vec<u8>, Vec<usize>) {
    let t_orig = NslTensor::from_ptr_ref(tensor_ptr);
    let (host_ptr, owned_host) = if t_orig.device != 0 {
        (nsl_tensor_to_device(tensor_ptr, 0), true)
    } else {
        (crate::tensor::shape_ops::nsl_tensor_contiguous(tensor_ptr), true)
    };
    let t = NslTensor::from_ptr_ref(host_ptr);
    let len = t.len as usize;
    let shape: Vec<usize> = (0..t.ndim as usize)
        .map(|d| unsafe { *t.shape.add(d) as usize })
        .collect();

    let (st_dtype, bytes) = match t.dtype {
        DTYPE_F32 => {
            let s = unsafe { std::slice::from_raw_parts(t.data as *const f32, len) };
            (safetensors::Dtype::F32, s.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        DTYPE_F64 => {
            let s = unsafe { std::slice::from_raw_parts(t.data as *const f64, len) };
            (safetensors::Dtype::F64, s.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        DTYPE_FP16 => {
            let s = unsafe { std::slice::from_raw_parts(t.data as *const u16, len) };
            (safetensors::Dtype::F16, s.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        DTYPE_BF16 => {
            let s = unsafe { std::slice::from_raw_parts(t.data as *const u16, len) };
            (safetensors::Dtype::BF16, s.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        DTYPE_INT8 => {
            let s = unsafe { std::slice::from_raw_parts(t.data as *const u8, len) };
            (safetensors::Dtype::I8, s.to_vec())
        }
        DTYPE_FP8E4M3 => {
            let s = unsafe { std::slice::from_raw_parts(t.data as *const u8, len) };
            (safetensors::Dtype::F8_E4M3, s.to_vec())
        }
        DTYPE_FP8E5M2 => {
            let s = unsafe { std::slice::from_raw_parts(t.data as *const u8, len) };
            (safetensors::Dtype::F8_E5M2, s.to_vec())
        }
        DTYPE_I32 => {
            let s = unsafe { std::slice::from_raw_parts(t.data as *const i32, len) };
            (safetensors::Dtype::I32, s.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        other => {
            if owned_host {
                nsl_tensor_free(host_ptr);
            }
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_save: unsupported dtype {other}");
            std::process::abort();
        }
    };

    if owned_host {
        nsl_tensor_free(host_ptr);
    }
    (st_dtype, bytes, shape)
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

    for (name, view) in tensors.tensors() {
        let shape_usize: Vec<usize> = view.shape().to_vec();
        let ndim = shape_usize.len() as i64;
        let len: i64 = if shape_usize.is_empty() {
            1
        } else {
            shape_usize.iter().map(|&d| d as i64).product()
        };

        let mut f32_data = match convert_to_f32(view.dtype(), view.data()) {
            Ok(d) => d,
            Err(e) => {
                crate::nsl_log!(
                    ERROR,
                    "nsl",
                    "[nsl] safetensors_load: tensor '{}' in '{}': {}",
                    name,
                    path,
                    e
                );
                std::process::abort();
            }
        };
        // F4 unpacks 2 elements/byte; trim padding nibble if total elements is odd.
        if view.dtype() == safetensors::Dtype::F4 && f32_data.len() > len as usize {
            f32_data.truncate(len as usize);
        }

        let nsl_tensor = allocate_f32_tensor(&f32_data, &shape_usize, ndim, len, device as u8);
        let tensor_ptr = Box::into_raw(Box::new(nsl_tensor)) as i64;
        let key_ptr = alloc_c_string(&name) as i64;
        nsl_dict_set_str(dict, key_ptr, tensor_ptr);
    }

    dict
}

// ─────────────────────────────────────────────────────────────────────────────
// FFI: nsl_safetensors_save
// ─────────────────────────────────────────────────────────────────────────────

/// Save an NslDict of name → NslTensor to a .safetensors file.
/// Preserves native F32, F64, F16, BF16, F8_E4M3, F8_E5M2, I8, I32 dtypes.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_safetensors_save(dict_ptr: i64, path_ptr: i64, path_len: i64) {
    let path = unsafe {
        let slice = std::slice::from_raw_parts(path_ptr as *const u8, path_len as usize);
        std::str::from_utf8(slice).unwrap_or_else(|_| {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_save: path is not valid UTF-8");
            std::process::abort();
        })
    };
    save_dict_safetensors_impl(dict_ptr, path);
}

// ─────────────────────────────────────────────────────────────────────────────
// Quantized Safetensors Metadata Schema (`nsl_quant_v1`)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(serde::Serialize, serde::Deserialize)]
struct QuantEntryMeta {
    dtype: i64,
    granularity: i64,
    gran_axis: i64,
    group_size: i64,
    shape: Vec<i64>,
    has_zeros: bool,
    has_awq_scales: bool,
}

fn save_dict_safetensors_impl(dict_ptr: i64, path: &str) {
    let keys_list_ptr = nsl_dict_keys(dict_ptr);
    let keys_list = NslList::from_ptr(keys_list_ptr);

    let mut owned: Vec<(String, safetensors::Dtype, Vec<u8>, Vec<usize>)> = Vec::new();
    let mut quant_schema: BTreeMap<String, QuantEntryMeta> = BTreeMap::new();

    for i in 0..keys_list.len as usize {
        let key_i64 = unsafe { *keys_list.data.add(i) };
        let name = unsafe {
            std::ffi::CStr::from_ptr(key_i64 as *const std::os::raw::c_char)
                .to_str()
                .unwrap_or("?")
                .to_owned()
        };
        let handle_ptr = nsl_dict_get_str(dict_ptr, key_i64);

        if is_qtensor(handle_ptr) {
            let qt_orig = QuantizedTensor::from_ptr_ref(handle_ptr);
            let (host_qt, owned_host) = if qt_orig.device != 0 {
                (nsl_qtensor_to_device(handle_ptr, 0), true)
            } else {
                (handle_ptr, false)
            };
            let qt = QuantizedTensor::from_ptr_ref(host_qt);
            let shape = qt.shape_slice().to_vec();
            let qbytes = unsafe { std::slice::from_raw_parts(qt.data, qt.data_bytes) }.to_vec();
            let scales = unsafe { std::slice::from_raw_parts(qt.scale, qt.num_scales) };
            let scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
            let has_zeros = qt.dtype != QDTYPE_FP8_E4M3;
            let zeros_bytes = if has_zeros {
                unsafe { std::slice::from_raw_parts(qt.zero_point, qt.num_scales) }.to_vec()
            } else {
                Vec::new()
            };
            let has_awq = !qt.channel_scales.is_null() && qt.channel_scales_len > 0;
            let awq_bytes: Vec<u8> = if has_awq {
                unsafe { std::slice::from_raw_parts(qt.channel_scales, qt.channel_scales_len) }
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect()
            } else {
                Vec::new()
            };

            let (qw_dtype, qw_shape) = match qt.dtype {
                QDTYPE_FP8_E4M3 => (
                    safetensors::Dtype::F8_E4M3,
                    shape.iter().map(|&d| d as usize).collect(),
                ),
                QDTYPE_INT8 => (
                    safetensors::Dtype::U8,
                    shape.iter().map(|&d| d as usize).collect(),
                ),
                QDTYPE_INT4 | QDTYPE_AWQ4 => (safetensors::Dtype::U8, vec![qt.data_bytes]),
                _ => (safetensors::Dtype::U8, vec![qt.data_bytes]),
            };

            owned.push((format!("{name}.qweight"), qw_dtype, qbytes, qw_shape));
            owned.push((
                format!("{name}.scales"),
                safetensors::Dtype::F32,
                scale_bytes,
                vec![qt.num_scales],
            ));
            if has_zeros {
                owned.push((
                    format!("{name}.zeros"),
                    safetensors::Dtype::U8,
                    zeros_bytes,
                    vec![qt.num_scales],
                ));
            }
            if has_awq {
                owned.push((
                    format!("{name}.awq_scales"),
                    safetensors::Dtype::F32,
                    awq_bytes,
                    vec![qt.channel_scales_len],
                ));
            }
            quant_schema.insert(
                name,
                QuantEntryMeta {
                    dtype: qt.dtype,
                    granularity: qt.granularity,
                    gran_axis: qt.gran_axis,
                    group_size: qt.group_size,
                    shape,
                    has_zeros,
                    has_awq_scales: has_awq,
                },
            );

            if owned_host {
                nsl_qtensor_release(host_qt);
            }
        } else {
            let (st_dtype, bytes, shape) = tensor_to_safetensors_bytes(handle_ptr);
            owned.push((name, st_dtype, bytes, shape));
        }
    }

    let data: HashMap<String, safetensors::tensor::TensorView<'_>> = owned
        .iter()
        .map(|(name, dt, bytes, shape)| {
            let view = safetensors::tensor::TensorView::new(*dt, shape.clone(), bytes.as_slice())
                .unwrap_or_else(|e| {
                    crate::nsl_log!(
                        ERROR,
                        "nsl",
                        "[nsl] safetensors_save: TensorView error for '{}': {}",
                        name,
                        e
                    );
                    std::process::abort();
                });
            (name.clone(), view)
        })
        .collect();

    let metadata: Option<HashMap<String, String>> = if quant_schema.is_empty() {
        None
    } else {
        let mut m = HashMap::new();
        m.insert("format".to_string(), "nsl_quant_v1".to_string());
        let json = serde_json::to_string(&quant_schema).unwrap_or_else(|e| {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_save: quant schema json error: {e}");
            std::process::abort();
        });
        m.insert("nsl_quant_schema".to_string(), json);
        Some(m)
    };

    let serialized = match safetensors::tensor::serialize(data, metadata) {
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

/// Save a dict of `NslTensor` and/or `QuantizedTensor` entries to a `.safetensors`
/// file (`path_ptr` is a NUL-terminated C string).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_save_quantized_safetensors(dict_ptr: i64, path_ptr: i64) {
    let path = unsafe {
        std::ffi::CStr::from_ptr(path_ptr as *const std::os::raw::c_char)
            .to_str()
            .unwrap_or_else(|_| {
                crate::nsl_log!(
                    ERROR,
                    "nsl",
                    "[nsl] nsl_save_quantized_safetensors: path is not valid UTF-8"
                );
                std::process::abort();
            })
    };
    save_dict_safetensors_impl(dict_ptr, path);
}

/// Load a `.safetensors` file (including `nsl_quant_v1` packed `QuantizedTensor`
/// weights and native FP8/INT8/BF16/FP16/F32/F64 tensors) onto `device`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_load_quantized_safetensors(path_ptr: i64, device: i64) -> i64 {
    let path = unsafe {
        std::ffi::CStr::from_ptr(path_ptr as *const std::os::raw::c_char)
            .to_str()
            .unwrap_or_else(|_| {
                crate::nsl_log!(
                    ERROR,
                    "nsl",
                    "[nsl] nsl_load_quantized_safetensors: path is not valid UTF-8"
                );
                std::process::abort();
            })
    };

    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            crate::nsl_log!(
                ERROR,
                "nsl",
                "[nsl] nsl_load_quantized_safetensors: cannot read '{}': {}",
                path,
                e
            );
            std::process::abort();
        }
    };

    let (_, header_meta) = match safetensors::SafeTensors::read_metadata(&bytes) {
        Ok(m) => m,
        Err(e) => {
            crate::nsl_log!(
                ERROR,
                "nsl",
                "[nsl] nsl_load_quantized_safetensors: header error in '{}': {}",
                path,
                e
            );
            std::process::abort();
        }
    };
    let tensors = match safetensors::SafeTensors::deserialize(&bytes) {
        Ok(t) => t,
        Err(e) => {
            crate::nsl_log!(
                ERROR,
                "nsl",
                "[nsl] nsl_load_quantized_safetensors: parse error in '{}': {}",
                path,
                e
            );
            std::process::abort();
        }
    };

    let dict = nsl_dict_new();
    let mut consumed: HashSet<String> = HashSet::new();

    if let Some(meta_map) = header_meta.metadata()
        && let Some(schema_json) = meta_map.get("nsl_quant_schema")
    {
        let schema: BTreeMap<String, QuantEntryMeta> = serde_json::from_str(schema_json)
            .unwrap_or_else(|e| {
                crate::nsl_log!(
                    ERROR,
                    "nsl",
                    "[nsl] nsl_load_quantized_safetensors: invalid nsl_quant_schema: {}",
                    e
                );
                std::process::abort();
            });

        for (name, entry) in schema {
            let qw_key = format!("{name}.qweight");
            let sc_key = format!("{name}.scales");
            let zp_key = format!("{name}.zeros");
            let awq_key = format!("{name}.awq_scales");

            let qw_view = tensors.tensor(&qw_key).unwrap_or_else(|e| {
                crate::nsl_log!(ERROR, "nsl", "[nsl] missing '{qw_key}' in '{path}': {e}");
                std::process::abort();
            });
            let sc_view = tensors.tensor(&sc_key).unwrap_or_else(|e| {
                crate::nsl_log!(ERROR, "nsl", "[nsl] missing '{sc_key}' in '{path}': {e}");
                std::process::abort();
            });
            let scales: Vec<f32> = sc_view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let zeros: Vec<u8> = if entry.has_zeros {
                let zp_view = tensors.tensor(&zp_key).unwrap_or_else(|e| {
                    crate::nsl_log!(ERROR, "nsl", "[nsl] missing '{zp_key}' in '{path}': {e}");
                    std::process::abort();
                });
                consumed.insert(zp_key);
                zp_view.data().to_vec()
            } else {
                Vec::new()
            };
            let awq_scales: Option<Vec<f32>> = if entry.has_awq_scales {
                let awq_view = tensors.tensor(&awq_key).unwrap_or_else(|e| {
                    crate::nsl_log!(ERROR, "nsl", "[nsl] missing '{awq_key}' in '{path}': {e}");
                    std::process::abort();
                });
                consumed.insert(awq_key);
                Some(
                    awq_view
                        .data()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect(),
                )
            } else {
                None
            };
            consumed.insert(qw_key);
            consumed.insert(sc_key);

            let qt_cpu = from_raw_parts_cpu(
                &entry.shape,
                entry.dtype,
                entry.granularity,
                entry.gran_axis,
                entry.group_size,
                qw_view.data(),
                &scales,
                &zeros,
                awq_scales.as_deref(),
            )
            .unwrap_or_else(|e| {
                crate::nsl_log!(
                    ERROR,
                    "nsl",
                    "[nsl] nsl_load_quantized_safetensors: '{name}' corrupt: {e}"
                );
                std::process::abort();
            });

            let qt_final = if device != 0 {
                let dev_qt = nsl_qtensor_to_device(qt_cpu, device);
                nsl_qtensor_release(qt_cpu);
                dev_qt
            } else {
                qt_cpu
            };
            let key_ptr = alloc_c_string(&name) as i64;
            nsl_dict_set_str(dict, key_ptr, qt_final);
        }
    }

    // Load any non-quantized tensors preserving native NSL dtypes when directly representable.
    for (name, view) in tensors.tensors() {
        if consumed.contains(&name) {
            continue;
        }
        let shape_usize: Vec<usize> = view.shape().to_vec();
        let ndim = shape_usize.len() as i64;
        let len: i64 = if shape_usize.is_empty() {
            1
        } else {
            shape_usize.iter().map(|&d| d as i64).product()
        };

        let native_dtype = match view.dtype() {
            safetensors::Dtype::F64 => Some(DTYPE_F64),
            safetensors::Dtype::F32 => Some(DTYPE_F32),
            safetensors::Dtype::F16 => Some(DTYPE_FP16),
            safetensors::Dtype::BF16 => Some(DTYPE_BF16),
            safetensors::Dtype::I8 => Some(DTYPE_INT8),
            safetensors::Dtype::F8_E4M3 => Some(DTYPE_FP8E4M3),
            safetensors::Dtype::F8_E5M2 => Some(DTYPE_FP8E5M2),
            safetensors::Dtype::I32 => Some(DTYPE_I32),
            _ => None,
        };

        let nsl_tensor = if let Some(dt) = native_dtype {
            allocate_typed_tensor(view.data(), &shape_usize, ndim, len, device as u8, dt)
        } else {
            let mut f32_data = convert_to_f32(view.dtype(), view.data()).unwrap_or_else(|e| {
                crate::nsl_log!(ERROR, "nsl", "[nsl] '{name}' in '{path}': {e}");
                std::process::abort();
            });
            if view.dtype() == safetensors::Dtype::F4 && f32_data.len() > len as usize {
                f32_data.truncate(len as usize);
            }
            allocate_f32_tensor(&f32_data, &shape_usize, ndim, len, device as u8)
        };

        let tensor_ptr = Box::into_raw(Box::new(nsl_tensor)) as i64;
        let key_ptr = alloc_c_string(&name) as i64;
        nsl_dict_set_str(dict, key_ptr, tensor_ptr);
    }

    dict
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::Write;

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

    #[test]
    fn test_load_safetensors_single_tensor() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let path = write_temp_safetensors("weight", &[2, 2], &data);
        let path_str = path.to_str().unwrap();

        let dict = nsl_safetensors_load(path_str.as_ptr() as i64, path_str.len() as i64, 0);
        let count = crate::dict::nsl_dict_len(dict);
        assert_eq!(count, 1, "expected 1 entry in dict");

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

    #[test]
    fn test_load_safetensors_f16_conversion() {
        let data_f16: Vec<half::f16> = vec![
            half::f16::from_f32(1.5),
            half::f16::from_f32(2.5),
            half::f16::from_f32(3.5),
        ];
        let path = write_temp_safetensors_f16("bias", &[3], &data_f16);
        let path_str = path.to_str().unwrap();

        let dict = nsl_safetensors_load(path_str.as_ptr() as i64, path_str.len() as i64, 0);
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

    #[test]
    fn test_safetensors_round_trip() {
        let data_a = vec![1.0f32, 2.0, 3.0];
        let data_b = vec![4.0f32, 5.0, 6.0, 7.0, 8.0, 9.0];

        let path_a = write_temp_safetensors("a", &[3], &data_a);
        let path_b = write_temp_safetensors("b", &[2, 3], &data_b);

        let path_a_str = path_a.to_str().unwrap();
        let path_b_str = path_b.to_str().unwrap();

        let dict_a = nsl_safetensors_load(path_a_str.as_ptr() as i64, path_a_str.len() as i64, 0);
        let dict_b = nsl_safetensors_load(path_b_str.as_ptr() as i64, path_b_str.len() as i64, 0);

        let key_a_ptr = alloc_c_string("a");
        let key_b_ptr = alloc_c_string("b");
        let tensor_a_ptr = crate::dict::nsl_dict_get_str(dict_a, key_a_ptr as i64);
        let tensor_b_ptr = crate::dict::nsl_dict_get_str(dict_b, key_b_ptr as i64);

        let combined = nsl_dict_new();
        nsl_dict_set_str(combined, key_a_ptr as i64, tensor_a_ptr);
        nsl_dict_set_str(combined, key_b_ptr as i64, tensor_b_ptr);

        assert_eq!(crate::dict::nsl_dict_len(combined), 2);

        let out_tmp = tempfile::NamedTempFile::new().unwrap();
        let out_path = out_tmp.path().to_str().unwrap().to_owned();
        nsl_safetensors_save(combined, out_path.as_ptr() as i64, out_path.len() as i64);

        let reloaded = nsl_safetensors_load(out_path.as_ptr() as i64, out_path.len() as i64, 0);
        assert_eq!(crate::dict::nsl_dict_len(reloaded), 2);

        let key_a2 = alloc_c_string("a");
        let ta2 = NslTensor::from_ptr(crate::dict::nsl_dict_get_str(reloaded, key_a2 as i64));
        assert_eq!(ta2.len, 3);
        let v = unsafe { *ta2.data_f32().add(0) };
        assert!((v - 1.0f32).abs() < 1e-5, "a[0] should be 1.0, got {v}");
    }

    #[test]
    fn test_convert_to_f32_unsupported_dtype_errors() {
        let err_i16 = convert_to_f32(safetensors::Dtype::I16, &[1u8, 0]).unwrap_err();
        assert!(err_i16.contains("I16"), "error must name the dtype: {err_i16}");
        for supported in [
            "F32", "F64", "F16", "BF16", "F8_E4M3", "F8_E5M2", "F4", "I8", "U8", "I32", "I64",
        ] {
            assert!(
                err_i16.contains(supported),
                "error must list supported dtype {supported}: {err_i16}"
            );
        }

        let err_bool = convert_to_f32(safetensors::Dtype::BOOL, &[0u8, 1]).unwrap_err();
        assert!(err_bool.contains("BOOL"), "error must name the dtype: {err_bool}");
    }

    #[test]
    fn test_convert_to_f32_supported_dtypes_ok() {
        assert_eq!(convert_to_f32(safetensors::Dtype::F32, &1.5f32.to_le_bytes()).unwrap(), vec![1.5]);
        assert_eq!(convert_to_f32(safetensors::Dtype::I32, &(-3i32).to_le_bytes()).unwrap(), vec![-3.0]);
        assert_eq!(convert_to_f32(safetensors::Dtype::I64, &7i64.to_le_bytes()).unwrap(), vec![7.0]);
        assert_eq!(convert_to_f32(safetensors::Dtype::I8, &[0xFEu8, 0x05u8]).unwrap(), vec![-2.0, 5.0]);
        assert_eq!(convert_to_f32(safetensors::Dtype::U8, &[0u8, 255u8]).unwrap(), vec![0.0, 255.0]);
        // FP8 E4M3: 0x38=1.0, 0xC4=-3.0
        assert_eq!(convert_to_f32(safetensors::Dtype::F8_E4M3, &[0x38, 0xC4]).unwrap(), vec![1.0, -3.0]);
        // FP8 E5M2: 0x3C=1.0, 0xC0=-2.0
        assert_eq!(convert_to_f32(safetensors::Dtype::F8_E5M2, &[0x3C, 0xC0]).unwrap(), vec![1.0, -2.0]);
        // FP4 E2M1: 0x2 | (0xE << 4) = 0xE2 -> [1.0, -4.0]
        assert_eq!(convert_to_f32(safetensors::Dtype::F4, &[0xE2]).unwrap(), vec![1.0, -4.0]);
    }

    #[test]
    fn test_quantized_safetensors_round_trip_all_formats() {
        use crate::quantize::{
            GRAN_PER_CHANNEL, GRAN_PER_GROUP, GRAN_PER_TENSOR, logical_values_f64,
            nsl_qtensor_calibrate_awq, nsl_qtensor_dequantize, nsl_qtensor_dtype,
            nsl_qtensor_quantize,
        };

        let make_f32 = |shape: &[i64], vals: &[f32]| -> i64 {
            let p = crate::cpu::create_tensor_with_shape_rs_dtype(shape, DTYPE_F32);
            let t = NslTensor::from_ptr(p);
            for (i, &v) in vals.iter().enumerate() {
                unsafe { *t.data_f32().add(i) = v };
            }
            p
        };

        let w_vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.15).collect();
        let x_vals: Vec<f32> = (0..32)
            .map(|i| if i % 4 == 0 { 25.0 } else { 0.5 } * ((i as f32) * 0.3).sin())
            .collect();
        let w = make_f32(&[4, 8], &w_vals);
        let x = make_f32(&[8, 4], &x_vals);

        let q_i8 = nsl_qtensor_quantize(w, QDTYPE_INT8, GRAN_PER_CHANNEL, 0, 0);
        let q_i4 = nsl_qtensor_quantize(w, QDTYPE_INT4, GRAN_PER_GROUP, 0, 2);
        let q_fp8 = nsl_qtensor_quantize(w, QDTYPE_FP8_E4M3, GRAN_PER_TENSOR, 0, 0);
        let q_awq = nsl_qtensor_calibrate_awq(w, x, QDTYPE_AWQ4, GRAN_PER_TENSOR, 0, 0, 8);
        let norm_f32 = make_f32(&[4], &[1.0, 2.0, 3.0, 4.0]);

        let dict = nsl_dict_new();
        for (name, ptr) in [
            ("w_i8", q_i8),
            ("w_i4", q_i4),
            ("w_fp8", q_fp8),
            ("w_awq", q_awq),
            ("norm", norm_f32),
        ] {
            nsl_dict_set_str(dict, alloc_c_string(name) as i64, ptr);
        }

        let tmp = tempfile::NamedTempFile::new().unwrap();
        let path_cstr = alloc_c_string(tmp.path().to_str().unwrap());
        nsl_save_quantized_safetensors(dict, path_cstr as i64);

        let loaded = nsl_load_quantized_safetensors(path_cstr as i64, 0);
        assert_eq!(crate::dict::nsl_dict_len(loaded), 5);

        for (name, orig_qt, want_dtype) in [
            ("w_i8", q_i8, QDTYPE_INT8),
            ("w_i4", q_i4, QDTYPE_INT4),
            ("w_fp8", q_fp8, QDTYPE_FP8_E4M3),
            ("w_awq", q_awq, QDTYPE_AWQ4),
        ] {
            let loaded_qt = nsl_dict_get_str(loaded, alloc_c_string(name) as i64);
            assert!(is_qtensor(loaded_qt), "{name} must reload as QuantizedTensor");
            assert_eq!(nsl_qtensor_dtype(loaded_qt), want_dtype);
            let d_orig = nsl_qtensor_dequantize(orig_qt);
            let d_load = nsl_qtensor_dequantize(loaded_qt);
            assert_eq!(
                logical_values_f64(d_orig),
                logical_values_f64(d_load),
                "{name}: bit-exact dequant mismatch after safetensors round-trip"
            );
            nsl_tensor_free(d_orig);
            nsl_tensor_free(d_load);
            nsl_qtensor_release(loaded_qt);
        }

        let loaded_norm = nsl_dict_get_str(loaded, alloc_c_string("norm") as i64);
        assert!(!is_qtensor(loaded_norm));
        assert_eq!(logical_values_f64(loaded_norm), vec![1.0, 2.0, 3.0, 4.0]);

        nsl_tensor_free(loaded_norm);
        nsl_tensor_free(norm_f32);
        nsl_qtensor_release(q_i8);
        nsl_qtensor_release(q_i4);
        nsl_qtensor_release(q_fp8);
        nsl_qtensor_release(q_awq);
        nsl_tensor_free(x);
        nsl_tensor_free(w);
    }
}
