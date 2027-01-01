// M18b + Quantization Overhaul: Safetensors read/write FFI
//
// Supports F32, F64, F16, BF16, F8_E4M3, F8_E5M2, F4 (E2M1), I8, U8, I32, I64
// as well as quantized model persistence (`nsl_save_quantized_safetensors` /
// `nsl_load_quantized_safetensors` using `*.qweight`, `*.scales`, `*.zeros`,
// optional `*.awq_scales`, and `__metadata__["nsl_quant_schema"]`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::io::{Read, Write};

use crate::dict::{nsl_dict_new, nsl_dict_peek_str, nsl_dict_set_str, own_keys};
use crate::memory::{checked_alloc, checked_alloc_zeroed, checked_free};
use crate::quantize::{
    DTYPE_AWQ4 as QDTYPE_AWQ4, DTYPE_FP8_E4M3 as QDTYPE_FP8_E4M3, DTYPE_INT4 as QDTYPE_INT4,
    DTYPE_INT8 as QDTYPE_INT8, QuantizedTensor, e2m1_to_f32, e4m3_to_f32, e5m2_to_f32,
    from_raw_parts_cpu, is_qtensor, nsl_qtensor_release, nsl_qtensor_to_device,
};
use safetensors::tensor::{Metadata, TensorInfo};

use crate::tensor::{
    DTYPE_BF16, DTYPE_F32, DTYPE_F64, DTYPE_FP16, DTYPE_FP8E4M3, DTYPE_FP8E5M2, DTYPE_I32,
    DTYPE_INT8, NslTensor,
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

    owning_tensor(data_ptr, shape, ndim, len, device, dtype)
}

/// The tensor over `data`, which it is to free.
fn owning_tensor(data: *mut c_void, shape: &[usize], ndim: i64, len: i64, device: u8, dtype: u16) -> NslTensor {
    let shape_ptr = checked_alloc((ndim as usize).max(1) * std::mem::size_of::<i64>()) as *mut i64;
    for (i, &d) in shape.iter().enumerate() {
        unsafe { *shape_ptr.add(i) = d as i64 };
    }
    let strides_ptr = NslTensor::compute_strides(shape_ptr, ndim);
    NslTensor::new(data, shape_ptr, strides_ptr, ndim, len, device, dtype, 1, 0)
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

/// The bytes of one entry of a file being written.
enum Payload {
    Bytes(Vec<u8>),
    /// A row-major host tensor this holds a reference to, whose own memory is
    /// written.
    Rows(i64),
}

impl Payload {
    fn bytes(&self) -> &[u8] {
        match self {
            Payload::Bytes(bytes) => bytes,
            Payload::Rows(rows) => memory_of(NslTensor::from_ptr_ref(*rows)),
        }
    }
}

impl Drop for Payload {
    fn drop(&mut self) {
        if let Payload::Rows(rows) = *self {
            crate::tensor::nsl_tensor_free(rows);
        }
    }
}

/// The memory of the row-major host tensor `t`.
fn memory_of(t: &NslTensor) -> &[u8] {
    match t.data_byte_size() {
        0 => &[],
        size => unsafe { std::slice::from_raw_parts(t.data as *const u8, size) },
    }
}

/// Whether `t`'s memory was allocated for it, or for the tensor it is a view of.
fn owns_its_memory(t: &NslTensor) -> bool {
    let mut owner = t;
    while owner.data_owner != 0 {
        owner = NslTensor::from_ptr_ref(owner.data_owner);
    }
    owner.owns_data != 0
}

/// The safetensors dtype, row-major bytes and shape of the tensor `tensor_ptr`.
fn tensor_to_safetensors_bytes(tensor_ptr: i64) -> (safetensors::Dtype, Payload, Vec<usize>) {
    // The file holds row-major data, which a transposed, stepped or expanded
    // view's buffer is not.
    let rows = crate::tensor::host_row_major(tensor_ptr);
    let t = NslTensor::from_ptr_ref(rows);
    let shape = (0..t.ndim as usize)
        .map(|d| unsafe { *t.shape.add(d) as usize })
        .collect();
    let dtype = file_dtype(t.dtype);
    // The file is little-endian. Memory a tensor borrows may be a map of the
    // very file being written, which is cut short as it is opened, so that is
    // copied first.
    if cfg!(target_endian = "little") && owns_its_memory(t) {
        return (dtype, Payload::Rows(rows), shape);
    }
    let bytes = if cfg!(target_endian = "little") {
        memory_of(t).to_vec()
    } else {
        memory_of(t).chunks_exact(t.element_size()).flat_map(|v| v.iter().rev().copied()).collect()
    };
    crate::tensor::nsl_tensor_free(rows);
    (dtype, Payload::Bytes(bytes), shape)
}

/// The dtype a file gives the elements of a tensor of `dtype`.
fn file_dtype(dtype: u16) -> safetensors::Dtype {
    match dtype {
        DTYPE_F32 => safetensors::Dtype::F32,
        DTYPE_F64 => safetensors::Dtype::F64,
        DTYPE_FP16 => safetensors::Dtype::F16,
        DTYPE_BF16 => safetensors::Dtype::BF16,
        DTYPE_INT8 => safetensors::Dtype::I8,
        DTYPE_FP8E4M3 => safetensors::Dtype::F8_E4M3,
        DTYPE_FP8E5M2 => safetensors::Dtype::F8_E5M2,
        DTYPE_I32 => safetensors::Dtype::I32,
        other => {
            crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_save: unsupported dtype {other}");
            std::process::abort();
        }
    }
}

/// The longest header the format's own library reads.
const MAX_HEADER_SIZE: usize = 100_000_000;

/// A file's entries, each under its name: dtype, bytes and shape.
type Entries = BTreeMap<String, (safetensors::Dtype, Payload, Vec<usize>)>;

/// Write `entries` as `safetensors::serialize` lays them out, by descending
/// dtype and then name, each straight from where it is held.
fn write_safetensors(path: &str, entries: Entries, metadata: Option<HashMap<String, String>>) -> Result<(), String> {
    let mut ordered: Vec<_> = entries.into_iter().collect();
    // Stable, and the names are already in order.
    ordered.sort_by_key(|(_, (dtype, ..))| std::cmp::Reverse(*dtype));

    let mut end = 0;
    let infos = ordered
        .iter()
        .map(|(name, (dtype, payload, shape))| {
            let begin = end;
            end += payload.bytes().len();
            let info = TensorInfo { dtype: *dtype, shape: shape.clone(), data_offsets: (begin, end) };
            (name.clone(), info)
        })
        .collect();
    let header = Metadata::new(metadata, infos).map_err(|e| format!("serialize error: {e}"))?;
    let mut header = serde_json::to_vec(&header).map_err(|e| format!("serialize error: {e}"))?;
    header.resize(header.len().next_multiple_of(8), b' ');
    if header.len() > MAX_HEADER_SIZE {
        return Err(format!("serialize error: {}", safetensors::SafeTensorError::HeaderTooLarge));
    }

    let write = || -> std::io::Result<()> {
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        for (_, (_, payload, _)) in &ordered {
            file.write_all(payload.bytes())?;
        }
        file.flush()
    };
    crate::mapped_files::detach(path);
    write().map_err(|e| format!("write error for '{path}': {e}"))
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: read a file one tensor at a time
// ─────────────────────────────────────────────────────────────────────────────

/// What the header of the file at `path` says, and the file from the first byte
/// of its data on, so that the data is never in memory beside the tensors made
/// of it.
fn open_safetensors(path: &str) -> Result<(Metadata, Box<dyn Read>), String> {
    use safetensors::SafeTensorError as Bad;
    let unreadable = |e: std::io::Error| format!("cannot read '{path}': {e}");
    let unparsable = |e: Bad| format!("parse error in '{path}': {e}");

    let mut file = std::fs::File::open(path).map_err(unreadable)?;
    let found = file.metadata().map_err(unreadable)?;
    let (mut source, size): (Box<dyn Read>, u64) = if found.is_file() && found.len() > 0 {
        (Box::new(file), found.len())
    } else {
        // A pipe has no length to check the header against until it is read,
        // and some files that look regular report none.
        let mut all = Vec::new();
        file.read_to_end(&mut all).map_err(unreadable)?;
        let size = all.len() as u64;
        (Box::new(std::io::Cursor::new(all)), size)
    };

    if size < 8 {
        return Err(unparsable(Bad::HeaderTooSmall));
    }
    let mut length = [0; 8];
    source.read_exact(&mut length).map_err(unreadable)?;
    let length = u64::from_le_bytes(length);
    if length > MAX_HEADER_SIZE as u64 {
        return Err(unparsable(Bad::HeaderTooLarge));
    }
    if length > size - 8 {
        return Err(unparsable(Bad::InvalidHeaderLength));
    }
    // The header as the library is given it: its length, then itself.
    let mut prefix = length.to_le_bytes().to_vec();
    prefix.resize(8 + length as usize, 0);
    source.read_exact(&mut prefix[8..]).map_err(unreadable)?;
    let header = std::str::from_utf8(&prefix[8..]).ok().and_then(|h| serde_json::from_str::<Metadata>(h).ok());
    let Some(header) = header else {
        let why = safetensors::SafeTensors::read_metadata(&prefix).err();
        return Err(unparsable(why.expect("a header that does not parse")));
    };
    // Checked before anything is allocated for what the header claims.
    if header.data_len() as u64 != size - 8 - length {
        return Err(unparsable(Bad::MetadataIncompleteBuffer));
    }
    Ok((header, source))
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

    load_dict(path, device).unwrap_or_else(|why| {
        crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_load: {why}");
        std::process::abort();
    })
}

/// The dict of name → tensor the file at `path` holds, or why there is none.
fn load_dict(path: &str, device: i64) -> Result<i64, String> {
    let (header, mut source) = open_safetensors(path)?;
    // The data is read in the order it is in, but of the tensors that cannot
    // be converted the first by name is the one to report.
    let mut refused: Option<(String, String)> = None;

    let mut loaded: Vec<(String, i64)> = Vec::new();
    let mut raw = Vec::new();
    // In the order of their data, which is the order it can be read in.
    for name in header.offset_keys() {
        let info = header.info(&name).expect("a name the header lists");
        let shape = &info.shape;
        let ndim = shape.len() as i64;
        let len: i64 = shape.iter().map(|&d| d as i64).product();
        let size = info.data_offsets.1 - info.data_offsets.0;
        let cut_off = |e: std::io::Error| format!("cannot read '{path}': {e}");
        // A file's f32 elements are a CPU tensor's own, as they stand.
        let as_stored = info.dtype == safetensors::Dtype::F32 && cfg!(target_endian = "little");

        let tensor = if as_stored && device == 0 {
            let data = checked_alloc_zeroed(size.max(1));
            let into = unsafe { std::slice::from_raw_parts_mut(data, size) };
            source.read_exact(into).map_err(cut_off)?;
            owning_tensor(data as *mut c_void, shape, ndim, len, 0, DTYPE_F32)
        } else {
            raw.resize(size, 0);
            source.read_exact(&mut raw).map_err(cut_off)?;
            if as_stored {
                allocate_typed_tensor(&raw, shape, ndim, len, device as u8, DTYPE_F32)
            } else {
                let mut values = match convert_to_f32(info.dtype, &raw) {
                    Ok(values) => values,
                    Err(why) => {
                        if refused.as_ref().is_none_or(|(first, _)| name < *first) {
                            refused = Some((name, why));
                        }
                        continue;
                    }
                };
                // F4 unpacks 2 elements/byte; trim padding nibble if total elements is odd.
                if info.dtype == safetensors::Dtype::F4 && values.len() > len as usize {
                    values.truncate(len as usize);
                }
                allocate_f32_tensor(&values, shape, ndim, len, device as u8)
            }
        };
        loaded.push((name, Box::into_raw(Box::new(tensor)) as i64));
    }

    if let Some((name, why)) = refused {
        for (_, tensor_ptr) in loaded {
            crate::tensor::nsl_tensor_free(tensor_ptr);
        }
        return Err(format!("tensor '{name}' in '{path}': {why}"));
    }

    // The dict iterates in the order of its insertions, and a program sees it.
    loaded.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let dict = nsl_dict_new();
    for (name, tensor_ptr) in loaded {
        let key = alloc_c_string(&name);
        nsl_dict_set_str(dict, key as i64, tensor_ptr);
        // The dict has its own copy.
        unsafe { checked_free(key, name.len() + 1) };
    }

    Ok(dict)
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
    save_dict_safetensors_impl(dict_ptr, path, "save_safetensors");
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

/// Stop where `value`, which `what` was given under `name`, is not a tensor.
/// The compiler refuses the types it knows; this is a value it did not know.
fn require_tensor(value: i64, what: &str, name: &str) {
    if crate::tensor::is_tensor_handle(value) {
        return;
    }
    let why = if value == 0 {
        "is `none` or zero, not a tensor"
    } else {
        "is not a tensor. The compiler did not know its type; annotate where it comes from"
    };
    crate::fatal::die(
        crate::fatal::Fatal::Unsupported,
        &format!("nsl: {what}: the value under `{name}` {why}"),
    );
}

fn save_dict_safetensors_impl(dict_ptr: i64, path: &str, what: &str) {
    if !crate::dict::is_dict(dict_ptr) {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "nsl: {what}: the first argument is not a dict of tensors. The compiler did not \
                 know its type; annotate where it comes from"
            ),
        );
    }
    let mut entries = Entries::new();
    let mut quant_schema: BTreeMap<String, QuantEntryMeta> = BTreeMap::new();

    for key_i64 in own_keys(dict_ptr) {
        let name = unsafe {
            std::ffi::CStr::from_ptr(key_i64 as *const std::os::raw::c_char)
                .to_str()
                .unwrap_or("?")
                .to_owned()
        };
        // Nothing of the value is kept, so the dict goes on releasing it.
        let handle_ptr = nsl_dict_peek_str(dict_ptr, key_i64);
        require_tensor(handle_ptr, what, &name);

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

            entries.insert(format!("{name}.qweight"), (qw_dtype, Payload::Bytes(qbytes), qw_shape));
            entries.insert(
                format!("{name}.scales"),
                (safetensors::Dtype::F32, Payload::Bytes(scale_bytes), vec![qt.num_scales]),
            );
            if has_zeros {
                entries.insert(
                    format!("{name}.zeros"),
                    (safetensors::Dtype::U8, Payload::Bytes(zeros_bytes), vec![qt.num_scales]),
                );
            }
            if has_awq {
                entries.insert(
                    format!("{name}.awq_scales"),
                    (safetensors::Dtype::F32, Payload::Bytes(awq_bytes), vec![qt.channel_scales_len]),
                );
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
            entries.insert(name, tensor_to_safetensors_bytes(handle_ptr));
        }
    }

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

    if let Err(why) = write_safetensors(path, entries, metadata) {
        crate::nsl_log!(ERROR, "nsl", "[nsl] safetensors_save: {why}");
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
    save_dict_safetensors_impl(dict_ptr, path, "save_quantized_safetensors");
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

    // Gathered by name first: the quantized entries and the plain tensors are
    // two walks, and the dict iterates in the order of its insertions.
    let mut loaded: BTreeMap<String, i64> = BTreeMap::new();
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
            loaded.insert(name, qt_final);
        }
    }

    // Load any non-quantized tensors preserving native NSL dtypes when directly representable.
    // Sorted, so that the same tensor is refused on every run.
    let mut named = tensors.tensors();
    named.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    for (name, view) in named {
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
        loaded.insert(name, tensor_ptr);
    }

    let dict = nsl_dict_new();
    for (name, handle) in loaded {
        let key_ptr = alloc_c_string(&name) as i64;
        nsl_dict_set_str(dict, key_ptr, handle);
    }
    dict
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::nsl_dict_keys;
    use crate::list::NslList;
    use crate::tensor::nsl_tensor_free;
    use crate::dict::nsl_dict_get_str;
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

    /// The bytes the format's library gives `entries`.
    fn library_bytes(entries: &[(&str, safetensors::Dtype, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let views: HashMap<String, safetensors::tensor::TensorView<'_>> = entries
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                let view = safetensors::tensor::TensorView::new(*dtype, shape.clone(), bytes).unwrap();
                (name.to_string(), view)
            })
            .collect();
        safetensors::tensor::serialize(views, None).unwrap()
    }

    fn le<const N: usize, T: Copy>(values: &[T], bytes: fn(T) -> [u8; N]) -> Vec<u8> {
        values.iter().flat_map(|&v| bytes(v)).collect()
    }

    #[test]
    fn a_load_reads_data_in_file_order_and_fills_the_dict_in_name_order() {
        // The wider dtype comes first in the file, so the file order is c, b, a.
        let file = library_bytes(&[
            ("a", safetensors::Dtype::I8, vec![2], vec![3, 0xFC]),
            ("b", safetensors::Dtype::F32, vec![3], le(&[1.5f32, 2.5, 3.5], f32::to_le_bytes)),
            ("c", safetensors::Dtype::F64, vec![1], le(&[-7.25f64], f64::to_le_bytes)),
        ]);
        let path = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        std::fs::write(&path, file).unwrap();
        let path_str = path.to_str().unwrap();

        let dict = nsl_safetensors_load(path_str.as_ptr() as i64, path_str.len() as i64, 0);
        let keys = nsl_dict_keys(dict);
        let keys = NslList::from_ptr(keys);
        let read: Vec<(String, Vec<f32>)> = (0..keys.len as usize)
            .map(|i| {
                let key = keys.peek(i);
                let name = unsafe { std::ffi::CStr::from_ptr(key as *const std::os::raw::c_char) };
                let t = NslTensor::from_ptr(nsl_dict_get_str(dict, key));
                let values = (0..t.len as usize).map(|i| unsafe { *t.data_f32().add(i) }).collect();
                (name.to_str().unwrap().to_string(), values)
            })
            .collect();
        assert_eq!(
            read,
            [
                ("a".to_string(), vec![3.0, -4.0]),
                ("b".to_string(), vec![1.5, 2.5, 3.5]),
                ("c".to_string(), vec![-7.25]),
            ]
        );
    }

    #[test]
    fn a_file_its_header_does_not_cover_is_refused_before_it_is_read() {
        use safetensors::SafeTensorError as Bad;
        let whole = library_bytes(&[("w", safetensors::Dtype::F32, vec![2], le(&[1.0f32, 2.0], f32::to_le_bytes))]);
        let mut long = whole.clone();
        long.push(0);
        // A header that claims 4 GB of data, in a file that holds none of it.
        let claims = br#"{"w":{"dtype":"F32","shape":[1000000000],"data_offsets":[0,4000000000]}}"#;
        let mut huge = (claims.len() as u64).to_le_bytes().to_vec();
        huge.extend_from_slice(claims);
        let with_header = |json: &str, data: usize| {
            let mut file = (json.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(json.as_bytes());
            file.resize(file.len() + data, 0);
            file
        };
        let gap = with_header(r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#, 8);
        let short = with_header(r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#, 4);
        let cases: [(&[u8], Bad); 7] = [
            (&gap, Bad::InvalidOffset("w".to_string())),
            (&short, Bad::TensorInvalidInfo),
            (&whole[..whole.len() - 1], Bad::MetadataIncompleteBuffer),
            (&long, Bad::MetadataIncompleteBuffer),
            (&huge, Bad::MetadataIncompleteBuffer),
            (&whole[..5], Bad::HeaderTooSmall),
            (&whole[..12], Bad::InvalidHeaderLength),
        ];
        let path = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        let path_str = path.to_str().unwrap();
        for (bytes, why) in cases {
            std::fs::write(&path, bytes).unwrap();
            let said = open_safetensors(path_str).err().expect("refused");
            assert_eq!(said, format!("parse error in '{path_str}': {why}"));
        }
    }

    #[test]
    fn the_tensor_reported_as_unreadable_is_the_first_by_name() {
        // By offset the file has z before a.
        let json = r#"{"z":{"dtype":"U64","shape":[1],"data_offsets":[0,8]},"a":{"dtype":"I16","shape":[1],"data_offsets":[8,10]}}"#;
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(json.as_bytes());
        file.resize(file.len() + 10, 0);
        let path = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        std::fs::write(&path, file).unwrap();
        let said = load_dict(path.to_str().unwrap(), 0).expect_err("neither can be read");
        assert!(said.starts_with("tensor 'a' in "), "{said}");
    }

    #[test]
    fn a_save_leaves_the_dict_its_references() {
        let refs = |p: i64| NslTensor::from_ptr(p).refcount.load(std::sync::atomic::Ordering::SeqCst);
        let t = Box::into_raw(Box::new(allocate_f32_tensor(&[1.0], &[1], 1, 1, 0))) as i64;
        // One reference for this test, one for the dict.
        NslTensor::from_ptr(t).refcount.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dict = nsl_dict_new();
        crate::dict::nsl_dict_set_owned(dict, c"w".as_ptr() as i64, t);
        let path = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        let path_str = path.to_str().unwrap();
        nsl_safetensors_save(dict, path_str.as_ptr() as i64, path_str.len() as i64);
        crate::dict::nsl_dict_free(dict);
        assert_eq!(refs(t), 1);
        nsl_tensor_free(t);
    }

    #[cfg(unix)]
    #[test]
    fn a_load_reads_a_pipe() {
        let file = library_bytes(&[("w", safetensors::Dtype::F32, vec![2], le(&[1.0f32, 2.0], f32::to_le_bytes))]);
        let folder = tempfile::tempdir().unwrap();
        let pipe = folder.path().join("pipe");
        let name = std::ffi::CString::new(pipe.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let to = pipe.clone();
        let writer = std::thread::spawn(move || std::fs::write(to, file).unwrap());

        let path_str = pipe.to_str().unwrap();
        let dict = nsl_safetensors_load(path_str.as_ptr() as i64, path_str.len() as i64, 0);
        writer.join().unwrap();
        let t = NslTensor::from_ptr(nsl_dict_get_str(dict, c"w".as_ptr() as i64));
        assert_eq!(unsafe { *t.data_f32().add(1) }, 2.0);
    }

    #[test]
    fn a_save_writes_the_bytes_the_library_writes() {
        let shape = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape, 2);
        crate::list::nsl_list_push(shape, 3);
        let doubles = crate::tensor::creation::tensor_from_shape_list_f64(shape, 0.0);
        crate::list::nsl_list_free(shape);
        for i in 0..6 {
            unsafe { *NslTensor::from_ptr(doubles).data_f64().add(i) = i as f64 };
        }
        let turned = crate::tensor::nsl_tensor_transpose(doubles, 0, 1);
        let singles = allocate_f32_tensor(&[0.5, 1.5], &[2], 1, 2, 0);
        let singles = Box::into_raw(Box::new(singles)) as i64;

        let dict = nsl_dict_new();
        crate::dict::nsl_dict_set_str(dict, c"z".as_ptr() as i64, singles);
        crate::dict::nsl_dict_set_str(dict, c"m".as_ptr() as i64, turned);
        crate::dict::nsl_dict_set_str(dict, c"a".as_ptr() as i64, doubles);
        let path = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        let path_str = path.to_str().unwrap();
        let refs = |p: i64| NslTensor::from_ptr(p).refcount.load(std::sync::atomic::Ordering::SeqCst);
        let before = (refs(doubles), refs(turned), refs(singles));
        nsl_safetensors_save(dict, path_str.as_ptr() as i64, path_str.len() as i64);

        assert_eq!((refs(doubles), refs(turned), refs(singles)), before, "a save keeps nothing");
        let by_library = library_bytes(&[
            ("a", safetensors::Dtype::F64, vec![2, 3], le(&[0.0f64, 1.0, 2.0, 3.0, 4.0, 5.0], f64::to_le_bytes)),
            ("m", safetensors::Dtype::F64, vec![3, 2], le(&[0.0f64, 3.0, 1.0, 4.0, 2.0, 5.0], f64::to_le_bytes)),
            ("z", safetensors::Dtype::F32, vec![2], le(&[0.5f32, 1.5], f32::to_le_bytes)),
        ]);
        assert_eq!(std::fs::read(&path).unwrap(), by_library);
    }

    // Windows does not let a mapped file be written over at all.
    #[cfg(unix)]
    #[test]
    fn a_tensor_mapped_from_the_file_being_saved_keeps_its_values() {
        let values: Vec<f32> = (0..5000).map(|i| i as f32).collect();
        let path = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        std::fs::write(&path, le(&values, f32::to_le_bytes)).unwrap();
        let path_str = path.to_str().unwrap();
        let mapped = crate::data_source::nsl_load_mmap(path_str.as_ptr() as i64, path_str.len() as i64, 1);

        let dict = nsl_dict_new();
        crate::dict::nsl_dict_set_str(dict, c"w".as_ptr() as i64, mapped);
        nsl_safetensors_save(dict, path_str.as_ptr() as i64, path_str.len() as i64);

        let loaded = nsl_safetensors_load(path_str.as_ptr() as i64, path_str.len() as i64, 0);
        let t = NslTensor::from_ptr(nsl_dict_get_str(loaded, c"w".as_ptr() as i64));
        let read: Vec<f32> = (0..t.len as usize).map(|i| unsafe { *t.data_f32().add(i) }).collect();
        assert_eq!(read, values);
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

    /// Both save entry points write a view's elements in row-major order, in
    /// the tensor's own dtype.
    #[test]
    fn saving_reads_a_view_by_its_strides_in_every_dtype() {
        use safetensors::Dtype;
        for (dtype, want) in [
            (DTYPE_F64, Dtype::F64),
            (DTYPE_F32, Dtype::F32),
            (DTYPE_FP16, Dtype::F16),
            (DTYPE_BF16, Dtype::BF16),
            (DTYPE_I32, Dtype::I32),
            (DTYPE_INT8, Dtype::I8),
            (DTYPE_FP8E4M3, Dtype::F8_E4M3),
            (DTYPE_FP8E5M2, Dtype::F8_E5M2),
        ] {
            let tensor = crate::cpu::create_tensor_with_shape_rs_dtype(&[2, 3], dtype);
            let t = NslTensor::from_ptr(tensor);
            let size = t.element_size();
            // Every byte of element `i` is `i + 1`.
            for i in 0..6 {
                unsafe {
                    std::ptr::write_bytes((t.data as *mut u8).add(i * size), i as u8 + 1, size)
                };
            }
            let view = crate::tensor::nsl_tensor_transpose(tensor, 0, 1);
            let dict = nsl_dict_new();
            nsl_dict_set_str(dict, alloc_c_string("t") as i64, view);

            let expected: Vec<u8> = [1u8, 4, 2, 5, 3, 6]
                .iter()
                .flat_map(|&b| std::iter::repeat_n(b, size))
                .collect();
            for quantized_entry_point in [false, true] {
                let out = tempfile::NamedTempFile::new().unwrap();
                let path = out.path().to_str().unwrap().to_owned();
                if quantized_entry_point {
                    let c_path = alloc_c_string(&path);
                    nsl_save_quantized_safetensors(dict, c_path as i64);
                } else {
                    nsl_safetensors_save(dict, path.as_ptr() as i64, path.len() as i64);
                }
                let bytes = std::fs::read(&path).unwrap();
                let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
                let saved = file.tensor("t").unwrap();
                assert_eq!(saved.dtype(), want);
                assert_eq!(saved.shape(), [3, 2], "{want:?}");
                assert_eq!(saved.data(), expected.as_slice(), "{want:?}");
            }
            nsl_tensor_free(view);
            nsl_tensor_free(tensor);
        }
    }

    /// The quantized entries and the plain tensors are read by two walks; the
    /// dict iterates in name order over both.
    #[test]
    fn the_quantized_loader_inserts_in_name_order() {
        use crate::quantize::{GRAN_PER_TENSOR, nsl_qtensor_quantize};

        let plain = crate::cpu::create_tensor_with_shape_rs_dtype(&[2, 2], DTYPE_F32);
        for i in 0..4 {
            unsafe { *NslTensor::from_ptr(plain).data_f32().add(i) = i as f32 };
        }
        let quantized = nsl_qtensor_quantize(plain, QDTYPE_INT8, GRAN_PER_TENSOR, 0, 0);

        let dict = nsl_dict_new();
        for name in ["z", "m", "layer.2", "b", "a", "y", "layer.10", "C"] {
            let value = if ["m", "b", "y"].contains(&name) {
                quantized
            } else {
                plain
            };
            nsl_dict_set_str(dict, alloc_c_string(name) as i64, value);
        }
        let out = tempfile::NamedTempFile::new().unwrap();
        let path = out.path().to_str().unwrap().to_owned();
        let c_path = alloc_c_string(&path);
        nsl_save_quantized_safetensors(dict, c_path as i64);
        // Saving lists the names and fills no table that lasts.
        assert!(!crate::dict::is_interned(c"layer.10"));

        let loaded = nsl_load_quantized_safetensors(c_path as i64, 0);
        let keys = NslList::from_ptr(nsl_dict_keys(loaded));
        let names: Vec<String> = (0..keys.len as usize)
            .map(|i| unsafe {
                let key = keys.peek(i) as *const std::os::raw::c_char;
                std::ffi::CStr::from_ptr(key).to_str().unwrap().to_owned()
            })
            .collect();
        assert_eq!(
            names,
            ["C", "a", "b", "layer.10", "layer.2", "m", "y", "z"]
        );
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
