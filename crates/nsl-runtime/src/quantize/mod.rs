//! Quantized tensor support for NeuralScript.
//!
//! Provides packed INT8, INT4, FP8 E4M3, and AWQ4 weight storage with per-tensor,
//! per-channel, and per-group granularity, GPU residency (`nsl_qtensor_to_device`),
//! block-tiled CPU dequant-on-the-fly matmul (no full-matrix temporary allocation),
//! packed row-only embedding gather, and AWQ/MSE calibration (`calibrate`).

pub mod calibrate;

pub use calibrate::{nsl_qtensor_calibrate_awq, nsl_qtensor_quantize_mse};

use std::ffi::c_void;
use std::sync::atomic::{AtomicI64, Ordering};

use crate::memory::{checked_alloc, checked_alloc_zeroed, checked_free};
use crate::tensor::{DTYPE_F32, DTYPE_F64, NslTensor};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Live magic marker at offset 0 of `QuantizedTensor` ("NSQT").
pub const QTENSOR_MAGIC: u32 = nsl_abi::wire::tensor::QTENSOR_MAGIC;
/// Poison written to `QuantizedTensor.magic` upon free.
pub const QTENSOR_FREED: u32 = nsl_abi::wire::tensor::QTENSOR_FREED;

pub const DTYPE_INT8: i64 = 0;
pub const DTYPE_INT4: i64 = 1;
pub const DTYPE_FP8_E4M3: i64 = 2;
pub const DTYPE_AWQ4: i64 = 3;

pub const GRAN_PER_TENSOR: i64 = 0;
pub const GRAN_PER_CHANNEL: i64 = 1;
pub const GRAN_PER_GROUP: i64 = 2;

/// Maximum finite magnitude of OCP FP8 E4M3fn (`1.75 * 2^8`).
const FP8_E4M3_MAX: f64 = 448.0;

// ---------------------------------------------------------------------------
// Exact OCP FP8 E4M3fn / E5M2 / FP4 E2M1 scalar codecs (shared with safetensors)
// ---------------------------------------------------------------------------

/// Decode an OCP FP8 E4M3fn byte to `f32`.
/// Sign: bit 7, Exponent: bits 6..3 (bias 7), Mantissa: bits 2..0.
/// No infinities; `0x7F` and `0xFF` are NaN.
#[inline]
pub(crate) fn e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return if (bits & 0x80) != 0 { -0.0_f32 } else { 0.0_f32 };
        }
        // Subnormal: mant * 2^-9
        return sign * (mant as f32) * (1.0_f32 / 512.0_f32);
    }
    // Normal: (1 + mant/8) * 2^(exp - 7)
    let m = 1.0_f32 + (mant as f32) * 0.125_f32;
    let shift = (exp as i32) - 7;
    let scale = f32::from_bits(((shift + 127) as u32) << 23);
    sign * m * scale
}

/// Encode `f32` to OCP FP8 E4M3fn with round-to-nearest-even and saturation to ±448.0.
/// NaN encodes as `0x7F`; ±Inf saturates to ±448.0 (`0x7E` / `0xFE`).
#[inline]
pub(crate) fn f32_to_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign_bit: u8 = if val.is_sign_negative() { 0x80 } else { 0x00 };
    let abs = val.abs();
    if abs == 0.0 {
        return sign_bit;
    }
    if abs >= 448.0 {
        return sign_bit | 0x7E;
    }
    // Subnormal range: smallest normal is 2^-6 = 0.015625; step is 2^-9.
    if abs < (1.0_f32 / 64.0_f32) {
        let scaled = (abs as f64) * 512.0;
        let q = round_ties_to_even_f64(scaled) as u32;
        if q == 0 {
            return sign_bit;
        }
        if q >= 8 {
            // Rounded up to smallest normal (exp=1, mant=0).
            return sign_bit | 0x08;
        }
        return sign_bit | (q as u8);
    }
    // Normal range: extract f32 exponent and mantissa, round 23 bits -> 3 bits RNE.
    let fbits = abs.to_bits();
    let fexp = ((fbits >> 23) & 0xFF) as i32 - 127;
    let fmant = fbits & 0x007F_FFFF;
    let mut e4_exp = fexp + 7; // >= 1
    let mut mant3 = fmant >> 20; // top 3 mantissa bits (0..7)
    let rem = fmant & 0x000F_FFFF; // remaining 20 bits
    const HALF: u32 = 0x0008_0000;
    if rem > HALF || (rem == HALF && (mant3 & 1) == 1) {
        mant3 += 1;
        if mant3 == 8 {
            mant3 = 0;
            e4_exp += 1;
        }
    }
    if e4_exp > 15 || (e4_exp == 15 && mant3 >= 7) {
        return sign_bit | 0x7E;
    }
    sign_bit | ((e4_exp as u8) << 3) | (mant3 as u8)
}

/// Decode an IEEE/OCP FP8 E5M2 byte to `f32`.
/// Sign: bit 7, Exponent: bits 6..2 (bias 15), Mantissa: bits 1..0.
#[inline]
pub(crate) fn e5m2_to_f32(bits: u8) -> f32 {
    let sign = ((bits & 0x80) as u32) << 24;
    let exp = (bits >> 2) & 0x1F;
    let mant = bits & 0x03;
    if exp == 0x1F {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000); // +/- Inf
        }
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: mant * 2^-16
        let mag = (mant as f32) * (1.0_f32 / 65536.0_f32);
        return if sign != 0 { -mag } else { mag };
    }
    // Normal: rebias 15 -> 127 (+112)
    let fexp = ((exp as u32) + 112) << 23;
    let fmant = (mant as u32) << 21;
    f32::from_bits(sign | fexp | fmant)
}

/// Encode `f32` to IEEE/OCP FP8 E5M2 with round-to-nearest-even (saturating finite).
#[cfg(test)]
#[inline]
pub(crate) fn f32_to_e5m2(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign_bit: u8 = if val.is_sign_negative() { 0x80 } else { 0x00 };
    if val.is_infinite() {
        return sign_bit | 0x7C;
    }
    let abs = val.abs();
    if abs == 0.0 {
        return sign_bit;
    }
    if abs >= 57344.0 {
        return sign_bit | 0x7B;
    }
    // Smallest normal is 2^-14; subnormal step is 2^-16.
    if abs < (1.0_f32 / 16384.0_f32) {
        let scaled = (abs as f64) * 65536.0;
        let q = round_ties_to_even_f64(scaled) as u32;
        if q == 0 {
            return sign_bit;
        }
        if q >= 4 {
            return sign_bit | 0x04;
        }
        return sign_bit | (q as u8);
    }
    let fbits = abs.to_bits();
    let fexp = ((fbits >> 23) & 0xFF) as i32 - 127;
    let fmant = fbits & 0x007F_FFFF;
    let mut e5_exp = fexp + 15;
    let mut mant2 = fmant >> 21;
    let rem = fmant & 0x001F_FFFF;
    const HALF: u32 = 0x0010_0000;
    if rem > HALF || (rem == HALF && (mant2 & 1) == 1) {
        mant2 += 1;
        if mant2 == 4 {
            mant2 = 0;
            e5_exp += 1;
        }
    }
    if e5_exp >= 31 {
        return sign_bit | 0x7B;
    }
    sign_bit | ((e5_exp as u8) << 2) | (mant2 as u8)
}

/// OCP FP4 E2M1 decode table (4-bit nibble -> f32).
const E2M1_DECODE_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decode an OCP FP4 E2M1 4-bit code to `f32`.
#[inline]
pub(crate) fn e2m1_to_f32(nibble: u8) -> f32 {
    E2M1_DECODE_LUT[(nibble & 0x0F) as usize]
}

/// Encode `f32` to OCP FP4 E2M1 (4-bit code, RNE ties-to-even, saturating ±6.0).
#[inline]
pub(crate) fn f32_to_e2m1(val: f32) -> u8 {
    let sign: u8 = if val.is_sign_negative() { 0x08 } else { 0x00 };
    let a = val.abs();
    // Positive levels: 0->0.0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0.
    // Midpoints with RNE ties to even code (0, 2, 4, 6):
    // 0.25 -> 0 (even), 0.75 -> 2 (even), 1.25 -> 2 (even), 1.75 -> 4 (even),
    // 2.5 -> 4 (even), 3.5 -> 6 (even), 5.0 -> 6 (even).
    let code: u8 = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    sign | code
}

#[inline]
fn round_ties_to_even_f64(x: f64) -> f64 {
    x.round_ties_even()
}

// ---------------------------------------------------------------------------
// QuantizedTensor struct
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct QuantizedTensor {
    /// MUST be FIRST field — `QTENSOR_MAGIC` ("NSQT") when live, `QTENSOR_FREED`
    /// after free. Shares offset 0 with `NslTensor::magic` ("NSLT") so generic
    /// tensor ops (`nsl_tensor_matmul`, `free`, `retain`, `to_device`,
    /// `embedding_lookup`) can distinguish packed quantized weights in O(1).
    pub(crate) magic: u32,
    /// Storage device: 0 = CPU host, 1+ = CUDA device ID.
    pub(crate) device: u8,
    /// 1 = symmetric (zero_point unused, e.g. FP8 E4M3), 0 = affine asymmetric.
    pub(crate) symmetric: u8,
    /// Scale storage dtype tag (`DTYPE_F32` = 1).
    pub(crate) scale_dtype: u16,
    /// Packed quantized data (INT8/FP8: 1 byte/elem; INT4/AWQ4: 2 elems/byte, low nibble first).
    /// Lives in host memory when `device == 0`, or GPU device memory when `device > 0`.
    pub(crate) data: *mut u8,
    /// Exact byte length of `data`.
    pub(crate) data_bytes: usize,
    /// Per-scale-group scale factors (lives on `device`).
    pub(crate) scale: *mut f32,
    /// Per-scale-group zero points (lives on `device`).
    pub(crate) zero_point: *mut u8,
    /// Optional AWQ per-input-channel inverse scale vector `1.0 / s_k` (`channel_scales_len` f32s
    /// on `device`; null when not AWQ salience-scaled).
    pub(crate) channel_scales: *mut f32,
    /// Length of `channel_scales` (0 when null).
    pub(crate) channel_scales_len: usize,
    /// Tensor shape (always host-allocated, same as `NslTensor::shape`).
    pub(crate) shape: *mut i64,
    /// Number of dimensions.
    pub(crate) ndim: i64,
    /// Quantized dtype: 0 = INT8, 1 = INT4, 2 = FP8_E4M3, 3 = AWQ4.
    pub(crate) dtype: i64,
    /// Granularity: 0 = PerTensor, 1 = PerChannel, 2 = PerGroup.
    pub(crate) granularity: i64,
    /// Axis for per-channel / per-group granularity.
    pub(crate) gran_axis: i64,
    /// Group size (only meaningful for PerGroup).
    pub(crate) group_size: i64,
    /// Number of scale/zero_point entries.
    pub(crate) num_scales: usize,
    /// Reference count.
    pub(crate) refcount: AtomicI64,
}

impl QuantizedTensor {
    pub(crate) fn from_ptr(ptr: i64) -> &'static mut QuantizedTensor {
        assert!(ptr != 0, "QuantizedTensor::from_ptr called on null pointer");
        let qt = unsafe { &mut *(ptr as *mut QuantizedTensor) };
        assert_eq!(
            qt.magic, QTENSOR_MAGIC,
            "invalid or freed QuantizedTensor handle (magic={:#x})",
            qt.magic
        );
        qt
    }

    pub(crate) fn from_ptr_ref(ptr: i64) -> &'static QuantizedTensor {
        assert!(ptr != 0, "QuantizedTensor::from_ptr_ref called on null pointer");
        let qt = unsafe { &*(ptr as *const QuantizedTensor) };
        assert_eq!(
            qt.magic, QTENSOR_MAGIC,
            "invalid or freed QuantizedTensor handle (magic={:#x})",
            qt.magic
        );
        qt
    }

    #[cfg(feature = "interop")]
    pub(crate) fn shape_slice(&self) -> &[i64] {
        if self.ndim <= 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.shape, self.ndim as usize) }
        }
    }

    pub(crate) fn packed_memory_bytes(&self) -> usize {
        self.data_bytes
            + self.num_scales * std::mem::size_of::<f32>()
            + self.num_scales
            + self.channel_scales_len * std::mem::size_of::<f32>()
    }
}

/// Fast O(1) check whether a live tensor/qtensor handle points to a `QuantizedTensor`.
///
/// Only call with pointers that are either 0 or valid live NSL tensor/qtensor handles.
#[inline]
pub(crate) fn is_qtensor(ptr: i64) -> bool {
    if ptr == 0 || (ptr as u64) < 0x10000 || !(ptr as usize).is_multiple_of(8) {
        return false;
    }
    let magic = unsafe { *(ptr as *const u32) };
    magic == QTENSOR_MAGIC
}

/// Increment a `QuantizedTensor`'s reference count.
#[inline]
pub(crate) fn retain_qtensor(ptr: i64) {
    if ptr == 0 {
        return;
    }
    let qt = QuantizedTensor::from_ptr(ptr);
    qt.refcount.fetch_add(1, Ordering::SeqCst);
}

// ---------------------------------------------------------------------------
// Allocation helpers
// ---------------------------------------------------------------------------

/// Compute total number of elements from shape.
pub(crate) fn total_elements(shape: *const i64, ndim: i64) -> i64 {
    let mut total: i64 = 1;
    for i in 0..ndim as usize {
        total *= unsafe { *shape.add(i) };
    }
    total
}

/// Packed data byte length for `total` elements of `dtype`.
pub(crate) fn packed_data_bytes(dtype: i64, total: usize) -> usize {
    match dtype {
        DTYPE_INT4 | DTYPE_AWQ4 => total.div_ceil(2),
        DTYPE_INT8 | DTYPE_FP8_E4M3 => total,
        _ => {
            crate::nsl_log!(WARN, "nsl", "nsl: unknown quantization dtype {}", dtype);
            std::process::abort();
        }
    }
}

/// Compute number of scale/zero_point entries needed.
pub(crate) fn compute_num_scales(
    shape: *const i64,
    ndim: i64,
    granularity: i64,
    gran_axis: i64,
    group_size: i64,
) -> usize {
    match granularity {
        GRAN_PER_TENSOR => 1,
        GRAN_PER_CHANNEL => {
            if ndim == 0 {
                return 1;
            }
            unsafe { *shape.add(gran_axis as usize) as usize }
        }
        GRAN_PER_GROUP => {
            if ndim == 0 {
                return 1;
            }
            let axis_size = unsafe { *shape.add(gran_axis as usize) } as usize;
            let gs = group_size.max(1) as usize;
            let num_groups = axis_size.div_ceil(gs);
            // outer_size = product of dims strictly before gran_axis
            let mut outer_size: usize = 1;
            for i in 0..(gran_axis as usize) {
                outer_size *= unsafe { *shape.add(i) as usize };
            }
            outer_size * num_groups
        }
        _ => 1,
    }
}

/// Allocate a CPU-resident `QuantizedTensor`. Data buffer is zeroed for INT4 packing safety.
pub(crate) fn alloc_qtensor(
    shape: *const i64,
    ndim: i64,
    dtype: i64,
    granularity: i64,
    gran_axis: i64,
    group_size: i64,
) -> *mut QuantizedTensor {
    let total = total_elements(shape, ndim) as usize;
    let num_scales = compute_num_scales(shape, ndim, granularity, gran_axis, group_size);
    let data_bytes = packed_data_bytes(dtype, total);

    // MUST use zeroed alloc — int4_pack uses |= which blends with existing bits.
    let data = checked_alloc_zeroed(data_bytes.max(1));
    let scale = checked_alloc(num_scales.max(1) * std::mem::size_of::<f32>()) as *mut f32;
    let zero_point = checked_alloc_zeroed(num_scales.max(1));

    let shape_copy = if ndim > 0 {
        let p = checked_alloc((ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
        unsafe { std::ptr::copy_nonoverlapping(shape, p, ndim as usize) };
        p
    } else {
        std::ptr::null_mut()
    };

    let symmetric = u8::from(dtype == DTYPE_FP8_E4M3);
    let qt = Box::new(QuantizedTensor {
        magic: QTENSOR_MAGIC,
        device: 0,
        symmetric,
        scale_dtype: DTYPE_F32,
        data,
        data_bytes,
        scale,
        zero_point,
        channel_scales: std::ptr::null_mut(),
        channel_scales_len: 0,
        shape: shape_copy,
        ndim,
        dtype,
        granularity,
        gran_axis,
        group_size,
        num_scales,
        refcount: AtomicI64::new(1),
    });
    Box::into_raw(qt)
}

/// Attach a host-side AWQ per-input-channel inverse scale vector (`1.0 / s_k`)
/// to a CPU-resident `QuantizedTensor`.
pub(crate) fn set_channel_scales(qt: &mut QuantizedTensor, inv_scales: &[f32]) {
    assert_eq!(qt.device, 0, "set_channel_scales requires a CPU QuantizedTensor");
    if !qt.channel_scales.is_null() && qt.channel_scales_len > 0 {
        unsafe {
            checked_free(
                qt.channel_scales as *mut u8,
                qt.channel_scales_len * std::mem::size_of::<f32>(),
            );
        }
        qt.channel_scales = std::ptr::null_mut();
        qt.channel_scales_len = 0;
    }
    if inv_scales.is_empty() {
        return;
    }
    let bytes = std::mem::size_of_val(inv_scales);
    let buf = checked_alloc(bytes) as *mut f32;
    unsafe {
        std::ptr::copy_nonoverlapping(inv_scales.as_ptr(), buf, inv_scales.len());
    }
    qt.channel_scales = buf;
    qt.channel_scales_len = inv_scales.len();
}

/// Why a file's `len` AWQ channel scales do not fit a tensor of `shape`, if
/// they do not: there is one per row of a matrix, or none. Another count would
/// be read as "no scales" by `matmul` and as scales for the first rows only by
/// `dequantize`.
pub(crate) fn channel_scales_len_error(shape: &[i64], len: usize) -> Option<String> {
    let fits = len == 0 || (shape.len() == 2 && usize::try_from(shape[0]) == Ok(len));
    (!fits).then(|| {
        format!("{len} AWQ channel scales for shape {shape:?}; expected one per row of a matrix, or none")
    })
}

/// Build a CPU `QuantizedTensor` directly from deserialized raw payload slices
/// (used by `safetensors_io::nsl_load_quantized_safetensors`).
#[cfg(feature = "interop")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn from_raw_parts_cpu(
    shape: &[i64],
    dtype: i64,
    granularity: i64,
    gran_axis: i64,
    group_size: i64,
    data_slice: &[u8],
    scales_slice: &[f32],
    zp_slice: &[u8],
    channel_scales_slice: Option<&[f32]>,
) -> Result<i64, String> {
    let ndim = shape.len() as i64;
    if let Some(msg) = granularity_axis_error(granularity, ndim, gran_axis) {
        return Err(msg);
    }
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let expected_data = packed_data_bytes(dtype, total);
    if data_slice.len() != expected_data {
        return Err(format!(
            "qweight byte size mismatch: got {}, expected {} for dtype {} shape {:?}",
            data_slice.len(),
            expected_data,
            dtype,
            shape
        ));
    }
    let expected_scales = compute_num_scales(shape.as_ptr(), ndim, granularity, gran_axis, group_size);
    if scales_slice.len() != expected_scales {
        return Err(format!(
            "scales length mismatch: got {}, expected {}",
            scales_slice.len(),
            expected_scales
        ));
    }
    if !zp_slice.is_empty() && zp_slice.len() != expected_scales {
        return Err(format!(
            "zeros length mismatch: got {}, expected {}",
            zp_slice.len(),
            expected_scales
        ));
    }

    if let Some(msg) = channel_scales_len_error(shape, channel_scales_slice.map_or(0, <[f32]>::len)) {
        return Err(msg);
    }

    let qt_ptr = alloc_qtensor(shape.as_ptr(), ndim, dtype, granularity, gran_axis, group_size);
    let qt = unsafe { &mut *qt_ptr };
    unsafe {
        if expected_data > 0 {
            std::ptr::copy_nonoverlapping(data_slice.as_ptr(), qt.data, expected_data);
        }
        if expected_scales > 0 {
            std::ptr::copy_nonoverlapping(scales_slice.as_ptr(), qt.scale, expected_scales);
        }
        if !zp_slice.is_empty() {
            std::ptr::copy_nonoverlapping(zp_slice.as_ptr(), qt.zero_point, expected_scales);
        }
    }
    if let Some(cs) = channel_scales_slice {
        set_channel_scales(qt, cs);
    }
    Ok(qt_ptr as i64)
}

// ---------------------------------------------------------------------------
// Memory management & device placement FFI
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_free(ptr: i64) {
    if ptr == 0 {
        return;
    }
    let qt = QuantizedTensor::from_ptr(ptr);
    qt.magic = QTENSOR_FREED;

    let data_alloc = qt.data_bytes.max(1);
    let scale_alloc = qt.num_scales.max(1) * std::mem::size_of::<f32>();
    let zp_alloc = qt.num_scales.max(1);

    if qt.device == 0 {
        unsafe {
            checked_free(qt.data, data_alloc);
            checked_free(qt.scale as *mut u8, scale_alloc);
            checked_free(qt.zero_point, zp_alloc);
            if !qt.channel_scales.is_null() && qt.channel_scales_len > 0 {
                checked_free(
                    qt.channel_scales as *mut u8,
                    qt.channel_scales_len * std::mem::size_of::<f32>(),
                );
            }
        }
    } else {
        #[cfg(feature = "cuda")]
        {
            crate::cuda::inner::free_managed(qt.data as *mut c_void);
            crate::cuda::inner::free_managed(qt.scale as *mut c_void);
            crate::cuda::inner::free_managed(qt.zero_point as *mut c_void);
            if !qt.channel_scales.is_null() && qt.channel_scales_len > 0 {
                crate::cuda::inner::free_managed(qt.channel_scales as *mut c_void);
            }
        }
    }

    unsafe {
        if !qt.shape.is_null() && qt.ndim > 0 {
            checked_free(qt.shape as *mut u8, (qt.ndim as usize) * std::mem::size_of::<i64>());
        }
        drop(Box::from_raw(qt as *mut QuantizedTensor));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_release(ptr: i64) {
    if ptr == 0 {
        return;
    }
    let qt = QuantizedTensor::from_ptr(ptr);
    let prev = qt.refcount.fetch_sub(1, Ordering::SeqCst);
    if prev <= 1 {
        nsl_qtensor_free(ptr);
    }
}

/// Move a `QuantizedTensor` to `target_device` (0 = CPU, 1+ = CUDA device).
/// Always returns an owned reference (retains `qtensor_ptr` when already on `target_device`).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_to_device(qtensor_ptr: i64, target_device: i64) -> i64 {
    let qt = QuantizedTensor::from_ptr(qtensor_ptr);
    let target = target_device as u8;
    if qt.device == target {
        qt.refcount.fetch_add(1, Ordering::SeqCst);
        return qtensor_ptr;
    }

    let data_alloc = qt.data_bytes.max(1);
    let scale_alloc = qt.num_scales.max(1) * std::mem::size_of::<f32>();
    let zp_alloc = qt.num_scales.max(1);
    let cs_alloc = qt.channel_scales_len * std::mem::size_of::<f32>();

    let shape_copy = if qt.ndim > 0 {
        let p = checked_alloc((qt.ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
        unsafe { std::ptr::copy_nonoverlapping(qt.shape, p, qt.ndim as usize) };
        p
    } else {
        std::ptr::null_mut()
    };

    #[cfg(feature = "cuda")]
    {
        let (new_data, new_scale, new_zp, new_cs) = if qt.device == 0 && target > 0 {
            // Host -> GPU device
            let d_data = crate::cuda::inner::alloc_managed(data_alloc) as *mut u8;
            crate::cuda::inner::memcpy_htod(
                d_data as *mut c_void,
                qt.data as *const c_void,
                data_alloc,
            );
            let d_scale = crate::cuda::inner::alloc_managed(scale_alloc) as *mut f32;
            crate::cuda::inner::memcpy_htod(
                d_scale as *mut c_void,
                qt.scale as *const c_void,
                scale_alloc,
            );
            let d_zp = crate::cuda::inner::alloc_managed(zp_alloc) as *mut u8;
            crate::cuda::inner::memcpy_htod(
                d_zp as *mut c_void,
                qt.zero_point as *const c_void,
                zp_alloc,
            );
            let d_cs = if !qt.channel_scales.is_null() && cs_alloc > 0 {
                let p = crate::cuda::inner::alloc_managed(cs_alloc) as *mut f32;
                crate::cuda::inner::memcpy_htod(
                    p as *mut c_void,
                    qt.channel_scales as *const c_void,
                    cs_alloc,
                );
                p
            } else {
                std::ptr::null_mut()
            };
            (d_data, d_scale, d_zp, d_cs)
        } else if qt.device > 0 && target == 0 {
            // GPU device -> Host
            let h_data = checked_alloc(data_alloc);
            crate::cuda::inner::memcpy_dtoh(
                h_data as *mut c_void,
                qt.data as *const c_void,
                data_alloc,
            );
            let h_scale = checked_alloc(scale_alloc) as *mut f32;
            crate::cuda::inner::memcpy_dtoh(
                h_scale as *mut c_void,
                qt.scale as *const c_void,
                scale_alloc,
            );
            let h_zp = checked_alloc(zp_alloc);
            crate::cuda::inner::memcpy_dtoh(
                h_zp as *mut c_void,
                qt.zero_point as *const c_void,
                zp_alloc,
            );
            let h_cs = if !qt.channel_scales.is_null() && cs_alloc > 0 {
                let p = checked_alloc(cs_alloc) as *mut f32;
                crate::cuda::inner::memcpy_dtoh(
                    p as *mut c_void,
                    qt.channel_scales as *const c_void,
                    cs_alloc,
                );
                p
            } else {
                std::ptr::null_mut()
            };
            (h_data, h_scale, h_zp, h_cs)
        } else {
            // Device -> Device copy
            let d_data = crate::cuda::inner::alloc_managed(data_alloc) as *mut u8;
            crate::cuda::inner::memcpy_dtod(
                d_data as *mut c_void,
                qt.data as *const c_void,
                data_alloc,
            );
            let d_scale = crate::cuda::inner::alloc_managed(scale_alloc) as *mut f32;
            crate::cuda::inner::memcpy_dtod(
                d_scale as *mut c_void,
                qt.scale as *const c_void,
                scale_alloc,
            );
            let d_zp = crate::cuda::inner::alloc_managed(zp_alloc) as *mut u8;
            crate::cuda::inner::memcpy_dtod(
                d_zp as *mut c_void,
                qt.zero_point as *const c_void,
                zp_alloc,
            );
            let d_cs = if !qt.channel_scales.is_null() && cs_alloc > 0 {
                let p = crate::cuda::inner::alloc_managed(cs_alloc) as *mut f32;
                crate::cuda::inner::memcpy_dtod(
                    p as *mut c_void,
                    qt.channel_scales as *const c_void,
                    cs_alloc,
                );
                p
            } else {
                std::ptr::null_mut()
            };
            (d_data, d_scale, d_zp, d_cs)
        };

        let out = Box::new(QuantizedTensor {
            magic: QTENSOR_MAGIC,
            device: target,
            symmetric: qt.symmetric,
            scale_dtype: qt.scale_dtype,
            data: new_data,
            data_bytes: qt.data_bytes,
            scale: new_scale,
            zero_point: new_zp,
            channel_scales: new_cs,
            channel_scales_len: qt.channel_scales_len,
            shape: shape_copy,
            ndim: qt.ndim,
            dtype: qt.dtype,
            granularity: qt.granularity,
            gran_axis: qt.gran_axis,
            group_size: qt.group_size,
            num_scales: qt.num_scales,
            refcount: AtomicI64::new(1),
        });
        Box::into_raw(out) as i64
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (data_alloc, scale_alloc, zp_alloc, cs_alloc, shape_copy);
        if !shape_copy.is_null() && qt.ndim > 0 {
            unsafe {
                checked_free(
                    shape_copy as *mut u8,
                    (qt.ndim as usize) * std::mem::size_of::<i64>(),
                );
            }
        }
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!("nsl_qtensor_to_device: target device {target} requires --features cuda"),
        )
    }
}

/// Return the exact packed storage size in bytes (quantized weights + scales + zero points
/// + optional AWQ per-channel scales).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_memory_bytes(qtensor_ptr: i64) -> i64 {
    QuantizedTensor::from_ptr_ref(qtensor_ptr).packed_memory_bytes() as i64
}

// ---------------------------------------------------------------------------
// INT4 pack/unpack helpers
// ---------------------------------------------------------------------------

/// Pack a value (0..15) into the INT4 packed buffer at the given element index.
/// Low nibble first: even indices go in bits [3:0], odd indices in bits [7:4].
/// Buffer MUST be zeroed — this uses |= to set bits.
#[inline]
pub(crate) fn int4_pack(data: *mut u8, index: usize, value: u8) {
    let byte_idx = index / 2;
    unsafe {
        if index.is_multiple_of(2) {
            *data.add(byte_idx) |= value & 0x0F;
        } else {
            *data.add(byte_idx) |= (value & 0x0F) << 4;
        }
    }
}

/// Unpack a value (0..15) from the INT4 packed buffer at the given element index.
#[inline]
pub(crate) fn int4_unpack(data: *const u8, index: usize) -> u8 {
    let byte_idx = index / 2;
    unsafe {
        let byte = *data.add(byte_idx);
        if index.is_multiple_of(2) {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        }
    }
}

// ---------------------------------------------------------------------------
// Quantization math helpers (asymmetric affine INT8/INT4 + symmetric FP8 E4M3)
// ---------------------------------------------------------------------------

/// Compute scale and zero point for a slice of f64 values (asymmetric affine).
pub(crate) fn compute_scale_zp(values: &[f64], qmin: f64, qmax: f64) -> (f32, u8) {
    if values.is_empty() {
        return (1.0, 0);
    }

    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if v < min_val {
            min_val = v;
        }
        if v > max_val {
            max_val = v;
        }
    }

    let min_val = min_val.min(0.0);
    let max_val = max_val.max(0.0);

    let raw_range = max_val - min_val;
    if raw_range < 1e-7 {
        let mid_q = ((qmin + qmax) / 2.0).round();
        let abs_val = min_val.abs().max(1e-7);
        let scale = abs_val / mid_q;
        let zp = (mid_q - min_val / scale).round().clamp(qmin, qmax) as u8;
        return (scale as f32, zp);
    }

    let scale = raw_range / (qmax - qmin);
    let zp = (-min_val / scale).round().clamp(qmin, qmax) as u8;
    (scale as f32, zp)
}

/// Compute symmetric FP8 E4M3 scale factor (`amax / 448.0`, 1.0 if all zero).
pub(crate) fn compute_fp8_scale(values: &[f64]) -> f32 {
    let amax = values.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if amax < 1e-12 {
        1.0_f32
    } else {
        (amax / FP8_E4M3_MAX) as f32
    }
}

/// Quantize a single f64 value given scale and zero point (INT8/INT4/AWQ4).
#[inline]
pub(crate) fn quantize_val(x: f64, scale: f32, zp: u8, qmin: f64, qmax: f64) -> u8 {
    let q = (x / scale as f64 + zp as f64).round().clamp(qmin, qmax);
    q as u8
}

/// Dequantize a single u8 value given scale and zero point (INT8/INT4/AWQ4).
#[inline]
pub(crate) fn dequantize_val(q: u8, scale: f32, zp: u8) -> f64 {
    (q as f64 - zp as f64) * scale as f64
}

/// Quantize a single f64 value into an FP8 E4M3 byte given its symmetric scale.
#[inline]
pub(crate) fn quantize_fp8_val(x: f64, scale: f32) -> u8 {
    let scaled = if scale == 0.0 { 0.0 } else { (x / scale as f64) as f32 };
    f32_to_e4m3(scaled)
}

/// Dequantize a single FP8 E4M3 byte given its symmetric scale.
#[inline]
pub(crate) fn dequantize_fp8_val(code: u8, scale: f32) -> f64 {
    (e4m3_to_f32(code) as f64) * (scale as f64)
}

/// Store one quantized element at `idx` in `qt.data`.
#[inline]
pub(crate) fn store_quant_elem(data: *mut u8, dtype: i64, idx: usize, val: f64, scale: f32, zp: u8) {
    match dtype {
        DTYPE_INT4 | DTYPE_AWQ4 => {
            let q = quantize_val(val, scale, zp, 0.0, 15.0);
            int4_pack(data, idx, q);
        }
        DTYPE_INT8 => {
            let q = quantize_val(val, scale, zp, 0.0, 255.0);
            unsafe { *data.add(idx) = q };
        }
        DTYPE_FP8_E4M3 => {
            let q = quantize_fp8_val(val, scale);
            unsafe { *data.add(idx) = q };
        }
        _ => unreachable!(),
    }
}

/// Read and dequantize one element at flat index `idx` from CPU `qt` given `(scale, zp)`.
#[inline]
fn load_dequant_elem(data: *const u8, dtype: i64, idx: usize, scale: f32, zp: u8) -> f64 {
    match dtype {
        DTYPE_INT4 | DTYPE_AWQ4 => dequantize_val(int4_unpack(data, idx), scale, zp),
        DTYPE_INT8 => dequantize_val(unsafe { *data.add(idx) }, scale, zp),
        DTYPE_FP8_E4M3 => dequantize_fp8_val(unsafe { *data.add(idx) }, scale),
        _ => unreachable!(),
    }
}

/// Compute `(scale, zp)` for a group slice using `dtype`'s default RTN rule.
pub(crate) fn compute_group_params_rtn(dtype: i64, values: &[f64]) -> (f32, u8) {
    match dtype {
        DTYPE_INT4 | DTYPE_AWQ4 => compute_scale_zp(values, 0.0, 15.0),
        DTYPE_INT8 => compute_scale_zp(values, 0.0, 255.0),
        DTYPE_FP8_E4M3 => (compute_fp8_scale(values), 0),
        _ => {
            crate::nsl_log!(WARN, "nsl", "nsl: unknown quantization dtype {}", dtype);
            std::process::abort();
        }
    }
}

/// Shared host quantization engine parameterized by the per-group `(scale, zp)` solver.
pub(crate) fn quantize_values_with_solver<F>(
    src: &[f64],
    shape: &[i64],
    dtype: i64,
    granularity: i64,
    gran_axis: i64,
    group_size: i64,
    mut solve_params: F,
) -> *mut QuantizedTensor
where
    F: FnMut(&[f64]) -> (f32, u8),
{
    let ndim = shape.len() as i64;
    let total = src.len();
    let qt = alloc_qtensor(shape.as_ptr(), ndim, dtype, granularity, gran_axis, group_size);
    let qt_ref = unsafe { &mut *qt };

    match granularity {
        GRAN_PER_TENSOR => {
            let (scale, zp) = solve_params(src);
            unsafe {
                *qt_ref.scale = scale;
                *qt_ref.zero_point = zp;
            }
            for (i, &val) in src.iter().enumerate().take(total) {
                store_quant_elem(qt_ref.data, dtype, i, val, scale, zp);
            }
        }
        GRAN_PER_CHANNEL => {
            let axis = gran_axis as usize;
            let axis_size = shape[axis] as usize;
            let mut inner_size: usize = 1;
            for &d in &shape[(axis + 1)..] {
                inner_size *= d as usize;
            }
            let outer_size = total / (axis_size * inner_size);

            for ch in 0..axis_size {
                let mut channel_vals = Vec::with_capacity(outer_size * inner_size);
                for o in 0..outer_size {
                    for inner in 0..inner_size {
                        let idx = o * axis_size * inner_size + ch * inner_size + inner;
                        channel_vals.push(src[idx]);
                    }
                }

                let (scale, zp) = solve_params(&channel_vals);
                unsafe {
                    *qt_ref.scale.add(ch) = scale;
                    *qt_ref.zero_point.add(ch) = zp;
                }

                let mut vi = 0;
                for o in 0..outer_size {
                    for inner in 0..inner_size {
                        let idx = o * axis_size * inner_size + ch * inner_size + inner;
                        store_quant_elem(qt_ref.data, dtype, idx, channel_vals[vi], scale, zp);
                        vi += 1;
                    }
                }
            }
        }
        GRAN_PER_GROUP => {
            let axis = gran_axis as usize;
            let axis_size = shape[axis] as usize;
            let gs = group_size as usize;
            let num_groups = axis_size.div_ceil(gs);

            let mut inner_size: usize = 1;
            for &d in &shape[(axis + 1)..] {
                inner_size *= d as usize;
            }
            let outer_size = total / (axis_size * inner_size);

            let mut scale_idx: usize = 0;
            for o in 0..outer_size {
                for g in 0..num_groups {
                    let start = g * gs;
                    let end = (start + gs).min(axis_size);

                    let mut group_vals = Vec::with_capacity((end - start) * inner_size);
                    for ch in start..end {
                        for inner in 0..inner_size {
                            let idx = o * axis_size * inner_size + ch * inner_size + inner;
                            group_vals.push(src[idx]);
                        }
                    }

                    let (scale, zp) = solve_params(&group_vals);
                    unsafe {
                        *qt_ref.scale.add(scale_idx) = scale;
                        *qt_ref.zero_point.add(scale_idx) = zp;
                    }

                    let mut vi = 0;
                    for ch in start..end {
                        for inner in 0..inner_size {
                            let idx = o * axis_size * inner_size + ch * inner_size + inner;
                            store_quant_elem(qt_ref.data, dtype, idx, group_vals[vi], scale, zp);
                            vi += 1;
                        }
                    }
                    scale_idx += 1;
                }
            }
        }
        _ => {
            crate::nsl_log!(ERROR, "nsl", "nsl: unknown quantization granularity {}", granularity);
            std::process::abort();
        }
    }

    qt
}

// ---------------------------------------------------------------------------
// Reading a tensor the way a quantizer must
// ---------------------------------------------------------------------------

/// The elements of a tensor in logical (row-major) order, read on the host.
pub(crate) fn logical_values_f64(tensor_ptr: i64) -> Vec<f64> {
    let t = NslTensor::from_ptr_ref(tensor_ptr);
    if t.device != 0 {
        let staged = crate::tensor::nsl_tensor_to_device(tensor_ptr, 0);
        let values = logical_values_f64(staged);
        crate::tensor::nsl_tensor_free(staged);
        return values;
    }

    let len = t.len as usize;
    if t.strides_are_row_major() {
        return (0..len).map(|i| t.read_scalar_as_f64(i)).collect();
    }

    let ndim = t.ndim as usize;
    let shape: Vec<usize> = (0..ndim).map(|d| unsafe { *t.shape.add(d) } as usize).collect();
    let strides: Vec<isize> = (0..ndim).map(|d| unsafe { *t.strides.add(d) } as isize).collect();
    let mut coord = vec![0usize; ndim];
    let mut offset: isize = 0;
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        values.push(t.read_scalar_as_f64(offset as usize));
        for d in (0..ndim).rev() {
            coord[d] += 1;
            offset += strides[d];
            if coord[d] < shape[d] {
                break;
            }
            offset -= strides[d] * shape[d] as isize;
            coord[d] = 0;
        }
    }
    values
}

// ---------------------------------------------------------------------------
// nsl_qtensor_quantize — weight-only RTN quantization
// ---------------------------------------------------------------------------

/// Quantize an NslTensor into a QuantizedTensor.
///
/// Arguments (all as i64 for FFI):
///   tensor_ptr  - pointer to source NslTensor
///   dtype       - 0 = INT8, 1 = INT4, 2 = FP8_E4M3, 3 = AWQ4
///   granularity - 0 = PerTensor, 1 = PerChannel, 2 = PerGroup
///   gran_axis   - axis for per-channel/per-group
///   group_size  - group size for per-group (ignored otherwise)
#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_quantize(
    tensor_ptr: i64,
    dtype: i64,
    granularity: i64,
    gran_axis: i64,
    group_size: i64,
) -> i64 {
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);
    let ndim = tensor.ndim;

    if let Some(msg) = granularity_axis_error(granularity, ndim, gran_axis) {
        crate::fatal::die(crate::fatal::Fatal::ShapeMismatch, &msg);
    }
    if granularity == GRAN_PER_GROUP && group_size <= 0 {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!("quantize: per-group quantization needs a positive group size (got {group_size})"),
        );
    }
    if !matches!(dtype, DTYPE_INT8 | DTYPE_INT4 | DTYPE_FP8_E4M3 | DTYPE_AWQ4) {
        crate::nsl_log!(WARN, "nsl", "nsl: unknown quantization dtype {}", dtype);
        std::process::abort();
    }

    #[cfg(feature = "cuda")]
    if let Some(gpu_qt) = crate::cuda::quant_kernels::try_gpu_quantize_tensor(
        tensor_ptr, dtype, granularity, gran_axis, group_size,
    ) {
        return gpu_qt;
    }

    let shape: Vec<i64> = (0..ndim as usize)
        .map(|d| unsafe { *tensor.shape.add(d) })
        .collect();
    let src: Vec<f64> = logical_values_f64(tensor_ptr);

    let qt = quantize_values_with_solver(
        &src,
        &shape,
        dtype,
        granularity,
        gran_axis,
        group_size,
        |vals| compute_group_params_rtn(dtype, vals),
    );
    qt as i64
}

// ---------------------------------------------------------------------------
// nsl_qtensor_dequantize — reconstruct full NslTensor
// ---------------------------------------------------------------------------

/// Dequantize a QuantizedTensor back to a full-precision NslTensor in f32.
/// Preserves the QuantizedTensor's device (a GPU QuantizedTensor dequantizes
/// back onto its GPU device).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_dequantize(qtensor_ptr: i64) -> i64 {
    dequantize_as(qtensor_ptr, DTYPE_F32)
}

/// Dequantize into `out_dtype`, f32 or f64, matching `qt.device`.
pub(crate) fn dequantize_as(qtensor_ptr: i64, out_dtype: u16) -> i64 {
    let qt_orig = QuantizedTensor::from_ptr_ref(qtensor_ptr);
    let orig_device = qt_orig.device;
    if orig_device != 0 {
        let host_qt = nsl_qtensor_to_device(qtensor_ptr, 0);
        let host_out = dequantize_as_cpu(host_qt, out_dtype);
        nsl_qtensor_release(host_qt);
        let dev_out = crate::tensor::nsl_tensor_to_device(host_out, orig_device as i64);
        crate::tensor::nsl_tensor_free(host_out);
        return dev_out;
    }
    dequantize_as_cpu(qtensor_ptr, out_dtype)
}

fn dequantize_as_cpu(qtensor_ptr: i64, out_dtype: u16) -> i64 {
    let qt = QuantizedTensor::from_ptr_ref(qtensor_ptr);
    debug_assert_eq!(qt.device, 0);
    let ndim = qt.ndim;
    let total = total_elements(qt.shape, ndim) as usize;
    let has_ch_scales = !qt.channel_scales.is_null() && qt.channel_scales_len > 0 && ndim == 2;
    let row_stride_n = if ndim == 2 {
        unsafe { *qt.shape.add(1) as usize }
    } else {
        1
    };

    let raw = checked_alloc(total.max(1) * crate::tensor::dtype_element_size(out_dtype));
    let store = |i: usize, mut v: f64| unsafe {
        if has_ch_scales {
            let k = i / row_stride_n;
            if k < qt.channel_scales_len {
                v *= *qt.channel_scales.add(k) as f64;
            }
        }
        match out_dtype {
            DTYPE_F64 => *(raw as *mut f64).add(i) = v,
            DTYPE_F32 => *(raw as *mut f32).add(i) = v as f32,
            other => crate::fatal::unsupported_dtype("dequantize_as", other),
        }
    };
    let shape = checked_alloc((ndim as usize).max(1) * std::mem::size_of::<i64>()) as *mut i64;
    if ndim > 0 {
        unsafe { std::ptr::copy_nonoverlapping(qt.shape, shape, ndim as usize) };
    }
    let strides = NslTensor::compute_strides(shape, ndim);

    match qt.granularity {
        GRAN_PER_TENSOR => {
            let scale = unsafe { *qt.scale };
            let zp = unsafe { *qt.zero_point };
            for i in 0..total {
                store(i, load_dequant_elem(qt.data, qt.dtype, i, scale, zp));
            }
        }
        GRAN_PER_CHANNEL => {
            let axis = qt.gran_axis as usize;
            let axis_size = unsafe { *qt.shape.add(axis) } as usize;
            let mut inner_size: usize = 1;
            for d in (axis + 1)..(ndim as usize) {
                inner_size *= unsafe { *qt.shape.add(d) } as usize;
            }
            let outer_size = total / (axis_size * inner_size);

            for o in 0..outer_size {
                for ch in 0..axis_size {
                    let scale = unsafe { *qt.scale.add(ch) };
                    let zp = unsafe { *qt.zero_point.add(ch) };
                    for inner in 0..inner_size {
                        let idx = o * axis_size * inner_size + ch * inner_size + inner;
                        store(idx, load_dequant_elem(qt.data, qt.dtype, idx, scale, zp));
                    }
                }
            }
        }
        GRAN_PER_GROUP => {
            let axis = qt.gran_axis as usize;
            let axis_size = unsafe { *qt.shape.add(axis) } as usize;
            let gs = qt.group_size as usize;
            let num_groups = axis_size.div_ceil(gs);
            let mut inner_size: usize = 1;
            for d in (axis + 1)..(ndim as usize) {
                inner_size *= unsafe { *qt.shape.add(d) } as usize;
            }
            let outer_size = total / (axis_size * inner_size);

            let mut scale_idx: usize = 0;
            for o in 0..outer_size {
                for g in 0..num_groups {
                    let start = g * gs;
                    let end = (start + gs).min(axis_size);
                    let scale = unsafe { *qt.scale.add(scale_idx) };
                    let zp = unsafe { *qt.zero_point.add(scale_idx) };

                    for ch in start..end {
                        for inner in 0..inner_size {
                            let idx = o * axis_size * inner_size + ch * inner_size + inner;
                            store(idx, load_dequant_elem(qt.data, qt.dtype, idx, scale, zp));
                        }
                    }
                    scale_idx += 1;
                }
            }
        }
        _ => {
            crate::nsl_log!(
                ERROR,
                "nsl",
                "nsl: unknown quantization granularity {} in dequantize",
                qt.granularity
            );
            std::process::abort();
        }
    }

    let out = Box::new(NslTensor::new(
        raw as *mut c_void,
        shape,
        strides,
        ndim,
        total as i64,
        0,
        out_dtype,
        1,
        0,
    ));
    Box::into_raw(out) as i64
}

// ---------------------------------------------------------------------------
// Fast block-tiled mixed-precision matmul (NO full-matrix temp allocation on CPU)
// ---------------------------------------------------------------------------

/// Look up the `(scale, zp)` for element `(k, n)` of a 2-D `[K, N]` CPU `QuantizedTensor`.
#[inline]
fn scale_zp_2d(qt: &QuantizedTensor, k: usize, n: usize, n_dim: usize) -> (f32, u8) {
    let idx = match qt.granularity {
        GRAN_PER_TENSOR => 0,
        GRAN_PER_CHANNEL => {
            if qt.gran_axis == 0 {
                k
            } else {
                n
            }
        }
        GRAN_PER_GROUP => {
            let gs = qt.group_size.max(1) as usize;
            if qt.gran_axis == 0 {
                k / gs
            } else {
                let num_groups = n_dim.div_ceil(gs);
                k * num_groups + (n / gs)
            }
        }
        _ => 0,
    };
    unsafe { (*qt.scale.add(idx), *qt.zero_point.add(idx)) }
}

/// Block-tiled CPU matmul `x [..., K] @ qw [K, N]` using an 8 KiB stack tile
/// `[TILE_K=32, TILE_N=64]` so weights are NEVER materialized in full precision.
fn matmul_tiled_cpu(x_ptr: i64, qw_ptr: i64) -> i64 {
    const TILE_K: usize = 32;
    const TILE_N: usize = 64;

    let qw = QuantizedTensor::from_ptr_ref(qw_ptr);
    let x_contig = crate::tensor::shape_ops::nsl_tensor_contiguous(x_ptr);
    let x = NslTensor::from_ptr_ref(x_contig);

    let k_dim = unsafe { *qw.shape.add(0) as usize };
    let n_dim = unsafe { *qw.shape.add(1) as usize };
    let m_rows = (x.len as usize) / k_dim.max(1);
    let out_ndim = x.ndim;
    let out_len = m_rows * n_dim;

    let out_shape = checked_alloc((out_ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
    for d in 0..(out_ndim as usize - 1) {
        unsafe { *out_shape.add(d) = *x.shape.add(d) };
    }
    unsafe { *out_shape.add(out_ndim as usize - 1) = n_dim as i64 };
    let out_strides = NslTensor::compute_strides(out_shape, out_ndim);

    let has_ch_scales = !qw.channel_scales.is_null() && qw.channel_scales_len >= k_dim;
    let out_dtype = x.dtype;

    let out_data: *mut c_void = match out_dtype {
        DTYPE_F32 => {
            let out_buf = checked_alloc_zeroed(out_len.max(1) * std::mem::size_of::<f32>()) as *mut f32;
            let x_slice = unsafe { std::slice::from_raw_parts(x.data as *const f32, x.len as usize) };
            let out_slice = unsafe { std::slice::from_raw_parts_mut(out_buf, out_len) };
            let mut w_tile = [0.0_f32; TILE_K * TILE_N];

            let mut k0 = 0;
            while k0 < k_dim {
                let kb = (k_dim - k0).min(TILE_K);
                let mut n0 = 0;
                while n0 < n_dim {
                    let nb = (n_dim - n0).min(TILE_N);
                    // Dequantize just the [kb, nb] tile into L1 stack scratch.
                    for kk in 0..kb {
                        let k = k0 + kk;
                        let ch_s = if has_ch_scales {
                            unsafe { *qw.channel_scales.add(k) as f64 }
                        } else {
                            1.0
                        };
                        let row_base = k * n_dim + n0;
                        let tile_row = kk * nb;
                        for nn in 0..nb {
                            let (scale, zp) = scale_zp_2d(qw, k, n0 + nn, n_dim);
                            let w_val = load_dequant_elem(qw.data, qw.dtype, row_base + nn, scale, zp) * ch_s;
                            w_tile[tile_row + nn] = w_val as f32;
                        }
                    }
                    // Accumulate across all M rows against the hot L1 weight tile.
                    for m in 0..m_rows {
                        let x_row = &x_slice[m * k_dim + k0..m * k_dim + k0 + kb];
                        let y_row = &mut out_slice[m * n_dim + n0..m * n_dim + n0 + nb];
                        for kk in 0..kb {
                            let xv = x_row[kk];
                            let w_row = &w_tile[kk * nb..(kk + 1) * nb];
                            for nn in 0..nb {
                                y_row[nn] += xv * w_row[nn];
                            }
                        }
                    }
                    n0 += TILE_N;
                }
                k0 += TILE_K;
            }
            out_buf as *mut c_void
        }
        DTYPE_F64 => {
            let out_buf = checked_alloc_zeroed(out_len.max(1) * std::mem::size_of::<f64>()) as *mut f64;
            let x_slice = unsafe { std::slice::from_raw_parts(x.data as *const f64, x.len as usize) };
            let out_slice = unsafe { std::slice::from_raw_parts_mut(out_buf, out_len) };
            let mut w_tile = [0.0_f64; TILE_K * TILE_N];

            let mut k0 = 0;
            while k0 < k_dim {
                let kb = (k_dim - k0).min(TILE_K);
                let mut n0 = 0;
                while n0 < n_dim {
                    let nb = (n_dim - n0).min(TILE_N);
                    for kk in 0..kb {
                        let k = k0 + kk;
                        let ch_s = if has_ch_scales {
                            unsafe { *qw.channel_scales.add(k) as f64 }
                        } else {
                            1.0
                        };
                        let row_base = k * n_dim + n0;
                        let tile_row = kk * nb;
                        for nn in 0..nb {
                            let (scale, zp) = scale_zp_2d(qw, k, n0 + nn, n_dim);
                            w_tile[tile_row + nn] =
                                load_dequant_elem(qw.data, qw.dtype, row_base + nn, scale, zp) * ch_s;
                        }
                    }
                    for m in 0..m_rows {
                        let x_row = &x_slice[m * k_dim + k0..m * k_dim + k0 + kb];
                        let y_row = &mut out_slice[m * n_dim + n0..m * n_dim + n0 + nb];
                        for kk in 0..kb {
                            let xv = x_row[kk];
                            let w_row = &w_tile[kk * nb..(kk + 1) * nb];
                            for nn in 0..nb {
                                y_row[nn] += xv * w_row[nn];
                            }
                        }
                    }
                    n0 += TILE_N;
                }
                k0 += TILE_K;
            }
            out_buf as *mut c_void
        }
        other => crate::fatal::unsupported_dtype("nsl_qtensor_matmul_mixed", other),
    };

    crate::tensor::nsl_tensor_free(x_contig);

    let out = Box::new(NslTensor::new(
        out_data,
        out_shape,
        out_strides,
        out_ndim,
        out_len as i64,
        0,
        out_dtype,
        1,
        0,
    ));
    NslTensor::publish(out)
}

/// Mixed-precision matmul: `NslTensor @ QuantizedTensor -> NslTensor`.
///
/// On CPU, executes a block-tiled stack-dequant matmul (zero full-matrix weight
/// materialization). On GPU, keeps the weight packed on device and executes on
/// `x`'s device (Wave 2 attaches fused KIR GPU GEMV/GEMM kernels here).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_matmul_mixed(x_ptr: i64, qw_ptr: i64) -> i64 {
    matmul_mixed_with_flags(x_ptr, qw_ptr, 0)
}

/// Internal entry used by `nsl_tensor_matmul` when the right-hand operand is a
/// packed `QuantizedTensor` (respecting `flags` relinquish semantics and ONNX QDQ tracing).
pub(crate) fn matmul_mixed_with_flags(x_ptr: i64, qw_ptr: i64, flags: u8) -> i64 {
    let qw = QuantizedTensor::from_ptr_ref(qw_ptr);
    if qw.ndim != 2 {
        crate::nsl_log!(
            ERROR,
            "nsl",
            "nsl: nsl_qtensor_matmul_mixed: quantized weight must be 2D, got {}D",
            qw.ndim
        );
        std::process::abort();
    }

    let x = NslTensor::from_ptr_ref(x_ptr);
    let qw_k = unsafe { *qw.shape.add(0) };
    let x_last = if x.ndim > 0 {
        unsafe { *x.shape.add((x.ndim - 1) as usize) }
    } else {
        crate::nsl_log!(ERROR, "nsl", "nsl: nsl_qtensor_matmul_mixed: x must be at least 1D");
        std::process::abort();
    };
    if x_last != qw_k {
        crate::nsl_log!(
            ERROR,
            "nsl",
            "nsl: nsl_qtensor_matmul_mixed: x last dim ({}) != qw dim 0 ({})",
            x_last,
            qw_k
        );
        std::process::abort();
    }

    let deq_dtype = match x.dtype {
        DTYPE_F32 | DTYPE_F64 => x.dtype,
        other => crate::fatal::unsupported_dtype("nsl_qtensor_matmul_mixed", other),
    };

    let result_ptr = if x.device == 0 && qw.device == 0 {
        matmul_tiled_cpu(x_ptr, qw_ptr)
    } else if x.device == 0 && qw.device > 0 {
        // Reconcile to CPU if activations are on CPU and weight is on GPU.
        let host_qw = nsl_qtensor_to_device(qw_ptr, 0);
        let out = matmul_tiled_cpu(x_ptr, host_qw);
        nsl_qtensor_release(host_qw);
        out
    } else {
        // GPU activation path: try fused dequant-in-register KIR GEMV/GEMM directly
        // on device before falling back to transient dequant + cuBLAS matmul.
        #[cfg(feature = "cuda")]
        let gpu_kir = crate::cuda::quant_kernels::try_gpu_qtensor_matmul_mixed(x_ptr, qw_ptr);
        #[cfg(not(feature = "cuda"))]
        let gpu_kir: Option<i64> = None;

        if let Some(out) = gpu_kir {
            out
        } else {
            let deq_cpu = dequantize_as(qw_ptr, deq_dtype);
            let deq_dev = crate::tensor::nsl_tensor_to_device(deq_cpu, x.device as i64);
            crate::tensor::nsl_tensor_free(deq_cpu);
            let out = crate::tensor::nsl_tensor_matmul(x_ptr, deq_dev, 0);
            crate::tensor::nsl_tensor_free(deq_dev);
            out
        }
    };

    #[cfg(feature = "interop")]
    if crate::trace::is_tracing() {
        crate::trace::record_qdq_matmul(x_ptr, qw_ptr, result_ptr);
    }

    if crate::tensor::fbip_flags::relinquish_a(flags) {
        crate::tensor::nsl_tensor_free(x_ptr);
    }
    if crate::tensor::fbip_flags::relinquish_b(flags) {
        nsl_qtensor_release(qw_ptr);
    }

    result_ptr
}

/// Row-only dequantizing embedding lookup over a packed 2-D `[vocab, dim]` `QuantizedTensor`.
/// Never materializes the full embedding table.
pub(crate) fn qtensor_embedding_lookup(table_ptr: i64, indices_ptr: i64) -> i64 {
    let qt_orig = QuantizedTensor::from_ptr_ref(table_ptr);
    if qt_orig.ndim != 2 {
        crate::nsl_log!(
            ERROR,
            "nsl",
            "nsl: embedding_lookup requires 2D quantized table (got {}D)",
            qt_orig.ndim
        );
        std::process::abort();
    }
    let orig_device = qt_orig.device;
    let (host_qt, owned_host_qt) = if orig_device != 0 {
        (nsl_qtensor_to_device(table_ptr, 0), true)
    } else {
        (table_ptr, false)
    };
    let qt = QuantizedTensor::from_ptr_ref(host_qt);
    let vocab = unsafe { *qt.shape.add(0) as usize };
    let dim = unsafe { *qt.shape.add(1) as usize };
    let has_ch_scales = !qt.channel_scales.is_null() && qt.channel_scales_len >= vocab;

    let idx_orig = NslTensor::from_ptr_ref(indices_ptr);
    let (host_idx_ptr, owned_host_idx) = if idx_orig.device != 0 {
        (crate::tensor::nsl_tensor_to_device(indices_ptr, 0), true)
    } else {
        (crate::tensor::shape_ops::nsl_tensor_contiguous(indices_ptr), true)
    };
    let idx_t = NslTensor::from_ptr_ref(host_idx_ptr);
    let num_ids = idx_t.len as usize;

    // Output shape: [...indices.shape, dim]
    let out_ndim = idx_t.ndim + 1;
    let out_shape = checked_alloc((out_ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
    for d in 0..idx_t.ndim as usize {
        unsafe { *out_shape.add(d) = *idx_t.shape.add(d) };
    }
    unsafe { *out_shape.add(idx_t.ndim as usize) = dim as i64 };
    let out_strides = NslTensor::compute_strides(out_shape, out_ndim);
    let out_len = num_ids * dim;
    let out_buf = checked_alloc(out_len.max(1) * std::mem::size_of::<f32>()) as *mut f32;

    for i in 0..num_ids {
        let token_id = idx_t.read_index(i);
        if token_id < 0 || (token_id as usize) >= vocab {
            crate::nsl_log!(
                ERROR,
                "nsl",
                "nsl: quantized embedding_lookup index {} out of bounds for vocab {}",
                token_id,
                vocab
            );
            std::process::abort();
        }
        let row = token_id as usize;
        let ch_s = if has_ch_scales {
            unsafe { *qt.channel_scales.add(row) as f64 }
        } else {
            1.0
        };
        let row_base = row * dim;
        let out_base = i * dim;
        for c in 0..dim {
            let (scale, zp) = scale_zp_2d(qt, row, c, dim);
            let val = load_dequant_elem(qt.data, qt.dtype, row_base + c, scale, zp) * ch_s;
            unsafe { *out_buf.add(out_base + c) = val as f32 };
        }
    }

    if owned_host_idx {
        crate::tensor::nsl_tensor_free(host_idx_ptr);
    }
    if owned_host_qt {
        nsl_qtensor_release(host_qt);
    }

    let cpu_out = NslTensor::publish(Box::new(NslTensor::new(
        out_buf as *mut c_void,
        out_shape,
        out_strides,
        out_ndim,
        out_len as i64,
        0,
        DTYPE_F32,
        1,
        0,
    )));

    if orig_device != 0 {
        let dev_out = crate::tensor::nsl_tensor_to_device(cpu_out, orig_device as i64);
        crate::tensor::nsl_tensor_free(cpu_out);
        dev_out
    } else {
        cpu_out
    }
}

// ---------------------------------------------------------------------------
// Query helpers
// ---------------------------------------------------------------------------

/// Return the dtype of a QuantizedTensor (0 = INT8, 1 = INT4, 2 = FP8_E4M3, 3 = AWQ4).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_dtype(qtensor_ptr: i64) -> i64 {
    QuantizedTensor::from_ptr_ref(qtensor_ptr).dtype
}

/// Return the shape of a QuantizedTensor as a 1-D NslTensor of f64 values.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_shape(qtensor_ptr: i64) -> i64 {
    let qt = QuantizedTensor::from_ptr_ref(qtensor_ptr);
    let ndim = qt.ndim as usize;

    let data = checked_alloc(ndim.max(1) * std::mem::size_of::<f64>()) as *mut f64;
    for i in 0..ndim {
        unsafe { *data.add(i) = *qt.shape.add(i) as f64 };
    }

    let shape = checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
    unsafe { *shape = qt.ndim };
    let strides = checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
    unsafe { *strides = 1 };

    let out = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        1,
        qt.ndim,
        0,
        0,
        1,
        0,
    ));
    Box::into_raw(out) as i64
}

/// The refusal for a per-channel or per-group request whose axis the tensor does not have.
pub(crate) fn granularity_axis_error(granularity: i64, ndim: i64, axis: i64) -> Option<String> {
    if granularity == GRAN_PER_TENSOR || (axis >= 0 && axis < ndim) {
        return None;
    }
    Some(format!("quantize: axis {axis} is out of range for a {ndim}-D tensor"))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod granularity_axis_tests {
    use super::*;

    #[test]
    fn a_scalar_has_no_axis_to_quantize_along() {
        for gran in [GRAN_PER_CHANNEL, GRAN_PER_GROUP] {
            let msg = granularity_axis_error(gran, 0, 0).expect("a 0-D tensor has no axis 0");
            assert!(msg.contains("axis 0 is out of range for a 0-D tensor"), "{msg}");
        }
        assert_eq!(granularity_axis_error(GRAN_PER_TENSOR, 0, 0), None);
    }

    #[test]
    fn the_axis_must_lie_inside_the_rank() {
        assert_eq!(granularity_axis_error(GRAN_PER_CHANNEL, 2, 0), None);
        assert_eq!(granularity_axis_error(GRAN_PER_CHANNEL, 2, 1), None);
        assert!(granularity_axis_error(GRAN_PER_CHANNEL, 2, 2).is_some());
        assert!(granularity_axis_error(GRAN_PER_GROUP, 2, -1).is_some());
    }
}

#[cfg(test)]
mod scale_zero_point_tests {
    use super::{compute_scale_zp, dequantize_val, quantize_val};

    fn worst_error(values: &[f64], qmin: f64, qmax: f64) -> (f64, f64) {
        let (scale, zp) = compute_scale_zp(values, qmin, qmax);
        let worst = values
            .iter()
            .map(|&x| (dequantize_val(quantize_val(x, scale, zp, qmin, qmax), scale, zp) - x).abs())
            .fold(0.0, f64::max);
        (worst, f64::from(scale))
    }

    #[test]
    fn a_group_that_excludes_zero_round_trips_within_half_a_step() {
        let gains: Vec<f64> = (0..15).map(|i| 0.90 + 0.01 * f64::from(i)).collect();
        let negatives: Vec<f64> = gains.iter().map(|g| -g).collect();
        let mixed: Vec<f64> = (0..15).map(|i| -0.7 + 0.1 * f64::from(i)).collect();
        for (name, values) in [("positive", &gains), ("negative", &negatives), ("mixed", &mixed)] {
            for (bits, qmax) in [(8, 255.0), (4, 15.0)] {
                let (worst, scale) = worst_error(values, 0.0, qmax);
                assert!(
                    worst <= 0.5 * scale * 1.0001,
                    "{name}, int{bits}: worst error {worst} exceeds half a step ({})",
                    0.5 * scale
                );
            }
        }
    }

    #[test]
    fn zero_always_decodes_to_exactly_zero() {
        for values in [vec![0.9, 1.04], vec![-3.0, -0.5], vec![-1.0, 2.0], vec![0.0, 0.0]] {
            let (scale, zp) = compute_scale_zp(&values, 0.0, 255.0);
            let decoded = dequantize_val(quantize_val(0.0, scale, zp, 0.0, 255.0), scale, zp);
            assert_eq!(decoded, 0.0, "values {values:?}");
        }
    }

    #[test]
    fn a_constant_group_round_trips() {
        for constant in [1.0, -2.5, 0.0, 1e-3] {
            let values = [constant; 8];
            let (worst, scale) = worst_error(&values, 0.0, 255.0);
            assert!(worst <= 0.5 * scale * 1.0001 + 1e-9, "constant {constant}: error {worst}");
        }
    }
}

#[cfg(test)]
mod logical_order_tests {
    use super::*;

    fn f32_tensor(shape: &[i64], vals: &[f32]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(shape, DTYPE_F32);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in vals.iter().enumerate() {
            unsafe { *t.data_f32().add(i) = *v };
        }
        ptr
    }

    fn host_f32(ptr: i64) -> Vec<f32> {
        let t = NslTensor::from_ptr(ptr);
        (0..t.len as usize).map(|i| unsafe { *t.data_f32().add(i) }).collect()
    }

    #[test]
    fn a_transposed_view_is_read_through_its_strides() {
        let base = f32_tensor(&[2, 3], &[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]);
        let view = crate::tensor::shape_ops::nsl_tensor_transpose(base, 0, 1);
        assert!(!NslTensor::from_ptr(view).strides_are_row_major(), "fixture must be a strided view");
        assert_eq!(logical_values_f64(view), vec![-2.5, 0.5, -1.5, 1.5, -0.5, 2.5]);
        crate::tensor::nsl_tensor_free(view);
        crate::tensor::nsl_tensor_free(base);
    }

    #[test]
    fn quantizing_a_transposed_view_round_trips_the_view() {
        let base = f32_tensor(&[2, 3], &[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]);
        let view = crate::tensor::shape_ops::nsl_tensor_transpose(base, 0, 1);
        let expected = [-2.5_f32, 0.5, -1.5, 1.5, -0.5, 2.5];
        let half_step = 0.5 * 5.0 / 255.0;
        for (dtype, tol) in [(DTYPE_INT8, half_step), (DTYPE_INT4, 0.5 * 5.0 / 15.0)] {
            for (gran, axis, gs) in [(GRAN_PER_TENSOR, 0, 0), (GRAN_PER_CHANNEL, 1, 0), (GRAN_PER_GROUP, 0, 2)] {
                let q = nsl_qtensor_quantize(view, dtype, gran, axis, gs);
                let d = nsl_qtensor_dequantize(q);
                let got = host_f32(d);
                assert_eq!(unsafe { *NslTensor::from_ptr(d).shape }, 3, "shape is the view's");
                for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
                    assert!(
                        (g - e).abs() <= tol * 1.001,
                        "dtype {dtype} gran {gran}: element {i} is {g}, the view holds {e}"
                    );
                }
                nsl_qtensor_release(q);
                crate::tensor::nsl_tensor_free(d);
            }
        }
        crate::tensor::nsl_tensor_free(view);
        crate::tensor::nsl_tensor_free(base);
    }

    #[test]
    fn fp8_e4m3_and_e5m2_and_e2m1_codecs_are_exact() {
        // Known exact bit patterns from OCP FP8 spec
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0xB8), -1.0);
        assert_eq!(e4m3_to_f32(0x3C), 1.5);
        assert_eq!(e4m3_to_f32(0xC4), -3.0);
        assert_eq!(e4m3_to_f32(0x08), 0.015625);
        assert_eq!(e4m3_to_f32(0x01), 0.001953125);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert!(e4m3_to_f32(0x7F).is_nan());
        for code in 0u8..=255 {
            let v = e4m3_to_f32(code);
            if v.is_nan() {
                assert_eq!(f32_to_e4m3(v), 0x7F);
            } else {
                assert_eq!(f32_to_e4m3(v), code, "E4M3 round-trip mismatch at code {code:#x}");
            }
        }
        assert_eq!(f32_to_e4m3(1000.0), 0x7E);
        assert_eq!(f32_to_e4m3(-1000.0), 0xFE);

        // E5M2 exact bit patterns
        assert_eq!(e5m2_to_f32(0x3C), 1.0);
        assert_eq!(e5m2_to_f32(0xC0), -2.0);
        assert_eq!(e5m2_to_f32(0x7B), 57344.0);
        assert!(e5m2_to_f32(0x7C).is_infinite());
        assert!(e5m2_to_f32(0x7D).is_nan());
        assert_eq!(f32_to_e5m2(1.5), 0x3E);
        assert_eq!(f32_to_e5m2(57344.0), 0x7B);

        // E2M1 exact 16-level table
        for code in 0u8..16 {
            let v = e2m1_to_f32(code);
            assert_eq!(f32_to_e2m1(v), code, "E2M1 round-trip mismatch at code {code:#x}");
        }
        // RNE tie checks: 0.25 -> 0, 0.75 -> 2, 1.25 -> 2, 2.5 -> 4, 5.0 -> 6
        assert_eq!(f32_to_e2m1(0.25), 0);
        assert_eq!(f32_to_e2m1(0.75), 2);
        assert_eq!(f32_to_e2m1(1.25), 2);
        assert_eq!(f32_to_e2m1(2.5), 4);
        assert_eq!(f32_to_e2m1(5.0), 6);
    }

    #[test]
    fn tiled_cpu_matmul_matches_dequant_reference_across_dtypes_and_granularities() {
        let m = 5usize;
        let k = 70usize; // crosses TILE_K=32 twice + partial tail
        let n = 135usize; // crosses TILE_N=64 twice + partial tail
        let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
        let w_vals: Vec<f32> = (0..k * n).map(|i| ((i as f32 * 0.07).cos()) * 1.2).collect();
        let x = f32_tensor(&[m as i64, k as i64], &x_vals);
        let w = f32_tensor(&[k as i64, n as i64], &w_vals);

        for dtype in [DTYPE_INT8, DTYPE_INT4, DTYPE_FP8_E4M3] {
            for (gran, axis, gs) in [
                (GRAN_PER_TENSOR, 0, 0),
                (GRAN_PER_CHANNEL, 0, 0),
                (GRAN_PER_CHANNEL, 1, 0),
                (GRAN_PER_GROUP, 0, 16),
                (GRAN_PER_GROUP, 1, 32),
            ] {
                let qw = nsl_qtensor_quantize(w, dtype, gran, axis, gs);
                assert!(is_qtensor(qw));
                // Verify packed memory savings: INT4 is >6x smaller than FP32 for per-tensor/channel
                let packed = nsl_qtensor_memory_bytes(qw) as usize;
                let fp32_bytes = k * n * 4;
                if dtype == DTYPE_INT4 && gran == GRAN_PER_TENSOR {
                    assert!(packed < fp32_bytes / 6, "INT4 packed={packed} vs fp32={fp32_bytes}");
                }

                let tiled = nsl_qtensor_matmul_mixed(x, qw);
                let deq = nsl_qtensor_dequantize(qw);
                let ref_out = crate::tensor::nsl_tensor_matmul(x, deq, 0);

                let got = host_f32(tiled);
                let want = host_f32(ref_out);
                assert_eq!(got.len(), want.len());
                for (i, (&g, &r)) in got.iter().zip(want.iter()).enumerate() {
                    assert!(
                        (g - r).abs() <= 1e-4,
                        "dtype={dtype} gran={gran} axis={axis}: mismatch at {i}: tiled={g} ref={r}"
                    );
                }

                crate::tensor::nsl_tensor_free(tiled);
                crate::tensor::nsl_tensor_free(deq);
                crate::tensor::nsl_tensor_free(ref_out);
                nsl_qtensor_release(qw);
            }
        }
        crate::tensor::nsl_tensor_free(x);
        crate::tensor::nsl_tensor_free(w);
    }

    #[test]
    fn packed_embedding_lookup_matches_dequantized_table() {
        let vocab = 16usize;
        let dim = 12usize;
        let emb_vals: Vec<f32> = (0..vocab * dim).map(|i| (i as f32) * 0.05 - 2.0).collect();
        let emb = f32_tensor(&[vocab as i64, dim as i64], &emb_vals);
        let ids = f32_tensor(&[2, 3], &[0.0, 5.0, 15.0, 3.0, 1.0, 12.0]);

        for dtype in [DTYPE_INT8, DTYPE_INT4, DTYPE_FP8_E4M3] {
            let qemb = nsl_qtensor_quantize(emb, dtype, GRAN_PER_CHANNEL, 0, 0);
            let got_ptr = qtensor_embedding_lookup(qemb, ids);
            let deq = nsl_qtensor_dequantize(qemb);
            let want_ptr = crate::tensor::nsl_tensor_embedding_lookup(deq, ids);

            assert_eq!(host_f32(got_ptr), host_f32(want_ptr));

            crate::tensor::nsl_tensor_free(got_ptr);
            crate::tensor::nsl_tensor_free(want_ptr);
            crate::tensor::nsl_tensor_free(deq);
            nsl_qtensor_release(qemb);
        }
        crate::tensor::nsl_tensor_free(ids);
        crate::tensor::nsl_tensor_free(emb);
    }

    #[test]
    fn fake_quant_all_five_modes_and_ste_backward_work() {
        // Test values spanning negative, zero, active ternary zone, and saturated outlier
        let vals = [-2.0_f32, -0.4, -0.05, 0.0, 0.05, 0.4, 0.9, 2.0];
        let x = f32_tensor(&[2, 4], &vals);
        let dy = f32_tensor(&[2, 4], &[1.0; 8]);

        // 1. BitNet 1.58-bit ternary: gamma = mean(|x|) = (2+0.4+0.05+0+0.05+0.4+0.9+2)/8 = 0.725
        //    Values must decode strictly to {-gamma, 0, +gamma}.
        let gamma = vals.iter().map(|v| v.abs()).sum::<f32>() / (vals.len() as f32);
        let y_t = nsl_tensor_fake_quant(x, FakeQuantMode::Ternary158 as i64, 0, 1);
        let got_t = host_f32(y_t);
        for &v in &got_t {
            let near_neg = (v + gamma).abs() < 1e-5;
            let near_zero = v.abs() < 1e-5;
            let near_pos = (v - gamma).abs() < 1e-5;
            assert!(near_neg || near_zero || near_pos, "ternary value {v} not in {{-γ, 0, +γ}} (γ={gamma})");
        }
        // Check clipped STE backward: |x| > 1.5*gamma (i.e. ±2.0 > 1.0875) -> grad = 0;
        // inside [-1.0875, +1.0875] -> grad = dy = 1.0!
        let dx_clip = nsl_tensor_fake_quant_backward(dy, x, FakeQuantMode::Ternary158 as i64, 0, 1);
        let got_clip = host_f32(dx_clip);
        assert_eq!(got_clip, vec![0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]);

        // Unclipped STE backward: identity dy everywhere!
        let dx_unclip = nsl_tensor_fake_quant_backward(dy, x, FakeQuantMode::Ternary158 as i64, 0, 0);
        assert_eq!(host_f32(dx_unclip), vec![1.0; 8]);

        // 2. INT8, INT4, FP8_E4M3, FP4_E2M1 per-group(4) forward + STE backward
        for (mode, max_tol) in [
            (FakeQuantMode::Int8 as i64, 0.02_f32),
            (FakeQuantMode::Int4 as i64, 0.25_f32),
            (FakeQuantMode::Fp8E4m3 as i64, 0.15_f32),
            (FakeQuantMode::Fp4E2m1 as i64, 0.40_f32),
        ] {
            let y = nsl_tensor_fake_quant(x, mode, 4, 1);
            let gy = host_f32(y);
            assert_eq!(gy.len(), 8);
            for (g, orig) in gy.iter().zip(vals.iter()) {
                assert!(
                    (g - orig).abs() <= max_tol,
                    "mode={mode}: fake_quant({orig}) = {g} exceeds tol {max_tol}"
                );
            }
            let dx = nsl_tensor_fake_quant_backward(dy, x, mode, 4, 1);
            let gdx = host_f32(dx);
            assert_eq!(gdx, vec![1.0; 8], "mode={mode} inside amax range passes full STE grad");
            crate::tensor::nsl_tensor_free(y);
            crate::tensor::nsl_tensor_free(dx);
        }

        crate::tensor::nsl_tensor_free(y_t);
        crate::tensor::nsl_tensor_free(dx_clip);
        crate::tensor::nsl_tensor_free(dx_unclip);
        crate::tensor::nsl_tensor_free(dy);
        crate::tensor::nsl_tensor_free(x);
    }
}

// ---------------------------------------------------------------------------
// QAT / STE fake quantization (`nsl_tensor_fake_quant` & `_backward`)
// ---------------------------------------------------------------------------

/// Quantization-Aware Training (QAT) fake-quantization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i64)]
pub enum FakeQuantMode {
    /// Symmetric per-group INT8 (`[-127, 127]`).
    Int8 = 0,
    /// Symmetric per-group INT4 (`[-7, 7]`).
    Int4 = 1,
    /// BitNet b1.58 ternary absmean quantization (`{-γ, 0, +γ}`, `γ = mean(|x|)`).
    Ternary158 = 2,
    /// Symmetric per-group OCP FP8 E4M3fn (`±448.0`).
    Fp8E4m3 = 3,
    /// Symmetric per-group OCP FP4 E2M1 (`±6.0`).
    Fp4E2m1 = 4,
}

impl FakeQuantMode {
    pub fn from_code(code: i64) -> Option<Self> {
        match code {
            0 => Some(FakeQuantMode::Int8),
            1 => Some(FakeQuantMode::Int4),
            2 => Some(FakeQuantMode::Ternary158),
            3 => Some(FakeQuantMode::Fp8E4m3),
            4 => Some(FakeQuantMode::Fp4E2m1),
            _ => None,
        }
    }
}

/// Group scale and STE clipping bound for `vals` under `mode`.
fn fake_quant_group_stats(vals: &[f64], mode: FakeQuantMode) -> (f64, f64) {
    match mode {
        FakeQuantMode::Ternary158 => {
            let absmean = if vals.is_empty() {
                1.0
            } else {
                vals.iter().map(|v| v.abs()).sum::<f64>() / (vals.len() as f64)
            };
            let gamma = absmean.max(1e-8);
            // Active rounding zone for clip(round(x / gamma), -1, +1) is [-1.5*gamma, +1.5*gamma].
            (gamma, 1.5 * gamma)
        }
        FakeQuantMode::Int8 => {
            let amax = vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let scale = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
            (scale, amax.max(1e-12))
        }
        FakeQuantMode::Int4 => {
            let amax = vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let scale = if amax > 1e-12 { amax / 7.0 } else { 1.0 };
            (scale, amax.max(1e-12))
        }
        FakeQuantMode::Fp8E4m3 => {
            let amax = vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let scale = if amax > 1e-12 { amax / FP8_E4M3_MAX } else { 1.0 };
            (scale, amax.max(1e-12))
        }
        FakeQuantMode::Fp4E2m1 => {
            let amax = vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let scale = if amax > 1e-12 { amax / 6.0 } else { 1.0 };
            (scale, amax.max(1e-12))
        }
    }
}

#[inline]
fn fake_quant_scalar(v: f64, scale: f64, mode: FakeQuantMode) -> f64 {
    match mode {
        FakeQuantMode::Int8 => (v / scale).round().clamp(-127.0, 127.0) * scale,
        FakeQuantMode::Int4 => (v / scale).round().clamp(-7.0, 7.0) * scale,
        FakeQuantMode::Ternary158 => (v / scale).round().clamp(-1.0, 1.0) * scale,
        FakeQuantMode::Fp8E4m3 => (e4m3_to_f32(f32_to_e4m3((v / scale) as f32)) as f64) * scale,
        FakeQuantMode::Fp4E2m1 => (e2m1_to_f32(f32_to_e2m1((v / scale) as f32)) as f64) * scale,
    }
}

fn alloc_output_like_cpu(template: &NslTensor, vals: &[f64]) -> i64 {
    let ndim = template.ndim;
    let len = template.len as usize;
    let dtype = template.dtype;
    let shape = NslTensor::copy_shape(template.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let data_ptr: *mut c_void = match dtype {
        DTYPE_F32 => {
            let buf = checked_alloc(len.max(1) * std::mem::size_of::<f32>()) as *mut f32;
            for (i, &v) in vals.iter().enumerate().take(len) {
                unsafe { *buf.add(i) = v as f32 };
            }
            buf as *mut c_void
        }
        DTYPE_F64 => {
            let buf = checked_alloc(len.max(1) * std::mem::size_of::<f64>()) as *mut f64;
            for (i, &v) in vals.iter().enumerate().take(len) {
                unsafe { *buf.add(i) = v };
            }
            buf as *mut c_void
        }
        other => crate::fatal::unsupported_dtype("nsl_tensor_fake_quant", other),
    };
    NslTensor::publish(Box::new(NslTensor::new(
        data_ptr, shape, strides, ndim, template.len, 0, dtype, 1, 0,
    )))
}

/// Differentiable fake quantization for Quantization-Aware Training (QAT).
///
/// - `mode`: `0 = Int8`, `1 = Int4`, `2 = Ternary158` (BitNet b1.58), `3 = Fp8E4m3`, `4 = Fp4E2m1`.
/// - `group_size`: elements per quantization group (`<= 0` means per-tensor).
/// - `clip_grad`: recorded for the paired STE backward (`1` = clip saturated grads, `0` = identity STE).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_fake_quant(
    x_ptr: i64,
    mode: i64,
    group_size: i64,
    _clip_grad: i64,
) -> i64 {
    let Some(fq_mode) = FakeQuantMode::from_code(mode) else {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "nsl_tensor_fake_quant: unknown mode {mode} \
                 (expected 0=int8, 1=int4, 2=ternary158, 3=fp8_e4m3, 4=fp4_e2m1)"
            ),
        );
    };

    #[cfg(feature = "cuda")]
    if let Some(gpu_out) = crate::cuda::quant_kernels::try_gpu_fake_quant(x_ptr, fq_mode, group_size) {
        return gpu_out;
    }

    let x_orig = NslTensor::from_ptr_ref(x_ptr);
    let orig_device = x_orig.device;
    let src = logical_values_f64(x_ptr);
    let len = src.len();
    let gs = if group_size <= 0 { len.max(1) } else { group_size as usize };

    let mut out = vec![0.0_f64; len];
    let mut start = 0;
    while start < len {
        let end = (start + gs).min(len);
        let (scale, _) = fake_quant_group_stats(&src[start..end], fq_mode);
        for i in start..end {
            out[i] = fake_quant_scalar(src[i], scale, fq_mode);
        }
        start = end;
    }

    let cpu_out = alloc_output_like_cpu(x_orig, &out);
    if orig_device != 0 {
        // Wave 2B swaps in the KIR GPU `fake_quant` kernel directly on device.
        let dev_out = crate::tensor::nsl_tensor_to_device(cpu_out, orig_device as i64);
        crate::tensor::nsl_tensor_free(cpu_out);
        dev_out
    } else {
        cpu_out
    }
}

/// Straight-Through Estimator (STE) backward for [`nsl_tensor_fake_quant`].
///
/// - When `clip_grad == 0`: exact identity STE (`dx = dy`).
/// - When `clip_grad != 0`: masks `dx = 0` wherever `|x| > group_clip_bound` (for
///   BitNet `Ternary158`, `1.5 * absmean(group)`; for symmetric INT/FP modes,
///   `amax(group)` or non-finite values) and passes `dx = dy` inside the active range.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_fake_quant_backward(
    dy_ptr: i64,
    x_ptr: i64,
    mode: i64,
    group_size: i64,
    clip_grad: i64,
) -> i64 {
    let Some(fq_mode) = FakeQuantMode::from_code(mode) else {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!("nsl_tensor_fake_quant_backward: unknown mode {mode}"),
        );
    };

    if clip_grad == 0 {
        return crate::tensor::nsl_tensor_clone(dy_ptr);
    }

    #[cfg(feature = "cuda")]
    if let Some(gpu_out) = crate::cuda::quant_kernels::try_gpu_fake_quant_backward(
        dy_ptr, x_ptr, fq_mode, group_size, clip_grad,
    ) {
        return gpu_out;
    }

    let dy_orig = NslTensor::from_ptr_ref(dy_ptr);
    let orig_device = dy_orig.device;
    let dy_vals = logical_values_f64(dy_ptr);
    let x_vals = logical_values_f64(x_ptr);
    let len = dy_vals.len().min(x_vals.len());
    let gs = if group_size <= 0 { len.max(1) } else { group_size as usize };

    let mut dx = vec![0.0_f64; len];
    let mut start = 0;
    while start < len {
        let end = (start + gs).min(len);
        let (_, clip_bound) = fake_quant_group_stats(&x_vals[start..end], fq_mode);
        let tol = clip_bound * (1.0 + 1e-6);
        for i in start..end {
            let xv = x_vals[i];
            if xv.is_finite() && xv.abs() <= tol {
                dx[i] = dy_vals[i];
            } else {
                dx[i] = 0.0;
            }
        }
        start = end;
    }

    let cpu_out = alloc_output_like_cpu(dy_orig, &dx);
    if orig_device != 0 {
        let dev_out = crate::tensor::nsl_tensor_to_device(cpu_out, orig_device as i64);
        crate::tensor::nsl_tensor_free(cpu_out);
        dev_out
    } else {
        cpu_out
    }
}
