//! f16 and bf16 on the host.
//!
//! An element-by-element kernel computes each element in f32 and rounds it.
//! Every other kernel runs through [`in_f32`]: its operands are widened to
//! f32, its f32 form computes, and the result is rounded once. PyTorch does
//! the same on the CPU. Nothing is ever added up in f16 or bf16.

use super::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, nsl_tensor_free,
    NslTensor, DTYPE_BF16, DTYPE_F32, DTYPE_FP16,
};
use crate::autodiff::TapePause;
use crate::memory::checked_alloc;
use crate::tensor::precision_cast::convert_untaped;

/// Whether `dtype` is f16 or bf16.
pub(crate) fn is_half(dtype: u16) -> bool {
    matches!(dtype, DTYPE_FP16 | DTYPE_BF16)
}

/// The dtype of `ptr` when it is an f16 or bf16 tensor in host memory. A
/// device tensor is left to the device's kernels; 0 is no tensor.
pub(crate) fn host_half(ptr: i64) -> Option<u16> {
    if ptr == 0 {
        return None;
    }
    let t = NslTensor::from_ptr_ref(ptr);
    (t.device == 0 && is_half(t.dtype)).then_some(t.dtype)
}

/// The dtype of the operands when every one given (a 0 handle is not) is a
/// host tensor of the same half dtype. Anything else takes the caller's own
/// path, which refuses a mix of dtypes.
pub(crate) fn all_half<const N: usize>(operands: [i64; N]) -> Option<u16> {
    let mut found = None;
    for p in operands.into_iter().filter(|&p| p != 0) {
        let dtype = host_half(p)?;
        if found.replace(dtype).is_some_and(|other| other != dtype) {
            return None;
        }
    }
    found
}

/// A new host tensor of `dtype` (f16 or bf16) with `like`'s shape and every
/// element `value`.
pub(crate) fn filled(like: &NslTensor, dtype: u16, value: f64) -> i64 {
    let element = bits(value, dtype);
    let (ndim, len) = (like.ndim, like.len as usize);
    let shape = NslTensor::copy_shape(like.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let data = checked_alloc(len * std::mem::size_of::<u16>()) as *mut u16;
    for i in 0..len {
        // SAFETY: the new buffer holds `len` elements.
        unsafe { data.add(i).write(element) };
    }
    NslTensor::publish(Box::new(NslTensor::new(
        data as *mut std::ffi::c_void,
        shape,
        strides,
        ndim,
        like.len,
        0,
        dtype,
        1,
        0,
    )))
}

/// The bits of `v` rounded into `dtype` (f16 or bf16).
pub(crate) fn bits(v: f64, dtype: u16) -> u16 {
    let v = round_scalar(v, dtype) as f32;
    if dtype == DTYPE_FP16 {
        f32_to_f16_bits(v)
    } else {
        f32_to_bf16_bits(v)
    }
}

/// The value of an element of `dtype` (f16 or bf16).
pub(crate) fn value(element: u16, dtype: u16) -> f32 {
    if dtype == DTYPE_FP16 {
        f16_bits_to_f32(element)
    } else {
        bf16_bits_to_f32(element)
    }
}

/// `v` as a tensor of `dtype` holds it: unchanged unless `dtype` is f16 or
/// bf16. PyTorch wraps the number of `t + s`, `t - s`, `t ** s`, `t % s` and
/// of clamp bounds in the tensor's dtype before it computes.
pub(crate) fn round_scalar(v: f64, dtype: u16) -> f64 {
    match dtype {
        DTYPE_FP16 => half::f16::from_f64(v).to_f64(),
        DTYPE_BF16 => half::bf16::from_f64(v).to_f64(),
        _ => v,
    }
}

/// An owned, row-major copy of `ptr` in `dtype`, recorded nowhere.
fn converted(ptr: i64, dtype: u16) -> i64 {
    let _untaped = TapePause::new();
    convert_untaped(ptr, dtype)
}

/// An owned f32 copy of the host tensor `ptr`.
pub(crate) fn widen(ptr: i64) -> i64 {
    // A trace does not see the copy. (`narrow`'s result is one it does see.)
    #[cfg(feature = "interop-onnx")]
    let _untraced = crate::trace::TracePause::new();
    converted(ptr, DTYPE_F32)
}

/// `wide` rounded once into `dtype`. Consumes `wide`.
pub(crate) fn narrow(wide: i64, dtype: u16) -> i64 {
    let out = converted(wide, dtype);
    nsl_tensor_free(wide);
    out
}

/// What `run` does is recorded neither on the tape nor in a trace.
pub(crate) fn unrecorded<R>(run: impl FnOnce() -> R) -> R {
    let _untaped = TapePause::new();
    #[cfg(feature = "interop-onnx")]
    let _untraced = crate::trace::TracePause::new();
    run()
}

/// Runs `op` on f32 copies of `operands` (a 0 handle stays 0) and gives the
/// f32 tensor it returns, recording nothing. The caller owns the result.
pub(crate) fn with_f32<const N: usize>(operands: [i64; N], op: impl FnOnce([i64; N]) -> i64) -> i64 {
    unrecorded(|| {
        let wide = operands.map(|p| if p == 0 { 0 } else { widen(p) });
        let out = op(wide);
        for p in wide {
            nsl_tensor_free(p);
        }
        out
    })
}

/// The op `op` on half operands: [`with_f32`], then one rounding into
/// `dtype`. The caller records the result as this op's own.
pub(crate) fn in_f32<const N: usize>(
    dtype: u16,
    operands: [i64; N],
    op: impl FnOnce([i64; N]) -> i64,
) -> i64 {
    narrow(with_f32(operands, op), dtype)
}

/// f32 copies of the operands of an f16 or bf16 op whose own code runs the
/// f32 kernel: it computes from [`Widened::new`]'s handles, rounds what it
/// computed with [`Widened::narrow`] and records the op on the caller's
/// tensors. For any other dtype the handles are the caller's and `narrow`
/// changes nothing. The first operand decides; the caller has refused a mix
/// of dtypes.
pub(crate) struct Widened {
    dtype: Option<u16>,
    copies: Vec<i64>,
}

impl Widened {
    pub(crate) fn new<const N: usize>(operands: [i64; N]) -> ([i64; N], Self) {
        let dtype = operands.first().and_then(|&p| host_half(p));
        let mut copies = Vec::new();
        let used = operands.map(|p| {
            if dtype.is_none() || p == 0 {
                return p;
            }
            let wide = widen(p);
            copies.push(wide);
            wide
        });
        (used, Widened { dtype, copies })
    }

    /// `out`, an f32 result, rounded once into the operands' dtype. Consumes
    /// `out`.
    pub(crate) fn narrow(&self, out: i64) -> i64 {
        match self.dtype {
            Some(dtype) => narrow(out, dtype),
            None => out,
        }
    }
}

impl Drop for Widened {
    fn drop(&mut self) {
        for &p in &self.copies {
            nsl_tensor_free(p);
        }
    }
}
