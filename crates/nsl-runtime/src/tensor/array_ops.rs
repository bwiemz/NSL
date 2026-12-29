//! Array operations a NumPy or PyTorch user expects: exact comparisons with
//! broadcasting, floor division, remainder and power, rounding, `min` / `max` /
//! `argmin` / `argmax` with their gradients, tensors built from lists,
//! `full_like`, `one_hot`, seeded random integers, `eye` and `linspace`.
//!
//! Everything here computes on the host. A device operand is copied down and
//! the result copied back up, with the tape paused, so these ops are slower on
//! a GPU than a kernel would be but give the same values.

use std::ffi::c_void;

use crate::autodiff::{self, TapeOp, TapePause};
use crate::cpu::BroadcastPlan;
use crate::elementwise::{self, CHEAP};
use crate::deterministic_ops::{
    nsl_tensor_reduce_mean_deterministic, nsl_tensor_reduce_sum_deterministic,
};
use crate::list::{NslList, nsl_list_free, nsl_list_new, nsl_list_push};
use crate::memory::{checked_alloc, checked_alloc_zeroed};

use super::creation::constant;
use super::extreme::{self, Nan};
use super::halfprec;
use super::{
    DTYPE_BF16, DTYPE_F32, DTYPE_F64, DTYPE_FP16, DTYPE_I32, NslTensor, dtype_element_size,
    nsl_tensor_contiguous, nsl_tensor_free, nsl_tensor_retain, nsl_tensor_to_device,
    nsl_tensor_transpose, nsl_tensor_mean_dim, nsl_tensor_reshape, nsl_tensor_sum_dim,
};

/// Integers above this are not all representable in f32.
pub(crate) const F32_EXACT: i64 = 1 << 24;

/// Report a user error and abort.
pub(crate) fn fail(msg: &str) -> ! {
    crate::nsl_log!(ERROR, "nsl", "nsl: {msg}");
    std::process::abort();
}

/// A tensor's elements in host memory, row-major: the tensor itself when it
/// already is that, else a copy. Released on drop.
struct Host(i64);

impl Host {
    fn new(tensor_ptr: i64) -> Host {
        let _untaped = TapePause::new();
        let rows = nsl_tensor_contiguous(tensor_ptr);
        if NslTensor::from_ptr_ref(rows).device == 0 {
            return Host(rows);
        }
        let host = nsl_tensor_to_device(rows, 0);
        nsl_tensor_free(rows);
        Host(host)
    }

    fn t(&self) -> &NslTensor {
        NslTensor::from_ptr_ref(self.0)
    }

    fn get(&self, i: usize) -> f64 {
        self.t().read_scalar_as_f64(i)
    }

    fn len(&self) -> usize {
        self.t().len as usize
    }

    fn shape(&self) -> Vec<i64> {
        shape_of(self.t())
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        nsl_tensor_free(self.0);
    }
}

fn shape_of(t: &NslTensor) -> Vec<i64> {
    (0..t.ndim as usize)
        .map(|i| unsafe { *t.shape.add(i) })
        .collect()
}

fn is_float(dtype: u16) -> bool {
    matches!(dtype, DTYPE_F32 | DTYPE_F64 | DTYPE_FP16 | DTYPE_BF16)
}

/// A new host tensor of `shape` and `dtype`, zero-filled. The shape may come
/// from the program, so a negative size or one too large to hold is its error.
fn alloc(shape: &[i64], dtype: u16) -> i64 {
    let ndim = shape.len() as i64;
    if shape.iter().any(|&d| d < 0) {
        fail(&format!(
            "a tensor size cannot be negative: shape {shape:?}"
        ));
    }
    // The bytes must be countable: a wrapped product would allocate too few.
    let fits = shape
        .iter()
        .try_fold(dtype_element_size(dtype) as i64, |n, &d| n.checked_mul(d));
    if fits.is_none() {
        fail(&format!("a tensor of shape {shape:?} is too large"));
    }
    let len: i64 = shape.iter().product();
    let shape_ptr = if shape.is_empty() {
        std::ptr::null_mut()
    } else {
        let p = checked_alloc(std::mem::size_of_val(shape)) as *mut i64;
        // SAFETY: `p` has room for `shape`.
        unsafe { std::ptr::copy_nonoverlapping(shape.as_ptr(), p, shape.len()) };
        p
    };
    let strides = if shape.is_empty() {
        std::ptr::null_mut()
    } else {
        NslTensor::compute_strides(shape_ptr, ndim)
    };
    let data = checked_alloc_zeroed(len as usize * dtype_element_size(dtype));
    NslTensor::publish(Box::new(NslTensor::new(
        data as *mut c_void,
        shape_ptr,
        strides,
        ndim,
        len,
        0,
        dtype,
        1,
        0,
    )))
}

fn set(tensor_ptr: i64, i: usize, v: f64) {
    NslTensor::from_ptr_ref(tensor_ptr).write_scalar_from_f64(i, v);
}

/// A new host tensor of `a`'s shape and `dtype` holding `f` of each element,
/// on several threads when `a` is large and both are f32 or f64.
fn map_values(a: &Host, dtype: u16, f: impl Fn(f64) -> f64 + Sync + Copy) -> i64 {
    let out = alloc(&a.shape(), dtype);
    let (src, dst) = (a.t(), NslTensor::from_ptr_ref(out));
    let len = a.len();
    match (src.dtype, dtype) {
        // SAFETY: `len` elements each, and `dst` is new.
        (DTYPE_F32, DTYPE_F32) => unsafe {
            elementwise::map(src.data_f32(), dst.data_f32(), len, CHEAP, move |x| {
                f(x.into()) as f32
            })
        },
        // SAFETY: as above.
        (DTYPE_F64, DTYPE_F64) => unsafe {
            elementwise::map(src.data_f64(), dst.data_f64(), len, CHEAP, f)
        },
        _ => (0..len).for_each(|i| set(out, i, f(a.get(i)))),
    }
    out
}

/// A new host tensor of the planned shape and `dtype` holding `f` of each pair
/// of elements.
fn map_pairs(
    plan: &BroadcastPlan,
    a: &Host,
    b: &Host,
    dtype: u16,
    f: impl Fn(f64, f64) -> f64 + Sync + Copy,
) -> i64 {
    let out = alloc(plan.out_shape(), dtype);
    let dst = NslTensor::from_ptr_ref(out);
    match (a.t().dtype, b.t().dtype, dtype) {
        // SAFETY: host row-major operands of the planned shapes, a new output.
        (DTYPE_F32, DTYPE_F32, DTYPE_F32) => unsafe {
            plan.apply(
                a.t().data_f32(),
                b.t().data_f32(),
                dst.data_f32(),
                CHEAP,
                move |x, y| f(x.into(), y.into()) as f32,
            )
        },
        // SAFETY: as above.
        (DTYPE_F64, DTYPE_F64, DTYPE_F64) => unsafe {
            plan.apply(a.t().data_f64(), b.t().data_f64(), dst.data_f64(), CHEAP, f)
        },
        _ => plan.walk(|i, ia, ib| set(out, i, f(a.get(ia), b.get(ib)))),
    }
    out
}

/// Hand a host result to `device`, consuming it.
fn on_device(host: i64, device: u8) -> i64 {
    if device == 0 {
        return host;
    }
    let _untaped = TapePause::new();
    let out = nsl_tensor_to_device(host, device as i64);
    nsl_tensor_free(host);
    out
}

/// Record an elementwise op from its partial derivatives, `da` and `db` being
/// host tensors this takes over (0 for an operand with no gradient).
fn record_partials(a: i64, da: i64, b: i64, db: i64, out: i64) {
    let device = NslTensor::from_ptr_ref(out).device;
    let da = if da == 0 { 0 } else { on_device(da, device) };
    let db = if db == 0 { 0 } else { on_device(db, device) };
    let shape = |p: i64| {
        if p == 0 {
            autodiff::tape_shape(NslTensor::from_ptr_ref(out))
        } else {
            autodiff::tape_shape(NslTensor::from_ptr_ref(p))
        }
    };
    autodiff::maybe_record(TapeOp::Partials {
        a,
        b,
        out,
        da,
        db,
        a_shape: shape(a),
        b_shape: shape(b),
    });
}

// === Comparisons ===

/// `kind`: 0 `>`, 1 `>=`, 2 `<`, 3 `<=`, 4 `==`, 5 `!=`. Exact IEEE: no
/// tolerance, and a NaN is unequal to everything.
fn compare<T: PartialOrd>(kind: i64, x: T, y: T) -> bool {
    match kind {
        0 => x > y,
        1 => x >= y,
        2 => x < y,
        3 => x <= y,
        4 => x == y,
        _ => x != y,
    }
}

/// The dtype of a comparison's 0/1 result: the operands' float dtype (the
/// wider of two), f32 when neither is a float.
fn mask_dtype(a: u16, b: u16) -> u16 {
    match (is_float(a), is_float(b)) {
        (true, true) if a == b => a,
        (true, true) if a == DTYPE_F64 || b == DTYPE_F64 => DTYPE_F64,
        (true, true) => DTYPE_F32,
        (true, false) => a,
        (false, true) => b,
        (false, false) => DTYPE_F32,
    }
}

/// `a <kind> b` elementwise with NumPy broadcasting, as a 0.0 / 1.0 tensor.
/// Not differentiable: the result has no gradient, as in PyTorch.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_compare_exact(a_ptr: i64, b_ptr: i64, kind: i64) -> i64 {
    let device = NslTensor::from_ptr_ref(a_ptr).device;
    let (a, b) = (Host::new(a_ptr), Host::new(b_ptr));
    let plan = BroadcastPlan::new(a.t(), b.t(), " (comparison)");
    let dtype = mask_dtype(a.t().dtype, b.t().dtype);
    let out = map_pairs(&plan, &a, &b, dtype, move |x, y| {
        f64::from(u8::from(compare(kind, x, y)))
    });
    on_device(out, device)
}

/// `value` rounded to what a tensor of `dtype` can hold, so that a comparison
/// with a number happens in the tensor's precision (`t == 0.1` is true for an
/// f32 `t` holding 0.1). An integer tensor compares with the number itself.
fn in_dtype(value: f64, dtype: u16) -> f64 {
    match dtype {
        DTYPE_F32 => f64::from(value as f32),
        DTYPE_FP16 => f64::from(super::f16_bits_to_f32(super::f32_to_f16_bits(value as f32))),
        DTYPE_BF16 => f64::from(super::bf16_bits_to_f32(super::f32_to_bf16_bits(
            value as f32,
        ))),
        _ => value,
    }
}

/// `a <kind> s` elementwise, `kind` as in [`nsl_tensor_compare_exact`].
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_compare_number(a_ptr: i64, s: f64, kind: i64) -> i64 {
    let device = NslTensor::from_ptr_ref(a_ptr).device;
    let a = Host::new(a_ptr);
    let dtype = a.t().dtype;
    let s = in_dtype(s, dtype);
    let out = map_values(&a, mask_dtype(dtype, DTYPE_I32), move |x| {
        f64::from(u8::from(compare(kind, x, s)))
    });
    on_device(out, device)
}

// === Floor division, remainder, power ===

const OP_POW: i64 = 0;
const OP_FLOORDIV: i64 = 1;
const OP_MOD: i64 = 2;
/// `s / t` only: a tensor divided by a number or a tensor has its own kernel.
const OP_DIV: i64 = 3;

fn op_name(op: i64) -> &'static str {
    match op {
        OP_POW => "**",
        OP_FLOORDIV => "//",
        OP_MOD => "%",
        _ => "/",
    }
}

/// Python's and NumPy's `%` (the remainder takes the divisor's sign) and
/// `//`, which agrees with it where `floor(x / y)` does not (`1.0 // 0.1` is
/// 9). Each float type computes in itself, as PyTorch does.
macro_rules! floored_division {
    ($t:ty, $fmod:expr, $modulo:ident, $floordiv:ident) => {
        fn $modulo(x: $t, y: $t) -> $t {
            let r: $t = $fmod(x, y);
            if r == 0.0 {
                <$t>::copysign(0.0, y)
            } else if (r < 0.0) != (y < 0.0) {
                r + y
            } else {
                r
            }
        }

        fn $floordiv(x: $t, y: $t) -> $t {
            if y == 0.0 {
                return x / y;
            }
            let r: $t = $fmod(x, y);
            let mut q = (x - r) / y;
            if r != 0.0 && (y < 0.0) != (r < 0.0) {
                q -= 1.0;
            }
            if q == 0.0 {
                return <$t>::copysign(0.0, x / y);
            }
            let floored = q.floor();
            if q - floored > 0.5 {
                floored + 1.0
            } else {
                floored
            }
        }
    };
}
floored_division!(f32, fmod32, float_mod32, float_floordiv32);
floored_division!(f64, std::ops::Rem::rem, float_mod, float_floordiv);

/// Below this the kernels' `(x - fmod) / y` rounds to the exact floor, so
/// computing the floor directly gives the same answer.
const EXACT_QUOTIENT: f64 = (1u64 << 50) as f64;

/// The floor `n` of the exact quotient `x / y`, and `x - n * y` rounded once,
/// where both are cheap: the rounded quotient is never below `n` and at most
/// one above it, and a fused multiply-add rounds once. None where the quotient
/// is too large or not a number, or `y` is infinite.
fn floored_parts(x: f64, y: f64) -> Option<(f64, f64)> {
    let q = x / y;
    if !(q.abs() < EXACT_QUOTIENT && y.is_finite()) {
        return None;
    }
    let mut n = q.floor();
    let mut r = (-n).mul_add(y, x);
    if r != 0.0 && (r < 0.0) != (y < 0.0) {
        n -= 1.0;
        r = (-n).mul_add(y, x);
    }
    Some((n, r))
}

/// Scalar `x // y` on floats: the tensor kernel's answer, without its `fmod`
/// for the quotients that come up.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_float_floordiv(x: f64, y: f64) -> f64 {
    match floored_parts(x, y) {
        Some((0.0, _)) => 0.0f64.copysign(x / y),
        Some((n, _)) => n,
        None => float_floordiv(x, y),
    }
}

/// Scalar `x % y` on floats, as `nsl_float_floordiv`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_float_mod(x: f64, y: f64) -> f64 {
    match floored_parts(x, y) {
        Some((_, 0.0)) => 0.0f64.copysign(y),
        Some((_, r)) => r,
        None => float_mod(x, y),
    }
}

/// A scalar integer `//`, `%` or `/` (`op` is the tensor operators' code) met
/// a zero divisor. Reports it, as the tensor kernels do; does not return.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_integer_zero_division(op: i64) {
    fail(&format!("integer `{}` by zero", op_name(op)));
}

/// `x % y`, exact and several times faster than `fmodf` for the quotients
/// that come up. Below 2^24 the f64 quotient of two f32 values never rounds
/// across an integer, and `x - q * y` is exact.
fn fmod32(x: f32, y: f32) -> f32 {
    let (a, b) = (f64::from(x), f64::from(y));
    let q = a / b;
    if q.abs() < 16_777_216.0 && b.is_finite() {
        (a - (q as i64) as f64 * b) as f32
    } else {
        x % y
    }
}

fn int_op(op: i64, x: i64, y: i64) -> i64 {
    match op {
        OP_POW => {
            if y < 0 {
                fail("integers to negative integer powers are not allowed");
            }
            // Beyond i64 is beyond every integer dtype: `int_result` refuses it.
            x.checked_pow(y.min(i64::from(u32::MAX)) as u32).unwrap_or(i64::MAX)
        }
        _ => {
            if y == 0 {
                fail(&format!("integer `{}` by zero", op_name(op)));
            }
            let (mut q, mut r) = (x.wrapping_div(y), x.wrapping_rem(y));
            if r != 0 && (r < 0) != (y < 0) {
                q -= 1;
                r += y;
            }
            if op == OP_MOD { r } else { q }
        }
    }
}

/// `v`, the integer result of `op`, if the result's dtype holds it: writing it
/// anyway would saturate or panic.
fn int_result(op: i64, v: i64, dtype: u16) -> f64 {
    let fits = if dtype == super::DTYPE_U16_TOKEN {
        u16::try_from(v).is_ok()
    } else {
        i32::try_from(v).is_ok()
    };
    if !fits {
        fail(&format!(
            "integer `{}` overflows the result's dtype; convert the tensor with `.to(f64)` first",
            op_name(op)
        ));
    }
    v as f64
}

/// Run `$body` with `$f` bound to the kernel of `$op` on a pair of elements of
/// a float tensor of `$dtype`. The op is chosen out here, so that each loop has
/// its own inlined: one kernel that matches on the op per element is not, and
/// is then called once per element from code compiled for wider registers,
/// several times slower.
macro_rules! with_float_kernel {
    ($op:expr, $dtype:expr, |$f:ident| $body:expr) => {
        if $dtype == DTYPE_F64 {
            match $op {
                OP_POW => {
                    let $f = f64::powf;
                    $body
                }
                OP_FLOORDIV => {
                    let $f = float_floordiv;
                    $body
                }
                OP_MOD => {
                    let $f = float_mod;
                    $body
                }
                _ => {
                    let $f = |x: f64, y: f64| x / y;
                    $body
                }
            }
        } else {
            // f32 operands compute in f32, as NumPy and PyTorch compute them.
            match $op {
                OP_POW => {
                    let $f = |x: f64, y: f64| f64::from((x as f32).powf(y as f32));
                    $body
                }
                OP_FLOORDIV => {
                    let $f = |x: f64, y: f64| f64::from(float_floordiv32(x as f32, y as f32));
                    $body
                }
                OP_MOD => {
                    let $f = |x: f64, y: f64| f64::from(float_mod32(x as f32, y as f32));
                    $body
                }
                _ => {
                    let $f = |x: f64, y: f64| x / y;
                    $body
                }
            }
        }
    };
}

/// The dtype an op on `dtype` operands keeps its partial derivatives in. A
/// host f16 or bf16 op keeps them in f32: its gradient is computed in f32 and
/// rounded once.
fn partial_dtype(device: u8, dtype: u16) -> u16 {
    if device == 0 && halfprec::is_half(dtype) {
        DTYPE_F32
    } else {
        dtype
    }
}

/// `a ** s` by the arithmetic PyTorch uses for these exponents in place of
/// `pow`; `None` for any other exponent.
fn map_small_power(a: &Host, dtype: u16, s: f64) -> Option<i64> {
    macro_rules! power {
        (|$x:ident| $e:expr) => {
            Some(if dtype == DTYPE_F64 {
                map_values(a, dtype, |$x: f64| $e)
            } else {
                map_values(a, dtype, |v: f64| {
                    let $x = v as f32;
                    f64::from($e)
                })
            })
        };
    }
    match s {
        2.0 => power!(|x| x * x),
        3.0 => power!(|x| x * x * x),
        0.5 => power!(|x| x.sqrt()),
        -1.0 => power!(|x| x.recip()),
        -2.0 => power!(|x| (x * x).recip()),
        _ => None,
    }
}

/// d f(x, y) / dx and d f(x, y) / dy, `f` being `**`, `%` or `/`.
fn partials(op: i64, x: f64, y: f64) -> (f64, f64) {
    match op {
        OP_POW => {
            let dx = if y == 0.0 {
                0.0
            } else if y == 2.0 {
                2.0 * x
            } else {
                y * x.powf(y - 1.0)
            };
            let dy = if x == 0.0 && y >= 0.0 {
                0.0
            } else {
                x.powf(y) * x.ln()
            };
            (dx, dy)
        }
        // x % y = x - floor(x / y) * y
        OP_MOD => (1.0, -(((x - float_mod(x, y)) / y).round())),
        _ => (1.0 / y, -x / (y * y)),
    }
}

/// `a <op> b` with broadcasting, `op` 0 `**`, 1 `//`, 2 `%`. `**` and `%` are
/// differentiable in both operands; `//` is piecewise constant, so its
/// gradient is zero.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_elementwise_pair(a_ptr: i64, b_ptr: i64, op: i64) -> i64 {
    super::require_same_dtype(op_name(op), a_ptr, b_ptr);
    let device = NslTensor::from_ptr_ref(a_ptr).device;
    let (a, b) = (Host::new(a_ptr), Host::new(b_ptr));
    let dtype = a.t().dtype;
    let plan = BroadcastPlan::new(a.t(), b.t(), " (**, // or %)");
    let out = if is_float(dtype) {
        with_float_kernel!(op, dtype, |f| map_pairs(&plan, &a, &b, dtype, f))
    } else {
        // Integers divide as integers; a zero divisor aborts, so no threads.
        let out = alloc(plan.out_shape(), dtype);
        plan.walk(|i, ia, ib| {
            let v = int_op(op, a.get(ia) as i64, b.get(ib) as i64);
            set(out, i, int_result(op, v, dtype))
        });
        out
    };
    let record = autodiff::is_recording() && is_float(dtype) && op != OP_FLOORDIV;
    let (mut da, mut db) = (0, 0);
    if record {
        let dtype = partial_dtype(device, dtype);
        da = map_pairs(&plan, &a, &b, dtype, move |x, y| partials(op, x, y).0);
        db = map_pairs(&plan, &a, &b, dtype, move |x, y| partials(op, x, y).1);
    }
    let out = on_device(out, device);
    if record {
        record_partials(a_ptr, da, b_ptr, db, out);
    }
    out
}

/// `a <op> s`, or `s <op> a` when `reversed`, for a tensor `a` and a number
/// `s`; `op` as in [`nsl_tensor_elementwise_pair`], plus 3 for `s / a`. The
/// result has `a`'s dtype, except that an integer tensor with a number that
/// has a fraction, or divided into one, gives f32.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_elementwise_number(a_ptr: i64, s: f64, op: i64, reversed: i64) -> i64 {
    let device = NslTensor::from_ptr_ref(a_ptr).device;
    let a = Host::new(a_ptr);
    let a_dtype = a.t().dtype;
    let integral = !is_float(a_dtype) && s.fract() == 0.0 && op != OP_DIV;
    let dtype = if is_float(a_dtype) || integral {
        a_dtype
    } else {
        DTYPE_F32
    };
    // The operands in the order the op takes them, `v` being `a`'s element.
    let pair = move |v: f64| if reversed != 0 { (s, v) } else { (v, s) };
    let out = if integral {
        let out = alloc(&a.shape(), dtype);
        for i in 0..a.len() {
            let (x, y) = pair(a.get(i));
            set(out, i, int_result(op, int_op(op, x as i64, y as i64), dtype));
        }
        out
    } else if let Some(out) = (op == OP_POW && reversed == 0)
        .then(|| map_small_power(&a, dtype, s))
        .flatten()
    {
        out
    } else {
        with_float_kernel!(op, dtype, |f| map_values(&a, dtype, move |v| {
            let (x, y) = pair(v);
            f(x, y)
        }))
    };
    let record = autodiff::is_recording() && is_float(a_dtype) && op != OP_FLOORDIV;
    let mut da = 0;
    if record {
        da = map_values(&a, partial_dtype(device, dtype), move |v| {
            let (x, y) = pair(v);
            let (dx, dy) = partials(op, x, y);
            if reversed != 0 { dy } else { dx }
        });
    }
    let out = on_device(out, device);
    if record {
        record_partials(a_ptr, da, 0, 0, out);
    }
    out
}

// === Rounding ===

/// `mode` 0 `floor`, 1 `ceil`, 2 `round` (halves to even, as NumPy and
/// PyTorch). Piecewise constant, so the gradient is zero.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_rounding(a_ptr: i64, mode: i64) -> i64 {
    let device = NslTensor::from_ptr_ref(a_ptr).device;
    let a = Host::new(a_ptr);
    let dtype = a.t().dtype;
    let out = match mode {
        0 => map_values(&a, dtype, f64::floor),
        1 => map_values(&a, dtype, f64::ceil),
        _ => map_values(&a, dtype, f64::round_ties_even),
    };
    on_device(out, device)
}

// === Dimensions, `.T` ===

/// `dim` counted from the end when negative, refused when out of range. A
/// tensor of no dimensions takes 0 and -1, as PyTorch's does.
fn resolve_dim(what: &str, dim: i64, ndim: i64) -> usize {
    let d = if dim < 0 { dim + ndim.max(1) } else { dim };
    if d < 0 || d >= ndim.max(1) {
        fail(&format!(
            "{what}: dim {dim} is out of range for a tensor of {ndim} dimensions"
        ));
    }
    d as usize
}

/// The non-negative dimension of `a` that `dim` names, as the `sum` / `mean`
/// kernels take it. A tensor of no dimensions gives -1, their whole-tensor
/// reduction: there is nothing else to reduce it along.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_resolve_dim(a_ptr: i64, dim: i64) -> i64 {
    let ndim = NslTensor::from_ptr_ref(a_ptr).ndim;
    let resolved = resolve_dim("reduction", dim, ndim) as i64;
    if ndim == 0 { -1 } else { resolved }
}

/// `x.T`: the transpose of a matrix. A vector or a scalar is its own.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_matrix_t(a_ptr: i64) -> i64 {
    match NslTensor::from_ptr_ref(a_ptr).ndim {
        0 | 1 => {
            nsl_tensor_retain(a_ptr);
            a_ptr
        }
        2 => nsl_tensor_transpose(a_ptr, 0, 1),
        n => fail(&format!(
            "`.T` transposes a matrix, and this tensor has {n} dimensions; say which two to \
             swap with `x.transpose(-2, -1)`"
        )),
    }
}

// === min / max / argmin / argmax ===

/// Where the maximum (or minimum) of each lane is, the lanes running along a
/// dimension of `n` elements `inner` apart; see [`extreme`] for what `nan`
/// says of NaNs. The first of equal values is picked.
fn arg_extremes(
    a: &Host,
    outer: usize,
    n: usize,
    inner: usize,
    min: bool,
    nan: Nan,
) -> Vec<usize> {
    let (t, len) = (a.t(), a.len());
    let shape = (outer, n, inner);
    match t.dtype {
        // An empty buffer's pointer may be null.
        _ if len == 0 => vec![0; outer * inner],
        DTYPE_F32 => {
            // SAFETY: `Host` holds `len` row-major elements of its dtype.
            let x = unsafe { std::slice::from_raw_parts(t.data_f32(), len) };
            extreme::positions(x, shape, min, nan)
        }
        DTYPE_F64 => {
            // SAFETY: as above.
            let x = unsafe { std::slice::from_raw_parts(t.data_f64(), len) };
            extreme::positions(x, shape, min, nan)
        }
        // f32 holds every f16 and bf16 value.
        dtype @ (DTYPE_FP16 | DTYPE_BF16) => {
            // SAFETY: as above, two bytes an element.
            let x = unsafe { std::slice::from_raw_parts(t.data as *const u16, len) };
            let wide: Vec<f32> = x.iter().map(|&v| halfprec::value(v, dtype)).collect();
            extreme::positions(&wide, shape, min, nan)
        }
        _ => {
            let values: Vec<f64> = (0..len).map(|i| a.get(i)).collect();
            extreme::positions(&values, shape, min, nan)
        }
    }
}

/// Where `argmax(x[, dim])` finds the maximum of each lane of `tensor_ptr`
/// seen as `outer x n x inner`: only an element above -inf is picked, and 0
/// where there is none.
pub(crate) fn argmax_positions(tensor_ptr: i64, (outer, n, inner): (usize, usize, usize)) -> Vec<usize> {
    let a = Host::new(tensor_ptr);
    assert_eq!(a.len(), outer * n * inner);
    arg_extremes(&a, outer, n, inner, false, Nan::SkippedFromFloor)
}

/// The values of `max` (`min`) of the f32 or f64 `a` into the new tensor
/// `out`, one per lane. `false`, with nothing done, for another dtype.
fn extreme_values(a: &Host, walk: (usize, usize, usize), min: bool, out: i64) -> bool {
    let (t, len) = (a.t(), a.len());
    let out = NslTensor::from_ptr_ref(out);
    let cells = out.len as usize;
    match t.dtype {
        // No lanes, or lanes the caller has refused.
        DTYPE_F32 | DTYPE_F64 if len == 0 => {}
        DTYPE_F32 => {
            // SAFETY: `Host` holds `len` row-major elements of its dtype, and
            // `out` is new, with `cells` of the same.
            let (x, out) = unsafe {
                (
                    std::slice::from_raw_parts(t.data_f32(), len),
                    std::slice::from_raw_parts_mut(out.data_f32(), cells),
                )
            };
            extreme::values(x, walk, min, Nan::Wins, out);
        }
        DTYPE_F64 => {
            // SAFETY: as above.
            let (x, out) = unsafe {
                (
                    std::slice::from_raw_parts(t.data_f64(), len),
                    std::slice::from_raw_parts_mut(out.data_f64(), cells),
                )
            };
            extreme::values(x, walk, min, Nan::Wins, out);
        }
        _ => return false,
    }
    true
}

/// The sizes before, of and after dimension `d` of `shape`, and the shape the
/// reduction of `d` leaves.
fn lanes(shape: &[i64], d: usize, keepdim: bool) -> ((usize, usize, usize), Vec<i64>) {
    if shape.is_empty() {
        return ((1, 1, 1), Vec::new());
    }
    let size = |dims: &[i64]| dims.iter().product::<i64>() as usize;
    let mut out = shape.to_vec();
    if keepdim {
        out[d] = 1;
    } else {
        out.remove(d);
    }
    (
        (size(&shape[..d]), shape[d] as usize, size(&shape[d + 1..])),
        out,
    )
}

/// `max` (`min` when `is_min`) of the whole tensor, or along `dim` when
/// `has_dim`. A NaN makes the result NaN. As in PyTorch, the gradient of a
/// reduction of the whole tensor is split evenly between the elements that
/// tie, and along a dimension it goes to the first of them.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_extreme(
    a_ptr: i64,
    dim: i64,
    has_dim: i64,
    keepdim: i64,
    is_min: i64,
) -> i64 {
    let what = if is_min != 0 { "min" } else { "max" };
    let device = NslTensor::from_ptr_ref(a_ptr).device;
    let a = Host::new(a_ptr);
    let (shape, dtype) = (a.shape(), a.t().dtype);
    let d = if has_dim == 0 {
        0
    } else {
        resolve_dim(what, dim, shape.len() as i64)
    };
    // A tensor of no dimensions has only itself to reduce.
    let whole = has_dim == 0 || shape.is_empty();
    let (walk, out_shape) = if whole {
        let out_shape = if keepdim != 0 {
            vec![1; shape.len()]
        } else {
            Vec::new()
        };
        ((1, a.len(), 1), out_shape)
    } else {
        lanes(&shape, d, keepdim != 0)
    };
    let (outer, n, inner) = walk;
    if n == 0 && outer * inner > 0 {
        fail(&format!("{what} of an empty tensor"));
    }
    let out = alloc(&out_shape, dtype);
    let record = autodiff::is_recording() && is_float(dtype);
    // Only the backward pass needs to know where the values were.
    let mut found = Vec::new();
    if record || !extreme_values(&a, walk, is_min != 0, out) {
        found = arg_extremes(&a, outer, n, inner, is_min != 0, Nan::Wins);
        for o in 0..outer {
            for k in 0..inner {
                let j = found[o * inner + k];
                set(out, o * inner + k, a.get((o * n + j) * inner + k));
            }
        }
    }
    let out = on_device(out, device);
    if !record {
        return out;
    }
    if whole {
        let best = a.get(found[0]);
        let tied = |v: f64| if best.is_nan() { v.is_nan() } else { v == best };
        let count = (0..a.len()).filter(|&i| tied(a.get(i))).count() as f64;
        let share = alloc(&shape, partial_dtype(device, dtype));
        for i in 0..a.len() {
            set(share, i, if tied(a.get(i)) { 1.0 / count } else { 0.0 });
        }
        record_partials(a_ptr, share, 0, 0, out);
    } else {
        autodiff::maybe_record(TapeOp::ReduceMax {
            a: a_ptr,
            out,
            dim: d as i64,
            keepdim: keepdim != 0,
            saved_argmax: found,
            input_shape: shape.iter().copied().collect(),
        });
    }
    out
}

// === Reductions over several dims ===

/// The dims `dims`, a list of ints, names in a tensor of `ndim` dimensions:
/// each once, in ascending order.
fn listed_dims(what: &str, dims: i64, ndim: i64) -> Vec<usize> {
    let list = NslList::checked(dims);
    if list.len == 0 {
        fail(&format!(
            "{what}: the list of dims is empty; leave the dim out to reduce every element"
        ));
    }
    if ndim == 0 {
        fail(&format!("{what}: a tensor of no dimensions has no dim to name"));
    }
    // SAFETY: the list's `len` slots.
    let slots = unsafe { std::slice::from_raw_parts(list.data, list.len as usize) };
    let mut named: Vec<usize> = slots.iter().map(|&d| resolve_dim(what, d, ndim)).collect();
    named.sort_unstable();
    if let Some(pair) = named.windows(2).find(|pair| pair[0] == pair[1]) {
        fail(&format!("{what}: dim {} is listed twice", pair[0]));
    }
    named
}

/// `a` reshaped to `shape`.
fn reshaped(a_ptr: i64, shape: &[i64]) -> i64 {
    let list = nsl_list_new();
    shape.iter().for_each(|&d| nsl_list_push(list, d));
    let out = nsl_tensor_reshape(a_ptr, list);
    nsl_list_free(list);
    out
}

/// `a`, of `shape`, with the dims of `named` (ascending) moved behind the
/// others, in order, and flattened into one last dim.
fn flatten_dims(a_ptr: i64, shape: &[i64], named: &[usize]) -> i64 {
    let ndim = shape.len();
    let kept = ndim - named.len();
    nsl_tensor_retain(a_ptr);
    let mut current = a_ptr;
    if named.iter().enumerate().any(|(i, &d)| d != kept + i) {
        for (moved, &d) in named.iter().enumerate() {
            for i in (d - moved) as i64..ndim as i64 - 1 {
                let next = nsl_tensor_transpose(current, i, i + 1);
                nsl_tensor_free(current);
                current = next;
            }
        }
    }
    let mut flat = shape_of(NslTensor::from_ptr_ref(current));
    let n = flat.split_off(kept).iter().product();
    flat.push(n);
    let out = reshaped(current, &flat);
    nsl_tensor_free(current);
    out
}

/// `max` (`min` when `min`) along the last dim, which stays at size 1. The
/// gradient is split evenly between the elements that tie.
fn extreme_of_last(a_ptr: i64, min: bool) -> i64 {
    let what = if min { "min" } else { "max" };
    let device = NslTensor::from_ptr_ref(a_ptr).device;
    let a = Host::new(a_ptr);
    let (mut shape, dtype) = (a.shape(), a.t().dtype);
    let n = shape.pop().unwrap_or(1) as usize;
    let outer = shape.iter().product::<i64>() as usize;
    if n == 0 && outer > 0 {
        fail(&format!("{what} of an empty tensor"));
    }
    let found = arg_extremes(&a, outer, n, 1, min, Nan::Wins);
    shape.push(1);
    let out = alloc(&shape, dtype);
    for (o, &j) in found.iter().enumerate().take(outer) {
        set(out, o, a.get(o * n + j));
    }
    let out = on_device(out, device);
    if !(autodiff::is_recording() && is_float(dtype)) {
        return out;
    }
    let share = alloc(&a.shape(), partial_dtype(device, dtype));
    for (o, &j) in found.iter().enumerate().take(outer) {
        let lane = o * n..(o + 1) * n;
        let best = a.get(o * n + j);
        let tied = |v: f64| if best.is_nan() { v.is_nan() } else { v == best };
        let count = lane.clone().filter(|&i| tied(a.get(i))).count() as f64;
        for i in lane {
            set(share, i, if tied(a.get(i)) { 1.0 / count } else { 0.0 });
        }
    }
    record_partials(a_ptr, share, 0, 0, out);
    out
}

/// `x.sum((0, 1))` and the like: the `kind` reduction (0 sum, 1 mean, 2 max,
/// 3 min) over every dim `dims` names, all at once. Those dims are flattened
/// into one, which is then reduced, so the result is that of a single
/// reduction over all of them. With `keepdim` they stay, at size 1. A `max` or
/// `min` splits its gradient evenly between the elements that tie, as one of a
/// whole tensor does (and PyTorch's `amax`).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_reduce_dims(
    a_ptr: i64,
    dims: i64,
    keepdim: i64,
    kind: i64,
    deterministic: i64,
) -> i64 {
    let what = ["sum", "mean", "max", "min"][kind as usize];
    let shape = shape_of(NslTensor::from_ptr_ref(a_ptr));
    let named = listed_dims(what, dims, shape.len() as i64);
    let out_shape: Vec<i64> = shape
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| match named.contains(&i) {
            false => Some(d),
            true => (keepdim != 0).then_some(1),
        })
        .collect();
    let flat = flatten_dims(a_ptr, &shape, &named);
    let last = NslTensor::from_ptr_ref(flat).ndim - 1;
    let reduced = match (kind, deterministic != 0) {
        (0, false) => nsl_tensor_sum_dim(flat, last, 0),
        (0, true) => nsl_tensor_reduce_sum_deterministic(flat, last, 0),
        (1, false) => nsl_tensor_mean_dim(flat, last, 0),
        (1, true) => nsl_tensor_reduce_mean_deterministic(flat, last, 0),
        _ => extreme_of_last(flat, kind == 3),
    };
    nsl_tensor_free(flat);
    if shape_of(NslTensor::from_ptr_ref(reduced)) == out_shape {
        return reduced;
    }
    let out = reshaped(reduced, &out_shape);
    nsl_tensor_free(reduced);
    out
}

/// The index of the maximum (minimum when `is_min`): of the flattened tensor,
/// or along `dim` when `has_dim`. NaNs are passed over, as in `argmax`. The
/// indices are f32 (f64 for an f64 operand).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_arg_extreme(
    a_ptr: i64,
    dim: i64,
    has_dim: i64,
    keepdim: i64,
    is_min: i64,
) -> i64 {
    let what = if is_min != 0 { "argmin" } else { "argmax" };
    let device = NslTensor::from_ptr_ref(a_ptr).device;
    let a = Host::new(a_ptr);
    let shape = a.shape();
    let dtype = if a.t().dtype == DTYPE_F64 {
        DTYPE_F64
    } else {
        DTYPE_F32
    };
    let (walk, out_shape) = if has_dim == 0 {
        let out_shape = if keepdim != 0 {
            vec![1; shape.len()]
        } else {
            Vec::new()
        };
        ((1, a.len(), 1), out_shape)
    } else {
        lanes(
            &shape,
            resolve_dim(what, dim, shape.len() as i64),
            keepdim != 0,
        )
    };
    let (outer, n, inner) = walk;
    if n == 0 && outer * inner > 0 {
        fail(&format!("{what} of an empty tensor"));
    }
    if dtype == DTYPE_F32 {
        require_f32_indices(what, n);
    }
    let out = alloc(&out_shape, dtype);
    for (i, j) in arg_extremes(&a, outer, n, inner, is_min != 0, Nan::Skipped)
        .into_iter()
        .enumerate()
    {
        set(out, i, j as f64);
    }
    on_device(out, device)
}

/// Refuse a search over `n` elements whose answer is an f32 tensor, which
/// would round a position above 2^24 to a neighbouring one.
pub(crate) fn require_f32_indices(what: &str, n: usize) {
    if n as i64 > F32_EXACT {
        fail(&format!(
            "{what} over {n} elements: an f32 tensor cannot hold indices above 2^24"
        ));
    }
}

// === Construction ===

fn list_items(list_ptr: i64) -> &'static [i64] {
    let list = NslList::from_ptr(list_ptr);
    if list.len == 0 {
        &[]
    } else {
        // SAFETY: a list holds `len` i64 slots.
        unsafe { std::slice::from_raw_parts(list.data, list.len as usize) }
    }
}

/// How a list's element was stored: 0 float (the f64's bits), 1 int, 2 bool.
const LEAF_FLOAT: i64 = 0;
const LEAF_INT: i64 = 1;

fn leaf(slot: i64, kind: i64, dtype: u16) -> f64 {
    match kind {
        LEAF_FLOAT => f64::from_bits(slot as u64),
        LEAF_INT => {
            let exact = if dtype == DTYPE_F64 {
                1i64 << 53
            } else {
                F32_EXACT
            };
            if slot.unsigned_abs() > exact as u64 {
                fail(&format!(
                    "tensor(): the integer {slot} cannot be held exactly by a float tensor; \
                     convert it with `float(..)` to accept rounding"
                ));
            }
            slot as f64
        }
        _ => f64::from(u8::from(slot & 0xff != 0)),
    }
}

fn from_slots(slots: &[i64], shape: &[i64], kind: i64, dtype: i64) -> i64 {
    let dtype = dtype as u16;
    let out = alloc(shape, dtype);
    for (i, &slot) in slots.iter().enumerate() {
        set(out, i, leaf(slot, kind, dtype));
    }
    constant(out)
}

/// `tensor([...])` of a list literal: the elements in row-major order and the
/// shape. `dtype` 0 f64, 1 f32.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_from_values(values: i64, shape: i64, kind: i64, dtype: i64) -> i64 {
    from_slots(list_items(values), list_items(shape), kind, dtype)
}

/// `tensor(xs)` of a list held in a value, nested `depth` deep. Every list at
/// one depth must have the same length.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_from_list(list: i64, depth: i64, kind: i64, dtype: i64) -> i64 {
    fn gather(list: i64, level: usize, shape: &[i64], out: &mut Vec<i64>) {
        let items = list_items(list);
        if items.len() as i64 != shape[level] {
            fail(&format!(
                "tensor(): the nested list is ragged: one list at depth {level} has {} elements \
                 and another has {}",
                shape[level],
                items.len()
            ));
        }
        if level + 1 == shape.len() {
            out.extend_from_slice(items);
        } else {
            for &inner in items {
                gather(inner, level + 1, shape, out);
            }
        }
    }
    let mut shape = Vec::with_capacity(depth as usize);
    let mut at = list;
    for level in 0..depth {
        let items = list_items(at);
        shape.push(items.len() as i64);
        match items.first() {
            Some(&first) if level + 1 < depth => at = first,
            _ => break,
        }
    }
    shape.resize(depth as usize, 0);
    let mut slots = Vec::new();
    gather(list, 0, &shape, &mut slots);
    from_slots(&slots, &shape, kind, dtype)
}

/// A tensor of the template's shape, device and dtype filled with `value`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_full_like(template: i64, value: f64) -> i64 {
    let t = NslTensor::from_ptr_ref(template);
    if !is_float(t.dtype) && value.fract() != 0.0 {
        fail(&format!(
            "full_like: {value} cannot be stored in an integer tensor"
        ));
    }
    let out = alloc(&shape_of(t), t.dtype);
    for i in 0..t.len as usize {
        set(out, i, value);
    }
    on_device(constant(out), t.device)
}

/// `one_hot(indices, num_classes)`: f32 zeros of shape `indices.shape +
/// [num_classes]` with a 1 at each index.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_one_hot(indices: i64, num_classes: i64) -> i64 {
    if num_classes <= 0 {
        fail(&format!(
            "one_hot: num_classes must be positive, got {num_classes}"
        ));
    }
    let device = NslTensor::from_ptr_ref(indices).device;
    let idx = Host::new(indices);
    let mut shape = idx.shape();
    shape.push(num_classes);
    let out = alloc(&shape, DTYPE_F32);
    let classes = num_classes as usize;
    for i in 0..idx.len() {
        let v = idx.get(i);
        if v.fract() != 0.0 || v < 0.0 || v >= num_classes as f64 {
            fail(&format!(
                "one_hot: {v} is not a class index below {num_classes}"
            ));
        }
        set(out, i * classes + v as usize, 1.0);
    }
    on_device(out, device)
}

/// A uniform integer in `[0, n)` from the training RNG, without modulo bias
/// (Lemire's method).
fn below(n: u64) -> u64 {
    let threshold = n.wrapping_neg() % n;
    loop {
        let m = u128::from(crate::sampling::rng_u64()) * u128::from(n);
        if m as u64 >= threshold {
            return (m >> 64) as u64;
        }
    }
}

/// `randint(low, high, shape)`: f32 integers uniform in `[low, high)`, drawn
/// from the stream `manual_seed` seeds.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_randint(low: i64, high: i64, shape: i64) -> i64 {
    if low >= high {
        fail(&format!(
            "randint: low ({low}) must be less than high ({high})"
        ));
    }
    if low < -F32_EXACT || high > F32_EXACT {
        fail("randint: the bounds must be within 2^24, the integers an f32 tensor holds exactly");
    }
    let out = alloc(list_items(shape), DTYPE_F32);
    let span = (high - low) as u64;
    for i in 0..NslTensor::from_ptr_ref(out).len as usize {
        set(out, i, (low + below(span) as i64) as f64);
    }
    out
}

/// `randperm(n)`: the integers `0..n` in a random order, f32.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_randperm(n: i64) -> i64 {
    if !(0..=F32_EXACT).contains(&n) {
        fail(&format!("randperm: n must be between 0 and 2^24, got {n}"));
    }
    let mut order: Vec<u32> = (0..n as u32).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, below(i as u64 + 1) as usize);
    }
    let out = alloc(&[n], DTYPE_F32);
    for (i, v) in order.into_iter().enumerate() {
        set(out, i, f64::from(v));
    }
    out
}

/// `eye(n)` / `eye(n, m)`: ones on the diagonal. `dtype` 0 f64, 1 f32.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_eye(n: i64, m: i64, dtype: i64) -> i64 {
    if n < 0 || m < 0 {
        fail(&format!(
            "eye: the sizes must not be negative, got {n} by {m}"
        ));
    }
    let out = alloc(&[n, m], dtype as u16);
    for i in 0..n.min(m) as usize {
        set(out, i * m as usize + i, 1.0);
    }
    constant(out)
}

/// `linspace(start, stop, num)`: `num` evenly spaced values from `start` to
/// `stop`, both included, each computed from the nearer end in f64 and then
/// rounded. PyTorch steps in the output dtype, so its f32 values can differ
/// from these in the last bit.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_linspace(start: f64, stop: f64, num: i64, dtype: i64) -> i64 {
    if num < 0 {
        fail(&format!(
            "linspace: the number of points must not be negative, got {num}"
        ));
    }
    let out = alloc(&[num], dtype as u16);
    let step = if num > 1 {
        (stop - start) / (num - 1) as f64
    } else {
        0.0
    };
    for i in 0..num {
        let v = if num == 1 || i < num / 2 {
            start + i as f64 * step
        } else {
            stop - (num - 1 - i) as f64 * step
        };
        set(out, i as usize, v);
    }
    constant(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floored_division_and_remainder_follow_the_divisor() {
        for (x, y, q, r) in [
            (7.0, 3.0, 2.0, 1.0),
            (-7.0, 3.0, -3.0, 2.0),
            (7.0, -3.0, -3.0, -2.0),
            (-7.0, -3.0, 2.0, -1.0),
            (1.0, 0.1, 9.0, 0.09999999999999995),
        ] {
            assert_eq!(float_floordiv(x, y), q, "{x} // {y}");
            assert_eq!(float_mod(x, y), r, "{x} % {y}");
        }
        assert!(float_mod(1.0, 0.0).is_nan());
        assert_eq!(float_floordiv(-1.0, 0.0), f64::NEG_INFINITY);
        assert_eq!((int_op(OP_FLOORDIV, -7, 2), int_op(OP_MOD, -7, 2)), (-4, 1));
    }

    /// The scalar operators skip `fmod` for ordinary quotients; they must
    /// give the kernels' bits there too, not least where the rounded quotient
    /// lands on the next integer.
    #[test]
    fn scalar_floored_division_matches_the_kernels_bit_for_bit() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut draw = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let special = [0.0, -0.0, 1.0, -1.0, 0.1, -0.1, 3.0, 1e-320, -1e-320, 1e300, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        let mut pairs: Vec<(f64, f64)> =
            special.iter().flat_map(|&x| special.iter().map(move |&y| (x, y))).collect();
        for _ in 0..200_000 {
            let (a, b) = (draw(), draw());
            pairs.push((f64::from_bits(a), f64::from_bits(b)));
            // Moderate magnitudes, and dividends a few ulps from a multiple.
            let y = ((b % 2000) as f64 - 1000.0) / 7.0;
            let x = ((a % 2_000_000) as f64 - 1_000_000.0) / 13.0;
            pairs.push((x, y));
            let multiple = y * ((a >> 20) as i64 % 1_000_000) as f64;
            for ulps in -2i64..=2 {
                pairs.push((f64::from_bits(multiple.to_bits().wrapping_add_signed(ulps)), y));
            }
            // Quotients of every size, up to and past the direct path's bound.
            let large = y * ((a >> (b % 16 + 10)) as f64);
            for ulps in -2i64..=2 {
                pairs.push((f64::from_bits(large.to_bits().wrapping_add_signed(ulps)), y));
            }
        }
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        for (x, y) in pairs {
            let (q, r) = (nsl_float_floordiv(x, y), nsl_float_mod(x, y));
            assert!(same(q, float_floordiv(x, y)), "{x:e} // {y:e}: {q:e}, not {:e}", float_floordiv(x, y));
            assert!(same(r, float_mod(x, y)), "{x:e} % {y:e}: {r:e}, not {:e}", float_mod(x, y));
        }
    }

    /// A reduction over dims that are not adjacent, or are named out of
    /// order, sums exactly the elements that share the kept positions.
    #[test]
    fn reducing_listed_dims_keeps_the_others_in_order() {
        let shape = [2i64, 3, 4];
        let input = alloc(&shape, DTYPE_F64);
        for i in 0..24 {
            set(input, i, i as f64);
        }
        for named in [[2i64, 0], [-1, -3]] {
            let dims = nsl_list_new();
            named.iter().for_each(|&d| nsl_list_push(dims, d));
            for (keepdim, shape) in [(0, vec![3]), (1, vec![1, 3, 1])] {
                let out = Host::new(nsl_tensor_reduce_dims(input, dims, keepdim, 0, 0));
                assert_eq!(out.shape(), shape);
                let sums: Vec<f64> = (0..3).map(|i| out.get(i)).collect();
                assert_eq!(sums, [60.0, 92.0, 124.0]);
                let max = Host::new(nsl_tensor_reduce_dims(input, dims, keepdim, 2, 0));
                assert_eq!((max.get(0), max.get(1), max.get(2)), (15.0, 19.0, 23.0));
            }
        }
    }

    #[test]
    fn small_powers_agree_with_pow() {
        let x = [0.0f32, 1.0, -1.5, 3.0, 1e-3, 7.25, f32::INFINITY];
        for dtype in [DTYPE_F32, DTYPE_F64] {
            let input = alloc(&[x.len() as i64], dtype);
            for (i, v) in x.iter().enumerate() {
                set(input, i, f64::from(*v));
            }
            let a = Host::new(input);
            for s in [2.0, 3.0, 0.5, -1.0, -2.0] {
                let out = map_small_power(&a, dtype, s).expect("a small exponent");
                for (i, v) in x.iter().enumerate() {
                    let want = if dtype == DTYPE_F32 {
                        f64::from(v.powf(s as f32))
                    } else {
                        f64::from(*v).powf(s)
                    };
                    let got = Host::new(out).get(i);
                    let close = got == want
                        || (got.is_nan() && want.is_nan())
                        || (got - want).abs() <= want.abs() * 4e-7;
                    assert!(close, "{v} ** {s}: {got}, not {want}");
                }
                nsl_tensor_free(out);
            }
            assert!(map_small_power(&a, dtype, 1.5).is_none());
            drop(a);
            nsl_tensor_free(input);
        }
    }

    #[test]
    fn the_quick_f32_remainder_is_the_exact_one() {
        // Every pair of awkward values, then a spread of bit patterns and of
        // near-integer quotients on both sides of the fallback.
        let mut pairs = Vec::new();
        let edges = [
            0.0f32,
            -0.0,
            1.0,
            -3.0,
            0.1,
            0.3,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::MAX,
            16_777_215.0,
            16_777_216.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for x in edges {
            pairs.extend(edges.map(|y| (x, y)));
        }
        let mut state = 0x2545_f491u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for i in 1..20_000u32 {
            let y = f32::from_bits(next());
            let near = y * (i * 1_001) as f32;
            pairs.extend([
                (f32::from_bits(next()), y),
                (near, y),
                (f32::from_bits(near.to_bits().wrapping_sub(1)), y),
                (f32::from_bits(near.to_bits().wrapping_add(1)), y),
            ]);
        }
        for (x, y) in pairs {
            let (got, want) = (fmod32(x, y), x % y);
            // The sign of a zero remainder is set by `float_mod32`.
            assert!(
                got == want || (got.is_nan() && want.is_nan()),
                "{x:e} % {y:e}: {got:e}, not {want:e}"
            );
        }
    }

    #[test]
    fn lane_extremes_agree_with_a_plain_scan() {
        // Few distinct values, so that ties and NaNs are common, over lanes
        // shorter and longer than the sixteen compared at a time.
        let values = [0.0f32, -0.0, 1.0, -1.0, 2.0, f32::NEG_INFINITY, f32::NAN];
        let x: Vec<f32> = (0..2 * 41 * 3)
            .map(|i: usize| values[(i * 31 + i * i / 7) % values.len()])
            .collect();
        for (outer, n, inner) in [(2, 41, 3), (6, 41, 1), (82, 3, 1), (1, 246, 1), (1, 7, 2)] {
            for (min, nan) in [(false, false), (false, true), (true, false), (true, true)] {
                let better = |v: f32, than: f32| if min { v < than } else { v > than };
                let worst = if min {
                    f32::INFINITY
                } else {
                    f32::NEG_INFINITY
                };
                let mut want = Vec::new();
                for o in 0..outer {
                    for k in 0..inner {
                        let lane: Vec<f32> = (0..n).map(|j| x[(o * n + j) * inner + k]).collect();
                        let top = lane
                            .iter()
                            .fold(worst, |t, &v| if better(v, t) { v } else { t });
                        let first_nan = lane.iter().position(|v| v.is_nan()).filter(|_| nan);
                        want.push(
                            first_nan
                                .or_else(|| lane.iter().position(|&v| v == top))
                                .unwrap_or(0),
                        );
                    }
                }
                let mode = if nan { Nan::Wins } else { Nan::Skipped };
                let got = extreme::positions(&x, (outer, n, inner), min, mode);
                assert_eq!(got, want, "({outer}, {n}, {inner}) min={min} nan={nan}");
            }
        }
    }

    /// The contiguous and the side-by-side scan pass over a NaN alike when
    /// nothing else beats the starting value.
    #[test]
    fn a_passed_over_nan_is_not_the_answer_among_infinities() {
        const N: f32 = f32::NAN;
        const L: f32 = f32::NEG_INFINITY;
        const H: f32 = f32::INFINITY;
        for (lane, min, expected) in [
            ([N, L, L], false, 1),
            ([N, H, H], true, 1),
            ([L, N, L], false, 0),
            ([N, N, N], false, 0),
        ] {
            let pairs: Vec<f32> = lane.iter().flat_map(|&v| [v, v]).collect();
            assert_eq!(extreme::positions(&lane, (1, 3, 1), min, Nan::Skipped), [expected]);
            assert_eq!(
                extreme::positions(&pairs, (1, 3, 2), min, Nan::Skipped),
                [expected, expected],
                "{lane:?}"
            );
        }
    }

    #[test]
    fn bounded_draws_stay_in_range_and_cover_it() {
        crate::sampling::nsl_manual_seed(3);
        let mut seen = [false; 5];
        for _ in 0..200 {
            seen[below(5) as usize] = true;
        }
        assert_eq!(seen, [true; 5]);
    }
}
