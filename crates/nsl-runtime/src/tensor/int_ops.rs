//! Arithmetic on int32 and u16 tensors (the token ids a `DataLoader` or
//! `load_mmap` gives), on the host. NSL has no int64 tensor, so:
//!
//! - integer with integer (`+`, `-`, `*`, `-x`, `abs`, `relu`) gives int32,
//!   and a result that does not fit is refused;
//! - integer with a number, `/`, and the float functions (`exp`, `sigmoid`,
//!   ...) give f32, as `x + 1` always has. A value f32 cannot hold exactly
//!   (beyond 2^24) is refused, never rounded: `.to(f64)` keeps it;
//! - `sum` and `cumsum` give f64, `mean` gives f32;
//! - `.to(f32)` and the other casts round, as every cast does.
//!
//! Every function returns a new tensor and leaves its operands alone. None
//! records on the autodiff tape: an integer has no gradient.

use super::{nsl_tensor_contiguous, nsl_tensor_free, NslTensor};
use super::{DTYPE_F32, DTYPE_F64, DTYPE_I32, DTYPE_U16_TOKEN};
use crate::autodiff::TapePause;
use crate::cpu::{create_tensor_with_shape_rs_dtype, BroadcastPlan};
use crate::fatal::{die, Fatal};

/// The largest magnitude up to which f64 holds every integer.
const F64_EXACT: i64 = 1 << 53;

pub(crate) fn is_int(dtype: u16) -> bool {
    dtype == DTYPE_I32 || dtype == DTYPE_U16_TOKEN
}

/// Whether `a` is an integer tensor in host memory.
pub(crate) fn host_int(a: i64) -> bool {
    let t = NslTensor::from_ptr_ref(a);
    t.device == 0 && is_int(t.dtype)
}

/// Refuse an op that has no meaning for an integer tensor.
pub(crate) fn refuse(what: &str, a: i64) -> ! {
    let name = crate::checkpoint::checkpoint_dtype_name(NslTensor::from_ptr_ref(a).dtype);
    die(
        Fatal::UnsupportedDtype,
        &format!("{what}: not defined for {name} tensors; convert with `.to(f32)` first"),
    )
}

/// A contiguous copy (or the tensor itself, retained) that is released when
/// dropped.
struct Rows(i64);

impl Rows {
    fn new(a: i64) -> Rows {
        // The copy of a view is private: nothing for the tape.
        let _untaped = TapePause::new();
        Rows(nsl_tensor_contiguous(a))
    }

    fn t(&self) -> &NslTensor {
        NslTensor::from_ptr_ref(self.0)
    }

    fn get(&self, i: usize) -> i64 {
        let t = self.t();
        // SAFETY: a contiguous host tensor holds `len` elements of its dtype,
        // and every caller indexes below `len`.
        unsafe {
            if t.dtype == DTYPE_I32 {
                i64::from(*(t.data as *const i32).add(i))
            } else {
                i64::from(*(t.data as *const u16).add(i))
            }
        }
    }

    fn shape(&self) -> Vec<i64> {
        let t = self.t();
        (0..t.ndim as usize).map(|i| unsafe { *t.shape.add(i) }).collect()
    }
}

impl Drop for Rows {
    fn drop(&mut self) {
        nsl_tensor_free(self.0);
    }
}

/// Call `f` with every element of `a` (contiguous) and its position. The
/// dtype is chosen out here, so each loop is compiled for one.
#[inline(always)]
fn each(a: &Rows, mut f: impl FnMut(usize, i32)) {
    let t = a.t();
    let len = t.len as usize;
    if len == 0 {
        return;
    }
    // SAFETY: a contiguous host tensor holds `len` elements of its dtype.
    unsafe {
        if t.dtype == DTYPE_I32 {
            for (i, &v) in std::slice::from_raw_parts(t.data as *const i32, len).iter().enumerate() {
                f(i, v);
            }
        } else {
            for (i, &v) in std::slice::from_raw_parts(t.data as *const u16, len).iter().enumerate() {
                f(i, i32::from(v));
            }
        }
    }
}

/// A new host tensor of `shape` whose elements the caller fills.
fn blank<T>(shape: &[i64], dtype: u16) -> (i64, *mut T) {
    let out = create_tensor_with_shape_rs_dtype(shape, dtype);
    let data = NslTensor::from_ptr_ref(out).data as *mut T;
    (out, data)
}

#[cold]
fn inexact(what: &str, v: i64) -> ! {
    die(
        Fatal::UnsupportedDtype,
        &format!(
            "{what}: the integer {v} cannot be held exactly in f32, the dtype of the result; \
             convert the tensor with `.to(f64)` first"
        ),
    )
}

#[cold]
fn overflow(what: &str) -> ! {
    die(
        Fatal::UnsupportedDtype,
        &format!("{what}: an int32 result overflows; convert the tensor with `.to(f64)` first"),
    )
}

/// The first element f32 cannot hold exactly, if any.
fn check_exact_f32(a: &Rows, what: &str) {
    if a.t().dtype == DTYPE_U16_TOKEN {
        return;
    }
    let mut bad = None;
    each(a, |_, v| {
        // `v as f32` rounds to an integer, which an i64 holds.
        if i64::from(v) != (v as f32) as i64 {
            bad = Some(v);
        }
    });
    if let Some(v) = bad {
        inexact(what, i64::from(v));
    }
}

/// `a` as f32 or f64, exactly: a value the target cannot hold is refused.
pub(crate) fn to_float(a: i64, target: u16, what: &str) -> i64 {
    let a = Rows::new(a);
    if target == DTYPE_F32 {
        check_exact_f32(&a, what);
    }
    cast_rows(&a, target)
}

fn cast_rows(a: &Rows, target: u16) -> i64 {
    let shape = a.shape();
    if target == DTYPE_F64 {
        let (out, data) = blank::<f64>(&shape, DTYPE_F64);
        // SAFETY: `data` holds as many elements as `a`.
        each(a, |i, v| unsafe { *data.add(i) = f64::from(v) });
        out
    } else {
        let (out, data) = blank::<f32>(&shape, DTYPE_F32);
        // SAFETY: as above.
        each(a, |i, v| unsafe { *data.add(i) = v as f32 });
        out
    }
}

/// `.to(dtype)` of an integer tensor: an explicit cast, so it rounds.
pub(crate) fn cast(a: i64, target: u16) -> i64 {
    let a = Rows::new(a);
    match target {
        DTYPE_F32 | DTYPE_F64 => cast_rows(&a, target),
        half => {
            // Every value rounds once to 16 bits from the exact f64.
            let wide = cast_rows(&a, DTYPE_F64);
            let out = super::precision_cast::convert_untaped(wide, half);
            nsl_tensor_free(wide);
            out
        }
    }
}

/// `tensor <op> number` as f32, `f` being the op in f64. With `whole` (a
/// small whole number added, subtracted or multiplied by) the integer result
/// has to be one f32 holds, as the operands do; otherwise it rounds, as any
/// float result does.
pub(crate) fn map_f32(a: i64, what: &str, whole: bool, f: impl Fn(f64) -> f64) -> i64 {
    let a = Rows::new(a);
    check_exact_f32(&a, what);
    let (out, data) = blank::<f32>(&a.shape(), DTYPE_F32);
    each(&a, |i, v| {
        let exact = f(f64::from(v));
        let r = exact as f32;
        if whole && f64::from(r) != exact {
            inexact(what, exact as i64);
        }
        // SAFETY: `data` holds as many elements as `a`.
        unsafe { *data.add(i) = r };
    });
    out
}

/// Whether adding, subtracting or multiplying by `s` is meant as integer
/// arithmetic, so that its result must not round.
pub(crate) fn is_small_whole(s: f64) -> bool {
    s.fract() == 0.0 && s.abs() <= (1u32 << 24) as f64
}

/// `f` of each element, as int32.
pub(crate) fn map_int(a: i64, what: &str, f: impl Fn(i64) -> i64) -> i64 {
    let a = Rows::new(a);
    let (out, data) = blank::<i32>(&a.shape(), DTYPE_I32);
    each(&a, |i, v| match i32::try_from(f(i64::from(v))) {
        // SAFETY: `data` holds as many elements as `a`.
        Ok(r) => unsafe { *data.add(i) = r },
        Err(_) => overflow(what),
    });
    out
}

/// `f` of each pair of elements, broadcast, as int32.
pub(crate) fn pair_int(a: i64, b: i64, what: &str, f: impl Fn(i64, i64) -> i64) -> i64 {
    let (a, b) = (Rows::new(a), Rows::new(b));
    let plan = BroadcastPlan::new(a.t(), b.t(), what);
    let (out, data) = blank::<i32>(plan.out_shape(), DTYPE_I32);
    plan.walk(|i, ia, ib| match i32::try_from(f(a.get(ia), b.get(ib))) {
        // SAFETY: the plan visits each element of the output once.
        Ok(r) => unsafe { *data.add(i) = r },
        Err(_) => overflow(what),
    });
    out
}

/// `a / b` of two integer tensors, broadcast: true division, in f32.
pub(crate) fn quotient(a: i64, b: i64, what: &str) -> i64 {
    let (a, b) = (Rows::new(a), Rows::new(b));
    check_exact_f32(&a, what);
    check_exact_f32(&b, what);
    let plan = BroadcastPlan::new(a.t(), b.t(), what);
    let (out, data) = blank::<f32>(plan.out_shape(), DTYPE_F32);
    // SAFETY: as in `pair_int`.
    plan.walk(|i, ia, ib| unsafe { *data.add(i) = a.get(ia) as f32 / b.get(ib) as f32 });
    out
}

fn sum_f64(total: i64, what: &str) -> f64 {
    if total.unsigned_abs() > F64_EXACT as u64 {
        die(
            Fatal::UnsupportedDtype,
            &format!("{what}: the sum {total} is beyond 2^53, the largest integer f64 holds exactly"),
        );
    }
    total as f64
}

/// `(outer, n, inner)` around axis `dim`, which is checked; `dim` -1 with
/// `whole` is every element.
fn axis(what: &str, shape: &[i64], dim: i64) -> usize {
    let ndim = shape.len() as i64;
    let d = if dim < 0 { dim + ndim } else { dim };
    if !(0..ndim).contains(&d) {
        die(
            Fatal::ShapeMismatch,
            &format!("{what}: dimension {dim} is out of range for a {ndim}-D tensor"),
        );
    }
    d as usize
}

/// `sum` or `mean` of an integer tensor, over everything (`dim` -1) or along
/// `dim`. The sum is exact and f64; the mean is rounded once, to f32.
pub(crate) fn reduce(a: i64, dim: i64, keepdim: bool, mean: bool) -> i64 {
    let what = if mean { "mean" } else { "sum" };
    let a = Rows::new(a);
    let shape = a.shape();
    let dtype = if mean { DTYPE_F32 } else { DTYPE_F64 };
    // The mean of nothing is 0/0, NaN, as of floats.
    let finish = |total: i64, n: usize| {
        let total = sum_f64(total, what);
        if mean { total / n as f64 } else { total }
    };
    if dim == -1 {
        let mut total = 0i64;
        each(&a, |_, v| total += i64::from(v));
        let value = finish(total, a.t().len as usize);
        return super::creation::create_scalar_tensor_dtype(value, dtype);
    }
    let d = axis(what, &shape, dim);
    let (outer, n, inner) = super::reduction::around_axis(&shape, d);
    let mut totals = vec![0i64; outer * inner];
    if a.t().len > 0 {
        each(&a, |i, v| totals[i / (n * inner) * inner + i % inner] += i64::from(v));
    }
    let mut out_shape = shape;
    if keepdim {
        out_shape[d] = 1;
    } else {
        out_shape.remove(d);
    }
    let out = create_scalar_or_shaped(&out_shape, dtype);
    let t = NslTensor::from_ptr_ref(out);
    for (i, &total) in totals.iter().enumerate() {
        t.write_scalar_from_f64(i, finish(total, n));
    }
    out
}

fn create_scalar_or_shaped(shape: &[i64], dtype: u16) -> i64 {
    if shape.is_empty() {
        super::creation::create_scalar_tensor_dtype(0.0, dtype)
    } else {
        create_tensor_with_shape_rs_dtype(shape, dtype)
    }
}

/// The running sums along `dim`, exact and f64.
pub(crate) fn cumsum(a: i64, dim: i64) -> i64 {
    let a = Rows::new(a);
    let shape = a.shape();
    let d = axis("cumsum", &shape, dim);
    let (outer, n, inner) = super::reduction::around_axis(&shape, d);
    let (out, data) = blank::<f64>(&shape, DTYPE_F64);
    for o in 0..outer {
        for k in 0..inner {
            let mut total = 0i64;
            for j in 0..n {
                let at = (o * n + j) * inner + k;
                total += a.get(at);
                // SAFETY: `at` is below `outer * n * inner`, the tensor's size.
                unsafe { *data.add(at) = sum_f64(total, "cumsum") };
            }
        }
    }
    out
}

/// A new host tensor with the values of `a` as f64, for a kernel that only
/// reads them.
pub(crate) fn widened(a: i64) -> i64 {
    cast_rows(&Rows::new(a), DTYPE_F64)
}

/// `term` of each element of a host integer tensor, in order.
pub(crate) fn values(a: i64) -> Vec<f64> {
    let a = Rows::new(a);
    let mut out = vec![0.0; a.t().len as usize];
    each(&a, |i, v| out[i] = f64::from(v));
    out
}
