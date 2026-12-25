//! Native CPU forms of the standard library's `adam_step`, `adamw_step` and
//! `sgd_step` (`stdlib/nsl/optim/`).
//!
//! The stdlib writes each step as tensor expressions. An AdamW step allocates
//! 15 tensors the size of the parameter and makes 18 passes over memory; a
//! kernel here computes the same values in one pass, in place.
//!
//! The compiler puts a call to a kernel at the top of a step function only
//! when the function is exactly the program the kernel implements
//! (`nsl-codegen/src/native_optim.rs`). A kernel takes dense, same-shaped,
//! non-overlapping f32 or f64 tensors in CPU memory while nothing is recording
//! the ops. For anything else it returns 0 without touching an operand, and
//! the function's own body runs.
//!
//! The results must equal the tensor ops' to the bit, so each operation here
//! rounds where theirs does:
//! - a scalar operand is narrowed to the element type before it is used
//!   (`add_scalar`, `mul_scalar`);
//! - a tensor-tensor op widens both sides to f64 and rounds the result once
//!   (`cpu::tensor_elementwise_op`);
//! - nothing is fused into a multiply-add, and no two scalars are folded
//!   together.
//!
//! A change to the arithmetic of those ops, or to a stdlib step, has to be
//! made here too. `nsl-cli/tests/native_optim_gate.rs` compares the two, bit
//! for bit.

use std::ops::{Add, Mul};

use crate::par::Shared;
use crate::power::nsl_pow_float;
use crate::tensor::{NslTensor, DTYPE_F32, DTYPE_F64};

/// f32 or f64, computing as the tensor ops do for that dtype.
trait Elem: Copy + Send + Sync + Add<Output = Self> + Mul<Output = Self> {
    /// A scalar operand, as `add_scalar` and `mul_scalar` read it.
    fn scalar(s: f64) -> Self;
    fn sqrt(self) -> Self;
    fn widen(self) -> f64;
    fn narrow(v: f64) -> Self;
}

impl Elem for f32 {
    #[inline(always)]
    fn scalar(s: f64) -> Self {
        s as f32
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    #[inline(always)]
    fn widen(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn narrow(v: f64) -> Self {
        v as f32
    }
}

impl Elem for f64 {
    #[inline(always)]
    fn scalar(s: f64) -> Self {
        s
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline(always)]
    fn widen(self) -> f64 {
        self
    }
    #[inline(always)]
    fn narrow(v: f64) -> Self {
        v
    }
}

// The tensor-tensor ops.

#[inline(always)]
fn add<T: Elem>(a: T, b: T) -> T {
    T::narrow(a.widen() + b.widen())
}

#[inline(always)]
fn sub<T: Elem>(a: T, b: T) -> T {
    T::narrow(a.widen() - b.widen())
}

#[inline(always)]
fn mul<T: Elem>(a: T, b: T) -> T {
    T::narrow(a.widen() * b.widen())
}

#[inline(always)]
fn div<T: Elem>(a: T, b: T) -> T {
    T::narrow(a.widen() / b.widen())
}

/// The operands of one step, checked to be safe to work on in place.
struct Operands<const N: usize> {
    dtype: u16,
    len: usize,
    data: [*mut u8; N],
}

/// Index of the gradient, the one operand a step only reads.
const GRADIENT: usize = 1;

/// The data of a step's operands (`[param, gradient, state...]`), or `None`
/// when the step has to run as tensor ops.
///
/// `None` covers every case where those ops would do something a loop over
/// the elements does not: record on the autodiff tape or in an ONNX trace,
/// run on a GPU, broadcast, read through strides, convert a dtype, or refuse
/// to write borrowed storage. Operands that share memory are declined too,
/// since each op of the chain reads them after the writes of the one before.
fn in_place_operands<const N: usize>(handles: [i64; N]) -> Option<Operands<N>> {
    if crate::autodiff::is_recording() {
        return None;
    }
    #[cfg(feature = "interop")]
    if crate::trace::is_tracing() {
        return None;
    }
    let tensors = handles.map(NslTensor::from_ptr_ref);
    let first = tensors[0];
    let size = match first.dtype {
        DTYPE_F32 => std::mem::size_of::<f32>(),
        DTYPE_F64 => std::mem::size_of::<f64>(),
        _ => return None,
    };
    let len = usize::try_from(first.len).ok().filter(|&n| n > 0)?;
    for (i, t) in tensors.iter().enumerate() {
        let dense = t.device == 0
            && t.dtype == first.dtype
            && t.len == first.len
            && t.shape_eq(first)
            && t.is_contiguous();
        if !dense || (i != GRADIENT && !t.has_writable_storage()) {
            return None;
        }
        // Tensors mapped from a file need not be aligned.
        if t.data.is_null() || !(t.data as usize).is_multiple_of(size) {
            return None;
        }
    }
    let data = tensors.map(|t| t.data as *mut u8);
    let bytes = len.checked_mul(size)?;
    for (i, a) in data.iter().enumerate() {
        if data[i + 1..].iter().any(|b| (*a as usize).abs_diff(*b as usize) < bytes) {
            return None;
        }
    }
    Some(Operands { dtype: first.dtype, len, data })
}

/// The scalars of an Adam step, each narrowed as the op that takes it does.
#[derive(Clone, Copy)]
struct Adam<T> {
    beta1: T,
    one_minus_beta1: T,
    beta2: T,
    one_minus_beta2: T,
    /// `1 / (1 - beta1 ** t)`
    unbias_m: T,
    /// `1 / (1 - beta2 ** t)`
    unbias_v: T,
    lr: T,
    eps: T,
    /// `1 - lr * weight_decay`, when there is decay.
    keep: Option<T>,
}

impl<T: Elem> Adam<T> {
    fn new(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64, t: f64) -> Self {
        Adam {
            beta1: T::scalar(beta1),
            one_minus_beta1: T::scalar(1.0 - beta1),
            beta2: T::scalar(beta2),
            one_minus_beta2: T::scalar(1.0 - beta2),
            // `**` on two floats compiles to `nsl_pow_float`.
            unbias_m: T::scalar(1.0 / (1.0 - nsl_pow_float(beta1, t))),
            unbias_v: T::scalar(1.0 / (1.0 - nsl_pow_float(beta2, t))),
            lr: T::scalar(lr),
            eps: T::scalar(eps),
            keep: (weight_decay > 0.0).then(|| T::scalar(1.0 - lr * weight_decay)),
        }
    }

    /// One element: the new `(param, m, v)`.
    #[inline(always)]
    fn step(&self, p: T, g: T, m: T, v: T) -> (T, T, T) {
        let m = add(m * self.beta1, g * self.one_minus_beta1);
        let v = add(v * self.beta2, mul(g * self.one_minus_beta2, g));
        let m_hat = m * self.unbias_m;
        let v_hat = v * self.unbias_v;
        let update = div(m_hat * self.lr, v_hat.sqrt() + self.eps);
        let p = match self.keep {
            Some(keep) => sub(p * keep, update),
            None => sub(p, update),
        };
        (p, m, v)
    }
}

/// The scalars of an SGD step.
#[derive(Clone, Copy)]
struct Sgd<T> {
    momentum: T,
    one_minus_dampening: T,
    nesterov: bool,
    lr: T,
    keep: Option<T>,
}

impl<T: Elem> Sgd<T> {
    fn new(lr: f64, momentum: f64, dampening: f64, weight_decay: f64, nesterov: bool) -> Self {
        Sgd {
            momentum: T::scalar(momentum),
            one_minus_dampening: T::scalar(1.0 - dampening),
            nesterov,
            lr: T::scalar(lr),
            keep: (weight_decay > 0.0).then(|| T::scalar(1.0 - lr * weight_decay)),
        }
    }

    /// One element: the new `(param, velocity)`.
    #[inline(always)]
    fn step(&self, p: T, g: T, velocity: T) -> (T, T) {
        let velocity = add(velocity * self.momentum, g * self.one_minus_dampening);
        let update = if self.nesterov { add(g, velocity * self.momentum) } else { velocity };
        let p = match self.keep {
            Some(keep) => sub(p * keep, update * self.lr),
            None => sub(p, update * self.lr),
        };
        (p, velocity)
    }
}

/// Rough cost of one element, for `par::split`.
const ADAM_NS: usize = 2;
const SGD_NS: usize = 1;

/// # Safety
/// `ops` must be what [`in_place_operands`] returned for tensors of element
/// type `T` that are still alive.
unsafe fn adam<T: Elem>(ops: Operands<4>, s: Adam<T>) {
    let [p, g, m, v] = ops.data.map(|d| Shared(d as *mut T));
    crate::par::split(ops.len, ADAM_NS, move |r| {
        let n = r.len();
        // SAFETY: each buffer holds `len` aligned elements, no two overlap,
        // and every thread has its own range of them.
        let (p, g, m, v) = unsafe {
            (
                std::slice::from_raw_parts_mut(p.at(r.start), n),
                std::slice::from_raw_parts(g.at(r.start), n),
                std::slice::from_raw_parts_mut(m.at(r.start), n),
                std::slice::from_raw_parts_mut(v.at(r.start), n),
            )
        };
        for (((p, &g), m), v) in p.iter_mut().zip(g).zip(m).zip(v) {
            (*p, *m, *v) = s.step(*p, g, *m, *v);
        }
    });
}

/// # Safety
/// As for [`adam`].
unsafe fn sgd<T: Elem>(ops: Operands<3>, s: Sgd<T>) {
    let [p, g, v] = ops.data.map(|d| Shared(d as *mut T));
    crate::par::split(ops.len, SGD_NS, move |r| {
        let n = r.len();
        // SAFETY: as in `adam`.
        let (p, g, v) = unsafe {
            (
                std::slice::from_raw_parts_mut(p.at(r.start), n),
                std::slice::from_raw_parts(g.at(r.start), n),
                std::slice::from_raw_parts_mut(v.at(r.start), n),
            )
        };
        for ((p, &g), v) in p.iter_mut().zip(g).zip(v) {
            (*p, *v) = s.step(*p, g, *v);
        }
    });
}

/// The stdlib's `adam_step` and `adamw_step`, which have one body: moments
/// `m` and `v`, bias correction for step `t`, and decoupled decay when
/// `weight_decay > 0`.
///
/// Returns 1 after updating `param`, `m` and `v`, or 0 having done nothing.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)] // the stdlib function's parameters
pub extern "C" fn nsl_optim_adam_step(
    param: i64,
    gradient: i64,
    m: i64,
    v: i64,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    t: f64,
) -> i64 {
    let Some(ops) = in_place_operands([param, gradient, m, v]) else {
        return 0;
    };
    // SAFETY: the dtype chosen here is the one `ops` was checked for, and the
    // caller holds the tensors for the call.
    unsafe {
        if ops.dtype == DTYPE_F32 {
            adam::<f32>(ops, Adam::new(lr, beta1, beta2, eps, weight_decay, t));
        } else {
            adam::<f64>(ops, Adam::new(lr, beta1, beta2, eps, weight_decay, t));
        }
    }
    1
}

/// The stdlib's `sgd_step`: momentum with dampening, optional Nesterov
/// lookahead, and decoupled decay when `weight_decay > 0`.
///
/// Returns 1 after updating `param` and `velocity`, or 0 having done nothing.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)] // the stdlib function's parameters
pub extern "C" fn nsl_optim_sgd_step(
    param: i64,
    gradient: i64,
    velocity: i64,
    lr: f64,
    momentum: f64,
    dampening: f64,
    weight_decay: f64,
    nesterov: i8,
) -> i64 {
    let Some(ops) = in_place_operands([param, gradient, velocity]) else {
        return 0;
    };
    let nesterov = nesterov != 0;
    // SAFETY: as in `nsl_optim_adam_step`.
    unsafe {
        if ops.dtype == DTYPE_F32 {
            sgd::<f32>(ops, Sgd::new(lr, momentum, dampening, weight_decay, nesterov));
        } else {
            sgd::<f64>(ops, Sgd::new(lr, momentum, dampening, weight_decay, nesterov));
        }
    }
    1
}

#[cfg(test)]
#[path = "optim_step_tests.rs"]
mod tests;
