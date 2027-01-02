//! Tensor activation and elementwise math operations: relu, sigmoid, tanh, gelu, silu,
//! exp, log, sqrt, abs, sign, clamp.

use std::ffi::c_void;
use std::sync::atomic::Ordering;

use crate::autodiff;
use crate::memory::checked_alloc;
use crate::vmath;

use super::int_ops;
use super::halfprec;
use super::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, nsl_tensor_contiguous,
    nsl_tensor_free, NslTensor, DTYPE_FP16,
};

// === Elementwise loops ===

/// Rough cost of one element in ns, f32 then f64, which decides when threads
/// are worth it.
type Cost = [usize; 2];
const CHEAP: Cost = [1, 1];
/// `exp`, `tanh` and what is built from them: `vmath` loops for f32, a libm
/// call for f64.
const EXP: Cost = [1, 10];
const TANH: Cost = [2, 20];
/// A libm call for either dtype.
const LIBM: Cost = [10, 10];
/// What converting one f16 or bf16 element in and out adds to the f32 cost.
const HALF_NS: usize = 4;

/// A new tensor with the last operand's shape and dtype. Each element is
/// computed from the operands' elements at the same position. The operands
/// have the same shape and the same float dtype; views are fine. f16 and bf16
/// compute in f32 with `f32_op` and round each result once.
///
/// The ops should own what they use (`move`). Each thread works on local
/// copies of them and of the pointers, so that the compiler can keep all of
/// it in registers and vectorise the loop.
fn map_new<const N: usize>(
    operands: [i64; N],
    [f32_ns, f64_ns]: Cost,
    f32_op: impl Fn([f32; N]) -> f32 + Sync + Copy,
    f64_op: impl Fn([f64; N]) -> f64 + Sync + Copy,
) -> i64 {
    let rows = operands.map(nsl_tensor_contiguous);
    let like = NslTensor::from_ptr_ref(rows[N - 1]);
    let len = like.len as usize;
    let data = if like.dtype == super::DTYPE_F32 {
        let src = rows.map(|p| NslTensor::from_ptr_ref(p).data_f32() as *const f32);
        let dst = checked_alloc(len * std::mem::size_of::<f32>()) as *mut f32;
        // SAFETY: every operand has `len` elements and `dst` is new.
        unsafe { vmath::map_into(src, dst, len, f32_ns, f32_op) };
        dst as *mut c_void
    } else if halfprec::is_half(like.dtype) {
        let dtype = like.dtype;
        let src = rows.map(|p| {
            let t = NslTensor::from_ptr_ref(p);
            // An f32 gradient against a half input would be read as half.
            assert!(t.dtype == dtype, "elementwise op: dtype mismatch ({} and {dtype})", t.dtype);
            t.data as *const u16
        });
        let dst = checked_alloc(len * std::mem::size_of::<u16>()) as *mut u16;
        let ns = f32_ns + HALF_NS;
        // SAFETY: as above.
        unsafe {
            if dtype == DTYPE_FP16 {
                vmath::map_into(src, dst, len, ns, move |x| {
                    f32_to_f16_bits(f32_op(x.map(f16_bits_to_f32)))
                });
            } else {
                vmath::map_into(src, dst, len, ns, move |x| {
                    f32_to_bf16_bits(f32_op(x.map(bf16_bits_to_f32)))
                });
            }
        }
        dst as *mut c_void
    } else {
        let src = rows.map(|p| NslTensor::from_ptr_ref(p).data_f64() as *const f64);
        let dst = checked_alloc(len * std::mem::size_of::<f64>()) as *mut f64;
        // SAFETY: as above.
        unsafe { vmath::map_into(src, dst, len, f64_ns, f64_op) };
        dst as *mut c_void
    };
    let shape = NslTensor::copy_shape(like.shape, like.ndim);
    let strides = NslTensor::compute_strides(shape, like.ndim);
    let out = NslTensor::publish(Box::new(NslTensor::new(
        data, shape, strides, like.ndim, like.len, like.device, like.dtype, 1, 0,
    )));
    for p in rows {
        nsl_tensor_free(p);
    }
    out
}

/// Replaces every element of a float host tensor.
fn map_in_place(
    t: &NslTensor,
    [f32_ns, f64_ns]: Cost,
    f32_op: impl Fn(f32) -> f32 + Sync + Copy,
    f64_op: impl Fn(f64) -> f64 + Sync + Copy,
) {
    let len = t.len as usize;
    // SAFETY: the tensor holds `len` elements of its dtype, and the caller of
    // an in-place op has no other use for them meanwhile.
    if t.dtype == super::DTYPE_F32 {
        unsafe { vmath::map_in_place(t.data_f32(), len, f32_ns, f32_op) };
    } else if halfprec::is_half(t.dtype) {
        // Rounds each f32 result once.
        crate::elementwise::map_dtype_in_place(t, f32_op, f64_op);
    } else {
        unsafe { vmath::map_in_place(t.data_f64(), len, f64_ns, f64_op) };
    }
}

// === Unary ops ===

/// A unary op of an integer tensor: with `keep`, the int32 result (`abs`,
/// `relu`, `sign`, as PyTorch); without, the float function of the tensor's
/// values in f32, which `op` computes.
pub(super) fn unary_of_int(
    a: i64,
    name: &str,
    keep: Option<fn(i64) -> i64>,
    op: extern "C" fn(i64) -> i64,
) -> i64 {
    let name = name.trim_start_matches("nsl_tensor_").trim_end_matches("_act");
    if let Some(f) = keep {
        return int_ops::map_int(a, name, f);
    }
    // An integer has no gradient, and the tape would keep the copy alive.
    let _untaped = autodiff::TapePause::new();
    let wide = int_ops::to_float(a, super::DTYPE_F32, name);
    let out = op(wide);
    nsl_tensor_free(wide);
    out
}

/// What the tape keeps alive for an op's backward pass.
enum Saves {
    Input,
    Output,
}

type TapeEntry = (Saves, fn(i64, i64) -> autodiff::TapeOp);

fn record_unary(a: i64, out: i64, tape: Option<TapeEntry>) {
    if let Some((saves, op)) = tape && autodiff::is_recording() {
        let saved = match saves {
            Saves::Input => a,
            Saves::Output => out,
        };
        NslTensor::from_ptr_ref(saved).refcount.fetch_add(1, Ordering::SeqCst);
        autodiff::maybe_record(op(a, out));
    }
}

/// Defines a unary op's two entry points from one formula: `$name`, which
/// returns a new tensor, and `$inplace`, which overwrites its input.
///
/// Only the compiler may choose `$inplace`, for a tensor it proved has no
/// other use. `$name` must not decide that from a reference count of 1: a
/// variable or a model field also holds one reference, and reading it takes no
/// second one. When `$name` did so, `print(sum(abs(m.wq)))` replaced the
/// model's weights with their absolute values.
macro_rules! unary_op {
    ($name:ident, $inplace:ident, $ptx:ident, $kernel:literal, $ns:expr, $f32:expr, $f64:expr,
     int: $int:expr, tape: $tape:expr $(, trace: $trace:ident)?) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(a: i64) -> i64 {
            if int_ops::host_int(a) {
                return unary_of_int(a, stringify!($name), $int, $name);
            }
            if NslTensor::from_ptr_ref(a).device > 0 {
                #[cfg(feature = "cuda")]
                {
                    let kernel = crate::cuda::kernels::$ptx();
                    let out = crate::cuda::gpu_elementwise_unary(a, kernel, $kernel, $name);
                    record_unary(a, out, $tape);
                    return out;
                }
                #[cfg(not(feature = "cuda"))]
                crate::fatal::cuda_not_compiled();
            }
            super::fbip_record_alloc();
            let (f32_op, f64_op) = ($f32, $f64);
            let out = map_new([a], $ns, |[x]| f32_op(x), |[x]| f64_op(x));
            record_unary(a, out, $tape);
            $(
                #[cfg(feature = "interop-onnx")]
                crate::trace::record(crate::trace::OpType::$trace, &[a], out, vec![]);
            )?
            out
        }
        unary_op!(@inplace $inplace, $ptx, $kernel, $ns, $f32, $f64);
    };
    (@inplace $inplace:ident, $ptx:ident, $kernel:literal, $ns:expr, $f32:expr, $f64:expr) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $inplace(a: i64) -> i64 {
            let t = NslTensor::from_ptr_ref(a);
            if t.device > 0 {
                #[cfg(feature = "cuda")]
                crate::cuda::gpu_elementwise_unary_inplace(a, crate::cuda::kernels::$ptx(), $kernel);
                #[cfg(not(feature = "cuda"))]
                crate::fatal::cuda_not_compiled();
            } else {
                if int_ops::is_int(t.dtype) {
                    int_ops::refuse(stringify!($inplace).trim_start_matches("nsl_tensor_"), a);
                }
                map_in_place(t, $ns, $f32, $f64);
            }
            super::fbip_record_reuse();
            a
        }
    };
}

unary_op!(
    nsl_tensor_exp, nsl_tensor_exp_inplace, exp_f32_ptx, "nsl_exp_f32\0", EXP,
    vmath::exp_f32, vmath::exp_f64,
    int: None,
    tape: Some((Saves::Output, |a, out| autodiff::TapeOp::Exp { a, out, saved_out: out })), trace: Exp
);
unary_op!(
    nsl_tensor_log, nsl_tensor_log_inplace, log_f32_ptx, "nsl_log_f32\0", LIBM,
    f32::ln, f64::ln,
    int: None,
    tape: Some((Saves::Input, |a, out| autodiff::TapeOp::Log { a, out, saved_a: a })), trace: Log
);
unary_op!(
    nsl_tensor_sqrt, nsl_tensor_sqrt_inplace, sqrt_f32_ptx, "nsl_sqrt_f32\0", CHEAP,
    f32::sqrt, f64::sqrt,
    int: None,
    tape: Some((Saves::Output, |a, out| autodiff::TapeOp::Sqrt { a, out, saved_out: out })), trace: Sqrt
);
unary_op!(
    nsl_tensor_abs, nsl_tensor_abs_inplace, abs_f32_ptx, "nsl_abs_f32\0", CHEAP,
    f32::abs, f64::abs,
    int: Some(i64::abs),
    tape: Some((Saves::Input, |a, out| autodiff::TapeOp::Abs { a, out, saved_a: a }))
);
// Not differentiable, so nothing is recorded. A NaN is neither positive,
// negative nor zero and stays itself, as in NumPy (the GPU kernel gives 0).
unary_op!(
    nsl_tensor_sign, nsl_tensor_sign_inplace, sign_f32_ptx, "nsl_sign_f32\0", CHEAP,
    |x: f32| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else if x == 0.0 { 0.0 } else { x },
    |x: f64| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else if x == 0.0 { 0.0 } else { x },
    int: Some(i64::signum),
    tape: None
);
// `x <= 0.0` is false for a NaN, which so stays itself: a network that has
// diverged must not look healthy behind a ReLU. (The GPU kernel is a
// `max.f32`, which gives 0.)
unary_op!(
    nsl_tensor_relu, nsl_tensor_relu_inplace, relu_f32_ptx, "nsl_relu_f32\0", CHEAP,
    |x: f32| if x <= 0.0 { 0.0 } else { x }, |x: f64| if x <= 0.0 { 0.0 } else { x },
    int: Some(|x| x.max(0)),
    tape: Some((Saves::Input, |a, out| autodiff::TapeOp::ReLU { a, out, saved_a: a })), trace: Relu
);
unary_op!(
    nsl_tensor_gelu, nsl_tensor_gelu_inplace, gelu_f32_ptx, "nsl_gelu_f32\0", TANH,
    gelu_f32, gelu_f64,
    int: None,
    tape: Some((Saves::Input, |a, out| autodiff::TapeOp::GELU { a, out, saved_a: a }))
);
unary_op!(
    nsl_tensor_silu, nsl_tensor_silu_inplace, silu_f32_ptx, "nsl_silu_f32\0", EXP,
    |x: f32| x * vmath::sigmoid_f32(x), |x: f64| x * (1.0 / (1.0 + (-x).exp())),
    int: None,
    tape: Some((Saves::Input, |a, out| autodiff::TapeOp::SiLU { a, out, saved_a: a }))
);
unary_op!(
    nsl_tensor_sigmoid, nsl_tensor_sigmoid_inplace, sigmoid_f32_ptx, "nsl_sigmoid_f32\0", EXP,
    vmath::sigmoid_f32, |x: f64| 1.0 / (1.0 + (-x).exp()),
    int: None,
    tape: Some((Saves::Output, |a, out| autodiff::TapeOp::Sigmoid { a, out, saved_out: out })), trace: Sigmoid
);
unary_op!(
    nsl_tensor_tanh_act, nsl_tensor_tanh_inplace, tanh_f32_ptx, "nsl_tanh_f32\0", TANH,
    vmath::tanh_f32, f64::tanh,
    int: None,
    tape: Some((Saves::Output, |a, out| autodiff::TapeOp::Tanh { a, out, saved_out: out })), trace: Tanh
);
unary_op!(@inplace nsl_tensor_neg_inplace, neg_f32_ptx, "nsl_neg_f32\0", CHEAP, |x: f32| -x, |x: f64| -x);

/// The derivative of `abs` at each element of `a`, which the L1 loss takes
/// too: `sign`, except that a NaN has slope 0, as PyTorch's `sgn` and
/// source AD have it. A NaN here is often masked out afterwards
/// (`where(.., abs(x))`), and must not turn that zero gradient into a NaN.
pub(crate) fn abs_slope(a: i64) -> i64 {
    if NslTensor::from_ptr_ref(a).device > 0 {
        // The kernel gives 0 for a NaN.
        return nsl_tensor_sign(a);
    }
    super::fbip_record_alloc();
    map_new(
        [a],
        CHEAP,
        |[x]| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 },
        |[x]| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 },
    )
}

/// The tanh approximation of GELU, the form every device computes.
#[inline(always)]
pub(crate) fn gelu_f32(x: f32) -> f32 {
    let c = (2.0_f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + vmath::tanh_f32(c * (x + 0.044715 * x * x * x)))
}

pub(crate) fn gelu_f64(x: f64) -> f64 {
    let c = (2.0_f64 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_clamp(tensor_ptr: i64, min_val: f64, max_val: f64) -> i64 {
    {
        let ta = NslTensor::from_ptr_ref(tensor_ptr);
        if ta.device > 0 {
            #[cfg(feature = "cuda")]
            {
                let result = crate::cuda::gpu_clamp_f32(tensor_ptr, min_val as f32, max_val as f32);
                // Tape record on the GPU arm (see nsl_tensor_add in arithmetic.rs).
                if autodiff::is_recording() {
                    NslTensor::from_ptr(tensor_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                    autodiff::maybe_record(autodiff::TapeOp::Clamp {
                        a: tensor_ptr, out: result, saved_a: tensor_ptr, min_val, max_val,
                    });
                }
                return result;
            }
            #[cfg(not(feature = "cuda"))]
            { crate::fatal::cuda_not_compiled(); }
        }
    }
    let t = NslTensor::from_ptr_ref(tensor_ptr);
    let (lo, hi) = (min_val as f32, max_val as f32);
    super::fbip_record_alloc();
    let out = if int_ops::is_int(t.dtype) {
        // Integers become f32 (token-id masking in cross_entropy).
        int_ops::map_f32(tensor_ptr, "clamp", false, |v| v.clamp(min_val, max_val))
    } else {
        map_new([tensor_ptr], CHEAP, move |[x]| x.clamp(lo, hi), move |[x]| x.clamp(min_val, max_val))
    };
    if autodiff::is_recording() {
        t.refcount.fetch_add(1, Ordering::SeqCst);
        autodiff::maybe_record(autodiff::TapeOp::Clamp {
            a: tensor_ptr, out, saved_a: tensor_ptr, min_val, max_val,
        });
    }
    out
}

/// Helper for clamp backward.
pub(crate) fn nsl_tensor_clamp_backward(
    grad_ptr: i64,
    input_ptr: i64,
    min_val: f64,
    max_val: f64,
) -> i64 {
    // Read only by the cuda device-dispatch below.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let grad = NslTensor::from_ptr(grad_ptr);
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        return crate::cuda::gpu_clamp_backward(grad_ptr, input_ptr, min_val as f32, max_val as f32);
    }
    let (lo, hi) = (min_val as f32, max_val as f32);
    map_new(
        [grad_ptr, input_ptr],
        CHEAP,
        move |[g, x]| if x > lo && x < hi { g } else { 0.0 },
        move |[g, x]| if x > min_val && x < max_val { g } else { 0.0 },
    )
}

// === Backward passes, one call each ===

/// Source-AD SiLU backward, fused (Milestone C · p4 slice 2):
///   out = grad * silu'(x),  silu'(x) = σ(x) * (1 + x*(1 - σ(x))),  σ(x)=1/(1+e^-x)
///
/// One call replaces the six adjoint ops source-AD emits for `SiluBackward`
/// (Sigmoid, Sub, Mul, Add, Mul, Mul) — see `AdjointExpr::SiluBackward`. It is
/// BIT-EXACT with that decomposed path: the GPU kernel
/// (`nsl_silu_backward_srcad_f32`) reproduces the exact operation ORDER and the
/// `nsl_sigmoid_f32` instructions, with `.rn` on the derivative ops to block ptxas
/// fma-contraction; the CPU path computes the same order in f64/f32 (Rust emits
/// no FMA for separate `*`/`+`). `grad` and `x` are made contiguous first, as the
/// decomposed path's per-op kernels do.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_silu_backward(grad_ptr: i64, x_ptr: i64) -> i64 {
    if let Some(dtype) = halfprec::all_half([grad_ptr, x_ptr]) {
        return halfprec::in_f32(dtype, [grad_ptr, x_ptr], |[g, x]| nsl_tensor_silu_backward(g, x));
    }
    let xt = NslTensor::from_ptr_ref(x_ptr);
    let gt = NslTensor::from_ptr_ref(grad_ptr);
    // Past the half case above, only f64/f32 are handled (both the fused
    // kernel and the decomposed fallback branch f32-vs-f64). Reject the rest
    // loudly rather than let a `data_f64()`/`data_f32()` accessor over-read a
    // narrower buffer.
    assert!(
        (xt.dtype == 0 || xt.dtype == 1) && (gt.dtype == 0 || gt.dtype == 1),
        "silu_backward: unsupported dtype (x={}, grad={}); the operands must be f32/f64, or all of one f16/bf16 dtype",
        xt.dtype, gt.dtype
    );
    // Broadcast/mismatched-grad fallback: when the incoming adjoint does not
    // share `x`'s shape/device/dtype — e.g. a scalar sum/mean seed [1]
    // broadcasting against x[n], as in `sum(silu(x))` — reproduce the six-op
    // sequence the compiler emitted before fusion (whose final `nsl_tensor_mul`
    // broadcasts grad, and refuses a grad of another dtype -- C5 step 4),
    // numerically equivalent to the pre-fusion path. The common mid-network case (grad
    // shape/device/dtype == x) takes the single fused launch below. Mirrors the
    // sigmoid/tanh backward fallbacks (p4 slice 3).
    if !gt.shape_eq(xt) || gt.device != xt.device || gt.dtype != xt.dtype {
        // Dtype-matched `1.0` so the chain stays single-dtype (no f64→f32
        // downcast of the gradient). CPU f64 → f64, everything else → f32.
        let one = crate::tensor::nsl_tensor_scalar(1.0, if xt.dtype == 0 { 0 } else { 1 });
        // sigmoid(x) without consuming x (bump so it can't take the FBIP path).
        NslTensor::from_ptr_ref(x_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        let s = nsl_tensor_sigmoid(x_ptr);
        NslTensor::from_ptr_ref(x_ptr).refcount.fetch_sub(1, Ordering::SeqCst);
        let t1 = crate::tensor::nsl_tensor_sub(one, s, 0); // 1 - s
        let t2 = crate::tensor::nsl_tensor_mul(x_ptr, t1, 0); // x*(1-s)
        let t3 = crate::tensor::nsl_tensor_add(one, t2, 0); // 1 + t2
        let t4 = crate::tensor::nsl_tensor_mul(s, t3, 0); // s*t3
        let out = crate::tensor::nsl_tensor_mul(grad_ptr, t4, 0); // grad*t4 (broadcast)
        for p in [one, s, t1, t2, t3, t4] { nsl_tensor_free(p); }
        return out;
    }
    let x_dev = xt.device;
    if x_dev > 0 {
        #[cfg(feature = "cuda")]
        {
            // Contiguous inputs (the decomposed Sigmoid/mul/etc kernels are
            // flat-indexed too). `nsl_tensor_contiguous` always returns an owned
            // ref, so both are freed unconditionally.
            let grad_c = nsl_tensor_contiguous(grad_ptr);
            let x_c = nsl_tensor_contiguous(x_ptr);
            let out = crate::cuda::gpu_backward_binary(
                grad_c,
                x_c,
                crate::cuda::kernels::backward_module(nsl_kir::kernels::elementwise::BackwardOp::SiluSrcad),
                "nsl_silu_backward_srcad_f32\0",
            );
            nsl_tensor_free(grad_c);
            nsl_tensor_free(x_c);
            return out;
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }
    // The decomposed order: sigmoid, sub, mul, add, mul, mul, each rounded once
    // (Rust emits no FMA), so byte-identical.
    map_new(
        [grad_ptr, x_ptr],
        EXP,
        |[g, x]| g * silu_deriv_f32(x),
        |[g, x]| g * silu_deriv_f64(x),
    )
}

/// silu'(x) = s * (1 + x * (1 - s)), with s = sigmoid(x).
#[inline(always)]
pub(crate) fn silu_deriv_f32(x: f32) -> f32 {
    let s = vmath::sigmoid_f32(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline(always)]
pub(crate) fn silu_deriv_f64(x: f64) -> f64 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

/// P5 item 20 slice B — fused SwiGLU GATE backward:
///   out = (grad * up) * silu\'(x)
/// One call replaces the adjoint pair source-AD emits for the gate branch of
/// `f = silu(x) * up` — a Mul (grad*up) followed by silu_backward — and is
/// BIT-EXACT with it: t = grad*up rounds exactly like the standalone Mul
/// kernel, then the identical silu-backward sequence runs on (t, x).
/// Mismatched shape/device/dtype falls back to the decomposed pair.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_swiglu_gate_backward(
    grad_ptr: i64,
    up_ptr: i64,
    x_ptr: i64,
) -> i64 {
    if let Some(dtype) = halfprec::all_half([grad_ptr, up_ptr, x_ptr]) {
        return halfprec::in_f32(dtype, [grad_ptr, up_ptr, x_ptr], |[g, u, x]| {
            nsl_tensor_swiglu_gate_backward(g, u, x)
        });
    }
    let xt = NslTensor::from_ptr_ref(x_ptr);
    let gt = NslTensor::from_ptr_ref(grad_ptr);
    let ut = NslTensor::from_ptr_ref(up_ptr);
    assert!(
        (xt.dtype == 0 || xt.dtype == 1)
            && (gt.dtype == 0 || gt.dtype == 1)
            && (ut.dtype == 0 || ut.dtype == 1),
        "swiglu_gate_backward: unsupported dtype (x={}, grad={}, up={}); the operands must be f32/f64, or all of one f16/bf16 dtype",
        xt.dtype, gt.dtype, ut.dtype
    );
    let uniform = gt.shape_eq(xt)
        && ut.shape_eq(xt)
        && gt.device == xt.device
        && ut.device == xt.device
        && gt.dtype == xt.dtype
        && ut.dtype == xt.dtype;
    if !uniform {
        // Decomposed chain (broadcasting/mixed cases): exactly what the
        // compiler emitted before the peephole fused it —
        // `silu_backward(reduce_to_shape(grad * up, s), x)`, where `s =
        // silu(x)` has `x`'s shape, so `x` anchors the reduce. An identity
        // when the product already has `x`'s shape.
        let t = crate::tensor::nsl_tensor_mul(grad_ptr, up_ptr, 0);
        let r = crate::tensor::ad_ops::nsl_tensor_reduce_to_shape(t, x_ptr);
        nsl_tensor_free(t);
        let out = nsl_tensor_silu_backward(r, x_ptr);
        nsl_tensor_free(r);
        return out;
    }
    if xt.device > 0 {
        #[cfg(feature = "cuda")]
        {
            let grad_c = nsl_tensor_contiguous(grad_ptr);
            let up_c = nsl_tensor_contiguous(up_ptr);
            let x_c = nsl_tensor_contiguous(x_ptr);
            let out = crate::cuda::gpu_backward_ternary(
                grad_c,
                up_c,
                x_c,
                crate::cuda::kernels::backward_module(nsl_kir::kernels::elementwise::BackwardOp::SwigluGate),
                "nsl_swiglu_gate_backward_f32\0",
            );
            nsl_tensor_free(grad_c);
            nsl_tensor_free(up_c);
            nsl_tensor_free(x_c);
            return out;
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }
    // t = g*u (one rounding), then the exact silu-backward order.
    map_new(
        [grad_ptr, up_ptr, x_ptr],
        EXP,
        |[g, u, x]| g * u * silu_deriv_f32(x),
        |[g, u, x]| g * u * silu_deriv_f64(x),
    )
}

/// Source-AD SIGMOID backward, fused (Milestone C · p4 slice 3):
///   out = grad * σ'(x),  σ'(x) = y*(1 - y),  where y = σ(x) is the saved output.
///
/// One call replaces the three adjoint ops source-AD emits for `SigmoidBackward`
/// (Sub, Mul, Mul) — see `AdjointExpr::SigmoidBackward`, whose second operand is
/// the sigmoid OUTPUT `y`. It is BIT-EXACT with that decomposed path: the GPU
/// kernel (`nsl_sigmoid_backward_srcad_f32`) reproduces the exact operation
/// ORDER with `.rn` on every op; the CPU path computes the same order in f64/f32
/// (Rust emits no FMA for separate `*`/`-`). `grad` and `y` are made contiguous
/// first, as the decomposed path's per-op kernels do.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_sigmoid_backward(grad_ptr: i64, y_ptr: i64) -> i64 {
    if let Some(dtype) = halfprec::all_half([grad_ptr, y_ptr]) {
        return halfprec::in_f32(dtype, [grad_ptr, y_ptr], |[g, y]| nsl_tensor_sigmoid_backward(g, y));
    }
    let yt = NslTensor::from_ptr_ref(y_ptr);
    let gt = NslTensor::from_ptr_ref(grad_ptr);
    assert!(
        (yt.dtype == 0 || yt.dtype == 1) && (gt.dtype == 0 || gt.dtype == 1),
        "sigmoid_backward: unsupported dtype (y={}, grad={}); the operands must be f32/f64, or all of one f16/bf16 dtype",
        yt.dtype, gt.dtype
    );
    // Broadcast/mismatched-grad fallback (scalar sum/mean seed vs y[n],
    // cross-device, or mixed dtype): reproduce the three-op sequence the compiler
    // emitted pre-fusion (dtype-matched `1.0` constant), whose final `nsl_tensor_mul`
    // broadcasts grad and refuses a grad of another dtype (C5 step 4) —
    // numerically equivalent to the pre-fusion path. The dtype guard also keeps
    // the fast path's flat, single-dtype CPU loop from reading `grad` with `y`'s
    // accessor.
    if !gt.shape_eq(yt) || gt.device != yt.device || gt.dtype != yt.dtype {
        let one = crate::tensor::nsl_tensor_scalar(1.0, if yt.dtype == 0 { 0 } else { 1 });
        let t1 = crate::tensor::nsl_tensor_sub(one, y_ptr, 0); // 1 - y
        let t2 = crate::tensor::nsl_tensor_mul(y_ptr, t1, 0); // y*(1-y)
        let out = crate::tensor::nsl_tensor_mul(grad_ptr, t2, 0); // grad*t2 (broadcast)
        for p in [one, t1, t2] { nsl_tensor_free(p); }
        return out;
    }
    if yt.device > 0 {
        #[cfg(feature = "cuda")]
        {
            let grad_c = nsl_tensor_contiguous(grad_ptr);
            let y_c = nsl_tensor_contiguous(y_ptr);
            let out = crate::cuda::gpu_backward_binary(
                grad_c,
                y_c,
                crate::cuda::kernels::backward_module(nsl_kir::kernels::elementwise::BackwardOp::SigmoidSrcad),
                "nsl_sigmoid_backward_srcad_f32\0",
            );
            nsl_tensor_free(grad_c);
            nsl_tensor_free(y_c);
            return out;
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }
    // The decomposed order: sub, mul, mul.
    map_new([grad_ptr, y_ptr], CHEAP, |[g, y]| g * (y * (1.0 - y)), |[g, y]| g * (y * (1.0 - y)))
}

/// Source-AD TANH backward, fused (Milestone C · p4 slice 3):
///   out = grad * tanh'(x),  tanh'(x) = 1 - y*y,  where y = tanh(x) is the output.
///
/// One call replaces the three adjoint ops source-AD emits for `TanhBackward`
/// (Mul, Sub, Mul) — see `AdjointExpr::TanhBackward`, whose second operand is the
/// tanh OUTPUT `y`. It is BIT-EXACT with that decomposed path: the GPU kernel
/// (`nsl_tanh_backward_srcad_f32`) reproduces the exact operation ORDER with
/// LOAD-BEARING `.rn` blocking the `y*y`→`1-y*y` fma-contraction; the CPU path
/// computes the same order in f64/f32. `grad` and `y` are made contiguous first.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_tanh_backward(grad_ptr: i64, y_ptr: i64) -> i64 {
    if let Some(dtype) = halfprec::all_half([grad_ptr, y_ptr]) {
        return halfprec::in_f32(dtype, [grad_ptr, y_ptr], |[g, y]| nsl_tensor_tanh_backward(g, y));
    }
    let yt = NslTensor::from_ptr_ref(y_ptr);
    let gt = NslTensor::from_ptr_ref(grad_ptr);
    assert!(
        (yt.dtype == 0 || yt.dtype == 1) && (gt.dtype == 0 || gt.dtype == 1),
        "tanh_backward: unsupported dtype (y={}, grad={}); the operands must be f32/f64, or all of one f16/bf16 dtype",
        yt.dtype, gt.dtype
    );
    // Broadcast/mismatched-grad fallback (scalar sum/mean seed vs y[n],
    // cross-device, or mixed dtype): reproduce the three-op sequence the compiler
    // emitted pre-fusion (dtype-matched `1.0` constant), whose final `nsl_tensor_mul`
    // broadcasts grad and refuses a grad of another dtype (C5 step 4) —
    // numerically equivalent to the pre-fusion path. The dtype guard also keeps
    // the fast path's flat, single-dtype CPU loop from reading `grad` with `y`'s
    // accessor.
    if !gt.shape_eq(yt) || gt.device != yt.device || gt.dtype != yt.dtype {
        let one = crate::tensor::nsl_tensor_scalar(1.0, if yt.dtype == 0 { 0 } else { 1 });
        let y_sq = crate::tensor::nsl_tensor_mul(y_ptr, y_ptr, 0); // y*y
        let t = crate::tensor::nsl_tensor_sub(one, y_sq, 0); // 1 - y*y
        let out = crate::tensor::nsl_tensor_mul(grad_ptr, t, 0); // grad*t (broadcast)
        for p in [one, y_sq, t] { nsl_tensor_free(p); }
        return out;
    }
    if yt.device > 0 {
        #[cfg(feature = "cuda")]
        {
            let grad_c = nsl_tensor_contiguous(grad_ptr);
            let y_c = nsl_tensor_contiguous(y_ptr);
            let out = crate::cuda::gpu_backward_binary(
                grad_c,
                y_c,
                crate::cuda::kernels::backward_module(nsl_kir::kernels::elementwise::BackwardOp::TanhSrcad),
                "nsl_tanh_backward_srcad_f32\0",
            );
            nsl_tensor_free(grad_c);
            nsl_tensor_free(y_c);
            return out;
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }
    // The decomposed order: mul, sub, mul.
    map_new([grad_ptr, y_ptr], CHEAP, |[g, y]| g * (1.0 - y * y), |[g, y]| g * (1.0 - y * y))
}

/// Derivative of the CPU forward gelu's TANH approximation
/// (`0.5·x·(1+tanh(k))`, `k = √(2/π)·(x + 0.044715x³)`):
///   gelu'(x) = 0.5·(1+tanh(k)) + 0.5·x·sech²(k)·√(2/π)·(1 + 3·0.044715·x²)
#[inline(always)]
pub(crate) fn gelu_tanh_deriv_f32(x: f32) -> f32 {
    let c = (2.0_f32 / std::f32::consts::PI).sqrt();
    let k = c * (x + 0.044715_f32 * x * x * x);
    let t = vmath::tanh_f32(k);
    let sech2 = 1.0_f32 - t * t;
    // `x * x` overflows from about 1.8e19. `sech2` is 0 long before that, so
    // capping the factor changes nothing but 0 * inf, which would be NaN.
    let inner_deriv = (1.0_f32 + 3.0_f32 * 0.044715_f32 * x * x).min(f32::MAX);
    0.5_f32 * (1.0_f32 + t) + 0.5_f32 * x * sech2 * c * inner_deriv
}
#[inline(always)]
pub(crate) fn gelu_tanh_deriv_f64(x: f64) -> f64 {
    let c = (2.0_f64 / std::f64::consts::PI).sqrt();
    let k = c * (x + 0.044715 * x * x * x);
    let t = k.tanh();
    let sech2 = 1.0 - t * t;
    0.5 * (1.0 + t) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x * x)
}

/// Source-AD GELU backward, fused (Milestone C · p4 GELU fix): one call computing
/// `grad * gelu'(x)`, where `gelu'` is the derivative of the tanh
/// approximation `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))` -- the function
/// `nsl_tensor_gelu` computes on every device:
/// - **GPU**: `nsl_gelu_backward_f32`, the kernel the tape backward launches.
/// - **CPU**: `gelu_tanh_deriv_*` above (same formula as the tape backward).
///
/// Replaces the source-AD 7-op expansion of `AdjointExpr::GeluBackward`, which
/// was numerically WRONG: its internal temp `kx = 1.702·x` (refcount 1) was
/// FBIP-mutated in place by the expansion's own `Sigmoid(kx)` during the adjoint
/// pass (guard deliberately clear there), so the later `Mul(kx, 1−s)` read
/// `σ(kx)` and the whole expression became `s·(1+s·(1−s))` — 0.625 instead of
/// 0.5 at x=0. Fusing eliminates the temp; no aliasing exists inside one kernel.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_gelu_backward(grad_ptr: i64, x_ptr: i64) -> i64 {
    if let Some(dtype) = halfprec::all_half([grad_ptr, x_ptr]) {
        return halfprec::in_f32(dtype, [grad_ptr, x_ptr], |[g, x]| nsl_tensor_gelu_backward(g, x));
    }
    let xt = NslTensor::from_ptr_ref(x_ptr);
    let gt = NslTensor::from_ptr_ref(grad_ptr);
    assert!(
        (xt.dtype == 0 || xt.dtype == 1) && (gt.dtype == 0 || gt.dtype == 1),
        "gelu_backward: unsupported dtype (x={}, grad={}); the operands must be f32/f64, or all of one f16/bf16 dtype",
        xt.dtype, gt.dtype
    );
    // Broadcast/mismatched-grad fallback (scalar sum/mean seed vs x[n],
    // cross-device, mixed dtype): materialize `deriv = gelu'(x)` as a fresh
    // tensor, then `grad * deriv` via the broadcasting `nsl_tensor_mul` (grad
    // first, matching the pre-fusion final-op order so the output follows
    // grad's placement; a grad of another dtype is refused there, C5 step 4).
    if !gt.shape_eq(xt) || gt.device != xt.device || gt.dtype != xt.dtype {
        let deriv = if xt.device > 0 {
            #[cfg(feature = "cuda")]
            {
                // GPU tensors are f32, so ones_like yields a matching GPU ones;
                // deriv = fused kernel evaluated with grad = 1.
                let ones = crate::tensor::nsl_tensor_ones_like(x_ptr);
                let x_c = nsl_tensor_contiguous(x_ptr);
                let d = crate::cuda::gpu_backward_binary(
                    ones,
                    x_c,
                    crate::cuda::kernels::gelu_backward_f32_ptx(),
                    "nsl_gelu_backward_f32\0",
                );
                nsl_tensor_free(ones);
                nsl_tensor_free(x_c);
                d
            }
            #[cfg(not(feature = "cuda"))]
            { crate::fatal::cuda_not_compiled(); }
        } else {
            map_new([x_ptr], TANH, |[x]| gelu_tanh_deriv_f32(x), |[x]| gelu_tanh_deriv_f64(x))
        };
        let out = crate::tensor::nsl_tensor_mul(grad_ptr, deriv, 0);
        nsl_tensor_free(deriv);
        return out;
    }
    if xt.device > 0 {
        #[cfg(feature = "cuda")]
        {
            let grad_c = nsl_tensor_contiguous(grad_ptr);
            let x_c = nsl_tensor_contiguous(x_ptr);
            let out = crate::cuda::gpu_backward_binary(
                grad_c,
                x_c,
                crate::cuda::kernels::gelu_backward_f32_ptx(),
                "nsl_gelu_backward_f32\0",
            );
            nsl_tensor_free(grad_c);
            nsl_tensor_free(x_c);
            return out;
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }
    map_new(
        [grad_ptr, x_ptr],
        TANH,
        |[g, x]| g * gelu_tanh_deriv_f32(x),
        |[g, x]| g * gelu_tanh_deriv_f64(x),
    )
}

#[cfg(test)]
mod silu_backward_tests {
    use super::*;
    use crate::tensor::NslTensor;
    use std::sync::atomic::Ordering;

    fn make_f32(data: &[f32]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&[data.len() as i64], 1);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in data.iter().enumerate() { unsafe { *t.data_f32().add(i) = *v }; }
        ptr
    }
    fn make_f64(data: &[f64]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&[data.len() as i64], 0);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in data.iter().enumerate() { unsafe { *t.data_f64().add(i) = *v }; }
        ptr
    }

    /// The decomposed source-AD `SiluBackward`: Sigmoid, Sub, Mul, Add, Mul, Mul
    /// (flags=0 everywhere so `grad` and `x` are preserved). Returns a new tensor.
    /// This is exactly what `nsl_tensor_silu_backward` must reproduce bit-for-bit.
    fn silu_bwd_6op(grad: i64, x: i64) -> i64 {
        // s = sigmoid(x), without mutating x (bump so it can't take the FBIP path).
        NslTensor::from_ptr(x).refcount.fetch_add(1, Ordering::SeqCst);
        let s = nsl_tensor_sigmoid(x);
        NslTensor::from_ptr(x).refcount.fetch_sub(1, Ordering::SeqCst);
        // Same-dtype ones (nsl_tensor_ones_like returns f32 even for an f64
        // input on CPU, which would force a dtype reconcile in the reference).
        let xt = NslTensor::from_ptr(x);
        let one = if xt.device == 0 && xt.dtype == 0 {
            make_f64(&vec![1.0f64; xt.len as usize])
        } else {
            crate::tensor::nsl_tensor_ones_like(x)
        };
        let t1 = crate::tensor::nsl_tensor_sub(one, s, 0);    // 1 - s
        let t2 = crate::tensor::nsl_tensor_mul(x, t1, 0);     // x * (1 - s)
        let t3 = crate::tensor::nsl_tensor_add(one, t2, 0);   // 1 + t2
        let t4 = crate::tensor::nsl_tensor_mul(s, t3, 0);     // s * t3
        let out = crate::tensor::nsl_tensor_mul(grad, t4, 0); // grad * t4
        for p in [s, one, t1, t2, t3, t4] { nsl_tensor_free(p); }
        out
    }

    #[test]
    fn silu_backward_cpu_f64_matches_6op() {
        let xs = [-3.0, -0.5, 0.0, 0.5, 2.0, 7.0, -1.25, 12.0, -9.0];
        let gs = [0.3, -1.1, 2.0, 0.75, -0.5, 1.0, 4.2, -0.01, 3.3];
        let (xr, gr) = (make_f64(&xs), make_f64(&gs));
        let ref_out = silu_bwd_6op(gr, xr);
        let (xf, gf) = (make_f64(&xs), make_f64(&gs));
        let fused = nsl_tensor_silu_backward(gf, xf);
        let (ro, fo) = (NslTensor::from_ptr(ref_out), NslTensor::from_ptr(fused));
        for i in 0..xs.len() {
            let (r, f) = unsafe { (*ro.data_f64().add(i), *fo.data_f64().add(i)) };
            assert_eq!(r.to_bits(), f.to_bits(), "cpu f64 mismatch at {i}: {r} vs {f}");
        }
        for p in [xr, gr, ref_out, xf, gf, fused] { nsl_tensor_free(p); }
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn silu_backward_gpu_f32_matches_6op() {
        let n = 257usize; // not a multiple of 256 — exercises the block tail guard
        let xs: Vec<f32> = (0..n).map(|i| (i as f32) * 0.05 - 6.0).collect(); // ~[-6, 6.8]
        let gs: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin() * 2.0).collect();
        let to_gpu = |d: &[f32]| crate::tensor::nsl_tensor_to_device(make_f32(d), 1);
        let (xr, gr) = (to_gpu(&xs), to_gpu(&gs));
        let ref_out = silu_bwd_6op(gr, xr);
        let (xf, gf) = (to_gpu(&xs), to_gpu(&gs));
        let fused = nsl_tensor_silu_backward(gf, xf);
        // GPU f32 -> CPU f64 upcast is lossless, so equal upcast == equal f32 bits.
        let up = |p: i64| -> Vec<f64> {
            let c = crate::tensor::nsl_tensor_to_device(p, 0);
            let t = NslTensor::from_ptr(c);
            (0..n).map(|i| t.read_scalar_as_f64(i)).collect()
        };
        let (r, f) = (up(ref_out), up(fused));
        for i in 0..n {
            assert_eq!(r[i].to_bits(), f[i].to_bits(), "gpu f32 mismatch at {i}: {} vs {}", r[i], f[i]);
        }
        for p in [xr, gr, ref_out, xf, gf, fused] { nsl_tensor_free(p); }
    }

    /// A scalar `grad` (a `sum`/`mean` seed) must broadcast against x[n] via the
    /// decomposed fallback rather than panic (the crash reverted in slice 3,
    /// restored in slice 4). Output is x-shaped and each element equals
    /// grad0 * silu'(x[i]).
    #[test]
    fn silu_backward_scalar_grad_broadcasts() {
        let xs = [-2.0, -0.5, 0.0, 1.0, 3.0];
        let c = 1.5_f64;
        let (x, grad) = (make_f64(&xs), make_f64(&[c]));
        let out = nsl_tensor_silu_backward(grad, x);
        assert_eq!(NslTensor::from_ptr(out).len, xs.len() as i64, "output must be x-shaped");
        let ot = NslTensor::from_ptr(out);
        for (i, &xv) in xs.iter().enumerate() {
            let s = 1.0 / (1.0 + (-xv).exp());
            let expected = c * s * (1.0 + xv * (1.0 - s));
            let got = ot.read_scalar_as_f64(i);
            assert!((got - expected).abs() < 1e-5, "at {i}: {got} vs {expected}");
        }
        for p in [x, grad, out] { nsl_tensor_free(p); }
    }

    /// The source-AD in-place-suppression guard: with it raised, a forward
    /// activation on a uniquely-owned input must allocate a fresh output and
    /// leave the input intact (so the adjoint's saved primal survives) — exactly
    /// what tape-AD gets for free from `is_recording()`. With it clear, the
    /// unique-owner FBIP path mutates in place (returns the same pointer).
    #[test]
    fn inplace_suppress_preserves_forward_input() {
        use crate::tensor::{inplace_suppressed, nsl_set_inplace_suppressed};
        let xs = [-1.0f32, 0.0, 1.0, 2.0];

        // Suppressed: silu must NOT reuse x; x stays == its original values.
        let x = make_f32(&xs);
        assert!(!inplace_suppressed());
        nsl_set_inplace_suppressed(1);
        assert!(inplace_suppressed());
        let y = nsl_tensor_silu(x);
        nsl_set_inplace_suppressed(0);
        assert!(!inplace_suppressed(), "guard must pop back to clear");
        assert_ne!(x, y, "suppressed: silu must allocate a fresh output, not reuse x");
        let xt = NslTensor::from_ptr(x);
        for (i, &v) in xs.iter().enumerate() {
            assert_eq!(unsafe { *xt.data_f32().add(i) }, v, "x mutated at {i} despite suppression");
        }
        // y really is silu(x).
        let yt = NslTensor::from_ptr(y);
        for (i, &v) in xs.iter().enumerate() {
            let want = v * (1.0_f32 / (1.0_f32 + (-v).exp()));
            assert!((unsafe { *yt.data_f32().add(i) } - want).abs() < 1e-6);
        }
        for p in [x, y] { nsl_tensor_free(p); }

        // 2026-07-23: refcount-based elision is permanently disabled — even
        // UNSUPPRESSED, a unique-owner input must not be reused (rc==1 also
        // describes a live `let` binding or a model field, which do not
        // retain on read). The input-preserving behavior the suppression
        // scope enforced is now the unconditional contract.
        let x2 = make_f32(&xs);
        let y2 = nsl_tensor_silu(x2);
        assert_ne!(x2, y2, "unsuppressed silu must ALSO allocate — refcount elision is unsound");
        let x2t = NslTensor::from_ptr(x2);
        for (i, &v) in xs.iter().enumerate() {
            assert_eq!(unsafe { *x2t.data_f32().add(i) }, v, "x2 mutated at {i}");
        }
        nsl_tensor_free(x2);
        nsl_tensor_free(y2);
    }
}

#[cfg(test)]
mod swiglu_gate_backward_tests {
    use super::*;
    use crate::tensor::NslTensor;

    #[cfg(feature = "cuda")]
    fn make_f32(data: &[f32]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&[data.len() as i64], 1);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in data.iter().enumerate() { unsafe { *t.data_f32().add(i) = *v }; }
        ptr
    }
    fn make_f64(data: &[f64]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&[data.len() as i64], 0);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in data.iter().enumerate() { unsafe { *t.data_f64().add(i) = *v }; }
        ptr
    }

    /// The decomposed pair the peephole replaces: Mul then fused silu bwd.
    fn decomposed(grad: i64, up: i64, x: i64) -> i64 {
        let t = crate::tensor::nsl_tensor_mul(grad, up, 0);
        let out = nsl_tensor_silu_backward(t, x);
        nsl_tensor_free(t);
        out
    }

    #[test]
    fn swiglu_gate_backward_cpu_f64_bit_exact_vs_pair() {
        let xs = [-3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, 7.5, -0.33];
        let us = [0.5, -2.0, 1.5, 0.9, -0.4, 2.2, -1.1, 0.05, 3.0];
        let gs = [0.3, -1.1, 2.0, 0.75, -0.5, 1.0, 4.2, -0.01, 3.3];
        let (x, u, g) = (make_f64(&xs), make_f64(&us), make_f64(&gs));
        let r = decomposed(g, u, x);
        let f = nsl_tensor_swiglu_gate_backward(g, u, x);
        let (rt, ft) = (NslTensor::from_ptr(r), NslTensor::from_ptr(f));
        for i in 0..xs.len() {
            let a = rt.read_scalar_as_f64(i);
            let b = unsafe { *ft.data_f64().add(i) };
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "elem {i}: pair={a} fused={b}"
            );
        }
        for p in [x, u, g, r, f] { nsl_tensor_free(p); }
    }

    #[test]
    #[cfg(feature = "cuda")]
    #[ignore = "requires CUDA GPU"]
    fn swiglu_gate_backward_gpu_f32_bit_exact_vs_pair() {
        // n = 257 covers a partial final block (the p4 tail convention).
        let n = 257;
        let xs: Vec<f32> = (0..n).map(|i| ((i as f32) - 128.0) * 0.05).collect();
        let us: Vec<f32> = (0..n).map(|i| ((i * 7 % 31) as f32) * 0.1 - 1.5).collect();
        let gs: Vec<f32> = (0..n).map(|i| ((i * 13 % 17) as f32) * 0.2 - 1.7).collect();
        let to_gpu = |h: i64| {
            let d = crate::tensor::nsl_tensor_to_device(h, 1);
            nsl_tensor_free(h);
            d
        };
        let (x, u, g) = (
            to_gpu(make_f32(&xs)),
            to_gpu(make_f32(&us)),
            to_gpu(make_f32(&gs)),
        );
        let r = decomposed(g, u, x);
        let f = nsl_tensor_swiglu_gate_backward(g, u, x);
        let rc = crate::tensor::nsl_tensor_to_device(r, 0);
        let fc = crate::tensor::nsl_tensor_to_device(f, 0);
        let (rt, ft) = (NslTensor::from_ptr(rc), NslTensor::from_ptr(fc));
        for i in 0..n {
            // Downloads keep the device's f32 (C5 step 2a); the accessor widens f32 -> f64
            // losslessly, so bit-comparing in f64 is still exact.
            let a = rt.read_scalar_as_f64(i);
            let b = ft.read_scalar_as_f64(i);
            assert_eq!(a.to_bits(), b.to_bits(), "elem {i}: pair={a} fused={b}");
        }
        for p in [x, u, g, r, f, rc, fc] { nsl_tensor_free(p); }
    }
}

#[cfg(test)]
mod sigmoid_tanh_backward_tests {
    use super::*;
    use crate::tensor::NslTensor;

    // Only the cuda-gated GPU tests build f32 inputs on the host.
    #[cfg(feature = "cuda")]
    fn make_f32(data: &[f32]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&[data.len() as i64], 1);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in data.iter().enumerate() { unsafe { *t.data_f32().add(i) = *v }; }
        ptr
    }
    fn make_f64(data: &[f64]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&[data.len() as i64], 0);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in data.iter().enumerate() { unsafe { *t.data_f64().add(i) = *v }; }
        ptr
    }
    // Same-dtype ones (nsl_tensor_ones_like returns f32 even for an f64 input on
    // CPU, which would force a dtype reconcile the compiler never performs).
    fn ones_like_same_dtype(y: i64) -> i64 {
        let yt = NslTensor::from_ptr(y);
        if yt.device == 0 && yt.dtype == 0 {
            make_f64(&vec![1.0f64; yt.len as usize])
        } else {
            crate::tensor::nsl_tensor_ones_like(y)
        }
    }

    /// Decomposed source-AD `SigmoidBackward`: Sub, Mul, Mul (flags=0 so `grad`
    /// and `y` are preserved). What `nsl_tensor_sigmoid_backward` must match.
    fn sigmoid_bwd_3op(grad: i64, y: i64) -> i64 {
        let one = ones_like_same_dtype(y);
        let t1 = crate::tensor::nsl_tensor_sub(one, y, 0);   // 1 - y
        let t2 = crate::tensor::nsl_tensor_mul(y, t1, 0);    // y * (1 - y)
        let out = crate::tensor::nsl_tensor_mul(grad, t2, 0); // grad * t2
        for p in [one, t1, t2] { nsl_tensor_free(p); }
        out
    }

    /// Decomposed source-AD `TanhBackward`: Mul, Sub, Mul.
    fn tanh_bwd_3op(grad: i64, y: i64) -> i64 {
        let y_sq = crate::tensor::nsl_tensor_mul(y, y, 0);   // y * y
        let one = ones_like_same_dtype(y);
        let t = crate::tensor::nsl_tensor_sub(one, y_sq, 0); // 1 - y*y
        let out = crate::tensor::nsl_tensor_mul(grad, t, 0); // grad * t
        for p in [y_sq, one, t] { nsl_tensor_free(p); }
        out
    }

    // Sigmoid outputs live in (0,1); tanh outputs in (-1,1). The formulas are
    // bit-exact for any input, but realistic ranges keep the test honest.
    #[test]
    fn sigmoid_backward_cpu_f64_matches_3op() {
        let ys = [0.01, 0.25, 0.5, 0.73, 0.99, 0.5, 0.12, 0.88, 0.331];
        let gs = [0.3, -1.1, 2.0, 0.75, -0.5, 1.0, 4.2, -0.01, 3.3];
        let (yr, gr) = (make_f64(&ys), make_f64(&gs));
        let ref_out = sigmoid_bwd_3op(gr, yr);
        let (yf, gf) = (make_f64(&ys), make_f64(&gs));
        let fused = nsl_tensor_sigmoid_backward(gf, yf);
        let (ro, fo) = (NslTensor::from_ptr(ref_out), NslTensor::from_ptr(fused));
        for i in 0..ys.len() {
            let (r, f) = unsafe { (*ro.data_f64().add(i), *fo.data_f64().add(i)) };
            assert_eq!(r.to_bits(), f.to_bits(), "cpu f64 mismatch at {i}: {r} vs {f}");
        }
        for p in [yr, gr, ref_out, yf, gf, fused] { nsl_tensor_free(p); }
    }

    #[test]
    fn tanh_backward_cpu_f64_matches_3op() {
        let ys = [-0.99, -0.5, 0.0, 0.31, 0.75, 0.999, -0.12, 0.88, -0.331];
        let gs = [0.3, -1.1, 2.0, 0.75, -0.5, 1.0, 4.2, -0.01, 3.3];
        let (yr, gr) = (make_f64(&ys), make_f64(&gs));
        let ref_out = tanh_bwd_3op(gr, yr);
        let (yf, gf) = (make_f64(&ys), make_f64(&gs));
        let fused = nsl_tensor_tanh_backward(gf, yf);
        let (ro, fo) = (NslTensor::from_ptr(ref_out), NslTensor::from_ptr(fused));
        for i in 0..ys.len() {
            let (r, f) = unsafe { (*ro.data_f64().add(i), *fo.data_f64().add(i)) };
            assert_eq!(r.to_bits(), f.to_bits(), "cpu f64 mismatch at {i}: {r} vs {f}");
        }
        for p in [yr, gr, ref_out, yf, gf, fused] { nsl_tensor_free(p); }
    }

    // Read a tensor's elements as f64 regardless of its stored dtype.
    fn as_f64(p: i64) -> Vec<f64> {
        let t = NslTensor::from_ptr(p);
        let n = t.len as usize;
        if t.dtype == 1 {
            (0..n).map(|i| unsafe { *t.data_f32().add(i) as f64 }).collect()
        } else {
            (0..n).map(|i| unsafe { *t.data_f64().add(i) }).collect()
        }
    }

    /// A scalar `grad` (len 1, e.g. a `sum`/`mean` seed) must broadcast against
    /// y[n] via the decomposed fallback — NOT panic (the pre-fusion path did this
    /// with its final broadcasting `nsl_tensor_mul`). Output is y-shaped and each
    /// element equals grad0 * activation'(y[i]).
    #[test]
    fn sigmoid_backward_scalar_grad_broadcasts() {
        let ys = [0.1, 0.5, 0.9, 0.3, 0.72];
        let c = 2.5_f64;
        let (y, grad) = (make_f64(&ys), make_f64(&[c]));
        let out = nsl_tensor_sigmoid_backward(grad, y);
        assert_eq!(NslTensor::from_ptr(out).len, ys.len() as i64, "output must be y-shaped");
        let got = as_f64(out);
        for (i, &yv) in ys.iter().enumerate() {
            let expected = c * yv * (1.0 - yv);
            assert!((got[i] - expected).abs() < 1e-5, "at {i}: {} vs {expected}", got[i]);
        }
        for p in [y, grad, out] { nsl_tensor_free(p); }
    }

    #[test]
    fn tanh_backward_scalar_grad_broadcasts() {
        let ys = [0.0, 0.5, -0.5, 0.76, -0.99];
        let c = -1.75_f64;
        let (y, grad) = (make_f64(&ys), make_f64(&[c]));
        let out = nsl_tensor_tanh_backward(grad, y);
        assert_eq!(NslTensor::from_ptr(out).len, ys.len() as i64, "output must be y-shaped");
        let got = as_f64(out);
        for (i, &yv) in ys.iter().enumerate() {
            let expected = c * (1.0 - yv * yv);
            assert!((got[i] - expected).abs() < 1e-5, "at {i}: {} vs {expected}", got[i]);
        }
        for p in [y, grad, out] { nsl_tensor_free(p); }
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn sigmoid_backward_gpu_f32_matches_3op() {
        let n = 257usize; // not a multiple of 256 — exercises the block tail guard
        let ys: Vec<f32> = (0..n).map(|i| 1.0 / (1.0 + (-((i as f32) * 0.05 - 6.0)).exp())).collect();
        let gs: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin() * 2.0).collect();
        let to_gpu = |d: &[f32]| crate::tensor::nsl_tensor_to_device(make_f32(d), 1);
        let (yr, gr) = (to_gpu(&ys), to_gpu(&gs));
        let ref_out = sigmoid_bwd_3op(gr, yr);
        let (yf, gf) = (to_gpu(&ys), to_gpu(&gs));
        let fused = nsl_tensor_sigmoid_backward(gf, yf);
        let up = |p: i64| -> Vec<f64> {
            let c = crate::tensor::nsl_tensor_to_device(p, 0);
            let t = NslTensor::from_ptr(c);
            (0..n).map(|i| t.read_scalar_as_f64(i)).collect()
        };
        let (r, f) = (up(ref_out), up(fused));
        for i in 0..n {
            assert_eq!(r[i].to_bits(), f[i].to_bits(), "gpu f32 mismatch at {i}: {} vs {}", r[i], f[i]);
        }
        for p in [yr, gr, ref_out, yf, gf, fused] { nsl_tensor_free(p); }
    }

    /// GPU scalar-grad broadcast: the fallback materialises the f32 `1.0`
    /// constant on CPU and lets the decomposed ops reconcile it onto the GPU y,
    /// with the final `nsl_tensor_mul` broadcasting the scalar grad.
    #[test]
    #[cfg(feature = "cuda")]
    fn sigmoid_backward_gpu_scalar_grad_broadcasts() {
        let ys: Vec<f32> = (0..300).map(|i| 1.0 / (1.0 + (-((i as f32) * 0.03 - 4.5)).exp())).collect();
        let c = 2.5_f32;
        let y = crate::tensor::nsl_tensor_to_device(make_f32(&ys), 1);
        let grad = crate::tensor::nsl_tensor_to_device(make_f32(&[c]), 1);
        let out = nsl_tensor_sigmoid_backward(grad, y);
        assert_eq!(NslTensor::from_ptr(out).len, ys.len() as i64, "output must be y-shaped");
        let cpu = crate::tensor::nsl_tensor_to_device(out, 0);
        let ot = NslTensor::from_ptr(cpu);
        for (i, &yv) in ys.iter().enumerate() {
            let expected = (c * yv * (1.0 - yv)) as f64;
            let got = ot.read_scalar_as_f64(i);
            assert!((got - expected).abs() < 1e-5, "at {i}: {got} vs {expected}");
        }
        for p in [y, grad, out, cpu] { nsl_tensor_free(p); }
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn tanh_backward_gpu_f32_matches_3op() {
        let n = 257usize;
        let ys: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05 - 6.0).tanh()).collect();
        let gs: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).cos() * 2.0).collect();
        let to_gpu = |d: &[f32]| crate::tensor::nsl_tensor_to_device(make_f32(d), 1);
        let (yr, gr) = (to_gpu(&ys), to_gpu(&gs));
        let ref_out = tanh_bwd_3op(gr, yr);
        let (yf, gf) = (to_gpu(&ys), to_gpu(&gs));
        let fused = nsl_tensor_tanh_backward(gf, yf);
        let up = |p: i64| -> Vec<f64> {
            let c = crate::tensor::nsl_tensor_to_device(p, 0);
            let t = NslTensor::from_ptr(c);
            (0..n).map(|i| t.read_scalar_as_f64(i)).collect()
        };
        let (r, f) = (up(ref_out), up(fused));
        for i in 0..n {
            assert_eq!(r[i].to_bits(), f[i].to_bits(), "gpu f32 mismatch at {i}: {} vs {}", r[i], f[i]);
        }
        for p in [yr, gr, ref_out, yf, gf, fused] { nsl_tensor_free(p); }
    }
}

#[cfg(test)]
mod gelu_backward_tests {
    use super::*;
    use crate::tensor::NslTensor;

    #[cfg(feature = "cuda")]
    fn make_f32(data: &[f32]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&[data.len() as i64], 1);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in data.iter().enumerate() { unsafe { *t.data_f32().add(i) = *v }; }
        ptr
    }
    fn make_f64(data: &[f64]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&[data.len() as i64], 0);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in data.iter().enumerate() { unsafe { *t.data_f64().add(i) = *v }; }
        ptr
    }

    /// CPU f64: fused output equals grad · gelu_tanh_deriv (same formula, same
    /// order → bit-equal), and at x=0 the derivative is exactly 0.5 (true for
    /// EVERY gelu approximation — the old expansion returned 0.625 there).
    #[test]
    fn gelu_backward_cpu_f64_matches_tanh_deriv() {
        let xs = [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0];
        let gs = [0.3, -1.1, 2.0, 1.0, 0.75, -0.5, 1.0, 4.2];
        let (x, g) = (make_f64(&xs), make_f64(&gs));
        let out = nsl_tensor_gelu_backward(g, x);
        let ot = NslTensor::from_ptr(out);
        for (i, (&xv, &gv)) in xs.iter().zip(&gs).enumerate() {
            let expected = gv * gelu_tanh_deriv_f64(xv);
            let got = unsafe { *ot.data_f64().add(i) };
            assert_eq!(got.to_bits(), expected.to_bits(), "at {i}: {got} vs {expected}");
        }
        // x=0 (index 3, grad 1.0): every gelu' is exactly 0.5 there.
        assert_eq!(unsafe { *ot.data_f64().add(3) }, 0.5);
        for p in [x, g, out] { nsl_tensor_free(p); }
    }

    /// CPU f64 finite differences against the ACTUAL forward `nsl_tensor_gelu`:
    /// gelu'(x) ≈ (gelu(x+h) − gelu(x−h)) / 2h. The gold-standard check that the
    /// backward is the derivative of the forward this device runs.
    #[test]
    fn gelu_backward_cpu_f64_finite_differences() {
        let xs = [-2.5, -1.0, -0.3, 0.0, 0.4, 1.0, 1.7, 3.0];
        let h = 1e-6_f64;
        let gelu_at = |vals: &Vec<f64>| -> Vec<f64> {
            let t = make_f64(vals);
            // Bump so the forward can't FBIP-consume our handle mid-test.
            NslTensor::from_ptr(t).refcount.fetch_add(1, Ordering::SeqCst);
            let y = nsl_tensor_gelu(t);
            NslTensor::from_ptr(t).refcount.fetch_sub(1, Ordering::SeqCst);
            let yt = NslTensor::from_ptr(y);
            let out = (0..vals.len()).map(|i| unsafe { *yt.data_f64().add(i) }).collect();
            nsl_tensor_free(y);
            nsl_tensor_free(t);
            out
        };
        let up = gelu_at(&xs.iter().map(|v| v + h).collect());
        let dn = gelu_at(&xs.iter().map(|v| v - h).collect());
        let (x, ones) = (make_f64(&xs), make_f64(&vec![1.0; xs.len()]));
        let out = nsl_tensor_gelu_backward(ones, x);
        let ot = NslTensor::from_ptr(out);
        for i in 0..xs.len() {
            let fd = (up[i] - dn[i]) / (2.0 * h);
            let got = unsafe { *ot.data_f64().add(i) };
            assert!((got - fd).abs() < 1e-7, "at {i} (x={}): fused {got} vs FD {fd}", xs[i]);
        }
        for p in [x, ones, out] { nsl_tensor_free(p); }
    }

    /// Scalar `sum`-seed grad broadcasts via the fallback (deriv materialized,
    /// then broadcast mul) instead of panicking.
    #[test]
    fn gelu_backward_scalar_grad_broadcasts() {
        let xs = [-2.0, -0.5, 0.0, 1.0, 3.0];
        let c = 1.5_f64;
        let (x, grad) = (make_f64(&xs), make_f64(&[c]));
        let out = nsl_tensor_gelu_backward(grad, x);
        assert_eq!(NslTensor::from_ptr(out).len, xs.len() as i64, "output must be x-shaped");
        let ot = NslTensor::from_ptr(out);
        for (i, &xv) in xs.iter().enumerate() {
            let expected = c * gelu_tanh_deriv_f64(xv);
            let got = ot.read_scalar_as_f64(i);
            assert!((got - expected).abs() < 1e-12, "at {i}: {got} vs {expected}");
        }
        for p in [x, grad, out] { nsl_tensor_free(p); }
    }

    /// The GELU tanh approximation and its derivative, written out in f64
    /// from the definition (PyTorch's `gelu(approximate="tanh")`), not taken
    /// from the code under test: `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`.
    #[cfg(feature = "cuda")]
    fn gelu_tanh_reference(x: f64) -> (f64, f64) {
        let c = (2.0 / std::f64::consts::PI).sqrt();
        let k = c * (x + 0.044715 * x * x * x);
        let t = k.tanh();
        let value = 0.5 * x * (1.0 + t);
        let deriv = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * x * x);
        (value, deriv)
    }

    /// GPU f32: the fused backward kernel vs the derivative of the tanh
    /// approximation, the function the GPU forward computes (and the CPU).
    /// Tolerance covers ex2.approx/div.approx (~1-2 ulp each).
    #[test]
    #[cfg(feature = "cuda")]
    fn gelu_backward_gpu_f32_matches_tanh_deriv() {
        let n = 257usize; // 256-block tail guard
        let xs: Vec<f32> = (0..n).map(|i| (i as f32) * 0.05 - 6.0).collect();
        let gs: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin() * 2.0).collect();
        let to_gpu = |d: &[f32]| crate::tensor::nsl_tensor_to_device(make_f32(d), 1);
        let (x, g) = (to_gpu(&xs), to_gpu(&gs));
        let out = nsl_tensor_gelu_backward(g, x);
        let cpu = crate::tensor::nsl_tensor_to_device(out, 0);
        let ot = NslTensor::from_ptr(cpu);
        for i in 0..n {
            let (xv, gv) = (xs[i] as f64, gs[i] as f64);
            let expected = gv * gelu_tanh_reference(xv).1;
            let got = ot.read_scalar_as_f64(i);
            assert!(
                (got - expected).abs() < 1e-5 * (1.0 + expected.abs()),
                "at {i} (x={xv}): fused {got} vs analytic {expected}"
            );
        }
        for p in [x, g, out, cpu] { nsl_tensor_free(p); }
    }

    /// GPU f32 forward (nsl_gelu_f32) vs the tanh approximation. The GPU
    /// forward used to be the sigmoid form `x·σ(1.702x)`, a different
    /// function from the CPU's: it is about 2e-2 away near x = -2.3, far outside
    /// the ex2.approx/div.approx noise this allows. The finite-difference
    /// test below cannot see which function the forward is; this can.
    #[test]
    #[cfg(feature = "cuda")]
    fn gelu_forward_gpu_f32_matches_tanh_form() {
        let n = 257usize; // 256-block tail guard
        let xs: Vec<f32> = (0..n).map(|i| (i as f32) * 0.05 - 6.0).collect();
        let x = crate::tensor::nsl_tensor_to_device(make_f32(&xs), 1);
        // Held so the op does not run in place on its last reference.
        NslTensor::from_ptr(x).refcount.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let y = nsl_tensor_gelu(x);
        NslTensor::from_ptr(x).refcount.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        let cpu = crate::tensor::nsl_tensor_to_device(y, 0);
        let yt = NslTensor::from_ptr(cpu);
        for (i, &xv) in xs.iter().enumerate() {
            let xv = xv as f64;
            let expected = gelu_tanh_reference(xv).0;
            let got = yt.read_scalar_as_f64(i);
            assert!(
                (got - expected).abs() < 1e-5 * (1.0 + expected.abs()),
                "at {i} (x={xv}): gpu {got} vs the tanh approximation {expected}"
            );
        }
        for p in [x, y, cpu] { nsl_tensor_free(p); }
    }

    /// GPU f32 finite differences against the GPU forward (nsl_gelu_f32):
    /// central difference with h=1e-2; tolerance dominated by f32 rounding noise.
    #[test]
    #[cfg(feature = "cuda")]
    fn gelu_backward_gpu_f32_finite_differences() {
        let xs: Vec<f32> = vec![-2.5, -1.0, -0.3, 0.0, 0.4, 1.0, 1.7, 3.0];
        let n = xs.len();
        let h = 1e-2_f32;
        let gelu_gpu = |vals: &Vec<f32>| -> Vec<f64> {
            let t = crate::tensor::nsl_tensor_to_device(make_f32(vals), 1);
            NslTensor::from_ptr(t).refcount.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let y = nsl_tensor_gelu(t);
            NslTensor::from_ptr(t).refcount.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            let c = crate::tensor::nsl_tensor_to_device(y, 0);
            let ct = NslTensor::from_ptr(c);
            let out = (0..n).map(|i| ct.read_scalar_as_f64(i)).collect();
            for p in [t, y, c] { nsl_tensor_free(p); }
            out
        };
        let up = gelu_gpu(&xs.iter().map(|v| v + h).collect());
        let dn = gelu_gpu(&xs.iter().map(|v| v - h).collect());
        let to_gpu = |d: &[f32]| crate::tensor::nsl_tensor_to_device(make_f32(d), 1);
        let (x, ones) = (to_gpu(&xs), to_gpu(&vec![1.0_f32; n]));
        let out = nsl_tensor_gelu_backward(ones, x);
        let cpu = crate::tensor::nsl_tensor_to_device(out, 0);
        let ot = NslTensor::from_ptr(cpu);
        for i in 0..n {
            let fd = (up[i] - dn[i]) / (2.0 * h as f64);
            let got = ot.read_scalar_as_f64(i);
            assert!((got - fd).abs() < 5e-3, "at {i} (x={}): fused {got} vs FD {fd}", xs[i]);
        }
        for p in [x, ones, out, cpu] { nsl_tensor_free(p); }
    }

    /// GPU scalar-grad broadcast: exercises the deriv-materialization fallback
    /// (ones_like → fused kernel → broadcasting mul → 3 frees) on device.
    #[test]
    #[cfg(feature = "cuda")]
    fn gelu_backward_gpu_scalar_grad_broadcasts() {
        let xs: Vec<f32> = (0..300).map(|i| (i as f32) * 0.03 - 4.5).collect();
        let c = 2.5_f32;
        let x = crate::tensor::nsl_tensor_to_device(make_f32(&xs), 1);
        let grad = crate::tensor::nsl_tensor_to_device(make_f32(&[c]), 1);
        let out = nsl_tensor_gelu_backward(grad, x);
        assert_eq!(NslTensor::from_ptr(out).len, xs.len() as i64, "output must be x-shaped");
        let cpu = crate::tensor::nsl_tensor_to_device(out, 0);
        let ot = NslTensor::from_ptr(cpu);
        for (i, &xv) in xs.iter().enumerate() {
            let expected = c as f64 * gelu_tanh_reference(xv as f64).1;
            let got = ot.read_scalar_as_f64(i);
            assert!(
                (got - expected).abs() < 1e-5 * (1.0 + expected.abs()),
                "at {i} (x={xv}): {got} vs {expected}"
            );
        }
        for p in [x, grad, out, cpu] { nsl_tensor_free(p); }
    }
}

/// The GPU tanh and the GELU adjoint saturate on the device. Both
/// divide with `div.approx.f32`, which returns 0 for a divisor in
/// `(2^126, 2^128)`. The hand kernels reached that range: tanh returned 0
/// from about 43.67 up (NaN too), and the adjoint went wrong past `x ≈ 10`.
/// `nsl-codegen`'s `tanh_gelu_backward_kir_equivalence` proves the fix on
/// the interpreter, which models that range; these check it on hardware.
#[cfg(all(test, feature = "cuda"))]
mod tanh_saturation_gpu_tests {
    use super::*;
    use crate::tensor::NslTensor;

    fn to_gpu(data: &[f32]) -> i64 {
        let h = crate::cpu::create_tensor_with_shape_rs_dtype(&[data.len() as i64], 1);
        let t = NslTensor::from_ptr(h);
        for (i, v) in data.iter().enumerate() { unsafe { *t.data_f32().add(i) = *v }; }
        let d = crate::tensor::nsl_tensor_to_device(h, 1);
        nsl_tensor_free(h);
        d
    }

    fn to_host(d: i64) -> Vec<f64> {
        let c = crate::tensor::nsl_tensor_to_device(d, 0);
        let ct = NslTensor::from_ptr(c);
        let out = (0..ct.len as usize).map(|i| ct.read_scalar_as_f64(i)).collect();
        nsl_tensor_free(c);
        out
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn tanh_gpu_f32_saturates_and_keeps_nan() {
        let xs = [
            -f32::INFINITY, -1e30, -50.0, -44.0, -43.5, -3.0, -1e-3, 0.0, 1e-3, 3.0, 20.0, 43.5, 43.7, 44.0, 50.0,
            1e30, f32::INFINITY, f32::NAN,
        ];
        let x = to_gpu(&xs);
        // Held so the op does not run in place on its last reference.
        NslTensor::from_ptr(x).refcount.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let y = nsl_tensor_tanh_act(x);
        NslTensor::from_ptr(x).refcount.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        let got = to_host(y);
        for (&xv, &g) in xs.iter().zip(&got) {
            if xv.is_nan() {
                assert!(g.is_nan(), "tanh(NaN) = {g}");
                continue;
            }
            let want = (xv as f64).tanh();
            assert!((g - want).abs() <= 1e-6, "tanh({xv:e}) = {g:e}, want {want:e}");
        }
        for p in [x, y] { nsl_tensor_free(p); }
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn gelu_backward_gpu_f32_saturates_to_its_limits() {
        let xs = [
            -f32::INFINITY, -1e30, -100.0, -12.0, -10.5, -9.9, -1.0, 0.0, 1.0, 9.9, 10.0, 10.5, 12.0, 20.0, 100.0,
            1e6, 1e30, f32::INFINITY,
        ];
        let gs: Vec<f32> = (0..xs.len()).map(|i| if i % 2 == 0 { 1.5 } else { -0.75 }).collect();
        let (x, g) = (to_gpu(&xs), to_gpu(&gs));
        let out = crate::cuda::gpu_gelu_backward(g, x);
        let got = to_host(out);
        // The derivative from the definition, not from the kernel's
        // constants (two of which the hand kernel had wrong).
        let c = (2.0f64 / std::f64::consts::PI).sqrt();
        for i in 0..xs.len() {
            let (xv, gv) = (xs[i] as f64, gs[i] as f64);
            let deriv = if xv.is_infinite() || xv.abs() > 1e3 {
                if xv > 0.0 { 1.0 } else { 0.0 }
            } else {
                let k = c * (xv + 0.044715 * xv * xv * xv);
                let t = k.tanh();
                0.5 * (1.0 + t) + 0.5 * xv * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * xv * xv)
            };
            let want = gv * deriv;
            assert!(got[i].is_finite(), "x={xv:e}: {}", got[i]);
            assert!((got[i] - want).abs() <= 1e-4 * (1.0 + want.abs()), "x={xv:e}: got {}, want {want}", got[i]);
        }
        for p in [x, g, out] { nsl_tensor_free(p); }
    }
}
