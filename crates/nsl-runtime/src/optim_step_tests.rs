//! Each kernel against the tensor ops of the stdlib function it replaces, bit
//! for bit, and the operands it has to leave to those ops.

use super::*;
use crate::cpu::create_tensor_with_shape_rs_dtype;
use crate::list::{nsl_list_free, nsl_list_new, nsl_list_push};
use crate::tensor::precision_cast::nsl_tensor_cast;
use crate::tensor::{
    nsl_tensor_add, nsl_tensor_add_scalar, nsl_tensor_copy_data, nsl_tensor_div, nsl_tensor_free,
    nsl_tensor_mul, nsl_tensor_mul_scalar, nsl_tensor_sqrt, nsl_tensor_sub, nsl_tensor_transpose,
    DTYPE_BF16,
};

fn tensor(shape: &[i64], dtype: u16, value: impl Fn(usize) -> f64) -> i64 {
    let p = create_tensor_with_shape_rs_dtype(shape, dtype);
    let t = NslTensor::from_ptr_ref(p);
    for i in 0..t.len as usize {
        match dtype {
            DTYPE_F32 => unsafe { *t.data_f32().add(i) = narrow(value(i)) },
            _ => unsafe { *t.data_f64().add(i) = value(i) },
        }
    }
    p
}

/// `x as f32`, except that a NaN keeps its quiet bit and the top of its
/// payload.
fn narrow(x: f64) -> f32 {
    if !x.is_nan() {
        return x as f32;
    }
    let sign = (x.to_bits() >> 32) as u32 & 0x8000_0000;
    f32::from_bits(sign | 0x7f80_0000 | ((x.to_bits() >> 29) as u32 & 0x007f_ffff))
}

/// The elements' bits, so that a NaN's sign and payload count too.
fn bits(p: i64) -> Vec<u64> {
    let t = NslTensor::from_ptr_ref(p);
    (0..t.len as usize)
        .map(|i| match t.dtype {
            DTYPE_F32 => u64::from(unsafe { *t.data_f32().add(i) }.to_bits()),
            DTYPE_F64 => unsafe { *t.data_f64().add(i) }.to_bits(),
            _ => t.read_scalar_as_f64(i).to_bits(),
        })
        .collect()
}

fn copy(p: i64) -> i64 {
    let t = NslTensor::from_ptr_ref(p);
    let shape: Vec<i64> = (0..t.ndim as usize).map(|i| unsafe { *t.shape.add(i) }).collect();
    let out = create_tensor_with_shape_rs_dtype(&shape, t.dtype);
    nsl_tensor_copy_data(out, p);
    out
}

fn free(all: &[i64]) {
    all.iter().for_each(|&p| nsl_tensor_free(p));
}

/// A NaN that says where it came from: `kind` 0 is quiet, 1 negative and 2
/// signalling.
fn nan(kind: u64, tag: u64) -> f64 {
    let head = [0x7ff8_0000_0000_0000, 0xfff8_0000_0000_0000, 0x7ff0_0000_0000_0000];
    f64::from_bits(head[kind as usize] | (tag << 29))
}

/// Ordinary values, with every special one among them. `salt` shifts which
/// element gets what, so that the specials of two tensors meet in many ways.
fn mixed(salt: usize) -> impl Fn(usize) -> f64 {
    move |i| match (i * (salt + 1) + salt) % 29 {
        0 => nan((i % 3) as u64, salt as u64 + 1),
        1 => f64::INFINITY,
        2 => f64::NEG_INFINITY,
        3 => 0.0,
        4 => -0.0,
        5 => 1.0e-45,
        6 => 3.0e38,
        7 => -3.0e38,
        8 => 1.0e300,
        9 => -4.0e-320,
        10 => 1.0e-20,
        _ => (((i + salt * 31) * 7919) % 20011) as f64 / 1000.0 - 10.0,
    }
}

/// How many elements it takes for four tensors to hold every combination of
/// [`meeting`]'s values.
const MEETINGS: usize = 6 * 6 * 6 * 6;

/// The first elements of the `slot`th operand: its own three NaNs, zero, a
/// number and infinity, in every combination with the other operands' ones.
/// Past those, [`mixed`].
fn meeting(slot: u32) -> impl Fn(usize) -> f64 {
    move |i| {
        let tag = 16 + u64::from(slot);
        if i >= MEETINGS {
            return mixed(slot as usize)(i);
        }
        [nan(0, tag), nan(1, tag), nan(2, tag), 0.0, -1.5, f64::INFINITY][i / 6usize.pow(slot) % 6]
    }
}

/// The ops `adamw_step` (and `adam_step`) compile to, in their order.
#[allow(clippy::too_many_arguments)]
fn chain_adam(p: i64, g: i64, m: i64, v: i64, lr: f64, b1: f64, b2: f64, eps: f64, wd: f64, t: f64) {
    let scale = |x, s| nsl_tensor_mul_scalar(x, s, 0);

    let (a, b) = (scale(m, b1), scale(g, 1.0 - b1));
    let new_m = nsl_tensor_add(a, b, 0);
    nsl_tensor_copy_data(m, new_m);

    let (c, d) = (scale(v, b2), scale(g, 1.0 - b2));
    let e = nsl_tensor_mul(d, g, 0);
    let new_v = nsl_tensor_add(c, e, 0);
    nsl_tensor_copy_data(v, new_v);

    let m_hat = scale(m, 1.0 / (1.0 - nsl_pow_float(b1, t)));
    let v_hat = scale(v, 1.0 / (1.0 - nsl_pow_float(b2, t)));
    let top = scale(m_hat, lr);
    let root = nsl_tensor_sqrt(v_hat);
    let bottom = nsl_tensor_add_scalar(root, eps, 0);
    let update = nsl_tensor_div(top, bottom, 0);
    let new_p = if wd > 0.0 {
        let kept = scale(p, 1.0 - lr * wd);
        let out = nsl_tensor_sub(kept, update, 0);
        free(&[kept]);
        out
    } else {
        nsl_tensor_sub(p, update, 0)
    };
    nsl_tensor_copy_data(p, new_p);
    free(&[a, b, new_m, c, d, e, new_v, m_hat, v_hat, top, root, bottom, update, new_p]);
}

/// The ops `sgd_step` compiles to.
#[allow(clippy::too_many_arguments)]
fn chain_sgd(p: i64, g: i64, velocity: i64, lr: f64, mu: f64, damp: f64, wd: f64, nesterov: bool) {
    let scale = |x, s| nsl_tensor_mul_scalar(x, s, 0);

    let (a, b) = (scale(velocity, mu), scale(g, 1.0 - damp));
    let next = nsl_tensor_add(a, b, 0);
    nsl_tensor_copy_data(velocity, next);
    free(&[a, b, next]);

    let lookahead = nesterov.then(|| {
        let scaled = scale(velocity, mu);
        let out = nsl_tensor_add(g, scaled, 0);
        free(&[scaled]);
        out
    });
    let top = scale(lookahead.unwrap_or(velocity), lr);
    let new_p = if wd > 0.0 {
        let kept = scale(p, 1.0 - lr * wd);
        let out = nsl_tensor_sub(kept, top, 0);
        free(&[kept]);
        out
    } else {
        nsl_tensor_sub(p, top, 0)
    };
    nsl_tensor_copy_data(p, new_p);
    free(&[top, new_p]);
    if let Some(l) = lookahead {
        free(&[l]);
    }
}

/// Enough elements for both kernels to use several threads, and not a multiple
/// of a vector width.
const LEN: i64 = 400_003;

#[test]
fn adam_has_the_bits_of_the_tensor_ops() {
    // (lr, beta1, beta2, eps, weight_decay)
    let hypers = [
        (0.001, 0.9, 0.999, 1.0e-8, 0.01),
        (0.001, 0.9, 0.999, 1.0e-8, 0.0),
        // No decay branch for a negative or NaN weight_decay.
        (0.1, 0.8, 0.95, 1.0e-3, -1.0),
        (0.1, 0.8, 0.95, 1.0e-3, f64::NAN),
        // beta1 = 1 makes the bias correction infinite, eps = 0 the divide 0/0.
        (0.5, 1.0, 0.0, 0.0, 0.1),
        // A NaN scalar meets a NaN element: the element's survives.
        (nan(1, 1001), 0.9, 0.99, 1.0e-8, 0.1),
        (0.1, nan(0, 1002), 0.99, nan(1, 1003), 0.1),
        (0.1, 0.9, nan(2, 1004), 1.0e-8, 0.0),
    ];
    for dtype in [DTYPE_F32, DTYPE_F64] {
        for (lr, b1, b2, eps, wd) in hypers {
            let p = tensor(&[LEN], dtype, meeting(0));
            let g = tensor(&[LEN], dtype, meeting(1));
            let m = tensor(&[LEN], dtype, meeting(2));
            // Past the meetings, mostly a second moment's non-negative values,
            // specials included.
            let v = tensor(&[LEN], dtype, |i| {
                let x = meeting(3)(i);
                if i < MEETINGS || i % 101 == 0 { x } else { x.abs() }
            });
            let (q, n, w) = (copy(p), copy(m), copy(v));
            for t in [1.0, 2.0, 1000.0] {
                assert_eq!(nsl_optim_adam_step(p, g, m, v, lr, b1, b2, eps, wd, t), 1);
                chain_adam(q, g, n, w, lr, b1, b2, eps, wd, t);
                for (name, got, want) in [("param", p, q), ("m", m, n), ("v", v, w)] {
                    let (got, want) = (bits(got), bits(want));
                    let first = got.iter().zip(&want).position(|(a, b)| a != b);
                    assert_eq!(first, None, "{name}, dtype {dtype}, wd {wd}, t {t}");
                }
            }
            free(&[p, g, m, v, q, n, w]);
        }
    }
}

#[test]
fn sgd_has_the_bits_of_the_tensor_ops() {
    // (lr, momentum, dampening, weight_decay)
    let hypers = [
        (0.01, 0.9, 0.0, 0.0),
        (0.01, 0.9, 0.1, 0.01),
        (0.5, 0.0, 0.0, f64::NAN),
        (nan(1, 1001), nan(0, 1002), 0.1, 0.01),
        (0.1, 0.9, nan(2, 1003), 0.0),
    ];
    for dtype in [DTYPE_F32, DTYPE_F64] {
        for (lr, mu, damp, wd) in hypers {
            for nesterov in [false, true] {
                let p = tensor(&[LEN], dtype, meeting(0));
                let g = tensor(&[LEN], dtype, meeting(1));
                let vel = tensor(&[LEN], dtype, meeting(2));
                let (q, w) = (copy(p), copy(vel));
                for step in 0..3 {
                    let n = i8::from(nesterov);
                    assert_eq!(nsl_optim_sgd_step(p, g, vel, lr, mu, damp, wd, n), 1);
                    chain_sgd(q, g, w, lr, mu, damp, wd, nesterov);
                    for (name, got, want) in [("param", p, q), ("velocity", vel, w)] {
                        let (got, want) = (bits(got), bits(want));
                        let first = got.iter().zip(&want).position(|(a, b)| a != b);
                        assert_eq!(first, None, "{name}, dtype {dtype}, wd {wd}, nesterov {nesterov}, step {step}");
                    }
                }
                free(&[p, g, vel, q, w]);
            }
        }
    }
}

/// Both kernels decline `[param, gradient, s1, s2]` and leave them as they
/// were.
fn assert_declined(what: &str, [p, g, m, v]: [i64; 4]) {
    let before: Vec<_> = [p, g, m, v].iter().map(|&t| bits(t)).collect();
    assert_eq!(nsl_optim_adam_step(p, g, m, v, 0.1, 0.9, 0.99, 1e-8, 0.1, 1.0), 0, "adam: {what}");
    assert_eq!(nsl_optim_sgd_step(p, g, m, 0.1, 0.9, 0.0, 0.1, 1), 0, "sgd: {what}");
    let after: Vec<_> = [p, g, m, v].iter().map(|&t| bits(t)).collect();
    assert_eq!(before, after, "{what}: a declined step changed an operand");
}

fn four(shape: &[i64], dtype: u16) -> [i64; 4] {
    [1.0, 0.5, 0.25, 0.125].map(|x| tensor(shape, dtype, |i| x + i as f64))
}

#[test]
fn operands_that_are_not_dense_and_same_shaped_are_left_to_the_tensor_ops() {
    for dtype in [DTYPE_F32, DTYPE_F64] {
        let [p, g, m, v] = four(&[2, 3], dtype);

        let reshaped = tensor(&[3, 2], dtype, |i| i as f64);
        assert_declined("a gradient of another shape", [p, reshaped, m, v]);
        let flat = tensor(&[6], dtype, |i| i as f64);
        assert_declined("a gradient of another rank", [p, flat, m, v]);
        let one = tensor(&[1], dtype, |_| 2.0);
        assert_declined("a gradient that broadcasts", [p, one, m, v]);
        assert_declined("a state buffer of another shape", [p, g, reshaped, v]);
        let strided = nsl_tensor_transpose(reshaped, 0, 1);
        assert_declined("a strided gradient", [p, strided, m, v]);
        let other = tensor(&[2, 3], if dtype == DTYPE_F32 { DTYPE_F64 } else { DTYPE_F32 }, |i| i as f64);
        assert_declined("a gradient of another dtype", [p, other, m, v]);

        assert_declined("the parameter as its own gradient", [p, p, m, v]);
        // The two state buffers only meet in Adam.
        assert_eq!(nsl_optim_adam_step(p, g, m, m, 0.1, 0.9, 0.99, 1e-8, 0.1, 1.0), 0);
        assert_eq!(nsl_optim_sgd_step(p, g, p, 0.1, 0.9, 0.0, 0.1, 0), 0);

        free(&[strided, p, g, m, v, reshaped, flat, one, other]);
    }
}

#[test]
fn other_dtypes_empty_tensors_and_gpu_tensors_are_left_to_the_tensor_ops() {
    let f32s = four(&[5], DTYPE_F32);
    let bf16 = f32s.map(|t| nsl_tensor_cast(t, DTYPE_BF16 as i64));
    assert_declined("bf16", bf16);

    let empty = four(&[0], DTYPE_F32);
    assert_declined("no elements", empty);

    // Only the header says "device 1": the guard must not look any further.
    for i in 0..4 {
        unsafe { (*(f32s[i] as *mut NslTensor)).device = 1 };
        assert_eq!(nsl_optim_adam_step(f32s[0], f32s[1], f32s[2], f32s[3], 0.1, 0.9, 0.99, 1e-8, 0.0, 1.0), 0);
        unsafe { (*(f32s[i] as *mut NslTensor)).device = 0 };
    }

    free(&f32s);
    free(&bf16);
    free(&empty);
}

#[test]
fn misaligned_or_borrowed_storage_is_left_to_the_tensor_ops() {
    let [p, g, m, v] = four(&[5], DTYPE_F32);
    let header = |t: i64| unsafe { &mut *(t as *mut NslTensor) };

    // One byte off: declined before the data is read.
    for t in [p, g, m, v] {
        let data = header(t).data;
        header(t).data = (data as usize + 1) as *mut std::ffi::c_void;
        assert_eq!(nsl_optim_adam_step(p, g, m, v, 0.1, 0.9, 0.99, 1e-8, 0.0, 1.0), 0);
        header(t).data = data;
    }

    // A tensor that neither owns its data nor names an owner is read-only.
    for t in [p, m, v] {
        header(t).owns_data = 0;
        assert_eq!(nsl_optim_adam_step(p, g, m, v, 0.1, 0.9, 0.99, 1e-8, 0.0, 1.0), 0);
        header(t).owns_data = 1;
    }
    // The gradient is only read, so borrowed storage will do.
    header(g).owns_data = 0;
    assert_eq!(nsl_optim_adam_step(p, g, m, v, 0.1, 0.9, 0.99, 1e-8, 0.0, 1.0), 1);
    header(g).owns_data = 1;

    free(&[p, g, m, v]);
}

#[test]
fn a_step_on_part_of_a_buffer_changes_only_that_part() {
    let whole = tensor(&[10], DTYPE_F32, |i| i as f64);
    // Elements 3..7 as a contiguous view of `whole`.
    let part = NslTensor::new_view_i64(whole, &[4], &[1], 1, 4);
    unsafe {
        let view = &mut *(part as *mut NslTensor);
        view.data = (view.data as *mut f32).add(3).cast();
    }
    let g = tensor(&[4], DTYPE_F32, |_| 1.0);
    let vel = tensor(&[4], DTYPE_F32, |_| 0.0);
    assert_eq!(nsl_optim_sgd_step(part, g, vel, 1.0, 0.0, 0.0, 0.0, 0), 1);
    let got: Vec<f64> = (0..10).map(|i| NslTensor::from_ptr_ref(whole).read_scalar_as_f64(i)).collect();
    assert_eq!(got, [0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 7.0, 8.0, 9.0]);

    // A gradient taken from the same buffer as the parameter overlaps it.
    let overlap = NslTensor::new_view_i64(whole, &[4], &[1], 1, 4);
    unsafe {
        let view = &mut *(overlap as *mut NslTensor);
        view.data = (view.data as *mut f32).add(5).cast();
    }
    assert_eq!(nsl_optim_sgd_step(part, overlap, vel, 1.0, 0.0, 0.0, 0.0, 0), 0);

    free(&[part, overlap, whole, g, vel]);
}

#[test]
fn a_recording_tape_gets_the_tensor_ops() {
    let [p, g, m, v] = four(&[4], DTYPE_F32);
    let params = nsl_list_new();
    nsl_list_push(params, p);
    crate::autodiff::nsl_tape_start(params);
    assert_declined("a recording tape", [p, g, m, v]);
    // `@no_grad` inside it records nothing, so the kernel may run.
    crate::autodiff::nsl_tape_pause();
    assert_eq!(nsl_optim_sgd_step(p, g, m, 0.1, 0.9, 0.0, 0.0, 0), 1);
    crate::autodiff::nsl_tape_resume();
    crate::autodiff::nsl_tape_stop();
    assert_eq!(nsl_optim_sgd_step(p, g, m, 0.1, 0.9, 0.0, 0.0, 0), 1);
    nsl_list_free(params);
    free(&[p, g, m, v]);
}

#[cfg(feature = "interop-onnx")]
#[test]
fn an_onnx_trace_gets_the_tensor_ops() {
    let [p, g, m, v] = four(&[4], DTYPE_F32);
    let graph = crate::trace::tests::traced(g, |g| {
        assert_eq!(nsl_optim_adam_step(p, g, m, v, 0.1, 0.9, 0.99, 1e-8, 0.0, 1.0), 0);
        nsl_tensor_add(g, g, 0)
    });
    drop(graph);
    assert_eq!(nsl_optim_adam_step(p, g, m, v, 0.1, 0.9, 0.99, 1e-8, 0.0, 1.0), 1);
    free(&[p, g, m, v]);
}
