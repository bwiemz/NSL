//! The ops built on `vmath` give the same bits however they are reached: on a
//! view or a copy, with the tape recording or not, through the tape's backward
//! or source AD's, and along any axis.

use super::activation::*;
use super::ad_ops::{nsl_cross_entropy_backward, nsl_tensor_logsoftmax};
use super::arithmetic::nsl_tensor_mul;
use super::reduction::{nsl_tensor_softmax, nsl_tensor_sum};
use super::shape_ops::{nsl_tensor_contiguous, nsl_tensor_transpose};
use super::{nsl_tensor_free, NslTensor};
use crate::autodiff::{backward::nsl_tape_backward, nsl_tape_start, nsl_tape_stop};
use crate::cpu::{create_tensor_with_shape_rs_dtype, get_shape_vec};

type Unary = extern "C" fn(i64) -> i64;

const UNARY: [(&str, Unary); 5] = [
    ("exp", nsl_tensor_exp),
    ("tanh", nsl_tensor_tanh_act),
    ("sigmoid", nsl_tensor_sigmoid),
    ("silu", nsl_tensor_silu),
    ("gelu", nsl_tensor_gelu),
];

fn tensor(shape: &[i64], dtype: u16, value: impl Fn(usize) -> f64) -> i64 {
    let p = create_tensor_with_shape_rs_dtype(shape, dtype);
    let t = NslTensor::from_ptr_ref(p);
    for i in 0..t.len as usize {
        match dtype {
            1 => unsafe { *t.data_f32().add(i) = value(i) as f32 },
            _ => unsafe { *t.data_f64().add(i) = value(i) },
        }
    }
    p
}

/// The bits of a row-major tensor.
fn bits(p: i64) -> Vec<u64> {
    let t = NslTensor::from_ptr_ref(p);
    (0..t.len as usize).map(|i| t.read_scalar_as_f64(i).to_bits()).collect()
}

fn wave(i: usize) -> f64 {
    ((i * 7919) % 2003) as f64 / 100.0 - 10.0
}

/// `wave` with the values that take the unusual paths mixed in.
fn awkward(i: usize) -> f64 {
    let specials = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0, -0.0, 1e-40, -1e-40, 88.8, -104.0, 1e30];
    if i.is_multiple_of(7) { specials[i / 7 % specials.len()] } else { wave(i) }
}

fn list_of(ptrs: &[i64]) -> i64 {
    let l = crate::list::nsl_list_new();
    for &p in ptrs {
        crate::list::nsl_list_push(l, p);
    }
    l
}

fn free(ptrs: &[i64]) {
    for &p in ptrs {
        nsl_tensor_free(p);
    }
}

#[test]
fn a_strided_view_has_the_bits_of_its_contiguous_copy() {
    for dtype in [0, 1] {
        let base = tensor(&[37, 53], dtype, awkward);
        let view = nsl_tensor_transpose(base, 0, 1);
        let copy = nsl_tensor_contiguous(view);
        for (name, op) in UNARY {
            let (got, want) = (op(view), op(copy));
            assert_eq!(bits(got), bits(want), "{name} dtype {dtype}");
            free(&[got, want]);
        }
        for dim in [0, 1, -1] {
            for (name, op) in [("softmax", nsl_tensor_softmax as extern "C" fn(i64, i64) -> i64), ("log_softmax", nsl_tensor_logsoftmax)] {
                let (got, want) = (op(view, dim), op(copy, dim));
                assert_eq!(bits(got), bits(want), "{name} dim {dim} dtype {dtype}");
                free(&[got, want]);
            }
        }
        free(&[copy, view, base]);
    }
}

#[test]
fn recording_on_the_tape_changes_no_bits() {
    for dtype in [0, 1] {
        let x = tensor(&[9, 35], dtype, awkward);
        let params = list_of(&[x]);
        let run = |name: &str| match name {
            "softmax" => nsl_tensor_softmax(x, 1),
            "log_softmax" => nsl_tensor_logsoftmax(x, 0),
            name => UNARY.iter().find(|(n, _)| *n == name).map(|(_, op)| op(x)).unwrap(),
        };
        for name in ["exp", "tanh", "sigmoid", "silu", "gelu", "softmax", "log_softmax"] {
            let plain = run(name);
            nsl_tape_start(params);
            let taped = run(name);
            let want = bits(taped);
            nsl_tape_stop();
            assert_eq!(bits(plain), want, "{name} dtype {dtype}");
            free(&[plain, taped]);
        }
        crate::list::nsl_list_free(params);
        free(&[x]);
    }
}

/// The gradient the tape computes for `sum(op(x) * weight)`, or `sum(op(x))`
/// with no weight.
fn tape_gradient(x: i64, weight: Option<i64>, op: impl Fn(i64) -> i64) -> i64 {
    let params = list_of(&[x]);
    nsl_tape_start(params);
    let y = op(x);
    let weighted = weight.map(|w| nsl_tensor_mul(y, w, 0));
    let loss = nsl_tensor_sum(weighted.unwrap_or(y));
    let grads = nsl_tape_backward(loss, params);
    nsl_tape_stop();
    let grad = crate::list::NslList::from_ptr(grads);
    assert_eq!(grad.len, 1);
    let grad = unsafe { *grad.data };
    crate::list::nsl_list_free(grads);
    crate::list::nsl_list_free(params);
    free(&[loss, y]);
    if let Some(w) = weighted {
        free(&[w]);
    }
    grad
}

#[test]
fn the_tape_and_source_ad_backward_passes_agree_to_the_bit() {
    type Backward = extern "C" fn(i64, i64) -> i64;
    let ops: [(&str, Unary, Backward); 2] = [
        ("gelu", nsl_tensor_gelu, nsl_tensor_gelu_backward),
        ("silu", nsl_tensor_silu, nsl_tensor_silu_backward),
    ];
    for dtype in [0, 1] {
        for len in [1, 15, 16, 1003, 200_000] {
            let x = tensor(&[len], dtype, awkward);
            let weight = tensor(&[len], dtype, |i| wave(i + 5));
            for (name, forward, backward) in ops {
                let got = tape_gradient(x, Some(weight), |x| forward(x));
                let want = backward(weight, x);
                assert_eq!(bits(got), bits(want), "{name} dtype {dtype}, {len} elements");
                free(&[got, want]);
            }
            free(&[x, weight]);
        }
    }
}

/// Column `c` of the gradient of a softmax over the first axis, against the
/// gradient for that column alone.
#[test]
fn a_softmax_backward_along_the_first_axis_is_one_per_column() {
    let (rows, cols) = (70usize, 40usize);
    for dtype in [0, 1] {
        for (name, op) in [("softmax", nsl_tensor_softmax as extern "C" fn(i64, i64) -> i64), ("log_softmax", nsl_tensor_logsoftmax)] {
            let shape = [rows as i64, cols as i64];
            let x = tensor(&shape, dtype, wave);
            let weight = tensor(&shape, dtype, |i| wave(i + 3));
            let whole = tape_gradient(x, Some(weight), |x| op(x, 0));
            assert_eq!(get_shape_vec(NslTensor::from_ptr_ref(whole)), shape);
            let got = bits(whole);
            for c in [0, 1, 17, cols - 1] {
                let x_c = tensor(&[rows as i64, 1], dtype, |r| wave(r * cols + c));
                let w_c = tensor(&[rows as i64, 1], dtype, |r| wave(r * cols + c + 3));
                let column = tape_gradient(x_c, Some(w_c), |x| op(x, 0));
                for (r, want) in bits(column).iter().enumerate() {
                    assert_eq!(got[r * cols + c], *want, "{name} dtype {dtype} row {r} column {c}");
                }
                free(&[column, w_c, x_c]);
            }
            free(&[whole, weight, x]);
        }
    }
}

#[test]
fn empty_tensors_give_empty_results() {
    for dtype in [0, 1] {
        for (shape, dim) in [(&[0i64][..], 0), (&[0, 5], 1), (&[0, 5], 0), (&[5, 0], 1), (&[5, 0], 0), (&[2, 0, 3], 1)] {
            let x = tensor(shape, dtype, wave);
            let outputs = [
                nsl_tensor_softmax(x, dim),
                nsl_tensor_logsoftmax(x, dim),
                nsl_tensor_exp(x),
                nsl_tensor_gelu(x),
                tape_gradient(x, None, |x| nsl_tensor_softmax(x, dim)),
                tape_gradient(x, None, |x| nsl_tensor_logsoftmax(x, dim)),
                tape_gradient(x, None, |x| nsl_tensor_tanh_act(x)),
            ];
            for out in outputs {
                assert_eq!(get_shape_vec(NslTensor::from_ptr_ref(out)), shape, "dtype {dtype}");
            }
            free(&outputs);
            free(&[x]);
        }
    }
}

#[test]
fn a_rank_0_tensor_is_one_element() {
    for dtype in [0, 1] {
        let x = tensor(&[], dtype, |_| 0.5);
        for (name, op) in UNARY {
            let (got, row) = (op(x), tensor(&[1], dtype, |_| 0.5));
            let want = op(row);
            assert_eq!(NslTensor::from_ptr_ref(got).ndim, 0, "{name}");
            assert_eq!(bits(got), bits(want), "{name} dtype {dtype}");
            free(&[got, want, row]);
        }
        free(&[x]);
    }
}

/// Row by row, the gradient is `(softmax(row) - one_hot) * grad / valid` with
/// the forward op's softmax, and zero for an ignored target.
#[test]
fn cross_entropy_backward_uses_the_forward_softmax() {
    for dtype in [0, 1] {
        // Enough rows for several threads, and a row length with a tail.
        for (rows, classes) in [(1usize, 1usize), (7, 16), (600, 131)] {
            // Some targets are ignored, and one is past the last class.
            let target = |i: usize| match i % 5 {
                3 => -100,
                4 => classes as i64,
                _ => (i * 31 % classes) as i64,
            };
            let logits = tensor(&[rows as i64, classes as i64], dtype, wave);
            let targets = tensor(&[rows as i64], 1, |i| target(i) as f64);
            let seed = tensor(&[1], dtype, |_| 2.0);
            let out = nsl_cross_entropy_backward(seed, logits, targets);
            let softmax = nsl_tensor_softmax(logits, 1);
            let valid = (0..rows).filter(|&i| target(i) >= 0).count();
            let scale = 2.0 / valid.max(1) as f64;
            let (got, p) = (bits(out), NslTensor::from_ptr_ref(softmax));
            for i in 0..rows * classes {
                let (row, class) = (i / classes, i % classes);
                let one_hot = if target(row) == class as i64 { 1.0 } else { 0.0 };
                let want = if target(row) < 0 {
                    0.0
                } else if dtype == 1 {
                    f64::from((p.read_scalar_as_f64(i) as f32 - one_hot as f32) * scale as f32)
                } else {
                    (p.read_scalar_as_f64(i) - one_hot) * scale
                };
                assert_eq!(got[i], want.to_bits(), "dtype {dtype} {rows}x{classes} row {row} class {class}");
            }
            free(&[out, softmax, seed, targets, logits]);
        }
    }
}

/// Where `x * x` overflows f32, GELU is flat at 0 or has slope 1. The formula
/// multiplies that overflow by `sech^2 = 0`, which must not give NaN.
#[test]
fn the_gelu_gradient_of_a_huge_value_is_finite() {
    let values = [f32::MIN, -1e30, -1e20, -2e19, -1e12, 1e12, 2e19, 1e20, 1e30, f32::MAX];
    let x = tensor(&[values.len() as i64], 1, |i| f64::from(values[i]));
    let ones = tensor(&[values.len() as i64], 1, |_| 1.0);
    let want = values.map(|v| if v > 0.0 { 1.0 } else { 0.0 });
    for (how, grad) in [
        ("tape", tape_gradient(x, None, |x| nsl_tensor_gelu(x))),
        ("source AD", nsl_tensor_gelu_backward(ones, x)),
    ] {
        let t = NslTensor::from_ptr_ref(grad);
        let got: Vec<f64> = (0..values.len()).map(|i| t.read_scalar_as_f64(i)).collect();
        assert_eq!(got, want, "{how}");
        free(&[grad]);
    }
    free(&[ones, x]);
}
