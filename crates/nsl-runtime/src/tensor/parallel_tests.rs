//! Large host tensors run on several threads; these check that the result has
//! the bits of the same op on small pieces, which stay on one thread.

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha12Rng;

use super::activation::*;
use super::ad_ops::nsl_tensor_logsoftmax;
use super::arithmetic::{nsl_tensor_add, nsl_tensor_div, nsl_tensor_matmul, nsl_tensor_mul, nsl_tensor_sub};
use super::reduction::{nsl_tensor_softmax, nsl_tensor_sum};
use super::shape_ops::{nsl_tensor_contiguous, nsl_tensor_expand, nsl_tensor_transpose};
use super::{nsl_tensor_dropout, nsl_tensor_dropout_fwd_mask, nsl_tensor_free, NslTensor};
use crate::cpu::create_tensor_with_shape_rs_dtype;
use crate::list::{nsl_list_free, nsl_list_get};
use crate::sampling::{nsl_manual_seed, rng_u64};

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

fn bits(p: i64) -> Vec<u64> {
    let t = NslTensor::from_ptr_ref(p);
    (0..t.len as usize).map(|i| t.read_scalar_as_f64(i).to_bits()).collect()
}

fn wave(i: usize) -> f64 {
    ((i * 7919) % 20011) as f64 / 1000.0 - 10.0
}

/// `op` on `rows` rows at once against `op` on each row alone.
fn same_by_rows(name: &str, rows: usize, cols: usize, dtype: u16, op: &dyn Fn(i64) -> i64) {
    let whole = tensor(&[rows as i64, cols as i64], dtype, wave);
    let out = op(whole);
    let got = bits(out);
    for r in 0..rows {
        let row = tensor(&[1, cols as i64], dtype, |i| wave(r * cols + i));
        let want = op(row);
        assert_eq!(got[r * cols..(r + 1) * cols], bits(want)[..], "{name} dtype {dtype} row {r}");
        nsl_tensor_free(row);
        nsl_tensor_free(want);
    }
    nsl_tensor_free(whole);
    nsl_tensor_free(out);
}

#[test]
fn threaded_ops_have_the_bits_of_the_single_threaded_ones() {
    // 400,000 elements at 1 ns or more each is four threads' worth for every
    // op here.
    let (rows, cols) = (400, 1000);
    for dtype in [0, 1] {
        let unary: [(&str, extern "C" fn(i64) -> i64); 6] = [
            ("exp", nsl_tensor_exp),
            ("log", nsl_tensor_log),
            ("gelu", nsl_tensor_gelu),
            ("silu", nsl_tensor_silu),
            ("sigmoid", nsl_tensor_sigmoid),
            ("tanh", nsl_tensor_tanh_act),
        ];
        for (name, op) in unary {
            same_by_rows(name, rows, cols, dtype, &|x| op(x));
        }
        same_by_rows("gelu_backward", rows, cols, dtype, &|x| nsl_tensor_gelu_backward(x, x));
        same_by_rows("softmax", rows, cols, dtype, &|x| nsl_tensor_softmax(x, -1));
        same_by_rows("log_softmax", rows, cols, dtype, &|x| nsl_tensor_logsoftmax(x, -1));
    }
}

#[test]
fn threaded_elementwise_ops_have_the_bits_of_the_textbook_loop() {
    // 1 ns an element, so this is four threads' worth.
    let n = 400_000;
    let (x, y) = (wave, |i: usize| wave(i + 11) * 0.37);
    let ops: [(&str, extern "C" fn(i64, i64, u8) -> i64, fn(f64, f64) -> f64, fn(f32, f32) -> f32); 4] = [
        ("add", nsl_tensor_add, |a, b| a + b, |a, b| a + b),
        ("sub", nsl_tensor_sub, |a, b| a - b, |a, b| a - b),
        ("mul", nsl_tensor_mul, |a, b| a * b, |a, b| a * b),
        ("div", nsl_tensor_div, |a, b| a / b, |a, b| a / b),
    ];
    for dtype in [0, 1] {
        let (a, b) = (tensor(&[n as i64], dtype, x), tensor(&[n as i64], dtype, y));
        for (name, op, f64_op, f32_op) in ops {
            let out = op(a, b, 0);
            let t = NslTensor::from_ptr_ref(out);
            for i in 0..n {
                let want = match dtype {
                    1 => f64::from(f32_op(x(i) as f32, y(i) as f32)),
                    _ => f64_op(x(i), y(i)),
                };
                assert_eq!(t.read_scalar_as_f64(i).to_bits(), want.to_bits(), "{name} dtype {dtype} at {i}");
            }
            nsl_tensor_free(out);
        }
        nsl_tensor_free(a);
        nsl_tensor_free(b);
    }
}

/// Slices along the first axis are not contiguous, so they take the strided
/// walk: column `c` of the whole against the column alone.
#[test]
fn a_threaded_softmax_over_the_first_axis_normalizes_each_column() {
    let (rows, cols) = (400usize, 300usize);
    let whole = tensor(&[rows as i64, cols as i64], 1, wave);
    let out = nsl_tensor_softmax(whole, 0);
    let got = bits(out);
    for c in [0, 1, 150, 299] {
        let column = tensor(&[rows as i64, 1], 1, |r| wave(r * cols + c));
        let want = nsl_tensor_softmax(column, 0);
        for (r, w) in bits(want).iter().enumerate() {
            assert_eq!(got[r * cols + c], *w, "row {r} column {c}");
        }
        nsl_tensor_free(column);
        nsl_tensor_free(want);
    }
    nsl_tensor_free(whole);
    nsl_tensor_free(out);
}

/// `[2, 1, 3, 40, 50] @ [5, 1, 50, 60]`: both operands broadcast somewhere,
/// and each of the 30 products must read its own matrices.
#[test]
fn a_broadcast_batched_matmul_reads_the_right_matrices() {
    let (m, k, n) = (40usize, 50usize, 60usize);
    let a = tensor(&[2, 1, 3, m as i64, k as i64], 1, wave);
    let b = tensor(&[5, 1, k as i64, n as i64], 1, |i| wave(i + 5));
    let out = nsl_tensor_matmul(a, b, 0);
    let t = NslTensor::from_ptr_ref(out);
    assert_eq!(crate::cpu::get_shape_vec(t), [2, 5, 3, 40, 60]);
    let got = bits(out);
    for i in 0..2 {
        for j in 0..5 {
            for l in 0..3 {
                let one_a = tensor(&[m as i64, k as i64], 1, |x| wave((i * 3 + l) * m * k + x));
                let one_b = tensor(&[k as i64, n as i64], 1, |x| wave(j * k * n + x + 5));
                let want = nsl_tensor_matmul(one_a, one_b, 0);
                let at = ((i * 5 + j) * 3 + l) * m * n;
                assert_eq!(got[at..at + m * n], bits(want)[..], "product {i},{j},{l}");
                for p in [one_a, one_b, want] {
                    nsl_tensor_free(p);
                }
            }
        }
    }
    for p in [a, b, out] {
        nsl_tensor_free(p);
    }
}

/// A batch dimension of 0 leaves no products to compute, also when the other
/// operand broadcasts along it.
#[test]
fn a_batched_matmul_over_no_batches_is_empty() {
    for (a_batch, b_batch) in [(0, 0), (1, 0), (0, 1)] {
        let a = create_tensor_with_shape_rs_dtype(&[a_batch, 2, 3], 1);
        let b = create_tensor_with_shape_rs_dtype(&[b_batch, 3, 4], 1);
        let out = nsl_tensor_matmul(a, b, 0);
        assert_eq!(crate::cpu::get_shape_vec(NslTensor::from_ptr_ref(out)), [0, 2, 4]);
        assert_eq!(NslTensor::from_ptr_ref(out).len, 0);
        for p in [a, b, out] {
            nsl_tensor_free(p);
        }
    }
}

/// Matmul reads a transposed or expanded operand through its strides, so it
/// must give what the contiguous copy of that view gives.
#[test]
fn matmul_of_a_view_equals_matmul_of_its_copy() {
    let same = |name: &str, a: i64, b: i64| {
        let (a_copy, b_copy) = (nsl_tensor_contiguous(a), nsl_tensor_contiguous(b));
        let (got, want) = (nsl_tensor_matmul(a, b, 0), nsl_tensor_matmul(a_copy, b_copy, 0));
        assert_eq!(bits(got), bits(want), "{name}");
        for p in [a_copy, b_copy, got, want] {
            nsl_tensor_free(p);
        }
    };
    let expanded = |p: i64, shape: &[i64]| {
        let list = crate::list::nsl_list_new();
        for &d in shape {
            crate::list::nsl_list_push(list, d);
        }
        let view = nsl_tensor_expand(p, list);
        crate::list::nsl_list_free(list);
        view
    };
    for dtype in [0, 1] {
        // Few and many rows: the two kinds of kernel.
        for m in [1, 40] {
            let x = tensor(&[m, 300], dtype, wave);
            let w = tensor(&[70, 300], dtype, |i| wave(i + 3));
            let w_t = nsl_tensor_transpose(w, 0, 1);
            same("a transposed weight", x, w_t);

            let y = tensor(&[2, 300, m], dtype, |i| wave(i + 7));
            let y_t = nsl_tensor_transpose(y, 1, 2);
            same("batched and transposed on the left", y_t, w_t);

            let row = tensor(&[1, 300], dtype, |i| wave(i + 9));
            let rows = expanded(row, &[m, 300]);
            same("one row, expanded", rows, w_t);

            let one = tensor(&[300, 1], dtype, |i| wave(i + 13));
            let columns = expanded(one, &[300, 33]);
            same("one column, expanded", x, columns);

            for p in [w_t, y_t, rows, columns, x, w, y, row, one] {
                nsl_tensor_free(p);
            }
        }
    }
}

/// The gradient through a transposed operand, checked against its closed form:
/// for `sum(x @ w^T)`, `dw[j, l]` is the sum of column `l` of `x`. Small whole
/// numbers, so every step is exact.
#[test]
fn matmul_of_a_view_has_the_right_gradient() {
    let (m, k, n) = (5usize, 300usize, 7usize);
    let whole = |i: usize| (i % 7) as f64 - 3.0;
    for dtype in [0, 1] {
        let x = tensor(&[m as i64, k as i64], dtype, whole);
        let w = tensor(&[n as i64, k as i64], dtype, |i| whole(i + 1));
        let params = crate::list::nsl_list_new();
        crate::list::nsl_list_push(params, w);
        crate::autodiff::nsl_tape_start(params);
        let w_t = nsl_tensor_transpose(w, 0, 1);
        let product = nsl_tensor_matmul(x, w_t, 0);
        let loss = nsl_tensor_sum(product);
        let grads = crate::autodiff::nsl_tape_backward(loss, params);
        crate::autodiff::nsl_tape_stop();

        // The gradient may itself be a view; copy it into row-major order.
        let dw = NslTensor::from_ptr_ref(nsl_tensor_contiguous(crate::list::nsl_list_get(grads, 0)));
        assert_eq!(crate::cpu::get_shape_vec(dw), [n as i64, k as i64]);
        for j in 0..n {
            for l in 0..k {
                let want: f64 = (0..m).map(|i| whole(i * k + l)).sum();
                assert_eq!(dw.read_scalar_as_f64(j * k + l), want, "dtype {dtype} dw[{j}, {l}]");
            }
        }
    }
}

/// An inner dimension of 0 makes every element an empty sum.
#[test]
fn a_matmul_over_an_empty_inner_dimension_is_zeros() {
    for dtype in [0, 1] {
        let a = create_tensor_with_shape_rs_dtype(&[2, 0], dtype);
        let b = create_tensor_with_shape_rs_dtype(&[0, 3], dtype);
        let out = nsl_tensor_matmul(a, b, 0);
        assert_eq!(crate::cpu::get_shape_vec(NslTensor::from_ptr_ref(out)), [2, 3]);
        assert_eq!(bits(out), [0; 6]);
        for p in [a, b, out] {
            nsl_tensor_free(p);
        }
    }
}

/// Dropout on several threads keeps the elements one loop over the training
/// stream would, and leaves the stream where that loop would.
#[test]
fn threaded_dropout_is_one_draw_after_another() {
    // 400,001 elements at 5 ns each: several threads' worth.
    let n = 400_001;
    let p = 0.3;
    let scale = 1.0 / (1.0 - p);
    let mut reference = ChaCha12Rng::seed_from_u64(7);
    nsl_manual_seed(7);
    for dtype in [0, 1] {
        let x = tensor(&[n as i64], dtype, wave);
        let mut loop_over_the_stream = || {
            let mut mask = Vec::with_capacity(n);
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let keep = if reference.random::<f64>() >= p { 1.0 } else { 0.0 };
                mask.push(f64::to_bits(keep));
                out.push(match dtype {
                    1 => f64::from((f64::from(wave(i) as f32) * keep * scale) as f32).to_bits(),
                    _ => (wave(i) * keep * scale).to_bits(),
                });
            }
            (out, mask)
        };

        let (out, _) = loop_over_the_stream();
        let got = nsl_tensor_dropout(x, p, 1);
        assert!(bits(got) == out, "dropout, dtype {dtype}");
        nsl_tensor_free(got);

        let (out, mask) = loop_over_the_stream();
        let pair = nsl_tensor_dropout_fwd_mask(x, p);
        let (got, got_mask) = (nsl_list_get(pair, 0), nsl_list_get(pair, 1));
        assert!(bits(got) == out, "dropout_fwd_mask, dtype {dtype}");
        assert!(bits(got_mask) == mask, "the mask, dtype {dtype}");
        nsl_list_free(pair);
        nsl_tensor_free(got);
        nsl_tensor_free(got_mask);

        assert_eq!(rng_u64(), reference.random::<u64>(), "the draw after, dtype {dtype}");
        nsl_tensor_free(x);
    }
}
