//! Large host tensors run on several threads; these check that the result has
//! the bits of the same op on small pieces, which stay on one thread.

use super::activation::*;
use super::arithmetic::{nsl_tensor_add, nsl_tensor_div, nsl_tensor_matmul, nsl_tensor_mul, nsl_tensor_sub};
use super::reduction::nsl_tensor_softmax;
use super::{nsl_tensor_free, NslTensor};
use crate::cpu::create_tensor_with_shape_rs_dtype;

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
    // 160,000 elements at 10 ns or more each is well over two threads' worth.
    let (rows, cols) = (160, 1000);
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
