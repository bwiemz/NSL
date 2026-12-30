//! `+ - * /`, negation, the scalar ops, `bias_add` and `layernorm` against the
//! per-element loop: every float dtype, broadcast pattern and stride, sizes on
//! both sides of the threading threshold, and which NaN survives.

use super::arithmetic::*;
use super::shape_ops::{nsl_tensor_expand, nsl_tensor_transpose};
use super::{
    f32_to_bf16_bits, f32_to_f16_bits, nsl_rmsnorm_backward_fused, nsl_rmsnorm_dgamma_backward,
    nsl_rmsnorm_dx_backward, nsl_rmsnorm_dx_backward_add, nsl_tensor_add_inplace, nsl_tensor_bias_add,
    nsl_tensor_contiguous, nsl_tensor_free, nsl_tensor_layernorm, nsl_tensor_mul_scalar_inplace,
    nsl_tensor_rmsnorm, NslTensor, DTYPE_BF16, DTYPE_F32, DTYPE_F64, DTYPE_FP16, DTYPE_I32,
};
use crate::cpu::create_tensor_with_shape_rs_dtype;
use crate::tensor::fbip_flags::RELINQUISH_A;

const FLOATS: [u16; 4] = [DTYPE_F64, DTYPE_F32, DTYPE_FP16, DTYPE_BF16];

type Binary = (&'static str, extern "C" fn(i64, i64, u8) -> i64, fn(f32, f32) -> f32, fn(f64, f64) -> f64);

const BINARY: [Binary; 4] = [
    ("add", nsl_tensor_add, |a, b| a + b, |a, b| a + b),
    ("sub", nsl_tensor_sub, |a, b| a - b, |a, b| a - b),
    ("mul", nsl_tensor_mul, |a, b| a * b, |a, b| a * b),
    ("div", nsl_tensor_div, |a, b| a / b, |a, b| a / b),
];

/// Ordinary values with an infinity, a NaN, a negative zero and a tiny one.
fn value(i: usize) -> f64 {
    match i % 61 {
        7 => f64::INFINITY,
        19 => f64::NEG_INFINITY,
        23 => f64::NAN,
        31 => -0.0,
        41 => 1e-41,
        _ => ((i * 7919) % 20011) as f64 / 1000.0 - 10.0,
    }
}

fn tensor(shape: &[i64], dtype: u16, value: impl Fn(usize) -> f64) -> i64 {
    let p = create_tensor_with_shape_rs_dtype(shape, dtype);
    let t = NslTensor::from_ptr_ref(p);
    for i in 0..t.len as usize {
        // SAFETY: the buffer holds `len` elements of at least this size.
        unsafe {
            match dtype {
                DTYPE_FP16 => *(t.data as *mut u16).add(i) = f32_to_f16_bits(value(i) as f32),
                DTYPE_BF16 => *(t.data as *mut u16).add(i) = f32_to_bf16_bits(value(i) as f32),
                DTYPE_F32 => *(t.data as *mut f32).add(i) = value(i) as f32,
                _ => *(t.data as *mut f64).add(i) = value(i),
            }
        }
    }
    p
}

fn shape(p: i64) -> Vec<i64> {
    let t = NslTensor::from_ptr_ref(p);
    // SAFETY: a tensor's shape has `ndim` entries.
    (0..t.ndim as usize).map(|d| unsafe { *t.shape.add(d) }).collect()
}

/// The stored elements of a contiguous tensor, widened to f64.
fn values(p: i64) -> Vec<f64> {
    let t = NslTensor::from_ptr_ref(p);
    (0..t.len as usize).map(|i| t.read_scalar_as_f64(i)).collect()
}

/// The bits of each element of a contiguous tensor.
fn bits(p: i64) -> Vec<u64> {
    let t = NslTensor::from_ptr_ref(p);
    (0..t.len as usize)
        // SAFETY: `i` is below `len`.
        .map(|i| unsafe {
            match t.dtype {
                DTYPE_FP16 | DTYPE_BF16 => u64::from(*(t.data as *const u16).add(i)),
                DTYPE_F32 => u64::from((*(t.data as *const f32).add(i)).to_bits()),
                _ => (*(t.data as *const f64).add(i)).to_bits(),
            }
        })
        .collect()
}

/// `p`'s elements are `want`, computed in f32 (f64 for f64) from stored values
/// and narrowed to `p`'s dtype. NaNs only need to be NaNs: which one survives
/// has its own test.
fn assert_elements(p: i64, want: &[f64], what: &str) {
    let dtype = NslTensor::from_ptr_ref(p).dtype;
    let rounded = tensor(&[want.len() as i64], dtype, |i| want[i]);
    let got = values(p);
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, ((got_bits, want_bits), got)) in bits(p).into_iter().zip(bits(rounded)).zip(got).enumerate() {
        assert!(got_bits == want_bits || (got.is_nan() && want[i].is_nan()), "{what} at {i}: {got} is not {}", want[i]);
    }
    nsl_tensor_free(rounded);
}

fn apply(dtype: u16, f32_op: fn(f32, f32) -> f32, f64_op: fn(f64, f64) -> f64, a: f64, b: f64) -> f64 {
    match dtype {
        DTYPE_F64 => f64_op(a, b),
        _ => f64::from(f32_op(a as f32, b as f32)),
    }
}

/// The element of an operand of `shape` that element `flat` of `out` reads.
fn operand_index(shape: &[i64], out: &[i64], mut flat: usize) -> usize {
    let (mut index, mut stride) = (0, 1);
    for d in (0..out.len()).rev() {
        let coord = flat % out[d] as usize;
        flat /= out[d] as usize;
        if let Some(k) = (d + shape.len()).checked_sub(out.len()) {
            if shape[k] != 1 {
                index += coord * stride;
            }
            stride *= shape[k] as usize;
        }
    }
    index
}

/// `op(a, b)` for operands with these elements and shapes.
fn broadcast(dtype: u16, a: (&[f64], &[i64]), b: (&[f64], &[i64]), out: &[i64], op: &Binary) -> Vec<f64> {
    let len = out.iter().product::<i64>() as usize;
    (0..len)
        .map(|i| apply(dtype, op.2, op.3, a.0[operand_index(a.1, out, i)], b.0[operand_index(b.1, out, i)]))
        .collect()
}

#[test]
fn binary_ops_broadcast_like_the_per_element_loop() {
    let cases: &[(&[i64], &[i64])] = &[
        (&[], &[]),
        (&[1], &[1]),
        (&[63], &[63]),
        (&[0], &[0]),
        (&[2, 0, 3], &[3]),
        (&[3, 4], &[4]),
        (&[3, 4], &[3, 1]),
        (&[3, 1], &[1, 4]),
        (&[4], &[3, 4]),
        (&[], &[2, 3]),
        (&[2, 3], &[]),
        (&[2, 1, 3, 1, 2], &[1, 4, 1, 5, 1]),
        (&[3, 70, 9], &[70, 9]),
        (&[70, 33], &[70, 1]),
        // Over two threads' worth for every dtype.
        (&[500_000], &[500_000]),
        (&[1, 1000], &[600, 1]),
        (&[600, 1000], &[1000]),
        (&[250_000, 2], &[2]),
    ];
    for dtype in FLOATS {
        for &(sa, sb) in cases {
            let (a, b) = (tensor(sa, dtype, value), tensor(sb, dtype, |i| value(i + 11)));
            let (av, bv) = (values(a), values(b));
            for op in &BINARY {
                let out = op.1(a, b, 0);
                let want = broadcast(dtype, (&av, sa), (&bv, sb), &shape(out), op);
                assert_elements(out, &want, &format!("{} dtype {dtype} {sa:?} x {sb:?}", op.0));
                nsl_tensor_free(out);
            }
            nsl_tensor_free(a);
            nsl_tensor_free(b);
        }
    }
}

/// A transposed tensor is a view with its strides swapped.
#[test]
fn strided_operands_are_read_in_index_order() {
    for dtype in FLOATS {
        let (rows, cols) = (7, 5);
        let base = tensor(&[cols, rows], dtype, value);
        let view = nsl_tensor_transpose(base, 0, 1);
        let stored = values(base);
        let in_order: Vec<f64> = (0..rows * cols).map(|i| stored[((i % cols) * rows + i / cols) as usize]).collect();
        let other = tensor(&[rows, cols], dtype, |i| value(i + 3));
        let otherv = values(other);
        for op in &BINARY {
            let out = op.1(view, other, 0);
            let want = broadcast(dtype, (&in_order, &[rows, cols]), (&otherv, &[rows, cols]), &[rows, cols], op);
            assert_elements(out, &want, &format!("{} dtype {dtype} strided", op.0));
            nsl_tensor_free(out);
        }
        let out = nsl_tensor_neg(view);
        assert_elements(out, &in_order.iter().map(|v| -v).collect::<Vec<_>>(), "neg strided");
        nsl_tensor_free(out);
        let out = nsl_tensor_mul_scalar(view, 1.5, 0);
        let want: Vec<f64> = in_order.iter().map(|&v| apply(dtype, |x, s| x * s, |x, s| x * s, v, 1.5)).collect();
        assert_elements(out, &want, "mul_scalar strided");
        nsl_tensor_free(out);
        for p in [view, base, other] {
            nsl_tensor_free(p);
        }
    }
}

type Scalar = (&'static str, extern "C" fn(i64, f64, u8) -> i64, fn(f32, f32) -> f32, fn(f64, f64) -> f64);

#[test]
fn scalar_ops_and_neg_match_in_and_out_of_place() {
    let ops: [Scalar; 4] = [
        ("add_scalar", nsl_tensor_add_scalar, |a, b| a + b, |a, b| a + b),
        ("sub_scalar", nsl_tensor_sub_scalar, |a, b| a - b, |a, b| a - b),
        ("mul_scalar", nsl_tensor_mul_scalar, |a, b| a * b, |a, b| a * b),
        ("div_scalar", nsl_tensor_div_scalar, |a, b| a / b, |a, b| a / b),
    ];
    for dtype in FLOATS {
        for dims in [&[][..], &[0], &[2, 0], &[1], &[17], &[500_001]] {
            let x = tensor(dims, dtype, value);
            let xv = values(x);
            let out = nsl_tensor_neg(x);
            assert_elements(out, &xv.iter().map(|v| -v).collect::<Vec<_>>(), &format!("neg {dims:?}"));
            nsl_tensor_free(out);
            for (name, op, f32_op, f64_op) in ops {
                for s in [0.1, -3.0, 0.0, f64::INFINITY] {
                    // The scalar is not rounded to f16 first: it computes in f32.
                    let want: Vec<f64> = xv.iter().map(|&v| apply(dtype, f32_op, f64_op, v, s)).collect();
                    let what = format!("{name} {s} dtype {dtype} {dims:?}");
                    let out = op(x, s, 0);
                    assert_ne!(out, x);
                    assert_elements(out, &want, &what);
                    nsl_tensor_free(out);
                    let mine = tensor(dims, dtype, value);
                    let out = op(mine, s, RELINQUISH_A);
                    assert_eq!(out, mine, "{what}: in place");
                    assert_elements(out, &want, &what);
                    nsl_tensor_free(out);
                }
            }
            nsl_tensor_free(x);
        }
    }
}

#[test]
fn add_scalar_turns_i32_into_f32() {
    for n in [0, 5, 500_000] {
        let x = create_tensor_with_shape_rs_dtype(&[n], DTYPE_I32);
        let t = NslTensor::from_ptr_ref(x);
        for i in 0..n {
            // SAFETY: the buffer holds `n` i32s.
            unsafe { *(t.data as *mut i32).add(i as usize) = i as i32 - 3 };
        }
        let out = nsl_tensor_add_scalar(x, 0.5, 0);
        assert_eq!(NslTensor::from_ptr_ref(out).dtype, DTYPE_F32);
        assert_eq!(values(out), (0..n).map(|i| i as f64 - 2.5).collect::<Vec<_>>());
        nsl_tensor_free(out);
        nsl_tensor_free(x);
    }
}

#[test]
fn in_place_accumulation_matches_the_per_element_loop() {
    for dtype in [DTYPE_F64, DTYPE_F32] {
        for n in [0, 1, 33, 500_000] {
            let src = tensor(&[n], dtype, |i| value(i + 5));
            let srcv = values(src);
            let add = |a: f64, b: f64| apply(dtype, |a, b| a + b, |a, b| a + b, a, b);
            let mul = |a: f64, b: f64| apply(dtype, |a, b| a * b, |a, b| a * b, a, b);

            let dst = tensor(&[n], dtype, value);
            let mut want = values(dst);
            nsl_tensor_add_inplace(dst, src);
            want.iter_mut().zip(&srcv).for_each(|(w, &s)| *w = add(*w, s));
            assert_elements(dst, &want, "add_inplace");

            nsl_tensor_add_inplace(dst, dst);
            want.iter_mut().for_each(|w| *w = add(*w, *w));
            assert_elements(dst, &want, "add_inplace with itself");

            nsl_tensor_mul_scalar_inplace(dst, 0.3);
            want.iter_mut().for_each(|w| *w = mul(*w, 0.3));
            assert_elements(dst, &want, "mul_scalar_inplace");

            // Two roundings, not one fused.
            nsl_tensor_scalar_mul_add_inplace(dst, src, -0.7);
            want.iter_mut().zip(&srcv).for_each(|(w, &g)| *w = add(*w, mul(g, -0.7)));
            assert_elements(dst, &want, "scalar_mul_add_inplace");

            nsl_tensor_free(dst);
            nsl_tensor_free(src);
        }
    }
}

/// Where both operands are NaN, the first one's sign and payload come out,
/// wherever the element lies: in a vector, in a loop's tail or in another
/// thread's share. `add_inplace` keeps the source's.
#[test]
fn the_same_nan_survives_everywhere() {
    for dtype in [DTYPE_F32, DTYPE_F64] {
        let (first, second) = match dtype {
            DTYPE_F32 => (0x7fc0_0001_u64, 0xffc0_0002_u64),
            _ => (0x7ff8_0000_0000_0001, 0xfff8_0000_0000_0002),
        };
        let filled = |dims: &[i64], nan: u64| {
            let p = tensor(dims, dtype, |_| 0.0);
            let t = NslTensor::from_ptr_ref(p);
            for i in 0..t.len as usize {
                // SAFETY: `i` is below `len`.
                unsafe {
                    match dtype {
                        DTYPE_F32 => *(t.data as *mut u32).add(i) = nan as u32,
                        _ => *(t.data as *mut u64).add(i) = nan,
                    }
                }
            }
            p
        };
        let scalar = match dtype {
            DTYPE_F32 => f64::from(f32::from_bits(second as u32)),
            _ => f64::from_bits(second),
        };
        let all_are = |out: i64, nan: u64, what: &str| {
            let wrong = bits(out).iter().position(|&b| b != nan);
            assert_eq!(wrong, None, "{what} dtype {dtype}");
        };
        for n in [1, 3, 8, 17, 64, 1001, 500_000] {
            let (x, y, one, other) =
                (filled(&[n], first), filled(&[n], second), filled(&[1], first), filled(&[1], second));
            for (name, op, ..) in BINARY {
                for (a, b) in [(x, y), (x, other), (one, y)] {
                    let out = op(a, b, 0);
                    all_are(out, first, name);
                    nsl_tensor_free(out);
                }
            }
            for op in [nsl_tensor_add_scalar, nsl_tensor_mul_scalar] {
                let out = op(x, scalar, 0);
                all_are(out, first, "scalar op");
                nsl_tensor_free(out);
            }
            let out = nsl_tensor_bias_add(x, x);
            all_are(out, first, "bias_add");
            nsl_tensor_free(out);
            let bias = filled(&[n], second);
            let out = nsl_tensor_bias_add(x, bias);
            all_are(out, first, "bias_add");
            nsl_tensor_free(out);
            nsl_tensor_add_inplace(x, y);
            all_are(x, second, "add_inplace");
            for p in [x, y, one, other, bias] {
                nsl_tensor_free(p);
            }
        }
    }
}

#[test]
fn bias_add_adds_the_bias_to_every_row() {
    for dtype in [DTYPE_F64, DTYPE_F32] {
        for dims in [&[4][..], &[1, 1], &[0, 4], &[3, 0], &[5, 17], &[2, 3, 64], &[3000, 200]] {
            let cols = dims[dims.len() - 1];
            let (x, bias) = (tensor(dims, dtype, value), tensor(&[cols], dtype, |i| value(i + 2)));
            let (xv, bv) = (values(x), values(bias));
            let out = nsl_tensor_bias_add(x, bias);
            assert_eq!(shape(out), dims);
            let want: Vec<f64> = xv
                .iter()
                .enumerate()
                .map(|(i, &v)| apply(dtype, |a, b| a + b, |a, b| a + b, v, bv[i % cols as usize]))
                .collect();
            assert_elements(out, &want, &format!("bias_add {dims:?}"));
            for p in [out, x, bias] {
                nsl_tensor_free(p);
            }
        }
    }
}

/// LayerNorm as it is defined: each sum in element order, in f64.
fn textbook_layernorm(x: &[f64], w: &[f64], b: &[f64], eps: f64) -> Vec<f64> {
    let n = w.len();
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(n.max(1)) {
        let mean = row.iter().fold(0.0, |s, &v| s + v) / n as f64;
        let var = row.iter().fold(0.0, |s, &v| s + (v - mean) * (v - mean)) / n as f64;
        let inv_std = 1.0 / (var + eps).sqrt();
        out.extend(row.iter().zip(w).zip(b).map(|((&v, &w), &b)| (v - mean) * inv_std * w + b));
    }
    out
}

#[test]
fn layernorm_matches_the_textbook_recording_or_not() {
    // Rows are normalised a few at a time, then singly; the last shape is
    // several threads' worth.
    let finite = |i: usize| ((i * 7919) % 20011) as f64 / 1000.0 - 10.0;
    for dtype in [DTYPE_F64, DTYPE_F32] {
        for (rows, cols) in [(0, 4), (1, 1), (1, 9), (2, 16), (3, 5), (4, 8), (5, 7), (9, 3), (3001, 101)] {
            let x = tensor(&[rows, cols], dtype, finite);
            let w = tensor(&[cols], dtype, |i| finite(i + 1) * 0.1);
            let b = tensor(&[cols], dtype, |i| finite(i + 2) * 0.1);
            let want = textbook_layernorm(&values(x), &values(w), &values(b), 1e-5);
            let what = format!("layernorm [{rows}, {cols}] dtype {dtype}");
            let out = nsl_tensor_layernorm(x, w, b, 1e-5);
            assert_elements(out, &want, &what);
            nsl_tensor_free(out);

            let params = crate::list::nsl_list_new();
            crate::autodiff::nsl_tape_start(params);
            let out = nsl_tensor_layernorm(x, w, b, 1e-5);
            crate::autodiff::nsl_tape_stop();
            assert_elements(out, &want, &what);
            crate::list::nsl_list_free(params);
            for p in [out, x, w, b] {
                nsl_tensor_free(p);
            }
        }
    }
}

/// The weight and bias may be views: here, of a transposed 2-d buffer.
#[test]
fn layernorm_reads_a_strided_weight_in_index_order() {
    for dtype in [DTYPE_F64, DTYPE_F32] {
        let x = tensor(&[3, 6], dtype, |i| i as f64 * 0.25);
        let base = tensor(&[3, 2], dtype, |i| i as f64 + 1.0);
        let view = nsl_tensor_transpose(base, 0, 1);
        let in_order = [1.0, 3.0, 5.0, 2.0, 4.0, 6.0];
        let zero = tensor(&[6], dtype, |_| 0.0);
        for (w, b) in [(view, zero), (zero, view)] {
            let out = nsl_tensor_layernorm(x, w, b, 1e-5);
            let wv: &[f64] = if w == view { &in_order } else { &[0.0; 6] };
            let bv: &[f64] = if b == view { &in_order } else { &[0.0; 6] };
            assert_elements(out, &textbook_layernorm(&values(x), wv, bv, 1e-5), "layernorm strided");
            nsl_tensor_free(out);
        }
        for p in [view, base, zero, x] {
            nsl_tensor_free(p);
        }
    }
}

/// `rmsnorm` and its backward ops read the weight straight from its buffer:
/// a view was read in storage order, and a broadcast one (a stride of 0) past
/// its end. Each op must answer as it does for a row-major copy.
#[test]
fn rmsnorm_and_its_backward_read_a_strided_weight_in_index_order() {
    let list_of = |v: i64| {
        let list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(list, v);
        list
    };
    let item = |list: i64, i: i64| crate::list::nsl_list_get(list, i);
    for dtype in [DTYPE_F64, DTYPE_F32] {
        let x = tensor(&[3, 6], dtype, |i| i as f64 * 0.25 - 2.0);
        let dy = tensor(&[3, 6], dtype, |i| (i % 5) as f64 - 1.5);
        let res = tensor(&[3, 6], dtype, |i| i as f64 * 0.125);
        let base = tensor(&[3, 2], dtype, |i| i as f64 + 1.0);
        let one = tensor(&[1], dtype, |_| 2.0);
        for view in [nsl_tensor_transpose(base, 0, 1), nsl_tensor_expand(one, list_of(6))] {
            assert!(!NslTensor::from_ptr_ref(view).is_contiguous());
            let copy = nsl_tensor_contiguous(view);
            let run = |w: i64| {
                let fused = nsl_rmsnorm_backward_fused(dy, x, w, res, 1e-5);
                [
                    nsl_tensor_rmsnorm(x, w, 1e-5),
                    nsl_rmsnorm_dx_backward(dy, x, w, 1e-5),
                    nsl_rmsnorm_dx_backward_add(dy, x, w, res, 1e-5),
                    nsl_rmsnorm_dgamma_backward(dy, x, w, 1e-5),
                    item(fused, 0),
                    item(fused, 1),
                ]
            };
            let ops = ["forward", "dx", "dx_add", "dgamma", "fused dx", "fused dgamma"];
            for ((got, want), op) in run(view).into_iter().zip(run(copy)).zip(ops) {
                assert_elements(got, &values(want), &format!("rmsnorm {op} dtype {dtype}"));
                nsl_tensor_free(got);
                nsl_tensor_free(want);
            }
            nsl_tensor_free(copy);
            nsl_tensor_free(view);
        }
        for p in [x, dy, res, base, one] {
            nsl_tensor_free(p);
        }
    }
}

/// An empty tensor's data pointer may be null (a DLPack import of an empty
/// array), and no slice may be made of it.
#[test]
fn an_empty_tensor_without_a_buffer_is_never_read() {
    let without_buffer = |dims: &[i64], dtype: u16| {
        let p = tensor(dims, dtype, value);
        NslTensor::from_ptr(p).data = std::ptr::null_mut();
        p
    };
    for dtype in FLOATS {
        let (a, b, one) = (without_buffer(&[0], dtype), without_buffer(&[0], dtype), tensor(&[1], dtype, value));
        for op in &BINARY {
            for (x, y) in [(a, b), (a, one), (one, b)] {
                nsl_tensor_free(op.1(x, y, 0));
            }
            assert_eq!(op.1(a, b, RELINQUISH_A), a, "{}: in place", op.0);
        }
        nsl_tensor_free(nsl_tensor_neg(a));
        for op in [nsl_tensor_add_scalar, nsl_tensor_sub_scalar, nsl_tensor_mul_scalar, nsl_tensor_div_scalar] {
            nsl_tensor_free(op(a, 2.0, 0));
            assert_eq!(op(a, 2.0, RELINQUISH_A), a);
        }
        if dtype == DTYPE_F32 || dtype == DTYPE_F64 {
            nsl_tensor_add_inplace(a, b);
            nsl_tensor_mul_scalar_inplace(a, 2.0);
            nsl_tensor_scalar_mul_add_inplace(a, b, 2.0);
            let (rows, bias) = (without_buffer(&[0, 3], dtype), tensor(&[3], dtype, value));
            nsl_tensor_free(nsl_tensor_bias_add(rows, bias));
            nsl_tensor_free(nsl_tensor_layernorm(rows, bias, bias, 1e-5));
            nsl_tensor_free(rows);
            nsl_tensor_free(bias);
        }
        for p in [a, b, one] {
            nsl_tensor_free(p);
        }
    }
}
