//! The weight gradient of a batched matmul against one weight matrix.

use std::mem::MaybeUninit;

use crate::cpu_matmul::{self, BatchDim, Operand};
use crate::par::Shared;
use crate::tensor::strided_copy::layout;
use crate::tensor::NslTensor;
use crate::vmath::{self, Vectorised};

/// Products of the batch formed together, when one alone is too little work to
/// keep the threads busy.
const GROUP: usize = 8;

/// A product of at least this many multiply-adds is threaded on its own, so it
/// is formed alone.
const OWN_THREADS_MACS: usize = 3_200_000;

/// `d/dW sum(G * (X @ W))` for `X: [B, T, d]` with `B >= 2` and one weight
/// `W: [d, o]` or `[1, d, o]`: the sum over `b` of `X_b^T @ G_b`, in `W`'s
/// shape. `x_t` is `X` with its last two dims swapped and `g` is `[B, T, o]`.
///
/// The general rule (`X^T @ G`, then sum the batch away) holds all `B`
/// products, `[B, d, o]`, at once. Here a few are formed at a time and added as
/// they come. Every cell adds the same products in the same order, in `f64`
/// and narrowed once, so the bits are those of the general rule.
///
/// `None` when the operands are not of this form, or live on a device.
pub(crate) fn summed_weight_grad(x_t: i64, g: i64, w_shape: &[i64]) -> Option<i64> {
    let (x_header, g_header) = (NslTensor::from_ptr_ref(x_t), NslTensor::from_ptr_ref(g));
    let ((&[batch, d, t], x_strides), (&[g_batch, g_t, o], g_strides)) =
        (layout(x_header), layout(g_header))
    else {
        return None;
    };
    let weight_matches = matches!(*w_shape, [rows, cols] | [1, rows, cols] if rows == d && cols == o);
    let dtype = x_header.dtype;
    if batch < 2
        || (g_batch, g_t) != (batch, t)
        || !weight_matches
        || x_header.device > 0
        || g_header.device > 0
        || g_header.dtype != dtype
        || dtype > 1
    {
        return None;
    }

    let result = crate::cpu::create_tensor_with_shape_rs_dtype(w_shape, dtype);
    let (batch, d, t, o) = (batch as usize, d as usize, t as usize, o as usize);
    if d * o == 0 {
        return Some(result);
    }
    let group = if d.saturating_mul(t).saturating_mul(o) >= OWN_THREADS_MACS { 1 } else { batch.min(GROUP) };

    // Both operands are read where they lie, through their strides.
    let dims = |count: usize| {
        [BatchDim { extent: count, a_step: x_strides[0] as isize, b_step: g_strides[0] as isize }]
    };
    let (x_rs, x_cs) = (x_strides[1] as isize, x_strides[2] as isize);
    let (g_rs, g_cs) = (g_strides[1] as isize, g_strides[2] as isize);
    let out = NslTensor::from_ptr_ref(result);
    if dtype == 1 {
        let (x, g) = (x_header.data_f32() as *const f32, g_header.data_f32() as *const f32);
        sum_products(batch, group, d, o, out.data_f32(), |total| total as f32, |first, count, into| {
            // SAFETY: `first + count <= batch` matrices of each operand, and
            // `into` holds `count` products.
            unsafe {
                let a = Operand { data: x.offset(first as isize * x_strides[0] as isize), rs: x_rs, cs: x_cs };
                let b = Operand { data: g.offset(first as isize * g_strides[0] as isize), rs: g_rs, cs: g_cs };
                cpu_matmul::matmul(a, b, into, &dims(count), d, t, o);
            }
        });
    } else {
        let (x, g) = (x_header.data_f64() as *const f64, g_header.data_f64() as *const f64);
        sum_products(batch, group, d, o, out.data_f64(), |total| total, |first, count, into| {
            // SAFETY: as above.
            unsafe {
                let a = Operand { data: x.offset(first as isize * x_strides[0] as isize), rs: x_rs, cs: x_cs };
                let b = Operand { data: g.offset(first as isize * g_strides[0] as isize), rs: g_rs, cs: g_cs };
                cpu_matmul::matmul(a, b, into, &dims(count), d, t, o);
            }
        });
    }
    Some(result)
}

/// `out[d, o]` = the sum of the `batch` products, each cell added in `f64` in
/// batch order. `products(first, count, into)` writes products `first..first +
/// count` to the matrices at `into`.
fn sum_products<T: Copy + Default + Into<f64> + Send>(
    batch: usize,
    group: usize,
    d: usize,
    o: usize,
    out: *mut T,
    narrow: impl Fn(f64) -> T + Sync,
    products: impl Fn(usize, usize, *mut T),
) {
    let cells = d * o;
    // Neither is zeroed up front, which would be one thread's work: `products`
    // fills `buffer`, and the first group's threads start `total` at zero.
    let mut total = Vec::<MaybeUninit<f64>>::with_capacity(cells);
    let mut buffer = Vec::<MaybeUninit<T>>::with_capacity(group * cells);
    // SAFETY: elements that need not be initialised.
    unsafe {
        total.set_len(cells);
        buffer.set_len(group * cells);
    }
    for first in (0..batch).step_by(group) {
        let count = group.min(batch - first);
        let last = first + count == batch;
        products(first, count, buffer.as_mut_ptr().cast::<T>());
        let (sums, parts) = (Shared(total.as_mut_ptr()), Shared(buffer.as_mut_ptr().cast::<T>()));
        let out = Shared(out);
        crate::par::split_often(d, o * count, |rows| {
            let (start, len) = (rows.start * o, rows.len() * o);
            // SAFETY: the row ranges are disjoint. `buffer` is only read, and
            // `products` has written `count` products to it. These cells of
            // `total` are zeroed in the first group, which makes them 0.0.
            let (sums, products) = unsafe {
                if first == 0 {
                    std::ptr::write_bytes(sums.at(start), 0, len);
                }
                (
                    std::slice::from_raw_parts_mut(sums.at(start).cast::<f64>(), len),
                    std::slice::from_raw_parts(parts.at(0) as *const T, count * cells),
                )
            };
            vmath::vectorised(AddProducts { sums: &mut *sums, products, cells, start });
            if last {
                for (i, &sum) in sums.iter().enumerate() {
                    // SAFETY: `out` holds `d * o` elements, and these are this
                    // thread's.
                    unsafe { *out.at(start + i) = narrow(sum) };
                }
            }
        });
    }
}

/// Adds cells `start..start + sums.len()` of each of the products in
/// `products`, `cells` elements each, to `sums`, one product after another.
struct AddProducts<'a, T> {
    sums: &'a mut [f64],
    products: &'a [T],
    cells: usize,
    start: usize,
}

impl<T: Copy + Into<f64>> Vectorised for AddProducts<'_, T> {
    #[inline(always)]
    fn run(self) {
        let AddProducts { sums, products, cells, start } = self;
        for product in products.chunks_exact(cells) {
            for (sum, &v) in sums.iter_mut().zip(&product[start..]) {
                let v: f64 = v.into();
                // The last NaN is kept, as `sum_dim` keeps it: written out,
                // since a vectorised add keeps either one.
                *sum = if v.is_nan() { v } else { *sum + v };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::grad_utils::reduce_grad_for_broadcast;
    use crate::cpu::create_tensor_with_shape_rs_dtype;
    use crate::autodiff::kernels::tests::{bits, values, Element};
    use crate::tensor::{nsl_tensor_free, nsl_tensor_matmul, nsl_tensor_transpose};
    use crate::vmath::{run_on, Isa};

    /// Values whose sum depends on the order of the additions, zeros of both
    /// signs among them.
    fn filled(shape: &[i64], dtype: u16, seed: usize) -> i64 {
        let p = create_tensor_with_shape_rs_dtype(shape, dtype);
        let t = NslTensor::from_ptr_ref(p);
        for i in 0..t.len as usize {
            let i = i + seed;
            let v = match i % 31 {
                5 => -0.0,
                _ => (((i * 7919) % 2003) as f64 - 1001.0) * if i.is_multiple_of(13) { 1.0e4 } else { 1.0e-3 },
            };
            t.write_scalar_from_f64(i - seed, v);
        }
        p
    }

    fn tensor_bits(p: i64) -> (Vec<i64>, Vec<u64>) {
        let t = NslTensor::from_ptr_ref(p);
        let values = (0..t.len as usize).map(|i| t.read_scalar_as_f64(i).to_bits()).collect();
        (crate::tensor::get_shape_vec(t), values)
    }

    #[test]
    fn summed_gradient_has_the_bits_of_the_general_rule() {
        let cases = [
            (2, 5, 4, 3),
            (3, 1, 1, 1),
            (5, 7, 4, 3),
            (9, 40, 12, 10),
            (19, 3, 2, 700),
            // Each product large enough to be threaded on its own.
            (3, 128, 256, 256),
            // Sums large enough to be shared among threads, over three groups.
            (17, 2, 400, 300),
            (4, 0, 3, 2),
            (3, 4, 0, 2),
            (3, 4, 2, 0),
        ];
        for (batch, t, d, o) in cases {
            for dtype in [0, 1] {
                let x = filled(&[batch, t, d], dtype, 1);
                let x_t = nsl_tensor_transpose(x, -2, -1);
                let g = filled(&[batch, t, o], dtype, 7);
                for w_shape in [vec![d, o], vec![1, d, o]] {
                    let full = nsl_tensor_matmul(x_t, g, 0);
                    let want = reduce_grad_for_broadcast(full, &w_shape);
                    let got = summed_weight_grad(x_t, g, &w_shape).expect("the batched form");
                    assert!(tensor_bits(got) == tensor_bits(want), "[{batch}, {t}, {d}] @ {w_shape:?} x {o}, dtype {dtype}");
                    for p in [full, want, got] {
                        nsl_tensor_free(p);
                    }
                }
                for p in [x_t, x, g] {
                    nsl_tensor_free(p);
                }
            }
        }
    }

    /// NaNs from different products of the batch meet in the sum, which must
    /// keep the last one whatever the number of rows a thread takes.
    #[test]
    fn the_last_nan_of_the_batch_survives() {
        for (batch, d, o) in [(3, 2, 9), (9, 5, 3), (2, 1, 1)] {
            for dtype in [0, 1] {
                // `X_b^T @ G_b` with one row of inputs: `g[b]` times ones.
                let x_t = create_tensor_with_shape_rs_dtype(&[batch, d, 1], dtype);
                let g = create_tensor_with_shape_rs_dtype(&[batch, 1, o], dtype);
                let nan = |b: i64| {
                    let sign: f32 = if b % 2 == 1 { -1.0 } else { 1.0 };
                    match dtype {
                        1 => f32::from_bits(0x7fc0_0001 + b as u32).copysign(sign) as f64,
                        _ => f64::from_bits(0x7ff8_0000_0000_0001 + b as u64).copysign(sign.into()),
                    }
                };
                for i in 0..(batch * d) as usize {
                    NslTensor::from_ptr_ref(x_t).write_scalar_from_f64(i, 1.0);
                }
                let raw = NslTensor::from_ptr_ref(g);
                for i in 0..(batch * o) as usize {
                    let v = nan(i as i64 / o);
                    if dtype == 1 {
                        unsafe { *raw.data_f32().add(i) = v as f32 };
                    } else {
                        unsafe { *raw.data_f64().add(i) = v };
                    }
                }
                let got = summed_weight_grad(x_t, g, &[d, o]).expect("the batched form");
                let want = vec![nan(batch - 1).to_bits(); (d * o) as usize];
                assert!(tensor_bits(got).1 == want, "[{batch}, 1, {d}] x {o}, dtype {dtype}");
                for p in [x_t, g, got] {
                    nsl_tensor_free(p);
                }
            }
        }
    }

    /// The sums of `AddProducts` against the plain loop, on each instruction
    /// set, for every range of cells a thread may take.
    fn check_add_products<T: Element + Copy + Into<f64>>() {
        let mut seed = 5;
        for cells in [1, 2, 7, 8, 9, 16, 17, 33, 100] {
            for count in [1, 2, 8] {
                for special in [0, 2 * cells as u64, 2] {
                    seed += 1;
                    let products = values::<T>(count * cells, seed, special);
                    // Sums carried over from earlier products.
                    let before = values::<f64>(cells, seed + 1000, special);
                    for start in [0, 1, cells / 2, cells - 1] {
                        let len = (cells - start).div_ceil(if start % 2 == 1 { 2 } else { 1 });
                        let mut want = before[start..start + len].to_vec();
                        for j in 0..count {
                            for (i, sum) in want.iter_mut().enumerate() {
                                let v: f64 = products[j * cells + start + i].into();
                                if v.is_nan() {
                                    *sum = v;
                                } else if !sum.is_nan() {
                                    *sum += v;
                                }
                            }
                        }
                        for isa in Isa::supported() {
                            let mut sums = before[start..start + len].to_vec();
                            let kernel = AddProducts { sums: &mut sums, products: &products, cells, start };
                            // SAFETY: the CPU has every ISA of `supported`.
                            unsafe { run_on(isa, kernel) };
                            assert!(
                                bits(&sums) == bits(&want),
                                "{isa:?}: {count} x {cells} from {start}, specials every {special}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn products_are_added_as_the_plain_loop_adds_them_on_every_instruction_set() {
        check_add_products::<f32>();
        check_add_products::<f64>();
    }

    #[test]
    fn other_forms_are_left_to_the_general_rule() {
        let refused = |x_t: &[i64], g: &[i64], w: &[i64]| {
            let (x_t, g) = (filled(x_t, 1, 0), filled(g, 1, 0));
            let out = summed_weight_grad(x_t, g, w);
            nsl_tensor_free(x_t);
            nsl_tensor_free(g);
            out.is_none()
        };
        assert!(refused(&[1, 4, 5], &[1, 5, 3], &[4, 3]), "a batch of one");
        assert!(refused(&[4, 5], &[5, 3], &[4, 3]), "no batch");
        assert!(refused(&[2, 2, 4, 5], &[2, 2, 5, 3], &[4, 3]), "two batch dims");
        assert!(refused(&[2, 4, 5], &[2, 5, 3], &[2, 4, 3]), "a weight per batch entry");
        assert!(refused(&[2, 4, 5], &[3, 5, 3], &[4, 3]), "batches that differ");
        assert!(refused(&[2, 4, 5], &[2, 6, 3], &[4, 3]), "rows that differ");
    }
}
