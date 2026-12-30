//! Loops of backward rules that are compiled for the vector units
//! (`vmath::vectorised`).
//!
//! Every sum is taken in the order the plain loop takes it. Where two NaNs can
//! meet, the one that is kept is written out (`Float`'s operations keep the
//! left one): a vectorised add or multiply may keep either, and these keep the
//! one the plain loop did when it was compiled for release.

use crate::elementwise::Float;
use crate::par::{self, Shared};
use crate::tensor::Real;
use crate::vmath::{self, Vectorised};

/// The three gradients of `layernorm(x, w, b)`, over rows of `weight.len()`
/// elements:
///
/// ```text
/// z = (x - mean) * inv_std      d = g * w
/// d_x = (1/N) * inv_std * (N*d - sum(d) - z * sum(d*z))
/// d_w = sum over the rows of g * z
/// d_b = sum over the rows of g
/// ```
///
/// `grad`, `input` and `dx` hold the rows one after another, `mean` and
/// `inv_std` hold one value a row (the forward's), and `dw` and `db` start at
/// zero and hold a value for each element of a row.
///
/// Threads share `d_x` by rows, and `d_w` and `d_b` by columns, so that each of
/// their cells still adds its rows in order.
#[allow(clippy::too_many_arguments)]
pub(super) fn layernorm_grads<G, X, W>(
    grad: &[G],
    input: &[X],
    weight: &[W],
    mean: &[f64],
    inv_std: &[f64],
    dx: &mut [X],
    dw: &mut [W],
    db: &mut [W],
) where
    G: Real + Sync,
    X: Real + Send + Sync,
    W: Real + Send + Sync,
{
    let (n, rows) = (weight.len(), mean.len());
    if n == 0 {
        return;
    }
    assert!(grad.len() == rows * n && input.len() == rows * n && dx.len() == rows * n);
    assert!(inv_std.len() == rows && dw.len() == n && db.len() == n);
    let dx = Shared(dx.as_mut_ptr());
    // About 1 ns an element, here and below.
    par::split_often(rows, n, |some| {
        let cells = some.start * n..some.end * n;
        // SAFETY: inside `dx`, and no two ranges share a row.
        let dx = unsafe { std::slice::from_raw_parts_mut(dx.at(cells.start), cells.len()) };
        vmath::vectorised(LayerNormInputGrad {
            grad: &grad[cells.clone()],
            input: &input[cells],
            weight,
            mean: &mean[some.clone()],
            inv_std: &inv_std[some],
            dx,
        });
    });
    let (dw, db) = (Shared(dw.as_mut_ptr()), Shared(db.as_mut_ptr()));
    par::split_often(n, rows, |columns| {
        let (start, len) = (columns.start, columns.len());
        // SAFETY: inside `dw` and `db`, and no two ranges share a column.
        let (dw, db) = unsafe {
            (std::slice::from_raw_parts_mut(dw.at(start), len), std::slice::from_raw_parts_mut(db.at(start), len))
        };
        // Summed apart from the other threads' columns, which may share a cache
        // line with these: every row writes every sum.
        let (mut sum_w, mut sum_b) = (dw.to_vec(), db.to_vec());
        vmath::vectorised(LayerNormParamGrads { grad, input, mean, inv_std, n, start, dw: &mut sum_w, db: &mut sum_b });
        dw.copy_from_slice(&sum_w);
        db.copy_from_slice(&sum_b);
    });
}

/// `d_x` of some rows of [`layernorm_grads`].
pub(super) struct LayerNormInputGrad<'a, G, X, W> {
    pub(super) grad: &'a [G],
    pub(super) input: &'a [X],
    pub(super) weight: &'a [W],
    pub(super) mean: &'a [f64],
    pub(super) inv_std: &'a [f64],
    pub(super) dx: &'a mut [X],
}

impl<G: Real, X: Real, W: Real> Vectorised for LayerNormInputGrad<'_, G, X, W> {
    #[inline(always)]
    fn run(self) {
        let LayerNormInputGrad { grad, input, weight, mean, inv_std, dx } = self;
        let n = weight.len();
        if n == 0 {
            return;
        }
        let nf = n as f64;
        // `z` and `d` of the row at hand.
        let mut z = vec![0.0_f64; n];
        let mut d = vec![0.0_f64; n];
        let rows = grad.chunks_exact(n).zip(input.chunks_exact(n)).zip(dx.chunks_exact_mut(n));
        for (((grad, input), dx), (&mean, &inv_std)) in rows.zip(mean.iter().zip(inv_std)) {
            let (grad, input, dx) = (&grad[..n], &input[..n], &mut dx[..n]);
            let (z, d) = (&mut z[..n], &mut d[..n]);
            for j in 0..n {
                z[j] = (input[j].wide() - mean).times(inv_std);
                d[j] = grad[j].wide().times(weight[j].wide());
            }
            let (sum, sum_z) = row_sums(d, z);
            let scale = (1.0 / nf) * inv_std;
            for j in 0..n {
                dx[j] = X::narrow((nf * d[j] - sum - z[j].times(sum_z)).times(scale));
            }
        }
    }
}

/// `d_w` and `d_b` of [`layernorm_grads`] for the `dw.len()` columns from
/// `start`, of rows of `n` elements: adds every row to `dw` and `db`, one after
/// another.
pub(super) struct LayerNormParamGrads<'a, G, X, W> {
    pub(super) grad: &'a [G],
    pub(super) input: &'a [X],
    pub(super) mean: &'a [f64],
    pub(super) inv_std: &'a [f64],
    pub(super) n: usize,
    pub(super) start: usize,
    pub(super) dw: &'a mut [W],
    pub(super) db: &'a mut [W],
}

impl<G: Real, X: Real, W: Real> Vectorised for LayerNormParamGrads<'_, G, X, W> {
    #[inline(always)]
    fn run(self) {
        let LayerNormParamGrads { grad, input, mean, inv_std, n, start, dw, db } = self;
        let len = dw.len();
        if len == 0 {
            return;
        }
        let db = &mut db[..len];
        let rows = grad.chunks_exact(n).zip(input.chunks_exact(n));
        for ((grad, input), (&mean, &inv_std)) in rows.zip(mean.iter().zip(inv_std)) {
            let (grad, input) = (&grad[start..start + len], &input[start..start + len]);
            for j in 0..len {
                let g = grad[j].wide();
                let z = (input[j].wide() - mean).times(inv_std);
                // The new term's NaN is kept in `dw`, the sum's in `db`.
                dw[j] = W::narrow(g.times(z).plus(dw[j].wide()));
                db[j] = W::narrow(db[j].wide().plus(g));
            }
        }
    }
}

/// `sum(d)` and `sum(d * z)`, each from zero and in order.
#[inline(always)]
fn row_sums(d: &[f64], z: &[f64]) -> (f64, f64) {
    let (mut sum, mut sum_z) = (0.0_f64, 0.0_f64);
    for (&d, &z) in d.iter().zip(z) {
        sum += d;
        sum_z += d * z;
    }
    // A sum that is not NaN met none. One that is stays NaN whichever is kept,
    // so it is taken again, keeping the first: that costs the loop above a
    // comparison in each step of its two chains of additions.
    if sum.is_nan() || sum_z.is_nan() {
        return d.iter().zip(z).fold((0.0, 0.0), |(sum, sum_z), (&d, &z)| (sum.plus(d), sum_z.plus(d.times(z))));
    }
    (sum, sum_z)
}

/// Adds the rows of `rows`, each of `sums.len()` elements, to `sums`, one row
/// after another. Where an element and its sum are both NaN, the element's is
/// kept. Threads share the columns.
pub(super) fn add_rows<T: Float + Send + Sync>(rows: &[T], sums: &mut [T]) {
    let width = sums.len();
    if width == 0 {
        return;
    }
    let count = rows.len() / width;
    let sums = Shared(sums.as_mut_ptr());
    // About a quarter of a nanosecond an element.
    par::split_often(width, count.div_ceil(4), |columns| {
        // SAFETY: inside `sums`, and no two ranges share a column.
        let sums = unsafe { std::slice::from_raw_parts_mut(sums.at(columns.start), columns.len()) };
        // As in `layernorm_grads`, away from the other threads' cache lines.
        let mut own = sums.to_vec();
        vmath::vectorised(AddRows { rows, width, start: columns.start, sums: &mut own });
        sums.copy_from_slice(&own);
    });
}

/// [`add_rows`] for the `sums.len()` columns from `start`, of rows of `width`
/// elements.
pub(super) struct AddRows<'a, T> {
    pub(super) rows: &'a [T],
    pub(super) width: usize,
    pub(super) start: usize,
    pub(super) sums: &'a mut [T],
}

impl<T: Float> Vectorised for AddRows<'_, T> {
    #[inline(always)]
    fn run(self) {
        let AddRows { rows, width, start, sums } = self;
        if sums.is_empty() {
            return;
        }
        for row in rows.chunks_exact(width) {
            for (sum, &v) in sums.iter_mut().zip(&row[start..]) {
                *sum = v.plus(*sum);
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::vmath::{run_on, Isa};

    /// An f32 or f64 for the tests: random bit patterns of its own width.
    pub(crate) trait Element: Real + Float + Default {
        fn value(seed: u64, special_every: u64) -> Self;
        fn bits(self) -> u64;
    }

    fn scramble(seed: u64) -> u64 {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x2545_f491_4f6c_dd1d;
        x ^= x >> 29;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^ (x >> 32)
    }

    /// A finite value of mixed magnitude, or one time in `special_every` (never
    /// for 0) a NaN of some sign and payload, an infinity, a signed zero, a
    /// denormal or a huge value.
    macro_rules! element {
        ($t:ty, $bits:ty, $quiet:expr) => {
            impl Element for $t {
                fn value(seed: u64, special_every: u64) -> Self {
                    let r = scramble(seed);
                    let payload = 1 + (r >> 40) as $bits % 5;
                    let value = if special_every != 0 && (r >> 8) % special_every == 0 {
                        match (r >> 20) % 7 {
                            0 => <$t>::from_bits($quiet + payload),
                            1 => <$t>::INFINITY,
                            2 => 0.0,
                            3 => <$t>::from_bits(payload),
                            4 => <$t>::MIN_POSITIVE,
                            5 => <$t>::MAX,
                            _ => 1.0,
                        }
                    } else {
                        let scale = [1.0, 1e-3, 1e3, 1.0 / 3.0][(r >> 50) as usize % 4];
                        ((r >> 11) % 100_000) as $t / 12_345.0 * scale
                    };
                    // Negation flips the sign of a NaN too; a product need not.
                    if r & 1 == 0 { value } else { -value }
                }

                fn bits(self) -> u64 {
                    u64::from(self.to_bits())
                }
            }
        };
    }
    element!(f32, u32, 0x7fc0_0000);
    element!(f64, u64, 0x7ff8_0000_0000_0000);

    pub(crate) fn values<T: Element>(len: usize, seed: u64, special_every: u64) -> Vec<T> {
        (0..len as u64).map(|i| T::value(seed.wrapping_mul(1_000_003) + i, special_every)).collect()
    }

    pub(crate) fn bits<T: Element>(x: &[T]) -> Vec<u64> {
        x.iter().map(|&v| v.bits()).collect()
    }

    /// `a`, but `b` where only `b` is NaN. What `a + b` and `a * b` are when
    /// the left operand's NaN is kept.
    fn keep_left(a: f64, b: f64, both: impl Fn(f64, f64) -> f64) -> f64 {
        if a.is_nan() { a } else { both(a, b) }
    }

    /// The gradients by the plain loop, one element at a time: `(dx, dw, db)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn layernorm_one_at_a_time<G: Element, X: Element, W: Element>(
        grad: &[G],
        input: &[X],
        weight: &[W],
        mean: &[f64],
        inv_std: &[f64],
    ) -> (Vec<X>, Vec<W>, Vec<W>) {
        let add = |a: f64, b: f64| keep_left(a, b, |a, b| a + b);
        let mul = |a: f64, b: f64| keep_left(a, b, |a, b| a * b);
        let n = weight.len();
        let nf = n as f64;
        let mut dx = vec![X::default(); grad.len()];
        let (mut dw, mut db) = (vec![W::default(); n], vec![W::default(); n]);
        for row in 0..mean.len() {
            let z = |j: usize| mul(input[row * n + j].wide() - mean[row], inv_std[row]);
            let d = |j: usize| mul(grad[row * n + j].wide(), weight[j].wide());
            let (mut sum, mut sum_z) = (0.0, 0.0);
            for j in 0..n {
                sum = add(sum, d(j));
                sum_z = add(sum_z, mul(d(j), z(j)));
                let g = grad[row * n + j].wide();
                dw[j] = W::narrow(add(mul(g, z(j)), dw[j].wide()));
                db[j] = W::narrow(add(db[j].wide(), g));
            }
            for j in 0..n {
                let inner = nf * d(j) - sum - mul(z(j), sum_z);
                dx[row * n + j] = X::narrow(mul(inner, (1.0 / nf) * inv_std[row]));
            }
        }
        (dx, dw, db)
    }

    /// Both kernels of `layernorm_backward` compiled for `isa`, the columns cut
    /// at `cut`: `(dx, dw, db)`.
    #[allow(clippy::type_complexity)]
    fn layernorm_on<G: Element, X: Element, W: Element>(
        isa: Isa,
        grad: &[G],
        input: &[X],
        weight: &[W],
        mean: &[f64],
        inv_std: &[f64],
        cut: usize,
    ) -> (Vec<X>, Vec<W>, Vec<W>) {
        let n = weight.len();
        let mut dx = vec![X::default(); grad.len()];
        let (mut dw, mut db) = (vec![W::default(); n], vec![W::default(); n]);
        // SAFETY: the CPU has every ISA of `supported`.
        unsafe { run_on(isa, LayerNormInputGrad { grad, input, weight, mean, inv_std, dx: &mut dx }) };
        for (start, end) in [(0, cut), (cut, n)] {
            let (dw, db) = (&mut dw[start..end], &mut db[start..end]);
            // SAFETY: as above.
            unsafe { run_on(isa, LayerNormParamGrads { grad, input, mean, inv_std, n, start, dw, db }) };
        }
        (dx, dw, db)
    }

    fn check_layernorm<G: Element, X: Element, W: Element>() {
        let lengths = [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 64, 65, 130];
        let mut seed = 0;
        for n in lengths {
            for rows in [1, 2, 5] {
                // No specials, a few (a row may have none), and mostly.
                for special in [0, 3 * n as u64, 2] {
                    seed += 1;
                    let grad = values::<G>(rows * n, seed, special);
                    let input = values::<X>(rows * n, seed + 1000, special);
                    let weight = values::<W>(n, seed + 2000, special);
                    let mean = values::<f64>(rows, seed + 3000, if special == 2 { 2 } else { 0 });
                    let inv_std = values::<f64>(rows, seed + 4000, if special == 2 { 2 } else { 0 });
                    let want = layernorm_one_at_a_time(&grad, &input, &weight, &mean, &inv_std);
                    let want = (bits(&want.0), bits(&want.1), bits(&want.2));
                    // The columns in two parts, as two threads take them.
                    for isa in Isa::supported() {
                        let (dx, dw, db) = layernorm_on(isa, &grad, &input, &weight, &mean, &inv_std, n / 3);
                        let got = (bits(&dx), bits(&dw), bits(&db));
                        assert!(got == want, "{isa:?}: {rows} rows of {n}, specials every {special}");
                    }
                }
            }
        }
    }

    #[test]
    fn layernorm_backward_has_the_bits_of_the_plain_loop_on_every_instruction_set() {
        check_layernorm::<f32, f32, f32>();
        check_layernorm::<f64, f64, f64>();
        check_layernorm::<f32, f32, f64>();
        check_layernorm::<f32, f64, f32>();
        check_layernorm::<f64, f32, f32>();
        check_layernorm::<f32, f64, f64>();
        check_layernorm::<f64, f32, f64>();
        check_layernorm::<f64, f64, f32>();
    }

    /// The NaN that is kept where two meet, spelled out for one element.
    #[test]
    fn layernorm_backward_keeps_these_nans() {
        let nan = |payload: u64| f64::from_bits(0x7ff8_0000_0000_0000 + payload);
        for isa in Isa::supported() {
            // Two rows of one element: the gradients differ in payload, so
            // `dw` and `db` see two NaNs meet.
            let (grad, input) = ([nan(1), nan(2)], [1.0_f64, 1.0]);
            let (dx, dw, db) = layernorm_on(isa, &grad, &input, &[1.0_f64], &[0.0, 0.0], &[1.0, 1.0], 0);
            assert_eq!(bits(&dx), bits(&[nan(1), nan(2)]), "{isa:?}");
            assert_eq!((dw[0].to_bits(), db[0].to_bits()), (nan(2).to_bits(), nan(1).to_bits()), "{isa:?}");
        }
    }

    /// The column sums by the plain loop, keeping the element's NaN.
    pub(crate) fn column_sums_one_at_a_time<T: Element>(rows: &[T], cols: usize) -> Vec<T> {
        let mut sums = vec![T::default(); cols];
        for row in rows.chunks_exact(cols) {
            for (sum, &v) in sums.iter_mut().zip(row) {
                if v.wide().is_nan() {
                    *sum = v;
                } else if !sum.wide().is_nan() {
                    *sum = sum.plus(v);
                }
            }
        }
        sums
    }

    fn check_column_sums<T: Element>() {
        let mut seed = 77;
        for cols in [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 64, 65, 130] {
            for rows in [0, 1, 2, 5, 40] {
                for special in [0, 2 * cols as u64, 2] {
                    seed += 1;
                    let g = values::<T>(rows * cols, seed, special);
                    let want = bits(&column_sums_one_at_a_time(&g, cols));
                    // The columns in two parts, as two threads take them.
                    for isa in Isa::supported() {
                        let mut sums = vec![T::default(); cols];
                        let (left, right) = sums.split_at_mut(cols / 3);
                        for (start, sums) in [(0, left), (cols / 3, right)] {
                            // SAFETY: the CPU has every ISA of `supported`.
                            unsafe { run_on(isa, AddRows { rows: &g, width: cols, start, sums }) };
                        }
                        assert!(bits(&sums) == want, "{isa:?}: {rows} rows of {cols}, specials every {special}");
                    }
                }
            }
        }
    }

    #[test]
    fn column_sums_have_the_bits_of_the_plain_loop_on_every_instruction_set() {
        check_column_sums::<f32>();
        check_column_sums::<f64>();
    }
}
