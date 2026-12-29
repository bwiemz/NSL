//! Matrix multiply on the host.
//!
//! `matrixmultiply` computes most products: it packs both operands into
//! cache-sized panels and picks a kernel for the CPU at run time (AVX-512,
//! AVX2 with FMA, AVX, NEON or portable). Its kernels fill a tile of up to 16
//! rows, so for a product of only a few rows (one token through an output
//! layer) they would mostly compute rows that do not exist. The `thin` loops
//! here do those.
//!
//! Both round alike: an element of C is the sum, over blocks of 256 values of
//! `k`, of that block's products added in the order of `k`, each fused into its
//! addition where the CPU can, and both give a sum that underflowed to zero the
//! same sign. The blocks depend on `k` alone. So a result is
//! the same for every number of threads, for a product on its own or in a
//! batch, and for operands stored contiguously or as strided views. It is not
//! promised across CPUs: one without fused multiply-add rounds twice.

use std::ops::Range;
use std::sync::OnceLock;

use crate::par::Shared;

/// Values of `k` whose products are summed before the sum is added to C. It is
/// `matrixmultiply`'s block size for both f32 and f64, which `thin` must match.
const BLOCK_K: usize = 256;

/// Threads are given whole tiles of this many rows or columns of C: the
/// largest of `matrixmultiply`'s kernel sizes.
const TILE: usize = 16;

/// Rough speed of one thread, to decide how many a product is worth.
const MACS_PER_NS: usize = 32;

/// A matrix where it lies: element `(i, j)` is at `data + i * rs + j * cs`, so
/// a transposed, stepped or expanded view is read without copying it.
#[derive(Clone, Copy)]
pub(crate) struct Operand<T> {
    pub(crate) data: *const T,
    pub(crate) rs: isize,
    pub(crate) cs: isize,
}

// SAFETY: an operand is only ever read.
unsafe impl<T: Sync> Sync for Operand<T> {}

impl<T: Copy> Operand<T> {
    /// # Safety
    /// `(i, j)` must be an element of the matrix.
    #[inline(always)]
    unsafe fn get(&self, i: usize, j: usize) -> T {
        unsafe { *self.data.offset(i as isize * self.rs + j as isize * self.cs) }
    }
}

/// One batch dimension of a product: its extent, and how many elements of A
/// and of B one step along it skips (0 where that operand broadcasts).
#[derive(Clone, Copy)]
pub(crate) struct BatchDim {
    pub(crate) extent: usize,
    pub(crate) a_step: isize,
    pub(crate) b_step: isize,
}

/// f32 or f64.
pub(crate) trait Element:
    Copy + Send + Sync + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self>
{
    const ZERO: Self;

    fn fused(a: Self, b: Self, c: Self) -> Self;

    /// Most rows for which `thin` beats the packing kernel when B's rows are
    /// contiguous: about half the rows of that kernel's tile.
    fn thin_rows() -> usize;

    /// `C = A @ B` by `matrixmultiply`, C having `rsc` elements a row.
    ///
    /// # Safety
    /// As for `product`.
    unsafe fn packed(m: usize, k: usize, n: usize, a: Operand<Self>, b: Operand<Self>, c: *mut Self, rsc: usize);

    /// Whether `packed` leaves a sum that underflowed to -0.0 negative. Its
    /// AVX-512 and NEON kernels do. Its AVX ones add C's first block to zero,
    /// which makes it +0.0, and `thin` has to do the same.
    fn packed_keeps_negative_zero() -> bool;
}

macro_rules! element {
    ($t:ty, $gemm:ident, $thin_rows:expr) => {
        impl Element for $t {
            const ZERO: Self = 0.0;

            #[inline(always)]
            fn fused(a: Self, b: Self, c: Self) -> Self {
                a.mul_add(b, c)
            }

            fn thin_rows() -> usize {
                $thin_rows
            }

            unsafe fn packed(m: usize, k: usize, n: usize, a: Operand<Self>, b: Operand<Self>, c: *mut Self, rsc: usize) {
                // With beta = 0, C is written without being read.
                unsafe {
                    matrixmultiply::$gemm(
                        m, k, n, 1.0, a.data, a.rs, a.cs, b.data, b.rs, b.cs, 0.0, c, rsc as isize, 1,
                    )
                }
            }

            /// Asks the kernel, so that this follows whichever one it picks.
            fn packed_keeps_negative_zero() -> bool {
                static KEEPS: OnceLock<bool> = OnceLock::new();
                *KEEPS.get_or_init(|| {
                    const SIDE: usize = 16;
                    let (a, b) = ([-<$t>::MIN_POSITIVE; SIDE], [<$t>::MIN_POSITIVE; SIDE]);
                    let mut c = [0.0 as $t; SIDE * SIDE];
                    // One value of `k`: every product underflows below zero.
                    let a = Operand { data: a.as_ptr(), rs: 1, cs: 0 };
                    let b = Operand { data: b.as_ptr(), rs: 0, cs: 1 };
                    // SAFETY: `a` and `b` hold the `SIDE` elements their
                    // strides reach, and `c` the whole `SIDE` by `SIDE`.
                    unsafe { Self::packed(SIDE, 1, SIDE, a, b, c.as_mut_ptr(), SIDE) };
                    c[0].is_sign_negative()
                })
            }
        }
    };
}

/// The f32 kernel's tile has 16 rows with AVX-512 and 8 otherwise; the f64
/// one's has 8.
fn f32_thin_rows() -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx512f") {
        return 8;
    }
    4
}

element!(f32, sgemm, f32_thin_rows());
element!(f64, dgemm, 4);

/// Writes `A[x] @ B[x]` to the `x`-th row-major `[m, n]` matrix of C, for every
/// `x` of the batch, on several threads when that is worth it. `a` and `b` are
/// the first matrix of each operand, and `dims` (outermost first) says where
/// the others are.
///
/// # Safety
/// C holds that many elements, which need not be initialised and which nothing
/// else touches. Every element of every matrix of A and B that the strides and
/// `dims` describe is readable, unless `m`, `k` or `n` is 0.
pub(crate) unsafe fn matmul<T: Element>(
    a: Operand<T>,
    b: Operand<T>,
    c: *mut T,
    dims: &[BatchDim],
    m: usize,
    k: usize,
    n: usize,
) {
    let batch: usize = dims.iter().map(|d| d.extent).product();
    if batch * m * n == 0 {
        return;
    }
    if k == 0 {
        // An empty sum.
        // SAFETY: C holds that many elements, and all-zero bytes are 0.0.
        unsafe { std::ptr::write_bytes(c, 0, batch * m * n) };
        return;
    }
    let plan = Plan::new(a, b, c, dims, batch, m, k, n);
    // SAFETY: the caller's promise, and `split` hands out each item once.
    crate::par::split(plan.items(), plan.ns_per_item(), |items| unsafe { plan.run(items) });
}

/// `matmul` of one product whose C is part of a wider matrix: row `i` of C
/// starts `i * rsc` elements after `c`.
///
/// # Safety
/// As for `matmul`, C being those `m` rows of `n` elements, and `rsc >= n`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_into<T: Element>(
    a: Operand<T>,
    b: Operand<T>,
    c: *mut T,
    rsc: usize,
    m: usize,
    k: usize,
    n: usize,
) {
    if m * n == 0 {
        return;
    }
    if k == 0 {
        // An empty sum.
        for i in 0..m {
            // SAFETY: row `i` of C, and all-zero bytes are 0.0.
            unsafe { std::ptr::write_bytes(c.add(i * rsc), 0, n) };
        }
        return;
    }
    let mut plan = Plan::new(a, b, c, &[], 1, m, k, n);
    plan.rsc = rsc;
    // SAFETY: the caller's promise, and `split` hands out each item once.
    crate::par::split(plan.items(), plan.ns_per_item(), |items| unsafe { plan.run(items) });
}

/// One matmul, cut into items that any thread may compute: a tile of rows (or
/// of columns) of one product.
struct Plan<'a, T> {
    a: Operand<T>,
    b: Operand<T>,
    c: Shared<T>,
    dims: &'a [BatchDim],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    /// Elements from one row of C to the next: `n`, except for `matmul_into`.
    rsc: usize,
    /// Whether the `thin` loops compute it, rather than the packing kernel.
    thin: bool,
}

impl<'a, T: Element> Plan<'a, T> {
    /// None of `batch`, `m`, `k` and `n` may be 0.
    #[allow(clippy::too_many_arguments)]
    fn new(
        mut a: Operand<T>,
        b: Operand<T>,
        c: *mut T,
        mut dims: &'a [BatchDim],
        mut batch: usize,
        mut m: usize,
        k: usize,
        n: usize,
    ) -> Self {
        // `[batch.., m, k] @ [k, n]` is `[batch * m, k] @ [k, n]` when every
        // matrix uses the same B and A's rows are evenly spaced across the
        // batch. That packs B once and shares out the rows evenly.
        if dims.iter().all(|d| d.extent == 1 || d.b_step == 0) {
            let inner_first = std::iter::once((m, a.rs)).chain(dims.iter().rev().map(|d| (d.extent, d.a_step)));
            if let Some(rs) = one_stride(inner_first) {
                (a.rs, m, batch, dims) = (rs, m * batch, 1, &[]);
            }
        }
        // For a view whose rows are not contiguous (a transposed weight), the
        // thin loops win only for one or two rows.
        let thin = m <= if b.cs == 1 { T::thin_rows() } else { 2 };
        Plan { a, b, c: Shared(c), dims, batch, m, k, n, rsc: n, thin }
    }

    /// Threads take tiles along the longer side of C. So a tile is never cut in
    /// two, and no thread splits a sum over `k`.
    fn by_rows(&self) -> bool {
        self.m >= self.n
    }

    fn tiles(&self) -> usize {
        self.m.max(self.n).div_ceil(TILE)
    }

    fn items(&self) -> usize {
        self.batch * self.tiles()
    }

    fn ns_per_item(&self) -> usize {
        let elements = TILE.min(self.m.max(self.n)) * self.m.min(self.n);
        elements.saturating_mul(self.k) / MACS_PER_NS
    }

    /// Computes a run of items; the tiles of one product go to the kernel in
    /// one call.
    ///
    /// # Safety
    /// As for `matmul`, and no other thread computes any of these items.
    unsafe fn run(&self, items: Range<usize>) {
        let tiles = self.tiles();
        let long = self.m.max(self.n);
        let mut item = items.start;
        while item < items.end {
            let (x, first) = (item / tiles, item % tiles);
            let count = (tiles - first).min(items.end - item);
            item += count;
            let (from, to) = (first * TILE, long.min((first + count) * TILE));

            let (mut in_a, mut in_b, mut rest) = (0, 0, x);
            for d in self.dims.iter().rev() {
                let at = (rest % d.extent) as isize;
                in_a += at * d.a_step;
                in_b += at * d.b_step;
                rest /= d.extent;
            }
            let (mut rows, mut cols, mut in_c) = (self.m, self.n, x * self.m * self.rsc);
            if self.by_rows() {
                rows = to - from;
                in_a += from as isize * self.a.rs;
                in_c += from * self.rsc;
            } else {
                cols = to - from;
                in_b += from as isize * self.b.cs;
                in_c += from;
            }
            // SAFETY: the offsets and extents stay inside the matrices the
            // caller described, and no other thread has this part of C.
            unsafe {
                let a = Operand { data: self.a.data.offset(in_a), ..self.a };
                let b = Operand { data: self.b.data.offset(in_b), ..self.b };
                if self.thin {
                    thin(rows, self.k, cols, a, b, self.c.at(in_c), self.rsc);
                } else {
                    T::packed(rows, self.k, cols, a, b, self.c.at(in_c), self.rsc);
                }
            }
        }
    }
}

/// The one stride that steps through all of `(extent, stride)`, innermost
/// first, if they are evenly spaced.
fn one_stride(dims: impl Iterator<Item = (usize, isize)>) -> Option<isize> {
    let (mut count, mut step) = (1usize, 0isize);
    for (extent, stride) in dims.filter(|&(extent, _)| extent != 1) {
        if count == 1 {
            step = stride;
        } else if stride != step * count as isize {
            return None;
        }
        count *= extent;
    }
    Some(step)
}

/// `C = A @ B` for a few rows of A, C having `rsc` elements a row.
///
/// # Safety
/// `k > 0`; every element of A `[m, k]` and B `[k, n]` is readable; the `m` rows
/// of `n` elements of C are writable and nothing else touches them.
unsafe fn thin<T: Element>(m: usize, k: usize, n: usize, a: Operand<T>, b: Operand<T>, c: *mut T, rsc: usize) {
    // SAFETY: the caller's promise.
    unsafe { thin_sums(m, k, n, a, b, c, rsc) };
    if !T::packed_keeps_negative_zero() {
        for i in 0..m {
            // SAFETY: row `i` of C, written above.
            let row = unsafe { std::slice::from_raw_parts_mut(c.add(i * rsc), n) };
            for sum in row {
                // -0.0 becomes +0.0; every other value stays.
                *sum = *sum + T::ZERO;
            }
        }
    }
}

/// `thin`, on the widest instructions that round as the packing kernel does.
///
/// # Safety
/// As for `thin`.
unsafe fn thin_sums<T: Element>(m: usize, k: usize, n: usize, a: Operand<T>, b: Operand<T>, c: *mut T, rsc: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn with_fma<T: Element>(m: usize, k: usize, n: usize, a: Operand<T>, b: Operand<T>, c: *mut T, rsc: usize) {
            unsafe { thin_loops::<T, true>(m, k, n, a, b, c, rsc) }
        }
        // `matrixmultiply` fuses on the same CPUs.
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: the CPU has both features.
            return unsafe { with_fma(m, k, n, a, b, c, rsc) };
        }
    }
    // Its NEON kernel fuses too, and NEON is part of the aarch64 baseline.
    const BASELINE_FUSES: bool = cfg!(target_arch = "aarch64");
    unsafe { thin_loops::<T, BASELINE_FUSES>(m, k, n, a, b, c, rsc) }
}

#[inline(always)]
fn mul_add<T: Element, const FUSED: bool>(a: T, b: T, c: T) -> T {
    if FUSED { T::fused(a, b, c) } else { a * b + c }
}

/// # Safety
/// As for `thin`.
#[inline(always)]
unsafe fn thin_loops<T: Element, const FUSED: bool>(
    m: usize,
    k: usize,
    n: usize,
    a: Operand<T>,
    b: Operand<T>,
    c: *mut T,
    rsc: usize,
) {
    // Columns of C worked on together when each element is its own chain
    // down a column of B.
    const LANES: usize = 8;
    if b.cs == 1 && n > 1 {
        // SAFETY: the caller's promise, and B's rows are contiguous.
        unsafe { rows_of_b::<T, FUSED>(m, k, n, a, b, c, rsc) }
    } else {
        // B is a view such as a transposed weight, whose columns are what lies
        // together; or B is a single column, where loops along its rows would
        // be set up again for every few values of `k`.
        let full = n - n % LANES;
        // SAFETY: the column groups lie inside B and C.
        unsafe {
            for j in (0..full).step_by(LANES) {
                columns_of_b::<T, LANES, FUSED>(m, k, j, a, b, c, rsc);
            }
            for j in full..n {
                columns_of_b::<T, 1, FUSED>(m, k, j, a, b, c, rsc);
            }
        }
    }
}

/// Adds scaled rows of B to rows of C, four rows of B to a pass.
///
/// # Safety
/// As for `thin`, and `b.cs == 1`.
#[inline(always)]
unsafe fn rows_of_b<T: Element, const FUSED: bool>(
    m: usize,
    k: usize,
    n: usize,
    a: Operand<T>,
    b: Operand<T>,
    c: *mut T,
    rsc: usize,
) {
    // Columns of C worked on together, and rows of B per pass over them: that
    // much of B stays in the L2 cache from one row of A to the next.
    const COLS: usize = 512;
    const ROWS: usize = 64;
    // The first block of `k` is summed in C itself, the later ones here.
    let mut partial = if k > BLOCK_K { vec![T::ZERO; m * COLS.min(n)] } else { Vec::new() };
    for j0 in (0..n).step_by(COLS) {
        let width = COLS.min(n - j0);
        for k0 in (0..k).step_by(BLOCK_K) {
            let k1 = k.min(k0 + BLOCK_K);
            // SAFETY: `j0 < n <= rsc`, and `partial` has `m * width` elements
            // or more whenever there is a second block.
            let (sums, stride) = unsafe {
                if k0 == 0 { (c.add(j0), rsc) } else { (partial.as_mut_ptr(), width) }
            };
            for i in 0..m {
                // SAFETY: row `i` of `sums` has `width` elements, and all-zero
                // bytes are 0.0.
                unsafe { std::ptr::write_bytes(sums.add(i * stride), 0, width) };
            }
            for first in (k0..k1).step_by(ROWS) {
                let last = k1.min(first + ROWS);
                for i in 0..m {
                    // SAFETY: that row of `sums`, initialised above, and the
                    // rows `p < k` of B, which are contiguous.
                    let (out, row) = unsafe {
                        (
                            std::slice::from_raw_parts_mut(sums.add(i * stride), width),
                            |p: usize| {
                                let start = b.data.offset(p as isize * b.rs).add(j0);
                                (a.get(i, p), std::slice::from_raw_parts(start, width))
                            },
                        )
                    };
                    let mut p = first;
                    while p + 4 <= last {
                        let ((a0, b0), (a1, b1), (a2, b2), (a3, b3)) =
                            (row(p), row(p + 1), row(p + 2), row(p + 3));
                        for j in 0..width {
                            let sum = mul_add::<T, FUSED>(a0, b0[j], out[j]);
                            let sum = mul_add::<T, FUSED>(a1, b1[j], sum);
                            let sum = mul_add::<T, FUSED>(a2, b2[j], sum);
                            out[j] = mul_add::<T, FUSED>(a3, b3[j], sum);
                        }
                        p += 4;
                    }
                    while p < last {
                        let (a0, b0) = row(p);
                        for j in 0..width {
                            out[j] = mul_add::<T, FUSED>(a0, b0[j], out[j]);
                        }
                        p += 1;
                    }
                }
            }
            if k0 > 0 {
                for i in 0..m {
                    for j in 0..width {
                        // SAFETY: an element of C the first block wrote.
                        unsafe {
                            let at = c.add(i * rsc + j0 + j);
                            *at = *at + partial[i * width + j];
                        }
                    }
                }
            }
        }
    }
}

/// `C[.., j0..j0 + W] = A @ B[.., j0..j0 + W]`.
///
/// # Safety
/// As for `thin`, and `j0 + W <= n`.
#[inline(always)]
unsafe fn columns_of_b<T: Element, const W: usize, const FUSED: bool>(
    m: usize,
    k: usize,
    j0: usize,
    a: Operand<T>,
    b: Operand<T>,
    c: *mut T,
    rsc: usize,
) {
    for i in 0..m {
        let mut sums = [T::ZERO; W];
        for k0 in (0..k).step_by(BLOCK_K) {
            let mut block = [T::ZERO; W];
            for p in k0..k.min(k0 + BLOCK_K) {
                // SAFETY: `i < m`, `p < k` and `j0 + t < n`.
                unsafe {
                    let x = a.get(i, p);
                    for (t, sum) in block.iter_mut().enumerate() {
                        *sum = mul_add::<T, FUSED>(x, b.get(p, j0 + t), *sum);
                    }
                }
            }
            for (sum, part) in sums.iter_mut().zip(block) {
                *sum = if k0 == 0 { part } else { *sum + part };
            }
        }
        for (t, sum) in sums.into_iter().enumerate() {
            // SAFETY: an element of row `i` of C.
            unsafe { *c.add(i * rsc + j0 + t) = sum };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fixed pseudo-random values in [-1, 1).
    fn values<T: Element>(len: usize, seed: u64, of: fn(f64) -> T) -> Vec<T> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                of((x >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
            })
            .collect()
    }

    fn row_major<T>(data: &[T], cols: usize) -> Operand<T> {
        Operand { data: data.as_ptr(), rs: cols as isize, cs: 1 }
    }

    /// One `[m, k] @ [k, n]`, C starting as garbage: the kernel must not read it.
    fn product<T: Element>(a: Operand<T>, b: Operand<T>, m: usize, k: usize, n: usize, garbage: T) -> Vec<T> {
        let mut c = vec![garbage; m * n];
        // SAFETY: the operands were built to hold these shapes.
        unsafe { matmul(a, b, c.as_mut_ptr(), &[], m, k, n) };
        c
    }

    /// Shapes on both sides of every size the kernels switch or block at: the
    /// thin limits, tiles of 8 and 16, `k` of 64 and 256, 64 rows of `mc`, 512
    /// and 1024 columns.
    const SHAPES: &[(usize, usize, usize)] = &[
        (1, 1, 1),
        (1, 7, 1),
        (2, 3, 2),
        (3, 5, 17),
        (4, 4, 4),
        (5, 66, 9),
        (8, 257, 15),
        (9, 256, 16),
        (16, 255, 17),
        (17, 33, 5),
        (31, 513, 33),
        (65, 70, 1),
        (1, 600, 40),
        (2, 300, 1030),
        (7, 70, 520),
        (40, 530, 3),
        (70, 260, 1040),
        (300, 40, 7),
    ];

    macro_rules! both_types {
        ($check:ident) => {
            $check::<f32>(|v| v as f32, |v| v as f64, f32::EPSILON as f64);
            $check::<f64>(|v| v, |v| v, f64::EPSILON);
        };
    }

    fn close_to_the_reference<T: Element>(of: fn(f64) -> T, to: fn(T) -> f64, epsilon: f64) {
        for &(m, k, n) in SHAPES {
            let (a, b) = (values(m * k, 1, of), values(k * n, 2, of));
            let got = product(row_major(&a, k), row_major(&b, n), m, k, n, of(f64::NAN));
            for i in 0..m {
                for j in 0..n {
                    let (mut want, mut size) = (0.0, 0.0);
                    for p in 0..k {
                        let term = to(a[i * k + p]) * to(b[p * n + j]);
                        want += term;
                        size += term.abs();
                    }
                    // The bound of a sum of `k` products in this precision.
                    let slack = (k as f64 + 1.0) * epsilon * size;
                    let g = to(got[i * n + j]);
                    assert!((g - want).abs() <= slack, "{m}x{k}x{n} at {i},{j}: {g} vs {want}");
                }
            }
        }
    }

    #[test]
    fn products_are_close_to_an_f64_reference() {
        both_types!(close_to_the_reference);
    }

    fn same_bits<T: Element>(got: &[T], want: &[T], to: fn(T) -> f64, what: std::fmt::Arguments) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (at, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert_eq!(to(g).to_bits(), to(w).to_bits(), "{what} at {at}: {} vs {}", to(g), to(w));
        }
    }

    /// Each row, and each column, of a product computed on its own goes to the
    /// thin loops; the whole goes to the packing kernel when it is large
    /// enough. Their bits must agree, as must a transposed or stepped view of
    /// an operand and the contiguous one.
    fn every_path_has_the_same_bits<T: Element>(of: fn(f64) -> T, to: fn(T) -> f64, _: f64) {
        for &(m, k, n) in SHAPES {
            let (a, b) = (values(m * k, 3, of), values(k * n, 4, of));
            let (ra, rb) = (row_major(&a, k), row_major(&b, n));
            let want = product(ra, rb, m, k, n, of(0.0));

            for i in [0, m / 2, m - 1] {
                let row = Operand { data: a[i * k..].as_ptr(), ..ra };
                let got = product(row, rb, 1, k, n, of(1.0));
                same_bits(&got, &want[i * n..(i + 1) * n], to, format_args!("row {i} of {m}x{k}x{n}"));
            }
            for j in [0, n / 2, n - 1] {
                let column = Operand { data: b[j..].as_ptr(), ..rb };
                let got = product(ra, column, m, k, 1, of(1.0));
                let expected: Vec<T> = (0..m).map(|i| want[i * n + j]).collect();
                same_bits(&got, &expected, to, format_args!("column {j} of {m}x{k}x{n}"));
            }

            // B and A stored column by column, as a transposed view reads them.
            let bt: Vec<T> = (0..n * k).map(|x| b[(x % k) * n + x / k]).collect();
            let tb = Operand { data: bt.as_ptr(), rs: 1, cs: k as isize };
            same_bits(&product(ra, tb, m, k, n, of(1.0)), &want, to, format_args!("B^T {m}x{k}x{n}"));
            let at: Vec<T> = (0..k * m).map(|x| a[(x % m) * k + x / m]).collect();
            let ta = Operand { data: at.as_ptr(), rs: 1, cs: m as isize };
            same_bits(&product(ta, tb, m, k, n, of(1.0)), &want, to, format_args!("A^T B^T {m}x{k}x{n}"));

            // Every second element of a buffer, so neither stride is 1.
            let spread: Vec<T> = b.iter().flat_map(|&v| [v, of(f64::NAN)]).collect();
            let sb = Operand { data: spread.as_ptr(), rs: 2 * n as isize, cs: 2 };
            same_bits(&product(ra, sb, m, k, n, of(1.0)), &want, to, format_args!("stepped {m}x{k}x{n}"));

            // One row or one value repeated, as `expand` does: stride 0.
            let repeated: Vec<T> = (0..m).flat_map(|_| a[..k].iter().copied()).collect();
            let want_repeated = product(row_major(&repeated, k), rb, m, k, n, of(0.0));
            let got = product(Operand { rs: 0, ..ra }, rb, m, k, n, of(1.0));
            same_bits(&got, &want_repeated, to, format_args!("expanded {m}x{k}x{n}"));
        }
    }

    #[test]
    fn every_path_gives_the_same_bits() {
        both_types!(every_path_has_the_same_bits);
    }

    /// Every product underflows towards zero from below. Kernels differ between
    /// CPUs in whether such a sum is -0.0 or +0.0, and the thin loops have to
    /// follow the packing kernel: `==` would not see it, the bits do.
    #[test]
    fn a_sum_that_underflows_has_one_sign_on_every_path() {
        fn check<T: Element>(tiny: T, minus_tiny: T, to: fn(T) -> f64) {
            let (m, k, n) = (40, 300, 20);
            let (a, b) = (vec![minus_tiny; m * k], vec![tiny; k * n]);
            let (ra, rb) = (row_major(&a, k), row_major(&b, n));
            let whole = product(ra, rb, m, k, n, tiny);
            same_bits(&product(ra, rb, 1, k, n, tiny), &whole[..n], to, format_args!("one row"));
            let columns = Operand { rs: 1, cs: k as isize, ..rb };
            same_bits(&product(ra, columns, 2, k, n, tiny), &whole[..2 * n], to, format_args!("two rows, B by columns"));
        }
        check::<f32>(f32::MIN_POSITIVE, -f32::MIN_POSITIVE, |v| v as f64);
        check::<f64>(f64::MIN_POSITIVE, -f64::MIN_POSITIVE, |v| v);
    }

    /// A batch against its products one at a time, for each way a batch is
    /// shaped: B shared (collapsed into more rows), A shared, both batched,
    /// and A's matrices out of order (which cannot collapse).
    fn batches_equal_single_products<T: Element>(of: fn(f64) -> T, to: fn(T) -> f64, _: f64) {
        for (m, k, n) in [(1, 300, 40), (3, 20, 30), (5, 9, 700), (20, 260, 17), (33, 17, 33)] {
            let batch = 5;
            let (a, b) = (values(batch * m * k, 5, of), values(batch * k * n, 6, of));
            let (step_a, step_b) = ((m * k) as isize, (k * n) as isize);
            for (a_step, b_step, backwards) in
                [(step_a, 0, false), (0, step_b, false), (step_a, step_b, false), (-step_a, 0, true)]
            {
                let first_a = if backwards { (batch - 1) * m * k } else { 0 };
                let ra = row_major(&a[first_a..], k);
                let rb = row_major(&b, n);
                let mut got = vec![of(f64::NAN); batch * m * n];
                let dims = [BatchDim { extent: batch, a_step, b_step }];
                // SAFETY: the steps stay inside the `batch` matrices.
                unsafe { matmul(ra, rb, got.as_mut_ptr(), &dims, m, k, n) };
                for x in 0..batch {
                    let at = x as isize;
                    // SAFETY: matrix `x` of each operand.
                    let one = unsafe {
                        (
                            Operand { data: ra.data.offset(at * a_step), ..ra },
                            Operand { data: rb.data.offset(at * b_step), ..rb },
                        )
                    };
                    let want = product(one.0, one.1, m, k, n, of(0.0));
                    same_bits(
                        &got[x * m * n..(x + 1) * m * n],
                        &want,
                        to,
                        format_args!("product {x} of {batch}x{m}x{k}x{n}, steps {a_step} {b_step}"),
                    );
                }
            }
        }
    }

    #[test]
    fn a_batched_product_equals_the_single_products() {
        both_types!(batches_equal_single_products);
    }

    /// Any number of threads cuts the same work differently and gives the same
    /// bits; so does any order of the items.
    fn any_split_has_the_same_bits<T: Element>(of: fn(f64) -> T, to: fn(T) -> f64, _: f64) {
        for &(m, k, n) in SHAPES {
            for batch in [1, 3] {
                let (a, b) = (values(batch * m * k, 7, of), values(batch * k * n, 8, of));
                let (ra, rb) = (row_major(&a, k), row_major(&b, n));
                let dims = [BatchDim { extent: batch, a_step: (m * k) as isize, b_step: (k * n) as isize }];
                let mut want = vec![of(0.0); batch * m * n];
                // SAFETY: the operands were built to hold these shapes.
                unsafe { matmul(ra, rb, want.as_mut_ptr(), &dims, m, k, n) };
                for threads in [1, 2, 3, 5, 7, 16] {
                    let mut got = vec![of(f64::NAN); batch * m * n];
                    let plan = Plan::new(ra, rb, got.as_mut_ptr(), &dims, batch, m, k, n);
                    // SAFETY: as above, and each item is handed out once.
                    crate::par::split_into(threads, plan.items(), |items| unsafe { plan.run(items) });
                    same_bits(&got, &want, to, format_args!("{batch}x{m}x{k}x{n} on {threads} threads"));
                }
                let mut got = vec![of(f64::NAN); batch * m * n];
                let plan = Plan::new(ra, rb, got.as_mut_ptr(), &dims, batch, m, k, n);
                for item in (0..plan.items()).rev() {
                    // SAFETY: as above.
                    unsafe { plan.run(item..item + 1) };
                }
                same_bits(&got, &want, to, format_args!("{batch}x{m}x{k}x{n} item by item"));
            }
        }
    }

    #[test]
    fn the_number_of_threads_does_not_change_the_bits() {
        both_types!(any_split_has_the_same_bits);
    }

    /// A shared B collapses the batch into rows of one product, but only when
    /// A's rows are evenly spaced.
    #[test]
    fn a_shared_b_collapses_the_batch_when_a_allows() {
        let data = [0.0f32; 64];
        let operand = Operand { data: data.as_ptr(), rs: 4, cs: 1 };
        let mut c = [0.0f32; 64];
        let mut shape = |dims: &[BatchDim], m: usize| {
            let batch = dims.iter().map(|d| d.extent).product();
            let plan = Plan::new(operand, operand, c.as_mut_ptr(), dims, batch, m, 4, 4);
            (plan.batch, plan.m, plan.a.rs)
        };
        let dim = |extent, a_step, b_step| BatchDim { extent, a_step, b_step };
        assert_eq!(shape(&[dim(2, 16, 0), dim(3, 8, 0)], 2), (6, 2, 4), "rows 4 apart, but the outer step skips");
        assert_eq!(shape(&[dim(2, 24, 0), dim(3, 8, 0)], 2), (1, 12, 4));
        assert_eq!(shape(&[dim(2, 8, 0)], 1), (1, 2, 8), "one row each: the batch step is the row step");
        assert_eq!(shape(&[dim(2, 8, 16)], 2), (2, 2, 4), "B is batched");
        assert_eq!(shape(&[dim(2, 0, 0)], 2), (2, 2, 4), "A broadcasts along the batch");
    }

    /// `matmul_into` writes `matmul`'s bits to rows that lie apart, and nothing
    /// between them.
    fn into_wider_rows<T: Element>(of: fn(f64) -> T, to: fn(T) -> f64, _: f64) {
        for &(m, k, n) in SHAPES {
            let (a, b) = (values(m * k, 11, of), values(k * n, 12, of));
            let (ra, rb) = (row_major(&a, k), row_major(&b, n));
            let want = product(ra, rb, m, k, n, of(f64::NAN));
            let (rsc, gap) = (n + 5, of(123.0));
            let mut got = vec![gap; m * rsc];
            // SAFETY: the operands hold these shapes and `got` the `m` rows.
            unsafe { matmul_into(ra, rb, got.as_mut_ptr(), rsc, m, k, n) };
            for (i, row) in got.chunks_exact(rsc).enumerate() {
                same_bits(&row[..n], &want[i * n..][..n], to, format_args!("row {i} of {m}x{k}x{n}"));
                assert!(row[n..].iter().all(|&v| to(v) == 123.0), "gap after row {i} of {m}x{k}x{n}");
            }
        }
        // An empty sum is zero, in those rows only.
        let data = [of(1.0); 4];
        let (operand, mut got) = (row_major(&data, 1), [of(123.0); 10]);
        // SAFETY: there is nothing to read, and `got` holds 2 rows of 5.
        unsafe { matmul_into(operand, operand, got.as_mut_ptr(), 5, 2, 0, 3) };
        let want = [0.0, 0.0, 0.0, 123.0, 123.0, 0.0, 0.0, 0.0, 123.0, 123.0];
        assert_eq!(got.map(to), want);
    }

    #[test]
    fn a_product_into_a_wider_matrix_has_the_same_bits() {
        both_types!(into_wider_rows);
    }

    #[test]
    fn an_empty_sum_is_zero_and_an_empty_product_writes_nothing() {
        let data = [1.0f32; 16];
        let operand = row_major(&data, 4);
        assert_eq!(product(operand, operand, 3, 0, 4, f32::NAN), vec![0.0; 12]);
        let mut c = [7.0f32; 4];
        for (m, k, n, extent) in [(0, 2, 2, 1), (2, 2, 0, 1), (2, 2, 2, 0), (0, 0, 0, 0)] {
            let dims = [BatchDim { extent, a_step: 4, b_step: 0 }];
            // SAFETY: there is no product to compute.
            unsafe { matmul(operand, operand, c.as_mut_ptr(), &dims, m, k, n) };
        }
        assert_eq!(c, [7.0; 4]);
    }

    #[test]
    fn evenly_spaced_dimensions_have_one_stride() {
        let stride = |dims: &[(usize, isize)]| one_stride(dims.iter().copied());
        // Innermost first: rows, then batches. Extents of 1 carry no stride.
        assert_eq!(stride(&[(3, 4), (2, 12), (5, 24)]), Some(4));
        assert_eq!(stride(&[(1, 99), (2, 12), (1, 0), (5, 24)]), Some(12));
        assert_eq!(stride(&[(3, 4), (2, 0)]), None);
        assert_eq!(stride(&[(3, 0), (2, 0)]), Some(0));
        assert_eq!(stride(&[(3, 4), (2, 16)]), None);
        assert_eq!(stride(&[]), Some(0));
    }
}
