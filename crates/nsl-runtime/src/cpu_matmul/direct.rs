//! `C = A @ B` for a few rows of A against a B whose rows lie together, read
//! where they are.
//!
//! The packing kernel copies B into panels before multiplying. With many rows
//! of A each panel is used often and the copy pays for itself; with a few it
//! costs about as much as the products. Here a tile of C, some rows by some
//! vectors of columns, is summed in registers from B's own rows. Each element
//! adds its products in the order of `k`, fused and in the same blocks, so the
//! bits are those of every other path.

use super::Product;

/// Computes one `Product`, `b.cs` being 1, and says whether C holds a NaN. Its
/// caller checked that the CPU can.
pub(super) type Kernel<T> = unsafe fn(Product<T>) -> bool;

/// The kernel for this CPU, if there is one.
macro_rules! detected {
    ($name:ident, $t:ty, $avx512:ident, $avx2:ident) => {
        pub(super) fn $name() -> Option<Kernel<$t>> {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if std::arch::is_x86_feature_detected!("avx512f") {
                    return Some(x86::$avx512);
                }
                // The other paths fuse on the same CPUs.
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    return Some(x86::$avx2);
                }
            }
            None
        }
    };
}

/// Whether the kernels for this CPU are the AVX2 ones, whose tiles hold half as
/// many columns as AVX-512's.
pub(super) fn half_width() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        !std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

detected!(f32_kernel, f32, f32_avx512, f32_avx2);
detected!(f64_kernel, f64, f64_avx512, f64_avx2);

/// Every kernel this CPU can run, for tests to compare.
#[cfg(test)]
macro_rules! runnable {
    ($name:ident, $t:ty, $avx512:ident, $avx2:ident) => {
        pub(super) fn $name() -> Vec<(&'static str, Kernel<$t>)> {
            #[allow(unused_mut)]
            let mut kernels: Vec<(&'static str, Kernel<$t>)> = Vec::new();
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if std::arch::is_x86_feature_detected!("avx512f") {
                    kernels.push((stringify!($avx512), x86::$avx512));
                }
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    kernels.push((stringify!($avx2), x86::$avx2));
                }
            }
            kernels
        }
    };
}

#[cfg(test)]
runnable!(f32_kernels, f32, f32_avx512, f32_avx2);
#[cfg(test)]
runnable!(f64_kernels, f64, f64_avx512, f64_avx2);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::super::{BLOCK_K, Operand, Product};

    /// How many values of `k` ahead a row of B is asked for.
    const AHEAD_ROWS: usize = 8;

    /// A vector of columns of C.
    ///
    /// # Safety
    /// Every method needs the CPU features of the function it is inlined into.
    /// A pointer is read or written for `LANES` elements, or for those `mask`
    /// keeps.
    trait Vector: Copy {
        type Scalar: Copy;
        type Mask: Copy;
        const LANES: usize;

        unsafe fn zero() -> Self;
        /// The value at `at` in every lane.
        unsafe fn splat(at: *const Self::Scalar) -> Self;
        /// `a * b + c`, rounded once.
        unsafe fn fused(a: Self, b: Self, c: Self) -> Self;
        unsafe fn add(a: Self, b: Self) -> Self;
        /// The first `values` lanes, fewer than `LANES`.
        unsafe fn mask(values: usize) -> Self::Mask;
        unsafe fn load(at: *const Self::Scalar) -> Self;
        unsafe fn load_part(at: *const Self::Scalar, mask: Self::Mask) -> Self;
        unsafe fn store(self, to: *mut Self::Scalar);
        unsafe fn store_part(self, to: *mut Self::Scalar, mask: Self::Mask);
        unsafe fn any_nan(self) -> bool;
    }

    macro_rules! vector {
        (
            $name:ident, $t:ty, $v:ty, $mask:ty, $lanes:literal,
            zero: $zero:ident, splat: $splat:ident, fused: $fused:ident, add: $add:ident,
            load: $load:ident, store: $store:ident,
            mask: |$values:ident| $make:expr,
            load_part: |$from:ident, $lm:ident| $load_part:expr,
            store_part: |$to:ident, $sm:ident, $v_:ident| $store_part:expr,
            any_nan: |$x:ident| $any_nan:expr
        ) => {
            #[derive(Clone, Copy)]
            struct $name($v);

            impl Vector for $name {
                type Scalar = $t;
                type Mask = $mask;
                const LANES: usize = $lanes;

                #[inline(always)]
                unsafe fn zero() -> Self {
                    unsafe { Self($zero()) }
                }

                #[inline(always)]
                unsafe fn splat(at: *const $t) -> Self {
                    unsafe { Self($splat(*at)) }
                }

                #[inline(always)]
                unsafe fn fused(a: Self, b: Self, c: Self) -> Self {
                    unsafe { Self($fused(a.0, b.0, c.0)) }
                }

                #[inline(always)]
                unsafe fn add(a: Self, b: Self) -> Self {
                    unsafe { Self($add(a.0, b.0)) }
                }

                #[inline(always)]
                #[allow(unused_unsafe)]
                unsafe fn mask($values: usize) -> $mask {
                    unsafe { $make }
                }

                #[inline(always)]
                unsafe fn load(at: *const $t) -> Self {
                    unsafe { Self($load(at)) }
                }

                #[inline(always)]
                unsafe fn load_part($from: *const $t, $lm: $mask) -> Self {
                    unsafe { Self($load_part) }
                }

                #[inline(always)]
                unsafe fn store(self, to: *mut $t) {
                    unsafe { $store(to, self.0) }
                }

                #[inline(always)]
                unsafe fn store_part(self, $to: *mut $t, $sm: $mask) {
                    let $v_ = self.0;
                    unsafe { $store_part }
                }

                #[inline(always)]
                unsafe fn any_nan(self) -> bool {
                    let $x = self.0;
                    unsafe { $any_nan }
                }
            }
        };
    }

    vector! {
        F32x16, f32, __m512, __mmask16, 16,
        zero: _mm512_setzero_ps, splat: _mm512_set1_ps, fused: _mm512_fmadd_ps, add: _mm512_add_ps,
        load: _mm512_loadu_ps, store: _mm512_storeu_ps,
        mask: |values| ((1u32 << values) - 1) as __mmask16,
        load_part: |from, mask| _mm512_maskz_loadu_ps(mask, from),
        store_part: |to, mask, v| _mm512_mask_storeu_ps(to, mask, v),
        any_nan: |x| _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(x, x) != 0
    }

    vector! {
        F64x8, f64, __m512d, __mmask8, 8,
        zero: _mm512_setzero_pd, splat: _mm512_set1_pd, fused: _mm512_fmadd_pd, add: _mm512_add_pd,
        load: _mm512_loadu_pd, store: _mm512_storeu_pd,
        mask: |values| ((1u32 << values) - 1) as __mmask8,
        load_part: |from, mask| _mm512_maskz_loadu_pd(mask, from),
        store_part: |to, mask, v| _mm512_mask_storeu_pd(to, mask, v),
        any_nan: |x| _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(x, x) != 0
    }

    vector! {
        F32x8, f32, __m256, __m256i, 8,
        zero: _mm256_setzero_ps, splat: _mm256_set1_ps, fused: _mm256_fmadd_ps, add: _mm256_add_ps,
        load: _mm256_loadu_ps, store: _mm256_storeu_ps,
        mask: |values| _mm256_cmpgt_epi32(_mm256_set1_epi32(values as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)),
        load_part: |from, mask| _mm256_maskload_ps(from, mask),
        store_part: |to, mask, v| _mm256_maskstore_ps(to, mask, v),
        any_nan: |x| _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(x, x)) != 0
    }

    vector! {
        F64x4, f64, __m256d, __m256i, 4,
        zero: _mm256_setzero_pd, splat: _mm256_set1_pd, fused: _mm256_fmadd_pd, add: _mm256_add_pd,
        load: _mm256_loadu_pd, store: _mm256_storeu_pd,
        mask: |values| _mm256_cmpgt_epi64(_mm256_set1_epi64x(values as i64), _mm256_setr_epi64x(0, 1, 2, 3)),
        load_part: |from, mask| _mm256_maskload_pd(from, mask),
        store_part: |to, mask, v| _mm256_maskstore_pd(to, mask, v),
        any_nan: |x| _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(x, x)) != 0
    }

    /// Adds the block of `k` from `k0` to the `R` rows from `i` of the `W`
    /// vectors of columns from `j`; the first block writes C without reading
    /// it. With `PART`, only the columns `mask` keeps of the last vector. Says
    /// whether the last block left them holding a NaN.
    ///
    /// # Safety
    /// Those rows and columns are inside the product, `b.cs` is 1, and no other
    /// thread has that part of C.
    #[inline(always)]
    unsafe fn tile<V: Vector, const R: usize, const W: usize, const PART: bool>(
        product: &Product<V::Scalar>,
        i: usize,
        j: usize,
        k0: usize,
        mask: V::Mask,
    ) -> bool
    where
        V::Scalar: super::super::Element,
    {
        let &Product { k, a, b, c, rsc, .. } = product;
        // SAFETY (here and below): the caller's contract.
        let mut sums = [[unsafe { V::zero() }; W]; R];
        let end = k.min(k0 + BLOCK_K);
        // A row of B is asked for before it is read, while there is one that
        // far ahead: a hint past the end of B can cost more than the products.
        let asked = end.min(k.saturating_sub(AHEAD_ROWS)).max(k0);
        macro_rules! add_rows {
            ($rows:expr, $ask:literal) => {
                for p in $rows {
                    unsafe {
                        let row = b.data.offset(p as isize * b.rs).add(j);
                        if $ask {
                            // Rows of B lie too far apart for the hardware to
                            // follow.
                            let ahead = row.offset(AHEAD_ROWS as isize * b.rs);
                            for w in 0..W {
                                _mm_prefetch::<_MM_HINT_T0>(ahead.add(w * V::LANES).cast());
                            }
                        }
                        let mut values = [V::zero(); W];
                        for (w, value) in values.iter_mut().enumerate() {
                            let at = row.add(w * V::LANES);
                            *value = if PART && w == W - 1 { V::load_part(at, mask) } else { V::load(at) };
                        }
                        for (r, sums) in sums.iter_mut().enumerate() {
                            let x = V::splat(a.data.offset((i + r) as isize * a.rs + p as isize * a.cs));
                            for (sum, &value) in sums.iter_mut().zip(&values) {
                                *sum = V::fused(x, value, *sum);
                            }
                        }
                    }
                }
            };
        }
        add_rows!(k0..asked, true);
        add_rows!(asked..end, false);
        let last = k0 + BLOCK_K >= k;
        let mut nan = false;
        for (r, sums) in sums.into_iter().enumerate() {
            for (w, sum) in sums.into_iter().enumerate() {
                unsafe {
                    let at = c.add((i + r) * rsc + j + w * V::LANES);
                    let part = PART && w == W - 1;
                    let sum = match k0 {
                        0 => sum,
                        _ if part => V::add(V::load_part(at, mask), sum),
                        _ => V::add(V::load(at), sum),
                    };
                    // The lanes a partial store drops summed zeros of B, or
                    // NaNs where A holds an infinity: a false alarm only costs
                    // a second look.
                    nan |= last && sum.any_nan();
                    if part { sum.store_part(at, mask) } else { sum.store(at) }
                }
            }
        }
        nan
    }

    /// One block of `k` for the rows `rows`, `R` at a time, by strips of
    /// columns: every band of rows reads a strip of B before the next one is
    /// fetched.
    ///
    /// # Safety
    /// As for `tile`, for all the columns of those rows, whose number `R`
    /// divides.
    #[inline(always)]
    unsafe fn sweep<V: Vector, const R: usize, const W: usize>(
        product: &Product<V::Scalar>,
        rows: std::ops::Range<usize>,
        k0: usize,
    ) -> bool
    where
        V::Scalar: super::super::Element,
    {
        let n = product.n;
        let mut nan = false;
        let mut j = 0;
        macro_rules! strip {
            ($w:literal, $part:literal, $mask:expr) => {
                for i in rows.clone().step_by(R) {
                    // SAFETY: the strip lies within the `n` columns.
                    nan |= unsafe { tile::<V, R, $w, $part>(product, i, j, k0, $mask) };
                }
            };
        }
        // SAFETY: a mask of no lanes, for the strips that need none.
        let none = unsafe { V::mask(0) };
        while j + W * V::LANES <= n {
            for i in rows.clone().step_by(R) {
                // SAFETY: the strip lies within the `n` columns.
                nan |= unsafe { tile::<V, R, W, false>(product, i, j, k0, none) };
            }
            j += W * V::LANES;
        }
        if W > 4 {
            while j + 4 * V::LANES <= n {
                strip!(4, false, none);
                j += 4 * V::LANES;
            }
        }
        while j + 2 * V::LANES <= n {
            strip!(2, false, none);
            j += 2 * V::LANES;
        }
        if j + V::LANES <= n {
            strip!(1, false, none);
            j += V::LANES;
        }
        if j < n {
            // Fewer than `LANES` columns are left.
            strip!(1, true, V::mask(n - j));
        }
        nan
    }

    /// The columns of the product in groups whose part of a block of B stays in
    /// cache while every band of rows reads it. A group is whole tiles of every
    /// width.
    ///
    /// # Safety
    /// As for `tile`, for the whole product.
    unsafe fn panels<V: Vector>(product: Product<V::Scalar>) -> impl Iterator<Item = Product<V::Scalar>> {
        let width = 24 * V::LANES;
        (0..product.n).step_by(width).map(move |j| {
            // SAFETY: column `j` is inside B and C.
            let (b, c) = unsafe { (Operand { data: product.b.data.add(j), ..product.b }, product.c.add(j)) };
            Product { n: width.min(product.n - j), b, c, ..product }
        })
    }

    /// Rows in bands of 8, then 4, 2 and 1. A band holds as many accumulators
    /// as the 32 registers take, and a single row enough for the additions to
    /// overlap.
    ///
    /// # Safety
    /// As for `tile`, for the whole product.
    #[inline(always)]
    unsafe fn avx512_rows<V: Vector>(product: Product<V::Scalar>) -> bool
    where
        V::Scalar: super::super::Element,
    {
        let (m, k) = (product.m, product.k);
        let mut nan = false;
        for k0 in (0..k).step_by(BLOCK_K) {
            // SAFETY (here and below): the bands lie within the `m` rows.
            for panel in unsafe { panels::<V>(product) } {
                let mut i = m - m % 8;
                unsafe {
                    nan |= sweep::<V, 8, 3>(&panel, 0..i, k0);
                    if i + 4 <= m {
                        nan |= sweep::<V, 4, 6>(&panel, i..i + 4, k0);
                        i += 4;
                    }
                    if i + 2 <= m {
                        nan |= sweep::<V, 2, 8>(&panel, i..i + 2, k0);
                        i += 2;
                    }
                    if i < m {
                        nan |= sweep::<V, 1, 8>(&panel, i..i + 1, k0);
                    }
                }
            }
        }
        nan
    }

    /// The same for the 16 registers of AVX2.
    ///
    /// # Safety
    /// As for `tile`, for the whole product.
    #[inline(always)]
    unsafe fn avx2_rows<V: Vector>(product: Product<V::Scalar>) -> bool
    where
        V::Scalar: super::super::Element,
    {
        let (m, k) = (product.m, product.k);
        let mut nan = false;
        for k0 in (0..k).step_by(BLOCK_K) {
            // SAFETY (here and below): the bands lie within the `m` rows.
            for panel in unsafe { panels::<V>(product) } {
                let mut i = m - m % 4;
                unsafe {
                    nan |= sweep::<V, 4, 3>(&panel, 0..i, k0);
                    if i + 2 <= m {
                        nan |= sweep::<V, 2, 4>(&panel, i..i + 2, k0);
                        i += 2;
                    }
                    if i < m {
                        nan |= sweep::<V, 1, 6>(&panel, i..i + 1, k0);
                    }
                }
            }
        }
        nan
    }

    macro_rules! kernel {
        ($name:ident, $t:ty, $v:ty, $bands:ident, $features:literal) => {
            /// # Safety
            /// As for `Kernel`.
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $name(product: Product<$t>) -> bool {
                // SAFETY: the caller's promise.
                unsafe { $bands::<$v>(product) }
            }
        };
    }

    kernel!(f32_avx512, f32, F32x16, avx512_rows, "avx512f");
    kernel!(f64_avx512, f64, F64x8, avx512_rows, "avx512f");
    kernel!(f32_avx2, f32, F32x8, avx2_rows, "avx2,fma");
    kernel!(f64_avx2, f64, F64x4, avx2_rows, "avx2,fma");
}
