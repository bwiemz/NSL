//! `C = A @ B` for a B of a few columns, such as a matrix times a column
//! vector.
//!
//! The packing kernel fills tiles of up to 16 columns, so for one column it
//! computes mostly columns that do not exist. Here the rows of A are worked on
//! side by side instead, one to a lane of a vector. Each lane adds its row's
//! products in the order of `k`, fused and in the same blocks, so the bits are
//! those of every other path. A's rows lie together, so the few values of `k`
//! read from each row are turned into vectors by shuffles.

use super::Product;

/// Computes one `Product`; its caller checked that the CPU can.
pub(super) type Kernel<T> = unsafe fn(Product<T>);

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

    use super::super::{BLOCK_K, Element, Operand, Product};

    /// Columns of C computed in one pass over A: the widest of the passes a
    /// product is made of.
    const MOST_COLUMNS: usize = 8;

    /// From this many bytes of A on, its rows are asked for ahead of their use: the
    /// hardware does not see the pattern of many short reads from many rows.
    const FAR_BYTES: usize = 4 << 20;

    /// How far ahead, in bytes along each row.
    const AHEAD_BYTES: usize = 256;

    /// A vector with one lane per row of A.
    ///
    /// # Safety
    /// Every method needs the CPU features of the function it is inlined into.
    pub(super) trait Lanes: Copy {
        type Scalar: Element + Default;
        /// Rows side by side.
        const ROWS: usize;
        /// Values of `k` turned into vectors at a time.
        const STEP: usize;
        type Step: IntoIterator<Item = Self>;

        unsafe fn zero() -> Self;
        /// The value at `at` in every lane.
        unsafe fn splat(at: *const Self::Scalar) -> Self;
        /// `a * b + c`, rounded once.
        unsafe fn fused(a: Self, b: Self, c: Self) -> Self;
        unsafe fn add(a: Self, b: Self) -> Self;
        /// Writes the `ROWS` lanes to `to`.
        unsafe fn store(self, to: *mut Self::Scalar);
        /// Vector `t` holds value `t` of each of the rows that start at `a + r *
        /// rs`. With `PART`, only the first `rows` of them and the first `values`
        /// of each are read, and the other lanes are zero.
        unsafe fn transposed<const PART: bool>(a: *const Self::Scalar, rs: isize, rows: usize, values: usize) -> Self::Step;
    }

    /// `lanes! { Name, scalar, vector, rows, step, prefix... }` names the
    /// intrinsics of one vector type.
    macro_rules! lanes {
        (
            $name:ident, $t:ty, $v:ty, $rows:literal, $step:literal,
            zero: $zero:ident, splat: $splat:ident, fused: $fused:ident, add: $add:ident, store: $store:ident,
            part: $part:ident,
            transposed: |$load:ident| $transposed:block
        ) => {
            #[derive(Clone, Copy)]
            pub(super) struct $name($v);

            impl Lanes for $name {
                type Scalar = $t;
                const ROWS: usize = $rows;
                const STEP: usize = $step;
                type Step = [Self; $step];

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
                unsafe fn store(self, to: *mut $t) {
                    unsafe { $store(to, self.0) }
                }

                #[inline(always)]
                unsafe fn transposed<const PART: bool>(a: *const $t, rs: isize, rows: usize, values: usize) -> [Self; $step] {
                    unsafe {
                        // Row `r`'s values, as 128 bits.
                        let $load = |r: usize| {
                            if !PART {
                                load_128(a.offset(r as isize * rs))
                            } else if r < rows {
                                $part(a.offset(r as isize * rs), values)
                            } else {
                                // An empty mask reads nothing.
                                $part(a, 0)
                            }
                        };
                        let columns = $transposed;
                        columns.map(Self)
                    }
                }
            }
        };
    }

    /// 128 bits of f32 or f64, as the type its intrinsics take.
    trait Load128: Copy {
        type Out: Copy;
        unsafe fn load_128(at: *const Self) -> Self::Out;
    }

    impl Load128 for f32 {
        type Out = __m128;
        #[inline(always)]
        unsafe fn load_128(at: *const f32) -> __m128 {
            unsafe { _mm_loadu_ps(at) }
        }
    }

    impl Load128 for f64 {
        type Out = __m128d;
        #[inline(always)]
        unsafe fn load_128(at: *const f64) -> __m128d {
            unsafe { _mm_loadu_pd(at) }
        }
    }

    #[inline(always)]
    unsafe fn load_128<T: Load128>(at: *const T) -> T::Out {
        unsafe { T::load_128(at) }
    }

    /// The first `values` (at most 4) of the f32s at `at`; the rest zero. Needs AVX.
    #[inline(always)]
    unsafe fn first_f32(at: *const f32, values: usize) -> __m128 {
        unsafe {
            let mask = _mm_cmpgt_epi32(_mm_set1_epi32(values as i32), _mm_setr_epi32(0, 1, 2, 3));
            _mm_maskload_ps(at, mask)
        }
    }

    /// The first `values` (at most 2) of the f64s at `at`; the rest zero. Needs AVX.
    #[inline(always)]
    unsafe fn first_f64(at: *const f64, values: usize) -> __m128d {
        unsafe {
            let which = |i: i32| if (i as usize) < values { -1 } else { 0 };
            let mask = _mm_setr_epi32(which(0), which(0), which(1), which(1));
            _mm_maskload_pd(at, mask)
        }
    }

    lanes! {
        F32x16, f32, __m512, 16, 4,
        zero: _mm512_setzero_ps, splat: _mm512_set1_ps, fused: _mm512_fmadd_ps, add: _mm512_add_ps, store: _mm512_storeu_ps,
        part: first_f32,
        transposed: |load| {
            // Lane `l` of `four(q)` holds the values of row `4 * l + q`, so that a
            // 4x4 transpose within each lane gives the columns of all 16 rows.
            let four = |q: usize| {
                let v = _mm512_castps128_ps512(load(q));
                let v = _mm512_insertf32x4::<1>(v, load(q + 4));
                let v = _mm512_insertf32x4::<2>(v, load(q + 8));
                _mm512_insertf32x4::<3>(v, load(q + 12))
            };
            let (r0, r1, r2, r3) = (four(0), four(1), four(2), four(3));
            let t0 = _mm512_castps_pd(_mm512_unpacklo_ps(r0, r1));
            let t1 = _mm512_castps_pd(_mm512_unpackhi_ps(r0, r1));
            let t2 = _mm512_castps_pd(_mm512_unpacklo_ps(r2, r3));
            let t3 = _mm512_castps_pd(_mm512_unpackhi_ps(r2, r3));
            [
                _mm512_castpd_ps(_mm512_unpacklo_pd(t0, t2)),
                _mm512_castpd_ps(_mm512_unpackhi_pd(t0, t2)),
                _mm512_castpd_ps(_mm512_unpacklo_pd(t1, t3)),
                _mm512_castpd_ps(_mm512_unpackhi_pd(t1, t3)),
            ]
        }
    }

    lanes! {
        F32x8, f32, __m256, 8, 4,
        zero: _mm256_setzero_ps, splat: _mm256_set1_ps, fused: _mm256_fmadd_ps, add: _mm256_add_ps, store: _mm256_storeu_ps,
        part: first_f32,
        transposed: |load| {
            let two = |q: usize| _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(load(q)), load(q + 4));
            let (r0, r1, r2, r3) = (two(0), two(1), two(2), two(3));
            let t0 = _mm256_castps_pd(_mm256_unpacklo_ps(r0, r1));
            let t1 = _mm256_castps_pd(_mm256_unpackhi_ps(r0, r1));
            let t2 = _mm256_castps_pd(_mm256_unpacklo_ps(r2, r3));
            let t3 = _mm256_castps_pd(_mm256_unpackhi_ps(r2, r3));
            [
                _mm256_castpd_ps(_mm256_unpacklo_pd(t0, t2)),
                _mm256_castpd_ps(_mm256_unpackhi_pd(t0, t2)),
                _mm256_castpd_ps(_mm256_unpacklo_pd(t1, t3)),
                _mm256_castpd_ps(_mm256_unpackhi_pd(t1, t3)),
            ]
        }
    }

    lanes! {
        F64x8, f64, __m512d, 8, 2,
        zero: _mm512_setzero_pd, splat: _mm512_set1_pd, fused: _mm512_fmadd_pd, add: _mm512_add_pd, store: _mm512_storeu_pd,
        part: first_f64,
        transposed: |load| {
            // Lane `l` of `four(q)` holds the values of row `2 * l + q`.
            let four = |q: usize| {
                let v = _mm512_castpd128_pd512(load(q));
                let v = _mm512_castpd_ps(v);
                let v = _mm512_insertf32x4::<1>(v, _mm_castpd_ps(load(q + 2)));
                let v = _mm512_insertf32x4::<2>(v, _mm_castpd_ps(load(q + 4)));
                _mm512_castps_pd(_mm512_insertf32x4::<3>(v, _mm_castpd_ps(load(q + 6))))
            };
            let (r0, r1) = (four(0), four(1));
            [_mm512_unpacklo_pd(r0, r1), _mm512_unpackhi_pd(r0, r1)]
        }
    }

    lanes! {
        F64x4, f64, __m256d, 4, 2,
        zero: _mm256_setzero_pd, splat: _mm256_set1_pd, fused: _mm256_fmadd_pd, add: _mm256_add_pd, store: _mm256_storeu_pd,
        part: first_f64,
        transposed: |load| {
            let two = |q: usize| _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(load(q)), load(q + 2));
            let (r0, r1) = (two(0), two(1));
            [_mm256_unpacklo_pd(r0, r1), _mm256_unpackhi_pd(r0, r1)]
        }
    }

    /// `C = A @ B`, `MOST_COLUMNS` columns of C or a power of two below it per
    /// pass over A.
    ///
    /// # Safety
    /// As for `thin`, `a.cs == 1` or `a.rs == 1`, and the CPU has the features `V`
    /// needs.
    #[inline(always)]
    pub(super) unsafe fn columns<V: Lanes>(p: Product<V::Scalar>) {
        let far = p.m * p.k * size_of::<V::Scalar>() >= FAR_BYTES;
        let mut j = 0;
        while j < p.n {
            // SAFETY: the columns `j..j + N` lie inside B and C.
            unsafe {
                let left = p.n - j;
                let done = if left >= MOST_COLUMNS {
                    pass::<V, MOST_COLUMNS>(p, j, far);
                    MOST_COLUMNS
                } else if left >= 4 {
                    pass::<V, 4>(p, j, far);
                    4
                } else if left >= 2 {
                    pass::<V, 2>(p, j, far);
                    2
                } else {
                    pass::<V, 1>(p, j, far);
                    1
                };
                j += done;
            }
        }
    }

    /// `C[.., j..j + N] = A @ B[.., j..j + N]`, `V::ROWS` rows at a time.
    ///
    /// # Safety
    /// As for `columns`, and `j + N <= n`.
    #[inline(always)]
    unsafe fn pass<V: Lanes, const N: usize>(p: Product<V::Scalar>, j: usize, far: bool) {
        let b = Operand { data: unsafe { p.b.data.offset(j as isize * p.b.cs) }, ..p.b };
        let mut i = 0;
        while i < p.m {
            let rows = V::ROWS.min(p.m - i);
            // SAFETY: rows `i..i + rows` of A and C exist, and `PART` keeps the
            // reads to them when there are fewer than `V::ROWS`.
            unsafe {
                let a = Operand { data: p.a.data.offset(i as isize * p.a.rs), ..p.a };
                let sums = if rows == V::ROWS {
                    sums::<V, N, false>(a, b, p.k, rows, far)
                } else {
                    sums::<V, N, true>(a, b, p.k, rows, far)
                };
                for (t, sum) in sums.into_iter().enumerate() {
                    let mut lanes = [V::Scalar::default(); 16];
                    sum.store(lanes.as_mut_ptr());
                    for (r, &value) in lanes[..rows].iter().enumerate() {
                        *p.c.add((i + r) * p.rsc + j + t) = value;
                    }
                }
            }
            i += rows;
        }
    }

    /// Adds `x`, value `l` of each row of A, times row `l` of B to the sums.
    ///
    /// # Safety
    /// The features of `V`, `l < k` and the `N` columns of B exist.
    #[inline(always)]
    unsafe fn add_products<V: Lanes, const N: usize>(block: &mut [V; N], x: V, b: Operand<V::Scalar>, l: usize) {
        // SAFETY: the caller's promise.
        unsafe {
            for (t, sum) in block.iter_mut().enumerate() {
                let y = V::splat(b.data.offset(l as isize * b.rs + t as isize * b.cs));
                *sum = V::fused(x, y, *sum);
            }
        }
    }

    /// The `N` sums of the rows of A that start at `a`.
    ///
    /// # Safety
    /// As for `pass`; `rows` is `V::ROWS` unless `PART`.
    #[inline(always)]
    unsafe fn sums<V: Lanes, const N: usize, const PART: bool>(
        a: Operand<V::Scalar>,
        b: Operand<V::Scalar>,
        k: usize,
        rows: usize,
        far: bool,
    ) -> [V; N] {
        let ahead = AHEAD_BYTES / size_of::<V::Scalar>();
        // One prefetch a row for each cache line of it.
        let line = 64 / size_of::<V::Scalar>();
        // SAFETY: the features of `V`, and `l < k` and `t < N` wherever read.
        unsafe {
            let mut sums = [V::zero(); N];
            for k0 in (0..k).step_by(BLOCK_K) {
                let k1 = k.min(k0 + BLOCK_K);
                let mut block = [V::zero(); N];
                let mut l = k0;
                while l + V::STEP <= k1 {
                    if far && l % line == 0 {
                        for r in 0..rows {
                            // Only a hint: the address may lie past the row.
                            let at = a.data.wrapping_offset(r as isize * a.rs).wrapping_add(l + ahead);
                            _mm_prefetch::<_MM_HINT_T0>(at.cast());
                        }
                    }
                    let columns = V::transposed::<PART>(a.data.add(l), a.rs, rows, V::STEP);
                    for (s, x) in columns.into_iter().enumerate() {
                        add_products(&mut block, x, b, l + s);
                    }
                    l += V::STEP;
                }
                if l < k1 {
                    // The last values of a row, masked so as not to read past it.
                    let columns = V::transposed::<true>(a.data.add(l), a.rs, rows, k1 - l);
                    for (s, x) in columns.into_iter().take(k1 - l).enumerate() {
                        add_products(&mut block, x, b, l + s);
                    }
                }
                for (sum, part) in sums.iter_mut().zip(block) {
                    *sum = if k0 == 0 { part } else { V::add(*sum, part) };
                }
            }
            sums
        }
    }

    /// `columns`, compiled for each set of instructions.
    macro_rules! entry {
        ($name:ident, $vector:ty, $t:ty, $features:literal) => {
            /// # Safety
            /// As for `columns`, and the CPU has the features named.
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $name(p: Product<$t>) {
                // SAFETY: the caller's promise.
                unsafe { columns::<$vector>(p) }
            }
        };
    }

    entry!(f32_avx512, F32x16, f32, "avx512f");
    entry!(f32_avx2, F32x8, f32, "avx2,fma");
    entry!(f64_avx512, F64x8, f64, "avx512f");
    entry!(f64_avx2, F64x4, f64, "avx2,fma");
}
