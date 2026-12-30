//! f32 `exp` and `tanh` that the compiler can vectorise, the loops built on
//! them, and the choice of instruction set to run those loops with.
//!
//! libm computes one element per call, so a loop around it cannot use the
//! vector units. [`exp_f32`] and [`tanh_f32`] are plain arithmetic: no libm
//! call, no intrinsic, no `mul_add`, and rustc never merges a separate multiply
//! and add into one instruction. Each step is therefore rounded the same way
//! everywhere, and a value has the same bits whether it was computed alone, in
//! the body of a vector loop or in its tail, with SSE2, AVX2 or AVX-512.
//!
//! Every f32 `exp` and `tanh` of a tensor op goes through here, forward,
//! backward and fused, so that those paths agree to the bit. f64 stays on libm,
//! through [`exp_f64`] where a value may underflow.
//!
//! Neither `exp` lets a result underflow to zero in the hardware. Underflowing,
//! like computing a denormal, takes a microcoded assist of some hundred cycles,
//! and a causal mask's -1e9 does it for half the scores of every attention row.
//! The backward of f32 `log_softmax` is the exception: see
//! [`exp_f32_underflowing`].

use std::mem::MaybeUninit;

use crate::elementwise::Float;
use crate::par::{self, Shared};

// === The functions ===

/// ln 2 in two parts. The first ends in nine zero bits, so that `k * LN2_HI`
/// is exact for every `k` that `exp_f32` uses.
const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
const LN2_LO: f32 = 1.428_606_8e-6;

/// Adding this to a small value rounds it to an integer, which the low bits of
/// the sum then spell out: 1.5 * 2^23.
const ROUNDER: f32 = 12_582_912.0;

/// `exp` is infinite from here up, and zero from here down.
const EXP_MAX: f32 = 89.0;
const EXP_MIN: f32 = -104.0;

/// The largest input whose `exp` is zero: the first f32 below -150 ln 2, where
/// e^x is half the smallest denormal.
const EXP_ZERO: f32 = f32::from_bits(0xc2cf_f1b5);

/// The same for f64: the first f64 below -1075 ln 2.
const EXP_ZERO_F64: f64 = f64::from_bits(0xc087_4910_d52d_3052);

/// e^x, within 1 ulp of the exact value over all of f32.
#[inline(always)]
pub(crate) fn exp_f32(x: f32) -> f32 {
    exp_f32_with::<true>(x)
}

/// [`exp_f32`] with a zero result left to underflow in the hardware, for the
/// one loop that has to compile as it did: f32 `log_softmax`'s backward. Which
/// NaN its sum of the gradients keeps is the compiler's choice, and with a
/// compare in the `exp` beside it the AVX2 copy kept another one.
#[inline(always)]
pub(crate) fn exp_f32_underflowing(x: f32) -> f32 {
    exp_f32_with::<false>(x)
}

#[inline(always)]
fn exp_f32_with<const EXACT_ZERO: bool>(x: f32) -> f32 {
    // A NaN stays one here and is dealt with at the end.
    let c = x.clamp(EXP_MIN, EXP_MAX);
    // e^c = 2^k * e^r, with k the nearest integer to c / ln 2.
    let shifted = c * std::f32::consts::LOG2_E + ROUNDER;
    let k = (shifted.to_bits() as i32).wrapping_sub(ROUNDER.to_bits() as i32);
    let kf = shifted - ROUNDER;
    let r = (c - kf * LN2_HI) - kf * LN2_LO;
    // e^r = 1 + r + r^2 p(r), with the minimax p of the Cephes library.
    let mut p = 1.987_569_1e-4_f32;
    p = p * r + 1.398_199_9e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 5.0e-1;
    let y = (p * (r * r) + r) + 1.0;
    // 2^k as two factors: k runs from -150 to 128, past what one f32 exponent
    // holds, and the product is what overflows or becomes denormal.
    let half = k >> 1;
    let two_to = |e: i32| f32::from_bits((e.wrapping_add(127) as u32) << 23);
    // Where the result is zero it is multiplied by zero: exact, where the
    // power of two would underflow.
    let rest = if EXACT_ZERO && x <= EXP_ZERO { 0.0 } else { two_to(k.wrapping_sub(half)) };
    let value = y * two_to(half) * rest;
    if x.is_nan() { x } else { value }
}

/// libm's `exp`, asked for the exact zero of -inf wherever the result would be
/// zero. (The choice is of the argument: the compiler may move an `exp` out of
/// a branch, and would then underflow before choosing.)
#[inline(always)]
pub(crate) fn exp_f64(x: f64) -> f64 {
    if x <= EXP_ZERO_F64 { f64::NEG_INFINITY } else { x }.exp()
}

/// Below this `tanh` is a polynomial, above it a formula in `exp`.
const TANH_SPLIT: f32 = 0.625;

/// tanh(x), within 1.34 ulp of the exact value over all of f32.
#[inline(always)]
pub(crate) fn tanh_f32(x: f32) -> f32 {
    let a = x.abs();
    // x + x^3 p(x^2), with the minimax p of the Cephes library.
    let z = a * a;
    let mut p = -5.704_988_7e-3_f32;
    p = p * z + 2.063_908_8e-2;
    p = p * z - 5.373_971_6e-2;
    p = p * z + 1.333_144_2e-1;
    p = p * z - 3.333_328e-1;
    let near = p * z * a + a;
    // 1 - 2 / (e^2a + 1). This loses all its digits near zero.
    let far = 1.0 - 2.0 / (exp_f32(a + a) + 1.0);
    let value = if a < TANH_SPLIT { near } else { far }.copysign(x);
    if x.is_nan() { x } else { value }
}

/// 1 / (1 + e^-x)
#[inline(always)]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + exp_f32(-x))
}

// === Instruction sets ===

/// What the loops are compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Isa {
    Baseline,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Isa {
    /// The widest one this CPU has.
    fn widest() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            if has!("avx512f") && has!("avx512bw") && has!("avx512dq") && has!("avx512vl") {
                return Isa::Avx512;
            }
            if has!("avx2") {
                return Isa::Avx2;
            }
        }
        Isa::Baseline
    }

    /// Every one this CPU has, so that the tests can compare them.
    #[cfg(test)]
    pub(crate) fn supported() -> Vec<Self> {
        let mut all = vec![Isa::Baseline];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                all.push(Isa::Avx2);
            }
            if Isa::widest() == Isa::Avx512 {
                all.push(Isa::Avx512);
            }
        }
        all
    }
}

/// A loop to be compiled once for each instruction set. `run`, and whatever it
/// calls inside its loops, has to be `#[inline(always)]`: a call that is not
/// inlined runs the baseline code.
pub(crate) trait Vectorised {
    fn run(self);
}

/// Runs `kernel` with the widest instructions the CPU has.
pub(crate) fn vectorised(kernel: impl Vectorised) {
    // SAFETY: `widest` names only what the CPU has.
    unsafe { run_on(Isa::widest(), kernel) }
}

/// `vectorised` with AVX2 at most: for a loop that AVX-512 makes slower.
pub(crate) fn vectorised_to_avx2(kernel: impl Vectorised) {
    #[cfg(target_arch = "x86_64")]
    let isa = match Isa::widest() {
        Isa::Avx512 => Isa::Avx2,
        other => other,
    };
    #[cfg(not(target_arch = "x86_64"))]
    let isa = Isa::widest();
    // SAFETY: a CPU with AVX-512 has AVX2.
    unsafe { run_on(isa, kernel) }
}

/// # Safety
/// The CPU has `isa`.
pub(crate) unsafe fn run_on(isa: Isa, kernel: impl Vectorised) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn avx2(kernel: impl Vectorised) {
            kernel.run()
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
        fn avx512(kernel: impl Vectorised) {
            kernel.run()
        }
        match isa {
            // SAFETY: the caller vouches for the CPU.
            Isa::Avx512 => return unsafe { avx512(kernel) },
            // SAFETY: as above.
            Isa::Avx2 => return unsafe { avx2(kernel) },
            Isa::Baseline => {}
        }
    }
    let _ = isa;
    kernel.run()
}

// === Reading ahead ===

/// How far ahead of a sequential read [`prefetch`] is asked for. Without it a
/// sum of more than the caches hold waits for one line after another.
pub(crate) const PREFETCH_BYTES: usize = 4096;

/// Asks for the cache lines that hold `len` elements from `from`. A hint: it
/// reads nothing and changes no result, so any address will do, past the end
/// of a buffer included.
#[inline(always)]
pub(crate) fn prefetch<T>(from: *const T, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let from = from.cast::<i8>();
        for line in (0..len * size_of::<T>()).step_by(64) {
            // SAFETY: a prefetch cannot fault, whatever the address.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(from.wrapping_add(line)) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (from, len);
}

// === Element by element ===

/// `dst[i] = op([src[0][i], src[1][i], ..])`
struct Map<'a, T, const N: usize, F> {
    src: [&'a [T]; N],
    dst: &'a mut [MaybeUninit<T>],
    op: F,
}

impl<T: Copy, const N: usize, F: Fn([T; N]) -> T> Vectorised for Map<'_, T, N, F> {
    #[inline(always)]
    fn run(self) {
        let Map { src, dst, op } = self;
        let src = src.map(|s| &s[..dst.len()]);
        for (i, d) in dst.iter_mut().enumerate() {
            // SAFETY: every operand was just cut to `dst`'s length.
            d.write(op(src.map(|s| unsafe { *s.get_unchecked(i) })));
        }
    }
}

/// Writes `op` of the operands' elements at each of `len` positions to `dst`,
/// on several threads when it is worth it. `ns` is a rough cost of one element.
///
/// # Safety
/// Each operand holds `len` elements and `dst` has room for `len`, overlapping
/// none of them. The operands may be the same buffer.
pub(crate) unsafe fn map_into<T: Copy + Send + Sync, const N: usize>(
    src: [*const T; N],
    dst: *mut T,
    len: usize,
    ns: usize,
    op: impl Fn([T; N]) -> T + Sync + Copy,
) {
    let src = src.map(|p| Shared(p as *mut T));
    let dst = Shared(dst as *mut MaybeUninit<T>);
    par::split_often(len, ns, |r| {
        // An empty tensor's pointers need not be valid to make a slice of.
        if r.is_empty() {
            return;
        }
        // SAFETY: the ranges are inside the buffers and disjoint in `dst`,
        // which nothing else reads or writes.
        let (src, dst) = unsafe {
            (
                src.map(|p| std::slice::from_raw_parts(p.at(r.start) as *const T, r.len())),
                std::slice::from_raw_parts_mut(dst.at(r.start), r.len()),
            )
        };
        vectorised(Map { src, dst, op });
    });
}

/// `data[i] = op(data[i])`
struct MapInPlace<'a, T, F> {
    data: &'a mut [T],
    op: F,
}

impl<T: Copy, F: Fn(T) -> T> Vectorised for MapInPlace<'_, T, F> {
    #[inline(always)]
    fn run(self) {
        for x in self.data {
            *x = (self.op)(*x);
        }
    }
}

/// Replaces each of the `len` elements at `data` by `op` of it, as `map_into`.
///
/// # Safety
/// `data` holds `len` initialised elements that nothing else touches meanwhile.
pub(crate) unsafe fn map_in_place<T: Copy + Send>(
    data: *mut T,
    len: usize,
    ns: usize,
    op: impl Fn(T) -> T + Sync + Copy,
) {
    let data = Shared(data);
    par::split_often(len, ns, |r| {
        if r.is_empty() {
            return;
        }
        // SAFETY: the ranges are inside the buffer and disjoint.
        let data = unsafe { std::slice::from_raw_parts_mut(data.at(r.start), r.len()) };
        vectorised(MapInPlace { data, op });
    });
}

// === Slices along one axis ===

/// `[outer, len, inner]`: the elements before `axis`, along it and after it.
pub(crate) fn axis_extents(shape: &[i64], axis: usize) -> [usize; 3] {
    let product = |dims: &[i64]| dims.iter().map(|&d| d as usize).product();
    [product(&shape[..axis]), shape[axis] as usize, product(&shape[axis + 1..])]
}

/// Writes all of `dst` and hands it back as values.
#[inline(always)]
pub(crate) fn fill<T>(dst: &mut [MaybeUninit<T>], value: impl Fn(usize) -> T) -> &mut [T] {
    for (i, d) in dst.iter_mut().enumerate() {
        d.write(value(i));
    }
    // SAFETY: every element was just written, and `MaybeUninit<T>` has the
    // layout of `T`.
    unsafe { &mut *(dst as *mut [MaybeUninit<T>] as *mut [T]) }
}

/// [`fill`] with `value` of each element of `x`, which is at least as long as
/// `dst`. A loop over the pair runs in vector registers to the end of a short
/// slice; `fill` indexing `x` compiled to one that left the last 64 elements or
/// fewer to scalar code, which is all of a 64-score attention row.
#[inline(always)]
pub(crate) fn fill_from<'d, T: Copy>(dst: &'d mut [MaybeUninit<T>], x: &[T], value: impl Fn(T) -> T) -> &'d mut [T] {
    let x = &x[..dst.len()];
    for (d, &x) in dst.iter_mut().zip(x) {
        d.write(value(x));
    }
    // SAFETY: `x` is as long as `dst`, so every element was just written, and
    // `MaybeUninit<T>` has the layout of `T`.
    unsafe { &mut *(dst as *mut [MaybeUninit<T>] as *mut [T]) }
}

/// An op on one slice of a tensor along an axis, its elements side by side.
pub(crate) trait SliceOp<T, const N: usize>: Copy + Send + Sync {
    /// Fills `dst` from the operands' slices, all of `dst`'s length, and hands
    /// it back (see [`fill`]). `slice` counts the slices in row-major order of
    /// the other axes. Must be `#[inline(always)]`.
    fn apply<'d>(self, slice: usize, src: [&[T]; N], dst: &'d mut [MaybeUninit<T>]) -> &'d mut [T];
}

/// How many neighbouring slices are copied out together when a slice's
/// elements are apart: a cache line of them, fewer when they are long.
fn gathered(len: usize) -> usize {
    ((1 << 16) / len).clamp(1, 16)
}

/// The slices `slices` of row-major `[outer, len, inner]` buffers.
struct Slices<T, const N: usize, Op> {
    src: [Shared<T>; N],
    dst: Shared<T>,
    len: usize,
    inner: usize,
    slices: std::ops::Range<usize>,
    op: Op,
}

impl<T: Copy + Default, const N: usize, Op: SliceOp<T, N>> Vectorised for Slices<T, N, Op> {
    /// Every index below is inside the buffers: `apply_to_slices`'s caller
    /// vouches for that, and no other thread has these slices of `dst`.
    #[inline(always)]
    fn run(self) {
        let Slices { src, dst, len, inner, slices, op } = self;
        if inner == 1 {
            for slice in slices {
                // SAFETY: see above; slice `slice` is the `len` elements here.
                let (src, dst) = unsafe {
                    (
                        src.map(|p| std::slice::from_raw_parts(p.at(slice * len) as *const T, len)),
                        std::slice::from_raw_parts_mut(dst.at(slice * len) as *mut MaybeUninit<T>, len),
                    )
                };
                op.apply(slice, src, dst);
            }
            return;
        }
        // A slice's elements are `inner` apart. Copy a few neighbouring slices
        // into rows of their own, run the op on each, and copy the results
        // back. The op sees what it would see for a contiguous slice.
        let block = gathered(len);
        // Rows are a cache line further apart than they need be: at a multiple
        // of 4 KiB they would all compete for one cache set.
        let pitch = len.next_multiple_of(16) + 16;
        let mut rows: [Vec<T>; N] = std::array::from_fn(|_| vec![T::default(); block * pitch]);
        let mut results = vec![MaybeUninit::<T>::uninit(); block * pitch];
        let mut slice = slices.start;
        while slice < slices.end {
            let (outer, first) = (slice / inner, slice % inner);
            let width = block.min(inner - first).min(slices.end - slice);
            let start = outer * len * inner + first;
            for (rows, src) in rows.iter_mut().zip(src) {
                for k in 0..len {
                    for j in 0..width {
                        // SAFETY: see above.
                        rows[j * pitch + k] = unsafe { *src.at(start + k * inner + j) };
                    }
                }
            }
            for (j, result) in results.chunks_exact_mut(pitch).take(width).enumerate() {
                let src = std::array::from_fn(|n| &rows[n][j * pitch..j * pitch + len]);
                let result = &mut result[..len];
                let at = result.as_ptr().cast::<T>();
                let done = op.apply(slice + j, src, result);
                // What `apply` hands back is the row it was given, as values.
                assert!(std::ptr::eq(done.as_ptr(), at) && done.len() == len);
            }
            for k in 0..len {
                for j in 0..width {
                    // SAFETY: the loop above saw these `len` elements of row
                    // `j` returned as values; for `dst`, see above.
                    unsafe { *dst.at(start + k * inner + j) = results[j * pitch + k].assume_init() };
                }
            }
            slice += width;
        }
    }
}

/// Runs `op` on every slice along the middle axis of row-major
/// `[outer, len, inner]` buffers, sharing the slices among threads. `ns` is a
/// rough cost of one element.
///
/// # Safety
/// Each operand holds `outer * len * inner` elements and `dst` has room for as
/// many, overlapping none of them. `op` fills every slice it is given.
pub(crate) unsafe fn apply_to_slices<T: Copy + Default + Send + Sync, const N: usize>(
    src: [*const T; N],
    dst: *mut T,
    [outer, len, inner]: [usize; 3],
    ns: usize,
    op: impl SliceOp<T, N>,
) {
    if len == 0 {
        return;
    }
    let src = src.map(|p| Shared(p as *mut T));
    let dst = Shared(dst);
    par::split_often(outer * inner, ns.saturating_mul(len), |slices| {
        if !slices.is_empty() {
            vectorised(Slices { src, dst, len, inner, slices, op });
        }
    });
}

// === softmax ===

/// The f32 reductions below keep this many running values. Element `k` of a
/// slice always goes to value `k % LANES`, and they are combined in one fixed
/// order, so a result has the same bits however wide the registers are.
const LANES: usize = 16;

/// The largest of `x`, `-inf` for none. NaNs are passed over.
#[inline(always)]
fn max_f32(x: &[f32]) -> f32 {
    let larger = |m: f32, v: f32| if v > m { v } else { m };
    let mut lanes = [f32::NEG_INFINITY; LANES];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for chunk in chunks {
        for (m, &v) in lanes.iter_mut().zip(chunk) {
            *m = larger(*m, v);
        }
    }
    for (m, &v) in lanes.iter_mut().zip(tail) {
        *m = larger(*m, v);
    }
    lanes.into_iter().fold(f32::NEG_INFINITY, larger)
}

/// The sum of `term` of each element of `x`.
#[inline(always)]
fn sum_f32(x: &[f32], term: impl Fn(f32) -> f32) -> f32 {
    let mut lanes = [0.0_f32; LANES];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for chunk in chunks {
        for (sum, &v) in lanes.iter_mut().zip(chunk) {
            *sum += term(v);
        }
    }
    for (sum, &v) in lanes.iter_mut().zip(tail) {
        *sum += term(v);
    }
    let mut n = LANES;
    while n > 1 {
        n /= 2;
        for i in 0..n {
            lanes[i] += lanes[i + n];
        }
    }
    lanes[0]
}

/// `softmax(x)` of one slice.
#[inline(always)]
pub(crate) fn softmax_f32<'d>(x: &[f32], out: &'d mut [MaybeUninit<f32>]) -> &'d mut [f32] {
    let x = &x[..out.len()];
    let max = max_f32(x);
    // Shifted by the maximum, so that no exp overflows.
    let out = fill_from(out, x, |v| exp_f32(v - max));
    let sum = sum_f32(out, |e| e);
    for v in out.iter_mut() {
        *v /= sum;
    }
    out
}

// === softmax across an outer axis ===

/// The most slices [`SoftmaxColumns`] takes side by side, two of the widest
/// registers, and the fewest it is worth it for, one.
const COLUMNS: usize = 32;
const FEWEST_COLUMNS: usize = LANES;

/// [`softmax_f32`] of the slices `slices` along the middle axis of row-major
/// `[outer, len, inner]`, neighbouring slices side by side: their elements are
/// copied out as they lie, a row of the block at a time, and each step of the
/// softmax is then a row operation. Every slice goes through the additions of
/// [`softmax_f32`] in the same order.
struct SoftmaxColumns {
    src: Shared<f32>,
    dst: Shared<f32>,
    len: usize,
    inner: usize,
    slices: std::ops::Range<usize>,
}

/// The slices [`SoftmaxColumns`] copies out at once: at most 65536 elements,
/// as for [`gathered`].
fn columns(len: usize) -> usize {
    ((1 << 16) / len).min(COLUMNS)
}

impl Vectorised for SoftmaxColumns {
    #[inline(always)]
    fn run(self) {
        let SoftmaxColumns { src, dst, len, inner, slices } = self;
        let most = columns(len);
        let mut block = vec![0.0_f32; len * most];
        let (mut slice, end) = (slices.start, slices.end);
        while slice < end {
            let (outer, first) = (slice / inner, slice % inner);
            let width = most.min(inner - first).min(end - slice);
            let start = outer * len * inner + first;
            // SAFETY (here and below): `softmax_slices`'s caller vouches for
            // the buffers, and no other thread has these slices of `dst`.
            let row = |k: usize| unsafe { std::slice::from_raw_parts(src.at(start + k * inner) as *const f32, width) };
            let mut max = [f32::NEG_INFINITY; COLUMNS];
            let max = &mut max[..width];
            for (k, kept) in block.chunks_exact_mut(width).take(len).enumerate() {
                for ((kept, m), &v) in kept.iter_mut().zip(max.iter_mut()).zip(row(k)) {
                    *kept = v;
                    *m = if v > *m { v } else { *m };
                }
            }
            let mut lanes = [[0.0_f32; COLUMNS]; LANES];
            for (k, shifted) in block.chunks_exact_mut(width).take(len).enumerate() {
                let sums = &mut lanes[k % LANES][..width];
                for ((e, sum), &m) in shifted.iter_mut().zip(sums).zip(max.iter()) {
                    *e = exp_f32(*e - m);
                    *sum += *e;
                }
            }
            let mut n = LANES;
            while n > 1 {
                n /= 2;
                let (low, high) = lanes.split_at_mut(n);
                for (low, high) in low.iter_mut().zip(high.iter()) {
                    for (a, &b) in low[..width].iter_mut().zip(&high[..width]) {
                        *a += b;
                    }
                }
            }
            let sum = &lanes[0][..width];
            for (k, shifted) in block.chunks_exact(width).take(len).enumerate() {
                let out = unsafe { std::slice::from_raw_parts_mut(dst.at(start + k * inner).cast::<MaybeUninit<f32>>(), width) };
                for ((out, &e), &sum) in out.iter_mut().zip(shifted).zip(sum) {
                    out.write(e / sum);
                }
            }
            // A sum is NaN only if the slice held a NaN, or nothing above
            // -inf. Which NaN the additions keep depends on how the compiler
            // ordered their operands, so such a slice is done again exactly as
            // a contiguous one is.
            for (j, sum) in sum.iter().enumerate() {
                if sum.is_nan() {
                    let x: Vec<f32> = (0..len).map(|k| row(k)[j]).collect();
                    let mut out = vec![MaybeUninit::uninit(); len];
                    for (k, &v) in softmax_f32(&x, &mut out).iter().enumerate() {
                        // SAFETY: as above.
                        unsafe { *dst.at(start + k * inner + j) = v };
                    }
                }
            }
            slice += width;
        }
    }
}

/// f32 softmax along the middle axis of row-major `[outer, len, inner]`
/// buffers, sharing the slices among threads. `ns` is a rough cost of one
/// element.
///
/// # Safety
/// As for [`apply_to_slices`].
pub(crate) unsafe fn softmax_slices(src: *const f32, dst: *mut f32, [outer, len, inner]: [usize; 3], ns: usize) {
    if len == 0 || inner < FEWEST_COLUMNS || columns(len) < FEWEST_COLUMNS {
        // SAFETY: the caller's contract.
        return unsafe { apply_to_slices([src], dst, [outer, len, inner], ns, Softmax) };
    }
    let (src, dst) = (Shared(src as *mut f32), Shared(dst));
    par::split_often(outer * inner, ns.saturating_mul(len), |slices| {
        if !slices.is_empty() {
            vectorised(SoftmaxColumns { src, dst, len, inner, slices });
        }
    });
}

/// `log(softmax(x))` of one slice.
#[derive(Clone, Copy)]
pub(crate) struct LogSoftmax;

impl SliceOp<f32, 1> for LogSoftmax {
    #[inline(always)]
    fn apply<'d>(self, _: usize, [x]: [&[f32]; 1], out: &'d mut [MaybeUninit<f32>]) -> &'d mut [f32] {
        let x = &x[..out.len()];
        let max = max_f32(x);
        let log_sum = sum_f32(x, |v| exp_f32(v - max)).ln() + max;
        fill(out, |i| x[i] - log_sum)
    }
}

impl SliceOp<f64, 1> for LogSoftmax {
    #[inline(always)]
    fn apply<'d>(self, _: usize, [x]: [&[f64]; 1], out: &'d mut [MaybeUninit<f64>]) -> &'d mut [f64] {
        let x = &x[..out.len()];
        let max = x.iter().fold(f64::NEG_INFINITY, |m, &v| if v > m { v } else { m });
        // The NaN of a score and that of inf - inf differ, and left to the
        // compiler which one the sum keeps changes with the code around it.
        // It is written out as the release build had it: the last of the
        // whole groups of four, the first after them.
        let (fours, rest) = x.split_at(x.len() & !3);
        let sum = fours.iter().fold(0.0, |sum: f64, &v| exp_f64(v - max).plus(sum));
        let sum = rest.iter().fold(sum, |sum, &v| sum.plus(exp_f64(v - max)));
        let log_sum = sum.ln() + max;
        fill(out, |i| x[i] - log_sum)
    }
}

/// `softmax(x)` of one slice.
#[derive(Clone, Copy)]
pub(crate) struct Softmax;

impl SliceOp<f32, 1> for Softmax {
    #[inline(always)]
    fn apply<'d>(self, _: usize, [x]: [&[f32]; 1], out: &'d mut [MaybeUninit<f32>]) -> &'d mut [f32] {
        softmax_f32(x, out)
    }
}

impl SliceOp<f64, 1> for Softmax {
    #[inline(always)]
    fn apply<'d>(self, _: usize, [x]: [&[f64]; 1], out: &'d mut [MaybeUninit<f64>]) -> &'d mut [f64] {
        let x = &x[..out.len()];
        let max = x.iter().fold(f64::NEG_INFINITY, |m, &v| if v > m { v } else { m });
        let out = fill(out, |i| exp_f64(x[i] - max));
        let sum = out.iter().fold(0.0, |sum, &e| sum + e);
        for v in out.iter_mut() {
            *v /= sum;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distance from `got` to the exact value `want`, in units of the last
    /// place of an f32 as large as `want`.
    fn ulps(got: f32, want: f64) -> f64 {
        if want.is_nan() {
            return if got.is_nan() { 0.0 } else { f64::INFINITY };
        }
        let rounded = want as f32;
        if rounded.is_infinite() || got.is_infinite() {
            return if rounded == got { 0.0 } else { f64::INFINITY };
        }
        let exponent = if want == 0.0 {
            -126
        } else {
            ((want.abs().to_bits() >> 52) as i32 - 1023).max(-126)
        };
        (f64::from(got) - want).abs() / 2.0_f64.powi(exponent - 23)
    }

    /// Values at which something changes: the ends of the ranges, the edges of
    /// each branch and of the denormals.
    fn edges() -> Vec<f32> {
        let mut at = vec![
            0.0,
            f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            f32::EPSILON,
            std::f32::consts::LN_2 / 2.0,
            std::f32::consts::LN_2,
            TANH_SPLIT,
            1.0,
            // tanh rounds to 1 from about here.
            9.010_913,
            // exp: the last finite result, the last normal one, the last
            // non-zero one, and the clamps.
            88.722_84,
            87.336_55,
            103.972_08,
            EXP_MAX,
            -EXP_MIN,
            1e10,
            f32::MAX,
            f32::INFINITY,
        ];
        at.extend((1..=150).map(|k| k as f32 * std::f32::consts::LN_2));
        at.extend((1..=150).map(|k| (k as f32 - 0.5) * std::f32::consts::LN_2));
        let mut out = Vec::new();
        for x in at {
            for offset in -3_i32..=3 {
                let y = f32::from_bits(x.to_bits().wrapping_add(offset as u32));
                out.extend([y, -y]);
            }
        }
        out.extend([f32::NAN, -f32::NAN, f32::from_bits(0x7f80_0001)]);
        out
    }

    /// The edges, and bit patterns spread evenly over all of f32.
    fn samples(step: usize) -> impl Iterator<Item = f32> {
        edges().into_iter().chain((0..=u32::MAX).step_by(step).map(f32::from_bits))
    }

    fn worst(xs: impl Iterator<Item = f32>, f: impl Fn(f32) -> f32, exact: impl Fn(f64) -> f64) -> (f64, f32) {
        xs.map(|x| (ulps(f(x), exact(f64::from(x))), x))
            .fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
    }

    #[test]
    fn exp_is_within_one_ulp() {
        let (error, x) = worst(samples(4099), exp_f32, f64::exp);
        assert!(error <= 1.0, "exp({x:e}) is {error} ulp off");
    }

    #[test]
    fn tanh_is_within_1_34_ulp() {
        let (error, x) = worst(samples(4099), tanh_f32, f64::tanh);
        assert!(error <= 1.34, "tanh({x:e}) is {error} ulp off");
    }

    /// Every f32, on every core. Takes a few minutes:
    /// `cargo test --release -p nsl-runtime --lib exp_and_tanh_over_all -- --ignored --nocapture`
    #[test]
    #[ignore = "diagnostic: exhaustive sweep of all 2^32 f32 inputs, minutes of CPU; run by hand after changing exp_f32 or tanh_f32"]
    fn exp_and_tanh_over_all_of_f32() {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()) as u64;
        let over_all = |f: fn(f32) -> f32, exact: fn(f64) -> f64| {
            std::thread::scope(|s| {
                let parts: Vec<_> = (0..threads)
                    .map(|t| {
                        let bits = (t << 32) / threads..((t + 1) << 32) / threads;
                        s.spawn(move || worst(bits.map(|b| f32::from_bits(b as u32)), f, exact))
                    })
                    .collect();
                parts.into_iter().map(|p| p.join().unwrap()).fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
            })
        };
        let (error, x) = over_all(exp_f32, f64::exp);
        println!("exp: at most {error} ulp, at {x:e}");
        assert!(error <= 1.0);
        let (error, x) = over_all(tanh_f32, f64::tanh);
        println!("tanh: at most {error} ulp, at {x:e}");
        assert!(error <= 1.34);
    }

    #[test]
    fn the_limits_are_exact() {
        for x in [f32::NEG_INFINITY, -f32::MAX, -1e10, -104.0, -103.98] {
            assert_eq!(exp_f32(x).to_bits(), 0, "exp({x:e})");
        }
        // The bound is the last input with a zero.
        assert_eq!(exp_f32(EXP_ZERO).to_bits(), 0);
        assert_eq!(exp_f32(f32::from_bits(EXP_ZERO.to_bits() - 1)).to_bits(), 1);
        for x in [f32::INFINITY, f32::MAX, 1e10, 89.0, 88.722_84] {
            assert_eq!(exp_f32(x), f32::INFINITY, "exp({x:e})");
        }
        for x in [0.0, -0.0, f32::from_bits(1), -f32::MIN_POSITIVE] {
            assert_eq!(exp_f32(x), 1.0, "exp({x:e})");
        }
        for x in [9.1, 100.0, f32::MAX, f32::INFINITY] {
            assert_eq!((tanh_f32(x), tanh_f32(-x)), (1.0, -1.0), "tanh(±{x:e})");
        }
        // tanh is odd and the identity near zero, the sign of zero included.
        for x in [0.0, f32::from_bits(1), 1e-40, f32::MIN_POSITIVE, 1e-20] {
            assert_eq!(tanh_f32(x).to_bits(), x.to_bits(), "tanh({x:e})");
            assert_eq!(tanh_f32(-x).to_bits(), (-x).to_bits(), "tanh(-{x:e})");
        }
        assert!(exp_f32(f32::NAN).is_nan() && tanh_f32(f32::NAN).is_nan() && sigmoid_f32(f32::NAN).is_nan());
        assert_eq!(sigmoid_f32(0.0), 0.5);
        assert_eq!((sigmoid_f32(f32::NEG_INFINITY), sigmoid_f32(f32::INFINITY)), (0.0, 1.0));
    }

    /// The loop of each instruction set against the function on one value at a
    /// time, at lengths that end in every kind of tail.
    #[test]
    fn every_instruction_set_has_the_bits_of_the_scalar_function() {
        let xs: Vec<f32> = samples(100_003).collect();
        type Op = fn(f32) -> f32;
        let fs: [(&str, Op); 3] = [("exp", exp_f32), ("tanh", tanh_f32), ("sigmoid", sigmoid_f32)];
        for isa in Isa::supported() {
            for len in (0..=40).chain([1000, xs.len()]) {
                let x = &xs[..len];
                let run = |dst: &mut [MaybeUninit<f32>], which: usize| {
                    // SAFETY: the CPU has every ISA of `supported`. One op per
                    // arm, so that each is inlined into a loop of its own.
                    unsafe {
                        match which {
                            0 => run_on(isa, Map { src: [x], dst, op: |[x]: [f32; 1]| exp_f32(x) }),
                            1 => run_on(isa, Map { src: [x], dst, op: |[x]: [f32; 1]| tanh_f32(x) }),
                            _ => run_on(isa, Map { src: [x], dst, op: |[x]: [f32; 1]| sigmoid_f32(x) }),
                        }
                    }
                };
                for (which, (name, f)) in fs.iter().enumerate() {
                    let mut got = vec![MaybeUninit::new(0.0_f32); len];
                    run(&mut got, which);
                    for (i, (&x, got)) in x.iter().zip(&got).enumerate() {
                        // SAFETY: initialised above and then by the loop.
                        let got = unsafe { got.assume_init() };
                        assert_eq!(got.to_bits(), f(x).to_bits(), "{isa:?} {name}({x:e}) at {i} of {len}");
                    }
                }
            }
        }
    }

    /// One slice, computed with the given instructions.
    struct OneSlice<'a, T, Op> {
        x: &'a [T],
        out: &'a mut [MaybeUninit<T>],
        op: Op,
    }

    impl<T: Copy, Op: SliceOp<T, 1>> Vectorised for OneSlice<'_, T, Op> {
        #[inline(always)]
        fn run(self) {
            self.op.apply(0, [self.x], self.out);
        }
    }

    fn slice_bits(isa: Isa, x: &[f32], op: impl SliceOp<f32, 1>) -> Vec<u32> {
        let mut out = vec![MaybeUninit::new(0.0_f32); x.len()];
        // SAFETY: the CPU has every ISA of `supported`.
        unsafe { run_on(isa, OneSlice { x, out: &mut out, op }) };
        // SAFETY: initialised above.
        out.iter().map(|v| unsafe { v.assume_init() }.to_bits()).collect()
    }

    #[test]
    fn every_instruction_set_has_the_same_softmax() {
        for len in (1..=40).chain([100, 1001]) {
            let mut x: Vec<f32> = (0..len).map(|i| ((i * 7919) % 2003) as f32 / 100.0 - 10.0).collect();
            for special in [None, Some(f32::NAN), Some(f32::INFINITY), Some(f32::NEG_INFINITY)] {
                if let Some(v) = special {
                    x[len / 2] = v;
                }
                let want = (slice_bits(Isa::Baseline, &x, Softmax), slice_bits(Isa::Baseline, &x, LogSoftmax));
                for isa in Isa::supported() {
                    let got = (slice_bits(isa, &x, Softmax), slice_bits(isa, &x, LogSoftmax));
                    assert_eq!(got, want, "{isa:?}, {len} elements, {special:?}");
                }
            }
        }
    }

    #[test]
    fn softmax_of_extreme_slices() {
        let run = |x: &[f32], op: Softmax| -> Vec<f32> {
            slice_bits(Isa::widest(), x, op).into_iter().map(f32::from_bits).collect()
        };
        // All -inf, or an inf: there is no maximum to shift by.
        assert!(run(&[f32::NEG_INFINITY; 3], Softmax).iter().all(|v| v.is_nan()));
        assert!(run(&[1.0, f32::INFINITY], Softmax).iter().all(|v| v.is_nan()));
        // A -inf among finite values is a probability of zero.
        assert_eq!(run(&[0.0, f32::NEG_INFINITY, 0.0], Softmax), [0.5, 0.0, 0.5]);
        // Far from zero, and denormal.
        assert_eq!(run(&[1e30, 1e30], Softmax), [0.5, 0.5]);
        assert_eq!(run(&[1e-44, -1e-44], Softmax), [0.5, 0.5]);
    }

    /// Slices whose elements are apart are copied out, a few at a time and a
    /// thread's share at a time, and give what each gives on its own.
    #[test]
    fn a_slice_has_the_same_bits_wherever_its_elements_are() {
        // Fewer and more neighbours than are copied together, lengths around
        // the reductions' 16, long enough to copy fewer than 16, and enough
        // work for several threads.
        for [outer, len, inner] in [[1, 1, 1], [3, 5, 1], [2, 17, 3], [2, 33, 40], [1, 9000, 19], [700, 48, 21]] {
            let n = outer * len * inner;
            let x: Vec<f32> = (0..n).map(|i| ((i * 7919) % 20011) as f32 / 1000.0 - 10.0).collect();
            fn check(x: &[f32], [outer, len, inner]: [usize; 3], name: &str, op: impl SliceOp<f32, 1>) {
                let mut out = vec![0.0_f32; x.len()];
                // SAFETY: both hold `outer * len * inner` elements.
                unsafe { apply_to_slices([x.as_ptr()], out.as_mut_ptr(), [outer, len, inner], 2, op) };
                for o in (0..outer).step_by(1 + outer / 7) {
                    for i in 0..inner {
                        let at = |k: usize| (o * len + k) * inner + i;
                        let alone: Vec<f32> = (0..len).map(|k| x[at(k)]).collect();
                        let got: Vec<u32> = (0..len).map(|k| out[at(k)].to_bits()).collect();
                        assert_eq!(
                            got,
                            slice_bits(Isa::Baseline, &alone, op),
                            "{name} [{outer}, {len}, {inner}] slice {o}, {i}"
                        );
                    }
                }
            }
            check(&x, [outer, len, inner], "softmax", Softmax);
            check(&x, [outer, len, inner], "log_softmax", LogSoftmax);
        }
    }

    /// Softmax across an outer axis takes neighbouring slices side by side and
    /// gives, on every instruction set and however the slices are shared, what
    /// each slice gives on its own.
    #[test]
    fn softmax_side_by_side_has_the_bits_of_each_slice_alone() {
        for [outer, len, inner] in [[1, 1, 16], [2, 5, 17], [3, 17, 40], [2, 300, 33], [1, 2000, 70], [1, 4097, 16], [300, 48, 21]] {
            let n = outer * len * inner;
            let mut x: Vec<f32> = (0..n).map(|i| ((i * 7919) % 20011) as f32 / 1000.0 - 10.0).collect();
            // Columns with one NaN, with two, with a NaN and both infinities,
            // of -inf only, and with a -0.0.
            for o in 0..outer {
                let mut set = |i: usize, k: usize, v: f32| x[(o * len + k % len) * inner + i] = v;
                set(2, len / 2, f32::from_bits(0x7fc0_0001));
                set(5, 1, f32::from_bits(0x7fc0_0002));
                set(5, len / 2, f32::from_bits(0xffc0_0003));
                set(9, 0, f32::INFINITY);
                set(9, len / 3, f32::NEG_INFINITY);
                set(9, len - 1, f32::from_bits(0x7fc0_0004));
                for k in 0..len {
                    set(11, k, f32::NEG_INFINITY);
                }
                set(13, len - 1, -0.0);
            }
            // Which of two NaNs comes out of an addition depends on the order
            // the compiler gives its operands, which differs between
            // instruction sets: there only the NaN is asked for.
            let check = |got: &[f32], isa: Isa| {
                for o in 0..outer {
                    for i in 0..inner {
                        let at = |k: usize| (o * len + k) * inner + i;
                        let alone: Vec<f32> = (0..len).map(|k| x[at(k)]).collect();
                        for (k, want) in slice_bits(isa, &alone, Softmax).into_iter().enumerate() {
                            let got = got[at(k)];
                            let either = (i == 5 || i == 9) && got.is_nan() && f32::from_bits(want).is_nan();
                            assert!(got.to_bits() == want || either, "{isa:?}, [{outer}, {len}, {inner}] at {o}, {k}, {i}");
                        }
                    }
                }
            };
            let mut out = vec![0.0_f32; n];
            // SAFETY: both hold `outer * len * inner` elements.
            unsafe { softmax_slices(x.as_ptr(), out.as_mut_ptr(), [outer, len, inner], 2) };
            check(&out, Isa::widest());
            if columns(len) < FEWEST_COLUMNS {
                continue;
            }
            for isa in Isa::supported() {
                let mut out = vec![0.0_f32; n];
                // Shares that start in the middle of a row of slices.
                let mid = outer * inner / 2 + 3;
                for slices in [0..mid, mid..outer * inner] {
                    let kernel = SoftmaxColumns {
                        src: Shared(x.as_ptr() as *mut f32),
                        dst: Shared(out.as_mut_ptr()),
                        len,
                        inner,
                        slices,
                    };
                    // SAFETY: `supported` names only what the CPU has, and the
                    // buffers hold every slice.
                    unsafe { run_on(isa, kernel) };
                }
                check(&out, isa);
            }
        }
    }

    /// Whether running `f` underflowed, by the CPU's sticky flag. That is what
    /// takes the assist.
    #[cfg(target_arch = "x86_64")]
    fn underflows(f: impl FnOnce()) -> bool {
        use std::arch::asm;
        let (mut before, mut after) = (0_u32, 0_u32);
        // SAFETY: MXCSR is stored to and loaded from a local u32. Only its
        // exception flags, the low six bits, are cleared.
        unsafe {
            asm!("stmxcsr [{}]", in(reg) &mut before, options(nostack));
            let clear = before & !0x3f;
            asm!("ldmxcsr [{}]", in(reg) &clear, options(nostack));
        }
        f();
        // SAFETY: as above.
        unsafe { asm!("stmxcsr [{}]", in(reg) &mut after, options(nostack)) };
        after & 0x10 != 0
    }

    /// An exp whose result is zero computes it without underflowing, on every
    /// instruction set, and so do softmax and log_softmax of masked scores.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn an_exp_of_zero_underflows_nowhere() {
        use std::hint::black_box;
        // The flag is seen when there is something to see: e^-100 is denormal.
        assert!(underflows(|| {
            black_box(exp_f32(black_box(-100.0)));
        }));
        for isa in Isa::supported() {
            for x in [EXP_ZERO, -104.0, -1e9, -f32::MAX, f32::NEG_INFINITY] {
                let xs = [x; 35];
                let mut out = [MaybeUninit::new(1.0_f32); 35];
                let op = |[x]: [f32; 1]| exp_f32(x);
                assert!(!underflows(|| {
                    // SAFETY: the CPU has every ISA of `supported`.
                    unsafe { run_on(isa, Map { src: [black_box(&xs[..])], dst: &mut out, op }) };
                    black_box(&out);
                }), "{isa:?} exp({x:e})");
                // SAFETY: initialised above.
                assert!(out.iter().all(|v| unsafe { v.assume_init() }.to_bits() == 0), "{isa:?} exp({x:e})");
            }
            // A causal mask's row of scores.
            let row: Vec<f32> = (0..64).map(|i| if i < 20 { i as f32 / 10.0 } else { -1e9 }).collect();
            assert!(!underflows(|| {
                black_box(slice_bits(isa, black_box(&row), Softmax));
                black_box(slice_bits(isa, black_box(&row), LogSoftmax));
            }), "{isa:?} f32");
            let row: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
            assert!(!underflows(|| {
                let mut out = vec![MaybeUninit::new(0.0_f64); row.len()];
                // SAFETY: the CPU has every ISA of `supported`.
                unsafe {
                    run_on(isa, OneSlice { x: black_box(&row), out: &mut out, op: Softmax });
                    black_box(&out);
                    run_on(isa, OneSlice { x: black_box(&row), out: &mut out, op: LogSoftmax });
                    black_box(&out);
                }
            }), "{isa:?} f64");
        }
        for x in [EXP_ZERO_F64, -1e9, f64::MIN, f64::NEG_INFINITY] {
            assert!(!underflows(|| {
                black_box(exp_f64(black_box(x)));
            }), "exp_f64({x:e})");
        }
    }

    /// `exp_f64` is libm's `exp`, around its bound and everywhere else.
    #[test]
    fn exp_f64_has_the_bits_of_libm() {
        let at = EXP_ZERO_F64.to_bits();
        let near = (at - 4096..at + 4096).map(f64::from_bits);
        let spread = (0..=u64::MAX).step_by(18_446_744_073_709).map(f64::from_bits);
        let edges = [0.0, -0.0, 1.0, -708.4, -745.0, -746.0, -1e9, 709.8, 1e9, f64::MIN, f64::MAX];
        let special = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN, f64::from_bits(1)];
        for x in near.chain(spread).chain(edges).chain(special) {
            let want = std::hint::black_box(x).exp();
            assert_eq!(exp_f64(x).to_bits(), want.to_bits(), "exp({x:e})");
        }
        // The bound is the last input with a zero.
        assert_eq!(exp_f64(f64::from_bits(at - 1)).to_bits(), 1);
    }

    #[test]
    fn empty_extents_touch_nothing() {
        for extents in [[0, 4, 1], [4, 0, 1], [4, 0, 3], [2, 3, 0]] {
            let (x, mut out) = ([0.0_f32; 0], [0.0_f32; 0]);
            // SAFETY: there are no elements.
            unsafe { apply_to_slices([x.as_ptr()], out.as_mut_ptr(), extents, 2, Softmax) };
            // SAFETY: as above.
            unsafe { map_into([std::ptr::null::<f32>()], std::ptr::null_mut(), 0, 1, |[x]: [f32; 1]| x) };
            // SAFETY: as above.
            unsafe { map_in_place(std::ptr::null_mut::<f32>(), 0, 1, |x| x) };
        }
    }
}
