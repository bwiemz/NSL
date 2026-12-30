//! The loops behind `+ - * /`, negation, the scalar ops, their in-place forms
//! and `bias_add`.
//!
//! Each element takes one IEEE operation (two separately rounded ones for
//! `m += s * g`), so the bits depend on neither the vector width nor the
//! number of threads. The loops are therefore compiled for AVX2 and AVX-512
//! too, picked at run time, and a large buffer is shared among threads. rustc
//! does not fuse a multiply and an add into one rounding by itself, so the
//! wider instruction sets cannot change a result. The one thing that could
//! differ is which NaN survives when two meet, which [`Float`] pins down.

use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ops::Range;

use crate::memory::checked_alloc;
use crate::par::{self, Shared};
use crate::tensor::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, NslTensor, DTYPE_BF16,
    DTYPE_F32, DTYPE_FP16,
};

/// Elements costed together by [`split`]: a vectorised element takes less
/// than the nanosecond `par::split` counts in.
pub(crate) const BLOCK: usize = 1024;

/// Rough cost in ns of `BLOCK` f32 or f64 elements, which decides when threads
/// are worth it: from about 400,000 elements, or 40,000 in a run of kernels
/// (`par::split_often`).
pub(crate) const CHEAP: usize = BLOCK / 2;
/// The same for f16 and bf16, which are converted on the way in and out.
pub(crate) const HALF: usize = BLOCK * 4;

/// `par::split` over `len` elements, `cost` ns per `BLOCK` of them.
///
/// Threads get whole blocks of `BLOCK`, so an element keeps its place in the
/// vectorised loop however many they are. Where two NaNs meet, which one an
/// operation keeps can depend on that place.
///
/// `f` is a trait object so that there is one copy of the code that starts
/// threads, not one for each op and dtype (some 4 KB apiece).
pub(crate) fn split(len: usize, cost: usize, f: &(dyn Fn(Range<usize>) + Sync)) {
    // An empty buffer's pointer may be null (a DLPack import of an empty
    // array), and the kernels make slices of what they are given.
    if len == 0 {
        return;
    }
    // One block is not shared, and a few elements are not charged for a whole
    // one: `split_often` would count them towards a run of kernels.
    if len <= BLOCK {
        return f(0..len);
    }
    par::split_often(len.div_ceil(BLOCK), cost, |blocks| {
        f(blocks.start * BLOCK..len.min(blocks.end * BLOCK));
    });
}

/// The four operators, with `+` and `*` keeping the first operand's NaN when
/// both operands are one.
///
/// The compiler swaps the operands of those two in some copies of a loop and
/// not in others, and x86 keeps the first one's NaN: which sign and payload
/// came out would depend on where an element fell in its buffer.
///
/// Passed by name (`Float::plus`), every caller shares one copy of each loop.
pub(crate) trait Float: Copy {
    fn plus(self, rhs: Self) -> Self;
    fn minus(self, rhs: Self) -> Self;
    fn times(self, rhs: Self) -> Self;
    fn over(self, rhs: Self) -> Self;
}

macro_rules! float {
    ($t:ty) => {
        impl Float for $t {
            #[inline(always)]
            fn plus(self, rhs: Self) -> Self {
                self + if self.is_nan() { self } else { rhs }
            }

            #[inline(always)]
            fn minus(self, rhs: Self) -> Self {
                self - rhs
            }

            #[inline(always)]
            fn times(self, rhs: Self) -> Self {
                self * if self.is_nan() { self } else { rhs }
            }

            #[inline(always)]
            fn over(self, rhs: Self) -> Self {
                self / rhs
            }
        }
    };
}

float!(f32);
float!(f64);

/// A loop that is compiled once per instruction set.
pub(crate) trait Kernel {
    /// Must be `#[inline(always)]`: otherwise the wider copies of the caller
    /// would only call the baseline one.
    fn run(self);
}

/// Runs `kernel` with the widest vectors this CPU has.
#[inline]
pub(crate) fn widest(kernel: impl Kernel) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f")]
        unsafe fn avx512(kernel: impl Kernel) {
            kernel.run()
        }
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(kernel: impl Kernel) {
            kernel.run()
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has the feature this copy was compiled for.
            return unsafe { avx512(kernel) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: as above.
            return unsafe { avx2(kernel) };
        }
    }
    kernel.run()
}

// === One run of elements, on the calling thread ===

/// `out[i] = op(a[i], b[i])` for `i < len`.
///
/// # Safety
/// `a` and `b` can be read and `out` written for `len` elements, and `out`
/// overlaps neither input. `out` need not be initialised.
#[inline(always)]
pub(crate) unsafe fn zip_run<T: Copy>(a: *const T, b: *const T, out: *mut T, len: usize, op: impl Fn(T, T) -> T) {
    // SAFETY: the caller's contract. Slices tell the compiler that `out` is
    // separate from the inputs, so that it need not check before vectorising.
    let (a, b, out) = unsafe {
        (
            std::slice::from_raw_parts(a, len),
            std::slice::from_raw_parts(b, len),
            std::slice::from_raw_parts_mut(out.cast::<MaybeUninit<T>>(), len),
        )
    };
    for ((out, &x), &y) in out.iter_mut().zip(a).zip(b) {
        out.write(op(x, y));
    }
}

/// `out[i] = op(a[i])` for `i < len`.
///
/// # Safety
/// As for [`zip_run`].
#[inline(always)]
pub(crate) unsafe fn map_run<T: Copy, U>(a: *const T, out: *mut U, len: usize, op: impl Fn(T) -> U) {
    // SAFETY: the caller's contract.
    let (a, out) = unsafe {
        (
            std::slice::from_raw_parts(a, len),
            std::slice::from_raw_parts_mut(out.cast::<MaybeUninit<U>>(), len),
        )
    };
    for (out, &x) in out.iter_mut().zip(a) {
        out.write(op(x));
    }
}

/// Elements of a row that [`fold_rows`] turns into lanes at once.
const ROW_TURN: usize = 8;

/// `acc[l] = step(l, acc[l], rows[l][j])` for every `j` in order, the `L` rows
/// side by side. Each row's steps are a chain, one waiting for the one before;
/// the rows are turned first, so that one vector operation takes a step of
/// every chain: read row by row, each element needs a load of its own.
///
/// The rows are of one length. What `step` does with two NaNs must not be left
/// to an operator: the compiler orders the operands of a vector operation as
/// it likes.
#[inline(always)]
pub(crate) fn fold_rows<T: Copy, A: Copy, const L: usize>(
    rows: [&[T]; L],
    acc: &mut [A; L],
    step: impl Fn(usize, A, T) -> A,
) {
    // Plain loops: `array::map` may not be inlined, and then it runs without
    // the instructions the caller's loop is compiled for.
    let n = rows.first().map_or(0, |row| row.len());
    let turns = if L > 1 { n / ROW_TURN } else { 0 };
    if turns > 0 {
        let mut chunked = [rows[0].as_chunks::<ROW_TURN>().0; L];
        for (chunked, row) in chunked.iter_mut().zip(&rows) {
            *chunked = &row.as_chunks::<ROW_TURN>().0[..turns];
        }
        for turn in 0..turns {
            let mut turned = [[rows[0][0]; L]; ROW_TURN];
            for (l, row) in chunked.iter().enumerate() {
                let next = &row[turn];
                for (i, across) in turned.iter_mut().enumerate() {
                    across[l] = next[i];
                }
            }
            for across in &turned {
                for (l, (acc, &v)) in acc.iter_mut().zip(across).enumerate() {
                    *acc = step(l, *acc, v);
                }
            }
        }
    }
    for j in turns * ROW_TURN..n {
        for (l, (acc, row)) in acc.iter_mut().zip(&rows).enumerate() {
            *acc = step(l, *acc, row[j]);
        }
    }
}

// === Whole buffers ===

struct Zip<T, F> {
    a: *const T,
    b: *const T,
    out: *mut T,
    len: usize,
    op: F,
}

impl<T: Copy, F: Fn(T, T) -> T> Kernel for Zip<T, F> {
    #[inline(always)]
    fn run(self) {
        // SAFETY: `zip` hands each thread its own part of its operands.
        unsafe { zip_run(self.a, self.b, self.out, self.len, self.op) }
    }
}

struct Map<T, U, F> {
    a: *const T,
    out: *mut U,
    len: usize,
    op: F,
}

impl<T: Copy, U, F: Fn(T) -> U> Kernel for Map<T, U, F> {
    #[inline(always)]
    fn run(self) {
        // SAFETY: `map` hands each thread its own part of its operands.
        unsafe { map_run(self.a, self.out, self.len, self.op) }
    }
}

struct ZipInPlace<'a, T, F> {
    d: &'a mut [T],
    b: &'a [T],
    op: F,
}

impl<T: Copy, F: Fn(T, T) -> T> Kernel for ZipInPlace<'_, T, F> {
    #[inline(always)]
    fn run(self) {
        for (d, &b) in self.d.iter_mut().zip(self.b) {
            *d = (self.op)(*d, b);
        }
    }
}

struct MapInPlace<'a, T, F> {
    d: &'a mut [T],
    op: F,
}

impl<T: Copy, F: Fn(T) -> T> Kernel for MapInPlace<'_, T, F> {
    #[inline(always)]
    fn run(self) {
        for d in self.d {
            *d = (self.op)(*d);
        }
    }
}

/// `out[i] = op(a[i], b[i])` for `i < len`, `cost` as in [`split`].
///
/// # Safety
/// As for [`zip_run`].
pub(crate) unsafe fn zip<T: Copy + Send>(
    a: *const T,
    b: *const T,
    out: *mut T,
    len: usize,
    cost: usize,
    op: impl Fn(T, T) -> T + Sync + Copy,
) {
    let (a, b, out) = (Shared(a as *mut T), Shared(b as *mut T), Shared(out));
    split(len, cost, &|r| {
        // SAFETY: `r` is inside the buffers, and no two ranges share an
        // element of `out`.
        let (a, b, out) = unsafe { (a.at(r.start), b.at(r.start), out.at(r.start)) };
        widest(Zip { a: a as *const T, b: b as *const T, out, len: r.len(), op });
    });
}

/// `out[i] = op(a[i])` for `i < len`, `cost` as in [`split`].
///
/// # Safety
/// As for [`zip_run`].
pub(crate) unsafe fn map<T: Copy + Send, U: Send>(
    a: *const T,
    out: *mut U,
    len: usize,
    cost: usize,
    op: impl Fn(T) -> U + Sync + Copy,
) {
    let (a, out) = (Shared(a as *mut T), Shared(out));
    split(len, cost, &|r| {
        // SAFETY: as in `zip`.
        let (a, out) = unsafe { (a.at(r.start), out.at(r.start)) };
        widest(Map { a: a as *const T, out, len: r.len(), op });
    });
}

/// `d[i] = op(d[i])` for `i < len`, `cost` as in [`split`].
///
/// # Safety
/// `d` holds `len` elements that nothing else touches meanwhile.
pub(crate) unsafe fn map_in_place<T: Copy + Send>(d: *mut T, len: usize, cost: usize, op: impl Fn(T) -> T + Sync + Copy) {
    let d = Shared(d);
    split(len, cost, &|r| {
        // SAFETY: `r` is inside the buffer, and no two ranges overlap.
        let d = unsafe { std::slice::from_raw_parts_mut(d.at(r.start), r.len()) };
        widest(MapInPlace { d, op });
    });
}

/// `d[i] = op(d[i], b[i])` for `i < len`, `cost` as in [`split`]. `b` may be
/// `d` itself (`x += x`) or overlap it, and then sees the elements written
/// before it, as in a loop over `i`.
///
/// # Safety
/// `d` and `b` hold `len` elements, and nothing else touches `d` meanwhile.
pub(crate) unsafe fn zip_in_place<T: Copy + Send + Sync>(
    d: *mut T,
    b: *const T,
    len: usize,
    cost: usize,
    op: impl Fn(T, T) -> T + Sync + Copy,
) {
    if std::ptr::eq(d, b) {
        // SAFETY: the caller's contract on `d`.
        return unsafe { map_in_place(d, len, cost, move |x| op(x, x)) };
    }
    let (d_at, b_at, bytes) = (d as usize, b as usize, len * std::mem::size_of::<T>());
    if d_at < b_at + bytes && b_at < d_at + bytes {
        // One buffer seen at two offsets: an element written early is read
        // again later, so the order matters.
        for i in 0..len {
            // SAFETY: the caller's contract, one element at a time.
            unsafe { *d.add(i) = op(*d.add(i), *b.add(i)) };
        }
        return;
    }
    let (d, b) = (Shared(d), Shared(b as *mut T));
    split(len, cost, &|r| {
        // SAFETY: `r` is inside both buffers, which are disjoint, and no two
        // ranges share an element of `d`.
        let (d, b) = unsafe {
            (
                std::slice::from_raw_parts_mut(d.at(r.start), r.len()),
                std::slice::from_raw_parts(b.at(r.start) as *const T, r.len()),
            )
        };
        widest(ZipInPlace { d, b, op });
    });
}

// === By dtype ===
//
// `f32_op` also serves f16 and bf16, which compute in f32. Any other dtype is
// taken for f64 and refused by `data_f64` (when there is an element to read).

/// A new buffer holding the op of each element of `src`, which is contiguous.
pub(crate) fn map_dtype(
    src: &NslTensor,
    f32_op: impl Fn(f32) -> f32 + Sync + Copy,
    f64_op: impl Fn(f64) -> f64 + Sync + Copy,
) -> *mut c_void {
    let len = src.len as usize;
    let out = checked_alloc(len * src.element_size());
    // SAFETY: `src` holds `len` elements of its dtype, and `out` is a new
    // buffer of the same size.
    unsafe {
        match src.dtype {
            DTYPE_FP16 => map(src.data as *const u16, out.cast(), len, HALF, move |v| {
                f32_to_f16_bits(f32_op(f16_bits_to_f32(v)))
            }),
            DTYPE_BF16 => map(src.data as *const u16, out.cast(), len, HALF, move |v| {
                f32_to_bf16_bits(f32_op(bf16_bits_to_f32(v)))
            }),
            DTYPE_F32 => map(src.data_f32() as *const f32, out.cast(), len, CHEAP, f32_op),
            _ if len == 0 => {}
            _ => map(src.data_f64() as *const f64, out.cast(), len, CHEAP, f64_op),
        }
    }
    out as *mut c_void
}

/// Replaces each element of the contiguous host tensor `t` with the op of it.
pub(crate) fn map_dtype_in_place(
    t: &NslTensor,
    f32_op: impl Fn(f32) -> f32 + Sync + Copy,
    f64_op: impl Fn(f64) -> f64 + Sync + Copy,
) {
    let len = t.len as usize;
    // SAFETY: `t` holds `len` elements of its dtype, and the caller is the
    // only one writing to it.
    unsafe {
        match t.dtype {
            DTYPE_FP16 => map_in_place(t.data as *mut u16, len, HALF, move |v| {
                f32_to_f16_bits(f32_op(f16_bits_to_f32(v)))
            }),
            DTYPE_BF16 => map_in_place(t.data as *mut u16, len, HALF, move |v| {
                f32_to_bf16_bits(f32_op(bf16_bits_to_f32(v)))
            }),
            DTYPE_F32 => map_in_place(t.data_f32(), len, CHEAP, f32_op),
            _ if len == 0 => {}
            _ => map_in_place(t.data_f64(), len, CHEAP, f64_op),
        }
    }
}

/// `d = op(d, b)` element by element in storage order, over `d.len` elements.
/// The tensors are on the host, of one dtype, and `b` holds as many elements.
pub(crate) fn zip_dtype_in_place(
    d: &NslTensor,
    b: &NslTensor,
    f32_op: impl Fn(f32, f32) -> f32 + Sync + Copy,
    f64_op: impl Fn(f64, f64) -> f64 + Sync + Copy,
) {
    let len = d.len as usize;
    // SAFETY: both buffers hold `len` elements of the one dtype, and the
    // caller is the only one writing to `d`.
    unsafe {
        match d.dtype {
            DTYPE_FP16 => zip_in_place(d.data as *mut u16, b.data as *const u16, len, HALF, move |x, y| {
                f32_to_f16_bits(f32_op(f16_bits_to_f32(x), f16_bits_to_f32(y)))
            }),
            DTYPE_BF16 => zip_in_place(d.data as *mut u16, b.data as *const u16, len, HALF, move |x, y| {
                f32_to_bf16_bits(f32_op(bf16_bits_to_f32(x), bf16_bits_to_f32(y)))
            }),
            DTYPE_F32 => zip_in_place(d.data_f32(), b.data_f32(), len, CHEAP, f32_op),
            _ if len == 0 => {}
            _ => zip_in_place(d.data_f64(), b.data_f64(), len, CHEAP, f64_op),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn split_visits_every_element_once() {
        for len in [0, 1, 1023, 1024, 1025, 4097, 1_000_003] {
            for cost in [CHEAP, HALF] {
                let seen: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
                split(len, cost, &|r| {
                    for i in r {
                        seen[i].fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(seen.iter().all(|n| n.load(Ordering::Relaxed) == 1), "{len} elements at {cost}");
            }
        }
    }

    /// `d op= b` where the two are one buffer, at the same place or not,
    /// against the loop over `i`.
    #[test]
    fn zip_in_place_reads_what_the_loop_over_i_reads() {
        for len in [0, 1, 9, 500_000] {
            for (d_at, b_at) in [(0, 0), (0, 1), (1, 0), (0, 700), (700, 0)] {
                let start: Vec<f64> = (0..len + 700).map(|i| (i % 97) as f64 + 0.5).collect();
                let mut want = start.clone();
                for i in 0..len {
                    want[d_at + i] = want[d_at + i] * 0.5 + want[b_at + i];
                }
                let mut got = start;
                let p = got.as_mut_ptr();
                // SAFETY: both views are inside `got`.
                unsafe { zip_in_place(p.add(d_at), p.add(b_at), len, CHEAP, |d, b| d * 0.5 + b) };
                assert_eq!(got, want, "len {len} d at {d_at} b at {b_at}");
            }
        }
    }

    #[test]
    fn plus_and_times_keep_the_first_nan_and_are_otherwise_the_operators() {
        let (a, b) = (f32::from_bits(0x7fc0_0001), f32::from_bits(0xffc0_0002));
        assert_eq!(std::hint::black_box(a).plus(std::hint::black_box(b)).to_bits(), a.to_bits());
        assert_eq!(std::hint::black_box(a).times(std::hint::black_box(b)).to_bits(), a.to_bits());
        assert_eq!(std::hint::black_box(1.0).plus(std::hint::black_box(b)).to_bits(), b.to_bits());
        let values = [0.0_f64, -0.0, 1.5, -3.0, 1e308, f64::MIN_POSITIVE / 4.0, f64::INFINITY, f64::NEG_INFINITY];
        for x in values {
            for y in values {
                let same = |got: f64, want: f64| got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
                assert!(same(x.plus(y), x + y), "{x} + {y}");
                assert!(same(x.times(y), x * y), "{x} * {y}");
            }
        }
    }
}
