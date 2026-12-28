//! The maximum or minimum along the middle axis of an `outer x n x inner` box
//! of f32 or f64, and where it is: what `max`, `min`, `argmax`, `argmin` and
//! `reduce_max` compute, vectorised and on several threads.
//!
//! Each result is that of a scan of its lane from the first element to the
//! last, so it does not depend on the instruction set or on the threads: of
//! equal values (`-0.0` and `0.0` are equal) the first is taken. The results
//! are in row-major order of `(outer, inner)`.

use crate::par::{self, Shared};
use crate::vmath::{vectorised, Vectorised};

/// What a NaN on a lane does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Nan {
    /// The first one is the lane's extreme (`max`, `min`).
    Wins,
    /// It is passed over: the first element that is not one starts the scan
    /// (`x.argmax()`, `argmin`). Only positions are asked for in this mode.
    Skipped,
    /// It is passed over, and so is every element that is not above -inf (below
    /// +inf for a minimum): a lane of only those has the extreme -inf at
    /// position 0 (`argmax(x)`, `reduce_max`).
    SkippedFromFloor,
}

pub(crate) trait Element: Copy + PartialOrd + Send + Sync {
    const INFINITY: Self;
    const NEG_INFINITY: Self;
    const NAN: Self;
    const ZERO: Self;
    /// An index of the element's width, so that a vector of each is selected
    /// alike.
    type Index: Position;
    fn is_nan(self) -> bool;
}

pub(crate) trait Position: Copy + Default + Send {
    /// How many positions it can name.
    const COUNT: u64;
    fn of(j: usize) -> Self;
    fn get(self) -> usize;
}

macro_rules! element {
    ($float:ty, $index:ty) => {
        impl Element for $float {
            const INFINITY: Self = <$float>::INFINITY;
            const NEG_INFINITY: Self = <$float>::NEG_INFINITY;
            const NAN: Self = <$float>::NAN;
            const ZERO: Self = 0.0;
            type Index = $index;
            #[inline(always)]
            fn is_nan(self) -> bool {
                <$float>::is_nan(self)
            }
        }
        impl Position for $index {
            const COUNT: u64 = <$index>::MAX as u64;
            #[inline(always)]
            fn of(j: usize) -> Self {
                j as $index
            }
            #[inline(always)]
            fn get(self) -> usize {
                self as usize
            }
        }
    };
}
element!(f32, u32);
element!(f64, u64);

/// Elements of a long lane that one thread takes at a time.
const CHUNK: usize = 1 << 16;
/// Lanes side by side that are folded together.
const BLOCK: usize = 512;
/// Running extremes of a contiguous scan.
const WIDE: usize = 32;
/// Contiguous lanes shorter than this are read one element at a time: a wide
/// scan's fixed cost is more than all of theirs.
const SHORT: usize = 64;

/// What is asked for: one slot per lane.
#[derive(Clone, Copy)]
enum Out<T> {
    Values(Shared<T>),
    Positions(Shared<usize>),
}

/// Where the extreme of each lane is; 0 where a lane has nothing to pick.
pub(crate) fn positions<T: Element>(
    x: &[T],
    (outer, n, inner): (usize, usize, usize),
    min: bool,
    nan: Nan,
) -> Vec<usize> {
    let mut found = vec![0usize; outer * inner];
    let out = Out::Positions(Shared(found.as_mut_ptr()));
    scan(x, (outer, n, inner), min, nan, out);
    found
}

/// The extreme of each lane into `out`; an empty lane has -inf (+inf for a
/// minimum). Not for [`Nan::Skipped`].
pub(crate) fn values<T: Element>(
    x: &[T],
    (outer, n, inner): (usize, usize, usize),
    min: bool,
    nan: Nan,
    out: &mut [T],
) {
    assert!(nan != Nan::Skipped);
    assert_eq!(out.len(), outer * inner);
    if n == 0 {
        out.fill(if min { T::INFINITY } else { T::NEG_INFINITY });
    }
    scan(x, (outer, n, inner), min, nan, Out::Values(Shared(out.as_mut_ptr())));
}

/// Fill `out`'s `outer * inner` slots, which are left as they are when the
/// lanes are empty.
fn scan<T: Element>(
    x: &[T],
    (outer, n, inner): (usize, usize, usize),
    min: bool,
    nan: Nan,
    out: Out<T>,
) {
    // The box is the front of `x`.
    let x = &x[..outer * n * inner];
    if x.is_empty() {
        return;
    }
    if min {
        scan_by::<T, true>(x, (outer, n, inner), nan, out);
    } else {
        scan_by::<T, false>(x, (outer, n, inner), nan, out);
    }
}

fn scan_by<T: Element, const MIN: bool>(
    x: &[T],
    (outer, n, inner): (usize, usize, usize),
    nan: Nan,
    out: Out<T>,
) {
    // A rough cost in ns of one lane, for the threads.
    let per_lane = n / 2 + 1;
    if inner == 1 && outer == 1 && n > CHUNK {
        return one_long_lane::<T, MIN>(x, nan, out);
    }
    if inner == 1 {
        par::split(outer, per_lane, |lanes| {
            vectorised(Lanes::<T, MIN> { x, n, lanes, nan, out });
        });
    } else {
        par::split(outer * inner, per_lane, |cells| {
            let walk = (n, inner);
            if (n as u64) < <T::Index as Position>::COUNT {
                vectorised(SideBySide::<T, T::Index, MIN> { x, walk, cells, nan, out, index: std::marker::PhantomData });
            } else {
                vectorised(SideBySide::<T, u64, MIN> { x, walk, cells, nan, out, index: std::marker::PhantomData });
            }
        });
    }
}

#[inline(always)]
fn better<T: Element, const MIN: bool>(v: T, than: T) -> bool {
    if MIN {
        v < than
    } else {
        v > than
    }
}

/// The value every other one beats or equals.
#[inline(always)]
fn worst<T: Element, const MIN: bool>() -> T {
    if MIN {
        T::INFINITY
    } else {
        T::NEG_INFINITY
    }
}

// What a scan takes in place of the element it holds. `SkippedFromFloor`
// takes a `better` one; these are the other two modes.

/// `Nan::Wins`: a better value, or the first NaN.
#[inline(always)]
fn nan_wins<T: Element, const MIN: bool>(v: T, held: T) -> bool {
    better::<T, MIN>(v, held) | (v.is_nan() & !held.is_nan())
}

/// `Nan::Skipped`, a NaN held standing for "nothing taken yet".
#[inline(always)]
fn nan_skipped<T: Element, const MIN: bool>(v: T, held: T) -> bool {
    better::<T, MIN>(v, held) | (held.is_nan() & !v.is_nan())
}

// === Lanes each in one run ===

/// Scan a short lane from the first element to the last: the value held at the
/// end, and where it was taken from.
#[inline(always)]
fn scan_short<T: Element, const MIN: bool>(lane: &[T], nan: Nan) -> (T, usize) {
    #[inline(always)]
    fn scan<T: Element>(lane: &[T], start: T, take: impl Fn(T, T) -> bool) -> (T, usize) {
        let (mut best, mut at) = (start, 0);
        for (j, &v) in lane.iter().enumerate() {
            if take(v, best) {
                (best, at) = (v, j);
            }
        }
        (best, at)
    }
    let worst = worst::<T, MIN>();
    match nan {
        Nan::Wins => scan(lane, worst, nan_wins::<T, MIN>),
        Nan::Skipped => scan(lane, T::NAN, nan_skipped::<T, MIN>),
        Nan::SkippedFromFloor => scan(lane, worst, better::<T, MIN>),
    }
}

/// The extreme of `lane` with NaNs passed over, and, if `NANS` asks, whether it
/// has a NaN.
#[inline(always)]
fn summary<T: Element, const MIN: bool, const NANS: bool>(lane: &[T]) -> (T, bool) {
    let worst = worst::<T, MIN>();
    let mut best = [worst; WIDE];
    // The NaNs themselves, not flags: the compiler keeps an array of `bool`
    // as bytes, which made this loop several times slower.
    let mut seen = [T::ZERO; WIDE];
    let chunks = lane.chunks_exact(WIDE);
    let rest = chunks.remainder();
    for chunk in chunks {
        for i in 0..WIDE {
            let v = chunk[i];
            best[i] = if better::<T, MIN>(v, best[i]) { v } else { best[i] };
            if NANS {
                seen[i] = if v.is_nan() { v } else { seen[i] };
            }
        }
    }
    let mut top = worst;
    for &v in best.iter().chain(rest) {
        if better::<T, MIN>(v, top) {
            top = v;
        }
    }
    let has_nan = NANS && seen.iter().chain(rest).any(|v| v.is_nan());
    (top, has_nan)
}

/// [`summary`], looking for NaNs only when `nan` makes them count.
#[inline(always)]
fn summary_for<T: Element, const MIN: bool>(lane: &[T], nan: Nan) -> (T, bool) {
    if nan == Nan::Wins {
        summary::<T, MIN, true>(lane)
    } else {
        summary::<T, MIN, false>(lane)
    }
}

/// Where the first element of `x` that `wanted` picks is.
#[inline(always)]
fn first<T: Element>(x: &[T], wanted: impl Fn(T) -> bool) -> Option<usize> {
    let mut at = 0;
    for chunk in x.chunks_exact(WIDE) {
        let mut any = false;
        for &v in chunk {
            any |= wanted(v);
        }
        if any {
            break;
        }
        at += WIDE;
    }
    x[at..].iter().position(|&v| wanted(v)).map(|i| at + i)
}

/// Where the extreme of a lane is, given its [`summary`].
#[inline(always)]
fn place<T: Element, const MIN: bool>(lane: &[T], (top, has_nan): (T, bool), nan: Nan) -> Option<usize> {
    match nan {
        Nan::Wins if has_nan => first(lane, |v| v.is_nan()),
        Nan::SkippedFromFloor if !better::<T, MIN>(top, worst::<T, MIN>()) => None,
        _ => first(lane, |v| v == top),
    }
}

/// The extreme of a lane, given its [`summary`].
#[inline(always)]
fn value<T: Element>(lane: &[T], (top, has_nan): (T, bool), nan: Nan) -> T {
    let at = if nan == Nan::Wins && has_nan {
        first(lane, |v| v.is_nan())
    } else if top == T::ZERO {
        // Which zero came first.
        first(lane, |v| v == top)
    } else {
        None
    };
    at.map_or(top, |at| lane[at])
}

struct Lanes<'a, T: Element, const MIN: bool> {
    x: &'a [T],
    n: usize,
    lanes: std::ops::Range<usize>,
    nan: Nan,
    out: Out<T>,
}

impl<T: Element, const MIN: bool> Vectorised for Lanes<'_, T, MIN> {
    #[inline(always)]
    fn run(self) {
        for o in self.lanes {
            let lane = &self.x[o * self.n..][..self.n];
            // SAFETY: one slot per lane, and each lane is in one range.
            unsafe {
                if self.n < SHORT {
                    let (value, at) = scan_short::<T, MIN>(lane, self.nan);
                    match self.out {
                        Out::Values(out) => *out.at(o) = value,
                        Out::Positions(out) => *out.at(o) = at,
                    }
                    continue;
                }
                let summary = summary_for::<T, MIN>(lane, self.nan);
                match self.out {
                    Out::Values(out) => *out.at(o) = value(lane, summary, self.nan),
                    Out::Positions(out) => *out.at(o) = place::<T, MIN>(lane, summary, self.nan).unwrap_or(0),
                }
            }
        }
    }
}

struct Summaries<'a, T: Element, const MIN: bool> {
    lane: &'a [T],
    nan: Nan,
    chunks: std::ops::Range<usize>,
    out: Shared<(T, bool)>,
}

impl<T: Element, const MIN: bool> Vectorised for Summaries<'_, T, MIN> {
    #[inline(always)]
    fn run(self) {
        for c in self.chunks {
            let chunk = &self.lane[c * CHUNK..self.lane.len().min((c + 1) * CHUNK)];
            // SAFETY: one slot per chunk, and each chunk is in one range.
            unsafe { *self.out.at(c) = summary_for::<T, MIN>(chunk, self.nan) };
        }
    }
}

/// The one lane there is, cut into chunks that threads summarise.
fn one_long_lane<T: Element, const MIN: bool>(lane: &[T], nan: Nan, out: Out<T>) {
    let count = lane.len().div_ceil(CHUNK);
    let mut summaries = vec![(worst::<T, MIN>(), false); count];
    let shared = Shared(summaries.as_mut_ptr());
    par::split(count, CHUNK / 2, |chunks| {
        vectorised(Summaries::<T, MIN> { lane, nan, chunks, out: shared });
    });
    let mut top = worst::<T, MIN>();
    for &(v, _) in &summaries {
        if better::<T, MIN>(v, top) {
            top = v;
        }
    }
    let has_nan = summaries.iter().any(|s| s.1);
    // The first element that is the answer is in the first chunk that has one.
    let found = lane.chunks(CHUNK).zip(&summaries).find_map(|(chunk, &(v, nans))| {
        let start = |at: usize| at + (chunk.as_ptr() as usize - lane.as_ptr() as usize) / std::mem::size_of::<T>();
        match nan {
            Nan::Wins if has_nan => nans.then(|| first(chunk, |v| v.is_nan())).flatten(),
            Nan::SkippedFromFloor if !better::<T, MIN>(top, worst::<T, MIN>()) => None,
            _ => (v == top).then(|| first(chunk, |v| v == top)).flatten(),
        }
        .map(start)
    });
    // SAFETY: the one slot.
    unsafe {
        match out {
            Out::Values(out) => {
                let holds_answer = (nan == Nan::Wins && has_nan) || top == T::ZERO;
                *out.at(0) = found.filter(|_| holds_answer).map_or(top, |at| lane[at]);
            }
            Out::Positions(out) => *out.at(0) = found.unwrap_or(0),
        }
    }
}

// === Lanes side by side ===

/// The lanes `first..first + width` of the result: lane `k` of them is
/// `x[base + k + j * inner]` over `j` below `n`.
#[derive(Clone, Copy)]
struct Columns {
    base: usize,
    n: usize,
    inner: usize,
    first: usize,
    width: usize,
}

/// The lanes `cells` of the result, a block of columns at a time.
struct SideBySide<'a, T: Element, I: Position, const MIN: bool> {
    x: &'a [T],
    /// The length of a lane, and how far apart its elements are.
    walk: (usize, usize),
    cells: std::ops::Range<usize>,
    nan: Nan,
    out: Out<T>,
    index: std::marker::PhantomData<I>,
}

/// Call `each(j, row)` with every row of `columns`, in memory order.
#[inline(always)]
fn for_each_row<T>(x: &[T], columns: Columns, each: impl FnMut(usize, &[T])) {
    // Rows this narrow are read as arrays: setting up a loop over a row of
    // unknown length costs more than they have elements.
    #[inline(always)]
    fn narrow<T, const W: usize>(x: &[T], columns: Columns, mut each: impl FnMut(usize, &[T])) {
        for j in 0..columns.n {
            let row = x[columns.base + j * columns.inner..].first_chunk::<W>();
            each(j, row.expect("a row inside the box"));
        }
    }
    match columns.width {
        2 => narrow::<T, 2>(x, columns, each),
        3 => narrow::<T, 3>(x, columns, each),
        4 => narrow::<T, 4>(x, columns, each),
        width => {
            let mut each = each;
            for j in 0..columns.n {
                each(j, &x[columns.base + j * columns.inner..][..width]);
            }
        }
    }
}

/// Walk the rows of `columns` in memory order, `take(v, best)` saying whether
/// an element replaces the one held.
#[inline(always)]
fn fold<T: Element, I: Position>(
    x: &[T],
    columns: Columns,
    best: &mut [T],
    at: &mut [I],
    take: impl Fn(T, T) -> bool,
) {
    for_each_row(x, columns, |j, row| {
        let j = I::of(j);
        for ((best, at), &v) in best.iter_mut().zip(at.iter_mut()).zip(row) {
            let taken = take(v, *best);
            *best = if taken { v } else { *best };
            *at = if taken { j } else { *at };
        }
    });
}

impl<T: Element, I: Position, const MIN: bool> Vectorised for SideBySide<'_, T, I, MIN> {
    #[inline(always)]
    fn run(self) {
        let x = self.x;
        let (n, inner) = self.walk;
        let worst = worst::<T, MIN>();
        // Set up once: a block of few lanes must not pay for the room of many.
        let mut held = [worst; BLOCK];
        let mut held_at = [I::default(); BLOCK];
        let mut first = self.cells.start;
        while first < self.cells.end {
            let (o, i) = (first / inner, first % inner);
            let width = BLOCK.min(inner - i).min(self.cells.end - first);
            let columns = Columns { base: o * n * inner + i, n, inner, first, width };
            first += width;
            let best = &mut held[..width];
            best.fill(worst);
            match self.out {
                Out::Values(out) => {
                    // The values alone take one comparison an element.
                    let mut unordered = false;
                    for_each_row(x, columns, |_, row| {
                        for (best, &v) in best.iter_mut().zip(row) {
                            *best = if better::<T, MIN>(v, *best) { v } else { *best };
                            unordered |= v.is_nan();
                        }
                    });
                    if unordered && self.nan == Nan::Wins {
                        best.fill(worst);
                        for_each_row(x, columns, |_, row| {
                            for (best, &v) in best.iter_mut().zip(row) {
                                *best = if nan_wins::<T, MIN>(v, *best) { v } else { *best };
                            }
                        });
                    }
                    for (k, &v) in best.iter().enumerate() {
                        // SAFETY: one slot per lane, and each lane is in one block.
                        unsafe { *out.at(columns.first + k) = v };
                    }
                }
                Out::Positions(out) => {
                    let at = &mut held_at[..width];
                    at.fill(I::default());
                    match self.nan {
                        Nan::Wins => fold(x, columns, best, at, nan_wins::<T, MIN>),
                        Nan::Skipped => {
                            best.fill(T::NAN);
                            fold(x, columns, best, at, nan_skipped::<T, MIN>);
                        }
                        Nan::SkippedFromFloor => fold(x, columns, best, at, better::<T, MIN>),
                    }
                    for (k, &j) in at.iter().enumerate() {
                        // SAFETY: as above.
                        unsafe { *out.at(columns.first + k) = j.get() };
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule of each mode written out, one element at a time.
    fn by_the_rule<T: Element>(lane: &[T], min: bool, nan: Nan) -> (T, usize) {
        let better = |v: T, than: T| if min { v < than } else { v > than };
        let mut best = if min { T::INFINITY } else { T::NEG_INFINITY };
        let mut at = 0;
        let mut taken = false;
        for (j, &v) in lane.iter().enumerate() {
            let take = match nan {
                Nan::Wins => better(v, best) || (v.is_nan() && !best.is_nan()),
                Nan::Skipped => !v.is_nan() && (!taken || better(v, best)),
                Nan::SkippedFromFloor => better(v, best),
            };
            if take {
                (best, at, taken) = (v, j, true);
            }
        }
        (best, at)
    }

    trait Bits: Element {
        fn bits(self) -> u64;
        fn from(v: f64) -> Self;
    }
    impl Bits for f32 {
        fn bits(self) -> u64 {
            self.to_bits().into()
        }
        fn from(v: f64) -> Self {
            v as f32
        }
    }
    impl Bits for f64 {
        fn bits(self) -> u64 {
            self.to_bits()
        }
        fn from(v: f64) -> Self {
            v
        }
    }

    /// Few distinct values, so that ties, NaNs, both zeros and both infinities
    /// are common; `kind` thins out some of them.
    fn data<T: Bits>(len: usize, kind: usize, seed: usize) -> Vec<T> {
        let values = [0.0, -0.0, 1.0, -1.0, 2.0, f64::NEG_INFINITY, f64::INFINITY, f64::NAN, -f64::NAN];
        let mut state = seed as u64 * 2 + 1;
        (0..len)
            .map(|i| {
                state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                let r = (state >> 40) as usize;
                T::from(match kind {
                    // Every awkward value.
                    0 => values[r % values.len()],
                    // Zeros and negatives: the extreme is often a zero.
                    1 => [0.0, -0.0, -1.0, -2.0][r % 4],
                    // Nothing but the floor and NaNs.
                    2 => [f64::NEG_INFINITY, f64::NAN][r % 2],
                    // A rare NaN among many values.
                    _ if r % 997 == 0 => f64::NAN,
                    _ => ((i * 7919) % 50_257) as f64 - 25_000.0,
                })
            })
            .collect()
    }

    fn check<T: Bits>(shapes: &[(usize, usize, usize)]) {
        for (case, &(outer, n, inner)) in shapes.iter().enumerate() {
            for kind in 0..4 {
                let x: Vec<T> = data(outer * n * inner, kind, case + 7 * kind);
                for min in [false, true] {
                    // For a minimum, the floor is +inf.
                    for nan in [Nan::Wins, Nan::Skipped, Nan::SkippedFromFloor] {
                        let what = format!("({outer}, {n}, {inner}) kind={kind} min={min} {nan:?}");
                        let want: Vec<(T, usize)> = (0..outer * inner)
                            .map(|cell| {
                                let (o, i) = (cell / inner, cell % inner);
                                let lane: Vec<T> = (0..n).map(|j| x[(o * n + j) * inner + i]).collect();
                                by_the_rule(&lane, min, nan)
                            })
                            .collect();
                        let got = positions(&x, (outer, n, inner), min, nan);
                        assert_eq!(got, want.iter().map(|w| w.1).collect::<Vec<_>>(), "{what}");
                        if nan != Nan::Skipped {
                            let mut out = vec![T::ZERO; outer * inner];
                            values(&x, (outer, n, inner), min, nan, &mut out);
                            let got: Vec<u64> = out.iter().map(|v| v.bits()).collect();
                            assert_eq!(got, want.iter().map(|w| w.0.bits()).collect::<Vec<_>>(), "{what}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn short_lanes_agree_with_a_plain_scan() {
        let shapes = [
            (1, 1, 1),
            (2, 41, 3),
            (6, 41, 1),
            (82, 3, 1),
            (1, 246, 1),
            (1, 7, 2),
            (3, 2, 600),
            (1, 70, 33),
            (2, 100, 100),
            // Contiguous lanes on either side of the length from which they
            // are scanned several elements at a time.
            (3, SHORT - 1, 1),
            (3, SHORT, 1),
            (3, SHORT + 1, 1),
            // Rows of few lanes, on their own and after a whole block of them.
            (3, 50, 4),
            (2, 30, 5),
            (2, 9, BLOCK + 3),
        ];
        check::<f32>(&shapes);
        check::<f64>(&shapes);
    }

    /// Enough work for several threads, and lanes longer than a chunk.
    #[test]
    fn long_lanes_agree_with_a_plain_scan() {
        check::<f32>(&[(1, 3 * CHUNK + 5, 1), (5, CHUNK, 1), (1, 1000, 1025), (2000, 300, 1), (70_000, 2, 3)]);
        check::<f64>(&[(1, 2 * CHUNK + 1, 1), (1, 513, 1027)]);
    }

    /// A long lane whose answer is in a late chunk, after chunks of NaNs that a
    /// scan which passes over them must not answer with.
    #[test]
    fn a_long_lane_finds_the_first_in_the_right_chunk() {
        let n = 4 * CHUNK;
        for (at, v) in [(2 * CHUNK + 17, f32::NEG_INFINITY), (n - 1, 3.0), (CHUNK - 1, 0.0)] {
            let mut x = vec![f32::NAN; n];
            x[at] = v;
            assert_eq!(positions(&x, (1, n, 1), false, Nan::Skipped), [at], "{v} at {at}");
            assert_eq!(positions(&x, (1, n, 1), false, Nan::Wins), [0]);
            let floor = if v == f32::NEG_INFINITY { 0 } else { at };
            assert_eq!(positions(&x, (1, n, 1), false, Nan::SkippedFromFloor), [floor]);
        }
        // Ties across chunks: the first wins, and its sign of zero.
        let mut x = vec![-1.0f32; n];
        (x[CHUNK + 3], x[3 * CHUNK]) = (-0.0, 0.0);
        let mut out = [1.0f32];
        values(&x, (1, n, 1), false, Nan::Wins, &mut out);
        assert_eq!(out[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(positions(&x, (1, n, 1), false, Nan::Wins), [CHUNK + 3]);
    }
}
