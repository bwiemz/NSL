//! Copies a box of elements from one strided layout to another.
//!
//! `contiguous`, `cat`, `stack` and the backward pass all come down to this:
//! for every index of a shape, move one element from
//! `src + index . src_strides` to `dst + index . dst_strides`. Splitting a flat
//! index back into a multi-index for every element costs a division per axis
//! (and used to cost an allocation), so the layout is looked at once here and
//! the inner loops are plain pointer walks:
//!
//! * neighbouring axes that step through both sides as one are merged, so what
//!   is already packed moves as one `memcpy`;
//! * an innermost axis that jumps through the source (a transpose) is copied in
//!   small tiles together with the axis that steps finest, which keeps the
//!   cache lines of both sides in use until they are finished;
//! * large copies are split across threads. No two elements share a
//!   destination, so the bytes are the same for every split.

use crate::par::{self, Shared};

use super::NslTensor;

/// Side of the square tiles of a transposing copy.
const TILE: usize = 32;

/// A transposing copy of one block with fewer elements than this is not cut as
/// finely as other kernels of a loop: cut so, a 160 by 160 block was half again
/// as slow, and a 200 by 200 one still slower.
const SMALL_BLOCK: usize = 50_000;

/// Elements of a long innermost run that one thread takes at a time.
const RUN: usize = 1 << 14;

/// One axis of the box, with strides counted in elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Axis {
    len: usize,
    src: isize,
    dst: isize,
}

/// The box as the copy walks it: `run` is the innermost loop, `rows` is taken
/// in tiles together with it (length 1 when there is nothing to tile), and
/// `outer` is everything else, slowest first.
#[derive(Debug)]
struct Plan {
    outer: Vec<Axis>,
    rows: Axis,
    run: Axis,
}

impl Plan {
    /// `None` when the box holds no elements.
    fn new(shape: &[i64], src_strides: &[i64], dst_strides: &[i64]) -> Option<Plan> {
        debug_assert!(shape.len() == src_strides.len() && shape.len() == dst_strides.len());
        if shape.contains(&0) {
            return None;
        }
        let mut axes: Vec<Axis> = Vec::with_capacity(shape.len());
        for d in 0..shape.len() {
            let axis = Axis { len: shape[d] as usize, src: src_strides[d] as isize, dst: dst_strides[d] as isize };
            if axis.len == 1 {
                continue;
            }
            match axes.last_mut() {
                Some(prev) if prev.src == axis.src * axis.len as isize && prev.dst == axis.dst * axis.len as isize => {
                    *prev = Axis { len: prev.len * axis.len, ..axis };
                }
                _ => axes.push(axis),
            }
        }
        let run = axes.pop().unwrap_or(Axis { len: 1, src: 1, dst: 1 });
        // A run that jumps through the source touches another cache line at
        // every step. Pair it with the axis that steps most finely.
        let partner = axes
            .iter()
            .enumerate()
            .filter(|(_, a)| a.src != 0 && a.src.unsigned_abs() < run.src.unsigned_abs())
            .min_by_key(|(_, a)| a.src.unsigned_abs())
            .map(|(i, _)| i);
        let rows = match partner {
            Some(i) => axes.remove(i),
            None => Axis { len: 1, src: 0, dst: 0 },
        };
        Some(Plan { outer: axes, rows, run })
    }

    /// Copy everything. `walk(src, dst, n, src_step, dst_step)` moves `n`
    /// elements; the steps are in elements.
    ///
    /// # Safety
    /// As for [`copy_strided`].
    unsafe fn run(
        &self,
        src: *const u8,
        dst: *mut u8,
        elem: usize,
        threads: Option<usize>,
        walk: impl Fn(*const u8, *mut u8, usize, isize, isize) + Sync,
    ) {
        let tiled = self.rows.len > 1;
        // The work is cut into pieces: a band of `TILE` rows, or a stretch of
        // the run.
        let step = if tiled { TILE } else { RUN };
        let along = if tiled { self.rows.len } else { self.run.len };
        let pieces = along.div_ceil(step);
        let outer: usize = self.outer.iter().map(|a| a.len).product();

        let (src, dst) = (Shared(src as *mut u8), Shared(dst));
        let copy_piece = |s: isize, d: isize, piece: usize| {
            let first = piece * step;
            // SAFETY (both branches): every offset is `index . strides` for an
            // index inside the box, which the caller says is inside the buffers.
            let at = |s: isize, d: isize, n: usize| unsafe {
                walk(
                    src.at(0).offset(s * elem as isize),
                    dst.at(0).offset(d * elem as isize),
                    n,
                    self.run.src,
                    self.run.dst,
                )
            };
            if tiled {
                let band = first..(first + TILE).min(self.rows.len);
                for c in (0..self.run.len).step_by(TILE) {
                    let n = TILE.min(self.run.len - c);
                    for r in band.clone() {
                        at(
                            s + r as isize * self.rows.src + c as isize * self.run.src,
                            d + r as isize * self.rows.dst + c as isize * self.run.dst,
                            n,
                        );
                    }
                }
            } else {
                let n = RUN.min(self.run.len - first);
                at(s + first as isize * self.run.src, d + first as isize * self.run.dst, n);
            }
        };

        let copy_pieces = |range: std::ops::Range<usize>| {
            // The multi-index of the outer axes, stepped like an odometer.
            let mut index = vec![0usize; self.outer.len()];
            let (mut s, mut d) = (0isize, 0isize);
            let mut rest = range.start / pieces;
            for (i, a) in index.iter_mut().zip(&self.outer).rev() {
                *i = rest % a.len;
                rest /= a.len;
                s += *i as isize * a.src;
                d += *i as isize * a.dst;
            }
            let mut piece = range.start % pieces;
            for _ in range {
                copy_piece(s, d, piece);
                piece += 1;
                if piece < pieces {
                    continue;
                }
                piece = 0;
                for (i, a) in index.iter_mut().zip(&self.outer).rev() {
                    *i += 1;
                    s += a.src;
                    d += a.dst;
                    if *i < a.len {
                        break;
                    }
                    *i = 0;
                    s -= a.len as isize * a.src;
                    d -= a.len as isize * a.dst;
                }
            }
        };

        match threads {
            Some(threads) => par::split_into(threads, outer * pieces, copy_pieces),
            None => {
                let per_piece = if tiled { TILE.min(self.rows.len) * self.run.len } else { RUN.min(self.run.len) };
                // Rough nanoseconds: a packed run is a memcpy, anything else
                // moves one element at a time.
                let ns = if !tiled && self.run.src == 1 && self.run.dst == 1 {
                    per_piece * elem / 8
                } else {
                    per_piece
                };
                if tiled && outer == 1 && self.rows.len * self.run.len < SMALL_BLOCK {
                    par::split(pieces, ns.max(1), copy_pieces);
                } else {
                    // Where one thread reads the copy next, it fetches most of
                    // it from other cores' caches, and a small tensor is then
                    // slower than if it had been copied on that thread. It pays
                    // where the next kernel is shared the same way, as on the
                    // KV caches of a decoding loop.
                    par::split_often(outer * pieces, ns.max(1), copy_pieces);
                }
            }
        }
    }
}

/// `walk` for elements of `N` bytes; the fixed size turns each move into one
/// load and one store.
///
/// # Safety
/// `src + i * src_step` must be readable and `dst + i * dst_step` writable for
/// every `i < n`, in elements of `N` bytes, without overlap between the two.
#[inline(always)]
unsafe fn walk_fixed<const N: usize>(src: *const u8, dst: *mut u8, n: usize, src_step: isize, dst_step: isize) {
    // `[u8; N]` has alignment 1, so any element address will do.
    let (s, d) = (src as *const [u8; N], dst as *mut [u8; N]);
    // SAFETY: the caller's contract.
    unsafe {
        if src_step == 1 && dst_step == 1 {
            std::ptr::copy_nonoverlapping(src, dst, n * N);
        } else if src_step == 0 {
            let value = *s;
            for i in 0..n as isize {
                *d.offset(i * dst_step) = value;
            }
        } else {
            for i in 0..n as isize {
                *d.offset(i * dst_step) = *s.offset(i * src_step);
            }
        }
    }
}

/// `walk_fixed` for any other element size (custom dtypes).
///
/// # Safety
/// As [`walk_fixed`], with elements of `elem` bytes.
unsafe fn walk_bytes(src: *const u8, dst: *mut u8, n: usize, src_step: isize, dst_step: isize, elem: usize) {
    for i in 0..n as isize {
        // SAFETY: the caller's contract.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.offset(i * src_step * elem as isize),
                dst.offset(i * dst_step * elem as isize),
                elem,
            );
        }
    }
}

/// Copy `elem`-byte elements from `src` to `dst` over every index of `shape`,
/// each side addressed by its own strides (in elements).
///
/// # Safety
/// For every index inside `shape`, `src + index . src_strides` must be readable
/// and `dst + index . dst_strides` writable. No two indices may share a
/// destination element, and the destination must not overlap the source.
pub(crate) unsafe fn copy_strided(
    src: *const u8,
    src_strides: &[i64],
    dst: *mut u8,
    dst_strides: &[i64],
    shape: &[i64],
    elem: usize,
) {
    // SAFETY: the caller's contract.
    unsafe { copy_strided_on(None, src, src_strides, dst, dst_strides, shape, elem) }
}

/// `copy_strided` with the number of threads given, or `None` to decide by size.
///
/// # Safety
/// As [`copy_strided`].
unsafe fn copy_strided_on(
    threads: Option<usize>,
    src: *const u8,
    src_strides: &[i64],
    dst: *mut u8,
    dst_strides: &[i64],
    shape: &[i64],
    elem: usize,
) {
    let Some(plan) = Plan::new(shape, src_strides, dst_strides) else {
        return;
    };
    // SAFETY: the caller's contract, passed on; the plan visits the same
    // elements as the box it was made from.
    unsafe {
        match elem {
            1 => plan.run(src, dst, elem, threads, |s, d, n, a, b| walk_fixed::<1>(s, d, n, a, b)),
            2 => plan.run(src, dst, elem, threads, |s, d, n, a, b| walk_fixed::<2>(s, d, n, a, b)),
            4 => plan.run(src, dst, elem, threads, |s, d, n, a, b| walk_fixed::<4>(s, d, n, a, b)),
            8 => plan.run(src, dst, elem, threads, |s, d, n, a, b| walk_fixed::<8>(s, d, n, a, b)),
            _ => plan.run(src, dst, elem, threads, |s, d, n, a, b| walk_bytes(s, d, n, a, b, elem)),
        }
    }
}

/// A tensor's shape and strides.
pub(crate) fn layout(t: &NslTensor) -> (&[i64], &[i64]) {
    match t.ndim as usize {
        0 => (&[], &[]),
        // SAFETY: the header holds `ndim` entries in each array, for as long
        // as the tensor lives.
        n => unsafe { (std::slice::from_raw_parts(t.shape, n), std::slice::from_raw_parts(t.strides, n)) },
    }
}

/// The strides of a packed row-major box of `shape`.
pub(crate) fn row_major_strides(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![1i64; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    strides
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small generator, so the cases are many and the same on every run.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % n
        }
    }

    /// The copy written the obvious way: one element per index.
    fn reference(src: &[u8], src_strides: &[i64], dst: &mut [u8], dst_strides: &[i64], shape: &[i64], elem: usize) {
        let total: i64 = shape.iter().product();
        for flat in 0..total {
            let (mut rest, mut s, mut d) = (flat, 0i64, 0i64);
            for k in (0..shape.len()).rev() {
                let i = rest % shape[k];
                rest /= shape[k];
                s += i * src_strides[k];
                d += i * dst_strides[k];
            }
            let (s, d) = (s as usize * elem, d as usize * elem);
            dst[d..d + elem].copy_from_slice(&src[s..s + elem]);
        }
    }

    /// Copy `shape` out of a packed source read in the axis order `order`, with
    /// the axes named in `broadcast` given stride 0 and size `shape[axis]`, into
    /// a destination whose axes sit `gap` times further apart than packed.
    fn check(shape: &[i64], order: &[usize], broadcast: &[usize], gap: i64, elem: usize, threads: Option<usize>) {
        // Source axes, slowest first, are `order`; broadcast axes take no room.
        let mut src_strides = vec![0i64; shape.len()];
        let mut step = 1i64;
        for &axis in order.iter().rev() {
            if !broadcast.contains(&axis) {
                src_strides[axis] = step;
                step *= shape[axis];
            }
        }
        let src_len = step as usize;
        let dst_strides: Vec<i64> = row_major_strides(shape).iter().map(|s| s * gap).collect();
        let dst_len = shape.iter().product::<i64>() as usize * gap as usize;

        let src: Vec<u8> = (0..src_len * elem).map(|i| (i * 31 % 251) as u8).collect();
        let mut got = vec![0xEEu8; dst_len * elem];
        let mut want = got.clone();
        reference(&src, &src_strides, &mut want, &dst_strides, shape, elem);
        // SAFETY: both buffers cover every index of the box, the destination
        // strides are a scaled row-major layout, and the buffers are distinct.
        unsafe {
            copy_strided_on(threads, src.as_ptr(), &src_strides, got.as_mut_ptr(), &dst_strides, shape, elem);
        }
        assert!(
            got == want,
            "shape {shape:?} order {order:?} broadcast {broadcast:?} gap {gap} elem {elem} threads {threads:?}"
        );
    }

    #[test]
    fn matches_the_element_by_element_copy_for_any_layout() {
        let mut rng = Rng(7);
        for case in 0..4000 {
            let ndim = rng.below(5);
            let shape: Vec<i64> = (0..ndim).map(|_| [0, 1, 2, 3, 5, 8, 9, 17][rng.below(8)]).collect();
            if shape.iter().product::<i64>() > 20_000 {
                continue;
            }
            let mut order: Vec<usize> = (0..ndim).collect();
            for i in (1..ndim).rev() {
                order.swap(i, rng.below(i + 1));
            }
            let broadcast: Vec<usize> = (0..ndim).filter(|_| rng.below(4) == 0).collect();
            let gap = 1 + rng.below(3) as i64;
            let elem = [1, 2, 3, 4, 8, 12][rng.below(6)];
            let threads = [None, Some(1), Some(3)][case % 3];
            check(&shape, &order, &broadcast, gap, elem, threads);
        }
    }

    #[test]
    fn large_copies_match_for_every_thread_count() {
        // Longer than one piece, tiles that do not divide the size, and a
        // packed run that is split in the middle.
        for threads in [None, Some(1), Some(2), Some(4), Some(7)] {
            check(&[513, 1027], &[1, 0], &[], 1, 4, threads);
            check(&[513, 1027], &[0, 1], &[], 1, 4, threads);
            check(&[3, 129, 200], &[0, 2, 1], &[], 1, 8, threads);
            check(&[7, 11, 13, 300], &[3, 1, 0, 2], &[], 1, 2, threads);
            check(&[100_003], &[0], &[], 1, 4, threads);
            check(&[100_003], &[0], &[], 2, 4, threads);
            check(&[3, 70_000], &[0, 1], &[0], 1, 4, threads);
            check(&[70_000, 3], &[0, 1], &[1], 1, 4, threads);
        }
    }

    #[test]
    fn packed_neighbours_are_merged_into_one_run() {
        let axis = |len, src, dst| Axis { len, src, dst };
        // Already row-major: one run.
        let plan = Plan::new(&[2, 3, 4], &[12, 4, 1], &[12, 4, 1]).unwrap();
        assert_eq!((plan.outer.len(), plan.rows.len, plan.run), (0, 1, axis(24, 1, 1)));
        // A transposed last pair is tiled, and the two leading axes are one.
        let plan = Plan::new(&[2, 3, 5, 4], &[60, 20, 1, 5], &[60, 20, 4, 1]).unwrap();
        assert_eq!((plan.outer.as_slice(), plan.rows, plan.run), (&[axis(6, 20, 20)][..], axis(5, 1, 4), axis(4, 5, 1)));
        // Size-one axes do not take part, whatever their strides say.
        let plan = Plan::new(&[1, 6, 1], &[99, 1, 7], &[6, 1, 1]).unwrap();
        assert_eq!((plan.outer.len(), plan.run), (0, axis(6, 1, 1)));
        // Rank 0 is one element; an empty box is nothing.
        assert_eq!(Plan::new(&[], &[], &[]).unwrap().run, axis(1, 1, 1));
        assert!(Plan::new(&[4, 0], &[0, 1], &[0, 1]).is_none());
    }

    #[test]
    fn row_major_strides_match_the_tensor_header() {
        assert_eq!(row_major_strides(&[]), Vec::<i64>::new());
        assert_eq!(row_major_strides(&[7]), [1]);
        assert_eq!(row_major_strides(&[2, 3, 4]), [12, 4, 1]);
    }
}
