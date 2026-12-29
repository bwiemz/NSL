//! 2-D convolution and pooling on the host, on row-major NCHW data.
//!
//! A convolution is one matrix product a sample. `im2col` lays out, for every
//! weight position `(ci, ky, kx)`, the input value it meets at every output
//! pixel (0 in the padding), so that `out [co, l] = weight [co, k] @ col [k, l]`
//! with `k = ci * kh * kw` and `l = h_out * w_out`. The backward is the two
//! transposed products. All of them run on `cpu_matmul`, in the tensors'
//! precision.
//!
//! `col` is as large as the input times the kernel, so it is built for a tile
//! of output pixels at a time: what a convolution needs beyond its operands
//! does not grow with the image.
//!
//! Every result is the same for any number of threads. A sample's output and
//! input gradient are its own. The weight gradient, a sum over the samples, is
//! taken in blocks that depend on the shapes only, each summed in sample order.

use std::ops::Range;

use crate::cpu_matmul::{self, Element, Operand};
use crate::elementwise::{widest, Kernel};
use crate::par::{self, Shared};

/// f32 or f64.
pub(crate) trait Real: Element + PartialOrd {
    const NEG_INFINITY: Self;
    fn wide(self) -> f64;
    fn narrow(v: f64) -> Self;
    fn is_nan(self) -> bool;
}

macro_rules! real {
    ($t:ty) => {
        impl Real for $t {
            const NEG_INFINITY: Self = <$t>::NEG_INFINITY;

            #[inline(always)]
            fn wide(self) -> f64 {
                self as f64
            }

            #[inline(always)]
            fn narrow(v: f64) -> Self {
                v as $t
            }

            #[inline(always)]
            fn is_nan(self) -> bool {
                <$t>::is_nan(self)
            }
        }
    };
}
real!(f32);
real!(f64);

/// Rough speed of one thread, to decide how many a kernel is worth.
const MACS_PER_NS: usize = 32;
const COPIES_PER_NS: usize = 4;

/// Most elements a thread's `im2col` buffer holds, unless a tile of the
/// fewest pixels needs more.
const COLUMN_ELEMENTS: usize = 1 << 20;
/// Fewest output pixels in a tile: fewer would be poor use of the matmul.
const MIN_TILE: usize = 64;

/// Most blocks the weight gradient is summed in, and most elements their
/// partial sums may hold together.
const BLOCKS: usize = 16;
const PARTIAL_ELEMENTS: usize = 1 << 23;

/// The number of output positions of a window of `kernel` values moved by
/// `stride` over `len` values padded by `pad` on both sides; `None` when the
/// window does not fit.
pub(crate) fn output_size(len: usize, kernel: usize, stride: usize, pad: usize) -> Option<usize> {
    let padded = pad.checked_mul(2)?.checked_add(len)?;
    Some(padded.checked_sub(kernel)? / stride + 1)
}

/// The positions `o` in `0..out` whose value `o * stride + tap - pad` lies in
/// `0..len`.
fn valid(out: usize, len: usize, tap: usize, stride: usize, pad: usize) -> Range<usize> {
    let from = pad.saturating_sub(tap).div_ceil(stride).min(out);
    let to = (len + pad).saturating_sub(tap).div_ceil(stride).min(out);
    from..to.max(from)
}

/// The threads to give one each a share of `items`, which together take
/// `ns` nanoseconds: `asked`, or else 1 when there are fewer items than
/// threads that could help, so that the kernels inside an item use them.
fn threads_over(asked: Option<usize>, items: usize, ns: usize) -> usize {
    asked.map_or_else(
        || {
            let budget = par::threads_for(ns, 1);
            if items >= budget { budget } else { 1 }
        },
        |asked| asked.min(items),
    )
    .max(1)
}

/// `to[i] = from[i * step]`.
#[inline(always)]
fn stepped<T: Real>(to: &mut [T], from: &[T], step: usize) {
    if step == 1 {
        to.copy_from_slice(&from[..to.len()]);
    } else {
        for (to, &v) in to.iter_mut().zip(from.iter().step_by(step)) {
            *to = v;
        }
    }
}

/// `to[i] += from[i]`.
fn add_to<T: Real>(to: &mut [T], from: &[T]) {
    for (t, &f) in to.iter_mut().zip(from) {
        *t = *t + f;
    }
}

// === Convolution ===

/// The shape of one convolution: input `[n, ci, h, w]`, weight
/// `[co, ci, kh, kw]`, output `[n, co, ho, wo]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Conv {
    pub(crate) n: usize,
    pub(crate) ci: usize,
    pub(crate) h: usize,
    pub(crate) w: usize,
    pub(crate) co: usize,
    pub(crate) kh: usize,
    pub(crate) kw: usize,
    pub(crate) sh: usize,
    pub(crate) sw: usize,
    pub(crate) ph: usize,
    pub(crate) pw: usize,
    pub(crate) ho: usize,
    pub(crate) wo: usize,
}

impl Conv {
    /// Weight values of one output channel.
    fn k(&self) -> usize {
        self.ci * self.kh * self.kw
    }

    /// Pixels of one output channel.
    fn l(&self) -> usize {
        self.ho * self.wo
    }

    /// Whether `im2col` of a sample is the sample itself (a 1x1 convolution).
    fn pointwise(&self) -> bool {
        self.kh == 1 && self.kw == 1 && self.sh == 1 && self.sw == 1 && self.ph == 0 && self.pw == 0
    }

    /// The number of output pixels `im2col` is built for at a time: all of
    /// them when there is no buffer to fill, else whole output rows unless
    /// one row is already too many.
    fn tile(&self) -> usize {
        if self.pointwise() {
            return self.l();
        }
        let most = (COLUMN_ELEMENTS / self.k().max(1)).max(MIN_TILE);
        let whole_rows = most - most % self.wo;
        if whole_rows > 0 { whole_rows.min(self.l()) } else { most.min(self.l()) }
    }

    /// The output pixels, `tile` at a time.
    fn tiles(&self, tile: usize) -> impl Iterator<Item = Range<usize>> {
        let l = self.l();
        (0..l).step_by(tile).map(move |from| from..l.min(from + tile))
    }

    /// The output rows the pixels `at` lie in, each with the columns of it
    /// that are among them.
    #[inline(always)]
    fn rows_of(&self, at: Range<usize>) -> impl Iterator<Item = (usize, Range<usize>)> {
        let wo = self.wo;
        (at.start / wo..at.end.div_ceil(wo)).map(move |oh| {
            let row = oh * wo;
            (oh, at.start.max(row) - row..at.end.min(row + wo) - row)
        })
    }

    /// `im2col` of `sample` for the output pixels `at`: `[k, at.len()]`,
    /// row-major. A 1x1 convolution takes them all, and gets the sample back.
    ///
    /// # Safety
    /// `sample` is a readable `[ci, h, w]` and `buffer` holds `k * at.len()`
    /// initialised elements that nothing else touches, unless the convolution
    /// is pointwise.
    unsafe fn columns<T: Real>(&self, sample: *const T, buffer: *mut T, at: Range<usize>) -> *const T {
        if self.pointwise() {
            debug_assert_eq!(at, 0..self.l());
            return sample;
        }
        let (k, len, wo) = (self.k(), at.len(), self.wo);
        // Every tile of an image of ordinary width, and the faster loop.
        let whole_rows = at.start.is_multiple_of(wo) && len.is_multiple_of(wo);
        let (sample, out) = (Shared(sample as *mut T), Shared(buffer));
        par::split(k, len / COPIES_PER_NS, |rows| {
            // SAFETY: the caller's promise, and each row has one thread.
            let (x, col) = unsafe {
                (
                    std::slice::from_raw_parts(sample.at(0), self.ci * self.h * self.w),
                    std::slice::from_raw_parts_mut(out.at(rows.start * len), rows.len() * len),
                )
            };
            for (r, row) in rows.zip(col.chunks_exact_mut(len)) {
                let (ci, ky, kx) = (r / (self.kh * self.kw), r / self.kw % self.kh, r % self.kw);
                let plane = &x[ci * self.h * self.w..][..self.h * self.w];
                let ys = valid(self.ho, self.h, ky, self.sh, self.ph);
                let xs = valid(self.wo, self.w, kx, self.sw, self.pw);
                // The input row the taps of output row `oh` lie in.
                let src = |oh: usize| &plane[(oh * self.sh + ky - self.ph) * self.w..][..self.w];
                if whole_rows {
                    for (oh, out) in (at.start / wo..).zip(row.chunks_exact_mut(wo)) {
                        if !ys.contains(&oh) || xs.is_empty() {
                            out.fill(T::ZERO);
                            continue;
                        }
                        out[..xs.start].fill(T::ZERO);
                        out[xs.end..].fill(T::ZERO);
                        let first = xs.start * self.sw + kx - self.pw;
                        stepped(&mut out[xs.clone()], &src(oh)[first..], self.sw);
                    }
                    continue;
                }
                for (oh, cols) in self.rows_of(at.clone()) {
                    let out = &mut row[oh * wo + cols.start - at.start..][..cols.len()];
                    let inside = cols.start.max(xs.start)..cols.end.min(xs.end);
                    if !ys.contains(&oh) || inside.is_empty() {
                        out.fill(T::ZERO);
                        continue;
                    }
                    let (from, to) = (inside.start - cols.start, inside.end - cols.start);
                    out[..from].fill(T::ZERO);
                    out[to..].fill(T::ZERO);
                    let first = inside.start * self.sw + kx - self.pw;
                    stepped(&mut out[from..to], &src(oh)[first..], self.sw);
                }
            }
        });
        buffer
    }
}

/// Writes the convolution of `x` with `weight`, plus `bias` where it is not
/// null, to `out`.
///
/// # Safety
/// `x`, `weight` and `bias` (`[co]`) are readable row-major tensors of `g`'s
/// shapes, and `out` is a `[n, co, ho, wo]` that nothing else touches.
pub(crate) unsafe fn conv2d<T: Real>(g: &Conv, x: *const T, weight: *const T, bias: *const T, out: *mut T) {
    // SAFETY: the caller's promise.
    unsafe { conv2d_on(None, g.tile(), g, x, weight, bias, out) }
}

/// `conv2d` with the number of threads given, or `None` to decide by size,
/// and the number of output pixels in a tile (of a 1x1 convolution, all).
///
/// # Safety
/// As for `conv2d`.
unsafe fn conv2d_on<T: Real>(
    threads: Option<usize>,
    tile: usize,
    g: &Conv,
    x: *const T,
    weight: *const T,
    bias: *const T,
    out: *mut T,
) {
    let (k, l) = (g.k(), g.l());
    let out_len = g.co * l;
    if g.n == 0 || out_len == 0 {
        return;
    }
    let ns = (g.co * l).saturating_mul(k) / MACS_PER_NS + k * l / COPIES_PER_NS;
    let threads = threads_over(threads, g.n, ns.saturating_mul(g.n));
    let tile = if g.pointwise() { l } else { tile.clamp(1, l) };
    let col_len = if g.pointwise() { 0 } else { k * tile };
    let mut columns = vec![T::ZERO; col_len * threads];
    let columns = Shared(columns.as_mut_ptr());
    let (x, weight) = (Shared(x as *mut T), Shared(weight as *mut T));
    let (bias, out) = (Shared(bias as *mut T), Shared(out));
    par::split_into(threads, threads, |chunks| {
        for t in chunks {
            for s in g.n * t / threads..g.n * (t + 1) / threads {
                // SAFETY: the caller's promise; chunk `t` alone has buffer
                // `t` and sample `s`'s part of `out`.
                unsafe {
                    let w = Operand { data: weight.at(0) as *const T, rs: k as isize, cs: 1 };
                    let dst = out.at(s * out_len);
                    for at in g.tiles(tile) {
                        let (from, len) = (at.start, at.len());
                        let col = g.columns(x.at(s * g.ci * g.h * g.w), columns.at(t * col_len), at);
                        let col = Operand { data: col, rs: len as isize, cs: 1 };
                        cpu_matmul::matmul_into(w, col, dst.add(from), l, g.co, k, len);
                    }
                    if !bias.at(0).is_null() {
                        for (co, row) in std::slice::from_raw_parts_mut(dst, out_len).chunks_exact_mut(l).enumerate() {
                            let b = *bias.at(co);
                            for v in row {
                                *v = *v + b;
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Adds a sample's `[k, at.len()]` column gradient, that of the output pixels
/// `at`, back onto the input positions its values came from: the transpose of
/// `im2col`, for one input channel.
struct Fold<'a, T> {
    g: &'a Conv,
    col: &'a [T],
    at: Range<usize>,
    ci: usize,
    /// The input gradient of channel `ci`, `[h, w]`.
    plane: &'a mut [T],
}

impl<T: Real> Kernel for Fold<'_, T> {
    #[inline(always)]
    fn run(self) {
        let Fold { g, col, at, ci, plane } = self;
        let len = at.len();
        for ky in 0..g.kh {
            for kx in 0..g.kw {
                let row = &col[((ci * g.kh + ky) * g.kw + kx) * len..][..len];
                let ys = valid(g.ho, g.h, ky, g.sh, g.ph);
                let xs = valid(g.wo, g.w, kx, g.sw, g.pw);
                for (oh, cols) in g.rows_of(at.clone()) {
                    let inside = cols.start.max(xs.start)..cols.end.min(xs.end);
                    if !ys.contains(&oh) || inside.is_empty() {
                        continue;
                    }
                    let src = &row[oh * g.wo + inside.start - at.start..][..inside.len()];
                    let first = inside.start * g.sw + kx - g.pw;
                    let dst = &mut plane[(oh * g.sh + ky - g.ph) * g.w + first..];
                    if g.sw == 1 {
                        for (d, &v) in dst[..src.len()].iter_mut().zip(src) {
                            *d = *d + v;
                        }
                    } else {
                        for (d, &v) in dst.iter_mut().step_by(g.sw).zip(src) {
                            *d = *d + v;
                        }
                    }
                }
            }
        }
    }
}

/// Eight running sums of a plane, in f64.
struct PlaneSum<'a, T> {
    plane: &'a [T],
    sums: &'a mut [f64; 8],
}

impl<T: Real> Kernel for PlaneSum<'_, T> {
    #[inline(always)]
    fn run(self) {
        let (chunks, rest) = self.plane.as_chunks::<8>();
        for chunk in chunks {
            for (s, &v) in self.sums.iter_mut().zip(chunk) {
                *s += v.wide();
            }
        }
        for (s, &v) in self.sums.iter_mut().zip(rest) {
            *s += v.wide();
        }
    }
}

/// The gradients of `conv2d` for the output gradient `dy`. A null `dx`, `dw`
/// or `db` is not wanted and not computed.
///
/// # Safety
/// `dy` is `[n, co, ho, wo]`, `x` and `weight` are of `g`'s shapes, all
/// readable and row-major. Each gradient given (`dx` as `x`, `dw` as `weight`,
/// `db` `[co]`) is zeroed and nothing else touches it.
pub(crate) unsafe fn conv2d_backward<T: Real>(
    g: &Conv,
    dy: *const T,
    x: *const T,
    weight: *const T,
    dx: *mut T,
    dw: *mut T,
    db: *mut T,
) {
    // SAFETY: the caller's promise.
    unsafe { conv2d_backward_on(None, g.tile(), g, dy, x, weight, dx, dw, db) }
}

/// `conv2d_backward` with the number of threads and the tile given, as for
/// `conv2d_on`. `dw`'s bits depend on the tile, `dx`'s too.
///
/// # Safety
/// As for `conv2d_backward`.
#[allow(clippy::too_many_arguments)]
unsafe fn conv2d_backward_on<T: Real>(
    threads: Option<usize>,
    tile: usize,
    g: &Conv,
    dy: *const T,
    x: *const T,
    weight: *const T,
    dx: *mut T,
    dw: *mut T,
    db: *mut T,
) {
    let (k, l, n) = (g.k(), g.l(), g.n);
    if !db.is_null() {
        for co in 0..g.co {
            let mut sums = [0.0; 8];
            for s in 0..n {
                // SAFETY: that plane of `dy`.
                let plane = unsafe { std::slice::from_raw_parts(dy.add((s * g.co + co) * l), l) };
                widest(PlaneSum { plane, sums: &mut sums });
            }
            // SAFETY: `db` has `co` elements.
            unsafe { *db.add(co) = T::narrow(sums.iter().sum()) };
        }
    }
    let (want_dx, want_dw) = (!dx.is_null(), !dw.is_null());
    if !(want_dx || want_dw) || n == 0 || g.co * l == 0 || k == 0 {
        return;
    }

    let size = g.co * k;
    // Of the shapes only, never of the thread count: `dw`'s bits depend on it.
    let mut blocks = n.min(BLOCKS);
    if want_dw {
        blocks = blocks.min((PARTIAL_ELEMENTS / size).max(1));
    }
    let product = (g.co * l).saturating_mul(k) / MACS_PER_NS;
    let ns = product.saturating_mul(want_dx as usize + want_dw as usize) + k * l / COPIES_PER_NS;
    let threads = threads_over(threads, blocks, ns.saturating_mul(n));

    let tile = if g.pointwise() { l } else { tile.clamp(1, l) };
    let col_len = if g.pointwise() { 0 } else { k * tile };
    let partial_len = if want_dw { size } else { 0 };
    let slots = if threads > 1 { blocks } else { 1 };
    let mut columns = vec![T::ZERO; col_len * threads];
    let mut terms = vec![T::ZERO; partial_len * threads];
    let mut partials = vec![T::ZERO; partial_len * slots];
    let columns = Shared(columns.as_mut_ptr());
    let terms = Shared(terms.as_mut_ptr());
    let partials_at = Shared(partials.as_mut_ptr());
    let (dy, x, weight) = (Shared(dy as *mut T), Shared(x as *mut T), Shared(weight as *mut T));
    let dx = Shared(dx);

    // Block `b`, on thread `t`: the input gradient of its samples, and the sum
    // of their weight gradients into partial sum `slot`.
    let block = |b: usize, t: usize, slot: usize| {
        let samples = n * b / blocks..n * (b + 1) / blocks;
        let first = samples.start;
        for (s, at) in samples.flat_map(|s| g.tiles(tile).map(move |at| (s, at))) {
            let (from, len) = (at.start, at.len());
            // SAFETY: the caller's promise; thread `t` alone has buffers `t`,
            // and this block alone has `slot` and its samples' part of `dx`.
            unsafe {
                let grad = Operand { data: dy.at(s * g.co * l + from) as *const T, rs: l as isize, cs: 1 };
                let col = columns.at(t * col_len);
                if want_dw {
                    let col = g.columns(x.at(s * g.ci * g.h * g.w), col, at.clone());
                    let col_t = Operand { data: col, rs: 1, cs: len as isize };
                    let sum = partials_at.at(slot * size);
                    let begins = s == first && from == 0;
                    let into = if begins { sum } else { terms.at(t * size) };
                    cpu_matmul::matmul(grad, col_t, into, &[], g.co, len, k);
                    if !begins {
                        add_to(
                            std::slice::from_raw_parts_mut(sum, size),
                            std::slice::from_raw_parts(into, size),
                        );
                    }
                }
                if want_dx {
                    let w_t = Operand { data: weight.at(0) as *const T, rs: 1, cs: k as isize };
                    let dx = dx.at(s * g.ci * g.h * g.w);
                    if g.pointwise() {
                        cpu_matmul::matmul(w_t, grad, dx, &[], k, g.co, l);
                    } else {
                        cpu_matmul::matmul(w_t, grad, col, &[], k, g.co, len);
                        let plane = g.h * g.w;
                        let (col, dx) = (Shared(col), Shared(dx));
                        par::split(g.ci, g.kh * g.kw * len / COPIES_PER_NS, |channels| {
                            for ci in channels {
                                // SAFETY: the columns written above, and a
                                // channel of `dx` that this thread alone has.
                                let (col, plane) = (
                                    std::slice::from_raw_parts(col.at(0), k * len),
                                    std::slice::from_raw_parts_mut(dx.at(ci * plane), plane),
                                );
                                widest(Fold { g, col, at: at.clone(), ci, plane });
                            }
                        });
                    }
                }
            }
        }
    };
    let add_partial = |slot: usize| {
        if want_dw {
            // SAFETY: `dw` is a weight-shaped tensor, and the blocks writing
            // this slot have finished.
            unsafe {
                add_to(
                    std::slice::from_raw_parts_mut(dw, size),
                    std::slice::from_raw_parts(partials_at.at(slot * size), size),
                );
            }
        }
    };
    if threads > 1 {
        par::split_into(threads, threads, |chunks| {
            for t in chunks {
                for b in blocks * t / threads..blocks * (t + 1) / threads {
                    block(b, t, b);
                }
            }
        });
        for b in 0..blocks {
            add_partial(b);
        }
    } else {
        for b in 0..blocks {
            block(b, 0, 0);
            add_partial(0);
        }
    }
}

// === Pooling ===

/// The shape of one 2-D pooling: `planes` inputs of `h` by `w`, each giving
/// `ho` by `wo`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Window {
    pub(crate) planes: usize,
    pub(crate) h: usize,
    pub(crate) w: usize,
    pub(crate) kh: usize,
    pub(crate) kw: usize,
    pub(crate) sh: usize,
    pub(crate) sw: usize,
    pub(crate) ph: usize,
    pub(crate) pw: usize,
    pub(crate) ho: usize,
    pub(crate) wo: usize,
}

/// The part of the window at `at` of the padded input that lies in `0..len`.
#[inline(always)]
fn inside(at: usize, kernel: usize, pad: usize, len: usize) -> Range<usize> {
    let end = (at + kernel).saturating_sub(pad).min(len);
    at.saturating_sub(pad).min(end)..end
}

impl Window {
    /// The input rows that the windows of output row `oh` cover.
    #[inline(always)]
    fn rows(&self, oh: usize) -> Range<usize> {
        inside(oh * self.sh, self.kh, self.ph, self.h)
    }

    /// The input columns that the windows of output column `ow` cover.
    #[inline(always)]
    fn cols(&self, ow: usize) -> Range<usize> {
        inside(ow * self.sw, self.kw, self.pw, self.w)
    }

    /// The output columns whose windows lie wholly inside the input's columns.
    fn inner_cols(&self) -> Range<usize> {
        let from = self.pw.div_ceil(self.sw).min(self.wo);
        let to = (self.w + self.pw).checked_sub(self.kw).map_or(0, |last| last / self.sw + 1);
        from..to.clamp(from, self.wo)
    }
}

/// Windows pooled side by side in one vector.
const LANES: usize = 8;

/// The maximum of one window and its offset in the plane (`usize::MAX` for a
/// window without a value). A greater value replaces the maximum, and a NaN
/// replaces anything, as in PyTorch, so that a window with several has the
/// last one's offset.
#[inline(always)]
fn max_one<T: Real>(g: &Window, plane: &[T], rows: Range<usize>, cols: Range<usize>) -> (T, usize) {
    let (mut max, mut at) = (T::NEG_INFINITY, usize::MAX);
    for y in rows.clone() {
        for (x, &v) in cols.clone().zip(&plane[y * g.w..][cols.clone()]) {
            if (v > max) | v.is_nan() {
                (max, at) = (v, y * g.w + x);
            }
        }
    }
    // Nothing is greater than -inf: a window of only -inf takes its first value.
    if at == usize::MAX && !rows.is_empty() && !cols.is_empty() {
        at = rows.start * g.w + cols.start;
    }
    (max, at)
}

/// `max_one` for `LANES` windows side by side, the first of which starts at
/// column `left`, none reaching past the input's columns. `plane` has fewer
/// than `u32::MAX` values. The offsets are `usize::MAX` unless `AT`.
#[inline(always)]
fn max_lanes<T: Real, const AT: bool>(g: &Window, plane: &[T], rows: Range<usize>, left: usize) -> ([T; LANES], [usize; LANES]) {
    let mut max = [T::NEG_INFINITY; LANES];
    // 32 bits, so that the offsets fill no more vectors than the values.
    let mut at = [u32::MAX; LANES];
    for y in rows.clone() {
        for kx in 0..g.kw {
            let first = y * g.w + left + kx;
            let src = &plane[first..][..(LANES - 1) * g.sw + 1];
            let mut v = [T::ZERO; LANES];
            match g.sw {
                1 => v.copy_from_slice(src),
                2 => {
                    for (v, pair) in v.iter_mut().zip(src.as_chunks::<2>().0) {
                        *v = pair[0];
                    }
                    v[LANES - 1] = src[2 * (LANES - 1)];
                }
                step => {
                    for (v, &x) in v.iter_mut().zip(src.iter().step_by(step)) {
                        *v = x;
                    }
                }
            }
            let (first, step) = (first as u32, g.sw as u32);
            for (l, ((max, at), v)) in max.iter_mut().zip(&mut at).zip(v).enumerate() {
                let take = (v > *max) | v.is_nan();
                *max = if take { v } else { *max };
                if AT {
                    *at = if take { first + l as u32 * step } else { *at };
                }
            }
        }
    }
    let at = std::array::from_fn(|l| match at[l] {
        // No value was greater than -inf: the window's first, if it has one.
        u32::MAX if rows.is_empty() => usize::MAX,
        u32::MAX => rows.start * g.w + left + l * g.sw,
        at => at as usize,
    });
    (max, at)
}

/// One output row of `maxpool2d`: `plane`, which starts at `base` in the
/// input, pooled by the windows of output row `oh`. `argmax` is written only
/// if `AT`.
#[inline(always)]
fn max_row<T: Real, const AT: bool>(g: &Window, plane: &[T], base: usize, oh: usize, out: &mut [T], argmax: &mut [usize]) {
    let rows = g.rows(oh);
    let inner = g.inner_cols();
    let lanes = inner.len() >= LANES && plane.len() < u32::MAX as usize;
    if lanes {
        let mut ow = inner.start;
        while ow < inner.end {
            // The last group overlaps the one before it.
            let first = ow.min(inner.end - LANES);
            let (max, at) = max_lanes::<T, AT>(g, plane, rows.clone(), first * g.sw - g.pw);
            out[first..first + LANES].copy_from_slice(&max);
            if AT {
                for (a, at) in argmax[first..first + LANES].iter_mut().zip(at) {
                    *a = if at == usize::MAX { at } else { base + at };
                }
            }
            ow += LANES;
        }
    }
    // The windows that reach into the padding, or all of a short row.
    let done = if lanes { inner } else { 0..0 };
    for ow in (0..done.start).chain(done.end..g.wo) {
        let (max, at) = max_one(g, plane, rows.clone(), g.cols(ow));
        out[ow] = max;
        if AT {
            argmax[ow] = if at == usize::MAX { at } else { base + at };
        }
    }
}

/// `max_row` for 2 by 2 windows two apart without padding, the common case:
/// `top` and `bottom` are the two input rows, which start at `base` in the
/// input and `w` apart. Every window has all its values, so its first is taken
/// whatever it is, and then each of the others that `max_one` would take.
#[inline(always)]
fn max_pairs<T: Real, const AT: bool>(top: &[T], bottom: &[T], base: usize, w: usize, out: &mut [T], argmax: &mut [usize]) {
    let pairs = top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0);
    for (ow, (out, (top, bottom))) in out.iter_mut().zip(pairs).enumerate() {
        let (mut max, mut at) = (top[0], 0);
        for (v, offset) in [(top[1], 1), (bottom[0], w), (bottom[1], w + 1)] {
            let take = (v > max) | v.is_nan();
            max = if take { v } else { max };
            if AT {
                at = if take { offset } else { at };
            }
        }
        *out = max;
        if AT {
            argmax[ow] = base + 2 * ow + at;
        }
    }
}

/// The output rows `rows` of `maxpool2d`, counted across the planes.
struct MaxRows<'a, T, const AT: bool> {
    g: &'a Window,
    x: *const T,
    out: Shared<T>,
    argmax: Shared<usize>,
    rows: Range<usize>,
}

impl<T: Real, const AT: bool> Kernel for MaxRows<'_, T, AT> {
    #[inline(always)]
    fn run(self) {
        let MaxRows { g, x, out, argmax, rows } = self;
        let pairs = (g.kh, g.kw, g.sh, g.sw, g.ph, g.pw) == (2, 2, 2, 2, 0, 0);
        for row in rows {
            let (p, oh) = (row / g.ho, row % g.ho);
            let base = p * g.h * g.w;
            // SAFETY: `maxpool2d`'s caller's promise, and each row has one
            // thread.
            let (plane, out, argmax): (&[T], &mut [T], &mut [usize]) = unsafe {
                (
                    std::slice::from_raw_parts(x.add(base), g.h * g.w),
                    std::slice::from_raw_parts_mut(out.at(row * g.wo), g.wo),
                    if AT { std::slice::from_raw_parts_mut(argmax.at(row * g.wo), g.wo) } else { &mut [] },
                )
            };
            if pairs {
                let top = 2 * oh * g.w;
                let (top_row, bottom_row) = (&plane[top..][..g.w], &plane[top + g.w..][..g.w]);
                max_pairs::<T, AT>(top_row, bottom_row, base + top, g.w, out, argmax);
            } else {
                max_row::<T, AT>(g, plane, base, oh, out, argmax);
            }
        }
    }
}

struct SumRow<'a, T> {
    g: &'a Window,
    plane: &'a [T],
    oh: usize,
    out: &'a mut [T],
    /// The window's size, padding included.
    area: T,
}

impl<T: Real + std::ops::Div<Output = T>> Kernel for SumRow<'_, T> {
    #[inline(always)]
    fn run(self) {
        let SumRow { g, plane, oh, out, area } = self;
        for (ow, out) in out.iter_mut().enumerate() {
            let mut sum = T::ZERO;
            for y in g.rows(oh) {
                for &v in &plane[y * g.w..][g.cols(ow)] {
                    sum = sum + v;
                }
            }
            *out = sum / area;
        }
    }
}

/// Writes each window's maximum to `out`, and to `argmax`, unless it is null,
/// the input offset it came from: `usize::MAX` for a window that lies wholly
/// in the padding, whose maximum is -inf.
///
/// # Safety
/// `x` is `[planes, h, w]`; `out`, and `argmax` if given, are initialised
/// `[planes, ho, wo]` that nothing else touches.
pub(crate) unsafe fn maxpool2d<T: Real>(g: &Window, x: *const T, out: *mut T, argmax: *mut usize) {
    let tracked = !argmax.is_null();
    let (x, out, argmax) = (Shared(x as *mut T), Shared(out), Shared(argmax));
    let ns = g.wo * g.kh * g.kw;
    par::split(g.planes * g.ho, ns, |rows| {
        // Bound whole, so that the closure takes the `Shared`, not its pointer.
        let (x, out, argmax) = (x, out, argmax);
        let x = x.0 as *const T;
        if tracked {
            widest(MaxRows::<T, true> { g, x, out, argmax, rows });
        } else {
            widest(MaxRows::<T, false> { g, x, out, argmax, rows });
        }
    });
}

/// Writes each window's mean to `out`, the padding counting as zeros.
///
/// # Safety
/// As for `maxpool2d`.
pub(crate) unsafe fn avgpool2d<T: Real + std::ops::Div<Output = T>>(g: &Window, x: *const T, out: *mut T) {
    let (x, out) = (Shared(x as *mut T), Shared(out));
    let area = T::narrow((g.kh * g.kw) as f64);
    par::split(g.planes * g.ho, g.wo * g.kh * g.kw, |rows| {
        for row in rows {
            let (p, oh) = (row / g.ho, row % g.ho);
            // SAFETY: the caller's promise, and each row has one thread.
            unsafe {
                widest(SumRow {
                    g,
                    plane: std::slice::from_raw_parts(x.at(p * g.h * g.w), g.h * g.w),
                    oh,
                    out: std::slice::from_raw_parts_mut(out.at(row * g.wo), g.wo),
                    area,
                });
            }
        }
    });
}

#[cfg(test)]
#[path = "conv_tests.rs"]
mod tests;
