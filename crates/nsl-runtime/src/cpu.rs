//! CPU implementations of tensor operations.
//! These are the original implementations extracted from tensor.rs.

use std::ffi::c_void;
use std::ops::Range;

use smallvec::{smallvec, SmallVec};

use crate::elementwise::{self, Kernel, CHEAP, HALF};
use crate::memory::{checked_alloc, checked_alloc_zeroed};
use crate::par::Shared;
use crate::tensor::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, NslTensor, DTYPE_BF16,
    DTYPE_FP16,
};

/// How one elementwise op walks its (contiguous) operands: the broadcast
/// output shape and, per output dim, the flat stride into each operand — 0 on
/// a dim that operand broadcasts along. Inline for up to four dims, so
/// planning an op allocates nothing. The three dtype paths each carried a
/// copy of this logic that built five scratch `Vec`s per call and, per
/// element, recomputed the trailing-dim products twice per dim (once for the
/// `/`, once for the `%`) — O(len · ndim²) with a division in it, on a path
/// whose whole point at small shapes is the fixed cost.
pub(crate) struct BroadcastPlan {
    out_shape: SmallVec<[i64; 4]>,
    a_strides: SmallVec<[usize; 4]>,
    b_strides: SmallVec<[usize; 4]>,
    out_len: usize,
    /// Both operands have exactly the output shape, so every operand index is
    /// the output index and the walk is a flat loop.
    same_shape: bool,
}

impl BroadcastPlan {
    /// Right-align both shapes (NumPy rules) and derive the output. Aborts
    /// with the established message on a dim that neither matches nor is 1;
    /// `what` is the path's suffix in it (`""`, `" f16"`).
    pub(crate) fn new(a: &NslTensor, b: &NslTensor, what: &str) -> Self {
        // The common case needs no padding or merging.
        if a.shape_eq(b) {
            let out_shape: SmallVec<[i64; 4]> = (0..a.ndim as usize).map(|i| unsafe { *a.shape.add(i) }).collect();
            let out_len = out_shape.iter().product::<i64>() as usize;
            let strides = Self::operand_strides(&out_shape);
            let (a_strides, b_strides) = (strides.clone(), strides);
            return BroadcastPlan { out_shape, a_strides, b_strides, out_len, same_shape: true };
        }

        let a_ndim = a.ndim as usize;
        let b_ndim = b.ndim as usize;
        let out_ndim = a_ndim.max(b_ndim);

        let mut a_shape: SmallVec<[i64; 4]> = smallvec![1; out_ndim];
        let mut b_shape: SmallVec<[i64; 4]> = smallvec![1; out_ndim];
        for i in 0..a_ndim {
            a_shape[out_ndim - a_ndim + i] = unsafe { *a.shape.add(i) };
        }
        for i in 0..b_ndim {
            b_shape[out_ndim - b_ndim + i] = unsafe { *b.shape.add(i) };
        }

        let mut out_shape: SmallVec<[i64; 4]> = smallvec![0; out_ndim];
        for i in 0..out_ndim {
            let da = a_shape[i];
            let db = b_shape[i];
            out_shape[i] = if da == db {
                da
            } else if da == 1 {
                db
            } else if db == 1 {
                da
            } else {
                crate::nsl_log!(ERROR, "nsl", "nsl: tensor shape mismatch in elementwise op{what} (dim {i}: {da} vs {db})\n  full a_shape={a_shape:?}\n  full b_shape={b_shape:?}"
                );
                std::process::abort();
            };
        }
        let out_len = out_shape.iter().product::<i64>() as usize;

        let a_strides = Self::operand_strides(&a_shape);
        let b_strides = Self::operand_strides(&b_shape);

        BroadcastPlan { out_shape, a_strides, b_strides, out_len, same_shape: false }
    }

    /// Contiguous strides of an operand whose shape, padded to the output's
    /// rank, is `shape`: zero where it broadcasts.
    fn operand_strides(shape: &[i64]) -> SmallVec<[usize; 4]> {
        let mut strides: SmallVec<[usize; 4]> = smallvec![0; shape.len()];
        let mut s = 1usize;
        for i in (0..shape.len()).rev() {
            if shape[i] > 1 {
                strides[i] = s;
            }
            s *= shape[i] as usize;
        }
        strides
    }

    fn out_ndim(&self) -> usize {
        self.out_shape.len()
    }

    /// The output's shape and row-major strides, allocated as the result
    /// tensor will own them.
    fn alloc_out_shape_strides(&self) -> (*mut i64, *mut i64) {
        let nd = self.out_ndim();
        let shape = checked_alloc(nd * std::mem::size_of::<i64>()) as *mut i64;
        for (i, &s) in self.out_shape.iter().enumerate() {
            unsafe { *shape.add(i) = s };
        }
        let strides = NslTensor::compute_strides(shape, nd as i64);
        (shape, strides)
    }

    /// Visit every output element in row-major order as
    /// `visit(out_idx, a_idx, b_idx)`. An odometer over the output
    /// coordinates: one add per operand per element and a carry when a dim
    /// wraps, producing exactly the `(a_idx, b_idx)` that decomposing
    /// `out_idx` by division would.
    ///
    /// The kernels walk whole runs instead ([`Runs`]); the tests hold the two
    /// to the same indices.
    #[cfg(test)]
    fn for_each(&self, visit: impl Fn(usize, usize, usize) + Sync + Copy) {
        if self.same_shape {
            crate::par::split(self.out_len, 1, |r| {
                let local = visit;
                for i in r {
                    local(i, i, i);
                }
            });
            return;
        }
        let nd = self.out_ndim();
        let mut coord: SmallVec<[usize; 4]> = smallvec![0; nd];
        let mut a_idx = 0usize;
        let mut b_idx = 0usize;
        for flat in 0..self.out_len {
            visit(flat, a_idx, b_idx);
            let mut d = nd;
            while d > 0 {
                d -= 1;
                coord[d] += 1;
                a_idx += self.a_strides[d];
                b_idx += self.b_strides[d];
                if coord[d] < self.out_shape[d] as usize {
                    break;
                }
                a_idx -= self.a_strides[d] * coord[d];
                b_idx -= self.b_strides[d] * coord[d];
                coord[d] = 0;
            }
        }
    }

    /// The walk as straight runs. Dims of one element are dropped, and
    /// neighbours that the same operands broadcast along are merged, so that
    /// e.g. `[b, t, d] + [d]` is `b * t` runs of `d` elements.
    fn runs(&self) -> Runs {
        let mut dims: SmallVec<[(usize, usize, usize); 4]> = SmallVec::new();
        for d in 0..self.out_ndim() {
            let size = self.out_shape[d] as usize;
            if size == 1 {
                continue;
            }
            let (a, b) = (self.a_strides[d], self.b_strides[d]);
            match dims.last_mut() {
                // Merged, the dim steps by the inner one's strides.
                Some(last) if (last.1 != 0) == (a != 0) && (last.2 != 0) == (b != 0) => {
                    *last = (last.0 * size, a, b);
                }
                _ => dims.push((size, a, b)),
            }
        }
        // Only the operands' own last dims are left innermost, with stride 1.
        let (len, a_step, b_step) = dims.pop().unwrap_or((1, 1, 1));
        Runs { len, a_step, b_step, outer: dims }
    }

    /// `out = op(a, b)` over contiguous operands of the planned shapes, `cost`
    /// as in [`elementwise::split`], on several threads when it is large.
    ///
    /// # Safety
    /// `a` and `b` hold the operands' elements and `out` room for `out_len`,
    /// overlapping neither.
    pub(crate) unsafe fn apply<T: Copy + Send>(
        &self,
        a: *const T,
        b: *const T,
        out: *mut T,
        cost: usize,
        op: impl Fn(T, T) -> T + Sync + Copy,
    ) {
        if self.same_shape {
            // SAFETY: the caller's contract; every index is the output's.
            return unsafe { elementwise::zip(a, b, out, self.out_len, cost, op) };
        }
        let runs = self.runs();
        let (a, b, out) = (Shared(a as *mut T), Shared(b as *mut T), Shared(out));
        elementwise::split(self.out_len, cost, &|range| {
            let (a, b, out) = (a, b, out);
            elementwise::widest(Broadcast { runs: &runs, range, a: a.0, b: b.0, out: out.0, op });
        });
    }
}

/// A broadcast walk as runs of consecutive output elements.
struct Runs {
    /// Elements in a run.
    len: usize,
    /// How far each operand moves from one element of a run to the next: 0 if
    /// it broadcasts along the run, else 1.
    a_step: usize,
    b_step: usize,
    /// The dims around the run, outermost first: size and the two strides.
    outer: SmallVec<[(usize, usize, usize); 4]>,
}

impl Runs {
    /// The pieces that make up the output elements in `range`, which may start
    /// and end inside a run.
    fn pieces(&self, range: Range<usize>) -> Pieces<'_> {
        let mut coord: SmallVec<[usize; 4]> = smallvec![0; self.outer.len()];
        let (mut a_at, mut b_at, mut offset) = (0, 0, 0);
        if !range.is_empty() {
            offset = range.start % self.len;
            let mut run = range.start / self.len;
            for d in (0..self.outer.len()).rev() {
                let (size, a, b) = self.outer[d];
                coord[d] = run % size;
                run /= size;
                a_at += coord[d] * a;
                b_at += coord[d] * b;
            }
        }
        Pieces { runs: self, coord, a_at, b_at, offset, at: range.start, end: range.end }
    }
}

/// One stretch of a run: output `out + i` reads `a + i * a_step` and
/// `b + i * b_step`, for `i < len`.
#[derive(Debug, Clone, Copy)]
struct Piece {
    out: usize,
    a: usize,
    b: usize,
    len: usize,
}

struct Pieces<'a> {
    runs: &'a Runs,
    /// Where the current run is along each outer dim, and where it starts in
    /// each operand.
    coord: SmallVec<[usize; 4]>,
    a_at: usize,
    b_at: usize,
    /// Elements of the current run before the next piece.
    offset: usize,
    at: usize,
    end: usize,
}

impl Iterator for Pieces<'_> {
    type Item = Piece;

    #[inline]
    fn next(&mut self) -> Option<Piece> {
        if self.at >= self.end {
            return None;
        }
        let runs = self.runs;
        let len = (runs.len - self.offset).min(self.end - self.at);
        let piece = Piece {
            out: self.at,
            a: self.a_at + self.offset * runs.a_step,
            b: self.b_at + self.offset * runs.b_step,
            len,
        };
        self.at += len;
        self.offset = 0;
        for d in (0..runs.outer.len()).rev() {
            let (size, a, b) = runs.outer[d];
            self.coord[d] += 1;
            self.a_at += a;
            self.b_at += b;
            if self.coord[d] < size {
                break;
            }
            self.a_at -= a * size;
            self.b_at -= b * size;
            self.coord[d] = 0;
        }
        Some(piece)
    }
}

/// One thread's share of a broadcast op.
struct Broadcast<'a, T, F> {
    runs: &'a Runs,
    range: Range<usize>,
    a: *const T,
    b: *const T,
    out: *mut T,
    op: F,
}

impl<T: Copy, F: Fn(T, T) -> T + Copy> Kernel for Broadcast<'_, T, F> {
    #[inline(always)]
    fn run(self) {
        let Broadcast { runs, range, a, b, out, op } = self;
        let pieces = runs.pieces(range);
        // SAFETY (all three loops): `BroadcastPlan::apply`'s contract. The
        // plan's indices are in bounds, and each thread has its own range of
        // the output.
        match (runs.a_step, runs.b_step) {
            (0, _) => {
                for p in pieces {
                    unsafe {
                        let x = *a.add(p.a);
                        elementwise::map_run(b.add(p.b), out.add(p.out), p.len, |y| op(x, y));
                    }
                }
            }
            (_, 0) => {
                for p in pieces {
                    unsafe {
                        let y = *b.add(p.b);
                        elementwise::map_run(a.add(p.a), out.add(p.out), p.len, |x| op(x, y));
                    }
                }
            }
            _ => {
                for p in pieces {
                    unsafe { elementwise::zip_run(a.add(p.a), b.add(p.b), out.add(p.out), p.len, op) };
                }
            }
        }
    }
}

/// Elementwise binary op with NumPy-style broadcasting: `f64_op` for f64,
/// `f32_op` for f32, f16 and bf16.
///
/// Generic over the ops, so that each operation gets its own loops. Through a
/// function pointer a loop makes a call per element unless the optimiser
/// happens to copy it for each caller, which cost a factor of 2.7 when it
/// stopped doing so.
pub(crate) fn tensor_elementwise_op(
    a_ptr: i64,
    b_ptr: i64,
    f32_op: impl Fn(f32, f32) -> f32 + Sync + Copy,
    f64_op: impl Fn(f64, f64) -> f64 + Sync + Copy,
) -> i64 {
    let a = NslTensor::from_ptr_ref(a_ptr);
    let b = NslTensor::from_ptr_ref(b_ptr);

    // The operands share a dtype (C5 step 4): `nsl_tensor_{add,sub,mul,div}`
    // refuse a mismatch at entry, and so does this, for any direct caller.
    // There used to be an "f32 wins" rule here -- either side f32 gave an f32
    // result, the other side narrowed -- and 16-bit pairs mixed f16 with bf16.
    if a.dtype != b.dtype {
        crate::fatal::mixed_dtypes("tensor_elementwise_op", a.dtype, b.dtype);
    }
    if a.dtype == DTYPE_FP16 || a.dtype == DTYPE_BF16 {
        return tensor_elementwise_op_f16_impl(a_ptr, b_ptr, a.dtype, f32_op);
    }
    if a.dtype == 1 {
        return tensor_elementwise_op_f32_impl(a_ptr, b_ptr, f32_op);
    }
    if a.dtype != 0 {
        crate::fatal::unsupported_dtype("tensor_elementwise_op", a.dtype);
    }

    let plan = BroadcastPlan::new(a, b, "");
    let (shape, strides) = plan.alloc_out_shape_strides();
    let data = checked_alloc(plan.out_len * std::mem::size_of::<f64>()) as *mut f64;
    // SAFETY: the operands are contiguous and `data` has `out_len` elements.
    unsafe { plan.apply(a.data_f64(), b.data_f64(), data, CHEAP, f64_op) };

    let result = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        plan.out_ndim() as i64,
        plan.out_len as i64,
        0,
        0,
        1,
        0,
    ));
    crate::math::track_alloc(plan.out_len * std::mem::size_of::<f64>());
    Box::into_raw(result) as i64
}

/// Elementwise binary op with NumPy-style broadcasting (f32 path).
pub(crate) fn tensor_elementwise_op_f32_impl(a_ptr: i64, b_ptr: i64, op: impl Fn(f32, f32) -> f32 + Sync + Copy) -> i64 {
    let a = NslTensor::from_ptr_ref(a_ptr);
    let b = NslTensor::from_ptr_ref(b_ptr);

    let plan = BroadcastPlan::new(a, b, "");
    let (shape, strides) = plan.alloc_out_shape_strides();
    let data = checked_alloc(plan.out_len * std::mem::size_of::<f32>()) as *mut f32;

    // Both operands are f32 (`tensor_elementwise_op` refuses mixed dtypes).
    // SAFETY: the operands are contiguous and `data` has `out_len` elements.
    unsafe { plan.apply(a.data_f32(), b.data_f32(), data, CHEAP, op) };

    let result = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        plan.out_ndim() as i64,
        plan.out_len as i64,
        0,
        1,
        1,
        0,
    ));
    crate::math::track_alloc(plan.out_len * std::mem::size_of::<f32>());
    Box::into_raw(result) as i64
}

/// Elementwise binary op with NumPy-style broadcasting (f16/bf16 path).
///
/// Both inputs and the output are `out_dtype`, f16 or bf16 (the
/// `tensor_elementwise_op` dispatcher refuses mixed dtypes). Math is performed
/// in f32, which neither format has native Rust arithmetic for: inputs are
/// widened with `f16_bits_to_f32` / `bf16_bits_to_f32` and the result is
/// narrowed back with `f32_to_f16_bits` / `f32_to_bf16_bits`.
pub(crate) fn tensor_elementwise_op_f16_impl(
    a_ptr: i64,
    b_ptr: i64,
    out_dtype: u16,
    op: impl Fn(f32, f32) -> f32 + Sync + Copy,
) -> i64 {
    let a = NslTensor::from_ptr_ref(a_ptr);
    let b = NslTensor::from_ptr_ref(b_ptr);

    let plan = BroadcastPlan::new(a, b, " f16");
    let (shape, strides) = plan.alloc_out_shape_strides();
    let data = checked_alloc(plan.out_len * std::mem::size_of::<u16>()) as *mut u16;

    let widen = move |bits: u16| -> f32 {
        if out_dtype == DTYPE_FP16 { f16_bits_to_f32(bits) } else { bf16_bits_to_f32(bits) }
    };
    let narrow = move |v: f32| -> u16 {
        if out_dtype == DTYPE_FP16 {
            f32_to_f16_bits(v)
        } else {
            f32_to_bf16_bits(v)
        }
    };

    // SAFETY: the operands are contiguous and `data` has `out_len` elements.
    unsafe {
        plan.apply(a.data as *const u16, b.data as *const u16, data, HALF, move |x, y| {
            narrow(op(widen(x), widen(y)))
        })
    };

    let result = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        plan.out_ndim() as i64,
        plan.out_len as i64,
        0,
        out_dtype,
        1,
        0,
    ));
    crate::math::track_alloc(plan.out_len * std::mem::size_of::<u16>());
    Box::into_raw(result) as i64
}

// ---------------------------------------------------------------------------
// Fused elementwise operations
// ---------------------------------------------------------------------------

/// Op codes for fused elementwise chains.
/// Encoded as i64 values passed from codegen via an NslList.
pub const FUSED_OP_ADD: i64 = 0;
pub const FUSED_OP_MUL: i64 = 1;
pub const FUSED_OP_SUB: i64 = 2;
pub const FUSED_OP_DIV: i64 = 3;
pub const FUSED_OP_RELU: i64 = 4;
pub const FUSED_OP_SIGMOID: i64 = 5;
pub const FUSED_OP_TANH: i64 = 6;
pub const FUSED_OP_NEG: i64 = 7;
pub const FUSED_OP_EXP: i64 = 8;
pub const FUSED_OP_LOG: i64 = 9;
pub const FUSED_OP_SQRT: i64 = 10;
pub const FUSED_OP_ABS: i64 = 11;
pub const FUSED_OP_GELU: i64 = 12;
pub const FUSED_OP_SILU: i64 = 13;

/// Elements of a fused chain worked on together. They stay in the L1 cache
/// from one op to the next.
const FUSED_BLOCK: usize = 1024;

/// A type the fused loops compute in.
trait FusedScalar: Copy + Send + Sync + 'static {
    /// `FUSED_BLOCK` zeros: the right operand of every op after the first.
    const ZEROS: &'static [Self];

    /// Replaces each `x` in `acc` by `x op r`, with `r` from the same place
    /// in `rhs`. Unary ops ignore `r`. An unknown code changes nothing.
    fn apply(op: i64, acc: &mut [Self], rhs: &[Self]);
}

/// The op is chosen once per block, not once per element, so that each arm
/// is a plain loop the compiler can vectorise.
macro_rules! fused_scalar {
    ($t:ident, $gelu:path) => {
        impl FusedScalar for $t {
            const ZEROS: &'static [$t] = &[0.0; FUSED_BLOCK];

            fn apply(op: i64, acc: &mut [$t], rhs: &[$t]) {
                fn each(acc: &mut [$t], rhs: &[$t], f: impl Fn($t, $t) -> $t) {
                    for (x, &r) in acc.iter_mut().zip(rhs) {
                        *x = f(*x, r);
                    }
                }
                match op {
                    FUSED_OP_ADD => each(acc, rhs, |x, r| x + r),
                    FUSED_OP_MUL => each(acc, rhs, |x, r| x * r),
                    FUSED_OP_SUB => each(acc, rhs, |x, r| x - r),
                    FUSED_OP_DIV => each(acc, rhs, |x, r| x / r),
                    FUSED_OP_RELU => each(acc, rhs, |x, _| x.max(0.0)),
                    FUSED_OP_SIGMOID => each(acc, rhs, |x, _| 1.0 / (1.0 + (-x).exp())),
                    FUSED_OP_TANH => each(acc, rhs, |x, _| x.tanh()),
                    FUSED_OP_NEG => each(acc, rhs, |x, _| -x),
                    FUSED_OP_EXP => each(acc, rhs, |x, _| x.exp()),
                    FUSED_OP_LOG => each(acc, rhs, |x, _| x.ln()),
                    FUSED_OP_SQRT => each(acc, rhs, |x, _| x.sqrt()),
                    FUSED_OP_ABS => each(acc, rhs, |x, _| x.abs()),
                    FUSED_OP_GELU => each(acc, rhs, |x, _| $gelu(x)),
                    FUSED_OP_SILU => each(acc, rhs, |x, _| x * (1.0 / (1.0 + (-x).exp()))),
                    _ => {}
                }
            }
        }
    };
}

fused_scalar!(f32, crate::tensor::activation::gelu_f32);
fused_scalar!(f64, crate::tensor::activation::gelu_f64);

/// Rough cost of a chain, in ns per element.
fn fused_chain_ns(ops: &[i64]) -> usize {
    let libm = [FUSED_OP_SIGMOID, FUSED_OP_TANH, FUSED_OP_EXP, FUSED_OP_LOG, FUSED_OP_GELU, FUSED_OP_SILU];
    ops.iter().map(|op| if libm.contains(op) { 10 } else { 1 }).sum::<usize>().max(1)
}

/// Runs `ops` over a block that holds the left operand of the first op.
/// `rhs` is that op's right operand; later ops see zeros.
fn run_fused_chain<T: FusedScalar>(acc: &mut [T], mut rhs: Option<&[T]>, ops: &[i64]) {
    for &op in ops {
        T::apply(op, acc, rhs.take().unwrap_or(T::ZEROS));
    }
}

/// The fused loop: a new buffer with the chain applied to `len` elements.
///
/// # Safety
/// `a`, and `b` if given, hold `len` elements.
unsafe fn fused_buffer<T: FusedScalar>(a: *const T, b: Option<*const T>, len: usize, ops: &[i64]) -> *mut c_void {
    let out = Shared(checked_alloc(len * std::mem::size_of::<T>()) as *mut T);
    let (a, b) = (Shared(a as *mut T), b.map(|b| Shared(b as *mut T)));
    crate::par::split(len, fused_chain_ns(ops), |r| {
        for start in r.clone().step_by(FUSED_BLOCK) {
            let n = FUSED_BLOCK.min(r.end - start);
            // SAFETY: the caller vouches for the operands; the blocks of
            // `out` are disjoint, and the copy initialises each one.
            unsafe {
                std::ptr::copy_nonoverlapping(a.at(start), out.at(start), n);
                let acc = std::slice::from_raw_parts_mut(out.at(start), n);
                let rhs = b.as_ref().map(|b| std::slice::from_raw_parts(b.at(start) as *const T, n));
                run_fused_chain(acc, rhs, ops);
            }
        }
    });
    out.0 as *mut c_void
}

/// The `n` op codes in an `NslList`.
fn fused_op_codes(list_ptr: i64, n: i64) -> Vec<i64> {
    if n <= 0 || list_ptr == 0 {
        return Vec::new();
    }
    let list = crate::list::NslList::from_ptr(list_ptr);
    (0..n as usize).map(|i| unsafe { *list.data.add(i) }).collect()
}

/// Whether a fused CPU loop may read `t`'s buffer directly as a flat array
/// of its dtype: a contiguous host tensor holding f32 or f64. Anything else
/// (a device tensor, a strided view, a 16-bit or integer tensor) would be
/// misread, so the chain runs through [`fused_chain_unfused`] instead.
fn fused_cpu_readable(t: &NslTensor) -> bool {
    t.device == 0
        && t.is_contiguous()
        && (t.dtype == crate::tensor::DTYPE_F32 || t.dtype == crate::tensor::DTYPE_F64)
}

fn is_fused_binary(op: i64) -> bool {
    matches!(op, FUSED_OP_ADD | FUSED_OP_MUL | FUSED_OP_SUB | FUSED_OP_DIV)
}

/// Apply one fused op code through the ordinary runtime op, which handles
/// broadcasting, device dispatch and dtype checks. Unknown codes are the
/// identity, as in the fused loops; the caller owns the result.
fn fused_op_unfused(op: i64, acc: i64, rhs: i64) -> i64 {
    use crate::tensor::*;
    match op {
        FUSED_OP_ADD => nsl_tensor_add(acc, rhs, 0),
        FUSED_OP_MUL => nsl_tensor_mul(acc, rhs, 0),
        FUSED_OP_SUB => nsl_tensor_sub(acc, rhs, 0),
        FUSED_OP_DIV => nsl_tensor_div(acc, rhs, 0),
        FUSED_OP_RELU => nsl_tensor_relu(acc),
        FUSED_OP_SIGMOID => nsl_tensor_sigmoid(acc),
        FUSED_OP_TANH => nsl_tensor_tanh_act(acc),
        FUSED_OP_NEG => nsl_tensor_neg(acc),
        FUSED_OP_EXP => nsl_tensor_exp(acc),
        FUSED_OP_LOG => nsl_tensor_log(acc),
        FUSED_OP_SQRT => nsl_tensor_sqrt(acc),
        FUSED_OP_ABS => nsl_tensor_abs(acc),
        FUSED_OP_GELU => nsl_tensor_gelu(acc),
        FUSED_OP_SILU => nsl_tensor_silu(acc),
        _ => nsl_tensor_clone(acc),
    }
}

/// The fused chain computed by the unfused ops, with the fused loops'
/// operand rule: `ops[0]` combines `a` with `b` when `b` is given, and
/// every other op sees a right operand of zero (so a binary code after the
/// first is `acc op 0`).
/// Intermediates are freed; the result is owned by the caller.
///
/// The first op is applied to `a_ptr` ITSELF, not to a copy. This path is
/// what runs while the autodiff tape is recording, and each op records its
/// operands by handle: starting from `nsl_tensor_clone(a_ptr)` (a clone is
/// not a taped op) would record the chain against a tensor the tape has
/// never seen, cutting the gradient off from `a`.
fn fused_chain_unfused(a_ptr: i64, b_ptr: Option<i64>, ops: &[i64]) -> i64 {
    use crate::tensor::*;
    let mut acc = a_ptr;
    let mut acc_is_ours = false;
    for (i, &op) in ops.iter().enumerate() {
        let next = match (i, b_ptr) {
            (0, Some(b)) if is_fused_binary(op) => fused_op_unfused(op, acc, b),
            _ => match op {
                FUSED_OP_ADD => nsl_tensor_add_scalar(acc, 0.0, 0),
                FUSED_OP_SUB => nsl_tensor_sub_scalar(acc, 0.0, 0),
                FUSED_OP_MUL => nsl_tensor_mul_scalar(acc, 0.0, 0),
                FUSED_OP_DIV => nsl_tensor_div_scalar(acc, 0.0, 0),
                _ => fused_op_unfused(op, acc, 0),
            },
        };
        if acc_is_ours {
            crate::tensor::nsl_tensor_free(acc);
        }
        acc = next;
        acc_is_ours = true;
    }
    if acc_is_ours {
        acc
    } else {
        // An empty chain: the caller still owns what it gets back.
        nsl_tensor_clone(a_ptr)
    }
}

/// Whether a fused chain must run as its separate ops because the autodiff
/// tape is recording.
///
/// The fused loops compute `f(g(x))` in one pass and record nothing, so a
/// chain fused inside a `grad` or `train` block would be a hole in the
/// tape. The compiler does not fuse inside such a block's own body -- but
/// the tape is global runtime state, live across every function and model
/// method the block calls, and those are compiled on their own with no
/// knowledge of who calls them. A model method returning
/// `sum(tanh(sigmoid(u)))` fused the two activations, and under tape AD the
/// gradient of every parameter behind them was exactly zero, with the loss
/// itself correct. Only the runtime knows whether a tape is live, so the
/// decision is made here. The same holds for the trace `to_onnx` records.
fn fused_chain_needs_tape() -> bool {
    crate::autodiff::is_recording() || crate::tensor::is_tracing()
}

/// Fused elementwise ops on two inputs: the first op combines `a` and `b`,
/// the others are unary. `ops_ptr` is an NslList of op codes.
///
/// Example: `relu(a + b)` is `[ADD, RELU]`. It allocates one tensor, the
/// result, and goes over memory once.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_fused_elementwise_2(
    a_ptr: i64,
    b_ptr: i64,
    ops_ptr: i64,
    num_ops: i64,
) -> i64 {
    // Mixed dtypes are refused (C5 step 4), here rather than by the unfused
    // op the chain would reach, so the message names this entry point. (An
    // f32 `a` with an f64 `b` once read `b`'s 8-byte elements as f32.)
    crate::tensor::require_same_dtype("nsl_fused_elementwise_2", a_ptr, b_ptr);
    fused_elementwise(a_ptr, Some(b_ptr), &fused_op_codes(ops_ptr, num_ops))
}

/// Fused unary ops on one input.
/// Example: `sigmoid(neg(x))` is `[NEG, SIGMOID]`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_fused_elementwise_1(
    a_ptr: i64,
    ops_ptr: i64,
    num_ops: i64,
) -> i64 {
    fused_elementwise(a_ptr, None, &fused_op_codes(ops_ptr, num_ops))
}

fn fused_elementwise(a_ptr: i64, b_ptr: Option<i64>, ops: &[i64]) -> i64 {
    let a = NslTensor::from_ptr_ref(a_ptr);
    let b = b_ptr.map(NslTensor::from_ptr_ref);
    // The fused loop reads the buffers flat, in `a`'s dtype and shape. Any
    // other case (broadcasting shapes, a device or strided tensor, a 16-bit
    // or integer tensor) runs through the unfused ops. Neither codegen call
    // site checks for a rejection, so this path must compute the answer
    // rather than return a sentinel handle.
    let flat = fused_cpu_readable(a) && b.is_none_or(|b| fused_cpu_readable(b) && a.shape_eq(b));
    if fused_chain_needs_tape() || !flat {
        return fused_chain_unfused(a_ptr, b_ptr, ops);
    }
    let len = a.len as usize;
    // SAFETY: contiguous host buffers of `a`'s dtype and shape.
    let data = unsafe {
        if a.dtype == crate::tensor::DTYPE_F32 {
            fused_buffer(a.data_f32(), b.map(|b| b.data_f32() as *const f32), len, ops)
        } else {
            fused_buffer(a.data_f64(), b.map(|b| b.data_f64() as *const f64), len, ops)
        }
    };
    let shape = NslTensor::copy_shape(a.shape, a.ndim);
    let strides = NslTensor::compute_strides(shape, a.ndim);
    NslTensor::publish(Box::new(NslTensor::new(data, shape, strides, a.ndim, a.len, 0, a.dtype, 1, 0)))
}

// ---------------------------------------------------------------------------
// Matrix multiply
// ---------------------------------------------------------------------------

/// Rows of B worked on together, and columns of them: a block of f32 fills
/// half of a small L2 cache.
const BLOCK_K: usize = 64;
const BLOCK_N: usize = 512;

/// `C[rows, n] += A[rows, k] @ B[k, n]`, all row-major.
///
/// Every element of C adds its products in the order of `k`, one rounding
/// each, whatever the blocking and the vector width. So the result does not
/// depend on the CPU or on the number of threads.
///
/// # Safety
/// A has `rows.end * k` elements, B `k * n` and C `rows.end * n`. Nothing else
/// touches those rows of C meanwhile.
#[inline(always)]
unsafe fn matmul_rows<T>(a: *const T, b: *const T, c: *mut T, rows: Range<usize>, k: usize, n: usize)
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Mul<Output = T>,
{
    unsafe {
        for j0 in (0..n).step_by(BLOCK_N) {
            let width = BLOCK_N.min(n - j0);
            for k0 in (0..k).step_by(BLOCK_K) {
                let k1 = (k0 + BLOCK_K).min(k);
                for i in rows.clone() {
                    let out = std::slice::from_raw_parts_mut(c.add(i * n + j0), width);
                    let row = |p: usize| {
                        (*a.add(i * k + p), std::slice::from_raw_parts(b.add(p * n + j0), width))
                    };
                    let mut p = k0;
                    // Four rows of B per pass over C: a quarter of the loads
                    // and stores of C.
                    while p + 4 <= k1 {
                        let ((a0, b0), (a1, b1), (a2, b2), (a3, b3)) =
                            (row(p), row(p + 1), row(p + 2), row(p + 3));
                        for j in 0..width {
                            out[j] = out[j] + a0 * b0[j] + a1 * b1[j] + a2 * b2[j] + a3 * b3[j];
                        }
                        p += 4;
                    }
                    while p < k1 {
                        let (a0, b0) = row(p);
                        for j in 0..width {
                            out[j] = out[j] + a0 * b0[j];
                        }
                        p += 1;
                    }
                }
            }
        }
    }
}

macro_rules! matmul_for {
    ($matmul:ident, $batched:ident, $rows:ident, $avx2:ident, $t:ty) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn $avx2(a: *const $t, b: *const $t, c: *mut $t, rows: Range<usize>, k: usize, n: usize) {
            unsafe { matmul_rows(a, b, c, rows, k, n) }
        }

        /// `matmul_rows`, compiled for AVX2 where the CPU has it.
        ///
        /// # Safety
        /// As for `matmul_rows`.
        unsafe fn $rows(a: *const $t, b: *const $t, c: *mut $t, rows: Range<usize>, k: usize, n: usize) {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { $avx2(a, b, c, rows, k, n) };
            }
            unsafe { matmul_rows(a, b, c, rows, k, n) }
        }

        /// `C[m, n] += A[m, k] @ B[k, n]`, row-major and contiguous, on
        /// several threads when it is large.
        pub fn $matmul(a: *const $t, b: *const $t, c: *mut $t, m: usize, k: usize, n: usize) {
            let (a, b, c) = (Shared(a as *mut $t), Shared(b as *mut $t), Shared(c));
            crate::par::split(m, matmul_row_ns(k, n), |rows| {
                // SAFETY: the ranges are disjoint, so are the rows of C.
                unsafe { $rows(a.at(0), b.at(0), c.at(0), rows, k, n) }
            });
        }

        /// `batch` products into consecutive matrices of C. `operands` gives
        /// the index of the A and the B matrix each one reads.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $batched(
            a: *const $t,
            b: *const $t,
            c: *mut $t,
            batch: usize,
            operands: impl Fn(usize) -> (usize, usize) + Sync,
            m: usize,
            k: usize,
            n: usize,
        ) {
            let (a, b, c) = (Shared(a as *mut $t), Shared(b as *mut $t), Shared(c));
            let place = |i: usize| {
                let (in_a, in_b) = operands(i);
                // SAFETY: the operands and C hold that many matrices.
                unsafe { (a.at(in_a * m * k), b.at(in_b * k * n), c.at(i * m * n)) }
            };
            // Share out whole matrices when there are many, else each one's rows.
            if batch < 4 {
                for (a, b, c) in (0..batch).map(place) {
                    $matmul(a, b, c, m, k, n);
                }
            } else {
                crate::par::split(batch, m * matmul_row_ns(k, n), |matrices| {
                    for (a, b, c) in matrices.map(place) {
                        // SAFETY: each matrix of C belongs to one `i`.
                        unsafe { $rows(a, b, c, 0..m, k, n) }
                    }
                });
            }
        }
    };
}

matmul_for!(tiled_matmul_f32, batched_matmul_f32, matmul_rows_f32, matmul_rows_f32_avx2, f32);
matmul_for!(tiled_matmul_f64, batched_matmul_f64, matmul_rows_f64, matmul_rows_f64_avx2, f64);

/// Rough cost of one row of the output, at 8 multiply-adds per ns.
pub(crate) fn matmul_row_ns(k: usize, n: usize) -> usize {
    k * n / 8
}

/// Helper: get the shape of a tensor as a Vec<i64>.
pub(crate) fn get_shape_vec(tensor: &NslTensor) -> Vec<i64> {
    (0..tensor.ndim as usize)
        .map(|i| unsafe { *tensor.shape.add(i) })
        .collect()
}

/// Helper: get the strides of a tensor as a Vec<usize>.
pub(crate) fn get_strides_vec(tensor: &NslTensor) -> Vec<usize> {
    (0..tensor.ndim as usize)
        .map(|i| unsafe { *tensor.strides.add(i) } as usize)
        .collect()
}

/// Helper: create an f64 tensor with a given shape (Rust slice).
pub(crate) fn create_tensor_with_shape_rs(shape: &[i64]) -> i64 {
    create_tensor_with_shape_rs_dtype(shape, 0)
}

/// Helper: create a tensor with a given shape and dtype (Rust slice).
/// dtype=0 → f64, dtype=1 → f32
pub(crate) fn create_tensor_with_shape_rs_dtype(shape: &[i64], dtype: u16) -> i64 {
    let ndim = shape.len() as i64;
    let mut total: i64 = 1;
    for &s in shape {
        total *= s;
    }

    let shape_ptr =
        checked_alloc(std::mem::size_of_val(shape)) as *mut i64;
    for (i, &s) in shape.iter().enumerate() {
        unsafe { *shape_ptr.add(i) = s };
    }
    let strides = NslTensor::compute_strides(shape_ptr, ndim);

    let elem_size = match dtype {
        1 => std::mem::size_of::<f32>(),    // f32
        crate::tensor::DTYPE_I32 => std::mem::size_of::<i32>(), // i32 (token IDs)
        _ => std::mem::size_of::<f64>(),    // f64 (default)
    };
    let data = checked_alloc_zeroed((total as usize) * elem_size);

    let tensor = Box::new(NslTensor::new(
        data as *mut c_void,
        shape_ptr,
        strides,
        ndim,
        total,
        0,
        dtype,
        1,
        0,
    ));
    Box::into_raw(tensor) as i64
}

#[cfg(test)]
mod broadcast_plan_tests {
    use super::*;
    use crate::tensor::nsl_tensor_free;

    /// The index mapping the plan's odometer produces must be the one the
    /// per-element division decomposition produced (the reference below is
    /// that algorithm), for every broadcast pattern — same shape (the flat
    /// path), trailing/leading broadcast, rank-0 operands, a 5-D pair that
    /// spills the inline capacity, and a zero-length output.
    #[test]
    fn odometer_matches_division_decomposition() {
        let cases: &[(&[i64], &[i64])] = &[
            (&[2, 3], &[2, 3]),
            (&[2, 3], &[3]),
            (&[2, 1], &[1, 3]),
            (&[4, 1, 3], &[2, 1]),
            (&[], &[2, 2]),
            (&[2, 2], &[]),
            (&[], &[]),
            (&[2, 1, 3, 1, 2], &[1, 4, 1, 5, 1]),
            (&[0, 3], &[3]),
            (&[7], &[1]),
        ];
        for &(sa, sb) in cases {
            let a = create_tensor_with_shape_rs_dtype(sa, 0);
            let b = create_tensor_with_shape_rs_dtype(sb, 0);
            let plan = BroadcastPlan::new(NslTensor::from_ptr(a), NslTensor::from_ptr(b), "");
            let nd = plan.out_ndim();

            let got = std::sync::Mutex::new(Vec::new());
            plan.for_each(|flat, ai, bi| got.lock().unwrap().push((flat, ai, bi)));
            let got = got.into_inner().unwrap();

            let mut want = Vec::new();
            for flat in 0..plan.out_len {
                let mut rem = flat;
                let (mut ai, mut bi) = (0usize, 0usize);
                for d in 0..nd {
                    let trailing: usize = plan.out_shape[d + 1..].iter().map(|&s| s as usize).product();
                    let coord = rem / trailing;
                    rem %= trailing;
                    ai += coord * plan.a_strides[d];
                    bi += coord * plan.b_strides[d];
                }
                want.push((flat, ai, bi));
            }
            assert_eq!(got, want, "a={sa:?} b={sb:?}");
            assert_eq!(got.len(), plan.out_len, "a={sa:?} b={sb:?}");
            assert_eq!(plan.same_shape, sa == sb, "a={sa:?} b={sb:?}");
            nsl_tensor_free(a);
            nsl_tensor_free(b);
        }
    }

    /// End to end through the f64 path: a [2, 3] + [3] broadcast lands each
    /// row's element on the right `b`, and the output is a fresh row-major
    /// tensor of the broadcast shape.
    #[test]
    fn elementwise_broadcast_values() {
        let a = create_tensor_with_shape_rs_dtype(&[2, 3], 0);
        let b = create_tensor_with_shape_rs_dtype(&[3], 0);
        let (ta, tb) = (NslTensor::from_ptr(a), NslTensor::from_ptr(b));
        for i in 0..6 {
            unsafe { *ta.data_f64().add(i) = i as f64 };
        }
        for j in 0..3 {
            unsafe { *tb.data_f64().add(j) = 10.0 * (j + 1) as f64 };
        }
        let out = tensor_elementwise_op(a, b, |x, y| x + y, |x, y| x + y);
        let t = NslTensor::from_ptr(out);
        assert_eq!(t.ndim, 2);
        assert_eq!(unsafe { std::slice::from_raw_parts(t.shape, 2) }, &[2, 3]);
        assert_eq!(unsafe { std::slice::from_raw_parts(t.strides, 2) }, &[3, 1]);
        let got: Vec<f64> = (0..6).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(got, vec![10.0, 21.0, 32.0, 13.0, 24.0, 35.0]);
        nsl_tensor_free(out);
        nsl_tensor_free(b);
        nsl_tensor_free(a);
    }

    /// The run iterator against the per-element walk above, however the output
    /// is cut into ranges.
    #[test]
    fn runs_visit_what_the_odometer_visits_for_any_range() {
        let cases: &[(&[i64], &[i64])] = &[
            (&[2, 3], &[3]),
            (&[2, 1], &[1, 3]),
            (&[4, 1, 3], &[2, 1]),
            (&[], &[2, 2]),
            (&[2, 2], &[]),
            (&[3, 4, 5], &[4, 5]),
            (&[3, 4, 5], &[3, 1, 1]),
            (&[3, 4, 5], &[1, 4, 1]),
            (&[2, 1, 3, 1, 2], &[1, 4, 1, 5, 1]),
            (&[2, 3, 1], &[2, 1, 4]),
            (&[1, 1], &[1, 5]),
            (&[1, 1], &[1]),
            (&[0, 3], &[3]),
            (&[3, 0], &[1, 1]),
        ];
        for &(sa, sb) in cases {
            let a = create_tensor_with_shape_rs_dtype(sa, 0);
            let b = create_tensor_with_shape_rs_dtype(sb, 0);
            let plan = BroadcastPlan::new(NslTensor::from_ptr(a), NslTensor::from_ptr(b), "");
            let want = std::sync::Mutex::new(Vec::new());
            plan.for_each(|flat, ai, bi| want.lock().unwrap().push((flat, ai, bi)));
            let want = want.into_inner().unwrap();

            let runs = plan.runs();
            let n = plan.out_len;
            for step in [1, 2, 3, 5, 7, n.max(1)] {
                let mut got = Vec::new();
                let mut start = 0;
                loop {
                    let end = n.min(start + step);
                    for p in runs.pieces(start..end) {
                        got.extend((0..p.len).map(|i| (p.out + i, p.a + i * runs.a_step, p.b + i * runs.b_step)));
                    }
                    start = end;
                    if start >= n {
                        break;
                    }
                }
                assert_eq!(got, want, "{sa:?} x {sb:?} in ranges of {step}");
            }
            nsl_tensor_free(a);
            nsl_tensor_free(b);
        }
    }
}

#[cfg(test)]
mod matmul_tests {
    use super::*;

    /// Fixed pseudo-random values in [-1, 1).
    fn values(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    /// Any split into rows, any block boundary and either instruction set
    /// gives the bits of the textbook loop.
    #[test]
    fn matmul_has_the_bits_of_the_textbook_loop() {
        macro_rules! check {
            ($t:ty, $matmul:ident, $rows:ident) => {
                for (m, k, n) in [(1, 1, 1), (2, 3, 2), (17, 33, 5), (5, 66, 9), (3, 130, 1100), (300, 70, 90)] {
                    let a: Vec<$t> = values(m * k, 1).iter().map(|&v| v as $t).collect();
                    let b: Vec<$t> = values(k * n, 2).iter().map(|&v| v as $t).collect();
                    let mut want = vec![0 as $t; m * n];
                    for i in 0..m {
                        for p in 0..k {
                            for j in 0..n {
                                want[i * n + j] += a[i * k + p] * b[p * n + j];
                            }
                        }
                    }
                    let check = |how: &str, run: &dyn Fn(*mut $t)| {
                        let mut got = vec![0 as $t; m * n];
                        run(got.as_mut_ptr());
                        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
                            assert_eq!(g.to_bits(), w.to_bits(), "{how} {m}x{k}x{n} at {at}: {g} vs {w}");
                        }
                    };
                    let (pa, pb) = (Shared(a.as_ptr() as *mut $t), Shared(b.as_ptr() as *mut $t));
                    check("whole", &|c| $matmul(pa.0, pb.0, c, m, k, n));
                    check("baseline", &|c| unsafe { matmul_rows(pa.0 as *const $t, pb.0, c, 0..m, k, n) });
                    for threads in [2, 3, 7] {
                        check("threads", &|c| {
                            let c = Shared(c);
                            crate::par::split_into(threads, m, |r| unsafe { $rows(pa.at(0), pb.at(0), c.at(0), r, k, n) });
                        });
                    }
                }
            };
        }
        check!(f32, tiled_matmul_f32, matmul_rows_f32);
        check!(f64, tiled_matmul_f64, matmul_rows_f64);
    }
}

/// The fused CPU kernels (`nsl_fused_elementwise_{1,2}`) read their operands
/// as flat host arrays.
/// Whenever that would misread memory they now run the chain through the
/// unfused ops, and those are the reference here: the fallback must produce
/// exactly the unfused result (same tag, shape and bytes). Each case below
/// was a wrong answer or a null handle before the guard.
#[cfg(test)]
mod fused_guard_tests {
    use super::*;
    use crate::list::{nsl_list_free, nsl_list_new, nsl_list_push};
    use crate::tensor::*;

    fn filled(shape: &[i64], dtype: u16, f: impl Fn(usize) -> f64) -> i64 {
        let t = create_tensor_with_shape_rs_dtype(shape, dtype);
        let r = NslTensor::from_ptr(t);
        for i in 0..r.len as usize {
            unsafe {
                if dtype == DTYPE_F32 {
                    *r.data_f32().add(i) = f(i) as f32;
                } else {
                    *r.data_f64().add(i) = f(i);
                }
            }
        }
        t
    }

    /// (dtype, shape, element bits in logical row-major order).
    fn contents(t: i64) -> (u16, Vec<i64>, Vec<u64>) {
        let c = nsl_tensor_contiguous(t);
        let r = NslTensor::from_ptr(c);
        let shape = unsafe { std::slice::from_raw_parts(r.shape, r.ndim as usize) }.to_vec();
        let bits = (0..r.len as usize)
            .map(|i| unsafe {
                if r.dtype == DTYPE_F32 { (*r.data_f32().add(i)).to_bits() as u64 } else { (*r.data_f64().add(i)).to_bits() }
            })
            .collect();
        let out = (r.dtype, shape, bits);
        nsl_tensor_free(c);
        out
    }

    fn ops(codes: &[i64]) -> i64 {
        let l = nsl_list_new();
        for &c in codes {
            nsl_list_push(l, c);
        }
        l
    }

    fn fused2(a: i64, b: i64, codes: &[i64]) -> i64 {
        let l = ops(codes);
        let r = nsl_fused_elementwise_2(a, b, l, codes.len() as i64);
        nsl_list_free(l);
        r
    }

    fn fused1(a: i64, codes: &[i64]) -> i64 {
        let l = ops(codes);
        let r = nsl_fused_elementwise_1(a, l, codes.len() as i64);
        nsl_list_free(l);
        r
    }

    fn vals(i: usize) -> f64 {
        (i as f64 * 0.37).sin() * 3.0 - 0.25
    }

    /// `[2,3] + [3]` used to return the null handle, which no caller checks.
    #[test]
    fn a_broadcast_runs_unfused_instead_of_returning_null() {
        let a = filled(&[2, 3], DTYPE_F32, vals);
        let b = filled(&[3], DTYPE_F32, |i| i as f64 - 1.0);
        let got = fused2(a, b, &[FUSED_OP_ADD, FUSED_OP_RELU]);
        assert_ne!(got, 0, "the fused op must not hand back a null tensor");
        let s = nsl_tensor_add(a, b, 0);
        let want = nsl_tensor_relu(s);
        assert_eq!(contents(got), contents(want));
        for t in [got, want, s, a, b] {
            nsl_tensor_free(t);
        }
    }

    /// The f64 loops narrowed each element to f32; now they compute in f64,
    /// as the unfused ops do.
    #[test]
    fn f64_chains_compute_in_f64() {
        let a = filled(&[7], DTYPE_F64, |i| 0.1 + vals(i) / 7.0);
        let b = filled(&[7], DTYPE_F64, |i| 1e-9 * (i as f64 + 1.0));
        let got = fused2(a, b, &[FUSED_OP_ADD, FUSED_OP_EXP]);
        let (dtype, _, bits) = contents(got);
        assert_eq!(dtype, DTYPE_F64);
        for (i, &g) in bits.iter().enumerate() {
            let want = ((0.1 + vals(i) / 7.0) + 1e-9 * (i as f64 + 1.0)).exp();
            assert_eq!(f64::from_bits(g), want, "element {i}");
        }
        let one = fused1(a, &[FUSED_OP_NEG, FUSED_OP_EXP]);
        let (_, _, bits) = contents(one);
        for (i, &g) in bits.iter().enumerate() {
            assert_eq!(f64::from_bits(g), (-(0.1 + vals(i) / 7.0)).exp(), "element {i}");
        }
        for t in [got, one, a, b] {
            nsl_tensor_free(t);
        }
    }

    /// A transposed view was read in storage order rather than index order.
    #[test]
    fn a_strided_view_runs_unfused() {
        let base = filled(&[2, 3], DTYPE_F32, vals);
        let view = nsl_tensor_transpose(base, 0, 1);
        let got = fused1(view, &[FUSED_OP_NEG, FUSED_OP_ABS]);
        let n = nsl_tensor_neg(view);
        let want = nsl_tensor_abs(n);
        assert_eq!(contents(got), contents(want));
        for t in [got, want, n, view, base] {
            nsl_tensor_free(t);
        }
    }

    /// A binary code after the first op applies with a zero right operand,
    /// as in the fused loops (`x * 0`, `x / 0`), on the fallback too.
    #[test]
    fn later_binary_codes_keep_the_zero_operand_rule() {
        let a = filled(&[2, 3], DTYPE_F32, vals);
        let b = filled(&[3], DTYPE_F32, |_| 2.0);
        let got = fused2(a, b, &[FUSED_OP_ADD, FUSED_OP_MUL]);
        let (_, _, bits) = contents(got);
        assert!(bits.iter().all(|&g| f32::from_bits(g as u32) == 0.0), "{bits:?}");
        nsl_tensor_free(got);
        nsl_tensor_free(a);
        nsl_tensor_free(b);
    }

    /// Fused loops work in blocks, on several threads when there is enough to
    /// do. Whatever the split, the bits are those of the separate ops.
    #[test]
    fn a_fused_chain_has_the_bits_of_its_separate_ops() {
        for dtype in [DTYPE_F32, DTYPE_F64] {
            for len in [1, FUSED_BLOCK as i64 + 3, 50_001] {
                let a = filled(&[len], dtype, vals);
                let b = filled(&[len], dtype, |i| vals(i + 3));
                for op in FUSED_OP_ADD..=FUSED_OP_SILU {
                    let chain = [op, FUSED_OP_ABS, FUSED_OP_TANH];
                    let got = if is_fused_binary(op) { fused2(a, b, &chain) } else { fused1(a, &chain) };
                    let want = fused_chain_unfused(a, is_fused_binary(op).then_some(b), &chain);
                    assert!(contents(got) == contents(want), "op {op}, dtype {dtype}, {len} elements");
                    nsl_tensor_free(got);
                    nsl_tensor_free(want);
                }
                nsl_tensor_free(a);
                nsl_tensor_free(b);
            }
        }
    }

    /// The f32 fast paths are unchanged: same-shape contiguous f32 operands
    /// still run the fused loops.
    #[test]
    fn the_f32_fast_paths_still_fuse() {
        let a = filled(&[6], DTYPE_F32, vals);
        let b = filled(&[6], DTYPE_F32, |i| vals(i + 3));
        let got = fused2(a, b, &[FUSED_OP_SUB, FUSED_OP_TANH]);
        let (dtype, shape, bits) = contents(got);
        assert_eq!((dtype, shape), (DTYPE_F32, vec![6]));
        for (i, &g) in bits.iter().enumerate() {
            let want = (vals(i) as f32 - vals(i + 3) as f32).tanh();
            assert_eq!(f32::from_bits(g as u32), want, "element {i}");
        }
        for t in [got, a, b] {
            nsl_tensor_free(t);
        }
    }
}
