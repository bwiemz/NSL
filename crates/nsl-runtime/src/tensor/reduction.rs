//! Tensor reduction operations: sum, mean, max, gather, softmax.

use std::ffi::c_void;
use std::sync::atomic::Ordering;

use crate::autodiff;
use crate::memory::checked_alloc;
use crate::par::{self, Shared};
use crate::vmath::{prefetch, vectorised, vectorised_to_avx2, Vectorised, PREFETCH_BYTES};

use super::creation::create_scalar_tensor_dtype;
use super::extreme::{self, Element, Nan};
use super::halfprec;
use super::{
    nsl_tensor_contiguous, nsl_tensor_free, with_row_major, NslTensor, DTYPE_BF16, DTYPE_FP16,
};

/// Output cells an axis reduction folds side by side: a stretch of a row of
/// results when other axes follow the reduced one, otherwise a few whole lanes
/// of it, so that their additions can overlap.
const LANE_BLOCK: usize = 512;
const ROW_BLOCK: usize = 8;

/// The output cells `first..first + cols`. Lane `j` of the block reduces
/// `x[base + j * lane_step + k * k_step]` over `k`.
struct Block {
    first: usize,
    cols: usize,
    base: usize,
    lane_step: usize,
    k_step: usize,
}

impl Block {
    /// The `k`-th element of lane `j`.
    fn get<T: Copy>(&self, x: &[T], j: usize, k: usize) -> T {
        x[self.base + j * self.lane_step + k * self.k_step]
    }

    /// Call `step(j, value)` with the `k`-th element of every lane `j`.
    #[inline(always)]
    fn at_k<T: Copy>(&self, x: &[T], k: usize, mut step: impl FnMut(usize, T)) {
        let start = self.base + k * self.k_step;
        if self.lane_step == 1 {
            for (j, &v) in x[start..start + self.cols].iter().enumerate() {
                step(j, v);
            }
        } else {
            for j in 0..self.cols {
                step(j, x[start + j * self.lane_step]);
            }
        }
    }
}

/// Reduce the middle axis of an `outer x n x inner` box: `fold` gets blocks
/// that together cover the `outer * inner` output cells, on several threads
/// when there is enough work. A cell is never split, and folds its `n`
/// elements in order, so the result does not depend on the threads. `scratch`
/// makes each thread's accumulators.
fn for_each_block<S>(
    outer: usize,
    n: usize,
    inner: usize,
    scratch: impl Fn() -> S + Sync,
    fold: impl Fn(Block, &mut S) + Sync,
) {
    crate::par::split(outer * inner, n.max(1), |cells| {
        let mut acc = scratch();
        let mut first = cells.start;
        while first < cells.end {
            let left = cells.end - first;
            let block = if inner == 1 {
                Block { first, cols: ROW_BLOCK.min(left), base: first * n, lane_step: n, k_step: 1 }
            } else {
                let (o, i) = (first / inner, first % inner);
                let cols = LANE_BLOCK.min(inner - i).min(left);
                Block { first, cols, base: o * n * inner + i, lane_step: 1, k_step: inner }
            };
            first += block.cols;
            fold(block, &mut acc);
        }
    });
}

/// Elements of each lane that are read before any of them is added.
const TURN: usize = 8;

/// Add each of `rows`, lanes of one length, onto its sum, from the first
/// element to the last. The elements are turned first, so that one addition
/// takes a neighbour from every lane: read lane by lane, each needs a load of
/// its own.
struct WholeLanes<'a, T> {
    rows: [&'a [T]; ROW_BLOCK],
    sums: &'a mut [f64; ROW_BLOCK],
}

impl<T: Copy + Into<f64>> Vectorised for WholeLanes<'_, T> {
    #[inline(always)]
    fn run(self) {
        // Plain loops: `array::map` may not be inlined, and then it runs
        // without the instructions this loop is compiled for.
        let (rows, sums) = (self.rows, self.sums);
        let n = rows[0].len();
        let turns = n / TURN;
        // Each lane as its turns, `turns` of them, so the loop checks no
        // bounds.
        let mut lanes = [rows[0].as_chunks::<TURN>().0; ROW_BLOCK];
        for (lane, row) in lanes.iter_mut().zip(&rows) {
            *lane = &row.as_chunks::<TURN>().0[..turns];
        }
        // Short lanes: each is asked for a whole block ahead, where the
        // hardware has not started on it. A long lane it follows itself.
        let lane_bytes = std::mem::size_of_val(rows[0]);
        let ahead = (lane_bytes <= PREFETCH_BYTES).then_some(ROW_BLOCK * lane_bytes + 1024);
        for turn in 0..turns {
            let mut turned = [[rows[0][0]; ROW_BLOCK]; TURN];
            for (j, lane) in lanes.iter().enumerate() {
                let next = &lane[turn];
                if let Some(ahead) = ahead {
                    prefetch(next.as_ptr().wrapping_byte_add(ahead), TURN);
                }
                for (i, across) in turned.iter_mut().enumerate() {
                    across[j] = next[i];
                }
            }
            for across in &turned {
                for (sum, &v) in sums.iter_mut().zip(across) {
                    *sum += v.into();
                }
            }
        }
        for i in turns * TURN..n {
            for (sum, row) in sums.iter_mut().zip(&rows) {
                *sum += row[i].into();
            }
        }
    }
}

/// Adds `n` rows of `sums.len()` elements onto `sums`, one row after another:
/// row `k` is the `x[base + k * step..]`.
struct ColumnSums<'a, T> {
    x: &'a [T],
    base: usize,
    step: usize,
    n: usize,
    sums: &'a mut [f64],
}

impl<T: Copy + Into<f64>> Vectorised for ColumnSums<'_, T> {
    #[inline(always)]
    fn run(self) {
        let ColumnSums { x, base, step, n, sums } = self;
        let cols = sums.len();
        // The same columns of the row this many rows on are asked for, about
        // `PREFETCH_BYTES` of reading ahead: the rows of one column may be far
        // apart.
        let ahead = (PREFETCH_BYTES / (cols * size_of::<T>()).max(1)).max(1) * step;
        for k in 0..n {
            let row = &x[base + k * step..][..cols];
            prefetch(row.as_ptr().wrapping_add(ahead), cols);
            for (sum, &v) in sums.iter_mut().zip(row) {
                *sum += v.into();
            }
        }
    }
}

/// Sum the middle axis of `x`. Every cell is added up in `f64`, from the first
/// element of the axis to the last, and handed to `put` with its index.
///
/// Where NaNs meet, the last one of the lane is kept. The addition alone does
/// not say which: the compiler orders the operands of a vectorised add as it
/// likes, so the sign and payload would depend on where the cell falls in its
/// block, and that on the number of threads.
fn sum_lanes<T: Copy + Sync + Into<f64>>(
    x: &[T],
    outer: usize,
    n: usize,
    inner: usize,
    put: impl Fn(usize, f64) + Sync,
) {
    for_each_block(outer, n, inner, || [0.0f64; LANE_BLOCK], |block, acc| {
        let acc = &mut acc[..block.cols];
        acc.fill(0.0);
        match <&mut [f64; ROW_BLOCK]>::try_from(&mut *acc) {
            // Whole lanes, each in one run (`inner == 1`).
            Ok(sums) if block.k_step == 1 => {
                let rows = std::array::from_fn(|j| &x[block.base + j * block.lane_step..][..n]);
                vectorised_to_avx2(WholeLanes { rows, sums });
            }
            _ if block.lane_step == 1 => {
                vectorised(ColumnSums { x, base: block.base, step: block.k_step, n, sums: acc });
            }
            // Fewer whole lanes than a block of them.
            _ => {
                for k in 0..n {
                    block.at_k(x, k, |j, v| acc[j] += v.into());
                }
            }
        }
        for (j, &total) in acc.iter().enumerate() {
            let mut total = total;
            if total.is_nan() {
                // No NaN on the lane: an infinity met the opposite one.
                let mut back = (0..n).rev().map(|k| block.get(x, j, k).into());
                if let Some(last) = back.find(|v: &f64| v.is_nan()) {
                    // Quieted, as an addition would have left it.
                    total = f64::from_bits(last.to_bits() | 1 << 51);
                }
            }
            put(block.first + j, total);
        }
    });
}

/// `max_lanes` with a floor of -inf for f32 and f64, vectorised.
fn max_of_floats<T: Element>(
    x: &[T],
    (outer, n, inner): (usize, usize, usize),
    out: &mut [T],
    argmax: Option<&mut Vec<usize>>,
) {
    let walk = (outer, n, inner);
    let Some(argmax) = argmax else {
        return extreme::values(x, walk, false, Nan::SkippedFromFloor, out);
    };
    *argmax = extreme::positions(x, walk, false, Nan::SkippedFromFloor);
    for (cell, (value, &k)) in out.iter_mut().zip(argmax.iter()).enumerate() {
        let (o, i) = (cell / inner, cell % inner);
        // A lane with nothing above the floor reports 0, and has the floor.
        let held = (n > 0).then(|| x[(o * n + k) * inner + i]);
        *value = held.filter(|&v| v > T::NEG_INFINITY).unwrap_or(T::NEG_INFINITY);
    }
}

/// Maximum of the middle axis of `x` into `out`, and where it was into
/// `argmax` if the backward pass will ask. The first of equal values wins, NaN
/// never does, and a lane with nothing above `floor` reports index 0.
fn max_lanes<T: Copy + PartialOrd + Send + Sync>(
    x: &[T],
    (outer, n, inner): (usize, usize, usize),
    floor: T,
    out: Shared<T>,
    argmax: Option<Shared<usize>>,
) {
    let scratch = || ([floor; LANE_BLOCK], [0usize; LANE_BLOCK]);
    for_each_block(outer, n, inner, scratch, |block, (best, at)| {
        let best = &mut best[..block.cols];
        best.fill(floor);
        match argmax {
            None => {
                for k in 0..n {
                    block.at_k(x, k, |j, v| {
                        if v > best[j] {
                            best[j] = v;
                        }
                    });
                }
            }
            Some(argmax) => {
                let at = &mut at[..block.cols];
                at.fill(0);
                for k in 0..n {
                    block.at_k(x, k, |j, v| {
                        if v > best[j] {
                            best[j] = v;
                            at[j] = k;
                        }
                    });
                }
                for (j, &k) in at.iter().enumerate() {
                    // SAFETY: `argmax` has one slot per cell, and each cell is
                    // in one block.
                    unsafe { *argmax.at(block.first + j) = k };
                }
            }
        }
        for (j, &v) in best.iter().enumerate() {
            // SAFETY: as above, for `out`.
            unsafe { *out.at(block.first + j) = v };
        }
    });
}

/// `shape` seen as `outer x n x inner` around axis `d`.
pub(crate) fn around_axis(shape: &[i64], d: usize) -> (usize, usize, usize) {
    let size = |dims: &[i64]| dims.iter().map(|&s| s as usize).product::<usize>();
    (size(&shape[..d]), shape[d] as usize, size(&shape[d + 1..]))
}

/// The shape a reduction of axis `d` leaves.
fn reduced_shape(shape: &[i64], d: usize, keepdim: bool) -> Vec<i64> {
    let mut out = shape.to_vec();
    if keepdim {
        out[d] = 1;
    } else {
        out.remove(d);
    }
    out
}

/// `elements`, to write.
///
/// # Safety
/// As for `elements`, and nothing else reads or writes the tensor meanwhile.
unsafe fn elements_mut<'a, T>(data: *mut T, tensor: &NslTensor) -> &'a mut [T] {
    match tensor.len as usize {
        0 => &mut [],
        // SAFETY: the caller's contract.
        len => unsafe { std::slice::from_raw_parts_mut(data, len) },
    }
}

/// The elements of a row-major host tensor.
///
/// # Safety
/// `data` must be the tensor's data pointer, typed by its dtype.
unsafe fn elements<'a, T>(data: *const T, tensor: &NslTensor) -> &'a [T] {
    match tensor.len as usize {
        0 => &[],
        // SAFETY: the caller's contract; a row-major tensor holds `len`
        // consecutive elements.
        len => unsafe { std::slice::from_raw_parts(data, len) },
    }
}

// === Sums of a whole tensor ===

/// Elements of one partial sum. The blocks, the running sums inside one and
/// the order in which all of those are added are fixed, so a result has the
/// same bits for any number of threads and any width of register.
const SUM_BLOCK: usize = 4096;
/// Element `k` of a block goes to running sum `k % SUM_LANES`.
const SUM_LANES: usize = 16;
/// What `par::split` is told one block costs. It takes nearer 800 ns, but a
/// sum waits for memory, whose bandwidth the threads share: each has to bring
/// more than one with arithmetic to do.
const SUM_BLOCK_NS: usize = 250;

/// The sum of `term` of the elements of one block.
#[inline(always)]
fn sum_block<T: Copy + Into<f64>>(x: &[T], term: impl Fn(f64) -> f64) -> f64 {
    let mut lanes = [0.0f64; SUM_LANES];
    let (chunks, tail) = x.as_chunks::<SUM_LANES>();
    for chunk in chunks {
        prefetch(chunk.as_ptr().wrapping_byte_add(PREFETCH_BYTES), SUM_LANES);
        for (sum, &v) in lanes.iter_mut().zip(chunk) {
            *sum += term(v.into());
        }
    }
    for (sum, &v) in lanes.iter_mut().zip(tail) {
        *sum += term(v.into());
    }
    // One half onto the other until one is left.
    let mut width = SUM_LANES;
    while width > 1 {
        width /= 2;
        for i in 0..width {
            lanes[i] += lanes[i + width];
        }
    }
    lanes[0]
}

/// `sums[b]` is the sum of block `b` of `x`.
struct SumBlocks<'a, T, F> {
    x: &'a [T],
    sums: &'a mut [f64],
    term: F,
}

impl<T: Copy + Into<f64>, F: Fn(f64) -> f64> Vectorised for SumBlocks<'_, T, F> {
    #[inline(always)]
    fn run(self) {
        for (sum, block) in self.sums.iter_mut().zip(self.x.chunks(SUM_BLOCK)) {
            *sum = sum_block(block, &self.term);
        }
    }
}

/// The sum of `term` of every element of `x`, in `f64`: `+0.0` for no
/// elements, and for any that cancel. A NaN result is the first NaN that
/// adding the terms in order would make.
fn sum_all<T: Copy + Sync + Into<f64>>(x: &[T], term: impl Fn(f64) -> f64 + Copy + Sync) -> f64 {
    let threads = par::threads_for(x.len().div_ceil(SUM_BLOCK), SUM_BLOCK_NS);
    sum_all_on(threads, x, term)
}

/// `sum_all` with the number of threads given.
fn sum_all_on<T: Copy + Sync + Into<f64>>(
    threads: usize,
    x: &[T],
    term: impl Fn(f64) -> f64 + Copy + Sync,
) -> f64 {
    let blocks = x.len().div_ceil(SUM_BLOCK);
    // A tensor of one block needs no buffer.
    let mut one = [0.0f64];
    let mut many = Vec::new();
    let sums: &mut [f64] = if blocks <= 1 {
        &mut one
    } else {
        many.resize(blocks, 0.0);
        &mut many
    };
    let out = Shared(sums.as_mut_ptr());
    par::split_into(threads.min(sums.len()), sums.len(), |range| {
        // SAFETY: the ranges are disjoint and inside `sums`.
        let sums = unsafe { std::slice::from_raw_parts_mut(out.at(range.start), range.len()) };
        let x = &x[(range.start * SUM_BLOCK).min(x.len())..(range.end * SUM_BLOCK).min(x.len())];
        vectorised(SumBlocks { x, sums, term });
    });
    // Not `Iterator::sum`, which starts from -0.0.
    let total = sums.iter().fold(0.0, |total, &sum| total + sum);
    if !total.is_nan() {
        return total;
    }
    // Where two NaNs meet, which one an addition keeps depends on the order the
    // compiler gave its operands, and the copies of the loop may differ in
    // that. So add the terms again, one by one, until the first NaN: a term,
    // or an infinity meeting the opposite one. Either way at most one operand
    // of that addition is NaN.
    let mut running = 0.0f64;
    for &v in x {
        running += term(v.into());
        if running.is_nan() {
            return running;
        }
    }
    total
}

/// `sum_all` of the elements of a host float tensor, in row-major order
/// of its shape. A view laid out otherwise is copied first: an expanded one
/// holds fewer than `len` elements.
pub(crate) fn sum_tensor(tensor_ptr: i64, term: impl Fn(f64) -> f64 + Copy + Sync) -> f64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    if !tensor.strides_are_row_major() {
        return with_row_major([tensor_ptr], |[row_major]| sum_tensor(row_major, term));
    }
    if tensor.len == 0 {
        // Without asking for the data: `data_f64` refuses any other dtype.
        0.0
    } else if super::int_ops::is_int(tensor.dtype) {
        super::int_ops::values(tensor_ptr).into_iter().map(term).sum()
    } else if tensor.dtype == 1 {
        // SAFETY: a row-major f32 tensor's data.
        sum_all(unsafe { elements(tensor.data_f32(), tensor) }, term)
    } else if tensor.dtype == DTYPE_FP16 {
        // SAFETY: a row-major f16 tensor's data.
        sum_all(unsafe { elements(tensor.data as *const half::f16, tensor) }, term)
    } else if tensor.dtype == DTYPE_BF16 {
        // SAFETY: a row-major bf16 tensor's data.
        sum_all(unsafe { elements(tensor.data as *const half::bf16, tensor) }, term)
    } else {
        // SAFETY: a row-major f64 tensor's data.
        sum_all(unsafe { elements(tensor.data_f64(), tensor) }, term)
    }
}

/// The CPU sum along axis `d` of a row-major tensor; with `mean`, divided by
/// the length of the axis.
fn sum_axis(tensor: &NslTensor, shape: &[i64], d: usize, keepdim: bool, mean: bool) -> i64 {
    let (outer, n, inner) = around_axis(shape, d);
    let result_ptr =
        crate::cpu::create_tensor_with_shape_rs_dtype(&reduced_shape(shape, d, keepdim), tensor.dtype);
    let result = NslTensor::from_ptr(result_ptr);
    assert_eq!((tensor.len as usize, result.len as usize), (outer * n * inner, outer * inner));

    if tensor.dtype == 1 {
        let out = Shared(result.data_f32());
        // SAFETY: an f32 tensor's data.
        let x = unsafe { elements(tensor.data_f32(), tensor) };
        sum_lanes(x, outer, n, inner, |cell, total| {
            let sum = total as f32;
            let value = if mean { sum / n as f32 } else { sum };
            // SAFETY: `cell` is below `result.len`, and written once.
            unsafe { *out.at(cell) = value };
        });
    } else if halfprec::is_half(tensor.dtype) {
        // Added up in f64 and rounded once.
        let (out, dtype) = (Shared(result.data as *mut u16), tensor.dtype);
        let put = move |cell: usize, total: f64| {
            let value = if mean { total / n as f64 } else { total };
            // SAFETY: `cell` is below `result.len`, and written once.
            unsafe { *out.at(cell) = halfprec::bits(value, dtype) };
        };
        if tensor.dtype == DTYPE_FP16 {
            // SAFETY: an f16 tensor's data.
            let x = unsafe { elements(tensor.data as *const half::f16, tensor) };
            sum_lanes(x, outer, n, inner, put);
        } else {
            // SAFETY: a bf16 tensor's data.
            let x = unsafe { elements(tensor.data as *const half::bf16, tensor) };
            sum_lanes(x, outer, n, inner, put);
        }
    } else if tensor.len > 0 || (mean && result.len > 0) {
        // `data_f64` refuses any other dtype; an empty sum is already the
        // zeros the result was made of.
        let out = Shared(result.data_f64());
        // SAFETY: an f64 tensor's data.
        let x = unsafe { elements(tensor.data_f64(), tensor) };
        sum_lanes(x, outer, n, inner, |cell, total| {
            let value = if mean { total / n as f64 } else { total };
            // SAFETY: as above.
            unsafe { *out.at(cell) = value };
        });
    }
    result_ptr
}

/// Global sum reduction (backward compatible wrapper).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_sum(tensor_ptr: i64) -> i64 {
    nsl_tensor_sum_dim(tensor_ptr, -1, 0)
}

/// Global mean reduction (backward compatible wrapper).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_mean(tensor_ptr: i64) -> i64 {
    nsl_tensor_mean_dim(tensor_ptr, -1, 0)
}

/// Sum reduction along a dimension (dim=-1 means global).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_sum_dim(tensor_ptr: i64, dim: i64, keepdim: i64) -> i64 {
    // GPU dispatch: native GPU reduction kernels.
    {
        let tensor = NslTensor::from_ptr(tensor_ptr);
        if tensor.device > 0 {
            #[cfg(feature = "cuda")]
            {
                let keepdim_bool = keepdim != 0;
                let c_ptr = super::nsl_tensor_contiguous(tensor_ptr);
                let result = if dim == -1 {
                    // Global sum
                    crate::cuda::gpu_global_sum_f32(c_ptr)
                } else {
                    let ndim = tensor.ndim as usize;
                    let d = if dim < 0 { (dim + ndim as i64) as usize } else { dim as usize };
                    crate::cuda::gpu_sum_dim_f32(c_ptr, d, keepdim_bool)
                };
                super::nsl_tensor_free(c_ptr);
                let input_shape = autodiff::tape_shape(tensor);
                if autodiff::is_recording() {
                    autodiff::maybe_record(autodiff::TapeOp::SumReduce {
                        a: tensor_ptr,
                        out: result,
                        dim,
                        keepdim: keepdim_bool,
                        input_shape,
                    });
                }
                return result;
            }
            #[cfg(not(feature = "cuda"))]
            {
                let cpu_t = super::nsl_tensor_to_device(tensor_ptr, 0);
                let result = nsl_tensor_sum_dim(cpu_t, dim, keepdim);
                let gpu_result = super::nsl_tensor_to_device(result, tensor.device as i64);
                super::nsl_tensor_free(cpu_t);
                super::nsl_tensor_free(result);
                return gpu_result;
            }
        }
    }
    if super::int_ops::host_int(tensor_ptr) {
        return super::int_ops::reduce(tensor_ptr, dim, keepdim != 0, false);
    }
    let t_c = nsl_tensor_contiguous(tensor_ptr);
    let tensor = NslTensor::from_ptr(t_c);
    let input_shape = autodiff::tape_shape(tensor);
    let keepdim_bool = keepdim != 0;

    if dim == -1 {
        // Global reduction. f32 data is accumulated in f64: a running f32
        // sum stops absorbing unit-sized terms at 2^24 (sum(ones([2e7])) was
        // 16777216) and is already percent-level wrong on a few million
        // ordinary values — sum(w*w) over a [49152, 512] embedding read 5.7%
        // low.
        let total = sum_tensor(t_c, |v| v);
        let result = create_scalar_tensor_dtype(total, tensor.dtype);
        nsl_tensor_free(t_c);
        if autodiff::is_recording() {
            autodiff::maybe_record(autodiff::TapeOp::SumReduce {
                a: tensor_ptr,
                out: result,
                dim: -1,
                keepdim: false,
                input_shape,
            });
        }
        return result;
    }

    let ndim = tensor.ndim as usize;
    let d = if dim < 0 { (dim + ndim as i64) as usize } else { dim as usize };
    if d >= ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: sum_dim dimension {} out of range for {}D tensor", dim, ndim);
        std::process::abort();
    }

    let result_ptr = sum_axis(tensor, &input_shape, d, keepdim_bool, false);

    nsl_tensor_free(t_c);
    if autodiff::is_recording() {
        autodiff::maybe_record(autodiff::TapeOp::SumReduce {
            a: tensor_ptr,
            out: result_ptr,
            dim,
            keepdim: keepdim_bool,
            input_shape,
        });
    }
    result_ptr
}

/// Mean reduction along a dimension (dim=-1 means global).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_mean_dim(tensor_ptr: i64, dim: i64, keepdim: i64) -> i64 {
    // GPU dispatch: use native GPU sum then divide by count.
    {
        let tensor = NslTensor::from_ptr(tensor_ptr);
        if tensor.device > 0 {
            #[cfg(feature = "cuda")]
            {
                let keepdim_bool = keepdim != 0;
                let input_shape = autodiff::tape_shape(tensor);
                let c_ptr = super::nsl_tensor_contiguous(tensor_ptr);

                if dim == -1 {
                    // Global mean: gpu_global_sum / total_elements
                    let num_elements = tensor.len;
                    let sum_ptr = crate::cuda::gpu_global_sum_f32(c_ptr);
                    super::nsl_tensor_free(c_ptr);
                    // Divide by num_elements using scalar op
                    let inv = 1.0_f32 / num_elements as f32;
                    crate::cuda::gpu_scalar_op_inplace(sum_ptr, inv, crate::cuda::kernels::mul_scalar_f32_ptx(), "nsl_mul_scalar_f32\0");
                    if autodiff::is_recording() {
                        autodiff::maybe_record(autodiff::TapeOp::MeanReduce {
                            a: tensor_ptr, out: sum_ptr, dim: -1, keepdim: false,
                            num_elements, input_shape,
                        });
                    }
                    return sum_ptr;
                }

                let ndim = tensor.ndim as usize;
                let d = if dim < 0 { (dim + ndim as i64) as usize } else { dim as usize };
                let dim_size = input_shape[d];
                let sum_ptr = crate::cuda::gpu_sum_dim_f32(c_ptr, d, keepdim_bool);
                super::nsl_tensor_free(c_ptr);
                // Divide by dim_size using scalar op
                let inv = 1.0_f32 / dim_size as f32;
                crate::cuda::gpu_scalar_op_inplace(sum_ptr, inv, crate::cuda::kernels::mul_scalar_f32_ptx(), "nsl_mul_scalar_f32\0");
                if autodiff::is_recording() {
                    autodiff::maybe_record(autodiff::TapeOp::MeanReduce {
                        a: tensor_ptr, out: sum_ptr, dim, keepdim: keepdim_bool,
                        num_elements: dim_size, input_shape,
                    });
                }
                return sum_ptr;
            }
            #[cfg(not(feature = "cuda"))]
            {
                let cpu_t = super::nsl_tensor_to_device(tensor_ptr, 0);
                let result = nsl_tensor_mean_dim(cpu_t, dim, keepdim);
                let gpu_result = super::nsl_tensor_to_device(result, tensor.device as i64);
                super::nsl_tensor_free(cpu_t);
                super::nsl_tensor_free(result);
                return gpu_result;
            }
        }
    }
    if super::int_ops::host_int(tensor_ptr) {
        return super::int_ops::reduce(tensor_ptr, dim, keepdim != 0, true);
    }
    let t_c = nsl_tensor_contiguous(tensor_ptr);
    let tensor = NslTensor::from_ptr(t_c);
    let input_shape = autodiff::tape_shape(tensor);
    let keepdim_bool = keepdim != 0;

    if dim == -1 {
        // Global reduction
        if tensor.len == 0 {
            // Read before the free: the copy of a view dies with it.
            let dtype = tensor.dtype;
            nsl_tensor_free(t_c);
            return create_scalar_tensor_dtype(0.0, dtype);
        }
        let num_elements = tensor.len;
        // f64 accumulation for f32 data — see the global sum above.
        let total = sum_tensor(t_c, |v| v) / num_elements as f64;
        let result = create_scalar_tensor_dtype(total, tensor.dtype);
        nsl_tensor_free(t_c);
        if autodiff::is_recording() {
            autodiff::maybe_record(autodiff::TapeOp::MeanReduce {
                a: tensor_ptr,
                out: result,
                dim: -1,
                keepdim: false,
                num_elements,
                input_shape,
            });
        }
        return result;
    }

    let ndim = tensor.ndim as usize;
    let d = if dim < 0 { (dim + ndim as i64) as usize } else { dim as usize };
    if d >= ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: mean_dim dimension {} out of range for {}D tensor", dim, ndim);
        std::process::abort();
    }

    let dim_size = input_shape[d];
    let result_ptr = sum_axis(tensor, &input_shape, d, keepdim_bool, true);

    nsl_tensor_free(t_c);
    if autodiff::is_recording() {
        autodiff::maybe_record(autodiff::TapeOp::MeanReduce {
            a: tensor_ptr,
            out: result_ptr,
            dim,
            keepdim: keepdim_bool,
            num_elements: dim_size,
            input_shape,
        });
    }
    result_ptr
}

/// Reduce max along a dimension.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_reduce_max(tensor_ptr: i64, dim: i64, keepdim: i64) -> i64 {
    // GPU dispatch: native GPU max reduction kernel.
    {
        let tensor = NslTensor::from_ptr(tensor_ptr);
        if tensor.device > 0 {
            #[cfg(feature = "cuda")]
            {
                let keepdim_bool = keepdim != 0;
                let ndim = tensor.ndim as usize;
                let d = if dim < 0 { (dim + ndim as i64) as usize } else { dim as usize };
                let input_shape = autodiff::tape_shape(tensor);
                let c_ptr = super::nsl_tensor_contiguous(tensor_ptr);
                let result = crate::cuda::gpu_max_dim_f32(c_ptr, d, keepdim_bool);
                // The kernel returns the maxima only, and the backward needs
                // WHERE they were. This used to record `vec![0; out_len]`, so
                // the whole gradient of a GPU max went to index 0 of the
                // reduced dim whatever the data: for `[[1, 5, 2]]` the
                // gradient came back `[[1, 0, 0]]` where it is `[[0, 1, 0]]`.
                // Recompute the argmax on a host copy — only when recording.
                if autodiff::is_recording() {
                    let host_ptr = super::nsl_tensor_to_device(c_ptr, 0);
                    let host = NslTensor::from_ptr(host_ptr);
                    assert!(host.dtype == 1, "reduce_max: GPU tensors are f32 (got dtype {})", host.dtype);
                    let dim_size = input_shape[d] as usize;
                    let inner: usize = input_shape[d + 1..].iter().map(|&s| s as usize).product();
                    let outer: usize = input_shape[..d].iter().map(|&s| s as usize).product();
                    let mut saved_argmax = vec![0usize; outer * inner];
                    for o in 0..outer {
                        for k in 0..inner {
                            // First maximum wins, as on the CPU arm (strict `>`).
                            let mut best = f32::NEG_INFINITY;
                            for j in 0..dim_size {
                                let v = unsafe { *host.data_f32().add((o * dim_size + j) * inner + k) };
                                if v > best {
                                    best = v;
                                    saved_argmax[o * inner + k] = j;
                                }
                            }
                        }
                    }
                    super::nsl_tensor_free(host_ptr);
                    autodiff::maybe_record(autodiff::TapeOp::ReduceMax {
                        a: tensor_ptr,
                        out: result,
                        dim,
                        keepdim: keepdim_bool,
                        saved_argmax,
                        input_shape,
                    });
                }
                super::nsl_tensor_free(c_ptr);
                return result;
            }
            #[cfg(not(feature = "cuda"))]
            {
                let cpu_t = super::nsl_tensor_to_device(tensor_ptr, 0);
                let result = nsl_tensor_reduce_max(cpu_t, dim, keepdim);
                let gpu_result = super::nsl_tensor_to_device(result, tensor.device as i64);
                super::nsl_tensor_free(cpu_t);
                super::nsl_tensor_free(result);
                return gpu_result;
            }
        }
    }
    let t_c = nsl_tensor_contiguous(tensor_ptr);
    let tensor = NslTensor::from_ptr(t_c);
    let input_shape = autodiff::tape_shape(tensor);
    let keepdim_bool = keepdim != 0;
    let ndim = tensor.ndim as usize;
    let d = if dim < 0 { (dim + ndim as i64) as usize } else { dim as usize };

    if d >= ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: reduce_max dimension {} out of range for {}D tensor", dim, ndim);
        std::process::abort();
    }

    let lanes = around_axis(&input_shape, d);
    let result_ptr = crate::cpu::create_tensor_with_shape_rs_dtype(
        &reduced_shape(&input_shape, d, keepdim_bool),
        tensor.dtype,
    );
    let result = NslTensor::from_ptr(result_ptr);
    let out_total = result.len as usize;
    assert_eq!((tensor.len as usize, out_total), (lanes.0 * lanes.1 * lanes.2, lanes.0 * lanes.2));

    // Only the backward pass reads the positions.
    let recording = autodiff::is_recording();
    let mut argmax = if recording { vec![0usize; out_total] } else { Vec::new() };
    let found = (!argmax.is_empty()).then_some(Shared(argmax.as_mut_ptr()));
    if tensor.dtype == 1 {
        // SAFETY: an f32 tensor's data, and the result's.
        let (x, out) = unsafe {
            (elements(tensor.data_f32(), tensor), elements_mut(result.data_f32(), result))
        };
        max_of_floats(x, lanes, out, recording.then_some(&mut argmax));
    } else if tensor.dtype == DTYPE_FP16 {
        // SAFETY: an f16 tensor's data, and the result's.
        let x = unsafe { elements(tensor.data as *const half::f16, tensor) };
        let out = Shared(result.data as *mut half::f16);
        max_lanes(x, lanes, half::f16::NEG_INFINITY, out, found);
    } else if tensor.dtype == DTYPE_BF16 {
        // SAFETY: a bf16 tensor's data, and the result's.
        let x = unsafe { elements(tensor.data as *const half::bf16, tensor) };
        let out = Shared(result.data as *mut half::bf16);
        max_lanes(x, lanes, half::bf16::NEG_INFINITY, out, found);
    } else if out_total > 0 {
        // SAFETY: an f64 tensor's data (`data_f64` refuses any other dtype),
        // and the result's.
        let (x, out) = unsafe {
            (elements(tensor.data_f64(), tensor), elements_mut(result.data_f64(), result))
        };
        max_of_floats(x, lanes, out, recording.then_some(&mut argmax));
    }

    nsl_tensor_free(t_c);
    if autodiff::is_recording() {
        autodiff::maybe_record(autodiff::TapeOp::ReduceMax {
            a: tensor_ptr,
            out: result_ptr,
            dim,
            keepdim: keepdim_bool,
            saved_argmax: argmax,
            input_shape,
        });
    }
    result_ptr
}

/// `NSL_GATHER_DIM_GPU=0` forces the historical CPU redirect, so the device
/// kernel can be A/B'd against it on a real workload.
#[cfg(feature = "cuda")]
fn gather_dim_gpu_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NSL_GATHER_DIM_GPU").ok().as_deref() != Some("0"))
}

/// Gather along a dimension: output[b] = tensor[b, indices[b]] (for dim=1, 2D input).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_gather(tensor_ptr: i64, dim: i64, indices_ptr: i64) -> i64 {
    // GPU dispatch: native GPU gather kernel (dim 0) or CPU-redirect (other dims).
    {
        let tensor = NslTensor::from_ptr(tensor_ptr);
        if tensor.device > 0 {
            let ndim = tensor.ndim;
            #[allow(unused_variables)]
            let d = if dim < 0 { ndim + dim } else { dim };
            #[cfg(feature = "cuda")]
            if d == 0 {
                // Native GPU gather along dim 0
                let t_c = nsl_tensor_contiguous(tensor_ptr);
                let result = crate::cuda::gpu_gather_f32(t_c, indices_ptr);
                super::nsl_tensor_free(t_c);
                // Tape record on the GPU arm — mirrors the CPU record site
                // (indices saved with a refcount bump for backward).
                if autodiff::is_recording() {
                    let input_shape = autodiff::tape_shape(NslTensor::from_ptr(tensor_ptr));
                    NslTensor::from_ptr(indices_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                    autodiff::maybe_record(autodiff::TapeOp::Gather {
                        a: tensor_ptr,
                        out: result,
                        dim,
                        indices_ptr,
                        input_shape,
                    });
                }
                return result;
            }
            // Non-zero dims: gather on the device when the layout allows it.
            // The CPU redirect below copies the WHOLE tensor both ways, which for
            // cross_entropy's `gather(log_probs, 1, targets)` is the entire
            // [B*S, vocab] tensor — 192 MB each way at 1024x49152.
            #[cfg(feature = "cuda")]
            if tensor.dtype == 1 && gather_dim_gpu_enabled() {
                let d = d as usize;
                let shape = super::get_shape_vec(tensor);
                if d < shape.len() {
                    let outer: usize =
                        shape[..d].iter().map(|&s| s as usize).product::<usize>().max(1);
                    let inner: usize =
                        shape[d + 1..].iter().map(|&s| s as usize).product::<usize>().max(1);
                    let gather_dim_size = shape[d] as usize;
                    let idx_t = NslTensor::from_ptr(indices_ptr);

                    // `gpu_gather_dim_f32` stages the indices as f32, which is
                    // exact only up to 2^24. Every valid index is below
                    // `gather_dim_size`, so bounding that bounds the indices —
                    // a larger axis falls through to the CPU path, which reads
                    // them as i64.
                    const F32_EXACT_INT_MAX: usize = 1 << 24;
                    if idx_t.len as usize == outer && gather_dim_size <= F32_EXACT_INT_MAX {
                        // Read the index vector to the host to validate it. It is
                        // `outer` elements, so this is kilobytes; keeping the
                        // check preserves the CPU path's abort-on-out-of-range.
                        //
                        // `read_index` addresses `data` linearly and ignores
                        // strides, so the indices have to be made contiguous
                        // first — `nsl_tensor_to_device(p, 0)` is a refcount bump
                        // that materializes nothing when they are already on the
                        // host, which left a strided index view being read as if
                        // it were dense. The CPU arm below calls
                        // `nsl_tensor_contiguous` for exactly this reason.
                        let idx_cpu = super::nsl_tensor_to_device(indices_ptr, 0);
                        let idx_dense = nsl_tensor_contiguous(idx_cpu);
                        let idx_view = NslTensor::from_ptr(idx_dense);
                        let mut host_idx: Vec<i64> = Vec::with_capacity(outer);
                        for o in 0..outer {
                            host_idx.push(idx_view.read_index(o));
                        }
                        super::nsl_tensor_free(idx_dense);
                        super::nsl_tensor_free(idx_cpu);

                        if let Some(bad) = host_idx
                            .iter()
                            .find(|&&i| i < 0 || i as usize >= gather_dim_size)
                        {
                            crate::nsl_log!(ERROR, "nsl", "nsl: gather index {} out of bounds for dim {} with size {}",
                                bad, d, gather_dim_size
                            );
                            std::process::abort();
                        }

                        let t_c = nsl_tensor_contiguous(tensor_ptr);
                        let out_data = crate::cuda::gpu_gather_dim_f32(
                            t_c,
                            &host_idx,
                            outer as u64,
                            gather_dim_size as u64,
                            inner as u64,
                        );
                        super::nsl_tensor_free(t_c);

                        if !out_data.is_null() {
                            // Output shape is the input shape with dim d removed.
                            let out_shape_vec: Vec<i64> = shape
                                .iter()
                                .enumerate()
                                .filter(|&(i, _)| i != d)
                                .map(|(_, &v)| v)
                                .collect();
                            let out_ndim = out_shape_vec.len().max(1) as i64;
                            let shape_ptr = crate::memory::checked_alloc(
                                out_ndim as usize * std::mem::size_of::<i64>(),
                            ) as *mut i64;
                            if out_shape_vec.is_empty() {
                                unsafe { *shape_ptr = 1 };
                            } else {
                                for (i, &v) in out_shape_vec.iter().enumerate() {
                                    unsafe { *shape_ptr.add(i) = v };
                                }
                            }
                            let strides_ptr =
                                NslTensor::compute_strides(shape_ptr, out_ndim);
                            let result = Box::new(NslTensor::new(
                                out_data,
                                shape_ptr,
                                strides_ptr,
                                out_ndim,
                                (outer * inner) as i64,
                                tensor.device,
                                1,
                                1,
                                0,
                            ));
                            let result_ptr = NslTensor::publish(result);
                            if autodiff::is_recording() {
                                let input_shape = autodiff::tape_shape(NslTensor::from_ptr(tensor_ptr));
                                NslTensor::from_ptr(indices_ptr)
                                    .refcount
                                    .fetch_add(1, Ordering::SeqCst);
                                autodiff::maybe_record(autodiff::TapeOp::Gather {
                                    a: tensor_ptr,
                                    out: result_ptr,
                                    dim,
                                    indices_ptr,
                                    input_shape,
                                });
                            }
                            return result_ptr;
                        }
                    }
                }
            }

            // Fallback for non-zero dims: CPU redirect
            let was_recording = autodiff::is_recording();
            let gpu_result = {
                // Pause the tape across the CPU redirect (see nsl_tensor_stack).
                let _pause = autodiff::TapePause::new();
                let cpu_t = super::nsl_tensor_to_device(tensor_ptr, 0);
                let cpu_i = super::nsl_tensor_to_device(indices_ptr, 0);
                let result = nsl_tensor_gather(cpu_t, dim, cpu_i);
                let gpu_result = super::nsl_tensor_to_device(result, tensor.device as i64);
                super::nsl_tensor_free(cpu_t);
                super::nsl_tensor_free(cpu_i);
                super::nsl_tensor_free(result);
                gpu_result
            };
            if was_recording {
                let input_shape = autodiff::tape_shape(NslTensor::from_ptr(tensor_ptr));
                NslTensor::from_ptr(indices_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                autodiff::maybe_record(autodiff::TapeOp::Gather {
                    a: tensor_ptr,
                    out: gpu_result,
                    dim,
                    indices_ptr,
                    input_shape,
                });
            }
            return gpu_result;
        }
    }
    let t_c = nsl_tensor_contiguous(tensor_ptr);
    let i_c = nsl_tensor_contiguous(indices_ptr);
    let tensor = NslTensor::from_ptr(t_c);
    let indices = NslTensor::from_ptr(i_c);
    let input_shape = autodiff::tape_shape(tensor);
    let ndim = tensor.ndim as usize;
    let d = if dim < 0 { (dim + ndim as i64) as usize } else { dim as usize };

    if d >= ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: gather dimension {} out of range for {}D tensor", dim, ndim);
        std::process::abort();
    }

    let num_indices = indices.len as usize;
    let gather_dim_size = input_shape[d] as usize;

    // Output shape: input shape with d_dim replaced by num_indices
    let out_shape: Vec<i64> = input_shape.iter().enumerate()
        .filter(|&(i, _)| i != d)
        .map(|(_, &s)| s)
        .collect();

    // Compute the number of "outer" elements (product of dims before d)
    // and "inner" elements (product of dims after d)
    let outer: usize = input_shape[..d].iter().map(|&s| s as usize).product::<usize>().max(1);
    let inner: usize = input_shape[d+1..].iter().map(|&s| s as usize).product::<usize>().max(1);

    // indices must match outer dimension count
    if num_indices != outer {
        crate::nsl_log!(ERROR, "nsl", "nsl: gather dim={} requires indices length ({}) == outer size ({})",
            d, num_indices, outer
        );
        std::process::abort();
    }

    let result_ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&out_shape, tensor.dtype);
    let result = NslTensor::from_ptr(result_ptr);

    // General N-D gather along dimension d:
    for o in 0..outer {
        let raw_idx = indices.read_index(o);
        if raw_idx < 0 || raw_idx as usize >= gather_dim_size {
            crate::nsl_log!(ERROR, "nsl", "nsl: gather index {} out of bounds for dim {} with size {}",
                raw_idx, d, gather_dim_size
            );
            std::process::abort();
        }
        let idx = raw_idx as usize;
        let in_base = o * gather_dim_size * inner + idx * inner;
        let out_base = o * inner;
        for k in 0..inner {
            if tensor.dtype == 1 {
                let val = unsafe { *tensor.data_f32().add(in_base + k) };
                unsafe { *result.data_f32().add(out_base + k) = val };
            } else if halfprec::is_half(tensor.dtype) {
                // The 16 bits as they are.
                let from = unsafe { *(tensor.data as *const u16).add(in_base + k) };
                unsafe { *(result.data as *mut u16).add(out_base + k) = from };
            } else {
                let val = unsafe { *tensor.data_f64().add(in_base + k) };
                unsafe { *result.data_f64().add(out_base + k) = val };
            }
        }
    }

    nsl_tensor_free(t_c);
    nsl_tensor_free(i_c);
    if autodiff::is_recording() {
        // Save indices for backward
        NslTensor::from_ptr(indices_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        autodiff::maybe_record(autodiff::TapeOp::Gather {
            a: tensor_ptr,
            out: result_ptr,
            dim,
            indices_ptr,
            input_shape,
        });
    }
    result_ptr
}

/// Softmax along a dimension.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_softmax(tensor_ptr: i64, dim: i64) -> i64 {
    if super::int_ops::host_int(tensor_ptr) {
        super::int_ops::refuse("softmax", tensor_ptr);
    }
    // GPU dispatch: native GPU softmax kernel (last dim) or CPU-redirect (other dims)
    {
        let tensor = NslTensor::from_ptr(tensor_ptr);
        if tensor.device > 0 {
            // Normalize dim
            let ndim = tensor.ndim;
            let d = if dim < 0 { ndim + dim } else { dim };
            // Native GPU kernel for last-dim softmax (the common case)
            if d == ndim - 1 {
                #[cfg(feature = "cuda")]
                {
                    // Ensure contiguous for GPU kernel
                    let c_ptr = super::nsl_tensor_contiguous(tensor_ptr);
                    let result = crate::cuda::gpu_softmax_f32(c_ptr);
                    super::nsl_tensor_free(c_ptr);
                    // Tape record on the GPU arm — mirrors the CPU record site
                    // (softmax output saved with a refcount bump for backward).
                    if autodiff::is_recording() {
                        NslTensor::from_ptr(result).refcount.fetch_add(1, Ordering::SeqCst);
                        autodiff::maybe_record(autodiff::TapeOp::Softmax {
                            a: tensor_ptr,
                            out: result,
                            saved_out: result,
                            dim,
                        });
                    }
                    return result;
                }
            }
            // Non-last-dim: CPU redirect
            let was_recording = autodiff::is_recording();
            let gpu_result = {
                // Pause the tape across the CPU redirect (see nsl_tensor_stack).
                let _pause = autodiff::TapePause::new();
                let cpu_t = super::nsl_tensor_to_device(tensor_ptr, 0);
                let result = nsl_tensor_softmax(cpu_t, dim);
                let gpu_result = super::nsl_tensor_to_device(result, tensor.device as i64);
                super::nsl_tensor_free(cpu_t);
                super::nsl_tensor_free(result);
                gpu_result
            };
            if was_recording {
                NslTensor::from_ptr(gpu_result).refcount.fetch_add(1, Ordering::SeqCst);
                autodiff::maybe_record(autodiff::TapeOp::Softmax {
                    a: tensor_ptr,
                    out: gpu_result,
                    saved_out: gpu_result,
                    dim,
                });
            }
            return gpu_result;
        }
    }
    if let Some(dtype) = halfprec::host_half(tensor_ptr) {
        let result = halfprec::in_f32(dtype, [tensor_ptr], |[x]| nsl_tensor_softmax(x, dim));
        record_softmax(tensor_ptr, result, dim);
        return result;
    }
    let a_c = nsl_tensor_contiguous(tensor_ptr);
    let a = NslTensor::from_ptr(a_c);
    let len = a.len;
    let ndim = a.ndim;
    let shape = NslTensor::copy_shape(a.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);

    // Normalize dim
    let d = if dim < 0 { ndim + dim } else { dim };
    if d < 0 || d >= ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: softmax: dim {} out of range for {}D tensor", dim, ndim);
        std::process::abort();
    }
    let extents = crate::vmath::axis_extents(&crate::cpu::get_shape_vec(a), d as usize);

    let data = if a.dtype == 1 {
        let dst = checked_alloc((len as usize) * std::mem::size_of::<f32>()) as *mut f32;
        // SAFETY: the extents are those of the row-major `a_c`, and `dst` is
        // new.
        unsafe { crate::vmath::softmax_slices(a.data_f32(), dst, extents, 2) };
        dst as *mut c_void
    } else {
        let src = [a.data_f64() as *const f64];
        let dst = checked_alloc((len as usize) * std::mem::size_of::<f64>()) as *mut f64;
        // SAFETY: as above.
        unsafe { crate::vmath::apply_to_slices(src, dst, extents, 10, crate::vmath::Softmax) };
        dst as *mut c_void
    };

    let result = Box::new(NslTensor::new(
        data,
        shape,
        strides,
        ndim,
        len,
        a.device,
        a.dtype,
        1,
        0,
    ));
    let result = NslTensor::publish(result);
    nsl_tensor_free(a_c);
    record_softmax(tensor_ptr, result, dim);
    result
}

/// The tape and trace records of a host softmax.
fn record_softmax(tensor_ptr: i64, result: i64, dim: i64) {
    if autodiff::is_recording() {
        NslTensor::from_ptr(result).refcount.fetch_add(1, Ordering::SeqCst);
        autodiff::maybe_record(autodiff::TapeOp::Softmax {
            a: tensor_ptr,
            out: result,
            saved_out: result,
            dim,
        });
    }
    #[cfg(feature = "interop-onnx")]
    crate::trace::record(crate::trace::OpType::Softmax, &[tensor_ptr], result, vec![("axis".to_string(), crate::trace::AttrValue::Int(dim))]);
}

#[cfg(test)]
mod lane_tests {
    use super::*;
    use crate::cpu::create_tensor_with_shape_rs_dtype;
    use crate::tensor::nsl_tensor_transpose;
    use crate::vmath::{run_on, Isa};

    /// Values whose sum depends on the order of the additions, with a few NaNs
    /// and both zeros among them.
    fn value(i: usize) -> f64 {
        match i % 97 {
            13 => -0.0,
            29 => f64::NAN,
            _ => (((i * 7919) % 2003) as f64 - 1001.0) * if i.is_multiple_of(11) { 1.0e7 } else { 1.0e-3 },
        }
    }

    fn filled(shape: &[i64], dtype: u16) -> i64 {
        let p = create_tensor_with_shape_rs_dtype(shape, dtype);
        let t = NslTensor::from_ptr_ref(p);
        for i in 0..t.len as usize {
            t.write_scalar_from_f64(i, value(i));
        }
        p
    }

    fn bits(p: i64) -> Vec<u64> {
        let t = NslTensor::from_ptr_ref(p);
        (0..t.len as usize).map(|i| t.read_scalar_as_f64(i).to_bits()).collect()
    }

    fn shape_of(p: i64) -> Vec<i64> {
        crate::tensor::get_shape_vec(NslTensor::from_ptr_ref(p))
    }

    /// The elements of a tensor in row-major order, through its strides.
    fn logical(p: i64) -> Vec<f64> {
        let t = NslTensor::from_ptr_ref(p);
        let (shape, strides) = crate::tensor::strided_copy::layout(t);
        (0..t.len)
            .map(|flat| {
                let (mut rest, mut at) = (flat, 0);
                for (&n, &step) in shape.iter().zip(strides).rev() {
                    at += rest % n * step;
                    rest /= n;
                }
                t.read_scalar_as_f64(at as usize)
            })
            .collect()
    }

    /// Sum, mean and max of every lane, and where each max is, one lane at a time.
    fn one_lane_at_a_time(x: &[f64], shape: &[i64], d: usize, dtype: u16) -> ([Vec<u64>; 3], Vec<usize>) {
        let (outer, n, inner) = around_axis(shape, d);
        let narrow = |v: f64| if dtype == 1 { v as f32 as f64 } else { v };
        let (mut sums, mut means, mut maxes, mut positions) = (vec![], vec![], vec![], vec![]);
        for o in 0..outer {
            for i in 0..inner {
                let (mut total, mut best, mut at) = (0.0f64, f64::NEG_INFINITY, 0);
                for k in 0..n {
                    let v = x[(o * n + k) * inner + i];
                    total += v;
                    if v > best {
                        (best, at) = (v, k);
                    }
                }
                let mean = if dtype == 1 { (total as f32 / n as f32) as f64 } else { total / n as f64 };
                sums.push(narrow(total).to_bits());
                means.push(mean.to_bits());
                maxes.push(best.to_bits());
                positions.push(at);
            }
        }
        ([sums, means, maxes], positions)
    }

    fn check(p: i64, what: &str) {
        let (shape, dtype) = (shape_of(p), NslTensor::from_ptr_ref(p).dtype);
        let x = logical(p);
        for d in 0..shape.len() {
            let (want, positions) = one_lane_at_a_time(&x, &shape, d, dtype);
            for keepdim in [false, true] {
                let ops: [extern "C" fn(i64, i64, i64) -> i64; 3] =
                    [nsl_tensor_sum_dim, nsl_tensor_mean_dim, nsl_tensor_reduce_max];
                for (name, (op, want)) in ["sum", "mean", "max"].iter().zip(ops.iter().zip(&want)) {
                    // The dim may be counted from the end.
                    let dim = if keepdim { d as i64 - shape.len() as i64 } else { d as i64 };
                    // A sum of dim -1 is the global one.
                    if dim == -1 && *name != "max" {
                        continue;
                    }
                    let out = op(p, dim, keepdim as i64);
                    assert_eq!(shape_of(out), reduced_shape(&shape, d, keepdim), "{what} {name} {shape:?} dim {d}");
                    assert!(bits(out) == *want, "{what} {name} of {shape:?} along {d}, dtype {dtype}");
                    nsl_tensor_free(out);
                }
            }
            // The positions the backward pass asks for.
            let lanes = around_axis(&shape, d);
            let values: Vec<f64> = x.clone();
            let mut out = vec![0.0f64; lanes.0 * lanes.2];
            let mut at = vec![usize::MAX; lanes.0 * lanes.2];
            max_lanes(
                &values,
                lanes,
                f64::NEG_INFINITY,
                Shared(out.as_mut_ptr()),
                Some(Shared(at.as_mut_ptr())),
            );
            assert_eq!(at, positions, "{what} argmax of {shape:?} along {d}");
        }
    }

    /// Every NaN of a lane has its own payload, so the bits say which one the
    /// sum kept: the last, in a vectorised stretch of a row as in its
    /// remainder, and for any number of threads.
    #[test]
    fn the_last_nan_of_a_lane_survives() {
        // Lanes side by side (the middle case splits them over several
        // blocks), and lanes each in one run.
        for (outer, n, inner) in [(1, 2, 9), (2, 3, 1301), (19, 5, 1)] {
            for dtype in [0, 1] {
                let p = create_tensor_with_shape_rs_dtype(&[outer as i64, n as i64, inner as i64], dtype);
                let t = NslTensor::from_ptr_ref(p);
                let nan = |k: usize| {
                    let sign: f32 = if k % 2 == 1 { -1.0 } else { 1.0 };
                    match dtype {
                        1 => f32::from_bits(0x7fc0_0001 + k as u32).copysign(sign) as f64,
                        _ => f64::from_bits(0x7ff8_0000_0000_0001 + k as u64).copysign(sign.into()),
                    }
                };
                for flat in 0..t.len as usize {
                    let k = flat / inner % n;
                    if dtype == 1 {
                        unsafe { *t.data_f32().add(flat) = nan(k) as f32 };
                    } else {
                        unsafe { *t.data_f64().add(flat) = nan(k) };
                    }
                }
                for op in [nsl_tensor_sum_dim, nsl_tensor_mean_dim] {
                    let out = op(p, 1, 0);
                    assert!(
                        bits(out) == vec![nan(n - 1).to_bits(); outer * inner],
                        "[{outer}, {n}, {inner}], dtype {dtype}"
                    );
                    nsl_tensor_free(out);
                }
                nsl_tensor_free(p);
            }
        }
    }

    /// The mean of everything, of a view that holds nothing: the row-major
    /// copy it reads is freed before the result is made. Valgrind and Miri see
    /// a read of that copy's header after the free.
    #[test]
    fn global_mean_of_an_empty_view_keeps_the_dtype() {
        for dtype in [0, 1] {
            let p = create_tensor_with_shape_rs_dtype(&[0, 3], dtype);
            let view = nsl_tensor_transpose(p, 0, 1);
            let out = nsl_tensor_mean_dim(view, -1, 0);
            assert_eq!(NslTensor::from_ptr_ref(out).dtype, dtype);
            assert_eq!(bits(out), [0]);
            for t in [out, view, p] {
                nsl_tensor_free(t);
            }
        }
    }

    /// `sum_all`'s blocks and lanes written out, one addition at a time.
    fn summed_by_the_rule(x: &[f64], term: fn(f64) -> f64) -> f64 {
        let total = x.chunks(SUM_BLOCK).fold(0.0, |total, block| {
            let mut lanes = [0.0; SUM_LANES];
            for (k, &v) in block.iter().enumerate() {
                lanes[k % SUM_LANES] += term(v);
            }
            for width in [8, 4, 2, 1] {
                for i in 0..width {
                    lanes[i] += lanes[i + width];
                }
            }
            total + lanes[0]
        });
        let mut in_order = x.iter().scan(0.0, |running: &mut f64, &v| {
            *running += term(v);
            Some(*running)
        });
        match in_order.find(|v| v.is_nan()) {
            Some(first) if total.is_nan() => first,
            _ => total,
        }
    }

    const TERMS: [fn(f64) -> f64; 2] = [|v| v, |v| v * v];

    /// Values of very different sizes, so that another order of additions
    /// gives other bits.
    fn uneven(len: usize) -> Vec<f32> {
        (0..len).map(|i| (i as f32).sin() * 10f32.powi((i % 17) as i32 - 8)).collect()
    }

    #[test]
    fn a_whole_sum_has_the_same_bits_for_any_threads_and_instruction_set() {
        let block = SUM_BLOCK;
        for len in [0, 1, 15, 16, 17, block - 1, block, block + 1, 3 * block + 5, 700 * block + 9] {
            let x = uneven(len);
            let wide: Vec<f64> = x.iter().map(|&v| f64::from(v) / 3.0).collect();
            let narrow: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
            for term in TERMS {
                for threads in [0, 1, 2, 3, 5, 8, 64] {
                    let got = sum_all_on(threads, &x, term);
                    let want = summed_by_the_rule(&narrow, term);
                    assert_eq!(got.to_bits(), want.to_bits(), "f32, {len} elements, {threads} threads");
                    let got = sum_all_on(threads, &wide, term);
                    let want = summed_by_the_rule(&wide, term);
                    assert_eq!(got.to_bits(), want.to_bits(), "f64, {len} elements, {threads} threads");
                }
                let blocks: Vec<u64> = x.chunks(block).map(|b| summed_by_the_rule(
                    &b.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(), term).to_bits()).collect();
                for isa in Isa::supported() {
                    let mut sums = vec![0.0; blocks.len()];
                    // SAFETY: `supported` names only what the CPU has.
                    unsafe { run_on(isa, SumBlocks { x: &x, sums: &mut sums, term }) };
                    assert!(sums.iter().map(|v| v.to_bits()).eq(blocks.iter().copied()), "{isa:?}, {len}");
                }
            }
            // Integers add up exactly in any order: no element is missed or
            // counted twice.
            let ints: Vec<f32> = (0..len).map(|i| (i % 1000) as f32 - 300.0).collect();
            let exact: i64 = (0..len).map(|i| (i % 1000) as i64 - 300).sum();
            assert_eq!(sum_all_on(3, &ints, |v| v), exact as f64, "{len}");
        }
    }

    /// The global sum and mean of special values, as a tensor and as a view.
    /// The results are what adding one element after another gives.
    #[test]
    fn a_whole_sum_keeps_nan_infinity_and_the_sign_of_zero() {
        const INF: f64 = f64::INFINITY;
        // Two NaNs that can be told apart, in f32 as in f64.
        let first = f64::from_bits(0x7ff8_2000_0000_0000);
        let second = f64::from_bits(0xfff8_4000_0000_0000);
        // Long enough for several blocks, the NaNs in two of them.
        let mut long = vec![1.0; 3 * SUM_BLOCK];
        long[17] = first;
        long[2 * SUM_BLOCK + 3] = second;
        let cases: [(Vec<f64>, Option<f64>); 12] = [
            (vec![], Some(0.0)),
            (vec![-0.0; 3], Some(0.0)),
            (vec![-0.0; 2 * SUM_BLOCK + 1], Some(0.0)),
            (vec![1.0, -1.0], Some(0.0)),
            (vec![1.0, INF, 2.0], Some(INF)),
            (vec![-INF, 2.0], Some(-INF)),
            (vec![INF, -INF], None),
            (vec![first, 1.0, second], Some(first)),
            (vec![second, 1.0, first], Some(second)),
            // In the second and third running sums, which are added to each
            // other in the other order.
            (vec![1.0, first, second], Some(first)),
            (vec![1.0, second, first], Some(second)),
            (long, Some(first)),
        ];
        for (values, want) in &cases {
            for dtype in [0, 1] {
                let p = create_tensor_with_shape_rs_dtype(&[values.len() as i64, 1], dtype);
                let t = NslTensor::from_ptr_ref(p);
                for (i, &v) in values.iter().enumerate() {
                    t.write_scalar_from_f64(i, v);
                }
                let view = nsl_tensor_transpose(p, 0, 1);
                for x in [p, view] {
                    let ops: [extern "C" fn(i64, i64, i64) -> i64; 2] = [nsl_tensor_sum_dim, nsl_tensor_mean_dim];
                    for (op, mean) in ops.into_iter().zip([false, true]) {
                        let out = op(x, -1, 0);
                        assert_eq!(NslTensor::from_ptr_ref(out).dtype, dtype);
                        let got = f64::from_bits(bits(out)[0]);
                        let what = format!("{} values of dtype {dtype}: {got:?}", values.len());
                        match *want {
                            None => assert!(got.is_nan(), "{what}"),
                            Some(w) if w.is_nan() => assert_eq!(got.to_bits(), w.to_bits(), "{what}"),
                            Some(w) if mean && !values.is_empty() => {
                                assert_eq!(got.to_bits(), (w / values.len() as f64).to_bits(), "{what}")
                            }
                            Some(w) => assert_eq!(got.to_bits(), w.to_bits(), "{what}"),
                        }
                        nsl_tensor_free(out);
                    }
                }
                nsl_tensor_free(view);
                nsl_tensor_free(p);
            }
        }
    }

    /// `sum`, `mean`, `sum_sq` and the norm `clip_grad_norm` scales by all add
    /// by the one rule.
    #[test]
    fn every_whole_sum_of_a_tensor_adds_by_the_same_rule() {
        let len = 3 * SUM_BLOCK + 5;
        let first: Vec<f64> = uneven(len).iter().map(|&v| f64::from(v) / 3.0).collect();
        let second: Vec<f64> = uneven(len + 40)[40..].iter().map(|&v| f64::from(v) / 7.0).collect();
        let [a, b] = [&first, &second].map(|values| {
            let p = create_tensor_with_shape_rs_dtype(&[len as i64], 0);
            for (i, &v) in values.iter().enumerate() {
                NslTensor::from_ptr_ref(p).write_scalar_from_f64(i, v);
            }
            p
        });
        let [sum, squares] = TERMS.map(|term| summed_by_the_rule(&first, term));

        let out = nsl_tensor_sum_dim(a, -1, 0);
        assert_eq!(bits(out), [sum.to_bits()], "sum");
        nsl_tensor_free(out);
        let out = nsl_tensor_mean_dim(a, -1, 0);
        assert_eq!(bits(out), [(sum / len as f64).to_bits()], "mean");
        nsl_tensor_free(out);
        assert_eq!(crate::tensor::nsl_tensor_sum_sq(a).to_bits(), squares.to_bits(), "sum_sq");

        let norm = (squares + summed_by_the_rule(&second, TERMS[1])).sqrt();
        let scale = 1.0 / (norm + 1e-8);
        let list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(list, a);
        crate::list::nsl_list_push(list, b);
        crate::tensor::nsl_clip_grad_norm(list, 1.0);
        for (p, values) in [(a, &first), (b, &second)] {
            assert!(bits(p).into_iter().eq(values.iter().map(|v| (v * scale).to_bits())), "clip_grad_norm");
        }
        crate::list::nsl_list_free(list);
        nsl_tensor_free(a);
        nsl_tensor_free(b);
    }

    /// `sum_sq` and `clip_grad_norm` take any host tensor. A view's elements
    /// are those of its shape, not the `len` that follow its first: an
    /// expanded view does not even hold that many.
    #[test]
    fn a_whole_sum_reads_a_view_by_its_shape() {
        for dtype in [0, 1] {
            let base = create_tensor_with_shape_rs_dtype(&[8], dtype);
            for i in 0..8 {
                NslTensor::from_ptr_ref(base).write_scalar_from_f64(i, (i + 1) as f64);
            }
            // Every other element: 1, 3, 5, 7.
            let stepped = NslTensor::new_view_i64(base, &[4], &[2], 1, 4);
            assert_eq!(crate::tensor::nsl_tensor_sum_sq(stepped), 84.0, "dtype {dtype}");
            // Those four, a thousand times over.
            let shape = crate::list::nsl_list_new();
            crate::list::nsl_list_push(shape, 1000);
            crate::list::nsl_list_push(shape, 4);
            let expanded = crate::tensor::nsl_tensor_expand(stepped, shape);
            assert_eq!(crate::tensor::nsl_tensor_sum_sq(expanded), 84_000.0, "dtype {dtype}");

            // The view cannot be rescaled in place, but it counts in the norm
            // that the other gradient is scaled by.
            let dense = create_tensor_with_shape_rs_dtype(&[1], dtype);
            NslTensor::from_ptr_ref(dense).write_scalar_from_f64(0, 1.0);
            let list = crate::list::nsl_list_new();
            crate::list::nsl_list_push(list, expanded);
            crate::list::nsl_list_push(list, dense);
            crate::tensor::nsl_clip_grad_norm(list, 1.0);
            let scale = 1.0 / (84_001.0f64.sqrt() + 1e-8);
            let want = if dtype == 1 { f64::from(scale as f32) } else { scale };
            assert_eq!(NslTensor::from_ptr_ref(dense).read_scalar_as_f64(0), want, "dtype {dtype}");

            crate::list::nsl_list_free(list);
            crate::list::nsl_list_free(shape);
            for p in [dense, expanded, stepped, base] {
                nsl_tensor_free(p);
            }
        }
    }

    #[test]
    fn reductions_have_the_bits_of_one_lane_at_a_time() {
        let shapes: &[&[i64]] = &[
            &[1],
            &[5],
            &[3, 4],
            &[2, 3, 4],
            &[4, 1, 5],
            &[2, 3, 2, 3],
            // Lanes longer than one block of either kind.
            &[3, 1300],
            &[1300, 3],
            &[2, 37, 9],
            // Large enough for several threads.
            &[3, 200_000],
            &[2000, 700],
            // Whole lanes a block at a time, turned, with and without a rest.
            &[16, 8],
            &[9, 16],
            // Turned lanes too long to be asked for ahead.
            &[16, 1300],
            &[25, 43],
            &[8, 7],
            // Nothing to reduce, or nothing to write.
            &[0, 3],
            &[3, 0],
            &[2, 0, 3],
        ];
        for shape in shapes {
            for dtype in [0, 1] {
                let p = filled(shape, dtype);
                check(p, "packed");
                if shape.len() >= 2 {
                    let t = nsl_tensor_transpose(p, 0, shape.len() as i64 - 1);
                    check(t, "transposed");
                    nsl_tensor_free(t);
                }
                nsl_tensor_free(p);
            }
        }
    }
}
