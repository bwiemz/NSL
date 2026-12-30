//! Sampling primitives for NSL: topk, multinomial, argmax, cumsum, lt_scalar, RNG.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;

use crate::autodiff;
use crate::cpu::{create_tensor_with_shape_rs, create_tensor_with_shape_rs_dtype, get_shape_vec};
use crate::dict::{nsl_dict_new, nsl_dict_set_str};
use crate::par::{self, Shared};
use crate::string::nsl_str_from_rust;
use crate::tensor::array_ops::{argmax_positions, fail, require_f32_indices, F32_EXACT};
use crate::tensor::halfprec;
use crate::tensor::int_ops;
use crate::tensor::reduction::around_axis;
use crate::tensor::{
    f32_to_bf16_bits, f32_to_f16_bits, nsl_tensor_free, nsl_tensor_to_device, with_row_major, NslTensor,
    DTYPE_F64, DTYPE_FP16,
};
use crate::vmath::{vectorised, Vectorised};

// ---------------------------------------------------------------------------
// GPU-input redirect
// ---------------------------------------------------------------------------

/// CPU redirect shared by the sampling FFIs below. Every one of them is a
/// host-side implementation, and a GPU tensor's `data` is a device pointer
/// (`cuda::inner::alloc_managed`) that must never be dereferenced on the
/// host. Stages the input on the CPU, re-enters the op there, and hands the
/// result back on the input's device — mirroring the non-dim-0 arm of
/// `nsl_tensor_gather`.
///
/// Index outputs (argmax, multinomial, topk indices) come back in the
/// input's dtype -- see [`index_output_in_operand_dtype`] -- so the upload
/// here is a byte copy, not a narrowing.
fn redirect_gpu_input_to_host(tensor_ptr: i64, op: impl FnOnce(i64) -> i64) -> i64 {
    let device = NslTensor::from_ptr(tensor_ptr).device;
    // Pause the tape across the CPU redirect (see nsl_tensor_stack).
    let _pause = autodiff::TapePause::new();
    let cpu_in = nsl_tensor_to_device(tensor_ptr, 0);
    let cpu_out = op(cpu_in);
    let dev_out = nsl_tensor_to_device(cpu_out, device as i64);
    nsl_tensor_free(cpu_in);
    nsl_tensor_free(cpu_out);
    dev_out
}

/// An index output in its operand's dtype: f64 only for an f64 input, f32
/// for anything else (C5: helpers mint their operand's dtype). The ops build
/// indices in f64 and convert once here; f32 is exact below 2^24, far above
/// any vocab (`argmax`, `topk` and `multinomial` refuse an index above it).
/// They used to return f64 whatever the input, which an upload to the input's
/// GPU then narrowed, and which an f64-refusing upload cannot.
fn index_output_in_operand_dtype(f64_ptr: i64, in_dtype: u16) -> i64 {
    if in_dtype == 0 {
        return f64_ptr;
    }
    let out = crate::tensor::precision_cast::convert_untaped(f64_ptr, 1);
    nsl_tensor_free(f64_ptr);
    out
}

/// Refuse the indices `found` of `what` if an f32 tensor cannot hold one of
/// them. They are positions on an axis of `n` elements.
fn refuse_inexact_indices(what: &str, found: &[f64], n: usize) {
    if n as i64 <= F32_EXACT {
        return;
    }
    if let Some(at) = found.iter().find(|&&at| at > F32_EXACT as f64) {
        fail(&format!(
            "{what}: the result holds the index {at}: an f32 tensor cannot hold indices above 2^24"
        ));
    }
}

// ---------------------------------------------------------------------------
// Thread-local RNG
// ---------------------------------------------------------------------------

// The training RNG. Spelled as the CONCRETE `ChaCha12Rng` rather than
// `rand::rngs::StdRng`, which in rand 0.9 *is* `ChaCha12Rng` — so the stream
// is unchanged bit-for-bit — because only the concrete type exposes
// `get_word_pos`/`set_word_pos`. Item 8 needs an O(1) snapshot/restore of
// this stream for checkpoint resume; replaying draws to catch up is
// O(elements dropped out so far), i.e. billions of draws at 50M scale.
thread_local! {
    static RNG: RefCell<ChaCha12Rng> = RefCell::new(ChaCha12Rng::seed_from_u64(0));
}

/// The seed of the last `manual_seed` (or `--seed`) call, for a consumer
/// that keys its own generator on it rather than drawing from `RNG` (the
/// TensorLoader's shuffle).
static LAST_SEED: AtomicU64 = AtomicU64::new(0);
static SEEDED: AtomicBool = AtomicBool::new(false);

#[unsafe(no_mangle)]
pub extern "C" fn nsl_manual_seed(seed: i64) {
    LAST_SEED.store(seed as u64, Ordering::SeqCst);
    SEEDED.store(true, Ordering::SeqCst);
    RNG.with(|r| {
        *r.borrow_mut() = ChaCha12Rng::seed_from_u64(seed as u64);
    });
}

/// The seed the program last set, if it set one.
pub(crate) fn last_seed() -> Option<u64> {
    SEEDED.load(Ordering::SeqCst).then(|| LAST_SEED.load(Ordering::SeqCst))
}

/// Generate a uniform random f64 in [0, 1) using the thread-local seeded RNG.
pub fn rng_f64() -> f64 {
    RNG.with(|r| r.borrow_mut().random::<f64>())
}

/// Generate a uniform random u64 using the thread-local seeded RNG — a
/// seed for a routine that keeps its own generator.
pub fn rng_u64() -> u64 {
    RNG.with(|r| r.borrow_mut().random::<u64>())
}

/// Capture this thread's RNG as (seed bytes, word position) — see
/// [`crate::rng_state::RngSnapshot`]. The seed alone is not the state: the
/// stream has advanced, and resuming from the seed would re-draw masks the
/// pre-crash run already used.
pub fn rng_snapshot() -> ([u8; 32], u128) {
    RNG.with(|r| {
        let rng = r.borrow();
        (rng.get_seed(), rng.get_word_pos())
    })
}

/// Restore this thread's RNG to a captured (seed, position).
pub fn rng_restore(seed: [u8; 32], pos: u128) {
    RNG.with(|r| {
        let mut rng = ChaCha12Rng::from_seed(seed);
        rng.set_word_pos(pos);
        *r.borrow_mut() = rng;
    });
}

// ---------------------------------------------------------------------------
// Many draws at once
// ---------------------------------------------------------------------------

/// Runs `f` on ranges that together cover `0..items`, on several threads when
/// it is worth it. `ns_per_item` is a rough cost of one item.
///
/// Each item takes `draws_per_item` draws of 64 bits (`random::<f64>()`) from
/// the thread-local stream, after those of the items before it. The generator
/// `f` is handed stands at the first draw of its range, so what `f` computes is
/// what one loop over the items would, however they are shared among the
/// threads. Afterwards the thread's stream stands where that loop would have
/// left it.
///
/// `f` must make exactly that many draws per item, and take them from the
/// generator it is handed: `rng_f64` is not available to it.
pub(crate) fn split_draws(
    items: usize,
    draws_per_item: usize,
    ns_per_item: usize,
    f: impl Fn(Range<usize>, &mut ChaCha12Rng) + Sync,
) {
    split_draws_into(par::threads_for(items, ns_per_item), items, draws_per_item, f);
}

/// `split_draws` with the number of threads given.
fn split_draws_into(
    threads: usize,
    items: usize,
    draws_per_item: usize,
    f: impl Fn(Range<usize>, &mut ChaCha12Rng) + Sync,
) {
    RNG.with(|r| {
        if threads <= 1 {
            return f(0..items, &mut r.borrow_mut());
        }
        // ChaCha is a counter-mode cipher: a copy of the generator can be put
        // at any word of the stream. A 64-bit draw is two 32-bit words.
        let start = r.borrow().clone();
        let first = start.get_word_pos();
        let words = |items: usize| 2 * (items * draws_per_item) as u128;
        par::split_into(threads, items, |range| {
            let mut rng = start.clone();
            rng.set_word_pos(first + words(range.start));
            f(range, &mut rng);
        });
        r.borrow_mut().set_word_pos(first + words(items));
    });
}

// ---------------------------------------------------------------------------
// topk
// ---------------------------------------------------------------------------

/// An element `topk` ranks. Keys sort as `topk` lists the elements: NaNs
/// first, then larger values, and of equal ones (`-0.0` and `0.0` are equal)
/// the one at the lower index.
trait Ranked: Copy + PartialOrd + Send + Sync {
    type Key: Copy + Ord;
    /// The longest lane whose indices a key holds.
    const LONGEST: u64;
    fn key(self, index: usize) -> Self::Key;
    fn index(key: Self::Key) -> usize;
    fn is_nan(self) -> bool;
    /// The next value down.
    fn below(self) -> Self;
}

macro_rules! ranked {
    ($float:ty, $bits:ty, $key:ty, $longest:expr) => {
        impl Ranked for $float {
            type Key = $key;
            const LONGEST: u64 = $longest;

            #[inline(always)]
            fn key(self, index: usize) -> $key {
                const SIGN: $bits = 1 << (<$bits>::BITS - 1);
                let value: $bits = if <$float>::is_nan(self) {
                    0
                } else {
                    // Adding 0.0 makes -0.0 the +0.0 it is equal to.
                    let bits = (self + 0.0).to_bits();
                    // Unsigned integers in the order of the values, reversed.
                    !(if bits & SIGN != 0 { !bits } else { bits | SIGN })
                };
                <$key>::from(value) << <$bits>::BITS | index as $key
            }

            #[inline(always)]
            fn index(key: $key) -> usize {
                key as $bits as usize
            }

            #[inline(always)]
            fn is_nan(self) -> bool {
                <$float>::is_nan(self)
            }

            #[inline(always)]
            fn below(self) -> Self {
                self.next_down()
            }
        }
    };
}
ranked!(f32, u32, u64, u32::MAX as u64);
ranked!(f64, u64, u128, u64::MAX);

/// Elements looked over at once for one that can still enter the best `k`.
const TOPK_BLOCK: usize = 32;
/// Elements of a long lane looked at to guess where its k-th value lies.
const TOPK_SAMPLE: usize = 1024;

/// Gather in `best` keys that hold those of the first `k` elements of `lane`
/// in `topk`'s order, among the elements above `floor` if there is one. An
/// element is passed over only when `best` cannot want it, so the first `k`
/// keys are the lane's once `best` has `k`.
#[inline(always)]
fn gather_keys<V: Ranked>(lane: &[V], k: usize, floor: Option<V>, best: &mut Vec<V::Key>) {
    // Keys gathered before they are cut back to the best `k`.
    let room = k.saturating_mul(2).max(256);
    // No key at or past the first of these can enter, so no element at or
    // below the second: `floor`, then the k-th of the last cut, which what is
    // still to come follows even when equal to it.
    let mut limit: Option<(V::Key, V)> = floor.map(|v| (v.key(0), v));
    for (block, chunk) in lane.chunks(TOPK_BLOCK).enumerate() {
        // What a key has to be under `limit`, asked without making the key.
        let above = |v: V| limit.is_none_or(|(_, floor)| (v > floor) | v.is_nan());
        let mut any = false;
        for &v in chunk {
            any |= above(v);
        }
        if !any {
            continue;
        }
        for (i, &v) in chunk.iter().enumerate() {
            if !above(v) {
                continue;
            }
            let key = v.key(block * TOPK_BLOCK + i);
            if limit.is_none_or(|(held, _)| key < held) {
                best.push(key);
            }
        }
        if best.len() >= room {
            best.select_nth_unstable(k - 1);
            best.truncate(k);
            let last = best[k - 1];
            limit = Some((last, lane[V::index(last)]));
        }
    }
}

/// A value that at least `k` elements of a long `lane` are very likely above,
/// and few more than that: from the `k`-th largest of a sample of it.
#[inline(always)]
fn guess_floor<V: Ranked>(lane: &[V], k: usize, sample: &mut Vec<V::Key>) -> Option<V> {
    let n = lane.len();
    if n < 8 * TOPK_SAMPLE {
        return None;
    }
    let step = n / TOPK_SAMPLE;
    sample.clear();
    sample.extend((0..TOPK_SAMPLE).map(|i| lane[i * step].key(i * step)));
    // The place in the sample, with room for its luck.
    let expected = k * TOPK_SAMPLE / n;
    let place = expected + 2 * expected.isqrt() + 4;
    sample.select_nth_unstable(place);
    let value = lane[V::index(sample[place])];
    (!value.is_nan()).then(|| value.below())
}

/// Leave in `best` the keys of the first `k` elements of `lane` in `topk`'s
/// order. `k` is at most `lane.len()`.
#[inline(always)]
fn best_keys<V: Ranked>(lane: &[V], k: usize, best: &mut Vec<V::Key>) {
    best.clear();
    if k == 0 {
        return;
    }
    if k > lane.len() / 8 {
        // Much of the lane is wanted: rank all of it.
        best.extend(lane.iter().enumerate().map(|(i, &v)| v.key(i)));
        // A lane already in order, either way, takes one pass.
        if best.is_sorted_by(|a, b| a >= b) {
            best.reverse();
        } else if !best.is_sorted() {
            if k < best.len() {
                best.select_nth_unstable(k - 1);
                best.truncate(k);
            }
            best.sort_unstable();
        }
        best.truncate(k);
        return;
    }
    let floor = guess_floor(lane, k, best);
    best.clear();
    gather_keys(lane, k, floor, best);
    if best.len() < k {
        // The guess was too high.
        best.clear();
        gather_keys(lane, k, None, best);
    }
    if best.len() > k {
        best.select_nth_unstable(k - 1);
        best.truncate(k);
    }
    best.sort_unstable();
}

/// Where `topk` writes: each in row-major order of the result, whose shape is
/// the input's with the ranked axis cut to `k`.
#[derive(Clone, Copy)]
struct TopkOut<E> {
    values: Shared<E>,
    indices: Shared<f64>,
    /// For the tape: which element of the input each value is.
    picked: Option<Shared<usize>>,
}

/// `topk` of the lanes `slices` of a row-major `outer x n x inner` box `x`,
/// ranking `read` of each element. `direct` is `x` itself when that needs no
/// reading.
struct TopkSlices<'a, E, V, F> {
    x: &'a [E],
    direct: Option<&'a [V]>,
    read: &'a F,
    walk: (usize, usize, usize),
    k: usize,
    slices: Range<usize>,
    out: TopkOut<E>,
}

impl<E: Copy, V: Ranked, F: Fn(E) -> V> Vectorised for TopkSlices<'_, E, V, F> {
    #[inline(always)]
    fn run(self) {
        let (_, n, inner) = self.walk;
        let k = self.k;
        let mut lane = Vec::new();
        let mut best = Vec::new();
        for slice in self.slices {
            let (o, c) = (slice / inner, slice % inner);
            let base = o * n * inner + c;
            let values: &[V] = match self.direct {
                Some(x) if inner == 1 => &x[base..][..n],
                _ => {
                    lane.clear();
                    lane.extend((0..n).map(|j| (self.read)(self.x[base + j * inner])));
                    &lane
                }
            };
            best_keys(values, k, &mut best);
            for (j, &key) in best.iter().enumerate() {
                let index = V::index(key);
                let at = (o * k + j) * inner + c;
                // SAFETY: the results hold `k` slots for each lane, and each
                // lane is in one range.
                unsafe {
                    *self.out.values.at(at) = self.x[base + index * inner];
                    *self.out.indices.at(at) = index as f64;
                    if let Some(picked) = self.out.picked {
                        *picked.at(at) = base + index * inner;
                    }
                }
            }
        }
    }
}

fn topk_lanes<E: Copy + Send + Sync, V: Ranked>(
    x: &[E],
    direct: Option<&[V]>,
    read: impl Fn(E) -> V + Sync,
    (outer, n, inner): (usize, usize, usize),
    k: usize,
    out: TopkOut<E>,
) {
    assert!(n as u64 <= V::LONGEST, "topk: a dim of {n} elements is too long");
    par::split(outer * inner, n, |slices| {
        vectorised(TopkSlices { x, direct, read: &read, walk: (outer, n, inner), k, slices, out });
    });
}

/// `topk` of the row-major host tensor `rows`, seen as `walk`, into the
/// buffers of `values` and `indices`.
fn topk_on_host(
    rows: i64,
    walk: (usize, usize, usize),
    k: usize,
    values: i64,
    indices: Shared<f64>,
    picked: Option<Shared<usize>>,
) {
    let tensor = NslTensor::from_ptr_ref(rows);
    let values = NslTensor::from_ptr_ref(values);
    let (len, dtype) = (tensor.len as usize, tensor.dtype);
    if dtype == 1 {
        // SAFETY: a row-major f32 tensor's data.
        let x = unsafe { std::slice::from_raw_parts(tensor.data_f32(), len) };
        let out = TopkOut { values: Shared(values.data_f32()), indices, picked };
        topk_lanes(x, Some(x), |v| v, walk, k, out);
    } else if halfprec::is_half(dtype) {
        // SAFETY: a row-major tensor's data, two bytes an element.
        let x = unsafe { std::slice::from_raw_parts(tensor.data as *const u16, len) };
        let out = TopkOut { values: Shared(values.data as *mut u16), indices, picked };
        // f32 holds every f16 and bf16 value.
        topk_lanes(x, None, |v| halfprec::value(v, dtype), walk, k, out);
    } else {
        // SAFETY: a row-major f64 tensor's data (`data_f64` refuses any other
        // dtype).
        let x = unsafe { std::slice::from_raw_parts(tensor.data_f64(), len) };
        let out = TopkOut { values: Shared(values.data_f64()), indices, picked };
        topk_lanes(x, Some(x), |v| v, walk, k, out);
    }
}

/// Returns a dict with keys "values" and "indices" (both tensors), the `k`
/// largest along `dim`, largest first. As in PyTorch a NaN counts as larger
/// than any number; equal values keep the order of their indices.
/// `dim` supports negative indexing. Output shape = input shape with `dim`
/// replaced by `k`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_topk(tensor_ptr: i64, k: i64, dim: i64) -> i64 {
    let operand_dtype = NslTensor::from_ptr_ref(tensor_ptr).dtype;
    // Token ids are ranked as f64, which holds each exactly: their values come
    // back f64. Their indices are f32, as for every operand but an f64 one.
    if int_ops::host_int(tensor_ptr) {
        let _untaped = autodiff::TapePause::new();
        let wide = int_ops::widened(tensor_ptr);
        let out = topk_of(wide, k, dim, operand_dtype);
        nsl_tensor_free(wide);
        return out;
    }
    topk_of(tensor_ptr, k, dim, operand_dtype)
}

/// [`nsl_tensor_topk`] of a float tensor, with the index dtype an operand of
/// `operand_dtype` gives.
fn topk_of(tensor_ptr: i64, k: i64, dim: i64, operand_dtype: u16) -> i64 {
    // Host-side implementation: stage GPU inputs on the CPU and upload both
    // result tensors before the dict is built. The dict wraps two tensors,
    // so this keeps the staging inline instead of re-entering through
    // redirect_gpu_input_to_host and unpacking the CPU dict.
    let in_device = NslTensor::from_ptr(tensor_ptr).device;
    let recording = autodiff::is_recording();
    // Pause the tape across the CPU redirect (see nsl_tensor_stack).
    let pause = (in_device != 0).then(autodiff::TapePause::new);
    let staged_ptr = if in_device != 0 {
        nsl_tensor_to_device(tensor_ptr, 0)
    } else {
        tensor_ptr
    };
    let tensor = NslTensor::from_ptr(staged_ptr);
    let shape = get_shape_vec(tensor);
    let ndim = shape.len();
    let in_dtype = tensor.dtype;

    // Resolve negative dim
    let d = if dim < 0 { (ndim as i64 + dim) as usize } else { dim as usize };
    assert!(d < ndim, "topk: dim {} out of range for ndim {}", dim, ndim);
    let dim_size = shape[d] as usize;
    let k = k as usize;
    assert!(k <= dim_size, "topk: k ({}) > dim size ({})", k, dim_size);

    // Build output shape
    let mut out_shape: Vec<i64> = shape.clone();
    out_shape[d] = k as i64;

    // values output matches input dtype; indices are built in f64 and take
    // the operand's dtype at the end (`index_output_in_operand_dtype`)
    let values_ptr = create_tensor_with_shape_rs_dtype(&out_shape, in_dtype);
    let indices_ptr = create_tensor_with_shape_rs(&out_shape);
    let idx_data = NslTensor::from_ptr(indices_ptr).data_f64();

    let (outer, _, inner) = around_axis(&shape, d);
    let cells = outer * inner * k;

    // For the tape: which element of the input each value is, both counted
    // row-major whatever the input's strides.
    let mut picked = vec![0usize; if recording { cells } else { 0 }];
    if cells > 0 {
        let picked = recording.then_some(Shared(picked.as_mut_ptr()));
        with_row_major([staged_ptr], |[rows]| {
            topk_on_host(rows, (outer, dim_size, inner), k, values_ptr, Shared(idx_data), picked)
        });
    }

    // The indices of an operand of any dtype but f64 are f32. Only an index
    // that does not fit is refused: the values of a longer tensor are right.
    if operand_dtype != DTYPE_F64 {
        // SAFETY: the index tensor's `cells` elements, filled just above.
        let found = unsafe { std::slice::from_raw_parts(idx_data, cells) };
        refuse_inexact_indices("topk", found, dim_size);
    }

    let indices_ptr = index_output_in_operand_dtype(indices_ptr, operand_dtype);

    // Hand the results back on the input's device and drop the CPU staging
    // copies — the dict must hold the device-resident tensors.
    let (values_ptr, indices_ptr) = if in_device != 0 {
        let values_dev = nsl_tensor_to_device(values_ptr, in_device as i64);
        let indices_dev = nsl_tensor_to_device(indices_ptr, in_device as i64);
        nsl_tensor_free(values_ptr);
        nsl_tensor_free(indices_ptr);
        nsl_tensor_free(staged_ptr);
        (values_dev, indices_dev)
    } else {
        (values_ptr, indices_ptr)
    };

    // The values are elements of the input, so their gradient goes back to
    // those; max pooling's backward does that for any shape.
    drop(pause);
    if recording {
        autodiff::maybe_record(autodiff::TapeOp::MaxPool2d {
            a: tensor_ptr,
            out: values_ptr,
            saved_argmax: picked,
            input_shape: autodiff::tape_shape(NslTensor::from_ptr(tensor_ptr)),
            // Over dim 0 or 1 the picks cross planes.
            by_plane: false,
        });
    }

    // Return dict with "values" and "indices"
    let dict = nsl_dict_new();
    let key_values = nsl_str_from_rust("values");
    let key_indices = nsl_str_from_rust("indices");
    nsl_dict_set_str(dict, key_values, values_ptr);
    nsl_dict_set_str(dict, key_indices, indices_ptr);
    dict
}

// ---------------------------------------------------------------------------
// multinomial
// ---------------------------------------------------------------------------

/// Rough cost of one `multinomial` sample: a draw and a binary search.
const MULTINOMIAL_NS: usize = 30;

/// Sample from a 1D or 2D probability tensor. Probabilities need not sum to 1,
/// but each must be finite and not negative: logits are refused, not clamped.
/// Returns a tensor of sampled indices (as f64).
/// For 1D input of shape [n], returns shape [num_samples].
/// For 2D input of shape [batch, n], returns shape [batch, num_samples].
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_multinomial(tensor_ptr: i64, num_samples: i64) -> i64 {
    if int_ops::host_int(tensor_ptr) {
        int_ops::refuse("multinomial", tensor_ptr);
    }
    let tensor = NslTensor::from_ptr(tensor_ptr);
    if tensor.device != 0 {
        return redirect_gpu_input_to_host(tensor_ptr, |cpu| {
            nsl_tensor_multinomial(cpu, num_samples)
        });
    }
    // The loops below index storage linearly; a strided view (the result of
    // `transpose` / `expand` / `slice`) has to be materialized first, or the
    // elements read are not the ones the shape names.
    if !tensor.is_contiguous() {
        let row_major = crate::tensor::nsl_tensor_contiguous(tensor_ptr);
        let out = nsl_tensor_multinomial(row_major, num_samples);
        crate::tensor::nsl_tensor_free(row_major);
        return out;
    }
    let shape = get_shape_vec(tensor);
    let in_dtype = tensor.dtype;
    let ndim = shape.len();

    let read_val = |idx: usize| -> f64 {
        if in_dtype == 1 { unsafe { *tensor.data_f32().add(idx) as f64 } }
        else if halfprec::is_half(in_dtype) { tensor.read_scalar_as_f64(idx) }
        else { unsafe { *tensor.data_f64().add(idx) } }
    };

    assert!(ndim == 1 || ndim == 2, "multinomial: input must be 1D or 2D");
    let num_samples = num_samples as usize;

    let (batch_size, num_categories) = if ndim == 1 {
        (1_usize, shape[0] as usize)
    } else {
        (shape[0] as usize, shape[1] as usize)
    };

    let out_shape: Vec<i64> = if ndim == 1 {
        vec![num_samples as i64]
    } else {
        vec![batch_size as i64, num_samples as i64]
    };
    // indices are built in f64 and take the input's dtype at the end
    let result_ptr = create_tensor_with_shape_rs(&out_shape);
    let result_tensor = NslTensor::from_ptr(result_ptr);
    let result_data = result_tensor.data_f64();

    for b in 0..batch_size {
        let row_offset = b * num_categories;

        let mut cdf = Vec::with_capacity(num_categories);
        let mut running = 0.0_f64;
        for i in 0..num_categories {
            let val = read_val(row_offset + i);
            // -0.0 is not below 0.0.
            if val < 0.0 || !val.is_finite() {
                fail(&format!(
                    "multinomial: weights must be finite and not negative, got {val} at index \
                     {i} of row {b} (pass probabilities, such as softmax(logits, -1), not logits)"
                ));
            }
            running += val;
            cdf.push(running);
        }
        let total = running;
        if total <= 0.0 || !total.is_finite() {
            fail(&format!(
                "multinomial: sum of probabilities must be > 0 and finite, got {total}"
            ));
        }

        let out_row_offset = b * num_samples;
        let out = Shared(result_data);
        split_draws(num_samples, 1, MULTINOMIAL_NS, |samples, rng| {
            for s in samples {
                let u: f64 = rng.random::<f64>() * total;
                // Binary search for first CDF entry >= u
                let mut lo = 0_usize;
                let mut hi = num_categories;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if cdf[mid] < u {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                // Clamp to valid range
                let idx = lo.min(num_categories - 1);
                // SAFETY: the result holds `num_samples` slots for row `b`,
                // and each sample is in one range.
                unsafe {
                    *out.at(out_row_offset + s) = idx as f64;
                }
            }
        });
    }

    if in_dtype != DTYPE_F64 {
        // SAFETY: the result's elements, every one drawn above.
        let drawn = unsafe { std::slice::from_raw_parts(result_data, batch_size * num_samples) };
        refuse_inexact_indices("multinomial", drawn, num_categories);
    }

    index_output_in_operand_dtype(result_ptr, in_dtype)
}

// ---------------------------------------------------------------------------
// argmax
// ---------------------------------------------------------------------------

/// Returns the index of the maximum value along dimension `dim`: the first of
/// equal ones, NaNs passed over, and 0 when nothing is above -inf.
/// Output shape = input shape with dim d removed.
/// For 1D input, returns shape [1].
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_argmax(tensor_ptr: i64, dim: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    if tensor.device != 0 {
        return redirect_gpu_input_to_host(tensor_ptr, |cpu| nsl_tensor_argmax(cpu, dim));
    }
    let shape = get_shape_vec(tensor);
    let ndim = shape.len();
    let in_dtype = tensor.dtype;

    let d = if dim < 0 { (ndim as i64 + dim) as usize } else { dim as usize };
    assert!(d < ndim, "argmax: dim {} out of range for ndim {}", dim, ndim);
    // As `x.argmax()` does.
    if in_dtype != DTYPE_F64 {
        require_f32_indices("argmax", shape[d] as usize);
    }

    // Output shape: input shape with dim d removed (built in f64; the result
    // takes the input's dtype)
    let out_shape: Vec<i64> = if ndim == 1 {
        vec![1]
    } else {
        shape.iter().enumerate()
            .filter(|&(i, _)| i != d)
            .map(|(_, &s)| s)
            .collect()
    };

    let result_ptr = create_tensor_with_shape_rs(&out_shape);
    let result_data = NslTensor::from_ptr(result_ptr).data_f64();
    let found = argmax_positions(tensor_ptr, around_axis(&shape, d));
    for (i, at) in found.into_iter().enumerate() {
        // SAFETY: the result has a slot for each lane.
        unsafe { *result_data.add(i) = at as f64 };
    }

    index_output_in_operand_dtype(result_ptr, in_dtype)
}

// ---------------------------------------------------------------------------
// cumsum
// ---------------------------------------------------------------------------

/// Cumulative sum along dimension `dim`. Output same shape as input.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_cumsum(tensor_ptr: i64, dim: i64) -> i64 {
    if int_ops::host_int(tensor_ptr) {
        return int_ops::cumsum(tensor_ptr, dim);
    }
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);
    let out = if tensor.device != 0 {
        redirect_gpu_input_to_host(tensor_ptr, |cpu| cumsum_on_host(cpu, dim))
    } else {
        cumsum_on_host(tensor_ptr, dim)
    };
    if autodiff::is_recording() {
        let axis = if dim < 0 { dim + tensor.ndim } else { dim };
        autodiff::maybe_record(autodiff::TapeOp::Cumsum { a: tensor_ptr, out, dim: axis });
    }
    out
}

/// Lanes that take their running sums together, their additions overlapping.
const RUNNING: usize = 8;
/// Lanes side by side that are walked together.
const RUNNING_BLOCK: usize = 512;

/// The running sums of one lane, `stride` apart from `base`. Also what a lane
/// with a NaN is given: which of two NaNs an addition keeps depends on the
/// order the compiler gave its operands, and this is one piece of code for
/// every split of the lanes among blocks and threads.
#[inline(never)]
fn running_lane<E: Copy, O>(
    x: &[E],
    out: Shared<O>,
    (base, stride, n): (usize, usize, usize),
    read: &impl Fn(E) -> f64,
    write: &impl Fn(f64) -> O,
) {
    let mut running = 0.0_f64;
    for i in 0..n {
        let at = base + i * stride;
        running += read(x[at]);
        // SAFETY: the caller's lane is inside `out`, and nobody else's.
        unsafe { *out.at(at) = write(running) };
    }
}

/// The running sums of the lanes `lanes` of a row-major `outer x n x inner`
/// box, walked in memory order.
struct RunningSums<'a, E, O, R, W> {
    x: &'a [E],
    out: Shared<O>,
    walk: (usize, usize, usize),
    lanes: Range<usize>,
    read: &'a R,
    write: &'a W,
}

impl<E: Copy, O: Copy, R: Fn(E) -> f64, W: Fn(f64) -> O> Vectorised for RunningSums<'_, E, O, R, W> {
    #[inline(always)]
    fn run(self) {
        let (x, out, read, write) = (self.x, self.out, self.read, self.write);
        let (_, n, inner) = self.walk;
        let mut first = self.lanes.start;
        if inner == 1 {
            while first + RUNNING <= self.lanes.end {
                let rows: [&[E]; RUNNING] = std::array::from_fn(|j| &x[(first + j) * n..][..n]);
                // SAFETY: the lanes are in `out`, apart, and in no other range.
                let sums: [&mut [O]; RUNNING] = std::array::from_fn(|j| unsafe {
                    std::slice::from_raw_parts_mut(out.at((first + j) * n), n)
                });
                let mut running = [0.0_f64; RUNNING];
                for i in 0..n {
                    for j in 0..RUNNING {
                        running[j] += read(rows[j][i]);
                        sums[j][i] = write(running[j]);
                    }
                }
                for (j, total) in running.iter().enumerate() {
                    if total.is_nan() {
                        running_lane(x, out, ((first + j) * n, 1, n), read, write);
                    }
                }
                first += RUNNING;
            }
            for lane in first..self.lanes.end {
                running_lane(x, out, (lane * n, 1, n), read, write);
            }
            return;
        }
        // Set up once: a block of few lanes must not pay for the room of many.
        let mut totals = [0.0_f64; RUNNING_BLOCK];
        while first < self.lanes.end {
            let (o, c) = (first / inner, first % inner);
            let width = RUNNING_BLOCK.min(inner - c).min(self.lanes.end - first);
            let base = o * n * inner + c;
            let running = &mut totals[..width];
            running.fill(0.0);
            for i in 0..n {
                let row = &x[base + i * inner..][..width];
                // SAFETY: as above, for this stretch of the row.
                let sums = unsafe { std::slice::from_raw_parts_mut(out.at(base + i * inner), width) };
                for ((total, &v), sum) in running.iter_mut().zip(row).zip(sums) {
                    *total += read(v);
                    *sum = write(*total);
                }
            }
            for (j, total) in running.iter().enumerate() {
                if total.is_nan() {
                    running_lane(x, out, (base + j, inner, n), read, write);
                }
            }
            first += width;
        }
    }
}

fn running_sums<E: Copy + Sync, O: Copy + Send>(
    x: &[E],
    out: *mut O,
    (outer, n, inner): (usize, usize, usize),
    read: impl Fn(E) -> f64 + Sync,
    write: impl Fn(f64) -> O + Sync,
) {
    let out = Shared(out);
    par::split(outer * inner, n, |lanes| {
        vectorised(RunningSums { x, out, walk: (outer, n, inner), lanes, read: &read, write: &write });
    });
}

fn cumsum_on_host(tensor_ptr: i64, dim: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let shape = get_shape_vec(tensor);
    let ndim = shape.len();
    let in_dtype = tensor.dtype;

    let d = if dim < 0 { (ndim as i64 + dim) as usize } else { dim as usize };
    assert!(d < ndim, "cumsum: dim {} out of range for ndim {}", dim, ndim);

    let result_ptr = create_tensor_with_shape_rs_dtype(&shape, in_dtype);
    if tensor.len == 0 {
        return result_ptr;
    }
    let walk = around_axis(&shape, d);
    with_row_major([tensor_ptr], |[rows]| {
        let tensor = NslTensor::from_ptr_ref(rows);
        let result = NslTensor::from_ptr_ref(result_ptr);
        let len = tensor.len as usize;
        // The running sum is f64; each output is rounded once from it.
        if in_dtype == 1 {
            // SAFETY: a row-major f32 tensor's data.
            let x = unsafe { std::slice::from_raw_parts(tensor.data_f32(), len) };
            running_sums(x, result.data_f32(), walk, f64::from, |sum| sum as f32);
        } else if halfprec::is_half(in_dtype) {
            // SAFETY: a row-major tensor's data, two bytes an element.
            let x = unsafe { std::slice::from_raw_parts(tensor.data as *const u16, len) };
            let read = |v| f64::from(halfprec::value(v, in_dtype));
            let out = result.data as *mut u16;
            if in_dtype == DTYPE_FP16 {
                running_sums(x, out, walk, read, |sum| f32_to_f16_bits(sum as f32));
            } else {
                running_sums(x, out, walk, read, |sum| f32_to_bf16_bits(sum as f32));
            }
        } else {
            // SAFETY: a row-major f64 tensor's data (`data_f64` refuses any
            // other dtype).
            let x = unsafe { std::slice::from_raw_parts(tensor.data_f64(), len) };
            running_sums(x, result.data_f64(), walk, |v| v, |sum| sum);
        }
    });
    result_ptr
}

// ---------------------------------------------------------------------------
// lt_scalar
// ---------------------------------------------------------------------------

/// Element-wise `< scalar` comparison. Returns 1.0 where true, 0.0 otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_lt_scalar(tensor_ptr: i64, scalar: f64) -> i64 {
    if crate::tensor::int_ops::host_int(tensor_ptr) {
        crate::tensor::int_ops::refuse("lt_scalar", tensor_ptr);
    }
    let tensor = NslTensor::from_ptr(tensor_ptr);
    if tensor.device != 0 {
        // The CPU f32 arm below compares in f32 against the ROUNDED
        // threshold (`scalar as f32`). When the staging download promoted the
        // data f32→f64 (before C5 step 2a it did) the f64 arm compared against
        // the UNROUNDED threshold, and at an f32-representability boundary the
        // masks differed (measured: `lt_scalar(x, 0.9)` on x == 0.9f32 flipped
        // per device, review M1 on 1070c53b). The download now keeps f32;
        // pre-rounding the threshold keeps the two arms identical regardless.
        let s = if tensor.dtype == 1 {
            (scalar as f32) as f64
        } else {
            scalar
        };
        return redirect_gpu_input_to_host(tensor_ptr, |cpu| nsl_tensor_lt_scalar(cpu, s));
    }
    // The loops below index storage linearly; a strided view (the result of
    // `transpose` / `expand` / `slice`) has to be materialized first, or the
    // elements read are not the ones the shape names.
    if !tensor.is_contiguous() {
        let row_major = crate::tensor::nsl_tensor_contiguous(tensor_ptr);
        let out = nsl_tensor_lt_scalar(row_major, scalar);
        crate::tensor::nsl_tensor_free(row_major);
        return out;
    }
    let shape = get_shape_vec(tensor);
    let in_dtype = tensor.dtype;
    let len = tensor.len as usize;

    // Output is a boolean mask — same dtype as input
    let result_ptr = create_tensor_with_shape_rs_dtype(&shape, in_dtype);
    let result_tensor = NslTensor::from_ptr(result_ptr);

    if halfprec::is_half(in_dtype) {
        // PyTorch compares with the number as the dtype holds it.
        let s = halfprec::round_scalar(scalar, in_dtype);
        for i in 0..len {
            let below = tensor.read_scalar_as_f64(i) < s;
            result_tensor.write_scalar_from_f64(i, if below { 1.0 } else { 0.0 });
        }
    } else if in_dtype == 1 {
        let data = tensor.data_f32();
        let result_data = result_tensor.data_f32();
        let s_f32 = scalar as f32;
        for i in 0..len {
            unsafe {
                let v = *data.add(i);
                *result_data.add(i) = if v < s_f32 { 1.0_f32 } else { 0.0_f32 };
            }
        }
    } else {
        let data = tensor.data_f64();
        let result_data = result_tensor.data_f64();
        for i in 0..len {
            unsafe {
                let v = *data.add(i);
                *result_data.add(i) = if v < scalar { 1.0 } else { 0.0 };
            }
        }
    }

    result_ptr
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::create_tensor_with_shape_rs;
    use crate::dict::nsl_dict_get_str;
    use nsl_abi::wire::dtype::DTYPE_I32;

    /// Helper: create a 1D tensor from a slice of f64.
    fn make_1d_tensor(values: &[f64]) -> i64 {
        let shape = [values.len() as i64];
        let ptr = create_tensor_with_shape_rs(&shape);
        let t = NslTensor::from_ptr(ptr);
        let data = t.data_f64();
        for (i, &v) in values.iter().enumerate() {
            unsafe { *data.add(i) = v; }
        }
        ptr
    }

    /// Helper: read 1D tensor data as Vec<f64>.
    fn read_1d(ptr: i64) -> Vec<f64> {
        let t = NslTensor::from_ptr(ptr);
        let data = t.data_f64();
        let len = t.len as usize;
        (0..len).map(|i| unsafe { *data.add(i) }).collect()
    }

    /// Index outputs take their operand's dtype (C5): f32 logits give f32
    /// indices -- which the GPU path can upload as a byte copy -- and f64
    /// logits keep f64. They used to be f64 whatever the input.
    #[test]
    fn test_index_outputs_take_the_operand_dtype() {
        let f32_logits = crate::tensor::precision_cast::convert_untaped(
            make_1d_tensor(&[0.5, 2.5, -1.0, 2.0]),
            1,
        );
        let f64_logits = make_1d_tensor(&[0.5, 2.5, -1.0, 2.0]);
        let tag = |p: i64| NslTensor::from_ptr(p).dtype;
        let key_i = nsl_str_from_rust("indices");

        let am32 = nsl_tensor_argmax(f32_logits, 0);
        assert_eq!(tag(am32), 1);
        assert_eq!(unsafe { *NslTensor::from_ptr(am32).data_f32() }, 1.0);
        assert_eq!(tag(nsl_tensor_argmax(f64_logits, 0)), 0);

        let tk32 = nsl_dict_get_str(nsl_tensor_topk(f32_logits, 2, 0), key_i);
        assert_eq!(tag(tk32), 1);
        let t = NslTensor::from_ptr(tk32);
        let got: Vec<f32> = (0..2).map(|i| unsafe { *t.data_f32().add(i) }).collect();
        assert_eq!(got, vec![1.0, 3.0]);
        assert_eq!(tag(nsl_dict_get_str(nsl_tensor_topk(f64_logits, 2, 0), key_i)), 0);

        let probs32 = crate::tensor::precision_cast::convert_untaped(
            make_1d_tensor(&[0.0, 1.0, 0.0]),
            1,
        );
        let mn32 = nsl_tensor_multinomial(probs32, 3);
        assert_eq!(tag(mn32), 1);
        let m = NslTensor::from_ptr(mn32);
        assert!((0..3).all(|i| unsafe { *m.data_f32().add(i) } == 1.0));
        assert_eq!(tag(nsl_tensor_multinomial(make_1d_tensor(&[0.0, 1.0]), 1)), 0);
    }

    /// The state after `words` 32-bit draws, got by drawing them: the
    /// reference does not seek.
    fn after_words(seed: u64, words: usize) -> ChaCha12Rng {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        for _ in 0..words {
            let _ = rng.random::<u32>();
        }
        rng
    }

    fn set_stream_state(state: &ChaCha12Rng) {
        RNG.with(|r| *r.borrow_mut() = state.clone());
    }

    /// Every split of the draws among threads gives the values of one loop,
    /// and leaves the stream where that loop would: from an even or an odd
    /// word (a restored checkpoint may name either), across the generator's
    /// 64-word buffer, for one draw per item or two.
    #[test]
    fn split_draws_is_one_loop_over_the_items() {
        for before in [0, 1, 2, 15, 16, 17, 62, 63, 64, 65, 1001] {
            for draws in [1, 2] {
                for items in [0, 1, 2, 3, 31, 32, 33, 97, 1000] {
                    let mut reference = after_words(11, before);
                    let want: Vec<u64> = (0..items * draws).map(|_| reference.random::<u64>()).collect();
                    let then = [reference.random::<u64>(), reference.random::<u64>()];
                    for threads in [0, 1, 2, 3, 4, 7, 16] {
                        set_stream_state(&after_words(11, before));
                        let mut got = vec![0u64; items * draws];
                        let out = Shared(got.as_mut_ptr());
                        split_draws_into(threads, items, draws, |range, rng| {
                            for i in range.start * draws..range.end * draws {
                                // SAFETY: the ranges are disjoint and in `got`.
                                unsafe { *out.at(i) = rng.random::<u64>() };
                            }
                        });
                        let what = format!("{before} words, {draws} draws, {items} items, {threads} threads");
                        assert!(got == want, "{what}");
                        assert_eq!(rng_snapshot().1, (before + 2 * items * draws) as u128, "{what}");
                        assert_eq!([rng_u64(), rng_u64()], then, "{what}");
                    }
                }
            }
        }
    }

    /// Enough samples for several threads: the indices and the stream after
    /// them are those of one sample after another.
    #[test]
    fn multinomial_is_one_sample_after_another() {
        let weights = [0.5, 0.0, 2.0, 1.0, 0.25];
        let probs = make_1d_tensor(&weights);
        let cdf: Vec<f64> = weights
            .iter()
            .scan(0.0, |sum, w| {
                *sum += w;
                Some(*sum)
            })
            .collect();
        let samples = 100_003;
        let mut reference = after_words(3, 5);
        let want: Vec<f64> = (0..samples)
            .map(|_| {
                let u = reference.random::<f64>() * cdf[cdf.len() - 1];
                cdf.iter().position(|&c| c >= u).unwrap() as f64
            })
            .collect();
        set_stream_state(&after_words(3, 5));
        let got = nsl_tensor_multinomial(probs, samples as i64);
        assert!(read_1d(got) == want);
        assert_eq!(rng_u64(), reference.random::<u64>());
        nsl_tensor_free(got);
        nsl_tensor_free(probs);
    }

    #[test]
    fn test_topk_basic() {
        let t = make_1d_tensor(&[3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]);
        let dict = nsl_tensor_topk(t, 3, 0);

        let key_v = nsl_str_from_rust("values");
        let key_i = nsl_str_from_rust("indices");
        let values_ptr = nsl_dict_get_str(dict, key_v);
        let indices_ptr = nsl_dict_get_str(dict, key_i);

        let values = read_1d(values_ptr);
        let indices = read_1d(indices_ptr);

        assert_eq!(values, vec![9.0, 6.0, 5.0]);
        assert_eq!(indices, vec![5.0, 7.0, 4.0]);
    }

    #[test]
    fn test_multinomial_deterministic() {
        let probs = make_1d_tensor(&[0.1, 0.2, 0.3, 0.4]);

        nsl_manual_seed(42);
        let r1 = read_1d(nsl_tensor_multinomial(probs, 5));

        nsl_manual_seed(42);
        let r2 = read_1d(nsl_tensor_multinomial(probs, 5));

        assert_eq!(r1, r2);
    }

    #[test]
    fn test_multinomial_unnormalized() {
        // Probabilities that don't sum to 1 — should not panic
        let probs = make_1d_tensor(&[10.0, 20.0, 30.0]);
        nsl_manual_seed(123);
        let result = read_1d(nsl_tensor_multinomial(probs, 4));
        assert_eq!(result.len(), 4);
        for &idx in &result {
            assert!((0.0..3.0).contains(&idx));
        }
    }

    /// The elements `topk` and `cumsum` tests run on: `pattern` picks what
    /// is common in them.
    fn pattern(i: usize, pattern: usize) -> f64 {
        let spread = ((i * 7919 + 13) % 50_257) as f64;
        match pattern {
            0 => spread * 0.01 - 250.0,
            // Ties, both zeros among them.
            1 => [0.0, -0.0, 1.0, -1.0][(i * i / 3 + i) % 4],
            // Ascending, descending, all equal.
            2 => i as f64,
            3 => -(i as f64),
            4 => -0.0,
            // Mostly NaN, only NaN, a rare one, infinities.
            5 if i % 3 != 0 => f64::NAN,
            5 => spread,
            6 => f64::NAN,
            7 if i % 4999 == 7 => f64::NAN,
            7 => spread * 1.0e-3,
            _ => [f64::INFINITY, f64::NEG_INFINITY, 1.0e30, -1.0e30, 1.0e-3, 3.0][(i * 31 + i / 7) % 6],
        }
    }

    const PATTERNS: usize = 9;

    fn patterned(shape: &[i64], dtype: u16, kind: usize) -> i64 {
        let p = create_tensor_with_shape_rs_dtype(shape, dtype);
        let t = NslTensor::from_ptr_ref(p);
        for i in 0..t.len as usize {
            t.write_scalar_from_f64(i, pattern(i, kind));
        }
        p
    }

    /// The elements in row-major order of the shape, through the strides.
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

    /// Where the first `k` elements of `lane` are in `topk`'s order, by a
    /// stable sort: NaNs first, then by value.
    fn ranked_by_sorting(lane: &[f64], k: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..lane.len()).collect();
        order.sort_by(|&a, &b| {
            let (a, b) = (lane[a], lane[b]);
            b.is_nan()
                .cmp(&a.is_nan())
                .then_with(|| b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal))
        });
        order.truncate(k);
        order
    }

    fn check_topk(p: i64, d: usize, k: usize, what: &str) {
        let t = NslTensor::from_ptr_ref(p);
        let (shape, dtype) = (get_shape_vec(t), t.dtype);
        let x = logical(p);
        let (outer, n, inner) = around_axis(&shape, d);
        let dict = nsl_tensor_topk(p, k as i64, d as i64 - shape.len() as i64);
        let values = nsl_dict_get_str(dict, nsl_str_from_rust("values"));
        let indices = nsl_dict_get_str(dict, nsl_str_from_rust("indices"));
        let mut out_shape = shape.clone();
        out_shape[d] = k as i64;
        assert_eq!(get_shape_vec(NslTensor::from_ptr_ref(values)), out_shape, "{what}");
        assert_eq!(get_shape_vec(NslTensor::from_ptr_ref(indices)), out_shape, "{what}");
        assert_eq!(NslTensor::from_ptr_ref(values).dtype, dtype, "{what}");
        let (values, indices) = (logical(values), logical(indices));
        for o in 0..outer {
            for c in 0..inner {
                let lane: Vec<f64> = (0..n).map(|j| x[(o * n + j) * inner + c]).collect();
                for (j, at) in ranked_by_sorting(&lane, k).into_iter().enumerate() {
                    let cell = (o * k + j) * inner + c;
                    assert_eq!(indices[cell], at as f64, "{what}: index {j} of lane ({o}, {c})");
                    assert!(
                        values[cell].to_bits() == lane[at].to_bits(),
                        "{what}: value {j} of lane ({o}, {c}): {} for {}",
                        values[cell],
                        lane[at]
                    );
                }
            }
        }
    }

    /// Short lanes and lanes long enough to be cut while they are read, and
    /// long enough for a guess at the k-th value; along every axis, strided or
    /// not.
    #[test]
    fn topk_is_the_first_k_of_a_stable_sort() {
        let shapes: &[&[i64]] = &[&[1], &[7], &[65], &[3, 5], &[2, 3, 4], &[700], &[9000], &[3, 9000], &[9000, 2]];
        for shape in shapes {
            for kind in 0..PATTERNS {
                for dtype in [0, 1] {
                    let p = patterned(shape, dtype, kind);
                    for d in 0..shape.len() {
                        let n = shape[d] as usize;
                        let mut ks = vec![0, 1.min(n), 3.min(n), n / 16, n / 2, n];
                        ks.dedup();
                        for &k in &ks {
                            check_topk(p, d, k, &format!("{shape:?} along {d}, k {k}, pattern {kind}, dtype {dtype}"));
                        }
                    }
                    if shape.len() == 2 {
                        let t = crate::tensor::nsl_tensor_transpose(p, 0, 1);
                        check_topk(t, 0, 2, &format!("transposed {shape:?}, pattern {kind}, dtype {dtype}"));
                        check_topk(t, 1, 2, &format!("transposed {shape:?}, pattern {kind}, dtype {dtype}"));
                        nsl_tensor_free(t);
                    }
                    nsl_tensor_free(p);
                }
            }
        }
    }

    /// A lane whose sample suggests a floor that too few elements are above.
    #[test]
    fn topk_looks_again_when_its_guess_was_too_high() {
        let n = 1 << 16;
        let step = n / TOPK_SAMPLE;
        let p = create_tensor_with_shape_rs_dtype(&[n as i64], 1);
        let t = NslTensor::from_ptr_ref(p);
        // Every large value is one the sample sees, and there are fewer of
        // them than asked for.
        for i in 0..n {
            let large = i % step == 0 && i / step < 40;
            t.write_scalar_from_f64(i, if large { 100.0 + (i / step) as f64 } else { (i % 17) as f64 });
        }
        for k in [1, 39, 40, 41, 100, 2000] {
            check_topk(p, 0, k, &format!("sampled, k {k}"));
        }
        nsl_tensor_free(p);
    }

    #[test]
    fn topk_of_half_precision_ranks_nans_first() {
        for dtype in [DTYPE_FP16, crate::tensor::DTYPE_BF16] {
            for kind in [0, 1, 5, 7] {
                let p = patterned(&[3, 9000], dtype, kind);
                for k in [1, 5, 300] {
                    check_topk(p, 1, k, &format!("half {dtype}, pattern {kind}, k {k}"));
                }
                nsl_tensor_free(p);
            }
        }
    }

    /// Every lane summed one element after another in f64, and rounded once.
    fn check_cumsum(p: i64, d: usize, what: &str) {
        let t = NslTensor::from_ptr_ref(p);
        let (shape, dtype) = (get_shape_vec(t), t.dtype);
        let x = logical(p);
        let (outer, n, inner) = around_axis(&shape, d);
        let out = nsl_tensor_cumsum(p, d as i64);
        assert_eq!(get_shape_vec(NslTensor::from_ptr_ref(out)), shape, "{what}");
        assert_eq!(NslTensor::from_ptr_ref(out).dtype, dtype, "{what}");
        let got = logical(out);
        let rounded = create_tensor_with_shape_rs_dtype(&[1], dtype);
        for o in 0..outer {
            for c in 0..inner {
                let mut running = 0.0_f64;
                for j in 0..n {
                    let at = (o * n + j) * inner + c;
                    running += x[at];
                    NslTensor::from_ptr_ref(rounded).write_scalar_from_f64(0, running);
                    let want = NslTensor::from_ptr_ref(rounded).read_scalar_as_f64(0);
                    assert!(
                        got[at].to_bits() == want.to_bits() || (got[at].is_nan() && want.is_nan()),
                        "{what}: element {j} of lane ({o}, {c}): {} for {want}",
                        got[at]
                    );
                }
            }
        }
        nsl_tensor_free(rounded);
        nsl_tensor_free(out);
    }

    #[test]
    fn cumsum_is_one_addition_after_another_along_every_axis() {
        let shapes: &[&[i64]] = &[&[1], &[9], &[3, 5], &[9, 8], &[2, 17, 3], &[3, 100_000], &[100_000, 3], &[300, 1100]];
        for shape in shapes {
            for kind in [0, 1, 2, 4, 7, 8] {
                for dtype in [0, 1, DTYPE_FP16, crate::tensor::DTYPE_BF16] {
                    let p = patterned(shape, dtype, kind);
                    for d in 0..shape.len() {
                        check_cumsum(p, d, &format!("{shape:?} along {d}, pattern {kind}, dtype {dtype}"));
                    }
                    if shape.len() == 2 {
                        let t = crate::tensor::nsl_tensor_transpose(p, 0, 1);
                        check_cumsum(t, 0, &format!("transposed {shape:?}, pattern {kind}, dtype {dtype}"));
                        nsl_tensor_free(t);
                    }
                    nsl_tensor_free(p);
                }
            }
        }
    }

    /// The function `argmax` picks only what is above -inf, passes NaNs over
    /// and answers 0 otherwise, whatever the operand holds.
    #[test]
    fn argmax_picks_only_what_is_above_minus_infinity() {
        let nan = f64::NAN;
        let low = f64::NEG_INFINITY;
        let rows = [[1.0, nan, 3.0, 3.0], [low; 4], [nan; 4], [low, nan, -7.0, -0.0]];
        let ints = [[1.0, 2.0, 3.0, 3.0], [0.0; 4], [-4.0, -2.0, -2.0, -9.0], [-8.0, -7.0, -1.0, 0.0]];
        let floats = [0, 1, DTYPE_FP16, crate::tensor::DTYPE_BF16].map(|d| (d, rows, [2.0, 0.0, 0.0, 3.0]));
        for (dtype, rows, want) in floats.into_iter().chain([(DTYPE_I32, ints, [2.0, 0.0, 1.0, 3.0])]) {
            let p = create_tensor_with_shape_rs_dtype(&[4, 4], dtype);
            for (i, &v) in rows.iter().flatten().enumerate() {
                NslTensor::from_ptr_ref(p).write_scalar_from_f64(i, v);
            }
            let out = nsl_tensor_argmax(p, -1);
            assert_eq!(logical(out), want, "dtype {dtype}");
            nsl_tensor_free(out);
            nsl_tensor_free(p);
        }
    }

    #[test]
    fn test_argmax() {
        let t = make_1d_tensor(&[1.0, 5.0, 3.0, 2.0]);
        let result = nsl_tensor_argmax(t, 0);
        let data = read_1d(result);
        assert_eq!(data, vec![1.0]);
    }

    #[test]
    fn test_cumsum() {
        let t = make_1d_tensor(&[1.0, 2.0, 3.0, 4.0]);
        let result = nsl_tensor_cumsum(t, 0);
        let data = read_1d(result);
        assert_eq!(data, vec![1.0, 3.0, 6.0, 10.0]);
    }

    #[test]
    fn test_lt_scalar() {
        let t = make_1d_tensor(&[0.1, 0.5, 0.9, 0.3]);
        let result = nsl_tensor_lt_scalar(t, 0.5);
        let data = read_1d(result);
        assert_eq!(data, vec![1.0, 0.0, 0.0, 1.0]);
    }
}
