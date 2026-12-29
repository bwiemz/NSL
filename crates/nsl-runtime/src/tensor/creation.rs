//! Tensor creation functions: zeros, ones, full, rand, randn, arange, scalar creation.

use std::ffi::c_void;

use rand::RngExt;

use crate::list::NslList;
use crate::memory::{checked_alloc, checked_alloc_zeroed};
use crate::par::Shared;
use crate::sampling::split_draws;

use super::NslTensor;

/// `ptr`, which a running `to_onnx` may write into the file as a constant.
/// The random creation functions do not use it: their values must not be
/// frozen.
pub(crate) fn constant(ptr: i64) -> i64 {
    #[cfg(feature = "interop")]
    crate::trace::record_constant(ptr);
    ptr
}

/// Helper: create a tensor from a shape list, filling data with a given value (f32, dtype=1).
pub(crate) fn tensor_from_shape_list(shape_list: i64, fill: f64) -> i64 {
    let list = NslList::from_ptr(shape_list);
    let ndim = list.len;

    let shape = checked_alloc((ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
    for i in 0..ndim as usize {
        unsafe { *shape.add(i) = *list.data.add(i) };
    }

    let len = NslTensor::total_elements(shape, ndim);
    let fill_f32 = fill as f32;
    let data_size = (len as usize) * std::mem::size_of::<f32>();
    let data = if fill == 0.0 {
        checked_alloc_zeroed(data_size) as *mut f32
    } else {
        let data = checked_alloc(data_size) as *mut f32;
        for i in 0..len as usize {
            unsafe { *data.add(i) = fill_f32 };
        }
        data
    };

    let strides = NslTensor::compute_strides(shape, ndim);

    let tensor = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        ndim,
        len,
        0,
        1,
        1,
        0,
    ));
    NslTensor::publish(tensor)
}

/// Helper: create a tensor from a shape list, zero-filled, in f16 storage
/// (dtype=2, 2 bytes/element).
///
/// Used by the CSHA Tier C fused backward kernel's gradient-output
/// allocations (dq/dk/dv/dwq/dwk/dwv), which the PTX writes via
/// `st.global.u16`.  The matching f32 (`nsl_tensor_zeros*`) helper
/// over-allocates for these by 2×, and the kernel's half-width stores
/// leave the upper bytes uninitialised — a subsequent f32 read then
/// interprets the raw f16 bits as f32 and produces garbage.  This
/// helper gives the backward a correctly-sized f16 buffer.
///
/// `fill == 0.0` uses zero-init; any other fill value panics (no
/// non-zero caller exists today, and implementing a correct f16
/// conversion would pull in half-crate wiring we don't need).
pub(crate) fn tensor_from_shape_list_f16(shape_list: i64, fill: f64) -> i64 {
    assert_eq!(
        fill, 0.0,
        "tensor_from_shape_list_f16: only fill=0.0 is supported today"
    );

    let list = NslList::from_ptr(shape_list);
    let ndim = list.len;

    let shape = checked_alloc((ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
    for i in 0..ndim as usize {
        unsafe { *shape.add(i) = *list.data.add(i) };
    }

    let len = NslTensor::total_elements(shape, ndim);
    // f16 = 2 bytes/element.
    let data_size = (len as usize) * 2;
    let data = checked_alloc_zeroed(data_size) as *mut u16;

    let strides = NslTensor::compute_strides(shape, ndim);

    let tensor = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        ndim,
        len,
        0,
        super::DTYPE_FP16,
        1,
        0,
    ));
    NslTensor::publish(tensor)
}

/// Helper: create a tensor from a shape list, filling data with a given value (f64, dtype=0).
/// Used for operations that explicitly require double precision.
pub(crate) fn tensor_from_shape_list_f64(shape_list: i64, fill: f64) -> i64 {
    let list = NslList::from_ptr(shape_list);
    let ndim = list.len;

    let shape = checked_alloc((ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
    for i in 0..ndim as usize {
        unsafe { *shape.add(i) = *list.data.add(i) };
    }

    let len = NslTensor::total_elements(shape, ndim);
    let data_size = (len as usize) * std::mem::size_of::<f64>();
    let data = if fill == 0.0 {
        checked_alloc_zeroed(data_size) as *mut f64
    } else {
        let data = checked_alloc(data_size) as *mut f64;
        for i in 0..len as usize {
            unsafe { *data.add(i) = fill };
        }
        data
    };

    let strides = NslTensor::compute_strides(shape, ndim);

    let tensor = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        ndim,
        len,
        0,
        0,
        1,
        0,
    ));
    NslTensor::publish(tensor)
}

/// Create a 0-d scalar tensor containing a single f32 value (dtype=1).
pub(crate) fn create_scalar_tensor(value: f64) -> i64 {
    let data = checked_alloc(std::mem::size_of::<f32>()) as *mut f32;
    unsafe { *data = value as f32 };
    let tensor = Box::new(NslTensor::new(
        data as *mut c_void,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        0,
        1,
        0,
        1,
        1,
        0,
    ));
    NslTensor::publish(tensor)
}

/// Create a 0-d scalar tensor with dtype-aware storage (dtype=0 -> f64, dtype=1 -> f32).
pub(crate) fn create_scalar_tensor_dtype(value: f64, dtype: u16) -> i64 {
    if dtype == 1 {
        create_scalar_tensor(value)
    } else if super::halfprec::is_half(dtype) {
        let data = checked_alloc(std::mem::size_of::<u16>()) as *mut c_void;
        let tensor = Box::new(NslTensor::new(
            data,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            1,
            0,
            dtype,
            1,
            0,
        ));
        tensor.write_scalar_from_f64(0, super::halfprec::round_scalar(value, dtype));
        NslTensor::publish(tensor)
    } else {
        let data = checked_alloc(std::mem::size_of::<f64>()) as *mut f64;
        unsafe { *data = value };
        let tensor = Box::new(NslTensor::new(
            data as *mut c_void,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            1,
            0,
            0,
            1,
            0,
        ));
        NslTensor::publish(tensor)
    }
}

// === Random fills ===
//
// Element `i` comes from its own place in the training stream, so the elements
// can be filled by several threads (`split_draws`) and still be those of one
// loop from the first to the last.

/// Rough costs: one draw, and a Box-Muller pair.
const UNIFORM_NS: usize = 5;
const NORMAL_PAIR_NS: usize = 50;

/// `data[i] = value(u)`, with `u` uniform in [0, 1) from the `i`-th draw.
///
/// # Safety
/// `data` holds `len` elements that nothing else touches meanwhile.
unsafe fn fill_uniform<T: Copy + Send>(data: *mut T, len: usize, value: impl Fn(f64) -> T + Sync) {
    let data = Shared(data);
    split_draws(len, 1, UNIFORM_NS, |range, rng| {
        for i in range {
            // SAFETY: the ranges are disjoint and inside the buffer.
            unsafe { *data.at(i) = value(rng.random::<f64>()) };
        }
    });
}

/// Fills `data` with N(0, 1) by Box-Muller: each two elements come from two
/// uniform draws. A last odd element takes two draws as well, and one half of
/// what they make.
///
/// # Safety
/// As for [`fill_uniform`].
unsafe fn fill_normal<T: Copy + Send>(data: *mut T, len: usize, value: impl Fn(f64) -> T + Sync) {
    let data = Shared(data);
    split_draws(len.div_ceil(2), 2, NORMAL_PAIR_NS, |pairs, rng| {
        for pair in pairs {
            let u1 = rng.random::<f64>().max(1e-15); // avoid log(0)
            let u2 = rng.random::<f64>();
            let mag = (-2.0 * u1.ln()).sqrt();
            let i = 2 * pair;
            // SAFETY: each pair is in one range, and its elements are inside
            // the buffer: `i` always, `i + 1` as checked.
            unsafe {
                *data.at(i) = value(mag * (2.0 * std::f64::consts::PI * u2).cos());
                if i + 1 < len {
                    *data.at(i + 1) = value(mag * (2.0 * std::f64::consts::PI * u2).sin());
                }
            }
        }
    });
}

// === Creation ===

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_zeros(shape_list: i64) -> i64 {
    constant(tensor_from_shape_list(shape_list, 0.0))
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_ones(shape_list: i64) -> i64 {
    constant(tensor_from_shape_list(shape_list, 1.0))
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_full(shape_list: i64, value: f64) -> i64 {
    constant(tensor_from_shape_list(shape_list, value))
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_rand(shape_list: i64) -> i64 {
    let ptr = tensor_from_shape_list(shape_list, 0.0);
    let tensor = NslTensor::from_ptr(ptr);
    // [0, 1): an f64 draw within 2^-25 of 1 rounds UP to 1.0f32 (about
    // 3e-8 of draws), and `log(1 - u)` downstream is then -inf.
    let below_one = |u: f64| (u as f32).min(1.0 - f32::EPSILON / 2.0);
    // SAFETY: the new tensor's `len` elements.
    unsafe { fill_uniform(tensor.data_f32(), tensor.len as usize, below_one) };
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_randn(shape_list: i64) -> i64 {
    let ptr = tensor_from_shape_list(shape_list, 0.0);
    let tensor = NslTensor::from_ptr(ptr);
    // SAFETY: the new tensor's `len` elements.
    unsafe { fill_normal(tensor.data_f32(), tensor.len as usize, |z| z as f32) };
    ptr
}

/// The number of elements of `arange(start, stop, step)`.
fn arange_len(start: f64, stop: f64, step: f64) -> i64 {
    if step == 0.0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: tensor arange step cannot be zero");
        std::process::abort();
    }
    ((stop - start) / step).ceil().max(0.0) as i64
}

/// Refuse a range of integers that f32 cannot hold: beyond 2^24 it has only
/// every second one, so `arange(0, 2e7)[16777217]` read 16777216. A range with
/// a fraction rounds, as any float does.
fn check_arange_exact(start: f64, step: f64, len: i64) {
    let exact = f64::from(1u32 << 24);
    let last = start + (len - 1) as f64 * step;
    if len == 0 || start.fract() != 0.0 || step.fract() != 0.0 || start.abs().max(last.abs()) <= exact {
        return;
    }
    if let Some(v) = (0..len).map(|i| start + i as f64 * step).find(|&v| f64::from(v as f32) != v) {
        crate::fatal::die(
            crate::fatal::Fatal::UnsupportedDtype,
            &format!(
                "arange: f32 cannot hold {v} exactly, so values above 2^24 would be rounded; \
                 declare the result f64: `let x: Tensor<[n], f64> = arange(..)`"
            ),
        );
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_arange(start: f64, stop: f64, step: f64) -> i64 {
    let len = arange_len(start, stop, step);
    check_arange_exact(start, step, len);

    // Create 1D tensor
    let ndim: i64 = 1;
    let shape = checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
    unsafe { *shape = len };

    let strides = checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
    unsafe { *strides = 1 };

    let data = checked_alloc((len as usize) * std::mem::size_of::<f32>()) as *mut f32;
    for i in 0..len as usize {
        unsafe { *data.add(i) = (start + (i as f64) * step) as f32 };
    }

    let tensor = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        ndim,
        len,
        0,
        1,
        1,
        0,
    ));
    constant(NslTensor::publish(tensor))
}

// === Creation in a chosen dtype (C5 step 3) ===
//
// The checker types a creation builtin f32 -- the default float dtype -- or
// f64 when an annotation chooses it (`let x: Tensor<[4], f64> = zeros([4])`),
// and codegen calls these `_dtype` variants for the f64 case only, so every
// f32 creation emits the same call it always did. An f64 tensor is computed
// in f64 (`full(.., 0.1)` holds f64 0.1, not a widened f32), and the random
// variants draw the same RNG stream without rounding it. Any other dtype is
// refused: creation makes f32 or f64.

fn creation_dtype(dtype: i64, what: &str) -> bool {
    match dtype {
        0 => true,
        1 => false,
        other => crate::fatal::die(
            crate::fatal::Fatal::UnsupportedDtype,
            &format!("{what}: a creation builtin makes f32 or f64, not dtype {other}"),
        ),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_zeros_dtype(shape_list: i64, dtype: i64) -> i64 {
    if creation_dtype(dtype, "nsl_tensor_zeros_dtype") {
        constant(tensor_from_shape_list_f64(shape_list, 0.0))
    } else {
        nsl_tensor_zeros(shape_list)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_ones_dtype(shape_list: i64, dtype: i64) -> i64 {
    if creation_dtype(dtype, "nsl_tensor_ones_dtype") {
        constant(tensor_from_shape_list_f64(shape_list, 1.0))
    } else {
        nsl_tensor_ones(shape_list)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_full_dtype(shape_list: i64, value: f64, dtype: i64) -> i64 {
    if creation_dtype(dtype, "nsl_tensor_full_dtype") {
        constant(tensor_from_shape_list_f64(shape_list, value))
    } else {
        nsl_tensor_full(shape_list, value)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_rand_dtype(shape_list: i64, dtype: i64) -> i64 {
    if !creation_dtype(dtype, "nsl_tensor_rand_dtype") {
        return nsl_tensor_rand(shape_list);
    }
    let ptr = tensor_from_shape_list_f64(shape_list, 0.0);
    let tensor = NslTensor::from_ptr(ptr);
    // SAFETY: the new tensor's `len` elements.
    unsafe { fill_uniform(tensor.data_f64(), tensor.len as usize, |u| u) };
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_randn_dtype(shape_list: i64, dtype: i64) -> i64 {
    if !creation_dtype(dtype, "nsl_tensor_randn_dtype") {
        return nsl_tensor_randn(shape_list);
    }
    let ptr = tensor_from_shape_list_f64(shape_list, 0.0);
    let tensor = NslTensor::from_ptr(ptr);
    // The same Box-Muller pairs `nsl_tensor_randn` draws, kept in f64.
    // SAFETY: the new tensor's `len` elements.
    unsafe { fill_normal(tensor.data_f64(), tensor.len as usize, |z| z) };
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_arange_dtype(start: f64, stop: f64, step: f64, dtype: i64) -> i64 {
    if !creation_dtype(dtype, "nsl_tensor_arange_dtype") {
        return nsl_tensor_arange(start, stop, step);
    }
    let len = arange_len(start, stop, step);
    let out = crate::cpu::create_tensor_with_shape_rs_dtype(&[len], 0);
    let t = NslTensor::from_ptr(out);
    for i in 0..len as usize {
        // SAFETY: the new tensor's `len` elements.
        unsafe { *t.data_f64().add(i) = start + (i as f64) * step };
    }
    constant(out)
}

/// Create a tensor from a raw f64 slice and shape array.
/// Returns pointer to NslTensor as i64, or 0 on empty data.
///
/// Test-only since general sparse tensors (its one library caller: sparse
/// to dense conversion and the SpMM/SpMV outputs) were removed; the Muon and
/// autodiff unit tests still build their fixtures with it.
#[cfg(test)]
pub(crate) fn create_tensor_from_f64_data(data_slice: &[f64], shape_slice: &[i64]) -> i64 {
    let ndim = shape_slice.len() as i64;
    let len: i64 = shape_slice.iter().product();
    if len == 0 { return 0; }

    let shape = checked_alloc((ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
    for (i, &s) in shape_slice.iter().enumerate() {
        unsafe { *shape.add(i) = s };
    }

    let strides = NslTensor::compute_strides(shape, ndim);

    let data_size = (len as usize) * std::mem::size_of::<f64>();
    let data = checked_alloc(data_size) as *mut f64;
    unsafe {
        std::ptr::copy_nonoverlapping(data_slice.as_ptr(), data, len as usize);
    }

    let tensor = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        ndim,
        len,
        0,
        0,
        1,
        0,
    ));
    NslTensor::publish(tensor)
}

#[cfg(test)]
mod dtype_creation_tests {
    use super::*;
    use crate::list::{nsl_list_free, nsl_list_new, nsl_list_push};

    fn shape(dims: &[i64]) -> i64 {
        let l = nsl_list_new();
        for &d in dims {
            nsl_list_push(l, d);
        }
        l
    }

    /// C5 step 3: the `_dtype` creators make f64 for tag 0 -- computed in f64,
    /// not widened from f32 -- and exactly the plain f32 creators for tag 1;
    /// `zeros_like`/`ones_like` follow an f64 template.
    #[test]
    fn dtype_creators_and_like_follow_the_requested_dtype() {
        let s = shape(&[3]);
        let full64 = nsl_tensor_full_dtype(s, 0.1, 0);
        let t = NslTensor::from_ptr_ref(full64);
        assert_eq!(t.dtype, 0);
        assert_eq!(unsafe { *t.data_f64() }, 0.1, "exact f64 0.1, not a widened f32");
        let full32 = nsl_tensor_full_dtype(s, 0.1, 1);
        assert_eq!(NslTensor::from_ptr_ref(full32).dtype, 1);

        let ar = nsl_tensor_arange_dtype(0.0, 0.4, 0.1, 0);
        let a = NslTensor::from_ptr_ref(ar);
        assert_eq!((a.dtype, a.len), (0, 4));
        assert_eq!(unsafe { *a.data_f64().add(3) }, 0.30000000000000004);

        crate::sampling::nsl_manual_seed(7);
        let r64 = nsl_tensor_randn_dtype(s, 0);
        crate::sampling::nsl_manual_seed(7);
        let r32 = nsl_tensor_randn(s);
        let (x64, x32) = (NslTensor::from_ptr_ref(r64), NslTensor::from_ptr_ref(r32));
        for i in 0..3 {
            let v64 = unsafe { *x64.data_f64().add(i) };
            let v32 = unsafe { *x32.data_f32().add(i) };
            assert_eq!(v64 as f32, v32, "element {i}: the same draw, unrounded");
        }

        let z = crate::tensor::nsl_tensor_zeros_like(full64);
        assert_eq!(NslTensor::from_ptr_ref(z).dtype, 0, "zeros_like of f64 is f64");
        let o = crate::tensor::nsl_tensor_ones_like(full64);
        assert_eq!(NslTensor::from_ptr_ref(o).dtype, 0, "ones_like of f64 is f64");
        let z32 = crate::tensor::nsl_tensor_zeros_like(full32);
        assert_eq!(NslTensor::from_ptr_ref(z32).dtype, 1, "zeros_like of f32 stays f32");

        for p in [full64, full32, ar, r64, r32, z, o, z32] {
            crate::tensor::nsl_tensor_free(p);
        }
        nsl_list_free(s);
    }
}

#[cfg(test)]
mod random_creation_tests {
    use rand::SeedableRng;
    use rand_chacha::ChaCha12Rng;

    use super::*;
    use crate::list::{nsl_list_free, nsl_list_new, nsl_list_push};
    use crate::sampling::{nsl_manual_seed, rng_f64, rng_u64};
    use crate::tensor::nsl_tensor_free;

    /// The bits of the `len` elements of a new tensor, which is then freed.
    fn taken(p: i64) -> Vec<u64> {
        let t = NslTensor::from_ptr_ref(p);
        let bits = (0..t.len as usize)
            .map(|i| match t.dtype {
                1 => u64::from(unsafe { *t.data_f32().add(i) }.to_bits()),
                _ => unsafe { *t.data_f64().add(i) }.to_bits(),
            })
            .collect();
        nsl_tensor_free(p);
        bits
    }

    fn uniform(rng: &mut ChaCha12Rng, len: usize) -> Vec<f64> {
        (0..len).map(|_| rng.random::<f64>()).collect()
    }

    fn normal(rng: &mut ChaCha12Rng, len: usize) -> Vec<f64> {
        let mut out = Vec::new();
        while out.len() < len {
            let u1 = rng.random::<f64>().max(1e-15);
            let u2 = rng.random::<f64>();
            let mag = (-2.0 * u1.ln()).sqrt();
            out.push(mag * (2.0 * std::f64::consts::PI * u2).cos());
            out.push(mag * (2.0 * std::f64::consts::PI * u2).sin());
        }
        out.truncate(len);
        out
    }

    /// Every random creator, short enough for one thread and long enough for
    /// several, of even and odd length: the values of a plain loop over one
    /// generator, and the same next draw after each.
    #[test]
    fn random_tensors_are_those_of_one_loop_over_the_stream() {
        nsl_manual_seed(20);
        let mut reference = ChaCha12Rng::seed_from_u64(20);
        let narrow = |v: &[f64]| v.iter().map(|&v| u64::from((v as f32).to_bits())).collect::<Vec<_>>();
        let wide = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        // The draws left over from earlier calls put each one elsewhere in the
        // generator's buffer.
        for len in [0, 1, 2, 3, 31, 1000, 100_000, 100_001, 262_147] {
            let shape = nsl_list_new();
            nsl_list_push(shape, len as i64);

            let want: Vec<u64> = uniform(&mut reference, len)
                .iter()
                .map(|&u| u64::from((u as f32).min(1.0 - f32::EPSILON / 2.0).to_bits()))
                .collect();
            assert!(taken(nsl_tensor_rand(shape)) == want, "rand {len}");
            assert!(taken(nsl_tensor_randn(shape)) == narrow(&normal(&mut reference, len)), "randn {len}");
            let got = taken(nsl_tensor_rand_dtype(shape, 0));
            assert!(got == wide(&uniform(&mut reference, len)), "rand f64 {len}");
            let got = taken(nsl_tensor_randn_dtype(shape, 0));
            assert!(got == wide(&normal(&mut reference, len)), "randn f64 {len}");

            assert_eq!(rng_f64(), reference.random::<f64>(), "the draw after {len}");
            assert_eq!(rng_u64(), reference.random::<u64>(), "the draw after that");
            nsl_list_free(shape);
        }
    }
}
