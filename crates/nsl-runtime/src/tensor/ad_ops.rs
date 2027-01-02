//! Tensor operations required by the source-AD backward lowering pass.
//!
//! These functions are called from Wengert-to-Cranelift generated code to
//! implement individual backward steps: comparisons, ternary select, scalar
//! creation, zero-padding, scatter-add for embedding, log-softmax, spatial
//! repeat (avgpool backward), and inverse RoPE rotation.

use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::sync::atomic::Ordering;

use crate::autodiff;
use crate::memory::{checked_alloc, checked_alloc_zeroed};
use crate::vmath::{self, SliceOp};

use super::halfprec;
use super::{nsl_tensor_contiguous, nsl_tensor_free, nsl_tensor_to_device, NslTensor, DTYPE_F32, DTYPE_F64};

#[inline]
fn publish_cpu_result_to_device(result: Box<NslTensor>, target_device: u8, context: &str) -> i64 {
    let out = NslTensor::publish(result);
    if target_device > 0 {
        #[cfg(not(feature = "cuda"))]
        let _ = context;
        #[cfg(feature = "cuda")]
        crate::cuda::inner::set_oom_context(context);
        let gpu_out = nsl_tensor_to_device(out, target_device as i64);
        nsl_tensor_free(out);
        gpu_out
    } else {
        out
    }
}

#[inline]
fn prepare_cpu_input(tensor_ptr: i64) -> (i64, i64, u8) {
    let contig_ptr = nsl_tensor_contiguous(tensor_ptr);
    let device = NslTensor::from_ptr(contig_ptr).device;
    let cpu_ptr = if device > 0 {
        nsl_tensor_to_device(contig_ptr, 0)
    } else {
        contig_ptr
    };
    (contig_ptr, cpu_ptr, device)
}

#[inline]
fn release_cpu_input(contig_ptr: i64, cpu_ptr: i64) {
    if cpu_ptr != contig_ptr {
        nsl_tensor_free(cpu_ptr);
    }
    nsl_tensor_free(contig_ptr);
}

// ---------------------------------------------------------------------------
// 1. nsl_tensor_compare — elementwise comparison → 0.0 / 1.0 tensor
// ---------------------------------------------------------------------------

/// Elementwise comparison returning a 0.0/1.0 tensor with the same shape as `a`.
///
/// `cmp_kind`:
///   0 = Gt, 1 = GtEq, 2 = Lt, 3 = LtEq, 4 = Eq, 5 = NotEq,
///   6 = not LtEq (greater, or either side a NaN)
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_compare(a_ptr: i64, b_ptr: i64, cmp_kind: i64) -> i64 {
    super::require_same_dtype("nsl_tensor_compare", a_ptr, b_ptr);
    if let Some(dtype) = halfprec::all_half([a_ptr, b_ptr]) {
        // The mask has the operands' dtype.
        return halfprec::in_f32(dtype, [a_ptr, b_ptr], |[a, b]| nsl_tensor_compare(a, b, cmp_kind));
    }
    let (a_contig, a_cpu, a_device) = prepare_cpu_input(a_ptr);
    let (b_contig, b_cpu, _b_device) = prepare_cpu_input(b_ptr);
    let a = NslTensor::from_ptr_ref(a_cpu);
    let b = NslTensor::from_ptr_ref(b_cpu);
    let len = a.len as usize;
    let b_len = b.len as usize;
    let b_is_scalar = b_len == 1;
    // Allow scalar broadcasting: if b has 1 element, broadcast it to match a's length
    if !b_is_scalar && b_len < len {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!("nsl_tensor_compare: b tensor too short ({b_len} < {len})"),
        );
    }
    let ndim = a.ndim;
    let dtype = a.dtype;
    let shape = NslTensor::copy_shape(a.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);

    let data: *mut c_void = if dtype == 1 && b.dtype == 1 {
        let buf = checked_alloc(len * std::mem::size_of::<f32>()) as *mut f32;
        for i in 0..len {
            let av = unsafe { *a.data_f32().add(i) };
            let bv = unsafe { *b.data_f32().add(if b_is_scalar { 0 } else { i }) };
            let result = compare_f32(av, bv, cmp_kind);
            unsafe { *buf.add(i) = if result { 1.0_f32 } else { 0.0_f32 } };
        }
        buf as *mut c_void
    } else if dtype == 0 && b.dtype == 0 {
        let buf = checked_alloc(len * std::mem::size_of::<f64>()) as *mut f64;
        for i in 0..len {
            let av = unsafe { *a.data_f64().add(i) };
            let bv = unsafe { *b.data_f64().add(if b_is_scalar { 0 } else { i }) };
            let result = compare_f64(av, bv, cmp_kind);
            unsafe { *buf.add(i) = if result { 1.0_f64 } else { 0.0_f64 } };
        }
        buf as *mut c_void
    } else {
        crate::fatal::unsupported_dtype("nsl_tensor_compare", dtype)
    };

    let result = Box::new(NslTensor::new(data, shape, strides, ndim, a.len, 0, dtype, 1, 0));
    release_cpu_input(a_contig, a_cpu);
    release_cpu_input(b_contig, b_cpu);
    publish_cpu_result_to_device(result, a_device, "ad_compare")
}

#[inline(always)]
fn compare_f32(av: f32, bv: f32, cmp_kind: i64) -> bool {
    match cmp_kind {
        0 => av > bv,
        1 => av >= bv,
        2 => av < bv,
        3 => av <= bv,
        4 => (av - bv).abs() < 1e-7_f32,
        5 => (av - bv).abs() >= 1e-7_f32,
        6 => av > bv || av.is_nan() || bv.is_nan(),
        _ => false,
    }
}

#[inline(always)]
fn compare_f64(av: f64, bv: f64, cmp_kind: i64) -> bool {
    match cmp_kind {
        0 => av > bv,
        1 => av >= bv,
        2 => av < bv,
        3 => av <= bv,
        4 => (av - bv).abs() < 1e-12_f64,
        5 => (av - bv).abs() >= 1e-12_f64,
        6 => av > bv || av.is_nan() || bv.is_nan(),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// 2. nsl_tensor_where — ternary elementwise select
// ---------------------------------------------------------------------------

/// Elementwise ternary: `result[i] = cond[i] != 0 ? true_val[i] : false_val[i]`.
///
/// Each operand is either the full output or a one-element scalar broadcast
/// to it; any other length is a shape mismatch. The output takes its shape
/// and device from the first full-size operand among (true_val, false_val,
/// cond), so a scalar branch -- `Select(x > 0, 1, -1)`, abs's backward --
/// cannot shrink the result to the scalar's shape. Its dtype is the value
/// operands', which must agree; `cond` is read as its own dtype (0.0 = false,
/// anything else = true).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_where(cond_ptr: i64, true_ptr: i64, false_ptr: i64) -> i64 {
    // The two value operands share a dtype, which is the output's (C5 step 4);
    // the condition is a mask and may be either float dtype.
    super::require_same_dtype("nsl_tensor_where", true_ptr, false_ptr);
    let (cond_contig, cond_cpu, cond_device) = prepare_cpu_input(cond_ptr);
    let (true_contig, true_cpu, true_device) = prepare_cpu_input(true_ptr);
    let (false_contig, false_cpu, false_device) = prepare_cpu_input(false_ptr);

    let cond = NslTensor::from_ptr_ref(cond_cpu);
    let tv = NslTensor::from_ptr_ref(true_cpu);
    let fv = NslTensor::from_ptr_ref(false_cpu);

    let cond_scalar = cond.len == 1;
    let fv_scalar = fv.len == 1;
    let tv_scalar = tv.len == 1;
    let len = (tv.len as usize).max(cond.len as usize).max(fv.len as usize);
    for (name, t) in [("cond", cond), ("true", tv), ("false", fv)] {
        let n = t.len as usize;
        if n != len && n != 1 {
            crate::fatal::die(
                crate::fatal::Fatal::ShapeMismatch,
                &format!("nsl_tensor_where: {name} operand has {n} elements; expected {len} or 1"),
            );
        }
    }
    // The shape source: the first full-size operand, values before the
    // condition. Its dtype is the output's only when it is a value operand.
    let (shape_src, device) = if tv.len as usize == len {
        (tv, true_device)
    } else if fv.len as usize == len {
        (fv, false_device)
    } else {
        (cond, cond_device)
    };
    let dtype = tv.dtype;
    let ndim = shape_src.ndim;
    let shape = NslTensor::copy_shape(shape_src.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);

    // Each operand is read with its own accessor: the condition's dtype may
    // differ from the values'.
    let read = |t: &NslTensor, i: usize| -> f64 {
        match t.dtype {
            1 => unsafe { *t.data_f32().add(i) as f64 },
            0 => unsafe { *t.data_f64().add(i) },
            super::DTYPE_FP16 | super::DTYPE_BF16 => t.read_scalar_as_f64(i),
            other => crate::fatal::unsupported_dtype("nsl_tensor_where", other),
        }
    };
    let data: *mut c_void = if dtype == 1 {
        let buf = checked_alloc(len * std::mem::size_of::<f32>()) as *mut f32;
        for i in 0..len {
            let ci = if cond_scalar { 0 } else { i };
            let c_val = read(cond, ci) != 0.0_f64;
            let val = if c_val {
                read(tv, if tv_scalar { 0 } else { i })
            } else {
                read(fv, if fv_scalar { 0 } else { i })
            };
            unsafe { *buf.add(i) = val as f32 };
        }
        buf as *mut c_void
    } else if halfprec::is_half(dtype) {
        // Picks the stored bits of one operand or the other.
        let buf = checked_alloc(len * std::mem::size_of::<u16>()) as *mut u16;
        for i in 0..len {
            let ci = if cond_scalar { 0 } else { i };
            let (from, j) = if read(cond, ci) != 0.0_f64 {
                (tv, if tv_scalar { 0 } else { i })
            } else {
                (fv, if fv_scalar { 0 } else { i })
            };
            unsafe { *buf.add(i) = *(from.data as *const u16).add(j) };
        }
        buf as *mut c_void
    } else {
        let buf = checked_alloc(len * std::mem::size_of::<f64>()) as *mut f64;
        for i in 0..len {
            let ci = if cond_scalar { 0 } else { i };
            let c_val = read(cond, ci) != 0.0_f64;
            let val = if c_val {
                read(tv, if tv_scalar { 0 } else { i })
            } else {
                read(fv, if fv_scalar { 0 } else { i })
            };
            unsafe { *buf.add(i) = val };
        }
        buf as *mut c_void
    };

    let result = Box::new(NslTensor::new(data, shape, strides, ndim, len as i64, 0, dtype, 1, 0));
    release_cpu_input(cond_contig, cond_cpu);
    release_cpu_input(true_contig, true_cpu);
    release_cpu_input(false_contig, false_cpu);
    let out = publish_cpu_result_to_device(result, device, "ad_where");
    if crate::autodiff::is_recording() {
        // The backward reads the condition: it says which branch each
        // element's gradient goes back to.
        NslTensor::from_ptr(cond_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        crate::autodiff::maybe_record(crate::autodiff::TapeOp::Where {
            a: true_ptr,
            b: false_ptr,
            out,
            saved_cond: cond_ptr,
            a_shape: crate::autodiff::tape_shape(NslTensor::from_ptr_ref(true_ptr)),
            b_shape: crate::autodiff::tape_shape(NslTensor::from_ptr_ref(false_ptr)),
        });
    }
    out
}

// ---------------------------------------------------------------------------
// 3. nsl_tensor_scalar — create a 0-dim scalar tensor
// ---------------------------------------------------------------------------

/// Create a 0-dimensional scalar tensor holding a single value.
/// `dtype`: 0 = f64, 1 = f32, 2 = f16, 3 = bf16 (any other value gives f64). A scalar combined
/// with a tensor must be in the tensor's dtype: mixed operands are refused
/// (C5 step 4).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_scalar(val: f64, dtype: i64) -> i64 {
    let (data, dt): (*mut c_void, u16) = if dtype == 1 {
        let buf = checked_alloc(std::mem::size_of::<f32>()) as *mut f32;
        unsafe { *buf = val as f32 };
        (buf as *mut c_void, 1)
    } else if dtype == i64::from(super::DTYPE_FP16) || dtype == i64::from(super::DTYPE_BF16) {
        let buf = checked_alloc(std::mem::size_of::<u16>()) as *mut u16;
        let dtype = dtype as u16;
        unsafe { *buf = halfprec::bits(val, dtype) };
        (buf as *mut c_void, dtype)
    } else {
        let buf = checked_alloc(std::mem::size_of::<f64>()) as *mut f64;
        unsafe { *buf = val };
        (buf as *mut c_void, 0)
    };
    let result = Box::new(NslTensor::new(
        data,
        std::ptr::null_mut(), // 0-dim: no shape array
        std::ptr::null_mut(), // 0-dim: no strides array
        0,                    // ndim
        1,                    // len = 1 element
        0,                    // device = CPU
        dt,                   // dtype matches request
        1,                    // owns_data
        0,                    // data_owner
    ));
    crate::tensor::creation::constant(NslTensor::publish(result))
}

// ---------------------------------------------------------------------------
// 4. nsl_tensor_pad_zero — zero-pad along a dimension
// ---------------------------------------------------------------------------

/// Zero-pad tensor along `dim` with `pad_before` zeros prepended and
/// `pad_after` zeros appended.  The output shape is identical to the input
/// except `shape[dim] += pad_before + pad_after`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_pad_zero(
    tensor_ptr: i64,
    dim: i64,
    pad_before: i64,
    pad_after: i64,
) -> i64 {
    autodiff::refuse_without_backward_rule(tensor_ptr, "nsl_tensor_pad_zero");
    if let Some(dtype) = halfprec::host_half(tensor_ptr) {
        return halfprec::in_f32(dtype, [tensor_ptr], |[x]| {
            nsl_tensor_pad_zero(x, dim, pad_before, pad_after)
        });
    }
    let (t_contig, t_cpu, source_device) = prepare_cpu_input(tensor_ptr);
    let tensor = NslTensor::from_ptr(t_cpu);
    let ndim = tensor.ndim as usize;

    if ndim == 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: pad_zero requires at least 1 dimension");
        std::process::abort();
    }

    // Normalise dim
    let d = if dim < 0 { (dim + ndim as i64) as usize } else { dim as usize };
    if d >= ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: pad_zero dimension {} out of range for {}D tensor", dim, ndim);
        std::process::abort();
    }

    // Build output shape
    let in_shape: Vec<i64> = (0..ndim).map(|i| unsafe { *tensor.shape.add(i) }).collect();
    let mut out_shape: Vec<i64> = in_shape.clone();
    out_shape[d] += pad_before + pad_after;

    let out_len: usize = out_shape.iter().map(|&s| s as usize).product();
    let dtype = tensor.dtype;
    let elem_size = if dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };

    // Allocate output as all zeros
    let out_data = checked_alloc_zeroed(out_len * elem_size);

    // Compute row-major strides for input and output
    let in_strides: Vec<i64> = (0..ndim)
        .map(|i| unsafe { *tensor.strides.add(i) })
        .collect();
    let out_strides: Vec<usize> = {
        let mut s = vec![1usize; ndim];
        for i in (0..ndim - 1).rev() {
            s[i] = s[i + 1] * out_shape[i + 1] as usize;
        }
        s
    };

    // Iterate every element in the input and copy to padded output position
    let in_len = tensor.len as usize;
    for flat in 0..in_len {
        let mut remaining = flat;
        let mut src_offset = 0usize;
        let mut dst_offset = 0usize;
        for ax in 0..ndim {
            let stride_in_flat: usize = if ax + 1 < ndim {
                in_shape[ax + 1..].iter().map(|&s| s as usize).product()
            } else {
                1
            };
            let idx = remaining / stride_in_flat;
            remaining %= stride_in_flat;
            src_offset += idx * in_strides[ax] as usize;
            let out_idx = if ax == d { idx + pad_before as usize } else { idx };
            dst_offset += out_idx * out_strides[ax];
        }

        if dtype == 1 {
            let src = tensor.data as *const f32;
            let dst = out_data as *mut f32;
            unsafe { *dst.add(dst_offset) = *src.add(src_offset) };
        } else {
            let src = tensor.data as *const f64;
            let dst = out_data as *mut f64;
            unsafe { *dst.add(dst_offset) = *src.add(src_offset) };
        }
    }

    // Build output tensor
    let shape_ptr = checked_alloc(ndim * std::mem::size_of::<i64>()) as *mut i64;
    for (i, &s) in out_shape.iter().enumerate() {
        unsafe { *shape_ptr.add(i) = s };
    }
    let strides_ptr = NslTensor::compute_strides(shape_ptr, ndim as i64);

    let result = Box::new(NslTensor::new(
        out_data as *mut c_void,
        shape_ptr,
        strides_ptr,
        ndim as i64,
        out_len as i64,
        0,
        dtype,
        1,
        0,
    ));
    release_cpu_input(t_contig, t_cpu);
    publish_cpu_result_to_device(result, source_device, "ad_pad_zero")
}

/// Gather's backward: `grad` summed into zeros shaped like `input`, at
/// `indices` along `dim` -- the tape's gather backward (`scatter_gather_grad`),
/// for source AD. Not `nsl_tensor_scatter_add`: that is the EMBEDDING
/// scatter, rows into a table sized by the largest index, and it refuses the
/// 1-D gradient of a gather like `gather(t, 1, idx)`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_gather_backward(
    grad_ptr: i64,
    input_ptr: i64,
    indices_ptr: i64,
    dim: i64,
) -> i64 {
    let input = NslTensor::from_ptr_ref(input_ptr);
    let shape: Vec<i64> = (0..input.ndim as usize)
        .map(|i| unsafe { *input.shape.add(i) })
        .collect();
    let d = if dim < 0 { dim + input.ndim } else { dim } as usize;
    crate::autodiff::grad_utils::scatter_gather_grad(grad_ptr, &shape, d, indices_ptr)
}

// ---------------------------------------------------------------------------
// 5. nsl_tensor_scatter_add — scatter-add for embedding backward
// ---------------------------------------------------------------------------

/// Scatter-add: for each row `i` in `src`, add it to `output[indices[i]]`.
///
/// Produces a 2D output of shape `[vocab_size, embed_dim]` (sum over the
/// sequence dimension).  `dim` is currently unused but reserved for future
/// generalisation to arbitrary axes.
///
/// `src` shape: `[seq_len, embed_dim]`
/// `indices` shape: `[seq_len]` (integer values, read with `read_index`)
/// Output shape: `[vocab_size, embed_dim]` where `vocab_size = max_index + 1`
/// computed from the actual indices present.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_scatter_add(src_ptr: i64, indices_ptr: i64, dim: i64) -> i64 {
    let _ = dim; // reserved for future generalisation
    autodiff::refuse_without_backward_rule(src_ptr, "nsl_tensor_scatter_add");
    if let Some(dtype) = halfprec::host_half(src_ptr) {
        return halfprec::in_f32(dtype, [src_ptr], |[src]| {
            nsl_tensor_scatter_add(src, indices_ptr, dim)
        });
    }
    let (src_contig, src_cpu, source_device) = prepare_cpu_input(src_ptr);
    let src = NslTensor::from_ptr(src_cpu);

    let (idx_contig, idx_cpu, _idx_device) = prepare_cpu_input(indices_ptr);
    let idx = NslTensor::from_ptr(idx_cpu);

    if src.ndim < 2 {
        crate::nsl_log!(ERROR, "nsl", "nsl: scatter_add requires src to be at least 2D");
        std::process::abort();
    }

    let seq_len = unsafe { *src.shape.add(0) } as usize;
    let embed_dim = unsafe { *src.shape.add(1) } as usize;
    let n_indices = idx.len as usize;

    if seq_len != n_indices {
        crate::nsl_log!(ERROR, "nsl", "nsl: scatter_add: src seq_len {} != indices len {}",
            seq_len, n_indices
        );
        std::process::abort();
    }

    // Determine vocab_size = max(indices) + 1
    let mut vocab_size: usize = 0;
    for i in 0..n_indices {
        let tok = idx.read_index(i) as usize;
        if tok + 1 > vocab_size {
            vocab_size = tok + 1;
        }
    }

    let dtype = src.dtype;
    let out_len = vocab_size * embed_dim;
    let elem_size = if dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let out_data = checked_alloc_zeroed(out_len * elem_size);

    if dtype == 1 {
        let src_f = src.data_f32();
        let dst_f = out_data as *mut f32;
        for i in 0..seq_len {
            let tok = idx.read_index(i) as usize;
            for e in 0..embed_dim {
                unsafe {
                    *dst_f.add(tok * embed_dim + e) += *src_f.add(i * embed_dim + e);
                }
            }
        }
    } else {
        let src_d = src.data_f64();
        let dst_d = out_data as *mut f64;
        for i in 0..seq_len {
            let tok = idx.read_index(i) as usize;
            for e in 0..embed_dim {
                unsafe {
                    *dst_d.add(tok * embed_dim + e) += *src_d.add(i * embed_dim + e);
                }
            }
        }
    }

    let shape_ptr = checked_alloc(2 * std::mem::size_of::<i64>()) as *mut i64;
    unsafe {
        *shape_ptr = vocab_size as i64;
        *shape_ptr.add(1) = embed_dim as i64;
    }
    let strides_ptr = NslTensor::compute_strides(shape_ptr, 2);

    let result = Box::new(NslTensor::new(
        out_data as *mut c_void,
        shape_ptr,
        strides_ptr,
        2,
        out_len as i64,
        0,
        dtype,
        1,
        0,
    ));
    release_cpu_input(src_contig, src_cpu);
    release_cpu_input(idx_contig, idx_cpu);
    publish_cpu_result_to_device(result, source_device, "ad_scatter_add")
}

// ---------------------------------------------------------------------------
// 5b. nsl_embedding_backward — scatter-add grad rows into weight-shaped zeros
// ---------------------------------------------------------------------------

/// Embedding backward: creates a zeros tensor matching the weight shape, then
/// scatter-adds gradient rows at the given index positions.
///
/// `grad` shape: `[seq_len, embed_dim]`
/// `indices` shape: `[seq_len]` (integer token indices)
/// `weight` shape: `[vocab_size, embed_dim]` (used only for sizing the output)
///
/// Returns: gradient w.r.t. weight, shape `[vocab_size, embed_dim]`
#[unsafe(no_mangle)]
pub extern "C" fn nsl_embedding_backward(
    grad_ptr: i64,
    indices_ptr: i64,
    weight_ptr: i64,
) -> i64 {
    // Rows that share a token are added up in f32.
    if let Some(dtype) = halfprec::host_half(grad_ptr) {
        return halfprec::in_f32(dtype, [grad_ptr], |[grad]| {
            nsl_embedding_backward(grad, indices_ptr, weight_ptr)
        });
    }
    require_embedding_grad("nsl_embedding_backward", grad_ptr, indices_ptr, weight_ptr);
    let grad_c = nsl_tensor_contiguous(grad_ptr);
    let idx_c = nsl_tensor_contiguous(indices_ptr);
    let weight_c = nsl_tensor_contiguous(weight_ptr);
    let out_device = NslTensor::from_ptr(grad_c).device;

    // GPU fast path (scaling campaign item 1): device-side scatter-add
    // kernel. The old unconditional host path moved the gradient, the
    // indices, AND the full [vocab, embed] weight across PCIe every
    // micro-batch (~400 MB round-trip at 32k-vocab/d1536), then ran a
    // single-thread scatter loop. Weight data is never read by the
    // backward — only its shape — so the GPU path reads shape metadata
    // (host-resident) and touches no weight bytes. f32 atomics make the
    // per-row sum order nondeterministic; NSL_EMBEDDING_BWD_CPU=1
    // restores the deterministic host scatter for bisections/M46 audits.
    #[cfg(feature = "cuda")]
    {
        let grad_t = NslTensor::from_ptr(grad_c);
        let idx_t = NslTensor::from_ptr(idx_c);
        let weight_t = NslTensor::from_ptr(weight_c);
        static FORCE_CPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let force_cpu = *FORCE_CPU.get_or_init(|| {
            std::env::var("NSL_EMBEDDING_BWD_CPU").ok().as_deref() == Some("1")
        });
        // Every condition that does not depend on where the ids live, checked
        // BEFORE the upload so a call that declines anyway never touches the bus.
        // In particular `NSL_EMBEDDING_BWD_CPU=1` exists to take the host path
        // for M46 bisections; uploading and immediately freeing the ids on every
        // backward of that run is pure waste.
        let host_side_ok = !force_cpu
            && grad_t.device > 0
            && grad_t.dtype == 1
            && weight_t.ndim >= 2;
        // Token ids arrive from the DataLoader on the host while the incoming
        // gradient is already on the device. Requiring both on the same device
        // sent the whole [vocab, embed_dim] scatter to the host instead — 96 MB
        // down and 192 MB back up (host tensors are f64) per step at
        // 49152x512. Uploading the ids costs `seq_len` elements.
        let idx_dev = if host_side_ok && idx_t.device != grad_t.device {
            let up = nsl_tensor_to_device(idx_c, grad_t.device as i64);
            if up == 0 { None } else { Some(up) }
        } else {
            None
        };
        let idx_eff = idx_dev.unwrap_or(idx_c);
        let idx_t = NslTensor::from_ptr(idx_eff);

        if host_side_ok && idx_t.device == grad_t.device {
            let vocab_size = unsafe { *weight_t.shape } as u64;
            let embed_dim = unsafe { *weight_t.shape.add(1) } as u64;
            let seq_len = idx_t.len as u64;
            let gpu_out = crate::cuda::gpu_embedding_backward(
                grad_c, idx_eff, vocab_size, embed_dim, seq_len,
            );
            if gpu_out != 0 {
                if let Some(up) = idx_dev {
                    nsl_tensor_free(up);
                }
                nsl_tensor_free(grad_c);
                nsl_tensor_free(idx_c);
                nsl_tensor_free(weight_c);
                return gpu_out;
            }
            // Unsupported index dtype: fall through to the host scatter.
        }
        if let Some(up) = idx_dev {
            nsl_tensor_free(up);
        }
    }

    let (grad_cpu, grad_needs_free) = if NslTensor::from_ptr(grad_c).device > 0 {
        (nsl_tensor_to_device(grad_c, 0), true)
    } else {
        (grad_c, false)
    };
    let (idx_cpu, idx_needs_free) = if NslTensor::from_ptr(idx_c).device > 0 {
        (nsl_tensor_to_device(idx_c, 0), true)
    } else {
        (idx_c, false)
    };
    let (weight_cpu, weight_needs_free) = if NslTensor::from_ptr(weight_c).device > 0 {
        (nsl_tensor_to_device(weight_c, 0), true)
    } else {
        (weight_c, false)
    };
    let grad = NslTensor::from_ptr(grad_cpu);
    let idx = NslTensor::from_ptr(idx_cpu);
    let weight = NslTensor::from_ptr(weight_cpu);

    if weight.ndim < 2 {
        crate::nsl_log!(ERROR, "nsl", "nsl: embedding_backward requires 2D weight, got {}D", weight.ndim);
        std::process::abort();
    }

    let vocab_size = unsafe { *weight.shape } as usize;
    let embed_dim = unsafe { *weight.shape.add(1) } as usize;
    let seq_len = idx.len as usize;
    let dtype = grad.dtype;

    let elem_size = if dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let out_len = vocab_size * embed_dim;
    let out_data = checked_alloc_zeroed(out_len * elem_size);

    if dtype == 1 {
        let src = grad.data_f32();
        let dst = out_data as *mut f32;
        for i in 0..seq_len {
            let tok = idx.read_index(i) as usize;
            if tok < vocab_size {
                for e in 0..embed_dim {
                    unsafe { *dst.add(tok * embed_dim + e) += *src.add(i * embed_dim + e); }
                }
            }
        }
    } else {
        let src = grad.data_f64();
        let dst = out_data as *mut f64;
        for i in 0..seq_len {
            let tok = idx.read_index(i) as usize;
            if tok < vocab_size {
                for e in 0..embed_dim {
                    unsafe { *dst.add(tok * embed_dim + e) += *src.add(i * embed_dim + e); }
                }
            }
        }
    }

    let shape_ptr = checked_alloc(2 * std::mem::size_of::<i64>()) as *mut i64;
    unsafe {
        *shape_ptr = vocab_size as i64;
        *shape_ptr.add(1) = embed_dim as i64;
    }
    let strides_ptr = NslTensor::compute_strides(shape_ptr, 2);
    let result = Box::new(NslTensor::new(
        out_data as *mut c_void,
        shape_ptr,
        strides_ptr,
        2,
        out_len as i64,
        0,
        dtype,
        1,
        0,
    ));
    if grad_needs_free { nsl_tensor_free(grad_cpu); }
    if idx_needs_free { nsl_tensor_free(idx_cpu); }
    if weight_needs_free { nsl_tensor_free(weight_cpu); }
    nsl_tensor_free(grad_c);
    nsl_tensor_free(idx_c);
    nsl_tensor_free(weight_c);
    publish_cpu_result_to_device(result, out_device, "ad_embedding_backward")
}

/// The scatter reads one row of `grad` for each id, by position: `grad` must
/// hold that many values for the table's width. A table of another rank has
/// its own message.
fn require_embedding_grad(op: &str, grad: i64, indices: i64, weight: i64) {
    let weight = NslTensor::from_ptr_ref(weight);
    if weight.ndim != 2 {
        return;
    }
    // SAFETY: a 2-D tensor's header holds two dimensions.
    let width = unsafe { *weight.shape.add(1) };
    let (rows, ids) = (NslTensor::from_ptr_ref(grad).len, NslTensor::from_ptr_ref(indices).len);
    if ids.checked_mul(width) != Some(rows) {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!(
                "{op}: the gradient has {rows} elements, not a row of {width} for each of the {ids} ids"
            ),
        );
    }
}

// ---------------------------------------------------------------------------
// 5b'. nsl_embedding_backward_accum — the scatter-add straight into a buffer
// ---------------------------------------------------------------------------

/// Embedding backward accumulated in place: `acc[idx[i], :] += scale ·
/// grad[i, :]` for every position `i`, into `acc` — a weight-shaped
/// `[vocab, embed_dim]` f32 buffer that keeps what it held (a tied
/// embedding's gradient-accumulation buffer, `scale` the accumulation
/// window's `1 / N`). Nothing is allocated or zero-filled.
///
/// On the device, with the atomic scatter enabled, one kernel
/// (`nsl_embedding_bwd_acc_*`) adds the scaled rows. Every other case —
/// `--deterministic` (whose scatter is the per-output-row kernel),
/// `NSL_EMBEDDING_BWD_CPU=1`, a host buffer, an index dtype without a kernel
/// — computes the gradient with [`nsl_embedding_backward`] as before and
/// adds `scale ·` it into `acc` (`nsl_tensor_scalar_mul_add_inplace`), so
/// those routes keep their summation order and determinism.
///
/// `acc` must be a contiguous f32 tensor of shape `[vocab, embed_dim]` on
/// the gradient's device; anything else stops the program.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_embedding_backward_accum(
    acc_ptr: i64,
    grad_ptr: i64,
    indices_ptr: i64,
    scale: f64,
) {
    // OS4 TiedInt8 sparse CUB radix-sort scatter-accum directly into the
    // transient INT8/64 embed gradient buffer (0 f32 [V, D] allocation!).
    #[cfg(feature = "cuda")]
    if crate::cuda::os4_route::tied_int8_embed_sparse_accum(
        acc_ptr,
        indices_ptr,
        grad_ptr,
        scale as f32,
    ) {
        return;
    }
    // The scatter adds rows into the accumulator: a fresh one
    // (`crate::accum_fresh`) is zeroed first.
    crate::accum_fresh::materialize(acc_ptr);
    // An f16 or bf16 accumulator: added up in f32 and rounded once.
    if let Some(dtype) = halfprec::host_half(acc_ptr) {
        super::require_same_dtype("nsl_embedding_backward_accum", acc_ptr, grad_ptr);
        let wide = halfprec::unrecorded(|| halfprec::widen(acc_ptr));
        halfprec::with_f32([grad_ptr], |[grad]| {
            nsl_embedding_backward_accum(wide, grad, indices_ptr, scale);
            0
        });
        let rounded = halfprec::narrow(wide, dtype);
        super::nsl_tensor_copy_data(acc_ptr, rounded);
        nsl_tensor_free(rounded);
        return;
    }
    {
        let acc = NslTensor::from_ptr_ref(acc_ptr);
        let grad = NslTensor::from_ptr_ref(grad_ptr);
        let embed = if acc.ndim == 2 {
            unsafe { *acc.shape.add(1) }
        } else {
            -1
        };
        let grad_cols = if grad.ndim >= 1 {
            unsafe { *grad.shape.add(grad.ndim as usize - 1) }
        } else {
            -1
        };
        if acc.ndim != 2
            || acc.dtype != 1
            || !acc.is_contiguous()
            || acc.device != grad.device
            || embed != grad_cols
        {
            crate::fatal::die(
                crate::fatal::Fatal::ShapeMismatch,
                &format!(
                    "nsl_embedding_backward_accum: the accumulator must be a contiguous f32 \
                     [vocab, embed_dim] tensor on the gradient's device (got ndim {}, dtype {}, \
                     device {} for a gradient with {} columns on device {})",
                    acc.ndim, acc.dtype, acc.device, grad_cols, grad.device
                ),
            );
        }
    }
    require_embedding_grad("nsl_embedding_backward_accum", grad_ptr, indices_ptr, acc_ptr);
    #[cfg(feature = "cuda")]
    {
        static FORCE_CPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let force_cpu = *FORCE_CPU
            .get_or_init(|| std::env::var("NSL_EMBEDDING_BWD_CPU").ok().as_deref() == Some("1"));
        let acc = NslTensor::from_ptr_ref(acc_ptr);
        let grad_t = NslTensor::from_ptr_ref(grad_ptr);
        if !force_cpu
            && !crate::deterministic_ops::is_deterministic()
            && acc.device > 0
            && grad_t.dtype == 1
        {
            let grad_c = nsl_tensor_contiguous(grad_ptr);
            let idx_c = nsl_tensor_contiguous(indices_ptr);
            let idx_t = NslTensor::from_ptr_ref(idx_c);
            let idx_dev = if idx_t.device != acc.device {
                let up = nsl_tensor_to_device(idx_c, acc.device as i64);
                (up != 0).then_some(up)
            } else {
                None
            };
            let idx_eff = idx_dev.unwrap_or(idx_c);
            let done = NslTensor::from_ptr_ref(idx_eff).device == acc.device && {
                let vocab = unsafe { *acc.shape } as u64;
                let embed = unsafe { *acc.shape.add(1) } as u64;
                let seq = NslTensor::from_ptr_ref(idx_eff).len as u64;
                crate::cuda::gpu_embedding_backward_accum(
                    acc_ptr,
                    grad_c,
                    idx_eff,
                    scale as f32,
                    vocab,
                    embed,
                    seq,
                )
            };
            if let Some(up) = idx_dev {
                nsl_tensor_free(up);
            }
            nsl_tensor_free(grad_c);
            nsl_tensor_free(idx_c);
            if done {
                return;
            }
        }
    }
    // The materialising route: the gradient as `nsl_embedding_backward`
    // computes it (zero-filled, then the scatter), then `acc += scale · g`.
    let g = nsl_embedding_backward(grad_ptr, indices_ptr, acc_ptr);
    super::arithmetic::nsl_tensor_scalar_mul_add_inplace(acc_ptr, g, scale);
    nsl_tensor_free(g);
}

// ---------------------------------------------------------------------------
// 5c. nsl_cross_entropy_backward — CE gradient: (softmax(logits) - one_hot(targets)) / N
// ---------------------------------------------------------------------------

/// Compute the cross-entropy loss backward gradient w.r.t. logits.
///
/// `logits` shape: `[N, C]`
/// `targets` shape: `[N]` (integer class indices, with negative values ignored)
/// `grad_output` shape: scalar or `[1]`
///
/// Returns: `grad_output * (softmax(logits) - one_hot(targets)) / num_valid`
/// for valid targets, and zero rows for ignored targets (< 0).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cross_entropy_backward(
    grad_output_ptr: i64,
    logits_ptr: i64,
    targets_ptr: i64,
) -> i64 {
    if let Some(dtype) = halfprec::host_half(logits_ptr) {
        return halfprec::in_f32(dtype, [logits_ptr], |[logits]| {
            nsl_cross_entropy_backward(grad_output_ptr, logits, targets_ptr)
        });
    }
    let logits_c = nsl_tensor_contiguous(logits_ptr);
    let targets_c = nsl_tensor_contiguous(targets_ptr);
    let grad_out_c = nsl_tensor_contiguous(grad_output_ptr);
    // Fusion item 2: fully device-resident backward — no [N,C] host bounce,
    // no grad_output readback (loss epilogue stays cuda-graph-capturable).
    // f32-vs-f64 rounding differs from the CPU bounce at ~1e-6 relative;
    // NSL_GPU_CE_BACKWARD=0 restores the old path.
    #[cfg(feature = "cuda")]
    {
        static GPU_CE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *GPU_CE.get_or_init(|| {
            std::env::var("NSL_GPU_CE_BACKWARD").ok().as_deref() != Some("0")
        });
        let lg = NslTensor::from_ptr(logits_c);
        let tg = NslTensor::from_ptr(targets_c);
        // Review B1/B2/B3 admission tightening: 2-D only (the CPU arm's
        // shape[0]/shape[1] math diverges on 3-D — parity means matching
        // reachable behavior, not extending it); a device-resident
        // grad_output scalar must be f32 (anything else bounces so its real
        // value is honored, never silently 1.0); targets must cover rows.
        let go_hdr = NslTensor::from_ptr(grad_out_c);
        let go_ok = go_hdr.len != 1 || go_hdr.device == 0 || go_hdr.dtype == 1;
        let rows = if lg.ndim == 2 { unsafe { *lg.shape } } else { 0 };
        // Every condition that does NOT depend on where the targets live, so the
        // upload below is only paid for by calls that can actually use it. When
        // these fail the call declines regardless, and uploading first would put
        // an allocation, a blocking H2D copy and a free on the hottest path in
        // the step — including under `NSL_GPU_CE_BACKWARD=0`, whose whole point
        // is to take the old path.
        let targets_dtype_ok = tg.dtype == 1 || tg.dtype == crate::tensor::DTYPE_I32;
        let shape_ok = enabled
            && lg.device > 0
            && lg.dtype == 1
            && lg.ndim == 2
            && lg.len <= u32::MAX as i64
            && targets_dtype_ok
            && tg.len >= rows
            && go_ok;
        // Diagnostics are captured from the ORIGINAL targets header, before any
        // upload, because that is what the caller can act on ("your targets are
        // on the host") and because the uploaded copy is freed below — reading
        // its header in the warning was a use-after-free, and it could never
        // report the device mismatch it existed to explain since the rebound
        // header was device-resident by construction.
        let tg_device = tg.device;
        let tg_dtype = tg.dtype;
        let tg_len = tg.len;
        // Targets arrive from the DataLoader on the host while logits are already
        // on the device, which used to fail the same-device admission check and
        // send the ENTIRE [N, C] logits tensor to the host and back — 384 MB per
        // call at 1024x49152. Uploading the targets instead costs `rows`
        // elements, four kilobytes at the same shape.
        let targets_dev = if shape_ok && tg_device != lg.device {
            let up = nsl_tensor_to_device(targets_c, lg.device as i64);
            if up == 0 { None } else { Some(up) }
        } else {
            None
        };
        let targets_eff = targets_dev.unwrap_or(targets_c);
        let tg_eff = NslTensor::from_ptr(targets_eff);

        if shape_ok
            && tg_eff.device == lg.device
            && (tg_eff.dtype == 1 || tg_eff.dtype == crate::tensor::DTYPE_I32)
        {
            let out = crate::cuda::gpu_cross_entropy_backward_f32(
                logits_c, targets_eff, grad_out_c,
            );
            if let Some(up) = targets_dev {
                nsl_tensor_free(up);
            }
            nsl_tensor_free(logits_c);
            nsl_tensor_free(targets_c);
            nsl_tensor_free(grad_out_c);
            return out;
        }
        if let Some(up) = targets_dev {
            nsl_tensor_free(up);
        }
        // A silent decline here costs the whole [N, C] logits tensor across PCIe
        // twice plus a host softmax over N*C elements — at 1024x49152 that is
        // 192 MB each way and 50M host exp() calls, the single largest cost in a
        // training step. Say why, once, rather than quietly bouncing.
        if enabled && lg.device > 0 {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let mut why: Vec<String> = Vec::new();
                if lg.dtype != 1 {
                    why.push(format!("logits dtype {} != f32", lg.dtype));
                }
                if lg.ndim != 2 {
                    why.push(format!("logits ndim {} != 2", lg.ndim));
                }
                if lg.len > u32::MAX as i64 {
                    why.push(format!("logits len {} exceeds u32", lg.len));
                }
                if tg_device != lg.device {
                    // Reached only when the upload was attempted and failed, or
                    // was skipped because another condition already declined.
                    why.push(format!(
                        "targets on device {} but logits on device {} (upload {})",
                        tg_device,
                        lg.device,
                        if targets_dev.is_some() { "succeeded" } else { "not made" }
                    ));
                }
                if tg_dtype != 1 && tg_dtype != crate::tensor::DTYPE_I32 {
                    why.push(format!("targets dtype {} is neither f32 nor i32", tg_dtype));
                }
                if tg_len < rows {
                    why.push(format!("targets len {} < rows {}", tg_len, rows));
                }
                if !go_ok {
                    why.push(format!(
                        "device grad_output scalar has dtype {} != f32",
                        go_hdr.dtype
                    ));
                }
                crate::nsl_log!(WARN, "nsl", 
                    "[nsl] warning: GPU cross-entropy backward declined, falling back to the \
                     host path ({} MB of PCIe traffic per call). Reason(s): {}",
                    (lg.len * 4 * 2) / (1024 * 1024),
                    if why.is_empty() { "unknown".to_string() } else { why.join("; ") }
                );
            }
        }
    }
    let out_device = NslTensor::from_ptr(logits_c).device;
    let (logits_cpu, logits_needs_free) = if NslTensor::from_ptr(logits_c).device > 0 {
        (nsl_tensor_to_device(logits_c, 0), true)
    } else {
        (logits_c, false)
    };
    let (targets_cpu, targets_needs_free) = if NslTensor::from_ptr(targets_c).device > 0 {
        (nsl_tensor_to_device(targets_c, 0), true)
    } else {
        (targets_c, false)
    };
    let (grad_out_cpu, grad_out_needs_free) = if NslTensor::from_ptr(grad_out_c).device > 0 {
        (nsl_tensor_to_device(grad_out_c, 0), true)
    } else {
        (grad_out_c, false)
    };
    let logits = NslTensor::from_ptr(logits_cpu);
    let targets = NslTensor::from_ptr(targets_cpu);
    let grad_out = NslTensor::from_ptr(grad_out_cpu);

    if logits.ndim < 2 {
        crate::nsl_log!(ERROR, "nsl", "nsl: cross_entropy_backward requires 2D logits, got {}D", logits.ndim);
        std::process::abort();
    }

    let n = unsafe { *logits.shape } as usize; // batch size
    let c = unsafe { *logits.shape.add(1) } as usize; // num classes
    let dtype = logits.dtype;

    let target_of: Vec<i64> = (0..n).map(|i| targets.read_index(i)).collect();
    let num_valid = target_of.iter().filter(|&&t| t >= 0).count();
    let denom = num_valid.max(1) as f64;

    // Softmax along the last dim, then subtract 1.0 at the target positions.
    let elem_size = if dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let out_data = checked_alloc(n * c * elem_size);

    // Get grad_output scalar
    let go = if grad_out.len == 1 {
        match grad_out.dtype {
            1 => (unsafe { *grad_out.data_f32() }) as f64,
            crate::tensor::DTYPE_I32 => unsafe { *(grad_out.data as *const i32) as f64 },
            // f64, and an f16 or bf16 loss's scalar.
            _ => grad_out.read_scalar_as_f64(0),
        }
    } else {
        1.0
    };

    let rows = CrossEntropyRows { targets: &target_of, scale: go / denom };
    if dtype == 1 {
        let src = [logits.data_f32() as *const f32];
        // SAFETY: the logits are contiguous and hold at least `n` rows of `c`,
        // and `out_data` is a new buffer of that size.
        unsafe { vmath::apply_to_slices(src, out_data as *mut f32, [n, c, 1], 3, rows) };
    } else {
        let src = [logits.data_f64() as *const f64];
        // SAFETY: as above.
        unsafe { vmath::apply_to_slices(src, out_data as *mut f64, [n, c, 1], 12, rows) };
    }

    let shape_ptr = checked_alloc(2 * std::mem::size_of::<i64>()) as *mut i64;
    unsafe {
        *shape_ptr = n as i64;
        *shape_ptr.add(1) = c as i64;
    }
    let strides_ptr = NslTensor::compute_strides(shape_ptr, 2);
    let result = Box::new(NslTensor::new(
        out_data as *mut c_void,
        shape_ptr,
        strides_ptr,
        2,
        (n * c) as i64,
        0,
        dtype,
        1,
        0,
    ));
    if logits_needs_free { nsl_tensor_free(logits_cpu); }
    if targets_needs_free { nsl_tensor_free(targets_cpu); }
    if grad_out_needs_free { nsl_tensor_free(grad_out_cpu); }
    nsl_tensor_free(logits_c);
    nsl_tensor_free(targets_c);
    nsl_tensor_free(grad_out_c);
    publish_cpu_result_to_device(result, out_device, "ad_cross_entropy_backward")
}

/// The host rows of `nsl_cross_entropy_backward`: `(softmax(row) - one_hot) *
/// scale`, and zeros for a row whose target is negative. A target of `C` or
/// more has no position to subtract at.
#[derive(Clone, Copy)]
struct CrossEntropyRows<'a> {
    targets: &'a [i64],
    scale: f64,
}

macro_rules! cross_entropy_rows {
    ($t:ty) => {
        impl SliceOp<$t, 1> for CrossEntropyRows<'_> {
            #[inline(always)]
            fn apply<'d>(
                self,
                row: usize,
                logits: [&[$t]; 1],
                out: &'d mut [MaybeUninit<$t>],
            ) -> &'d mut [$t] {
                let Ok(target) = usize::try_from(self.targets[row]) else {
                    return vmath::fill(out, |_| 0.0);
                };
                let scale = self.scale as $t;
                let out = vmath::Softmax.apply(row, logits, out);
                let at_target = out.get(target).map(|&p| (p - 1.0) * scale);
                for v in out.iter_mut() {
                    *v *= scale;
                }
                if let Some(v) = at_target {
                    out[target] = v;
                }
                out
            }
        }
    };
}
cross_entropy_rows!(f32);
cross_entropy_rows!(f64);

// ---------------------------------------------------------------------------
// 5d. nsl_mse_backward — MSE gradient: grad_output * 2 * (pred - target) / N
// ---------------------------------------------------------------------------

/// The scalar upstream adjoint of a loss, read on the host.
///
/// `mse_loss` and `l1_loss` return a scalar, so their `grad_output` is a
/// 0-dim / 1-element tensor. Its value is folded into a `mul_scalar` factor
/// rather than multiplied in as a tensor.
fn scalar_grad_output(grad_output_ptr: i64, who: &str) -> f64 {
    let grad_out_cpu = if NslTensor::from_ptr_ref(grad_output_ptr).device > 0 {
        nsl_tensor_to_device(grad_output_ptr, 0)
    } else {
        grad_output_ptr
    };
    let go = NslTensor::from_ptr_ref(grad_out_cpu);
    let go_scalar = if go.len == 1 {
        go.read_scalar_as_f64(0)
    } else {
        // Non-scalar grad_output is not expected for a scalar loss; log and
        // fall back to 1.0 rather than corrupting the gradient silently.
        crate::nsl_log!(WARN, "nsl", "nsl: {who} expected a scalar grad_output, got len={}; defaulting multiplier to 1.0",
            go.len
        );
        1.0
    };
    if grad_out_cpu != grad_output_ptr {
        nsl_tensor_free(grad_out_cpu);
    }
    go_scalar
}

/// Compute the MSE loss backward gradient w.r.t. the difference
/// `pred - target`, in the BROADCAST shape of the two.
///
/// Forward:  `loss = mean((pred - target)^2)`, a scalar over all
///           `N = numel(broadcast(pred, target))` elements.
/// Backward: `d(loss)/d(diff_i) = (2/N) * diff_i * grad_output`
///
/// `N` is the element count of the difference, not of `pred`: with
/// `pred: [3]` and `target: [2, 3]` the mean is over six elements. The
/// result has the broadcast shape; the caller sums it down to the shape of
/// whichever operand it differentiates (`reduce_to_shape`), negating it for
/// `target`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_mse_backward(
    grad_output_ptr: i64,
    pred_ptr: i64,
    target_ptr: i64,
) -> i64 {
    if let Some(dtype) = halfprec::all_half([pred_ptr, target_ptr]) {
        return halfprec::in_f32(dtype, [pred_ptr, target_ptr], |[p, t]| {
            nsl_mse_backward(grad_output_ptr, p, t)
        });
    }
    let diff = super::arithmetic::nsl_tensor_sub(pred_ptr, target_ptr, 0);
    let n = NslTensor::from_ptr_ref(diff).len;
    if n <= 0 {
        return diff;
    }
    let go_scalar = scalar_grad_output(grad_output_ptr, "nsl_mse_backward");
    let factor = (2.0_f64 * go_scalar) / n as f64;
    super::arithmetic::nsl_tensor_mul_scalar(diff, factor, super::fbip_flags::RELINQUISH_A)
}

// ---------------------------------------------------------------------------
// 5e. nsl_l1_backward — L1 gradient: grad_output * sign(pred - target) / N
// ---------------------------------------------------------------------------

/// Compute the L1 loss backward gradient w.r.t. the difference
/// `pred - target`, in the BROADCAST shape of the two.
///
/// Forward:  `loss = mean(|pred - target|)`, a scalar over all
///           `N = numel(broadcast(pred, target))` elements.
/// Backward: `d(loss)/d(diff_i) = (1/N) * sign(diff_i) * grad_output`
///
/// The difference is formed with `nsl_tensor_sub`, so the operands broadcast
/// exactly as they do in the forward. (This used to walk `pred` and `target`
/// with one index up to `numel(pred)`, which read past the end of a smaller
/// `target` and divided by the wrong `N` whenever the shapes differed.) The
/// caller sums the result down to the operand it differentiates.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_l1_backward(
    grad_output_ptr: i64,
    pred_ptr: i64,
    target_ptr: i64,
) -> i64 {
    if let Some(dtype) = halfprec::all_half([pred_ptr, target_ptr]) {
        return halfprec::in_f32(dtype, [pred_ptr, target_ptr], |[p, t]| {
            nsl_l1_backward(grad_output_ptr, p, t)
        });
    }
    let diff = super::arithmetic::nsl_tensor_sub(pred_ptr, target_ptr, 0);
    let n = NslTensor::from_ptr_ref(diff).len;
    if n <= 0 {
        return diff;
    }
    let go_scalar = scalar_grad_output(grad_output_ptr, "nsl_l1_backward");
    let factor = go_scalar / n as f64;
    let sign = super::activation::abs_slope(diff);
    nsl_tensor_free(diff);
    super::arithmetic::nsl_tensor_mul_scalar(sign, factor, super::fbip_flags::RELINQUISH_A)
}

// ---------------------------------------------------------------------------
// 6. nsl_tensor_logsoftmax — numerically-stable log-softmax along `dim`
// ---------------------------------------------------------------------------

/// Compute `log(softmax(x, dim))` using the log-sum-exp trick for stability.
///
/// `result[i] = x[i] - logsumexp(x, dim)`
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_logsoftmax(tensor_ptr: i64, dim: i64) -> i64 {
    if super::int_ops::host_int(tensor_ptr) {
        super::int_ops::refuse("log_softmax", tensor_ptr);
    }
    // GPU dispatch: native GPU log_softmax kernel (last dim) or CPU-redirect (other dims)
    {
        let tensor = NslTensor::from_ptr(tensor_ptr);
        if tensor.device > 0 {
            let ndim = tensor.ndim;
            let d = if dim < 0 { ndim + dim } else { dim };
            // Native GPU kernel for last-dim log_softmax (the common case)
            if d == ndim - 1 {
                #[cfg(feature = "cuda")]
                {
                    let c_ptr = nsl_tensor_contiguous(tensor_ptr);
                    let result = crate::cuda::gpu_log_softmax_f32(c_ptr);
                    nsl_tensor_free(c_ptr);
                    if autodiff::is_recording() {
                        NslTensor::from_ptr(result).refcount.fetch_add(1, Ordering::SeqCst);
                        autodiff::maybe_record(autodiff::TapeOp::LogSoftmax {
                            a: tensor_ptr, out: result, saved_out: result, dim,
                        });
                    }
                    return result;
                }
            }
            // Non-last-dim: CPU redirect
            let was_recording = autodiff::is_recording();
            let gpu_result = {
                // Pause the tape across the redirect — the recursive CPU call
                // would otherwise record a second (garbage) node over the
                // transfer temps AND bump a saved ref on the CPU result that
                // nothing releases.
                let _pause = autodiff::TapePause::new();
                let cpu_t = nsl_tensor_to_device(tensor_ptr, 0);
                let result = nsl_tensor_logsoftmax(cpu_t, dim);
                let gpu_result = nsl_tensor_to_device(result, tensor.device as i64);
                nsl_tensor_free(cpu_t);
                nsl_tensor_free(result);
                gpu_result
            };
            if was_recording {
                NslTensor::from_ptr(gpu_result).refcount.fetch_add(1, Ordering::SeqCst);
                autodiff::maybe_record(autodiff::TapeOp::LogSoftmax {
                    a: tensor_ptr, out: gpu_result, saved_out: gpu_result, dim,
                });
            }
            return gpu_result;
        }
    }
    if let Some(dtype) = halfprec::host_half(tensor_ptr) {
        let out = halfprec::in_f32(dtype, [tensor_ptr], |[x]| nsl_tensor_logsoftmax(x, dim));
        record_log_softmax(tensor_ptr, out, dim);
        return out;
    }
    let a_c = nsl_tensor_contiguous(tensor_ptr);
    let a = NslTensor::from_ptr(a_c);
    let len = a.len as usize;
    let ndim = a.ndim as usize;

    // Normalise dim
    let d = if dim < 0 { (ndim as i64 + dim) as usize } else { dim as usize };
    if d >= ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: logsoftmax: dim {} out of range for {}D tensor", dim, ndim);
        std::process::abort();
    }

    let extents = vmath::axis_extents(&crate::cpu::get_shape_vec(a), d);
    let dtype = a.dtype;
    let shape = NslTensor::copy_shape(a.shape, a.ndim);
    let strides = NslTensor::compute_strides(shape, a.ndim);

    macro_rules! log_softmax_host {
        ($t:ty, $src:expr, $ns:expr) => {{
            let src = [$src as *const $t];
            let dst = checked_alloc(len * std::mem::size_of::<$t>()) as *mut $t;
            // SAFETY: the extents are those of the row-major `a_c`, and `dst`
            // is new.
            unsafe { vmath::apply_to_slices(src, dst, extents, $ns, vmath::LogSoftmax) };
            dst as *mut c_void
        }};
    }
    let data = if dtype == 1 {
        log_softmax_host!(f32, a.data_f32(), 2)
    } else {
        log_softmax_host!(f64, a.data_f64(), 10)
    };

    let result = Box::new(NslTensor::new(data, shape, strides, a.ndim, a.len, a.device, dtype, 1, 0));
    let out = NslTensor::publish(result);
    nsl_tensor_free(a_c);
    record_log_softmax(tensor_ptr, out, dim);
    out
}

/// Tape record of a host log-softmax.
fn record_log_softmax(tensor_ptr: i64, out: i64, dim: i64) {
    if autodiff::is_recording() {
        NslTensor::from_ptr(out).refcount.fetch_add(1, Ordering::SeqCst);
        autodiff::maybe_record(autodiff::TapeOp::LogSoftmax {
            a: tensor_ptr, out, saved_out: out, dim,
        });
    }
}

// ---------------------------------------------------------------------------
// 7. nsl_tensor_repeat — spatial repeat for avgpool backward
// ---------------------------------------------------------------------------

/// Upsample by repeating each spatial element `kernel × kernel` times along
/// the last two dimensions.
///
/// For a `[N, C, H, W]` tensor, output shape is `[N, C, H*kernel, W*kernel]`.
/// For lower-rank tensors the last two dims are used similarly.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_repeat(tensor_ptr: i64, kernel: i64) -> i64 {
    autodiff::refuse_without_backward_rule(tensor_ptr, "nsl_tensor_repeat");
    if let Some(dtype) = halfprec::host_half(tensor_ptr) {
        return halfprec::in_f32(dtype, [tensor_ptr], |[x]| nsl_tensor_repeat(x, kernel));
    }
    let (t_contig, t_cpu, source_device) = prepare_cpu_input(tensor_ptr);
    let tensor = NslTensor::from_ptr(t_cpu);
    let ndim = tensor.ndim as usize;
    let k = kernel as usize;

    if ndim < 2 {
        crate::nsl_log!(ERROR, "nsl", "nsl: tensor_repeat requires at least 2 dimensions");
        std::process::abort();
    }

    let in_shape: Vec<i64> = (0..ndim).map(|i| unsafe { *tensor.shape.add(i) }).collect();
    let mut out_shape = in_shape.clone();
    out_shape[ndim - 2] *= kernel;
    out_shape[ndim - 1] *= kernel;

    let out_len: usize = out_shape.iter().map(|&s| s as usize).product();
    let dtype = tensor.dtype;
    let elem_size = if dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let out_data = checked_alloc(out_len * elem_size);

    // Precompute number of "outer" elements (everything except last 2 dims)
    let outer: usize = in_shape[..ndim - 2].iter().map(|&s| s as usize).product();
    let in_h = in_shape[ndim - 2] as usize;
    let in_w = in_shape[ndim - 1] as usize;
    let out_h = out_shape[ndim - 2] as usize;
    let out_w = out_shape[ndim - 1] as usize;

    if dtype == 1 {
        let src = tensor.data as *const f32;
        let dst = out_data as *mut f32;
        for n in 0..outer {
            for ih in 0..in_h {
                for iw in 0..in_w {
                    let src_val = unsafe { *src.add(n * in_h * in_w + ih * in_w + iw) };
                    for ri in 0..k {
                        for rj in 0..k {
                            let oh = ih * k + ri;
                            let ow = iw * k + rj;
                            unsafe { *dst.add(n * out_h * out_w + oh * out_w + ow) = src_val };
                        }
                    }
                }
            }
        }
    } else {
        let src = tensor.data as *const f64;
        let dst = out_data as *mut f64;
        for n in 0..outer {
            for ih in 0..in_h {
                for iw in 0..in_w {
                    let src_val = unsafe { *src.add(n * in_h * in_w + ih * in_w + iw) };
                    for ri in 0..k {
                        for rj in 0..k {
                            let oh = ih * k + ri;
                            let ow = iw * k + rj;
                            unsafe { *dst.add(n * out_h * out_w + oh * out_w + ow) = src_val };
                        }
                    }
                }
            }
        }
    }

    let shape_ptr = checked_alloc(ndim * std::mem::size_of::<i64>()) as *mut i64;
    for (i, &s) in out_shape.iter().enumerate() {
        unsafe { *shape_ptr.add(i) = s };
    }
    let strides_ptr = NslTensor::compute_strides(shape_ptr, ndim as i64);

    let result = Box::new(NslTensor::new(
        out_data as *mut c_void,
        shape_ptr,
        strides_ptr,
        ndim as i64,
        out_len as i64,
        0,
        dtype,
        1,
        0,
    ));
    release_cpu_input(t_contig, t_cpu);
    publish_cpu_result_to_device(result, source_device, "ad_repeat")
}

// ---------------------------------------------------------------------------
// 8. nsl_tensor_rope_inverse — inverse RoPE rotation (negate angles)
// ---------------------------------------------------------------------------

/// Apply an inverse RoPE rotation by negating the rotation angles.
///
/// Standard RoPE applies:
///   `y = x * cos(θ) + rotate_half(x) * sin(θ)`
///
/// The inverse simply uses `−sin(θ)`:
///   `x = y * cos(θ) + rotate_half(y) * (−sin(θ))`
///
/// In practice this amounts to applying `rotate_half` with the *negative*
/// of the second half of the last dimension, i.e. swapping and negating the
/// same pair that `rotate_half` operates on — but applied with flipped sign
/// to the original.
///
/// For the source-AD backward pass the simplest correct implementation is to
/// call `rotate_half` on the tensor with the rotation applied in the opposite
/// direction.  Since `rotate_half` permutes `[−x2, x1]`, the inverse of
/// `rotate_half` (= unrotate) is `rotate_half` applied twice (it is its own
/// inverse modulo sign): `inv = rotate_half(−rotate_half(t))`.  However the
/// most numerically sensible implementation for the backward is just to negate
/// the odd-indexed half of the last dim (which reverses the cross-term),
/// exactly mirroring what PyTorch does for `apply_rotary_pos_emb` backward.
///
/// Implementation: for every chunk of `last_dim` elements:
///   `out[0..half]    = t[0..half]`
///   `out[half..last] = −t[half..last]`
///
/// This negates the second half, reversing the rotational encoding effect
/// without re-applying the cos/sin (the caller handles that).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_rope_inverse(tensor_ptr: i64, dim: i64) -> i64 {
    if let Some(dtype) = halfprec::host_half(tensor_ptr) {
        return halfprec::in_f32(dtype, [tensor_ptr], |[x]| nsl_tensor_rope_inverse(x, dim));
    }
    let _ = dim; // dim is reserved; currently always operates on the last dim
    let t_c = nsl_tensor_contiguous(tensor_ptr);
    let source_device = NslTensor::from_ptr(t_c).device;
    let t_cpu = if source_device > 0 {
        super::nsl_tensor_to_device(t_c, 0)
    } else {
        t_c
    };
    let tensor = NslTensor::from_ptr(t_cpu);
    let ndim = tensor.ndim as usize;

    if ndim == 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: rope_inverse requires at least 1 dimension");
        std::process::abort();
    }

    let last_dim = unsafe { *tensor.shape.add(ndim - 1) } as usize;
    #[allow(clippy::manual_is_multiple_of)]
    if last_dim % 2 != 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: rope_inverse requires even last dimension, got {}", last_dim);
        std::process::abort();
    }
    let half = last_dim / 2;
    let total = tensor.len as usize;
    let num_chunks = total / last_dim;
    let dtype = tensor.dtype;

    let shape = NslTensor::copy_shape(tensor.shape, tensor.ndim);
    let strides = NslTensor::compute_strides(shape, tensor.ndim);

    let data: *mut c_void = if dtype == 1 {
        let buf = checked_alloc(total * std::mem::size_of::<f32>()) as *mut f32;
        let src = tensor.data_f32();
        for chunk in 0..num_chunks {
            let base = chunk * last_dim;
            for i in 0..half {
                // first half: unchanged
                unsafe { *buf.add(base + i) = *src.add(base + i) };
                // second half: negated
                unsafe { *buf.add(base + half + i) = -(*src.add(base + half + i)) };
            }
        }
        buf as *mut c_void
    } else {
        let buf = checked_alloc(total * std::mem::size_of::<f64>()) as *mut f64;
        let src = tensor.data_f64();
        for chunk in 0..num_chunks {
            let base = chunk * last_dim;
            for i in 0..half {
                unsafe { *buf.add(base + i) = *src.add(base + i) };
                unsafe { *buf.add(base + half + i) = -(*src.add(base + half + i)) };
            }
        }
        buf as *mut c_void
    };

    let result = Box::new(NslTensor::new(
        data,
        shape,
        strides,
        tensor.ndim,
        tensor.len,
        0,
        dtype,
        1,
        0,
    ));
    if t_cpu != t_c {
        nsl_tensor_free(t_cpu);
    }
    nsl_tensor_free(t_c);
    publish_cpu_result_to_device(result, source_device, "ad_rope_inverse")
}

// ---------------------------------------------------------------------------
// 9. nsl_tensor_batchnorm — batch normalization (normalizes over dim 0)
// ---------------------------------------------------------------------------

/// BatchNorm: normalize over the batch dimension (dim=0).
/// `input` shape [B, C, ...], `gamma` shape [C], `beta` shape [C].
/// For each channel c: out[:, c, ...] = gamma[c] * (x[:, c, ...] - mean_c) / sqrt(var_c + eps) + beta[c]
/// where mean_c and var_c are computed over the batch dimension.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_batchnorm(
    input_ptr: i64, gamma_ptr: i64, beta_ptr: i64, eps: f64, _training: i64,
) -> i64 {
    if let Some(dtype) = halfprec::host_half(input_ptr) {
        super::require_same_dtype("nsl_tensor_batchnorm", input_ptr, gamma_ptr);
        super::require_same_dtype("nsl_tensor_batchnorm", input_ptr, beta_ptr);
        return halfprec::in_f32(dtype, [input_ptr, gamma_ptr, beta_ptr], |[x, gamma, beta]| {
            nsl_tensor_batchnorm(x, gamma, beta, eps, _training)
        });
    }
    super::require_float_input("batch_norm", input_ptr);
    super::require_same_dtype("nsl_tensor_batchnorm", input_ptr, gamma_ptr);
    super::require_same_dtype("nsl_tensor_batchnorm", input_ptr, beta_ptr);
    // batch_size = shape[0], channels = shape[1], spatial = product of shape[2..]
    let shape_in = super::get_shape_vec(NslTensor::from_ptr_ref(input_ptr));
    let [batch, channels, rest @ ..] = shape_in.as_slice() else {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!("nsl: batch_norm needs an input of at least 2 dimensions (got shape {shape_in:?})"),
        );
    };
    super::require_param_len("batch_norm", "weight", gamma_ptr, *channels);
    super::require_param_len("batch_norm", "bias", beta_ptr, *channels);
    let (batch, channels) = (*batch as usize, *channels as usize);
    let spatial: usize = rest.iter().map(|&d| d as usize).product::<usize>().max(1);

    // All three are read linearly: a view is copied first.
    let t_c = nsl_tensor_contiguous(input_ptr);
    let g_c = nsl_tensor_contiguous(gamma_ptr);
    let b_c = nsl_tensor_contiguous(beta_ptr);
    let inp = NslTensor::from_ptr(t_c);
    let g = NslTensor::from_ptr(g_c);
    let b = NslTensor::from_ptr(b_c);

    let len = inp.len as usize;
    let dtype = inp.dtype;

    let elem_size = if dtype == 1 { 4 } else { 8 };
    let out_data = checked_alloc(len * elem_size);

    if dtype == 1 {
        let src = inp.data as *const f32;
        let dst = out_data as *mut f32;
        let gamma_data = g.data as *const f32;
        let beta_data = b.data as *const f32;
        let eps_f = eps as f32;

        for c in 0..channels {
            // Compute mean and variance over batch and spatial dims
            let mut sum = 0.0_f32;
            let count = (batch * spatial) as f32;
            for n in 0..batch {
                for s in 0..spatial {
                    let idx = n * channels * spatial + c * spatial + s;
                    sum += unsafe { *src.add(idx) };
                }
            }
            let mean = sum / count;

            let mut var_sum = 0.0_f32;
            for n in 0..batch {
                for s in 0..spatial {
                    let idx = n * channels * spatial + c * spatial + s;
                    let diff = unsafe { *src.add(idx) } - mean;
                    var_sum += diff * diff;
                }
            }
            let var = var_sum / count;
            let rstd = 1.0 / (var + eps_f).sqrt();

            let gc = unsafe { *gamma_data.add(c) };
            let bc = unsafe { *beta_data.add(c) };

            for n in 0..batch {
                for s in 0..spatial {
                    let idx = n * channels * spatial + c * spatial + s;
                    let x = unsafe { *src.add(idx) };
                    unsafe { *dst.add(idx) = gc * (x - mean) * rstd + bc };
                }
            }
        }
    } else {
        let src = inp.data as *const f64;
        let dst = out_data as *mut f64;
        let gamma_data = g.data as *const f64;
        let beta_data = b.data as *const f64;

        for c in 0..channels {
            let mut sum = 0.0_f64;
            let count = (batch * spatial) as f64;
            for n in 0..batch {
                for s in 0..spatial {
                    let idx = n * channels * spatial + c * spatial + s;
                    sum += unsafe { *src.add(idx) };
                }
            }
            let mean = sum / count;

            let mut var_sum = 0.0_f64;
            for n in 0..batch {
                for s in 0..spatial {
                    let idx = n * channels * spatial + c * spatial + s;
                    let diff = unsafe { *src.add(idx) } - mean;
                    var_sum += diff * diff;
                }
            }
            let var = var_sum / count;
            let rstd = 1.0 / (var + eps).sqrt();

            let gc = unsafe { *gamma_data.add(c) };
            let bc = unsafe { *beta_data.add(c) };

            for n in 0..batch {
                for s in 0..spatial {
                    let idx = n * channels * spatial + c * spatial + s;
                    let x = unsafe { *src.add(idx) };
                    unsafe { *dst.add(idx) = gc * (x - mean) * rstd + bc };
                }
            }
        }
    }

    let shape = NslTensor::copy_shape(inp.shape, inp.ndim);
    let strides = NslTensor::compute_strides(shape, inp.ndim);
    let result = Box::new(NslTensor::new(
        out_data as *mut c_void, shape, strides, inp.ndim, len as i64, 0, dtype, 1, 0,
    ));
    let out = NslTensor::publish(result);
    nsl_tensor_free(t_c);
    nsl_tensor_free(g_c);
    nsl_tensor_free(b_c);
    out
}

// ---------------------------------------------------------------------------
// 10. nsl_tensor_avgpool2d — average pooling
// ---------------------------------------------------------------------------

/// AvgPool2d: average pooling over the last 2 spatial dimensions.
/// Input shape: [B, C, H, W]. Output shape: [B, C, H/kernel, W/kernel].
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_avgpool2d(
    input_ptr: i64, kernel_h: i64, kernel_w: i64, stride: i64, padding: i64,
) -> i64 {
    if let Some(dtype) = halfprec::host_half(input_ptr) {
        return halfprec::in_f32(dtype, [input_ptr], |[x]| {
            nsl_tensor_avgpool2d(x, kernel_h, kernel_w, stride, padding)
        });
    }
    let t_c = nsl_tensor_contiguous(input_ptr);
    let inp = NslTensor::from_ptr(t_c);
    let ndim = inp.ndim as usize;
    let dtype = inp.dtype;
    let elem_size = match dtype {
        DTYPE_F32 => 4,
        DTYPE_F64 => 8,
        other => crate::fatal::unsupported_dtype("nsl_tensor_avgpool2d", other),
    };
    let shape_slice = unsafe { std::slice::from_raw_parts(inp.shape, ndim) };

    let kh = kernel_h as usize;
    let kw = kernel_w as usize;
    let s = stride as usize;
    let p = padding as usize;
    if kernel_h <= 0 || kernel_w <= 0 || stride <= 0 || padding < 0 || ndim < 2 {
        crate::nsl_log!(ERROR, "nsl", "nsl: avgpool2d needs a tensor of at least 2 dimensions, a kernel of at least \
             1 by 1, a stride of at least 1 and a padding of at least 0 (got {ndim}-D, kernel {kernel_h} by {kernel_w}, \
             stride {stride}, padding {padding})");
        std::process::abort();
    }

    // Assume NCHW layout: [..., H, W]
    let h_in = shape_slice[ndim - 2] as usize;
    let w_in = shape_slice[ndim - 1] as usize;
    let (Some(h_out), Some(w_out)) =
        (crate::conv::output_size(h_in, kh, s, p), crate::conv::output_size(w_in, kw, s, p))
    else {
        crate::nsl_log!(ERROR, "nsl", "nsl: avgpool2d kernel larger than padded input");
        std::process::abort();
    };

    // Outer dims = product of all dims except last 2
    let outer: usize = shape_slice[..ndim - 2].iter().map(|&d| d as usize).product();
    let total_out = outer * h_out * w_out;

    let out_data = checked_alloc_zeroed(total_out * elem_size);
    let window = crate::conv::Window {
        planes: outer, h: h_in, w: w_in, kh, kw, sh: s, sw: s, ph: p, pw: p, ho: h_out, wo: w_out,
    };
    // SAFETY: a row-major host `[outer, h_in, w_in]`, and room for the result.
    unsafe {
        if dtype == DTYPE_F32 {
            crate::conv::avgpool2d::<f32>(&window, inp.data.cast(), out_data.cast());
        } else {
            crate::conv::avgpool2d::<f64>(&window, inp.data.cast(), out_data.cast());
        }
    }

    // Build output shape: replace last 2 dims with h_out, w_out
    let out_shape = checked_alloc(ndim * std::mem::size_of::<i64>()) as *mut i64;
    #[allow(clippy::needless_range_loop)]
    for i in 0..ndim - 2 {
        unsafe { *out_shape.add(i) = shape_slice[i] };
    }
    unsafe { *out_shape.add(ndim - 2) = h_out as i64 };
    unsafe { *out_shape.add(ndim - 1) = w_out as i64 };
    let out_strides = NslTensor::compute_strides(out_shape, ndim as i64);
    let result = Box::new(NslTensor::new(
        out_data as *mut c_void, out_shape, out_strides, ndim as i64, total_out as i64, 0, dtype, 1, 0,
    ));
    let out = NslTensor::publish(result);
    nsl_tensor_free(t_c);
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::creation::tensor_from_shape_list;
    use crate::list::{nsl_list_new, nsl_list_push};
    use crate::cpu::create_tensor_with_shape_rs_dtype;
    #[cfg(feature = "cuda")]
    use crate::tensor::nsl_tensor_to_device;

    // Helper: create a 1D f32 tensor from a slice of values
    fn make_1d_f32(vals: &[f32]) -> i64 {
        let shape_list = nsl_list_new();
        nsl_list_push(shape_list, vals.len() as i64);
        let ptr = tensor_from_shape_list(shape_list, 0.0);
        let t = NslTensor::from_ptr(ptr);
        for (i, &v) in vals.iter().enumerate() {
            unsafe { *t.data_f32().add(i) = v };
        }
        ptr
    }

    // Helper: read a 1D f32 tensor into a Vec
    fn read_1d_f32(ptr: i64) -> Vec<f32> {
        let t = NslTensor::from_ptr(ptr);
        (0..t.len as usize).map(|i| unsafe { *t.data_f32().add(i) }).collect()
    }

    // Helper: create a 2D f32 tensor (row-major) from a flat slice.
    #[cfg(feature = "cuda")]
    fn make_2d_f32(rows: usize, cols: usize, vals: &[f32]) -> i64 {
        let shape_list = nsl_list_new();
        nsl_list_push(shape_list, rows as i64);
        nsl_list_push(shape_list, cols as i64);
        let ptr = tensor_from_shape_list(shape_list, 0.0);
        let t = NslTensor::from_ptr(ptr);
        for (i, &v) in vals.iter().enumerate() {
            unsafe { *t.data_f32().add(i) = v };
        }
        ptr
    }

    /// A2 / M46: the deterministic GPU embedding backward must be (a) bit-exact
    /// with the CPU reference summation order, and (b) run-to-run identical.
    /// The atomicAdd default computes the same sum, so it matches within f32
    /// tolerance. Indices carry duplicates so multiple positions land on one
    /// row — the accumulation the atomicAdd path orders nondeterministically.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU: requires CUDA device"]
    fn embedding_backward_deterministic_gpu_matches_cpu_and_is_stable() {
        if crate::nsl_cuda_init() != 0 {
            return;
        }
        let seq = 6usize;
        let embed = 4usize;
        let vocab = 3usize;
        let idx_vals = [0.0f32, 1.0, 0.0, 2.0, 1.0, 0.0]; // row 0 x3, row 1 x2, row 2 x1
        let grad_vals: Vec<f32> = (0..seq * embed).map(|k| (k as f32) * 0.5 - 3.0).collect();

        // CPU reference: dW[v,e] = sum_{i: idx[i]==v} grad[i,e] in position order.
        let mut expected = vec![0.0f32; vocab * embed];
        for i in 0..seq {
            let v = idx_vals[i] as usize;
            for e in 0..embed {
                expected[v * embed + e] += grad_vals[i * embed + e];
            }
        }

        let run = |deterministic: bool| -> Vec<f32> {
            crate::deterministic_ops::nsl_set_deterministic(i64::from(deterministic));
            let grad_cpu = make_2d_f32(seq, embed, &grad_vals);
            let idx_cpu = make_1d_f32(&idx_vals);
            let weight_cpu = make_2d_f32(vocab, embed, &vec![0.0f32; vocab * embed]);
            let grad_gpu = nsl_tensor_to_device(grad_cpu, 1);
            let idx_gpu = nsl_tensor_to_device(idx_cpu, 1);
            let dw = nsl_embedding_backward(grad_gpu, idx_gpu, weight_cpu);
            // GPU f32 -> CPU f32: the download keeps the tag (C5 step 2a),
            // and the f64 read widens losslessly, so the cast back is exact.
            let dw_cpu = nsl_tensor_to_device(dw, 0);
            let out: Vec<f32> = (0..vocab * embed)
                .map(|k| NslTensor::from_ptr(dw_cpu).read_scalar_as_f64(k) as f32)
                .collect();
            nsl_tensor_free(grad_cpu);
            nsl_tensor_free(idx_cpu);
            nsl_tensor_free(weight_cpu);
            nsl_tensor_free(grad_gpu);
            nsl_tensor_free(idx_gpu);
            nsl_tensor_free(dw);
            nsl_tensor_free(dw_cpu);
            out
        };

        let det1 = run(true);
        let det2 = run(true);
        assert_eq!(det1, expected, "deterministic GPU embedding backward != CPU reference");
        assert_eq!(det1, det2, "deterministic GPU embedding backward is not run-to-run stable");

        let atomic = run(false);
        crate::deterministic_ops::nsl_set_deterministic(0); // restore global mode
        for (k, (&a, &e)) in atomic.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() < 1e-4,
                "atomicAdd GPU embedding backward elem {k}: {a} vs expected {e}"
            );
        }
    }

    #[test]
    fn test_tensor_compare_gt() {
        let a = make_1d_f32(&[1.0, 3.0, 2.0, 0.0]);
        let b = make_1d_f32(&[0.0, 3.0, 3.0, -1.0]);
        let out = nsl_tensor_compare(a, b, 0); // Gt
        let vals = read_1d_f32(out);
        // 1>0 yes, 3>3 no, 2>3 no, 0>-1 yes
        assert_eq!(vals, vec![1.0_f32, 0.0, 0.0, 1.0]);
        nsl_tensor_free(a);
        nsl_tensor_free(b);
        nsl_tensor_free(out);
    }

    #[test]
    fn test_tensor_compare_eq() {
        let a = make_1d_f32(&[1.0, 2.0, 3.0]);
        let b = make_1d_f32(&[1.0, 0.0, 3.0]);
        let out = nsl_tensor_compare(a, b, 4); // Eq
        let vals = read_1d_f32(out);
        assert_eq!(vals, vec![1.0_f32, 0.0, 1.0]);
        nsl_tensor_free(a);
        nsl_tensor_free(b);
        nsl_tensor_free(out);
    }

    #[test]
    fn test_tensor_where_select() {
        let cond = make_1d_f32(&[1.0, 0.0, 1.0, 0.0]);
        let tv   = make_1d_f32(&[10.0, 20.0, 30.0, 40.0]);
        let fv   = make_1d_f32(&[1.0,  2.0,  3.0,  4.0]);
        let out = nsl_tensor_where(cond, tv, fv);
        let vals = read_1d_f32(out);
        assert_eq!(vals, vec![10.0_f32, 2.0, 30.0, 4.0]);
        nsl_tensor_free(cond);
        nsl_tensor_free(tv);
        nsl_tensor_free(fv);
        nsl_tensor_free(out);
    }

    /// abs's backward is `where(x > 0, 1, -1)`: both branches are scalars, so
    /// the result must take the CONDITION's shape. It used to take the true
    /// branch's, and the 4-element result claimed shape [] -- so the next
    /// broadcast multiply applied sign(x[0]) to every element.
    #[test]
    fn test_tensor_where_scalar_branches_take_the_condition_shape() {
        let cond = make_1d_f32(&[1.0, 0.0, 0.0, 1.0]);
        let one = nsl_tensor_scalar(1.0, 1);
        let neg_one = nsl_tensor_scalar(-1.0, 1);
        let out = nsl_tensor_where(cond, one, neg_one);
        let t = NslTensor::from_ptr(out);
        assert_eq!((t.ndim, unsafe { *t.shape }), (1, 4));
        assert_eq!(read_1d_f32(out), vec![1.0_f32, -1.0, -1.0, 1.0]);
        // A full false branch is the shape source when the true one is scalar.
        let fv = make_1d_f32(&[5.0, 6.0, 7.0, 8.0]);
        let out2 = nsl_tensor_where(cond, one, fv);
        assert_eq!(NslTensor::from_ptr(out2).ndim, 1);
        assert_eq!(read_1d_f32(out2), vec![1.0_f32, 6.0, 7.0, 1.0]);
        for p in [cond, one, neg_one, out, fv, out2] {
            nsl_tensor_free(p);
        }
    }

    #[test]
    fn test_tensor_scalar_creation_f32() {
        let s = nsl_tensor_scalar(3.14, 1); // dtype=1 (f32)
        let t = NslTensor::from_ptr(s);
        assert_eq!(t.ndim, 0);
        assert_eq!(t.len, 1);
        assert_eq!(t.dtype, 1);
        let val = unsafe { *t.data_f32() };
        assert!((val - 3.14_f32).abs() < 1e-5_f32);
        nsl_tensor_free(s);
    }

    #[test]
    fn test_tensor_scalar_creation_f64() {
        let s = nsl_tensor_scalar(3.14159265358979, 0); // dtype=0 (f64)
        let t = NslTensor::from_ptr(s);
        assert_eq!(t.ndim, 0);
        assert_eq!(t.len, 1);
        assert_eq!(t.dtype, 0);
        let val = unsafe { *t.data_f64() };
        assert!((val - 3.14159265358979_f64).abs() < 1e-14_f64);
        nsl_tensor_free(s);
    }

    #[test]
    fn test_tensor_pad_zero() {
        // Tensor [1, 2, 3] padded with 1 zero before and 2 zeros after along dim 0
        // → [0, 1, 2, 3, 0, 0]
        let a = make_1d_f32(&[1.0, 2.0, 3.0]);
        let out = nsl_tensor_pad_zero(a, 0, 1, 2);
        let t = NslTensor::from_ptr(out);
        assert_eq!(t.len, 6);
        let vals = read_1d_f32(out);
        assert_eq!(vals, vec![0.0_f32, 1.0, 2.0, 3.0, 0.0, 0.0]);
        nsl_tensor_free(a);
        nsl_tensor_free(out);
    }

    #[test]
    fn test_tensor_logsoftmax() {
        // log-softmax of [1, 1, 1] should be [-ln3, -ln3, -ln3]
        let a = make_1d_f32(&[1.0, 1.0, 1.0]);
        let out = nsl_tensor_logsoftmax(a, 0);
        let vals = read_1d_f32(out);
        let expected = -(3.0_f32.ln());
        for &v in &vals {
            assert!((v - expected).abs() < 1e-5_f32, "got {v}, expected {expected}");
        }
        // logsumexp([1,1,1]) = sum of logsoftmax = log(1) = 0
        let sum: f32 = vals.iter().map(|v| v.exp()).sum();
        assert!((sum - 1.0_f32).abs() < 1e-5_f32);
        nsl_tensor_free(a);
        nsl_tensor_free(out);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_cross_entropy_backward_gpu_f64_seed() {
        let logits = create_tensor_with_shape_rs_dtype(&[2, 3], 1);
        let logits_t = NslTensor::from_ptr(logits);
        let logits_vals = [1.0_f32, 0.0, -1.0, 0.5, 1.5, -0.5];
        for (index, value) in logits_vals.iter().enumerate() {
            unsafe { *logits_t.data_f32().add(index) = *value; }
        }

        let targets = create_tensor_with_shape_rs_dtype(&[2], crate::tensor::DTYPE_I32);
        let targets_t = NslTensor::from_ptr(targets);
        unsafe {
            *targets_t.data_i32().add(0) = 0;
            *targets_t.data_i32().add(1) = 1;
        }

        let grad_out = nsl_tensor_scalar(1.0, 0);
        let logits_gpu = nsl_tensor_to_device(logits, 1);
        let grad_gpu = nsl_cross_entropy_backward(grad_out, logits_gpu, targets);
        let grad_cpu = nsl_tensor_to_device(grad_gpu, 0);
        let grad_t = NslTensor::from_ptr(grad_cpu);

        assert_eq!(grad_t.ndim, 2);
        assert_eq!(unsafe { *grad_t.shape.add(0) }, 2);
        assert_eq!(unsafe { *grad_t.shape.add(1) }, 3);
        for i in 0..6 {
            let value = grad_t.read_scalar_as_f64(i);
            assert!(value.is_finite(), "gradient element {i} was not finite: {value}");
        }

        nsl_tensor_free(logits);
        nsl_tensor_free(targets);
        nsl_tensor_free(grad_out);
        nsl_tensor_free(logits_gpu);
        nsl_tensor_free(grad_gpu);
        nsl_tensor_free(grad_cpu);
    }

    // MSE backward: d/d(pred_i) = grad_output * 2 * (pred_i - target_i) / N
    // where N = numel(pred). Regression guard for the /N factor that was
    // previously missing and inflated dO by a factor of N (e.g., 1024× for
    // [1,1,32,32] inputs in the CSHA e2e path).
    #[test]
    fn test_mse_backward_divides_by_n_cpu() {
        let pred = make_1d_f32(&[1.0, 2.0, 3.0, 4.0]);
        let target = make_1d_f32(&[0.0, 0.0, 0.0, 0.0]);
        let grad_out = nsl_tensor_scalar(1.0, 1);
        let grad = nsl_mse_backward(grad_out, pred, target);
        let vals = read_1d_f32(grad);
        // N=4, so expected = 2*(p-t)/4 = (p-t)/2.
        let expected = [0.5_f32, 1.0, 1.5, 2.0];
        for (i, (&v, &e)) in vals.iter().zip(expected.iter()).enumerate() {
            assert!((v - e).abs() < 1e-6, "idx {i}: got {v}, expected {e}");
        }
        nsl_tensor_free(pred);
        nsl_tensor_free(target);
        nsl_tensor_free(grad_out);
        nsl_tensor_free(grad);
    }

    #[test]
    fn test_mse_backward_scales_with_grad_output() {
        let pred = make_1d_f32(&[10.0, 20.0]);
        let target = make_1d_f32(&[5.0, 15.0]);
        let grad_out = nsl_tensor_scalar(3.0, 1);
        let grad = nsl_mse_backward(grad_out, pred, target);
        let vals = read_1d_f32(grad);
        // N=2, expected = 3 * 2 * (p-t) / 2 = 3 * (p-t) = [15, 15].
        assert!((vals[0] - 15.0).abs() < 1e-6, "vals[0]={}", vals[0]);
        assert!((vals[1] - 15.0).abs() < 1e-6, "vals[1]={}", vals[1]);
        nsl_tensor_free(pred);
        nsl_tensor_free(target);
        nsl_tensor_free(grad_out);
        nsl_tensor_free(grad);
    }

    /// Fusion item 2: the GPU-native CE backward must match the CPU bounce
    /// path elementwise (f32 kernel vs f64 host math -> tolerance), zero
    /// ignored rows, honor a device-resident grad_output scalar, and be
    /// deterministic.
    #[test]
    #[ignore = "requires CUDA GPU"]
    #[cfg(feature = "cuda")]
    fn test_gpu_ce_backward_matches_cpu_bounce() {
        #[cfg(feature = "cuda")]
    use crate::tensor::nsl_tensor_to_device;
        let n = 5usize;
        let c = 7usize;
        let vals: Vec<f64> = (0..n * c).map(|i| ((i as f64) * 0.83).sin() * 2.0).collect();
        // f32 inputs on both paths: an upload is a byte copy that refuses f64
        // (C5 step 2b), and the CPU reference then sees what the GPU sees.
        let f32_of = |data: &[f64], shape: &[i64]| {
            let t64 = crate::tensor::creation::create_tensor_from_f64_data(data, shape);
            let t32 = crate::tensor::precision_cast::convert_untaped(t64, 1);
            crate::tensor::nsl_tensor_free(t64);
            t32
        };
        let logits = f32_of(&vals, &[n as i64, c as i64]);
        let tvals = [3.0f64, 0.0, -100.0, 6.0, 2.0];
        let targets = f32_of(&tvals, &[n as i64]);
        let go = nsl_tensor_scalar(2.5, 1);

        // CPU reference (all-CPU inputs -> bounce path untouched).
        let cpu_out = nsl_cross_entropy_backward(go, logits, targets);

        // GPU path (device-resident logits/targets/go).
        let lg = nsl_tensor_to_device(logits, 1);
        let tg = nsl_tensor_to_device(targets, 1);
        let gg = nsl_tensor_to_device(go, 1);
        let gpu_out = nsl_tensor_to_device(nsl_cross_entropy_backward(gg, lg, tg), 0);

        let co = NslTensor::from_ptr(cpu_out);
        let go_t = NslTensor::from_ptr(gpu_out);
        assert_eq!(co.len, (n * c) as i64);
        assert_eq!(go_t.len, co.len);
        let read = |t: &NslTensor, i: usize| -> f64 {
            match t.dtype {
                1 => f64::from(unsafe { *t.data_f32().add(i) }),
                _ => unsafe { *t.data_f64().add(i) },
            }
        };
        let mut nonzero = false;
        for i in 0..(n * c) {
            let (a, b) = (read(co, i), read(go_t, i));
            assert!(
                (a - b).abs() < 1e-5,
                "elem {i}: cpu {a} vs gpu {b}"
            );
            if a.abs() > 1e-9 {
                nonzero = true;
            }
        }
        assert!(nonzero, "vacuous: all-zero gradient");
        // Ignored row (target -100) must be exactly zero on the GPU path.
        for j in 0..c {
            assert_eq!(read(go_t, 2 * c + j), 0.0, "ignored row leaked at col {j}");
        }
        // Review B6: i32 device targets are the PRODUCTION LM path (u16
        // token buffers land as DTYPE_I32 on transfer) — same target values
        // through the kernel's s32 arm must match the CPU reference too.
        let ti = crate::cpu::create_tensor_with_shape_rs_dtype(
            &[n as i64],
            crate::tensor::DTYPE_I32,
        );
        {
            let t = NslTensor::from_ptr(ti);
            let d = t.data as *mut i32;
            for (i, v) in tvals.iter().enumerate() {
                unsafe { *d.add(i) = *v as i32 };
            }
        }
        let tgi = nsl_tensor_to_device(ti, 1);
        assert_eq!(
            NslTensor::from_ptr(tgi).dtype,
            crate::tensor::DTYPE_I32,
            "i32 targets did not survive the transfer — kernel arm untested"
        );
        // Host-scalar grad_output exercises the folded-immediate go path.
        let go_host = nsl_tensor_scalar(2.5, 1);
        let gpu_out_i = nsl_tensor_to_device(
            nsl_cross_entropy_backward(go_host, lg, tgi),
            0,
        );
        let goi = NslTensor::from_ptr(gpu_out_i);
        for i in 0..(n * c) {
            let (a, b) = (read(co, i), read(goi, i));
            assert!((a - b).abs() < 1e-5, "i32-arm elem {i}: cpu {a} vs gpu {b}");
        }
        for p in [cpu_out, gpu_out, gpu_out_i, lg, tg, tgi, gg, logits, targets, go, go_host, ti] {
            nsl_tensor_free(p);
        }
    }

    // Regression guard for the (pred - target) per-step leak: the internal
    // sub -> mul_scalar(RELINQUISH_A) chain reuses the diff buffer in place,
    // and the in-place relinquish path must NOT hand back an extra ref —
    // callers free the returned grad exactly once. Under the bug the result
    // arrived with refcount 2 and the diff block was stranded every training
    // step (live_blocks +1/step under mse_loss + --source-ad).
    #[test]
    fn test_mse_backward_result_owns_single_ref() {
        let pred = make_1d_f32(&[1.0, 2.0, 3.0]);
        let target = make_1d_f32(&[0.5, 1.5, 2.5]);
        let grad_out = nsl_tensor_scalar(1.0, 1);
        let grad = nsl_mse_backward(grad_out, pred, target);
        let rc = NslTensor::from_ptr(grad)
            .refcount
            .load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(rc, 1, "mse grad must carry exactly one ref (leak if more)");
        nsl_tensor_free(pred);
        nsl_tensor_free(target);
        nsl_tensor_free(grad_out);
        nsl_tensor_free(grad);
    }

    // L1 backward: d/d(pred_i) = grad_output * sign(pred_i - target_i) / N
    // Regression guard for the /N factor (same pattern as MSE). Also covers
    // the three sign branches: positive, negative, and zero.
    #[test]
    fn test_l1_backward_divides_by_n_and_signs_correctly_cpu() {
        let pred = make_1d_f32(&[2.0, -1.0, 5.0, 5.0]);
        let target = make_1d_f32(&[0.0, 3.0, 5.0, 9.0]);
        let grad_out = nsl_tensor_scalar(1.0, 1);
        let grad = nsl_l1_backward(grad_out, pred, target);
        let vals = read_1d_f32(grad);
        // N=4. diff=[2, -4, 0, -4] → sign=[1, -1, 0, -1] → /4 = [0.25, -0.25, 0, -0.25].
        let expected = [0.25_f32, -0.25, 0.0, -0.25];
        for (i, (&v, &e)) in vals.iter().zip(expected.iter()).enumerate() {
            assert!((v - e).abs() < 1e-6, "idx {i}: got {v}, expected {e}");
        }
        nsl_tensor_free(pred);
        nsl_tensor_free(target);
        nsl_tensor_free(grad_out);
        nsl_tensor_free(grad);
    }

    #[test]
    fn test_l1_backward_scales_with_grad_output() {
        let pred = make_1d_f32(&[10.0, 20.0]);
        let target = make_1d_f32(&[5.0, 25.0]);
        let grad_out = nsl_tensor_scalar(4.0, 1);
        let grad = nsl_l1_backward(grad_out, pred, target);
        let vals = read_1d_f32(grad);
        // N=2. diff=[5,-5] → sign=[1,-1] → 4 * sign / 2 = [2, -2].
        assert!((vals[0] - 2.0).abs() < 1e-6, "vals[0]={}", vals[0]);
        assert!((vals[1] - (-2.0)).abs() < 1e-6, "vals[1]={}", vals[1]);
        nsl_tensor_free(pred);
        nsl_tensor_free(target);
        nsl_tensor_free(grad_out);
        nsl_tensor_free(grad);
    }

    // Helper: 1D f64 tensor (dtype 0) from values.
    fn make_1d_f64(vals: &[f64]) -> i64 {
        let ptr = create_tensor_with_shape_rs_dtype(&[vals.len() as i64], 0);
        let t = NslTensor::from_ptr(ptr);
        for (i, &v) in vals.iter().enumerate() {
            unsafe { *t.data_f64().add(i) = v };
        }
        ptr
    }

    /// The f32 and f64 Eq epsilons DIFFER (1e-7 vs 1e-12), and parity gates
    /// pin them. (A mixed f32/f64 compare is refused, C5 step 4:
    /// `nsl-runtime/tests/mixed_dtype_refusal.rs`.)
    #[test]
    fn compare_homogeneous_epsilons_are_preserved() {
        let a32 = make_1d_f32(&[1.0]);
        let b32 = make_1d_f32(&[1.0 + 5e-8]);
        let eq32 = nsl_tensor_compare(a32, b32, 4);
        assert_eq!(read_1d_f32(eq32), vec![1.0], "5e-8 < f32 eps 1e-7");

        let a64 = make_1d_f64(&[1.0]);
        let b64 = make_1d_f64(&[1.0 + 5e-8]);
        let eq64 = nsl_tensor_compare(a64, b64, 4);
        let t = NslTensor::from_ptr(eq64);
        let v = unsafe { *t.data_f64() };
        assert_eq!(v, 0.0, "5e-8 >= f64 eps 1e-12");

        for p in [a32, b32, eq32, a64, b64, eq64] {
            nsl_tensor_free(p);
        }
    }

    // ── Audit slice 6: CE and embedding backwards against their definitions ──
    //
    // `nsl_cross_entropy_backward` and `nsl_embedding_backward` were guarded on
    // the CPU only through `tape_dataloader_train_gate.rs`: two AD modes'
    // AdamW loss streams compared with each other under `grad_clip = 1.0`.
    // AdamW steps by `lr * sign(grad)` and a clip rescales to a fixed norm, so
    // a gradient off by any positive factor left the stream unchanged, and the
    // fixture has no ignored labels, so the `num_valid` denominator was never
    // distinguished from the row count. These hold each backward to the
    // gradient of the loss it differentiates.

    /// A CPU tensor of `shape` and `dtype` holding `vals`.
    fn cpu_tensor(shape: &[i64], dtype: u16, vals: &[f64]) -> i64 {
        let ptr = create_tensor_with_shape_rs_dtype(shape, dtype);
        let t = NslTensor::from_ptr(ptr);
        assert_eq!(t.len as usize, vals.len());
        for (i, &v) in vals.iter().enumerate() {
            t.write_scalar_from_f64(i, v);
        }
        ptr
    }

    fn read_all(ptr: i64) -> Vec<f64> {
        let t = NslTensor::from_ptr(ptr);
        (0..t.len as usize).map(|i| t.read_scalar_as_f64(i)).collect()
    }

    fn shape_of(ptr: i64) -> Vec<i64> {
        let t = NslTensor::from_ptr(ptr);
        (0..t.ndim as usize).map(|i| unsafe { *t.shape.add(i) }).collect()
    }

    /// Source AD reduces every Add/Sub operand's gradient to the operand's
    /// shape, so the target is no longer always a parameter whose dims are
    /// the grad's trailing dims. A `[1]` or `[3, 1]` operand under a
    /// `[3, 4]` grad must be summed over EVERY broadcast dim; the leading-dim
    /// shortcut alone turned `[3, 4]` into `[4]` for a `[1]` target.
    #[test]
    fn reduce_to_shape_sums_every_broadcast_dim() {
        let vals: Vec<f64> = (0..12).map(f64::from).collect();
        let cases: [(&[i64], Vec<f64>); 6] = [
            (&[3, 4], vals.clone()),
            (&[4], vec![12.0, 15.0, 18.0, 21.0]),
            (&[1], vec![66.0]),
            (&[], vec![66.0]),
            (&[3, 1], vec![6.0, 22.0, 38.0]),
            (&[1, 4], vec![12.0, 15.0, 18.0, 21.0]),
        ];
        for (shape, want) in cases {
            let g = cpu_tensor(&[3, 4], 0, &vals);
            let n: i64 = shape.iter().product();
            let target = cpu_tensor(shape, 0, &vec![0.0; n as usize]);
            let r = nsl_tensor_reduce_to_shape(g, target);
            assert_eq!(shape_of(r), shape, "target {shape:?}: result shape");
            assert_eq!(read_all(r), want, "target {shape:?}: result values");
            nsl_tensor_free(r);
            nsl_tensor_free(target);
            nsl_tensor_free(g);
        }
    }

    /// A shape stub must stand in for the tensor it was taken from in every
    /// case of `reduce_to_shape`, after that tensor is freed: same result
    /// shape, same values (the expected sums are worked by hand from the
    /// 3x4 grad 0..11, as in the test above).
    #[test]
    fn a_shape_stub_reduces_like_the_tensor_it_replaces() {
        let vals: Vec<f64> = (0..12).map(f64::from).collect();
        let cases: [(&[i64], Vec<f64>); 6] = [
            (&[3, 4], vals.clone()),
            (&[4], vec![12.0, 15.0, 18.0, 21.0]),
            (&[1], vec![66.0]),
            (&[], vec![66.0]),
            (&[3, 1], vec![6.0, 22.0, 38.0]),
            (&[1, 4], vec![12.0, 15.0, 18.0, 21.0]),
        ];
        for (shape, want) in cases {
            let g = cpu_tensor(&[3, 4], 0, &vals);
            let n: i64 = shape.iter().product();
            // Non-zero contents: the stub must not carry them.
            let target = cpu_tensor(shape, 0, &vec![7.0; n as usize]);
            let stub = nsl_tensor_shape_stub(target);
            nsl_tensor_free(target);
            assert_eq!(shape_of(stub), shape, "stub of {shape:?}: shape");
            let r = nsl_tensor_reduce_to_shape(g, stub);
            assert_eq!(shape_of(r), shape, "stub of {shape:?}: result shape");
            assert_eq!(read_all(r), want, "stub of {shape:?}: result values");
            nsl_tensor_free(r);
            nsl_tensor_free(stub);
            nsl_tensor_free(g);
        }
    }

    /// A stub of a large tensor owns one element, not a copy.
    #[test]
    fn a_shape_stub_does_not_copy_the_storage() {
        let big = cpu_tensor(&[64, 128], 0, &vec![1.0; 64 * 128]);
        let stub = nsl_tensor_shape_stub(big);
        let t = NslTensor::from_ptr_ref(stub);
        assert_eq!(shape_of(stub), [64, 128]);
        assert_ne!(t.data_owner, 0, "the stub is a view");
        let owner = NslTensor::from_ptr_ref(t.data_owner);
        assert_eq!(owner.len, 1, "over a single element");
        assert_ne!(owner.data, NslTensor::from_ptr_ref(big).data);
        nsl_tensor_free(stub);
        nsl_tensor_free(big);
    }

    /// A 0-d seed meeting a one-element `[1]` operand has fewer dims than
    /// its target; there is nothing to reduce, and it passes through.
    #[test]
    fn reduce_to_shape_passes_a_lower_rank_grad_through() {
        let g = cpu_tensor(&[], 0, &[2.5]);
        let target = cpu_tensor(&[1], 0, &[0.0]);
        let r = nsl_tensor_reduce_to_shape(g, target);
        assert_eq!(r, g, "pass-through returns the grad itself, retained");
        assert_eq!(read_all(r), [2.5]);
        nsl_tensor_free(r);
        nsl_tensor_free(target);
        nsl_tensor_free(g);
    }

    /// `go * mean over non-ignored rows of (logsumexp(z_i) - z_i[t_i])`, the
    /// loss `cross_entropy` computes, differentiated by central differences
    /// in f64. Two of five rows are ignored (target -100) and the upstream
    /// gradient is 0.7, so dividing by the row count instead of the valid
    /// count, dropping `go`, or scaling by any factor misses by >= 30%.
    #[test]
    fn cross_entropy_backward_is_the_gradient_of_the_mean_over_valid_rows() {
        const N: usize = 5;
        const C: usize = 4;
        let targets = [2.0, -100.0, 0.0, 3.0, -100.0];
        let go = 0.7;
        let logits: Vec<f64> = (0..N * C).map(|i| ((i * 7919) % 23) as f64 * 0.13 - 1.4).collect();
        let loss = |z: &[f64]| -> f64 {
            let (mut sum, mut valid) = (0.0, 0usize);
            for (i, &t) in targets.iter().enumerate() {
                if t < 0.0 {
                    continue;
                }
                let row = &z[i * C..(i + 1) * C];
                let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let lse = m + row.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
                sum += lse - row[t as usize];
                valid += 1;
            }
            go * sum / valid as f64
        };
        let want: Vec<f64> = (0..N * C)
            .map(|i| {
                let (mut up, mut down) = (logits.clone(), logits.clone());
                up[i] += 1e-6;
                down[i] -= 1e-6;
                (loss(&up) - loss(&down)) / 2e-6
            })
            .collect();

        // Both dtype branches of the CPU backward: f64 to f64 accuracy, f32
        // to f32 accuracy.
        for (dtype, tol) in [(0u16, 1e-9), (1u16, 1e-6)] {
            let z = cpu_tensor(&[N as i64, C as i64], dtype, &logits);
            let t = cpu_tensor(&[N as i64], dtype, &targets);
            let g = cpu_tensor(&[1], dtype, &[go]);
            let got = read_all(nsl_cross_entropy_backward(g, z, t));
            assert_eq!(got.len(), N * C);
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                if targets[i / C] < 0.0 {
                    assert_eq!(*a, 0.0, "dtype {dtype}: ignored row {} must be exactly zero, got {a}", i / C);
                } else {
                    assert!((a - b).abs() < tol, "dtype {dtype}: d/dz[{i}] = {a}, want {b} (|Δ|={:.2e})", (a - b).abs());
                }
            }
        }
    }

    /// `d/dW` of `sum(out * G)` where `out[i] = W[idx[i]]` is the scatter-add
    /// of G's rows by index. Indices repeat (row 4 three times) and skip rows,
    /// so an overwrite in place of an add, a dropped repeat or a row written
    /// to the wrong index all miss.
    #[test]
    fn embedding_backward_scatter_adds_gradient_rows_by_index() {
        const V: usize = 6;
        const E: usize = 3;
        let idx = [4.0, 1.0, 4.0, 0.0, 4.0];
        let grad: Vec<f64> = (0..idx.len() * E).map(|i| (i as f64 + 1.0) * 0.25 - 1.5).collect();
        let mut want = vec![0.0; V * E];
        for (i, &tok) in idx.iter().enumerate() {
            for e in 0..E {
                want[tok as usize * E + e] += grad[i * E + e];
            }
        }
        for dtype in [0u16, 1u16] {
            let g = cpu_tensor(&[idx.len() as i64, E as i64], dtype, &grad);
            let ix = cpu_tensor(&[idx.len() as i64], dtype, &idx);
            let w = cpu_tensor(&[V as i64, E as i64], dtype, &vec![0.0; V * E]);
            let got = read_all(nsl_embedding_backward(g, ix, w));
            assert_eq!(got.len(), V * E);
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!((a - b).abs() < 1e-6, "dtype {dtype}: dW[{}][{}] = {a}, want {b}", i / E, i % E);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// nsl_tensor_shape_stub — a tensor's shape and device without its storage
// ---------------------------------------------------------------------------

/// A stand-in for `src` that has its shape and device and none of its
/// storage: a broadcast view of a single zero.
///
/// Block checkpointing frees a block's interior tensors after the forward.
/// The backward of a broadcasting op (`a + b`) reads its operands only for
/// their SHAPE, through `nsl_tensor_reduce_to_shape(grad, operand)`. The
/// stub gives that call something to read once the operand itself is gone,
/// so the operand is not recomputed only to be measured. Its VALUES are
/// zeros and mean nothing; it is not a copy.
///
/// A tensor of at most one element is returned as zeros of the same shape
/// (there is nothing to save by broadcasting, and `expand` cannot produce a
/// 0-d result from a one-element source). `src` is not consumed. A host f16
/// or bf16 operand gets a stub of its own dtype.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_shape_stub(src_ptr: i64) -> i64 {
    let (device, len) = {
        let src = NslTensor::from_ptr_ref(src_ptr);
        (src.device as i64, src.len)
    };
    let shape_list = super::nsl_tensor_shape(src_ptr);
    let half = halfprec::host_half(src_ptr);
    let zeros = |shape| {
        let zeros = super::nsl_tensor_zeros_on(shape, device);
        match half {
            Some(dtype) => halfprec::unrecorded(|| halfprec::narrow(zeros, dtype)),
            None => zeros,
        }
    };
    if len <= 1 {
        let out = zeros(shape_list);
        crate::list::nsl_list_free(shape_list);
        return out;
    }
    let one_shape = crate::list::nsl_list_new();
    crate::list::nsl_list_push(one_shape, 1);
    let one = zeros(one_shape);
    let stub = super::nsl_tensor_expand(one, shape_list);
    // The view holds its own reference to the one-element buffer.
    nsl_tensor_free(one);
    crate::list::nsl_list_free(one_shape);
    crate::list::nsl_list_free(shape_list);
    stub
}

// ---------------------------------------------------------------------------
// nsl_tensor_reduce_to_shape — reduce gradient to match parameter shape
// ---------------------------------------------------------------------------

/// Reduce a gradient tensor to match a target parameter's shape by summing
/// over leading batch dimensions. Used in matmul backward when the input
/// has more dimensions than the weight (broadcasting).
///
/// If grad and target already have the same shape, returns grad itself with
/// its refcount bumped (no copy); the caller frees its own reference.
/// Otherwise sums over leading dimensions until ndims match, then reshapes.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_reduce_to_shape(grad_ptr: i64, target_ptr: i64) -> i64 {
    if grad_ptr == 0 || target_ptr == 0 {
        crate::nsl_log!(WARN, "tensor", "nsl_tensor_reduce_to_shape: null pointer (grad={}, target={})", grad_ptr, target_ptr);
        return grad_ptr;
    }
    let grad = NslTensor::from_ptr_ref(grad_ptr);
    let target = NslTensor::from_ptr_ref(target_ptr);

    // Device alignment (deferral-closure 2026-07-14): the reduce's output
    // is a parameter gradient — it is consumed where the parameter lives.
    // When a host-resident grad meets a GPU-resident target (the rmsnorm
    // gamma-chain signature: binary adjoint ops follow their LEFT
    // operand's device, so one CPU-f64 upstream adjoint drags the whole
    // chain to host), migrate the grad to the target's device HERE so the
    // reduction itself runs on-device and downstream accumulation never
    // needs `nsl_tensor_add_inplace`'s reconciling front door (a per-step
    // f64 round-trip). Warn once — an upstream producer emitting host
    // grads on a GPU run is still a perf smell worth surfacing.
    if grad.device != target.device && target.device > 0 {
        static REDUCE_ALIGN_WARNED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !REDUCE_ALIGN_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::nsl_log!(INFO, "nsl", 
                "[nsl] reduce_to_shape: migrating a host-resident gradient \
                 (ndim={}) to the target parameter's device {} before \
                 reducing (once-per-process note; an adjoint op upstream is \
                 producing CPU gradients on a GPU run)",
                grad.ndim, target.device
            );
        }
        let migrated = super::nsl_tensor_to_device(grad_ptr, target.device as i64);
        if migrated != 0 && migrated != grad_ptr {
            let out = nsl_tensor_reduce_to_shape(migrated, target_ptr);
            // `to_device` returned a FRESH published tensor (rc=1) whose
            // creation reference WE own. Drop it unconditionally (review
            // finding): on the identity path the recursive call's retain is
            // the CALLER's reference (rc 1+1-1 = 1 transferred); on the
            // non-identity path the reduce allocated a new output and our
            // reference is the last one (rc 1-1 = 0, freed here). The
            // previous `if out != migrated` guard skipped the free exactly
            // when the identity path ALSO needed it — stranding same-shape
            // migrated grads at rc=2 (peak-memory regression under a scope;
            // a permanent leak without one).
            super::nsl_tensor_free(migrated);
            return out;
        }
    }

    let g_ndim = grad.ndim as usize;
    let t_ndim = target.ndim as usize;

    // If same ndim and same shape, reduce_to_shape is an identity — no new
    // allocation needed.  Increment grad's refcount and return the same pointer
    // so both the caller's logical use and the original owner's lifetime share
    // one physical allocation.  This is what makes the FASE consume-per-param
    // hook's peak-memory savings actually materialise: the hook's
    // nsl_tensor_free decrements refcount from 2→1 (no actual free), and
    // end-of-adjoint cleanup on the raw-grad VarId decrements from 1→0 and
    // releases the allocation.  Without this, the clone produced a fresh
    // 256 KB tensor that the hook freed immediately while the raw-grad stayed
    // alive, so N raw gradients accumulated during adjoint lowering.
    if g_ndim == t_ndim {
        let same = (0..g_ndim).all(|i| unsafe { *grad.shape.add(i) == *target.shape.add(i) });
        if same {
            super::nsl_tensor_retain(grad_ptr);
            return grad_ptr;
        }
    }

    // A grad with FEWER dims than its target is a scalar seed meeting a
    // one-element operand (a `[1]` loss term under a 0-d seed): there is no
    // broadcast to undo, and the right-aligned reduction below would index
    // below dim 0. Pass it through, as the reduce-free adjoint always did.
    if g_ndim < t_ndim {
        super::nsl_tensor_retain(grad_ptr);
        return grad_ptr;
    }

    // If grad has more dims and its trailing dims ARE the target's shape,
    // sum over the leading dims. A target whose own dims were broadcast too
    // (`[1]` or `[3, 1]` under a `[3, 4]` grad) takes the general path below.
    let trailing_match = g_ndim > t_ndim
        && (0..t_ndim).all(|i| unsafe {
            *grad.shape.add(g_ndim - t_ndim + i) == *target.shape.add(i)
        });
    if trailing_match {
        let extra = g_ndim - t_ndim;
        // Sum over dim 0, `extra` times (each sum reduces ndim by 1 if
        // keepdim=0). On the host the first one reads the gradient itself (a
        // sum does not write to its input); a device gradient is copied first,
        // as it always was. Untaped, as in `reduce_grad_for_broadcast`.
        let _untaped = crate::autodiff::TapePause::new();
        let mut result = if grad.device > 0 { super::nsl_tensor_clone(grad_ptr) } else { grad_ptr };
        for _ in 0..extra {
            let old = result;
            result = super::reduction::nsl_tensor_sum_dim(result, 0, 0); // keepdim=0
            if old != grad_ptr {
                super::nsl_tensor_free(old);
            }
        }
        return result;
    }

    // Any other broadcast (same ndim with size-1 dims, or fewer target dims
    // some of which are size 1) — sum over every broadcast dim
    let target_shape: Vec<i64> = (0..t_ndim).map(|i| unsafe { *target.shape.add(i) }).collect();
    crate::autodiff::grad_utils::reduce_grad_for_broadcast(grad_ptr, &target_shape)
}
