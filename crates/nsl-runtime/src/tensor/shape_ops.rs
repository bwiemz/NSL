//! Tensor shape operations: reshape, transpose, unsqueeze, select, stack, expand, slice, cat,
//! causal_mask, squeeze.

use std::ffi::c_void;
use std::sync::atomic::Ordering;

use crate::autodiff;
use crate::list::NslList;
use crate::memory::checked_alloc;

use super::halfprec;
use super::strided_copy::{copy_strided, layout, row_major_strides};
use super::{NslTensor, nsl_tensor_free};

#[inline]
fn alloc_preserved_dtype_buffer(dtype: u16, len: usize) -> *mut c_void {
    checked_alloc(len * super::dtype_element_size(dtype)) as *mut c_void
}

// === Shape query operations ===

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_shape(tensor_ptr: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let list = crate::list::nsl_list_new();
    for i in 0..tensor.ndim as usize {
        crate::list::nsl_list_push(list, unsafe { *tensor.shape.add(i) });
    }
    list
}

/// Return the size of a specific dimension of a tensor.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_shape_dim(tensor_ptr: i64, dim: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let ndim = tensor.ndim as usize;
    let d = if dim < 0 { (dim + ndim as i64) as usize } else { dim as usize };
    if d >= ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: shape_dim dimension {} out of range for {}D tensor", dim, ndim);
        std::process::abort();
    }
    unsafe { *tensor.shape.add(d) }
}

/// Assert that tensor dimension `dim_index` equals `expected_value`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_assert_dim(tensor_ptr: i64, dim_index: i64, expected_value: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let ndim = tensor.ndim as usize;
    let dim_idx = if dim_index < 0 {
        (ndim as i64 + dim_index) as usize
    } else {
        dim_index as usize
    };
    if dim_idx >= ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: assert_dim: dimension index {} out of range for rank-{} tensor",
            dim_index, ndim
        );
        std::process::abort();
    }
    let actual = unsafe { *tensor.shape.add(dim_idx) };
    if expected_value == -1 {
        return actual;
    }
    if actual != expected_value {
        crate::nsl_log!(ERROR, "nsl", "nsl: dimension mismatch: expected dim[{}] = {}, got {}",
            dim_index, expected_value, actual
        );
        std::process::abort();
    }
    actual
}

/// Assert that a tensor dimension does not exceed an upper bound.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_assert_dim_bound(tensor_ptr: i64, dim_index: i64, upper_bound: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let ndim = tensor.ndim as usize;
    let dim_idx = if dim_index < 0 {
        (ndim as i64 + dim_index) as usize
    } else {
        dim_index as usize
    };
    if dim_idx >= ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: assert_dim_bound: dimension index {} out of range for rank-{} tensor",
            dim_index, ndim
        );
        std::process::abort();
    }
    let actual = unsafe { *tensor.shape.add(dim_idx) };
    if actual > upper_bound {
        crate::nsl_log!(ERROR, "nsl", "nsl: dimension bound exceeded: dim[{}] = {} exceeds upper bound {}",
            dim_index, actual, upper_bound
        );
        std::process::abort();
    }
    actual
}

/// PCA Stage C: non-aborting shape probe. Returns `shape[dim]`, or 0 when
/// `dim` is out of range (negative dims resolve from the back, like
/// `nsl_tensor_shape_dim`, which ABORTS on out-of-range — this variant
/// exists so speculative dispatch code can probe rank-agnostically; a 0
/// head_dim simply matches no fused variant and the decomposed path runs).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_dim_or_zero(tensor_ptr: i64, dim: i64) -> i64 {
    if tensor_ptr == 0 {
        return 0;
    }
    let t = NslTensor::from_ptr(tensor_ptr);
    let nd = t.ndim;
    let d = if dim < 0 { nd + dim } else { dim };
    if d < 0 || d >= nd {
        return 0;
    }
    unsafe { *t.shape.add(d as usize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_ndim(tensor_ptr: i64) -> i64 {
    NslTensor::from_ptr(tensor_ptr).ndim
}

/// Returns the total number of elements in the tensor.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_len(tensor_ptr: i64) -> i64 {
    NslTensor::from_ptr(tensor_ptr).len
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_get_dtype(tensor_ptr: i64) -> i64 {
    NslTensor::from_ptr(tensor_ptr).dtype as i64
}

/// The dimensions a reshape of `len` elements to `requested` produces: one
/// dimension may be `-1`, meaning "whatever is left" (NumPy and PyTorch
/// semantics). Every other negative value, a second `-1`, a `-1` that could be
/// any size (the others multiply to 0) and a size that does not match are
/// errors.
pub(crate) fn resolve_reshape_dims(requested: &[i64], len: i64) -> Result<Vec<i64>, String> {
    let shown = || {
        let dims: Vec<String> = requested.iter().map(i64::to_string).collect();
        format!("[{}]", dims.join(", "))
    };
    let mut inferred = None;
    let mut known: i64 = 1;
    for (i, &dim) in requested.iter().enumerate() {
        if dim == -1 {
            if inferred.replace(i).is_some() {
                return Err(format!(
                    "cannot reshape into {}: only one dimension can be -1",
                    shown()
                ));
            }
        } else if dim < 0 {
            return Err(format!(
                "cannot reshape into {}: {dim} is not a valid dimension (only -1 may be negative)",
                shown()
            ));
        } else {
            known = known.checked_mul(dim).ok_or_else(|| {
                format!("cannot reshape into {}: the dimensions overflow", shown())
            })?;
        }
    }
    let mut dims = requested.to_vec();
    match inferred {
        Some(_) if known == 0 && len == 0 => Err(format!(
            "cannot reshape a tensor of 0 elements into {}: the size of the -1 dimension is ambiguous",
            shown()
        )),
        Some(i) if known != 0 && len % known == 0 => {
            dims[i] = len / known;
            Ok(dims)
        }
        Some(_) => Err(format!("cannot reshape tensor of size {len} into shape {}", shown())),
        None if known == len => Ok(dims),
        None => Err(format!(
            "cannot reshape tensor of size {len} into shape of size {known}"
        )),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_reshape(tensor_ptr: i64, new_shape_list: i64) -> i64 {
    // Read-only, and NOT held across the calls below: `new_view_i64` /
    // `nsl_tensor_contiguous` take `tensor_ptr` again and their own
    // `from_ptr` invalidates this reference under Stacked Borrows (Miri
    // caught the tape-record read below through the stale one).
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);
    let new_shape_nsl = NslList::from_ptr(new_shape_list);
    let new_ndim = new_shape_nsl.len;

    // The requested shape, with its one `-1` (if any) resolved.
    let requested: Vec<i64> =
        (0..new_ndim as usize).map(|i| new_shape_nsl.peek(i)).collect();
    let new_shape_vec = resolve_reshape_dims(&requested, tensor.len).unwrap_or_else(|why| {
        crate::nsl_log!(ERROR, "nsl", "nsl: {why}");
        std::process::abort();
    });
    let new_len = tensor.len;

    // Compute row-major strides for new shape
    let new_strides_vec = {
        let mut s = vec![1i64; new_ndim as usize];
        if new_ndim > 0 {
            for i in (0..(new_ndim as usize) - 1).rev() {
                s[i] = s[i + 1] * new_shape_vec[i + 1];
            }
        }
        s
    };

    // Check contiguity directly to avoid refcount undo-redo pattern.
    let is_contig = tensor.is_contiguous();

    let result = if is_contig {
        // Contiguous — return a zero-copy view directly
        NslTensor::new_view_i64(tensor_ptr, &new_shape_vec, &new_strides_vec, new_ndim, new_len)
    } else {
        // Non-contiguous — materialize to contiguous first, then create view of result
        let contig_ptr = nsl_tensor_contiguous(tensor_ptr);
        let view = NslTensor::new_view_i64(contig_ptr, &new_shape_vec, &new_strides_vec, new_ndim, new_len);
        // Free the intermediate contiguous tensor (view holds the ref via data_owner)
        nsl_tensor_free(contig_ptr);
        view
    };

    // Tape record (identity-only fields, no refcount bumps): a reshape VIEW
    // carries tape_id 0, so without this node the recorded graph silently
    // disconnects at every reshape between two recorded ops — grads never
    // reach anything upstream. Backward reshapes the grad to input_shape.
    if autodiff::is_recording() {
        let input_shape = autodiff::tape_shape(NslTensor::from_ptr_ref(tensor_ptr));
        autodiff::maybe_record(autodiff::TapeOp::Reshape {
            a: tensor_ptr,
            out: result,
            input_shape,
        });
    }

    // Tracing (unchanged)
    #[cfg(feature = "interop")]
    crate::trace::record(crate::trace::OpType::Reshape, &[tensor_ptr], result, vec![]);

    result
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_transpose(tensor_ptr: i64, dim0: i64, dim1: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);

    let d0 = if dim0 < 0 { dim0 + tensor.ndim } else { dim0 };
    let d1 = if dim1 < 0 { dim1 + tensor.ndim } else { dim1 };

    if d0 < 0 || d0 >= tensor.ndim || d1 < 0 || d1 >= tensor.ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: transpose dimensions out of range ({}, {} for ndim {})",
            dim0, dim1, tensor.ndim
        );
        std::process::abort();
    }
    let dim0 = d0;
    let dim1 = d1;

    let ndim = tensor.ndim as usize;

    // Build new shape and strides by swapping dim0/dim1
    let mut new_shape_vec = Vec::with_capacity(ndim);
    let mut new_strides_vec = Vec::with_capacity(ndim);
    for i in 0..ndim {
        unsafe {
            new_shape_vec.push(*tensor.shape.add(i));
            new_strides_vec.push(*tensor.strides.add(i));
        }
    }
    new_shape_vec.swap(dim0 as usize, dim1 as usize);
    new_strides_vec.swap(dim0 as usize, dim1 as usize);

    // Create zero-copy view
    let out_ptr = NslTensor::new_view_i64(
        tensor_ptr,
        &new_shape_vec,
        &new_strides_vec,
        tensor.ndim,
        tensor.len,
    );

    // Record on tape for autodiff
    if crate::autodiff::is_recording() {
        crate::autodiff::maybe_record(crate::autodiff::TapeOp::Transpose {
            a: tensor_ptr,
            out: out_ptr,
            dim0,
            dim1,
        });
    }
    #[cfg(feature = "interop")]
    if crate::trace::is_tracing() {
        let mut perm: Vec<i64> = (0..ndim as i64).collect();
        perm.swap(dim0 as usize, dim1 as usize);
        crate::trace::record(crate::trace::OpType::Transpose, &[tensor_ptr], out_ptr, vec![("perm".to_string(), crate::trace::AttrValue::Ints(perm))]);
    }

    out_ptr
}

/// Insert a dimension of size 1 at position `dim`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_unsqueeze(tensor_ptr: i64, dim: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let ndim = tensor.ndim as usize;
    let new_ndim = ndim + 1;

    let insert_pos = if dim < 0 {
        (dim + new_ndim as i64) as usize
    } else {
        dim as usize
    };

    assert!(insert_pos <= ndim, "unsqueeze dim {} out of range for ndim {}", dim, ndim);

    let mut new_shape = Vec::with_capacity(new_ndim);
    let mut new_strides = Vec::with_capacity(new_ndim);

    let mut j = 0usize;
    for i in 0..new_ndim {
        if i == insert_pos {
            new_shape.push(1);
            // Stride for size-1 dim doesn't matter for indexing (only 1 element),
            // but for contiguity checks it should be product of dims to its right
            let stride_val = if j < ndim {
                unsafe { *tensor.strides.add(j) * *tensor.shape.add(j) }
            } else {
                1
            };
            new_strides.push(stride_val);
        } else {
            unsafe {
                new_shape.push(*tensor.shape.add(j));
                new_strides.push(*tensor.strides.add(j));
            }
            j += 1;
        }
    }

    let out_ptr = NslTensor::new_view_i64(
        tensor_ptr,
        &new_shape,
        &new_strides,
        new_ndim as i64,
        tensor.len,
    );

    // Autodiff tape (preserve existing behavior)
    if crate::autodiff::is_recording() {
        let input_shape = autodiff::tape_shape(tensor);
        autodiff::maybe_record(autodiff::TapeOp::Unsqueeze {
            input: tensor_ptr,
            out: out_ptr,
            input_shape,
        });
    }
    #[cfg(feature = "interop")]
    crate::trace::record(crate::trace::OpType::Unsqueeze, &[tensor_ptr], out_ptr, vec![("axes".to_string(), crate::trace::AttrValue::Ints(vec![insert_pos as i64]))]);

    out_ptr
}

/// Remove size-1 dimensions (or specific `dim` when `dim != i64::MIN`).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_squeeze(tensor_ptr: i64, dim: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let ndim = tensor.ndim as usize;
    let target_axis = if dim == i64::MIN {
        None
    } else {
        let d = if dim < 0 { dim + ndim as i64 } else { dim };
        assert!(d >= 0 && (d as usize) < ndim, "squeeze dim {} out of range for ndim {}", dim, ndim);
        Some(d as usize)
    };

    let mut new_shape = Vec::with_capacity(ndim);
    let mut new_strides = Vec::with_capacity(ndim);
    for i in 0..ndim {
        let sz = unsafe { *tensor.shape.add(i) };
        let st = unsafe { *tensor.strides.add(i) };
        let drop = match target_axis {
            Some(ax) => i == ax && sz == 1,
            None => sz == 1,
        };
        if !drop {
            new_shape.push(sz);
            new_strides.push(st);
        }
    }
    let out_ptr = NslTensor::new_view_i64(
        tensor_ptr,
        &new_shape,
        &new_strides,
        new_shape.len() as i64,
        tensor.len,
    );
    if crate::autodiff::is_recording() {
        let input_shape = autodiff::tape_shape(tensor);
        autodiff::maybe_record(autodiff::TapeOp::Unsqueeze {
            input: tensor_ptr,
            out: out_ptr,
            input_shape,
        });
    }
    out_ptr
}

/// The hyperplane at `index` along `dim`, without that dimension: `t[i]` is
/// `select(0, i)`. A negative index counts from the end.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_select(tensor_ptr: i64, dim: i64, index: i64) -> i64 {
    let (axis, size) = axis_and_size(tensor_ptr, dim, "select");
    let start = if index < 0 { index + size } else { index };
    if !(0..size).contains(&start) {
        crate::nsl_log!(ERROR, "nsl", "nsl: tensor index out of bounds (index {index} for dim {axis} of size {size})");
        std::process::abort();
    }
    copy_axis_range(tensor_ptr, axis, start, 1, true)
}

/// `dim` as an axis of the tensor, and that axis's size.
fn axis_and_size(tensor_ptr: i64, dim: i64, op: &str) -> (usize, i64) {
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);
    let axis = if dim < 0 { tensor.ndim + dim } else { dim };
    if !(0..tensor.ndim).contains(&axis) {
        crate::nsl_log!(ERROR, "nsl", "nsl: {op}: dim {dim} is out of range for a tensor of {} dimension(s)", tensor.ndim);
        std::process::abort();
    }
    (axis as usize, unsafe { *tensor.shape.add(axis as usize) })
}

/// A copy of `len` positions of `axis` from `start` on, which must be in
/// range. `drop_axis` leaves the axis, then of length 1, out of the result.
fn copy_axis_range(tensor_ptr: i64, axis: usize, start: i64, len: i64, drop_axis: bool) -> i64 {
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);
    let out = if tensor.device > 0 {
        copy_axis_range_on_device(tensor_ptr, axis, start, len, drop_axis)
    } else {
        copy_axis_range_on_host(tensor, axis, start, len, drop_axis)
    };
    if autodiff::is_recording() {
        autodiff::maybe_record(autodiff::TapeOp::Slice {
            a: tensor_ptr,
            out,
            dim: axis as i64,
            start,
            input_shape: autodiff::tape_shape(tensor),
            dropped: drop_axis,
        });
    }
    out
}

fn copy_axis_range_on_host(tensor: &NslTensor, axis: usize, start: i64, len: i64, drop_axis: bool) -> i64 {
    super::assert_elementwise_byte_copy(tensor.dtype, "slice");
    let ndim = tensor.ndim as usize;
    let strides: Vec<i64> = (0..ndim).map(|i| unsafe { *tensor.strides.add(i) }).collect();
    let mut dims: Vec<i64> = (0..ndim).map(|i| unsafe { *tensor.shape.add(i) }).collect();
    dims[axis] = len;
    let total: i64 = dims.iter().product();

    let size = tensor.element_size();
    let data = alloc_preserved_dtype_buffer(tensor.dtype, total as usize);
    if total > 0 {
        // SAFETY: `start..start + len` lies inside the axis, so every index of
        // `dims`, moved by `start` along it, is an element of the tensor, and
        // `data` is a new buffer with a row-major slot for each.
        unsafe {
            copy_strided(
                (tensor.data as *const u8).add((start * strides[axis]) as usize * size),
                &strides,
                data as *mut u8,
                &row_major_strides(&dims),
                &dims,
                size,
            );
        }
    }

    if drop_axis {
        dims.remove(axis);
    }
    let shape = checked_alloc(dims.len() * std::mem::size_of::<i64>()) as *mut i64;
    unsafe { std::ptr::copy_nonoverlapping(dims.as_ptr(), shape, dims.len()) };
    let ndim = dims.len() as i64;
    let strides = NslTensor::compute_strides(shape, ndim);
    NslTensor::publish(Box::new(NslTensor::new(data, shape, strides, ndim, total, tensor.device, tensor.dtype, 1, 0)))
}

#[cfg(not(feature = "cuda"))]
fn copy_axis_range_on_device(_: i64, _: usize, _: i64, _: i64, _: bool) -> i64 {
    crate::fatal::cuda_not_compiled()
}

/// The device kernel copies f32. Anything else that is not being
/// differentiated, and an empty range, goes through the host.
#[cfg(feature = "cuda")]
fn copy_axis_range_on_device(tensor_ptr: i64, axis: usize, start: i64, len: i64, drop_axis: bool) -> i64 {
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);
    let through_host = len == 0 || (drop_axis && tensor.dtype != super::DTYPE_F32 && !autodiff::is_recording());
    let _untaped = autodiff::TapePause::new();
    if through_host {
        let host = super::nsl_tensor_to_device(tensor_ptr, 0);
        let copy = copy_axis_range_on_host(NslTensor::from_ptr_ref(host), axis, start, len, drop_axis);
        let out = super::nsl_tensor_to_device(copy, tensor.device as i64);
        super::nsl_tensor_free(host);
        super::nsl_tensor_free(copy);
        return out;
    }
    crate::cuda::assert_gpu_f32(tensor, "nsl_tensor_slice", "input");
    let kept = crate::cuda::gpu_slice_f32_with_shape(tensor_ptr, axis, start as usize, len as usize);
    if !drop_axis {
        return kept;
    }
    let dims = super::get_shape_vec(NslTensor::from_ptr_ref(kept));
    let shape = crate::list::nsl_list_new();
    for (i, &dim) in dims.iter().enumerate() {
        if i != axis {
            crate::list::nsl_list_push(shape, dim);
        }
    }
    let out = nsl_tensor_reshape(kept, shape);
    crate::list::nsl_list_free(shape);
    super::nsl_tensor_free(kept);
    out
}

/// Stack a list of same-shape tensors along a NEW dimension at position `dim`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_stack(list_ptr: i64, dim: i64) -> i64 {
    let list = NslList::from_ptr(list_ptr);
    let num_tensors = list.len as usize;
    assert!(num_tensors > 0, "nsl_tensor_stack: empty tensor list");

    // GPU redirect: if any tensor is on GPU, move all to CPU, stack, move result to GPU.
    let source_device = {
        let first = NslTensor::from_ptr_ref(list.peek(0));
        first.device
    };
    if source_device > 0 {
        let was_recording = autodiff::is_recording();
        let gpu_result = {
            // Pause the tape across the CPU redirect — the recursive CPU call
            // would otherwise record a node over the transfer temps below.
            let _pause = autodiff::TapePause::new();
            // Transfer all inputs to CPU
            let cpu_ptrs: Vec<i64> = (0..num_tensors)
                .map(|i| super::nsl_tensor_to_device(list.peek(i), 0))
                .collect();
            // Build a temporary NslList on the stack via the runtime list API
            let tmp_list = crate::list::nsl_list_new();
            for &cp in &cpu_ptrs {
                crate::list::nsl_list_push(tmp_list, cp);
            }
            let cpu_result = nsl_tensor_stack(tmp_list, dim);
            let gpu_result = super::nsl_tensor_to_device(cpu_result, source_device as i64);
            // Free temporaries
            super::nsl_tensor_free(cpu_result);
            for &cp in &cpu_ptrs {
                super::nsl_tensor_free(cp);
            }
            // Free temp list (NslList is just a heap allocation)
            crate::list::nsl_list_free(tmp_list);
            gpu_result
        };
        // Record the real op against the caller's GPU tensors (identity-only,
        // no refcount bumps — mirrors the CPU record site).
        if was_recording {
            let ptrs: Vec<i64> = (0..num_tensors)
                .map(|i| list.peek(i))
                .collect();
            autodiff::maybe_record(autodiff::TapeOp::Stack {
                inputs: ptrs,
                out: gpu_result,
                dim,
            });
        }
        return gpu_result;
    }

    // The inputs are read through their own strides, so a view needs no
    // row-major copy first.
    let inputs: Vec<&NslTensor> =
        (0..num_tensors).map(|i| NslTensor::from_ptr_ref(list.peek(i))).collect();
    let first = inputs[0];
    super::assert_elementwise_byte_copy(first.dtype, "nsl_tensor_stack");
    let in_ndim = first.ndim as usize;
    let out_ndim = (in_ndim + 1) as i64;

    let insert_pos = if dim < 0 {
        (dim + out_ndim) as usize
    } else {
        dim as usize
    };
    assert!(
        insert_pos <= in_ndim,
        "nsl_tensor_stack: dim {} out of range for ndim {}",
        dim, in_ndim
    );

    // Validate all tensors have the same shape
    for t in &inputs {
        assert_eq!(t.ndim as usize, in_ndim, "nsl_tensor_stack: ndim mismatch");
        assert_eq!(
            t.dtype,
            first.dtype,
            "nsl_tensor_stack: dtype mismatch ({} vs {})",
            t.dtype,
            first.dtype,
        );
        for axis in 0..in_ndim {
            let s1 = unsafe { *first.shape.add(axis) };
            let s2 = unsafe { *t.shape.add(axis) };
            assert_eq!(s1, s2, "nsl_tensor_stack: shape mismatch at axis {}: {} vs {}", axis, s1, s2);
        }
    }

    // Build output shape: insert num_tensors at insert_pos
    let out_shape = checked_alloc((out_ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
    for i in 0..insert_pos {
        unsafe { *out_shape.add(i) = *first.shape.add(i) };
    }
    unsafe { *out_shape.add(insert_pos) = num_tensors as i64 };
    for i in insert_pos..in_ndim {
        unsafe { *out_shape.add(i + 1) = *first.shape.add(i) };
    }

    let out_strides = NslTensor::compute_strides(out_shape, out_ndim);
    let out_len = NslTensor::total_elements(out_shape, out_ndim);

    let data = alloc_preserved_dtype_buffer(first.dtype, out_len as usize);
    if out_len > 0 {
        let (shape, _) = layout(first);
        // Where an input's axes land in the output: all but the new one.
        let mut dst_strides: Vec<i64> =
            (0..out_ndim as usize).map(|i| unsafe { *out_strides.add(i) }).collect();
        let step = dst_strides.remove(insert_pos) as usize;
        let elem = first.element_size();
        for (i, t) in inputs.iter().enumerate() {
            // SAFETY: `t` has `shape` (checked above) and its strides address
            // its buffer. Input `i` fills position `i` of the new axis of a
            // new buffer, which no other input writes.
            unsafe {
                copy_strided(
                    t.data as *const u8,
                    layout(t).1,
                    (data as *mut u8).add(i * step * elem),
                    &dst_strides,
                    shape,
                    elem,
                );
            }
        }
    }

    let out = Box::new(NslTensor::new(
        data,
        out_shape,
        out_strides,
        out_ndim,
        out_len,
        first.device,
        first.dtype,
        1,
        0,
    ));
    let out_ptr = NslTensor::publish(out);

    if autodiff::is_recording() {
        // No refcount bumps — identity-only (tape_ids after assign_ids)
        let ptrs: Vec<i64> = (0..num_tensors)
            .map(|i| list.peek(i))
            .collect();
        autodiff::maybe_record(autodiff::TapeOp::Stack {
            inputs: ptrs,
            out: out_ptr,
            dim,
        });
    }

    out_ptr
}

/// Broadcast tensor to target shape (zero-copy stride view).
///
/// Expanded dimensions get stride=0 so they read the same physical data.
/// The result tensor does NOT own its data — it shares the source's buffer.
/// The source tensor's refcount is bumped to keep it alive while the view exists.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_expand(tensor_ptr: i64, shape_list: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let list = NslList::from_ptr(shape_list);
    let target_ndim = list.len as usize;

    let mut target_shape: Vec<i64> = Vec::with_capacity(target_ndim);
    for i in 0..target_ndim {
        target_shape.push(list.peek(i));
    }

    let src_ndim = tensor.ndim as usize;
    if src_ndim > target_ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: expand: source ndim {} > target ndim {}",
            src_ndim, target_ndim
        );
        std::process::abort();
    }
    let pad = target_ndim.saturating_sub(src_ndim);

    // Validate: source dim must be 1 or match target
    for (i, &t) in target_shape.iter().enumerate() {
        let s = if i < pad { 1 } else { unsafe { *tensor.shape.add(i - pad) } };
        if s != 1 && s != t {
            crate::nsl_log!(ERROR, "nsl", "nsl: expand: cannot expand dim {} from {} to {}",
                i, s, t
            );
            std::process::abort();
        }
    }

    // Build output shape and strides (zero-copy: broadcast dims get stride=0)
    let out_shape = checked_alloc(target_ndim * std::mem::size_of::<i64>()) as *mut i64;
    let out_strides = checked_alloc(target_ndim * std::mem::size_of::<i64>()) as *mut i64;

    for (i, &t) in target_shape.iter().enumerate() {
        unsafe { *out_shape.add(i) = t };
        let src_dim_idx = i as isize - pad as isize;
        if src_dim_idx < 0 {
            // Padded leading dimension — no source data, stride=0
            unsafe { *out_strides.add(i) = 0 };
        } else {
            let s = unsafe { *tensor.shape.add(src_dim_idx as usize) };
            if s == 1 && t != 1 {
                // Broadcast: source dim is 1, target > 1 — stride=0 (zero-copy)
                unsafe { *out_strides.add(i) = 0 };
            } else {
                // Keep original stride from source tensor
                unsafe { *out_strides.add(i) = *tensor.strides.add(src_dim_idx as usize) };
            }
        }
    }

    let out_len = NslTensor::total_elements(out_shape, target_ndim as i64);

    // ZERO-COPY: share data pointer, bump the root owner's refcount to keep it alive.
    // Root-flattening: if the source is itself a view, follow data_owner to the true root
    // to avoid use-after-free if the intermediate view is freed first.
    let true_owner = if tensor.data_owner != 0 {
        let root = NslTensor::from_ptr(tensor.data_owner);
        root.refcount.fetch_add(1, Ordering::SeqCst);
        tensor.data_owner
    } else {
        tensor.refcount.fetch_add(1, Ordering::SeqCst);
        tensor_ptr
    };

    let out = Box::new(NslTensor::new(
        tensor.data,
        out_shape,
        out_strides,
        target_ndim as i64,
        out_len,
        tensor.device,
        tensor.dtype,
        0,
        true_owner,
    ));
    let out_ptr = NslTensor::publish(out);

    if autodiff::is_recording() {
        let original_shape = autodiff::tape_shape(tensor);
        autodiff::maybe_record(autodiff::TapeOp::Expand {
            input: tensor_ptr,
            out: out_ptr,
            original_shape,
        });
    }
    #[cfg(feature = "interop")]
    crate::trace::record(crate::trace::OpType::Expand, &[tensor_ptr], out_ptr, vec![]);

    out_ptr
}

/// Create a [seq_len, seq_len] causal attention mask.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_causal_mask(seq_len: i64) -> i64 {
    let n = seq_len as usize;
    let len = seq_len * seq_len;

    let out_shape = checked_alloc(2 * std::mem::size_of::<i64>()) as *mut i64;
    unsafe {
        *out_shape.add(0) = seq_len;
        *out_shape.add(1) = seq_len;
    }
    let out_strides = NslTensor::compute_strides(out_shape, 2);
    // Use f32 (dtype=1) to match attention scores dtype and avoid promotion overhead
    let data = checked_alloc((len as usize) * std::mem::size_of::<f32>()) as *mut f32;

    for i in 0..n {
        for j in 0..n {
            let val = if j <= i { 0.0_f32 } else { -1e9_f32 };
            unsafe { *data.add(i * n + j) = val };
        }
    }

    let out = Box::new(NslTensor::new(
        data as *mut c_void,
        out_shape,
        out_strides,
        2,
        len,
        0,
        1,
        1,
        0,
    ));
    NslTensor::publish(out)
}

/// Positions `[start, end)` of `dim`. A negative bound counts from the end,
/// and a bound past either end stops there.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_slice(tensor_ptr: i64, dim: i64, start: i64, end: i64) -> i64 {
    let (axis, size) = axis_and_size(tensor_ptr, dim, "slice");
    let clamp = |bound: i64| if bound < 0 { (size + bound).max(0) } else { bound.min(size) };
    let (start, end) = (clamp(start), clamp(end));
    copy_axis_range(tensor_ptr, axis, start, (end - start).max(0), false)
}

/// Concatenate a list of tensors along a dimension.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_cat(tensor_list: i64, dim: i64) -> i64 {
    let list = NslList::from_ptr(tensor_list);
    let num_tensors = list.len as usize;
    assert!(num_tensors > 0, "nsl_tensor_cat: empty tensor list");
    // Every input has the first one's dtype (C5 step 4).
    let first_dtype = NslTensor::from_ptr_ref(list.peek(0)).dtype;
    for i in 1..num_tensors {
        let dt = NslTensor::from_ptr_ref(list.peek(i)).dtype;
        if dt != first_dtype {
            crate::fatal::mixed_dtypes("nsl_tensor_cat", first_dtype, dt);
        }
    }

    // GPU redirect: if any tensor is on GPU, move all to CPU, cat, move result to GPU.
    let source_device = {
        let first = NslTensor::from_ptr_ref(list.peek(0));
        first.device
    };
    if source_device > 0 {
        let was_recording = autodiff::is_recording();
        let gpu_result = {
            // Pause the tape across the CPU redirect (see nsl_tensor_stack).
            let _pause = autodiff::TapePause::new();
            let cpu_ptrs: Vec<i64> = (0..num_tensors)
                .map(|i| super::nsl_tensor_to_device(list.peek(i), 0))
                .collect();
            let tmp_list = crate::list::nsl_list_new();
            for &cp in &cpu_ptrs {
                crate::list::nsl_list_push(tmp_list, cp);
            }
            let cpu_result = nsl_tensor_cat(tmp_list, dim);
            let gpu_result = super::nsl_tensor_to_device(cpu_result, source_device as i64);
            super::nsl_tensor_free(cpu_result);
            for &cp in &cpu_ptrs {
                super::nsl_tensor_free(cp);
            }
            crate::list::nsl_list_free(tmp_list);
            gpu_result
        };
        // Record the real op against the caller's GPU tensors (identity-only;
        // split sizes read from the originals along the normalized cat dim).
        if was_recording {
            let input_ptrs: Vec<i64> = (0..num_tensors)
                .map(|i| list.peek(i))
                .collect();
            let first = NslTensor::from_ptr_ref(input_ptrs[0]);
            let d = if dim < 0 { (first.ndim + dim) as usize } else { dim as usize };
            let split_sizes: Vec<i64> = input_ptrs
                .iter()
                .map(|&p| unsafe { *NslTensor::from_ptr_ref(p).shape.add(d) })
                .collect();
            autodiff::maybe_record(autodiff::TapeOp::Cat {
                inputs: input_ptrs,
                out: gpu_result,
                dim,
                split_sizes,
            });
        }
        return gpu_result;
    }

    // The inputs are read through their own strides, so a view needs no
    // row-major copy first.
    let inputs: Vec<&NslTensor> =
        (0..num_tensors).map(|i| NslTensor::from_ptr_ref(list.peek(i))).collect();
    let first = inputs[0];
    super::assert_elementwise_byte_copy(first.dtype, "nsl_tensor_cat");
    let ndim = first.ndim as usize;
    let d = if dim < 0 { (first.ndim + dim) as usize } else { dim as usize };
    assert!(d < ndim, "nsl_tensor_cat: dim {dim} out of range for ndim {ndim}");

    let mut split_sizes: Vec<i64> = Vec::with_capacity(num_tensors);
    let mut total_cat_dim: i64 = 0;

    for t in &inputs {
        assert_eq!(t.ndim as usize, ndim, "nsl_tensor_cat: ndim mismatch");
        let cat_size = unsafe { *t.shape.add(d) };
        split_sizes.push(cat_size);
        total_cat_dim += cat_size;
        for axis in 0..ndim {
            if axis != d {
                let s1 = unsafe { *first.shape.add(axis) };
                let s2 = unsafe { *t.shape.add(axis) };
                assert_eq!(s1, s2, "nsl_tensor_cat: shape mismatch at dim {axis}: {s1} vs {s2}");
            }
        }
    }

    let out_shape = checked_alloc(ndim * std::mem::size_of::<i64>()) as *mut i64;
    for i in 0..ndim {
        if i == d {
            unsafe { *out_shape.add(i) = total_cat_dim };
        } else {
            unsafe { *out_shape.add(i) = *first.shape.add(i) };
        }
    }
    let out_ndim = first.ndim;
    let out_dtype = first.dtype;
    let out_strides = NslTensor::compute_strides(out_shape, out_ndim);
    let out_len = NslTensor::total_elements(out_shape, out_ndim);

    let o_strides: Vec<i64> = (0..ndim)
        .map(|i| unsafe { *out_strides.add(i) })
        .collect();

    let data = alloc_preserved_dtype_buffer(out_dtype, out_len as usize);
    if out_len > 0 {
        let elem = first.element_size();
        let mut cat_offset: usize = 0;
        for (t, &sz) in inputs.iter().zip(&split_sizes) {
            let (shape, strides) = layout(t);
            // SAFETY: `t`'s strides address its buffer. Its shape is the
            // output's except along `d`, where it takes the `sz` positions from
            // `cat_offset` on; the inputs take disjoint ones of a new buffer.
            unsafe {
                copy_strided(
                    t.data as *const u8,
                    strides,
                    (data as *mut u8).add(cat_offset * o_strides[d] as usize * elem),
                    &o_strides,
                    shape,
                    elem,
                );
            }
            cat_offset += sz as usize;
        }
    }

    let out = Box::new(NslTensor::new(
        data,
        out_shape,
        out_strides,
        out_ndim,
        out_len,
        first.device,
        out_dtype,
        1,
        0,
    ));
    let out_ptr = NslTensor::publish(out);

    let input_ptrs: Vec<i64> = (0..num_tensors)
        .map(|i| list.peek(i))
        .collect();

    // No refcount bumps on inputs — identity-only (tape_ids after assign_ids)

    #[cfg(feature = "interop")]
    let trace_input_ptrs = input_ptrs.clone();

    if autodiff::is_recording() {
        autodiff::maybe_record(autodiff::TapeOp::Cat {
            inputs: input_ptrs,
            out: out_ptr,
            dim,
            split_sizes,
        });
    }

    #[cfg(feature = "interop")]
    crate::trace::record(crate::trace::OpType::Concat, &trace_input_ptrs, out_ptr, vec![("axis".to_string(), crate::trace::AttrValue::Int(d as i64))]);

    out_ptr
}

/// Fused rotate_half for RoPE (LLaMA-2 half-split variant):
/// rotate_half(x) = cat(-x[..., D/2:], x[..., :D/2], dim=-1)
///
/// For each contiguous chunk of `last_dim` elements in the flattened data:
///   output[0..half] = -input[half..last_dim]   (negate second half)
///   output[half..last_dim] = input[0..half]     (copy first half)
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_rotate_half(tensor_ptr: i64) -> i64 {
    if super::int_ops::host_int(tensor_ptr) {
        super::int_ops::refuse("rotate_half", tensor_ptr);
    }
    let t_check = NslTensor::from_ptr(tensor_ptr);
    let result = if t_check.device > 0 {
        #[cfg(feature = "cuda")]
        {
            crate::cuda::gpu_rotate_half_f32(tensor_ptr)
        }
        #[cfg(not(feature = "cuda"))]
        {
            crate::fatal::cuda_not_compiled();
        }
    } else if let Some(dtype) = halfprec::host_half(tensor_ptr) {
        halfprec::in_f32(dtype, [tensor_ptr], |[x]| nsl_tensor_rotate_half(x))
    } else {
        let t_c = nsl_tensor_contiguous(tensor_ptr);
        let tensor = NslTensor::from_ptr(t_c);
        let ndim = tensor.ndim as usize;

        if ndim == 0 {
            crate::nsl_log!(ERROR, "nsl", "nsl: rotate_half requires at least 1 dimension");
            std::process::abort();
        }

        let last_dim = unsafe { *tensor.shape.add(ndim - 1) } as usize;
        if !last_dim.is_multiple_of(2) {
            crate::nsl_log!(ERROR, "nsl", "nsl: rotate_half requires even last dimension, got {}",
                last_dim
            );
            std::process::abort();
        }
        let half = last_dim / 2;
        let total = tensor.len as usize;
        let num_chunks = total / last_dim;

        let shape = NslTensor::copy_shape(tensor.shape, tensor.ndim);
        let strides = NslTensor::compute_strides(shape, tensor.ndim);

        let data: *mut c_void = if tensor.dtype == 1 {
            let buf = checked_alloc(total * std::mem::size_of::<f32>()) as *mut f32;
            let src = tensor.data_f32();
            for chunk in 0..num_chunks {
                let base = chunk * last_dim;
                for i in 0..half {
                    unsafe { *buf.add(base + i) = -(*src.add(base + half + i)) };
                    unsafe { *buf.add(base + half + i) = *src.add(base + i) };
                }
            }
            buf as *mut c_void
        } else {
            let buf = checked_alloc(total * std::mem::size_of::<f64>()) as *mut f64;
            let src = tensor.data_f64();
            for chunk in 0..num_chunks {
                let base = chunk * last_dim;
                for i in 0..half {
                    unsafe { *buf.add(base + i) = -(*src.add(base + half + i)) };
                    unsafe { *buf.add(base + half + i) = *src.add(base + i) };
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
            tensor.device,
            tensor.dtype,
            1,
            0,
        ));
        let result = NslTensor::publish(result);
        nsl_tensor_free(t_c);
        result
    };

    if crate::autodiff::is_recording() {
        crate::autodiff::maybe_record(crate::autodiff::TapeOp::RotateHalf {
            a: tensor_ptr, out: result,
        });
    }
    result
}

/// Fused RoPE-backward `neg(rotate_half(x))` (mfu-fusion C2): one op where
/// source-AD's `RotateHalfBackward` used to emit `rotate_half` + `Neg`.
///
/// The composition, spelled against [`nsl_tensor_rotate_half`]'s actual
/// layout (NOT a textbook formula — rotate_half negates the SECOND-half
/// *source* values into the first-half outputs):
///
/// ```text
///   rotate_half: out[..h] = -in[h..],  out[h..] =  in[..h]
///   then neg:    out[..h] =  in[h..],  out[h..] = -in[..h]
/// ```
///
/// f32/f64 negation is a pure sign-bit flip, so writing `in[h..]` directly
/// (the two flips cancel) and `-in[..h]` (one flip) is bit-identical to
/// running the two ops, element for element — including NaN payloads and
/// signed zeros.
///
/// ADJOINT-ONLY: emitted by codegen exclusively inside the source-AD
/// backward. There is no tape rule for the fused form, so it refuses under
/// an armed tape rather than silently dropping an edge (the #396 class).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_rotate_half_neg(tensor_ptr: i64) -> i64 {
    assert!(
        !crate::autodiff::is_recording(),
        "nsl_tensor_rotate_half_neg: called while the autodiff tape is \
         recording; this adjoint-only op has no tape rule (use \
         nsl_tensor_rotate_half + nsl_tensor_neg on taped paths)"
    );
    let t_check = NslTensor::from_ptr(tensor_ptr);
    if t_check.device > 0 {
        #[cfg(feature = "cuda")]
        {
            return crate::cuda::gpu_rotate_half_neg_f32(tensor_ptr);
        }
        #[cfg(not(feature = "cuda"))]
        {
            crate::fatal::cuda_not_compiled();
        }
    }
    if let Some(dtype) = halfprec::host_half(tensor_ptr) {
        return halfprec::in_f32(dtype, [tensor_ptr], |[x]| nsl_tensor_rotate_half_neg(x));
    }
    let t_c = nsl_tensor_contiguous(tensor_ptr);
    let tensor = NslTensor::from_ptr(t_c);
    let ndim = tensor.ndim as usize;

    if ndim == 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: rotate_half_neg requires at least 1 dimension");
        std::process::abort();
    }

    let last_dim = unsafe { *tensor.shape.add(ndim - 1) } as usize;
    if !last_dim.is_multiple_of(2) {
        crate::nsl_log!(ERROR, "nsl", "nsl: rotate_half_neg requires even last dimension, got {}",
            last_dim
        );
        std::process::abort();
    }
    let half = last_dim / 2;
    let total = tensor.len as usize;
    let num_chunks = total / last_dim;

    let shape = NslTensor::copy_shape(tensor.shape, tensor.ndim);
    let strides = NslTensor::compute_strides(shape, tensor.ndim);

    let data: *mut c_void = if tensor.dtype == 1 {
        let buf = checked_alloc(total * std::mem::size_of::<f32>()) as *mut f32;
        let src = tensor.data_f32();
        for chunk in 0..num_chunks {
            let base = chunk * last_dim;
            for i in 0..half {
                unsafe { *buf.add(base + i) = *src.add(base + half + i) };
                unsafe { *buf.add(base + half + i) = -(*src.add(base + i)) };
            }
        }
        buf as *mut c_void
    } else {
        let buf = checked_alloc(total * std::mem::size_of::<f64>()) as *mut f64;
        let src = tensor.data_f64();
        for chunk in 0..num_chunks {
            let base = chunk * last_dim;
            for i in 0..half {
                unsafe { *buf.add(base + i) = *src.add(base + half + i) };
                unsafe { *buf.add(base + half + i) = -(*src.add(base + i)) };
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
        tensor.device,
        tensor.dtype,
        1,
        0,
    ));
    let result = NslTensor::publish(result);
    nsl_tensor_free(t_c);
    result
}

/// Materialize a non-contiguous tensor (e.g. from `expand`) into a contiguous copy.
///
/// If the tensor is already contiguous (strides match row-major layout), the same
/// pointer is returned with its refcount bumped (zero-copy fast path).
/// Otherwise a new tensor is allocated with data copied element-by-element
/// using multi-dimensional coordinate decomposition over the source strides.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_contiguous(tensor_ptr: i64) -> i64 {
    let t = NslTensor::from_ptr(tensor_ptr);

    // Already row-major: nothing to materialize. (Checked in place — this
    // runs twice per CPU elementwise op, and allocating the expected strides
    // to compare them was two of that op's heap allocations.)
    if t.strides_are_row_major() {
        // Already contiguous -- bump refcount, return same pointer
        t.refcount.fetch_add(1, Ordering::SeqCst);
        return tensor_ptr;
    }

    // A materializing contiguous must still be DIFFERENTIABLE on the tape:
    // the copy carries a fresh tape_id, so without a recorded node the
    // graph silently disconnects here and everything upstream gets NO
    // gradient. This is not hypothetical — the GQA KV path is
    // `expand(...).contiguous().reshape(...)` (stdlib gqa.nsl) while Q goes
    // through no contiguous, so under tape AD every K/V projection trained
    // with EXACTLY ZERO gradient (caught by the item-5 AD differential's
    // per-parameter checksums; the loss curves alone looked healthy). A
    // same-shape Reshape is the established metadata-only relabel — the
    // backward passes the gradient through unchanged (see the identity
    // dropout arm in tensor/mod.rs for the precedent).
    let record_relabel = |out: i64| {
        #[cfg(feature = "interop")]
        crate::trace::record(crate::trace::OpType::Identity, &[tensor_ptr], out, vec![]);
        if autodiff::is_recording() {
            let input_shape = autodiff::tape_shape(t);
            autodiff::maybe_record(autodiff::TapeOp::Reshape {
                a: tensor_ptr,
                out,
                input_shape,
            });
        }
        out
    };

    // GPU path: native on-device strided copy kernel (no CPU round-trip)
    if t.device > 0 {
        #[cfg(feature = "cuda")]
        {
            // Refuse rather than fall through to the CPU arm below. That arm
            // IS dtype-correct (`alloc_preserved_dtype_buffer` +
            // `copy_strided`), which reads as though a non-f32 GPU tensor
            // could simply take it — it cannot. The buffer it allocates is
            // HOST memory (`checked_alloc`) while device memory here is plain
            // `cuMemAlloc_v2`, not managed: the copy would read a device
            // address from the host and segfault, and the tensor it publishes carries
            // `t.device` over host storage. So the honest options are refuse
            // or add a real strided-copy kernel for 16-bit dtypes; this is
            // the former.
            //
            // Only NON-contiguous GPU tensors reach here — the contiguous
            // fast path returned above with a refcount bump — so this refuses
            // exactly the cases `gpu_strided_copy_f32` would have read at
            // 4 bytes per element out of a 2-byte-per-element allocation.
            // bf16 activation storage: transposes, reshapes and GQA expands
            // of bf16 activations (2-byte elements, `cuda::storage_copy`).
            if t.dtype == crate::tensor::DTYPE_BF16 {
                return record_relabel(crate::cuda::storage_copy::contiguous_bf16(tensor_ptr));
            }
            crate::cuda::assert_gpu_f32(t, "nsl_tensor_contiguous", "input");
            return record_relabel(crate::cuda::gpu_strided_copy_f32(tensor_ptr));
        }
        #[cfg(not(feature = "cuda"))]
        {
            // Fallback: CPU round-trip
            let cpu_t = super::nsl_tensor_to_device(tensor_ptr, 0);
            let gpu_contig = super::nsl_tensor_to_device(cpu_t, t.device as i64);
            super::nsl_tensor_free(cpu_t);
            return record_relabel(gpu_contig);
        }
    }

    super::assert_elementwise_byte_copy(t.dtype, "nsl_tensor_contiguous");
    let shape = NslTensor::copy_shape(t.shape, t.ndim);
    let out_strides = NslTensor::compute_strides(shape, t.ndim);
    let (src_shape, src_strides) = layout(t);
    assert_eq!(NslTensor::total_elements(shape, t.ndim), t.len, "nsl_tensor_contiguous: len does not match shape");
    let data = alloc_preserved_dtype_buffer(t.dtype, t.len as usize);
    // SAFETY: the tensor's strides address its own buffer for every index of
    // its shape, and `data` is a new buffer with a row-major slot for each.
    unsafe {
        copy_strided(
            t.data as *const u8,
            src_strides,
            data as *mut u8,
            &row_major_strides(src_shape),
            src_shape,
            t.element_size(),
        );
    }
    let result = Box::new(NslTensor::new(
        data,
        shape,
        out_strides,
        t.ndim,
        t.len,
        t.device,
        t.dtype,
        1,
        0,
    ));
    record_relabel(NslTensor::publish(result))
}

#[cfg(test)]
mod rotate_half_neg_tests {
    use super::*;

    fn f32_tensor(shape: &[i64], vals: &[f32]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(shape, 1);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in vals.iter().enumerate() {
            unsafe { *t.data_f32().add(i) = *v };
        }
        ptr
    }

    fn f64_tensor(shape: &[i64], vals: &[f64]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(shape, 0);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in vals.iter().enumerate() {
            unsafe { *t.data_f64().add(i) = *v };
        }
        ptr
    }

    /// CPU `rotate_half_neg(x)` must be byte-equal to `neg(rotate_half(x))`
    /// on every element — including signed zeros (which value-equality would
    /// miss), across several shapes with odd leading dims and the minimal
    /// last_dim=2 case.
    #[test]
    fn cpu_rotate_half_neg_matches_neg_of_rotate_half_f32() {
        let shapes: &[&[i64]] = &[&[3, 4], &[5, 2], &[1, 6], &[2, 3, 4]];
        for shape in shapes {
            let n: i64 = shape.iter().product();
            // Deterministic values incl. 0.0 and -0.0 so a dropped sign flip
            // on a zero cannot pass a value-compare.
            let vals: Vec<f32> = (0..n)
                .map(|i| match i % 5 {
                    0 => 0.0,
                    1 => -0.0,
                    _ => ((i as f32) * 0.37 - 1.5) * if i % 2 == 0 { 1.0 } else { -1.0 },
                })
                .collect();
            let x1 = f32_tensor(shape, &vals);
            let fused = nsl_tensor_rotate_half_neg(x1);
            let x2 = f32_tensor(shape, &vals);
            let rot = nsl_tensor_rotate_half(x2);
            let composed = crate::tensor::arithmetic::nsl_tensor_neg(rot);
            let ft = NslTensor::from_ptr(fused);
            let ct = NslTensor::from_ptr(composed);
            assert_eq!(ft.len, ct.len);
            for i in 0..ft.len as usize {
                let f = unsafe { *ft.data_f32().add(i) };
                let c = unsafe { *ct.data_f32().add(i) };
                assert_eq!(
                    f.to_bits(),
                    c.to_bits(),
                    "shape {shape:?} elem {i}: fused {f} vs composed {c}"
                );
            }
            for p in [x1, x2, rot, composed, fused] {
                nsl_tensor_free(p);
            }
        }
    }

    /// Same parity on the f64 CPU arm (CPU adjoint values are f64 when the
    /// whole chain runs on host).
    #[test]
    fn cpu_rotate_half_neg_matches_neg_of_rotate_half_f64() {
        let shape: &[i64] = &[3, 6];
        let vals: Vec<f64> = (0..18).map(|i| (i as f64) * 0.25 - 2.0).collect();
        let x1 = f64_tensor(shape, &vals);
        let fused = nsl_tensor_rotate_half_neg(x1);
        let x2 = f64_tensor(shape, &vals);
        let rot = nsl_tensor_rotate_half(x2);
        let composed = crate::tensor::arithmetic::nsl_tensor_neg(rot);
        let ft = NslTensor::from_ptr(fused);
        let ct = NslTensor::from_ptr(composed);
        for i in 0..ft.len as usize {
            let f = unsafe { *ft.data_f64().add(i) };
            let c = unsafe { *ct.data_f64().add(i) };
            assert_eq!(f.to_bits(), c.to_bits(), "elem {i}: fused {f} vs composed {c}");
        }
        for p in [x1, x2, rot, composed, fused] {
            nsl_tensor_free(p);
        }
    }
}

#[cfg(test)]
mod reshape_dims_tests {
    use super::resolve_reshape_dims;

    #[test]
    fn one_minus_one_takes_what_is_left() {
        assert_eq!(resolve_reshape_dims(&[2, -1], 12), Ok(vec![2, 6]));
        assert_eq!(resolve_reshape_dims(&[-1], 12), Ok(vec![12]));
        assert_eq!(resolve_reshape_dims(&[3, -1, 2], 12), Ok(vec![3, 2, 2]));
        // no elements: -1 is 0 as long as the rest does not multiply to 0
        assert_eq!(resolve_reshape_dims(&[-1, 4], 0), Ok(vec![0, 4]));
        assert_eq!(resolve_reshape_dims(&[], 1), Ok(vec![]));
        assert_eq!(resolve_reshape_dims(&[3, 4], 12), Ok(vec![3, 4]));
    }

    #[test]
    fn a_shape_that_cannot_be_inferred_or_filled_is_refused() {
        let refusal = |dims: &[i64], len| resolve_reshape_dims(dims, len).unwrap_err();
        assert!(refusal(&[-1, -1], 4).contains("only one dimension can be -1"));
        // two negatives used to multiply to the right size and be accepted
        assert!(refusal(&[-2, -6], 12).contains("-2 is not a valid dimension"));
        assert!(refusal(&[5, -1], 12).contains("cannot reshape tensor of size 12 into shape [5, -1]"));
        assert!(refusal(&[0, -1], 12).contains("cannot reshape"));
        assert!(refusal(&[0, -1], 0).contains("ambiguous"));
        assert!(refusal(&[5, 2], 12).contains("into shape of size 10"));
        assert!(refusal(&[i64::MAX, 3], 12).contains("overflow"));
    }
}
