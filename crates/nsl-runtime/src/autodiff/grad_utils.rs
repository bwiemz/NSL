use std::collections::HashMap;
use std::ffi::c_void;

use crate::tensor::precision_cast::convert_untaped;
use crate::tensor::halfprec;
use crate::tensor::reduction::around_axis;
use crate::tensor::strided_copy::{copy_strided, layout, row_major_strides};
use crate::tensor::{DTYPE_BF16, DTYPE_F32, DTYPE_FP16};
use crate::tensor::{
    nsl_tensor_add as tensor_add,
    nsl_tensor_clone as tensor_clone,
    nsl_tensor_free as tensor_free,
    nsl_tensor_ones_like as nsl_tensor_ones_like,
    nsl_tensor_sum_dim,
    nsl_tensor_to_device,
    NslTensor,
};

use super::TapePause;

/// Create a tensor of ones with the same shape and device as the given tensor.
pub(crate) fn ones_like(tensor_ptr: i64) -> i64 {
    nsl_tensor_ones_like(tensor_ptr)
}

/// A gradient as the backward walk holds it: an f16 or bf16 one as f32, so
/// that the sum of a tensor's gradients, and every rule that reads it, are
/// rounded only once, at the end. Consumes `grad`.
pub(crate) fn widen_grad(grad: i64) -> i64 {
    if halfprec::host_half(grad).is_none() {
        return grad;
    }
    let wide = halfprec::widen(grad);
    tensor_free(grad);
    wide
}

/// Accumulate gradient: grads[key] += grad_tensor.
/// If key doesn't exist yet, set it directly. If it does, add and free the old/input tensors.
pub(crate) fn accumulate_grad(grads: &mut HashMap<i64, i64>, key: i64, grad_tensor: i64) {
    let grad_tensor = widen_grad(grad_tensor);
    if let Some(existing) = grads.get(&key) {
        let old = *existing;
        // Pause recording to avoid taping gradient computation ops
        crate::context::with_tape_mut(|t| t.pause_depth += 1);
        let summed = tensor_add(old, grad_tensor, 0);
        crate::context::with_tape_mut(|t| t.pause_depth -= 1);
        tensor_free(old);
        tensor_free(grad_tensor);
        grads.insert(key, summed);
    } else {
        grads.insert(key, grad_tensor);
    }
}

/// Create a tensor with the given shape, filled with `fill`, and a specified dtype.
pub(crate) fn create_tensor_with_shape_dtype(shape: &[i64], fill: f64, dtype: u16) -> i64 {
    use crate::memory::checked_alloc_zeroed;

    let ndim = shape.len() as i64;
    let mut total: i64 = 1;
    for &s in shape {
        total *= s;
    }

    let shape_ptr = crate::memory::checked_alloc(std::mem::size_of_val(shape)) as *mut i64;
    for (i, &s) in shape.iter().enumerate() {
        unsafe { *shape_ptr.add(i) = s };
    }
    let strides = NslTensor::compute_strides(shape_ptr, ndim);

    let elem_size = if halfprec::is_half(dtype) {
        std::mem::size_of::<u16>()
    } else if dtype == 1 {
        std::mem::size_of::<f32>()
    } else {
        std::mem::size_of::<f64>()
    };
    let data_size = (total as usize) * elem_size;
    let data_raw: *mut c_void = if halfprec::is_half(dtype) {
        let data = crate::memory::checked_alloc(data_size) as *mut u16;
        let element = halfprec::bits(fill, dtype);
        for i in 0..total as usize {
            unsafe { *data.add(i) = element };
        }
        data as *mut c_void
    } else if fill == 0.0 {
        checked_alloc_zeroed(data_size) as *mut c_void
    } else if dtype == 1 {
        let data = crate::memory::checked_alloc(data_size) as *mut f32;
        for i in 0..total as usize {
            unsafe { *data.add(i) = fill as f32 };
        }
        data as *mut c_void
    } else {
        let data = crate::memory::checked_alloc(data_size) as *mut f64;
        for i in 0..total as usize {
            unsafe { *data.add(i) = fill };
        }
        data as *mut c_void
    };

    let tensor = Box::new(NslTensor::new(
        data_raw,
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

/// Like `create_tensor_with_shape_dtype` but allocates data in device memory when device > 0.
/// Uses memcpy_htod for initialization since device memory is not CPU-accessible.
pub(crate) fn create_tensor_with_shape_dtype_device(shape: &[i64], fill: f64, dtype: u16, device: u8) -> i64 {
    if device == 0 {
        return create_tensor_with_shape_dtype(shape, fill, dtype);
    }

    let ndim = shape.len() as i64;
    let mut total: i64 = 1;
    for &s in shape {
        total *= s;
    }

    let shape_ptr = crate::memory::checked_alloc(std::mem::size_of_val(shape)) as *mut i64;
    for (i, &s) in shape.iter().enumerate() {
        unsafe { *shape_ptr.add(i) = s };
    }
    let strides = NslTensor::compute_strides(shape_ptr, ndim);

    let elem_size = if dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let data_size = (total as usize) * elem_size;

    let data_raw: *mut c_void = {
        #[cfg(feature = "cuda")]
        {
            // Allocate device memory and initialize via explicit memcpy
            let ptr = crate::cuda::inner::alloc_managed(data_size);
            if fill == 0.0 {
                crate::cuda::inner::memset_d8(ptr, data_size);
            } else {
                // Build fill data on CPU, then copy to device
                let staging = crate::memory::checked_alloc(data_size);
                if dtype == 1 {
                    let fptr = staging as *mut f32;
                    for i in 0..total as usize {
                        unsafe { *fptr.add(i) = fill as f32 };
                    }
                } else {
                    let fptr = staging as *mut f64;
                    for i in 0..total as usize {
                        unsafe { *fptr.add(i) = fill };
                    }
                }
                crate::cuda::inner::memcpy_htod(ptr, staging as *const c_void, data_size);
                unsafe { crate::memory::checked_free(staging, data_size); }
            }
            ptr
        }
        #[cfg(not(feature = "cuda"))]
        {
            if fill == 0.0 {
                crate::memory::checked_alloc_zeroed(data_size) as *mut c_void
            } else if dtype == 1 {
                let data = crate::memory::checked_alloc(data_size) as *mut f32;
                for i in 0..total as usize {
                    unsafe { *data.add(i) = fill as f32 };
                }
                data as *mut c_void
            } else {
                let data = crate::memory::checked_alloc(data_size) as *mut f64;
                for i in 0..total as usize {
                    unsafe { *data.add(i) = fill };
                }
                data as *mut c_void
            }
        }
    };

    let tensor = Box::new(NslTensor::new(
        data_raw,
        shape_ptr,
        strides,
        ndim,
        total,
        device,
        dtype,
        1,
        0,
    ));
    Box::into_raw(tensor) as i64
}

/// Reshape a tensor to the given shape by deep-copying its data with new shape metadata.
/// The element count must match (panics otherwise).
pub(crate) fn reshape_to_shape(tensor_ptr: i64, shape: &[i64]) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    // Device bounce (see broadcast_grad_along_dim): the memcpy below reads
    // tensor.data through a HOST pointer, and it previously published the
    // host copy as device-resident — the Unsqueeze/Expand GPU tape
    // backward would either segfault or hand a bogus device pointer to the
    // next kernel (review finding: the same class as the
    // scatter_gather_grad bounce this commit added).
    if tensor.device > 0 {
        let device = tensor.device as i64;
        let cpu_t = nsl_tensor_to_device(tensor_ptr, 0);
        let cpu_out = reshape_to_shape(cpu_t, shape);
        let gpu_out = nsl_tensor_to_device(cpu_out, device);
        tensor_free(cpu_t);
        tensor_free(cpu_out);
        return gpu_out;
    }
    let ndim = shape.len() as i64;
    let total: i64 = shape.iter().product();
    assert_eq!(total, tensor.len, "reshape_to_shape: size mismatch {} vs {}", total, tensor.len);

    let shape_ptr = crate::memory::checked_alloc(std::mem::size_of_val(shape)) as *mut i64;
    for (i, &s) in shape.iter().enumerate() {
        unsafe { *shape_ptr.add(i) = s; }
    }
    let strides = NslTensor::compute_strides(shape_ptr, ndim);

    // The memcpy below copies the buffer in storage order under fresh
    // row-major strides: right only for a row-major source. The Unsqueeze arm
    // hands this a strided gradient view when a `.transpose` follows the op.
    let data_size = (total as usize) * tensor.element_size();
    let data = crate::memory::checked_alloc(data_size);
    crate::tensor::with_row_major([tensor_ptr], |[src]| {
        let src = NslTensor::from_ptr(src);
        unsafe { std::ptr::copy_nonoverlapping(src.data as *const u8, data, data_size); }
    });

    let new_tensor = Box::new(NslTensor::new(
        data as *mut std::ffi::c_void,
        shape_ptr,
        strides,
        ndim,
        total,
        tensor.device,
        tensor.dtype,
        1,
        0,
    ));
    Box::into_raw(new_tensor) as i64
}

/// Reduce a gradient to match the original input shape after broadcasting.
/// If grad has shape [10, 256] but original input was [10, 1], sum along dim 1 with keepdim.
/// If grad has ndim 2 but original was ndim 1, reduce and squeeze appropriately.
pub(crate) fn reduce_grad_for_broadcast(grad_ptr: i64, orig_shape: &[i64]) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let grad_ndim = grad.ndim as usize;
    let orig_ndim = orig_shape.len();

    // Build the right-aligned original shape padded with 1s
    let mut orig_padded = vec![1i64; grad_ndim];
    for i in 0..orig_ndim {
        orig_padded[grad_ndim - orig_ndim + i] = orig_shape[i];
    }

    // Check which dims were broadcast (orig was 1 but grad is > 1)
    let grad_shape: Vec<i64> = (0..grad_ndim)
        .map(|i| unsafe { *grad.shape.add(i) })
        .collect();

    // If shapes already match, return clone
    if grad_shape == orig_shape {
        return tensor_clone(grad_ptr);
    }

    // Sum along the dimensions that were broadcast (where orig was 1 but grad
    // is not), including leading dims orig does not have (padded with 1). A
    // sum only reads its input, so a host gradient is not copied first (a
    // device one is, as it always was). An empty broadcast dim is summed too
    // on the host: it gives the zeros of the original shape. The pause keeps
    // these sums off the tape of a caller that is recording, where the
    // gradient they start from has no producer.
    let _untaped = TapePause::new();
    let host = grad.device == 0;
    let mut result = if host { grad_ptr } else { tensor_clone(grad_ptr) };
    for d in 0..grad_ndim {
        if orig_padded[d] == 1 && (grad_shape[d] > 1 || (grad_shape[d] == 0 && host)) {
            let old = result;
            // Sum along dim d, keepdim=true to maintain ndim
            result = nsl_tensor_sum_dim(result, d as i64, 1);
            if old != grad_ptr {
                tensor_free(old);
            }
        }
    }
    // Nothing to sum: the caller owns the result, and the squeeze below
    // rewrites its header, so it has to be a tensor of its own.
    if result == grad_ptr {
        result = tensor_clone(grad_ptr);
    }

    // If orig had fewer dims, squeeze the leading dims. After the keepdim
    // sums above, every leading (padded) dim of `result` is 1 and the
    // element count equals product(orig_shape), so the squeeze is a pure
    // METADATA rewrite on the freshly-owned clone — no data movement.
    //
    // Deferral-closure 2026-07-14: the previous implementation byte-copied
    // `res.data` through HOST memory into a new tensor hard-coded to
    // `device=0`. That (a) was UB for a GPU-resident grad (dereferencing a
    // device pointer on the host) and (b) was the ONLY backward reduction
    // that injected a fresh CPU tensor into a GPU run's gradient graph —
    // the root of the CPU-f64 gamma-chain smell the add_inplace
    // reconciling front door papered over.
    if orig_ndim < grad_ndim {
        let res = NslTensor::from_ptr(result);
        debug_assert!(
            res.is_contiguous(),
            "reduce_grad_for_broadcast: clone/sum output must be contiguous"
        );
        let mut total: i64 = 1;
        for &s in orig_shape {
            total *= s;
        }
        debug_assert_eq!(
            total, res.len,
            "reduce_grad_for_broadcast: leading dims not fully reduced before squeeze"
        );
        // Swap in freshly-sized shape/strides arrays and release the old
        // ones AT THEIR TRUE SIZE — `checked_free` builds a Layout from
        // the size it is handed, so shrinking `ndim` in place and letting
        // the tensor's destructor free `grad_ndim`-sized arrays with an
        // `orig_ndim` size would be a Layout-mismatched dealloc (UB, and
        // the fuzz harness's byte accounting catches it as a leak).
        let elem = std::mem::size_of::<i64>();
        let new_shape = crate::memory::checked_alloc(std::mem::size_of_val(orig_shape)) as *mut i64;
        for (i, &s) in orig_shape.iter().enumerate() {
            unsafe { *new_shape.add(i) = s };
        }
        let new_strides = NslTensor::compute_strides(new_shape, orig_ndim as i64);
        unsafe {
            crate::memory::checked_free(res.shape as *mut u8, grad_ndim * elem);
            crate::memory::checked_free(res.strides as *mut u8, grad_ndim * elem);
        }
        res.shape = new_shape;
        res.strides = new_strides;
        res.ndim = orig_ndim as i64;
        return result;
    }

    result
}

/// Broadcast a gradient tensor along a reduced dimension back to input_shape.
/// grad has the reduced shape -- `dim` removed, or kept as size 1 by a keepdim
/// reduction -- and is expanded along `dim` to match input_shape.
pub(crate) fn broadcast_grad_along_dim(grad_ptr: i64, input_shape: &[i64], dim: usize) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    // Device bounce: the loop below reads grad data through host pointers.
    // GPU grads round-trip through the CPU and the result returns to the
    // grad's device (maxpool2d_backward pattern).
    if grad.device > 0 {
        let device = grad.device as i64;
        let cpu_g = nsl_tensor_to_device(grad_ptr, 0);
        let cpu_out = broadcast_grad_along_dim(cpu_g, input_shape, dim);
        let gpu_out = nsl_tensor_to_device(cpu_out, device);
        tensor_free(cpu_g);
        tensor_free(cpu_out);
        return gpu_out;
    }
    // The loop indexes the gradient by row-major strides computed from its
    // shape, which a strided view (a keepdim output transposed before the
    // loss) does not have.
    crate::tensor::with_row_major([grad_ptr], |[g]| {
        broadcast_grad_along_dim_host(g, input_shape, dim)
    })
}

/// `broadcast_grad_along_dim`'s host loop; the gradient row-major
/// (`with_row_major`).
fn broadcast_grad_along_dim_host(grad_ptr: i64, input_shape: &[i64], dim: usize) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let ndim = input_shape.len();
    let grad_dtype = grad.dtype;

    assert!(grad_dtype <= 1, "broadcast_grad_along_dim: gradient dtype {grad_dtype} is not f32 or f64");

    // Create output with input_shape, matching grad dtype
    let out_ptr = create_tensor_with_shape_dtype(input_shape, 0.0, grad_dtype);
    let out = NslTensor::from_ptr(out_ptr);

    // Read the gradient with its own axes, standing still along `dim`: a
    // keepdim gradient still has that (size-1) axis, a squeezed one does not.
    let (grad_shape, _) = layout(grad);
    let grad_strides = row_major_strides(grad_shape);
    let keepdim = grad_shape.len() == ndim;
    let mut gi = 0;
    let src_strides: Vec<i64> = (0..ndim)
        .map(|d| {
            if d == dim {
                gi += usize::from(keepdim);
                0
            } else {
                gi += 1;
                grad_strides[gi - 1]
            }
        })
        .collect();

    if out.len > 0 {
        let last: i64 = input_shape.iter().zip(&src_strides).map(|(&n, &step)| (n - 1) * step).sum();
        assert!(last < grad.len, "broadcast_grad_along_dim: the gradient is smaller than the reduced shape");
        // SAFETY: the largest source offset is `last`, inside the gradient by
        // the assert, and the output is a new row-major buffer of `input_shape`.
        unsafe {
            copy_strided(
                grad.data as *const u8,
                &src_strides,
                out.data as *mut u8,
                &row_major_strides(input_shape),
                input_shape,
                grad.element_size(),
            );
        }
    }

    out_ptr
}

/// Scatter gradient to argmax positions for ReduceMax backward.
pub(crate) fn scatter_grad_to_argmax(
    grad_ptr: i64,
    input_shape: &[i64],
    dim: usize,
    argmax: &[usize],
) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    // Device bounce (see broadcast_grad_along_dim).
    if grad.device > 0 {
        let device = grad.device as i64;
        let cpu_g = nsl_tensor_to_device(grad_ptr, 0);
        let cpu_out = scatter_grad_to_argmax(cpu_g, input_shape, dim, argmax);
        let gpu_out = nsl_tensor_to_device(cpu_out, device);
        tensor_free(cpu_g);
        tensor_free(cpu_out);
        return gpu_out;
    }
    // The host loop adds f32 or f64. The gradient of an fp16 / bf16
    // `x.max(1)` goes through f32, which holds each of its values.
    let half = grad.dtype;
    if matches!(half, DTYPE_FP16 | DTYPE_BF16) {
        let wide = convert_untaped(grad_ptr, DTYPE_F32);
        let spread = scatter_grad_to_argmax(wide, input_shape, dim, argmax);
        let out = convert_untaped(spread, half);
        tensor_free(wide);
        tensor_free(spread);
        return out;
    }
    // The loop reads gradient element i linearly against `argmax[i]` (indexed
    // by the output's LOGICAL position); a strided gradient view (the output
    // transposed before the loss) is not in that order.
    crate::tensor::with_row_major([grad_ptr], |[g]| {
        scatter_grad_to_argmax_host(g, input_shape, dim, argmax)
    })
}

/// `scatter_grad_to_argmax`'s host loop; the gradient row-major
/// (`with_row_major`).
fn scatter_grad_to_argmax_host(
    grad_ptr: i64,
    input_shape: &[i64],
    dim: usize,
    argmax: &[usize],
) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let grad_dtype = grad.dtype;
    // Create zero output with input_shape, matching grad dtype
    let out_ptr = create_tensor_with_shape_dtype(input_shape, 0.0, grad_dtype);
    let out = NslTensor::from_ptr(out_ptr);
    // A maximum over an empty axis has nowhere to send its gradient.
    if out.len == 0 {
        return out_ptr;
    }

    // Gradient `c` belongs to lane `c` of the reduction, kept axis or not.
    let (outer, n, inner) = around_axis(input_shape, dim);
    assert!(argmax.len() == outer * inner, "reduce_max backward: one position per output");
    let lanes = argmax.iter().enumerate().take(grad.len as usize);
    let at = |c: usize, k: usize| {
        assert!(k < n, "reduce_max backward: position {k} past the axis");
        (c / inner * n + k) * inner + c % inner
    };
    // `+=` onto the zeros, so a -0.0 gradient lands as +0.0.
    // SAFETY (both loops): `c` is below `grad.len`, and `at` is below
    // `outer * n * inner`, the output's size.
    if grad_dtype == 1 {
        for (c, &k) in lanes {
            unsafe { *out.data_f32().add(at(c, k)) += *grad.data_f32().add(c) };
        }
    } else {
        for (c, &k) in lanes {
            unsafe { *out.data_f64().add(at(c, k)) += *grad.data_f64().add(c) };
        }
    }

    out_ptr
}

/// Scatter gather gradient back to input shape.
pub(crate) fn scatter_gather_grad(
    grad_ptr: i64,
    input_shape: &[i64],
    dim: usize,
    indices_ptr: i64,
) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let indices = NslTensor::from_ptr(indices_ptr);
    // Device bounce (see broadcast_grad_along_dim). This was the LAST
    // unguarded host loop in this file: its siblings above bounce, so the
    // first GPU tape backward through a Gather (the 50M model's very
    // first micro-batch) segfaulted HERE while every neighboring arm
    // survived. Indices bounce too — the loader can hand device-resident
    // index tensors.
    if grad.device > 0 || indices.device > 0 {
        let device = grad.device.max(indices.device) as i64;
        let cpu_g = if grad.device > 0 { nsl_tensor_to_device(grad_ptr, 0) } else { grad_ptr };
        let cpu_i = if indices.device > 0 { nsl_tensor_to_device(indices_ptr, 0) } else { indices_ptr };
        let cpu_out = scatter_gather_grad(cpu_g, input_shape, dim, cpu_i);
        let gpu_out = nsl_tensor_to_device(cpu_out, device);
        if cpu_g != grad_ptr { tensor_free(cpu_g); }
        if cpu_i != indices_ptr { tensor_free(cpu_i); }
        tensor_free(cpu_out);
        return gpu_out;
    }
    // f16 and bf16 rows that land on one index are added up in f32.
    if let Some(dtype) = halfprec::host_half(grad_ptr) {
        return halfprec::in_f32(dtype, [grad_ptr], |[g]| {
            scatter_gather_grad(g, input_shape, dim, indices_ptr)
        });
    }
    // The exact mirror of `nsl_tensor_gather`'s CPU loop: with
    // `outer = prod(shape[..dim])` and `inner = prod(shape[dim+1..])`, the
    // forward is `out[o, k] = in[o, indices[o], k]`, so the backward adds
    // each `inner`-wide gradient row back at `indices[o]`. This used to read
    // ONE gradient element per index -- right only when `dim` is the last
    // axis (`inner == 1`); `gather(t, 0, i)` lost all but one element of
    // every row (certificates `gather_dim0`, `gather_mid`).
    let grad_c = crate::tensor::nsl_tensor_contiguous(grad_ptr);
    let grad = NslTensor::from_ptr(grad_c);
    let grad_dtype = grad.dtype;
    let out_ptr = create_tensor_with_shape_dtype(input_shape, 0.0, grad_dtype);
    let out = NslTensor::from_ptr(out_ptr);
    let gather_dim_size = input_shape[dim] as usize;
    let outer: usize = input_shape[..dim].iter().map(|&s| s as usize).product::<usize>().max(1);
    let inner: usize = input_shape[dim + 1..].iter().map(|&s| s as usize).product::<usize>().max(1);
    // Along dim 0 there is one outer row, and the GPU forward is an
    // index-select returning one row PER INDEX (`out[i, ..] = x[idx[i], ..]`).
    // Bounding the loop by `outer` scattered only the first gradient row, to
    // `idx[0]`; every index scatters its own row. (The CPU forward admits a
    // single index along dim 0, for which the two are the same loop.)
    let n = if dim == 0 { indices.len as usize } else { (indices.len as usize).min(outer) };
    for o in 0..n {
        let idx = indices.read_index(o) as usize;
        let out_base = if dim == 0 { idx * inner } else { o * gather_dim_size * inner + idx * inner };
        let grad_base = o * inner;
        if grad_base + inner > grad.len as usize {
            break;
        }
        // An index past the gathered dim has no row to receive a gradient
        // (the CPU forward aborts on one; the GPU index-select does not check).
        if idx >= gather_dim_size {
            continue;
        }
        for k in 0..inner {
            if grad_dtype == 1 {
                let g = unsafe { *grad.data_f32().add(grad_base + k) };
                unsafe { *out.data_f32().add(out_base + k) += g };
            } else {
                let g = unsafe { *grad.data_f64().add(grad_base + k) };
                unsafe { *out.data_f64().add(out_base + k) += g };
            }
        }
    }
    tensor_free(grad_c);
    out_ptr
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::create_tensor_with_shape_rs_dtype;
    use crate::tensor::nsl_tensor_reduce_to_shape;

    fn counting(shape: &[i64]) -> i64 {
        let p = create_tensor_with_shape_rs_dtype(shape, 1);
        let t = NslTensor::from_ptr_ref(p);
        for i in 0..t.len as usize {
            unsafe { *t.data_f32().add(i) = i as f32 };
        }
        p
    }

    fn read(p: i64) -> (Vec<i64>, Vec<f64>) {
        let t = NslTensor::from_ptr_ref(p);
        let values = (0..t.len as usize).map(|i| t.read_scalar_as_f64(i)).collect();
        (crate::tensor::get_shape_vec(t), values)
    }

    fn refcount(p: i64) -> i64 {
        NslTensor::from_ptr_ref(p).refcount.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The sums read the gradient without copying it, so it must come out as it
    /// went in, and the result must never be the gradient itself: its header is
    /// rewritten and it is handed to a second owner.
    #[test]
    fn reducing_a_broadcast_leaves_the_gradient_alone() {
        let cases: [(&[i64], &[i64], &[f64]); 6] = [
            (&[2, 3], &[2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
            (&[2, 3], &[3], &[3.0, 5.0, 7.0]),
            (&[2, 3], &[2, 1], &[3.0, 12.0]),
            (&[2, 3], &[1], &[15.0]),
            (&[2, 3], &[], &[15.0]),
            // Nothing to sum, only leading ones to drop.
            (&[1, 3], &[3], &[0.0, 1.0, 2.0]),
        ];
        for (from, to, want) in cases {
            let target = create_tensor_with_shape_rs_dtype(to, 1);
            for by_target in [false, true] {
                // `reduce_to_shape` may hand back the gradient when the
                // shapes already agree, with a reference for the caller.
                let grad = counting(from);
                let before = read(grad);
                let out = if by_target {
                    nsl_tensor_reduce_to_shape(grad, target)
                } else {
                    reduce_grad_for_broadcast(grad, to)
                };
                assert_eq!(read(out), (to.to_vec(), want.to_vec()), "{from:?} to {to:?}");
                assert_eq!(read(grad), before, "{from:?} to {to:?}");
                if out != grad {
                    assert_eq!((refcount(grad), refcount(out)), (1, 1), "{from:?} to {to:?}");
                } else {
                    assert!(by_target && from == to && refcount(grad) == 2, "{from:?} to {to:?}");
                }
                tensor_free(out);
                tensor_free(grad);
            }
            tensor_free(target);
        }
    }

    /// A batch of nothing broadcast against a weight: its gradient is zeros of
    /// the weight's shape. It used to keep the empty buffer under that shape.
    #[test]
    fn reducing_an_empty_batch_gives_zeros() {
        let grad = counting(&[0, 4, 2]);
        let out = reduce_grad_for_broadcast(grad, &[4, 2]);
        assert_eq!(read(out), (vec![4, 2], vec![0.0; 8]));
        assert_eq!(NslTensor::from_ptr_ref(out).len, 8);
        tensor_free(out);
        tensor_free(grad);
    }

    #[test]
    fn broadcast_and_scatter_undo_a_reduction() {
        // grad of a reduction of [2, 3, 2] along axis 1, squeezed and kept.
        for shape in [&[2i64, 2][..], &[2, 1, 2][..]] {
            let grad = counting(shape);
            let back = broadcast_grad_along_dim(grad, &[2, 3, 2], 1);
            let want = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 3.0, 2.0, 3.0];
            assert_eq!(read(back), (vec![2, 3, 2], want.to_vec()));
            let spread = scatter_grad_to_argmax(grad, &[2, 3, 2], 1, &[2, 0, 1, 1]);
            let mut want = [0.0; 12];
            (want[4], want[1], want[8], want[9]) = (0.0, 1.0, 2.0, 3.0);
            assert_eq!(read(spread), (vec![2, 3, 2], want.to_vec()));
            for p in [grad, back, spread] {
                tensor_free(p);
            }
        }
        // A maximum over an empty axis reports position 0, which is not there.
        let grad = counting(&[3]);
        let spread = scatter_grad_to_argmax(grad, &[3, 0], 1, &[0, 0, 0]);
        assert_eq!(read(spread), (vec![3, 0], vec![]));
        tensor_free(spread);
        tensor_free(grad);
    }
}
