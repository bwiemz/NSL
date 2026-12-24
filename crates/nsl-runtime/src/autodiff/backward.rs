use std::collections::HashMap;
use std::ffi::c_void;

use crate::list::NslList;
use crate::tensor::{
    nsl_tensor_clone as tensor_clone,
    nsl_tensor_cos as tensor_cos,
    nsl_tensor_div as tensor_div,
    nsl_tensor_free as tensor_free,
    nsl_tensor_item as tensor_item,
    nsl_tensor_matmul as tensor_matmul,
    nsl_tensor_mul as tensor_mul,
    nsl_tensor_mul_scalar as tensor_mul_scalar,
    nsl_tensor_neg as tensor_neg,
    nsl_tensor_retain,
    nsl_tensor_rotate_half as tensor_rotate_half,
    nsl_tensor_select as nsl_tensor_select,
    nsl_tensor_shape as tensor_shape,
    nsl_tensor_sign as tensor_sign,
    nsl_tensor_sin as tensor_sin,
    nsl_tensor_sum_dim as nsl_tensor_sum_dim,
    nsl_tensor_to_device,
    nsl_tensor_transpose as tensor_transpose,
    nsl_tensor_zeros as tensor_zeros,
    NslTensor,
};

use super::grad_utils::{
    accumulate_grad, broadcast_grad_along_dim, create_tensor_with_shape_dtype,
    create_tensor_with_shape_dtype_device, ones_like, reduce_grad_for_broadcast, reshape_to_shape,
    scatter_gather_grad, scatter_grad_to_argmax,
};
use super::{ones_from_shape, TapeOp, TAPE};

/// Read a tensor's shape into an owned Vec (for capture before an eager free).
/// A recorded dim as an axis of a tensor with `input_shape`'s rank. Forwards
/// (reductions, gather, slice, cat) resolve a negative dim locally but record
/// it raw (`sum(x, -2)` records -2), so the backward resolves it again;
/// casting it straight to usize indexed past the end. (Sum/Mean record -1 for
/// a GLOBAL reduction, which their backward handles before reaching here;
/// everywhere else -1 is the last dim.)
fn reduced_dim(dim: i64, input_shape: &[i64]) -> usize {
    if dim < 0 {
        (dim + input_shape.len() as i64) as usize
    } else {
        dim as usize
    }
}

fn shape_vec_of(ptr: i64) -> Vec<i64> {
    let t = NslTensor::from_ptr(ptr);
    (0..t.ndim as usize).map(|i| unsafe { *t.shape.add(i) }).collect()
}

/// Batched-matmul broadcast reduction. When one operand carries fewer batch
/// dims than the other (e.g. `[b,s,d] @ [d,v]` — every transformer LM head
/// and FFN), the forward broadcasts it across the batch, so its gradient is
/// the SUM over the broadcast dims — the same rule elementwise ops apply via
/// `reduce_grad_for_broadcast`. Without this, `dW` came back batch-shaped
/// (`[b,s,v]` instead of `[d,v]`) and the optimizer aborted on a length
/// mismatch. Returns `grad_full` unchanged on the all-matched fast path
/// (all-2D matmuls); otherwise consumes it and returns the reduced tensor.
fn reduce_matmul_grad(grad_full: i64, orig_shape: &[i64]) -> i64 {
    if shape_vec_of(grad_full) == orig_shape {
        return grad_full;
    }
    let reduced = reduce_grad_for_broadcast(grad_full, orig_shape);
    tensor_free(grad_full);
    reduced
}

/// ReLU backward: grad * (input > 0 ? 1 : 0)
fn relu_backward(grad_ptr: i64, input_ptr: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    // Mixed-device guard: reconcile the grad onto the saved tensor's device —
    // the produced grad must live where the forward graph lives, and both the
    // GPU FFI below and the CPU loop assume same-device operands.
    {
        let saved = NslTensor::from_ptr(input_ptr);
        if grad.device != saved.device {
            let g2 = nsl_tensor_to_device(grad_ptr, saved.device as i64);
            let r = relu_backward(g2, input_ptr);
            tensor_free(g2);
            return r;
        }
    }
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        return crate::cuda::gpu_relu_backward(grad_ptr, input_ptr);
    }
    // The host loop indexes storage linearly: hand it row-major operands.
    crate::tensor::with_row_major([grad_ptr, input_ptr], |[g, x]| relu_backward_host(g, x))
}

/// `relu_backward`'s host loop; both operands row-major (`with_row_major`).
fn relu_backward_host(grad_ptr: i64, input_ptr: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let input = NslTensor::from_ptr(input_ptr);
    let len = input.len as usize;
    let ndim = input.ndim;
    let in_dtype = input.dtype;
    let shape = NslTensor::copy_shape(input.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if in_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let data_raw = crate::memory::checked_alloc(len * elem_size);
    if in_dtype == 1 {
        let data = data_raw as *mut f32;
        for i in 0..len {
            let x = unsafe { *input.data_f32().add(i) };
            let g = unsafe { *grad.data_f32().add(i) };
            unsafe { *data.add(i) = if x > 0.0 { g } else { 0.0 } };
        }
    } else {
        let data = data_raw as *mut f64;
        for i in 0..len {
            let x = unsafe { *input.data_f64().add(i) };
            let g = unsafe { *grad.data_f64().add(i) };
            unsafe { *data.add(i) = if x > 0.0 { g } else { 0.0 } };
        }
    }
    let t = Box::new(NslTensor::new(
        data_raw as *mut c_void,
        shape,
        strides,
        ndim,
        len as i64,
        0,
        in_dtype,
        1,
        0,
    ));
    Box::into_raw(t) as i64
}

/// GELU backward: gelu'(x) = 0.5*(1+tanh(c*(x+0.044715*x^3))) + 0.5*x*sech^2(c*(x+0.044715*x^3))*c*(1+3*0.044715*x^2)
fn gelu_backward(grad_ptr: i64, input_ptr: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    // Mixed-device guard: reconcile the grad onto the saved tensor's device —
    // the produced grad must live where the forward graph lives, and both the
    // GPU FFI below and the CPU loop assume same-device operands.
    {
        let saved = NslTensor::from_ptr(input_ptr);
        if grad.device != saved.device {
            let g2 = nsl_tensor_to_device(grad_ptr, saved.device as i64);
            let r = gelu_backward(g2, input_ptr);
            tensor_free(g2);
            return r;
        }
    }
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        return crate::cuda::gpu_gelu_backward(grad_ptr, input_ptr);
    }
    // The host loop indexes storage linearly: hand it row-major operands.
    crate::tensor::with_row_major([grad_ptr, input_ptr], |[g, x]| gelu_backward_host(g, x))
}

/// `gelu_backward`'s host loop; both operands row-major (`with_row_major`).
fn gelu_backward_host(grad_ptr: i64, input_ptr: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let input = NslTensor::from_ptr(input_ptr);
    let len = input.len as usize;
    let ndim = input.ndim;
    let in_dtype = input.dtype;
    let shape = NslTensor::copy_shape(input.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if in_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let data_raw = crate::memory::checked_alloc(len * elem_size);
    let c = (2.0_f64 / std::f64::consts::PI).sqrt();
    if in_dtype == 1 {
        let data = data_raw as *mut f32;
        let c_f32 = c as f32;
        for i in 0..len {
            let x = unsafe { *input.data_f32().add(i) } as f64;
            let g = unsafe { *grad.data_f32().add(i) } as f64;
            let inner = c * (x + 0.044715 * x * x * x);
            let tanh_inner = inner.tanh();
            let sech2 = 1.0 - tanh_inner * tanh_inner;
            let deriv = 0.5 * (1.0 + tanh_inner) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x * x);
            unsafe { *data.add(i) = (g * deriv) as f32 };
            let _ = c_f32; // suppress unused warning
        }
    } else {
        let data = data_raw as *mut f64;
        for i in 0..len {
            let x = unsafe { *input.data_f64().add(i) };
            let g = unsafe { *grad.data_f64().add(i) };
            let inner = c * (x + 0.044715 * x * x * x);
            let tanh_inner = inner.tanh();
            let sech2 = 1.0 - tanh_inner * tanh_inner;
            let deriv = 0.5 * (1.0 + tanh_inner) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x * x);
            unsafe { *data.add(i) = g * deriv };
        }
    }
    let t = Box::new(NslTensor::new(
        data_raw as *mut c_void,
        shape,
        strides,
        ndim,
        len as i64,
        0,
        in_dtype,
        1,
        0,
    ));
    Box::into_raw(t) as i64
}

/// SiLU backward: sigmoid(x) * (1 + x * (1 - sigmoid(x)))
fn silu_backward(grad_ptr: i64, input_ptr: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    // Mixed-device guard: reconcile the grad onto the saved tensor's device —
    // the produced grad must live where the forward graph lives, and both the
    // GPU FFI below and the CPU loop assume same-device operands.
    {
        let saved = NslTensor::from_ptr(input_ptr);
        if grad.device != saved.device {
            let g2 = nsl_tensor_to_device(grad_ptr, saved.device as i64);
            let r = silu_backward(g2, input_ptr);
            tensor_free(g2);
            return r;
        }
    }
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        return crate::cuda::gpu_silu_backward(grad_ptr, input_ptr);
    }
    // The host loop indexes storage linearly: hand it row-major operands.
    crate::tensor::with_row_major([grad_ptr, input_ptr], |[g, x]| silu_backward_host(g, x))
}

/// `silu_backward`'s host loop; both operands row-major (`with_row_major`).
fn silu_backward_host(grad_ptr: i64, input_ptr: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let input = NslTensor::from_ptr(input_ptr);
    let len = input.len as usize;
    let ndim = input.ndim;
    let in_dtype = input.dtype;
    let shape = NslTensor::copy_shape(input.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if in_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let data_raw = crate::memory::checked_alloc(len * elem_size);
    if in_dtype == 1 {
        let data = data_raw as *mut f32;
        for i in 0..len {
            let x = unsafe { *input.data_f32().add(i) } as f64;
            let g = unsafe { *grad.data_f32().add(i) } as f64;
            let sig = 1.0 / (1.0 + (-x).exp());
            let deriv = sig * (1.0 + x * (1.0 - sig));
            unsafe { *data.add(i) = (g * deriv) as f32 };
        }
    } else {
        let data = data_raw as *mut f64;
        for i in 0..len {
            let x = unsafe { *input.data_f64().add(i) };
            let g = unsafe { *grad.data_f64().add(i) };
            let sig = 1.0 / (1.0 + (-x).exp());
            let deriv = sig * (1.0 + x * (1.0 - sig));
            unsafe { *data.add(i) = g * deriv };
        }
    }
    let t = Box::new(NslTensor::new(
        data_raw as *mut c_void,
        shape,
        strides,
        ndim,
        len as i64,
        0,
        in_dtype,
        1,
        0,
    ));
    Box::into_raw(t) as i64
}

/// Sigmoid backward: out * (1 - out)
fn sigmoid_backward(grad_ptr: i64, out_ptr: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    // Mixed-device guard: reconcile the grad onto the saved tensor's device —
    // the produced grad must live where the forward graph lives, and both the
    // GPU FFI below and the CPU loop assume same-device operands.
    {
        let saved = NslTensor::from_ptr(out_ptr);
        if grad.device != saved.device {
            let g2 = nsl_tensor_to_device(grad_ptr, saved.device as i64);
            let r = sigmoid_backward(g2, out_ptr);
            tensor_free(g2);
            return r;
        }
    }
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        return crate::cuda::gpu_sigmoid_backward(grad_ptr, out_ptr);
    }
    // The host loop indexes storage linearly: hand it row-major operands.
    crate::tensor::with_row_major([grad_ptr, out_ptr], |[g, o]| sigmoid_backward_host(g, o))
}

/// `sigmoid_backward`'s host loop; both operands row-major (`with_row_major`).
fn sigmoid_backward_host(grad_ptr: i64, out_ptr: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let out = NslTensor::from_ptr(out_ptr);
    let len = out.len as usize;
    let ndim = out.ndim;
    let out_dtype = out.dtype;
    let shape = NslTensor::copy_shape(out.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if out_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let data_raw = crate::memory::checked_alloc(len * elem_size);
    if out_dtype == 1 {
        let data = data_raw as *mut f32;
        for i in 0..len {
            let o = unsafe { *out.data_f32().add(i) };
            let g = unsafe { *grad.data_f32().add(i) };
            unsafe { *data.add(i) = g * o * (1.0 - o) };
        }
    } else {
        let data = data_raw as *mut f64;
        for i in 0..len {
            let o = unsafe { *out.data_f64().add(i) };
            let g = unsafe { *grad.data_f64().add(i) };
            unsafe { *data.add(i) = g * o * (1.0 - o) };
        }
    }
    let t = Box::new(NslTensor::new(
        data_raw as *mut c_void,
        shape,
        strides,
        ndim,
        len as i64,
        0,
        out_dtype,
        1,
        0,
    ));
    Box::into_raw(t) as i64
}

/// Tanh backward: 1 - out^2
fn tanh_backward(grad_ptr: i64, out_ptr: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    // Mixed-device guard: reconcile the grad onto the saved tensor's device —
    // the produced grad must live where the forward graph lives, and both the
    // GPU FFI below and the CPU loop assume same-device operands.
    {
        let saved = NslTensor::from_ptr(out_ptr);
        if grad.device != saved.device {
            let g2 = nsl_tensor_to_device(grad_ptr, saved.device as i64);
            let r = tanh_backward(g2, out_ptr);
            tensor_free(g2);
            return r;
        }
    }
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        return crate::cuda::gpu_tanh_backward(grad_ptr, out_ptr);
    }
    // The host loop indexes storage linearly: hand it row-major operands.
    crate::tensor::with_row_major([grad_ptr, out_ptr], |[g, o]| tanh_backward_host(g, o))
}

/// `tanh_backward`'s host loop; both operands row-major (`with_row_major`).
fn tanh_backward_host(grad_ptr: i64, out_ptr: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let out = NslTensor::from_ptr(out_ptr);
    let len = out.len as usize;
    let ndim = out.ndim;
    let out_dtype = out.dtype;
    let shape = NslTensor::copy_shape(out.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if out_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let data_raw = crate::memory::checked_alloc(len * elem_size);
    if out_dtype == 1 {
        let data = data_raw as *mut f32;
        for i in 0..len {
            let o = unsafe { *out.data_f32().add(i) };
            let g = unsafe { *grad.data_f32().add(i) };
            unsafe { *data.add(i) = g * (1.0 - o * o) };
        }
    } else {
        let data = data_raw as *mut f64;
        for i in 0..len {
            let o = unsafe { *out.data_f64().add(i) };
            let g = unsafe { *grad.data_f64().add(i) };
            unsafe { *data.add(i) = g * (1.0 - o * o) };
        }
    }
    let t = Box::new(NslTensor::new(
        data_raw as *mut c_void,
        shape,
        strides,
        ndim,
        len as i64,
        0,
        out_dtype,
        1,
        0,
    ));
    Box::into_raw(t) as i64
}

/// Softmax backward: grad_input_i = output_i * (grad_i - sum(grad * output)) along dim
fn softmax_backward(grad_ptr: i64, out_ptr: i64, dim: i64) -> i64 {
    // Read only by the cuda device-dispatch below.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let grad = NslTensor::from_ptr(grad_ptr);
    // Device memory: transfer to CPU, compute backward, transfer result back
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let out_cpu = nsl_tensor_to_device(out_ptr, 0);
        let result_cpu = softmax_backward(grad_cpu, out_cpu, dim);
        let result_gpu = nsl_tensor_to_device(result_cpu, grad.device as i64);
        tensor_free(grad_cpu);
        tensor_free(out_cpu);
        tensor_free(result_cpu);
        return result_gpu;
    }
    // The host loop walks both operands by `out`'s strides: a strided
    // gradient view has its own. Hand it row-major operands.
    crate::tensor::with_row_major([grad_ptr, out_ptr], |[g, o]| softmax_backward_host(g, o, dim))
}

/// `softmax_backward`'s host loop; both operands row-major (`with_row_major`).
fn softmax_backward_host(grad_ptr: i64, out_ptr: i64, dim: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let out = NslTensor::from_ptr(out_ptr);
    let len = out.len as usize;
    let ndim = out.ndim;
    let out_dtype = out.dtype;
    let shape = NslTensor::copy_shape(out.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if out_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let data_size = len * elem_size;
    let data_raw: *mut c_void = crate::memory::checked_alloc_zeroed(data_size) as *mut c_void;

    let d = if dim < 0 { (ndim + dim) as usize } else { dim as usize };
    let o_shape: Vec<i64> = (0..ndim as usize).map(|i| unsafe { *out.shape.add(i) }).collect();
    let o_strides: Vec<i64> = (0..ndim as usize).map(|i| unsafe { *out.strides.add(i) }).collect();
    let dim_size = o_shape[d] as usize;
    let num_slices = len / dim_size;

    for slice_idx in 0..num_slices {
        let mut remaining = slice_idx;
        let mut base_offset: usize = 0;
        for axis in (0..ndim as usize).rev() {
            if axis == d { continue; }
            let idx = remaining % (o_shape[axis] as usize);
            remaining /= o_shape[axis] as usize;
            base_offset += idx * (o_strides[axis] as usize);
        }

        let mut dot = 0.0_f64;
        for k in 0..dim_size {
            let offset = base_offset + k * (o_strides[d] as usize);
            let g = if out_dtype == 1 { unsafe { *grad.data_f32().add(offset) as f64 } } else { unsafe { *grad.data_f64().add(offset) } };
            let o = if out_dtype == 1 { unsafe { *out.data_f32().add(offset) as f64 } } else { unsafe { *out.data_f64().add(offset) } };
            dot += g * o;
        }

        for k in 0..dim_size {
            let offset = base_offset + k * (o_strides[d] as usize);
            let g = if out_dtype == 1 { unsafe { *grad.data_f32().add(offset) as f64 } } else { unsafe { *grad.data_f64().add(offset) } };
            let o = if out_dtype == 1 { unsafe { *out.data_f32().add(offset) as f64 } } else { unsafe { *out.data_f64().add(offset) } };
            let val = o * (g - dot);
            if out_dtype == 1 {
                unsafe { *(data_raw as *mut f32).add(offset) = val as f32 };
            } else {
                unsafe { *(data_raw as *mut f64).add(offset) = val };
            }
        }
    }

    let t = Box::new(NslTensor::new(
        data_raw,
        shape,
        strides,
        ndim,
        len as i64,
        grad.device,
        out_dtype,
        1,
        0,
    ));
    Box::into_raw(t) as i64
}

/// Log-softmax backward: grad_input[i] = grad[i] - exp(log_softmax_output[i]) * sum(grad, dim)
fn log_softmax_backward(grad_ptr: i64, out_ptr: i64, dim: i64) -> i64 {
    // Read only by the cuda device-dispatch below.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let grad = NslTensor::from_ptr(grad_ptr);
    // Device memory: transfer to CPU, compute backward, transfer result back
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let out_cpu = nsl_tensor_to_device(out_ptr, 0);
        let result_cpu = log_softmax_backward(grad_cpu, out_cpu, dim);
        let result_gpu = nsl_tensor_to_device(result_cpu, grad.device as i64);
        tensor_free(grad_cpu);
        tensor_free(out_cpu);
        tensor_free(result_cpu);
        return result_gpu;
    }
    // The host loop walks both operands by `out`'s strides: a strided
    // gradient view has its own. Hand it row-major operands.
    crate::tensor::with_row_major([grad_ptr, out_ptr], |[g, o]| {
        log_softmax_backward_host(g, o, dim)
    })
}

/// `log_softmax_backward`'s host loop; both operands row-major
/// (`with_row_major`).
fn log_softmax_backward_host(grad_ptr: i64, out_ptr: i64, dim: i64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let out = NslTensor::from_ptr(out_ptr);
    let len = out.len as usize;
    let ndim = out.ndim;
    let out_dtype = out.dtype;
    let shape = NslTensor::copy_shape(out.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if out_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let data_size = len * elem_size;
    let data_raw: *mut c_void = crate::memory::checked_alloc_zeroed(data_size) as *mut c_void;

    let d = if dim < 0 { (ndim + dim) as usize } else { dim as usize };
    let o_shape: Vec<i64> = (0..ndim as usize).map(|i| unsafe { *out.shape.add(i) }).collect();
    let o_strides: Vec<i64> = (0..ndim as usize).map(|i| unsafe { *out.strides.add(i) }).collect();
    let dim_size = o_shape[d] as usize;
    let num_slices = len / dim_size;

    for slice_idx in 0..num_slices {
        let mut remaining = slice_idx;
        let mut base_offset: usize = 0;
        for axis in (0..ndim as usize).rev() {
            if axis == d { continue; }
            let idx = remaining % (o_shape[axis] as usize);
            remaining /= o_shape[axis] as usize;
            base_offset += idx * (o_strides[axis] as usize);
        }

        // Compute sum(grad) along dim
        let mut sum_grad = 0.0_f64;
        for k in 0..dim_size {
            let offset = base_offset + k * (o_strides[d] as usize);
            let g = if out_dtype == 1 { unsafe { *grad.data_f32().add(offset) as f64 } } else { unsafe { *grad.data_f64().add(offset) } };
            sum_grad += g;
        }

        // result[i] = grad[i] - exp(log_softmax_output[i]) * sum(grad)
        for k in 0..dim_size {
            let offset = base_offset + k * (o_strides[d] as usize);
            let g = if out_dtype == 1 { unsafe { *grad.data_f32().add(offset) as f64 } } else { unsafe { *grad.data_f64().add(offset) } };
            let o = if out_dtype == 1 { unsafe { *out.data_f32().add(offset) as f64 } } else { unsafe { *out.data_f64().add(offset) } };
            let val = g - o.exp() * sum_grad;
            if out_dtype == 1 {
                unsafe { *(data_raw as *mut f32).add(offset) = val as f32 };
            } else {
                unsafe { *(data_raw as *mut f64).add(offset) = val };
            }
        }
    }

    let t = Box::new(NslTensor::new(
        data_raw,
        shape,
        strides,
        ndim,
        len as i64,
        grad.device,
        out_dtype,
        1,
        0,
    ));
    Box::into_raw(t) as i64
}

/// Slice backward: create zeros with input_shape, copy grad into the [start, start+slice_len) region along dim.
fn slice_backward(grad_ptr: i64, input_shape: &[i64], dim: usize, start: usize) -> i64 {
    // Read only by the cuda device-dispatch below.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let grad = NslTensor::from_ptr(grad_ptr);

    // Device memory: transfer to CPU, compute, transfer back
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let result_cpu = slice_backward(grad_cpu, input_shape, dim, start);
        let result_gpu = nsl_tensor_to_device(result_cpu, grad.device as i64);
        tensor_free(grad_cpu);
        tensor_free(result_cpu);
        return result_gpu;
    }
    // The host loop splits a flat index by the gradient's strides as if they
    // were row-major ones, and reads its storage at that flat index.
    crate::tensor::with_row_major([grad_ptr], |[g]| slice_backward_host(g, input_shape, dim, start))
}

/// `slice_backward`'s host loop; the gradient row-major (`with_row_major`).
fn slice_backward_host(grad_ptr: i64, input_shape: &[i64], dim: usize, start: usize) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let ndim = input_shape.len();

    let grad_dtype = grad.dtype;
    // Create zero output with original input_shape, matching grad dtype
    let out_ptr = create_tensor_with_shape_dtype(input_shape, 0.0, grad_dtype);
    let out = NslTensor::from_ptr(out_ptr);

    let out_strides: Vec<usize> = (0..ndim)
        .map(|i| unsafe { *out.strides.add(i) } as usize)
        .collect();
    let grad_strides: Vec<usize> = (0..ndim)
        .map(|i| unsafe { *grad.strides.add(i) } as usize)
        .collect();

    let grad_total = grad.len as usize;
    for flat in 0..grad_total {
        let mut remaining = flat;
        let mut out_offset: usize = 0;
        for axis in 0..ndim {
            let idx = remaining / grad_strides[axis];
            remaining %= grad_strides[axis];
            if axis == dim {
                out_offset += (idx + start) * out_strides[axis];
            } else {
                out_offset += idx * out_strides[axis];
            }
        }
        if grad_dtype == 1 {
            unsafe { *out.data_f32().add(out_offset) = *grad.data_f32().add(flat) };
        } else {
            unsafe { *out.data_f64().add(out_offset) = *grad.data_f64().add(flat) };
        }
    }

    out_ptr
}

/// Cat backward: split the gradient along the cat dim into pieces matching the original input sizes.
fn cat_backward(grad_ptr: i64, dim: usize, split_sizes: &[i64]) -> Vec<i64> {
    let grad = NslTensor::from_ptr(grad_ptr);

    // Device memory: transfer to CPU, compute, transfer results back
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        let device = grad.device;
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let cpu_results = cat_backward(grad_cpu, dim, split_sizes);
        let gpu_results: Vec<i64> = cpu_results.iter().map(|&r| {
            let gpu_r = nsl_tensor_to_device(r, device as i64);
            tensor_free(r);
            gpu_r
        }).collect();
        tensor_free(grad_cpu);
        return gpu_results;
    }

    let ndim = grad.ndim as usize;
    let grad_dtype = grad.dtype;

    let grad_shape: Vec<i64> = (0..ndim)
        .map(|i| unsafe { *grad.shape.add(i) })
        .collect();
    let grad_strides: Vec<usize> = (0..ndim)
        .map(|i| unsafe { *grad.strides.add(i) } as usize)
        .collect();

    let mut results = Vec::with_capacity(split_sizes.len());
    let mut offset: usize = 0;

    for &split_size in split_sizes {
        let mut piece_shape = grad_shape.clone();
        piece_shape[dim] = split_size;

        let piece_ptr = create_tensor_with_shape_dtype(&piece_shape, 0.0, grad_dtype);
        let piece = NslTensor::from_ptr(piece_ptr);
        let piece_strides: Vec<usize> = (0..ndim)
            .map(|i| unsafe { *piece.strides.add(i) } as usize)
            .collect();

        let piece_total = piece.len as usize;
        for flat in 0..piece_total {
            let mut remaining = flat;
            let mut grad_offset: usize = 0;
            for axis in 0..ndim {
                let idx = remaining / piece_strides[axis];
                remaining %= piece_strides[axis];
                if axis == dim {
                    grad_offset += (idx + offset) * grad_strides[axis];
                } else {
                    grad_offset += idx * grad_strides[axis];
                }
            }
            if grad_dtype == 1 {
                unsafe { *piece.data_f32().add(flat) = *grad.data_f32().add(grad_offset) };
            } else {
                unsafe { *piece.data_f64().add(flat) = *grad.data_f64().add(grad_offset) };
            }
        }

        results.push(piece_ptr);
        offset += split_size as usize;
    }

    results
}

/// LayerNorm backward: returns (grad_input, grad_weight, grad_bias)
/// Per row of size N:
///   d_normalized = d_out * weight
///   d_x = (1/N) * inv_std * (N * d_normalized - sum(d_normalized) - normalized * sum(d_normalized * normalized))
///   d_weight = sum(d_out * normalized, across batch)
///   d_bias = sum(d_out, across batch)
fn layernorm_backward(grad_ptr: i64, input_ptr: i64, mean_ptr: i64, inv_std_ptr: i64, weight_ptr: i64) -> (i64, i64, i64) {
    // Read only by the cuda device-dispatch below.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let out_device = NslTensor::from_ptr(grad_ptr).device;
    #[cfg(feature = "cuda")]
    if out_device > 0 {
        // Device memory: transfer all tensors to CPU, compute, transfer results back
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let input_cpu = nsl_tensor_to_device(input_ptr, 0);
        let mean_cpu = nsl_tensor_to_device(mean_ptr, 0);
        let inv_std_cpu = nsl_tensor_to_device(inv_std_ptr, 0);
        let weight_cpu = nsl_tensor_to_device(weight_ptr, 0);
        let (dx_cpu, dw_cpu, db_cpu) = layernorm_backward(grad_cpu, input_cpu, mean_cpu, inv_std_cpu, weight_cpu);
        let dx_gpu = nsl_tensor_to_device(dx_cpu, out_device as i64);
        let dw_gpu = nsl_tensor_to_device(dw_cpu, out_device as i64);
        let db_gpu = nsl_tensor_to_device(db_cpu, out_device as i64);
        tensor_free(grad_cpu);
        tensor_free(input_cpu);
        tensor_free(mean_cpu);
        tensor_free(inv_std_cpu);
        tensor_free(weight_cpu);
        tensor_free(dx_cpu);
        tensor_free(dw_cpu);
        tensor_free(db_cpu);
        return (dx_gpu, dw_gpu, db_gpu);
    }
    // The host loop reads dy, the saved input (a strided view when the
    // forward was handed one) and the weight linearly: make them row-major.
    // mean / inv_std are the forward's own fresh row-major buffers.
    crate::tensor::with_row_major([grad_ptr, input_ptr, weight_ptr], |[g, x, w]| {
        layernorm_backward_host(g, x, mean_ptr, inv_std_ptr, w)
    })
}

/// `layernorm_backward`'s host loop; `grad_ptr`, `input_ptr` and
/// `weight_ptr` row-major (`with_row_major`).
fn layernorm_backward_host(
    grad_ptr: i64,
    input_ptr: i64,
    mean_ptr: i64,
    inv_std_ptr: i64,
    weight_ptr: i64,
) -> (i64, i64, i64) {
    let grad = NslTensor::from_ptr(grad_ptr);
    let input = NslTensor::from_ptr(input_ptr);
    let mean_t = NslTensor::from_ptr(mean_ptr);   // always f64
    let inv_std_t = NslTensor::from_ptr(inv_std_ptr); // always f64
    let weight = NslTensor::from_ptr(weight_ptr);
    let out_device = grad.device;

    let in_dtype = input.dtype;
    let total = input.len as usize;
    let ndim = input.ndim as usize;
    let n = unsafe { *input.shape.add(ndim - 1) } as usize;
    let num_rows = total / n;
    let nf = n as f64;

    let read_grad = |i: usize| -> f64 {
        if grad.dtype == 1 { unsafe { *grad.data_f32().add(i) as f64 } } else { unsafe { *grad.data_f64().add(i) } }
    };
    let read_weight = |i: usize| -> f64 {
        if weight.dtype == 1 { unsafe { *weight.data_f32().add(i) as f64 } } else { unsafe { *weight.data_f64().add(i) } }
    };
    let read_input = |i: usize| -> f64 {
        if in_dtype == 1 { unsafe { *input.data_f32().add(i) as f64 } } else { unsafe { *input.data_f64().add(i) } }
    };

    // grad_input: same shape as input (matches input dtype)
    let dx_ptr = create_tensor_with_shape_dtype_device(
        &(0..ndim).map(|i| unsafe { *input.shape.add(i) }).collect::<Vec<_>>(),
        0.0, in_dtype, out_device,
    );
    let dx = NslTensor::from_ptr(dx_ptr);

    // grad_weight and grad_bias: shape [N], match weight dtype
    let dw_ptr = create_tensor_with_shape_dtype_device(&[n as i64], 0.0, weight.dtype, out_device);
    let dw = NslTensor::from_ptr(dw_ptr);
    let db_ptr = create_tensor_with_shape_dtype_device(&[n as i64], 0.0, weight.dtype, out_device);
    let db = NslTensor::from_ptr(db_ptr);

    let write_dx = |i: usize, val: f64| {
        if in_dtype == 1 { unsafe { *dx.data_f32().add(i) = val as f32 } }
        else { unsafe { *dx.data_f64().add(i) = val } }
    };
    let write_dw = |i: usize, val: f64| {
        if dw.dtype == 1 { unsafe { *dw.data_f32().add(i) = (*dw.data_f32().add(i) as f64 + val) as f32 } }
        else { unsafe { *dw.data_f64().add(i) += val } }
    };
    let write_db = |i: usize, val: f64| {
        if db.dtype == 1 { unsafe { *db.data_f32().add(i) = (*db.data_f32().add(i) as f64 + val) as f32 } }
        else { unsafe { *db.data_f64().add(i) += val } }
    };

    for row in 0..num_rows {
        let base = row * n;
        let mean_val = unsafe { *mean_t.data_f64().add(row) };
        let inv_std_val = unsafe { *inv_std_t.data_f64().add(row) };

        let mut sum_dnorm = 0.0_f64;
        let mut sum_dnorm_norm = 0.0_f64;

        for j in 0..n {
            let g = read_grad(base + j);
            let w = read_weight(j);
            let x = read_input(base + j);
            let normalized = (x - mean_val) * inv_std_val;
            let d_normalized = g * w;
            sum_dnorm += d_normalized;
            sum_dnorm_norm += d_normalized * normalized;

            write_dw(j, g * normalized);
            write_db(j, g);
        }

        for j in 0..n {
            let g = read_grad(base + j);
            let w = read_weight(j);
            let x = read_input(base + j);
            let normalized = (x - mean_val) * inv_std_val;
            let d_normalized = g * w;
            let d_x = (1.0 / nf) * inv_std_val * (nf * d_normalized - sum_dnorm - normalized * sum_dnorm_norm);
            write_dx(base + j, d_x);
        }
    }

    (dx_ptr, dw_ptr, db_ptr)
}

/// RMSNorm backward: returns (grad_input, grad_weight)
/// Per row of size N:
///   d_x = weight * (d_out / rms - x * sum(d_out * x) / (N * rms^3))
///   d_weight = sum(d_out * (x / rms), across batch)
fn rmsnorm_backward(grad_ptr: i64, input_ptr: i64, rms_ptr: i64, weight_ptr: i64) -> (i64, i64) {
    // Read only by the cuda device-dispatch below.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let out_device = NslTensor::from_ptr(grad_ptr).device;
    #[cfg(feature = "cuda")]
    if out_device > 0 {
        // Device memory: transfer all tensors to CPU, compute, transfer results back
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let input_cpu = nsl_tensor_to_device(input_ptr, 0);
        let rms_cpu = nsl_tensor_to_device(rms_ptr, 0);
        let weight_cpu = nsl_tensor_to_device(weight_ptr, 0);
        let (dx_cpu, dw_cpu) = rmsnorm_backward(grad_cpu, input_cpu, rms_cpu, weight_cpu);
        let dx_gpu = nsl_tensor_to_device(dx_cpu, out_device as i64);
        let dw_gpu = nsl_tensor_to_device(dw_cpu, out_device as i64);
        tensor_free(grad_cpu);
        tensor_free(input_cpu);
        tensor_free(rms_cpu);
        tensor_free(weight_cpu);
        tensor_free(dx_cpu);
        tensor_free(dw_cpu);
        return (dx_gpu, dw_gpu);
    }
    // The host loop reads dy, the saved input (a strided view when the
    // forward was handed one) and the weight linearly: make them row-major.
    // rms is the forward's own fresh row-major buffer.
    crate::tensor::with_row_major([grad_ptr, input_ptr, weight_ptr], |[g, x, w]| {
        rmsnorm_backward_host(g, x, rms_ptr, w)
    })
}

/// `rmsnorm_backward`'s host loop; `grad_ptr`, `input_ptr` and `weight_ptr`
/// row-major (`with_row_major`).
fn rmsnorm_backward_host(
    grad_ptr: i64,
    input_ptr: i64,
    rms_ptr: i64,
    weight_ptr: i64,
) -> (i64, i64) {
    let grad = NslTensor::from_ptr(grad_ptr);
    let input = NslTensor::from_ptr(input_ptr);
    let rms_t = NslTensor::from_ptr(rms_ptr); // always f64
    let weight = NslTensor::from_ptr(weight_ptr);
    let out_device = grad.device;

    let in_dtype = input.dtype;
    let total = input.len as usize;
    let ndim = input.ndim as usize;
    let n = unsafe { *input.shape.add(ndim - 1) } as usize;
    let num_rows = total / n;
    let nf = n as f64;

    let read_grad = |i: usize| -> f64 {
        if grad.dtype == 1 { unsafe { *grad.data_f32().add(i) as f64 } } else { unsafe { *grad.data_f64().add(i) } }
    };
    let read_weight = |i: usize| -> f64 {
        if weight.dtype == 1 { unsafe { *weight.data_f32().add(i) as f64 } } else { unsafe { *weight.data_f64().add(i) } }
    };
    let read_input = |i: usize| -> f64 {
        if in_dtype == 1 { unsafe { *input.data_f32().add(i) as f64 } } else { unsafe { *input.data_f64().add(i) } }
    };

    // grad_input: same shape as input (matches input dtype)
    let dx_ptr = create_tensor_with_shape_dtype_device(
        &(0..ndim).map(|i| unsafe { *input.shape.add(i) }).collect::<Vec<_>>(),
        0.0, in_dtype, out_device,
    );
    let dx = NslTensor::from_ptr(dx_ptr);

    // grad_weight: shape [N], match weight dtype
    let dw_ptr = create_tensor_with_shape_dtype_device(&[n as i64], 0.0, weight.dtype, out_device);
    let dw = NslTensor::from_ptr(dw_ptr);

    let write_dx = |i: usize, val: f64| {
        if in_dtype == 1 { unsafe { *dx.data_f32().add(i) = val as f32 } }
        else { unsafe { *dx.data_f64().add(i) = val } }
    };
    let write_dw = |i: usize, val: f64| {
        if dw.dtype == 1 { unsafe { *dw.data_f32().add(i) = (*dw.data_f32().add(i) as f64 + val) as f32 } }
        else { unsafe { *dw.data_f64().add(i) += val } }
    };

    for row in 0..num_rows {
        let base = row * n;
        let rms_val = unsafe { *rms_t.data_f64().add(row) }.max(1e-12); // IMPORTANT-1: epsilon guard against underflow
        let rms_cubed = rms_val * rms_val * rms_val;

        let mut sum_dout_x = 0.0_f64;
        for j in 0..n {
            let g = read_grad(base + j);
            let w = read_weight(j);
            let x = read_input(base + j);
            sum_dout_x += g * w * x;
        }

        for j in 0..n {
            let g = read_grad(base + j);
            let w = read_weight(j);
            let x = read_input(base + j);

            // RMSNorm: y_j = w_j * x_j / rms
            // dx_j = w_j * g_j / rms - x_j * Σ(g_k * w_k * x_k) / (N * rms³)
            let d_x = w * g / rms_val - x * sum_dout_x / (nf * rms_cubed);
            write_dx(base + j, d_x);
            write_dw(j, g * (x / rms_val));
        }
    }

    (dx_ptr, dw_ptr)
}

/// Dropout backward: grad_input = grad_output * mask * scale
fn dropout_backward(grad_ptr: i64, mask_ptr: i64, scale: f64) -> i64 {
    // Read only by the cuda device-dispatch below.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let grad = NslTensor::from_ptr(grad_ptr);

    // Device memory: transfer to CPU, compute, transfer back
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let mask_cpu = nsl_tensor_to_device(mask_ptr, 0);
        let result_cpu = dropout_backward(grad_cpu, mask_cpu, scale);
        let result_gpu = nsl_tensor_to_device(result_cpu, grad.device as i64);
        tensor_free(grad_cpu);
        tensor_free(mask_cpu);
        tensor_free(result_cpu);
        return result_gpu;
    }
    // The host loop pairs gradient element i with mask element i, both read
    // linearly: hand it row-major operands (the mask, the forward's own
    // fresh buffer, already is one).
    crate::tensor::with_row_major([grad_ptr, mask_ptr], |[g, m]| dropout_backward_host(g, m, scale))
}

/// `dropout_backward`'s host loop; both operands row-major (`with_row_major`).
fn dropout_backward_host(grad_ptr: i64, mask_ptr: i64, scale: f64) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let mask = NslTensor::from_ptr(mask_ptr); // read by tag below: f64 on CPU, f32 after a download
    let len = grad.len as usize;
    let ndim = grad.ndim;
    let grad_dtype = grad.dtype;
    let shape = NslTensor::copy_shape(grad.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if grad_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let data_raw = crate::memory::checked_alloc(len * elem_size);
    // The branch is on GRAD's dtype; `mask` is a separate tensor whose dtype
    // need not match (on the GPU path each is downloaded on its own, and a
    // download keeps the device's f32 since C5 step 2a). Read it through the
    // dtype-dispatching accessor in both arms rather than assume f64.
    if grad_dtype == 1 {
        let data = data_raw as *mut f32;
        for i in 0..len {
            let g = unsafe { *grad.data_f32().add(i) as f64 };
            let m = mask.read_scalar_as_f64(i);
            unsafe { *data.add(i) = (g * m * scale) as f32 };
        }
    } else {
        let data = data_raw as *mut f64;
        for i in 0..len {
            let g = unsafe { *grad.data_f64().add(i) };
            let m = mask.read_scalar_as_f64(i);
            unsafe { *data.add(i) = g * m * scale };
        }
    }
    let t = Box::new(NslTensor::new(
        data_raw as *mut c_void,
        shape,
        strides,
        ndim,
        len as i64,
        0,
        grad_dtype,
        1,
        0,
    ));
    Box::into_raw(t) as i64
}

/// Conv2d backward: returns (grad_input, grad_weight, grad_bias)
fn conv2d_backward(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) -> (i64, i64, i64) {
    // Read only by the cuda device-dispatch below.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let grad = NslTensor::from_ptr(grad_ptr);

    // Device memory: transfer to CPU, compute, transfer back
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        let device = grad.device;
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let input_cpu = nsl_tensor_to_device(input_ptr, 0);
        let weight_cpu = nsl_tensor_to_device(weight_ptr, 0);
        let (dx_cpu, dw_cpu, db_cpu) = conv2d_backward(grad_cpu, input_cpu, weight_cpu, stride_h, stride_w, pad_h, pad_w);
        let dx_gpu = nsl_tensor_to_device(dx_cpu, device as i64);
        let dw_gpu = nsl_tensor_to_device(dw_cpu, device as i64);
        let db_gpu = nsl_tensor_to_device(db_cpu, device as i64);
        tensor_free(grad_cpu);
        tensor_free(input_cpu);
        tensor_free(weight_cpu);
        tensor_free(dx_cpu);
        tensor_free(dw_cpu);
        tensor_free(db_cpu);
        return (dx_gpu, dw_gpu, db_gpu);
    }
    // The host loop indexes dy, the input and the weight as row-major NCHW /
    // OIHW buffers: make them so. Both AD modes run this (the source-AD
    // `nsl_conv2d_*_backward` FFIs wrap it).
    crate::tensor::with_row_major([grad_ptr, input_ptr, weight_ptr], |[g, x, w]| {
        conv2d_backward_host(g, x, w, stride_h, stride_w, pad_h, pad_w)
    })
}

/// `conv2d_backward`'s host loop; every operand row-major (`with_row_major`).
fn conv2d_backward_host(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) -> (i64, i64, i64) {
    let grad = NslTensor::from_ptr(grad_ptr);
    let input = NslTensor::from_ptr(input_ptr);
    let weight = NslTensor::from_ptr(weight_ptr);

    let n = unsafe { *input.shape.add(0) } as usize;
    let c_in = unsafe { *input.shape.add(1) } as usize;
    let h = unsafe { *input.shape.add(2) } as usize;
    let w = unsafe { *input.shape.add(3) } as usize;

    let c_out = unsafe { *weight.shape.add(0) } as usize;
    let kh = unsafe { *weight.shape.add(2) } as usize;
    let kw = unsafe { *weight.shape.add(3) } as usize;

    let h_out = unsafe { *grad.shape.add(2) } as usize;
    let w_out = unsafe { *grad.shape.add(3) } as usize;

    let in_dtype = input.dtype;
    let grad_dtype = grad.dtype;
    // Output grads match their respective source dtypes
    let dx_dtype = in_dtype;
    let dw_dtype = weight.dtype;

    let read_grad = |i: usize| -> f64 {
        if grad_dtype == 1 { unsafe { *grad.data_f32().add(i) as f64 } } else { unsafe { *grad.data_f64().add(i) } }
    };
    let read_input = |i: usize| -> f64 {
        if in_dtype == 1 { unsafe { *input.data_f32().add(i) as f64 } } else { unsafe { *input.data_f64().add(i) } }
    };
    let read_weight = |i: usize| -> f64 {
        if weight.dtype == 1 { unsafe { *weight.data_f32().add(i) as f64 } } else { unsafe { *weight.data_f64().add(i) } }
    };

    // Allocate grad_input [N, C_in, H, W]
    let dx_ptr = create_tensor_with_shape_dtype(&[n as i64, c_in as i64, h as i64, w as i64], 0.0, dx_dtype);
    let dx = NslTensor::from_ptr(dx_ptr);

    // Allocate grad_weight [C_out, C_in, kH, kW]
    let dw_ptr = create_tensor_with_shape_dtype(&[c_out as i64, c_in as i64, kh as i64, kw as i64], 0.0, dw_dtype);
    let dw = NslTensor::from_ptr(dw_ptr);

    // Allocate grad_bias [C_out] — matches weight dtype
    let db_ptr = create_tensor_with_shape_dtype(&[c_out as i64], 0.0, dw_dtype);
    let db = NslTensor::from_ptr(db_ptr);

    let add_dx = |i: usize, val: f64| {
        if dx_dtype == 1 { unsafe { *dx.data_f32().add(i) = (*dx.data_f32().add(i) as f64 + val) as f32 } }
        else { unsafe { *dx.data_f64().add(i) += val } }
    };
    let add_dw = |i: usize, val: f64| {
        if dw_dtype == 1 { unsafe { *dw.data_f32().add(i) = (*dw.data_f32().add(i) as f64 + val) as f32 } }
        else { unsafe { *dw.data_f64().add(i) += val } }
    };
    let add_db = |i: usize, val: f64| {
        if dw_dtype == 1 { unsafe { *db.data_f32().add(i) = (*db.data_f32().add(i) as f64 + val) as f32 } }
        else { unsafe { *db.data_f64().add(i) += val } }
    };

    for ni in 0..n {
        for co in 0..c_out {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let g_idx = ni * (c_out * h_out * w_out) + co * (h_out * w_out) + oh * w_out + ow;
                    let g_val = read_grad(g_idx);

                    add_db(co, g_val);

                    for ci in 0..c_in {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let ih = oh * stride_h + ky;
                                let iw = ow * stride_w + kx;
                                if ih >= pad_h && iw >= pad_w && ih - pad_h < h && iw - pad_w < w {
                                    let real_ih = ih - pad_h;
                                    let real_iw = iw - pad_w;
                                    let input_idx = ni * (c_in * h * w) + ci * (h * w) + real_ih * w + real_iw;
                                    let weight_idx = co * (c_in * kh * kw) + ci * (kh * kw) + ky * kw + kx;

                                    add_dw(weight_idx, g_val * read_input(input_idx));
                                    add_dx(input_idx, g_val * read_weight(weight_idx));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    (dx_ptr, dw_ptr, db_ptr)
}

// ---------------------------------------------------------------------------
// Source-AD conv2d backward FFIs
// ---------------------------------------------------------------------------
// These wrap the tape-AD `conv2d_backward` so the source-AD (Wengert) compiler
// can lower Conv2d gradients to the SAME verified nested-loop math — the result
// is byte-identical to the tape path, which is what makes enabling Conv2d
// extraction in source AD a safe no-regression change.
//
// Each FFI returns exactly one of (grad_input, grad_weight, grad_bias) and frees
// the other two, so each is a single-output op matching the Wengert list's
// one-output-per-node model. Computing all three inside every call is redundant
// across the three FFIs; a fused variant returning all three at once would avoid
// that, but conv-in-source-AD is not a hot path and reusing the proven kernel
// verbatim was prioritised over micro-optimising the backward. Args mirror
// `conv2d_backward`: (grad_output, input, weight, stride_h, stride_w, pad_h, pad_w).

/// Materialize `grad` to the conv2d output shape `[N, C_out, H_out, W_out]` that
/// `conv2d_backward` indexes into.
///
/// In source AD the gradient reaching a conv from a reducing loss (e.g.
/// `sum(conv_out)`) is a *scalar*: `Sum`'s backward emits a `Broadcast` that
/// stays scalar and relies on downstream elementwise ops to broadcast
/// implicitly — but `conv2d_backward` reads `grad.shape[2]`/`[3]` for
/// `H_out`/`W_out`, so a scalar (ndim 0) would read out of bounds. This restores
/// the output-shaped gradient by filling (scalar case) or copying (matching
/// element count). If the return value differs from `grad_ptr`, the caller owns
/// and must free it. Refuses loudly on an element count that cannot be
/// reconciled with the conv output.
fn materialize_conv_output_grad(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let input = NslTensor::from_ptr(input_ptr);
    let weight = NslTensor::from_ptr(weight_ptr);

    // Shapes live on the host even for GPU tensors, so this is device-agnostic.
    let n = unsafe { *input.shape.add(0) };
    let h = unsafe { *input.shape.add(2) } as usize;
    let w = unsafe { *input.shape.add(3) } as usize;
    let c_out = unsafe { *weight.shape.add(0) };
    let kh = unsafe { *weight.shape.add(2) } as usize;
    let kw = unsafe { *weight.shape.add(3) } as usize;
    let h_out = (h + 2 * pad_h - kh) / stride_h + 1;
    let w_out = (w + 2 * pad_w - kw) / stride_w + 1;
    let shape = [n, c_out, h_out as i64, w_out as i64];
    let expected = (n as usize) * (c_out as usize) * h_out * w_out;
    let glen = grad.len as usize;

    // Already the exact output-shaped 4D gradient (the common case when the conv
    // feeds further layers): use it as-is, no allocation.
    if grad.ndim == 4
        && glen == expected
        && unsafe { *grad.shape.add(0) } == n
        && unsafe { *grad.shape.add(1) } == c_out
        && unsafe { *grad.shape.add(2) } as usize == h_out
        && unsafe { *grad.shape.add(3) } as usize == w_out
    {
        return grad_ptr;
    }

    // A gradient needing reshaping/broadcasting is read on the host; round-trip
    // through the CPU when it lives on the device so the scalar reads are valid,
    // then move the rebuilt gradient back to the original device.
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        let device = grad.device;
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let cpu_out =
            materialize_conv_output_grad(grad_cpu, input_ptr, weight_ptr, stride_h, stride_w, pad_h, pad_w);
        tensor_free(grad_cpu);
        let dev_out = nsl_tensor_to_device(cpu_out, device as i64);
        tensor_free(cpu_out);
        return dev_out;
    }

    if glen == 1 {
        // Scalar gradient (e.g. sum-loss): broadcast the single value.
        return create_tensor_with_shape_dtype(&shape, grad.read_scalar_as_f64(0), grad.dtype);
    }
    if glen == expected {
        // Right element count, wrong shape (e.g. flattened): copy in logical
        // order, which a strided view's storage order is not.
        return crate::tensor::with_row_major([grad_ptr], |[g]| {
            let grad = NslTensor::from_ptr(g);
            let out_ptr = create_tensor_with_shape_dtype(&shape, 0.0, grad.dtype);
            let out = NslTensor::from_ptr(out_ptr);
            for i in 0..expected {
                out.write_scalar_from_f64(i, grad.read_scalar_as_f64(i));
            }
            out_ptr
        });
    }

    crate::nsl_log!(ERROR, "nsl", "nsl: conv2d backward received a gradient with {glen} elements, but the \
         conv output is [{n}, {c_out}, {h_out}, {w_out}] ({expected} elements); \
         cannot materialize the output gradient."
    );
    std::process::abort();
}

/// Reify `grad_output` to the conv2d output shape once per node. Exposed so
/// the source-AD lowering can emit a single materialize call shared by the
/// input/weight/bias gradients, instead of each of those 3 FFIs redundantly
/// (and, for a scalar sum-loss gradient, expensively) reifying its own copy.
/// See `materialize_conv_output_grad` for why this is needed at all.
///
/// Unlike the internal helper's other call site (`conv2d_backward_source_ad`,
/// where the possibly-aliased result is used and discarded within the same
/// stack frame), this result becomes an independent Wengert value with its
/// own free-once-at-end-of-function lifecycle. When the shape already
/// matched, the helper returns `grad_ptr` unchanged with no refcount bump —
/// fine for a same-frame borrow, but here it would let this var's cleanup and
/// grad_ptr's own var's cleanup each free the same allocation once, double
/// freeing it. Retain in that case, mirroring `nsl_tensor_reduce_to_shape`'s
/// identical identity-path retain.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_materialize_conv_output_grad(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: i64,
    stride_w: i64,
    pad_h: i64,
    pad_w: i64,
) -> i64 {
    let result = materialize_conv_output_grad(
        grad_ptr,
        input_ptr,
        weight_ptr,
        stride_h as usize,
        stride_w as usize,
        pad_h as usize,
        pad_w as usize,
    );
    if result == grad_ptr {
        nsl_tensor_retain(grad_ptr);
    }
    result
}

/// Run `conv2d_backward` with the gradient materialized to the conv output shape.
fn conv2d_backward_source_ad(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: i64,
    stride_w: i64,
    pad_h: i64,
    pad_w: i64,
) -> (i64, i64, i64) {
    let (sh, sw, ph, pw) = (
        stride_h as usize,
        stride_w as usize,
        pad_h as usize,
        pad_w as usize,
    );
    let grad = materialize_conv_output_grad(grad_ptr, input_ptr, weight_ptr, sh, sw, ph, pw);
    let result = conv2d_backward(grad, input_ptr, weight_ptr, sh, sw, ph, pw);
    if grad != grad_ptr {
        tensor_free(grad);
    }
    result
}

/// Conv2d input gradient (shape == input). See module note above.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_conv2d_input_backward(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: i64,
    stride_w: i64,
    pad_h: i64,
    pad_w: i64,
) -> i64 {
    let (dx, dw, db) =
        conv2d_backward_source_ad(grad_ptr, input_ptr, weight_ptr, stride_h, stride_w, pad_h, pad_w);
    tensor_free(dw);
    tensor_free(db);
    dx
}

/// Conv2d weight gradient (shape == weight). See module note above.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_conv2d_weight_backward(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: i64,
    stride_w: i64,
    pad_h: i64,
    pad_w: i64,
) -> i64 {
    let (dx, dw, db) =
        conv2d_backward_source_ad(grad_ptr, input_ptr, weight_ptr, stride_h, stride_w, pad_h, pad_w);
    tensor_free(dx);
    tensor_free(db);
    dw
}

/// Conv2d bias gradient (shape == [C_out]). See module note above.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_conv2d_bias_backward(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: i64,
    stride_w: i64,
    pad_h: i64,
    pad_w: i64,
) -> i64 {
    let (dx, dw, db) =
        conv2d_backward_source_ad(grad_ptr, input_ptr, weight_ptr, stride_h, stride_w, pad_h, pad_w);
    tensor_free(dx);
    tensor_free(dw);
    db
}

/// MaxPool2d backward: scatter gradient to argmax positions
fn maxpool2d_backward(grad_ptr: i64, input_shape: &[i64], argmax: &[usize]) -> i64 {
    // Read only by the cuda device-dispatch below.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let grad = NslTensor::from_ptr(grad_ptr);

    // Device memory: transfer to CPU, compute, transfer back
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let result_cpu = maxpool2d_backward(grad_cpu, input_shape, argmax);
        let result_gpu = nsl_tensor_to_device(result_cpu, grad.device as i64);
        tensor_free(grad_cpu);
        tensor_free(result_cpu);
        return result_gpu;
    }
    // `argmax` is indexed by the output's LOGICAL (row-major) position; the
    // host loop reads gradient element i linearly against it.
    crate::tensor::with_row_major([grad_ptr], |[g]| maxpool2d_backward_host(g, input_shape, argmax))
}

/// `maxpool2d_backward`'s host loop; the gradient row-major
/// (`with_row_major`).
fn maxpool2d_backward_host(grad_ptr: i64, input_shape: &[i64], argmax: &[usize]) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let grad_dtype = grad.dtype;
    let out_ptr = create_tensor_with_shape_dtype(input_shape, 0.0, grad_dtype);
    let out = NslTensor::from_ptr(out_ptr);

    let grad_len = grad.len as usize;
    if grad_dtype == 1 {
        for (i, &idx) in argmax.iter().enumerate().take(grad_len) {
            let g_val = unsafe { *grad.data_f32().add(i) };
            unsafe { *out.data_f32().add(idx) += g_val };
        }
    } else {
        for (i, &idx) in argmax.iter().enumerate().take(grad_len) {
            let g_val = unsafe { *grad.data_f64().add(i) };
            unsafe { *out.data_f64().add(idx) += g_val };
        }
    }

    out_ptr
}

/// [`TapeOp::Cumsum`] backward: element `i` of the input is part of every
/// prefix from `i` on, so its gradient is `sum(g[j] for j >= i)` along `dim`.
fn cumsum_backward(g: i64, dim: usize) -> i64 {
    let device = NslTensor::from_ptr_ref(g).device;
    let g_host = if device > 0 { nsl_tensor_to_device(g, 0) } else { g };
    // A fresh row-major copy to sum in (the gradient may be a view).
    let grad = tensor_clone(g_host);
    if g_host != g {
        tensor_free(g_host);
    }
    let t = NslTensor::from_ptr_ref(grad);
    let shape = shape_vec_of(grad);
    let outer = shape[..dim].iter().product::<i64>() as usize;
    let size = shape[dim] as usize;
    let inner = shape[dim + 1..].iter().product::<i64>() as usize;
    for o in 0..outer {
        for k in 0..inner {
            let mut running = 0.0;
            for i in (0..size).rev() {
                let at = (o * size + i) * inner + k;
                running += t.read_scalar_as_f64(at);
                t.write_scalar_from_f64(at, running);
            }
        }
    }
    if device > 0 {
        let up = nsl_tensor_to_device(grad, device as i64);
        tensor_free(grad);
        up
    } else {
        grad
    }
}

/// [`TapeOp::Where`] backward for the branch operand of shape `shape`: the
/// output's gradient `g` where `cond` picked that branch (`picked`), 0
/// elsewhere. A one-element operand was read at every position, so its
/// gradient is the sum of those.
fn where_backward(g: i64, cond: i64, picked: bool, shape: &[i64]) -> i64 {
    let device = NslTensor::from_ptr_ref(g).device;
    let to_host = |p: i64| {
        if NslTensor::from_ptr_ref(p).device > 0 {
            nsl_tensor_to_device(p, 0)
        } else {
            p
        }
    };
    let (g_host, cond_host) = (to_host(g), to_host(cond));
    let grad = crate::tensor::with_row_major([g_host, cond_host], |[g_rm, cond_rm]| {
        let g = NslTensor::from_ptr_ref(g_rm);
        let cond = NslTensor::from_ptr_ref(cond_rm);
        let grad = create_tensor_with_shape_dtype(shape, 0.0, g.dtype);
        let t = NslTensor::from_ptr_ref(grad);
        let full = t.len == g.len;
        let mut sum = 0.0;
        for i in 0..g.len as usize {
            let at = if cond.len == 1 { 0 } else { i };
            if (cond.read_scalar_as_f64(at) != 0.0) != picked {
                continue;
            }
            if full {
                t.write_scalar_from_f64(i, g.read_scalar_as_f64(i));
            } else {
                sum += g.read_scalar_as_f64(i);
            }
        }
        if !full {
            t.write_scalar_from_f64(0, sum);
        }
        grad
    });
    if g_host != g {
        tensor_free(g_host);
    }
    if cond_host != cond {
        tensor_free(cond_host);
    }
    if device > 0 {
        let up = nsl_tensor_to_device(grad, device as i64);
        tensor_free(grad);
        up
    } else {
        grad
    }
}

/// A parameter's gradient, dense and row-major. The `Transpose` arm (every
/// stdlib `Linear` weight: `x @ w.transpose(0, 1)`) and the `Reshape` arm
/// after it hand on views, and what reads gradients past this point (the
/// optimizer kernels) reads storage in order. Consumes `grad`.
fn dense_grad(grad: i64) -> i64 {
    let t = NslTensor::from_ptr_ref(grad);
    // The device copy kernels exist for f32 and bf16; a device gradient of
    // another dtype stays the view it was.
    let copyable = t.device == 0
        || t.dtype == crate::tensor::DTYPE_F32
        || t.dtype == crate::tensor::DTYPE_BF16;
    if t.strides_are_row_major() || !copyable {
        return grad;
    }
    let _untaped = super::TapePause::new();
    let dense = crate::tensor::nsl_tensor_contiguous(grad);
    tensor_free(grad);
    dense
}

/// The first version of tape id `id` along the chain of in-place writes
/// `written_from` (each write's new id to the id it replaced).
fn entry_version(written_from: &HashMap<i64, i64>, mut id: i64) -> i64 {
    while let Some(&before) = written_from.get(&id) {
        id = before;
    }
    id
}

/// Row-major storage offsets of the elements of `region` (per dimension
/// `[start, end)`) in a row-major tensor of shape `shape`, in row-major
/// order of the region.
fn region_offsets(shape: &[i64], region: &[(i64, i64)]) -> Vec<usize> {
    let ndim = shape.len();
    let mut strides = vec![1usize; ndim];
    for d in (0..ndim.saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * shape[d + 1] as usize;
    }
    let count: usize = region.iter().map(|&(s, e)| (e - s).max(0) as usize).product();
    let mut offsets = Vec::with_capacity(count);
    if count == 0 {
        return offsets;
    }
    let mut idx: Vec<i64> = region.iter().map(|&(s, _)| s).collect();
    loop {
        offsets.push(idx.iter().zip(&strides).map(|(&i, &st)| i as usize * st).sum());
        // Odometer step, last dimension fastest.
        let mut d = ndim;
        loop {
            if d == 0 {
                return offsets;
            }
            d -= 1;
            idx[d] += 1;
            if idx[d] < region[d].1 {
                break;
            }
            idx[d] = region[d].0;
        }
    }
}

/// [`TapeOp::IndexWrite`] backward on the gradient `g` of the written
/// tensor: the gradient of the tensor before the write (`g` with the
/// elements of `region` multiplied by `keep`; exactly 0 when `keep` is 0,
/// as PyTorch's `index_put_` backward fills, so an infinite `g` there does
/// not turn into NaN).
fn index_write_backward(g: i64, region: &[(i64, i64)], keep: f64) -> i64 {
    let device = NslTensor::from_ptr_ref(g).device;
    let g_host = if device > 0 { nsl_tensor_to_device(g, 0) } else { g };
    // A fresh row-major copy (the clone materializes a strided gradient),
    // so the edit below touches no tensor anyone else holds.
    let grad_a = tensor_clone(g_host);
    if g_host != g {
        tensor_free(g_host);
    }
    let t = NslTensor::from_ptr_ref(grad_a);
    let shape: Vec<i64> = (0..t.ndim as usize).map(|i| unsafe { *t.shape.add(i) }).collect();
    for off in region_offsets(&shape, region) {
        let v = t.read_scalar_as_f64(off);
        t.write_scalar_from_f64(off, if keep == 0.0 { 0.0 } else { v * keep });
    }
    if device > 0 {
        let up = nsl_tensor_to_device(grad_a, device as i64);
        tensor_free(grad_a);
        up
    } else {
        grad_a
    }
}

/// Run backward pass. `loss_ptr` is the scalar loss tensor. `param_list` is an NslList of
/// parameter tensor pointers. Returns an NslList of gradient tensors (one per param, same order).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tape_backward(loss_ptr: i64, param_list: i64) -> i64 {
    tape_backward_impl(loss_ptr, param_list, false)
}

/// Train-block entry: identical to `nsl_tape_backward` but with the
/// disconnection backstop armed — an all-parameters-zeros backward aborts
/// loudly instead of silently training on weight decay alone. Grad blocks,
/// fuzz harnesses, and external FFI callers keep the permissive entry above
/// (asking for the gradient of an unused input is a legitimate zeros answer
/// there).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tape_backward_train(loss_ptr: i64, param_list: i64) -> i64 {
    tape_backward_impl(loss_ptr, param_list, true)
}

fn tape_backward_impl(loss_ptr: i64, param_list: i64, strict: bool) -> i64 {
    let params_nsl = NslList::from_ptr(param_list);
    let param_ptrs: Vec<i64> = (0..params_nsl.len as usize)
        .map(|i| unsafe { *params_nsl.data.add(i) })
        .collect();

    // Pause recording during backward (don't tape gradient computation)
    TAPE.with(|t| t.borrow_mut().pause_depth += 1);

    // Take ownership of tape ops (drain instead of clone) to enable eager
    // freeing of saved tensors during backward. This reduces peak memory by
    // releasing saved activations as soon as they're consumed, rather than
    // holding all of them until tape_stop(). Since we own the ops, tape_stop()
    // will see an empty ops vec and skip release_tape_op_refs().
    let ops: Vec<TapeOp> = TAPE.with(|t| {
        let mut tape = t.borrow_mut();
        std::mem::take(&mut tape.ops)
    });

    let result = run_backward_core_strict(ops, loss_ptr, &param_ptrs, strict);

    // Resume recording (paired with the `pause_depth += 1` above).
    TAPE.with(|t| t.borrow_mut().pause_depth -= 1);

    result
}

/// Pure backward core: replay `ops` in reverse against `loss_ptr` to produce
/// a gradient per parameter in `param_ptrs`, returned as an NslList in the
/// same order as `param_ptrs`.
///
/// **Headline invariant (Spec B §2):** this function reads nothing from
/// `crate::autodiff::TAPE`. It operates entirely on the passed-in ops
/// vector. The thread-local-draining wrapper `nsl_tape_backward` owns the
/// `pause_depth += 1` side effect; a later FFI (Spec B T4) will call this
/// core with ops moved out of a `GradContext` instead.
pub(crate) fn run_backward_core(
    ops: Vec<TapeOp>,
    loss_ptr: i64,
    param_ptrs: &[i64],
) -> i64 {
    run_backward_core_strict(ops, loss_ptr, param_ptrs, false)
}

/// `run_backward_core` with a disconnection backstop. When `strict` is set
/// (the train-block entry `nsl_tape_backward`), a backward in which EVERY
/// parameter falls back to `zeros_like` aborts loudly: the recorded graph
/// never reached the model, and "training" would silently proceed on weight
/// decay alone. Historically this was the reality of every GPU tape-AD train
/// step — no GPU op arm recorded on the tape. Grad blocks pass `strict=false`
/// (asking for the gradient of an unused input is a legitimate zeros answer).
pub(crate) fn run_backward_core_strict(
    mut ops: Vec<TapeOp>,
    loss_ptr: i64,
    param_ptrs: &[i64],
    strict: bool,
) -> i64 {
    // grad_map: tensor_ptr -> gradient tensor ptr
    let mut grad_map: HashMap<i64, i64> = HashMap::new();

    // Seed: gradient of loss w.r.t. itself = ones_like(loss)
    let seed = ones_like(loss_ptr);
    let loss_key = { let t = crate::tensor::NslTensor::from_ptr(loss_ptr); if t.tape_id != 0 { t.tape_id } else { loss_ptr } };
    grad_map.insert(loss_key, seed);

    // In-place writes: each version id to the one it replaced.
    let written_from: HashMap<i64, i64> = ops
        .iter()
        .filter_map(|op| match op {
            TapeOp::IndexWrite { a, out, .. } => Some((*out, *a)),
            _ => None,
        })
        .collect();

    // Walk tape in reverse, applying chain rule.
    // We iterate in reverse by index so we can mutate ops to zero out saved
    // tensor pointers after consuming them (eager free for peak memory reduction).
    ops.reverse();
    for op in ops.iter_mut() {
        match op {
            TapeOp::Add { a, b, out, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    let ga = reduce_grad_for_broadcast(g, a_shape);
                    let gb = reduce_grad_for_broadcast(g, b_shape);
                    accumulate_grad(&mut grad_map, *a, ga);
                    accumulate_grad(&mut grad_map, *b, gb);
                }
            }
            TapeOp::Sub { a, b, out, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    let ga = reduce_grad_for_broadcast(g, a_shape);
                    let g_clone = tensor_clone(g);
                    let gb_full = tensor_neg(g_clone);
                    tensor_free(g_clone); // free the clone; tensor_neg created a new tensor
                    let gb = reduce_grad_for_broadcast(gb_full, b_shape);
                    if gb != gb_full { tensor_free(gb_full); }
                    accumulate_grad(&mut grad_map, *a, ga);
                    accumulate_grad(&mut grad_map, *b, gb);
                }
            }
            TapeOp::Mul { a, b, out, saved_a, saved_b, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    // d/da(a*b) = g * b, d/db(a*b) = g * a
                    let g_clone1 = tensor_clone(g);
                    let g_clone2 = tensor_clone(g);
                    let grad_a_full = tensor_mul(g_clone1, *saved_b, 0);
                    let grad_b_full = tensor_mul(g_clone2, *saved_a, 0);
                    // Eagerly free saved tensors
                    tensor_free(*saved_a);
                    tensor_free(*saved_b);
                    *saved_a = 0;
                    *saved_b = 0;
                    tensor_free(g_clone1);
                    tensor_free(g_clone2);
                    let grad_a = reduce_grad_for_broadcast(grad_a_full, a_shape);
                    let grad_b = reduce_grad_for_broadcast(grad_b_full, b_shape);
                    if grad_a != grad_a_full { tensor_free(grad_a_full); }
                    if grad_b != grad_b_full { tensor_free(grad_b_full); }
                    accumulate_grad(&mut grad_map, *a, grad_a);
                    accumulate_grad(&mut grad_map, *b, grad_b);
                }
            }
            TapeOp::Div { a, b, out, saved_a, saved_b, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    let g_clone1 = tensor_clone(g);
                    let g_clone2 = tensor_clone(g);

                    // d/da(a/b) = g / b
                    let grad_a_full = tensor_div(g_clone1, *saved_b, 0);
                    tensor_free(g_clone1);
                    let grad_a = reduce_grad_for_broadcast(grad_a_full, a_shape);
                    if grad_a != grad_a_full { tensor_free(grad_a_full); }
                    accumulate_grad(&mut grad_map, *a, grad_a);

                    // d/db(a/b) = -g * a / b^2
                    let neg_g = tensor_neg(g_clone2);
                    tensor_free(g_clone2);
                    let neg_ga = tensor_mul(neg_g, *saved_a, 0);
                    // Clone one operand to avoid aliasing: tensor_mul(b, b)
                    // with FBIP would mutate b in-place while reading it,
                    // causing a data race on GPU.
                    let b_clone = tensor_clone(*saved_b);
                    let b_sq = tensor_mul(b_clone, *saved_b, 0);
                    // Eagerly free saved tensors after last use
                    tensor_free(*saved_a);
                    tensor_free(*saved_b);
                    *saved_a = 0;
                    *saved_b = 0;
                    let grad_b_full = tensor_div(neg_ga, b_sq, 0);
                    tensor_free(neg_g);
                    tensor_free(neg_ga);
                    tensor_free(b_sq);
                    let grad_b = reduce_grad_for_broadcast(grad_b_full, b_shape);
                    if grad_b != grad_b_full { tensor_free(grad_b_full); }
                    accumulate_grad(&mut grad_map, *b, grad_b);
                }
            }
            TapeOp::MatMul { a, b, out, saved_a, saved_b } => {
                if let Some(&g) = grad_map.get(out) {
                    // d/dA(A@B) = G @ B^T, d/dB(A@B) = A^T @ G
                    // Use -2,-1 to transpose the last two dims (correct for batched matmul)
                    let a_orig_shape = shape_vec_of(*saved_a);
                    let b_orig_shape = shape_vec_of(*saved_b);
                    let b_t = tensor_transpose(*saved_b, -2, -1);
                    let a_t = tensor_transpose(*saved_a, -2, -1);
                    // Eagerly free saved tensors — they're no longer needed after transpose
                    tensor_free(*saved_a);
                    tensor_free(*saved_b);
                    *saved_a = 0;
                    *saved_b = 0;
                    let g_clone1 = tensor_clone(g);
                    let g_clone2 = tensor_clone(g);
                    let grad_a = reduce_matmul_grad(tensor_matmul(g_clone1, b_t, 0), &a_orig_shape);
                    let grad_b = reduce_matmul_grad(tensor_matmul(a_t, g_clone2, 0), &b_orig_shape);
                    tensor_free(g_clone1);
                    tensor_free(g_clone2);
                    tensor_free(b_t);
                    tensor_free(a_t);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                    accumulate_grad(&mut grad_map, *b, grad_b);
                }
            }
            TapeOp::Cast { a, out, src_dtype } => {
                if let Some(&g) = grad_map.get(out) {
                    let g_src = if crate::tensor::NslTensor::from_ptr_ref(g).dtype == *src_dtype {
                        tensor_clone(g)
                    } else {
                        crate::tensor::precision_cast::convert_untaped(g, *src_dtype)
                    };
                    accumulate_grad(&mut grad_map, *a, g_src);
                }
            }
            TapeOp::Neg { a, out } => {
                if let Some(&g) = grad_map.get(out) {
                    let g_clone = tensor_clone(g);
                    let neg = tensor_neg(g_clone);
                    tensor_free(g_clone);
                    accumulate_grad(&mut grad_map, *a, neg);
                }
            }
            TapeOp::MulScalar { a, scalar, out } => {
                if let Some(&g) = grad_map.get(out) {
                    let g_clone = tensor_clone(g);
                    let scaled = tensor_mul_scalar(g_clone, *scalar, 0);
                    tensor_free(g_clone);
                    accumulate_grad(&mut grad_map, *a, scaled);
                }
            }
            TapeOp::AddScalar { a, out } => {
                if let Some(&g) = grad_map.get(out) {
                    accumulate_grad(&mut grad_map, *a, tensor_clone(g));
                }
            }
            TapeOp::Transpose { a, out, dim0, dim1 } => {
                if let Some(&g) = grad_map.get(out) {
                    // Backward of transpose(dim0, dim1) is transpose(dim0, dim1) again
                    let g_clone = tensor_clone(g);
                    let grad_a = tensor_transpose(g_clone, *dim0, *dim1);
                    tensor_free(g_clone);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::SumReduce { a, out, dim, input_shape, .. } => {
                if let Some(&g) = grad_map.get(out) {
                    if *dim == -1 {
                        // Global reduction: g is scalar, broadcast to input shape
                        let scalar_val = tensor_item(g);
                        let g_tensor = crate::tensor::NslTensor::from_ptr(g);
                        let g_dtype = g_tensor.dtype;
                        let g_device = g_tensor.device;
                        let ones = ones_from_shape(input_shape, g_dtype);
                        let grad_cpu = tensor_mul_scalar(ones, scalar_val, 0);
                        tensor_free(ones);
                        // ones_from_shape builds on CPU — keep the grad on the
                        // graph's device or every downstream arm sees a CPU
                        // grad against GPU saved tensors (host deref of a
                        // device pointer; see reduce_grad_for_broadcast's
                        // 2026-07-14 deferral-closure note for the twin bug).
                        let grad_a = if g_device > 0 {
                            let up = nsl_tensor_to_device(grad_cpu, g_device as i64);
                            tensor_free(grad_cpu);
                            up
                        } else {
                            grad_cpu
                        };
                        accumulate_grad(&mut grad_map, *a, grad_a);
                    } else {
                        // Dimensional reduction: broadcast g along reduced dim
                        let d = reduced_dim(*dim, input_shape);
                        let grad_a = broadcast_grad_along_dim(g, input_shape, d);
                        accumulate_grad(&mut grad_map, *a, grad_a);
                    }
                }
            }
            TapeOp::MeanReduce { a, out, dim, num_elements, input_shape, .. } => {
                if let Some(&g) = grad_map.get(out) {
                    if *dim == -1 {
                        // Global reduction
                        let scalar_val = tensor_item(g);
                        let g_tensor = crate::tensor::NslTensor::from_ptr(g);
                        let g_dtype = g_tensor.dtype;
                        let g_device = g_tensor.device;
                        let ones = ones_from_shape(input_shape, g_dtype);
                        let grad_cpu = tensor_mul_scalar(ones, scalar_val / (*num_elements as f64), 0);
                        tensor_free(ones);
                        // Keep the grad on the graph's device (see SumReduce).
                        let grad_a = if g_device > 0 {
                            let up = nsl_tensor_to_device(grad_cpu, g_device as i64);
                            tensor_free(grad_cpu);
                            up
                        } else {
                            grad_cpu
                        };
                        accumulate_grad(&mut grad_map, *a, grad_a);
                    } else {
                        // Dimensional reduction: broadcast then scale
                        let d = reduced_dim(*dim, input_shape);
                        let expanded = broadcast_grad_along_dim(g, input_shape, d);
                        let grad_a = tensor_mul_scalar(expanded, 1.0 / (*num_elements as f64), 0);
                        tensor_free(expanded);
                        accumulate_grad(&mut grad_map, *a, grad_a);
                    }
                }
            }
            TapeOp::ReduceMax { a, out, dim, saved_argmax, input_shape, .. } => {
                if let Some(&g) = grad_map.get(out) {
                    // Scatter grad to argmax positions, zero elsewhere
                    let d = reduced_dim(*dim, input_shape);
                    let grad_a = scatter_grad_to_argmax(g, input_shape, d, saved_argmax);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Gather { a, out, dim, indices_ptr, input_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    let d = reduced_dim(*dim, input_shape);
                    let grad_a = scatter_gather_grad(g, input_shape, d, *indices_ptr);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Exp { a, out, saved_out } => {
                // d/da(exp(a)) = exp(a) = saved_out
                if let Some(&g) = grad_map.get(out) {
                    let g_clone = tensor_clone(g);
                    let grad_a = tensor_mul(g_clone, *saved_out, 0);
                    tensor_free(g_clone);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Log { a, out, saved_a } => {
                // d/da(log(a)) = 1/a
                if let Some(&g) = grad_map.get(out) {
                    let g_clone = tensor_clone(g);
                    let grad_a = tensor_div(g_clone, *saved_a, 0);
                    tensor_free(g_clone);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Sqrt { a, out, saved_out } => {
                // d/da(sqrt(a)) = 1 / (2 * sqrt(a)) = 1 / (2 * saved_out)
                if let Some(&g) = grad_map.get(out) {
                    let g_clone = tensor_clone(g);
                    let two_sqrt = tensor_mul_scalar(*saved_out, 2.0, 0);
                    let grad_a = tensor_div(g_clone, two_sqrt, 0);
                    tensor_free(g_clone);
                    tensor_free(two_sqrt);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Abs { a, out, saved_a } => {
                // d/da(abs(a)) = sign(a)
                if let Some(&g) = grad_map.get(out) {
                    let g_clone = tensor_clone(g);
                    let sign = tensor_sign(*saved_a);
                    let grad_a = tensor_mul(g_clone, sign, 0);
                    tensor_free(g_clone);
                    tensor_free(sign);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Clamp { a, out, saved_a, min_val, max_val } => {
                // Gradient passes through where unclamped, zero where clamped
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = crate::tensor::nsl_tensor_clamp_backward(
                        g, *saved_a, *min_val, *max_val,
                    );
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::ReLU { a, out, saved_a } => {
                // d/da(relu(a)) = (a > 0) ? 1 : 0
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = relu_backward(g, *saved_a);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::GELU { a, out, saved_a } => {
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = gelu_backward(g, *saved_a);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::SiLU { a, out, saved_a } => {
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = silu_backward(g, *saved_a);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Sin { a, out, saved_a } => {
                // d/dx sin(x) = cos(x) * grad_out
                if let Some(&g) = grad_map.get(out) {
                    let cos_a = tensor_cos(*saved_a);
                    let ga = tensor_mul(g, cos_a, 0);
                    tensor_free(cos_a);
                    // Eagerly free saved tensor
                    tensor_free(*saved_a);
                    *saved_a = 0;
                    accumulate_grad(&mut grad_map, *a, ga);
                }
            }
            TapeOp::Cos { a, out, saved_a } => {
                // d/dx cos(x) = -sin(x) * grad_out
                if let Some(&g) = grad_map.get(out) {
                    let sin_a = tensor_sin(*saved_a);
                    let neg_sin = tensor_neg(sin_a);
                    tensor_free(sin_a);
                    let ga = tensor_mul(g, neg_sin, 0);
                    tensor_free(neg_sin);
                    // Eagerly free saved tensor
                    tensor_free(*saved_a);
                    *saved_a = 0;
                    accumulate_grad(&mut grad_map, *a, ga);
                }
            }
            TapeOp::Sigmoid { a, out, saved_out } => {
                // d/da(sigmoid(a)) = sigmoid(a) * (1 - sigmoid(a)) = out * (1 - out)
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = sigmoid_backward(g, *saved_out);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Tanh { a, out, saved_out } => {
                // d/da(tanh(a)) = 1 - tanh(a)^2 = 1 - out^2
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = tanh_backward(g, *saved_out);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Softmax { a, out, saved_out, dim } => {
                // grad_input_i = output_i * (grad_i - sum(grad * output)) along softmax dim
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = softmax_backward(g, *saved_out, *dim);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::LogSoftmax { a, out, saved_out, dim } => {
                // grad_input[i] = grad[i] - exp(log_softmax_output[i]) * sum(grad, dim)
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = log_softmax_backward(g, *saved_out, *dim);
                    tensor_free(*saved_out);
                    *saved_out = 0;
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Slice { a, out, dim, start, input_shape, dropped } => {
                // Backward: create zeros with original input shape, copy grad into [start, start+slice_len)
                if let Some(&g) = grad_map.get(out) {
                    let d = reduced_dim(*dim, input_shape);
                    let grad_a = if *dropped {
                        let kept = crate::list::nsl_list_new();
                        for (i, &size) in input_shape.iter().enumerate() {
                            crate::list::nsl_list_push(kept, if i == d { 1 } else { size });
                        }
                        let g = crate::tensor::nsl_tensor_reshape(g, kept);
                        crate::list::nsl_list_free(kept);
                        let grad_a = slice_backward(g, input_shape, d, *start as usize);
                        tensor_free(g);
                        grad_a
                    } else {
                        slice_backward(g, input_shape, d, *start as usize)
                    };
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::EmbeddingLookup { weight, indices: _, out, saved_weight, saved_indices } => {
                // Backward: scatter-add output gradient rows into weight gradient
                if let Some(&g) = grad_map.get(out) {
                    // Transfer to CPU for backward computation if on GPU
                    let g_device = crate::tensor::NslTensor::from_ptr(g).device;
                    let (g_cpu, g_needs_free) = if g_device > 0 {
                        (nsl_tensor_to_device(g, 0), true)
                    } else { (g, false) };
                    let (idx_cpu, idx_needs_free) = if crate::tensor::NslTensor::from_ptr(*saved_indices).device > 0 {
                        (nsl_tensor_to_device(*saved_indices, 0), true)
                    } else { (*saved_indices, false) };

                    let w = crate::tensor::NslTensor::from_ptr(*saved_weight);
                    let vocab_size = unsafe { *w.shape.add(0) } as usize;
                    let embed_dim = unsafe { *w.shape.add(1) } as usize;

                    let w_shape_list = tensor_shape(*saved_weight);
                    let grad_w = tensor_zeros(w_shape_list);
                    crate::list::nsl_list_free(w_shape_list);

                    let grad_w_t = crate::tensor::NslTensor::from_ptr(grad_w);
                    let grad_w_dtype = grad_w_t.dtype;

                    // Row i of the gradient and index i are read linearly
                    // (`i * embed_dim + j`, `read_index(i)`): a `.transpose`
                    // after the lookup hands over a strided gradient view.
                    crate::tensor::with_row_major([g_cpu, idx_cpu], |[g_rm, idx_rm]| {
                        let g_t = crate::tensor::NslTensor::from_ptr(g_rm);
                        let idx_t = crate::tensor::NslTensor::from_ptr(idx_rm);
                        let total_indices = idx_t.len as usize;
                        for i in 0..total_indices {
                            let idx = idx_t.read_index(i) as usize;
                            if idx < vocab_size {
                                for j in 0..embed_dim {
                                    if grad_w_dtype == 1 {
                                        // Read g by its own tag. A GPU f32 grad used to
                                        // DOWNLOAD as f64 while grad_w is the runtime's
                                        // f32 zeros, and reading g as f32 unconditionally
                                        // was the first GPU tape backward's abort site.
                                        // The download keeps f32 since C5 step 2a; a CPU
                                        // tape can still hand over an f64 grad.
                                        let g_val = if g_t.dtype == 1 { unsafe { *g_t.data_f32().add(i * embed_dim + j) } }
                                                    else { unsafe { *g_t.data_f64().add(i * embed_dim + j) as f32 } };
                                        unsafe { *grad_w_t.data_f32().add(idx * embed_dim + j) += g_val };
                                    } else {
                                        let g_val = if g_t.dtype == 1 { unsafe { *g_t.data_f32().add(i * embed_dim + j) as f64 } }
                                                    else { unsafe { *g_t.data_f64().add(i * embed_dim + j) } };
                                        unsafe { *grad_w_t.data_f64().add(idx * embed_dim + j) += g_val };
                                    }
                                }
                            }
                        }
                    });

                    if g_needs_free { tensor_free(g_cpu); }
                    if idx_needs_free { tensor_free(idx_cpu); }

                    // Eagerly free saved tensors
                    tensor_free(*saved_weight);
                    tensor_free(*saved_indices);
                    *saved_weight = 0;
                    *saved_indices = 0;

                    // Transfer grad_w to GPU if needed
                    let final_grad_w = if g_device > 0 {
                        let gpu_gw = nsl_tensor_to_device(grad_w, g_device as i64);
                        tensor_free(grad_w);
                        gpu_gw
                    } else { grad_w };
                    accumulate_grad(&mut grad_map, *weight, final_grad_w);
                }
            }
            TapeOp::Cat { inputs, out, dim, split_sizes } => {
                // Backward: split the gradient along the cat dim into pieces
                if let Some(&g) = grad_map.get(out) {
                    let grads = cat_backward(g, reduced_dim(*dim, &shape_vec_of(g)), split_sizes);
                    for (i, grad_piece) in grads.into_iter().enumerate() {
                        accumulate_grad(&mut grad_map, inputs[i], grad_piece);
                    }
                }
            }
            TapeOp::LayerNorm { input, weight, bias, out, saved_input, saved_mean, saved_inv_std, saved_weight } => {
                if let Some(&g) = grad_map.get(out) {
                    let grad_input = layernorm_backward(g, *saved_input, *saved_mean, *saved_inv_std, *saved_weight);
                    // Eagerly free saved tensors
                    tensor_free(*saved_input);
                    tensor_free(*saved_mean);
                    tensor_free(*saved_inv_std);
                    tensor_free(*saved_weight);
                    *saved_input = 0;
                    *saved_mean = 0;
                    *saved_inv_std = 0;
                    *saved_weight = 0;
                    accumulate_grad(&mut grad_map, *input, grad_input.0);
                    accumulate_grad(&mut grad_map, *weight, grad_input.1);
                    accumulate_grad(&mut grad_map, *bias, grad_input.2);
                }
            }
            TapeOp::RMSNorm { input, weight, out, saved_input, saved_rms, saved_weight } => {
                if let Some(&g) = grad_map.get(out) {
                    let grad_result = rmsnorm_backward(g, *saved_input, *saved_rms, *saved_weight);
                    // Eagerly free saved tensors
                    tensor_free(*saved_input);
                    tensor_free(*saved_rms);
                    tensor_free(*saved_weight);
                    *saved_input = 0;
                    *saved_rms = 0;
                    *saved_weight = 0;
                    accumulate_grad(&mut grad_map, *input, grad_result.0);
                    accumulate_grad(&mut grad_map, *weight, grad_result.1);
                }
            }
            TapeOp::Dropout { a, out, saved_mask, scale } => {
                // grad_input = grad_output * mask * scale
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = dropout_backward(g, *saved_mask, *scale);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Conv2d { input, weight, bias, out, saved_input, saved_weight, stride_h, stride_w, pad_h, pad_w } => {
                if let Some(&g) = grad_map.get(out) {
                    let (grad_input, grad_weight, grad_bias) = conv2d_backward(
                        g, *saved_input, *saved_weight, *stride_h, *stride_w, *pad_h, *pad_w,
                    );
                    // Eagerly free saved tensors
                    tensor_free(*saved_input);
                    tensor_free(*saved_weight);
                    *saved_input = 0;
                    *saved_weight = 0;
                    accumulate_grad(&mut grad_map, *input, grad_input);
                    accumulate_grad(&mut grad_map, *weight, grad_weight);
                    if *bias != 0 {
                        accumulate_grad(&mut grad_map, *bias, grad_bias);
                    } else {
                        tensor_free(grad_bias);
                    }
                }
            }
            TapeOp::MaxPool2d { a, out, saved_argmax, input_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = maxpool2d_backward(g, input_shape, saved_argmax);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Unsqueeze { input, out, input_shape } => {
                // Unsqueeze backward: reshape gradient back to original shape
                if let Some(&g) = grad_map.get(out) {
                    let grad_input = reshape_to_shape(g, input_shape);
                    accumulate_grad(&mut grad_map, *input, grad_input);
                }
            }
            TapeOp::Expand { input, out, original_shape } => {
                // Expand backward: sum along each broadcast dimension, then reshape to original shape
                if let Some(&g) = grad_map.get(out) {
                    let grad_t = crate::tensor::NslTensor::from_ptr(g);
                    let grad_shape: Vec<i64> = unsafe {
                        std::slice::from_raw_parts(grad_t.shape, grad_t.ndim as usize)
                    }.to_vec();

                    // Right-align original shape with grad shape
                    let offset = grad_shape.len() - original_shape.len();
                    let mut result = tensor_clone(g);

                    // Sum along broadcast dims (iterate in reverse to keep dim indices stable)
                    for d in (0..grad_shape.len()).rev() {
                        let orig_d = if d >= offset { original_shape[d - offset] } else { 1 };
                        if orig_d == 1 && grad_shape[d] > 1 {
                            let old = result;
                            result = nsl_tensor_sum_dim(result, d as i64, 1); // keepdim=1
                            tensor_free(old);
                        }
                    }
                    // Reshape to original shape
                    let old = result;
                    result = reshape_to_shape(result, original_shape);
                    if old != result { tensor_free(old); }

                    accumulate_grad(&mut grad_map, *input, result);
                }
            }
            TapeOp::Stack { inputs, out, dim } => {
                // Stack backward: select gradient slice for each input
                if let Some(&g) = grad_map.get(out) {
                    for (i, input_id) in inputs.iter().enumerate() {
                        let grad_piece = nsl_tensor_select(g, *dim, i as i64);
                        accumulate_grad(&mut grad_map, *input_id, grad_piece);
                    }
                }
            }
            TapeOp::FlashAttention {
                q, k, v, out, logsumexp, scale,
                batch, heads, seq_len, head_dim, causal,
                saved_q, saved_k, saved_v, ..
            } => {
                let out_key = { let t = crate::tensor::NslTensor::from_ptr(*out); if t.tape_id != 0 { t.tape_id } else { *out } };
                if let Some(&g) = grad_map.get(&out_key) {
                    let scale_bits = scale.to_bits() as i64;
                    let causal_i = if *causal { 1i64 } else { 0i64 };

                    let result_list = crate::flash_attention::nsl_flash_attention_backward(
                        g,
                        *saved_q, *saved_k, *saved_v,
                        *out, *logsumexp,
                        scale_bits,
                        *batch, *heads, *seq_len, *head_dim,
                        causal_i,
                        0, 0, 0, 0, // no PTX pointers — tape-based path uses CPU fallback
                        // Tier B extension (planner spec §4): disabled sentinel.
                        0, 0,
                        // PCA Stage C: no segment mask on the tape path (the
                        // fused packed-SDPA channel is source-AD-only).
                        0,
                    );

                    // Eagerly free saved Q, K, V and intermediates
                    tensor_free(*saved_q);
                    tensor_free(*saved_k);
                    tensor_free(*saved_v);
                    tensor_free(*out);
                    tensor_free(*logsumexp);
                    *saved_q = 0;
                    *saved_k = 0;
                    *saved_v = 0;
                    *out = 0;
                    *logsumexp = 0;

                    let list = crate::list::NslList::from_ptr(result_list);
                    let dq_ptr = unsafe { *list.data.add(0) };
                    let dk_ptr = unsafe { *list.data.add(1) };
                    let dv_ptr = unsafe { *list.data.add(2) };

                    accumulate_grad(&mut grad_map, *q, dq_ptr);
                    accumulate_grad(&mut grad_map, *k, dk_ptr);
                    accumulate_grad(&mut grad_map, *v, dv_ptr);

                    crate::list::nsl_list_free(result_list);
                }
            }
            TapeOp::BiasAdd { tensor, bias, out } => {
                // grad_tensor = upstream grad (same shape as tensor [M, N])
                // grad_bias = sum(upstream grad, dim=0) -> [N]
                if let Some(&g) = grad_map.get(out) {
                    // grad for tensor is just the upstream gradient
                    let grad_tensor = tensor_clone(g);
                    accumulate_grad(&mut grad_map, *tensor, grad_tensor);

                    // grad for bias = sum over batch dim (rows)
                    let g_t_raw = crate::tensor::NslTensor::from_ptr(g);
                    let g_device_bias = g_t_raw.device;
                    // Transfer to CPU if on GPU
                    let (g_bias_cpu, g_bias_free) = if g_device_bias > 0 {
                        (nsl_tensor_to_device(g, 0), true)
                    } else { (g, false) };
                    let g_t = crate::tensor::NslTensor::from_ptr(g_bias_cpu);
                    if g_t.ndim < 1 {
                        crate::nsl_log!(ERROR, "nsl", "nsl: BiasAdd backward got a 0-d gradient");
                        std::process::abort();
                    }
                    // The bias ran along the last dimension; its gradient
                    // is the sum over every leading one. (It read dims 0 and
                    // 1 as rows and columns, which is right only in 2-D.)
                    let cols = unsafe { *g_t.shape.add(g_t.ndim as usize - 1) } as usize;
                    let rows = if cols == 0 { 0 } else { g_t.len as usize / cols };

                    let g_dtype = g_t.dtype;
                    let grad_bias = crate::cpu::create_tensor_with_shape_rs_dtype(&[cols as i64], g_dtype);
                    let grad_bias_t = crate::tensor::NslTensor::from_ptr(grad_bias);
                    // Element (i, j) is read at `i * cols + j`: a strided
                    // gradient view (a `.transpose` after the op) must be
                    // made row-major first.
                    crate::tensor::with_row_major([g_bias_cpu], |[g_rm]| {
                        let g_t = crate::tensor::NslTensor::from_ptr(g_rm);
                        for i in 0..rows {
                            for j in 0..cols {
                                if g_dtype == 1 {
                                    let gv = unsafe { *g_t.data_f32().add(i * cols + j) };
                                    unsafe { *grad_bias_t.data_f32().add(j) += gv };
                                } else {
                                    let gv = unsafe { *g_t.data_f64().add(i * cols + j) };
                                    unsafe { *grad_bias_t.data_f64().add(j) += gv };
                                }
                            }
                        }
                    });
                    if g_bias_free { tensor_free(g_bias_cpu); }

                    // Transfer bias grad to GPU if needed
                    let final_grad_bias = if g_device_bias > 0 {
                        let gpu_gb = nsl_tensor_to_device(grad_bias, g_device_bias as i64);
                        tensor_free(grad_bias);
                        gpu_gb
                    } else { grad_bias };
                    accumulate_grad(&mut grad_map, *bias, final_grad_bias);
                }
            }
            TapeOp::Fp8MatMul { a, b, out, saved_a, saved_b, scale_a, scale_b, k_dim, device } => {
                if let Some(&g) = grad_map.get(out) {
                    let _ = (k_dim, device);

                    // One E5M2 quantization per tensor. The previous shape —
                    // `calibrate_gradient_scale(g)` plus two
                    // `fp8_matmul_e5m2_backward` calls, each of which casts
                    // both of its operands — quantized g THREE times, and on
                    // GPU every cast is a synchronous D2H/H2D round-trip
                    // (five stagings per matmul per step). Cast g once with
                    // scale 0.0: `nsl_fp8_cast`'s auto-compute is the same
                    // amax/FP8E5M2_MAX rule calibrate applied, and the
                    // quantized operands feed plain matmuls, which is
                    // exactly what `fp8_matmul_e5m2_backward` (still the
                    // reference form, gated by its own tests) does inside.
                    let g_q = crate::fp8::nsl_fp8_quantize_e5m2(g, 0.0);

                    let a_orig_shape = shape_vec_of(*saved_a);
                    let b_orig_shape = shape_vec_of(*saved_b);
                    let b_t = tensor_transpose(*saved_b, -2, -1);
                    let b_q = crate::fp8::nsl_fp8_quantize_e5m2(b_t, *scale_b as f64);
                    tensor_free(b_t);
                    let grad_a =
                        reduce_matmul_grad(crate::tensor::nsl_tensor_matmul(g_q, b_q, 0), &a_orig_shape);
                    tensor_free(b_q);

                    let a_t = tensor_transpose(*saved_a, -2, -1);
                    // Eagerly free saved tensors after transpose
                    tensor_free(*saved_a);
                    tensor_free(*saved_b);
                    *saved_a = 0;
                    *saved_b = 0;
                    let a_q = crate::fp8::nsl_fp8_quantize_e5m2(a_t, *scale_a as f64);
                    tensor_free(a_t);
                    let grad_b =
                        reduce_matmul_grad(crate::tensor::nsl_tensor_matmul(a_q, g_q, 0), &b_orig_shape);
                    tensor_free(a_q);
                    tensor_free(g_q);

                    accumulate_grad(&mut grad_map, *a, grad_a);
                    accumulate_grad(&mut grad_map, *b, grad_b);
                }
            }
            TapeOp::RotateHalf { a, out } => {
                // rotate_half(x) = [-x[D/2:], x[:D/2]]
                // backward: grad_input = [grad[D/2:], -grad[:D/2]] = -rotate_half(grad)
                if let Some(&g) = grad_map.get(out) {
                    let rotated = tensor_rotate_half(g);
                    let neg_rotated = tensor_neg(rotated);
                    tensor_free(rotated);
                    accumulate_grad(&mut grad_map, *a, neg_rotated);
                }
            }
            TapeOp::Cumsum { a, out, dim } => {
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = cumsum_backward(g, *dim as usize);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Where { a, b, out, saved_cond, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = where_backward(g, *saved_cond, true, a_shape);
                    let grad_b = where_backward(g, *saved_cond, false, b_shape);
                    tensor_free(*saved_cond);
                    *saved_cond = 0;
                    accumulate_grad(&mut grad_map, *a, grad_a);
                    accumulate_grad(&mut grad_map, *b, grad_b);
                }
            }
            TapeOp::Reshape { a, out, input_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    // Reshape the gradient back to the input's shape. The
                    // result is a view holding a data_owner ref on `g`, so
                    // the final grad_map sweep freeing `g` composes safely.
                    let shape_list = crate::list::nsl_list_new();
                    for &d in input_shape.iter() {
                        crate::list::nsl_list_push(shape_list, d);
                    }
                    let grad_a = crate::tensor::nsl_tensor_reshape(g, shape_list);
                    crate::list::nsl_list_free(shape_list);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::IndexWrite { a, out, region, keep } => {
                // `out` is produced by this op alone and every op that read
                // it ran later in the forward, so its gradient is complete;
                // nothing looks it up again (a written parameter's gradient
                // is read under its entry id, below).
                if let Some(g) = grad_map.remove(out) {
                    let grad_a = index_write_backward(g, region, *keep);
                    tensor_free(g);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
        }
    }

    // Build result list: look up by tape_id when active, raw ptr fallback
    let result_list = crate::list::nsl_list_new();
    let mut zeros_fallbacks = 0usize;
    // NSL_TAPE_DEBUG_DUMP=1: print each param's tape key and the length of
    // the grad about to be returned for it. This is the tool that localized
    // the batched-matmul broadcast bug (a [b,s,v]-shaped dW landing on a
    // [d,v] param) — the param/grad length alignment here is the tape's
    // output contract, and a mismatch aborts far away, inside the
    // optimizer's in-place update.
    let debug_dump = std::env::var("NSL_TAPE_DEBUG_DUMP").ok().as_deref() == Some("1");
    for ptr in param_ptrs {
        let key = { let t = crate::tensor::NslTensor::from_ptr(*ptr); if t.tape_id != 0 { t.tape_id } else { *ptr } };
        // A parameter written in place during the forward carries the id of
        // its last version; its gradient is the one of the value it entered
        // the block with, the first version.
        let key = entry_version(&written_from, key);
        if debug_dump {
            let t = crate::tensor::NslTensor::from_ptr(*ptr);
            let glen = grad_map.get(&key).map(|g| crate::tensor::NslTensor::from_ptr(*g).len);
            crate::nsl_log!(INFO, "tape-dump", "[tape-dump] param ptr={ptr:#x} tape_id={} len={} -> grad len={:?}", t.tape_id, t.len, glen);
        }
        if let Some(grad) = grad_map.remove(&key) {
            crate::list::nsl_list_push(result_list, dense_grad(grad));
        } else {
            // No gradient computed for this param — return zeros_like
            zeros_fallbacks += 1;
            let shape_list = tensor_shape(*ptr);
            let zeros = tensor_zeros(shape_list);
            crate::list::nsl_list_free(shape_list);
            crate::list::nsl_list_push(result_list, zeros);
        }
    }

    // Disconnection backstop (see run_backward_core_strict doc).
    if strict
        && !param_ptrs.is_empty()
        && zeros_fallbacks == param_ptrs.len()
        && std::env::var("NSL_TAPE_ALLOW_DISCONNECTED").ok().as_deref() != Some("1")
    {
        crate::nsl_log!(ERROR, "tape-ad", 
            "[tape-ad] FATAL: backward produced a gradient for NONE of the {} parameters — \
             the recorded graph is disconnected from the loss ({} tape ops). Either the loss \
             does not depend on the model, or a forward op skipped tape recording. Training \
             would silently degenerate to weight-decay-only updates. Use --source-ad (the \
             production AD path), or set NSL_TAPE_ALLOW_DISCONNECTED=1 to proceed anyway.",
            param_ptrs.len(),
            ops.len(),
        );
        std::process::abort();
    }

    // Free all remaining intermediate gradient tensors (seed, activation grads, etc.)
    for (_, grad_tensor) in grad_map {
        tensor_free(grad_tensor);
    }

    // Release any saved tensor refs that weren't eagerly freed during backward
    // (ops whose output had no gradient, or ops we didn't add eager-free to).
    // Zeroed-out pointers (from eager free) are skipped by tensor_free(0).
    super::release_tape_op_refs(&ops);

    result_list
}

/// Debug training hook: print gradient checksums (sum of absolute values) per parameter.
/// Detects NaN gradients, zero gradients, and misrouted gradient accumulation.
/// Called when `--debug-training` is active.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_debug_grad_checksum(grads_list: i64, num_params: i64) {
    let grads = NslList::from_ptr(grads_list);
    let n = num_params as usize;
    crate::nsl_log!(INFO, "debug-training", "[debug-training] gradient checksums ({} params):", n);
    for i in 0..n {
        let grad_ptr = unsafe { *grads.data.add(i) };
        if grad_ptr == 0 {
            crate::nsl_log!(WARN, "autodiff", "  param[{}]: NULL gradient", i);
            continue;
        }
        let grad = NslTensor::from_ptr(grad_ptr);
        // Device memory: transfer to CPU for reading
        let (actual_ptr, needs_free) = if grad.device > 0 {
            (nsl_tensor_to_device(grad_ptr, 0), true)
        } else {
            (grad_ptr, false)
        };
        let grad = NslTensor::from_ptr(actual_ptr);
        let len = grad.len as usize;
        let mut sum_abs: f64 = 0.0;
        // Signed sum too: it is the directional derivative of the loss
        // along the all-ones perturbation of this parameter, so a
        // finite-difference probe (L(w+eps) - L(w-eps)) / 2eps can verify
        // it INDEPENDENTLY of any AD implementation — the arbiter that
        // settled which AD mode's wq/wk gradients were wrong (item-5
        // handoff investigation).
        let mut sum_signed: f64 = 0.0;
        let mut has_nan = false;
        let mut has_inf = false;
        let mut all_zero = true;

        if grad.dtype == 1 {
            for j in 0..len {
                let v = unsafe { *grad.data_f32().add(j) } as f64;
                if v.is_nan() { has_nan = true; }
                if v.is_infinite() { has_inf = true; }
                if v != 0.0 { all_zero = false; }
                sum_abs += v.abs();
                sum_signed += v;
            }
        } else {
            for j in 0..len {
                let v = unsafe { *grad.data_f64().add(j) };
                if v.is_nan() { has_nan = true; }
                if v.is_infinite() { has_inf = true; }
                if v != 0.0 { all_zero = false; }
                sum_abs += v.abs();
                sum_signed += v;
            }
        }

        let status = if has_nan {
            "NaN DETECTED"
        } else if has_inf {
            "Inf DETECTED"
        } else if all_zero {
            "ALL ZEROS"
        } else {
            "ok"
        };
        crate::nsl_log!(INFO, "autodiff", 
            "  param[{}]: sum|grad|={:.6e}  sum(grad)={:.9e}  len={}  [{}]",
            i, sum_abs, sum_signed, len, status
        );
        if needs_free { tensor_free(actual_ptr); }
    }
}
