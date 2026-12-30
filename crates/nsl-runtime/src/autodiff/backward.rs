use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::MaybeUninit;

use crate::elementwise::Float;
use crate::list::NslList;
use crate::par::{self, Shared};
use crate::tensor::halfprec;
use crate::tensor::strided_copy::{copy_strided, layout, row_major_strides};
use crate::tensor::activation::{
    gelu_tanh_deriv_f32, gelu_tanh_deriv_f64, silu_deriv_f32, silu_deriv_f64,
};
use crate::vmath::{self, SliceOp};
use crate::tensor::{
    nsl_tensor_clone as tensor_clone,
    nsl_tensor_cos as tensor_cos,
    nsl_tensor_div as tensor_div,
    nsl_tensor_free as tensor_free,
    nsl_tensor_item as tensor_item,
    nsl_tensor_matmul as tensor_matmul,
    nsl_tensor_mul as tensor_mul,
    nsl_tensor_mul_scalar as tensor_mul_scalar,
    nsl_tensor_div_scalar as tensor_div_scalar,
    nsl_tensor_neg as tensor_neg,
    nsl_tensor_retain,
    nsl_tensor_rotate_half as tensor_rotate_half,
    nsl_tensor_select as nsl_tensor_select,
    nsl_tensor_shape as tensor_shape,
    nsl_tensor_sin as tensor_sin,
    nsl_tensor_sum_dim as nsl_tensor_sum_dim,
    nsl_tensor_to_device,
    nsl_tensor_transpose as tensor_transpose,
    nsl_tensor_zeros as tensor_zeros,
    NslTensor,
};

use super::activity::{out_key, tensor_key, Plan};
use super::kernels::{AddRows, LayerNormBackward};
use super::grad_utils::{
    accumulate_grad, broadcast_grad_along_dim, create_tensor_with_shape_dtype,
    create_tensor_with_shape_dtype_device, ones_like, reduce_grad_for_broadcast, reshape_to_shape,
    scatter_gather_grad, scatter_grad_to_argmax, widen_grad,
};
use super::matmul_grad::summed_weight_grad;
use super::{ones_from_shape, TapeOp, TAPE};

/// The upstream gradient as an operand of an op that only reads its inputs
/// (arithmetic and matmul with no relinquish flag, and the reductions). On the
/// host that is the gradient itself with one more reference, so nothing is
/// copied; a device gradient is copied, as these arms have always done there.
/// Free the result either way.
fn read_operand(grad_ptr: i64) -> i64 {
    if NslTensor::from_ptr_ref(grad_ptr).device > 0 {
        tensor_clone(grad_ptr)
    } else {
        nsl_tensor_retain(grad_ptr);
        grad_ptr
    }
}

/// The upstream gradient `g`, filed under `key`, for a rule that passes it on
/// as it is, or as a view of it. When this op is the last to need it and
/// nothing else refers to it, `g` itself is taken out of `grads`, otherwise a
/// row-major copy is made. Either way the result is row-major, no one else sees
/// its buffer, and it is the caller's to free.
fn hand_on(grads: &mut HashMap<i64, i64>, plan: &Plan, key: i64, g: i64) -> i64 {
    if plan.last_read(key) && held_alone(NslTensor::from_ptr_ref(g)) {
        grads.remove(&key);
        // As the copy would, it goes on without a tape id.
        NslTensor::from_ptr(g).tape_id = 0;
        g
    } else {
        tensor_clone(g)
    }
}

/// Whether `t` is a row-major host tensor whose buffer only the holder of its
/// one reference can reach: its own, or that of a tensor it is the only view
/// of.
fn held_alone(t: &NslTensor) -> bool {
    let sole = |t: &NslTensor| t.refcount.load(std::sync::atomic::Ordering::SeqCst) == 1;
    if t.device != 0 || !sole(t) || !t.strides_are_row_major() {
        return false;
    }
    if t.data_owner == 0 {
        return t.owns_data != 0;
    }
    // A view of part of a larger buffer is copied: the copy frees the rest.
    let owner = NslTensor::from_ptr_ref(t.data_owner);
    owner.data_owner == 0 && owner.owns_data != 0 && sole(owner) && owner.len == t.len
}

/// The gradient of `bias_add`'s bias, which ran along the last dimension of the
/// output: the output's gradient `g` summed over every other one, on `g`'s
/// device.
fn bias_backward(g: i64) -> i64 {
    let device = NslTensor::from_ptr_ref(g).device;
    // Transfer to CPU if on GPU
    let g_host = if device > 0 { nsl_tensor_to_device(g, 0) } else { g };
    let g_t = NslTensor::from_ptr_ref(g_host);
    if g_t.ndim < 1 {
        crate::nsl_log!(ERROR, "nsl", "nsl: BiasAdd backward got a 0-d gradient");
        std::process::abort();
    }
    // The sum over every leading dimension. (It read dims 0 and 1 as rows and
    // columns, which is right only in 2-D.)
    let cols = unsafe { *g_t.shape.add(g_t.ndim as usize - 1) } as usize;
    let rows = (g_t.len as usize).checked_div(cols).unwrap_or(0);

    let grad_bias = crate::cpu::create_tensor_with_shape_rs_dtype(&[cols as i64], g_t.dtype);
    let grad_bias_t = NslTensor::from_ptr_ref(grad_bias);
    // Element (i, j) is read at `i * cols + j`: a strided gradient view (a
    // `.transpose` after the op) must be made row-major first.
    crate::tensor::with_row_major([g_host], |[g_rm]| {
        let g_t = NslTensor::from_ptr_ref(g_rm);
        use std::slice::{from_raw_parts as part, from_raw_parts_mut as part_mut};
        // SAFETY: `g_t` is row-major with `rows * cols` elements, the new sums
        // hold `cols` of its dtype, and neither pointer is null.
        unsafe {
            if g_t.dtype == 1 {
                let (rows, sums) = (part(g_t.data_f32(), rows * cols), part_mut(grad_bias_t.data_f32(), cols));
                vmath::vectorised(AddRows { rows, sums });
            } else {
                let (rows, sums) = (part(g_t.data_f64(), rows * cols), part_mut(grad_bias_t.data_f64(), cols));
                vmath::vectorised(AddRows { rows, sums });
            }
        }
    });
    if device == 0 {
        return grad_bias;
    }
    tensor_free(g_host);
    // Transfer bias grad to GPU if needed
    let up = nsl_tensor_to_device(grad_bias, device as i64);
    tensor_free(grad_bias);
    up
}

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

/// A new row-major tensor shaped like `saved`, each element computed from the
/// gradient's and `saved`'s at the same position. Both operands are row-major
/// host tensors of `saved`'s dtype, f32 or f64. `ns` is a rough cost of one
/// element, f32 then f64.
fn backward_map(
    grad_ptr: i64,
    saved_ptr: i64,
    [f32_ns, f64_ns]: [usize; 2],
    f32_op: impl Fn(f32, f32) -> f32 + Sync + Copy,
    f64_op: impl Fn(f64, f64) -> f64 + Sync + Copy,
) -> i64 {
    // Shared references: the two handles may be one tensor.
    let grad = NslTensor::from_ptr_ref(grad_ptr);
    let saved = NslTensor::from_ptr_ref(saved_ptr);
    let len = saved.len as usize;
    assert_eq!(grad.len, saved.len, "backward: the gradient and the saved tensor differ in size");
    let ndim = saved.ndim;
    let dtype = saved.dtype;
    let shape = NslTensor::copy_shape(saved.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let data = if dtype == 1 {
        let src = [grad.data_f32() as *const f32, saved.data_f32() as *const f32];
        let dst = crate::memory::checked_alloc(len * std::mem::size_of::<f32>()) as *mut f32;
        // SAFETY: both operands have `len` elements and `dst` is new.
        unsafe { vmath::map_into(src, dst, len, f32_ns, move |[g, x]| f32_op(g, x)) };
        dst as *mut c_void
    } else {
        let src = [grad.data_f64() as *const f64, saved.data_f64() as *const f64];
        let dst = crate::memory::checked_alloc(len * std::mem::size_of::<f64>()) as *mut f64;
        // SAFETY: as above.
        unsafe { vmath::map_into(src, dst, len, f64_ns, move |[g, x]| f64_op(g, x)) };
        dst as *mut c_void
    };
    let t = Box::new(NslTensor::new(data, shape, strides, ndim, len as i64, 0, dtype, 1, 0));
    Box::into_raw(t) as i64
}

/// ReLU backward: grad * (input <= 0 ? 0 : 1). A NaN input passes the
/// gradient, as in PyTorch, so that a diverged value is not dropped from it.
/// (The GPU kernel drops it.)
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
    backward_map(
        grad_ptr,
        input_ptr,
        [1, 1],
        |g, x| if x <= 0.0 { 0.0 } else { g },
        |g, x| if x <= 0.0 { 0.0 } else { g },
    )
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
/// The same function as the source-AD kernel, so the two have the same bits.
fn gelu_backward_host(grad_ptr: i64, input_ptr: i64) -> i64 {
    backward_map(
        grad_ptr,
        input_ptr,
        [2, 20],
        |g, x| g * gelu_tanh_deriv_f32(x),
        |g, x| g * gelu_tanh_deriv_f64(x),
    )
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
/// The same function as the source-AD kernel, so the two have the same bits.
fn silu_backward_host(grad_ptr: i64, input_ptr: i64) -> i64 {
    backward_map(
        grad_ptr,
        input_ptr,
        [1, 10],
        |g, x| g * silu_deriv_f32(x),
        |g, x| g * silu_deriv_f64(x),
    )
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
    backward_map(grad_ptr, out_ptr, [1, 1], |g, o| g * o * (1.0 - o), |g, o| g * o * (1.0 - o))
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
    backward_map(grad_ptr, out_ptr, [1, 1], |g, o| g * (1.0 - o * o), |g, o| g * (1.0 - o * o))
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
    backward_slices(grad_ptr, out_ptr, dim, SoftmaxBackward)
}

/// One slice of `softmax_backward`, in f64: `o * (g - sum(g * o))`.
#[derive(Clone, Copy)]
struct SoftmaxBackward;

macro_rules! softmax_backward_slice {
    ($t:ty) => {
        impl SliceOp<$t, 2> for SoftmaxBackward {
            #[inline(always)]
            fn apply<'d>(
                self,
                _: usize,
                [g, o]: [&[$t]; 2],
                out: &'d mut [MaybeUninit<$t>],
            ) -> &'d mut [$t] {
                let (g, o) = (&g[..out.len()], &o[..out.len()]);
                let dot = g.iter().zip(o).fold(0.0_f64, |dot, (&g, &o)| dot + g as f64 * o as f64);
                vmath::fill(out, |k| (o[k] as f64 * (g[k] as f64 - dot)) as $t)
            }
        }
    };
}
softmax_backward_slice!(f32);
softmax_backward_slice!(f64);

/// A new row-major tensor shaped like `out`, `op` of each slice along `dim` of
/// the gradient and `out`. Both operands are row-major host tensors of `out`'s
/// dtype, f32 or f64.
fn backward_slices<Op>(grad_ptr: i64, out_ptr: i64, dim: i64, op: Op) -> i64
where
    Op: SliceOp<f32, 2> + SliceOp<f64, 2>,
{
    let grad = NslTensor::from_ptr_ref(grad_ptr);
    let out = NslTensor::from_ptr_ref(out_ptr);
    let len = out.len as usize;
    assert_eq!(grad.len, out.len, "backward: the gradient and the saved tensor differ in size");
    let ndim = out.ndim;
    let out_dtype = out.dtype;
    let shape = NslTensor::copy_shape(out.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);

    let d = if dim < 0 { (ndim + dim) as usize } else { dim as usize };
    let extents = vmath::axis_extents(&shape_vec_of(out_ptr), d);
    let data = if out_dtype == 1 {
        let src = [grad.data_f32() as *const f32, out.data_f32() as *const f32];
        let dst = crate::memory::checked_alloc(len * std::mem::size_of::<f32>()) as *mut f32;
        // SAFETY: the extents are `out`'s, both operands have its size, and
        // `dst` is new.
        unsafe { vmath::apply_to_slices(src, dst, extents, 4, op) };
        dst as *mut c_void
    } else {
        let src = [grad.data_f64() as *const f64, out.data_f64() as *const f64];
        let dst = crate::memory::checked_alloc(len * std::mem::size_of::<f64>()) as *mut f64;
        // SAFETY: as above.
        unsafe { vmath::apply_to_slices(src, dst, extents, 10, op) };
        dst as *mut c_void
    };
    let t = Box::new(NslTensor::new(
        data,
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
    backward_slices(grad_ptr, out_ptr, dim, LogSoftmaxBackward)
}

/// One slice of `log_softmax_backward`: `g - exp(o) * sum(g)`, with the sum
/// and the subtraction in f64.
#[derive(Clone, Copy)]
struct LogSoftmaxBackward;

macro_rules! log_softmax_backward_slice {
    ($t:ty, $exp:path) => {
        impl SliceOp<$t, 2> for LogSoftmaxBackward {
            #[inline(always)]
            fn apply<'d>(
                self,
                _: usize,
                [g, o]: [&[$t]; 2],
                out: &'d mut [MaybeUninit<$t>],
            ) -> &'d mut [$t] {
                let (g, o) = (&g[..out.len()], &o[..out.len()]);
                let sum = g.iter().fold(0.0_f64, |sum, &g| sum + g as f64);
                vmath::fill(out, |k| (g[k] as f64 - $exp(o[k]) as f64 * sum) as $t)
            }
        }
    };
}
log_softmax_backward_slice!(f32, vmath::exp_f32_underflowing);
log_softmax_backward_slice!(f64, vmath::exp_f64);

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
    slice_backward_host(grad_ptr, input_shape, dim, start)
}

/// `slice_backward` on the host: the zeros, with the gradient's box copied into
/// its place among them. A pure copy, so any strides will do.
fn slice_backward_host(grad_ptr: i64, input_shape: &[i64], dim: usize, start: usize) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let (shape, strides) = crate::tensor::strided_copy::layout(grad);
    let fits = shape.len() == input_shape.len()
        && dim < shape.len()
        && (0..shape.len()).all(|d| {
            if d == dim { start as i64 + shape[d] <= input_shape[d] } else { shape[d] == input_shape[d] }
        });
    if !fits {
        crate::nsl_log!(ERROR, "nsl", "nsl: slice backward: a gradient of shape {shape:?} does not fit dimension \
             {dim} of an input of shape {input_shape:?} from position {start}");
        std::process::abort();
    }
    // Create zero output with original input_shape, matching grad dtype
    let out_ptr = create_tensor_with_shape_dtype(input_shape, 0.0, grad.dtype);
    let out = NslTensor::from_ptr(out_ptr);
    let out_strides = crate::tensor::strided_copy::row_major_strides(input_shape);
    let size = grad.element_size();
    // SAFETY: the box `shape` at `start` along `dim` lies inside the output, the
    // gradient's strides address its own elements, and the output is new.
    unsafe {
        crate::tensor::strided_copy::copy_strided(
            grad.data as *const u8,
            strides,
            (out.data as *mut u8).add(start * out_strides[dim] as usize * size),
            &out_strides,
            shape,
            size,
        );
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

    let grad_dtype = grad.dtype;
    assert!(grad_dtype <= 1, "cat backward: gradient dtype {grad_dtype} is not f32 or f64");
    let elem = grad.element_size();
    let (grad_shape, grad_strides) = layout(grad);

    let mut results = Vec::with_capacity(split_sizes.len());
    let mut offset: i64 = 0;

    for &split_size in split_sizes {
        let mut piece_shape = grad_shape.to_vec();
        piece_shape[dim] = split_size;

        let piece_ptr = create_tensor_with_shape_dtype(&piece_shape, 0.0, grad_dtype);
        let piece = NslTensor::from_ptr(piece_ptr);
        assert!(offset + split_size <= grad_shape[dim], "cat backward: pieces are longer than the gradient");
        if piece.len > 0 {
            // SAFETY: the piece is the gradient's box from `offset` on along
            // `dim`, inside it by the assert, and a new row-major buffer.
            unsafe {
                copy_strided(
                    (grad.data as *const u8).add((offset * grad_strides[dim]) as usize * elem),
                    grad_strides,
                    piece.data as *mut u8,
                    &row_major_strides(&piece_shape),
                    &piece_shape,
                    elem,
                );
            }
        }

        results.push(piece_ptr);
        offset += split_size;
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
    let grad = NslTensor::from_ptr_ref(grad_ptr);
    let input = NslTensor::from_ptr_ref(input_ptr);
    let mean_t = NslTensor::from_ptr_ref(mean_ptr);   // always f64
    let inv_std_t = NslTensor::from_ptr_ref(inv_std_ptr); // always f64
    let weight = NslTensor::from_ptr_ref(weight_ptr);
    let out_device = grad.device;

    let total = input.len as usize;
    let ndim = input.ndim as usize;
    let n = unsafe { *input.shape.add(ndim - 1) } as usize;
    let num_rows = total.checked_div(n).unwrap_or(0);
    assert_eq!(grad.len, input.len, "backward: the gradient and the saved input differ in size");
    assert!(weight.len as usize >= n && mean_t.len as usize >= num_rows && inv_std_t.len as usize >= num_rows);

    // grad_input: same shape as input (matches input dtype)
    let dx_ptr = create_tensor_with_shape_dtype_device(
        &(0..ndim).map(|i| unsafe { *input.shape.add(i) }).collect::<Vec<_>>(),
        0.0, input.dtype, out_device,
    );
    let dx = NslTensor::from_ptr_ref(dx_ptr);

    // grad_weight and grad_bias: shape [N], match weight dtype
    let dw_ptr = create_tensor_with_shape_dtype_device(&[n as i64], 0.0, weight.dtype, out_device);
    let dw = NslTensor::from_ptr_ref(dw_ptr);
    let db_ptr = create_tensor_with_shape_dtype_device(&[n as i64], 0.0, weight.dtype, out_device);
    let db = NslTensor::from_ptr_ref(db_ptr);

    // With no elements there is nothing to add to the zeros, and the pointer
    // of an empty DLPack import may be null, which no slice can be made of.
    if total == 0 {
        return (dx_ptr, dw_ptr, db_ptr);
    }

    /// Binds `$p` to the elements of `$t`, an f32 or f64 tensor.
    macro_rules! elements {
        ($t:expr, |$p:ident| $body:expr) => {
            if $t.dtype == 1 {
                let $p = $t.data_f32();
                $body
            } else {
                let $p = $t.data_f64();
                $body
            }
        };
    }
    elements!(grad, |g| elements!(input, |x| elements!(weight, |w| {
        // SAFETY: the operands are row-major and hold the elements named (the
        // asserts above), dx, dw and db are new, with the dtypes of `x` and
        // `w`, and a tensor with elements has no null pointer.
        unsafe {
            use std::slice::{from_raw_parts as part, from_raw_parts_mut as part_mut};
            vmath::vectorised(LayerNormBackward {
                grad: part(g as *const _, total),
                input: part(x as *const _, total),
                weight: part(w as *const _, n),
                mean: part(mean_t.data_f64(), num_rows),
                inv_std: part(inv_std_t.data_f64(), num_rows),
                dx: part_mut(dx.data.cast(), total),
                dw: part_mut(dw.data.cast(), n),
                db: part_mut(db.data.cast(), n),
            });
        }
    })));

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

/// Which gradients of a conv2d are wanted: input, weight, bias.
type ConvWanted = [bool; 3];

/// Conv2d backward: the gradients of the input, the weight and the bias, each
/// only if wanted.
#[allow(clippy::too_many_arguments)]
fn conv2d_backward(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    wanted: ConvWanted,
) -> [Option<i64>; 3] {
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
        let on_cpu = conv2d_backward(grad_cpu, input_cpu, weight_cpu, stride_h, stride_w, pad_h, pad_w, wanted);
        let on_gpu = on_cpu.map(|g| {
            g.map(|g| {
                let up = nsl_tensor_to_device(g, device as i64);
                tensor_free(g);
                up
            })
        });
        tensor_free(grad_cpu);
        tensor_free(input_cpu);
        tensor_free(weight_cpu);
        return on_gpu;
    }
    // The kernel indexes dy, the input and the weight as row-major NCHW / OIHW
    // buffers: make them so. Both AD modes run this (the source-AD
    // `nsl_conv2d_*_backward` FFIs wrap it).
    crate::tensor::with_row_major([grad_ptr, input_ptr, weight_ptr], |[g, x, w]| {
        conv2d_backward_host(g, x, w, stride_h, stride_w, pad_h, pad_w, wanted)
    })
}

/// `conv2d_backward` on the host; every operand row-major (`with_row_major`).
#[allow(clippy::too_many_arguments)]
fn conv2d_backward_host(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    wanted: ConvWanted,
) -> [Option<i64>; 3] {
    let input = NslTensor::from_ptr(input_ptr);
    let weight = NslTensor::from_ptr(weight_ptr);
    let dtype = input.dtype;
    if weight.dtype != dtype {
        crate::fatal::mixed_dtypes("conv2d backward", dtype, weight.dtype);
    }
    if dtype != crate::tensor::DTYPE_F32 && dtype != crate::tensor::DTYPE_F64 {
        crate::fatal::unsupported_dtype("conv2d backward", dtype);
    }
    // The gradient comes in the output's dtype, which is the input's unless a
    // later op gave it another.
    let converted = (NslTensor::from_ptr(grad_ptr).dtype != dtype).then(|| {
        let _untaped = super::TapePause::new();
        crate::tensor::precision_cast::convert_untaped(grad_ptr, dtype)
    });
    let grad = NslTensor::from_ptr(converted.unwrap_or(grad_ptr));

    let shape = |t: &NslTensor| -> [usize; 4] { std::array::from_fn(|d| unsafe { *t.shape.add(d) } as usize) };
    let [n, ci, h, w] = shape(input);
    let [co, _, kh, kw] = shape(weight);
    let ho = crate::conv::output_size(h, kh, stride_h, pad_h);
    let wo = crate::conv::output_size(w, kw, stride_w, pad_w);
    let (Some(ho), Some(wo)) = (ho.filter(|&ho| grad.len as usize == n * co * ho * wo.unwrap_or(0)), wo) else {
        crate::nsl_log!(ERROR, "nsl", "nsl: conv2d backward received a gradient with {} elements, which is not \
             the size of the conv output", grad.len);
        std::process::abort();
    };
    let g = crate::conv::Conv {
        n, ci, h, w, co, kh, kw, sh: stride_h, sw: stride_w, ph: pad_h, pw: pad_w, ho, wo,
    };

    // grad_input [N, C_in, H, W], grad_weight [C_out, C_in, kH, kW] and
    // grad_bias [C_out], which matches the weight's dtype.
    let zeros = |want: bool, shape: &[usize]| {
        want.then(|| {
            let shape: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
            create_tensor_with_shape_dtype(&shape, 0.0, dtype)
        })
    };
    let out = [
        zeros(wanted[0], &[n, ci, h, w]),
        zeros(wanted[1], &[co, ci, kh, kw]),
        zeros(wanted[2], &[co]),
    ];
    let [dx, dw, db] = out.map(|t| t.map_or(std::ptr::null_mut(), |t| NslTensor::from_ptr(t).data));
    // SAFETY: row-major host tensors of the geometry's shapes and one dtype,
    // and each gradient given is new and zeroed.
    unsafe {
        if dtype == crate::tensor::DTYPE_F32 {
            crate::conv::conv2d_backward::<f32>(
                &g, grad.data.cast(), input.data.cast(), weight.data.cast(), dx.cast(), dw.cast(), db.cast(),
            );
        } else {
            crate::conv::conv2d_backward::<f64>(
                &g, grad.data.cast(), input.data.cast(), weight.data.cast(), dx.cast(), dw.cast(), db.cast(),
            );
        }
    }
    if let Some(converted) = converted {
        tensor_free(converted);
    }
    out
}

// ---------------------------------------------------------------------------
// Source-AD conv2d backward FFIs
// ---------------------------------------------------------------------------
// These wrap the tape-AD `conv2d_backward` so the source-AD (Wengert) compiler
// can lower Conv2d gradients to the SAME kernel — the result is byte-identical
// to the tape path, which is what makes enabling Conv2d extraction in source AD
// a safe no-regression change.
//
// Each FFI returns exactly one of (grad_input, grad_weight, grad_bias), and asks
// the kernel for that one only, so each is a single-output op matching the
// Wengert list's one-output-per-node model. Args mirror `conv2d_backward`:
// (grad_output, input, weight, stride_h, stride_w, pad_h, pad_w).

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

/// Run `conv2d_backward` for one of its gradients (0 input, 1 weight, 2 bias),
/// with the output gradient materialized to the conv output shape.
#[allow(clippy::too_many_arguments)]
fn conv2d_backward_source_ad(
    grad_ptr: i64,
    input_ptr: i64,
    weight_ptr: i64,
    stride_h: i64,
    stride_w: i64,
    pad_h: i64,
    pad_w: i64,
    which: usize,
) -> i64 {
    let (sh, sw, ph, pw) = (
        stride_h as usize,
        stride_w as usize,
        pad_h as usize,
        pad_w as usize,
    );
    let grad = materialize_conv_output_grad(grad_ptr, input_ptr, weight_ptr, sh, sw, ph, pw);
    let wanted: ConvWanted = std::array::from_fn(|i| i == which);
    let one = |out: [Option<i64>; 3]| out[which].expect("the gradient asked for");
    let result = if halfprec::all_half([grad, input_ptr, weight_ptr]).is_some() {
        // f16 and bf16 compute in f32; the gradient is rounded once.
        let ([g, x, w], wide) = halfprec::Widened::new([grad, input_ptr, weight_ptr]);
        wide.narrow(one(conv2d_backward(g, x, w, sh, sw, ph, pw, wanted)))
    } else {
        one(conv2d_backward(grad, input_ptr, weight_ptr, sh, sw, ph, pw, wanted))
    };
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
    conv2d_backward_source_ad(grad_ptr, input_ptr, weight_ptr, stride_h, stride_w, pad_h, pad_w, 0)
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
    conv2d_backward_source_ad(grad_ptr, input_ptr, weight_ptr, stride_h, stride_w, pad_h, pad_w, 1)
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
    conv2d_backward_source_ad(grad_ptr, input_ptr, weight_ptr, stride_h, stride_w, pad_h, pad_w, 2)
}

/// MaxPool2d backward: scatter gradient to argmax positions
fn maxpool2d_backward(grad_ptr: i64, input_shape: &[i64], argmax: &[usize], by_plane: bool) -> i64 {
    // Read only by the cuda device-dispatch below.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let grad = NslTensor::from_ptr(grad_ptr);

    // Device memory: transfer to CPU, compute, transfer back
    #[cfg(feature = "cuda")]
    if grad.device > 0 {
        let grad_cpu = nsl_tensor_to_device(grad_ptr, 0);
        let result_cpu = maxpool2d_backward(grad_cpu, input_shape, argmax, by_plane);
        let result_gpu = nsl_tensor_to_device(result_cpu, grad.device as i64);
        tensor_free(grad_cpu);
        tensor_free(result_cpu);
        return result_gpu;
    }
    // `argmax` is indexed by the output's LOGICAL (row-major) position; the
    // host loop reads gradient element i linearly against it.
    crate::tensor::with_row_major([grad_ptr], |[g]| maxpool2d_backward_host(g, input_shape, argmax, by_plane))
}

/// `maxpool2d_backward`'s host loop; the gradient row-major
/// (`with_row_major`).
fn maxpool2d_backward_host(grad_ptr: i64, input_shape: &[i64], argmax: &[usize], by_plane: bool) -> i64 {
    let grad = NslTensor::from_ptr(grad_ptr);
    let grad_dtype = grad.dtype;
    let out_ptr = create_tensor_with_shape_dtype(input_shape, 0.0, grad_dtype);
    let out = NslTensor::from_ptr(out_ptr);

    let grad_len = (grad.len as usize).min(argmax.len());
    // With `by_plane` (see the tape record) planes can be shared among threads,
    // and each element still gets its gradients in the order of the output.
    // Without it the whole input is one plane.
    let (planes, area) = match input_shape {
        [n, c, h, w] if by_plane => ((n * c) as usize, (h * w) as usize),
        _ => (1, out.len as usize),
    };
    let per_plane = argmax.len().checked_div(planes).unwrap_or(0);
    macro_rules! scatter {
        ($g:expr, $out:expr) => {{
            let (g, out) = (Shared($g), Shared($out));
            par::split(planes, per_plane.saturating_mul(2), |range| {
                for p in range {
                    // SAFETY: the plane's elements of the gradient of the
                    // input, which no other thread has.
                    let slots = unsafe { std::slice::from_raw_parts_mut(out.at(p * area), area) };
                    for i in p * per_plane..((p + 1) * per_plane).min(grad_len) {
                        // A window that lies wholly in the padding came from
                        // no input element (`usize::MAX`): its gradient goes
                        // nowhere.
                        if argmax[i] != usize::MAX {
                            let slot = &mut slots[argmax[i] - p * area];
                            // SAFETY: `i` is below the gradient's length.
                            *slot = unsafe { *g.at(i) }.plus(*slot);
                        }
                    }
                }
            });
        }};
    }
    // An empty gradient leaves the zeros, whatever its data pointer is.
    if grad_len > 0 && per_plane > 0 {
        if grad_dtype == 1 {
            scatter!(grad.data_f32(), out.data_f32());
        } else {
            scatter!(grad.data_f64(), out.data_f64());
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
    let whole = region.iter().zip(&shape).all(|(&(start, end), &len)| start == 0 && end == len);
    if keep == 0.0 && whole {
        // Every element overwritten, as by `copy_data`: cleared in one go.
        unsafe { std::ptr::write_bytes(t.data as *mut u8, 0, t.len as usize * t.element_size()) };
    } else {
        for off in region_offsets(&shape, region) {
            let v = t.read_scalar_as_f64(off);
            t.write_scalar_from_f64(off, if keep == 0.0 { 0.0 } else { v * keep });
        }
    }
    if device > 0 {
        let up = nsl_tensor_to_device(grad_a, device as i64);
        tensor_free(grad_a);
        up
    } else {
        grad_a
    }
}

/// `accumulate_grad` for a rule that leaves out the sides no gradient is
/// wanted for.
fn accumulate_side(grads: &mut HashMap<i64, i64>, key: i64, grad: Option<i64>) {
    if let Some(grad) = grad {
        accumulate_grad(grads, key, grad);
    }
}

/// `accumulate_grad` for a kernel that computes all of an op's gradients at
/// once: one nothing asks for is freed.
fn accumulate_wanted(grads: &mut HashMap<i64, i64>, plan: &Plan, key: i64, grad: i64) {
    if plan.wants(key) {
        accumulate_grad(grads, key, grad);
    } else {
        tensor_free(grad);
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

/// Zeros in host memory for the gradient of `tensor`: f64 for an f64 tensor,
/// whose optimizer state and other gradient parts are f64, else f32.
fn host_zeros_for(tensor: i64) -> i64 {
    let t = crate::tensor::NslTensor::from_ptr_ref(tensor);
    let shape_list = tensor_shape(tensor);
    let zeros = if t.dtype == 0 {
        crate::tensor::creation::nsl_tensor_zeros_dtype(shape_list, 0)
    } else {
        tensor_zeros(shape_list)
    };
    crate::list::nsl_list_free(shape_list);
    zeros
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
///
/// Only the gradients on a path to one of `param_ptrs` are computed ([`Plan`]),
/// and an intermediate gradient is freed as soon as the ops that read it have
/// run. The parameter gradients are the same, bit for bit, as when every one
/// is computed and kept.
pub(crate) fn run_backward_core_strict(
    mut ops: Vec<TapeOp>,
    loss_ptr: i64,
    param_ptrs: &[i64],
    strict: bool,
) -> i64 {
    // grad_map: tensor_ptr -> gradient tensor ptr
    let mut grad_map: HashMap<i64, i64> = HashMap::new();

    // Seed: gradient of loss w.r.t. itself = ones_like(loss)
    let seed = widen_grad(ones_like(loss_ptr));
    grad_map.insert(tensor_key(loss_ptr), seed);

    // In-place writes: each version id to the one it replaced.
    let written_from: HashMap<i64, i64> = ops
        .iter()
        .filter_map(|op| match op {
            TapeOp::IndexWrite { a, out, .. } => Some((*out, *a)),
            _ => None,
        })
        .collect();

    // The key each parameter's gradient is read from. A parameter written in
    // place during the forward carries the id of its last version; its
    // gradient is the one of the value it entered the block with, the first
    // version.
    let param_keys: Vec<i64> = param_ptrs
        .iter()
        .map(|&p| entry_version(&written_from, tensor_key(p)))
        .collect();
    let mut plan = Plan::new(&ops, param_keys.iter().copied().collect());

    // Walk tape in reverse, applying chain rule.
    // We iterate in reverse by index so we can mutate ops to zero out saved
    // tensor pointers after consuming them (eager free for peak memory reduction).
    ops.reverse();
    for op in ops.iter_mut() {
        // Nothing this op's rule could produce leads to a parameter. What it
        // saved is released with the rest below.
        if !plan.runs(op) {
            continue;
        }
        let key = out_key(op);
        super::widen_saved_refs(op);
        match op {
            TapeOp::Add { a, b, out, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    let ga = plan.wants(*a).then(|| reduce_grad_for_broadcast(g, a_shape));
                    let gb = plan.wants(*b).then(|| reduce_grad_for_broadcast(g, b_shape));
                    accumulate_side(&mut grad_map, *a, ga);
                    accumulate_side(&mut grad_map, *b, gb);
                }
            }
            TapeOp::Sub { a, b, out, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    let ga = plan.wants(*a).then(|| reduce_grad_for_broadcast(g, a_shape));
                    let gb = plan.wants(*b).then(|| {
                        let g_in = read_operand(g);
                        let gb_full = tensor_neg(g_in);
                        tensor_free(g_in);
                        let gb = reduce_grad_for_broadcast(gb_full, b_shape);
                        if gb != gb_full { tensor_free(gb_full); }
                        gb
                    });
                    accumulate_side(&mut grad_map, *a, ga);
                    accumulate_side(&mut grad_map, *b, gb);
                }
            }
            TapeOp::Mul { a, b, out, saved_a, saved_b, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    // d/da(a*b) = g * b, d/db(a*b) = g * a
                    let times = |other: i64, shape: &[i64]| {
                        let g_in = read_operand(g);
                        let full = tensor_mul(g_in, other, 0);
                        tensor_free(g_in);
                        let grad = reduce_grad_for_broadcast(full, shape);
                        if grad != full { tensor_free(full); }
                        grad
                    };
                    let grad_a = plan.wants(*a).then(|| times(*saved_b, a_shape));
                    let grad_b = plan.wants(*b).then(|| times(*saved_a, b_shape));
                    // Eagerly free saved tensors
                    tensor_free(*saved_a);
                    tensor_free(*saved_b);
                    *saved_a = 0;
                    *saved_b = 0;
                    accumulate_side(&mut grad_map, *a, grad_a);
                    accumulate_side(&mut grad_map, *b, grad_b);
                }
            }
            TapeOp::Div { a, b, out, saved_a, saved_b, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    // d/da(a/b) = g / b
                    let grad_a = plan.wants(*a).then(|| {
                        let g_in = read_operand(g);
                        let full = tensor_div(g_in, *saved_b, 0);
                        tensor_free(g_in);
                        let grad = reduce_grad_for_broadcast(full, a_shape);
                        if grad != full { tensor_free(full); }
                        grad
                    });

                    // d/db(a/b) = -g * a / b^2
                    let grad_b = plan.wants(*b).then(|| {
                        let g_in = read_operand(g);
                        let neg_g = tensor_neg(g_in);
                        tensor_free(g_in);
                        let neg_ga = tensor_mul(neg_g, *saved_a, 0);
                        // On a device one operand of b * b is a copy: aliased
                        // operands there have raced before. The host kernel
                        // only reads them.
                        let b_in = read_operand(*saved_b);
                        let b_sq = tensor_mul(b_in, *saved_b, 0);
                        let full = tensor_div(neg_ga, b_sq, 0);
                        tensor_free(b_in);
                        tensor_free(neg_g);
                        tensor_free(neg_ga);
                        tensor_free(b_sq);
                        let grad = reduce_grad_for_broadcast(full, b_shape);
                        if grad != full { tensor_free(full); }
                        grad
                    });
                    // Eagerly free saved tensors after last use
                    tensor_free(*saved_a);
                    tensor_free(*saved_b);
                    *saved_a = 0;
                    *saved_b = 0;
                    accumulate_side(&mut grad_map, *a, grad_a);
                    accumulate_side(&mut grad_map, *b, grad_b);
                }
            }
            TapeOp::MatMul { a, b, out, saved_a, saved_b } => {
                if let Some(&g) = grad_map.get(out) {
                    // d/dA(A@B) = G @ B^T, d/dB(A@B) = A^T @ G
                    // Use -2,-1 to transpose the last two dims (correct for batched matmul)
                    let a_orig_shape = shape_vec_of(*saved_a);
                    let b_orig_shape = shape_vec_of(*saved_b);
                    // A side nothing asks for (the input batch of a first
                    // layer) is not multiplied at all.
                    let grad_a = plan.wants(*a).then(|| {
                        let b_t = tensor_transpose(*saved_b, -2, -1);
                        let g_in = read_operand(g);
                        let grad = reduce_matmul_grad(tensor_matmul(g_in, b_t, 0), &a_orig_shape);
                        tensor_free(g_in);
                        tensor_free(b_t);
                        grad
                    });
                    let grad_b = plan.wants(*b).then(|| {
                        let a_t = tensor_transpose(*saved_a, -2, -1);
                        let g_in = read_operand(g);
                        // A batch of inputs against one weight is summed as it
                        // is multiplied, without the `[B, d, o]` of every
                        // product.
                        let grad = summed_weight_grad(a_t, g_in, &b_orig_shape).unwrap_or_else(|| {
                            reduce_matmul_grad(tensor_matmul(a_t, g_in, 0), &b_orig_shape)
                        });
                        tensor_free(g_in);
                        tensor_free(a_t);
                        grad
                    });
                    // Eagerly free saved tensors
                    tensor_free(*saved_a);
                    tensor_free(*saved_b);
                    *saved_a = 0;
                    *saved_b = 0;
                    accumulate_side(&mut grad_map, *a, grad_a);
                    accumulate_side(&mut grad_map, *b, grad_b);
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
                    let g_in = read_operand(g);
                    let neg = tensor_neg(g_in);
                    tensor_free(g_in);
                    accumulate_grad(&mut grad_map, *a, neg);
                }
            }
            TapeOp::MulScalar { a, scalar, out } => {
                if let Some(&g) = grad_map.get(out) {
                    let g_in = read_operand(g);
                    let scaled = tensor_mul_scalar(g_in, *scalar, 0);
                    tensor_free(g_in);
                    accumulate_grad(&mut grad_map, *a, scaled);
                }
            }
            TapeOp::DivScalar { a, scalar, out } => {
                if let Some(&g) = grad_map.get(out) {
                    let g_in = read_operand(g);
                    let scaled = tensor_div_scalar(g_in, *scalar, 0);
                    tensor_free(g_in);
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
                    // Backward of transpose(dim0, dim1) is transpose(dim0, dim1) again,
                    // a view that keeps its source alive.
                    let g_in = hand_on(&mut grad_map, &plan, *out, g);
                    let grad_a = tensor_transpose(g_in, *dim0, *dim1);
                    tensor_free(g_in);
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
                    let g_in = read_operand(g);
                    let grad_a = tensor_mul(g_in, *saved_out, 0);
                    tensor_free(g_in);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Log { a, out, saved_a } => {
                // d/da(log(a)) = 1/a
                if let Some(&g) = grad_map.get(out) {
                    let g_in = read_operand(g);
                    let grad_a = tensor_div(g_in, *saved_a, 0);
                    tensor_free(g_in);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Sqrt { a, out, saved_out } => {
                // d/da(sqrt(a)) = 1 / (2 * sqrt(a)) = 1 / (2 * saved_out)
                if let Some(&g) = grad_map.get(out) {
                    let g_in = read_operand(g);
                    let two_sqrt = tensor_mul_scalar(*saved_out, 2.0, 0);
                    let grad_a = tensor_div(g_in, two_sqrt, 0);
                    tensor_free(g_in);
                    tensor_free(two_sqrt);
                    accumulate_grad(&mut grad_map, *a, grad_a);
                }
            }
            TapeOp::Abs { a, out, saved_a } => {
                // d/da(abs(a)) = sign(a)
                if let Some(&g) = grad_map.get(out) {
                    let g_in = read_operand(g);
                    let sign = crate::tensor::activation::abs_slope(*saved_a);
                    let grad_a = tensor_mul(g_in, sign, 0);
                    tensor_free(g_in);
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
                // d/da(relu(a)) = (a <= 0) ? 0 : 1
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

                    let grad_w = host_zeros_for(*saved_weight);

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
                        accumulate_wanted(&mut grad_map, &plan, inputs[i], grad_piece);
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
                    accumulate_wanted(&mut grad_map, &plan, *input, grad_input.0);
                    accumulate_wanted(&mut grad_map, &plan, *weight, grad_input.1);
                    accumulate_wanted(&mut grad_map, &plan, *bias, grad_input.2);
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
                    accumulate_wanted(&mut grad_map, &plan, *input, grad_result.0);
                    accumulate_wanted(&mut grad_map, &plan, *weight, grad_result.1);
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
                    // Nothing wants id 0, the bias of a conv without one.
                    let wanted = [*input, *weight, *bias].map(|id| plan.wants(id));
                    let [grad_input, grad_weight, grad_bias] = conv2d_backward(
                        g, *saved_input, *saved_weight, *stride_h, *stride_w, *pad_h, *pad_w, wanted,
                    );
                    // Eagerly free saved tensors
                    tensor_free(*saved_input);
                    tensor_free(*saved_weight);
                    *saved_input = 0;
                    *saved_weight = 0;
                    accumulate_side(&mut grad_map, *input, grad_input);
                    accumulate_side(&mut grad_map, *weight, grad_weight);
                    accumulate_side(&mut grad_map, *bias, grad_bias);
                }
            }
            TapeOp::MaxPool2d { a, out, saved_argmax, input_shape, by_plane } => {
                if let Some(&g) = grad_map.get(out) {
                    let grad_a = maxpool2d_backward(g, input_shape, saved_argmax, *by_plane);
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
                    // Sum along broadcast dims (iterate in reverse to keep dim
                    // indices stable). A sum only reads its input, so the
                    // gradient is not copied first; on the host a dim expanded
                    // to size 0 is summed too, to the zeros of the original
                    // shape.
                    let host = grad_t.device == 0;
                    let mut summed = read_operand(g);
                    for d in (0..grad_shape.len()).rev() {
                        let orig_d = if d >= offset { original_shape[d - offset] } else { 1 };
                        if orig_d == 1 && (grad_shape[d] > 1 || (grad_shape[d] == 0 && host)) {
                            let old = summed;
                            summed = nsl_tensor_sum_dim(summed, d as i64, 1); // keepdim=1
                            tensor_free(old);
                        }
                    }
                    // Reshape to original shape (always a copy of its own)
                    let result = reshape_to_shape(summed, original_shape);
                    tensor_free(summed);

                    accumulate_grad(&mut grad_map, *input, result);
                }
            }
            TapeOp::Stack { inputs, out, dim } => {
                // Stack backward: select gradient slice for each input
                if let Some(&g) = grad_map.get(out) {
                    for (i, input_id) in inputs.iter().enumerate() {
                        if plan.wants(*input_id) {
                            let grad_piece = nsl_tensor_select(g, *dim, i as i64);
                            accumulate_grad(&mut grad_map, *input_id, grad_piece);
                        }
                    }
                }
            }
            TapeOp::FlashAttention {
                q, k, v, out, logsumexp, scale,
                batch, heads, seq_len, head_dim, causal,
                saved_q, saved_k, saved_v, ..
            } => {
                if let Some(&g) = grad_map.get(&key) {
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

                    accumulate_wanted(&mut grad_map, &plan, *q, dq_ptr);
                    accumulate_wanted(&mut grad_map, &plan, *k, dk_ptr);
                    accumulate_wanted(&mut grad_map, &plan, *v, dv_ptr);

                    crate::list::nsl_list_free(result_list);
                }
            }
            TapeOp::BiasAdd { tensor, bias, out } => {
                // grad_tensor = upstream grad (same shape as tensor [M, N])
                // grad_bias = sum(upstream grad, dim=0) -> [N]
                if let Some(&g) = grad_map.get(out) {
                    // The bias's gradient first: `g` is handed on below.
                    let grad_bias = plan.wants(*bias).then(|| bias_backward(g));
                    // grad for tensor is just the upstream gradient
                    let grad_tensor = plan.wants(*tensor).then(|| hand_on(&mut grad_map, &plan, *out, g));
                    accumulate_side(&mut grad_map, *tensor, grad_tensor);
                    accumulate_side(&mut grad_map, *bias, grad_bias);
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
                    let grad_a = plan.wants(*a).then(|| {
                        let b_t = tensor_transpose(*saved_b, -2, -1);
                        let b_q = crate::fp8::nsl_fp8_quantize_e5m2(b_t, *scale_b as f64);
                        tensor_free(b_t);
                        let grad =
                            reduce_matmul_grad(crate::tensor::nsl_tensor_matmul(g_q, b_q, 0), &a_orig_shape);
                        tensor_free(b_q);
                        grad
                    });
                    let grad_b = plan.wants(*b).then(|| {
                        let a_t = tensor_transpose(*saved_a, -2, -1);
                        let a_q = crate::fp8::nsl_fp8_quantize_e5m2(a_t, *scale_a as f64);
                        tensor_free(a_t);
                        let grad =
                            reduce_matmul_grad(crate::tensor::nsl_tensor_matmul(a_q, g_q, 0), &b_orig_shape);
                        tensor_free(a_q);
                        grad
                    });
                    // Eagerly free saved tensors
                    tensor_free(*saved_a);
                    tensor_free(*saved_b);
                    *saved_a = 0;
                    *saved_b = 0;
                    tensor_free(g_q);

                    accumulate_side(&mut grad_map, *a, grad_a);
                    accumulate_side(&mut grad_map, *b, grad_b);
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
            TapeOp::Partials { a, b, out, da, db, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    for (operand, partial, shape) in [(*a, da, a_shape), (*b, db, b_shape)] {
                        if *partial == 0 {
                            continue;
                        }
                        let grad = plan.wants(operand).then(|| {
                            let g_in = read_operand(g);
                            let full = tensor_mul(g_in, *partial, 0);
                            tensor_free(g_in);
                            let grad = reduce_grad_for_broadcast(full, shape);
                            if grad != full {
                                tensor_free(full);
                            }
                            grad
                        });
                        tensor_free(*partial);
                        *partial = 0;
                        accumulate_side(&mut grad_map, operand, grad);
                    }
                }
            }
            TapeOp::Where { a, b, out, saved_cond, a_shape, b_shape } => {
                if let Some(&g) = grad_map.get(out) {
                    let grad_a =
                        plan.wants(*a).then(|| where_backward(g, *saved_cond, true, a_shape));
                    let grad_b =
                        plan.wants(*b).then(|| where_backward(g, *saved_cond, false, b_shape));
                    tensor_free(*saved_cond);
                    *saved_cond = 0;
                    accumulate_side(&mut grad_map, *a, grad_a);
                    accumulate_side(&mut grad_map, *b, grad_b);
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
        // Every op that read this value ran after the one that made it, so
        // earlier in this walk: its gradient has been passed on. (A view of it
        // that was passed on holds its own reference to the data.)
        if plan.spent(key) && let Some(grad) = grad_map.remove(&key) {
            tensor_free(grad);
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
    for (ptr, &key) in param_ptrs.iter().zip(&param_keys) {
        if debug_dump {
            let t = crate::tensor::NslTensor::from_ptr(*ptr);
            let glen = grad_map.get(&key).map(|g| crate::tensor::NslTensor::from_ptr(*g).len);
            crate::nsl_log!(INFO, "tape-dump", "[tape-dump] param ptr={ptr:#x} tape_id={} len={} -> grad len={:?}", t.tape_id, t.len, glen);
        }
        // An f16 or bf16 parameter's gradient has its dtype.
        let half = halfprec::host_half(*ptr);
        if let Some(grad) = grad_map.remove(&key) {
            let grad = dense_grad(grad);
            let grad = match half {
                Some(dtype) => halfprec::narrow(grad, dtype),
                None => grad,
            };
            crate::list::nsl_list_push(result_list, grad);
            if strict {
                crate::train_params::reached(*ptr);
            }
        } else {
            // No gradient computed for this param — return zeros_like
            zeros_fallbacks += 1;
            let zeros = match half {
                Some(dtype) => halfprec::filled(NslTensor::from_ptr_ref(*ptr), dtype, 0.0),
                None => host_zeros_for(*ptr),
            };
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

    // What can still be held: the seed of a loss that no requested tensor
    // leads to.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::kernels::tests::{bits, column_sums_one_at_a_time, layernorm_one_at_a_time, values, Element};
    use crate::autodiff::{nsl_tape_backward, nsl_tape_start, nsl_tape_stop};
    use crate::list::{nsl_list_free, nsl_list_get, nsl_list_new, nsl_list_push};
    use crate::tensor::{nsl_tensor_bias_add, nsl_tensor_contiguous, nsl_tensor_reshape, nsl_tensor_sum};

    /// A new tensor of this shape holding `x` in row-major order.
    fn tensor<T: Element>(shape: &[i64], x: &[T]) -> i64 {
        let dtype = if std::mem::size_of::<T>() == 4 { 1 } else { 0 };
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(shape, dtype);
        let t = NslTensor::from_ptr_ref(ptr);
        assert_eq!(t.len as usize, x.len());
        // SAFETY: a new tensor of `x.len()` elements of `x`'s type.
        unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), t.data.cast(), x.len()) };
        ptr
    }

    /// A strided view of shape `[rows, cols]` whose elements are `x` read
    /// down the columns of the buffer.
    fn strided<T: Element>(rows: usize, cols: usize, x: &[T]) -> i64 {
        let flat = tensor(&[cols as i64, rows as i64], x);
        let view = tensor_transpose(flat, 0, 1);
        tensor_free(flat);
        view
    }

    /// The elements of a tensor in row-major order.
    fn elements<T: Element>(ptr: i64) -> Vec<T> {
        let dense = nsl_tensor_contiguous(ptr);
        let t = NslTensor::from_ptr_ref(dense);
        // SAFETY: a row-major tensor of `len` elements of `T`.
        let out = unsafe { std::slice::from_raw_parts(t.data as *const T, t.len as usize) }.to_vec();
        tensor_free(dense);
        out
    }

    fn list(items: &[i64]) -> i64 {
        let list = nsl_list_new();
        for &item in items {
            nsl_list_push(list, item);
        }
        list
    }

    #[test]
    fn the_upstream_gradient_is_handed_on_only_when_nothing_else_holds_it() {
        let one = [TapeOp::Neg { a: 1, out: 2 }];
        let two = [TapeOp::Neg { a: 1, out: 2 }, TapeOp::Neg { a: 1, out: 2 }];
        let plan = |ops: &[TapeOp], requested: &[i64]| Plan::new(ops, requested.iter().copied().collect());
        let data: Vec<f32> = values(12, 3, 3);
        let check = |g: i64, plan: &Plan, moved: bool, what: &str| {
            let mut grads = HashMap::from([(2, g)]);
            let before = bits(&elements::<f32>(g));
            let out = hand_on(&mut grads, plan, 2, g);
            assert_eq!(out == g, moved, "{what}");
            assert_eq!(grads.contains_key(&2), !moved, "{what}");
            assert_eq!(bits(&elements::<f32>(out)), before, "{what}");
            assert!(NslTensor::from_ptr_ref(out).strides_are_row_major(), "{what}");
            tensor_free(out);
            if !moved {
                tensor_free(g);
            }
        };
        let fresh = || tensor(&[4, 3], &data);
        check(fresh(), &plan(&one, &[1]), true, "the last reader of its own tensor");
        check(fresh(), &plan(&one, &[1, 2]), false, "the caller asked for it");
        check(fresh(), &plan(&two, &[1]), false, "another op has still to read it");

        let held = fresh();
        nsl_tensor_retain(held);
        check(held, &plan(&one, &[1]), false, "someone else holds the tensor");
        tensor_free(held);

        check(strided(4, 3, &data), &plan(&one, &[1]), false, "a strided view");

        for owner_kept in [false, true] {
            let owner = fresh();
            let view = nsl_tensor_reshape(owner, list(&[3, 4]));
            if !owner_kept {
                tensor_free(owner);
            }
            check(view, &plan(&one, &[1]), !owner_kept, "a row-major view");
            if owner_kept {
                assert_eq!(bits(&elements::<f32>(owner)), bits(&data));
                tensor_free(owner);
            }
        }
    }

    fn check_bias_backward<T: Element>() {
        let mut seed = 11;
        for cols in [1, 3, 8, 17, 33] {
            for rows in [1, 2, 5] {
                for special in [0, 2 * cols as u64, 2] {
                    seed += 1;
                    let data: Vec<T> = values(rows * cols, seed, special);
                    let (r, c) = (rows as i64, cols as i64);
                    for g in [tensor(&[r, c], &data), tensor(&[1, r, c], &data), strided(rows, cols, &data)] {
                        let want = column_sums_one_at_a_time(&elements::<T>(g), cols);
                        let got = bias_backward(g);
                        assert_eq!(
                            bits(&elements::<T>(got)),
                            bits(&want),
                            "{rows} rows of {cols}, specials every {special}"
                        );
                        tensor_free(got);
                        tensor_free(g);
                    }
                }
            }
        }
    }

    #[test]
    fn bias_add_backward_has_the_bits_of_the_plain_sum() {
        check_bias_backward::<f32>();
        check_bias_backward::<f64>();
    }

    fn check_layernorm_backward<T: Element>() {
        let mut seed = 500;
        for n in [1, 7, 16, 33] {
            for rows in [2, 5] {
                for special in [0, 3 * n as u64, 2] {
                    seed += 10;
                    let (g, x) = (values::<T>(rows * n, seed, special), values::<T>(rows * n, seed + 1, special));
                    let w: Vec<T> = values(n, seed + 2, special);
                    let mean: Vec<f64> = values(rows, seed + 3, 0);
                    let inv_std: Vec<f64> = values(rows, seed + 4, 0);
                    let grad = strided(rows, n, &g);
                    let input = strided(rows, n, &x);
                    let weight = tensor(&[n as i64], &w);
                    let mean_t = tensor(&[rows as i64], &mean);
                    let inv_std_t = tensor(&[rows as i64], &inv_std);
                    let want = layernorm_one_at_a_time(
                        &elements::<T>(grad),
                        &elements::<T>(input),
                        &w,
                        &mean,
                        &inv_std,
                    );
                    let (dx, dw, db) = layernorm_backward(grad, input, mean_t, inv_std_t, weight);
                    let got = [dx, dw, db].map(|t| bits(&elements::<T>(t)));
                    assert_eq!(
                        got,
                        [bits(&want.0), bits(&want.1), bits(&want.2)],
                        "{rows} rows of {n}, specials every {special}"
                    );
                    for t in [grad, input, weight, mean_t, inv_std_t, dx, dw, db] {
                        tensor_free(t);
                    }
                }
            }
        }
    }

    /// Planes are shared among threads; every element gets its gradients in the
    /// order of the output, and of two NaNs keeps the later.
    #[test]
    fn maxpool2d_backward_has_the_bits_of_the_plain_loop() {
        for (planes, side, out_side) in [(1, 3, 2), (6, 5, 4), (512, 20, 16)] {
            let (area, per) = (side * side, out_side * out_side);
            let argmax: Vec<usize> = (0..planes * per)
                .map(|i| if i % 11 == 5 { usize::MAX } else { (i / per) * area + (i * 7) % (area / 2 + 1) })
                .collect();
            let shape = [planes as i64, 1, side as i64, side as i64];
            for dtype in [0, 1] {
                let g = crate::cpu::create_tensor_with_shape_rs_dtype(&[planes as i64, 1, out_side as i64, out_side as i64], dtype);
                let t = NslTensor::from_ptr_ref(g);
                let values: Vec<f64> = (0..planes * per)
                    .map(|i| match i % 13 {
                        4 => f64::from_bits(0x7ff8_2000_0000_0000),
                        9 => f64::from_bits(0xfff8_4000_0000_0000),
                        _ => f64::from((i as f32).sin()),
                    })
                    .collect();
                for (i, &v) in values.iter().enumerate() {
                    t.write_scalar_from_f64(i, v);
                }
                let mut want = vec![0.0_f64; planes * area];
                for (&at, &v) in argmax.iter().zip(&values) {
                    if at != usize::MAX {
                        let sum = want[at];
                        want[at] = if v.is_nan() {
                            v
                        } else if dtype == 1 {
                            f64::from(sum as f32 + v as f32)
                        } else {
                            sum + v
                        };
                    }
                }
                let out = maxpool2d_backward_host(g, &shape, &argmax, true);
                let t = NslTensor::from_ptr_ref(out);
                let got: Vec<u64> = (0..t.len as usize).map(|i| t.read_scalar_as_f64(i).to_bits()).collect();
                assert!(got.iter().copied().eq(want.iter().map(|v| v.to_bits())), "{planes} planes, dtype {dtype}");
                tensor_free(out);
                tensor_free(g);
            }
        }
    }

    #[test]
    fn layernorm_backward_of_strided_operands_has_the_bits_of_the_plain_loop() {
        check_layernorm_backward::<f32>();
        check_layernorm_backward::<f64>();
    }

    /// A DLPack import of an empty array has a null data pointer, which no
    /// slice may be made of.
    #[test]
    fn layernorm_backward_of_an_empty_imported_input_reads_nothing() {
        use crate::dlpack::{DLDataType, DLDevice, DLManagedTensor, DLTensor, KDL_CPU};
        let mut shape = [0_i64, 4];
        let mut managed = DLManagedTensor {
            dl_tensor: DLTensor {
                data: std::ptr::null_mut(),
                device: DLDevice { device_type: KDL_CPU, device_id: 0 },
                ndim: 2,
                dtype: DLDataType { code: 2, bits: 32, lanes: 1 },
                shape: shape.as_mut_ptr(),
                strides: std::ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: std::ptr::null_mut(),
            deleter: None,
        };
        let input = crate::dlpack::nsl_dlpack_import(std::ptr::from_mut(&mut managed) as i64);
        assert!(NslTensor::from_ptr_ref(input).data.is_null());
        let grad = tensor::<f32>(&[0, 4], &[]);
        let weight = tensor(&[4], &[1.0_f32; 4]);
        let mean = tensor::<f64>(&[0], &[]);
        let inv_std = tensor::<f64>(&[0], &[]);
        let (dx, dw, db) = layernorm_backward(grad, input, mean, inv_std, weight);
        assert!(elements::<f32>(dx).is_empty());
        assert_eq!(elements::<f32>(dw), [0.0; 4]);
        assert_eq!(elements::<f32>(db), [0.0; 4]);
        for t in [input, grad, weight, mean, inv_std, dx, dw, db] {
            tensor_free(t);
        }
    }

    /// `bias_add` and `transpose` pass the gradient of their output on. Here it
    /// is handed over, copied because it is a strided view, summed from two
    /// readers, and asked for itself.
    fn check_passed_on<T: Element>() {
        let (rows, cols) = (5, 9);
        let shape = [rows as i64, cols as i64];
        for special in [0, 7] {
            let x = tensor(&shape, &values::<T>(rows * cols, 1, special));
            let b = tensor(&[cols as i64], &values::<T>(cols, 2, special));
            let d = tensor(&shape, &values::<T>(rows * cols, 3, special));
            let e = tensor(&shape, &values::<T>(rows * cols, 4, special));
            let c = tensor(&[cols as i64, rows as i64], &values::<T>(rows * cols, 5, special));
            // Backward of the loss: runs `forward` on `y = x + b`, and returns
            // the gradients of x, b and, if asked for, y.
            let run = |forward: &dyn Fn(i64) -> i64, ask_for_y: bool| -> Vec<Vec<T>> {
                let params = list(&[x, b]);
                nsl_tape_start(params);
                let y = nsl_tensor_bias_add(x, b);
                let loss = forward(y);
                let asked = if ask_for_y { list(&[x, b, y]) } else { list(&[x, b]) };
                let grads = nsl_tape_backward(loss, asked);
                nsl_tape_stop();
                let out = (0..2 + i64::from(ask_for_y))
                    .map(|i| {
                        let grad = nsl_list_get(grads, i);
                        let out = elements::<T>(grad);
                        tensor_free(grad);
                        out
                    })
                    .collect();
                for list in [params, asked, grads] {
                    nsl_list_free(list);
                }
                out
            };
            let times = |a: i64, b: i64| nsl_tensor_sum(tensor_mul(a, b, 0));
            let check = |forward: &dyn Fn(i64) -> i64, want_y: Vec<T>, what: &str| {
                let want_b = bits(&column_sums_one_at_a_time(&want_y, cols));
                for ask_for_y in [false, true] {
                    let got = run(forward, ask_for_y);
                    for (got, want) in [(&got[0], bits(&want_y)), (&got[1], want_b.clone())] {
                        assert_eq!(bits(got), want, "{what}, y asked for: {ask_for_y}");
                    }
                    if ask_for_y {
                        assert_eq!(bits(&got[2]), bits(&want_y), "{what}, y itself");
                    }
                }
            };
            // The upstream gradient as the rules of `mul` and `sum` give it.
            let one = tensor(&shape, &vec![T::narrow(1.0); rows * cols]);
            let seeded = |t: i64| {
                let product = tensor_mul(one, t, 0);
                let out = elements::<T>(product);
                tensor_free(product);
                out
            };
            check(&|y| times(y, d), seeded(d), "one reader");
            let both = {
                let (de, ee) = (tensor(&shape, &seeded(d)), tensor(&shape, &seeded(e)));
                crate::tensor::nsl_tensor_add(ee, de, 0)
            };
            check(
                &|y| crate::tensor::nsl_tensor_add(times(y, d), times(y, e), 0),
                elements::<T>(both),
                "two readers",
            );
            let c_t = {
                let t = tensor_transpose(c, 0, 1);
                let out = elements::<T>(t);
                tensor_free(t);
                tensor(&shape, &out)
            };
            check(&|y| times(tensor_transpose(y, 0, 1), c), seeded(c_t), "a transpose");
        }
    }

    #[test]
    fn gradients_passed_on_keep_their_bits_wherever_they_are_also_held() {
        check_passed_on::<f32>();
        check_passed_on::<f64>();
    }
}
