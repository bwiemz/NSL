//! fp16 and bf16 on the CPU: every tensor op the runtime exposes, forward and
//! under the tape, against the same op on f32.
//!
//! The reference for a case is the case itself, run on f32 tensors that hold
//! exactly the values of the half tensors. What the half run returns must be
//! that result rounded once to the half dtype (PyTorch computes f16 and bf16
//! on the CPU in f32 and rounds what it stores), in the dtype PyTorch gives:
//! the operand's for values, and f32 for indices, which half cannot hold. A
//! gradient has its parameter's dtype.
//!
//! An op that cannot take a half tensor ends the process (an abort or
//! `fatal::die`), so each case runs in a child: this binary again, told which
//! one by `NSL_HALF_CASE`.
//!
//! [`every_tensor_function_is_swept_or_exempt`] reads the list of runtime
//! functions from the ABI table, so a new tensor op cannot be added without a
//! case here or a stated reason for having none.

use std::ffi::{CStr, c_void};

use half::{bf16, f16};
// Links the runtime, whose functions are declared below by their symbols.
use nsl_runtime as _;

unsafe extern "C" {
    fn nsl_manual_seed(seed: i64);
    fn nsl_list_new() -> i64;
    fn nsl_list_push(list: i64, value: i64);
    fn nsl_list_get(list: i64, index: i64) -> i64;
    fn nsl_dict_get_str(dict: i64, key: i64) -> i64;
    fn nsl_tape_start(params: i64);
    fn nsl_tape_stop();
    fn nsl_tape_backward(loss: i64, params: i64) -> i64;

    fn nsl_tensor_zeros(shape: i64) -> i64;
    fn nsl_tensor_scalar(val: f64, dtype: i64) -> i64;
    fn nsl_tensor_to_dtype(t: i64, dtype: i64) -> i64;
    fn nsl_tensor_cast_like(x: i64, like: i64) -> i64;
    fn nsl_tensor_half_to_f32(x: i64) -> i64;
    fn nsl_tensor_free(t: i64);

    fn nsl_tensor_add(a: i64, b: i64, flags: u8) -> i64;
    fn nsl_tensor_sub(a: i64, b: i64, flags: u8) -> i64;
    fn nsl_tensor_mul(a: i64, b: i64, flags: u8) -> i64;
    fn nsl_tensor_div(a: i64, b: i64, flags: u8) -> i64;
    fn nsl_tensor_neg(a: i64, flags: u8) -> i64;
    fn nsl_tensor_add_scalar(a: i64, s: f64, flags: u8) -> i64;
    fn nsl_tensor_sub_scalar(a: i64, s: f64, flags: u8) -> i64;
    fn nsl_tensor_mul_scalar(a: i64, s: f64, flags: u8) -> i64;
    fn nsl_tensor_div_scalar(a: i64, s: f64, flags: u8) -> i64;
    fn nsl_tensor_scalar_rhs(x: i64, s: f64, opcode: i64) -> i64;
    fn nsl_tensor_add_inplace(dst: i64, src: i64);
    fn nsl_tensor_zero_inplace(t: i64);
    fn nsl_tensor_mul_scalar_inplace(t: i64, s: f64);
    fn nsl_tensor_scalar_mul_add_inplace(m: i64, g: i64, s: f64);
    fn nsl_tensor_wgrad_accum(m: i64, x: i64, g: i64, s: f64);
    fn nsl_tensor_copy_data(dst: i64, src: i64);
    fn nsl_tensor_matmul(a: i64, b: i64, flags: u8) -> i64;

    fn nsl_tensor_exp(t: i64) -> i64;
    fn nsl_tensor_log(t: i64) -> i64;
    fn nsl_tensor_sqrt(t: i64) -> i64;
    fn nsl_tensor_abs(t: i64) -> i64;
    fn nsl_tensor_sign(t: i64) -> i64;
    fn nsl_tensor_relu(t: i64) -> i64;
    fn nsl_tensor_gelu(t: i64) -> i64;
    fn nsl_tensor_silu(t: i64) -> i64;
    fn nsl_tensor_sigmoid(t: i64) -> i64;
    fn nsl_tensor_tanh_act(t: i64) -> i64;
    fn nsl_tensor_sin(t: i64) -> i64;
    fn nsl_tensor_cos(t: i64) -> i64;
    fn nsl_tensor_clamp(t: i64, min: f64, max: f64) -> i64;
    fn nsl_tensor_exp_inplace(t: i64) -> i64;
    fn nsl_tensor_log_inplace(t: i64) -> i64;
    fn nsl_tensor_sqrt_inplace(t: i64) -> i64;
    fn nsl_tensor_abs_inplace(t: i64) -> i64;
    fn nsl_tensor_sign_inplace(t: i64) -> i64;
    fn nsl_tensor_neg_inplace(t: i64) -> i64;
    fn nsl_tensor_relu_inplace(t: i64) -> i64;
    fn nsl_tensor_gelu_inplace(t: i64) -> i64;
    fn nsl_tensor_silu_inplace(t: i64) -> i64;
    fn nsl_tensor_sigmoid_inplace(t: i64) -> i64;
    fn nsl_tensor_tanh_inplace(t: i64) -> i64;

    fn nsl_tensor_sum(t: i64) -> i64;
    fn nsl_tensor_mean(t: i64) -> i64;
    fn nsl_tensor_sum_dim(t: i64, dim: i64, keepdim: i64) -> i64;
    fn nsl_tensor_mean_dim(t: i64, dim: i64, keepdim: i64) -> i64;
    fn nsl_tensor_reduce_max(t: i64, dim: i64, keepdim: i64) -> i64;
    fn nsl_tensor_reduce_sum_deterministic(t: i64, dim: i64, keepdim: i64) -> i64;
    fn nsl_tensor_reduce_mean_deterministic(t: i64, dim: i64, keepdim: i64) -> i64;
    fn nsl_tensor_softmax(t: i64, dim: i64) -> i64;
    fn nsl_tensor_logsoftmax(t: i64, dim: i64) -> i64;
    fn nsl_tensor_item(t: i64) -> f64;
    fn nsl_tensor_get(t: i64, indices: i64) -> f64;
    fn nsl_tensor_set(t: i64, indices: i64, value: f64);
    fn nsl_tensor_set_compound(t: i64, indices: i64, value: f64, keep: f64);
    fn nsl_tensor_l2_norm(t: i64) -> f64;
    fn nsl_tensor_sum_sq(t: i64) -> f64;
    fn nsl_tensor_stats(t: i64, out: *mut f64) -> i32;
    fn nsl_tensor_to_str(t: i64) -> i64;
    fn nsl_tensor_clone(t: i64) -> i64;
    fn nsl_tensor_clone_traced(t: i64) -> i64;
    fn nsl_tensor_clone_stored(t: i64) -> i64;
    fn nsl_tensor_lend_stored(t: i64) -> i64;
    fn nsl_tensor_zeros_like(t: i64) -> i64;
    fn nsl_tensor_ones_like(t: i64) -> i64;
    fn nsl_tensor_zeros_like_host_f32(t: i64) -> i64;
    fn nsl_clip_grad_norm(grads: i64, max_norm: f64);

    fn nsl_tensor_compare(a: i64, b: i64, kind: i64) -> i64;
    fn nsl_tensor_compare_exact(a: i64, b: i64, kind: i64) -> i64;
    fn nsl_tensor_compare_number(a: i64, s: f64, kind: i64) -> i64;
    fn nsl_tensor_where(cond: i64, t: i64, f: i64) -> i64;
    fn nsl_tensor_lt_scalar(t: i64, s: f64) -> i64;
    fn nsl_tensor_elementwise_pair(a: i64, b: i64, op: i64) -> i64;
    fn nsl_tensor_elementwise_number(a: i64, s: f64, op: i64, reversed: i64) -> i64;
    fn nsl_tensor_rounding(t: i64, mode: i64) -> i64;
    fn nsl_tensor_extreme(a: i64, dim: i64, has_dim: i64, keepdim: i64, is_min: i64) -> i64;
    fn nsl_tensor_reduce_dims(a: i64, dims: i64, keepdim: i64, kind: i64, deterministic: i64) -> i64;
    fn nsl_tensor_arg_extreme(a: i64, dim: i64, has_dim: i64, keepdim: i64, is_min: i64) -> i64;
    fn nsl_tensor_argmax(t: i64, dim: i64) -> i64;
    fn nsl_tensor_topk(t: i64, k: i64, dim: i64) -> i64;
    fn nsl_tensor_multinomial(t: i64, n: i64) -> i64;
    fn nsl_tensor_cumsum(t: i64, dim: i64) -> i64;
    fn nsl_tensor_full_like(t: i64, value: f64) -> i64;
    fn nsl_tensor_one_hot(indices: i64, classes: i64) -> i64;

    fn nsl_tensor_reshape(t: i64, shape: i64) -> i64;
    fn nsl_tensor_transpose(t: i64, d0: i64, d1: i64) -> i64;
    fn nsl_tensor_matrix_t(t: i64) -> i64;
    fn nsl_tensor_unsqueeze(t: i64, dim: i64) -> i64;
    fn nsl_tensor_squeeze(t: i64, dim: i64) -> i64;
    fn nsl_tensor_expand(t: i64, shape: i64) -> i64;
    fn nsl_tensor_select(t: i64, dim: i64, index: i64) -> i64;
    fn nsl_tensor_slice(t: i64, dim: i64, start: i64, end: i64) -> i64;
    fn nsl_tensor_cat(list: i64, dim: i64) -> i64;
    fn nsl_tensor_stack(list: i64, dim: i64) -> i64;
    fn nsl_tensor_contiguous(t: i64) -> i64;
    fn nsl_tensor_repeat(t: i64, kernel: i64) -> i64;
    fn nsl_tensor_pad_zero(t: i64, dim: i64, before: i64, after: i64) -> i64;
    fn nsl_tensor_gather(t: i64, dim: i64, indices: i64) -> i64;
    fn nsl_tensor_scatter_add(src: i64, indices: i64, dim: i64) -> i64;
    fn nsl_tensor_scatter_add_deterministic(input: i64, indices: i64, src: i64, dim: i64) -> i64;
    fn nsl_tensor_gather_backward(grad: i64, input: i64, indices: i64, dim: i64) -> i64;
    fn nsl_tensor_reduce_to_shape(grad: i64, target: i64) -> i64;
    fn nsl_tensor_shape_stub(t: i64) -> i64;
    fn nsl_tensor_rotate_half(t: i64) -> i64;
    fn nsl_tensor_rotate_half_neg(t: i64) -> i64;
    fn nsl_tensor_rope(x: i64, cos: i64, sin: i64) -> i64;
    fn nsl_tensor_rope_backward(dy: i64, cos: i64, sin: i64) -> i64;
    fn nsl_tensor_rope_inverse(t: i64, dim: i64) -> i64;

    fn nsl_tensor_embedding_lookup(weight: i64, indices: i64) -> i64;
    fn nsl_tensor_layernorm(x: i64, w: i64, b: i64, eps: f64) -> i64;
    fn nsl_tensor_rmsnorm(x: i64, w: i64, eps: f64) -> i64;
    fn nsl_tensor_add_rmsnorm(x: i64, o: i64, gamma: i64, eps: f64, h: i64, n: i64) -> i64;
    fn nsl_tensor_batchnorm(x: i64, gamma: i64, beta: i64, eps: f64, training: i64) -> i64;
    fn nsl_tensor_dropout(t: i64, p: f64, training: i8) -> i64;
    fn nsl_tensor_dropout_fwd_mask(t: i64, p: f64) -> i64;
    fn nsl_tensor_dropout_fwd_key(t: i64, p: f64) -> i64;
    fn nsl_tensor_dropout_apply(t: i64, key: i64, p: f64) -> i64;
    fn nsl_tensor_dropout_bwd(grad: i64, key: i64, p: f64) -> i64;
    fn nsl_tensor_bias_add(t: i64, bias: i64) -> i64;
    fn nsl_tensor_conv2d(x: i64, w: i64, b: i64, sh: i64, sw: i64, ph: i64, pw: i64) -> i64;
    fn nsl_tensor_maxpool2d(x: i64, kh: i64, kw: i64, stride: i64, padding: i64) -> i64;
    fn nsl_tensor_avgpool2d(x: i64, kh: i64, kw: i64, stride: i64, padding: i64) -> i64;
    fn nsl_tensor_swiglu(gate: i64, up: i64) -> i64;
    fn nsl_tensor_swiglu_up_backward(grad: i64, gate: i64) -> i64;
    fn nsl_tensor_swiglu_backward(grad: i64, up: i64, gate: i64) -> i64;
    fn nsl_tensor_swiglu_backward_recompute(grad: i64, up: i64, gate: i64) -> i64;
    fn nsl_tensor_silu_backward(grad: i64, x: i64) -> i64;
    fn nsl_tensor_swiglu_gate_backward(grad: i64, up: i64, x: i64) -> i64;
    fn nsl_tensor_gelu_backward(grad: i64, x: i64) -> i64;
    fn nsl_tensor_sigmoid_backward(grad: i64, y: i64) -> i64;
    fn nsl_tensor_tanh_backward(grad: i64, y: i64) -> i64;
    fn nsl_tensor_muon_orthogonalize(g: i64, steps: f64) -> i64;

    fn nsl_mse_backward(grad: i64, pred: i64, target: i64) -> i64;
    fn nsl_l1_backward(grad: i64, pred: i64, target: i64) -> i64;
    fn nsl_cross_entropy_backward(grad: i64, logits: i64, targets: i64) -> i64;
    fn nsl_embedding_backward(grad: i64, indices: i64, weight: i64) -> i64;
    fn nsl_embedding_backward_accum(acc: i64, grad: i64, indices: i64, scale: f64);
    fn nsl_rmsnorm_dgamma_backward(dy: i64, x: i64, gamma: i64, eps: f64) -> i64;
    fn nsl_rmsnorm_dx_backward(dy: i64, x: i64, gamma: i64, eps: f64) -> i64;
    fn nsl_rmsnorm_dx_backward_add(dy: i64, x: i64, gamma: i64, res: i64, eps: f64) -> i64;
    fn nsl_rmsnorm_backward_fused(dy: i64, x: i64, gamma: i64, res: i64, eps: f64) -> i64;
    fn nsl_conv2d_input_backward(g: i64, x: i64, w: i64, sh: i64, sw: i64, ph: i64, pw: i64) -> i64;
    fn nsl_conv2d_weight_backward(g: i64, x: i64, w: i64, sh: i64, sw: i64, ph: i64, pw: i64) -> i64;
    fn nsl_conv2d_bias_backward(g: i64, x: i64, w: i64, sh: i64, sw: i64, ph: i64, pw: i64) -> i64;
    fn nsl_materialize_conv_output_grad(
        g: i64,
        x: i64,
        w: i64,
        sh: i64,
        sw: i64,
        ph: i64,
        pw: i64,
    ) -> i64;
}

const F32: i64 = 1;
const FP16: i64 = 2;
const BF16: i64 = 3;

/// Mirror of the runtime's `#[repr(C)]` `NslTensor` header.
#[repr(C)]
struct TensorView {
    _magic: u32,
    data: *mut c_void,
    shape: *mut i64,
    strides: *mut i64,
    ndim: i64,
    len: i64,
    _refcount: std::sync::atomic::AtomicI64,
    _device: u8,
    dtype: u16,
    _owns_data: u8,
    _data_owner: i64,
    _slab_managed: u8,
    _tape_id: i64,
}

fn view(ptr: i64) -> &'static TensorView {
    assert_ne!(ptr, 0, "null tensor");
    unsafe { &*(ptr as *const TensorView) }
}

fn shape_of(ptr: i64) -> Vec<i64> {
    let v = view(ptr);
    (0..v.ndim as usize).map(|i| unsafe { *v.shape.add(i) }).collect()
}

/// The elements in row-major order, widened from the tensor's own dtype.
fn values(ptr: i64) -> Vec<f64> {
    let v = view(ptr);
    let shape = shape_of(ptr);
    (0..v.len as usize)
        .map(|i| {
            let (mut rest, mut offset) = (i, 0isize);
            for d in (0..shape.len()).rev() {
                let n = shape[d] as usize;
                offset += (rest % n) as isize * unsafe { *v.strides.add(d) } as isize;
                rest /= n;
            }
            unsafe {
                match v.dtype {
                    0 => *(v.data as *const f64).offset(offset),
                    1 => f64::from(*(v.data as *const f32).offset(offset)),
                    2 => f64::from(f16::from_bits(*(v.data as *const u16).offset(offset))),
                    3 => f64::from(bf16::from_bits(*(v.data as *const u16).offset(offset))),
                    d => panic!("unexpected dtype {d}"),
                }
            }
        })
        .collect()
}

/// `v` as a tensor of `dtype` holds it.
fn rounded(v: f64, dtype: i64) -> f64 {
    match dtype {
        FP16 => f64::from(f16::from_f64(v)),
        BF16 => f64::from(bf16::from_f64(v)),
        _ => v,
    }
}

fn epsilon(dtype: i64) -> f64 {
    if dtype == FP16 { 2f64.powi(-10) } else { 2f64.powi(-7) }
}

fn list(items: &[i64]) -> i64 {
    let l = unsafe { nsl_list_new() };
    for &x in items {
        unsafe { nsl_list_push(l, x) };
    }
    l
}

/// Deterministic values in `[lo, hi)`.
fn spread(n: usize, seed: u64, lo: f64, hi: f64) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            lo + (hi - lo) * ((state >> 11) as f64 / (1u64 << 53) as f64)
        })
        .collect()
}

/// The dtype under test, and the dtype this run makes its tensors in: the same
/// one, or f32 for the reference.
struct Ctx {
    half: i64,
    run: i64,
}

impl Ctx {
    fn tensor(&self, dims: &[i64], data: &[f64]) -> i64 {
        let wide = unsafe { nsl_tensor_zeros(list(dims)) };
        assert_eq!(view(wide).len as usize, data.len(), "shape {dims:?}");
        for (i, &x) in data.iter().enumerate() {
            unsafe { *(view(wide).data as *mut f32).add(i) = rounded(x, self.half) as f32 };
        }
        if self.run == F32 {
            return wide;
        }
        let t = unsafe { nsl_tensor_to_dtype(wide, self.run) };
        unsafe { nsl_tensor_free(wide) };
        assert_eq!(i64::from(view(t).dtype), self.run);
        t
    }

    /// An f32 tensor whatever the dtype under test: indices, class labels.
    fn index(&self, dims: &[i64], data: &[f64]) -> i64 {
        Ctx { half: F32, run: F32 }.tensor(dims, data)
    }

    /// A tensor of values in `[lo, hi)`.
    fn random(&self, dims: &[i64], seed: u64, lo: f64, hi: f64) -> i64 {
        let n: i64 = dims.iter().product();
        self.tensor(dims, &spread(n as usize, seed, lo, hi))
    }

    fn a(&self) -> i64 {
        self.random(&[3, 4], 1, -2.0, 2.0)
    }

    fn b(&self) -> i64 {
        self.random(&[3, 4], 2, 0.2, 2.2)
    }

    /// `t`, an f32 tensor, as the dtype under test would store it.
    fn stored(&self, t: i64) -> i64 {
        unsafe {
            let narrow = nsl_tensor_to_dtype(t, self.half);
            let wide = nsl_tensor_to_dtype(narrow, F32);
            nsl_tensor_free(narrow);
            nsl_tensor_free(t);
            wide
        }
    }

    /// A Python number as an op of the tensor's dtype receives it.
    fn number(&self, s: f64) -> f64 {
        rounded(s, self.half)
    }
}

/// What a case returns.
enum Out {
    /// A tensor of values: the operand's dtype.
    T(i64),
    /// A tensor of indices or counts: f32 whatever the operand's dtype.
    Index(i64),
    /// A number read out of a tensor.
    Number(f64),
    Text(String),
}
use Out::{Index, Number, T, Text};

struct Case {
    name: &'static str,
    /// The runtime functions this case checks.
    covers: &'static [&'static str],
    run: fn(&Ctx) -> Vec<Out>,
}

/// A backward case: `loss` is built from `params` under the tape, and the
/// gradient of each parameter is checked.
struct GradCase {
    name: &'static str,
    params: fn(&Ctx) -> Vec<i64>,
    loss: fn(&Ctx, &[i64]) -> i64,
}

fn item(list: i64, i: i64) -> i64 {
    unsafe { nsl_list_get(list, i) }
}

fn text(ptr: i64) -> String {
    unsafe { CStr::from_ptr(ptr as *const std::ffi::c_char) }.to_string_lossy().into_owned()
}

macro_rules! case {
    ($name:literal, [$($f:ident),+], $run:expr) => {
        Case { name: $name, covers: &[$(stringify!($f)),+], run: $run }
    };
}

/// A unary op on `a` (values of both signs) or on `b` (positive).
macro_rules! unary {
    ($name:literal, $f:ident, $operand:ident) => {
        case!($name, [$f], |c| vec![T($f(c.$operand()))])
    };
}

fn cases() -> Vec<Case> {
    unsafe {
        let mut cases = vec![
            unary!("exp", nsl_tensor_exp, a),
            unary!("log", nsl_tensor_log, b),
            unary!("sqrt", nsl_tensor_sqrt, b),
            unary!("abs", nsl_tensor_abs, a),
            unary!("sign", nsl_tensor_sign, a),
            unary!("relu", nsl_tensor_relu, a),
            unary!("gelu", nsl_tensor_gelu, a),
            unary!("silu", nsl_tensor_silu, a),
            unary!("sigmoid", nsl_tensor_sigmoid, a),
            unary!("tanh", nsl_tensor_tanh_act, a),
            unary!("sin", nsl_tensor_sin, a),
            unary!("cos", nsl_tensor_cos, a),
            unary!("exp_inplace", nsl_tensor_exp_inplace, a),
            unary!("log_inplace", nsl_tensor_log_inplace, b),
            unary!("sqrt_inplace", nsl_tensor_sqrt_inplace, b),
            unary!("abs_inplace", nsl_tensor_abs_inplace, a),
            unary!("sign_inplace", nsl_tensor_sign_inplace, a),
            unary!("neg_inplace", nsl_tensor_neg_inplace, a),
            unary!("relu_inplace", nsl_tensor_relu_inplace, a),
            unary!("gelu_inplace", nsl_tensor_gelu_inplace, a),
            unary!("silu_inplace", nsl_tensor_silu_inplace, a),
            unary!("sigmoid_inplace", nsl_tensor_sigmoid_inplace, a),
            unary!("tanh_inplace", nsl_tensor_tanh_inplace, a),
        ];
        cases.extend([
            // Bounds that are not values of the dtype: an element equal to one
            // of them as the dtype holds it stays that value.
            case!("clamp", [nsl_tensor_clamp], |c| {
                let t = c.tensor(&[4], &[-1.0, -0.7, 0.55, 1.0]);
                vec![T(nsl_tensor_clamp(c.a(), -0.7, 0.55)), T(nsl_tensor_clamp(t, -0.7, 0.55))]
            }),
            case!("add", [nsl_tensor_add], |c| vec![T(nsl_tensor_add(c.a(), c.b(), 0))]),
            case!("sub", [nsl_tensor_sub], |c| vec![T(nsl_tensor_sub(c.a(), c.b(), 0))]),
            case!("mul", [nsl_tensor_mul], |c| vec![T(nsl_tensor_mul(c.a(), c.b(), 0))]),
            case!("div", [nsl_tensor_div], |c| vec![T(nsl_tensor_div(c.a(), c.b(), 0))]),
            case!("add_broadcast", [nsl_tensor_add], |c| vec![T(nsl_tensor_add(
                c.a(),
                c.random(&[4], 3, -1.0, 1.0),
                0
            ))]),
            case!("neg", [nsl_tensor_neg], |c| vec![T(nsl_tensor_neg(c.a(), 0))]),
            // A number is not rounded to the dtype first: the op computes in
            // f32 (`tensor::elementwise_tests` pins this).
            case!("add_scalar", [nsl_tensor_add_scalar], |c| vec![T(nsl_tensor_add_scalar(
                c.a(),
                1.1,
                0
            ))]),
            case!("sub_scalar", [nsl_tensor_sub_scalar], |c| vec![T(nsl_tensor_sub_scalar(
                c.a(),
                1.1,
                0
            ))]),
            case!("mul_scalar", [nsl_tensor_mul_scalar], |c| vec![T(nsl_tensor_mul_scalar(
                c.a(),
                1.1,
                0
            ))]),
            case!("div_scalar", [nsl_tensor_div_scalar], |c| vec![T(nsl_tensor_div_scalar(
                c.a(),
                1.1,
                0
            ))]),
            case!("scalar_rhs", [nsl_tensor_scalar_rhs], |c| (0..4)
                .map(|op| T(nsl_tensor_scalar_rhs(c.a(), 1.1, op)))
                .collect()),
            case!("scalar", [nsl_tensor_scalar], |c| {
                // The number as a half tensor holds it.
                let v = if c.run == F32 { c.number(1.1) } else { 1.1 };
                let s = nsl_tensor_scalar(v, c.run);
                vec![Number(values(s)[0]), T(nsl_tensor_add(c.a(), s, 0))]
            }),
            case!("add_inplace", [nsl_tensor_add_inplace], |c| {
                let t = c.a();
                nsl_tensor_add_inplace(t, c.b());
                vec![T(t)]
            }),
            case!("zero_inplace", [nsl_tensor_zero_inplace], |c| {
                let t = c.a();
                nsl_tensor_zero_inplace(t);
                vec![T(t)]
            }),
            case!("mul_scalar_inplace", [nsl_tensor_mul_scalar_inplace], |c| {
                let t = c.a();
                nsl_tensor_mul_scalar_inplace(t, 1.1);
                vec![T(t)]
            }),
            case!("scalar_mul_add_inplace", [nsl_tensor_scalar_mul_add_inplace], |c| {
                let t = c.a();
                if c.run == F32 {
                    // What `t += b * 0.3` does: the product is stored in the
                    // operands' dtype before it is added.
                    nsl_tensor_add_inplace(t, c.stored(nsl_tensor_mul_scalar(c.b(), 0.3, 0)));
                } else {
                    nsl_tensor_scalar_mul_add_inplace(t, c.b(), 0.3);
                }
                vec![T(t)]
            }),
            case!("wgrad_accum", [nsl_tensor_wgrad_accum], |c| {
                let m = c.random(&[4, 5], 4, -1.0, 1.0);
                let x = c.random(&[2, 3, 4], 5, -1.0, 1.0);
                let g = c.random(&[2, 3, 5], 6, -1.0, 1.0);
                nsl_tensor_wgrad_accum(m, x, g, 0.5);
                vec![T(m)]
            }),
            case!("copy_data", [nsl_tensor_copy_data], |c| {
                let t = c.a();
                nsl_tensor_copy_data(t, c.b());
                vec![T(t)]
            }),
            case!("matmul", [nsl_tensor_matmul], |c| vec![T(nsl_tensor_matmul(
                c.a(),
                c.random(&[4, 5], 7, -1.0, 1.0),
                0
            ))]),
            case!("matmul_view", [nsl_tensor_matmul, nsl_tensor_transpose], |c| vec![T(
                nsl_tensor_matmul(nsl_tensor_transpose(c.a(), 0, 1), c.b(), 0)
            )]),
            case!("matmul_batched", [nsl_tensor_matmul], |c| vec![T(nsl_tensor_matmul(
                c.random(&[2, 3, 4], 8, -1.0, 1.0),
                c.random(&[4, 2], 9, -1.0, 1.0),
                0
            ))]),
            case!("compare", [nsl_tensor_compare], |c| (0..6)
                .map(|k| T(nsl_tensor_compare(c.a(), c.b(), k)))
                .collect()),
            case!("compare_exact", [nsl_tensor_compare_exact], |c| (0..6)
                .map(|k| T(nsl_tensor_compare_exact(c.a(), c.b(), k)))
                .collect()),
            case!("compare_number", [nsl_tensor_compare_number], |c| {
                let t = c.tensor(&[3], &[0.1, 0.5, 1.1]);
                // The number as a half tensor holds it, as PyTorch compares it.
                let s = if c.run == F32 { c.number(1.1) } else { 1.1 };
                (0..6).map(|k| T(nsl_tensor_compare_number(t, s, k))).collect()
            }),
            case!("where", [nsl_tensor_where], |c| {
                let cond = nsl_tensor_compare_number(c.a(), 0.0, 2);
                vec![T(nsl_tensor_where(cond, c.a(), c.b()))]
            }),
            case!("lt_scalar", [nsl_tensor_lt_scalar], |c| vec![T(nsl_tensor_lt_scalar(c.a(), 0.3))]),
            case!("elementwise_pair", [nsl_tensor_elementwise_pair], |c| (0..3)
                .map(|op| T(nsl_tensor_elementwise_pair(c.b(), c.b(), op)))
                .collect()),
            case!("floordiv_mod_signs", [nsl_tensor_elementwise_pair], |c| (1..3)
                .map(|op| T(nsl_tensor_elementwise_pair(c.a(), c.a(), op)))
                .collect()),
            case!("elementwise_number", [nsl_tensor_elementwise_number], |c| {
                [(2.0, 0), (0.5, 0), (1.3, 0), (0.7, 1), (0.7, 2)]
                    .into_iter()
                    .map(|(s, op)| T(nsl_tensor_elementwise_number(c.b(), s, op, 0)))
                    .collect()
            }),
            case!("number_pow_tensor", [nsl_tensor_elementwise_number], |c| vec![T(
                nsl_tensor_elementwise_number(c.a(), 1.3, 0, 1)
            )]),
            // PyTorch's `s / t` is `t.reciprocal() * s`.
            case!("number_div_tensor", [nsl_tensor_elementwise_number], |c| {
                if c.run == F32 {
                    let inv: Vec<f64> = values(c.b()).iter().map(|x| c.number(1.0 / x)).collect();
                    vec![T(nsl_tensor_mul_scalar(c.tensor(&[3, 4], &inv), 1.1, 0))]
                } else {
                    vec![T(nsl_tensor_elementwise_number(c.b(), 1.1, 3, 1))]
                }
            }),
            case!("rounding", [nsl_tensor_rounding], |c| (0..3)
                .map(|m| T(nsl_tensor_rounding(c.random(&[8], 10, -4.0, 4.0), m)))
                .collect()),
            case!("extreme", [nsl_tensor_extreme], |c| vec![
                T(nsl_tensor_extreme(c.a(), 0, 0, 0, 0)),
                T(nsl_tensor_extreme(c.a(), 1, 1, 0, 1)),
                T(nsl_tensor_extreme(c.a(), 0, 1, 1, 0)),
            ]),
            case!("reduce_dims", [nsl_tensor_reduce_dims], |c| (0..4)
                .map(|kind| T(nsl_tensor_reduce_dims(c.a(), list(&[1, 0]), 0, kind, 0)))
                .collect()),
            case!("arg_extreme", [nsl_tensor_arg_extreme], |c| vec![
                Index(nsl_tensor_arg_extreme(c.a(), 0, 0, 0, 0)),
                Index(nsl_tensor_arg_extreme(c.a(), 1, 1, 0, 1)),
            ]),
            case!("argmax", [nsl_tensor_argmax], |c| vec![
                Index(nsl_tensor_argmax(c.a(), 1)),
                Index(nsl_tensor_argmax(c.a(), 0)),
            ]),
            // More elements than f16 or bf16 can count.
            case!("argmax_long", [nsl_tensor_argmax], |c| {
                let mut data = vec![0.0; 70_001];
                data[70_000] = 1.0;
                vec![Index(nsl_tensor_argmax(c.tensor(&[70_001], &data), 0))]
            }),
            case!("topk", [nsl_tensor_topk], |c| {
                let d = nsl_tensor_topk(c.a(), 2, 1);
                vec![
                    T(nsl_dict_get_str(d, c"values".as_ptr() as i64)),
                    Index(nsl_dict_get_str(d, c"indices".as_ptr() as i64)),
                ]
            }),
            case!("multinomial", [nsl_tensor_multinomial], |c| {
                nsl_manual_seed(11);
                vec![Index(nsl_tensor_multinomial(c.b(), 5))]
            }),
            case!("cumsum", [nsl_tensor_cumsum], |c| vec![
                T(nsl_tensor_cumsum(c.a(), 0)),
                T(nsl_tensor_cumsum(c.a(), 1)),
            ]),
            case!("full_like", [nsl_tensor_full_like], |c| vec![T(nsl_tensor_full_like(c.a(), 1.1))]),
            case!("zeros_like", [nsl_tensor_zeros_like], |c| vec![T(nsl_tensor_zeros_like(c.a()))]),
            case!("zeros_like_host", [nsl_tensor_zeros_like_host_f32], |c| vec![T(
                nsl_tensor_zeros_like_host_f32(c.a())
            )]),
            case!("ones_like", [nsl_tensor_ones_like], |c| vec![T(nsl_tensor_ones_like(c.a()))]),
            case!("one_hot", [nsl_tensor_one_hot], |c| {
                let ids = c.tensor(&[3], &[0.0, 2.0, 1.0]);
                vec![Index(nsl_tensor_one_hot(ids, 3))]
            }),
            case!("sum", [nsl_tensor_sum], |c| vec![T(nsl_tensor_sum(c.a()))]),
            case!("mean", [nsl_tensor_mean], |c| vec![T(nsl_tensor_mean(c.a()))]),
            // A running total in f16 stops at 2048, one in bf16 at 256.
            case!("sum_long", [nsl_tensor_sum, nsl_tensor_mean, nsl_tensor_sum_dim], |c| {
                let t = c.tensor(&[2, 5000], &vec![1.0; 10_000]);
                vec![
                    T(nsl_tensor_sum(t)),
                    T(nsl_tensor_mean(t)),
                    T(nsl_tensor_sum_dim(t, 1, 0)),
                    T(nsl_tensor_sum_dim(t, 0, 0)),
                ]
            }),
            case!("sum_dim", [nsl_tensor_sum_dim], |c| vec![
                T(nsl_tensor_sum_dim(c.a(), 0, 0)),
                T(nsl_tensor_sum_dim(c.a(), 1, 1)),
            ]),
            case!("mean_dim", [nsl_tensor_mean_dim], |c| vec![
                T(nsl_tensor_mean_dim(c.a(), 0, 0)),
                T(nsl_tensor_mean_dim(c.a(), 1, 1)),
            ]),
            case!("reduce_max", [nsl_tensor_reduce_max], |c| vec![
                T(nsl_tensor_reduce_max(c.a(), 0, 0)),
                T(nsl_tensor_reduce_max(c.a(), 1, 1)),
            ]),
            case!("reduce_sum_deterministic", [nsl_tensor_reduce_sum_deterministic], |c| vec![
                T(nsl_tensor_reduce_sum_deterministic(c.a(), 0, 0)),
                T(nsl_tensor_reduce_sum_deterministic(c.a(), -1, 0)),
            ]),
            case!("reduce_mean_deterministic", [nsl_tensor_reduce_mean_deterministic], |c| vec![
                T(nsl_tensor_reduce_mean_deterministic(c.a(), 1, 0)),
                T(nsl_tensor_reduce_mean_deterministic(c.a(), -1, 0)),
            ]),
            case!("softmax", [nsl_tensor_softmax], |c| vec![
                T(nsl_tensor_softmax(c.a(), 1)),
                T(nsl_tensor_softmax(c.a(), 0)),
            ]),
            case!("logsoftmax", [nsl_tensor_logsoftmax], |c| vec![
                T(nsl_tensor_logsoftmax(c.a(), 1)),
                T(nsl_tensor_logsoftmax(c.a(), 0)),
            ]),
            case!("item", [nsl_tensor_item], |c| vec![Number(nsl_tensor_item(c.tensor(&[1], &[1.1])))]),
            case!("get", [nsl_tensor_get], |c| vec![Number(nsl_tensor_get(c.a(), list(&[2, 1])))]),
            case!("set", [nsl_tensor_set, nsl_tensor_set_compound], |c| {
                let t = c.a();
                nsl_tensor_set(t, list(&[0, 1]), 1.1);
                nsl_tensor_set_compound(t, list(&[1, 2]), 0.3, 1.0);
                vec![T(t)]
            }),
            case!("l2_norm", [nsl_tensor_l2_norm], |c| vec![Number(nsl_tensor_l2_norm(c.a()))]),
            case!("sum_sq", [nsl_tensor_sum_sq], |c| vec![Number(nsl_tensor_sum_sq(c.a()))]),
            case!("to_str", [nsl_tensor_to_str], |c| vec![Text(text(nsl_tensor_to_str(c.a())))]),
            case!("stats", [nsl_tensor_stats], |c| {
                let mut out = [0.0f64; 6];
                assert_eq!(nsl_tensor_stats(c.a(), out.as_mut_ptr()), 0);
                out.into_iter().map(Number).collect()
            }),
            case!(
                "clone",
                [nsl_tensor_clone, nsl_tensor_clone_traced, nsl_tensor_clone_stored, nsl_tensor_lend_stored],
                |c| vec![
                    T(nsl_tensor_clone(c.a())),
                    T(nsl_tensor_clone_traced(c.a())),
                    T(nsl_tensor_clone_stored(c.a())),
                    T(nsl_tensor_lend_stored(c.a())),
                ]
            ),
            case!("clip_grad_norm", [nsl_clip_grad_norm], |c| {
                let (x, y) = (c.a(), c.b());
                nsl_clip_grad_norm(list(&[x, y]), 0.5);
                vec![T(x), T(y)]
            }),
            case!("reshape", [nsl_tensor_reshape, nsl_tensor_matrix_t], |c| vec![
                T(nsl_tensor_reshape(c.a(), list(&[2, 6]))),
                T(nsl_tensor_matrix_t(c.a())),
            ]),
            case!("unsqueeze_expand", [nsl_tensor_unsqueeze, nsl_tensor_squeeze, nsl_tensor_expand], |c| {
                let t = nsl_tensor_unsqueeze(c.a(), 0);
                vec![
                    T(nsl_tensor_squeeze(nsl_tensor_unsqueeze(c.a(), 0), 0)),
                    T(nsl_tensor_expand(t, list(&[2, 3, 4]))),
                ]
            }),
            case!("select_slice", [nsl_tensor_select, nsl_tensor_slice], |c| vec![
                T(nsl_tensor_select(c.a(), 1, 2)),
                T(nsl_tensor_slice(c.a(), 0, 1, 3)),
            ]),
            case!("cat_stack", [nsl_tensor_cat, nsl_tensor_stack], |c| vec![
                T(nsl_tensor_cat(list(&[c.a(), c.b()]), 1)),
                T(nsl_tensor_stack(list(&[c.a(), c.b()]), 0)),
            ]),
            case!("contiguous", [nsl_tensor_contiguous], |c| vec![T(nsl_tensor_contiguous(
                nsl_tensor_transpose(c.a(), 0, 1)
            ))]),
            case!("repeat_pad", [nsl_tensor_repeat, nsl_tensor_pad_zero], |c| vec![
                T(nsl_tensor_repeat(c.a(), 2)),
                T(nsl_tensor_pad_zero(c.a(), 1, 1, 2)),
            ]),
            case!("gather", [nsl_tensor_gather], |c| {
                let ids = c.index(&[3], &[3.0, 0.0, 1.0]);
                vec![T(nsl_tensor_gather(c.a(), 1, ids))]
            }),
            case!("gather_half_indices", [nsl_tensor_gather], |c| {
                let ids = c.tensor(&[3], &[2.0, 0.0, 3.0]);
                vec![T(nsl_tensor_gather(c.a(), 1, ids))]
            }),
            case!("scatter_add", [nsl_tensor_scatter_add], |c| {
                let ids = c.index(&[3], &[1.0, 0.0, 1.0]);
                vec![T(nsl_tensor_scatter_add(c.a(), ids, 0))]
            }),
            case!("scatter_add_deterministic", [nsl_tensor_scatter_add_deterministic], |c| {
                let input = c.a();
                let ids = c.index(&[3, 2], &[0.0, 1.0, 1.0, 1.0, 3.0, 0.0]);
                let src = c.random(&[3, 2], 12, -1.0, 1.0);
                vec![T(nsl_tensor_scatter_add_deterministic(input, ids, src, 1))]
            }),
            case!("gather_backward", [nsl_tensor_gather_backward], |c| {
                let ids = c.index(&[3, 2], &[0.0, 1.0, 1.0, 1.0, 3.0, 0.0]);
                let grad = c.random(&[3, 2], 13, -1.0, 1.0);
                vec![T(nsl_tensor_gather_backward(grad, c.a(), ids, 1))]
            }),
            case!("reduce_to_shape", [nsl_tensor_reduce_to_shape], |c| vec![T(
                nsl_tensor_reduce_to_shape(c.a(), c.random(&[4], 14, 0.0, 1.0))
            )]),
            case!("shape_stub", [nsl_tensor_shape_stub], |c| vec![T(nsl_tensor_zeros_like(
                nsl_tensor_shape_stub(c.a())
            ))]),
            case!("rotate_half", [nsl_tensor_rotate_half, nsl_tensor_rotate_half_neg], |c| vec![
                T(nsl_tensor_rotate_half(c.a())),
                T(nsl_tensor_rotate_half_neg(c.a())),
            ]),
            case!("rope", [nsl_tensor_rope, nsl_tensor_rope_backward], |c| {
                let x = c.random(&[2, 3, 4], 15, -1.0, 1.0);
                let cos = c.random(&[3, 4], 16, -1.0, 1.0);
                let sin = c.random(&[3, 4], 17, -1.0, 1.0);
                vec![T(nsl_tensor_rope(x, cos, sin)), T(nsl_tensor_rope_backward(x, cos, sin))]
            }),
            case!("rope_inverse", [nsl_tensor_rope_inverse], |c| vec![T(nsl_tensor_rope_inverse(c.a(), 1))]),
            case!("embedding_lookup", [nsl_tensor_embedding_lookup], |c| {
                let ids = c.index(&[2, 2], &[0.0, 2.0, 1.0, 2.0]);
                vec![T(nsl_tensor_embedding_lookup(c.a(), ids))]
            }),
            case!("layernorm", [nsl_tensor_layernorm], |c| {
                let w = c.random(&[4], 18, 0.5, 1.5);
                let b = c.random(&[4], 19, -0.5, 0.5);
                vec![T(nsl_tensor_layernorm(c.a(), w, b, 1e-5))]
            }),
            case!("rmsnorm", [nsl_tensor_rmsnorm], |c| {
                let w = c.random(&[4], 18, 0.5, 1.5);
                vec![T(nsl_tensor_rmsnorm(c.a(), w, 1e-5))]
            }),
            // A half input takes f32 weights, as a model's freshly built
            // norms are.
            case!("layernorm_f32_params", [nsl_tensor_layernorm], |c| {
                let w = c.index(&[4], &[0.5, 0.75, 1.1, 1.5]);
                let b = c.index(&[4], &[-0.3, 0.1, 0.0, 0.4]);
                vec![T(nsl_tensor_layernorm(c.a(), w, b, 1e-5))]
            }),
            case!("rmsnorm_f32_params", [nsl_tensor_rmsnorm], |c| {
                let w = c.index(&[4], &[0.5, 0.75, 1.1, 1.5]);
                vec![T(nsl_tensor_rmsnorm(c.a(), w, 1e-5))]
            }),
            case!("cast_like", [nsl_tensor_cast_like], |c| {
                let other = c.index(&[3], &[0.1, 1.0001, -2.3]);
                vec![T(nsl_tensor_cast_like(other, c.a())), T(nsl_tensor_cast_like(c.a(), c.b()))]
            }),
            // Index: f32 out of either dtype.
            case!("half_to_f32", [nsl_tensor_half_to_f32], |c| vec![Index(nsl_tensor_half_to_f32(c.a()))]),
            case!("add_rmsnorm", [nsl_tensor_add_rmsnorm], |c| {
                let w = c.random(&[4], 18, 0.5, 1.5);
                let l = nsl_tensor_add_rmsnorm(c.a(), c.b(), w, 1e-5, 0, 0);
                vec![T(item(l, 0)), T(item(l, 1))]
            }),
            case!("batchnorm", [nsl_tensor_batchnorm], |c| {
                let gamma = c.random(&[4], 18, 0.5, 1.5);
                let beta = c.random(&[4], 19, -0.5, 0.5);
                vec![T(nsl_tensor_batchnorm(c.a(), gamma, beta, 1e-5, 1))]
            }),
            case!("dropout", [nsl_tensor_dropout], |c| {
                nsl_manual_seed(5);
                vec![T(nsl_tensor_dropout(c.a(), 0.3, 1)), T(nsl_tensor_dropout(c.a(), 0.3, 0))]
            }),
            case!(
                "dropout_source_ad",
                [
                    nsl_tensor_dropout_fwd_mask,
                    nsl_tensor_dropout_fwd_key,
                    nsl_tensor_dropout_apply,
                    nsl_tensor_dropout_bwd
                ],
                |c| {
                    nsl_manual_seed(5);
                    let l = nsl_tensor_dropout_fwd_mask(c.a(), 0.3);
                    let k = nsl_tensor_dropout_fwd_key(c.a(), 0.3);
                    let (out, mask) = (item(l, 0), item(l, 1));
                    vec![
                        T(out),
                        T(mask),
                        T(item(k, 0)),
                        T(nsl_tensor_dropout_apply(c.b(), mask, 0.3)),
                        T(nsl_tensor_dropout_bwd(c.b(), mask, 0.3)),
                    ]
                }
            ),
            case!("bias_add", [nsl_tensor_bias_add], |c| {
                let bias = c.random(&[4], 20, -1.0, 1.0);
                vec![T(nsl_tensor_bias_add(c.a(), bias))]
            }),
            case!("conv2d", [nsl_tensor_conv2d], |c| {
                let x = c.random(&[2, 2, 4, 4], 21, -1.0, 1.0);
                let w = c.random(&[3, 2, 3, 3], 22, -1.0, 1.0);
                let b = c.random(&[3], 23, -1.0, 1.0);
                vec![T(nsl_tensor_conv2d(x, w, b, 1, 1, 1, 1))]
            }),
            case!("maxpool2d", [nsl_tensor_maxpool2d], |c| {
                let x = c.random(&[2, 2, 4, 4], 21, -1.0, 1.0);
                vec![T(nsl_tensor_maxpool2d(x, 2, 2, 2, 0))]
            }),
            case!("avgpool2d", [nsl_tensor_avgpool2d], |c| {
                let x = c.random(&[2, 2, 4, 4], 21, -1.0, 1.0);
                vec![T(nsl_tensor_avgpool2d(x, 3, 3, 1, 1))]
            }),
            case!("swiglu", [nsl_tensor_swiglu], |c| vec![T(nsl_tensor_swiglu(c.a(), c.b()))]),
            case!(
                "swiglu_backward",
                [
                    nsl_tensor_swiglu_up_backward,
                    nsl_tensor_swiglu_backward,
                    nsl_tensor_swiglu_backward_recompute
                ],
                |c| {
                    let grad = c.random(&[3, 4], 24, -1.0, 1.0);
                    let l = nsl_tensor_swiglu_backward(grad, c.b(), c.a());
                    let r = nsl_tensor_swiglu_backward_recompute(grad, c.b(), c.a());
                    vec![
                        T(nsl_tensor_swiglu_up_backward(grad, c.a())),
                        T(item(l, 0)),
                        T(item(l, 1)),
                        T(item(r, 0)),
                        T(item(r, 1)),
                        T(item(r, 2)),
                    ]
                }
            ),
            case!("activation_backward", [
                nsl_tensor_silu_backward,
                nsl_tensor_swiglu_gate_backward,
                nsl_tensor_gelu_backward,
                nsl_tensor_sigmoid_backward,
                nsl_tensor_tanh_backward
            ], |c| {
                let grad = c.random(&[3, 4], 24, -1.0, 1.0);
                let y = c.random(&[3, 4], 25, 0.05, 0.95);
                vec![
                    T(nsl_tensor_silu_backward(grad, c.a())),
                    T(nsl_tensor_swiglu_gate_backward(grad, c.b(), c.a())),
                    T(nsl_tensor_gelu_backward(grad, c.a())),
                    T(nsl_tensor_sigmoid_backward(grad, y)),
                    T(nsl_tensor_tanh_backward(grad, y)),
                ]
            }),
            case!("muon_orthogonalize", [nsl_tensor_muon_orthogonalize], |c| vec![T(
                nsl_tensor_muon_orthogonalize(c.a(), 3.0)
            )]),
            case!("mse_l1_backward", [nsl_mse_backward, nsl_l1_backward], |c| {
                let grad = c.tensor(&[1], &[1.0]);
                vec![
                    T(nsl_mse_backward(grad, c.a(), c.b())),
                    T(nsl_l1_backward(grad, c.a(), c.b())),
                ]
            }),
            case!("cross_entropy_backward", [nsl_cross_entropy_backward], |c| {
                let grad = c.tensor(&[1], &[1.0]);
                let targets = c.index(&[3], &[1.0, 0.0, 3.0]);
                vec![T(nsl_cross_entropy_backward(grad, c.a(), targets))]
            }),
            case!(
                "embedding_backward",
                [nsl_embedding_backward, nsl_embedding_backward_accum],
                |c| {
                    let ids = c.index(&[4], &[0.0, 2.0, 1.0, 2.0]);
                    let grad = c.random(&[4, 3], 26, -1.0, 1.0);
                    let weight = c.random(&[5, 3], 27, -1.0, 1.0);
                    let acc = c.random(&[5, 3], 28, -1.0, 1.0);
                    nsl_embedding_backward_accum(acc, grad, ids, 0.5);
                    vec![T(nsl_embedding_backward(grad, ids, weight)), T(acc)]
                }
            ),
            case!(
                "rmsnorm_backward",
                [
                    nsl_rmsnorm_dgamma_backward,
                    nsl_rmsnorm_dx_backward,
                    nsl_rmsnorm_dx_backward_add,
                    nsl_rmsnorm_backward_fused
                ],
                |c| {
                    let dy = c.random(&[3, 4], 29, -1.0, 1.0);
                    let g = c.random(&[4], 18, 0.5, 1.5);
                    let res = c.random(&[3, 4], 30, -1.0, 1.0);
                    let fused = nsl_rmsnorm_backward_fused(dy, c.a(), g, res, 1e-5);
                    vec![
                        T(nsl_rmsnorm_dgamma_backward(dy, c.a(), g, 1e-5)),
                        T(nsl_rmsnorm_dx_backward(dy, c.a(), g, 1e-5)),
                        T(nsl_rmsnorm_dx_backward_add(dy, c.a(), g, res, 1e-5)),
                        T(item(fused, 0)),
                        T(item(fused, 1)),
                    ]
                }
            ),
            case!(
                "conv2d_backward",
                [
                    nsl_conv2d_input_backward,
                    nsl_conv2d_weight_backward,
                    nsl_conv2d_bias_backward,
                    nsl_materialize_conv_output_grad
                ],
                |c| {
                    let x = c.random(&[2, 2, 4, 4], 21, -1.0, 1.0);
                    let w = c.random(&[3, 2, 3, 3], 22, -1.0, 1.0);
                    let g = c.random(&[2, 3, 4, 4], 31, -1.0, 1.0);
                    let one = c.tensor(&[1], &[1.0]);
                    vec![
                        T(nsl_conv2d_input_backward(g, x, w, 1, 1, 1, 1)),
                        T(nsl_conv2d_weight_backward(g, x, w, 1, 1, 1, 1)),
                        T(nsl_conv2d_bias_backward(g, x, w, 1, 1, 1, 1)),
                        T(nsl_materialize_conv_output_grad(one, x, w, 1, 1, 1, 1)),
                    ]
                }
            ),
        ]);
        cases
    }
}

// === Backward ===

/// `sum(y * w)` for fixed, uneven `w`, so that the elements of a gradient
/// differ.
fn weighted(c: &Ctx, y: i64) -> i64 {
    let w = c.random(&shape_of(y), 99, 0.25, 1.75);
    unsafe { nsl_tensor_sum(nsl_tensor_mul(y, w, 0)) }
}

macro_rules! grad_case {
    ($name:literal, $params:expr, |$c:ident, $p:ident| $loss:expr) => {
        GradCase { name: $name, params: $params, loss: |$c, $p| weighted($c, $loss) }
    };
}

fn one_a(c: &Ctx) -> Vec<i64> {
    vec![c.a()]
}

fn one_b(c: &Ctx) -> Vec<i64> {
    vec![c.b()]
}

fn a_b(c: &Ctx) -> Vec<i64> {
    vec![c.a(), c.b()]
}

fn image(c: &Ctx) -> Vec<i64> {
    vec![c.random(&[2, 2, 4, 4], 21, -1.0, 1.0)]
}

fn grad_cases() -> Vec<GradCase> {
    unsafe {
        vec![
            grad_case!("add", a_b, |c, p| nsl_tensor_add(p[0], p[1], 0)),
            grad_case!("sub", a_b, |c, p| nsl_tensor_sub(p[0], p[1], 0)),
            grad_case!("mul", a_b, |c, p| nsl_tensor_mul(p[0], p[1], 0)),
            grad_case!("div", a_b, |c, p| nsl_tensor_div(p[0], p[1], 0)),
            grad_case!("add_broadcast", |c| vec![c.a(), c.random(&[4], 3, -1.0, 1.0)], |c, p| {
                nsl_tensor_add(p[0], p[1], 0)
            }),
            grad_case!("mul_broadcast", |c| vec![c.a(), c.random(&[3, 1], 3, -1.0, 1.0)], |c, p| {
                nsl_tensor_mul(p[0], p[1], 0)
            }),
            grad_case!("div_broadcast", |c| vec![c.a(), c.random(&[4], 3, 0.5, 1.5)], |c, p| {
                nsl_tensor_div(p[0], p[1], 0)
            }),
            grad_case!("square", one_a, |c, p| nsl_tensor_mul(p[0], p[0], 0)),
            grad_case!("neg", one_a, |c, p| nsl_tensor_neg(p[0], 0)),
            grad_case!("add_scalar", one_a, |c, p| nsl_tensor_add_scalar(p[0], 1.5, 0)),
            grad_case!("mul_scalar", one_a, |c, p| nsl_tensor_mul_scalar(p[0], 1.1, 0)),
            grad_case!("exp", one_a, |c, p| nsl_tensor_exp(p[0])),
            grad_case!("log", one_b, |c, p| nsl_tensor_log(p[0])),
            grad_case!("sqrt", one_b, |c, p| nsl_tensor_sqrt(p[0])),
            grad_case!("abs", one_a, |c, p| nsl_tensor_abs(p[0])),
            grad_case!("relu", one_a, |c, p| nsl_tensor_relu(p[0])),
            grad_case!("gelu", one_a, |c, p| nsl_tensor_gelu(p[0])),
            grad_case!("silu", one_a, |c, p| nsl_tensor_silu(p[0])),
            grad_case!("sigmoid", one_a, |c, p| nsl_tensor_sigmoid(p[0])),
            grad_case!("tanh", one_a, |c, p| nsl_tensor_tanh_act(p[0])),
            grad_case!("sin", one_a, |c, p| nsl_tensor_sin(p[0])),
            grad_case!("cos", one_a, |c, p| nsl_tensor_cos(p[0])),
            grad_case!("clamp", one_a, |c, p| nsl_tensor_clamp(p[0], -0.5, 0.75)),
            grad_case!("pow_number", one_b, |c, p| nsl_tensor_elementwise_number(p[0], 2.0, 0, 0)),
            grad_case!("number_div", one_b, |c, p| nsl_tensor_elementwise_number(p[0], 2.0, 3, 1)),
            grad_case!("pow_pair", a_b, |c, p| nsl_tensor_elementwise_pair(
                nsl_tensor_abs(p[0]),
                p[1],
                0
            )),
            grad_case!("mod_pair", a_b, |c, p| nsl_tensor_elementwise_pair(p[0], p[1], 2)),
            grad_case!("sum", one_a, |c, p| nsl_tensor_sum(p[0])),
            grad_case!("mean", one_a, |c, p| nsl_tensor_mean(p[0])),
            grad_case!("sum_dim0", one_a, |c, p| nsl_tensor_sum_dim(p[0], 0, 0)),
            grad_case!("sum_dim1", one_a, |c, p| nsl_tensor_sum_dim(p[0], 1, 1)),
            grad_case!("mean_dim", one_a, |c, p| nsl_tensor_mean_dim(p[0], 1, 0)),
            grad_case!("reduce_max", one_a, |c, p| nsl_tensor_reduce_max(p[0], 1, 0)),
            grad_case!("extreme", one_a, |c, p| nsl_tensor_extreme(p[0], 0, 1, 0, 1)),
            grad_case!("extreme_all", one_a, |c, p| nsl_tensor_extreme(p[0], 0, 0, 0, 0)),
            grad_case!("reduce_dims_mean", one_a, |c, p| nsl_tensor_reduce_dims(p[0], list(&[1, 0]), 1, 1, 0)),
            grad_case!("reduce_dims_max", one_a, |c, p| nsl_tensor_reduce_dims(p[0], list(&[0]), 0, 2, 0)),
            grad_case!("softmax1", one_a, |c, p| nsl_tensor_softmax(p[0], 1)),
            grad_case!("softmax0", one_a, |c, p| nsl_tensor_softmax(p[0], 0)),
            grad_case!("logsoftmax1", one_a, |c, p| nsl_tensor_logsoftmax(p[0], 1)),
            grad_case!("logsoftmax0", one_a, |c, p| nsl_tensor_logsoftmax(p[0], 0)),
            grad_case!("matmul", |c| vec![c.a(), c.random(&[4, 5], 7, -1.0, 1.0)], |c, p| {
                nsl_tensor_matmul(p[0], p[1], 0)
            }),
            grad_case!("matmul_view", a_b, |c, p| nsl_tensor_matmul(
                nsl_tensor_transpose(p[0], 0, 1),
                p[1],
                0
            )),
            grad_case!(
                "matmul_batched",
                |c| vec![c.random(&[2, 3, 4], 8, -1.0, 1.0), c.random(&[4, 2], 9, -1.0, 1.0)],
                |c, p| nsl_tensor_matmul(p[0], p[1], 0)
            ),
            grad_case!("where", a_b, |c, p| nsl_tensor_where(
                c.tensor(&[3, 4], &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
                p[0],
                p[1]
            )),
            grad_case!("cumsum", one_a, |c, p| nsl_tensor_cumsum(p[0], 1)),
            grad_case!("gather", one_a, |c, p| nsl_tensor_gather(
                p[0],
                1,
                c.index(&[3], &[3.0, 0.0, 1.0])
            )),
            grad_case!("reshape_transpose", one_a, |c, p| nsl_tensor_transpose(
                nsl_tensor_reshape(p[0], list(&[2, 6])),
                0,
                1
            )),
            grad_case!("unsqueeze_expand", one_a, |c, p| nsl_tensor_expand(
                nsl_tensor_unsqueeze(p[0], 0),
                list(&[2, 3, 4])
            )),
            grad_case!("squeeze", one_a, |c, p| nsl_tensor_squeeze(
                nsl_tensor_unsqueeze(p[0], 0),
                0
            )),
            grad_case!("contiguous", one_a, |c, p| nsl_tensor_contiguous(nsl_tensor_transpose(
                p[0], 0, 1
            ))),
            grad_case!("select", one_a, |c, p| nsl_tensor_select(p[0], 1, 2)),
            grad_case!("slice", one_a, |c, p| nsl_tensor_slice(p[0], 0, 1, 3)),
            grad_case!("cat", a_b, |c, p| nsl_tensor_cat(list(&[p[0], p[1]]), 1)),
            grad_case!("stack", a_b, |c, p| nsl_tensor_stack(list(&[p[0], p[1]]), 0)),
            grad_case!("rotate_half", one_a, |c, p| nsl_tensor_rotate_half(p[0])),
            grad_case!(
                "embedding",
                |c| vec![c.a()],
                |c, p| nsl_tensor_embedding_lookup(p[0], c.index(&[2, 2], &[0.0, 2.0, 1.0, 2.0]))
            ),
            grad_case!(
                "layernorm",
                |c| vec![c.a(), c.random(&[4], 18, 0.5, 1.5), c.random(&[4], 19, -0.5, 0.5)],
                |c, p| nsl_tensor_layernorm(p[0], p[1], p[2], 1e-5)
            ),
            grad_case!(
                "rmsnorm",
                |c| vec![c.a(), c.random(&[4], 18, 0.5, 1.5)],
                |c, p| nsl_tensor_rmsnorm(p[0], p[1], 1e-5)
            ),
            grad_case!("dropout", one_a, |c, p| {
                nsl_manual_seed(5);
                nsl_tensor_dropout(p[0], 0.3, 1)
            }),
            grad_case!("bias_add", |c| vec![c.a(), c.random(&[4], 20, -1.0, 1.0)], |c, p| {
                nsl_tensor_bias_add(p[0], p[1])
            }),
            grad_case!(
                "conv2d",
                |c| vec![
                    c.random(&[2, 2, 4, 4], 21, -1.0, 1.0),
                    c.random(&[3, 2, 3, 3], 22, -1.0, 1.0),
                    c.random(&[3], 23, -1.0, 1.0),
                ],
                |c, p| nsl_tensor_conv2d(p[0], p[1], p[2], 1, 1, 1, 1)
            ),
            grad_case!("maxpool2d", image, |c, p| nsl_tensor_maxpool2d(p[0], 2, 2, 2, 0)),
            grad_case!(
                "layernorm_f32_params",
                |c| vec![c.a(), c.index(&[4], &[0.5, 0.75, 1.1, 1.5]), c.index(&[4], &[-0.3, 0.1, 0.0, 0.4])],
                |c, p| nsl_tensor_layernorm(p[0], p[1], p[2], 1e-5)
            ),
            grad_case!(
                "rmsnorm_f32_params",
                |c| vec![c.a(), c.index(&[4], &[0.5, 0.75, 1.1, 1.5])],
                |c, p| nsl_tensor_rmsnorm(p[0], p[1], 1e-5)
            ),
            grad_case!("widen_and_cast_back", a_b, |c, p| {
                let wide = nsl_tensor_half_to_f32(p[0]);
                let square = nsl_tensor_mul(wide, wide, 0);
                nsl_tensor_add(nsl_tensor_cast_like(square, p[1]), p[1], 0)
            }),
            grad_case!("cast_round_trip", a_b, |c, p| {
                let wide = nsl_tensor_to_dtype(p[0], F32);
                let square = nsl_tensor_mul(wide, wide, 0);
                nsl_tensor_add(nsl_tensor_to_dtype(square, c.run), p[1], 0)
            }),
            grad_case!("layernorm", |c| vec![
                c.a(),
                c.random(&[4], 18, 0.5, 1.5),
                c.random(&[4], 19, -0.5, 0.5)
            ], |c, p| nsl_tensor_layernorm(p[0], p[1], p[2], 1e-5)),
            grad_case!("rmsnorm", |c| vec![c.a(), c.random(&[4], 18, 0.5, 1.5)], |c, p| {
                nsl_tensor_rmsnorm(p[0], p[1], 1e-5)
            }),
            grad_case!("conv2d", |c| vec![
                c.random(&[2, 2, 4, 4], 21, -1.0, 1.0),
                c.random(&[3, 2, 3, 3], 22, -1.0, 1.0),
                c.random(&[3], 23, -1.0, 1.0)
            ], |c, p| nsl_tensor_conv2d(p[0], p[1], p[2], 1, 1, 1, 1)),
            grad_case!("embedding_lookup", one_a, |c, p| nsl_tensor_embedding_lookup(
                p[0],
                c.index(&[2, 2], &[0.0, 2.0, 1.0, 2.0])
            )),
            // The second write replaces its element: no gradient comes back
            // through it.
            grad_case!("index_write", a_b, |c, p| {
                let y = nsl_tensor_mul(p[0], p[1], 0);
                nsl_tensor_set(y, list(&[0, 1]), 1.1);
                nsl_tensor_set_compound(y, list(&[1, 2]), 0.3, 1.0);
                y
            }),
            // A parameter the loss does not use gets zeros of its dtype.
            grad_case!("unused_parameter", a_b, |c, p| nsl_tensor_neg(p[0], 0)),
            // A chain: what flows between the two ops is not rounded twice.
            grad_case!("chain", a_b, |c, p| nsl_tensor_softmax(
                nsl_tensor_gelu(nsl_tensor_matmul(nsl_tensor_transpose(p[0], 0, 1), p[1], 0)),
                1
            )),
            // The same parameter read many times: the parts of its gradient
            // are added up in f32. 0.3 * 4000 is past what f16 or bf16 can
            // count in steps.
            grad_case!("many_uses", |c| vec![c.tensor(&[2], &[1.0, -1.0])], |c, p| {
                let mut y = p[0];
                for _ in 0..600 {
                    y = nsl_tensor_add(y, p[0], 0);
                }
                y
            }),
        ]
    }
}

// === Running and comparing ===

fn close(got: f64, want: f64, allowed: f64) -> bool {
    got == want || (got.is_nan() && want.is_nan()) || (got - want).abs() <= allowed
}

fn run_forward(case: &Case, half: i64) -> Vec<String> {
    let reference = (case.run)(&Ctx { half, run: F32 });
    let actual = (case.run)(&Ctx { half, run: half });
    assert_eq!(reference.len(), actual.len());
    let eps = epsilon(half);
    let mut problems = Vec::new();
    for (k, (w, g)) in reference.iter().zip(&actual).enumerate() {
        match (w, g) {
            (T(w), T(g)) | (Index(w), Index(g)) => {
                let index = matches!(reference[k], Index(_));
                let (wv, gv) = (view(*w), view(*g));
                let dtype = if index || i64::from(wv.dtype) != F32 {
                    i64::from(wv.dtype)
                } else {
                    half
                };
                if i64::from(gv.dtype) != dtype {
                    problems.push(format!("output {k}: dtype {}, expected {dtype}", gv.dtype));
                    continue;
                }
                if shape_of(*w) != shape_of(*g) {
                    problems.push(format!(
                        "output {k}: shape {:?}, expected {:?}",
                        shape_of(*g),
                        shape_of(*w)
                    ));
                    continue;
                }
                for (i, (want, got)) in values(*w).into_iter().zip(values(*g)).enumerate() {
                    let want = if index { want } else { rounded(want, half) };
                    let allowed = if index { 0.0 } else { eps * want.abs().max(1e-3) };
                    if !close(got, want, allowed) {
                        problems.push(format!("output {k}[{i}]: {got}, expected {want}"));
                        break;
                    }
                }
            }
            (Number(want), Number(got)) => {
                if !close(*got, *want, eps * want.abs().max(1e-3)) {
                    problems.push(format!("output {k}: {got}, expected {want}"));
                }
            }
            (Text(want), Text(got)) => {
                let strip = |s: &str| s.split("dtype").next().unwrap_or("").to_string();
                if strip(want) != strip(got) {
                    problems.push(format!("output {k}: {got:?}, expected {want:?}"));
                }
            }
            _ => panic!("the two runs returned different kinds"),
        }
    }
    problems
}

fn gradients(case: &GradCase, ctx: &Ctx) -> (Vec<i64>, Vec<i64>) {
    let params = (case.params)(ctx);
    let params_list = list(&params);
    unsafe {
        nsl_tape_start(params_list);
        let loss = (case.loss)(ctx, &params);
        let grads = nsl_tape_backward(loss, params_list);
        nsl_tape_stop();
        let grads = (0..params.len() as i64).map(|i| nsl_list_get(grads, i)).collect();
        (params, grads)
    }
}

fn run_backward(case: &GradCase, half: i64) -> Vec<String> {
    let (_, reference) = gradients(case, &Ctx { half, run: F32 });
    let (params, actual) = gradients(case, &Ctx { half, run: half });
    let eps = epsilon(half);
    let mut problems = Vec::new();
    for (k, (&w, &g)) in reference.iter().zip(&actual).enumerate() {
        if view(g).dtype != view(params[k]).dtype {
            problems.push(format!(
                "gradient {k}: dtype {}, expected the parameter's {}",
                view(g).dtype,
                view(params[k]).dtype
            ));
            continue;
        }
        if shape_of(w) != shape_of(g) {
            problems.push(format!("gradient {k}: shape {:?}, expected {:?}", shape_of(g), shape_of(w)));
            continue;
        }
        // The reference does not round the values between ops, and the half
        // run does: allow a few units of the largest element.
        let scale = values(w).iter().fold(1e-3f64, |m, x| m.max(x.abs()));
        for (i, (want, got)) in values(w).into_iter().zip(values(g)).enumerate() {
            let want = rounded(want, half);
            if !close(got, want, 4.0 * eps * scale) {
                problems.push(format!("gradient {k}[{i}]: {got}, expected {want}"));
                break;
            }
        }
    }
    problems
}

/// Child entry point: `NSL_HALF_CASE` is `fwd:<name>:<dtype>` or
/// `grad:<name>:<dtype>`. Does nothing otherwise.
#[test]
fn zz_half_case_child() {
    let Ok(spec) = std::env::var("NSL_HALF_CASE") else {
        return;
    };
    let mut parts = spec.split(':');
    let (kind, name, dtype) = (parts.next(), parts.next(), parts.next());
    let dtype: i64 = dtype.and_then(|d| d.parse().ok()).expect("dtype");
    let problems = match kind {
        Some("fwd") => {
            let case = cases().into_iter().find(|c| Some(c.name) == name).expect("case");
            run_forward(&case, dtype)
        }
        _ => {
            let case = grad_cases().into_iter().find(|c| Some(c.name) == name).expect("case");
            run_backward(&case, dtype)
        }
    };
    for p in &problems {
        println!("MISMATCH {p}");
    }
    assert!(problems.is_empty(), "mismatch");
}

/// Run each named case in a child for fp16 and bf16, and report every failure.
fn sweep(kind: &str, names: &[&str]) {
    let exe = std::env::current_exe().expect("own path");
    let mut failures = Vec::new();
    for &name in names {
        for (dtype, tag) in [(FP16, "fp16"), (BF16, "bf16")] {
            let out = std::process::Command::new(&exe)
                .args(["half_precision_ops::zz_half_case_child", "--exact", "--nocapture", "--test-threads=1"])
                .env("NSL_HALF_CASE", format!("{kind}:{name}:{dtype}"))
                .output()
                .expect("spawn child");
            if out.status.success() {
                continue;
            }
            let both = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let why = both
                .lines()
                .find(|l| {
                    l.starts_with("MISMATCH")
                        || l.starts_with("nsl")
                        || l.starts_with("[nsl]")
                        || l.contains("called on non-")
                        || l.contains("panicked")
                })
                .unwrap_or("(no message)")
                .to_string();
            // A panic's message is on the line after the location.
            let why = match both.lines().skip_while(|l| !l.contains("panicked")).nth(1) {
                Some(next) if why.contains("panicked") => next.to_string(),
                _ => why,
            };
            failures.push(format!("{name} {tag}: {why}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} {kind} runs failed:\n{}",
        failures.len(),
        2 * names.len(),
        failures.join("\n")
    );
}

#[test]
fn every_op_on_half_matches_f32_rounded_once() {
    let names: Vec<&str> = cases().iter().map(|c| c.name).collect();
    sweep("fwd", &names);
}

#[test]
fn every_gradient_on_half_matches_f32() {
    let names: Vec<&str> = grad_cases().iter().map(|c| c.name).collect();
    sweep("grad", &names);
}

/// Runtime functions on tensors that have no case above, each with the reason.
const EXEMPT: &[(&str, &[&str])] = &[
    (
        "takes no tensor: a creation builtin makes f32 or f64, which the checker enforces",
        &[
            "nsl_tensor_zeros",
            "nsl_tensor_ones",
            "nsl_tensor_rand",
            "nsl_tensor_randn",
            "nsl_tensor_zeros_dtype",
            "nsl_tensor_ones_dtype",
            "nsl_tensor_rand_dtype",
            "nsl_tensor_randn_dtype",
            "nsl_tensor_full_dtype",
            "nsl_tensor_arange_dtype",
            "nsl_tensor_full",
            "nsl_tensor_arange",
            "nsl_tensor_eye",
            "nsl_tensor_linspace",
            "nsl_tensor_from_values",
            "nsl_tensor_from_list",
            "nsl_tensor_randint",
            "nsl_tensor_randperm",
            "nsl_tensor_causal_mask",
            "nsl_tensor_zeros_on",
            "nsl_tensor_zeros_f16_on",
            "nsl_tensor_from_static",
        ],
    ),
    (
        "reads or writes no element: shape, dtype, reference count or raw bytes",
        &[
            "nsl_tensor_to_device",
            "nsl_tensor_to_device_like",
            "nsl_tensor_from_slab",
            "nsl_tensor_shape",
            "nsl_tensor_shape_dim",
            "nsl_tensor_assert_dim",
            "nsl_tensor_assert_dim_bound",
            "nsl_tensor_ndim",
            "nsl_tensor_dim_or_zero",
            "nsl_tensor_len",
            "nsl_tensor_get_dtype",
            "nsl_tensor_resolve_dim",
            "nsl_tensor_free",
            "nsl_tensor_free_if_valid",
            "nsl_tensor_free_transient",
            "nsl_tensor_retain",
            "nsl_tensor_retain_if_sole",
            "nsl_tensor_slot_hold",
            "nsl_tensor_lend_uncounted",
            "nsl_value_retain",
            "nsl_value_handle",
            "nsl_tensor_data_ptr",
            "nsl_tensor_copy_data_async",
            "nsl_offload_drain",
        ],
    ),
    (
        "prints the string nsl_tensor_to_str returns, which is swept",
        &["nsl_tensor_print"],
    ),
    (
        "the conversion itself: every case builds its operands with it (tests/storage_dtype_casts.rs)",
        &[
            "nsl_tensor_cast",
            "nsl_tensor_cast_into",
            "nsl_tensor_zeros_like_dtype",
            "nsl_tensor_zeros_like_host_dtype",
            "nsl_tensor_cast_to_host_into",
            "nsl_tensor_cast_from_host",
            "nsl_tensor_to_bf16",
            "nsl_tensor_to_fp16",
            "nsl_tensor_to_f32",
            "nsl_tensor_to_dtype",
            "nsl_ccr_compress_bf16",
        ],
    ),
    (
        "the compiler's bf16 storage plan and GPU GEMM entry points, which take f32 and bf16 only and \
         state their output dtype; the tape never records them",
        &[
            "nsl_tensor_binary_dt",
            "nsl_tensor_unary_dt",
            "nsl_tensor_rotate_half_dt",
            "nsl_tensor_rmsnorm_dt",
            "nsl_tensor_matmul_dt",
            "nsl_tensor_matmul_mx",
            "nsl_tensor_matmul_mx_h",
            "nsl_tensor_matmul_acc_mx_h",
            "nsl_tensor_matmul_pdt",
            "nsl_tensor_matmul_acc",
            "nsl_tensor_wgrad_accum_mx",
            "nsl_tensor_wgrad_accum_mx_h",
            "nsl_tensor_reduce_to_shape_dt",
            "nsl_tensor_swiglu_dt",
            "nsl_tensor_swiglu_up_backward_dt",
            "nsl_tensor_swiglu_backward_dt",
            "nsl_tensor_swiglu_backward_recompute_dt",
            "nsl_tensor_swiglu_gate_backward_dt",
            "nsl_tensor_rope_dt",
            "nsl_tensor_rope_backward_dt",
            "nsl_tensor_dropout_key_dt",
            "nsl_tensor_dropout_apply_dt",
            "nsl_tensor_dropout_bwd_dt",
            "nsl_storage_dt_fallback_count",
            "nsl_mx_operand_new",
            "nsl_mx_operand_free",
            "nsl_set_gemm_dtype",
            "nsl_set_activation_storage",
        ],
    ),
    (
        "GPU kernels only (no CPU implementation for any dtype)",
        &[
            "nsl_fused_ew_chain",
            "nsl_adapter_fused_lora_matmul",
            "nsl_adapter_fused_ia3_matmul",
            "nsl_adapter_fused_gatedlora_matmul",
            "nsl_wrga_register_fused_ptx",
            "nsl_flash_attention",
            "nsl_flash_attention_backward",
            "nsl_flash_attention_csha",
            "nsl_flash_attention_csha_with_saves",
            "nsl_flash_attention_csha_backward",
            "nsl_csha_alloc_backward_activations_into",
            "nsl_csha_free_backward_activations_from",
            "nsl_sdpa_fused_forward",
            "nsl_sdpa_fused_launch_count",
            "nsl_sdpa_expand_kv",
            "nsl_sdpa_require_equal_kv_heads",
            "nsl_packed_batch_align_device",
        ],
    ),
    (
        "@fuse: the codegen's fused kernels read f32 and f64 operands only and fall back to the ops \
         above for any other dtype (tests/fused_ew_fallback.rs)",
        &["nsl_fused_elementwise_1", "nsl_fused_elementwise_2"],
    ),
    (
        "custom (BYOD) dtype packing, which already widens f16 and bf16; unpacking takes packed data",
        &["nsl_tensor_to_custom_dtype", "nsl_tensor_from_custom_dtype"],
    ),
    (
        "int8 blockwise quantization is f32-only by contract (it refuses f64 too) and has no NSL syntax",
        &["nsl_tensor_quant_int8_blockwise", "nsl_tensor_dequant_int8_blockwise"],
    ),
    (
        "QAT fake-quantization forward/STE-backward operates on f32/f64 weights and activations \
         (covered by quant_kir_exec_gate and qat_fake_quant_gate)",
        &["nsl_tensor_fake_quant", "nsl_tensor_fake_quant_backward"],
    ),
    (
        "process settings and bookkeeping, no tensor operand",
        &[
            "nsl_set_deterministic",
            "nsl_rng_seed",
            "nsl_manual_seed",
            "nsl_set_matmul_config",
            "nsl_set_inplace_suppressed",
            "nsl_packing_metadata_set",
            "nsl_packing_metadata_get_segment_ids",
            "nsl_packing_metadata_get_doc_starts",
            "nsl_pca_packing_mismatch_check",
            "nsl_packed_mask_from_segment_ids",
            "nsl_tensor_prefetch",
        ],
    ),
];

/// Every `tensor` and `abi_tensor` row of the ABI table (and every
/// `nsl_tensor_*` symbol elsewhere) has a case above or an entry in [`EXEMPT`].
#[test]
fn every_tensor_function_is_swept_or_exempt() {
    let swept: std::collections::BTreeSet<&str> =
        cases().iter().flat_map(|c| c.covers.iter().copied()).collect();
    let exempt: std::collections::BTreeSet<&str> =
        EXEMPT.iter().flat_map(|(_, names)| names.iter().copied()).collect();
    let rows: std::collections::BTreeSet<&str> = nsl_abi::RUNTIME_ABI.iter().map(|r| r.name).collect();
    let unclassified: Vec<&str> = nsl_abi::RUNTIME_ABI
        .iter()
        .filter(|r| {
            r.group == "tensor" || r.group == "abi_tensor" || r.name.starts_with("nsl_tensor_")
        })
        .map(|r| r.name)
        .filter(|n| !swept.contains(n) && !exempt.contains(n))
        .collect();
    assert!(
        unclassified.is_empty(),
        "tensor functions with no fp16/bf16 case and no stated exemption: {unclassified:#?}"
    );
    let stale: Vec<&&str> = exempt.iter().filter(|n| !rows.contains(**n)).collect();
    assert!(stale.is_empty(), "exempted functions that are not in the ABI table: {stale:?}");
    let both: Vec<&&str> = exempt.iter().filter(|n| swept.contains(**n)).collect();
    assert!(both.is_empty(), "exempted functions that do have a case: {both:?}");
}
