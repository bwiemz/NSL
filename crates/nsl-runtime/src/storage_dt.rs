//! dtype-explicit elementwise ops for bf16 activation storage.
//!
//! Under a train block's `precision="bf16"` the compiler decides each value's
//! storage dtype (f32 or bf16) and lowers the ops that read or write a bf16
//! value to these entry points, naming the output dtype explicitly. Each
//! operand may be f32 or bf16 independently; arithmetic is f32 and a bf16
//! result is rounded once, to nearest even, when stored.
//!
//! This is not implicit promotion. The language still refuses an op on two
//! known, different dtypes, and the ordinary entry points (`nsl_tensor_mul`,
//! ...) still refuse mixed operands (`require_same_dtype`). These exist for
//! the compiler's own storage plan, which states every output dtype.
//!
//! **Fast path:** every operand GPU-resident on one device, contiguous, and
//! (for two or more operands) one shape; then one storage-generic KIR kernel
//! (`crate::cuda::storage_kernels`). **Anything else** — a host tensor, a
//! strided view, a broadcast — widens the bf16 operands to f32, runs the f32
//! op, and narrows the result if a bf16 output was asked for. That is the
//! same value the fast path computes for an elementwise op (the f32 op rounds
//! to f32, the narrowing rounds once more to bf16, as the kernel's store
//! does), so it is a slow path, not a different arithmetic; it is counted
//! ([`nsl_storage_dt_fallback_count`]) and announced once.
//!
//! None of these records on the autodiff tape. A source-AD train step does
//! not record, and a call while the tape is recording is refused rather than
//! left out of the gradient silently.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use nsl_abi::wire::dt_op;

use crate::tensor::{NslTensor, DTYPE_BF16, DTYPE_F32};

static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static ANNOUNCED: AtomicBool = AtomicBool::new(false);

/// How many dtype-explicit calls took the widen/compute/narrow path instead
/// of a storage-generic kernel.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_storage_dt_fallback_count() -> i64 {
    FALLBACKS.load(Ordering::Relaxed) as i64
}

/// The program's activation storage, as `main` declared it (a train block's
/// `precision="bf16"`); f32 unless declared.
static ACTIVATION_STORAGE: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(DTYPE_F32);

/// True when `train precision="bf16"` activated BF16 activation storage.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn bf16_activations_active() -> bool {
    ACTIVATION_STORAGE.load(Ordering::Relaxed) == DTYPE_BF16
}

/// Declare the program's activation storage. Compiled `main` calls it, beside
/// the matmul configuration, only for a `precision="bf16"` program, and the
/// banner it prints is what a harness checks to know the arm it measured
/// really stored activations bf16.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_set_activation_storage(dtype: i64) {
    let tag = out_tag("nsl_set_activation_storage", dtype);
    ACTIVATION_STORAGE.store(tag, Ordering::Relaxed);
    if tag == DTYPE_BF16 {
        crate::nsl_log!(
            INFO,
            "nsl-matmul",
            "[nsl-matmul] activation storage: bf16 (train precision=\"bf16\": the planned activations \
             and activation gradients are stored bf16, each rounded once from f32 arithmetic; \
             parameters, their gradients, the optimizer state and the residual stream stay f32)"
        );
    }
}

/// Declared projection-GEMM operand format (`nsl_abi::wire::gemm_dtype`).
static DECLARED_GEMM_DTYPE: std::sync::atomic::AtomicI64 =
    std::sync::atomic::AtomicI64::new(nsl_abi::wire::gemm_dtype::BF16);

/// Declare the program's projection-GEMM operand format
/// (`nsl_abi::wire::gemm_dtype`). Compiled `main` calls it, beside the
/// matmul configuration, for any program whose train blocks run their
/// projection GEMMs in FP8, MXFP8, or NVFP4.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_set_gemm_dtype(code: i64) {
    use nsl_abi::wire::gemm_dtype as wire;
    match code {
        wire::BF16 => DECLARED_GEMM_DTYPE.store(wire::BF16, Ordering::Relaxed),
        wire::MXFP8 => {
            DECLARED_GEMM_DTYPE.store(wire::MXFP8, Ordering::Relaxed);
            crate::nsl_log!(
                INFO,
                "nsl-matmul",
                "[nsl-matmul] projection GEMMs: MXFP8 (train gemm_dtype=\"mxfp8\": every GEMM that reads a \
                 weight matrix, forward, input and weight gradient, multiplies E4M3 operands with a UE8M0 \
                 scale per 32 elements along K and accumulates f32; the LM head and attention stay bf16)"
            );
        }
        wire::FP8 => {
            DECLARED_GEMM_DTYPE.store(wire::FP8, Ordering::Relaxed);
            crate::nsl_log!(
                INFO,
                "nsl-matmul",
                "[nsl-matmul] projection GEMMs: FP8 (train gemm_dtype=\"fp8\": Ada/Hopper/Blackwell E4M3/E5M2 \
                 operands with per-tensor or rowwise f32 scales and f32 accumulation)"
            );
        }
        wire::NVFP4 => {
            DECLARED_GEMM_DTYPE.store(wire::NVFP4, Ordering::Relaxed);
            crate::nsl_log!(
                INFO,
                "nsl-matmul",
                "[nsl-matmul] projection GEMMs: NVFP4 (train gemm_dtype=\"nvfp4\": Blackwell E2M1 operands with \
                 block-16 UE4M3 scales + f32 tensor scale and f32 accumulation)"
            );
        }
        _ => crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!("nsl_set_gemm_dtype: unknown GEMM operand format {code}"),
        ),
    }
}

/// The declared GEMM operand format (`wire::gemm_dtype::{BF16, MXFP8, FP8, NVFP4}`).
#[cfg(feature = "cuda")]
pub(crate) fn declared_gemm_dtype() -> i64 {
    DECLARED_GEMM_DTYPE.load(Ordering::Relaxed)
}

/// Whether `main` declared MXFP8 projection GEMMs (read by `cuda::mx_route`).
#[cfg(feature = "cuda")]
pub(crate) fn mxfp8_declared() -> bool {
    declared_gemm_dtype() == nsl_abi::wire::gemm_dtype::MXFP8
}

pub(crate) fn refuse_tape(op: &str) {
    if crate::autodiff::is_recording() {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "{op}: a bf16-storage op was called while the autodiff tape is recording. \
                 These ops are emitted only for source-AD train steps (precision=\"bf16\" \
                 requires --source-ad) and do not record themselves; under the tape the \
                 gradient through this op would be lost"
            ),
        );
    }
}

/// The dtype tag an `out_dtype` argument names. Only f32 and bf16.
fn out_tag(op: &str, out_dtype: i64) -> u16 {
    match u16::try_from(out_dtype) {
        Ok(DTYPE_F32) => DTYPE_F32,
        Ok(DTYPE_BF16) => DTYPE_BF16,
        _ => crate::fatal::die(
            crate::fatal::Fatal::UnsupportedDtype,
            &format!("{op}: output dtype {out_dtype} is not a storage dtype (f32 = 1, bf16 = 3)"),
        ),
    }
}

fn check_operand(op: &str, ptr: i64) -> &'static NslTensor {
    let t = NslTensor::from_ptr_ref(ptr);
    if t.dtype != DTYPE_F32 && t.dtype != DTYPE_BF16 {
        crate::fatal::die(
            crate::fatal::Fatal::UnsupportedDtype,
            &format!("{op}: operand dtype {} is not a storage dtype (f32 = 1, bf16 = 3)", t.dtype),
        );
    }
    t
}

/// Whether `ts` can take the storage-generic kernel: one device, all on it,
/// contiguous, non-empty, one shape.
#[cfg(feature = "cuda")]
fn fast_path(ts: &[&NslTensor]) -> bool {
    let first = ts[0];
    first.device > 0
        && first.len > 0
        && first.len < (1i64 << 31)
        && ts.iter().all(|t| t.device == first.device && t.is_contiguous() && t.shape_eq(first))
}

pub(crate) fn announce_fallback(op: &str) {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
    if !ANNOUNCED.swap(true, Ordering::Relaxed) {
        crate::nsl_log!(
            WARN,
            "bf16-storage",
            "{op}: an operand is on the host, strided or broadcast, so this bf16-storage op \
             widens to f32, computes and narrows (same values, slower). Further fallbacks are \
             counted, not printed (nsl_storage_dt_fallback_count)"
        );
    }
}

/// An owned f32 reference to `ptr`'s values: `ptr` itself (refcount bumped)
/// when it is f32, else a widened copy. Free it with `nsl_tensor_free`.
fn widened(ptr: i64) -> i64 {
    let t = NslTensor::from_ptr_ref(ptr);
    if t.dtype == DTYPE_F32 {
        t.refcount.fetch_add(1, Ordering::SeqCst);
        return ptr;
    }
    #[cfg(feature = "cuda")]
    if t.device > 0 && !t.is_contiguous() && let Some(w) = widened_dense_view(t) {
        return w;
    }
    crate::tensor::precision_cast::convert_untaped(ptr, DTYPE_F32)
}

/// A strided bf16 GPU view whose elements are exactly the `len` contiguous
/// elements from its data pointer, in some order (a transpose or other
/// permutation of a contiguous tensor; the weight-gradient GEMM's `x^T`):
/// widen that block and give the f32 copy the same shape and strides. The
/// generic path would make the view contiguous first, which the GPU's f32
/// strided copy refuses for a 2-byte element.
#[cfg(feature = "cuda")]
fn widened_dense_view(t: &NslTensor) -> Option<i64> {
    let nd = t.ndim as usize;
    if nd == 0 || t.len <= 0 {
        return None;
    }
    let shape: Vec<i64> = (0..nd).map(|i| unsafe { *t.shape.add(i) }).collect();
    let strides: Vec<i64> = (0..nd).map(|i| unsafe { *t.strides.add(i) }).collect();
    // Dense: ordered by stride (size-1 dims carry no stride information),
    // each stride is the product of the sizes of the dims inside it.
    let mut dims: Vec<usize> = (0..nd).filter(|&i| shape[i] != 1).collect();
    dims.sort_by_key(|&i| strides[i]);
    let mut expect = 1i64;
    for &i in &dims {
        if strides[i] != expect {
            return None;
        }
        expect *= shape[i];
    }
    if expect != t.len {
        return None;
    }
    let n = t.len as usize;
    crate::cuda::inner::set_oom_context("storage_dt widen");
    let buf = crate::cuda::inner::alloc_managed(n * 4);
    crate::cuda::gpu_cast_raw_bf16_to_f32(t.data as u64, buf as u64, n);
    let sh = crate::memory::checked_alloc(nd * std::mem::size_of::<i64>()) as *mut i64;
    let st = crate::memory::checked_alloc(nd * std::mem::size_of::<i64>()) as *mut i64;
    for i in 0..nd {
        unsafe {
            *sh.add(i) = shape[i];
            *st.add(i) = strides[i];
        }
    }
    let out = Box::new(NslTensor::new(buf, sh, st, nd as i64, t.len, t.device, DTYPE_F32, 1, 0));
    Some(Box::into_raw(out) as i64)
}

/// `r` (owned, f32) in `tag`: `r` itself, or a narrowed copy (and `r` freed).
fn narrowed(r: i64, tag: u16) -> i64 {
    if tag == DTYPE_F32 {
        return r;
    }
    let n = crate::tensor::precision_cast::convert_untaped(r, tag);
    crate::tensor::nsl_tensor_free(r);
    n
}

/// `a op b` with the output in `out_dtype`; `op` is an `nsl_abi::wire::dt_op`
/// binary code (`ADD`, `SUB`, `MUL`, `DIV`).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_binary_dt(op: i64, a: i64, b: i64, out_dtype: i64) -> i64 {
    const NAME: &str = "nsl_tensor_binary_dt";
    refuse_tape(NAME);
    let tag = out_tag(NAME, out_dtype);
    let (ta, tb) = (check_operand(NAME, a), check_operand(NAME, b));
    let kop = match op {
        dt_op::ADD => nsl_kir::kernels::elementwise::BinaryOp::Add,
        dt_op::SUB => nsl_kir::kernels::elementwise::BinaryOp::Sub,
        dt_op::MUL => nsl_kir::kernels::elementwise::BinaryOp::Mul,
        dt_op::DIV => nsl_kir::kernels::elementwise::BinaryOp::Div,
        other => crate::fatal::die(crate::fatal::Fatal::Unsupported, &format!("{NAME}: unknown binary op code {other}")),
    };
    #[cfg(feature = "cuda")]
    if fast_path(&[ta, tb]) {
        return crate::cuda::storage_kernels::binary(kop, a, b, storage(tag));
    }
    let _ = (ta, tb, kop);
    announce_fallback(NAME);
    let (wa, wb) = (widened(a), widened(b));
    let r = match op {
        dt_op::ADD => crate::tensor::arithmetic::nsl_tensor_add(wa, wb, 0),
        dt_op::SUB => crate::tensor::arithmetic::nsl_tensor_sub(wa, wb, 0),
        dt_op::MUL => crate::tensor::arithmetic::nsl_tensor_mul(wa, wb, 0),
        _ => crate::tensor::arithmetic::nsl_tensor_div(wa, wb, 0),
    };
    crate::tensor::nsl_tensor_free(wa);
    crate::tensor::nsl_tensor_free(wb);
    narrowed(r, tag)
}

/// `f(a)` with the output in `out_dtype`; `op` is an `nsl_abi::wire::dt_op`
/// unary code.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_unary_dt(op: i64, a: i64, out_dtype: i64) -> i64 {
    const NAME: &str = "nsl_tensor_unary_dt";
    refuse_tape(NAME);
    let tag = out_tag(NAME, out_dtype);
    let ta = check_operand(NAME, a);
    use nsl_kir::kernels::elementwise::UnaryOp as U;
    let (kop, f32_op): (U, extern "C" fn(i64) -> i64) = match op {
        dt_op::NEG => (U::Neg, crate::tensor::arithmetic::nsl_tensor_neg),
        dt_op::RELU => (U::Relu, crate::tensor::activation::nsl_tensor_relu),
        dt_op::EXP => (U::Exp, crate::tensor::activation::nsl_tensor_exp),
        dt_op::LOG => (U::Log, crate::tensor::activation::nsl_tensor_log),
        dt_op::SQRT => (U::Sqrt, crate::tensor::activation::nsl_tensor_sqrt),
        dt_op::ABS => (U::Abs, crate::tensor::activation::nsl_tensor_abs),
        dt_op::SIGMOID => (U::Sigmoid, crate::tensor::activation::nsl_tensor_sigmoid),
        dt_op::SILU => (U::Silu, crate::tensor::activation::nsl_tensor_silu),
        dt_op::SIN => (U::Sin, crate::tensor::trig::nsl_tensor_sin),
        dt_op::COS => (U::Cos, crate::tensor::trig::nsl_tensor_cos),
        other => crate::fatal::die(crate::fatal::Fatal::Unsupported, &format!("{NAME}: unknown unary op code {other}")),
    };
    #[cfg(feature = "cuda")]
    if fast_path(&[ta]) {
        return crate::cuda::storage_kernels::unary(kop, a, storage(tag));
    }
    let _ = (ta, kop);
    announce_fallback(NAME);
    let wa = widened(a);
    let r = f32_op(wa);
    crate::tensor::nsl_tensor_free(wa);
    narrowed(r, tag)
}

/// The SwiGLU gate adjoint `grad * up * silu'(input)` (source AD's
/// `nsl_tensor_swiglu_gate_backward`) with the output in `out_dtype`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_swiglu_gate_backward_dt(grad: i64, up: i64, input: i64, out_dtype: i64) -> i64 {
    const NAME: &str = "nsl_tensor_swiglu_gate_backward_dt";
    refuse_tape(NAME);
    let tag = out_tag(NAME, out_dtype);
    let ts = [check_operand(NAME, grad), check_operand(NAME, up), check_operand(NAME, input)];
    #[cfg(feature = "cuda")]
    if fast_path(&ts) {
        return crate::cuda::storage_kernels::swiglu_gate(grad, up, input, storage(tag));
    }
    let _ = ts;
    announce_fallback(NAME);
    let (wg, wu, wx) = (widened(grad), widened(up), widened(input));
    let r = crate::tensor::activation::nsl_tensor_swiglu_gate_backward(wg, wu, wx);
    for w in [wg, wu, wx] {
        crate::tensor::nsl_tensor_free(w);
    }
    narrowed(r, tag)
}

/// `rotate_half(a)` (`neg != 0`: its negation, the RoPE backward's fused
/// form) with the output in `out_dtype`. Moves and negates values, so a
/// bf16-to-bf16 call is exact.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_rotate_half_dt(a: i64, neg: i64, out_dtype: i64) -> i64 {
    const NAME: &str = "nsl_tensor_rotate_half_dt";
    refuse_tape(NAME);
    let tag = out_tag(NAME, out_dtype);
    let ta = check_operand(NAME, a);
    let last = if ta.ndim == 0 { 0 } else { unsafe { *ta.shape.add(ta.ndim as usize - 1) } };
    #[cfg(feature = "cuda")]
    if fast_path(&[ta]) && last > 0 && last % 2 == 0 {
        let op = if neg != 0 {
            nsl_kir::kernels::elementwise::RotateHalfOp::Neg
        } else {
            nsl_kir::kernels::elementwise::RotateHalfOp::Plain
        };
        return crate::cuda::storage_kernels::rotate_half(op, a, storage(tag));
    }
    let _ = last;
    announce_fallback(NAME);
    let wa = widened(a);
    let r = if neg != 0 {
        crate::tensor::shape_ops::nsl_tensor_rotate_half_neg(wa)
    } else {
        crate::tensor::shape_ops::nsl_tensor_rotate_half(wa)
    };
    crate::tensor::nsl_tensor_free(wa);
    narrowed(r, tag)
}

/// RMSNorm over the last dimension with the output in `out_dtype`: `x` f32 or
/// bf16, `gamma` f32. Statistics are f32 and a bf16 output is rounded once:
/// the norm output that bf16 activation storage hands to the GEMMs.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_rmsnorm_dt(x: i64, gamma: i64, eps: f64, out_dtype: i64) -> i64 {
    const NAME: &str = "nsl_tensor_rmsnorm_dt";
    refuse_tape(NAME);
    let tag = out_tag(NAME, out_dtype);
    let tx = check_operand(NAME, x);
    #[cfg(feature = "cuda")]
    if let Some(out) = crate::cuda::os4_route::rmsnorm_fwd(x, gamma, eps as f32, tag) {
        return out;
    }
    let tg = NslTensor::from_ptr_ref(gamma);
    let cols = if tx.ndim == 0 { 0 } else { unsafe { *tx.shape.add(tx.ndim as usize - 1) } };
    #[cfg(feature = "cuda")]
    if fast_path(&[tx])
        && tg.dtype == DTYPE_F32
        && tg.device == tx.device
        && tg.is_contiguous()
        && cols > 0
        && tg.len == cols
    {
        return crate::cuda::storage_kernels::rmsnorm(x, gamma, eps as f32, storage(tag));
    }
    let _ = (tg, cols);
    announce_fallback(NAME);
    let wx = widened(x);
    let r = crate::tensor::nsl_tensor_rmsnorm(wx, gamma, eps);
    crate::tensor::nsl_tensor_free(wx);
    narrowed(r, tag)
}

/// `a @ b` with the result stored as `out_dtype`: bf16 operands (an f32
/// operand is rounded to bf16 once: a parameter from the weight-cast cache),
/// f32 accumulation, one rounding of the output when it is bf16.
///
/// Fast path: the shapes one 2-D GEMM expresses (`b` 2-D, contiguous or a
/// transposed view; `a` contiguous with its leading dims collapsed into rows,
/// or a 2-D transposed view), on one device. Anything else widens, runs the
/// f32 `nsl_tensor_matmul` (under the BF16 math mode: bf16 operands, f32
/// output) and narrows, counted.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_matmul_dt(a: i64, b: i64, out_dtype: i64) -> i64 {
    const NAME: &str = "nsl_tensor_matmul_dt";
    refuse_tape(NAME);
    let tag = out_tag(NAME, out_dtype);
    check_operand(NAME, a);
    #[cfg(feature = "cuda")]
    if let Some(c) = crate::cuda::os4_route::matmul(a, b, tag, None) {
        return c;
    }
    check_operand(NAME, b);
    #[cfg(feature = "cuda")]
    if let Some(c) = crate::cuda::storage_gemm::matmul(a, b, tag) {
        return c;
    }
    announce_fallback(NAME);
    let (wa, wb) = (widened(a), widened(b));
    let r = crate::tensor::arithmetic::nsl_tensor_matmul(wa, wb, 0);
    crate::tensor::nsl_tensor_free(wa);
    crate::tensor::nsl_tensor_free(wb);
    narrowed(r, tag)
}

/// `a @ b` with the result stored as `out_dtype`, as an MXFP8 GEMM: both
/// operands quantized to E4M3 with one UE8M0 scale per 32 elements along K
/// (`crate::mxfp8`), f32 accumulation. Codegen calls it for a projection
/// GEMM (`b` a parameter or its last-two-axes transpose) when the program
/// asked for MXFP8 GEMMs. A shape outside the MXFP8 contract, or a device
/// without block-scaled FP8, takes [`nsl_tensor_matmul_dt`] (counted in the
/// `[mxfp8]` line of `NSL_BF16_LT_COUNTER=1`).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_matmul_mx(a: i64, b: i64, out_dtype: i64) -> i64 {
    const NAME: &str = "nsl_tensor_matmul_mx";
    refuse_tape(NAME);
    let tag = out_tag(NAME, out_dtype);
    check_operand(NAME, a);
    #[cfg(feature = "cuda")]
    if let Some(c) = crate::cuda::os4_route::matmul(a, b, tag, None) {
        return c;
    }
    check_operand(NAME, b);
    #[cfg(feature = "cuda")]
    if let Some(c) = crate::cuda::mx_route::matmul(a, b, tag, 0) {
        return c;
    }
    let _ = tag;
    nsl_tensor_matmul_dt(a, b, out_dtype)
}

/// A tensor quantized once for the several MXFP8 GEMMs of a step that read
/// it: `mask` 1 = its row-blocked operand (the activation of a forward or
/// input-gradient GEMM), 2 = its column-blocked one (an operand of a weight
/// gradient), 3 = both, from one read. Returns a handle for the `_h` entry
/// points, or `0` when the tensor or the device is outside the MXFP8
/// contract (each GEMM then quantizes for itself, as without a handle).
/// Codegen frees it with [`nsl_mx_operand_free`] after its last reader. The
/// bytes are what each GEMM would quantize itself.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_mx_operand_new(t: i64, mask: i64) -> i64 {
    #[cfg(feature = "cuda")]
    {
        crate::cuda::mx_route::shared_new(t, mask)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (t, mask);
        0
    }
}

/// Free a handle of [`nsl_mx_operand_new`]; `0` is a no-op.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_mx_operand_free(h: i64) {
    #[cfg(feature = "cuda")]
    crate::cuda::mx_route::shared_free(h);
    #[cfg(not(feature = "cuda"))]
    let _ = h;
}

/// [`nsl_tensor_matmul_mx`] with `a`'s operand read from the handle `h`
/// (`nsl_mx_operand_new`) when it holds exactly that operand.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_matmul_mx_h(a: i64, b: i64, out_dtype: i64, h: i64) -> i64 {
    const NAME: &str = "nsl_tensor_matmul_mx_h";
    refuse_tape(NAME);
    let tag = out_tag(NAME, out_dtype);
    check_operand(NAME, a);
    #[cfg(feature = "cuda")]
    if let Some(c) = crate::cuda::os4_route::matmul(a, b, tag, None) {
        return c;
    }
    check_operand(NAME, b);
    #[cfg(feature = "cuda")]
    if let Some(c) = crate::cuda::mx_route::matmul(a, b, tag, h) {
        return c;
    }
    let _ = (tag, h);
    nsl_tensor_matmul_dt(a, b, out_dtype)
}

/// [`nsl_tensor_matmul_acc`]'s route 4 (`c + a @ b` as one MXFP8 GEMM) with
/// `a`'s operand read from the handle `h` when it holds exactly that
/// operand; route 1 when the GEMM is outside the MXFP8 contract.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_matmul_acc_mx_h(a: i64, b: i64, c: i64, h: i64) -> i64 {
    const NAME: &str = "nsl_tensor_matmul_acc_mx_h";
    refuse_tape(NAME);
    check_operand(NAME, a);
    #[cfg(feature = "cuda")]
    if let Some(d) = crate::cuda::os4_route::matmul(a, b, NslTensor::from_ptr_ref(c).dtype, Some(c)) {
        ACC_FUSED.fetch_add(1, Ordering::Relaxed);
        return d;
    }
    check_operand(NAME, b);
    #[cfg(feature = "cuda")]
    if let Some(d) = crate::cuda::mx_route::matmul_acc(a, b, c, h) {
        ACC_FUSED.fetch_add(1, Ordering::Relaxed);
        return d;
    }
    let _ = h;
    nsl_tensor_matmul_acc(a, b, c, 1)
}

/// [`nsl_tensor_matmul_pdt`] calls that took f32 operands (the eager rule
/// declined bf16, or one GEMM could not express the layout): reported by the
/// parameter-storage teardown line, so a run whose large GEMMs land here is
/// visible.
pub(crate) static PDT_F32: AtomicU64 = AtomicU64::new(0);

/// `a @ b` with an f32 result, where an operand is a bf16-stored parameter
/// (`param_dtype=`, `crate::param_storage`) and the other an f32 value: a
/// GEMM the activation plan alone leaves to the eager bf16 matmul mode,
/// lowered dtype-explicitly only because the parameter is bf16. The eager
/// mode decides per shape: bf16 operands when the product is worth casting
/// both (`bf16_gate`), f32 (TF32) operands otherwise. This keeps the rule, so
/// storing a parameter bf16 changes no GEMM's arithmetic:
///
/// - worth it: `storage_gemm::matmul`, the f32 operand rounded once and the
///   parameter borrowed (the eager mode reads the cast cache's image, the
///   same bits in master mode), through the same cuBLAS call;
/// - not worth it, or a layout one GEMM cannot express: the eager f32 matmul
///   over each stored parameter's exact f32 value.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_matmul_pdt(a: i64, b: i64) -> i64 {
    const NAME: &str = "nsl_tensor_matmul_pdt";
    refuse_tape(NAME);
    let ta = check_operand(NAME, a);
    #[cfg(feature = "cuda")]
    if let Some(c) = crate::cuda::os4_route::matmul(a, b, DTYPE_F32, None) {
        return c;
    }
    let tb = check_operand(NAME, b);
    #[cfg(feature = "cuda")]
    if pdt_takes_bf16(ta, tb)
        && let Some(c) = crate::cuda::storage_gemm::matmul(a, b, DTYPE_F32)
    {
        return c;
    }
    let _ = (ta, tb);
    PDT_F32.fetch_add(1, Ordering::Relaxed);
    // A bf16 operand here is a stored parameter or a view of it, and its
    // exact f32 value is found by the data pointer it starts at. The plan
    // selects a parameter only when every reader reaches a GEMM through
    // transposes, reshapes and expands (`storage_plan::select_bf16_params`),
    // none of which moves that pointer, so an offset slice cannot get here.
    // Should one ever (a runtime copy inside a reshape, a future view op),
    // widening its bf16 image would silently drop the master's low bits:
    // refuse instead.
    let exact = |x: i64, t: &NslTensor| {
        crate::param_storage::exact_f32(x)
            .or_else(|| crate::os4_storage::exact_f32(x))
            .unwrap_or_else(|| {
            if t.dtype == DTYPE_BF16 {
                crate::fatal::die(
                    crate::fatal::Fatal::UnsupportedDtype,
                    "nsl_tensor_matmul_pdt: a bf16 operand of a parameter GEMM is not a stored parameter or a \
                     view at its start, so its exact f32 value cannot be found (param_dtype= planned this GEMM \
                     on a stored weight matrix)",
                );
            }
            widened(x)
        })
    };
    let fa = exact(a, ta);
    let fb = exact(b, tb);
    let r = crate::tensor::arithmetic::nsl_tensor_matmul(fa, fb, 0);
    crate::tensor::nsl_tensor_free(fa);
    crate::tensor::nsl_tensor_free(fb);
    r
}

/// The eager bf16 matmul mode's per-shape choice for a parameter GEMM
/// ([`nsl_tensor_matmul_pdt`]): bf16 operands when the product is worth casting both.
#[cfg(feature = "cuda")]
fn pdt_takes_bf16(ta: &NslTensor, tb: &NslTensor) -> bool {
    if ta.device == 0 || ta.ndim < 2 || tb.ndim != 2 {
        return false;
    }
    let k = unsafe { *ta.shape.add(ta.ndim as usize - 1) };
    let n = unsafe { *tb.shape.add(1) };
    k > 0
        && crate::cuda::cublas_inner::resolved_math_mode()
            == crate::cuda::cublas_inner::CublasMathMode::Bf16
        && crate::cuda::cublas_inner::bf16_gate(ta.len / k, n, k, ta.len as usize, tb.len as usize)
}

/// Whether the eager matmul (`nsl_tensor_matmul`: `sgemm_row_major_t`, the BF16 math
/// mode's `gemm_bf16_mode`) runs `a @ b` as the bf16 GEMM over round-to-nearest operand
/// images, with the layout `storage_gemm::matmul` issues (B first, the batch dims of `a`
/// collapsed into rows, a transposed 2-D operand read as `OP_T`). Then the one-GEMM
/// accumulation over `storage_gemm`'s images of the same operands runs that product.
#[cfg(feature = "cuda")]
fn eager_takes_bf16(ta: &NslTensor, tb: &NslTensor) -> bool {
    use crate::cuda::cublas_inner::{Bf16Rounding, bf16_rounding};
    ta.dtype == DTYPE_F32
        && tb.dtype == DTYPE_F32
        && bf16_rounding() == Bf16Rounding::Rne
        && !crate::cuda::graph_capture::enabled()
        && !crate::autodiff::is_recording()
        && (ta.ndim <= 2 || !crate::cuda::batch_collapse_disabled())
        && pdt_takes_bf16(ta, tb)
}

static ACC_FUSED: AtomicU64 = AtomicU64::new(0);
static ACC_DECOMPOSED: AtomicU64 = AtomicU64::new(0);

/// `(one-GEMM accumulations, decomposed ones)` of [`nsl_tensor_matmul_acc`] so far.
pub fn matmul_acc_counts() -> (u64, u64) {
    (
        ACC_FUSED.load(Ordering::Relaxed),
        ACC_DECOMPOSED.load(Ordering::Relaxed),
    )
}

/// `c + reduce_to_shape(a @ b, c)` in f32: a linear layer's input gradient added to the
/// gradient summed so far for the same value (`source_ad::fuse_dgrad_accumulate`; `c`
/// has that value's shape). `route` names the GEMM's call in the unfused program: 0
/// `nsl_tensor_matmul`, 1 `nsl_tensor_matmul_dt(.., f32)` (bf16 activation storage), 2
/// `nsl_tensor_matmul_pdt` (a bf16-stored parameter), 3 a bf16 sum (the value's
/// gradient is bf16: the unfused program's bf16 GEMM, `_dt` reduce and `_dt` add, which
/// this route replays as they were, one rounding each).
///
/// Fast path (route 1; routes 0 and 2 where the eager bf16 math mode takes bf16 operands
/// for the product): one GEMM over the same bf16 operand images with beta = 1 into a
/// fresh f32 tensor (`storage_gemm::matmul_acc`): the same plan, hence the same
/// accumulator, as the standalone product, and the epilogue's one rounding of `acc + c`
/// is the add kernel's. Otherwise the unfused program's three calls (that GEMM,
/// `nsl_tensor_reduce_to_shape` onto `c`, `nsl_tensor_add`), counted.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_matmul_acc(a: i64, b: i64, c: i64, route: i64) -> i64 {
    const NAME: &str = "nsl_tensor_matmul_acc";
    if !(0..=4).contains(&route) {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!("{NAME}: unknown GEMM route {route}"),
        );
    }
    #[cfg(feature = "cuda")]
    {
        let c_tag = NslTensor::from_ptr_ref(c).dtype;
        if let Some(d) = crate::cuda::os4_route::matmul(a, b, c_tag, Some(c)) {
            ACC_FUSED.fetch_add(1, Ordering::Relaxed);
            return d;
        }
    }
    // Route 4: route 1 as an MXFP8 GEMM (`nsl_tensor_matmul_mx`), route 1 when
    // the shape is outside the MXFP8 contract.
    #[cfg(feature = "cuda")]
    if route == 4 {
        refuse_tape(NAME);
        check_operand(NAME, a);
        check_operand(NAME, b);
        if let Some(d) = crate::cuda::mx_route::matmul_acc(a, b, c, 0) {
            ACC_FUSED.fetch_add(1, Ordering::Relaxed);
            return d;
        }
    }
    let route = if route == 4 { 1 } else { route };
    if route != 0 {
        refuse_tape(NAME);
        let (ta, tb) = (check_operand(NAME, a), check_operand(NAME, b));
        #[cfg(feature = "cuda")]
        if (route == 1 || (route == 2 && pdt_takes_bf16(ta, tb)))
            && let Some(d) = crate::cuda::storage_gemm::matmul_acc(a, b, c)
        {
            ACC_FUSED.fetch_add(1, Ordering::Relaxed);
            return d;
        }
        let _ = (ta, tb);
    } else {
        // The plain matmul's product: one GEMM where the eager bf16 mode issues it as
        // the bf16-storage GEMM (an f32 program's TF32 products decompose).
        #[cfg(feature = "cuda")]
        {
            let (ta, tb) = (NslTensor::from_ptr_ref(a), NslTensor::from_ptr_ref(b));
            if ta.device > 0
                && tb.device == ta.device
                && eager_takes_bf16(ta, tb)
                && let Some(d) = crate::cuda::storage_gemm::matmul_acc(a, b, c)
            {
                ACC_FUSED.fetch_add(1, Ordering::Relaxed);
                return d;
            }
        }
    }
    ACC_DECOMPOSED.fetch_add(1, Ordering::Relaxed);
    if route == 3 {
        let bf16 = i64::from(DTYPE_BF16);
        let g = nsl_tensor_matmul_dt(a, b, bf16);
        let r = nsl_tensor_reduce_to_shape_dt(g, c, bf16);
        let sum = nsl_tensor_binary_dt(dt_op::ADD, c, r, bf16);
        crate::tensor::nsl_tensor_free(r);
        crate::tensor::nsl_tensor_free(g);
        return sum;
    }
    let g = match route {
        0 => crate::tensor::arithmetic::nsl_tensor_matmul(a, b, 0),
        1 => nsl_tensor_matmul_dt(a, b, i64::from(DTYPE_F32)),
        _ => nsl_tensor_matmul_pdt(a, b),
    };
    let r = crate::tensor::nsl_tensor_reduce_to_shape(g, c);
    let both_f32 = NslTensor::from_ptr_ref(c).dtype == DTYPE_F32
        && NslTensor::from_ptr_ref(r).dtype == DTYPE_F32;
    let sum = if both_f32 {
        crate::tensor::arithmetic::nsl_tensor_add(c, r, 0)
    } else {
        nsl_tensor_binary_dt(dt_op::ADD, c, r, i64::from(DTYPE_F32))
    };
    crate::tensor::nsl_tensor_free(r);
    crate::tensor::nsl_tensor_free(g);
    sum
}

#[cfg(feature = "cuda")]
fn storage(tag: u16) -> nsl_kir::kernels::storage::Storage {
    if tag == DTYPE_BF16 { nsl_kir::kernels::storage::Storage::Bf16 } else { nsl_kir::kernels::storage::Storage::F32 }
}

/// `reduce_to_shape(g, like)` with the result stored as `out_dtype`: the
/// gradient of a bf16 activation summed back to its shape (grouped-query
/// attention's dK/dV over the repeated heads). The identity (same shape, same
/// dtype) returns `g` itself with a reference, as `nsl_tensor_reduce_to_shape`
/// does; otherwise `g` is widened, reduced in f32 (the deterministic f32 sum)
/// and narrowed once.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_reduce_to_shape_dt(g: i64, like: i64, out_dtype: i64) -> i64 {
    const NAME: &str = "nsl_tensor_reduce_to_shape_dt";
    refuse_tape(NAME);
    let tag = out_tag(NAME, out_dtype);
    let tg = check_operand(NAME, g);
    let tl = NslTensor::from_ptr_ref(like);
    if tg.dtype == tag && tg.shape_eq(tl) {
        tg.refcount.fetch_add(1, Ordering::SeqCst);
        return g;
    }
    let w = widened(g);
    let r = crate::tensor::ad_ops::nsl_tensor_reduce_to_shape(w, like);
    crate::tensor::nsl_tensor_free(w);
    narrowed(r, tag)
}

/// Storage-generic key dropout forward (`inp` f32/bf16, result stored as
/// `out_dtype`, returning `NslList [out, key]`). On GPU, claims the same RNG
/// dropout counter as `nsl_tensor_dropout_fwd_key` (with CUDA-graph indirect
/// `seed_ptr` when capturing) and launches `nsl_dropout_key_{f32,bf16,...}`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_dropout_key_dt(inp: i64, p: f64, out_dtype: i64) -> i64 {
    const NAME: &str = "nsl_tensor_dropout_key_dt";
    refuse_tape(NAME);
    if !(p > 0.0 && p < 1.0) {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!("{NAME}: p={p} outside (0, 1)"),
        );
    }
    let tag = out_tag(NAME, out_dtype);
    let _ti = check_operand(NAME, inp);
    #[cfg(feature = "cuda")]
    if fast_path(&[_ti]) {
        let len = _ti.len as u64;
        let raw_seed = crate::rng_state::gpu_dropout_next_seed(len);
        let (seed, seed_ptr) = if crate::cuda::graph_capture::in_region() {
            let word = crate::cuda::inner::alloc_managed(8);
            let bytes = raw_seed.to_le_bytes();
            crate::cuda::inner::memcpy_htod(word, bytes.as_ptr().cast(), bytes.len());
            (0u64, word as u64)
        } else {
            (raw_seed, 0u64)
        };
        let (out, key) =
            crate::cuda::storage_kernels::dropout_key(inp, p, seed, seed_ptr, storage(tag));
        let list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(list, out);
        crate::list::nsl_list_push(list, key);
        return list;
    }
    announce_fallback(NAME);
    let w = widened(inp);
    let list = crate::tensor::nsl_tensor_dropout_fwd_key(w, p);
    crate::tensor::nsl_tensor_free(w);
    let out_f32 = crate::list::nsl_list_get(list, 0);
    let key = crate::list::nsl_list_get(list, 1);
    crate::list::nsl_list_free(list);
    let out = narrowed(out_f32, tag);
    let res = crate::list::nsl_list_new();
    crate::list::nsl_list_push(res, out);
    crate::list::nsl_list_push(res, key);
    res
}

/// Storage-generic key dropout replay (`x`, `key`, `p`, `out_dtype`) -> `out`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_dropout_apply_dt(
    inp: i64,
    key: i64,
    p: f64,
    out_dtype: i64,
) -> i64 {
    const NAME: &str = "nsl_tensor_dropout_apply_dt";
    refuse_tape(NAME);
    if !(p > 0.0 && p < 1.0) {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!("{NAME}: p={p} outside (0, 1)"),
        );
    }
    let tag = out_tag(NAME, out_dtype);
    let _ti = check_operand(NAME, inp);
    #[cfg(feature = "cuda")]
    if fast_path(&[_ti]) && NslTensor::from_ptr_ref(key).device == _ti.device {
        return crate::cuda::storage_kernels::dropout_apply(inp, key, p, storage(tag));
    }
    announce_fallback(NAME);
    let w = widened(inp);
    let r = crate::tensor::nsl_tensor_dropout_apply(w, key, p);
    crate::tensor::nsl_tensor_free(w);
    narrowed(r, tag)
}

/// Storage-generic key dropout backward (`grad`, `key`, `p`, `out_dtype`) -> `dx`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_dropout_bwd_dt(
    grad: i64,
    key: i64,
    p: f64,
    out_dtype: i64,
) -> i64 {
    const NAME: &str = "nsl_tensor_dropout_bwd_dt";
    refuse_tape(NAME);
    if !(p > 0.0 && p < 1.0) {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!("{NAME}: p={p} outside (0, 1)"),
        );
    }
    let tag = out_tag(NAME, out_dtype);
    let _tg = check_operand(NAME, grad);
    #[cfg(feature = "cuda")]
    if fast_path(&[_tg]) && NslTensor::from_ptr_ref(key).device == _tg.device {
        return crate::cuda::storage_kernels::dropout_bwd(grad, key, p, storage(tag));
    }
    announce_fallback(NAME);
    let w = widened(grad);
    let r = crate::tensor::nsl_tensor_dropout_bwd(w, key, p);
    crate::tensor::nsl_tensor_free(w);
    narrowed(r, tag)
}

#[cfg(test)]
mod dropout_dt_host_tests {
    use super::*;

    #[test]
    fn host_bf16_dropout_key_apply_and_bwd_round_trip() {
        let f32_t = crate::cpu::create_tensor_with_shape_rs_dtype(&[16], 1);
        let t = NslTensor::from_ptr(f32_t);
        for i in 0..16 {
            unsafe { *(t.data as *mut f32).add(i) = (i as f32 + 1.0) * 0.25 };
        }
        let bf16_in = crate::tensor::precision_cast::convert_untaped(f32_t, DTYPE_BF16);
        let list = nsl_tensor_dropout_key_dt(bf16_in, 0.25, i64::from(DTYPE_BF16));
        let out = crate::list::nsl_list_get(list, 0);
        let key = crate::list::nsl_list_get(list, 1);
        crate::list::nsl_list_free(list);
        assert_eq!(NslTensor::from_ptr_ref(out).dtype, DTYPE_BF16);

        let replay = nsl_tensor_dropout_apply_dt(bf16_in, key, 0.25, i64::from(DTYPE_BF16));
        assert_eq!(NslTensor::from_ptr_ref(replay).dtype, DTYPE_BF16);
        let out_b = unsafe { std::slice::from_raw_parts(NslTensor::from_ptr_ref(out).data as *const u16, 16) };
        let rep_b = unsafe { std::slice::from_raw_parts(NslTensor::from_ptr_ref(replay).data as *const u16, 16) };
        assert_eq!(out_b, rep_b, "bf16 dropout replay must match forward bit-for-bit");

        let dx = nsl_tensor_dropout_bwd_dt(bf16_in, key, 0.25, i64::from(DTYPE_BF16));
        assert_eq!(NslTensor::from_ptr_ref(dx).dtype, DTYPE_BF16);

        for ptr in [f32_t, bf16_in, out, key, replay, dx] {
            crate::tensor::nsl_tensor_free(ptr);
        }
    }
}
