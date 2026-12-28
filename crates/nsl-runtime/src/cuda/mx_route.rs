//! MXFP8 projection GEMMs: the forward `x @ W`, the input gradient
//! `g @ W^T` (alone, or summed into an f32 gradient), and the fused weight
//! gradient `m += s · x^T g`, each with both operands quantized to E4M3 with
//! one UE8M0 scale per 32 elements along K (`crate::mxfp8`) and multiplied by
//! cublasLt with f32 accumulation.
//!
//! Codegen sends a GEMM here only when it reads a parameter (`W`, or `W`'s
//! last-two-axes transpose) and the program asked for MXFP8. Each entry point
//! returns `None` / `false` (nothing written) for a shape outside the
//! contract, counted in [`counts`], and the caller takes the bf16 path.
//!
//! cublasLt wants both operands K-major (`D = A^T B`, column-major), so in
//! the row-major terms of `storage_gemm` (`C[m, n] = A[m, k] B[k, n]` issued
//! as `C^T = B^T A^T`):
//!
//! | GEMM | cublasLt A (`n` rows of K) | cublasLt B (`m` rows of K) |
//! |---|---|---|
//! | forward, `b = W [k, n]` | `W` blocks down its columns, transposed (`ColsT`) | `x` by rows |
//! | input gradient, `b = W^T`, `W [n, k]` | `W` by rows (`Rows`) | `g` by rows |
//! | weight gradient `[d_in, d_out]`, K = tokens | `g` down its columns (`ColsT`) | `x` down its columns (`ColsT`) |
//!
//! A parameter's two images come from the weight-cast cache
//! (`bf16_cast_cache::acquire_mx`): quantized once per optimizer step per
//! direction, invalidated by everything that stales its bf16 image. Before
//! the first step (nothing registered yet) a weight is quantized into
//! scratch on every call: the same bytes, only slower.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use nsl_kir::kernels::mx_quant::scale_bytes;

use super::bf16_cast_cache::{self, MxOrient};
use crate::tensor::{DTYPE_BF16, DTYPE_F32, NslTensor};

static FWD: AtomicU64 = AtomicU64::new(0);
static DGRAD: AtomicU64 = AtomicU64::new(0);
static DGRAD_ACC: AtomicU64 = AtomicU64::new(0);
static WGRAD: AtomicU64 = AtomicU64::new(0);
static DECLINED: AtomicU64 = AtomicU64::new(0);
/// Shared operands made (`nsl_mx_operand_new`), operand reads served from
/// one, and reads handed one that did not describe their operand.
static SHARED_MADE: AtomicU64 = AtomicU64::new(0);
static SHARED_USED: AtomicU64 = AtomicU64::new(0);
static SHARED_MISSED: AtomicU64 = AtomicU64::new(0);

/// `[made, used, missed]` shared operands so far.
pub(crate) fn shared_counts() -> [u64; 3] {
    [&SHARED_MADE, &SHARED_USED, &SHARED_MISSED].map(|c| c.load(Ordering::Relaxed))
}

/// `[forward, input gradient, summed input gradient, weight gradient,
/// declined]` MXFP8 projection GEMMs so far.
pub(crate) fn counts() -> [u64; 5] {
    [&FWD, &DGRAD, &DGRAD_ACC, &WGRAD, &DECLINED].map(|c| c.load(Ordering::Relaxed))
}

fn decline<T>(v: T) -> T {
    DECLINED.fetch_add(1, Ordering::Relaxed);
    v
}

/// Operands on a device without MXFP8 (compute capability below 10.0; the
/// caller has checked they are on a device): a decline, unless
/// the program declared MXFP8 GEMMs (`nsl_set_gemm_dtype`), whose run stops
/// here rather than train bf16 under a fingerprint that records MXFP8.
fn unsupported_device<T>(v: T) -> T {
    if crate::storage_dt::mxfp8_declared() {
        let sm = super::context::current().sm_version();
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "this program runs its projection GEMMs in MXFP8 (train gemm_dtype=\"mxfp8\", or a build \
                 with NSL_MXFP8_GEMMS=1), which needs compute capability 10.0 or newer; this GPU is \
                 sm_{sm}. Build it without gemm_dtype=\"mxfp8\" (bf16 GEMMs) to train on this GPU"
            ),
        );
    }
    decline(v)
}

/// A quantized operand: scratch (freed on drop, after the GEMM is enqueued:
/// the single-stream invariant `Bf16Scratch` documents) or a borrowed weight
/// image.
struct MxOp {
    data: u64,
    scales: u64,
    owned: bool,
}

impl Drop for MxOp {
    fn drop(&mut self) {
        if self.owned {
            super::inner::free_managed(self.data as *mut c_void);
            super::inner::free_managed(self.scales as *mut c_void);
        }
    }
}

fn scratch(data_bytes: usize, scale_bytes: usize) -> MxOp {
    MxOp {
        data: super::inner::alloc_managed(data_bytes) as u64,
        scales: super::inner::alloc_managed(scale_bytes) as u64,
        owned: true,
    }
}

/// f32 or bf16 at an address the quantizers' 4-element vector loads accept
/// (16 bytes covers both): a view at an odd offset declines rather than
/// fault.
fn storage_dtype(t: &NslTensor) -> bool {
    (t.dtype == DTYPE_F32 || t.dtype == DTYPE_BF16) && (t.data as u64).is_multiple_of(16)
}

/// Quantize the contiguous `[r, c]` tensor `t` along `orient` into `into`.
fn quantize(t: &NslTensor, r: usize, c: usize, orient: MxOrient, into: &MxOp) {
    let bf16 = t.dtype == DTYPE_BF16;
    match orient {
        MxOrient::Rows => {
            super::mx_quant::quant_rows(t.data as u64, bf16, r, c, into.data, into.scales)
        }
        MxOrient::ColsT => {
            super::mx_quant::quant_cols_t(t.data as u64, bf16, r, c, into.data, into.scales)
        }
    }
}

/// Both directions of the contiguous `[r, c]` weight `w` from one read:
/// `this` along `orient`, `other` (`(data, scales)`) along the other one.
/// Byte for byte what two [`quantize`] calls write; it falls back to them
/// where the dual kernel's grid does not reach.
fn quantize_pair(
    w: &NslTensor,
    r: usize,
    c: usize,
    orient: MxOrient,
    this: &MxOp,
    other: (u64, u64),
) {
    let other = MxOp {
        data: other.0,
        scales: other.1,
        owned: false,
    };
    let tile = nsl_kir::kernels::mx_quant::MX_TILE as usize;
    if !(r.is_multiple_of(tile) && c.is_multiple_of(tile) && r / tile <= 65_535) {
        let flip = match orient {
            MxOrient::Rows => MxOrient::ColsT,
            MxOrient::ColsT => MxOrient::Rows,
        };
        quantize(w, r, c, orient, this);
        quantize(w, r, c, flip, &other);
        return;
    }
    let (rows, cols) = match orient {
        MxOrient::Rows => (this, &other),
        MxOrient::ColsT => (&other, this),
    };
    super::mx_quant::quant_both(
        w.data as u64,
        w.dtype == DTYPE_BF16,
        r,
        c,
        cols.data,
        cols.scales,
        rows.data,
        rows.scales,
    );
}

/// `(outer, k)` of the quantized operand of a `[r, c]` tensor.
fn operand_dims(r: usize, c: usize, orient: MxOrient) -> (usize, usize) {
    match orient {
        MxOrient::Rows => (r, c),
        MxOrient::ColsT => (c, r),
    }
}

/// A tensor quantized once for every MXFP8 GEMM that reads it
/// (`nsl_mx_operand_new`): the contiguous tensor viewed as `[r, c]`, `c` its
/// last dimension, with its `Rows` operand (the forward's or the input
/// gradient's activation) and/or its `ColsT` operand (the weight gradient's).
/// Codegen makes one for a value that several of a step's MXFP8 GEMMs read,
/// before the first and frees it after the last; a read is served from it
/// only when it describes the read's exact operand.
pub(crate) struct Shared {
    src: u64,
    len: i64,
    dtype: u16,
    r: usize,
    c: usize,
    rows: Option<MxOp>,
    cols: Option<MxOp>,
}

/// `mask` bits of `nsl_mx_operand_new`.
pub(crate) const SHARE_ROWS: i64 = 1;
pub(crate) const SHARE_COLS: i64 = 2;

/// The operands `mask` asks for of the tensor at `t_ptr`, quantized now (one
/// read for both when both are asked for and `NSL_MX_DUAL_QUANT` is on), as a
/// handle; `0` when the tensor or the device is outside the contract, and
/// each reader then quantizes for itself as before.
pub(crate) fn shared_new(t_ptr: i64, mask: i64) -> i64 {
    let dt = crate::storage_dt::declared_gemm_dtype();
    if dt == nsl_abi::wire::gemm_dtype::FP8 || dt == nsl_abi::wire::gemm_dtype::NVFP4 {
        return 0;
    }
    if t_ptr == 0 || !super::mx_quant::supported() {
        return 0;
    }
    let t = NslTensor::from_ptr_ref(t_ptr);
    if t.device == 0 || t.ndim < 2 || t.len <= 0 || !t.is_contiguous() || !storage_dtype(t) {
        return 0;
    }
    let c = unsafe { *t.shape.add(t.ndim as usize - 1) };
    if c <= 0 || t.len % c != 0 {
        return 0;
    }
    let (r, c) = ((t.len / c) as usize, c as usize);
    let tile = nsl_kir::kernels::mx_quant::MX_TILE as usize;
    let rows_ok = mask & SHARE_ROWS != 0
        && c.is_multiple_of(32)
        && c <= i32::MAX as usize
        && r <= i32::MAX as usize
        && u32::try_from(r * c / 4).is_ok();
    let cols_ok = mask & SHARE_COLS != 0
        && r.is_multiple_of(tile)
        && c.is_multiple_of(tile)
        && r / tile <= 65_535
        && r <= i32::MAX as usize
        && c <= i32::MAX as usize;
    if !rows_ok && !cols_ok {
        return 0;
    }
    super::inner::set_oom_context("mx_operand");
    let rows = rows_ok.then(|| scratch(r * c, scale_bytes(r, c)));
    let cols = cols_ok.then(|| scratch(r * c, scale_bytes(c, r)));
    match (&rows, &cols) {
        (Some(ro), Some(co)) if super::bf16_cast_cache::mx_pairing() => {
            super::mx_quant::quant_both(
                t.data as u64,
                t.dtype == DTYPE_BF16,
                r,
                c,
                co.data,
                co.scales,
                ro.data,
                ro.scales,
            );
        }
        _ => {
            if let Some(ro) = &rows {
                quantize(t, r, c, MxOrient::Rows, ro);
            }
            if let Some(co) = &cols {
                quantize(t, r, c, MxOrient::ColsT, co);
            }
        }
    }
    SHARED_MADE.fetch_add(1, Ordering::Relaxed);
    Box::into_raw(Box::new(Shared {
        src: t.data as u64,
        len: t.len,
        dtype: t.dtype,
        r,
        c,
        rows,
        cols,
    })) as i64
}

/// Free a handle of [`shared_new`] (`0` is a no-op). Its buffers go back
/// after the GEMMs that read them were enqueued: the single-stream invariant
/// `Bf16Scratch` documents.
pub(crate) fn shared_free(h: i64) {
    if h != 0 {
        // SAFETY: `h` came from `shared_new` and is freed once (codegen emits
        // one free per handle, after its last reader).
        drop(unsafe { Box::from_raw(h as *mut Shared) });
    }
}

/// The operand of the contiguous `[r, c]` tensor `t` along `orient`: borrowed
/// from the handle `h` when it holds exactly that, else quantized into
/// scratch.
fn activation_or_shared(t: &NslTensor, r: usize, c: usize, orient: MxOrient, h: i64) -> MxOp {
    if h != 0 {
        // SAFETY: a live handle of `shared_new` (codegen frees it only after
        // its last reader).
        let s = unsafe { &*(h as *const Shared) };
        let image = match orient {
            MxOrient::Rows => s.rows.as_ref(),
            MxOrient::ColsT => s.cols.as_ref(),
        };
        match image {
            Some(img)
                if s.src == t.data as u64
                    && s.len == t.len
                    && s.dtype == t.dtype
                    && s.r == r
                    && s.c == c =>
            {
                SHARED_USED.fetch_add(1, Ordering::Relaxed);
                return MxOp {
                    data: img.data,
                    scales: img.scales,
                    owned: false,
                };
            }
            _ => {
                SHARED_MISSED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    activation(t, r, c, orient)
}

/// A transient operand: the contiguous `[r, c]` tensor `t` quantized into scratch.
fn activation(t: &NslTensor, r: usize, c: usize, orient: MxOrient) -> MxOp {
    let (outer, k) = operand_dims(r, c, orient);
    let op = scratch(r * c, scale_bytes(outer, k));
    quantize(t, r, c, orient, &op);
    op
}

/// The weight `w` (contiguous `[r, c]` storage) along `orient`: the cast
/// cache's image of a registered parameter, quantized when stale; scratch
/// for anything else.
fn weight(w: &NslTensor, r: usize, c: usize, orient: MxOrient) -> MxOp {
    let (outer, k) = operand_dims(r, c, orient);
    let sbytes = scale_bytes(outer, k);
    if w.dtype == DTYPE_F32
        && let Some(a) = bf16_cast_cache::acquire_mx(w.data as u64, r * c, orient, r * c, sbytes)
    {
        let op = MxOp {
            data: a.data,
            scales: a.scales,
            owned: false,
        };
        // `acquire_mx` marked the image (and `other`) valid: quantize at once.
        if a.needs_quant {
            match a.other {
                Some(other) => quantize_pair(w, r, c, orient, &op, other),
                None => quantize(w, r, c, orient, &op),
            }
        }
        return op;
    }
    activation(w, r, c, orient)
}

/// The dims of a GEMM this module takes: K and N multiples of 32 (the
/// quantizers' blocks and tiles), everything within cuBLAS's `i32`.
fn dims_ok(m: i64, n: i64, k: i64) -> bool {
    m > 0
        && n > 0
        && k > 0
        && k % 32 == 0
        && n % 32 == 0
        && m <= i64::from(i32::MAX)
        && n <= i64::from(i32::MAX)
        && k <= i64::from(i32::MAX)
}

/// Whether the quantizers take the operands of a [`product`] GEMM (`m` rows
/// of `k` activations; the weight `[k, n]`, or `[n, k]` when `transb`).
/// `quant_rows` indexes its 4-element groups in 32 bits and `quant_cols_t`'s
/// grid holds at most 65,535 tiles of 32 rows; past either they assert, so
/// an operand that large must decline to bf16 here, not panic there.
fn quant_limits_ok(m: usize, n: usize, k: usize, transb: bool) -> bool {
    let rows_ok = |rows: usize| {
        rows.checked_mul(k)
            .is_some_and(|elems| u32::try_from(elems / 4).is_ok())
    };
    rows_ok(m)
        && if transb {
            rows_ok(n)
        } else {
            k / nsl_kir::kernels::mx_quant::MX_TILE as usize <= 65_535
        }
}

/// A new contiguous tensor of `shape` and dtype `tag` on `device`.
fn new_tensor(shape: &[i64], tag: u16, device: u8) -> (i64, u64) {
    let total: i64 = shape.iter().product();
    let bytes = total as usize * if tag == DTYPE_BF16 { 2 } else { 4 };
    let data = super::inner::alloc_managed(bytes);
    let sp = crate::memory::checked_alloc(std::mem::size_of_val(shape)) as *mut i64;
    for (i, &d) in shape.iter().enumerate() {
        // SAFETY: `sp` holds `shape.len()` i64 slots.
        unsafe { *sp.add(i) = d };
    }
    let strides = NslTensor::compute_strides(sp, shape.len() as i64);
    let t = Box::new(NslTensor::new(
        data,
        sp,
        strides,
        shape.len() as i64,
        total,
        device,
        tag,
        1,
        0,
    ));
    (Box::into_raw(t) as i64, data as u64)
}

/// `a @ b` (plus the f32 accumulator `acc` with beta = 1), the result stored
/// `out_tag`, as one MXFP8 GEMM; `None` (nothing written) outside the
/// contract. `a` contiguous `[.., k]`; `b` a contiguous `[k, n]` weight or
/// the transposed view of a contiguous `[n, k]` one.
fn product(a_ptr: i64, b_ptr: i64, out_tag: u16, acc: Option<i64>, h: i64) -> Option<i64> {
    let (a, b) = (
        NslTensor::from_ptr_ref(a_ptr),
        NslTensor::from_ptr_ref(b_ptr),
    );
    // Host operands decline before the device is asked: the device check is
    // about the GPU the GEMM would run on, and a host GEMM runs on none.
    if a.device == 0 || a.device != b.device {
        return decline(None);
    }
    if !super::mx_quant::supported() {
        return unsupported_device(None);
    }
    if a.ndim < 2
        || b.ndim != 2
        || a.len == 0
        || b.len == 0
        || !a.is_contiguous()
        || !storage_dtype(a)
        || !storage_dtype(b)
    {
        return decline(None);
    }
    let a_shape = unsafe { std::slice::from_raw_parts(a.shape, a.ndim as usize) };
    let (b_rows, b_cols) = unsafe { (*b.shape, *b.shape.add(1)) };
    let k = a_shape[a.ndim as usize - 1];
    if k != b_rows {
        return decline(None);
    }
    let transb = if b.is_contiguous() {
        false
    } else if super::storage_gemm::is_transposed_2d(b) {
        true
    } else {
        return decline(None);
    };
    let m = a.len / k;
    let n = b_cols;
    if !dims_ok(m, n, k) || !quant_limits_ok(m as usize, n as usize, k as usize, transb) {
        return decline(None);
    }
    let mut out_shape: Vec<i64> = a_shape.to_vec();
    *out_shape.last_mut().expect("ndim >= 2") = n;
    let acc = match acc {
        None => None,
        Some(c_ptr) => {
            let c = NslTensor::from_ptr_ref(c_ptr);
            let c_shape = unsafe { std::slice::from_raw_parts(c.shape, c.ndim as usize) };
            if c.device != a.device
                || c.dtype != DTYPE_F32
                || !c.is_contiguous()
                || c_shape != out_shape.as_slice()
            {
                return decline(None);
            }
            Some(c.data as u64)
        }
    };
    let (m, n, k) = (m as usize, n as usize, k as usize);
    super::inner::set_oom_context("matmul_mx");
    // The transposed view's storage is the contiguous [n, k] weight.
    let w = if transb {
        weight(b, n, k, MxOrient::Rows)
    } else {
        weight(b, k, n, MxOrient::ColsT)
    };
    let x = activation_or_shared(a, m, k, MxOrient::Rows, h);
    let (out_ptr, out_data) = new_tensor(&out_shape, out_tag, a.device);
    let (beta, c) = match acc {
        Some(c) => (1.0, c),
        None => (0.0, out_data),
    };
    // SAFETY: `w` holds n rows of k, `x` m rows of k, with their scales; the
    // output and the accumulator hold m * n values in the stated dtypes.
    let ok = unsafe {
        super::lt_matmul::matmul_mxfp8(
            n as i32,
            m as i32,
            k as i32,
            1.0,
            w.data as *const c_void,
            w.scales as *const c_void,
            x.data as *const c_void,
            x.scales as *const c_void,
            beta,
            c as *const c_void,
            out_data as *mut c_void,
            n as i32,
            out_tag == DTYPE_BF16,
        )
    };
    drop(w);
    drop(x);
    if !ok {
        crate::tensor::nsl_tensor_free(out_ptr);
        return decline(None);
    }
    super::inner::sync_after_kernel();
    let kind = match (transb, acc.is_some()) {
        (false, _) => &FWD,
        (true, false) => &DGRAD,
        (true, true) => &DGRAD_ACC,
    };
    kind.fetch_add(1, Ordering::Relaxed);
    Some(out_ptr)
}

/// `a @ b` stored `out_tag` as an MXFP8 GEMM (`nsl_tensor_matmul_mx`), its
/// activation operand from the handle `h` when that holds it (`0`: none).
pub(crate) fn matmul(a_ptr: i64, b_ptr: i64, out_tag: u16, h: i64) -> Option<i64> {
    match crate::storage_dt::declared_gemm_dtype() {
        nsl_abi::wire::gemm_dtype::FP8 => super::fp8_route::matmul(a_ptr, b_ptr, out_tag, None),
        nsl_abi::wire::gemm_dtype::NVFP4 => super::nvfp4_route::matmul(a_ptr, b_ptr, out_tag, None),
        _ => product(a_ptr, b_ptr, out_tag, None, h),
    }
}

/// `c + a @ b` into a new f32 tensor shaped like `c`, as one low-precision GEMM with
/// `c` added in its epilogue (`nsl_tensor_matmul_acc` route 4).
pub(crate) fn matmul_acc(a_ptr: i64, b_ptr: i64, c_ptr: i64, h: i64) -> Option<i64> {
    match crate::storage_dt::declared_gemm_dtype() {
        nsl_abi::wire::gemm_dtype::FP8 => super::fp8_route::matmul(a_ptr, b_ptr, DTYPE_F32, Some(c_ptr)),
        nsl_abi::wire::gemm_dtype::NVFP4 => super::nvfp4_route::matmul(a_ptr, b_ptr, DTYPE_F32, Some(c_ptr)),
        _ => product(a_ptr, b_ptr, DTYPE_F32, Some(c_ptr), h),
    }
}

/// `m += scale · x^T g` for f32 `m [d_in, d_out]`, `x [N, d_in]` and
/// `g [N, d_out]` contiguous (f32 or bf16) as one low-precision GEMM; `false`
/// (nothing written, the accumulator's fresh mark untouched) outside the
/// contract.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wgrad_accum(
    m_ptr: i64,
    x_ptr: i64,
    g_ptr: i64,
    n_rows: u64,
    d_in: u64,
    d_out: u64,
    scale: f32,
    hx: i64,
    hg: i64,
) -> bool {
    match crate::storage_dt::declared_gemm_dtype() {
        nsl_abi::wire::gemm_dtype::FP8 => {
            return super::fp8_route::wgrad_accum(m_ptr, x_ptr, g_ptr, n_rows, d_in, d_out, scale);
        }
        nsl_abi::wire::gemm_dtype::NVFP4 => {
            return super::nvfp4_route::wgrad_accum(m_ptr, x_ptr, g_ptr, n_rows, d_in, d_out, scale);
        }
        _ => {}
    }
    if !super::mx_quant::supported() {
        return unsupported_device(false);
    }
    let (m, x, g) = (
        NslTensor::from_ptr_ref(m_ptr),
        NslTensor::from_ptr_ref(x_ptr),
        NslTensor::from_ptr_ref(g_ptr),
    );
    if m.dtype != DTYPE_F32 || !storage_dtype(x) || !storage_dtype(g) {
        return decline(false);
    }
    let (n, di, dout) = (n_rows as i64, d_in as i64, d_out as i64);
    // Both operands are quantized down their columns (K = tokens) by the
    // transposing quantizer, whose tiles need the tokens and both widths to be
    // multiples of 32: `dims_ok` checks K (tokens) and N (d_in), not M.
    if !dims_ok(dout, di, n) || dout % 32 != 0 || n / 32 > 65_535 {
        return decline(false);
    }
    let (n, di, dout) = (n as usize, di as usize, dout as usize);
    super::inner::set_oom_context("wgrad_accum_mx");
    let gt = activation_or_shared(g, n, dout, MxOrient::ColsT, hg);
    let xt = activation_or_shared(x, n, di, MxOrient::ColsT, hx);
    // A fresh accumulator is zero in value: overwrite it (`crate::accum_fresh`).
    let claimed = crate::accum_fresh::claim(m_ptr);
    let beta = if claimed { 0.0 } else { 1.0 };
    // Column-major `m^T [d_out, d_in] = Gt^T Xt` is row-major `m [d_in, d_out]`.
    // SAFETY: gt holds d_out rows of N, xt d_in rows of N, with their scales;
    // `m` holds d_in * d_out f32.
    let ok = unsafe {
        super::lt_matmul::matmul_mxfp8(
            dout as i32,
            di as i32,
            n as i32,
            scale,
            gt.data as *const c_void,
            gt.scales as *const c_void,
            xt.data as *const c_void,
            xt.scales as *const c_void,
            beta,
            m.data as *const c_void,
            m.data,
            dout as i32,
            false,
        )
    };
    drop(gt);
    drop(xt);
    if !ok {
        // The claim took the fresh mark: the caller's fallback adds, so the
        // buffer must hold the zeros it stands for.
        if claimed {
            super::inner::memset_d8(m.data, di * dout * 4);
        }
        return decline(false);
    }
    super::inner::sync_after_kernel();
    WGRAD.fetch_add(1, Ordering::Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::quant_limits_ok;

    #[test]
    fn in_range_operands_pass() {
        assert!(quant_limits_ok(8192, 4096, 4096, false));
        assert!(quant_limits_ok(8192, 4096, 4096, true));
    }

    #[test]
    fn an_activation_past_the_32_bit_group_index_declines() {
        // 2^20 tokens x 2^14 = 2^34 elements, 2^32 groups of 4: one past u32.
        assert!(!quant_limits_ok(1 << 20, 4096, 1 << 14, false));
        assert!(!quant_limits_ok(1 << 20, 4096, 1 << 14, true));
        // One group under the limit still runs.
        assert!(quant_limits_ok((1 << 20) - 1, 4096, 1 << 14, false));
    }

    #[test]
    fn a_transposed_weight_past_the_32_bit_group_index_declines() {
        assert!(!quant_limits_ok(32, 1 << 20, 1 << 14, true));
    }

    #[test]
    fn a_forward_weight_past_the_column_quantizer_grid_declines() {
        // K = 65,536 tiles of 32 rows: one past the grid's y extent.
        assert!(!quant_limits_ok(32, 32, 65_536 * 32, false));
        assert!(quant_limits_ok(32, 32, 65_535 * 32, false));
    }
}
