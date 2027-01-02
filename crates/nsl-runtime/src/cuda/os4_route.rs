//! Blackwell `sm_120a` runtime dispatch for `OS4-RHT4-PrecondQMC-v14`
//! (`param_dtype="os4"`), backed by `libnsl_os4_sm120.so` (`super::os4_ffi`).
//!
//! Routes:
//! - Quantized linear (`DTYPE_OS4_B32`) Fprop, Dgrad, Dgrad+acc, and Wgrad:
//!   - Path B (`gemm_dtype="mxfp8"`, default): CTA-cooperative `QMMA.SF.16832`
//!     + `libcublasLt.so.13` MXFP8 + `RHT-64 INT8/64` 0-byte Stateless
//!     Reflected Antithetic SR + exact VarSub norm.
//!   - Path C (`gemm_dtype="nvfp4"`, opt-in): CTA-cooperative `OMMA.SF.16864`
//!     (4/6 MSE Fprop, unbiased-SR Dgrad) + `libcublasLt.so.13` NVFP4.
//!   - Path A (`gemm_dtype="bf16"`): register-dequantized BF16 GEMM.
//! - Sensitive exempt linear (`DTYPE_INT8_FP16_BLK64`, `ExemptInt8`):
//!   `IMMA.16832` INT8 GEMMs (or exact BF16 dequant+GEMM for small/unaligned M)
//!   + `BF16` transient `dW` with exact `d_norm_sq`.
//! - Tied/untied embedding (`DTYPE_INT8_FP16_BLK64`, `TiedInt8`):
//!   zero-copy `launch_tied_int8_embed_fwd_final`, CUB sparse scatter backward,
//!   and `16 KB LSE` `8192`-row vocab-outer `ChunkedInt8CrossEntropy` (exact
//!   `-100` `ignore_index` masking).
//! - 1D RMSNorms (`NormBf16`): `launch_fp8_saved_rmsnorm_{fwd,bwd}_final`.
//! - Zero-master multi-tensor optimizers: `PrecondQMCAdamWv14` and
//!   `PrecondQMCMuonHybrid` (independent `lr_muon`, `3+2` NS5).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::Mutex;

use nsl_abi::wire::gemm_dtype as wire_gemm;

use super::caching_allocator::{AllocPool, PoolGuard, SurfaceGuard, SurfaceTag};
use super::os4_ffi::{
    self, Int8OptDescFinal, MuonMatDescFinal, NormDescFinal, NormGradDescFinal, OptHParamsFinal,
    Os4OptDescFinal, QMC_GOLDEN_U32,
};
use super::{inner, lt_matmul, storage_gemm};
use crate::os4_storage::{
    self, OS4_DECLINED, OS4_DGRAD, OS4_DGRAD_ACC, OS4_EXEMPT, OS4_FWD, OS4_OPT, OS4_TIED_EMB,
    OS4_WGRAD, Os4Entry, Os4ParamClass, with_store,
};
use crate::tensor::{
    DTYPE_BF16, DTYPE_F32, DTYPE_INT8_FP16_BLK64, DTYPE_OS4_B32, NslTensor,
};

const QMC_PAIR_U32: u32 = 2_246_822_519;

/// RAII managed GPU scratch buffer (zero leaks on any exit path).
struct DevBuf {
    ptr: u64,
}

impl DevBuf {
    fn alloc(bytes: usize) -> Self {
        let ptr = inner::alloc_managed(bytes.max(16)) as u64;
        Self { ptr }
    }

    fn alloc_zeroed(bytes: usize) -> Self {
        let b = Self::alloc(bytes);
        inner::memset_d8(b.ptr as *mut c_void, bytes.max(16));
        b
    }

    #[inline]
    fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr as *mut c_void
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            inner::free_managed(self.ptr as *mut c_void);
            self.ptr = 0;
        }
    }
}

#[inline]
fn round_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

#[inline]
fn align256(v: usize) -> usize {
    (v + 255) & !255
}

#[inline]
fn mxfp8_sf_bytes(rows: usize, k_pad: usize) -> usize {
    round_up(rows, 128) * round_up(k_pad / 32, 4)
}

#[inline]
fn nvfp4_sf_bytes(rows: usize, k_pad: usize) -> usize {
    round_up(rows, 128) * round_up(k_pad / 16, 4)
}

fn new_gpu_tensor(shape: &[i64], tag: u16, device: u8) -> (i64, u64) {
    let total: i64 = shape.iter().product();
    let elem = if tag == DTYPE_BF16 { 2 } else { 4 };
    let data = inner::alloc_managed((total as usize) * elem);
    let sp = NslTensor::copy_shape(shape.as_ptr(), shape.len() as i64);
    let st = NslTensor::compute_strides(sp, shape.len() as i64);
    let ptr = NslTensor::publish(Box::new(NslTensor::new(
        data,
        sp,
        st,
        shape.len() as i64,
        total,
        device,
        tag,
        1,
        0,
    )));
    (ptr, data as u64)
}

/// Borrow `t`'s BF16 device pointer directly if already BF16, else cast `f32 -> bf16`
/// into an owned `DevBuf` on the current stream.
fn ensure_bf16_operand(t: &NslTensor, n: usize) -> (u64, Option<DevBuf>) {
    if t.dtype == DTYPE_BF16 {
        (t.data as u64, None)
    } else {
        let lib = os4_ffi::require_lib();
        let tmp = DevBuf::alloc(n * 2);
        unsafe {
            (lib.cast_f32_to_bf16_vec)(
                t.data as *const c_void,
                tmp.as_mut_ptr(),
                n as u64,
                os4_ffi::stream(),
            );
        }
        let p = tmp.ptr;
        (p, Some(tmp))
    }
}

/// Saved per-layer FP8 RMSNorm activations (`x_fp8`, `row_scale_bf16`) keyed by
/// `(gamma_ptr, out_data_ptr)` so RMSNorm backward reuses compressed FP8 inputs.
#[derive(Clone, Copy)]
struct SavedNormAct {
    x_fp8: u64,
    row_sc: u64,
    m: usize,
    h: usize,
}

static SAVED_NORM_ACTS: Mutex<Option<HashMap<u64, SavedNormAct>>> = Mutex::new(None);

/// Clear ephemeral per-step activation caches (called after optimizer step & teardown).
pub(crate) fn clear_step_caches() {
    let mut g = SAVED_NORM_ACTS.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(map) = g.as_mut() {
        for (_, v) in map.drain() {
            if v.x_fp8 != 0 {
                inner::free_managed(v.x_fp8 as *mut c_void);
            }
            if v.row_sc != 0 {
                inner::free_managed(v.row_sc as *mut c_void);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ParamSnapshot {
    class: Os4ParamClass,
    rows_o: usize,
    cols_i: usize,
    w_data: u64,
    w_scale_fp16: u64,
    layer_seed: u32,
    d_w_sdec: u64,
}

fn lookup_weight_snapshot(b_data: u64) -> Option<ParamSnapshot> {
    with_store(|s| {
        let &tp = s.by_data.get(&b_data)?;
        let e = s.by_param.get_mut(&tp)?;
        if e.class == Os4ParamClass::Os4B32 && e.d_w_sdec == 0 {
            let _surface = SurfaceGuard::new(SurfaceTag::Other);
            let _pool = PoolGuard::new(AllocPool::Persistent);
            e.d_w_sdec = inner::alloc_managed(4) as u64;
            inner::memset_d8(e.d_w_sdec as *mut c_void, 4);
        }
        Some(ParamSnapshot {
            class: e.class,
            rows_o: e.rows_o,
            cols_i: e.cols_i,
            w_data: e.w_data,
            w_scale_fp16: e.w_scale_fp16,
            layer_seed: e.layer_seed,
            d_w_sdec: e.d_w_sdec,
        })
    })
}

fn compute_path_for_os4() -> i64 {
    let declared = crate::storage_dt::declared_gemm_dtype();
    match declared {
        wire_gemm::NVFP4 => wire_gemm::NVFP4,
        wire_gemm::MXFP8 => wire_gemm::MXFP8,
        other => crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "param_dtype=\"os4\" supports gemm_dtype=\"mxfp8\" (Path B QMMA.SF) or \
                 \"nvfp4\" (Path C OMMA.SF) only; refusing unexpected gemm_dtype wire code {other}"
            ),
        ),
    }
}

/// Matrix multiply `a @ b` (plus optional `f32` residual `acc`) when `b` is an
/// OS4-stored weight (`DTYPE_OS4_B32` or `DTYPE_INT8_FP16_BLK64`).
/// Returns `Some(out_tensor_ptr)` when handled.
pub(crate) fn matmul(a_ptr: i64, b_ptr: i64, out_tag: u16, acc: Option<i64>) -> Option<i64> {
    if !os4_storage::is_active() {
        return None;
    }
    let (a, b) = (NslTensor::from_ptr_ref(a_ptr), NslTensor::from_ptr_ref(b_ptr));
    if b.dtype != DTYPE_OS4_B32 && b.dtype != DTYPE_INT8_FP16_BLK64 {
        return None;
    }
    if a.device == 0 || a.device != b.device || a.ndim < 2 || b.ndim != 2 || !a.is_contiguous() {
        OS4_DECLINED.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let Some(snap) = lookup_weight_snapshot(b.data as u64) else {
        OS4_DECLINED.fetch_add(1, Ordering::Relaxed);
        return None;
    };

    let a_shape = unsafe { std::slice::from_raw_parts(a.shape, a.ndim as usize) };
    let (b_rows, b_cols) = unsafe { (*b.shape, *b.shape.add(1)) };
    let k = a_shape[a.ndim as usize - 1] as usize;
    if k != b_rows as usize {
        OS4_DECLINED.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let transb = if b.is_contiguous() {
        false
    } else if storage_gemm::is_transposed_2d(b) {
        true
    } else {
        OS4_DECLINED.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let m = (a.len as usize) / k;
    let n = b_cols as usize;
    let mut out_shape = a_shape.to_vec();
    *out_shape.last_mut().expect("ndim >= 2") = n as i64;

    let lib = os4_ffi::require_lib();
    let dev = os4_ffi::device_handles();
    let stream = os4_ffi::stream();
    let (a_bf_ptr, _a_bf_guard) = ensure_bf16_operand(a, m * k);

    let y_bf = DevBuf::alloc(m * n * 2);

    match snap.class {
        Os4ParamClass::Os4B32 => {
            // Logical W is [I, O], physical OS4 weight is [O, I] = [snap.rows_o, snap.cols_i].
            // transb == false: Fprop Y[M, O] = A[M, I] @ W_phys[O, I]^T (k == I, n == O).
            // transb == true:  Dgrad dX[M, I] = dY[M, O] @ W_phys[O, I] (k == O, n == I).
            let path = compute_path_for_os4();
            if !transb {
                debug_assert_eq!((k, n), (snap.cols_i, snap.rows_o));
                run_os4_fprop(lib, dev, stream, path, a_bf_ptr, snap, m, y_bf.ptr);
                OS4_FWD.fetch_add(1, Ordering::Relaxed);
            } else {
                debug_assert_eq!((k, n), (snap.rows_o, snap.cols_i));
                run_os4_dgrad(lib, dev, stream, path, a_bf_ptr, snap, m, y_bf.ptr);
                if acc.is_some() {
                    OS4_DGRAD_ACC.fetch_add(1, Ordering::Relaxed);
                } else {
                    OS4_DGRAD.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        Os4ParamClass::ExemptInt8 => {
            // Logical W is [I, O], physical INT8 weight is [O, I].
            run_int8_linear_gemm(lib, stream, a_bf_ptr, snap, m, transb, false, y_bf.ptr);
            OS4_EXEMPT.fetch_add(1, Ordering::Relaxed);
            if !transb {
                OS4_FWD.fetch_add(1, Ordering::Relaxed);
            } else if acc.is_some() {
                OS4_DGRAD_ACC.fetch_add(1, Ordering::Relaxed);
            } else {
                OS4_DGRAD.fetch_add(1, Ordering::Relaxed);
            }
        }
        Os4ParamClass::TiedInt8 => {
            // Logical E is [V, D] == physical [V, D] (untransposed!).
            // Forward LM head `x @ E^T` has transb == true (A[M, D] @ E[V, D]^T -> [M, V]).
            // Backward `dlogits @ E` has transb == false (A[M, V] @ E[V, D] -> [M, D]).
            run_int8_linear_gemm(lib, stream, a_bf_ptr, snap, m, !transb, true, y_bf.ptr);
            OS4_TIED_EMB.fetch_add(1, Ordering::Relaxed);
        }
        Os4ParamClass::NormBf16 => {
            OS4_DECLINED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
    }

    // Materialize requested output tensor (`BF16` or `F32`) and fuse optional `acc` residual.
    let (out_ptr, out_data) = if let Some(c_ptr) = acc {
        let c_tag = NslTensor::from_ptr_ref(c_ptr).dtype;
        let y_t = if c_tag == DTYPE_BF16 {
            let (p, d) = new_gpu_tensor(&out_shape, DTYPE_BF16, a.device);
            inner::memcpy_dtod(d as *mut c_void, y_bf.as_ptr(), m * n * 2);
            p
        } else {
            let (p, d) = new_gpu_tensor(&out_shape, DTYPE_F32, a.device);
            super::gpu_cast_raw_bf16_to_f32(y_bf.ptr, d, m * n);
            p
        };
        let sum = crate::storage_dt::nsl_tensor_binary_dt(
            nsl_abi::wire::dt_op::ADD,
            c_ptr,
            y_t,
            i64::from(c_tag),
        );
        crate::tensor::nsl_tensor_free(y_t);
        (sum, 0u64)
    } else if out_tag == DTYPE_BF16 {
        let (p, d) = new_gpu_tensor(&out_shape, DTYPE_BF16, a.device);
        inner::memcpy_dtod(d as *mut c_void, y_bf.as_ptr(), m * n * 2);
        (p, d)
    } else {
        let (p, d) = new_gpu_tensor(&out_shape, DTYPE_F32, a.device);
        super::gpu_cast_raw_bf16_to_f32(y_bf.ptr, d, m * n);
        (p, d)
    };
    let _ = out_data;
    inner::sync_after_kernel();
    Some(out_ptr)
}

#[allow(clippy::too_many_arguments)]
fn run_os4_fprop(
    lib: &os4_ffi::Os4Lib,
    dev: os4_ffi::Os4DevHandles,
    stream: os4_ffi::CudaStream,
    path: i64,
    x_bf_ptr: u64,
    snap: ParamSnapshot,
    m: usize,
    y_bf_ptr: u64,
) {
    let o = snap.rows_o;
    let i = snap.cols_i;
    let m_pad = round_up(m, 32);
    if path == wire_gemm::NVFP4 {
        let x_q = DevBuf::alloc(m_pad * (i / 2));
        let x_sf = DevBuf::alloc(nvfp4_sf_bytes(m_pad, i));
        let x_sdec = DevBuf::alloc(4);
        unsafe {
            (lib.rht16_dual_nvfp4)(
                x_bf_ptr as *const c_void,
                m as i32,
                i as i32,
                m_pad as i32,
                i as i32,
                dev.d_amax_scratch as *mut c_void,
                std::ptr::null_mut(),
                0,
                x_q.as_mut_ptr(),
                x_sf.as_mut_ptr(),
                x_sdec.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                0,
                0,
                0,
                dev.d_rng_step as *const c_void,
                stream,
                std::ptr::null(),
            );
            (lib.reduce_w_scale_fp16_amax)(
                snap.w_scale_fp16 as *const c_void,
                (o * (i / 32)) as u64,
                snap.d_w_sdec as *mut c_void,
                stream,
            );
        }
        if m <= 2048 && i.is_multiple_of(32) && o.is_multiple_of(16) {
            unsafe {
                (lib.os4_rht16_omma_sf_fprop)(
                    x_q.as_ptr(),
                    x_sf.as_ptr(),
                    x_sdec.as_ptr(),
                    snap.w_data as *const c_void,
                    snap.w_scale_fp16 as *const c_void,
                    snap.d_w_sdec as *const c_void,
                    dev.d_consts as *const c_void,
                    y_bf_ptr as *mut c_void,
                    std::ptr::null(),
                    m as i32,
                    m_pad as i32,
                    o as i32,
                    i as i32,
                    0,
                    1, // 4/6 MSE enabled (certified 2k-step S3!)
                    stream,
                );
            }
        } else {
            let o_pad = round_up(o, 32);
            let w_q = DevBuf::alloc(o_pad * (i / 2));
            let w_sf = DevBuf::alloc(nvfp4_sf_bytes(o_pad, i));
            let alpha_xw = DevBuf::alloc(4);
            unsafe {
                (lib.os4_dequant_rht16_nvfp4)(
                    snap.w_data as *const c_void,
                    snap.w_scale_fp16 as *const c_void,
                    dev.d_consts as *const c_void,
                    x_sdec.as_ptr(),
                    snap.d_w_sdec as *mut c_void,
                    alpha_xw.as_mut_ptr(),
                    w_q.as_mut_ptr(),
                    w_sf.as_mut_ptr(),
                    o as i32,
                    o_pad as i32,
                    i as i32,
                    stream,
                );
            }
            let ws_bytes =
                unsafe { (lib.query_nvfp4_workspace_bytes)(m_pad as i32, o_pad as i32, i as i32, 0, 0) };
            let ws = if ws_bytes > 0 { Some(DevBuf::alloc(ws_bytes)) } else { None };
            let ws_ptr = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
            let y_pad = if m_pad == m && o_pad == o {
                None
            } else {
                Some(DevBuf::alloc(m_pad * o_pad * 2))
            };
            let dst = y_pad.as_ref().map_or(y_bf_ptr as *mut c_void, |b| b.as_mut_ptr());
            let rc = unsafe {
                (lib.nvfp4_gemm)(
                    x_q.as_ptr(),
                    x_sf.as_ptr(),
                    alpha_xw.as_ptr(),
                    w_q.as_ptr(),
                    w_sf.as_ptr(),
                    std::ptr::null(),
                    dst,
                    std::ptr::null(),
                    m_pad as i32,
                    o_pad as i32,
                    i as i32,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            };
            assert_eq!(rc, 0, "launch_nvfp4_gemm_final(os4_fprop) failed rc={rc}");
            if let Some(yp) = y_pad {
                unsafe {
                    (lib.slice_2d_bf16)(
                        yp.as_ptr(),
                        o_pad as i32,
                        y_bf_ptr as *mut c_void,
                        m as i32,
                        o as i32,
                        stream,
                    );
                }
            }
        }
        return;
    }

    // Default Path B: MXFP8 QMMA.SF
    let x_fp8 = DevBuf::alloc(m_pad * i);
    let x_sf = DevBuf::alloc(mxfp8_sf_bytes(m_pad, i));
    unsafe {
        (lib.rht16_dual_symint4_mxfp8)(
            x_bf_ptr as *const c_void,
            m as i32,
            i as i32,
            m_pad as i32,
            i as i32,
            dev.d_amax_scratch as *mut c_void,
            x_fp8.as_mut_ptr(),
            x_sf.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            0,
            1,
            0,
            0,
            dev.d_rng_step as *const c_void,
            stream,
            std::ptr::null(),
        );
    }
    if m <= 1024 && i.is_multiple_of(32) && o.is_multiple_of(16) {
        unsafe {
            (lib.os4_rht16_qmma_sf_fprop)(
                x_fp8.as_ptr(),
                x_sf.as_ptr(),
                snap.w_data as *const c_void,
                snap.w_scale_fp16 as *const c_void,
                dev.d_consts as *const c_void,
                y_bf_ptr as *mut c_void,
                std::ptr::null(),
                m as i32,
                m_pad as i32,
                o as i32,
                i as i32,
                0,
                stream,
            );
        }
    } else {
        let w_fp8 = DevBuf::alloc(o * i);
        let w_sf = DevBuf::alloc(mxfp8_sf_bytes(o, i));
        unsafe {
            (lib.os4_dequant_rht16_mxfp8)(
                snap.w_data as *const c_void,
                snap.w_scale_fp16 as *const c_void,
                dev.d_consts as *const c_void,
                w_fp8.as_mut_ptr(),
                w_sf.as_mut_ptr(),
                o as i32,
                i as i32,
                stream,
            );
        }
        let ws_bytes =
            unsafe { (lib.query_mxfp8_workspace_bytes)(m_pad as i32, o as i32, i as i32, 0, 0) };
        let ws = if ws_bytes > 0 { Some(DevBuf::alloc(ws_bytes)) } else { None };
        let ws_ptr = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let y_pad = if m_pad == m {
            None
        } else {
            Some(DevBuf::alloc(m_pad * o * 2))
        };
        let dst = y_pad.as_ref().map_or(y_bf_ptr as *mut c_void, |b| b.as_mut_ptr());
        let rc = unsafe {
            (lib.mxfp8_gemm)(
                x_fp8.as_ptr(),
                x_sf.as_ptr(),
                w_fp8.as_ptr(),
                w_sf.as_ptr(),
                dst,
                std::ptr::null(),
                m_pad as i32,
                o as i32,
                i as i32,
                0,
                ws_ptr,
                ws_bytes,
                stream,
            )
        };
        assert_eq!(rc, 0, "launch_mxfp8_gemm_final(os4_fprop) failed rc={rc}");
        if let Some(yp) = y_pad {
            unsafe {
                (lib.slice_2d_bf16)(
                    yp.as_ptr(),
                    o as i32,
                    y_bf_ptr as *mut c_void,
                    m as i32,
                    o as i32,
                    stream,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_os4_dgrad(
    lib: &os4_ffi::Os4Lib,
    dev: os4_ffi::Os4DevHandles,
    stream: os4_ffi::CudaStream,
    path: i64,
    dy_bf_ptr: u64,
    snap: ParamSnapshot,
    m: usize,
    dx_bf_ptr: u64,
) {
    let o = snap.rows_o;
    let i = snap.cols_i;
    let m_pad = round_up(m, 32);
    let o_pad = round_up(o, 32);
    let row_key = snap.layer_seed ^ 0x5A17_9C31;
    let wt_sr_key = row_key ^ 0x6C8E_9CF5;

    if path == wire_gemm::NVFP4 {
        let dy_q = DevBuf::alloc(m_pad * (o_pad / 2));
        let dy_sf = DevBuf::alloc(nvfp4_sf_bytes(m_pad, o_pad));
        let dy_sdec = DevBuf::alloc(4);
        unsafe {
            (lib.rht16_dual_nvfp4)(
                dy_bf_ptr as *const c_void,
                m as i32,
                o as i32,
                m_pad as i32,
                o_pad as i32,
                dev.d_amax_scratch as *mut c_void,
                std::ptr::null_mut(),
                0,
                dy_q.as_mut_ptr(),
                dy_sf.as_mut_ptr(),
                dy_sdec.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
                1, // unbiased IID SR on dY
                0,
                row_key,
                0,
                dev.d_rng_step as *const c_void,
                stream,
                std::ptr::null(),
            );
            (lib.reduce_w_scale_fp16_amax)(
                snap.w_scale_fp16 as *const c_void,
                (o * (i / 32)) as u64,
                snap.d_w_sdec as *mut c_void,
                stream,
            );
        }
        if m <= 1024 && i >= 2048 && i.is_multiple_of(32) && o.is_multiple_of(16) {
            unsafe {
                (lib.os4_transpose_rht16_omma_sf_dgrad)(
                    dy_q.as_ptr(),
                    dy_sf.as_ptr(),
                    dy_sdec.as_ptr(),
                    snap.w_data as *const c_void,
                    snap.w_scale_fp16 as *const c_void,
                    snap.d_w_sdec as *const c_void,
                    dev.d_consts as *const c_void,
                    dx_bf_ptr as *mut c_void,
                    std::ptr::null(),
                    m as i32,
                    m_pad as i32,
                    i as i32,
                    o as i32,
                    o_pad as i32,
                    wt_sr_key,
                    dev.d_rng_step as *const c_void,
                    0,
                    stream,
                );
            }
        } else {
            let wt_q = DevBuf::alloc(i * (o_pad / 2));
            let wt_sf = DevBuf::alloc(nvfp4_sf_bytes(i, o_pad));
            let alpha_dg = DevBuf::alloc(4);
            let tmp_w_sdec = DevBuf::alloc(4);
            unsafe {
                (lib.os4_dequant_transpose_rht16_nvfp4_sr)(
                    snap.w_data as *const c_void,
                    snap.w_scale_fp16 as *const c_void,
                    dev.d_consts as *const c_void,
                    snap.d_w_sdec as *const c_void,
                    tmp_w_sdec.as_mut_ptr(),
                    dy_sdec.as_ptr(),
                    alpha_dg.as_mut_ptr(),
                    wt_q.as_mut_ptr(),
                    wt_sf.as_mut_ptr(),
                    o as i32,
                    o_pad as i32,
                    i as i32,
                    wt_sr_key,
                    dev.d_rng_step as *const c_void,
                    stream,
                );
            }
            let ws_bytes =
                unsafe { (lib.query_nvfp4_workspace_bytes)(m_pad as i32, i as i32, o_pad as i32, 0, 0) };
            let ws = if ws_bytes > 0 { Some(DevBuf::alloc(ws_bytes)) } else { None };
            let ws_ptr = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
            let dx_pad = if m_pad == m {
                None
            } else {
                Some(DevBuf::alloc(m_pad * i * 2))
            };
            let dst = dx_pad.as_ref().map_or(dx_bf_ptr as *mut c_void, |b| b.as_mut_ptr());
            let rc = unsafe {
                (lib.nvfp4_gemm)(
                    dy_q.as_ptr(),
                    dy_sf.as_ptr(),
                    alpha_dg.as_ptr(),
                    wt_q.as_ptr(),
                    wt_sf.as_ptr(),
                    std::ptr::null(),
                    dst,
                    std::ptr::null(),
                    m_pad as i32,
                    i as i32,
                    o_pad as i32,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            };
            assert_eq!(rc, 0, "launch_nvfp4_gemm_final(os4_dgrad) failed rc={rc}");
            if let Some(dp) = dx_pad {
                unsafe {
                    (lib.slice_2d_bf16)(
                        dp.as_ptr(),
                        i as i32,
                        dx_bf_ptr as *mut c_void,
                        m as i32,
                        i as i32,
                        stream,
                    );
                }
            }
        }
        return;
    }

    // Default Path B: MXFP8 QMMA.SF
    let dy_fp8 = DevBuf::alloc(m_pad * o_pad);
    let dy_sf = DevBuf::alloc(mxfp8_sf_bytes(m_pad, o_pad));
    unsafe {
        (lib.rht16_dual_symint4_mxfp8)(
            dy_bf_ptr as *const c_void,
            m as i32,
            o as i32,
            m_pad as i32,
            o_pad as i32,
            dev.d_amax_scratch as *mut c_void,
            dy_fp8.as_mut_ptr(),
            dy_sf.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            1, // unbiased IID SR on dY
            0,
            0,
            row_key,
            0,
            dev.d_rng_step as *const c_void,
            stream,
            std::ptr::null(),
        );
    }
    if m <= 512 && i >= 2048 && i.is_multiple_of(32) && o.is_multiple_of(16) {
        unsafe {
            (lib.os4_transpose_rht16_qmma_sf_dgrad)(
                dy_fp8.as_ptr(),
                dy_sf.as_ptr(),
                snap.w_data as *const c_void,
                snap.w_scale_fp16 as *const c_void,
                dev.d_consts as *const c_void,
                dx_bf_ptr as *mut c_void,
                std::ptr::null(),
                m as i32,
                m_pad as i32,
                i as i32,
                o as i32,
                o_pad as i32,
                wt_sr_key,
                dev.d_rng_step as *const c_void,
                0,
                stream,
            );
        }
    } else {
        let wt_fp8 = DevBuf::alloc(i * o_pad);
        let wt_sf = DevBuf::alloc(mxfp8_sf_bytes(i, o_pad));
        unsafe {
            (lib.os4_dequant_transpose_rht16_mxfp8)(
                snap.w_data as *const c_void,
                snap.w_scale_fp16 as *const c_void,
                dev.d_consts as *const c_void,
                wt_fp8.as_mut_ptr(),
                wt_sf.as_mut_ptr(),
                o as i32,
                o_pad as i32,
                i as i32,
                wt_sr_key,
                dev.d_rng_step as *const c_void,
                stream,
            );
        }
        let ws_bytes =
            unsafe { (lib.query_mxfp8_workspace_bytes)(m_pad as i32, i as i32, o_pad as i32, 0, 0) };
        let ws = if ws_bytes > 0 { Some(DevBuf::alloc(ws_bytes)) } else { None };
        let ws_ptr = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let dx_pad = if m_pad == m {
            None
        } else {
            Some(DevBuf::alloc(m_pad * i * 2))
        };
        let dst = dx_pad.as_ref().map_or(dx_bf_ptr as *mut c_void, |b| b.as_mut_ptr());
        let rc = unsafe {
            (lib.mxfp8_gemm)(
                dy_fp8.as_ptr(),
                dy_sf.as_ptr(),
                wt_fp8.as_ptr(),
                wt_sf.as_ptr(),
                dst,
                std::ptr::null(),
                m_pad as i32,
                i as i32,
                o_pad as i32,
                0,
                ws_ptr,
                ws_bytes,
                stream,
            )
        };
        assert_eq!(rc, 0, "launch_mxfp8_gemm_final(os4_dgrad) failed rc={rc}");
        if let Some(dp) = dx_pad {
            unsafe {
                (lib.slice_2d_bf16)(
                    dp.as_ptr(),
                    i as i32,
                    dx_bf_ptr as *mut c_void,
                    m as i32,
                    i as i32,
                    stream,
                );
            }
        }
    }
}

/// Exact BF16 dequant + cuBLASLt BF16 GEMM (or `IMMA.16832` INT8 for large shapes)
/// for `ExemptInt8` and `TiedInt8` weights stored as `[rows_o, cols_i]` INT8/blk64.
/// When `is_dgrad == false`: `Y[M, rows_o] = A[M, cols_i] @ W[rows_o, cols_i]^T`.
/// When `is_dgrad == true`:  `dX[M, cols_i] = A[M, rows_o] @ W[rows_o, cols_i]`.
#[allow(clippy::too_many_arguments)]
fn run_int8_linear_gemm(
    lib: &os4_ffi::Os4Lib,
    stream: os4_ffi::CudaStream,
    a_bf_ptr: u64,
    snap: ParamSnapshot,
    m: usize,
    is_dgrad: bool,
    _is_embed: bool,
    out_bf_ptr: u64,
) {
    let o = snap.rows_o;
    let i = snap.cols_i;
    // Use IMMA.16832 INT8 fast path for compute-bound exempt projections when aligned.
    if !is_dgrad && (m as u64) * (o as u64) * (i as u64) >= 16_000_000 && o.is_multiple_of(16) && i.is_multiple_of(64) {
        let m_pad = round_up(m, 16);
        let x_i8 = DevBuf::alloc(m_pad * i);
        let amax_x = DevBuf::alloc(m_pad * 4);
        let w_i8 = DevBuf::alloc(o * i);
        let amax_w = DevBuf::alloc(o * 4);
        let acc_i32 = DevBuf::alloc_zeroed(m_pad * o * 4);
        let ws_bytes = unsafe { (lib.query_imma_int8_workspace_bytes)(m_pad as i32, o as i32, i as i32) };
        let ws = if ws_bytes > 0 { Some(DevBuf::alloc(ws_bytes)) } else { None };
        let ws_ptr = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        unsafe {
            (lib.bf16_to_int8_row_and_fp8)(
                a_bf_ptr as *const c_void,
                m as i32,
                m_pad as i32,
                i as i32,
                x_i8.as_mut_ptr(),
                amax_x.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                stream,
                std::ptr::null_mut(),
                0,
            );
            (lib.int8_blk64_to_int8_row)(
                snap.w_data as *const c_void,
                snap.w_scale_fp16 as *const c_void,
                o as i32,
                i as i32,
                w_i8.as_mut_ptr(),
                amax_w.as_mut_ptr(),
                stream,
            );
        }
        let rc = unsafe {
            (lib.imma_int8_gemm)(
                x_i8.as_ptr(),
                w_i8.as_ptr(),
                acc_i32.as_mut_ptr(),
                m_pad as i32,
                o as i32,
                i as i32,
                ws_ptr,
                ws_bytes,
                stream,
            )
        };
        if rc == 0 {
            unsafe {
                (lib.int32_outer_scale_epilogue)(
                    acc_i32.as_ptr(),
                    amax_x.as_ptr(),
                    amax_w.as_ptr(),
                    out_bf_ptr as *mut c_void,
                    m as i32,
                    o as i32,
                    1,
                    0,
                    stream,
                );
            }
            return;
        }
    }

    // Exact BF16 dequant + cuBLASLt BF16 GEMM (exact format parity on every shape!).
    let w_bf = DevBuf::alloc(o * i * 2);
    unsafe {
        (lib.int8_blk64_dequant)(
            snap.w_data as *const c_void,
            snap.w_scale_fp16 as *const c_void,
            w_bf.as_mut_ptr(),
            ((o * i) / 64) as u64,
            1, // out_is_bf16
            1, // scale_is_fp16
            stream,
        );
    }
    let alpha = 1.0f32;
    let beta = 0.0f32;
    let ok = if !is_dgrad {
        // Row-major Y[M, O] = A[M, I] @ W[O, I]^T
        // Column-major Y^T[O, M] = W^T[O, I]^T(=opT of col-maj[I,O]) @ A^T[I, M]
        unsafe {
            lt_matmul::matmul_bf16(
                1, // OP_T on col-major W[I, O] -> [O, I]
                0, // OP_N on col-major A[I, M] -> [I, M]
                o as i32,
                m as i32,
                i as i32,
                &alpha,
                w_bf.as_ptr(),
                i as i32,
                a_bf_ptr as *const c_void,
                i as i32,
                &beta,
                out_bf_ptr as *mut c_void,
                o as i32,
                true,
            )
        }
    } else {
        // Row-major dX[M, I] = A[M, O] @ W[O, I]
        // Column-major dX^T[I, M] = W_cm[I, O] @ A_cm[O, M]
        unsafe {
            lt_matmul::matmul_bf16(
                0, // OP_N on col-major W[I, O]
                0, // OP_N on col-major A[O, M]
                i as i32,
                m as i32,
                o as i32,
                &alpha,
                w_bf.as_ptr(),
                i as i32,
                a_bf_ptr as *const c_void,
                o as i32,
                &beta,
                out_bf_ptr as *mut c_void,
                i as i32,
                true,
            )
        }
    };
    assert!(ok, "lt_matmul::matmul_bf16(int8_linear) failed");
}

/// Ensure transient gradient accumulator buffers exist on `e`, returning
/// `(is_accum, is_odd, pair_seed, dw_q, dw_sc, d_norm_sq, d_var_sq)`.
fn ensure_transient_grad(e: &mut Os4Entry) -> (bool, bool, u32, u64, u64, u64, u64) {
    let _surface = SurfaceGuard::new(SurfaceTag::Grads);
    let _pool = PoolGuard::new(AllocPool::Transient);
    if !e.grad_active {
        match e.class {
            Os4ParamClass::Os4B32 => {
                let nb = e.cols_i.div_ceil(64);
                e.dw_q = inner::alloc_managed(e.rows_o * e.cols_i) as u64;
                e.dw_sc = inner::alloc_managed(e.rows_o * nb * 2) as u64;
                e.d_norm_sq = inner::alloc_managed(4) as u64;
                e.d_var_sq = inner::alloc_managed(4) as u64;
            }
            Os4ParamClass::ExemptInt8 => {
                e.dw_q = inner::alloc_managed(e.numel * 2) as u64; // BF16
                e.dw_sc = 0;
                e.d_norm_sq = inner::alloc_managed(4) as u64;
                e.d_var_sq = 0;
            }
            Os4ParamClass::TiedInt8 => {
                let nb = e.cols_i / 64;
                e.dw_q = inner::alloc_managed(e.numel) as u64; // INT8
                e.dw_sc = inner::alloc_managed(e.rows_o * nb * 2) as u64; // BF16
                e.d_norm_sq = inner::alloc_managed(4) as u64;
                e.d_var_sq = inner::alloc_managed(4) as u64;
            }
            Os4ParamClass::NormBf16 => {
                e.dw_q = inner::alloc_managed(e.numel * 4) as u64; // FP32 grad
                e.dw_sc = 0;
                e.d_norm_sq = 0;
                e.d_var_sq = 0;
            }
        }
        e.grad_active = true;
        e.mb_count = 0;
    }
    // Always zero transient grad buffers at micro-batch 0 (even when buffers
    // are kept alive across StepGraph replays and eager padding-batch fallbacks).
    if e.mb_count == 0 {
        match e.class {
            Os4ParamClass::Os4B32 => {
                let nb = e.cols_i.div_ceil(64);
                inner::memset_d8(e.dw_q as *mut c_void, e.rows_o * e.cols_i);
                inner::memset_d8(e.dw_sc as *mut c_void, e.rows_o * nb * 2);
                inner::memset_d8(e.d_norm_sq as *mut c_void, 4);
                inner::memset_d8(e.d_var_sq as *mut c_void, 4);
            }
            Os4ParamClass::ExemptInt8 => {
                inner::memset_d8(e.dw_q as *mut c_void, e.numel * 2);
                inner::memset_d8(e.d_norm_sq as *mut c_void, 4);
            }
            Os4ParamClass::TiedInt8 => {
                let nb = e.cols_i / 64;
                inner::memset_d8(e.dw_q as *mut c_void, e.numel);
                inner::memset_d8(e.dw_sc as *mut c_void, e.rows_o * nb * 2);
                inner::memset_d8(e.d_norm_sq as *mut c_void, 4);
                inner::memset_d8(e.d_var_sq as *mut c_void, 4);
            }
            Os4ParamClass::NormBf16 => {
                inner::memset_d8(e.dw_q as *mut c_void, e.numel * 4);
            }
        }
    }
    let is_accum = e.mb_count > 0;
    let is_odd = (e.mb_count & 1) != 0;
    let pair_idx = e.mb_count >> 1;
    let pair_seed = e.layer_seed ^ pair_idx.wrapping_mul(QMC_PAIR_U32);
    e.mb_count += 1;
    (is_accum, is_odd, pair_seed, e.dw_q, e.dw_sc, e.d_norm_sq, e.d_var_sq)
}

/// Scale a contiguous GPU `F32` or `BF16` tensor by `scale`, producing a fresh
/// GPU tensor with dtype `out_tag` (`DTYPE_F32` or `DTYPE_BF16`).
fn scale_tensor_gpu(src_ptr: i64, scale: f32, out_tag: u16) -> i64 {
    let src = NslTensor::from_ptr_ref(src_ptr);
    let shape = unsafe { std::slice::from_raw_parts(src.shape, src.ndim as usize) };
    let n = src.len as usize;
    let f32_in = if src.dtype == DTYPE_F32 {
        let s = crate::tensor::arithmetic::nsl_tensor_mul_scalar(src_ptr, scale as f64, 0);
        s
    } else {
        let (w_ptr, w_data) = new_gpu_tensor(shape, DTYPE_F32, src.device);
        super::gpu_cast_raw_bf16_to_f32(src.data as u64, w_data, n);
        let s = crate::tensor::arithmetic::nsl_tensor_mul_scalar(w_ptr, scale as f64, 0);
        crate::tensor::nsl_tensor_free(w_ptr);
        s
    };
    if out_tag == DTYPE_F32 {
        f32_in
    } else {
        let ft = NslTensor::from_ptr_ref(f32_in);
        let (bf_ptr, bf_data) = new_gpu_tensor(shape, DTYPE_BF16, ft.device);
        super::gpu_cast_raw_f32_to_bf16(ft.data as u64, bf_data, n);
        crate::tensor::nsl_tensor_free(f32_in);
        bf_ptr
    }
}

/// Fused weight gradient `dW[O, I] += scale * g^T @ x` directly into compressed
/// transient gradient buffers (zero persistent `f32` `m_partial`!).
pub(crate) fn wgrad_accum(param_ptr: i64, x_ptr: i64, g_ptr: i64, scale: f32) {
    let lib = os4_ffi::require_lib();
    let dev = os4_ffi::device_handles();
    let stream = os4_ffi::stream();

    let (class, rows_o, cols_i, is_accum, is_odd, pair_seed, dw_q, dw_sc, d_norm_sq, d_var_sq) =
        with_store(|s| {
            let key = if s.by_param.contains_key(&param_ptr) {
                param_ptr
            } else {
                let d = NslTensor::from_ptr_ref(param_ptr).data as u64;
                *s.by_data.get(&d).unwrap_or_else(|| {
                    crate::fatal::die(
                        crate::fatal::Fatal::Unsupported,
                        "nsl_os4_wgrad_accum: parameter not registered in os4_storage",
                    )
                })
            };
            let e = s.by_param.get_mut(&key).unwrap();
            let (ia, io, ps, q, sc, nsq, vsq) = ensure_transient_grad(e);
            (e.class, e.rows_o, e.cols_i, ia, io, ps, q, sc, nsq, vsq)
        });

    let x = NslTensor::from_ptr_ref(x_ptr);
    let g = NslTensor::from_ptr_ref(g_ptr);
    let m = (x.len as usize) / cols_i;
    debug_assert_eq!(g.len as usize, m * rows_o);

    // If GA > 1 (scale != 1.0), scale `g` once into a temporary tensor before quantizing.
    let g_scaled_holder = if (scale - 1.0).abs() > 1e-7 {
        Some(scale_tensor_gpu(g_ptr, scale, DTYPE_BF16))
    } else {
        None
    };
    let g_eff = g_scaled_holder.map_or(g, NslTensor::from_ptr_ref);
    let (x_bf_ptr, _x_guard) = ensure_bf16_operand(x, m * cols_i);
    let (g_bf_ptr, _g_guard) = ensure_bf16_operand(g_eff, m * rows_o);

    match class {
        Os4ParamClass::Os4B32 => {
            let path = compute_path_for_os4();
            run_os4_wgrad_stash(
                lib, dev, stream, path, g_bf_ptr, x_bf_ptr, rows_o, cols_i, m, dw_q, dw_sc,
                d_norm_sq, d_var_sq, pair_seed, is_accum, is_odd,
            );
            OS4_WGRAD.fetch_add(1, Ordering::Relaxed);
        }
        Os4ParamClass::ExemptInt8 => {
            // Compute exact BF16->FP32 dW[O, I] = g^T[O, M] @ x[M, I] and stash into BF16 + norm_sq.
            let dw_f32 = DevBuf::alloc(rows_o * cols_i * 4);
            let alpha = 1.0f32;
            let beta = 0.0f32;
            // Column-major dW^T[I, O] = X_cm[I, M] @ G_cm^T[M, O]
            let ok = unsafe {
                lt_matmul::matmul_bf16_f32(
                    0, // OP_N on col-major X[I, M]
                    1, // OP_T on col-major G[O, M] -> [M, O]
                    cols_i as i32,
                    rows_o as i32,
                    m as i32,
                    &alpha,
                    x_bf_ptr as *const c_void,
                    cols_i as i32,
                    g_bf_ptr as *const c_void,
                    rows_o as i32,
                    &beta,
                    dw_f32.as_mut_ptr() as *mut f32,
                    cols_i as i32,
                )
            };
            assert!(ok, "lt_matmul::matmul_bf16_f32(exempt_wgrad) failed");
            let n_elems = (rows_o * cols_i) as u64;
            let n_parts = ((n_elems + 511) / 512).min(82 * 16).max(1) as usize;
            let part_sq = DevBuf::alloc_zeroed(n_parts * 4);
            unsafe {
                (lib.exempt_grad_accum_norm)(
                    dw_f32.as_ptr(),
                    dw_q as *mut c_void,
                    part_sq.as_mut_ptr(),
                    d_norm_sq as *mut c_void,
                    n_elems,
                    if is_accum { 1 } else { 0 },
                    stream,
                );
            }
            OS4_EXEMPT.fetch_add(1, Ordering::Relaxed);
            OS4_WGRAD.fetch_add(1, Ordering::Relaxed);
        }
        Os4ParamClass::TiedInt8 => {
            // Untied or non-LCE LM-head wgrad [V, D] = g^T[V, M] @ x[M, D] chunked in 8192 vocab slices.
            let v_chunk = 8192usize.min(rows_o);
            let nb = cols_i / 64;
            let dw_v = DevBuf::alloc(v_chunk * cols_i * 4);
            let var_part = DevBuf::alloc(82 * 16 * 4);
            let alpha = 1.0f32;
            let beta = 0.0f32;
            let mut v0 = 0usize;
            while v0 < rows_o {
                let v_len = v_chunk.min(rows_o - v0);
                // Slice g[:, v0:v0+v_len] -> g_sub [M, v_len]
                let g_sub = if v0 == 0 && v_len == rows_o {
                    None
                } else {
                    let buf = DevBuf::alloc(m * v_len * 2);
                    unsafe {
                        (lib.slice_2d_bf16)(
                            (g_bf_ptr + (v0 * 2) as u64) as *const c_void,
                            rows_o as i32,
                            buf.as_mut_ptr(),
                            m as i32,
                            v_len as i32,
                            stream,
                        );
                    }
                    Some(buf)
                };
                let g_p = g_sub.as_ref().map_or(g_bf_ptr as *const c_void, |b| b.as_ptr());
                let ok = unsafe {
                    lt_matmul::matmul_bf16_f32(
                        0,
                        1,
                        cols_i as i32,
                        v_len as i32,
                        m as i32,
                        &alpha,
                        x_bf_ptr as *const c_void,
                        cols_i as i32,
                        g_p,
                        v_len as i32,
                        &beta,
                        dw_v.as_mut_ptr() as *mut f32,
                        cols_i as i32,
                    )
                };
                assert!(ok, "lt_matmul::matmul_bf16_f32(tied_embed_wgrad) failed");
                unsafe {
                    (lib.embed_chunk_accum_int8_blk64)(
                        dw_v.as_ptr(),
                        (dw_q + (v0 * cols_i) as u64) as *mut c_void,
                        (dw_sc + (v0 * nb * 2) as u64) as *mut c_void,
                        d_var_sq as *mut c_void,
                        var_part.as_mut_ptr(),
                        v_len as i32,
                        cols_i as i32,
                        pair_seed ^ (v0 as u32),
                        if is_accum { 1 } else { 0 },
                        if is_odd { 1 } else { 0 },
                        dev.d_rng_step as *const c_void,
                        stream,
                        std::ptr::null(),
                        std::ptr::null(),
                    );
                }
                v0 += v_chunk;
            }
            OS4_TIED_EMB.fetch_add(1, Ordering::Relaxed);
            OS4_WGRAD.fetch_add(1, Ordering::Relaxed);
        }
        Os4ParamClass::NormBf16 => {
            OS4_DECLINED.fetch_add(1, Ordering::Relaxed);
        }
    }

    if let Some(gs) = g_scaled_holder {
        crate::tensor::nsl_tensor_free(gs);
    }
    inner::sync_after_kernel();
}

#[allow(clippy::too_many_arguments)]
fn run_os4_wgrad_stash(
    lib: &os4_ffi::Os4Lib,
    dev: os4_ffi::Os4DevHandles,
    stream: os4_ffi::CudaStream,
    path: i64,
    g_bf_ptr: u64,
    x_bf_ptr: u64,
    o: usize,
    i: usize,
    m: usize,
    dw_q: u64,
    dw_sc: u64,
    d_norm_sq: u64,
    d_var_sq: u64,
    pair_seed: u32,
    is_accum: bool,
    is_odd: bool,
) {
    let m_pad = round_up(m, 32);
    let o_pad = round_up(o, 32);
    let i_pad = round_up(i, 32);
    let nb = i.div_ceil(64);
    let col_key_g = pair_seed ^ 0x9E37_79B9;
    let col_key_x = pair_seed ^ 0x7F4A_7C15;

    if path == wire_gemm::NVFP4 {
        let g_row_q = DevBuf::alloc(m_pad * (o_pad / 2));
        let g_row_sf = DevBuf::alloc(nvfp4_sf_bytes(m_pad, o_pad));
        let g_row_sdec = DevBuf::alloc(4);
        let g_col_q = DevBuf::alloc(o_pad * (m_pad / 2));
        let g_col_sf = DevBuf::alloc(nvfp4_sf_bytes(o_pad, m_pad));
        let g_col_sdec = DevBuf::alloc(4);

        let x_row_q = DevBuf::alloc(m_pad * (i_pad / 2));
        let x_row_sf = DevBuf::alloc(nvfp4_sf_bytes(m_pad, i_pad));
        let x_row_sdec = DevBuf::alloc(4);
        let x_col_q = DevBuf::alloc(i_pad * (m_pad / 2));
        let x_col_sf = DevBuf::alloc(nvfp4_sf_bytes(i_pad, m_pad));
        let x_col_sdec = DevBuf::alloc(4);
        let alpha_wg = DevBuf::alloc(4);

        unsafe {
            (lib.rht16_dual_nvfp4)(
                x_bf_ptr as *const c_void,
                m as i32,
                i as i32,
                m_pad as i32,
                i_pad as i32,
                dev.d_amax_scratch as *mut c_void,
                std::ptr::null_mut(),
                0,
                x_row_q.as_mut_ptr(),
                x_row_sf.as_mut_ptr(),
                x_row_sdec.as_mut_ptr(),
                x_col_q.as_mut_ptr(),
                x_col_sf.as_mut_ptr(),
                x_col_sdec.as_mut_ptr(),
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                1,
                0,
                col_key_x,
                dev.d_rng_step as *const c_void,
                stream,
                std::ptr::null(),
            );
            (lib.rht16_dual_nvfp4)(
                g_bf_ptr as *const c_void,
                m as i32,
                o as i32,
                m_pad as i32,
                o_pad as i32,
                dev.d_amax_scratch as *mut c_void,
                std::ptr::null_mut(),
                0,
                g_row_q.as_mut_ptr(),
                g_row_sf.as_mut_ptr(),
                g_row_sdec.as_mut_ptr(),
                g_col_q.as_mut_ptr(),
                g_col_sf.as_mut_ptr(),
                g_col_sdec.as_mut_ptr(),
                x_col_sdec.as_ptr(),
                alpha_wg.as_mut_ptr(),
                1,
                1,
                col_key_g ^ 1,
                col_key_g,
                dev.d_rng_step as *const c_void,
                stream,
                std::ptr::null(),
            );
        }

        let o_chunk = (((16 * 1024 * 1024) / (i * 4)).max(512) / 128 * 128).min(o).max(128).min(o);
        let o_chunk_pad = round_up(o_chunk, 32);
        let dw_strip = DevBuf::alloc(o_chunk_pad * i * 4);
        let single_strip = o_chunk >= o;
        let n_parts = if single_strip {
            (((o * nb).div_ceil(16)).min(82 * 16)).max(1)
        } else {
            82 * 16
        };
        let meta = DevBuf::alloc_zeroed(align256(n_parts * 8));
        let part_cand = meta.ptr;
        let part_err = meta.ptr + (n_parts * 4) as u64;
        let c_pad_m = round_up(m_pad / 16, 4);

        let mut o0 = 0usize;
        while o0 < o {
            let o_len = o_chunk.min(o - o0);
            let o_len_pad = round_up(o_len, 32);
            let g_q_s = g_col_q.ptr + (o0 * (m_pad >> 1)) as u64;
            let g_sf_s = g_col_sf.ptr + ((o0 >> 7) * 128 * c_pad_m) as u64;
            let ws_bytes = unsafe {
                (lib.query_nvfp4_workspace_bytes)(o_len_pad as i32, i as i32, m_pad as i32, 1, 0)
            };
            let ws = if ws_bytes > 0 { Some(DevBuf::alloc(ws_bytes)) } else { None };
            let ws_ptr = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
            let rc = unsafe {
                (lib.nvfp4_gemm)(
                    g_q_s as *const c_void,
                    g_sf_s as *const c_void,
                    alpha_wg.as_ptr(),
                    x_col_q.as_ptr(),
                    x_col_sf.as_ptr(),
                    std::ptr::null(),
                    dw_strip.as_mut_ptr(),
                    std::ptr::null(),
                    o_len_pad as i32,
                    i as i32,
                    m_pad as i32,
                    1, // FP32 output for RHT-64 INT8/64 stash
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            };
            assert_eq!(rc, 0, "launch_nvfp4_gemm_final(os4_wgrad) failed rc={rc}");
            unsafe {
                (lib.rht64_int8_blk64_refl_accum)(
                    dw_strip.as_ptr(),
                    o0 as i32,
                    o_len as i32,
                    i as i32,
                    nb as i32,
                    dw_q as *mut c_void,
                    dw_sc as *mut c_void,
                    part_cand as *mut c_void,
                    part_err as *mut c_void,
                    pair_seed,
                    if is_accum { 1 } else { 0 },
                    if is_odd { 1 } else { 0 },
                    dev.d_rng_step as *const c_void,
                    stream,
                );
            }
            o0 += o_chunk;
        }
        unsafe {
            (lib.finalize_dw_varsub)(
                part_cand as *const c_void,
                part_err as *const c_void,
                n_parts as i32,
                d_norm_sq as *mut c_void,
                d_var_sq as *mut c_void,
                if is_accum { 1 } else { 0 },
                stream,
            );
        }
        return;
    }

    // Default Path B: MXFP8 QMMA.SF -> RHT-64 INT8/64 Reflected SR + VarSub
    let g_row_fp8 = DevBuf::alloc(m_pad * o_pad);
    let g_row_sf = DevBuf::alloc(mxfp8_sf_bytes(m_pad, o_pad));
    let g_col_fp8 = DevBuf::alloc(o_pad * m_pad);
    let g_col_sf = DevBuf::alloc(mxfp8_sf_bytes(o_pad, m_pad));

    let x_row_fp8 = DevBuf::alloc(m_pad * i_pad);
    let x_row_sf = DevBuf::alloc(mxfp8_sf_bytes(m_pad, i_pad));
    let x_col_fp8 = DevBuf::alloc(i_pad * m_pad);
    let x_col_sf = DevBuf::alloc(mxfp8_sf_bytes(i_pad, m_pad));

    unsafe {
        (lib.rht16_dual_symint4_mxfp8)(
            x_bf_ptr as *const c_void,
            m as i32,
            i as i32,
            m_pad as i32,
            i_pad as i32,
            dev.d_amax_scratch as *mut c_void,
            x_row_fp8.as_mut_ptr(),
            x_row_sf.as_mut_ptr(),
            x_col_fp8.as_mut_ptr(),
            x_col_sf.as_mut_ptr(),
            std::ptr::null_mut(),
            0,
            1,
            0, // col_packed_u4 = 0 -> direct MXFP8 column output!
            0,
            col_key_x,
            dev.d_rng_step as *const c_void,
            stream,
            std::ptr::null(),
        );
        (lib.rht16_dual_symint4_mxfp8)(
            g_bf_ptr as *const c_void,
            m as i32,
            o as i32,
            m_pad as i32,
            o_pad as i32,
            dev.d_amax_scratch as *mut c_void,
            g_row_fp8.as_mut_ptr(),
            g_row_sf.as_mut_ptr(),
            g_col_fp8.as_mut_ptr(),
            g_col_sf.as_mut_ptr(),
            std::ptr::null_mut(),
            1,
            1,
            0,
            col_key_g ^ 1,
            col_key_g,
            dev.d_rng_step as *const c_void,
            stream,
            std::ptr::null(),
        );
    }

    if m_pad <= 512 && i.is_multiple_of(64) {
        let n_ctas_fused = nb * o.div_ceil(128);
        let meta = DevBuf::alloc_zeroed(align256(n_ctas_fused * 8));
        let part_cand = meta.ptr;
        let part_err = meta.ptr + (n_ctas_fused * 4) as u64;
        unsafe {
            (lib.qmma_sf_wgrad_rht64_stash)(
                g_col_fp8.as_ptr(),
                g_col_sf.as_ptr(),
                x_col_fp8.as_ptr(),
                x_col_sf.as_ptr(),
                dw_q as *mut c_void,
                dw_sc as *mut c_void,
                part_cand as *mut c_void,
                part_err as *mut c_void,
                o as i32,
                i as i32,
                nb as i32,
                m_pad as i32,
                pair_seed,
                if is_accum { 1 } else { 0 },
                if is_odd { 1 } else { 0 },
                dev.d_rng_step as *const c_void,
                stream,
            );
            (lib.finalize_dw_varsub)(
                part_cand as *const c_void,
                part_err as *const c_void,
                n_ctas_fused as i32,
                d_norm_sq as *mut c_void,
                d_var_sq as *mut c_void,
                if is_accum { 1 } else { 0 },
                stream,
            );
        }
        return;
    }

    let o_chunk = (((16 * 1024 * 1024) / (i * 4)).max(512) / 128 * 128).min(o).max(128).min(o);
    let dw_strip = DevBuf::alloc(o_chunk * i * 4);
    let single_strip = o_chunk >= o;
    let n_parts = if single_strip {
        (((o * nb).div_ceil(16)).min(82 * 16)).max(1)
    } else {
        82 * 16
    };
    let meta = DevBuf::alloc_zeroed(align256(n_parts * 8));
    let part_cand = meta.ptr;
    let part_err = meta.ptr + (n_parts * 4) as u64;
    let c_pad_m = round_up(m_pad / 32, 4);

    let mut o0 = 0usize;
    while o0 < o {
        let o_len = o_chunk.min(o - o0);
        let g_fp8_s = g_col_fp8.ptr + (o0 * m_pad) as u64;
        let g_sf_s = g_col_sf.ptr + ((o0 >> 7) * 128 * c_pad_m) as u64;
        let ws_bytes = unsafe {
            (lib.query_mxfp8_workspace_bytes)(o_len as i32, i as i32, m_pad as i32, 1, 0)
        };
        let ws = if ws_bytes > 0 { Some(DevBuf::alloc(ws_bytes)) } else { None };
        let ws_ptr = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let rc = unsafe {
            (lib.mxfp8_gemm)(
                g_fp8_s as *const c_void,
                g_sf_s as *const c_void,
                x_col_fp8.as_ptr(),
                x_col_sf.as_ptr(),
                dw_strip.as_mut_ptr(),
                std::ptr::null(),
                o_len as i32,
                i as i32,
                m_pad as i32,
                1,
                ws_ptr,
                ws_bytes,
                stream,
            )
        };
        assert_eq!(rc, 0, "launch_mxfp8_gemm_final(os4_wgrad) failed rc={rc}");
        unsafe {
            (lib.rht64_int8_blk64_refl_accum)(
                dw_strip.as_ptr(),
                o0 as i32,
                o_len as i32,
                i as i32,
                nb as i32,
                dw_q as *mut c_void,
                dw_sc as *mut c_void,
                part_cand as *mut c_void,
                part_err as *mut c_void,
                pair_seed,
                if is_accum { 1 } else { 0 },
                if is_odd { 1 } else { 0 },
                dev.d_rng_step as *const c_void,
                stream,
            );
        }
        o0 += o_chunk;
    }
    unsafe {
        (lib.finalize_dw_varsub)(
            part_cand as *const c_void,
            part_err as *const c_void,
            n_parts as i32,
            d_norm_sq as *mut c_void,
            d_var_sq as *mut c_void,
            if is_accum { 1 } else { 0 },
            stream,
        );
    }
}

/// Direct `FP32 [O, I]` gradient stash into `OS4_B32` `RHT-64 + INT8/64` reflected
/// accumulator (used by `grad_accum_materialized` and Eval 5A parity tests).
#[allow(clippy::too_many_arguments)]
pub fn stash_dw_f32_rht64_int8(
    dw_f32_dev: u64,
    rows_o: usize,
    cols_i: usize,
    dw_q_int8: u64,
    dw_sc_bf16: u64,
    d_norm_sq: u64,
    d_var_sq: u64,
    pair_seed: u32,
    is_accum: bool,
    is_odd: bool,
) {
    let lib = os4_ffi::require_lib();
    let dev = os4_ffi::device_handles();
    let stream = os4_ffi::stream();
    let nb = cols_i.div_ceil(64);
    let max_grid = (((rows_o * nb).div_ceil(16)).min(82 * 16)).max(1);
    let meta = DevBuf::alloc_zeroed(align256(max_grid * 8));
    let part_cand = meta.ptr;
    let part_err = meta.ptr + (max_grid * 4) as u64;
    unsafe {
        (lib.rht64_int8_blk64_refl_accum)(
            dw_f32_dev as *const c_void,
            0,
            rows_o as i32,
            cols_i as i32,
            nb as i32,
            dw_q_int8 as *mut c_void,
            dw_sc_bf16 as *mut c_void,
            part_cand as *mut c_void,
            part_err as *mut c_void,
            pair_seed,
            if is_accum { 1 } else { 0 },
            if is_odd { 1 } else { 0 },
            dev.d_rng_step as *const c_void,
            stream,
        );
        (lib.finalize_dw_varsub)(
            part_cand as *const c_void,
            part_err as *const c_void,
            max_grid as i32,
            d_norm_sq as *mut c_void,
            d_var_sq as *mut c_void,
            if is_accum { 1 } else { 0 },
            stream,
        );
    }
}

/// Accumulate a materialized gradient tensor (`grad_ptr`) scaled by `scale`
/// into an OS4 parameter's compressed transient gradient buffer.
pub(crate) fn grad_accum_materialized(param_ptr: i64, grad_ptr: i64, scale: f32) {
    if grad_ptr == 0 {
        return;
    }
    let lib = os4_ffi::require_lib();
    let dev = os4_ffi::device_handles();
    let stream = os4_ffi::stream();

    let (class, rows_o, cols_i, numel, is_accum, is_odd, pair_seed, dw_q, dw_sc, d_norm_sq, d_var_sq) =
        with_store(|s| {
            let key = if s.by_param.contains_key(&param_ptr) {
                param_ptr
            } else {
                let d = NslTensor::from_ptr_ref(param_ptr).data as u64;
                *s.by_data.get(&d).unwrap_or_else(|| {
                    crate::fatal::die(
                        crate::fatal::Fatal::Unsupported,
                        "nsl_os4_grad_accum: parameter not registered in os4_storage",
                    )
                })
            };
            let e = s.by_param.get_mut(&key).unwrap();
            let (ia, io, ps, q, sc, nsq, vsq) = ensure_transient_grad(e);
            (e.class, e.rows_o, e.cols_i, e.numel, ia, io, ps, q, sc, nsq, vsq)
        });

    // Ensure contiguous f32 device grad scaled by `scale`.
    let g_c = crate::tensor::nsl_tensor_contiguous(grad_ptr);
    let g_f32 = {
        let t = NslTensor::from_ptr_ref(g_c);
        if t.dtype == DTYPE_F32 && (scale - 1.0).abs() <= 1e-7 {
            g_c
        } else {
            let w = scale_tensor_gpu(g_c, scale, DTYPE_F32);
            crate::tensor::nsl_tensor_free(g_c);
            w
        }
    };

    match class {
        Os4ParamClass::Os4B32 => {
            // Materialized NSL grad is [I, O]; transpose to physical [O, I].
            let g_t = crate::tensor::nsl_tensor_transpose(g_f32, 0, 1);
            let g_oi = crate::tensor::nsl_tensor_contiguous(g_t);
            crate::tensor::nsl_tensor_free(g_t);
            let oi_ptr = NslTensor::from_ptr_ref(g_oi).data as u64;
            stash_dw_f32_rht64_int8(
                oi_ptr, rows_o, cols_i, dw_q, dw_sc, d_norm_sq, d_var_sq, pair_seed, is_accum,
                is_odd,
            );
            crate::tensor::nsl_tensor_free(g_oi);
            OS4_WGRAD.fetch_add(1, Ordering::Relaxed);
        }
        Os4ParamClass::ExemptInt8 => {
            let g_t = crate::tensor::nsl_tensor_transpose(g_f32, 0, 1);
            let g_oi = crate::tensor::nsl_tensor_contiguous(g_t);
            crate::tensor::nsl_tensor_free(g_t);
            let oi_ptr = NslTensor::from_ptr_ref(g_oi).data as u64;
            let n_parts = ((numel as u64 + 511) / 512).min(82 * 16).max(1) as usize;
            let part_sq = DevBuf::alloc_zeroed(n_parts * 4);
            unsafe {
                (lib.exempt_grad_accum_norm)(
                    oi_ptr as *const c_void,
                    dw_q as *mut c_void,
                    part_sq.as_mut_ptr(),
                    d_norm_sq as *mut c_void,
                    numel as u64,
                    if is_accum { 1 } else { 0 },
                    stream,
                );
            }
            crate::tensor::nsl_tensor_free(g_oi);
            OS4_EXEMPT.fetch_add(1, Ordering::Relaxed);
        }
        Os4ParamClass::TiedInt8 => {
            // Embedding grad is already [V, D]. Chunk in 8192-row slices.
            let g_ptr_dev = NslTensor::from_ptr_ref(g_f32).data as u64;
            let nb = cols_i / 64;
            let v_chunk = 8192usize.min(rows_o);
            let var_part = DevBuf::alloc(82 * 16 * 4);
            let mut v0 = 0usize;
            while v0 < rows_o {
                let v_len = v_chunk.min(rows_o - v0);
                unsafe {
                    (lib.embed_chunk_accum_int8_blk64)(
                        (g_ptr_dev + (v0 * cols_i * 4) as u64) as *const c_void,
                        (dw_q + (v0 * cols_i) as u64) as *mut c_void,
                        (dw_sc + (v0 * nb * 2) as u64) as *mut c_void,
                        d_var_sq as *mut c_void,
                        var_part.as_mut_ptr(),
                        v_len as i32,
                        cols_i as i32,
                        pair_seed ^ (v0 as u32),
                        if is_accum { 1 } else { 0 },
                        if is_odd { 1 } else { 0 },
                        dev.d_rng_step as *const c_void,
                        stream,
                        std::ptr::null(),
                        std::ptr::null(),
                    );
                }
                v0 += v_chunk;
            }
            OS4_TIED_EMB.fetch_add(1, Ordering::Relaxed);
        }
        Os4ParamClass::NormBf16 => {
            let gt = NslTensor::from_ptr_ref(g_f32);
            // Accumulate into FP32 grad buffer via temporary non-owning tensor wrapper.
            let sp = NslTensor::copy_shape([numel as i64].as_ptr(), 1);
            let st = NslTensor::compute_strides(sp, 1);
            let dst_t = NslTensor::publish(Box::new(NslTensor::new(
                dw_q as *mut c_void,
                sp,
                st,
                1,
                numel as i64,
                gt.device,
                DTYPE_F32,
                0,
                0,
            )));
            crate::tensor::nsl_tensor_scalar_mul_add_inplace(dst_t, g_f32, 1.0);
            crate::tensor::nsl_tensor_free(dst_t);
        }
    }
    crate::tensor::nsl_tensor_free(g_f32);
    inner::sync_after_kernel();
}

/// Zero-copy `TiedInt8Embedding` forward lookup (`launch_tied_int8_embed_fwd_final`).
pub(crate) fn tied_int8_embed_fwd(weight_ptr: i64, indices_ptr: i64) -> Option<i64> {
    if !os4_storage::is_active() {
        return None;
    }
    let w = NslTensor::from_ptr_ref(weight_ptr);
    if w.dtype != DTYPE_INT8_FP16_BLK64 || w.device == 0 {
        return None;
    }
    let snap = lookup_weight_snapshot(w.data as u64)?;
    if snap.class != Os4ParamClass::TiedInt8 {
        return None;
    }
    let lib = os4_ffi::require_lib();
    let stream = os4_ffi::stream();

    let idx = NslTensor::from_ptr_ref(indices_ptr);
    let idx_shape = unsafe { std::slice::from_raw_parts(idx.shape, idx.ndim as usize) };
    let t_len = idx.len as usize;
    let mut out_shape = idx_shape.to_vec();
    out_shape.push(snap.cols_i as i64);

    // Zero-copy device i32 path (required for StepGraph capture & zero D2H sync).
    let d_ids_guard: Option<DevBuf>;
    let d_ids_ptr: *const c_void;
    if idx.device > 0 && idx.dtype == crate::tensor::DTYPE_I32 && idx.is_contiguous() {
        d_ids_guard = None;
        d_ids_ptr = idx.data as *const c_void;
    } else {
        let ids_i32_host: Vec<i32> = if idx.device == 0 {
            (0..t_len).map(|k| idx.read_index(k) as i32).collect()
        } else {
            let host_copy = crate::tensor::nsl_tensor_to_device(indices_ptr, 0);
            let ht = NslTensor::from_ptr_ref(host_copy);
            let v = (0..t_len).map(|k| ht.read_index(k) as i32).collect();
            crate::tensor::nsl_tensor_free(host_copy);
            v
        };
        let buf = DevBuf::alloc(t_len * 4);
        inner::memcpy_htod(buf.as_mut_ptr(), ids_i32_host.as_ptr().cast(), t_len * 4);
        d_ids_ptr = buf.as_ptr();
        d_ids_guard = Some(buf);
    }

    let out_bf = DevBuf::alloc(t_len * snap.cols_i * 2);
    unsafe {
        (lib.tied_int8_embed_fwd)(
            d_ids_ptr,
            0, // i32
            snap.w_data as *const c_void,
            snap.w_scale_fp16 as *const c_void,
            out_bf.as_mut_ptr(),
            t_len as i32,
            snap.rows_o as i32,
            snap.cols_i as i32,
            stream,
        );
    }
    drop(d_ids_guard);
    // NSL's forward expects f32 embedding output (before RMSNorm narrows to bf16).
    let (out_ptr, out_data) = new_gpu_tensor(&out_shape, DTYPE_F32, w.device);
    super::gpu_cast_raw_bf16_to_f32(out_bf.ptr, out_data, t_len * snap.cols_i);
    OS4_TIED_EMB.fetch_add(1, Ordering::Relaxed);
    inner::sync_after_kernel();
    Some(out_ptr)
}

/// Sparse CUB radix-sort `TiedInt8` embedding backward directly into the
/// transient `INT8/64` embed gradient buffer (returns true if handled).
pub(crate) fn tied_int8_embed_sparse_accum(
    weight_ptr: i64,
    indices_ptr: i64,
    grad_ptr: i64,
    scale: f32,
) -> bool {
    if !os4_storage::is_active() {
        return false;
    }
    let w = NslTensor::from_ptr_ref(weight_ptr);
    if w.dtype != DTYPE_INT8_FP16_BLK64 || w.device == 0 {
        return false;
    }
    let Some((rows_v, cols_d, is_odd, pair_seed, dw_q, dw_sc, d_var_sq)) = with_store(|s| {
        let &tp = s.by_data.get(&(w.data as u64))?;
        let e = s.by_param.get_mut(&tp)?;
        if e.class != Os4ParamClass::TiedInt8 {
            return None;
        }
        let (_ia, io, ps, q, sc, _nsq, vsq) = ensure_transient_grad(e);
        Some((e.rows_o, e.cols_i, io, ps, q, sc, vsq))
    }) else {
        return false;
    };

    let lib = os4_ffi::require_lib();
    let dev = os4_ffi::device_handles();
    let stream = os4_ffi::stream();

    let idx = NslTensor::from_ptr_ref(indices_ptr);
    let t_len = idx.len as usize;
    if t_len == 0 {
        return true;
    }
    let d_ids_guard: Option<DevBuf>;
    let d_ids_ptr: *const c_void;
    if idx.device > 0 && idx.dtype == crate::tensor::DTYPE_I32 && idx.is_contiguous() {
        d_ids_guard = None;
        d_ids_ptr = idx.data as *const c_void;
    } else {
        let ids_i32_host: Vec<i32> = if idx.device == 0 {
            (0..t_len).map(|k| idx.read_index(k) as i32).collect()
        } else {
            let hc = crate::tensor::nsl_tensor_to_device(indices_ptr, 0);
            let ht = NslTensor::from_ptr_ref(hc);
            let v = (0..t_len).map(|k| ht.read_index(k) as i32).collect();
            crate::tensor::nsl_tensor_free(hc);
            v
        };
        let buf = DevBuf::alloc(t_len * 4);
        inner::memcpy_htod(buf.as_mut_ptr(), ids_i32_host.as_ptr().cast(), t_len * 4);
        d_ids_ptr = buf.as_ptr();
        d_ids_guard = Some(buf);
    }

    let g_scaled = if (scale - 1.0).abs() > 1e-7 {
        Some(scale_tensor_gpu(grad_ptr, scale, DTYPE_F32))
    } else {
        None
    };
    let g_eff = NslTensor::from_ptr_ref(g_scaled.unwrap_or(grad_ptr));
    let grad_is_bf16 = if g_eff.dtype == DTYPE_BF16 { 1 } else { 0 };
    let cub_temp = align256(unsafe {
        (lib.query_sparse_embed_cub_temp_bytes)(t_len as i32, rows_v as i32)
    });
    let sz_t = align256(t_len * 4);
    let scratch = DevBuf::alloc(9 * sz_t + 256 + cub_temp + 4096);
    unsafe {
        (lib.embed_sparse_accum_int8_blk64)(
            d_ids_ptr,
            0, // i32
            g_eff.data as *const c_void,
            grad_is_bf16,
            dw_q as *mut c_void,
            dw_sc as *mut c_void,
            d_var_sq as *mut c_void,
            scratch.as_mut_ptr(),
            cub_temp,
            t_len as i32,
            rows_v as i32,
            cols_d as i32,
            pair_seed,
            if is_odd { 1 } else { 0 },
            dev.d_rng_step as *const c_void,
            stream,
        );
    }
    drop(d_ids_guard);
    if let Some(gs) = g_scaled {
        crate::tensor::nsl_tensor_free(gs);
    }
    OS4_TIED_EMB.fetch_add(1, Ordering::Relaxed);
    inner::sync_after_kernel();
    true
}

/// `16 KB LSE` `8192`-row vocab-chunked `ChunkedInt8CrossEntropy` forward with
/// exact `-100` `ignore_index` masking (`P0-3`).
/// Writes per-token `lse [T]` and scalar mean loss (into `loss_out_dev`, 1 float)
/// plus returns `(loss_f32, inv_valid_f32)` on device pointers.
#[cfg(feature = "test-hooks")]
#[allow(clippy::too_many_arguments)]
pub fn chunked_int8_ce_fwd(
    h_dev: u64,
    h_is_bf16: bool,
    w_int8_dev: u64,
    w_scale_fp16_dev: u64,
    targets_i64_dev: u64,
    t_len: usize,
    v_size: usize,
    d_model: usize,
    ignore_index: i64,
    lse_out_dev: u64,
    loss_scalar_out_dev: u64,
    inv_valid_out_dev: u64,
) {
    let lib = os4_ffi::require_lib();
    let stream = os4_ffi::stream();
    let h_bf_guard = if h_is_bf16 {
        None
    } else {
        let buf = DevBuf::alloc(t_len * d_model * 2);
        unsafe {
            (lib.cast_f32_to_bf16_vec)(
                h_dev as *const c_void,
                buf.as_mut_ptr(),
                (t_len * d_model) as u64,
                stream,
            );
        }
        Some(buf)
    };
    let h_bf_ptr = h_bf_guard.as_ref().map_or(h_dev, |b| b.ptr);

    let nb = d_model / 64;
    let v_chunk = 8192usize.min(v_size);
    let ct_max = 1024usize.min(t_len).max(1);

    // Initialize lse = -inf, tlogits = 0.
    let neg_inf_host = vec![f32::NEG_INFINITY; t_len];
    inner::memcpy_htod(lse_out_dev as *mut c_void, neg_inf_host.as_ptr().cast(), t_len * 4);
    let tlogits = DevBuf::alloc_zeroed(t_len * 4);
    let w_v_buf = DevBuf::alloc(v_chunk * d_model * 2);
    let logits_buf = DevBuf::alloc(ct_max * v_chunk * 2);

    let alpha = 1.0f32;
    let beta = 0.0f32;
    let mut v0 = 0usize;
    while v0 < v_size {
        let v_len = v_chunk.min(v_size - v0);
        unsafe {
            (lib.int8_blk64_dequant)(
                (w_int8_dev + (v0 * d_model) as u64) as *const c_void,
                (w_scale_fp16_dev + (v0 * nb * 2) as u64) as *const c_void,
                w_v_buf.as_mut_ptr(),
                (v_len * nb) as u64,
                1,
                1,
                stream,
            );
        }
        let mut s = 0usize;
        while s < t_len {
            let ct = ct_max.min(t_len - s);
            let ok = unsafe {
                lt_matmul::matmul_bf16(
                    1,
                    0,
                    v_len as i32,
                    ct as i32,
                    d_model as i32,
                    &alpha,
                    w_v_buf.as_ptr(),
                    d_model as i32,
                    (h_bf_ptr + (s * d_model * 2) as u64) as *const c_void,
                    d_model as i32,
                    &beta,
                    logits_buf.as_mut_ptr(),
                    v_len as i32,
                    true,
                )
            };
            assert!(ok, "lt_matmul::matmul_bf16(chunked_int8_ce_fwd) failed");
            unsafe {
                (lib.ce_chunk_lse_fwd)(
                    logits_buf.as_ptr(),
                    (targets_i64_dev + (s * 8) as u64) as *const c_void,
                    ct as i32,
                    v0 as i32,
                    v_len as i32,
                    v_size as i32,
                    ignore_index,
                    (lse_out_dev + (s * 4) as u64) as *mut c_void,
                    (tlogits.ptr + (s * 4) as u64) as *mut c_void,
                    stream,
                );
            }
            s += ct_max;
        }
        v0 += v_chunk;
    }
    unsafe {
        (lib.ce_final_loss)(
            lse_out_dev as *const c_void,
            tlogits.as_ptr(),
            targets_i64_dev as *const c_void,
            loss_scalar_out_dev as *mut c_void,
            inv_valid_out_dev as *mut c_void,
            std::ptr::null(),
            t_len as i32,
            v_size as i32,
            ignore_index,
            stream,
        );
    }
    OS4_TIED_EMB.fetch_add(1, Ordering::Relaxed);
}

/// Vocab-outer `1x` `ChunkedInt8CrossEntropy` backward (`8192`-row vocab slices,
/// exact `-100` `ignore_index` masking, zero `[T, V]` logits allocation).
/// Computes `dx_f32_out [T, D]` and stashes `dW [V, D]` directly into
/// `g_int8_opt / g_sc_opt` (or into `dw_f32_out_opt` when provided).
#[cfg(feature = "test-hooks")]
#[allow(clippy::too_many_arguments)]
pub fn chunked_int8_ce_bwd(
    h_dev: u64,
    h_is_bf16: bool,
    w_int8_dev: u64,
    w_scale_fp16_dev: u64,
    targets_i64_dev: u64,
    lse_dev: u64,
    d_grad_out_dev: u64,
    d_inv_valid_dev: u64,
    t_len: usize,
    v_size: usize,
    d_model: usize,
    ignore_index: i64,
    dx_f32_out_dev: u64,
    g_int8_out: Option<(u64, u64, u64, u32, bool, bool)>, // (g_int8, g_sc, d_var_sq, pair_seed, is_accum, is_odd)
) {
    chunked_int8_ce_bwd_impl(
        h_dev,
        h_is_bf16,
        w_int8_dev,
        w_scale_fp16_dev,
        targets_i64_dev,
        lse_dev,
        d_grad_out_dev,
        d_inv_valid_dev,
        t_len,
        v_size,
        d_model,
        ignore_index,
        dx_f32_out_dev,
        0,
        1.0,
        g_int8_out,
    );
}

#[allow(clippy::too_many_arguments)]
fn chunked_int8_ce_bwd_impl(
    h_dev: u64,
    h_is_bf16: bool,
    w_int8_dev: u64,
    w_scale_fp16_dev: u64,
    targets_i64_dev: u64,
    lse_dev: u64,
    d_grad_out_dev: u64,
    d_inv_valid_dev: u64,
    t_len: usize,
    v_size: usize,
    d_model: usize,
    ignore_index: i64,
    dx_f32_out_dev: u64,
    dw_f32_out_dev: u64,
    alpha_dw: f32,
    g_int8_out: Option<(u64, u64, u64, u32, bool, bool)>,
) {
    let lib = os4_ffi::require_lib();
    let dev = os4_ffi::device_handles();
    let stream = os4_ffi::stream();
    let h_bf_guard = if h_is_bf16 {
        None
    } else {
        let buf = DevBuf::alloc(t_len * d_model * 2);
        unsafe {
            (lib.cast_f32_to_bf16_vec)(
                h_dev as *const c_void,
                buf.as_mut_ptr(),
                (t_len * d_model) as u64,
                stream,
            );
        }
        Some(buf)
    };
    let h_bf_ptr = h_bf_guard.as_ref().map_or(h_dev, |b| b.ptr);

    let nb = d_model / 64;
    let v_chunk = 8192usize.min(v_size);
    let ct_max = 1024usize.min(t_len).max(1);

    if dx_f32_out_dev != 0 {
        inner::memset_d8(dx_f32_out_dev as *mut c_void, t_len * d_model * 4);
    }
    let w_v_buf = DevBuf::alloc(v_chunk * d_model * 2);
    let logits_buf = DevBuf::alloc(ct_max * v_chunk * 2);
    let dw_v_buf = DevBuf::alloc(v_chunk * d_model * 4);
    let var_part = DevBuf::alloc(82 * 16 * 4);

    let alpha = 1.0f32;
    let beta0 = 0.0f32;
    let beta1 = 1.0f32;

    let mut v0 = 0usize;
    while v0 < v_size {
        let v_len = v_chunk.min(v_size - v0);
        unsafe {
            (lib.int8_blk64_dequant)(
                (w_int8_dev + (v0 * d_model) as u64) as *const c_void,
                (w_scale_fp16_dev + (v0 * nb * 2) as u64) as *const c_void,
                w_v_buf.as_mut_ptr(),
                (v_len * nb) as u64,
                1,
                1,
                stream,
            );
        }
        let mut s = 0usize;
        while s < t_len {
            let ct = ct_max.min(t_len - s);
            let h_slice = (h_bf_ptr + (s * d_model * 2) as u64) as *const c_void;
            // Recompute chunk logits [ct, v_len]
            let ok1 = unsafe {
                lt_matmul::matmul_bf16(
                    1,
                    0,
                    v_len as i32,
                    ct as i32,
                    d_model as i32,
                    &alpha,
                    w_v_buf.as_ptr(),
                    d_model as i32,
                    h_slice,
                    d_model as i32,
                    &beta0,
                    logits_buf.as_mut_ptr(),
                    v_len as i32,
                    true,
                )
            };
            assert!(ok1, "lt_matmul(ce_bwd logits) failed");

            // In-place dlogits = (softmax - onehot) * d_grad_out * inv_valid (0 for masked tokens!)
            unsafe {
                (lib.ce_chunk_dlogits_inplace)(
                    logits_buf.as_mut_ptr(),
                    (targets_i64_dev + (s * 8) as u64) as *const c_void,
                    (lse_dev + (s * 4) as u64) as *const c_void,
                    d_grad_out_dev as *const c_void,
                    d_inv_valid_dev as *const c_void,
                    ct as i32,
                    v0 as i32,
                    v_len as i32,
                    v_size as i32,
                    ignore_index,
                    stream,
                );
            }

            // dx[s..s+ct, D] += dlogits[ct, v_len] @ W_v[v_len, D]
            if dx_f32_out_dev != 0 {
                let dx_slice = (dx_f32_out_dev + (s * d_model * 4) as u64) as *mut f32;
                let ok2 = unsafe {
                    lt_matmul::matmul_bf16_f32(
                        0,
                        0,
                        d_model as i32,
                        ct as i32,
                        v_len as i32,
                        &alpha,
                        w_v_buf.as_ptr(),
                        d_model as i32,
                        logits_buf.as_ptr(),
                        v_len as i32,
                        &beta1,
                        dx_slice,
                        d_model as i32,
                    )
                };
                assert!(ok2, "lt_matmul(ce_bwd dx) failed");
            }

            // dw_v[v_len, D] += alpha_dw * dlogits^T[v_len, ct] @ h[ct, D]
            if g_int8_out.is_some() || dw_f32_out_dev != 0 {
                let b_dw = if s == 0 { &beta0 } else { &beta1 };
                let ok3 = unsafe {
                    lt_matmul::matmul_bf16_f32(
                        0,
                        1,
                        d_model as i32,
                        v_len as i32,
                        ct as i32,
                        &alpha_dw,
                        h_slice,
                        d_model as i32,
                        logits_buf.as_ptr(),
                        v_len as i32,
                        b_dw,
                        dw_v_buf.as_mut_ptr() as *mut f32,
                        d_model as i32,
                    )
                };
                assert!(ok3, "lt_matmul(ce_bwd dw) failed");
            }
            s += ct_max;
        }
        if dw_f32_out_dev != 0 {
            inner::memcpy_dtod(
                (dw_f32_out_dev + (v0 * d_model * 4) as u64) as *mut c_void,
                dw_v_buf.as_ptr(),
                v_len * d_model * 4,
            );
        }
        if let Some((g_i8, g_sc, d_var_sq, pair_seed, is_accum, is_odd)) = g_int8_out {
            unsafe {
                (lib.embed_chunk_accum_int8_blk64)(
                    dw_v_buf.as_ptr(),
                    (g_i8 + (v0 * d_model) as u64) as *mut c_void,
                    (g_sc + (v0 * nb * 2) as u64) as *mut c_void,
                    d_var_sq as *mut c_void,
                    var_part.as_mut_ptr(),
                    v_len as i32,
                    d_model as i32,
                    pair_seed ^ (v0 as u32),
                    if is_accum { 1 } else { 0 },
                    if is_odd { 1 } else { 0 },
                    dev.d_rng_step as *const c_void,
                    stream,
                    std::ptr::null(),
                    std::ptr::null(),
                );
            }
        }
        v0 += v_chunk;
    }
    OS4_TIED_EMB.fetch_add(1, Ordering::Relaxed);
}

/// Write per-token `loss_out[i] = lse[i] - tlogits[i]` on GPU (`t_len` floats).
/// Both `lse[i]` and `tlogits[i]` are `0.0f` for masked targets (`ignore_index`).
fn sub_f32_raw(a_dev: u64, b_dev: u64, out_dev: u64, n: usize) {
    let shape = [n as i64];
    let mk = |ptr: u64| {
        let sp = NslTensor::copy_shape(shape.as_ptr(), 1);
        let st = NslTensor::compute_strides(sp, 1);
        NslTensor::publish(Box::new(NslTensor::new(
            ptr as *mut c_void,
            sp,
            st,
            1,
            n as i64,
            1,
            DTYPE_F32,
            0,
            0,
        )))
    };
    let ta = mk(a_dev);
    let tb = mk(b_dev);
    let diff = crate::tensor::arithmetic::nsl_tensor_sub(ta, tb, 0);
    inner::memcpy_dtod(out_dev as *mut c_void, NslTensor::from_ptr_ref(diff).data, n * 4);
    crate::tensor::nsl_tensor_free(diff);
    crate::tensor::nsl_tensor_free(ta);
    crate::tensor::nsl_tensor_free(tb);
}

/// Internal per-token `ChunkedInt8CrossEntropy` forward pass for `@fused_lm_ce`:
/// writes `lse_out_dev [T]` and `loss_out_dev [T]` (`0.0f` on masked tokens).
#[allow(clippy::too_many_arguments)]
fn chunked_int8_ce_per_token_fwd(
    x_f32_dev: u64,
    w_int8_dev: u64,
    w_scale_fp16_dev: u64,
    targets_i64_dev: u64,
    loss_out_dev: u64,
    lse_out_dev: u64,
    t_len: usize,
    v_size: usize,
    d_model: usize,
) {
    let lib = os4_ffi::require_lib();
    let stream = os4_ffi::stream();
    let h_bf = DevBuf::alloc(t_len * d_model * 2);
    unsafe {
        (lib.cast_f32_to_bf16_vec)(
            x_f32_dev as *const c_void,
            h_bf.as_mut_ptr(),
            (t_len * d_model) as u64,
            stream,
        );
    }
    let nb = d_model / 64;
    let v_chunk = 8192usize.min(v_size);
    let ct_max = 1024usize.min(t_len).max(1);

    let neg_inf_host = vec![f32::NEG_INFINITY; t_len];
    inner::memcpy_htod(lse_out_dev as *mut c_void, neg_inf_host.as_ptr().cast(), t_len * 4);
    let tlogits = DevBuf::alloc_zeroed(t_len * 4);
    let w_v_buf = DevBuf::alloc(v_chunk * d_model * 2);
    let logits_buf = DevBuf::alloc(ct_max * v_chunk * 2);

    let alpha = 1.0f32;
    let beta = 0.0f32;
    let mut v0 = 0usize;
    while v0 < v_size {
        let v_len = v_chunk.min(v_size - v0);
        unsafe {
            (lib.int8_blk64_dequant)(
                (w_int8_dev + (v0 * d_model) as u64) as *const c_void,
                (w_scale_fp16_dev + (v0 * nb * 2) as u64) as *const c_void,
                w_v_buf.as_mut_ptr(),
                (v_len * nb) as u64,
                1,
                1,
                stream,
            );
        }
        let mut s = 0usize;
        while s < t_len {
            let ct = ct_max.min(t_len - s);
            let ok = unsafe {
                lt_matmul::matmul_bf16(
                    1,
                    0,
                    v_len as i32,
                    ct as i32,
                    d_model as i32,
                    &alpha,
                    w_v_buf.as_ptr(),
                    d_model as i32,
                    (h_bf.ptr + (s * d_model * 2) as u64) as *const c_void,
                    d_model as i32,
                    &beta,
                    logits_buf.as_mut_ptr(),
                    v_len as i32,
                    true,
                )
            };
            assert!(ok, "lt_matmul(fused_lce_os4 fwd) failed");
            unsafe {
                (lib.ce_chunk_lse_fwd)(
                    logits_buf.as_ptr(),
                    (targets_i64_dev + (s * 8) as u64) as *const c_void,
                    ct as i32,
                    v0 as i32,
                    v_len as i32,
                    v_size as i32,
                    crate::fused_linear_ce::FUSED_IGNORE_INDEX,
                    (lse_out_dev + (s * 4) as u64) as *mut c_void,
                    (tlogits.ptr + (s * 4) as u64) as *mut c_void,
                    stream,
                );
            }
            s += ct_max;
        }
        v0 += v_chunk;
    }
    sub_f32_raw(lse_out_dev, tlogits.ptr, loss_out_dev, t_len);
    OS4_TIED_EMB.fetch_add(1, Ordering::Relaxed);
}

/// Runtime hook for `nsl_fused_linear_ce_forward_gemm` when `w_ptr` is an OS4 `TiedInt8` weight.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_lce_forward_gemm_os4(
    x_ptr: u64,
    w_ptr: u64,
    targets_ptr: u64,
    loss_out_ptr: u64,
    lse_out_ptr: u64,
    rows: usize,
    v: usize,
    h: usize,
    has_bias: bool,
) -> Option<i64> {
    if !os4_storage::is_active() || has_bias {
        return None;
    }
    let snap = lookup_weight_snapshot(w_ptr)?;
    if snap.class != Os4ParamClass::TiedInt8 || snap.rows_o != v || snap.cols_i != h {
        return None;
    }
    chunked_int8_ce_per_token_fwd(
        x_ptr,
        snap.w_data,
        snap.w_scale_fp16,
        targets_ptr,
        loss_out_ptr,
        lse_out_ptr,
        rows,
        v,
        h,
    );
    inner::sync_after_kernel();
    Some(0)
}

/// Runtime hook for `nsl_fused_linear_ce_backward_gemm` / `_backward_gemm_acc`
/// when `w_ptr` is an OS4 `TiedInt8` weight. If `stash_into_os4` is true, `dW` is
/// stashed directly into `TiedInt8`'s transient `INT8/64` grad buffer (0 f32 `[V, H]`!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_lce_backward_gemm_os4(
    grad_output: f32,
    x_ptr: u64,
    w_ptr: u64,
    targets_ptr: u64,
    lse_ptr: u64,
    dx_out_ptr: u64,
    dw_f32_out_ptr: u64,
    rows: usize,
    v: usize,
    h: usize,
    num_valid: i64,
    has_bias: bool,
    dw_alpha: f32,
    stash_into_os4: bool,
) -> Option<i64> {
    if !os4_storage::is_active() || has_bias {
        return None;
    }
    let (w_data, w_sc, g_int8_out) = with_store(|s| {
        let &tp = s.by_data.get(&w_ptr)?;
        let e = s.by_param.get_mut(&tp)?;
        if e.class != Os4ParamClass::TiedInt8 || e.rows_o != v || e.cols_i != h {
            return None;
        }
        let g_out = if stash_into_os4 {
            let (ia, io, ps, q, sc, _nsq, vsq) = ensure_transient_grad(e);
            Some((q, sc, vsq, ps, ia, io))
        } else {
            None
        };
        Some((e.w_data, e.w_scale_fp16, g_out))
    })?;

    let d_go = DevBuf::alloc(4);
    let d_inv = DevBuf::alloc(4);
    let inv_valid = if num_valid > 0 { 1.0f32 / (num_valid as f32) } else { 0.0f32 };
    inner::memcpy_htod(d_go.as_mut_ptr(), (&grad_output as *const f32).cast(), 4);
    inner::memcpy_htod(d_inv.as_mut_ptr(), (&inv_valid as *const f32).cast(), 4);

    chunked_int8_ce_bwd_impl(
        x_ptr,
        false,
        w_data,
        w_sc,
        targets_ptr,
        lse_ptr,
        d_go.ptr,
        d_inv.ptr,
        rows,
        v,
        h,
        crate::fused_linear_ce::FUSED_IGNORE_INDEX,
        dx_out_ptr,
        if stash_into_os4 { 0 } else { dw_f32_out_ptr },
        dw_alpha,
        g_int8_out,
    );
    inner::sync_after_kernel();
    Some(0)
}

/// Runtime hook for `nsl_fused_linear_ce_forward_gemm_grad` when `w_ptr` is an
/// OS4 `TiedInt8` weight: computes per-token `loss_out`, `dx_out`, and stashes
/// `dW` directly into `TiedInt8`'s transient `INT8/64` grad buffer (0 f32 `[V, H]`!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_lce_forward_gemm_grad_os4(
    x_ptr: u64,
    w_ptr: u64,
    targets_ptr: u64,
    loss_out_ptr: u64,
    dx_out_ptr: u64,
    rows: usize,
    v: usize,
    h: usize,
    num_valid: i64,
    grad_output: f32,
    dw_alpha: f32,
) -> Option<i64> {
    if !os4_storage::is_active() {
        return None;
    }
    let (w_data, w_sc, g_out) = with_store(|s| {
        let &tp = s.by_data.get(&w_ptr)?;
        let e = s.by_param.get_mut(&tp)?;
        if e.class != Os4ParamClass::TiedInt8 || e.rows_o != v || e.cols_i != h {
            return None;
        }
        let (ia, io, ps, q, sc, _nsq, vsq) = ensure_transient_grad(e);
        Some((e.w_data, e.w_scale_fp16, (q, sc, vsq, ps, ia, io)))
    })?;

    let lse_buf = DevBuf::alloc(rows * 4);
    chunked_int8_ce_per_token_fwd(
        x_ptr,
        w_data,
        w_sc,
        targets_ptr,
        loss_out_ptr,
        lse_buf.ptr,
        rows,
        v,
        h,
    );

    let d_go = DevBuf::alloc(4);
    let d_inv = DevBuf::alloc(4);
    let inv_valid = if num_valid > 0 { 1.0f32 / (num_valid as f32) } else { 0.0f32 };
    inner::memcpy_htod(d_go.as_mut_ptr(), (&grad_output as *const f32).cast(), 4);
    inner::memcpy_htod(d_inv.as_mut_ptr(), (&inv_valid as *const f32).cast(), 4);

    chunked_int8_ce_bwd_impl(
        x_ptr,
        false,
        w_data,
        w_sc,
        targets_ptr,
        lse_buf.ptr,
        d_go.ptr,
        d_inv.ptr,
        rows,
        v,
        h,
        crate::fused_linear_ce::FUSED_IGNORE_INDEX,
        dx_out_ptr,
        0,
        dw_alpha,
        Some(g_out),
    );
    inner::sync_after_kernel();
    Some(0)
}

/// Fused FP8-saved RMSNorm forward for `NormBf16` weights (`DTYPE_BF16`).
pub(crate) fn rmsnorm_fwd(x_ptr: i64, gamma_ptr: i64, eps: f32, out_tag: u16) -> Option<i64> {
    if !os4_storage::is_os4_norm(gamma_ptr) {
        return None;
    }
    let tx = NslTensor::from_ptr_ref(x_ptr);
    let tg = NslTensor::from_ptr_ref(gamma_ptr);
    if tx.device == 0 || tg.device != tx.device || !tx.is_contiguous() || tx.ndim == 0 {
        return None;
    }
    let x_shape = unsafe { std::slice::from_raw_parts(tx.shape, tx.ndim as usize) };
    let h = *x_shape.last()? as usize;
    let m = (tx.len as usize) / h;
    let lib = os4_ffi::require_lib();
    let stream = os4_ffi::stream();

    let (x_bf_ptr, _x_guard) = ensure_bf16_operand(tx, m * h);
    let out_bf = DevBuf::alloc(m * h * 2);
    let x_fp8 = inner::alloc_managed(m * h) as u64;
    let row_sc = inner::alloc_managed(m * 2) as u64;
    unsafe {
        (lib.fp8_saved_rmsnorm_fwd)(
            x_bf_ptr as *const c_void,
            1, // x_is_bf16
            tg.data as *const c_void,
            if tg.dtype == DTYPE_BF16 { 1 } else { 0 },
            m as i32,
            h as i32,
            eps,
            out_bf.as_mut_ptr(),
            x_fp8 as *mut c_void,
            row_sc as *mut c_void,
            stream,
        );
    }

    let (out_ptr, out_data) = new_gpu_tensor(x_shape, out_tag, tx.device);
    if out_tag == DTYPE_BF16 {
        inner::memcpy_dtod(out_data as *mut c_void, out_bf.as_ptr(), m * h * 2);
    } else {
        super::gpu_cast_raw_bf16_to_f32(out_bf.ptr, out_data, m * h);
    }
    // Keep saved FP8 activation keyed by input pointer for matching backward (optional reuse).
    let mut g = SAVED_NORM_ACTS.lock().unwrap_or_else(|p| p.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(old) = map.insert(
        tx.data as u64,
        SavedNormAct { x_fp8, row_sc, m, h },
    ) {
        inner::free_managed(old.x_fp8 as *mut c_void);
        inner::free_managed(old.row_sc as *mut c_void);
    }
    inner::sync_after_kernel();
    Some(out_ptr)
}

/// Fused FP8-saved RMSNorm backward returning `(dx_ptr, dgamma_f32_ptr)` for `NormBf16`.
pub(crate) fn rmsnorm_bwd(
    grad_out_ptr: i64,
    x_ptr: i64,
    gamma_ptr: i64,
    eps: f32,
    out_dx_tag: u16,
) -> Option<(i64, i64)> {
    if !os4_storage::is_os4_norm(gamma_ptr) {
        return None;
    }
    let tgo = NslTensor::from_ptr_ref(grad_out_ptr);
    let tx = NslTensor::from_ptr_ref(x_ptr);
    let tg = NslTensor::from_ptr_ref(gamma_ptr);
    if tx.device == 0 || tg.device != tx.device || tgo.device != tx.device {
        return None;
    }
    let x_shape = unsafe { std::slice::from_raw_parts(tx.shape, tx.ndim as usize) };
    let h = *x_shape.last()? as usize;
    let m = (tx.len as usize) / h;

    let saved = {
        let mut g = SAVED_NORM_ACTS.lock().unwrap_or_else(|p| p.into_inner());
        g.as_mut().and_then(|map| map.remove(&(tx.data as u64)))
    };

    let lib = os4_ffi::require_lib();
    let stream = os4_ffi::stream();
    let (go_bf_ptr, _go_guard) = ensure_bf16_operand(tgo, m * h);

    let (x_fp8, row_sc, owns_fp8) = if let Some(s) = saved
        && s.m == m
        && s.h == h
    {
        (s.x_fp8, s.row_sc, true)
    } else {
        if let Some(s) = saved {
            inner::free_managed(s.x_fp8 as *mut c_void);
            inner::free_managed(s.row_sc as *mut c_void);
        }
        let (x_bf_ptr, _xg) = ensure_bf16_operand(tx, m * h);
        let xf = inner::alloc_managed(m * h) as u64;
        let rs = inner::alloc_managed(m * 2) as u64;
        let dummy = DevBuf::alloc(m * h * 2);
        unsafe {
            (lib.fp8_saved_rmsnorm_fwd)(
                x_bf_ptr as *const c_void,
                1,
                tg.data as *const c_void,
                if tg.dtype == DTYPE_BF16 { 1 } else { 0 },
                m as i32,
                h as i32,
                eps,
                dummy.as_mut_ptr(),
                xf as *mut c_void,
                rs as *mut c_void,
                stream,
            );
        }
        (xf, rs, true)
    };

    let dx_bf = DevBuf::alloc(m * h * 2);
    let n_ctas = m.min(1024).max(1);
    let part_dw = DevBuf::alloc(n_ctas * h * 4);
    let (dgamma_ptr, dgamma_data) = new_gpu_tensor(&[h as i64], DTYPE_F32, tx.device);

    unsafe {
        (lib.fp8_saved_rmsnorm_bwd)(
            go_bf_ptr as *const c_void,
            1,
            x_fp8 as *const c_void,
            row_sc as *const c_void,
            tg.data as *const c_void,
            if tg.dtype == DTYPE_BF16 { 1 } else { 0 },
            m as i32,
            h as i32,
            eps,
            dx_bf.as_mut_ptr(),
            part_dw.as_mut_ptr(),
            dgamma_data as *mut c_void,
            std::ptr::null_mut(),
            stream,
        );
    }
    if owns_fp8 {
        inner::free_managed(x_fp8 as *mut c_void);
        inner::free_managed(row_sc as *mut c_void);
    }

    let (dx_ptr, dx_data) = new_gpu_tensor(x_shape, out_dx_tag, tx.device);
    if out_dx_tag == DTYPE_BF16 {
        inner::memcpy_dtod(dx_data as *mut c_void, dx_bf.as_ptr(), m * h * 2);
    } else {
        super::gpu_cast_raw_bf16_to_f32(dx_bf.ptr, dx_data, m * h);
    }
    inner::sync_after_kernel();
    Some((dx_ptr, dgamma_ptr))
}

/// Allocate lazy 4-bit PrecondQMCAdamW (or 8.25-bit Muon) persistent optimizer
/// state for one OS4 parameter under `SurfaceTag::OptimM` / `SurfaceTag::OptimV`.
fn ensure_opt_state(e: &mut Os4Entry, use_muon: bool) {
    if e.m_q != 0 {
        return;
    }
    let _pool = PoolGuard::new(AllocPool::Persistent);
    match e.class {
        Os4ParamClass::Os4B32 | Os4ParamClass::ExemptInt8 => {
            if use_muon && e.cols_i.is_multiple_of(64) {
                // PrecondQMCMuonHybrid: INT8 blk-64 momentum ONLY, ZERO v/s!
                let _s = SurfaceGuard::new(SurfaceTag::OptimM);
                e.m_q = inner::alloc_managed(e.numel) as u64;
                e.m_sc = inner::alloc_managed((e.numel / 64) * 2) as u64;
                inner::memset_d8(e.m_q as *mut c_void, e.numel);
                inner::memset_d8(e.m_sc as *mut c_void, (e.numel / 64) * 2);
                e.s_q = 0;
                e.s_sc = 0;
                e.opt_is_muon = true;
            } else {
                // PrecondQMCAdamWv14: 4.25b m_tilde (blk64) + 4.125b LOG_S_16_ZP s (blk128)
                {
                    let _s = SurfaceGuard::new(SurfaceTag::OptimM);
                    e.m_q = inner::alloc_managed(e.numel / 2) as u64;
                    e.m_sc = inner::alloc_managed((e.numel / 64) * 2) as u64;
                    inner::memset_d8(e.m_q as *mut c_void, e.numel / 2);
                    inner::memset_d8(e.m_sc as *mut c_void, (e.numel / 64) * 2);
                }
                {
                    let _s = SurfaceGuard::new(SurfaceTag::OptimV);
                    e.s_q = inner::alloc_managed(e.numel / 2) as u64;
                    e.s_sc = inner::alloc_managed((e.numel / 128) * 2) as u64;
                    inner::memset_d8(e.s_q as *mut c_void, e.numel / 2);
                    inner::memset_d8(e.s_sc as *mut c_void, (e.numel / 128) * 2);
                }
                e.opt_is_muon = false;
            }
        }
        Os4ParamClass::TiedInt8 => {
            // Embed: 4.125b m_tilde (blk128) + 4.125b s (blk128)
            {
                let _s = SurfaceGuard::new(SurfaceTag::OptimM);
                e.m_q = inner::alloc_managed(e.numel / 2) as u64;
                e.m_sc = inner::alloc_managed((e.numel / 128) * 2) as u64;
                inner::memset_d8(e.m_q as *mut c_void, e.numel / 2);
                inner::memset_d8(e.m_sc as *mut c_void, (e.numel / 128) * 2);
            }
            {
                let _s = SurfaceGuard::new(SurfaceTag::OptimV);
                e.s_q = inner::alloc_managed(e.numel / 2) as u64;
                e.s_sc = inner::alloc_managed((e.numel / 128) * 2) as u64;
                inner::memset_d8(e.s_q as *mut c_void, e.numel / 2);
                inner::memset_d8(e.s_sc as *mut c_void, (e.numel / 128) * 2);
            }
            e.opt_is_muon = false;
        }
        Os4ParamClass::NormBf16 => {
            {
                let _s = SurfaceGuard::new(SurfaceTag::OptimM);
                e.m_q = inner::alloc_managed(e.numel * 4) as u64; // FP32 m
                inner::memset_d8(e.m_q as *mut c_void, e.numel * 4);
            }
            {
                let _s = SurfaceGuard::new(SurfaceTag::OptimV);
                e.s_q = inner::alloc_managed(e.numel * 4) as u64; // FP32 v
                inner::memset_d8(e.s_q as *mut c_void, e.numel * 4);
            }
            e.opt_is_muon = false;
        }
    }
}

fn build_opt_hparams(
    step_t: u64,
    rng_step: u32,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    wd: f64,
    grad_clip: f64,
    lr_muon: f64,
) -> OptHParamsFinal {
    let t = step_t.max(1) as i32;
    let bc1 = 1.0 - beta1.powi(t);
    let bc2_sqrt = (1.0 - beta2.powi(t)).sqrt();
    let inv_log2_step = 14.0f64 / (1.5f64 * 10.0f64.log2());
    let step_off_i32 = (step_t as u32).wrapping_mul(QMC_GOLDEN_U32) as i32;
    let iid_step_key = (step_t as u32).wrapping_mul(0x9E37_79B9);
    let clip = if grad_clip.is_finite() && grad_clip > 0.0 && grad_clip < 1e9 {
        grad_clip as f32
    } else {
        1e9_f32
    };
    let lr_m = if lr_muon > 0.0 { lr_muon } else { lr };
    OptHParamsFinal {
        lr: lr as f32,
        wd_factor: (1.0 - lr * wd) as f32,
        b1: beta1 as f32,
        one_m_b1: (1.0 - beta1) as f32,
        b2: beta2 as f32,
        one_m_b2: (1.0 - beta2) as f32,
        eps: eps as f32,
        bc1: bc1 as f32,
        bc2_sqrt: bc2_sqrt as f32,
        inv_log2_step: inv_log2_step as f32,
        step_off_i32,
        iid_step_key,
        max_grad_norm: clip,
        rng_step,
        lr_muon: lr_m as f32,
        wd_factor_muon: (1.0 - lr_m * wd) as f32,
    }
}

fn upload_opt_hparams_pair(
    lib: &os4_ffi::Os4Lib,
    dev: os4_ffi::Os4DevHandles,
    hp: &OptHParamsFinal,
    stream: os4_ffi::CudaStream,
) {
    let hp_nodecay = OptHParamsFinal {
        wd_factor: 1.0,
        wd_factor_muon: 1.0,
        ..*hp
    };
    unsafe {
        (lib.write_opt_hparams)(
            dev.d_hp as *mut c_void,
            hp,
            dev.d_rng_step as *mut c_void,
            stream,
        );
        (lib.write_opt_hparams)(
            dev.d_hp_nodecay as *mut c_void,
            &hp_nodecay,
            std::ptr::null_mut(),
            stream,
        );
    }
}

/// Called by `cuda/step_graph.rs` before replaying a captured graph so
/// `OptHParamsFINAL` (both decayed & no-decay slots) and on-device `d_rng_step`
/// advance cleanly (zero graph SR key reuse!).
///
/// Note on `lr`: `driver.rs` passes `lr_var` into `nsl_step_graph_begin`. For
/// `Muon`, `lr_var` IS `lr_muon` (while `s.last_lr` recorded `lr_adamw` and
/// `s.last_lr_muon` recorded `lr_muon`), so recover `lr_adamw = lr * (last_lr / last_lr_muon)`.
pub(crate) fn refresh_graph_hparams(lr: f64) {
    if !os4_storage::is_active() {
        return;
    }
    let lib = os4_ffi::require_lib();
    let dev = os4_ffi::device_handles();
    let stream = os4_ffi::stream();
    let hp = with_store(|s| {
        s.opt_step_t += 1;
        s.rng_step = s.rng_step.wrapping_add(1);
        let (lr_adamw, lr_muon) = if s.last_is_muon && s.last_lr_muon > 0.0 {
            (lr * (s.last_lr / s.last_lr_muon), lr)
        } else {
            (lr, lr)
        };
        build_opt_hparams(
            s.opt_step_t,
            s.rng_step,
            lr_adamw,
            s.last_b1,
            s.last_b2,
            s.last_eps,
            s.last_wd,
            s.last_grad_clip,
            lr_muon,
        )
    });
    upload_opt_hparams_pair(lib, dev, &hp, stream);
}

/// Execute one unified zero-master optimizer step across all active OS4 parameters
/// (`opt_kind == 0`: `PrecondQMCAdamWv14`; `opt_kind == 1`: `PrecondQMCMuonHybrid`),
/// honoring `decay_exempt_list` / `exempt_non_rank2` via `d_hp` vs `d_hp_nodecay`,
/// then freeing transient compressed gradient accumulators (`0.00 MiB` resting grads
/// outside active `StepGraph` lifetimes!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn opt_step(
    param_list: i64,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    wd: f64,
    grad_clip: f64,
    lr_muon: f64,
    opt_kind: i64,
    decay_exempt_list: i64,
    muon_momentum: f64,
    ns_steps_arg: i64,
    exempt_non_rank2: bool,
) {
    if !os4_storage::is_active() {
        return;
    }
    let lib = os4_ffi::require_lib();
    let dev = os4_ffi::device_handles();
    let stream = os4_ffi::stream();
    let is_muon = opt_kind == 1;

    // 0. Build set of decay-exempt parameter handles from `decay_exempt_list` (parallel to `param_list`).
    let mut decay_exempt_ptrs: HashSet<i64> = HashSet::new();
    if param_list != 0 && decay_exempt_list != 0 {
        let params = crate::list::NslList::from_ptr(param_list);
        let flags = crate::list::NslList::from_ptr(decay_exempt_list);
        let n = (params.len as usize).min(flags.len as usize);
        for i in 0..n {
            if flags.peek(i) != 0 {
                decay_exempt_ptrs.insert(params.share(i));
            }
        }
    }

    // 1. Advance step counter & upload 64-byte OptHParamsFINAL (+ no-decay twin)
    // and device d_rng_step. Under StepGraph capture, record hparams only —
    // `step_graph_end` and `Action::Replay` call `refresh_graph_hparams(lr)`
    // right before each `cuGraphLaunch`.
    let capturing = super::step_graph::is_capturing();
    let hp = with_store(|s| {
        if !capturing {
            s.opt_step_t += 1;
            s.rng_step = s.rng_step.wrapping_add(1);
        }
        s.last_lr = lr;
        s.last_lr_muon = if lr_muon > 0.0 { lr_muon } else { lr };
        s.last_wd = wd;
        s.last_b1 = beta1;
        s.last_b2 = beta2;
        s.last_eps = eps;
        s.last_grad_clip = grad_clip;
        s.last_is_muon = is_muon;
        build_opt_hparams(
            s.opt_step_t.max(1),
            s.rng_step,
            lr,
            beta1,
            beta2,
            eps,
            wd,
            grad_clip,
            lr_muon,
        )
    });
    if !capturing {
        upload_opt_hparams_pair(lib, dev, &hp, stream);
    }

    // 2. Collect active gradient descriptors + lazily allocate persistent 4-bit/Muon states.
    // Split decayed vs no-decay descriptors so `no_decay=[...]` roles are honored exactly.
    let mut scalar_sq_ptrs: Vec<u64> = Vec::new();
    let mut norm_grad_descs: Vec<NormGradDescFinal> = Vec::new();
    let mut os4_adam_decay: Vec<Os4OptDescFinal> = Vec::new();
    let mut os4_adam_decay_chunks: u64 = 0;
    let mut os4_adam_nodecay: Vec<Os4OptDescFinal> = Vec::new();
    let mut os4_adam_nodecay_chunks: u64 = 0;
    let mut int8_adam_decay: Vec<Int8OptDescFinal> = Vec::new();
    let mut int8_adam_decay_chunks: u64 = 0;
    let mut int8_adam_nodecay: Vec<Int8OptDescFinal> = Vec::new();
    let mut int8_adam_nodecay_chunks: u64 = 0;
    let mut norm_descs: Vec<NormDescFinal> = Vec::new();
    let mut muon_buckets: HashMap<(usize, usize, bool), Vec<MuonMatDescFinal>> = HashMap::new();
    let mut embed_norm_jobs: Vec<(u64, u64, u64, u64, u64)> = Vec::new();

    with_store(|s| {
        let order = s.order.clone();
        for tp in order {
            let Some(e) = s.by_param.get_mut(&tp) else {
                continue;
            };
            if !e.grad_active {
                continue;
            }
            let is_decay_exempt = decay_exempt_ptrs.contains(&tp)
                || (exempt_non_rank2 && e.logical_shape.len() != 2);
            let use_muon_here = is_muon
                && matches!(e.class, Os4ParamClass::Os4B32 | Os4ParamClass::ExemptInt8)
                && e.cols_i.is_multiple_of(64);
            ensure_opt_state(e, use_muon_here);

            match e.class {
                Os4ParamClass::Os4B32 => {
                    scalar_sq_ptrs.push(e.d_norm_sq);
                    if e.opt_is_muon {
                        muon_buckets
                            .entry((e.rows_o, e.cols_i, is_decay_exempt))
                            .or_default()
                            .push(MuonMatDescFinal {
                                w_ptr: e.w_data as *mut c_void,
                                w_scale: e.w_scale_fp16 as *mut c_void,
                                dw_q: e.dw_q as *const c_void,
                                dw_sc: e.dw_sc as *const c_void,
                                m_q: e.m_q as *mut c_void,
                                m_sc: e.m_sc as *mut c_void,
                                layer_seed: e.layer_seed,
                                has_state: if e.has_opt_state { 1 } else { 0 },
                                is_exempt: 0,
                                _pad: 0,
                            });
                    } else {
                        let nc = (e.numel / 128) as u64;
                        let (descs, chunks) = if is_decay_exempt {
                            (&mut os4_adam_nodecay, &mut os4_adam_nodecay_chunks)
                        } else {
                            (&mut os4_adam_decay, &mut os4_adam_decay_chunks)
                        };
                        descs.push(Os4OptDescFinal {
                            w_packed: e.w_data as *mut c_void,
                            w_scale_fp16: e.w_scale_fp16 as *mut c_void,
                            dw_q_int8: e.dw_q as *const c_void,
                            dw_sc_bf16: e.dw_sc as *const c_void,
                            m_q: e.m_q as *mut c_void,
                            m_sc: e.m_sc as *mut c_void,
                            s_q: e.s_q as *mut c_void,
                            s_sc: e.s_sc as *mut c_void,
                            chunk_start: *chunks,
                            n_chunks: nc,
                            layer_seed: e.layer_seed,
                            has_state: if e.has_opt_state { 1 } else { 0 },
                        });
                        *chunks += nc;
                    }
                }
                Os4ParamClass::ExemptInt8 => {
                    scalar_sq_ptrs.push(e.d_norm_sq);
                    if e.opt_is_muon {
                        muon_buckets
                            .entry((e.rows_o, e.cols_i, is_decay_exempt))
                            .or_default()
                            .push(MuonMatDescFinal {
                                w_ptr: e.w_data as *mut c_void,
                                w_scale: e.w_scale_fp16 as *mut c_void,
                                dw_q: e.dw_q as *const c_void,
                                dw_sc: std::ptr::null(),
                                m_q: e.m_q as *mut c_void,
                                m_sc: e.m_sc as *mut c_void,
                                layer_seed: e.layer_seed,
                                has_state: if e.has_opt_state { 1 } else { 0 },
                                is_exempt: 1,
                                _pad: 0,
                            });
                    } else {
                        let nc = (e.numel / 128) as u64;
                        let (descs, chunks) = if is_decay_exempt {
                            (&mut int8_adam_nodecay, &mut int8_adam_nodecay_chunks)
                        } else {
                            (&mut int8_adam_decay, &mut int8_adam_decay_chunks)
                        };
                        descs.push(Int8OptDescFinal {
                            w_int8: e.w_data as *mut c_void,
                            w_scale_fp16: e.w_scale_fp16 as *mut c_void,
                            grad_ptr: e.dw_q as *const c_void,
                            grad_sc: std::ptr::null(),
                            m_q: e.m_q as *mut c_void,
                            m_sc: e.m_sc as *mut c_void,
                            s_q: e.s_q as *mut c_void,
                            s_sc: e.s_sc as *mut c_void,
                            chunk_start: *chunks,
                            n_chunks: nc,
                            idx_start: 0,
                            layer_seed: e.layer_seed,
                            is_embed: 0,
                            has_state: if e.has_opt_state { 1 } else { 0 },
                        });
                        *chunks += nc;
                    }
                }
                Os4ParamClass::TiedInt8 => {
                    let n_blk64 = (e.numel / 64) as u64;
                    embed_norm_jobs.push((e.dw_q, e.dw_sc, n_blk64, e.d_var_sq, e.d_norm_sq));
                    scalar_sq_ptrs.push(e.d_norm_sq);
                    let nc = (e.numel / 128) as u64;
                    let (descs, chunks) = if is_decay_exempt {
                        (&mut int8_adam_nodecay, &mut int8_adam_nodecay_chunks)
                    } else {
                        (&mut int8_adam_decay, &mut int8_adam_decay_chunks)
                    };
                    descs.push(Int8OptDescFinal {
                        w_int8: e.w_data as *mut c_void,
                        w_scale_fp16: e.w_scale_fp16 as *mut c_void,
                        grad_ptr: e.dw_q as *const c_void,
                        grad_sc: e.dw_sc as *const c_void,
                        m_q: e.m_q as *mut c_void,
                        m_sc: e.m_sc as *mut c_void,
                        s_q: e.s_q as *mut c_void,
                        s_sc: e.s_sc as *mut c_void,
                        chunk_start: *chunks,
                        n_chunks: nc,
                        idx_start: 0,
                        layer_seed: e.layer_seed,
                        is_embed: 1,
                        has_state: if e.has_opt_state { 1 } else { 0 },
                    });
                    *chunks += nc;
                }
                Os4ParamClass::NormBf16 => {
                    norm_grad_descs.push(NormGradDescFinal {
                        grad: e.dw_q as *const c_void,
                        n: e.numel as i32,
                        is_bf16: 0,
                    });
                    norm_descs.push(NormDescFinal {
                        param: e.w_data as *mut c_void,
                        grad: e.dw_q as *const c_void,
                        m: e.m_q as *mut f32,
                        v: e.s_q as *mut f32,
                        n: e.numel as i32,
                        layer_seed: e.layer_seed,
                        has_state: if e.has_opt_state { 1 } else { 0 },
                        grad_is_bf16: 0,
                    });
                }
            }
            e.has_opt_state = true;
        }
    });

    // 3. Finalize VarSub norm_sq for any TiedInt8 embeddings.
    if !embed_norm_jobs.is_empty() {
        let tmp_parts = DevBuf::alloc(82 * 8 * 4);
        for (g_i8, g_sc, n_blk64, d_var_sq, d_norm_sq) in embed_norm_jobs {
            unsafe {
                (lib.embed_grad_norm_sq_int8_blk64)(
                    g_i8 as *const c_void,
                    g_sc as *const c_void,
                    n_blk64,
                    d_var_sq as *const c_void,
                    tmp_parts.as_mut_ptr(),
                    d_norm_sq as *mut c_void,
                    stream,
                );
            }
        }
    }

    // 4. Zero-sync global VarSub-corrected grad norm & clip_s on device.
    let n_sc = scalar_sq_ptrs.len();
    let n_ng = norm_grad_descs.len();
    if n_sc > 0 || n_ng > 0 {
        let sc_bytes = align256(n_sc.max(1) * std::mem::size_of::<u64>());
        let ng_bytes = align256(n_ng.max(1) * std::mem::size_of::<NormGradDescFinal>());
        let mut host_buf = vec![0u8; sc_bytes + ng_bytes];
        if n_sc > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    scalar_sq_ptrs.as_ptr() as *const u8,
                    host_buf.as_mut_ptr(),
                    n_sc * std::mem::size_of::<u64>(),
                );
            }
        }
        if n_ng > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    norm_grad_descs.as_ptr() as *const u8,
                    host_buf.as_mut_ptr().add(sc_bytes),
                    n_ng * std::mem::size_of::<NormGradDescFinal>(),
                );
            }
        }
        let d_gn = DevBuf::alloc(host_buf.len());
        inner::memcpy_htod(d_gn.as_mut_ptr(), host_buf.as_ptr().cast(), host_buf.len());
        unsafe {
            (lib.mt_grad_norm_and_clip)(
                d_gn.as_ptr(),
                n_sc as i32,
                (d_gn.ptr + sc_bytes as u64) as *const c_void,
                n_ng as i32,
                hp.max_grad_norm,
                dev.d_hp as *const c_void,
                dev.d_gnorm as *mut c_void,
                dev.d_clip_s as *mut c_void,
                stream,
            );
        }
    }

    // 5a. Multi-tensor PrecondQMCAdamW over OS4_B32 linears (decayed + no-decay).
    for (descs, chunks, d_hp_ptr) in [
        (&os4_adam_decay, os4_adam_decay_chunks, dev.d_hp),
        (&os4_adam_nodecay, os4_adam_nodecay_chunks, dev.d_hp_nodecay),
    ] {
        if !descs.is_empty() {
            let bytes = descs.len() * std::mem::size_of::<Os4OptDescFinal>();
            let d_descs = DevBuf::alloc(bytes);
            inner::memcpy_htod(d_descs.as_mut_ptr(), descs.as_ptr().cast(), bytes);
            unsafe {
                (lib.mt_precond_opt_os4_linear)(
                    d_descs.as_ptr(),
                    descs.len() as i32,
                    chunks,
                    dev.d_consts as *const c_void,
                    d_hp_ptr as *const c_void,
                    dev.d_clip_s as *const c_void,
                    stream,
                );
            }
            OS4_OPT.fetch_add(descs.len() as u64, Ordering::Relaxed);
        }
    }

    // 5b. Multi-tensor PrecondQMCAdamW over ExemptInt8 + TiedInt8 (decayed + no-decay).
    for (descs, chunks, d_hp_ptr) in [
        (&int8_adam_decay, int8_adam_decay_chunks, dev.d_hp),
        (&int8_adam_nodecay, int8_adam_nodecay_chunks, dev.d_hp_nodecay),
    ] {
        if !descs.is_empty() {
            let bytes = descs.len() * std::mem::size_of::<Int8OptDescFinal>();
            let d_descs = DevBuf::alloc(bytes);
            inner::memcpy_htod(d_descs.as_mut_ptr(), descs.as_ptr().cast(), bytes);
            unsafe {
                (lib.mt_precond_opt_int8)(
                    d_descs.as_ptr(),
                    descs.len() as i32,
                    chunks,
                    dev.d_consts as *const c_void,
                    d_hp_ptr as *const c_void,
                    dev.d_clip_s as *const c_void,
                    stream,
                );
            }
            OS4_OPT.fetch_add(descs.len() as u64, Ordering::Relaxed);
        }
    }

    // 5c. Multi-tensor QMC-SR BF16 AdamW over 1D RMSNorms.
    if !norm_descs.is_empty() {
        let bytes = norm_descs.len() * std::mem::size_of::<NormDescFinal>();
        let d_descs = DevBuf::alloc(bytes);
        inner::memcpy_htod(d_descs.as_mut_ptr(), norm_descs.as_ptr().cast(), bytes);
        unsafe {
            (lib.norm_qmc_bf16_adamw)(
                d_descs.as_ptr(),
                norm_descs.len() as i32,
                dev.d_hp as *const c_void,
                dev.d_clip_s as *const c_void,
                stream,
            );
        }
        OS4_OPT.fetch_add(norm_descs.len() as u64, Ordering::Relaxed);
    }

    // 5d. Zero-master PrecondQMCMuonHybrid buckets (batched NS + QMC-SR weight update).
    let muon_beta = muon_momentum as f32;
    let ns_steps = (ns_steps_arg as i32).max(1);
    for ((r, c, is_decay_exempt), descs) in muon_buckets {
        let d_hp_ptr = if is_decay_exempt { dev.d_hp_nodecay } else { dev.d_hp };
        let k_total = descs.len();
        let transposed = r > c;
        let m = if transposed { c } else { r };
        let n = if transposed { r } else { c };
        let use_fp8 = m >= 256 && m.is_multiple_of(32) && n.is_multiple_of(32) && ns_steps >= 4;
        let bf16_per_mat = 4 * m * (n + m);
        let fp8_per_mat = if use_fp8 { 2 * m * n } else { 0 };
        let bytes_per_mat = (bf16_per_mat + fp8_per_mat).max(1);
        let max_scratch = 54 * 1024 * 1024;
        let k_chunk_max = (max_scratch / bytes_per_mat).clamp(1, k_total);

        let x_buf0 = DevBuf::alloc_zeroed(k_chunk_max * m * n * 2);
        let x_buf1 = DevBuf::alloc_zeroed(k_chunk_max * m * n * 2);
        let a_buf = DevBuf::alloc_zeroed(k_chunk_max * m * m * 2);
        let b_buf = DevBuf::alloc_zeroed(k_chunk_max * m * m * 2);
        let fp8_scratch = if use_fp8 {
            Some(DevBuf::alloc_zeroed(k_chunk_max * fp8_per_mat))
        } else {
            None
        };
        let fp8_meta = if use_fp8 {
            let t64 = m.div_ceil(64);
            let max_pa = (k_chunk_max * (t64 * (t64 + 1) / 2)).max(128);
            Some(DevBuf::alloc_zeroed((max_pa + 16) * 4))
        } else {
            None
        };
        let ws_bytes = 16 * 1024 * 1024;
        let ws_buf = DevBuf::alloc(ws_bytes);
        let n_parts = if transposed {
            r.div_ceil(64) * (c >> 6)
        } else {
            ((r * (c >> 6) + 15) / 16).clamp(1, 128)
        };
        let norm_sq_part = DevBuf::alloc(k_chunk_max * n_parts * 4);
        let inv_norm_buf = DevBuf::alloc(k_chunk_max * 4);

        let mut k0 = 0usize;
        while k0 < k_total {
            let k = k_chunk_max.min(k_total - k0);
            let slice = &descs[k0..k0 + k];
            let desc_bytes = k * std::mem::size_of::<MuonMatDescFinal>();
            let d_descs = DevBuf::alloc(desc_bytes);
            inner::memcpy_htod(d_descs.as_mut_ptr(), slice.as_ptr().cast(), desc_bytes);
            unsafe {
                (lib.muon_momentum_pack)(
                    d_descs.as_ptr(),
                    k as i32,
                    r as i32,
                    c as i32,
                    if transposed { 1 } else { 0 },
                    d_hp_ptr as *const c_void,
                    dev.d_clip_s as *const c_void,
                    muon_beta,
                    x_buf0.as_mut_ptr(),
                    norm_sq_part.as_mut_ptr(),
                    n_parts as i32,
                    inv_norm_buf.as_mut_ptr(),
                    stream,
                );
            }
            let out_sel = unsafe {
                (lib.bf16_ns5_lt)(
                    x_buf0.as_mut_ptr(),
                    x_buf1.as_mut_ptr(),
                    a_buf.as_mut_ptr(),
                    b_buf.as_mut_ptr(),
                    fp8_scratch.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
                    fp8_meta.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
                    k as i32,
                    m as i32,
                    n as i32,
                    ns_steps,
                    ws_buf.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )
            };
            assert!(out_sel >= 0, "launch_bf16_ns5_lt_final failed rc={out_sel}");
            let x_cur = if out_sel == 0 { x_buf0.as_ptr() } else { x_buf1.as_ptr() };
            unsafe {
                (lib.muon_weight_update)(
                    d_descs.as_ptr(),
                    k as i32,
                    r as i32,
                    c as i32,
                    if transposed { 1 } else { 0 },
                    dev.d_consts as *const c_void,
                    d_hp_ptr as *const c_void,
                    x_cur,
                    stream,
                );
            }
            k0 += k_chunk_max;
        }
        OS4_OPT.fetch_add(k_total as u64, Ordering::Relaxed);
    }

    // 6. Immediately free all transient compressed gradient buffers & step caches
    // (0.00 MiB resting grads, 0 leaks) UNLESS a StepGraph is capturing or holds
    // a live CUgraphExec referencing these exact buffer addresses (preventing UAF
    // when an eager padding-batch fallback runs after capture!).
    if !super::step_graph::is_capturing() && !super::step_graph::has_captured() {
        with_store(|s| {
            for e in s.by_param.values_mut() {
                os4_storage::free_transient_grad(e);
            }
        });
        clear_step_caches();
    } else {
        with_store(|s| {
            for e in s.by_param.values_mut() {
                e.mb_count = 0;
            }
        });
    }
    inner::sync_after_kernel();
}
