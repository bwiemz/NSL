//! Blackwell (`sm_100+`) NVFP4 projection GEMM routing (`train gemm_dtype="nvfp4"`).
//!
//! Quantizes operands on device via KIR `nvfp4_quant` (`CUDA_R_4F_E2M1` +
//! 128×4 tiled `UE4M3` block-16 scales + level-2 `f32` global scale), caches
//! weight images in `bf16_cast_cache`, and multiplies through
//! `lt_matmul_quant::matmul_nvfp4` (clean shape-decline fallback to BF16 when
//! `K % 32 != 0` or `M % 16 != 0` or `N % 16 != 0`).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use nsl_kir::kernels::fp8_quant::{self, FP8_THREADS, absmax_kernel_name};
use nsl_kir::kernels::nvfp4_quant::{
    self, NVFP4_THREADS, NVFP4_TILE, Nvfp4Quant, scale_bytes, sf_inner,
};
use nsl_kir::kernels::storage::Storage;

use super::bf16_cast_cache::{self, MxOrient};
use super::lt_matmul_quant::matmul_nvfp4;
use super::quant_kernels::{get_or_load, launch_2d};
use crate::tensor::{DTYPE_BF16, DTYPE_F32, NslTensor};

static NVFP4_ISSUED: AtomicU64 = AtomicU64::new(0);
static NVFP4_DECLINED: AtomicU64 = AtomicU64::new(0);

#[inline]
fn decline<T>(v: T) -> T {
    NVFP4_DECLINED.fetch_add(1, Ordering::Relaxed);
    v
}

fn storage_of(t: &NslTensor) -> Option<Storage> {
    if !(t.data as u64).is_multiple_of(16) {
        return None;
    }
    match t.dtype {
        DTYPE_F32 => Some(Storage::F32),
        DTYPE_BF16 => Some(Storage::Bf16),
        _ => None,
    }
}

fn check_sm_or_die() -> Option<u32> {
    let sm = super::context::current().sm_version();
    if sm >= 100 {
        return Some(sm);
    }
    if crate::storage_dt::declared_gemm_dtype() == nsl_abi::wire::gemm_dtype::NVFP4 {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "train gemm_dtype=\"nvfp4\" requires Blackwell (sm_100+); this GPU is sm_{sm}"
            ),
        );
    }
    None
}

fn global_scale_of(d_src: u64, n: u32, st: Storage) -> Option<f32> {
    let func = get_or_load(absmax_kernel_name(st), || fp8_quant::emit_absmax_ptx(st))?;
    let d_out = super::inner::alloc_managed(4);
    let zero: u32 = 0;
    super::inner::memcpy_htod(d_out, &zero as *const u32 as *const c_void, 4);
    let mut src_arg = d_src;
    let mut n_arg = n;
    let mut out_arg = d_out as u64;
    let mut args = [
        &mut src_arg as *mut u64 as *mut c_void,
        &mut n_arg as *mut u32 as *mut c_void,
        &mut out_arg as *mut u64 as *mut c_void,
    ];
    let grid = n.div_ceil(FP8_THREADS).min(1024);
    let ok = launch_2d(func, grid, 1, FP8_THREADS, &mut args);
    let mut bits: u32 = 0;
    if ok {
        super::inner::memcpy_dtoh(&mut bits as *mut u32 as *mut c_void, d_out, 4);
    }
    super::inner::free_managed(d_out);
    if !ok {
        return None;
    }
    let amax = f32::from_bits(bits);
    // Keep block_amax / (6.0 * global_scale) <= 448.0 (OCP E4M3 max).
    Some(if amax > 0.0 { (amax / (448.0 * 6.0)).max(1e-12) } else { 1.0 })
}

fn quantize_into(
    d_src: u64,
    st: Storage,
    r: usize,
    c: usize,
    orient: MxOrient,
    d_out_data: u64,
    d_out_scales: u64,
) -> Option<f32> {
    let gs = global_scale_of(d_src, (r * c) as u32, st)?;
    let (outer, k) = match orient {
        MxOrient::Rows => (r, c),
        MxOrient::ColsT => (c, r),
    };
    let sbytes = scale_bytes(outer, k);
    super::inner::memset_d8(d_out_scales as *mut c_void, sbytes);
    let sf = sf_inner(k) as u32;

    let ok = match orient {
        MxOrient::Rows => {
            let func = get_or_load(Nvfp4Quant::Rows.kernel_name(st), || {
                nvfp4_quant::emit_ptx(Nvfp4Quant::Rows, st)
            })?;
            let (mut s_arg, mut od, mut os) = (d_src, d_out_data, d_out_scales);
            let (mut gs_arg, mut r_u, mut c_u, mut sf_u) = (gs, r as u32, c as u32, sf);
            let mut args = [
                &mut s_arg as *mut u64 as *mut c_void,
                &mut od as *mut u64 as *mut c_void,
                &mut os as *mut u64 as *mut c_void,
                &mut gs_arg as *mut f32 as *mut c_void,
                &mut r_u as *mut u32 as *mut c_void,
                &mut c_u as *mut u32 as *mut c_void,
                &mut sf_u as *mut u32 as *mut c_void,
            ];
            let grid_x = ((r * c / 4) as u32).div_ceil(NVFP4_THREADS);
            launch_2d(func, grid_x, 1, NVFP4_THREADS, &mut args)
        }
        MxOrient::ColsT => {
            let tile = NVFP4_TILE as usize;
            if !r.is_multiple_of(tile) || !c.is_multiple_of(tile) {
                return None;
            }
            let func = get_or_load(Nvfp4Quant::ColsT.kernel_name(st), || {
                nvfp4_quant::emit_ptx(Nvfp4Quant::ColsT, st)
            })?;
            let (mut s_arg, mut od, mut os) = (d_src, d_out_data, d_out_scales);
            let (mut gs_arg, mut r_u, mut c_u, mut sf_u) = (gs, r as u32, c as u32, sf);
            let mut args = [
                &mut s_arg as *mut u64 as *mut c_void,
                &mut od as *mut u64 as *mut c_void,
                &mut os as *mut u64 as *mut c_void,
                &mut gs_arg as *mut f32 as *mut c_void,
                &mut r_u as *mut u32 as *mut c_void,
                &mut c_u as *mut u32 as *mut c_void,
                &mut sf_u as *mut u32 as *mut c_void,
            ];
            launch_2d(func, (c / tile) as u32, (r / tile) as u32, NVFP4_THREADS, &mut args)
        }
    };
    ok.then_some(gs)
}

struct Nvfp4Op {
    data: u64,
    scales: u64,
    global_scale: f32,
    owned: bool,
}

impl Drop for Nvfp4Op {
    fn drop(&mut self) {
        if self.owned {
            super::inner::free_managed(self.data as *mut c_void);
            super::inner::free_managed(self.scales as *mut c_void);
        }
    }
}

fn acquire_or_quant_weight(
    w: &NslTensor,
    r: usize,
    c: usize,
    orient: MxOrient,
    st: Storage,
) -> Option<Nvfp4Op> {
    let (outer, k) = match orient {
        MxOrient::Rows => (r, c),
        MxOrient::ColsT => (c, r),
    };
    let dbytes = (r * c) / 2;
    let sbytes = scale_bytes(outer, k);
    if w.dtype == DTYPE_F32
        && let Some(cached) = bf16_cast_cache::acquire_nvfp4(w.data as u64, r * c, orient, dbytes, sbytes)
    {
        let gs = if cached.needs_quant {
            let gs = quantize_into(w.data as u64, st, r, c, orient, cached.data, cached.scales)?;
            bf16_cast_cache::set_nvfp4_global_scale(w.data as u64, orient, gs);
            gs
        } else {
            cached.global_scale
        };
        return Some(Nvfp4Op {
            data: cached.data,
            scales: cached.scales,
            global_scale: gs,
            owned: false,
        });
    }
    let data = super::inner::alloc_managed(dbytes) as u64;
    let scales = super::inner::alloc_managed(sbytes) as u64;
    let mut op = Nvfp4Op {
        data,
        scales,
        global_scale: 1.0,
        owned: true,
    };
    op.global_scale = quantize_into(w.data as u64, st, r, c, orient, op.data, op.scales)?;
    Some(op)
}

fn new_tensor(shape: &[i64], tag: u16, device: u8) -> (i64, u64) {
    let total: i64 = shape.iter().product();
    let bytes = total as usize * if tag == DTYPE_BF16 { 2 } else { 4 };
    let data = super::inner::alloc_managed(bytes);
    let sp = NslTensor::copy_shape(shape.as_ptr(), shape.len() as i64);
    let strides = NslTensor::compute_strides(sp, shape.len() as i64);
    let ptr = NslTensor::publish(Box::new(NslTensor::new(
        data, sp, strides, shape.len() as i64, total, device, tag, 1, 0,
    )));
    (ptr, data as u64)
}

/// Forward `a @ b` (and optional `+ acc`) in NVFP4 on Blackwell `sm_100+`.
pub(crate) fn matmul(a_ptr: i64, b_ptr: i64, out_tag: u16, acc: Option<i64>) -> Option<i64> {
    let (a, b) = (NslTensor::from_ptr_ref(a_ptr), NslTensor::from_ptr_ref(b_ptr));
    if a.device == 0 || a.device != b.device {
        return decline(None);
    }
    let _sm = check_sm_or_die()?;
    if a.ndim < 2 || b.ndim != 2 || a.len == 0 || b.len == 0 || !a.is_contiguous() {
        return decline(None);
    }
    let (Some(a_st), Some(b_st)) = (storage_of(a), storage_of(b)) else {
        return decline(None);
    };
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
    let (m, n, k) = ((a.len / k) as usize, b_cols as usize, k as usize);
    if m == 0
        || n == 0
        || k == 0
        || !k.is_multiple_of(32)
        || !m.is_multiple_of(16)
        || !n.is_multiple_of(16)
    {
        return decline(None);
    }

    let mut out_shape = a_shape.to_vec();
    *out_shape.last_mut().expect("ndim >= 2") = n as i64;
    let acc_data = match acc {
        None => None,
        Some(c_ptr) => {
            let c = NslTensor::from_ptr_ref(c_ptr);
            let c_shape = unsafe { std::slice::from_raw_parts(c.shape, c.ndim as usize) };
            if c.device != a.device || c.dtype != DTYPE_F32 || !c.is_contiguous() || c_shape != out_shape.as_slice() {
                return decline(None);
            }
            Some(c.data as u64)
        }
    };

    let w = if transb {
        acquire_or_quant_weight(b, n, k, MxOrient::Rows, b_st)?
    } else {
        acquire_or_quant_weight(b, k, n, MxOrient::ColsT, b_st)?
    };
    let x_data = super::inner::alloc_managed((m * k) / 2) as u64;
    let x_scales = super::inner::alloc_managed(scale_bytes(m, k)) as u64;
    let mut x = Nvfp4Op {
        data: x_data,
        scales: x_scales,
        global_scale: 1.0,
        owned: true,
    };
    let Some(x_gs) = quantize_into(a.data as u64, a_st, m, k, MxOrient::Rows, x.data, x.scales) else {
        return decline(None);
    };
    x.global_scale = x_gs;

    let (out_ptr, out_data) = new_tensor(&out_shape, out_tag, a.device);
    let (beta, c_data) = match acc_data {
        Some(c) => (1.0f32, c),
        None => (0.0f32, out_data),
    };
    let ok = unsafe {
        matmul_nvfp4(
            n as i32,
            m as i32,
            k as i32,
            1.0,
            w.global_scale,
            x.global_scale,
            w.data as *const c_void,
            w.scales as *const c_void,
            x.data as *const c_void,
            x.scales as *const c_void,
            beta,
            c_data as *const c_void,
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
    NVFP4_ISSUED.fetch_add(1, Ordering::Relaxed);
    Some(out_ptr)
}

/// Fused weight gradient `m += scale * x^T g` in NVFP4 on Blackwell `sm_100+`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wgrad_accum(
    m_ptr: i64,
    x_ptr: i64,
    g_ptr: i64,
    n_rows: u64,
    d_in: u64,
    d_out: u64,
    scale: f32,
) -> bool {
    if check_sm_or_die().is_none() {
        return decline(false);
    }
    let (m, x, g) = (
        NslTensor::from_ptr_ref(m_ptr),
        NslTensor::from_ptr_ref(x_ptr),
        NslTensor::from_ptr_ref(g_ptr),
    );
    let (Some(x_st), Some(g_st)) = (storage_of(x), storage_of(g)) else {
        return decline(false);
    };
    let (n, di, dout) = (n_rows as usize, d_in as usize, d_out as usize);
    if m.dtype != DTYPE_F32
        || n == 0
        || di == 0
        || dout == 0
        || !n.is_multiple_of(32)
        || !di.is_multiple_of(32)
        || !dout.is_multiple_of(32)
    {
        return decline(false);
    }

    let mut gt = Nvfp4Op {
        data: super::inner::alloc_managed((n * dout) / 2) as u64,
        scales: super::inner::alloc_managed(scale_bytes(dout, n)) as u64,
        global_scale: 1.0,
        owned: true,
    };
    let mut xt = Nvfp4Op {
        data: super::inner::alloc_managed((n * di) / 2) as u64,
        scales: super::inner::alloc_managed(scale_bytes(di, n)) as u64,
        global_scale: 1.0,
        owned: true,
    };
    let Some(gs_g) = quantize_into(g.data as u64, g_st, n, dout, MxOrient::ColsT, gt.data, gt.scales) else {
        return decline(false);
    };
    let Some(gs_x) = quantize_into(x.data as u64, x_st, n, di, MxOrient::ColsT, xt.data, xt.scales) else {
        return decline(false);
    };
    gt.global_scale = gs_g;
    xt.global_scale = gs_x;

    let claimed = crate::accum_fresh::claim(m_ptr);
    let beta = if claimed { 0.0 } else { 1.0 };
    let ok = unsafe {
        matmul_nvfp4(
            dout as i32,
            di as i32,
            n as i32,
            scale,
            gt.global_scale,
            xt.global_scale,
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
        if claimed {
            super::inner::memset_d8(m.data, di * dout * 4);
        }
        return decline(false);
    }
    super::inner::sync_after_kernel();
    NVFP4_ISSUED.fetch_add(1, Ordering::Relaxed);
    true
}
