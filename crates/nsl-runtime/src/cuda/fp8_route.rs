//! Ada / Hopper / Blackwell (`sm_89+`) FP8 projection GEMM routing (`train gemm_dtype="fp8"`).
//!
//! Dispatches `x @ W` (forward E4M3×E4M3), `g @ W^T` (dgrad E4M3×E5M2), and
//! `m += s * x^T g` (wgrad E5M2×E4M3) through KIR `fp8_quant` kernels +
//! `lt_matmul_quant::matmul_fp8` with weight image caching in `bf16_cast_cache`.
//! Uses `Fp8ScaleMode::PerTensor` on `sm_89+` (clean fallback to BF16 when
//! shapes are not 16-aligned).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use nsl_kir::kernels::fp8_quant::{
    self, FP8_THREADS, Fp8Format, absmax_kernel_name, quant_cols_t_kernel_name,
    quant_rows_kernel_name,
};
use nsl_kir::kernels::storage::Storage;

use super::bf16_cast_cache::{self, MxOrient};
use super::lt_matmul_quant::{Fp8OperandTy, Fp8ScaleMode, matmul_fp8};
use super::quant_kernels::{get_or_load, launch_2d};
use crate::tensor::{DTYPE_BF16, DTYPE_F32, NslTensor};

static FP8_ISSUED: AtomicU64 = AtomicU64::new(0);
static FP8_DECLINED: AtomicU64 = AtomicU64::new(0);

#[inline]
fn decline<T>(v: T) -> T {
    FP8_DECLINED.fetch_add(1, Ordering::Relaxed);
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
    if sm >= 89 {
        return Some(sm);
    }
    if crate::storage_dt::declared_gemm_dtype() == nsl_abi::wire::gemm_dtype::FP8 {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "train gemm_dtype=\"fp8\" requires Ada/Hopper/Blackwell (sm_89+); this GPU is sm_{sm}"
            ),
        );
    }
    None
}

fn device_absmax(d_src: u64, n: u32, st: Storage) -> Option<f32> {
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
    ok.then(|| f32::from_bits(bits))
}

#[allow(clippy::too_many_arguments)]
fn quantize_into(
    d_src: u64,
    st: Storage,
    r: usize,
    c: usize,
    orient: MxOrient,
    fmt: Fp8Format,
    d_out_q: u64,
    d_scale: u64,
) -> bool {
    let Some(amax) = device_absmax(d_src, (r * c) as u32, st) else {
        return false;
    };
    let scale = if amax > 0.0 { amax / fmt.max_finite() } else { 1.0 };
    super::inner::memcpy_htod(d_scale as *mut c_void, &scale as *const f32 as *const c_void, 4);

    let (func, total_quads) = match orient {
        MxOrient::Rows => {
            let Some(f) = get_or_load(quant_rows_kernel_name(fmt, st), || {
                fp8_quant::emit_quant_rows_ptx(fmt, st)
            }) else {
                return false;
            };
            (f, (r * (c / 4)) as u32)
        }
        MxOrient::ColsT => {
            let Some(f) = get_or_load(quant_cols_t_kernel_name(fmt, st), || {
                fp8_quant::emit_quant_cols_t_ptx(fmt, st)
            }) else {
                return false;
            };
            (f, (c * (r / 4)) as u32)
        }
    };
    let mut s_arg = d_src;
    let mut q_arg = d_out_q;
    let mut sc_arg = d_scale;
    let mut r_u = r as u32;
    let mut c_u = c as u32;
    let mut rw: u32 = 0;
    let mut args = [
        &mut s_arg as *mut u64 as *mut c_void,
        &mut q_arg as *mut u64 as *mut c_void,
        &mut sc_arg as *mut u64 as *mut c_void,
        &mut r_u as *mut u32 as *mut c_void,
        &mut c_u as *mut u32 as *mut c_void,
        &mut rw as *mut u32 as *mut c_void,
    ];
    launch_2d(func, total_quads.div_ceil(FP8_THREADS), 1, FP8_THREADS, &mut args)
}

struct Fp8Op {
    data: u64,
    scale: u64,
    owned: bool,
}

impl Drop for Fp8Op {
    fn drop(&mut self) {
        if self.owned {
            super::inner::free_managed(self.data as *mut c_void);
            super::inner::free_managed(self.scale as *mut c_void);
        }
    }
}

fn acquire_or_quant_weight(
    w: &NslTensor,
    r: usize,
    c: usize,
    orient: MxOrient,
    st: Storage,
) -> Option<Fp8Op> {
    let bytes = r * c;
    if w.dtype == DTYPE_F32
        && let Some(cached) = bf16_cast_cache::acquire_fp8(w.data as u64, bytes, orient, bytes, 4)
    {
        if cached.needs_quant
            && !quantize_into(w.data as u64, st, r, c, orient, Fp8Format::E4m3, cached.data, cached.scales)
        {
            return None;
        }
        return Some(Fp8Op {
            data: cached.data,
            scale: cached.scales,
            owned: false,
        });
    }
    let data = super::inner::alloc_managed(bytes) as u64;
    let scale = super::inner::alloc_managed(4) as u64;
    let op = Fp8Op { data, scale, owned: true };
    if !quantize_into(w.data as u64, st, r, c, orient, Fp8Format::E4m3, op.data, op.scale) {
        return None;
    }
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

/// Forward `a @ b` (and optional `+ acc`) in FP8 on `sm_89+`.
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
        || !m.is_multiple_of(16)
        || !n.is_multiple_of(16)
        || !k.is_multiple_of(16)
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
    let act_fmt = if transb { Fp8Format::E5m2 } else { Fp8Format::E4m3 };
    let act_ty = if transb { Fp8OperandTy::E5m2 } else { Fp8OperandTy::E4m3 };
    let x = Fp8Op {
        data: super::inner::alloc_managed(m * k) as u64,
        scale: super::inner::alloc_managed(4) as u64,
        owned: true,
    };
    if !quantize_into(a.data as u64, a_st, m, k, MxOrient::Rows, act_fmt, x.data, x.scale) {
        return decline(None);
    }

    let (out_ptr, out_data) = new_tensor(&out_shape, out_tag, a.device);
    let (beta, c_data) = match acc_data {
        Some(c) => (1.0f32, c),
        None => (0.0f32, out_data),
    };
    let ok = unsafe {
        matmul_fp8(
            n as i32,
            m as i32,
            k as i32,
            Fp8OperandTy::E4m3,
            act_ty,
            Fp8ScaleMode::PerTensor,
            1.0,
            w.data as *const c_void,
            w.scale as *const c_void,
            x.data as *const c_void,
            x.scale as *const c_void,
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
    FP8_ISSUED.fetch_add(1, Ordering::Relaxed);
    Some(out_ptr)
}

/// Fused weight gradient `m += scale * x^T g` in FP8 (`E5M2 × E4M3`) on `sm_89+`.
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
        || !n.is_multiple_of(16)
        || !di.is_multiple_of(16)
        || !dout.is_multiple_of(16)
    {
        return decline(false);
    }

    let gt = Fp8Op {
        data: super::inner::alloc_managed(n * dout) as u64,
        scale: super::inner::alloc_managed(4) as u64,
        owned: true,
    };
    let xt = Fp8Op {
        data: super::inner::alloc_managed(n * di) as u64,
        scale: super::inner::alloc_managed(4) as u64,
        owned: true,
    };
    if !quantize_into(g.data as u64, g_st, n, dout, MxOrient::ColsT, Fp8Format::E5m2, gt.data, gt.scale)
        || !quantize_into(x.data as u64, x_st, n, di, MxOrient::ColsT, Fp8Format::E4m3, xt.data, xt.scale)
    {
        return decline(false);
    }

    let claimed = crate::accum_fresh::claim(m_ptr);
    let beta = if claimed { 0.0 } else { 1.0 };
    let ok = unsafe {
        matmul_fp8(
            dout as i32,
            di as i32,
            n as i32,
            Fp8OperandTy::E5m2,
            Fp8OperandTy::E4m3,
            Fp8ScaleMode::PerTensor,
            scale,
            gt.data as *const c_void,
            gt.scale as *const c_void,
            xt.data as *const c_void,
            xt.scale as *const c_void,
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
    FP8_ISSUED.fetch_add(1, Ordering::Relaxed);
    true
}
