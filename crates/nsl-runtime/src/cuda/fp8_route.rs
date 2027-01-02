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
    self, ABSMAX_V8_BF16_KERNEL, ABSMAX_V8_F32_KERNEL, AMAX_TO_SCALE_KERNEL, FP8_THREADS, Fp8Format,
    absmax_kernel_name, absmax_v4_kernel_name, quant_both_64x64_bf16_kernel_name,
    quant_both_64x64_f32_kernel_name, quant_both_tiled_kernel_name,
    quant_cols_t_128x32_bf16_v4_kernel_name, quant_cols_t_128x32_kernel_name,
    quant_cols_t_64x64_bf16_kernel_name, quant_cols_t_kernel_name,
    quant_cols_t_tiled_kernel_name, quant_rows_kernel_name, quant_rows_v4_kernel_name,
};
use nsl_kir::kernels::storage::Storage;

use super::bf16_cast_cache::{self, MxOrient};
use super::lt_matmul_quant::{Fp8OperandTy, Fp8ScaleMode, matmul_fp8};
use super::quant_kernels::{get_or_load, launch_2d, launch_2d_block};
use crate::tensor::{DTYPE_BF16, DTYPE_F32, NslTensor};

#[derive(Default)]
struct Fp8DeviceScratch {
    d_amax: u64,
}

impl Drop for Fp8DeviceScratch {
    fn drop(&mut self) {
        if self.d_amax != 0 {
            super::inner::free_managed(self.d_amax as *mut c_void);
            self.d_amax = 0;
        }
    }
}

fn amax_scratch_ptr() -> u64 {
    let existing = super::context::current().with_cache(|s: &mut Fp8DeviceScratch| s.d_amax);
    if existing != 0 {
        return existing;
    }
    let p = super::inner::alloc_managed(4);
    super::inner::memset_d8(p, 4);
    let installed = super::context::current().with_cache(|s: &mut Fp8DeviceScratch| {
        if s.d_amax == 0 {
            s.d_amax = p as u64;
            true
        } else {
            false
        }
    });
    if installed {
        p as u64
    } else {
        super::inner::free_managed(p);
        super::context::current().with_cache(|s: &mut Fp8DeviceScratch| s.d_amax)
    }
}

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

fn launch_amax_to_scale(d_amax: u64, d_scale: u64, fmt: Fp8Format) -> bool {
    let Some(scale_fn) = get_or_load(AMAX_TO_SCALE_KERNEL, fp8_quant::emit_amax_to_scale_ptx)
    else {
        return false;
    };
    let mut sc_amax = d_amax;
    let mut sc_out = d_scale;
    let mut mf = fmt.max_finite();
    let mut args_sc = [
        &mut sc_amax as *mut u64 as *mut c_void,
        &mut sc_out as *mut u64 as *mut c_void,
        &mut mf as *mut f32 as *mut c_void,
    ];
    launch_2d(scale_fn, 1, 1, 1, &mut args_sc)
}

fn compute_scale(d_src: u64, st: Storage, r: usize, c: usize, fmt: Fp8Format, d_scale: u64) -> bool {
    let n = (r * c) as u32;
    let vec8_bf16_ok = st == Storage::Bf16 && (r * c).is_multiple_of(8) && d_src.is_multiple_of(16);
    let vec8_f32_ok = st == Storage::F32 && (r * c).is_multiple_of(8) && d_src.is_multiple_of(16);
    let vec4_ok = (r * c).is_multiple_of(4) && d_src.is_multiple_of(16);
    let (absmax_fn, grid_abs) = if vec8_bf16_ok {
        let Some(f) = get_or_load(ABSMAX_V8_BF16_KERNEL, fp8_quant::emit_absmax_v8_bf16_ptx) else {
            return false;
        };
        (f, (n / 8).div_ceil(FP8_THREADS).min(492))
    } else if vec8_f32_ok {
        let Some(f) = get_or_load(ABSMAX_V8_F32_KERNEL, fp8_quant::emit_absmax_v8_f32_ptx) else {
            return false;
        };
        (f, (n / 8).div_ceil(FP8_THREADS).min(492))
    } else if vec4_ok {
        let Some(f) = get_or_load(absmax_v4_kernel_name(st), || {
            fp8_quant::emit_absmax_v4_ptx(st)
        }) else {
            return false;
        };
        (f, (n / 4).div_ceil(FP8_THREADS).min(384))
    } else {
        let Some(f) = get_or_load(absmax_kernel_name(st), || fp8_quant::emit_absmax_ptx(st)) else {
            return false;
        };
        (f, n.div_ceil(FP8_THREADS).min(256))
    };
    let d_amax = amax_scratch_ptr();
    let mut src_arg = d_src;
    let mut n_arg = n;
    let mut amax_arg = d_amax;
    let mut args_abs = [
        &mut src_arg as *mut u64 as *mut c_void,
        &mut n_arg as *mut u32 as *mut c_void,
        &mut amax_arg as *mut u64 as *mut c_void,
    ];
    if !launch_2d(absmax_fn, grid_abs, 1, FP8_THREADS, &mut args_abs) {
        return false;
    }

    launch_amax_to_scale(d_amax, d_scale, fmt)
}

#[allow(clippy::too_many_arguments)]
fn quant_only(
    d_src: u64,
    st: Storage,
    r: usize,
    c: usize,
    orient: MxOrient,
    fmt: Fp8Format,
    d_out_q: u64,
    d_scale: u64,
) -> bool {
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
    match orient {
        MxOrient::Rows => {
            let f = if c.is_multiple_of(4) && d_src.is_multiple_of(16) {
                rw = 2;
                get_or_load(quant_rows_v4_kernel_name(fmt, st), || {
                    fp8_quant::emit_quant_rows_v4_ptx(fmt, st)
                })
            } else {
                get_or_load(quant_rows_kernel_name(fmt, st), || {
                    fp8_quant::emit_quant_rows_ptx(fmt, st)
                })
            };
            args[5] = &mut rw as *mut u32 as *mut c_void;
            let Some(f) = f else {
                return false;
            };
            let total_quads = (r * (c / 4)) as u32;
            launch_2d(f, total_quads.div_ceil(FP8_THREADS), 1, FP8_THREADS, &mut args)
        }
        MxOrient::ColsT => {
            if st == Storage::Bf16
                && r.is_multiple_of(128)
                && c.is_multiple_of(32)
                && d_src.is_multiple_of(16)
            {
                rw = 2;
                args[5] = &mut rw as *mut u32 as *mut c_void;
                let Some(f) = get_or_load(quant_cols_t_128x32_bf16_v4_kernel_name(fmt), || {
                    fp8_quant::emit_quant_cols_t_128x32_bf16_v4_ptx(fmt)
                }) else {
                    return false;
                };
                launch_2d_block(f, (c / 32) as u32, (r / 128) as u32, 32, 8, &mut args)
            } else if st == Storage::Bf16
                && r.is_multiple_of(64)
                && c.is_multiple_of(64)
                && d_src.is_multiple_of(16)
            {
                rw = 2;
                args[5] = &mut rw as *mut u32 as *mut c_void;
                let Some(f) = get_or_load(quant_cols_t_64x64_bf16_kernel_name(fmt), || {
                    fp8_quant::emit_quant_cols_t_64x64_bf16_ptx(fmt)
                }) else {
                    return false;
                };
                launch_2d_block(f, (c / 64) as u32, (r / 64) as u32, 32, 8, &mut args)
            } else if r.is_multiple_of(128) && c.is_multiple_of(32) {
                rw = 2;
                args[5] = &mut rw as *mut u32 as *mut c_void;
                let Some(f) = get_or_load(quant_cols_t_128x32_kernel_name(fmt, st), || {
                    fp8_quant::emit_quant_cols_t_128x32_ptx(fmt, st)
                }) else {
                    return false;
                };
                launch_2d_block(f, (c / 32) as u32, (r / 128) as u32, 32, 8, &mut args)
            } else if r.is_multiple_of(32) && c.is_multiple_of(32) {
                rw = 2;
                args[5] = &mut rw as *mut u32 as *mut c_void;
                let Some(f) = get_or_load(quant_cols_t_tiled_kernel_name(fmt, st), || {
                    fp8_quant::emit_quant_cols_t_tiled_ptx(fmt, st)
                }) else {
                    return false;
                };
                launch_2d_block(f, (c / 32) as u32, (r / 32) as u32, 32, 8, &mut args)
            } else {
                let Some(f) = get_or_load(quant_cols_t_kernel_name(fmt, st), || {
                    fp8_quant::emit_quant_cols_t_ptx(fmt, st)
                }) else {
                    return false;
                };
                let total_quads = (c * (r / 4)) as u32;
                launch_2d(f, total_quads.div_ceil(FP8_THREADS), 1, FP8_THREADS, &mut args)
            }
        }
    }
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
    compute_scale(d_src, st, r, c, fmt, d_scale)
        && quant_only(d_src, st, r, c, orient, fmt, d_out_q, d_scale)
}

#[allow(clippy::too_many_arguments)]
fn quantize_both(
    d_src: u64,
    st: Storage,
    r: usize,
    c: usize,
    orient: MxOrient,
    fmt: Fp8Format,
    d_out_q: u64,
    d_scale: u64,
    d_other_q: u64,
    d_other_scale: u64,
) -> bool {
    if !compute_scale(d_src, st, r, c, fmt, d_scale) {
        return false;
    }
    if r.is_multiple_of(32) && c.is_multiple_of(32) {
        let use_64x64 = r.is_multiple_of(64) && c.is_multiple_of(64) && d_src.is_multiple_of(16);
        let f = if use_64x64 && st == Storage::Bf16 {
            get_or_load(quant_both_64x64_bf16_kernel_name(fmt), || {
                fp8_quant::emit_quant_both_64x64_bf16_ptx(fmt)
            })
        } else if use_64x64 && st == Storage::F32 {
            get_or_load(quant_both_64x64_f32_kernel_name(fmt), || {
                fp8_quant::emit_quant_both_64x64_f32_ptx(fmt)
            })
        } else {
            get_or_load(quant_both_tiled_kernel_name(fmt, st), || {
                fp8_quant::emit_quant_both_tiled_ptx(fmt, st)
            })
        };
        let Some(f) = f else {
            return false;
        };
        let (rows_q, cols_t_q) = match orient {
            MxOrient::Rows => (d_out_q, d_other_q),
            MxOrient::ColsT => (d_other_q, d_out_q),
        };
        let mut s_arg = d_src;
        let mut rq_arg = rows_q;
        let mut cq_arg = cols_t_q;
        let mut sc_arg = d_scale;
        let mut osc_arg = d_other_scale;
        let mut r_u = r as u32;
        let mut c_u = c as u32;
        let mut args = [
            &mut s_arg as *mut u64 as *mut c_void,
            &mut rq_arg as *mut u64 as *mut c_void,
            &mut cq_arg as *mut u64 as *mut c_void,
            &mut sc_arg as *mut u64 as *mut c_void,
            &mut osc_arg as *mut u64 as *mut c_void,
            &mut r_u as *mut u32 as *mut c_void,
            &mut c_u as *mut u32 as *mut c_void,
        ];
        let tile = if use_64x64 { 64 } else { 32 };
        return launch_2d_block(f, (c / tile) as u32, (r / tile) as u32, 32, 8, &mut args);
    }
    let other_orient = match orient {
        MxOrient::Rows => MxOrient::ColsT,
        MxOrient::ColsT => MxOrient::Rows,
    };
    quant_only(d_src, st, r, c, orient, fmt, d_out_q, d_scale)
        && quantize_into(d_src, st, r, c, other_orient, fmt, d_other_q, d_other_scale)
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
    if matches!(w.dtype, DTYPE_F32 | DTYPE_BF16)
        && let Some(cached) = bf16_cast_cache::acquire_fp8(w.data as u64, bytes, orient, bytes, 8)
    {
        if cached.needs_quant {
            let ok = if let Some((oq, os)) = cached.other {
                quantize_both(w.data as u64, st, r, c, orient, Fp8Format::E4m3, cached.data, cached.scales, oq, os)
            } else {
                quantize_into(w.data as u64, st, r, c, orient, Fp8Format::E4m3, cached.data, cached.scales)
            };
            if !ok {
                return None;
            }
        }
        return Some(Fp8Op {
            data: cached.data,
            scale: cached.scales,
            owned: false,
        });
    }
    let data = super::inner::alloc_managed(bytes) as u64;
    let scale = super::inner::alloc_managed(8) as u64;
    let op = Fp8Op { data, scale, owned: true };
    if !quantize_into(w.data as u64, st, r, c, orient, Fp8Format::E4m3, op.data, op.scale) {
        return None;
    }
    Some(op)
}

fn acquire_or_quant_act(
    t: &NslTensor,
    r: usize,
    c: usize,
    orient: MxOrient,
    fmt: Fp8Format,
    st: Storage,
    pair_both: bool,
) -> Option<Fp8Op> {
    super::inner::set_oom_context("fp8_quant");
    let bytes = r * c;
    let can_pair = pair_both && r.is_multiple_of(32) && c.is_multiple_of(32);
    if !super::graph_capture::in_region()
        && let Some(acq) =
            bf16_cast_cache::acquire_transient_fp8(t.data as u64, bytes, orient, fmt as u8, 8, can_pair)
    {
        let (data, scale, needs_amax, needs_scale, needs_quant, other_q) = (
            acq.data,
            acq.scale,
            acq.needs_amax,
            acq.needs_scale,
            acq.needs_quant,
            acq.other_q,
        );
        if needs_scale {
            let ok = if needs_amax {
                compute_scale(t.data as u64, st, r, c, fmt, scale)
            } else {
                launch_amax_to_scale(scale + 8, scale, fmt)
            };
            if !ok {
                return None;
            }
        }
        if let Some(oq) = other_q
            && needs_quant
            && r.is_multiple_of(32)
            && c.is_multiple_of(32)
        {
            let use_64x64 = r.is_multiple_of(64)
                && c.is_multiple_of(64)
                && (t.data as u64).is_multiple_of(16);
            let f = if use_64x64 && st == Storage::Bf16 {
                get_or_load(quant_both_64x64_bf16_kernel_name(fmt), || {
                    fp8_quant::emit_quant_both_64x64_bf16_ptx(fmt)
                })
            } else if use_64x64 && st == Storage::F32 {
                get_or_load(quant_both_64x64_f32_kernel_name(fmt), || {
                    fp8_quant::emit_quant_both_64x64_f32_ptx(fmt)
                })
            } else {
                get_or_load(quant_both_tiled_kernel_name(fmt, st), || {
                    fp8_quant::emit_quant_both_tiled_ptx(fmt, st)
                })
            };
            let Some(f) = f else {
                return None;
            };
            let (rows_q, cols_t_q) = match orient {
                MxOrient::Rows => (data, oq),
                MxOrient::ColsT => (oq, data),
            };
            let mut s_arg = t.data as u64;
            let mut rq_arg = rows_q;
            let mut cq_arg = cols_t_q;
            let mut sc_arg = scale;
            let mut osc_arg = scale;
            let mut r_u = r as u32;
            let mut c_u = c as u32;
            let mut args = [
                &mut s_arg as *mut u64 as *mut c_void,
                &mut rq_arg as *mut u64 as *mut c_void,
                &mut cq_arg as *mut u64 as *mut c_void,
                &mut sc_arg as *mut u64 as *mut c_void,
                &mut osc_arg as *mut u64 as *mut c_void,
                &mut r_u as *mut u32 as *mut c_void,
                &mut c_u as *mut u32 as *mut c_void,
            ];
            let tile = if use_64x64 { 64 } else { 32 };
            if !launch_2d_block(f, (c / tile) as u32, (r / tile) as u32, 32, 8, &mut args) {
                return None;
            }
            return Some(Fp8Op { data, scale, owned: false });
        }
        if needs_quant && !quant_only(t.data as u64, st, r, c, orient, fmt, data, scale) {
            return None;
        }
        return Some(Fp8Op { data, scale, owned: false });
    }
    let op = Fp8Op {
        data: super::inner::alloc_managed(bytes) as u64,
        scale: super::inner::alloc_managed(8) as u64,
        owned: true,
    };
    if !quantize_into(t.data as u64, st, r, c, orient, fmt, op.data, op.scale) {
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
    let x = acquire_or_quant_act(a, m, k, MxOrient::Rows, act_fmt, a_st, transb)?;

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

    let Some(gt) = acquire_or_quant_act(g, n, dout, MxOrient::ColsT, Fp8Format::E5m2, g_st, false) else {
        return decline(false);
    };
    let Some(xt) = acquire_or_quant_act(x, n, di, MxOrient::ColsT, Fp8Format::E4m3, x_st, false) else {
        return decline(false);
    };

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
