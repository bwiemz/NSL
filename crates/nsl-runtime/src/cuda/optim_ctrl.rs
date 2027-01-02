//! Zero-sync GPU optimizer control block, batched multi-tensor gradient
//! clipping (`sum_sq` + `clip_scale`), and cached parameter-table launchers.
//!
//! Eliminates all per-step host-GPU synchronization (`cuCtxSynchronize`,
//! `cuStreamSynchronize`, pageable D2H) from the optimizer step so the entire
//! training step (forward + loss + backward + grad_clip + MultiAdamW) can be
//! captured into a single `CUgraphExec` while still updating per-step LR
//! schedules, bias corrections, and gradient clip factors.

use std::collections::HashMap;
use std::ffi::c_void;

use cudarc::driver::sys::{
    CUdeviceptr, CUresult, cuMemAllocHost_v2, cuMemAlloc_v2, cuMemFreeHost, cuMemFree_v2,
    cuMemcpyHtoDAsync_v2, cuMemcpyHtoD_v2, cuStreamSynchronize,
};
use nsl_kir::kernels::optim::Theta;

use super::{context, fused_kernels, inner, kernels};

const SUM_SQ_BLOCKS: i64 = 256;
const CTRL_SLOTS: usize = 4;
const CTRL_MAX_BUCKETS: usize = 16;

fn raw_alloc(bytes: usize) -> u64 {
    if bytes == 0 {
        return 0;
    }
    inner::ensure_context();
    let mut ptr: CUdeviceptr = 0;
    let rc = unsafe { cuMemAlloc_v2(&mut ptr, bytes) };
    assert_eq!(
        rc,
        CUresult::CUDA_SUCCESS,
        "optim_ctrl cuMemAlloc_v2({bytes}) failed: {rc:?}"
    );
    ptr as u64
}

fn raw_free(ptr: u64) {
    if ptr != 0 {
        unsafe {
            cuMemFree_v2(ptr as CUdeviceptr);
        }
    }
}

struct CachedMultiTable {
    sig: Vec<u64>,
    tabs: [u64; 6],
    ntab: u64,
    blk_param: u64,
    blk_base: u64,
    blk_count: usize,
}

impl Drop for CachedMultiTable {
    fn drop(&mut self) {
        for p in self.tabs {
            raw_free(p);
        }
        raw_free(self.ntab);
        raw_free(self.blk_param);
        raw_free(self.blk_base);
    }
}

#[derive(Default)]
pub(crate) struct DeviceOptimCtrl {
    clip_partials: u64,
    clip_scale: u64,
    one_f32: u64,
    clip_ptrs: u64,
    clip_lens: u64,
    clip_cap: usize,
    clip_sig: Vec<(u64, u64)>,
    ctrl_buckets: Vec<u64>,
    host_pinned: *mut f32,
    host_cap_buckets: usize,
    tables: HashMap<u64, Vec<CachedMultiTable>>,
}

// SAFETY: `host_pinned` and CUDA device pointers belong to this CUDA context
// and are accessed only under `CudaContext::with_cache`'s mutex.
unsafe impl Send for DeviceOptimCtrl {}

impl Drop for DeviceOptimCtrl {
    fn drop(&mut self) {
        self.tables.clear();
        raw_free(self.clip_partials);
        raw_free(self.clip_scale);
        raw_free(self.one_f32);
        raw_free(self.clip_ptrs);
        raw_free(self.clip_lens);
        for p in self.ctrl_buckets.drain(..) {
            raw_free(p);
        }
        if !self.host_pinned.is_null() {
            unsafe {
                cuMemFreeHost(self.host_pinned as *mut c_void);
            }
            self.host_pinned = std::ptr::null_mut();
        }
    }
}

impl DeviceOptimCtrl {
    fn ensure_base(&mut self) {
        if self.clip_partials == 0 {
            self.clip_partials = raw_alloc((SUM_SQ_BLOCKS as usize) * 8);
        }
        if self.clip_scale == 0 {
            self.clip_scale = raw_alloc(4);
            let one = 1.0f32;
            unsafe {
                cuMemcpyHtoD_v2(
                    self.clip_scale as CUdeviceptr,
                    &one as *const f32 as *const c_void,
                    4,
                );
            }
        }
        if self.one_f32 == 0 {
            self.one_f32 = raw_alloc(4);
            let one = 1.0f32;
            unsafe {
                cuMemcpyHtoD_v2(
                    self.one_f32 as CUdeviceptr,
                    &one as *const f32 as *const c_void,
                    4,
                );
            }
        }
        if self.host_pinned.is_null() {
            inner::ensure_context();
            let cap_buckets = CTRL_MAX_BUCKETS;
            let bytes = CTRL_SLOTS * cap_buckets * 4 * std::mem::size_of::<f32>();
            let mut p: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { cuMemAllocHost_v2(&mut p, bytes) };
            assert_eq!(
                rc,
                CUresult::CUDA_SUCCESS,
                "optim_ctrl cuMemAllocHost_v2 failed: {rc:?}"
            );
            self.host_pinned = p as *mut f32;
            self.host_cap_buckets = cap_buckets;
        }
    }

    fn ensure_bucket(&mut self, bucket_idx: usize) -> (u64, *mut f32) {
        self.ensure_base();
        if bucket_idx >= self.host_cap_buckets {
            // Grow pinned control block if a model exceeds 16 buckets.
            let new_cap = (bucket_idx + 1).next_power_of_two();
            let new_bytes = CTRL_SLOTS * new_cap * 4 * std::mem::size_of::<f32>();
            let mut p: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { cuMemAllocHost_v2(&mut p, new_bytes) };
            assert_eq!(rc, CUresult::CUDA_SUCCESS, "optim_ctrl grow pinned failed");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.host_pinned,
                    p as *mut f32,
                    CTRL_SLOTS * self.host_cap_buckets * 4,
                );
                cuMemFreeHost(self.host_pinned as *mut c_void);
            }
            self.host_pinned = p as *mut f32;
            self.host_cap_buckets = new_cap;
        }
        while self.ctrl_buckets.len() <= bucket_idx {
            self.ctrl_buckets.push(raw_alloc(16));
        }
        let dev_ptr = self.ctrl_buckets[bucket_idx];
        let slot0_ptr = unsafe { self.host_pinned.add(bucket_idx * 4) };
        (dev_ptr, slot0_ptr)
    }

    fn get_or_build_tables(
        &mut self,
        tag: u64,
        slices: &[&[u64]],
        lens: &[u32],
        block_span: u32,
    ) -> ([u64; 6], u64, u64, u64, usize) {
        let mut sig = Vec::with_capacity(slices.iter().map(|s| s.len()).sum::<usize>() + lens.len() + 1);
        sig.push(tag);
        for s in slices {
            sig.extend_from_slice(s);
        }
        for &l in lens {
            sig.push(u64::from(l));
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &w in &sig {
            h ^= w;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        let bucket = self.tables.entry(h).or_default();
        if let Some(found) = bucket.iter().find(|t| t.sig == sig) {
            return (
                found.tabs,
                found.ntab,
                found.blk_param,
                found.blk_base,
                found.blk_count,
            );
        }
        let k = lens.len();
        let mut tabs = [0u64; 6];
        for (i, s) in slices.iter().enumerate() {
            if !s.is_empty() {
                let bytes = s.len() * 8;
                let p = raw_alloc(bytes);
                let rc = unsafe {
                    cuMemcpyHtoD_v2(p as CUdeviceptr, s.as_ptr() as *const c_void, bytes)
                };
                assert_eq!(rc, CUresult::CUDA_SUCCESS, "optim_ctrl tab upload failed");
                tabs[i] = p;
            }
        }
        let ntab = raw_alloc(k * 4);
        let rc = unsafe {
            cuMemcpyHtoD_v2(ntab as CUdeviceptr, lens.as_ptr() as *const c_void, k * 4)
        };
        assert_eq!(rc, CUresult::CUDA_SUCCESS, "optim_ctrl ntab upload failed");

        let (bparam, bbase) = crate::fase_step::build_block_tables(lens, block_span);
        let blk_count = bparam.len();
        let blk_param = raw_alloc(blk_count * 4);
        let blk_base = raw_alloc(blk_count * 4);
        unsafe {
            cuMemcpyHtoD_v2(
                blk_param as CUdeviceptr,
                bparam.as_ptr() as *const c_void,
                blk_count * 4,
            );
            cuMemcpyHtoD_v2(
                blk_base as CUdeviceptr,
                bbase.as_ptr() as *const c_void,
                blk_count * 4,
            );
        }
        crate::fase_step::FASE_BLK_TABLE_BUILDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        bucket.push(CachedMultiTable {
            sig,
            tabs,
            ntab,
            blk_param,
            blk_base,
            blk_count,
        });
        (tabs, ntab, blk_param, blk_base, blk_count)
    }
}

/// 0-sync device-side gradient clipping: computes `sum_sq` across all live GPU
/// `m_partial` tensors in 1 grid and stores `clip_scale: f32` into the
/// context's persistent control buffer.
pub(crate) fn gpu_fase_clip_device_f32(tensors: &[i64], max_norm: f64) -> bool {
    use crate::tensor::NslTensor;
    let mut sig: Vec<(u64, u64)> = Vec::with_capacity(tensors.len());
    for &p in tensors {
        if p == 0 {
            continue;
        }
        let t = NslTensor::from_ptr_ref(p);
        if t.len <= 0 {
            continue;
        }
        if t.device <= 0 || t.dtype != 1 || !t.is_contiguous() {
            return false;
        }
        sig.push((t.data as u64, t.len as u64));
    }

    let (ptrs_dev, lens_dev, n_tensors, partials_dev, scale_dev) =
        context::current().with_cache(|c: &mut DeviceOptimCtrl| {
            c.ensure_base();
            if sig.is_empty() {
                return (0, 0, 0u64, c.clip_partials, c.clip_scale);
            }
            if c.clip_sig != sig {
                if c.clip_cap > 0 {
                    unsafe {
                        cuStreamSynchronize(inner::current_stream());
                    }
                }
                if sig.len() > c.clip_cap {
                    raw_free(c.clip_ptrs);
                    raw_free(c.clip_lens);
                    c.clip_cap = sig.len().next_power_of_two();
                    c.clip_ptrs = raw_alloc(c.clip_cap * 8);
                    c.clip_lens = raw_alloc(c.clip_cap * 8);
                }
                let ptrs: Vec<u64> = sig.iter().map(|&(p, _)| p).collect();
                let lens: Vec<u64> = sig.iter().map(|&(_, l)| l).collect();
                unsafe {
                    cuMemcpyHtoD_v2(
                        c.clip_ptrs as CUdeviceptr,
                        ptrs.as_ptr() as *const c_void,
                        ptrs.len() * 8,
                    );
                    cuMemcpyHtoD_v2(
                        c.clip_lens as CUdeviceptr,
                        lens.as_ptr() as *const c_void,
                        lens.len() * 8,
                    );
                }
                c.clip_sig = sig.clone();
            }
            (
                c.clip_ptrs,
                c.clip_lens,
                sig.len() as u64,
                c.clip_partials,
                c.clip_scale,
            )
        });

    if n_tensors == 0 {
        let (dev_s, pin_s) = context::current().with_cache(|c: &mut DeviceOptimCtrl| {
            let (_, pin) = c.ensure_bucket(CTRL_MAX_BUCKETS - 1);
            (c.clip_scale, pin)
        });
        unsafe {
            *pin_s = 1.0f32;
            let _ = cuMemcpyHtoDAsync_v2(
                dev_s as CUdeviceptr,
                pin_s as *const c_void,
                4,
                inner::current_stream(),
            );
        }
        return true;
    }

    let all_16b_aligned = sig.iter().all(|&(p, _)| p.is_multiple_of(16));
    let mut p_arg = ptrs_dev;
    let mut l_arg = lens_dev;
    let mut n_arg = n_tensors;
    let mut out_arg = partials_dev;
    let args1 = [
        &mut p_arg as *mut u64 as *mut c_void,
        &mut l_arg as *mut u64 as *mut c_void,
        &mut n_arg as *mut u64 as *mut c_void,
        &mut out_arg as *mut u64 as *mut c_void,
    ];
    let (ssq_ptx, ssq_name) = if all_16b_aligned {
        (
            fused_kernels::multi_sum_sq_v4_f64_f32_ptx().as_ptr(),
            c"nsl_multi_sum_sq_v4_f64_f32".as_ptr().cast(),
        )
    } else {
        (
            fused_kernels::multi_sum_sq_f64_f32_ptx().as_ptr(),
            c"nsl_multi_sum_sq_f64_f32".as_ptr().cast(),
        )
    };
    let rc1 = inner::kernel_launch(
        ssq_ptx,
        ssq_name,
        [SUM_SQ_BLOCKS, 1, 1],
        [256, 1, 1],
        &args1,
        (SUM_SQ_BLOCKS * 8) as u32,
    );
    assert_eq!(rc1 as u32, 0, "multi_sum_sq kernel failed: {rc1:?}");

    let mut parts_arg = partials_dev;
    let mut np_arg = SUM_SQ_BLOCKS as u64;
    let mut max_arg = max_norm;
    let mut sc_arg = scale_dev;
    let args2 = [
        &mut parts_arg as *mut u64 as *mut c_void,
        &mut np_arg as *mut u64 as *mut c_void,
        &mut max_arg as *mut f64 as *mut c_void,
        &mut sc_arg as *mut u64 as *mut c_void,
    ];
    let rc2 = inner::kernel_launch(
        fused_kernels::clip_scale_from_partials_f64_ptx().as_ptr(),
        c"nsl_clip_scale_from_partials_f64".as_ptr().cast(),
        [1, 1, 1],
        [256, 1, 1],
        &args2,
        (SUM_SQ_BLOCKS * 8) as u32,
    );
    assert_eq!(rc2 as u32, 0, "clip_scale kernel failed: {rc2:?}");
    true
}

/// 0-sync device-control-block multi-tensor AdamW launch for any `Theta`
/// (`F32`, `Bf16Split`, `Bf16Master`, `Bf16Sr`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_fase_fused_adamw_step_multi_ctrl(
    bucket_idx: usize,
    theta: Theta,
    m_bf16: bool,
    thetas: &[u64],
    masters: &[u64],
    ms: &[u64],
    vs: &[u64],
    mps: &[u64],
    ctrs: &[u64],
    lens: &[u32],
    b1: f32,
    omb1: f32,
    b2: f32,
    omb2: f32,
    eps: f32,
    neg_lr: f32,
    neg_lr_wd: f32,
    bc1: f32,
    bc2: f32,
    bucket_wd: f32,
    has_wd: bool,
    use_dev_clip: bool,
    sr_key: u64,
    keep_mp: bool,
) {
    let k = thetas.len();
    if k == 0 {
        return;
    }
    let theta_code: u64 = match theta {
        Theta::F32 => 0,
        Theta::Bf16Master(nsl_kir::kernels::optim::Image::Rne) => 1,
        Theta::Bf16Master(nsl_kir::kernels::optim::Image::HalfTowardTruncation) => 2,
        Theta::Bf16Split => 3,
        Theta::Bf16Sr => 4,
    };
    let vec_w: usize = if matches!(theta, Theta::F32 | Theta::Bf16Split)
        && lens.iter().all(|&l| l.is_multiple_of(4))
        && thetas.iter().all(|p| p.is_multiple_of(16))
        && (theta != Theta::Bf16Split || masters.iter().all(|p| p.is_multiple_of(16)))
        && ms.iter().all(|p| p.is_multiple_of(16))
        && vs.iter().all(|p| p.is_multiple_of(16))
        && mps.iter().all(|p| p.is_multiple_of(16))
    {
        4
    } else {
        1
    };
    let block_span: u32 = 256 * (vec_w as u32);
    let tag = theta_code | (u64::from(m_bf16) << 8) | ((vec_w as u64) << 16);
    let slices: [&[u64]; 6] = [thetas, masters, ms, vs, mps, ctrs];

    let (tabs, ntab, blk_param, blk_base, blk_count, dev_ctrl, pinned_ctrl, clip_ptr) =
        context::current().with_cache(|c: &mut DeviceOptimCtrl| {
            let (tabs, ntab, bp, bb, bc) = c.get_or_build_tables(tag, &slices, lens, block_span);
            let (dev_ctrl, pinned_ctrl) = c.ensure_bucket(bucket_idx);
            let clip_ptr = if use_dev_clip { c.clip_scale } else { c.one_f32 };
            (tabs, ntab, bp, bb, bc, dev_ctrl, pinned_ctrl, clip_ptr)
        });

    if super::step_graph::is_capturing() {
        super::step_graph::record_bucket(bucket_idx, dev_ctrl, bucket_wd, has_wd);
    } else {
        let dyn_scalars = [neg_lr, neg_lr_wd, bc1, bc2];
        unsafe {
            std::ptr::copy_nonoverlapping(dyn_scalars.as_ptr(), pinned_ctrl, 4);
            let rc = cuMemcpyHtoDAsync_v2(
                dev_ctrl as CUdeviceptr,
                pinned_ctrl as *const c_void,
                16,
                inner::current_stream(),
            );
            assert_eq!(
                rc,
                CUresult::CUDA_SUCCESS,
                "optim_ctrl async scalar upload failed"
            );
        }
    }

    let needs_master = matches!(theta, Theta::Bf16Master(_) | Theta::Bf16Split);
    let needs_ctr = theta == Theta::Bf16Sr;
    let [mut t0, mut tw, mut tm, mut tv, mut tmp, mut tctr] = tabs;
    let mut tn = ntab;
    let (mut b1_v, mut omb1_v, mut b2_v, mut omb2_v, mut eps_v) = (b1, omb1, b2, omb2, eps);
    let (mut nlr_v, mut nlrwd_v, mut bc1_v, mut bc2_v) = (neg_lr, neg_lr_wd, bc1, bc2);
    let mut has_wd_u = u32::from(has_wd);
    let mut key_v = sr_key;
    let (mut bp_v, mut bb_v) = (blk_param, blk_base);
    let mut ctrl_arg = dev_ctrl;
    let mut clip_arg = clip_ptr;

    let a = |p: &mut u64| p as *mut u64 as *mut c_void;
    let f = |p: &mut f32| p as *mut f32 as *mut c_void;
    let mut args: Vec<*mut c_void> = vec![a(&mut t0)];
    if needs_master {
        args.push(a(&mut tw));
    }
    args.extend([a(&mut tm), a(&mut tv), a(&mut tmp), a(&mut tn)]);
    args.extend([
        f(&mut b1_v),
        f(&mut omb1_v),
        f(&mut b2_v),
        f(&mut omb2_v),
        f(&mut eps_v),
        f(&mut nlr_v),
        f(&mut nlrwd_v),
        f(&mut bc1_v),
        f(&mut bc2_v),
    ]);
    args.push(&mut has_wd_u as *mut u32 as *mut c_void);
    if needs_ctr {
        args.push(a(&mut key_v));
        args.push(a(&mut tctr));
    }
    args.extend([
        a(&mut bp_v),
        a(&mut bb_v),
        a(&mut ctrl_arg),
        a(&mut clip_arg),
    ]);

    let (ptx, name) = if vec_w > 1 {
        kernels::fase_multi_ctrl_vec_ptx(theta, m_bf16, keep_mp, vec_w)
    } else {
        kernels::fase_multi_ctrl_ptx(theta, m_bf16, keep_mp)
    };
    let result = inner::kernel_launch(
        ptx.as_ptr(),
        name.as_ptr(),
        [blk_count as i64, 1, 1],
        [256, 1, 1],
        &args,
        0,
    );
    assert_eq!(result as u32, 0, "GPU {} failed: {}", name, result as u32);
    if !matches!(theta, Theta::F32)
        && crate::storage_dt::declared_gemm_dtype() != nsl_abi::wire::gemm_dtype::BF16
    {
        for (&th, &len) in thetas.iter().zip(lens.iter()) {
            super::bf16_cast_cache::note_stored_param_stepped(th, len as usize);
        }
    }
    inner::sync_after_kernel();
}
