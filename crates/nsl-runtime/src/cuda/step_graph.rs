//! Full-step 2-slot ping-pong CUDA Graph capture and replay (`StepGraph`).
//!
//! Captures an entire GPU `precision="bf16"` training step (`forward + loss +
//! backward + 0-sync grad_clip + ctrl MultiAdamW`) into a single `CUgraphExec`
//! after warmup steps `0..1` finish `cuBLASLt` heuristic autotuning and cache
//! warmup. Steady steps `3..N` execute with 1 `cuGraphLaunch` per step,
//! updating per-step token batches and `[neg_lr, neg_lr_wd, bc1, bc2]` via
//! 2-slot ping-pong pinned host staging + async H2D copies.

#[cfg(feature = "cuda")]
mod cuda_imp {
use super::{STEP_GRAPH_CAPTURING, STEP_GRAPH_HAS_EXEC};
use std::ffi::c_void;
use std::sync::atomic::Ordering;

use cudarc::driver::sys::{
    CUdeviceptr, CUevent, CUgraph, CUgraphExec, CUresult, CUstreamCaptureMode, cuEventCreate,
    cuEventDestroy_v2, cuEventRecord, cuEventSynchronize, cuGraphDestroy, cuGraphExecDestroy,
    cuGraphInstantiateWithFlags, cuGraphLaunch, cuMemAllocHost_v2, cuMemAlloc_v2, cuMemFreeHost,
    cuMemFree_v2, cuMemcpyDtoDAsync_v2, cuMemcpyDtoD_v2, cuMemcpyHtoDAsync_v2, cuMemcpyHtoD_v2,
    cuStreamBeginCapture_v2, cuStreamEndCapture, cuStreamSynchronize,
};

use super::super::{bf16_cast_cache, context, inner};
use crate::dict::{nsl_dict_contains, nsl_dict_peek_str, nsl_dict_set_owned};
use crate::tensor::NslTensor;

#[derive(Default)]
pub(crate) struct StepGraphState {
    step_idx: u64,
    exec: usize,
    eviction_epoch: u64,
    disabled: bool,
    device_id: u8,
    d_ids: u64,
    ids_bytes: usize,
    ids_shape: Vec<i64>,
    ids_dtype: u16,
    d_labels: u64,
    labels_bytes: usize,
    labels_shape: Vec<i64>,
    labels_dtype: u16,
    cap_num_valid: usize,
    htod_slab: usize,
    htod_slab_cap: usize,
    htod_slab_off: usize,
    d_loss: u64,
    pinned_ids: [usize; 2],
    pinned_labels: [usize; 2],
    pinned_ctrl: [usize; 2],
    slot_events: [usize; 2],
    /// `(bucket_idx, dev_ctrl_ptr, bucket_wd, has_wd)` recorded during capture.
    buckets: Vec<(usize, u64, f32, bool)>,
    cap_lr: f64,
    cap_bc1: f64,
    cap_bc2: f64,
    pending_loss: i64,
}

unsafe impl Send for StepGraphState {}

impl StepGraphState {
    fn reset_capture(&mut self) {
        if self.exec != 0 {
            STEP_GRAPH_HAS_EXEC.store(false, Ordering::Release);
            for &ev in &self.slot_events {
                if ev != 0 {
                    unsafe {
                        cuEventSynchronize(ev as CUevent);
                    }
                }
            }
            unsafe {
                cuGraphExecDestroy(self.exec as CUgraphExec);
            }
            self.exec = 0;
        }
        self.buckets.clear();
    }
}

impl Drop for StepGraphState {
    fn drop(&mut self) {
        if self.pending_loss != 0 {
            crate::tensor::nsl_tensor_free(self.pending_loss);
            self.pending_loss = 0;
        }
        if self.exec != 0 {
            STEP_GRAPH_HAS_EXEC.store(false, Ordering::Release);
            unsafe {
                cuGraphExecDestroy(self.exec as CUgraphExec);
            }
            self.exec = 0;
        }
        for p in [self.d_ids, self.d_labels, self.d_loss] {
            if p != 0 {
                unsafe {
                    cuMemFree_v2(p as CUdeviceptr);
                }
            }
        }
        for arr in [&mut self.pinned_ids, &mut self.pinned_labels, &mut self.pinned_ctrl] {
            for p in arr.iter_mut() {
                if *p != 0 {
                    unsafe {
                        cuMemFreeHost(*p as *mut c_void);
                    }
                    *p = 0;
                }
            }
        }
        if self.htod_slab != 0 {
            unsafe {
                cuMemFreeHost(self.htod_slab as *mut c_void);
            }
            self.htod_slab = 0;
            self.htod_slab_cap = 0;
            self.htod_slab_off = 0;
        }
        for ev in self.slot_events.iter_mut() {
            if *ev != 0 {
                unsafe {
                    cuEventDestroy_v2(*ev as CUevent);
                }
                *ev = 0;
            }
        }
    }
}

fn raw_alloc(bytes: usize) -> u64 {
    let mut ptr: CUdeviceptr = 0;
    let rc = unsafe { cuMemAlloc_v2(&mut ptr, bytes.max(4)) };
    assert_eq!(rc, CUresult::CUDA_SUCCESS, "step_graph cuMemAlloc_v2 failed: {rc:?}");
    ptr as u64
}

fn pinned_alloc(bytes: usize) -> usize {
    let mut p: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { cuMemAllocHost_v2(&mut p, bytes.max(4)) };
    assert_eq!(rc, CUresult::CUDA_SUCCESS, "step_graph cuMemAllocHost_v2 failed: {rc:?}");
    p as usize
}

fn make_event() -> usize {
    let mut ev: CUevent = std::ptr::null_mut();
    let rc = unsafe { cuEventCreate(&mut ev, 0x2) };
    assert_eq!(rc, CUresult::CUDA_SUCCESS, "step_graph cuEventCreate failed: {rc:?}");
    ev as usize
}

fn elem_size(dtype: u16) -> Option<usize> {
    let sz = crate::tensor::dtype_element_size(dtype);
    (sz > 0).then_some(sz)
}

fn tensor_shape(t: &NslTensor) -> Vec<i64> {
    if t.ndim <= 0 || t.shape.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(t.shape, t.ndim as usize) }.to_vec()
    }
}

fn make_unowned_gpu_tensor(dev_ptr: u64, shape: &[i64], dtype: u16, device: u8) -> i64 {
    let total: i64 = shape.iter().product();
    let sp = NslTensor::copy_shape(shape.as_ptr(), shape.len() as i64);
    let strides = NslTensor::compute_strides(sp, shape.len() as i64);
    NslTensor::publish(Box::new(NslTensor::new(
        dev_ptr as *mut c_void,
        sp,
        strides,
        shape.len() as i64,
        total,
        device,
        dtype,
        1,
        0,
    )))
}

/// Record a bucket updated during `StepGraph` capture so replay refreshes its
/// 16-byte `[neg_lr, neg_lr_wd, bc1, bc2]` slot before launching `CUgraphExec`.
pub(crate) fn record_bucket(bidx: usize, dev_ctrl: u64, bucket_wd: f32, has_wd: bool) {
    context::current().with_cache(|sg: &mut StepGraphState| {
        if !sg.buckets.iter().any(|&(idx, ..)| idx == bidx) {
            sg.buckets.push((bidx, dev_ctrl, bucket_wd, has_wd));
        }
    });
}

/// Persistent `i64` device targets pointer used by `nsl_fused_lce_targets_i64_alloc`
/// during `StepGraph` capture so `fused_lce` avoids per-step `alloc + HtoD`.
pub(crate) fn captured_lce_targets_dev(expected_rows: usize) -> Option<u64> {
    context::current().with_cache(|sg: &mut StepGraphState| {
        (sg.d_labels != 0 && sg.labels_bytes >= expected_rows * 8).then_some(sg.d_labels)
    })
}

/// Stages a constant host buffer into pre-allocated graph-owned pinned memory
/// during `StepGraph` capture so `cuMemcpyHtoDAsync_v2` succeeds without calling
/// `cuMemAllocHost_v2` inside stream capture.
pub(crate) fn stage_capture_htod(src_host: *const c_void, size_bytes: usize) -> *const c_void {
    let aligned = (size_bytes + 15) & !15;
    let dst = context::current().with_cache(|sg: &mut StepGraphState| {
        assert!(
            sg.htod_slab != 0 && sg.htod_slab_off + aligned <= sg.htod_slab_cap,
            "step_graph htod_slab exhausted ({} + {} > {})",
            sg.htod_slab_off,
            aligned,
            sg.htod_slab_cap
        );
        let p = unsafe { (sg.htod_slab as *mut u8).add(sg.htod_slab_off) };
        sg.htod_slab_off += aligned;
        p
    });
    unsafe {
        std::ptr::copy_nonoverlapping(src_host as *const u8, dst, size_bytes);
    }
    dst as *const c_void
}

/// True if `dev_ptr` is `StepGraph`'s persistent `d_labels` buffer (not owned by `CachingAllocator`).
pub(crate) fn is_captured_targets_ptr(dev_ptr: u64) -> bool {
    dev_ptr != 0 && context::current().with_cache(|sg: &mut StepGraphState| sg.d_labels == dev_ptr)
}

fn upload_labels_i64_tensor(
    dst_dev: u64,
    pinned: usize,
    src: &NslTensor,
    dst_bytes: usize,
    async_stream: Option<cudarc::driver::sys::CUstream>,
) -> usize {
    let n = src.len as usize;
    if dst_bytes == 0 || n == 0 {
        return 0;
    }
    let num_valid: usize;
    let convert_into = |dst: &mut [i64]| -> usize {
        let mut valid = 0usize;
        match (src.device, src.dtype) {
            (0, crate::tensor::DTYPE_I32) => {
                let s = unsafe { std::slice::from_raw_parts(src.data as *const i32, n) };
                for (di, &si) in dst.iter_mut().zip(s.iter()) {
                    let v = si as i64;
                    if v >= 0 {
                        valid += 1;
                        *di = v;
                    } else {
                        *di = crate::fused_linear_ce::FUSED_IGNORE_INDEX;
                    }
                }
            }
            (0, crate::tensor::DTYPE_F32) => {
                let s = unsafe { std::slice::from_raw_parts(src.data as *const f32, n) };
                for (di, &si) in dst.iter_mut().zip(s.iter()) {
                    let v = si.round() as i64;
                    if v >= 0 {
                        valid += 1;
                        *di = v;
                    } else {
                        *di = crate::fused_linear_ce::FUSED_IGNORE_INDEX;
                    }
                }
            }
            (0, crate::tensor::DTYPE_F64) => {
                let s = unsafe { std::slice::from_raw_parts(src.data as *const f64, n) };
                for (di, &si) in dst.iter_mut().zip(s.iter()) {
                    let v = si.round() as i64;
                    if v >= 0 {
                        valid += 1;
                        *di = v;
                    } else {
                        *di = crate::fused_linear_ce::FUSED_IGNORE_INDEX;
                    }
                }
            }
            _ => {}
        }
        valid
    };
    if let Some(st) = async_stream {
        unsafe {
            let d = std::slice::from_raw_parts_mut(pinned as *mut i64, n);
            num_valid = convert_into(d);
            cuMemcpyHtoDAsync_v2(dst_dev as CUdeviceptr, pinned as *const c_void, dst_bytes, st);
        }
    } else {
        let mut tmp = vec![0i64; n];
        num_valid = convert_into(&mut tmp);
        unsafe {
            cuMemcpyHtoD_v2(dst_dev as CUdeviceptr, tmp.as_ptr() as *const c_void, dst_bytes);
        }
    }
    num_valid
}

fn upload_batch_tensor(dst_dev: u64, pinned: usize, src: &NslTensor, bytes: usize, async_stream: Option<cudarc::driver::sys::CUstream>) {
    if bytes == 0 {
        return;
    }
    if src.device > 0 {
        if let Some(st) = async_stream {
            unsafe {
                cuMemcpyDtoDAsync_v2(dst_dev as CUdeviceptr, src.data as CUdeviceptr, bytes, st);
            }
        } else {
            unsafe {
                cuMemcpyDtoD_v2(dst_dev as CUdeviceptr, src.data as CUdeviceptr, bytes);
            }
        }
    } else if let Some(st) = async_stream {
        unsafe {
            std::ptr::copy_nonoverlapping(src.data as *const u8, pinned as *mut u8, bytes);
            cuMemcpyHtoDAsync_v2(dst_dev as CUdeviceptr, pinned as *const c_void, bytes, st);
        }
    } else {
        unsafe {
            cuMemcpyHtoD_v2(dst_dev as CUdeviceptr, src.data as *const c_void, bytes);
        }
    }
}

/// Called before `step_body` on eligible GPU `precision="bf16"` train loops.
/// Returns:
/// - `0`: run eagerly (warmup or ineligible/disabled)
/// - `1`: capture started (`step_body + bwd + optim` runs under stream capture; caller must call `nsl_step_graph_end`)
/// - `2`: replayed captured `CUgraphExec` (`nsl_step_graph_replay_loss()` holds the loss tensor)
#[unsafe(no_mangle)]
pub extern "C" fn nsl_step_graph_begin(
    batch_dict: i64,
    lr: f64,
    bc1_inv: f64,
    bc2_inv: f64,
) -> i64 {
    if std::env::var("NSL_CUDA_GRAPHS").ok().as_deref() == Some("0")
        || crate::cuda::inner::sync_mode_enabled()
        || crate::kernel_profiler::kernel_profiler_enabled()
    {
        if std::env::var("NSL_CUDA_GRAPH_LOG").ok().as_deref() == Some("1") {
            eprintln!("[step-graph] skip: env/sync/prof");
        }
        return 0;
    }
    let key_ids = c"input_ids".as_ptr() as i64;
    let key_lbl = c"labels".as_ptr() as i64;
    if batch_dict == 0
        || nsl_dict_contains(batch_dict, key_ids) == 0
        || nsl_dict_contains(batch_dict, key_lbl) == 0
    {
        if std::env::var("NSL_CUDA_GRAPH_LOG").ok().as_deref() == Some("1") {
            eprintln!("[step-graph] skip: batch_dict={batch_dict}");
        }
        return 0;
    }

    let ids_ptr = nsl_dict_peek_str(batch_dict, key_ids);
    let lbl_ptr = nsl_dict_peek_str(batch_dict, key_lbl);
    if ids_ptr == 0 || lbl_ptr == 0 {
        return 0;
    }
    let ids = NslTensor::from_ptr_ref(ids_ptr);
    let lbl = NslTensor::from_ptr_ref(lbl_ptr);
    if !ids.is_contiguous() || !lbl.is_contiguous() || ids.len <= 0 || lbl.len <= 0 {
        if std::env::var("NSL_CUDA_GRAPH_LOG").ok().as_deref() == Some("1") {
            eprintln!("[step-graph] skip contig/len: ids=({},{},{}) lbl=({},{},{})", ids.is_contiguous(), ids.len, ids.dtype, lbl.is_contiguous(), lbl.len, lbl.dtype);
        }
        return 0;
    }
    let Some(ids_esz) = elem_size(ids.dtype) else {
        return 0;
    };
    if lbl.device != 0
        || !matches!(
            lbl.dtype,
            crate::tensor::DTYPE_I32 | crate::tensor::DTYPE_F32 | crate::tensor::DTYPE_F64
        )
    {
        return 0;
    }
    let ids_bytes = ids.len as usize * ids_esz;
    let lbl_bytes = lbl.len as usize * 8;
    let ids_shape = tensor_shape(ids);
    let lbl_shape = tensor_shape(lbl);
    let ids_dtype = ids.dtype;
    let lbl_dtype = lbl.dtype;

    inner::ensure_context();
    let stream = inner::current_stream();
    let dev_id = context::current().device.max(1) as u8;
    let cur_epoch = bf16_cast_cache::EVICTION_EPOCH.load(Ordering::Acquire);

    enum Action {
        Warmup,
        Capture,
        Replay {
            exec: usize,
            d_ids: u64,
            d_labels: u64,
            cap_num_valid: usize,
            d_loss: u64,
            pinned_ids: usize,
            pinned_labels: usize,
            pinned_ctrl: usize,
            slot_ev: usize,
            buckets: Vec<(usize, u64, f32, bool)>,
            dev_id: u8,
        },
    }

    let action = context::current().with_cache(|sg: &mut StepGraphState| {
        if sg.disabled {
            return Action::Warmup;
        }
        if sg.step_idx < 3 {
            sg.step_idx += 1;
            return Action::Warmup;
        }
        if sg.exec != 0 {
            if sg.eviction_epoch != cur_epoch
                || sg.ids_shape != ids_shape
                || sg.ids_dtype != ids_dtype
                || sg.labels_shape != lbl_shape
                || sg.labels_dtype != lbl_dtype
            {
                sg.reset_capture();
            } else {
                let slot = (sg.step_idx as usize) & 1;
                sg.step_idx += 1;
                return Action::Replay {
                    exec: sg.exec,
                    d_ids: sg.d_ids,
                    d_labels: sg.d_labels,
                    cap_num_valid: sg.cap_num_valid,
                    d_loss: sg.d_loss,
                    pinned_ids: sg.pinned_ids[slot],
                    pinned_labels: sg.pinned_labels[slot],
                    pinned_ctrl: sg.pinned_ctrl[slot],
                    slot_ev: sg.slot_events[slot],
                    buckets: sg.buckets.clone(),
                    dev_id: sg.device_id,
                };
            }
        }

        // Prepare buffers for capture.
        if sg.d_ids == 0 || sg.ids_bytes < ids_bytes {
            if sg.d_ids != 0 {
                unsafe { cuMemFree_v2(sg.d_ids as CUdeviceptr); }
            }
            sg.d_ids = raw_alloc(ids_bytes);
            for p in sg.pinned_ids.iter_mut() {
                if *p != 0 {
                    unsafe { cuMemFreeHost(*p as *mut c_void); }
                }
                *p = pinned_alloc(ids_bytes);
            }
        }
        if sg.d_labels == 0 || sg.labels_bytes < lbl_bytes {
            if sg.d_labels != 0 {
                unsafe { cuMemFree_v2(sg.d_labels as CUdeviceptr); }
            }
            sg.d_labels = raw_alloc(lbl_bytes);
            for p in sg.pinned_labels.iter_mut() {
                if *p != 0 {
                    unsafe { cuMemFreeHost(*p as *mut c_void); }
                }
                *p = pinned_alloc(lbl_bytes);
            }
        }
        if sg.d_loss == 0 {
            sg.d_loss = raw_alloc(4);
        }
        for p in sg.pinned_ctrl.iter_mut() {
            if *p == 0 {
                *p = pinned_alloc(32 * 4 * 4);
            }
        }
        if sg.htod_slab == 0 {
            let cap = 512 * 1024;
            sg.htod_slab = pinned_alloc(cap);
            sg.htod_slab_cap = cap;
        }
        sg.htod_slab_off = 0;
        for ev in sg.slot_events.iter_mut() {
            if *ev == 0 {
                *ev = make_event();
            }
        }
        sg.ids_bytes = ids_bytes;
        sg.ids_shape = ids_shape.clone();
        sg.ids_dtype = ids_dtype;
        sg.labels_bytes = lbl_bytes;
        sg.labels_shape = lbl_shape.clone();
        sg.labels_dtype = lbl_dtype;
        sg.device_id = dev_id;
        sg.eviction_epoch = cur_epoch;
        sg.cap_lr = lr;
        sg.cap_bc1 = bc1_inv;
        sg.cap_bc2 = bc2_inv;
        sg.buckets.clear();
        sg.step_idx += 1;
        Action::Capture
    });

    match action {
        Action::Warmup => 0,
        Action::Replay {
            exec,
            d_ids,
            d_labels,
            cap_num_valid,
            d_loss,
            pinned_ids,
            pinned_labels,
            pinned_ctrl,
            slot_ev,
            buckets,
            dev_id,
        } => {
            if slot_ev != 0 {
                unsafe {
                    cuEventSynchronize(slot_ev as CUevent);
                }
            }
            let nv = upload_labels_i64_tensor(d_labels, pinned_labels, lbl, lbl_bytes, Some(stream));
            if nv != cap_num_valid {
                // Valid token count changed (padding batch): fall back to eager for this step.
                return 0;
            }
            upload_batch_tensor(d_ids, pinned_ids, ids, ids_bytes, Some(stream));
            let ctrl_base = pinned_ctrl as *mut f32;
            for &(bidx, dev_ctrl, wd, has_wd) in &buckets {
                let vals = [
                    (-lr) as f32,
                    if has_wd { ((-lr) * wd as f64) as f32 } else { 0.0f32 },
                    bc1_inv as f32,
                    bc2_inv as f32,
                ];
                unsafe {
                    let slot_ptr = ctrl_base.add(bidx * 4);
                    std::ptr::copy_nonoverlapping(vals.as_ptr(), slot_ptr, 4);
                    let rc = cuMemcpyHtoDAsync_v2(
                        dev_ctrl as CUdeviceptr,
                        slot_ptr as *const c_void,
                        16,
                        stream,
                    );
                    assert_eq!(rc, CUresult::CUDA_SUCCESS, "step_graph ctrl H2D failed");
                }
            }
            super::super::os4_route::refresh_graph_hparams(lr);
            let rc = unsafe { cuGraphLaunch(exec as CUgraphExec, stream) };
            assert_eq!(rc, CUresult::CUDA_SUCCESS, "step_graph cuGraphLaunch failed: {rc:?}");
            if slot_ev != 0 {
                unsafe {
                    cuEventRecord(slot_ev as CUevent, stream);
                }
            }
            let loss_t = make_unowned_gpu_tensor(d_loss, &[1], 1, dev_id);
            context::current().with_cache(|sg: &mut StepGraphState| {
                if sg.pending_loss != 0 {
                    crate::tensor::nsl_tensor_free(sg.pending_loss);
                }
                sg.pending_loss = loss_t;
            });
            2
        }
        Action::Capture => {
            bf16_cast_cache::clear_transient();
            inner::drain_all_deferred_frees();
            unsafe {
                cuStreamSynchronize(stream);
            }
            let (d_ids, d_labels) = context::current().with_cache(|sg: &mut StepGraphState| {
                (sg.d_ids, sg.d_labels)
            });
            upload_batch_tensor(d_ids, 0, ids, ids_bytes, None);
            let cap_nv = upload_labels_i64_tensor(d_labels, 0, lbl, lbl_bytes, None);
            context::current().with_cache(|sg: &mut StepGraphState| {
                sg.cap_num_valid = cap_nv;
            });

            // Replace batch["input_ids"] with fixed-address GPU view; keep batch["labels"]
            // on CPU so num_valid runs on host while nsl_fused_lce_targets_i64_alloc reads d_labels.
            let gpu_ids = make_unowned_gpu_tensor(d_ids, &ids_shape, ids_dtype, dev_id);
            nsl_dict_set_owned(batch_dict, key_ids, gpu_ids);

            let rc = unsafe {
                cuStreamBeginCapture_v2(
                    stream,
                    CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            };
            if rc != CUresult::CUDA_SUCCESS {
                crate::nsl_log!(WARN, "cuda-graph", "[step-graph] capture begin failed ({rc:?}); disabling");
                context::current().with_cache(|sg: &mut StepGraphState| sg.disabled = true);
                return 0;
            }
            STEP_GRAPH_CAPTURING.store(true, Ordering::Release);
            1
        }
    }
}

/// Returns the loss `NslTensor` produced by a `nsl_step_graph_begin(...) == 2` replay.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_step_graph_replay_loss() -> i64 {
    context::current().with_cache(|sg: &mut StepGraphState| {
        let p = sg.pending_loss;
        sg.pending_loss = 0;
        p
    })
}

/// Finishes `StepGraph` capture, instantiates `CUgraphExec`, uploads step scalars,
/// and launches the captured graph once to execute the capture step on GPU.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_step_graph_end(loss_ptr: i64) -> i64 {
    STEP_GRAPH_CAPTURING.store(false, Ordering::Release);
    let stream = inner::current_stream();
    let d_loss = context::current().with_cache(|sg: &mut StepGraphState| sg.d_loss);
    if loss_ptr != 0 {
        let lt = NslTensor::from_ptr_ref(loss_ptr);
        if lt.device > 0 && lt.len == 1 && lt.dtype == 1 && d_loss != 0 {
            unsafe {
                cuMemcpyDtoDAsync_v2(d_loss as CUdeviceptr, lt.data as CUdeviceptr, 4, stream);
            }
        }
    }

    let mut graph: CUgraph = std::ptr::null_mut();
    let rc_end = unsafe { cuStreamEndCapture(stream, &mut graph) };
    if rc_end != CUresult::CUDA_SUCCESS || graph.is_null() {
        crate::nsl_log!(WARN, "cuda-graph", "[step-graph] cuStreamEndCapture failed ({rc_end:?}); disabling");
        if !graph.is_null() {
            unsafe { cuGraphDestroy(graph); }
        }
        context::current().with_cache(|sg: &mut StepGraphState| sg.disabled = true);
        return loss_ptr;
    }

    let mut exec: CUgraphExec = std::ptr::null_mut();
    let rc_inst = unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
    unsafe { cuGraphDestroy(graph); }
    bf16_cast_cache::clear_transient();
    if rc_inst != CUresult::CUDA_SUCCESS || exec.is_null() {
        crate::nsl_log!(WARN, "cuda-graph", "[step-graph] cuGraphInstantiateWithFlags failed ({rc_inst:?}); disabling");
        context::current().with_cache(|sg: &mut StepGraphState| sg.disabled = true);
        return loss_ptr;
    }

    let (buckets, lr, bc1, bc2, pinned_ctrl, slot_ev) =
        context::current().with_cache(|sg: &mut StepGraphState| {
            sg.exec = exec as usize;
            STEP_GRAPH_HAS_EXEC.store(true, Ordering::Release);
            (
                sg.buckets.clone(),
                sg.cap_lr,
                sg.cap_bc1,
                sg.cap_bc2,
                sg.pinned_ctrl[0],
                sg.slot_events[0],
            )
        });

    let ctrl_base = pinned_ctrl as *mut f32;
    for &(bidx, dev_ctrl, wd, has_wd) in &buckets {
        let vals = [
            (-lr) as f32,
            if has_wd { ((-lr) * wd as f64) as f32 } else { 0.0f32 },
            bc1 as f32,
            bc2 as f32,
        ];
        unsafe {
            let slot_ptr = ctrl_base.add(bidx * 4);
            std::ptr::copy_nonoverlapping(vals.as_ptr(), slot_ptr, 4);
            cuMemcpyHtoDAsync_v2(
                dev_ctrl as CUdeviceptr,
                slot_ptr as *const c_void,
                16,
                stream,
            );
        }
    }
    super::super::os4_route::refresh_graph_hparams(lr);
    let rc_launch = unsafe { cuGraphLaunch(exec, stream) };
    assert_eq!(rc_launch, CUresult::CUDA_SUCCESS, "step_graph initial launch failed: {rc_launch:?}");
    if slot_ev != 0 {
        unsafe { cuEventRecord(slot_ev as CUevent, stream); }
    }
    crate::nsl_log!(INFO, "cuda-graph", "[step-graph] captured full training step ({} optim bucket(s))", buckets.len());
    loss_ptr
}
} // mod cuda_imp

static STEP_GRAPH_CAPTURING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static STEP_GRAPH_HAS_EXEC: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// True while the current thread is inside full-step CUDA stream capture.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn is_capturing() -> bool {
    STEP_GRAPH_CAPTURING.load(std::sync::atomic::Ordering::Acquire)
}

/// True once `StepGraph` holds an instantiated `CUgraphExec` referencing
/// live allocator segments (suppresses `nsl_gpu_drain_cache()`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn has_captured() -> bool {
    STEP_GRAPH_HAS_EXEC.load(std::sync::atomic::Ordering::Acquire)
}

#[cfg(feature = "cuda")]
pub use cuda_imp::{
    nsl_step_graph_begin, nsl_step_graph_end, nsl_step_graph_replay_loss,
};
#[cfg(feature = "cuda")]
pub(crate) use cuda_imp::{
    captured_lce_targets_dev, is_captured_targets_ptr, record_bucket, stage_capture_htod,
};

#[cfg(not(feature = "cuda"))]
#[unsafe(no_mangle)]
pub extern "C" fn nsl_step_graph_begin(_batch_ptr: i64, _lr: f64, _bc1: f64, _bc2: f64) -> i64 {
    0
}

#[cfg(not(feature = "cuda"))]
#[unsafe(no_mangle)]
pub extern "C" fn nsl_step_graph_replay_loss() -> i64 {
    0
}

#[cfg(not(feature = "cuda"))]
#[unsafe(no_mangle)]
pub extern "C" fn nsl_step_graph_end(loss_ptr: i64) -> i64 {
    loss_ptr
}
