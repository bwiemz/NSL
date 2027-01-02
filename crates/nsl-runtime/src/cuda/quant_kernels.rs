//! GPU launchers for quantization KIR kernels (`quant_gemm`, `fake_quant`, `kv_cache`).
//!
//! All compiled PTX modules live per-device inside [`CudaContext::with_cache`]
//! (zero `thread_local!`). Every kernel is generated on demand from `nsl-kir`
//! (zero hand-written PTX files).

use std::collections::HashMap;
use std::ffi::{CString, c_void};

use cudarc::driver::sys as cu;
use nsl_kir::kernels::fake_quant::{self, FAKE_QUANT_THREADS, FakeQuantKernelMode};
#[cfg(feature = "experimental-cfie")]
use nsl_kir::kernels::kv_cache::{self, KV_ATTN_THREADS, KV_WRITE_THREADS, KvKernelDtype};
use nsl_kir::kernels::quant_gemm::{
    self, PackDtype, QUANT_GEMV_THREADS, gemm_w4a16_name, gemv_fp8_name, gemv_w4a16_name,
    gemv_w8a16_name,
};
use nsl_kir::kernels::storage::Storage;

use crate::quantize::{
    DTYPE_AWQ4, DTYPE_FP8_E4M3, DTYPE_INT4, DTYPE_INT8, FakeQuantMode, QuantizedTensor,
};
use crate::tensor::{DTYPE_BF16, DTYPE_F32, NslTensor};

struct LoadedKernel {
    _module: cu::CUmodule,
    func: cu::CUfunction,
}
// SAFETY: CUDA module & function handles are thread-safe within their device context.
unsafe impl Send for LoadedKernel {}

#[derive(Default)]
struct QuantKirCache {
    funcs: HashMap<&'static str, LoadedKernel>,
    names: HashMap<usize, &'static str>,
}

pub(crate) fn get_or_load(
    name: &'static str,
    ptx_src: impl FnOnce() -> String,
) -> Option<cu::CUfunction> {
    super::context::current().with_cache(|cache: &mut QuantKirCache| {
        if let Some(k) = cache.funcs.get(name) {
            return Some(k.func);
        }
        let ptx = ptx_src();
        let c_ptx = CString::new(ptx).ok()?;
        let c_name = CString::new(name).ok()?;
        let mut module: cu::CUmodule = std::ptr::null_mut();
        let mut func: cu::CUfunction = std::ptr::null_mut();
        unsafe {
            if cu::cuModuleLoadData(&mut module, c_ptx.as_ptr() as *const c_void)
                != cu::cudaError_enum::CUDA_SUCCESS
            {
                return None;
            }
            if cu::cuModuleGetFunction(&mut func, module, c_name.as_ptr())
                != cu::cudaError_enum::CUDA_SUCCESS
            {
                let _ = cu::cuModuleUnload(module);
                return None;
            }
        }
        cache.names.insert(func as usize, name);
        cache.funcs.insert(name, LoadedKernel { _module: module, func });
        Some(func)
    })
}

pub(crate) fn launch_2d(
    func: cu::CUfunction,
    grid_x: u32,
    grid_y: u32,
    block_x: u32,
    args: &mut [*mut c_void],
) -> bool {
    launch_2d_block(func, grid_x, grid_y, block_x, 1, args)
}

pub(crate) fn launch_2d_block(
    func: cu::CUfunction,
    grid_x: u32,
    grid_y: u32,
    block_x: u32,
    block_y: u32,
    args: &mut [*mut c_void],
) -> bool {
    let stream = super::inner::current_stream() as cu::CUstream;
    let gx = grid_x.max(1);
    let gy = grid_y.max(1);
    let profiler_events = if crate::kernel_profiler::kernel_profiler_enabled() {
        crate::kernel_profiler::kernel_profiler_pop_events()
    } else {
        None
    };
    if let Some((start, _, _)) = &profiler_events {
        unsafe {
            cu::cuEventRecord(*start as cu::CUevent, stream);
        }
    }
    let st = unsafe {
        cu::cuLaunchKernel(
            func,
            gx,
            gy,
            1,
            block_x,
            block_y,
            1,
            0,
            stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if let Some((_, stop, _)) = &profiler_events {
        unsafe {
            cu::cuEventRecord(*stop as cu::CUevent, stream);
        }
        let name = super::context::current()
            .with_cache(|c: &mut QuantKirCache| c.names.get(&(func as usize)).copied())
            .unwrap_or("nsl_quant_kir");
        crate::kernel_profiler::kernel_profiler_push_trace(
            name,
            [gx, gy, 1],
            [block_x, block_y, 1],
        );
    }
    st == cu::cudaError_enum::CUDA_SUCCESS
}

/// Dispatch `x @ qw` directly on GPU via fused dequant-in-register KIR kernels
/// (`nsl_quant_gemv_w4a16`, `nsl_quant_gemm_w4a16`, `nsl_quant_gemv_w8a16`,
/// `nsl_quant_gemv_fp8`) when both `x` and `qw` reside on the same GPU.
/// Returns `None` if either operand is on host or outside the GPU kernel contract.
pub(crate) fn try_gpu_qtensor_matmul_mixed(x_ptr: i64, qw_ptr: i64) -> Option<i64> {
    let x = NslTensor::from_ptr_ref(x_ptr);
    let qw = QuantizedTensor::from_ptr_ref(qw_ptr);
    if x.device == 0 || qw.device == 0 || x.device != qw.device || !x.is_contiguous() {
        return None;
    }
    let act = match x.dtype {
        DTYPE_F32 => Storage::F32,
        DTYPE_BF16 => Storage::Bf16,
        _ => return None,
    };
    if qw.ndim != 2 || x.ndim < 2 {
        return None;
    }
    let x_shape = unsafe { std::slice::from_raw_parts(x.shape, x.ndim as usize) };
    let k = x_shape[x.ndim as usize - 1] as usize;
    let k_w = unsafe { *qw.shape.add(0) } as usize;
    let n = unsafe { *qw.shape.add(1) } as usize;
    if k != k_w || k == 0 || n == 0 {
        return None;
    }
    let m = (x.len as usize) / k;
    if m == 0 {
        return None;
    }

    let sm = super::context::current().sm_version();
    let func = match qw.dtype {
        DTYPE_INT4 | DTYPE_AWQ4 => {
            if m == 1 {
                get_or_load(gemv_w4a16_name(act), || quant_gemm::emit_gemv_w4a16_ptx(act))?
            } else {
                get_or_load(gemm_w4a16_name(act), || quant_gemm::emit_gemm_w4a16_ptx(act))?
            }
        }
        DTYPE_INT8 => get_or_load(gemv_w8a16_name(act), || quant_gemm::emit_gemv_w8a16_ptx(act))?,
        DTYPE_FP8_E4M3 => {
            if sm < 89 {
                return None;
            }
            get_or_load(gemv_fp8_name(act), || quant_gemm::emit_gemv_fp8_ptx(act))?
        }
        _ => return None,
    };

    let elem_bytes = if act == Storage::Bf16 { 2 } else { 4 };
    let d_out = super::inner::alloc_managed((m * n).max(1) * elem_bytes);

    let has_ch: u32 = u32::from(!qw.channel_scales.is_null() && qw.channel_scales_len == k);
    let ch_ptr: u64 = if has_ch != 0 {
        qw.channel_scales as u64
    } else {
        qw.scale as u64
    };
    let z_ptr: u64 = if qw.zero_point.is_null() {
        qw.data as u64
    } else {
        qw.zero_point as u64
    };

    let mut x_arg = x.data as u64;
    let mut qw_arg = qw.data as u64;
    let mut sc_arg = qw.scale as u64;
    let mut zp_arg = z_ptr;
    let mut ch_arg = ch_ptr;
    let mut out_arg = d_out as u64;
    let mut m_u = m as u32;
    let mut k_u = k as u32;
    let mut n_u = n as u32;
    let mut gran_u = qw.granularity as u32;
    let mut axis_u = qw.gran_axis.max(0) as u32;
    let mut gs_u = qw.group_size.max(1) as u32;
    let mut has_ch_u = has_ch;

    let mut args = [
        &mut x_arg as *mut u64 as *mut c_void,
        &mut qw_arg as *mut u64 as *mut c_void,
        &mut sc_arg as *mut u64 as *mut c_void,
        &mut zp_arg as *mut u64 as *mut c_void,
        &mut ch_arg as *mut u64 as *mut c_void,
        &mut out_arg as *mut u64 as *mut c_void,
        &mut m_u as *mut u32 as *mut c_void,
        &mut k_u as *mut u32 as *mut c_void,
        &mut n_u as *mut u32 as *mut c_void,
        &mut gran_u as *mut u32 as *mut c_void,
        &mut axis_u as *mut u32 as *mut c_void,
        &mut gs_u as *mut u32 as *mut c_void,
        &mut has_ch_u as *mut u32 as *mut c_void,
    ];

    let grid_x = (n as u32).div_ceil(QUANT_GEMV_THREADS);
    if !launch_2d(func, grid_x, m as u32, QUANT_GEMV_THREADS, &mut args) {
        super::inner::free_managed(d_out);
        return None;
    }

    let mut out_shape_vec: Vec<i64> = x_shape.to_vec();
    *out_shape_vec.last_mut().expect("ndim >= 2") = n as i64;
    let shape = NslTensor::copy_shape(out_shape_vec.as_ptr(), out_shape_vec.len() as i64);
    let strides = NslTensor::compute_strides(shape, out_shape_vec.len() as i64);
    Some(NslTensor::publish(Box::new(NslTensor::new(
        d_out,
        shape,
        strides,
        out_shape_vec.len() as i64,
        (m * n) as i64,
        x.device,
        x.dtype,
        1,
        0,
    ))))
}

fn to_kir_fq_mode(mode: FakeQuantMode) -> FakeQuantKernelMode {
    match mode {
        FakeQuantMode::Int8 => FakeQuantKernelMode::Int8,
        FakeQuantMode::Int4 => FakeQuantKernelMode::Int4,
        FakeQuantMode::Ternary158 => FakeQuantKernelMode::Ternary158,
        FakeQuantMode::Fp8E4m3 => FakeQuantKernelMode::Fp8E4m3,
        FakeQuantMode::Fp4E2m1 => FakeQuantKernelMode::Fp4E2m1,
    }
}

/// On-device QAT fake-quantization forward via KIR `fake_quant`.
pub(crate) fn try_gpu_fake_quant(
    x_ptr: i64,
    mode: FakeQuantMode,
    group_size: i64,
) -> Option<i64> {
    let x = NslTensor::from_ptr_ref(x_ptr);
    if x.device == 0 || x.dtype != DTYPE_F32 || !x.is_contiguous() || x.len <= 0 {
        return None;
    }
    let km = to_kir_fq_mode(mode);
    if matches!(km, FakeQuantKernelMode::Fp8E4m3) && super::context::current().sm_version() < 89 {
        return None;
    }
    let n = u32::try_from(x.len).ok()?;
    let gs = if group_size <= 0 { n } else { u32::try_from(group_size).ok()? };
    let func = get_or_load(km.fwd_kernel_name(), || fake_quant::emit_fwd_ptx(km))?;
    let d_out = super::inner::alloc_managed((x.len as usize) * std::mem::size_of::<f32>());

    let mut x_arg = x.data as u64;
    let mut out_arg = d_out as u64;
    let mut n_u = n;
    let mut gs_u = gs;
    let mut args = [
        &mut x_arg as *mut u64 as *mut c_void,
        &mut out_arg as *mut u64 as *mut c_void,
        &mut n_u as *mut u32 as *mut c_void,
        &mut gs_u as *mut u32 as *mut c_void,
    ];
    let grid_x = n.div_ceil(gs);
    if !launch_2d(func, grid_x, 1, FAKE_QUANT_THREADS, &mut args) {
        super::inner::free_managed(d_out);
        return None;
    }
    let shape = NslTensor::copy_shape(x.shape, x.ndim);
    let strides = NslTensor::compute_strides(shape, x.ndim);
    Some(NslTensor::publish(Box::new(NslTensor::new(
        d_out, shape, strides, x.ndim, x.len, x.device, DTYPE_F32, 1, 0,
    ))))
}

/// On-device QAT STE fake-quantization backward via KIR `fake_quant`.
pub(crate) fn try_gpu_fake_quant_backward(
    dy_ptr: i64,
    x_ptr: i64,
    mode: FakeQuantMode,
    group_size: i64,
    clip_grad: i64,
) -> Option<i64> {
    let dy = NslTensor::from_ptr_ref(dy_ptr);
    let x = NslTensor::from_ptr_ref(x_ptr);
    if dy.device == 0
        || x.device != dy.device
        || dy.dtype != DTYPE_F32
        || x.dtype != DTYPE_F32
        || !dy.is_contiguous()
        || !x.is_contiguous()
        || dy.len <= 0
        || dy.len != x.len
    {
        return None;
    }
    let km = to_kir_fq_mode(mode);
    let n = u32::try_from(dy.len).ok()?;
    let gs = if group_size <= 0 { n } else { u32::try_from(group_size).ok()? };
    let func = get_or_load(km.bwd_kernel_name(), || fake_quant::emit_bwd_ptx(km))?;
    let d_dx = super::inner::alloc_managed((dy.len as usize) * std::mem::size_of::<f32>());

    let mut dy_arg = dy.data as u64;
    let mut x_arg = x.data as u64;
    let mut dx_arg = d_dx as u64;
    let mut n_u = n;
    let mut gs_u = gs;
    let mut clip_u = u32::from(clip_grad != 0);
    let mut args = [
        &mut dy_arg as *mut u64 as *mut c_void,
        &mut x_arg as *mut u64 as *mut c_void,
        &mut dx_arg as *mut u64 as *mut c_void,
        &mut n_u as *mut u32 as *mut c_void,
        &mut gs_u as *mut u32 as *mut c_void,
        &mut clip_u as *mut u32 as *mut c_void,
    ];
    let grid_x = n.div_ceil(gs);
    if !launch_2d(func, grid_x, 1, FAKE_QUANT_THREADS, &mut args) {
        super::inner::free_managed(d_dx);
        return None;
    }
    let shape = NslTensor::copy_shape(dy.shape, dy.ndim);
    let strides = NslTensor::compute_strides(shape, dy.ndim);
    Some(NslTensor::publish(Box::new(NslTensor::new(
        d_dx, shape, strides, dy.ndim, dy.len, dy.device, DTYPE_F32, 1, 0,
    ))))
}

/// On-device post-RoPE KV writer (`nsl_kv_rope_write_{fp16,fp8_e4m3,int8}`).
#[cfg(feature = "experimental-cfie")]
#[allow(clippy::too_many_arguments)]
pub fn launch_kv_rope_write(
    dtype: KvKernelDtype,
    d_k_in: u64,
    d_v_in: u64,
    d_cos_row: u64,
    d_sin_row: u64,
    d_k_pool: u64,
    d_v_pool: u64,
    d_k_scales: u64,
    d_v_scales: u64,
    phys_block: u32,
    slot_in_block: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
) -> bool {
    if matches!(dtype, KvKernelDtype::Fp8E4m3) && super::context::current().sm_version() < 89 {
        return false;
    }
    let Some(func) = get_or_load(dtype.write_kernel_name(), || kv_cache::emit_kv_rope_write_ptx(dtype)) else {
        return false;
    };
    let (mut k_in, mut v_in, mut cos_r, mut sin_r) = (d_k_in, d_v_in, d_cos_row, d_sin_row);
    let (mut k_p, mut v_p, mut k_s, mut v_s) = (d_k_pool, d_v_pool, d_k_scales, d_v_scales);
    let (mut pb, mut sl, mut nkv, mut hd, mut bs) =
        (phys_block, slot_in_block, n_kv_heads, head_dim, block_size);
    let mut args = [
        &mut k_in as *mut u64 as *mut c_void,
        &mut v_in as *mut u64 as *mut c_void,
        &mut cos_r as *mut u64 as *mut c_void,
        &mut sin_r as *mut u64 as *mut c_void,
        &mut k_p as *mut u64 as *mut c_void,
        &mut v_p as *mut u64 as *mut c_void,
        &mut k_s as *mut u64 as *mut c_void,
        &mut v_s as *mut u64 as *mut c_void,
        &mut pb as *mut u32 as *mut c_void,
        &mut sl as *mut u32 as *mut c_void,
        &mut nkv as *mut u32 as *mut c_void,
        &mut hd as *mut u32 as *mut c_void,
        &mut bs as *mut u32 as *mut c_void,
    ];
    launch_2d(func, n_kv_heads, 1, KV_WRITE_THREADS, &mut args)
}

/// On-device GQA paged decode attention (`nsl_paged_decode_attn_{fp16,fp8_e4m3,int8}`).
#[cfg(feature = "experimental-cfie")]
#[allow(clippy::too_many_arguments)]
pub fn launch_paged_decode_attn(
    dtype: KvKernelDtype,
    d_q: u64,
    d_k_pool: u64,
    d_v_pool: u64,
    d_k_scales: u64,
    d_v_scales: u64,
    d_block_table: u64,
    d_out: u64,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
) -> bool {
    if matches!(dtype, KvKernelDtype::Fp8E4m3) && super::context::current().sm_version() < 89 {
        return false;
    }
    let Some(func) = get_or_load(dtype.attn_kernel_name(), || kv_cache::emit_paged_decode_attn_ptx(dtype)) else {
        return false;
    };
    let (mut q, mut kp, mut vp, mut ks, mut vs, mut bt, mut out) =
        (d_q, d_k_pool, d_v_pool, d_k_scales, d_v_scales, d_block_table, d_out);
    let (mut sl, mut nh, mut nkv, mut hd, mut bs) =
        (seq_len, n_heads, n_kv_heads, head_dim, block_size);
    let mut inv_sqrt = 1.0f32 / (head_dim as f32).sqrt();
    let mut args = [
        &mut q as *mut u64 as *mut c_void,
        &mut kp as *mut u64 as *mut c_void,
        &mut vp as *mut u64 as *mut c_void,
        &mut ks as *mut u64 as *mut c_void,
        &mut vs as *mut u64 as *mut c_void,
        &mut bt as *mut u64 as *mut c_void,
        &mut out as *mut u64 as *mut c_void,
        &mut sl as *mut u32 as *mut c_void,
        &mut nh as *mut u32 as *mut c_void,
        &mut nkv as *mut u32 as *mut c_void,
        &mut hd as *mut u32 as *mut c_void,
        &mut bs as *mut u32 as *mut c_void,
        &mut inv_sqrt as *mut f32 as *mut c_void,
    ];
    launch_2d(func, n_heads, 1, KV_ATTN_THREADS, &mut args)
}

/// On-device per-group weight packer (`nsl_quant_pack_{int4,int8,fp8}_gpu`).
pub fn launch_quant_pack_gpu(
    dtype: PackDtype,
    d_src: u64,
    d_out_q: u64,
    d_out_scales: u64,
    d_out_zeros: u64,
    total_elems: u32,
    group_elems: u32,
) -> bool {
    if matches!(dtype, PackDtype::Fp8E4m3) && super::context::current().sm_version() < 89 {
        return false;
    }
    let Some(func) = get_or_load(dtype.pack_kernel_name(), || quant_gemm::emit_pack_gpu_ptx(dtype)) else {
        return false;
    };
    let (mut src, mut oq, mut os, mut oz) = (d_src, d_out_q, d_out_scales, d_out_zeros);
    let (mut tot, mut ge) = (total_elems, group_elems.max(1));
    let mut args = [
        &mut src as *mut u64 as *mut c_void,
        &mut oq as *mut u64 as *mut c_void,
        &mut os as *mut u64 as *mut c_void,
        &mut oz as *mut u64 as *mut c_void,
        &mut tot as *mut u32 as *mut c_void,
        &mut ge as *mut u32 as *mut c_void,
    ];
    launch_2d(func, tot.div_ceil(ge), 1, 128, &mut args)
}

/// Pack a GPU-resident contiguous `f32` tensor into a GPU `QuantizedTensor`
/// directly on device via KIR `nsl_quant_pack_{int4,int8,fp8}_gpu` (zero D2H).
pub(crate) fn try_gpu_quantize_tensor(
    tensor_ptr: i64,
    dtype: i64,
    granularity: i64,
    gran_axis: i64,
    group_size: i64,
) -> Option<i64> {
    use std::sync::atomic::AtomicI64;
    use crate::quantize::{
        GRAN_PER_CHANNEL, GRAN_PER_GROUP, GRAN_PER_TENSOR, QTENSOR_MAGIC,
    };

    let t = NslTensor::from_ptr_ref(tensor_ptr);
    if t.device == 0 || t.dtype != DTYPE_F32 || !t.is_contiguous() || t.len <= 0 {
        return None;
    }
    let pack_dt = match dtype {
        DTYPE_INT4 => PackDtype::Int4,
        DTYPE_INT8 => PackDtype::Int8,
        DTYPE_FP8_E4M3 => PackDtype::Fp8E4m3,
        _ => return None,
    };
    let total = usize::try_from(t.len).ok()?;
    let shape_slice = unsafe { std::slice::from_raw_parts(t.shape, t.ndim as usize) };
    let group_elems: usize = match granularity {
        GRAN_PER_TENSOR => total,
        GRAN_PER_CHANNEL if gran_axis == 0 && t.ndim >= 2 => {
            let d0 = usize::try_from(shape_slice[0]).ok()?;
            if d0 == 0 || total % d0 != 0 { return None; }
            total / d0
        }
        GRAN_PER_GROUP if gran_axis == 0 && t.ndim >= 2 => {
            let d0 = usize::try_from(shape_slice[0]).ok()?;
            let gs = usize::try_from(group_size).ok()?;
            if d0 == 0 || gs == 0 || total % d0 != 0 { return None; }
            (total / d0) * gs
        }
        _ => return None,
    };
    if matches!(pack_dt, PackDtype::Int4) && (!group_elems.is_multiple_of(2) || !total.is_multiple_of(2)) {
        return None;
    }
    let total_u32 = u32::try_from(total).ok()?;
    let ge_u32 = u32::try_from(group_elems).ok()?;
    let num_groups = total.div_ceil(group_elems);
    let data_bytes = if matches!(pack_dt, PackDtype::Int4) { total.div_ceil(2) } else { total };

    let d_q = super::inner::alloc_managed(data_bytes.max(1));
    let d_sc = super::inner::alloc_managed(num_groups.max(1) * std::mem::size_of::<f32>());
    let d_zp = super::inner::alloc_managed(num_groups.max(1));
    if !launch_quant_pack_gpu(
        pack_dt,
        t.data as u64,
        d_q as u64,
        d_sc as u64,
        d_zp as u64,
        total_u32,
        ge_u32,
    ) {
        super::inner::free_managed(d_q);
        super::inner::free_managed(d_sc);
        super::inner::free_managed(d_zp);
        return None;
    }

    let shape = NslTensor::copy_shape(t.shape, t.ndim);
    let qt = Box::new(QuantizedTensor {
        magic: QTENSOR_MAGIC,
        device: t.device,
        symmetric: u8::from(matches!(pack_dt, PackDtype::Fp8E4m3)),
        scale_dtype: DTYPE_F32,
        data: d_q as *mut u8,
        data_bytes,
        scale: d_sc as *mut f32,
        zero_point: d_zp as *mut u8,
        channel_scales: std::ptr::null_mut(),
        channel_scales_len: 0,
        shape,
        ndim: t.ndim,
        dtype,
        granularity,
        gran_axis,
        group_size,
        num_scales: num_groups,
        refcount: AtomicI64::new(1),
    });
    Some(Box::into_raw(qt) as i64)
}
