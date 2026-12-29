//! M35: FP8 scale management, cast operations, and matmul FFI.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::memory::checked_alloc;
use crate::tensor::NslTensor;

// ---------------------------------------------------------------------------
// FP8 constants
// ---------------------------------------------------------------------------

/// Maximum representable value for E4M3 format.
pub const FP8E4M3_MAX: f32 = 448.0;
/// Maximum representable value for E5M2 format.
pub const FP8E5M2_MAX: f32 = 57344.0;

/// FP8 format identifier for FFI.
pub const FP8_FORMAT_E4M3: i64 = 0;
pub const FP8_FORMAT_E5M2: i64 = 1;

// ---------------------------------------------------------------------------
// Thread-local scale table
// ---------------------------------------------------------------------------

/// Global per-tensor scale factors, keyed by tensor pointer (as i64).
/// Uses a Mutex-protected HashMap instead of thread_local to ensure scales
/// set on one thread (e.g., a worker) are visible on another (e.g., main thread
/// running backward pass).
///
/// Roadmap A4 step 3b listed this among the caches to move onto the per-device
/// `CudaContext` and it STAYS a process static, for three reasons that the
/// other four caches do not share:
///
/// * It is not device state. The other four hold device pointers; this holds
///   an `f32` per tensor, keyed by a host pointer to the `NslTensor` box. That
///   key is unique across the process, so two devices can never collide — and
///   a tensor whose scale is set from one thread and read from another would
///   get the 1.0 default instead if the map were split per device.
/// * This module is not `cuda`-gated. `set`/`get`/`remove` are reachable in a
///   CPU-only build, where `CudaContext` does not exist at all.
/// * `remove_fp8_scale` runs on EVERY tensor free (`tensor/mod.rs`), including
///   host tensors. Routing it through `context::current()` would force CUDA
///   initialisation from the free path — aborting a pure-CPU run of a
///   cuda-featured binary on a GPU-less machine — and guarding it with
///   `context::initialized()` instead would silently drop removals issued
///   before the first device op.
///
/// Same call as `RESOLVED_MATH_MODE` in step 3a: the roadmap's inventory names
/// what to examine, not what must move.
static FP8_SCALES: std::sync::LazyLock<std::sync::Mutex<HashMap<i64, f32>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

/// The number of entries in `FP8_SCALES`, so that a program with none, which
/// is every program without FP8, does not take its lock on each tensor free.
/// Written only while the lock is held. `Relaxed` is enough: a thread can only
/// ask about a tensor whose pointer it received after the scale was set, and
/// that hand-over orders the count's store before the load. While the entry
/// stays, every later count is at least 1.
static FP8_SCALE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Register scale for an FP8 tensor.
pub fn set_fp8_scale(tensor_ptr: i64, scale: f32) {
    let mut scales = FP8_SCALES.lock().unwrap();
    scales.insert(tensor_ptr, scale);
    FP8_SCALE_COUNT.store(scales.len(), Ordering::Relaxed);
}

/// Retrieve scale (returns 1.0 if unregistered — safe default).
pub fn get_fp8_scale(tensor_ptr: i64) -> f32 {
    if FP8_SCALE_COUNT.load(Ordering::Relaxed) == 0 {
        return 1.0;
    }
    *FP8_SCALES.lock().unwrap().get(&tensor_ptr).unwrap_or(&1.0)
}

/// Remove scale entry (on tensor free).
pub fn remove_fp8_scale(tensor_ptr: i64) {
    if FP8_SCALE_COUNT.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut scales = FP8_SCALES.lock().unwrap();
    scales.remove(&tensor_ptr);
    FP8_SCALE_COUNT.store(scales.len(), Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// FP8 quantize / dequantize helpers
// ---------------------------------------------------------------------------

/// Compute optimal scale factor: max(abs(tensor)) / fp8_max.
pub fn compute_scale(data: &[f64], fp8_format: i64) -> f64 {
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let fp8_max = match fp8_format {
        FP8_FORMAT_E4M3 => FP8E4M3_MAX as f64,
        FP8_FORMAT_E5M2 => FP8E5M2_MAX as f64,
        _ => FP8E4M3_MAX as f64,
    };
    if max_abs == 0.0 {
        1.0
    } else {
        max_abs / fp8_max
    }
}

/// Round `x` (a value already divided by its scale) to the nearest value the
/// OCP FP8 format can represent: E4M3 (3 mantissa bits, exponent bias 7, max
/// 448, subnormal step 2^-9) or E5M2 (2 mantissa bits, bias 15, max 57344,
/// subnormal step 2^-16). Ties round to even. Magnitudes past the format's
/// maximum saturate to it, like PTX `cvt.rn.satfinite`. NaN propagates and the
/// sign of zero is kept.
///
/// FP8 is floating point: the spacing between neighbours is `2^(e - m)` in
/// the binade `[2^e, 2^(e+1))`, so the relative error is at most 2^-4 (E4M3)
/// or 2^-3 (E5M2) for normal values. This replaced a uniform grid of 0.125
/// (E4M3) or 0.5 (E5M2) over the whole range, which was far finer than FP8
/// near the maximum and flushed everything below a quarter-step to zero.
pub fn round_to_fp8(x: f64, fp8_format: i64) -> f64 {
    let (fp8_max, mantissa_bits, min_normal_exp) = match fp8_format {
        FP8_FORMAT_E5M2 => (FP8E5M2_MAX as f64, 2, -14),
        _ => (FP8E4M3_MAX as f64, 3, -6),
    };
    if x.is_nan() {
        return x;
    }
    let a = x.abs().min(fp8_max);
    if a == 0.0 {
        return x * 0.0;
    }
    // floor(log2(a)) read from the f64 exponent field; below the format's
    // smallest normal the spacing stays at the subnormal step.
    let e = (((a.to_bits() >> 52) & 0x7ff) as i32 - 1023).max(min_normal_exp);
    let step = 2f64.powi(e - mantissa_bits);
    // `a / step` is exact (power-of-two divide), and `fp8_max` sits on the
    // grid, so rounding a clamped value never lands above it.
    ((a / step).round_ties_even() * step).copysign(x)
}

/// Quantize a single f64 value to FP8: `value / scale` rounded onto the FP8
/// grid by [`round_to_fp8`], kept as an f64 in scaled units.
pub fn quantize_fp8(value: f64, scale: f64, fp8_format: i64) -> f64 {
    if scale == 0.0 {
        return 0.0;
    }
    round_to_fp8(value / scale, fp8_format)
}

/// Dequantize a simulated FP8 value back to f64.
pub fn dequantize_fp8(fp8_value: f64, scale: f64) -> f64 {
    fp8_value * scale
}

// ---------------------------------------------------------------------------
// Host staging guard
// ---------------------------------------------------------------------------

/// Stage a tensor for a host-side flat read (`from_raw_parts` over `len`
/// elements). Returns `(readable_ptr, owned)`; when `owned` is true the
/// caller must free the returned tensor.
///
/// Every FFI in this file walks `t.data` as CPU memory in row-major order.
/// Two tensor states break that:
///  * `device != 0` — `t.data` is a CUDA device pointer, so the read is a
///    segfault (the tape-AD backward for `@fp8_compute` hands GPU-resident
///    gradients straight into `calibrate_gradient_scale` and
///    `nsl_fp8_cast`; same hazard class as the moe/ffi.rs device guard).
///  * non-contiguous views — `nsl_tensor_transpose` swaps strides over
///    shared storage, so a flat walk visits elements in STORAGE order while
///    the output gets fresh row-major strides stamped onto the view's
///    shape. That turns a transpose into a reshape: the E5M2 backward
///    quantized `B^T` in the wrong element order, so the tape-AD fp8 path
///    computed gradients from misplaced operands — wrong values, not
///    reduced precision.
///
/// Both are fixed by materializing: a D2H transfer for device tensors
/// (`nsl_tensor_to_device` materializes views itself before copying), an
/// explicit `nsl_tensor_contiguous` copy for CPU views.
///
/// dtypes outside {0=f64, 1=f32} would be read at the wrong element stride
/// (a heap OOB read for the 2-byte dtypes), and every caller feeds the
/// result into training arithmetic, so that case refuses loudly instead of
/// guessing.
fn stage_for_host_read(tensor_ptr: i64, ctx: &str) -> (i64, bool) {
    let t = NslTensor::from_ptr_ref(tensor_ptr);
    if t.dtype != 0 && t.dtype != 1 {
        crate::nsl_log!(ERROR, "nsl", "nsl: {ctx}: unsupported dtype {} — the fp8 host path reads only f32 (1) and f64 (0)",
            t.dtype
        );
        std::process::abort();
    }
    // A zero-length read never dereferences, so nothing below applies.
    if t.len == 0 {
        return (tensor_ptr, false);
    }
    // `is_contiguous()` is the runtime-wide predicate and it now covers rank 1
    // correctly, so the open-coded stride check this line used to carry is
    // gone. It was here because the predicate short-circuited `ndim <= 1` to
    // true, letting a 1-D expand view ([N] with stride 0 over a one-element
    // buffer) reach the flat read -- one valid element and N-1 bytes of
    // adjacent heap. Patching it here only ever protected THIS call site;
    // `nsl_tensor_to_device` shared the same blind predicate. The predicate
    // itself was fixed on 2026-09-02, which closes all of them at once.
    // This must still run BEFORE any D2H transfer.
    let flat_read_unsafe = !t.is_contiguous();
    if flat_read_unsafe {
        let contig = crate::tensor::nsl_tensor_contiguous(tensor_ptr);
        let c = NslTensor::from_ptr_ref(contig);
        if c.device != 0 {
            let cpu = crate::tensor::nsl_tensor_to_device(contig, 0);
            crate::tensor::nsl_tensor_free(contig);
            return (cpu, true);
        }
        return (contig, true);
    }
    if t.device != 0 {
        return (crate::tensor::nsl_tensor_to_device(tensor_ptr, 0), true);
    }
    (tensor_ptr, false)
}

// ---------------------------------------------------------------------------
// FFI: FP8 cast
// ---------------------------------------------------------------------------

/// Cast a tensor to FP8 with given scale. If scale=0.0, auto-compute.
/// Returns a new tensor pointer with FP8-quantized-then-dequantized values,
/// on the same device as the input.
#[cfg(feature = "cuda")]
mod gpu_fp8 {
    use std::collections::HashMap;
    use std::ffi::{CString, c_void};

    use cudarc::driver::sys as cu;
    use nsl_kir::kernels::fp8_quant::{
        self, FP8_THREADS, Fp8Format, absmax_kernel_name, fake_round_kernel_name,
        quant_cols_t_kernel_name, quant_rows_kernel_name,
    };
    use nsl_kir::kernels::storage::Storage;

    use crate::cuda::lt_matmul_quant::{Fp8OperandTy, Fp8ScaleMode, matmul_fp8};
    use crate::tensor::{DTYPE_F32, NslTensor};

    struct LoadedKernel {
        _module: cu::CUmodule,
        func: cu::CUfunction,
    }
    // SAFETY: CUDA module & function handles are thread-safe within their device context.
    unsafe impl Send for LoadedKernel {}

    #[derive(Default)]
    struct Fp8KirCache(HashMap<&'static str, LoadedKernel>);

    fn get_or_load(name: &'static str, ptx_src: impl FnOnce() -> String) -> Option<cu::CUfunction> {
        crate::cuda::context::current().with_cache(|cache: &mut Fp8KirCache| {
            if let Some(k) = cache.0.get(name) {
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
            cache.0.insert(name, LoadedKernel { _module: module, func });
            Some(func)
        })
    }

    fn launch_1d(func: cu::CUfunction, grid_x: u32, block_x: u32, args: &mut [*mut c_void]) -> bool {
        let stream = crate::cuda::inner::current_stream() as cu::CUstream;
        let st = unsafe {
            cu::cuLaunchKernel(
                func,
                grid_x.max(1),
                1,
                1,
                block_x,
                1,
                1,
                0,
                stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        st == cu::cudaError_enum::CUDA_SUCCESS
    }

    fn device_absmax_f32(d_src: *const c_void, n: u32) -> Option<f32> {
        let func = get_or_load(absmax_kernel_name(Storage::F32), || {
            fp8_quant::emit_absmax_ptx(Storage::F32)
        })?;
        let d_out = crate::cuda::inner::alloc_managed(4);
        let zero: u32 = 0;
        crate::cuda::inner::memcpy_htod(d_out, &zero as *const u32 as *const c_void, 4);
        let mut src_arg = d_src as u64;
        let mut n_arg = n;
        let mut out_arg = d_out as u64;
        let mut args = [
            &mut src_arg as *mut u64 as *mut c_void,
            &mut n_arg as *mut u32 as *mut c_void,
            &mut out_arg as *mut u64 as *mut c_void,
        ];
        let grid = n.div_ceil(FP8_THREADS).min(1024);
        let ok = launch_1d(func, grid, FP8_THREADS, &mut args);
        let mut bits: u32 = 0;
        if ok {
            crate::cuda::inner::memcpy_dtoh(&mut bits as *mut u32 as *mut c_void, d_out, 4);
        }
        crate::cuda::inner::free_managed(d_out);
        if ok { Some(f32::from_bits(bits)) } else { None }
    }

    /// On-device zero-D2H FP8 fake quantization for contiguous GPU f32 tensors on sm_89+.
    pub(super) fn try_gpu_fp8_cast(
        tensor_ptr: i64,
        target_dtype: i64,
        scale: f64,
    ) -> Option<i64> {
        let t = NslTensor::from_ptr_ref(tensor_ptr);
        if t.device == 0 || t.dtype != DTYPE_F32 || !t.is_contiguous() {
            return None;
        }
        if crate::cuda::context::current().sm_version() < 89 {
            return None;
        }
        let fmt = if target_dtype == super::FP8_FORMAT_E5M2 {
            Fp8Format::E5m2
        } else {
            Fp8Format::E4m3
        };
        let n = u32::try_from(t.len).ok()?;
        let actual_scale: f32 = if scale == 0.0 {
            let amax = device_absmax_f32(t.data, n)?;
            if amax == 0.0 { 1.0 } else { amax / fmt.max_finite() }
        } else {
            scale as f32
        };
        let inv_scale: f32 = if actual_scale > 0.0 { 1.0 / actual_scale } else { 1.0 };

        let func = get_or_load(fake_round_kernel_name(fmt), || fp8_quant::emit_fake_round_ptx(fmt))?;
        let nbytes = (t.len as usize).max(1) * std::mem::size_of::<f32>();
        let d_out = crate::cuda::inner::alloc_managed(nbytes);
        let mut src_arg = t.data as u64;
        let mut out_arg = d_out as u64;
        let mut inv_arg = inv_scale;
        let mut sc_arg = actual_scale;
        let mut n_arg = n;
        let mut args = [
            &mut src_arg as *mut u64 as *mut c_void,
            &mut out_arg as *mut u64 as *mut c_void,
            &mut inv_arg as *mut f32 as *mut c_void,
            &mut sc_arg as *mut f32 as *mut c_void,
            &mut n_arg as *mut u32 as *mut c_void,
        ];
        let grid = n.div_ceil(4).div_ceil(FP8_THREADS);
        if !launch_1d(func, grid, FP8_THREADS, &mut args) {
            crate::cuda::inner::free_managed(d_out);
            return None;
        }

        let shape = NslTensor::copy_shape(t.shape, t.ndim);
        let strides = NslTensor::compute_strides(shape, t.ndim);
        let out_ptr = NslTensor::publish(Box::new(NslTensor::new(
            d_out, shape, strides, t.ndim, t.len, t.device, DTYPE_F32, 1, 0,
        )));
        super::set_fp8_scale(out_ptr, actual_scale);
        Some(out_ptr)
    }

    /// On-device FP8 E4M3×E4M3 GEMM via KIR quantizers + cuBLASLt `matmul_fp8` on sm_89+.
    /// Row-major `C[M, N] = A[M, K] @ B[K, N]` == col-major `C^T[N, M] = (B^T)^T @ A^T`.
    pub(super) fn try_gpu_fp8_matmul(a_ptr: i64, b_ptr: i64) -> Option<i64> {
        let a = NslTensor::from_ptr_ref(a_ptr);
        let b = NslTensor::from_ptr_ref(b_ptr);
        if a.device == 0
            || a.device != b.device
            || a.dtype != DTYPE_F32
            || b.dtype != DTYPE_F32
            || a.ndim != 2
            || b.ndim != 2
            || !a.is_contiguous()
            || !b.is_contiguous()
        {
            return None;
        }
        if crate::cuda::context::current().sm_version() < 89 {
            return None;
        }
        let m = unsafe { *a.shape.add(0) } as usize;
        let k = unsafe { *a.shape.add(1) } as usize;
        let k_b = unsafe { *b.shape.add(0) } as usize;
        let n = unsafe { *b.shape.add(1) } as usize;
        if k != k_b
            || m == 0
            || n == 0
            || k == 0
            || !k.is_multiple_of(16)
            || !m.is_multiple_of(16)
            || !n.is_multiple_of(16)
        {
            return None;
        }

        let mut sa = super::get_fp8_scale(a_ptr);
        if sa <= 0.0 || (sa - 1.0).abs() < 1e-12 {
            let amax_a = device_absmax_f32(a.data, (m * k) as u32)?;
            sa = if amax_a > 0.0 { amax_a / super::FP8E4M3_MAX } else { 1.0 };
        }
        let mut sb = super::get_fp8_scale(b_ptr);
        if sb <= 0.0 || (sb - 1.0).abs() < 1e-12 {
            let amax_b = device_absmax_f32(b.data, (k * n) as u32)?;
            sb = if amax_b > 0.0 { amax_b / super::FP8E4M3_MAX } else { 1.0 };
        }

        let q_rows_fn = get_or_load(quant_rows_kernel_name(Fp8Format::E4m3, Storage::F32), || {
            fp8_quant::emit_quant_rows_ptx(Fp8Format::E4m3, Storage::F32)
        })?;
        let q_cols_fn = get_or_load(quant_cols_t_kernel_name(Fp8Format::E4m3, Storage::F32), || {
            fp8_quant::emit_quant_cols_t_ptx(Fp8Format::E4m3, Storage::F32)
        })?;

        let d_qa = crate::cuda::inner::alloc_managed(m * k);
        let d_qb_t = crate::cuda::inner::alloc_managed(n * k);
        let d_sa = crate::cuda::inner::alloc_managed(4);
        let d_sb = crate::cuda::inner::alloc_managed(4);
        crate::cuda::inner::memcpy_htod(d_sa, &sa as *const f32 as *const c_void, 4);
        crate::cuda::inner::memcpy_htod(d_sb, &sb as *const f32 as *const c_void, 4);

        let mut a_arg = a.data as u64;
        let mut qa_arg = d_qa as u64;
        let mut sa_arg = d_sa as u64;
        let mut m_u = m as u32;
        let mut k_u = k as u32;
        let mut rw0: u32 = 0;
        let mut a_args = [
            &mut a_arg as *mut u64 as *mut c_void,
            &mut qa_arg as *mut u64 as *mut c_void,
            &mut sa_arg as *mut u64 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut k_u as *mut u32 as *mut c_void,
            &mut rw0 as *mut u32 as *mut c_void,
        ];
        let qa_ok = launch_1d(q_rows_fn, ((m * k) as u32 / 4).div_ceil(FP8_THREADS), FP8_THREADS, &mut a_args);

        let mut b_arg = b.data as u64;
        let mut qb_arg = d_qb_t as u64;
        let mut sb_arg = d_sb as u64;
        let mut kb_u = k as u32;
        let mut n_u = n as u32;
        let mut rw1: u32 = 0;
        let mut b_args = [
            &mut b_arg as *mut u64 as *mut c_void,
            &mut qb_arg as *mut u64 as *mut c_void,
            &mut sb_arg as *mut u64 as *mut c_void,
            &mut kb_u as *mut u32 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut rw1 as *mut u32 as *mut c_void,
        ];
        let qb_ok = qa_ok
            && launch_1d(q_cols_fn, ((n * k) as u32 / 4).div_ceil(FP8_THREADS), FP8_THREADS, &mut b_args);

        let d_out = crate::cuda::inner::alloc_managed(m * n * std::mem::size_of::<f32>());
        // Row-major C[M, N] = A[M, K] @ B[K, N] -> col-major [N, M] = (B_t[N, K])^T @ A[M, K]
        let lt_ok = qb_ok
            && unsafe {
                matmul_fp8(
                    n as i32,
                    m as i32,
                    k as i32,
                    Fp8OperandTy::E4m3,
                    Fp8OperandTy::E4m3,
                    Fp8ScaleMode::PerTensor,
                    1.0,
                    d_qb_t as *const c_void,
                    d_sb as *const c_void,
                    d_qa as *const c_void,
                    d_sa as *const c_void,
                    0.0,
                    d_out as *const c_void,
                    d_out,
                    n as i32,
                    false,
                )
            };

        crate::cuda::inner::free_managed(d_qa);
        crate::cuda::inner::free_managed(d_qb_t);
        crate::cuda::inner::free_managed(d_sa);
        crate::cuda::inner::free_managed(d_sb);

        if !lt_ok {
            crate::cuda::inner::free_managed(d_out);
            return None;
        }
        let shape_arr = [m as i64, n as i64];
        let shape = NslTensor::copy_shape(shape_arr.as_ptr(), 2);
        let strides = NslTensor::compute_strides(shape, 2);
        Some(NslTensor::publish(Box::new(NslTensor::new(
            d_out,
            shape,
            strides,
            2,
            (m * n) as i64,
            a.device,
            DTYPE_F32,
            1,
            0,
        ))))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_fp8_cast(tensor_ptr: i64, target_dtype: i64, scale: f64) -> i64 {
    #[cfg(feature = "cuda")]
    if let Some(gpu_out) = gpu_fp8::try_gpu_fp8_cast(tensor_ptr, target_dtype, scale) {
        return gpu_out;
    }

    let orig_device = NslTensor::from_ptr_ref(tensor_ptr).device;
    let (src_ptr, staged) = stage_for_host_read(tensor_ptr, "nsl_fp8_cast");
    let t = NslTensor::from_ptr_ref(src_ptr);
    let len = t.len as usize;

    // Read source data as f32 (default runtime dtype)
    let src: Vec<f64> = if t.dtype == 1 {
        let data = unsafe { std::slice::from_raw_parts(t.data as *const f32, len) };
        data.iter().map(|&v| v as f64).collect()
    } else {
        let data = unsafe { std::slice::from_raw_parts(t.data as *const f64, len) };
        data.to_vec()
    };

    let actual_scale = if scale == 0.0 {
        compute_scale(&src, target_dtype)
    } else {
        scale
    };

    // Quantize to FP8 and dequantize back — simulates FP8 precision loss
    // Output as f32 to match runtime convention
    let result_data = checked_alloc(len * std::mem::size_of::<f32>()) as *mut f32;
    for (i, &v) in src.iter().enumerate() {
        let fp8 = quantize_fp8(v, actual_scale, target_dtype);
        let deq = dequantize_fp8(fp8, actual_scale);
        unsafe { *result_data.add(i) = deq as f32 };
    }

    let shape = NslTensor::copy_shape(t.shape, t.ndim);
    let strides = NslTensor::compute_strides(shape, t.ndim);

    let out = Box::new(NslTensor::new(
        result_data as *mut c_void,
        shape,
        strides,
        t.ndim,
        t.len,
        0,
        1,
        1,
        0,
    ));
    let host_ptr = Box::into_raw(out) as i64;
    if staged {
        crate::tensor::nsl_tensor_free(src_ptr);
    }

    let out_ptr = move_to_original_device(host_ptr, orig_device);

    // Register scale for this tensor
    set_fp8_scale(out_ptr, actual_scale as f32);

    out_ptr
}

// ---------------------------------------------------------------------------
// FFI: FP8 matmul (GPU cuBLASLt sm_89+ with clean fallback)
// ---------------------------------------------------------------------------

/// FP8 matmul for training: dispatches to GPU FP8 E4M3 via `lt_matmul_quant::matmul_fp8`
/// on sm_89+ (or falls back to `nsl_tensor_matmul`), and records `TapeOp::Fp8MatMul`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_fp8_matmul_training(
    a_ptr: i64,
    b_ptr: i64,
    flags: u8,
) -> i64 {
    use crate::autodiff;
    use crate::tensor::fbip_flags::{relinquish_a, relinquish_b};
    use crate::tensor::NslTensor;
    use std::sync::atomic::Ordering;

    let relinq_a = relinquish_a(flags);
    let relinq_b = relinquish_b(flags);

    let is_recording = autodiff::is_recording();

    if is_recording {
        autodiff::TAPE.with(|t| t.borrow_mut().pause_depth += 1);
    }

    #[cfg(feature = "cuda")]
    let result = gpu_fp8::try_gpu_fp8_matmul(a_ptr, b_ptr)
        .unwrap_or_else(|| crate::tensor::nsl_tensor_matmul(a_ptr, b_ptr, 0));
    #[cfg(not(feature = "cuda"))]
    let result = crate::tensor::nsl_tensor_matmul(a_ptr, b_ptr, 0);

    if is_recording {
        autodiff::TAPE.with(|t| t.borrow_mut().pause_depth -= 1);

        let a_t = NslTensor::from_ptr(a_ptr);
        let b_t = NslTensor::from_ptr(b_ptr);

        let scale_a = get_fp8_scale(a_ptr);
        let scale_b = get_fp8_scale(b_ptr);

        let k_dim = if a_t.ndim >= 2 {
            unsafe { *a_t.shape.add(a_t.ndim as usize - 1) }
        } else {
            a_t.len
        };

        a_t.refcount.fetch_add(1, Ordering::SeqCst);
        b_t.refcount.fetch_add(1, Ordering::SeqCst);

        let device = a_t.device;

        autodiff::maybe_record(autodiff::TapeOp::Fp8MatMul {
            a: a_ptr,
            b: b_ptr,
            out: result,
            saved_a: a_ptr,
            saved_b: b_ptr,
            scale_a,
            scale_b,
            k_dim,
            device,
        });
    }

    if relinq_a { crate::tensor::nsl_tensor_free(a_ptr); }
    if relinq_b { crate::tensor::nsl_tensor_free(b_ptr); }
    result
}

// ---------------------------------------------------------------------------
// FP8 E5M2 backward: quantization and gradient scale
// ---------------------------------------------------------------------------

/// Quantize a tensor to E5M2 format for backward pass.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_fp8_quantize_e5m2(tensor_ptr: i64, scale: f64) -> i64 {
    nsl_fp8_cast(tensor_ptr, FP8_FORMAT_E5M2, scale)
}

// ===========================================================================
// MXFP8: Per-block scaling with E8M0 scale factors (Blackwell)
// ===========================================================================

/// H2D-move a freshly built host result back to the input's device (no-op
/// for CPU inputs). Keeps the quantizer FFIs from stamping a device label
/// onto a host allocation.
fn move_to_original_device(host_ptr: i64, orig_device: u8) -> i64 {
    if orig_device == 0 {
        return host_ptr;
    }
    let moved = crate::tensor::nsl_tensor_to_device(host_ptr, orig_device as i64);
    crate::tensor::nsl_tensor_free(host_ptr);
    moved
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scale_table_set_get() {
        set_fp8_scale(42, 0.5);
        assert_eq!(get_fp8_scale(42), 0.5);
        assert_eq!(get_fp8_scale(999), 1.0); // default
        remove_fp8_scale(42);
        assert_eq!(get_fp8_scale(42), 1.0); // removed
    }

    /// The count that lets a free skip the lock must not drop an entry that is
    /// still there, whatever else is removed around it.
    #[test]
    fn test_scale_survives_other_removals() {
        set_fp8_scale(4242, 0.25);
        set_fp8_scale(4242, 0.125); // replaced, not counted twice
        remove_fp8_scale(4243); // never registered
        assert_eq!(get_fp8_scale(4242), 0.125);
        remove_fp8_scale(4242);
        assert_eq!(get_fp8_scale(4242), 1.0);
    }

    #[test]
    fn test_compute_scale_e4m3() {
        let data = vec![100.0, -200.0, 50.0];
        let scale = compute_scale(&data, FP8_FORMAT_E4M3);
        assert!((scale - 200.0 / 448.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_scale_e5m2() {
        let data = vec![100.0, -200.0, 50.0];
        let scale = compute_scale(&data, FP8_FORMAT_E5M2);
        assert!((scale - 200.0 / 57344.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_scale_zero() {
        let data = vec![0.0, 0.0, 0.0];
        let scale = compute_scale(&data, FP8_FORMAT_E4M3);
        assert_eq!(scale, 1.0);
    }

    #[test]
    fn test_quantize_dequantize_roundtrip() {
        // 1.5 / 0.01 = 150 lies in E4M3's [128, 256) binade, where the
        // spacing is 16: 150 rounds to 144, a 4% error (bound 2^-4).
        let value = 1.5;
        let scale = 0.01;
        let fp8 = quantize_fp8(value, scale, FP8_FORMAT_E4M3);
        assert_eq!(fp8, 144.0);
        let recovered = dequantize_fp8(fp8, scale);
        assert!((recovered - value).abs() <= value / 16.0);
    }

    #[test]
    fn test_clamping() {
        let value = 1000.0;
        let scale = 1.0;
        let fp8 = quantize_fp8(value, scale, FP8_FORMAT_E4M3);
        assert_eq!(fp8, 448.0); // clamped to E4M3 max
    }

    #[test]
    fn test_fp8_cast_ffi_auto_scale() {
        let data = vec![1.0f64, 2.0, -3.0, 4.0];
        let scale = compute_scale(&data, FP8_FORMAT_E4M3);

        // scale = 4/448, so the scaled values are 112, 224, -336, 448. All
        // but -336 are on the E4M3 grid; -336 is the midpoint of 320
        // (mantissa 010) and 352 (011) and ties to the even 320.
        let expected = [112.0, 224.0, -320.0, 448.0];
        for (&v, &want) in data.iter().zip(&expected) {
            let quant = quantize_fp8(v, scale, FP8_FORMAT_E4M3);
            assert_eq!(quant, want, "E4M3 quantization of {v}");
            let recovered = dequantize_fp8(quant, scale);
            assert!(
                (recovered - v).abs() <= v.abs() / 16.0,
                "FP8 E4M3 round trip of {v} gave {recovered}"
            );
        }
    }

    #[test]
    fn test_e5m2_quantize_roundtrip() {
        // E5M2 keeps 2 mantissa bits, so a normal value's round-trip error
        // is at most 2^-3 of its magnitude.
        let values = vec![1.5, -3.0, 0.25, 100.0, -200.0];
        let scale = compute_scale(&values, FP8_FORMAT_E5M2);
        for &v in &values {
            let quant = quantize_fp8(v, scale, FP8_FORMAT_E5M2);
            let recovered = dequantize_fp8(quant, scale);
            let max_err = v.abs() / 8.0;
            assert!(
                (recovered - v).abs() <= max_err + 1e-10,
                "E5M2 round-trip error {} > max {} for value {} (scale={})",
                (recovered - v).abs(), max_err, v, scale
            );
        }
    }

    #[test]
    fn test_e5m2_wider_range() {
        // E5M2 max is 57344, much larger than E4M3's 448
        // Values near 1000 should survive E5M2 but would clamp hard in E4M3
        let value = 1000.0;
        let scale_e5m2 = 1.0; // scale = 1.0 — value is well within E5M2 range
        // In [512, 1024) E5M2's spacing is 128, so 1000 rounds up to 1024:
        // representable (no clamp), but only to 2 mantissa bits.
        let quant = quantize_fp8(value, scale_e5m2, FP8_FORMAT_E5M2);
        assert_eq!(dequantize_fp8(quant, scale_e5m2), 1024.0, "E5M2 of value={}", value);

        // Same value in E4M3 would clamp to 448
        let quant_e4m3 = quantize_fp8(value, 1.0, FP8_FORMAT_E4M3);
        assert_eq!(quant_e4m3, 448.0, "E4M3 should clamp 1000 to 448");
    }

    // ── MXFP8 tests ─────────────────────────────────────────────────────

    // ── NVFP4 tests ─────────────────────────────────────────────────────

    // ── Host-staging guard tests (device/view/dtype hazards) ────────────

    fn make_2d(rows: i64, cols: i64, data: &[f32]) -> i64 {
        assert_eq!(data.len(), (rows * cols) as usize);
        let data_ptr =
            crate::memory::checked_alloc(data.len() * std::mem::size_of::<f32>()) as *mut f32;
        for (i, &v) in data.iter().enumerate() {
            unsafe { *data_ptr.add(i) = v };
        }
        let shape = crate::memory::checked_alloc(2 * std::mem::size_of::<i64>()) as *mut i64;
        unsafe {
            *shape = rows;
            *shape.add(1) = cols;
        }
        let strides = crate::tensor::NslTensor::compute_strides(shape, 2);
        let t = Box::new(crate::tensor::NslTensor::new(
            data_ptr as *mut std::ffi::c_void,
            shape,
            strides,
            2,
            rows * cols,
            0,
            1,
            1,
            0,
        ));
        Box::into_raw(t) as i64
    }

    fn read_f32(ptr: i64, len: usize) -> Vec<f32> {
        let t = crate::tensor::NslTensor::from_ptr(ptr);
        assert_eq!(t.dtype, 1);
        (0..len).map(|i| unsafe { *t.data_f32().add(i) }).collect()
    }

    /// `nsl_fp8_cast` on a zero-copy transposed view must quantize the
    /// elements in LOGICAL order. Before the staging guard it read the
    /// shared storage flat and stamped fresh row-major strides onto the
    /// view's shape — reinterpreting the transpose as a reshape.
    #[test]
    fn fp8_cast_materializes_transposed_views_in_logical_order() {
        // Integers ≤ 6 are exactly representable in E4M3 at scale 1.0, so
        // quantization is the identity and any mismatch is pure ordering.
        let t = make_2d(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let view = crate::tensor::nsl_tensor_transpose(t, 0, 1); // [3,2] view
        let out = nsl_fp8_cast(view, FP8_FORMAT_E4M3, 1.0);
        let got = read_f32(out, 6);
        // Logical [3,2] row-major: column-major walk of the [2,3] input.
        let expect = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        assert_eq!(
            got, expect,
            "cast of a transposed view returned storage order (reshape), not the transpose"
        );
        crate::tensor::nsl_tensor_free(out);
        crate::tensor::nsl_tensor_free(view);
        crate::tensor::nsl_tensor_free(t);
    }

    /// The rank-1 blind spot (review finding): `is_contiguous()` returns
    /// true for EVERY rank-<=1 tensor regardless of strides, so the guard's
    /// first draft passed a 1-D stride-0 expand view straight to the flat
    /// read — 1 valid element and N-1 heap-OOB reads. The guard now checks
    /// the rank-1 stride explicitly.
    #[test]
    fn fp8_cast_materializes_a_rank1_broadcast_view() {
        // A [4] stride-0 view over a 1-element buffer — what
        // `nsl_tensor_expand` legally produces.
        let base = make_2d(1, 1, &[2.0]);
        let base_t = crate::tensor::NslTensor::from_ptr(base);
        let shape = crate::memory::checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
        unsafe { *shape = 4 };
        let strides = crate::memory::checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
        unsafe { *strides = 0 };
        let view = Box::new(crate::tensor::NslTensor::new(
            base_t.data,
            shape,
            strides,
            1,
            4,
            0,
            1,
            0, // borrowed storage — the base owns the data
            0,
        ));
        let view_ptr = Box::into_raw(view) as i64;

        let out = nsl_fp8_cast(view_ptr, FP8_FORMAT_E4M3, 1.0);
        assert_eq!(
            read_f32(out, 4),
            [2.0, 2.0, 2.0, 2.0],
            "a rank-1 stride-0 view must broadcast, not flat-read past its buffer"
        );

        crate::tensor::nsl_tensor_free(out);
        crate::tensor::nsl_tensor_free(view_ptr);
        crate::tensor::nsl_tensor_free(base);
    }

    /// End-to-end tape gate: the Fp8MatMul backward transposes `saved_a` /
    /// `saved_b` as zero-copy views before handing them to
    /// `fp8_matmul_e5m2_backward`. With the stride-blind cast this computed
    /// gradients from MISPLACED operands (grad_A = G @ reshape(B) instead
    /// of G @ B^T) — wrong values on the CPU tape path, not reduced
    /// precision. Rectangular shapes (M=2, K=3, N=4) so a reshape cannot
    /// masquerade as the transpose.
    #[test]
    fn tape_fp8_backward_gradients_use_the_logical_transpose() {
        // All values are multiples of 0.5 with small magnitude, so E5M2
        // quantization at the default scale 1.0 is exact for A and B; the
        // ones-seed gradient survives its amax-based scale to ~1e-7.
        let a = make_2d(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = make_2d(
            3,
            4,
            &[1.0, -2.0, 0.5, 3.0, 2.0, 1.0, -1.0, 0.5, 0.5, 4.0, 2.0, -3.0],
        );

        let params = crate::list::nsl_list_new();
        crate::list::nsl_list_push(params, a);
        crate::list::nsl_list_push(params, b);
        crate::autodiff::nsl_tape_start(params);

        let out = nsl_fp8_matmul_training(a, b, 0);
        let grads = crate::autodiff::nsl_tape_backward(out, params);

        // Seed G = ones[2,4]:
        //   grad_A[i][k] = sum_n B[k][n]  (row sums of B)
        //   grad_B[k][n] = sum_m A[m][k]  (column sums of A)
        let grad_a = read_f32(crate::list::nsl_list_get(grads, 0), 6);
        let grad_b = read_f32(crate::list::nsl_list_get(grads, 1), 12);
        let expect_a = [2.5, 2.5, 3.5, 2.5, 2.5, 3.5];
        let expect_b = [5.0, 5.0, 5.0, 5.0, 7.0, 7.0, 7.0, 7.0, 9.0, 9.0, 9.0, 9.0];
        for (i, (&g, &e)) in grad_a.iter().zip(expect_a.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-3,
                "grad_A[{i}]={g} expected {e} — fp8 backward used storage-order operands"
            );
        }
        for (i, (&g, &e)) in grad_b.iter().zip(expect_b.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-3,
                "grad_B[{i}]={g} expected {e} — fp8 backward used storage-order operands"
            );
        }

        // nsl_list_free frees only the list storage, not the elements.
        crate::tensor::nsl_tensor_free(crate::list::nsl_list_get(grads, 0));
        crate::tensor::nsl_tensor_free(crate::list::nsl_list_get(grads, 1));
        crate::list::nsl_list_free(grads);
        crate::autodiff::nsl_tape_stop();
        crate::list::nsl_list_free(params);
        crate::tensor::nsl_tensor_free(out);
        crate::tensor::nsl_tensor_free(a);
        crate::tensor::nsl_tensor_free(b);
    }

}
