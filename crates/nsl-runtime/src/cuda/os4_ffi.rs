//! Dynamic FFI bridge (`dlopen`) to NSL's standalone pure-CUDA `sm_120a`
//! `OS4-RHT4-PrecondQMC-v14` kernel library (`libnsl_os4_sm120.so`).
//!
//! Built out of `crates/nsl-runtime/cuda_kernels/os4_sm120/` (verbatim vendored
//! `fused_final.cu` + 22 `fused_final*.cuh` headers, zero PyTorch headers,
//! 391 zero-spill `sm_120a` kernels). Because NSL retains the primary CUDA
//! context (`cuDevicePrimaryCtxRetain`) and passes its `CUstream` (binary
//! identical to `cudaStream_t`), every `launch_*_final` kernel executes
//! directly on NSL's active stream and `CachingAllocator` device pointers.

use std::ffi::{CStr, CString, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

use super::caching_allocator::{AllocPool, PoolGuard, SurfaceGuard, SurfaceTag};
use super::{context, inner};

pub type CudaStream = *mut c_void;

/// Variational Euler-Lagrange SR-optimal `OS4_B32_16` codebook (`[-1.0, +1.0]`,
/// exact `0.0` at code `7`). Bit-exact match to `final_format.py::_NF4_VALS`.
pub const OS4_B32_VALS: [f32; 16] = [
    -1.0,
    -0.778685,
    -0.604367,
    -0.458928,
    -0.330538,
    -0.214047,
    -0.105057,
    0.0,
    0.091940,
    0.186790,
    0.286548,
    0.393915,
    0.511958,
    0.645431,
    0.802992,
    1.0,
];

/// Golden-ratio Weyl constant `floor(2^32 * (sqrt(5)-1)/2)` for QMC-SR.
pub const QMC_GOLDEN_U32: u32 = 2_654_435_769;

/// Exact 89-float constant table consumed by `PrecondQMCAdamWv14` and
/// `PrecondQMCMuonHybrid` kernels (`[0..16]` is also `d_nf4`).
pub fn build_opt_consts_89() -> [f32; 89] {
    let mut out = [0.0f32; 89];
    // [0..16]: OS4_B32_16
    out[0..16].copy_from_slice(&OS4_B32_VALS);
    // [16..31]: nf4_inv_step
    for i in 0..15 {
        out[16 + i] = (1.0f64 / (OS4_B32_VALS[i + 1] as f64 - OS4_B32_VALS[i] as f64)) as f32;
    }
    // [31..47]: LOG_S_16_ZP = (0.0,) + logspace(-1.5, 0.0, 15)
    let mut log_s = [0.0f64; 16];
    log_s[0] = 0.0;
    for i in 0..15 {
        log_s[1 + i] = 10.0f64.powf(-1.5 + 1.5 * (i as f64) / 14.0);
    }
    for i in 0..16 {
        out[31 + i] = log_s[i] as f32;
    }
    // [47..61]: log_s_pos_lo = log_s[1..15]
    // [61..75]: log_s_pos_hi = log_s[2..16]
    // [75..89]: log_s_pos_inv = 1 / (hi - lo)
    for i in 0..14 {
        let lo = out[31 + 1 + i];
        let hi = out[31 + 2 + i];
        out[47 + i] = lo;
        out[61 + i] = hi;
        out[75 + i] = 1.0f32 / (hi - lo);
    }
    out
}

/// Exact 64-byte `OptHParamsFINAL` matching `fused_final.cu:41-59`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OptHParamsFinal {
    pub lr: f32,
    pub wd_factor: f32,
    pub b1: f32,
    pub one_m_b1: f32,
    pub b2: f32,
    pub one_m_b2: f32,
    pub eps: f32,
    pub bc1: f32,
    pub bc2_sqrt: f32,
    pub inv_log2_step: f32,
    pub step_off_i32: i32,
    pub iid_step_key: u32,
    pub max_grad_norm: f32,
    pub rng_step: u32,
    pub lr_muon: f32,
    pub wd_factor_muon: f32,
}

const _: () = assert!(std::mem::size_of::<OptHParamsFinal>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NormDescFinal {
    pub param: *mut c_void,
    pub grad: *const c_void,
    pub m: *mut f32,
    pub v: *mut f32,
    pub n: i32,
    pub layer_seed: u32,
    pub has_state: i32,
    pub grad_is_bf16: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NormGradDescFinal {
    pub grad: *const c_void,
    pub n: i32,
    pub is_bf16: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Os4OptDescFinal {
    pub w_packed: *mut c_void,
    pub w_scale_fp16: *mut c_void,
    pub dw_q_int8: *const c_void,
    pub dw_sc_bf16: *const c_void,
    pub m_q: *mut c_void,
    pub m_sc: *mut c_void,
    pub s_q: *mut c_void,
    pub s_sc: *mut c_void,
    pub chunk_start: u64,
    pub n_chunks: u64,
    pub layer_seed: u32,
    pub has_state: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Int8OptDescFinal {
    pub w_int8: *mut c_void,
    pub w_scale_fp16: *mut c_void,
    pub grad_ptr: *const c_void,
    pub grad_sc: *const c_void,
    pub m_q: *mut c_void,
    pub m_sc: *mut c_void,
    pub s_q: *mut c_void,
    pub s_sc: *mut c_void,
    pub chunk_start: u64,
    pub n_chunks: u64,
    pub idx_start: u64,
    pub layer_seed: u32,
    pub is_embed: i32,
    pub has_state: i32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct MuonMatDescFinal {
    pub w_ptr: *mut c_void,
    pub w_scale: *mut c_void,
    pub dw_q: *const c_void,
    pub dw_sc: *const c_void,
    pub m_q: *mut c_void,
    pub m_sc: *mut c_void,
    pub layer_seed: u32,
    pub has_state: i32,
    pub is_exempt: i32,
    pub _pad: i32,
}

const _: () = assert!(std::mem::size_of::<MuonMatDescFinal>() == 64);

/// All resolved `extern "C"` symbols from `libnsl_os4_sm120.so`.
#[allow(dead_code)]
pub struct Os4Lib {
    pub write_opt_hparams: unsafe extern "C" fn(*mut c_void, *const OptHParamsFinal, *mut c_void, CudaStream),
    pub precond_opt_os4_linear: unsafe extern "C" fn(
        *mut c_void, *mut c_void, *const c_void, *const c_void,
        *mut c_void, *mut c_void, *mut c_void, *mut c_void,
        *const c_void, *const c_void, *const c_void,
        *const c_void, *const c_void, *const c_void,
        u64, u32, i32, i32, CudaStream,
    ),
    pub precond_opt_int8: unsafe extern "C" fn(
        *mut c_void, *mut c_void, *const c_void, *const c_void,
        *mut c_void, *mut c_void, *mut c_void, *mut c_void,
        *const c_void, *const c_void, *const c_void,
        *const c_void, *const c_void, *const c_void,
        u64, u64, u32, i32, i32, i32, CudaStream,
    ),
    pub norm_qmc_bf16_adamw: unsafe extern "C" fn(*const c_void, i32, *const c_void, *const c_void, CudaStream),
    pub embed_grad_norm_sq_int8_blk64: unsafe extern "C" fn(*const c_void, *const c_void, u64, *const c_void, *mut c_void, *mut c_void, CudaStream),
    pub mt_grad_norm_and_clip: unsafe extern "C" fn(*const c_void, i32, *const c_void, i32, f32, *const c_void, *mut c_void, *mut c_void, CudaStream),
    pub mt_precond_opt_os4_linear: unsafe extern "C" fn(*const c_void, i32, u64, *const c_void, *const c_void, *const c_void, CudaStream),
    pub mt_precond_opt_int8: unsafe extern "C" fn(*const c_void, i32, u64, *const c_void, *const c_void, *const c_void, CudaStream),
    // Muon hybrid
    pub muon_momentum_pack: unsafe extern "C" fn(*const c_void, i32, i32, i32, i32, *const c_void, *const c_void, f32, *mut c_void, *mut c_void, i32, *mut c_void, CudaStream),
    pub bf16_ns5_lt: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, i32, i32, *mut c_void, usize, CudaStream) -> i32,
    pub muon_weight_update: unsafe extern "C" fn(*const c_void, i32, i32, i32, i32, *const c_void, *const c_void, *const c_void, CudaStream),
    // OS4 dequant & Path B (MXFP8 QMMA.SF)
    pub os4_dequant_rht16: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *mut c_void, u64, i32, i32, CudaStream),
    pub os4_dequant_transpose_rht16: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *mut c_void, i32, i32, CudaStream),
    pub os4_dequant_rht16_mxfp8: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, CudaStream),
    pub os4_dequant_transpose_rht16_mxfp8: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, i32, u32, *const c_void, CudaStream),
    pub os4_rht16_qmma_sf_fprop: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *const c_void, i32, i32, i32, i32, i32, CudaStream),
    pub os4_transpose_rht16_qmma_sf_dgrad: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *const c_void, i32, i32, i32, i32, i32, u32, *const c_void, i32, CudaStream),
    pub rht16_dual_symint4_mxfp8: unsafe extern "C" fn(
        *const c_void, i32, i32, i32, i32, *mut c_void,
        *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
        i32, i32, i32, u32, u32, *const c_void, CudaStream, *const c_void,
    ),
    pub dequant_symint4_to_mxfp8: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, u32, *const c_void, CudaStream),
    pub query_mxfp8_workspace_bytes: unsafe extern "C" fn(i32, i32, i32, i32, i32) -> usize,
    pub mxfp8_gemm: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *const c_void, i32, i32, i32, i32, *mut c_void, usize, CudaStream) -> i32,
    pub qmma_sf_wgrad_rht64_stash: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, i32, i32, u32, i32, i32, *const c_void, CudaStream),
    pub rht64_int8_blk64_refl_accum: unsafe extern "C" fn(*const c_void, i32, i32, i32, i32, *mut c_void, *mut c_void, *mut c_void, *mut c_void, u32, i32, i32, *const c_void, CudaStream),
    pub finalize_dw_varsub: unsafe extern "C" fn(*const c_void, *const c_void, i32, *mut c_void, *mut c_void, i32, CudaStream),
    // Path C (NVFP4 OMMA.SF)
    pub reduce_w_scale_fp16_amax: unsafe extern "C" fn(*const c_void, u64, *mut c_void, CudaStream),
    pub os4_dequant_rht16_nvfp4: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, i32, CudaStream),
    pub os4_dequant_transpose_rht16_nvfp4_sr: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *const c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, i32, u32, *const c_void, CudaStream),
    pub os4_rht16_omma_sf_fprop: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *const c_void, i32, i32, i32, i32, i32, i32, CudaStream),
    pub os4_transpose_rht16_omma_sf_dgrad: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *const c_void, i32, i32, i32, i32, i32, u32, *const c_void, i32, CudaStream),
    pub rht16_dual_nvfp4: unsafe extern "C" fn(
        *const c_void, i32, i32, i32, i32, *mut c_void, *mut c_void, i32,
        *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
        *const c_void, *mut c_void, i32, i32, u32, u32, *const c_void, CudaStream, *const c_void,
    ),
    pub query_nvfp4_workspace_bytes: unsafe extern "C" fn(i32, i32, i32, i32, i32) -> usize,
    pub nvfp4_gemm: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *const c_void, i32, i32, i32, i32, *mut c_void, usize, CudaStream) -> i32,
    // Helpers, ExemptInt8 IMMA, TiedInt8 Embed + Chunked CE, FP8 RMSNorm
    pub slice_2d_bf16: unsafe extern "C" fn(*const c_void, i32, *mut c_void, i32, i32, CudaStream),
    pub slice_add_2d_bf16: unsafe extern "C" fn(*const c_void, i32, *const c_void, *mut c_void, i32, i32, CudaStream),
    pub cast_f32_to_bf16_vec: unsafe extern "C" fn(*const c_void, *mut c_void, u64, CudaStream),
    pub int8_blk64_dequant: unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, u64, i32, i32, CudaStream),
    pub bf16_to_int8_row_and_fp8: unsafe extern "C" fn(*const c_void, i32, i32, i32, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, CudaStream, *mut c_void, i32),
    pub int8_blk64_to_int8_row: unsafe extern "C" fn(*const c_void, *const c_void, i32, i32, *mut c_void, *mut c_void, CudaStream),
    pub int8_blk64_transpose_int8: unsafe extern "C" fn(*const c_void, *const c_void, i32, i32, i32, *mut c_void, *mut c_void, CudaStream),
    pub bf16_transpose_int8_col: unsafe extern "C" fn(*const c_void, i32, i32, i32, *mut c_void, *mut c_void, CudaStream, i32),
    pub int32_outer_scale_epilogue: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *mut c_void, i32, i32, i32, i32, CudaStream),
    pub query_imma_int8_workspace_bytes: unsafe extern "C" fn(i32, i32, i32) -> usize,
    pub imma_int8_gemm: unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, i32, *mut c_void, usize, CudaStream) -> i32,
    pub exempt_grad_accum_norm: unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, *mut c_void, u64, i32, CudaStream),
    pub tied_int8_embed_fwd: unsafe extern "C" fn(*const c_void, i32, *const c_void, *const c_void, *mut c_void, i32, i32, i32, CudaStream),
    pub query_sparse_embed_cub_temp_bytes: unsafe extern "C" fn(i32, i32) -> usize,
    pub embed_sparse_accum_int8_blk64: unsafe extern "C" fn(*const c_void, i32, *const c_void, i32, *mut c_void, *mut c_void, *mut c_void, *mut c_void, usize, i32, i32, i32, u32, i32, *const c_void, CudaStream),
    pub embed_chunk_accum_int8_blk64: unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, u32, i32, i32, *const c_void, CudaStream, *const c_void, *const c_void),
    pub ce_chunk_lse_fwd: unsafe extern "C" fn(*const c_void, *const c_void, i32, i32, i32, i32, i64, *mut c_void, *mut c_void, CudaStream),
    pub ce_chunk_dlogits_inplace: unsafe extern "C" fn(*mut c_void, *const c_void, *const c_void, *const c_void, *const c_void, i32, i32, i32, i32, i64, CudaStream),
    pub ce_final_loss: unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, *const c_void, i32, i32, i64, CudaStream),
    pub fp8_saved_rmsnorm_fwd: unsafe extern "C" fn(*const c_void, i32, *const c_void, i32, i32, i32, f32, *mut c_void, *mut c_void, *mut c_void, CudaStream),
    pub fp8_saved_rmsnorm_bwd: unsafe extern "C" fn(*const c_void, i32, *const c_void, *const c_void, *const c_void, i32, i32, i32, f32, *mut c_void, *mut c_void, *mut c_void, *mut c_void, CudaStream),
}

// SAFETY: `Os4Lib` contains only resolved process-lifetime function pointers
// from `dlopen`ed `libnsl_os4_sm120.so` (never unloaded).
unsafe impl Send for Os4Lib {}
unsafe impl Sync for Os4Lib {}

static OS4_LIB: OnceLock<Result<Os4Lib, String>> = OnceLock::new();

fn candidate_lib_paths() -> Vec<PathBuf> {
    // Explicit override: fail loudly if missing rather than silently loading a
    // different library via auto-probing.
    if let Ok(p) = std::env::var("NSL_OS4_LIB_PATH")
        && !p.trim().is_empty()
    {
        return vec![PathBuf::from(p.trim())];
    }
    let mut out = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join("libnsl_os4_sm120.so"));
        out.push(dir.join("../os4_sm120/libnsl_os4_sm120.so"));
        out.push(dir.join("../../os4_sm120/libnsl_os4_sm120.so"));
    }
    // Workspace-relative fallback (compile-time crate manifest dir -> repo/target/os4_sm120).
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(repo_root) = manifest_dir.parent().and_then(|p| p.parent()) {
        out.push(repo_root.join("target/os4_sm120/libnsl_os4_sm120.so"));
    }
    out.push(PathBuf::from("target/os4_sm120/libnsl_os4_sm120.so"));
    out.push(PathBuf::from("libnsl_os4_sm120.so"));
    out
}

#[cfg(unix)]
unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|e| format!("bad symbol {name}: {e}"))?;
    let ptr = unsafe { libc::dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        let err = unsafe {
            let e = libc::dlerror();
            if e.is_null() {
                "unknown dlsym error".to_string()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            }
        };
        return Err(format!("libnsl_os4_sm120.so missing symbol `{name}`: {err}"));
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

#[cfg(unix)]
fn load_lib_impl() -> Result<Os4Lib, String> {
    let candidates = candidate_lib_paths();
    let mut handle: *mut c_void = std::ptr::null_mut();
    let mut tried = Vec::new();
    for path in &candidates {
        let s = path.to_string_lossy().into_owned();
        if s.contains('/') && !path.is_file() {
            tried.push(format!("{s} (not found)"));
            continue;
        }
        let Ok(cpath) = CString::new(s.as_str()) else {
            continue;
        };
        let h = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !h.is_null() {
            handle = h;
            break;
        }
        let err = unsafe {
            let e = libc::dlerror();
            if e.is_null() {
                "dlopen failed".to_string()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            }
        };
        tried.push(format!("{s} ({err})"));
    }
    if handle.is_null() {
        return Err(format!(
            "failed to load libnsl_os4_sm120.so (build with \
             `python3 crates/nsl-runtime/cuda_kernels/os4_sm120/build_os4_sm120.py` or set \
             NSL_OS4_LIB_PATH); tried: {}",
            tried.join("; ")
        ));
    }

    unsafe {
        Ok(Os4Lib {
            write_opt_hparams: load_sym(handle, "launch_write_opt_hparams_final")?,
            precond_opt_os4_linear: load_sym(handle, "launch_precond_opt_os4_linear_final")?,
            precond_opt_int8: load_sym(handle, "launch_precond_opt_int8_final")?,
            norm_qmc_bf16_adamw: load_sym(handle, "launch_norm_qmc_bf16_adamw_final")?,
            embed_grad_norm_sq_int8_blk64: load_sym(handle, "launch_embed_grad_norm_sq_int8_blk64_final")?,
            mt_grad_norm_and_clip: load_sym(handle, "launch_mt_grad_norm_and_clip_final")?,
            mt_precond_opt_os4_linear: load_sym(handle, "launch_mt_precond_opt_os4_linear_final")?,
            mt_precond_opt_int8: load_sym(handle, "launch_mt_precond_opt_int8_final")?,
            muon_momentum_pack: load_sym(handle, "launch_muon_momentum_pack_final")?,
            bf16_ns5_lt: load_sym(handle, "launch_bf16_ns5_lt_final")?,
            muon_weight_update: load_sym(handle, "launch_muon_weight_update_final")?,
            os4_dequant_rht16: load_sym(handle, "launch_os4_dequant_rht16_final")?,
            os4_dequant_transpose_rht16: load_sym(handle, "launch_os4_dequant_transpose_rht16_final")?,
            os4_dequant_rht16_mxfp8: load_sym(handle, "launch_os4_dequant_rht16_mxfp8_final")?,
            os4_dequant_transpose_rht16_mxfp8: load_sym(handle, "launch_os4_dequant_transpose_rht16_mxfp8_final")?,
            os4_rht16_qmma_sf_fprop: load_sym(handle, "launch_os4_rht16_qmma_sf_fprop_final")?,
            os4_transpose_rht16_qmma_sf_dgrad: load_sym(handle, "launch_os4_transpose_rht16_qmma_sf_dgrad_final")?,
            rht16_dual_symint4_mxfp8: load_sym(handle, "launch_rht16_dual_symint4_mxfp8_final")?,
            dequant_symint4_to_mxfp8: load_sym(handle, "launch_dequant_symint4_to_mxfp8_final")?,
            query_mxfp8_workspace_bytes: load_sym(handle, "query_mxfp8_workspace_bytes_final")?,
            mxfp8_gemm: load_sym(handle, "launch_mxfp8_gemm_final")?,
            qmma_sf_wgrad_rht64_stash: load_sym(handle, "launch_qmma_sf_wgrad_rht64_stash_final")?,
            rht64_int8_blk64_refl_accum: load_sym(handle, "launch_rht64_int8_blk64_refl_accum_final")?,
            finalize_dw_varsub: load_sym(handle, "launch_finalize_dw_varsub_final")?,
            reduce_w_scale_fp16_amax: load_sym(handle, "launch_reduce_w_scale_fp16_amax_final")?,
            os4_dequant_rht16_nvfp4: load_sym(handle, "launch_os4_dequant_rht16_nvfp4_final")?,
            os4_dequant_transpose_rht16_nvfp4_sr: load_sym(handle, "launch_os4_dequant_transpose_rht16_nvfp4_sr_final")?,
            os4_rht16_omma_sf_fprop: load_sym(handle, "launch_os4_rht16_omma_sf_fprop_final")?,
            os4_transpose_rht16_omma_sf_dgrad: load_sym(handle, "launch_os4_transpose_rht16_omma_sf_dgrad_final")?,
            rht16_dual_nvfp4: load_sym(handle, "launch_rht16_dual_nvfp4_final")?,
            query_nvfp4_workspace_bytes: load_sym(handle, "query_nvfp4_workspace_bytes_final")?,
            nvfp4_gemm: load_sym(handle, "launch_nvfp4_gemm_final")?,
            slice_2d_bf16: load_sym(handle, "launch_slice_2d_bf16_final")?,
            slice_add_2d_bf16: load_sym(handle, "launch_slice_add_2d_bf16_final")?,
            cast_f32_to_bf16_vec: load_sym(handle, "launch_cast_f32_to_bf16_vec_final")?,
            int8_blk64_dequant: load_sym(handle, "launch_int8_blk64_dequant_final")?,
            bf16_to_int8_row_and_fp8: load_sym(handle, "launch_bf16_to_int8_row_and_fp8_final")?,
            int8_blk64_to_int8_row: load_sym(handle, "launch_int8_blk64_to_int8_row_final")?,
            int8_blk64_transpose_int8: load_sym(handle, "launch_int8_blk64_transpose_int8_final")?,
            bf16_transpose_int8_col: load_sym(handle, "launch_bf16_transpose_int8_col_final")?,
            int32_outer_scale_epilogue: load_sym(handle, "launch_int32_outer_scale_epilogue_final")?,
            query_imma_int8_workspace_bytes: load_sym(handle, "query_imma_int8_workspace_bytes_final")?,
            imma_int8_gemm: load_sym(handle, "launch_imma_int8_gemm_final")?,
            exempt_grad_accum_norm: load_sym(handle, "launch_exempt_grad_accum_norm_final")?,
            tied_int8_embed_fwd: load_sym(handle, "launch_tied_int8_embed_fwd_final")?,
            query_sparse_embed_cub_temp_bytes: load_sym(handle, "query_sparse_embed_cub_temp_bytes_final")?,
            embed_sparse_accum_int8_blk64: load_sym(handle, "launch_embed_sparse_accum_int8_blk64_final")?,
            embed_chunk_accum_int8_blk64: load_sym(handle, "launch_embed_chunk_accum_int8_blk64_final")?,
            ce_chunk_lse_fwd: load_sym(handle, "launch_ce_chunk_lse_fwd_final")?,
            ce_chunk_dlogits_inplace: load_sym(handle, "launch_ce_chunk_dlogits_inplace_final")?,
            ce_final_loss: load_sym(handle, "launch_ce_final_loss_final")?,
            fp8_saved_rmsnorm_fwd: load_sym(handle, "launch_fp8_saved_rmsnorm_fwd_final")?,
            fp8_saved_rmsnorm_bwd: load_sym(handle, "launch_fp8_saved_rmsnorm_bwd_final")?,
        })
    }
}

#[cfg(not(unix))]
fn load_lib_impl() -> Result<Os4Lib, String> {
    Err("libnsl_os4_sm120.so dynamic loading is supported on Unix/Linux only".to_string())
}

/// Verify Blackwell `sm_120+` and load `libnsl_os4_sm120.so`, dying loudly on
/// any unsupported GPU or missing shared library (never silently falling back).
pub fn require_lib() -> &'static Os4Lib {
    inner::ensure_context();
    let sm = context::current().sm_version();
    if sm < 120 {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "param_dtype=\"os4\" (OS4-RHT4-PrecondQMC-v14) requires NVIDIA Blackwell sm_120a \
                 (compute capability >= 12.0); this GPU is sm_{sm}. Refusing silent fallback to bf16"
            ),
        );
    }
    match OS4_LIB.get_or_init(load_lib_impl) {
        Ok(lib) => lib,
        Err(msg) => crate::fatal::die(crate::fatal::Fatal::Unsupported, msg),
    }
}

/// Non-fatal check for GPU tests (true iff `sm >= 120` and `libnsl_os4_sm120.so` loads).
#[allow(dead_code)]
pub(crate) fn is_available() -> bool {
    inner::ensure_context();
    if context::current().sm_version() < 120 {
        return false;
    }
    OS4_LIB.get_or_init(load_lib_impl).is_ok()
}

/// Per-`CudaContext` persistent device buffers shared by all OS4 kernels:
/// `opt_consts_89` (`&[0]` is `d_nf4`), `d_hp` (64 B `OptHParamsFinal`),
/// `d_rng_step` (4 B on-device SR step counter for CUDA Graph safety),
/// `d_gnorm` (4 B), and `d_clip_s` (4 B).
#[derive(Default)]
pub(crate) struct Os4DeviceState {
    pub d_consts: u64,
    pub d_hp: u64,
    pub d_hp_nodecay: u64,
    pub d_rng_step: u64,
    pub d_gnorm: u64,
    pub d_clip_s: u64,
    pub d_amax_scratch: u64,
}

impl Drop for Os4DeviceState {
    fn drop(&mut self) {
        for p in [
            self.d_consts,
            self.d_hp,
            self.d_hp_nodecay,
            self.d_rng_step,
            self.d_gnorm,
            self.d_clip_s,
            self.d_amax_scratch,
        ] {
            if p != 0 {
                inner::free_managed(p as *mut c_void);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Os4DevHandles {
    pub d_consts: u64,
    pub d_hp: u64,
    pub d_hp_nodecay: u64,
    pub d_rng_step: u64,
    pub d_gnorm: u64,
    pub d_clip_s: u64,
    pub d_amax_scratch: u64,
}

/// Acquire (lazily initializing once per `CudaContext`) the persistent OS4
/// device constant/hparams/RNG handles.
pub fn device_handles() -> Os4DevHandles {
    inner::ensure_context();
    context::current().with_cache(|st: &mut Os4DeviceState| {
        if st.d_consts == 0 {
            let _surface = SurfaceGuard::new(SurfaceTag::Other);
            let _pool = PoolGuard::new(AllocPool::Persistent);
            inner::set_oom_context("os4_device_state");
            let consts = build_opt_consts_89();
            let d_consts = inner::alloc_managed(consts.len() * 4);
            inner::memcpy_htod(d_consts, consts.as_ptr().cast(), consts.len() * 4);

            let d_hp = inner::alloc_managed(std::mem::size_of::<OptHParamsFinal>());
            inner::memset_d8(d_hp, std::mem::size_of::<OptHParamsFinal>());

            let d_hp_nodecay = inner::alloc_managed(std::mem::size_of::<OptHParamsFinal>());
            inner::memset_d8(d_hp_nodecay, std::mem::size_of::<OptHParamsFinal>());

            let d_rng_step = inner::alloc_managed(4);
            inner::memset_d8(d_rng_step, 4);

            let d_gnorm = inner::alloc_managed(4);
            inner::memset_d8(d_gnorm, 4);

            let d_clip_s = inner::alloc_managed(4);
            let one: f32 = 1.0;
            inner::memcpy_htod(d_clip_s, (&one as *const f32).cast(), 4);

            let d_amax_scratch = inner::alloc_managed(256);
            inner::memset_d8(d_amax_scratch, 256);

            st.d_consts = d_consts as u64;
            st.d_hp = d_hp as u64;
            st.d_hp_nodecay = d_hp_nodecay as u64;
            st.d_rng_step = d_rng_step as u64;
            st.d_gnorm = d_gnorm as u64;
            st.d_clip_s = d_clip_s as u64;
            st.d_amax_scratch = d_amax_scratch as u64;
        }
        Os4DevHandles {
            d_consts: st.d_consts,
            d_hp: st.d_hp,
            d_hp_nodecay: st.d_hp_nodecay,
            d_rng_step: st.d_rng_step,
            d_gnorm: st.d_gnorm,
            d_clip_s: st.d_clip_s,
            d_amax_scratch: st.d_amax_scratch,
        }
    })
}

/// Current active stream as `cudaStream_t` (`*mut c_void`).
#[inline]
pub fn stream() -> CudaStream {
    inner::current_stream() as CudaStream
}
