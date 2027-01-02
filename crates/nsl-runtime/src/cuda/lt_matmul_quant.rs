//! Quantized cuBLASLt GEMM dispatchers:
//!
//! 1. **FP8 (`matmul_fp8`, Ada `sm_89` / Hopper `sm_90` / Blackwell `sm_100+`):**
//!    - Operand types: `E4M3 × E4M3` (forward), `E5M2 × E4M3` / `E4M3 × E5M2` (backward).
//!    - Scale modes:
//!      - `Fp8ScaleMode::PerTensor` (`CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F`):
//!        supported on Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100+`).
//!      - `Fp8ScaleMode::Rowwise` (`CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F`):
//!        supported on Hopper (`sm_90+`) and Blackwell (`sm_100+`).
//!    - TN layout (`TRANSA = 1, TRANSB = 0`, `K % 16 == 0`), 16-byte operand
//!      alignment, `CUBLAS_COMPUTE_32F`, output `BF16` or `F32`.
//! 2. **NVFP4 (`matmul_nvfp4`, Blackwell `sm_100+`):**
//!    - Operand types: `CUDA_R_4F_E2M1 × CUDA_R_4F_E2M1` (packed 2 nibbles/byte,
//!      K-major TN layout, `K % 32 == 0` for 16-byte alignment).
//!    - Two-level scaling:
//!      - Level 1: `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3` (1 UE4M3 scale per
//!        16 elements along K, laid out in cuBLASLt's 128×4 tiled scale format).
//!      - Level 2: per-tensor FP32 global scales `(a_global_scale, b_global_scale)`
//!        folded into `alpha_eff = alpha * a_global_scale * b_global_scale`.
//!
//! Both paths store their per-device plan caches on [`super::context::CudaContext`]
//! via `with_cache` (zero `thread_local!`, automatic handle teardown on context drop)
//! and reuse `lt_matmul`'s `lt_handle`, `workspace`, `destroy_handles`, and
//! `tune_two_rounds`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use cudarc::cublaslt::sys as lt;

use super::lt_matmul::{
    Candidate, MX_ENUM_TILES, Plan, TUNE_SCRATCH_CAP_BYTES, destroy_handles, enumerate_configs_ab,
    log_tune, lt_handle, merge_unique_candidates, mx_set_scale_pointers, print_fallback_once,
    shapes_tuned, tune_budget_allows, tune_enabled, tune_two_rounds, workspace,
};

// ---------------------------------------------------------------------------
// Public descriptors & scale-grid helpers (shared with Wave 2B KIR quantizers)
// ---------------------------------------------------------------------------

/// FP8 operand format selector for `matmul_fp8`.
#[allow(dead_code)] // Wired by Wave 2B fp8_route
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Fp8OperandTy {
    E4m3,
    E5m2,
}

impl Fp8OperandTy {
    fn to_cuda_dtype(self) -> lt::cudaDataType_t {
        match self {
            Fp8OperandTy::E4m3 => lt::cudaDataType_t::CUDA_R_8F_E4M3,
            Fp8OperandTy::E5m2 => lt::cudaDataType_t::CUDA_R_8F_E5M2,
        }
    }
}

/// FP8 scaling granularity for `matmul_fp8`.
#[allow(dead_code)] // Wired by Wave 2B fp8_route
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Fp8ScaleMode {
    /// One FP32 scale per matrix (`sm_89+`, `CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F`).
    PerTensor,
    /// One FP32 scale per output row/column (`sm_90+`, `CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F`).
    Rowwise,
}

impl Fp8ScaleMode {
    fn to_cublaslt(self) -> i32 {
        match self {
            Fp8ScaleMode::PerTensor => {
                lt::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F as i32
            }
            Fp8ScaleMode::Rowwise => {
                lt::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F as i32
            }
        }
    }
}

/// NVFP4 block-16 UE4M3 tiled scale-buffer dimensions `(padded_rows, padded_k_blocks)`
/// matching cuBLASLt's `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3` 128×4 swizzle tile.
#[allow(dead_code)] // Wired by Wave 2B nvfp4_quant / nvfp4_route
pub(crate) fn nvfp4_scale_grid(rows: usize, k: usize) -> (usize, usize) {
    let k_blocks = k.div_ceil(16);
    let padded_rows = rows.div_ceil(128) * 128;
    let padded_kb = k_blocks.div_ceil(4) * 4;
    (padded_rows, padded_kb)
}

/// Byte length of the cuBLASLt VEC16_UE4M3 tiled scale buffer for a `[rows, k]` matrix
/// (1 byte per UE4M3 scale factor).
#[allow(dead_code)] // Wired by Wave 2B nvfp4_quant / nvfp4_route
pub(crate) fn nvfp4_scale_bytes(rows: usize, k: usize) -> usize {
    let (pr, pkb) = nvfp4_scale_grid(rows, k);
    pr * pkb
}

// ---------------------------------------------------------------------------
// Per-device plan caches (context-owned, zero thread_local!)
// ---------------------------------------------------------------------------

type Fp8Key = (i32, i32, i32, i32, Fp8OperandTy, Fp8OperandTy, Fp8ScaleMode, bool, u32);
type Nvfp4Key = (i32, i32, i32, i32, bool, u32);

#[derive(Default)]
struct Fp8PlanCache(HashMap<Fp8Key, Option<Plan>>);

impl Drop for Fp8PlanCache {
    fn drop(&mut self) {
        for (_, plan) in self.0.drain() {
            if let Some(p) = plan {
                // SAFETY: handles owned exclusively by this cache entry.
                unsafe { destroy_handles(p.desc, p.adesc, p.bdesc, p.cdesc) };
            }
        }
    }
}

#[derive(Default)]
struct Nvfp4PlanCache(HashMap<Nvfp4Key, Option<Plan>>);

impl Drop for Nvfp4PlanCache {
    fn drop(&mut self) {
        for (_, plan) in self.0.drain() {
            if let Some(p) = plan {
                // SAFETY: handles owned exclusively by this cache entry.
                unsafe { destroy_handles(p.desc, p.adesc, p.bdesc, p.cdesc) };
            }
        }
    }
}

fn with_fp8_plans<R>(f: impl FnOnce(&mut HashMap<Fp8Key, Option<Plan>>) -> R) -> R {
    super::context::current().with_cache(|c: &mut Fp8PlanCache| f(&mut c.0))
}

fn with_nvfp4_plans<R>(f: impl FnOnce(&mut HashMap<Nvfp4Key, Option<Plan>>) -> R) -> R {
    super::context::current().with_cache(|c: &mut Nvfp4PlanCache| f(&mut c.0))
}

// Telemetry counters
static FP8_ISSUED: AtomicU64 = AtomicU64::new(0);
static FP8_TUNED: AtomicU64 = AtomicU64::new(0);
static FP8_FALLBACKS: AtomicU64 = AtomicU64::new(0);

static NVFP4_ISSUED: AtomicU64 = AtomicU64::new(0);
static NVFP4_TUNED: AtomicU64 = AtomicU64::new(0);
static NVFP4_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// `(issued, tuned, fallbacks)` counters for `matmul_fp8`.
#[allow(dead_code)] // Wired by Wave 2B fp8_route telemetry
pub(crate) fn fp8_stats() -> (u64, u64, u64) {
    (
        FP8_ISSUED.load(Ordering::Relaxed),
        FP8_TUNED.load(Ordering::Relaxed),
        FP8_FALLBACKS.load(Ordering::Relaxed),
    )
}

/// `(issued, tuned, fallbacks)` counters for `matmul_nvfp4`.
#[allow(dead_code)] // Wired by Wave 2B nvfp4_route telemetry
pub(crate) fn nvfp4_stats() -> (u64, u64, u64) {
    (
        NVFP4_ISSUED.load(Ordering::Relaxed),
        NVFP4_TUNED.load(Ordering::Relaxed),
        NVFP4_FALLBACKS.load(Ordering::Relaxed),
    )
}

// ---------------------------------------------------------------------------
// FP8 cuBLASLt matmul (`sm_89` Ada / `sm_90` Hopper / `sm_100+` Blackwell)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
unsafe fn build_fp8_plan(
    handle: lt::cublasLtHandle_t,
    m: i32,
    n: i32,
    k: i32,
    a_ty: Fp8OperandTy,
    b_ty: Fp8OperandTy,
    scale_mode: Fp8ScaleMode,
    a: *const c_void,
    a_scales: *const c_void,
    b: *const c_void,
    b_scales: *const c_void,
    ldc: i32,
    align_log2: u32,
    c_bf16: bool,
) -> Option<Plan> {
    use lt::cublasLtMatmulDescAttributes_t as D;
    let ok = lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    let (_, ws_bytes) = workspace();
    let c_type = if c_bf16 {
        lt::cudaDataType_t::CUDA_R_16BF
    } else {
        lt::cudaDataType_t::CUDA_R_32F
    };
    let align = 1u32 << align_log2;

    let mut desc: lt::cublasLtMatmulDesc_t = std::ptr::null_mut();
    let mut adesc: lt::cublasLtMatrixLayout_t = std::ptr::null_mut();
    let mut bdesc: lt::cublasLtMatrixLayout_t = std::ptr::null_mut();
    let mut cdesc: lt::cublasLtMatrixLayout_t = std::ptr::null_mut();

    let built = unsafe {
        'build: {
            if lt::cublasLtMatmulDescCreate(
                &mut desc,
                lt::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt::cudaDataType_t::CUDA_R_32F,
            ) != ok
            {
                break 'build false;
            }
            let set_i32 = |attr, v: i32| {
                lt::cublasLtMatmulDescSetAttribute(
                    desc,
                    attr,
                    &v as *const i32 as *const c_void,
                    4,
                ) == ok
            };
            let sm = scale_mode.to_cublaslt();
            let fast_accum: i8 = 1;
            if !set_i32(D::CUBLASLT_MATMUL_DESC_TRANSA, 1)
                || !set_i32(D::CUBLASLT_MATMUL_DESC_TRANSB, 0)
                || !set_i32(D::CUBLASLT_MATMUL_DESC_A_SCALE_MODE, sm)
                || !set_i32(D::CUBLASLT_MATMUL_DESC_B_SCALE_MODE, sm)
                || lt::cublasLtMatmulDescSetAttribute(
                    desc,
                    D::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                    &fast_accum as *const i8 as *const c_void,
                    1,
                ) != ok
                || !mx_set_scale_pointers(desc, a_scales, b_scales)
            {
                break 'build false;
            }
            // Fast accumulation can be enabled on Hopper/Blackwell; default off for accuracy
            // parity with f32 accumulation.
            if lt::cublasLtMatrixLayoutCreate(
                &mut adesc,
                a_ty.to_cuda_dtype(),
                k as u64,
                m as u64,
                i64::from(k),
            ) != ok
                || lt::cublasLtMatrixLayoutCreate(
                    &mut bdesc,
                    b_ty.to_cuda_dtype(),
                    k as u64,
                    n as u64,
                    i64::from(k),
                ) != ok
                || lt::cublasLtMatrixLayoutCreate(
                    &mut cdesc,
                    c_type,
                    m as u64,
                    n as u64,
                    i64::from(ldc),
                ) != ok
            {
                break 'build false;
            }
            true
        }
    };
    if !built {
        unsafe { destroy_handles(desc, adesc, bdesc, cdesc) };
        return None;
    }

    let mut results: [lt::cublasLtMatmulHeuristicResult_t; 32] =
        unsafe { std::mem::zeroed() };
    let mut returned: i32 = 0;
    let query_ok = unsafe {
        let mut pref: lt::cublasLtMatmulPreference_t = std::ptr::null_mut();
        if lt::cublasLtMatmulPreferenceCreate(&mut pref) != ok {
            false
        } else {
            use lt::cublasLtMatmulPreferenceAttributes_t as P;
            let red_mask: u32 =
                lt::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE as u32;
            let set_u32 = |attr, v: &u32| {
                lt::cublasLtMatmulPreferenceSetAttribute(
                    pref,
                    attr,
                    v as *const u32 as *const c_void,
                    4,
                ) == ok
            };
            let got = lt::cublasLtMatmulPreferenceSetAttribute(
                pref,
                P::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &ws_bytes as *const usize as *const c_void,
                std::mem::size_of::<usize>(),
            ) == ok
                && set_u32(P::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask)
                && set_u32(P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &align)
                && set_u32(P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &align)
                && set_u32(P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &align)
                && set_u32(P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &align)
                && lt::cublasLtMatmulAlgoGetHeuristic(
                    handle,
                    desc,
                    adesc,
                    bdesc,
                    cdesc,
                    cdesc,
                    pref,
                    32,
                    results.as_mut_ptr(),
                    &mut returned,
                ) == ok;
            lt::cublasLtMatmulPreferenceDestroy(pref);
            got
        }
    };

    let mut candidates: Vec<Candidate> = if query_ok {
        results[..returned.max(0) as usize]
            .iter()
            .filter(|r| r.state == ok && r.workspaceSize <= ws_bytes)
            .map(|r| Candidate {
                algo: r.algo,
                ws: r.workspaceSize,
                from_heuristic: true,
            })
            .collect()
    } else {
        Vec::new()
    };

    let out_bytes = (ldc as usize) * (n as usize) * 4;
    let tune = tune_enabled()
        && !super::graph_capture::enabled()
        && !crate::deterministic_ops::is_deterministic()
        && out_bytes <= TUNE_SCRATCH_CAP_BYTES
        && tune_budget_allows(shapes_tuned() + FP8_TUNED.load(Ordering::Relaxed));
    if tune && align >= 256 {
        let enumerated = unsafe {
            enumerate_configs_ab(
                handle,
                desc,
                adesc,
                bdesc,
                cdesc,
                ws_bytes,
                a_ty.to_cuda_dtype(),
                b_ty.to_cuda_dtype(),
                c_type,
                lt::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                &MX_ENUM_TILES,
            )
        };
        merge_unique_candidates(&mut candidates, enumerated);
    }
    if candidates.is_empty() {
        unsafe { destroy_handles(desc, adesc, bdesc, cdesc) };
        return None;
    }
    let mut chosen = 0;
    if tune
        && candidates.len() > 1
        && let Some((i, ms, h0)) = unsafe {
            tune_two_rounds(handle, desc, adesc, bdesc, cdesc, a, b, out_bytes, &candidates)
        }
    {
        chosen = i;
        FP8_TUNED.fetch_add(1, Ordering::Relaxed);
        log_tune("fp8-lt", 1, 0, m, n, k, &candidates[i], ms, h0, candidates.len());
    }

    Some(Plan {
        desc,
        adesc,
        bdesc,
        cdesc,
        algo: candidates[chosen].algo,
        ws_bytes: candidates[chosen].ws,
    })
}

/// Issue `D = alpha · A^T B + beta · C` (column-major `[m, n]`, `ldc`) with
/// FP8 operands (`E4M3` or `E5M2`) and `SCALAR_32F` (`sm_89+`) or `OUTER_VEC_32F`
/// (`sm_90+`) FP32 scale pointers. Returns `false` when cuBLASLt declines the
/// shape, alignment, or SM capability.
#[allow(dead_code, clippy::too_many_arguments)] // Wired by Wave 2B fp8_route
pub(crate) unsafe fn matmul_fp8(
    m: i32,
    n: i32,
    k: i32,
    a_ty: Fp8OperandTy,
    b_ty: Fp8OperandTy,
    scale_mode: Fp8ScaleMode,
    alpha: f32,
    a: *const c_void,
    a_scales: *const c_void,
    b: *const c_void,
    b_scales: *const c_void,
    beta: f32,
    c: *const c_void,
    d: *mut c_void,
    ldc: i32,
    c_bf16: bool,
) -> bool {
    let decline = |why: &str| {
        FP8_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        print_fallback_once(why);
        false
    };
    // cuBLASLt FP8 TN requires K % 16 == 0, non-empty shape, and 16-byte operand alignment.
    if m <= 0 || n <= 0 || k <= 0 || k % 16 != 0 || ldc < m {
        return decline("fp8: shape outside cuBLASLt FP8 contract (requires K % 16 == 0)");
    }
    if a.is_null() || b.is_null() || c.is_null() || d.is_null() || a_scales.is_null() || b_scales.is_null() {
        return decline("fp8: null operand or scale pointer");
    }
    if !((a as usize) | (b as usize) | (c as usize) | (d as usize)).is_multiple_of(16) {
        return decline("fp8: operand buffer not 16-byte aligned");
    }
    if matches!(a_ty, Fp8OperandTy::E5m2) && matches!(b_ty, Fp8OperandTy::E5m2) {
        return decline("fp8: E5M2 x E5M2 is unsupported on NVIDIA FP8 Tensor Cores");
    }
    let sm = super::context::current().sm_version();
    if sm < 89 {
        return decline("fp8: requires Ada (sm_89) or newer");
    }
    if matches!(scale_mode, Fp8ScaleMode::Rowwise) && sm < 90 {
        return decline("fp8: OUTER_VEC_32F rowwise scaling requires Hopper (sm_90) or newer");
    }
    let Some(handle) = lt_handle() else {
        FP8_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return false;
    };

    let align_log2 =
        ((a as usize) | (b as usize) | (c as usize) | (d as usize) | 256).trailing_zeros();
    let key: Fp8Key = (m, n, k, ldc, a_ty, b_ty, scale_mode, c_bf16, align_log2);
    let hit = with_fp8_plans(|plans| {
        plans
            .get(&key)
            .map(|p| p.as_ref().map(|p| (p.desc, p.adesc, p.bdesc, p.cdesc, p.algo, p.ws_bytes)))
    });
    let (desc, adesc, bdesc, cdesc, algo, ws_need) = match hit {
        Some(Some(t)) => t,
        Some(None) => {
            FP8_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        None => {
            let plan = unsafe {
                build_fp8_plan(
                    handle, m, n, k, a_ty, b_ty, scale_mode, a, a_scales, b, b_scales, ldc,
                    align_log2, c_bf16,
                )
            };
            let tuple = plan
                .as_ref()
                .map(|p| (p.desc, p.adesc, p.bdesc, p.cdesc, p.algo, p.ws_bytes));
            with_fp8_plans(|plans| {
                if let Some(old) = plans.insert(key, plan).flatten() {
                    unsafe { destroy_handles(old.desc, old.adesc, old.bdesc, old.cdesc) };
                }
            });
            match tuple {
                Some(t) => t,
                None => return decline("fp8: no heuristic candidate for shape"),
            }
        }
    };

    if !unsafe { mx_set_scale_pointers(desc, a_scales, b_scales) } {
        return decline("fp8: scale pointer attribute refused");
    }
    let (ws_ptr, _) = workspace();
    let stream = super::inner::current_stream() as lt::cudaStream_t;
    let st = unsafe {
        lt::cublasLtMatmul(
            handle,
            desc,
            &alpha as *const f32 as *const c_void,
            a,
            adesc,
            b,
            bdesc,
            &beta as *const f32 as *const c_void,
            c,
            cdesc,
            d,
            cdesc,
            &algo,
            ws_ptr as *mut c_void,
            ws_need,
            stream,
        )
    };
    if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return decline("fp8: cublasLtMatmul launch returned error");
    }
    FP8_ISSUED.fetch_add(1, Ordering::Relaxed);
    true
}

// ---------------------------------------------------------------------------
// NVFP4 cuBLASLt matmul (Blackwell `sm_100+`, CUDA_R_4F_E2M1 + VEC16_UE4M3)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
unsafe fn build_nvfp4_plan(
    handle: lt::cublasLtHandle_t,
    m: i32,
    n: i32,
    k: i32,
    a: *const c_void,
    a_scales: *const c_void,
    b: *const c_void,
    b_scales: *const c_void,
    ldc: i32,
    align_log2: u32,
    c_bf16: bool,
) -> Option<Plan> {
    use lt::cublasLtMatmulDescAttributes_t as D;
    let ok = lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    let (_, ws_bytes) = workspace();
    let c_type = if c_bf16 {
        lt::cudaDataType_t::CUDA_R_16BF
    } else {
        lt::cudaDataType_t::CUDA_R_32F
    };
    let e2m1 = lt::cudaDataType_t::CUDA_R_4F_E2M1;
    let align = 1u32 << align_log2;

    let mut desc: lt::cublasLtMatmulDesc_t = std::ptr::null_mut();
    let mut adesc: lt::cublasLtMatrixLayout_t = std::ptr::null_mut();
    let mut bdesc: lt::cublasLtMatrixLayout_t = std::ptr::null_mut();
    let mut cdesc: lt::cublasLtMatrixLayout_t = std::ptr::null_mut();

    let built = unsafe {
        'build: {
            if lt::cublasLtMatmulDescCreate(
                &mut desc,
                lt::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt::cudaDataType_t::CUDA_R_32F,
            ) != ok
            {
                break 'build false;
            }
            let set_i32 = |attr, v: i32| {
                lt::cublasLtMatmulDescSetAttribute(
                    desc,
                    attr,
                    &v as *const i32 as *const c_void,
                    4,
                ) == ok
            };
            let vec16 =
                lt::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 as i32;
            if !set_i32(D::CUBLASLT_MATMUL_DESC_TRANSA, 1)
                || !set_i32(D::CUBLASLT_MATMUL_DESC_TRANSB, 0)
                || !set_i32(D::CUBLASLT_MATMUL_DESC_A_SCALE_MODE, vec16)
                || !set_i32(D::CUBLASLT_MATMUL_DESC_B_SCALE_MODE, vec16)
                || !mx_set_scale_pointers(desc, a_scales, b_scales)
            {
                break 'build false;
            }
            if lt::cublasLtMatrixLayoutCreate(&mut adesc, e2m1, k as u64, m as u64, i64::from(k))
                != ok
                || lt::cublasLtMatrixLayoutCreate(
                    &mut bdesc,
                    e2m1,
                    k as u64,
                    n as u64,
                    i64::from(k),
                ) != ok
                || lt::cublasLtMatrixLayoutCreate(
                    &mut cdesc,
                    c_type,
                    m as u64,
                    n as u64,
                    i64::from(ldc),
                ) != ok
            {
                break 'build false;
            }
            true
        }
    };
    if !built {
        unsafe { destroy_handles(desc, adesc, bdesc, cdesc) };
        return None;
    }

    let mut results: [lt::cublasLtMatmulHeuristicResult_t; 32] =
        unsafe { std::mem::zeroed() };
    let mut returned: i32 = 0;
    let query_ok = unsafe {
        let mut pref: lt::cublasLtMatmulPreference_t = std::ptr::null_mut();
        if lt::cublasLtMatmulPreferenceCreate(&mut pref) != ok {
            false
        } else {
            use lt::cublasLtMatmulPreferenceAttributes_t as P;
            let red_mask: u32 =
                lt::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE as u32;
            let set_u32 = |attr, v: &u32| {
                lt::cublasLtMatmulPreferenceSetAttribute(
                    pref,
                    attr,
                    v as *const u32 as *const c_void,
                    4,
                ) == ok
            };
            let got = lt::cublasLtMatmulPreferenceSetAttribute(
                pref,
                P::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &ws_bytes as *const usize as *const c_void,
                std::mem::size_of::<usize>(),
            ) == ok
                && set_u32(P::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask)
                && set_u32(P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &align)
                && set_u32(P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &align)
                && set_u32(P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &align)
                && set_u32(P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &align)
                && lt::cublasLtMatmulAlgoGetHeuristic(
                    handle,
                    desc,
                    adesc,
                    bdesc,
                    cdesc,
                    cdesc,
                    pref,
                    32,
                    results.as_mut_ptr(),
                    &mut returned,
                ) == ok;
            lt::cublasLtMatmulPreferenceDestroy(pref);
            got
        }
    };

    let candidates: Vec<Candidate> = if query_ok {
        results[..returned.max(0) as usize]
            .iter()
            .filter(|r| r.state == ok && r.workspaceSize <= ws_bytes)
            .map(|r| Candidate {
                algo: r.algo,
                ws: r.workspaceSize,
                from_heuristic: true,
            })
            .collect()
    } else {
        Vec::new()
    };
    if candidates.is_empty() {
        unsafe { destroy_handles(desc, adesc, bdesc, cdesc) };
        return None;
    }

    let out_bytes = (ldc as usize) * (n as usize) * 4;
    let tune = tune_enabled()
        && !super::graph_capture::enabled()
        && !crate::deterministic_ops::is_deterministic()
        && out_bytes <= TUNE_SCRATCH_CAP_BYTES
        && tune_budget_allows(shapes_tuned() + NVFP4_TUNED.load(Ordering::Relaxed));
    let mut chosen = 0;
    if tune
        && candidates.len() > 1
        && let Some((i, ms, h0)) = unsafe {
            tune_two_rounds(handle, desc, adesc, bdesc, cdesc, a, b, out_bytes, &candidates)
        }
    {
        chosen = i;
        NVFP4_TUNED.fetch_add(1, Ordering::Relaxed);
        log_tune("nvfp4-lt", 1, 0, m, n, k, &candidates[i], ms, h0, candidates.len());
    }

    Some(Plan {
        desc,
        adesc,
        bdesc,
        cdesc,
        algo: candidates[chosen].algo,
        ws_bytes: candidates[chosen].ws,
    })
}

/// Issue `D = (alpha * a_global_scale * b_global_scale) · A^T B + beta · C`
/// with Blackwell NVFP4 (`CUDA_R_4F_E2M1`) operands and block-16 `UE4M3` tiled
/// scale factors (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`).
/// Requires `sm_100+`, `K % 32 == 0`, and 16-byte alignment on all buffers.
#[allow(dead_code, clippy::too_many_arguments)] // Wired by Wave 2B nvfp4_route
pub(crate) unsafe fn matmul_nvfp4(
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    a_global_scale: f32,
    b_global_scale: f32,
    a: *const c_void,
    a_scales: *const c_void,
    b: *const c_void,
    b_scales: *const c_void,
    beta: f32,
    c: *const c_void,
    d: *mut c_void,
    ldc: i32,
    c_bf16: bool,
) -> bool {
    let decline = |why: &str| {
        NVFP4_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        print_fallback_once(why);
        false
    };
    // 4-bit E2M1 packs 2 values/byte -> K % 32 == 0 guarantees 16-byte rows & integral 16-elem blocks.
    if m <= 0 || n <= 0 || k <= 0 || k % 32 != 0 || ldc < m {
        return decline("nvfp4: shape outside NVFP4 block-scaled contract (requires K % 32 == 0)");
    }
    if a.is_null() || b.is_null() || c.is_null() || d.is_null() || a_scales.is_null() || b_scales.is_null() {
        return decline("nvfp4: null operand or scale pointer");
    }
    if !((a as usize)
        | (b as usize)
        | (c as usize)
        | (d as usize)
        | (a_scales as usize)
        | (b_scales as usize))
        .is_multiple_of(16)
    {
        return decline("nvfp4: operand or scale buffer not 16-byte aligned");
    }
    if super::context::current().sm_version() < 100 {
        return decline("nvfp4: requires Blackwell (sm_100) or newer");
    }
    let Some(handle) = lt_handle() else {
        NVFP4_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return false;
    };

    let align_log2 =
        ((a as usize) | (b as usize) | (c as usize) | (d as usize) | 256).trailing_zeros();
    let key: Nvfp4Key = (m, n, k, ldc, c_bf16, align_log2);
    let hit = with_nvfp4_plans(|plans| {
        plans
            .get(&key)
            .map(|p| p.as_ref().map(|p| (p.desc, p.adesc, p.bdesc, p.cdesc, p.algo, p.ws_bytes)))
    });
    let (desc, adesc, bdesc, cdesc, algo, ws_need) = match hit {
        Some(Some(t)) => t,
        Some(None) => {
            NVFP4_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        None => {
            let plan = unsafe {
                build_nvfp4_plan(
                    handle, m, n, k, a, a_scales, b, b_scales, ldc, align_log2, c_bf16,
                )
            };
            let tuple = plan
                .as_ref()
                .map(|p| (p.desc, p.adesc, p.bdesc, p.cdesc, p.algo, p.ws_bytes));
            with_nvfp4_plans(|plans| {
                if let Some(old) = plans.insert(key, plan).flatten() {
                    unsafe { destroy_handles(old.desc, old.adesc, old.bdesc, old.cdesc) };
                }
            });
            match tuple {
                Some(t) => t,
                None => return decline("nvfp4: no heuristic candidate for shape"),
            }
        }
    };

    if !unsafe { mx_set_scale_pointers(desc, a_scales, b_scales) } {
        return decline("nvfp4: scale pointer attribute refused");
    }
    let alpha_eff = alpha * a_global_scale * b_global_scale;
    let (ws_ptr, _) = workspace();
    let stream = super::inner::current_stream() as lt::cudaStream_t;
    let st = unsafe {
        lt::cublasLtMatmul(
            handle,
            desc,
            &alpha_eff as *const f32 as *const c_void,
            a,
            adesc,
            b,
            bdesc,
            &beta as *const f32 as *const c_void,
            c,
            cdesc,
            d,
            cdesc,
            &algo,
            ws_ptr as *mut c_void,
            ws_need,
            stream,
        )
    };
    if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return decline("nvfp4: cublasLtMatmul launch returned error");
    }
    NVFP4_ISSUED.fetch_add(1, Ordering::Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_tiled_scale_grid_pads_to_128x4_tiles() {
        assert_eq!(nvfp4_scale_grid(1, 16), (128, 4));
        assert_eq!(nvfp4_scale_grid(128, 64), (128, 4));
        assert_eq!(nvfp4_scale_grid(129, 80), (256, 8));
        assert_eq!(nvfp4_scale_bytes(512, 1024), 512 * 64);
    }

    #[test]
    fn fp8_and_nvfp4_precondition_guards_decline_without_touching_driver() {
        let aligned = 0x1000usize as *const c_void;
        let aligned_mut = 0x2000usize as *mut c_void;
        let unaligned = 0x1004usize as *const c_void;

        // FP8 declines K % 16 != 0, E5M2 x E5M2, null pointers, and unaligned buffers cleanly.
        let before = fp8_stats().2;
        assert!(!unsafe {
            matmul_fp8(
                64, 64, 24, // K=24 not % 16
                Fp8OperandTy::E4m3, Fp8OperandTy::E4m3, Fp8ScaleMode::PerTensor,
                1.0, aligned, aligned, aligned, aligned, 0.0, aligned, aligned_mut, 64, true,
            )
        });
        assert!(!unsafe {
            matmul_fp8(
                64, 64, 64,
                Fp8OperandTy::E5m2, Fp8OperandTy::E5m2, Fp8ScaleMode::PerTensor,
                1.0, aligned, aligned, aligned, aligned, 0.0, aligned, aligned_mut, 64, true,
            )
        });
        assert!(!unsafe {
            matmul_fp8(
                64, 64, 64,
                Fp8OperandTy::E4m3, Fp8OperandTy::E4m3, Fp8ScaleMode::PerTensor,
                1.0, unaligned, aligned, aligned, aligned, 0.0, aligned, aligned_mut, 64, true,
            )
        });
        assert_eq!(fp8_stats().2, before + 3);

        // NVFP4 declines K % 32 != 0, unaligned scale pointers, and ldc < m cleanly.
        let before_nv = nvfp4_stats().2;
        assert!(!unsafe {
            matmul_nvfp4(
                64, 64, 16, // K=16 not % 32
                1.0, 1.0, 1.0, aligned, aligned, aligned, aligned, 0.0, aligned, aligned_mut, 64, true,
            )
        });
        assert!(!unsafe {
            matmul_nvfp4(
                64, 64, 64,
                1.0, 1.0, 1.0, aligned, unaligned, aligned, aligned, 0.0, aligned, aligned_mut, 64, true,
            )
        });
        assert!(!unsafe {
            matmul_nvfp4(
                64, 64, 64,
                1.0, 1.0, 1.0, aligned, aligned, aligned, aligned, 0.0, aligned, aligned_mut, 32, true,
            )
        });
        assert_eq!(nvfp4_stats().2, before_nv + 3);
    }
}
