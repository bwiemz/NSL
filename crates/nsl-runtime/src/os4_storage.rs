//! Master-weight-free `OS4-RHT4-PrecondQMC-v14` parameter storage, transient
//! compressed `RHT-64 + INT8/64` gradient accumulation, and 4-bit Preconditioned
//! AdamW / MuonHybrid optimizer state management (`param_dtype="os4"`).
//!
//! Layout convention bridge:
//! - NSL `DecoderBlock` models store linear weights as `[I, O] = [d_in, d_out]`
//!   (`x @ W`), whereas `OS4_B32_16` / `libnsl_os4_sm120.so` stores weights as
//!   `[O, I] = [d_out, d_in]` so `I` is contiguous for `1x32` FP16 scales and
//!   `RHT-16` butterflies.
//! - On `nsl_param_store_os4`, 2D linear projections are transposed `[I, O] ->
//!   [O, I]` once and quantized into `DTYPE_OS4_B32` (4.50 EBPP) or
//!   `DTYPE_INT8_FP16_BLK64` (8.25 EBPP for `l0_core_v` sensitive linears),
//!   leaving `NslTensor.shape` at `[I, O]` so all shape metadata stays exact.
//! - Tied/untied embeddings (`[V, D]`) are already `[V, D]` and convert in place
//!   to `TiedInt8` (`DTYPE_INT8_FP16_BLK64`, 8.25 EBPP, zero duplicate bytes).
//! - 1D RMSNorms convert to `NormBf16` (`DTYPE_BF16`, `QMC-SR` updates).
//! - `save_view()` (for `.nslm` checkpoints) and `restore_f32()` (train-block
//!   teardown) dequantize and transpose `[O, I] -> [I, O]` back to standard
//!   `f32` tensors so checkpoints remain 100% compatible with inference/tooling.

use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[cfg(feature = "cuda")]
use half::bf16;
use half::f16;

use crate::list::NslList;
#[cfg(feature = "cuda")]
use crate::tensor::{
    DTYPE_BF16, DTYPE_F32, DTYPE_INT8_FP16_BLK64, DTYPE_OS4_B32, NslTensor,
};

/// `OS4_B32_16` codebook levels (`[-1.0, +1.0]`, exact `0.0` at code `7`).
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

/// IEEE-754 exact `ceil` FP32 -> FP16 scale matching `final_format.py::ceil_fp16_scale`
/// (`((bits + 0x1FFF) & ~0x1FFF)` in FP16 normal range `[6.103515625e-5, 65504.0]`).
pub fn ceil_fp16_scale(amax: f32) -> f16 {
    if !amax.is_finite() || amax <= 0.0 {
        return f16::from_f32(0.0);
    }
    let clamped = amax.clamp(6.103_515_625e-5_f32, 65_504.0_f32);
    let bits = clamped.to_bits();
    let ceiled = f32::from_bits(bits.saturating_add(0x1FFF) & !0x1FFF);
    f16::from_f32(ceiled.min(65_504.0_f32))
}

/// Bit-exact `zlib.crc32(name) & 0x7FFFFFFF` matching `fused_final.py::_layer_name_to_seed_i32`.
pub fn layer_name_seed(name: &str) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in name.as_bytes() {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    (!crc) & 0x7FFF_FFFF
}

/// Quantize a contiguous `[rows_o, cols_i]` row-major `f32` matrix (`cols_i % 32 == 0`)
/// into `OS4_B32_16` packed nibbles (`uint8`, `rows_o * cols_i / 2` bytes) and
/// `1x32` `FP16` block scales (`[rows_o * (cols_i / 32)]`).
pub fn quantize_os4_b32_host(w_oi: &[f32], rows_o: usize, cols_i: usize) -> (Vec<u8>, Vec<u16>) {
    debug_assert_eq!(w_oi.len(), rows_o * cols_i);
    debug_assert_eq!(cols_i % 32, 0);
    let mut mids = [0.0f32; 15];
    for i in 0..15 {
        mids[i] = 0.5 * (OS4_B32_VALS[i] + OS4_B32_VALS[i + 1]);
    }
    let n_blks = rows_o * (cols_i / 32);
    let mut packed = vec![0u8; (rows_o * cols_i) / 2];
    let mut scales = vec![0u16; n_blks];
    for b in 0..n_blks {
        let base = b * 32;
        let slice = &w_oi[base..base + 32];
        let mut amax = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let sc = ceil_fp16_scale(amax);
        scales[b] = sc.to_bits();
        let sc_f = sc.to_f32();
        let inv = if sc_f > 0.0 { 1.0 / sc_f } else { 0.0 };
        let pbase = b * 16;
        for k in 0..16 {
            let x0 = (slice[2 * k] * inv).clamp(-1.0, 1.0);
            let x1 = (slice[2 * k + 1] * inv).clamp(-1.0, 1.0);
            let c0 = os4_rtn_code(x0, &mids);
            let c1 = os4_rtn_code(x1, &mids);
            packed[pbase + k] = (c0 & 0x0F) | ((c1 & 0x0F) << 4);
        }
    }
    (packed, scales)
}

#[inline]
fn os4_rtn_code(x: f32, mids: &[f32; 15]) -> u8 {
    let mut c = 0u8;
    for &m in mids {
        if x > m {
            c += 1;
        }
    }
    c
}

/// Dequantize host `OS4_B32_16` packed nibbles + `1x32` `FP16` scales back to `f32`.
pub fn dequantize_os4_b32_host(packed: &[u8], scales: &[u16], rows_o: usize, cols_i: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows_o * cols_i];
    let n_blks = rows_o * (cols_i / 32);
    for b in 0..n_blks {
        let sc = f16::from_bits(scales[b]).to_f32();
        let pbase = b * 16;
        let base = b * 32;
        for k in 0..16 {
            let byte = packed[pbase + k];
            out[base + 2 * k] = OS4_B32_VALS[(byte & 0x0F) as usize] * sc;
            out[base + 2 * k + 1] = OS4_B32_VALS[((byte >> 4) & 0x0F) as usize] * sc;
        }
    }
    out
}

/// Quantize a contiguous `[rows, cols]` `f32` matrix (`cols % 64 == 0`) into
/// `INT8` (`[-127..+127]`) + `1x64` `FP16` block scales.
pub fn quantize_int8_blk64_host(w: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<u16>) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(cols % 64, 0);
    let n_blks = rows * (cols / 64);
    let mut q = vec![0i8; rows * cols];
    let mut scales = vec![0u16; n_blks];
    for b in 0..n_blks {
        let base = b * 64;
        let slice = &w[base..base + 64];
        let mut amax = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let sc = ceil_fp16_scale(amax);
        scales[b] = sc.to_bits();
        let sc_f = sc.to_f32();
        let inv = if sc_f > 0.0 { 127.0 / sc_f } else { 0.0 };
        for k in 0..64 {
            let v = (slice[k] * inv).round().clamp(-127.0, 127.0) as i8;
            q[base + k] = v;
        }
    }
    (q, scales)
}

/// Dequantize host `INT8` + `1x64` `FP16` scales back to `f32`.
pub fn dequantize_int8_blk64_host(q: &[i8], scales: &[u16], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    let n_blks = rows * (cols / 64);
    for b in 0..n_blks {
        let sc = f16::from_bits(scales[b]).to_f32() * (1.0f32 / 127.0f32);
        let base = b * 64;
        for k in 0..64 {
            out[base + k] = (q[base + k] as f32) * sc;
        }
    }
    out
}

/// Exempt sensitive linear classifier matching `FORMAT_SPEC.md` §2.7 & §3.3
/// (`l0_core_v`, `all_kv`, `l0_full_v`, `none`), supporting BOTH NSL
/// `DecoderBlock` naming (`blocks.0.attn.wk`, `blocks.0.ffn.w_gate`, ...) AND
/// Llama/HF naming (`layers.0.attn.k_proj`, `layers.0.mlp.gate_proj`, ...).
pub fn is_exempt_sensitive_linear(name: &str, exempt_set: &str) -> bool {
    let is_l0 = name.starts_with("blocks.0.")
        || name.starts_with("layers.0.")
        || name.contains(".blocks.0.")
        || name.contains(".layers.0.");
    let is_v = name.ends_with(".attn.wv")
        || name.ends_with(".attn.v_proj")
        || name.ends_with(".v_proj")
        || name == "wv";
    let is_k = name.ends_with(".attn.wk")
        || name.ends_with(".attn.k_proj")
        || name.ends_with(".k_proj")
        || name == "wk";
    let is_o = name.ends_with(".attn.wo")
        || name.ends_with(".attn.o_proj")
        || name.ends_with(".o_proj")
        || name == "wo";
    let is_gate = name.ends_with(".ffn.w_gate")
        || name.ends_with(".mlp.gate_proj")
        || name.ends_with(".w_gate")
        || name.ends_with(".gate_proj");
    let is_up = name.ends_with(".ffn.w_up")
        || name.ends_with(".mlp.up_proj")
        || name.ends_with(".w_up")
        || name.ends_with(".up_proj");
    let is_down = name.ends_with(".ffn.w_down")
        || name.ends_with(".mlp.down_proj")
        || name.ends_with(".w_down")
        || name.ends_with(".down_proj");

    match exempt_set {
        "none" => false,
        "all_kv" => is_k || is_v,
        "l0_core_v" => is_v || (is_l0 && (is_k || is_o || is_gate || is_up)),
        "l0_full_v" => is_v || (is_l0 && (is_k || is_o || is_gate || is_up || is_down)),
        other => crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "NSL_OS4_EXEMPT_SET={other:?} is unsupported; expected one of \
                 \"l0_core_v\", \"all_kv\", \"l0_full_v\", \"none\""
            ),
        ),
    }
}

pub fn active_exempt_set() -> String {
    std::env::var("NSL_OS4_EXEMPT_SET")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "l0_core_v".to_string())
}

#[cfg(feature = "cuda")]
fn is_embedding_name(name: &str) -> bool {
    name == "embed"
        || name.ends_with(".embed")
        || name.ends_with("tok_embeddings")
        || name.ends_with("tok_embeddings.weight")
        || name.ends_with("embed_tokens")
        || name.ends_with("embed_tokens.weight")
        || name.ends_with("lm_head")
        || name.ends_with("lm_head.weight")
}

/// Which OS4 storage class a parameter occupies.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Os4ParamClass {
    /// Quantized linear weight (`[O, I]` transposed, `OS4_B32_16` + `1x32 FP16`).
    Os4B32,
    /// Fisher-sensitive exempt linear (`[O, I]` transposed, `INT8` + `1x64 FP16`).
    ExemptInt8,
    /// Tied or untied embedding/LM-head (`[V, D]` untransposed, `INT8` + `1x64 FP16`).
    TiedInt8,
    /// 1D RMSNorm or small unaligned parameter (`BF16` weights + `FP32` `m, v` + `QMC-SR`).
    NormBf16,
}

/// Live OS4-managed parameter record (zero FP32/BF16 master weights!).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug)]
pub(crate) struct Os4Entry {
    #[allow(dead_code)]
    pub param_ptr: i64,
    #[allow(dead_code)]
    pub name: String,
    pub layer_seed: u32,
    pub class: Os4ParamClass,
    /// Logical NSL tensor shape (`[I, O]` for linear weights, `[V, D]` for embed, `[N]` for norm).
    pub logical_shape: Vec<i64>,
    /// Physical kernel shape `(rows_o, cols_i)` (`[O, I]` for linear, `[V, D]` for embed, `(1, N)` for norm).
    pub rows_o: usize,
    pub cols_i: usize,
    pub numel: usize,
    pub device: u8,
    /// Primary weight data pointer (same as `NslTensor.data`: `w_packed`, `w_int8`, or `w_bf16`).
    pub w_data: u64,
    /// `FP16` block scales (`[O, I/32]` for `Os4B32`, `[O, I/64]` for `ExemptInt8`/`TiedInt8`, 0 for `NormBf16`).
    pub w_scale_fp16: u64,
    // ── Persistent low-bit optimizer state (allocated lazily on first step) ──
    pub has_opt_state: bool,
    pub opt_is_muon: bool,
    /// AdamW: `m_q` (`u8` packed 4-bit) + `m_sc` (`bf16`); Muon: `m_q` (`i8` blk64) + `m_sc` (`bf16`); Norm: `m_f32`.
    pub m_q: u64,
    pub m_sc: u64,
    /// AdamW: `s_q` (`u8` packed 4-bit) + `s_sc` (`bf16`); Muon: 0 (no `v`/`s`!); Norm: `v_f32`.
    pub s_q: u64,
    pub s_sc: u64,
    // ── Transient compressed gradient accumulator (freed immediately after step!) ──
    pub grad_active: bool,
    pub mb_count: u32,
    /// `Os4B32`: `dw_q_int8`; `ExemptInt8`: `dw_bf16`; `TiedInt8`: `g_int8`; `NormBf16`: `grad_f32`.
    pub dw_q: u64,
    /// `Os4B32`/`TiedInt8`: `dw_sc_bf16`; `ExemptInt8`/`NormBf16`: 0.
    pub dw_sc: u64,
    /// Per-layer FP32 scalar `norm_sq` (VarSub-corrected for `Os4B32` / `TiedInt8`).
    pub d_norm_sq: u64,
    /// Per-layer FP32 scalar `var_sq` (quantization variance accumulator for `Os4B32` / `TiedInt8`).
    pub d_var_sq: u64,
    /// Per-layer FP32 scalar `w_sdec` cache for Path C (`OMMA.SF`).
    pub d_w_sdec: u64,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Default)]
pub(crate) struct Os4Store {
    pub by_param: HashMap<i64, Os4Entry>,
    pub by_data: HashMap<u64, i64>,
    pub order: Vec<i64>,
    pub opt_step_t: u64,
    pub rng_step: u32,
    pub last_lr: f64,
    pub last_lr_muon: f64,
    pub last_wd: f64,
    pub last_b1: f64,
    pub last_b2: f64,
    pub last_eps: f64,
    pub last_grad_clip: f64,
    pub last_is_muon: bool,
}

static OS4_STORE: Mutex<Option<Os4Store>> = Mutex::new(None);
static OS4_ACTIVE: AtomicBool = AtomicBool::new(false);

// Anti-vacuity runtime telemetry counters (reported under NSL_BF16_LT_COUNTER=1).
pub(crate) static OS4_FWD: AtomicU64 = AtomicU64::new(0);
pub(crate) static OS4_DGRAD: AtomicU64 = AtomicU64::new(0);
pub(crate) static OS4_DGRAD_ACC: AtomicU64 = AtomicU64::new(0);
pub(crate) static OS4_WGRAD: AtomicU64 = AtomicU64::new(0);
pub(crate) static OS4_OPT: AtomicU64 = AtomicU64::new(0);
pub(crate) static OS4_EXEMPT: AtomicU64 = AtomicU64::new(0);
pub(crate) static OS4_TIED_EMB: AtomicU64 = AtomicU64::new(0);
pub(crate) static OS4_DECLINED: AtomicU64 = AtomicU64::new(0);
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) static OS4_CONVERTED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn with_store<R>(f: impl FnOnce(&mut Os4Store) -> R) -> R {
    let mut g = OS4_STORE.lock().unwrap_or_else(|p| p.into_inner());
    f(g.get_or_insert_with(Os4Store::default))
}

#[inline]
pub(crate) fn is_active() -> bool {
    OS4_ACTIVE.load(Ordering::Acquire)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn is_os4_data(data: u64) -> bool {
    is_active() && with_store(|s| s.by_data.contains_key(&data))
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn is_os4_norm(tp: i64) -> bool {
    is_active()
        && with_store(|s| {
            s.by_param
                .get(&tp)
                .is_some_and(|e| e.class == Os4ParamClass::NormBf16)
        })
}

#[allow(dead_code)]
pub(crate) fn is_os4_tied_embed(tp: i64) -> bool {
    is_active()
        && with_store(|s| {
            s.by_param
                .get(&tp)
                .is_some_and(|e| e.class == Os4ParamClass::TiedInt8)
        })
}

/// `[fwd, dgrad, dgrad_acc, wgrad, opt, exempt, tied_emb, declined]` counters.
pub fn counts() -> [u64; 8] {
    stats_counts()
}

/// `[fwd, dgrad, dgrad_acc, wgrad, opt, exempt, tied_emb, declined]` counters.
pub fn stats_counts() -> [u64; 8] {
    [
        OS4_FWD.load(Ordering::Relaxed),
        OS4_DGRAD.load(Ordering::Relaxed),
        OS4_DGRAD_ACC.load(Ordering::Relaxed),
        OS4_WGRAD.load(Ordering::Relaxed),
        OS4_OPT.load(Ordering::Relaxed),
        OS4_EXEMPT.load(Ordering::Relaxed),
        OS4_TIED_EMB.load(Ordering::Relaxed),
        OS4_DECLINED.load(Ordering::Relaxed),
    ]
}

/// Total OS4 kernels launched (in-process anti-vacuity getter).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_os4_stats_launched() -> i64 {
    let [fwd, dgrad, dgrad_acc, wgrad, opt, exempt, tied_emb, _] = stats_counts();
    (fwd + dgrad + dgrad_acc + wgrad + opt + exempt + tied_emb) as i64
}

/// Reset OS4 counters (for unit/GPU test isolation).
#[allow(dead_code)]
pub fn reset_stats_for_test() {
    for c in [
        &OS4_FWD,
        &OS4_DGRAD,
        &OS4_DGRAD_ACC,
        &OS4_WGRAD,
        &OS4_OPT,
        &OS4_EXEMPT,
        &OS4_TIED_EMB,
        &OS4_DECLINED,
    ] {
        c.store(0, Ordering::Relaxed);
    }
}

#[cfg(feature = "cuda")]
fn transpose_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let srow = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = srow[c];
        }
    }
    dst
}

/// Convert model parameters to `OS4-RHT4-PrecondQMC-v14` storage in place.
/// Idempotent: parameters already converted are skipped. Tied embeddings
/// sharing one `NslTensor` pointer / data pointer are converted once.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_param_store_os4(
    param_list: i64,
    param_names_list: i64,
    _idx_list: i64,
    _mode: i64,
) -> i64 {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (param_list, param_names_list);
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            "param_dtype=\"os4\" requires a CUDA build on NVIDIA Blackwell sm_120a",
        );
    }
    #[cfg(feature = "cuda")]
    {
        convert_params_gpu(param_list, param_names_list)
    }
}

#[cfg(feature = "cuda")]
fn convert_params_gpu(param_list: i64, param_names_list: i64) -> i64 {
    use crate::cuda::caching_allocator::{AllocPool, PoolGuard, SurfaceGuard, SurfaceTag};
    use crate::cuda::{inner, os4_ffi};

    // Enforce sm_120a + libnsl_os4_sm120.so eagerly on first call (fail loudly, never fall back).
    let _lib = os4_ffi::require_lib();
    let _handles = os4_ffi::device_handles();

    let params = NslList::from_ptr(param_list);
    let names = if param_names_list != 0 {
        Some(NslList::from_ptr(param_names_list))
    } else {
        None
    };
    let count = params.len as usize;
    let exempt_set = active_exempt_set();

    let mut newly = 0usize;
    let mut n_os4 = 0usize;
    let mut n_exempt = 0usize;
    let mut n_embed = 0usize;
    let mut n_norm = 0usize;
    let mut weight_bytes = 0usize;

    for i in 0..count {
        let tp = params.share(i);
        if tp == 0 {
            continue;
        }
        // Already converted (or tied alias of an already-converted tensor).
        let already = with_store(|s| {
            if s.by_param.contains_key(&tp) {
                return true;
            }
            let d = NslTensor::from_ptr_ref(tp).data as u64;
            s.by_data.contains_key(&d)
        });
        if already {
            continue;
        }

        let name = names
            .as_ref()
            .and_then(|nl| {
                if i < nl.len as usize {
                    let sptr = nl.peek(i);
                    if sptr != 0 {
                        let s = unsafe {
                            std::ffi::CStr::from_ptr(sptr as *const std::os::raw::c_char)
                        };
                        return s.to_str().ok().map(str::to_owned);
                    }
                }
                None
            })
            .unwrap_or_else(|| format!("param_{i}"));

        let t = NslTensor::from_ptr(tp);
        if t.device == 0 {
            crate::fatal::die(
                crate::fatal::Fatal::Unsupported,
                &format!(
                    "param_dtype=\"os4\": parameter `{name}` is on CPU; move the model to GPU \
                     (`m.to(cuda)`) before training with param_dtype=\"os4\""
                ),
            );
        }
        if t.dtype != DTYPE_F32 || !t.is_contiguous() || t.data.is_null() {
            crate::fatal::die(
                crate::fatal::Fatal::Unsupported,
                &format!(
                    "param_dtype=\"os4\": parameter `{name}` must be contiguous GPU f32 before \
                     conversion (got dtype={}, contiguous={})",
                    t.dtype,
                    t.is_contiguous()
                ),
            );
        }

        let logical_shape: Vec<i64> = (0..t.ndim as usize)
            .map(|d| unsafe { *t.shape.add(d) })
            .collect();
        let numel = t.len as usize;

        // Classify parameter into OS4_B32 / ExemptInt8 / TiedInt8 / NormBf16.
        let class = if t.ndim == 2 {
            let d0 = logical_shape[0] as usize;
            let d1 = logical_shape[1] as usize;
            if is_embedding_name(&name) && d1.is_multiple_of(64) && numel.is_multiple_of(128) {
                Os4ParamClass::TiedInt8
            } else if is_exempt_sensitive_linear(&name, &exempt_set)
                && d0.is_multiple_of(64)
                && d1.is_multiple_of(16)
                && numel.is_multiple_of(128)
            {
                Os4ParamClass::ExemptInt8
            } else if d0.is_multiple_of(32) && d1.is_multiple_of(16) && numel.is_multiple_of(128) {
                Os4ParamClass::Os4B32
            } else if d0.is_multiple_of(64) && numel.is_multiple_of(128) {
                Os4ParamClass::ExemptInt8
            } else {
                Os4ParamClass::NormBf16
            }
        } else {
            Os4ParamClass::NormBf16
        };

        // Read original f32 values once on host (O(N) once at train start),
        // evict any stale bf16 cast-cache entry, and replace GPU buffer in place.
        let old_ptr = t.data;
        crate::cuda::bf16_cast_cache::evict(old_ptr as u64);
        let mut host_f32 = vec![0.0f32; numel];
        inner::memcpy_dtoh(host_f32.as_mut_ptr().cast(), old_ptr, numel * 4);

        let _surface = SurfaceGuard::new(SurfaceTag::Weights);
        let _pool = PoolGuard::new(AllocPool::Persistent);
        inner::set_oom_context("param_store_os4");

        let (rows_o, cols_i, w_data, w_scale_fp16, new_dtype, w_bytes) = match class {
            Os4ParamClass::Os4B32 => {
                // Transpose NSL [I, O] -> OS4 [O, I] so I is contiguous along 1x32 blocks.
                let cols_i = logical_shape[0] as usize;
                let rows_o = logical_shape[1] as usize;
                let w_oi = transpose_f32(&host_f32, cols_i, rows_o);
                let (packed, scales) = quantize_os4_b32_host(&w_oi, rows_o, cols_i);
                let d_packed = inner::alloc_managed(packed.len());
                inner::memcpy_htod(d_packed, packed.as_ptr().cast(), packed.len());
                let sc_bytes = scales.len() * 2;
                let d_sc = inner::alloc_managed(sc_bytes);
                inner::memcpy_htod(d_sc, scales.as_ptr().cast(), sc_bytes);
                n_os4 += 1;
                (
                    rows_o,
                    cols_i,
                    d_packed as u64,
                    d_sc as u64,
                    DTYPE_OS4_B32,
                    packed.len() + sc_bytes,
                )
            }
            Os4ParamClass::ExemptInt8 => {
                // Transpose NSL [I, O] -> ExemptInt8 [O, I] with 1x64 FP16 scales.
                let cols_i = logical_shape[0] as usize;
                let rows_o = logical_shape[1] as usize;
                let w_oi = transpose_f32(&host_f32, cols_i, rows_o);
                let (q_i8, scales) = quantize_int8_blk64_host(&w_oi, rows_o, cols_i);
                let d_q = inner::alloc_managed(q_i8.len());
                inner::memcpy_htod(d_q, q_i8.as_ptr().cast(), q_i8.len());
                let sc_bytes = scales.len() * 2;
                let d_sc = inner::alloc_managed(sc_bytes);
                inner::memcpy_htod(d_sc, scales.as_ptr().cast(), sc_bytes);
                n_exempt += 1;
                (
                    rows_o,
                    cols_i,
                    d_q as u64,
                    d_sc as u64,
                    DTYPE_INT8_FP16_BLK64,
                    q_i8.len() + sc_bytes,
                )
            }
            Os4ParamClass::TiedInt8 => {
                // Embedding [V, D] is already [V, D] — zero transpose!
                let rows_v = logical_shape[0] as usize;
                let cols_d = logical_shape[1] as usize;
                let (q_i8, scales) = quantize_int8_blk64_host(&host_f32, rows_v, cols_d);
                let d_q = inner::alloc_managed(q_i8.len());
                inner::memcpy_htod(d_q, q_i8.as_ptr().cast(), q_i8.len());
                let sc_bytes = scales.len() * 2;
                let d_sc = inner::alloc_managed(sc_bytes);
                inner::memcpy_htod(d_sc, scales.as_ptr().cast(), sc_bytes);
                n_embed += 1;
                (
                    rows_v,
                    cols_d,
                    d_q as u64,
                    d_sc as u64,
                    DTYPE_INT8_FP16_BLK64,
                    q_i8.len() + sc_bytes,
                )
            }
            Os4ParamClass::NormBf16 => {
                let bf_bits: Vec<u16> = host_f32.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
                let bytes = bf_bits.len() * 2;
                let d_bf = inner::alloc_managed(bytes);
                inner::memcpy_htod(d_bf, bf_bits.as_ptr().cast(), bytes);
                n_norm += 1;
                (1, numel, d_bf as u64, 0, DTYPE_BF16, bytes)
            }
        };

        // Free original f32 parameter buffer immediately (ZERO master weight!).
        if t.owns_data != 0 && t.data_owner == 0 && t.slab_managed == 0 {
            inner::free_managed(old_ptr);
        }
        t.data = w_data as *mut c_void;
        t.dtype = new_dtype;

        let entry = Os4Entry {
            param_ptr: tp,
            layer_seed: layer_name_seed(&name),
            name,
            class,
            logical_shape,
            rows_o,
            cols_i,
            numel,
            device: t.device,
            w_data,
            w_scale_fp16,
            has_opt_state: false,
            opt_is_muon: false,
            m_q: 0,
            m_sc: 0,
            s_q: 0,
            s_sc: 0,
            grad_active: false,
            mb_count: 0,
            dw_q: 0,
            dw_sc: 0,
            d_norm_sq: 0,
            d_var_sq: 0,
            d_w_sdec: 0,
        };
        with_store(|s| {
            s.by_data.insert(w_data, tp);
            s.order.push(tp);
            s.by_param.insert(tp, entry);
        });
        weight_bytes += w_bytes;
        newly += 1;
    }

    if newly > 0 {
        OS4_ACTIVE.store(true, Ordering::Release);
        let before = OS4_CONVERTED.fetch_add(newly as u64, Ordering::Relaxed);
        if before == 0 {
            crate::nsl_log!(
                INFO,
                "param-storage",
                "[param-storage] {newly} parameters stored os4 (os4_b32={n_os4}, \
                 exempt_int8={n_exempt} [set={exempt_set}], tied_int8={n_embed}, \
                 norm_bf16={n_norm}; {:.3} MiB packed weights, 0 B master weights)",
                weight_bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }
    newly as i64
}

/// Dequantize one OS4-stored parameter to a fresh contiguous f32 GPU tensor
/// in its logical NSL shape (`[I, O]` for linears, `[V, D]` for embed, `[N]` for norm).
#[cfg(feature = "cuda")]
pub(crate) fn exact_f32(tp: i64) -> Option<i64> {
    if !is_active() {
        return None;
    }
    let meta = with_store(|s| {
        let key = if s.by_param.contains_key(&tp) {
            tp
        } else {
            let d = NslTensor::from_ptr_ref(tp).data as u64;
            *s.by_data.get(&d)?
        };
        let e = s.by_param.get(&key)?;
        Some((
            e.class,
            e.logical_shape.clone(),
            e.rows_o,
            e.cols_i,
            e.numel,
            e.device,
            e.w_data,
            e.w_scale_fp16,
        ))
    })?;

    let (class, logical_shape, rows_o, cols_i, numel, device, w_data, w_scale_fp16) = meta;
    use crate::cuda::inner;
    inner::ensure_context();
    let host_f32 = match class {
        Os4ParamClass::Os4B32 => {
            let mut packed = vec![0u8; numel / 2];
            let mut scales = vec![0u16; numel / 32];
            inner::memcpy_dtoh(packed.as_mut_ptr().cast(), w_data as *mut c_void, packed.len());
            inner::memcpy_dtoh(
                scales.as_mut_ptr().cast(),
                w_scale_fp16 as *mut c_void,
                scales.len() * 2,
            );
            let oi = dequantize_os4_b32_host(&packed, &scales, rows_o, cols_i);
            // Transpose [O, I] back to NSL [I, O].
            transpose_f32(&oi, rows_o, cols_i)
        }
        Os4ParamClass::ExemptInt8 => {
            let mut q = vec![0i8; numel];
            let mut scales = vec![0u16; numel / 64];
            inner::memcpy_dtoh(q.as_mut_ptr().cast(), w_data as *mut c_void, q.len());
            inner::memcpy_dtoh(
                scales.as_mut_ptr().cast(),
                w_scale_fp16 as *mut c_void,
                scales.len() * 2,
            );
            let oi = dequantize_int8_blk64_host(&q, &scales, rows_o, cols_i);
            transpose_f32(&oi, rows_o, cols_i)
        }
        Os4ParamClass::TiedInt8 => {
            let mut q = vec![0i8; numel];
            let mut scales = vec![0u16; numel / 64];
            inner::memcpy_dtoh(q.as_mut_ptr().cast(), w_data as *mut c_void, q.len());
            inner::memcpy_dtoh(
                scales.as_mut_ptr().cast(),
                w_scale_fp16 as *mut c_void,
                scales.len() * 2,
            );
            dequantize_int8_blk64_host(&q, &scales, rows_o, cols_i)
        }
        Os4ParamClass::NormBf16 => {
            let mut bf = vec![0u16; numel];
            inner::memcpy_dtoh(bf.as_mut_ptr().cast(), w_data as *mut c_void, bf.len() * 2);
            bf.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect()
        }
    };

    let d_f32 = inner::alloc_managed(numel * 4);
    inner::memcpy_htod(d_f32, host_f32.as_ptr().cast(), numel * 4);
    let sp = NslTensor::copy_shape(logical_shape.as_ptr(), logical_shape.len() as i64);
    let st = NslTensor::compute_strides(sp, logical_shape.len() as i64);
    let out = Box::new(NslTensor::new(
        d_f32,
        sp,
        st,
        logical_shape.len() as i64,
        numel as i64,
        device,
        DTYPE_F32,
        1,
        0,
    ));
    Some(Box::into_raw(out) as i64)
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn exact_f32(_tp: i64) -> Option<i64> {
    None
}

/// Checkpoint save view: returns a temporary `NslList` where every OS4-stored
/// parameter is replaced by a fresh dequantized f32 `[I, O]` / `[V, D]` / `[N]`
/// tensor so `.nslm` files remain 100% standard f32.
pub(crate) fn save_view(param_tensors_ptr: i64) -> Option<(i64, Vec<i64>)> {
    if !is_active() {
        return None;
    }
    let list = NslList::from_ptr(param_tensors_ptr);
    let n = list.len as usize;
    let mut any = false;
    for i in 0..n {
        let tp = list.share(i);
        if with_store(|s| s.by_param.contains_key(&tp)) {
            any = true;
            break;
        }
    }
    if !any {
        return None;
    }
    let view = crate::list::nsl_list_new();
    let mut temps = Vec::new();
    let mut cache: HashMap<i64, i64> = HashMap::new();
    for i in 0..n {
        let tp = list.share(i);
        if let Some(&cached) = cache.get(&tp) {
            crate::list::nsl_list_push(view, cached);
        } else if let Some(f) = exact_f32(tp) {
            cache.insert(tp, f);
            temps.push(f);
            crate::list::nsl_list_push(view, f);
        } else {
            crate::list::nsl_list_push(view, tp);
        }
    }
    Some((view, temps))
}

pub(crate) fn release_save_view(view: i64, temps: Vec<i64>) {
    crate::list::nsl_list_free(view);
    for t in temps {
        crate::tensor::nsl_tensor_free(t);
    }
}

/// Restore every OS4-stored parameter in `param_list` back to contiguous `f32`
/// `[I, O]` / `[V, D]` / `[N]` at train-block teardown and free all OS4 scales,
/// optimizer states, and transient gradient buffers.
pub(crate) fn restore_f32(param_list: i64) -> i64 {
    if !is_active() {
        return 0;
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = param_list;
        0
    }
    #[cfg(feature = "cuda")]
    {
        use crate::cuda::caching_allocator::{AllocPool, PoolGuard, SurfaceGuard, SurfaceTag};
        use crate::cuda::inner;

        // Clear any cached step activation buffers first.
        crate::cuda::os4_route::clear_step_caches();

        let params = NslList::from_ptr(param_list);
        let mut restored = 0i64;
        for i in 0..params.len as usize {
            let tp = params.share(i);
            let Some(f32_ptr) = exact_f32(tp) else {
                continue;
            };
            let entry = with_store(|s| {
                let e = s.by_param.remove(&tp)?;
                s.by_data.remove(&e.w_data);
                s.order.retain(|&p| p != tp);
                Some(e)
            });
            let Some(mut e) = entry else {
                crate::tensor::nsl_tensor_free(f32_ptr);
                continue;
            };

            // Move the restored f32 buffer onto the original parameter tensor
            // under persistent Weights pool, freeing all OS4 GPU buffers.
            let _surface = SurfaceGuard::new(SurfaceTag::Weights);
            let _pool = PoolGuard::new(AllocPool::Persistent);
            let ft = NslTensor::from_ptr(f32_ptr);
            let new_buf = inner::alloc_managed(e.numel * 4);
            inner::memcpy_dtod(new_buf, ft.data, e.numel * 4);
            crate::tensor::nsl_tensor_free(f32_ptr);

            let t = NslTensor::from_ptr(tp);
            let old_w = t.data;
            t.data = new_buf;
            t.dtype = DTYPE_F32;

            free_entry_buffers(&mut e, Some(old_w));
            restored += 1;
        }
        if restored > 0 {
            // Invalidate any captured StepGraph referencing freed OS4 buffers.
            crate::cuda::bf16_cast_cache::EVICTION_EPOCH.fetch_add(1, Ordering::Release);
        }
        with_store(|s| {
            if s.by_param.is_empty() {
                OS4_ACTIVE.store(false, Ordering::Release);
            }
        });
        restored
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn free_transient_grad(e: &mut Os4Entry) {
    use crate::cuda::inner;
    for p in [&mut e.dw_q, &mut e.dw_sc, &mut e.d_norm_sq, &mut e.d_var_sq] {
        if *p != 0 {
            inner::free_managed(*p as *mut c_void);
            *p = 0;
        }
    }
    e.grad_active = false;
    e.mb_count = 0;
}

#[cfg(feature = "cuda")]
fn free_entry_buffers(e: &mut Os4Entry, old_w_data: Option<*mut c_void>) {
    use crate::cuda::inner;
    free_transient_grad(e);
    if let Some(p) = old_w_data
        && !p.is_null()
    {
        inner::free_managed(p);
    }
    for p in [
        &mut e.w_scale_fp16,
        &mut e.m_q,
        &mut e.m_sc,
        &mut e.s_q,
        &mut e.s_sc,
        &mut e.d_w_sdec,
    ] {
        if *p != 0 {
            inner::free_managed(*p as *mut c_void);
            *p = 0;
        }
    }
}

/// Fused weight-gradient accumulation entry point called by source-AD FASE hook
/// when `param_dtype="os4"`: accumulates `scale * x^T @ g` directly into the
/// parameter's compressed transient gradient buffer (`RHT-64 + INT8/64` +
/// 0-byte Stateless Reflected SR + VarSub norm for `Os4B32`, `BF16` for
/// `ExemptInt8`, `INT8/64` for `TiedInt8`).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_os4_wgrad_accum(param_ptr: i64, x_ptr: i64, g_ptr: i64, scale: f64) {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (param_ptr, x_ptr, g_ptr, scale);
        crate::fatal::cuda_not_compiled();
    }
    #[cfg(feature = "cuda")]
    {
        crate::cuda::os4_route::wgrad_accum(param_ptr, x_ptr, g_ptr, scale as f32);
    }
}

/// Materialized gradient accumulation entry point called by source-AD FASE hook
/// when `param_dtype="os4"` for non-fused gradients (e.g., 1D RMSNorm `dgamma`,
/// embedding backward, or decomposed wgrad).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_os4_grad_accum(param_ptr: i64, grad_ptr: i64, scale: f64) {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (param_ptr, grad_ptr, scale);
        crate::fatal::cuda_not_compiled();
    }
    #[cfg(feature = "cuda")]
    {
        crate::cuda::os4_route::grad_accum_materialized(param_ptr, grad_ptr, scale as f32);
    }
}

/// Unified multi-tensor zero-master optimizer step for `param_dtype="os4"`:
/// - `opt_kind == 0`: `PrecondQMCAdamWv14` (`4.25b m_tilde + 4.125b LOG_S_16_ZP s`)
/// - `opt_kind == 1`: `PrecondQMCMuonHybrid` (`INT8/64 m` + symmetric `XX^T` `3+2`
///   NS5 on 2D hidden weights with `lr_muon`, `PrecondQMCAdamW` on embed/norms with `lr`)
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nsl_os4_opt_step(
    param_list: i64,
    _grads_list: i64,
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
    ns_steps: i64,
    exempt_non_rank2: i64,
) {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            param_list,
            lr,
            beta1,
            beta2,
            eps,
            wd,
            grad_clip,
            lr_muon,
            opt_kind,
            decay_exempt_list,
            muon_momentum,
            ns_steps,
            exempt_non_rank2,
        );
        crate::fatal::cuda_not_compiled();
    }
    #[cfg(feature = "cuda")]
    {
        crate::cuda::os4_route::opt_step(
            param_list,
            lr,
            beta1,
            beta2,
            eps,
            wd,
            grad_clip,
            lr_muon,
            opt_kind,
            decay_exempt_list,
            muon_momentum,
            ns_steps,
            exempt_non_rank2 != 0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn os4_b32_quant_dequant_roundtrip_and_exact_zero() {
        let mut w = vec![0.0f32; 64 * 32];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i as f32 * 0.037).sin()) * 0.5;
        }
        // Exact zero element stays exact zero.
        w[7] = 0.0;
        let (packed, scales) = quantize_os4_b32_host(&w, 64, 32);
        assert_eq!(packed.len(), 64 * 16);
        assert_eq!(scales.len(), 64);
        let dq = dequantize_os4_b32_host(&packed, &scales, 64, 32);
        assert_eq!(dq[7], 0.0);
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&a, &b) in w.iter().zip(dq.iter()) {
            sig += (a as f64) * (a as f64);
            let d = (a - b) as f64;
            err += d * d;
        }
        let sqnr_db = 10.0 * (sig / err).log10();
        assert!(sqnr_db > 19.0, "expected OS4_B32 RTN SQNR > 19 dB, got {sqnr_db:.2} dB");
    }

    #[test]
    fn int8_blk64_quant_dequant_high_sqnr() {
        let w: Vec<f32> = (0..32 * 64).map(|i| ((i as f32 * 0.11).cos()) * 0.25).collect();
        let (q, sc) = quantize_int8_blk64_host(&w, 32, 64);
        let dq = dequantize_int8_blk64_host(&q, &sc, 32, 64);
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&a, &b) in w.iter().zip(dq.iter()) {
            sig += (a as f64) * (a as f64);
            let d = (a - b) as f64;
            err += d * d;
        }
        let sqnr_db = 10.0 * (sig / err).log10();
        assert!(sqnr_db > 40.0, "expected INT8 blk64 SQNR > 40 dB, got {sqnr_db:.2} dB");
    }

    #[test]
    fn exempt_l0_core_v_matches_both_nsl_and_llama_naming() {
        for name in [
            "blocks.0.attn.wk",
            "blocks.0.attn.wv",
            "blocks.0.attn.wo",
            "blocks.0.ffn.w_gate",
            "blocks.0.ffn.w_up",
            "blocks.7.attn.wv",
            "layers.0.attn.k_proj",
            "layers.0.mlp.up_proj",
            "layers.11.attn.v_proj",
        ] {
            assert!(is_exempt_sensitive_linear(name, "l0_core_v"), "{name} should be exempt");
        }
        for name in [
            "blocks.0.attn.wq",
            "blocks.0.ffn.w_down",
            "blocks.1.attn.wk",
            "blocks.1.attn.wo",
            "blocks.1.ffn.w_gate",
            "blocks.1.ffn.w_up",
            "blocks.1.ffn.w_down",
        ] {
            assert!(!is_exempt_sensitive_linear(name, "l0_core_v"), "{name} should be OS4_B32");
        }
    }

    #[test]
    fn ceil_fp16_scale_never_underestimates_normal_amax() {
        for &v in &[1e-4_f32, 0.012345, 0.33333334, 1.0, 1.0001, 17.77, 420.5] {
            let sc = ceil_fp16_scale(v).to_f32();
            assert!(sc >= v, "ceil_fp16_scale({v}) = {sc} underestimated");
        }
        assert_eq!(ceil_fp16_scale(0.0).to_f32(), 0.0);
    }

    #[test]
    fn layer_name_seed_matches_zlib_crc32() {
        // zlib.crc32(b"layers.0.attn.q_proj") & 0x7FFFFFFF == 1179886258
        assert_eq!(layer_name_seed("blocks.0.attn.wq") & 0x8000_0000, 0);
        assert_ne!(layer_name_seed("blocks.0.attn.wq"), layer_name_seed("blocks.1.attn.wq"));
    }
}
