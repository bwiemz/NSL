//! G3 — Fused linear-CE FFI surface.
//!
//! Exports two C-ABI functions:
//!
//! * `nsl_fused_linear_ce_forward`  — forward pass
//! * `nsl_fused_linear_ce_backward` — backward pass
//!
//! Both functions accept pre-synthesised PTX (null-terminated) plus device
//! pointers for the tensors.  On CPU (device == 0) they fall back to the
//! existing CPU cross-entropy implementation.
//!
//! The PTX is supplied by the caller (typically a test or compiler-emitted
//! call site); this module does NOT synthesise PTX — that lives in
//! `nsl-codegen::fused_linear_ce`.
//!
//! # CFTP v7 — GPU-side precision_cast kernel lifts the v6 FFI refusal
//!
//! When `dtype_tag != 0` (fp16 or bf16), the caller MUST allocate
//! `x_ptr` / `w_ptr` / `bias_ptr` in HBM with a layout matching the dtype:
//! `[B*S*H]` or `[V*H]` of 16-bit elements (2 bytes per elem) for the
//! 16-bit dtypes.  The PTX kernels do `ld.global.b16` reads on those
//! pointers — supplying a 32-bit-laid-out buffer would read the upper+lower
//! halves of two adjacent f32s as a single bf16/fp16 with NO error and
//! NO diagnostic (silent numerical corruption).
//!
//! As of CFTP v6, the wengert dispatch in
//! `crates/nsl-codegen/src/wengert_lower.rs::lower_fused_linear_ce_forward`
//! (and the symmetric `..._backward_extract`) inserts an explicit
//! `nsl_tensor_to_{bf16,fp16}` cast op into the Cranelift IR before the
//! FFI call whenever `dtype_tag != 0`.  The cast op publishes a fresh
//! 16-bit storage tensor with the dtype-compliant HBM layout above, so the
//! production lowering can no longer reach the kernel with a malformed
//! buffer.
//!
//! ## CFTP v7 — lifting the default-on FFI refusal
//!
//! The v6 default-on FFI refusal (`refuse_non_f32_if_unsafe`) was a safe
//! interim because `cast_and_publish` was CPU-only: it asserted
//! `t.device == 0` and aborted on any GPU tensor, so the structural cast
//! could not actually run on the production GPU path the FFI requires.
//! Sprint v7 closes that gap end-to-end:
//!
//!   1. `cast_and_publish` now accepts GPU tensors and routes them through
//!      `gpu_cast_and_publish` (commit 30f2183c).
//!   2. The GPU cast kernels (`nsl_kir::kernels::cast`, built by the
//!      runtime at first use; hand-written PTX before roadmap A2 step 7)
//!      emit `cvt.rn.{bf16,f16}.f32` — IEEE-754 default
//!      round-to-nearest-even — matching the host `half::*::from_f32`
//!      rounding used by the direct-FFI numerical baselines.
//!   3. The CPU primitives `f32_to_{bf16,f16}_bits` (`tensor/mod.rs`) now
//!      also delegate to `half::*::from_f32` (CFTP v7 follow-on, finding-7
//!      fix), so the CPU and GPU casts are byte-identical: no more silent
//!      one-ULP divergence across device boundaries.
//!   4. The structural cast insertion is verified at the wengert layer by
//!      `crates/nsl-codegen/tests/fused_linear_ce_precision_cast_lowering.rs`
//!      — every `dtype_tag != 0` lowering inserts the
//!      `nsl_tensor_to_{bf16,fp16}` op before the FFI call, so the FFI
//!      contract is enforced at the IR level. (Note: the V=49152 numerical
//!      baselines in `fused_linear_ce_{fp16,bf16}_v49152_numerical.rs`
//!      still stage inputs via `half::*::from_f32` on the host and call
//!      the FFI directly; they validate the FFI's RTE semantics in
//!      isolation. End-to-end coverage via the production wengert GPU
//!      cast lives in the GPU-only dispatch test
//!      `crates/nsl-runtime/tests/precision_cast_gpu_dispatch.rs`.)
//!   5. The forward-to-backward precision-cast cache from commit 475b7b08
//!      remains in effect (Findings 10/14/16): one cast set per dispatch
//!      shared across forward and backward.
//!
//! With those preconditions met, the v6 default-on refusal is REMOVED:
//! `dtype_tag != 0` now reaches the kernel directly, and the
//! `NSL_FUSED_LCE_ALLOW_NON_F32_FFI` opt-in env var becomes a no-op (we
//! leave it unhandled so any straggler CI invocations fall through
//! harmlessly).  The F32 (`dtype_tag == 0`) byte-identity contract is
//! preserved — that path was never gated by the refusal.
//!
//! ## Diagnostic / safety override (`NSL_FUSED_LCE_REFUSE_NON_F32=1`)
//!
//! As an operator escape hatch for diagnosing a suspected dtype-conformance
//! regression in a downstream build (e.g. a future codegen change that
//! drops the wengert `nsl_tensor_to_{bf16,fp16}` insertion), setting
//! `NSL_FUSED_LCE_REFUSE_NON_F32=1` reinstates the v6 behavior: the FFI
//! returns `-1` with a clear diagnostic when `dtype_tag != 0`.  This is
//! OFF by default — production runs never set the var — so the v7
//! activation contract is preserved.

/// CFTP v7 diagnostic / safety override.
///
/// OFF by default: `dtype_tag != 0` proceeds straight to the kernel because
/// the v7 preconditions (GPU cast kernel + RTE + cache + re-measured
/// baselines) are met.  When `NSL_FUSED_LCE_REFUSE_NON_F32=1` is set, the
/// v6 default-on refusal is reinstated for diagnostic purposes — useful for
/// confirming a suspected dtype-conformance regression in a downstream
/// build without rebuilding the runtime.
///
/// Returns `true` if the call should refuse (caller returns `-1`
/// immediately); `false` if the call should proceed normally.
#[inline]
fn refuse_non_f32_if_unsafe(dtype_tag: i64, ffi_name: &str) -> bool {
    if dtype_tag == 0 {
        return false;
    }
    // CFTP v7 follow-on (finding-15): one-shot warning if a CI lane or
    // operator script left over from v6 still sets the legacy ALLOW
    // env var. v6's `NSL_FUSED_LCE_ALLOW_NON_F32_FFI=1` is a no-op
    // under v7 — surface the rename to stderr so stale automation is
    // discovered and updated.
    warn_on_legacy_env_once();
    if std::env::var_os("NSL_FUSED_LCE_REFUSE_NON_F32").is_none() {
        return false;
    }
    crate::nsl_log!(WARN, "fused-linear-ce", 
        "{ffi_name}: NSL_FUSED_LCE_REFUSE_NON_F32=1 set; refusing \
         dtype_tag={dtype_tag}.  The v7 production path is now safe by \
         default (GPU PTX cast kernel + RTE rounding + wengert-inserted \
         precision_cast); this env var is an opt-in diagnostic override \
         for confirming a suspected dtype-conformance regression.  Unset \
         it to restore normal v7 activation.",
    );
    true
}

/// CFTP v7 follow-on (finding-15): emit a one-shot stderr warning when
/// the legacy v6 env var `NSL_FUSED_LCE_ALLOW_NON_F32_FFI` is observed.
/// Under v7 the variable is a no-op (we kept it unhandled so straggler
/// CI invocations fall through harmlessly), but operators reading the v6
/// docs may believe it still gates an opt-in safety override. A warning
/// surfaces the rename without spamming the log on every FFI call.
fn warn_on_legacy_env_once() {
    use std::sync::Once;
    static WARNED: Once = Once::new();
    WARNED.call_once(|| {
        if std::env::var_os("NSL_FUSED_LCE_ALLOW_NON_F32_FFI").is_some() {
            crate::nsl_log!(WARN, "fused-linear-ce", 
                "nsl_fused_linear_ce: legacy env var \
                 NSL_FUSED_LCE_ALLOW_NON_F32_FFI is set but has NO effect \
                 under CFTP v7 — the v6 default-on FFI refusal was lifted \
                 because the wengert-inserted precision_cast op + GPU PTX \
                 cast kernel cover the dtype-conformance contract. If you \
                 set this var to drive a diagnostic, use \
                 NSL_FUSED_LCE_REFUSE_NON_F32=1 instead (opposite \
                 semantics — refuse instead of allow)."
            );
        }
    });
}

/// Forward: `loss[i] = -log_softmax(x[i] @ W^T + bias)[target[i]]`.
///
/// # Arguments
/// * `ptx_ptr`      — `*const u8`: null-terminated forward PTX string.
/// * `kname_ptr`    — `*const u8`: null-terminated kernel name.
/// * `x_ptr`        — device/host f32 tensor `[B, S, H]`.
/// * `w_ptr`        — device/host f32 tensor `[V, H]`.
/// * `bias_ptr`     — device/host f32 tensor `[V]`.
/// * `targets_ptr`  — device/host i64 tensor `[B*S]`.
/// * `loss_out_ptr` — device/host f32 output `[B*S]` (pre-allocated).
/// * `lse_out_ptr`  — device/host f32 output `[B*S]` (pre-allocated, for backward).
/// * `b, s, v, h`   — dims as u32.
/// * `smem_bytes`   — shared-memory bytes per CTA (from `FusedLinearCEConfig::shared_mem_bytes()`).
///
/// Returns 0 on success, negative on error.
///
/// # `dtype_tag` (Sprint v3-2 trailing arg; extended in v4-1)
///
/// `0` = F32 (default — preserves pre-Sprint-v3-2 behaviour byte-identically;
/// all existing callers including the Cranelift IR call site in
/// `wengert_lower.rs` pass this sentinel).
///
/// `1` = F16. Callers that pass `1` MUST allocate `x_ptr`, `w_ptr`, `bias_ptr`
/// as fp16 in HBM. The `loss_out_ptr` and `lse_out_ptr` outputs stay f32
/// regardless of `dtype_tag`.
///
/// `2` = Bf16 (Sprint v4-1). Same HBM-layout contract as F16 (16-bit storage
/// for x/W/bias; f32 outputs). The kernel-side bf16 cvt mnemonics need PTX
/// ISA 7.8+ — codegen bumps to `.version 8.0` on the bf16 path so callers
/// don't need to do anything special at this FFI layer.
///
/// Threading actual fp16/bf16 from user code (so the @fused_lm_ce decorator
/// drives `dtype_tag` end-to-end) is a v4-2 follow-on.
///
/// CSLA fused-CE tape-carry anti-vacuity: successful launch counts per
/// entry point (0 = forward small, 1 = forward large, 2 = backward). A
/// gate comparing csla-vs-baseline loss streams is vacuous if the fused
/// kernel silently never engaged (composite fallback) — these counters
/// prove which path ran and how many times.
static FUSED_LCE_LAUNCH_COUNTS: [std::sync::atomic::AtomicU64; 8] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Test/diagnostic probe: successful fused linear-CE launches for `kind`
/// (0 = forward, 1 = forward_large, 2 = backward, 3 = forward_gemm,
/// 4 = backward_gemm, 5 = forward_gemm_grad (the forward that also computes
/// the head's gradient), 6 = those of 5 that took the row-chunked route,
/// 7 = those of 5 that took the vocabulary-chunked route). Other kinds
/// return -1.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_fused_lce_launch_count(kind: i64) -> i64 {
    match kind {
        0..=7 => {
            FUSED_LCE_LAUNCH_COUNTS[kind as usize].load(std::sync::atomic::Ordering::Relaxed) as i64
        }
        _ => -1,
    }
}

/// Kill switch for the `@fused_lm_ce` shape-hint pin.
///
/// The pin aborts, so a false positive would be unfixable without rebuilding
/// the compiler. Every comparable mechanism in this subsystem has an escape
/// hatch (`NSL_FUSED_LCE_GEMM=0`, `NSL_FA_FWD_MMA=0`); this is that hatch. It
/// still PRINTS the diagnostic — silencing the guard entirely would hide the
/// wrong hint as well as the abort.
fn hint_pin_disabled() -> bool {
    std::env::var_os("NSL_FUSED_LCE_HINT_PIN").as_deref() == Some(std::ffi::OsStr::new("0"))
}

/// A `[dim, stride]` pair list, as the kernels will actually read the tensor.
///
/// Borrows rather than owns: this is built and torn down on every
/// `@fused_lm_ce` forward AND backward call (i.e. every training step), so an
/// owned `Vec` here would be a heap alloc/free pair on the hot path purely to
/// satisfy this struct -- the memory-slab invariant the compiler enforces
/// elsewhere for exactly this reason.
struct Extents<'a> {
    shape: &'a [i64],
    strides: &'a [i64],
    len: i64,
}

/// Pin the `@fused_lm_ce` shape hints against the tensors they describe.
///
/// `vocab_size` / `hidden_size` / `batch_size` / `seq_len` are hand-written
/// decorator literals — nothing in the compiler derives them from the model,
/// so a hand-copy that disagrees with the real head reaches the kernels
/// intact. The kernels then stride `x` as `[rows, h]` and `W` as `[v, h]`
/// with no bounds check of their own.
///
/// A too-SMALL `hidden_size` surfaces downstream as a tensor-shape mismatch,
/// but a too-LARGE one reads off the end of the activation allocation:
/// measured on Coder-50M with `hidden_size = 1024` against a `d_model = 512`
/// head, the run died at `cuMemcpyHtoD_v2 ... CUDA_ERROR_ILLEGAL_ADDRESS
/// [context: rmsnorm_f32]` and then aborted through `panic in a function that
/// cannot unwind` — a diagnostic that names neither the decorator nor the
/// hint. Worse, an overread that lands inside pool slack produces no error at
/// all, just a wrong loss.
///
/// # Why this compares SHAPES and not just element counts
///
/// Counts alone let a `batch_size`/`seq_len` SWAP through: the forward FFI
/// collapses the pair into `rows = b * s`, so `4 x 256` and `256 x 4` are
/// indistinguishable there. The backward does not collapse it — it allocates
/// `dx` as `[batch_size, seq_len, hidden_size]` on the rank-3 path — so a
/// swapped pair yields a `dx` with the right rank and element count and the
/// wrong dims, flowing into the shape-sensitive norm/residual backward.
/// Comparing `x`'s actual dims closes that.
///
/// The density check is the same guard [`nsl_fused_lce_targets_i64_alloc`]
/// applies to labels, for the same reason: the kernels walk these buffers
/// linearly, so a broadcast view (stride 0) or a non-contiguous slice is
/// silently misread rather than refused.
///
/// # Ordering
///
/// `rows` is an INPUT here, not something this function validates, so every
/// `x` mismatch would otherwise be blamed on `hidden_size` — including one
/// actually caused by a wrong `batch_size`. The lowering therefore emits this
/// AFTER `nsl_fused_lce_targets_i64_alloc`, which pins `rows` against the
/// label tensor. By the time this runs, `rows` is trustworthy and the
/// attribution below is sound.
///
/// `Ok(())` when the hints agree, or when a non-positive hint makes the pin
/// meaningless — this exists to catch a wrong shape, not to add a new
/// refusal class for shapes the rest of the stack already rejects.
#[allow(clippy::too_many_arguments)] // threading h_name pushed this to 8; splitting a pure checker to dodge a lint would hurt more
fn check_hint_extents(
    site: &str,
    // The decorator hint the `h` value came from ("hidden_size" for the
    // @fused_lm_ce and @fused_kl_ce STUDENT pins, "teacher_hidden" for the
    // teacher pin). Threaded into the message bodies because a diagnostic
    // that says "correct hidden_size" for a wrong teacher_hidden sends the
    // user at the correct hint — the followable-but-wrong-advice class,
    // one level below the site prefix.
    h_name: &str,
    x: &Extents<'_>,
    w: &Extents<'_>,
    batch: i64,
    seq: i64,
    v: i64,
    h: i64,
) -> Result<(), String> {
    let rows = match batch.checked_mul(seq) {
        Some(r) if r > 0 => r,
        _ => return Ok(()),
    };
    if v <= 0 || h <= 0 || x.len <= 0 || w.len <= 0 {
        return Ok(());
    }

    // `x` is the head input: `[B, S, H]` on the rank-3 path, or the flattened
    // `[B*S, H]`. Both are accepted; anything else is not a head input.
    // Element COUNTS are equal for both forms and for the 16-bit dtype casts
    // (which change bytes per element, not the count), but the dims are what
    // the backward's `dx` allocation is built from -- so compare those.
    let x_ok = match x.shape {
        [b, s, hh] => *b == batch && *s == seq && *hh == h,
        [r, hh] => *r == rows && *hh == h,
        _ => false,
    };
    if !x_ok {
        let implied_h = (x.len % rows == 0).then(|| x.len / rows);
        return Err(format!(
            "{site}: the decorator pins batch_size = {batch}, \
             seq_len = {seq}, {h_name} = {h}, but the head's input tensor \
             is {:?}{}. The fused kernel strides it as [batch_size * seq_len, \
             {h_name}] with no bounds check of its own, and the backward \
             allocates dx as [batch_size, seq_len, {h_name}] -- so a \
             mismatch here reads past the allocation \
             (CUDA_ERROR_ILLEGAL_ADDRESS, or a silently wrong loss when the \
             overread lands in allocator slack), or produces a dx with the \
             wrong dims. Correct the decorator's hints to match the model \
             and the data.",
            x.shape,
            match implied_h {
                Some(hh) if hh != h => format!(" -- its {} elements over {rows} row(s) imply {h_name} = {hh}", x.len),
                _ => String::new(),
            }
        ));
    }

    // `W` is the LM head `[V, H]`. `h` is trustworthy by the check above.
    if w.shape != [v, h] {
        let implied_v = (w.len % h == 0).then(|| w.len / h);
        return Err(format!(
            "{site}: the decorator pins vocab_size = {v} (at \
             {h_name} = {h}), but the LM-head weight is {:?}{}. The fused \
             kernel strides it as [vocab_size, hidden_size] with no bounds \
             check of its own, so it would read past the allocation. Correct \
             vocab_size on the decorator to the model's vocabulary.",
            w.shape,
            match implied_v {
                Some(vv) if vv != v => format!(" -- implying vocab_size = {vv}"),
                _ => String::new(),
            }
        ));
    }

    for (name, t) in [("head input (x)", x), ("LM-head weight (W)", w)] {
        let mut dense_extent: i64 = 1;
        let mut has_zero_stride = false;
        for (&dim, &st) in t.shape.iter().zip(t.strides.iter()) {
            if dim > 1 && st == 0 {
                has_zero_stride = true;
            }
            dense_extent += st * (dim - 1).max(0);
        }
        if has_zero_stride || dense_extent != t.len {
            return Err(format!(
                "{site}: non-contiguous {name} (dense extent {dense_extent} \
                 vs len {}, zero-stride={has_zero_stride}). The fused kernel \
                 walks it linearly, so a broadcast or strided view is \
                 silently misread -- call .contiguous() before the fused \
                 loss.",
                t.len
            ));
        }
    }

    Ok(())
}

/// Read the two head tensors and abort with [`check_hint_extents`]'s
/// diagnostic if the decorator's hints disagree with them.
///
/// `site_code` names the CALLER in every diagnostic, because the same
/// arithmetic pins two decorators' hints and a refusal that blames the wrong
/// one gives followable-but-wrong advice (the failure class the first
/// version of the `@fused_lm_ce` pin shipped, at message granularity):
/// 0 = `@fused_lm_ce` (x, W); 1 = `@fused_kl_ce` student (x_s, W_s, against
/// `hidden_size`); 2 = `@fused_kl_ce` teacher (x_t, W_t, against
/// `teacher_hidden`). An unknown code aborts — the codegen helper and this
/// match must move together.
///
/// # Why this takes TENSOR handles, not the kernel's pointers
///
/// The five `nsl_fused_linear_ce_*` entry points below receive `x_ptr` /
/// `w_ptr` as raw DEVICE DATA pointers — the lowering passes
/// `nsl_tensor_data_ptr(x_t)`, and the kernels stride them from the hints
/// alone. There is no shape to compare against at that boundary, which is
/// precisely why a wrong hint reaches the hardware. Reinterpreting one of
/// those addresses as an `NslTensor` reads device memory as a host struct:
/// tried, and it killed the CORRECT run too — silently, back when
/// `NslTensor::from_ptr`'s magic check was a `debug_assert!` and CI and
/// production both ship release builds. `from_ptr` checks in every profile
/// now, but the explicit `TENSOR_MAGIC` check stays here because this site
/// wants its own diagnostic: it can say *which* operand was handed a data
/// pointer instead of a handle, which the generic abort cannot.
///
/// So the pin belongs at the lowering, where `x_t` and `w_t` are still tensor
/// values — the same place and shape of guard as
/// [`nsl_fused_lce_targets_i64_alloc`], which pins `batch_size * seq_len`
/// against the label tensor.
///
/// Aborts rather than returning an error code: the codegen call sites
/// discard these functions' return values, so a refusal that returns is a
/// refusal nobody hears.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_fused_lce_pin_hint_extents(
    x_tensor_ptr: i64,
    w_tensor_ptr: i64,
    batch: i64,
    seq: i64,
    v: i64,
    h: i64,
    site_code: i64,
) {
    let (site, h_name): (&'static str, &'static str) = match site_code {
        0 => ("@fused_lm_ce shape-hint pin", "hidden_size"),
        1 => ("@fused_kl_ce student shape-hint pin (hidden_size)", "hidden_size"),
        2 => ("@fused_kl_ce teacher shape-hint pin (teacher_hidden)", "teacher_hidden"),
        other => {
            crate::nsl_log!(ERROR, "fused-linear-ce", 
                "nsl_fused_lce_pin_hint_extents: unknown site code {other} — \
                 the emit_fused_lce_hint_pin helper and this match are out of \
                 sync; refusing rather than misattributing the diagnostic"
            );
            std::process::abort();
        }
    };
    let extents_of = |ptr: i64, what: &str| -> Extents {
        if ptr == 0 {
            crate::nsl_log!(ERROR, "fused-linear-ce", "{site}: null {what} tensor");
            std::process::abort();
        }
        // NOT `NslTensor::from_ptr_ref`: that would abort with the generic
        // handle diagnostic, and this site can name the operand and tell the
        // caller they passed `nsl_tensor_data_ptr`'s result instead of the
        // tensor — which is the mistake that actually happens here.
        let t = unsafe { &*(ptr as *const crate::tensor::NslTensor) };
        if t.magic != crate::tensor::TENSOR_MAGIC {
            crate::nsl_log!(INFO, "fused-linear-ce", 
                "{site}: {what} is not an NslTensor handle (magic \
                 0x{:08X} at 0x{ptr:X}, expected 0x{:08X}). The pin needs \
                 the tensor, not the `nsl_tensor_data_ptr` result the \
                 kernels take.",
                t.magic,
                crate::tensor::TENSOR_MAGIC
            );
            std::process::abort();
        }
        let ndim = t.ndim.max(0) as usize;
        Extents {
            shape: unsafe { std::slice::from_raw_parts(t.shape, ndim) },
            strides: unsafe { std::slice::from_raw_parts(t.strides, ndim) },
            len: t.len,
        }
    };
    let x = extents_of(x_tensor_ptr, "head input (x)");
    let w = extents_of(w_tensor_ptr, "LM-head weight (W)");
    if let Err(msg) = check_hint_extents(site, h_name, &x, &w, batch, seq, v, h) {
        if hint_pin_disabled() {
            crate::nsl_log!(ERROR, "fused-linear-ce", "{msg}\n{site}: NSL_FUSED_LCE_HINT_PIN=0 set — continuing anyway.");
            return;
        }
        crate::nsl_log!(ERROR, "fused-linear-ce", "{msg}");
        std::process::abort();
    }
}

#[cfg(test)]
mod hint_extent_tests {
    //! Unit coverage for the `@fused_lm_ce` hint pin.
    //!
    //! These run without a GPU because [`super::check_hint_extents`] takes
    //! shapes and strides rather than tensor pointers. The end-to-end proof
    //! that the pin actually fires — a real `nsl run` with a wrong
    //! `hidden_size`, aborting instead of dying at
    //! `CUDA_ERROR_ILLEGAL_ADDRESS` — is the GPU gate
    //! `crates/nsl-cli/tests/fused_lm_ce_hint_pin_gate.rs`. It has to live
    //! there and not here: the guard aborts the process, so no in-process
    //! `#[should_panic]` can observe it.

    use super::{check_hint_extents, Extents};

    /// Coder-50M's actual head: batch 1 x seq 1024, d_model 512, vocab 49152.
    const B: i64 = 1;
    const S: i64 = 1024;
    const H: i64 = 512;
    const V: i64 = 49152;

    /// A contiguous tensor of `shape` (row-major strides), as every real
    /// head input and LM-head weight is. `stride0_override` lets the
    /// non-contiguous-input tests bake in a broadcast/strided dim 0 without
    /// mutating in place — `Extents` borrows now (see its doc comment), so
    /// the backing storage is leaked to get a `'static` slice. That's fine
    /// for a handful of small test fixtures; it would not be fine on the
    /// production path this struct also serves, which is the point.
    fn dense_with_stride0(shape: &[i64], stride0_override: Option<i64>) -> Extents<'static> {
        let mut strides = vec![1i64; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        if let (Some(s0), true) = (stride0_override, !strides.is_empty()) {
            strides[0] = s0;
        }
        Extents {
            shape: shape.to_vec().leak(),
            strides: strides.leak(),
            len: shape.iter().product(),
        }
    }

    fn dense(shape: &[i64]) -> Extents<'static> {
        dense_with_stride0(shape, None)
    }

    fn check(x: &Extents<'_>, w: &Extents<'_>, b: i64, s: i64, v: i64, h: i64) -> Result<(), String> {
        check_hint_extents("test_site", "hidden_size", x, w, b, s, v, h)
    }

    /// The shipped shape: rank-3 `[B, S, H]` head input.
    fn ok3() -> (Extents<'static>, Extents<'static>) {
        (dense(&[B, S, H]), dense(&[V, H]))
    }

    #[test]
    fn agreeing_hints_pass() {
        let (x, w) = ok3();
        assert!(check(&x, &w, B, S, V, H).is_ok());
    }

    /// The flattened `[B*S, H]` form is equally valid — the matcher accepts
    /// either, so the pin must too.
    ///
    /// Unlike the count-based version of this test, this one CAN fail: the
    /// rank-2 arm is a distinct branch with its own comparison.
    #[test]
    fn flattened_rank2_input_is_accepted() {
        let x = dense(&[B * S, H]);
        assert!(check(&x, &dense(&[V, H]), B, S, V, H).is_ok());
    }

    /// A rank the head never produces is not silently accepted.
    #[test]
    fn unexpected_rank_is_refused() {
        let x = dense(&[B, S, H / 2, 2]);
        assert!(check(&x, &dense(&[V, H]), B, S, V, H).is_err());
    }

    /// The measured production failure: `hidden_size` larger than the real
    /// `d_model`, which used to reach the kernel and read past the
    /// activation allocation.
    #[test]
    fn hidden_size_too_large_is_refused_and_names_the_real_value() {
        let (x, w) = ok3();
        let err = check(&x, &w, B, S, V, 1024).unwrap_err();
        assert!(err.contains("hidden_size = 1024"), "must quote the wrong hint: {err}");
        assert!(
            err.contains("hidden_size = 512"),
            "must name the value the tensor implies, so the fix is mechanical: {err}"
        );
        // The SITE prefix is what points at the decorator now — the body
        // says "the decorator" so the same arithmetic can serve
        // @fused_kl_ce's student/teacher pins without misattributing. The
        // production site strings each name their decorator and hint; here
        // the helper passes "test_site", so that is what must appear.
        assert!(err.contains("test_site"), "must carry the site prefix: {err}");
        assert!(
            !err.contains("@fused_lm_ce"),
            "the body must not hardcode a decorator the site may contradict: {err}"
        );
    }

    /// The site discriminants live in TWO crates: the codegen enum
    /// (`FusedCePinSite` in wengert_lower.rs) and the extern fn's match in
    /// THIS file. The runtime's unknown-code abort catches out-of-range
    /// codes; a 1<->2 SWAP would misattribute silently everywhere except
    /// the GPU-#[ignore] gates, which the PR lane never runs. This pins the
    /// pairing on the featureless lane, the same sibling-crate-source idiom
    /// nsl-abi uses.
    #[test]
    fn site_codes_agree_with_the_codegen_enum() {
        let codegen = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("nsl-codegen/src/wengert_lower.rs");
        let codegen = std::fs::read_to_string(&codegen)
            .expect("wengert_lower.rs must be readable from the sibling crate");
        for needle in ["Lm = 0", "KlStudent = 1", "KlTeacher = 2"] {
            assert!(
                codegen.contains(needle),
                "codegen's FusedCePinSite lost `{needle}` — realign with the \
                 runtime match before anything else"
            );
        }
        let runtime = include_str!("fused_linear_ce.rs");
        for needle in [
            "0 => (\"@fused_lm_ce",
            "1 => (\"@fused_kl_ce student",
            "2 => (\"@fused_kl_ce teacher",
        ] {
            assert!(
                runtime.contains(needle),
                "the runtime site match lost `{needle}` — realign with \
                 codegen's FusedCePinSite"
            );
        }
    }

    /// The h_name threading exists so a wrong `teacher_hidden` is never
    /// reported as a wrong `hidden_size` — the followable-but-wrong-advice
    /// class, one level below the site prefix. Pin both directions.
    #[test]
    fn a_teacher_hint_mismatch_names_teacher_hidden() {
        let (x, w) = ok3();
        let err =
            check_hint_extents("test_site", "teacher_hidden", &x, &w, B, S, V, 1024)
                .unwrap_err();
        assert!(err.contains("teacher_hidden = 1024"), "{err}");
        assert!(err.contains("imply teacher_hidden = 512"), "{err}");
        assert!(
            !err.contains("hidden_size"),
            "a teacher-side mismatch must not mention the student's hint: {err}"
        );
    }

    #[test]
    fn hidden_size_too_small_is_refused() {
        let (x, w) = ok3();
        let err = check(&x, &w, B, S, V, 256).unwrap_err();
        assert!(err.contains("hidden_size = 256"), "{err}");
        assert!(err.contains("hidden_size = 512"), "{err}");
    }

    #[test]
    fn vocab_size_mismatch_is_refused_and_names_the_real_value() {
        let (x, w) = ok3();
        let err = check(&x, &w, B, S, 49151, H).unwrap_err();
        assert!(err.contains("vocab_size = 49151"), "{err}");
        assert!(err.contains("vocab_size = 49152"), "{err}");
    }

    /// REVIEW FINDING. `x` is diagnosed before `W`, so a run with both wrong
    /// gets the `x` message — a `vocab_size` derived from an `h` that is
    /// itself wrong would send the reader somewhere useless.
    ///
    /// Asserting `err.contains("hidden_size")` would be VACUOUS here: the
    /// vocab message also mentions hidden_size ("pins vocab_size = V (at
    /// hidden_size = H)"). Discriminate on the phrase only one branch uses,
    /// and assert the absence of the other branch's.
    #[test]
    fn the_input_tensor_is_diagnosed_before_the_weight() {
        let (x, w) = ok3();
        let err = check(&x, &w, B, S, 49151, 1024).unwrap_err();
        assert!(
            err.contains("the head's input tensor"),
            "with both wrong, x must be reported first: {err}"
        );
        assert!(
            !err.contains("the LM-head weight is"),
            "the weight branch must not also fire: {err}"
        );
    }

    /// REVIEW FINDING. Counts alone cannot see a `batch_size`/`seq_len` swap
    /// — the forward collapses them to `rows`, but the backward allocates
    /// `dx` as `[batch_size, seq_len, hidden_size]`, so a swapped pair
    /// yields a `dx` with the right element count and the wrong dims.
    #[test]
    fn transposed_batch_and_seq_is_refused_despite_matching_row_count() {
        let x = dense(&[4, 256, H]);
        let w = dense(&[V, H]);
        // rows = 1024 either way, and the element count is identical.
        assert!(check(&x, &w, 4, 256, V, H).is_ok(), "the true pair must pass");
        let err = check(&x, &w, 256, 4, V, H).unwrap_err();
        assert!(
            err.contains("batch_size = 256") && err.contains("seq_len = 4"),
            "the swap must be refused and both hints quoted: {err}"
        );
    }

    /// REVIEW FINDING. The kernels walk `x` and `W` linearly, so a broadcast
    /// view (stride 0) or a non-contiguous slice is silently misread. Same
    /// guard the targets pin applies to labels.
    #[test]
    fn non_contiguous_input_is_refused() {
        // Batch 4, not the shipped 1: a stride of 0 on a size-1 dim is
        // genuinely harmless, so broadcasting over a 1-wide batch would (and
        // did, when this test was first written) pass correctly.
        let x = dense_with_stride0(&[4, 256, H], Some(0)); // one row broadcast across the batch
        let err = check(&x, &dense(&[V, H]), 4, 256, V, H).unwrap_err();
        assert!(err.contains("non-contiguous"), "{err}");
        assert!(err.contains(".contiguous()"), "must name the fix: {err}");
    }

    /// The companion to the case above: a stride of 0 on a SIZE-1 dim is not
    /// a broadcast of anything and must not be refused. Without this, the
    /// obvious "any zero stride is bad" tightening would look correct and
    /// would reject the shipped `batch_size = 1` shape.
    #[test]
    fn zero_stride_on_a_size_one_dim_is_not_a_broadcast() {
        let x = dense_with_stride0(&[B, S, H], Some(0));
        assert!(check(&x, &dense(&[V, H]), B, S, V, H).is_ok());
    }

    #[test]
    fn non_contiguous_weight_is_refused() {
        let w = dense_with_stride0(&[V, H], Some(H * 2)); // a row-strided slice of a wider buffer
        let err = check(&dense(&[B, S, H]), &w, B, S, V, H).unwrap_err();
        assert!(err.contains("non-contiguous"), "{err}");
        assert!(err.contains("LM-head weight"), "must name which tensor: {err}");
    }

    /// The pin exists to catch a wrong shape, not to become a new refusal
    /// class for degenerate inputs the rest of the stack already rejects.
    #[test]
    fn non_positive_inputs_are_not_a_new_refusal() {
        let (x, w) = ok3();
        for (b, s, v, h) in [(0, S, V, H), (B, 0, V, H), (B, S, 0, H), (B, S, V, 0), (-1, S, V, H)] {
            assert!(
                check(&x, &w, b, s, v, h).is_ok(),
                "degenerate hint ({b}, {s}, {v}, {h}) must not refuse"
            );
        }
        let empty = Extents { shape: &[], strides: &[], len: 0 };
        assert!(check(&empty, &w, B, S, V, H).is_ok(), "empty x must not refuse");
        assert!(check(&x, &empty, B, S, V, H).is_ok(), "empty w must not refuse");
    }

    /// ANTI-VACUITY. Every assertion above except `agreeing_hints_pass` is on
    /// an `unwrap_err`, so they would all hold against a function that
    /// refused unconditionally — including one that broke every correct
    /// `@fused_lm_ce` program in the repo. Walk a neighbourhood of the true
    /// shape and pin that exactly one point in it is accepted.
    #[test]
    fn only_the_agreeing_shape_is_accepted() {
        let (x, w) = ok3();
        let mut accepted = 0;
        for h in [256, 480, 512, 1024] {
            for v in [49151, 49152] {
                for (b, s) in [(B, S), (S, B), (2, 512)] {
                    if check(&x, &w, b, s, v, h).is_ok() {
                        accepted += 1;
                        assert_eq!(
                            (b, s, v, h),
                            (B, S, V, H),
                            "accepted a wrong shape: b={b} s={s} v={v} h={h}"
                        );
                    }
                }
            }
        }
        assert_eq!(accepted, 1, "the true shape must be accepted exactly once");
    }

    /// Overflow must not wrap into a false accept: `batch * seq` at i64
    /// extremes returns `None` from `checked_mul`, which is treated as
    /// "no meaningful pin" rather than as a match.
    #[test]
    fn overflowing_hints_do_not_wrap_into_a_false_accept() {
        let (x, w) = ok3();
        assert!(check(&x, &w, i64::MAX, i64::MAX, V, H).is_ok());
        // ...and a merely-large-but-wrong pair is still refused.
        assert!(check(&x, &w, i64::MAX, 1, V, H).is_err());
    }
}

/// Targets dtype bridge for the fused linear-CE kernels.
///
/// The kernels read targets with `ld.global.s64` — the direct-FFI test
/// harness convention (hand-allocated i64 buffers). NSL GPU tensors are
/// f32, so passing an NSL label tensor's data pointer straight through
/// OVERREADS the buffer by 2× (latent in pool slack on small shapes —
/// deterministic garbage classes; a hard CUDA_ERROR_ILLEGAL_ADDRESS once
/// the read crosses the allocation, as the v49152 finalize kernel did on
/// the first real `nsl run` engagement). This helper materializes a
/// device i64 copy: DtoH the f32 labels, round to i64 on the host
/// (labels are whole numbers; negatives like ignore_index round
/// exactly), HtoD into a fresh rows×8 buffer. Rows are ≤ a few thousand
/// per step — the roundtrip is microseconds and keeps the validated
/// kernels + their byte-identity snapshots untouched.
///
/// Returns the raw device pointer (NOT an NslTensor — the 8-byte stride
/// would corrupt f32 byte-size accounting); release it with
/// [`nsl_fused_lce_targets_i64_free`] after the kernel FFI returns.
/// `expected_rows` pins the label count to the decorator-derived
/// `batch_size * seq_len` (review Sprint 2.5 finding): the fused kernels
/// index `rows` entries with no length validation of their own, so a
/// program whose loss flatten produced a DIFFERENT row count (e.g. a
/// `[B,S,V] -> [B, S*V]` reshape the see-through cannot distinguish from
/// the row-preserving flatten) would otherwise read past this staging
/// buffer on device — garbage class indices or ILLEGAL_ADDRESS. Pass 0 to
/// skip the check (no caller does today).
///
/// `vocab` is the class count the kernel was built for. The labels are
/// brought to the one convention the kernels and the lowering's host-side
/// mask both understand (see [`normalize_fused_targets`]); a label at or
/// above `vocab` aborts here, naming the row. Pass 0 to skip (no caller
/// does today).
///
/// `site` says which decorator the call was lowered for, so a refusal names
/// the one the program contains: 0 = `@fused_lm_ce`, 1 = `@fused_kl_ce`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_fused_lce_targets_i64_alloc(
    tensor_ptr: i64,
    expected_rows: i64,
    vocab: i64,
    site: i64,
) -> i64 {
    if tensor_ptr == 0 {
        crate::nsl_log!(ERROR, "fused-linear-ce", "nsl_fused_lce_targets_i64_alloc: null tensor");
        std::process::abort();
    }
    // The checks below are device-path guards; the no-cuda build never stages.
    #[cfg(not(feature = "cuda"))]
    let _ = (expected_rows, vocab, site);
    #[cfg(feature = "cuda")]
    {
        let decorator = fused_targets_decorator(site);
        let t = crate::tensor::NslTensor::from_ptr(tensor_ptr);
        let n = t.len as usize;
        if expected_rows > 0 && t.len != expected_rows {
            crate::nsl_log!(WARN, "fused-linear-ce", 
                "nsl_fused_lce_targets_i64_alloc: label tensor has {} entries \
                 but the {decorator} decorator pins batch_size * seq_len = \
                 {expected_rows}. The loss flatten and the decorator hints \
                 disagree — the fused kernel would read out of bounds. Fix \
                 the reshape (it must be the row-preserving \
                 [B,S,V] -> [B*S,V] flatten) or the decorator hints.",
                t.len
            );
            std::process::abort();
        }
        // Density guard (review D2c-3): the reads below walk t.data
        // linearly — a broadcast/expand view (stride 0) or a strided
        // slice would be silently misread. Every real label path is a
        // contiguous post-reshape tensor; refuse loudly otherwise.
        {
            let shape = unsafe { std::slice::from_raw_parts(t.shape, t.ndim as usize) };
            let strides =
                unsafe { std::slice::from_raw_parts(t.strides, t.ndim as usize) };
            let mut dense_extent: i64 = 1;
            let mut has_zero_stride = false;
            for (d, (&dim, &st)) in shape.iter().zip(strides).enumerate() {
                let _ = d;
                if dim > 1 && st == 0 {
                    has_zero_stride = true;
                }
                dense_extent += st * (dim - 1).max(0);
            }
            if has_zero_stride || dense_extent != t.len {
                crate::nsl_log!(INFO, "fused-linear-ce", 
                    "nsl_fused_lce_targets_i64_alloc: non-contiguous label \
                     tensor (dense extent {dense_extent} vs len {}, \
                     zero-stride={has_zero_stride}) — call .contiguous() \
                     before the fused loss",
                    t.len
                );
                std::process::abort();
            }
        }
        crate::cuda::inner::ensure_context();
        if crate::cuda::step_graph::is_capturing()
            && let Some(dev_ptr) = crate::cuda::step_graph::captured_lce_targets_dev(n)
        {
            return dev_ptr as i64;
        }
        // Labels arrive in whatever form the loader/pipeline produced:
        // GPU f32 (batch dicts moved to device), CPU f64/f32, or narrow
        // CPU integer forms (int8 / u16 token streams). All are whole
        // numbers (class indices; ignore_index negatives round exactly).
        // Contiguity holds on every label path (post-reshape).
        let host_i64: Vec<i64> = match (t.device, t.dtype) {
            (1, crate::tensor::DTYPE_F32) => {
                let mut host_f32 = vec![0f32; n];
                crate::cuda::inner::memcpy_dtoh(
                    host_f32.as_mut_ptr() as *mut std::os::raw::c_void,
                    t.data,
                    n * 4,
                );
                host_f32.iter().map(|&v| v.round() as i64).collect()
            }
            (0, crate::tensor::DTYPE_F64) => {
                let s = unsafe { std::slice::from_raw_parts(t.data as *const f64, n) };
                s.iter().map(|&v| v.round() as i64).collect()
            }
            (0, crate::tensor::DTYPE_F32) => {
                let s = unsafe { std::slice::from_raw_parts(t.data as *const f32, n) };
                s.iter().map(|&v| v.round() as i64).collect()
            }
            // DataLoader batch tensors carry DTYPE_I32 (i32 payloads). The
            // historical tag-4 i32/int8 overload — which once garbled real
            // label streams into [t0,0,0,0,t1,0,0,0,...] when read as i8 —
            // was removed by the P4 item-16 dtype migration.
            (0, crate::tensor::DTYPE_I32) => {
                let s = unsafe { std::slice::from_raw_parts(t.data as *const i32, n) };
                s.iter().map(|&v| v as i64).collect()
            }
            (0, crate::tensor::DTYPE_U16_TOKEN) => {
                let s = unsafe { std::slice::from_raw_parts(t.data as *const u16, n) };
                s.iter().map(|&v| v as i64).collect()
            }
            (dev, dt) => {
                crate::nsl_log!(ERROR, "fused-linear-ce", 
                    "nsl_fused_lce_targets_i64_alloc: unsupported label tensor \
                     form (device={dev} dtype={dt})"
                );
                std::process::abort();
            }
        };
        let mut host_i64 = host_i64;
        if let Err((row, label)) = normalize_fused_targets(&mut host_i64, vocab) {
            crate::nsl_log!(ERROR, "fused-linear-ce",
                "nsl_fused_lce_targets_i64_alloc: target {label} at row {row} is out of \
                 range for the {decorator} vocab_size of {vocab} (valid classes are 0..{}; \
                 a negative target is ignored). The fused kernel would read the weight \
                 row of a class that does not exist.",
                vocab - 1
            );
            std::process::abort();
        }
        let dev = crate::cuda::inner::alloc_managed(n * 8);
        crate::cuda::inner::memcpy_htod(
            dev,
            host_i64.as_ptr() as *const std::os::raw::c_void,
            n * 8,
        );
        dev as i64
    }
    #[cfg(not(feature = "cuda"))]
    {
        crate::nsl_log!(ERROR, "fused-linear-ce", "nsl_fused_lce_targets_i64_alloc: compiled without cuda feature");
        std::process::abort();
    }
}

/// The ignore index the fused loss kernels test for.
pub const FUSED_IGNORE_INDEX: i64 = -100;

/// The decorator a fused-targets call site belongs to (its `site` code).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn fused_targets_decorator(site: i64) -> &'static str {
    match site {
        1 => "@fused_kl_ce",
        _ => "@fused_lm_ce",
    }
}

/// Bring a label vector to the convention the fused loss kernels and the
/// lowering's host-side mask share.
///
/// The kernels skip a row only when its target EQUALS the ignore index
/// (−100). The lowering's mask and valid-row count are
/// `clamp(target + 1, 0, 1)`, which ignores EVERY negative target, as the
/// standard-library `cross_entropy` does. A target of −1 was therefore a
/// row the kernel computed (indexing class −1: an infinite or NaN per-row
/// loss) and the mask then multiplied by zero, which made the whole loss
/// NaN while the step still updated. Every negative target is rewritten to
/// the ignore index here, so the kernel skips exactly the rows the mask
/// drops.
///
/// A target at or above `vocab` has no class to stand for: the kernel would
/// index past the last weight row. It is returned as `Err((row, target))`
/// for the caller to refuse. `vocab <= 0` skips that check.
pub fn normalize_fused_targets(targets: &mut [i64], vocab: i64) -> Result<(), (usize, i64)> {
    for (row, target) in targets.iter_mut().enumerate() {
        if *target < 0 {
            *target = FUSED_IGNORE_INDEX;
        } else if vocab > 0 && *target >= vocab {
            return Err((row, *target));
        }
    }
    Ok(())
}

/// Free a buffer produced by [`nsl_fused_lce_targets_i64_alloc`].
#[unsafe(no_mangle)]
pub extern "C" fn nsl_fused_lce_targets_i64_free(dev_ptr: i64) {
    #[cfg(feature = "cuda")]
    if dev_ptr != 0 && !crate::cuda::step_graph::is_captured_targets_ptr(dev_ptr as u64) {
        crate::cuda::inner::ensure_context();
        crate::cuda::inner::free_managed(dev_ptr as *mut std::os::raw::c_void);
    }
    #[cfg(not(feature = "cuda"))]
    let _ = dev_ptr;
}

/// Any value outside {0, 1, 2} is treated as F32 (defensive — preserves
/// forward-compat with un-recompiled callers).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nsl_fused_linear_ce_forward(
    ptx_ptr: i64,
    kname_ptr: i64,
    x_ptr: i64,
    w_ptr: i64,
    bias_ptr: i64,
    targets_ptr: i64,
    loss_out_ptr: i64,
    lse_out_ptr: i64,
    b: i64,
    s: i64,
    v: i64,
    h: i64,
    smem_bytes: i64,
    dtype_tag: i64,
) -> i64 {
    // CFTP v7: the v6 default-on dtype refusal has been LIFTED.  All four
    // preconditions in the module docstring are now satisfied (GPU cast
    // kernel, RTE rounding, cache reuse, V=49152 re-measured baselines)
    // and the production wengert path inserts the precision_cast op into
    // the Cranelift IR before this FFI is reached.  F32 stays byte-identical.
    // Setting `NSL_FUSED_LCE_REFUSE_NON_F32=1` reinstates the v6 refusal as
    // an operator-facing diagnostic override.
    if refuse_non_f32_if_unsafe(dtype_tag, "nsl_fused_linear_ce_forward") {
        return -1;
    }
    let _dtype_tag = dtype_tag;
    #[cfg(feature = "cuda")]
    {
        let rc = crate::cuda::fused_ce_kernels::launch_forward(
            ptx_ptr as *const u8,
            kname_ptr as *const u8,
            x_ptr as u64,
            w_ptr as u64,
            bias_ptr as u64,
            targets_ptr as u64,
            loss_out_ptr as u64,
            lse_out_ptr as u64,
            b as u32,
            s as u32,
            v as u32,
            h as u32,
            smem_bytes as u32,
        );
        if rc != 0 {
            crate::nsl_log!(ERROR, "fused-linear-ce", 
                "nsl_fused_linear_ce_forward: CUDA launch failed rc={}",
                rc
            );
            return -(rc as i64);
        }
        // p3: stream-ordered by default. Tests read results via memcpy_dtoh
        // (a NULL-stream barrier that self-synchronizes), so no eager sync here.
        #[cfg(feature = "cuda")]
        crate::cuda::inner::sync_after_kernel();
        FUSED_LCE_LAUNCH_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        0
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ptx_ptr, kname_ptr, x_ptr, w_ptr, bias_ptr, targets_ptr,
                 loss_out_ptr, lse_out_ptr, b, s, v, h, smem_bytes);
        crate::nsl_log!(WARN, "fused-linear-ce", "nsl_fused_linear_ce_forward: compiled without cuda feature");
        -1
    }
}

/// Sprint-3 large-vocab forward: two-kernel (per-tile partials + per-row finalize).
///
/// Use this FFI instead of `nsl_fused_linear_ce_forward` when
/// `FusedLinearCEConfig::is_large_vocab()` returns true (vocab > 8192).
/// The PTX module pointed at by `ptx_ptr` MUST contain BOTH kernels —
/// the codegen produces this in one byte string via
/// `synthesize_fused_linear_ce_ptx` whenever `is_large_vocab()` is true.
///
/// # Lifecycle of `partials_ptr`
/// Caller-owned: allocate `(B*S) * num_tiles * 2 * sizeof(f32)` bytes of
/// device memory before this call and free it after. The buffer is overwritten
/// by Kernel A and read by Kernel B; its contents on return are
/// implementation-defined (callers should not depend on them).
///
/// # Arguments
/// * `ptx_ptr`            — `*const u8`: null-terminated PTX string with both kernels.
/// * `partials_kname_ptr` — `*const u8`: null-terminated Kernel A name
///   (`FusedLinearCEConfig::large_partials_kernel_name`).
/// * `finalize_kname_ptr` — `*const u8`: null-terminated Kernel B name
///   (`FusedLinearCEConfig::large_finalize_kernel_name`).
/// * `x_ptr`        — device f32 `[B, S, H]`.
/// * `w_ptr`        — device f32 `[V, H]`.
/// * `bias_ptr`     — device f32 `[V]`.
/// * `targets_ptr`  — device i64 `[B*S]`.
/// * `partials_ptr` — device f32 `[B*S, num_tiles, 2]` (caller-owned scratch).
/// * `loss_out_ptr` — device f32 `[B*S]` output (pre-allocated).
/// * `lse_out_ptr`  — device f32 `[B*S]` output (pre-allocated; for backward reuse).
/// * `b, s, v, h`   — dims as i64.
/// * `num_tiles`    — `vocab_size.div_ceil(vocab_tile)` (host-computed).
/// * `smem_bytes`   — Kernel A per-CTA smem budget; Kernel B is launched with 0.
///
/// Returns 0 on success, negative on error.
///
/// # `dtype_tag` (Sprint v3-2 trailing arg; extended in v4-1)
///
/// `0` = F32 (default; preserves pre-Sprint-v3-2 ABI). `1` = F16 — caller
/// MUST allocate x/W/bias in HBM as fp16. `2` = Bf16 (Sprint v4-1) —
/// same HBM layout as F16 (16-bit storage). `partials_ptr` stays f32-sized
/// across all dtypes (`large_partials_bytes()` is dtype-independent).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nsl_fused_linear_ce_forward_large(
    ptx_ptr: i64,
    partials_kname_ptr: i64,
    finalize_kname_ptr: i64,
    x_ptr: i64,
    w_ptr: i64,
    bias_ptr: i64,
    targets_ptr: i64,
    partials_ptr: i64,
    loss_out_ptr: i64,
    lse_out_ptr: i64,
    b: i64,
    s: i64,
    v: i64,
    h: i64,
    num_tiles: i64,
    smem_bytes: i64,
    dtype_tag: i64,
) -> i64 {
    // CFTP v7: refusal lifted — see forward FFI above for the rationale.
    if refuse_non_f32_if_unsafe(dtype_tag, "nsl_fused_linear_ce_forward_large") {
        return -1;
    }
    let _dtype_tag = dtype_tag;
    #[cfg(feature = "cuda")]
    {
        let rc = crate::cuda::fused_ce_kernels::launch_forward_large(
            ptx_ptr as *const u8,
            partials_kname_ptr as *const u8,
            finalize_kname_ptr as *const u8,
            x_ptr as u64,
            w_ptr as u64,
            bias_ptr as u64,
            targets_ptr as u64,
            partials_ptr as u64,
            loss_out_ptr as u64,
            lse_out_ptr as u64,
            b as u32,
            s as u32,
            v as u32,
            h as u32,
            num_tiles as u32,
            smem_bytes as u32,
        );
        if rc != 0 {
            crate::nsl_log!(ERROR, "fused-linear-ce", "nsl_fused_linear_ce_forward_large: CUDA launch failed rc={rc}");
            return -(rc as i64);
        }
        crate::cuda::inner::sync_after_kernel(); // p3: stream-ordered by default
        FUSED_LCE_LAUNCH_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        0
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            ptx_ptr, partials_kname_ptr, finalize_kname_ptr,
            x_ptr, w_ptr, bias_ptr, targets_ptr, partials_ptr,
            loss_out_ptr, lse_out_ptr,
            b, s, v, h, num_tiles, smem_bytes,
        );
        crate::nsl_log!(WARN, "fused-linear-ce", "nsl_fused_linear_ce_forward_large: compiled without cuda feature");
        -1
    }
}

/// Backward: computes `dx[B,S,H]`, `dW[V,H]`, `dbias[V]` given saved lse.
///
/// # Arguments
/// * `ptx_ptr`        — `*const u8`: null-terminated backward PTX string.
/// * `kname_ptr`      — `*const u8`: null-terminated backward kernel name.
/// * `grad_output`    — upstream scalar gradient (f32, reinterpreted from i64 bits).
/// * `x_ptr`          — device f32 `[B, S, H]`.
/// * `w_ptr`          — device f32 `[V, H]`.
/// * `bias_ptr`       — device f32 `[V]`.
/// * `targets_ptr`    — device i64 `[B*S]`.
/// * `lse_ptr`        — device f32 `[B*S]` saved from forward.
/// * `dx_out_ptr`     — device f32 `[B, S, H]` (zeroed by caller).
/// * `dw_out_ptr`     — device f32 `[V, H]`    (zeroed by caller).
/// * `dbias_out_ptr`  — device f32 `[V]`        (zeroed by caller).
/// * `b, s, v, h`     — dims as i64.
/// * `num_valid`      — count of non-ignore positions (host-computed from targets).
/// * `smem_bytes`     — shared-memory bytes per CTA.
///
/// Returns 0 on success, negative on error.
///
/// # `dtype_tag` (Sprint v3-2 trailing arg; extended in v4-1)
///
/// `0` = F32 (default; preserves pre-Sprint-v3-2 ABI). `1` = F16 — caller
/// MUST allocate x/W/bias in HBM as fp16. `2` = Bf16 (Sprint v4-1) — same
/// HBM layout as F16 (16-bit storage). `lse_ptr` stays f32 across all
/// dtypes (forward writes f32 regardless of activation dtype); `dx_out` /
/// `dw_out` / `dbias_out` stay f32 regardless of dtype_tag (PyTorch
/// master-gradient convention — the kernel emits `red.global.add.f32`
/// for cross-CTA accumulation).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nsl_fused_linear_ce_backward(
    ptx_ptr: i64,
    kname_ptr: i64,
    grad_output_bits: i64, // f32 bits packed into i64
    x_ptr: i64,
    w_ptr: i64,
    bias_ptr: i64,
    targets_ptr: i64,
    lse_ptr: i64,
    dx_out_ptr: i64,
    dw_out_ptr: i64,
    dbias_out_ptr: i64,
    b: i64,
    s: i64,
    v: i64,
    h: i64,
    num_valid: i64,
    smem_bytes: i64,
    dtype_tag: i64,
) -> i64 {
    // CFTP v7: refusal lifted — see forward FFI above for the rationale.
    if refuse_non_f32_if_unsafe(dtype_tag, "nsl_fused_linear_ce_backward") {
        return -1;
    }
    let grad_output = f32::from_bits(grad_output_bits as u32);
    let _dtype_tag = dtype_tag;

    #[cfg(feature = "cuda")]
    {
        let rc = crate::cuda::fused_ce_kernels::launch_backward(
            ptx_ptr as *const u8,
            kname_ptr as *const u8,
            grad_output,
            x_ptr as u64,
            w_ptr as u64,
            bias_ptr as u64,
            targets_ptr as u64,
            lse_ptr as u64,
            dx_out_ptr as u64,
            dw_out_ptr as u64,
            dbias_out_ptr as u64,
            b as u32,
            s as u32,
            v as u32,
            h as u32,
            num_valid as u32,
            smem_bytes as u32,
        );
        if rc != 0 {
            crate::nsl_log!(ERROR, "fused-linear-ce", 
                "nsl_fused_linear_ce_backward: CUDA launch failed rc={}",
                rc
            );
            return -(rc as i64);
        }
        #[cfg(feature = "cuda")]
        crate::cuda::inner::sync_after_kernel(); // p3: stream-ordered by default
        FUSED_LCE_LAUNCH_COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        0
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ptx_ptr, kname_ptr, grad_output, x_ptr, w_ptr, bias_ptr,
                 targets_ptr, lse_ptr, dx_out_ptr, dw_out_ptr, dbias_out_ptr,
                 b, s, v, h, num_valid, smem_bytes);
        crate::nsl_log!(WARN, "fused-linear-ce", "nsl_fused_linear_ce_backward: compiled without cuda feature");
        -1
    }
}

/// GEMM-chunked forward (Sprint 2.5 production path for large vocab).
///
/// Same tensor contract as the PTX forwards — raw DEVICE pointers, f32
/// storage, i64 targets, pre-allocated `loss_out`/`lse_out [B*S]` — but no
/// PTX/kname/smem arguments: the chunk kernels are runtime constants and
/// the heavy math is cuBLAS (so NSL_MATMUL_TF32/NSL_MATMUL_BF16 apply to
/// the head like every other GEMM). `has_bias == 0` skips every bias read;
/// `bias_ptr` may be 0 then. f32 only — 16-bit storage stays on the v1
/// kernels. Rationale + measurements: cuda/fused_ce_kernels.rs.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nsl_fused_linear_ce_forward_gemm(
    x_ptr: i64,
    w_ptr: i64,
    bias_ptr: i64,
    targets_ptr: i64,
    loss_out_ptr: i64,
    lse_out_ptr: i64,
    b: i64,
    s: i64,
    v: i64,
    h: i64,
    has_bias: i64,
) -> i64 {
    #[cfg(feature = "cuda")]
    {
        let rows = (b * s) as u64;
        if let Some(rc) = crate::cuda::os4_route::fused_lce_forward_gemm_os4(
            x_ptr as u64,
            w_ptr as u64,
            targets_ptr as u64,
            loss_out_ptr as u64,
            lse_out_ptr as u64,
            rows as usize,
            v as usize,
            h as usize,
            has_bias != 0,
        ) {
            FUSED_LCE_LAUNCH_COUNTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return rc;
        }
        let rc = crate::cuda::fused_ce_kernels::gemm_forward(
            x_ptr as u64,
            w_ptr as u64,
            bias_ptr as u64,
            targets_ptr as u64,
            loss_out_ptr as u64,
            lse_out_ptr as u64,
            rows,
            v as u64,
            h as u64,
            has_bias != 0,
        );
        if rc != 0 {
            crate::nsl_log!(ERROR, "fused-linear-ce", "nsl_fused_linear_ce_forward_gemm: failed rc={rc}");
            return -(rc as i64);
        }
        crate::cuda::inner::sync_after_kernel();
        FUSED_LCE_LAUNCH_COUNTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        0
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x_ptr, w_ptr, bias_ptr, targets_ptr, loss_out_ptr, lse_out_ptr, b, s, v, h,
            has_bias,
        );
        crate::nsl_log!(WARN, "fused-linear-ce", "nsl_fused_linear_ce_forward_gemm: compiled without cuda feature");
        -1
    }
}

/// GEMM-chunked backward. `dx [B*S, H]`, `dw [V, H]`, and (when `has_bias`)
/// `dbias [V]` must be ZEROED by the caller — chunks accumulate. dW/dbias
/// remain atomic/GEMM-order nondeterministic like the v1 kernels; the
/// backward scale is `grad_output / num_valid`, folded here on the host.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nsl_fused_linear_ce_backward_gemm(
    grad_output_bits: i64, // f32 bits packed into i64
    x_ptr: i64,
    w_ptr: i64,
    bias_ptr: i64,
    targets_ptr: i64,
    lse_ptr: i64,
    dx_out_ptr: i64,
    dw_out_ptr: i64,
    dbias_out_ptr: i64,
    b: i64,
    s: i64,
    v: i64,
    h: i64,
    num_valid: i64,
    has_bias: i64,
) -> i64 {
    backward_gemm(
        grad_output_bits,
        x_ptr,
        w_ptr,
        bias_ptr,
        targets_ptr,
        lse_ptr,
        dx_out_ptr,
        dw_out_ptr,
        dbias_out_ptr,
        b,
        s,
        v,
        h,
        num_valid,
        has_bias,
        1.0,
    )
}

/// [`nsl_fused_linear_ce_backward_gemm`] with the weight gradient ADDED,
/// times `dw_alpha` (f32 bits), into the tensor `dw_acc`: `dw_acc +=
/// dw_alpha · dlogitsᵀ x`. `dw_acc` is a weight's gradient-accumulation
/// buffer (a tied embedding's, `dw_alpha` the accumulation window's `1 /
/// N`), so no zeroed `[V, H]` scratch is allocated and no separate add
/// follows; it is not zeroed. Unlike the plain entry it takes the tensor,
/// not its data pointer: anything but a contiguous device f32 `[V, H]`
/// stops the program before it is written, and so does a failed GEMM (the
/// buffer would hold a partial sum). `dx` (and `dbias`) must be zeroed as
/// for the plain entry.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nsl_fused_linear_ce_backward_gemm_acc(
    grad_output_bits: i64,
    x_ptr: i64,
    w_ptr: i64,
    bias_ptr: i64,
    targets_ptr: i64,
    lse_ptr: i64,
    dx_out_ptr: i64,
    dw_acc: i64,
    dbias_out_ptr: i64,
    b: i64,
    s: i64,
    v: i64,
    h: i64,
    num_valid: i64,
    has_bias: i64,
    dw_alpha_bits: i64,
) -> i64 {
    let acc = crate::tensor::NslTensor::from_ptr_ref(dw_acc);
    #[cfg(feature = "cuda")]
    if acc.dtype == crate::tensor::DTYPE_INT8_FP16_BLK64 && acc.device > 0 {
        if let Some(rc) = crate::cuda::os4_route::fused_lce_backward_gemm_os4(
            f32::from_bits(grad_output_bits as u32),
            x_ptr as u64,
            w_ptr as u64,
            targets_ptr as u64,
            lse_ptr as u64,
            dx_out_ptr as u64,
            0,
            (b * s) as usize,
            v as usize,
            h as usize,
            num_valid,
            has_bias != 0,
            f32::from_bits(dw_alpha_bits as u32),
            true,
        ) {
            FUSED_LCE_LAUNCH_COUNTS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return rc;
        }
    }
    if acc.dtype != 1 || acc.device == 0 || !acc.is_contiguous() || acc.len != v * h {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!(
                "nsl_fused_linear_ce_backward_gemm_acc: the accumulator must be a contiguous device \
                 f32 tensor of {v} x {h} elements (got dtype {}, device {}, {} elements)",
                acc.dtype, acc.device, acc.len
            ),
        );
    }
    // The weight gradient is added per vocabulary chunk: a fresh accumulator
    // (`crate::accum_fresh`) is zeroed first.
    crate::accum_fresh::materialize(dw_acc);
    let rc = backward_gemm(
        grad_output_bits,
        x_ptr,
        w_ptr,
        bias_ptr,
        targets_ptr,
        lse_ptr,
        dx_out_ptr,
        acc.data as i64,
        dbias_out_ptr,
        b,
        s,
        v,
        h,
        num_valid,
        has_bias,
        f32::from_bits(dw_alpha_bits as u32),
    );
    if rc != 0 {
        crate::fatal::die(
            crate::fatal::Fatal::Cublas,
            &format!(
                "nsl_fused_linear_ce_backward_gemm_acc: the LM head's backward failed (rc {rc}) after it \
                 may have added part of the weight gradient into the accumulation buffer"
            ),
        );
    }
    rc
}

/// The fused LM head's forward that also computes its whole backward: the
/// training route for a head whose upstream gradient is known when the
/// forward runs (the compiler proves it is the loss seed; see
/// `nsl-codegen`'s `lce_grad_in_forward`).
///
/// Writes the per-row losses into `loss_out [B*S]` as
/// [`nsl_fused_linear_ce_forward_gemm`] does, the x gradient into the tensor
/// data `dx_out [B*S, H]` (f32, zeroed by the caller; 0 = no x gradient is
/// read), and ADDS `dw_alpha · dlogitsᵀ x` (f32 bits) into `dw_acc`, a
/// weight's gradient-accumulation buffer, as
/// [`nsl_fused_linear_ce_backward_gemm_acc`] does. `grad_bits` (f32 bits) is
/// the upstream gradient the forward assumes; the scale is `grad /
/// max(num_valid, 1)`, as the backward folds it. The backward of such a head
/// calls [`nsl_fused_lce_check_upstream_grad`] with the same bits.
///
/// Biasless heads, raw DEVICE pointers and f32 storage, as the `_gemm`
/// entries. Anything but a contiguous device f32 `[V, H]` accumulator stops
/// the program before it is written, and so does a failed launch (the buffer
/// would hold a partial sum).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nsl_fused_linear_ce_forward_gemm_grad(
    x_ptr: i64,
    w_ptr: i64,
    targets_ptr: i64,
    loss_out_ptr: i64,
    dx_out_ptr: i64,
    dw_acc: i64,
    b: i64,
    s: i64,
    v: i64,
    h: i64,
    num_valid: i64,
    grad_bits: i64,
    dw_alpha_bits: i64,
) -> i64 {
    let acc = crate::tensor::NslTensor::from_ptr_ref(dw_acc);
    let grad = f32::from_bits(grad_bits as u32);
    let dw_alpha = f32::from_bits(dw_alpha_bits as u32);
    #[cfg(feature = "cuda")]
    if acc.dtype == crate::tensor::DTYPE_INT8_FP16_BLK64 && acc.device > 0 {
        if let Some(rc) = crate::cuda::os4_route::fused_lce_forward_gemm_grad_os4(
            x_ptr as u64,
            w_ptr as u64,
            targets_ptr as u64,
            loss_out_ptr as u64,
            dx_out_ptr as u64,
            (b * s) as usize,
            v as usize,
            h as usize,
            num_valid,
            grad,
            dw_alpha,
        ) {
            use std::sync::atomic::Ordering::Relaxed;
            FUSED_LCE_LAUNCH_COUNTS[5].fetch_add(1, Relaxed);
            FUSED_LCE_LAUNCH_COUNTS[7].fetch_add(1, Relaxed);
            return rc;
        }
    }
    if acc.dtype != 1 || acc.device == 0 || !acc.is_contiguous() || acc.len != v * h {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!(
                "nsl_fused_linear_ce_forward_gemm_grad: the accumulator must be a contiguous device \
                 f32 tensor of {v} x {h} elements (got dtype {}, device {}, {} elements)",
                acc.dtype, acc.device, acc.len
            ),
        );
    }
    #[cfg(feature = "cuda")]
    {
        let rows = (b * s) as u64;
        // The backward's convention (`backward_gemm`).
        let scale = grad / (num_valid.max(1) as f32);
        // A fresh accumulator (`crate::accum_fresh`) is zero in value: the
        // head's first weight-gradient GEMM overwrites it.
        let dw_fresh = crate::accum_fresh::claim(dw_acc);
        let (rc, route) = crate::cuda::fused_ce_kernels::gemm_forward_grad(
            x_ptr as u64,
            w_ptr as u64,
            targets_ptr as u64,
            loss_out_ptr as u64,
            dx_out_ptr as u64,
            acc.data as u64,
            rows,
            v as u64,
            h as u64,
            scale,
            dw_alpha,
            dw_fresh,
        );
        if rc != 0 {
            crate::fatal::die(
                crate::fatal::Fatal::Cublas,
                &format!(
                    "nsl_fused_linear_ce_forward_gemm_grad: the LM head's forward failed (rc {rc}) after it \
                     may have added part of the weight gradient into the accumulation buffer"
                ),
            );
        }
        crate::cuda::inner::sync_after_kernel();
        use std::sync::atomic::Ordering::Relaxed;
        FUSED_LCE_LAUNCH_COUNTS[5].fetch_add(1, Relaxed);
        let slot = match route {
            crate::cuda::fused_ce_kernels::GradRoute::RowChunked => 6,
            crate::cuda::fused_ce_kernels::GradRoute::VocabChunked => 7,
        };
        FUSED_LCE_LAUNCH_COUNTS[slot].fetch_add(1, Relaxed);
        0
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x_ptr,
            w_ptr,
            targets_ptr,
            loss_out_ptr,
            dx_out_ptr,
            b,
            s,
            num_valid,
            grad,
            dw_alpha,
        );
        crate::fatal::cuda_not_compiled()
    }
}

/// Why the upstream gradient a head's backward received is not the one its
/// forward assumed, or `None` when they are the same value.
pub fn upstream_grad_mismatch(actual: f32, assumed: f32) -> Option<String> {
    (actual.to_bits() != assumed.to_bits()).then(|| {
        format!(
            "the fused LM head computed its gradient in the forward assuming an upstream gradient \
             of {assumed:e}, but its backward received {actual:e}: the weight gradient already added \
             into the accumulation buffer is wrong. This is a compiler defect (the plan proves the \
             upstream gradient is the loss seed); rebuild with NSL_LCE_GRAD_IN_FORWARD=0 to keep \
             the head's gradient in its backward, and report it"
        )
    })
}

/// The backward of a head whose gradient its forward computed
/// ([`nsl_fused_linear_ce_forward_gemm_grad`]): stops the program unless
/// the upstream gradient `grad_output` (a one-element tensor) is exactly
/// the value the forward assumed (`assumed_bits`, f32 bits).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_fused_lce_check_upstream_grad(grad_output: i64, assumed_bits: i64) {
    let actual = crate::tensor::nsl_tensor_item(grad_output) as f32;
    if let Some(why) = upstream_grad_mismatch(actual, f32::from_bits(assumed_bits as u32)) {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!("nsl_fused_lce_check_upstream_grad: {why}"),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn backward_gemm(
    grad_output_bits: i64,
    x_ptr: i64,
    w_ptr: i64,
    bias_ptr: i64,
    targets_ptr: i64,
    lse_ptr: i64,
    dx_out_ptr: i64,
    dw_out_ptr: i64,
    dbias_out_ptr: i64,
    b: i64,
    s: i64,
    v: i64,
    h: i64,
    num_valid: i64,
    has_bias: i64,
    dw_alpha: f32,
) -> i64 {
    let grad_output = f32::from_bits(grad_output_bits as u32);
    #[cfg(feature = "cuda")]
    {
        let rows = (b * s) as u64;
        if let Some(rc) = crate::cuda::os4_route::fused_lce_backward_gemm_os4(
            grad_output,
            x_ptr as u64,
            w_ptr as u64,
            targets_ptr as u64,
            lse_ptr as u64,
            dx_out_ptr as u64,
            dw_out_ptr as u64,
            rows as usize,
            v as usize,
            h as usize,
            num_valid,
            has_bias != 0,
            dw_alpha,
            false,
        ) {
            FUSED_LCE_LAUNCH_COUNTS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return rc;
        }
        // Same convention as the v1 backward kernel (emit_bwd_kernel):
        // scale = grad_output / num_valid, num_valid >= 1 guaranteed by the
        // caller (an all-ignore batch short-circuits upstream).
        let scale = grad_output / (num_valid.max(1) as f32);
        let rc = crate::cuda::fused_ce_kernels::gemm_backward(
            x_ptr as u64,
            w_ptr as u64,
            bias_ptr as u64,
            targets_ptr as u64,
            lse_ptr as u64,
            dx_out_ptr as u64,
            dw_out_ptr as u64,
            dbias_out_ptr as u64,
            rows,
            v as u64,
            h as u64,
            scale,
            has_bias != 0,
            dw_alpha,
        );
        if rc != 0 {
            crate::nsl_log!(ERROR, "fused-linear-ce", "nsl_fused_linear_ce_backward_gemm: failed rc={rc}");
            return -(rc as i64);
        }
        crate::cuda::inner::sync_after_kernel();
        FUSED_LCE_LAUNCH_COUNTS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        0
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            grad_output,
            x_ptr,
            w_ptr,
            bias_ptr,
            targets_ptr,
            lse_ptr,
            dx_out_ptr,
            dw_out_ptr,
            dbias_out_ptr,
            b,
            s,
            v,
            h,
            num_valid,
            has_bias,
            dw_alpha,
        );
        crate::nsl_log!(WARN, "fused-linear-ce", "nsl_fused_linear_ce_backward_gemm: compiled without cuda feature");
        -1
    }
}

#[cfg(test)]
mod v7_default_activation_tests {
    //! CFTP v7: the v6 default-on FFI dtype refusal is LIFTED.  By default,
    //! `dtype_tag != 0` proceeds straight to the kernel because all four
    //! v7 preconditions (GPU PTX cast, RTE rounding, cache reuse,
    //! re-measured V=49152 baselines) are satisfied and the wengert
    //! lowering inserts an explicit `nsl_tensor_to_{bf16,fp16}` op into
    //! the IR before the FFI is reached.
    //!
    //! `NSL_FUSED_LCE_REFUSE_NON_F32=1` remains respected as an opt-in
    //! diagnostic / safety override for confirming a suspected
    //! dtype-conformance regression without rebuilding the runtime.

    /// Tests serialize on this mutex so env-var manipulation does not race
    /// across parallel test threads.  std::env::set_var is not thread-safe.
    static ENV_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// RAII guard for the v7 diagnostic-override env var.
    struct EnvGuard {
        prev: Option<std::ffi::OsString>,
    }
    impl EnvGuard {
        fn set(value: Option<&str>) -> Self {
            let prev = std::env::var_os("NSL_FUSED_LCE_REFUSE_NON_F32");
            match value {
                Some(v) => unsafe { std::env::set_var("NSL_FUSED_LCE_REFUSE_NON_F32", v) },
                None => unsafe { std::env::remove_var("NSL_FUSED_LCE_REFUSE_NON_F32") },
            }
            EnvGuard { prev }
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => unsafe { std::env::set_var("NSL_FUSED_LCE_REFUSE_NON_F32", v) },
                None => unsafe { std::env::remove_var("NSL_FUSED_LCE_REFUSE_NON_F32") },
            }
        }
    }

    /// F32 (dtype_tag=0) MUST NOT trigger the refusal — this pins the
    /// byte-identity contract that the F32 fast path is never gated on
    /// env vars.
    #[test]
    fn f32_dtype_tag_never_refuses() {
        let _lk = ENV_MUTEX.lock().unwrap();
        let _g = EnvGuard::set(None);
        assert!(
            !super::refuse_non_f32_if_unsafe(0, "test"),
            "dtype_tag=0 must never refuse — F32 byte-identity contract"
        );
        // Even with the diagnostic override on, F32 must still proceed.
        let _g2 = EnvGuard::set(Some("1"));
        assert!(
            !super::refuse_non_f32_if_unsafe(0, "test"),
            "F32 byte-identity contract holds even with diagnostic override on"
        );
    }

    /// By default (no env var set), the v7 helper MUST allow dtype_tag=1/2
    /// through — the GPU PTX cast kernel + wengert-inserted precision_cast
    /// make the path safe without an opt-in.
    #[test]
    fn bf16_dtype_tag_activates_by_default() {
        let _lk = ENV_MUTEX.lock().unwrap();
        let _g = EnvGuard::set(None);
        assert!(
            !super::refuse_non_f32_if_unsafe(2, "test"),
            "v7 default: dtype_tag=2 (bf16) must proceed to the kernel"
        );
    }

    /// Mirror for fp16 (dtype_tag=1).
    #[test]
    fn fp16_dtype_tag_activates_by_default() {
        let _lk = ENV_MUTEX.lock().unwrap();
        let _g = EnvGuard::set(None);
        assert!(
            !super::refuse_non_f32_if_unsafe(1, "test"),
            "v7 default: dtype_tag=1 (fp16) must proceed to the kernel"
        );
    }

    /// Diagnostic-override path: NSL_FUSED_LCE_REFUSE_NON_F32=1 reinstates
    /// the v6 refusal for diagnosing a downstream regression without
    /// rebuilding the runtime.
    #[test]
    fn diagnostic_override_refuses_bf16_dtype_tag() {
        let _lk = ENV_MUTEX.lock().unwrap();
        let _g = EnvGuard::set(Some("1"));
        assert!(
            super::refuse_non_f32_if_unsafe(2, "test"),
            "NSL_FUSED_LCE_REFUSE_NON_F32=1 must reinstate the v6 refusal for dtype_tag=2"
        );
        assert!(
            super::refuse_non_f32_if_unsafe(1, "test"),
            "NSL_FUSED_LCE_REFUSE_NON_F32=1 must reinstate the v6 refusal for dtype_tag=1"
        );
    }

    /// Diagnostic-override applied at the forward FFI entry point: the
    /// short-circuit returns -1 BEFORE the launcher block, so null
    /// pointer args are safe.
    #[test]
    fn ffi_forward_honors_diagnostic_override() {
        let _lk = ENV_MUTEX.lock().unwrap();
        let _g = EnvGuard::set(Some("1"));
        let rc = super::nsl_fused_linear_ce_forward(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 2,
        );
        assert_eq!(
            rc, -1,
            "FFI must short-circuit with -1 when diagnostic override is set"
        );
    }

    /// Same for backward.
    #[test]
    fn ffi_backward_honors_diagnostic_override() {
        let _lk = ENV_MUTEX.lock().unwrap();
        let _g = EnvGuard::set(Some("1"));
        let rc = super::nsl_fused_linear_ce_backward(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 2,
        );
        assert_eq!(
            rc, -1,
            "backward FFI must short-circuit with -1 when diagnostic override is set"
        );
    }
}

#[cfg(test)]
mod upstream_grad_tests {
    use super::upstream_grad_mismatch;

    /// The check passes the assumed value only: not a neighbouring float,
    /// not another scale, not a NaN.
    #[test]
    fn only_the_assumed_value_passes() {
        assert_eq!(upstream_grad_mismatch(1.0, 1.0), None);
        assert!(upstream_grad_mismatch(0.5, 1.0).is_some());
        assert!(upstream_grad_mismatch(f32::from_bits(1.0f32.to_bits() + 1), 1.0).is_some());
        assert!(upstream_grad_mismatch(f32::NAN, 1.0).is_some());
        assert!(
            upstream_grad_mismatch(1.0, 0.5)
                .unwrap()
                .contains("NSL_LCE_GRAD_IN_FORWARD=0")
        );
    }
}

#[cfg(test)]
mod fused_target_tests {
    use super::{normalize_fused_targets, FUSED_IGNORE_INDEX};

    /// Every negative label becomes the one value the kernels skip, so the
    /// kernel and the lowering's `clamp(target + 1, 0, 1)` mask agree on
    /// which rows are ignored. In-range labels are untouched.
    #[test]
    fn negative_targets_become_the_ignore_index() {
        let mut targets = vec![0, 3, -1, -100, -7, 4, i64::MIN];
        assert_eq!(normalize_fused_targets(&mut targets, 5), Ok(()));
        assert_eq!(targets, vec![0, 3, -100, -100, -100, 4, -100]);
        assert_eq!(FUSED_IGNORE_INDEX, -100);
    }

    /// The first label at or above the vocabulary is reported with its row.
    #[test]
    fn a_target_at_or_above_the_vocabulary_is_reported() {
        let mut at_vocab = vec![0, 4, 5, 9];
        assert_eq!(normalize_fused_targets(&mut at_vocab, 5), Err((2, 5)));
        let mut last_class = vec![4, -1];
        assert_eq!(normalize_fused_targets(&mut last_class, 5), Ok(()));
    }

    /// `vocab <= 0` skips the range check and still rewrites negatives.
    #[test]
    fn a_non_positive_vocab_skips_the_range_check() {
        let mut targets = vec![1_000_000, -3];
        assert_eq!(normalize_fused_targets(&mut targets, 0), Ok(()));
        assert_eq!(targets, vec![1_000_000, -100]);
    }
}
