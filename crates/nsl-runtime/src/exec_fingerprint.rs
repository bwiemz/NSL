//! Execution fingerprint — the compile-time flag set that decides training
//! arithmetic and compiler mode, carried into the checkpoint sidecar so a
//! resume cannot silently change it.
//!
//! WHY THIS EXISTS. Item 8 made training state resumable: `θ`, the optimizer
//! moments, the data position and every RNG stream are restored, and the
//! loader/seed checks in `checkpoint.rs` refuse a resume that would continue
//! into different data or a different dither stream. None of that covers the
//! **flags the program was compiled with**. `--source-ad` vs the tape,
//! `--deterministic`, `--dtype bf16-sr`, `--disable-fusion` and the fused
//! backward kernels all change the arithmetic that produced the checkpoint,
//! and they live on the command line — exactly where the seed lived before
//! item 8 guarded it. The documented resume workflow is "re-run the recipe
//! unchanged", so a dropped flag is a routine operator slip, and today it
//! resumes without a word.
//!
//! WHAT IS AND IS NOT A REFUSAL. Two classes, because treating them alike
//! would be wrong in both directions:
//!
//!   * **arithmetic** — refuse. Changing these mid-run means the second half
//!     of training is not a continuation of the first, and nothing downstream
//!     can tell.
//!   * **placement** — warn, do not refuse. `--transient-arena`,
//!     `--cuda-graphs`, `--checkpoint-blocks` and `--optim-state-offload`
//!     move bytes without changing the value computed; the arena's own
//!     byte-identity gate (`scripts/arena-parity.sh`) exists to certify
//!     exactly that. The production 1B recipe ships resume x
//!     `--optim-state-offload` as a supported workflow, so refusing it would
//!     break a validated recipe to enforce a property it does not violate.
//!
//! A warning that does not gate is not a guard — which is why the arithmetic
//! class aborts rather than printing. The placement class prints because the
//! change is legitimate and the operator still wants to know it happened.

use std::sync::Mutex;

/// The live program's fingerprint, installed by compiled `main()` before user
/// code runs. Empty when the program predates this call, which is why every
/// consumer treats "empty" as "unknown" rather than as a mismatch.
static EXEC_FINGERPRINT: Mutex<String> = Mutex::new(String::new());

/// Keys whose disagreement means the resumed run computes different numbers
/// than the run that wrote the checkpoint. Kept as an explicit list, not a
/// negation of the placement list, so a newly added key defaults to the
/// SILENT class only by deliberate omission from both.
//
// `dtype` is not here: it was the profile walker's cost dtype ("bf16" on every
// build), never the training arithmetic. Builds stopped emitting it with
// `act`; a checkpoint that still carries it is not compared on it.
const ARITHMETIC_KEYS: &[&str] = &[
    "ad", "det", "fusion", "fuse_rms", "fuse_wgrad", "zero", "zero_elem", "ws",
    "muon_bns", "muon_resmom", "lmhead",
    // bf16 activation storage (a train block's `precision="bf16"`): the
    // planned activations are rounded to bf16 where an f32 run keeps them.
    // Emitted only when bf16, so an f32 build and an older checkpoint agree
    // by both lacking it.
    "act",
    // The matmul family, promoted from environment variables 2026-09-02.
    //   mm        bf16 vs tf32 vs f32 operands -- different products.
    //   mmround   RNE vs SR -- a different cast, and SR re-dithers per launch.
    //   mmratio   WHICH gemms take the bf16 path at all.
    //   mmlt      cuBLASLt vs GemmEx -- a different kernel and reduction order.
    //   mmltws    the workspace cap FILTERS the heuristic's candidates, so it
    //             selects a different kernel and a different reduction order.
    //   mmlttune  timed first-use selection: with it on, plan choice depends on
    //             live machine state and is not reproducible ACROSS PROCESSES.
    //             It is in this class because it decides whether the other Lt
    //             keys mean anything, not because it is arithmetic itself.
    "mm", "mmround", "mmratio", "mmlt", "mmltws", "mmlttune",
    // The compile-time behavior-tier environment reads (roadmap A5): each
    // decides which kernel or reduction the compiled program carries, and
    // each was a word in the BUILD shell that no record captured.
    //   fa_mma        NSL_FA_FWD_MMA           mma.sync forward vs scalar
    //   lce_gemm      NSL_FUSED_LCE_GEMM       fused-CE GEMM vs unfused
    //   fase_sumsq    NSL_FASE_BATCH_SUMSQ     batched vs per-param sum-sq
    //   fase_override NSL_FASE_FUSED_OVERRIDE  the per-layer mode table
    //   csha_save     NSL_CSHA_DUMP_SAVE_STATE probe values in the saved
    //                 softmax state (corrupts the backward)
    // The RUNTIME-read half of the tier is `env_record.rs`.
    "fa_mma", "lce_gemm", "fase_sumsq", "fase_override", "csha_save",
    //   fase_flush    NSL_FASE_FLUSH_TAIL      0 = a run ending inside an
    //                 accumulation window drops its pending micro-batches
    //                 instead of stepping on them. Emitted only when 0.
    "fase_flush",
    // WGGO layer prune (#807): the train block's forward deletes these
    // blocks. Emitted only when a prune is requested, so an unpruned build
    // and an older checkpoint agree by both lacking them.
    //   prune_layers  --wggo-prune-layers, sorted
    //   prune_frac    --wggo-layer-prune-fraction and a digest of the
    //                 --wggo-weights file it ranks blocks by
    "prune_layers", "prune_frac",
    // `-w` value specialization: a digest of the content hashes of the
    // weights-file tensors the compiled code may depend on. Emitted only when
    // there are any (a build that specializes on nothing, and an older
    // checkpoint, agree by both lacking it). A resume under a program
    // specialized on other values is a different computation.
    "wspec",
    // `first_moment_dtype="bf16"`: the optimizer keeps its first moment in
    // bf16, a different optimizer state than the f32 one. Emitted only when
    // some train block asks for it (`m1=bf16`), so an f32 build and every
    // checkpoint written before the switch agree by both lacking it.
    "m1",
    // How trained parameters are stored and stepped: `bf16sr-ws` is the CSLA
    // mirror mode (`--param-dtype bf16-sr`, whose checkpoints save the f32
    // working view, so the `.nslm` dtype check cannot see it); the
    // train-block key `param_dtype=` records its own values. Emitted only
    // when not f32, so an f32 build and every older checkpoint agree by both
    // lacking it.
    "pdt",
    // `gemm_dtype="fp8"|"mxfp8"|"nvfp4"` (or a build with `NSL_MXFP8_GEMMS=1`):
    // the projection GEMMs multiply FP8 / MXFP8 / NVFP4 operands where a bf16
    // build multiplies bf16 ones. Emitted only when non-bf16 (`gemm=fp8`,
    // `gemm=mxfp8`, `gemm=nvfp4`), so a bf16 build and every older checkpoint
    // agree by both lacking it.
    "gemm",
];

/// Keys that move bytes without changing the value computed.
// `mmcache` is here, not in the arithmetic class, because the weight-cast
// cache is bit-preserving: a hit hands the GEMM the same bf16 image a fresh
// cast would have produced. That holds by INVARIANT rather than construction
// (four staleness classes in `cuda/bf16_cast_cache.rs`), and it costs ~2 GiB
// of pinned VRAM at 1B -- so a resume that flips it ON can OOM where the
// original run did not. Warn, and say what it costs.
const PLACEMENT_KEYS: &[&str] = &["arena", "graphs", "ckpt", "offload", "mmcache"];

/// Install the fingerprint. Called from compiled `main()`.
///
/// # Safety
/// `ptr` must point to `len` initialised bytes that stay valid for the call.
/// Codegen passes a `.rodata` string constant, so this holds for the life of
/// the process.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsl_set_exec_fingerprint(ptr: *const u8, len: i64) -> i64 {
    if ptr.is_null() || len <= 0 {
        return 0;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    let Ok(s) = std::str::from_utf8(bytes) else {
        return 0;
    };
    if let Ok(mut guard) = EXEC_FINGERPRINT.lock() {
        *guard = s.to_string();
    }
    0
}

/// The live fingerprint, or empty when the program never installed one.
pub fn exec_fingerprint() -> String {
    EXEC_FINGERPRINT.lock().map(|g| g.clone()).unwrap_or_default()
}

/// The fingerprint a checkpoint records and a resume compares: the installed
/// one with `mm=` naming the matmul mode this process DISPATCHES. The compiled
/// `mm` alone could say tf32 while an inherited `NSL_MATMUL_TF32=0` ran f32
/// cores (external review 2026-10-06). Save and resume resolve it the same
/// way -- `resolve_math_mode`, a pure function of the compiled config and the
/// environment -- so equal settings compare equal whether or not a GEMM has
/// run yet. A build without CUDA has no runtime override: the compiled value
/// stands.
pub fn effective_exec_fingerprint() -> String {
    let fp = exec_fingerprint();
    #[cfg(feature = "cuda")]
    let fp = with_mm(&fp, crate::cuda::cublas_inner::fingerprint_math_mode_name());
    fp
}

/// `fp` with the `mm` key's value replaced by `mm` (unchanged when absent).
#[cfg(any(feature = "cuda", test))]
pub(crate) fn with_mm(fp: &str, mm: &str) -> String {
    fp.split(',')
        .map(|seg| match seg.split_once('=') {
            Some(("mm", _)) => format!("mm={mm}"),
            _ => seg.to_string(),
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Split a `k=v,k=v` fingerprint into pairs. Unparseable segments are dropped
/// rather than guessed at: a malformed fingerprint must not manufacture a
/// mismatch on a key that does not exist.
fn parse(fp: &str) -> Vec<(&str, &str)> {
    fp.split(',')
        .filter_map(|seg| seg.split_once('='))
        .collect()
}

/// One disagreeing key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldDiff {
    pub key: String,
    pub saved: String,
    pub live: String,
}

/// Keys present in both fingerprints with different values, plus keys present
/// in exactly one (reported with `<absent>`), restricted to `class`.
pub fn diff(saved: &str, live: &str, class: &[&str]) -> Vec<FieldDiff> {
    let (s, l) = (parse(saved), parse(live));
    let mut out = Vec::new();
    for key in class {
        let sv = s.iter().find(|(k, _)| k == key).map(|(_, v)| *v);
        let lv = l.iter().find(|(k, _)| k == key).map(|(_, v)| *v);
        // Absent on BOTH sides is not a difference — it is a key this pair of
        // builds never emitted, which is the back-compatible case.
        if sv.is_none() && lv.is_none() {
            continue;
        }
        if sv != lv {
            out.push(FieldDiff {
                key: (*key).to_string(),
                saved: sv.unwrap_or("<absent>").to_string(),
                live: lv.unwrap_or("<absent>").to_string(),
            });
        }
    }
    out
}

/// Arithmetic-class disagreements — the refusal set.
pub fn arithmetic_diff(saved: &str, live: &str) -> Vec<FieldDiff> {
    diff(saved, live, ARITHMETIC_KEYS)
}

/// Placement-class disagreements — the warn set.
pub fn placement_diff(saved: &str, live: &str) -> Vec<FieldDiff> {
    diff(saved, live, PLACEMENT_KEYS)
}

/// Render diffs as `key: saved -> live` lines for an operator message.
pub fn render(diffs: &[FieldDiff]) -> String {
    diffs
        .iter()
        .map(|d| format!("    {}: checkpoint {} -> this run {}", d.key, d.saved, d.live))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    /// The checkpoint's `mm` names the dispatched mode; other keys stand.
    #[test]
    fn with_mm_replaces_only_the_matmul_mode() {
        let fp = "ad=source,mm=tf32,mmround=rne,dtype=bf16";
        assert_eq!(with_mm(fp, "f32"), "ad=source,mm=f32,mmround=rne,dtype=bf16");
        assert_eq!(with_mm("ad=source", "f32"), "ad=source", "absent stays absent");
    }

    /// The WGGO layer-prune keys refuse a resume across a prune change, and
    /// cost nothing to an unpruned resume of an older checkpoint: both lack
    /// them, which `diff` treats as agreement.
    #[test]
    fn a_layer_prune_change_refuses_and_an_unpruned_resume_does_not() {
        let unpruned = "ad=source,dtype=f32";
        let pruned = "ad=source,dtype=f32,prune_layers=blocks.1";
        assert!(super::arithmetic_diff(unpruned, unpruned).is_empty());
        for (saved, live) in [(unpruned, pruned), (pruned, unpruned)] {
            let d = super::arithmetic_diff(saved, live);
            assert!(d.iter().any(|f| f.key == "prune_layers"), "{saved} -> {live}: {d:?}");
        }
        let other = "ad=source,dtype=f32,prune_layers=blocks.2";
        assert!(super::arithmetic_diff(pruned, other).iter().any(|f| f.key == "prune_layers"));
        let frac_a = "ad=source,prune_frac=0.25-aaaa";
        let frac_b = "ad=source,prune_frac=0.25-bbbb";
        assert!(super::arithmetic_diff(frac_a, frac_b).iter().any(|f| f.key == "prune_frac"));
        for k in ["prune_layers", "prune_frac"] {
            assert!(!super::PLACEMENT_KEYS.contains(&k), "{k} must not merely warn");
        }
    }

    /// `first_moment_dtype="bf16"` is a different optimizer state: a resume
    /// across the switch refuses in both directions, and two f32 builds (no
    /// key on either side) agree.
    #[test]
    fn a_first_moment_dtype_change_refuses_a_resume() {
        let f32_build = "ad=source,dtype=f32";
        let bf16_build = "ad=source,dtype=f32,m1=bf16";
        for (saved, live) in [(f32_build, bf16_build), (bf16_build, f32_build)] {
            let d = super::arithmetic_diff(saved, live);
            assert!(d.iter().any(|f| f.key == "m1"), "{saved} -> {live}: {d:?}");
        }
        assert!(super::arithmetic_diff(f32_build, f32_build).is_empty());
        assert!(super::arithmetic_diff(bf16_build, bf16_build).is_empty());
        assert!(!super::PLACEMENT_KEYS.contains(&"m1"), "m1 must not merely warn");
    }

    /// The parameter storage is arithmetic: a resume from a CSLA bf16-sr
    /// checkpoint into an f32 build refuses, the reverse refuses, two of
    /// the normal-schedule modes refuse each other, and two f32 builds (no
    /// key on either side) agree.
    #[test]
    fn a_parameter_dtype_change_refuses_a_resume() {
        let f32_build = "ad=source,ws=1";
        let csla = "ad=source,ws=1,pdt=bf16sr-ws";
        let split = "ad=source,ws=1,pdt=bf16split";
        let master = "ad=source,ws=1,pdt=bf16master";
        for (saved, live) in [
            (csla, f32_build),
            (f32_build, csla),
            (split, master),
            (f32_build, split),
            (split, csla),
        ] {
            let d = super::arithmetic_diff(saved, live);
            assert!(d.iter().any(|f| f.key == "pdt"), "{saved} -> {live}: {d:?}");
        }
        for fp in [f32_build, csla, split] {
            assert!(super::arithmetic_diff(fp, fp).is_empty(), "{fp}");
        }
        assert!(
            !super::PLACEMENT_KEYS.contains(&"pdt"),
            "pdt must not merely warn"
        );
    }

    /// The projection-GEMM format is arithmetic: a resume from an MXFP8
    /// checkpoint into a bf16 build refuses, and the reverse; two bf16 builds
    /// (no key on either side) and two MXFP8 builds agree.
    #[test]
    fn a_gemm_dtype_change_refuses_a_resume() {
        let bf16 = "ad=source,ws=1,act=bf16";
        let mx = "ad=source,ws=1,act=bf16,gemm=mxfp8";
        for (saved, live) in [(mx, bf16), (bf16, mx)] {
            let d = super::arithmetic_diff(saved, live);
            assert!(
                d.iter().any(|f| f.key == "gemm"),
                "{saved} -> {live}: {d:?}"
            );
        }
        for fp in [bf16, mx] {
            assert!(super::arithmetic_diff(fp, fp).is_empty(), "{fp}");
        }
        assert!(
            !super::PLACEMENT_KEYS.contains(&"gemm"),
            "gemm must not merely warn"
        );
    }

    #[test]
    fn the_compile_time_environment_keys_are_arithmetic_class() {
        for k in ["fa_mma", "lce_gemm", "fase_sumsq", "fase_override", "csha_save", "fase_flush"] {
            assert!(super::ARITHMETIC_KEYS.contains(&k), "{k}");
            assert!(!super::PLACEMENT_KEYS.contains(&k), "{k}");
        }
    }


    #[test]
    fn matmul_arithmetic_keys_refuse_and_the_cache_key_only_warns() {
        // The classification IS the feature. Assert both directions: an
        // arithmetic key must appear in the refusal set and NOT in the warn
        // set, and the cache key the other way round. A key in neither class
        // is silently unguarded (the #519 doctrine), which is the failure this
        // pins against.
        let base = "mm=tf32,mmround=rne,mmratio=512,mmlt=0,mmltws=64,mmlttune=1,mmcache=0";
        for (live, key) in [
            ("mm=bf16,mmround=rne,mmratio=512,mmlt=0,mmltws=64,mmlttune=1,mmcache=0", "mm"),
            ("mm=tf32,mmround=sr,mmratio=512,mmlt=0,mmltws=64,mmlttune=1,mmcache=0", "mmround"),
            ("mm=tf32,mmround=rne,mmratio=256,mmlt=0,mmltws=64,mmlttune=1,mmcache=0", "mmratio"),
            ("mm=tf32,mmround=rne,mmratio=512,mmlt=1,mmltws=64,mmlttune=1,mmcache=0", "mmlt"),
            ("mm=tf32,mmround=rne,mmratio=512,mmlt=0,mmltws=128,mmlttune=1,mmcache=0", "mmltws"),
            ("mm=tf32,mmround=rne,mmratio=512,mmlt=0,mmltws=64,mmlttune=0,mmcache=0", "mmlttune"),
        ] {
            let a = arithmetic_diff(base, live);
            assert!(
                a.iter().any(|d| d.key == key),
                "{key} must be arithmetic-class (a resume MUST refuse)"
            );
            assert!(
                !placement_diff(base, live).iter().any(|d| d.key == key),
                "{key} must not be warn-only"
            );
        }

        // The cast cache is bit-preserving, so it warns rather than refusing --
        // but it must still be SEEN, because turning it on costs ~2 GiB of
        // pinned VRAM at 1B and can OOM a resume that previously fit.
        let cache_on = "mm=tf32,mmround=rne,mmratio=512,mmlt=0,mmltws=64,mmlttune=1,mmcache=1";
        assert!(
            placement_diff(base, cache_on).iter().any(|d| d.key == "mmcache"),
            "mmcache must be reported as a placement difference"
        );
        assert!(
            !arithmetic_diff(base, cache_on).iter().any(|d| d.key == "mmcache"),
            "mmcache must NOT abort a resume: it is bit-preserving"
        );
    }

    #[test]
    fn an_old_sidecar_without_the_matmul_keys_is_not_a_mismatch() {
        // Absent on BOTH sides is the back-compatible case. A sidecar written
        // before these keys existed must not start refusing resumes.
        let old = "ad=source,det=0";
        assert!(arithmetic_diff(old, old).is_empty());
        // Absent on ONE side IS a difference, and deliberately so: it means the
        // two builds disagree about whether the key exists.
        let new_fp = "ad=source,det=0,mm=bf16";
        assert!(arithmetic_diff(old, new_fp).iter().any(|d| d.key == "mm"));
    }
    use super::*;

    #[test]
    fn activation_storage_refuses_and_the_old_dtype_key_is_not_compared() {
        // A bf16-storage checkpoint resumed by an f32 build (or the reverse)
        // changes what is computed; an older checkpoint's `dtype=bf16` (the
        // profile walker's dtype, emitted by every build until `act` replaced
        // it) must not refuse a resume by a build that no longer emits it.
        let f32_old = "ad=source,dtype=bf16,mm=tf32";
        let f32_new = "ad=source,mm=tf32";
        let bf16_new = "ad=source,mm=bf16,act=bf16";
        assert!(arithmetic_diff(f32_old, f32_new).is_empty());
        assert!(placement_diff(f32_old, f32_new).is_empty());
        for (saved, live) in [(f32_new, bf16_new), (bf16_new, f32_new)] {
            assert!(arithmetic_diff(saved, live).iter().any(|d| d.key == "act"), "{saved} -> {live}");
        }
    }

    #[test]
    fn identical_fingerprints_have_no_diff() {
        let fp = "ad=source,det=1,dtype=f32";
        assert!(arithmetic_diff(fp, fp).is_empty());
        assert!(placement_diff(fp, fp).is_empty());
    }

    #[test]
    fn ad_mode_flip_is_arithmetic() {
        let d = arithmetic_diff("ad=source,det=1", "ad=tape,det=1");
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].key, "ad");
        assert_eq!((d[0].saved.as_str(), d[0].live.as_str()), ("source", "tape"));
    }

    #[test]
    fn offload_flip_is_placement_not_arithmetic() {
        // The shipped production-1B workflow resumes with --optim-state-offload
        // toggled. It must warn, never refuse.
        let (a, b) = ("ad=source,offload=0", "ad=source,offload=1");
        assert!(arithmetic_diff(a, b).is_empty());
        assert_eq!(placement_diff(a, b).len(), 1);
    }

    #[test]
    fn a_key_absent_from_both_sides_is_not_a_difference() {
        // Back-compat: a sidecar written before a key existed must not be
        // read as "that flag changed".
        assert!(arithmetic_diff("ad=source", "ad=source").is_empty());
    }

    #[test]
    fn a_key_present_on_one_side_only_is_reported() {
        let d = arithmetic_diff("ad=source", "ad=source,act=bf16");
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].saved, "<absent>");
        assert_eq!(d[0].live, "bf16");
    }

    #[test]
    fn malformed_segments_do_not_manufacture_diffs() {
        assert!(arithmetic_diff("ad=source,garbage", "ad=source,other").is_empty());
    }

    #[test]
    fn gemm_dtype_fp8_and_nvfp4_flips_are_arithmetic() {
        for (saved, live) in [
            ("ad=source,act=bf16", "ad=source,act=bf16,gemm=fp8"),
            ("ad=source,act=bf16,gemm=fp8", "ad=source,act=bf16,gemm=mxfp8"),
            ("ad=source,act=bf16,gemm=mxfp8", "ad=source,act=bf16,gemm=nvfp4"),
        ] {
            let d = arithmetic_diff(saved, live);
            assert_eq!(d.len(), 1, "expected 1 arithmetic diff for {saved} -> {live}");
            assert_eq!(d[0].key, "gemm");
        }
    }
}
