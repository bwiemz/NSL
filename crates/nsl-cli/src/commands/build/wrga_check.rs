//! `nsl check --wrga-analyze` / `--wrga-compare` command implementations.
//!
//! Both reuse `run_build_inner` against a per-process temp directory to drive
//! the only path that produces a `WrgaPlan`, then render the analyze/compare
//! report and clean up so `nsl check` stays side-effect-free.
//!
//! The `--wrga-target` / `--wrga-ablate` overrides and the `--wrga-compare`
//! plan-capture slot travel explicitly on [`nsl_codegen::WrgaCheckContext`]
//! (a field of `CompileOptions`), not via thread-locals: each function builds
//! its own `CompileOptions`, so the context is dropped when the function
//! returns — no leak into any in-process follow-on CLI invocation.

use std::path::PathBuf;
#[cfg(feature = "experimental-wrga")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "experimental-wrga")]
use super::normal::run_build_inner;

/// Build the explicit WRGA check-mode context from the CLI flags. `ablation` is
/// forwarded only when active so the normal (non-ablated) plan is unaffected.
#[cfg(feature = "experimental-wrga")]
fn wrga_check_context(
    wrga_target: Option<&str>,
    ablation: nsl_codegen::wrga::WrgaAblation,
    plan_capture: Option<Arc<Mutex<Option<nsl_codegen::wrga::WrgaPlan>>>>,
) -> nsl_codegen::WrgaCheckContext {
    nsl_codegen::WrgaCheckContext {
        target_override: wrga_target.map(str::to_string),
        ablation_override: ablation.is_active().then_some(ablation),
        plan_capture,
    }
}

/// WRGA paper §8.3: `nsl check --wrga-analyze` — run the WRGA pass on the
/// source and emit `WrgaPlan::render_report()` without leaving a `.o` behind.
///
/// Reuses the existing `run_build_inner` to do all the heavy lifting (multi-
/// file resolution, source-AD lowering, codegen, WRGA bridge) because that
/// path is the only one that produces a `WrgaPlan` today, and reimplementing
/// it would duplicate ~200 lines of multi-file orchestration. The build is
/// redirected at a per-process temp directory; the directory is deleted after
/// the report has been written, so `nsl check` remains side-effect-free from
/// the user's perspective.
///
/// `wrga_target` (optional) overrides the `target=` field on every
/// `@wrga(...)` decorator before codegen — so `--wrga-target h100` from the
/// CLI wins over any source-level `@wrga(target="a100")`. The override travels
/// on `opts.wrga.check.target_override` and is applied to `WrgaInputs` by the
/// CLI WRGA bridge (`pipeline::apply_wrga_check_overrides`).
///
/// `weights` is the `--weights` checkpoint, handed to the build exactly as
/// `nsl build --weights` hands it, so the report's spectral figures are the
/// ones a build would print. (It used to be dropped here: the report was the
/// same with and without it.)
///
/// Returns the process exit code: `0` on success, `2` on "no WRGA decorators
/// in source" (so CI can distinguish absence from compile failure), `1` on
/// any other error.
pub(crate) fn run_check_wrga_analyze(
    file: &PathBuf,
    report_path: &std::path::Path,
    wrga_target: Option<&str>,
    ablation: nsl_codegen::wrga::WrgaAblation,
    weights: Option<&std::path::Path>,
) -> i32 {
    #[cfg(not(feature = "experimental-wrga"))]
    {
        let _ = (file, report_path, wrga_target, ablation, weights);
        nsl_log::nsl_log!(ERROR, "nsl", "error: --wrga-analyze requires `--features experimental-wrga`");
        return 1;
    }
    #[cfg(feature = "experimental-wrga")]
    {
    // Pre-check: surface "no decorators" as exit 2 BEFORE running codegen.
    // The build path would silently report "no plan" with exit 0, which the
    // paper's `--wrga-analyze` contract treats as a distinct error class.
    let (_interner, _parse_result, analysis) = crate::pipeline::frontend_with_flags(file, false);
    let has_wrga_decorators = !analysis.wrga_configs.is_empty()
        || !analysis.freeze_configs.is_empty()
        || !analysis.adapter_configs.is_empty();
    if !has_wrga_decorators {
        nsl_log::nsl_log!(INFO, "nsl", 
            "nsl: --wrga-analyze: no @wrga / @freeze / @adapter decorators found in '{}'",
            file.display()
        );
        return 2;
    }

    // Redirect the build at a temp dir we own. Pre-create it so the linker has
    // a real path to drop the .o into, and so cleanup at the end is bounded.
    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("nsl_check");
    let temp_dir = match super::create_scratch_dir(&format!(
        "nsl_check_wrga_analyze_{}_{}",
        std::process::id(),
        stem
    )) {
        Ok(dir) => dir,
        Err(e) => {
            nsl_log::nsl_log!(ERROR, "nsl", "nsl: --wrga-analyze: could not create temp dir: {e}");
            return 1;
        }
    };
    let temp_obj = temp_dir.join(format!("{stem}.o"));

    // The target / ablation overrides travel explicitly on
    // `opts.wrga.check`; the WRGA bridge reads them when building `WrgaInputs`.
    // No capture slot — analyze renders via the `--wrga-report` path below.
    let opts = nsl_codegen::CompileOptions {
        source_ad: true,
        wrga: nsl_codegen::WrgaOptions {
            check: wrga_check_context(wrga_target, ablation, None),
            ..Default::default()
        },
        weights: nsl_codegen::WeightsOptions {
            file: weights.map(std::path::Path::to_path_buf),
            ..Default::default()
        },
        ..nsl_codegen::CompileOptions::default()
    };

    // We pass our temp_obj as `output`. emit_obj=true so the linker is
    // skipped. The single-file build path writes the object there; the
    // multi-file build path keeps its per-module objects in its own temp
    // dir. The source-adjacent .o cleanup below dates from when the
    // single-file path ignored `output` and wrote beside the source; it is
    // kept as a guard so `nsl check` stays side-effect-free.
    let source_adjacent_obj = file.with_file_name(format!("{stem}.o"));
    let source_adjacent_pre_existed = source_adjacent_obj.exists();

    run_build_inner(
        file,
        Some(temp_obj.clone()),
        true,   // emit_obj
        false,  // dump_ir
        true,   // quiet
        &opts,
        Some(report_path),

        // Milestone A: this build serves `nsl check --wrga-*`, so activation
        // reconciliation stays report-only (Check never hard-fails on it).
        nsl_codegen::pass_registry::Subcommand::Check,
    );

    // Cleanup: our owned temp dir, plus any source-adjacent .o that the build
    // path dropped. Never delete a source-adjacent .o that ALREADY existed
    // before the call — that would be a user-data loss bug.
    super::cleanup_temp_dir(&temp_dir);
    if !source_adjacent_pre_existed && source_adjacent_obj.exists() {
        let _ = std::fs::remove_file(&source_adjacent_obj);
    }
    0
    }
}

/// WRGA paper §8.3: `nsl check --wrga-compare` — run the WRGA pass on the
/// source and emit `WrgaPlan::render_compare_report()` (PEFT comparison
/// against LoRA / AdaLoRA / GaLore / ReFT) without leaving a `.o` behind.
///
/// Plumbing mirrors `run_check_wrga_analyze` exactly, except:
/// 1. `opts.wrga.check.plan_capture` is populated with a shared slot before
///    invoking the build, so the plan can be pulled back out after
///    `run_build_inner` returns (mirrors `CpdtOptions::plan_out`).
/// 2. `wrga_report` is passed as `None`, suppressing the normal analyze
///    report from appearing on stdout (we only want the compare report).
///
/// Returns the same exit-code shape as `run_check_wrga_analyze`: `0` on
/// success, `2` on "no WRGA decorators in source", `1` on any other error.
pub(crate) fn run_check_wrga_compare(
    file: &PathBuf,
    report_path: &std::path::Path,
    wrga_target: Option<&str>,
    ablation: nsl_codegen::wrga::WrgaAblation,
    weights: Option<&std::path::Path>,
) -> i32 {
    #[cfg(not(feature = "experimental-wrga"))]
    {
        let _ = (file, report_path, wrga_target, ablation, weights);
        nsl_log::nsl_log!(ERROR, "nsl", "error: --wrga-compare requires `--features experimental-wrga`");
        return 1;
    }
    #[cfg(feature = "experimental-wrga")]
    {
    if ablation.skip_spectral_allocation {
        nsl_log::nsl_log!(WARN, "nsl", 
            "nsl: --wrga-compare: warning — --wrga-ablate=spectral skips the stage that sizes \
             the adapters; the comparison table's WRGA row will show 0 parameters. Use \
             --wrga-analyze if you want the bare ablated plan."
        );
    }
    let (_interner, _parse_result, analysis) = crate::pipeline::frontend_with_flags(file, false);
    let has_wrga_decorators = !analysis.wrga_configs.is_empty()
        || !analysis.freeze_configs.is_empty()
        || !analysis.adapter_configs.is_empty();
    if !has_wrga_decorators {
        nsl_log::nsl_log!(INFO, "nsl", 
            "nsl: --wrga-compare: no @wrga / @freeze / @adapter decorators found in '{}'",
            file.display()
        );
        return 2;
    }

    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("nsl_check");
    let temp_dir = match super::create_scratch_dir(&format!(
        "nsl_check_wrga_compare_{}_{}",
        std::process::id(),
        stem
    )) {
        Ok(dir) => dir,
        Err(e) => {
            nsl_log::nsl_log!(ERROR, "nsl", "nsl: --wrga-compare: could not create temp dir: {e}");
            return 1;
        }
    };
    let temp_obj = temp_dir.join(format!("{stem}.o"));

    // Shared capture slot: the build path writes the produced `WrgaPlan` here
    // (via `capture_wrga_plan`), and we take it back out below to render the
    // comparison. Mirrors `CpdtOptions::plan_out`.
    let plan_capture: Arc<Mutex<Option<nsl_codegen::wrga::WrgaPlan>>> =
        Arc::new(Mutex::new(None));

    let opts = nsl_codegen::CompileOptions {
        source_ad: true,
        wrga: nsl_codegen::WrgaOptions {
            check: wrga_check_context(wrga_target, ablation, Some(plan_capture.clone())),
            ..Default::default()
        },
        weights: nsl_codegen::WeightsOptions {
            file: weights.map(std::path::Path::to_path_buf),
            ..Default::default()
        },
        ..nsl_codegen::CompileOptions::default()
    };

    let source_adjacent_obj = file.with_file_name(format!("{stem}.o"));
    let source_adjacent_pre_existed = source_adjacent_obj.exists();

    run_build_inner(
        file,
        Some(temp_obj.clone()),
        true,   // emit_obj
        false,  // dump_ir
        true,   // quiet
        &opts,
        None,   // wrga_report — suppress the analyze report; we render compare below

        // Milestone A: this build serves `nsl check --wrga-*`, so activation
        // reconciliation stays report-only (Check never hard-fails on it).
        nsl_codegen::pass_registry::Subcommand::Check,
    );

    // Belt-and-suspenders cleanup of artifacts. Same logic as the analyze path.
    super::cleanup_temp_dir(&temp_dir);
    if !source_adjacent_pre_existed && source_adjacent_obj.exists() {
        let _ = std::fs::remove_file(&source_adjacent_obj);
    }

    // Pull the captured plan out and render comparison.
    let captured = plan_capture.lock().ok().and_then(|mut g| g.take());
    let Some(plan) = captured else {
        nsl_log::nsl_log!(INFO, "nsl", 
            "nsl: --wrga-compare: codegen completed but no @train block with WRGA decorators \
             was compiled; nothing to compare"
        );
        return 2;
    };
    let report = plan.render_compare_report();
    if report_path == std::path::Path::new("-") {
        print!("{}", report);
    } else if let Err(e) = std::fs::write(report_path, &report) {
        nsl_log::nsl_log!(ERROR, "nsl", "nsl: --wrga-compare: could not write report: {e}");
        return 1;
    }
    0
    }
}
