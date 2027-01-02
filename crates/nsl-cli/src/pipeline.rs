//! Compiler-frontend plumbing shared by the command handlers: lex/parse/
//! semantic-analyze a file, and build WRGA / fused-CE codegen inputs.
//!
//! Extracted from main.rs; behavior is unchanged.

use std::path::{Path, PathBuf};
use std::process;

use nsl_codegen::CodegenError;
use nsl_errors::{Level, SourceMap};
use nsl_lexer::Interner;

#[cfg(feature = "experimental-wrga")]
pub(crate) fn frontend_with_flags(
    file: &PathBuf,
    linear_types: bool,
) -> (Interner, nsl_parser::ParseResult, nsl_semantic::AnalysisResult) {
    let (_, interner, parse_result, analysis) = frontend_with_source_map(file, linear_types);
    (interner, parse_result, analysis)
}

/// The single-file frontend, keeping the `SourceMap` the diagnostics were
/// rendered through so a later codegen error can be rendered the same way
/// ([`exit_on_codegen_error`]). Any lex/parse/semantic error has already
/// been reported and exited on when this returns.
pub(crate) fn frontend_with_source_map(
    file: &PathBuf,
    linear_types: bool,
) -> (SourceMap, Interner, nsl_parser::ParseResult, nsl_semantic::AnalysisResult) {
    frontend_with_source_map_formatted(file, linear_types, nsl_errors::OutputFormat::Tty)
}

pub(crate) fn frontend_with_source_map_formatted(
    file: &PathBuf,
    linear_types: bool,
    format: nsl_errors::OutputFormat,
) -> (SourceMap, Interner, nsl_parser::ParseResult, nsl_semantic::AnalysisResult) {
    let source = match std::fs::read_to_string(file) {
        Ok(s) => s,
        Err(e) => {
            let msg = format!("could not read file '{}': {e}", file.display());
            if format == nsl_errors::OutputFormat::Json {
                println!(
                    "{{\"ok\":false,\"status\":\"error\",\"file\":{},\"diagnostics\":[{{\"level\":\"error\",\"code\":null,\"rule\":\"cli.io\",\"message\":{},\"spans\":[]}}]}}",
                    serde_json::to_string(&file.display().to_string()).unwrap_or_default(),
                    serde_json::to_string(&msg).unwrap_or_default(),
                );
            } else {
                nsl_log::nsl_log!(ERROR, "cli", "error: {msg}");
            }
            process::exit(1);
        }
    };

    let mut source_map = SourceMap::new();
    let file_id = source_map.add_file(file.display().to_string(), source.clone());

    let mut interner = Interner::new();

    // Lex
    let (tokens, lex_errors) = nsl_lexer::tokenize(&source, file_id, &mut interner);

    // Parse
    let mut parse_result = nsl_parser::parse(&tokens, &mut interner);

    // Semantic analysis — thread linear_types so the M38a ownership walker runs.
    let analysis = crate::specialize::analyze_module(&mut parse_result.module, &mut interner, linear_types);

    let all_diags: Vec<&nsl_errors::Diagnostic> = lex_errors
        .iter()
        .chain(parse_result.diagnostics.iter())
        .chain(analysis.diagnostics.iter())
        .collect();
    let total_errors = all_diags.iter().filter(|d| d.level == Level::Error).count();

    if format == nsl_errors::OutputFormat::Json {
        if total_errors > 0 {
            let diags_json: Vec<String> = all_diags
                .iter()
                .map(|d| source_map.format_diagnostic_json(d))
                .collect();
            println!(
                "{{\"ok\":false,\"status\":\"error\",\"file\":{},\"diagnostics\":[{}]}}",
                serde_json::to_string(&file.display().to_string()).unwrap_or_default(),
                diags_json.join(","),
            );
            process::exit(1);
        }
    } else {
        for diag in &all_diags {
            source_map.emit_diagnostic_with_format(diag, format);
        }
        if total_errors > 0 {
            if format != nsl_errors::OutputFormat::Compact {
                nsl_log::nsl_log!(ERROR, "cli", "{total_errors} error(s) found");
            }
            process::exit(1);
        }
    }

    (source_map, interner, parse_result, analysis)
}

/// Report a codegen failure and exit(1). An error that knows where it was
/// raised (see `CodegenError::span`) is rendered through the source map the
/// way the frontend's own diagnostics are — `error: <message>`, then
/// `file:line:col` and the excerpt; the phase tag would only stutter there
/// (`error: codegen error: …`), and the excerpt already names the file. One
/// without a span, or whose span the map cannot locate, is the plain
/// `codegen error: <message>` line; `context`, when given, follows the
/// prefix (`codegen error in 'lib.nsl': …`) so a multi-module build still
/// names the module.
pub(crate) fn exit_on_codegen_error(
    source_map: &SourceMap,
    e: &CodegenError,
    context: Option<&str>,
) -> ! {
    exit_on_codegen_error_with_format(source_map, e, context, nsl_errors::OutputFormat::Tty)
}

pub(crate) fn exit_on_codegen_error_with_format(
    source_map: &SourceMap,
    e: &CodegenError,
    context: Option<&str>,
    format: nsl_errors::OutputFormat,
) -> ! {
    let restore = crate::unique_names::restore_text;
    if format == nsl_errors::OutputFormat::Json {
        let diag_json = match e.span {
            Some(span) if source_map.contains_span(span) => {
                let mut diag = e.to_diagnostic();
                diag.message = restore(&diag.message);
                diag.notes.iter_mut().for_each(|n| *n = restore(n));
                diag.labels.iter_mut().for_each(|l| l.message = restore(&l.message));
                source_map.format_diagnostic_json(&diag)
            }
            _ => {
                let message = restore(&e.to_string());
                let full = match context {
                    Some(ctx) => format!("codegen error {ctx}: {message}"),
                    None => format!("codegen error: {message}"),
                };
                format!(
                    "{{\"level\":\"error\",\"code\":null,\"rule\":\"codegen\",\"message\":{},\"spans\":[]}}",
                    serde_json::to_string(&full).unwrap_or_default()
                )
            }
        };
        println!("{{\"ok\":false,\"status\":\"error\",\"diagnostics\":[{diag_json}]}}");
        process::exit(1);
    }
    match e.span {
        Some(span) if source_map.contains_span(span) => {
            let mut diag = e.to_diagnostic();
            diag.message = restore(&diag.message);
            diag.notes.iter_mut().for_each(|n| *n = restore(n));
            diag.labels.iter_mut().for_each(|l| l.message = restore(&l.message));
            source_map.emit_diagnostic_with_format(&diag, format);
        }
        _ => {
            let message = restore(&e.to_string());
            match context {
                Some(ctx) => nsl_log::nsl_log!(ERROR, "cli", "codegen error {ctx}: {message}"),
                None => nsl_log::nsl_log!(ERROR, "cli", "codegen error: {message}"),
            }
            for note in &e.notes {
                nsl_log::nsl_log!(ERROR, "cli", "  = note: {}", restore(note));
            }
        }
    }
    process::exit(1)
}

/// `exit_on_codegen_error` with the `in '<path>'` context a multi-module
/// build uses to name the module that failed.
pub(crate) fn exit_on_codegen_error_in(source_map: &SourceMap, e: &CodegenError, module: &Path) -> ! {
    exit_on_codegen_error(source_map, e, Some(&format!("in '{}'", module.display())))
}

/// Convert WRGA decorator configs captured by nsl-semantic into the codegen-side
/// `WrgaInputs` newtype (Task 1 of WRGA bridge). Keeps nsl-codegen free of a
/// direct dependency on nsl-semantic.
pub(crate) fn module_data_to_wrga_inputs(
    m: &crate::loader::ModuleData,
    ctx: &nsl_codegen::WrgaCheckContext,
) -> nsl_codegen::WrgaInputs {
    #[cfg(not(feature = "experimental-wrga"))]
    {
        let _ = m;
        let mut inputs = nsl_codegen::WrgaInputs::default();
        nsl_cli::analysis_bridges::apply_wrga_check_overrides(&mut inputs, ctx);
        return inputs;
    }
    #[cfg(feature = "experimental-wrga")]
    {
    use nsl_codegen::{
        AdapterDecoratorConfig, AdapterKind, FreezeDecoratorConfig, WrgaDecoratorConfig,
        WrgaInputs,
    };
    let mut inputs = WrgaInputs {
        wrga: m
            .wrga_configs
            .iter()
            .map(|c| WrgaDecoratorConfig {
                mode: c.block.mode,
                budget: c.block.budget,
                target: c.target_name.clone(),
                layers: c.block.layers.clone(),
                custom_adapter: c.adapter_name.clone(),
            })
            .collect(),
        freeze: m
            .freeze_configs
            .iter()
            .map(|c| FreezeDecoratorConfig {
                exclude: c.exclude.clone(),
                include: c.include.clone(),
                scope: c.target.as_ref().map(|t| match t {
                    nsl_semantic::wrga::FreezeTarget::Binding { name, stmt } => {
                        nsl_codegen::FreezeScope::Binding { var: name.clone(), stmt: *stmt }
                    }
                    nsl_semantic::wrga::FreezeTarget::Model(m) => {
                        nsl_codegen::FreezeScope::Model(m.clone())
                    }
                }),
            })
            .collect(),
        adapter: m
            .adapter_configs
            .iter()
            .map(|c| AdapterDecoratorConfig {
                kind: match c.kind {
                    nsl_semantic::wrga::AdapterKind::Lora => AdapterKind::Lora,
                    nsl_semantic::wrga::AdapterKind::Ia3 => AdapterKind::Ia3,
                    nsl_semantic::wrga::AdapterKind::GatedLora => AdapterKind::GatedLora,
                },
                targets: c.targets.clone(),
                rank: c.rank,
                alpha: c.alpha,
            })
            .collect(),
        ablation: Default::default(),
        adapters_inherited: false,
    };
    nsl_cli::analysis_bridges::apply_wrga_check_overrides(&mut inputs, ctx);
    inputs
    }
}

/// Bind the program to its `-w` weights file: record the file's absolute
/// path, which the program opens when it starts, and what the whole program
/// (`modules`: every module of the build) writes to parameters after they
/// are loaded, which decides what the compiler may specialize on.
///
/// Only for a build that produces a program to run, and only when the file
/// came from `-w` / `--weights`: a file found through the source's
/// `load_safetensors(...)`, and any file given to `nsl check`, stays an
/// input to planning.
pub(crate) fn bind_weights_file(
    options: &mut nsl_codegen::CompileOptions,
    modules: &[&nsl_ast::Module],
    interner: &nsl_lexer::Interner,
    entry: nsl_codegen::pass_registry::Subcommand,
) {
    use nsl_codegen::pass_registry::Subcommand;
    if !options.weights.from_flag || !matches!(entry, Subcommand::Run | Subcommand::Build) {
        return;
    }
    let Some(file) = options.weights.file.as_ref() else {
        return;
    };
    let path = std::fs::canonicalize(file).unwrap_or_else(|_| file.clone());
    // A file that cannot be read is reported by the compile, which loads it
    // next; there is nothing to bind to.
    let Ok(stored) = nsl_codegen::weight_aware::read_stored_tensors(&path) else {
        return;
    };
    let resolve = |sym: nsl_ast::Symbol| interner.resolve(sym.0).unwrap_or("").to_string();
    let writes = nsl_codegen::weight_aware::analyze_weight_writes(modules, &resolve);
    options.weights.bind = Some(nsl_codegen::weight_aware::WeightBinding {
        path,
        writes,
        stored: std::sync::Arc::new(stored),
    });
}

/// `base` with the entry module's `@adapter` decorators handed down, for
/// compiling (or laying out the models of) a module the entry imports.
///
/// A model's constructor and methods are compiled with the module that
/// defines it, so an adapter on an imported model (the standard library's
/// `Linear`, or a model kept in its own file) has to be built there: that
/// compile reserves the adapter slot in the model's layout, fills it in the
/// constructor and rewrites the forward pass. Without the decorators it did
/// none of that, and the entry module's `@adapter` found no model to attach
/// to. Every compile of the build must agree on the layout, including the
/// throw-away ones that only collect an imported module's layouts.
pub(crate) fn options_for_imported_module(
    base: &nsl_codegen::CompileOptions,
    entry: &crate::loader::ModuleData,
) -> nsl_codegen::CompileOptions {
    #[allow(unused_mut)]
    let mut options = base.clone();
    #[cfg(feature = "experimental-wrga")]
    if !entry.adapter_configs.is_empty() {
        let adapter =
            module_data_to_wrga_inputs(entry, &nsl_codegen::WrgaCheckContext::default()).adapter;
        options.wrga.inputs = Some(nsl_codegen::WrgaInputs {
            adapter,
            adapters_inherited: true,
            ..Default::default()
        });
    }
    #[cfg(not(feature = "experimental-wrga"))]
    let _ = entry;
    options
}

/// CFTP §4.4 G3 (Sprint 2): bridge `@fused_lm_ce(...)` configs from
/// `AnalysisResult` into the codegen-side `FusedCeDecoratorConfig` newtype.
/// Mirrors `analysis_to_wrga_inputs` — keeps nsl-codegen free of a direct
/// nsl-semantic dependency.
// CFTP / CPKD / PCA / CSHA / checkpoint / WRGA decorator bridges moved to
// the lib-side `analysis_bridges` module so `profile::try_capture_real` can
// enrich its capture options from the same AnalysisResult it compiles.
// Re-exported here so the existing `crate::pipeline::analysis_to_*` bin call
// sites (standalone / shared_lib / check) keep resolving unchanged.
pub(crate) use nsl_cli::analysis_bridges::{
    analysis_to_checkpoint_policies, analysis_to_csha_configs, analysis_to_fused_ce_configs,
    analysis_to_fused_kl_ce_configs, analysis_to_pca_user_strategies, analysis_to_wrga_inputs,
};

/// Mirror of `analysis_to_fused_kl_ce_configs` for the multi-file path.
pub(crate) fn module_data_to_fused_kl_ce_configs(
    _m: &crate::loader::ModuleData,
) -> Vec<nsl_codegen::FusedKlCeDecoratorConfig> {
    #[cfg(not(feature = "experimental-cpkd"))]
    {
        Vec::new()
    }
    #[cfg(feature = "experimental-cpkd")]
    {
        _m.fused_kl_ce_configs
            .iter()
            .map(|c| nsl_codegen::FusedKlCeDecoratorConfig {
                enabled: c.enabled,
                vocab_size: c.vocab_size,
                student_hidden: c.hidden_size,
                teacher_hidden: c.teacher_hidden,
                batch_size: c.batch_size,
                seq_len: c.seq_len,
                vocab_tile: c.vocab_tile,
                distill_block_stmt_id: c.distill_block_stmt_id,
            })
            .collect()
    }
}

/// Mirror of `analysis_to_pca_user_strategies` for the multi-file path
/// that consumes `ModuleData` rather than `AnalysisResult`.
pub(crate) fn module_data_to_pca_user_strategies(
    m: &crate::loader::ModuleData,
) -> Vec<nsl_codegen::PcaUserStrategy> {
    m.pca_configs
        .iter()
        .map(|c| nsl_codegen::PcaUserStrategy::from_semantic_str(c.strategy.as_str()))
        .collect()
}

/// Mirror of `module_data_to_wrga_inputs` for `@fused_lm_ce` configs.
/// Used by multi-file paths that consume the entry module's `ModuleData`
/// rather than a single `AnalysisResult`.
pub(crate) fn module_data_to_fused_ce_configs(
    m: &crate::loader::ModuleData,
) -> Vec<nsl_codegen::FusedCeDecoratorConfig> {
    m.fused_ce_configs
        .iter()
        .map(|c| nsl_codegen::FusedCeDecoratorConfig {
            enabled: c.enabled,
            vocab_tile: c.vocab_tile,
            vocab_size: c.vocab_size,
            hidden_size: c.hidden_size,
            batch_size: c.batch_size,
            seq_len: c.seq_len,
            dtype: c.dtype.map(|d| match d {
                nsl_semantic::cftp::FusedCeDtypeHint::F32 => nsl_codegen::FusedCeDtypeHint::F32,
                nsl_semantic::cftp::FusedCeDtypeHint::F16 => nsl_codegen::FusedCeDtypeHint::F16,
                nsl_semantic::cftp::FusedCeDtypeHint::Bf16 => nsl_codegen::FusedCeDtypeHint::Bf16,
            }),
            // CFTP v10 (item 3): forward the AST NodeId so codegen can
            // dispatch the right decorator per train block.
            train_block_stmt_id: c.train_block_stmt_id,
        })
        .collect()
}

/// Mirror of `analysis_to_csha_configs` for multi-file paths that consume the
/// entry module's `ModuleData` rather than a single `AnalysisResult`.
pub(crate) fn module_data_to_csha_configs(
    _m: &crate::loader::ModuleData,
) -> std::collections::HashMap<String, nsl_semantic::csha::CshaConfig> {
    #[cfg(not(feature = "experimental-csha"))]
    {
        std::collections::HashMap::new()
    }
    #[cfg(feature = "experimental-csha")]
    {
        _m.csha_configs.iter().cloned().collect()
    }
}

/// Mirror of `analysis_to_checkpoint_policies` for multi-file paths that
/// consume the entry module's `ModuleData` rather than a single
/// `AnalysisResult`.
pub(crate) fn module_data_to_checkpoint_policies(
    m: &crate::loader::ModuleData,
) -> std::collections::HashMap<String, nsl_semantic::effects::CheckpointPolicy> {
    m.checkpoint_policies.clone()
}

#[cfg(test)]
mod checkpoint_decorator_cli_wireup_tests {
    //! Lock-in test for the phase2.6 <- main merge regression that silently
    //! dropped `ModuleData.csha_configs` + `ModuleData.checkpoint_policies`
    //! and the two corresponding `pipeline::*` helpers when taking main's
    //! refactored loader.rs. Without these helpers the per-model
    //! `@csha(disable|level|target)` decorator effects and ALL
    //! `@checkpoint(policy="full")` decorator effects silently no-op
    //! because the codegen-side consumers (stmt.rs train/grad extractors,
    //! compiler/kernel.rs CSHA training PTX backward) read empty maps.
    //!
    //! This test exists ONLY to prevent the regression from silently
    //! re-occurring; it asserts the helper return-type round-trips
    //! non-empty when the analysis has captured the decorator.
    //! Keep it minimal — full per-flag round-trip coverage lives in
    //! crates/nsl-semantic/tests/csha_decorator_binding.rs.
    use super::*;
    use nsl_errors::FileId;
    use nsl_lexer::Interner;

    fn analyze_source(src: &str) -> nsl_semantic::AnalysisResult {
        let mut interner = Interner::new();
        let (tokens, _lex_diags) = nsl_lexer::tokenize(src, FileId(0), &mut interner);
        let parse_result = nsl_parser::parse(&tokens, &mut interner);
        nsl_semantic::analyze(&parse_result.module, &mut interner)
    }

    /// Lock-in: `@checkpoint(policy="full")` on a fn body must flow from
    /// `AnalysisResult.checkpoint_policies` through
    /// `pipeline::analysis_to_checkpoint_policies` non-empty.  If this
    /// asserts empty, the loader->CompileOptions wiring has regressed
    /// (the codegen-side `WengertExtractor::with_checkpoint_policies`
    /// installer will silently no-op and `@checkpoint(policy="full")`
    /// will have zero effect on backward-pass codegen).
    #[test]
    fn checkpoint_full_policy_survives_pipeline_handoff() {
        let src = r#"
@checkpoint(policy="full")
fn forward_step(x: Tensor<[4, 16], f32>) -> Tensor<[4, 16], f32>:
    return x
"#;
        let analysis = analyze_source(src);
        let policies = analysis_to_checkpoint_policies(&analysis);
        assert!(
            !policies.is_empty(),
            "regression: @checkpoint(policy=\"full\") was captured by \
             semantic analysis ({} entry/entries) but pipeline helper \
             returned an empty map — the phase2.6<-main loader.rs merge \
             likely dropped ModuleData.checkpoint_policies again. \
             analysis.checkpoint_policies = {:?}",
            analysis.checkpoint_policies.len(),
            analysis.checkpoint_policies,
        );
    }

    /// Companion lock-in for the @csha decorator wiring (Sprint 2 — paper
    /// §6.2). Same regression class as the checkpoint case above:
    /// `ModuleData.csha_configs` was dropped along with checkpoint_policies
    /// in the merge, so per-model @csha overrides silently no-op.
    #[cfg(feature = "experimental-csha")]
    #[test]
    fn csha_decorator_survives_pipeline_handoff() {
        let src = r#"
@csha(level=2)
model Toy:
    layer lin: Linear<16, 16>

    fn forward(self, x: Tensor<[4, 16], f32>) -> Tensor<[4, 16], f32>:
        return self.lin(x)
"#;
        let analysis = analyze_source(src);
        let configs = analysis_to_csha_configs(&analysis);
        assert!(
            !configs.is_empty(),
            "regression: @csha(level=2) was captured by semantic analysis \
             ({} entry/entries) but pipeline helper returned an empty map. \
             analysis.csha_configs = {:?}",
            analysis.csha_configs.len(),
            analysis.csha_configs,
        );
    }
}
