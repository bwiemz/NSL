//! `nsl check` — type-check / shape-check without running, with optional
//! token/AST/type dumps.
//!
//! Extracted verbatim from `main.rs`; behavior is unchanged.

use std::path::PathBuf;
use std::process;

use nsl_errors::{Level, SourceMap};
use nsl_lexer::Interner;
use crate::args::TrainingReportFormat;

fn print_check_json(
    ok: bool,
    file: &PathBuf,
    statements: usize,
    source_map: &SourceMap,
    diags: &[&nsl_errors::Diagnostic],
) {
    let status = if ok { "ok" } else { "error" };
    let rendered: Vec<String> = diags
        .iter()
        .map(|d| source_map.format_diagnostic_json(d))
        .collect();
    println!(
        "{{\"ok\":{ok},\"status\":\"{status}\",\"file\":{},\"statements\":{statements},\"diagnostics\":[{}]}}",
        serde_json::to_string(&file.display().to_string()).unwrap_or_default(),
        rendered.join(",")
    );
}

pub(crate) fn run_check_with_format(
    file: &PathBuf,
    dump_tokens: bool,
    dump_ast: bool,
    dump_types: bool,
    linear_types: bool,
    format: nsl_errors::OutputFormat,
) {
    let source = match std::fs::read_to_string(file) {
        Ok(s) => s,
        Err(e) => {
            let msg = format!("could not read file '{}': {e}", file.display());
            if format == nsl_errors::OutputFormat::Json {
                println!(
                    "{{\"ok\":false,\"status\":\"error\",\"file\":{},\"statements\":0,\"diagnostics\":[{{\"level\":\"error\",\"code\":null,\"rule\":\"cli.io\",\"message\":{},\"spans\":[]}}]}}",
                    serde_json::to_string(&file.display().to_string()).unwrap_or_default(),
                    serde_json::to_string(&msg).unwrap_or_default()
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

    if dump_tokens {
        for token in &tokens {
            println!("{:?}", token);
        }
    }

    if format != nsl_errors::OutputFormat::Json {
        for diag in &lex_errors {
            source_map.emit_diagnostic_with_format(diag, format);
        }
    }

    // Parse
    let parse_result = nsl_parser::parse(&tokens, &mut interner);

    if format != nsl_errors::OutputFormat::Json {
        for diag in &parse_result.diagnostics {
            source_map.emit_diagnostic_with_format(diag, format);
        }
    }

    if dump_ast {
        match serde_json::to_string_pretty(&parse_result.module) {
            Ok(json) => println!("{json}"),
            Err(e) => nsl_log::nsl_log!(ERROR, "cli", "error serializing AST: {e}"),
        }
    }

    // Imported names must exist in the modules they name.
    let stmt_count = parse_result.module.stmts.len() as usize;
    let missing = {
        let stmts = parse_result.module.arena.stmts(parse_result.module.stmts).to_vec();
        crate::loader::missing_imports(
            &parse_result.module.arena,
            &stmts,
            file,
            &mut interner,
            &mut |dep, interner| {
                let source = std::fs::read_to_string(dep).ok()?;
                let id = source_map.add_file(dep.display().to_string(), source.clone());
                let (tokens, lexed) = nsl_lexer::tokenize(&source, id, interner);
                let parsed = nsl_parser::parse(&tokens, interner);
                // A module that does not parse says nothing about its names.
                let broken = lexed.iter().chain(&parsed.diagnostics).any(|d| d.level == Level::Error);
                if broken {
                    return None;
                }
                let dep_stmts = parsed.module.arena.stmts(parsed.module.stmts).to_vec();
                Some((std::borrow::Cow::Owned(parsed.module.arena), dep_stmts))
            },
        )
    };
    if format != nsl_errors::OutputFormat::Json {
        for diag in &missing {
            source_map.emit_diagnostic_with_format(diag, format);
        }
    }

    // Semantic analysis (with ownership checking when --linear-types is active)
    let mut module = parse_result.module;
    let has_lex_or_parse_errors = lex_errors
        .iter()
        .chain(parse_result.diagnostics.iter())
        .any(|d| d.level == Level::Error);
    let has_imports = module.arena.stmts(module.stmts).iter().any(|&s| {
        matches!(
            module.arena.stmt_kind(s),
            nsl_ast::stmt::StmtKind::Import(_) | nsl_ast::stmt::StmtKind::FromImport(_)
        )
    });
    let can_use_incremental_check = !dump_tokens
        && !dump_ast
        && !dump_types
        && missing.is_empty()
        && !has_lex_or_parse_errors
        && !has_imports;
    let def_graph = if can_use_incremental_check {
        Some(nsl_semantic::incremental::DefGraph::build(&module, &interner))
    } else {
        None
    };

    if let Some(ref graph) = def_graph
        && let Some(cached) = crate::incremental_cache::load_check_record(file)
        && cached.clean
        && cached.linear_types == linear_types
        && !crate::incremental_cache::has_removed_defs(graph, &cached.graph)
    {
        let plan = graph.diff(&cached.graph);
        if plan.dirty_defs.is_empty() {
            if format == nsl_errors::OutputFormat::Json {
                print_check_json(true, file, stmt_count, &source_map, &[]);
            } else {
                println!(
                    "OK: {} checked successfully ({} statements)",
                    file.display(),
                    stmt_count
                );
            }
            return;
        }
        if plan.sig_changed_defs.is_empty() {
            let empty_imports = std::collections::HashMap::new();
            let empty_param_names = nsl_semantic::ImportedParamNames::default();
            let only_stmts: std::collections::HashSet<usize> = plan
                .dirty_defs
                .iter()
                .map(|id| graph.nodes[id.0 as usize].stmt_index)
                .collect();
            let (partial, _) = nsl_semantic::analyze_with_import_context_selective(
                &module,
                &mut interner,
                &empty_imports,
                &empty_param_names,
                linear_types,
                Some(&only_stmts),
            );
            let partial_errors = partial
                .diagnostics
                .iter()
                .filter(|d| d.level == Level::Error)
                .count();
            if partial_errors > 0 {
                if format == nsl_errors::OutputFormat::Json {
                    let diags: Vec<&nsl_errors::Diagnostic> = lex_errors
                        .iter()
                        .chain(parse_result.diagnostics.iter())
                        .chain(missing.iter())
                        .chain(partial.diagnostics.iter())
                        .collect();
                    print_check_json(false, file, stmt_count, &source_map, &diags);
                } else {
                    for diag in &partial.diagnostics {
                        source_map.emit_diagnostic_with_format(diag, format);
                    }
                    nsl_log::nsl_log!(ERROR, "cli", "{partial_errors} error(s) found");
                }
                process::exit(1);
            }
            if partial.diagnostics.is_empty()
                && partial.rewrites.is_empty()
                && partial.model_calls.is_empty()
            {
                crate::incremental_cache::save_check_record(
                    file,
                    &crate::incremental_cache::CachedCheckRecord {
                        graph: graph.to_cached_meta(),
                        linear_types,
                        clean: true,
                    },
                );
                if format == nsl_errors::OutputFormat::Json {
                    print_check_json(true, file, stmt_count, &source_map, &[]);
                } else {
                    println!(
                        "OK: {} checked successfully ({} statements)",
                        file.display(),
                        stmt_count
                    );
                }
                return;
            }
        }
    }

    let analysis = if has_imports {
        let (import_types, import_param_names, import_effects) =
            crate::loader::load_import_context(file, &module, &mut interner);
        crate::specialize::analyze_module_with_context(
            &mut module,
            &mut interner,
            &import_types,
            &import_param_names,
            &import_effects,
            linear_types,
        )
    } else {
        crate::specialize::analyze_module(&mut module, &mut interner, linear_types)
    };

    if format != nsl_errors::OutputFormat::Json {
        for diag in &analysis.diagnostics {
            source_map.emit_diagnostic_with_format(diag, format);
        }
    }

    if dump_types {
        println!("=== Type Map ===");
        let mut entries: Vec<_> = analysis.type_map.iter().collect();
        entries.sort_by_key(|(id, _)| id.0);
        for (id, ty) in entries {
            println!("  node {}: {}", id.0, nsl_semantic::types::display_type(ty));
        }
    }

    let all_diags: Vec<&nsl_errors::Diagnostic> = lex_errors
        .iter()
        .chain(parse_result.diagnostics.iter())
        .chain(missing.iter())
        .chain(analysis.diagnostics.iter())
        .collect();
    let total_errors = all_diags.iter().filter(|d| d.level == Level::Error).count();

    if total_errors > 0 {
        if format == nsl_errors::OutputFormat::Json {
            print_check_json(false, file, stmt_count, &source_map, &all_diags);
        } else {
            nsl_log::nsl_log!(ERROR, "cli", "{total_errors} error(s) found");
        }
        process::exit(1);
    } else {
        if let Some(ref graph) = def_graph
            && analysis.diagnostics.is_empty()
        {
            crate::incremental_cache::save_check_record(
                file,
                &crate::incremental_cache::CachedCheckRecord {
                    graph: graph.to_cached_meta(),
                    linear_types,
                    clean: true,
                },
            );
        }
        if format == nsl_errors::OutputFormat::Json {
            print_check_json(true, file, stmt_count, &source_map, &all_diags);
        } else {
            println!(
                "OK: {} checked successfully ({} statements)",
                file.display(),
                stmt_count
            );
        }
    }
}

/// Paper §9.3: parse the `--wrga-ablate=<flags>` value into a `WrgaAblation`.
///
/// Tokens: `wengert | roofline | spectral | fusion | memory | all | none`,
/// comma-separated. Whitespace around tokens is permitted. `all` sets every
/// skip flag; `none` is a no-op (default). Unknown tokens produce a single
/// distinct error message listing the valid set, so users get a clear hint
/// rather than a silent partial parse.
pub(crate) fn parse_wrga_ablation(
    s: &str,
) -> Result<nsl_codegen::wrga::WrgaAblation, String> {
    use nsl_codegen::wrga::WrgaAblation;
    let mut out = WrgaAblation::default();
    for raw in s.split(',') {
        let tok = raw.trim();
        match tok {
            "" | "none" => {}
            "wengert" => out.skip_wengert_pruning = true,
            "roofline" => out.skip_roofline_placement = true,
            "spectral" => out.skip_spectral_allocation = true,
            "fusion" => out.skip_fusion_integration = true,
            "memory" => out.skip_memory_planning = true,
            "all" => {
                out = WrgaAblation {
                    skip_wengert_pruning: true,
                    skip_roofline_placement: true,
                    skip_spectral_allocation: true,
                    skip_fusion_integration: true,
                    skip_memory_planning: true,
                };
            }
            other => {
                return Err(format!(
                    "unknown ablation flag '{other}' (valid: wengert, roofline, spectral, \
                     fusion, memory, all, none)"
                ));
            }
        }
    }
    Ok(out)
}

pub(crate) fn dispatch(args: crate::args::CheckArgs) {
    let crate::args::CheckArgs {
            file,
            dump_tokens,
            dump_ast,
            dump_types,
            shapes,
            perf,
            gpu,
            trace,
            linear_types,
            nan_analysis,
            deterministic,
            weight_analysis,
            weights,
            dead_weight_threshold,
            sparse_threshold,
            training_report,
            cep_search,
            cep_profile,
            cep_target,
            cep_out,
            cpkd_design_student,
            cpkd_target,
            wrga_analyze,
            wrga_target,
            wrga_compare,
            csha,
            csha_report,
            wrga_ablate,
            // Milestone A: consumed by activation_enforce, which reads argv
            // directly (see its module doc), so the typed values are unused.
            activation_report: _activation_report,
            allow_inert_requests: _allow_inert_requests,
            allow_unknown_decorators,
            format,
    } = args;

    crate::activation_enforce::apply_allow_unknown_decorators(allow_unknown_decorators);

            if cep_search && cep_profile {
                nsl_log::nsl_log!(ERROR, "cli", "error: --cep-search and --cep-profile are mutually exclusive");
                std::process::exit(1);
            }
            // CPKD Innovation 5: `--cpkd-design-student` is its own early-exit
            // mode; overlapping it with the CEP modes would silently pick
            // whichever dispatch runs first, so refuse instead.
            if cpkd_design_student.is_some() && (cep_search || cep_profile) {
                nsl_log::nsl_log!(ERROR, "cli", 
                    "error: --cpkd-design-student is mutually exclusive with --cep-search/--cep-profile"
                );
                std::process::exit(1);
            }
            // `--cpkd-target` only selects the GPU for the student-design
            // report; alone it would do nothing, so refuse (same doctrine as
            // `--gpu requires --perf` below).
            if cpkd_target.is_some() && cpkd_design_student.is_none() {
                nsl_log::nsl_log!(ERROR, "cli", "error: --cpkd-target requires --cpkd-design-student");
                std::process::exit(1);
            }
            // M37: `--trace` on `nsl check` was parsed-but-dormant for a long
            // time (users got silence and no trace file). Deferral must
            // refuse: fail loudly until compile-time trace synthesis exists.
            if trace.is_some() {
                nsl_log::nsl_log!(ERROR, "cli", 
                    "error: --trace is not implemented on `nsl check`; use \
                     `nsl debug <file.nsltrace> --export-chrome <out>` for runtime traces"
                );
                std::process::exit(1);
            }
            // M37: `--gpu` only selects the target for the `--perf` report;
            // alone it would do nothing, so refuse instead of silently
            // accepting it.
            if gpu.is_some() && !perf {
                nsl_log::nsl_log!(ERROR, "cli", "error: --gpu requires --perf");
                std::process::exit(1);
            }
            if wrga_analyze.is_some() && wrga_compare.is_some() {
                nsl_log::nsl_log!(ERROR, "cli", "error: --wrga-analyze and --wrga-compare are mutually exclusive");
                std::process::exit(1);
            }
            // Paper §9.3: `--wrga-ablate=<flags>` parses up front so an
            // invalid token errors out before we touch the codegen pipeline.
            // The parsed ablation is then forwarded into the analyze/compare
            // path via the same thread-local override pattern used for
            // `--wrga-target`.
            let parsed_ablation = match wrga_ablate.as_deref() {
                None => nsl_codegen::wrga::WrgaAblation::default(),
                Some(s) => match parse_wrga_ablation(s) {
                    Ok(abl) => abl,
                    Err(e) => {
                        nsl_log::nsl_log!(ERROR, "cli", "error: --wrga-ablate: {e}");
                        std::process::exit(1);
                    }
                },
            };
            if parsed_ablation.is_active() && wrga_analyze.is_none() && wrga_compare.is_none() {
                nsl_log::nsl_log!(ERROR, "cli", 
                    "error: --wrga-ablate requires --wrga-analyze or --wrga-compare"
                );
                std::process::exit(1);
            }
            // WRGA paper §8.3: `--wrga-analyze` short-circuits the check path
            // to emit just the WRGA compilation report (no .o, no shape trace,
            // no NaN analysis side effects). Mutually exclusive with CEP modes
            // since CEP early-exits above.
            if let Some(ref report_path) = wrga_analyze {
                std::process::exit(crate::commands::build::run_check_wrga_analyze(
                    &file,
                    report_path,
                    wrga_target.as_deref(),
                    parsed_ablation,
                    weights.as_deref(),
                ));
            }
            // WRGA paper §8.3: `--wrga-compare` — same dispatch shape as
            // `--wrga-analyze`, but renders the PEFT comparison report.
            if let Some(ref report_path) = wrga_compare {
                std::process::exit(crate::commands::build::run_check_wrga_compare(
                    &file,
                    report_path,
                    wrga_target.as_deref(),
                    parsed_ablation,
                    weights.as_deref(),
                ));
            }

            // CSHA (Sprint 3, paper §6.3): planner-only diagnostic on `nsl check`.
            // Mirrors `nsl run --csha[-report]` / `nsl build --csha[-report]` but
            // emits no kernels — runs the compile pipeline with the planner
            // wired in via `CompileOptions::csha_mode`/`csha_report` and
            // discards the resulting object bytes. The CSHA report fires
            // from inside `compile_train_block`, so files without a train
            // block produce a `note:` instead of a report.
            if csha_report || csha.is_some() {
                // Validate the mode string up front (matches Run/Build).
                if let Some(ref m) = csha
                    && !matches!(m.as_str(), "auto" | "boundary" | "pipeline" | "block" | "off" | "disable" | "disabled")
                {
                    nsl_log::nsl_log!(ERROR, "cli", 
                        "error: --csha value '{}' is not one of auto|boundary|pipeline|block|off",
                        m
                    );
                    process::exit(1);
                }
                let source = match std::fs::read_to_string(&file) {
                    Ok(s) => s,
                    Err(e) => {
                        nsl_log::nsl_log!(ERROR, "cli", "error: could not read file '{}': {e}", file.display());
                        process::exit(1);
                    }
                };
                // `--csha-report` without an explicit `--csha` defaults to
                // `auto` so the planner actually fires — mirrors the
                // CPDT/WRGA convention where `--<feature>-report` implies
                // the planner is on.
                let mode_str = csha.clone().unwrap_or_else(|| "auto".to_string());
                // Best-effort detection of whether the source has a train
                // block so we can emit a helpful `note:` when the planner
                // won't fire. Same quick scan `needs_multi_file` uses.
                let has_train_block = source.lines().any(|line| {
                    let t = line.trim();
                    if t.starts_with('#') || t.starts_with("//") { return false; }
                    t.starts_with("train(") || t.starts_with("train (")
                });
                if !has_train_block {
                    nsl_log::nsl_log!(INFO, "cli", 
                        "note: --csha-report: no `train(...)` block in {} — CSHA planner has nothing to do.",
                        file.display(),
                    );
                } else {
                    let mut opts = nsl_codegen::CompileOptions::default();
                    opts.csha.mode = Some(mode_str);
                    opts.csha.report = csha_report;
                    // Force source-AD so the train block lowers to a
                    // Wengert list (the planner runs against
                    // `extractor.wengert_list()`). Without this the
                    // tape-AD path bypasses CSHA entirely.
                    opts.source_ad = true;
                    // Drive the same compile entry the `nsl build` path
                    // uses (`compile_returning_plan`) so top-level
                    // `train(...)` blocks reach `compile_train_block`
                    // where the CSHA hook lives. The alternative
                    // `compile_module_with_imports_*` family stops
                    // after `compile_user_functions` and never runs
                    // `compile_main`, so top-level train blocks would
                    // silently skip the planner.
                    let mut csha_interner = Interner::new();
                    let mut csha_source_map = SourceMap::new();
                    let csha_file_id = csha_source_map
                        .add_file(file.display().to_string(), source.clone());
                    let (csha_tokens, csha_lex_diags) =
                        nsl_lexer::tokenize(&source, csha_file_id, &mut csha_interner);
                    if csha_lex_diags
                        .iter()
                        .any(|d| d.level == Level::Error)
                    {
                        nsl_log::nsl_log!(INFO, "cli", 
                            "note: --csha-report: lex errors prevented planner from running on {}",
                            file.display(),
                        );
                    } else {
                        let mut csha_parse = nsl_parser::parse(&csha_tokens, &mut csha_interner);
                        if csha_parse
                            .diagnostics
                            .iter()
                            .any(|d| d.level == Level::Error)
                        {
                            nsl_log::nsl_log!(INFO, "cli", 
                                "note: --csha-report: parse errors prevented planner from running on {}",
                                file.display(),
                            );
                        } else {
                            // Writes out `self.layer(x)` and the other
                            // short forms, as every compile does.
                            let csha_analysis = crate::specialize::analyze_module(
                                &mut csha_parse.module,
                                &mut csha_interner,
                                false, // linear_types not needed for the planner-only path
                            );
                            // Forward @csha decorator configs (Sprint 2)
                            // exactly the way `run_build_single` does.
                            opts.analysis.csha_configs = crate::pipeline::analysis_to_csha_configs(&csha_analysis);
                            // The planner runs as a side-effect inside
                            // `compile_train_block` (which sits inside
                            // `compile_user_functions` → `compile_main`)
                            // and emits its report to stderr BEFORE the
                            // rest of codegen. Downstream codegen often
                            // fails on `nsl check`'s minimal compile
                            // (e.g. unresolved optimizer stdlib symbols
                            // like `nsl_optim_sgd__sgd_step`) — we
                            // intentionally swallow those errors with a
                            // brief note so the CSHA report stays the
                            // headline output.
                            if let Err(e) = nsl_codegen::compile_returning_plan(
                                &csha_parse.module,
                                &csha_interner,
                                &csha_analysis.type_map,
                                false,
                                &opts,
                            ) {
                                nsl_log::nsl_log!(INFO, "cli", 
                                    "note: --csha-report: compile pipeline stopped after the planner ran (full codegen needs `nsl build`): {}",
                                    e.message,
                                );
                            }
                        }
                    }
                }
            }

            if cep_search || cep_profile {
                #[cfg(not(feature = "experimental-cep"))]
                {
                    let _ = (&cep_target, &cep_out);
                    nsl_log::nsl_log!(ERROR, "cli", "error: --cep-search / --cep-profile require `--features experimental-cep`");
                    std::process::exit(1);
                }
                #[cfg(feature = "experimental-cep")]
                {
                    let ov = nsl_codegen::cep::CliOverrides {
                        target: cep_target,
                        sparsity: None,
                        cep_out: if cep_search { cep_out } else { None },
                        cep_emit_weights: None,
                        cep_emit_source: None,
                    };
                    crate::commands::build::emit_pass_trace();
                    let code = if cep_search {
                        crate::commands::cep::run_cep_search(&file, &ov)
                    } else {
                        crate::commands::cep::run_cep_profile(&file, weights.as_deref(), &ov)
                    };
                    std::process::exit(code);
                }
            }
            if let Some(ref budget) = cpkd_design_student {
                #[cfg(not(feature = "experimental-cpkd"))]
                {
                    let _ = (budget, &cpkd_target);
                    nsl_log::nsl_log!(ERROR, "cli", "error: --cpkd-design-student requires `--features experimental-cpkd`");
                    std::process::exit(1);
                }
                #[cfg(feature = "experimental-cpkd")]
                std::process::exit(crate::commands::cpkd_design::run_cpkd_design(
                    &file,
                    budget,
                    cpkd_target.as_deref(),
                    weights.as_deref(),
                ));
            }
            if shapes {
                let src = match std::fs::read_to_string(&file) {
                    Ok(s) => s,
                    Err(e) => {
                        nsl_log::nsl_log!(ERROR, "cli", "error: could not read file '{}': {e}", file.display());
                        process::exit(1);
                    }
                };
                match nsl_cli::shape_debug::ShapeDebugInput::from_source(
                    &src,
                    &file.display().to_string(),
                ) {
                    Ok(input) => {
                        println!("{}", nsl_cli::shape_debug::format_trace(&input));
                        return;
                    }
                    Err(e) => {
                        nsl_log::nsl_log!(ERROR, "cli", "error: shape debug failed: {e}");
                        process::exit(1);
                    }
                }
            }
            crate::commands::check::run_check_with_format(
                &file,
                dump_tokens,
                dump_ast,
                dump_types,
                linear_types,
                format.into(),
            );

            // M37: `--perf` delegates to the predictive profile engine — the
            // exact same walk `nsl profile <file>` runs, with that command's
            // defaults (bf16, batch=1, seq=2048, fusion on). `--gpu` picks
            // the roofline target; without it we default to "h100" like
            // `nsl profile`. This only runs after `run_check` succeeded
            // (run_check exits non-zero on lex/parse/type errors), so the
            // report never renders for a broken file.
            if perf {
                let profile_args = nsl_cli::profile::ProfileArgs {
                    file: file.clone(),
                    target: gpu.clone().unwrap_or_else(|| "h100".to_string()),
                    dtype: "bf16".to_string(),
                    batch: 1,
                    seq: 2048,
                    dim: vec![],
                    fusion: true,
                    memory: false,
                    entry: "auto".to_string(),
                    json: false,
                    explain_wggo: false,
                    html: None,
                };
                match nsl_cli::profile::run_profile(&profile_args) {
                    Ok(report) => println!("{report}"),
                    Err(e) => {
                        nsl_log::nsl_log!(ERROR, "cli", "error: --perf: {e}");
                        nsl_log::nsl_log!(ERROR, "cli", 
                            "hint: for entry-point/dim/JSON control use `nsl profile {} --entry ...`",
                            file.display()
                        );
                        process::exit(1);
                    }
                }
            }

            if nan_analysis {
                // M45: Run compile-time NaN risk analysis via AST walker.
                // Re-lex/parse the file to get a Module + Interner for the walker.
                let source = std::fs::read_to_string(&file).unwrap_or_default();
                let mut nan_interner = Interner::new();
                let mut nan_source_map = SourceMap::new();
                let nan_file_id = nan_source_map.add_file(file.display().to_string(), source.clone());
                let (tokens, _) = nsl_lexer::tokenize(&source, nan_file_id, &mut nan_interner);
                let parse_result = nsl_parser::parse(&tokens, &mut nan_interner);

                let mut analyzer = nsl_semantic::nan_analysis::NanAnalyzer::new();
                analyzer.analyze_module(&parse_result.module, &nan_interner);

                if analyzer.diagnostics.is_empty() {
                    nsl_log::nsl_log!(INFO, "cli", "note: --nan-analysis: no NaN/Inf risks detected");
                } else {
                    nsl_log::nsl_log!(WARN, "cli", 
                        "note: --nan-analysis: {} warning(s) detected",
                        analyzer.diagnostics.len()
                    );
                    for diag in &analyzer.diagnostics {
                        nan_source_map.emit_diagnostic(diag);
                    }
                }
            }

            // M46: Determinism analysis — scan for non-deterministic ops
            if deterministic {
                let source = std::fs::read_to_string(&file).unwrap_or_default();
                let mut det_interner = Interner::new();
                let mut det_source_map = SourceMap::new();
                let det_file_id = det_source_map.add_file(file.display().to_string(), source.clone());
                let (tokens, _) = nsl_lexer::tokenize(&source, det_file_id, &mut det_interner);
                let parse_result = nsl_parser::parse(&tokens, &mut det_interner);

                let found = nsl_semantic::determinism::scan_module(&parse_result.module, &det_interner);

                let errors: Vec<_> = found.iter()
                    .filter(|d| d.level == nsl_errors::Level::Error)
                    .collect();
                let warnings: Vec<_> = found.iter()
                    .filter(|d| d.level == nsl_errors::Level::Warning)
                    .collect();

                if found.is_empty() {
                    nsl_log::nsl_log!(INFO, "cli", "note: --deterministic: no non-deterministic ops detected");
                } else {
                    nsl_log::nsl_log!(ERROR, "cli", 
                        "note: --deterministic: {} warning(s), {} error(s)",
                        warnings.len(),
                        errors.len()
                    );
                    for diag in &found {
                        det_source_map.emit_diagnostic(diag);
                    }
                    if !errors.is_empty() {
                        process::exit(1);
                    }
                }
            }

            // M52: Weight analysis report
            if weight_analysis {
                if let Some(ref weights_path) = weights {
                    let config = nsl_codegen::weight_aware::WeightAwareConfig {
                        dead_weight_threshold,
                        sparse_threshold,
                        ..Default::default()
                    };
                    match nsl_codegen::weight_aware::WeightMap::load(weights_path.as_path()) {
                        Ok(wmap) => {
                            nsl_codegen::weight_aware::print_weight_analysis_report(&wmap, &config);
                        }
                        Err(e) => {
                            nsl_log::nsl_log!(ERROR, "cli", "error: failed to load weights: {}", e);
                            process::exit(1);
                        }
                    }
                } else {
                    nsl_log::nsl_log!(ERROR, "cli", "error: --weight-analysis requires --weights <path>");
                    process::exit(1);
                }
            }

            // FASE: Training-pipeline decision audit
            if let Some(format) = training_report {
                let source = std::fs::read_to_string(&file).unwrap_or_default();
                let mut tr_interner = Interner::new();
                let mut tr_source_map = SourceMap::new();
                let tr_file_id = tr_source_map.add_file(file.display().to_string(), source.clone());
                let (tr_tokens, _) = nsl_lexer::tokenize(&source, tr_file_id, &mut tr_interner);
                let tr_parse = nsl_parser::parse(&tr_tokens, &mut tr_interner);
                let report = nsl_codegen::training_report::build_report(
                    &tr_parse.module,
                    &tr_interner,
                    file.as_path(),
                );
                match format {
                    TrainingReportFormat::Text => {
                        println!("{}", report);
                    }
                    TrainingReportFormat::Json => {
                        let json = serde_json::to_string_pretty(&report)
                            .expect("serialize training report");
                        println!("{}", json);
                    }
                }
            }
    // Item 2: `check` runs real codegen (e.g. `--csha auto` plans CSHA) but
    // never links, so without this the trace is silent on a path where passes
    // demonstrably ran.
    crate::commands::build::emit_pass_trace();

    // Milestone A: report-only on check — compile-scoped contracts reconcile
    // to OutOfScope here (check runs no full codegen), and the few
    // check-scoped ones stay warnings; `nsl check` answers "is this program
    // well-formed", never "did an optimizer fire".
    crate::activation_enforce::enforce_from_argv(
        nsl_codegen::pass_registry::Subcommand::Check,
    );
}
