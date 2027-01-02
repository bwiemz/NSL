//! The default `nsl build` path: single-file and multi-file object emit + link.
//!
//! `needs_multi_file` decides which path runs; `run_build` / `run_build_inner`
//! are the thin dispatchers other commands call. Extracted verbatim from the
//! former monolithic `build.rs`; behavior is unchanged.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process;

use nsl_errors::SourceMap;
use nsl_lexer::Interner;

use super::reports::{capture_wrga_plan, check_wrga_report_preconditions};

/// Check if a file has any import statements or train blocks by quick-scanning.
/// Train blocks need multi-file compilation because optimizer stdlib modules
/// are auto-imported.
pub(crate) fn needs_multi_file(file: &PathBuf) -> bool {
    if let Ok(source) = std::fs::read_to_string(file) {
        source.lines().any(|line| {
            let trimmed = line.trim();
            // Skip comments — they can contain import-like text
            if trimmed.starts_with('#') || trimmed.starts_with("//") {
                return false;
            }
            (trimmed.starts_with("from ") && trimmed.contains(" import "))
                || (trimmed.starts_with("import ") && trimmed.contains(" as "))
                || trimmed.starts_with("train(")
                || trimmed.starts_with("train (")
                || trimmed == "train"
                || trimmed.starts_with("train:")
                || trimmed.contains(" train(")
                || trimmed.contains(" train (")
                // CPKD: distill blocks auto-import optimizer stdlib modules
                // exactly like train blocks, so they must take the
                // multi-file path too.
                || trimmed.starts_with("distill(")
                || trimmed.starts_with("distill (")
                || trimmed == "distill"
                || trimmed.starts_with("distill:")
                || trimmed.contains(" distill(")
                || trimmed.contains(" distill (")
        })
    } else {
        false
    }
}

pub(crate) fn run_build(
    file: &PathBuf,
    output: Option<PathBuf>,
    emit_obj: bool,
    dump_ir: bool,
    options: &nsl_codegen::CompileOptions,
    wrga_report: Option<&std::path::Path>,
) {
    run_build_inner(
        file,
        output,
        emit_obj,
        dump_ir,
        false,
        options,
        wrga_report,
        nsl_codegen::pass_registry::Subcommand::Build,
    );
}

// Milestone A: `entry` names the subcommand this compile serves (`nsl run`
// funnels through here via build_to_temp), so activation reconciliation can
// scope contracts correctly. Enforcement fires inside single/multi right
// after codegen succeeds and BEFORE any artifact is written — an inert
// request must not leave a fresh executable behind.
#[allow(clippy::too_many_arguments)] // CLI dispatcher, not a library API
pub(crate) fn run_build_inner(
    file: &PathBuf,
    output: Option<PathBuf>,
    emit_obj: bool,
    dump_ir: bool,
    quiet: bool,
    options: &nsl_codegen::CompileOptions,
    wrga_report: Option<&std::path::Path>,
    entry: nsl_codegen::pass_registry::Subcommand,
) {
    if needs_multi_file(file) {
        run_build_multi(file, output, emit_obj, dump_ir, quiet, options, wrga_report, entry);
    } else {
        run_build_single(file, output, emit_obj, dump_ir, quiet, options, wrga_report, entry);
    }
}

/// Single-file build (backward compatible, fast path).
#[allow(clippy::too_many_arguments)] // CLI dispatcher, not a library API
fn run_build_single(
    file: &PathBuf,
    output: Option<PathBuf>,
    emit_obj: bool,
    dump_ir: bool,
    quiet: bool,
    options: &nsl_codegen::CompileOptions,
    wrga_report: Option<&std::path::Path>,
    entry: nsl_codegen::pass_registry::Subcommand,
) {
    let (source_map, interner, parse_result, analysis) =
        crate::pipeline::frontend_with_source_map(file, options.linear_types_enabled);

    // Task 3 (B.1): fail fast if --wrga-report is used without --source-ad
    // when decorators are present — the old silent-notice behaviour was
    // confusing.
    check_wrga_report_preconditions(&analysis, wrga_report, options);

    // Task 1 (WRGA bridge): forward decorator configs captured by nsl-semantic.
    let mut options = options.clone();
    options.wrga.inputs =
        Some(crate::pipeline::analysis_to_wrga_inputs(&analysis, &options.wrga.check));
    options.analysis.fused_ce_configs = crate::pipeline::analysis_to_fused_ce_configs(&analysis);
    options.analysis.fused_kl_ce_configs = crate::pipeline::analysis_to_fused_kl_ce_configs(&analysis);
    options.analysis.pca_user_strategies = crate::pipeline::analysis_to_pca_user_strategies(&analysis);
    // Sprint 2 (paper §6.2): forward @csha decorator configs so per-model
    // disable/level/target overrides take effect on the multi-module path.
    options.analysis.csha_configs = crate::pipeline::analysis_to_csha_configs(&analysis);
    // Cycle-10 §5.3 Task 6: route @checkpoint(policy=...) policies from
    // EffectChecker into CompileOptions so WengertExtractor::with_checkpoint_policies
    // can stamp the prologue + emit a PrologueRecompute marker.
    options.checkpoint.policies = crate::pipeline::analysis_to_checkpoint_policies(&analysis);
    // M62 Task 6: route weight_index_map from semantic analysis into codegen so
    // compile_export_model_methods can resolve self.<field> → weight-array index.
    options.weights.index_map = analysis.weight_index_map.clone();
    // `-w`: the program runs with the file's values (see `bind_weights_file`).
    crate::pipeline::bind_weights_file(&mut options, &[&parse_result.module], &interner, entry);
    // Item 5: constructor-argument folding — dims for parameterized
    // submodule weights (`randn([d_model, d_ff])` under `Ctor(512, 1408)`),
    // which literal-only collection cannot derive. Routed through the
    // imported-dims channel; entry_points merges it field-level under the
    // local collection.
    nsl_codegen::ctor_fold::fold_constructor_dims(&[&parse_result.module], &interner)
        .merge_into(
            &mut options.imported_model.field_dims,
            &mut options.imported_model.field_values,
            &mut options.imported_model.tensor_fields_without_dims,
        );
    let options = &options;

    // M45: Run compile-time NaN risk analysis before codegen if --nan-analysis is set.
    if options.diagnostics.nan_analysis {
        let mut analyzer = nsl_semantic::nan_analysis::NanAnalyzer::new();
        analyzer.analyze_module(&parse_result.module, &interner);
        if analyzer.diagnostics.is_empty() {
            nsl_log::nsl_log!(INFO, "cli", "note: --nan-analysis: no NaN/Inf risks detected");
        } else {
            nsl_log::nsl_log!(WARN, "cli", 
                "note: --nan-analysis: {} warning(s) detected",
                analyzer.diagnostics.len()
            );
            for diag in &analyzer.diagnostics {
                source_map.emit_diagnostic(diag);
            }
        }
    }

    // Incremental split per-definition codegen fast path (single-file builds)
    if wrga_report.is_none() && !emit_obj && !dump_ir && !options.fusion.report {
        match crate::incremental_cache::prepare_split_objects(
            file,
            &parse_result.module,
            &interner,
            &analysis.type_map,
            options,
            nsl_codegen::incremental::HarnessMode::Build,
            dump_ir,
        ) {
            Ok(Some(split)) => {
                if split.rebuilt_harness {
                    crate::activation_enforce::enforce_from_argv(entry);
                }
                let exe_path = if let Some(out) = output {
                    out
                } else {
                    nsl_codegen::linker::default_output_path(file)
                };
                crate::commands::build::emit_pass_trace();
                match nsl_codegen::linker::link_multi(&split.obj_paths, &exe_path) {
                    Ok(()) => {
                        split.save_meta(&[]);
                        if !quiet {
                            println!("Built {}", exe_path.display());
                        }
                        return;
                    }
                    Err(e) => {
                        nsl_log::nsl_log!(ERROR, "cli", "link error: {e}");
                        process::exit(1);
                    }
                }
            }
            Ok(None) => {}
            Err(e) => crate::pipeline::exit_on_codegen_error(&source_map, &e, None),
        }
    }

    // Codegen
    let (obj_bytes, wrga_plan) = match nsl_codegen::compile_returning_plan(
        &parse_result.module,
        &interner,
        &analysis.type_map,
        dump_ir,
        options,
    ) {
        Ok((bytes, plan)) => (bytes, plan),
        Err(e) => crate::pipeline::exit_on_codegen_error(&source_map, &e, None),
    };

    // Milestone A: reconcile requested surfaces against the disposition log
    // BEFORE any artifact is written — an unsatisfied request exits here and
    // leaves nothing behind that looks freshly built.
    crate::activation_enforce::enforce_from_argv(entry);

    // WRGA Milestone B.1: emit `WrgaPlan::render_report()` if --wrga-report was set.
    // Also offer the plan to the CLI-side capture slot (`--wrga-compare`).
    capture_wrga_plan(&wrga_plan, &options.wrga.check);
    if let Some(report_path) = wrga_report {
        match &wrga_plan {
            Some(p) => {
                #[cfg(feature = "experimental-wrga")]
                let report = p.render_report();
                #[cfg(not(feature = "experimental-wrga"))]
                let report = {
                    let _ = p;
                    "WRGA report requires `--features experimental-wrga`\n".to_string()
                };
                if report_path == std::path::Path::new("-") {
                    print!("{}", report);
                } else if let Err(e) = std::fs::write(report_path, &report) {
                    nsl_log::nsl_log!(ERROR, "cli", "error: could not write WRGA report: {e}");
                    process::exit(1);
                }
            }
            None => {
                nsl_log::nsl_log!(INFO, "nsl", 
                    "nsl: --wrga-report requested but no @train block with WRGA decorators was compiled"
                );
            }
        }
    }

    // Determine output paths
    let stem = file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_else(|| {
            nsl_log::nsl_log!(ERROR, "cli", "error: invalid input filename '{}'", file.display());
            process::exit(1);
        });
    // Where the object goes. With `--emit-obj` it IS the artifact: `-o` when
    // given (this used to be ignored), else `<stem>.o` beside the source.
    // Otherwise it is an intermediate of the link and goes in this process's
    // scratch directory, as the multi-file path's objects do: it used to be
    // written beside the source too, so a failed link left it in the source
    // tree and two builds of the same file wrote the same path.
    let (obj_path, scratch_dir) = if emit_obj {
        let path = output.clone().unwrap_or_else(|| file.with_file_name(format!("{stem}.o")));
        (path, None)
    } else {
        let dir = super::create_scratch_dir(&format!("nsl_build_{}", std::process::id()))
            .unwrap_or_else(|e| {
                nsl_log::nsl_log!(ERROR, "cli", "error: could not create temp dir: {e}");
                process::exit(1);
            });
        (dir.join(format!("{stem}.o")), Some(dir))
    };

    // Write object file
    if let Err(e) = std::fs::write(&obj_path, &obj_bytes) {
        nsl_log::nsl_log!(ERROR, "cli", "error: could not write object file '{}': {e}", obj_path.display());
        process::exit(1);
    }

    crate::commands::build::emit_pass_trace();
    if emit_obj {
        if !quiet { println!("Wrote {}", obj_path.display()); }
        return;
    }

    // Link
    let exe_path = if let Some(out) = output {
        out
    } else {
        nsl_codegen::linker::default_output_path(file)
    };

    crate::commands::build::emit_pass_trace();
    match nsl_codegen::linker::link(&obj_path, &exe_path) {
        Ok(()) => {
            if let Some(dir) = &scratch_dir {
                super::cleanup_temp_dir(dir);
            }
            if !quiet { println!("Built {}", exe_path.display()); }
        }
        Err(e) => {
            // The scratch directory goes at exit, as on every failure path;
            // NSL_KEEP_TEMP=1 keeps it for inspecting the object.
            nsl_log::nsl_log!(ERROR, "cli", "link error: {e}");
            process::exit(1);
        }
    }
}

/// Multi-file build with module system.
#[allow(clippy::too_many_arguments)] // CLI dispatcher, not a library API
fn run_build_multi(
    file: &std::path::Path,
    output: Option<PathBuf>,
    emit_obj: bool,
    dump_ir: bool,
    quiet: bool,
    options: &nsl_codegen::CompileOptions,
    wrga_report: Option<&std::path::Path>,
    entry: nsl_codegen::pass_registry::Subcommand,
) {
    let mut entry_wrga_plan: Option<nsl_codegen::wrga::WrgaPlan> = None;
    let mut source_map = SourceMap::new();
    let mut interner = Interner::new();

    // Load and analyze all modules
    let graph = match crate::loader::load_all_modules(file, &mut source_map, &mut interner) {
        Ok(g) => g,
        Err(e) => {
            nsl_log::nsl_log!(ERROR, "cli", "error: {e}");
            process::exit(1);
        }
    };

    let temp_dir = super::create_scratch_dir(&format!("nsl_build_{}", std::process::id()))
        .unwrap_or_else(|e| {
            nsl_log::nsl_log!(ERROR, "cli", "error: could not create temp dir: {e}");
            process::exit(1);
        });

    // Milestone A (path-divergence fix): `--nan-analysis` ran only on
    // `run_build_single` — a multi-file build accepted the flag and emitted
    // neither warnings nor the "no risks" note. Analyze the ENTRY module
    // only, exactly like the single-file path: review showed that running
    // one analyzer over the whole graph both surfaces stdlib-internal
    // warnings the user cannot act on and bleeds module-level value
    // constraints across modules (NanAnalyzer saves/restores state per fn
    // body, not per module).
    if options.diagnostics.nan_analysis {
        let mut analyzer = nsl_semantic::nan_analysis::NanAnalyzer::new();
        analyzer.analyze_module(&graph.modules[&graph.entry].ast, &interner);
        if analyzer.diagnostics.is_empty() {
            nsl_log::nsl_log!(INFO, "cli", "note: --nan-analysis: no NaN/Inf risks detected");
        } else {
            nsl_log::nsl_log!(WARN, "cli", 
                "note: --nan-analysis: {} warning(s) detected",
                analyzer.diagnostics.len()
            );
            for diag in &analyzer.diagnostics {
                source_map.emit_diagnostic(diag);
            }
        }
    }

    let mut obj_files: Vec<PathBuf> = Vec::new();

    // `-w`: the program runs with the file's values. What it may be
    // specialized on is decided over every module, and every module is
    // compiled with the same decision (see `bind_weights_file`).
    let bound_options = {
        let mut bound = options.clone();
        let all_modules: Vec<&nsl_ast::Module> =
            graph.dep_order.iter().map(|p| &graph.modules[p].ast).collect();
        crate::pipeline::bind_weights_file(&mut bound, &all_modules, &interner, entry);
        // A module reads fields that another one stores into.
        bound.imported_model.stored_fields =
            nsl_codegen::stored_field_names(&all_modules, &interner);
        bound
    };
    let options = &bound_options;

    // What the modules the entry imports are compiled with, and what their
    // model layouts are collected with: the entry's `@adapter` decorators go
    // with them (see `options_for_imported_module`).
    let entry_data = &graph.modules[&graph.entry];
    let mut imported_options = crate::pipeline::options_for_imported_module(options, entry_data);
    imported_options.imported_model.functions.stored_fields = graph.stored_fields(&interner);
    let layout_options = crate::pipeline::options_for_imported_module(
        &nsl_codegen::CompileOptions::default(),
        entry_data,
    );

    // What each library's compile proves of its functions, for the modules
    // compiled after it.
    let facts = std::sync::Arc::<std::sync::Mutex<nsl_codegen::OwnershipFacts>>::default();
    let proved = || facts.lock().unwrap_or_else(|e| e.into_inner()).clone();

    // Compile each module in dependency order
    for path in &graph.dep_order {
        let mod_data = &graph.modules[path];
        let is_entry = *path == graph.entry;

        let obj_bytes = if is_entry {
            // Entry module: import functions from all dependencies
            let mut imported_fns = Vec::new();
            let mut imported_struct_layouts: HashMap<String, nsl_codegen::context::StructLayout> = HashMap::new();
            let mut imported_model_names = std::collections::HashSet::new();
            let mut imported_enum_variants = HashMap::new();
            let mut imported_enum_defs = HashMap::new();
            let mut imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>> = HashMap::new();
            let mut imported_model_field_types: HashMap<String, HashMap<String, String>> = HashMap::new();
            let mut imported_model_field_dims: HashMap<String, HashMap<String, Vec<i64>>> =
                HashMap::new();
            let mut imported_model_field_ranks: HashMap<String, HashMap<String, usize>> =
                HashMap::new();
            let mut imported_tensor_fields_without_dims: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            let mut imported_model_field_values: HashMap<String, HashMap<String, f64>> =
                HashMap::new();

            // Collect imports from ALL dependency modules (not just direct deps)
            for dep_path in &graph.dep_order {
                if dep_path == &graph.entry {
                    continue;
                }
                let dep_data = &graph.modules[dep_path];

                // Build function signatures and struct layouts using a temporary compiler
                let mut temp_compiler = match nsl_codegen::compiler::Compiler::new(&dep_data.ast.arena, &interner, &dep_data.type_map, &layout_options) {
                    Ok(c) => c,
                    Err(e) => crate::pipeline::exit_on_codegen_error_in(&source_map, &e, dep_path),
                };

                let dep_stmts = dep_data.ast.arena.stmts(dep_data.ast.stmts);
                for &stmt in dep_stmts {
                    if let Some(fn_def) = crate::loader::exported_fn(&dep_data.ast.arena, stmt, &interner) {
                        let raw_name = interner.resolve(fn_def.name.0).unwrap_or("<unknown>").to_string();
                        let mangled_name = crate::mangling::mangle(&dep_data.module_prefix, &raw_name);
                        let sig = temp_compiler.build_fn_signature(&fn_def);
                        imported_fns.push((raw_name, mangled_name, sig));
                    }
                }

                // Inject previously-collected struct layouts from earlier deps so that
                // collect_models can resolve sub-model field types (e.g., GQA referencing
                // RotaryEmbedding which was collected from the rope module earlier).
                for (name, layout) in &imported_struct_layouts {
                    temp_compiler.types.struct_layouts.insert(name.clone(), layout.clone());
                }

                // Extract struct layouts from dependency (structs first, then models which may reference structs)
                if let Err(e) = temp_compiler.collect_structs(dep_stmts) {
                    crate::pipeline::exit_on_codegen_error(
                        &source_map,
                        &e,
                        Some(&format!("collecting structs from '{}'", dep_path.display())),
                    );
                }
                if let Err(e) = temp_compiler.collect_models(dep_stmts) {
                    crate::pipeline::exit_on_codegen_error(
                        &source_map,
                        &e,
                        Some(&format!("collecting models from '{}'", dep_path.display())),
                    );
                }

                // Import model constructor and method signatures
                let model_sigs = temp_compiler.build_model_signatures(dep_stmts);
                imported_fns.extend(model_sigs);

                // Collect model names from dep (so entry module won't generate struct ctors for them)
                for &stmt in dep_stmts {
                    if let nsl_ast::stmt::StmtKind::ModelDef(md) = *dep_data.ast.arena.stmt_kind(stmt) {
                        let model_name = interner.resolve(md.name.0).unwrap_or("<unknown>").to_string();
                        imported_model_names.insert(model_name);
                    }
                }

                for (name, layout) in std::mem::take(&mut temp_compiler.types.struct_layouts) {
                    imported_struct_layouts.insert(name, layout);
                }

                // Propagate model field types from temp compiler (populated by collect_models)
                for (name, fields) in temp_compiler.models.model_field_types.drain() {
                    imported_model_field_types.entry(name).or_insert(fields);
                }
                // Item 4: the same propagation for the two SHAPE maps
                // `collect_models` also filled. These were dropped on the
                // floor, so a model defined in `model.nsl` and imported here —
                // i.e. every real model — reached codegen with no derivable
                // weight dims at all.
                for (name, dims) in temp_compiler.models.model_field_dims.drain() {
                    imported_model_field_dims.entry(name).or_insert(dims);
                }
                for (name, ranks) in temp_compiler.models.model_field_ranks.drain() {
                    imported_model_field_ranks.entry(name).or_insert(ranks);
                }
                // The veto set must travel with the dims: an imported field
                // whose dims were underivable has to keep blocking a
                // derivable same-named twin in `unique_field_dims`.
                imported_tensor_fields_without_dims
                    .extend(temp_compiler.models.tensor_fields_without_dims.drain());

                // Extract model method bodies directly from AST (not from temp compiler,
                // because model_method_bodies is only populated by declare_user_functions
                // which is not called on temp compilers).
                for &stmt in dep_stmts {
                    if let nsl_ast::stmt::StmtKind::ModelDef(md) = *dep_data.ast.arena.stmt_kind(stmt) {
                        let model_name = interner.resolve(md.name.0).unwrap_or("<unknown>").to_string();
                        let mut body_map = HashMap::new();
                        for member in dep_data.ast.arena.model_members(md.members) {
                            if let nsl_ast::decl::ModelMember::Method(fn_def, _) = *member {
                                let method_name = interner.resolve(fn_def.name.0).unwrap_or("<unknown>").to_string();
                                body_map.insert(method_name, fn_def);
                            }
                        }
                        if !body_map.is_empty() {
                            imported_model_method_bodies.entry(model_name).or_insert(body_map);
                        }
                    }
                }

                // Import enum variants/defs
                imported_enum_variants.extend(dep_data.enum_variants.clone());
                imported_enum_defs.extend(dep_data.enum_defs.clone());
            }

            // WRGA Milestone B.1: forward entry-module decorator configs to codegen.
            // Task 3: fail fast if --wrga-report is used without --source-ad.
            #[cfg(feature = "experimental-wrga")]
            if wrga_report.is_some() && !options.source_ad {
                let has_wrga_decorators = !mod_data.wrga_configs.is_empty()
                    || !mod_data.freeze_configs.is_empty()
                    || !mod_data.adapter_configs.is_empty();
                if has_wrga_decorators {
                    nsl_log::nsl_log!(ERROR, "nsl", 
                        "nsl: --wrga-report requires --source-ad when WRGA decorators are present; re-run with --source-ad"
                    );
                    process::exit(2);
                }
            }
            let mut entry_options = options.clone();
            entry_options.wrga.inputs = Some(crate::pipeline::module_data_to_wrga_inputs(
                mod_data,
                &entry_options.wrga.check,
            ));
            entry_options.analysis.fused_ce_configs = crate::pipeline::module_data_to_fused_ce_configs(mod_data);
            entry_options.analysis.fused_kl_ce_configs = crate::pipeline::module_data_to_fused_kl_ce_configs(mod_data);
            entry_options.analysis.pca_user_strategies = crate::pipeline::module_data_to_pca_user_strategies(mod_data);
            // Sprint 2 (paper §6.2): forward entry-module @csha decorator
            // configs so per-model disable/level/target overrides take
            // effect on the multi-file standalone path.
            entry_options.analysis.csha_configs = crate::pipeline::module_data_to_csha_configs(mod_data);
            // Cycle-10 §5.3 Task 6: forward @checkpoint(policy=...) policies
            // from the entry module's semantic analysis into CompileOptions.
            entry_options.checkpoint.policies =
                crate::pipeline::module_data_to_checkpoint_policies(mod_data);
            // Item 5: constructor-argument folding over the WHOLE module
            // graph — a submodule's def (stdlib gqa.nsl) and its
            // instantiation (model.nsl) routinely live in different files,
            // so per-module collection can never see both sides.
            let all_asts: Vec<&nsl_ast::Module> = graph
                .dep_order
                .iter()
                .map(|p| &graph.modules[p].ast)
                .collect();
            nsl_codegen::ctor_fold::fold_constructor_dims(&all_asts, &interner).merge_into(
                &mut imported_model_field_dims,
                &mut imported_model_field_values,
                &mut imported_tensor_fields_without_dims,
            );
            entry_options.imported_model.field_dims = imported_model_field_dims;
            entry_options.imported_model.field_ranks = imported_model_field_ranks;
            entry_options.imported_model.tensor_fields_without_dims =
                imported_tensor_fields_without_dims;
            entry_options.imported_model.field_values = imported_model_field_values;
            entry_options.imported_model.functions = graph.imported_functions(&interner, &graph.entry);
            entry_options.imported_model.functions.facts = proved();
            entry_options.export.model_symbols = graph.lends_models(&graph.entry);
            let entry_options = &entry_options;

            match nsl_codegen::compile_entry_returning_plan(
                &mod_data.ast,
                &interner,
                &mod_data.type_map,
                &imported_fns,
                imported_struct_layouts,
                imported_model_names,
                imported_enum_variants,
                imported_enum_defs,
                imported_model_method_bodies,
                imported_model_field_types,
                dump_ir,
                entry_options,
            ) {
                Ok((bytes, plan)) => {
                    entry_wrga_plan = plan;
                    bytes
                }
                Err(e) => crate::pipeline::exit_on_codegen_error_in(&source_map, &e, path),
            }
        } else {
            // Library module: export all functions.
            // If this module has dependencies (imports from other modules), inject their symbols.
            let lib = library_imports(&graph, path, &interner, &source_map, &layout_options);
            let mut lib_options = imported_options.clone();
            if !mod_data.model_modules.is_empty() {
                // Its bodies are read with what the program declares.
                lib_options.imported_model.functions = graph.imported_functions(&interner, path);
            } else if !lib.model_method_bodies.is_empty() {
                // Even without specialized model modules, imported model method
                // bodies need their defining module's AstArena for body traversal.
                let imp = graph.imported_functions(&interner, path);
                lib_options.imported_model.functions.model_arenas = imp.model_arenas;
                lib_options.imported_model.functions.module_arenas = imp.module_arenas;
                lib_options.imported_model.functions.model_modules = imp.model_modules;
            }
            lib_options.imported_model.functions.facts = proved();
            lib_options.imported_model.facts_out = Some(facts.clone());
            match nsl_codegen::compile_module_with_imports(
                &mod_data.ast,
                &interner,
                &mod_data.type_map,
                &mod_data.module_prefix,
                &lib.fns,
                lib.struct_layouts,
                lib.model_names,
                lib.model_method_bodies,
                dump_ir,
                &lib_options,
            ) {
                Ok(bytes) => bytes,
                Err(e) => crate::pipeline::exit_on_codegen_error_in(&source_map, &e, path),
            }
        };

        // Write .o file — use index to avoid name collisions (e.g., math/utils.nsl vs string/utils.nsl)
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let obj_path = temp_dir.join(format!("{stem}_{}.o", obj_files.len()));

        if let Err(e) = std::fs::write(&obj_path, &obj_bytes) {
            nsl_log::nsl_log!(ERROR, "cli", "error: could not write object file '{}': {e}", obj_path.display());
            process::exit(1);
        }

        obj_files.push(obj_path);
    }

    // WRGA Milestone B.1: emit `WrgaPlan::render_report()` if --wrga-report was set.
    // Also offer the plan to the CLI-side capture slot (`--wrga-compare`).
    capture_wrga_plan(&entry_wrga_plan, &options.wrga.check);
    if let Some(report_path) = wrga_report {
        match &entry_wrga_plan {
            Some(p) => {
                #[cfg(feature = "experimental-wrga")]
                let report = p.render_report();
                #[cfg(not(feature = "experimental-wrga"))]
                let report = {
                    let _ = p;
                    "WRGA report requires `--features experimental-wrga`\n".to_string()
                };
                if report_path == std::path::Path::new("-") {
                    print!("{}", report);
                } else if let Err(e) = std::fs::write(report_path, &report) {
                    nsl_log::nsl_log!(ERROR, "cli", "error: could not write WRGA report: {e}");
                    process::exit(1);
                }
            }
            None => {
                nsl_log::nsl_log!(INFO, "nsl", 
                    "nsl: --wrga-report requested but no @train block with WRGA decorators was compiled"
                );
            }
        }
    }

    crate::commands::build::emit_pass_trace();

    // Milestone A: reconcile requested surfaces against the disposition log
    // after every module compiled, before the link (or the emit-obj return)
    // hands an artifact to the user.
    crate::activation_enforce::enforce_from_argv(entry);

    if emit_obj {
        // A program that imports other modules compiles to one object per
        // module; `-o` names a single file, so it cannot hold them. Say so
        // rather than ignoring it silently (the objects stay where the
        // `Wrote` lines put them). Quiet callers (`nsl check --wrga-*`) pass
        // `-o` as a scratch path and never read the object back.
        if let Some(out) = output.as_ref().filter(|_| !quiet) {
            nsl_log::nsl_log!(WARN, "cli",
                "warning: `-o {}` is not applied with --emit-obj: this program compiles \
                 to {} per-module objects in {}",
                out.display(),
                obj_files.len(),
                temp_dir.display(),
            );
        }
        if !quiet {
            // These objects are the command's output: keep them past exit.
            // (Quiet callers use them as scratch, so theirs still go.)
            super::keep_scratch_dir(&temp_dir);
            for obj in &obj_files {
                println!("Wrote {}", obj.display());
            }
        }
        return;
    }

    // Link all .o files
    let exe_path = if let Some(out) = output {
        out
    } else {
        nsl_codegen::linker::default_output_path(file)
    };

    crate::commands::build::emit_pass_trace();
    match nsl_codegen::linker::link_multi(&obj_files, &exe_path) {
        Ok(()) => {
            // Remove the whole scratch directory, not just the .o files it
            // holds — PTX, staging and other intermediates live there too.
            // A failed link leaves it to the exit hook (NSL_KEEP_TEMP=1 keeps it).
            super::cleanup_temp_dir(&temp_dir);
            if !quiet { println!("Built {}", exe_path.display()); }
        }
        Err(e) => {
            nsl_log::nsl_log!(ERROR, "cli", "link error: {e}");
            process::exit(1);
        }
    }
}

/// The symbols and layouts a module the entry imports is compiled against.
#[derive(Default)]
pub(super) struct LibraryImports {
    pub fns: Vec<(String, String, nsl_codegen::Signature)>,
    pub struct_layouts: HashMap<String, nsl_codegen::context::StructLayout>,
    pub model_names: std::collections::HashSet<String>,
    pub model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
}

/// What the module at `path` takes from the modules before it, and, where
/// functions of it were copied for models of other modules, those models.
pub(super) fn library_imports(
    graph: &crate::loader::ModuleGraph,
    path: &PathBuf,
    interner: &Interner,
    source_map: &SourceMap,
    layout_options: &nsl_codegen::CompileOptions,
) -> LibraryImports {
    let mod_data = &graph.modules[path];
    let mut out = LibraryImports::default();
    let has_imports = mod_data.ast.arena.stmts(mod_data.ast.stmts).iter().any(|&s| {
        matches!(*mod_data.ast.arena.stmt_kind(s), nsl_ast::stmt::StmtKind::FromImport(_) | nsl_ast::stmt::StmtKind::Import(_))
    });
    let needs_models = !mod_data.model_modules.is_empty();
    if !has_imports && !needs_models {
        return out;
    }
    let position = |p: &PathBuf| graph.dep_order.iter().position(|q| q == p).unwrap_or(usize::MAX);
    let current = position(path);
    // The layouts of every module read so far, this one's included: a later
    // model may hold one of them.
    let mut known: HashMap<String, nsl_codegen::context::StructLayout> = HashMap::new();

    for dep_path in &graph.dep_order {
        let own = dep_path == path;
        let earlier = position(dep_path) < current && *dep_path != graph.entry;
        if !earlier && !needs_models {
            continue;
        }

        let dep_data = &graph.modules[dep_path];
        let mut temp_compiler = match nsl_codegen::compiler::Compiler::new(&dep_data.ast.arena, interner, &dep_data.type_map, layout_options) {
            Ok(c) => c,
            Err(e) => crate::pipeline::exit_on_codegen_error_in(source_map, &e, dep_path),
        };

        let dep_stmts = dep_data.ast.arena.stmts(dep_data.ast.stmts);
        // Only a module before this one can be called into by name.
        if earlier {
            for &stmt in dep_stmts {
                if let Some(fn_def) = crate::loader::exported_fn(&dep_data.ast.arena, stmt, interner) {
                    let raw_name = interner.resolve(fn_def.name.0).unwrap_or("<unknown>").to_string();
                    let mangled_name = crate::mangling::mangle(&dep_data.module_prefix, &raw_name);
                    let sig = temp_compiler.build_fn_signature(&fn_def);
                    out.fns.push((raw_name, mangled_name, sig));
                }
            }
        }

        // Inject previously-collected struct layouts from earlier deps
        for (name, layout) in &known {
            temp_compiler.types.struct_layouts.insert(name.clone(), layout.clone());
        }
        if let Err(e) = temp_compiler.collect_structs(dep_stmts) {
            crate::pipeline::exit_on_codegen_error(
                source_map,
                &e,
                Some(&format!("collecting structs from '{}'", dep_path.display())),
            );
        }
        if let Err(e) = temp_compiler.collect_models(dep_stmts) {
            crate::pipeline::exit_on_codegen_error(
                source_map,
                &e,
                Some(&format!("collecting models from '{}'", dep_path.display())),
            );
        }
        let layouts = std::mem::take(&mut temp_compiler.types.struct_layouts);
        known.extend(layouts.iter().map(|(name, layout)| (name.clone(), layout.clone())));
        if own {
            continue;
        }

        temp_compiler.types.struct_layouts = layouts.clone();
        out.fns.extend(temp_compiler.build_model_signatures(dep_stmts));

        for &stmt in dep_stmts {
            // Unwrap `@decorator`-wrapped model defs too — a decorated
            // model is still an imported model.
            let md = match *dep_data.ast.arena.stmt_kind(stmt) {
                nsl_ast::stmt::StmtKind::ModelDef(md) => Some(md),
                nsl_ast::stmt::StmtKind::Decorated { stmt: inner, .. } => match *dep_data.ast.arena.stmt_kind(inner) {
                    nsl_ast::stmt::StmtKind::ModelDef(md) => Some(md),
                    _ => None,
                },
                _ => None,
            };
            let Some(md) = md else { continue };
            let model_name = interner.resolve(md.name.0).unwrap_or("<unknown>").to_string();
            out.model_names.insert(model_name.clone());

            // The escape analysis needs an imported callee's BODY to
            // prove its parameters captive; without it every argument
            // passed into an imported model method stays conservative.
            // Read the methods straight off the dependency AST —
            // `Compiler::model_method_bodies` is populated by
            // `declare_user_functions_with_linkage`, which the dep
            // pre-scan above never runs.
            let mut methods = HashMap::new();
            for member in dep_data.ast.arena.model_members(md.members) {
                if let nsl_ast::decl::ModelMember::Method(fn_def, _) = *member {
                    let mname = interner.resolve(fn_def.name.0).unwrap_or("<unknown>").to_string();
                    methods.insert(mname, fn_def);
                }
            }
            if !methods.is_empty() {
                out.model_method_bodies.entry(model_name).or_default().extend(methods);
            }
        }

        out.struct_layouts.extend(layouts);
    }
    out
}

/// Multi-file compilation + linking for `nsl test` when the test file has
/// imports or `train(...)` / `distill(...)` blocks.
/// Returns `(exe_path, temp_dir, test_fn_names)`.
pub(crate) fn build_multi_test_exe(
    file: &PathBuf,
    options: &nsl_codegen::CompileOptions,
    format: nsl_errors::OutputFormat,
) -> (PathBuf, PathBuf, Vec<String>) {
    let mut source_map = SourceMap::new();
    let mut interner = Interner::new();

    let graph = match crate::loader::load_all_modules(file, &mut source_map, &mut interner) {
        Ok(g) => g,
        Err(e) => {
            if format == nsl_errors::OutputFormat::Json {
                println!(
                    "{{\"ok\":false,\"status\":\"error\",\"message\":{}}}",
                    serde_json::to_string(&e).unwrap_or_default()
                );
            } else {
                nsl_log::nsl_log!(ERROR, "cli", "error: {e}");
            }
            process::exit(1);
        }
    };

    let temp_dir = super::create_scratch_dir(&format!("nsl_test_{}", std::process::id()))
        .unwrap_or_else(|e| {
            nsl_log::nsl_log!(ERROR, "cli", "error: could not create temp dir: {e}");
            process::exit(1);
        });

    let bound_options = {
        let mut bound = options.clone();
        let all_modules: Vec<&nsl_ast::Module> =
            graph.dep_order.iter().map(|p| &graph.modules[p].ast).collect();
        crate::pipeline::bind_weights_file(
            &mut bound,
            &all_modules,
            &interner,
            nsl_codegen::pass_registry::Subcommand::Build,
        );
        bound.imported_model.stored_fields =
            nsl_codegen::stored_field_names(&all_modules, &interner);
        bound
    };
    let options = &bound_options;

    let entry_data = &graph.modules[&graph.entry];
    let mut imported_options = crate::pipeline::options_for_imported_module(options, entry_data);
    imported_options.imported_model.functions.stored_fields = graph.stored_fields(&interner);
    let layout_options = crate::pipeline::options_for_imported_module(
        &nsl_codegen::CompileOptions::default(),
        entry_data,
    );

    let facts = std::sync::Arc::<std::sync::Mutex<nsl_codegen::OwnershipFacts>>::default();
    let proved = || facts.lock().unwrap_or_else(|e| e.into_inner()).clone();

    let mut obj_files: Vec<PathBuf> = Vec::new();
    let mut test_fns_out: Vec<String> = Vec::new();

    for path in &graph.dep_order {
        let mod_data = &graph.modules[path];
        let is_entry = *path == graph.entry;

        let obj_bytes = if is_entry {
            let mut imported_fns = Vec::new();
            let mut imported_struct_layouts: HashMap<String, nsl_codegen::context::StructLayout> =
                HashMap::new();
            let mut imported_model_names = std::collections::HashSet::new();
            let mut imported_enum_variants = HashMap::new();
            let mut imported_enum_defs = HashMap::new();
            let mut imported_model_method_bodies: HashMap<
                String,
                HashMap<String, nsl_ast::decl::FnDef>,
            > = HashMap::new();
            let mut imported_model_field_types: HashMap<String, HashMap<String, String>> =
                HashMap::new();
            let mut imported_model_field_dims: HashMap<String, HashMap<String, Vec<i64>>> =
                HashMap::new();
            let mut imported_model_field_ranks: HashMap<String, HashMap<String, usize>> =
                HashMap::new();
            let mut imported_tensor_fields_without_dims: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            let mut imported_model_field_values: HashMap<String, HashMap<String, f64>> =
                HashMap::new();

            for dep_path in &graph.dep_order {
                if dep_path == &graph.entry {
                    continue;
                }
                let dep_data = &graph.modules[dep_path];
                let mut temp_compiler = match nsl_codegen::compiler::Compiler::new(
                    &dep_data.ast.arena,
                    &interner,
                    &dep_data.type_map,
                    &layout_options,
                ) {
                    Ok(c) => c,
                    Err(e) => crate::pipeline::exit_on_codegen_error_with_format(
                        &source_map,
                        &e,
                        Some(&dep_path.display().to_string()),
                        format,
                    ),
                };

                let dep_stmts = dep_data.ast.arena.stmts(dep_data.ast.stmts);
                for &stmt in dep_stmts {
                    if let Some(fn_def) =
                        crate::loader::exported_fn(&dep_data.ast.arena, stmt, &interner)
                    {
                        let raw_name = interner
                            .resolve(fn_def.name.0)
                            .unwrap_or("<unknown>")
                            .to_string();
                        let mangled_name =
                            crate::mangling::mangle(&dep_data.module_prefix, &raw_name);
                        let sig = temp_compiler.build_fn_signature(&fn_def);
                        imported_fns.push((raw_name, mangled_name, sig));
                    }
                }

                for (name, layout) in &imported_struct_layouts {
                    temp_compiler
                        .types
                        .struct_layouts
                        .insert(name.clone(), layout.clone());
                }

                if let Err(e) = temp_compiler.collect_structs(dep_stmts) {
                    crate::pipeline::exit_on_codegen_error_with_format(
                        &source_map,
                        &e,
                        Some(&dep_path.display().to_string()),
                        format,
                    );
                }
                if let Err(e) = temp_compiler.collect_models(dep_stmts) {
                    crate::pipeline::exit_on_codegen_error_with_format(
                        &source_map,
                        &e,
                        Some(&dep_path.display().to_string()),
                        format,
                    );
                }

                imported_fns.extend(temp_compiler.build_model_signatures(dep_stmts));

                for &stmt in dep_stmts {
                    if let nsl_ast::stmt::StmtKind::ModelDef(md) = *dep_data.ast.arena.stmt_kind(stmt) {
                        let model_name = interner
                            .resolve(md.name.0)
                            .unwrap_or("<unknown>")
                            .to_string();
                        imported_model_names.insert(model_name);
                    }
                }

                for (name, layout) in std::mem::take(&mut temp_compiler.types.struct_layouts) {
                    imported_struct_layouts.insert(name, layout);
                }
                for (name, fields) in temp_compiler.models.model_field_types.drain() {
                    imported_model_field_types.entry(name).or_insert(fields);
                }
                for (name, dims) in temp_compiler.models.model_field_dims.drain() {
                    imported_model_field_dims.entry(name).or_insert(dims);
                }
                for (name, ranks) in temp_compiler.models.model_field_ranks.drain() {
                    imported_model_field_ranks.entry(name).or_insert(ranks);
                }
                imported_tensor_fields_without_dims
                    .extend(temp_compiler.models.tensor_fields_without_dims.drain());

                for &stmt in dep_stmts {
                    if let nsl_ast::stmt::StmtKind::ModelDef(md) = *dep_data.ast.arena.stmt_kind(stmt) {
                        let model_name = interner
                            .resolve(md.name.0)
                            .unwrap_or("<unknown>")
                            .to_string();
                        let mut body_map = HashMap::new();
                        for member in dep_data.ast.arena.model_members(md.members) {
                            if let nsl_ast::decl::ModelMember::Method(fn_def, _) = *member {
                                let method_name = interner
                                    .resolve(fn_def.name.0)
                                    .unwrap_or("<unknown>")
                                    .to_string();
                                body_map.insert(method_name, fn_def);
                            }
                        }
                        if !body_map.is_empty() {
                            imported_model_method_bodies
                                .entry(model_name)
                                .or_insert(body_map);
                        }
                    }
                }

                imported_enum_variants.extend(dep_data.enum_variants.clone());
                imported_enum_defs.extend(dep_data.enum_defs.clone());
            }

            let mut entry_options = options.clone();
            let all_asts: Vec<&nsl_ast::Module> = graph
                .dep_order
                .iter()
                .map(|p| &graph.modules[p].ast)
                .collect();
            nsl_codegen::ctor_fold::fold_constructor_dims(&all_asts, &interner).merge_into(
                &mut imported_model_field_dims,
                &mut imported_model_field_values,
                &mut imported_tensor_fields_without_dims,
            );
            entry_options.imported_model.field_dims = imported_model_field_dims;
            entry_options.imported_model.field_ranks = imported_model_field_ranks;
            entry_options.imported_model.tensor_fields_without_dims =
                imported_tensor_fields_without_dims;
            entry_options.imported_model.field_values = imported_model_field_values;
            entry_options.imported_model.functions =
                graph.imported_functions(&interner, &graph.entry);
            entry_options.imported_model.functions.facts = proved();
            entry_options.export.model_symbols = graph.lends_models(&graph.entry);

            match nsl_codegen::compile_test_with_imports(
                &mod_data.ast,
                &interner,
                &mod_data.type_map,
                &imported_fns,
                imported_struct_layouts,
                imported_model_names,
                imported_enum_variants,
                imported_enum_defs,
                imported_model_method_bodies,
                imported_model_field_types,
                false,
                &entry_options,
            ) {
                Ok((bytes, fns)) => {
                    test_fns_out = fns;
                    bytes
                }
                Err(e) => crate::pipeline::exit_on_codegen_error_with_format(
                    &source_map,
                    &e,
                    Some(&path.display().to_string()),
                    format,
                ),
            }
        } else {
            let lib = library_imports(&graph, path, &interner, &source_map, &layout_options);
            let mut lib_options = imported_options.clone();
            if !mod_data.model_modules.is_empty() {
                lib_options.imported_model.functions = graph.imported_functions(&interner, path);
            } else if !lib.model_method_bodies.is_empty() {
                let imp = graph.imported_functions(&interner, path);
                lib_options.imported_model.functions.model_arenas = imp.model_arenas;
                lib_options.imported_model.functions.module_arenas = imp.module_arenas;
                lib_options.imported_model.functions.model_modules = imp.model_modules;
            }
            lib_options.imported_model.functions.facts = proved();
            lib_options.imported_model.facts_out = Some(facts.clone());
            match nsl_codegen::compile_module_with_imports(
                &mod_data.ast,
                &interner,
                &mod_data.type_map,
                &mod_data.module_prefix,
                &lib.fns,
                lib.struct_layouts,
                lib.model_names,
                lib.model_method_bodies,
                false,
                &lib_options,
            ) {
                Ok(bytes) => bytes,
                Err(e) => crate::pipeline::exit_on_codegen_error_with_format(
                    &source_map,
                    &e,
                    Some(&path.display().to_string()),
                    format,
                ),
            }
        };

        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let obj_path = temp_dir.join(format!("{stem}_{}.o", obj_files.len()));
        if let Err(e) = std::fs::write(&obj_path, &obj_bytes) {
            nsl_log::nsl_log!(
                ERROR,
                "cli",
                "error: could not write object file '{}': {e}",
                obj_path.display()
            );
            process::exit(1);
        }
        obj_files.push(obj_path);
    }

    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("test");
    let exe_name = if cfg!(target_os = "windows") {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    };
    let exe_path = temp_dir.join(&exe_name);
    crate::commands::build::emit_pass_trace();
    if let Err(e) = nsl_codegen::linker::link_multi(&obj_files, &exe_path) {
        nsl_log::nsl_log!(ERROR, "cli", "link error: {e}");
        process::exit(1);
    }

    (exe_path, temp_dir, test_fns_out)
}
