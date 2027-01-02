//! M62a: `nsl build --shared-lib` — emit a `.so`/`.dylib`/`.dll` with the
//! stable C API, plus a matching C header when `@export` functions exist.
//!
//! Extracted verbatim from the former monolithic `build.rs`; behavior is
//! unchanged.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process;

use nsl_errors::SourceMap;
use nsl_lexer::Interner;

use super::normal::needs_multi_file;
use super::reports::{check_wrga_report_preconditions, emit_wrga_report};

/// M62a: Build as a shared library (.so/.dylib/.dll) with stable C API.
pub(crate) fn run_build_shared(
    file: &PathBuf,
    output: Option<PathBuf>,
    dump_ir: bool,
    options: &nsl_codegen::CompileOptions,
    wrga_report: Option<&std::path::Path>,
) {
    if needs_multi_file(file) {
        run_build_shared_multi(file, output, dump_ir, options, wrga_report);
    } else {
        run_build_shared_single(file, output, dump_ir, options, wrga_report);
    }
}

/// M62a: Single-file shared library build.
fn run_build_shared_single(
    file: &PathBuf,
    output: Option<PathBuf>,
    dump_ir: bool,
    options: &nsl_codegen::CompileOptions,
    wrga_report: Option<&std::path::Path>,
) {
    let (source_map, interner, parse_result, analysis) =
        crate::pipeline::frontend_with_source_map(file, options.linear_types_enabled);

    // Task 3 (B.1): forward WRGA decorator configs so they take effect on the
    // shared-library build path, and fail fast if --wrga-report is combined
    // with decorators but without --source-ad.
    check_wrga_report_preconditions(&analysis, wrga_report, options);
    let mut options = options.clone();
    options.wrga.inputs =
        Some(crate::pipeline::analysis_to_wrga_inputs(&analysis, &options.wrga.check));
    options.analysis.fused_ce_configs = crate::pipeline::analysis_to_fused_ce_configs(&analysis);
    options.analysis.fused_kl_ce_configs = crate::pipeline::analysis_to_fused_kl_ce_configs(&analysis);
    options.analysis.pca_user_strategies = crate::pipeline::analysis_to_pca_user_strategies(&analysis);
    // Sprint 2 (paper §6.2): forward @csha decorator configs so per-model
    // disable/level/target overrides take effect on the shared-library path.
    options.analysis.csha_configs = crate::pipeline::analysis_to_csha_configs(&analysis);
    // Cycle-10 §5.3 Task 6: route @checkpoint(policy=...) policies from
    // EffectChecker into CompileOptions so WengertExtractor::with_checkpoint_policies
    // can stamp the prologue + emit a PrologueRecompute marker.
    options.checkpoint.policies = crate::pipeline::analysis_to_checkpoint_policies(&analysis);
    // M62 Task 6: route weight_index_map from semantic analysis into codegen.
    options.weights.index_map = analysis.weight_index_map.clone();
    // M62: allocate a slot the compiler publishes @export functions into,
    // so we can emit the C header after the shared library is linked.
    let exports_slot: std::sync::Arc<
        std::sync::Mutex<Option<Vec<nsl_codegen::c_header::ExportInfo>>>,
    > = std::sync::Arc::new(std::sync::Mutex::new(None));
    options.export.functions_out = Some(exports_slot.clone());
    let options = &options;

    // Codegen with PIC enabled (shared_lib=true in options)
    let (obj_bytes, wrga_plan) = match nsl_codegen::compile_returning_plan(
        &parse_result.module,
        &interner,
        &analysis.type_map,
        dump_ir,
        options,
    ) {
        Ok(result) => result,
        Err(e) => crate::pipeline::exit_on_codegen_error(&source_map, &e, None),
    };

    emit_wrga_report(&wrga_plan, wrga_report, &options.wrga.check);

    let stem = file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_else(|| {
            nsl_log::nsl_log!(ERROR, "cli", "error: invalid input filename '{}'", file.display());
            process::exit(1);
        });
    let obj_path = file.with_file_name(format!("{stem}.o"));

    if let Err(e) = std::fs::write(&obj_path, &obj_bytes) {
        nsl_log::nsl_log!(ERROR, "cli", "error: could not write object file: {e}");
        process::exit(1);
    }

    let lib_path = if let Some(out) = output {
        out
    } else {
        nsl_codegen::linker::default_shared_lib_path(file)
    };

    // M62 Task 6: collect @export symbol names so the linker can force them
    // into the DLL export table (Linkage::Export alone isn't enough on MSVC).
    let export_symbols: Vec<String> = exports_slot
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|v| v.iter().map(|e| e.symbol_name.clone()).collect()))
        .unwrap_or_default();
    // Sibling packed-array dispatch wrappers (`<name>__nsl_dispatch`) emitted
    // alongside every typed `<name>` wrapper. The runtime ExportRegistry
    // dlsyms these via the suffix; MSVC requires them in the explicit export
    // list to survive linking.
    let dispatch_symbols: Vec<String> = export_symbols
        .iter()
        .map(|s| format!("{}__nsl_dispatch", s))
        .collect();
    // M62 Task 9: also re-export the runtime lifecycle symbols so that ctypes
    // callers can call nsl_model_create / nsl_model_destroy / nsl_get_last_error
    // directly from the generated shared lib without loading a separate runtime DLL.
    // `mut` is only used when --features onnx-rt-op is on; harmless otherwise.
    #[allow(unused_mut)]
    let mut runtime_exports: Vec<&'static str> = vec![
        "nsl_model_create",
        "nsl_model_create_with_lib",
        "nsl_model_destroy",
        "nsl_model_forward",
        // nslpy binds this on the shared-lib path (NslModel.forward); it was
        // missing from both lists while every OTHER dispatch symbol was here,
        // so MSVC stripped it and forward() was dead on Windows.
        "nsl_model_forward_dlpack",
        "nsl_model_forward_grad",
        "nsl_model_backward",
        "nsl_grad_context_destroy",
        "nsl_model_call",
        "nsl_model_call_dlpack",
        "nsl_model_export_count",
        "nsl_model_lookup_function",
        "nsl_model_get_weight_ptrs",
        "nsl_model_get_num_weights",
        "nsl_model_num_weights",
        "nsl_get_last_error",
        "nsl_clear_error",
        "nsl_set_error_cstr",
        "nsl_desc_to_tensor",
        "nsl_tensor_to_desc_ffi",
        "nsl_tensor_free",
        "nsl_get_num_exports",
        "nsl_get_export_name",
        "nsl_get_export_signature_json",
        "nsl_dispatch_apply_result",
        "nsl_dispatch_apply_scalar_result",
        "nsl_dispatch_ownership_arm",
        "nsl_dispatch_ownership_release",
        "nsl_dispatch_ownership_finish_alloc",
        "nsl_model_call_into",
        "nsl_model_call_alloc",
        "nsl_model_get_export_signature",
        // The DLPack trio was missing from this list while nslpy binds all
        // three — Linux worked only by ELF default visibility; on MSVC the
        // symbols were stripped.
        "nsl_dlpack_export",
        "nsl_dlpack_import",
        "nsl_dlpack_free",
        "nsl_dl_path_for_fn_addr",
        "nsl_free_cstr",
    ];
    // M62b Spec C — when nsl-cli is built with --features onnx-rt-op the nsl-runtime
    // crate compiles in `RegisterCustomOps` (the ORT custom-op registration entry
    // point). MSVC requires the symbol to be in the explicit export list to survive
    // linking into the .dll; on other platforms the extra entry is harmless.
    #[cfg(feature = "onnx-rt-op")]
    runtime_exports.push("RegisterCustomOps");
    let mut export_refs: Vec<&str> = export_symbols.iter().map(|s| s.as_str()).collect();
    export_refs.extend(dispatch_symbols.iter().map(|s| s.as_str()));
    export_refs.extend_from_slice(&runtime_exports);

    crate::commands::build::emit_pass_trace();
    // Milestone A: reconcile requested surfaces before the artifact links.
    crate::activation_enforce::enforce_from_argv(nsl_codegen::pass_registry::Subcommand::Build);
    refuse_shadowing_exports_or_exit(std::slice::from_ref(&obj_path), &export_symbols);
    match nsl_codegen::linker::link_shared_with_exports(
        std::slice::from_ref(&obj_path),
        &lib_path,
        &export_refs,
    ) {
        Ok(()) => {
            let _ = std::fs::remove_file(&obj_path);
            println!("Built shared library {}", lib_path.display());
        }
        Err(e) => {
            nsl_log::nsl_log!(ERROR, "cli", "link error: {e}");
            process::exit(1);
        }
    }

    emit_c_header_if_any(&exports_slot, &lib_path);
}

/// Issue #693: an `@export` named like a C-library symbol the runtime calls
/// (`memcpy`, `log`, …) would capture those calls inside the artifact on
/// macOS and Windows. Refuse it on every platform before linking — see
/// `nsl_codegen::linker::refuse_runtime_symbol_shadowing`.
fn refuse_shadowing_exports_or_exit(obj_paths: &[std::path::PathBuf], export_symbols: &[String]) {
    let names: Vec<&str> = export_symbols.iter().map(|s| s.as_str()).collect();
    if let Err(e) = nsl_codegen::linker::refuse_runtime_symbol_shadowing(obj_paths, &names) {
        for obj in obj_paths {
            let _ = std::fs::remove_file(obj);
        }
        nsl_log::nsl_log!(ERROR, "cli", "{e}");
        process::exit(1);
    }
}

/// M62: Write a matching C header next to the shared library when the
/// compile published one or more `@export` functions. No-op otherwise.
fn emit_c_header_if_any(
    exports_slot: &std::sync::Arc<
        std::sync::Mutex<Option<Vec<nsl_codegen::c_header::ExportInfo>>>,
    >,
    lib_path: &std::path::Path,
) {
    let exports = match exports_slot.lock() {
        Ok(guard) => match guard.as_ref() {
            Some(v) if !v.is_empty() => v.clone(),
            _ => return,
        },
        Err(_) => return,
    };
    let module_name = lib_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let header = nsl_codegen::c_header::emit(&exports, module_name);
    let header_path = lib_path.with_extension("h");
    match std::fs::write(&header_path, header) {
        Ok(()) => println!("Wrote C header {}", header_path.display()),
        Err(e) => nsl_log::nsl_log!(WARN, "cli", "warning: failed to write header '{}': {e}", header_path.display()),
    }
}

/// M62a: Multi-file shared library build.
fn run_build_shared_multi(
    file: &std::path::Path,
    output: Option<PathBuf>,
    dump_ir: bool,
    options: &nsl_codegen::CompileOptions,
    wrga_report: Option<&std::path::Path>,
) {
    let mut entry_wrga_plan: Option<nsl_codegen::wrga::WrgaPlan> = None;
    let mut source_map = SourceMap::new();
    let mut interner = Interner::new();
    // M62: allocate a slot the entry-module compile publishes @export
    // functions into, so we can emit a C header after linking.
    let exports_slot: std::sync::Arc<
        std::sync::Mutex<Option<Vec<nsl_codegen::c_header::ExportInfo>>>,
    > = std::sync::Arc::new(std::sync::Mutex::new(None));

    let graph = match crate::loader::load_all_modules(file, &mut source_map, &mut interner) {
        Ok(g) => g,
        Err(e) => {
            nsl_log::nsl_log!(ERROR, "cli", "error: {e}");
            process::exit(1);
        }
    };

    let temp_dir = super::create_scratch_dir(&format!("nsl_shared_{}", std::process::id()))
        .unwrap_or_else(|e| {
            nsl_log::nsl_log!(ERROR, "cli", "error: could not create temp dir: {e}");
            process::exit(1);
        });

    let mut obj_files: Vec<PathBuf> = Vec::new();

    // The entry's `@adapter` decorators go with the modules it imports (see
    // `options_for_imported_module`).
    // A module reads fields that another one stores into.
    let bound_options = {
        let mut bound = options.clone();
        let all_modules: Vec<&nsl_ast::Module> =
            graph.dep_order.iter().map(|p| &graph.modules[p].ast).collect();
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

    // As in run_build_multi: what each library's compile proves of its functions.
    let facts = std::sync::Arc::<std::sync::Mutex<nsl_codegen::OwnershipFacts>>::default();
    let proved = || facts.lock().unwrap_or_else(|e| e.into_inner()).clone();

    // Compile each module in dependency order (same as run_build_multi but with shared_lib options)
    for path in &graph.dep_order {
        let mod_data = &graph.modules[path];
        let is_entry = *path == graph.entry;

        let obj_bytes = if is_entry {
            let mut imported_fns = Vec::new();
            let mut imported_struct_layouts: HashMap<String, nsl_codegen::context::StructLayout> = HashMap::new();
            let mut imported_model_names = std::collections::HashSet::new();
            let mut imported_enum_variants = HashMap::new();
            let mut imported_enum_defs = HashMap::new();
            let mut imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>> = HashMap::new();
            let mut imported_model_field_types: HashMap<String, HashMap<String, String>> = HashMap::new();
            let mut imported_tensor_fields_without_dims: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            let mut imported_model_field_values: HashMap<String, HashMap<String, f64>> =
                HashMap::new();
            let mut imported_model_field_dims: HashMap<String, HashMap<String, Vec<i64>>> =
                HashMap::new();
            let mut imported_model_field_ranks: HashMap<String, HashMap<String, usize>> =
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

                // Inject previously-collected struct layouts from earlier deps
                for (name, layout) in &imported_struct_layouts {
                    temp_compiler.types.struct_layouts.insert(name.clone(), layout.clone());
                }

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

                let model_sigs = temp_compiler.build_model_signatures(dep_stmts);
                imported_fns.extend(model_sigs);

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

                // Extract model method bodies directly from AST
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

                imported_enum_variants.extend(dep_data.enum_variants.clone());
                imported_enum_defs.extend(dep_data.enum_defs.clone());
            }

            // Task 3 (B.1): forward entry-module decorator configs to codegen
            // and fail fast if --wrga-report is used without --source-ad.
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
            // effect on the multi-file shared-lib path.
            entry_options.analysis.csha_configs = crate::pipeline::module_data_to_csha_configs(mod_data);
            // Cycle-10 §5.3 Task 6: forward @checkpoint(policy=...) policies
            // from the entry module's semantic analysis into CompileOptions.
            entry_options.checkpoint.policies =
                crate::pipeline::module_data_to_checkpoint_policies(mod_data);
            entry_options.export.functions_out = Some(exports_slot.clone());
            // M62: route entry-module weight_index_map so @export model methods
            // can resolve `self.<field>` → weight index on the multi-file path.
            entry_options.weights.index_map = mod_data.weight_index_map.clone();
            // Item 5: constructor-argument folding over the WHOLE module
            // graph — a submodule's def and its instantiation routinely
            // live in different files, so per-module collection can never
            // see both sides.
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
            // Only the entry module's object may define the export-table
            // FFIs (`nsl_get_num_exports` / `nsl_get_export_name`); this
            // module still needs `shared_lib` (PIC) since its object is
            // linked into the same shared library. See
            // `ExportOptions::emit_table` for why the two are
            // separate flags.
            let mut import_options = imported_options.clone();
            import_options.export.emit_table = false;
            import_options.imported_model.functions.facts = proved();
            import_options.imported_model.facts_out = Some(facts.clone());
            let compiled = if mod_data.model_modules.is_empty() {
                nsl_codegen::compile_module(
                    &mod_data.ast,
                    &interner,
                    &mod_data.type_map,
                    &mod_data.module_prefix,
                    dump_ir,
                    &import_options,
                )
            } else {
                // A function of it was copied for a model of another module.
                let lib = super::normal::library_imports(&graph, path, &interner, &source_map, &layout_options);
                import_options.imported_model.functions = graph.imported_functions(&interner, path);
                import_options.imported_model.functions.facts = proved();
                nsl_codegen::compile_module_with_imports(
                    &mod_data.ast,
                    &interner,
                    &mod_data.type_map,
                    &mod_data.module_prefix,
                    &lib.fns,
                    lib.struct_layouts,
                    lib.model_names,
                    lib.model_method_bodies,
                    dump_ir,
                    &import_options,
                )
            };
            match compiled {
                Ok(bytes) => bytes,
                Err(e) => crate::pipeline::exit_on_codegen_error_in(&source_map, &e, path),
            }
        };

        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let obj_path = temp_dir.join(format!("{stem}_{}.o", obj_files.len()));

        if let Err(e) = std::fs::write(&obj_path, &obj_bytes) {
            nsl_log::nsl_log!(ERROR, "cli", "error: could not write object file '{}': {e}", obj_path.display());
            process::exit(1);
        }

        obj_files.push(obj_path);
    }

    emit_wrga_report(&entry_wrga_plan, wrga_report, &options.wrga.check);

    let lib_path = if let Some(out) = output {
        out
    } else {
        nsl_codegen::linker::default_shared_lib_path(file)
    };

    // M62 Task 6: propagate @export symbols to the linker on MSVC.
    let export_symbols: Vec<String> = exports_slot
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|v| v.iter().map(|e| e.symbol_name.clone()).collect()))
        .unwrap_or_default();
    // Sibling packed-array dispatch wrappers (`<name>__nsl_dispatch`); see
    // single-file path above for rationale.
    let dispatch_symbols: Vec<String> = export_symbols
        .iter()
        .map(|s| format!("{}__nsl_dispatch", s))
        .collect();
    // M62 Task 9: mirror the single-file path and re-export runtime lifecycle
    // symbols so ctypes callers can load weights + call exports through the
    // generated DLL without loading a separate runtime DLL.
    // `mut` is only used when --features onnx-rt-op is on; harmless otherwise.
    #[allow(unused_mut)]
    let mut runtime_exports: Vec<&'static str> = vec![
        "nsl_model_create",
        "nsl_model_create_with_lib",
        "nsl_model_destroy",
        "nsl_model_forward",
        // nslpy binds this on the shared-lib path (NslModel.forward); it was
        // missing from both lists while every OTHER dispatch symbol was here,
        // so MSVC stripped it and forward() was dead on Windows.
        "nsl_model_forward_dlpack",
        "nsl_model_forward_grad",
        "nsl_model_backward",
        "nsl_grad_context_destroy",
        "nsl_model_call",
        "nsl_model_call_dlpack",
        "nsl_model_export_count",
        "nsl_model_lookup_function",
        "nsl_model_get_weight_ptrs",
        "nsl_model_get_num_weights",
        "nsl_model_num_weights",
        "nsl_get_last_error",
        "nsl_clear_error",
        "nsl_set_error_cstr",
        "nsl_desc_to_tensor",
        "nsl_tensor_to_desc_ffi",
        "nsl_tensor_free",
        "nsl_get_num_exports",
        "nsl_get_export_name",
        "nsl_get_export_signature_json",
        "nsl_dispatch_apply_result",
        "nsl_dispatch_apply_scalar_result",
        "nsl_dispatch_ownership_arm",
        "nsl_dispatch_ownership_release",
        "nsl_dispatch_ownership_finish_alloc",
        "nsl_model_call_into",
        "nsl_model_call_alloc",
        "nsl_model_get_export_signature",
        // The DLPack trio was missing from this list while nslpy binds all
        // three — Linux worked only by ELF default visibility; on MSVC the
        // symbols were stripped.
        "nsl_dlpack_export",
        "nsl_dlpack_import",
        "nsl_dlpack_free",
        "nsl_dl_path_for_fn_addr",
        "nsl_free_cstr",
    ];
    // M62b Spec C — mirror single-file path: surface `RegisterCustomOps` for the
    // MSVC linker when nsl-cli is built with --features onnx-rt-op.
    #[cfg(feature = "onnx-rt-op")]
    runtime_exports.push("RegisterCustomOps");
    let mut export_refs: Vec<&str> = export_symbols.iter().map(|s| s.as_str()).collect();
    export_refs.extend(dispatch_symbols.iter().map(|s| s.as_str()));
    export_refs.extend_from_slice(&runtime_exports);

    crate::commands::build::emit_pass_trace();
    // Milestone A: reconcile requested surfaces before the artifact links.
    crate::activation_enforce::enforce_from_argv(nsl_codegen::pass_registry::Subcommand::Build);
    refuse_shadowing_exports_or_exit(&obj_files, &export_symbols);
    match nsl_codegen::linker::link_shared_with_exports(&obj_files, &lib_path, &export_refs) {
        Ok(()) => {
            // Whole scratch directory — see normal.rs.
            super::cleanup_temp_dir(&temp_dir);
            println!("Built shared library {}", lib_path.display());
        }
        Err(e) => {
            nsl_log::nsl_log!(ERROR, "cli", "link error: {e}");
            process::exit(1);
        }
    }

    emit_c_header_if_any(&exports_slot, &lib_path);
}
