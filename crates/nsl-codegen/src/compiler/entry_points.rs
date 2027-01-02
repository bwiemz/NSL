use std::collections::{HashMap, HashSet};

use cranelift_codegen::ir::Signature;
use cranelift_module::Linkage;

use nsl_lexer::Interner;
use nsl_semantic::checker::TypeMap;

use super::{Compiler, StandaloneConfig};
use crate::error::CodegenError;

/// Dev Tools Phase 2, Task 4: run the profiling walker once and stash its
/// output on the compiler so kernel-launch sites can attach compile-time
/// predictions by `NodeId`.  Non-fatal: a walker error is logged to stderr
/// (under `NSL_DEBUG`) and leaves the maps empty — profiling is advisory and
/// must never break a build.
fn run_profile_pre_pass(
    compiler: &mut Compiler<'_>,
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    options: &crate::CompileOptions,
) {
    use crate::gpu_specs::find_gpu;
    use crate::profiling::instrument::ManifestBuilder;
    use crate::profiling::shape_env::ShapeEnv;
    use crate::profiling::types::EntryKind;
    use crate::profiling::walker::walk_ops;

    let env = ShapeEnv::with_defaults();
    let target_gpu = options.target_gpu.as_str();
    let dtype = options.dtype.as_str();

    let gpu = match find_gpu(target_gpu) {
        Some(g) => g,
        None => {
            if std::env::var("NSL_DEBUG").is_ok() {
                nsl_log::nsl_log!(WARN, "nsl", 
                    "[nsl] profile_kernels: unknown GPU target {:?}, skipping pre-pass",
                    target_gpu
                );
            }
            return;
        }
    };

    // The walker expects an `&AnalysisResult` but only reads `type_map`.
    // Construct a minimal synthetic result from the `TypeMap` we already have.
    let analysis = nsl_semantic::AnalysisResult {
        diagnostics: Vec::new(),
        type_map: type_map.clone(),
        model_calls: Vec::new(),
        rewrites: Default::default(),
        class_values: Default::default(),
        scopes: nsl_semantic::scope::ScopeMap::new(),
        ownership_info: std::collections::HashMap::new(),
        #[cfg(feature = "experimental-wrga")]
        wrga_configs: Vec::new(),
        #[cfg(feature = "experimental-wrga")]
        freeze_configs: Vec::new(),
        #[cfg(feature = "experimental-wrga")]
        adapter_configs: Vec::new(),
        #[cfg(feature = "experimental-csha")]
        csha_configs: Vec::new(),
        weight_index_map: std::collections::HashMap::new(),
        checkpoint_policies: std::collections::HashMap::new(),
        fused_ce_configs: Vec::new(),
        #[cfg(feature = "experimental-cpkd")]
        fused_kl_ce_configs: Vec::new(),
        pca_configs: Vec::new(),
        fn_effects: Default::default(),
    };

    // Task 6 + Phase 2.5 Task 4: populate source text/name so
    // SourceSpanJson::from_span produces real line numbers in manifest records.
    // Source-text priority: explicit options → disk fallback → empty.  Runs
    // before walk_ops so source context is ready even if the walker fails,
    // and before any fusion decisions are made.
    compiler.source_text = match &options.dev_tools.profile_source_text {
        Some(s) => s.clone(),
        None => options
            .dev_tools.profile_source_file_name
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_default(),
    };
    compiler.source_file_name = options
        .dev_tools.profile_source_file_name
        .clone()
        .unwrap_or_default();

    match walk_ops(ast, &analysis, interner, EntryKind::Auto, &env, gpu, dtype) {
        Ok(report) => {
            compiler.prediction_map = report
                .ops
                .iter()
                .filter_map(|op| op.origin_node.map(|nid| (nid, op.clone())))
                .collect();
            compiler.manifest_builder = Some(ManifestBuilder::new(target_gpu, dtype));
            // Phase 2.5 Task 3: seed the Compiler-owned plan so later fusion
            // passes (apply_epilogue_fusion, apply_reduction_fusion) can write
            // into the same instance that `fusion_constituents` reads at
            // launch-emit time. Copy WRGA-level adapter-fusion groups if a
            // recent @train compile produced them; otherwise start empty.
            let seeded = compiler
                .bus
                .wrga_plan()
                .map(|p| p.fusion.clone())
                .unwrap_or_default();
            compiler.fusion_plan_for_profile = Some(seeded);
        }
        Err(e) => {
            if std::env::var("NSL_DEBUG").is_ok() {
                nsl_log::nsl_log!(WARN, "nsl", 
                    "[nsl] profile_kernels: walker failed ({}), continuing without predictions",
                    e
                );
            }
        }
    }
}

/// Install the whole-program facts every codegen entry point needs, before any
/// body lowering.
///
/// There are eight entry points and they all need the same two things, so they
/// go in together rather than as two calls a ninth entry point could get half
/// right. `entry_point_facts_drift` pins that every `Compiler::new` in this
/// file is followed by this call.
pub(crate) fn install_per_compile_program_facts(
    compiler: &mut Compiler<'_>,
    ast: &nsl_ast::Module,
    interner: &Interner,
) -> Result<(), crate::CodegenError> {
    // `-w`: the binding to the weights file goes to every module's compile,
    // including the modules the entry imports, which load no weight map of
    // their own: their constructors load the file into the models they
    // define all the same.
    compiler.features.weight_binding = compiler.compile_options.weights.bind.clone();
    // `--fuse-lm-head require` off the source-AD path can never fuse, so it
    // must refuse HERE rather than compile a clean, plausible, unfused build
    // (the same backstop posture as parameter_plan's dtype refusals). The
    // in-compile check at the tape-fallback site covers extraction failure;
    // this covers the lane that never enabled source AD at all.
    if compiler.compile_options.lm_head_fusion
        == crate::lm_head_inference::LmHeadFusion::Require
        && !compiler.compile_options.source_ad
    {
        return Err(crate::CodegenError::new(
            "--fuse-lm-head require needs --source-ad (or --pretrain-optimized):              the fused LM head only exists on the source-AD path, so without it              `require` would pass while fusing nothing",
        ));
    }
    // Item 4: the token-row count an inferred fused LM head is sized from.
    // Scanned ONCE here, not at the train block, so the WGGO pre-pass and the
    // real extraction see the same answer — a pre-pass that planned against an
    // unfused tape while the real tape fused would put WGGO's plan and the
    // emitted graph out of step.
    compiler.lm_head_loader_scan =
        crate::lm_head_inference::scan_dataloaders(ast, interner);
    Ok(())
}

/// Dev Tools Phase 2, Task 6: drain `Compiler.manifest_builder` (if set) and
/// write the resulting kernel-profile manifest to
/// `options.dev_tools.manifest_output_path`.  Non-fatal on any failure — profiling is
/// advisory and must never break a build.  Called from each codegen entry
/// function's latest reliable success path.
fn write_manifest_if_needed(compiler: &mut Compiler<'_>, options: &crate::CompileOptions) {
    let Some(mb) = compiler.manifest_builder.take() else {
        return;
    };
    let manifest = mb.finish();
    if let Some(out_path) = &options.dev_tools.manifest_output_path {
        match crate::profiling::instrument::write_manifest(out_path, &manifest) {
            Ok(_) => {
                if std::env::var("NSL_DEBUG").is_ok() {
                    nsl_log::nsl_log!(INFO, "profile", 
                        "[profile] wrote manifest with {} kernels to {}",
                        manifest.kernels.len(),
                        out_path.display()
                    );
                }
            }
            Err(e) => {
                nsl_log::nsl_log!(WARN, "codegen", 
                    "warning: failed to write profile manifest to {}: {}",
                    out_path.display(),
                    e
                );
            }
        }
    } else if std::env::var("NSL_DEBUG").is_ok() {
        nsl_log::nsl_log!(WARN, "profile", 
            "[profile] manifest_builder set but no manifest_output_path — \
             skipping write ({} kernels)",
            manifest.kernels.len()
        );
    }
}

/// M52 / CPDT follow-up: shared weight-loading path for every codegen entry
/// point.  When `options.weights.file` is set, loads the safetensors file,
/// runs sparsity analysis + dead-weight elimination + optional weight-analysis
/// report + M52d scale computation, and stashes the resulting `WeightMap` +
/// integrity hash on the compiler.  A missing/unreadable file is a hard error.
/// A `None` weight path is a silent no-op — callers that intentionally skip
/// weights (standalone export, library-module precompile) can simply not set
/// `weight_file`.
///
/// Load-bearing for CPDT Phase 1: `stmt_pass_bridges.rs::invoke_cpdt_if_enabled` reads
/// `compiler.features.weight_map.as_ref()`, so the multi-file entry points
/// `compile_module_with_imports_best_effort_plan` and
/// `compile_entry_returning_plan` must call this helper before compiling any
/// user-function body — otherwise CPDT silently no-ops on every real program
/// that uses `from X import Y` or a `train(...)` block.
pub(crate) fn load_and_register_weights_if_needed(
    compiler: &mut Compiler<'_>,
    options: &crate::CompileOptions,
) -> Result<(), CodegenError> {
    let Some(weight_path) = options.weights.file.as_ref() else {
        return Ok(());
    };

    let mut wmap = crate::weight_aware::WeightMap::load(weight_path).map_err(|e| {
        crate::error::CodegenError::new(format!("failed to load weights: {}", e))
    })?;
    let integrity = crate::weight_aware::WeightIntegrity::new(*wmap.hash());
    for (name, dtype) in wmap.unread() {
        nsl_log::nsl_log!(INFO, "nsl",
            "[nsl] weight-aware: '{name}' is stored as {dtype}, which the compiler does not analyze"
        );
    }

    // CPDT Part III v2.7 — HF Mixtral auto-pack.
    //
    // Scan the freshly-loaded WeightMap for HF Mixtral per-expert
    // patterns (`<prefix>.experts.{e}.w{1,2,3}.weight`) and rewrite
    // each detected block in place into NSL packed convention so the
    // downstream `derive_v3_dims` / `derive_v4_dims` can resolve them.
    // Per-block atomicity is provided by v2.6's two-phase commit;
    // cross-block failures don't roll back successful blocks (a user
    // with one bad MoE layer still gets every other layer packed).
    //
    // The auto-pack is an UNCONDITIONAL post-load pass — a no-op when
    // no HF patterns are found, so no CLI flag is needed to gate it.
    // Users with non-HF safetensors (NSL-packed or other MoE
    // conventions) see no behavior change. Users with HF Mixtral
    // safetensors get the pack for free.
    #[cfg(feature = "experimental-cpdt")]
    {
    let auto_pack = crate::moe_hf_pack::pack_all_detected_hf_mixtral_blocks(&mut wmap);
    if !auto_pack.packed.is_empty() {
        nsl_log::nsl_log!(INFO, "nsl", 
            "[nsl] CPDT v2.7: auto-packed {} HF Mixtral MoE block{} into NSL convention",
            auto_pack.packed.len(),
            if auto_pack.packed.len() == 1 { "" } else { "s" },
        );
        for (block, _) in &auto_pack.packed {
            nsl_log::nsl_log!(INFO, "codegen", 
                "  - {} (num_experts={})",
                block.hf_prefix, block.num_experts,
            );
        }
    }
    if !auto_pack.bias_packed.is_empty() {
        nsl_log::nsl_log!(INFO, "nsl", 
            "[nsl] CPDT v2.15: auto-packed v4 biases for {} HF Mixtral MoE block{}",
            auto_pack.bias_packed.len(),
            if auto_pack.bias_packed.len() == 1 { "" } else { "s" },
        );
        for (block, _) in &auto_pack.bias_packed {
            nsl_log::nsl_log!(INFO, "codegen", 
                "  - {} (num_experts={})",
                block.hf_prefix, block.num_experts,
            );
        }
    }
    if !auto_pack.failed.is_empty() || !auto_pack.bias_failed.is_empty() {
        let mut msg = String::from(
            "CPDT v2.7/v2.15/v2.16: HF Mixtral auto-pack failed for one or more detected blocks:\n",
        );
        use std::fmt::Write as _;
        for (block, err) in &auto_pack.failed {
            let _ = writeln!(msg, "  - {} (weights): {}", block.hf_prefix, err);
        }
        for (block, err) in &auto_pack.bias_failed {
            let kind = if matches!(err, crate::moe_hf_pack::PackError::BiasesWithoutWeights { .. }) {
                "biases-without-weights"
            } else {
                "biases"
            };
            let _ = writeln!(msg, "  - {} ({}): {}", block.hf_prefix, kind, err);
        }
        if !auto_pack.packed.is_empty() || !auto_pack.bias_packed.is_empty() {
            let _ = std::fmt::Write::write_str(
                &mut msg,
                "\nNote: other blocks WERE successfully packed in place (per-block \
                 atomicity preserved). Rebuilding after fixing the failed blocks will \
                 not double-pack the successful ones.",
            );
        }
        return Err(crate::error::CodegenError::new(msg));
    }
    }

    // Sparsity analysis for sparse codegen / dead-weight elimination.
    if options.weights.config.sparse_codegen || options.weights.config.dead_weight_elim {
        let names: Vec<String> = wmap.names().map(|s| s.to_string()).collect();
        for name in &names {
            if let Some(entry) = wmap.get_mut(name) {
                entry.analyze_sparsity(&options.weights.config);
            }
        }
    }

    // Dead-weight elimination.
    if options.weights.config.dead_weight_elim {
        let eliminator =
            crate::weight_aware::DeadWeightEliminator::new(&options.weights.config);
        let names: Vec<String> = wmap.names().map(|s| s.to_string()).collect();
        for name in &names {
            if let Some(entry) = wmap.get_mut(name) {
                eliminator.eliminate(entry);
            }
        }
    }

    // Optional --weight-analysis report.
    if options.weights.analysis {
        crate::weight_aware::print_weight_analysis_report(&wmap, &options.weights.config);
    }

    // M52d: compile-time quantization scales for FP8/INT8 weights.
    {
        let names: Vec<String> = wmap.names().map(|s| s.to_string()).collect();
        for name in &names {
            if let Some(entry) = wmap.get(name)
                && let Some(scale) = entry.compute_scale()
            {
                compiler.memory.weight_scales.insert(name.clone(), scale);
            }
        }
        if !compiler.memory.weight_scales.is_empty() {
            nsl_log::nsl_log!(INFO, "nsl", 
                "[nsl] M52d: computed compile-time scales for {} quantized weights",
                compiler.memory.weight_scales.len()
            );
        }
    }

    nsl_log::nsl_log!(INFO, "nsl", 
        "[nsl] loaded {} weights from {} (SHA-256: {})",
        wmap.len(),
        wmap.source_path(),
        integrity.hash_hex
    );

    if let Some(binding) = options.weights.bind.as_ref() {
        let specializable =
            binding.stored.keys().filter(|name| binding.writes.written(name).is_none()).count();
        match binding.writes.all_written.as_deref() {
            Some(reason) => nsl_log::nsl_log!(
                INFO,
                "nsl",
                "[nsl] weight-aware: the model is loaded from {}; no rewrite depends on its \
                 values: {reason}",
                binding.path.display()
            ),
            None => nsl_log::nsl_log!(
                INFO,
                "nsl",
                "[nsl] weight-aware: the model is loaded from {}; rewrites may depend on the \
                 values of {specializable} of its {} tensors, which the program checks at \
                 startup",
                binding.path.display(),
                binding.stored.len()
            ),
        }
    }
    compiler.features.weight_integrity = Some(integrity);
    compiler.features.weight_map = Some(wmap);
    Ok(())
}

/// Whole-program static-shape tensor slab allocation (shared by `compile` and
/// split-object harness codegen so `MemoryPlanner` has one canonical site).
pub(crate) fn plan_program_memory_slab(
    compiler: &mut Compiler<'_>,
    ast: &nsl_ast::Module,
    stmts: &[nsl_ast::StmtId],
    type_map: &TypeMap,
    interner: &Interner,
    options: &crate::CompileOptions,
) -> Result<(), CodegenError> {
    use crate::memory_planner::*;
    let allocs = analyze_ast_liveness(&ast.arena, stmts, type_map, interner);
    if !allocs.is_empty() {
        let plannable: Vec<_> = allocs.iter().filter(|a| a.is_plannable()).cloned().collect();
        if !plannable.is_empty() {
            let _phase = crate::pass_trace::enter_phase(
                crate::pass_registry::CompilePhase::Lowering,
            );
            let graph = InterferenceGraph::build(&plannable);
            let sched = compiler.passes.scheduler();
            let plan = sched
                .schedule("MemoryPlanner", None, || plan_slab(&allocs, &graph))
                .map_err(crate::error::CodegenError::new)?
                .finish(&compiler.bus)
                .map_err(crate::error::CodegenError::new)?;

            if options.memory.report || plan.total_bytes > 0 {
                let report = format_memory_report(&allocs, &plan);
                nsl_log::nsl_log!(INFO, "nsl", "[nsl] {}", report);
            }

            if let Some(budget) = options.memory.vram_budget
                && let Some(err_msg) = check_vram_budget(&plan, budget)
            {
                return Err(crate::error::CodegenError::new(err_msg));
            }

            for alloc in &plannable {
                if let Some(&(_slot_id, offset)) = plan.assignments.get(&alloc.id) {
                    compiler
                        .memory
                        .slab_name_offsets
                        .insert(alloc.name.clone(), offset);
                }
            }
            compiler.memory.slab_plan = Some(plan);
        }
    } else if options.memory.report {
        nsl_log::nsl_log!(
            INFO,
            "nsl",
            "[nsl] Memory plan: no static-shape tensor allocations found"
        );
    }
    Ok(())
}

/// Main entry point (single-file, backward compatible).
pub fn compile(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> Result<Vec<u8>, CodegenError> {
    compile_returning_plan(ast, interner, type_map, dump_ir, options).map(|(b, _)| b)
}

/// Same as [`compile`] but also returns any `WrgaPlan` stashed on the compiler
/// during `@train` block lowering (Milestone B.1 Task 2).
///
/// Used by `nsl build --wrga-report` to surface WRGA analysis to the user.
pub fn compile_returning_plan(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> Result<(Vec<u8>, Option<crate::wrga::WrgaPlan>), CodegenError> {
    compile_returning_plan_impl(ast, interner, type_map, dump_ir, options, None)
}

/// Dev-tools paper completion: run the full pipeline while capturing real
/// train-block artifacts (WengertTape, per-var size hints, fusion plan) for
/// `nsl profile`'s real path.
///
/// Returns the captures ALONGSIDE the compile result rather than inside it:
/// minimal profile-driven compiles routinely fail AFTER extraction (e.g. on
/// unresolved optimizer stdlib symbols — the `nsl check --csha-report` path
/// documents the same failure mode), and the captures are exactly what the
/// caller wants in that case. `(None, Ok(..))` means the module compiled
/// but had no source-AD train block to capture.
pub fn compile_with_profile_captures(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    options: &crate::CompileOptions,
) -> (
    Option<crate::profiling::captures::ProfileCaptures>,
    Result<(Vec<u8>, Option<crate::wrga::WrgaPlan>), CodegenError>,
) {
    let slot: crate::profiling::captures::ProfileCaptureSlot =
        std::rc::Rc::new(std::cell::RefCell::new(None));
    let result =
        compile_returning_plan_impl(ast, interner, type_map, false, options, Some(slot.clone()));
    let captures = slot.borrow_mut().take();
    (captures, result)
}

fn compile_returning_plan_impl(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    dump_ir: bool,
    options: &crate::CompileOptions,
    capture_slot: Option<crate::profiling::captures::ProfileCaptureSlot>,
) -> Result<(Vec<u8>, Option<crate::wrga::WrgaPlan>), CodegenError> {
    let mut compiler = Compiler::new(&ast.arena, interner, type_map, options)?;
    compiler.profile_capture_slot = capture_slot;
    install_per_compile_program_facts(&mut compiler, ast, interner)?;

    // Milestone A: log the entry module's decorators so the CLI can reconcile
    // every requested surface against the disposition log after the compile.
    crate::activation::note_entry_module_decorators(ast, interner);

    // M52: load weights if --weights was provided.
    load_and_register_weights_if_needed(&mut compiler, options)?;

    compiler.dump_ir = dump_ir;

    // Dev Tools Phase 2, Task 4/6: run the kernel-profile pre-pass before any
    // body codegen so downstream kernel-launch sites can record manifest
    // entries keyed by `NodeId`.
    if options.dev_tools.profile_kernels {
        run_profile_pre_pass(&mut compiler, ast, interner, type_map, options);
    }

    compiler.intern_string("")?;
    let stmts = ast.stmts();
    compiler.collect_strings(stmts)?;
    compiler.collect_enums(stmts)?;
    compiler.collect_module_consts(stmts)?;
    compiler.collect_structs(stmts)?;
    compiler.collect_models(stmts)?;
    // CPDT Part III: non-WGGO MoE dead-expert prune. Runs here (not under the
    // WGGO-gated invoke_cpdt_if_enabled) so it's reachable with --cpdt --weights
    // alone. No-op unless cpdt Full + a @moe config + a loaded WeightMap.
    // CPDT §6.1 — `@cpdt(...)` train-block decorator (must precede the
    // mode/cluster-reading passes below so the decorator's source-level
    // configuration is authoritative when present).
    #[cfg(feature = "experimental-cpdt")]
    {
        let cpdt_decor_outcome = crate::cpdt_decorator::apply_cpdt_decorator_from_ast(
            ast, interner, &mut compiler,
        );
        crate::cpdt_decorator::report_outcome(&cpdt_decor_outcome);
        let moe_pruned = crate::cpdt_expert_prune::run_moe_prune_pass(&mut compiler);
        let moe_raised = crate::cpdt_moe_capacity::run_moe_capacity_pass(&mut compiler);
        crate::cpdt_moe_capacity::record_moe_disposition(&compiler, moe_pruned + moe_raised);
    }
    compiler.declare_runtime_functions()?;
    compiler.declare_user_functions(stmts)?;
    // M39b: Apply vmap AST transforms and register batched function variants
    let vmap_results = compiler.apply_vmap_transforms(ast)?;
    compiler.register_batched_functions(&vmap_results);
    compiler.compile_datatype_defs(stmts)?;
    compiler.compile_kernels(stmts)?;
    // B.2.1 Task 5.5: pre-populate adapter_sites + bus.wrga_plan from the
    // user-facing @adapter decorators BEFORE model methods (e.g. `forward`)
    // are compiled. Without this, the Task 3 LoRA AST rewrite never fires
    // because adapter_sites is empty at that point (train-block WRGA
    // invocation happens later, inside compile_main).
    #[cfg(feature = "experimental-wrga")]
    {
        crate::wrga_prescan::prescan_adapter_sites_from_decorators(&mut compiler)?;
        crate::wrga_prescan::rewrite_model_method_bodies_with_adapter_sites(&mut compiler);
    }
    compiler.compile_flash_attention_kernels(stmts)?;
    compiler.compile_user_functions(stmts)?;
    // M39c: Compile batched function bodies (after user functions, before main)
    compiler.compile_batched_functions(&vmap_results)?;
    // M36: Memory planner — compile-time slab allocation for GPU tensors.
    // Run BEFORE compile_main so the slab plan is available during codegen.
    plan_program_memory_slab(&mut compiler, ast, stmts, type_map, interner, options)?;

    compiler.compile_main(stmts)?;
    compiler.compile_pending_lambdas()?;

    // Milestone A (path-divergence fix): the fusion report was printed ONLY
    // by `compile_entry_returning_plan` — a single-file
    // `nsl build --fusion-report` set `report_enabled` and then produced no
    // report at all. Mirror the entry path's block.
    if compiler.fusion.report_enabled {
        crate::fusion_report::print_fusion_report(
            &compiler.fusion.events,
            &compiler.fusion.barriers,
        );
    }

    // M52: Embed weight hash if weights were loaded
    compiler.embed_weight_hash()?;
    let plan = compiler.bus.wrga_plan().cloned();
    // M62: Emit C-ABI wrapper bodies for @export functions before finalize.
    compiler.emit_export_wrappers()?;
    // Dev Tools Phase 2, Task 6: write the profile manifest before finalize
    // consumes the compiler.
    write_manifest_if_needed(&mut compiler, options);
    let bytes = compiler.finalize()?;
    Ok((bytes, plan))
}

/// Compile for standalone export: like `compile()` but uses `compile_standalone_main()`
/// which initialises the weight provider and standalone arg parser before user code.
pub fn compile_standalone(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    config: StandaloneConfig,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> Result<Vec<u8>, CodegenError> {
    let (res, _plan) =
        compile_standalone_best_effort_plan(ast, interner, type_map, config, dump_ir, options);
    res
}

/// Task 4 (B.2): same as [`compile_standalone`] but also returns any `WrgaPlan`
/// stashed on the compiler during `@train` block lowering.  Used by
/// `nsl build --standalone --wrga-report` to surface WRGA analysis even when
/// later codegen stages fail.
pub fn compile_standalone_returning_plan(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    config: StandaloneConfig,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> (Result<Vec<u8>, CodegenError>, Option<crate::wrga::WrgaPlan>) {
    compile_standalone_best_effort_plan(ast, interner, type_map, config, dump_ir, options)
}

fn compile_standalone_best_effort_plan(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    config: StandaloneConfig,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> (Result<Vec<u8>, CodegenError>, Option<crate::wrga::WrgaPlan>) {
    let mut compiler = match Compiler::new(&ast.arena, interner, type_map, options) {
        Ok(c) => c,
        Err(e) => return (Err(e), None),
    };
    if let Err(e) =
        install_per_compile_program_facts(&mut compiler, ast, interner)
    {
        return (Err(e), None);
    }
    compiler.dump_ir = dump_ir;
    compiler.standalone_config = Some(config);

    // Milestone A: this flavor's driver runs activation enforcement, so it
    // must feed the decorator request log like the normal paths — review
    // caught standalone enforcing against an EMPTY log, which silently
    // exempted decorators on exactly this flavor.
    crate::activation::note_entry_module_decorators(ast, interner);

    let pre_finalize = (|| -> Result<(), CodegenError> {
        compiler.intern_string("")?;
        let stmts = ast.stmts();
        compiler.collect_strings(stmts)?;
        compiler.collect_enums(stmts)?;
        compiler.collect_module_consts(stmts)?;
        compiler.collect_structs(stmts)?;
        compiler.collect_models(stmts)?;
        compiler.declare_runtime_functions()?;
        compiler.declare_user_functions(stmts)?;
        let vmap_results = compiler.apply_vmap_transforms(ast)?;
        compiler.register_batched_functions(&vmap_results);
        compiler.compile_datatype_defs(stmts)?;
        compiler.compile_kernels(stmts)?;
        #[cfg(feature = "experimental-wrga")]
        {
            crate::wrga_prescan::prescan_adapter_sites_from_decorators(&mut compiler)?;
            crate::wrga_prescan::rewrite_model_method_bodies_with_adapter_sites(&mut compiler);
        }
        compiler.compile_flash_attention_kernels(stmts)?;
        compiler.compile_user_functions(stmts)?;
        compiler.compile_batched_functions(&vmap_results)?;
        compiler.compile_standalone_main(stmts)?;
        compiler.compile_pending_lambdas()?;
        // M62: Emit C-ABI wrapper bodies for @export functions before finalize.
        compiler.emit_export_wrappers()?;
        Ok(())
    })();
    let plan = compiler.bus.wrga_plan().cloned();
    // Dev Tools Phase 2, Task 6: write the profile manifest before finalize.
    if pre_finalize.is_ok() {
        write_manifest_if_needed(&mut compiler, options);
    }
    let result = pre_finalize.and_then(|()| compiler.finalize());
    (result, plan)
}

/// Compile in test mode: functions are compiled normally but main() dispatches
/// to @test functions based on `--run <name>` argv. Returns (object_bytes, test_fn_names).
pub fn compile_test(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> Result<(Vec<u8>, Vec<String>), CodegenError> {
    let mut compiler = Compiler::new(&ast.arena, interner, type_map, options)?;
    install_per_compile_program_facts(&mut compiler, ast, interner)?;
    compiler.dump_ir = dump_ir;
    compiler.intern_string("")?;
    let stmts = ast.stmts();
    compiler.collect_strings(stmts)?;
    compiler.collect_enums(stmts)?;
    compiler.collect_module_consts(stmts)?;
    compiler.collect_structs(stmts)?;
    compiler.collect_models(stmts)?;
    compiler.declare_runtime_functions()?;
    compiler.declare_user_functions(stmts)?;
    // M39b: Apply vmap AST transforms and register batched function variants
    let vmap_results = compiler.apply_vmap_transforms(ast)?;
    compiler.register_batched_functions(&vmap_results);
    compiler.compile_datatype_defs(stmts)?;
    compiler.compile_kernels(stmts)?;
    compiler.compile_flash_attention_kernels(stmts)?;
    compiler.compile_user_functions(stmts)?;
    // M39c: Compile batched function bodies
    compiler.compile_batched_functions(&vmap_results)?;
    compiler.compile_pending_lambdas()?;
    let test_fns = compiler.registry.test_fns.clone();
    if test_fns.is_empty() {
        return Err(CodegenError::new("no @test functions found".to_string()));
    }
    compiler.compile_test_main()?;
    // M62: Emit C-ABI wrapper bodies for @export functions before finalize.
    compiler.emit_export_wrappers()?;
    // Dev Tools Phase 2, Task 6: write the profile manifest before finalize.
    write_manifest_if_needed(&mut compiler, options);
    let bytes = compiler.finalize()?;
    Ok((bytes, test_fns))
}

/// Compile a library module (non-entry). Functions use Linkage::Export, no main().
pub fn compile_module(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    module_prefix: &str,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> Result<Vec<u8>, CodegenError> {
    compile_module_with_imports(
        ast,
        interner,
        type_map,
        module_prefix,
        &[],
        HashMap::new(),
        HashSet::new(),
        HashMap::new(),
        dump_ir,
        options,
    )
}

/// Compile a library module with imported symbols from its own dependencies.
#[allow(clippy::too_many_arguments)]
pub fn compile_module_with_imports(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    module_prefix: &str,
    imported_fns: &[(String, String, Signature)],
    imported_struct_layouts: HashMap<String, crate::context::StructLayout>,
    imported_model_names: HashSet<String>,
    // Model -> method -> FnDef for models defined in DEPENDENCY modules.
    // `collect_models` only ever sees THIS module's AST, so without these an
    // imported callee's body is invisible to the escape analysis and every
    // argument passed to it must stay conservative. `compile_entry` has had
    // this since it shipped; the module path never did.
    imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> Result<Vec<u8>, CodegenError> {
    compile_module_with_imports_returning_plan(
        ast,
        interner,
        type_map,
        module_prefix,
        imported_fns,
        imported_struct_layouts,
        imported_model_names,
        imported_model_method_bodies,
        dump_ir,
        options,
    )
    .map(|(bytes, _)| bytes)
}

/// Task 4: same as `compile_module_with_imports` but also returns the last
/// `WrgaPlan` stashed on the `Compiler` during this compile (if any).  On
/// error, the plan is *discarded* — use
/// [`compile_module_with_imports_best_effort_plan`] when you need to observe
/// the plan produced before a later codegen failure.
#[allow(clippy::too_many_arguments)]
pub fn compile_module_with_imports_returning_plan(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    module_prefix: &str,
    imported_fns: &[(String, String, Signature)],
    imported_struct_layouts: HashMap<String, crate::context::StructLayout>,
    imported_model_names: HashSet<String>,
    // Model -> method -> FnDef for models defined in DEPENDENCY modules.
    // `collect_models` only ever sees THIS module's AST, so without these an
    // imported callee's body is invisible to the escape analysis and every
    // argument passed to it must stay conservative. `compile_entry` has had
    // this since it shipped; the module path never did.
    imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> Result<(Vec<u8>, Option<crate::wrga::WrgaPlan>), CodegenError> {
    let (res, plan) = compile_module_with_imports_best_effort_plan(
        ast,
        interner,
        type_map,
        module_prefix,
        imported_fns,
        imported_struct_layouts,
        imported_model_names,
        imported_model_method_bodies,
        dump_ir,
        options,
    );
    res.map(|bytes| (bytes, plan))
}

/// Task 4: like `compile_module_with_imports_returning_plan` but returns the
/// plan *even when codegen fails*, so test harnesses can assert on WRGA
/// behaviour without a full link-ready object.
#[allow(clippy::too_many_arguments)]
pub fn compile_module_with_imports_best_effort_plan(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    module_prefix: &str,
    imported_fns: &[(String, String, Signature)],
    imported_struct_layouts: HashMap<String, crate::context::StructLayout>,
    imported_model_names: HashSet<String>,
    // Model -> method -> FnDef for models defined in DEPENDENCY modules.
    // `collect_models` only ever sees THIS module's AST, so without these an
    // imported callee's body is invisible to the escape analysis and every
    // argument passed to it must stay conservative. `compile_entry` has had
    // this since it shipped; the module path never did.
    imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> (Result<Vec<u8>, CodegenError>, Option<crate::wrga::WrgaPlan>) {
    let (result, wrga_plan, _cfie_plan) = compile_module_with_imports_best_effort_plans(
        ast,
        interner,
        type_map,
        module_prefix,
        imported_fns,
        imported_struct_layouts,
        imported_model_names,
        imported_model_method_bodies,
        dump_ir,
        options,
    );
    (result, wrga_plan)
}

/// Like [`compile_module_with_imports_best_effort_plan`] but also
/// surfaces the CFIE plan produced while compiling any serve block
/// (CFIE Tier-A wiring observability, mirroring the WRGA pattern).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn compile_module_with_imports_best_effort_plans(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    module_prefix: &str,
    imported_fns: &[(String, String, Signature)],
    imported_struct_layouts: HashMap<String, crate::context::StructLayout>,
    imported_model_names: HashSet<String>,
    // Model -> method -> FnDef for models defined in DEPENDENCY modules.
    // `collect_models` only ever sees THIS module's AST, so without these an
    // imported callee's body is invisible to the escape analysis and every
    // argument passed to it must stay conservative. `compile_entry` has had
    // this since it shipped; the module path never did.
    imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> (
    Result<Vec<u8>, CodegenError>,
    Option<crate::wrga::WrgaPlan>,
    Option<crate::cfie::CfiePlan>,
) {
    let mut compiler = match Compiler::new(&ast.arena, interner, type_map, options) {
        Ok(c) => c,
        Err(e) => return (Err(e), None, None),
    };
    if let Err(e) =
        install_per_compile_program_facts(&mut compiler, ast, interner)
    {
        return (Err(e), None, None);
    }
    compiler.dump_ir = dump_ir;
    compiler.module_prefix = module_prefix.to_string();
    for (name, layout) in imported_struct_layouts {
        compiler.types.struct_layouts.insert(name, layout);
    }
    for name in imported_model_names {
        compiler.models.imported_model_names.insert(name);
    }
    for (model, methods) in imported_model_method_bodies {
        if let Some(arc) = options
            .imported_model
            .functions
            .model_arenas
            .get(&model)
            .cloned()
            .or_else(|| {
                options
                    .imported_model
                    .functions
                    .model_modules
                    .get(&model)
                    .and_then(|m| options.imported_model.functions.module_arenas.get(m).cloned())
            })
        {
            compiler.models.model_arenas.entry(model.clone()).or_insert(arc);
        }
        compiler
            .models
            .model_method_bodies
            .entry(model)
            .or_default()
            .extend(methods);
    }

    // Dev Tools Phase 2, Task 4: run the kernel-profile pre-pass once at the
    // start of codegen so downstream kernel-launch sites can attach
    // compile-time predictions by `NodeId`.
    if options.dev_tools.profile_kernels {
        run_profile_pre_pass(&mut compiler, ast, interner, type_map, options);
    }

    // Run every pass up to (but not including) `finalize`, so we can observe
    // `bus.wrga_plan` even on an error path before consuming the compiler.
    let pre_finalize = (|| -> Result<(), CodegenError> {
        compiler.intern_string("")?;
        let stmts = ast.stmts();
        compiler.collect_strings(stmts)?;
        compiler.collect_enums(stmts)?;
        compiler.collect_module_consts(stmts)?;
        compiler.collect_structs(stmts)?;
        compiler.collect_models(stmts)?;
        compiler.declare_runtime_functions()?;
        compiler.declare_imported_functions(imported_fns)?;
        compiler.declare_user_functions_with_linkage(stmts, Linkage::Export)?;
        let vmap_results = compiler.apply_vmap_transforms(ast)?;
        compiler.register_batched_functions(&vmap_results);
        compiler.compile_datatype_defs(stmts)?;
        compiler.compile_kernels(stmts)?;
        #[cfg(feature = "experimental-wrga")]
        {
            crate::wrga_prescan::prescan_adapter_sites_from_decorators(&mut compiler)?;
            crate::wrga_prescan::rewrite_model_method_bodies_with_adapter_sites(&mut compiler);
        }
        compiler.compile_flash_attention_kernels(stmts)?;
        // Library modules only: a step copied into the program itself is
        // compiled as written.
        compiler.native_step = compiler.native_step_kernel(stmts);
        compiler.compile_user_functions(stmts)?;
        compiler.compile_batched_functions(&vmap_results)?;
        compiler.compile_pending_lambdas()?;
        // M62: Emit C-ABI wrapper bodies for @export functions before finalize.
        compiler.emit_export_wrappers()?;
        Ok(())
    })();
    let plan = compiler.bus.wrga_plan().cloned();
    let cfie_plan = compiler.bus.cfie_plan().cloned();
    // Dev Tools Phase 2, Task 6: write the profile manifest before finalize.
    if pre_finalize.is_ok() {
        write_manifest_if_needed(&mut compiler, options);
        if let Some(slot) = &options.imported_model.facts_out {
            let proved = compiler.ownership_facts(ast.stmts());
            slot.lock().unwrap_or_else(|e| e.into_inner()).merge(proved);
        }
    }
    let result = pre_finalize.and_then(|()| compiler.finalize());
    (result, plan, cfie_plan)
}

/// Compile the entry module with imported functions from other modules.
/// Own functions use Linkage::Export, imported functions use Linkage::Import.
/// imported_fns entries are (raw_name, mangled_name, signature).
#[allow(clippy::too_many_arguments)]
pub fn compile_entry(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    imported_fns: &[(String, String, Signature)],
    imported_struct_layouts: HashMap<String, crate::context::StructLayout>,
    imported_model_names: HashSet<String>,
    imported_enum_variants: HashMap<String, i64>,
    imported_enum_defs: HashMap<String, Vec<(String, i64)>>,
    imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    imported_model_field_types: HashMap<String, HashMap<String, String>>,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> Result<Vec<u8>, CodegenError> {
    compile_entry_returning_plan(
        ast,
        interner,
        type_map,
        imported_fns,
        imported_struct_layouts,
        imported_model_names,
        imported_enum_variants,
        imported_enum_defs,
        imported_model_method_bodies,
        imported_model_field_types,
        dump_ir,
        options,
    )
    .map(|(b, _)| b)
}

/// Same as [`compile_entry`] but also returns any `WrgaPlan` stashed on the
/// compiler during `@train` block lowering (Milestone B.1 Task 2).
#[allow(clippy::too_many_arguments)]
pub fn compile_entry_returning_plan(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    imported_fns: &[(String, String, Signature)],
    imported_struct_layouts: HashMap<String, crate::context::StructLayout>,
    imported_model_names: HashSet<String>,
    imported_enum_variants: HashMap<String, i64>,
    imported_enum_defs: HashMap<String, Vec<(String, i64)>>,
    imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    imported_model_field_types: HashMap<String, HashMap<String, String>>,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> Result<(Vec<u8>, Option<crate::wrga::WrgaPlan>), CodegenError> {
    compile_entry_impl(
        ast,
        interner,
        type_map,
        imported_fns,
        imported_struct_layouts,
        imported_model_names,
        imported_enum_variants,
        imported_enum_defs,
        imported_model_method_bodies,
        imported_model_field_types,
        dump_ir,
        options,
        None,
        false,
        None,
    )
}

/// Multi-file counterpart to [`compile_test`] for `@test` files with imports or train blocks.
#[allow(clippy::too_many_arguments)]
pub fn compile_test_with_imports(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    imported_fns: &[(String, String, Signature)],
    imported_struct_layouts: HashMap<String, crate::context::StructLayout>,
    imported_model_names: HashSet<String>,
    imported_enum_variants: HashMap<String, i64>,
    imported_enum_defs: HashMap<String, Vec<(String, i64)>>,
    imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    imported_model_field_types: HashMap<String, HashMap<String, String>>,
    dump_ir: bool,
    options: &crate::CompileOptions,
) -> Result<(Vec<u8>, Vec<String>), CodegenError> {
    let mut test_fns = Vec::new();
    let (bytes, _) = compile_entry_impl(
        ast,
        interner,
        type_map,
        imported_fns,
        imported_struct_layouts,
        imported_model_names,
        imported_enum_variants,
        imported_enum_defs,
        imported_model_method_bodies,
        imported_model_field_types,
        dump_ir,
        options,
        None,
        true,
        Some(&mut test_fns),
    )?;
    Ok((bytes, test_fns))
}

/// [`compile_entry_returning_plan`] with every function's final CLIF — what
/// `--dump-ir` prints — returned in-process, in definition order.
///
/// The dumps come back ALONGSIDE the compile result, like
/// [`compile_with_profile_captures`]: a compile that fails after some
/// functions were defined still yields those, which is what a test pinning
/// them wants to see. Nothing is printed.
#[allow(clippy::too_many_arguments)]
pub fn compile_entry_capturing_ir(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    imported_fns: &[(String, String, Signature)],
    imported_struct_layouts: HashMap<String, crate::context::StructLayout>,
    imported_model_names: HashSet<String>,
    imported_enum_variants: HashMap<String, i64>,
    imported_enum_defs: HashMap<String, Vec<(String, i64)>>,
    imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    imported_model_field_types: HashMap<String, HashMap<String, String>>,
    options: &crate::CompileOptions,
) -> (
    Vec<crate::ir_capture::IrDump>,
    Result<(Vec<u8>, Option<crate::wrga::WrgaPlan>), CodegenError>,
) {
    let slot: crate::ir_capture::IrCaptureSlot =
        std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let result = compile_entry_impl(
        ast,
        interner,
        type_map,
        imported_fns,
        imported_struct_layouts,
        imported_model_names,
        imported_enum_variants,
        imported_enum_defs,
        imported_model_method_bodies,
        imported_model_field_types,
        false,
        options,
        Some(slot.clone()),
        false,
        None,
    );
    let dumps = std::mem::take(&mut *slot.borrow_mut());
    (dumps, result)
}

#[allow(clippy::too_many_arguments)]
fn compile_entry_impl(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    imported_fns: &[(String, String, Signature)],
    imported_struct_layouts: HashMap<String, crate::context::StructLayout>,
    imported_model_names: HashSet<String>,
    imported_enum_variants: HashMap<String, i64>,
    imported_enum_defs: HashMap<String, Vec<(String, i64)>>,
    imported_model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    imported_model_field_types: HashMap<String, HashMap<String, String>>,
    dump_ir: bool,
    options: &crate::CompileOptions,
    ir_capture: Option<crate::ir_capture::IrCaptureSlot>,
    test_mode: bool,
    test_fns_out: Option<&mut Vec<String>>,
) -> Result<(Vec<u8>, Option<crate::wrga::WrgaPlan>), CodegenError> {
    let mut compiler = Compiler::new(&ast.arena, interner, type_map, options)?;
    install_per_compile_program_facts(&mut compiler, ast, interner)?;
    compiler.dump_ir = dump_ir;
    compiler.ir_capture = ir_capture;

    // Milestone A: log the entry module's decorators for post-compile
    // reconciliation — entry module only; imported modules' decorators are
    // the library author's requests (see activation.rs).
    crate::activation::note_entry_module_decorators(ast, interner);

    // Milestone A (deferral-must-refuse): the whole-program memory plan —
    // and with it `check_vram_budget` — runs only on the single-file path
    // (`compile_returning_plan_impl`). A multi-file `--vram-budget` was
    // accepted and silently unenforced: a budget the user relied on as a
    // guard-rail did nothing on exactly the builds real models use. Refuse
    // until the planner integration reaches this path; lifting this is the
    // integration's one-line job.
    if let Some(budget) = options.memory.vram_budget {
        return Err(CodegenError::new(format!(
            "--vram-budget ({budget} bytes) is enforced only on single-file \
             builds today — the whole-program memory planner does not run on \
             the multi-file path, so the budget would be silently ignored. \
             Remove the flag for this build",
        )));
    }

    // M52 / CPDT Phase 1: load weights if --weights was provided.  Load-bearing
    // for the multi-file build path: without this call, `compile_main` sees
    // `compiler.features.weight_map == None` and CPDT Phase 1 silently
    // degrades to the no-weights tier-assignment path for every user program
    // that has `from X import Y` or a `train(...)` block.  Equivalent single-
    // file path runs through `compile_returning_plan` which calls the same
    // helper.
    load_and_register_weights_if_needed(&mut compiler, options)?;

    // Register imported structs/enums so the entry module can reference them
    for (name, layout) in imported_struct_layouts {
        compiler.types.struct_layouts.insert(name, layout);
    }
    // Mark imported model names so we don't generate struct ctors for them
    for name in imported_model_names {
        compiler.models.imported_model_names.insert(name);
    }
    for (name, tag) in imported_enum_variants {
        compiler.types.enum_variants.insert(name, tag);
    }
    for (name, variants) in imported_enum_defs {
        compiler.types.enum_defs.insert(name, variants);
    }

    // Dev Tools Phase 2, Task 4/6: run the kernel-profile pre-pass before any
    // body codegen.
    if options.dev_tools.profile_kernels {
        run_profile_pre_pass(&mut compiler, ast, interner, type_map, options);
    }

    compiler.intern_string("")?;
    let stmts = ast.stmts();
    compiler.collect_strings(stmts)?;
    compiler.collect_enums(stmts)?;
    compiler.collect_module_consts(stmts)?;
    compiler.collect_structs(stmts)?;
    compiler.collect_models(stmts)?;

    // Merge imported model method bodies and field types from dependency modules.
    // This enables source AD to inline method calls on imported model types
    // (e.g., RMSNorm.forward, GroupedQueryAttention.forward from stdlib).
    // Local models (from collect_models above) take precedence over imports.
    for (model_name, methods) in imported_model_method_bodies {
        if !compiler.models.model_method_bodies.contains_key(&model_name)
            && let Some(arc) = options
                .imported_model
                .functions
                .model_arenas
                .get(&model_name)
                .cloned()
                .or_else(|| {
                    options
                        .imported_model
                        .functions
                        .model_modules
                        .get(&model_name)
                        .and_then(|m| options.imported_model.functions.module_arenas.get(m).cloned())
                })
        {
            compiler.models.model_arenas.insert(model_name.clone(), arc);
        }
        compiler
            .models
            .model_method_bodies
            .entry(model_name)
            .or_insert(methods);
    }
    for (model_name, fields) in imported_model_field_types {
        compiler
            .models
            .model_field_types
            .entry(model_name)
            .or_insert(fields);
    }
    // Item 4: same merge, same precedence (a locally-defined model wins), for
    // the two shape maps the multi-file path never propagated. Without this
    // every imported model — which is every real model, since they all live in
    // their own `model.nsl` — has no derivable weight dims, so the fused LM
    // head can never be inferred and the CFTP v10 rank guard silently defaults
    // to "fire".
    // FIELD-level merge with local-wins, not whole-model `or_insert`: the
    // ctor-fold channel adds fields (block weights) to model entries the
    // local literal collection already created (with only the literal
    // fields), and a whole-model insert would drop every one of them.
    for (model_name, fields) in options.imported_model.field_dims.clone() {
        let entry = compiler
            .models
            .model_field_dims
            .entry(model_name)
            .or_default();
        for (field, dims) in fields {
            entry.entry(field).or_insert(dims);
        }
    }
    for (model_name, fields) in options.imported_model.field_ranks.clone() {
        compiler
            .models
            .model_field_ranks
            .entry(model_name)
            .or_insert(fields);
    }
    // The veto set travels WITH the dims, or the uniqueness rule lies: an
    // imported field whose dims were underivable must still block a
    // derivable same-named twin from winning `unique_field_dims`. A set
    // union (no precedence) is correct — a veto from anywhere is a veto.
    compiler
        .models
        .tensor_fields_without_dims
        .extend(options.imported_model.tensor_fields_without_dims.iter().cloned());
    for (model_name, fields) in options.imported_model.field_values.clone() {
        let entry = compiler
            .models
            .model_field_scalar_values
            .entry(model_name)
            .or_default();
        for (field, value) in fields {
            entry.entry(field).or_insert(value);
        }
    }
    // Milestone A (@cpdt fix): the single-file path has applied the `@cpdt`
    // train-block decorator since §6.1 shipped, but THIS path — the one every
    // program with an import takes, i.e. every real program — never did. The
    // decorator validated cleanly and then configured nothing: `nsl build`
    // and `nsl run` of `@cpdt(mode = off)` produced byte-identical binaries
    // to the no-decorator control (PR #502 measured it; the activation
    // reconciler now errors on it). Mirror the impl-path sequence exactly:
    // decorator first (source config is authoritative), then the two
    // CPDT MoE passes that read `compiler.cpdt_mode` — also absent here,
    // which made `--cpdt` + `@moe` silently prune-free on multi-file builds.
    #[cfg(feature = "experimental-cpdt")]
    {
        let cpdt_decor_outcome = crate::cpdt_decorator::apply_cpdt_decorator_from_ast(
            ast, interner, &mut compiler,
        );
        crate::cpdt_decorator::report_outcome(&cpdt_decor_outcome);
        let moe_pruned = crate::cpdt_expert_prune::run_moe_prune_pass(&mut compiler);
        let moe_raised = crate::cpdt_moe_capacity::run_moe_capacity_pass(&mut compiler);
        crate::cpdt_moe_capacity::record_moe_disposition(&compiler, moe_pruned + moe_raised);
    }
    compiler.declare_runtime_functions()?;
    compiler.declare_imported_functions(imported_fns)?;
    // Local: nothing imports the entry module, and an exported `write` or
    // `malloc` of the program's own would replace the C library's.
    compiler.declare_user_functions(stmts)?;
    // M39b: Apply vmap AST transforms and register batched function variants
    let vmap_results = compiler.apply_vmap_transforms(ast)?;
    compiler.register_batched_functions(&vmap_results);
    compiler.compile_datatype_defs(stmts)?;
    compiler.compile_kernels(stmts)?;
    #[cfg(feature = "experimental-wrga")]
    {
        crate::wrga_prescan::prescan_adapter_sites_from_decorators(&mut compiler)?;
        crate::wrga_prescan::rewrite_model_method_bodies_with_adapter_sites(&mut compiler);
    }
    compiler.compile_flash_attention_kernels(stmts)?;
    compiler.compile_user_functions(stmts)?;
    // M39c: Compile batched function bodies
    compiler.compile_batched_functions(&vmap_results)?;
    if test_mode {
        let test_fns = compiler.registry.test_fns.clone();
        if test_fns.is_empty() {
            return Err(CodegenError::new("no @test functions found".to_string()));
        }
        if let Some(out) = test_fns_out {
            *out = test_fns;
        }
        compiler.compile_test_main()?;
    } else {
        compiler.compile_main(stmts)?;
    }
    compiler.compile_pending_lambdas()?;
    // M31: Print fusion report if enabled
    if compiler.fusion.report_enabled {
        crate::fusion_report::print_fusion_report(
            &compiler.fusion.events,
            &compiler.fusion.barriers,
        );
    }
    // M52: embed weight hash if weights were loaded (parity with single-file
    // `compile_returning_plan`).  Called before the `bus.wrga_plan` clone so
    // that if a future change makes `embed_weight_hash` stash anything into
    // the plan, the returned plan reflects it — matches the single-file path.
    compiler.embed_weight_hash()?;
    let plan = compiler.bus.wrga_plan().cloned();
    // M62: Emit C-ABI wrapper bodies for @export functions before finalize.
    compiler.emit_export_wrappers()?;
    // Dev Tools Phase 2, Task 6: write the profile manifest before finalize.
    write_manifest_if_needed(&mut compiler, options);
    let bytes = compiler.finalize()?;
    Ok((bytes, plan))
}
