//! Per-definition selective object compilation for Step 1C incremental builds.
//!
//! Splits single-file programs into:
//! - One small Cranelift `.o` per eligible top-level `FnDef` via
//!   [`compile_def_fn_object`] (exporting that single function, importing all
//!   peer definitions, structs, and models).
//! - A companion harness `.o` via [`compile_harness_object`] containing
//!   structs, models, datatype defs, non-split definitions, and `main` (or the
//!   `@test` dispatch harness), while importing the split `FnDef`s.
//!
//! Because `harness.o` depends only on the signatures (and not the bodies) of
//! split `FnDef`s, a 1-line body edit to one helper function recompiles ONLY
//! that function's `.o` and re-links with cached `.o` files for every other
//! definition and the harness.

use std::collections::HashSet;

use cranelift_module::Linkage;
use sha2::{Digest, Sha256};

use nsl_ast::stmt::StmtKind;
use nsl_lexer::Interner;
use nsl_semantic::checker::TypeMap;

use crate::compiler::entry_points::{
    install_per_compile_program_facts, load_and_register_weights_if_needed,
    plan_program_memory_slab,
};
use crate::compiler::Compiler;
use crate::error::CodegenError;
use crate::CompileOptions;

/// Mode for the companion harness object produced by [`compile_harness_object`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarnessMode {
    Build,
    Test,
}

/// Deterministic SHA-256 fingerprint of all compiler/target/option inputs that
/// affect codegen output for incremental `.nsl-cache/v1/` keys.
pub fn options_fingerprint(options: &CompileOptions, mode: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"nsl-codegen-v2");
    h.update(env!("CARGO_PKG_VERSION").as_bytes());
    h.update([0]);
    h.update(std::env::consts::ARCH.as_bytes());
    h.update([0]);
    h.update(std::env::consts::OS.as_bytes());
    h.update([0]);
    h.update(mode.as_bytes());
    h.update([0]);

    // Active build features
    let features: &[(&str, bool)] = &[
        ("cuda", cfg!(feature = "cuda")),
        ("experimental-wggo", cfg!(feature = "experimental-wggo")),
        ("experimental-wrga", cfg!(feature = "experimental-wrga")),
        ("experimental-cep", cfg!(feature = "experimental-cep")),
        ("experimental-cfie", cfg!(feature = "experimental-cfie")),
        ("experimental-csha", cfg!(feature = "experimental-csha")),
        ("experimental-cpdt", cfg!(feature = "experimental-cpdt")),
        ("experimental-cpkd", cfg!(feature = "experimental-cpkd")),
        ("experimental-fase", cfg!(feature = "experimental-fase")),
    ];
    for (name, enabled) in features {
        h.update(name.as_bytes());
        h.update([u8::from(*enabled)]);
    }

    h.update(options.exec_fingerprint().as_bytes());
    h.update([0]);
    h.update(options.target.as_bytes());
    h.update([0]);
    h.update(options.target_gpu.as_bytes());
    h.update([0]);
    h.update(options.dtype.as_bytes());
    h.update([0]);
    h.update((options.world_size as u64).to_le_bytes());
    h.update([
        u8::from(options.source_ad),
        u8::from(options.linear_types_enabled),
        u8::from(options.export.shared_lib),
        u8::from(options.fusion.wgrad_accum),
        u8::from(options.weights.file.is_some()),
        u8::from(options.weights.bind.is_some()),
        u8::from(options.diagnostics.debug_training),
        u8::from(options.diagnostics.grad_integrity),
    ]);
    h.update(options.memory.vram_budget.unwrap_or(0).to_le_bytes());

    h.finalize().into()
}

fn has_decorator(
    arena: &nsl_ast::AstArena,
    decos: nsl_ast::DecoratorSlice,
    interner: &Interner,
    target: &str,
) -> bool {
    arena.decorators(decos).iter().any(|d| {
        let syms = arena.symbols(d.name);
        syms.len() == 1 && interner.resolve(syms[0].0) == Some(target)
    })
}

/// Return the top-level `FnDef` names that are eligible to be compiled into
/// independent per-definition `.o` files.
///
/// Falls back to returning an empty list (single whole-module object) when
/// special whole-program modes are active (`--shared-lib`, `--profile-kernels`,
/// `--fusion-report`, `--fuse-wgrad-accum`, `--weights`, `DatatypeDef`, `@export`,
/// `@vmap`), keeping those specialized pipelines 100% unchanged.
pub fn eligible_def_fn_names(
    ast: &nsl_ast::Module,
    interner: &Interner,
    options: &CompileOptions,
) -> Vec<String> {
    if options.export.shared_lib
        || options.dev_tools.profile_kernels
        || options.fusion.report
        || options.fusion.wgrad_accum
        || options.weights.file.is_some()
        || options.weights.bind.is_some()
    {
        return Vec::new();
    }

    let mut names = Vec::new();
    for &stmt in ast.stmts() {
        match *ast.arena.stmt_kind(stmt) {
            StmtKind::DatatypeDef(_) => return Vec::new(),
            StmtKind::FnDef(ref fd) => {
                if let Some(name) = interner.resolve(fd.name.0)
                    && name != "main"
                {
                    names.push(name.to_string());
                }
            }
            StmtKind::Decorated { decorators, stmt } => {
                if let StmtKind::FnDef(ref fd) = *ast.arena.stmt_kind(stmt) {
                    if has_decorator(&ast.arena, decorators, interner, "export")
                        || has_decorator(&ast.arena, decorators, interner, "vmap")
                    {
                        return Vec::new();
                    }
                    if let Some(name) = interner.resolve(fd.name.0)
                        && name != "main"
                    {
                        names.push(name.to_string());
                    }
                } else if let StmtKind::ModelDef(ref md) = *ast.arena.stmt_kind(stmt) {
                    let _ = md;
                    if has_decorator(&ast.arena, decorators, interner, "export") {
                        return Vec::new();
                    }
                }
            }
            _ => {}
        }
    }
    names
}

/// Compile a single eligible top-level `FnDef` (`fn_name`) into an object file.
///
/// `fn_name` is emitted with `Linkage::Export`; all peer `FnDef`s, struct
/// constructors, model constructors, and model methods are declared with
/// `Linkage::Import` so the linker resolves cross-definition calls cleanly.
pub fn compile_def_fn_object(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    fn_name: &str,
    options: &CompileOptions,
) -> Result<Vec<u8>, CodegenError> {
    let mut compiler = Compiler::new(&ast.arena, interner, type_map, options)?;
    compiler.module_prefix = "__nsl_entry".to_string();
    install_per_compile_program_facts(&mut compiler, ast, interner)?;
    crate::activation::note_entry_module_decorators(ast, interner);

    compiler.intern_string("")?;
    let stmts = ast.stmts();
    compiler.collect_strings(stmts)?;
    compiler.collect_enums(stmts)?;
    compiler.collect_module_consts(stmts)?;
    compiler.collect_structs(stmts)?;
    compiler.collect_models(stmts)?;
    compiler.declare_runtime_functions()?;

    let mut export_only = HashSet::new();
    export_only.insert(fn_name.to_string());
    compiler.declare_user_functions_selective(
        stmts,
        Linkage::Import,
        Some(&export_only),
        None,
    )?;

    compiler.compile_kernels(stmts)?;
    #[cfg(feature = "experimental-wrga")]
    {
        crate::wrga_prescan::prescan_adapter_sites_from_decorators(&mut compiler)?;
        crate::wrga_prescan::rewrite_model_method_bodies_with_adapter_sites(&mut compiler);
    }
    compiler.compile_flash_attention_kernels(stmts)?;
    compiler.compile_user_functions_selective(stmts, None, Some(fn_name), false)?;
    compiler.compile_pending_lambdas()?;
    compiler.finalize()
}

/// Compile the companion harness object for a split single-file build/test.
///
/// Functions in `exported_elsewhere` are declared with `Linkage::Import` and
/// their bodies are skipped; structs, models, non-split functions (including
/// `main`), and the entry point (`main` or `--run` test dispatch) are exported.
///
/// In `HarnessMode::Test`, returns `(object_bytes, test_fn_names)`.
pub fn compile_harness_object(
    ast: &nsl_ast::Module,
    interner: &Interner,
    type_map: &TypeMap,
    exported_elsewhere: &HashSet<String>,
    mode: HarnessMode,
    dump_ir: bool,
    options: &CompileOptions,
) -> Result<(Vec<u8>, Vec<String>), CodegenError> {
    let mut compiler = Compiler::new(&ast.arena, interner, type_map, options)?;
    compiler.module_prefix = "__nsl_entry".to_string();
    install_per_compile_program_facts(&mut compiler, ast, interner)?;
    crate::activation::note_entry_module_decorators(ast, interner);
    load_and_register_weights_if_needed(&mut compiler, options)?;
    compiler.dump_ir = dump_ir;

    compiler.intern_string("")?;
    let stmts = ast.stmts();
    compiler.collect_strings(stmts)?;
    compiler.collect_enums(stmts)?;
    compiler.collect_module_consts(stmts)?;
    compiler.collect_structs(stmts)?;
    compiler.collect_models(stmts)?;

    #[cfg(feature = "experimental-cpdt")]
    if mode == HarnessMode::Build {
        let cpdt_decor_outcome =
            crate::cpdt_decorator::apply_cpdt_decorator_from_ast(ast, interner, &mut compiler);
        crate::cpdt_decorator::report_outcome(&cpdt_decor_outcome);
        let moe_pruned = crate::cpdt_expert_prune::run_moe_prune_pass(&mut compiler);
        let moe_raised = crate::cpdt_moe_capacity::run_moe_capacity_pass(&mut compiler);
        crate::cpdt_moe_capacity::record_moe_disposition(&compiler, moe_pruned + moe_raised);
    }

    compiler.declare_runtime_functions()?;
    compiler.declare_user_functions_selective(
        stmts,
        Linkage::Export,
        None,
        Some(exported_elsewhere),
    )?;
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
    compiler.compile_user_functions_selective(
        stmts,
        Some(exported_elsewhere),
        None,
        true,
    )?;
    compiler.compile_batched_functions(&vmap_results)?;

    match mode {
        HarnessMode::Build => {
            plan_program_memory_slab(&mut compiler, ast, stmts, type_map, interner, options)?;
            compiler.compile_main(stmts)?;
            compiler.compile_pending_lambdas()?;
            compiler.embed_weight_hash()?;
            let bytes = compiler.finalize()?;
            Ok((bytes, Vec::new()))
        }
        HarnessMode::Test => {
            compiler.compile_pending_lambdas()?;
            let test_fns = compiler.registry.test_fns.clone();
            if test_fns.is_empty() {
                return Err(CodegenError::new("no @test functions found".to_string()));
            }
            compiler.compile_test_main()?;
            compiler.emit_export_wrappers()?;
            let bytes = compiler.finalize()?;
            Ok((bytes, test_fns))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_errors::FileId;

    fn parse_and_check(src: &str) -> (nsl_ast::Module, Interner, TypeMap) {
        let mut interner = Interner::new();
        let (tokens, lex_diags) = nsl_lexer::tokenize(src, FileId(0), &mut interner);
        assert!(lex_diags.is_empty(), "lex errors: {lex_diags:?}");
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        assert!(parsed.diagnostics.is_empty(), "parse errors: {:?}", parsed.diagnostics);
        let analysis = nsl_semantic::analyze(&parsed.module, &mut interner);
        assert!(
            analysis
                .diagnostics
                .iter()
                .all(|d| d.level != nsl_errors::Level::Error),
            "semantic errors: {:?}",
            analysis.diagnostics
        );
        (parsed.module, interner, analysis.type_map)
    }

    #[test]
    fn options_fingerprint_tracks_semantic_flags() {
        let a = CompileOptions::default();
        let mut b = CompileOptions::default();
        assert_eq!(options_fingerprint(&a, "build"), options_fingerprint(&b, "build"));
        assert_ne!(options_fingerprint(&a, "build"), options_fingerprint(&a, "test"));
        b.source_ad = !a.source_ad;
        assert_ne!(options_fingerprint(&a, "build"), options_fingerprint(&b, "build"));
    }

    #[test]
    fn split_def_objects_compile_and_link_for_test_and_build() {
        let src = r#"
fn helper_a(x: int) -> int:
    return x + 10

fn helper_b(x: int) -> int:
    return x * 2

fn caller(x: int) -> int:
    return helper_a(x) + helper_b(x)

@test
fn test_one():
    let v = caller(5)
    if v != 25:
        exit(1)

@test
fn test_two():
    let v = helper_b(7)
    if v != 14:
        exit(1)
"#;
        let opts = CompileOptions::default();
        let (ast, interner, type_map) = parse_and_check(src);
        let eligible = eligible_def_fn_names(&ast, &interner, &opts);
        assert_eq!(
            eligible,
            vec![
                "helper_a".to_string(),
                "helper_b".to_string(),
                "caller".to_string(),
                "test_one".to_string(),
                "test_two".to_string(),
            ]
        );
        let split_set: HashSet<String> = eligible.iter().cloned().collect();

        let dir = tempfile::tempdir().unwrap();
        let mut objs = Vec::new();
        for name in &eligible {
            let bytes = compile_def_fn_object(&ast, &interner, &type_map, name, &opts).unwrap();
            let p = dir.path().join(format!("{name}.o"));
            std::fs::write(&p, bytes).unwrap();
            objs.push(p);
        }
        let (harness_bytes, test_fns) = compile_harness_object(
            &ast,
            &interner,
            &type_map,
            &split_set,
            HarnessMode::Test,
            false,
            &opts,
        )
        .unwrap();
        assert_eq!(test_fns, vec!["test_one".to_string(), "test_two".to_string()]);
        let harness_path = dir.path().join("harness.o");
        std::fs::write(&harness_path, harness_bytes).unwrap();
        objs.push(harness_path);

        let exe_path = dir.path().join("test_bin");
        // Verify linking succeeds if runtime archive is available; skip execution if
        // running under `nsl-codegen` without `nsl-runtime` built yet.
        if let Err(e) = crate::linker::link_multi(&objs, &exe_path) {
            let msg = e.to_string();
            assert!(
                msg.contains("nsl_runtime") || msg.contains("runtime library"),
                "unexpected link_multi error: {msg}"
            );
        } else {
            let out = std::process::Command::new(&exe_path)
                .args(["--run", "test_one"])
                .output()
                .unwrap();
            assert!(out.status.success(), "test_one failed: {out:?}");

            // Now edit ONLY helper_a body and recompile ONLY helper_a.o, reusing
            // every other cached .o including harness.o!
            let src2 = src.replace("return x + 10", "return x + 11");
            let (ast2, interner2, type_map2) = parse_and_check(&src2);
            let new_bytes =
                compile_def_fn_object(&ast2, &interner2, &type_map2, "helper_a", &opts).unwrap();
            std::fs::write(dir.path().join("helper_a.o"), new_bytes).unwrap();
            let exe2 = dir.path().join("test_bin2");
            crate::linker::link_multi(&objs, &exe2).unwrap();
            let out2 = std::process::Command::new(&exe2)
                .args(["--run", "test_one"])
                .output()
                .unwrap();
            assert!(
                !out2.status.success(),
                "edited helper_a should fail 25 check and prove new body linked"
            );
            let out_b = std::process::Command::new(&exe2)
                .args(["--run", "test_two"])
                .output()
                .unwrap();
            assert!(out_b.status.success(), "unaffected test_two should still pass");
        }
    }
}
