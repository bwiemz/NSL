//! Minimal stdlib loader for test helpers.
//!
//! Intentionally narrower than nsl-cli's `load_all_modules` — file I/O stays
//! OUT of nsl-runtime; the CLI loader is unchanged.  This helper exists so
//! `debug_compile_and_return_plan` can take a raw NSL source string and still
//! resolve stdlib optimizer signatures required by `train` blocks.
//!
//! Scope (B.2 Task 1): for each `optimizer: <name>(...)` section found in
//! the entry's train block(s), locate the matching `stdlib/nsl/optim/<name>.nsl`,
//! parse its `FnDef`s, and produce `(raw_name, mangled_name, Signature)`
//! triples suitable for feeding to
//! `compile_module_with_imports_best_effort_plan` as `imported_fns`.
//!
//! Limitations (accepted):
//! - No transitive stdlib import resolution.  Only directly-needed optimizer
//!   modules are loaded.
//! - No analysis of stdlib modules; signatures are derived straight from the
//!   AST via `Compiler::build_fn_signature`.  That's sufficient for codegen's
//!   fallback lookup of `sgd_step`/`adam_step`/... in
//!   `stmt.rs::compile_optimizer_call`.

use std::path::PathBuf;

use cranelift_codegen::ir::Signature;
use nsl_ast::block::TrainSection;
use nsl_ast::decl::FnDef;
use nsl_ast::expr::ExprKind;
use nsl_ast::stmt::StmtKind;
use nsl_ast::Module;

use crate::CodegenError;

/// Return all valid stdlib root directories, ordered by priority.
///
/// Mirrors `nsl-cli::resolver::stdlib_roots` but kept local to avoid a
/// nsl-cli -> nsl-codegen reverse dependency.
fn stdlib_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(env_path) = std::env::var("NSL_STDLIB_PATH") {
        let p = PathBuf::from(&env_path);
        if p.is_dir() {
            roots.push(p);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let stdlib = cwd.join("stdlib");
        if stdlib.is_dir() && !roots.iter().any(|r| r == &stdlib) {
            roots.push(stdlib);
        }
    }
    roots
}

/// Locate a stdlib file by dotted module path (e.g. `"nsl.optim.sgd"`).
fn locate_stdlib_file(dotted: &str) -> Option<PathBuf> {
    let rel: PathBuf = dotted.split('.').collect::<PathBuf>().with_extension("nsl");
    for root in stdlib_roots() {
        let candidate = root.join(&rel);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Scan the entry module for train-block optimizer names and return the
/// stdlib modules they need.  Walks top-level statements *and* function
/// bodies so that `train` blocks nested inside `fn main()` are found.
fn discover_optimizer_modules(entry: &Module, interner: &nsl_lexer::Interner) -> Vec<String> {
    let mut modules = Vec::new();
    let arena = &entry.arena;
    fn walk(
        arena: &nsl_ast::AstArena,
        stmts: &[nsl_ast::StmtId],
        interner: &nsl_lexer::Interner,
        modules: &mut Vec<String>,
    ) {
        fn push_optim_expr(
            arena: &nsl_ast::AstArena,
            expr: nsl_ast::ExprId,
            interner: &nsl_lexer::Interner,
            modules: &mut Vec<String>,
        ) {
            let callee_sym = match *arena.expr_kind(expr) {
                ExprKind::Call { callee, .. } => match *arena.expr_kind(callee) {
                    ExprKind::Ident(sym) => Some(sym),
                    _ => None,
                },
                ExprKind::Ident(sym) => Some(sym),
                _ => None,
            };
            if let Some(sym) = callee_sym {
                let name = interner.resolve(sym.0).unwrap_or("").to_lowercase();
                let module = match name.as_str() {
                    "sgd" => Some("nsl.optim.sgd"),
                    "adam" => Some("nsl.optim.adam"),
                    "adamw" => Some("nsl.optim.adamw"),
                    "lion" => Some("nsl.optim.lion"),
                    "muon" => Some("nsl.optim.muon"),
                    "soap" => Some("nsl.optim.soap"),
                    _ => None,
                };
                if let Some(m) = module
                    && !modules.iter().any(|x: &String| x == m)
                {
                    modules.push(m.to_string());
                }
            }
        }

        fn walk_config(
            arena: &nsl_ast::AstArena,
            config: nsl_ast::ArgSlice,
            interner: &nsl_lexer::Interner,
            modules: &mut Vec<String>,
        ) {
            for arg in arena.args(config) {
                let Some(name_sym) = arg.name else { continue };
                match interner.resolve(name_sym.0) {
                    Some("optimizer") => push_optim_expr(arena, arg.value, interner, modules),
                    Some("scheduler") => {
                        let m = "nsl.optim.schedulers".to_string();
                        if !modules.iter().any(|x| x == &m) {
                            modules.push(m);
                        }
                    }
                    _ => {}
                }
            }
        }

        fn walk_sections(
            arena: &nsl_ast::AstArena,
            sections: nsl_ast::TrainSectionSlice,
            interner: &nsl_lexer::Interner,
            modules: &mut Vec<String>,
        ) {
            for section in arena.train_sections(sections) {
                match *section {
                    TrainSection::Optimizer(expr) => {
                        push_optim_expr(arena, expr, interner, modules);
                    }
                    TrainSection::Scheduler(_) => {
                        let m = "nsl.optim.schedulers".to_string();
                        if !modules.iter().any(|x| x == &m) {
                            modules.push(m);
                        }
                    }
                    _ => {}
                }
            }
        }

        for &stmt in stmts {
            // Unwrap decorator wrappers (@fused_lm_ce train / @fused_kl_ce
            // distill) so decorated blocks still get their optimizer modules.
            let mut inner = stmt;
            while let StmtKind::Decorated { stmt: wrapped, .. } = *arena.stmt_kind(inner) {
                inner = wrapped;
            }
            match *arena.stmt_kind(inner) {
                StmtKind::TrainBlock(ref train) => {
                    walk_config(arena, train.config, interner, modules);
                    walk_sections(arena, train.sections, interner, modules);
                }
                // CPKD: distill blocks share the optimizer/scheduler section
                // shapes, so they need the same stdlib optimizer modules.
                StmtKind::DistillBlock(ref distill) => {
                    walk_config(arena, distill.config, interner, modules);
                    walk_sections(arena, distill.sections, interner, modules);
                }
                StmtKind::FnDef(ref fn_def) => {
                    walk(arena, arena.stmts(fn_def.body.stmts), interner, modules);
                }
                _ => {}
            }
        }
    }
    walk(arena, entry.stmts(), interner, &mut modules);
    modules
}

/// Compile a mangled symbol prefix from a dotted stdlib path using CLI's
/// convention: `stripped-rel-path-with-os-sep-replaced-by-underscore`.
/// `nsl.optim.sgd` -> `nsl_optim_sgd`.
fn module_prefix_for(dotted: &str) -> String {
    dotted.replace('.', "_")
}

/// Parse a stdlib file and return its `Module` and top-level `FnDef`s.
fn load_stdlib_module_fns(path: &PathBuf, interner: &mut nsl_lexer::Interner) -> Option<(Module, Vec<FnDef>)> {
    let source = std::fs::read_to_string(path).ok()?;
    let (tokens, _lex_diags) = nsl_lexer::tokenize(&source, nsl_errors::FileId(0), interner);
    let parse_result = nsl_parser::parse(&tokens, interner);
    let module = parse_result.module;
    let fn_defs: Vec<FnDef> = module
        .stmts()
        .iter()
        .filter_map(|&stmt| match module.arena.stmt_kind(stmt) {
            StmtKind::FnDef(fn_def) => Some(fn_def.clone()),
            _ => None,
        })
        .collect();
    if fn_defs.is_empty() { None } else { Some((module, fn_defs)) }
}

/// Build `imported_fns` triples for all stdlib optimizer modules needed by
/// `entry`.  Each triple is `(raw_name, mangled_name, Signature)`.
pub fn build_imported_fns_for_entry(
    entry: &Module,
    interner: &mut nsl_lexer::Interner,
    type_map: &nsl_semantic::checker::TypeMap,
    options: &crate::CompileOptions,
) -> Result<Vec<(String, String, Signature)>, CodegenError> {
    let modules = discover_optimizer_modules(entry, interner);
    if modules.is_empty() {
        return Ok(Vec::new());
    }

    // Phase 1: parse stdlib sources into AST fragments.  All mutation of
    // `interner` happens here, before we borrow it immutably for codegen.
    let mut module_fn_defs: Vec<(String, Module, Vec<FnDef>)> = Vec::new();
    for module in &modules {
        let Some(path) = locate_stdlib_file(module) else {
            // Silently skip unresolved stdlib modules — codegen will emit its
            // usual "undefined function" error if the symbol is really needed.
            continue;
        };
        if let Some((parsed_mod, fn_defs)) = load_stdlib_module_fns(&path, interner) {
            module_fn_defs.push((module.clone(), parsed_mod, fn_defs));
        }
    }

    // Phase 2: build signatures via a throwaway Compiler per stdlib module.
    let mut imported_fns = Vec::new();
    for (module, parsed_mod, fn_defs) in &module_fn_defs {
        let sig_compiler = crate::compiler::Compiler::new(&parsed_mod.arena, interner, type_map, options)?;
        let prefix = module_prefix_for(module);
        for fn_def in fn_defs {
            let raw = sig_compiler.resolve_sym(fn_def.name).to_string();
            let mangled = format!("{prefix}__{raw}");
            let sig = sig_compiler.build_fn_signature(fn_def);
            imported_fns.push((raw, mangled, sig));
        }
    }
    Ok(imported_fns)
}
