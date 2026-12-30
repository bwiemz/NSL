use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use nsl_ast::decl::{Decorator, FnDef, FromImportStmt, ImportItems, ImportStmt};
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::visitor::{walk_stmt, Visitor};
use nsl_ast::{Module, Symbol};
use nsl_errors::{Diagnostic, Level, SourceMap};
use nsl_lexer::Interner;
use nsl_semantic::checker::TypeMap;
use nsl_semantic::scope::{ScopeId, ScopeMap};
use nsl_semantic::types::Type;

use nsl_ast::expr::ExprKind;

use crate::resolver;
use crate::specialize::{Imports, Specializer};

/// Data for a single parsed and analyzed module.
// Reserved for the tooling that reads a loaded module (LSP, debugger).
// The loader fills them in because that is when the information exists.
#[allow(dead_code)]
pub struct ModuleData {
    pub path: PathBuf,
    pub ast: Module,
    pub type_map: TypeMap,
    pub scopes: ScopeMap,
    /// Exported top-level symbols: name → Type
    pub exports: HashMap<Symbol, Type>,
    /// Declared parameter names of this module's functions, model
    /// constructors and methods, for checking named arguments in the
    /// modules that import them.
    pub param_names: nsl_semantic::ParamNames,
    /// Struct layouts extracted from codegen (populated during codegen phase)
    pub struct_names: Vec<String>,
    /// Enum variant → tag mapping
    pub enum_variants: HashMap<String, i64>,
    /// Enum name → [(variant_name, tag)]
    pub enum_defs: HashMap<String, Vec<(String, i64)>>,
    /// Paths this module imports from
    pub dependencies: Vec<PathBuf>,
    /// Other modules declaring models that functions of this one were copied
    /// for (see `specialize`), whose symbols its object file refers to.
    pub model_modules: Vec<PathBuf>,
    /// Module prefix for name mangling (empty for entry module)
    pub module_prefix: String,
    /// WRGA decorator configs captured by nsl-semantic (Milestone B.1).
    pub wrga_configs: Vec<nsl_semantic::wrga::WrgaConfig>,
    /// `@freeze` decorator configs captured by nsl-semantic.
    pub freeze_configs: Vec<nsl_semantic::wrga::FreezeConfig>,
    /// `@adapter` decorator configs captured by nsl-semantic.
    pub adapter_configs: Vec<nsl_semantic::wrga::AdapterConfig>,
    /// CFTP §4.4 G3 `@fused_lm_ce` decorator configs captured by
    /// nsl-semantic (Sprint 2 — collection only; lowering-site
    /// substitution deferred to Sprint 2.5).
    pub fused_ce_configs: Vec<nsl_semantic::cftp::FusedCeConfig>,
    pub fused_kl_ce_configs: Vec<nsl_semantic::cpkd::FusedKlCeConfig>,
    /// CFTP §4.3 G2 Strategy 3 (Item 4): `@pca` decorator configs
    /// captured by nsl-semantic. Routed into the compiler so the CSHA
    /// training-PTX synthesis site can flip
    /// `PerDocAdmitConfig::enable_per_doc_cta=true` when a
    /// `@pca(strategy=per_document)` config is present.
    pub pca_configs: Vec<nsl_semantic::cftp::PcaConfig>,
    /// M62: per-NodeId weight index resolutions for `self.<field>` accesses
    /// inside `@export` model methods. Routed into `CompileOptions.weight_index_map`
    /// for the entry module on the multi-file shared-lib path.
    pub weight_index_map: std::collections::HashMap<nsl_ast::NodeId, usize>,
    /// Sprint 2 (paper §6.2): per-model `@csha(...)` decorator configs
    /// captured by nsl-semantic. Keyed by the decorated model's name (or
    /// the LHS binding name for `@csha let m = SomeModel()`). Routed into
    /// `CompileOptions.csha_configs` so the CSHA hook in
    /// `nsl-codegen/src/stmt.rs` applies per-model `disable=`, `level=`,
    /// and `target=` overrides.
    pub csha_configs: Vec<(String, nsl_semantic::csha::CshaConfig)>,
    /// Cycle-10 §5.3 paper checkpointing-aware backward (Task 6):
    /// per-function `@checkpoint(policy=...)` policies harvested from
    /// `EffectChecker::checkpoint_policies()` at the `analyze_with_imports`
    /// call site below. Routed into `CompileOptions.checkpoint.policies`
    /// so the codegen-side `WengertExtractor::with_checkpoint_policies`
    /// installer can stamp the prologue + emit a `PrologueRecompute` marker.
    /// Empty map = no checkpointing = byte-identity preserved.
    pub checkpoint_policies:
        std::collections::HashMap<String, nsl_semantic::effects::CheckpointPolicy>,
}

/// What one round of checking learns about a module.
struct Analyzed {
    analysis: nsl_semantic::AnalysisResult,
    exports: HashMap<Symbol, Type>,
    param_names: nsl_semantic::ParamNames,
}

/// The complete module graph for a compilation unit.
pub struct ModuleGraph {
    pub entry: PathBuf,
    pub modules: HashMap<PathBuf, ModuleData>,
    /// Topological order: dependencies before dependents. Entry module is last.
    pub dep_order: Vec<PathBuf>,
}

impl ModuleGraph {
    /// Whether another module has a function copied for a model of `module`.
    pub fn lends_models(&self, module: &PathBuf) -> bool {
        self.modules.values().any(|m| m.model_modules.contains(module))
    }

    /// Every field name a statement of any module assigns to
    /// (`ImportedFunctions::stored_fields`).
    pub fn stored_fields(&self, interner: &Interner) -> std::collections::HashSet<String> {
        struct Stored<'a>(&'a Interner, std::collections::HashSet<String>);
        impl Visitor for Stored<'_> {
            fn visit_stmt(&mut self, stmt: &Stmt) {
                if let StmtKind::Assign { target, .. } = &stmt.kind
                    && let ExprKind::MemberAccess { member, .. } = &target.kind
                    && let Some(name) = self.0.resolve(member.0)
                {
                    self.1.insert(name.to_string());
                }
                walk_stmt(self, stmt);
            }
        }
        let mut stored = Stored(interner, Default::default());
        for module in self.modules.values() {
            for stmt in &module.ast.stmts {
                stored.visit_stmt(stmt);
            }
        }
        stored.1
    }

    /// The undecorated free functions and the models of every module but
    /// `except` (the one being compiled), for source AD to inline
    /// (`ImportedModelOptions::functions`).
    ///
    /// A name identifies one of them: see [`crate::unique_names`].
    pub fn imported_functions(&self, interner: &Interner, except: &PathBuf) -> nsl_codegen::ImportedFunctions {
        let mut out = nsl_codegen::ImportedFunctions {
            stored_fields: self.stored_fields(interner),
            ..Default::default()
        };
        for path in &self.dep_order {
            if path == except {
                continue;
            }
            let module = path.display().to_string();
            let stdlib = resolver::is_stdlib(path);
            if stdlib {
                out.stdlib_modules.insert(module.clone());
            }
            let own = out.by_module.entry(module.clone()).or_default();
            for stmt in &self.modules[path].ast.stmts {
                let declared = match &stmt.kind {
                    StmtKind::Decorated { stmt: inner, .. } => &inner.kind,
                    kind => kind,
                };
                let declared = match declared {
                    StmtKind::FnDef(def) => Some(def.name),
                    StmtKind::StructDef(def) => Some(def.name),
                    StmtKind::ModelDef(def) => Some(def.name),
                    _ => None,
                };
                if let Some(name) = declared {
                    let name = interner.resolve(name.0).unwrap_or("<unknown>");
                    out.declared_names.insert(name.to_string());
                }
                if let StmtKind::Decorated { stmt: inner, .. } = &stmt.kind
                    && let StmtKind::ModelDef(model_def) = &inner.kind
                {
                    for member in &model_def.members {
                        if let nsl_ast::decl::ModelMember::Method(def, _) = member {
                            let name = interner.resolve(def.name.0).unwrap_or("<unknown>");
                            out.decorated_methods.insert(name.to_string());
                        }
                    }
                }
                match &stmt.kind {
                    StmtKind::FnDef(fn_def) => {
                        let name = interner.resolve(fn_def.name.0).unwrap_or("<unknown>").to_string();
                        own.insert(name.clone(), fn_def.clone());
                        let body =
                            nsl_codegen::ImportedFnBody { module: module.clone(), stdlib, def: fn_def.clone() };
                        out.by_name.insert(name, body);
                    }
                    StmtKind::ModelDef(model_def) => {
                        let name = interner.resolve(model_def.name.0).unwrap_or("<unknown>").to_string();
                        out.model_modules.insert(name.clone(), module.clone());
                        out.container_fields.insert(
                            name,
                            nsl_codegen::container_fields(model_def, &|s| {
                                interner.resolve(s.0).unwrap_or("<unknown>").to_string()
                            }),
                        );
                        for member in &model_def.members {
                            if let nsl_ast::decl::ModelMember::Method(def, decorators) = member
                                && decorators.iter().any(|d| {
                                    d.name.len() == 1 && interner.resolve(d.name[0].0) == Some("no_grad")
                                })
                            {
                                out.no_grad_methods.insert(def.span);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        out
    }
}

/// Represents a discovered import — either `from X import Y` or `import X as alias`.
#[derive(Clone)]
pub(crate) enum ImportInfo {
    From(FromImportStmt),
    Alias {
        // Carried so an alias import keeps its originating statement for
        // future diagnostics; resolution uses the alias alone.
        #[allow(dead_code)]
        stmt: ImportStmt,
        alias: Symbol,
    },
}

/// What importing from a module can name: what its statements bind, and the
/// modules it re-exports with `*`.
#[derive(Default)]
struct ModuleNames {
    defined: HashSet<Symbol>,
    globs: Vec<PathBuf>,
}

impl ModuleNames {
    fn of(stmts: &[Stmt], file: &Path, interner: &mut Interner) -> ModuleNames {
        let mut names = ModuleNames::default();
        for stmt in stmts {
            names.add(stmt, file, interner);
        }
        names
    }

    fn add(&mut self, stmt: &Stmt, file: &Path, interner: &mut Interner) {
        match &stmt.kind {
            StmtKind::FnDef(def) => {
                self.defined.insert(def.name);
            }
            StmtKind::ModelDef(def) => {
                self.defined.insert(def.name);
            }
            StmtKind::StructDef(def) => {
                self.defined.insert(def.name);
            }
            StmtKind::EnumDef(def) => {
                self.defined.insert(def.name);
            }
            StmtKind::KernelDef(def) => {
                self.defined.insert(def.name);
            }
            StmtKind::DatasetDef(def) => {
                self.defined.insert(def.name);
            }
            StmtKind::DatatypeDef(def) => {
                self.defined.insert(def.name);
            }
            StmtKind::QuantBlock(block) => {
                self.defined.insert(block.name);
            }
            StmtKind::ServeBlock(block) => {
                self.defined.insert(block.name);
            }
            StmtKind::GradBlock(block) => block.outputs.iter().for_each(|p| self.bind(p)),
            StmtKind::VarDecl { pattern, .. } => self.bind(pattern),
            StmtKind::Assign { target, .. } => {
                if let ExprKind::Ident(sym) = &target.kind {
                    self.defined.insert(*sym);
                }
            }
            StmtKind::Decorated { stmt, .. } => self.add(stmt, file, interner),
            StmtKind::Import(import) => {
                if let Some(alias) = import.alias {
                    self.defined.insert(alias);
                } else {
                    match &import.items {
                        ImportItems::Module => self.defined.extend(import.path.last()),
                        items => self.reexport(&import.path, items, file, interner),
                    }
                }
            }
            StmtKind::FromImport(import) => {
                self.reexport(&import.module_path, &import.items, file, interner)
            }
            // A name bound in a block at the top level.
            StmtKind::If { then_block, elif_clauses, else_block, .. } => {
                let blocks = std::iter::once(then_block)
                    .chain(elif_clauses.iter().map(|(_, block)| block))
                    .chain(else_block);
                for inner in blocks.flat_map(|block| &block.stmts) {
                    self.add(inner, file, interner);
                }
            }
            _ => {}
        }
    }

    fn bind(&mut self, pattern: &nsl_ast::pattern::Pattern) {
        use nsl_ast::pattern::PatternKind;
        match &pattern.kind {
            PatternKind::Ident(sym) => {
                self.defined.insert(*sym);
            }
            PatternKind::Tuple(items) | PatternKind::List(items) => {
                items.iter().for_each(|p| self.bind(p))
            }
            _ => {}
        }
    }

    fn reexport(&mut self, path: &[Symbol], items: &ImportItems, file: &Path, interner: &mut Interner) {
        match items {
            ImportItems::Named(items) => {
                self.defined.extend(items.iter().map(|i| i.alias.unwrap_or(i.name)))
            }
            ImportItems::Glob => {
                if let Ok(resolved) = resolver::resolve_import(path, file, interner) {
                    self.globs.push(resolved);
                }
            }
            ImportItems::Module => {}
        }
    }
}

/// Every name a `from m import {..}` (or `import m.{..}`) lists must be one
/// `m` binds: a misspelt or missing one used to be accepted, and failed later
/// as an undefined variable, or not at all if nothing used it.
///
/// A stdlib module may also be asked for a builtin: several document the
/// builtins of their subject (`nsl.data.loader`, `nsl.compat`), which need no
/// import and are accepted in one.
///
/// `module` gives the statements of a resolved module, or `None` when it
/// cannot be read (which the loader reports on its own).
pub(crate) fn missing_imports(
    stmts: &[Stmt],
    file: &Path,
    interner: &mut Interner,
    module: &mut dyn FnMut(&Path, &mut Interner) -> Option<Vec<Stmt>>,
) -> Vec<Diagnostic> {
    let mut known: HashMap<PathBuf, Option<ModuleNames>> = HashMap::new();
    let mut missing = Vec::new();
    let mut builtins = ScopeMap::new();
    nsl_semantic::builtins::register_builtins(&mut builtins, interner);
    for stmt in stmts {
        let (path, items) = match &stmt.kind {
            StmtKind::FromImport(import) => (&import.module_path, &import.items),
            StmtKind::Import(import) if import.alias.is_none() => (&import.path, &import.items),
            _ => continue,
        };
        let ImportItems::Named(items) = items else { continue };
        let Ok(resolved) = resolver::resolve_import(path, file, interner) else { continue };

        for item in items {
            if builtins.lookup(ScopeId::ROOT, item.name).is_some() && resolver::is_stdlib(&resolved)
            {
                continue;
            }
            // Search the module and what it re-exports.
            let mut queue = vec![resolved.clone()];
            let mut seen = HashSet::new();
            let mut found = false;
            while let Some(next) = queue.pop() {
                if !seen.insert(next.clone()) {
                    continue;
                }
                if !known.contains_key(&next) {
                    let names = module(&next, interner).map(|s| ModuleNames::of(&s, &next, interner));
                    known.insert(next.clone(), names);
                }
                // A module that cannot be read says nothing about its names.
                let Some(names) = &known[&next] else {
                    found = true;
                    break;
                };
                if names.defined.contains(&item.name) {
                    found = true;
                    break;
                }
                queue.extend(names.globs.iter().cloned());
            }
            if !found {
                let module_name = path
                    .iter()
                    .map(|s| interner.resolve(s.0).unwrap_or("<unknown>"))
                    .collect::<Vec<_>>()
                    .join(".");
                let name = interner.resolve(item.name.0).unwrap_or("<unknown>");
                missing.push(
                    Diagnostic::error(format!("module `{module_name}` has no export `{name}`"))
                        .with_label(item.span, "not defined in that module"),
                );
            }
        }
    }
    missing
}

/// Scan a module's AST for import statements and resolve them to file paths.
fn discover_imports(
    stmts: &[Stmt],
    source_file: &Path,
    interner: &Interner,
) -> Result<Vec<(PathBuf, ImportInfo)>, String> {
    let mut imports = Vec::new();

    for stmt in stmts {
        match &stmt.kind {
            StmtKind::FromImport(from_import) => {
                let resolved = resolver::resolve_import(
                    &from_import.module_path,
                    source_file,
                    interner,
                )?;
                imports.push((resolved, ImportInfo::From(from_import.clone())));
            }
            StmtKind::Import(import_stmt) if import_stmt.alias.is_some() => {
                let resolved = resolver::resolve_import(
                    &import_stmt.path,
                    source_file,
                    interner,
                )?;
                imports.push((resolved, ImportInfo::Alias {
                    stmt: import_stmt.clone(),
                    alias: import_stmt.alias.unwrap(),
                }));
            }
            StmtKind::Import(import_stmt)
                if matches!(import_stmt.items, ImportItems::Glob | ImportItems::Named(_)) =>
            {
                let resolved = resolver::resolve_import(
                    &import_stmt.path,
                    source_file,
                    interner,
                )?;
                // Treat `import X.*` / `import X.{Y,Z}` like `from X import *` / `from X import {Y,Z}`
                imports.push((resolved, ImportInfo::From(FromImportStmt {
                    module_path: import_stmt.path.clone(),
                    items: import_stmt.items.clone(),
                    span: import_stmt.span,
                })));
            }
            _ => {}
        }
    }

    Ok(imports)
}

/// Inject synthetic `from nsl.optim.X import *` imports for the optimizers
/// and schedulers that the train and distill blocks of a module name, at any
/// depth, so that those stdlib modules are compiled and linked.
fn inject_train_block_imports(
    stmts: &[Stmt],
    interner: &mut Interner,
) -> Vec<Stmt> {
    let mut find = OptimizerModules { interner, modules: Vec::new() };
    for stmt in stmts {
        find.visit_stmt(stmt);
    }
    let OptimizerModules { modules, .. } = find;

    let dummy_span = nsl_ast::Span {
        file_id: nsl_errors::FileId(0),
        start: nsl_errors::BytePos(0),
        end: nsl_errors::BytePos(0),
    };
    modules
        .into_iter()
        .map(|name| Stmt {
            kind: StmtKind::FromImport(FromImportStmt {
                module_path: ["nsl", "optim", name]
                    .iter()
                    .map(|s| Symbol(interner.get_or_intern(s)))
                    .collect(),
                items: ImportItems::Glob,
                span: dummy_span,
            }),
            span: dummy_span,
            id: nsl_ast::NodeId::next(),
        })
        .collect()
}

/// The `nsl.optim` modules the visited train and distill blocks ask for, in
/// the order first seen.
struct OptimizerModules<'a> {
    interner: &'a Interner,
    modules: Vec<&'static str>,
}

impl Visitor for OptimizerModules<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        // CPKD: distill blocks share TrainSection, so the same optimizer /
        // scheduler auto-imports apply.
        let sections: &[nsl_ast::block::TrainSection] = match &stmt.kind {
            StmtKind::TrainBlock(train) => &train.sections,
            StmtKind::DistillBlock(distill) => &distill.sections,
            _ => &[],
        };
        for section in sections {
            let module = match section {
                nsl_ast::block::TrainSection::Scheduler(expr) => {
                    matches!(expr.kind, ExprKind::Call { .. }).then_some("schedulers")
                }
                // Extract optimizer name from call expression: e.g. SGD(lr=0.01)
                nsl_ast::block::TrainSection::Optimizer(expr) => match &expr.kind {
                    ExprKind::Call { callee, .. } => match &callee.kind {
                        ExprKind::Ident(sym) => {
                            let name = self.interner.resolve(sym.0).unwrap_or("").to_lowercase();
                            ["sgd", "adam", "adamw", "lion", "muon", "soap"]
                                .into_iter()
                                .find(|m| *m == name)
                        }
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            };
            if let Some(module) = module
                && !self.modules.contains(&module)
            {
                self.modules.push(module);
            }
        }
        walk_stmt(self, stmt);
    }
}

/// Whether every one of `decorators` acts inside the function it is written
/// on, so a call from another module means what a call beside it means.
/// (`@vmap` and `@export` change the calls or the symbol, and do not.)
pub(crate) fn decorators_stay_with_the_body(decorators: &[Decorator], interner: &Interner) -> bool {
    decorators.iter().all(|d| {
        d.name.len() == 1
            && matches!(interner.resolve(d.name[0].0), Some("no_grad" | "pure" | "deterministic"))
    })
}

/// The function a top-level statement declares for other modules to call.
pub(crate) fn exported_fn<'a>(stmt: &'a Stmt, interner: &Interner) -> Option<&'a FnDef> {
    match &stmt.kind {
        StmtKind::FnDef(def) => Some(def),
        StmtKind::Decorated { decorators, stmt } if decorators_stay_with_the_body(decorators, interner) => {
            exported_fn(stmt, interner)
        }
        _ => None,
    }
}

/// Extract exported symbols from an analyzed module.
/// Walks top-level statements and looks up their types in the root scope.
fn extract_exports(
    stmts: &[Stmt],
    scopes: &ScopeMap,
    interner: &Interner,
) -> HashMap<Symbol, Type> {
    let mut exports = HashMap::new();

    for stmt in stmts {
        let sym = match &stmt.kind {
            _ if exported_fn(stmt, interner).is_some() => exported_fn(stmt, interner).map(|f| f.name),
            StmtKind::StructDef(sd) => Some(sd.name),
            StmtKind::EnumDef(ed) => Some(ed.name),
            StmtKind::ModelDef(md) => Some(md.name),
            _ => None,
        };

        if let Some(name) = sym
            && let Some((_scope_id, info)) = scopes.lookup(ScopeId::ROOT, name)
        {
            exports.insert(name, info.ty.clone());
        }
    }

    exports
}

/// Extract enum info from an analyzed module's AST + types for codegen import.
#[allow(clippy::type_complexity)]
fn extract_enum_info(
    stmts: &[Stmt],
    interner: &Interner,
) -> (HashMap<String, i64>, HashMap<String, Vec<(String, i64)>>) {
    let mut variants = HashMap::new();
    let mut defs = HashMap::new();

    for stmt in stmts {
        if let StmtKind::EnumDef(ed) = &stmt.kind {
            let enum_name = interner.resolve(ed.name.0).unwrap_or("<unknown>").to_string();
            let mut variant_list = Vec::new();

            for (i, variant) in ed.variants.iter().enumerate() {
                let vname = interner.resolve(variant.name.0).unwrap_or("<unknown>").to_string();
                let tag = i as i64;
                // Only store qualified names for cross-module imports to avoid
                // collisions when two modules export enums with the same variant name.
                // The codegen adds bare names for locally-defined enums.
                variants.insert(format!("{enum_name}.{vname}"), tag);
                variant_list.push((vname, tag));
            }

            defs.insert(enum_name, variant_list);
        }
    }

    (variants, defs)
}

/// Load all modules starting from the entry file.
///
/// Algorithm:
/// 1. Parse entry file, discover its imports
/// 2. Iteratively resolve and parse imported modules
/// 3. Topologically sort by dependencies
/// 4. Analyze each module in dependency order, passing real types from predecessors
pub fn load_all_modules(
    entry_file: &Path,
    source_map: &mut SourceMap,
    interner: &mut Interner,
) -> Result<ModuleGraph, String> {
    let entry_path = entry_file
        .canonicalize()
        .map_err(|e| format!("cannot canonicalize entry file '{}': {e}", entry_file.display()))?;

    // Phase 1: Parse all modules (iterative worklist)
    let mut parsed: HashMap<PathBuf, (Module, Vec<(PathBuf, ImportInfo)>)> = HashMap::new();
    let mut worklist: Vec<PathBuf> = vec![entry_path.clone()];

    while let Some(file_path) = worklist.pop() {
        if parsed.contains_key(&file_path) {
            continue;
        }

        // Read and parse
        let source = std::fs::read_to_string(&file_path)
            .map_err(|e| format!("could not read '{}': {e}", file_path.display()))?;

        let file_id = source_map.add_file(file_path.display().to_string(), source.clone());
        let (tokens, lex_errors) = nsl_lexer::tokenize(&source, file_id, interner);

        for diag in &lex_errors {
            source_map.emit_diagnostic(diag);
        }
        let has_lex_errors = lex_errors.iter().any(|d| d.level == Level::Error);

        let parse_result = nsl_parser::parse(&tokens, interner);
        for diag in &parse_result.diagnostics {
            source_map.emit_diagnostic(diag);
        }
        let has_parse_errors = parse_result.diagnostics.iter().any(|d| d.level == Level::Error);

        if has_lex_errors || has_parse_errors {
            return Err(format!("errors in '{}'", file_path.display()));
        }

        // Auto-inject imports for train block optimizer/scheduler modules, in
        // every module: a function of an imported one may train.
        let mut module = parse_result.module;
        let synthetic = inject_train_block_imports(&module.stmts, interner);
        if !synthetic.is_empty() {
            // Prepend synthetic imports so discover_imports picks them up
            let mut new_stmts = synthetic;
            new_stmts.extend(module.stmts);
            module.stmts = new_stmts;
        }

        // Discover imports from this module
        let imports = discover_imports(&module.stmts, &file_path, interner)?;

        // Add new dependencies to worklist
        for (dep_path, _) in &imports {
            if !parsed.contains_key(dep_path) {
                worklist.push(dep_path.clone());
            }
        }

        parsed.insert(file_path.clone(), (module, imports));
    }

    // Circular imports are detected by topological_sort (DFS with in_stack detection)

    // Phase 2: Topological sort
    let dep_order = topological_sort(&entry_path, &parsed)?;

    // Imported names are checked against the modules as written, before the
    // renaming below.
    for path in &dep_order {
        let missing = missing_imports(&parsed[path].0.stmts, path, interner, &mut |dep, _| {
            parsed.get(dep).map(|(module, _)| module.stmts.clone())
        });
        for diag in &missing {
            source_map.emit_diagnostic(diag);
        }
        if !missing.is_empty() {
            return Err(format!("errors in '{}'", path.display()));
        }
    }

    // Compute module prefix for name mangling.
    let base_dir = entry_path.parent().unwrap_or(Path::new("."));
    let module_prefix = |path: &Path| crate::mangling::module_prefix(path, base_dir);

    let names = crate::unique_names::make_unique(
        &dep_order,
        &mut parsed,
        interner,
        module_prefix,
        resolver::is_stdlib,
    );

    // Phase 3: Analyze in dependency order. A call that passes a model to an
    // untyped parameter gets a copy of the function (see `specialize`), and
    // the program is then checked again.
    let index: HashMap<&PathBuf, usize> = dep_order.iter().zip(0..).collect();
    let mut asts = Vec::with_capacity(dep_order.len());
    let mut imports: Vec<Imports> = Vec::with_capacity(dep_order.len());
    for path in &dep_order {
        let (ast, its) = parsed.remove(path).unwrap();
        asts.push(ast);
        imports.push(its.into_iter().filter_map(|(dep, info)| Some((*index.get(&dep)?, info))).collect());
    }

    let mut specializer = Specializer::default();
    let analyzed = loop {
        let mut analyzed: Vec<Analyzed> = Vec::with_capacity(dep_order.len());
        let mut diagnostics = Vec::new();
        for (i, path) in dep_order.iter().enumerate() {
            // Build import_types from already-analyzed dependencies
            let mut import_types: HashMap<Symbol, Type> = specializer.model_types.get(&i).cloned().unwrap_or_default();
            // The parameter names of what this module imports: types carry
            // none, and a named argument is only checkable against them.
            let mut import_param_names = nsl_semantic::ImportedParamNames::default();
            for (dep, import_info) in &imports[i] {
                let Some(dep) = analyzed.get(*dep) else { continue };
                match import_info {
                    ImportInfo::From(from_import) => {
                        inject_import_types(from_import, &dep.exports, &mut import_types);
                    }
                    ImportInfo::Alias { alias, .. } => {
                        inject_alias_import(*alias, &dep.exports, &mut import_types);
                    }
                }
                inject_import_param_names(import_info, &dep.param_names, &mut import_param_names);
            }

            // Analyze with real imported types
            let mut analysis = nsl_semantic::analyze_with_import_context(
                &asts[i],
                interner,
                &import_types,
                &import_param_names,
                false,
            );

            let mut has_errors = false;
            for mut diag in std::mem::take(&mut analysis.diagnostics) {
                specializer.explain(&mut diag, interner);
                names.restore(path, &mut diag, interner);
                has_errors |= diag.level == Level::Error;
                diagnostics.push(diag);
            }
            if has_errors {
                diagnostics.iter().for_each(|d| source_map.emit_diagnostic(d));
                return Err(format!("type errors in '{}'", path.display()));
            }

            // Extract exports for downstream modules
            let exports = extract_exports(&asts[i].stmts, &analysis.scopes, interner);
            let param_names = nsl_semantic::declared_param_names(&asts[i].stmts, interner);
            analyzed.push(Analyzed { analysis, exports, param_names });
        }
        // A class taken as a value in one module can be called in another.
        let class_values: HashSet<Symbol> =
            analyzed.iter().flat_map(|a| a.analysis.class_values.iter().copied()).collect();
        let mut rewritten = false;
        for (ast, a) in asts.iter_mut().zip(&analyzed) {
            rewritten |= crate::unique_names::apply_rewrites(&mut ast.stmts, &a.analysis, &class_values, interner);
        }
        if rewritten {
            continue;
        }
        let calls: Vec<_> = analyzed.iter_mut().map(|a| std::mem::take(&mut a.analysis.model_calls)).collect();
        if !specializer.apply(&mut asts, &mut imports, &calls, interner) {
            diagnostics.iter().for_each(|d| source_map.emit_diagnostic(d));
            break analyzed;
        }
    };
    specializer.drop_unused(&mut asts, &imports, interner);

    let mut modules: HashMap<PathBuf, ModuleData> = HashMap::new();
    for (i, ((path, ast), analyzed)) in dep_order.iter().zip(asts).zip(analyzed).enumerate() {
        let Analyzed { analysis, exports, param_names } = analyzed;

        // Extract enum info
        let (enum_variants, enum_defs) = extract_enum_info(&ast.stmts, interner);

        // Collect struct names for later codegen import
        let struct_names: Vec<String> = ast.stmts.iter().filter_map(|s| {
            if let StmtKind::StructDef(sd) = &s.kind {
                Some(interner.resolve(sd.name.0).unwrap_or("<unknown>").to_string())
            } else {
                None
            }
        }).collect();

        let dep_paths: Vec<PathBuf> = imports[i].iter().map(|(dep, _)| dep_order[*dep].clone()).collect();
        let model_modules = specializer
            .model_modules
            .get(&i)
            .map(|m| m.iter().map(|dep| dep_order[*dep].clone()).collect())
            .unwrap_or_default();

        // Entry module gets empty prefix (no mangling).
        let module_prefix = if *path == entry_path { String::new() } else { module_prefix(path) };

        modules.insert(path.clone(), ModuleData {
            path: path.clone(),
            param_names,
            ast,
            type_map: analysis.type_map,
            scopes: analysis.scopes,
            exports,
            struct_names,
            enum_variants,
            enum_defs,
            dependencies: dep_paths,
            model_modules,
            module_prefix,
            wrga_configs: analysis.wrga_configs,
            freeze_configs: analysis.freeze_configs,
            adapter_configs: analysis.adapter_configs,
            weight_index_map: analysis.weight_index_map,
            fused_ce_configs: analysis.fused_ce_configs,
            fused_kl_ce_configs: analysis.fused_kl_ce_configs,
            // Sprint 2 (paper §6.2): forward per-model @csha decorator configs
            // so disable=/level=/target= overrides reach the codegen-side
            // CompileOptions.csha_configs map (pipeline::analysis_to_csha_configs
            // / pipeline::module_data_to_csha_configs).
            csha_configs: analysis.csha_configs,
            // Cycle-10 §5.3 Task 6 (W9 corrected wire-up point):
            // route EffectChecker::checkpoint_policies() output collected
            // by the just-completed `analyze_with_imports` call into
            // ModuleData so the command handlers can publish it onto
            // `CompileOptions.checkpoint.policies` for codegen to read.
            checkpoint_policies: analysis.checkpoint_policies,
            pca_configs: analysis.pca_configs,
        });
    }

    Ok(ModuleGraph {
        entry: entry_path,
        modules,
        dep_order,
    })
}

/// Inject types from a dependency's exports into the import_types map,
/// based on the `from X import {a, b}` statement.
fn inject_import_types(
    from_import: &FromImportStmt,
    dep_exports: &HashMap<Symbol, Type>,
    import_types: &mut HashMap<Symbol, Type>,
) {
    match &from_import.items {
        ImportItems::Named(items) => {
            for item in items {
                let local_name = item.alias.unwrap_or(item.name);
                if let Some(ty) = dep_exports.get(&item.name) {
                    import_types.insert(local_name, ty.clone());
                }
                // If not found in exports, it will remain Type::Unknown
                // and the semantic checker will report it
            }
        }
        ImportItems::Glob => {
            // Import everything from the dependency
            for (sym, ty) in dep_exports {
                import_types.insert(*sym, ty.clone());
            }
        }
        ImportItems::Module => {
            // `from X import` without names — no-op for now
        }
    }
}

/// Record the parameter names a module gains from one import statement.
///
/// Functions and constructors are keyed by the name the importing module
/// calls them by; methods stay keyed by the model's declared name, which is
/// what a receiver's type carries. Two imports that disagree about one key
/// (the same declared model name from two modules) drop it: a call that
/// cannot be attributed is not judged.
fn inject_import_param_names(
    import_info: &ImportInfo,
    dep_names: &nsl_semantic::ParamNames,
    out: &mut nsl_semantic::ImportedParamNames,
) {
    let add = |out: &mut nsl_semantic::ParamNames, key: (Option<Symbol>, Symbol), names: &Vec<Symbol>| {
        match out.get(&key) {
            Some(existing) if existing != names => {
                // Two declarations claim this key. Judging a call against
                // either list could refuse a valid call to the other.
                out.remove(&key);
            }
            _ => {
                out.insert(key, names.clone());
            }
        }
    };
    match import_info {
        ImportInfo::From(from_import) => match &from_import.items {
            ImportItems::Named(items) => {
                for item in items {
                    let local_name = item.alias.unwrap_or(item.name);
                    if let Some(names) = dep_names.get(&(None, item.name)) {
                        add(&mut out.direct, (None, local_name), names);
                    }
                    for ((owner, method), names) in dep_names {
                        if *owner == Some(item.name) {
                            add(&mut out.direct, (*owner, *method), names);
                        }
                    }
                }
            }
            ImportItems::Glob => {
                for (key, names) in dep_names {
                    add(&mut out.direct, *key, names);
                }
            }
            ImportItems::Module => {}
        },
        ImportInfo::Alias { alias, .. } => {
            out.modules.insert(*alias, dep_names.clone());
        }
    }
}

/// Inject all exports from a dependency as a `Type::Module` under the alias symbol.
fn inject_alias_import(
    alias: Symbol,
    dep_exports: &HashMap<Symbol, Type>,
    import_types: &mut HashMap<Symbol, Type>,
) {
    let exports: HashMap<Symbol, Box<Type>> = dep_exports
        .iter()
        .map(|(sym, ty)| (*sym, Box::new(ty.clone())))
        .collect();
    import_types.insert(alias, Type::Module { exports });
}

/// Topological sort of modules. Dependencies come before dependents.
#[allow(clippy::type_complexity)]
fn topological_sort(
    entry: &PathBuf,
    parsed: &HashMap<PathBuf, (Module, Vec<(PathBuf, ImportInfo)>)>,
) -> Result<Vec<PathBuf>, String> {
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    let mut in_stack = HashSet::new();

    #[allow(clippy::type_complexity)]
    fn visit(
        path: &PathBuf,
        parsed: &HashMap<PathBuf, (Module, Vec<(PathBuf, ImportInfo)>)>,
        visited: &mut HashSet<PathBuf>,
        in_stack: &mut HashSet<PathBuf>,
        order: &mut Vec<PathBuf>,
    ) -> Result<(), String> {
        if visited.contains(path) {
            return Ok(());
        }
        if in_stack.contains(path) {
            return Err(format!("circular import detected involving '{}'", path.display()));
        }

        in_stack.insert(path.clone());

        if let Some((_ast, imports)) = parsed.get(path) {
            for (dep_path, _) in imports {
                visit(dep_path, parsed, visited, in_stack, order)?;
            }
        }

        in_stack.remove(path);
        visited.insert(path.clone());
        order.push(path.clone());
        Ok(())
    }

    visit(entry, parsed, &mut visited, &mut in_stack, &mut order)?;
    Ok(order)
}
