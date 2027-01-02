use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use nsl_ast::decl::{Decorator, FnDef, FromImportStmt, ImportItems, ImportStmt};
use nsl_ast::stmt::StmtKind;
use nsl_ast::visitor::{walk_stmt, Visitor};
use nsl_ast::{AstArena, Module, PatternId, StmtId, Symbol};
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
    #[cfg(feature = "experimental-wrga")]
    pub wrga_configs: Vec<nsl_semantic::wrga::WrgaConfig>,
    #[cfg(feature = "experimental-wrga")]
    pub freeze_configs: Vec<nsl_semantic::wrga::FreezeConfig>,
    #[cfg(feature = "experimental-wrga")]
    pub adapter_configs: Vec<nsl_semantic::wrga::AdapterConfig>,
    pub fused_ce_configs: Vec<nsl_semantic::cftp::FusedCeConfig>,
    #[cfg(feature = "experimental-cpkd")]
    pub fused_kl_ce_configs: Vec<nsl_semantic::cpkd::FusedKlCeConfig>,
    pub pca_configs: Vec<nsl_semantic::cftp::PcaConfig>,
    pub weight_index_map: std::collections::HashMap<nsl_ast::NodeId, usize>,
    #[cfg(feature = "experimental-csha")]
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
            fn visit_stmt(&mut self, arena: &AstArena, stmt_id: StmtId) {
                if let StmtKind::Assign { target, .. } = arena.stmt_kind(stmt_id)
                    && let ExprKind::MemberAccess { member, .. } = arena.expr_kind(*target)
                    && let Some(name) = self.0.resolve(member.0)
                {
                    self.1.insert(name.to_string());
                }
                walk_stmt(self, arena, stmt_id);
            }
        }
        let mut stored = Stored(interner, Default::default());
        for module in self.modules.values() {
            let arena = &module.ast.arena;
            for &stmt_id in arena.stmts(module.ast.stmts) {
                stored.visit_stmt(arena, stmt_id);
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
            let arena = &self.modules[path].ast.arena;
            let module_arena_arc = std::sync::Arc::new(arena.clone());
            out.module_arenas.insert(module.clone(), module_arena_arc.clone());
            let own = out.by_module.entry(module.clone()).or_default();
            for &stmt_id in arena.stmts(self.modules[path].ast.stmts) {
                let stmt_kind = arena.stmt_kind(stmt_id);
                let declared = match stmt_kind {
                    StmtKind::Decorated { stmt: inner, .. } => arena.stmt_kind(*inner),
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
                if let StmtKind::Decorated { stmt: inner, .. } = stmt_kind
                    && let StmtKind::ModelDef(model_def) = arena.stmt_kind(*inner)
                {
                    let mname = interner.resolve(model_def.name.0).unwrap_or("<unknown>").to_string();
                    out.model_modules.entry(mname.clone()).or_insert_with(|| module.clone());
                    out.model_arenas.entry(mname).or_insert_with(|| module_arena_arc.clone());
                    for member in arena.model_members(model_def.members) {
                        if let nsl_ast::decl::ModelMember::Method(def, _) = member {
                            let name = interner.resolve(def.name.0).unwrap_or("<unknown>");
                            out.decorated_methods.insert(name.to_string());
                        }
                    }
                }
                match stmt_kind {
                    StmtKind::FnDef(fn_def) => {
                        let name = interner.resolve(fn_def.name.0).unwrap_or("<unknown>").to_string();
                        own.insert(name.clone(), *fn_def);
                        let body =
                            nsl_codegen::ImportedFnBody { module: module.clone(), stdlib, def: *fn_def };
                        out.by_name.insert(name, body);
                    }
                    StmtKind::ModelDef(model_def) => {
                        let name = interner.resolve(model_def.name.0).unwrap_or("<unknown>").to_string();
                        out.model_modules.insert(name.clone(), module.clone());
                        out.model_arenas.insert(name.clone(), module_arena_arc.clone());
                        out.container_fields.insert(
                            name,
                            nsl_codegen::container_fields(arena, model_def, &|s| {
                                interner.resolve(s.0).unwrap_or("<unknown>").to_string()
                            }),
                        );
                        for member in arena.model_members(model_def.members) {
                            if let nsl_ast::decl::ModelMember::Method(def, decorators) = member
                                && arena.decorators(*decorators).iter().any(|d| {
                                    let syms = arena.symbols(d.name);
                                    syms.len() == 1 && interner.resolve(syms[0].0) == Some("no_grad")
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
    fn of(arena: &AstArena, stmts: &[StmtId], file: &Path, interner: &mut Interner) -> ModuleNames {
        let mut names = ModuleNames::default();
        for &stmt in stmts {
            names.add(arena, stmt, file, interner);
        }
        names
    }

    fn add(&mut self, arena: &AstArena, stmt_id: StmtId, file: &Path, interner: &mut Interner) {
        match *arena.stmt_kind(stmt_id) {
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
            StmtKind::GradBlock(block) => {
                if let Some(p) = block.outputs {
                    self.bind(arena, p);
                }
            }
            StmtKind::VarDecl { pattern, .. } => self.bind(arena, pattern),
            StmtKind::Assign { target, .. } => {
                if let ExprKind::Ident(sym) = *arena.expr_kind(target) {
                    self.defined.insert(sym);
                }
            }
            StmtKind::Decorated { stmt, .. } => self.add(arena, stmt, file, interner),
            StmtKind::Import(import) => {
                if let Some(alias) = import.alias {
                    self.defined.insert(alias);
                } else {
                    match import.items {
                        ImportItems::Module => {
                            if let Some(&last) = arena.symbols(import.path).last() {
                                self.defined.insert(last);
                            }
                        }
                        items => self.reexport(arena, arena.symbols(import.path), items, file, interner),
                    }
                }
            }
            StmtKind::FromImport(import) => {
                self.reexport(arena, arena.symbols(import.module_path), import.items, file, interner)
            }
            // A name bound in a block at the top level.
            StmtKind::If { then_block, elif_clauses, else_block, .. } => {
                let mut inner_stmts = Vec::new();
                inner_stmts.extend_from_slice(arena.stmts(then_block.stmts));
                for &(_, block) in arena.elifs(elif_clauses) {
                    inner_stmts.extend_from_slice(arena.stmts(block.stmts));
                }
                if let Some(block) = else_block {
                    inner_stmts.extend_from_slice(arena.stmts(block.stmts));
                }
                for inner in inner_stmts {
                    self.add(arena, inner, file, interner);
                }
            }
            _ => {}
        }
    }

    fn bind(&mut self, arena: &AstArena, pattern: PatternId) {
        use nsl_ast::pattern::PatternKind;
        match *arena.pattern_kind(pattern) {
            PatternKind::Ident(sym) => {
                self.defined.insert(sym);
            }
            PatternKind::Tuple(items) | PatternKind::List(items) => {
                for &p in arena.patterns(items) {
                    self.bind(arena, p);
                }
            }
            _ => {}
        }
    }

    fn reexport(
        &mut self,
        arena: &AstArena,
        path: &[Symbol],
        items: ImportItems,
        file: &Path,
        interner: &mut Interner,
    ) {
        match items {
            ImportItems::Named(items) => {
                self.defined.extend(arena.import_items(items).iter().map(|i| i.alias.unwrap_or(i.name)))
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

pub(crate) fn missing_imports<'m>(
    arena: &AstArena,
    stmts: &[StmtId],
    file: &Path,
    interner: &mut Interner,
    module: &mut dyn FnMut(&Path, &mut Interner) -> Option<(Cow<'m, AstArena>, Vec<StmtId>)>,
) -> Vec<Diagnostic> {
    let mut known: HashMap<PathBuf, Option<ModuleNames>> = HashMap::new();
    let mut missing = Vec::new();
    let mut builtins = ScopeMap::new();
    nsl_semantic::builtins::register_builtins(&mut builtins, interner);
    for &stmt_id in stmts {
        let (path_slice, items) = match *arena.stmt_kind(stmt_id) {
            StmtKind::FromImport(import) => (import.module_path, import.items),
            StmtKind::Import(import) if import.alias.is_none() => (import.path, import.items),
            _ => continue,
        };
        let path = arena.symbols(path_slice);
        let ImportItems::Named(items_slice) = items else { continue };
        let Ok(resolved) = resolver::resolve_import(path, file, interner) else { continue };

        for &item in arena.import_items(items_slice) {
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
                    let names = module(&next, interner)
                        .map(|(dep_arena, s)| ModuleNames::of(&dep_arena, &s, &next, interner));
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
    arena: &AstArena,
    stmts: &[StmtId],
    source_file: &Path,
    interner: &Interner,
) -> Result<Vec<(PathBuf, ImportInfo)>, String> {
    let mut imports = Vec::new();

    for &stmt_id in stmts {
        match *arena.stmt_kind(stmt_id) {
            StmtKind::FromImport(from_import) => {
                let resolved = resolver::resolve_import(
                    arena.symbols(from_import.module_path),
                    source_file,
                    interner,
                )?;
                imports.push((resolved, ImportInfo::From(from_import)));
            }
            StmtKind::Import(import_stmt) if import_stmt.alias.is_some() => {
                let resolved = resolver::resolve_import(
                    arena.symbols(import_stmt.path),
                    source_file,
                    interner,
                )?;
                imports.push((resolved, ImportInfo::Alias {
                    stmt: import_stmt,
                    alias: import_stmt.alias.unwrap(),
                }));
            }
            StmtKind::Import(import_stmt)
                if matches!(import_stmt.items, ImportItems::Glob | ImportItems::Named(_)) =>
            {
                let resolved = resolver::resolve_import(
                    arena.symbols(import_stmt.path),
                    source_file,
                    interner,
                )?;
                imports.push((resolved, ImportInfo::From(FromImportStmt {
                    module_path: import_stmt.path,
                    items: import_stmt.items,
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
    arena: &mut AstArena,
    stmts: &[StmtId],
    interner: &mut Interner,
) -> Vec<StmtId> {
    let mut find = OptimizerModules { interner, modules: Vec::new() };
    for &stmt in stmts {
        find.visit_stmt(arena, stmt);
    }
    let OptimizerModules { modules, .. } = find;

    let dummy_span = nsl_ast::Span {
        file_id: nsl_errors::FileId(0),
        start: nsl_errors::BytePos(0),
        end: nsl_errors::BytePos(0),
    };
    modules
        .into_iter()
        .map(|name| {
            let syms: Vec<Symbol> = ["nsl", "optim", name]
                .iter()
                .map(|s| Symbol(interner.get_or_intern(s)))
                .collect();
            let module_path = arena.alloc_symbols(syms);
            arena.alloc_stmt(
                StmtKind::FromImport(FromImportStmt {
                    module_path,
                    items: ImportItems::Glob,
                    span: dummy_span,
                }),
                dummy_span,
            )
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
    fn visit_stmt(&mut self, arena: &AstArena, stmt_id: StmtId) {
        let mut push_mod = |m: &'static str| {
            if !self.modules.contains(&m) {
                self.modules.push(m);
            }
        };
        let optim_mod = |expr: nsl_ast::ExprId| -> Option<&'static str> {
            match *arena.expr_kind(expr) {
                ExprKind::Call { callee, .. } => match *arena.expr_kind(callee) {
                    ExprKind::Ident(sym) => {
                        let name = self.interner.resolve(sym.0).unwrap_or("").to_lowercase();
                        ["sgd", "adam", "adamw", "lion", "muon", "soap"]
                            .into_iter()
                            .find(|m| *m == name)
                    }
                    _ => None,
                },
                ExprKind::Ident(sym) => {
                    let name = self.interner.resolve(sym.0).unwrap_or("").to_lowercase();
                    ["sgd", "adam", "adamw", "lion", "muon", "soap"]
                        .into_iter()
                        .find(|m| *m == name)
                }
                _ => None,
            }
        };
        let (config, sections): (&[nsl_ast::expr::Arg], &[nsl_ast::block::TrainSection]) =
            match *arena.stmt_kind(stmt_id) {
                StmtKind::TrainBlock(train) => {
                    (arena.args(train.config), arena.train_sections(train.sections))
                }
                StmtKind::DistillBlock(distill) => {
                    (arena.args(distill.config), arena.train_sections(distill.sections))
                }
                _ => (&[], &[]),
            };
        for arg in config {
            let Some(name_sym) = arg.name else { continue };
            match self.interner.resolve(name_sym.0) {
                Some("optimizer") => {
                    if let Some(m) = optim_mod(arg.value) {
                        push_mod(m);
                    }
                }
                Some("scheduler") => {
                    if matches!(*arena.expr_kind(arg.value), ExprKind::Call { .. }) {
                        push_mod("schedulers");
                    }
                }
                _ => {}
            }
        }
        for section in sections {
            let module = match *section {
                nsl_ast::block::TrainSection::Scheduler(expr) => {
                    matches!(*arena.expr_kind(expr), ExprKind::Call { .. }).then_some("schedulers")
                }
                // Extract optimizer name from call expression: e.g. SGD(lr=0.01)
                nsl_ast::block::TrainSection::Optimizer(expr) => optim_mod(expr),
                _ => None,
            };
            if let Some(module) = module {
                push_mod(module);
            }
        }
        walk_stmt(self, arena, stmt_id);
    }
}

/// Whether every one of `decorators` acts inside the function it is written
/// on, so a call from another module means what a call beside it means.
/// (`@vmap` and `@export` change the calls or the symbol, and do not.)
pub(crate) fn decorators_stay_with_the_body(
    arena: &AstArena,
    decorators: &[Decorator],
    interner: &Interner,
) -> bool {
    decorators.iter().all(|d| {
        let syms = arena.symbols(d.name);
        syms.len() == 1
            && matches!(interner.resolve(syms[0].0), Some("no_grad" | "pure" | "deterministic"))
    })
}

/// The function a top-level statement declares for other modules to call.
pub(crate) fn exported_fn(arena: &AstArena, stmt_id: StmtId, interner: &Interner) -> Option<FnDef> {
    match *arena.stmt_kind(stmt_id) {
        StmtKind::FnDef(def) => Some(def),
        StmtKind::Decorated { decorators, stmt }
            if decorators_stay_with_the_body(arena, arena.decorators(decorators), interner) =>
        {
            exported_fn(arena, stmt, interner)
        }
        _ => None,
    }
}

/// Extract exported symbols from an analyzed module.
/// Walks top-level statements and looks up their types in the root scope.
fn extract_exports(
    arena: &AstArena,
    stmts: &[StmtId],
    scopes: &ScopeMap,
    interner: &Interner,
) -> HashMap<Symbol, Type> {
    let mut exports = HashMap::new();

    for &stmt_id in stmts {
        let sym = match *arena.stmt_kind(stmt_id) {
            _ if exported_fn(arena, stmt_id, interner).is_some() => {
                exported_fn(arena, stmt_id, interner).map(|f| f.name)
            }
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
    arena: &AstArena,
    stmts: &[StmtId],
    interner: &Interner,
) -> (HashMap<String, i64>, HashMap<String, Vec<(String, i64)>>) {
    let mut variants = HashMap::new();
    let mut defs = HashMap::new();

    for &stmt_id in stmts {
        if let StmtKind::EnumDef(ed) = *arena.stmt_kind(stmt_id) {
            let enum_name = interner.resolve(ed.name.0).unwrap_or("<unknown>").to_string();
            let mut variant_list = Vec::new();

            for (i, variant) in arena.enum_variants(ed.variants).iter().enumerate() {
                let vname = interner.resolve(variant.name.0).unwrap_or("<unknown>").to_string();
                let tag = i as i64;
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
        let orig_stmts = module.arena.stmts(module.stmts).to_vec();
        let synthetic = inject_train_block_imports(&mut module.arena, &orig_stmts, interner);
        if !synthetic.is_empty() {
            // Prepend synthetic imports so discover_imports picks them up
            let mut new_stmts = synthetic;
            new_stmts.extend(orig_stmts);
            module.stmts = module.arena.alloc_stmts(new_stmts);
        }

        // Discover imports from this module
        let imports = discover_imports(&module.arena, module.arena.stmts(module.stmts), &file_path, interner)?;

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
        let stmts = parsed[path].0.arena.stmts(parsed[path].0.stmts).to_vec();
        let missing = missing_imports(&parsed[path].0.arena, &stmts, path, interner, &mut |dep, _| {
            parsed.get(dep).map(|(module, _)| {
                (Cow::Borrowed(&module.arena), module.arena.stmts(module.stmts).to_vec())
            })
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
            let mut import_effects: HashMap<String, nsl_semantic::effects::EffectSet> = HashMap::new();
            for (dep, import_info) in &imports[i] {
                let Some(dep) = analyzed.get(*dep) else { continue };
                match import_info {
                    ImportInfo::From(from_import) => {
                        inject_import_types(&asts[i].arena, from_import, &dep.exports, &mut import_types);
                    }
                    ImportInfo::Alias { alias, .. } => {
                        inject_alias_import(*alias, &dep.exports, &mut import_types);
                    }
                }
                inject_import_param_names(&asts[i].arena, import_info, &dep.param_names, &mut import_param_names);
                inject_import_effects(&asts[i].arena, import_info, &dep.analysis.fn_effects, interner, &mut import_effects);
            }

            // Analyze with real imported types and effects
            let mut analysis = nsl_semantic::analyze_with_full_import_context(
                &asts[i],
                interner,
                &import_types,
                &import_param_names,
                &import_effects,
                false,
                None,
            )
            .0;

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
            let exports = extract_exports(&asts[i].arena, asts[i].arena.stmts(asts[i].stmts), &analysis.scopes, interner);
            let param_names = nsl_semantic::declared_param_names(&asts[i], interner);
            analyzed.push(Analyzed { analysis, exports, param_names });
        }
        // A class taken as a value in one module can be called in another.
        let class_values: HashSet<Symbol> =
            analyzed.iter().flat_map(|a| a.analysis.class_values.iter().copied()).collect();
        let mut rewritten = false;
        for (ast, a) in asts.iter_mut().zip(&analyzed) {
            rewritten |= crate::unique_names::apply_rewrites(&mut ast.arena, ast.stmts, &a.analysis, &class_values, interner);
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
        let (enum_variants, enum_defs) = extract_enum_info(&ast.arena, ast.arena.stmts(ast.stmts), interner);

        // Collect struct names for later codegen import
        let struct_names: Vec<String> = ast.arena.stmts(ast.stmts).iter().filter_map(|&s| {
            if let StmtKind::StructDef(sd) = ast.arena.stmt_kind(s) {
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
            #[cfg(feature = "experimental-wrga")]
            wrga_configs: analysis.wrga_configs,
            #[cfg(feature = "experimental-wrga")]
            freeze_configs: analysis.freeze_configs,
            #[cfg(feature = "experimental-wrga")]
            adapter_configs: analysis.adapter_configs,
            weight_index_map: analysis.weight_index_map,
            fused_ce_configs: analysis.fused_ce_configs,
            #[cfg(feature = "experimental-cpkd")]
            fused_kl_ce_configs: analysis.fused_kl_ce_configs,
            #[cfg(feature = "experimental-csha")]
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
    arena: &AstArena,
    from_import: &FromImportStmt,
    dep_exports: &HashMap<Symbol, Type>,
    import_types: &mut HashMap<Symbol, Type>,
) {
    match &from_import.items {
        ImportItems::Named(items) => {
            for item in arena.import_items(*items) {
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
    arena: &AstArena,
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
                for item in arena.import_items(*items) {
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

/// Collect imported types, parameter names, and effects for `entry_ast`
/// without mutating or renaming `entry_ast` (used by `nsl check`).
#[allow(dead_code)]
pub(crate) fn load_import_context(
    entry_path: &Path,
    entry_ast: &Module,
    interner: &mut Interner,
) -> (
    HashMap<Symbol, Type>,
    nsl_semantic::ImportedParamNames,
    HashMap<String, nsl_semantic::effects::EffectSet>,
) {
    let entry_path = entry_path.canonicalize().unwrap_or_else(|_| entry_path.to_path_buf());
    let Ok(entry_imports) = discover_imports(
        &entry_ast.arena,
        entry_ast.arena.stmts(entry_ast.stmts),
        &entry_path,
        interner,
    ) else {
        return Default::default();
    };
    if entry_imports.is_empty() {
        return Default::default();
    }

    let mut parsed: HashMap<PathBuf, (Module, Vec<(PathBuf, ImportInfo)>)> = HashMap::new();
    let mut worklist: Vec<PathBuf> = entry_imports.iter().map(|(p, _)| p.clone()).collect();
    while let Some(file_path) = worklist.pop() {
        if file_path == entry_path || parsed.contains_key(&file_path) {
            continue;
        }
        let Ok(source) = std::fs::read_to_string(&file_path) else { continue };
        let (tokens, lex_errors) = nsl_lexer::tokenize(&source, nsl_errors::FileId(0), interner);
        if lex_errors.iter().any(|d| d.level == Level::Error) {
            continue;
        }
        let parse_result = nsl_parser::parse(&tokens, interner);
        if parse_result.diagnostics.iter().any(|d| d.level == Level::Error) {
            continue;
        }
        let module = parse_result.module;
        let Ok(imports) = discover_imports(
            &module.arena,
            module.arena.stmts(module.stmts),
            &file_path,
            interner,
        ) else {
            continue;
        };
        for (dep_path, _) in &imports {
            if dep_path != &entry_path && !parsed.contains_key(dep_path) {
                worklist.push(dep_path.clone());
            }
        }
        parsed.insert(file_path, (module, imports));
    }

    let mut order = Vec::new();
    let mut visited = HashSet::new();
    let mut in_stack = HashSet::new();
    fn visit_dep(
        path: &PathBuf,
        parsed: &HashMap<PathBuf, (Module, Vec<(PathBuf, ImportInfo)>)>,
        visited: &mut HashSet<PathBuf>,
        in_stack: &mut HashSet<PathBuf>,
        order: &mut Vec<PathBuf>,
    ) {
        if visited.contains(path) || in_stack.contains(path) {
            return;
        }
        in_stack.insert(path.clone());
        if let Some((_ast, imports)) = parsed.get(path) {
            for (dep_path, _) in imports {
                visit_dep(dep_path, parsed, visited, in_stack, order);
            }
        }
        in_stack.remove(path);
        if parsed.contains_key(path) {
            visited.insert(path.clone());
            order.push(path.clone());
        }
    }
    for (dep_path, _) in &entry_imports {
        visit_dep(dep_path, &parsed, &mut visited, &mut in_stack, &mut order);
    }

    let mut dep_analyzed: HashMap<PathBuf, Analyzed> = HashMap::new();
    for dep_path in &order {
        let Some((dep_ast, dep_imports)) = parsed.get(dep_path) else { continue };
        let mut import_types = HashMap::new();
        let mut import_param_names = nsl_semantic::ImportedParamNames::default();
        let mut import_effects = HashMap::new();
        for (sub_path, import_info) in dep_imports {
            let Some(sub) = dep_analyzed.get(sub_path) else { continue };
            match import_info {
                ImportInfo::From(from_import) => {
                    inject_import_types(&dep_ast.arena, from_import, &sub.exports, &mut import_types);
                }
                ImportInfo::Alias { alias, .. } => {
                    inject_alias_import(*alias, &sub.exports, &mut import_types);
                }
            }
            inject_import_param_names(&dep_ast.arena, import_info, &sub.param_names, &mut import_param_names);
            inject_import_effects(&dep_ast.arena, import_info, &sub.analysis.fn_effects, interner, &mut import_effects);
        }
        let analysis = nsl_semantic::analyze_with_full_import_context(
            dep_ast,
            interner,
            &import_types,
            &import_param_names,
            &import_effects,
            false,
            None,
        )
        .0;
        let exports = extract_exports(&dep_ast.arena, dep_ast.arena.stmts(dep_ast.stmts), &analysis.scopes, interner);
        let param_names = nsl_semantic::declared_param_names(dep_ast, interner);
        dep_analyzed.insert(dep_path.clone(), Analyzed { analysis, exports, param_names });
    }

    let mut import_types = HashMap::new();
    let mut import_param_names = nsl_semantic::ImportedParamNames::default();
    let mut import_effects = HashMap::new();
    for (dep_path, import_info) in &entry_imports {
        let Some(dep) = dep_analyzed.get(dep_path) else { continue };
        match import_info {
            ImportInfo::From(from_import) => {
                inject_import_types(&entry_ast.arena, from_import, &dep.exports, &mut import_types);
            }
            ImportInfo::Alias { alias, .. } => {
                inject_alias_import(*alias, &dep.exports, &mut import_types);
            }
        }
        inject_import_param_names(&entry_ast.arena, import_info, &dep.param_names, &mut import_param_names);
        inject_import_effects(&entry_ast.arena, import_info, &dep.analysis.fn_effects, interner, &mut import_effects);
    }

    (import_types, import_param_names, import_effects)
}

/// Propagate resolved `EffectSet`s for imported functions and model methods.
fn inject_import_effects(
    arena: &AstArena,
    import_info: &ImportInfo,
    dep_effects: &HashMap<String, nsl_semantic::effects::EffectSet>,
    interner: &Interner,
    out: &mut HashMap<String, nsl_semantic::effects::EffectSet>,
) {
    for (k, v) in dep_effects {
        out.insert(k.clone(), *v);
    }
    if let ImportInfo::From(from_import) = import_info
        && let ImportItems::Named(items) = &from_import.items
    {
        for item in arena.import_items(*items) {
            if let Some(alias) = item.alias
                && let Some(orig_name) = interner.resolve(item.name.0)
                && let Some(alias_name) = interner.resolve(alias.0)
                && let Some(&eff) = dep_effects.get(orig_name)
            {
                out.insert(alias_name.to_string(), eff);
            }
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
