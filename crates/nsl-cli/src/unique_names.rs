//! One meaning per top-level name in a program.
//!
//! The rest of the compiler looks functions, models, structs and enums up by
//! their bare name, across every module of the program at once. Two modules
//! that each define an `MLP` would then share one entry: a build error when
//! the two disagree about their parameters, and the wrong function or layout
//! without a word when they agree. So the loader renames before anything is
//! type-checked: every definition but one of a shared name becomes
//! `<module prefix>__<name>`, along with the references to it.
//!
//! - The program's own module (the entry) keeps all of its names.
//! - A function in another of the user's modules that has a builtin's name is
//!   renamed too, whether or not a second module has it: the compiler treats
//!   the bare name as the builtin.
//! - `from m import f as g` is carried out here, by writing `f` for `g`.
//! - An `@export` function keeps its C name: it is written into the
//!   decorator as `name=`.
//!
//! Local variables are left alone, and shadow a top-level name as they do in
//! the type checker.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use nsl_ast::block::TrainSection;
use nsl_ast::decl::{Decorator, ImportItems, ModelMember};
use nsl_ast::expr::{Arg, ExprKind, FStringPart, SubscriptKind};
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::StmtKind;
use nsl_ast::types::{DeviceExpr, TypeExprKind};
use nsl_ast::{
    AstArena, ExprId, Module, NodeId, ParamSlice, PatternId, Span, StmtId, StmtSlice,
    SubscriptId, Symbol, TypeExprId,
};
use nsl_errors::Diagnostic;
use nsl_lexer::Interner;
use nsl_semantic::Rewrite;
use nsl_semantic::scope::{ScopeId, ScopeMap};
use nsl_semantic::types::Type;

use crate::loader::ImportInfo;

pub(crate) type Parsed = HashMap<PathBuf, (Module, Vec<(PathBuf, ImportInfo)>)>;

/// What each module's names stand for, once made unique.
#[derive(Default)]
pub(crate) struct UniqueNames {
    /// Module -> (name as the module writes it -> unique name), for the names
    /// that changed.
    written: HashMap<PathBuf, HashMap<Symbol, Symbol>>,
}

impl UniqueNames {
    /// Put the names the author of `module` wrote back into a diagnostic
    /// about it.
    pub(crate) fn restore(&self, module: &Path, diag: &mut Diagnostic, interner: &Interner) {
        let Some(names) = self.written.get(module) else { return };
        let text = |s: &Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let mut names: Vec<(String, String)> = names.iter().map(|(w, u)| (text(w), text(u))).collect();
        // Longest first: one unique name can begin another.
        names.sort_by_key(|(_, unique)| std::cmp::Reverse(unique.len()));
        let restore = |text: &mut String| {
            for (written, unique) in &names {
                // A prefixed name is distinctive anywhere. The definition an
                // alias (`f as g`) stands for may be a plain word, so it is
                // replaced only where a message quotes it.
                if unique.contains("__") {
                    *text = text.replace(unique, written);
                } else {
                    for q in ['`', '\'', '"'] {
                        *text = text.replace(&format!("{q}{unique}{q}"), &format!("{q}{written}{q}"));
                    }
                }
            }
        };
        restore(&mut diag.message);
        diag.labels.iter_mut().for_each(|l| restore(&mut l.message));
        diag.notes.iter_mut().for_each(restore);
    }
}

/// Every unique name of the program and the name its definition was written
/// with, longest first: one unique name can begin another.
static DEFINED_AS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

/// Also restore `written` for `unique`, a copy made of that definition.
pub(crate) fn add_defined_as(unique: String, written: String) {
    let mut defined_as = DEFINED_AS.lock().unwrap_or_else(|e| e.into_inner());
    defined_as.push((unique, written));
    defined_as.sort_by_key(|(unique, _)| std::cmp::Reverse(unique.len()));
}

/// Put the names definitions were written with back into a message from a
/// later stage of the compiler, which knows nothing of modules.
// Only the `nsl` binary prints code-generation errors; the library shares
// this module with it.
#[allow(dead_code)]
pub(crate) fn restore_text(text: &str) -> String {
    let defined_as = DEFINED_AS.lock().unwrap_or_else(|e| e.into_inner());
    defined_as.iter().fold(text.to_string(), |text, (unique, written)| text.replace(unique, written))
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Function,
    Other,
}

/// The name a top-level statement defines for the program.
fn defined_name(arena: &AstArena, stmt_id: StmtId) -> Option<(Symbol, Kind)> {
    match *arena.stmt_kind(stmt_id) {
        StmtKind::FnDef(d) => Some((d.name, Kind::Function)),
        StmtKind::ModelDef(d) => Some((d.name, Kind::Other)),
        StmtKind::StructDef(d) => Some((d.name, Kind::Other)),
        StmtKind::EnumDef(d) => Some((d.name, Kind::Other)),
        StmtKind::KernelDef(d) => Some((d.name, Kind::Other)),
        StmtKind::Decorated { stmt, .. } => defined_name(arena, stmt),
        _ => None,
    }
}

/// Rename in place until every top-level name of the program has one
/// definition. `dep_order` lists dependencies first and the entry last;
/// `prefix` and `is_stdlib` describe a module by its path.
pub(crate) fn make_unique(
    dep_order: &[PathBuf],
    parsed: &mut Parsed,
    interner: &mut Interner,
    prefix: impl Fn(&Path) -> String,
    is_stdlib: impl Fn(&Path) -> bool,
) -> UniqueNames {
    if dep_order.len() < 2 {
        return UniqueNames::default();
    }
    let entry = dep_order.len() - 1;
    let mut scopes = ScopeMap::new();
    nsl_semantic::builtins::register_builtins(&mut scopes, interner);
    let is_builtin = |s: Symbol| scopes.lookup(ScopeId::ROOT, s).is_some();

    // Who defines what, best claim to the bare name first. A standard library
    // function outranks the user's other modules because source AD knows
    // some of them (`cross_entropy`) by name.
    let mut owners: HashMap<Symbol, Vec<(u8, usize)>> = HashMap::new();
    let mut renamed: HashMap<(usize, Symbol), Symbol> = HashMap::new();
    let mut must_rename: Vec<(usize, Symbol)> = Vec::new();
    let mut defines: Vec<HashSet<Symbol>> = Vec::new();
    for (i, path) in dep_order.iter().enumerate() {
        let stdlib = is_stdlib(path);
        let mut own = HashSet::new();
        let arena = &parsed[path].0.arena;
        for (name, kind) in arena
            .stmts(parsed[path].0.stmts)
            .iter()
            .filter_map(|&s| defined_name(arena, s))
        {
            if !own.insert(name) {
                continue;
            }
            let rank = match (i == entry, stdlib, kind) {
                (true, _, _) => 0,
                (_, true, Kind::Function) => 1,
                (_, false, _) => 2,
                (_, true, Kind::Other) => 3,
            };
            owners.entry(name).or_default().push((rank, i));
            if rank == 2 && kind == Kind::Function && is_builtin(name) {
                must_rename.push((i, name));
            }
        }
        defines.push(own);
    }
    for (name, claims) in &mut owners {
        claims.sort_unstable();
        must_rename.extend(claims[1..].iter().map(|(_, i)| (*i, *name)));
    }

    // Where an imported name is defined, through modules that only pass it
    // on. The last import of a name wins, as in the type checker.
    let index: HashMap<&PathBuf, usize> = dep_order.iter().zip(0..).collect();
    let find = |parsed: &Parsed, module: usize, name: Symbol| -> Option<(usize, Symbol)> {
        fn go(
            parsed: &Parsed,
            order: &[PathBuf],
            index: &HashMap<&PathBuf, usize>,
            defines: &[HashSet<Symbol>],
            module: usize,
            name: Symbol,
        ) -> Option<(usize, Symbol)> {
            if defines[module].contains(&name) {
                return Some((module, name));
            }
            parsed[&order[module]].1.iter().rev().find_map(|(dep, info)| {
                let ImportInfo::From(import) = info else { return None };
                let source = match &import.items {
                    ImportItems::Named(items) => {
                        parsed[&order[module]]
                            .0
                            .arena
                            .import_items(*items)
                            .iter()
                            .rev()
                            .find(|i| i.alias.unwrap_or(i.name) == name)?
                            .name
                    }
                    ImportItems::Glob => name,
                    ImportItems::Module => return None,
                };
                go(parsed, order, index, defines, *index.get(dep)?, source)
            })
        }
        go(parsed, dep_order, &index, &defines, module, name)
    };

    // Writing `f` for the alias `g` must not run into another `f` the
    // importing module can see: a local variable, or a builtin.
    for path in dep_order {
        let aliased: Vec<(usize, Symbol)> = parsed[path]
            .1
            .iter()
            .filter_map(|(dep, info)| match info {
                ImportInfo::From(import) => Some((dep, &import.items)),
                ImportInfo::Alias { .. } => None,
            })
            .filter_map(|(dep, items)| match items {
                ImportItems::Named(items) => {
                    Some((dep, parsed[path].0.arena.import_items(*items).to_vec()))
                }
                _ => None,
            })
            .flat_map(|(dep, items)| items.into_iter().map(move |item| (dep, item)))
            .filter(|(_, item)| item.alias.is_some_and(|a| a != item.name))
            .filter_map(|(dep, item)| find(parsed, *index.get(dep)?, item.name))
            .collect();
        if aliased.is_empty() {
            continue;
        }
        let mut locals = Renamer::default();
        let mod_ref = &mut parsed.get_mut(path).unwrap().0;
        locals.block(&mut mod_ref.arena, mod_ref.stmts);
        must_rename.extend(aliased.into_iter().filter(|(_, f)| locals.bound.contains(f) || is_builtin(*f)));
    }

    // In program order, so that a build is reproducible.
    must_rename.sort_unstable_by_key(|(i, s)| (*i, interner.resolve(s.0).unwrap_or("").to_string()));
    must_rename.dedup();
    for (i, name) in must_rename {
        let prefix: String = prefix(&dep_order[i])
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let mut text = format!("{prefix}__{}", interner.resolve(name.0).unwrap_or(""));
        let unique = loop {
            let unique = Symbol(interner.get_or_intern(&text));
            if owners.insert(unique, Vec::new()).is_none() {
                break unique;
            }
            text.push('_');
        };
        renamed.insert((i, name), unique);
    }
    let text = |s: &Symbol| interner.resolve(s.0).unwrap_or("").to_string();
    let mut defined_as: Vec<(String, String)> = renamed.iter().map(|((_, w), u)| (text(u), text(w))).collect();
    defined_as.sort_by_key(|(unique, _)| std::cmp::Reverse(unique.len()));
    *DEFINED_AS.lock().unwrap_or_else(|e| e.into_inner()) = defined_as;

    // What each module calls the definitions it can see. Every map is worked
    // out before any import statement is rewritten.
    let unique = |at: (usize, Symbol)| *renamed.get(&at).unwrap_or(&at.1);
    let mut result = UniqueNames::default();
    let mut renamers: Vec<Renamer> = Vec::new();
    for (i, path) in dep_order.iter().enumerate() {
        let mut r = Renamer::default();
        for (dep, info) in &parsed[path].1 {
            let Some(&dep) = index.get(dep) else { continue };
            match info {
                ImportInfo::From(import) => {
                    let visible: Vec<(Symbol, Symbol)> = match import.items {
                        ImportItems::Named(items) => parsed[path]
                            .0
                            .arena
                            .import_items(items)
                            .iter()
                            .map(|item| (item.alias.unwrap_or(item.name), item.name))
                            .collect(),
                        ImportItems::Glob => defines[dep].iter().map(|n| (*n, *n)).collect(),
                        ImportItems::Module => Vec::new(),
                    };
                    for (written, source) in visible {
                        if let Some(at) = find(parsed, dep, source) {
                            r.names.insert(written, unique(at));
                        }
                    }
                }
                ImportInfo::Alias { alias, .. } => {
                    r.modules.insert(*alias, defines[dep].iter().map(|n| (*n, unique((dep, *n)))).collect());
                }
            }
        }
        r.names.extend(defines[i].iter().map(|n| (*n, unique((i, *n)))));
        r.names.retain(|written, unique| written != unique);
        for members in r.modules.values_mut() {
            members.retain(|written, unique| written != unique);
        }
        r.modules.retain(|_, members| !members.is_empty());
        renamers.push(r);
    }
    let sources: Vec<Vec<HashMap<Symbol, Symbol>>> = dep_order
        .iter()
        .map(|path| {
            parsed[path]
                .1
                .iter()
                .map(|(dep, info)| {
                    let (ImportInfo::From(import), Some(&dep)) = (info, index.get(dep)) else {
                        return HashMap::new();
                    };
                    let ImportItems::Named(items) = import.items else { return HashMap::new() };
                    parsed[path]
                        .0
                        .arena
                        .import_items(items)
                        .iter()
                        .filter_map(|item| Some((item.name, unique(find(parsed, dep, item.name)?))))
                        .collect()
                })
                .collect()
        })
        .collect();

    let export = [Symbol(interner.get_or_intern("export")), Symbol(interner.get_or_intern("name"))];
    for ((path, mut r), sources) in dep_order.iter().zip(renamers).zip(sources) {
        let (module, imports) = parsed.get_mut(path).unwrap();
        for ((_, info), sources) in imports.iter_mut().zip(&sources) {
            if let ImportInfo::From(import) = info {
                rename_items(&mut module.arena, &mut import.items, sources);
            }
        }
        // `imports` holds one entry per import statement, in order.
        let stmt_ids: Vec<StmtId> = module
            .arena
            .stmts(module.stmts)
            .iter()
            .copied()
            .filter(|&stmt_id| match *module.arena.stmt_kind(stmt_id) {
                StmtKind::FromImport(_) => true,
                StmtKind::Import(import) => {
                    import.alias.is_some() || !matches!(import.items, ImportItems::Module)
                }
                _ => false,
            })
            .collect();
        for (stmt_id, sources) in stmt_ids.into_iter().zip(&sources) {
            match *module.arena.stmt_kind(stmt_id) {
                StmtKind::FromImport(mut imp) => {
                    rename_items(&mut module.arena, &mut imp.items, sources);
                    *module.arena.stmt_kind_mut(stmt_id) = StmtKind::FromImport(imp);
                }
                StmtKind::Import(mut imp) => {
                    rename_items(&mut module.arena, &mut imp.items, sources);
                    *module.arena.stmt_kind_mut(stmt_id) = StmtKind::Import(imp);
                }
                _ => {}
            }
        }
        if r.names.is_empty() && r.modules.is_empty() {
            continue;
        }
        let all_stmts = module.arena.stmts(module.stmts).to_vec();
        for stmt_id in all_stmts {
            r.rename_definition(&mut module.arena, stmt_id, export, interner);
        }
        r.block(&mut module.arena, module.stmts);
        result.written.insert(path.clone(), r.names);
    }
    result
}

/// Import the unique name under itself; the body no longer uses the alias.
fn rename_items(arena: &mut AstArena, items: &mut ImportItems, sources: &HashMap<Symbol, Symbol>) {
    if let ImportItems::Named(slice) = items {
        let mut vec = arena.import_items(*slice).to_vec();
        let mut changed = false;
        for item in &mut vec {
            if let Some(unique) = sources.get(&item.name) {
                item.name = *unique;
                item.alias = None;
                changed = true;
            }
        }
        if changed {
            *slice = arena.alloc_import_items(vec);
        }
    }
}

/// Rewrites the references of one module.
///
/// The matches name every node kind, so a new one does not compile until it
/// is decided here.
#[derive(Default)]
struct Renamer {
    names: HashMap<Symbol, Symbol>,
    /// `import m as alias`: the members of `m` that were renamed.
    modules: HashMap<Symbol, HashMap<Symbol, Symbol>>,
    scopes: Vec<HashSet<Symbol>>,
    /// Every name bound anywhere in the module.
    bound: HashSet<Symbol>,
    /// Expressions that name a function (`f`, `alias.f`), each with the
    /// function it is to name instead.
    retarget: HashMap<NodeId, Symbol>,
    /// Expressions the checker asked to have written out, with `forward` and
    /// the text of each [`Rewrite::DictKey`].
    rewrites: HashMap<NodeId, Rewrite>,
    forward: Option<Symbol>,
    keys: HashMap<Symbol, String>,
    /// Every name referred to that no local binding hides, `alias.f` as `f`.
    used: HashSet<Symbol>,
}

/// Make the expression at each id of `retarget` name the function given.
pub(crate) fn retarget_calls(
    arena: &mut AstArena,
    stmts: StmtSlice,
    retarget: HashMap<NodeId, Symbol>,
) {
    Renamer { retarget, ..Renamer::default() }.block(arena, stmts);
}

/// Write out what the checker asked for in `analysis` (see
/// [`nsl_semantic::Rewrite`]). True if anything was written out, in which case
/// the module is to be checked again. Only then: a request for an expression
/// this walk does not reach must not check the module for ever.
pub(crate) fn apply_rewrites(
    arena: &mut AstArena,
    stmts: StmtSlice,
    analysis: &nsl_semantic::AnalysisResult,
    class_values: &HashSet<Symbol>,
    interner: &mut Interner,
) -> bool {
    let may_be_class = |callee: &NodeId| {
        matches!(analysis.type_map.get(callee).map(Type::strip_borrow),
            Some(Type::Model { name, .. }) if class_values.contains(name))
    };
    let mut rewrites = analysis.rewrites.clone();
    rewrites.retain(|callee, rewrite| *rewrite != Rewrite::CallForward || !may_be_class(callee));
    if rewrites.is_empty() {
        return false;
    }
    let asked = rewrites.len();
    let forward = Some(Symbol(interner.get_or_intern("forward")));
    let keys = rewrites
        .values()
        .filter_map(|rewrite| match rewrite {
            Rewrite::DictKey(key) => Some((*key, interner.resolve(key.0)?.to_string())),
            _ => None,
        })
        .collect();
    let mut walk = Renamer { rewrites, forward, keys, ..Renamer::default() };
    walk.block(arena, stmts);
    walk.rewrites.len() < asked
}

/// `expr` without the parentheses around it.
fn unwrapped(arena: &AstArena, mut expr: ExprId) -> ExprId {
    while let ExprKind::Paren(inner) = *arena.expr_kind(expr) {
        expr = inner;
    }
    expr
}

/// The call a pipe stands for (see [`Rewrite::PipeCall`]).
fn pipe_call(arena: &mut AstArena, pipe: ExprKind) -> ExprKind {
    let ExprKind::Pipe { left, right } = pipe else { return pipe };
    let first = Arg { name: None, span: arena.expr_span(left), value: left };
    match *arena.expr_kind(right) {
        ExprKind::Call { callee, args } => {
            let mut new_args = arena.args(args).to_vec();
            new_args.insert(0, first);
            let new_slice = arena.alloc_args(new_args);
            ExprKind::Call { callee, args: new_slice }
        }
        _ => {
            let new_slice = arena.alloc_args([first]);
            ExprKind::Call { callee: right, args: new_slice }
        }
    }
}

/// `object["key"]` for the access `object.key` (see [`Rewrite::DictKey`]).
fn dict_key(arena: &mut AstArena, access: ExprKind, key: Option<&String>, span: Span) -> ExprKind {
    match (access, key) {
        (ExprKind::MemberAccess { object, .. }, Some(key)) => {
            let str_id = arena.intern_str(key);
            let key_expr = arena.alloc_expr(ExprKind::StringLiteral(str_id), span);
            let sub = arena.alloc_subscript(SubscriptKind::Index(key_expr));
            ExprKind::Subscript { object, index: sub }
        }
        (other, _) => other,
    }
}

/// Add to `used` the names `stmt` refers to. `aliases` are the module aliases
/// of its module.
pub(crate) fn names_used(
    arena: &mut AstArena,
    stmt: StmtId,
    aliases: &[Symbol],
    used: &mut HashSet<Symbol>,
) {
    let modules = aliases.iter().map(|a| (*a, HashMap::new())).collect();
    let mut walker = Renamer { modules, ..Renamer::default() };
    walker.stmt(arena, stmt);
    used.extend(walker.used);
}

impl Renamer {
    fn is_local(&self, name: Symbol) -> bool {
        self.scopes.iter().any(|s| s.contains(&name))
    }

    fn bind(&mut self, name: Symbol) {
        self.bound.insert(name);
        if self.scopes.is_empty() {
            self.scopes.push(HashSet::new());
        }
        self.scopes.last_mut().unwrap().insert(name);
    }

    fn scoped(&mut self, f: impl FnOnce(&mut Self)) {
        if self.scopes.is_empty() {
            self.scopes.push(HashSet::new());
        }
        self.scopes.push(HashSet::new());
        f(self);
        self.scopes.pop();
    }

    /// `export` is the symbols `export` and `name`. Returns `Some((written, unique))`
    /// if an enclosing `@export` decorator on a renamed `FnDef` should gain `name="..."`.
    fn rename_definition(
        &self,
        arena: &mut AstArena,
        stmt_id: StmtId,
        export: [Symbol; 2],
        interner: &Interner,
    ) -> Option<Symbol> {
        match *arena.stmt_kind(stmt_id) {
            StmtKind::FnDef(mut d) => {
                let written = d.name;
                self.type_name(&mut d.name);
                if d.name != written {
                    *arena.stmt_kind_mut(stmt_id) = StmtKind::FnDef(d);
                    return Some(written);
                }
                None
            }
            StmtKind::ModelDef(mut d) => {
                let written = d.name;
                self.type_name(&mut d.name);
                if d.name != written {
                    *arena.stmt_kind_mut(stmt_id) = StmtKind::ModelDef(d);
                }
                None
            }
            StmtKind::StructDef(mut d) => {
                let written = d.name;
                self.type_name(&mut d.name);
                if d.name != written {
                    *arena.stmt_kind_mut(stmt_id) = StmtKind::StructDef(d);
                }
                None
            }
            StmtKind::EnumDef(mut d) => {
                let written = d.name;
                self.type_name(&mut d.name);
                if d.name != written {
                    *arena.stmt_kind_mut(stmt_id) = StmtKind::EnumDef(d);
                }
                None
            }
            StmtKind::KernelDef(mut d) => {
                let written = d.name;
                self.type_name(&mut d.name);
                if d.name != written {
                    *arena.stmt_kind_mut(stmt_id) = StmtKind::KernelDef(d);
                }
                None
            }
            StmtKind::Decorated { decorators, stmt } => {
                let written = self.rename_definition(arena, stmt, export, interner)?;
                let mut decos: Vec<Decorator> = arena.decorators(decorators).to_vec();
                let mut changed = false;
                for decorator in &mut decos {
                    if arena.symbols(decorator.name) == [export[0]] {
                        let mut args_vec = decorator
                            .args
                            .map(|a| arena.args(a).to_vec())
                            .unwrap_or_default();
                        if !args_vec.iter().any(|a| a.name == Some(export[1])) {
                            let str_id = arena.intern_str(interner.resolve(written.0).unwrap_or(""));
                            let value = arena.alloc_expr(ExprKind::StringLiteral(str_id), decorator.span);
                            args_vec.push(Arg { name: Some(export[1]), value, span: decorator.span });
                            decorator.args = Some(arena.alloc_args(args_vec));
                            changed = true;
                        }
                    }
                }
                if changed {
                    let new_decos = arena.alloc_decorators(decos);
                    *arena.stmt_kind_mut(stmt_id) = StmtKind::Decorated { decorators: new_decos, stmt };
                }
                Some(written)
            }
            _ => None,
        }
    }

    /// A name in type position. Variables do not shadow types.
    fn type_name(&self, name: &mut Symbol) {
        if let Some(unique) = self.names.get(name) {
            *name = *unique;
        }
    }

    fn block(&mut self, arena: &mut AstArena, stmts: StmtSlice) {
        let ids = arena.stmts(stmts).to_vec();
        for stmt in ids {
            self.stmt(arena, stmt);
        }
    }

    fn scoped_block(&mut self, arena: &mut AstArena, stmts: StmtSlice) {
        self.scoped(|r| r.block(arena, stmts));
    }

    /// Types and defaults belong to the scope around the function.
    fn signature(&mut self, arena: &mut AstArena, params: ParamSlice) {
        let ps = arena.params(params).to_vec();
        for param in ps {
            self.opt_type(arena, param.type_ann);
            self.opt_expr(arena, param.default);
        }
    }

    fn bind_params(&mut self, arena: &AstArena, params: ParamSlice) {
        for param in arena.params(params) {
            self.bind(param.name);
        }
    }

    fn callable(
        &mut self,
        arena: &mut AstArena,
        params: ParamSlice,
        ret: Option<TypeExprId>,
        body: StmtSlice,
    ) {
        self.signature(arena, params);
        self.opt_type(arena, ret);
        self.scoped(|r| {
            r.bind_params(arena, params);
            r.block(arena, body);
        });
    }

    fn function(&mut self, arena: &mut AstArena, f: nsl_ast::decl::FnDef) {
        self.callable(arena, f.params, f.return_type, f.body.stmts);
    }

    fn stmt(&mut self, arena: &mut AstArena, stmt_id: StmtId) {
        match *arena.stmt_kind(stmt_id) {
            StmtKind::VarDecl { pattern, type_ann, value, .. } => {
                self.opt_type(arena, type_ann);
                self.opt_expr(arena, value);
                self.pattern(arena, pattern);
            }
            StmtKind::FnDef(f) => {
                // A function inside a function is a local name.
                if self.scopes.len() > 1 {
                    self.bind(f.name);
                }
                self.function(arena, f);
            }
            StmtKind::ModelDef(m) => {
                self.signature(arena, m.params);
                self.scoped(|r| {
                    r.bind_params(arena, m.params);
                    let members = arena.model_members(m.members).to_vec();
                    for member in members {
                        if let ModelMember::LayerDecl { type_ann, init, .. } = member {
                            r.type_expr(arena, type_ann);
                            r.opt_expr(arena, init);
                        }
                    }
                });
                let fields: Vec<Symbol> = arena
                    .model_members(m.members)
                    .iter()
                    .filter_map(|member| match member {
                        ModelMember::LayerDecl { name, .. } => Some(*name),
                        ModelMember::Method(..) => None,
                    })
                    .collect();
                self.scoped(|r| {
                    fields.iter().for_each(|f| r.bind(*f));
                    let members = arena.model_members(m.members).to_vec();
                    for member in members {
                        if let ModelMember::Method(f, _) = member {
                            r.function(arena, f);
                        }
                    }
                });
            }
            StmtKind::StructDef(s) => {
                let fields = arena.struct_fields(s.fields).to_vec();
                for field in fields {
                    self.type_expr(arena, field.type_ann);
                    self.opt_expr(arena, field.default);
                }
            }
            StmtKind::EnumDef(e) => {
                let variants = arena.enum_variants(e.variants).to_vec();
                for variant in variants {
                    let tys = arena.types(variant.fields).to_vec();
                    for t in tys {
                        self.type_expr(arena, t);
                    }
                    self.opt_expr(arena, variant.value);
                }
            }
            StmtKind::If { condition, then_block, elif_clauses, else_block } => {
                self.expr(arena, condition);
                self.scoped_block(arena, then_block.stmts);
                let elifs = arena.elifs(elif_clauses).to_vec();
                for (cond, block) in elifs {
                    self.expr(arena, cond);
                    self.scoped_block(arena, block.stmts);
                }
                if let Some(block) = else_block {
                    self.scoped_block(arena, block.stmts);
                }
            }
            StmtKind::For { pattern, iterable, body } => {
                self.expr(arena, iterable);
                self.scoped(|r| {
                    r.pattern(arena, pattern);
                    r.block(arena, body.stmts);
                });
            }
            StmtKind::While { condition, body } => {
                self.expr(arena, condition);
                self.scoped_block(arena, body.stmts);
            }
            StmtKind::WhileLet { pattern, expr, body } => {
                self.expr(arena, expr);
                self.scoped(|r| {
                    r.pattern(arena, pattern);
                    r.block(arena, body.stmts);
                });
            }
            StmtKind::Match { subject, arms } => {
                self.expr(arena, subject);
                let arms_vec = arena.match_arms(arms).to_vec();
                for arm in arms_vec {
                    self.scoped(|r| {
                        r.pattern(arena, arm.pattern);
                        r.opt_expr(arena, arm.guard);
                        r.block(arena, arm.body.stmts);
                    });
                }
            }
            StmtKind::Return(value) => self.opt_expr(arena, value),
            StmtKind::Assign { target, value, .. } => {
                self.expr(arena, target);
                self.expr(arena, value);
            }
            StmtKind::Expr(e) => self.expr(arena, e),
            StmtKind::Decorated { decorators, stmt } => {
                let decos = arena.decorators(decorators).to_vec();
                for decorator in decos {
                    if let Some(args) = decorator.args {
                        self.args(arena, args);
                    }
                }
                self.stmt(arena, stmt);
            }
            StmtKind::TrainBlock(t) => {
                self.args(arena, t.config);
                self.train_sections(arena, t.sections);
            }
            StmtKind::DistillBlock(d) => {
                self.args(arena, d.config);
                self.train_sections(arena, d.sections);
                self.args(arena, d.loss);
            }
            StmtKind::GradBlock(g) => {
                self.expr(arena, g.targets);
                self.scoped_block(arena, g.body.stmts);
                if let Some(outputs) = g.outputs {
                    self.pattern(arena, outputs);
                }
            }
            StmtKind::QuantBlock(q) => self.bind(q.name),
            StmtKind::KernelDef(k) => self.callable(arena, k.params, k.return_type, k.body.stmts),
            StmtKind::DatasetDef(d) => {
                self.expr(arena, d.source);
                let kvs = arena.kvs(d.body).to_vec();
                for entry in kvs {
                    self.expr(arena, entry.value);
                }
            }
            StmtKind::DatatypeDef(d) => {
                let methods = arena.datatype_methods(d.methods).to_vec();
                for m in methods {
                    self.callable(arena, m.params, m.return_type, m.body);
                }
            }
            StmtKind::ServeBlock(s) => {
                let cfgs = arena.serve_configs(s.config).to_vec();
                for entry in cfgs {
                    self.opt_type(arena, entry.type_ann);
                    self.expr(arena, entry.value);
                }
                let sbs = arena.serve_sub_blocks(s.sub_blocks).to_vec();
                for sb in sbs {
                    let entries = arena.serve_configs(sb.entries).to_vec();
                    for entry in entries {
                        self.opt_type(arena, entry.type_ann);
                        self.expr(arena, entry.value);
                    }
                }
                let eps = arena.endpoints(s.endpoints).to_vec();
                for e in eps {
                    self.callable(arena, e.params, e.return_type, e.body.stmts);
                }
            }
            StmtKind::Fail(expr) => self.expr(arena, expr),
            StmtKind::Provide { providers, body } => {
                let provs = arena.providers(providers).to_vec();
                for p in provs {
                    let args = arena.args(p.args).to_vec();
                    for a in args {
                        self.expr(arena, a.value);
                    }
                }
                self.block(arena, body.stmts);
            }
            StmtKind::WithGrad { body, .. } => {
                self.block(arena, body.stmts);
            }
            StmtKind::Break | StmtKind::Continue | StmtKind::Import(_) | StmtKind::FromImport(_) => {}
        }
    }

    fn train_sections(&mut self, arena: &mut AstArena, sections: nsl_ast::TrainSectionSlice) {
        let secs = arena.train_sections(sections).to_vec();
        for section in secs {
            match section {
                TrainSection::Data(stmts) => {
                    let ids = arena.stmts(stmts).to_vec();
                    for stmt in ids {
                        match *arena.stmt_kind(stmt) {
                            StmtKind::Assign { value, .. } => self.expr(arena, value),
                            _ => self.stmt(arena, stmt),
                        }
                    }
                }
                TrainSection::Optimizer(e) | TrainSection::Scheduler(e) | TrainSection::Distribute(e) => {
                    match *arena.expr_kind(e) {
                        ExprKind::Call { args, .. } => self.args(arena, args),
                        _ => self.expr(arena, e),
                    }
                }
                TrainSection::Step { param, body } | TrainSection::Eval { param, body } => {
                    self.scoped(|r| {
                        r.bind(param);
                        r.block(arena, body.stmts);
                    });
                }
                TrainSection::Callbacks(callbacks) => {
                    let cbs = arena.callbacks(callbacks).to_vec();
                    for c in cbs {
                        self.callable(arena, c.params, None, c.body.stmts);
                    }
                }
                TrainSection::Stmt(stmt) => self.stmt(arena, stmt),
            }
        }
    }

    fn pattern(&mut self, arena: &mut AstArena, pid: PatternId) {
        match *arena.pattern_kind(pid) {
            PatternKind::Ident(name) | PatternKind::Rest(Some(name)) => self.bind(name),
            PatternKind::Literal(e) => self.expr(arena, e),
            PatternKind::Tuple(ps) | PatternKind::List(ps) | PatternKind::Or(ps) => {
                let ids = arena.patterns(ps).to_vec();
                for p in ids {
                    self.pattern(arena, p);
                }
            }
            PatternKind::Constructor { path, args } => {
                let mut syms = arena.symbols(path).to_vec();
                let mut changed = false;
                match syms.as_mut_slice() {
                    [module, name, ..] if self.modules.contains_key(module) => {
                        if let Some(&unique) = self.modules[module].get(name) {
                            *name = unique;
                            changed = true;
                        }
                    }
                    [name, ..] => {
                        let old = *name;
                        self.type_name(name);
                        changed = *name != old;
                    }
                    [] => {}
                }
                if changed {
                    let new_path = arena.alloc_symbols(syms);
                    *arena.pattern_kind_mut(pid) = PatternKind::Constructor { path: new_path, args };
                }
                let arg_ids = arena.patterns(args).to_vec();
                for p in arg_ids {
                    self.pattern(arena, p);
                }
            }
            PatternKind::Wildcard | PatternKind::Rest(None) => {}
        }
    }

    fn args(&mut self, arena: &mut AstArena, args: nsl_ast::ArgSlice) {
        let vec = arena.args(args).to_vec();
        for arg in vec {
            self.expr(arena, arg.value);
        }
    }

    fn opt_expr(&mut self, arena: &mut AstArena, e: Option<ExprId>) {
        if let Some(e) = e {
            self.expr(arena, e);
        }
    }

    fn expr(&mut self, arena: &mut AstArena, eid: ExprId) {
        let node_id = arena.expr_id(eid);
        if let Some(&function) = self.retarget.get(&node_id) {
            match *arena.expr_kind(eid) {
                ExprKind::Ident(_) => {
                    *arena.expr_kind_mut(eid) = ExprKind::Ident(function);
                }
                ExprKind::MemberAccess { object, .. } => {
                    *arena.expr_kind_mut(eid) = ExprKind::MemberAccess { object, member: function };
                }
                _ => {}
            }
        }
        let asked = self.rewrites.remove(&node_id);
        match *arena.expr_kind(eid) {
            ExprKind::Ident(mut name) => {
                if !self.is_local(name) {
                    let old = name;
                    self.type_name(&mut name);
                    if name != old {
                        *arena.expr_kind_mut(eid) = ExprKind::Ident(name);
                    }
                    self.used.insert(name);
                }
            }
            ExprKind::MemberAccess { object, mut member } => {
                if let ExprKind::Ident(module) = *arena.expr_kind(object)
                    && !self.is_local(module)
                    && let Some(members) = self.modules.get(&module)
                {
                    if let Some(&unique) = members.get(&member) {
                        member = unique;
                        *arena.expr_kind_mut(eid) = ExprKind::MemberAccess { object, member };
                    }
                    self.used.insert(member);
                } else {
                    self.expr(arena, object);
                }
            }
            ExprKind::FString(parts) => {
                let vec = arena.fstring_parts(parts).to_vec();
                for part in vec {
                    match part {
                        FStringPart::Text(_) | FStringPart::Spec(_) => {}
                        FStringPart::Expr(e) => self.expr(arena, e),
                    }
                }
            }
            ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
                let vec = arena.exprs(items).to_vec();
                for e in vec {
                    self.expr(arena, e);
                }
            }
            ExprKind::DictLiteral(entries) => {
                let vec = arena.pair_exprs(entries).to_vec();
                for (key, value) in vec {
                    self.expr(arena, key);
                    self.expr(arena, value);
                }
            }
            ExprKind::BinaryOp { left, right, .. } | ExprKind::Pipe { left, right } => {
                self.expr(arena, left);
                self.expr(arena, right);
            }
            ExprKind::UnaryOp { operand: e, .. } | ExprKind::Paren(e) => self.expr(arena, e),
            ExprKind::Subscript { object, index } => {
                self.expr(arena, object);
                self.subscript(arena, index);
            }
            ExprKind::Call { callee, args } => {
                self.expr(arena, callee);
                self.args(arena, args);
            }
            ExprKind::Lambda { params, body } => {
                let lps = arena.lambda_params(params).to_vec();
                for p in &lps {
                    self.opt_type(arena, p.type_ann);
                }
                self.scoped(|r| {
                    lps.iter().for_each(|p| r.bind(p.name));
                    r.expr(arena, body);
                });
            }
            ExprKind::BlockExpr(block) => self.scoped_block(arena, block.stmts),
            ExprKind::ListComp { element, generators } => {
                let gens = arena.comp_gens(generators).to_vec();
                self.scoped(|r| {
                    for g in gens {
                        r.expr(arena, g.iterable);
                        r.pattern(arena, g.pattern);
                        let conds = arena.exprs(g.conditions).to_vec();
                        for e in conds {
                            r.expr(arena, e);
                        }
                    }
                    r.expr(arena, element);
                });
            }
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.expr(arena, condition);
                self.expr(arena, then_expr);
                self.expr(arena, else_expr);
            }
            ExprKind::Range { start, end, .. } => {
                for e in [start, end].into_iter().flatten() {
                    self.expr(arena, e);
                }
            }
            ExprKind::TryPropagate(inner) => self.expr(arena, inner),
            ExprKind::Catch { expr: inner, arms } => {
                self.expr(arena, inner);
                let arms = arena.catch_arms(arms).to_vec();
                for arm in arms {
                    self.pattern(arena, arm.pattern);
                    self.expr(arena, arm.body);
                }
            }
            ExprKind::Coalesce { lhs, rhs } => {
                self.expr(arena, lhs);
                self.expr(arena, rhs);
            }
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::StringLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::SelfRef
            | ExprKind::Error => {}
        }
        if let Some(rewrite) = asked {
            let span = arena.expr_span(eid);
            let inner_kind = *arena.expr_kind(eid);
            let new_kind = match (rewrite, self.forward) {
                (Rewrite::CallForward, Some(member)) => {
                    let inner_id = arena.alloc_expr(inner_kind, span);
                    let obj = unwrapped(arena, inner_id);
                    ExprKind::MemberAccess { object: obj, member }
                }
                (Rewrite::CallForward, None) => inner_kind,
                (Rewrite::ListOfOne, _) => {
                    let inner_id = arena.alloc_expr(inner_kind, span);
                    let slice = arena.alloc_exprs([inner_id]);
                    ExprKind::ListLiteral(slice)
                }
                (Rewrite::PipeCall, _) => pipe_call(arena, inner_kind),
                (Rewrite::CallValue, _) => {
                    let inner_id = arena.alloc_expr(inner_kind, span);
                    ExprKind::Paren(inner_id)
                }
                (Rewrite::DictKey(key), _) => dict_key(arena, inner_kind, self.keys.get(&key), span),
            };
            *arena.expr_kind_mut(eid) = new_kind;
        }
    }

    fn subscript(&mut self, arena: &mut AstArena, sub_id: SubscriptId) {
        match *arena.subscript(sub_id) {
            SubscriptKind::Index(e) => self.expr(arena, e),
            SubscriptKind::Slice { lower, upper, step } => {
                for e in [lower, upper, step] {
                    self.opt_expr(arena, e);
                }
            }
            SubscriptKind::MultiDim(parts) => {
                let ps = arena.subscript_slice(parts).to_vec();
                for p in ps {
                    self.subscript(arena, p);
                }
            }
        }
    }

    fn opt_type(&mut self, arena: &mut AstArena, t: Option<TypeExprId>) {
        if let Some(t) = t {
            self.type_expr(arena, t);
        }
    }

    fn type_expr(&mut self, arena: &mut AstArena, tid: TypeExprId) {
        match *arena.type_kind(tid) {
            TypeExprKind::Named(mut name) => {
                let old = name;
                self.type_name(&mut name);
                if name != old {
                    *arena.type_kind_mut(tid) = TypeExprKind::Named(name);
                }
            }
            TypeExprKind::Generic { mut name, args } => {
                let old = name;
                self.type_name(&mut name);
                if name != old {
                    *arena.type_kind_mut(tid) = TypeExprKind::Generic { name, args };
                }
                let tys = arena.types(args).to_vec();
                for t in tys {
                    self.type_expr(arena, t);
                }
            }
            TypeExprKind::Tensor { device, .. } => {
                if let Some(DeviceExpr::Cuda(Some(e)) | DeviceExpr::Rocm(Some(e))) = device {
                    self.expr(arena, e);
                }
            }
            TypeExprKind::Function { params, ret } => {
                let ps = arena.types(params).to_vec();
                for t in ps {
                    self.type_expr(arena, t);
                }
                self.type_expr(arena, ret);
            }
            TypeExprKind::Tuple(items) => {
                let ts = arena.types(items).to_vec();
                for t in ts {
                    self.type_expr(arena, t);
                }
            }
            TypeExprKind::FixedArray { element_type: t, .. } | TypeExprKind::Borrow(t) => {
                self.type_expr(arena, t);
            }
            TypeExprKind::Wildcard => {}
        }
    }
}
