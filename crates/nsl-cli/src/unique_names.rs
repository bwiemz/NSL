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
use nsl_ast::decl::{Decorator, FnDef, ImportItems, ModelMember, Param};
use nsl_ast::expr::{Arg, Expr, ExprKind, FStringPart, SubscriptKind};
use nsl_ast::pattern::{Pattern, PatternKind};
use nsl_ast::stmt::{Block, Stmt, StmtKind};
use nsl_ast::types::{DeviceExpr, TypeExpr, TypeExprKind};
use nsl_ast::{Module, NodeId, Symbol};
use nsl_errors::{Diagnostic, Span};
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
fn defined_name(stmt: &Stmt) -> Option<(Symbol, Kind)> {
    match &stmt.kind {
        StmtKind::FnDef(d) => Some((d.name, Kind::Function)),
        StmtKind::ModelDef(d) => Some((d.name, Kind::Other)),
        StmtKind::StructDef(d) => Some((d.name, Kind::Other)),
        StmtKind::EnumDef(d) => Some((d.name, Kind::Other)),
        StmtKind::KernelDef(d) => Some((d.name, Kind::Other)),
        StmtKind::Decorated { stmt, .. } => defined_name(stmt),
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
        for (name, kind) in parsed[path].0.stmts.iter().filter_map(defined_name) {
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
                        items.iter().rev().find(|i| i.alias.unwrap_or(i.name) == name)?.name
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
                ImportItems::Named(items) => Some((dep, items)),
                _ => None,
            })
            .flat_map(|(dep, items)| items.iter().map(move |item| (dep, item)))
            .filter(|(_, item)| item.alias.is_some_and(|a| a != item.name))
            .filter_map(|(dep, item)| find(parsed, *index.get(dep)?, item.name))
            .collect();
        if aliased.is_empty() {
            continue;
        }
        let mut locals = Renamer::default();
        locals.block(&mut parsed.get_mut(path).unwrap().0.stmts);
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
                    let visible: Vec<(Symbol, Symbol)> = match &import.items {
                        ImportItems::Named(items) => {
                            items.iter().map(|item| (item.alias.unwrap_or(item.name), item.name)).collect()
                        }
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
                    let ImportItems::Named(items) = &import.items else { return HashMap::new() };
                    items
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
                rename_items(&mut import.items, sources);
            }
        }
        // `imports` holds one entry per import statement, in order.
        let statements = module.stmts.iter_mut().filter_map(|stmt| match &mut stmt.kind {
            StmtKind::FromImport(import) => Some(&mut import.items),
            StmtKind::Import(import)
                if import.alias.is_some() || !matches!(import.items, ImportItems::Module) =>
            {
                Some(&mut import.items)
            }
            _ => None,
        });
        for (items, sources) in statements.zip(&sources) {
            rename_items(items, sources);
        }
        if r.names.is_empty() && r.modules.is_empty() {
            continue;
        }
        for stmt in &mut module.stmts {
            r.rename_definition(stmt, &mut [], export, interner);
        }
        r.block(&mut module.stmts);
        result.written.insert(path.clone(), r.names);
    }
    result
}

/// Import the unique name under itself; the body no longer uses the alias.
fn rename_items(items: &mut ImportItems, sources: &HashMap<Symbol, Symbol>) {
    if let ImportItems::Named(items) = items {
        for item in items {
            if let Some(unique) = sources.get(&item.name) {
                item.name = *unique;
                item.alias = None;
            }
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
    /// Give every node a new id.
    renumber: bool,
    /// Expressions the checker asked to have written out, with `forward` and
    /// the text of each [`Rewrite::DictKey`].
    rewrites: HashMap<NodeId, Rewrite>,
    forward: Option<Symbol>,
    keys: HashMap<Symbol, String>,
    /// Every name referred to that no local binding hides, `alias.f` as `f`.
    used: HashSet<Symbol>,
}

/// Make the expression at each id of `retarget` name the function given.
pub(crate) fn retarget_calls(stmts: &mut [Stmt], retarget: HashMap<NodeId, Symbol>) {
    Renamer { retarget, ..Renamer::default() }.block(stmts);
}

/// Write out what the checker asked for in `analysis` (see
/// [`nsl_semantic::Rewrite`]). True if anything was written out, in which case
/// the module is to be checked again. Only then: a request for an expression
/// this walk does not reach must not check the module for ever.
///
/// `class_values` are the models whose class the program takes as a value. A
/// call through an expression typed as one of them may be a call of the class,
/// which has no instance to run `forward` on, so it is left as written and
/// code generation refuses it.
pub(crate) fn apply_rewrites(
    stmts: &mut [Stmt],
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
    walk.block(stmts);
    walk.rewrites.len() < asked
}

/// `expr` without the parentheses around it.
fn unwrapped(expr: Expr) -> Expr {
    match expr.kind {
        ExprKind::Paren(inner) => unwrapped(*inner),
        kind => Expr { kind, ..expr },
    }
}

/// The call a pipe stands for (see [`Rewrite::PipeCall`]).
fn pipe_call(pipe: ExprKind) -> ExprKind {
    let ExprKind::Pipe { left, right } = pipe else { return pipe };
    let first = Arg { name: None, span: left.span, value: *left };
    match right.kind {
        ExprKind::Call { callee, mut args } => {
            args.insert(0, first);
            ExprKind::Call { callee, args }
        }
        _ => ExprKind::Call { callee: right, args: vec![first] },
    }
}

/// `object["key"]` for the access `object.key` (see [`Rewrite::DictKey`]).
fn dict_key(access: ExprKind, key: Option<&String>, span: Span) -> ExprKind {
    match (access, key) {
        (ExprKind::MemberAccess { object, .. }, Some(key)) => {
            let kind = ExprKind::StringLiteral(key.clone());
            let key = Expr { kind, span, id: NodeId::next() };
            ExprKind::Subscript { object, index: Box::new(SubscriptKind::Index(key)) }
        }
        (other, _) => other,
    }
}

/// Give a copy of a declaration node ids of its own: the type checker keys
/// its results by them.
pub(crate) fn renumber(stmt: &mut Stmt) {
    Renamer { renumber: true, ..Renamer::default() }.stmt(stmt);
}

/// Add to `used` the names `stmt` refers to. `aliases` are the module aliases
/// of its module.
pub(crate) fn names_used(stmt: &mut Stmt, aliases: &[Symbol], used: &mut HashSet<Symbol>) {
    let modules = aliases.iter().map(|a| (*a, HashMap::new())).collect();
    let mut walker = Renamer { modules, ..Renamer::default() };
    walker.stmt(stmt);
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

    /// `export` is the symbols `export` and `name`.
    fn rename_definition(
        &self,
        stmt: &mut Stmt,
        decorators: &mut [Decorator],
        export: [Symbol; 2],
        interner: &Interner,
    ) {
        let name = match &mut stmt.kind {
            StmtKind::FnDef(d) => &mut d.name,
            StmtKind::ModelDef(d) => &mut d.name,
            StmtKind::StructDef(d) => &mut d.name,
            StmtKind::EnumDef(d) => &mut d.name,
            StmtKind::KernelDef(d) => &mut d.name,
            StmtKind::Decorated { stmt, decorators } => {
                return self.rename_definition(stmt, decorators, export, interner);
            }
            _ => return,
        };
        let written = *name;
        self.type_name(name);
        if *name == written || !matches!(stmt.kind, StmtKind::FnDef(_)) {
            return;
        }
        for decorator in decorators.iter_mut().filter(|d| d.name == [export[0]]) {
            let args = decorator.args.get_or_insert_with(Vec::new);
            if !args.iter().any(|a| a.name == Some(export[1])) {
                let value = Expr {
                    kind: ExprKind::StringLiteral(interner.resolve(written.0).unwrap_or("").to_string()),
                    span: decorator.span,
                    id: NodeId::next(),
                };
                args.push(Arg { name: Some(export[1]), value, span: decorator.span });
            }
        }
    }

    /// A name in type position. Variables do not shadow types.
    fn type_name(&self, name: &mut Symbol) {
        if let Some(unique) = self.names.get(name) {
            *name = *unique;
        }
    }

    fn block(&mut self, stmts: &mut [Stmt]) {
        for stmt in stmts {
            self.stmt(stmt);
        }
    }

    fn scoped_block(&mut self, block: &mut Block) {
        self.scoped(|r| r.block(&mut block.stmts));
    }

    /// Types and defaults belong to the scope around the function.
    fn signature(&mut self, params: &mut [Param]) {
        for param in params {
            self.opt_type(&mut param.type_ann);
            self.opt_expr(&mut param.default);
        }
    }

    fn bind_params(&mut self, params: &[Param]) {
        for param in params {
            self.bind(param.name);
        }
    }

    fn callable(&mut self, params: &mut [Param], ret: &mut Option<TypeExpr>, body: &mut [Stmt]) {
        self.signature(params);
        self.opt_type(ret);
        self.scoped(|r| {
            r.bind_params(params);
            r.block(body);
        });
    }

    fn function(&mut self, f: &mut FnDef) {
        self.callable(&mut f.params, &mut f.return_type, &mut f.body.stmts);
    }

    fn fresh_id(&self, id: &mut NodeId) {
        if self.renumber {
            *id = NodeId::next();
        }
    }

    fn stmt(&mut self, stmt: &mut Stmt) {
        self.fresh_id(&mut stmt.id);
        match &mut stmt.kind {
            StmtKind::VarDecl { pattern, type_ann, value, .. } => {
                self.opt_type(type_ann);
                self.opt_expr(value);
                self.pattern(pattern);
            }
            StmtKind::FnDef(f) => {
                // A function inside a function is a local name.
                if self.scopes.len() > 1 {
                    self.bind(f.name);
                }
                self.function(f);
            }
            StmtKind::ModelDef(m) => {
                self.signature(&mut m.params);
                self.scoped(|r| {
                    r.bind_params(&m.params);
                    for member in &mut m.members {
                        if let ModelMember::LayerDecl { type_ann, init, .. } = member {
                            r.type_expr(type_ann);
                            r.opt_expr(init);
                        }
                    }
                });
                // A method sees the fields by their bare names, as the type
                // checker resolves them, and not the constructor parameters.
                let fields: Vec<Symbol> = m
                    .members
                    .iter()
                    .filter_map(|member| match member {
                        ModelMember::LayerDecl { name, .. } => Some(*name),
                        ModelMember::Method(..) => None,
                    })
                    .collect();
                self.scoped(|r| {
                    fields.iter().for_each(|f| r.bind(*f));
                    for member in &mut m.members {
                        if let ModelMember::Method(f, _) = member {
                            r.function(f);
                        }
                    }
                });
            }
            StmtKind::StructDef(s) => {
                for field in &mut s.fields {
                    self.type_expr(&mut field.type_ann);
                    self.opt_expr(&mut field.default);
                }
            }
            StmtKind::EnumDef(e) => {
                for variant in &mut e.variants {
                    variant.fields.iter_mut().for_each(|t| self.type_expr(t));
                    self.opt_expr(&mut variant.value);
                }
            }
            StmtKind::If { condition, then_block, elif_clauses, else_block } => {
                self.expr(condition);
                self.scoped_block(then_block);
                for (condition, block) in elif_clauses {
                    self.expr(condition);
                    self.scoped_block(block);
                }
                if let Some(block) = else_block {
                    self.scoped_block(block);
                }
            }
            StmtKind::For { pattern, iterable, body } => {
                self.expr(iterable);
                self.scoped(|r| {
                    r.pattern(pattern);
                    r.block(&mut body.stmts);
                });
            }
            StmtKind::While { condition, body } => {
                self.expr(condition);
                self.scoped_block(body);
            }
            StmtKind::WhileLet { pattern, expr, body } => {
                self.expr(expr);
                self.scoped(|r| {
                    r.pattern(pattern);
                    r.block(&mut body.stmts);
                });
            }
            StmtKind::Match { subject, arms } => {
                self.expr(subject);
                for arm in arms {
                    self.scoped(|r| {
                        r.pattern(&mut arm.pattern);
                        r.opt_expr(&mut arm.guard);
                        r.block(&mut arm.body.stmts);
                    });
                }
            }
            StmtKind::Return(value) => self.opt_expr(value),
            StmtKind::Assign { target, value, .. } => {
                self.expr(target);
                self.expr(value);
            }
            StmtKind::Expr(e) => self.expr(e),
            // Most decorator arguments are settings (`mode=fused`), which
            // name no definition and are left as they are; some name a model
            // (`@wrga(adapter=GatedLoRA)`).
            StmtKind::Decorated { decorators, stmt } => {
                for decorator in decorators.iter_mut() {
                    for arg in decorator.args.iter_mut().flatten() {
                        self.expr(&mut arg.value);
                    }
                }
                self.stmt(stmt);
            }
            StmtKind::TrainBlock(t) => {
                self.args(&mut t.config);
                self.train_sections(&mut t.sections);
            }
            StmtKind::DistillBlock(d) => {
                self.args(&mut d.config);
                self.train_sections(&mut d.sections);
                self.args(&mut d.loss);
            }
            StmtKind::GradBlock(g) => {
                self.expr(&mut g.targets);
                self.scoped_block(&mut g.body);
                if let Some(outputs) = &mut g.outputs {
                    self.pattern(outputs);
                }
            }
            StmtKind::QuantBlock(q) => self.bind(q.name),
            StmtKind::KernelDef(k) => self.callable(&mut k.params, &mut k.return_type, &mut k.body.stmts),
            StmtKind::DatasetDef(d) => {
                self.expr(&mut d.source);
                d.body.iter_mut().for_each(|entry| self.expr(&mut entry.value));
            }
            StmtKind::DatatypeDef(d) => {
                for m in &mut d.methods {
                    self.callable(&mut m.params, &mut m.return_type, &mut m.body);
                }
            }
            StmtKind::ServeBlock(s) => {
                let entries = s.config.iter_mut().chain(s.sub_blocks.iter_mut().flat_map(|b| &mut b.entries));
                for entry in entries {
                    self.opt_type(&mut entry.type_ann);
                    self.expr(&mut entry.value);
                }
                for e in &mut s.endpoints {
                    self.callable(&mut e.params, &mut e.return_type, &mut e.body.stmts);
                }
            }
            StmtKind::Break | StmtKind::Continue | StmtKind::Import(_) | StmtKind::FromImport(_) => {}
        }
    }

    fn train_sections(&mut self, sections: &mut [TrainSection]) {
        for section in sections {
            match section {
                // `source = ...`: the left side is a setting.
                TrainSection::Data(stmts) => {
                    for stmt in stmts {
                        match &mut stmt.kind {
                            StmtKind::Assign { value, .. } => self.expr(value),
                            _ => self.stmt(stmt),
                        }
                    }
                }
                // `SGD(...)` names an optimizer, not a definition.
                TrainSection::Optimizer(e) | TrainSection::Scheduler(e) | TrainSection::Distribute(e) => {
                    match &mut e.kind {
                        ExprKind::Call { args, .. } => self.args(args),
                        _ => self.expr(e),
                    }
                }
                TrainSection::Step { param, body } | TrainSection::Eval { param, body } => {
                    self.scoped(|r| {
                        r.bind(*param);
                        r.block(&mut body.stmts);
                    });
                }
                TrainSection::Callbacks(callbacks) => {
                    for c in callbacks {
                        self.callable(&mut c.params, &mut None, &mut c.body.stmts);
                    }
                }
                TrainSection::Stmt(stmt) => self.stmt(stmt),
            }
        }
    }

    fn pattern(&mut self, pattern: &mut Pattern) {
        self.fresh_id(&mut pattern.id);
        match &mut pattern.kind {
            PatternKind::Ident(name) | PatternKind::Rest(Some(name)) => self.bind(*name),
            PatternKind::Literal(e) => self.expr(e),
            PatternKind::Tuple(ps) | PatternKind::List(ps) | PatternKind::Or(ps) => {
                ps.iter_mut().for_each(|p| self.pattern(p));
            }
            PatternKind::Constructor { path, args } => {
                match path.as_mut_slice() {
                    [module, name, ..] if self.modules.contains_key(module) => {
                        if let Some(unique) = self.modules[module].get(name) {
                            *name = *unique;
                        }
                    }
                    [name, ..] => self.type_name(name),
                    [] => {}
                }
                args.iter_mut().for_each(|p| self.pattern(p));
            }
            PatternKind::Wildcard | PatternKind::Rest(None) => {}
        }
    }

    fn args(&mut self, args: &mut [Arg]) {
        args.iter_mut().for_each(|arg| self.expr(&mut arg.value));
    }

    fn opt_expr(&mut self, e: &mut Option<Expr>) {
        if let Some(e) = e {
            self.expr(e);
        }
    }

    fn expr(&mut self, e: &mut Expr) {
        if let Some(function) = self.retarget.get(&e.id)
            && let ExprKind::Ident(name) | ExprKind::MemberAccess { member: name, .. } = &mut e.kind
        {
            *name = *function;
        }
        let asked = self.rewrites.remove(&e.id);
        self.fresh_id(&mut e.id);
        match &mut e.kind {
            ExprKind::Ident(name) => {
                if !self.is_local(*name) {
                    self.type_name(name);
                    self.used.insert(*name);
                }
            }
            ExprKind::MemberAccess { object, member } => {
                if let ExprKind::Ident(module) = &object.kind
                    && !self.is_local(*module)
                    && let Some(members) = self.modules.get(module)
                {
                    if let Some(unique) = members.get(member) {
                        *member = *unique;
                    }
                    self.used.insert(*member);
                    self.fresh_id(&mut object.id);
                } else {
                    self.expr(object);
                }
            }
            ExprKind::FString(parts) => {
                for part in parts {
                    match part {
                        FStringPart::Text(_) | FStringPart::Spec(_) => {}
                        FStringPart::Expr(e) => self.expr(e),
                    }
                }
            }
            ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
                items.iter_mut().for_each(|e| self.expr(e));
            }
            ExprKind::DictLiteral(entries) => {
                for (key, value) in entries {
                    self.expr(key);
                    self.expr(value);
                }
            }
            ExprKind::BinaryOp { left, right, .. } | ExprKind::Pipe { left, right } => {
                self.expr(left);
                self.expr(right);
            }
            ExprKind::UnaryOp { operand: e, .. } | ExprKind::Paren(e) => self.expr(e),
            ExprKind::Subscript { object, index } => {
                self.expr(object);
                self.subscript(index);
            }
            ExprKind::Call { callee, args } => {
                self.expr(callee);
                self.args(args);
            }
            ExprKind::Lambda { params, body } => {
                params.iter_mut().for_each(|p| self.opt_type(&mut p.type_ann));
                self.scoped(|r| {
                    params.iter().for_each(|p| r.bind(p.name));
                    r.expr(body);
                });
            }
            ExprKind::BlockExpr(block) => self.scoped_block(block),
            ExprKind::ListComp { element, generators } => self.scoped(|r| {
                for g in generators {
                    r.expr(&mut g.iterable);
                    r.pattern(&mut g.pattern);
                    g.conditions.iter_mut().for_each(|e| r.expr(e));
                }
                r.expr(element);
            }),
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.expr(condition);
                self.expr(then_expr);
                self.expr(else_expr);
            }
            ExprKind::Range { start, end, .. } => {
                for e in [start, end].into_iter().flatten() {
                    self.expr(e);
                }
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
            let span = e.span;
            let inner = std::mem::replace(e, Expr { kind: ExprKind::NoneLiteral, span, id: NodeId::next() });
            e.kind = match (rewrite, self.forward) {
                (Rewrite::CallForward, Some(member)) => {
                    ExprKind::MemberAccess { object: Box::new(unwrapped(inner)), member }
                }
                (Rewrite::CallForward, None) => inner.kind,
                (Rewrite::ListOfOne, _) => ExprKind::ListLiteral(vec![inner]),
                (Rewrite::PipeCall, _) => pipe_call(inner.kind),
                (Rewrite::CallValue, _) => ExprKind::Paren(Box::new(inner)),
                (Rewrite::DictKey(key), _) => dict_key(inner.kind, self.keys.get(&key), span),
            };
        }
    }

    fn subscript(&mut self, index: &mut SubscriptKind) {
        match index {
            SubscriptKind::Index(e) => self.expr(e),
            SubscriptKind::Slice { lower, upper, step } => {
                for e in [lower, upper, step] {
                    self.opt_expr(e);
                }
            }
            SubscriptKind::MultiDim(parts) => parts.iter_mut().for_each(|p| self.subscript(p)),
        }
    }

    fn opt_type(&mut self, t: &mut Option<TypeExpr>) {
        if let Some(t) = t {
            self.type_expr(t);
        }
    }

    fn type_expr(&mut self, t: &mut TypeExpr) {
        self.fresh_id(&mut t.id);
        match &mut t.kind {
            TypeExprKind::Named(name) => self.type_name(name),
            TypeExprKind::Generic { name, args } => {
                self.type_name(name);
                args.iter_mut().for_each(|t| self.type_expr(t));
            }
            TypeExprKind::Tensor { device, .. } => {
                if let Some(DeviceExpr::Cuda(Some(e)) | DeviceExpr::Rocm(Some(e))) = device {
                    self.expr(e);
                }
            }
            TypeExprKind::Function { params, ret } => {
                params.iter_mut().for_each(|t| self.type_expr(t));
                self.type_expr(ret);
            }
            TypeExprKind::Tuple(items) => items.iter_mut().for_each(|t| self.type_expr(t)),
            TypeExprKind::FixedArray { element_type: t, .. } | TypeExprKind::Borrow(t) => self.type_expr(t),
            TypeExprKind::Param { .. } | TypeExprKind::Buffer { .. } | TypeExprKind::Wildcard => {}
        }
    }
}
