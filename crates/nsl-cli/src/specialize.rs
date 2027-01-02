//! Copies of functions that take a model through an untyped parameter.
//!
//! `fn generate(lm, ...)` calls `lm.forward(tokens)`, and code generation
//! dispatches a method on the class the type checker gives its receiver, which
//! an untyped parameter does not have. So a call that passes a model to such a
//! parameter gets a copy of the function with the parameter annotated with that
//! model's class, and calls the copy. The copy stays in the module declaring
//! the function, so every name in its body means what it meant there. A
//! function that no call is left to is not compiled.
//!
//! A copy is made only where the function calls the parameter, or a method
//! the model declares, on it, itself or through a function it passes it to;
//! and only of a function whose name means nothing else in its module.

use std::collections::{BTreeSet, HashMap, HashSet};

use nsl_ast::decl::{FnDef, FromImportStmt, ImportItem, ImportItems};
use nsl_ast::expr::ExprKind;
use nsl_ast::stmt::StmtKind;
use nsl_ast::types::TypeExprKind;
use nsl_ast::visitor::{walk_expr, Visitor};
use nsl_ast::{AstArena, DecoratorSlice, ExprId, Module, NodeId, PatternId, Span, StmtId, Symbol};
use nsl_errors::{Diagnostic, Level};
use nsl_lexer::Interner;
use nsl_semantic::types::Type;
use nsl_semantic::ModelArgCall;

use crate::loader::{decorators_stay_with_the_body, ImportInfo};

/// Each module's imports, by the position of the module imported.
pub(crate) type Imports = Vec<(usize, ImportInfo)>;

/// The module of a function, the function, and the model at each parameter
/// (by position) a copy of it was made for.
type CopyKey = (usize, Symbol, Vec<(usize, Symbol)>);

/// A copy made of a function.
struct Copied {
    name: Symbol,
    function: Symbol,
    models: Vec<Symbol>,
    /// The function's definition.
    span: Span,
}

/// The copies a program needs. Modules are numbered in dependency order, the
/// program's own last.
#[derive(Default)]
pub(crate) struct Specializer {
    /// The name of each copy made.
    made: HashMap<CopyKey, Symbol>,
    /// Per module: the models its copies are annotated with that it does not
    /// declare, with their types.
    pub(crate) model_types: HashMap<usize, HashMap<Symbol, Type>>,
    /// Per module: the other modules declaring the models its copies take,
    /// whose models its object file refers to.
    pub(crate) model_modules: HashMap<usize, BTreeSet<usize>>,
    copied: Vec<Copied>,
}

/// A top-level function.
struct Function {
    def: FnDef,
    decorators: DecoratorSlice,
}

fn top_level_fn(arena: &AstArena, stmt_id: StmtId) -> Option<Function> {
    match *arena.stmt_kind(stmt_id) {
        StmtKind::FnDef(def) => Some(Function { def, decorators: DecoratorSlice::empty() }),
        StmtKind::Decorated { decorators, stmt } => match *arena.stmt_kind(stmt) {
            StmtKind::FnDef(def) => Some(Function { def, decorators }),
            _ => None,
        },
        _ => None,
    }
}

fn fn_def_mut(arena: &mut AstArena, stmt_id: StmtId) -> Option<&mut FnDef> {
    match *arena.stmt_kind(stmt_id) {
        StmtKind::FnDef(_) => match arena.stmt_kind_mut(stmt_id) {
            StmtKind::FnDef(def) => Some(def),
            _ => unreachable!(),
        },
        StmtKind::Decorated { stmt, .. } => fn_def_mut(arena, stmt),
        _ => None,
    }
}

fn model_name(arena: &AstArena, stmt_id: StmtId) -> Option<Symbol> {
    match *arena.stmt_kind(stmt_id) {
        StmtKind::ModelDef(def) => Some(def.name),
        StmtKind::Decorated { stmt, .. } => model_name(arena, stmt),
        _ => None,
    }
}

/// Whether a top-level statement binds `name` to something other than a
/// function.
fn binds_other(arena: &AstArena, stmt_id: StmtId, name: Symbol) -> bool {
    use nsl_ast::pattern::PatternKind;
    fn pattern(arena: &AstArena, p: PatternId, name: Symbol) -> bool {
        match *arena.pattern_kind(p) {
            PatternKind::Ident(n) | PatternKind::Rest(Some(n)) => n == name,
            PatternKind::Tuple(ps) | PatternKind::List(ps) => {
                arena.patterns(ps).iter().any(|&p| pattern(arena, p, name))
            }
            _ => false,
        }
    }
    match *arena.stmt_kind(stmt_id) {
        StmtKind::VarDecl { pattern: p, .. } => pattern(arena, p, name),
        StmtKind::Assign { target, .. } => matches!(*arena.expr_kind(target), ExprKind::Ident(n) if n == name),
        StmtKind::GradBlock(grad) => grad.outputs.is_some_and(|p| pattern(arena, p, name)),
        StmtKind::ModelDef(def) => def.name == name,
        StmtKind::StructDef(def) => def.name == name,
        StmtKind::EnumDef(def) => def.name == name,
        StmtKind::Decorated { stmt, .. } => binds_other(arena, stmt, name),
        _ => false,
    }
}

/// How a function uses one of its untyped parameters as a model.
#[derive(Clone, Default)]
struct ModelUse {
    /// The parameter itself is called.
    called: bool,
    /// The methods called on it.
    methods: HashSet<Symbol>,
}

impl ModelUse {
    /// Take on the uses of a parameter this one is passed to; whether that
    /// added any.
    fn absorb(&mut self, other: &ModelUse) -> bool {
        let before = (self.called, self.methods.len());
        self.called |= other.called;
        self.methods.extend(&other.methods);
        before != (self.called, self.methods.len())
    }

    /// Whether the function is to be copied for a model with `methods`. One
    /// that only calls methods the model does not declare, `v.sum()`, is left
    /// as it is: without a type those are tensor methods, on a path that no
    /// model has to reach.
    fn needs(&self, methods: &[(Symbol, Type)]) -> bool {
        self.called || methods.iter().any(|(name, _)| self.methods.contains(name))
    }
}

/// The program's top-level functions, and which module's each name means where.
struct Program<'a> {
    asts: &'a [Module],
    imports: &'a [Imports],
    functions: HashMap<(usize, Symbol), Function>,
}

impl<'a> Program<'a> {
    fn new(asts: &'a [Module], imports: &'a [Imports]) -> Self {
        let functions = asts
            .iter()
            .enumerate()
            .flat_map(|(m, ast)| {
                ast.arena
                    .stmts(ast.stmts)
                    .iter()
                    .filter_map(move |&s| top_level_fn(&ast.arena, s).map(|f| ((m, f.def.name), f)))
            })
            .collect();
        Self { asts, imports, functions }
    }

    /// `name` in `module`, where that module defines it once as a function
    /// and binds it to nothing else: after `let f = g`, or with a second
    /// `fn f`, a call of `f` need not mean the function a copy would be of.
    fn defined(&self, module: usize, name: Symbol) -> Option<(usize, Symbol)> {
        let arena = &self.asts[module].arena;
        let stmts = arena.stmts(self.asts[module].stmts);
        let definitions = stmts
            .iter()
            .filter(|&&s| top_level_fn(arena, s).is_some_and(|f| f.def.name == name))
            .count();
        (definitions == 1 && !stmts.iter().any(|&s| binds_other(arena, s, name))).then_some((module, name))
    }

    /// The function a call of `name`, or of `alias.name`, in `module` means.
    fn resolve(&self, module: usize, alias: Option<Symbol>, name: Symbol) -> Option<(usize, Symbol)> {
        match alias {
            None => self.find(module, name, &mut HashSet::new()),
            // `alias.name` reaches only what that module defines.
            Some(alias) => self.imports[module].iter().find_map(|(dep, info)| match info {
                ImportInfo::Alias { alias: a, .. } if *a == alias => self.defined(*dep, name),
                _ => None,
            }),
        }
    }

    fn find(&self, module: usize, name: Symbol, seen: &mut HashSet<usize>) -> Option<(usize, Symbol)> {
        if self.functions.contains_key(&(module, name)) {
            return self.defined(module, name);
        }
        let arena = &self.asts[module].arena;
        if !seen.insert(module) || arena.stmts(self.asts[module].stmts).iter().any(|&s| binds_other(arena, s, name)) {
            return None;
        }
        self.imports[module].iter().rev().find_map(|(dep, info)| {
            let ImportInfo::From(import) = info else { return None };
            let source = match import.items {
                ImportItems::Named(items) => {
                    arena
                        .import_items(items)
                        .iter()
                        .rev()
                        .find(|i| i.alias.unwrap_or(i.name) == name)?
                        .name
                }
                ImportItems::Glob => name,
                ImportItems::Module => return None,
            };
            self.find(*dep, source, seen)
        })
    }

    /// The untyped parameters used as a model, by (module, function,
    /// position): the body calls them or a method on them, or passes them to a
    /// parameter that is used as one.
    fn model_params(&self) -> HashMap<(usize, Symbol, usize), ModelUse> {
        let mut used: HashMap<(usize, Symbol, usize), ModelUse> = HashMap::new();
        let mut passed = Vec::new();
        for (&(module, name), function) in &self.functions {
            let arena = &self.asts[module].arena;
            let params: HashMap<Symbol, usize> = arena
                .params(function.def.params)
                .iter()
                .enumerate()
                .filter(|(_, p)| p.type_ann.is_none() && !p.is_variadic)
                .map(|(i, p)| (p.name, i))
                .collect();
            if params.is_empty() {
                continue;
            }
            let mut uses = ParamUses { params, called: Vec::new(), methods: Vec::new(), passed: Vec::new() };
            uses.visit_block(arena, &function.def.body);
            for i in uses.called {
                used.entry((module, name, i)).or_default().called = true;
            }
            for (i, method) in uses.methods {
                used.entry((module, name, i)).or_default().methods.insert(method);
            }
            passed.extend(uses.passed.into_iter().filter_map(|(i, (alias, callee), j)| {
                let (m, f) = self.resolve(module, alias, callee)?;
                Some(((module, name, i), (m, f, j)))
            }));
        }
        loop {
            let mut changed = false;
            for (from, to) in &passed {
                if let Some(target) = used.get(to).cloned() {
                    changed |= used.entry(*from).or_default().absorb(&target);
                }
            }
            if !changed {
                return used;
            }
        }
    }
}

/// How a function's body uses its untyped parameters.
struct ParamUses {
    params: HashMap<Symbol, usize>,
    /// The parameters it calls.
    called: Vec<usize>,
    /// (parameter, a method called on it)
    methods: Vec<(usize, Symbol)>,
    /// (parameter, the function it is passed to, argument position)
    passed: Vec<(usize, (Option<Symbol>, Symbol), usize)>,
}

fn unparen(arena: &AstArena, mut e: ExprId) -> ExprId {
    while let ExprKind::Paren(inner) = *arena.expr_kind(e) {
        e = inner;
    }
    e
}

impl ParamUses {
    fn param(&self, arena: &AstArena, e: ExprId) -> Option<usize> {
        match *arena.expr_kind(unparen(arena, e)) {
            ExprKind::Ident(name) => self.params.get(&name).copied(),
            _ => None,
        }
    }
}

impl Visitor for ParamUses {
    fn visit_expr(&mut self, arena: &AstArena, e: ExprId) {
        match *arena.expr_kind(e) {
            ExprKind::Call { callee, args } => {
                self.called.extend(self.param(arena, callee));
                let target = match *arena.expr_kind(unparen(arena, callee)) {
                    ExprKind::Ident(f) => Some((None, f)),
                    ExprKind::MemberAccess { object, member } => {
                        self.methods.extend(self.param(arena, object).map(|i| (i, member)));
                        match *arena.expr_kind(unparen(arena, object)) {
                            ExprKind::Ident(alias) => Some((Some(alias), member)),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(target) = target {
                    for (j, arg) in arena.args(args).iter().enumerate() {
                        if let Some(i) = self.param(arena, arg.value) {
                            self.passed.push((i, target, j));
                        }
                    }
                }
            }
            ExprKind::Pipe { left, right } => {
                self.called.extend(self.param(arena, right));
                if let (Some(i), ExprKind::Ident(f)) = (self.param(arena, left), *arena.expr_kind(right)) {
                    self.passed.push((i, (None, f), 0));
                }
            }
            _ => {}
        }
        walk_expr(self, arena, e);
    }
}

/// A copy to make.
struct NewCopy {
    module: usize,
    function: Symbol,
    name: Symbol,
    params: Vec<(usize, Symbol)>,
}

fn from_import(arena: &mut AstArena, name: Symbol) -> FromImportStmt {
    let item = ImportItem { name, alias: None, span: Span::DUMMY };
    let items = arena.alloc_import_items([item]);
    let module_path = arena.alloc_symbols([]);
    FromImportStmt { module_path, items: ImportItems::Named(items), span: Span::DUMMY }
}

fn import_stmt(arena: &mut AstArena, name: Symbol) -> StmtId {
    let stmt = from_import(arena, name);
    arena.alloc_stmt(StmtKind::FromImport(stmt), Span::DUMMY)
}

impl Specializer {
    /// Give each call of `calls` (per module) that passes a model to a
    /// parameter used as one its copy. Returns whether a call changed, so that
    /// the program is to be checked again.
    pub(crate) fn apply(
        &mut self,
        asts: &mut [Module],
        imports: &mut [Imports],
        calls: &[Vec<ModelArgCall>],
        interner: &mut Interner,
    ) -> bool {
        if calls.iter().all(Vec::is_empty) {
            return false;
        }
        let program = Program::new(asts, imports);
        let model_params = program.model_params();

        let declaring: HashMap<Symbol, usize> = asts
            .iter()
            .enumerate()
            .flat_map(|(m, ast)| {
                ast.arena
                    .stmts(ast.stmts)
                    .iter()
                    .filter_map(|&s| model_name(&ast.arena, s))
                    .map(move |name| (name, m))
            })
            .collect();

        let mut copies = Vec::new();
        let mut retargets: Vec<HashMap<NodeId, Symbol>> = vec![HashMap::new(); asts.len()];
        let mut fn_imports = Vec::new();
        let mut model_imports = Vec::new();
        for (module, calls) in calls.iter().enumerate() {
            for call in calls {
                let Some((home, function)) = program.resolve(module, call.module, call.function) else {
                    continue;
                };
                let found = &program.functions[&(home, function)];
                let home_arena = &asts[home].arena;
                if !decorators_stay_with_the_body(home_arena, home_arena.decorators(found.decorators), interner) {
                    continue;
                }
                let found_params = home_arena.params(found.def.params);
                let bound: Vec<(usize, Symbol, &Type)> = call
                    .args
                    .iter()
                    .filter_map(|(i, ty)| {
                        let Type::Model { name, methods, .. } = ty else { return None };
                        let untyped = found_params.get(*i).is_some_and(|p| p.type_ann.is_none());
                        let used = model_params.get(&(home, function, *i)).is_some_and(|u| u.needs(methods));
                        (untyped && used).then_some((*i, *name, ty))
                    })
                    .collect();
                if bound.is_empty() {
                    continue;
                }
                let params: Vec<(usize, Symbol)> = bound.iter().map(|(i, m, _)| (*i, *m)).collect();
                let name = *self.made.entry((home, function, params.clone())).or_insert_with(|| {
                    let text = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
                    let written = text(function);
                    let models: Vec<String> = params.iter().map(|(_, m)| text(*m)).collect();
                    let mut name = format!("{written}__{}", models.join("__"));
                    while interner.get(&name).is_some() {
                        name.push('_');
                    }
                    let copy = Symbol(interner.get_or_intern(&name));
                    crate::unique_names::add_defined_as(name, written);
                    self.copied.push(Copied {
                        name: copy,
                        function,
                        models: params.iter().map(|(_, m)| *m).collect(),
                        span: found.def.span,
                    });
                    copies.push(NewCopy { module: home, function, name: copy, params });
                    copy
                });
                retargets[module].insert(call.callee, name);
                if home != module && call.module.is_none() {
                    fn_imports.push((module, home, name));
                }
                for (_, model, ty) in bound {
                    let Some(&declared_in) = declaring.get(&model) else { continue };
                    if declared_in == home {
                        continue;
                    }
                    self.model_modules.entry(home).or_default().insert(declared_in);
                    if self.model_types.entry(home).or_default().insert(model, ty.clone()).is_none() {
                        model_imports.push((home, model));
                    }
                }
            }
        }
        if retargets.iter().all(HashMap::is_empty) {
            return false;
        }

        for copy in copies {
            let mod_ast = &mut asts[copy.module];
            let mut stmts = mod_ast.arena.stmts(mod_ast.stmts).to_vec();
            let at = stmts
                .iter()
                .position(|&s| top_level_fn(&mod_ast.arena, s).is_some_and(|f| f.def.name == copy.function))
                .expect("the function being copied was found in this module");
            let copy_stmt = mod_ast.arena.clone_stmt(stmts[at]);
            let (params_slice, param_spans): (_, Vec<(usize, Symbol, Span)>) = {
                let def = fn_def_mut(&mut mod_ast.arena, copy_stmt).expect("a function statement");
                def.name = copy.name;
                (def.params, Vec::new())
            };
            let _ = param_spans;
            for (i, model) in copy.params {
                let param_span = mod_ast.arena.params(params_slice)[i].span;
                let type_ann = mod_ast.arena.alloc_type(TypeExprKind::Named(model), param_span);
                mod_ast.arena.params_mut(params_slice)[i].type_ann = Some(type_ann);
            }
            stmts.insert(at + 1, copy_stmt);
            mod_ast.stmts = mod_ast.arena.alloc_stmts(stmts);
        }
        for (ast, retarget) in asts.iter_mut().zip(retargets) {
            if !retarget.is_empty() {
                crate::unique_names::retarget_calls(&mut ast.arena, ast.stmts, retarget);
            }
        }
        let mut imported = HashSet::new();
        for (module, home, name) in fn_imports {
            if imported.insert((module, name)) {
                let from = from_import(&mut asts[module].arena, name);
                imports[module].push((home, ImportInfo::From(from)));
                let stmt = import_stmt(&mut asts[module].arena, name);
                let mut stmts = asts[module].arena.stmts(asts[module].stmts).to_vec();
                stmts.insert(0, stmt);
                asts[module].stmts = asts[module].arena.alloc_stmts(stmts);
            }
        }
        for (module, model) in model_imports {
            let stmt = import_stmt(&mut asts[module].arena, model);
            let mut stmts = asts[module].arena.stmts(asts[module].stmts).to_vec();
            stmts.insert(0, stmt);
            asts[module].stmts = asts[module].arena.alloc_stmts(stmts);
        }
        true
    }

    /// Say, on an error inside a function that was copied, which models it
    /// was copied for, and call a copy by its function's name.
    pub(crate) fn explain(&self, diag: &mut Diagnostic, interner: &Interner) {
        let text = |s: &Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        // Latest first: a copy's name can begin that of a copy of it.
        for copy in self.copied.iter().rev() {
            let (name, function) = (text(&copy.name), text(&copy.function));
            diag.message = diag.message.replace(&name, &function);
            diag.labels.iter_mut().for_each(|l| l.message = l.message.replace(&name, &function));
        }
        if diag.level != Level::Error {
            return;
        }
        for copy in &self.copied {
            let inside = diag.labels.iter().any(|l| {
                l.span.file_id == copy.span.file_id && l.span.start >= copy.span.start && l.span.end <= copy.span.end
            });
            if inside {
                let models: Vec<String> = copy.models.iter().map(|m| format!("`{}`", text(m))).collect();
                diag.notes.push(format!(
                    "`{}` has a parameter without a type, and was compiled for the model {} that a call passes to it",
                    text(&copy.function),
                    models.join(" and ")
                ));
            }
        }
    }

    /// Remove the functions that use an untyped parameter as a model and that
    /// nothing is left to call: their bodies cannot be compiled. In the
    /// program's own module (the last) only those that were copied go, so a
    /// function written and never called there is still reported.
    pub(crate) fn drop_unused(&self, asts: &mut [Module], imports: &[Imports], interner: &Interner) {
        let candidates: HashSet<(usize, Symbol)> = {
            let program = Program::new(asts, imports);
            let entry = asts.len() - 1;
            program
                .model_params()
                .into_keys()
                .map(|(module, function, _)| (module, function))
                .filter(|&(module, function)| {
                    let arena = &asts[module].arena;
                    decorators_stay_with_the_body(
                        arena,
                        arena.decorators(program.functions[&(module, function)].decorators),
                        interner,
                    ) && (module != entry || self.made.keys().any(|(m, f, _)| (*m, *f) == (module, function)))
                })
                .collect()
        };
        if candidates.is_empty() {
            return;
        }
        let aliases: Vec<Vec<Symbol>> = imports
            .iter()
            .map(|imports| {
                imports
                    .iter()
                    .filter_map(|(_, info)| match info {
                        ImportInfo::Alias { alias, .. } => Some(*alias),
                        ImportInfo::From(_) => None,
                    })
                    .collect()
            })
            .collect();
        let candidate = |module: usize, arena: &AstArena, stmt_id: StmtId| {
            top_level_fn(arena, stmt_id)
                .map(|f| (module, f.def.name))
                .filter(|key| candidates.contains(key))
        };

        // Names are unique across the program, so a name used anywhere keeps
        // the function of that name.
        let mut used = HashSet::new();
        for (module, ast) in asts.iter_mut().enumerate() {
            let stmts = ast.arena.stmts(ast.stmts).to_vec();
            for stmt_id in stmts {
                if candidate(module, &ast.arena, stmt_id).is_none() {
                    crate::unique_names::names_used(&mut ast.arena, stmt_id, &aliases[module], &mut used);
                }
            }
        }
        let mut kept = HashSet::new();
        loop {
            let before = kept.len();
            for (module, ast) in asts.iter_mut().enumerate() {
                let stmts = ast.arena.stmts(ast.stmts).to_vec();
                for stmt_id in stmts {
                    if let Some(key) = candidate(module, &ast.arena, stmt_id)
                        && used.contains(&key.1)
                        && kept.insert(key)
                    {
                        crate::unique_names::names_used(&mut ast.arena, stmt_id, &aliases[module], &mut used);
                    }
                }
            }
            if kept.len() == before {
                break;
            }
        }
        for (module, ast) in asts.iter_mut().enumerate() {
            let kept_stmts: Vec<StmtId> = ast
                .arena
                .stmts(ast.stmts)
                .iter()
                .copied()
                .filter(|&stmt_id| candidate(module, &ast.arena, stmt_id).is_none_or(|key| kept.contains(&key)))
                .collect();
            ast.stmts = ast.arena.alloc_stmts(kept_stmts);
        }
    }
}

/// Type-check a program of one module, giving its calls their copies.
// The `nsl` binary's single-module path; the library shares this module.
#[allow(dead_code)]
pub(crate) fn analyze_module(
    ast: &mut Module,
    interner: &mut Interner,
    linear_types: bool,
) -> nsl_semantic::AnalysisResult {
    analyze_module_with_context(
        ast,
        interner,
        &HashMap::new(),
        &nsl_semantic::ImportedParamNames::default(),
        &HashMap::new(),
        linear_types,
    )
}

/// Type-check a program of one module with pre-resolved import context.
#[allow(dead_code)]
pub(crate) fn analyze_module_with_context(
    ast: &mut Module,
    interner: &mut Interner,
    import_types: &HashMap<Symbol, Type>,
    import_param_names: &nsl_semantic::ImportedParamNames,
    import_effects: &HashMap<String, nsl_semantic::effects::EffectSet>,
    linear_types: bool,
) -> nsl_semantic::AnalysisResult {
    let mut specializer = Specializer::default();
    let mut imports = vec![Imports::new()];
    loop {
        let mut analysis = nsl_semantic::analyze_with_full_import_context(
            ast,
            interner,
            import_types,
            import_param_names,
            import_effects,
            linear_types,
            None,
        )
        .0;
        analysis.diagnostics.iter_mut().for_each(|d| specializer.explain(d, interner));
        if analysis.diagnostics.iter().any(|d| d.level == Level::Error) {
            return analysis;
        }
        if crate::unique_names::apply_rewrites(&mut ast.arena, ast.stmts, &analysis, &analysis.class_values, interner) {
            continue;
        }
        let asts = std::slice::from_mut(&mut *ast);
        let calls = [std::mem::take(&mut analysis.model_calls)];
        if !specializer.apply(asts, &mut imports, &calls, interner) {
            specializer.drop_unused(asts, &imports, interner);
            return analysis;
        }
    }
}
