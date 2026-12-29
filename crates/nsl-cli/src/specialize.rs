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
//!
//! A call that passes a model's class (`f(Linear)`, to call its functions)
//! always gets a copy, in which the type checker holds the parameter to be
//! the class, so that no use of it that needs an instance goes through.

use std::collections::{BTreeSet, HashMap, HashSet};

use nsl_ast::decl::{Decorator, FnDef, FromImportStmt, ImportItem, ImportItems};
use nsl_ast::expr::{Expr, ExprKind};
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::types::{TypeExpr, TypeExprKind};
use nsl_ast::visitor::{walk_expr, Visitor};
use nsl_ast::{Module, NodeId, Span, Symbol};
use nsl_errors::{Diagnostic, Level};
use nsl_lexer::Interner;
use nsl_semantic::types::Type;
use nsl_semantic::ModelArgCall;

use crate::loader::{decorators_stay_with_the_body, ImportInfo};

/// Each module's imports, by the position of the module imported.
pub(crate) type Imports = Vec<(usize, ImportInfo)>;

/// The module of a function, the function, and the model at each parameter
/// (by position) a copy of it was made for, true where it is the class.
type CopyKey = (usize, Symbol, Vec<(usize, Symbol, bool)>);

/// A copy made of a function.
struct Copied {
    name: Symbol,
    function: Symbol,
    params: Vec<(usize, Symbol, bool)>,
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
    /// The type annotations, in the copies, of the parameters that are a
    /// model's class.
    pub(crate) class_params: HashSet<NodeId>,
    /// The calls the last [`Self::apply`] found passing a class that no copy
    /// can take, by module: errors once no more calls change.
    pub(crate) refused: Vec<(usize, Diagnostic)>,
}

/// A top-level function.
struct Function<'a> {
    def: &'a FnDef,
    decorators: &'a [Decorator],
}

fn top_level_fn(stmt: &Stmt) -> Option<Function<'_>> {
    match &stmt.kind {
        StmtKind::FnDef(def) => Some(Function { def, decorators: &[] }),
        StmtKind::Decorated { decorators, stmt } => match &stmt.kind {
            StmtKind::FnDef(def) => Some(Function { def, decorators }),
            _ => None,
        },
        _ => None,
    }
}

fn fn_def_mut(stmt: &mut Stmt) -> Option<&mut FnDef> {
    match &mut stmt.kind {
        StmtKind::FnDef(def) => Some(def),
        StmtKind::Decorated { stmt, .. } => fn_def_mut(stmt),
        _ => None,
    }
}

fn model_name(stmt: &Stmt) -> Option<Symbol> {
    match &stmt.kind {
        StmtKind::ModelDef(def) => Some(def.name),
        StmtKind::Decorated { stmt, .. } => model_name(stmt),
        _ => None,
    }
}

/// Whether a top-level statement binds `name` to something other than a
/// function.
fn binds_other(stmt: &Stmt, name: Symbol) -> bool {
    use nsl_ast::pattern::{Pattern, PatternKind};
    fn pattern(p: &Pattern, name: Symbol) -> bool {
        match &p.kind {
            PatternKind::Ident(n) | PatternKind::Rest(Some(n)) => *n == name,
            PatternKind::Tuple(ps) | PatternKind::List(ps) => ps.iter().any(|p| pattern(p, name)),
            _ => false,
        }
    }
    match &stmt.kind {
        StmtKind::VarDecl { pattern: p, .. } => pattern(p, name),
        StmtKind::Assign { target, .. } => matches!(target.kind, ExprKind::Ident(n) if n == name),
        StmtKind::GradBlock(grad) => grad.outputs.as_ref().is_some_and(|p| pattern(p, name)),
        StmtKind::ModelDef(def) => def.name == name,
        StmtKind::StructDef(def) => def.name == name,
        StmtKind::EnumDef(def) => def.name == name,
        StmtKind::Decorated { stmt, .. } => binds_other(stmt, name),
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

    /// Whether the function does with the parameter what only an instance of
    /// a model can do: calls a method that takes `self`.
    fn needs_instance(&self, takes_self: &[Symbol], interner: &Interner) -> bool {
        takes_self.iter().any(|method| {
            self.methods.contains(method) || self.called && interner.resolve(method.0) == Some("forward")
        })
    }
}

/// The program's top-level functions, and which module's each name means where.
struct Program<'a> {
    asts: &'a [Module],
    imports: &'a [Imports],
    functions: HashMap<(usize, Symbol), Function<'a>>,
}

impl<'a> Program<'a> {
    fn new(asts: &'a [Module], imports: &'a [Imports]) -> Self {
        let functions = asts
            .iter()
            .enumerate()
            .flat_map(|(m, ast)| ast.stmts.iter().filter_map(move |s| top_level_fn(s).map(|f| ((m, f.def.name), f))))
            .collect();
        Self { asts, imports, functions }
    }

    /// `name` in `module`, where that module defines it once as a function
    /// and binds it to nothing else: after `let f = g`, or with a second
    /// `fn f`, a call of `f` need not mean the function a copy would be of.
    fn defined(&self, module: usize, name: Symbol) -> Option<(usize, Symbol)> {
        let stmts = &self.asts[module].stmts;
        let definitions = stmts.iter().filter(|s| top_level_fn(s).is_some_and(|f| f.def.name == name)).count();
        (definitions == 1 && !stmts.iter().any(|s| binds_other(s, name))).then_some((module, name))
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
        if !seen.insert(module) || self.asts[module].stmts.iter().any(|s| binds_other(s, name)) {
            return None;
        }
        self.imports[module].iter().rev().find_map(|(dep, info)| {
            let ImportInfo::From(import) = info else { return None };
            let source = match &import.items {
                ImportItems::Named(items) => items.iter().rev().find(|i| i.alias.unwrap_or(i.name) == name)?.name,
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
            let params: HashMap<Symbol, usize> = function
                .def
                .params
                .iter()
                .enumerate()
                .filter(|(_, p)| p.type_ann.is_none() && !p.is_variadic)
                .map(|(i, p)| (p.name, i))
                .collect();
            if params.is_empty() {
                continue;
            }
            let mut uses = ParamUses { params, called: Vec::new(), methods: Vec::new(), passed: Vec::new() };
            uses.visit_block(&function.def.body);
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

fn unparen(mut e: &Expr) -> &Expr {
    while let ExprKind::Paren(inner) = &e.kind {
        e = inner;
    }
    e
}

impl ParamUses {
    fn param(&self, e: &Expr) -> Option<usize> {
        match unparen(e).kind {
            ExprKind::Ident(name) => self.params.get(&name).copied(),
            _ => None,
        }
    }
}

impl Visitor for ParamUses {
    fn visit_expr(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Call { callee, args } => {
                self.called.extend(self.param(callee));
                let target = match &unparen(callee).kind {
                    ExprKind::Ident(f) => Some((None, *f)),
                    ExprKind::MemberAccess { object, member } => {
                        self.methods.extend(self.param(object).map(|i| (i, *member)));
                        match unparen(object).kind {
                            ExprKind::Ident(alias) => Some((Some(alias), *member)),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(target) = target {
                    for (j, arg) in args.iter().enumerate() {
                        if let Some(i) = self.param(&arg.value) {
                            self.passed.push((i, target, j));
                        }
                    }
                }
            }
            ExprKind::Pipe { left, right } => {
                self.called.extend(self.param(right));
                if let (Some(i), ExprKind::Ident(f)) = (self.param(left), &right.kind) {
                    self.passed.push((i, (None, *f), 0));
                }
            }
            _ => {}
        }
        walk_expr(self, e);
    }
}

/// A copy to make.
struct NewCopy {
    module: usize,
    function: Symbol,
    name: Symbol,
    params: Vec<(usize, Symbol, bool)>,
}

fn from_import(name: Symbol) -> FromImportStmt {
    let item = ImportItem { name, alias: None, span: Span::DUMMY };
    FromImportStmt { module_path: Vec::new(), items: ImportItems::Named(vec![item]), span: Span::DUMMY }
}

fn import_stmt(name: Symbol) -> Stmt {
    Stmt { kind: StmtKind::FromImport(from_import(name)), span: Span::DUMMY, id: NodeId::next() }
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
        self.refused.clear();
        if calls.iter().all(Vec::is_empty) {
            return false;
        }
        let program = Program::new(asts, imports);
        let model_params = program.model_params();

        let declaring: HashMap<Symbol, usize> = asts
            .iter()
            .enumerate()
            .flat_map(|(m, ast)| ast.stmts.iter().filter_map(model_name).map(move |name| (name, m)))
            .collect();

        let mut copies = Vec::new();
        let mut retargets: Vec<HashMap<NodeId, Symbol>> = vec![HashMap::new(); asts.len()];
        let mut fn_imports = Vec::new();
        let mut model_imports = Vec::new();
        for (module, calls) in calls.iter().enumerate() {
            for call in calls {
                let target = program.resolve(module, call.module, call.function).filter(|key| {
                    decorators_stay_with_the_body(program.functions[key].decorators, interner)
                });
                let Some((home, function)) = target else {
                    let refusals = call.args.iter().filter_map(|arg| arg.refusal.clone());
                    self.refused.extend(refusals.map(|refusal| (module, refusal)));
                    continue;
                };
                let found = &program.functions[&(home, function)];
                let mut bound: Vec<(usize, Symbol, bool, &Type)> = Vec::new();
                for arg in &call.args {
                    let Type::Model { name, methods, takes_self, .. } = &arg.ty else { continue };
                    let param = found.def.params.get(arg.position).filter(|p| !p.is_variadic);
                    let used = model_params.get(&(home, function, arg.position));
                    let Some(refusal) = &arg.refusal else {
                        if param.is_some_and(|p| p.type_ann.is_none()) && used.is_some_and(|u| u.needs(methods)) {
                            bound.push((arg.position, *name, false, &arg.ty));
                        }
                        continue;
                    };
                    match param.map(|p| &p.type_ann) {
                        Some(None) if !used.is_some_and(|u| u.needs_instance(takes_self, interner)) => {
                            bound.push((arg.position, *name, true, &arg.ty));
                        }
                        // The function is already the copy for this class.
                        Some(Some(ann)) if self.class_params.contains(&ann.id) => {}
                        _ => self.refused.push((module, refusal.clone())),
                    }
                }
                if bound.is_empty() {
                    continue;
                }
                let params: Vec<(usize, Symbol, bool)> =
                    bound.iter().map(|(i, m, class, _)| (*i, *m, *class)).collect();
                let name = *self.made.entry((home, function, params.clone())).or_insert_with(|| {
                    let text = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
                    let written = text(function);
                    let models: Vec<String> = params
                        .iter()
                        .map(|(_, m, class)| format!("{}{}", if *class { "class_" } else { "" }, text(*m)))
                        .collect();
                    let mut name = format!("{written}__{}", models.join("__"));
                    while interner.get(&name).is_some() {
                        name.push('_');
                    }
                    let copy = Symbol(interner.get_or_intern(&name));
                    crate::unique_names::add_defined_as(name, written);
                    self.copied.push(Copied {
                        name: copy,
                        function,
                        params: params.clone(),
                        span: found.def.span,
                    });
                    copies.push(NewCopy { module: home, function, name: copy, params });
                    copy
                });
                retargets[module].insert(call.callee, name);
                if home != module && call.module.is_none() {
                    fn_imports.push((module, home, name));
                }
                for (_, model, _, ty) in bound {
                    let Some(&declared_in) = declaring.get(&model) else { continue };
                    if declared_in == home {
                        continue;
                    }
                    self.model_modules.entry(home).or_default().insert(declared_in);
                    // The name itself is declared as the model, not as what
                    // this call passed.
                    let mut ty = ty.clone();
                    if let Type::Model { class, .. } = &mut ty {
                        *class = false;
                    }
                    if self.model_types.entry(home).or_default().insert(model, ty).is_none() {
                        model_imports.push((home, model));
                    }
                }
            }
        }
        if retargets.iter().all(HashMap::is_empty) {
            return false;
        }

        for copy in copies {
            let stmts = &mut asts[copy.module].stmts;
            let at = stmts
                .iter()
                .position(|s| top_level_fn(s).is_some_and(|f| f.def.name == copy.function))
                .expect("the function being copied was found in this module");
            let mut stmt = stmts[at].clone();
            let def = fn_def_mut(&mut stmt).expect("a function statement");
            def.name = copy.name;
            // What is the class in the function copied is so in the copy.
            let mut classes: Vec<usize> = def
                .params
                .iter()
                .enumerate()
                .filter(|(_, p)| p.type_ann.as_ref().is_some_and(|t| self.class_params.contains(&t.id)))
                .map(|(i, _)| i)
                .collect();
            for (i, model, class) in copy.params {
                let param = &mut def.params[i];
                let kind = TypeExprKind::Named(model);
                param.type_ann = Some(TypeExpr { kind, span: param.span, id: NodeId::next() });
                if class {
                    classes.push(i);
                }
            }
            crate::unique_names::renumber(&mut stmt);
            let def = fn_def_mut(&mut stmt).expect("a function statement");
            self.class_params.extend(classes.iter().filter_map(|&i| def.params[i].type_ann.as_ref()).map(|t| t.id));
            stmts.insert(at + 1, stmt);
        }
        for (ast, retarget) in asts.iter_mut().zip(retargets) {
            if !retarget.is_empty() {
                crate::unique_names::retarget_calls(&mut ast.stmts, retarget);
            }
        }
        let mut imported = HashSet::new();
        for (module, home, name) in fn_imports {
            if imported.insert((module, name)) {
                imports[module].push((home, ImportInfo::From(from_import(name))));
                asts[module].stmts.insert(0, import_stmt(name));
            }
        }
        for (module, model) in model_imports {
            asts[module].stmts.insert(0, import_stmt(model));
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
                let models: Vec<String> = copy
                    .params
                    .iter()
                    .filter(|(_, _, class)| !class)
                    .map(|(_, m, _)| format!("`{}`", text(m)))
                    .collect();
                if !models.is_empty() {
                    diag.notes.push(format!(
                        "`{}` has a parameter without a type, and was compiled for the model {} that a call passes to it",
                        text(&copy.function),
                        models.join(" and ")
                    ));
                }
                for (i, model, _) in copy.params.iter().filter(|(_, _, class)| *class) {
                    diag.notes.push(format!(
                        "`{}` was compiled for a call whose argument {} is the class {}, not an instance of it",
                        text(&copy.function),
                        i + 1,
                        text(model)
                    ));
                }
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
                    decorators_stay_with_the_body(program.functions[&(module, function)].decorators, interner)
                        && (module != entry || self.made.keys().any(|(m, f, _)| (*m, *f) == (module, function)))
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
        let candidate = |module: usize, stmt: &Stmt| {
            top_level_fn(stmt)
                .map(|f| (module, f.def.name))
                .filter(|key| candidates.contains(key))
        };

        // Names are unique across the program, so a name used anywhere keeps
        // the function of that name.
        let mut used = HashSet::new();
        for (module, ast) in asts.iter_mut().enumerate() {
            for stmt in &mut ast.stmts {
                if candidate(module, stmt).is_none() {
                    crate::unique_names::names_used(stmt, &aliases[module], &mut used);
                }
            }
        }
        let mut kept = HashSet::new();
        loop {
            let before = kept.len();
            for (module, ast) in asts.iter_mut().enumerate() {
                for stmt in &mut ast.stmts {
                    if let Some(key) = candidate(module, stmt)
                        && used.contains(&key.1)
                        && kept.insert(key)
                    {
                        crate::unique_names::names_used(stmt, &aliases[module], &mut used);
                    }
                }
            }
            if kept.len() == before {
                break;
            }
        }
        for (module, ast) in asts.iter_mut().enumerate() {
            ast.stmts.retain(|stmt| candidate(module, stmt).is_none_or(|key| kept.contains(&key)));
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
    let mut specializer = Specializer::default();
    let mut imports = vec![Imports::new()];
    loop {
        let mut analysis = nsl_semantic::analyze_with_import_context(
            ast,
            interner,
            &HashMap::new(),
            &nsl_semantic::ImportedParamNames::default(),
            &specializer.class_params,
            linear_types,
        );
        analysis.diagnostics.iter_mut().for_each(|d| specializer.explain(d, interner));
        if analysis.diagnostics.iter().any(|d| d.level == Level::Error) {
            return analysis;
        }
        if crate::unique_names::apply_rewrites(&mut ast.stmts, &analysis, interner) {
            continue;
        }
        let asts = std::slice::from_mut(&mut *ast);
        let calls = [std::mem::take(&mut analysis.model_calls)];
        if !specializer.apply(asts, &mut imports, &calls, interner) {
            for (_, mut refusal) in std::mem::take(&mut specializer.refused) {
                specializer.explain(&mut refusal, interner);
                analysis.diagnostics.push(refusal);
            }
            specializer.drop_unused(asts, &imports, interner);
            return analysis;
        }
    }
}
