//! Which values a program puts into a container that outlives their owner.
//!
//! A struct, model, list or dict holds a tensor's handle. A tensor computed
//! in place (`Box(t=x * 2.0)`) has to be moved into the container. A named
//! one needs a reference of its own when the container outlives the name,
//! which releases its reference when it is rebound or its loop iteration
//! ends. Codegen cannot see either at the store, so this pass answers:
//!
//! * [`StoredRefs::keeps`]: the call leaves this argument in what it returns
//!   (a constructor, or `fn wrap(p): return Box(t=p)`) with no reference of
//!   its own.
//! * [`StoredRefs::outlives`]: this element is in a container that is
//!   appended, stored or assigned somewhere, or one that is read after the
//!   element's name is rebound.
//!
//! * [`StoredRefs::field_reassigned`]: some statement stores into a field of
//!   this name, which releases the tensor the field held.
//!
//! A callee that appends its parameter, or stores it in a field, takes the
//! reference there, so it does not `keep` it. A container handed to such a
//! callee does outlive its elements' names. A reference taken for a
//! container that is later dropped is never released, so both answers are
//! "no" unless the program shows otherwise.

use std::collections::{HashMap, HashSet};

use nsl_ast::decl::{FnDef, ModelDef, ModelMember};
use nsl_ast::expr::{Expr, ExprKind};
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::visitor::{Visitor, walk_expr, walk_stmt};
use nsl_ast::{NodeId, Symbol};

use crate::escape::method_key;

#[derive(Debug, Clone, Default)]
struct Callee {
    /// 1 for a method, whose first parameter is the receiver.
    offset: usize,
    /// Parameters the value it returns holds.
    kept: Vec<bool>,
    /// Parameters it appends or stores somewhere.
    stored: Vec<bool>,
}

impl Callee {
    fn new(params: Vec<String>) -> Self {
        let offset = usize::from(params.first().is_some_and(|p| p == "self"));
        let kept = vec![false; params.len()];
        let stored = kept.clone();
        Callee { offset, kept, stored }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StoredRefs {
    callees: HashMap<String, Callee>,
    /// Struct and model names. One without an entry in `callees` keeps
    /// every argument.
    constructors: HashSet<String>,
    outlives: HashSet<NodeId>,
    /// Field names a statement of the program assigns to.
    reassigned_fields: HashSet<String>,
}

/// What [`StoredRefs::analyze`] reads.
pub struct Program<'a> {
    /// The function and method bodies of the module being compiled, by the
    /// name a call reaches them by (`Model::method` for a method).
    pub local: HashMap<String, &'a FnDef>,
    /// The same for imported modules.
    pub imported: HashMap<String, &'a FnDef>,
    /// The top-level statements of the module being compiled.
    pub stmts: &'a [Stmt],
    /// The models that module declares.
    pub models: Vec<&'a ModelDef>,
    /// Every struct and model name in the program.
    pub constructors: HashSet<String>,
}

impl StoredRefs {
    /// Whether the call to `callee` leaves its argument number `arg` in the
    /// value it returns. A named argument is bound by its position too.
    pub fn keeps(&self, callee: &str, arg: usize) -> bool {
        match self.callees.get(callee) {
            Some(info) => info.kept.get(arg + info.offset).copied().unwrap_or(false),
            None => self.constructors.contains(callee),
        }
    }

    /// Whether the container this element expression is in may outlive the
    /// name the element is read from.
    pub fn outlives(&self, element: NodeId) -> bool {
        self.outlives.contains(&element)
    }

    /// Whether the program stores into a field named `field`, on any object.
    pub fn field_reassigned(&self, field: &str) -> bool {
        self.reassigned_fields.contains(field)
    }

    pub fn analyze(program: Program<'_>, resolve: &dyn Fn(Symbol) -> String) -> Self {
        let Program { local, imported, stmts, models, constructors } = program;
        let mut refs = StoredRefs {
            constructors,
            ..StoredRefs::default()
        };
        let mut bodies = vec![Body {
            key: None,
            local: true,
            params: Vec::new(),
            facts: Facts::of(stmts, resolve),
        }];
        for (is_local, defs) in [(false, &imported), (true, &local)] {
            for (key, def) in defs {
                let params = def.params.iter().map(|p| resolve(p.name)).collect();
                refs.callees.insert(key.clone(), Callee::new(params));
                bodies.push(Body {
                    key: Some(key.clone()),
                    local: is_local,
                    params: def.params.iter().map(|p| p.name).collect(),
                    facts: Facts::of(&def.body.stmts, resolve),
                });
            }
        }
        for body in &bodies {
            refs.reassigned_fields.extend(body.facts.assigned_fields.iter().map(|&f| resolve(f)));
        }
        // A model's constructor stores the values of its field initializers.
        for model in &models {
            let params: Vec<String> = model.params.iter().map(|p| resolve(p.name)).collect();
            let mut callee = Callee::new(params.clone());
            let mut facts = Facts::default();
            for member in &model.members {
                match member {
                    ModelMember::LayerDecl { init: Some(init), .. } => {
                        facts.fields.push(init.clone());
                    }
                    // A field with no initializer takes the parameter of its name.
                    ModelMember::LayerDecl { name, init: None, .. } => {
                        let field = resolve(*name);
                        if let Some(i) = params.iter().position(|p| *p == field) {
                            callee.kept[i] = true;
                        }
                    }
                    ModelMember::Method(..) => {}
                }
            }
            refs.callees.insert(resolve(model.name), callee);
            bodies.push(Body {
                key: Some(resolve(model.name)),
                local: true,
                params: model.params.iter().map(|p| p.name).collect(),
                facts,
            });
        }

        // What a body keeps depends on what the functions it calls keep.
        loop {
            let mut changed = false;
            let mut outlives = HashSet::new();
            let mut found = Vec::new();
            for body in &bodies {
                let walk = Walk {
                    refs: &refs,
                    facts: &body.facts,
                    resolve,
                };
                let mut returned = Marks::default();
                for expr in &body.facts.returned {
                    walk.value(expr, &mut returned);
                }
                for expr in &body.facts.fields {
                    walk.hold(expr, &mut returned);
                }
                let mut kept = Marks::default();
                for expr in &body.facts.stored {
                    walk.value(expr, &mut kept);
                }
                for expr in &body.facts.appended {
                    walk.hold(expr, &mut kept);
                }
                // A container handed to a function that stores it is kept.
                for (callee, args) in &body.facts.calls {
                    for key in walk.callee_keys(callee) {
                        let Some(info) = refs.callees.get(&key) else {
                            continue;
                        };
                        for (i, arg) in args.iter().enumerate() {
                            if info.stored.get(i + info.offset).copied().unwrap_or(false) {
                                walk.value(arg, &mut kept);
                            }
                        }
                    }
                }
                // What is stored, before the names rebinding adds: a name
                // only read after a rebind is not one the body gives away.
                let stored: HashSet<Symbol> = kept.held.union(&kept.seen).copied().collect();
                walk.rebound(&mut kept);
                if body.local {
                    outlives.extend(kept.elements);
                }
                if let Some(key) = &body.key {
                    let kept_params: Vec<bool> =
                        body.params.iter().map(|p| returned.held.contains(p)).collect();
                    let stored_params: Vec<bool> =
                        body.params.iter().map(|p| stored.contains(p)).collect();
                    found.push((key.clone(), kept_params, stored_params));
                }
            }
            for (key, kept, stored) in found {
                let Some(callee) = refs.callees.get_mut(&key) else {
                    continue;
                };
                for (flags, new) in [(&mut callee.kept, kept), (&mut callee.stored, stored)] {
                    for (flag, new) in flags.iter_mut().zip(new) {
                        changed |= new && !*flag;
                        *flag |= new;
                    }
                }
            }
            if !changed {
                refs.outlives = outlives;
                return refs;
            }
        }
    }
}

struct Body {
    key: Option<String>,
    /// Written in the module being compiled, so its node ids are the ones
    /// codegen asks about.
    local: bool,
    params: Vec<Symbol>,
    facts: Facts,
}

/// The places in one body where a value goes somewhere.
#[derive(Default)]
struct Facts {
    returned: Vec<Expr>,
    /// Assigned to a name, field or element that already exists.
    stored: Vec<Expr>,
    /// The fields assigned to.
    assigned_fields: Vec<Symbol>,
    /// Passed to `append`, `push` or `insert`.
    appended: Vec<Expr>,
    /// A model's field initializers.
    fields: Vec<Expr>,
    /// Every call: what is called, and its arguments.
    calls: Vec<(Expr, Vec<Expr>)>,
    /// What each name is bound to.
    bound: HashMap<Symbol, Vec<Expr>>,
    /// Each `let name = value`, and where it starts.
    lets: Vec<(Symbol, Expr, u32)>,
    /// Where each name is assigned again: each statement's start and end.
    reassigned: HashMap<Symbol, Vec<(u32, u32)>>,
    /// The start and end of each loop.
    loops: Vec<(u32, u32)>,
    /// The last place each name is read.
    last_read: HashMap<Symbol, u32>,
}

impl Facts {
    fn of(stmts: &[Stmt], resolve: &dyn Fn(Symbol) -> String) -> Self {
        let mut collect = Collect {
            facts: Facts::default(),
            resolve,
        };
        for stmt in stmts {
            collect.visit_stmt(stmt);
        }
        collect.facts
    }
}

struct Collect<'r> {
    facts: Facts,
    resolve: &'r dyn Fn(Symbol) -> String,
}

impl Visitor for Collect<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            // Bodies of their own.
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => return,
            StmtKind::Decorated { stmt: inner, .. }
                if matches!(inner.kind, StmtKind::FnDef(_) | StmtKind::ModelDef(_)) =>
            {
                return;
            }
            StmtKind::VarDecl { pattern, value: Some(value), .. } => {
                if let PatternKind::Ident(name) = pattern.kind {
                    self.facts.bound.entry(name).or_default().push(value.clone());
                    self.facts.lets.push((name, value.clone(), stmt.span.start.0));
                }
            }
            StmtKind::Assign { target, value, .. } => {
                if let ExprKind::Ident(name) = target.kind {
                    self.facts.bound.entry(name).or_default().push(value.clone());
                    self.facts
                        .reassigned
                        .entry(name)
                        .or_default()
                        .push((stmt.span.start.0, stmt.span.end.0));
                }
                if let ExprKind::MemberAccess { member, .. } = target.kind {
                    self.facts.assigned_fields.push(member);
                }
                self.facts.stored.push(value.clone());
            }
            StmtKind::Return(Some(value)) => self.facts.returned.push(value.clone()),
            StmtKind::For { .. } | StmtKind::While { .. } | StmtKind::WhileLet { .. } => {
                self.facts.loops.push((stmt.span.start.0, stmt.span.end.0));
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Ident(name) => {
                let last = self.facts.last_read.entry(*name).or_insert(0);
                *last = (*last).max(expr.span.start.0);
            }
            ExprKind::Call { callee, args } => {
                let args: Vec<Expr> = args.iter().map(|a| a.value.clone()).collect();
                if let ExprKind::MemberAccess { member, .. } = &callee.kind
                    && is_store_method(&(self.resolve)(*member))
                {
                    self.facts.appended.extend(args);
                } else {
                    self.facts.calls.push((callee.as_ref().clone(), args));
                }
            }
            // `x |> f(y)` is `f(x, y)`. (The `f(y)` inside is visited as a
            // call too; storing functions rarely sit in a pipe.)
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match &right.kind {
                    ExprKind::Call { callee, args } => (callee.as_ref(), args.as_slice()),
                    _ => (right.as_ref(), &[][..]),
                };
                let args = std::iter::once(left.as_ref())
                    .chain(rest.iter().map(|a| &a.value))
                    .cloned()
                    .collect();
                self.facts.calls.push((callee.clone(), args));
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// The names an expression mentions.
struct Names(Vec<Expr>);

impl Visitor for Names {
    fn visit_expr(&mut self, expr: &Expr) {
        if matches!(expr.kind, ExprKind::Ident(_)) {
            self.0.push(expr.clone());
        }
        walk_expr(self, expr);
    }
}

fn is_store_method(name: &str) -> bool {
    matches!(name, "append" | "push" | "insert")
}

#[derive(Default)]
struct Marks {
    /// Element expressions of the containers reached.
    elements: HashSet<NodeId>,
    /// Names that are elements of them.
    held: HashSet<Symbol>,
    seen: HashSet<Symbol>,
}

struct Walk<'b> {
    refs: &'b StoredRefs,
    facts: &'b Facts,
    resolve: &'b dyn Fn(Symbol) -> String,
}

impl Walk<'_> {
    /// `expr` is stored in a container.
    fn hold(&self, expr: &Expr, marks: &mut Marks) {
        marks.elements.insert(expr.id);
        match &expr.kind {
            ExprKind::Paren(inner) => self.hold(inner, marks),
            ExprKind::Ident(name) => {
                if marks.held.insert(*name) {
                    for value in self.facts.bound.get(name).into_iter().flatten() {
                        self.hold(value, marks);
                    }
                }
            }
            _ => self.value(expr, marks),
        }
    }

    /// The value of `expr` goes where `marks` says: find what it contains.
    fn value(&self, expr: &Expr, marks: &mut Marks) {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if !marks.seen.insert(*name) {
                    return;
                }
                for value in self.facts.bound.get(name).into_iter().flatten() {
                    self.value(value, marks);
                }
            }
            ExprKind::ListLiteral(items) => {
                for item in items {
                    self.hold(item, marks);
                }
            }
            ExprKind::DictLiteral(pairs) => {
                for (_, value) in pairs {
                    self.hold(value, marks);
                }
            }
            // A tuple takes its own references; a container inside it does not.
            ExprKind::TupleLiteral(items) => {
                for item in items {
                    self.value(item, marks);
                }
            }
            ExprKind::ListComp { element, .. } => self.hold(element, marks),
            // A closure may outlive this body, and with it the containers it
            // captured or builds.
            ExprKind::Lambda { body, .. } => {
                self.value(body, marks);
                let mut names = Names(Vec::new());
                names.visit_expr(body);
                for name in &names.0 {
                    self.value(name, marks);
                }
            }
            ExprKind::Paren(inner) => self.value(inner, marks),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.value(then_expr, marks);
                self.value(else_expr, marks);
            }
            ExprKind::Call { callee, args } => {
                self.arguments(callee, args.iter().map(|a| &a.value), marks);
            }
            // `x |> f(y)` is `f(x, y)`.
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match &right.kind {
                    ExprKind::Call { callee, args } => (callee.as_ref(), args.as_slice()),
                    _ => (right.as_ref(), &[][..]),
                };
                let args = std::iter::once(left.as_ref()).chain(rest.iter().map(|a| &a.value));
                self.arguments(callee, args, marks);
            }
            _ => {}
        }
    }

    /// The functions a call to `callee` may reach.
    fn callee_keys(&self, callee: &Expr) -> Vec<String> {
        match &callee.kind {
            ExprKind::Ident(sym) => vec![(self.resolve)(*sym)],
            // Every model's method of that name, or else `module.function`.
            // `append` and its like are stores of their own.
            ExprKind::MemberAccess { member, .. } => {
                let method = (self.resolve)(*member);
                if is_store_method(&method) {
                    return Vec::new();
                }
                let suffix = method_key("", &method);
                let mut keys: Vec<String> = self
                    .refs
                    .callees
                    .keys()
                    .filter(|k| k.ends_with(&suffix))
                    .cloned()
                    .collect();
                if keys.is_empty() {
                    keys.push(method);
                }
                keys
            }
            _ => Vec::new(),
        }
    }

    /// The arguments of a call that the value it returns holds.
    fn arguments<'e>(
        &self,
        callee: &Expr,
        args: impl Iterator<Item = &'e Expr>,
        marks: &mut Marks,
    ) {
        let keys = self.callee_keys(callee);
        for (i, arg) in args.enumerate() {
            if keys.iter().any(|key| self.refs.keeps(key, i)) {
                self.hold(arg, marks);
            }
        }
    }

    /// `let s = Box(t=w)` followed by `w = ...` and then a read of `s`: the
    /// rebind releases `w`'s reference while `s` still holds the tensor.
    fn rebound(&self, kept: &mut Marks) {
        if self.facts.reassigned.is_empty() {
            return;
        }
        for (name, value, bound_at) in &self.facts.lets {
            let Some(&read) = self.facts.last_read.get(name) else {
                continue;
            };
            let mut inside = Marks::default();
            self.value(value, &mut inside);
            let stale = inside.held.iter().any(|held| {
                let assignments = self.facts.reassigned.get(held).into_iter().flatten();
                assignments.into_iter().any(|&(start, end)| {
                    // Between the `let` and the read, or anywhere in a loop
                    // that reads a container made before it.
                    (start >= *bound_at && end <= read)
                        || self.facts.loops.iter().any(|&(from, to)| {
                            let inside_loop = |at: u32| from <= at && at < to;
                            inside_loop(start) && inside_loop(read) && !inside_loop(*bound_at)
                        })
                })
            });
            if stale {
                self.value(value, kept);
            }
        }
    }
}
