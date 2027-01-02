//! A tensor parameter that its body binds again (`x = layer(x)`).
//!
//! A parameter is lent: nothing releases what its name holds, so such a body
//! stranded every tensor the name held after the first. The name takes a
//! reference of its own on entry instead, as after `let x = __x`, and is
//! released at each rebind and return.
//!
//! Not everything that holds a tensor counts it: the analyses that run before
//! the body is compiled still take the name for a parameter, which nothing
//! releases, and `reversed([s])` or a callee with an untyped parameter keeps a
//! handle with no reference of its own. So the name is only released where no
//! use of it, or of another name for its tensor, can leave such a holder
//! behind. Every other body keeps what it held, as before.
//!
//! The same proof lets a function returning a string, a list of numbers or the
//! like release its tensor locals (`state.plain_release`).

use std::collections::{HashMap, HashSet};

use cranelift_codegen::ir::types as cl_types;
use cranelift_frontend::{FunctionBuilder, Variable};
use nsl_ast::arena::AstArena;
use nsl_ast::decl::Param;
use nsl_ast::expr::{ExprKind, FStringPart, SubscriptKind};
use nsl_ast::{ExprId, SubscriptId};
use nsl_ast::operator::AssignOp;
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::StmtKind;
use nsl_ast::StmtId;
use nsl_ast::visitor::{walk_expr, walk_stmt, Visitor};
use nsl_ast::Symbol;
use nsl_semantic::types::{DType, Device, Shape, Type};

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::stmt::{holds_no_tensor_result, is_scalar_result};
use crate::tuple_ownership::unparen;

fn bare_name(arena: &AstArena, expr: ExprId) -> Option<Symbol> {
    let u = unparen(arena, expr);
    match *arena.expr_kind(u) {
        ExprKind::Ident(name) => Some(name),
        _ => None,
    }
}

impl Compiler<'_> {
    pub(crate) fn own_rebound_params(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        params: &[Param],
        body: &[StmtId],
    ) -> Result<(), CodegenError> {
        // Under linear types a binding moves its tensor instead, and a dtype
        // method's values are bits.
        if state.ownership.lowering.is_some()
            || self.features.linear_types_enabled
            || state.flags.in_dtype_method
        {
            return Ok(());
        }
        let returns_nothing = builder.func.signature.returns.is_empty();
        let owned: Vec<(Symbol, Variable, HashSet<Symbol>)> = {
            let bindings = self.scan_bindings(body);
            // A call of one of these runs what it holds.
            let locals: HashSet<Symbol> = bindings
                .sites
                .keys()
                .chain(&bindings.excluded)
                .copied()
                .chain(params.iter().map(|param| param.name))
                .chain(state.variables.keys().copied())
                .collect();
            let copies = self.copies(body);
            // The names that may not be released, and every name whose tensor
            // one of those is bound to.
            let mut held = self.names_a_use_keeps(&locals, body);
            held.extend(&bindings.excluded);
            held.extend(&bindings.unreferenced);
            let mut held = copies.sources_of(held);
            // Another parameter's name is not released either.
            for param in params {
                let sources = copies.sources_of([param.name]);
                held.extend(sources.into_iter().filter(|name| *name != param.name));
            }
            state.plain_release =
                bindings.sites.keys().copied().filter(|name| !held.contains(name)).collect();
            params
                .iter()
                .filter(|param| {
                    !param.is_variadic && self.declares_tensor(&self.arena, param.type_ann)
                })
                .map(|param| param.name)
                .filter_map(|name| {
                    let &(var, cl_types::I64) = state.variables.get(&name)? else {
                        return None;
                    };
                    if !state.plain_release.contains(&name) || !state.param_symbols.contains(&name) {
                        return None;
                    }
                    let names = copies.aliases_of(name);
                    self.every_exit_releases(body, &names, &state.plain_release, returns_nothing)
                        .then_some((name, var, names))
                })
                .collect()
        };
        for (name, var, names) in owned {
            state.rebound_params.extend(names);
            let value = builder.use_var(var);
            // An untyped caller may pass what is no tensor at all.
            self.compile_call_by_name(builder, "nsl_value_retain", &[value])?;
            state.param_symbols.remove(&name);
            state.owning_names.insert(name, true);
            // What the sweeps and rebinds go by.
            state.variable_types.insert(
                name,
                Type::Tensor { shape: Shape::unknown(), dtype: DType::Unknown, device: Device::Unknown },
            );
        }
        // Every other parameter the body binds again holds a borrow until it is.
        for param in params {
            if state.param_symbols.contains(&param.name) {
                self.note_slot(builder, state, param.name, true);
            }
        }
        Ok(())
    }

    /// The names whose own tensor `expr` may evaluate to: a name itself, and
    /// what hands back what it is given, as `x.contiguous()`, `x.to(..)`,
    /// `cast_like(x, y)` and `x.T` of a vector do.
    fn may_be(&self, expr: ExprId, out: &mut Vec<Symbol>) {
        let arena = self.arena.as_ref();
        let builtin = |callee: ExprId| {
            bare_name(arena, callee)
                .is_some_and(|name| crate::escape::may_return_argument(self.resolve_sym(name)))
        };
        let u = unparen(arena, expr);
        match *arena.expr_kind(u) {
            ExprKind::Ident(name) => out.push(name),
            ExprKind::MemberAccess { object, member } if self.resolve_sym(member) == "T" => {
                self.may_be(object, out)
            }
            ExprKind::Call { callee, args } => {
                let uc = unparen(arena, callee);
                match *arena.expr_kind(uc) {
                    ExprKind::MemberAccess { object, member }
                        if matches!(self.resolve_sym(member), "contiguous" | "to") =>
                    {
                        self.may_be(object, out)
                    }
                    _ if builtin(callee) => {
                        for arg in arena.args(args) {
                            self.may_be(arg.value, out);
                        }
                    }
                    _ => {}
                }
            }
            ExprKind::Pipe { left, right } => {
                let (callee, args_slice) = match *arena.expr_kind(right) {
                    ExprKind::Call { callee, args } => (callee, arena.args(args)),
                    _ => (right, &[][..]),
                };
                if builtin(callee) {
                    self.may_be(left, out);
                    for arg in args_slice {
                        self.may_be(arg.value, out);
                    }
                }
            }
            _ => {}
        }
    }

    /// Where `body` binds one name's tensor to another, as in `let y = x`.
    fn copies(&self, body: &[StmtId]) -> Copies {
        struct Find<'a, 'c>(&'a Compiler<'c>, Vec<(Symbol, Symbol)>);
        impl Find<'_, '_> {
            fn copy(&mut self, to: Symbol, value: ExprId) {
                let mut from = Vec::new();
                self.0.may_be(value, &mut from);
                self.1.extend(from.into_iter().map(|from| (from, to)));
            }
        }
        impl Visitor for Find<'_, '_> {
            fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
                match arena.stmt_kind(stmt) {
                    StmtKind::VarDecl { pattern, value: Some(value), .. } => {
                        if let PatternKind::Ident(to) = *arena.pattern_kind(*pattern) {
                            self.copy(to, *value);
                        }
                    }
                    StmtKind::Assign { target, op: AssignOp::Assign, value } => {
                        if let ExprKind::Ident(to) = *arena.expr_kind(*target) {
                            self.copy(to, *value);
                        }
                    }
                    _ => {}
                }
                walk_stmt(self, arena, stmt);
            }
        }
        let mut find = Find(self, Vec::new());
        for &stmt in body {
            find.visit_stmt(&self.arena, stmt);
        }
        let mut copies = Copies::default();
        for (from, to) in find.1 {
            copies.to.entry(from).or_default().push(to);
            copies.from.entry(to).or_default().push(from);
        }
        copies
    }

    /// The names whose tensor some use in `body` may leave a holder of.
    fn names_a_use_keeps(&self, locals: &HashSet<Symbol>, body: &[StmtId]) -> HashSet<Symbol> {
        let mut uses = Uses {
            compiler: self,
            locals,
            in_loop: false,
            captured: false,
            kept: HashSet::new(),
            keeps_all: false,
        };
        for &stmt in body {
            uses.visit_stmt(&self.arena, stmt);
        }
        if uses.keeps_all {
            uses.kept.extend(locals);
        }
        uses.kept
    }

    /// Whether every `return` of a body releases the locals `names`, as the
    /// `Return` arm of `compile_stmt` decides it.
    fn every_exit_releases(
        &self,
        body: &[StmtId],
        names: &HashSet<Symbol>,
        plain: &HashSet<Symbol>,
        returns_nothing: bool,
    ) -> bool {
        let mut exits = Exits {
            compiler: self,
            names,
            plain,
            returns_nothing,
            in_block: false,
            release: true,
        };
        for &stmt in body {
            exits.visit_stmt(&self.arena, stmt);
        }
        exits.release
    }
}

/// What a call runs, as far as whether it may keep an argument.
enum Runs<'t> {
    /// A builtin of this name.
    Builtin(&'t str),
    TensorMethod,
    /// A function or model method written in the program.
    Written { key: String },
    /// A function value, or anything else.
    Unknown,
}

/// The names each name's tensor is bound to, and the other way round.
#[derive(Default)]
struct Copies {
    to: HashMap<Symbol, Vec<Symbol>>,
    from: HashMap<Symbol, Vec<Symbol>>,
}

impl Copies {
    /// `name` and the names bound to its tensor, or to one of theirs.
    fn aliases_of(&self, name: Symbol) -> HashSet<Symbol> {
        Self::reach(&self.to, [name])
    }

    /// `names` and every name one of whose aliases is among them.
    fn sources_of(&self, names: impl IntoIterator<Item = Symbol>) -> HashSet<Symbol> {
        Self::reach(&self.from, names)
    }

    fn reach(
        edges: &HashMap<Symbol, Vec<Symbol>>,
        names: impl IntoIterator<Item = Symbol>,
    ) -> HashSet<Symbol> {
        let mut reached: HashSet<Symbol> = names.into_iter().collect();
        let mut work: Vec<Symbol> = reached.iter().copied().collect();
        while let Some(name) = work.pop() {
            for &next in edges.get(&name).into_iter().flatten() {
                if reached.insert(next) {
                    work.push(next);
                }
            }
        }
        reached
    }
}

/// Walks the uses of a body's tensors, by any name or expression that may give
/// one ([`Compiler::may_be`]). A use is safe where it keeps no handle: an
/// operand, an argument of a call that yields a tensor or a number and cannot
/// keep it, the object of a field or an element, a returned value, or another
/// name outside a loop. Any other place a name appears keeps it.
struct Uses<'a, 'c> {
    compiler: &'a Compiler<'c>,
    /// Every name the body or its parameters bind.
    locals: &'a HashSet<Symbol>,
    in_loop: bool,
    /// Inside a lambda or a comprehension, where no use is safe.
    captured: bool,
    kept: HashSet<Symbol>,
    /// A block that may keep any of them was met.
    keeps_all: bool,
}

impl<'a> Uses<'a, '_> {
    /// The names whose tensor `expr` may give.
    fn names_of(&self, expr: ExprId) -> Vec<Symbol> {
        let mut from = Vec::new();
        self.compiler.may_be(expr, &mut from);
        from
    }

    /// An expression in a place that keeps no handle to what it is.
    fn read(&mut self, arena: &AstArena, expr: ExprId) {
        if self.captured {
            self.visit_expr(arena, expr);
        } else {
            self.parts(arena, expr);
        }
    }

    /// `to = from` or `let to = from`. In a loop only the last reference taken
    /// is released, unless the name is its own.
    fn copy(&mut self, arena: &AstArena, to: Symbol, from: ExprId) {
        let sources = self.names_of(from);
        if self.in_loop && sources != [to] {
            self.kept.extend(sources);
        }
        self.read(arena, from);
    }

    /// Whether a value of this type can hold on to a tensor it was given: a
    /// tensor, a number and a string cannot, and a tuple of those takes its
    /// own references.
    fn keeps_no_handle(ty: &Type) -> bool {
        match ty {
            Type::Tuple(items) => items.iter().all(Self::keeps_no_handle),
            _ => ty.is_tensor() || is_scalar_result(ty) || matches!(ty, Type::Str),
        }
    }

    fn runs(&self, arena: &AstArena, callee: ExprId) -> Runs<'a> {
        let compiler = self.compiler;
        let callee = unparen(arena, callee);
        let method = |model: Symbol, name: &str, methods: &[(Symbol, Type)]| {
            if methods.iter().any(|(m, _)| compiler.resolve_sym(*m) == name) {
                let key = crate::escape::method_key(compiler.resolve_sym(model), name);
                Runs::Written { key }
            } else {
                Runs::Unknown
            }
        };
        // `m(x)` runs the model's `forward`.
        if let Type::Model { name, methods, .. } = compiler.node_type(arena.expr_id(callee)).strip_borrow() {
            return method(*name, "forward", methods);
        }
        match *arena.expr_kind(callee) {
            ExprKind::Ident(sym) => {
                let name = compiler.resolve_sym(sym);
                if self.locals.contains(&sym) || compiler.registry.nested_fns.contains(name) {
                    Runs::Unknown
                } else if !compiler.registry.functions.contains_key(name) {
                    Runs::Builtin(name)
                } else if compiler.types.struct_layouts.contains_key(name) {
                    Runs::Unknown
                } else {
                    Runs::Written { key: name.to_string() }
                }
            }
            ExprKind::MemberAccess { object, member } => {
                match compiler.node_type(arena.expr_id(object)).strip_borrow() {
                    Type::Model { name, methods, .. } => {
                        method(*name, compiler.resolve_sym(member), methods)
                    }
                    ty if ty.is_tensor() => Runs::TensorMethod,
                    _ => Runs::Unknown,
                }
            }
            _ => Runs::Unknown,
        }
    }

    fn call(&mut self, arena: &AstArena, result: ExprId, callee: ExprId, args: &[ExprId]) {
        let runs = self.runs(arena, callee);
        let uc = unparen(arena, callee);
        match *arena.expr_kind(uc) {
            ExprKind::MemberAccess { object, .. } => self.read(arena, object),
            _ => self.visit_expr(arena, callee),
        }
        let compiler = self.compiler;
        let keeps_none = Self::keeps_no_handle(compiler.node_type(arena.expr_id(result)));
        for (index, &arg) in args.iter().enumerate() {
            let lent = match &runs {
                Runs::Builtin(name) => {
                    (keeps_none || *name == "print") && crate::escape::keeps_no_argument(name)
                }
                Runs::TensorMethod => keeps_none,
                // One proven to keep nothing of it, nor to hand it back.
                Runs::Written { key } => {
                    keeps_none
                        && !compiler.escape.judges_nested_fns()
                        && compiler.escape.param_only_reads(key, index)
                        && compiler.library_reads(key, index)
                }
                Runs::Unknown => false,
            };
            let ua = unparen(arena, arg);
            match *arena.expr_kind(ua) {
                ExprKind::ListLiteral(items)
                    if lent && matches!(runs, Runs::Builtin("tensor_cat" | "cat" | "stack")) =>
                {
                    for &item in arena.exprs(items) {
                        self.read(arena, item);
                    }
                }
                _ if lent => self.read(arena, arg),
                _ => self.visit_expr(arena, arg),
            }
        }
    }

    fn subscript(&mut self, arena: &AstArena, index: SubscriptId) {
        match arena.subscript(index) {
            SubscriptKind::Index(at) => self.read(arena, *at),
            SubscriptKind::Slice { lower, upper, step } => {
                for bound in [*lower, *upper, *step].into_iter().flatten() {
                    self.read(arena, bound);
                }
            }
            SubscriptKind::MultiDim(parts) => {
                for &part in arena.subscript_slice(*parts) {
                    self.subscript(arena, part);
                }
            }
        }
    }
}

impl Visitor for Uses<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match arena.stmt_kind(stmt) {
            // A nested function reads none of these names.
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => {}
            StmtKind::VarDecl { pattern, value: Some(value), .. } => match *arena.pattern_kind(*pattern) {
                PatternKind::Ident(to) => self.copy(arena, to, *value),
                _ => self.visit_expr(arena, *value),
            },
            StmtKind::Assign { target, op, value } => match *arena.expr_kind(*target) {
                ExprKind::Ident(to) => {
                    if *op == AssignOp::Assign {
                        self.copy(arena, to, *value);
                    } else {
                        self.read(arena, *value);
                    }
                }
                _ => {
                    // A store into one of these tensors, or a store of one.
                    let mut root = *target;
                    while let ExprKind::Subscript { object, .. }
                    | ExprKind::MemberAccess { object, .. } = *arena.expr_kind(root)
                    {
                        root = object;
                    }
                    let stored_into = self.names_of(root);
                    self.kept.extend(stored_into);
                    self.visit_expr(arena, *target);
                    self.visit_expr(arena, *value);
                }
            },
            StmtKind::Return(Some(value)) => {
                let u = unparen(arena, *value);
                match *arena.expr_kind(u) {
                    ExprKind::TupleLiteral(items) => {
                        for &item in arena.exprs(items) {
                            self.read(arena, item);
                        }
                    }
                    _ => self.read(arena, *value),
                }
            }
            StmtKind::Expr(expr) => self.visit_expr(arena, *expr),
            StmtKind::For { iterable, body, .. } => {
                // A loop over a tensor holds it while it runs.
                if self.compiler.node_type(arena.expr_id(*iterable)).is_tensor() {
                    self.read(arena, *iterable);
                } else {
                    self.visit_expr(arena, *iterable);
                }
                let outer = std::mem::replace(&mut self.in_loop, true);
                self.visit_block(arena, body);
                self.in_loop = outer;
            }
            StmtKind::While { .. } | StmtKind::WhileLet { .. } => {
                let outer = std::mem::replace(&mut self.in_loop, true);
                walk_stmt(self, arena, stmt);
                self.in_loop = outer;
            }
            StmtKind::TrainBlock(_)
            | StmtKind::DistillBlock(_)
            | StmtKind::QuantBlock(_)
            | StmtKind::ServeBlock(_) => self.keeps_all = true,
            _ => walk_stmt(self, arena, stmt),
        }
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        // Reached other than through `read`: something may keep it.
        let reached = self.names_of(expr);
        self.kept.extend(reached);
        self.parts(arena, expr);
    }
}

impl Uses<'_, '_> {
    /// The uses inside `expr`, whatever becomes of its own value.
    fn parts(&mut self, arena: &AstArena, expr: ExprId) {
        match arena.expr_kind(expr) {
            ExprKind::Paren(inner) => self.read(arena, *inner),
            ExprKind::BinaryOp { left, right, .. } => {
                self.read(arena, *left);
                self.read(arena, *right);
            }
            ExprKind::UnaryOp { operand, .. } => self.read(arena, *operand),
            ExprKind::MemberAccess { object, .. } => self.read(arena, *object),
            ExprKind::Subscript { object, index } => {
                self.read(arena, *object);
                self.subscript(arena, *index);
            }
            ExprKind::Call { callee, args } => {
                let args: Vec<ExprId> = arena.args(*args).iter().map(|a| a.value).collect();
                self.call(arena, expr, *callee, &args);
            }
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match *arena.expr_kind(*right) {
                    ExprKind::Call { callee, args } => (callee, arena.args(args)),
                    _ => (*right, &[][..]),
                };
                let args: Vec<ExprId> =
                    std::iter::once(*left).chain(rest.iter().map(|a| a.value)).collect();
                self.call(arena, expr, callee, &args);
            }
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.read(arena, *condition);
                self.visit_expr(arena, *then_expr);
                self.visit_expr(arena, *else_expr);
            }
            ExprKind::FString(parts) => {
                for part in arena.fstring_parts(*parts) {
                    if let FStringPart::Expr(inner) = part {
                        self.read(arena, *inner);
                    }
                }
            }
            ExprKind::Lambda { .. } | ExprKind::ListComp { .. } => {
                let outer = std::mem::replace(&mut self.captured, true);
                walk_expr(self, arena, expr);
                self.captured = outer;
            }
            _ => walk_expr(self, arena, expr),
        }
    }
}

struct Exits<'a, 'c> {
    compiler: &'a Compiler<'c>,
    names: &'a HashSet<Symbol>,
    /// [`FuncState::plain_release`].
    plain: &'a HashSet<Symbol>,
    returns_nothing: bool,
    /// Inside a `grad`, `train` or `distill` block, where a `return` releases
    /// no locals.
    in_block: bool,
    release: bool,
}

impl Visitor for Exits<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match arena.stmt_kind(stmt) {
            StmtKind::Return(value) => {
                let releases = !self.in_block
                    && value.is_none_or(|value| {
                        let compiler = self.compiler;
                        let vid = arena.expr_id(value);
                        let ty = compiler.node_type(vid);
                        let own_tuple = compiler
                            .returns_own_tuple(value)
                            .then(|| compiler.stored_refs.borrowed_at_return(vid))
                            .flatten();
                        self.returns_nothing
                            || ty.is_tensor()
                            || is_scalar_result(ty)
                            || match own_tuple {
                                Some(kept) => kept.is_disjoint(self.names),
                                None => {
                                    holds_no_tensor_result(ty) && self.names.is_subset(self.plain)
                                }
                            }
                    });
                self.release &= releases;
            }
            // Their returns are their own.
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => {}
            StmtKind::GradBlock(_) | StmtKind::TrainBlock(_) | StmtKind::DistillBlock(_) => {
                let outer = std::mem::replace(&mut self.in_block, true);
                walk_stmt(self, arena, stmt);
                self.in_block = outer;
            }
            _ => walk_stmt(self, arena, stmt),
        }
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        // A lambda's body returns from the lambda.
        if !matches!(arena.expr_kind(expr), ExprKind::Lambda { .. }) {
            walk_expr(self, arena, expr);
        }
    }
}
