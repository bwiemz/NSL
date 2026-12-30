//! A tensor parameter that its body binds again (`x = layer(x)`).
//!
//! A parameter is lent: nothing releases what its name holds, so such a body
//! stranded every tensor the name held after the first. The name takes a
//! reference of its own on entry instead, as after `let x = __x`, and is
//! released at each rebind and return.
//!
//! The analyses that run before the body is compiled still take the name for a
//! parameter, which nothing releases, and so may give no reference to what
//! reads it: a list around it, a loop's name over that list, a closure. So the
//! name is only released where no use of it, or of another name for it, can
//! leave such a borrow behind. Every other body keeps what it held, as before.

use std::collections::HashSet;

use cranelift_codegen::ir::types as cl_types;
use cranelift_frontend::{FunctionBuilder, Variable};
use nsl_ast::decl::Param;
use nsl_ast::expr::{Arg, Expr, ExprKind, FStringPart, SubscriptKind};
use nsl_ast::operator::AssignOp;
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::visitor::{walk_expr, walk_stmt, Visitor};
use nsl_ast::Symbol;
use nsl_semantic::types::{DType, Device, Shape, Type};

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::stmt::is_scalar_result;
use crate::tuple_ownership::unparen;

fn bare_name(expr: &Expr) -> Option<Symbol> {
    match unparen(expr).kind {
        ExprKind::Ident(name) => Some(name),
        _ => None,
    }
}

impl Compiler<'_> {
    /// Call after [`Compiler::open_owned_slots`], which sets `owning_names`,
    /// and before the body is compiled. Records in `state.rebound_params` the
    /// parameters taken and the other names for them.
    pub(crate) fn own_rebound_params(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        params: &[Param],
        body: &[Stmt],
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
            params
                .iter()
                .filter(|param| !param.is_variadic && self.declares_tensor(param.type_ann.as_ref()))
                .map(|param| param.name)
                .filter_map(|name| {
                    let &(var, cl_types::I64) = state.variables.get(&name)? else {
                        return None;
                    };
                    if !bindings.sites.contains_key(&name) || !state.param_symbols.contains(&name) {
                        return None;
                    }
                    let names = aliases_of(name, body);
                    let taken = names.iter().all(|alias| {
                        !bindings.excluded.contains(alias)
                            && !bindings.unreferenced.contains(alias)
                            // Another parameter's name is not released.
                            && (*alias == name || params.iter().all(|p| p.name != *alias))
                    }) && self.uses_leave_nothing_behind(&names, &locals, body)
                        && self.every_exit_releases(body, &names, returns_nothing);
                    taken.then_some((name, var, names))
                })
                .collect()
        };
        for (name, var, names) in owned {
            state.rebound_params.extend(names);
            let value = builder.use_var(var);
            self.compile_call_by_name(builder, "nsl_tensor_retain", &[value])?;
            state.param_symbols.remove(&name);
            state.owning_names.insert(name, true);
            // What the sweeps and rebinds go by.
            state.variable_types.insert(
                name,
                Type::Tensor { shape: Shape::unknown(), dtype: DType::Unknown, device: Device::Unknown },
            );
        }
        Ok(())
    }

    fn uses_leave_nothing_behind(
        &self,
        names: &HashSet<Symbol>,
        locals: &HashSet<Symbol>,
        body: &[Stmt],
    ) -> bool {
        let mut uses =
            Uses { compiler: self, names, locals, in_loop: false, captured: false, safe: true };
        for stmt in body {
            uses.visit_stmt(stmt);
        }
        uses.safe
    }

    /// Whether every `return` of a body releases the locals `names`, as the
    /// `Return` arm of `compile_stmt` decides it.
    fn every_exit_releases(
        &self,
        body: &[Stmt],
        names: &HashSet<Symbol>,
        returns_nothing: bool,
    ) -> bool {
        let mut exits =
            Exits { compiler: self, names, returns_nothing, in_block: false, release: true };
        for stmt in body {
            exits.visit_stmt(stmt);
        }
        exits.release
    }
}

/// `name` and the names bound to it, or to one of those, as in `let y = x`.
fn aliases_of(name: Symbol, body: &[Stmt]) -> HashSet<Symbol> {
    struct Copies(Vec<(Symbol, Symbol)>);
    impl Visitor for Copies {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match &stmt.kind {
                StmtKind::VarDecl { pattern, value: Some(value), .. } => {
                    if let (PatternKind::Ident(to), Some(from)) = (&pattern.kind, bare_name(value)) {
                        self.0.push((*to, from));
                    }
                }
                StmtKind::Assign { target, op: AssignOp::Assign, value } => {
                    if let (ExprKind::Ident(to), Some(from)) = (&target.kind, bare_name(value)) {
                        self.0.push((*to, from));
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
    }
    let mut copies = Copies(Vec::new());
    for stmt in body {
        copies.visit_stmt(stmt);
    }
    let mut names = HashSet::from([name]);
    loop {
        let before = names.len();
        for &(to, from) in &copies.0 {
            if names.contains(&from) {
                names.insert(to);
            }
        }
        if names.len() == before {
            return names;
        }
    }
}

/// What a call runs, as far as whether it may keep an argument without a
/// reference of its own.
enum Runs<'t> {
    /// A builtin of this name.
    Builtin(&'t str),
    TensorMethod,
    /// A function or model method written in the program.
    Written { key: String, params: &'t [Type] },
    /// A function value, or anything else.
    Unknown,
}

/// Walks the uses of a parameter and its aliases. A use is safe where it keeps
/// no handle: an operand, an argument of a call that yields a tensor or a
/// number and cannot keep it, the object of a field or an element, a returned
/// value, or another name outside a loop. Any other place a name appears is
/// not.
struct Uses<'a, 'c> {
    compiler: &'a Compiler<'c>,
    names: &'a HashSet<Symbol>,
    /// Every name the body or its parameters bind.
    locals: &'a HashSet<Symbol>,
    in_loop: bool,
    /// Inside a lambda or a comprehension, where no use is safe.
    captured: bool,
    safe: bool,
}

impl<'a> Uses<'a, '_> {
    fn is_name(&self, expr: &Expr) -> bool {
        bare_name(expr).is_some_and(|name| self.names.contains(&name))
    }

    /// An expression in a place that keeps no handle to what it is.
    fn read(&mut self, expr: &Expr) {
        if self.captured || !self.is_name(expr) {
            self.visit_expr(expr);
        }
    }

    /// `to = from` or `let to = from`. In a loop only the last reference taken
    /// is released, unless the name is its own.
    fn copy(&mut self, to: Symbol, from: &Expr) {
        if self.is_name(from) {
            self.safe &= !self.in_loop || bare_name(from) == Some(to);
        } else {
            self.visit_expr(from);
        }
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

    fn runs(&self, callee: &Expr) -> Runs<'a> {
        let compiler = self.compiler;
        let callee = unparen(callee);
        let method = |model: Symbol, name: &str, methods: &'a [(Symbol, Type)]| {
            match methods.iter().find(|(m, _)| compiler.resolve_sym(*m) == name) {
                Some((_, Type::Function { params, .. })) => Runs::Written {
                    key: crate::escape::method_key(compiler.resolve_sym(model), name),
                    params,
                },
                _ => Runs::Unknown,
            }
        };
        // `m(x)` runs the model's `forward`.
        if let Type::Model { name, methods, .. } = compiler.node_type(callee.id).strip_borrow() {
            return method(*name, "forward", methods);
        }
        match &callee.kind {
            ExprKind::Ident(sym) => {
                let name = compiler.resolve_sym(*sym);
                if self.locals.contains(sym) || compiler.registry.nested_fns.contains(name) {
                    Runs::Unknown
                } else if !compiler.registry.functions.contains_key(name) {
                    Runs::Builtin(name)
                } else {
                    match compiler.node_type(callee.id) {
                        Type::Function { params, .. }
                            if !compiler.types.struct_layouts.contains_key(name) =>
                        {
                            Runs::Written { key: name.to_string(), params }
                        }
                        _ => Runs::Unknown,
                    }
                }
            }
            ExprKind::MemberAccess { object, member } => {
                match compiler.node_type(object.id).strip_borrow() {
                    Type::Model { name, methods, .. } => {
                        method(*name, compiler.resolve_sym(*member), methods)
                    }
                    ty if ty.is_tensor() => Runs::TensorMethod,
                    _ => Runs::Unknown,
                }
            }
            _ => Runs::Unknown,
        }
    }

    fn call(&mut self, result: &Expr, callee: &Expr, args: &[&Expr]) {
        let runs = self.runs(callee);
        match &unparen(callee).kind {
            ExprKind::MemberAccess { object, .. } => self.read(object),
            _ => self.visit_expr(callee),
        }
        let compiler = self.compiler;
        let keeps_none = Self::keeps_no_handle(compiler.node_type(result.id));
        for (index, &arg) in args.iter().enumerate() {
            let lent = match &runs {
                Runs::Builtin(name) => {
                    (keeps_none || *name == "print")
                        && !crate::escape::RETAINING_BUILTINS.contains(name)
                }
                Runs::TensorMethod => keeps_none,
                // A parameter declared a tensor takes its own reference to
                // what its function keeps, unless it hands it on to one that
                // takes none.
                Runs::Written { key, params } => {
                    keeps_none
                        && !compiler.keeps_untyped
                        && params.get(index).is_some_and(Type::is_tensor)
                        && !compiler.escape.param_reaches_value(key, index)
                }
                Runs::Unknown => false,
            };
            match &unparen(arg).kind {
                ExprKind::ListLiteral(items)
                    if lent && matches!(runs, Runs::Builtin("tensor_cat" | "stack")) =>
                {
                    items.iter().for_each(|item| self.read(item));
                }
                _ if lent => self.read(arg),
                _ => self.visit_expr(arg),
            }
        }
    }

    fn subscript(&mut self, index: &SubscriptKind) {
        match index {
            SubscriptKind::Index(at) => self.read(at),
            SubscriptKind::Slice { lower, upper, step } => {
                for bound in [lower, upper, step].into_iter().flatten() {
                    self.read(bound);
                }
            }
            SubscriptKind::MultiDim(parts) => parts.iter().for_each(|part| self.subscript(part)),
        }
    }
}

impl Visitor for Uses<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            // A nested function reads none of these names.
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => {}
            StmtKind::VarDecl { pattern, value: Some(value), .. } => match pattern.kind {
                PatternKind::Ident(to) => self.copy(to, value),
                _ => self.visit_expr(value),
            },
            StmtKind::Assign { target, op, value } => match target.kind {
                ExprKind::Ident(to) => {
                    if *op == AssignOp::Assign {
                        self.copy(to, value);
                    } else {
                        self.read(value);
                    }
                }
                _ => {
                    // A store into one of these tensors, or a store of one.
                    let mut root = target;
                    while let ExprKind::Subscript { object, .. }
                    | ExprKind::MemberAccess { object, .. } = &root.kind
                    {
                        root = object;
                    }
                    self.safe &= !self.is_name(root);
                    self.visit_expr(target);
                    self.visit_expr(value);
                }
            },
            StmtKind::Return(Some(value)) => match &unparen(value).kind {
                ExprKind::TupleLiteral(items) => items.iter().for_each(|item| self.read(item)),
                _ => self.read(value),
            },
            StmtKind::Expr(expr) => self.visit_expr(expr),
            StmtKind::For { iterable, body, .. } => {
                // A loop over a tensor holds it while it runs.
                if !(self.is_name(iterable) && self.compiler.node_type(iterable.id).is_tensor()) {
                    self.visit_expr(iterable);
                }
                let outer = std::mem::replace(&mut self.in_loop, true);
                self.visit_block(body);
                self.in_loop = outer;
            }
            StmtKind::While { .. } | StmtKind::WhileLet { .. } => {
                let outer = std::mem::replace(&mut self.in_loop, true);
                walk_stmt(self, stmt);
                self.in_loop = outer;
            }
            // Blocks that name things other than by an expression the walk
            // reaches.
            StmtKind::TrainBlock(_)
            | StmtKind::DistillBlock(_)
            | StmtKind::QuantBlock(_)
            | StmtKind::ServeBlock(_) => self.safe = false,
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            // Reached other than through `read`: something may keep it.
            ExprKind::Ident(name) => self.safe &= !self.names.contains(name),
            ExprKind::BinaryOp { left, right, .. } => {
                self.read(left);
                self.read(right);
            }
            ExprKind::UnaryOp { operand, .. } => self.read(operand),
            ExprKind::MemberAccess { object, .. } => self.read(object),
            ExprKind::Subscript { object, index } => {
                self.read(object);
                self.subscript(index);
            }
            ExprKind::Call { callee, args } => {
                let args: Vec<&Expr> = args.iter().map(|Arg { value, .. }| value).collect();
                self.call(expr, callee, &args);
            }
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match &right.kind {
                    ExprKind::Call { callee, args } => (callee.as_ref(), args.as_slice()),
                    _ => (right.as_ref(), &[][..]),
                };
                let args: Vec<&Expr> =
                    std::iter::once(left.as_ref()).chain(rest.iter().map(|a| &a.value)).collect();
                self.call(expr, callee, &args);
            }
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.read(condition);
                self.visit_expr(then_expr);
                self.visit_expr(else_expr);
            }
            ExprKind::FString(parts) => {
                for part in parts {
                    if let FStringPart::Expr(inner) = part {
                        self.read(inner);
                    }
                }
            }
            ExprKind::Lambda { .. } | ExprKind::ListComp { .. } => {
                let outer = std::mem::replace(&mut self.captured, true);
                walk_expr(self, expr);
                self.captured = outer;
            }
            _ => walk_expr(self, expr),
        }
    }
}

struct Exits<'a, 'c> {
    compiler: &'a Compiler<'c>,
    names: &'a HashSet<Symbol>,
    returns_nothing: bool,
    /// Inside a `grad`, `train` or `distill` block, where a `return` releases
    /// no locals.
    in_block: bool,
    release: bool,
}

impl Visitor for Exits<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Return(value) => {
                let releases = !self.in_block
                    && value.as_ref().is_none_or(|value| {
                        let compiler = self.compiler;
                        let ty = compiler.node_type(value.id);
                        self.returns_nothing
                            || ty.is_tensor()
                            || is_scalar_result(ty)
                            || (compiler.returns_own_tuple(value)
                                && compiler
                                    .stored_refs
                                    .borrowed_at_return(value.id)
                                    .is_some_and(|kept| kept.is_disjoint(self.names)))
                    });
                self.release &= releases;
            }
            // Their returns are their own.
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => {}
            StmtKind::GradBlock(_) | StmtKind::TrainBlock(_) | StmtKind::DistillBlock(_) => {
                let outer = std::mem::replace(&mut self.in_block, true);
                walk_stmt(self, stmt);
                self.in_block = outer;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        // A lambda's body returns from the lambda.
        if !matches!(expr.kind, ExprKind::Lambda { .. }) {
            walk_expr(self, expr);
        }
    }
}
