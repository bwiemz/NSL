//! Which names own their tensor on every path.
//!
//! Codegen gives a name one variable for the whole function and keeps one
//! fact about it: whether it holds a reference of its own or a borrow (a
//! parameter, a model field, a list element). The fact is updated in the
//! order the statements are compiled, so where a name is bound in more than
//! one place and one of them is under an `if`, `match` or loop, the paths that
//! meet afterwards can disagree and the one compiled last wins. A borrow taken
//! for owned frees the lender's tensor; an owned value taken for a borrow is
//! never freed.
//!
//! Such a name takes a reference at every binding, so there is one answer. A
//! reference is not a copy: the name still is the parameter or the weight it
//! was bound to, on the tape too.

use std::collections::{HashMap, HashSet};

use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::InstBuilder;
use cranelift_frontend::{FunctionBuilder, Variable};
use nsl_ast::decl::Param;
use nsl_ast::expr::{Expr, ExprKind, FStringPart, MatchArm, SubscriptKind};
use nsl_ast::operator::BinOp;
use nsl_ast::pattern::{Pattern, PatternKind};
use nsl_ast::stmt::{Block, Stmt, StmtKind};
use nsl_ast::visitor::{walk_block, walk_expr, walk_stmt, Visitor};
use nsl_ast::Symbol;
use nsl_semantic::types::{DType, Device, Shape, Type};

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::stmt::is_scalar_result;
use crate::tuple_ownership::unparen;

struct Scan<'a, 'c> {
    compiler: &'a Compiler<'c>,
    /// Statements that bind each name.
    sites: HashMap<Symbol, u32>,
    /// Names bound where only some paths, or each iteration, go.
    conditional: HashSet<Symbol>,
    /// Names a pattern, a parameter or a nested function binds, and names
    /// that hold something other than a tensor somewhere.
    excluded: HashSet<Symbol>,
    /// Names some statement binds to a tensor without a reference for them.
    unreferenced: HashSet<Symbol>,
    depth: usize,
}

impl Scan<'_, '_> {
    /// `name = value`, by a `let` or an assignment.
    fn bind_value(&mut self, name: Symbol, value: &Expr, tensor: bool) {
        // A name, an element and a model's field get a reference at the
        // binding; other forms have one or not as they are.
        let referenced = match &unparen(value).kind {
            ExprKind::Ident(_) | ExprKind::Subscript { .. } => true,
            ExprKind::MemberAccess { object, .. }
                if matches!(self.compiler.node_type(object.id), Type::Model { .. }) =>
            {
                true
            }
            _ => self.compiler.loop_binding_rhs_is_owning(None, value),
        };
        if !referenced {
            self.unreferenced.insert(name);
        }
        self.bind(name, tensor);
    }

    fn bind(&mut self, name: Symbol, tensor: bool) {
        *self.sites.entry(name).or_default() += 1;
        if self.depth > 0 {
            self.conditional.insert(name);
        }
        if !tensor {
            self.excluded.insert(name);
        }
    }

    fn exclude(&mut self, pattern: &Pattern) {
        let mut names = HashSet::new();
        self.compiler.collect_pattern_bound_symbols(pattern, &mut names);
        self.excluded.extend(names);
    }

    fn under_control(&mut self, walk: impl FnOnce(&mut Self)) {
        self.depth += 1;
        walk(self);
        self.depth -= 1;
    }
}

impl Visitor for Scan<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, value, .. } => {
                match &pattern.kind {
                    PatternKind::Ident(name) => {
                        if let Some(value) = value {
                            let tensor = self.compiler.node_type(value.id).is_tensor();
                            self.bind_value(*name, value, tensor);
                        }
                    }
                    PatternKind::Tuple(parts) | PatternKind::List(parts) => {
                        let ty = value.as_ref().map(|v| self.compiler.node_type(v.id));
                        let mut leaves = Vec::new();
                        crate::tuple_ownership::pattern_leaves(
                            self.compiler,
                            parts,
                            ty,
                            &mut leaves,
                        );
                        for (name, id, ty) in leaves {
                            if !self.compiler.stored_refs.releases_on_rebind(id) {
                                self.unreferenced.insert(name);
                            }
                            self.bind(name, ty.is_some_and(|t| t.is_tensor()));
                        }
                    }
                    _ => self.exclude(pattern),
                }
                if let Some(value) = value {
                    self.visit_expr(value);
                }
            }
            StmtKind::Assign { target, op, value } => {
                if let ExprKind::Ident(name) = &target.kind {
                    // `a += 1` is typed by its target, and makes a new tensor.
                    if op.binary().is_some() {
                        self.bind(*name, self.compiler.node_type(target.id).is_tensor());
                    } else {
                        let tensor = self.compiler.node_type(value.id).is_tensor();
                        self.bind_value(*name, value, tensor);
                    }
                }
                self.visit_expr(target);
                self.visit_expr(value);
            }
            StmtKind::If { .. } | StmtKind::While { .. } | StmtKind::Match { .. } => {
                self.under_control(|scan| walk_stmt(scan, stmt));
            }
            StmtKind::For { pattern, .. } | StmtKind::WhileLet { pattern, .. } => {
                self.exclude(pattern);
                self.under_control(|scan| walk_stmt(scan, stmt));
            }
            // A train or distill block's body runs once a step.
            StmtKind::TrainBlock(_) | StmtKind::DistillBlock(_) => {
                self.under_control(|scan| walk_stmt(scan, stmt));
            }
            StmtKind::GradBlock(grad) => {
                if let Some(Pattern { kind: PatternKind::Tuple(parts), .. }) = &grad.outputs {
                    for part in parts {
                        if let PatternKind::Ident(name) = part.kind {
                            if !self.compiler.stored_refs.releases_on_rebind(part.id) {
                                self.unreferenced.insert(name);
                            }
                            self.bind(name, true);
                        }
                    }
                }
                self.visit_expr(&grad.targets);
                walk_block(self, &grad.body);
            }
            // Their bodies are other functions'.
            StmtKind::FnDef(def) => {
                self.excluded.insert(def.name);
            }
            StmtKind::ModelDef(_) => {}
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Lambda { .. } => {}
            // The branches of an `if` expression are blocks, which may rebind.
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.visit_expr(condition);
                self.under_control(|scan| {
                    scan.visit_expr(then_expr);
                    scan.visit_expr(else_expr);
                });
            }
            _ => walk_expr(self, expr),
        }
    }

    /// Patterns of comprehensions, `match` arms and the like.
    fn visit_pattern(&mut self, pattern: &Pattern) {
        self.exclude(pattern);
    }
}

struct Exits<'a, 'c> {
    compiler: &'a Compiler<'c>,
    name: Symbol,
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
                                    .is_some_and(|kept| !kept.contains(&self.name)))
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

/// Looks for a use of `name` that may leave its value somewhere: bound,
/// returned, stored, captured or passed to a function. An operand, a receiver,
/// an iterable and a value that is only printed are read and left behind.
struct Keeps<'a, 'c> {
    compiler: &'a Compiler<'c>,
    /// Whether a name is a local, which hides a function or builtin.
    is_local: &'a dyn Fn(Symbol) -> bool,
    name: Symbol,
    found: bool,
    /// Inside a lambda or a nested function, which keeps whatever it names.
    captured: bool,
    /// Leave out the uses that take a reference of their own, or keep
    /// nothing: a tensor assigned or returned, and an argument the callee is
    /// proven not to keep.
    counted_is_read: bool,
}

impl<'a, 'c> Keeps<'a, 'c> {
    fn new(compiler: &'a Compiler<'c>, is_local: &'a dyn Fn(Symbol) -> bool, name: Symbol) -> Self {
        Keeps {
            compiler,
            is_local,
            name,
            found: false,
            captured: false,
            counted_is_read: false,
        }
    }

    /// Whether `expr` is stored or returned with a reference of its own.
    fn takes_reference(&self, expr: &Expr) -> bool {
        self.counted_is_read && self.compiler.node_type(expr.id).is_tensor()
    }

    /// Whether the callee is proven to keep nothing of its argument `index`;
    /// see [`crate::escape`].
    fn keeps_nothing_of(&self, callee: &Expr, index: usize) -> bool {
        if !self.counted_is_read {
            return false;
        }
        match &callee.kind {
            ExprKind::Ident(function) => {
                let name = self.compiler.resolve_sym(*function);
                !self.hidden(*function)
                    && self.compiler.registry.functions.contains_key(name)
                    && self.compiler.escape.param_is_captive(name, index)
            }
            ExprKind::MemberAccess { object, member } => {
                let Type::Model { name, .. } = self.compiler.node_type(object.id).strip_borrow() else {
                    return false;
                };
                let method = crate::escape::method_key(
                    self.compiler.resolve_sym(*name),
                    self.compiler.resolve_sym(*member),
                );
                self.compiler.escape.param_is_captive(&method, index)
            }
            _ => false,
        }
    }

    /// `expr`, where its value is only read.
    fn read(&mut self, expr: &Expr) {
        if self.captured || !matches!(unparen(expr).kind, ExprKind::Ident(_)) {
            self.visit_expr(expr);
        }
    }

    /// Whether a call of `function` may reach something else than the builtin
    /// or top-level function of that name.
    fn hidden(&self, function: Symbol) -> bool {
        let name = self.compiler.resolve_sym(function);
        (self.is_local)(function) || self.compiler.registry.nested_fns.contains(name)
    }

    /// A builtin that returns a value of its own or none.
    fn keeps_no_argument(&self, callee: &Expr) -> bool {
        let ExprKind::Ident(function) = callee.kind else {
            return false;
        };
        let name = self.compiler.resolve_sym(function);
        (matches!(name, "print" | "str" | "len") || crate::expr::builtin_returns_owned_ref(name))
            && !self.compiler.registry.functions.contains_key(name)
            && !self.hidden(function)
    }

    /// The parameter types of a function or model method written in the
    /// program. One whose parameter is declared a tensor takes its own
    /// reference to whatever it keeps of the argument.
    fn declared_params(&self, callee: &Expr) -> &[Type] {
        let written = match &callee.kind {
            ExprKind::Ident(function) => {
                !(self.is_local)(*function)
                    && self.compiler.registry.functions.contains_key(self.compiler.resolve_sym(*function))
            }
            ExprKind::MemberAccess { object, .. } => {
                matches!(self.compiler.node_type(object.id), Type::Model { .. })
            }
            _ => false,
        };
        match self.compiler.node_type(callee.id) {
            Type::Function { params, .. } if written => params,
            _ => &[],
        }
    }

    fn inside_capture(&mut self, walk: impl FnOnce(&mut Self)) {
        let outer = std::mem::replace(&mut self.captured, true);
        walk(self);
        self.captured = outer;
    }
}

impl Visitor for Keeps<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Assign { target, op, value } => {
                if !matches!(target.kind, ExprKind::Ident(_)) {
                    self.visit_expr(target);
                }
                // A field takes one only where it is declared a tensor.
                let counted = self.takes_reference(value)
                    && (!matches!(target.kind, ExprKind::MemberAccess { .. })
                        || self.takes_reference(target));
                if op.binary().is_some() || counted {
                    self.read(value);
                } else {
                    self.visit_expr(value);
                }
            }
            StmtKind::Return(Some(value)) if self.takes_reference(value) => self.read(value),
            StmtKind::Expr(expr) => self.read(expr),
            StmtKind::For { iterable, body, .. } => {
                self.read(iterable);
                self.visit_block(body);
            }
            StmtKind::FnDef(_) => self.inside_capture(|scan| walk_stmt(scan, stmt)),
            // Not walked by the visitor.
            StmtKind::QuantBlock(_) | StmtKind::ServeBlock(_) | StmtKind::KernelDef(_) => {
                self.found = true;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Ident(name) => self.found |= *name == self.name,
            // `and` and `or` may hand an operand back.
            ExprKind::BinaryOp { left, op, right } if !matches!(op, BinOp::And | BinOp::Or) => {
                self.read(left);
                self.read(right);
            }
            ExprKind::UnaryOp { operand, .. } => self.read(operand),
            ExprKind::MemberAccess { object, .. } => self.read(object),
            ExprKind::Subscript { object, index } => {
                self.read(object);
                if let SubscriptKind::Index(index) = index.as_ref() {
                    self.read(index);
                }
            }
            ExprKind::Call { callee, args } if self.keeps_no_argument(callee) => {
                for arg in args {
                    self.read(&arg.value);
                }
            }
            ExprKind::Call { callee, args } => {
                self.visit_expr(callee);
                let params = self.declared_params(callee);
                let lent: Vec<bool> = args
                    .iter()
                    .enumerate()
                    .map(|(i, arg)| {
                        arg.name.is_none()
                            && (params.get(i).is_some_and(Type::is_tensor)
                                || self.keeps_nothing_of(callee, i))
                    })
                    .collect();
                for (arg, lent) in args.iter().zip(lent) {
                    if lent {
                        self.read(&arg.value);
                    } else {
                        self.visit_expr(&arg.value);
                    }
                }
            }
            ExprKind::FString(parts) => {
                for part in parts {
                    if let FStringPart::Expr(value) = part {
                        self.read(value);
                    }
                }
            }
            ExprKind::Lambda { .. } => self.inside_capture(|scan| walk_expr(scan, expr)),
            // The branch of an `if` yields its last line: that one is not
            // only read.
            ExprKind::BlockExpr(block) => match block.stmts.split_last() {
                Some((Stmt { kind: StmtKind::Expr(value), .. }, before)) => {
                    for stmt in before {
                        self.visit_stmt(stmt);
                    }
                    self.visit_expr(value);
                }
                _ => walk_expr(self, expr),
            },
            _ => walk_expr(self, expr),
        }
    }
}

/// Looks for a statement that binds `name`, also inside expressions.
struct Binds<'a, 'c> {
    compiler: &'a Compiler<'c>,
    name: Symbol,
    found: bool,
}

impl<'a, 'c> Binds<'a, 'c> {
    fn new(compiler: &'a Compiler<'c>, name: Symbol) -> Self {
        Binds { compiler, name, found: false }
    }
}

impl Visitor for Binds<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        let mut bound = HashSet::new();
        self.compiler.collect_assignment_targets_from_stmt(stmt, &mut bound);
        self.found |= bound.contains(&self.name);
        walk_stmt(self, stmt);
    }
}

/// Whether `stmt` names `name` anywhere.
fn mentions(stmt: &Stmt, name: Symbol) -> bool {
    struct Mentions(Symbol, bool);
    impl Visitor for Mentions {
        fn visit_expr(&mut self, expr: &Expr) {
            if let ExprKind::Ident(other) = expr.kind {
                self.1 |= other == self.0;
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = Mentions(name, false);
    scan.visit_stmt(stmt);
    scan.1
}

impl Compiler<'_> {
    /// Whether a `match` arm may leave the value of `name`, the arm's own,
    /// somewhere it is still used after the match.
    pub(crate) fn arm_may_keep(&self, state: &FuncState, name: Symbol, arm: &MatchArm) -> bool {
        let is_local = |local| state.variables.contains_key(&local);
        let mut scan = Keeps::new(self, &is_local, name);
        if let Some(guard) = &arm.guard {
            scan.read(guard);
        }
        scan.visit_block(&arm.body);
        scan.found
    }

    /// Whether a `match` arm binds `subject` again, which releases the tensor
    /// the arm's `name` was bound to, and also keeps `name` or names it once
    /// that has happened.
    pub(crate) fn arm_needs_subject(
        &self,
        state: &FuncState,
        name: Symbol,
        subject: Symbol,
        arm: &MatchArm,
    ) -> bool {
        // Also in a block of an expression, such as a branch of an `if`.
        let binds = |stmt: &Stmt, bound: Symbol| {
            let mut scan = Binds::new(self, bound);
            scan.visit_stmt(stmt);
            scan.found
        };
        let Some(first) = arm.body.stmts.iter().position(|stmt| binds(stmt, subject)) else {
            return false;
        };
        // A local of the arm's own hides a function of its name too.
        let is_local = |local| {
            state.variables.contains_key(&local)
                || arm.body.stmts.iter().any(|stmt| binds(stmt, local))
        };
        let mut scan = Keeps::new(self, &is_local, name);
        scan.counted_is_read = true;
        if let Some(guard) = &arm.guard {
            scan.read(guard);
        }
        scan.visit_block(&arm.body);
        if scan.found {
            return true;
        }
        // Where the statement only binds the subject, the value is evaluated
        // before the old one is let go.
        let value_first = match &arm.body.stmts[first].kind {
            StmtKind::Assign { target, value, .. } => {
                let mut inside = Binds::new(self, subject);
                inside.visit_expr(value);
                matches!(target.kind, ExprKind::Ident(bound) if bound == subject) && !inside.found
            }
            _ => false,
        };
        let after = &arm.body.stmts[first + usize::from(value_first)..];
        after.iter().any(|stmt| mentions(stmt, name))
    }

    /// Whether the body of a loop may leave the value of one of the loop's
    /// names somewhere without a reference of its own. A call that releases a
    /// field while the body runs is covered by the statement's hold.
    pub(crate) fn body_may_keep(
        &self,
        is_local: &dyn Fn(Symbol) -> bool,
        name: Symbol,
        body: &Block,
    ) -> bool {
        let mut scan = Keeps::new(self, is_local, name);
        scan.counted_is_read = true;
        scan.visit_block(body);
        scan.found
    }

    /// The names of a function body that take a reference to what they borrow,
    /// and for each whether it then has one at every binding, so that a loop
    /// may release it.
    pub(crate) fn names_owning_their_tensor(&self, body: &[Stmt]) -> HashMap<Symbol, bool> {
        let Scan { sites, conditional, excluded, unreferenced, .. } = self.scan_bindings(body);
        conditional
            .into_iter()
            .filter(|name| sites[name] > 1 && !excluded.contains(name))
            .map(|name| (name, !unreferenced.contains(&name)))
            .collect()
    }

    fn scan_bindings(&self, body: &[Stmt]) -> Scan<'_, '_> {
        let mut scan = Scan {
            compiler: self,
            sites: HashMap::new(),
            conditional: HashSet::new(),
            excluded: HashSet::new(),
            unreferenced: HashSet::new(),
            depth: 0,
        };
        for stmt in body {
            scan.visit_stmt(stmt);
        }
        scan
    }

    /// A parameter is lent, so nothing releases what its name holds, and a
    /// body that binds it again (`x = layer(x)`) would strand every tensor the
    /// name held after the first. Such a name takes a reference of its own on
    /// entry, as after `let x = __x`, and is released like any local.
    ///
    /// That is for a declared tensor that every binding gives a tensor with a
    /// reference for the name, in a body every exit of which releases it: an
    /// exit that released nothing would strand the caller's tensor as well.
    ///
    /// Call after [`Compiler::open_owned_slots`], which sets `owning_names`.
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
        let owned: Vec<(Symbol, Variable)> = {
            let bindings = self.scan_bindings(body);
            params
                .iter()
                .filter(|param| !param.is_variadic && self.declares_tensor(param.type_ann.as_ref()))
                .map(|param| param.name)
                .filter(|name| {
                    bindings.sites.contains_key(name)
                        && !bindings.excluded.contains(name)
                        && !bindings.unreferenced.contains(name)
                        && state.param_symbols.contains(name)
                        && self.every_exit_releases(body, *name, returns_nothing)
                })
                .filter_map(|name| match state.variables.get(&name) {
                    Some(&(var, cl_types::I64)) => Some((name, var)),
                    _ => None,
                })
                .collect()
        };
        for (name, var) in owned {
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

    /// Whether every `return` of a body releases the local `name`, as the
    /// `Return` arm of `compile_stmt` decides it.
    fn every_exit_releases(&self, body: &[Stmt], name: Symbol, returns_nothing: bool) -> bool {
        let mut exits = Exits { compiler: self, name, returns_nothing, in_block: false, release: true };
        for stmt in body {
            exits.visit_stmt(stmt);
        }
        exits.release
    }

    /// Whether binding `name` to `value` takes a reference here: an owning
    /// name handed a borrow.
    pub(crate) fn owning_name_takes_reference(
        &self,
        state: &FuncState,
        name: Symbol,
        value: &Expr,
    ) -> bool {
        state.owning_names.contains_key(&name)
            && !state.param_symbols.contains(&name)
            && !state.flags.in_dtype_method
            && self.node_type(value.id).is_tensor()
            && self.binding_borrows(state, unparen(value))
    }

    /// At the end of a branch of an `if` expression, whose names are dropped
    /// there: release what the owning ones among them hold. `result` is the
    /// type of the branch's value, which already has its own reference where
    /// it is a tensor; one that could hold a name's tensor without a
    /// reference keeps them all.
    pub(crate) fn release_branch_locals(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        incoming: &HashMap<Symbol, (Variable, cranelift_codegen::ir::Type)>,
        result: &Type,
    ) -> Result<(), CodegenError> {
        if result.holds_handles() {
            return Ok(());
        }
        let mut locals: Vec<_> = state
            .variables
            .iter()
            .filter(|(name, (_, ty))| {
                *ty == cl_types::I64
                    && !incoming.contains_key(name)
                    && state.owning_names.get(name) == Some(&true)
                    && !state.non_owning_symbols.contains(name)
                    && !state.param_symbols.contains(name)
            })
            .map(|(&name, &(var, _))| (name, var))
            .collect();
        locals.sort_by_key(|&(name, _)| self.resolve_sym(name));
        for (_, var) in locals {
            let value = builder.use_var(var);
            self.compile_call_by_name(builder, "nsl_tensor_free_if_valid", &[value])?;
            // In a loop, a `let` under an `if` in the branch may not run next
            // time: the slot must not still name what was just released.
            let zero = builder.ins().iconst(cl_types::I64, 0);
            builder.def_var(var, zero);
        }
        Ok(())
    }

    /// The `let`s anywhere in a loop body that borrow for an owning name, for
    /// the loop to predeclare: each iteration then releases the reference the
    /// last one took. ([`Compiler::loop_owned_bindings`] has the others.)
    pub(crate) fn owning_lets_in(&self, state: &FuncState, block: &Block, out: &mut Vec<Symbol>) {
        for stmt in &block.stmts {
            let kind = match &stmt.kind {
                StmtKind::Decorated { stmt, .. } => &stmt.kind,
                kind => kind,
            };
            match kind {
                StmtKind::VarDecl { pattern, value: Some(value), .. } => {
                    if let PatternKind::Ident(name) = pattern.kind
                        && state.owning_names.get(&name) == Some(&true)
                        && self.binding_borrows(state, unparen(value))
                        // A predeclared slot reads as zero until its `let`:
                        // not for a name that means something else there.
                        && !self.types.module_consts.contains_key(&name)
                        && !self.registry.functions.contains_key(self.resolve_sym(name))
                        && !out.contains(&name)
                    {
                        out.push(name);
                    }
                }
                StmtKind::If { then_block, elif_clauses, else_block, .. } => {
                    self.owning_lets_in(state, then_block, out);
                    for (_, block) in elif_clauses {
                        self.owning_lets_in(state, block, out);
                    }
                    if let Some(block) = else_block {
                        self.owning_lets_in(state, block, out);
                    }
                }
                StmtKind::Match { arms, .. } => {
                    for arm in arms {
                        self.owning_lets_in(state, &arm.body, out);
                    }
                }
                // Source AD makes no variables of a grad block's `let`s.
                StmtKind::GradBlock(grad) if !self.grad_uses_source_ad(grad) => {
                    self.owning_lets_in(state, &grad.body, out);
                }
                _ => {}
            }
        }
    }
}
