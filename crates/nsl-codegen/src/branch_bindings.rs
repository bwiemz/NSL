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
use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::{FunctionBuilder, Variable};
use nsl_ast::arena::AstArena;
use nsl_ast::expr::{ExprKind, FStringPart, MatchArm, SubscriptKind};
use nsl_ast::{ExprId, SubscriptId};
use nsl_ast::operator::BinOp;
use nsl_ast::pattern::PatternKind;
use nsl_ast::PatternId;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::StmtId;
use nsl_ast::visitor::{walk_block, walk_expr, walk_stmt, Visitor};
use nsl_ast::Symbol;
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::tuple_ownership::unparen;
use crate::types::is_block_filled;

pub(crate) struct Scan<'a, 'c> {
    compiler: &'a Compiler<'c>,
    /// Statements that bind each name.
    pub(crate) sites: HashMap<Symbol, u32>,
    /// Names bound where only some paths, or each iteration, go.
    conditional: HashSet<Symbol>,
    /// Names a pattern, a parameter or a nested function binds, and names
    /// that hold something other than a tensor somewhere.
    pub(crate) excluded: HashSet<Symbol>,
    /// Names some statement binds to a tensor without a reference for them.
    pub(crate) unreferenced: HashSet<Symbol>,
    /// Names some binding may give a tensor.
    may_hold_tensor: HashSet<Symbol>,
    depth: usize,
}

/// Can a value of this type not be a tensor handle?
fn never_a_tensor(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Int
            | Type::Float
            | Type::Bool
            | Type::Str
            | Type::F32
            | Type::F64
            | Type::Int32
            | Type::Int64
            | Type::List(_)
            | Type::Dict(..)
            | Type::Tuple(_)
            | Type::Function { .. }
            | Type::Struct { .. }
            | Type::Enum { .. }
            | Type::Model { .. }
            | Type::Module { .. }
    )
}

impl Scan<'_, '_> {
    /// `name = value`, by a `let` or an assignment.
    fn bind_value(&mut self, arena: &AstArena, name: Symbol, value: ExprId, tensor: bool) {
        let u = unparen(arena, value);
        // A name, an element and a model's field get a reference at the
        // binding; other forms have one or not as they are.
        let referenced = match *arena.expr_kind(u) {
            ExprKind::Ident(_) | ExprKind::Subscript { .. } => true,
            ExprKind::MemberAccess { object, .. }
                if matches!(self.compiler.node_type(arena.expr_id(object)), Type::Model { .. }) =>
            {
                true
            }
            _ => self.compiler.loop_binding_rhs_is_owning(None, value),
        };
        if !referenced {
            self.unreferenced.insert(name);
        }
        self.note_type(name, self.compiler.node_type(arena.expr_id(value)));
        self.bind(name, tensor);
    }

    fn note_type(&mut self, name: Symbol, ty: &Type) {
        if !never_a_tensor(ty) {
            self.may_hold_tensor.insert(name);
        }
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

    fn exclude(&mut self, pattern: PatternId) {
        let mut names = HashSet::new();
        self.compiler.collect_pattern_bound_symbols(pattern, &mut names);
        self.may_hold_tensor.extend(&names);
        self.excluded.extend(names);
    }

    fn under_control(&mut self, walk: impl FnOnce(&mut Self)) {
        self.depth += 1;
        walk(self);
        self.depth -= 1;
    }
}

impl Visitor for Scan<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match arena.stmt_kind(stmt) {
            StmtKind::VarDecl { pattern, value, .. } => {
                match *arena.pattern_kind(*pattern) {
                    PatternKind::Ident(name) => {
                        if let Some(value) = *value {
                            let tensor = self.compiler.node_type(arena.expr_id(value)).is_tensor();
                            self.bind_value(arena, name, value, tensor);
                        }
                    }
                    PatternKind::Tuple(parts) | PatternKind::List(parts) => {
                        let ty = value.map(|v| self.compiler.node_type(arena.expr_id(v)));
                        let mut leaves = Vec::new();
                        crate::tuple_ownership::pattern_leaves(
                            self.compiler,
                            arena.patterns(parts),
                            ty,
                            &mut leaves,
                        );
                        for (name, id, ty) in leaves {
                            if !self.compiler.stored_refs.releases_on_rebind(id) {
                                self.unreferenced.insert(name);
                            }
                            match &ty {
                                Some(ty) => self.note_type(name, ty),
                                None => drop(self.may_hold_tensor.insert(name)),
                            }
                            self.bind(name, ty.is_some_and(|t| t.is_tensor()));
                        }
                    }
                    _ => self.exclude(*pattern),
                }
                if let Some(value) = *value {
                    self.visit_expr(arena, value);
                }
            }
            StmtKind::Assign { target, op, value } => {
                if let ExprKind::Ident(name) = *arena.expr_kind(*target) {
                    // `a += 1` is typed by its target, and makes a new tensor.
                    if op.binary().is_some() {
                        let ty = self.compiler.node_type(arena.expr_id(*target));
                        self.note_type(name, ty);
                        self.bind(name, ty.is_tensor());
                    } else {
                        let tensor = self.compiler.node_type(arena.expr_id(*value)).is_tensor();
                        self.bind_value(arena, name, *value, tensor);
                    }
                }
                self.visit_expr(arena, *target);
                self.visit_expr(arena, *value);
            }
            StmtKind::If { .. } | StmtKind::While { .. } | StmtKind::Match { .. } => {
                self.under_control(|scan| walk_stmt(scan, arena, stmt));
            }
            StmtKind::For { pattern, .. } | StmtKind::WhileLet { pattern, .. } => {
                self.exclude(*pattern);
                self.under_control(|scan| walk_stmt(scan, arena, stmt));
            }
            // A train or distill block's body runs once a step.
            StmtKind::TrainBlock(_) | StmtKind::DistillBlock(_) => {
                self.under_control(|scan| walk_stmt(scan, arena, stmt));
            }
            StmtKind::GradBlock(grad) => {
                if let Some(outputs) = grad.outputs
                    && let PatternKind::Tuple(parts) = *arena.pattern_kind(outputs)
                {
                    for &part in arena.patterns(parts) {
                        if let PatternKind::Ident(name) = *arena.pattern_kind(part) {
                            if !self.compiler.stored_refs.releases_on_rebind(arena.pattern_id(part)) {
                                self.unreferenced.insert(name);
                            }
                            self.may_hold_tensor.insert(name);
                            self.bind(name, true);
                        }
                    }
                }
                self.visit_expr(arena, grad.targets);
                walk_block(self, arena, &grad.body);
            }
            // Their bodies are other functions'.
            StmtKind::FnDef(def) => {
                self.excluded.insert(def.name);
            }
            StmtKind::ModelDef(_) => {}
            _ => walk_stmt(self, arena, stmt),
        }
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        match arena.expr_kind(expr) {
            ExprKind::Lambda { .. } => {}
            // The branches of an `if` expression are blocks, which may rebind.
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.visit_expr(arena, *condition);
                self.under_control(|scan| {
                    scan.visit_expr(arena, *then_expr);
                    scan.visit_expr(arena, *else_expr);
                });
            }
            _ => walk_expr(self, arena, expr),
        }
    }

    /// Patterns of comprehensions, `match` arms and the like.
    fn visit_pattern(&mut self, _arena: &AstArena, pattern: PatternId) {
        self.exclude(pattern);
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
    fn takes_reference(&self, arena: &AstArena, expr: ExprId) -> bool {
        self.counted_is_read && self.compiler.node_type(arena.expr_id(expr)).is_tensor()
    }

    /// Whether the callee is proven to keep nothing of its argument `index`;
    /// see [`crate::escape`].
    fn keeps_nothing_of(&self, arena: &AstArena, callee: ExprId, index: usize) -> bool {
        if !self.counted_is_read {
            return false;
        }
        match *arena.expr_kind(callee) {
            ExprKind::Ident(function) => {
                let name = self.compiler.resolve_sym(function);
                !self.hidden(function)
                    && self.compiler.registry.functions.contains_key(name)
                    && self.compiler.escape.param_is_captive(name, index)
            }
            ExprKind::MemberAccess { object, member } => {
                let Type::Model { name, .. } =
                    self.compiler.node_type(arena.expr_id(object)).strip_borrow()
                else {
                    return false;
                };
                let method = crate::escape::method_key(
                    self.compiler.resolve_sym(*name),
                    self.compiler.resolve_sym(member),
                );
                self.compiler.escape.param_is_captive(&method, index)
            }
            _ => false,
        }
    }

    /// `expr`, where its value is only read.
    fn read(&mut self, arena: &AstArena, expr: ExprId) {
        let u = unparen(arena, expr);
        if self.captured || !matches!(arena.expr_kind(u), ExprKind::Ident(_)) {
            self.visit_expr(arena, expr);
        }
    }

    /// Whether a call of `function` may reach something else than the builtin
    /// or top-level function of that name.
    fn hidden(&self, function: Symbol) -> bool {
        let name = self.compiler.resolve_sym(function);
        (self.is_local)(function) || self.compiler.registry.nested_fns.contains(name)
    }

    /// A builtin that returns a value of its own or none.
    fn keeps_no_argument(&self, arena: &AstArena, callee: ExprId) -> bool {
        let ExprKind::Ident(function) = *arena.expr_kind(callee) else {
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
    fn declared_params(&self, arena: &AstArena, callee: ExprId) -> &[Type] {
        let written = match *arena.expr_kind(callee) {
            ExprKind::Ident(function) => {
                !(self.is_local)(function)
                    && self
                        .compiler
                        .registry
                        .functions
                        .contains_key(self.compiler.resolve_sym(function))
            }
            ExprKind::MemberAccess { object, .. } => {
                matches!(self.compiler.node_type(arena.expr_id(object)), Type::Model { .. })
            }
            _ => false,
        };
        match self.compiler.node_type(arena.expr_id(callee)) {
            Type::Function { params, .. } if written => params,
            _ => &[],
        }
    }

    fn inside_capture(&mut self, walk: impl FnOnce(&mut Self)) {
        let outer = std::mem::replace(&mut self.captured, true);
        walk(self);
        self.captured = outer;
    }

    fn subscript_read(&mut self, arena: &AstArena, index: SubscriptId) {
        if let SubscriptKind::Index(index) = *arena.subscript(index) {
            self.read(arena, index);
        }
    }
}

impl Visitor for Keeps<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match arena.stmt_kind(stmt) {
            StmtKind::Assign { target, op, value } => {
                if !matches!(arena.expr_kind(*target), ExprKind::Ident(_)) {
                    self.visit_expr(arena, *target);
                }
                // A field takes one only where it is declared a tensor.
                let counted = self.takes_reference(arena, *value)
                    && (!matches!(arena.expr_kind(*target), ExprKind::MemberAccess { .. })
                        || self.takes_reference(arena, *target));
                if op.binary().is_some() || counted {
                    self.read(arena, *value);
                } else {
                    self.visit_expr(arena, *value);
                }
            }
            StmtKind::Return(Some(value)) if self.takes_reference(arena, *value) => {
                self.read(arena, *value)
            }
            StmtKind::Expr(expr) => self.read(arena, *expr),
            StmtKind::For { iterable, body, .. } => {
                self.read(arena, *iterable);
                self.visit_block(arena, body);
            }
            StmtKind::FnDef(_) => self.inside_capture(|scan| walk_stmt(scan, arena, stmt)),
            // Not walked by the visitor.
            StmtKind::QuantBlock(_) | StmtKind::ServeBlock(_) | StmtKind::KernelDef(_) => {
                self.found = true;
            }
            _ => walk_stmt(self, arena, stmt),
        }
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        match *arena.expr_kind(expr) {
            ExprKind::Ident(name) => self.found |= name == self.name,
            // `and` and `or` may hand an operand back.
            ExprKind::BinaryOp { left, op, right } if !matches!(op, BinOp::And | BinOp::Or) => {
                self.read(arena, left);
                self.read(arena, right);
            }
            ExprKind::UnaryOp { operand, .. } => self.read(arena, operand),
            ExprKind::MemberAccess { object, .. } => self.read(arena, object),
            ExprKind::Subscript { object, index } => {
                self.read(arena, object);
                self.subscript_read(arena, index);
            }
            ExprKind::Call { callee, args } if self.keeps_no_argument(arena, callee) => {
                for arg in arena.args(args) {
                    self.read(arena, arg.value);
                }
            }
            ExprKind::Call { callee, args } => {
                self.visit_expr(arena, callee);
                let params = self.declared_params(arena, callee);
                let args_slice = arena.args(args);
                let lent: Vec<bool> = args_slice
                    .iter()
                    .enumerate()
                    .map(|(i, arg)| {
                        arg.name.is_none()
                            && (params.get(i).is_some_and(Type::is_tensor)
                                || self.keeps_nothing_of(arena, callee, i))
                    })
                    .collect();
                for (arg, lent) in args_slice.iter().zip(lent) {
                    if lent {
                        self.read(arena, arg.value);
                    } else {
                        self.visit_expr(arena, arg.value);
                    }
                }
            }
            ExprKind::FString(parts) => {
                for part in arena.fstring_parts(parts) {
                    if let FStringPart::Expr(value) = part {
                        self.read(arena, *value);
                    }
                }
            }
            ExprKind::Lambda { .. } => self.inside_capture(|scan| walk_expr(scan, arena, expr)),
            // The branch of an `if` yields its last line: that one is not
            // only read.
            ExprKind::BlockExpr(ref block) => match arena.stmts(block.stmts).split_last() {
                Some((&last, before))
                    if matches!(arena.stmt_kind(last), StmtKind::Expr(_)) =>
                {
                    let StmtKind::Expr(value) = *arena.stmt_kind(last) else {
                        unreachable!()
                    };
                    for &stmt in before {
                        self.visit_stmt(arena, stmt);
                    }
                    self.visit_expr(arena, value);
                }
                _ => walk_expr(self, arena, expr),
            },
            _ => walk_expr(self, arena, expr),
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
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        let mut bound = HashSet::new();
        self.compiler.collect_assignment_targets_from_stmt(stmt, &mut bound);
        self.found |= bound.contains(&self.name);
        walk_stmt(self, arena, stmt);
    }
}

/// Whether `stmt` names `name` anywhere.
fn mentions(arena: &AstArena, stmt: StmtId, name: Symbol) -> bool {
    struct Mentions(Symbol, bool);
    impl Visitor for Mentions {
        fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
            if let ExprKind::Ident(other) = *arena.expr_kind(expr) {
                self.1 |= other == self.0;
            }
            walk_expr(self, arena, expr);
        }
    }
    let mut scan = Mentions(name, false);
    scan.visit_stmt(arena, stmt);
    scan.1
}

impl Compiler<'_> {
    /// Whether a `match` arm may leave the value of `name`, the arm's own,
    /// somewhere it is still used after the match.
    pub(crate) fn arm_may_keep(&self, state: &FuncState, name: Symbol, arm: &MatchArm) -> bool {
        let is_local = |local| state.variables.contains_key(&local);
        let mut scan = Keeps::new(self, &is_local, name);
        if let Some(guard) = arm.guard {
            scan.read(&self.arena, guard);
        }
        scan.visit_block(&self.arena, &arm.body);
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
        let binds = |stmt: StmtId, bound: Symbol| {
            let mut scan = Binds::new(self, bound);
            scan.visit_stmt(&self.arena, stmt);
            scan.found
        };
        let arm_stmts = self.arena.stmts(arm.body.stmts);
        let Some(first) = arm_stmts.iter().position(|&stmt| binds(stmt, subject)) else {
            return false;
        };
        let is_local = |local| {
            state.variables.contains_key(&local)
                || arm_stmts.iter().any(|&stmt| binds(stmt, local))
        };
        let mut scan = Keeps::new(self, &is_local, name);
        scan.counted_is_read = true;
        if let Some(guard) = arm.guard {
            scan.read(&self.arena, guard);
        }
        scan.visit_block(&self.arena, &arm.body);
        if scan.found {
            return true;
        }
        let value_first = match *self.arena.stmt_kind(arm_stmts[first]) {
            StmtKind::Assign { target, value, .. } => {
                let mut inside = Binds::new(self, subject);
                inside.visit_expr(&self.arena, value);
                matches!(*self.arena.expr_kind(target), ExprKind::Ident(bound) if bound == subject)
                    && !inside.found
            }
            _ => false,
        };
        let after = &arm_stmts[first + usize::from(value_first)..];
        after.iter().any(|&stmt| mentions(&self.arena, stmt, name))
    }

    /// Whether the body of a loop may leave the value of one of the loop's
    /// names somewhere without a reference of its own. A call that releases a
    /// field while the body runs is covered by the statement's hold.
    pub(crate) fn body_may_keep(
        &self,
        arena: &AstArena,
        is_local: &dyn Fn(Symbol) -> bool,
        name: Symbol,
        body: &Block,
    ) -> bool {
        let mut scan = Keeps::new(self, is_local, name);
        scan.counted_is_read = true;
        scan.visit_block(arena, body);
        scan.found
    }

    pub(crate) fn names_owning_their_tensor(
        &self,
        body: &[StmtId],
    ) -> (HashMap<Symbol, bool>, HashSet<Symbol>) {
        let Scan { sites, conditional, excluded, unreferenced, may_hold_tensor, .. } =
            self.scan_bindings(body);
        let owning: HashMap<Symbol, bool> = conditional
            .into_iter()
            .filter(|name| sites[name] > 1 && !excluded.contains(name))
            .map(|name| (name, !unreferenced.contains(&name)))
            .collect();
        let flagged = sites
            .keys()
            .filter(|name| excluded.contains(name) || owning.get(name) == Some(&false))
            // No release looks at a name that only ever holds a number, a
            // model or the like.
            .filter(|name| may_hold_tensor.contains(name))
            .copied()
            .collect();
        (owning, flagged)
    }

    /// A flagged name's slot has just been bound: record for its releases
    /// whether it holds somebody else's tensor (`borrowed`).
    ///
    /// Where paths meet, the compile-time marks keep what the last path
    /// compiled left, so a release could free what another path only
    /// borrowed. The flag travels with the slot's value through joins, loop
    /// turns and `break`, and a release reads it. It can only keep a release
    /// from happening; one never bound reads 0.
    pub(crate) fn note_slot(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        name: Symbol,
        borrowed: bool,
    ) {
        let Some(flag) = borrow_flag(builder, state, name) else {
            return;
        };
        if !state.current_block.is_some_and(|block| is_block_filled(builder, block)) {
            let value = builder.ins().iconst(cl_types::I8, i64::from(borrowed));
            builder.def_var(flag, value);
        }
    }

    /// [`Self::note_slot`] for a `let` or an assignment of `value`.
    ///
    /// The mark says the name *may* borrow. Only a borrow that something else
    /// is sure to hold is recorded: where the tensor may have been made here
    /// (by a call or an `if` that may also hand one back, or as a row of a
    /// value of unknown type) the flag stays clear, and releases go by the
    /// marks.
    pub(crate) fn note_binding(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        name: Symbol,
        value: Option<ExprId>,
        took_reference: bool,
    ) {
        let Some(flag) = borrow_flag(builder, state, name) else {
            return;
        };
        if state.current_block.is_some_and(|block| is_block_filled(builder, block)) {
            return;
        }
        let value = value.filter(|_| !took_reference && state.non_owning_symbols.contains(&name));
        let held = match value.map(|value| self.arena.expr_kind(unparen(&self.arena, value))) {
            // What another local or a parameter holds, as far as it borrowed
            // it itself.
            Some(ExprKind::Ident(source)) => match borrow_flag(builder, state, *source) {
                // A batch that is also bound again may hold what this
                // function made.
                Some(_) if state.borrowed_batch_symbols.contains(&source) => {
                    builder.ins().iconst(cl_types::I8, 0)
                }
                Some(source) => builder.use_var(source),
                None => builder.ins().iconst(cl_types::I8, 1),
            },
            // An element of a list or tuple, or a field, that outlives this.
            Some(ExprKind::Subscript { object, .. }) => {
                let list = matches!(
                    self.node_type(self.arena.expr_id(*object)).strip_borrow(),
                    Type::List(_) | Type::Tuple(_)
                );
                builder
                    .ins()
                    .iconst(cl_types::I8, i64::from(list && is_place(&self.arena, *object)))
            }
            Some(ExprKind::MemberAccess { object, .. }) => {
                builder
                    .ins()
                    .iconst(cl_types::I8, i64::from(is_place(&self.arena, *object)))
            }
            _ => builder.ins().iconst(cl_types::I8, 0),
        };
        builder.def_var(flag, held);
    }

    /// `name`, in each of `slots`, has a reference of its own unless `bound`.
    pub(crate) fn own_unless(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        name: Symbol,
        slots: [Variable; 2],
        bound: Value,
    ) {
        if !state.flagged_names.contains(&name) {
            return;
        }
        for slot in slots {
            let flag = flag_of(builder, state, slot);
            let was = builder.use_var(flag);
            let none = builder.ins().iconst(cl_types::I8, 0);
            let now = builder.ins().select(bound, was, none);
            builder.def_var(flag, now);
        }
    }

    /// `name` moves to another slot, holding what `from` held.
    pub(crate) fn move_slot_flag(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        name: Symbol,
        from: Variable,
    ) {
        if !state.flagged_names.contains(&name) {
            return;
        }
        let from = flag_of(builder, state, from);
        let value = builder.use_var(from);
        if let Some(flag) = borrow_flag(builder, state, name) {
            builder.def_var(flag, value);
        }
    }

    /// `value`, read from `name`'s slot to be released: nothing where the slot
    /// holds a borrow.
    pub(crate) fn unless_borrowed(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        name: Symbol,
        value: Value,
    ) -> Value {
        let Some(flag) = borrow_flag(builder, state, name) else {
            return value;
        };
        let borrowed = builder.use_var(flag);
        let none = builder.ins().iconst(cl_types::I64, 0);
        builder.ins().select(borrowed, none, value)
    }

    /// How the names of a function body are bound.
    pub(crate) fn scan_bindings(&self, body: &[StmtId]) -> Scan<'_, '_> {
        let mut scan = Scan {
            compiler: self,
            sites: HashMap::new(),
            conditional: HashSet::new(),
            excluded: HashSet::new(),
            unreferenced: HashSet::new(),
            may_hold_tensor: HashSet::new(),
            depth: 0,
        };
        for &stmt in body {
            scan.visit_stmt(&self.arena, stmt);
        }
        scan
    }

    /// Whether binding `name` to `value` takes a reference here: an owning
    /// name handed a borrow.
    pub(crate) fn owning_name_takes_reference(
        &self,
        state: &FuncState,
        name: Symbol,
        value: ExprId,
    ) -> bool {
        state.owning_names.contains_key(&name)
            && !state.param_symbols.contains(&name)
            && !state.flags.in_dtype_method
            && self.node_type(self.arena.expr_id(value)).is_tensor()
            && self.binding_borrows(state, unparen(&self.arena, value))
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
        for (name, var) in locals {
            let value = builder.use_var(var);
            let released = self.unless_borrowed(builder, state, name, value);
            self.compile_call_by_name(builder, "nsl_tensor_free_if_valid", &[released])?;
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
        for &stmt in self.arena.stmts(block.stmts) {
            let kind = match self.arena.stmt_kind(stmt) {
                StmtKind::Decorated { stmt, .. } => self.arena.stmt_kind(*stmt),
                kind => kind,
            };
            match kind {
                StmtKind::VarDecl { pattern, value: Some(value), .. } => {
                    if let PatternKind::Ident(name) = *self.arena.pattern_kind(*pattern)
                        && state.owning_names.get(&name) == Some(&true)
                        && self.binding_borrows(state, unparen(&self.arena, *value))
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
                    for (_, block) in self.arena.elifs(*elif_clauses) {
                        self.owning_lets_in(state, block, out);
                    }
                    if let Some(block) = else_block {
                        self.owning_lets_in(state, block, out);
                    }
                }
                StmtKind::Match { arms, .. } => {
                    for arm in self.arena.match_arms(*arms) {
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

/// A name, or an element or field reached from one: what it holds is still
/// held after the statement.
fn is_place(arena: &AstArena, expr: ExprId) -> bool {
    let u = unparen(arena, expr);
    match *arena.expr_kind(u) {
        ExprKind::Ident(_) => true,
        ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. } => {
            is_place(arena, object)
        }
        _ => false,
    }
}

/// The flag of the slot `name` has now, if it is a flagged name.
fn borrow_flag(
    builder: &mut FunctionBuilder,
    state: &mut FuncState,
    name: Symbol,
) -> Option<Variable> {
    if !state.flagged_names.contains(&name) {
        return None;
    }
    let &(slot, ty) = state.variables.get(&name)?;
    (ty == cl_types::I64).then(|| flag_of(builder, state, slot))
}

fn flag_of(builder: &mut FunctionBuilder, state: &mut FuncState, slot: Variable) -> Variable {
    *state.borrow_flags.entry(slot.as_u32()).or_insert_with(|| builder.declare_var(cl_types::I8))
}
