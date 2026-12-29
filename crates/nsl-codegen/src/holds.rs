//! Statement holds.
//!
//! A tensor read from a local or a field is borrowed: nothing counts the read.
//! Some things release the tensor while the value read is still in use: a
//! block expression, a `match` arm or a loop body that binds the local again,
//! and any call that stores into the field. Such a read takes a reference of
//! its own. It is released where the statement ends, or where the code that
//! took it is left: a condition, an `if` arm, a comprehension element, a
//! `while let` turn, a `return`, `break` or `continue`.
//!
//! A hold is a retain paired with a free and nothing else: it is not one of
//! the statement's temporaries and records no ownership, so whatever reads the
//! value sees the same borrow as without it.

use std::collections::HashSet;

use cranelift_codegen::ir::{types as cl_types, Value};
use cranelift_frontend::FunctionBuilder;
use nsl_ast::expr::{Expr, ExprKind};
use nsl_ast::pattern::{Pattern, PatternKind};
use nsl_ast::stmt::{Block, Stmt, StmtKind};
use nsl_ast::visitor::{walk_expr, walk_pattern, walk_stmt, Visitor};
use nsl_ast::Symbol;
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::types::is_block_filled;

/// The holds of the function being compiled.
#[derive(Default)]
pub(crate) struct Holds {
    /// What was retained and is not yet released, oldest first.
    held: Vec<Value>,
    /// The locals that may be bound again while something the current
    /// statement read from them is still in use.
    rebound: HashSet<Symbol>,
    /// The statements being compiled. Outside one nothing releases a hold.
    statements: usize,
    /// For each open loop, how many holds there were when its body began.
    loops: Vec<usize>,
}

impl Holds {
    /// How many holds there are, to release down to later.
    pub(crate) fn mark(&self) -> usize {
        self.held.len()
    }

    pub(crate) fn enter_loop(&mut self) {
        self.loops.push(self.held.len());
    }

    pub(crate) fn leave_loop(&mut self) {
        self.loops.pop();
    }

    /// Whether what is retained now is released, where a statement ends.
    pub(crate) fn within_statement(&self) -> bool {
        self.statements > 0
    }

    /// Release `value`, which already has its reference, with the holds.
    pub(crate) fn push(&mut self, value: Value) {
        self.held.push(value);
    }

    /// The mark of the innermost loop's body.
    pub(crate) fn loop_mark(&self) -> usize {
        self.loops.last().copied().unwrap_or(self.held.len())
    }
}

/// What [`Compiler::begin_statement_holds`] set aside.
pub(crate) struct Outer {
    mark: usize,
    rebound: HashSet<Symbol>,
}

/// The names bound inside block expressions, and in what [`Rebound::all`] is
/// given.
#[derive(Default)]
struct Rebound {
    names: HashSet<Symbol>,
    inside: bool,
}

impl Rebound {
    fn all(&mut self, block: &Block) {
        let inside = std::mem::replace(&mut self.inside, true);
        self.visit_block(block);
        self.inside = inside;
    }
}

impl Visitor for Rebound {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if self.inside
            && let StmtKind::Assign { target, .. } = &stmt.kind
            && let ExprKind::Ident(name) = target.kind
        {
            self.names.insert(name);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::BlockExpr(block) => self.all(block),
            _ => walk_expr(self, expr),
        }
    }

    fn visit_pattern(&mut self, pattern: &Pattern) {
        if self.inside
            && let PatternKind::Ident(name) | PatternKind::Rest(Some(name)) = pattern.kind
        {
            self.names.insert(name);
        }
        walk_pattern(self, pattern);
    }
}

/// Whether a value of this type can go on referring to a tensor after the
/// expression that made it.
fn can_refer_to_tensor(ty: &Type) -> bool {
    match ty.strip_borrow() {
        Type::List(element) => can_refer_to_tensor(element),
        Type::Tuple(elements) => elements.iter().any(can_refer_to_tensor),
        other => other.is_tensor() || other.holds_handles(),
    }
}

/// Whether the block the builder is in already ends, so that nothing more can
/// be emitted. `state.current_block` does not always say: the check of an
/// attention launch moves the builder on without it, and a release skipped
/// there would leak.
fn block_ended(builder: &FunctionBuilder) -> bool {
    builder.current_block().is_some_and(|block| is_block_filled(builder, block))
}

impl Compiler<'_> {
    /// The locals `stmt` may bind again while what it read from them is still
    /// in use: in a block expression among its own expressions, or in the arms
    /// or body that run while what a `match`, `for` or `while let` read is
    /// still bound. The statements inside `stmt` answer for their own reads.
    fn rebound_under(&self, stmt: &Stmt) -> HashSet<Symbol> {
        let mut found = Rebound::default();
        let lends = |expr: &Expr| can_refer_to_tensor(self.node_type(expr.id));
        match &stmt.kind {
            StmtKind::VarDecl { value, .. } | StmtKind::Return(value) => {
                value.iter().for_each(|value| found.visit_expr(value));
            }
            StmtKind::Assign { target, value, .. } => {
                found.visit_expr(target);
                found.visit_expr(value);
            }
            StmtKind::Expr(expr) => found.visit_expr(expr),
            StmtKind::If { condition, elif_clauses, .. } => {
                found.visit_expr(condition);
                elif_clauses.iter().for_each(|(condition, _)| found.visit_expr(condition));
            }
            StmtKind::While { condition, .. } => found.visit_expr(condition),
            StmtKind::For { iterable, body, .. } => {
                found.visit_expr(iterable);
                // A loop over a tensor takes a reference to it itself.
                if lends(iterable) && !self.node_type(iterable.id).is_tensor() {
                    found.all(body);
                }
            }
            StmtKind::WhileLet { expr, body, .. } => {
                found.visit_expr(expr);
                if lends(expr) {
                    found.all(body);
                }
            }
            StmtKind::Match { subject, arms } => {
                found.visit_expr(subject);
                for arm in arms {
                    if let Some(guard) = &arm.guard {
                        found.visit_expr(guard);
                    }
                    if lends(subject) {
                        found.all(&arm.body);
                    }
                }
            }
            StmtKind::GradBlock(grad) => found.visit_expr(&grad.targets),
            // No expression of their own that a local is read in; what is
            // inside them is compiled statement by statement.
            StmtKind::Decorated { .. }
            | StmtKind::FnDef(_)
            | StmtKind::ModelDef(_)
            | StmtKind::StructDef(_)
            | StmtKind::EnumDef(_)
            | StmtKind::Break
            | StmtKind::Continue
            | StmtKind::Import(_)
            | StmtKind::FromImport(_)
            | StmtKind::TrainBlock(_)
            | StmtKind::DistillBlock(_)
            | StmtKind::QuantBlock(_)
            | StmtKind::KernelDef(_)
            | StmtKind::DatasetDef(_)
            | StmtKind::DatatypeDef(_)
            | StmtKind::ServeBlock(_) => {}
        }
        found.names
    }

    /// Call before compiling `stmt`, and [`Compiler::end_statement_holds`]
    /// after it.
    pub(crate) fn begin_statement_holds(&self, state: &mut FuncState, stmt: &Stmt) -> Outer {
        let rebound = self.rebound_under(stmt);
        state.holds.statements += 1;
        Outer {
            mark: state.holds.mark(),
            rebound: std::mem::replace(&mut state.holds.rebound, rebound),
        }
    }

    pub(crate) fn end_statement_holds(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        outer: Outer,
    ) -> Result<(), CodegenError> {
        self.release_holds(builder, state, outer.mark)?;
        state.holds.rebound = outer.rebound;
        state.holds.statements -= 1;
        Ok(())
    }

    /// `expr` was just read as `value`: take a reference to it if the tensor
    /// may be released while the value is still in use.
    pub(crate) fn take_statement_hold(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        value: Value,
    ) -> Result<(), CodegenError> {
        if state.holds.statements == 0
            || state.flags.in_dtype_method
            || builder.func.dfg.value_type(value) != cl_types::I64
            || !self.node_type(expr.id).is_tensor()
        {
            return Ok(());
        }
        let releasable = match &expr.kind {
            ExprKind::Ident(name) => {
                state.holds.rebound.contains(name) && state.variables.contains_key(name)
            }
            // A store into a field releases what it held, also from inside a
            // call, so the statement does not have to show one.
            ExprKind::MemberAccess { member, .. } => {
                self.field_read_takes_reference(expr)
                    && self.stored_refs.field_reassigned(self.resolve_sym(*member))
            }
            _ => false,
        };
        if !releasable || block_ended(builder) {
            return Ok(());
        }
        self.compile_call_by_name(builder, "nsl_tensor_retain", &[value])?;
        state.holds.held.push(value);
        Ok(())
    }

    /// Release the holds taken since `mark` on a path that leaves early. The
    /// paths that go on still release them.
    pub(crate) fn emit_hold_releases(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        mark: usize,
    ) -> Result<(), CodegenError> {
        if block_ended(builder) {
            return Ok(());
        }
        for index in mark..state.holds.held.len() {
            let value = state.holds.held[index];
            self.compile_call_by_name(builder, "nsl_tensor_free", &[value])?;
        }
        Ok(())
    }

    /// Start taking holds for a value compiled outside any statement, a
    /// field's initializer. [`Compiler::release_holds`] with the mark this
    /// returns, then [`Compiler::end_value_holds`].
    pub(crate) fn begin_value_holds(&self, state: &mut FuncState) -> usize {
        state.holds.statements += 1;
        state.holds.mark()
    }

    pub(crate) fn end_value_holds(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        mark: usize,
    ) -> Result<(), CodegenError> {
        self.release_holds(builder, state, mark)?;
        state.holds.statements -= 1;
        Ok(())
    }

    /// Release the holds taken since `mark` where compilation stands, and
    /// forget them.
    pub(crate) fn release_holds(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        mark: usize,
    ) -> Result<(), CodegenError> {
        self.emit_hold_releases(builder, state, mark)?;
        state.holds.held.truncate(mark);
        Ok(())
    }
}
