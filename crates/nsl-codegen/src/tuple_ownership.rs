//! Tuples, and who releases what is in them.
//!
//! A tuple is a list at run time, shared by reference count
//! (`nsl_runtime::list`). The rule codegen keeps:
//!
//! * A tuple literal holds a reference to every tensor and tuple in it.
//! * Compiling an expression of tuple type hands the caller a reference to the
//!   tuple. A literal, or a call to a function of the program, is born with
//!   one. A name, a field, an element or what a builtin hands back takes one,
//!   unless the caller only reads it ([`Compiler::read_tuple`]).
//! * Whoever has the reference gives it up when it is done: a `let` or an
//!   assignment when it runs again and at return; a destructuring or a call
//!   that was given a value made for it, at once. A closure holds one for each
//!   tuple it captured until it is freed (`crate::closure`). Anything else (a
//!   list, a field) keeps it, and the tuple stays.
//! * A tensor taken out of a tuple, by destructuring or `t[0]`, gets a
//!   reference of its own, so its name releases it like any tensor local.
//!
//! So nothing has to know where a tuple came from, or whether it is used
//! again. What is not released is kept; nothing is released early.
//!
//! That holds only while whoever takes a tuple apart knows what is in it, so
//! a reference is given up only where the types say so ([`settled`]): a name
//! bound from a place of unknown type borrows, as does everything in a
//! function whose parameter is not declared to be a tuple. The exception is a
//! literal whose only references are to what it was lent: giving such a tuple
//! up only undoes them.

use std::collections::{HashMap, HashSet};

use cranelift_codegen::ir::{types as cl_types, InstBuilder, Value};
use cranelift_frontend::{FunctionBuilder, Variable};
use nsl_ast::arena::AstArena;
use nsl_ast::expr::{ExprKind, SubscriptKind};
use nsl_ast::ExprId;
use nsl_ast::pattern::PatternKind;
use nsl_ast::PatternId;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::StmtId;
use nsl_ast::types::TypeExprKind;
use nsl_ast::TypeExprId;
use nsl_ast::visitor::{walk_stmt, Visitor};
use nsl_ast::{NodeId, Symbol};
use nsl_semantic::types::{DType, Device, Shape, Type};

use crate::compiler::Compiler;
use crate::context::{FuncState, Lent};
use crate::error::CodegenError;
use crate::ownership_expr::Ownership;

/// A function body's tuples.
#[derive(Default)]
pub(crate) struct TupleState {
    /// Expressions whose value is only read where they are compiled.
    reads: HashSet<NodeId>,
    /// Arguments made for a call that keeps no reference to them: each one's
    /// value once compiled, to release after the call.
    passed: HashMap<NodeId, Option<Value>>,
    /// By the pattern or assignment target that binds a tuple: the variable
    /// holding the reference that binding took.
    slots: HashMap<NodeId, Variable>,
    /// The slots in the order they are released.
    order: Vec<Variable>,
    /// The function is declared to return a tuple.
    pub returns_tuple: bool,
}

/// Whether the type says what every place of a value holds, so that a name
/// bound from it takes a reference of its own.
pub(crate) fn settled(ty: &Type) -> bool {
    match ty.strip_borrow() {
        Type::Unknown | Type::Error | Type::Void | Type::Optional(_) => false,
        Type::Tuple(items) => items.iter().all(settled),
        Type::List(item) => settled(item),
        _ => true,
    }
}

/// A tuple type that is [`settled`].
fn settled_tuple(ty: &Type) -> bool {
    matches!(ty.strip_borrow(), Type::Tuple(_)) && settled(ty)
}

/// Whether a function declared to return `declared` returns a tuple.
pub(crate) fn declares_tuple(arena: &AstArena, declared: Option<TypeExprId>) -> bool {
    declared.is_some_and(|ty| match *arena.type_kind(ty) {
        TypeExprKind::Tuple(_) => true,
        TypeExprKind::Borrow(inner) => declares_tuple(arena, Some(inner)),
        _ => false,
    })
}

/// The expression inside any parentheses.
pub(crate) fn unparen(arena: &AstArena, mut expr: ExprId) -> ExprId {
    while let ExprKind::Paren(inner) = *arena.expr_kind(expr) {
        expr = inner;
    }
    expr
}

/// Whether `expr` names a value that lives somewhere else: a variable, a
/// field or an element.
pub(crate) fn is_place(arena: &AstArena, expr: ExprId) -> bool {
    let u = unparen(arena, expr);
    match *arena.expr_kind(u) {
        ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => true,
        ExprKind::Subscript { index, .. } => matches!(arena.subscript(index), SubscriptKind::Index(_)),
        _ => false,
    }
}

/// The names `patterns` bind from a value of type `ty`, each with its pattern's
/// node and its type. A `*rest` name comes with the type of what it takes.
pub(crate) fn pattern_leaves(
    compiler: &Compiler<'_>,
    patterns: &[PatternId],
    ty: Option<&Type>,
    out: &mut Vec<(Symbol, NodeId, Option<Type>)>,
) {
    pattern_leaves_in(&compiler.arena, compiler, patterns, ty, out);
}

pub(crate) fn pattern_leaves_in(
    arena: &AstArena,
    compiler: &Compiler<'_>,
    patterns: &[PatternId],
    ty: Option<&Type>,
    out: &mut Vec<(Symbol, NodeId, Option<Type>)>,
) {
    let rest = patterns
        .iter()
        .position(|&p| matches!(arena.pattern_kind(p), PatternKind::Rest(_)));
    for (i, &pattern) in patterns.iter().enumerate() {
        let item = compiler.destructure_element_type(ty, i, rest, patterns.len());
        match *arena.pattern_kind(pattern) {
            PatternKind::Ident(sym) => out.push((sym, arena.pattern_id(pattern), item)),
            PatternKind::Tuple(nested) | PatternKind::List(nested) => {
                pattern_leaves_in(arena, compiler, arena.patterns(nested), item.as_ref(), out);
            }
            PatternKind::Rest(Some(sym)) => {
                let part = compiler.destructure_rest_type(ty, i, patterns.len());
                out.push((sym, arena.pattern_id(pattern), part));
            }
            _ => {}
        }
    }
}

/// The patterns and assignment targets of a body that bind a tuple.
struct Sites<'a, 'c> {
    compiler: &'a Compiler<'c>,
    found: Vec<NodeId>,
}

impl Visitor for Sites<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match *arena.stmt_kind(stmt) {
            // Compiled as a function of its own.
            StmtKind::FnDef(_) => return,
            StmtKind::VarDecl { pattern, value: Some(value), .. } => {
                match *arena.pattern_kind(pattern) {
                    PatternKind::Ident(_) => {
                        let pid = arena.pattern_id(pattern);
                        let declared = match self.compiler.node_type(pid) {
                            Type::Unknown | Type::Error => {
                                self.compiler.node_type(arena.expr_id(value))
                            }
                            ty => ty,
                        };
                        if settled_tuple(declared) || self.compiler.holds_only_loans(value) {
                            self.found.push(pid);
                        }
                    }
                    PatternKind::Tuple(patterns) | PatternKind::List(patterns) => {
                        let mut leaves = Vec::new();
                        let ty = self.compiler.node_type(arena.expr_id(value));
                        pattern_leaves_in(
                            arena,
                            self.compiler,
                            arena.patterns(patterns),
                            Some(ty),
                            &mut leaves,
                        );
                        self.found.extend(
                            leaves
                                .into_iter()
                                .filter(|(.., ty)| ty.as_ref().is_some_and(settled_tuple))
                                .map(|(_, id, _)| id),
                        );
                    }
                    _ => {}
                }
            }
            StmtKind::Assign { target, value, .. }
                if matches!(arena.expr_kind(target), ExprKind::Ident(_))
                    && (settled_tuple(self.compiler.node_type(arena.expr_id(target)))
                        || self.compiler.holds_only_loans(value)) =>
            {
                self.found.push(arena.expr_id(target));
            }
            _ => {}
        }
        walk_stmt(self, arena, stmt);
    }
}

impl Compiler<'_> {
    fn holds_only_loans(&self, expr: ExprId) -> bool {
        self.loans_in(expr) == Some(true)
    }

    fn loans_in(&self, expr: ExprId) -> Option<bool> {
        let u = unparen(&self.arena, expr);
        match *self.arena.expr_kind(u) {
            ExprKind::TupleLiteral(items) => {
                let mut lends = false;
                for &item in self.arena.exprs(items) {
                    let ty = self.node_type(self.arena.expr_id(item));
                    if self.may_be_lent(item) {
                        lends = true;
                    } else if ty.is_tensor() || self.is_tuple(item) {
                        return None;
                    }
                }
                Some(lends)
            }
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                Some(self.loans_in(then_expr)? | self.loans_in(else_expr)?)
            }
            _ => None,
        }
    }

    pub(crate) fn is_tuple(&self, expr: ExprId) -> bool {
        matches!(self.node_type(self.arena.expr_id(expr)).strip_borrow(), Type::Tuple(_))
    }

    /// `t[0]`, where `t` is a tuple and what it holds there a tensor.
    pub(crate) fn reads_tuple_tensor(&self, arena: &AstArena, expr: ExprId) -> bool {
        let ExprKind::Subscript { object, index } = *arena.expr_kind(expr) else {
            return false;
        };
        matches!(self.node_type(arena.expr_id(object)).strip_borrow(), Type::Tuple(_))
            && matches!(arena.subscript(index), SubscriptKind::Index(_))
            && self.node_type(arena.expr_id(expr)).is_tensor()
    }

    /// The value of `expr` is only read: no reference is taken for it.
    pub(crate) fn read_tuple(arena: &AstArena, state: &mut FuncState, mut expr: ExprId) {
        state.tuples.reads.insert(arena.expr_id(expr));
        while let ExprKind::Paren(inner) = *arena.expr_kind(expr) {
            expr = inner;
            state.tuples.reads.insert(arena.expr_id(expr));
        }
    }

    pub(crate) fn calls_program_function(&self, state: &FuncState, callee: ExprId) -> bool {
        if self.registry.indirect_callees.contains(&self.arena.expr_id(callee)) {
            return true;
        }
        let uc = unparen(&self.arena, callee);
        match *self.arena.expr_kind(uc) {
            ExprKind::Ident(sym) => {
                if state.variables.contains_key(&sym) {
                    return true;
                }
                let name = self.resolve_sym(sym);
                self.registry.functions.contains_key(name)
                    && !self.types.struct_layouts.contains_key(name)
            }
            ExprKind::MemberAccess { object, .. } => matches!(
                self.node_type(self.arena.expr_id(object)).strip_borrow(),
                Type::Model { .. } | Type::Module { .. }
            ),
            _ => true,
        }
    }

    pub(crate) fn hands_tuple_reference(&self, expr: ExprId) -> bool {
        self.is_tuple(expr)
    }

    pub(crate) fn take_tuple_reference(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
        value: Value,
    ) -> Result<(), CodegenError> {
        let eid = self.arena.expr_id(expr);
        if let Some(passed) = state.tuples.passed.get_mut(&eid) {
            *passed = Some(value);
        }
        let takes = match *self.arena.expr_kind(expr) {
            ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => true,
            ExprKind::Subscript { index, .. } => {
                matches!(self.arena.subscript(index), SubscriptKind::Index(_))
            }
            ExprKind::Call { callee, .. } => !self.calls_program_function(state, callee),
            ExprKind::Pipe { right, .. } => {
                let callee = match *self.arena.expr_kind(right) {
                    ExprKind::Call { callee, .. } => callee,
                    _ => right,
                };
                !self.calls_program_function(state, callee)
            }
            _ => false,
        };
        if takes && self.is_tuple(expr) && !state.tuples.reads.contains(&eid) {
            self.compile_call_by_name(builder, "nsl_tuple_retain", &[value])?;
        }
        Ok(())
    }

    /// Whether a function declared to return `declared` returns a tensor.
    pub(crate) fn declares_tensor(&self, arena: &AstArena, declared: Option<TypeExprId>) -> bool {
        declared.is_some_and(|ty| match *arena.type_kind(ty) {
            TypeExprKind::Tensor { .. } => true,
            TypeExprKind::Named(name) => self.resolve_sym(name) == "Tensor",
            _ => false,
        })
    }

    fn parameters(&self, state: &FuncState, callee: ExprId) -> Option<&[Type]> {
        let callee = unparen(&self.arena, callee);
        let cid = self.arena.expr_id(callee);
        let found = if let Type::Model { methods, .. } = self.node_type(cid).strip_borrow() {
            &methods.iter().find(|(m, _)| self.resolve_sym(*m) == "forward")?.1
        } else {
            match *self.arena.expr_kind(callee) {
                ExprKind::Ident(sym) => {
                    let name = self.resolve_sym(sym);
                    if state.variables.contains_key(&sym)
                        || !self.registry.functions.contains_key(name)
                        || self.types.struct_layouts.contains_key(name)
                    {
                        return None;
                    }
                    self.node_type(cid)
                }
                ExprKind::MemberAccess { object, member } => {
                    let Type::Model { methods, .. } =
                        self.node_type(self.arena.expr_id(object)).strip_borrow()
                    else {
                        return None;
                    };
                    &methods.iter().find(|(m, _)| *m == member)?.1
                }
                _ => return None,
            }
        };
        match found {
            Type::Function { params, .. } => Some(params),
            _ => None,
        }
    }

    pub(crate) fn may_return_a_loan(&self, state: &FuncState, expr: ExprId) -> bool {
        let u = unparen(&self.arena, expr);
        match *self.arena.expr_kind(u) {
            ExprKind::Call { callee, .. } => {
                let model = |ty: &Type| match ty.strip_borrow() {
                    Type::Model { name, .. } => Some(self.resolve_sym(*name).to_string()),
                    _ => None,
                };
                let function = if let Some(name) = model(self.node_type(self.arena.expr_id(callee))) {
                    crate::escape::method_key(&name, "forward")
                } else {
                    let uc = unparen(&self.arena, callee);
                    match *self.arena.expr_kind(uc) {
                        ExprKind::Ident(sym)
                            if Self::called_variable(&self.arena, state, callee).is_none()
                                && self.registry.functions.contains_key(self.resolve_sym(sym)) =>
                        {
                            self.resolve_sym(sym).to_string()
                        }
                        ExprKind::MemberAccess { object, member } => {
                            let Some(name) = model(self.node_type(self.arena.expr_id(object))) else {
                                return false;
                            };
                            crate::escape::method_key(&name, self.resolve_sym(member))
                        }
                        _ => return false,
                    }
                };
                self.stored_refs.may_lend(&function)
                    && !self
                        .parameters(state, callee)
                        .is_some_and(|params| params.iter().all(settled))
            }
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.may_return_a_loan(state, then_expr)
                    || self.may_return_a_loan(state, else_expr)
            }
            _ => false,
        }
    }

    pub(crate) fn pass_tuples(
        &self,
        state: &mut FuncState,
        callee: ExprId,
        args: impl Iterator<Item = ExprId>,
    ) -> Vec<NodeId> {
        let reads = matches!(*self.arena.expr_kind(callee), ExprKind::Ident(sym)
            if matches!(self.resolve_sym(sym), "print" | "len" | "str")
                && !state.variables.contains_key(&sym)
                && !self.registry.functions.contains_key(self.resolve_sym(sym)));
        let args: Vec<ExprId> = args.collect();
        let given: Vec<ExprId> = {
            let params = self.parameters(state, callee);
            let takes = |i: usize| {
                reads || params.and_then(|p| p.get(i)).is_some_and(settled_tuple)
            };
            args.iter()
                .copied()
                .enumerate()
                .filter(|&(i, arg)| {
                    settled_tuple(self.node_type(self.arena.expr_id(arg))) && takes(i)
                })
                .map(|(_, arg)| arg)
                .collect()
        };
        let mut made = Vec::new();
        for arg in given {
            if is_place(&self.arena, arg) {
                Self::read_tuple(&self.arena, state, arg);
            } else {
                let id = self.arena.expr_id(arg);
                state.tuples.passed.insert(id, None);
                made.push(id);
            }
        }
        made
    }

    pub(crate) fn release_passed_tuples(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        made: Vec<NodeId>,
    ) -> Result<(), CodegenError> {
        for arg in made {
            if let Some(Some(value)) = state.tuples.passed.remove(&arg) {
                self.compile_call_by_name(builder, "nsl_tuple_release", &[value])?;
            }
        }
        Ok(())
    }

    /// Before the statements of a body: an empty slot for each place in it
    /// that binds a tuple. The entry block must be current.
    pub(crate) fn open_tuple_slots(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        body: &[StmtId],
    ) {
        let mut sites = Sites { compiler: self, found: Vec::new() };
        for &stmt in body {
            sites.visit_stmt(&self.arena, stmt);
        }
        for site in sites.found {
            let var = builder.declare_var(cl_types::I64);
            let empty = builder.ins().iconst(cl_types::I64, 0);
            builder.def_var(var, empty);
            state.tuples.slots.insert(site, var);
            state.tuples.order.push(var);
        }
    }

    fn hold_tuple(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        site: NodeId,
        value: Value,
    ) -> Result<(), CodegenError> {
        if let Some(slot) = state.tuples.slots.get(&site).copied() {
            let old = builder.use_var(slot);
            self.compile_call_by_name(builder, "nsl_tuple_release", &[old])?;
            builder.def_var(slot, value);
        }
        Ok(())
    }

    /// After a statement: `let name = value` or `name = value` with a tuple.
    pub(crate) fn store_tuple(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        stmt: StmtId,
    ) -> Result<(), CodegenError> {
        let (site, sym, value) = match *self.arena.stmt_kind(stmt) {
            StmtKind::VarDecl { pattern, value: Some(value), .. }
                if let PatternKind::Ident(sym) = *self.arena.pattern_kind(pattern) =>
            {
                (self.arena.pattern_id(pattern), sym, value)
            }
            StmtKind::Assign { target, value, .. }
                if let ExprKind::Ident(sym) = *self.arena.expr_kind(target) =>
            {
                (self.arena.expr_id(target), sym, value)
            }
            _ => return Ok(()),
        };
        if !state.tuples.slots.contains_key(&site)
            || state.current_block.is_some_and(|b| crate::types::is_block_filled(builder, b))
        {
            return Ok(());
        }
        let Some(&(var, cl_types::I64)) = state.variables.get(&sym) else {
            return Ok(());
        };
        let bound = builder.use_var(var);
        if !self.hands_tuple_reference(value) {
            self.compile_call_by_name(builder, "nsl_tuple_retain", &[bound])?;
        }
        self.hold_tuple(builder, state, site, bound)
    }

    /// Before a return: give up what the slots hold.
    pub(crate) fn release_tuple_slots(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
    ) -> Result<(), CodegenError> {
        for var in &state.tuples.order {
            let value = builder.use_var(*var);
            self.compile_call_by_name(builder, "nsl_tuple_release", &[value])?;
        }
        Ok(())
    }

    /// The reference a tuple literal holds to its element `item`, where that
    /// is a tensor.
    pub(crate) fn hand_to_tuple(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        item: ExprId,
        value: Value,
    ) -> Result<(), CodegenError> {
        if self.node_type(self.arena.expr_id(item)).is_tensor()
            && builder.func.dfg.value_type(value) == cl_types::I64
            && self.may_return_a_loan(state, item)
        {
            self.compile_call_by_name(builder, "nsl_tensor_retain", &[value])?;
        } else {
            self.hand_to_container(builder, state, item, value);
        }
        Ok(())
    }

    /// Which of a literal's elements it holds a reference to: the tensors
    /// [`Self::hand_to_tuple`] took one for, and the tuples.
    fn tuple_masks(&self, builder: &FunctionBuilder, items: &[(ExprId, Value)]) -> (i64, i64) {
        let (mut tensors, mut tuples) = (0i64, 0i64);
        for (i, &(item, value)) in items.iter().enumerate().take(64) {
            if (self.node_type(self.arena.expr_id(item)).is_tensor()
                && builder.func.dfg.value_type(value) == cl_types::I64)
                || self.takes_lent_value(builder, item, value)
            {
                tensors |= 1 << i;
            } else if self.is_tuple(item) {
                tuples |= 1 << i;
            }
        }
        (tensors, tuples)
    }

    fn emit_tuple_mark(
        &mut self,
        builder: &mut FunctionBuilder,
        tuple: Value,
        tensors: i64,
        tuples: i64,
    ) -> Result<(), CodegenError> {
        if tensors != 0 || tuples != 0 {
            let tensors = builder.ins().iconst(cl_types::I64, tensors);
            let tuples = builder.ins().iconst(cl_types::I64, tuples);
            self.compile_call_by_name(builder, "nsl_tuple_mark", &[tuple, tensors, tuples])?;
        }
        Ok(())
    }

    /// Record the references the tuple literal `tuple` holds, from its
    /// elements and their values.
    pub(crate) fn mark_tuple(
        &mut self,
        builder: &mut FunctionBuilder,
        tuple: Value,
        items: &[(ExprId, Value)],
    ) -> Result<(), CodegenError> {
        let (tensors, tuples) = self.tuple_masks(builder, items);
        self.emit_tuple_mark(builder, tuple, tensors, tuples)
    }

    /// [`Self::mark_tuple`], with the list literals nested in a literal that
    /// is taken apart counted as its own too.
    fn mark_nested(
        &mut self,
        builder: &mut FunctionBuilder,
        tuple: Value,
        items: &[(ExprId, Value)],
        lists: i64,
    ) -> Result<(), CodegenError> {
        let (tensors, tuples) = self.tuple_masks(builder, items);
        self.emit_tuple_mark(builder, tuple, tensors, tuples | lists)
    }

    /// `let (a, b) = value`. Returns the destructured value, which the
    /// statement's cleanup must not free.
    pub(crate) fn compile_destructuring_let(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        patterns: &[PatternId],
        value: ExprId,
    ) -> Result<Value, CodegenError> {
        let ty = self.node_type(self.arena.expr_id(value)).clone();
        let literal = matches!(
            self.arena.expr_kind(unparen(&self.arena, value)),
            ExprKind::TupleLiteral(_) | ExprKind::ListLiteral(_)
        );
        let place = is_place(&self.arena, value);
        if place {
            Self::read_tuple(&self.arena, state, value);
        }
        let tuple = if literal {
            self.compile_fresh_literal(builder, state, value)?
        } else {
            self.compile_expr(builder, state, value)?
        };
        self.compile_destructure_patterns(builder, state, patterns, tuple, Some(&ty), true)?;
        if settled(&ty) && (literal || (!place && self.is_tuple(value))) {
            self.compile_call_by_name(builder, "nsl_tuple_release", &[tuple])?;
        }
        Ok(tuple)
    }

    pub(crate) fn compile_batch_unpack(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        patterns: &[PatternId],
        value: ExprId,
    ) -> Result<Value, CodegenError> {
        let names = match patterns {
            &[a, b]
                if [a, b]
                    .iter()
                    .all(|&p| matches!(self.arena.pattern_kind(p), PatternKind::Ident(_) | PatternKind::Wildcard)) =>
            {
                [(a, ["x", "input_ids"]), (b, ["y", "labels"])]
            }
            _ => {
                return Err(CodegenError::new(
                    "a data loader's batch unpacks into two names, its inputs and its targets, \
                     as in `let (x, y) = batch`",
                ))
            }
        };
        let batch = self.compile_expr(builder, state, value)?;
        let x = self.compile_string_literal(builder, "x")?;
        let tensors = self.compile_call_by_name(builder, "nsl_dict_contains", &[batch, x])?;
        for (pattern, [tensor_key, token_key]) in names {
            let PatternKind::Ident(sym) = *self.arena.pattern_kind(pattern) else {
                continue;
            };
            let tensor_key = self.compile_string_literal(builder, tensor_key)?;
            let token_key = self.compile_string_literal(builder, token_key)?;
            let key = builder.ins().select(tensors, tensor_key, token_key);
            let stored = self.compile_call_by_name(builder, "nsl_dict_get_str", &[batch, key])?;
            let copy = self.compile_call_by_name(builder, "nsl_tensor_clone_traced", &[stored])?;
            state.cleanup.tensor_temporaries.push(copy);
            self.set_ownership(builder, state, copy, Ownership::Owned);
            let pid = self.arena.pattern_id(pattern);
            let ty = match self.node_type(pid) {
                ty if ty.is_tensor() => ty.clone(),
                _ => Type::Tensor {
                    shape: Shape::unknown(),
                    dtype: DType::Unknown,
                    device: Device::Unknown,
                },
            };
            self.bind_element(builder, state, sym, pid, copy, Some(ty))?;
        }
        Ok(batch)
    }

    fn compile_fresh_literal(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        value: ExprId,
    ) -> Result<Value, CodegenError> {
        let value = unparen(&self.arena, value);
        let (ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items)) =
            *self.arena.expr_kind(value)
        else {
            return self.compile_expr(builder, state, value);
        };
        let items = self.arena.exprs(items).to_vec();
        let item_tys = match self.node_type(self.arena.expr_id(value)) {
            Type::Tuple(tys) if tys.len() == items.len() => tys.clone(),
            Type::List(ty) => vec![ty.as_ref().clone(); items.len()],
            _ => vec![Type::Unknown; items.len()],
        };
        let tuple = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        let mut pushed = Vec::with_capacity(items.len());
        let mut lists = 0i64;
        for (i, (item, ty)) in items.into_iter().zip(&item_tys).enumerate() {
            let item = unparen(&self.arena, item);
            let val = self.compile_fresh_literal(builder, state, item)?;
            let slot = self.element_slot(builder, val, ty);
            self.compile_call_by_name(builder, "nsl_list_push", &[tuple, slot])?;
            self.hand_to_tuple(builder, state, item, val)?;
            if matches!(self.arena.expr_kind(item), ExprKind::ListLiteral(_)) && i < 64 {
                lists |= 1 << i;
            }
            pushed.push((item, val));
        }
        self.mark_nested(builder, tuple, &pushed, lists)?;
        Ok(tuple)
    }

    /// Bind one name of a destructuring to `item`, what its place holds.
    pub(crate) fn bind_element(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        sym: Symbol,
        pattern: NodeId,
        item: Value,
        ty: Option<Type>,
    ) -> Result<(), CodegenError> {
        match ty.as_ref().map(Type::strip_borrow) {
            Some(element) if element.is_tensor() => {
                let val = self.read_slot(builder, item, element);
                self.compile_call_by_name(builder, "nsl_tensor_retain", &[val])?;
                let ty = element.clone();
                self.bind_owned_name(builder, state, sym, pattern, val, ty);
            }
            element => {
                let tuple = matches!(element, Some(Type::Tuple(_)));
                // A list inside a literal that is taken apart outlives it.
                let list = matches!(element, Some(Type::List(_)));
                let unsure = element.is_none_or(Type::is_indeterminate);
                self.bind_slot(builder, state, sym, item, ty.clone(), true);
                if tuple || list {
                    self.compile_call_by_name(builder, "nsl_tuple_retain", &[item])?;
                }
                if tuple {
                    self.hold_tuple(builder, state, pattern, item)?;
                }
                if unsure {
                    self.mark_borrowed_binding(state, sym, &ty.unwrap_or(Type::Unknown));
                }
            }
        }
        Ok(())
    }

    /// Bind `sym` to `part`, the tuple or list a `*rest` pattern made.
    pub(crate) fn bind_rest(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        sym: Symbol,
        pattern: NodeId,
        part: Value,
        ty: Option<Type>,
    ) -> Result<(), CodegenError> {
        self.bind_slot(builder, state, sym, part, ty, true);
        self.hold_tuple(builder, state, pattern, part)
    }

    /// Whether the name this pattern binds releases its tensor when it is
    /// bound again.
    pub(crate) fn owns_binding(&self, state: &FuncState, pattern: NodeId) -> bool {
        !state.flags.in_dtype_method
            && state.ownership.lowering.is_none()
            && self.stored_refs.releases_on_rebind(pattern)
    }

    /// Bind `sym` to `val`, a tensor whose reference the name now owns, and
    /// where it may, release what it held before.
    pub(crate) fn bind_owned_name(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        sym: Symbol,
        pattern: NodeId,
        val: Value,
        ty: Type,
    ) {
        // A name that is a borrow on some path to here stays one.
        let may_borrow = may_be_borrowed_on_another_path(state, sym);
        let cl_type = builder.func.dfg.value_type(val);
        let slot = state.variables.get(&sym).filter(|(_, t)| *t == cl_type).copied();
        match slot {
            // The name keeps its variable: with a new one, a path around
            // this `let` would read it unset.
            Some((var, _)) if !state.dataloader_symbols.contains(&sym) => {
                if self.owns_binding(state, pattern) {
                    self.eltls_clear_old_slot(builder, state, sym);
                }
                builder.def_var(var, val);
            }
            _ => {
                let var = builder.declare_var(cl_type);
                builder.def_var(var, val);
                state.variables.insert(sym, (var, cl_type));
            }
        }
        state.dataloader_symbols.remove(&sym);
        if may_borrow {
            mark_borrowed_name(state, sym);
        } else {
            state.variable_types.insert(sym, ty);
            state.non_owning_symbols.remove(&sym);
        }
        // `val` came with a reference.
        self.note_slot(builder, state, sym, false);
    }

    /// Before a statement whose parts may not all run. There is one record of
    /// what each name holds, updated in program order, so a `let` or a row
    /// loop on one path would make a name own its tensor on all of them, and
    /// a later release would free what a path that skipped it only borrowed.
    /// Call [`Self::keep_lent`] where each further path starts and
    /// [`Self::end_paths`] where they meet.
    pub(crate) fn begin_paths(&self, state: &mut FuncState) {
        let names = state.variables.keys();
        let lent = names.filter_map(|&name| Some((name, lent(state, name)?))).collect();
        state.lent_paths.push(lent);
    }

    /// The names that held no reference where the paths split hold none here,
    /// unless they took one before: releases pass them by.
    pub(crate) fn keep_lent(&self, state: &mut FuncState) {
        let Some(lent) = state.lent_paths.pop() else {
            return;
        };
        for (&name, was) in &lent {
            if was.borrowed {
                state.non_owning_symbols.insert(name);
            }
            if was.untyped && typed_tensor(state, name) {
                mark_borrowed_name(state, name);
            }
        }
        state.lent_paths.push(lent);
    }

    pub(crate) fn end_paths(&self, state: &mut FuncState) {
        self.keep_lent(state);
        state.lent_paths.pop();
    }

    /// `sym` was just bound to (part of) a value of type `ty` that somebody
    /// else holds, by a `for`, `while let` or `match` pattern: keep the sweeps
    /// off it, also where an earlier local of this name was a tensor.
    pub(crate) fn mark_borrowed_binding(&self, state: &mut FuncState, sym: Symbol, ty: &Type) {
        let tensor = |t: &Type| t.is_tensor() || t.is_indeterminate();
        if tensor(ty) || state.variable_types.get(&sym).is_some_and(tensor) {
            mark_borrowed_name(state, sym);
        }
    }

    /// One output of a `grad` block: `val` is a tensor with a reference for
    /// whatever it is bound to.
    pub(crate) fn bind_grad_output(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
        val: Value,
    ) -> Result<(), CodegenError> {
        let pid = self.arena.pattern_id(pattern);
        match *self.arena.pattern_kind(pattern) {
            PatternKind::Ident(sym) if self.owns_binding(state, pid) => {
                let ty = Type::Tensor {
                    shape: Shape::unknown(),
                    dtype: DType::Unknown,
                    device: Device::Unknown,
                };
                self.bind_owned_name(builder, state, sym, pid, val, ty);
            }
            PatternKind::Ident(sym) => {
                let var = match state.variables.get(&sym) {
                    Some(&(var, cl_types::I64)) if !state.dataloader_symbols.contains(&sym) => var,
                    _ => builder.declare_var(cl_types::I64),
                };
                builder.def_var(var, val);
                state.variables.insert(sym, (var, cl_types::I64));
                self.note_slot(builder, state, sym, false);
            }
            PatternKind::Wildcard => {
                self.compile_call_by_name(builder, "nsl_tensor_free", &[val])?;
            }
            _ => {}
        }
        Ok(())
    }

    /// The names a loop body binds to a tensor reference of their own other
    /// than by a `let name = ...` at its top level: what `let (a, b) = ...`
    /// and `grad` bind, and a `let` inside an `if` or a `match`. Predeclared
    /// with the other loop lets, so each iteration releases the one before.
    pub(crate) fn loop_owned_bindings(&self, state: &FuncState, body: &Block) -> Vec<Symbol> {
        let mut names = Vec::new();
        self.collect_owned_bindings(state, body, false, false, &mut names);
        names.retain(|sym| {
            !self.types.module_consts.contains_key(sym)
                && !self.registry.functions.contains_key(self.resolve_sym(*sym))
        });
        names
    }

    fn collect_owned_bindings(
        &self,
        state: &FuncState,
        block: &Block,
        nested: bool,
        in_grad: bool,
        out: &mut Vec<Symbol>,
    ) {
        for &stmt in self.arena.stmts(block.stmts) {
            let kind = match self.arena.stmt_kind(stmt) {
                StmtKind::Decorated { stmt, .. } => self.arena.stmt_kind(*stmt),
                kind => kind,
            };
            match kind {
                StmtKind::VarDecl { pattern, value: Some(value), .. } => {
                    match *self.arena.pattern_kind(*pattern) {
                        PatternKind::Ident(sym)
                            if nested
                                && (self.releasing.lets.contains(&self.arena.pattern_id(*pattern))
                                    || (self.node_type(self.arena.expr_id(*value)).is_tensor()
                                        && self.owns_binding(state, self.arena.pattern_id(*pattern)))
                                    || (!in_grad
                                        && self.reads_list_tensor_for_a_name(state, *value))) =>
                        {
                            out.push(sym);
                        }
                        PatternKind::Tuple(patterns) | PatternKind::List(patterns) => {
                            let mut leaves = Vec::new();
                            pattern_leaves(
                                self,
                                self.arena.patterns(patterns),
                                Some(self.node_type(self.arena.expr_id(*value))),
                                &mut leaves,
                            );
                            out.extend(leaves.into_iter().filter_map(|(sym, id, ty)| {
                                (ty.is_some_and(|t| t.is_tensor()) && self.owns_binding(state, id))
                                    .then_some(sym)
                            }));
                        }
                        _ => {}
                    }
                }
                StmtKind::GradBlock(grad) => {
                    if let Some(outputs) = grad.outputs
                        && let PatternKind::Tuple(parts) = *self.arena.pattern_kind(outputs)
                    {
                        out.extend(self.arena.patterns(parts).iter().filter_map(|&part| {
                            match *self.arena.pattern_kind(part) {
                                PatternKind::Ident(sym)
                                    if self.owns_binding(state, self.arena.pattern_id(part)) =>
                                {
                                    Some(sym)
                                }
                                _ => None,
                            }
                        }));
                    }
                    if !self.grad_uses_source_ad(grad) {
                        self.collect_owned_bindings(state, &grad.body, true, true, out);
                    }
                }
                StmtKind::If { then_block, elif_clauses, else_block, .. } => {
                    self.collect_owned_bindings(state, then_block, true, in_grad, out);
                    for (_, block) in self.arena.elifs(*elif_clauses) {
                        self.collect_owned_bindings(state, block, true, in_grad, out);
                    }
                    if let Some(block) = else_block {
                        self.collect_owned_bindings(state, block, true, in_grad, out);
                    }
                }
                StmtKind::Match { arms, .. } => {
                    for arm in self.arena.match_arms(*arms) {
                        self.collect_owned_bindings(state, &arm.body, true, in_grad, out);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Whether `sym` is bound here on some paths only, and on the others may still
/// hold a value it has no reference to (a `for` or `match` name, a list
/// element, or something that is not a tensor at all).
fn may_be_borrowed_on_another_path(state: &FuncState, sym: Symbol) -> bool {
    let conditional = state.flags.conditional_depth > 0 || !state.loop_stack.is_empty();
    conditional && state.variables.contains_key(&sym) && lent(state, sym).is_some()
}

/// How `sym` holds what it has no reference to, if it does.
fn lent(state: &FuncState, sym: Symbol) -> Option<Lent> {
    let borrowed = state.non_owning_symbols.contains(&sym);
    let untyped = !state.eltls_loop_predeclared.contains(&sym) && !typed_tensor(state, sym);
    (borrowed || untyped).then_some(Lent { borrowed, untyped })
}

fn typed_tensor(state: &FuncState, sym: Symbol) -> bool {
    let ty = state.variable_types.get(&sym);
    ty.is_some_and(|t| t.is_tensor() || t.is_indeterminate())
}

/// `sym` now holds a tensor it has no reference of its own to. The sweeps and
/// the release on rebinding pass over a name whose type is not a tensor's.
pub(crate) fn mark_borrowed_name(state: &mut FuncState, sym: Symbol) {
    let was = state.variable_types.get(&sym);
    if was.is_none_or(|t| t.is_tensor() || t.is_indeterminate()) {
        state.variable_types.insert(sym, Type::Void);
    }
}
