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
use nsl_ast::expr::{Expr, ExprKind, SubscriptKind};
use nsl_ast::pattern::{Pattern, PatternKind};
use nsl_ast::stmt::{Block, Stmt, StmtKind};
use nsl_ast::types::{TypeExpr, TypeExprKind};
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
pub(crate) fn declares_tuple(declared: Option<&TypeExpr>) -> bool {
    declared.is_some_and(|ty| match &ty.kind {
        TypeExprKind::Tuple(_) => true,
        TypeExprKind::Borrow(inner) => declares_tuple(Some(inner)),
        _ => false,
    })
}

/// The expression inside any parentheses.
pub(crate) fn unparen(expr: &Expr) -> &Expr {
    match &expr.kind {
        ExprKind::Paren(inner) => unparen(inner),
        _ => expr,
    }
}

/// Whether `expr` names a value that lives somewhere else: a variable, a
/// field or an element.
pub(crate) fn is_place(expr: &Expr) -> bool {
    match &unparen(expr).kind {
        ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => true,
        ExprKind::Subscript { index, .. } => matches!(**index, SubscriptKind::Index(_)),
        _ => false,
    }
}

/// The names `patterns` bind from a value of type `ty`, each with its pattern's
/// node and its type. A `*rest` name comes with the type of what it takes.
pub(crate) fn pattern_leaves(
    compiler: &Compiler<'_>,
    patterns: &[Pattern],
    ty: Option<&Type>,
    out: &mut Vec<(Symbol, NodeId, Option<Type>)>,
) {
    let rest = patterns.iter().position(|p| matches!(p.kind, PatternKind::Rest(_)));
    for (i, pattern) in patterns.iter().enumerate() {
        let item = compiler.destructure_element_type(ty, i, rest, patterns.len());
        match &pattern.kind {
            PatternKind::Ident(sym) => out.push((*sym, pattern.id, item)),
            PatternKind::Tuple(nested) | PatternKind::List(nested) => {
                pattern_leaves(compiler, nested, item.as_ref(), out);
            }
            PatternKind::Rest(Some(sym)) => {
                let part = compiler.destructure_rest_type(ty, i, patterns.len());
                out.push((*sym, pattern.id, part));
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
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            // Compiled as a function of its own.
            StmtKind::FnDef(_) => return,
            StmtKind::VarDecl { pattern, value: Some(value), .. } => match &pattern.kind {
                PatternKind::Ident(_) => {
                    let declared = match self.compiler.node_type(pattern.id) {
                        Type::Unknown | Type::Error => self.compiler.node_type(value.id),
                        ty => ty,
                    };
                    if settled_tuple(declared) || self.compiler.holds_only_loans(value) {
                        self.found.push(pattern.id);
                    }
                }
                PatternKind::Tuple(patterns) | PatternKind::List(patterns) => {
                    let mut leaves = Vec::new();
                    let ty = self.compiler.node_type(value.id);
                    pattern_leaves(self.compiler, patterns, Some(ty), &mut leaves);
                    self.found.extend(
                        leaves
                            .into_iter()
                            .filter(|(.., ty)| ty.as_ref().is_some_and(settled_tuple))
                            .map(|(_, id, _)| id),
                    );
                }
                _ => {}
            },
            StmtKind::Assign { target, value, .. }
                if matches!(target.kind, ExprKind::Ident(_))
                    && (settled_tuple(self.compiler.node_type(target.id))
                        || self.compiler.holds_only_loans(value)) =>
            {
                self.found.push(target.id);
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }
}

impl Compiler<'_> {
    /// Whether `expr` is a tuple literal, or an `if` choosing between such,
    /// whose references are all ones it takes to what it is lent
    /// ([`Self::takes_lent_value`]). Giving such a tuple up undoes those and
    /// can free nothing else, so the name it is bound to does that whatever
    /// the types say.
    fn holds_only_loans(&self, expr: &Expr) -> bool {
        self.loans_in(expr) == Some(true)
    }

    /// `None` if `expr` may hold a reference of another sort, else whether it
    /// takes any to what it is lent.
    fn loans_in(&self, expr: &Expr) -> Option<bool> {
        match &unparen(expr).kind {
            ExprKind::TupleLiteral(items) => {
                let mut lends = false;
                for item in items {
                    let ty = self.node_type(item.id);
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

    pub(crate) fn is_tuple(&self, expr: &Expr) -> bool {
        matches!(self.node_type(expr.id).strip_borrow(), Type::Tuple(_))
    }

    /// `t[0]`, where `t` is a tuple and what it holds there a tensor.
    pub(crate) fn reads_tuple_tensor(&self, expr: &Expr) -> bool {
        let ExprKind::Subscript { object, index } = &expr.kind else {
            return false;
        };
        self.is_tuple(object)
            && matches!(**index, SubscriptKind::Index(_))
            && self.node_type(expr.id).is_tensor()
    }

    /// The value of `expr` is only read: no reference is taken for it.
    pub(crate) fn read_tuple(state: &mut FuncState, mut expr: &Expr) {
        state.tuples.reads.insert(expr.id);
        while let ExprKind::Paren(inner) = &expr.kind {
            expr = inner;
            state.tuples.reads.insert(expr.id);
        }
    }

    /// Whether calling `callee` runs a function of the program. Such a
    /// function takes its own reference to whatever it keeps of its
    /// arguments, and hands the caller one with the tuple it returns.
    pub(crate) fn calls_program_function(&self, state: &FuncState, callee: &Expr) -> bool {
        // A call through a function value, wherever it was found: a struct's
        // field, say. (Noted once the call is compiled.)
        if self.registry.indirect_callees.contains(&callee.id) {
            return true;
        }
        match &unparen(callee).kind {
            ExprKind::Ident(sym) => {
                if state.variables.contains_key(sym) {
                    return true;
                }
                let name = self.resolve_sym(*sym);
                self.registry.functions.contains_key(name)
                    && !self.types.struct_layouts.contains_key(name)
            }
            ExprKind::MemberAccess { object, .. } => matches!(
                self.node_type(object.id).strip_borrow(),
                Type::Model { .. } | Type::Module { .. }
            ),
            _ => true,
        }
    }

    /// Whether compiling `expr` hands the caller a reference to a tuple: only
    /// where it is tuple-typed. A function takes one for a value it returns
    /// that it knows to be a tuple. One of unknown type, such as a lambda
    /// gives when it reads a list typed after it was made, comes back with
    /// none, so whoever keeps it takes its own.
    pub(crate) fn hands_tuple_reference(&self, expr: &Expr) -> bool {
        self.is_tuple(expr)
    }

    /// Run on every compiled expression.
    pub(crate) fn take_tuple_reference(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        value: Value,
    ) -> Result<(), CodegenError> {
        if let Some(passed) = state.tuples.passed.get_mut(&expr.id) {
            *passed = Some(value);
        }
        // A literal, a slice or a concatenation is a tuple of its own, and an
        // `if` or a block hands on what its arms gave it.
        let takes = match &expr.kind {
            ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => true,
            ExprKind::Subscript { index, .. } => matches!(**index, SubscriptKind::Index(_)),
            ExprKind::Call { callee, .. } => !self.calls_program_function(state, callee),
            ExprKind::Pipe { right, .. } => {
                let callee = match &right.kind {
                    ExprKind::Call { callee, .. } => callee,
                    _ => right,
                };
                !self.calls_program_function(state, callee)
            }
            _ => false,
        };
        if takes && self.is_tuple(expr) && !state.tuples.reads.contains(&expr.id) {
            self.compile_call_by_name(builder, "nsl_tuple_retain", &[value])?;
        }
        Ok(())
    }

    /// Whether a function declared to return `declared` returns a tensor.
    pub(crate) fn declares_tensor(&self, declared: Option<&TypeExpr>) -> bool {
        declared.is_some_and(|ty| match &ty.kind {
            TypeExprKind::Tensor { .. } => true,
            TypeExprKind::Named(name) => self.resolve_sym(*name) == "Tensor",
            _ => false,
        })
    }

    /// The declared parameter types of the function or model method that a
    /// call of `callee` runs, where that is known here.
    fn parameters(&self, state: &FuncState, callee: &Expr) -> Option<&[Type]> {
        let callee = unparen(callee);
        let found = if let Type::Model { methods, .. } = self.node_type(callee.id).strip_borrow() {
            // `m(x)` runs the model's `forward`.
            &methods.iter().find(|(m, _)| self.resolve_sym(*m) == "forward")?.1
        } else {
            match &callee.kind {
                ExprKind::Ident(sym) => {
                    let name = self.resolve_sym(*sym);
                    // A function value may be any function.
                    if state.variables.contains_key(sym)
                        || !self.registry.functions.contains_key(name)
                        || self.types.struct_layouts.contains_key(name)
                    {
                        return None;
                    }
                    self.node_type(callee.id)
                }
                ExprKind::MemberAccess { object, member } => {
                    let Type::Model { methods, .. } = self.node_type(object.id).strip_borrow()
                    else {
                        return None;
                    };
                    &methods.iter().find(|(m, _)| m == member)?.1
                }
                _ => return None,
            }
        };
        match found {
            Type::Function { params, .. } => Some(params),
            _ => None,
        }
    }

    /// Whether `expr` may hand back a tensor its callee was only lent. A
    /// function that does not know what a parameter holds may return it
    /// without taking a reference (the `return` lowering goes by the type), so
    /// a tuple must not take such a result for a reference of its own.
    pub(crate) fn may_return_a_loan(&self, state: &FuncState, expr: &Expr) -> bool {
        match &unparen(expr).kind {
            ExprKind::Call { callee, .. } => {
                let model = |ty: &Type| match ty.strip_borrow() {
                    Type::Model { name, .. } => Some(self.resolve_sym(*name).to_string()),
                    _ => None,
                };
                // The function or method the call runs, if it is one of the
                // program's.
                let function = if let Some(name) = model(self.node_type(callee.id)) {
                    crate::escape::method_key(&name, "forward")
                } else {
                    match &unparen(callee).kind {
                        // A call written `(f)(x)` of a variable calls what it
                        // holds. A bare `f(x)` runs the function, whatever an
                        // earlier block bound to that name.
                        ExprKind::Ident(sym)
                            if Self::called_variable(state, callee).is_none()
                                && self.registry.functions.contains_key(self.resolve_sym(*sym)) =>
                        {
                            self.resolve_sym(*sym).to_string()
                        }
                        ExprKind::MemberAccess { object, member } => {
                            let Some(name) = model(self.node_type(object.id)) else {
                                return false;
                            };
                            crate::escape::method_key(&name, self.resolve_sym(*member))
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

    /// Before a call: a tuple given to `print`, `len`, `str`, or to a parameter
    /// declared to be that tuple, is kept there only with a reference taken
    /// there. One that lives somewhere else is then only read, and one made for
    /// the call is released after it, by [`Self::release_passed_tuples`]. Any
    /// other parameter may keep it with no reference of its own, so the one
    /// taken here stays.
    pub(crate) fn pass_tuples<'e>(
        &self,
        state: &mut FuncState,
        callee: &Expr,
        args: impl Iterator<Item = &'e Expr>,
    ) -> Vec<NodeId> {
        let reads = matches!(&callee.kind, ExprKind::Ident(sym)
            if matches!(self.resolve_sym(*sym), "print" | "len" | "str")
                && !state.variables.contains_key(sym)
                && !self.registry.functions.contains_key(self.resolve_sym(*sym)));
        let args: Vec<&Expr> = args.collect();
        let given: Vec<&Expr> = {
            let params = self.parameters(state, callee);
            let takes = |i: usize| {
                reads || params.and_then(|p| p.get(i)).is_some_and(settled_tuple)
            };
            args.iter()
                .enumerate()
                .filter(|(i, arg)| settled_tuple(self.node_type(arg.id)) && takes(*i))
                .map(|(_, arg)| *arg)
                .collect()
        };
        let mut made = Vec::new();
        for arg in given {
            if is_place(arg) {
                Self::read_tuple(state, arg);
            } else {
                state.tuples.passed.insert(arg.id, None);
                made.push(arg.id);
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
        body: &[Stmt],
    ) {
        let mut sites = Sites { compiler: self, found: Vec::new() };
        for stmt in body {
            sites.visit_stmt(stmt);
        }
        for site in sites.found {
            let var = builder.declare_var(cl_types::I64);
            let empty = builder.ins().iconst(cl_types::I64, 0);
            builder.def_var(var, empty);
            state.tuples.slots.insert(site, var);
            state.tuples.order.push(var);
        }
    }

    /// The binding at `site` now holds the reference to `value`; give up the
    /// one it took the last time.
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
        stmt: &Stmt,
    ) -> Result<(), CodegenError> {
        let (site, sym, value) = match &stmt.kind {
            StmtKind::VarDecl { pattern, value: Some(value), .. }
                if let PatternKind::Ident(sym) = pattern.kind =>
            {
                (pattern.id, sym, value)
            }
            StmtKind::Assign { target, value, .. }
                if let ExprKind::Ident(sym) = target.kind =>
            {
                (target.id, sym, value)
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
        item: &Expr,
        value: Value,
    ) -> Result<(), CodegenError> {
        if self.node_type(item.id).is_tensor()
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
    fn tuple_masks(&self, builder: &FunctionBuilder, items: &[(&Expr, Value)]) -> (i64, i64) {
        let (mut tensors, mut tuples) = (0i64, 0i64);
        for (i, (item, value)) in items.iter().enumerate().take(64) {
            // A value of unknown type is released only if it is a tensor.
            if (self.node_type(item.id).is_tensor()
                && builder.func.dfg.value_type(*value) == cl_types::I64)
                || self.takes_lent_value(builder, item, *value)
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
        items: &[(&Expr, Value)],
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
        items: &[(&Expr, Value)],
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
        patterns: &[Pattern],
        value: &Expr,
    ) -> Result<Value, CodegenError> {
        let ty = self.node_type(value.id).clone();
        let literal = matches!(
            unparen(value).kind,
            ExprKind::TupleLiteral(_) | ExprKind::ListLiteral(_)
        );
        let place = is_place(value);
        if place {
            Self::read_tuple(state, value);
        }
        let tuple = if literal {
            self.compile_fresh_literal(builder, state, value)?
        } else {
            self.compile_expr(builder, state, value)?
        };
        self.compile_destructure_patterns(builder, state, patterns, tuple, Some(&ty), true)?;
        // A tuple made for this statement goes with it: the names have
        // references of their own, unless some of them have an unknown type.
        if settled(&ty) && (literal || (!place && self.is_tuple(value))) {
            self.compile_call_by_name(builder, "nsl_tuple_release", &[tuple])?;
        }
        Ok(tuple)
    }

    /// `let (x, y) = batch`: the inputs and targets of a data loader's batch,
    /// the fields `x` and `y` of a `TensorLoader`'s and `input_ids` and
    /// `labels` of a `DataLoader`'s, each read as `batch.x` is. Returns the
    /// batch.
    pub(crate) fn compile_batch_unpack(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        patterns: &[Pattern],
        value: &Expr,
    ) -> Result<Value, CodegenError> {
        let names = match patterns {
            [a, b]
                if [a, b]
                    .iter()
                    .all(|p| matches!(p.kind, PatternKind::Ident(_) | PatternKind::Wildcard)) =>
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
            let PatternKind::Ident(sym) = pattern.kind else {
                continue;
            };
            let tensor_key = self.compile_string_literal(builder, tensor_key)?;
            let token_key = self.compile_string_literal(builder, token_key)?;
            let key = builder.ins().select(tensors, tensor_key, token_key);
            let stored = self.compile_call_by_name(builder, "nsl_dict_get_str", &[batch, key])?;
            // Traced, so that the gradient reaches the batch's tensor.
            let copy = self.compile_call_by_name(builder, "nsl_tensor_clone_traced", &[stored])?;
            state.cleanup.tensor_temporaries.push(copy);
            self.set_ownership(builder, state, copy, Ownership::Owned);
            let ty = match self.node_type(pattern.id) {
                ty if ty.is_tensor() => ty.clone(),
                _ => Type::Tensor {
                    shape: Shape::unknown(),
                    dtype: DType::Unknown,
                    device: Device::Unknown,
                },
            };
            self.bind_element(builder, state, sym, pattern.id, copy, Some(ty))?;
        }
        Ok(batch)
    }

    /// A literal that is taken apart where it is written. It holds a reference
    /// to every tensor in it, a list literal and anything nested included: it
    /// is gone by the end of the statement.
    fn compile_fresh_literal(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        value: &Expr,
    ) -> Result<Value, CodegenError> {
        let value = unparen(value);
        let (ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items)) = &value.kind else {
            return self.compile_expr(builder, state, value);
        };
        let item_tys = match self.node_type(value.id) {
            Type::Tuple(tys) if tys.len() == items.len() => tys.clone(),
            Type::List(ty) => vec![ty.as_ref().clone(); items.len()],
            _ => vec![Type::Unknown; items.len()],
        };
        let tuple = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        let mut pushed = Vec::with_capacity(items.len());
        let mut lists = 0i64;
        for (i, (item, ty)) in items.iter().zip(&item_tys).enumerate() {
            let item = unparen(item);
            let val = self.compile_fresh_literal(builder, state, item)?;
            let slot = self.element_slot(builder, val, ty);
            self.compile_call_by_name(builder, "nsl_list_push", &[tuple, slot])?;
            self.hand_to_tuple(builder, state, item, val)?;
            if matches!(item.kind, ExprKind::ListLiteral(_)) && i < 64 {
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
        pattern: &Pattern,
        val: Value,
    ) -> Result<(), CodegenError> {
        match &pattern.kind {
            PatternKind::Ident(sym) if self.owns_binding(state, pattern.id) => {
                let ty = Type::Tensor {
                    shape: Shape::unknown(),
                    dtype: DType::Unknown,
                    device: Device::Unknown,
                };
                self.bind_owned_name(builder, state, *sym, pattern.id, val, ty);
            }
            // The name also holds borrowed values: nothing is released early.
            PatternKind::Ident(sym) => {
                let var = match state.variables.get(sym) {
                    Some(&(var, cl_types::I64)) if !state.dataloader_symbols.contains(sym) => var,
                    _ => builder.declare_var(cl_types::I64),
                };
                builder.def_var(var, val);
                state.variables.insert(*sym, (var, cl_types::I64));
                self.note_slot(builder, state, *sym, false);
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
        // A predeclared slot reads as zero until its `let`: not for a name
        // that means something else there.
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
        for stmt in &block.stmts {
            let kind = match &stmt.kind {
                StmtKind::Decorated { stmt, .. } => &stmt.kind,
                kind => kind,
            };
            match kind {
                StmtKind::VarDecl { pattern, value: Some(value), .. } => match &pattern.kind {
                    PatternKind::Ident(sym)
                        if nested
                            && (self.releasing.lets.contains(&pattern.id)
                                || (self.node_type(value.id).is_tensor()
                                    && self.owns_binding(state, pattern.id))
                                // `name = xs[i]` of a releasing list takes a
                                // reference each time it runs. Not in a `grad`
                                // block, where it only borrows.
                                || (!in_grad
                                    && self.reads_list_tensor_for_a_name(state, value))) =>
                    {
                        out.push(*sym);
                    }
                    PatternKind::Tuple(patterns) | PatternKind::List(patterns) => {
                        let mut leaves = Vec::new();
                        pattern_leaves(self, patterns, Some(self.node_type(value.id)), &mut leaves);
                        out.extend(leaves.into_iter().filter_map(|(sym, id, ty)| {
                            (ty.is_some_and(|t| t.is_tensor()) && self.owns_binding(state, id))
                                .then_some(sym)
                        }));
                    }
                    _ => {}
                },
                StmtKind::GradBlock(grad) => {
                    if let Some(Pattern { kind: PatternKind::Tuple(parts), .. }) = &grad.outputs {
                        out.extend(parts.iter().filter_map(|part| match part.kind {
                            PatternKind::Ident(sym) if self.owns_binding(state, part.id) => {
                                Some(sym)
                            }
                            _ => None,
                        }));
                    }
                    // The body's `let`s are variables only when the block
                    // runs on the tape; source AD frees its intermediates
                    // itself.
                    if !self.grad_uses_source_ad(grad) {
                        self.collect_owned_bindings(state, &grad.body, true, true, out);
                    }
                }
                StmtKind::If { then_block, elif_clauses, else_block, .. } => {
                    self.collect_owned_bindings(state, then_block, true, in_grad, out);
                    for (_, block) in elif_clauses {
                        self.collect_owned_bindings(state, block, true, in_grad, out);
                    }
                    if let Some(block) = else_block {
                        self.collect_owned_bindings(state, block, true, in_grad, out);
                    }
                }
                StmtKind::Match { arms, .. } => {
                    for arm in arms {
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
