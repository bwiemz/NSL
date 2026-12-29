//! Who holds what comes back, where the checker does not know.
//!
//! Under `-> Tensor` the caller takes the returned tensor for its own. A value
//! of unknown type may be one the function was only lent: what a parameter
//! holds, an element or a field of something, a global. It takes a reference
//! to such a value and to no other, because nothing gives back the reference
//! to a value it made.
//!
//! A function value may hand an argument straight back (`|v| v`), and its
//! caller takes the result for its own too. Where the result is kept, the
//! caller takes a reference when the result is an argument somebody else
//! holds. It compares addresses: nothing is read at a value that may be no
//! tensor. An argument of unknown type cannot be given a reference this way,
//! so a name bound to such a call's result releases nothing.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types as cl_types, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;

use nsl_ast::decl::Param;
use nsl_ast::expr::{Arg, Expr, ExprKind};
use nsl_ast::operator::{AssignOp, BinOp};
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::visitor::{walk_expr, walk_stmt, Visitor};
use nsl_ast::{NodeId, Symbol};
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::stored_refs::pattern_names;
use crate::tuple_ownership::unparen;

/// What a function declared `-> Tensor` can hand back without holding.
pub(crate) struct ReturnSources {
    /// The incoming values of the parameters that may hold a tensor.
    params: Vec<Value>,
    body: Bindings,
}

/// What the names of one function body are bound to.
#[derive(Default)]
struct Bindings {
    params: HashSet<Symbol>,
    /// `let name = value` and `name = value`.
    values: HashMap<Symbol, Vec<Expr>>,
    /// Names a pattern binds: `for`, `while let`, `match`, destructuring,
    /// comprehensions and `grad`.
    patterns: HashSet<Symbol>,
}

impl Visitor for Bindings {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            // Bodies of their own.
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => return,
            StmtKind::VarDecl { pattern, value, .. } => match (&pattern.kind, value) {
                (PatternKind::Ident(name), Some(value)) => {
                    self.values.entry(*name).or_default().push(value.clone());
                }
                _ => pattern_names(pattern, &mut self.patterns),
            },
            StmtKind::Assign { target, op: AssignOp::Assign, value } => {
                if let ExprKind::Ident(name) = target.kind {
                    self.values.entry(name).or_default().push(value.clone());
                }
            }
            StmtKind::For { pattern, .. } | StmtKind::WhileLet { pattern, .. } => {
                pattern_names(pattern, &mut self.patterns);
            }
            StmtKind::Match { arms, .. } => {
                for arm in arms {
                    pattern_names(&arm.pattern, &mut self.patterns);
                }
            }
            StmtKind::GradBlock(grad) => {
                if let Some(outputs) = &grad.outputs {
                    pattern_names(outputs, &mut self.patterns);
                }
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::ListComp { generators, .. } = &expr.kind {
            for generator in generators {
                pattern_names(&generator.pattern, &mut self.patterns);
            }
        }
        walk_expr(self, expr);
    }
}

/// Where a call's value goes, and so which arguments it may have to hold.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Goes {
    /// Bound or stored.
    Kept,
    /// Returned from a function.
    Returned,
    /// Out of an `if` arm or a lambda body, which release their temporaries
    /// there: only a temporary argument needs a reference.
    OutOfScope,
}

/// What the module's calls through function values hand back, by callee.
#[derive(Default)]
pub(crate) struct LentCalls {
    /// Calls of unknown result type whose value outlives the arguments.
    kept: HashMap<NodeId, Goes>,
    /// Calls through a function value that take a value of unknown type
    /// somebody holds, which is what they may hand back.
    lending: HashSet<NodeId>,
}

impl LentCalls {
    pub(crate) fn lends(&self, callee: NodeId) -> bool {
        self.lending.contains(&callee)
    }

    /// The caller takes a reference to what this call hands back, see
    /// [`crate::releasing`].
    pub(crate) fn claim(&mut self, callee: NodeId) {
        self.lending.remove(&callee);
    }
}

/// Every name a module binds as a variable.
#[derive(Default)]
pub(crate) struct Variables {
    names: HashSet<Symbol>,
    /// `let name = value` and `name = value`.
    pub(crate) values: HashMap<Symbol, Vec<Expr>>,
    /// Names bound some other way too, to a value nothing here shows.
    pub(crate) opaque: HashSet<Symbol>,
}

impl Variables {
    pub(crate) fn of(stmts: &[Stmt]) -> Self {
        let mut variables = Self::default();
        for stmt in stmts {
            variables.visit_stmt(stmt);
        }
        variables
    }

    /// Whether `callee` is a function value rather than a function, a method
    /// or a builtin called by name.
    pub(crate) fn through_value(&self, compiler: &Compiler<'_>, callee: &Expr) -> bool {
        let callee = unparen(callee);
        match &callee.kind {
            ExprKind::Ident(name) => {
                self.names.contains(name)
                    && !matches!(compiler.node_type(callee.id), Type::Model { .. })
            }
            ExprKind::MemberAccess { object, .. } => matches!(
                compiler.node_type(object.id).strip_borrow(),
                Type::Struct { .. }
            ),
            ExprKind::Subscript { .. }
            | ExprKind::Call { .. }
            | ExprKind::Lambda { .. }
            | ExprKind::IfExpr { .. } => true,
            _ => false,
        }
    }

    fn pattern(&mut self, pattern: &nsl_ast::pattern::Pattern) {
        pattern_names(pattern, &mut self.names);
        pattern_names(pattern, &mut self.opaque);
    }

    fn params(&mut self, params: impl Iterator<Item = Symbol>) {
        for name in params {
            self.names.insert(name);
            self.opaque.insert(name);
        }
    }
}

impl Visitor for Variables {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, value, .. } => match (&pattern.kind, value) {
                (PatternKind::Ident(name), Some(value)) => {
                    self.names.insert(*name);
                    self.values.entry(*name).or_default().push(value.clone());
                }
                _ => self.pattern(pattern),
            },
            StmtKind::Assign { target, op: AssignOp::Assign, value } => {
                if let ExprKind::Ident(name) = target.kind {
                    self.values.entry(name).or_default().push(value.clone());
                }
            }
            StmtKind::For { pattern, .. } | StmtKind::WhileLet { pattern, .. } => {
                self.pattern(pattern);
            }
            StmtKind::Match { arms, .. } => {
                for arm in arms {
                    self.pattern(&arm.pattern);
                }
            }
            StmtKind::GradBlock(grad) => {
                if let Some(outputs) = &grad.outputs {
                    pattern_names(outputs, &mut self.opaque);
                }
            }
            StmtKind::FnDef(def) => self.params(def.params.iter().map(|p| p.name)),
            StmtKind::ModelDef(model) => {
                for member in &model.members {
                    if let nsl_ast::decl::ModelMember::Method(def, _) = member {
                        self.params(def.params.iter().map(|p| p.name));
                    }
                }
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Lambda { params, .. } => self.params(params.iter().map(|p| p.name)),
            ExprKind::ListComp { generators, .. } => {
                for generator in generators {
                    self.pattern(&generator.pattern);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

struct Calls<'c, 'a> {
    compiler: &'c Compiler<'a>,
    variables: Variables,
    found: LentCalls,
}

impl Calls<'_, '_> {
    /// The value of `value` goes where `goes` says.
    fn keep(&mut self, value: &Expr, goes: Goes) {
        match &value.kind {
            ExprKind::Paren(inner) => self.keep(inner, goes),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.keep(then_expr, goes);
                self.keep(else_expr, goes);
            }
            ExprKind::BlockExpr(block) => {
                if let Some(StmtKind::Expr(last)) = block.stmts.last().map(|s| &s.kind) {
                    self.keep(last, goes);
                }
            }
            ExprKind::Call { callee, args } => {
                if self.compiler.node_type(value.id).is_indeterminate() {
                    self.note_kept(callee.id, goes);
                }
                // What it is given may be what it hands back.
                if self.variables.through_value(self.compiler, callee) {
                    for arg in args {
                        self.keep(&arg.value, goes);
                    }
                }
            }
            ExprKind::Pipe { left, right } => {
                let callee = match &right.kind {
                    ExprKind::Call { callee, .. } => callee,
                    _ => right,
                };
                if self.compiler.node_type(value.id).is_indeterminate() {
                    self.note_kept(callee.id, goes);
                }
                if self.variables.through_value(self.compiler, callee) {
                    self.keep(left, goes);
                }
            }
            _ => {}
        }
    }

    /// Being bound, stored or returned says more than leaving a scope, which
    /// is seen second.
    fn note_kept(&mut self, callee: NodeId, goes: Goes) {
        if goes == Goes::OutOfScope {
            self.found.kept.entry(callee).or_insert(goes);
        } else {
            self.found.kept.insert(callee, goes);
        }
    }

    /// Whether `value` reads what somebody else holds, of unknown type.
    fn held_of_unknown_type(&self, value: &Expr) -> bool {
        let value = unparen(value);
        self.compiler.node_type(value.id).is_indeterminate()
            && match &value.kind {
                ExprKind::Ident(name) => self.variables.names.contains(name),
                ExprKind::IfExpr { then_expr, else_expr, .. } => {
                    self.held_of_unknown_type(then_expr) || self.held_of_unknown_type(else_expr)
                }
                _ => self.compiler.is_place(value),
            }
    }

    /// Whether every function `callee` can be makes what it returns, so that
    /// none hands an argument back: each is a lambda written in the module
    /// whose body is an operation. A name bound to the result of any other
    /// call releases nothing, so this keeps `|v| v * 2.0` from leaking.
    fn makes_its_result(&self, callee: &Expr, seen: &mut HashMap<Symbol, bool>) -> bool {
        match &unparen(callee).kind {
            ExprKind::Lambda { body, .. } => self.is_made(body, seen),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.makes_its_result(then_expr, seen) && self.makes_its_result(else_expr, seen)
            }
            ExprKind::Ident(name) => {
                // Each name is judged once, and reads as `false` while it is.
                if let Some(&known) = seen.get(name) {
                    return known;
                }
                if self.variables.opaque.contains(name) {
                    return false;
                }
                let Some(values) = self.variables.values.get(name) else {
                    return false;
                };
                seen.insert(*name, false);
                let all = values.iter().all(|value| self.makes_its_result(value, seen));
                seen.insert(*name, all);
                all
            }
            _ => false,
        }
    }

    /// Whether `value` is computed where it is written: never a tensor that
    /// was passed in or that something holds.
    fn is_made(&self, value: &Expr, seen: &mut HashMap<Symbol, bool>) -> bool {
        match &unparen(value).kind {
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::StringLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::UnaryOp { .. } => true,
            // `and` and `or` yield an operand.
            ExprKind::BinaryOp { op, .. } => !matches!(op, BinOp::And | BinOp::Or),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.is_made(then_expr, seen) && self.is_made(else_expr, seen)
            }
            ExprKind::Call { callee, .. } => match &callee.kind {
                ExprKind::MemberAccess { object, member }
                    if !matches!(
                        self.compiler.node_type(object.id).strip_borrow(),
                        Type::Struct { .. } | Type::Model { .. }
                    ) =>
                {
                    crate::expr::tensor_method_returns_owned_ref(self.compiler.resolve_sym(*member))
                        == Some(true)
                }
                _ => self.makes_its_result(callee, seen),
            },
            ExprKind::Pipe { right, .. } => match &right.kind {
                ExprKind::Call { callee, .. } => self.makes_its_result(callee, seen),
                _ => self.makes_its_result(right, seen),
            },
            _ => false,
        }
    }

    fn call(&mut self, expr: &Expr, callee: &Expr, args: &[&Expr]) {
        if self.compiler.node_type(expr.id).is_indeterminate()
            && self.variables.through_value(self.compiler, callee)
            && !self.makes_its_result(callee, &mut HashMap::new())
            && args.iter().any(|arg| self.held_of_unknown_type(arg))
        {
            self.found.lending.insert(callee.id);
        }
    }

    /// The arguments a function or a constructor keeps.
    fn stored_arguments(&mut self, callee: &Expr, args: &[Arg]) {
        let kept: Vec<bool> = match &callee.kind {
            ExprKind::Ident(name) => {
                let name = self.compiler.resolve_sym(*name);
                let constructor = self.compiler.types.struct_layouts.contains_key(name);
                (0..args.len())
                    .map(|i| constructor || self.compiler.stored_refs.keeps(name, i))
                    .collect()
            }
            ExprKind::MemberAccess { member, .. } => {
                let store = matches!(self.compiler.resolve_sym(*member), "append" | "push" | "insert");
                vec![store; args.len()]
            }
            _ => return,
        };
        for (arg, kept) in args.iter().zip(kept) {
            if kept {
                self.keep(&arg.value, Goes::Kept);
            }
        }
    }
}

impl Visitor for Calls<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, value: Some(value), .. } => {
                if matches!(pattern.kind, PatternKind::Ident(_)) {
                    self.keep(value, Goes::Kept);
                }
            }
            StmtKind::Assign { op: AssignOp::Assign, value, .. } => self.keep(value, Goes::Kept),
            StmtKind::Return(Some(value)) => self.keep(value, Goes::Returned),
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
                items.iter().for_each(|item| self.keep(item, Goes::Kept));
            }
            ExprKind::DictLiteral(pairs) => {
                pairs.iter().for_each(|(_, value)| self.keep(value, Goes::Kept));
            }
            ExprKind::ListComp { element, .. } => self.keep(element, Goes::Kept),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.keep(then_expr, Goes::OutOfScope);
                self.keep(else_expr, Goes::OutOfScope);
            }
            ExprKind::Lambda { body, .. } => self.keep(body, Goes::OutOfScope),
            ExprKind::Call { callee, args } => {
                let values: Vec<&Expr> = args.iter().map(|a| &a.value).collect();
                self.call(expr, callee, &values);
                self.stored_arguments(callee, args);
            }
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match &right.kind {
                    ExprKind::Call { callee, args } => (callee, args.as_slice()),
                    _ => (right, &[][..]),
                };
                let values: Vec<&Expr> =
                    std::iter::once(&**left).chain(rest.iter().map(|a| &a.value)).collect();
                self.call(expr, callee, &values);
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

impl Compiler<'_> {
    pub(crate) fn find_lent_calls(&mut self, stmts: &[Stmt]) {
        let mut calls = Calls {
            compiler: self,
            variables: Variables::of(stmts),
            found: LentCalls::default(),
        };
        for stmt in stmts {
            calls.visit_stmt(stmt);
        }
        let found = calls.found;
        self.lent_calls = found;
    }

    /// Whether `expr` reads what something holds: a name, a field or an
    /// element, rather than making a value.
    fn is_place(&self, expr: &Expr) -> bool {
        let expr = unparen(expr);
        match &expr.kind {
            ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => true,
            ExprKind::Subscript { object, .. } => {
                !self.is_tensor_copy_subscript(expr)
                    && !matches!(self.node_type(object.id), Type::Dict(_, _))
            }
            ExprKind::Call { callee, .. } => matches!(&callee.kind,
                ExprKind::MemberAccess { member, .. }
                    if matches!(self.resolve_sym(*member), "get" | "first" | "last")),
            _ => false,
        }
    }

    /// After a call through a function value: where its result is kept and is
    /// an argument somebody else holds, take a reference to it.
    pub(crate) fn hold_lent_argument(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        callee: &Expr,
        args: &[(&Expr, Value)],
        result: Value,
    ) -> Result<(), CodegenError> {
        let Some(&goes) = self.lent_calls.kept.get(&callee.id) else {
            return Ok(());
        };
        if builder.func.dfg.value_type(result) != cl_types::I64 {
            return Ok(());
        }
        // What a lambda was lent has no known type to tell a tensor by.
        let lent = |compiler: &Self, expr: &Expr| {
            compiler.node_type(expr.id).is_indeterminate()
                && compiler.stored_refs.borrowed_element(expr.id)
        };
        let unknown: Vec<Value> = args
            .iter()
            .filter(|(expr, value)| {
                builder.func.dfg.value_type(*value) == cl_types::I64 && lent(self, expr)
            })
            .map(|&(_, value)| value)
            .collect();
        for value in unknown {
            let same = builder.ins().icmp(IntCC::Equal, result, value);
            let zero = builder.ins().iconst(cl_types::I64, 0);
            let held = builder.ins().select(same, result, zero);
            self.compile_call_by_name(builder, "nsl_value_retain", &[held])?;
        }
        let held: Vec<Value> = args
            .iter()
            .filter(|(expr, value)| {
                builder.func.dfg.value_type(*value) == cl_types::I64
                    && !lent(self, expr)
                    && !(goes == Goes::Returned && self.stays_behind(state, expr))
                    // A temporary is released when the statement ends.
                    && (state.cleanup.tensor_temporaries.contains(value)
                        || (goes != Goes::OutOfScope
                            && self.node_type(expr.id).is_tensor()
                            && self.is_place(expr)))
            })
            .map(|&(_, value)| value)
            .collect();
        self.retain_if_one_of(builder, result, &held)
    }

    /// Whether what `expr` holds is nobody's once the function has returned
    /// it, or is told apart by `retain_lent_return`: a parameter's, or a
    /// local's own.
    fn stays_behind(&self, state: &FuncState, expr: &Expr) -> bool {
        let ExprKind::Ident(name) = &unparen(expr).kind else {
            return false;
        };
        state.return_sources.as_ref().is_some_and(|sources| {
            sources.body.params.contains(name)
                || (state.variables.contains_key(name)
                    && !state.param_symbols.contains(name)
                    && !state.non_owning_symbols.contains(name)
                    && !state.pattern_bound_symbols.contains(name)
                    && !state.borrowed_batch_symbols.contains(name))
        })
    }

    /// Take a reference to `value` if it is one of `tensors`.
    fn retain_if_one_of(
        &mut self,
        builder: &mut FunctionBuilder,
        value: Value,
        tensors: &[Value],
    ) -> Result<(), CodegenError> {
        if tensors.is_empty() {
            return Ok(());
        }
        let mut same_as = builder.ins().iconst(cl_types::I64, 0);
        for &tensor in tensors {
            let same = builder.ins().icmp(IntCC::Equal, value, tensor);
            same_as = builder.ins().select(same, value, same_as);
        }
        self.compile_call_by_name(builder, "nsl_tensor_retain", &[same_as])?;
        Ok(())
    }

    /// Call where a function's body starts: its parameters still hold what
    /// the caller passed.
    pub(crate) fn note_return_sources(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        params: &[Param],
        body: &[Stmt],
    ) {
        if !state.returns_tensor {
            return;
        }
        let mut bindings = Bindings::default();
        let mut values = Vec::new();
        for param in params {
            bindings.params.insert(param.name);
            if param.type_ann.is_some() && !self.declares_tensor(param.type_ann.as_ref()) {
                continue;
            }
            if let Some(&(var, cl_types::I64)) = state.variables.get(&param.name) {
                values.push(builder.use_var(var));
            }
        }
        for stmt in body {
            bindings.visit_stmt(stmt);
        }
        state.return_sources = Some(Rc::new(ReturnSources { params: values, body: bindings }));
    }

    /// `return expr` under `-> Tensor`, where `value`'s type is unknown: take
    /// a reference for the caller if the function only borrows it.
    pub(crate) fn retain_lent_return(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        value: Value,
    ) -> Result<(), CodegenError> {
        let Some(sources) = state.return_sources.clone() else {
            return Ok(());
        };
        if state.cleanup.tensor_temporaries.contains(&value) {
            return Ok(());
        }
        if self.stored_refs.returns_param(expr.id)
            || self.return_may_borrow(state, &sources, expr, &mut HashSet::new())
        {
            self.compile_call_by_name(builder, "nsl_tensor_retain", &[value])?;
            return Ok(());
        }
        // A parameter's tensor, under whatever name or expression.
        self.retain_if_one_of(builder, value, &sources.params)
    }

    /// Whether `expr` may hand out a tensor somebody else holds, other than a
    /// parameter's (those are told apart by their value). `seen` is the names
    /// already walked: the answer is an "or" over all that is reached, so
    /// each is walked once.
    fn return_may_borrow(
        &self,
        state: &FuncState,
        sources: &ReturnSources,
        expr: &Expr,
        seen: &mut HashSet<Symbol>,
    ) -> bool {
        let expr = unparen(expr);
        match &expr.kind {
            ExprKind::Ident(name) => {
                if state.borrowed_batch_symbols.contains(name) || sources.body.patterns.contains(name)
                {
                    return true;
                }
                let Some(values) = sources.body.values.get(name) else {
                    // A global or a captured name, unless it is a parameter.
                    return !sources.body.params.contains(name);
                };
                seen.insert(*name)
                    && values
                        .iter()
                        .any(|value| self.return_may_borrow(state, sources, value, seen))
            }
            ExprKind::Subscript { object, .. } => {
                !self.is_tensor_copy_subscript(expr)
                    && !self.reads_tuple_tensor(expr)
                    && !matches!(self.node_type(object.id), Type::Dict(_, _))
            }
            ExprKind::MemberAccess { object, .. } => {
                !self.is_tensor_transpose_property(expr)
                    && !matches!(self.node_type(object.id), Type::Dict(_, _))
            }
            ExprKind::Call { callee, args } => {
                matches!(&callee.kind,
                    ExprKind::MemberAccess { member, .. }
                        if matches!(self.resolve_sym(*member), "get" | "pop" | "first" | "last" | "remove"))
                    // It may hand back what it was given.
                    || (self.lent_calls.lends(callee.id)
                        && args
                            .iter()
                            .any(|arg| self.return_may_borrow(state, sources, &arg.value, seen)))
            }
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.return_may_borrow(state, sources, then_expr, seen)
                    || self.return_may_borrow(state, sources, else_expr, seen)
            }
            ExprKind::BlockExpr(_) => true,
            _ => false,
        }
    }
}
