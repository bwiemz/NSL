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

use nsl_ast::arena::AstArena;
use nsl_ast::decl::Param;
use nsl_ast::expr::{Arg, ExprKind};
use nsl_ast::ExprId;
use nsl_ast::operator::{AssignOp, BinOp};
use nsl_ast::pattern::PatternKind;
use nsl_ast::PatternId;
use nsl_ast::stmt::StmtKind;
use nsl_ast::StmtId;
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
    values: HashMap<Symbol, Vec<ExprId>>,
    /// Names a pattern binds: `for`, `while let`, `match`, destructuring,
    /// comprehensions and `grad`.
    patterns: HashSet<Symbol>,
}

impl Visitor for Bindings {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match arena.stmt_kind(stmt) {
            // Bodies of their own.
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => return,
            StmtKind::VarDecl { pattern, value, .. } => match (arena.pattern_kind(*pattern), *value) {
                (PatternKind::Ident(name), Some(value)) => {
                    self.values.entry(*name).or_default().push(value);
                }
                _ => pattern_names(arena, *pattern, &mut self.patterns),
            },
            StmtKind::Assign { target, op: AssignOp::Assign, value } => {
                if let ExprKind::Ident(name) = *arena.expr_kind(*target) {
                    self.values.entry(name).or_default().push(*value);
                }
            }
            StmtKind::For { pattern, .. } | StmtKind::WhileLet { pattern, .. } => {
                pattern_names(arena, *pattern, &mut self.patterns);
            }
            StmtKind::Match { arms, .. } => {
                for arm in arena.match_arms(*arms) {
                    pattern_names(arena, arm.pattern, &mut self.patterns);
                }
            }
            StmtKind::GradBlock(grad) => {
                if let Some(outputs) = grad.outputs {
                    pattern_names(arena, outputs, &mut self.patterns);
                }
            }
            _ => {}
        }
        walk_stmt(self, arena, stmt);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        if let ExprKind::ListComp { generators, .. } = arena.expr_kind(expr) {
            for generator in arena.comp_gens(*generators) {
                pattern_names(arena, generator.pattern, &mut self.patterns);
            }
        }
        walk_expr(self, arena, expr);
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
    pub(crate) values: HashMap<Symbol, Vec<ExprId>>,
    /// Names bound some other way too, to a value nothing here shows.
    pub(crate) opaque: HashSet<Symbol>,
}

impl Variables {
    pub(crate) fn of(arena: &AstArena, stmts: &[StmtId]) -> Self {
        let mut variables = Self::default();
        for &stmt in stmts {
            variables.visit_stmt(arena, stmt);
        }
        variables
    }

    /// Whether `callee` is a function value rather than a function, a method
    /// or a builtin called by name.
    pub(crate) fn through_value(
        &self,
        compiler: &Compiler<'_>,
        arena: &AstArena,
        callee: ExprId,
    ) -> bool {
        let callee = unparen(arena, callee);
        match *arena.expr_kind(callee) {
            ExprKind::Ident(name) => {
                self.names.contains(&name)
                    && !matches!(compiler.node_type(arena.expr_id(callee)), Type::Model { .. })
            }
            ExprKind::MemberAccess { object, .. } => matches!(
                compiler.node_type(arena.expr_id(object)).strip_borrow(),
                Type::Struct { .. }
            ),
            ExprKind::Subscript { .. }
            | ExprKind::Call { .. }
            | ExprKind::Lambda { .. }
            | ExprKind::IfExpr { .. } => true,
            _ => false,
        }
    }

    fn pattern(&mut self, arena: &AstArena, pattern: PatternId) {
        pattern_names(arena, pattern, &mut self.names);
        pattern_names(arena, pattern, &mut self.opaque);
    }

    fn params(&mut self, params: impl Iterator<Item = Symbol>) {
        for name in params {
            self.names.insert(name);
            self.opaque.insert(name);
        }
    }
}

impl Visitor for Variables {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match arena.stmt_kind(stmt) {
            StmtKind::VarDecl { pattern, value, .. } => match (arena.pattern_kind(*pattern), *value) {
                (PatternKind::Ident(name), Some(value)) => {
                    self.names.insert(*name);
                    self.values.entry(*name).or_default().push(value);
                }
                _ => self.pattern(arena, *pattern),
            },
            StmtKind::Assign { target, op: AssignOp::Assign, value } => {
                if let ExprKind::Ident(name) = *arena.expr_kind(*target) {
                    self.values.entry(name).or_default().push(*value);
                }
            }
            StmtKind::For { pattern, .. } | StmtKind::WhileLet { pattern, .. } => {
                self.pattern(arena, *pattern);
            }
            StmtKind::Match { arms, .. } => {
                for arm in arena.match_arms(*arms) {
                    self.pattern(arena, arm.pattern);
                }
            }
            StmtKind::GradBlock(grad) => {
                if let Some(outputs) = grad.outputs {
                    pattern_names(arena, outputs, &mut self.opaque);
                }
            }
            StmtKind::FnDef(def) => {
                self.params(arena.params(def.params).iter().map(|p| p.name));
            }
            StmtKind::ModelDef(model) => {
                for member in arena.model_members(model.members) {
                    if let nsl_ast::decl::ModelMember::Method(def, _) = member {
                        self.params(arena.params(def.params).iter().map(|p| p.name));
                    }
                }
            }
            _ => {}
        }
        walk_stmt(self, arena, stmt);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        match arena.expr_kind(expr) {
            ExprKind::Lambda { params, .. } => {
                self.params(arena.lambda_params(*params).iter().map(|p| p.name));
            }
            ExprKind::ListComp { generators, .. } => {
                for generator in arena.comp_gens(*generators) {
                    self.pattern(arena, generator.pattern);
                }
            }
            _ => {}
        }
        walk_expr(self, arena, expr);
    }
}

struct Calls<'c, 'a> {
    compiler: &'c Compiler<'a>,
    variables: Variables,
    found: LentCalls,
}

impl Calls<'_, '_> {
    /// The value of `value` goes where `goes` says.
    fn keep(&mut self, arena: &AstArena, value: ExprId, goes: Goes) {
        match *arena.expr_kind(value) {
            ExprKind::Paren(inner) => self.keep(arena, inner, goes),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.keep(arena, then_expr, goes);
                self.keep(arena, else_expr, goes);
            }
            ExprKind::BlockExpr(ref block) => {
                if let Some(&s) = arena.stmts(block.stmts).last()
                    && let StmtKind::Expr(last) = *arena.stmt_kind(s)
                {
                    self.keep(arena, last, goes);
                }
            }
            ExprKind::Call { callee, args } => {
                if self.compiler.node_type(arena.expr_id(value)).is_indeterminate() {
                    self.note_kept(arena.expr_id(callee), goes);
                }
                if self.variables.through_value(self.compiler, arena, callee) {
                    for arg in arena.args(args) {
                        self.keep(arena, arg.value, goes);
                    }
                }
            }
            ExprKind::Pipe { left, right } => {
                let callee = match *arena.expr_kind(right) {
                    ExprKind::Call { callee, .. } => callee,
                    _ => right,
                };
                if self.compiler.node_type(arena.expr_id(value)).is_indeterminate() {
                    self.note_kept(arena.expr_id(callee), goes);
                }
                if self.variables.through_value(self.compiler, arena, callee) {
                    self.keep(arena, left, goes);
                }
            }
            _ => {}
        }
    }

    fn note_kept(&mut self, callee: NodeId, goes: Goes) {
        if goes == Goes::OutOfScope {
            self.found.kept.entry(callee).or_insert(goes);
        } else {
            self.found.kept.insert(callee, goes);
        }
    }

    fn held_of_unknown_type(&self, arena: &AstArena, value: ExprId) -> bool {
        let value = unparen(arena, value);
        self.compiler.node_type(arena.expr_id(value)).is_indeterminate()
            && match *arena.expr_kind(value) {
                ExprKind::Ident(name) => self.variables.names.contains(&name),
                ExprKind::IfExpr { then_expr, else_expr, .. } => {
                    self.held_of_unknown_type(arena, then_expr)
                        || self.held_of_unknown_type(arena, else_expr)
                }
                _ => self.compiler.is_place(value),
            }
    }

    fn makes_its_result(
        &self,
        arena: &AstArena,
        callee: ExprId,
        seen: &mut HashMap<Symbol, bool>,
    ) -> bool {
        let u = unparen(arena, callee);
        match *arena.expr_kind(u) {
            ExprKind::Lambda { body, .. } => self.is_made(arena, body, seen),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.makes_its_result(arena, then_expr, seen)
                    && self.makes_its_result(arena, else_expr, seen)
            }
            ExprKind::Ident(name) => {
                if let Some(&known) = seen.get(&name) {
                    return known;
                }
                if self.variables.opaque.contains(&name) {
                    return false;
                }
                let Some(values) = self.variables.values.get(&name) else {
                    return false;
                };
                seen.insert(name, false);
                let all = values
                    .iter()
                    .all(|&value| self.makes_its_result(arena, value, seen));
                seen.insert(name, all);
                all
            }
            _ => false,
        }
    }

    fn is_made(&self, arena: &AstArena, value: ExprId, seen: &mut HashMap<Symbol, bool>) -> bool {
        let u = unparen(arena, value);
        match *arena.expr_kind(u) {
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::StringLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::UnaryOp { .. } => true,
            ExprKind::BinaryOp { op, .. } => !matches!(op, BinOp::And | BinOp::Or),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.is_made(arena, then_expr, seen) && self.is_made(arena, else_expr, seen)
            }
            ExprKind::Call { callee, .. } => match *arena.expr_kind(callee) {
                ExprKind::MemberAccess { object, member }
                    if !matches!(
                        self.compiler.node_type(arena.expr_id(object)).strip_borrow(),
                        Type::Struct { .. } | Type::Model { .. }
                    ) =>
                {
                    crate::expr::tensor_method_returns_owned_ref(self.compiler.resolve_sym(member))
                        == Some(true)
                }
                _ => self.makes_its_result(arena, callee, seen),
            },
            ExprKind::Pipe { right, .. } => match *arena.expr_kind(right) {
                ExprKind::Call { callee, .. } => self.makes_its_result(arena, callee, seen),
                _ => self.makes_its_result(arena, right, seen),
            },
            _ => false,
        }
    }

    fn call(&mut self, arena: &AstArena, expr: ExprId, callee: ExprId, args: &[ExprId]) {
        if self.compiler.node_type(arena.expr_id(expr)).is_indeterminate()
            && self.variables.through_value(self.compiler, arena, callee)
            && !self.makes_its_result(arena, callee, &mut HashMap::new())
            && args.iter().any(|&arg| self.held_of_unknown_type(arena, arg))
        {
            self.found.lending.insert(arena.expr_id(callee));
        }
    }

    fn stored_arguments(&mut self, arena: &AstArena, callee: ExprId, args: &[Arg]) {
        let kept: Vec<bool> = match *arena.expr_kind(callee) {
            ExprKind::Ident(name) => {
                let name = self.compiler.resolve_sym(name);
                let constructor = self.compiler.types.struct_layouts.contains_key(name);
                (0..args.len())
                    .map(|i| constructor || self.compiler.stored_refs.keeps(name, i))
                    .collect()
            }
            ExprKind::MemberAccess { member, .. } => {
                let store = matches!(self.compiler.resolve_sym(member), "append" | "push" | "insert");
                vec![store; args.len()]
            }
            _ => return,
        };
        for (arg, kept) in args.iter().zip(kept) {
            if kept {
                self.keep(arena, arg.value, Goes::Kept);
            }
        }
    }
}

impl Visitor for Calls<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match *arena.stmt_kind(stmt) {
            StmtKind::VarDecl { pattern, value: Some(value), .. } => {
                if matches!(arena.pattern_kind(pattern), PatternKind::Ident(_)) {
                    self.keep(arena, value, Goes::Kept);
                }
            }
            StmtKind::Assign { op: AssignOp::Assign, value, .. } => {
                self.keep(arena, value, Goes::Kept)
            }
            StmtKind::Return(Some(value)) => self.keep(arena, value, Goes::Returned),
            _ => {}
        }
        walk_stmt(self, arena, stmt);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        match *arena.expr_kind(expr) {
            ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
                for &item in arena.exprs(items) {
                    self.keep(arena, item, Goes::Kept);
                }
            }
            ExprKind::DictLiteral(pairs) => {
                for &(_, value) in arena.pair_exprs(pairs) {
                    self.keep(arena, value, Goes::Kept);
                }
            }
            ExprKind::ListComp { element, .. } => self.keep(arena, element, Goes::Kept),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.keep(arena, then_expr, Goes::OutOfScope);
                self.keep(arena, else_expr, Goes::OutOfScope);
            }
            ExprKind::Lambda { body, .. } => self.keep(arena, body, Goes::OutOfScope),
            ExprKind::Call { callee, args } => {
                let args_slice = arena.args(args);
                let values: Vec<ExprId> = args_slice.iter().map(|a| a.value).collect();
                self.call(arena, expr, callee, &values);
                self.stored_arguments(arena, callee, args_slice);
            }
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match *arena.expr_kind(right) {
                    ExprKind::Call { callee, args } => (callee, arena.args(args)),
                    _ => (right, &[][..]),
                };
                let values: Vec<ExprId> =
                    std::iter::once(left).chain(rest.iter().map(|a| a.value)).collect();
                self.call(arena, expr, callee, &values);
            }
            _ => {}
        }
        walk_expr(self, arena, expr);
    }
}

impl Compiler<'_> {
    pub(crate) fn find_lent_calls(&mut self, stmts: &[StmtId]) {
        let mut calls = Calls {
            compiler: self,
            variables: Variables::of(&self.arena, stmts),
            found: LentCalls::default(),
        };
        for &stmt in stmts {
            calls.visit_stmt(&self.arena, stmt);
        }
        let found = calls.found;
        self.lent_calls = found;
    }

    fn is_place(&self, expr: ExprId) -> bool {
        let expr = unparen(&self.arena, expr);
        match *self.arena.expr_kind(expr) {
            ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => true,
            ExprKind::Subscript { object, .. } => {
                !self.is_tensor_copy_subscript(expr)
                    && !matches!(self.node_type(self.arena.expr_id(object)), Type::Dict(_, _))
            }
            ExprKind::Call { callee, .. } => matches!(*self.arena.expr_kind(callee),
                ExprKind::MemberAccess { member, .. }
                    if matches!(self.resolve_sym(member), "get" | "first" | "last")),
            _ => false,
        }
    }

    pub(crate) fn hold_lent_argument(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        callee: ExprId,
        args: &[(ExprId, Value)],
        result: Value,
    ) -> Result<(), CodegenError> {
        let Some(&goes) = self.lent_calls.kept.get(&self.arena.expr_id(callee)) else {
            return Ok(());
        };
        if builder.func.dfg.value_type(result) != cl_types::I64 {
            return Ok(());
        }
        let lent = |compiler: &Self, expr: ExprId| {
            let eid = compiler.arena.expr_id(expr);
            compiler.node_type(eid).is_indeterminate()
                && compiler.stored_refs.borrowed_element(eid)
        };
        let unknown: Vec<Value> = args
            .iter()
            .filter(|(expr, value)| {
                builder.func.dfg.value_type(*value) == cl_types::I64 && lent(self, *expr)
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
            .filter(|&&(expr, value)| {
                builder.func.dfg.value_type(value) == cl_types::I64
                    && !lent(self, expr)
                    && !(goes == Goes::Returned && self.stays_behind(state, expr))
                    && (state.cleanup.tensor_temporaries.contains(&value)
                        || (goes != Goes::OutOfScope
                            && self.node_type(self.arena.expr_id(expr)).is_tensor()
                            && self.is_place(expr)))
            })
            .map(|&(_, value)| value)
            .collect();
        self.retain_if_one_of(builder, result, &held)
    }

    fn stays_behind(&self, state: &FuncState, expr: ExprId) -> bool {
        let u = unparen(&self.arena, expr);
        let ExprKind::Ident(name) = *self.arena.expr_kind(u) else {
            return false;
        };
        state.return_sources.as_ref().is_some_and(|sources| {
            sources.body.params.contains(&name)
                || (state.variables.contains_key(&name)
                    && !state.param_symbols.contains(&name)
                    && !state.non_owning_symbols.contains(&name)
                    && !state.pattern_bound_symbols.contains(&name)
                    && !state.borrowed_batch_symbols.contains(&name))
        })
    }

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

    pub(crate) fn note_return_sources(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        params: &[Param],
        body: &[StmtId],
    ) {
        if !state.returns_tensor {
            return;
        }
        let mut bindings = Bindings::default();
        let mut values = Vec::new();
        for param in params {
            bindings.params.insert(param.name);
            if param.type_ann.is_some() && !self.declares_tensor(&self.arena, param.type_ann) {
                continue;
            }
            if let Some(&(var, cl_types::I64)) = state.variables.get(&param.name) {
                values.push(builder.use_var(var));
            }
        }
        for &stmt in body {
            bindings.visit_stmt(&self.arena, stmt);
        }
        state.return_sources = Some(Rc::new(ReturnSources { params: values, body: bindings }));
    }

    pub(crate) fn retain_lent_return(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
        value: Value,
    ) -> Result<(), CodegenError> {
        let Some(sources) = state.return_sources.clone() else {
            return Ok(());
        };
        if state.cleanup.tensor_temporaries.contains(&value) {
            return Ok(());
        }
        if self.stored_refs.returns_param(self.arena.expr_id(expr))
            || self.return_may_borrow(state, &sources, expr, &mut HashSet::new())
        {
            self.compile_call_by_name(builder, "nsl_tensor_retain", &[value])?;
            return Ok(());
        }
        self.retain_if_one_of(builder, value, &sources.params)
    }

    fn return_may_borrow(
        &self,
        state: &FuncState,
        sources: &ReturnSources,
        expr: ExprId,
        seen: &mut HashSet<Symbol>,
    ) -> bool {
        let expr = unparen(&self.arena, expr);
        match *self.arena.expr_kind(expr) {
            ExprKind::Ident(name) => {
                if state.borrowed_batch_symbols.contains(&name)
                    || sources.body.patterns.contains(&name)
                {
                    return true;
                }
                let Some(values) = sources.body.values.get(&name) else {
                    return !sources.body.params.contains(&name);
                };
                seen.insert(name)
                    && values
                        .iter()
                        .any(|&value| self.return_may_borrow(state, sources, value, seen))
            }
            ExprKind::Subscript { object, .. } => {
                !self.is_tensor_copy_subscript(expr)
                    && !self.reads_tuple_tensor(&self.arena, expr)
                    && !matches!(self.node_type(self.arena.expr_id(object)), Type::Dict(_, _))
            }
            ExprKind::MemberAccess { object, .. } => {
                !self.is_tensor_transpose_property(expr)
                    && !matches!(self.node_type(self.arena.expr_id(object)), Type::Dict(_, _))
            }
            ExprKind::Call { callee, args } => {
                matches!(*self.arena.expr_kind(callee),
                    ExprKind::MemberAccess { member, .. }
                        if matches!(self.resolve_sym(member), "get" | "pop" | "first" | "last" | "remove"))
                    || (self.lent_calls.lends(self.arena.expr_id(callee))
                        && self
                            .arena
                            .args(args)
                            .iter()
                            .any(|arg| self.return_may_borrow(state, sources, arg.value, seen)))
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
