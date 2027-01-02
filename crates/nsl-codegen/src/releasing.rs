//! What a name or a statement may release of a value of unknown type.
//!
//! An `if` expression or a call through a function value may make a value or
//! hand out one that something else holds, and which it does is known only
//! when it runs. Where what comes back is only read, and is released, the side
//! that hands out takes a reference, so that what the other side makes is
//! released too.
//!
//! A release is added only where the whole function shows it is safe: nothing
//! stores the value, gives it another name or passes it to code that might.
//! Where that is not shown nothing changes: no reference is taken, nothing
//! more is released, and what a side makes stays unreleased.

use std::collections::{BTreeSet, HashMap, HashSet};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types as cl_types, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;

use nsl_ast::arena::AstArena;
use nsl_ast::decl::{FnDef, ModelMember};
use nsl_ast::expr::{Arg, ExprKind, FStringPart, SubscriptKind};
use nsl_ast::{ExprId, LambdaParamSlice, SubscriptId};
use nsl_ast::operator::{AssignOp, BinOp};
use nsl_ast::pattern::PatternKind;
use nsl_ast::PatternId;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::StmtId;
use nsl_ast::visitor::{walk_expr, walk_stmt, Visitor};
use nsl_ast::{NodeId, Symbol};
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::expr::{builtin_returns_owned_ref, tensor_method_returns_owned_ref};
use crate::lent_results::Variables;
use crate::stored_refs::pattern_names;
use crate::tuple_ownership::unparen;

/// A call through a function value whose caller takes what comes back for its
/// own.
pub(crate) struct Claim {
    /// The statement only reads the result: release it with its temporaries.
    pub(crate) read: bool,
    /// Arguments the function may hand back.
    pub(crate) params: BTreeSet<usize>,
    /// Arguments whose element or field it may hand out.
    pub(crate) containers: BTreeSet<usize>,
}

#[derive(Default)]
pub(crate) struct Releasing {
    /// `if` expressions of unknown type whose borrowing arms take a reference,
    /// and for each whether the statement only reads it.
    pub(crate) ifs: HashMap<NodeId, bool>,
    /// The arms of those that hand out what something else holds.
    pub(crate) arms: HashSet<NodeId>,
    /// Calls through function values that are claimed, by callee.
    pub(crate) calls: HashMap<NodeId, Claim>,
    /// `let`s of those, by pattern, for a loop around them to predeclare.
    pub(crate) lets: HashSet<NodeId>,
}

/// What a function value may hand back.
#[derive(Clone, Default)]
struct Leaves {
    params: BTreeSet<usize>,
    containers: BTreeSet<usize>,
    made: bool,
}

impl Leaves {
    fn made() -> Self {
        Leaves { made: true, ..Default::default() }
    }

    fn union(mut self, other: Self) -> Self {
        self.params.extend(other.params);
        self.containers.extend(other.containers);
        self.made |= other.made;
        self
    }
}

/// Where the value of an expression goes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ctx {
    /// The statement reads it and drops it.
    Read,
    /// A `let` or `=` binds it; whether the name releases it.
    Bind(bool),
    /// An arm of an `if` that takes a reference.
    Arm,
    /// An arm of an `if` that has its reference without this analysis.
    Retained,
    /// Stored, given another name, or handed to code that might do either.
    Escape,
}

/// Builtins that read their arguments and keep none.
const READS: &[&str] = &["print", "len", "str", "int", "float", "bool", "range"];

struct Module<'c, 'a> {
    compiler: &'c Compiler<'a>,
    variables: Variables,
    /// Each function by name; `None` for a name defined twice or decorated.
    functions: HashMap<Symbol, Option<FnDef>>,
    safe_params: HashMap<(Symbol, usize), bool>,
    named_leaves: HashMap<Symbol, Option<Leaves>>,
}

/// One pass over one function body, under one guess of which names release.
struct Walk<'m, 'c, 'a> {
    module: &'m mut Module<'c, 'a>,
    releasable: &'m HashSet<Symbol>,
    /// The `let`s of this body.
    locals: &'m HashSet<Symbol>,
    escaped: HashSet<Symbol>,
    found: Releasing,
    loops: u32,
    blocks: u32,
    /// Inside what does not release temporaries with the statement.
    no_temps: u32,
    /// Looking at another function's body for what it keeps of a parameter.
    probe: bool,
    /// The function looked at is declared to return a tensor.
    returns_tensor: bool,
    /// Names bound outside every loop.
    outer_bound: HashSet<Symbol>,
    /// Some `return` releases no locals; and one in a loop.
    unswept: bool,
    unswept_in_loop: bool,
    /// A block that runs the body some other way.
    opaque: bool,
}

/// Every name an expression or statement refers to, except a lambda's own
/// parameters: those are other values than the locals they shadow.
#[derive(Default)]
struct Names(HashSet<Symbol>);

impl Visitor for Names {
    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        if let ExprKind::Lambda { params, .. } = arena.expr_kind(expr) {
            let mut inner = Names::default();
            walk_expr(&mut inner, arena, expr);
            for param in arena.lambda_params(*params) {
                inner.0.remove(&param.name);
            }
            self.0.extend(inner.0);
            return;
        }
        if let ExprKind::Ident(name) = *arena.expr_kind(expr) {
            self.0.insert(name);
        }
        walk_expr(self, arena, expr);
    }
}

/// The names `let`s of one function body bind.
#[derive(Default)]
struct Lets(HashSet<Symbol>);

impl Visitor for Lets {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match arena.stmt_kind(stmt) {
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => return,
            StmtKind::VarDecl { pattern, .. } => {
                if let PatternKind::Ident(name) = *arena.pattern_kind(*pattern) {
                    self.0.insert(name);
                }
            }
            _ => {}
        }
        walk_stmt(self, arena, stmt);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        if !matches!(arena.expr_kind(expr), ExprKind::Lambda { .. }) {
            walk_expr(self, arena, expr);
        }
    }
}

/// Every function of a module, and every name one of their bodies refers to.
#[derive(Default)]
struct Functions {
    defs: Vec<FnDef>,
    decorated: HashSet<Symbol>,
    referenced: Names,
}

impl Visitor for Functions {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match arena.stmt_kind(stmt) {
            StmtKind::FnDef(def) => {
                self.defs.push(def.clone());
                for &stmt in arena.stmts(def.body.stmts) {
                    self.referenced.visit_stmt(arena, stmt);
                }
            }
            StmtKind::ModelDef(model) => {
                for member in arena.model_members(model.members) {
                    if let ModelMember::Method(def, _) = member {
                        self.defs.push(def.clone());
                        self.decorated.insert(def.name);
                        for &stmt in arena.stmts(def.body.stmts) {
                            self.referenced.visit_stmt(arena, stmt);
                        }
                    }
                }
            }
            StmtKind::Decorated { stmt: inner, .. } => {
                if let StmtKind::FnDef(def) = arena.stmt_kind(*inner) {
                    self.decorated.insert(def.name);
                }
            }
            _ => {}
        }
        walk_stmt(self, arena, stmt);
    }
}

fn for_each_subscript_expr(arena: &AstArena, sub: SubscriptId, f: &mut impl FnMut(ExprId)) {
    match arena.subscript(sub) {
        SubscriptKind::Index(e) => f(*e),
        SubscriptKind::Slice { lower, upper, step } => {
            for e in [*lower, *upper, *step].into_iter().flatten() {
                f(e);
            }
        }
        SubscriptKind::MultiDim(parts) => {
            for &part in arena.subscript_slice(*parts) {
                for_each_subscript_expr(arena, part, f);
            }
        }
    }
}

impl<'m, 'c, 'a> Walk<'m, 'c, 'a> {
    fn new(
        module: &'m mut Module<'c, 'a>,
        releasable: &'m HashSet<Symbol>,
        locals: &'m HashSet<Symbol>,
    ) -> Self {
        Walk {
            module,
            releasable,
            locals,
            escaped: HashSet::new(),
            found: Releasing::default(),
            loops: 0,
            blocks: 0,
            no_temps: 0,
            probe: false,
            returns_tensor: false,
            outer_bound: HashSet::new(),
            unswept: false,
            unswept_in_loop: false,
            opaque: false,
        }
    }

    fn compiler(&self) -> &'c Compiler<'a> {
        self.module.compiler
    }

    fn arena(&self) -> &'c AstArena {
        &self.module.compiler.arena
    }

    fn ty(&self, expr: ExprId) -> &'c Type {
        self.compiler().node_type(self.arena().expr_id(expr))
    }

    fn capture(&mut self, expr: ExprId) {
        let mut names = Names::default();
        names.visit_expr(self.arena(), expr);
        self.escaped.extend(names.0);
    }

    fn capture_stmt(&mut self, stmt: StmtId) {
        let mut names = Names::default();
        names.visit_stmt(self.arena(), stmt);
        self.escaped.extend(names.0);
    }

    fn block(&mut self, block: &Block) {
        for &stmt in self.arena().stmts(block.stmts) {
            self.stmt(stmt);
        }
    }

    fn bound(&mut self, name: Symbol) {
        if self.loops == 0 {
            self.outer_bound.insert(name);
        }
        if self.blocks > 0 {
            self.escaped.insert(name);
        }
    }

    /// `name = value`.
    fn bind(&mut self, name: Symbol, value: ExprId) {
        self.bound(name);
        if !self.owning(value) {
            self.escaped.insert(name);
        }
        let releases = self.releasable.contains(&name);
        self.expr(value, Ctx::Bind(releases));
    }

    fn pattern(&mut self, pattern: PatternId) {
        pattern_names(self.arena(), pattern, &mut self.escaped);
    }

    fn stmt(&mut self, stmt: StmtId) {
        let arena = self.arena();
        match arena.stmt_kind(stmt) {
            StmtKind::VarDecl { pattern, value, .. } => match (*arena.pattern_kind(*pattern), *value) {
                (PatternKind::Ident(name), Some(value)) => {
                    self.bind(name, value);
                    if self.releasable.contains(&name) && self.converted(value) {
                        self.found.lets.insert(arena.pattern_id(*pattern));
                    }
                }
                _ => {
                    self.pattern(*pattern);
                    if let Some(value) = *value {
                        self.expr(value, Ctx::Escape);
                    }
                }
            },
            StmtKind::Assign { target, op, value } => match *arena.expr_kind(*target) {
                ExprKind::Ident(name) if *op == AssignOp::Assign => self.bind(name, *value),
                ExprKind::Ident(name) => {
                    self.bound(name);
                    self.expr(*value, Ctx::Read);
                }
                _ => {
                    self.expr(*target, Ctx::Read);
                    self.expr(*value, Ctx::Escape);
                }
            },
            StmtKind::If { condition, then_block, elif_clauses, else_block } => {
                self.expr(*condition, Ctx::Read);
                self.block(then_block);
                for &(condition, ref block) in arena.elifs(*elif_clauses) {
                    self.expr(condition, Ctx::Read);
                    self.block(block);
                }
                if let Some(block) = else_block {
                    self.block(block);
                }
            }
            StmtKind::For { pattern, iterable, body } => {
                self.pattern(*pattern);
                self.no_temps += 1;
                self.expr(*iterable, Ctx::Escape);
                self.no_temps -= 1;
                self.loops += 1;
                self.block(body);
                self.loops -= 1;
            }
            StmtKind::While { condition, body } => {
                self.expr(*condition, Ctx::Read);
                self.loops += 1;
                self.block(body);
                self.loops -= 1;
            }
            StmtKind::WhileLet { pattern, expr, body, .. } => {
                self.pattern(*pattern);
                self.no_temps += 1;
                self.expr(*expr, Ctx::Escape);
                self.no_temps -= 1;
                self.loops += 1;
                self.block(body);
                self.loops -= 1;
            }
            StmtKind::Match { subject, arms } => {
                self.no_temps += 1;
                self.expr(*subject, Ctx::Escape);
                self.no_temps -= 1;
                for arm in arena.match_arms(*arms) {
                    self.pattern(arm.pattern);
                    if let Some(guard) = arm.guard {
                        self.no_temps += 1;
                        self.expr(guard, Ctx::Read);
                        self.no_temps -= 1;
                    }
                    self.block(&arm.body);
                }
            }
            StmtKind::Return(Some(value)) => {
                let ty = self.ty(*value);
                if !(ty.is_tensor() || is_scalar(ty)) {
                    self.unswept = true;
                    self.unswept_in_loop |= self.loops > 0;
                }
                let u = unparen(arena, *value);
                let own = self.returns_tensor
                    && !hides_tensor(ty)
                    && matches!(arena.expr_kind(u), ExprKind::Ident(_));
                self.expr(*value, if own { Ctx::Read } else { Ctx::Escape });
            }
            StmtKind::Return(None) | StmtKind::Break | StmtKind::Continue => {}
            StmtKind::Expr(expr) => self.expr(*expr, Ctx::Read),
            StmtKind::Decorated { stmt, .. } => self.stmt(*stmt),
            StmtKind::FnDef(_)
            | StmtKind::ModelDef(_)
            | StmtKind::StructDef(_)
            | StmtKind::EnumDef(_)
            | StmtKind::Import(_)
            | StmtKind::FromImport(_) => self.capture_stmt(stmt),
            _ => {
                self.opaque = true;
                self.capture_stmt(stmt);
            }
        }
    }

    /// Whether this analysis hands the value of `value` to what binds it.
    fn converted(&self, value: ExprId) -> bool {
        let arena = self.arena();
        let u = unparen(arena, value);
        match *arena.expr_kind(u) {
            ExprKind::IfExpr { .. } => self.found.ifs.contains_key(&arena.expr_id(u)),
            ExprKind::Call { callee, .. } => self.found.calls.contains_key(&arena.expr_id(callee)),
            _ => false,
        }
    }

    /// Whether a name bound to `value` has a reference of its own, or nothing
    /// a release would act on, once the conversions here are made.
    fn owning(&mut self, value: ExprId) -> bool {
        let arena = self.arena();
        let value = unparen(arena, value);
        match *arena.expr_kind(value) {
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::StringLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::FString(_)
            | ExprKind::UnaryOp { .. }
            | ExprKind::BinaryOp { .. } => true,
            ExprKind::MemberAccess { object, .. } => self.ty(object).is_tensor(),
            // A dict of tensors hands out a copy, any other dict what it holds.
            ExprKind::Subscript { object, .. } => match self.ty(object) {
                Type::Dict(_, value) => value.is_tensor(),
                ty => ty.is_tensor(),
            },
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.owning_if(value, then_expr, else_expr)
            }
            ExprKind::Call { callee, args } => {
                let uc = unparen(arena, callee);
                match *arena.expr_kind(uc) {
                    ExprKind::MemberAccess { object, member } if self.is_value_object(object) => {
                        let method = self.compiler().resolve_sym(member);
                        tensor_method_returns_owned_ref(method).is_some()
                    }
                    _ if self.module.variables.through_value(self.compiler(), arena, callee) => {
                        !hides_tensor(self.ty(value))
                            && arena.args(args).iter().all(|arg| arg.name.is_none())
                            && self.claimable(callee).is_some()
                    }
                    ExprKind::Ident(name) if !self.module.functions.contains_key(&name) => {
                        self.reads_only_builtin(name, arena.args(args))
                    }
                    ExprKind::Ident(_) => {
                        let ty = self.ty(value);
                        ty.is_tensor() || is_scalar(ty) || matches!(ty, Type::Void)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether `object.name(..)` is a method of a value, not of a model or a
    /// module and not a function held in a struct.
    fn is_value_object(&self, object: ExprId) -> bool {
        !matches!(
            self.ty(object).strip_borrow(),
            Type::Struct { .. } | Type::Model { .. } | Type::Module { .. }
        )
    }

    /// Whether a call of the builtin `name` neither keeps nor hands back what
    /// it is given.
    fn reads_only_builtin(&self, name: Symbol, args: &[Arg]) -> bool {
        let name = self.compiler().resolve_sym(name);
        !self.compiler().registry.functions.contains_key(name)
            && (builtin_returns_owned_ref(name) || READS.contains(&name))
            && !self.compiler().extremum_hands_back(name, args)
    }

    /// Whether an arm of an `if` can hand on a reference.
    fn convertible(&mut self, arm: ExprId) -> bool {
        let arena = self.arena();
        let arm = unparen(arena, arm);
        match *arena.expr_kind(arm) {
            ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => true,
            ExprKind::Subscript { object, .. } => {
                let ty = self.ty(object);
                ty.is_tensor() || matches!(ty, Type::Dict(_, _) | Type::List(_))
            }
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.owning_if(arm, then_expr, else_expr)
            }
            ExprKind::Call { callee, .. }
                if self.module.variables.through_value(self.compiler(), arena, callee)
                    && !self.ty(arm).is_indeterminate() =>
            {
                is_scalar(self.ty(arm))
            }
            _ => self.owning(arm),
        }
    }

    fn owning_if(&mut self, expr: ExprId, then_expr: ExprId, else_expr: ExprId) -> bool {
        let ty = self.ty(expr);
        ty.is_tensor()
            || (!hides_tensor(ty) && self.convertible(then_expr) && self.convertible(else_expr))
    }

    fn needs(&self, arm: ExprId) -> bool {
        let arena = self.arena();
        let arm = unparen(arena, arm);
        match *arena.expr_kind(arm) {
            ExprKind::Ident(_) => true,
            ExprKind::MemberAccess { object, .. } => !self.ty(object).is_tensor(),
            ExprKind::Subscript { object, .. } => match self.ty(object) {
                Type::Dict(_, value) => !value.is_tensor(),
                ty => matches!(ty, Type::List(_)),
            },
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                !self.ty(arm).is_tensor() && (self.needs(then_expr) || self.needs(else_expr))
            }
            ExprKind::Call { callee, .. } => self.compiler().lent_calls.lends(arena.expr_id(callee)),
            _ => false,
        }
    }

    fn calls(&self, arm: ExprId) -> bool {
        let arena = self.arena();
        let arm = unparen(arena, arm);
        match *arena.expr_kind(arm) {
            ExprKind::Call { .. } => true,
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                !self.ty(arm).is_tensor() && (self.calls(then_expr) || self.calls(else_expr))
            }
            _ => false,
        }
    }

    fn releases(&self, ctx: Ctx) -> bool {
        !self.probe
            && match ctx {
                Ctx::Read => self.no_temps == 0,
                Ctx::Bind(releases) => releases,
                Ctx::Arm => true,
                Ctx::Retained | Ctx::Escape => false,
            }
    }

    fn expr(&mut self, expr: ExprId, ctx: Ctx) {
        let arena = self.arena();
        match arena.expr_kind(expr) {
            ExprKind::Ident(name) => {
                if matches!(ctx, Ctx::Escape | Ctx::Bind(_)) {
                    self.escaped.insert(*name);
                }
            }
            ExprKind::Paren(inner) => self.expr(*inner, ctx),
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::StringLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::SelfRef
            | ExprKind::Error => {}
            ExprKind::FString(parts) => {
                for part in arena.fstring_parts(*parts) {
                    if let FStringPart::Expr(part) = part {
                        self.expr(*part, Ctx::Read);
                    }
                }
            }
            ExprKind::BinaryOp { left, right, .. } => {
                self.expr(*left, Ctx::Read);
                self.expr(*right, Ctx::Read);
            }
            ExprKind::UnaryOp { operand, .. } => self.expr(*operand, Ctx::Read),
            ExprKind::MemberAccess { object, .. } => self.expr(*object, Ctx::Read),
            ExprKind::Subscript { object, index } => {
                self.expr(*object, Ctx::Read);
                let mut sub_exprs = Vec::new();
                for_each_subscript_expr(arena, *index, &mut |e| sub_exprs.push(e));
                for idx in sub_exprs {
                    self.expr(idx, Ctx::Read);
                }
            }
            ExprKind::Range { start, end, .. } => {
                for bound in [*start, *end].into_iter().flatten() {
                    self.expr(bound, Ctx::Read);
                }
            }
            ExprKind::Call { callee, args } => self.call(expr, *callee, arena.args(*args), ctx),
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.expr(*condition, Ctx::Read);
                self.if_expr(expr, *then_expr, *else_expr, ctx);
            }
            ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
                for &item in arena.exprs(*items) {
                    self.expr(item, Ctx::Escape);
                }
            }
            ExprKind::DictLiteral(pairs) => {
                for &(key, value) in arena.pair_exprs(*pairs) {
                    self.expr(key, Ctx::Escape);
                    self.expr(value, Ctx::Escape);
                }
            }
            ExprKind::BlockExpr(block) => {
                self.blocks += 1;
                if let Some((&last, stmts)) = arena.stmts(block.stmts).split_last() {
                    for &stmt in stmts {
                        self.stmt(stmt);
                    }
                    match *arena.stmt_kind(last) {
                        StmtKind::Expr(value) => {
                            let ctx = if ctx == Ctx::Read { ctx } else { Ctx::Escape };
                            self.expr(value, ctx);
                        }
                        _ => self.stmt(last),
                    }
                }
                self.blocks -= 1;
            }
            ExprKind::TryPropagate(inner) => self.expr(*inner, ctx),
            ExprKind::Catch { expr: inner, arms } => {
                self.expr(*inner, ctx);
                for arm in arena.catch_arms(*arms) {
                    self.expr(arm.body, ctx);
                }
            }
            ExprKind::Coalesce { lhs, rhs } => {
                self.expr(*lhs, ctx);
                self.expr(*rhs, ctx);
            }
            ExprKind::Pipe { .. } | ExprKind::Lambda { .. } | ExprKind::ListComp { .. } => {
                self.capture(expr);
            }
        }
    }

    fn if_expr(&mut self, expr: ExprId, then_expr: ExprId, else_expr: ExprId, ctx: Ctx) {
        let arena = self.arena();
        if self.ty(expr).is_tensor() {
            for arm in [then_expr, else_expr] {
                let u = unparen(arena, arm);
                let call = matches!(arena.expr_kind(u), ExprKind::Call { .. });
                self.expr(arm, if call { Ctx::Arm } else { Ctx::Retained });
            }
            return;
        }
        let convert = self.ty(expr).is_indeterminate()
            && self.releases(ctx)
            && self.convertible(then_expr)
            && self.convertible(else_expr)
            && (matches!(ctx, Ctx::Bind(_) | Ctx::Arm)
                || self.needs(then_expr)
                || self.needs(else_expr)
                || self.calls(then_expr)
                || self.calls(else_expr));
        if convert {
            self.found.ifs.insert(arena.expr_id(expr), ctx == Ctx::Read);
            for arm in [then_expr, else_expr] {
                let u = unparen(arena, arm);
                let holds = match *arena.expr_kind(u) {
                    ExprKind::Ident(_) => true,
                    ExprKind::MemberAccess { object, .. } => !self.ty(object).is_tensor(),
                    ExprKind::Subscript { object, .. } => {
                        matches!(self.ty(object), Type::List(_) | Type::Dict(_, _))
                    }
                    _ => false,
                };
                if holds {
                    self.found.arms.insert(arena.expr_id(arm));
                }
                self.expr(arm, Ctx::Arm);
            }
        } else {
            let arm_ctx = if ctx == Ctx::Read { Ctx::Read } else { Ctx::Escape };
            self.no_temps += 1;
            self.expr(then_expr, arm_ctx);
            self.expr(else_expr, arm_ctx);
            self.no_temps -= 1;
        }
    }

    fn args(&mut self, args: &[Arg], ctx: Ctx) {
        for arg in args {
            self.expr(arg.value, ctx);
        }
    }

    fn call(&mut self, expr: ExprId, callee: ExprId, args: &[Arg], ctx: Ctx) {
        let arena = self.arena();
        let target = unparen(arena, callee);
        if let ExprKind::MemberAccess { object, member } = *arena.expr_kind(target)
            && self.is_value_object(object)
        {
            let method = self.compiler().resolve_sym(member);
            let ctx = if tensor_method_returns_owned_ref(method).is_some() {
                Ctx::Read
            } else {
                Ctx::Escape
            };
            self.expr(object, ctx);
            let tensor = self.ty(object).is_tensor();
            self.args(args, if tensor { ctx } else { Ctx::Escape });
            return;
        }
        let named = args.iter().any(|arg| arg.name.is_some());
        if self.module.variables.through_value(self.compiler(), arena, callee) {
            self.expr(callee, Ctx::Read);
            let leaves = if self.probe || named { None } else { self.claimable(callee) };
            let unknown = self.ty(expr).is_indeterminate();
            match leaves {
                Some(leaves) if unknown && self.releases(ctx) => {
                    self.found.calls.insert(
                        arena.expr_id(callee),
                        Claim {
                            read: ctx == Ctx::Read,
                            params: leaves.params,
                            containers: leaves.containers,
                        },
                    );
                    self.args(args, Ctx::Read);
                }
                Some(_) if ctx == Ctx::Read || is_scalar(self.ty(expr)) => {
                    self.no_temps += 1;
                    self.args(args, Ctx::Read);
                    self.no_temps -= 1;
                }
                _ => {
                    self.no_temps += 1;
                    self.args(args, Ctx::Escape);
                    self.no_temps -= 1;
                }
            }
            return;
        }
        let ExprKind::Ident(name) = *arena.expr_kind(target) else {
            self.expr(callee, Ctx::Escape);
            self.args(args, Ctx::Escape);
            return;
        };
        if self.module.functions.contains_key(&name) {
            for (i, arg) in args.iter().enumerate() {
                let safe = !named && self.module.safe_param(name, i);
                self.expr(arg.value, if safe { Ctx::Read } else { Ctx::Escape });
            }
        } else {
            let read = self.reads_only_builtin(name, args);
            self.args(args, if read { Ctx::Read } else { Ctx::Escape });
        }
    }

    fn claimable(&mut self, callee: ExprId) -> Option<Leaves> {
        let arena = self.arena();
        let value = unparen(arena, callee);
        match *arena.expr_kind(value) {
            ExprKind::Ident(name) => {
                if !self.locals.contains(&name)
                    || !matches!(self.ty(value), Type::Function { .. })
                    || self.module.functions.contains_key(&name)
                {
                    return None;
                }
            }
            ExprKind::Lambda { .. } | ExprKind::IfExpr { .. } => {}
            _ => return None,
        }
        let leaves = self.module.callee_leaves(callee)?;
        (leaves.containers.is_empty() || !leaves.made).then_some(leaves)
    }
}

/// Whether a value of type `ty` may be a tensor the checker does not call one,
/// as under `Optional`: codegen gives such an `if` or call no reference, and
/// nothing here converts it.
fn hides_tensor(ty: &Type) -> bool {
    match ty.strip_borrow() {
        Type::Optional(inner) => {
            inner.is_tensor() || inner.is_indeterminate() || hides_tensor(inner)
        }
        _ => false,
    }
}

fn is_scalar(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Int
            | Type::Float
            | Type::Bool
            | Type::F32
            | Type::F64
            | Type::Int8
            | Type::Int16
            | Type::Int32
            | Type::Int64
            | Type::Uint8
    )
}

impl Module<'_, '_> {
    fn callee_leaves(&mut self, callee: ExprId) -> Option<Leaves> {
        let arena = &self.compiler.arena;
        match *arena.expr_kind(unparen(arena, callee)) {
            ExprKind::Lambda { params, body } => self.lambda_leaves(params, body),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                let then = self.callee_leaves(then_expr)?;
                Some(then.union(self.callee_leaves(else_expr)?))
            }
            ExprKind::Ident(name) => {
                if let Some(known) = self.named_leaves.get(&name) {
                    return known.clone();
                }
                self.named_leaves.insert(name, None);
                let leaves = self.leaves_of_name(name);
                self.named_leaves.insert(name, leaves.clone());
                leaves
            }
            _ => None,
        }
    }

    fn leaves_of_name(&mut self, name: Symbol) -> Option<Leaves> {
        if self.variables.opaque.contains(&name) {
            return None;
        }
        let values = self.variables.values.get(&name)?.clone();
        let mut all = Leaves::default();
        for value in values {
            all = all.union(self.callee_leaves(value)?);
        }
        Some(all)
    }

    fn lambda_leaves(&mut self, params: LambdaParamSlice, body: ExprId) -> Option<Leaves> {
        let params: Vec<Symbol> = self
            .compiler
            .arena
            .lambda_params(params)
            .iter()
            .map(|p| p.name)
            .collect();
        self.body_leaves(body, &params, &mut HashMap::new())
    }

    /// Whether `expr`, inside a lambda, keeps none of its parameters.
    fn keeps_none(&mut self, expr: ExprId, params: &[Symbol]) -> Option<()> {
        let empty = HashSet::new();
        let mut walk = Walk::new(self, &empty, &empty);
        walk.probe = true;
        walk.expr(expr, Ctx::Read);
        params.iter().all(|p| !walk.escaped.contains(p)).then_some(())
    }

    fn body_leaves(
        &mut self,
        value: ExprId,
        params: &[Symbol],
        locals: &mut HashMap<Symbol, Leaves>,
    ) -> Option<Leaves> {
        let arena = &self.compiler.arena;
        let param = |name: &Symbol, locals: &HashMap<Symbol, Leaves>| {
            (!locals.contains_key(name)).then(|| params.iter().position(|p| p == name)).flatten()
        };
        match *arena.expr_kind(value) {
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::StringLiteral(_)
            | ExprKind::NoneLiteral => Some(Leaves::made()),
            ExprKind::FString(_) | ExprKind::UnaryOp { .. } => {
                self.keeps_none(value, params)?;
                Some(Leaves::made())
            }
            // `and` and `or` yield an operand.
            ExprKind::BinaryOp { op, .. } if !matches!(op, BinOp::And | BinOp::Or) => {
                self.keeps_none(value, params)?;
                Some(Leaves::made())
            }
            ExprKind::Paren(inner) => self.body_leaves(inner, params, locals),
            ExprKind::Ident(name) => match param(&name, locals) {
                Some(i) => Some(Leaves { params: BTreeSet::from([i]), ..Default::default() }),
                None => locals.get(&name).cloned(),
            },
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.keeps_none(condition, params)?;
                let then = self.body_leaves(then_expr, params, locals)?;
                Some(then.union(self.body_leaves(else_expr, params, locals)?))
            }
            ExprKind::BlockExpr(ref block) => {
                let (&last, lets) = arena.stmts(block.stmts).split_last()?;
                for &stmt in lets {
                    let StmtKind::VarDecl { pattern, value: Some(value), .. } =
                        *arena.stmt_kind(stmt)
                    else {
                        return None;
                    };
                    let PatternKind::Ident(name) = *arena.pattern_kind(pattern) else {
                        return None;
                    };
                    let leaves = self.body_leaves(value, params, locals)?;
                    locals.insert(name, leaves);
                }
                let StmtKind::Expr(last) = *arena.stmt_kind(last) else {
                    return None;
                };
                self.body_leaves(last, params, locals)
            }
            ExprKind::Subscript { object, index } => {
                let mut sub_exprs = Vec::new();
                for_each_subscript_expr(arena, index, &mut |e| sub_exprs.push(e));
                for idx in sub_exprs {
                    self.keeps_none(idx, params)?;
                }
                let u = unparen(arena, object);
                let ExprKind::Ident(name) = *arena.expr_kind(u) else {
                    return None;
                };
                let i = param(&name, locals)?;
                let ty = self.compiler.node_type(arena.expr_id(object));
                if ty.is_tensor() {
                    Some(Leaves::made())
                } else if ty.is_indeterminate() || matches!(ty, Type::List(_)) {
                    Some(Leaves { containers: BTreeSet::from([i]), ..Default::default() })
                } else {
                    None
                }
            }
            ExprKind::MemberAccess { object, .. } => {
                let u = unparen(arena, object);
                let ExprKind::Ident(name) = *arena.expr_kind(u) else {
                    return None;
                };
                let i = param(&name, locals)?;
                let ty = self.compiler.node_type(arena.expr_id(object));
                if ty.is_tensor() {
                    Some(Leaves::made())
                } else if ty.is_indeterminate() || matches!(ty, Type::List(_)) {
                    Some(Leaves { containers: BTreeSet::from([i]), ..Default::default() })
                } else {
                    None
                }
            }
            ExprKind::Call { callee, args } => {
                let uc = unparen(arena, callee);
                let made = match *arena.expr_kind(uc) {
                    ExprKind::MemberAccess { object, member } => {
                        !matches!(
                            self.compiler.node_type(arena.expr_id(object)).strip_borrow(),
                            Type::Struct { .. } | Type::Model { .. } | Type::Module { .. }
                        ) && tensor_method_returns_owned_ref(self.compiler.resolve_sym(member))
                            == Some(true)
                    }
                    ExprKind::Ident(name) => {
                        let text = self.compiler.resolve_sym(name);
                        !self.functions.contains_key(&name)
                            && !self.variables.through_value(self.compiler, arena, callee)
                            && !self.compiler.registry.functions.contains_key(text)
                            && builtin_returns_owned_ref(text)
                            && !self.compiler.extremum_hands_back(text, arena.args(args))
                    }
                    _ => false,
                };
                if !made {
                    return None;
                }
                self.keeps_none(value, params)?;
                Some(Leaves::made())
            }
            _ => None,
        }
    }

    /// Whether function `name` only reads its parameter `index`, or returns it
    /// with a reference.
    fn safe_param(&mut self, name: Symbol, index: usize) -> bool {
        if let Some(&known) = self.safe_params.get(&(name, index)) {
            return known;
        }
        self.safe_params.insert((name, index), false);
        let Some(Some(def)) = self.functions.get(&name).cloned() else {
            return false;
        };
        let Some(&param) = self
            .compiler
            .arena
            .params(def.params)
            .get(index)
            .filter(|p| !p.is_variadic)
        else {
            return false;
        };
        let returns_tensor = self
            .compiler
            .declares_tensor(&self.compiler.arena, def.return_type);
        let empty = HashSet::new();
        let mut walk = Walk::new(self, &empty, &empty);
        walk.probe = true;
        walk.returns_tensor = returns_tensor;
        walk.block(&def.body);
        let safe = !walk.escaped.contains(&param.name);
        self.safe_params.insert((name, index), safe);
        safe
    }

    /// Settle which names of one body release, and record its conversions.
    fn body(
        &mut self,
        stmts: &[StmtId],
        mut releasable: HashSet<Symbol>,
        top: bool,
        out: &mut Releasing,
    ) {
        let mut lets = Lets::default();
        for &stmt in stmts {
            lets.visit_stmt(&self.compiler.arena, stmt);
        }
        loop {
            let mut walk = Walk::new(self, &releasable, &lets.0);
            for &stmt in stmts {
                walk.stmt(stmt);
            }
            let mut escaped = std::mem::take(&mut walk.escaped);
            if walk.unswept || top {
                escaped.extend(walk.outer_bound.iter().copied());
            }
            let none = walk.unswept_in_loop || walk.opaque;
            let found = walk.found;
            let before = releasable.len();
            releasable.retain(|name| !none && !escaped.contains(name));
            if releasable.len() == before {
                out.ifs.extend(found.ifs);
                out.arms.extend(found.arms);
                out.calls.extend(found.calls);
                out.lets.extend(found.lets);
                return;
            }
        }
    }
}

impl Compiler<'_> {
    pub(crate) fn find_releasing(&mut self, stmts: &[StmtId]) {
        if self.features.linear_types_enabled {
            return;
        }
        let mut all = Functions::default();
        for &stmt in stmts {
            all.visit_stmt(&self.arena, stmt);
        }
        let mut functions: HashMap<Symbol, Option<FnDef>> = HashMap::new();
        for def in &all.defs {
            let unique = !functions.contains_key(&def.name) && !all.decorated.contains(&def.name);
            functions.insert(def.name, unique.then(|| def.clone()));
        }
        let mut module = Module {
            compiler: self,
            variables: Variables::of(&self.arena, stmts),
            functions,
            safe_params: HashMap::new(),
            named_leaves: HashMap::new(),
        };
        let mut found = Releasing::default();
        let candidates = |stmts: &[StmtId], compiler: &Compiler<'_>| {
            let mut lets = Lets::default();
            for &stmt in stmts {
                lets.visit_stmt(&compiler.arena, stmt);
            }
            let mut names = lets.0;
            names.retain(|name| {
                !compiler.types.module_consts.contains_key(name)
                    && !compiler.registry.functions.contains_key(compiler.resolve_sym(*name))
            });
            names
        };
        let mut top = candidates(stmts, module.compiler);
        top.retain(|name| !all.referenced.0.contains(name));
        let top_level: Vec<StmtId> = stmts
            .iter()
            .copied()
            .filter(|&s| {
                !matches!(
                    module.compiler.arena.stmt_kind(s),
                    StmtKind::FnDef(_) | StmtKind::ModelDef(_)
                )
            })
            .filter(|&s| {
                !matches!(*module.compiler.arena.stmt_kind(s), StmtKind::Decorated { stmt, .. }
                    if matches!(module.compiler.arena.stmt_kind(stmt), StmtKind::FnDef(_) | StmtKind::ModelDef(_)))
            })
            .collect();
        module.body(&top_level, top, true, &mut found);
        for def in &all.defs {
            let body_stmts = module.compiler.arena.stmts(def.body.stmts);
            let mut names = candidates(body_stmts, module.compiler);
            for param in module.compiler.arena.params(def.params) {
                names.remove(&param.name);
            }
            module.body(body_stmts, names, false, &mut found);
        }
        for callee in found.calls.keys() {
            self.lent_calls.claim(*callee);
        }
        self.releasing = found;
    }

    /// Whether `value` hands what binds it a reference of its own on every
    /// path, by this analysis: the name's earlier value is then released even
    /// where it is the same tensor.
    pub(crate) fn hands_its_own_reference(&self, value: ExprId) -> bool {
        let value = unparen(&self.arena, value);
        match *self.arena.expr_kind(value) {
            ExprKind::IfExpr { .. } => self.releasing.ifs.contains_key(&self.arena.expr_id(value)),
            ExprKind::Call { callee, .. } => {
                self.releasing.calls.contains_key(&self.arena.expr_id(callee))
            }
            _ => false,
        }
    }

    /// Whether `value` is a call whose result is claimed here, which is the
    /// caller's to release on every path.
    pub(crate) fn is_claimed_call(&self, value: ExprId) -> bool {
        let u = unparen(&self.arena, value);
        matches!(*self.arena.expr_kind(u), ExprKind::Call { callee, .. }
            if self.releasing.calls.contains_key(&self.arena.expr_id(callee)))
    }

    /// Take a reference to a value of unknown type, if it is a tensor.
    pub(crate) fn retain_unknown(
        &mut self,
        builder: &mut FunctionBuilder,
        value: Value,
    ) -> Result<(), CodegenError> {
        if builder.func.dfg.value_type(value) == cl_types::I64 {
            self.compile_call_by_name(builder, "nsl_value_retain", &[value])?;
        }
        Ok(())
    }

    /// Release a value of unknown type where the statement ends.
    pub(crate) fn release_with_statement(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        value: Value,
    ) -> Result<(), CodegenError> {
        if builder.func.dfg.value_type(value) == cl_types::I64 {
            let tensor = self.compile_call_by_name(builder, "nsl_value_handle", &[value])?;
            state.cleanup.tensor_temporaries.push(tensor);
        }
        Ok(())
    }

    /// After a claimed call: take a reference to the result where somebody
    /// else holds it, so that releasing it is right whatever the function did.
    pub(crate) fn claim_result(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        callee: NodeId,
        args: &[(ExprId, Value)],
        result: Value,
    ) -> Result<(), CodegenError> {
        let Some(claim) = self.releasing.calls.get(&callee) else {
            return Ok(());
        };
        if builder.func.dfg.value_type(result) != cl_types::I64 {
            return Ok(());
        }
        let read = claim.read;
        let params: Vec<usize> = claim.params.iter().copied().collect();
        let containers: Vec<usize> = claim.containers.iter().copied().collect();
        let mut held = builder.ins().iconst(cl_types::I64, 0);
        for &(expr, value) in params.iter().filter_map(|&i| args.get(i)) {
            if builder.func.dfg.value_type(value) == cl_types::I64
                && self.argument_is_held(state, expr, value)
            {
                let same = builder.ins().icmp(IntCC::Equal, result, value);
                held = builder.ins().select(same, result, held);
            }
        }
        for &(_, value) in containers.iter().filter_map(|&i| args.get(i)) {
            if builder.func.dfg.value_type(value) == cl_types::I64 {
                let tensor = self.compile_call_by_name(builder, "nsl_value_handle", &[value])?;
                let other = builder.ins().icmp_imm_s(IntCC::Equal, tensor, 0);
                held = builder.ins().select(other, result, held);
            }
        }
        self.retain_unknown(builder, held)?;
        if read {
            self.release_with_statement(builder, state, result)?;
        }
        Ok(())
    }

    fn argument_is_held(&self, state: &FuncState, expr: ExprId, value: Value) -> bool {
        if state.cleanup.tensor_temporaries.contains(&value) {
            return true;
        }
        let expr = unparen(&self.arena, expr);
        match *self.arena.expr_kind(expr) {
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::StringLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::UnaryOp { .. } => false,
            ExprKind::BinaryOp { op, .. } => matches!(op, BinOp::And | BinOp::Or),
            ExprKind::MemberAccess { .. } => !self.is_tensor_transpose_property(expr),
            ExprKind::Subscript { object, index } => {
                let slice = matches!(self.arena.subscript(index), SubscriptKind::Slice { .. })
                    && self.node_type(self.arena.expr_id(object)).is_indeterminate();
                !(slice || self.is_tensor_copy_subscript(expr))
            }
            ExprKind::Call { callee, args } => match *self.arena.expr_kind(callee) {
                ExprKind::MemberAccess { object, member }
                    if matches!(self.node_type(self.arena.expr_id(object)), Type::Model { .. }) =>
                {
                    !self.node_type(self.arena.expr_id(expr)).is_tensor()
                        || self.resolve_sym(member) == "to"
                }
                ExprKind::MemberAccess { .. } => !self.expr_is_owning_tensor_method_call(expr),
                ExprKind::Ident(_)
                    if matches!(self.node_type(self.arena.expr_id(callee)), Type::Model { .. }) =>
                {
                    !self.node_type(self.arena.expr_id(expr)).is_tensor()
                }
                ExprKind::Ident(name) if !state.variables.contains_key(&name) => {
                    let text = self.resolve_sym(name);
                    if self.registry.functions.contains_key(text) {
                        !self.node_type(self.arena.expr_id(expr)).is_tensor()
                    } else {
                        !builtin_returns_owned_ref(text)
                            || self.extremum_hands_back(text, self.arena.args(args))
                    }
                }
                _ => true,
            },
            _ => true,
        }
    }
}
