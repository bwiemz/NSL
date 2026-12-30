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

use nsl_ast::decl::{FnDef, ModelMember};
use nsl_ast::expr::{Arg, Expr, ExprKind, FStringPart, LambdaParam, SubscriptKind};
use nsl_ast::operator::{AssignOp, BinOp};
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::{Block, Stmt, StmtKind};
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
    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::Lambda { params, .. } = &expr.kind {
            let mut inner = Names::default();
            walk_expr(&mut inner, expr);
            for param in params {
                inner.0.remove(&param.name);
            }
            self.0.extend(inner.0);
            return;
        }
        if let ExprKind::Ident(name) = expr.kind {
            self.0.insert(name);
        }
        walk_expr(self, expr);
    }
}

/// The names `let`s of one function body bind.
#[derive(Default)]
struct Lets(HashSet<Symbol>);

impl Visitor for Lets {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => return,
            StmtKind::VarDecl { pattern, .. } => {
                if let PatternKind::Ident(name) = pattern.kind {
                    self.0.insert(name);
                }
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if !matches!(expr.kind, ExprKind::Lambda { .. }) {
            walk_expr(self, expr);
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
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::FnDef(def) => {
                self.defs.push(def.clone());
                for stmt in &def.body.stmts {
                    self.referenced.visit_stmt(stmt);
                }
            }
            StmtKind::ModelDef(model) => {
                for member in &model.members {
                    if let ModelMember::Method(def, _) = member {
                        self.defs.push(def.clone());
                        self.decorated.insert(def.name);
                        for stmt in &def.body.stmts {
                            self.referenced.visit_stmt(stmt);
                        }
                    }
                }
            }
            StmtKind::Decorated { stmt: inner, .. } => {
                if let StmtKind::FnDef(def) = &inner.kind {
                    self.decorated.insert(def.name);
                }
            }
            _ => {}
        }
        walk_stmt(self, stmt);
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

    fn ty(&self, expr: &Expr) -> &'c Type {
        self.compiler().node_type(expr.id)
    }

    fn capture(&mut self, expr: &Expr) {
        let mut names = Names::default();
        names.visit_expr(expr);
        self.escaped.extend(names.0);
    }

    fn capture_stmt(&mut self, stmt: &Stmt) {
        let mut names = Names::default();
        names.visit_stmt(stmt);
        self.escaped.extend(names.0);
    }

    fn block(&mut self, block: &Block) {
        for stmt in &block.stmts {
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
    fn bind(&mut self, name: Symbol, value: &Expr) {
        self.bound(name);
        if !self.owning(value) {
            self.escaped.insert(name);
        }
        let releases = self.releasable.contains(&name);
        self.expr(value, Ctx::Bind(releases));
    }

    fn pattern(&mut self, pattern: &nsl_ast::pattern::Pattern) {
        pattern_names(pattern, &mut self.escaped);
    }

    fn stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, value, .. } => match (&pattern.kind, value) {
                (PatternKind::Ident(name), Some(value)) => {
                    self.bind(*name, value);
                    if self.releasable.contains(name) && self.converted(value) {
                        self.found.lets.insert(pattern.id);
                    }
                }
                _ => {
                    self.pattern(pattern);
                    if let Some(value) = value {
                        self.expr(value, Ctx::Escape);
                    }
                }
            },
            StmtKind::Assign { target, op, value } => match &target.kind {
                ExprKind::Ident(name) if *op == AssignOp::Assign => self.bind(*name, value),
                ExprKind::Ident(name) => {
                    self.bound(*name);
                    self.expr(value, Ctx::Read);
                }
                _ => {
                    self.expr(target, Ctx::Read);
                    self.expr(value, Ctx::Escape);
                }
            },
            StmtKind::If { condition, then_block, elif_clauses, else_block } => {
                self.expr(condition, Ctx::Read);
                self.block(then_block);
                for (condition, block) in elif_clauses {
                    self.expr(condition, Ctx::Read);
                    self.block(block);
                }
                if let Some(block) = else_block {
                    self.block(block);
                }
            }
            StmtKind::For { pattern, iterable, body } => {
                self.pattern(pattern);
                self.no_temps += 1;
                self.expr(iterable, Ctx::Escape);
                self.no_temps -= 1;
                self.loops += 1;
                self.block(body);
                self.loops -= 1;
            }
            StmtKind::While { condition, body } => {
                self.expr(condition, Ctx::Read);
                self.loops += 1;
                self.block(body);
                self.loops -= 1;
            }
            StmtKind::WhileLet { pattern, expr, body, .. } => {
                self.pattern(pattern);
                self.no_temps += 1;
                self.expr(expr, Ctx::Escape);
                self.no_temps -= 1;
                self.loops += 1;
                self.block(body);
                self.loops -= 1;
            }
            StmtKind::Match { subject, arms } => {
                self.no_temps += 1;
                self.expr(subject, Ctx::Escape);
                self.no_temps -= 1;
                for arm in arms {
                    self.pattern(&arm.pattern);
                    if let Some(guard) = &arm.guard {
                        self.no_temps += 1;
                        self.expr(guard, Ctx::Read);
                        self.no_temps -= 1;
                    }
                    self.block(&arm.body);
                }
            }
            StmtKind::Return(Some(value)) => {
                let ty = self.ty(value);
                if !(ty.is_tensor() || is_scalar(ty)) {
                    self.unswept = true;
                    self.unswept_in_loop |= self.loops > 0;
                }
                let own = self.returns_tensor
                    && !hides_tensor(ty)
                    && matches!(unparen(value).kind, ExprKind::Ident(_));
                self.expr(value, if own { Ctx::Read } else { Ctx::Escape });
            }
            StmtKind::Return(None) | StmtKind::Break | StmtKind::Continue => {}
            StmtKind::Expr(expr) => self.expr(expr, Ctx::Read),
            StmtKind::Decorated { stmt, .. } => self.stmt(stmt),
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
    fn converted(&self, value: &Expr) -> bool {
        match &unparen(value).kind {
            ExprKind::IfExpr { .. } => self.found.ifs.contains_key(&unparen(value).id),
            ExprKind::Call { callee, .. } => self.found.calls.contains_key(&callee.id),
            _ => false,
        }
    }

    /// Whether a name bound to `value` has a reference of its own, or nothing
    /// a release would act on, once the conversions here are made.
    fn owning(&mut self, value: &Expr) -> bool {
        let value = unparen(value);
        match &value.kind {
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
            ExprKind::Call { callee, args } => match &unparen(callee).kind {
                ExprKind::MemberAccess { object, member } if self.is_value_object(object) => {
                    let method = self.compiler().resolve_sym(*member);
                    tensor_method_returns_owned_ref(method).is_some()
                }
                // A call with named arguments is not claimed, see `call`.
                _ if self.module.variables.through_value(self.compiler(), callee) => {
                    !hides_tensor(self.ty(value))
                        && args.iter().all(|arg| arg.name.is_none())
                        && self.claimable(callee).is_some()
                }
                ExprKind::Ident(name) if !self.module.functions.contains_key(name) => {
                    self.reads_only_builtin(*name, args)
                }
                ExprKind::Ident(_) => {
                    let ty = self.ty(value);
                    ty.is_tensor() || is_scalar(ty) || matches!(ty, Type::Void)
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether `object.name(..)` is a method of a value, not of a model or a
    /// module and not a function held in a struct.
    fn is_value_object(&self, object: &Expr) -> bool {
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
    fn convertible(&mut self, arm: &Expr) -> bool {
        let arm = unparen(arm);
        match &arm.kind {
            ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => true,
            ExprKind::Subscript { object, .. } => {
                let ty = self.ty(object);
                ty.is_tensor()
                    || matches!(ty, Type::Dict(_, _) | Type::List(_) | Type::FixedTensorArray { .. })
            }
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.owning_if(arm, then_expr, else_expr)
            }
            // Claimed only where the checker does not know the result, see
            // `call`: a typed one may be an argument with no reference here.
            ExprKind::Call { callee, .. }
                if self.module.variables.through_value(self.compiler(), callee)
                    && !self.ty(arm).is_indeterminate() =>
            {
                is_scalar(self.ty(arm))
            }
            _ => self.owning(arm),
        }
    }

    /// Whether every arm of `expr`, an `if`, hands on a reference: codegen
    /// gives one to each arm of a tensor-typed `if`, and `if_expr` sees to it
    /// for one of unknown type.
    fn owning_if(&mut self, expr: &Expr, then_expr: &Expr, else_expr: &Expr) -> bool {
        let ty = self.ty(expr);
        ty.is_tensor()
            || (!hides_tensor(ty) && self.convertible(then_expr) && self.convertible(else_expr))
    }

    /// Whether an arm needs this analysis: it hands out what something holds.
    fn needs(&self, arm: &Expr) -> bool {
        let arm = unparen(arm);
        match &arm.kind {
            ExprKind::Ident(_) => true,
            ExprKind::MemberAccess { object, .. } => !self.ty(object).is_tensor(),
            ExprKind::Subscript { object, .. } => match self.ty(object) {
                Type::Dict(_, value) => !value.is_tensor(),
                ty => matches!(ty, Type::List(_) | Type::FixedTensorArray { .. }),
            },
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                !self.ty(arm).is_tensor() && (self.needs(then_expr) || self.needs(else_expr))
            }
            ExprKind::Call { callee, .. } => self.compiler().lent_calls.lends(callee.id),
            _ => false,
        }
    }

    /// Whether an arm yields what a call did: the statement's cleanup is not
    /// given that unasked, so what the other arm made goes unreleased with it.
    fn calls(&self, arm: &Expr) -> bool {
        let arm = unparen(arm);
        match &arm.kind {
            ExprKind::Call { .. } => true,
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                !self.ty(arm).is_tensor() && (self.calls(then_expr) || self.calls(else_expr))
            }
            _ => false,
        }
    }

    /// Whether a value going where `ctx` says may be given a release.
    fn releases(&self, ctx: Ctx) -> bool {
        !self.probe
            && match ctx {
                Ctx::Read => self.no_temps == 0,
                Ctx::Bind(releases) => releases,
                Ctx::Arm => true,
                Ctx::Retained | Ctx::Escape => false,
            }
    }

    fn expr(&mut self, expr: &Expr, ctx: Ctx) {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if matches!(ctx, Ctx::Escape | Ctx::Bind(_)) {
                    self.escaped.insert(*name);
                }
            }
            ExprKind::Paren(inner) => self.expr(inner, ctx),
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::StringLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::SelfRef
            | ExprKind::Error => {}
            ExprKind::FString(parts) => {
                for part in parts {
                    if let FStringPart::Expr(part) = part {
                        self.expr(part, Ctx::Read);
                    }
                }
            }
            ExprKind::BinaryOp { left, right, .. } => {
                self.expr(left, Ctx::Read);
                self.expr(right, Ctx::Read);
            }
            ExprKind::UnaryOp { operand, .. } => self.expr(operand, Ctx::Read),
            ExprKind::MemberAccess { object, .. } => self.expr(object, Ctx::Read),
            ExprKind::Subscript { object, index } => {
                self.expr(object, Ctx::Read);
                for index in index.exprs() {
                    self.expr(index, Ctx::Read);
                }
            }
            ExprKind::Range { start, end, .. } => {
                for bound in [start, end].into_iter().flatten() {
                    self.expr(bound, Ctx::Read);
                }
            }
            ExprKind::Call { callee, args } => self.call(expr, callee, args, ctx),
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.expr(condition, Ctx::Read);
                self.if_expr(expr, then_expr, else_expr, ctx);
            }
            ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
                for item in items {
                    self.expr(item, Ctx::Escape);
                }
            }
            ExprKind::DictLiteral(pairs) => {
                for (key, value) in pairs {
                    self.expr(key, Ctx::Escape);
                    self.expr(value, Ctx::Escape);
                }
            }
            ExprKind::BlockExpr(block) => {
                self.blocks += 1;
                if let Some((last, stmts)) = block.stmts.split_last() {
                    for stmt in stmts {
                        self.stmt(stmt);
                    }
                    match &last.kind {
                        StmtKind::Expr(value) => {
                            let ctx = if ctx == Ctx::Read { ctx } else { Ctx::Escape };
                            self.expr(value, ctx);
                        }
                        _ => self.stmt(last),
                    }
                }
                self.blocks -= 1;
            }
            // A pipe shifts the argument positions, and a lambda or a
            // comprehension keeps what it names for itself.
            ExprKind::Pipe { .. } | ExprKind::Lambda { .. } | ExprKind::ListComp { .. } => {
                self.capture(expr);
            }
        }
    }

    fn if_expr(&mut self, expr: &Expr, then_expr: &Expr, else_expr: &Expr, ctx: Ctx) {
        // Every arm of a tensor-typed `if` has a reference already. A call
        // through a function value is claimed, so that it has just the one.
        if self.ty(expr).is_tensor() {
            for arm in [then_expr, else_expr] {
                let call = matches!(unparen(arm).kind, ExprKind::Call { .. });
                self.expr(arm, if call { Ctx::Arm } else { Ctx::Retained });
            }
            return;
        }
        // A name that releases, and a converted `if` around this one, take
        // every binding and every arm to hand on a reference: convert even
        // where no arm needs it, or what an arm borrows is released.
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
            self.found.ifs.insert(expr.id, ctx == Ctx::Read);
            for arm in [then_expr, else_expr] {
                let holds = match &unparen(arm).kind {
                    ExprKind::Ident(_) => true,
                    ExprKind::MemberAccess { object, .. } => !self.ty(object).is_tensor(),
                    // A copy out of a dict of tensors comes with its own
                    // reference, and is not retained: see `compile_if_expr`.
                    ExprKind::Subscript { object, .. } => {
                        matches!(
                            self.ty(object),
                            Type::List(_) | Type::Dict(_, _) | Type::FixedTensorArray { .. }
                        )
                    }
                    _ => false,
                };
                if holds {
                    self.found.arms.insert(arm.id);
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
            self.expr(&arg.value, ctx);
        }
    }

    fn call(&mut self, expr: &Expr, callee: &Expr, args: &[Arg], ctx: Ctx) {
        let target = unparen(callee);
        if let ExprKind::MemberAccess { object, member } = &target.kind
            && self.is_value_object(object)
        {
            let method = self.compiler().resolve_sym(*member);
            let ctx = if tensor_method_returns_owned_ref(method).is_some() {
                Ctx::Read
            } else {
                Ctx::Escape
            };
            self.expr(object, ctx);
            // A receiver not known to be a tensor may be a model at run time,
            // whose method keeps what it is given.
            let tensor = self.ty(object).is_tensor();
            self.args(args, if tensor { ctx } else { Ctx::Escape });
            return;
        }
        let named = args.iter().any(|arg| arg.name.is_some());
        if self.module.variables.through_value(self.compiler(), callee) {
            self.expr(callee, Ctx::Read);
            let leaves = if self.probe || named { None } else { self.claimable(callee) };
            let unknown = self.ty(expr).is_indeterminate();
            match leaves {
                Some(leaves) if unknown && self.releases(ctx) => {
                    self.found.calls.insert(
                        callee.id,
                        Claim {
                            read: ctx == Ctx::Read,
                            params: leaves.params,
                            containers: leaves.containers,
                        },
                    );
                    self.args(args, Ctx::Read);
                }
                // It keeps nothing, but what comes back may be an argument:
                // safe where that is read here, or is a number.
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
        let ExprKind::Ident(name) = target.kind else {
            self.expr(callee, Ctx::Escape);
            self.args(args, Ctx::Escape);
            return;
        };
        if self.module.functions.contains_key(&name) {
            for (i, arg) in args.iter().enumerate() {
                let safe = !named && self.module.safe_param(name, i);
                self.expr(&arg.value, if safe { Ctx::Read } else { Ctx::Escape });
            }
        } else {
            let read = self.reads_only_builtin(name, args);
            self.args(args, if read { Ctx::Read } else { Ctx::Escape });
        }
    }

    /// What `callee` can hand back, where every function it can be is known
    /// and keeps nothing it is given.
    fn claimable(&mut self, callee: &Expr) -> Option<Leaves> {
        // Only a callee that is compiled as a call of a function value here.
        let value = unparen(callee);
        match &value.kind {
            ExprKind::Ident(name) => {
                // A name that also means a function elsewhere may be called
                // as one, which claims nothing.
                if !self.locals.contains(name)
                    || !matches!(self.ty(value), Type::Function { .. })
                    || self.module.functions.contains_key(name)
                {
                    return None;
                }
            }
            ExprKind::Lambda { .. } | ExprKind::IfExpr { .. } => {}
            _ => return None,
        }
        let leaves = self.module.callee_leaves(callee)?;
        // Where an element is handed out, a reference is taken unless the
        // container is a tensor: that would be one too many for a made value.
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
    fn callee_leaves(&mut self, callee: &Expr) -> Option<Leaves> {
        match &unparen(callee).kind {
            ExprKind::Lambda { params, body } => self.lambda_leaves(params, body),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                let then = self.callee_leaves(then_expr)?;
                Some(then.union(self.callee_leaves(else_expr)?))
            }
            ExprKind::Ident(name) => {
                if let Some(known) = self.named_leaves.get(name) {
                    return known.clone();
                }
                // Reads as unknown while it is looked at, for names bound to
                // one another. Each name is looked at once: two branches to
                // the name before, 60 deep, is 2^60 paths.
                self.named_leaves.insert(*name, None);
                let leaves = self.leaves_of_name(*name);
                self.named_leaves.insert(*name, leaves.clone());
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
        for value in &values {
            all = all.union(self.callee_leaves(value)?);
        }
        Some(all)
    }

    fn lambda_leaves(&mut self, params: &[LambdaParam], body: &Expr) -> Option<Leaves> {
        let params: Vec<Symbol> = params.iter().map(|p| p.name).collect();
        self.body_leaves(body, &params, &mut HashMap::new())
    }

    /// Whether `expr`, inside a lambda, keeps none of its parameters.
    fn keeps_none(&mut self, expr: &Expr, params: &[Symbol]) -> Option<()> {
        let empty = HashSet::new();
        let mut walk = Walk::new(self, &empty, &empty);
        walk.probe = true;
        walk.expr(expr, Ctx::Read);
        params.iter().all(|p| !walk.escaped.contains(p)).then_some(())
    }

    fn body_leaves(
        &mut self,
        value: &Expr,
        params: &[Symbol],
        locals: &mut HashMap<Symbol, Leaves>,
    ) -> Option<Leaves> {
        let param = |name: &Symbol, locals: &HashMap<Symbol, Leaves>| {
            (!locals.contains_key(name)).then(|| params.iter().position(|p| p == name)).flatten()
        };
        match &value.kind {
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
            ExprKind::Ident(name) => match param(name, locals) {
                Some(i) => Some(Leaves { params: BTreeSet::from([i]), ..Default::default() }),
                None => locals.get(name).cloned(),
            },
            ExprKind::IfExpr { condition, then_expr, else_expr } => {
                self.keeps_none(condition, params)?;
                let then = self.body_leaves(then_expr, params, locals)?;
                Some(then.union(self.body_leaves(else_expr, params, locals)?))
            }
            ExprKind::BlockExpr(block) => {
                let (last, lets) = block.stmts.split_last()?;
                for stmt in lets {
                    let StmtKind::VarDecl { pattern, value: Some(value), .. } = &stmt.kind else {
                        return None;
                    };
                    let PatternKind::Ident(name) = pattern.kind else {
                        return None;
                    };
                    let leaves = self.body_leaves(value, params, locals)?;
                    locals.insert(name, leaves);
                }
                let StmtKind::Expr(last) = &last.kind else {
                    return None;
                };
                self.body_leaves(last, params, locals)
            }
            ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. } => {
                if let ExprKind::Subscript { index, .. } = &value.kind {
                    for index in index.exprs() {
                        self.keeps_none(index, params)?;
                    }
                }
                let ExprKind::Ident(name) = &unparen(object).kind else {
                    return None;
                };
                let i = param(name, locals)?;
                let ty = self.compiler.node_type(object.id);
                // An element or `.T` of a tensor is a tensor of its own.
                if ty.is_tensor() {
                    Some(Leaves::made())
                } else if ty.is_indeterminate()
                    || matches!(ty, Type::List(_) | Type::FixedTensorArray { .. })
                {
                    Some(Leaves { containers: BTreeSet::from([i]), ..Default::default() })
                } else {
                    None
                }
            }
            ExprKind::Call { callee, args } => {
                let made = match &unparen(callee).kind {
                    ExprKind::MemberAccess { object, member } => {
                        !matches!(
                            self.compiler.node_type(object.id).strip_borrow(),
                            Type::Struct { .. } | Type::Model { .. } | Type::Module { .. }
                        ) && tensor_method_returns_owned_ref(self.compiler.resolve_sym(*member))
                            == Some(true)
                    }
                    ExprKind::Ident(name) => {
                        let text = self.compiler.resolve_sym(*name);
                        !self.functions.contains_key(name)
                            && !self.variables.through_value(self.compiler, callee)
                            && !self.compiler.registry.functions.contains_key(text)
                            && builtin_returns_owned_ref(text)
                            && !self.compiler.extremum_hands_back(text, args)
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
        // Reads as unsafe while it is looked at, for a recursive function.
        self.safe_params.insert((name, index), false);
        let Some(Some(def)) = self.functions.get(&name).cloned() else {
            return false;
        };
        let Some(param) = def.params.get(index).filter(|p| !p.is_variadic) else {
            return false;
        };
        let returns_tensor = self.compiler.declares_tensor(def.return_type.as_ref());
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
    fn body(&mut self, stmts: &[Stmt], mut releasable: HashSet<Symbol>, top: bool, out: &mut Releasing) {
        let mut lets = Lets::default();
        for stmt in stmts {
            lets.visit_stmt(stmt);
        }
        loop {
            let mut walk = Walk::new(self, &releasable, &lets.0);
            for stmt in stmts {
                walk.stmt(stmt);
            }
            let mut escaped = std::mem::take(&mut walk.escaped);
            // A name bound outside every loop is released where the function
            // ends: not at a `return` that releases nothing, and a top-level
            // one may be read from elsewhere.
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
    pub(crate) fn find_releasing(&mut self, stmts: &[Stmt]) {
        // Under linear types a use gives the reference up.
        if self.features.linear_types_enabled {
            return;
        }
        let mut all = Functions::default();
        for stmt in stmts {
            all.visit_stmt(stmt);
        }
        let mut functions: HashMap<Symbol, Option<FnDef>> = HashMap::new();
        for def in &all.defs {
            let unique = !functions.contains_key(&def.name) && !all.decorated.contains(&def.name);
            functions.insert(def.name, unique.then(|| def.clone()));
        }
        let mut module = Module {
            compiler: self,
            variables: Variables::of(stmts),
            functions,
            safe_params: HashMap::new(),
            named_leaves: HashMap::new(),
        };
        let mut found = Releasing::default();
        let candidates = |stmts: &[Stmt], compiler: &Compiler<'_>| {
            let mut lets = Lets::default();
            for stmt in stmts {
                lets.visit_stmt(stmt);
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
        let top_level: Vec<Stmt> = stmts
            .iter()
            .filter(|s| !matches!(s.kind, StmtKind::FnDef(_) | StmtKind::ModelDef(_)))
            .filter(|s| {
                !matches!(&s.kind, StmtKind::Decorated { stmt, .. }
                    if matches!(stmt.kind, StmtKind::FnDef(_) | StmtKind::ModelDef(_)))
            })
            .cloned()
            .collect();
        module.body(&top_level, top, true, &mut found);
        for def in &all.defs {
            let mut names = candidates(&def.body.stmts, module.compiler);
            for param in &def.params {
                names.remove(&param.name);
            }
            module.body(&def.body.stmts, names, false, &mut found);
        }
        for callee in found.calls.keys() {
            self.lent_calls.claim(*callee);
        }
        self.releasing = found;
    }

    /// Whether `value` hands what binds it a reference of its own on every
    /// path, by this analysis: the name's earlier value is then released even
    /// where it is the same tensor.
    pub(crate) fn hands_its_own_reference(&self, value: &Expr) -> bool {
        let value = unparen(value);
        match &value.kind {
            ExprKind::IfExpr { .. } => self.releasing.ifs.contains_key(&value.id),
            ExprKind::Call { callee, .. } => self.releasing.calls.contains_key(&callee.id),
            _ => false,
        }
    }

    /// Whether `value` is a call whose result is claimed here, which is the
    /// caller's to release on every path.
    pub(crate) fn is_claimed_call(&self, value: &Expr) -> bool {
        matches!(&unparen(value).kind, ExprKind::Call { callee, .. }
            if self.releasing.calls.contains_key(&callee.id))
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
        args: &[(&Expr, Value)],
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

    /// Whether something else releases the value of the argument `expr`, so
    /// that a result that is it needs a reference. A value made for the call
    /// and held by nothing passes its one reference on with the result.
    fn argument_is_held(&self, state: &FuncState, expr: &Expr, value: Value) -> bool {
        if state.cleanup.tensor_temporaries.contains(&value) {
            return true;
        }
        let expr = unparen(expr);
        match &expr.kind {
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::StringLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::UnaryOp { .. } => false,
            ExprKind::BinaryOp { op, .. } => matches!(op, BinOp::And | BinOp::Or),
            // `x.T` is a view and a slice is a copy, of a value of unknown
            // type too (`nsl_value_slice`).
            ExprKind::MemberAccess { .. } => !self.is_tensor_transpose_property(expr),
            ExprKind::Subscript { object, index } => {
                let slice = matches!(**index, SubscriptKind::Slice { .. })
                    && self.node_type(object.id).is_indeterminate();
                !(slice || self.is_tensor_copy_subscript(expr))
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                // A model's method is a compiled function, which hands over
                // a reference; `.to()` returns the model itself.
                ExprKind::MemberAccess { object, member }
                    if matches!(self.node_type(object.id), Type::Model { .. }) =>
                {
                    !self.node_type(expr.id).is_tensor() || self.resolve_sym(*member) == "to"
                }
                ExprKind::MemberAccess { .. } => !self.expr_is_owning_tensor_method_call(expr),
                // So is calling a model.
                ExprKind::Ident(_) if matches!(self.node_type(callee.id), Type::Model { .. }) => {
                    !self.node_type(expr.id).is_tensor()
                }
                ExprKind::Ident(name) if !state.variables.contains_key(name) => {
                    let text = self.resolve_sym(*name);
                    if self.registry.functions.contains_key(text) {
                        !self.node_type(expr.id).is_tensor()
                    } else {
                        !builtin_returns_owned_ref(text) || self.extremum_hands_back(text, args)
                    }
                }
                _ => true,
            },
            // Anything else may be what something holds. Where it is not, the
            // reference taken is never given back.
            _ => true,
        }
    }
}
