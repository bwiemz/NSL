use crate::arena::{AstArena, ExprId, PatternId, StmtId, SubscriptId};
use crate::block::TrainSection;
use crate::decl::ModelMember;
use crate::expr::{ExprKind, FStringPart, SubscriptKind};
use crate::pattern::PatternKind;
use crate::stmt::{Block, StmtKind};
use crate::types::DeviceExpr;
use crate::Module;

#[doc(hidden)]
pub trait VisitorAsDyn {
    fn as_dyn_visitor(&mut self) -> &mut dyn Visitor;
}

impl<T: Visitor> VisitorAsDyn for T {
    #[inline(always)]
    fn as_dyn_visitor(&mut self) -> &mut dyn Visitor {
        self
    }
}

/// Recursive AST visitor over an [`AstArena`]. Default implementations delegate
/// to the corresponding `walk_*` function; override individual methods to
/// intercept nodes and call `walk_*` to continue descending.
pub trait Visitor: VisitorAsDyn {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        walk_stmt(self.as_dyn_visitor(), arena, stmt);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        walk_expr(self.as_dyn_visitor(), arena, expr);
    }

    fn visit_pattern(&mut self, arena: &AstArena, pat: PatternId) {
        walk_pattern(self.as_dyn_visitor(), arena, pat);
    }

    fn visit_block(&mut self, arena: &AstArena, block: &Block) {
        walk_block(self.as_dyn_visitor(), arena, block);
    }
}

pub fn walk_module(v: &mut dyn Visitor, module: &Module) {
    for &stmt in module.stmts() {
        v.visit_stmt(&module.arena, stmt);
    }
}

pub fn walk_block(v: &mut dyn Visitor, arena: &AstArena, block: &Block) {
    for &stmt in arena.stmts(block.stmts) {
        v.visit_stmt(arena, stmt);
    }
}

pub fn walk_pattern(v: &mut dyn Visitor, arena: &AstArena, pat: PatternId) {
    match *arena.pattern_kind(pat) {
        PatternKind::Literal(expr) => v.visit_expr(arena, expr),
        PatternKind::Tuple(pats)
        | PatternKind::List(pats)
        | PatternKind::Or(pats)
        | PatternKind::Constructor { args: pats, .. } => {
            for &p in arena.patterns(pats) {
                v.visit_pattern(arena, p);
            }
        }
        PatternKind::Ident(_) | PatternKind::Wildcard | PatternKind::Rest(_) => {}
    }
}

pub fn walk_stmt(v: &mut dyn Visitor, arena: &AstArena, stmt: StmtId) {
    match *arena.stmt_kind(stmt) {
        StmtKind::Decorated { decorators, stmt } => {
            for dec in arena.decorators(decorators) {
                if let Some(args) = dec.args {
                    for arg in arena.args(args) {
                        v.visit_expr(arena, arg.value);
                    }
                }
            }
            v.visit_stmt(arena, stmt);
        }
        StmtKind::VarDecl {
            pattern,
            type_ann: _,
            value,
            ..
        } => {
            v.visit_pattern(arena, pattern);
            if let Some(expr) = value {
                v.visit_expr(arena, expr);
            }
        }
        StmtKind::Assign { target, value, .. } => {
            v.visit_expr(arena, target);
            v.visit_expr(arena, value);
        }
        StmtKind::FnDef(fn_def) => {
            for p in arena.params(fn_def.params) {
                if let Some(default) = p.default {
                    v.visit_expr(arena, default);
                }
            }
            v.visit_block(arena, &fn_def.body);
        }
        StmtKind::ModelDef(model) => {
            for p in arena.params(model.params) {
                if let Some(default) = p.default {
                    v.visit_expr(arena, default);
                }
            }
            for member in arena.model_members(model.members) {
                match member {
                    ModelMember::LayerDecl {
                        init, decorators, ..
                    } => {
                        for dec in arena.decorators(*decorators) {
                            if let Some(args) = dec.args {
                                for arg in arena.args(args) {
                                    v.visit_expr(arena, arg.value);
                                }
                            }
                        }
                        if let Some(expr) = init {
                            v.visit_expr(arena, *expr);
                        }
                    }
                    ModelMember::Method(fn_def, decorators) => {
                        for dec in arena.decorators(*decorators) {
                            if let Some(args) = dec.args {
                                for arg in arena.args(args) {
                                    v.visit_expr(arena, arg.value);
                                }
                            }
                        }
                        for p in arena.params(fn_def.params) {
                            if let Some(default) = p.default {
                                v.visit_expr(arena, default);
                            }
                        }
                        v.visit_block(arena, &fn_def.body);
                    }
                }
            }
        }
        StmtKind::StructDef(s) => {
            for field in arena.struct_fields(s.fields) {
                if let Some(expr) = field.default {
                    v.visit_expr(arena, expr);
                }
            }
        }
        StmtKind::EnumDef(e) => {
            for variant in arena.enum_variants(e.variants) {
                if let Some(expr) = variant.value {
                    v.visit_expr(arena, expr);
                }
            }
        }
        StmtKind::TrainBlock(tb) => {
            for arg in arena.args(tb.config) {
                v.visit_expr(arena, arg.value);
            }
            for section in arena.train_sections(tb.sections) {
                walk_train_section(v, arena, section);
            }
        }
        StmtKind::DistillBlock(db) => {
            for arg in arena.args(db.config) {
                v.visit_expr(arena, arg.value);
            }
            for arg in arena.args(db.loss) {
                v.visit_expr(arena, arg.value);
            }
            for section in arena.train_sections(db.sections) {
                walk_train_section(v, arena, section);
            }
        }
        StmtKind::KernelDef(kd) => {
            for p in arena.params(kd.params) {
                if let Some(default) = p.default {
                    v.visit_expr(arena, default);
                }
            }
            v.visit_block(arena, &kd.body);
        }
        StmtKind::DatasetDef(dd) => {
            v.visit_expr(arena, dd.source);
            for kv in arena.kvs(dd.body) {
                v.visit_expr(arena, kv.value);
            }
        }
        StmtKind::DatatypeDef(dt) => {
            for method in arena.datatype_methods(dt.methods) {
                for p in arena.params(method.params) {
                    if let Some(default) = p.default {
                        v.visit_expr(arena, default);
                    }
                }
                for &s in arena.stmts(method.body) {
                    v.visit_stmt(arena, s);
                }
            }
        }
        StmtKind::ServeBlock(sb) => {
            for cfg in arena.serve_configs(sb.config) {
                v.visit_expr(arena, cfg.value);
            }
            for sub in arena.serve_sub_blocks(sb.sub_blocks) {
                for cfg in arena.serve_configs(sub.entries) {
                    v.visit_expr(arena, cfg.value);
                }
            }
            for ep in arena.endpoints(sb.endpoints) {
                v.visit_block(arena, &ep.body);
            }
        }
        StmtKind::GradBlock(gb) => {
            if let Some(pat) = gb.outputs {
                v.visit_pattern(arena, pat);
            }
            v.visit_expr(arena, gb.targets);
            v.visit_block(arena, &gb.body);
        }
        StmtKind::If {
            condition,
            then_block,
            elif_clauses,
            else_block,
        } => {
            v.visit_expr(arena, condition);
            v.visit_block(arena, &then_block);
            for (cond, block) in arena.elifs(elif_clauses) {
                v.visit_expr(arena, *cond);
                v.visit_block(arena, block);
            }
            if let Some(block) = else_block {
                v.visit_block(arena, &block);
            }
        }
        StmtKind::For {
            pattern,
            iterable,
            body,
        } => {
            v.visit_pattern(arena, pattern);
            v.visit_expr(arena, iterable);
            v.visit_block(arena, &body);
        }
        StmtKind::While { condition, body } => {
            v.visit_expr(arena, condition);
            v.visit_block(arena, &body);
        }
        StmtKind::WhileLet {
            pattern,
            expr,
            body,
        } => {
            v.visit_pattern(arena, pattern);
            v.visit_expr(arena, expr);
            v.visit_block(arena, &body);
        }
        StmtKind::Match { subject, arms } => {
            v.visit_expr(arena, subject);
            for arm in arena.match_arms(arms) {
                v.visit_pattern(arena, arm.pattern);
                if let Some(guard) = arm.guard {
                    v.visit_expr(arena, guard);
                }
                v.visit_block(arena, &arm.body);
            }
        }
        StmtKind::Return(expr) => {
            if let Some(e) = expr {
                v.visit_expr(arena, e);
            }
        }
        StmtKind::Fail(expr) => v.visit_expr(arena, expr),
        StmtKind::Provide { providers, body } => {
            for p in arena.providers(providers) {
                for arg in arena.args(p.args) {
                    v.visit_expr(arena, arg.value);
                }
            }
            v.visit_block(arena, &body);
        }
        StmtKind::WithGrad { body, .. } => v.visit_block(arena, &body),
        StmtKind::Expr(expr) => v.visit_expr(arena, expr),
        StmtKind::QuantBlock(_)
        | StmtKind::Break
        | StmtKind::Continue
        | StmtKind::Import(_)
        | StmtKind::FromImport(_) => {}
    }
}

fn walk_train_section(v: &mut dyn Visitor, arena: &AstArena, section: &TrainSection) {
    match section {
        TrainSection::Data(stmts) => {
            for &s in arena.stmts(*stmts) {
                v.visit_stmt(arena, s);
            }
        }
        TrainSection::Callbacks(cbs) => {
            for cb in arena.callbacks(*cbs) {
                v.visit_block(arena, &cb.body);
            }
        }
        TrainSection::Optimizer(expr)
        | TrainSection::Scheduler(expr)
        | TrainSection::Distribute(expr) => v.visit_expr(arena, *expr),
        TrainSection::Step { body, .. } | TrainSection::Eval { body, .. } => {
            v.visit_block(arena, body);
        }
        TrainSection::Stmt(stmt) => v.visit_stmt(arena, *stmt),
    }
}

pub fn walk_expr(v: &mut dyn Visitor, arena: &AstArena, expr: ExprId) {
    match *arena.expr_kind(expr) {
        ExprKind::FString(parts) => {
            for part in arena.fstring_parts(parts) {
                if let FStringPart::Expr(e) = part {
                    v.visit_expr(arena, *e);
                }
            }
        }
        ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
            for &item in arena.exprs(items) {
                v.visit_expr(arena, item);
            }
        }
        ExprKind::DictLiteral(entries) => {
            for &(k, val) in arena.pair_exprs(entries) {
                v.visit_expr(arena, k);
                v.visit_expr(arena, val);
            }
        }
        ExprKind::ListComp {
            element,
            generators,
        } => {
            v.visit_expr(arena, element);
            for comp_gen in arena.comp_gens(generators) {
                v.visit_pattern(arena, comp_gen.pattern);
                v.visit_expr(arena, comp_gen.iterable);
                for &cond in arena.exprs(comp_gen.conditions) {
                    v.visit_expr(arena, cond);
                }
            }
        }
        ExprKind::BinaryOp { left, right, .. } | ExprKind::Pipe { left, right } => {
            v.visit_expr(arena, left);
            v.visit_expr(arena, right);
        }
        ExprKind::UnaryOp { operand, .. }
        | ExprKind::MemberAccess {
            object: operand, ..
        }
        | ExprKind::Paren(operand)
        | ExprKind::TryPropagate(operand) => {
            v.visit_expr(arena, operand);
        }
        ExprKind::Catch { expr, arms } => {
            v.visit_expr(arena, expr);
            for arm in arena.catch_arms(arms) {
                v.visit_pattern(arena, arm.pattern);
                v.visit_expr(arena, arm.body);
            }
        }
        ExprKind::Coalesce { lhs, rhs } => {
            v.visit_expr(arena, lhs);
            v.visit_expr(arena, rhs);
        }
        ExprKind::Subscript { object, index } => {
            v.visit_expr(arena, object);
            walk_subscript(v, arena, index);
        }
        ExprKind::Call { callee, args } => {
            v.visit_expr(arena, callee);
            for arg in arena.args(args) {
                v.visit_expr(arena, arg.value);
            }
        }
        ExprKind::Lambda { body, .. } => v.visit_expr(arena, body),
        ExprKind::IfExpr {
            condition,
            then_expr,
            else_expr,
        } => {
            v.visit_expr(arena, condition);
            v.visit_expr(arena, then_expr);
            v.visit_expr(arena, else_expr);
        }
        ExprKind::BlockExpr(block) => v.visit_block(arena, &block),
        ExprKind::Range { start, end, .. } => {
            if let Some(s) = start {
                v.visit_expr(arena, s);
            }
            if let Some(e) = end {
                v.visit_expr(arena, e);
            }
        }
        ExprKind::IntLiteral(_)
        | ExprKind::FloatLiteral(_)
        | ExprKind::StringLiteral(_)
        | ExprKind::BoolLiteral(_)
        | ExprKind::NoneLiteral
        | ExprKind::Ident(_)
        | ExprKind::SelfRef
        | ExprKind::Error => {}
    }
}

fn walk_subscript(v: &mut dyn Visitor, arena: &AstArena, id: SubscriptId) {
    match *arena.subscript(id) {
        SubscriptKind::Index(e) => v.visit_expr(arena, e),
        SubscriptKind::Slice { lower, upper, step } => {
            if let Some(e) = lower {
                v.visit_expr(arena, e);
            }
            if let Some(e) = upper {
                v.visit_expr(arena, e);
            }
            if let Some(e) = step {
                v.visit_expr(arena, e);
            }
        }
        SubscriptKind::MultiDim(subs) => {
            for &s in arena.subscript_slice(subs) {
                walk_subscript(v, arena, s);
            }
        }
    }
}

/// Convenience helper for visiting device index expressions if present.
pub fn walk_device(v: &mut dyn Visitor, arena: &AstArena, dev: &DeviceExpr) {
    if let DeviceExpr::Cuda(Some(e)) | DeviceExpr::Rocm(Some(e)) = dev {
        v.visit_expr(arena, *e);
    }
}
