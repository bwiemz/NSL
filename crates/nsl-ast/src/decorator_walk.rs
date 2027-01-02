//! Single-pass collector of every [`Decorator`] in a [`Module`].

use crate::arena::{AstArena, StmtId};
use crate::block::TrainSection;
use crate::decl::{Decorator, ModelMember};
use crate::stmt::{Block, StmtKind};
use crate::{Module, Span};

/// What construct a decorator sits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoratorHost {
    Fn,
    Model,
    ModelLayer,
    ModelMethod,
    Struct,
    Enum,
    Kernel,
    VarDecl,
    Train,
    Distill,
    Quant,
    Dataset,
    Datatype,
    Serve,
    Other,
}

impl DecoratorHost {
    /// Human-readable construct name for error messages.
    pub fn describe(self) -> &'static str {
        match self {
            DecoratorHost::Fn => "fn",
            DecoratorHost::Model => "model",
            DecoratorHost::ModelLayer => "model layer",
            DecoratorHost::ModelMethod => "model method",
            DecoratorHost::Struct => "struct",
            DecoratorHost::Enum => "enum",
            DecoratorHost::Kernel => "kernel",
            DecoratorHost::VarDecl => "binding",
            DecoratorHost::Train => "train block",
            DecoratorHost::Distill => "distill block",
            DecoratorHost::Quant => "quant block",
            DecoratorHost::Dataset => "dataset",
            DecoratorHost::Datatype => "datatype",
            DecoratorHost::Serve => "serve block",
            DecoratorHost::Other => "statement",
        }
    }

    fn from_stmt(arena: &AstArena, stmt: StmtId) -> Self {
        match *arena.stmt_kind(stmt) {
            StmtKind::Decorated { stmt, .. } => Self::from_stmt(arena, stmt),
            StmtKind::FnDef(_) => DecoratorHost::Fn,
            StmtKind::ModelDef(_) => DecoratorHost::Model,
            StmtKind::StructDef(_) => DecoratorHost::Struct,
            StmtKind::EnumDef(_) => DecoratorHost::Enum,
            StmtKind::KernelDef(_) => DecoratorHost::Kernel,
            StmtKind::VarDecl { .. } => DecoratorHost::VarDecl,
            StmtKind::TrainBlock(_) => DecoratorHost::Train,
            StmtKind::DistillBlock(_) => DecoratorHost::Distill,
            StmtKind::QuantBlock(_) => DecoratorHost::Quant,
            StmtKind::DatasetDef(_) => DecoratorHost::Dataset,
            StmtKind::DatatypeDef(_) => DecoratorHost::Datatype,
            StmtKind::ServeBlock(_) => DecoratorHost::Serve,
            _ => DecoratorHost::Other,
        }
    }
}

/// One decorator occurrence together with the construct it decorates.
#[derive(Debug, Clone, Copy)]
pub struct DecoratorUse<'a> {
    pub deco: &'a Decorator,
    pub host: DecoratorHost,
    pub span: Span,
}

/// Collect every [`Decorator`] anywhere in `module`, in source order.
pub fn collect_decorators(module: &Module) -> Vec<DecoratorUse<'_>> {
    let mut out = Vec::new();
    for &s in module.stmts() {
        visit_stmt(&module.arena, s, &mut out);
    }
    out
}

fn visit_block<'a>(arena: &'a AstArena, block: &Block, out: &mut Vec<DecoratorUse<'a>>) {
    for &s in arena.stmts(block.stmts) {
        visit_stmt(arena, s, out);
    }
}

fn visit_stmt<'a>(arena: &'a AstArena, stmt: StmtId, out: &mut Vec<DecoratorUse<'a>>) {
    match *arena.stmt_kind(stmt) {
        StmtKind::Decorated { decorators, stmt } => {
            let host = DecoratorHost::from_stmt(arena, stmt);
            let span = arena.stmt_span(stmt);
            for deco in arena.decorators(decorators) {
                out.push(DecoratorUse { deco, host, span });
            }
            visit_stmt(arena, stmt, out);
        }
        StmtKind::FnDef(f) => visit_block(arena, &f.body, out),
        StmtKind::ModelDef(m) => {
            for member in arena.model_members(m.members) {
                match member {
                    ModelMember::LayerDecl {
                        decorators, span, ..
                    } => {
                        for deco in arena.decorators(*decorators) {
                            out.push(DecoratorUse {
                                deco,
                                host: DecoratorHost::ModelLayer,
                                span: *span,
                            });
                        }
                    }
                    ModelMember::Method(f, decorators) => {
                        for deco in arena.decorators(*decorators) {
                            out.push(DecoratorUse {
                                deco,
                                host: DecoratorHost::ModelMethod,
                                span: f.span,
                            });
                        }
                        visit_block(arena, &f.body, out);
                    }
                }
            }
        }
        StmtKind::KernelDef(k) => {
            for deco in arena.decorators(k.decorators) {
                out.push(DecoratorUse {
                    deco,
                    host: DecoratorHost::Kernel,
                    span: k.span,
                });
            }
            visit_block(arena, &k.body, out);
        }
        StmtKind::TrainBlock(t) => {
            for sec in arena.train_sections(t.sections) {
                visit_train_section(arena, sec, out);
            }
        }
        StmtKind::DistillBlock(d) => {
            for sec in arena.train_sections(d.sections) {
                visit_train_section(arena, sec, out);
            }
        }
        StmtKind::DatatypeDef(dt) => {
            for m in arena.datatype_methods(dt.methods) {
                for &s in arena.stmts(m.body) {
                    visit_stmt(arena, s, out);
                }
            }
        }
        StmtKind::ServeBlock(sb) => {
            for ep in arena.endpoints(sb.endpoints) {
                visit_block(arena, &ep.body, out);
            }
        }
        StmtKind::GradBlock(g) => visit_block(arena, &g.body, out),
        StmtKind::If {
            then_block,
            elif_clauses,
            else_block,
            ..
        } => {
            visit_block(arena, &then_block, out);
            for (_, b) in arena.elifs(elif_clauses) {
                visit_block(arena, b, out);
            }
            if let Some(b) = else_block {
                visit_block(arena, &b, out);
            }
        }
        StmtKind::For { body, .. }
        | StmtKind::While { body, .. }
        | StmtKind::WhileLet { body, .. }
        | StmtKind::Provide { body, .. }
        | StmtKind::WithGrad { body, .. } => visit_block(arena, &body, out),
        StmtKind::Match { arms, .. } => {
            for arm in arena.match_arms(arms) {
                visit_block(arena, &arm.body, out);
            }
        }
        _ => {}
    }
}

fn visit_train_section<'a>(
    arena: &'a AstArena,
    sec: &TrainSection,
    out: &mut Vec<DecoratorUse<'a>>,
) {
    match sec {
        TrainSection::Data(stmts) => {
            for &s in arena.stmts(*stmts) {
                visit_stmt(arena, s, out);
            }
        }
        TrainSection::Callbacks(cbs) => {
            for cb in arena.callbacks(*cbs) {
                visit_block(arena, &cb.body, out);
            }
        }
        TrainSection::Step { body, .. } | TrainSection::Eval { body, .. } => {
            visit_block(arena, body, out);
        }
        TrainSection::Stmt(s) => visit_stmt(arena, *s, out),
        TrainSection::Optimizer(_)
        | TrainSection::Scheduler(_)
        | TrainSection::Distribute(_) => {}
    }
}
