use serde::Serialize;

use crate::arena::{
    ArgSlice, DecoratorSlice, ElifSlice, ExprId, MatchArmSlice, PatternId, ProviderSlice, StmtId,
    StmtSlice, TypeExprId,
};
use crate::block::{
    DatasetDef, DatatypeDef, DistillBlock, GradBlock, KernelDef, QuantBlock, ServeBlock, TrainBlock,
};
use crate::decl::{EnumDef, FnDef, FromImportStmt, ImportStmt, ModelDef, StructDef};
use crate::operator::AssignOp;
use crate::{Span, Symbol};

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Provider {
    pub name: Symbol,
    pub args: ArgSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Block {
    pub stmts: StmtSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum StmtKind {
    /// Decorated statement (`@deco1\n@deco2\nfn/model/kernel ...`)
    Decorated {
        decorators: DecoratorSlice,
        stmt: StmtId,
    },

    // Bindings
    VarDecl {
        is_const: bool,
        pattern: PatternId,
        type_ann: Option<TypeExprId>,
        value: Option<ExprId>,
    },
    Assign {
        target: ExprId,
        op: AssignOp,
        value: ExprId,
    },

    // Definitions
    FnDef(FnDef),
    ModelDef(ModelDef),
    StructDef(StructDef),
    EnumDef(EnumDef),

    // Domain blocks (first-class NSL constructs)
    TrainBlock(TrainBlock),
    DistillBlock(DistillBlock),
    QuantBlock(QuantBlock),
    KernelDef(KernelDef),
    DatasetDef(DatasetDef),
    DatatypeDef(DatatypeDef),
    ServeBlock(ServeBlock),
    GradBlock(GradBlock),

    // Control flow
    If {
        condition: ExprId,
        then_block: Block,
        elif_clauses: ElifSlice,
        else_block: Option<Block>,
    },
    For {
        pattern: PatternId,
        iterable: ExprId,
        body: Block,
    },
    While {
        condition: ExprId,
        body: Block,
    },
    WhileLet {
        pattern: PatternId,
        expr: ExprId,
        body: Block,
    },
    Match {
        subject: ExprId,
        arms: MatchArmSlice,
    },
    Return(Option<ExprId>),
    Fail(ExprId),
    Break,
    Continue,

    // Capability & AD scopes
    Provide {
        providers: ProviderSlice,
        body: Block,
    },
    WithGrad {
        enabled: bool,
        body: Block,
    },

    // Imports
    Import(ImportStmt),
    FromImport(FromImportStmt),

    // Expression statement
    Expr(ExprId),
}
