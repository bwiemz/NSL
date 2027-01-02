use serde::Serialize;

use crate::arena::{
    ArgSlice, CatchArmSlice, CompGeneratorSlice, ExprId, ExprSlice, FStringPartSlice,
    LambdaParamSlice, PairExprSlice, PatternId, StrId, SubscriptId, SubscriptSlice, TypeExprId,
};
use crate::operator::{BinOp, UnaryOp};
use crate::stmt::Block;
use crate::{Span, Symbol};

#[derive(Debug, Clone, Copy, Serialize)]
pub enum ExprKind {
    // Literals
    IntLiteral(i64),
    FloatLiteral(f64),
    StringLiteral(StrId),
    FString(FStringPartSlice),
    BoolLiteral(bool),
    NoneLiteral,

    // Collections
    ListLiteral(ExprSlice),
    TupleLiteral(ExprSlice),
    DictLiteral(PairExprSlice),
    ListComp {
        element: ExprId,
        generators: CompGeneratorSlice,
    },

    // Identifiers & self
    Ident(Symbol),
    SelfRef,

    // Operations
    BinaryOp {
        left: ExprId,
        op: BinOp,
        right: ExprId,
    },
    UnaryOp {
        op: UnaryOp,
        operand: ExprId,
    },
    Pipe {
        left: ExprId,
        right: ExprId,
    },

    // Access & Calls
    MemberAccess {
        object: ExprId,
        member: Symbol,
    },
    Subscript {
        object: ExprId,
        index: SubscriptId,
    },
    Call {
        callee: ExprId,
        args: ArgSlice,
    },

    // Functions & Control
    Lambda {
        params: LambdaParamSlice,
        body: ExprId,
    },
    IfExpr {
        condition: ExprId,
        then_expr: ExprId,
        else_expr: ExprId,
    },
    BlockExpr(Block),

    // Ranges
    Range {
        start: Option<ExprId>,
        end: Option<ExprId>,
        inclusive: bool,
    },

    // Grouping
    Paren(ExprId),

    // Error / optional propagation and handling
    TryPropagate(ExprId),
    Catch {
        expr: ExprId,
        arms: CatchArmSlice,
    },
    Coalesce {
        lhs: ExprId,
        rhs: ExprId,
    },

    // Error recovery node
    Error,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct CatchArm {
    pub pattern: PatternId,
    pub body: ExprId,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum FStringPart {
    Text(StrId),
    Expr(ExprId),
    /// Format specification after `:` inside `{expr:spec}`, e.g. `.4f`.
    Spec(StrId),
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum SubscriptKind {
    Index(ExprId),
    Slice {
        lower: Option<ExprId>,
        upper: Option<ExprId>,
        step: Option<ExprId>,
    },
    MultiDim(SubscriptSlice),
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Arg {
    pub name: Option<Symbol>,
    pub value: ExprId,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct LambdaParam {
    pub name: Symbol,
    pub type_ann: Option<TypeExprId>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct CompGenerator {
    pub pattern: PatternId,
    pub iterable: ExprId,
    pub conditions: ExprSlice,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct MatchArm {
    pub pattern: PatternId,
    pub guard: Option<ExprId>,
    pub body: Block,
    pub span: Span,
}
