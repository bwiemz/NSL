pub mod arena;
pub mod block;
pub mod decl;
pub mod decorator_walk;
pub mod expr;
pub mod operator;
pub mod pattern;
pub mod stmt;
pub mod types;
pub mod visitor;

use std::sync::atomic::{AtomicU32, Ordering};

pub use nsl_errors::Span;
use serde::{Deserialize, Serialize};

pub use arena::{
    ArgSlice, AstArena, AstSlice, CallbackSlice, CompGeneratorSlice, DatatypeMethodSlice,
    DecoratorSlice, DimSlice, ElifSlice, EndpointSlice, EnumVariantSlice, ExprId, ExprSlice,
    FStringPartSlice, ImportItemSlice, KeyValueSlice, LambdaParamSlice, MatchArmSlice,
    ModelMemberSlice, PairExprSlice, ParamSlice, PatternId, PatternSlice, ServeConfigSlice,
    ServeSubBlockSlice, StmtId, StmtSlice, StrId, StrSlice, StructFieldSlice, SubscriptId,
    SubscriptSlice, SymbolSlice, TrainSectionSlice, TypeExprId, TypeExprSlice,
};

/// Interned string symbol. Wraps `string_interner::DefaultSymbol` with `Serialize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Symbol(pub string_interner::DefaultSymbol);

impl Serialize for Symbol {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use string_interner::Symbol as _;
        serializer.serialize_u64(self.0.to_usize() as u64)
    }
}

impl From<string_interner::DefaultSymbol> for Symbol {
    fn from(s: string_interner::DefaultSymbol) -> Self {
        Symbol(s)
    }
}

/// Unique ID for AST nodes (used for side-tables like inferred types).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NodeId(pub u32);

static NEXT_NODE_ID: AtomicU32 = AtomicU32::new(0);

impl NodeId {
    pub fn next() -> Self {
        NodeId(NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed))
    }

    pub fn dummy() -> Self {
        NodeId(u32::MAX)
    }
}

/// A parsed NSL source file (a module) backed by a flat [`AstArena`].
#[derive(Debug, Clone, Serialize)]
pub struct Module {
    pub arena: AstArena,
    pub stmts: StmtSlice,
    pub span: Span,
}

impl Module {
    pub fn new(arena: AstArena, stmts: StmtSlice, span: Span) -> Self {
        Self { arena, stmts, span }
    }

    #[inline]
    pub fn stmts(&self) -> &[StmtId] {
        self.arena.stmts(self.stmts)
    }
}
