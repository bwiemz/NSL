use serde::Serialize;

use crate::arena::{
    ArgSlice, CallbackSlice, DatatypeMethodSlice, DecoratorSlice, EndpointSlice, ExprId,
    KeyValueSlice, ParamSlice, PatternId, ServeConfigSlice, ServeSubBlockSlice, StmtId, StmtSlice,
    StrSlice, TrainSectionSlice, TypeExprId,
};
use crate::stmt::Block;
use crate::{Span, Symbol};

#[derive(Debug, Clone, Copy, Serialize)]
pub struct TrainBlock {
    pub config: ArgSlice,
    pub sections: TrainSectionSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum TrainSection {
    Data(StmtSlice),
    Callbacks(CallbackSlice),
    Optimizer(ExprId),
    Scheduler(ExprId),
    Distribute(ExprId),
    Step { param: Symbol, body: Block },
    Eval { param: Symbol, body: Block },
    /// General statement inside a train block
    Stmt(StmtId),
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct CallbackDef {
    pub name: Symbol,
    pub params: ParamSlice,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct DistillBlock {
    pub config: ArgSlice,
    pub sections: TrainSectionSlice,
    pub loss: ArgSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct GradBlock {
    pub outputs: Option<PatternId>,
    pub targets: ExprId,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct QuantBlock {
    pub name: Symbol,
    pub source: Symbol,
    pub default_dtype: Option<QuantDtype>,
    pub default_granularity: Option<QuantGranularity>,
    pub exclude: StrSlice,
    pub calibration: Option<CalibrationConfig>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum QuantDtype {
    Int4,
    Int8,
    Fp8E4m3,
    Awq4,
    Gptq4,
    Gptq8,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum QuantGranularity {
    PerTensor,
    PerChannel(i64),
    PerGroup(i64, i64),
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct CalibrationConfig {
    pub data: Symbol,
    pub samples: i64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct KernelDef {
    pub name: Symbol,
    pub params: ParamSlice,
    pub return_type: Option<TypeExprId>,
    pub body: Block,
    pub decorators: DecoratorSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct KeyValueEntry {
    pub key: Symbol,
    pub value: ExprId,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct DatasetDef {
    pub name: Symbol,
    pub source: ExprId,
    pub body: KeyValueSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct DatatypeDef {
    pub name: Symbol,
    pub bits: Option<u8>,
    pub block_size: Option<u32>,
    pub methods: DatatypeMethodSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct DatatypeMethod {
    pub kind: DatatypeMethodKind,
    pub params: ParamSlice,
    pub return_type: Option<TypeExprId>,
    pub body: StmtSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DatatypeMethodKind {
    Pack,
    Unpack,
}

/// WRGA block configuration resolved from `@wrga(...)` decorator.
#[derive(Debug, Clone, Serialize)]
pub struct WrgaBlock {
    pub mode: WrgaMode,
    pub budget: Option<i64>,
    pub target: Option<Symbol>,
    pub layers: Vec<String>,
    pub adapter: Option<Symbol>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum WrgaMode {
    Auto,
    Manual,
    Hybrid,
}

impl WrgaMode {
    pub fn as_str(self) -> &'static str {
        match self {
            WrgaMode::Auto => "auto",
            WrgaMode::Manual => "manual",
            WrgaMode::Hybrid => "hybrid",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(WrgaMode::Auto),
            "manual" => Some(WrgaMode::Manual),
            "hybrid" => Some(WrgaMode::Hybrid),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ServeBlock {
    pub name: Symbol,
    pub config: ServeConfigSlice,
    pub sub_blocks: ServeSubBlockSlice,
    pub endpoints: EndpointSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ServeConfigEntry {
    pub key: Symbol,
    pub type_ann: Option<TypeExprId>,
    pub value: ExprId,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ServeSubBlock {
    pub key: Symbol,
    pub entries: ServeConfigSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct EndpointDef {
    pub name: Symbol,
    pub params: ParamSlice,
    pub return_type: Option<TypeExprId>,
    pub body: Block,
    pub span: Span,
}
