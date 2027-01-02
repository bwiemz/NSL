use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::block::{
    CallbackDef, DatatypeMethod, EndpointDef, KeyValueEntry, ServeConfigEntry, ServeSubBlock,
    TrainSection,
};
use crate::decl::{
    Decorator, EnumVariant, FnDef, ImportItem, ImportItems, ModelMember, Param, StructField,
};
use crate::expr::{
    Arg, CatchArm, CompGenerator, ExprKind, FStringPart, LambdaParam, MatchArm, SubscriptKind,
};
use crate::pattern::PatternKind;
use crate::stmt::{Block, Provider, StmtKind};
use crate::types::{DeviceExpr, DimExpr, TypeExprKind};
use crate::{NodeId, Span, Symbol};

/// Interned string-literal handle stored inside [`AstArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StrId(pub u32);

/// Index into [`AstArena`]'s expression SoA tables (`expr_ids`, `expr_kinds`, `expr_spans`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExprId(pub u32);

/// Index into [`AstArena`]'s statement SoA tables (`stmt_ids`, `stmt_kinds`, `stmt_spans`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StmtId(pub u32);

/// Index into [`AstArena`]'s type-expression SoA tables (`type_ids`, `type_kinds`, `type_spans`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TypeExprId(pub u32);

/// Index into [`AstArena`]'s pattern SoA tables (`pattern_ids`, `pattern_kinds`, `pattern_spans`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PatternId(pub u32);

/// Index into [`AstArena`]'s subscript table (`subscripts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SubscriptId(pub u32);

/// Compact `(start, len)` range referencing a contiguous sub-slice inside an [`AstArena`] pool.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AstSlice<T> {
    pub start: u32,
    pub len: u32,
    #[serde(skip)]
    _marker: PhantomData<fn() -> T>,
}

impl<T> fmt::Debug for AstSlice<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AstSlice")
            .field("start", &self.start)
            .field("len", &self.len)
            .finish()
    }
}

impl<T> AstSlice<T> {
    pub const EMPTY: Self = Self {
        start: 0,
        len: 0,
        _marker: PhantomData,
    };

    pub const fn empty() -> Self {
        Self::EMPTY
    }

    pub const fn new(start: u32, len: u32) -> Self {
        Self {
            start,
            len,
            _marker: PhantomData,
        }
    }

    pub const fn len(self) -> usize {
        self.len as usize
    }

    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    pub fn as_range(self) -> Range<usize> {
        let start = self.start as usize;
        start..start + self.len as usize
    }
}

pub type ExprSlice = AstSlice<ExprId>;
pub type StmtSlice = AstSlice<StmtId>;
pub type TypeExprSlice = AstSlice<TypeExprId>;
pub type PatternSlice = AstSlice<PatternId>;
pub type SubscriptSlice = AstSlice<SubscriptId>;
pub type ArgSlice = AstSlice<Arg>;
pub type PairExprSlice = AstSlice<(ExprId, ExprId)>;
pub type FStringPartSlice = AstSlice<FStringPart>;
pub type LambdaParamSlice = AstSlice<LambdaParam>;
pub type CompGeneratorSlice = AstSlice<CompGenerator>;
pub type ElifSlice = AstSlice<(ExprId, Block)>;
pub type MatchArmSlice = AstSlice<MatchArm>;
pub type SymbolSlice = AstSlice<Symbol>;
pub type ParamSlice = AstSlice<Param>;
pub type DecoratorSlice = AstSlice<Decorator>;
pub type StructFieldSlice = AstSlice<StructField>;
pub type EnumVariantSlice = AstSlice<EnumVariant>;
pub type ModelMemberSlice = AstSlice<ModelMember>;
pub type ImportItemSlice = AstSlice<ImportItem>;
pub type DimSlice = AstSlice<DimExpr>;
pub type TrainSectionSlice = AstSlice<TrainSection>;
pub type CallbackSlice = AstSlice<CallbackDef>;
pub type KeyValueSlice = AstSlice<KeyValueEntry>;
pub type DatatypeMethodSlice = AstSlice<DatatypeMethod>;
pub type ServeConfigSlice = AstSlice<ServeConfigEntry>;
pub type ServeSubBlockSlice = AstSlice<ServeSubBlock>;
pub type EndpointSlice = AstSlice<EndpointDef>;
pub type StrSlice = AstSlice<StrId>;
pub type CatchArmSlice = AstSlice<CatchArm>;
pub type ProviderSlice = AstSlice<Provider>;

/// Flat Struct-of-Arrays AST arena storing all expressions, statements, types,
/// patterns, child slices, and interned string literals for a module.
#[derive(Clone, Default, Serialize)]
pub struct AstArena {
    // Expressions SoA
    pub expr_ids: Vec<NodeId>,
    pub expr_kinds: Vec<ExprKind>,
    pub expr_spans: Vec<Span>,

    // Statements SoA
    pub stmt_ids: Vec<NodeId>,
    pub stmt_kinds: Vec<StmtKind>,
    pub stmt_spans: Vec<Span>,

    // Type expressions SoA
    pub type_ids: Vec<NodeId>,
    pub type_kinds: Vec<TypeExprKind>,
    pub type_spans: Vec<Span>,

    // Patterns SoA
    pub pattern_ids: Vec<NodeId>,
    pub pattern_kinds: Vec<PatternKind>,
    pub pattern_spans: Vec<Span>,

    // Subscripts
    pub subscripts: Vec<SubscriptKind>,

    // Interned string literals
    pub str_buf: String,
    pub str_ranges: Vec<(u32, u32)>,
    #[serde(skip)]
    str_map: HashMap<String, StrId>,

    // Contiguous child slice pools
    pub expr_pool: Vec<ExprId>,
    pub stmt_pool: Vec<StmtId>,
    pub type_pool: Vec<TypeExprId>,
    pub pattern_pool: Vec<PatternId>,
    pub subscript_pool: Vec<SubscriptId>,
    pub arg_pool: Vec<Arg>,
    pub pair_expr_pool: Vec<(ExprId, ExprId)>,
    pub fstring_part_pool: Vec<FStringPart>,
    pub lambda_param_pool: Vec<LambdaParam>,
    pub comp_gen_pool: Vec<CompGenerator>,
    pub elif_pool: Vec<(ExprId, Block)>,
    pub match_arm_pool: Vec<MatchArm>,
    pub symbol_pool: Vec<Symbol>,
    pub param_pool: Vec<Param>,
    pub decorator_pool: Vec<Decorator>,
    pub struct_field_pool: Vec<StructField>,
    pub enum_variant_pool: Vec<EnumVariant>,
    pub model_member_pool: Vec<ModelMember>,
    pub import_item_pool: Vec<ImportItem>,
    pub dim_pool: Vec<DimExpr>,
    pub train_section_pool: Vec<TrainSection>,
    pub callback_pool: Vec<CallbackDef>,
    pub kv_pool: Vec<KeyValueEntry>,
    pub datatype_method_pool: Vec<DatatypeMethod>,
    pub serve_config_pool: Vec<ServeConfigEntry>,
    pub serve_sub_block_pool: Vec<ServeSubBlock>,
    pub endpoint_pool: Vec<EndpointDef>,
    pub str_id_pool: Vec<StrId>,
    pub catch_arm_pool: Vec<CatchArm>,
    pub provider_pool: Vec<Provider>,

    /// Per-arena sequential NodeId allocator (keeps `TypeMap` dense per file).
    next_node_id: u32,
}

impl fmt::Debug for AstArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AstArena")
            .field("expr_ids", &self.expr_ids)
            .field("expr_kinds", &self.expr_kinds)
            .field("expr_spans", &self.expr_spans)
            .field("stmt_ids", &self.stmt_ids)
            .field("stmt_kinds", &self.stmt_kinds)
            .field("stmt_spans", &self.stmt_spans)
            .field("type_ids", &self.type_ids)
            .field("type_kinds", &self.type_kinds)
            .field("type_spans", &self.type_spans)
            .field("pattern_ids", &self.pattern_ids)
            .field("pattern_kinds", &self.pattern_kinds)
            .field("pattern_spans", &self.pattern_spans)
            .field("subscripts", &self.subscripts)
            .field("str_buf", &self.str_buf)
            .field("str_ranges", &self.str_ranges)
            .field("expr_pool", &self.expr_pool)
            .field("stmt_pool", &self.stmt_pool)
            .field("type_pool", &self.type_pool)
            .field("pattern_pool", &self.pattern_pool)
            .field("subscript_pool", &self.subscript_pool)
            .field("arg_pool", &self.arg_pool)
            .field("pair_expr_pool", &self.pair_expr_pool)
            .field("fstring_part_pool", &self.fstring_part_pool)
            .field("lambda_param_pool", &self.lambda_param_pool)
            .field("comp_gen_pool", &self.comp_gen_pool)
            .field("elif_pool", &self.elif_pool)
            .field("match_arm_pool", &self.match_arm_pool)
            .field("symbol_pool", &self.symbol_pool)
            .field("param_pool", &self.param_pool)
            .field("decorator_pool", &self.decorator_pool)
            .field("struct_field_pool", &self.struct_field_pool)
            .field("enum_variant_pool", &self.enum_variant_pool)
            .field("model_member_pool", &self.model_member_pool)
            .field("import_item_pool", &self.import_item_pool)
            .field("dim_pool", &self.dim_pool)
            .field("train_section_pool", &self.train_section_pool)
            .field("callback_pool", &self.callback_pool)
            .field("kv_pool", &self.kv_pool)
            .field("datatype_method_pool", &self.datatype_method_pool)
            .field("serve_config_pool", &self.serve_config_pool)
            .field("serve_sub_block_pool", &self.serve_sub_block_pool)
            .field("endpoint_pool", &self.endpoint_pool)
            .field("str_id_pool", &self.str_id_pool)
            .field("catch_arm_pool", &self.catch_arm_pool)
            .field("provider_pool", &self.provider_pool)
            .field("next_node_id", &self.next_node_id)
            .finish()
    }
}

fn push_slice<T>(pool: &mut Vec<T>, iter: impl IntoIterator<Item = T>) -> AstSlice<T> {
    let start = u32::try_from(pool.len()).expect("AstArena slice pool overflow");
    pool.extend(iter);
    let len = u32::try_from(pool.len() - start as usize).expect("AstArena slice length overflow");
    AstSlice::new(start, len)
}

impl AstArena {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserve a fresh sequential [`NodeId`] in this arena.
    #[inline]
    pub fn alloc_node_id(&mut self) -> NodeId {
        let id = self.next_node_id;
        self.next_node_id = self
            .next_node_id
            .checked_add(1)
            .expect("AstArena NodeId overflow");
        NodeId(id)
    }

    /// Total number of [`NodeId`]s allocated in this arena.
    #[inline]
    pub fn node_count(&self) -> u32 {
        self.next_node_id
    }

    // === String-literal interning ===

    pub fn intern_str(&mut self, s: &str) -> StrId {
        if let Some(&id) = self.str_map.get(s) {
            return id;
        }
        let start = u32::try_from(self.str_buf.len()).expect("AstArena string buffer overflow");
        self.str_buf.push_str(s);
        let end = u32::try_from(self.str_buf.len()).expect("AstArena string buffer overflow");
        let id = StrId(u32::try_from(self.str_ranges.len()).expect("AstArena string table overflow"));
        self.str_ranges.push((start, end));
        self.str_map.insert(s.to_owned(), id);
        id
    }

    #[inline]
    pub fn str(&self, id: StrId) -> &str {
        let (start, end) = self.str_ranges[id.0 as usize];
        &self.str_buf[start as usize..end as usize]
    }

    // === Node allocation ===

    pub fn alloc_expr(&mut self, kind: ExprKind, span: Span) -> ExprId {
        let id = self.alloc_node_id();
        self.alloc_expr_with_id(id, kind, span)
    }

    pub fn alloc_expr_with_id(&mut self, id: NodeId, kind: ExprKind, span: Span) -> ExprId {
        let idx = ExprId(u32::try_from(self.expr_kinds.len()).expect("ExprId overflow"));
        self.expr_ids.push(id);
        self.expr_kinds.push(kind);
        self.expr_spans.push(span);
        idx
    }

    pub fn alloc_stmt(&mut self, kind: StmtKind, span: Span) -> StmtId {
        let id = self.alloc_node_id();
        let idx = StmtId(u32::try_from(self.stmt_kinds.len()).expect("StmtId overflow"));
        self.stmt_ids.push(id);
        self.stmt_kinds.push(kind);
        self.stmt_spans.push(span);
        idx
    }

    pub fn alloc_type(&mut self, kind: TypeExprKind, span: Span) -> TypeExprId {
        let id = self.alloc_node_id();
        let idx = TypeExprId(u32::try_from(self.type_kinds.len()).expect("TypeExprId overflow"));
        self.type_ids.push(id);
        self.type_kinds.push(kind);
        self.type_spans.push(span);
        idx
    }

    pub fn alloc_pattern(&mut self, kind: PatternKind, span: Span) -> PatternId {
        let id = self.alloc_node_id();
        let idx = PatternId(u32::try_from(self.pattern_kinds.len()).expect("PatternId overflow"));
        self.pattern_ids.push(id);
        self.pattern_kinds.push(kind);
        self.pattern_spans.push(span);
        idx
    }

    pub fn alloc_subscript(&mut self, kind: SubscriptKind) -> SubscriptId {
        let idx = SubscriptId(u32::try_from(self.subscripts.len()).expect("SubscriptId overflow"));
        self.subscripts.push(kind);
        idx
    }

    // === Node access ===

    #[inline]
    pub fn expr_id(&self, id: ExprId) -> NodeId {
        self.expr_ids[id.0 as usize]
    }
    #[inline]
    pub fn expr_kind(&self, id: ExprId) -> &ExprKind {
        &self.expr_kinds[id.0 as usize]
    }
    #[inline]
    pub fn expr_kind_mut(&mut self, id: ExprId) -> &mut ExprKind {
        &mut self.expr_kinds[id.0 as usize]
    }
    #[inline]
    pub fn expr_span(&self, id: ExprId) -> Span {
        self.expr_spans[id.0 as usize]
    }

    #[inline]
    pub fn stmt_id(&self, id: StmtId) -> NodeId {
        self.stmt_ids[id.0 as usize]
    }
    #[inline]
    pub fn stmt_kind(&self, id: StmtId) -> &StmtKind {
        &self.stmt_kinds[id.0 as usize]
    }
    #[inline]
    pub fn stmt_kind_mut(&mut self, id: StmtId) -> &mut StmtKind {
        &mut self.stmt_kinds[id.0 as usize]
    }
    #[inline]
    pub fn stmt_span(&self, id: StmtId) -> Span {
        self.stmt_spans[id.0 as usize]
    }

    #[inline]
    pub fn type_id(&self, id: TypeExprId) -> NodeId {
        self.type_ids[id.0 as usize]
    }
    #[inline]
    pub fn type_kind(&self, id: TypeExprId) -> &TypeExprKind {
        &self.type_kinds[id.0 as usize]
    }
    #[inline]
    pub fn type_kind_mut(&mut self, id: TypeExprId) -> &mut TypeExprKind {
        &mut self.type_kinds[id.0 as usize]
    }
    #[inline]
    pub fn type_span(&self, id: TypeExprId) -> Span {
        self.type_spans[id.0 as usize]
    }

    #[inline]
    pub fn pattern_id(&self, id: PatternId) -> NodeId {
        self.pattern_ids[id.0 as usize]
    }
    #[inline]
    pub fn pattern_kind(&self, id: PatternId) -> &PatternKind {
        &self.pattern_kinds[id.0 as usize]
    }
    #[inline]
    pub fn pattern_kind_mut(&mut self, id: PatternId) -> &mut PatternKind {
        &mut self.pattern_kinds[id.0 as usize]
    }
    #[inline]
    pub fn pattern_span(&self, id: PatternId) -> Span {
        self.pattern_spans[id.0 as usize]
    }

    #[inline]
    pub fn subscript(&self, id: SubscriptId) -> &SubscriptKind {
        &self.subscripts[id.0 as usize]
    }
    #[inline]
    pub fn subscript_mut(&mut self, id: SubscriptId) -> &mut SubscriptKind {
        &mut self.subscripts[id.0 as usize]
    }

    // === Slice allocators & readers ===

    pub fn alloc_exprs(&mut self, iter: impl IntoIterator<Item = ExprId>) -> ExprSlice {
        push_slice(&mut self.expr_pool, iter)
    }
    #[inline]
    pub fn exprs(&self, s: ExprSlice) -> &[ExprId] {
        &self.expr_pool[s.as_range()]
    }
    #[inline]
    pub fn exprs_mut(&mut self, s: ExprSlice) -> &mut [ExprId] {
        &mut self.expr_pool[s.as_range()]
    }

    pub fn alloc_stmts(&mut self, iter: impl IntoIterator<Item = StmtId>) -> StmtSlice {
        push_slice(&mut self.stmt_pool, iter)
    }
    #[inline]
    pub fn stmts(&self, s: StmtSlice) -> &[StmtId] {
        &self.stmt_pool[s.as_range()]
    }
    #[inline]
    pub fn stmts_mut(&mut self, s: StmtSlice) -> &mut [StmtId] {
        &mut self.stmt_pool[s.as_range()]
    }

    pub fn alloc_types(&mut self, iter: impl IntoIterator<Item = TypeExprId>) -> TypeExprSlice {
        push_slice(&mut self.type_pool, iter)
    }
    #[inline]
    pub fn types(&self, s: TypeExprSlice) -> &[TypeExprId] {
        &self.type_pool[s.as_range()]
    }

    pub fn alloc_patterns(&mut self, iter: impl IntoIterator<Item = PatternId>) -> PatternSlice {
        push_slice(&mut self.pattern_pool, iter)
    }
    #[inline]
    pub fn patterns(&self, s: PatternSlice) -> &[PatternId] {
        &self.pattern_pool[s.as_range()]
    }

    pub fn alloc_subscripts(&mut self, iter: impl IntoIterator<Item = SubscriptId>) -> SubscriptSlice {
        push_slice(&mut self.subscript_pool, iter)
    }
    #[inline]
    pub fn subscript_slice(&self, s: SubscriptSlice) -> &[SubscriptId] {
        &self.subscript_pool[s.as_range()]
    }

    pub fn alloc_args(&mut self, iter: impl IntoIterator<Item = Arg>) -> ArgSlice {
        push_slice(&mut self.arg_pool, iter)
    }
    #[inline]
    pub fn args(&self, s: ArgSlice) -> &[Arg] {
        &self.arg_pool[s.as_range()]
    }
    #[inline]
    pub fn args_mut(&mut self, s: ArgSlice) -> &mut [Arg] {
        &mut self.arg_pool[s.as_range()]
    }

    pub fn alloc_pair_exprs(&mut self, iter: impl IntoIterator<Item = (ExprId, ExprId)>) -> PairExprSlice {
        push_slice(&mut self.pair_expr_pool, iter)
    }
    #[inline]
    pub fn pair_exprs(&self, s: PairExprSlice) -> &[(ExprId, ExprId)] {
        &self.pair_expr_pool[s.as_range()]
    }

    pub fn alloc_fstring_parts(&mut self, iter: impl IntoIterator<Item = FStringPart>) -> FStringPartSlice {
        push_slice(&mut self.fstring_part_pool, iter)
    }
    #[inline]
    pub fn fstring_parts(&self, s: FStringPartSlice) -> &[FStringPart] {
        &self.fstring_part_pool[s.as_range()]
    }

    pub fn alloc_lambda_params(&mut self, iter: impl IntoIterator<Item = LambdaParam>) -> LambdaParamSlice {
        push_slice(&mut self.lambda_param_pool, iter)
    }
    #[inline]
    pub fn lambda_params(&self, s: LambdaParamSlice) -> &[LambdaParam] {
        &self.lambda_param_pool[s.as_range()]
    }

    pub fn alloc_comp_gens(&mut self, iter: impl IntoIterator<Item = CompGenerator>) -> CompGeneratorSlice {
        push_slice(&mut self.comp_gen_pool, iter)
    }
    #[inline]
    pub fn comp_gens(&self, s: CompGeneratorSlice) -> &[CompGenerator] {
        &self.comp_gen_pool[s.as_range()]
    }

    pub fn alloc_elifs(&mut self, iter: impl IntoIterator<Item = (ExprId, Block)>) -> ElifSlice {
        push_slice(&mut self.elif_pool, iter)
    }
    #[inline]
    pub fn elifs(&self, s: ElifSlice) -> &[(ExprId, Block)] {
        &self.elif_pool[s.as_range()]
    }

    pub fn alloc_match_arms(&mut self, iter: impl IntoIterator<Item = MatchArm>) -> MatchArmSlice {
        push_slice(&mut self.match_arm_pool, iter)
    }
    #[inline]
    pub fn match_arms(&self, s: MatchArmSlice) -> &[MatchArm] {
        &self.match_arm_pool[s.as_range()]
    }

    pub fn alloc_symbols(&mut self, iter: impl IntoIterator<Item = Symbol>) -> SymbolSlice {
        push_slice(&mut self.symbol_pool, iter)
    }
    #[inline]
    pub fn symbols(&self, s: SymbolSlice) -> &[Symbol] {
        &self.symbol_pool[s.as_range()]
    }

    pub fn alloc_params(&mut self, iter: impl IntoIterator<Item = Param>) -> ParamSlice {
        push_slice(&mut self.param_pool, iter)
    }
    #[inline]
    pub fn params(&self, s: ParamSlice) -> &[Param] {
        &self.param_pool[s.as_range()]
    }
    #[inline]
    pub fn params_mut(&mut self, s: ParamSlice) -> &mut [Param] {
        &mut self.param_pool[s.as_range()]
    }

    pub fn alloc_decorators(&mut self, iter: impl IntoIterator<Item = Decorator>) -> DecoratorSlice {
        push_slice(&mut self.decorator_pool, iter)
    }
    #[inline]
    pub fn decorators(&self, s: DecoratorSlice) -> &[Decorator] {
        &self.decorator_pool[s.as_range()]
    }

    pub fn alloc_struct_fields(&mut self, iter: impl IntoIterator<Item = StructField>) -> StructFieldSlice {
        push_slice(&mut self.struct_field_pool, iter)
    }
    #[inline]
    pub fn struct_fields(&self, s: StructFieldSlice) -> &[StructField] {
        &self.struct_field_pool[s.as_range()]
    }

    pub fn alloc_enum_variants(&mut self, iter: impl IntoIterator<Item = EnumVariant>) -> EnumVariantSlice {
        push_slice(&mut self.enum_variant_pool, iter)
    }
    #[inline]
    pub fn enum_variants(&self, s: EnumVariantSlice) -> &[EnumVariant] {
        &self.enum_variant_pool[s.as_range()]
    }

    pub fn alloc_model_members(&mut self, iter: impl IntoIterator<Item = ModelMember>) -> ModelMemberSlice {
        push_slice(&mut self.model_member_pool, iter)
    }
    #[inline]
    pub fn model_members(&self, s: ModelMemberSlice) -> &[ModelMember] {
        &self.model_member_pool[s.as_range()]
    }
    #[inline]
    pub fn model_members_mut(&mut self, s: ModelMemberSlice) -> &mut [ModelMember] {
        &mut self.model_member_pool[s.as_range()]
    }

    pub fn alloc_import_items(&mut self, iter: impl IntoIterator<Item = ImportItem>) -> ImportItemSlice {
        push_slice(&mut self.import_item_pool, iter)
    }
    #[inline]
    pub fn import_items(&self, s: ImportItemSlice) -> &[ImportItem] {
        &self.import_item_pool[s.as_range()]
    }

    pub fn alloc_dims(&mut self, iter: impl IntoIterator<Item = DimExpr>) -> DimSlice {
        push_slice(&mut self.dim_pool, iter)
    }
    #[inline]
    pub fn dims(&self, s: DimSlice) -> &[DimExpr] {
        &self.dim_pool[s.as_range()]
    }

    pub fn alloc_train_sections(&mut self, iter: impl IntoIterator<Item = TrainSection>) -> TrainSectionSlice {
        push_slice(&mut self.train_section_pool, iter)
    }
    #[inline]
    pub fn train_sections(&self, s: TrainSectionSlice) -> &[TrainSection] {
        &self.train_section_pool[s.as_range()]
    }
    #[inline]
    pub fn train_sections_mut(&mut self, s: TrainSectionSlice) -> &mut [TrainSection] {
        &mut self.train_section_pool[s.as_range()]
    }

    pub fn alloc_callbacks(&mut self, iter: impl IntoIterator<Item = CallbackDef>) -> CallbackSlice {
        push_slice(&mut self.callback_pool, iter)
    }
    #[inline]
    pub fn callbacks(&self, s: CallbackSlice) -> &[CallbackDef] {
        &self.callback_pool[s.as_range()]
    }

    pub fn alloc_kvs(&mut self, iter: impl IntoIterator<Item = KeyValueEntry>) -> KeyValueSlice {
        push_slice(&mut self.kv_pool, iter)
    }
    #[inline]
    pub fn kvs(&self, s: KeyValueSlice) -> &[KeyValueEntry] {
        &self.kv_pool[s.as_range()]
    }

    pub fn alloc_datatype_methods(&mut self, iter: impl IntoIterator<Item = DatatypeMethod>) -> DatatypeMethodSlice {
        push_slice(&mut self.datatype_method_pool, iter)
    }
    #[inline]
    pub fn datatype_methods(&self, s: DatatypeMethodSlice) -> &[DatatypeMethod] {
        &self.datatype_method_pool[s.as_range()]
    }

    pub fn alloc_serve_configs(&mut self, iter: impl IntoIterator<Item = ServeConfigEntry>) -> ServeConfigSlice {
        push_slice(&mut self.serve_config_pool, iter)
    }
    #[inline]
    pub fn serve_configs(&self, s: ServeConfigSlice) -> &[ServeConfigEntry] {
        &self.serve_config_pool[s.as_range()]
    }

    pub fn alloc_serve_sub_blocks(&mut self, iter: impl IntoIterator<Item = ServeSubBlock>) -> ServeSubBlockSlice {
        push_slice(&mut self.serve_sub_block_pool, iter)
    }
    #[inline]
    pub fn serve_sub_blocks(&self, s: ServeSubBlockSlice) -> &[ServeSubBlock] {
        &self.serve_sub_block_pool[s.as_range()]
    }

    pub fn alloc_endpoints(&mut self, iter: impl IntoIterator<Item = EndpointDef>) -> EndpointSlice {
        push_slice(&mut self.endpoint_pool, iter)
    }
    #[inline]
    pub fn endpoints(&self, s: EndpointSlice) -> &[EndpointDef] {
        &self.endpoint_pool[s.as_range()]
    }

    pub fn alloc_strs(&mut self, iter: impl IntoIterator<Item = StrId>) -> StrSlice {
        push_slice(&mut self.str_id_pool, iter)
    }
    #[inline]
    pub fn strs(&self, s: StrSlice) -> &[StrId] {
        &self.str_id_pool[s.as_range()]
    }

    pub fn alloc_catch_arms(&mut self, iter: impl IntoIterator<Item = CatchArm>) -> CatchArmSlice {
        push_slice(&mut self.catch_arm_pool, iter)
    }
    #[inline]
    pub fn catch_arms(&self, s: CatchArmSlice) -> &[CatchArm] {
        &self.catch_arm_pool[s.as_range()]
    }

    pub fn alloc_providers(&mut self, iter: impl IntoIterator<Item = Provider>) -> ProviderSlice {
        push_slice(&mut self.provider_pool, iter)
    }
    #[inline]
    pub fn providers(&self, s: ProviderSlice) -> &[Provider] {
        &self.provider_pool[s.as_range()]
    }

    // === Deep subtree cloning inside this arena (with fresh NodeIds) ===

    pub fn clone_expr(&mut self, id: ExprId) -> ExprId {
        let kind = *self.expr_kind(id);
        let span = self.expr_span(id);
        let new_kind = match kind {
            ExprKind::IntLiteral(v) => ExprKind::IntLiteral(v),
            ExprKind::FloatLiteral(v) => ExprKind::FloatLiteral(v),
            ExprKind::StringLiteral(s) => ExprKind::StringLiteral(s),
            ExprKind::FString(parts) => {
                let raw: Vec<FStringPart> = self.fstring_parts(parts).to_vec();
                let cloned: Vec<FStringPart> = raw
                    .into_iter()
                    .map(|p| match p {
                        FStringPart::Text(t) => FStringPart::Text(t),
                        FStringPart::Spec(s) => FStringPart::Spec(s),
                        FStringPart::Expr(e) => FStringPart::Expr(self.clone_expr(e)),
                    })
                    .collect();
                ExprKind::FString(self.alloc_fstring_parts(cloned))
            }
            ExprKind::BoolLiteral(b) => ExprKind::BoolLiteral(b),
            ExprKind::NoneLiteral => ExprKind::NoneLiteral,
            ExprKind::ListLiteral(items) => {
                let raw: Vec<ExprId> = self.exprs(items).to_vec();
                let cloned: Vec<ExprId> = raw.into_iter().map(|e| self.clone_expr(e)).collect();
                ExprKind::ListLiteral(self.alloc_exprs(cloned))
            }
            ExprKind::TupleLiteral(items) => {
                let raw: Vec<ExprId> = self.exprs(items).to_vec();
                let cloned: Vec<ExprId> = raw.into_iter().map(|e| self.clone_expr(e)).collect();
                ExprKind::TupleLiteral(self.alloc_exprs(cloned))
            }
            ExprKind::DictLiteral(entries) => {
                let raw: Vec<(ExprId, ExprId)> = self.pair_exprs(entries).to_vec();
                let cloned: Vec<(ExprId, ExprId)> = raw
                    .into_iter()
                    .map(|(k, v)| (self.clone_expr(k), self.clone_expr(v)))
                    .collect();
                ExprKind::DictLiteral(self.alloc_pair_exprs(cloned))
            }
            ExprKind::ListComp { element, generators } => {
                let element = self.clone_expr(element);
                let raw: Vec<CompGenerator> = self.comp_gens(generators).to_vec();
                let cloned: Vec<CompGenerator> = raw
                    .into_iter()
                    .map(|g| {
                        let pattern = self.clone_pattern(g.pattern);
                        let iterable = self.clone_expr(g.iterable);
                        let raw_conds: Vec<ExprId> = self.exprs(g.conditions).to_vec();
                        let conds: Vec<ExprId> =
                            raw_conds.into_iter().map(|c| self.clone_expr(c)).collect();
                        CompGenerator {
                            pattern,
                            iterable,
                            conditions: self.alloc_exprs(conds),
                        }
                    })
                    .collect();
                ExprKind::ListComp {
                    element,
                    generators: self.alloc_comp_gens(cloned),
                }
            }
            ExprKind::Ident(s) => ExprKind::Ident(s),
            ExprKind::SelfRef => ExprKind::SelfRef,
            ExprKind::BinaryOp { left, op, right } => ExprKind::BinaryOp {
                left: self.clone_expr(left),
                op,
                right: self.clone_expr(right),
            },
            ExprKind::UnaryOp { op, operand } => ExprKind::UnaryOp {
                op,
                operand: self.clone_expr(operand),
            },
            ExprKind::Pipe { left, right } => ExprKind::Pipe {
                left: self.clone_expr(left),
                right: self.clone_expr(right),
            },
            ExprKind::MemberAccess { object, member } => ExprKind::MemberAccess {
                object: self.clone_expr(object),
                member,
            },
            ExprKind::Subscript { object, index } => ExprKind::Subscript {
                object: self.clone_expr(object),
                index: self.clone_subscript(index),
            },
            ExprKind::Call { callee, args } => {
                let callee = self.clone_expr(callee);
                let args = self.clone_args(args);
                ExprKind::Call { callee, args }
            }
            ExprKind::Lambda { params, body } => {
                let raw: Vec<LambdaParam> = self.lambda_params(params).to_vec();
                let cloned: Vec<LambdaParam> = raw
                    .into_iter()
                    .map(|p| LambdaParam {
                        name: p.name,
                        type_ann: p.type_ann.map(|t| self.clone_type(t)),
                        span: p.span,
                    })
                    .collect();
                ExprKind::Lambda {
                    params: self.alloc_lambda_params(cloned),
                    body: self.clone_expr(body),
                }
            }
            ExprKind::IfExpr {
                condition,
                then_expr,
                else_expr,
            } => ExprKind::IfExpr {
                condition: self.clone_expr(condition),
                then_expr: self.clone_expr(then_expr),
                else_expr: self.clone_expr(else_expr),
            },
            ExprKind::BlockExpr(block) => ExprKind::BlockExpr(self.clone_block(block)),
            ExprKind::Range {
                start,
                end,
                inclusive,
            } => ExprKind::Range {
                start: start.map(|e| self.clone_expr(e)),
                end: end.map(|e| self.clone_expr(e)),
                inclusive,
            },
            ExprKind::Paren(inner) => ExprKind::Paren(self.clone_expr(inner)),
            ExprKind::TryPropagate(inner) => ExprKind::TryPropagate(self.clone_expr(inner)),
            ExprKind::Catch { expr, arms } => {
                let expr = self.clone_expr(expr);
                let raw: Vec<CatchArm> = self.catch_arms(arms).to_vec();
                let cloned: Vec<CatchArm> = raw
                    .into_iter()
                    .map(|a| CatchArm {
                        pattern: self.clone_pattern(a.pattern),
                        body: self.clone_expr(a.body),
                        span: a.span,
                    })
                    .collect();
                ExprKind::Catch {
                    expr,
                    arms: self.alloc_catch_arms(cloned),
                }
            }
            ExprKind::Coalesce { lhs, rhs } => ExprKind::Coalesce {
                lhs: self.clone_expr(lhs),
                rhs: self.clone_expr(rhs),
            },
            ExprKind::Error => ExprKind::Error,
        };
        self.alloc_expr(new_kind, span)
    }

    pub fn clone_subscript(&mut self, id: SubscriptId) -> SubscriptId {
        let kind = *self.subscript(id);
        let new_kind = match kind {
            SubscriptKind::Index(e) => SubscriptKind::Index(self.clone_expr(e)),
            SubscriptKind::Slice { lower, upper, step } => SubscriptKind::Slice {
                lower: lower.map(|e| self.clone_expr(e)),
                upper: upper.map(|e| self.clone_expr(e)),
                step: step.map(|e| self.clone_expr(e)),
            },
            SubscriptKind::MultiDim(subs) => {
                let raw: Vec<SubscriptId> = self.subscript_slice(subs).to_vec();
                let cloned: Vec<SubscriptId> =
                    raw.into_iter().map(|s| self.clone_subscript(s)).collect();
                SubscriptKind::MultiDim(self.alloc_subscripts(cloned))
            }
        };
        self.alloc_subscript(new_kind)
    }

    pub fn clone_args(&mut self, slice: ArgSlice) -> ArgSlice {
        let raw: Vec<Arg> = self.args(slice).to_vec();
        let cloned: Vec<Arg> = raw
            .into_iter()
            .map(|a| Arg {
                name: a.name,
                value: self.clone_expr(a.value),
                span: a.span,
            })
            .collect();
        self.alloc_args(cloned)
    }

    pub fn clone_pattern(&mut self, id: PatternId) -> PatternId {
        let kind = *self.pattern_kind(id);
        let span = self.pattern_span(id);
        let new_kind = match kind {
            PatternKind::Ident(s) => PatternKind::Ident(s),
            PatternKind::Wildcard => PatternKind::Wildcard,
            PatternKind::Literal(e) => PatternKind::Literal(self.clone_expr(e)),
            PatternKind::Tuple(ps) => {
                let raw: Vec<PatternId> = self.patterns(ps).to_vec();
                let cloned: Vec<PatternId> = raw.into_iter().map(|p| self.clone_pattern(p)).collect();
                PatternKind::Tuple(self.alloc_patterns(cloned))
            }
            PatternKind::List(ps) => {
                let raw: Vec<PatternId> = self.patterns(ps).to_vec();
                let cloned: Vec<PatternId> = raw.into_iter().map(|p| self.clone_pattern(p)).collect();
                PatternKind::List(self.alloc_patterns(cloned))
            }
            PatternKind::Constructor { path, args } => {
                let raw: Vec<PatternId> = self.patterns(args).to_vec();
                let cloned: Vec<PatternId> = raw.into_iter().map(|p| self.clone_pattern(p)).collect();
                PatternKind::Constructor {
                    path,
                    args: self.alloc_patterns(cloned),
                }
            }
            PatternKind::Rest(s) => PatternKind::Rest(s),
            PatternKind::Or(ps) => {
                let raw: Vec<PatternId> = self.patterns(ps).to_vec();
                let cloned: Vec<PatternId> = raw.into_iter().map(|p| self.clone_pattern(p)).collect();
                PatternKind::Or(self.alloc_patterns(cloned))
            }
        };
        self.alloc_pattern(new_kind, span)
    }

    pub fn clone_type(&mut self, id: TypeExprId) -> TypeExprId {
        let kind = *self.type_kind(id);
        let span = self.type_span(id);
        let new_kind = match kind {
            TypeExprKind::Named(s) => TypeExprKind::Named(s),
            TypeExprKind::Generic { name, args } => {
                let raw: Vec<TypeExprId> = self.types(args).to_vec();
                let cloned: Vec<TypeExprId> = raw.into_iter().map(|t| self.clone_type(t)).collect();
                TypeExprKind::Generic {
                    name,
                    args: self.alloc_types(cloned),
                }
            }
            TypeExprKind::Tensor {
                shape,
                dtype,
                device,
            } => TypeExprKind::Tensor {
                shape,
                dtype,
                device: device.map(|d| self.clone_device(d)),
            },
            TypeExprKind::Tuple(ts) => {
                let raw: Vec<TypeExprId> = self.types(ts).to_vec();
                let cloned: Vec<TypeExprId> = raw.into_iter().map(|t| self.clone_type(t)).collect();
                TypeExprKind::Tuple(self.alloc_types(cloned))
            }
            TypeExprKind::Function { params, ret } => {
                let raw: Vec<TypeExprId> = self.types(params).to_vec();
                let cloned: Vec<TypeExprId> = raw.into_iter().map(|t| self.clone_type(t)).collect();
                TypeExprKind::Function {
                    params: self.alloc_types(cloned),
                    ret: self.clone_type(ret),
                }
            }
            TypeExprKind::FixedArray { element_type, size } => TypeExprKind::FixedArray {
                element_type: self.clone_type(element_type),
                size,
            },
            TypeExprKind::Borrow(inner) => TypeExprKind::Borrow(self.clone_type(inner)),
            TypeExprKind::Wildcard => TypeExprKind::Wildcard,
        };
        self.alloc_type(new_kind, span)
    }

    fn clone_device(&mut self, dev: DeviceExpr) -> DeviceExpr {
        match dev {
            DeviceExpr::Cpu => DeviceExpr::Cpu,
            DeviceExpr::Cuda(idx) => DeviceExpr::Cuda(idx.map(|e| self.clone_expr(e))),
            DeviceExpr::Metal => DeviceExpr::Metal,
            DeviceExpr::Rocm(idx) => DeviceExpr::Rocm(idx.map(|e| self.clone_expr(e))),
            DeviceExpr::Npu(t) => DeviceExpr::Npu(t),
        }
    }

    pub fn clone_block(&mut self, block: Block) -> Block {
        let raw: Vec<StmtId> = self.stmts(block.stmts).to_vec();
        let cloned: Vec<StmtId> = raw.into_iter().map(|s| self.clone_stmt(s)).collect();
        Block {
            stmts: self.alloc_stmts(cloned),
            span: block.span,
        }
    }

    pub fn clone_params(&mut self, params: ParamSlice) -> ParamSlice {
        let raw: Vec<Param> = self.params(params).to_vec();
        let cloned: Vec<Param> = raw
            .into_iter()
            .map(|p| Param {
                name: p.name,
                type_ann: p.type_ann.map(|t| self.clone_type(t)),
                default: p.default.map(|e| self.clone_expr(e)),
                is_variadic: p.is_variadic,
                span: p.span,
            })
            .collect();
        self.alloc_params(cloned)
    }

    pub fn clone_decorators(&mut self, decos: DecoratorSlice) -> DecoratorSlice {
        let raw: Vec<Decorator> = self.decorators(decos).to_vec();
        let cloned: Vec<Decorator> = raw
            .into_iter()
            .map(|d| Decorator {
                name: d.name,
                args: d.args.map(|a| self.clone_args(a)),
                span: d.span,
            })
            .collect();
        self.alloc_decorators(cloned)
    }

    pub fn clone_fn_def(&mut self, def: FnDef) -> FnDef {
        let raw_needs: Vec<Symbol> = self.symbols(def.needs).to_vec();
        let raw_fails: Vec<TypeExprId> = self.types(def.fails).to_vec();
        let cloned_fails: Vec<TypeExprId> = raw_fails.into_iter().map(|t| self.clone_type(t)).collect();
        FnDef {
            name: def.name,
            params: self.clone_params(def.params),
            return_type: def.return_type.map(|t| self.clone_type(t)),
            needs: self.alloc_symbols(raw_needs),
            fails: self.alloc_types(cloned_fails),
            needs_span: def.needs_span,
            fails_span: def.fails_span,
            body: self.clone_block(def.body),
            span: def.span,
        }
    }

    pub fn clone_stmt(&mut self, id: StmtId) -> StmtId {
        let kind = *self.stmt_kind(id);
        let span = self.stmt_span(id);
        let new_kind = match kind {
            StmtKind::Decorated { decorators, stmt } => StmtKind::Decorated {
                decorators: self.clone_decorators(decorators),
                stmt: self.clone_stmt(stmt),
            },
            StmtKind::VarDecl {
                is_const,
                pattern,
                type_ann,
                value,
            } => StmtKind::VarDecl {
                is_const,
                pattern: self.clone_pattern(pattern),
                type_ann: type_ann.map(|t| self.clone_type(t)),
                value: value.map(|e| self.clone_expr(e)),
            },
            StmtKind::Assign { target, op, value } => StmtKind::Assign {
                target: self.clone_expr(target),
                op,
                value: self.clone_expr(value),
            },
            StmtKind::FnDef(def) => StmtKind::FnDef(self.clone_fn_def(def)),
            StmtKind::ModelDef(def) => {
                let params = self.clone_params(def.params);
                let raw: Vec<ModelMember> = self.model_members(def.members).to_vec();
                let members: Vec<ModelMember> = raw
                    .into_iter()
                    .map(|m| match m {
                        ModelMember::LayerDecl {
                            modifier,
                            name,
                            type_ann,
                            init,
                            decorators,
                            span,
                        } => ModelMember::LayerDecl {
                            modifier,
                            name,
                            type_ann: self.clone_type(type_ann),
                            init: init.map(|e| self.clone_expr(e)),
                            decorators: self.clone_decorators(decorators),
                            span,
                        },
                        ModelMember::Method(f, decos) => {
                            ModelMember::Method(self.clone_fn_def(f), self.clone_decorators(decos))
                        }
                    })
                    .collect();
                StmtKind::ModelDef(crate::decl::ModelDef {
                    name: def.name,
                    params,
                    members: self.alloc_model_members(members),
                    span: def.span,
                })
            }
            StmtKind::StructDef(def) => {
                let raw: Vec<StructField> = self.struct_fields(def.fields).to_vec();
                let fields: Vec<StructField> = raw
                    .into_iter()
                    .map(|f| StructField {
                        name: f.name,
                        type_ann: self.clone_type(f.type_ann),
                        default: f.default.map(|e| self.clone_expr(e)),
                        span: f.span,
                    })
                    .collect();
                StmtKind::StructDef(crate::decl::StructDef {
                    name: def.name,
                    fields: self.alloc_struct_fields(fields),
                    span: def.span,
                })
            }
            StmtKind::EnumDef(def) => {
                let raw: Vec<EnumVariant> = self.enum_variants(def.variants).to_vec();
                let variants: Vec<EnumVariant> = raw
                    .into_iter()
                    .map(|v| {
                        let raw_t: Vec<TypeExprId> = self.types(v.fields).to_vec();
                        let fields: Vec<TypeExprId> =
                            raw_t.into_iter().map(|t| self.clone_type(t)).collect();
                        EnumVariant {
                            name: v.name,
                            fields: self.alloc_types(fields),
                            value: v.value.map(|e| self.clone_expr(e)),
                            span: v.span,
                        }
                    })
                    .collect();
                StmtKind::EnumDef(crate::decl::EnumDef {
                    name: def.name,
                    variants: self.alloc_enum_variants(variants),
                    span: def.span,
                })
            }
            StmtKind::TrainBlock(tb) => {
                let config = self.clone_args(tb.config);
                let sections = self.clone_train_sections(tb.sections);
                StmtKind::TrainBlock(crate::block::TrainBlock {
                    config,
                    sections,
                    span: tb.span,
                })
            }
            StmtKind::DistillBlock(db) => {
                let config = self.clone_args(db.config);
                let sections = self.clone_train_sections(db.sections);
                let loss = self.clone_args(db.loss);
                StmtKind::DistillBlock(crate::block::DistillBlock {
                    config,
                    sections,
                    loss,
                    span: db.span,
                })
            }
            StmtKind::QuantBlock(qb) => StmtKind::QuantBlock(qb),
            StmtKind::KernelDef(kd) => StmtKind::KernelDef(crate::block::KernelDef {
                name: kd.name,
                params: self.clone_params(kd.params),
                return_type: kd.return_type.map(|t| self.clone_type(t)),
                body: self.clone_block(kd.body),
                decorators: self.clone_decorators(kd.decorators),
                span: kd.span,
            }),
            StmtKind::DatasetDef(dd) => {
                let source = self.clone_expr(dd.source);
                let raw: Vec<KeyValueEntry> = self.kvs(dd.body).to_vec();
                let body: Vec<KeyValueEntry> = raw
                    .into_iter()
                    .map(|kv| KeyValueEntry {
                        key: kv.key,
                        value: self.clone_expr(kv.value),
                        span: kv.span,
                    })
                    .collect();
                StmtKind::DatasetDef(crate::block::DatasetDef {
                    name: dd.name,
                    source,
                    body: self.alloc_kvs(body),
                    span: dd.span,
                })
            }
            StmtKind::DatatypeDef(dt) => {
                let raw: Vec<DatatypeMethod> = self.datatype_methods(dt.methods).to_vec();
                let methods: Vec<DatatypeMethod> = raw
                    .into_iter()
                    .map(|m| {
                        let raw_s: Vec<StmtId> = self.stmts(m.body).to_vec();
                        let stmts: Vec<StmtId> =
                            raw_s.into_iter().map(|s| self.clone_stmt(s)).collect();
                        DatatypeMethod {
                            kind: m.kind,
                            params: self.clone_params(m.params),
                            return_type: m.return_type.map(|t| self.clone_type(t)),
                            body: self.alloc_stmts(stmts),
                            span: m.span,
                        }
                    })
                    .collect();
                StmtKind::DatatypeDef(crate::block::DatatypeDef {
                    name: dt.name,
                    bits: dt.bits,
                    block_size: dt.block_size,
                    methods: self.alloc_datatype_methods(methods),
                    span: dt.span,
                })
            }
            StmtKind::ServeBlock(sb) => {
                let raw_cfg: Vec<ServeConfigEntry> = self.serve_configs(sb.config).to_vec();
                let config: Vec<ServeConfigEntry> = raw_cfg
                    .into_iter()
                    .map(|e| ServeConfigEntry {
                        key: e.key,
                        type_ann: e.type_ann.map(|t| self.clone_type(t)),
                        value: self.clone_expr(e.value),
                        span: e.span,
                    })
                    .collect();
                let raw_sub: Vec<ServeSubBlock> = self.serve_sub_blocks(sb.sub_blocks).to_vec();
                let sub_blocks: Vec<ServeSubBlock> = raw_sub
                    .into_iter()
                    .map(|sub| {
                        let raw_e: Vec<ServeConfigEntry> = self.serve_configs(sub.entries).to_vec();
                        let entries: Vec<ServeConfigEntry> = raw_e
                            .into_iter()
                            .map(|e| ServeConfigEntry {
                                key: e.key,
                                type_ann: e.type_ann.map(|t| self.clone_type(t)),
                                value: self.clone_expr(e.value),
                                span: e.span,
                            })
                            .collect();
                        ServeSubBlock {
                            key: sub.key,
                            entries: self.alloc_serve_configs(entries),
                            span: sub.span,
                        }
                    })
                    .collect();
                let raw_ep: Vec<EndpointDef> = self.endpoints(sb.endpoints).to_vec();
                let endpoints: Vec<EndpointDef> = raw_ep
                    .into_iter()
                    .map(|ep| EndpointDef {
                        name: ep.name,
                        params: self.clone_params(ep.params),
                        return_type: ep.return_type.map(|t| self.clone_type(t)),
                        body: self.clone_block(ep.body),
                        span: ep.span,
                    })
                    .collect();
                StmtKind::ServeBlock(crate::block::ServeBlock {
                    name: sb.name,
                    config: self.alloc_serve_configs(config),
                    sub_blocks: self.alloc_serve_sub_blocks(sub_blocks),
                    endpoints: self.alloc_endpoints(endpoints),
                    span: sb.span,
                })
            }
            StmtKind::GradBlock(gb) => StmtKind::GradBlock(crate::block::GradBlock {
                outputs: gb.outputs.map(|p| self.clone_pattern(p)),
                targets: self.clone_expr(gb.targets),
                body: self.clone_block(gb.body),
                span: gb.span,
            }),
            StmtKind::If {
                condition,
                then_block,
                elif_clauses,
                else_block,
            } => {
                let condition = self.clone_expr(condition);
                let then_block = self.clone_block(then_block);
                let raw_elifs: Vec<(ExprId, Block)> = self.elifs(elif_clauses).to_vec();
                let elifs: Vec<(ExprId, Block)> = raw_elifs
                    .into_iter()
                    .map(|(c, b)| (self.clone_expr(c), self.clone_block(b)))
                    .collect();
                let else_block = else_block.map(|b| self.clone_block(b));
                StmtKind::If {
                    condition,
                    then_block,
                    elif_clauses: self.alloc_elifs(elifs),
                    else_block,
                }
            }
            StmtKind::For {
                pattern,
                iterable,
                body,
            } => StmtKind::For {
                pattern: self.clone_pattern(pattern),
                iterable: self.clone_expr(iterable),
                body: self.clone_block(body),
            },
            StmtKind::While { condition, body } => StmtKind::While {
                condition: self.clone_expr(condition),
                body: self.clone_block(body),
            },
            StmtKind::WhileLet {
                pattern,
                expr,
                body,
            } => StmtKind::WhileLet {
                pattern: self.clone_pattern(pattern),
                expr: self.clone_expr(expr),
                body: self.clone_block(body),
            },
            StmtKind::Match { subject, arms } => {
                let subject = self.clone_expr(subject);
                let raw_arms: Vec<MatchArm> = self.match_arms(arms).to_vec();
                let cloned: Vec<MatchArm> = raw_arms
                    .into_iter()
                    .map(|a| MatchArm {
                        pattern: self.clone_pattern(a.pattern),
                        guard: a.guard.map(|g| self.clone_expr(g)),
                        body: self.clone_block(a.body),
                        span: a.span,
                    })
                    .collect();
                StmtKind::Match {
                    subject,
                    arms: self.alloc_match_arms(cloned),
                }
            }
            StmtKind::Return(e) => StmtKind::Return(e.map(|e| self.clone_expr(e))),
            StmtKind::Fail(e) => StmtKind::Fail(self.clone_expr(e)),
            StmtKind::Break => StmtKind::Break,
            StmtKind::Continue => StmtKind::Continue,
            StmtKind::Provide { providers, body } => {
                let raw: Vec<Provider> = self.providers(providers).to_vec();
                let cloned: Vec<Provider> = raw
                    .into_iter()
                    .map(|p| Provider {
                        name: p.name,
                        args: self.clone_args(p.args),
                        span: p.span,
                    })
                    .collect();
                StmtKind::Provide {
                    providers: self.alloc_providers(cloned),
                    body: self.clone_block(body),
                }
            }
            StmtKind::WithGrad { enabled, body } => StmtKind::WithGrad {
                enabled,
                body: self.clone_block(body),
            },
            StmtKind::Import(imp) => StmtKind::Import(crate::decl::ImportStmt {
                path: imp.path,
                items: match imp.items {
                    ImportItems::Module => ImportItems::Module,
                    ImportItems::Glob => ImportItems::Glob,
                    ImportItems::Named(items) => {
                        let raw: Vec<ImportItem> = self.import_items(items).to_vec();
                        ImportItems::Named(self.alloc_import_items(raw))
                    }
                },
                alias: imp.alias,
                span: imp.span,
            }),
            StmtKind::FromImport(imp) => StmtKind::FromImport(crate::decl::FromImportStmt {
                module_path: imp.module_path,
                items: match imp.items {
                    ImportItems::Module => ImportItems::Module,
                    ImportItems::Glob => ImportItems::Glob,
                    ImportItems::Named(items) => {
                        let raw: Vec<ImportItem> = self.import_items(items).to_vec();
                        ImportItems::Named(self.alloc_import_items(raw))
                    }
                },
                span: imp.span,
            }),
            StmtKind::Expr(e) => StmtKind::Expr(self.clone_expr(e)),
        };
        self.alloc_stmt(new_kind, span)
    }

    fn clone_train_sections(&mut self, slice: TrainSectionSlice) -> TrainSectionSlice {
        let raw: Vec<TrainSection> = self.train_sections(slice).to_vec();
        let cloned: Vec<TrainSection> = raw
            .into_iter()
            .map(|sec| match sec {
                TrainSection::Data(stmts) => {
                    let raw_s: Vec<StmtId> = self.stmts(stmts).to_vec();
                    let s: Vec<StmtId> = raw_s.into_iter().map(|st| self.clone_stmt(st)).collect();
                    TrainSection::Data(self.alloc_stmts(s))
                }
                TrainSection::Callbacks(cbs) => {
                    let raw_cb: Vec<CallbackDef> = self.callbacks(cbs).to_vec();
                    let cloned_cb: Vec<CallbackDef> = raw_cb
                        .into_iter()
                        .map(|cb| CallbackDef {
                            name: cb.name,
                            params: self.clone_params(cb.params),
                            body: self.clone_block(cb.body),
                            span: cb.span,
                        })
                        .collect();
                    TrainSection::Callbacks(self.alloc_callbacks(cloned_cb))
                }
                TrainSection::Optimizer(e) => TrainSection::Optimizer(self.clone_expr(e)),
                TrainSection::Scheduler(e) => TrainSection::Scheduler(self.clone_expr(e)),
                TrainSection::Distribute(e) => TrainSection::Distribute(self.clone_expr(e)),
                TrainSection::Step { param, body } => TrainSection::Step {
                    param,
                    body: self.clone_block(body),
                },
                TrainSection::Eval { param, body } => TrainSection::Eval {
                    param,
                    body: self.clone_block(body),
                },
                TrainSection::Stmt(s) => TrainSection::Stmt(self.clone_stmt(s)),
            })
            .collect();
        self.alloc_train_sections(cloned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::BinOp;

    #[test]
    fn arena_alloc_and_clone_assigns_fresh_node_ids() {
        let mut arena = AstArena::new();
        let s1 = arena.intern_str("hello");
        let s2 = arena.intern_str("hello");
        assert_eq!(s1, s2);
        assert_eq!(arena.str(s1), "hello");

        let lit1 = arena.alloc_expr(ExprKind::IntLiteral(1), Span::DUMMY);
        let lit2 = arena.alloc_expr(ExprKind::StringLiteral(s1), Span::DUMMY);
        let add = arena.alloc_expr(
            ExprKind::BinaryOp {
                left: lit1,
                op: BinOp::Add,
                right: lit2,
            },
            Span::DUMMY,
        );
        let stmt = arena.alloc_stmt(StmtKind::Expr(add), Span::DUMMY);
        let cloned = arena.clone_stmt(stmt);
        assert_ne!(stmt, cloned);
        assert_ne!(arena.stmt_id(stmt), arena.stmt_id(cloned));
        assert_eq!(arena.node_count(), 8);
    }
}
