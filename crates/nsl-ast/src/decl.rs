use serde::Serialize;

use crate::arena::{
    ArgSlice, DecoratorSlice, EnumVariantSlice, ExprId, ImportItemSlice, ModelMemberSlice,
    ParamSlice, StructFieldSlice, SymbolSlice, TypeExprId, TypeExprSlice,
};
use crate::stmt::Block;
use crate::{Span, Symbol};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub enum FieldModifier {
    #[default]
    Plain,
    Param,
    Buffer,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct FnDef {
    pub name: Symbol,
    pub params: ParamSlice,
    pub return_type: Option<TypeExprId>,
    pub needs: SymbolSlice,
    pub fails: TypeExprSlice,
    pub needs_span: Option<Span>,
    pub fails_span: Option<Span>,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Param {
    pub name: Symbol,
    pub type_ann: Option<TypeExprId>,
    pub default: Option<ExprId>,
    pub is_variadic: bool,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ModelDef {
    pub name: Symbol,
    pub params: ParamSlice,
    pub members: ModelMemberSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum ModelMember {
    LayerDecl {
        modifier: FieldModifier,
        name: Symbol,
        type_ann: TypeExprId,
        init: Option<ExprId>,
        decorators: DecoratorSlice,
        span: Span,
    },
    Method(FnDef, DecoratorSlice),
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct StructDef {
    pub name: Symbol,
    pub fields: StructFieldSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct StructField {
    pub name: Symbol,
    pub type_ann: TypeExprId,
    pub default: Option<ExprId>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct EnumDef {
    pub name: Symbol,
    pub variants: EnumVariantSlice,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct EnumVariant {
    pub name: Symbol,
    pub fields: TypeExprSlice,
    pub value: Option<ExprId>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Decorator {
    pub name: SymbolSlice,
    pub args: Option<ArgSlice>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ImportStmt {
    pub path: SymbolSlice,
    pub items: ImportItems,
    pub alias: Option<Symbol>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum ImportItems {
    Module,
    Glob,
    Named(ImportItemSlice),
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ImportItem {
    pub name: Symbol,
    pub alias: Option<Symbol>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct FromImportStmt {
    pub module_path: SymbolSlice,
    pub items: ImportItems,
    pub span: Span,
}
