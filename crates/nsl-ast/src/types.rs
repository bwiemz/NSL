use serde::Serialize;

use crate::arena::{DimSlice, ExprId, TypeExprId, TypeExprSlice};
use crate::Symbol;

pub const SPARSE_TYPE_REMOVED: &str = "`Sparse<...>` types were removed: general sparse tensors (M50) had no \
     constructor, so no program could hold one; the code is preserved at tag `attic/sparse-tensors-2026-11`. \
     Use a dense `Tensor`";

#[derive(Debug, Clone, Copy, Serialize)]
pub enum TypeExprKind {
    /// Simple named type: `int`, `float`, `str`, `MyStruct`
    Named(Symbol),

    /// Generic type: `List<int>`, `Dict<str, int>`, `Optional<Tensor>`
    Generic {
        name: Symbol,
        args: TypeExprSlice,
    },

    /// Tensor type: `Tensor<[B, seq, 768], f16, cuda(0)>`
    Tensor {
        shape: DimSlice,
        dtype: Symbol,
        device: Option<DeviceExpr>,
    },

    /// Tuple type: `(int, float)`
    Tuple(TypeExprSlice),

    /// Function type: `(int, float) -> bool`
    Function {
        params: TypeExprSlice,
        ret: TypeExprId,
    },

    /// Fixed-size array: `[f32; 4]`
    FixedArray {
        element_type: TypeExprId,
        size: i64,
    },

    /// Immutable borrow: `&Tensor<...>`, `&T`
    Borrow(TypeExprId),

    /// Wildcard / inferred: `_`
    Wildcard,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum DimExpr {
    /// Concrete dimension: `768`
    Concrete(i64),
    /// Symbolic dimension: `batch`, `seq`
    Symbolic(Symbol),
    /// Named dimension: `heads=12` or `batch="B"`
    Named { name: Symbol, value: DimValue },
    /// Bounded dimension: `seq < 4096`
    Bounded { name: Symbol, upper_bound: i64 },
    /// Wildcard: `_`
    Wildcard,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum DimValue {
    Int(i64),
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum DeviceExpr {
    Cpu,
    Cuda(Option<ExprId>),
    Metal,
    Rocm(Option<ExprId>),
    Npu(Symbol),
}
