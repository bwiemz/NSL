use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use nsl_ast::{NodeId, Symbol};

use crate::shapes;

/// Resolved, canonical type representation.
/// Distinct from `nsl_ast::types::TypeExpr` which is syntactic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    // Primitives
    Int,
    Float,
    Bool,
    Str,
    Void,

    // Specific numeric types
    F32,
    F64,
    Fp16,
    Bf16,
    Fp8E4m3,
    Fp8E5m2,
    Int8,
    Int16,
    Int32,
    Int64,
    Int4,
    Uint8,

    // Compound types
    List(Box<Type>),
    Dict(Box<Type>, Box<Type>),
    Tuple(Vec<Type>),
    Optional(Box<Type>),

    // Tensor family
    Tensor {
        shape: Shape,
        dtype: DType,
        device: Device,
    },

    /// Opaque quantized tensor handle (always i64 pointer at IR level).
    QuantizedTensor,

    // Callable
    Function {
        params: Vec<Type>,
        ret: Box<Type>,
    },

    // Nominal user-defined types
    Struct {
        name: Symbol,
        fields: Vec<(Symbol, Type)>,
    },
    Enum {
        name: Symbol,
        variants: Vec<(Symbol, Vec<Type>)>,
    },
    Model {
        name: Symbol,
        fields: Vec<(Symbol, Type)>,
        methods: Vec<(Symbol, Type)>,
    },

    /// A module alias (e.g., `import nsl.math as math`).
    /// Contains the exported symbols of the module.
    Module {
        exports: HashMap<Symbol, Box<Type>>,
    },

    /// Type is unknown (inference failed or annotation missing).
    /// Propagates silently without generating diagnostics.
    Unknown,

    /// An error occurred resolving this type. Any operation on Error
    /// produces Error without further diagnostics ("poison value").
    Error,

    /// The type of `none` literal. Unifies with `Optional<T>` for any T.
    NoneType,

    /// Fixed-size array of models: [TransformerBlock; 12]
    FixedModelArray {
        element_model: Symbol,
        size: i64,
    },

    /// Fixed-size array of tensors, held inline in a model: [Tensor; 4].
    /// `element` is the tensor type of a `Tensor`.
    FixedTensorArray {
        element: Box<Type>,
        size: i64,
    },

    /// Immutable borrow: &T — read-only access, cannot be consumed or mutated.
    /// The inner type is the borrowed type (e.g., &Tensor<[N], f32> -> Borrow(Tensor{...})).
    Borrow(Box<Type>),
}

impl Type {
    /// Returns true if this type is a tensor family type.
    pub fn is_tensor(&self) -> bool {
        match self {
            Type::Tensor { .. } => true,
            Type::Borrow(inner) => inner.is_tensor(),
            _ => false,
        }
    }

    /// Can a value of this type hold a reference to another value, other than
    /// being a tensor itself? True where the type is not known.
    pub fn holds_handles(&self) -> bool {
        !self.is_tensor()
            && !matches!(
                self.strip_borrow(),
                Type::Int
                    | Type::Float
                    | Type::Bool
                    | Type::Str
                    | Type::Void
                    | Type::F32
                    | Type::F64
                    | Type::Int8
                    | Type::Int16
                    | Type::Int32
                    | Type::Int64
                    | Type::Uint8
            )
    }

    /// Returns true if this is an error or unknown (suppresses cascading).
    pub fn is_indeterminate(&self) -> bool {
        match self {
            Type::Error | Type::Unknown => true,
            Type::Borrow(inner) => inner.is_indeterminate(),
            _ => false,
        }
    }

    /// Returns (shape, dtype, device) if this is a tensor-family type.
    /// Sees through borrows: `&Tensor<...>` returns the inner tensor parts.
    pub fn as_tensor_parts(&self) -> Option<(&Shape, &DType, Device)> {
        match self {
            Type::Tensor { shape, dtype, device } => Some((shape, dtype, device.clone())),
            Type::Borrow(inner) => inner.as_tensor_parts(),
            _ => None,
        }
    }

    /// Returns the inner type if this is a borrow, otherwise returns self.
    pub fn strip_borrow(&self) -> &Type {
        match self {
            Type::Borrow(inner) => inner.strip_borrow(),
            other => other,
        }
    }
}

/// Resolved dimension in a tensor shape.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Dim {
    /// Known concrete size.
    Concrete(i64),
    /// Symbolic: same name within a scope must unify to same size.
    Symbolic(Symbol),
    /// Named dimension with a label and optional concrete/symbolic size.
    Named { name: Symbol, size: Box<Dim> },
    /// Bounded symbolic: resolved at runtime, with compile-time upper bound.
    Bounded { name: Symbol, upper_bound: i64 },
    /// Wildcard: unchecked.
    Wildcard,
}

/// A resolved tensor shape.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    pub dims: Vec<Dim>,
}

impl Shape {
    pub fn unknown() -> Self {
        Shape { dims: Vec::new() }
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }
}

/// Resolved data type for tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F64,
    F32,
    Fp16,
    Bf16,
    Fp8E4m3,
    Fp8E5m2,
    Int64,
    Int32,
    Int16,
    Int8,
    Int4,
    Uint8,
    Bool,
    /// Custom user-defined datatype (M23 BYOD)
    Custom(u16),  // runtime dtype ID (256+)
    Unknown,
}

/// Resolved device.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    Cuda(Option<u32>),
    Metal,
    Rocm(Option<u32>),
    Npu(Symbol),
    Unknown,
}

/// Check if `source` type can be assigned to a location of `target` type.
pub fn is_assignable(source: &Type, target: &Type) -> bool {
    // Error/Unknown are compatible with everything (suppress cascading)
    if source.is_indeterminate() || target.is_indeterminate() {
        return true;
    }
    // Same type
    if source == target {
        return true;
    }
    // Borrow assignability rules:
    // - &T -> &T: if inner types are assignable (handled by same-type check above for exact match)
    // - T -> &T: auto-borrow — owned can be passed where borrow is expected
    // - &T -> T: NOT allowed — cannot pass a borrow where owned/consumed is expected
    if let Type::Borrow(target_inner) = target {
        // Target expects a borrow: source can be either &T or owned T
        let source_inner = source.strip_borrow();
        return is_assignable(source_inner, target_inner);
    }
    if let Type::Borrow(source_inner) = source {
        // Source is a borrow but target is owned: read-compatible for non-consuming operations.
        // Allow &T -> T for read-only contexts (method calls, reads), but the ownership
        // checker will catch actual consumption attempts.
        return is_assignable(source_inner, target);
    }
    // Widening: any int to any float, and within a family to a wider type.
    let ((sf, sr), (tf, tr)) = (dtype_rank(source), dtype_rank(target));
    if (sf, tf) == (1, 2) || (sf != 0 && sf == tf && sr <= tr) {
        return true;
    }
    // Generic float is compatible with specific float types (narrowing)
    if matches!(source, Type::Float)
        && matches!(
            target,
            Type::F32 | Type::F64 | Type::Fp16 | Type::Bf16 | Type::Fp8E4m3 | Type::Fp8E5m2
        )
    {
        return true;
    }
    // Generic int is compatible with specific int types (narrowing)
    if matches!(source, Type::Int)
        && matches!(
            target,
            Type::Int4 | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Uint8
        )
    {
        return true;
    }
    // List covariance, where the elements are stored alike: a list of ints is
    // not a list of floats. (A literal is: see `TypeChecker::adapt_literal`.)
    if let (Type::List(src_elem), Type::List(tgt_elem)) = (source, target) {
        return is_assignable(src_elem, tgt_elem)
            && (dtype_rank(src_elem).0, dtype_rank(tgt_elem).0) != (1, 2);
    }
    // NoneType -> Optional<T>
    if matches!(source, Type::NoneType) && matches!(target, Type::Optional(_)) {
        return true;
    }
    // Tensor-to-Tensor assignability with shape checking
    if let (
        Type::Tensor { shape: vs, dtype: vd, device: vdev },
        Type::Tensor { shape: as_, dtype: ad, device: adev },
    ) = (source, target)
    {
        // Dtype: must match, Unknown matching anything (dtype widening for
        // tensors is not a feature: C5 converts only by an explicit `.to()`).
        // Checked before the shape: shape and dtype are independent
        // questions, and an unknown or rank-0 shape used to skip this too.
        if *vd != *ad && !matches!(vd, DType::Unknown) && !matches!(ad, DType::Unknown) {
            return false;
        }
        // Device: unknown matches anything. Also before the shape (C5 step
        // 5): a known device is honest now -- only creation builtins and
        // annotations name one -- so an unknown shape must not skip it.
        if !matches!(vdev, Device::Unknown) && !matches!(adev, Device::Unknown) && vdev != adev {
            return false;
        }
        // Unknown shape is always compatible
        if vs.rank() == 0 || as_.rank() == 0 {
            return true;
        }
        if vs.rank() != as_.rank() {
            return false;
        }
        return vs.dims.iter().zip(as_.dims.iter()).all(|(v, a)| shapes::unify_dim(v, a).is_some());
    }
    // Numeric widening: only within same family (int->int or float->float)
    let (src_family, src_rank) = dtype_rank(source);
    let (tgt_family, tgt_rank) = dtype_rank(target);
    src_family > 0 && tgt_family > 0 && src_family == tgt_family && src_rank <= tgt_rank
}

/// What a device does with a tensor of a given dtype: the (device, dtype)
/// table of C5 step 5 (docs/superpowers/specs/2026-09-26-dtype-semantics-design.md).
///
/// It describes the runtime as it is. Every non-CPU device lowers to the
/// CUDA runtime, whose kernels compute in f32 (`assert_gpu_f32`), store fp16
/// and bf16 for the cast and optimizer paths, and take i32 as an index
/// operand; an f64 upload is a fatal there. The CPU computes in f32 and f64
/// and stores fp16, bf16 and i32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceSupport {
    /// Kernels compute in it.
    Compute,
    /// Stored, copied and cast; compute ops refuse it at run time.
    Storage,
    /// The device cannot hold it, so a move there is a compile error.
    Refused,
    /// No rule: the device or dtype is unknown, or the dtype has no runtime
    /// tag of its own (bool, the int widths other than i32, fp8).
    Unchecked,
}

pub fn device_support(device: &Device, dtype: DType) -> DeviceSupport {
    use DeviceSupport::*;
    match device {
        Device::Cuda(_) | Device::Rocm(_) | Device::Metal => match dtype {
            DType::F32 => Compute,
            DType::Fp16 | DType::Bf16 | DType::Int32 => Storage,
            DType::F64 => Refused,
            _ => Unchecked,
        },
        Device::Cpu => match dtype {
            DType::F32 | DType::F64 => Compute,
            DType::Fp16 | DType::Bf16 | DType::Int32 => Storage,
            _ => Unchecked,
        },
        Device::Npu(_) | Device::Unknown => Unchecked,
    }
}

/// The error for a tensor of `dtype` placed on `device`, when the table
/// refuses the pair.
pub fn device_refusal(device: &Device, dtype: DType) -> Option<String> {
    (device_support(device, dtype) == DeviceSupport::Refused).then(|| {
        format!(
            "{} tensors cannot be on {}: the GPU stores and computes f32. Convert first with `.to(f32)`",
            display_dtype(&dtype),
            display_device(device)
        )
    })
}

/// Returns (family, rank) for numeric types. Family: 0=non-numeric, 1=int, 2=float.
/// Widening is only allowed within the same family to prevent e.g. Int64 -> Fp8.
/// Sees through borrow types: `&int` has the same rank as `int`.
pub fn dtype_rank(ty: &Type) -> (u8, u8) {
    match ty {
        Type::Borrow(inner) => dtype_rank(inner),
        Type::Int4 => (1, 1),
        Type::Uint8 => (1, 2),
        Type::Int8 => (1, 2),
        Type::Int16 => (1, 3),
        Type::Int32 => (1, 4),
        Type::Int64 | Type::Int => (1, 5),
        Type::Fp8E4m3 | Type::Fp8E5m2 => (2, 1),
        Type::Fp16 => (2, 2),
        Type::Bf16 => (2, 3),
        Type::F32 => (2, 4),
        Type::F64 | Type::Float => (2, 5),
        _ => (0, 0),
    }
}

/// Return the wider of two DTypes for binary operation results.
pub fn wider_dtype(a: DType, b: DType) -> DType {
    if a == b {
        return a;
    }
    if matches!(a, DType::Unknown) {
        return b;
    }
    if matches!(b, DType::Unknown) {
        return a;
    }
    // Use precedence: higher rank wins
    let rank_a = dtype_to_rank(a);
    let rank_b = dtype_to_rank(b);
    if rank_a >= rank_b {
        a
    } else {
        b
    }
}

fn dtype_to_rank(d: DType) -> u8 {
    match d {
        DType::Bool => 0,
        DType::Int4 => 1,
        DType::Int8 | DType::Uint8 => 2,
        DType::Int16 => 3,
        DType::Int32 => 4,
        DType::Int64 => 5,
        DType::Fp8E4m3 | DType::Fp8E5m2 => 6,
        DType::Fp16 => 7,
        DType::Bf16 => 8,
        DType::F32 => 9,
        DType::F64 => 10,
        DType::Custom(_) => 0,  // custom dtypes don't participate in widening
        DType::Unknown => 0,
    }
}

/// Format a type for human-readable display.
pub fn display_type(ty: &Type) -> String {
    match ty {
        Type::Int => "int".into(),
        Type::Float => "float".into(),
        Type::Bool => "bool".into(),
        Type::Str => "str".into(),
        Type::Void => "void".into(),
        Type::F32 => "f32".into(),
        Type::F64 => "f64".into(),
        Type::Fp16 => "fp16".into(),
        Type::Bf16 => "bf16".into(),
        Type::Fp8E4m3 => "fp8e4m3".into(),
        Type::Fp8E5m2 => "fp8e5m2".into(),
        Type::Int8 => "int8".into(),
        Type::Int16 => "int16".into(),
        Type::Int32 => "int32".into(),
        Type::Int64 => "int64".into(),
        Type::Int4 => "int4".into(),
        Type::Uint8 => "uint8".into(),
        Type::Tensor { shape, dtype, device } => {
            let shape_str = crate::shapes::fmt_shape(shape);
            let dtype_str = display_dtype(dtype);
            let dev_str = display_device(device);
            if matches!(device, Device::Unknown) {
                format!("Tensor<{}, {}>", shape_str, dtype_str)
            } else {
                format!("Tensor<{}, {}, {}>", shape_str, dtype_str, dev_str)
            }
        }
        Type::List(inner) => format!("list<{}>", display_type(inner)),
        Type::Dict(k, v) => format!("dict<{}, {}>", display_type(k), display_type(v)),
        Type::Tuple(elems) => {
            let inner: Vec<String> = elems.iter().map(display_type).collect();
            format!("({})", inner.join(", "))
        }
        Type::Optional(inner) => format!("{}?", display_type(inner)),
        Type::Function { params, ret } => {
            let ps: Vec<String> = params.iter().map(display_type).collect();
            format!("({}) -> {}", ps.join(", "), display_type(ret))
        }
        Type::QuantizedTensor => "QuantizedTensor".into(),
        Type::Module { .. } => "module".into(),
        Type::Unknown => "unknown".into(),
        Type::Error => "error".into(),
        Type::NoneType => "None".into(),
        Type::FixedModelArray { size, .. } => format!("[model; {}]", size),
        Type::FixedTensorArray { element, size } => format!("[{}; {}]", display_type(element), size),
        Type::Borrow(inner) => format!("&{}", display_type(inner)),
        // Their names are symbols, which only an interner can resolve.
        Type::Struct { .. } => "struct".into(),
        Type::Enum { .. } => "enum".into(),
        Type::Model { .. } => "model".into(),
    }
}

pub fn display_dtype(dtype: &DType) -> String {
    match dtype {
        DType::F64 => "f64".into(),
        DType::F32 => "f32".into(),
        DType::Fp16 => "fp16".into(),
        DType::Bf16 => "bf16".into(),
        DType::Fp8E4m3 => "fp8e4m3".into(),
        DType::Fp8E5m2 => "fp8e5m2".into(),
        DType::Int64 => "int64".into(),
        DType::Int32 => "int32".into(),
        DType::Int16 => "int16".into(),
        DType::Int8 => "int8".into(),
        DType::Int4 => "int4".into(),
        DType::Uint8 => "uint8".into(),
        DType::Bool => "bool".into(),
        DType::Custom(id) => format!("custom:{}", id),
        DType::Unknown => "?".into(),
    }
}

pub fn display_device(device: &Device) -> String {
    match device {
        Device::Cpu => "cpu".into(),
        Device::Cuda(None) => "cuda".into(),
        Device::Cuda(Some(id)) => format!("cuda:{}", id),
        Device::Metal => "metal".into(),
        Device::Rocm(None) => "rocm".into(),
        Device::Rocm(Some(id)) => format!("rocm:{}", id),
        Device::Npu(_) => "npu".into(),
        Device::Unknown => "?".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_equality() {
        assert_eq!(Type::Int, Type::Int);
        assert_ne!(Type::Int, Type::Float);
    }

    #[test]
    fn assignability_same_type() {
        assert!(is_assignable(&Type::Int, &Type::Int));
        assert!(is_assignable(&Type::Str, &Type::Str));
    }

    #[test]
    fn assignability_widening() {
        assert!(is_assignable(&Type::Int, &Type::Float));
        assert!(!is_assignable(&Type::Float, &Type::Int));
    }

    #[test]
    fn assignability_error_unknown() {
        assert!(is_assignable(&Type::Error, &Type::Int));
        assert!(is_assignable(&Type::Int, &Type::Unknown));
    }

    #[test]
    fn assignability_none_to_optional() {
        assert!(is_assignable(
            &Type::NoneType,
            &Type::Optional(Box::new(Type::Int))
        ));
    }

    #[test]
    fn shape_rank() {
        let s = Shape {
            dims: vec![Dim::Concrete(3), Dim::Concrete(4)],
        };
        assert_eq!(s.rank(), 2);
        assert_eq!(Shape::unknown().rank(), 0);
    }

    #[test]
    fn wider_dtype_same() {
        assert_eq!(wider_dtype(DType::F32, DType::F32), DType::F32);
    }

    #[test]
    fn wider_dtype_mixed() {
        assert_eq!(wider_dtype(DType::Fp16, DType::F32), DType::F32);
        assert_eq!(wider_dtype(DType::F32, DType::Fp16), DType::F32);
    }

    // ── Borrow type tests ──────────────────────────────────────────

    #[test]
    fn borrow_same_type_assignable() {
        let borrow_int = Type::Borrow(Box::new(Type::Int));
        assert!(is_assignable(&borrow_int, &borrow_int));
    }

    #[test]
    fn owned_to_borrow_assignable() {
        // T -> &T: auto-borrow
        let owned = Type::Int;
        let borrow_int = Type::Borrow(Box::new(Type::Int));
        assert!(is_assignable(&owned, &borrow_int));
    }

    #[test]
    fn borrow_to_owned_assignable_for_reads() {
        // &T -> T: allowed for read-compatible contexts
        let owned = Type::Int;
        let borrow_int = Type::Borrow(Box::new(Type::Int));
        assert!(is_assignable(&borrow_int, &owned));
    }

    #[test]
    fn borrow_tensor_auto_borrow() {
        let tensor = Type::Tensor {
            shape: Shape { dims: vec![Dim::Concrete(4)] },
            dtype: DType::F32,
            device: Device::Unknown,
        };
        let borrow_tensor = Type::Borrow(Box::new(tensor.clone()));
        // Owned tensor assignable to &Tensor
        assert!(is_assignable(&tensor, &borrow_tensor));
        // &Tensor assignable to &Tensor
        assert!(is_assignable(&borrow_tensor, &borrow_tensor));
    }

    #[test]
    fn borrow_display() {
        let borrow_int = Type::Borrow(Box::new(Type::Int));
        assert_eq!(display_type(&borrow_int), "&int");

        let borrow_tensor = Type::Borrow(Box::new(Type::Tensor {
            shape: Shape { dims: vec![Dim::Concrete(4)] },
            dtype: DType::F32,
            device: Device::Unknown,
        }));
        assert_eq!(display_type(&borrow_tensor), "&Tensor<[4], f32>");
    }

    #[test]
    fn borrow_is_tensor() {
        let tensor = Type::Tensor {
            shape: Shape { dims: vec![Dim::Concrete(4)] },
            dtype: DType::F32,
            device: Device::Unknown,
        };
        let borrow = Type::Borrow(Box::new(tensor));
        assert!(borrow.is_tensor());
    }

    #[test]
    fn borrow_strip_borrow() {
        let inner = Type::Int;
        let borrow = Type::Borrow(Box::new(inner.clone()));
        assert_eq!(borrow.strip_borrow(), &inner);
        // Non-borrow returns self
        assert_eq!(inner.strip_borrow(), &inner);
    }

    #[test]
    fn borrow_mismatched_types_not_assignable() {
        let borrow_int = Type::Borrow(Box::new(Type::Int));
        let borrow_str = Type::Borrow(Box::new(Type::Str));
        assert!(!is_assignable(&borrow_int, &borrow_str));
    }

    #[test]
    fn shape_and_type_pool_intern_dedup() {
        let mut pool = TypePool::new();
        let s1 = Shape { dims: vec![Dim::Concrete(4), Dim::Concrete(8)] };
        let s2 = Shape { dims: vec![Dim::Concrete(4), Dim::Concrete(8)] };
        assert_eq!(pool.intern_shape(s1), pool.intern_shape(s2));

        let t1 = pool.intern(Type::F32);
        assert_eq!(t1, TypeId::F32);
        let t_list1 = pool.intern(Type::List(Box::new(Type::F32)));
        let t_list2 = pool.intern(Type::List(Box::new(Type::F32)));
        assert_eq!(t_list1, t_list2);
        assert_eq!(pool.get(t_list1), &Type::List(Box::new(Type::F32)));
    }

    #[test]
    fn type_map_dense_storage_roundtrip() {
        let mut map = TypeMap::new();
        let n0 = NodeId(0);
        let n5 = NodeId(5);
        assert_eq!(map.insert(n0, Type::Int), None);
        assert_eq!(map.insert(n5, Type::F32), None);
        assert_eq!(map.get(&n0), Some(&Type::Int));
        assert_eq!(map.get(&n5), Some(&Type::F32));
        assert_eq!(map.get_id(n0), Some(TypeId::INT));
        assert_eq!(map.get_id(n5), Some(TypeId::F32));
        assert_eq!(map.len(), 2);
        assert_eq!(map.insert(n0, Type::Bool), Some(Type::Int));
        assert_eq!(map.get(&n0), Some(&Type::Bool));
        assert_eq!(map.len(), 2);
    }
}

/// Interned handle into [`ShapePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ShapeId(pub u32);

impl ShapeId {
    pub const UNKNOWN: Self = Self(0);
}

/// Flat deduplicating pool of tensor [`Shape`]s.
#[derive(Debug, Clone)]
pub struct ShapePool {
    shapes: Vec<Shape>,
    intern_map: HashMap<Shape, ShapeId>,
}

impl Default for ShapePool {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapePool {
    pub fn new() -> Self {
        let mut pool = Self {
            shapes: Vec::with_capacity(64),
            intern_map: HashMap::with_capacity(64),
        };
        let id = pool.intern(Shape::unknown());
        debug_assert_eq!(id, ShapeId::UNKNOWN);
        pool
    }

    pub fn intern(&mut self, shape: Shape) -> ShapeId {
        if let Some(&id) = self.intern_map.get(&shape) {
            return id;
        }
        let id = ShapeId(self.shapes.len() as u32);
        self.intern_map.insert(shape.clone(), id);
        self.shapes.push(shape);
        id
    }

    pub fn get(&self, id: ShapeId) -> &Shape {
        &self.shapes[id.0 as usize]
    }

    pub fn len(&self) -> usize {
        self.shapes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }
}

/// Interned handle into [`TypePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeId(pub u32);

impl TypeId {
    pub const NONE: Self = Self(u32::MAX);
    pub const UNKNOWN: Self = Self(0);
    pub const ERROR: Self = Self(1);
    pub const NONE_TYPE: Self = Self(2);
    pub const INT: Self = Self(3);
    pub const FLOAT: Self = Self(4);
    pub const BOOL: Self = Self(5);
    pub const STR: Self = Self(6);
    pub const VOID: Self = Self(7);
    pub const F32: Self = Self(8);
    pub const F64: Self = Self(9);
    pub const FP16: Self = Self(10);
    pub const BF16: Self = Self(11);
}

fn hash_type_structural(ty: &Type, h: &mut std::collections::hash_map::DefaultHasher) {
    std::mem::discriminant(ty).hash(h);
    match ty {
        Type::Int
        | Type::Float
        | Type::Bool
        | Type::Str
        | Type::Void
        | Type::F32
        | Type::F64
        | Type::Fp16
        | Type::Bf16
        | Type::Fp8E4m3
        | Type::Fp8E5m2
        | Type::Int8
        | Type::Int16
        | Type::Int32
        | Type::Int64
        | Type::Int4
        | Type::Uint8
        | Type::QuantizedTensor
        | Type::Unknown
        | Type::Error
        | Type::NoneType => {}
        Type::List(t) | Type::Optional(t) | Type::Borrow(t) => hash_type_structural(t, h),
        Type::Dict(k, v) => {
            hash_type_structural(k, h);
            hash_type_structural(v, h);
        }
        Type::Tuple(items) => {
            items.len().hash(h);
            for t in items {
                hash_type_structural(t, h);
            }
        }
        Type::Tensor { shape, dtype, device } => {
            shape.hash(h);
            dtype.hash(h);
            device.hash(h);
        }
        Type::Function { params, ret } => {
            params.len().hash(h);
            for p in params {
                hash_type_structural(p, h);
            }
            hash_type_structural(ret, h);
        }
        Type::Struct { name, fields } => {
            name.0.hash(h);
            fields.len().hash(h);
            for (f, t) in fields {
                f.0.hash(h);
                hash_type_structural(t, h);
            }
        }
        Type::Enum { name, variants } => {
            name.0.hash(h);
            variants.len().hash(h);
            for (v, ts) in variants {
                v.0.hash(h);
                ts.len().hash(h);
                for t in ts {
                    hash_type_structural(t, h);
                }
            }
        }
        Type::Model { name, fields, methods } => {
            name.0.hash(h);
            fields.len().hash(h);
            for (f, t) in fields {
                f.0.hash(h);
                hash_type_structural(t, h);
            }
            methods.len().hash(h);
            for (m, t) in methods {
                m.0.hash(h);
                hash_type_structural(t, h);
            }
        }
        Type::Module { exports } => {
            exports.len().hash(h);
            let mut acc = 0u64;
            for (k, v) in exports {
                let mut kh = std::collections::hash_map::DefaultHasher::new();
                k.0.hash(&mut kh);
                hash_type_structural(v, &mut kh);
                acc ^= kh.finish();
            }
            acc.hash(h);
        }
        Type::FixedModelArray { element_model, size } => {
            element_model.0.hash(h);
            size.hash(h);
        }
        Type::FixedTensorArray { element, size } => {
            hash_type_structural(element, h);
            size.hash(h);
        }
    }
}

/// Flat interning pool of resolved semantic [`Type`]s and [`Shape`]s.
#[derive(Debug, Clone)]
pub struct TypePool {
    types: Vec<Type>,
    shapes: ShapePool,
    buckets: HashMap<u64, Vec<TypeId>>,
}

impl Default for TypePool {
    fn default() -> Self {
        Self::new()
    }
}

impl TypePool {
    pub fn new() -> Self {
        let mut pool = Self {
            types: Vec::with_capacity(64),
            shapes: ShapePool::new(),
            buckets: HashMap::with_capacity(64),
        };
        let pre = [
            (Type::Unknown, TypeId::UNKNOWN),
            (Type::Error, TypeId::ERROR),
            (Type::NoneType, TypeId::NONE_TYPE),
            (Type::Int, TypeId::INT),
            (Type::Float, TypeId::FLOAT),
            (Type::Bool, TypeId::BOOL),
            (Type::Str, TypeId::STR),
            (Type::Void, TypeId::VOID),
            (Type::F32, TypeId::F32),
            (Type::F64, TypeId::F64),
            (Type::Fp16, TypeId::FP16),
            (Type::Bf16, TypeId::BF16),
        ];
        for (ty, expected) in pre {
            let id = pool.intern(ty);
            debug_assert_eq!(id, expected);
        }
        pool
    }

    pub fn intern(&mut self, ty: Type) -> TypeId {
        if let Type::Tensor { ref shape, .. } = ty {
            self.shapes.intern(shape.clone());
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        hash_type_structural(&ty, &mut h);
        let key = h.finish();
        if let Some(bucket) = self.buckets.get(&key) {
            for &id in bucket {
                if self.types[id.0 as usize] == ty {
                    return id;
                }
            }
        }
        let id = TypeId(self.types.len() as u32);
        self.types.push(ty);
        self.buckets.entry(key).or_default().push(id);
        id
    }

    pub fn get(&self, id: TypeId) -> &Type {
        &self.types[id.0 as usize]
    }

    pub fn intern_shape(&mut self, shape: Shape) -> ShapeId {
        self.shapes.intern(shape)
    }

    pub fn get_shape(&self, id: ShapeId) -> &Shape {
        self.shapes.get(id)
    }

    pub fn shapes(&self) -> &ShapePool {
        &self.shapes
    }

    pub fn len(&self) -> usize {
        self.types.len()
    }

    pub fn is_empty(&self) -> bool {
        self.types.is_empty()
    }
}

/// Dense `NodeId`-indexed map backed by [`TypePool`] (`Vec<TypeId>` instead of `HashMap<NodeId, Type>`).
#[derive(Debug, Clone)]
pub struct TypeMap {
    pool: TypePool,
    dense_base: Option<u32>,
    dense: Vec<TypeId>,
    sparse: HashMap<u32, TypeId>,
    count: usize,
}

impl Default for TypeMap {
    fn default() -> Self {
        Self::new()
    }
}

impl TypeMap {
    const DENSE_MAX_SPAN: u32 = 1 << 20;

    pub fn new() -> Self {
        Self {
            pool: TypePool::new(),
            dense_base: None,
            dense: Vec::new(),
            sparse: HashMap::new(),
            count: 0,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            pool: TypePool::new(),
            dense_base: None,
            dense: Vec::with_capacity(cap),
            sparse: HashMap::new(),
            count: 0,
        }
    }

    pub fn pool(&self) -> &TypePool {
        &self.pool
    }

    pub fn pool_mut(&mut self) -> &mut TypePool {
        &mut self.pool
    }

    pub fn type_of(&self, id: TypeId) -> &Type {
        self.pool.get(id)
    }

    pub fn get_id(&self, id: NodeId) -> Option<TypeId> {
        if let Some(base) = self.dense_base
            && id.0 >= base
        {
            let idx = (id.0 - base) as usize;
            if let Some(&tid) = self.dense.get(idx)
                && tid != TypeId::NONE
            {
                return Some(tid);
            }
        }
        self.sparse.get(&id.0).copied()
    }

    pub fn insert_id(&mut self, id: NodeId, tid: TypeId) -> Option<TypeId> {
        if tid == TypeId::NONE {
            return None;
        }
        let base = *self.dense_base.get_or_insert(id.0);
        if id.0 >= base && id.0 - base < Self::DENSE_MAX_SPAN {
            let idx = (id.0 - base) as usize;
            if idx >= self.dense.len() {
                self.dense.resize(idx + 1, TypeId::NONE);
            }
            let prev = self.dense[idx];
            self.dense[idx] = tid;
            if prev == TypeId::NONE {
                self.count += 1;
                None
            } else {
                Some(prev)
            }
        } else {
            let prev = self.sparse.insert(id.0, tid);
            if prev.is_none() {
                self.count += 1;
            }
            prev
        }
    }

    pub fn insert(&mut self, id: NodeId, ty: Type) -> Option<Type> {
        let tid = self.pool.intern(ty);
        self.insert_id(id, tid).map(|prev| self.pool.get(prev).clone())
    }

    pub fn get(&self, id: &NodeId) -> Option<&Type> {
        self.get_id(*id).map(|tid| self.pool.get(tid))
    }

    pub fn contains_key(&self, id: &NodeId) -> bool {
        self.get_id(*id).is_some()
    }

    pub fn remove(&mut self, id: &NodeId) -> Option<Type> {
        if let Some(base) = self.dense_base
            && id.0 >= base
        {
            let idx = (id.0 - base) as usize;
            if idx < self.dense.len() && self.dense[idx] != TypeId::NONE {
                let prev = self.dense[idx];
                self.dense[idx] = TypeId::NONE;
                self.count -= 1;
                return Some(self.pool.get(prev).clone());
            }
        }
        self.sparse.remove(&id.0).map(|prev| {
            self.count -= 1;
            self.pool.get(prev).clone()
        })
    }

    pub fn clear(&mut self) {
        self.dense_base = None;
        self.dense.clear();
        self.sparse.clear();
        self.count = 0;
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &Type)> + '_ {
        let base = self.dense_base.unwrap_or(0);
        let dense_iter = self
            .dense
            .iter()
            .enumerate()
            .filter(|(_, tid)| **tid != TypeId::NONE)
            .map(move |(i, tid)| (NodeId(base + i as u32), self.pool.get(*tid)));
        let sparse_iter = self
            .sparse
            .iter()
            .map(move |(&k, &tid)| (NodeId(k), self.pool.get(tid)));
        dense_iter.chain(sparse_iter)
    }

    pub fn keys(&self) -> impl Iterator<Item = NodeId> + '_ {
        let base = self.dense_base.unwrap_or(0);
        let dense_iter = self
            .dense
            .iter()
            .enumerate()
            .filter(|(_, tid)| **tid != TypeId::NONE)
            .map(move |(i, _)| NodeId(base + i as u32));
        let sparse_iter = self.sparse.keys().map(|&k| NodeId(k));
        dense_iter.chain(sparse_iter)
    }

    pub fn values(&self) -> impl Iterator<Item = &Type> + '_ {
        self.iter().map(|(_, ty)| ty)
    }

    pub fn extend<I: IntoIterator<Item = (NodeId, Type)>>(&mut self, iter: I) {
        for (id, ty) in iter {
            self.insert(id, ty);
        }
    }
}

impl FromIterator<(NodeId, Type)> for TypeMap {
    fn from_iter<T: IntoIterator<Item = (NodeId, Type)>>(iter: T) -> Self {
        let mut map = Self::new();
        map.extend(iter);
        map
    }
}

impl std::ops::Index<&NodeId> for TypeMap {
    type Output = Type;
    fn index(&self, id: &NodeId) -> &Self::Output {
        self.get(id).expect("NodeId not found in TypeMap")
    }
}
