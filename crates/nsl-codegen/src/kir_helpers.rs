//! Shared KernelIR construction helpers used by always-on and optional KIR emitters.

use crate::kernel_ir::{
    AddressSpace, CmpOp, ConstValue, KirBuilder, KirConst, KirOp, KirType, VarId,
};

pub(crate) fn ptr(elem: KirType, space: AddressSpace) -> KirType {
    KirType::Ptr(Box::new(elem), space)
}

pub(crate) fn konst(b: &mut KirBuilder, value: ConstValue) -> VarId {
    let ty = match value {
        ConstValue::U32(_) => KirType::U32,
        ConstValue::U64(_) => KirType::U64,
        ConstValue::F32(_) => KirType::F32,
        _ => unreachable!("the kernel's constants are u32, u64 and f32"),
    };
    let dst = b.new_typed_var(ty.clone());
    b.emit(KirOp::Const(dst, KirConst { ty, value }));
    dst
}

/// `dst = op(x, y)` with `dst` of type `ty`.
pub(crate) fn op2(
    b: &mut KirBuilder,
    ty: KirType,
    op: fn(VarId, VarId, VarId) -> KirOp,
    x: VarId,
    y: VarId,
) -> VarId {
    let dst = b.new_typed_var(ty);
    b.emit(op(dst, x, y));
    dst
}

pub(crate) fn cmp(b: &mut KirBuilder, x: VarId, y: VarId, how: CmpOp) -> VarId {
    let dst = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(dst, x, y, how));
    dst
}

/// Zero-extend a u32 to u64.
pub(crate) fn widen(b: &mut KirBuilder, x: VarId) -> VarId {
    let dst = b.new_typed_var(KirType::U64);
    b.emit(KirOp::Cast(dst, x, KirType::U64));
    dst
}

/// `&base[index]`, where `base` points at `elem` in `space`.
pub(crate) fn at(
    b: &mut KirBuilder,
    elem: KirType,
    space: AddressSpace,
    base: VarId,
    index: VarId,
) -> VarId {
    let dst = b.new_typed_var(ptr(elem, space));
    b.emit(KirOp::PtrOffset(dst, base, index));
    dst
}

pub(crate) fn load(b: &mut KirBuilder, ty: KirType, addr: VarId, space: AddressSpace) -> VarId {
    let dst = b.new_typed_var(ty);
    b.emit(KirOp::Load(dst, addr, space));
    dst
}
