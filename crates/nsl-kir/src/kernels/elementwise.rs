// crates/nsl-kir/src/kernels/elementwise.rs
//! The runtime's elementwise f32 kernels, as KIR (roadmap A2 step 11).
//!
//! `nsl_runtime::cuda::kernels` carried every elementwise kernel as a
//! hand-written PTX module; they move here family by family. The binary
//! arithmetic family is first: `nsl_add_f32`, `nsl_sub_f32` and
//! `nsl_mul_f32`, each `c[i] = a[i] op b[i]` over `n` f32 elements.
//!
//! The unary family follows: `nsl_{neg,relu,exp,log,sqrt,abs,sign,sigmoid,
//! sin,cos,silu}_f32` (`c[i] = f(a[i])`) and `nsl_clamp_f32`
//! (`c[i] = min(max(a[i], lo), hi)`), each in the hand kernel's instruction
//! sequence: `exp` as `ex2.approx` of `x * log2(e)`, `log` as `lg2.approx`
//! times `ln 2`, the sigmoid family through `ex2.approx` and `rcp.approx`,
//! `sqrt` IEEE-rounded. `nsl_tanh_f32` is built on its own ([`build_tanh`]),
//! and so is GELU: the forward ([`build_gelu`]) and its adjoint
//! ([`build_gelu_backward`]) are the tanh approximation
//! `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`, the function the CPU
//! computes, and one adjoint serves tape AD and source AD. All three divide
//! with `div.approx.f32` and saturate at [`TANH_SATURATION`].
//!
//! The scalar-operand family, `nsl_{mul,add,sub}_scalar_f32`
//! (`c[i] = a[i] op s`, `s` an `.f32` parameter), is the binary kernels with
//! the second load replaced by the parameter. `nsl_div_scalar_f32` stays
//! hand-written with `nsl_div_f32`, for the reason below.
//!
//! Two kernels that must match a decomposed computation bit for bit spell
//! their arithmetic with `KirOp::{AddRn, MulRn}`, which print `.rn` so ptxas
//! cannot contract a multiply and the add that reads it into one `fma`:
//! `nsl_scalar_mul_add_inplace_f32` (`m[i] += g[i] * s`, replacing a
//! scalar multiply then an add) and `nsl_muon_scale_inv_frob_f32`
//! (`c[i] = x[i] * (1 / (sqrt(stats[3]) + 1e-7))`).
//!
//! `nsl_div_f32` stays hand-written for now. It divides with
//! `div.approx.f32`, which is within 2 ulp and returns 0 for a divisor
//! whose magnitude is in `(2^126, 2^128)`; KIR's f32 division is the IEEE
//! `div.rn.f32`. Moving it would change what GPU division returns, and the
//! A2 migrations preserve behaviour, so that change is its own step.
//!
//! ## The kernels
//!
//! Signature `(a, b, c, n)`, every parameter a `.u64` (`a`, `b`, `c` are f32
//! pointers), launched one thread per element with a block of
//! [`ELEMENTWISE_BLOCK`] threads and `ceil(n / block)` blocks. A thread past
//! `n` exits. The index is `blockIdx.x * blockDim.x + threadIdx.x`, taken in
//! 32 bits and widened, as the hand kernels did; the bound and the
//! addresses are 64-bit.

use super::storage::{load_as_f32, store_from_f32, variant_name, Storage};
use crate::backend_ptx::lower_kir_to_ptx;
use crate::kernel_ir::{
    AddressSpace, CmpOp, ConstValue, KernelIR, KirBuilder, KirConst, KirEdge, KirOp, KirTerminator,
    KirType, VarId,
};

/// The block every elementwise kernel is launched with
/// (`gpu_elementwise_binary` and its in-place twin), declared as the
/// kernels' `.maxntid`.
pub const ELEMENTWISE_BLOCK: u32 = 256;

/// A binary arithmetic kernel, `c[i] = a[i] op b[i]`.
///
/// `Div` divides with `div.approx.f32` (`KirOp::DivApprox`), as the
/// hand-written `nsl_div_f32` did: the decomposed kernels that the fused ones
/// are held bit-exact to divide with it, so it is the runtime's f32 division.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl BinaryOp {
    pub const ALL: [BinaryOp; 4] = [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div];

    /// The `.visible .entry` name. Pinned: the runtime launches by it.
    pub fn kernel_name(self) -> &'static str {
        match self {
            BinaryOp::Add => "nsl_add_f32",
            BinaryOp::Sub => "nsl_sub_f32",
            BinaryOp::Mul => "nsl_mul_f32",
            BinaryOp::Div => "nsl_div_f32",
        }
    }

    fn op(self) -> fn(VarId, VarId, VarId) -> KirOp {
        match self {
            BinaryOp::Add => KirOp::Add,
            BinaryOp::Sub => KirOp::Sub,
            BinaryOp::Mul => KirOp::Mul,
            BinaryOp::Div => KirOp::DivApprox,
        }
    }
}

pub(crate) fn f32_ptr() -> KirType {
    KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global)
}

/// Build `op` as KIR.
///
/// ```text
/// entry:  i = blockIdx.x*blockDim.x + threadIdx.x (u32, widened)
///         if i >= n { br exit } else { br body }
/// body:   c[i] = a[i] op b[i]
/// exit:   ret
/// ```
pub fn build_binary(op: BinaryOp) -> KernelIR {
    build_binary_st(op, [Storage::F32, Storage::F32], Storage::F32)
}

/// [`build_binary`] with each operand stored as `ins` / `out` say, f32
/// arithmetic, one rounding on a bf16 store; named by
/// [`variant_name`] (the all-f32 instantiation is `op.kernel_name()`, byte
/// for byte the f32 kernel).
pub fn build_binary_st(op: BinaryOp, ins: [Storage; 2], out: Storage) -> KernelIR {
    use AddressSpace::Global;
    let mut b = KirBuilder::new(&variant_name(op.kernel_name(), &ins, out));

    let a = b.add_param("a", ins[0].ptr(), Global);
    let bp = b.add_param("b", ins[1].ptr(), Global);
    let c = b.add_param("c", out.ptr(), Global);
    let n = b.add_param("n", KirType::U64, Global);

    let entry = b.new_block();
    let body = b.new_block();
    let exit = b.new_block();

    b.set_block(entry);
    let i32_ = b.new_typed_var(KirType::U32);
    b.emit(KirOp::GlobalId(i32_, 0));
    let i = b.new_typed_var(KirType::U64);
    b.emit(KirOp::Cast(i, i32_, KirType::U64));
    let past = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(past, i, n, CmpOp::Ge));
    b.terminate(KirTerminator::CondBranch(past, KirEdge::to(exit), KirEdge::to(body)));

    b.set_block(body);
    let x = load_as_f32(&mut b, a, i, ins[0]);
    let y = load_as_f32(&mut b, bp, i, ins[1]);
    let z = b.new_typed_var(KirType::F32);
    b.emit((op.op())(z, x, y));
    store_from_f32(&mut b, c, i, z, out);
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);

    b.set_workgroup_size([ELEMENTWISE_BLOCK, 1, 1]);
    b.set_launch_bounds(ELEMENTWISE_BLOCK, None);
    b.finalize()
}

/// Build `op` and lower it to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module, since the
/// kernels take no input.
pub fn binary_ptx(op: BinaryOp) -> Vec<u8> {
    let ir = build_binary(op);
    if let Err(errors) = crate::kir_verify::verify(&ir) {
        panic!("elementwise kernel `{}` failed KIR verification: {errors:?}", op.kernel_name());
    }
    lower_kir_to_ptx(&ir)
}

/// [`build_binary_st`] lowered to a NUL-terminated PTX module.
pub fn binary_ptx_st(op: BinaryOp, ins: [Storage; 2], out: Storage) -> Vec<u8> {
    verified_ptx(build_binary_st(op, ins, out))
}

/// Vectorized 4-element-per-thread binary op (`n % 4 == 0 && a,b,c % 16 == 0`).
pub fn build_binary_v4_st(op: BinaryOp, ins: [Storage; 2], out: Storage) -> KernelIR {
    use AddressSpace::Global;
    let name = format!("{}_v4", variant_name(op.kernel_name(), &ins, out));
    let mut b = KirBuilder::new(&name);
    let a = b.add_param("a", ins[0].ptr(), Global);
    let bp = b.add_param("b", ins[1].ptr(), Global);
    let c = b.add_param("c", out.ptr(), Global);
    let n = b.add_param("n", KirType::U64, Global);

    let entry = b.new_block();
    let body = b.new_block();
    let exit = b.new_block();

    b.set_block(entry);
    let i32_ = b.new_typed_var(KirType::U32);
    b.emit(KirOp::GlobalId(i32_, 0));
    let tid = b.new_typed_var(KirType::U64);
    b.emit(KirOp::Cast(tid, i32_, KirType::U64));
    let four = b.new_typed_var(KirType::U64);
    b.emit(KirOp::Const(four, KirConst { ty: KirType::U64, value: ConstValue::U64(4) }));
    let i = b.new_typed_var(KirType::U64);
    b.emit(KirOp::Mul(i, tid, four));
    let past = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(past, i, n, CmpOp::Ge));
    b.terminate(KirTerminator::CondBranch(past, KirEdge::to(exit), KirEdge::to(body)));

    b.set_block(body);
    let load4 = |b: &mut KirBuilder, base: VarId, s: Storage| -> Vec<VarId> {
        let addr = b.new_typed_var(s.ptr());
        b.emit(KirOp::PtrOffset(addr, base, i));
        let raw: Vec<VarId> = (0..4).map(|_| b.new_typed_var(s.elem())).collect();
        b.emit(KirOp::LoadVec { dsts: raw.clone(), ptr: addr, space: Global });
        match s {
            Storage::F32 => raw,
            Storage::Bf16 => raw
                .into_iter()
                .map(|h| {
                    let v = b.new_typed_var(KirType::F32);
                    b.emit(KirOp::Cast(v, h, KirType::F32));
                    v
                })
                .collect(),
        }
    };
    let xs = load4(&mut b, a, ins[0]);
    let ys = load4(&mut b, bp, ins[1]);
    let mut zs = Vec::with_capacity(4);
    for l in 0..4 {
        let z = b.new_typed_var(KirType::F32);
        b.emit((op.op())(z, xs[l], ys[l]));
        match out {
            Storage::F32 => zs.push(z),
            Storage::Bf16 => {
                let h = b.new_typed_var(KirType::Bf16);
                b.emit(KirOp::Cast(h, z, KirType::Bf16));
                zs.push(h);
            }
        }
    }
    let c_addr = b.new_typed_var(out.ptr());
    b.emit(KirOp::PtrOffset(c_addr, c, i));
    b.emit(KirOp::StoreVec { ptr: c_addr, vals: zs, space: Global });
    finish(b, exit)
}

/// A scalar-operand kernel, `c[i] = a[i] op s`, with signature
/// `(a, c, s, n)`: `s` is an `.f32` parameter, the rest `.u64`. `Div`
/// divides with `div.approx.f32`, like [`BinaryOp::Div`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarOp {
    Mul,
    Add,
    Sub,
    Div,
}

impl ScalarOp {
    pub const ALL: [ScalarOp; 4] = [ScalarOp::Mul, ScalarOp::Add, ScalarOp::Sub, ScalarOp::Div];

    /// The `.visible .entry` name. Pinned: the runtime launches by it.
    pub fn kernel_name(self) -> &'static str {
        match self {
            ScalarOp::Mul => "nsl_mul_scalar_f32",
            ScalarOp::Add => "nsl_add_scalar_f32",
            ScalarOp::Sub => "nsl_sub_scalar_f32",
            ScalarOp::Div => "nsl_div_scalar_f32",
        }
    }

    fn op(self) -> fn(VarId, VarId, VarId) -> KirOp {
        match self {
            ScalarOp::Mul => KirOp::Mul,
            ScalarOp::Add => KirOp::Add,
            ScalarOp::Sub => KirOp::Sub,
            ScalarOp::Div => KirOp::DivApprox,
        }
    }
}

/// Build `op` as KIR: [`build_binary`]'s shape with `b[i]` replaced by the
/// parameter `s`, in the hand kernels' operand order (`a[i] op s`).
pub fn build_scalar(op: ScalarOp) -> KernelIR {
    build_scalar_st(op, Storage::F32, Storage::F32)
}

/// [`build_scalar`] with the tensor operand and the result stored as given.
pub fn build_scalar_st(op: ScalarOp, input: Storage, out: Storage) -> KernelIR {
    use AddressSpace::Global;
    let mut b = KirBuilder::new(&variant_name(op.kernel_name(), &[input], out));

    let a = b.add_param("a", input.ptr(), Global);
    let c = b.add_param("c", out.ptr(), Global);
    let s = b.add_param("s", KirType::F32, Global);
    let n = b.add_param("n", KirType::U64, Global);

    let entry = b.new_block();
    let body = b.new_block();
    let exit = b.new_block();

    b.set_block(entry);
    let i32_ = b.new_typed_var(KirType::U32);
    b.emit(KirOp::GlobalId(i32_, 0));
    let i = b.new_typed_var(KirType::U64);
    b.emit(KirOp::Cast(i, i32_, KirType::U64));
    let past = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(past, i, n, CmpOp::Ge));
    b.terminate(KirTerminator::CondBranch(past, KirEdge::to(exit), KirEdge::to(body)));

    b.set_block(body);
    let x = load_as_f32(&mut b, a, i, input);
    let z = b.new_typed_var(KirType::F32);
    b.emit((op.op())(z, x, s));
    store_from_f32(&mut b, c, i, z, out);
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);

    b.set_workgroup_size([ELEMENTWISE_BLOCK, 1, 1]);
    b.set_launch_bounds(ELEMENTWISE_BLOCK, None);
    b.finalize()
}

/// Build `op` and lower it to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn scalar_ptx(op: ScalarOp) -> Vec<u8> {
    let ir = build_scalar(op);
    if let Err(errors) = crate::kir_verify::verify(&ir) {
        panic!("elementwise kernel `{}` failed KIR verification: {errors:?}", op.kernel_name());
    }
    lower_kir_to_ptx(&ir)
}

/// [`build_scalar_st`] lowered to a NUL-terminated PTX module.
pub fn scalar_ptx_st(op: ScalarOp, input: Storage, out: Storage) -> Vec<u8> {
    verified_ptx(build_scalar_st(op, input, out))
}

/// The thread index and the bounds branch every elementwise kernel opens
/// with: `i = blockIdx.x * blockDim.x + threadIdx.x` taken in 32 bits and
/// widened, then `if i >= n { exit } else { body }`. Returns `(i, body,
/// exit)` with the builder in `body`.
pub(crate) fn index_and_bound(b: &mut KirBuilder, n: VarId) -> (VarId, crate::kernel_ir::BlockId, crate::kernel_ir::BlockId) {
    let entry = b.new_block();
    let body = b.new_block();
    let exit = b.new_block();
    b.set_block(entry);
    let i32_ = b.new_typed_var(KirType::U32);
    b.emit(KirOp::GlobalId(i32_, 0));
    let i = b.new_typed_var(KirType::U64);
    b.emit(KirOp::Cast(i, i32_, KirType::U64));
    let past = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(past, i, n, CmpOp::Ge));
    b.terminate(KirTerminator::CondBranch(past, KirEdge::to(exit), KirEdge::to(body)));
    b.set_block(body);
    (i, body, exit)
}

/// Close `body` into `exit`, return from `exit`, and set the launch shape.
pub(crate) fn finish(mut b: KirBuilder, exit: crate::kernel_ir::BlockId) -> KernelIR {
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));
    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([ELEMENTWISE_BLOCK, 1, 1]);
    b.set_launch_bounds(ELEMENTWISE_BLOCK, None);
    b.finalize()
}

pub(crate) fn load_f32(b: &mut KirBuilder, base: VarId, i: VarId) -> VarId {
    let addr = b.new_typed_var(f32_ptr());
    b.emit(KirOp::PtrOffset(addr, base, i));
    let v = b.new_typed_var(KirType::F32);
    b.emit(KirOp::Load(v, addr, AddressSpace::Global));
    v
}

pub(crate) fn store_f32(b: &mut KirBuilder, base: VarId, i: VarId, v: VarId) {
    let addr = b.new_typed_var(f32_ptr());
    b.emit(KirOp::PtrOffset(addr, base, i));
    b.emit(KirOp::Store(addr, v, AddressSpace::Global));
}

pub(crate) fn verified_ptx(ir: KernelIR) -> Vec<u8> {
    if let Err(errors) = crate::kir_verify::verify(&ir) {
        panic!("elementwise kernel `{}` failed KIR verification: {errors:?}", ir.name);
    }
    lower_kir_to_ptx(&ir)
}

/// `nsl_scalar_mul_add_inplace_f32(m, g, s, n)`: `m[i] = m[i] + g[i] * s`,
/// the FASE accumulate epilogue. It replaces `nsl_mul_scalar_f32` then
/// `nsl_add_f32`, whose intermediate rounds to f32 through memory, so the
/// multiply and the add are both explicitly rounded (`MulRn`, `AddRn`): a
/// contracted `fma` would round once and differ by up to an ulp. The order
/// is the hand kernel's: load `g[i]`, scale, load `m[i]`, add, store.
pub fn build_scalar_mul_add_inplace() -> KernelIR {
    use AddressSpace::Global;
    let mut b = KirBuilder::new("nsl_scalar_mul_add_inplace_f32");
    let m = b.add_param("m", f32_ptr(), Global);
    let g = b.add_param("g", f32_ptr(), Global);
    let s = b.add_param("s", KirType::F32, Global);
    let n = b.add_param("n", KirType::U64, Global);
    let (i, _, exit) = index_and_bound(&mut b, n);
    let gi = load_f32(&mut b, g, i);
    let scaled = f32_op2(&mut b, KirOp::MulRn, gi, s);
    let mi = load_f32(&mut b, m, i);
    let sum = f32_op2(&mut b, KirOp::AddRn, mi, scaled);
    store_f32(&mut b, m, i, sum);
    finish(b, exit)
}

/// [`build_scalar_mul_add_inplace`], lowered to a NUL-terminated module.
pub fn scalar_mul_add_inplace_ptx() -> Vec<u8> {
    verified_ptx(build_scalar_mul_add_inplace())
}

/// `1e-7f`, the Muon pre-normalization epsilon (`0f33D6BF95`).
const MUON_EPS: u32 = 0x33D6_BF95;

/// `nsl_muon_scale_inv_frob_f32(x, c, stats, n)`:
/// `c[i] = x[i] * (1 / (sqrt(stats[3]) + 1e-7))`, with `stats` the 4-slot
/// output of `nsl_tensor_stats_f32` (slot 3 the raw sum of squares), read
/// on the device so Muon's Newton-Schulz pre-normalization needs no host
/// sync. Every thread recomputes the scale: `sqrt.rn`, an `AddRn` of the
/// epsilon, `div.rn` of 1, then an `MulRn`, in the hand kernel's order.
pub fn build_muon_scale_inv_frob() -> KernelIR {
    use AddressSpace::Global;
    let mut b = KirBuilder::new("nsl_muon_scale_inv_frob_f32");
    let x = b.add_param("x", f32_ptr(), Global);
    let c = b.add_param("c", f32_ptr(), Global);
    let stats = b.add_param("stats", f32_ptr(), Global);
    let n = b.add_param("n", KirType::U64, Global);
    let (i, _, exit) = index_and_bound(&mut b, n);
    let slot3 = b.new_typed_var(KirType::U64);
    b.emit(KirOp::Const(slot3, KirConst { ty: KirType::U64, value: ConstValue::U64(3) }));
    let sumsq = load_f32(&mut b, stats, slot3);
    let norm = f32_op1(&mut b, KirOp::Sqrt, sumsq);
    let eps = f32_const(&mut b, MUON_EPS);
    let denom = f32_op2(&mut b, KirOp::AddRn, norm, eps);
    let one = f32_const(&mut b, 1.0f32.to_bits());
    let inv = f32_op2(&mut b, KirOp::Div, one, denom);
    let xi = load_f32(&mut b, x, i);
    let y = f32_op2(&mut b, KirOp::MulRn, xi, inv);
    store_f32(&mut b, c, i, y);
    finish(b, exit)
}

/// [`build_muon_scale_inv_frob`], lowered to a NUL-terminated module.
pub fn muon_scale_inv_frob_ptx() -> Vec<u8> {
    verified_ptx(build_muon_scale_inv_frob())
}

/// A unary kernel, `c[i] = f(a[i])`, with signature `(a, c, n)`; `Clamp`
/// adds two `.f32` bounds, `(a, c, n, lo, hi)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Relu,
    Exp,
    Log,
    Sqrt,
    Abs,
    Sign,
    Sigmoid,
    Sin,
    Cos,
    Silu,
    Clamp,
}

/// `log2(e)`, the hand kernels' `0f3FB8AA3B`.
const LOG2_E: u32 = 0x3FB8_AA3B;

impl UnaryOp {
    pub const ALL: [UnaryOp; 12] = [
        UnaryOp::Neg,
        UnaryOp::Relu,
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Sqrt,
        UnaryOp::Abs,
        UnaryOp::Sign,
        UnaryOp::Sigmoid,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Silu,
        UnaryOp::Clamp,
    ];

    /// The `.visible .entry` name. Pinned: the runtime launches by it.
    pub fn kernel_name(self) -> &'static str {
        match self {
            UnaryOp::Neg => "nsl_neg_f32",
            UnaryOp::Relu => "nsl_relu_f32",
            UnaryOp::Exp => "nsl_exp_f32",
            UnaryOp::Log => "nsl_log_f32",
            UnaryOp::Sqrt => "nsl_sqrt_f32",
            UnaryOp::Abs => "nsl_abs_f32",
            UnaryOp::Sign => "nsl_sign_f32",
            UnaryOp::Sigmoid => "nsl_sigmoid_f32",
            UnaryOp::Sin => "nsl_sin_f32",
            UnaryOp::Cos => "nsl_cos_f32",
            UnaryOp::Silu => "nsl_silu_f32",
            UnaryOp::Clamp => "nsl_clamp_f32",
        }
    }
}

fn f32_const(b: &mut KirBuilder, bits: u32) -> VarId {
    let dst = b.new_typed_var(KirType::F32);
    b.emit(KirOp::Const(dst, KirConst { ty: KirType::F32, value: ConstValue::F32(f32::from_bits(bits)) }));
    dst
}

pub(crate) fn f32_op1(b: &mut KirBuilder, op: fn(VarId, VarId) -> KirOp, x: VarId) -> VarId {
    let dst = b.new_typed_var(KirType::F32);
    b.emit(op(dst, x));
    dst
}

pub(crate) fn f32_op2(b: &mut KirBuilder, op: fn(VarId, VarId, VarId) -> KirOp, x: VarId, y: VarId) -> VarId {
    let dst = b.new_typed_var(KirType::F32);
    b.emit(op(dst, x, y));
    dst
}

/// `1 / (1 + 2^(-x * log2 e))`: the hand kernels' sigmoid, `-x` first.
pub(crate) fn sigmoid_of(b: &mut KirBuilder, x: VarId) -> VarId {
    let negated = f32_op1(b, KirOp::Neg, x);
    let log2e = f32_const(b, LOG2_E);
    let scaled = f32_op2(b, KirOp::Mul, negated, log2e);
    let e = f32_op1(b, KirOp::Exp2, scaled);
    let one = f32_const(b, 1.0f32.to_bits());
    let denom = f32_op2(b, KirOp::Add, e, one);
    f32_op1(b, KirOp::Rcp, denom)
}

/// Build `op` as KIR: the binary kernels' shape with one input.
pub fn build_unary(op: UnaryOp) -> KernelIR {
    build_unary_st(op, Storage::F32, Storage::F32)
}

/// [`build_unary`] with the operand and the result stored as given.
pub fn build_unary_st(op: UnaryOp, input: Storage, out: Storage) -> KernelIR {
    use AddressSpace::Global;
    let mut b = KirBuilder::new(&variant_name(op.kernel_name(), &[input], out));

    let a = b.add_param("a", input.ptr(), Global);
    let c = b.add_param("c", out.ptr(), Global);
    let n = b.add_param("n", KirType::U64, Global);
    let bounds = (op == UnaryOp::Clamp).then(|| {
        let lo = b.add_param("lo", KirType::F32, Global);
        let hi = b.add_param("hi", KirType::F32, Global);
        (lo, hi)
    });

    let entry = b.new_block();
    let body = b.new_block();
    let exit = b.new_block();

    b.set_block(entry);
    let i32_ = b.new_typed_var(KirType::U32);
    b.emit(KirOp::GlobalId(i32_, 0));
    let i = b.new_typed_var(KirType::U64);
    b.emit(KirOp::Cast(i, i32_, KirType::U64));
    let past = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(past, i, n, CmpOp::Ge));
    b.terminate(KirTerminator::CondBranch(past, KirEdge::to(exit), KirEdge::to(body)));

    b.set_block(body);
    let x = load_as_f32(&mut b, a, i, input);
    let y = match op {
        UnaryOp::Neg => f32_op1(&mut b, KirOp::Neg, x),
        UnaryOp::Relu => {
            let zero = f32_const(&mut b, 0);
            f32_op2(&mut b, KirOp::Max, x, zero)
        }
        UnaryOp::Exp => f32_op1(&mut b, KirOp::Exp, x),
        UnaryOp::Log => f32_op1(&mut b, KirOp::Log, x),
        UnaryOp::Sqrt => f32_op1(&mut b, KirOp::Sqrt, x),
        UnaryOp::Abs => f32_op1(&mut b, KirOp::Abs, x),
        UnaryOp::Sign => {
            // 1 if x > 0, -1 if x < 0, else 0 (NaN included).
            let zero = f32_const(&mut b, 0);
            let pos = b.new_typed_var(KirType::Bool);
            b.emit(KirOp::Cmp(pos, x, zero, CmpOp::Gt));
            let neg = b.new_typed_var(KirType::Bool);
            b.emit(KirOp::Cmp(neg, x, zero, CmpOp::Lt));
            let one = f32_const(&mut b, 1.0f32.to_bits());
            let minus_one = f32_const(&mut b, (-1.0f32).to_bits());
            let t = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Select(t, pos, one, zero));
            let y = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Select(y, neg, minus_one, t));
            y
        }
        UnaryOp::Sigmoid => sigmoid_of(&mut b, x),
        UnaryOp::Sin => f32_op1(&mut b, KirOp::Sin, x),
        UnaryOp::Cos => f32_op1(&mut b, KirOp::Cos, x),
        UnaryOp::Silu => {
            let s = sigmoid_of(&mut b, x);
            f32_op2(&mut b, KirOp::Mul, x, s)
        }
        UnaryOp::Clamp => {
            let (lo, hi) = bounds.expect("clamp has bounds");
            let t = f32_op2(&mut b, KirOp::Max, x, lo);
            f32_op2(&mut b, KirOp::Min, t, hi)
        }
    };
    store_from_f32(&mut b, c, i, y, out);
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);

    b.set_workgroup_size([ELEMENTWISE_BLOCK, 1, 1]);
    b.set_launch_bounds(ELEMENTWISE_BLOCK, None);
    b.finalize()
}

/// Build `op` and lower it to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn unary_ptx(op: UnaryOp) -> Vec<u8> {
    let ir = build_unary(op);
    if let Err(errors) = crate::kir_verify::verify(&ir) {
        panic!("elementwise kernel `{}` failed KIR verification: {errors:?}", op.kernel_name());
    }
    lower_kir_to_ptx(&ir)
}

/// [`build_unary_st`] lowered to a NUL-terminated PTX module.
pub fn unary_ptx_st(op: UnaryOp, input: Storage, out: Storage) -> Vec<u8> {
    verified_ptx(build_unary_st(op, input, out))
}

/// An activation-backward kernel: the gradient of a unary activation, one
/// thread per element. Each reads the upstream gradient and one saved
/// tensor, `(grad, input | saved, out, n)`; `SwigluGate` reads a second
/// operand, `(grad, up, input, out, n)`.
///
/// Two families share the shapes. The tape-AD kernels (`Relu`, `Sigmoid`,
/// `Tanh`, `Silu`) spell their arithmetic bare, so ptxas may
/// contract a multiply and the add that reads it, as it did for the hand
/// kernels. The source-AD kernels (`*Srcad`, `SwigluGate`) replace a chain
/// of separate launches and must match it bit for bit, so every derivative
/// operation is explicitly rounded (`MulRn`/`AddRn`/`SubRn`); their sigmoid
/// stays bare, as in `nsl_sigmoid_f32`, since `ex2.approx`/`rcp.approx`
/// leave no contractible pair. GELU's adjoint, `nsl_gelu_backward_f32`, is
/// [`build_gelu_backward`]; both AD modes use it.
/// `nsl_clamp_backward_f32` follows once the interpreter its gate runs on
/// models `and.pred`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackwardOp {
    /// `out = input > 0 ? grad : 0`.
    Relu,
    /// `out = grad * (y * (1 - y))`, `y` the saved sigmoid output.
    Sigmoid,
    /// `out = grad * (1 - y * y)`, `y` the saved tanh output.
    Tanh,
    /// `s = σ(x)`; `out = grad * (s + s * (x * (1 - s)))`.
    Silu,
    /// Source-AD `grad * (y * (1 - y))`, every operation rounded.
    SigmoidSrcad,
    /// Source-AD `grad * (1 - y * y)`, every operation rounded.
    TanhSrcad,
    /// Source-AD `s = σ(x)`; `grad * (s * (1 + x * (1 - s)))`.
    SiluSrcad,
    /// `t = grad * up`, then [`BackwardOp::SiluSrcad`] of `t` at `input`:
    /// the SwiGLU gate adjoint, bit-exact with the multiply launch and the
    /// silu-backward launch it replaces.
    SwigluGate,
}

impl BackwardOp {
    pub const ALL: [BackwardOp; 8] = [
        BackwardOp::Relu,
        BackwardOp::Sigmoid,
        BackwardOp::Tanh,
        BackwardOp::Silu,
        BackwardOp::SigmoidSrcad,
        BackwardOp::TanhSrcad,
        BackwardOp::SiluSrcad,
        BackwardOp::SwigluGate,
    ];

    /// The `.visible .entry` name. Pinned: the runtime launches by it.
    pub fn kernel_name(self) -> &'static str {
        match self {
            BackwardOp::Relu => "nsl_relu_backward_f32",
            BackwardOp::Sigmoid => "nsl_sigmoid_backward_f32",
            BackwardOp::Tanh => "nsl_tanh_backward_f32",
            BackwardOp::Silu => "nsl_silu_backward_f32",
            BackwardOp::SigmoidSrcad => "nsl_sigmoid_backward_srcad_f32",
            BackwardOp::TanhSrcad => "nsl_tanh_backward_srcad_f32",
            BackwardOp::SiluSrcad => "nsl_silu_backward_srcad_f32",
            BackwardOp::SwigluGate => "nsl_swiglu_gate_backward_f32",
        }
    }

    /// The parameter names, in order. Pinned: the launchers pass arguments
    /// positionally, and the tape-AD sigmoid/tanh kernels call their saved
    /// operand `saved` (it is the forward's output, not its input).
    pub fn param_names(self) -> &'static [&'static str] {
        match self {
            BackwardOp::Sigmoid | BackwardOp::Tanh => &["grad", "saved", "out", "n"],
            BackwardOp::SwigluGate => &["grad", "up", "input", "out", "n"],
            _ => &["grad", "input", "out", "n"],
        }
    }
}

/// `s·(1 + x·(1 − s))` in explicitly rounded steps, `s` already computed:
/// the source-AD derivative tail shared by SiLU and the SwiGLU gate.
pub(crate) fn srcad_silu_tail(b: &mut KirBuilder, x: VarId, s: VarId) -> VarId {
    let one = f32_const(b, 1.0f32.to_bits());
    let t = f32_op2(b, KirOp::SubRn, one, s);
    let t = f32_op2(b, KirOp::MulRn, x, t);
    let one = f32_const(b, 1.0f32.to_bits());
    let t = f32_op2(b, KirOp::AddRn, one, t);
    f32_op2(b, KirOp::MulRn, s, t)
}

/// Build `op` as KIR, in the hand kernel's instruction order: the index and
/// bound, the loads in parameter order (the SwiGLU gate scales `grad` by
/// `up` before it loads `input`), the derivative, one store.
pub fn build_backward(op: BackwardOp) -> KernelIR {
    let ins = vec![Storage::F32; op.param_names().len() - 2];
    build_backward_st(op, &ins, Storage::F32)
}

/// [`build_backward`] with the tensor inputs (in parameter order: `grad`,
/// `up` for the SwiGLU gate, then the saved operand) and the result stored
/// as given.
///
/// # Panics
///
/// If `ins` does not have one storage per tensor input of `op`.
pub fn build_backward_st(op: BackwardOp, ins: &[Storage], out: Storage) -> KernelIR {
    use AddressSpace::Global;
    let names = op.param_names();
    assert_eq!(ins.len(), names.len() - 2, "{}: one storage per tensor input", op.kernel_name());
    let mut b = KirBuilder::new(&variant_name(op.kernel_name(), ins, out));
    let mut params = Vec::with_capacity(names.len());
    for (k, &name) in names.iter().enumerate() {
        let ty = match name {
            "n" => KirType::U64,
            "out" => out.ptr(),
            _ => ins[k].ptr(),
        };
        params.push(b.add_param(name, ty, Global));
    }
    let param = |name: &str| params[names.iter().position(|n| *n == name).expect("a declared parameter")];
    let storage = |name: &str| ins[names.iter().position(|n| *n == name).expect("a declared parameter")];
    let (i, _, exit) = index_and_bound(&mut b, param("n"));

    let mut g = load_as_f32(&mut b, param("grad"), i, storage("grad"));
    if op == BackwardOp::SwigluGate {
        let up = load_as_f32(&mut b, param("up"), i, storage("up"));
        g = f32_op2(&mut b, KirOp::MulRn, g, up);
    }
    let saved = if matches!(op, BackwardOp::Sigmoid | BackwardOp::Tanh) { "saved" } else { "input" };
    let x = load_as_f32(&mut b, param(saved), i, storage(saved));

    let y = match op {
        BackwardOp::Relu => {
            let zero = f32_const(&mut b, 0);
            let pos = b.new_typed_var(KirType::Bool);
            b.emit(KirOp::Cmp(pos, x, zero, CmpOp::Gt));
            let zero = f32_const(&mut b, 0);
            let y = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Select(y, pos, g, zero));
            y
        }
        BackwardOp::Sigmoid => {
            let one = f32_const(&mut b, 1.0f32.to_bits());
            let t = f32_op2(&mut b, KirOp::Sub, one, x);
            let t = f32_op2(&mut b, KirOp::Mul, x, t);
            f32_op2(&mut b, KirOp::Mul, g, t)
        }
        BackwardOp::Tanh => {
            let t = f32_op2(&mut b, KirOp::Mul, x, x);
            let one = f32_const(&mut b, 1.0f32.to_bits());
            let t = f32_op2(&mut b, KirOp::Sub, one, t);
            f32_op2(&mut b, KirOp::Mul, g, t)
        }
        BackwardOp::Silu => {
            let s = sigmoid_of(&mut b, x);
            let one = f32_const(&mut b, 1.0f32.to_bits());
            let t = f32_op2(&mut b, KirOp::Sub, one, s);
            let t = f32_op2(&mut b, KirOp::Mul, x, t);
            let t = f32_op2(&mut b, KirOp::Mul, s, t);
            let t = f32_op2(&mut b, KirOp::Add, s, t);
            f32_op2(&mut b, KirOp::Mul, g, t)
        }
        BackwardOp::SigmoidSrcad => {
            let one = f32_const(&mut b, 1.0f32.to_bits());
            let t = f32_op2(&mut b, KirOp::SubRn, one, x);
            let t = f32_op2(&mut b, KirOp::MulRn, x, t);
            f32_op2(&mut b, KirOp::MulRn, g, t)
        }
        BackwardOp::TanhSrcad => {
            let t = f32_op2(&mut b, KirOp::MulRn, x, x);
            let one = f32_const(&mut b, 1.0f32.to_bits());
            let t = f32_op2(&mut b, KirOp::SubRn, one, t);
            f32_op2(&mut b, KirOp::MulRn, g, t)
        }
        BackwardOp::SiluSrcad | BackwardOp::SwigluGate => {
            let s = sigmoid_of(&mut b, x);
            let t = srcad_silu_tail(&mut b, x, s);
            f32_op2(&mut b, KirOp::MulRn, g, t)
        }
    };
    store_from_f32(&mut b, param("out"), i, y, out);
    finish(b, exit)
}

/// Build `op` and lower it to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn backward_ptx(op: BackwardOp) -> Vec<u8> {
    verified_ptx(build_backward(op))
}

/// [`build_backward_st`] lowered to a NUL-terminated PTX module.
pub fn backward_ptx_st(op: BackwardOp, ins: &[Storage], out: Storage) -> Vec<u8> {
    verified_ptx(build_backward_st(op, ins, out))
}

/// The RoPE `rotate_half` pair over the last dimension: with `col = i %
/// last_dim` and `half = last_dim / 2`, element `i` takes the partner
/// `half` away (`i + half` in the first half, `i - half` in the second).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RotateHalfOp {
    /// `nsl_rotate_half_f32`: `out[..h] = -in[h..]`, `out[h..] = in[..h]`.
    Plain,
    /// `nsl_rotate_half_neg_f32`, the fused RoPE backward
    /// `neg(rotate_half(x))`: `out[..h] = in[h..]`, `out[h..] = -in[..h]`.
    /// A negation is a sign-bit flip, so this is bit-identical to the
    /// two-launch composition it replaces.
    Neg,
}

impl RotateHalfOp {
    pub const ALL: [RotateHalfOp; 2] = [RotateHalfOp::Plain, RotateHalfOp::Neg];

    pub fn kernel_name(self) -> &'static str {
        match self {
            RotateHalfOp::Plain => "nsl_rotate_half_f32",
            RotateHalfOp::Neg => "nsl_rotate_half_neg_f32",
        }
    }
}

/// `nsl_rotate_half[_neg]_f32(a, c, n, last_dim, half)`, as the hand kernels
/// branch: `col < half` takes the first-half arm, anything else the second.
/// [`RotateHalfOp::Plain`] negates in the first arm, [`RotateHalfOp::Neg`]
/// in the second.
pub fn build_rotate_half(op: RotateHalfOp) -> KernelIR {
    build_rotate_half_st(op, Storage::F32, Storage::F32)
}

/// [`build_rotate_half`] with the operand and the result stored as given.
/// A bf16-to-bf16 rotation is exact: it moves and negates values.
pub fn build_rotate_half_st(op: RotateHalfOp, input: Storage, out: Storage) -> KernelIR {
    use AddressSpace::Global;
    let mut b = KirBuilder::new(&variant_name(op.kernel_name(), &[input], out));
    let a = b.add_param("a", input.ptr(), Global);
    let c = b.add_param("c", out.ptr(), Global);
    let n = b.add_param("n", KirType::U64, Global);
    let last_dim = b.add_param("last_dim", KirType::U64, Global);
    let half = b.add_param("half", KirType::U64, Global);
    let (i, _, exit) = index_and_bound(&mut b, n);

    let col = b.new_typed_var(KirType::U64);
    b.emit(KirOp::Rem(col, i, last_dim));
    let first = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(first, col, half, CmpOp::Lt));
    let first_block = b.new_block();
    let second_block = b.new_block();
    b.terminate(KirTerminator::CondBranch(first, KirEdge::to(first_block), KirEdge::to(second_block)));

    for (block, from_second_half) in [(second_block, false), (first_block, true)] {
        b.set_block(block);
        let src = b.new_typed_var(KirType::U64);
        b.emit(if from_second_half { KirOp::Add(src, i, half) } else { KirOp::Sub(src, i, half) });
        let v = load_as_f32(&mut b, a, src, input);
        // Plain negates what the first half reads; Neg what the second does.
        let negate = from_second_half == (op == RotateHalfOp::Plain);
        let v = if negate { f32_op1(&mut b, KirOp::Neg, v) } else { v };
        store_from_f32(&mut b, c, i, v, out);
        b.terminate(KirTerminator::Branch(KirEdge::to(exit)));
    }

    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([ELEMENTWISE_BLOCK, 1, 1]);
    b.set_launch_bounds(ELEMENTWISE_BLOCK, None);
    b.finalize()
}

/// [`build_rotate_half`] lowered to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn rotate_half_ptx(op: RotateHalfOp) -> Vec<u8> {
    verified_ptx(build_rotate_half(op))
}

/// [`build_rotate_half_st`] lowered to a NUL-terminated PTX module.
pub fn rotate_half_ptx_st(op: RotateHalfOp, input: Storage, out: Storage) -> Vec<u8> {
    verified_ptx(build_rotate_half_st(op, input, out))
}

/// The clamp adjoint's entry name.
pub const CLAMP_BACKWARD_NAME: &str = "nsl_clamp_backward_f32";

/// `nsl_clamp_backward_f32(grad, input, out, min_val, max_val, n)`:
/// `out[i] = (input[i] >= min_val && input[i] <= max_val) ? grad[i] : 0`.
/// Both comparisons are ordered, so a NaN input (or bound) passes nothing:
/// the hand kernel's `setp.ge`, `setp.le`, `and.pred`, `selp`.
pub fn build_clamp_backward() -> KernelIR {
    use AddressSpace::Global;
    let mut b = KirBuilder::new(CLAMP_BACKWARD_NAME);
    let grad = b.add_param("grad", f32_ptr(), Global);
    let input = b.add_param("input", f32_ptr(), Global);
    let out = b.add_param("out", f32_ptr(), Global);
    let lo = b.add_param("min_val", KirType::F32, Global);
    let hi = b.add_param("max_val", KirType::F32, Global);
    let n = b.add_param("n", KirType::U64, Global);
    let (i, _, exit) = index_and_bound(&mut b, n);

    let g = load_f32(&mut b, grad, i);
    let x = load_f32(&mut b, input, i);
    let above = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(above, x, lo, CmpOp::Ge));
    let below = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(below, x, hi, CmpOp::Le));
    let inside = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::And(inside, above, below));
    let zero = f32_const(&mut b, 0);
    let y = b.new_typed_var(KirType::F32);
    b.emit(KirOp::Select(y, inside, g, zero));
    store_f32(&mut b, out, i, y);
    finish(b, exit)
}

/// [`build_clamp_backward`] lowered to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn clamp_backward_ptx() -> Vec<u8> {
    verified_ptx(build_clamp_backward())
}

/// The tanh forward's entry name.
pub const TANH_NAME: &str = "nsl_tanh_f32";

/// The GELU forward's entry name.
pub const GELU_NAME: &str = "nsl_gelu_f32";

/// The GELU adjoint's entry name.
pub const GELU_BACKWARD_NAME: &str = "nsl_gelu_backward_f32";

/// Where the kernels' tanh saturates: 43.5, `0f422E0000`.
///
/// `tanh(v)` is computed as `(e − 1) / (e + 1)` with `e = 2^(2v·log2 e)`,
/// and the quotient is `div.approx.f32`. That instruction returns 0 for a
/// divisor whose magnitude is in `(2^126, 2^128)`, and NaN for `∞ / ∞`. The
/// hand kernels hit both. `nsl_tanh_f32` clamped at 44, where `e + 1` is
/// about `2^126.96`, so it returned 0 for every `x` from about 43.67 up,
/// NaN and `+∞` included. `nsl_gelu_backward_f32` did not clamp, so it
/// returned garbage and then NaN once `k(x)` passed the same point (`x`
/// about 10). At `|v| ≤ 43.5` the divisor stays below `2^125.6`.
pub const TANH_SATURATION: u32 = 0x422E_0000;

/// The GELU tanh-approximation constants: `k = 0.0356774·x³ + 0.797885·x`
/// and `k' = 0.107032·x² + 0.797885`, i.e. `√(2/π)·(0.044715·x³ + x)` and
/// its derivative. The forward and the adjoint share them.
///
/// The hand-written adjoint these kernels replaced carried two other
/// words: `0f3D124925` (0.0357143, which is 1/28) for the cubic coefficient
/// and `0f3DD8ECA1` (0.105920) for the squared slope, 0.1% and 1% away from
/// the function's. Nothing launched that kernel when the error was found
/// (the GPU forward was then the sigmoid form, with an adjoint of its own),
/// and the f64 reference in its equivalence gate was built from the same
/// two words.
const GELU_TANH_CUBIC: u32 = 0x3D12_2279;
const GELU_TANH_LINEAR: u32 = 0x3F4C_422A;
const GELU_TANH_SLOPE_SQUARE: u32 = 0x3DDB_33B6;

/// `(e − 1) / (e + 1)`, `e = 2^(2v·log2 e)`, in the hand kernels' order: the
/// doubling, the pre-scale, `ex2.approx`, then the denominator, the
/// numerator, and `div.approx.f32`. Every step is bare, as in the hand
/// kernels; none is a multiply feeding an add, so none contracts.
fn tanh_of(b: &mut KirBuilder, v: VarId) -> VarId {
    let twice = f32_op2(b, KirOp::Add, v, v);
    let log2e = f32_const(b, LOG2_E);
    let scaled = f32_op2(b, KirOp::Mul, twice, log2e);
    let e = f32_op1(b, KirOp::Exp2, scaled);
    let one = f32_const(b, 1.0f32.to_bits());
    let den = f32_op2(b, KirOp::Add, e, one);
    let one = f32_const(b, 1.0f32.to_bits());
    let num = f32_op2(b, KirOp::Sub, e, one);
    f32_op2(b, KirOp::DivApprox, num, den)
}

/// `nsl_tanh_f32(a, c, n)`: `c[i] = tanh(a[i])`.
///
/// The hand kernel's instruction sequence with the clamp moved from 44 to
/// [`TANH_SATURATION`], so the quotient never meets `div.approx.f32`'s
/// flush range. Past the clamp the result is `tanh(±43.5)`, which is ±1 in
/// f32. A NaN input is returned as it is. `min.f32`/`max.f32` return the
/// non-NaN operand, so the clamp alone would turn a NaN into `tanh(43.5)`
/// (the hand kernel turned it into 0). An ordered `setp.eq` of the input
/// with itself and a `selp` put the NaN back. For `|x| ≤ 43.5` the result
/// is the hand kernel's bit for bit.
pub fn build_tanh() -> KernelIR {
    use AddressSpace::Global;
    let mut b = KirBuilder::new(TANH_NAME);
    let a = b.add_param("a", f32_ptr(), Global);
    let c = b.add_param("c", f32_ptr(), Global);
    let n = b.add_param("n", KirType::U64, Global);
    let (i, _, exit) = index_and_bound(&mut b, n);

    let x = load_f32(&mut b, a, i);
    let hi = f32_const(&mut b, TANH_SATURATION);
    let v = f32_op2(&mut b, KirOp::Min, x, hi);
    let lo = f32_const(&mut b, TANH_SATURATION | 0x8000_0000);
    let v = f32_op2(&mut b, KirOp::Max, v, lo);
    let t = tanh_of(&mut b, v);
    let ordered = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(ordered, x, x, CmpOp::Eq));
    let y = b.new_typed_var(KirType::F32);
    b.emit(KirOp::Select(y, ordered, t, x));
    store_f32(&mut b, c, i, y);
    finish(b, exit)
}

/// [`build_tanh`] lowered to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn tanh_ptx() -> Vec<u8> {
    verified_ptx(build_tanh())
}

/// `k(x) = 0.0356774·x³ + 0.797885·x`, the argument of GELU's tanh, in the
/// hand adjoint's operation order: the cube, its coefficient, the linear
/// term, the sum. Shared by the forward and the adjoint, so the two cannot
/// disagree about the function.
fn gelu_tanh_argument(b: &mut KirBuilder, x: VarId) -> VarId {
    let x2 = f32_op2(b, KirOp::Mul, x, x);
    let x3 = f32_op2(b, KirOp::Mul, x2, x);
    let cubic = f32_const(b, GELU_TANH_CUBIC);
    let kc = f32_op2(b, KirOp::Mul, x3, cubic);
    let linear = f32_const(b, GELU_TANH_LINEAR);
    let kl = f32_op2(b, KirOp::Mul, x, linear);
    f32_op2(b, KirOp::Add, kc, kl)
}

/// `nsl_gelu_f32(a, c, n)`: `c[i] = gelu(a[i])`, the tanh approximation
///
/// `gelu(x) = 0.5·x·(1 + tanh(k))`, `k = 0.0356774·x³ + 0.797885·x`
///
/// which is `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`: PyTorch's
/// `gelu(approximate="tanh")`, and the function the CPU path, the MoE
/// expert FFN and [`build_gelu_backward`] all compute. (The GPU forward was
/// the sigmoid approximation `x·σ(1.702·x)` instead, so one model computed
/// two different functions depending on the device it ran on: they differ
/// by up to about 0.02.)
///
/// `k` is clamped to ±[`TANH_SATURATION`] before the tanh, as in
/// [`build_tanh`], so the quotient never meets `div.approx.f32`'s flush
/// range. Past the clamp `tanh` is ±1 in f32, so the result is `x` above
/// and `0.5·x·0` below. A NaN `x` makes `k` NaN, which the clamp turns into
/// the saturation point; the NaN comes back through the final multiply by
/// `x`.
pub fn build_gelu() -> KernelIR {
    use AddressSpace::Global;
    let mut b = KirBuilder::new(GELU_NAME);
    let a = b.add_param("a", f32_ptr(), Global);
    let c = b.add_param("c", f32_ptr(), Global);
    let n = b.add_param("n", KirType::U64, Global);
    let (i, _, exit) = index_and_bound(&mut b, n);

    let x = load_f32(&mut b, a, i);
    let k = gelu_tanh_argument(&mut b, x);
    let hi = f32_const(&mut b, TANH_SATURATION);
    let v = f32_op2(&mut b, KirOp::Min, k, hi);
    let lo = f32_const(&mut b, TANH_SATURATION | 0x8000_0000);
    let v = f32_op2(&mut b, KirOp::Max, v, lo);
    let t = tanh_of(&mut b, v);
    let one = f32_const(&mut b, 1.0f32.to_bits());
    let p = f32_op2(&mut b, KirOp::Add, one, t);
    let half = f32_const(&mut b, 0.5f32.to_bits());
    let hx = f32_op2(&mut b, KirOp::Mul, half, x);
    let y = f32_op2(&mut b, KirOp::Mul, hx, p);
    store_f32(&mut b, c, i, y);
    finish(b, exit)
}

/// [`build_gelu`] lowered to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn gelu_ptx() -> Vec<u8> {
    verified_ptx(build_gelu())
}

/// `nsl_gelu_backward_f32(grad, input, out, n)`: the adjoint of the GELU
/// tanh approximation ([`build_gelu`]), for tape AD and source AD alike.
///
/// `k = 0.0356774·x³ + 0.797885·x`, `t = tanh(k)`, and
/// `d = 0.5·(1 + t + x·(1 − t²)·(0.107032·x² + 0.797885))`. `out = grad·d`.
///
/// The arithmetic is the hand kernel's, bare, with the two constants
/// corrected (see [`GELU_TANH_CUBIC`]). ptxas contracts it as it did
/// (`0.797885·x` into the `k` sum, `t·t` into `1 − t²`, and so on). Past
/// [`TANH_SATURATION`] in `k` the hand kernel's tanh fell into
/// `div.approx.f32`'s flush range. Even a correct `t` there would leave
/// `1 − t²` as rounding noise multiplied by a large `x·(…)`. So two selects
/// on `k` replace the derivative with its limit: 1 above, 0 below. A NaN
/// `k` passes through both, and `x` carries its NaN into `d`. For
/// `|k| ≤ 43.5` the instruction sequence is the hand kernel's.
pub fn build_gelu_backward() -> KernelIR {
    use AddressSpace::Global;
    let mut b = KirBuilder::new(GELU_BACKWARD_NAME);
    let grad = b.add_param("grad", f32_ptr(), Global);
    let input = b.add_param("input", f32_ptr(), Global);
    let out = b.add_param("out", f32_ptr(), Global);
    let n = b.add_param("n", KirType::U64, Global);
    let (i, _, exit) = index_and_bound(&mut b, n);

    let g = load_f32(&mut b, grad, i);
    let x = load_f32(&mut b, input, i);
    let k = gelu_tanh_argument(&mut b, x);
    let t = tanh_of(&mut b, k);
    let tt = f32_op2(&mut b, KirOp::Mul, t, t);
    let one = f32_const(&mut b, 1.0f32.to_bits());
    let sech2 = f32_op2(&mut b, KirOp::Sub, one, tt);
    let p = f32_op2(&mut b, KirOp::Mul, x, x);
    let slope_sq = f32_const(&mut b, GELU_TANH_SLOPE_SQUARE);
    let p = f32_op2(&mut b, KirOp::Mul, p, slope_sq);
    let linear = f32_const(&mut b, GELU_TANH_LINEAR);
    let p = f32_op2(&mut b, KirOp::Add, p, linear);
    let p = f32_op2(&mut b, KirOp::Mul, x, p);
    let p = f32_op2(&mut b, KirOp::Mul, sech2, p);
    let p = f32_op2(&mut b, KirOp::Add, t, p);
    let one = f32_const(&mut b, 1.0f32.to_bits());
    let p = f32_op2(&mut b, KirOp::Add, one, p);
    let half = f32_const(&mut b, 0.5f32.to_bits());
    let d = f32_op2(&mut b, KirOp::Mul, half, p);

    let sat = f32_const(&mut b, TANH_SATURATION);
    let above = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(above, k, sat, CmpOp::Gt));
    let one = f32_const(&mut b, 1.0f32.to_bits());
    let d_hi = b.new_typed_var(KirType::F32);
    b.emit(KirOp::Select(d_hi, above, one, d));
    let neg_sat = f32_const(&mut b, TANH_SATURATION | 0x8000_0000);
    let below = b.new_typed_var(KirType::Bool);
    b.emit(KirOp::Cmp(below, k, neg_sat, CmpOp::Lt));
    let zero = f32_const(&mut b, 0);
    let d = b.new_typed_var(KirType::F32);
    b.emit(KirOp::Select(d, below, zero, d_hi));

    let y = f32_op2(&mut b, KirOp::Mul, g, d);
    store_f32(&mut b, out, i, y);
    finish(b, exit)
}

/// [`build_gelu_backward`] lowered to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn gelu_backward_ptx() -> Vec<u8> {
    verified_ptx(build_gelu_backward())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kir_verify::verify;

    #[test]
    fn every_binary_kernel_verifies() {
        for op in BinaryOp::ALL {
            if let Err(errors) = verify(&build_binary(op)) {
                panic!("{op:?} failed verification: {errors:?}");
            }
        }
    }

    #[test]
    fn the_signature_and_names_are_pinned() {
        let names: Vec<&str> = BinaryOp::ALL.iter().map(|o| o.kernel_name()).collect();
        assert_eq!(names, ["nsl_add_f32", "nsl_sub_f32", "nsl_mul_f32", "nsl_div_f32"]);
        for op in BinaryOp::ALL {
            let ir = build_binary(op);
            assert_eq!(ir.name, op.kernel_name());
            let params: Vec<&str> = ir.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(params, ["a", "b", "c", "n"], "{op:?}");
            assert_eq!(ir.params[3].ty, KirType::U64, "{op:?}: n is u64");
        }
    }

    #[test]
    fn every_unary_kernel_verifies_and_keeps_its_signature() {
        for op in UnaryOp::ALL {
            let ir = build_unary(op);
            if let Err(errors) = verify(&ir) {
                panic!("{op:?} failed verification: {errors:?}");
            }
            assert_eq!(ir.name, op.kernel_name());
            let params: Vec<&str> = ir.params.iter().map(|p| p.name.as_str()).collect();
            if op == UnaryOp::Clamp {
                assert_eq!(params, ["a", "c", "n", "lo", "hi"]);
                assert_eq!((ir.params[3].ty.clone(), ir.params[4].ty.clone()), (KirType::F32, KirType::F32));
            } else {
                assert_eq!(params, ["a", "c", "n"], "{op:?}");
            }
            let bytes = unary_ptx(op);
            assert_eq!(bytes.last(), Some(&0), "{op:?}");
            assert!(bytes.is_ascii(), "{op:?}");
        }
    }

    /// The approximate forms are the hand kernels': `ex2`/`lg2`/`sin`/`cos`/
    /// `rcp` `.approx`, `sqrt.rn`, and no division at all.
    #[test]
    fn the_unary_kernels_use_the_hand_kernels_math_forms() {
        let text = |op| String::from_utf8(unary_ptx(op)).unwrap();
        for (op, forms) in [
            (UnaryOp::Exp, &["mul.f32 ", "ex2.approx.f32 "][..]),
            (UnaryOp::Log, &["lg2.approx.f32 ", "mul.f32 "][..]),
            (UnaryOp::Sqrt, &["sqrt.rn.f32 "][..]),
            (UnaryOp::Sigmoid, &["neg.f32 ", "ex2.approx.f32 ", "rcp.approx.f32 "][..]),
            (UnaryOp::Sin, &["sin.approx.f32 "][..]),
            (UnaryOp::Cos, &["cos.approx.f32 "][..]),
            (UnaryOp::Sign, &["setp.gt.f32 ", "setp.lt.f32 ", "selp.f32 "][..]),
        ] {
            let t = text(op);
            for f in forms {
                assert!(t.contains(f), "{op:?} lacks {f}");
            }
        }
        for op in UnaryOp::ALL {
            assert!(!text(op).contains("div."), "{op:?}");
        }
    }

    #[test]
    fn every_scalar_kernel_verifies_and_keeps_its_signature() {
        let names: Vec<&str> = ScalarOp::ALL.iter().map(|o| o.kernel_name()).collect();
        assert_eq!(names, ["nsl_mul_scalar_f32", "nsl_add_scalar_f32", "nsl_sub_scalar_f32", "nsl_div_scalar_f32"]);
        for (op, mnemonic) in [
            (ScalarOp::Mul, "mul.f32 "),
            (ScalarOp::Add, "add.f32 "),
            (ScalarOp::Sub, "sub.f32 "),
            (ScalarOp::Div, "div.approx.f32 "),
        ] {
            let ir = build_scalar(op);
            if let Err(errors) = verify(&ir) {
                panic!("{op:?} failed verification: {errors:?}");
            }
            let params: Vec<&str> = ir.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(params, ["a", "c", "s", "n"], "{op:?}");
            assert_eq!(ir.params[2].ty, KirType::F32, "{op:?}: s is f32");
            assert_eq!(ir.params[3].ty, KirType::U64, "{op:?}: n is u64");
            let bytes = scalar_ptx(op);
            assert_eq!(bytes.last(), Some(&0), "{op:?}");
            assert!(bytes.is_ascii(), "{op:?}");
            let text = std::str::from_utf8(&bytes[..bytes.len() - 1]).unwrap();
            assert_eq!(text.matches(mnemonic).count(), 1, "{op:?}");
            assert!(!text.contains("div.rn") && !text.contains("fma"), "{op:?}");
            assert_eq!(text.contains("div."), op == ScalarOp::Div, "{op:?}");
        }
    }

    /// The two kernels that must not be contracted spell their multiply and
    /// add `.rn` and nothing bare; Muon's division and square root are the
    /// IEEE forms.
    #[test]
    fn the_uncontracted_kernels_spell_rn() {
        for (ir, names) in [
            (build_scalar_mul_add_inplace(), ["m", "g", "s", "n"]),
            (build_muon_scale_inv_frob(), ["x", "c", "stats", "n"]),
        ] {
            verify(&ir).unwrap_or_else(|e| panic!("{}: {e:?}", ir.name));
            let params: Vec<&str> = ir.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(params, names, "{}", ir.name);
        }
        let sma = String::from_utf8(scalar_mul_add_inplace_ptx()).unwrap();
        assert_eq!(sma.matches("mul.rn.f32 ").count(), 1, "{sma}");
        assert_eq!(sma.matches("add.rn.f32 ").count(), 1, "{sma}");
        assert!(!sma.contains("mul.f32 ") && !sma.contains("add.f32 ") && !sma.contains("fma"), "{sma}");
        let muon = String::from_utf8(muon_scale_inv_frob_ptx()).unwrap();
        for form in ["sqrt.rn.f32 ", "add.rn.f32 ", "div.rn.f32 ", "mul.rn.f32 ", "0f33D6BF95"] {
            assert_eq!(muon.matches(form).count(), 1, "{form}: {muon}");
        }
        assert!(!muon.contains("mul.f32 ") && !muon.contains("add.f32 ") && !muon.contains("fma"), "{muon}");
    }

    #[test]
    fn every_backward_kernel_verifies_and_keeps_its_signature() {
        for op in BackwardOp::ALL {
            let ir = build_backward(op);
            if let Err(errors) = verify(&ir) {
                panic!("{op:?} failed verification: {errors:?}");
            }
            assert_eq!(ir.name, op.kernel_name());
            let params: Vec<&str> = ir.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(params, op.param_names(), "{op:?}");
            assert_eq!(ir.params.last().map(|p| p.ty.clone()), Some(KirType::U64), "{op:?}: n is u64");
            let bytes = backward_ptx(op);
            assert_eq!(bytes.last(), Some(&0), "{op:?}");
            assert!(bytes.is_ascii(), "{op:?}");
        }
    }

    #[test]
    fn the_rotate_half_kernels_verify_and_keep_their_signature() {
        for op in RotateHalfOp::ALL {
            let ir = build_rotate_half(op);
            if let Err(errors) = verify(&ir) {
                panic!("{op:?} failed verification: {errors:?}");
            }
            assert_eq!(ir.name, op.kernel_name());
            let params: Vec<&str> = ir.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(params, ["a", "c", "n", "last_dim", "half"], "{op:?}");
            let text = String::from_utf8(rotate_half_ptx(op)).expect("ASCII");
            for mnemonic in ["rem.u64 ", "setp.lt.u64 ", "neg.f32 "] {
                assert_eq!(text.matches(mnemonic).count(), 1, "{op:?} {mnemonic}");
            }
        }
    }

    #[test]
    fn the_clamp_backward_kernel_verifies_and_keeps_its_signature() {
        let ir = build_clamp_backward();
        if let Err(errors) = verify(&ir) {
            panic!("clamp backward failed verification: {errors:?}");
        }
        assert_eq!(ir.name, CLAMP_BACKWARD_NAME);
        let params: Vec<(&str, KirType)> = ir.params.iter().map(|p| (p.name.as_str(), p.ty.clone())).collect();
        assert_eq!(
            params,
            [
                ("grad", f32_ptr()),
                ("input", f32_ptr()),
                ("out", f32_ptr()),
                ("min_val", KirType::F32),
                ("max_val", KirType::F32),
                ("n", KirType::U64),
            ]
        );
        let text = String::from_utf8(clamp_backward_ptx()).expect("ASCII");
        for mnemonic in ["setp.ge.f32 ", "setp.le.f32 ", "and.pred ", "selp.f32 "] {
            assert_eq!(text.matches(mnemonic).count(), 1, "{mnemonic}");
        }
        assert!(text.ends_with('\0'));
    }

    /// The tape-AD kernels are bare, the source-AD ones explicitly rounded
    /// in every derivative operation.
    #[test]
    fn the_backward_kernels_spell_their_rounding() {
        let text = |op| String::from_utf8(backward_ptx(op)).unwrap();
        for op in [BackwardOp::Relu, BackwardOp::Sigmoid, BackwardOp::Tanh, BackwardOp::Silu] {
            assert!(!text(op).contains(".rn."), "{op:?}");
        }
        for (op, rounded) in [
            (BackwardOp::SigmoidSrcad, 3),
            (BackwardOp::TanhSrcad, 3),
            (BackwardOp::SiluSrcad, 5),
            (BackwardOp::SwigluGate, 6),
        ] {
            let t = text(op);
            assert_eq!(t.matches(".rn.f32 ").count(), rounded, "{op:?}: {t}");
        }
        for op in BackwardOp::ALL {
            let t = text(op);
            assert!(!t.contains("div.") && !t.contains("fma."), "{op:?}");
        }
    }

    #[test]
    fn the_tanh_kernels_verify_keep_their_signatures_and_saturate() {
        for (ir, name, params) in [
            (build_tanh(), TANH_NAME, &["a", "c", "n"][..]),
            (build_gelu(), GELU_NAME, &["a", "c", "n"][..]),
            (build_gelu_backward(), GELU_BACKWARD_NAME, &["grad", "input", "out", "n"][..]),
        ] {
            verify(&ir).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert_eq!(ir.name, name);
            let names: Vec<&str> = ir.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(names, params, "{name}");
        }
        let text = |ptx: Vec<u8>| String::from_utf8(ptx).unwrap();
        let (t, f, g) = (text(tanh_ptx()), text(gelu_ptx()), text(gelu_backward_ptx()));
        // The constants are the function's, computed here rather than read
        // back: sqrt(2/pi) * 0.044715, sqrt(2/pi), and three times the first.
        let c = (2.0f64 / std::f64::consts::PI).sqrt();
        assert_eq!(GELU_TANH_CUBIC, ((c * 0.044715) as f32).to_bits());
        assert_eq!(GELU_TANH_LINEAR, (c as f32).to_bits());
        assert_eq!(GELU_TANH_SLOPE_SQUARE, ((3.0 * c * 0.044715) as f32).to_bits());
        // The forward and its adjoint are one function: the same two
        // constants in the tanh's argument.
        for constant in [GELU_TANH_CUBIC, GELU_TANH_LINEAR] {
            assert!(f.contains(&format!("0f{constant:08X}")), "forward lacks 0f{constant:08X}");
            assert!(g.contains(&format!("0f{constant:08X}")), "adjoint lacks 0f{constant:08X}");
        }
        for (name, p) in [(TANH_NAME, &t), (GELU_NAME, &f), (GELU_BACKWARD_NAME, &g)] {
            assert_eq!(p.matches("div.approx.f32 ").count(), 1, "{name}");
            assert!(p.contains(&format!("0f{TANH_SATURATION:08X}")), "{name}");
        }
        // 2·43.5·log2(e) < 126: the divisor stays out of `div.approx`'s
        // flush range.
        assert!(2.0 * f32::from_bits(TANH_SATURATION) * f32::from_bits(LOG2_E) < 126.0);
    }

    /// NUL-terminated ASCII at the ISA floor, with the arithmetic in the
    /// hand kernels' spelling: a bare `add.f32` / `sub.f32` / `mul.f32` has
    /// no contraction partner here, so it rounds as the IEEE operation does.
    #[test]
    fn the_modules_are_nul_terminated_ascii_with_the_expected_op() {
        for (op, mnemonic) in [
            (BinaryOp::Add, "add.f32 "),
            (BinaryOp::Sub, "sub.f32 "),
            (BinaryOp::Mul, "mul.f32 "),
            (BinaryOp::Div, "div.approx.f32 "),
        ] {
            let bytes = binary_ptx(op);
            assert_eq!(bytes.last(), Some(&0), "{op:?}");
            assert!(!bytes[..bytes.len() - 1].contains(&0), "{op:?}");
            assert!(bytes.is_ascii(), "{op:?}");
            let text = std::str::from_utf8(&bytes[..bytes.len() - 1]).unwrap();
            assert!(text.starts_with(".version 7.0\n.target sm_70\n"), "{op:?}");
            assert_eq!(text.matches(mnemonic).count(), 1, "{op:?}");
            assert!(text.contains(&format!(".visible .entry {}(", op.kernel_name())), "{op:?}");
        }
        let v4_ir = build_binary_v4_st(BinaryOp::Add, [Storage::F32, Storage::Bf16], Storage::F32);
        let v4_ptx = String::from_utf8(verified_ptx(v4_ir)).unwrap();
        assert!(v4_ptx.contains("nsl_add_fb_f_v4("), "{v4_ptx}");
    }
}
