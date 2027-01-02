// crates/nsl-kir/src/kernels/fp8_quant.rs
//! Ada / Hopper / Blackwell (`sm_89+`, PTX 8.1) FP8 quantization kernels built as KIR.
//!
//! | entry | purpose |
//! |---|---|
//! | `nsl_fp8_absmax_{f32,bf16}` | warp-reduced global `absmax` into a `u32` (sign-cleared IEEE-754 order) |
//! | `nsl_fp8_quant_rows_{e4m3,e5m2}_{f32,bf16}` | row-major `[rows, k]` -> packed FP8 (`k % 4 == 0`), per-tensor or per-row `f32` scale |
//! | `nsl_fp8_quant_cols_t_{e4m3,e5m2}_{f32,bf16}` | transposed `[rows, cols]` -> `[cols, rows]` packed FP8 (`rows % 4 == 0`) |
//! | `nsl_fp8_fake_round_{e4m3,e5m2}_f32` | on-device zero-D2H FP8 fake-quant round-trip for `@fp8_compute` |

use super::storage::Storage;
use crate::backend_ptx::lower_kir_to_ptx;
use crate::kernel_ir::{
    AddressSpace, CmpOp, ConstValue, KernelIR, KirBuilder, KirConst, KirEdge, KirOp,
    KirTerminator, KirType, ShuffleMode, SmemLayout, SmemRegion, VarId,
};

pub const FP8_THREADS: u32 = 256;

/// OCP FP8 element format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8Format {
    E4m3,
    E5m2,
}

impl Fp8Format {
    pub const ALL: [Fp8Format; 2] = [Fp8Format::E4m3, Fp8Format::E5m2];

    pub const fn max_finite(self) -> f32 {
        match self {
            Fp8Format::E4m3 => 448.0,
            Fp8Format::E5m2 => 57344.0,
        }
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Fp8Format::E4m3 => "e4m3",
            Fp8Format::E5m2 => "e5m2",
        }
    }
}

pub fn absmax_kernel_name(src: Storage) -> &'static str {
    match src {
        Storage::F32 => "nsl_fp8_absmax_f32",
        Storage::Bf16 => "nsl_fp8_absmax_bf16",
    }
}

pub fn quant_rows_kernel_name(fmt: Fp8Format, src: Storage) -> &'static str {
    match (fmt, src) {
        (Fp8Format::E4m3, Storage::F32) => "nsl_fp8_quant_rows_e4m3_f32",
        (Fp8Format::E4m3, Storage::Bf16) => "nsl_fp8_quant_rows_e4m3_bf16",
        (Fp8Format::E5m2, Storage::F32) => "nsl_fp8_quant_rows_e5m2_f32",
        (Fp8Format::E5m2, Storage::Bf16) => "nsl_fp8_quant_rows_e5m2_bf16",
    }
}

pub fn quant_cols_t_kernel_name(fmt: Fp8Format, src: Storage) -> &'static str {
    match (fmt, src) {
        (Fp8Format::E4m3, Storage::F32) => "nsl_fp8_quant_cols_t_e4m3_f32",
        (Fp8Format::E4m3, Storage::Bf16) => "nsl_fp8_quant_cols_t_e4m3_bf16",
        (Fp8Format::E5m2, Storage::F32) => "nsl_fp8_quant_cols_t_e5m2_f32",
        (Fp8Format::E5m2, Storage::Bf16) => "nsl_fp8_quant_cols_t_e5m2_bf16",
    }
}

pub fn fake_round_kernel_name(fmt: Fp8Format) -> &'static str {
    match fmt {
        Fp8Format::E4m3 => "nsl_fp8_fake_round_e4m3_f32",
        Fp8Format::E5m2 => "nsl_fp8_fake_round_e5m2_f32",
    }
}

pub const AMAX_TO_SCALE_KERNEL: &str = "nsl_fp8_amax_to_scale";
pub const ABSMAX_V8_BF16_KERNEL: &str = "nsl_fp8_absmax_v8_bf16";
pub const ABSMAX_V8_F32_KERNEL: &str = "nsl_fp8_absmax_v8_f32";

pub fn absmax_v4_kernel_name(src: Storage) -> &'static str {
    match src {
        Storage::F32 => "nsl_fp8_absmax_v4_f32",
        Storage::Bf16 => "nsl_fp8_absmax_v4_bf16",
    }
}

pub fn quant_rows_v4_kernel_name(fmt: Fp8Format, src: Storage) -> &'static str {
    match (fmt, src) {
        (Fp8Format::E4m3, Storage::F32) => "nsl_fp8_quant_rows_v4_e4m3_f32",
        (Fp8Format::E4m3, Storage::Bf16) => "nsl_fp8_quant_rows_v4_e4m3_bf16",
        (Fp8Format::E5m2, Storage::F32) => "nsl_fp8_quant_rows_v4_e5m2_f32",
        (Fp8Format::E5m2, Storage::Bf16) => "nsl_fp8_quant_rows_v4_e5m2_bf16",
    }
}

pub fn quant_cols_t_tiled_kernel_name(fmt: Fp8Format, src: Storage) -> &'static str {
    match (fmt, src) {
        (Fp8Format::E4m3, Storage::F32) => "nsl_fp8_quant_cols_t_tiled_e4m3_f32",
        (Fp8Format::E4m3, Storage::Bf16) => "nsl_fp8_quant_cols_t_tiled_e4m3_bf16",
        (Fp8Format::E5m2, Storage::F32) => "nsl_fp8_quant_cols_t_tiled_e5m2_f32",
        (Fp8Format::E5m2, Storage::Bf16) => "nsl_fp8_quant_cols_t_tiled_e5m2_bf16",
    }
}

pub fn quant_both_tiled_kernel_name(fmt: Fp8Format, src: Storage) -> &'static str {
    match (fmt, src) {
        (Fp8Format::E4m3, Storage::F32) => "nsl_fp8_quant_both_tiled_e4m3_f32",
        (Fp8Format::E4m3, Storage::Bf16) => "nsl_fp8_quant_both_tiled_e4m3_bf16",
        (Fp8Format::E5m2, Storage::F32) => "nsl_fp8_quant_both_tiled_e5m2_f32",
        (Fp8Format::E5m2, Storage::Bf16) => "nsl_fp8_quant_both_tiled_e5m2_bf16",
    }
}

pub fn quant_cols_t_128x32_kernel_name(fmt: Fp8Format, src: Storage) -> &'static str {
    match (fmt, src) {
        (Fp8Format::E4m3, Storage::F32) => "nsl_fp8_quant_cols_t_128x32_e4m3_f32",
        (Fp8Format::E4m3, Storage::Bf16) => "nsl_fp8_quant_cols_t_128x32_e4m3_bf16",
        (Fp8Format::E5m2, Storage::F32) => "nsl_fp8_quant_cols_t_128x32_e5m2_f32",
        (Fp8Format::E5m2, Storage::Bf16) => "nsl_fp8_quant_cols_t_128x32_e5m2_bf16",
    }
}

pub fn quant_cols_t_64x64_bf16_kernel_name(fmt: Fp8Format) -> &'static str {
    match fmt {
        Fp8Format::E4m3 => "nsl_fp8_quant_cols_t_64x64_e4m3_bf16",
        Fp8Format::E5m2 => "nsl_fp8_quant_cols_t_64x64_e5m2_bf16",
    }
}

pub fn quant_both_64x64_bf16_kernel_name(fmt: Fp8Format) -> &'static str {
    match fmt {
        Fp8Format::E4m3 => "nsl_fp8_quant_both_64x64_e4m3_bf16",
        Fp8Format::E5m2 => "nsl_fp8_quant_both_64x64_e5m2_bf16",
    }
}

pub fn quant_both_64x64_f32_kernel_name(fmt: Fp8Format) -> &'static str {
    match fmt {
        Fp8Format::E4m3 => "nsl_fp8_quant_both_64x64_e4m3_f32",
        Fp8Format::E5m2 => "nsl_fp8_quant_both_64x64_e5m2_f32",
    }
}

pub fn quant_cols_t_128x32_bf16_v4_kernel_name(fmt: Fp8Format) -> &'static str {
    match fmt {
        Fp8Format::E4m3 => "nsl_fp8_quant_cols_t_128x32_e4m3_bf16_v4",
        Fp8Format::E5m2 => "nsl_fp8_quant_cols_t_128x32_e5m2_bf16_v4",
    }
}

fn var(b: &mut KirBuilder, ty: KirType) -> VarId {
    b.new_typed_var(ty)
}

fn konst(b: &mut KirBuilder, ty: KirType, value: ConstValue) -> VarId {
    let dst = var(b, ty.clone());
    b.emit(KirOp::Const(dst, KirConst { ty, value }));
    dst
}

fn u32c(b: &mut KirBuilder, v: u32) -> VarId {
    konst(b, KirType::U32, ConstValue::U32(v))
}

fn f32c(b: &mut KirBuilder, v: f32) -> VarId {
    konst(b, KirType::F32, ConstValue::F32(v))
}

fn op2(
    b: &mut KirBuilder,
    ty: KirType,
    op: fn(VarId, VarId, VarId) -> KirOp,
    x: VarId,
    y: VarId,
) -> VarId {
    let dst = var(b, ty);
    b.emit(op(dst, x, y));
    dst
}

fn cmp(b: &mut KirBuilder, x: VarId, y: VarId, op: CmpOp) -> VarId {
    let dst = var(b, KirType::Bool);
    b.emit(KirOp::Cmp(dst, x, y, op));
    dst
}

fn select(b: &mut KirBuilder, ty: KirType, c: VarId, t: VarId, f: VarId) -> VarId {
    let dst = var(b, ty);
    b.emit(KirOp::Select(dst, c, t, f));
    dst
}

fn widen_u64(b: &mut KirBuilder, x: VarId) -> VarId {
    let dst = var(b, KirType::U64);
    b.emit(KirOp::Cast(dst, x, KirType::U64));
    dst
}

fn load_as_f32(b: &mut KirBuilder, base: VarId, idx_u64: VarId, src: Storage) -> VarId {
    let addr = var(b, src.ptr());
    b.emit(KirOp::PtrOffset(addr, base, idx_u64));
    let raw = var(b, src.elem());
    b.emit(KirOp::Load(raw, addr, AddressSpace::Global));
    match src {
        Storage::F32 => raw,
        Storage::Bf16 => {
            let wide = var(b, KirType::F32);
            b.emit(KirOp::Cast(wide, raw, KirType::F32));
            wide
        }
    }
}

fn load_vec4_as_f32(b: &mut KirBuilder, base: VarId, idx_u64: VarId, src: Storage) -> [VarId; 4] {
    let addr = var(b, src.ptr());
    b.emit(KirOp::PtrOffset(addr, base, idx_u64));
    let raw: Vec<VarId> = (0..4).map(|_| var(b, src.elem())).collect();
    b.emit(KirOp::LoadVec {
        dsts: raw.clone(),
        ptr: addr,
        space: AddressSpace::Global,
    });
    match src {
        Storage::F32 => [raw[0], raw[1], raw[2], raw[3]],
        Storage::Bf16 => [0, 1, 2, 3].map(|i| {
            let wide = var(b, KirType::F32);
            b.emit(KirOp::Cast(wide, raw[i], KirType::F32));
            wide
        }),
    }
}

fn pack_fp8x4(b: &mut KirBuilder, fmt: Fp8Format, vals: [VarId; 4]) -> VarId {
    let dst = var(b, KirType::U32);
    match fmt {
        Fp8Format::E4m3 => b.emit(KirOp::PackE4m3x4 { dst, vals }),
        Fp8Format::E5m2 => b.emit(KirOp::PackE5m2x4 { dst, vals }),
    }
    dst
}

fn unpack_fp8x2(b: &mut KirBuilder, fmt: Fp8Format, packed: VarId) -> [VarId; 2] {
    let d0 = var(b, KirType::F32);
    let d1 = var(b, KirType::F32);
    match fmt {
        Fp8Format::E4m3 => b.emit(KirOp::UnpackE4m3x2 { dst: [d0, d1], src: packed }),
        Fp8Format::E5m2 => b.emit(KirOp::UnpackE5m2x2 { dst: [d0, d1], src: packed }),
    }
    [d0, d1]
}

fn global_tid(b: &mut KirBuilder) -> (VarId, VarId) {
    let tid = var(b, KirType::U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let bid = var(b, KirType::U32);
    b.emit(KirOp::BlockIdx(bid, 0));
    let bdim = var(b, KirType::U32);
    b.emit(KirOp::BlockDim(bdim, 0));
    let base = op2(b, KirType::U32, KirOp::Mul, bid, bdim);
    let gid = op2(b, KirType::U32, KirOp::Add, base, tid);
    (tid, gid)
}

fn safe_inv_scale(b: &mut KirBuilder, scale: VarId) -> VarId {
    let zero_f = f32c(b, 0.0);
    let one_f = f32c(b, 1.0);
    let pos = cmp(b, scale, zero_f, CmpOp::Gt);
    let denom = select(b, KirType::F32, pos, scale, one_f);
    op2(b, KirType::F32, KirOp::Div, one_f, denom)
}

/// Build `nsl_fp8_absmax_{f32,bf16}(src, n, out_absmax_u32)`.
pub fn build_absmax(src_storage: Storage) -> KernelIR {
    use KirType::{Ptr, U32};
    let mut b = KirBuilder::new(absmax_kernel_name(src_storage));
    let src = b.add_param("src", src_storage.ptr(), AddressSpace::Global);
    let n = b.add_param("n", U32, AddressSpace::Global);
    let out = b.add_param("out_absmax", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);

    let entry = b.new_block();
    let loop_bb = b.new_block();
    let body_bb = b.new_block();
    let done_bb = b.new_block();
    let idx = b.add_block_param(loop_bb, U32);
    let acc = b.add_block_param(loop_bb, U32);

    b.set_block(entry);
    let (tid, gid) = global_tid(&mut b);
    let gdim = var(&mut b, U32);
    b.emit(KirOp::GridDim(gdim, 0));
    let bdim = var(&mut b, U32);
    b.emit(KirOp::BlockDim(bdim, 0));
    let stride = op2(&mut b, U32, KirOp::Mul, gdim, bdim);
    let abs_mask = u32c(&mut b, 0x7FFF_FFFF);
    let zero_u = u32c(&mut b, 0);
    b.terminate(KirTerminator::Branch(KirEdge::with(loop_bb, vec![gid, zero_u])));

    b.set_block(loop_bb);
    let in_bounds = cmp(&mut b, idx, n, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(in_bounds, KirEdge::to(body_bb), KirEdge::to(done_bb)));

    b.set_block(body_bb);
    let idx64 = widen_u64(&mut b, idx);
    let v = load_as_f32(&mut b, src, idx64, src_storage);
    let bits = var(&mut b, U32);
    b.emit(KirOp::Bitcast(bits, v));
    let mag = op2(&mut b, U32, KirOp::And, bits, abs_mask);
    let next_acc = op2(&mut b, U32, KirOp::Max, acc, mag);
    let next_idx = op2(&mut b, U32, KirOp::Add, idx, stride);
    b.terminate(KirTerminator::Branch(KirEdge::with(loop_bb, vec![next_idx, next_acc])));

    b.set_block(done_bb);
    let mut m = acc;
    for d in [16u32, 8, 4, 2, 1] {
        let lane = u32c(&mut b, d);
        let other = var(&mut b, U32);
        b.emit(KirOp::WarpShuffle {
            dst: other,
            val: m,
            lane,
            mode: ShuffleMode::Xor,
            width: 32,
        });
        m = op2(&mut b, U32, KirOp::Max, m, other);
    }
    let lane_mask = u32c(&mut b, 31);
    let lane_id = op2(&mut b, U32, KirOp::And, tid, lane_mask);
    let is_lane0 = cmp(&mut b, lane_id, zero_u, CmpOp::Eq);
    b.emit(KirOp::Predicated {
        pred: is_lane0,
        negate: false,
        op: Box::new(KirOp::AtomicMax(out, m, AddressSpace::Global)),
    });
    b.terminate(KirTerminator::Return);
    b.finalize()
}

/// Build `nsl_fp8_quant_rows_{e4m3,e5m2}_{f32,bf16}(src, out_q, scale_ptr, rows, k, rowwise)`.
pub fn build_quant_rows(fmt: Fp8Format, src_storage: Storage) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(quant_rows_kernel_name(fmt, src_storage));
    let src = b.add_param("src", src_storage.ptr(), AddressSpace::Global);
    let out_q = b.add_param("out_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let k = b.add_param("k", U32, AddressSpace::Global);
    let rowwise = b.add_param("rowwise", U32, AddressSpace::Global);

    let entry = b.new_block();
    let work_fast_bb = b.new_block();
    let work_bb = b.new_block();
    let exit_bb = b.new_block();

    b.set_block(entry);
    let (_, gid) = global_tid(&mut b);
    let c2 = u32c(&mut b, 2);
    let k_quads = op2(&mut b, U32, KirOp::Shr, k, c2);
    let total_quads = op2(&mut b, U32, KirOp::Mul, rows, k_quads);
    let in_bounds = cmp(&mut b, gid, total_quads, CmpOp::Lt);
    let two_u = u32c(&mut b, 2);
    let is_preinv = cmp(&mut b, rowwise, two_u, CmpOp::Eq);
    let preinv_ok = op2(&mut b, KirType::Bool, KirOp::And, in_bounds, is_preinv);
    let slow_check = b.new_block();
    b.terminate(KirTerminator::CondBranch(preinv_ok, KirEdge::to(work_fast_bb), KirEdge::to(slow_check)));

    b.set_block(slow_check);
    b.terminate(KirTerminator::CondBranch(in_bounds, KirEdge::to(work_bb), KirEdge::to(exit_bb)));

    b.set_block(work_fast_bb);
    let one64 = konst(&mut b, KirType::U64, ConstValue::U64(1));
    let inv_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_addr, scale_ptr, one64));
    let inv_fast = var(&mut b, F32);
    b.emit(KirOp::Load(inv_fast, inv_addr, AddressSpace::Global));
    let elem_base_f = op2(&mut b, U32, KirOp::Shl, gid, c2);
    let elem64_f = widen_u64(&mut b, elem_base_f);
    let vs_f = load_vec4_as_f32(&mut b, src, elem64_f, src_storage);
    let scaled_f = [
        op2(&mut b, F32, KirOp::Mul, vs_f[0], inv_fast),
        op2(&mut b, F32, KirOp::Mul, vs_f[1], inv_fast),
        op2(&mut b, F32, KirOp::Mul, vs_f[2], inv_fast),
        op2(&mut b, F32, KirOp::Mul, vs_f[3], inv_fast),
    ];
    let packed_f = pack_fp8x4(&mut b, fmt, scaled_f);
    let gid64_f = widen_u64(&mut b, gid);
    let out_addr_f = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(out_addr_f, out_q, gid64_f));
    b.emit(KirOp::Store(out_addr_f, packed_f, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(work_bb);
    let row = op2(&mut b, U32, KirOp::Div, gid, k_quads);
    let zero_u = u32c(&mut b, 0);
    let is_rowwise = cmp(&mut b, rowwise, zero_u, CmpOp::Ne);
    let scale_idx = select(&mut b, U32, is_rowwise, row, zero_u);
    let scale_idx64 = widen_u64(&mut b, scale_idx);
    let s_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(s_addr, scale_ptr, scale_idx64));
    let scale = var(&mut b, F32);
    b.emit(KirOp::Load(scale, s_addr, AddressSpace::Global));
    let inv_scale = safe_inv_scale(&mut b, scale);

    let elem_base = op2(&mut b, U32, KirOp::Shl, gid, c2);
    let mut scaled = [zero_u; 4];
    for (i, slot) in scaled.iter_mut().enumerate() {
        let off = u32c(&mut b, i as u32);
        let idx = op2(&mut b, U32, KirOp::Add, elem_base, off);
        let idx64 = widen_u64(&mut b, idx);
        let v = load_as_f32(&mut b, src, idx64, src_storage);
        *slot = op2(&mut b, F32, KirOp::Mul, v, inv_scale);
    }
    let packed = pack_fp8x4(&mut b, fmt, scaled);
    let gid64 = widen_u64(&mut b, gid);
    let out_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(out_addr, out_q, gid64));
    b.emit(KirOp::Store(out_addr, packed, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.finalize()
}

/// Build `nsl_fp8_quant_cols_t_{e4m3,e5m2}_{f32,bf16}(src, out_q, scale_ptr, rows, cols, rowwise)`.
pub fn build_quant_cols_t(fmt: Fp8Format, src_storage: Storage) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(quant_cols_t_kernel_name(fmt, src_storage));
    let src = b.add_param("src", src_storage.ptr(), AddressSpace::Global);
    let out_q = b.add_param("out_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let cols = b.add_param("cols", U32, AddressSpace::Global);
    let rowwise = b.add_param("rowwise", U32, AddressSpace::Global);

    let entry = b.new_block();
    let work_bb = b.new_block();
    let exit_bb = b.new_block();

    b.set_block(entry);
    let (_, gid) = global_tid(&mut b);
    let c2 = u32c(&mut b, 2);
    let r_quads = op2(&mut b, U32, KirOp::Shr, rows, c2);
    let total_quads = op2(&mut b, U32, KirOp::Mul, cols, r_quads);
    let in_bounds = cmp(&mut b, gid, total_quads, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(in_bounds, KirEdge::to(work_bb), KirEdge::to(exit_bb)));

    b.set_block(work_bb);
    let col = op2(&mut b, U32, KirOp::Div, gid, r_quads);
    let rq = op2(&mut b, U32, KirOp::Rem, gid, r_quads);
    let r_base = op2(&mut b, U32, KirOp::Shl, rq, c2);

    let zero_u = u32c(&mut b, 0);
    let is_rowwise = cmp(&mut b, rowwise, zero_u, CmpOp::Ne);
    let scale_idx = select(&mut b, U32, is_rowwise, col, zero_u);
    let scale_idx64 = widen_u64(&mut b, scale_idx);
    let s_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(s_addr, scale_ptr, scale_idx64));
    let scale = var(&mut b, F32);
    b.emit(KirOp::Load(scale, s_addr, AddressSpace::Global));
    let inv_scale = safe_inv_scale(&mut b, scale);

    let mut scaled = [zero_u; 4];
    for (i, slot) in scaled.iter_mut().enumerate() {
        let off = u32c(&mut b, i as u32);
        let r = op2(&mut b, U32, KirOp::Add, r_base, off);
        let row_off = op2(&mut b, U32, KirOp::Mul, r, cols);
        let idx = op2(&mut b, U32, KirOp::Add, row_off, col);
        let idx64 = widen_u64(&mut b, idx);
        let v = load_as_f32(&mut b, src, idx64, src_storage);
        *slot = op2(&mut b, F32, KirOp::Mul, v, inv_scale);
    }
    let packed = pack_fp8x4(&mut b, fmt, scaled);
    let gid64 = widen_u64(&mut b, gid);
    let out_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(out_addr, out_q, gid64));
    b.emit(KirOp::Store(out_addr, packed, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.finalize()
}

/// Build `nsl_fp8_fake_round_{e4m3,e5m2}_f32(src, out, inv_scale, scale, n)`.
pub fn build_fake_round(fmt: Fp8Format) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(fake_round_kernel_name(fmt));
    let src = b.add_param("src", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let out = b.add_param("out", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let inv_scale = b.add_param("inv_scale", F32, AddressSpace::Global);
    let scale = b.add_param("scale", F32, AddressSpace::Global);
    let n = b.add_param("n", U32, AddressSpace::Global);

    let entry = b.new_block();
    let work_bb = b.new_block();
    let exit_bb = b.new_block();

    b.set_block(entry);
    let (_, gid) = global_tid(&mut b);
    let c2 = u32c(&mut b, 2);
    let base = op2(&mut b, U32, KirOp::Shl, gid, c2);
    let in_bounds = cmp(&mut b, base, n, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(in_bounds, KirEdge::to(work_bb), KirEdge::to(exit_bb)));

    b.set_block(work_bb);
    let zero_u = u32c(&mut b, 0);
    let mut vals = [zero_u; 4];
    let mut preds = [zero_u; 4];
    let mut idxs64 = [zero_u; 4];
    for i in 0..4usize {
        let off = u32c(&mut b, i as u32);
        let idx = op2(&mut b, U32, KirOp::Add, base, off);
        let ok = cmp(&mut b, idx, n, CmpOp::Lt);
        let safe_idx = select(&mut b, U32, ok, idx, zero_u);
        let safe64 = widen_u64(&mut b, safe_idx);
        let v = load_as_f32(&mut b, src, safe64, Storage::F32);
        vals[i] = op2(&mut b, F32, KirOp::Mul, v, inv_scale);
        preds[i] = ok;
        idxs64[i] = safe64;
    }

    let packed = pack_fp8x4(&mut b, fmt, vals);
    let c16 = u32c(&mut b, 16);
    let hi_bits = op2(&mut b, U32, KirOp::Shr, packed, c16);
    let [u0, u1] = unpack_fp8x2(&mut b, fmt, packed);
    let [u2, u3] = unpack_fp8x2(&mut b, fmt, hi_bits);
    let unpacked = [u0, u1, u2, u3];

    for i in 0..4usize {
        let deq = op2(&mut b, F32, KirOp::Mul, unpacked[i], scale);
        let dst_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(dst_addr, out, idxs64[i]));
        b.emit(KirOp::Predicated {
            pred: preds[i],
            negate: false,
            op: Box::new(KirOp::Store(dst_addr, deq, AddressSpace::Global)),
        });
    }
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.finalize()
}

/// Build `nsl_fp8_amax_to_scale(amax_u32, scale_out_f32, max_finite)`:
/// 0-sync device kernel reading `*amax_u32`, resetting `*amax_u32 = 0`, and
/// writing `amax > 0.0 ? amax / max_finite : 1.0` to `*scale_out_f32`.
pub fn build_amax_to_scale() -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(AMAX_TO_SCALE_KERNEL);
    let amax_ptr = b.add_param("amax_ptr", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let max_finite = b.add_param("max_finite", F32, AddressSpace::Global);

    let entry = b.new_block();
    let work_bb = b.new_block();
    let exit_bb = b.new_block();

    b.set_block(entry);
    let (_, gid) = global_tid(&mut b);
    let zero_u = u32c(&mut b, 0);
    let is_zero = cmp(&mut b, gid, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(is_zero, KirEdge::to(work_bb), KirEdge::to(exit_bb)));

    b.set_block(work_bb);
    let bits = var(&mut b, U32);
    b.emit(KirOp::Load(bits, amax_ptr, AddressSpace::Global));
    b.emit(KirOp::Store(amax_ptr, zero_u, AddressSpace::Global));
    let amax = var(&mut b, F32);
    b.emit(KirOp::Bitcast(amax, bits, ));
    let zero_f = f32c(&mut b, 0.0);
    let one_f = f32c(&mut b, 1.0);
    let pos = cmp(&mut b, amax, zero_f, CmpOp::Gt);
    let raw_scale = op2(&mut b, F32, KirOp::Div, amax, max_finite);
    let scale = select(&mut b, F32, pos, raw_scale, one_f);
    let inv_scale = op2(&mut b, F32, KirOp::Div, one_f, scale);
    let one64 = konst(&mut b, KirType::U64, ConstValue::U64(1));
    let inv_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_addr, scale_ptr, one64));
    b.emit(KirOp::Store(scale_ptr, scale, AddressSpace::Global));
    b.emit(KirOp::Store(inv_addr, inv_scale, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.finalize()
}

/// Vectorized 4-element-per-load `absmax` (`n % 4 == 0`, 16-byte aligned for F32,
/// 8-byte aligned for BF16).
pub fn build_absmax_v4(src_storage: Storage) -> KernelIR {
    use KirType::{Ptr, U32};
    let mut b = KirBuilder::new(absmax_v4_kernel_name(src_storage));
    let src = b.add_param("src", src_storage.ptr(), AddressSpace::Global);
    let n = b.add_param("n", U32, AddressSpace::Global);
    let out = b.add_param("out_absmax", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "swarp".to_string(),
            bytes: 8 * 4,
            align: 4,
            elem: U32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let loop_bb = b.new_block();
    let body_bb = b.new_block();
    let done_bb = b.new_block();
    let put_bb = b.new_block();
    let sync_bb = b.new_block();
    let t0_bb = b.new_block();
    let exit_bb = b.new_block();
    let qidx = b.add_block_param(loop_bb, U32);
    let acc = b.add_block_param(loop_bb, U32);

    b.set_block(entry);
    let (tid, gid) = global_tid(&mut b);
    let gdim = var(&mut b, U32);
    b.emit(KirOp::GridDim(gdim, 0));
    let bdim = var(&mut b, U32);
    b.emit(KirOp::BlockDim(bdim, 0));
    let stride = op2(&mut b, U32, KirOp::Mul, gdim, bdim);
    let c2 = u32c(&mut b, 2);
    let n_quads = op2(&mut b, U32, KirOp::Shr, n, c2);
    let abs_mask = u32c(&mut b, 0x7FFF_FFFF);
    let zero_u = u32c(&mut b, 0);
    b.terminate(KirTerminator::Branch(KirEdge::with(loop_bb, vec![gid, zero_u])));

    b.set_block(loop_bb);
    let in_bounds = cmp(&mut b, qidx, n_quads, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(in_bounds, KirEdge::to(body_bb), KirEdge::to(done_bb)));

    b.set_block(body_bb);
    let elem_idx = op2(&mut b, U32, KirOp::Shl, qidx, c2);
    let elem64 = widen_u64(&mut b, elem_idx);
    let vs = load_vec4_as_f32(&mut b, src, elem64, src_storage);
    let mut cur = acc;
    for v in vs {
        let bits = var(&mut b, U32);
        b.emit(KirOp::Bitcast(bits, v));
        let mag = op2(&mut b, U32, KirOp::And, bits, abs_mask);
        cur = op2(&mut b, U32, KirOp::Max, cur, mag);
    }
    let next_qidx = op2(&mut b, U32, KirOp::Add, qidx, stride);
    b.terminate(KirTerminator::Branch(KirEdge::with(loop_bb, vec![next_qidx, cur])));

    b.set_block(done_bb);
    let mut m = acc;
    for d in [16u32, 8, 4, 2, 1] {
        let lane = u32c(&mut b, d);
        let other = var(&mut b, U32);
        b.emit(KirOp::WarpShuffle {
            dst: other,
            val: m,
            lane,
            mode: ShuffleMode::Xor,
            width: 32,
        });
        m = op2(&mut b, U32, KirOp::Max, m, other);
    }
    let swarp = var(&mut b, Ptr(Box::new(U32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: swarp, region: 0 });
    let lane_mask = u32c(&mut b, 31);
    let lane_id = op2(&mut b, U32, KirOp::And, tid, lane_mask);
    let c5 = u32c(&mut b, 5);
    let warp_id = op2(&mut b, U32, KirOp::Shr, tid, c5);
    let is_lane0 = cmp(&mut b, lane_id, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(is_lane0, KirEdge::to(put_bb), KirEdge::to(sync_bb)));

    b.set_block(put_bb);
    let w_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(w_addr, swarp, warp_id));
    b.emit(KirOp::Store(w_addr, m, AddressSpace::Shared));
    b.terminate(KirTerminator::Branch(KirEdge::to(sync_bb)));

    b.set_block(sync_bb);
    b.emit(KirOp::Barrier);
    let is_tid0 = cmp(&mut b, tid, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(is_tid0, KirEdge::to(t0_bb), KirEdge::to(exit_bb)));

    b.set_block(t0_bb);
    let mut bmax = zero_u;
    for w in 0..8u32 {
        let wi = u32c(&mut b, w);
        let a = var(&mut b, Ptr(Box::new(U32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(a, swarp, wi));
        let wv = var(&mut b, U32);
        b.emit(KirOp::Load(wv, a, AddressSpace::Shared));
        bmax = if w == 0 { wv } else { op2(&mut b, U32, KirOp::Max, bmax, wv) };
    }
    b.emit(KirOp::AtomicMax(out, bmax, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([FP8_THREADS, 1, 1]);
    b.set_launch_bounds(FP8_THREADS, None);
    b.finalize()
}

/// Vectorized 4-element-per-load `quant_rows` (`k % 4 == 0`, 8/16-byte aligned).
pub fn build_quant_rows_v4(fmt: Fp8Format, src_storage: Storage) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(quant_rows_v4_kernel_name(fmt, src_storage));
    let src = b.add_param("src", src_storage.ptr(), AddressSpace::Global);
    let out_q = b.add_param("out_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let k = b.add_param("k", U32, AddressSpace::Global);
    let rowwise = b.add_param("rowwise", U32, AddressSpace::Global);

    let entry = b.new_block();
    let work_fast_bb = b.new_block();
    let work_bb = b.new_block();
    let exit_bb = b.new_block();

    b.set_block(entry);
    let (_, gid) = global_tid(&mut b);
    let c2 = u32c(&mut b, 2);
    let k_quads = op2(&mut b, U32, KirOp::Shr, k, c2);
    let total_quads = op2(&mut b, U32, KirOp::Mul, rows, k_quads);
    let in_bounds = cmp(&mut b, gid, total_quads, CmpOp::Lt);
    let two_u = u32c(&mut b, 2);
    let is_preinv = cmp(&mut b, rowwise, two_u, CmpOp::Eq);
    let preinv_ok = op2(&mut b, KirType::Bool, KirOp::And, in_bounds, is_preinv);
    let slow_check = b.new_block();
    b.terminate(KirTerminator::CondBranch(preinv_ok, KirEdge::to(work_fast_bb), KirEdge::to(slow_check)));

    b.set_block(slow_check);
    b.terminate(KirTerminator::CondBranch(in_bounds, KirEdge::to(work_bb), KirEdge::to(exit_bb)));

    b.set_block(work_fast_bb);
    let one64 = konst(&mut b, KirType::U64, ConstValue::U64(1));
    let inv_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_addr, scale_ptr, one64));
    let inv_fast = var(&mut b, F32);
    b.emit(KirOp::Load(inv_fast, inv_addr, AddressSpace::Global));
    let elem_base_f = op2(&mut b, U32, KirOp::Shl, gid, c2);
    let elem64_f = widen_u64(&mut b, elem_base_f);
    let vs_f = load_vec4_as_f32(&mut b, src, elem64_f, src_storage);
    let scaled_f = [
        op2(&mut b, F32, KirOp::Mul, vs_f[0], inv_fast),
        op2(&mut b, F32, KirOp::Mul, vs_f[1], inv_fast),
        op2(&mut b, F32, KirOp::Mul, vs_f[2], inv_fast),
        op2(&mut b, F32, KirOp::Mul, vs_f[3], inv_fast),
    ];
    let packed_f = pack_fp8x4(&mut b, fmt, scaled_f);
    let gid64_f = widen_u64(&mut b, gid);
    let out_addr_f = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(out_addr_f, out_q, gid64_f));
    b.emit(KirOp::Store(out_addr_f, packed_f, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(work_bb);
    let row = op2(&mut b, U32, KirOp::Div, gid, k_quads);
    let zero_u = u32c(&mut b, 0);
    let is_rowwise = cmp(&mut b, rowwise, zero_u, CmpOp::Ne);
    let scale_idx = select(&mut b, U32, is_rowwise, row, zero_u);
    let scale_idx64 = widen_u64(&mut b, scale_idx);
    let s_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(s_addr, scale_ptr, scale_idx64));
    let scale = var(&mut b, F32);
    b.emit(KirOp::Load(scale, s_addr, AddressSpace::Global));
    let inv_scale = safe_inv_scale(&mut b, scale);

    let elem_base = op2(&mut b, U32, KirOp::Shl, gid, c2);
    let elem64 = widen_u64(&mut b, elem_base);
    let vs = load_vec4_as_f32(&mut b, src, elem64, src_storage);
    let scaled = [
        op2(&mut b, F32, KirOp::Mul, vs[0], inv_scale),
        op2(&mut b, F32, KirOp::Mul, vs[1], inv_scale),
        op2(&mut b, F32, KirOp::Mul, vs[2], inv_scale),
        op2(&mut b, F32, KirOp::Mul, vs[3], inv_scale),
    ];
    let packed = pack_fp8x4(&mut b, fmt, scaled);
    let gid64 = widen_u64(&mut b, gid);
    let out_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(out_addr, out_q, gid64));
    b.emit(KirOp::Store(out_addr, packed, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.finalize()
}

/// Coalesced 32x32 SMEM-tiled `quant_cols_t` (`rows % 32 == 0 && cols % 32 == 0`,
/// per-tensor `rowwise == 0`). Launch with `grid = [cols/32, rows/32, 1]`,
/// `block = [32, 8, 1]`. Zero bank conflicts, 100% coalesced reads & writes.
pub fn build_quant_cols_t_tiled(fmt: Fp8Format, src_storage: Storage) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(quant_cols_t_tiled_kernel_name(fmt, src_storage));
    let src = b.add_param("src", src_storage.ptr(), AddressSpace::Global);
    let out_q = b.add_param("out_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let cols = b.add_param("cols", U32, AddressSpace::Global);
    let _rowwise = b.add_param("rowwise", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "tile".to_string(),
            bytes: 32 * 33 * 4,
            align: 4,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    b.set_block(entry);
    let tx = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tx, 0));
    let ty = var(&mut b, U32);
    b.emit(KirOp::ThreadId(ty, 1));
    let bx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bx, 0));
    let by = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(by, 1));

    let c32 = u32c(&mut b, 32);
    let c33 = u32c(&mut b, 33);
    let c0 = op2(&mut b, U32, KirOp::Mul, bx, c32);
    let r0 = op2(&mut b, U32, KirOp::Mul, by, c32);

    let scale = var(&mut b, F32);
    b.emit(KirOp::Load(scale, scale_ptr, AddressSpace::Global));
    let two_u = u32c(&mut b, 2);
    let is_preinv = cmp(&mut b, _rowwise, two_u, CmpOp::Eq);
    let one64 = konst(&mut b, KirType::U64, ConstValue::U64(1));
    let inv_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_addr, scale_ptr, one64));
    let fast_inv_bb = b.new_block();
    let slow_inv_bb = b.new_block();
    let join_inv_bb = b.new_block();
    let inv_scale = b.add_block_param(join_inv_bb, F32);
    b.terminate(KirTerminator::CondBranch(is_preinv, KirEdge::to(fast_inv_bb), KirEdge::to(slow_inv_bb)));

    b.set_block(fast_inv_bb);
    let inv_fast = var(&mut b, F32);
    b.emit(KirOp::Load(inv_fast, inv_addr, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::with(join_inv_bb, vec![inv_fast])));

    b.set_block(slow_inv_bb);
    let inv_slow = safe_inv_scale(&mut b, scale);
    b.terminate(KirTerminator::Branch(KirEdge::with(join_inv_bb, vec![inv_slow])));

    b.set_block(join_inv_bb);

    let smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: smem, region: 0 });

    let ty32 = op2(&mut b, U32, KirOp::Mul, ty, c32);
    let tid = op2(&mut b, U32, KirOp::Add, ty32, tx);
    let c3 = u32c(&mut b, 3);
    let c7 = u32c(&mut b, 7);
    let c2 = u32c(&mut b, 2);
    let r_loc_in = op2(&mut b, U32, KirOp::Shr, tid, c3);
    let cq_in = op2(&mut b, U32, KirOp::And, tid, c7);
    let c_loc_in = op2(&mut b, U32, KirOp::Shl, cq_in, c2);
    let r_gl_in = op2(&mut b, U32, KirOp::Add, r0, r_loc_in);
    let col_gl_in = op2(&mut b, U32, KirOp::Add, c0, c_loc_in);
    let row_off_in = op2(&mut b, U32, KirOp::Mul, r_gl_in, cols);
    let idx_in = op2(&mut b, U32, KirOp::Add, row_off_in, col_gl_in);
    let idx64_in = widen_u64(&mut b, idx_in);
    let vs = load_vec4_as_f32(&mut b, src, idx64_in, src_storage);
    let sm_row_in = op2(&mut b, U32, KirOp::Mul, r_loc_in, c33);
    let sm_base_in = op2(&mut b, U32, KirOp::Add, sm_row_in, c_loc_in);
    for (j, &v) in vs.iter().enumerate() {
        let sv = op2(&mut b, F32, KirOp::Mul, v, inv_scale);
        let j_c = u32c(&mut b, j as u32);
        let sm_idx = op2(&mut b, U32, KirOp::Add, sm_base_in, j_c);
        let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
        b.emit(KirOp::Store(sm_addr, sv, AddressSpace::Shared));
    }

    b.emit(KirOp::Barrier);

    // Transpose store: 8 consecutive threads write 8 consecutive u32 quads per column.
    let c_loc = r_loc_in;
    let rq_loc = cq_in;
    let r_loc_base = c_loc_in;

    let zero_u = u32c(&mut b, 0);
    let mut vals = [zero_u; 4];
    for j in 0..4u32 {
        let j_c = u32c(&mut b, j);
        let r_loc = op2(&mut b, U32, KirOp::Add, r_loc_base, j_c);
        let sm_row = op2(&mut b, U32, KirOp::Mul, r_loc, c33);
        let sm_idx = op2(&mut b, U32, KirOp::Add, sm_row, c_loc);
        let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
        let sv = var(&mut b, F32);
        b.emit(KirOp::Load(sv, sm_addr, AddressSpace::Shared));
        vals[j as usize] = sv;
    }
    let packed = pack_fp8x4(&mut b, fmt, vals);

    let r_quads = op2(&mut b, U32, KirOp::Shr, rows, c2);
    let r0_q = op2(&mut b, U32, KirOp::Shr, r0, c2);
    let col_gl = op2(&mut b, U32, KirOp::Add, c0, c_loc);
    let rq_gl = op2(&mut b, U32, KirOp::Add, r0_q, rq_loc);
    let col_base = op2(&mut b, U32, KirOp::Mul, col_gl, r_quads);
    let out_idx = op2(&mut b, U32, KirOp::Add, col_base, rq_gl);
    let out_idx64 = widen_u64(&mut b, out_idx);
    let out_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(out_addr, out_q, out_idx64));
    b.emit(KirOp::Store(out_addr, packed, AddressSpace::Global));

    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([32, 8, 1]);
    b.set_launch_bounds(256, None);
    b.finalize()
}

/// Fused 32x32 SMEM-tiled `quant_rows` + `quant_cols_t` from one global read of `src`
/// (`rows % 32 == 0 && cols % 32 == 0`). Also mirrors `*scale_ptr` to `*other_scale_ptr`.
pub fn build_quant_both_tiled(fmt: Fp8Format, src_storage: Storage) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(quant_both_tiled_kernel_name(fmt, src_storage));
    let src = b.add_param("src", src_storage.ptr(), AddressSpace::Global);
    let out_rows_q = b.add_param("out_rows_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let out_cols_t_q = b.add_param("out_cols_t_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let other_scale_ptr = b.add_param("other_scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let cols = b.add_param("cols", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "tile".to_string(),
            bytes: 32 * 33 * 4,
            align: 4,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let mirror_bb = b.new_block();
    let body_bb = b.new_block();

    b.set_block(entry);
    let tx = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tx, 0));
    let ty = var(&mut b, U32);
    b.emit(KirOp::ThreadId(ty, 1));
    let bx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bx, 0));
    let by = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(by, 1));

    let one64 = konst(&mut b, KirType::U64, ConstValue::U64(1));
    let inv_in_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_in_addr, scale_ptr, one64));
    let inv_scale = var(&mut b, F32);
    b.emit(KirOp::Load(inv_scale, inv_in_addr, AddressSpace::Global));

    let zero_u = u32c(&mut b, 0);
    let or1 = op2(&mut b, U32, KirOp::Or, tx, ty);
    let or2 = op2(&mut b, U32, KirOp::Or, bx, by);
    let any_nz = op2(&mut b, U32, KirOp::Or, or1, or2);
    let is_first = cmp(&mut b, any_nz, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(is_first, KirEdge::to(mirror_bb), KirEdge::to(body_bb)));

    b.set_block(mirror_bb);
    let scale = var(&mut b, F32);
    b.emit(KirOp::Load(scale, scale_ptr, AddressSpace::Global));
    b.emit(KirOp::Store(other_scale_ptr, scale, AddressSpace::Global));
    let inv_out_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_out_addr, other_scale_ptr, one64));
    b.emit(KirOp::Store(inv_out_addr, inv_scale, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(body_bb)));

    b.set_block(body_bb);
    let c32 = u32c(&mut b, 32);
    let c33 = u32c(&mut b, 33);
    let c0 = op2(&mut b, U32, KirOp::Mul, bx, c32);
    let r0 = op2(&mut b, U32, KirOp::Mul, by, c32);
    let smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: smem, region: 0 });

    let ty32 = op2(&mut b, U32, KirOp::Mul, ty, c32);
    let tid = op2(&mut b, U32, KirOp::Add, ty32, tx);
    let c3 = u32c(&mut b, 3);
    let c7 = u32c(&mut b, 7);
    let c2 = u32c(&mut b, 2);
    let hi_loc = op2(&mut b, U32, KirOp::Shr, tid, c3);
    let lo_loc = op2(&mut b, U32, KirOp::And, tid, c7);
    let quad_base = op2(&mut b, U32, KirOp::Shl, lo_loc, c2);

    let r_gl_in = op2(&mut b, U32, KirOp::Add, r0, hi_loc);
    let col_gl_in = op2(&mut b, U32, KirOp::Add, c0, quad_base);
    let row_off_in = op2(&mut b, U32, KirOp::Mul, r_gl_in, cols);
    let idx_in = op2(&mut b, U32, KirOp::Add, row_off_in, col_gl_in);
    let idx64_in = widen_u64(&mut b, idx_in);
    let vs = load_vec4_as_f32(&mut b, src, idx64_in, src_storage);
    let sm_row_in = op2(&mut b, U32, KirOp::Mul, hi_loc, c33);
    let sm_base_in = op2(&mut b, U32, KirOp::Add, sm_row_in, quad_base);
    for (j, &v) in vs.iter().enumerate() {
        let sv = op2(&mut b, F32, KirOp::Mul, v, inv_scale);
        let j_c = u32c(&mut b, j as u32);
        let sm_idx = op2(&mut b, U32, KirOp::Add, sm_base_in, j_c);
        let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
        b.emit(KirOp::Store(sm_addr, sv, AddressSpace::Shared));
    }

    b.emit(KirOp::Barrier);

    // 1) Store Rows: r_loc = hi_loc, cq = lo_loc
    let mut row_vals = [zero_u; 4];
    for j in 0..4u32 {
        let j_c = u32c(&mut b, j);
        let c_loc = op2(&mut b, U32, KirOp::Add, quad_base, j_c);
        let sm_row = op2(&mut b, U32, KirOp::Mul, hi_loc, c33);
        let sm_idx = op2(&mut b, U32, KirOp::Add, sm_row, c_loc);
        let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
        let sv = var(&mut b, F32);
        b.emit(KirOp::Load(sv, sm_addr, AddressSpace::Shared));
        row_vals[j as usize] = sv;
    }
    let packed_row = pack_fp8x4(&mut b, fmt, row_vals);
    let c_quads = op2(&mut b, U32, KirOp::Shr, cols, c2);
    let c0_q = op2(&mut b, U32, KirOp::Shr, c0, c2);
    let r_gl = op2(&mut b, U32, KirOp::Add, r0, hi_loc);
    let cq_gl = op2(&mut b, U32, KirOp::Add, c0_q, lo_loc);
    let row_base = op2(&mut b, U32, KirOp::Mul, r_gl, c_quads);
    let out_r_idx = op2(&mut b, U32, KirOp::Add, row_base, cq_gl);
    let out_r_idx64 = widen_u64(&mut b, out_r_idx);
    let out_r_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(out_r_addr, out_rows_q, out_r_idx64));
    b.emit(KirOp::Store(out_r_addr, packed_row, AddressSpace::Global));

    // 2) Store ColsT: c_loc = hi_loc, rq = lo_loc
    let mut col_vals = [zero_u; 4];
    for j in 0..4u32 {
        let j_c = u32c(&mut b, j);
        let r_loc = op2(&mut b, U32, KirOp::Add, quad_base, j_c);
        let sm_row = op2(&mut b, U32, KirOp::Mul, r_loc, c33);
        let sm_idx = op2(&mut b, U32, KirOp::Add, sm_row, hi_loc);
        let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
        let sv = var(&mut b, F32);
        b.emit(KirOp::Load(sv, sm_addr, AddressSpace::Shared));
        col_vals[j as usize] = sv;
    }
    let packed_col = pack_fp8x4(&mut b, fmt, col_vals);
    let r_quads = op2(&mut b, U32, KirOp::Shr, rows, c2);
    let r0_q = op2(&mut b, U32, KirOp::Shr, r0, c2);
    let col_gl = op2(&mut b, U32, KirOp::Add, c0, hi_loc);
    let rq_gl = op2(&mut b, U32, KirOp::Add, r0_q, lo_loc);
    let col_base = op2(&mut b, U32, KirOp::Mul, col_gl, r_quads);
    let out_c_idx = op2(&mut b, U32, KirOp::Add, col_base, rq_gl);
    let out_c_idx64 = widen_u64(&mut b, out_c_idx);
    let out_c_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(out_c_addr, out_cols_t_q, out_c_idx64));
    b.emit(KirOp::Store(out_c_addr, packed_col, AddressSpace::Global));

    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([32, 8, 1]);
    b.set_launch_bounds(256, None);
    b.finalize()
}

fn ptx_string(ir: &KernelIR) -> String {
    String::from_utf8(lower_kir_to_ptx(ir))
        .expect("KIR PTX is ASCII")
        .trim_end_matches('\0')
        .to_string()
}

pub fn emit_absmax_ptx(src: Storage) -> String {
    ptx_string(&build_absmax(src))
}
pub fn emit_quant_rows_ptx(fmt: Fp8Format, src: Storage) -> String {
    ptx_string(&build_quant_rows(fmt, src))
}
pub fn emit_quant_cols_t_ptx(fmt: Fp8Format, src: Storage) -> String {
    ptx_string(&build_quant_cols_t(fmt, src))
}
pub fn emit_fake_round_ptx(fmt: Fp8Format) -> String {
    ptx_string(&build_fake_round(fmt))
}
pub fn emit_amax_to_scale_ptx() -> String {
    ptx_string(&build_amax_to_scale())
}
pub fn emit_absmax_v4_ptx(src: Storage) -> String {
    ptx_string(&build_absmax_v4(src))
}
pub fn emit_absmax_v8_bf16_ptx() -> String {
    ptx_string(&build_absmax_v8_bf16())
}
pub fn emit_absmax_v8_f32_ptx() -> String {
    ptx_string(&build_absmax_v8_f32())
}

/// 2x 128-bit `v4.f32` (8 F32 elements per iter) global `absmax`.
/// Preconditions: `n % 8 == 0 && src % 16 == 0`.
pub fn build_absmax_v8_f32() -> KernelIR {
    use KirType::{Ptr, U32};
    let mut b = KirBuilder::new(ABSMAX_V8_F32_KERNEL);
    let src = b.add_param("src", Storage::F32.ptr(), AddressSpace::Global);
    let n = b.add_param("n", U32, AddressSpace::Global);
    let out = b.add_param("out_absmax", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "swarp".to_string(),
            bytes: 8 * 4,
            align: 4,
            elem: U32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let loop_bb = b.new_block();
    let body_bb = b.new_block();
    let done_bb = b.new_block();
    let put_bb = b.new_block();
    let sync_bb = b.new_block();
    let t0_bb = b.new_block();
    let exit_bb = b.new_block();
    let oidx = b.add_block_param(loop_bb, U32);
    let acc = b.add_block_param(loop_bb, U32);

    b.set_block(entry);
    let (tid, gid) = global_tid(&mut b);
    let gdim = var(&mut b, U32);
    b.emit(KirOp::GridDim(gdim, 0));
    let bdim = var(&mut b, U32);
    b.emit(KirOp::BlockDim(bdim, 0));
    let stride = op2(&mut b, U32, KirOp::Mul, gdim, bdim);
    let c3 = u32c(&mut b, 3);
    let c4 = u32c(&mut b, 4);
    let n_octs = op2(&mut b, U32, KirOp::Shr, n, c3);
    let abs_mask = u32c(&mut b, 0x7FFF_FFFF);
    let zero_u = u32c(&mut b, 0);
    b.terminate(KirTerminator::Branch(KirEdge::with(loop_bb, vec![gid, zero_u])));

    b.set_block(loop_bb);
    let in_bounds = cmp(&mut b, oidx, n_octs, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(in_bounds, KirEdge::to(body_bb), KirEdge::to(done_bb)));

    b.set_block(body_bb);
    let elem0 = op2(&mut b, U32, KirOp::Shl, oidx, c3);
    let elem0_64 = widen_u64(&mut b, elem0);
    let elem1 = op2(&mut b, U32, KirOp::Add, elem0, c4);
    let elem1_64 = widen_u64(&mut b, elem1);
    let vs0 = load_vec4_as_f32(&mut b, src, elem0_64, Storage::F32);
    let vs1 = load_vec4_as_f32(&mut b, src, elem1_64, Storage::F32);
    let mut cur = acc;
    for v in vs0.into_iter().chain(vs1.into_iter()) {
        let bits = var(&mut b, U32);
        b.emit(KirOp::Bitcast(bits, v));
        let mag = op2(&mut b, U32, KirOp::And, bits, abs_mask);
        cur = op2(&mut b, U32, KirOp::Max, cur, mag);
    }
    let next_oidx = op2(&mut b, U32, KirOp::Add, oidx, stride);
    b.terminate(KirTerminator::Branch(KirEdge::with(loop_bb, vec![next_oidx, cur])));

    b.set_block(done_bb);
    let mut m = acc;
    for d in [16u32, 8, 4, 2, 1] {
        let lane = u32c(&mut b, d);
        let other = var(&mut b, U32);
        b.emit(KirOp::WarpShuffle {
            dst: other,
            val: m,
            lane,
            mode: ShuffleMode::Xor,
            width: 32,
        });
        m = op2(&mut b, U32, KirOp::Max, m, other);
    }
    let swarp = var(&mut b, Ptr(Box::new(U32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: swarp, region: 0 });
    let lane_mask = u32c(&mut b, 31);
    let lane_id = op2(&mut b, U32, KirOp::And, tid, lane_mask);
    let c5 = u32c(&mut b, 5);
    let warp_id = op2(&mut b, U32, KirOp::Shr, tid, c5);
    let is_lane0 = cmp(&mut b, lane_id, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(is_lane0, KirEdge::to(put_bb), KirEdge::to(sync_bb)));

    b.set_block(put_bb);
    let w_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(w_addr, swarp, warp_id));
    b.emit(KirOp::Store(w_addr, m, AddressSpace::Shared));
    b.terminate(KirTerminator::Branch(KirEdge::to(sync_bb)));

    b.set_block(sync_bb);
    b.emit(KirOp::Barrier);
    let is_tid0 = cmp(&mut b, tid, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(is_tid0, KirEdge::to(t0_bb), KirEdge::to(exit_bb)));

    b.set_block(t0_bb);
    let mut bmax = zero_u;
    for w in 0..8u32 {
        let wi = u32c(&mut b, w);
        let a = var(&mut b, Ptr(Box::new(U32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(a, swarp, wi));
        let wv = var(&mut b, U32);
        b.emit(KirOp::Load(wv, a, AddressSpace::Shared));
        bmax = if w == 0 { wv } else { op2(&mut b, U32, KirOp::Max, bmax, wv) };
    }
    b.emit(KirOp::AtomicMax(out, bmax, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([FP8_THREADS, 1, 1]);
    b.set_launch_bounds(FP8_THREADS, None);
    b.finalize()
}

/// 128-bit `v4.u32` (8 BF16 elements per load) global `absmax` using pure integer
/// bit manipulation (`(w & 0x7FFF_0000)` / `((w << 16) & 0x7FFF_0000)`) with zero
/// `cvt.f32.bf16`. Preconditions: `n % 8 == 0 && src % 16 == 0`.
pub fn build_absmax_v8_bf16() -> KernelIR {
    use KirType::{Ptr, U32};
    let mut b = KirBuilder::new(ABSMAX_V8_BF16_KERNEL);
    let src = b.add_param("src", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let n = b.add_param("n", U32, AddressSpace::Global);
    let out = b.add_param("out_absmax", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "swarp".to_string(),
            bytes: 8 * 4,
            align: 4,
            elem: U32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let loop_bb = b.new_block();
    let body_bb = b.new_block();
    let done_bb = b.new_block();
    let put_bb = b.new_block();
    let sync_bb = b.new_block();
    let t0_bb = b.new_block();
    let exit_bb = b.new_block();
    let qidx = b.add_block_param(loop_bb, U32);
    let acc = b.add_block_param(loop_bb, U32);

    b.set_block(entry);
    let (tid, gid) = global_tid(&mut b);
    let gdim = var(&mut b, U32);
    b.emit(KirOp::GridDim(gdim, 0));
    let bdim = var(&mut b, U32);
    b.emit(KirOp::BlockDim(bdim, 0));
    let stride = op2(&mut b, U32, KirOp::Mul, gdim, bdim);
    let c2 = u32c(&mut b, 2);
    let c3 = u32c(&mut b, 3);
    let c16 = u32c(&mut b, 16);
    let n_octs = op2(&mut b, U32, KirOp::Shr, n, c3);
    let mask_hi = u32c(&mut b, 0x7FFF_0000);
    let zero_u = u32c(&mut b, 0);
    b.terminate(KirTerminator::Branch(KirEdge::with(loop_bb, vec![gid, zero_u])));

    b.set_block(loop_bb);
    let in_bounds = cmp(&mut b, qidx, n_octs, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(in_bounds, KirEdge::to(body_bb), KirEdge::to(done_bb)));

    b.set_block(body_bb);
    let w_idx = op2(&mut b, U32, KirOp::Shl, qidx, c2);
    let w_idx64 = widen_u64(&mut b, w_idx);
    let addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(addr, src, w_idx64));
    let ws: Vec<VarId> = (0..4).map(|_| var(&mut b, U32)).collect();
    b.emit(KirOp::LoadVec {
        dsts: ws.clone(),
        ptr: addr,
        space: AddressSpace::Global,
    });
    let mut cur = acc;
    for w in ws {
        let hi = op2(&mut b, U32, KirOp::And, w, mask_hi);
        let sh = op2(&mut b, U32, KirOp::Shl, w, c16);
        let lo = op2(&mut b, U32, KirOp::And, sh, mask_hi);
        cur = op2(&mut b, U32, KirOp::Max, cur, hi);
        cur = op2(&mut b, U32, KirOp::Max, cur, lo);
    }
    let next_qidx = op2(&mut b, U32, KirOp::Add, qidx, stride);
    b.terminate(KirTerminator::Branch(KirEdge::with(loop_bb, vec![next_qidx, cur])));

    b.set_block(done_bb);
    let mut m = acc;
    for d in [16u32, 8, 4, 2, 1] {
        let lane = u32c(&mut b, d);
        let other = var(&mut b, U32);
        b.emit(KirOp::WarpShuffle {
            dst: other,
            val: m,
            lane,
            mode: ShuffleMode::Xor,
            width: 32,
        });
        m = op2(&mut b, U32, KirOp::Max, m, other);
    }
    let swarp = var(&mut b, Ptr(Box::new(U32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: swarp, region: 0 });
    let lane_mask = u32c(&mut b, 31);
    let lane_id = op2(&mut b, U32, KirOp::And, tid, lane_mask);
    let c5 = u32c(&mut b, 5);
    let warp_id = op2(&mut b, U32, KirOp::Shr, tid, c5);
    let is_lane0 = cmp(&mut b, lane_id, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(is_lane0, KirEdge::to(put_bb), KirEdge::to(sync_bb)));

    b.set_block(put_bb);
    let w_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(w_addr, swarp, warp_id));
    b.emit(KirOp::Store(w_addr, m, AddressSpace::Shared));
    b.terminate(KirTerminator::Branch(KirEdge::to(sync_bb)));

    b.set_block(sync_bb);
    b.emit(KirOp::Barrier);
    let is_tid0 = cmp(&mut b, tid, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(is_tid0, KirEdge::to(t0_bb), KirEdge::to(exit_bb)));

    b.set_block(t0_bb);
    let mut bmax = zero_u;
    for w in 0..8u32 {
        let wi = u32c(&mut b, w);
        let a = var(&mut b, Ptr(Box::new(U32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(a, swarp, wi));
        let wv = var(&mut b, U32);
        b.emit(KirOp::Load(wv, a, AddressSpace::Shared));
        bmax = if w == 0 { wv } else { op2(&mut b, U32, KirOp::Max, bmax, wv) };
    }
    b.emit(KirOp::AtomicMax(out, bmax, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([FP8_THREADS, 1, 1]);
    b.set_launch_bounds(FP8_THREADS, None);
    b.finalize()
}
pub fn emit_quant_rows_v4_ptx(fmt: Fp8Format, src: Storage) -> String {
    ptx_string(&build_quant_rows_v4(fmt, src))
}
pub fn emit_quant_cols_t_tiled_ptx(fmt: Fp8Format, src: Storage) -> String {
    ptx_string(&build_quant_cols_t_tiled(fmt, src))
}
pub fn emit_quant_both_tiled_ptx(fmt: Fp8Format, src: Storage) -> String {
    ptx_string(&build_quant_both_tiled(fmt, src))
}
pub fn emit_quant_cols_t_128x32_ptx(fmt: Fp8Format, src: Storage) -> String {
    ptx_string(&build_quant_cols_t_128x32(fmt, src))
}
pub fn emit_quant_cols_t_64x64_bf16_ptx(fmt: Fp8Format) -> String {
    ptx_string(&build_quant_cols_t_64x64_bf16(fmt))
}
pub fn emit_quant_both_64x64_bf16_ptx(fmt: Fp8Format) -> String {
    ptx_string(&build_quant_both_64x64_bf16(fmt))
}
pub fn emit_quant_both_64x64_f32_ptx(fmt: Fp8Format) -> String {
    ptx_string(&build_quant_both_64x64_f32(fmt))
}
pub fn emit_quant_cols_t_128x32_bf16_v4_ptx(fmt: Fp8Format) -> String {
    ptx_string(&build_quant_cols_t_128x32_bf16_v4(fmt))
}

fn emit_phase1_64x64_f32(
    b: &mut KirBuilder,
    src_f32: VarId,
    smem: VarId,
    inv_scale: VarId,
    r0: VarId,
    c0: VarId,
    cols: VarId,
    tx: VarId,
    ty: VarId,
) {
    use KirType::{F32, Ptr, U32};
    let c1 = u32c(b, 1);
    let c2 = u32c(b, 2);
    let c4 = u32c(b, 4);
    let c5 = u32c(b, 5);
    let c6 = u32c(b, 6);
    let c15 = u32c(b, 15);
    let ty2 = op2(b, U32, KirOp::Shl, ty, c1);
    let lane_r = op2(b, U32, KirOp::Shr, tx, c4);
    let r_base_in = op2(b, U32, KirOp::Add, ty2, lane_r);
    let tx_15 = op2(b, U32, KirOp::And, tx, c15);
    let c_loc_base = op2(b, U32, KirOp::Shl, tx_15, c2);
    let c_bit5_shr = op2(b, U32, KirOp::Shr, c_loc_base, c5);
    let c_bit5 = op2(b, U32, KirOp::And, c_bit5_shr, c1);
    let col_gl = op2(b, U32, KirOp::Add, c0, c_loc_base);

    for iter in 0..4u32 {
        let r_loc = if iter == 0 {
            r_base_in
        } else {
            let off = u32c(b, iter * 16);
            op2(b, U32, KirOp::Add, r_base_in, off)
        };
        let r_gl = op2(b, U32, KirOp::Add, r0, r_loc);
        let row_off = op2(b, U32, KirOp::Mul, r_gl, cols);
        let elem_idx = op2(b, U32, KirOp::Add, row_off, col_gl);
        let elem_idx64 = widen_u64(b, elem_idx);
        let vs = load_vec4_as_f32(b, src_f32, elem_idx64, Storage::F32);
        let r_row_off = op2(b, U32, KirOp::Shl, r_loc, c6);
        let m_r = swiz_m_r_64x64(b, r_loc);
        let m_all = op2(b, U32, KirOp::Xor, m_r, c_bit5);
        for (j, &v) in vs.iter().enumerate() {
            let sv = op2(b, F32, KirOp::Mul, v, inv_scale);
            let c_j = if j == 0 {
                c_loc_base
            } else {
                let jc = u32c(b, j as u32);
                op2(b, U32, KirOp::Add, c_loc_base, jc)
            };
            let c_swiz = op2(b, U32, KirOp::Xor, c_j, m_all);
            let sm_idx = op2(b, U32, KirOp::Add, r_row_off, c_swiz);
            let sm_addr = var(b, Ptr(Box::new(F32), AddressSpace::Shared));
            b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
            b.emit(KirOp::Store(sm_addr, sv, AddressSpace::Shared));
        }
    }
}

/// Fused 64x64 zero-bank-conflict SMEM-tiled `quant_rows` + `quant_cols_t` for F32
/// using 128-bit `v4.f32` global loads (`rows % 64 == 0 && cols % 64 == 0 && src % 16 == 0`).
pub fn build_quant_both_64x64_f32(fmt: Fp8Format) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(quant_both_64x64_f32_kernel_name(fmt));
    let src = b.add_param("src", Storage::F32.ptr(), AddressSpace::Global);
    let out_rows_q = b.add_param("out_rows_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let out_cols_t_q = b.add_param("out_cols_t_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let other_scale_ptr = b.add_param("other_scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let cols = b.add_param("cols", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "tile".to_string(),
            bytes: 64 * 64 * 4,
            align: 4,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let mirror_bb = b.new_block();
    let body_bb = b.new_block();

    b.set_block(entry);
    let tx = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tx, 0));
    let ty = var(&mut b, U32);
    b.emit(KirOp::ThreadId(ty, 1));
    let bx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bx, 0));
    let by = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(by, 1));

    let one64 = konst(&mut b, KirType::U64, ConstValue::U64(1));
    let inv_in_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_in_addr, scale_ptr, one64));
    let inv_scale = var(&mut b, F32);
    b.emit(KirOp::Load(inv_scale, inv_in_addr, AddressSpace::Global));

    let zero_u = u32c(&mut b, 0);
    let or1 = op2(&mut b, U32, KirOp::Or, tx, ty);
    let or2 = op2(&mut b, U32, KirOp::Or, bx, by);
    let any_nz = op2(&mut b, U32, KirOp::Or, or1, or2);
    let is_first = cmp(&mut b, any_nz, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(is_first, KirEdge::to(mirror_bb), KirEdge::to(body_bb)));

    b.set_block(mirror_bb);
    let scale = var(&mut b, F32);
    b.emit(KirOp::Load(scale, scale_ptr, AddressSpace::Global));
    b.emit(KirOp::Store(other_scale_ptr, scale, AddressSpace::Global));
    let inv_out_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_out_addr, other_scale_ptr, one64));
    b.emit(KirOp::Store(inv_out_addr, inv_scale, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(body_bb)));

    b.set_block(body_bb);
    let c64 = u32c(&mut b, 64);
    let c0 = op2(&mut b, U32, KirOp::Mul, bx, c64);
    let r0 = op2(&mut b, U32, KirOp::Mul, by, c64);
    let smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: smem, region: 0 });
    emit_phase1_64x64_f32(&mut b, src, smem, inv_scale, r0, c0, cols, tx, ty);
    b.emit(KirOp::Barrier);

    let c1 = u32c(&mut b, 1);
    let c2 = u32c(&mut b, 2);
    let c4 = u32c(&mut b, 4);
    let c5 = u32c(&mut b, 5);
    let c6 = u32c(&mut b, 6);
    let c15 = u32c(&mut b, 15);
    let ty2 = op2(&mut b, U32, KirOp::Shl, ty, c1);
    let sub_r = op2(&mut b, U32, KirOp::Shr, tx, c4);
    let r_loc_base = op2(&mut b, U32, KirOp::Add, ty2, sub_r);
    let cq_loc = op2(&mut b, U32, KirOp::And, tx, c15);
    let c_loc_base = op2(&mut b, U32, KirOp::Shl, cq_loc, c2);
    let c_bit5_shr = op2(&mut b, U32, KirOp::Shr, c_loc_base, c5);
    let c_bit5 = op2(&mut b, U32, KirOp::And, c_bit5_shr, c1);
    let c_quads = op2(&mut b, U32, KirOp::Shr, cols, c2);
    let c0_q = op2(&mut b, U32, KirOp::Shr, c0, c2);
    let cq_gl = op2(&mut b, U32, KirOp::Add, c0_q, cq_loc);

    for iter in 0..4u32 {
        let r_loc = if iter == 0 {
            r_loc_base
        } else {
            let off = u32c(&mut b, iter * 16);
            op2(&mut b, U32, KirOp::Add, r_loc_base, off)
        };
        let r_row_off = op2(&mut b, U32, KirOp::Shl, r_loc, c6);
        let m_r = swiz_m_r_64x64(&mut b, r_loc);
        let m_all = op2(&mut b, U32, KirOp::Xor, m_r, c_bit5);
        let mut row_vals = [zero_u; 4];
        for j in 0..4u32 {
            let c_loc = if j == 0 {
                c_loc_base
            } else {
                let jc = u32c(&mut b, j);
                op2(&mut b, U32, KirOp::Add, c_loc_base, jc)
            };
            let c_swiz = op2(&mut b, U32, KirOp::Xor, c_loc, m_all);
            let sm_idx = op2(&mut b, U32, KirOp::Add, r_row_off, c_swiz);
            let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
            b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
            let sv = var(&mut b, F32);
            b.emit(KirOp::Load(sv, sm_addr, AddressSpace::Shared));
            row_vals[j as usize] = sv;
        }
        let packed_row = pack_fp8x4(&mut b, fmt, row_vals);
        let r_gl = op2(&mut b, U32, KirOp::Add, r0, r_loc);
        let row_base = op2(&mut b, U32, KirOp::Mul, r_gl, c_quads);
        let out_r_idx = op2(&mut b, U32, KirOp::Add, row_base, cq_gl);
        let out_r_idx64 = widen_u64(&mut b, out_r_idx);
        let out_r_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(out_r_addr, out_rows_q, out_r_idx64));
        b.emit(KirOp::Store(out_r_addr, packed_row, AddressSpace::Global));
    }

    emit_phase2_cols_t_64x64(&mut b, fmt, smem, out_cols_t_q, r0, c0, rows, tx, ty);

    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([32, 8, 1]);
    b.set_launch_bounds(256, None);
    b.finalize()
}

fn swiz_m_r_128x32(b: &mut KirBuilder, r_loc: VarId) -> VarId {
    use KirType::U32;
    let c2 = u32c(b, 2);
    let c3 = u32c(b, 3);
    let c7 = u32c(b, 7);
    let c0x18 = u32c(b, 0x18);
    let r_low3 = op2(b, U32, KirOp::And, r_loc, c7);
    let r_shr3 = op2(b, U32, KirOp::Shr, r_loc, c3);
    let r_mid2 = op2(b, U32, KirOp::And, r_shr3, c3);
    let r_shr2 = op2(b, U32, KirOp::Shr, r_loc, c2);
    let r_hi2 = op2(b, U32, KirOp::And, r_shr2, c0x18);
    let t = op2(b, U32, KirOp::Xor, r_low3, r_mid2);
    op2(b, U32, KirOp::Xor, t, r_hi2)
}

/// Vectorized 128x32 BF16 `quant_cols_t` using 128-bit `v4.u32` global loads
/// AND 128-byte coalesced `ColsT` writes with zero-bank-conflict SMEM swizzle.
/// Preconditions: `rows % 128 == 0 && cols % 32 == 0 && src % 16 == 0`.
pub fn build_quant_cols_t_128x32_bf16_v4(fmt: Fp8Format) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(quant_cols_t_128x32_bf16_v4_kernel_name(fmt));
    let src = b.add_param("src", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let out_q = b.add_param("out_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let cols = b.add_param("cols", U32, AddressSpace::Global);
    let _rowwise = b.add_param("rowwise", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "tile".to_string(),
            bytes: 128 * 32 * 4,
            align: 4,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    b.set_block(entry);
    let tx = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tx, 0));
    let ty = var(&mut b, U32);
    b.emit(KirOp::ThreadId(ty, 1));
    let bx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bx, 0));
    let by = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(by, 1));

    let c2 = u32c(&mut b, 2);
    let c3 = u32c(&mut b, 3);
    let c5 = u32c(&mut b, 5);
    let c32 = u32c(&mut b, 32);
    let c128 = u32c(&mut b, 128);
    let c0 = op2(&mut b, U32, KirOp::Mul, bx, c32);
    let r0 = op2(&mut b, U32, KirOp::Mul, by, c128);

    let scale = var(&mut b, F32);
    b.emit(KirOp::Load(scale, scale_ptr, AddressSpace::Global));
    let two_u = u32c(&mut b, 2);
    let is_preinv = cmp(&mut b, _rowwise, two_u, CmpOp::Eq);
    let one64 = konst(&mut b, KirType::U64, ConstValue::U64(1));
    let inv_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_addr, scale_ptr, one64));
    let fast_inv_bb = b.new_block();
    let slow_inv_bb = b.new_block();
    let join_inv_bb = b.new_block();
    let inv_scale = b.add_block_param(join_inv_bb, F32);
    b.terminate(KirTerminator::CondBranch(is_preinv, KirEdge::to(fast_inv_bb), KirEdge::to(slow_inv_bb)));

    b.set_block(fast_inv_bb);
    let inv_fast = var(&mut b, F32);
    b.emit(KirOp::Load(inv_fast, inv_addr, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::with(join_inv_bb, vec![inv_fast])));

    b.set_block(slow_inv_bb);
    let inv_slow = safe_inv_scale(&mut b, scale);
    b.terminate(KirTerminator::Branch(KirEdge::with(join_inv_bb, vec![inv_slow])));

    b.set_block(join_inv_bb);
    let smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: smem, region: 0 });

    let ty32 = op2(&mut b, U32, KirOp::Shl, ty, c5);
    let tid = op2(&mut b, U32, KirOp::Add, ty32, tx);
    let col_oct = op2(&mut b, U32, KirOp::And, tid, c3);
    let c_loc_base = op2(&mut b, U32, KirOp::Shl, col_oct, c3);
    let sub_r = op2(&mut b, U32, KirOp::Shr, tid, c2);
    let col_gl = op2(&mut b, U32, KirOp::Add, c0, c_loc_base);

    for iter in 0..2u32 {
        let r_loc = if iter == 0 {
            sub_r
        } else {
            let off = u32c(&mut b, 64);
            op2(&mut b, U32, KirOp::Add, sub_r, off)
        };
        let r_gl = op2(&mut b, U32, KirOp::Add, r0, r_loc);
        let row_off = op2(&mut b, U32, KirOp::Mul, r_gl, cols);
        let elem_idx = op2(&mut b, U32, KirOp::Add, row_off, col_gl);
        let vs = load_bf16x8_as_f32(&mut b, src, elem_idx);
        let m_r = swiz_m_r_128x32(&mut b, r_loc);
        let r_row_off = op2(&mut b, U32, KirOp::Shl, r_loc, c5);
        for (j, &v) in vs.iter().enumerate() {
            let sv = op2(&mut b, F32, KirOp::Mul, v, inv_scale);
            let c_j = if j == 0 {
                c_loc_base
            } else {
                let jc = u32c(&mut b, j as u32);
                op2(&mut b, U32, KirOp::Add, c_loc_base, jc)
            };
            let c_swiz = op2(&mut b, U32, KirOp::Xor, c_j, m_r);
            let sm_idx = op2(&mut b, U32, KirOp::Add, r_row_off, c_swiz);
            let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
            b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
            b.emit(KirOp::Store(sm_addr, sv, AddressSpace::Shared));
        }
    }

    b.emit(KirOp::Barrier);

    let r_quads = op2(&mut b, U32, KirOp::Shr, rows, c2);
    let r0_q = op2(&mut b, U32, KirOp::Shr, r0, c2);
    let rq_gl = op2(&mut b, U32, KirOp::Add, r0_q, tx);
    let r_loc_base = op2(&mut b, U32, KirOp::Shl, tx, c2);
    let zero_u = u32c(&mut b, 0);
    let mut r_row_offs = [zero_u; 4];
    let mut m_rs = [zero_u; 4];
    for j in 0..4u32 {
        let r_loc = if j == 0 {
            r_loc_base
        } else {
            let jc = u32c(&mut b, j);
            op2(&mut b, U32, KirOp::Add, r_loc_base, jc)
        };
        r_row_offs[j as usize] = op2(&mut b, U32, KirOp::Shl, r_loc, c5);
        m_rs[j as usize] = swiz_m_r_128x32(&mut b, r_loc);
    }

    for w in 0..4u32 {
        let c_loc = if w == 0 {
            ty
        } else {
            let w_off = u32c(&mut b, w * 8);
            op2(&mut b, U32, KirOp::Add, ty, w_off)
        };
        let mut vals = [zero_u; 4];
        for j in 0..4usize {
            let c_swiz = op2(&mut b, U32, KirOp::Xor, c_loc, m_rs[j]);
            let sm_idx = op2(&mut b, U32, KirOp::Add, r_row_offs[j], c_swiz);
            let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
            b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
            let sv = var(&mut b, F32);
            b.emit(KirOp::Load(sv, sm_addr, AddressSpace::Shared));
            vals[j] = sv;
        }
        let packed = pack_fp8x4(&mut b, fmt, vals);
        let col_gl = op2(&mut b, U32, KirOp::Add, c0, c_loc);
        let col_base = op2(&mut b, U32, KirOp::Mul, col_gl, r_quads);
        let out_idx = op2(&mut b, U32, KirOp::Add, col_base, rq_gl);
        let out_idx64 = widen_u64(&mut b, out_idx);
        let out_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(out_addr, out_q, out_idx64));
        b.emit(KirOp::Store(out_addr, packed, AddressSpace::Global));
    }

    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([32, 8, 1]);
    b.set_launch_bounds(256, None);
    b.finalize()
}

fn load_bf16x8_as_f32(b: &mut KirBuilder, src_u32: VarId, elem_idx_u32: VarId) -> [VarId; 8] {
    use KirType::{F32, Ptr, U32};
    let c1 = u32c(b, 1);
    let c16 = u32c(b, 16);
    let mask_hi = u32c(b, 0xFFFF_0000);
    let w_idx = op2(b, U32, KirOp::Shr, elem_idx_u32, c1);
    let w_idx64 = widen_u64(b, w_idx);
    let addr = var(b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(addr, src_u32, w_idx64));
    let ws: Vec<VarId> = (0..4).map(|_| var(b, U32)).collect();
    b.emit(KirOp::LoadVec {
        dsts: ws.clone(),
        ptr: addr,
        space: AddressSpace::Global,
    });
    let zero_f = f32c(b, 0.0);
    let mut out = [zero_f; 8];
    for (k, w) in ws.into_iter().enumerate() {
        let lo_bits = op2(b, U32, KirOp::Shl, w, c16);
        let hi_bits = op2(b, U32, KirOp::And, w, mask_hi);
        let lo_f = var(b, F32);
        let hi_f = var(b, F32);
        b.emit(KirOp::Bitcast(lo_f, lo_bits));
        b.emit(KirOp::Bitcast(hi_f, hi_bits));
        out[k * 2] = lo_f;
        out[k * 2 + 1] = hi_f;
    }
    out
}

fn swiz_m_r_64x64(b: &mut KirBuilder, r_loc: VarId) -> VarId {
    use KirType::U32;
    let c1 = u32c(b, 1);
    let c2 = u32c(b, 2);
    let c5 = u32c(b, 5);
    let c7 = u32c(b, 7);
    let r_shr2 = op2(b, U32, KirOp::Shr, r_loc, c2);
    let r_2_7 = op2(b, U32, KirOp::And, r_shr2, c7);
    let p0 = op2(b, U32, KirOp::Shl, r_2_7, c2);
    let r_bit0 = op2(b, U32, KirOp::And, r_loc, c1);
    let r_shr5 = op2(b, U32, KirOp::Shr, r_loc, c5);
    let r_bit5 = op2(b, U32, KirOp::And, r_shr5, c1);
    let x05 = op2(b, U32, KirOp::Xor, r_bit0, r_bit5);
    let p1 = op2(b, U32, KirOp::Shl, x05, c1);
    let r_shr1 = op2(b, U32, KirOp::Shr, r_loc, c1);
    let r_bit1 = op2(b, U32, KirOp::And, r_shr1, c1);
    let p2 = op2(b, U32, KirOp::Shl, r_bit1, c2);
    let t = op2(b, U32, KirOp::Xor, p0, p1);
    op2(b, U32, KirOp::Xor, t, p2)
}

fn emit_phase1_64x64_bf16(
    b: &mut KirBuilder,
    src_u32: VarId,
    smem: VarId,
    inv_scale: VarId,
    r0: VarId,
    c0: VarId,
    cols: VarId,
    tx: VarId,
    ty: VarId,
) {
    use KirType::{F32, Ptr, U32};
    let c1 = u32c(b, 1);
    let c2 = u32c(b, 2);
    let c3 = u32c(b, 3);
    let c5 = u32c(b, 5);
    let c6 = u32c(b, 6);
    let c7 = u32c(b, 7);
    let ty4 = op2(b, U32, KirOp::Shl, ty, c2);
    let lane_r = op2(b, U32, KirOp::Shr, tx, c3);
    let r_base_in = op2(b, U32, KirOp::Add, ty4, lane_r);
    let tx_7 = op2(b, U32, KirOp::And, tx, c7);
    let c_loc_base = op2(b, U32, KirOp::Shl, tx_7, c3);
    let c_bit5_shr = op2(b, U32, KirOp::Shr, c_loc_base, c5);
    let c_bit5 = op2(b, U32, KirOp::And, c_bit5_shr, c1);
    let col_gl = op2(b, U32, KirOp::Add, c0, c_loc_base);

    for iter in 0..2u32 {
        let r_loc = if iter == 0 {
            r_base_in
        } else {
            let off = u32c(b, 32);
            op2(b, U32, KirOp::Add, r_base_in, off)
        };
        let r_gl = op2(b, U32, KirOp::Add, r0, r_loc);
        let row_off = op2(b, U32, KirOp::Mul, r_gl, cols);
        let elem_idx = op2(b, U32, KirOp::Add, row_off, col_gl);
        let vs = load_bf16x8_as_f32(b, src_u32, elem_idx);

        let r_row_off = op2(b, U32, KirOp::Shl, r_loc, c6);
        let m_r = swiz_m_r_64x64(b, r_loc);
        let m_all = op2(b, U32, KirOp::Xor, m_r, c_bit5);
        for (j, &v) in vs.iter().enumerate() {
            let sv = op2(b, F32, KirOp::Mul, v, inv_scale);
            let c_j = if j == 0 {
                c_loc_base
            } else {
                let jc = u32c(b, j as u32);
                op2(b, U32, KirOp::Add, c_loc_base, jc)
            };
            let c_swiz = op2(b, U32, KirOp::Xor, c_j, m_all);
            let sm_idx = op2(b, U32, KirOp::Add, r_row_off, c_swiz);
            let sm_addr = var(b, Ptr(Box::new(F32), AddressSpace::Shared));
            b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
            b.emit(KirOp::Store(sm_addr, sv, AddressSpace::Shared));
        }
    }
}

fn emit_phase2_cols_t_64x64(
    b: &mut KirBuilder,
    fmt: Fp8Format,
    smem: VarId,
    out_cols_t_q: VarId,
    r0: VarId,
    c0: VarId,
    rows: VarId,
    tx: VarId,
    ty: VarId,
) {
    use KirType::{F32, Ptr, U32};
    let c1 = u32c(b, 1);
    let c2 = u32c(b, 2);
    let c4 = u32c(b, 4);
    let c5 = u32c(b, 5);
    let c6 = u32c(b, 6);
    let c15 = u32c(b, 15);
    let ty2 = op2(b, U32, KirOp::Shl, ty, c1);
    let sub_c = op2(b, U32, KirOp::Shr, tx, c4);
    let c_loc_base = op2(b, U32, KirOp::Add, ty2, sub_c);
    let rq_loc = op2(b, U32, KirOp::And, tx, c15);
    let r_loc_base = op2(b, U32, KirOp::Shl, rq_loc, c2);
    let r_quads = op2(b, U32, KirOp::Shr, rows, c2);
    let r0_q = op2(b, U32, KirOp::Shr, r0, c2);
    let rq_gl = op2(b, U32, KirOp::Add, r0_q, rq_loc);
    let zero_u = u32c(b, 0);
    let mut r_row_offs = [zero_u; 4];
    let mut m_rs = [zero_u; 4];
    for j in 0..4u32 {
        let r_loc = if j == 0 {
            r_loc_base
        } else {
            let jc = u32c(b, j);
            op2(b, U32, KirOp::Add, r_loc_base, jc)
        };
        r_row_offs[j as usize] = op2(b, U32, KirOp::Shl, r_loc, c6);
        m_rs[j as usize] = swiz_m_r_64x64(b, r_loc);
    }

    for iter in 0..4u32 {
        let c_loc = if iter == 0 {
            c_loc_base
        } else {
            let off = u32c(b, iter * 16);
            op2(b, U32, KirOp::Add, c_loc_base, off)
        };
        let c_bit5_shr = op2(b, U32, KirOp::Shr, c_loc, c5);
        let c_bit5 = op2(b, U32, KirOp::And, c_bit5_shr, c1);
        let c_xor_bit5 = op2(b, U32, KirOp::Xor, c_loc, c_bit5);

        let mut vals = [zero_u; 4];
        for j in 0..4usize {
            let c_swiz = op2(b, U32, KirOp::Xor, c_xor_bit5, m_rs[j]);
            let sm_idx = op2(b, U32, KirOp::Add, r_row_offs[j], c_swiz);
            let sm_addr = var(b, Ptr(Box::new(F32), AddressSpace::Shared));
            b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
            let sv = var(b, F32);
            b.emit(KirOp::Load(sv, sm_addr, AddressSpace::Shared));
            vals[j] = sv;
        }
        let packed = pack_fp8x4(b, fmt, vals);
        let col_gl = op2(b, U32, KirOp::Add, c0, c_loc);
        let col_base = op2(b, U32, KirOp::Mul, col_gl, r_quads);
        let out_idx = op2(b, U32, KirOp::Add, col_base, rq_gl);
        let out_idx64 = widen_u64(b, out_idx);
        let out_addr = var(b, Ptr(Box::new(U32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(out_addr, out_cols_t_q, out_idx64));
        b.emit(KirOp::Store(out_addr, packed, AddressSpace::Global));
    }
}

/// 64x64 zero-bank-conflict SMEM-tiled `quant_cols_t` for BF16 using 128-bit `v4.u32`
/// global loads and 64-byte coalesced writes (`rows % 64 == 0 && cols % 64 == 0`).
pub fn build_quant_cols_t_64x64_bf16(fmt: Fp8Format) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(quant_cols_t_64x64_bf16_kernel_name(fmt));
    let src = b.add_param("src", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let out_q = b.add_param("out_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let cols = b.add_param("cols", U32, AddressSpace::Global);
    let _rowwise = b.add_param("rowwise", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "tile".to_string(),
            bytes: 64 * 64 * 4,
            align: 4,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    b.set_block(entry);
    let tx = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tx, 0));
    let ty = var(&mut b, U32);
    b.emit(KirOp::ThreadId(ty, 1));
    let bx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bx, 0));
    let by = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(by, 1));

    let c64 = u32c(&mut b, 64);
    let c0 = op2(&mut b, U32, KirOp::Mul, bx, c64);
    let r0 = op2(&mut b, U32, KirOp::Mul, by, c64);

    let scale = var(&mut b, F32);
    b.emit(KirOp::Load(scale, scale_ptr, AddressSpace::Global));
    let two_u = u32c(&mut b, 2);
    let is_preinv = cmp(&mut b, _rowwise, two_u, CmpOp::Eq);
    let one64 = konst(&mut b, KirType::U64, ConstValue::U64(1));
    let inv_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_addr, scale_ptr, one64));
    let fast_inv_bb = b.new_block();
    let slow_inv_bb = b.new_block();
    let join_inv_bb = b.new_block();
    let inv_scale = b.add_block_param(join_inv_bb, F32);
    b.terminate(KirTerminator::CondBranch(is_preinv, KirEdge::to(fast_inv_bb), KirEdge::to(slow_inv_bb)));

    b.set_block(fast_inv_bb);
    let inv_fast = var(&mut b, F32);
    b.emit(KirOp::Load(inv_fast, inv_addr, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::with(join_inv_bb, vec![inv_fast])));

    b.set_block(slow_inv_bb);
    let inv_slow = safe_inv_scale(&mut b, scale);
    b.terminate(KirTerminator::Branch(KirEdge::with(join_inv_bb, vec![inv_slow])));

    b.set_block(join_inv_bb);
    let smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: smem, region: 0 });
    emit_phase1_64x64_bf16(&mut b, src, smem, inv_scale, r0, c0, cols, tx, ty);
    b.emit(KirOp::Barrier);
    emit_phase2_cols_t_64x64(&mut b, fmt, smem, out_q, r0, c0, rows, tx, ty);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([32, 8, 1]);
    b.set_launch_bounds(256, None);
    b.finalize()
}

/// Fused 64x64 zero-bank-conflict SMEM-tiled `quant_rows` + `quant_cols_t` for BF16
/// using 128-bit `v4.u32` global loads (`rows % 64 == 0 && cols % 64 == 0`).
pub fn build_quant_both_64x64_bf16(fmt: Fp8Format) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(quant_both_64x64_bf16_kernel_name(fmt));
    let src = b.add_param("src", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let out_rows_q = b.add_param("out_rows_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let out_cols_t_q = b.add_param("out_cols_t_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let other_scale_ptr = b.add_param("other_scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let cols = b.add_param("cols", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "tile".to_string(),
            bytes: 64 * 64 * 4,
            align: 4,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let mirror_bb = b.new_block();
    let body_bb = b.new_block();

    b.set_block(entry);
    let tx = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tx, 0));
    let ty = var(&mut b, U32);
    b.emit(KirOp::ThreadId(ty, 1));
    let bx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bx, 0));
    let by = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(by, 1));

    let one64 = konst(&mut b, KirType::U64, ConstValue::U64(1));
    let inv_in_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_in_addr, scale_ptr, one64));
    let inv_scale = var(&mut b, F32);
    b.emit(KirOp::Load(inv_scale, inv_in_addr, AddressSpace::Global));

    let zero_u = u32c(&mut b, 0);
    let or1 = op2(&mut b, U32, KirOp::Or, tx, ty);
    let or2 = op2(&mut b, U32, KirOp::Or, bx, by);
    let any_nz = op2(&mut b, U32, KirOp::Or, or1, or2);
    let is_first = cmp(&mut b, any_nz, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(is_first, KirEdge::to(mirror_bb), KirEdge::to(body_bb)));

    b.set_block(mirror_bb);
    let scale = var(&mut b, F32);
    b.emit(KirOp::Load(scale, scale_ptr, AddressSpace::Global));
    b.emit(KirOp::Store(other_scale_ptr, scale, AddressSpace::Global));
    let inv_out_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_out_addr, other_scale_ptr, one64));
    b.emit(KirOp::Store(inv_out_addr, inv_scale, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(body_bb)));

    b.set_block(body_bb);
    let c64 = u32c(&mut b, 64);
    let c0 = op2(&mut b, U32, KirOp::Mul, bx, c64);
    let r0 = op2(&mut b, U32, KirOp::Mul, by, c64);
    let smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: smem, region: 0 });
    emit_phase1_64x64_bf16(&mut b, src, smem, inv_scale, r0, c0, cols, tx, ty);
    b.emit(KirOp::Barrier);

    // 1) Store Rows: 2 rows per warp, 16 quads/row (64B coalesced), 4 iters.
    let c1 = u32c(&mut b, 1);
    let c2 = u32c(&mut b, 2);
    let c4 = u32c(&mut b, 4);
    let c5 = u32c(&mut b, 5);
    let c6 = u32c(&mut b, 6);
    let c15 = u32c(&mut b, 15);
    let ty2 = op2(&mut b, U32, KirOp::Shl, ty, c1);
    let sub_r = op2(&mut b, U32, KirOp::Shr, tx, c4);
    let r_loc_base = op2(&mut b, U32, KirOp::Add, ty2, sub_r);
    let cq_loc = op2(&mut b, U32, KirOp::And, tx, c15);
    let c_loc_base = op2(&mut b, U32, KirOp::Shl, cq_loc, c2);
    let c_bit5_shr = op2(&mut b, U32, KirOp::Shr, c_loc_base, c5);
    let c_bit5 = op2(&mut b, U32, KirOp::And, c_bit5_shr, c1);
    let c_quads = op2(&mut b, U32, KirOp::Shr, cols, c2);
    let c0_q = op2(&mut b, U32, KirOp::Shr, c0, c2);
    let cq_gl = op2(&mut b, U32, KirOp::Add, c0_q, cq_loc);

    for iter in 0..4u32 {
        let r_loc = if iter == 0 {
            r_loc_base
        } else {
            let off = u32c(&mut b, iter * 16);
            op2(&mut b, U32, KirOp::Add, r_loc_base, off)
        };
        let r_row_off = op2(&mut b, U32, KirOp::Shl, r_loc, c6);
        let m_r = swiz_m_r_64x64(&mut b, r_loc);
        let m_all = op2(&mut b, U32, KirOp::Xor, m_r, c_bit5);
        let mut row_vals = [zero_u; 4];
        for j in 0..4u32 {
            let c_loc = if j == 0 {
                c_loc_base
            } else {
                let jc = u32c(&mut b, j);
                op2(&mut b, U32, KirOp::Add, c_loc_base, jc)
            };
            let c_swiz = op2(&mut b, U32, KirOp::Xor, c_loc, m_all);
            let sm_idx = op2(&mut b, U32, KirOp::Add, r_row_off, c_swiz);
            let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
            b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
            let sv = var(&mut b, F32);
            b.emit(KirOp::Load(sv, sm_addr, AddressSpace::Shared));
            row_vals[j as usize] = sv;
        }
        let packed_row = pack_fp8x4(&mut b, fmt, row_vals);
        let r_gl = op2(&mut b, U32, KirOp::Add, r0, r_loc);
        let row_base = op2(&mut b, U32, KirOp::Mul, r_gl, c_quads);
        let out_r_idx = op2(&mut b, U32, KirOp::Add, row_base, cq_gl);
        let out_r_idx64 = widen_u64(&mut b, out_r_idx);
        let out_r_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(out_r_addr, out_rows_q, out_r_idx64));
        b.emit(KirOp::Store(out_r_addr, packed_row, AddressSpace::Global));
    }

    // 2) Store ColsT: 2 cols per warp, 16 quads/col (64B coalesced), 4 iters.
    emit_phase2_cols_t_64x64(&mut b, fmt, smem, out_cols_t_q, r0, c0, rows, tx, ty);

    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([32, 8, 1]);
    b.set_launch_bounds(256, None);
    b.finalize()
}

/// 128x32 bank-conflict-free SMEM-tiled `quant_cols_t` (`rows % 128 == 0 && cols % 32 == 0`).
/// Block `[32, 8, 1]`, Grid `[cols/32, rows/128, 1]`. Both global reads and writes are
/// 100% 128-byte coalesced across every 32-thread warp!
pub fn build_quant_cols_t_128x32(fmt: Fp8Format, src_storage: Storage) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let mut b = KirBuilder::new(quant_cols_t_128x32_kernel_name(fmt, src_storage));
    let src = b.add_param("src", src_storage.ptr(), AddressSpace::Global);
    let out_q = b.add_param("out_q", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scale_ptr = b.add_param("scale_ptr", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let cols = b.add_param("cols", U32, AddressSpace::Global);
    let _rowwise = b.add_param("rowwise", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "tile".to_string(),
            bytes: 128 * 32 * 4,
            align: 4,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    b.set_block(entry);
    let tx = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tx, 0));
    let ty = var(&mut b, U32);
    b.emit(KirOp::ThreadId(ty, 1));
    let bx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bx, 0));
    let by = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(by, 1));

    let c32 = u32c(&mut b, 32);
    let c128 = u32c(&mut b, 128);
    let c31 = u32c(&mut b, 31);
    let c5 = u32c(&mut b, 5);
    let c2 = u32c(&mut b, 2);
    let c0 = op2(&mut b, U32, KirOp::Mul, bx, c32);
    let r0 = op2(&mut b, U32, KirOp::Mul, by, c128);

    let scale = var(&mut b, F32);
    b.emit(KirOp::Load(scale, scale_ptr, AddressSpace::Global));
    let two_u = u32c(&mut b, 2);
    let is_preinv = cmp(&mut b, _rowwise, two_u, CmpOp::Eq);
    let one64 = konst(&mut b, KirType::U64, ConstValue::U64(1));
    let inv_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(inv_addr, scale_ptr, one64));
    let fast_inv_bb = b.new_block();
    let slow_inv_bb = b.new_block();
    let join_inv_bb = b.new_block();
    let inv_scale = b.add_block_param(join_inv_bb, F32);
    b.terminate(KirTerminator::CondBranch(is_preinv, KirEdge::to(fast_inv_bb), KirEdge::to(slow_inv_bb)));

    b.set_block(fast_inv_bb);
    let inv_fast = var(&mut b, F32);
    b.emit(KirOp::Load(inv_fast, inv_addr, AddressSpace::Global));
    b.terminate(KirTerminator::Branch(KirEdge::with(join_inv_bb, vec![inv_fast])));

    b.set_block(slow_inv_bb);
    let inv_slow = safe_inv_scale(&mut b, scale);
    b.terminate(KirTerminator::Branch(KirEdge::with(join_inv_bb, vec![inv_slow])));

    b.set_block(join_inv_bb);

    let smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: smem, region: 0 });

    let col_in = op2(&mut b, U32, KirOp::Add, c0, tx);
    for i in 0..16u32 {
        let off = u32c(&mut b, i * 8);
        let r_loc = op2(&mut b, U32, KirOp::Add, ty, off);
        let r_gl = op2(&mut b, U32, KirOp::Add, r0, r_loc);
        let row_off = op2(&mut b, U32, KirOp::Mul, r_gl, cols);
        let idx = op2(&mut b, U32, KirOp::Add, row_off, col_in);
        let idx64 = widen_u64(&mut b, idx);
        let v = load_as_f32(&mut b, src, idx64, src_storage);
        let sv = op2(&mut b, F32, KirOp::Mul, v, inv_scale);
        let bank_rot = op2(&mut b, U32, KirOp::Shr, r_loc, c5);
        let c_swiz_raw = op2(&mut b, U32, KirOp::Add, tx, bank_rot);
        let c_swiz = op2(&mut b, U32, KirOp::And, c_swiz_raw, c31);
        let sm_row = op2(&mut b, U32, KirOp::Mul, r_loc, c32);
        let sm_idx = op2(&mut b, U32, KirOp::Add, sm_row, c_swiz);
        let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
        b.emit(KirOp::Store(sm_addr, sv, AddressSpace::Shared));
    }

    b.emit(KirOp::Barrier);

    // Phase 2: warp = ty (0..7), lane = tx (0..31) -> 32 consecutive quads (128 rows!) per warp.
    let r_quads = op2(&mut b, U32, KirOp::Shr, rows, c2);
    let r0_q = op2(&mut b, U32, KirOp::Shr, r0, c2);
    let rq_gl = op2(&mut b, U32, KirOp::Add, r0_q, tx);
    let r_loc_base = op2(&mut b, U32, KirOp::Shl, tx, c2);
    let zero_u = u32c(&mut b, 0);

    for w in 0..4u32 {
        let w_off = u32c(&mut b, w * 8);
        let c_loc = op2(&mut b, U32, KirOp::Add, ty, w_off);
        let mut vals = [zero_u; 4];
        for j in 0..4u32 {
            let j_c = u32c(&mut b, j);
            let r_loc = op2(&mut b, U32, KirOp::Add, r_loc_base, j_c);
            let bank_rot = op2(&mut b, U32, KirOp::Shr, r_loc, c5);
            let c_swiz_raw = op2(&mut b, U32, KirOp::Add, c_loc, bank_rot);
            let c_swiz = op2(&mut b, U32, KirOp::And, c_swiz_raw, c31);
            let sm_row = op2(&mut b, U32, KirOp::Mul, r_loc, c32);
            let sm_idx = op2(&mut b, U32, KirOp::Add, sm_row, c_swiz);
            let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
            b.emit(KirOp::PtrOffset(sm_addr, smem, sm_idx));
            let sv = var(&mut b, F32);
            b.emit(KirOp::Load(sv, sm_addr, AddressSpace::Shared));
            vals[j as usize] = sv;
        }
        let packed = pack_fp8x4(&mut b, fmt, vals);
        let col_gl = op2(&mut b, U32, KirOp::Add, c0, c_loc);
        let col_base = op2(&mut b, U32, KirOp::Mul, col_gl, r_quads);
        let out_idx = op2(&mut b, U32, KirOp::Add, col_base, rq_gl);
        let out_idx64 = widen_u64(&mut b, out_idx);
        let out_addr = var(&mut b, Ptr(Box::new(U32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(out_addr, out_q, out_idx64));
        b.emit(KirOp::Store(out_addr, packed, AddressSpace::Global));
    }

    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([32, 8, 1]);
    b.set_launch_bounds(256, None);
    b.finalize()
}

pub mod reference {
    use super::Fp8Format;

    pub fn e4m3_to_f32(b: u8) -> f32 {
        let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 3) & 0x0F;
        let mant = b & 0x07;
        if exp == 0x0F && mant == 0x07 {
            return f32::NAN;
        }
        let mag = if exp == 0 {
            (mant as f32) * (1.0 / 512.0)
        } else {
            (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
        };
        sign * mag
    }

    pub fn e5m2_to_f32(b: u8) -> f32 {
        let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 2) & 0x1F;
        let mant = b & 0x03;
        if exp == 0x1F {
            return if mant == 0 { sign * f32::INFINITY } else { f32::NAN };
        }
        let mag = if exp == 0 {
            (mant as f32) * (1.0 / 65536.0)
        } else {
            (1.0 + (mant as f32) / 4.0) * 2.0f32.powi((exp as i32) - 15)
        };
        sign * mag
    }

    pub fn f32_to_e4m3_satfinite(x: f32) -> u8 {
        if x.is_nan() {
            return 0x7F;
        }
        let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
        let a = x.abs().min(448.0);
        if a == 0.0 {
            return sign;
        }
        let mut best_code = 0u8;
        let mut best_err = f32::INFINITY;
        for c in 0u8..=0x7E {
            let v = e4m3_to_f32(c);
            let err = (a - v).abs();
            if err < best_err || (err == best_err && (c & 1) == 0 && (best_code & 1) == 1) {
                best_err = err;
                best_code = c;
            }
        }
        sign | best_code
    }

    pub fn f32_to_e5m2_satfinite(x: f32) -> u8 {
        if x.is_nan() {
            return 0x7F;
        }
        let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
        let a = x.abs().min(57344.0);
        if a == 0.0 {
            return sign;
        }
        let mut best_code = 0u8;
        let mut best_err = f32::INFINITY;
        for c in 0u8..=0x7B {
            let v = e5m2_to_f32(c);
            let err = (a - v).abs();
            if err < best_err || (err == best_err && (c & 1) == 0 && (best_code & 1) == 1) {
                best_err = err;
                best_code = c;
            }
        }
        sign | best_code
    }

    pub fn encode(fmt: Fp8Format, x: f32) -> u8 {
        match fmt {
            Fp8Format::E4m3 => f32_to_e4m3_satfinite(x),
            Fp8Format::E5m2 => f32_to_e5m2_satfinite(x),
        }
    }

    pub fn decode(fmt: Fp8Format, b: u8) -> f32 {
        match fmt {
            Fp8Format::E4m3 => e4m3_to_f32(b),
            Fp8Format::E5m2 => e5m2_to_f32(b),
        }
    }

    pub fn absmax(src: &[f32]) -> f32 {
        let m = src.iter().map(|v| v.to_bits() & 0x7FFF_FFFF).fold(0u32, u32::max);
        f32::from_bits(m)
    }

    pub fn quant_rows(src: &[f32], scales: &[f32], rows: usize, k: usize, rowwise: bool, fmt: Fp8Format) -> Vec<u8> {
        let mut out = vec![0u8; rows * k];
        for r in 0..rows {
            let s = if rowwise { scales[r] } else { scales[0] };
            let inv = if s > 0.0 { 1.0 / s } else { 1.0 };
            for c in 0..k {
                out[r * k + c] = encode(fmt, src[r * k + c] * inv);
            }
        }
        out
    }

    pub fn quant_cols_t(src: &[f32], scales: &[f32], rows: usize, cols: usize, rowwise: bool, fmt: Fp8Format) -> Vec<u8> {
        let mut out = vec![0u8; cols * rows];
        for c in 0..cols {
            let s = if rowwise { scales[c] } else { scales[0] };
            let inv = if s > 0.0 { 1.0 / s } else { 1.0 };
            for r in 0..rows {
                out[c * rows + r] = encode(fmt, src[r * cols + c] * inv);
            }
        }
        out
    }

    pub fn fake_round(src: &[f32], scale: f32, fmt: Fp8Format) -> Vec<f32> {
        let inv = if scale > 0.0 { 1.0 / scale } else { 1.0 };
        src.iter().map(|&v| decode(fmt, encode(fmt, v * inv)) * scale).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kir_verify::verify;

    #[test]
    fn all_fp8_quant_kernels_verify_and_lower() {
        for s in [Storage::F32, Storage::Bf16] {
            verify(&build_absmax(s)).expect("absmax verifies");
            assert!(emit_absmax_ptx(s).contains(absmax_kernel_name(s)));
            for f in Fp8Format::ALL {
                verify(&build_quant_rows(f, s)).expect("quant_rows verifies");
                verify(&build_quant_cols_t(f, s)).expect("quant_cols_t verifies");
                assert!(emit_quant_rows_ptx(f, s).contains(quant_rows_kernel_name(f, s)));
                assert!(emit_quant_cols_t_ptx(f, s).contains(quant_cols_t_kernel_name(f, s)));
            }
        }
        for f in Fp8Format::ALL {
            verify(&build_fake_round(f)).expect("fake_round verifies");
            assert!(emit_fake_round_ptx(f).contains(fake_round_kernel_name(f)));
        }
        verify(&build_amax_to_scale()).expect("amax_to_scale verifies");
        assert!(emit_amax_to_scale_ptx().contains(AMAX_TO_SCALE_KERNEL));
        verify(&build_absmax_v8_bf16()).expect("absmax_v8_bf16 verifies");
        assert!(emit_absmax_v8_bf16_ptx().contains(ABSMAX_V8_BF16_KERNEL));
        verify(&build_absmax_v8_f32()).expect("absmax_v8_f32 verifies");
        assert!(emit_absmax_v8_f32_ptx().contains(ABSMAX_V8_F32_KERNEL));
        for s in [Storage::F32, Storage::Bf16] {
            verify(&build_absmax_v4(s)).expect("absmax_v4 verifies");
            assert!(emit_absmax_v4_ptx(s).contains(absmax_v4_kernel_name(s)));
            for f in Fp8Format::ALL {
                verify(&build_quant_rows_v4(f, s)).expect("quant_rows_v4 verifies");
                verify(&build_quant_cols_t_tiled(f, s)).expect("quant_cols_t_tiled verifies");
                verify(&build_quant_both_tiled(f, s)).expect("quant_both_tiled verifies");
                verify(&build_quant_cols_t_128x32(f, s)).expect("quant_cols_t_128x32 verifies");
                assert!(emit_quant_rows_v4_ptx(f, s).contains(quant_rows_v4_kernel_name(f, s)));
                assert!(emit_quant_cols_t_tiled_ptx(f, s).contains(quant_cols_t_tiled_kernel_name(f, s)));
                assert!(emit_quant_both_tiled_ptx(f, s).contains(quant_both_tiled_kernel_name(f, s)));
                assert!(emit_quant_cols_t_128x32_ptx(f, s).contains(quant_cols_t_128x32_kernel_name(f, s)));
            }
        }
        for f in Fp8Format::ALL {
            verify(&build_quant_cols_t_64x64_bf16(f)).expect("quant_cols_t_64x64_bf16 verifies");
            verify(&build_quant_both_64x64_bf16(f)).expect("quant_both_64x64_bf16 verifies");
            verify(&build_quant_both_64x64_f32(f)).expect("quant_both_64x64_f32 verifies");
            verify(&build_quant_cols_t_128x32_bf16_v4(f)).expect("quant_cols_t_128x32_bf16_v4 verifies");
            assert!(emit_quant_cols_t_64x64_bf16_ptx(f).contains(quant_cols_t_64x64_bf16_kernel_name(f)));
            assert!(emit_quant_both_64x64_bf16_ptx(f).contains(quant_both_64x64_bf16_kernel_name(f)));
            assert!(emit_quant_both_64x64_f32_ptx(f).contains(quant_both_64x64_f32_kernel_name(f)));
            assert!(emit_quant_cols_t_128x32_bf16_v4_ptx(f).contains(quant_cols_t_128x32_bf16_v4_kernel_name(f)));
        }
    }
}
