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
    KirTerminator, KirType, ShuffleMode, VarId,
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
    let work_bb = b.new_block();
    let exit_bb = b.new_block();

    b.set_block(entry);
    let (_, gid) = global_tid(&mut b);
    let c2 = u32c(&mut b, 2);
    let k_quads = op2(&mut b, U32, KirOp::Shr, k, c2);
    let total_quads = op2(&mut b, U32, KirOp::Mul, rows, k_quads);
    let in_bounds = cmp(&mut b, gid, total_quads, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(in_bounds, KirEdge::to(work_bb), KirEdge::to(exit_bb)));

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
    }
}
