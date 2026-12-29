// crates/nsl-kir/src/kernels/quant_gemm.rs
//! Fused in-register dequantizing GEMV/GEMM and GPU weight-packing kernels built
//! as pure KIR (zero hand-PTX).

use super::storage::Storage;
use crate::backend_ptx::lower_kir_to_ptx;
use crate::kernel_ir::{
    AddressSpace, CmpOp, ConstValue, KernelIR, KirBuilder, KirConst, KirEdge, KirOp,
    KirTerminator, KirType, SmemLayout, SmemRegion, VarId,
};

pub const QUANT_GEMV_THREADS: u32 = 256;
pub const QUANT_GEMM_TILE_K: u32 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackDtype {
    Int4,
    Int8,
    Fp8E4m3,
}

impl PackDtype {
    pub const ALL: [PackDtype; 3] = [PackDtype::Int4, PackDtype::Int8, PackDtype::Fp8E4m3];

    pub fn pack_kernel_name(self) -> &'static str {
        match self {
            PackDtype::Int4 => "nsl_quant_pack_int4_gpu",
            PackDtype::Int8 => "nsl_quant_pack_int8_gpu",
            PackDtype::Fp8E4m3 => "nsl_quant_pack_fp8_gpu",
        }
    }
}

pub fn gemv_w4a16_name(act: Storage) -> &'static str {
    match act {
        Storage::F32 => "nsl_quant_gemv_w4a16_f32",
        Storage::Bf16 => "nsl_quant_gemv_w4a16_bf16",
    }
}

pub fn gemm_w4a16_name(act: Storage) -> &'static str {
    match act {
        Storage::F32 => "nsl_quant_gemm_w4a16_f32",
        Storage::Bf16 => "nsl_quant_gemm_w4a16_bf16",
    }
}

pub fn gemv_w8a16_name(act: Storage) -> &'static str {
    match act {
        Storage::F32 => "nsl_quant_gemv_w8a16_f32",
        Storage::Bf16 => "nsl_quant_gemv_w8a16_bf16",
    }
}

pub fn gemv_fp8_name(act: Storage) -> &'static str {
    match act {
        Storage::F32 => "nsl_quant_gemv_fp8_f32",
        Storage::Bf16 => "nsl_quant_gemv_fp8_bf16",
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

fn widen(b: &mut KirBuilder, x: VarId) -> VarId {
    let dst = var(b, KirType::U64);
    b.emit(KirOp::Cast(dst, x, KirType::U64));
    dst
}

fn bool_and(b: &mut KirBuilder, a: VarId, c: VarId) -> VarId {
    use KirType::U32;
    let z = u32c(b, 0);
    let o = u32c(b, 1);
    let au = select(b, U32, a, o, z);
    let cu = select(b, U32, c, o, z);
    let both = op2(b, U32, KirOp::And, au, cu);
    cmp(b, both, z, CmpOp::Ne)
}

fn load_act_f32(b: &mut KirBuilder, base: VarId, idx64: VarId, act: Storage) -> VarId {
    let addr = var(b, act.ptr());
    b.emit(KirOp::PtrOffset(addr, base, idx64));
    let raw = var(b, act.elem());
    b.emit(KirOp::Load(raw, addr, AddressSpace::Global));
    match act {
        Storage::F32 => raw,
        Storage::Bf16 => {
            let f = var(b, KirType::F32);
            b.emit(KirOp::Cast(f, raw, KirType::F32));
            f
        }
    }
}

fn store_act_f32(b: &mut KirBuilder, base: VarId, idx64: VarId, val: VarId, act: Storage) {
    let addr = var(b, act.ptr());
    b.emit(KirOp::PtrOffset(addr, base, idx64));
    let stored = match act {
        Storage::F32 => val,
        Storage::Bf16 => {
            let h = var(b, KirType::Bf16);
            b.emit(KirOp::Cast(h, val, KirType::Bf16));
            h
        }
    };
    b.emit(KirOp::Store(addr, stored, AddressSpace::Global));
}

fn load_u8_as_u32(b: &mut KirBuilder, base: VarId, idx64: VarId) -> VarId {
    let addr = var(b, KirType::Ptr(Box::new(KirType::U8), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(addr, base, idx64));
    let raw = var(b, KirType::U8);
    b.emit(KirOp::Load(raw, addr, AddressSpace::Global));
    let u = var(b, KirType::U32);
    b.emit(KirOp::Cast(u, raw, KirType::U32));
    u
}

fn load_f32_g(b: &mut KirBuilder, base: VarId, idx64: VarId) -> VarId {
    let addr = var(b, KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(addr, base, idx64));
    let v = var(b, KirType::F32);
    b.emit(KirOp::Load(v, addr, AddressSpace::Global));
    v
}

fn emit_scale_index(
    b: &mut KirBuilder,
    k_idx: VarId,
    col: VarId,
    gran: VarId,
    axis: VarId,
    gs: VarId,
) -> VarId {
    use KirType::U32;
    let zero = u32c(b, 0);
    let one = u32c(b, 1);
    let is_axis0 = cmp(b, axis, zero, CmpOp::Eq);
    let coord = select(b, U32, is_axis0, k_idx, col);
    let is_tensor = cmp(b, gran, zero, CmpOp::Eq);
    let is_channel = cmp(b, gran, one, CmpOp::Eq);
    let gs_gt = cmp(b, gs, zero, CmpOp::Gt);
    let gs_safe = select(b, U32, gs_gt, gs, one);
    let grp = op2(b, U32, KirOp::Div, coord, gs_safe);
    let non_tensor = select(b, U32, is_channel, coord, grp);
    select(b, U32, is_tensor, zero, non_tensor)
}

fn emit_round_to_i32(b: &mut KirBuilder, x: VarId) -> VarId {
    use KirType::{F32, I32};
    let zero_f = f32c(b, 0.0);
    let half = f32c(b, 0.5);
    let neg_half = f32c(b, -0.5);
    let nonneg = cmp(b, x, zero_f, CmpOp::Ge);
    let bias = select(b, F32, nonneg, half, neg_half);
    let shifted = op2(b, F32, KirOp::Add, x, bias);
    let out = var(b, I32);
    b.emit(KirOp::Cast(out, shifted, I32));
    out
}

#[derive(Clone, Copy)]
enum GemvWeightKind {
    Int4,
    Int8,
    Fp8E4m3,
}

fn build_gemv_impl(name: &str, act: Storage, kind: GemvWeightKind) -> KernelIR {
    use KirType::{F32, Ptr, U32, U8};
    let mut b = KirBuilder::new(name);
    let x_ptr = b.add_param("x", act.ptr(), AddressSpace::Global);
    let qw_ptr = b.add_param("qw", Ptr(Box::new(U8), AddressSpace::Global), AddressSpace::Global);
    let scales_ptr = b.add_param("scales", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let zeros_ptr = b.add_param("zeros", Ptr(Box::new(U8), AddressSpace::Global), AddressSpace::Global);
    let ch_scales_ptr = b.add_param("ch_scales", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let out_ptr = b.add_param("out", act.ptr(), AddressSpace::Global);
    let m = b.add_param("m", U32, AddressSpace::Global);
    let k = b.add_param("k", U32, AddressSpace::Global);
    let n = b.add_param("n", U32, AddressSpace::Global);
    let gran = b.add_param("gran", U32, AddressSpace::Global);
    let axis = b.add_param("axis", U32, AddressSpace::Global);
    let gs = b.add_param("group_size", U32, AddressSpace::Global);
    let has_ch_scales = b.add_param("has_ch_scales", U32, AddressSpace::Global);

    let entry = b.new_block();
    let init_bb = b.new_block();
    let loop_bb = b.new_block();
    let body_bb = b.new_block();
    let store_bb = b.new_block();
    let exit_bb = b.new_block();
    let ki = b.add_block_param(loop_bb, U32);
    let acc = b.add_block_param(loop_bb, F32);

    b.set_block(entry);
    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let bx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bx, 0));
    let row = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(row, 1));
    let bdim = var(&mut b, U32);
    b.emit(KirOp::BlockDim(bdim, 0));
    let bx_off = op2(&mut b, U32, KirOp::Mul, bx, bdim);
    let col = op2(&mut b, U32, KirOp::Add, bx_off, tid);

    let col_ok = cmp(&mut b, col, n, CmpOp::Lt);
    let row_ok = cmp(&mut b, row, m, CmpOp::Lt);
    let both_ok = bool_and(&mut b, col_ok, row_ok);
    b.terminate(KirTerminator::CondBranch(both_ok, KirEdge::to(init_bb), KirEdge::to(exit_bb)));

    b.set_block(init_bb);
    let zero_u = u32c(&mut b, 0);
    let one_u = u32c(&mut b, 1);
    let zero_f = f32c(&mut b, 0.0);
    let one_f = f32c(&mut b, 1.0);
    let x_row_base = op2(&mut b, U32, KirOp::Mul, row, k);
    let use_ch = cmp(&mut b, has_ch_scales, zero_u, CmpOp::Ne);
    b.terminate(KirTerminator::Branch(KirEdge::with(loop_bb, vec![zero_u, zero_f])));

    b.set_block(loop_bb);
    let k_ok = cmp(&mut b, ki, k, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(k_ok, KirEdge::to(body_bb), KirEdge::to(store_bb)));

    b.set_block(body_bb);
    let x_flat = op2(&mut b, U32, KirOp::Add, x_row_base, ki);
    let x_idx64 = widen(&mut b, x_flat);
    let x_val = load_act_f32(&mut b, x_ptr, x_idx64, act);
    let ki_n = op2(&mut b, U32, KirOp::Mul, ki, n);
    let flat_w = op2(&mut b, U32, KirOp::Add, ki_n, col);

    let s_idx = emit_scale_index(&mut b, ki, col, gran, axis, gs);
    let s_idx64 = widen(&mut b, s_idx);
    let scale = load_f32_g(&mut b, scales_ptr, s_idx64);

    let w_deq = match kind {
        GemvWeightKind::Int4 => {
            let b_u32 = op2(&mut b, U32, KirOp::Shr, flat_w, one_u);
            let byte_idx64 = widen(&mut b, b_u32);
            let packed = load_u8_as_u32(&mut b, qw_ptr, byte_idx64);
            let odd_bit = op2(&mut b, U32, KirOp::And, flat_w, one_u);
            let is_odd = cmp(&mut b, odd_bit, zero_u, CmpOp::Ne);
            let c4 = u32c(&mut b, 4);
            let mask_f = u32c(&mut b, 0x0F);
            let hi = op2(&mut b, U32, KirOp::Shr, packed, c4);
            let lo = op2(&mut b, U32, KirOp::And, packed, mask_f);
            let nib = select(&mut b, U32, is_odd, hi, lo);
            let zp = load_u8_as_u32(&mut b, zeros_ptr, s_idx64);
            let qf = var(&mut b, F32);
            b.emit(KirOp::Cast(qf, nib, F32));
            let zf = var(&mut b, F32);
            b.emit(KirOp::Cast(zf, zp, F32));
            let diff = op2(&mut b, F32, KirOp::Sub, qf, zf);
            op2(&mut b, F32, KirOp::Mul, diff, scale)
        }
        GemvWeightKind::Int8 => {
            let flat64 = widen(&mut b, flat_w);
            let q = load_u8_as_u32(&mut b, qw_ptr, flat64);
            let zp = load_u8_as_u32(&mut b, zeros_ptr, s_idx64);
            let qf = var(&mut b, F32);
            b.emit(KirOp::Cast(qf, q, F32));
            let zf = var(&mut b, F32);
            b.emit(KirOp::Cast(zf, zp, F32));
            let diff = op2(&mut b, F32, KirOp::Sub, qf, zf);
            op2(&mut b, F32, KirOp::Mul, diff, scale)
        }
        GemvWeightKind::Fp8E4m3 => {
            let flat64 = widen(&mut b, flat_w);
            let byte_u32 = load_u8_as_u32(&mut b, qw_ptr, flat64);
            let d0 = var(&mut b, F32);
            let d1 = var(&mut b, F32);
            b.emit(KirOp::UnpackE4m3x2 { dst: [d0, d1], src: byte_u32 });
            op2(&mut b, F32, KirOp::Mul, d0, scale)
        }
    };

    let ch_u32 = select(&mut b, U32, use_ch, ki, zero_u);
    let ch_idx64 = widen(&mut b, ch_u32);
    let ch_raw = load_f32_g(&mut b, ch_scales_ptr, ch_idx64);
    let ch_mult = select(&mut b, F32, use_ch, ch_raw, one_f);
    let w_eff = op2(&mut b, F32, KirOp::Mul, w_deq, ch_mult);

    let next_acc = var(&mut b, F32);
    b.emit(KirOp::Fma(next_acc, x_val, w_eff, acc));
    let next_k = op2(&mut b, U32, KirOp::Add, ki, one_u);
    b.terminate(KirTerminator::Branch(KirEdge::with(loop_bb, vec![next_k, next_acc])));

    b.set_block(store_bb);
    let row_n = op2(&mut b, U32, KirOp::Mul, row, n);
    let out_flat = op2(&mut b, U32, KirOp::Add, row_n, col);
    let out_idx64 = widen(&mut b, out_flat);
    store_act_f32(&mut b, out_ptr, out_idx64, acc, act);
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.finalize()
}

pub fn build_gemv_w4a16(act: Storage) -> KernelIR {
    build_gemv_impl(gemv_w4a16_name(act), act, GemvWeightKind::Int4)
}
pub fn build_gemv_w8a16(act: Storage) -> KernelIR {
    build_gemv_impl(gemv_w8a16_name(act), act, GemvWeightKind::Int8)
}
pub fn build_gemv_fp8(act: Storage) -> KernelIR {
    build_gemv_impl(gemv_fp8_name(act), act, GemvWeightKind::Fp8E4m3)
}

/// Build SMEM-tiled small-M W4A16/AWQ4 GEMM (`nsl_quant_gemm_w4a16_{f32,bf16}`).
pub fn build_gemm_w4a16(act: Storage) -> KernelIR {
    use KirType::{F32, Ptr, U32, U8};
    let mut b = KirBuilder::new(gemm_w4a16_name(act));
    let x_ptr = b.add_param("x", act.ptr(), AddressSpace::Global);
    let qw_ptr = b.add_param("qw", Ptr(Box::new(U8), AddressSpace::Global), AddressSpace::Global);
    let scales_ptr = b.add_param("scales", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let zeros_ptr = b.add_param("zeros", Ptr(Box::new(U8), AddressSpace::Global), AddressSpace::Global);
    let ch_scales_ptr = b.add_param("ch_scales", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let out_ptr = b.add_param("out", act.ptr(), AddressSpace::Global);
    let m = b.add_param("m", U32, AddressSpace::Global);
    let k = b.add_param("k", U32, AddressSpace::Global);
    let n = b.add_param("n", U32, AddressSpace::Global);
    let gran = b.add_param("gran", U32, AddressSpace::Global);
    let axis = b.add_param("axis", U32, AddressSpace::Global);
    let gs = b.add_param("group_size", U32, AddressSpace::Global);
    let has_ch_scales = b.add_param("has_ch_scales", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "x_tile".into(),
            bytes: QUANT_GEMM_TILE_K * 4,
            align: 16,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let outer_bb = b.new_block();
    let load_bb = b.new_block();
    let inner_bb = b.new_block();
    let inner_body = b.new_block();
    let inner_done = b.new_block();
    let finish_bb = b.new_block();
    let exit_bb = b.new_block();
    let k0 = b.add_block_param(outer_bb, U32);
    let acc_outer = b.add_block_param(outer_bb, F32);
    let t = b.add_block_param(inner_bb, U32);
    let acc_in = b.add_block_param(inner_bb, F32);

    b.set_block(entry);
    let x_smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: x_smem, region: 0 });
    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let bx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bx, 0));
    let row = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(row, 1));
    let bdim = var(&mut b, U32);
    b.emit(KirOp::BlockDim(bdim, 0));
    let bx_off = op2(&mut b, U32, KirOp::Mul, bx, bdim);
    let col = op2(&mut b, U32, KirOp::Add, bx_off, tid);

    let zero_u = u32c(&mut b, 0);
    let one_u = u32c(&mut b, 1);
    let tile_k_c = u32c(&mut b, QUANT_GEMM_TILE_K);
    let zero_f = f32c(&mut b, 0.0);
    let one_f = f32c(&mut b, 1.0);
    let row_ok = cmp(&mut b, row, m, CmpOp::Lt);
    let col_ok = cmp(&mut b, col, n, CmpOp::Lt);
    let use_ch = cmp(&mut b, has_ch_scales, zero_u, CmpOp::Ne);
    let x_row_base = op2(&mut b, U32, KirOp::Mul, row, k);
    b.terminate(KirTerminator::CondBranch(
        row_ok,
        KirEdge::with(outer_bb, vec![zero_u, zero_f]),
        KirEdge::to(exit_bb),
    ));

    b.set_block(outer_bb);
    let more_tiles = cmp(&mut b, k0, k, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(more_tiles, KirEdge::to(load_bb), KirEdge::to(finish_bb)));

    b.set_block(load_bb);
    let is_loader = cmp(&mut b, tid, tile_k_c, CmpOp::Lt);
    let ki_load = op2(&mut b, U32, KirOp::Add, k0, tid);
    let k_valid = cmp(&mut b, ki_load, k, CmpOp::Lt);
    let do_load = bool_and(&mut b, is_loader, k_valid);
    let safe_ki = select(&mut b, U32, do_load, ki_load, zero_u);
    let x_flat = op2(&mut b, U32, KirOp::Add, x_row_base, safe_ki);
    let x_flat64 = widen(&mut b, x_flat);
    let x_raw = load_act_f32(&mut b, x_ptr, x_flat64, act);
    let ch_safe_k = select(&mut b, U32, use_ch, safe_ki, zero_u);
    let ch_safe64 = widen(&mut b, ch_safe_k);
    let ch_raw = load_f32_g(&mut b, ch_scales_ptr, ch_safe64);
    let ch_mult = select(&mut b, F32, use_ch, ch_raw, one_f);
    let x_prod = op2(&mut b, F32, KirOp::Mul, x_raw, ch_mult);
    let x_eff = select(&mut b, F32, do_load, x_prod, zero_f);

    let safe_slot_u = select(&mut b, U32, is_loader, tid, zero_u);
    let safe_slot = widen(&mut b, safe_slot_u);
    let sm_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(sm_addr, x_smem, safe_slot));
    b.emit(KirOp::Predicated {
        pred: is_loader,
        negate: false,
        op: Box::new(KirOp::Store(sm_addr, x_eff, AddressSpace::Shared)),
    });
    b.emit(KirOp::Barrier);

    let rem_k = op2(&mut b, U32, KirOp::Sub, k, k0);
    let tile_len = op2(&mut b, U32, KirOp::Min, tile_k_c, rem_k);
    b.terminate(KirTerminator::Branch(KirEdge::with(inner_bb, vec![zero_u, acc_outer])));

    b.set_block(inner_bb);
    let t_ok = cmp(&mut b, t, tile_len, CmpOp::Lt);
    let do_step = bool_and(&mut b, t_ok, col_ok);
    b.terminate(KirTerminator::CondBranch(do_step, KirEdge::to(inner_body), KirEdge::to(inner_done)));

    b.set_block(inner_body);
    let t64 = widen(&mut b, t);
    let sm_rd = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(sm_rd, x_smem, t64));
    let xv = var(&mut b, F32);
    b.emit(KirOp::Load(xv, sm_rd, AddressSpace::Shared));

    let ki = op2(&mut b, U32, KirOp::Add, k0, t);
    let ki_n = op2(&mut b, U32, KirOp::Mul, ki, n);
    let flat_w = op2(&mut b, U32, KirOp::Add, ki_n, col);
    let byte_u = op2(&mut b, U32, KirOp::Shr, flat_w, one_u);
    let byte_idx64 = widen(&mut b, byte_u);
    let packed = load_u8_as_u32(&mut b, qw_ptr, byte_idx64);
    let odd_bit = op2(&mut b, U32, KirOp::And, flat_w, one_u);
    let is_odd = cmp(&mut b, odd_bit, zero_u, CmpOp::Ne);
    let c4 = u32c(&mut b, 4);
    let mask_f = u32c(&mut b, 0x0F);
    let hi = op2(&mut b, U32, KirOp::Shr, packed, c4);
    let lo = op2(&mut b, U32, KirOp::And, packed, mask_f);
    let nib = select(&mut b, U32, is_odd, hi, lo);
    let s_idx = emit_scale_index(&mut b, ki, col, gran, axis, gs);
    let s_idx64 = widen(&mut b, s_idx);
    let scale = load_f32_g(&mut b, scales_ptr, s_idx64);
    let zp = load_u8_as_u32(&mut b, zeros_ptr, s_idx64);
    let qf = var(&mut b, F32);
    b.emit(KirOp::Cast(qf, nib, F32));
    let zf = var(&mut b, F32);
    b.emit(KirOp::Cast(zf, zp, F32));
    let diff = op2(&mut b, F32, KirOp::Sub, qf, zf);
    let w_deq = op2(&mut b, F32, KirOp::Mul, diff, scale);

    let next_acc = var(&mut b, F32);
    b.emit(KirOp::Fma(next_acc, xv, w_deq, acc_in));
    let next_t = op2(&mut b, U32, KirOp::Add, t, one_u);
    b.terminate(KirTerminator::Branch(KirEdge::with(inner_bb, vec![next_t, next_acc])));

    b.set_block(inner_done);
    b.emit(KirOp::Barrier);
    let next_k0 = op2(&mut b, U32, KirOp::Add, k0, tile_k_c);
    b.terminate(KirTerminator::Branch(KirEdge::with(outer_bb, vec![next_k0, acc_in])));

    b.set_block(finish_bb);
    let row_n = op2(&mut b, U32, KirOp::Mul, row, n);
    let out_flat = op2(&mut b, U32, KirOp::Add, row_n, col);
    let out_idx64 = widen(&mut b, out_flat);
    let out_addr = var(&mut b, act.ptr());
    b.emit(KirOp::PtrOffset(out_addr, out_ptr, out_idx64));
    let stored = match act {
        Storage::F32 => acc_outer,
        Storage::Bf16 => {
            let h = var(&mut b, KirType::Bf16);
            b.emit(KirOp::Cast(h, acc_outer, KirType::Bf16));
            h
        }
    };
    b.emit(KirOp::Predicated {
        pred: col_ok,
        negate: false,
        op: Box::new(KirOp::Store(out_addr, stored, AddressSpace::Global)),
    });
    b.terminate(KirTerminator::Branch(KirEdge::to(exit_bb)));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.finalize()
}

/// On-device per-group weight packer (`nsl_quant_pack_{int4,int8,fp8}_gpu`).
pub fn build_pack_gpu(dtype: PackDtype) -> KernelIR {
    use KirType::{F32, Ptr, U32, U8};
    const PACK_THREADS: u32 = 128;
    let mut b = KirBuilder::new(dtype.pack_kernel_name());
    let src = b.add_param("src", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let out_q = b.add_param("out_q", Ptr(Box::new(U8), AddressSpace::Global), AddressSpace::Global);
    let out_scales = b.add_param("out_scales", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let out_zeros = b.add_param("out_zeros", Ptr(Box::new(U8), AddressSpace::Global), AddressSpace::Global);
    let total_elems = b.add_param("total_elems", U32, AddressSpace::Global);
    let group_elems = b.add_param("group_elems", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![
            SmemRegion { name: "smin".into(), bytes: PACK_THREADS * 4, align: 16, elem: F32 },
            SmemRegion { name: "smax".into(), bytes: PACK_THREADS * 4, align: 16, elem: F32 },
        ],
        dynamic: false,
    });

    let entry = b.new_block();
    let scan_bb = b.new_block();
    let scan_body = b.new_block();
    let reduce_bb = b.new_block();
    let pack_bb = b.new_block();
    let pack_body = b.new_block();
    let exit_bb = b.new_block();
    let i_scan = b.add_block_param(scan_bb, U32);
    let lmin = b.add_block_param(scan_bb, F32);
    let lmax = b.add_block_param(scan_bb, F32);
    let ip = b.add_block_param(pack_bb, U32);

    b.set_block(entry);
    let smin_ptr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let smax_ptr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: smin_ptr, region: 0 });
    b.emit(KirOp::SharedRegion { dst: smax_ptr, region: 1 });

    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let g_idx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(g_idx, 0));
    let bdim = u32c(&mut b, PACK_THREADS);
    let zero_u = u32c(&mut b, 0);
    let one_u = u32c(&mut b, 1);
    let zero_f = f32c(&mut b, 0.0);
    let one_f = f32c(&mut b, 1.0);

    let g_start = op2(&mut b, U32, KirOp::Mul, g_idx, group_elems);
    let g_end_raw = op2(&mut b, U32, KirOp::Add, g_start, group_elems);
    let g_end = op2(&mut b, U32, KirOp::Min, g_end_raw, total_elems);
    let scan_start = op2(&mut b, U32, KirOp::Add, g_start, tid);
    b.terminate(KirTerminator::Branch(KirEdge::with(scan_bb, vec![scan_start, zero_f, zero_f])));

    b.set_block(scan_bb);
    let sc_ok = cmp(&mut b, i_scan, g_end, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(sc_ok, KirEdge::to(scan_body), KirEdge::to(reduce_bb)));

    b.set_block(scan_body);
    let is64 = widen(&mut b, i_scan);
    let v = load_f32_g(&mut b, src, is64);
    let nmin = op2(&mut b, F32, KirOp::Min, lmin, v);
    let nmax = op2(&mut b, F32, KirOp::Max, lmax, v);
    let ni = op2(&mut b, U32, KirOp::Add, i_scan, bdim);
    b.terminate(KirTerminator::Branch(KirEdge::with(scan_bb, vec![ni, nmin, nmax])));

    b.set_block(reduce_bb);
    let tid64 = widen(&mut b, tid);
    let pmin = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let pmax = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(pmin, smin_ptr, tid64));
    b.emit(KirOp::PtrOffset(pmax, smax_ptr, tid64));
    b.emit(KirOp::Store(pmin, lmin, AddressSpace::Shared));
    b.emit(KirOp::Store(pmax, lmax, AddressSpace::Shared));
    b.emit(KirOp::Barrier);

    for step in [64u32, 32, 16, 8, 4, 2, 1] {
        let step_c = u32c(&mut b, step);
        let active = cmp(&mut b, tid, step_c, CmpOp::Lt);
        let tid_plus = op2(&mut b, U32, KirOp::Add, tid, step_c);
        let partner = select(&mut b, U32, active, tid_plus, zero_u);
        let p64 = widen(&mut b, partner);
        let rmin_p = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
        let rmax_p = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(rmin_p, smin_ptr, p64));
        b.emit(KirOp::PtrOffset(rmax_p, smax_ptr, p64));
        let cur_min = var(&mut b, F32);
        let cur_max = var(&mut b, F32);
        let oth_min = var(&mut b, F32);
        let oth_max = var(&mut b, F32);
        b.emit(KirOp::Load(cur_min, pmin, AddressSpace::Shared));
        b.emit(KirOp::Load(cur_max, pmax, AddressSpace::Shared));
        b.emit(KirOp::Load(oth_min, rmin_p, AddressSpace::Shared));
        b.emit(KirOp::Load(oth_max, rmax_p, AddressSpace::Shared));
        let mmin = op2(&mut b, F32, KirOp::Min, cur_min, oth_min);
        let mmax = op2(&mut b, F32, KirOp::Max, cur_max, oth_max);
        b.emit(KirOp::Predicated {
            pred: active,
            negate: false,
            op: Box::new(KirOp::Store(pmin, mmin, AddressSpace::Shared)),
        });
        b.emit(KirOp::Predicated {
            pred: active,
            negate: false,
            op: Box::new(KirOp::Store(pmax, mmax, AddressSpace::Shared)),
        });
        b.emit(KirOp::Barrier);
    }

    let g_min = var(&mut b, F32);
    let g_max = var(&mut b, F32);
    b.emit(KirOp::Load(g_min, smin_ptr, AddressSpace::Shared));
    b.emit(KirOp::Load(g_max, smax_ptr, AddressSpace::Shared));

    let (scale, zp_f, zp_u8) = match dtype {
        PackDtype::Int4 | PackDtype::Int8 => {
            let qmax = f32c(&mut b, if matches!(dtype, PackDtype::Int4) { 15.0 } else { 255.0 });
            let range = op2(&mut b, F32, KirOp::Sub, g_max, g_min);
            let eps = f32c(&mut b, 1e-12);
            let non_zero = cmp(&mut b, range, eps, CmpOp::Gt);
            let sc_div = op2(&mut b, F32, KirOp::Div, range, qmax);
            let sc = select(&mut b, F32, non_zero, sc_div, one_f);
            let neg_min = op2(&mut b, F32, KirOp::Sub, zero_f, g_min);
            let zp_raw = op2(&mut b, F32, KirOp::Div, neg_min, sc);
            let zp_lo = op2(&mut b, F32, KirOp::Max, zp_raw, zero_f);
            let zp_clamped = op2(&mut b, F32, KirOp::Min, zp_lo, qmax);
            let zp_i32 = emit_round_to_i32(&mut b, zp_clamped);
            let zp_u = var(&mut b, U8);
            b.emit(KirOp::Cast(zp_u, zp_i32, U8));
            let zp_flt = var(&mut b, F32);
            b.emit(KirOp::Cast(zp_flt, zp_i32, F32));
            (sc, zp_flt, zp_u)
        }
        PackDtype::Fp8E4m3 => {
            let neg_min = op2(&mut b, F32, KirOp::Sub, zero_f, g_min);
            let amax = op2(&mut b, F32, KirOp::Max, g_max, neg_min);
            let eps = f32c(&mut b, 1e-12);
            let non_zero = cmp(&mut b, amax, eps, CmpOp::Gt);
            let c448 = f32c(&mut b, 448.0);
            let sc_div = op2(&mut b, F32, KirOp::Div, amax, c448);
            let sc = select(&mut b, F32, non_zero, sc_div, one_f);
            let z0 = var(&mut b, U8);
            b.emit(KirOp::Cast(z0, zero_u, U8));
            (sc, zero_f, z0)
        }
    };

    let is_t0 = cmp(&mut b, tid, zero_u, CmpOp::Eq);
    let g_idx64 = widen(&mut b, g_idx);
    let sc_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    let zp_addr = var(&mut b, Ptr(Box::new(U8), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(sc_addr, out_scales, g_idx64));
    b.emit(KirOp::PtrOffset(zp_addr, out_zeros, g_idx64));
    b.emit(KirOp::Predicated {
        pred: is_t0,
        negate: false,
        op: Box::new(KirOp::Store(sc_addr, scale, AddressSpace::Global)),
    });
    b.emit(KirOp::Predicated {
        pred: is_t0,
        negate: false,
        op: Box::new(KirOp::Store(zp_addr, zp_u8, AddressSpace::Global)),
    });

    let inv_scale = op2(&mut b, F32, KirOp::Div, one_f, scale);
    let step_elems = if matches!(dtype, PackDtype::Int4) {
        op2(&mut b, U32, KirOp::Shl, bdim, one_u)
    } else {
        bdim
    };
    let tid_off = if matches!(dtype, PackDtype::Int4) {
        op2(&mut b, U32, KirOp::Shl, tid, one_u)
    } else {
        tid
    };
    let start_i = op2(&mut b, U32, KirOp::Add, g_start, tid_off);
    b.terminate(KirTerminator::Branch(KirEdge::with(pack_bb, vec![start_i])));

    b.set_block(pack_bb);
    let pk_ok = cmp(&mut b, ip, g_end, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(pk_ok, KirEdge::to(pack_body), KirEdge::to(exit_bb)));

    b.set_block(pack_body);
    match dtype {
        PackDtype::Int4 => {
            let qmax_f = f32c(&mut b, 15.0);
            let ip64 = widen(&mut b, ip);
            let v0 = load_f32_g(&mut b, src, ip64);
            let ip1 = op2(&mut b, U32, KirOp::Add, ip, one_u);
            let has1 = cmp(&mut b, ip1, g_end, CmpOp::Lt);
            let safe_ip1 = select(&mut b, U32, has1, ip1, ip);
            let safe_ip1_64 = widen(&mut b, safe_ip1);
            let v1_raw = load_f32_g(&mut b, src, safe_ip1_64);
            let v1 = select(&mut b, F32, has1, v1_raw, zero_f);

            let m0 = op2(&mut b, F32, KirOp::Mul, v0, inv_scale);
            let m1 = op2(&mut b, F32, KirOp::Mul, v1, inv_scale);
            let s0 = op2(&mut b, F32, KirOp::Add, m0, zp_f);
            let s1 = op2(&mut b, F32, KirOp::Add, m1, zp_f);
            let c0_lo = op2(&mut b, F32, KirOp::Max, s0, zero_f);
            let c0_cl = op2(&mut b, F32, KirOp::Min, c0_lo, qmax_f);
            let c1_lo = op2(&mut b, F32, KirOp::Max, s1, zero_f);
            let c1_cl = op2(&mut b, F32, KirOp::Min, c1_lo, qmax_f);
            let q0_i = emit_round_to_i32(&mut b, c0_cl);
            let q1_i = emit_round_to_i32(&mut b, c1_cl);
            let q0_u = var(&mut b, U32);
            let q1_u = var(&mut b, U32);
            b.emit(KirOp::Cast(q0_u, q0_i, U32));
            b.emit(KirOp::Cast(q1_u, q1_i, U32));
            let mask_f = u32c(&mut b, 0x0F);
            let c4 = u32c(&mut b, 4);
            let lo_n = op2(&mut b, U32, KirOp::And, q0_u, mask_f);
            let hi_n = op2(&mut b, U32, KirOp::And, q1_u, mask_f);
            let hi_s = op2(&mut b, U32, KirOp::Shl, hi_n, c4);
            let packed = op2(&mut b, U32, KirOp::Or, lo_n, hi_s);
            let b_u8 = var(&mut b, U8);
            b.emit(KirOp::Cast(b_u8, packed, U8));
            let byte_i = op2(&mut b, U32, KirOp::Shr, ip, one_u);
            let byte_i64 = widen(&mut b, byte_i);
            let out_addr = var(&mut b, Ptr(Box::new(U8), AddressSpace::Global));
            b.emit(KirOp::PtrOffset(out_addr, out_q, byte_i64));
            b.emit(KirOp::Store(out_addr, b_u8, AddressSpace::Global));
        }
        PackDtype::Int8 => {
            let qmax_f = f32c(&mut b, 255.0);
            let ip64 = widen(&mut b, ip);
            let v0 = load_f32_g(&mut b, src, ip64);
            let scaled = op2(&mut b, F32, KirOp::Mul, v0, inv_scale);
            let shifted = op2(&mut b, F32, KirOp::Add, scaled, zp_f);
            let lo = op2(&mut b, F32, KirOp::Max, shifted, zero_f);
            let cl = op2(&mut b, F32, KirOp::Min, lo, qmax_f);
            let q_i = emit_round_to_i32(&mut b, cl);
            let q_u8 = var(&mut b, U8);
            b.emit(KirOp::Cast(q_u8, q_i, U8));
            let out_addr = var(&mut b, Ptr(Box::new(U8), AddressSpace::Global));
            b.emit(KirOp::PtrOffset(out_addr, out_q, ip64));
            b.emit(KirOp::Store(out_addr, q_u8, AddressSpace::Global));
        }
        PackDtype::Fp8E4m3 => {
            let ip64 = widen(&mut b, ip);
            let v0 = load_f32_g(&mut b, src, ip64);
            let sv = op2(&mut b, F32, KirOp::Mul, v0, inv_scale);
            let p = var(&mut b, U32);
            b.emit(KirOp::PackE4m3x4 { dst: p, vals: [sv, zero_f, zero_f, zero_f] });
            let b_u8 = var(&mut b, U8);
            b.emit(KirOp::Cast(b_u8, p, U8));
            let out_addr = var(&mut b, Ptr(Box::new(U8), AddressSpace::Global));
            b.emit(KirOp::PtrOffset(out_addr, out_q, ip64));
            b.emit(KirOp::Store(out_addr, b_u8, AddressSpace::Global));
        }
    }
    let next_ip = op2(&mut b, U32, KirOp::Add, ip, step_elems);
    b.terminate(KirTerminator::Branch(KirEdge::with(pack_bb, vec![next_ip])));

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

pub fn emit_gemv_w4a16_ptx(act: Storage) -> String {
    ptx_string(&build_gemv_w4a16(act))
}
pub fn emit_gemm_w4a16_ptx(act: Storage) -> String {
    ptx_string(&build_gemm_w4a16(act))
}
pub fn emit_gemv_w8a16_ptx(act: Storage) -> String {
    ptx_string(&build_gemv_w8a16(act))
}
pub fn emit_gemv_fp8_ptx(act: Storage) -> String {
    ptx_string(&build_gemv_fp8(act))
}
pub fn emit_pack_gpu_ptx(dtype: PackDtype) -> String {
    ptx_string(&build_pack_gpu(dtype))
}

pub mod reference {
    use super::super::fp8_quant::reference::e4m3_to_f32;

    fn scale_idx(ki: usize, col: usize, gran: u32, axis: u32, gs: usize) -> usize {
        let coord = if axis == 0 { ki } else { col };
        match gran {
            0 => 0,
            1 => coord,
            _ => coord / gs.max(1),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w4a16(
        x: &[f32],
        qw: &[u8],
        scales: &[f32],
        zeros: &[u8],
        ch_scales: Option<&[f32]>,
        m: usize,
        k: usize,
        n: usize,
        gran: u32,
        axis: u32,
        gs: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for ki in 0..k {
                    let flat = ki * n + c;
                    let byte = qw[flat / 2];
                    let nib = if flat.is_multiple_of(2) { byte & 0x0F } else { (byte >> 4) & 0x0F };
                    let si = scale_idx(ki, c, gran, axis, gs);
                    let mut w = (nib as f64 - zeros[si] as f64) * scales[si] as f64;
                    if let Some(cs) = ch_scales {
                        w *= cs[ki] as f64;
                    }
                    acc += x[r * k + ki] as f64 * w;
                }
                out[r * n + c] = acc as f32;
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a16(
        x: &[f32],
        qw: &[u8],
        scales: &[f32],
        zeros: &[u8],
        m: usize,
        k: usize,
        n: usize,
        gran: u32,
        axis: u32,
        gs: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for ki in 0..k {
                    let q = qw[ki * n + c];
                    let si = scale_idx(ki, c, gran, axis, gs);
                    let w = (q as f64 - zeros[si] as f64) * scales[si] as f64;
                    acc += x[r * k + ki] as f64 * w;
                }
                out[r * n + c] = acc as f32;
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_fp8(
        x: &[f32],
        qw: &[u8],
        scales: &[f32],
        m: usize,
        k: usize,
        n: usize,
        gran: u32,
        axis: u32,
        gs: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for ki in 0..k {
                    let si = scale_idx(ki, c, gran, axis, gs);
                    let w = e4m3_to_f32(qw[ki * n + c]) as f64 * scales[si] as f64;
                    acc += x[r * k + ki] as f64 * w;
                }
                out[r * n + c] = acc as f32;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kir_verify::verify;

    #[test]
    fn all_quant_gemm_and_pack_kernels_verify_and_lower() {
        for act in [Storage::F32, Storage::Bf16] {
            verify(&build_gemv_w4a16(act)).expect("gemv_w4a16 verifies");
            verify(&build_gemm_w4a16(act)).expect("gemm_w4a16 verifies");
            verify(&build_gemv_w8a16(act)).expect("gemv_w8a16 verifies");
            verify(&build_gemv_fp8(act)).expect("gemv_fp8 verifies");
            assert!(emit_gemv_w4a16_ptx(act).contains(gemv_w4a16_name(act)));
            assert!(emit_gemm_w4a16_ptx(act).contains(gemm_w4a16_name(act)));
            assert!(emit_gemv_w8a16_ptx(act).contains(gemv_w8a16_name(act)));
            assert!(emit_gemv_fp8_ptx(act).contains(gemv_fp8_name(act)));
        }
        for dt in PackDtype::ALL {
            verify(&build_pack_gpu(dt)).expect("pack_gpu verifies");
            assert!(emit_pack_gpu_ptx(dt).contains(dt.pack_kernel_name()));
        }
    }
}
