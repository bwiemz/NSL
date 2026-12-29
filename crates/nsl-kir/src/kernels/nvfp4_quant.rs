// crates/nsl-kir/src/kernels/nvfp4_quant.rs
//! Blackwell NVFP4 (`CUDA_R_4F_E2M1` + `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`)
//! quantizers built as pure KIR (PTX 8.1 / `sm_89` max, zero hand-PTX).

use super::storage::Storage;
use crate::backend_ptx::lower_kir_to_ptx;
use crate::kernel_ir::{
    AddressSpace, CmpOp, ConstValue, KernelIR, KirBuilder, KirConst, KirOp, KirTerminator,
    KirType, ShuffleMode, SmemLayout, SmemRegion, VarId,
};

pub const NVFP4_BLOCK: usize = 16;
pub const NVFP4_THREADS: u32 = 256;
pub const NVFP4_TILE: u32 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nvfp4Quant {
    Rows,
    ColsT,
    Both,
}

impl Nvfp4Quant {
    pub const ALL: [Nvfp4Quant; 3] = [Nvfp4Quant::Rows, Nvfp4Quant::ColsT, Nvfp4Quant::Both];

    pub fn kernel_name(self, src: Storage) -> &'static str {
        match (self, src) {
            (Nvfp4Quant::Rows, Storage::F32) => "nsl_nvfp4_quant_rows_f32",
            (Nvfp4Quant::Rows, Storage::Bf16) => "nsl_nvfp4_quant_rows_bf16",
            (Nvfp4Quant::ColsT, Storage::F32) => "nsl_nvfp4_quant_cols_t_f32",
            (Nvfp4Quant::ColsT, Storage::Bf16) => "nsl_nvfp4_quant_cols_t_bf16",
            (Nvfp4Quant::Both, Storage::F32) => "nsl_nvfp4_quant_both_f32",
            (Nvfp4Quant::Both, Storage::Bf16) => "nsl_nvfp4_quant_both_bf16",
        }
    }
}

pub fn round_up(n: usize, m: usize) -> usize {
    n.div_ceil(m) * m
}

pub fn sf_inner(k: usize) -> usize {
    round_up(k.div_ceil(NVFP4_BLOCK), 4)
}

pub fn scale_bytes(outer: usize, k: usize) -> usize {
    round_up(outer, 128) * sf_inner(k)
}

pub fn scale_offset(o: usize, i: usize, sf_inner: usize) -> usize {
    ((o / 128) * (sf_inner / 4) + i / 4) * 512 + (o % 32) * 16 + ((o % 128) / 32) * 4 + i % 4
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

fn load4(b: &mut KirBuilder, base: VarId, i: VarId, src: Storage) -> [VarId; 4] {
    let addr = var(b, src.ptr());
    b.emit(KirOp::PtrOffset(addr, base, i));
    let raw: Vec<VarId> = (0..4).map(|_| var(b, src.elem())).collect();
    b.emit(KirOp::LoadVec {
        dsts: raw.clone(),
        ptr: addr,
        space: AddressSpace::Global,
    });
    let wide: Vec<VarId> = match src {
        Storage::F32 => raw,
        Storage::Bf16 => raw
            .into_iter()
            .map(|h| {
                let v = var(b, KirType::F32);
                b.emit(KirOp::Cast(v, h, KirType::F32));
                v
            })
            .collect(),
    };
    [wide[0], wide[1], wide[2], wide[3]]
}

/// Branchless exact OCP FP4 E2M1 RNE ties-to-even encoder (`f32 -> u32` in `0..16`).
fn emit_f32_to_e2m1(b: &mut KirBuilder, x: VarId) -> VarId {
    use KirType::{F32, U32};
    let bits = var(b, U32);
    b.emit(KirOp::Bitcast(bits, x));
    let c28 = u32c(b, 28);
    let c8 = u32c(b, 8);
    let shifted_sign = op2(b, U32, KirOp::Shr, bits, c28);
    let sign_nibble = op2(b, U32, KirOp::And, shifted_sign, c8);
    let mask_abs = u32c(b, 0x7FFF_FFFF);
    let abs_bits = op2(b, U32, KirOp::And, bits, mask_abs);
    let a = var(b, F32);
    b.emit(KirOp::Bitcast(a, abs_bits));

    let mut code = u32c(b, 0);
    for (thresh, op_cmp, val) in [
        (0.25f32, CmpOp::Gt, 1u32),
        (0.75, CmpOp::Ge, 2),
        (1.25, CmpOp::Gt, 3),
        (1.75, CmpOp::Ge, 4),
        (2.50, CmpOp::Gt, 5),
        (3.50, CmpOp::Ge, 6),
        (5.00, CmpOp::Gt, 7),
    ] {
        let tc = f32c(b, thresh);
        let cond = cmp(b, a, tc, op_cmp);
        let vc = u32c(b, val);
        code = select(b, U32, cond, vc, code);
    }
    op2(b, U32, KirOp::Or, sign_nibble, code)
}

/// Compute cuBLASLt 128×4 tiled scale byte offset `scale_offset(o, i, sf_inner)` in `U64`.
fn emit_scale_offset(b: &mut KirBuilder, o: VarId, i: VarId, sf_inner: VarId) -> VarId {
    use KirType::U32;
    let c7 = u32c(b, 7);
    let c2 = u32c(b, 2);
    let c5 = u32c(b, 5);
    let c4 = u32c(b, 4);
    let c9 = u32c(b, 9);
    let c31 = u32c(b, 31);
    let c3 = u32c(b, 3);
    let o_div_128 = op2(b, U32, KirOp::Shr, o, c7);
    let sf_div_4 = op2(b, U32, KirOp::Shr, sf_inner, c2);
    let i_div_4 = op2(b, U32, KirOp::Shr, i, c2);
    let prod = op2(b, U32, KirOp::Mul, o_div_128, sf_div_4);
    let tile_idx = op2(b, U32, KirOp::Add, prod, i_div_4);
    let tile_base = op2(b, U32, KirOp::Shl, tile_idx, c9);

    let o_mod_32 = op2(b, U32, KirOp::And, o, c31);
    let o_shr_5 = op2(b, U32, KirOp::Shr, o, c5);
    let o_mid = op2(b, U32, KirOp::And, o_shr_5, c3);
    let i_mod_4 = op2(b, U32, KirOp::And, i, c3);

    let t0 = op2(b, U32, KirOp::Shl, o_mod_32, c4);
    let t1 = op2(b, U32, KirOp::Shl, o_mid, c2);
    let t01 = op2(b, U32, KirOp::Add, t0, t1);
    let in_tile = op2(b, U32, KirOp::Add, t01, i_mod_4);
    let total = op2(b, U32, KirOp::Add, tile_base, in_tile);
    widen(b, total)
}

/// Quantize a 16-element block shared by 4 consecutive lanes (`lane % 4 == 0..3`).
fn quantize_block16(b: &mut KirBuilder, x: [VarId; 4], global_scale: VarId) -> (VarId, VarId) {
    use KirType::{F32, U32};
    let abs_mask = u32c(b, 0x7FFF_FFFF);
    let mut m: Option<VarId> = None;
    for &xi in &x {
        let bits = var(b, U32);
        b.emit(KirOp::Bitcast(bits, xi));
        let a = op2(b, U32, KirOp::And, bits, abs_mask);
        m = Some(match m {
            None => a,
            Some(prev) => op2(b, U32, KirOp::Max, prev, a),
        });
    }
    let mut m = m.expect("four elements");
    for d in [1u32, 2] {
        let lane = u32c(b, d);
        let other = var(b, U32);
        b.emit(KirOp::WarpShuffle {
            dst: other,
            val: m,
            lane,
            mode: ShuffleMode::Xor,
            width: 32,
        });
        m = op2(b, U32, KirOp::Max, m, other);
    }

    let amax = var(b, F32);
    b.emit(KirOp::Bitcast(amax, m));
    let c6 = f32c(b, 6.0);
    let six_gs = op2(b, F32, KirOp::Mul, c6, global_scale);
    let zero_f = f32c(b, 0.0);
    let one_f = f32c(b, 1.0);
    let gs_pos = cmp(b, six_gs, zero_f, CmpOp::Gt);
    let denom = select(b, F32, gs_pos, six_gs, one_f);
    let s_raw = op2(b, F32, KirOp::Div, amax, denom);

    let packed_s = var(b, U32);
    b.emit(KirOp::PackE4m3x4 {
        dst: packed_s,
        vals: [s_raw, zero_f, zero_f, zero_f],
    });
    let mask_ff = u32c(b, 0xFF);
    let scale_byte = op2(b, U32, KirOp::And, packed_s, mask_ff);

    let sq0 = var(b, F32);
    let sq1 = var(b, F32);
    b.emit(KirOp::UnpackE4m3x2 {
        dst: [sq0, sq1],
        src: scale_byte,
    });
    let eff_scale = op2(b, F32, KirOp::Mul, sq0, global_scale);
    let eff_pos = cmp(b, eff_scale, zero_f, CmpOp::Gt);
    let safe_eff = select(b, F32, eff_pos, eff_scale, one_f);
    let inv_eff = op2(b, F32, KirOp::Div, one_f, safe_eff);

    let sx0 = op2(b, F32, KirOp::Mul, x[0], inv_eff);
    let sx1 = op2(b, F32, KirOp::Mul, x[1], inv_eff);
    let sx2 = op2(b, F32, KirOp::Mul, x[2], inv_eff);
    let sx3 = op2(b, F32, KirOp::Mul, x[3], inv_eff);
    let n0 = emit_f32_to_e2m1(b, sx0);
    let n1 = emit_f32_to_e2m1(b, sx1);
    let n2 = emit_f32_to_e2m1(b, sx2);
    let n3 = emit_f32_to_e2m1(b, sx3);

    let c4 = u32c(b, 4);
    let c8 = u32c(b, 8);
    let c12 = u32c(b, 12);
    let n1_s = op2(b, U32, KirOp::Shl, n1, c4);
    let p01 = op2(b, U32, KirOp::Or, n0, n1_s);
    let n2_s = op2(b, U32, KirOp::Shl, n2, c8);
    let n3_s = op2(b, U32, KirOp::Shl, n3, c12);
    let p23 = op2(b, U32, KirOp::Or, n2_s, n3_s);
    let nibbles16 = op2(b, U32, KirOp::Or, p01, p23);
    (scale_byte, nibbles16)
}

fn store_packed_u32_pair(
    b: &mut KirBuilder,
    nibbles16: VarId,
    out_u32: VarId,
    pair_idx_u64: VarId,
    is_even_lane: VarId,
    in_bounds: VarId,
) {
    use KirType::{Ptr, U32};
    let c1 = u32c(b, 1);
    let partner = var(b, U32);
    b.emit(KirOp::WarpShuffle {
        dst: partner,
        val: nibbles16,
        lane: c1,
        mode: ShuffleMode::Xor,
        width: 32,
    });
    let c16 = u32c(b, 16);
    let hi_part = op2(b, U32, KirOp::Shl, partner, c16);
    let packed32 = op2(b, U32, KirOp::Or, nibbles16, hi_part);

    let zero_u = u32c(b, 0);
    let one_u = u32c(b, 1);
    let ev_u = select(b, U32, is_even_lane, one_u, zero_u);
    let ib_u = select(b, U32, in_bounds, one_u, zero_u);
    let both_u = op2(b, U32, KirOp::And, ev_u, ib_u);
    let do_store = cmp(b, both_u, zero_u, CmpOp::Ne);
    let addr = var(b, Ptr(Box::new(U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(addr, out_u32, pair_idx_u64));
    b.emit(KirOp::Predicated {
        pred: do_store,
        negate: false,
        op: Box::new(KirOp::Store(addr, packed32, AddressSpace::Global)),
    });
}

fn store_scale_u8(
    b: &mut KirBuilder,
    scale_u32: VarId,
    scales_u8: VarId,
    offset_u64: VarId,
    pred: VarId,
) {
    use KirType::{Ptr, U8};
    let s_u8 = var(b, U8);
    b.emit(KirOp::Cast(s_u8, scale_u32, U8));
    let addr = var(b, Ptr(Box::new(U8), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(addr, scales_u8, offset_u64));
    b.emit(KirOp::Predicated {
        pred,
        negate: false,
        op: Box::new(KirOp::Store(addr, s_u8, AddressSpace::Global)),
    });
}

/// Build `nsl_nvfp4_quant_rows_{f32,bf16}(src, out_data_u32, out_scales_u8, global_scale, rows, k, sf_inner)`.
pub fn build_rows(src_storage: Storage) -> KernelIR {
    use KirType::{F32, Ptr, U32, U8};
    let mut b = KirBuilder::new(Nvfp4Quant::Rows.kernel_name(src_storage));
    let src = b.add_param("src", src_storage.ptr(), AddressSpace::Global);
    let out_data = b.add_param("out_data", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let out_scales = b.add_param("out_scales", Ptr(Box::new(U8), AddressSpace::Global), AddressSpace::Global);
    let global_scale = b.add_param("global_scale", F32, AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let k = b.add_param("k", U32, AddressSpace::Global);
    let sf_in = b.add_param("sf_inner", U32, AddressSpace::Global);

    let entry = b.new_block();
    b.set_block(entry);

    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let bid = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bid, 0));
    let bdim = var(&mut b, U32);
    b.emit(KirOp::BlockDim(bdim, 0));
    let base_t = op2(&mut b, U32, KirOp::Mul, bid, bdim);
    let g = op2(&mut b, U32, KirOp::Add, base_t, tid);

    let zero_u = u32c(&mut b, 0);
    let one_u = u32c(&mut b, 1);
    let c2 = u32c(&mut b, 2);
    let c3 = u32c(&mut b, 3);
    let k_quads = op2(&mut b, U32, KirOp::Shr, k, c2);
    let total_quads = op2(&mut b, U32, KirOp::Mul, rows, k_quads);
    let in_bounds = cmp(&mut b, g, total_quads, CmpOp::Lt);
    let safe_g = select(&mut b, U32, in_bounds, g, zero_u);
    let elem_u32 = op2(&mut b, U32, KirOp::Shl, safe_g, c2);
    let elem_idx = widen(&mut b, elem_u32);

    let x = load4(&mut b, src, elem_idx, src_storage);
    let (scale_u32, nibbles16) = quantize_block16(&mut b, x, global_scale);

    let tid_bit0 = op2(&mut b, U32, KirOp::And, tid, one_u);
    let is_even = cmp(&mut b, tid_bit0, zero_u, CmpOp::Eq);
    let pair_u32 = op2(&mut b, U32, KirOp::Shr, safe_g, one_u);
    let pair_idx = widen(&mut b, pair_u32);
    store_packed_u32_pair(&mut b, nibbles16, out_data, pair_idx, is_even, in_bounds);

    let tid_mod4 = op2(&mut b, U32, KirOp::And, tid, c3);
    let is_g0 = cmp(&mut b, tid_mod4, zero_u, CmpOp::Eq);
    let g0_u = select(&mut b, U32, is_g0, one_u, zero_u);
    let ib_u = select(&mut b, U32, in_bounds, one_u, zero_u);
    let store_s_u = op2(&mut b, U32, KirOp::And, g0_u, ib_u);
    let store_s = cmp(&mut b, store_s_u, zero_u, CmpOp::Ne);
    let row = op2(&mut b, U32, KirOp::Div, safe_g, k_quads);
    let rem_q = op2(&mut b, U32, KirOp::Rem, safe_g, k_quads);
    let k_blk = op2(&mut b, U32, KirOp::Shr, rem_q, c2);
    let s_off = emit_scale_offset(&mut b, row, k_blk, sf_in);
    store_scale_u8(&mut b, scale_u32, out_scales, s_off, store_s);

    b.terminate(KirTerminator::Return);
    b.finalize()
}

fn build_tile(mode: Nvfp4Quant, src_storage: Storage) -> KernelIR {
    use KirType::{F32, Ptr, U32, U8};
    let also_rows = matches!(mode, Nvfp4Quant::Both);
    let mut b = KirBuilder::new(mode.kernel_name(src_storage));
    let src = b.add_param("src", src_storage.ptr(), AddressSpace::Global);
    let out_t = b.add_param("out_t", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let scales_t = b.add_param("scales_t", Ptr(Box::new(U8), AddressSpace::Global), AddressSpace::Global);
    let (out_r, scales_r) = if also_rows {
        let or = b.add_param("out_r", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
        let sr = b.add_param("scales_r", Ptr(Box::new(U8), AddressSpace::Global), AddressSpace::Global);
        (Some(or), Some(sr))
    } else {
        (None, None)
    };
    let global_scale = b.add_param("global_scale", F32, AddressSpace::Global);
    let rows = b.add_param("rows", U32, AddressSpace::Global);
    let cols = b.add_param("cols", U32, AddressSpace::Global);
    let sf_t = b.add_param("sf_t", U32, AddressSpace::Global);
    let sf_r = if also_rows {
        Some(b.add_param("sf_r", U32, AddressSpace::Global))
    } else {
        None
    };

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "tile".into(),
            bytes: 32 * 33 * 4,
            align: 16,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    b.set_block(entry);
    let tile_ptr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: tile_ptr, region: 0 });

    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let bx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bx, 0));
    let by = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(by, 1));

    let zero_u = u32c(&mut b, 0);
    let one_u = u32c(&mut b, 1);
    let c2 = u32c(&mut b, 2);
    let c3 = u32c(&mut b, 3);
    let c4 = u32c(&mut b, 4);
    let c5 = u32c(&mut b, 5);
    let c7 = u32c(&mut b, 7);
    let c33 = u32c(&mut b, 33);
    let true_b = cmp(&mut b, zero_u, zero_u, CmpOp::Eq);
    let tid_b0 = op2(&mut b, U32, KirOp::And, tid, one_u);
    let is_even = cmp(&mut b, tid_b0, zero_u, CmpOp::Eq);
    let tid_m4 = op2(&mut b, U32, KirOp::And, tid, c3);
    let is_g0 = cmp(&mut b, tid_m4, zero_u, CmpOp::Eq);

    let tr = op2(&mut b, U32, KirOp::Shr, tid, c3);
    let tc4 = op2(&mut b, U32, KirOp::And, tid, c7);
    let by32 = op2(&mut b, U32, KirOp::Shl, by, c5);
    let bx32 = op2(&mut b, U32, KirOp::Shl, bx, c5);
    let tc_col = op2(&mut b, U32, KirOp::Shl, tc4, c2);
    let r_in = op2(&mut b, U32, KirOp::Add, by32, tr);
    let c_in = op2(&mut b, U32, KirOp::Add, bx32, tc_col);
    let r_off = op2(&mut b, U32, KirOp::Mul, r_in, cols);
    let flat_in = op2(&mut b, U32, KirOp::Add, r_off, c_in);
    let src_idx = widen(&mut b, flat_in);
    let x_row = load4(&mut b, src, src_idx, src_storage);

    let tr_pitch = op2(&mut b, U32, KirOp::Mul, tr, c33);
    let sm_row_base = op2(&mut b, U32, KirOp::Add, tr_pitch, tc_col);
    for (i, &val) in x_row.iter().enumerate() {
        let ic = u32c(&mut b, i as u32);
        let sm_i = op2(&mut b, U32, KirOp::Add, sm_row_base, ic);
        let idx = widen(&mut b, sm_i);
        let addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(addr, tile_ptr, idx));
        b.emit(KirOp::Store(addr, val, AddressSpace::Shared));
    }

    if let (Some(out_r), Some(scales_r), Some(sf_r)) = (out_r, scales_r, sf_r) {
        let (s_r, nib_r) = quantize_block16(&mut b, x_row, global_scale);
        let c_pairs = op2(&mut b, U32, KirOp::Shr, cols, c3);
        let pair_col = op2(&mut b, U32, KirOp::Shr, c_in, c3);
        let r_p = op2(&mut b, U32, KirOp::Mul, r_in, c_pairs);
        let p_flat = op2(&mut b, U32, KirOp::Add, r_p, pair_col);
        let pair_idx = widen(&mut b, p_flat);
        store_packed_u32_pair(&mut b, nib_r, out_r, pair_idx, is_even, true_b);
        let k_blk = op2(&mut b, U32, KirOp::Shr, c_in, c4);
        let off = emit_scale_offset(&mut b, r_in, k_blk, sf_r);
        store_scale_u8(&mut b, s_r, scales_r, off, is_g0);
    }

    b.emit(KirOp::Barrier);

    let tc = op2(&mut b, U32, KirOp::Shr, tid, c3);
    let tr4 = op2(&mut b, U32, KirOp::And, tid, c7);
    let tr_base = op2(&mut b, U32, KirOp::Shl, tr4, c2);
    let mut x_col = [zero_u; 4];
    for (i, slot) in x_col.iter_mut().enumerate() {
        let ic = u32c(&mut b, i as u32);
        let rr = op2(&mut b, U32, KirOp::Add, tr_base, ic);
        let rr_pitch = op2(&mut b, U32, KirOp::Mul, rr, c33);
        let sm_i = op2(&mut b, U32, KirOp::Add, rr_pitch, tc);
        let idx = widen(&mut b, sm_i);
        let addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(addr, tile_ptr, idx));
        let v = var(&mut b, F32);
        b.emit(KirOp::Load(v, addr, AddressSpace::Shared));
        *slot = v;
    }

    let (s_t, nib_t) = quantize_block16(&mut b, x_col, global_scale);
    let c_out = op2(&mut b, U32, KirOp::Add, bx32, tc);
    let r_out = op2(&mut b, U32, KirOp::Add, by32, tr_base);
    let r_pairs = op2(&mut b, U32, KirOp::Shr, rows, c3);
    let pair_r = op2(&mut b, U32, KirOp::Shr, r_out, c3);
    let c_p = op2(&mut b, U32, KirOp::Mul, c_out, r_pairs);
    let pt_flat = op2(&mut b, U32, KirOp::Add, c_p, pair_r);
    let pair_idx = widen(&mut b, pt_flat);
    store_packed_u32_pair(&mut b, nib_t, out_t, pair_idx, is_even, true_b);

    let k_blk_t = op2(&mut b, U32, KirOp::Shr, r_out, c4);
    let off_t = emit_scale_offset(&mut b, c_out, k_blk_t, sf_t);
    store_scale_u8(&mut b, s_t, scales_t, off_t, is_g0);

    b.terminate(KirTerminator::Return);
    b.finalize()
}

pub fn build(mode: Nvfp4Quant, src: Storage) -> KernelIR {
    match mode {
        Nvfp4Quant::Rows => build_rows(src),
        Nvfp4Quant::ColsT | Nvfp4Quant::Both => build_tile(mode, src),
    }
}

pub fn emit_ptx(mode: Nvfp4Quant, src: Storage) -> String {
    String::from_utf8(lower_kir_to_ptx(&build(mode, src)))
        .expect("KIR PTX is ASCII")
        .trim_end_matches('\0')
        .to_string()
}

pub mod reference {
    use super::super::fp8_quant::reference::{e4m3_to_f32, f32_to_e4m3_satfinite};
    use super::{NVFP4_BLOCK, scale_bytes, scale_offset, sf_inner};

    pub const E2M1_LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    pub fn e2m1_to_f32(nibble: u8) -> f32 {
        E2M1_LUT[(nibble & 0x0F) as usize]
    }

    pub fn f32_to_e2m1_rne(x: f32) -> u8 {
        let sign = if x.is_sign_negative() { 0x08u8 } else { 0 };
        let a = x.abs();
        let code = if a <= 0.25 {
            0
        } else if a < 0.75 {
            1
        } else if a <= 1.25 {
            2
        } else if a < 1.75 {
            3
        } else if a <= 2.5 {
            4
        } else if a < 3.5 {
            5
        } else if a <= 5.0 {
            6
        } else {
            7
        };
        sign | code
    }

    pub fn quant_rows(src: &[f32], rows: usize, k: usize, global_scale: f32) -> (Vec<u8>, Vec<u8>) {
        assert_eq!(k % 32, 0);
        let sf_in = sf_inner(k);
        let mut data = vec![0u8; rows * (k / 2)];
        let mut scales = vec![0u8; scale_bytes(rows, k)];
        for r in 0..rows {
            for blk in 0..(k / NVFP4_BLOCK) {
                let base = r * k + blk * NVFP4_BLOCK;
                let amax = src[base..base + NVFP4_BLOCK]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f32, f32::max);
                let denom = if 6.0 * global_scale > 0.0 { 6.0 * global_scale } else { 1.0 };
                let s_byte = f32_to_e4m3_satfinite(amax / denom);
                scales[scale_offset(r, blk, sf_in)] = s_byte;
                let eff = e4m3_to_f32(s_byte) * global_scale;
                let inv = if eff > 0.0 { 1.0 / eff } else { 1.0 };
                for j in 0..NVFP4_BLOCK {
                    let nib = f32_to_e2m1_rne(src[base + j] * inv);
                    let elem = r * k + blk * NVFP4_BLOCK + j;
                    if elem.is_multiple_of(2) {
                        data[elem / 2] |= nib & 0x0F;
                    } else {
                        data[elem / 2] |= (nib & 0x0F) << 4;
                    }
                }
            }
        }
        (data, scales)
    }

    pub fn quant_cols_t(src: &[f32], rows: usize, cols: usize, global_scale: f32) -> (Vec<u8>, Vec<u8>) {
        let mut t = vec![0.0f32; cols * rows];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = src[r * cols + c];
            }
        }
        quant_rows(&t, cols, rows, global_scale)
    }

    pub fn dequant_rows(data: &[u8], scales: &[u8], rows: usize, k: usize, global_scale: f32) -> Vec<f32> {
        let sf_in = sf_inner(k);
        let mut out = vec![0.0f32; rows * k];
        for r in 0..rows {
            for blk in 0..(k / NVFP4_BLOCK) {
                let eff = e4m3_to_f32(scales[scale_offset(r, blk, sf_in)]) * global_scale;
                for j in 0..NVFP4_BLOCK {
                    let elem = r * k + blk * NVFP4_BLOCK + j;
                    let byte = data[elem / 2];
                    let nib = if elem.is_multiple_of(2) { byte & 0x0F } else { (byte >> 4) & 0x0F };
                    out[elem] = e2m1_to_f32(nib) * eff;
                }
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
    fn all_nvfp4_kernels_verify_and_lower() {
        for mode in Nvfp4Quant::ALL {
            for s in [Storage::F32, Storage::Bf16] {
                let ir = build(mode, s);
                verify(&ir).expect("nvfp4 kernel verifies");
                let ptx = emit_ptx(mode, s);
                assert!(ptx.contains(mode.kernel_name(s)));
            }
        }
    }
}
