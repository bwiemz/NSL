// crates/nsl-kir/src/kernels/fake_quant.rs
//! QAT / Straight-Through Estimator (STE) GPU forward & backward kernels built
//! as pure KIR (zero hand-PTX).

use crate::backend_ptx::lower_kir_to_ptx;
use crate::kernel_ir::{
    AddressSpace, CmpOp, ConstValue, KernelIR, KirBuilder, KirConst, KirEdge, KirOp,
    KirTerminator, KirType, SmemLayout, SmemRegion, VarId,
};

pub const FAKE_QUANT_THREADS: u32 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FakeQuantKernelMode {
    Int8,
    Int4,
    Ternary158,
    Fp8E4m3,
    Fp4E2m1,
}

impl FakeQuantKernelMode {
    pub const ALL: [FakeQuantKernelMode; 5] = [
        FakeQuantKernelMode::Int8,
        FakeQuantKernelMode::Int4,
        FakeQuantKernelMode::Ternary158,
        FakeQuantKernelMode::Fp8E4m3,
        FakeQuantKernelMode::Fp4E2m1,
    ];

    pub const fn fwd_kernel_name(self) -> &'static str {
        match self {
            FakeQuantKernelMode::Int8 => "nsl_fake_quant_fwd_int8_f32",
            FakeQuantKernelMode::Int4 => "nsl_fake_quant_fwd_int4_f32",
            FakeQuantKernelMode::Ternary158 => "nsl_fake_quant_fwd_ternary158_f32",
            FakeQuantKernelMode::Fp8E4m3 => "nsl_fake_quant_fwd_fp8_e4m3_f32",
            FakeQuantKernelMode::Fp4E2m1 => "nsl_fake_quant_fwd_fp4_e2m1_f32",
        }
    }

    pub const fn bwd_kernel_name(self) -> &'static str {
        match self {
            FakeQuantKernelMode::Int8 => "nsl_fake_quant_bwd_int8_f32",
            FakeQuantKernelMode::Int4 => "nsl_fake_quant_bwd_int4_f32",
            FakeQuantKernelMode::Ternary158 => "nsl_fake_quant_bwd_ternary158_f32",
            FakeQuantKernelMode::Fp8E4m3 => "nsl_fake_quant_bwd_fp8_e4m3_f32",
            FakeQuantKernelMode::Fp4E2m1 => "nsl_fake_quant_bwd_fp4_e2m1_f32",
        }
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

fn load_f32_g(b: &mut KirBuilder, base: VarId, idx64: VarId) -> VarId {
    let addr = var(b, KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(addr, base, idx64));
    let v = var(b, KirType::F32);
    b.emit(KirOp::Load(v, addr, AddressSpace::Global));
    v
}

fn emit_round_f32(b: &mut KirBuilder, x: VarId) -> VarId {
    use KirType::{F32, I32};
    let zf = f32c(b, 0.0);
    let hp = f32c(b, 0.5);
    let hn = f32c(b, -0.5);
    let nonneg = cmp(b, x, zf, CmpOp::Ge);
    let bias = select(b, F32, nonneg, hp, hn);
    let shifted = op2(b, F32, KirOp::Add, x, bias);
    let iv = var(b, I32);
    b.emit(KirOp::Cast(iv, shifted, I32));
    let out = var(b, F32);
    b.emit(KirOp::Cast(out, iv, F32));
    out
}

fn emit_fp4_e2m1_roundtrip(b: &mut KirBuilder, x: VarId) -> VarId {
    use KirType::F32;
    let abs_x = var(b, F32);
    b.emit(KirOp::Abs(abs_x, x));

    let mut mag = f32c(b, 0.0);
    for (thresh, op_cmp, level) in [
        (0.25f32, CmpOp::Gt, 0.5f32),
        (0.75, CmpOp::Ge, 1.0),
        (1.25, CmpOp::Gt, 1.5),
        (1.75, CmpOp::Ge, 2.0),
        (2.50, CmpOp::Gt, 3.0),
        (3.50, CmpOp::Ge, 4.0),
        (5.00, CmpOp::Gt, 6.0),
    ] {
        let tc = f32c(b, thresh);
        let c = cmp(b, abs_x, tc, op_cmp);
        let lc = f32c(b, level);
        mag = select(b, F32, c, lc, mag);
    }
    let zf = f32c(b, 0.0);
    let neg_mag = op2(b, F32, KirOp::Sub, zf, mag);
    let is_neg = cmp(b, x, zf, CmpOp::Lt);
    select(b, F32, is_neg, neg_mag, mag)
}

fn cta_reduce_group_stat(b: &mut KirBuilder, smem_ptr: VarId, tid: VarId, local: VarId, is_sum: bool) -> VarId {
    use KirType::{F32, Ptr, U32};
    let zero_u = u32c(b, 0);
    let tid64 = widen(b, tid);
    let my_p = var(b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(my_p, smem_ptr, tid64));
    b.emit(KirOp::Store(my_p, local, AddressSpace::Shared));
    b.emit(KirOp::Barrier);

    for step in [64u32, 32, 16, 8, 4, 2, 1] {
        let step_c = u32c(b, step);
        let active = cmp(b, tid, step_c, CmpOp::Lt);
        let tid_plus = op2(b, U32, KirOp::Add, tid, step_c);
        let partner = select(b, U32, active, tid_plus, zero_u);
        let p64 = widen(b, partner);
        let pp = var(b, Ptr(Box::new(F32), AddressSpace::Shared));
        b.emit(KirOp::PtrOffset(pp, smem_ptr, p64));
        let cur = var(b, F32);
        let oth = var(b, F32);
        b.emit(KirOp::Load(cur, my_p, AddressSpace::Shared));
        b.emit(KirOp::Load(oth, pp, AddressSpace::Shared));
        let combined = if is_sum {
            op2(b, F32, KirOp::Add, cur, oth)
        } else {
            op2(b, F32, KirOp::Max, cur, oth)
        };
        b.emit(KirOp::Predicated {
            pred: active,
            negate: false,
            op: Box::new(KirOp::Store(my_p, combined, AddressSpace::Shared)),
        });
        b.emit(KirOp::Barrier);
    }

    let total = var(b, F32);
    b.emit(KirOp::Load(total, smem_ptr, AddressSpace::Shared));
    total
}

/// Build forward fake-quantization kernel `nsl_fake_quant_fwd_<mode>_f32(x, out, n, group_size)`.
pub fn build_fwd(mode: FakeQuantKernelMode) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let is_ternary = matches!(mode, FakeQuantKernelMode::Ternary158);
    let mut b = KirBuilder::new(mode.fwd_kernel_name());
    let x_ptr = b.add_param("x", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let out_ptr = b.add_param("out", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let n = b.add_param("n", U32, AddressSpace::Global);
    let group_size = b.add_param("group_size", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "red".into(),
            bytes: FAKE_QUANT_THREADS * 4,
            align: 16,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let scan_bb = b.new_block();
    let scan_body = b.new_block();
    let quant_setup = b.new_block();
    let quant_bb = b.new_block();
    let quant_body = b.new_block();
    let exit_bb = b.new_block();
    let i_sc = b.add_block_param(scan_bb, U32);
    let stat = b.add_block_param(scan_bb, F32);
    let iq = b.add_block_param(quant_bb, U32);

    b.set_block(entry);
    let red_ptr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: red_ptr, region: 0 });
    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let g_idx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(g_idx, 0));
    let bdim = u32c(&mut b, FAKE_QUANT_THREADS);
    let zero_f = f32c(&mut b, 0.0);
    let one_f = f32c(&mut b, 1.0);

    let g_start = op2(&mut b, U32, KirOp::Mul, g_idx, group_size);
    let g_end_raw = op2(&mut b, U32, KirOp::Add, g_start, group_size);
    let g_end = op2(&mut b, U32, KirOp::Min, g_end_raw, n);
    let g_len_u = op2(&mut b, U32, KirOp::Sub, g_end, g_start);
    let g_len_f = var(&mut b, F32);
    b.emit(KirOp::Cast(g_len_f, g_len_u, F32));
    let start_sc = op2(&mut b, U32, KirOp::Add, g_start, tid);
    b.terminate(KirTerminator::Branch(KirEdge::with(scan_bb, vec![start_sc, zero_f])));

    b.set_block(scan_bb);
    let sc_ok = cmp(&mut b, i_sc, g_end, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(sc_ok, KirEdge::to(scan_body), KirEdge::to(quant_setup)));

    b.set_block(scan_body);
    let isc64 = widen(&mut b, i_sc);
    let v = load_f32_g(&mut b, x_ptr, isc64);
    let av = var(&mut b, F32);
    b.emit(KirOp::Abs(av, v));
    let nstat = if is_ternary {
        op2(&mut b, F32, KirOp::Add, stat, av)
    } else {
        op2(&mut b, F32, KirOp::Max, stat, av)
    };
    let next_sc = op2(&mut b, U32, KirOp::Add, i_sc, bdim);
    b.terminate(KirTerminator::Branch(KirEdge::with(scan_bb, vec![next_sc, nstat])));

    b.set_block(quant_setup);
    let reduced = cta_reduce_group_stat(&mut b, red_ptr, tid, stat, is_ternary);
    let scale = match mode {
        FakeQuantKernelMode::Ternary158 => {
            let len_gt = cmp(&mut b, g_len_f, zero_f, CmpOp::Gt);
            let safe_len = select(&mut b, F32, len_gt, g_len_f, one_f);
            let mean_abs = op2(&mut b, F32, KirOp::Div, reduced, safe_len);
            let floor_c = f32c(&mut b, 1e-8);
            op2(&mut b, F32, KirOp::Max, mean_abs, floor_c)
        }
        FakeQuantKernelMode::Int8
        | FakeQuantKernelMode::Int4
        | FakeQuantKernelMode::Fp8E4m3
        | FakeQuantKernelMode::Fp4E2m1 => {
            let qmax_v = match mode {
                FakeQuantKernelMode::Int8 => 127.0f32,
                FakeQuantKernelMode::Int4 => 7.0f32,
                FakeQuantKernelMode::Fp8E4m3 => 448.0f32,
                FakeQuantKernelMode::Fp4E2m1 => 6.0f32,
                FakeQuantKernelMode::Ternary158 => 1.0f32,
            };
            let eps = f32c(&mut b, 1e-12);
            let qmax_c = f32c(&mut b, qmax_v);
            let gt = cmp(&mut b, reduced, eps, CmpOp::Gt);
            let sc_div = op2(&mut b, F32, KirOp::Div, reduced, qmax_c);
            select(&mut b, F32, gt, sc_div, one_f)
        }
    };
    let inv_scale = op2(&mut b, F32, KirOp::Div, one_f, scale);
    let start_q = op2(&mut b, U32, KirOp::Add, g_start, tid);
    b.terminate(KirTerminator::Branch(KirEdge::with(quant_bb, vec![start_q])));

    b.set_block(quant_bb);
    let iq_ok = cmp(&mut b, iq, g_end, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(iq_ok, KirEdge::to(quant_body), KirEdge::to(exit_bb)));

    b.set_block(quant_body);
    let i64_v = widen(&mut b, iq);
    let xv = load_f32_g(&mut b, x_ptr, i64_v);
    let sv = op2(&mut b, F32, KirOp::Mul, xv, inv_scale);
    let qv = match mode {
        FakeQuantKernelMode::Int8 => {
            let r = emit_round_f32(&mut b, sv);
            let lo = f32c(&mut b, -127.0);
            let hi = f32c(&mut b, 127.0);
            let r1 = op2(&mut b, F32, KirOp::Max, r, lo);
            op2(&mut b, F32, KirOp::Min, r1, hi)
        }
        FakeQuantKernelMode::Int4 => {
            let r = emit_round_f32(&mut b, sv);
            let lo = f32c(&mut b, -7.0);
            let hi = f32c(&mut b, 7.0);
            let r1 = op2(&mut b, F32, KirOp::Max, r, lo);
            op2(&mut b, F32, KirOp::Min, r1, hi)
        }
        FakeQuantKernelMode::Ternary158 => {
            let r = emit_round_f32(&mut b, sv);
            let lo = f32c(&mut b, -1.0);
            let r1 = op2(&mut b, F32, KirOp::Max, r, lo);
            op2(&mut b, F32, KirOp::Min, r1, one_f)
        }
        FakeQuantKernelMode::Fp8E4m3 => {
            let packed = var(&mut b, U32);
            b.emit(KirOp::PackE4m3x4 { dst: packed, vals: [sv, zero_f, zero_f, zero_f] });
            let d0 = var(&mut b, F32);
            let d1 = var(&mut b, F32);
            b.emit(KirOp::UnpackE4m3x2 { dst: [d0, d1], src: packed });
            d0
        }
        FakeQuantKernelMode::Fp4E2m1 => emit_fp4_e2m1_roundtrip(&mut b, sv),
    };
    let y = op2(&mut b, F32, KirOp::Mul, qv, scale);
    let dst_p = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(dst_p, out_ptr, i64_v));
    b.emit(KirOp::Store(dst_p, y, AddressSpace::Global));
    let next_iq = op2(&mut b, U32, KirOp::Add, iq, bdim);
    b.terminate(KirTerminator::Branch(KirEdge::with(quant_bb, vec![next_iq])));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.finalize()
}

/// Build STE backward kernel `nsl_fake_quant_bwd_<mode>_f32(dy, x, dx, n, group_size, clip_grad)`.
pub fn build_bwd(mode: FakeQuantKernelMode) -> KernelIR {
    use KirType::{F32, Ptr, U32};
    let is_ternary = matches!(mode, FakeQuantKernelMode::Ternary158);
    let mut b = KirBuilder::new(mode.bwd_kernel_name());
    let dy_ptr = b.add_param("dy", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let x_ptr = b.add_param("x", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let dx_ptr = b.add_param("dx", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let n = b.add_param("n", U32, AddressSpace::Global);
    let group_size = b.add_param("group_size", U32, AddressSpace::Global);
    let clip_grad = b.add_param("clip_grad", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "red".into(),
            bytes: FAKE_QUANT_THREADS * 4,
            align: 16,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let scan_bb = b.new_block();
    let scan_body = b.new_block();
    let mask_setup = b.new_block();
    let mask_bb = b.new_block();
    let mask_body = b.new_block();
    let exit_bb = b.new_block();
    let i_sc = b.add_block_param(scan_bb, U32);
    let stat = b.add_block_param(scan_bb, F32);
    let im = b.add_block_param(mask_bb, U32);

    b.set_block(entry);
    let red_ptr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: red_ptr, region: 0 });
    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let g_idx = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(g_idx, 0));
    let bdim = u32c(&mut b, FAKE_QUANT_THREADS);
    let zero_u = u32c(&mut b, 0);
    let zero_f = f32c(&mut b, 0.0);
    let one_f = f32c(&mut b, 1.0);

    let g_start = op2(&mut b, U32, KirOp::Mul, g_idx, group_size);
    let g_end_raw = op2(&mut b, U32, KirOp::Add, g_start, group_size);
    let g_end = op2(&mut b, U32, KirOp::Min, g_end_raw, n);
    let g_len_u = op2(&mut b, U32, KirOp::Sub, g_end, g_start);
    let g_len_f = var(&mut b, F32);
    b.emit(KirOp::Cast(g_len_f, g_len_u, F32));
    let start_sc = op2(&mut b, U32, KirOp::Add, g_start, tid);
    b.terminate(KirTerminator::Branch(KirEdge::with(scan_bb, vec![start_sc, zero_f])));

    b.set_block(scan_bb);
    let sc_ok = cmp(&mut b, i_sc, g_end, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(sc_ok, KirEdge::to(scan_body), KirEdge::to(mask_setup)));

    b.set_block(scan_body);
    let isc64 = widen(&mut b, i_sc);
    let v = load_f32_g(&mut b, x_ptr, isc64);
    let av = var(&mut b, F32);
    b.emit(KirOp::Abs(av, v));
    let nstat = if is_ternary {
        op2(&mut b, F32, KirOp::Add, stat, av)
    } else {
        op2(&mut b, F32, KirOp::Max, stat, av)
    };
    let next_sc = op2(&mut b, U32, KirOp::Add, i_sc, bdim);
    b.terminate(KirTerminator::Branch(KirEdge::with(scan_bb, vec![next_sc, nstat])));

    b.set_block(mask_setup);
    let reduced = cta_reduce_group_stat(&mut b, red_ptr, tid, stat, is_ternary);
    let bound = if is_ternary {
        let len_gt = cmp(&mut b, g_len_f, zero_f, CmpOp::Gt);
        let safe_len = select(&mut b, F32, len_gt, g_len_f, one_f);
        let mean_abs = op2(&mut b, F32, KirOp::Div, reduced, safe_len);
        let floor_c = f32c(&mut b, 1e-8);
        let gamma = op2(&mut b, F32, KirOp::Max, mean_abs, floor_c);
        let k_mul = f32c(&mut b, 1.5 * (1.0 + 1e-6));
        op2(&mut b, F32, KirOp::Mul, gamma, k_mul)
    } else {
        let floor_c = f32c(&mut b, 1e-12);
        let am = op2(&mut b, F32, KirOp::Max, reduced, floor_c);
        let k_mul = f32c(&mut b, 1.0 + 1e-6);
        op2(&mut b, F32, KirOp::Mul, am, k_mul)
    };
    let unclipped = cmp(&mut b, clip_grad, zero_u, CmpOp::Eq);
    let start_m = op2(&mut b, U32, KirOp::Add, g_start, tid);
    b.terminate(KirTerminator::Branch(KirEdge::with(mask_bb, vec![start_m])));

    b.set_block(mask_bb);
    let im_ok = cmp(&mut b, im, g_end, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(im_ok, KirEdge::to(mask_body), KirEdge::to(exit_bb)));

    b.set_block(mask_body);
    let i64_v = widen(&mut b, im);
    let dyv = load_f32_g(&mut b, dy_ptr, i64_v);
    let xv = load_f32_g(&mut b, x_ptr, i64_v);
    let ax = var(&mut b, F32);
    b.emit(KirOp::Abs(ax, xv));
    let in_range = cmp(&mut b, ax, bound, CmpOp::Le);
    let clipped_dx = select(&mut b, F32, in_range, dyv, zero_f);
    let dxv = select(&mut b, F32, unclipped, dyv, clipped_dx);
    let dst_p = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(dst_p, dx_ptr, i64_v));
    b.emit(KirOp::Store(dst_p, dxv, AddressSpace::Global));
    let next_im = op2(&mut b, U32, KirOp::Add, im, bdim);
    b.terminate(KirTerminator::Branch(KirEdge::with(mask_bb, vec![next_im])));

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

pub fn emit_fwd_ptx(mode: FakeQuantKernelMode) -> String {
    ptx_string(&build_fwd(mode))
}

pub fn emit_bwd_ptx(mode: FakeQuantKernelMode) -> String {
    ptx_string(&build_bwd(mode))
}

pub mod reference {
    use super::super::fp8_quant::reference::{e4m3_to_f32, f32_to_e4m3_satfinite};
    use super::super::nvfp4_quant::reference::{e2m1_to_f32, f32_to_e2m1_rne};
    use super::FakeQuantKernelMode;

    pub fn fake_quant_fwd(x: &[f32], group_size: usize, mode: FakeQuantKernelMode) -> Vec<f32> {
        let gs = if group_size == 0 { x.len().max(1) } else { group_size };
        let mut out = vec![0.0f32; x.len()];
        let mut s = 0;
        while s < x.len() {
            let e = (s + gs).min(x.len());
            let grp = &x[s..e];
            match mode {
                FakeQuantKernelMode::Ternary158 => {
                    let gamma = (grp.iter().map(|v| v.abs()).sum::<f32>() / (grp.len() as f32)).max(1e-8);
                    for i in s..e {
                        out[i] = (x[i] / gamma).round().clamp(-1.0, 1.0) * gamma;
                    }
                }
                FakeQuantKernelMode::Int8 => {
                    let amax = grp.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let sc = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
                    for i in s..e {
                        out[i] = (x[i] / sc).round().clamp(-127.0, 127.0) * sc;
                    }
                }
                FakeQuantKernelMode::Int4 => {
                    let amax = grp.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let sc = if amax > 1e-12 { amax / 7.0 } else { 1.0 };
                    for i in s..e {
                        out[i] = (x[i] / sc).round().clamp(-7.0, 7.0) * sc;
                    }
                }
                FakeQuantKernelMode::Fp8E4m3 => {
                    let amax = grp.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let sc = if amax > 1e-12 { amax / 448.0 } else { 1.0 };
                    for i in s..e {
                        out[i] = e4m3_to_f32(f32_to_e4m3_satfinite(x[i] / sc)) * sc;
                    }
                }
                FakeQuantKernelMode::Fp4E2m1 => {
                    let amax = grp.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let sc = if amax > 1e-12 { amax / 6.0 } else { 1.0 };
                    for i in s..e {
                        out[i] = e2m1_to_f32(f32_to_e2m1_rne(x[i] / sc)) * sc;
                    }
                }
            }
            s = e;
        }
        out
    }

    pub fn fake_quant_bwd(dy: &[f32], x: &[f32], group_size: usize, mode: FakeQuantKernelMode, clip_grad: bool) -> Vec<f32> {
        if !clip_grad {
            return dy.to_vec();
        }
        let gs = if group_size == 0 { x.len().max(1) } else { group_size };
        let mut dx = vec![0.0f32; x.len()];
        let mut s = 0;
        while s < x.len() {
            let e = (s + gs).min(x.len());
            let grp = &x[s..e];
            let bound = match mode {
                FakeQuantKernelMode::Ternary158 => {
                    let gamma = (grp.iter().map(|v| v.abs()).sum::<f32>() / (grp.len() as f32)).max(1e-8);
                    1.5 * gamma * (1.0 + 1e-6)
                }
                _ => grp.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-12) * (1.0 + 1e-6),
            };
            for i in s..e {
                dx[i] = if x[i].abs() <= bound { dy[i] } else { 0.0 };
            }
            s = e;
        }
        dx
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kir_verify::verify;

    #[test]
    fn all_fake_quant_kernels_verify_and_lower() {
        for mode in FakeQuantKernelMode::ALL {
            verify(&build_fwd(mode)).expect("fake_quant fwd verifies");
            verify(&build_bwd(mode)).expect("fake_quant bwd verifies");
            assert!(emit_fwd_ptx(mode).contains(mode.fwd_kernel_name()));
            assert!(emit_bwd_ptx(mode).contains(mode.bwd_kernel_name()));
        }
    }
}
