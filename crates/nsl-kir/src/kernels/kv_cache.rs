// crates/nsl-kir/src/kernels/kv_cache.rs
//! Post-RoPE KV-cache quantizing writers and paged decode attention readers
//! built as pure KIR (zero hand-PTX), strictly obeying `docs/research/CKVQ-errata.md`.

use crate::backend_ptx::lower_kir_to_ptx;
use crate::kernel_ir::{
    AddressSpace, CmpOp, ConstValue, KernelIR, KirBuilder, KirConst, KirEdge, KirOp,
    KirTerminator, KirType, ShuffleMode, SmemLayout, SmemRegion, VarId,
};

pub const KV_WRITE_THREADS: u32 = 32;
pub const KV_ATTN_THREADS: u32 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvKernelDtype {
    Fp16,
    Fp8E4m3,
    Int8,
}

impl KvKernelDtype {
    pub const ALL: [KvKernelDtype; 3] = [
        KvKernelDtype::Fp16,
        KvKernelDtype::Fp8E4m3,
        KvKernelDtype::Int8,
    ];

    pub const fn write_kernel_name(self) -> &'static str {
        match self {
            KvKernelDtype::Fp16 => "nsl_kv_rope_write_fp16",
            KvKernelDtype::Fp8E4m3 => "nsl_kv_rope_write_fp8_e4m3",
            KvKernelDtype::Int8 => "nsl_kv_rope_write_int8",
        }
    }

    pub const fn attn_kernel_name(self) -> &'static str {
        match self {
            KvKernelDtype::Fp16 => "nsl_paged_decode_attn_fp16",
            KvKernelDtype::Fp8E4m3 => "nsl_paged_decode_attn_fp8_e4m3",
            KvKernelDtype::Int8 => "nsl_paged_decode_attn_int8",
        }
    }

    pub const fn max_abs(self) -> f32 {
        match self {
            KvKernelDtype::Fp16 => 65504.0,
            KvKernelDtype::Fp8E4m3 => 448.0,
            KvKernelDtype::Int8 => 127.0,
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

fn load_u32_g(b: &mut KirBuilder, base: VarId, idx64: VarId) -> VarId {
    let addr = var(b, KirType::Ptr(Box::new(KirType::U32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(addr, base, idx64));
    let v = var(b, KirType::U32);
    b.emit(KirOp::Load(v, addr, AddressSpace::Global));
    v
}

fn warp_max_f32(b: &mut KirBuilder, val: VarId) -> VarId {
    use KirType::{F32, U32};
    let bits = var(b, U32);
    b.emit(KirOp::Bitcast(bits, val));
    let abs_mask = u32c(b, 0x7FFF_FFFF);
    let mut m = op2(b, U32, KirOp::And, bits, abs_mask);
    for d in [16u32, 8, 4, 2, 1] {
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
    let out = var(b, F32);
    b.emit(KirOp::Bitcast(out, m));
    out
}

fn emit_round_to_i8(b: &mut KirBuilder, x: VarId) -> VarId {
    use KirType::{F32, I32, I8};
    let lo_c = f32c(b, -127.0);
    let hi_c = f32c(b, 127.0);
    let cl_lo = op2(b, F32, KirOp::Max, x, lo_c);
    let clamped = op2(b, F32, KirOp::Min, cl_lo, hi_c);
    let zf = f32c(b, 0.0);
    let nonneg = cmp(b, clamped, zf, CmpOp::Ge);
    let hp = f32c(b, 0.5);
    let hn = f32c(b, -0.5);
    let bias = select(b, F32, nonneg, hp, hn);
    let shifted = op2(b, F32, KirOp::Add, clamped, bias);
    let i32v = var(b, I32);
    b.emit(KirOp::Cast(i32v, shifted, I32));
    let i8v = var(b, I8);
    b.emit(KirOp::Cast(i8v, i32v, I8));
    i8v
}

/// Build `nsl_kv_rope_write_{fp16,fp8_e4m3,int8}`.
pub fn build_kv_rope_write(dtype: KvKernelDtype) -> KernelIR {
    use KirType::{F16, F32, I8, Ptr, U32, U8};
    const MAX_HD: u32 = 256;
    let pool_elem_ty = match dtype {
        KvKernelDtype::Fp16 => F16,
        KvKernelDtype::Fp8E4m3 => U8,
        KvKernelDtype::Int8 => I8,
    };

    let mut b = KirBuilder::new(dtype.write_kernel_name());
    let k_in = b.add_param("k_in", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let v_in = b.add_param("v_in", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let cos_row = b.add_param("cos_row", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let sin_row = b.add_param("sin_row", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let k_pool = b.add_param("k_pool", Ptr(Box::new(pool_elem_ty.clone()), AddressSpace::Global), AddressSpace::Global);
    let v_pool = b.add_param("v_pool", Ptr(Box::new(pool_elem_ty.clone()), AddressSpace::Global), AddressSpace::Global);
    let k_scales = b.add_param("k_scales", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let v_scales = b.add_param("v_scales", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let phys_block = b.add_param("phys_block", U32, AddressSpace::Global);
    let slot_in_block = b.add_param("slot_in_block", U32, AddressSpace::Global);
    let n_kv_heads = b.add_param("n_kv_heads", U32, AddressSpace::Global);
    let head_dim = b.add_param("head_dim", U32, AddressSpace::Global);
    let block_size = b.add_param("block_size", U32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "k_rot".into(),
            bytes: MAX_HD * 4,
            align: 16,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let rope_loop = b.new_block();
    let rope_body = b.new_block();
    let quant_setup = b.new_block();
    let write_loop = b.new_block();
    let write_body = b.new_block();
    let exit_bb = b.new_block();
    let d = b.add_block_param(rope_loop, U32);
    let k_max_l = b.add_block_param(rope_loop, F32);
    let v_max_l = b.add_block_param(rope_loop, F32);
    let dw = b.add_block_param(write_loop, U32);

    b.set_block(entry);
    let k_rot_smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: k_rot_smem, region: 0 });
    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let h = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(h, 0));

    let zero_u = u32c(&mut b, 0);
    let one_u = u32c(&mut b, 1);
    let warp_c = u32c(&mut b, KV_WRITE_THREADS);
    let zero_f = f32c(&mut b, 0.0);
    let one_f = f32c(&mut b, 1.0);
    let half_dim = op2(&mut b, U32, KirOp::Shr, head_dim, one_u);
    let head_base = op2(&mut b, U32, KirOp::Mul, h, head_dim);
    b.terminate(KirTerminator::Branch(KirEdge::with(rope_loop, vec![tid, zero_f, zero_f])));

    b.set_block(rope_loop);
    let d_ok = cmp(&mut b, d, half_dim, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(d_ok, KirEdge::to(rope_body), KirEdge::to(quant_setup)));

    b.set_block(rope_body);
    let d_hi = op2(&mut b, U32, KirOp::Add, d, half_dim);
    let k0_u = op2(&mut b, U32, KirOp::Add, head_base, d);
    let k1_u = op2(&mut b, U32, KirOp::Add, head_base, d_hi);
    let k0_i = widen(&mut b, k0_u);
    let k1_i = widen(&mut b, k1_u);
    let d64 = widen(&mut b, d);
    let d_hi64 = widen(&mut b, d_hi);
    let k0 = load_f32_g(&mut b, k_in, k0_i);
    let k1 = load_f32_g(&mut b, k_in, k1_i);
    let c = load_f32_g(&mut b, cos_row, d64);
    let s = load_f32_g(&mut b, sin_row, d64);

    let k0c = op2(&mut b, F32, KirOp::Mul, k0, c);
    let k1s = op2(&mut b, F32, KirOp::Mul, k1, s);
    let kr0 = op2(&mut b, F32, KirOp::Sub, k0c, k1s);
    let k1c = op2(&mut b, F32, KirOp::Mul, k1, c);
    let k0s = op2(&mut b, F32, KirOp::Mul, k0, s);
    let kr1 = op2(&mut b, F32, KirOp::Add, k1c, k0s);

    let sm0 = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let sm1 = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(sm0, k_rot_smem, d64));
    b.emit(KirOp::PtrOffset(sm1, k_rot_smem, d_hi64));
    b.emit(KirOp::Store(sm0, kr0, AddressSpace::Shared));
    b.emit(KirOp::Store(sm1, kr1, AddressSpace::Shared));

    let v0 = load_f32_g(&mut b, v_in, k0_i);
    let v1 = load_f32_g(&mut b, v_in, k1_i);

    let ak0 = var(&mut b, F32);
    let ak1 = var(&mut b, F32);
    let av0 = var(&mut b, F32);
    let av1 = var(&mut b, F32);
    b.emit(KirOp::Abs(ak0, kr0));
    b.emit(KirOp::Abs(ak1, kr1));
    b.emit(KirOp::Abs(av0, v0));
    b.emit(KirOp::Abs(av1, v1));
    let ak = op2(&mut b, F32, KirOp::Max, ak0, ak1);
    let av = op2(&mut b, F32, KirOp::Max, av0, av1);
    let nk = op2(&mut b, F32, KirOp::Max, k_max_l, ak);
    let nv = op2(&mut b, F32, KirOp::Max, v_max_l, av);
    let next_d = op2(&mut b, U32, KirOp::Add, d, warp_c);
    b.terminate(KirTerminator::Branch(KirEdge::with(rope_loop, vec![next_d, nk, nv])));

    b.set_block(quant_setup);
    b.emit(KirOp::Barrier);
    let pb_h = op2(&mut b, U32, KirOp::Mul, phys_block, n_kv_heads);
    let pbh_sum = op2(&mut b, U32, KirOp::Add, pb_h, h);
    let pbh_bs = op2(&mut b, U32, KirOp::Mul, pbh_sum, block_size);
    let slot_linear = op2(&mut b, U32, KirOp::Add, pbh_bs, slot_in_block);
    let pool_base = op2(&mut b, U32, KirOp::Mul, slot_linear, head_dim);

    let (inv_k_scale, inv_v_scale) = match dtype {
        KvKernelDtype::Fp16 => (one_f, one_f),
        KvKernelDtype::Fp8E4m3 | KvKernelDtype::Int8 => {
            let k_amax = warp_max_f32(&mut b, k_max_l);
            let v_amax = warp_max_f32(&mut b, v_max_l);
            let eps = f32c(&mut b, 1e-12);
            let max_code = f32c(&mut b, dtype.max_abs());
            let k_gt = cmp(&mut b, k_amax, eps, CmpOp::Gt);
            let v_gt = cmp(&mut b, v_amax, eps, CmpOp::Gt);
            let ks_div = op2(&mut b, F32, KirOp::Div, k_amax, max_code);
            let vs_div = op2(&mut b, F32, KirOp::Div, v_amax, max_code);
            let ks = select(&mut b, F32, k_gt, ks_div, one_f);
            let vs = select(&mut b, F32, v_gt, vs_div, one_f);
            let is_lane0 = cmp(&mut b, tid, zero_u, CmpOp::Eq);
            let s_idx64 = widen(&mut b, slot_linear);
            let ks_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
            let vs_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
            b.emit(KirOp::PtrOffset(ks_addr, k_scales, s_idx64));
            b.emit(KirOp::PtrOffset(vs_addr, v_scales, s_idx64));
            b.emit(KirOp::Predicated {
                pred: is_lane0,
                negate: false,
                op: Box::new(KirOp::Store(ks_addr, ks, AddressSpace::Global)),
            });
            b.emit(KirOp::Predicated {
                pred: is_lane0,
                negate: false,
                op: Box::new(KirOp::Store(vs_addr, vs, AddressSpace::Global)),
            });
            let ik = op2(&mut b, F32, KirOp::Div, one_f, ks);
            let iv = op2(&mut b, F32, KirOp::Div, one_f, vs);
            (ik, iv)
        }
    };
    b.terminate(KirTerminator::Branch(KirEdge::with(write_loop, vec![tid])));

    b.set_block(write_loop);
    let dw_ok = cmp(&mut b, dw, head_dim, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(dw_ok, KirEdge::to(write_body), KirEdge::to(exit_bb)));

    b.set_block(write_body);
    let dw64 = widen(&mut b, dw);
    let sm_rd = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(sm_rd, k_rot_smem, dw64));
    let kv = var(&mut b, F32);
    b.emit(KirOp::Load(kv, sm_rd, AddressSpace::Shared));
    let v_flat = op2(&mut b, U32, KirOp::Add, head_base, dw);
    let v_flat64 = widen(&mut b, v_flat);
    let vv = load_f32_g(&mut b, v_in, v_flat64);

    let dst_flat = op2(&mut b, U32, KirOp::Add, pool_base, dw);
    let dst_off = widen(&mut b, dst_flat);
    let kd_addr = var(&mut b, Ptr(Box::new(pool_elem_ty.clone()), AddressSpace::Global));
    let vd_addr = var(&mut b, Ptr(Box::new(pool_elem_ty), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(kd_addr, k_pool, dst_off));
    b.emit(KirOp::PtrOffset(vd_addr, v_pool, dst_off));

    match dtype {
        KvKernelDtype::Fp16 => {
            let kh = var(&mut b, F16);
            let vh = var(&mut b, F16);
            b.emit(KirOp::Cast(kh, kv, F16));
            b.emit(KirOp::Cast(vh, vv, F16));
            b.emit(KirOp::Store(kd_addr, kh, AddressSpace::Global));
            b.emit(KirOp::Store(vd_addr, vh, AddressSpace::Global));
        }
        KvKernelDtype::Fp8E4m3 => {
            let ks_v = op2(&mut b, F32, KirOp::Mul, kv, inv_k_scale);
            let vs_v = op2(&mut b, F32, KirOp::Mul, vv, inv_v_scale);
            let pk = var(&mut b, U32);
            let pv = var(&mut b, U32);
            b.emit(KirOp::PackE4m3x4 { dst: pk, vals: [ks_v, zero_f, zero_f, zero_f] });
            b.emit(KirOp::PackE4m3x4 { dst: pv, vals: [vs_v, zero_f, zero_f, zero_f] });
            let kb = var(&mut b, U8);
            let vb = var(&mut b, U8);
            b.emit(KirOp::Cast(kb, pk, U8));
            b.emit(KirOp::Cast(vb, pv, U8));
            b.emit(KirOp::Store(kd_addr, kb, AddressSpace::Global));
            b.emit(KirOp::Store(vd_addr, vb, AddressSpace::Global));
        }
        KvKernelDtype::Int8 => {
            let ks_v = op2(&mut b, F32, KirOp::Mul, kv, inv_k_scale);
            let vs_v = op2(&mut b, F32, KirOp::Mul, vv, inv_v_scale);
            let ki8 = emit_round_to_i8(&mut b, ks_v);
            let vi8 = emit_round_to_i8(&mut b, vs_v);
            b.emit(KirOp::Store(kd_addr, ki8, AddressSpace::Global));
            b.emit(KirOp::Store(vd_addr, vi8, AddressSpace::Global));
        }
    }

    let next_dw = op2(&mut b, U32, KirOp::Add, dw, warp_c);
    b.terminate(KirTerminator::Branch(KirEdge::with(write_loop, vec![next_dw])));

    b.set_block(exit_bb);
    b.terminate(KirTerminator::Return);
    b.finalize()
}

/// Build `nsl_paged_decode_attn_{fp16,fp8_e4m3,int8}`.
pub fn build_paged_decode_attn(dtype: KvKernelDtype) -> KernelIR {
    use KirType::{F16, F32, I8, Ptr, U32, U8};
    const MAX_HD: u32 = 256;
    let pool_elem_ty = match dtype {
        KvKernelDtype::Fp16 => F16,
        KvKernelDtype::Fp8E4m3 => U8,
        KvKernelDtype::Int8 => I8,
    };

    let mut b = KirBuilder::new(dtype.attn_kernel_name());
    let q_ptr = b.add_param("q", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let k_pool = b.add_param("k_pool", Ptr(Box::new(pool_elem_ty.clone()), AddressSpace::Global), AddressSpace::Global);
    let v_pool = b.add_param("v_pool", Ptr(Box::new(pool_elem_ty.clone()), AddressSpace::Global), AddressSpace::Global);
    let k_scales = b.add_param("k_scales", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let v_scales = b.add_param("v_scales", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let block_table = b.add_param("block_table", Ptr(Box::new(U32), AddressSpace::Global), AddressSpace::Global);
    let out_ptr = b.add_param("out", Ptr(Box::new(F32), AddressSpace::Global), AddressSpace::Global);
    let seq_len = b.add_param("seq_len", U32, AddressSpace::Global);
    let n_heads = b.add_param("n_heads", U32, AddressSpace::Global);
    let n_kv_heads = b.add_param("n_kv_heads", U32, AddressSpace::Global);
    let head_dim = b.add_param("head_dim", U32, AddressSpace::Global);
    let block_size = b.add_param("block_size", U32, AddressSpace::Global);
    let inv_sqrt_d = b.add_param("inv_sqrt_d", F32, AddressSpace::Global);

    b.set_smem_layout(SmemLayout {
        regions: vec![
            SmemRegion { name: "q_s".into(), bytes: MAX_HD * 4, align: 16, elem: F32 },
            SmemRegion { name: "scores".into(), bytes: KV_ATTN_THREADS * 4, align: 16, elem: F32 },
            SmemRegion { name: "rescale".into(), bytes: 16, align: 16, elem: F32 },
            SmemRegion { name: "out_acc".into(), bytes: MAX_HD * 4, align: 16, elem: F32 },
        ],
        dynamic: false,
    });

    let entry = b.new_block();
    let stage_q_bb = b.new_block();
    let stage_q_body = b.new_block();
    let tile_loop = b.new_block();
    let dot_setup = b.new_block();
    let dot_loop = b.new_block();
    let dot_body = b.new_block();
    let dot_store = b.new_block();
    let sm_t0_check = b.new_block();
    let sm_max_loop = b.new_block();
    let sm_max_body = b.new_block();
    let sm_exp_setup = b.new_block();
    let sm_exp_loop = b.new_block();
    let sm_exp_body = b.new_block();
    let sm_done = b.new_block();
    let v_loop = b.new_block();
    let v_body = b.new_block();
    let v_t_loop = b.new_block();
    let v_t_body = b.new_block();
    let v_d_store = b.new_block();
    let tile_next = b.new_block();
    let out_loop = b.new_block();
    let out_body = b.new_block();
    let exit_bb = b.new_block();

    let dq = b.add_block_param(stage_q_bb, U32);
    let t0 = b.add_block_param(tile_loop, U32);
    let m_run = b.add_block_param(tile_loop, F32);
    let l_run = b.add_block_param(tile_loop, F32);
    let dk = b.add_block_param(dot_loop, U32);
    let dot_acc = b.add_block_param(dot_loop, F32);
    let score_val = b.add_block_param(dot_store, F32);
    let si = b.add_block_param(sm_max_loop, U32);
    let m_cur = b.add_block_param(sm_max_loop, F32);
    let ei = b.add_block_param(sm_exp_loop, U32);
    let l_cur = b.add_block_param(sm_exp_loop, F32);
    let dv = b.add_block_param(v_loop, U32);
    let vt = b.add_block_param(v_t_loop, U32);
    let o_acc = b.add_block_param(v_t_loop, F32);
    let dout = b.add_block_param(out_loop, U32);

    b.set_block(entry);
    let q_smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let sc_smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let rs_smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let acc_smem = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::SharedRegion { dst: q_smem, region: 0 });
    b.emit(KirOp::SharedRegion { dst: sc_smem, region: 1 });
    b.emit(KirOp::SharedRegion { dst: rs_smem, region: 2 });
    b.emit(KirOp::SharedRegion { dst: acc_smem, region: 3 });

    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let qh = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(qh, 0));
    let gqa_group = op2(&mut b, U32, KirOp::Div, n_heads, n_kv_heads);
    let kvh = op2(&mut b, U32, KirOp::Div, qh, gqa_group);
    let q_head_base = op2(&mut b, U32, KirOp::Mul, qh, head_dim);

    let zero_u = u32c(&mut b, 0);
    let one_u = u32c(&mut b, 1);
    let two_u = u32c(&mut b, 2);
    let tile_c = u32c(&mut b, KV_ATTN_THREADS);
    let zero_f = f32c(&mut b, 0.0);
    let one_f = f32c(&mut b, 1.0);
    let neg_inf = f32c(&mut b, -1e30);
    let log2e = f32c(&mut b, std::f32::consts::LOG2_E);
    b.terminate(KirTerminator::Branch(KirEdge::with(stage_q_bb, vec![tid])));

    b.set_block(stage_q_bb);
    let dq_ok = cmp(&mut b, dq, head_dim, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(
        dq_ok,
        KirEdge::to(stage_q_body),
        KirEdge::with(tile_loop, vec![zero_u, neg_inf, zero_f]),
    ));

    b.set_block(stage_q_body);
    let q_u = op2(&mut b, U32, KirOp::Add, q_head_base, dq);
    let q_i = widen(&mut b, q_u);
    let dq64 = widen(&mut b, dq);
    let qv = load_f32_g(&mut b, q_ptr, q_i);
    let q_s_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let a_s_addr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(q_s_addr, q_smem, dq64));
    b.emit(KirOp::PtrOffset(a_s_addr, acc_smem, dq64));
    b.emit(KirOp::Store(q_s_addr, qv, AddressSpace::Shared));
    b.emit(KirOp::Store(a_s_addr, zero_f, AddressSpace::Shared));
    let next_dq = op2(&mut b, U32, KirOp::Add, dq, tile_c);
    b.terminate(KirTerminator::Branch(KirEdge::with(stage_q_bb, vec![next_dq])));

    b.set_block(tile_loop);
    b.emit(KirOp::Barrier);
    let more_toks = cmp(&mut b, t0, seq_len, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(
        more_toks,
        KirEdge::to(dot_setup),
        KirEdge::with(out_loop, vec![tid]),
    ));

    let load_deq = |b: &mut KirBuilder, pool: VarId, idx64: VarId, scale: VarId| -> VarId {
        let p = var(b, Ptr(Box::new(pool_elem_ty.clone()), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(p, pool, idx64));
        match dtype {
            KvKernelDtype::Fp16 => {
                let h = var(b, F16);
                b.emit(KirOp::Load(h, p, AddressSpace::Global));
                let f = var(b, F32);
                b.emit(KirOp::Cast(f, h, F32));
                f
            }
            KvKernelDtype::Fp8E4m3 => {
                let raw = var(b, U8);
                b.emit(KirOp::Load(raw, p, AddressSpace::Global));
                let u = var(b, U32);
                b.emit(KirOp::Cast(u, raw, U32));
                let d0 = var(b, F32);
                let d1 = var(b, F32);
                b.emit(KirOp::UnpackE4m3x2 { dst: [d0, d1], src: u });
                op2(b, F32, KirOp::Mul, d0, scale)
            }
            KvKernelDtype::Int8 => {
                let raw = var(b, I8);
                b.emit(KirOp::Load(raw, p, AddressSpace::Global));
                let f = var(b, F32);
                b.emit(KirOp::Cast(f, raw, F32));
                op2(b, F32, KirOp::Mul, f, scale)
            }
        }
    };

    b.set_block(dot_setup);
    let rem_toks = op2(&mut b, U32, KirOp::Sub, seq_len, t0);
    let tile_len = op2(&mut b, U32, KirOp::Min, tile_c, rem_toks);
    let tok_idx = op2(&mut b, U32, KirOp::Add, t0, tid);
    let tok_ok = cmp(&mut b, tok_idx, seq_len, CmpOp::Lt);
    let safe_tok = select(&mut b, U32, tok_ok, tok_idx, zero_u);
    let logical_blk = op2(&mut b, U32, KirOp::Div, safe_tok, block_size);
    let slot_in_blk = op2(&mut b, U32, KirOp::Rem, safe_tok, block_size);
    let lb64 = widen(&mut b, logical_blk);
    let phys_blk = load_u32_g(&mut b, block_table, lb64);
    let pb_h = op2(&mut b, U32, KirOp::Mul, phys_blk, n_kv_heads);
    let pbh = op2(&mut b, U32, KirOp::Add, pb_h, kvh);
    let pbh_bs = op2(&mut b, U32, KirOp::Mul, pbh, block_size);
    let slot_lin = op2(&mut b, U32, KirOp::Add, pbh_bs, slot_in_blk);
    let k_base = op2(&mut b, U32, KirOp::Mul, slot_lin, head_dim);
    let slot64 = widen(&mut b, slot_lin);
    let k_sc = match dtype {
        KvKernelDtype::Fp16 => one_f,
        KvKernelDtype::Fp8E4m3 | KvKernelDtype::Int8 => load_f32_g(&mut b, k_scales, slot64),
    };
    b.terminate(KirTerminator::CondBranch(
        tok_ok,
        KirEdge::with(dot_loop, vec![zero_u, zero_f]),
        KirEdge::with(dot_store, vec![neg_inf]),
    ));

    b.set_block(dot_loop);
    let dk_ok = cmp(&mut b, dk, head_dim, CmpOp::Lt);
    let scaled_dot = op2(&mut b, F32, KirOp::Mul, dot_acc, inv_sqrt_d);
    b.terminate(KirTerminator::CondBranch(
        dk_ok,
        KirEdge::to(dot_body),
        KirEdge::with(dot_store, vec![scaled_dot]),
    ));

    b.set_block(dot_body);
    let dk64 = widen(&mut b, dk);
    let q_rd = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(q_rd, q_smem, dk64));
    let qval = var(&mut b, F32);
    b.emit(KirOp::Load(qval, q_rd, AddressSpace::Shared));
    let k_flat = op2(&mut b, U32, KirOp::Add, k_base, dk);
    let k_flat64 = widen(&mut b, k_flat);
    let kval = load_deq(&mut b, k_pool, k_flat64, k_sc);
    let ndot = var(&mut b, F32);
    b.emit(KirOp::Fma(ndot, qval, kval, dot_acc));
    let next_dk = op2(&mut b, U32, KirOp::Add, dk, one_u);
    b.terminate(KirTerminator::Branch(KirEdge::with(dot_loop, vec![next_dk, ndot])));

    b.set_block(dot_store);
    let tid64 = widen(&mut b, tid);
    let sc_wr = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(sc_wr, sc_smem, tid64));
    b.emit(KirOp::Store(sc_wr, score_val, AddressSpace::Shared));
    b.emit(KirOp::Barrier);
    b.terminate(KirTerminator::Branch(KirEdge::to(sm_t0_check)));

    b.set_block(sm_t0_check);
    let is_t0 = cmp(&mut b, tid, zero_u, CmpOp::Eq);
    b.terminate(KirTerminator::CondBranch(
        is_t0,
        KirEdge::with(sm_max_loop, vec![zero_u, m_run]),
        KirEdge::to(sm_done),
    ));

    b.set_block(sm_max_loop);
    let si_ok = cmp(&mut b, si, tile_len, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(si_ok, KirEdge::to(sm_max_body), KirEdge::to(sm_exp_setup)));

    b.set_block(sm_max_body);
    let si64 = widen(&mut b, si);
    let sp = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(sp, sc_smem, si64));
    let sv = var(&mut b, F32);
    b.emit(KirOp::Load(sv, sp, AddressSpace::Shared));
    let m_next = op2(&mut b, F32, KirOp::Max, m_cur, sv);
    let next_si = op2(&mut b, U32, KirOp::Add, si, one_u);
    b.terminate(KirTerminator::Branch(KirEdge::with(sm_max_loop, vec![next_si, m_next])));

    b.set_block(sm_exp_setup);
    let m_diff = op2(&mut b, F32, KirOp::Sub, m_run, m_cur);
    let dm = op2(&mut b, F32, KirOp::Mul, m_diff, log2e);
    let rescale = var(&mut b, F32);
    b.emit(KirOp::Exp2(rescale, dm));
    let l_scaled = op2(&mut b, F32, KirOp::Mul, l_run, rescale);
    b.terminate(KirTerminator::Branch(KirEdge::with(sm_exp_loop, vec![zero_u, l_scaled])));

    b.set_block(sm_exp_loop);
    let ei_ok = cmp(&mut b, ei, tile_len, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(ei_ok, KirEdge::to(sm_exp_body), KirEdge::to(sm_done)));

    b.set_block(sm_exp_body);
    let ei64 = widen(&mut b, ei);
    let sp = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(sp, sc_smem, ei64));
    let sv = var(&mut b, F32);
    b.emit(KirOp::Load(sv, sp, AddressSpace::Shared));
    let s_sub = op2(&mut b, F32, KirOp::Sub, sv, m_cur);
    let diff = op2(&mut b, F32, KirOp::Mul, s_sub, log2e);
    let w = var(&mut b, F32);
    b.emit(KirOp::Exp2(w, diff));
    b.emit(KirOp::Store(sp, w, AddressSpace::Shared));
    let l_next = op2(&mut b, F32, KirOp::Add, l_cur, w);
    let z64 = widen(&mut b, zero_u);
    let o64 = widen(&mut b, one_u);
    let t2_64 = widen(&mut b, two_u);
    let rs0 = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let rs1 = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let rs2 = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(rs0, rs_smem, z64));
    b.emit(KirOp::PtrOffset(rs1, rs_smem, o64));
    b.emit(KirOp::PtrOffset(rs2, rs_smem, t2_64));
    b.emit(KirOp::Store(rs0, rescale, AddressSpace::Shared));
    b.emit(KirOp::Store(rs1, m_cur, AddressSpace::Shared));
    b.emit(KirOp::Store(rs2, l_next, AddressSpace::Shared));
    let next_ei = op2(&mut b, U32, KirOp::Add, ei, one_u);
    b.terminate(KirTerminator::Branch(KirEdge::with(sm_exp_loop, vec![next_ei, l_next])));

    b.set_block(sm_done);
    b.emit(KirOp::Barrier);
    let z64_b = widen(&mut b, zero_u);
    let o64_b = widen(&mut b, one_u);
    let t2_64_b = widen(&mut b, two_u);
    let rs0 = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let rs1 = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    let rs2 = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(rs0, rs_smem, z64_b));
    b.emit(KirOp::PtrOffset(rs1, rs_smem, o64_b));
    b.emit(KirOp::PtrOffset(rs2, rs_smem, t2_64_b));
    let tile_rescale = var(&mut b, F32);
    let m_new = var(&mut b, F32);
    let l_new = var(&mut b, F32);
    b.emit(KirOp::Load(tile_rescale, rs0, AddressSpace::Shared));
    b.emit(KirOp::Load(m_new, rs1, AddressSpace::Shared));
    b.emit(KirOp::Load(l_new, rs2, AddressSpace::Shared));
    b.terminate(KirTerminator::Branch(KirEdge::with(v_loop, vec![tid])));

    b.set_block(v_loop);
    let dv_ok = cmp(&mut b, dv, head_dim, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(dv_ok, KirEdge::to(v_body), KirEdge::to(tile_next)));

    b.set_block(v_body);
    let dv64 = widen(&mut b, dv);
    let acc_p = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(acc_p, acc_smem, dv64));
    let prev_o = var(&mut b, F32);
    b.emit(KirOp::Load(prev_o, acc_p, AddressSpace::Shared));
    let scaled_o = op2(&mut b, F32, KirOp::Mul, prev_o, tile_rescale);
    b.terminate(KirTerminator::Branch(KirEdge::with(v_t_loop, vec![zero_u, scaled_o])));

    b.set_block(v_t_loop);
    let vt_ok = cmp(&mut b, vt, tile_len, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(vt_ok, KirEdge::to(v_t_body), KirEdge::to(v_d_store)));

    b.set_block(v_t_body);
    let vt64 = widen(&mut b, vt);
    let w_p = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(w_p, sc_smem, vt64));
    let wv = var(&mut b, F32);
    b.emit(KirOp::Load(wv, w_p, AddressSpace::Shared));

    let cur_tok = op2(&mut b, U32, KirOp::Add, t0, vt);
    let lb = op2(&mut b, U32, KirOp::Div, cur_tok, block_size);
    let sl = op2(&mut b, U32, KirOp::Rem, cur_tok, block_size);
    let lb64_v = widen(&mut b, lb);
    let pb = load_u32_g(&mut b, block_table, lb64_v);
    let pb_h2 = op2(&mut b, U32, KirOp::Mul, pb, n_kv_heads);
    let pbh2 = op2(&mut b, U32, KirOp::Add, pb_h2, kvh);
    let pbh2_bs = op2(&mut b, U32, KirOp::Mul, pbh2, block_size);
    let v_slot = op2(&mut b, U32, KirOp::Add, pbh2_bs, sl);
    let v_slot64 = widen(&mut b, v_slot);
    let v_sc = match dtype {
        KvKernelDtype::Fp16 => one_f,
        KvKernelDtype::Fp8E4m3 | KvKernelDtype::Int8 => load_f32_g(&mut b, v_scales, v_slot64),
    };
    let v_slot_hd = op2(&mut b, U32, KirOp::Mul, v_slot, head_dim);
    let v_elem_u = op2(&mut b, U32, KirOp::Add, v_slot_hd, dv);
    let v_elem_idx = widen(&mut b, v_elem_u);
    let vval = load_deq(&mut b, v_pool, v_elem_idx, v_sc);
    let o_next = var(&mut b, F32);
    b.emit(KirOp::Fma(o_next, wv, vval, o_acc));
    let next_vt = op2(&mut b, U32, KirOp::Add, vt, one_u);
    b.terminate(KirTerminator::Branch(KirEdge::with(v_t_loop, vec![next_vt, o_next])));

    b.set_block(v_d_store);
    b.emit(KirOp::Store(acc_p, o_acc, AddressSpace::Shared));
    let next_dv = op2(&mut b, U32, KirOp::Add, dv, tile_c);
    b.terminate(KirTerminator::Branch(KirEdge::with(v_loop, vec![next_dv])));

    b.set_block(tile_next);
    let next_t0 = op2(&mut b, U32, KirOp::Add, t0, tile_c);
    b.terminate(KirTerminator::Branch(KirEdge::with(tile_loop, vec![next_t0, m_new, l_new])));

    b.set_block(out_loop);
    let dout_ok = cmp(&mut b, dout, head_dim, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(dout_ok, KirEdge::to(out_body), KirEdge::to(exit_bb)));

    b.set_block(out_body);
    let dout64 = widen(&mut b, dout);
    let acc_rd = var(&mut b, Ptr(Box::new(F32), AddressSpace::Shared));
    b.emit(KirOp::PtrOffset(acc_rd, acc_smem, dout64));
    let num = var(&mut b, F32);
    b.emit(KirOp::Load(num, acc_rd, AddressSpace::Shared));
    let l_pos = cmp(&mut b, l_run, zero_f, CmpOp::Gt);
    let safe_l = select(&mut b, F32, l_pos, l_run, one_f);
    let val = op2(&mut b, F32, KirOp::Div, num, safe_l);
    let dst_u = op2(&mut b, U32, KirOp::Add, q_head_base, dout);
    let dst64 = widen(&mut b, dst_u);
    let dst_p = var(&mut b, Ptr(Box::new(F32), AddressSpace::Global));
    b.emit(KirOp::PtrOffset(dst_p, out_ptr, dst64));
    b.emit(KirOp::Store(dst_p, val, AddressSpace::Global));
    let next_dout = op2(&mut b, U32, KirOp::Add, dout, tile_c);
    b.terminate(KirTerminator::Branch(KirEdge::with(out_loop, vec![next_dout])));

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

pub fn emit_kv_rope_write_ptx(dtype: KvKernelDtype) -> String {
    ptx_string(&build_kv_rope_write(dtype))
}

pub fn emit_paged_decode_attn_ptx(dtype: KvKernelDtype) -> String {
    ptx_string(&build_paged_decode_attn(dtype))
}

pub mod reference {
    use super::super::fp8_quant::reference::{e4m3_to_f32, f32_to_e4m3_satfinite};
    use super::KvKernelDtype;

    pub fn rope_half_split(k: &[f32], cos_row: &[f32], sin_row: &[f32], n_kv_heads: usize, head_dim: usize) -> Vec<f32> {
        let half = head_dim / 2;
        let mut out = vec![0.0f32; n_kv_heads * head_dim];
        for h in 0..n_kv_heads {
            let base = h * head_dim;
            for d in 0..half {
                let k0 = k[base + d];
                let k1 = k[base + d + half];
                let c = cos_row[d];
                let s = sin_row[d];
                out[base + d] = k0 * c - k1 * s;
                out[base + d + half] = k1 * c + k0 * s;
            }
        }
        out
    }

    pub fn quantize_head_vec(v: &[f32], dtype: KvKernelDtype) -> (Vec<f32>, f32) {
        match dtype {
            KvKernelDtype::Fp16 => (v.to_vec(), 1.0),
            KvKernelDtype::Fp8E4m3 => {
                let amax = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                let scale = if amax > 1e-12 { amax / 448.0 } else { 1.0 };
                let inv = 1.0 / scale;
                let deq = v.iter().map(|&x| e4m3_to_f32(f32_to_e4m3_satfinite(x * inv)) * scale).collect();
                (deq, scale)
            }
            KvKernelDtype::Int8 => {
                let amax = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                let scale = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
                let inv = 1.0 / scale;
                let deq = v.iter().map(|&x| (x * inv).round().clamp(-127.0, 127.0) * scale).collect();
                (deq, scale)
            }
        }
    }

    pub fn decode_attn_f64(
        q: &[f32],
        k_seq: &[Vec<f32>],
        v_seq: &[Vec<f32>],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let gqa = n_heads / n_kv_heads;
        let inv_sqrt = 1.0 / (head_dim as f64).sqrt();
        let mut out = vec![0.0f32; n_heads * head_dim];
        for qh in 0..n_heads {
            let kvh = qh / gqa;
            let q_slice = &q[qh * head_dim..(qh + 1) * head_dim];
            let scores: Vec<f64> = k_seq
                .iter()
                .map(|kt| {
                    let ks = &kt[kvh * head_dim..(kvh + 1) * head_dim];
                    q_slice.iter().zip(ks).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * inv_sqrt
                })
                .collect();
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let denom: f64 = exps.iter().sum();
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for (t, &w) in exps.iter().enumerate() {
                    acc += (w / denom) * v_seq[t][kvh * head_dim + d] as f64;
                }
                out[qh * head_dim + d] = acc as f32;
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
    fn all_kv_cache_kernels_verify_and_lower() {
        for dt in KvKernelDtype::ALL {
            verify(&build_kv_rope_write(dt)).expect("kv_rope_write verifies");
            verify(&build_paged_decode_attn(dt)).expect("paged_decode_attn verifies");
            assert!(emit_kv_rope_write_ptx(dt).contains(dt.write_kernel_name()));
            assert!(emit_paged_decode_attn_ptx(dt).contains(dt.attn_kernel_name()));
        }
    }
}
