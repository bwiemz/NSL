// crates/nsl-kir/src/kernels/sum_sq.rs
//! The runtime's f64-accumulated sum of squares from `cuda/fused_kernels.rs`,
//! as KIR (new-roadmap item 5): `nsl_sum_sq_f64_acc_f32(inp, out, n)`.
//!
//! Gradient clipping compares `sqrt(Σ g²)` against `max_norm`, so the sum is
//! accumulated in f64: an f32 sum that runs low can decline a clip the host
//! path would make. The kernel is grid-strided on blocks of
//! [`SUM_SQ_BLOCK`] threads. Thread `k` of the launch (`%ctaid.x · %ntid.x +
//! %tid.x`) folds `inp[k], inp[k + s], …` for the stride `s = %ntid.x ·
//! %nctaid.x`, squaring each value in f64 and adding it with one rounding
//! (`fma.rn.f64`). The block's partials then take a shared-memory tree
//! (`s[t] += s[t + h]`, `h = 128 … 1`, a barrier per level), and thread 0
//! writes the block's partial to `out[%ctaid.x]`. The host sums the partials
//! in block order, so the result is the same run to run.
//!
//! The order of every add is the hand kernel's, so the partials are the same
//! bit for bit. The loop leaves its header for a block the header dominates,
//! so the exit edge carries no copies.

use super::elementwise::{f32_ptr, verified_ptx};
use crate::kernel_ir::{
    AddressSpace, CmpOp, ConstValue, KernelIR, KirBuilder, KirConst, KirEdge, KirOp, KirTerminator, KirType,
    SmemLayout, SmemRegion, VarId,
};

/// The block the kernel is launched with. The shared buffer holds one f64
/// partial per thread.
pub const SUM_SQ_BLOCK: u32 = 256;

/// The `.visible .entry` name. Pinned: the runtime launches by it.
pub const KERNEL_NAME: &str = "nsl_sum_sq_f64_acc_f32";

/// The parameter names, in launch order. Pinned: the hand module's.
pub const PARAM_NAMES: [&str; 3] = ["inp", "out", "n"];

fn var(b: &mut KirBuilder, ty: KirType) -> VarId {
    b.new_typed_var(ty)
}

fn konst(b: &mut KirBuilder, ty: KirType, value: ConstValue) -> VarId {
    let dst = var(b, ty.clone());
    b.emit(KirOp::Const(dst, KirConst { ty, value }));
    dst
}

fn op2(b: &mut KirBuilder, ty: KirType, op: fn(VarId, VarId, VarId) -> KirOp, x: VarId, y: VarId) -> VarId {
    let dst = var(b, ty);
    b.emit(op(dst, x, y));
    dst
}

fn cast(b: &mut KirBuilder, src: VarId, ty: KirType) -> VarId {
    let dst = var(b, ty.clone());
    b.emit(KirOp::Cast(dst, src, ty));
    dst
}

fn cmp(b: &mut KirBuilder, x: VarId, y: VarId, op: CmpOp) -> VarId {
    let dst = var(b, KirType::Bool);
    b.emit(KirOp::Cmp(dst, x, y, op));
    dst
}

fn load_at(b: &mut KirBuilder, elem: KirType, space: AddressSpace, base: VarId, i: VarId) -> VarId {
    let addr = var(b, KirType::Ptr(Box::new(elem.clone()), space));
    b.emit(KirOp::PtrOffset(addr, base, i));
    let v = var(b, elem);
    b.emit(KirOp::Load(v, addr, space));
    v
}

fn store_at(b: &mut KirBuilder, elem: KirType, space: AddressSpace, base: VarId, i: VarId, v: VarId) {
    let addr = var(b, KirType::Ptr(Box::new(elem), space));
    b.emit(KirOp::PtrOffset(addr, base, i));
    b.emit(KirOp::Store(addr, v, space));
}

/// ```text
/// entry: k = global id; s = %ntid.x · %nctaid.x; head(k, acc = 0.0)
/// head(k, acc): if k >= n { red }
/// body:  x = f64(inp[k]); acc = fma(x, x, acc); k += s
/// red:   ssq[tid] = acc; barrier
/// tree(h = 128): if h < 1 { done }
///        if tid < h { ssq[tid] += ssq[tid + h] }; barrier; h >>= 1
/// done:  if tid == 0 { out[%ctaid.x] = ssq[0] }
/// ```
pub fn build() -> KernelIR {
    use AddressSpace::{Global, Shared};
    use KirType::{F32, F64, U32, U64};
    let mut b = KirBuilder::new(KERNEL_NAME);
    let inp = b.add_param(PARAM_NAMES[0], f32_ptr(), Global);
    let out = b.add_param(PARAM_NAMES[1], KirType::Ptr(Box::new(F64), Global), Global);
    let n = b.add_param(PARAM_NAMES[2], U64, Global);
    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion { name: "ssq".to_string(), bytes: SUM_SQ_BLOCK * 8, align: 8, elem: F64 }],
        dynamic: false,
    });

    let entry = b.new_block();
    let head = b.new_block();
    let body = b.new_block();
    let red = b.new_block();
    let tree = b.new_block();
    let step = b.new_block();
    let add = b.new_block();
    let skip = b.new_block();
    let done = b.new_block();
    let write = b.new_block();
    let exit = b.new_block();
    let k = b.add_block_param(head, U64);
    let acc = b.add_block_param(head, F64);
    let half = b.add_block_param(tree, U32);

    b.set_block(entry);
    let g32 = var(&mut b, U32);
    b.emit(KirOp::GlobalId(g32, 0));
    let start = cast(&mut b, g32, U64);
    let ntid = var(&mut b, U32);
    b.emit(KirOp::BlockDim(ntid, 0));
    let nctaid = var(&mut b, U32);
    b.emit(KirOp::GridDim(nctaid, 0));
    let stride32 = op2(&mut b, U32, KirOp::Mul, ntid, nctaid);
    let stride = cast(&mut b, stride32, U64);
    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let sm = var(&mut b, KirType::Ptr(Box::new(F64), Shared));
    b.emit(KirOp::SharedRegion { dst: sm, region: 0 });
    let zero = konst(&mut b, F64, ConstValue::F64(0.0));
    b.terminate(KirTerminator::Branch(KirEdge::with(head, vec![start, zero])));

    b.set_block(head);
    let end = cmp(&mut b, k, n, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(end, KirEdge::to(red), KirEdge::to(body)));

    b.set_block(body);
    let x32 = load_at(&mut b, F32, Global, inp, k);
    let x = cast(&mut b, x32, F64);
    let acc_next = var(&mut b, F64);
    b.emit(KirOp::Fma(acc_next, x, x, acc));
    let k_next = op2(&mut b, U64, KirOp::Add, k, stride);
    b.terminate(KirTerminator::Branch(KirEdge::with(head, vec![k_next, acc_next])));

    b.set_block(red);
    store_at(&mut b, F64, Shared, sm, tid, acc);
    b.emit(KirOp::Barrier);
    let first = konst(&mut b, U32, ConstValue::U32(SUM_SQ_BLOCK / 2));
    b.terminate(KirTerminator::Branch(KirEdge::with(tree, vec![first])));

    b.set_block(tree);
    let one = konst(&mut b, U32, ConstValue::U32(1));
    let over = cmp(&mut b, half, one, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(over, KirEdge::to(done), KirEdge::to(step)));

    b.set_block(step);
    let idle = cmp(&mut b, tid, half, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(idle, KirEdge::to(skip), KirEdge::to(add)));

    b.set_block(add);
    let mine = load_at(&mut b, F64, Shared, sm, tid);
    let other = op2(&mut b, U32, KirOp::Add, tid, half);
    let theirs = load_at(&mut b, F64, Shared, sm, other);
    let both = op2(&mut b, F64, KirOp::AddRn, mine, theirs);
    store_at(&mut b, F64, Shared, sm, tid, both);
    b.terminate(KirTerminator::Branch(KirEdge::to(skip)));

    b.set_block(skip);
    b.emit(KirOp::Barrier);
    let next = op2(&mut b, U32, KirOp::Shr, half, one);
    b.terminate(KirTerminator::Branch(KirEdge::with(tree, vec![next])));

    b.set_block(done);
    let u_zero = konst(&mut b, U32, ConstValue::U32(0));
    let not_first = cmp(&mut b, tid, u_zero, CmpOp::Ne);
    b.terminate(KirTerminator::CondBranch(not_first, KirEdge::to(exit), KirEdge::to(write)));

    b.set_block(write);
    let total = var(&mut b, F64);
    b.emit(KirOp::Load(total, sm, Shared));
    let block = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(block, 0));
    store_at(&mut b, F64, Global, out, block, total);
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([SUM_SQ_BLOCK, 1, 1]);
    b.set_launch_bounds(SUM_SQ_BLOCK, None);
    b.finalize()
}

/// [`build`] lowered to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn ptx() -> Vec<u8> {
    verified_ptx(build())
}

/// Multi-tensor f64-accumulated sum-of-squares kernel entry name.
pub const MULTI_KERNEL_NAME: &str = "nsl_multi_sum_sq_f64_f32";
pub const MULTI_V4_KERNEL_NAME: &str = "nsl_multi_sum_sq_v4_f64_f32";

/// Device clip-scale kernel entry name (reduces `partials` and computes `clip_scale: f32`).
pub const CLIP_SCALE_KERNEL_NAME: &str = "nsl_clip_scale_from_partials_f64";

/// `nsl_multi_sum_sq_f64_f32(ptrs, lens, n_tensors, out)`:
/// single-grid deterministic f64 sum-of-squares across all `n_tensors` f32
/// gradient buffers into `out[blockIdx.x]` (`SUM_SQ_BLOCK * 8` bytes SMEM).
pub fn build_multi() -> KernelIR {
    use AddressSpace::{Global, Shared};
    use KirType::{F32, F64, U32, U64};
    let mut b = KirBuilder::new(MULTI_KERNEL_NAME);
    let ptr_table_ty = KirType::Ptr(Box::new(f32_ptr()), Global);
    let u64_ptr_ty = KirType::Ptr(Box::new(U64), Global);
    let f64_ptr_ty = KirType::Ptr(Box::new(F64), Global);
    let ptrs = b.add_param("ptrs", ptr_table_ty, Global);
    let lens = b.add_param("lens", u64_ptr_ty, Global);
    let n_tensors = b.add_param("n_tensors", U64, Global);
    let out = b.add_param("out", f64_ptr_ty, Global);
    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "ssq".to_string(),
            bytes: SUM_SQ_BLOCK * 8,
            align: 8,
            elem: F64,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let t_head = b.new_block();
    let t_body = b.new_block();
    let k_head = b.new_block();
    let k_body = b.new_block();
    let k_done = b.new_block();
    let red = b.new_block();
    let tree = b.new_block();
    let step = b.new_block();
    let add = b.new_block();
    let skip = b.new_block();
    let done = b.new_block();
    let write = b.new_block();
    let exit = b.new_block();

    let t_idx = b.add_block_param(t_head, U64);
    let t_acc = b.add_block_param(t_head, F64);
    let k = b.add_block_param(k_head, U64);
    let k_acc = b.add_block_param(k_head, F64);
    let half = b.add_block_param(tree, U32);

    b.set_block(entry);
    let g32 = var(&mut b, U32);
    b.emit(KirOp::GlobalId(g32, 0));
    let start = cast(&mut b, g32, U64);
    let ntid = var(&mut b, U32);
    b.emit(KirOp::BlockDim(ntid, 0));
    let nctaid = var(&mut b, U32);
    b.emit(KirOp::GridDim(nctaid, 0));
    let stride32 = op2(&mut b, U32, KirOp::Mul, ntid, nctaid);
    let stride = cast(&mut b, stride32, U64);
    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let sm = var(&mut b, KirType::Ptr(Box::new(F64), Shared));
    b.emit(KirOp::SharedRegion { dst: sm, region: 0 });
    let zero_u64 = konst(&mut b, U64, ConstValue::U64(0));
    let zero_f64 = konst(&mut b, F64, ConstValue::F64(0.0));
    b.terminate(KirTerminator::Branch(KirEdge::with(
        t_head,
        vec![zero_u64, zero_f64],
    )));

    b.set_block(t_head);
    let t_end = cmp(&mut b, t_idx, n_tensors, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(
        t_end,
        KirEdge::to(red),
        KirEdge::to(t_body),
    ));

    b.set_block(t_body);
    let inp_ptr_addr = var(&mut b, KirType::Ptr(Box::new(f32_ptr()), Global));
    b.emit(KirOp::PtrOffset(inp_ptr_addr, ptrs, t_idx));
    let inp = var(&mut b, f32_ptr());
    b.emit(KirOp::Load(inp, inp_ptr_addr, Global));
    let n = load_at(&mut b, U64, Global, lens, t_idx);
    b.terminate(KirTerminator::Branch(KirEdge::with(
        k_head,
        vec![start, t_acc],
    )));

    b.set_block(k_head);
    let k_end = cmp(&mut b, k, n, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(
        k_end,
        KirEdge::to(k_done),
        KirEdge::to(k_body),
    ));

    b.set_block(k_body);
    let x32 = load_at(&mut b, F32, Global, inp, k);
    let x = cast(&mut b, x32, F64);
    let acc_next = var(&mut b, F64);
    b.emit(KirOp::Fma(acc_next, x, x, k_acc));
    let k_next = op2(&mut b, U64, KirOp::Add, k, stride);
    b.terminate(KirTerminator::Branch(KirEdge::with(
        k_head,
        vec![k_next, acc_next],
    )));

    b.set_block(k_done);
    let one_u64 = konst(&mut b, U64, ConstValue::U64(1));
    let t_next = op2(&mut b, U64, KirOp::Add, t_idx, one_u64);
    b.terminate(KirTerminator::Branch(KirEdge::with(
        t_head,
        vec![t_next, k_acc],
    )));

    b.set_block(red);
    store_at(&mut b, F64, Shared, sm, tid, t_acc);
    b.emit(KirOp::Barrier);
    let first = konst(&mut b, U32, ConstValue::U32(SUM_SQ_BLOCK / 2));
    b.terminate(KirTerminator::Branch(KirEdge::with(tree, vec![first])));

    b.set_block(tree);
    let one = konst(&mut b, U32, ConstValue::U32(1));
    let over = cmp(&mut b, half, one, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(
        over,
        KirEdge::to(done),
        KirEdge::to(step),
    ));

    b.set_block(step);
    let idle = cmp(&mut b, tid, half, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(
        idle,
        KirEdge::to(skip),
        KirEdge::to(add),
    ));

    b.set_block(add);
    let mine = load_at(&mut b, F64, Shared, sm, tid);
    let other = op2(&mut b, U32, KirOp::Add, tid, half);
    let theirs = load_at(&mut b, F64, Shared, sm, other);
    let both = op2(&mut b, F64, KirOp::AddRn, mine, theirs);
    store_at(&mut b, F64, Shared, sm, tid, both);
    b.terminate(KirTerminator::Branch(KirEdge::to(skip)));

    b.set_block(skip);
    b.emit(KirOp::Barrier);
    let next = op2(&mut b, U32, KirOp::Shr, half, one);
    b.terminate(KirTerminator::Branch(KirEdge::with(tree, vec![next])));

    b.set_block(done);
    let u_zero = konst(&mut b, U32, ConstValue::U32(0));
    let not_first = cmp(&mut b, tid, u_zero, CmpOp::Ne);
    b.terminate(KirTerminator::CondBranch(
        not_first,
        KirEdge::to(exit),
        KirEdge::to(write),
    ));

    b.set_block(write);
    let total = var(&mut b, F64);
    b.emit(KirOp::Load(total, sm, Shared));
    let block = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(block, 0));
    store_at(&mut b, F64, Global, out, block, total);
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([SUM_SQ_BLOCK, 1, 1]);
    b.set_launch_bounds(SUM_SQ_BLOCK, None);
    b.finalize()
}

pub fn multi_ptx() -> Vec<u8> {
    verified_ptx(build_multi())
}

/// 128-bit `v4.f32` vectorized [`build_multi`] for 16-byte-aligned `ptrs`.
pub fn build_multi_v4() -> KernelIR {
    use AddressSpace::{Global, Shared};
    use KirType::{F32, F64, U32, U64};
    let mut b = KirBuilder::new(MULTI_V4_KERNEL_NAME);
    let u64_ptr_ty = KirType::Ptr(Box::new(U64), Global);
    let ptr_tab_ty = KirType::Ptr(Box::new(f32_ptr()), Global);
    let ptrs = b.add_param("ptrs", ptr_tab_ty, Global);
    let lens = b.add_param("lens", u64_ptr_ty, Global);
    let n_tensors = b.add_param("n_tensors", U64, Global);
    let out = b.add_param("out", KirType::Ptr(Box::new(F64), Global), Global);
    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "ssq".to_string(),
            bytes: SUM_SQ_BLOCK * 8,
            align: 8,
            elem: F64,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let t_head = b.new_block();
    let t_body = b.new_block();
    let v_head = b.new_block();
    let v_body = b.new_block();
    let s_head = b.new_block();
    let s_body = b.new_block();
    let k_done = b.new_block();
    let red = b.new_block();
    let tree = b.new_block();
    let step = b.new_block();
    let add = b.new_block();
    let skip = b.new_block();
    let done = b.new_block();
    let write = b.new_block();
    let exit = b.new_block();

    let t_idx = b.add_block_param(t_head, U64);
    let t_acc = b.add_block_param(t_head, F64);
    let kv = b.add_block_param(v_head, U64);
    let v_acc = b.add_block_param(v_head, F64);
    let ks = b.add_block_param(s_head, U64);
    let s_acc = b.add_block_param(s_head, F64);
    let half = b.add_block_param(tree, U32);

    b.set_block(entry);
    let g32 = var(&mut b, U32);
    b.emit(KirOp::GlobalId(g32, 0));
    let start = cast(&mut b, g32, U64);
    let c2 = konst(&mut b, U32, ConstValue::U32(2));
    let start4 = op2(&mut b, U64, KirOp::Shl, start, c2);
    let ntid = var(&mut b, U32);
    b.emit(KirOp::BlockDim(ntid, 0));
    let nctaid = var(&mut b, U32);
    b.emit(KirOp::GridDim(nctaid, 0));
    let stride32 = op2(&mut b, U32, KirOp::Mul, ntid, nctaid);
    let stride = cast(&mut b, stride32, U64);
    let stride4 = op2(&mut b, U64, KirOp::Shl, stride, c2);
    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let sm = var(&mut b, KirType::Ptr(Box::new(F64), Shared));
    b.emit(KirOp::SharedRegion { dst: sm, region: 0 });
    let zero_u64 = konst(&mut b, U64, ConstValue::U64(0));
    let zero_f64 = konst(&mut b, F64, ConstValue::F64(0.0));
    let mask_not3 = konst(&mut b, U64, ConstValue::U64(!3u64));
    b.terminate(KirTerminator::Branch(KirEdge::with(
        t_head,
        vec![zero_u64, zero_f64],
    )));

    b.set_block(t_head);
    let t_end = cmp(&mut b, t_idx, n_tensors, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(
        t_end,
        KirEdge::to(red),
        KirEdge::to(t_body),
    ));

    b.set_block(t_body);
    let inp_ptr_addr = var(&mut b, KirType::Ptr(Box::new(f32_ptr()), Global));
    b.emit(KirOp::PtrOffset(inp_ptr_addr, ptrs, t_idx));
    let inp = var(&mut b, f32_ptr());
    b.emit(KirOp::Load(inp, inp_ptr_addr, Global));
    let n = load_at(&mut b, U64, Global, lens, t_idx);
    let n_vec = op2(&mut b, U64, KirOp::And, n, mask_not3);
    b.terminate(KirTerminator::Branch(KirEdge::with(
        v_head,
        vec![start4, t_acc],
    )));

    b.set_block(v_head);
    let v_end = cmp(&mut b, kv, n_vec, CmpOp::Ge);
    let s_start = op2(&mut b, U64, KirOp::Add, n_vec, start);
    b.terminate(KirTerminator::CondBranch(
        v_end,
        KirEdge::with(s_head, vec![s_start, v_acc]),
        KirEdge::to(v_body),
    ));

    b.set_block(v_body);
    let vaddr = var(&mut b, f32_ptr());
    b.emit(KirOp::PtrOffset(vaddr, inp, kv));
    let xs: Vec<VarId> = (0..4).map(|_| var(&mut b, F32)).collect();
    b.emit(KirOp::LoadVec {
        dsts: xs.clone(),
        ptr: vaddr,
        space: Global,
    });
    let q0 = op2(&mut b, F32, KirOp::MulRn, xs[0], xs[0]);
    let mut q_f32 = q0;
    for &x32 in &xs[1..] {
        let next_q = var(&mut b, F32);
        b.emit(KirOp::Fma(next_q, x32, x32, q_f32));
        q_f32 = next_q;
    }
    let q64 = cast(&mut b, q_f32, F64);
    let acc_cur = op2(&mut b, F64, KirOp::AddRn, v_acc, q64);
    let kv_next = op2(&mut b, U64, KirOp::Add, kv, stride4);
    b.terminate(KirTerminator::Branch(KirEdge::with(
        v_head,
        vec![kv_next, acc_cur],
    )));

    b.set_block(s_head);
    let s_end = cmp(&mut b, ks, n, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(
        s_end,
        KirEdge::to(k_done),
        KirEdge::to(s_body),
    ));

    b.set_block(s_body);
    let x32 = load_at(&mut b, F32, Global, inp, ks);
    let x = cast(&mut b, x32, F64);
    let s_next_acc = var(&mut b, F64);
    b.emit(KirOp::Fma(s_next_acc, x, x, s_acc));
    let ks_next = op2(&mut b, U64, KirOp::Add, ks, stride);
    b.terminate(KirTerminator::Branch(KirEdge::with(
        s_head,
        vec![ks_next, s_next_acc],
    )));

    b.set_block(k_done);
    let one_u64 = konst(&mut b, U64, ConstValue::U64(1));
    let t_next = op2(&mut b, U64, KirOp::Add, t_idx, one_u64);
    b.terminate(KirTerminator::Branch(KirEdge::with(
        t_head,
        vec![t_next, s_acc],
    )));

    b.set_block(red);
    store_at(&mut b, F64, Shared, sm, tid, t_acc);
    b.emit(KirOp::Barrier);
    let first = konst(&mut b, U32, ConstValue::U32(SUM_SQ_BLOCK / 2));
    b.terminate(KirTerminator::Branch(KirEdge::with(tree, vec![first])));

    b.set_block(tree);
    let one = konst(&mut b, U32, ConstValue::U32(1));
    let over = cmp(&mut b, half, one, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(
        over,
        KirEdge::to(done),
        KirEdge::to(step),
    ));

    b.set_block(step);
    let idle = cmp(&mut b, tid, half, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(
        idle,
        KirEdge::to(skip),
        KirEdge::to(add),
    ));

    b.set_block(add);
    let mine = load_at(&mut b, F64, Shared, sm, tid);
    let other = op2(&mut b, U32, KirOp::Add, tid, half);
    let theirs = load_at(&mut b, F64, Shared, sm, other);
    let both = op2(&mut b, F64, KirOp::AddRn, mine, theirs);
    store_at(&mut b, F64, Shared, sm, tid, both);
    b.terminate(KirTerminator::Branch(KirEdge::to(skip)));

    b.set_block(skip);
    b.emit(KirOp::Barrier);
    let next = op2(&mut b, U32, KirOp::Shr, half, one);
    b.terminate(KirTerminator::Branch(KirEdge::with(tree, vec![next])));

    b.set_block(done);
    let u_zero = konst(&mut b, U32, ConstValue::U32(0));
    let not_first = cmp(&mut b, tid, u_zero, CmpOp::Ne);
    b.terminate(KirTerminator::CondBranch(
        not_first,
        KirEdge::to(exit),
        KirEdge::to(write),
    ));

    b.set_block(write);
    let total = var(&mut b, F64);
    b.emit(KirOp::Load(total, sm, Shared));
    let block = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(block, 0));
    store_at(&mut b, F64, Global, out, block, total);
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([SUM_SQ_BLOCK, 1, 1]);
    b.set_launch_bounds(SUM_SQ_BLOCK, None);
    b.finalize()
}

pub fn multi_v4_ptx() -> Vec<u8> {
    verified_ptx(build_multi_v4())
}

/// `nsl_clip_scale_from_partials_f64(partials, n_partials, max_norm, out_scale)`:
/// 1-block deterministic reduction of `partials[0..n_partials]` in `f64`,
/// storing `f32(min(1.0, max_norm / (sqrt(total_sq) + 1e-6)))` to `*out_scale`.
pub fn build_clip_scale() -> KernelIR {
    use AddressSpace::{Global, Shared};
    use KirType::{F32, F64, U32, U64};
    let mut b = KirBuilder::new(CLIP_SCALE_KERNEL_NAME);
    let partials = b.add_param("partials", KirType::Ptr(Box::new(F64), Global), Global);
    let n_partials = b.add_param("n_partials", U64, Global);
    let max_norm = b.add_param("max_norm", F64, Global);
    let out_scale = b.add_param("out_scale", f32_ptr(), Global);
    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "ssq".to_string(),
            bytes: SUM_SQ_BLOCK * 8,
            align: 8,
            elem: F64,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let head = b.new_block();
    let body = b.new_block();
    let red = b.new_block();
    let tree = b.new_block();
    let step = b.new_block();
    let add = b.new_block();
    let skip = b.new_block();
    let done = b.new_block();
    let write = b.new_block();
    let exit = b.new_block();

    let k = b.add_block_param(head, U64);
    let acc = b.add_block_param(head, F64);
    let half = b.add_block_param(tree, U32);

    b.set_block(entry);
    let tid = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid, 0));
    let k0 = cast(&mut b, tid, U64);
    let stride = konst(&mut b, U64, ConstValue::U64(u64::from(SUM_SQ_BLOCK)));
    let sm = var(&mut b, KirType::Ptr(Box::new(F64), Shared));
    b.emit(KirOp::SharedRegion { dst: sm, region: 0 });
    let zero_f64 = konst(&mut b, F64, ConstValue::F64(0.0));
    b.terminate(KirTerminator::Branch(KirEdge::with(head, vec![k0, zero_f64])));

    b.set_block(head);
    let end = cmp(&mut b, k, n_partials, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(
        end,
        KirEdge::to(red),
        KirEdge::to(body),
    ));

    b.set_block(body);
    let pv = load_at(&mut b, F64, Global, partials, k);
    let acc_next = op2(&mut b, F64, KirOp::AddRn, acc, pv);
    let k_next = op2(&mut b, U64, KirOp::Add, k, stride);
    b.terminate(KirTerminator::Branch(KirEdge::with(
        head,
        vec![k_next, acc_next],
    )));

    b.set_block(red);
    store_at(&mut b, F64, Shared, sm, tid, acc);
    b.emit(KirOp::Barrier);
    let first = konst(&mut b, U32, ConstValue::U32(SUM_SQ_BLOCK / 2));
    b.terminate(KirTerminator::Branch(KirEdge::with(tree, vec![first])));

    b.set_block(tree);
    let one = konst(&mut b, U32, ConstValue::U32(1));
    let over = cmp(&mut b, half, one, CmpOp::Lt);
    b.terminate(KirTerminator::CondBranch(
        over,
        KirEdge::to(done),
        KirEdge::to(step),
    ));

    b.set_block(step);
    let idle = cmp(&mut b, tid, half, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(
        idle,
        KirEdge::to(skip),
        KirEdge::to(add),
    ));

    b.set_block(add);
    let mine = load_at(&mut b, F64, Shared, sm, tid);
    let other = op2(&mut b, U32, KirOp::Add, tid, half);
    let theirs = load_at(&mut b, F64, Shared, sm, other);
    let both = op2(&mut b, F64, KirOp::AddRn, mine, theirs);
    store_at(&mut b, F64, Shared, sm, tid, both);
    b.terminate(KirTerminator::Branch(KirEdge::to(skip)));

    b.set_block(skip);
    b.emit(KirOp::Barrier);
    let next = op2(&mut b, U32, KirOp::Shr, half, one);
    b.terminate(KirTerminator::Branch(KirEdge::with(tree, vec![next])));

    b.set_block(done);
    let u_zero = konst(&mut b, U32, ConstValue::U32(0));
    let not_first = cmp(&mut b, tid, u_zero, CmpOp::Ne);
    b.terminate(KirTerminator::CondBranch(
        not_first,
        KirEdge::to(exit),
        KirEdge::to(write),
    ));

    b.set_block(write);
    let total = var(&mut b, F64);
    b.emit(KirOp::Load(total, sm, Shared));
    let norm = var(&mut b, F64);
    b.emit(KirOp::Sqrt(norm, total));
    let eps = konst(&mut b, F64, ConstValue::F64(1e-6));
    let denom = op2(&mut b, F64, KirOp::AddRn, norm, eps);
    let raw_scale = op2(&mut b, F64, KirOp::Div, max_norm, denom);
    let one_f64 = konst(&mut b, F64, ConstValue::F64(1.0));
    let zero_norm = konst(&mut b, F64, ConstValue::F64(0.0));
    let pos_norm = cmp(&mut b, norm, zero_norm, CmpOp::Gt);
    let below_one = cmp(&mut b, raw_scale, one_f64, CmpOp::Lt);
    let clipped = var(&mut b, F64);
    b.emit(KirOp::Select(clipped, below_one, raw_scale, one_f64));
    let scale64 = var(&mut b, F64);
    b.emit(KirOp::Select(scale64, pos_norm, clipped, one_f64));
    let scale32 = cast(&mut b, scale64, F32);
    b.emit(KirOp::Store(out_scale, scale32, Global));
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([SUM_SQ_BLOCK, 1, 1]);
    b.set_launch_bounds(SUM_SQ_BLOCK, None);
    b.finalize()
}

pub fn clip_scale_ptx() -> Vec<u8> {
    verified_ptx(build_clip_scale())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text() -> String {
        String::from_utf8(ptx()).expect("ASCII")
    }

    #[test]
    fn the_kernel_verifies_and_keeps_its_entry_and_parameters() {
        let p = text();
        assert!(p.ends_with('\0'));
        assert!(p.contains(&format!(".visible .entry {KERNEL_NAME}(")), "{p}");
        for name in PARAM_NAMES {
            assert!(p.contains(&format!("[param_{name}]")), "{name}\n{p}");
        }
        assert!(p.contains(".shared .align 8 .b8 shared_mem[2048]"), "{p}");
    }

    /// The square-accumulate is one f64 `fma`, the tree adds in f64, and the
    /// stride comes from the grid.
    #[test]
    fn the_accumulation_is_f64() {
        let p = text();
        assert_eq!(p.matches("cvt.f64.f32").count(), 1, "{p}");
        assert_eq!(p.matches("fma.rn.f64").count(), 1, "{p}");
        assert_eq!(p.matches("add.rn.f64").count(), 1, "{p}");
        assert_eq!(p.matches("st.global.f64").count(), 1, "{p}");
        assert_eq!(p.matches("bar.sync 0;").count(), 2, "{p}");
        assert!(p.contains("%nctaid.x") && p.contains("%ntid.x"), "{p}");
        assert!(!p.contains("fma.rn.f32") && !p.contains("add.rn.f32"), "{p}");
    }

    #[test]
    fn no_conditional_edge_carries_copies() {
        let p = text();
        assert!(!p.contains("_t:") && !p.contains("_f:") && !p.contains("_else"), "{p}");
        let v4 = String::from_utf8(multi_v4_ptx()).expect("ASCII");
        assert!(v4.contains(MULTI_V4_KERNEL_NAME) && v4.contains("ld.global.v4.f32"));
    }
}
