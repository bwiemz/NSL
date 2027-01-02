// crates/nsl-kir/src/kernels/lce_rows.rs
//! The row-chunked fused linear cross-entropy's softmax kernel: the loss of a
//! chunk of token rows AND the gradient of their logits, in one pass over
//! logits the runtime computed for the whole vocabulary of those rows.
//!
//! `nsl_lce_rows_grad_{f32,bf16}(logits, targets, loss, rows, cols, scale)`
//! runs one block of [`LCE_ROWS_BLOCK`] threads per row (`%ctaid.x`; a block
//! at or past `rows` does nothing). With `z_j = logits[row, j]` widened to f32
//! (the `bf16` instantiation stores the logits bf16) and `t = targets[row]`
//! (an `s64`; a negative target is the ignore index):
//!
//! 1. each thread folds `max` over `j = tid, tid + 256, …` from `-inf`; thread
//!    0 folds `sdata[1 .. 256]` into its own in order and publishes the row
//!    max `m` in `sdata[0]`;
//! 2. each thread sums `ex2((z_j - m) · log2 e)` from `+0`; thread 0 folds the
//!    partials in order into `s`, takes `lse = fma(lg2(s), ln 2, m)` (as
//!    `nsl_lce_finalize_f32` does), stores `loss[row] = t < 0 ? 0 : lse -
//!    z_t` (reading `z_t` before any thread writes the row) and publishes
//!    `lse` in `sdata[0]`;
//! 3. each thread overwrites its columns in place with the gradient of the
//!    row's loss times `scale`:
//!
//!    ```text
//!    dl_j = t < 0 ? 0 : (ex2((z_j - lse) · log2 e) - [j == t]) · scale
//!    ```
//!
//!    rounded once to the logits' storage (`cvt.rn.bf16.f32` for bf16).
//!
//! The arithmetic is the GEMM-chunked path's (`lce_chunk`, `lce_finalize`)
//! restated over a whole row: the same `ex2.approx` / `lg2.approx` family, the
//! same explicitly rounded add, subtract and multiply, thread 0's folds in
//! thread order. What differs is that the row's max and sum come from the
//! whole row at once instead of an online fold over vocabulary chunks, so the
//! LSE is not bit-identical to that path's.

use super::elementwise::{f32_ptr, verified_ptx};
use super::lce_chunk::{
    LCE_CHUNK_BLOCK, cast, cmp, column_loop, exp_shifted, konst, load_at, op2, store_at,
    thread0_fold, var,
};
use super::storage::{Storage, load_as_f32, store_from_f32};
use crate::kernel_ir::{
    AddressSpace, BlockId, CmpOp, ConstValue, KernelIR, KirBuilder, KirEdge, KirOp, KirTerminator,
    KirType, MmaOperandTy, ShuffleMode, SmemLayout, SmemRegion, VarId,
};

/// The block the kernel is launched with. Its column loops stride by it and
/// thread 0's folds run to it (the `lce_chunk` helpers it reuses).
pub const LCE_ROWS_BLOCK: u32 = LCE_CHUNK_BLOCK;

/// `ln 2` as `nsl_lce_finalize_f32` spells it (`0f3F317218`).
pub const LN_2: f32 = f32::from_bits(0x3F31_7218);

/// The parameter names, in launch order. Pinned: the runtime launches by
/// position.
pub const PARAM_NAMES: [&str; 6] = ["logits", "targets", "loss", "rows", "cols", "scale"];

/// The `.visible .entry` name of the instantiation whose logits are stored
/// `s`. Pinned: the runtime launches by it.
pub fn kernel_name(s: Storage) -> &'static str {
    match s {
        Storage::F32 => "nsl_lce_rows_grad_f32",
        Storage::Bf16 => "nsl_lce_rows_grad_bf16",
    }
}

/// Fast vectorized (`128-bit v4.u32` load/store + warp-butterfly reduction)
/// BF16 row-chunked softmax-CE gradient kernel (`cols % 8 == 0 && logits % 16 == 0`).
pub const FAST_BF16_KERNEL_NAME: &str = "nsl_lce_rows_grad_bf16_fast";

/// Thread 0 runs `first`; every thread then meets at a barrier in the block
/// this returns (current on return). `first` must leave the builder in a
/// block it has not terminated.
fn thread0_section(b: &mut KirBuilder, tid32: VarId, first: impl FnOnce(&mut KirBuilder)) {
    use KirType::U32;
    let first_block = b.new_block();
    let wait = b.new_block();
    let zero32 = konst(b, U32, ConstValue::U32(0));
    let not_first = cmp(b, tid32, zero32, CmpOp::Ne);
    b.terminate(KirTerminator::CondBranch(
        not_first,
        KirEdge::to(wait),
        KirEdge::to(first_block),
    ));

    b.set_block(first_block);
    first(b);
    b.terminate(KirTerminator::Branch(KirEdge::to(wait)));

    b.set_block(wait);
    b.emit(KirOp::Barrier);
}

/// ```text
/// entry:  row = %ctaid.x; if row >= rows { exit }
/// setup:  lr = logits + row·cols; t = targets[row]; valid = t >= 0
/// pass 1: m = max over z(k); sdata[tid] = m; bar
///         tid 0: sdata[0] = fold max sdata[1..256] (onto m); bar; mn = sdata[0]
/// pass 2: s = Σ ex2((z(k) - mn) · log2 e); bar; sdata[tid] = s; bar
///         tid 0: s = fold add sdata[1..256]; lse = fma(lg2(s), ln 2, mn)
///                loss[row] = valid ? lse - z(t) : 0; sdata[0] = lse
///         bar; lse = sdata[0]
/// pass 3: z(k) = valid ? (e = ex2((z(k) - lse) · log2 e); (k != t ? e : e - 1) · scale) : 0
/// ```
fn build(s: Storage) -> KernelIR {
    use AddressSpace::{Global, Shared};
    use KirType::{F32, I64, U32, U64};
    let mut b = KirBuilder::new(kernel_name(s));
    let logits = b.add_param(PARAM_NAMES[0], s.ptr(), Global);
    let targets = b.add_param(PARAM_NAMES[1], KirType::Ptr(Box::new(I64), Global), Global);
    let loss = b.add_param(PARAM_NAMES[2], f32_ptr(), Global);
    let rows = b.add_param(PARAM_NAMES[3], U64, Global);
    let cols = b.add_param(PARAM_NAMES[4], U64, Global);
    let scale = b.add_param(PARAM_NAMES[5], F32, Global);
    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "sdata".to_string(),
            bytes: LCE_ROWS_BLOCK * 4,
            align: 4,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let setup = b.new_block();
    let exit: BlockId = b.new_block();

    b.set_block(entry);
    let row32 = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(row32, 0));
    let row = cast(&mut b, row32, U64);
    let past = cmp(&mut b, row, rows, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(
        past,
        KirEdge::to(exit),
        KirEdge::to(setup),
    ));

    b.set_block(setup);
    let tid32 = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid32, 0));
    let tid = cast(&mut b, tid32, U64);
    let base = op2(&mut b, U64, KirOp::Mul, row, cols);
    let logits_row = var(&mut b, s.ptr());
    b.emit(KirOp::PtrOffset(logits_row, logits, base));
    let sdata = var(&mut b, KirType::Ptr(Box::new(F32), Shared));
    b.emit(KirOp::SharedRegion {
        dst: sdata,
        region: 0,
    });
    let t = load_at(&mut b, I64, Global, targets, row);
    let zero64 = konst(&mut b, I64, ConstValue::I64(0));
    let valid = cmp(&mut b, t, zero64, CmpOp::Ge);
    let neg_inf = konst(&mut b, F32, ConstValue::F32(f32::NEG_INFINITY));

    // Pass 1: the row max.
    let m = column_loop(&mut b, tid, cols, neg_inf, |b, k, acc| {
        let z = load_as_f32(b, logits_row, k, s);
        op2(b, F32, KirOp::Max, acc, z)
    });
    store_at(&mut b, Shared, sdata, tid32, m);
    b.emit(KirOp::Barrier);
    thread0_section(&mut b, tid32, |b| {
        let row_max = thread0_fold(b, sdata, m, KirOp::Max);
        b.emit(KirOp::Store(sdata, row_max, Shared));
    });
    let mn = var(&mut b, F32);
    b.emit(KirOp::Load(mn, sdata, Shared));

    // Pass 2: the sum of the exponentials, the LSE and the row's loss.
    let zero = konst(&mut b, F32, ConstValue::F32(0.0));
    let partial = column_loop(&mut b, tid, cols, zero, |b, k, acc| {
        let z = load_as_f32(b, logits_row, k, s);
        let e = exp_shifted(b, z, mn);
        op2(b, F32, KirOp::AddRn, acc, e)
    });
    // No thread may still read `sdata[0]` (the max) when the partials land.
    b.emit(KirOp::Barrier);
    store_at(&mut b, Shared, sdata, tid32, partial);
    b.emit(KirOp::Barrier);
    thread0_section(&mut b, tid32, |b| {
        let sum = thread0_fold(b, sdata, partial, KirOp::AddRn);
        let l2 = var(b, F32);
        b.emit(KirOp::Log2(l2, sum));
        let ln2 = konst(b, F32, ConstValue::F32(LN_2));
        let lse = var(b, F32);
        b.emit(KirOp::Fma(lse, l2, ln2, mn));
        // The target's logit, read before pass 3 overwrites the row.
        let with_target = b.new_block();
        let ignored = b.new_block();
        let store = b.new_block();
        let row_loss = b.add_block_param(store, F32);
        b.terminate(KirTerminator::CondBranch(
            valid,
            KirEdge::to(with_target),
            KirEdge::to(ignored),
        ));

        b.set_block(with_target);
        let tj = cast(b, t, U64);
        let zt = load_as_f32(b, logits_row, tj, s);
        let d = op2(b, F32, KirOp::SubRn, lse, zt);
        b.terminate(KirTerminator::Branch(KirEdge::with(store, vec![d])));

        b.set_block(ignored);
        let none = konst(b, F32, ConstValue::F32(0.0));
        b.terminate(KirTerminator::Branch(KirEdge::with(store, vec![none])));

        b.set_block(store);
        store_at(b, Global, loss, row, row_loss);
        b.emit(KirOp::Store(sdata, lse, Shared));
    });
    let lse = var(&mut b, F32);
    b.emit(KirOp::Load(lse, sdata, Shared));

    // Pass 3: the gradient, in place. The loop carries a value it does not
    // use (the helper's shape); every thread writes only its own columns.
    let _ = column_loop(&mut b, tid, cols, zero, |b, k, acc| {
        let z = load_as_f32(b, logits_row, k, s);
        let p = exp_shifted(b, z, lse);
        let ks = cast(b, k, I64);
        let other = cmp(b, t, ks, CmpOp::Ne);
        let one = konst(b, F32, ConstValue::F32(1.0));
        let hit = op2(b, F32, KirOp::SubRn, p, one);
        let g = var(b, F32);
        b.emit(KirOp::Select(g, other, p, hit));
        let scaled = op2(b, F32, KirOp::MulRn, g, scale);
        let none = konst(b, F32, ConstValue::F32(0.0));
        let dl = var(b, F32);
        b.emit(KirOp::Select(dl, valid, scaled, none));
        store_from_f32(b, logits_row, k, dl, s);
        acc
    });
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([LCE_ROWS_BLOCK, 1, 1]);
    b.set_launch_bounds(LCE_ROWS_BLOCK, None);
    b.finalize()
}

/// The kernel whose logits are stored `s`, as KIR.
pub fn build_for(s: Storage) -> KernelIR {
    build(s)
}

/// [`build_for`] lowered to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn ptx(s: Storage) -> Vec<u8> {
    verified_ptx(build(s))
}

fn bf16_word_to_pair_f32(b: &mut KirBuilder, w: VarId, mask_hi: VarId, c16: VarId) -> [VarId; 2] {
    let lo_bits = op2(b, KirType::U32, KirOp::Shl, w, c16);
    let hi_bits = op2(b, KirType::U32, KirOp::And, w, mask_hi);
    let lo = var(b, KirType::F32);
    b.emit(KirOp::Bitcast(lo, lo_bits));
    let hi = var(b, KirType::F32);
    b.emit(KirOp::Bitcast(hi, hi_bits));
    [lo, hi]
}

fn oct_loop(
    b: &mut KirBuilder,
    tid: VarId,
    row_octs: VarId,
    init: VarId,
    body_fn: impl FnOnce(&mut KirBuilder, VarId, VarId) -> VarId,
) -> VarId {
    use KirType::U64;
    let head = b.new_block();
    let body = b.new_block();
    let exit = b.new_block();
    let ko = b.add_block_param(head, U64);
    let acc = b.add_block_param(head, KirType::F32);
    b.terminate(KirTerminator::Branch(KirEdge::with(head, vec![tid, init])));

    b.set_block(head);
    let done = cmp(b, ko, row_octs, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(done, KirEdge::to(exit), KirEdge::to(body)));

    b.set_block(body);
    let next_acc = body_fn(b, ko, acc);
    let stride = konst(b, U64, ConstValue::U64(LCE_ROWS_BLOCK as u64));
    let next_ko = op2(b, U64, KirOp::Add, ko, stride);
    b.terminate(KirTerminator::Branch(KirEdge::with(head, vec![next_ko, next_acc])));

    b.set_block(exit);
    acc
}

fn warp_reduce_store(
    b: &mut KirBuilder,
    tid32: VarId,
    swarp: VarId,
    val: VarId,
    op: fn(VarId, VarId, VarId) -> KirOp,
) -> VarId {
    use AddressSpace::Shared;
    use KirType::{F32, U32};
    let mut m = val;
    for d in [16u32, 8, 4, 2, 1] {
        let lane = konst(b, U32, ConstValue::U32(d));
        let other = var(b, F32);
        b.emit(KirOp::WarpShuffle {
            dst: other,
            val: m,
            lane,
            mode: ShuffleMode::Xor,
            width: 32,
        });
        m = op2(b, F32, op, m, other);
    }
    let lane_mask = konst(b, U32, ConstValue::U32(31));
    let lane_id = op2(b, U32, KirOp::And, tid32, lane_mask);
    let zero_u = konst(b, U32, ConstValue::U32(0));
    let is_lane0 = cmp(b, lane_id, zero_u, CmpOp::Eq);
    let put = b.new_block();
    let sync = b.new_block();
    b.terminate(KirTerminator::CondBranch(is_lane0, KirEdge::to(put), KirEdge::to(sync)));

    b.set_block(put);
    let c5 = konst(b, U32, ConstValue::U32(5));
    let warp_id = op2(b, U32, KirOp::Shr, tid32, c5);
    store_at(b, Shared, swarp, warp_id, m);
    b.terminate(KirTerminator::Branch(KirEdge::to(sync)));

    b.set_block(sync);
    b.emit(KirOp::Barrier);
    m
}

fn fold_8_shared(b: &mut KirBuilder, swarp: VarId, op: fn(VarId, VarId, VarId) -> KirOp) -> VarId {
    use AddressSpace::Shared;
    use KirType::{F32, U32};
    let zero_idx = konst(b, U32, ConstValue::U32(0));
    let mut acc = load_at(b, F32, Shared, swarp, zero_idx);
    for w in 1..8u32 {
        let idx = konst(b, U32, ConstValue::U32(w));
        let v = load_at(b, F32, Shared, swarp, idx);
        acc = op2(b, F32, op, acc, v);
    }
    acc
}

/// Vectorized (`128-bit v4.u32`) + warp-butterfly BF16 `lce_rows_grad` kernel.
/// Preconditions: `cols % 8 == 0 && logits % 16 == 0`.
pub fn build_fast_bf16() -> KernelIR {
    use AddressSpace::{Global, Shared};
    use KirType::{F32, I64, Ptr, U32, U64};
    let mut b = KirBuilder::new(FAST_BF16_KERNEL_NAME);
    let logits = b.add_param(PARAM_NAMES[0], Ptr(Box::new(U32), Global), Global);
    let targets = b.add_param(PARAM_NAMES[1], Ptr(Box::new(I64), Global), Global);
    let loss = b.add_param(PARAM_NAMES[2], f32_ptr(), Global);
    let rows = b.add_param(PARAM_NAMES[3], U64, Global);
    let cols = b.add_param(PARAM_NAMES[4], U64, Global);
    let scale = b.add_param(PARAM_NAMES[5], F32, Global);
    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "swarp".to_string(),
            bytes: 8 * 4,
            align: 4,
            elem: F32,
        }],
        dynamic: false,
    });

    let entry = b.new_block();
    let setup = b.new_block();
    let exit: BlockId = b.new_block();

    b.set_block(entry);
    let row32 = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(row32, 0));
    let row = cast(&mut b, row32, U64);
    let past = cmp(&mut b, row, rows, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(past, KirEdge::to(exit), KirEdge::to(setup)));

    b.set_block(setup);
    let tid32 = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid32, 0));
    let tid = cast(&mut b, tid32, U64);
    let one64 = konst(&mut b, U64, ConstValue::U64(1));
    let one32 = konst(&mut b, U32, ConstValue::U32(1));
    let two32 = konst(&mut b, U32, ConstValue::U32(2));
    let three32 = konst(&mut b, U32, ConstValue::U32(3));
    let row_words = op2(&mut b, U64, KirOp::Shr, cols, one32);
    let row_octs = op2(&mut b, U64, KirOp::Shr, cols, three32);
    let base_w = op2(&mut b, U64, KirOp::Mul, row, row_words);
    let logits_row_w = var(&mut b, Ptr(Box::new(U32), Global));
    b.emit(KirOp::PtrOffset(logits_row_w, logits, base_w));
    let pair_ty = MmaOperandTy::Bf16.fragment_ty();
    let logits_row_frag = var(&mut b, Ptr(Box::new(pair_ty.clone()), Global));
    b.emit(KirOp::Bitcast(logits_row_frag, logits_row_w));

    let swarp = var(&mut b, Ptr(Box::new(F32), Shared));
    b.emit(KirOp::SharedRegion { dst: swarp, region: 0 });
    let t = load_at(&mut b, I64, Global, targets, row);
    let zero64 = konst(&mut b, I64, ConstValue::I64(0));
    let valid = cmp(&mut b, t, zero64, CmpOp::Ge);
    let neg_inf = konst(&mut b, F32, ConstValue::F32(f32::NEG_INFINITY));
    let mask_hi = konst(&mut b, U32, ConstValue::U32(0xFFFF_0000));
    let c16 = konst(&mut b, U32, ConstValue::U32(16));

    // Pass 1: row max via 128-bit v4.u32 loads + warp shuffle
    let m = oct_loop(&mut b, tid, row_octs, neg_inf, |b, ko, acc| {
        let w_off = op2(b, U64, KirOp::Shl, ko, two32);
        let addr = var(b, Ptr(Box::new(U32), Global));
        b.emit(KirOp::PtrOffset(addr, logits_row_w, w_off));
        let ws: Vec<VarId> = (0..4).map(|_| var(b, U32)).collect();
        b.emit(KirOp::LoadVec { dsts: ws.clone(), ptr: addr, space: Global });
        let mut cur = acc;
        for w in ws {
            let [lo, hi] = bf16_word_to_pair_f32(b, w, mask_hi, c16);
            cur = op2(b, F32, KirOp::Max, cur, lo);
            cur = op2(b, F32, KirOp::Max, cur, hi);
        }
        cur
    });
    let _ = warp_reduce_store(&mut b, tid32, swarp, m, KirOp::Max);
    thread0_section(&mut b, tid32, |b| {
        let row_max = fold_8_shared(b, swarp, KirOp::Max);
        b.emit(KirOp::Store(swarp, row_max, Shared));
    });
    let mn = var(&mut b, F32);
    b.emit(KirOp::Load(mn, swarp, Shared));

    // Pass 2: sum exp(z - mn) + LSE + loss
    let zero = konst(&mut b, F32, ConstValue::F32(0.0));
    let partial = oct_loop(&mut b, tid, row_octs, zero, |b, ko, acc| {
        let w_off = op2(b, U64, KirOp::Shl, ko, two32);
        let addr = var(b, Ptr(Box::new(U32), Global));
        b.emit(KirOp::PtrOffset(addr, logits_row_w, w_off));
        let ws: Vec<VarId> = (0..4).map(|_| var(b, U32)).collect();
        b.emit(KirOp::LoadVec { dsts: ws.clone(), ptr: addr, space: Global });
        let mut cur = acc;
        for w in ws {
            let [lo, hi] = bf16_word_to_pair_f32(b, w, mask_hi, c16);
            let elo = exp_shifted(b, lo, mn);
            let ehi = exp_shifted(b, hi, mn);
            cur = op2(b, F32, KirOp::AddRn, cur, elo);
            cur = op2(b, F32, KirOp::AddRn, cur, ehi);
        }
        cur
    });
    b.emit(KirOp::Barrier);
    let _ = warp_reduce_store(&mut b, tid32, swarp, partial, KirOp::AddRn);
    thread0_section(&mut b, tid32, |b| {
        let sum = fold_8_shared(b, swarp, KirOp::AddRn);
        let l2 = var(b, F32);
        b.emit(KirOp::Log2(l2, sum));
        let ln2 = konst(b, F32, ConstValue::F32(LN_2));
        let lse = var(b, F32);
        b.emit(KirOp::Fma(lse, l2, ln2, mn));
        let with_target = b.new_block();
        let ignored = b.new_block();
        let store = b.new_block();
        let row_loss = b.add_block_param(store, F32);
        b.terminate(KirTerminator::CondBranch(
            valid,
            KirEdge::to(with_target),
            KirEdge::to(ignored),
        ));

        b.set_block(with_target);
        let tj = cast(b, t, U64);
        let tw_idx = op2(b, U64, KirOp::Shr, tj, one32);
        let t_w = load_at(b, U32, Global, logits_row_w, tw_idx);
        let [tlo, thi] = bf16_word_to_pair_f32(b, t_w, mask_hi, c16);
        let bit0 = op2(b, U64, KirOp::And, tj, one64);
        let is_odd = cmp(b, bit0, one64, CmpOp::Eq);
        let zt = var(b, F32);
        b.emit(KirOp::Select(zt, is_odd, thi, tlo));
        let d = op2(b, F32, KirOp::SubRn, lse, zt);
        b.terminate(KirTerminator::Branch(KirEdge::with(store, vec![d])));

        b.set_block(ignored);
        let none = konst(b, F32, ConstValue::F32(0.0));
        b.terminate(KirTerminator::Branch(KirEdge::with(store, vec![none])));

        b.set_block(store);
        store_at(b, Global, loss, row, row_loss);
        b.emit(KirOp::Store(swarp, lse, Shared));
    });
    let lse = var(&mut b, F32);
    b.emit(KirOp::Load(lse, swarp, Shared));

    // Pass 3: in-place vectorized gradient write via 128-bit StoreVec (bf16x2 x 4)
    let one_f = konst(&mut b, F32, ConstValue::F32(1.0));
    let none_f = konst(&mut b, F32, ConstValue::F32(0.0));
    let _ = oct_loop(&mut b, tid, row_octs, zero, |b, ko, acc| {
        let w_off = op2(b, U64, KirOp::Shl, ko, two32);
        let addr_in = var(b, Ptr(Box::new(U32), Global));
        b.emit(KirOp::PtrOffset(addr_in, logits_row_w, w_off));
        let ws: Vec<VarId> = (0..4).map(|_| var(b, U32)).collect();
        b.emit(KirOp::LoadVec { dsts: ws.clone(), ptr: addr_in, space: Global });
        let k_base = op2(b, U64, KirOp::Shl, ko, three32);
        let mut packed_words = Vec::with_capacity(4);
        for (wi, &w) in ws.iter().enumerate() {
            let [lo, hi] = bf16_word_to_pair_f32(b, w, mask_hi, c16);
            let mut grad_pair = [zero; 2];
            for (lane_j, z) in [lo, hi].into_iter().enumerate() {
                let p = exp_shifted(b, z, lse);
                let elem_off = konst(b, U64, ConstValue::U64((wi * 2 + lane_j) as u64));
                let k_col = op2(b, U64, KirOp::Add, k_base, elem_off);
                let ks = cast(b, k_col, I64);
                let other = cmp(b, t, ks, CmpOp::Ne);
                let hit = op2(b, F32, KirOp::SubRn, p, one_f);
                let g = var(b, F32);
                b.emit(KirOp::Select(g, other, p, hit));
                let scaled = op2(b, F32, KirOp::MulRn, g, scale);
                let dl = var(b, F32);
                b.emit(KirOp::Select(dl, valid, scaled, none_f));
                grad_pair[lane_j] = dl;
            }
            let packed = var(b, pair_ty.clone());
            b.emit(KirOp::CvtPack {
                dst: packed,
                hi: grad_pair[1],
                lo: grad_pair[0],
                ty: MmaOperandTy::Bf16,
            });
            packed_words.push(packed);
        }
        let addr_out = var(b, Ptr(Box::new(pair_ty.clone()), Global));
        b.emit(KirOp::PtrOffset(addr_out, logits_row_frag, w_off));
        b.emit(KirOp::StoreVec {
            ptr: addr_out,
            vals: packed_words,
            space: Global,
        });
        acc
    });
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([LCE_ROWS_BLOCK, 1, 1]);
    b.set_launch_bounds(LCE_ROWS_BLOCK, None);
    b.finalize()
}

pub fn ptx_fast_bf16() -> Vec<u8> {
    verified_ptx(build_fast_bf16())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: Storage) -> String {
        String::from_utf8(ptx(s)).expect("ASCII")
    }

    #[test]
    fn both_instantiations_verify_and_keep_their_entry_and_parameters() {
        for s in Storage::ALL {
            let p = text(s);
            assert!(p.ends_with('\0'), "{s:?}");
            assert!(
                p.contains(&format!(".visible .entry {}(", kernel_name(s))),
                "{p}"
            );
            for name in PARAM_NAMES {
                assert!(p.contains(&format!("[param_{name}]")), "{s:?}: {name}\n{p}");
            }
        }
    }

    /// Two `max` folds and an `ex2` per pass over the row, one `lg2` with `ln
    /// 2` folded into one `fma`, three barriers in the passes plus the two
    /// thread-0 joins, no unrounded float add, subtract or multiply.
    #[test]
    fn the_arithmetic_is_the_chunked_paths() {
        for s in Storage::ALL {
            let p = text(s);
            assert!(p.contains(".shared .align 4 .b8 shared_mem[1024]"), "{p}");
            assert_eq!(p.matches("bar.sync 0;").count(), 5, "{s:?}\n{p}");
            assert_eq!(p.matches("max.f32").count(), 2, "{s:?}\n{p}");
            assert_eq!(p.matches("ex2.approx.f32").count(), 2, "{s:?}\n{p}");
            assert_eq!(p.matches("lg2.approx.f32").count(), 1, "{s:?}\n{p}");
            assert_eq!(p.matches("fma.rn.f32").count(), 1, "{s:?}\n{p}");
            assert_eq!(p.matches("0f3F317218").count(), 1, "{s:?}\n{p}");
            assert_eq!(p.matches("ld.global.s64").count(), 1, "{s:?}\n{p}");
            for bare in ["add.f32", "sub.f32", "mul.f32"] {
                assert!(
                    !p.lines().any(|l| l.trim_start().starts_with(bare)),
                    "{bare}\n{p}"
                );
            }
        }
        let b = text(Storage::Bf16);
        assert!(b.contains("cvt.rn.bf16.f32"), "{b}");
        assert!(b.contains("cvt.f32.bf16"), "{b}");
        assert!(!text(Storage::F32).contains("bf16"));
        let fast = String::from_utf8(ptx_fast_bf16()).expect("ASCII");
        assert!(fast.contains(FAST_BF16_KERNEL_NAME), "{fast}");
    }
}
