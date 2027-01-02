// crates/nsl-kir/src/kernels/norm.rs
//! The runtime's row LayerNorm and RMSNorm forwards from
//! `cuda/fused_kernels.rs`, as KIR (new-roadmap item 5):
//! `nsl_layernorm_f32(inp, out, gamma, beta, rows, cols, eps)` and
//! `nsl_rmsnorm_f32(inp, out, gamma, rows, cols, eps)`.
//!
//! One block of [`NORM_BLOCK`] threads per row (`%ctaid.x`); a block at or
//! past `rows` does nothing. Each thread strides over the row's columns
//! (`k = tid, tid + 256, …`). A statistic is reduced by storing each
//! thread's partial to shared memory; after a barrier, thread 0 folds the
//! partials `1 .. %ntid.x` into its own, in order, finishes the statistic
//! and stores it to the region's first slot, which every thread reads after
//! a second barrier.
//!
//! - **LayerNorm:** `mean = Σx / cols` (`div.approx`), then `inv = rsqrt(Σ(x
//!   - mean)² / cols + eps)`, then `out = ((x - mean) · inv) · gamma + beta`.
//! - **RMSNorm:** `inv = rsqrt(Σx² / cols + eps)`, then `out = (x · inv) ·
//!   gamma`.
//!
//! The hand LayerNorm reduced both statistics through one 256-float region.
//! Thread 0 stored its variance partial to the slot that held the mean while
//! other warps could still be about to read the mean (there is no barrier
//! between the read and the next pass's store), so a warp that fell a pass
//! behind normalized with thread 0's variance partial in place of the mean.
//! The mean and the variance have a region each here, as the softmax's max
//! and sum do.
//!
//! Every add, subtract and multiply rounds explicitly (`.rn`), as the hand
//! PTX spells them. ptxas contracted the hand kernels' squares, `Σ / cols +
//! eps` (the `div.approx` is a multiply by the reciprocal) and the
//! LayerNorm's `· gamma + beta` into `fma` on hardware; these kernels round
//! twice, as the PTX (and the CPU reference) do. Thread 0 reads `%ntid.x` once, before
//! its fold, so ptxas unrolls the fold as it does the hand kernels'.
//!
//! **Residual add + RMSNorm** (`build_add_rmsnorm`, round-2 item 6): the RMSNorm kernel
//! with the pre-norm block's residual add as its first loop's prologue,
//! `nsl_add_rmsnorm_<x><o>_<h><n>(x, o, h, out, gamma, rows, cols, eps)`. The first column
//! loop computes `h = x + o` (`add.rn`, each operand widened exactly), stores it, and
//! squares the value as STORED (a bf16 `h` is rounded first, as the unfused norm reads it
//! back); the reduction, `inv` and the normalize loop (which re-reads `h` from global, as
//! the norm reads its input) are the RMSNorm kernel's own code. So `h` is the add kernel's
//! output and `out` the norm kernel's, bit for bit, in one launch.

use super::elementwise::{f32_ptr, verified_ptx};
use super::rmsnorm_dgamma::{WARPS, tree_of_eight, warp_sum};
use super::storage::{load_as_f32, store_from_f32, variant_name, Storage};
use crate::kernel_ir::{
    AddressSpace, BlockId, CmpOp, ConstValue, KernelIR, KirBuilder, KirConst, KirEdge, KirOp, KirTerminator, KirType,
    SmemLayout, SmemRegion, VarId,
};

/// The block the runtime launches with: one per row. The column loops
/// stride by it.
pub const NORM_BLOCK: u32 = 256;

/// Which kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NormOp {
    /// `out = ((x - mean) · rsqrt(var + eps)) · gamma + beta`.
    LayerNorm,
    /// `out = (x · rsqrt(mean(x²) + eps)) · gamma`.
    RmsNorm,
}

impl NormOp {
    pub const ALL: [NormOp; 2] = [NormOp::LayerNorm, NormOp::RmsNorm];

    /// The `.visible .entry` name. Pinned: the runtime launches by it.
    pub fn kernel_name(self) -> &'static str {
        match self {
            NormOp::LayerNorm => "nsl_layernorm_f32",
            NormOp::RmsNorm => "nsl_rmsnorm_f32",
        }
    }

    /// The parameter names, in launch order. Pinned: the hand modules'.
    pub fn params(self) -> &'static [&'static str] {
        match self {
            NormOp::LayerNorm => &["inp", "out", "gamma", "beta", "rows", "cols", "eps"],
            NormOp::RmsNorm => &["inp", "out", "gamma", "rows", "cols", "eps"],
        }
    }

    /// The shared regions: one per statistic.
    fn regions(self) -> &'static [&'static str] {
        match self {
            NormOp::LayerNorm => &["smean", "svar"],
            NormOp::RmsNorm => &["ssq"],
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

fn op1(b: &mut KirBuilder, ty: KirType, op: fn(VarId, VarId) -> KirOp, x: VarId) -> VarId {
    let dst = var(b, ty);
    b.emit(op(dst, x));
    dst
}

fn op2(b: &mut KirBuilder, ty: KirType, op: fn(VarId, VarId, VarId) -> KirOp, x: VarId, y: VarId) -> VarId {
    let dst = var(b, ty);
    b.emit(op(dst, x, y));
    dst
}

fn cmp(b: &mut KirBuilder, x: VarId, y: VarId, op: CmpOp) -> VarId {
    let dst = var(b, KirType::Bool);
    b.emit(KirOp::Cmp(dst, x, y, op));
    dst
}

fn load_at(b: &mut KirBuilder, space: AddressSpace, base: VarId, i: VarId) -> VarId {
    let addr = var(b, KirType::Ptr(Box::new(KirType::F32), space));
    b.emit(KirOp::PtrOffset(addr, base, i));
    let v = var(b, KirType::F32);
    b.emit(KirOp::Load(v, addr, space));
    v
}

fn store_at(b: &mut KirBuilder, space: AddressSpace, base: VarId, i: VarId, v: VarId) {
    let addr = var(b, KirType::Ptr(Box::new(KirType::F32), space));
    b.emit(KirOp::PtrOffset(addr, base, i));
    b.emit(KirOp::Store(addr, v, space));
}

/// A column loop from the current block: `k = tid, tid + 256, … < cols`,
/// carrying `acc` (if any) through `body(b, k, acc) -> acc'`. Returns the
/// exit's `acc`; the exit block is current on return.
fn column_loop(
    b: &mut KirBuilder,
    tid: VarId,
    cols: VarId,
    acc0: Option<VarId>,
    body: impl FnOnce(&mut KirBuilder, VarId, Option<VarId>) -> Option<VarId>,
) -> Option<VarId> {
    use KirType::{F32, U64};
    let head = b.new_block();
    let step = b.new_block();
    let exit = b.new_block();
    let k = b.add_block_param(head, U64);
    let acc = acc0.map(|_| b.add_block_param(head, F32));
    let mut args = vec![tid];
    args.extend(acc0);
    b.terminate(KirTerminator::Branch(KirEdge::with(head, args)));

    b.set_block(head);
    let end = cmp(b, k, cols, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(end, KirEdge::to(exit), KirEdge::to(step)));

    b.set_block(step);
    let acc_next = body(b, k, acc);
    let stride = konst(b, U64, ConstValue::U64(u64::from(NORM_BLOCK)));
    let k_next = op2(b, U64, KirOp::Add, k, stride);
    let mut args = vec![k_next];
    args.extend(acc_next);
    b.terminate(KirTerminator::Branch(KirEdge::with(head, args)));

    b.set_block(exit);
    acc
}

/// From the current block, holding the thread's `partial` sum: store it to
/// `sm[tid]`, barrier; thread 0 reads `%ntid.x`, adds `sm[1 .. %ntid.x]` to
/// it in order and stores `finish(total)` to `sm[0]`; barrier; everyone
/// reads `sm[0]`, which is returned (the current block is then the one
/// after).
fn block_sum(
    b: &mut KirBuilder,
    sm: VarId,
    tid32: VarId,
    partial: VarId,
    finish: impl FnOnce(&mut KirBuilder, VarId) -> VarId,
) -> VarId {
    use AddressSpace::Shared;
    use KirType::{F32, U32};
    let first = b.new_block();
    let head = b.new_block();
    let step = b.new_block();
    let done = b.new_block();
    let after = b.new_block();
    let i = b.add_block_param(head, U32);
    let acc = b.add_block_param(head, F32);

    store_at(b, Shared, sm, tid32, partial);
    b.emit(KirOp::Barrier);
    let zero = konst(b, U32, ConstValue::U32(0));
    let not_first = cmp(b, tid32, zero, CmpOp::Ne);
    b.terminate(KirTerminator::CondBranch(not_first, KirEdge::to(after), KirEdge::to(first)));

    b.set_block(first);
    let ntid = var(b, U32);
    b.emit(KirOp::BlockDim(ntid, 0));
    let one = konst(b, U32, ConstValue::U32(1));
    b.terminate(KirTerminator::Branch(KirEdge::with(head, vec![one, partial])));

    b.set_block(head);
    let end = cmp(b, i, ntid, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(end, KirEdge::to(done), KirEdge::to(step)));

    b.set_block(step);
    let other = load_at(b, Shared, sm, i);
    let acc_next = op2(b, F32, KirOp::AddRn, acc, other);
    let one = konst(b, U32, ConstValue::U32(1));
    let i_next = op2(b, U32, KirOp::Add, i, one);
    b.terminate(KirTerminator::Branch(KirEdge::with(head, vec![i_next, acc_next])));

    b.set_block(done);
    let total = finish(b, acc);
    b.emit(KirOp::Store(sm, total, Shared));
    b.terminate(KirTerminator::Branch(KirEdge::to(after)));

    b.set_block(after);
    b.emit(KirOp::Barrier);
    let v = var(b, F32);
    b.emit(KirOp::Load(v, sm, Shared));
    v
}

/// [`block_sum`] using warp butterfly + `tree_of_eight` over `WARPS` slots
/// (`32` bytes SMEM instead of `1024`, eliminating thread 0's 256-iter loop).
fn block_sum_warp(
    b: &mut KirBuilder,
    sm_warp: VarId,
    tid32: VarId,
    partial: VarId,
    finish: impl FnOnce(&mut KirBuilder, VarId) -> VarId,
) -> VarId {
    use AddressSpace::Shared;
    use KirType::U32;
    let lane_mask = konst(b, U32, ConstValue::U32(31));
    let lane = op2(b, U32, KirOp::And, tid32, lane_mask);
    let five = konst(b, U32, ConstValue::U32(5));
    let warp = op2(b, U32, KirOp::Shr, tid32, five);
    let wsum = warp_sum(b, partial);

    let zero = konst(b, U32, ConstValue::U32(0));
    let put = b.new_block();
    let sync1 = b.new_block();
    let first = b.new_block();
    let after = b.new_block();

    let not_lane0 = cmp(b, lane, zero, CmpOp::Ne);
    b.terminate(KirTerminator::CondBranch(not_lane0, KirEdge::to(sync1), KirEdge::to(put)));

    b.set_block(put);
    store_at(b, Shared, sm_warp, warp, wsum);
    b.terminate(KirTerminator::Branch(KirEdge::to(sync1)));

    b.set_block(sync1);
    b.emit(KirOp::Barrier);
    let not_first = cmp(b, tid32, zero, CmpOp::Ne);
    b.terminate(KirTerminator::CondBranch(not_first, KirEdge::to(after), KirEdge::to(first)));

    b.set_block(first);
    let z0 = konst(b, U32, ConstValue::U32(0));
    let total = tree_of_eight(b, sm_warp, z0, 1);
    let res = finish(b, total);
    store_at(b, Shared, sm_warp, z0, res);
    b.terminate(KirTerminator::Branch(KirEdge::to(after)));

    b.set_block(after);
    b.emit(KirOp::Barrier);
    let z_read = konst(b, U32, ConstValue::U32(0));
    let v = load_at(b, Shared, sm_warp, z_read);
    v
}

/// `total / cols` with `div.approx`, `cols` converted with `cvt.rn`.
fn per_column(b: &mut KirBuilder, total: VarId, cols: VarId) -> VarId {
    let n = var(b, KirType::F32);
    b.emit(KirOp::Cast(n, cols, KirType::F32));
    op2(b, KirType::F32, KirOp::DivApprox, total, n)
}

/// `rsqrt(total / cols + eps)`.
fn inv_std(b: &mut KirBuilder, total: VarId, cols: VarId, eps: VarId) -> VarId {
    let m = per_column(b, total, cols);
    let v = op2(b, KirType::F32, KirOp::AddRn, m, eps);
    op1(b, KirType::F32, KirOp::Rsqrt, v)
}

/// ```text
/// entry: row = %ctaid.x; if row >= rows { exit }
/// setup: in = inp + row·cols; o = out + row·cols
/// LayerNorm: mean = block_sum(smean, Σ in[k]) / cols
///            inv  = rsqrt(block_sum(svar, Σ (in[k] - mean)²) / cols + eps)
///            o[k] = ((in[k] - mean) · inv) · gamma[k] + beta[k]
/// RMSNorm:   inv  = rsqrt(block_sum(ssq, Σ in[k]²) / cols + eps)
///            o[k] = (in[k] · inv) · gamma[k]
/// ```
pub fn build(op: NormOp) -> KernelIR {
    build_st(op, Storage::F32, Storage::F32)
}

/// [`build`] with the input rows and the output stored as given (`gamma`
/// and `beta` stay f32). Statistics and normalisation are f32; a bf16 output
/// is rounded once, on its store. Bf16 activation storage writes the norm
/// output (a GEMM operand) as bf16 from the f32 residual stream.
pub fn build_st(op: NormOp, input: Storage, output: Storage) -> KernelIR {
    build_impl(op, RowSource::Load(input), output)
}

/// Where a norm kernel's rows come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowSource {
    /// The input tensor `inp`, stored as given.
    Load(Storage),
    /// `h = x + o`, computed by the first column loop and stored to `h`
    /// (RMSNorm only); the norm reads `h`.
    AddResidual { x: Storage, o: Storage, h: Storage },
}

/// The parameter names of [`build_add_rmsnorm`], in launch order.
pub const ADD_RMSNORM_PARAMS: [&str; 8] = ["x", "o", "h", "out", "gamma", "rows", "cols", "eps"];

/// The entry name of [`build_add_rmsnorm`]'s instantiation: `nsl_add_rmsnorm_f32` when
/// every operand is f32, else `nsl_add_rmsnorm_<x><o>_<h><out>` (`f` / `b`).
pub fn add_rmsnorm_name(x: Storage, o: Storage, h: Storage, out: Storage) -> String {
    if [x, o, h, out].iter().all(|s| *s == Storage::F32) {
        return "nsl_add_rmsnorm_f32".to_string();
    }
    format!(
        "nsl_add_rmsnorm_{}{}_{}{}",
        x.letter(),
        o.letter(),
        h.letter(),
        out.letter()
    )
}

/// The residual add and the RMSNorm of its sum in one launch (module header):
/// `h = x + o` stored as `h`, `out = rmsnorm(h, gamma, eps)` stored as `out`, one
/// 256-thread block per row as [`build_st`]'s RMSNorm.
pub fn build_add_rmsnorm(x: Storage, o: Storage, h: Storage, out: Storage) -> KernelIR {
    build_impl(NormOp::RmsNorm, RowSource::AddResidual { x, o, h }, out)
}

/// [`build_add_rmsnorm`] lowered to a NUL-terminated PTX module.
pub fn ptx_add_rmsnorm(x: Storage, o: Storage, h: Storage, out: Storage) -> Vec<u8> {
    verified_ptx(build_add_rmsnorm(x, o, h, out))
}

/// Fast warp-butterfly RMSNorm (`cols <= 256 * slots` register-cached when
/// `slots` is `Some(1..=8)`, avoiding the second global load of `inp` / `h`).
pub fn fast_rmsnorm_name(input: Storage, output: Storage, slots: Option<u32>) -> String {
    let base = variant_name("nsl_rmsnorm_fast", &[input], output);
    match slots {
        Some(s) => format!("{base}_s{s}"),
        None => base,
    }
}

pub fn fast_add_rmsnorm_name(
    x: Storage,
    o: Storage,
    h: Storage,
    out: Storage,
    slots: Option<u32>,
) -> String {
    let base = format!(
        "nsl_add_rmsnorm_fast_{}{}_{}{}",
        x.letter(),
        o.letter(),
        h.letter(),
        out.letter()
    );
    match slots {
        Some(s) => format!("{base}_s{s}"),
        None => base,
    }
}

pub fn build_fast_rmsnorm(input: Storage, output: Storage, slots: Option<u32>) -> KernelIR {
    build_fast_impl(RowSource::Load(input), output, slots)
}

pub fn build_fast_add_rmsnorm(
    x: Storage,
    o: Storage,
    h: Storage,
    out: Storage,
    slots: Option<u32>,
) -> KernelIR {
    build_fast_impl(RowSource::AddResidual { x, o, h }, out, slots)
}

pub fn ptx_fast_rmsnorm(input: Storage, output: Storage, slots: Option<u32>) -> Vec<u8> {
    verified_ptx(build_fast_rmsnorm(input, output, slots))
}

pub fn ptx_fast_add_rmsnorm(
    x: Storage,
    o: Storage,
    h: Storage,
    out: Storage,
    slots: Option<u32>,
) -> Vec<u8> {
    verified_ptx(build_fast_add_rmsnorm(x, o, h, out, slots))
}

pub fn fast_warp_rmsnorm_name(input: Storage, output: Storage, warp_slots: u32) -> String {
    format!(
        "{}_w{warp_slots}",
        variant_name("nsl_rmsnorm_fast", &[input], output)
    )
}

pub fn fast_warp_add_rmsnorm_name(
    x: Storage,
    o: Storage,
    h: Storage,
    out: Storage,
    warp_slots: u32,
) -> String {
    format!(
        "nsl_add_rmsnorm_fast_{}{}_{}{}_w{warp_slots}",
        x.letter(),
        o.letter(),
        h.letter(),
        out.letter()
    )
}

/// 1-warp-per-row (`8` warps/CTA = `256` threads/CTA, ZERO SMEM, ZERO barriers)
/// for exact `cols == 32 * warp_slots` (`1 <= warp_slots <= 32`).
pub fn build_fast_warp_rmsnorm(input: Storage, output: Storage, warp_slots: u32) -> KernelIR {
    build_fast_warp_impl(RowSource::Load(input), output, warp_slots)
}

pub fn build_fast_warp_add_rmsnorm(
    x: Storage,
    o: Storage,
    h: Storage,
    out: Storage,
    warp_slots: u32,
) -> KernelIR {
    build_fast_warp_impl(RowSource::AddResidual { x, o, h }, out, warp_slots)
}

fn build_fast_warp_impl(source: RowSource, output: Storage, warp_slots: u32) -> KernelIR {
    use AddressSpace::Global;
    use KirType::{F32, U32, U64};
    assert!((1..=32).contains(&warp_slots), "warp_slots must be 1..=32");
    let names: &[&str] = match source {
        RowSource::Load(_) => NormOp::RmsNorm.params(),
        RowSource::AddResidual { .. } => &ADD_RMSNORM_PARAMS,
    };
    let kernel_name = match source {
        RowSource::Load(input) => fast_warp_rmsnorm_name(input, output, warp_slots),
        RowSource::AddResidual { x, o, h } => fast_warp_add_rmsnorm_name(x, o, h, output, warp_slots),
    };
    let input = match source {
        RowSource::Load(input) => input,
        RowSource::AddResidual { h, .. } => h,
    };
    let mut b = KirBuilder::new(&kernel_name);
    let (inp, residual) = match source {
        RowSource::Load(input) => (b.add_param(names[0], input.ptr(), Global), None),
        RowSource::AddResidual { x, o, h } => {
            let xp = b.add_param(names[0], x.ptr(), Global);
            let op_ = b.add_param(names[1], o.ptr(), Global);
            let hp = b.add_param(names[2], h.ptr(), Global);
            (hp, Some((xp, op_, x, o)))
        }
    };
    let first_out = if residual.is_some() { 3 } else { 1 };
    let out = b.add_param(names[first_out], output.ptr(), Global);
    let gamma = b.add_param(names[first_out + 1], f32_ptr(), Global);
    let at = names.len() - 3;
    let rows = b.add_param(names[at], U64, Global);
    let cols = b.add_param(names[at + 1], U64, Global);
    let eps = b.add_param(names[at + 2], F32, Global);

    let entry = b.new_block();
    let work = b.new_block();
    let exit: BlockId = b.new_block();

    b.set_block(entry);
    let bid32 = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(bid32, 0));
    let tid32 = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid32, 0));
    let c3 = konst(&mut b, U32, ConstValue::U32(3));
    let c5 = konst(&mut b, U32, ConstValue::U32(5));
    let c31 = konst(&mut b, U32, ConstValue::U32(31));
    let warp32 = op2(&mut b, U32, KirOp::Shr, tid32, c5);
    let lane32 = op2(&mut b, U32, KirOp::And, tid32, c31);
    let row_base32 = op2(&mut b, U32, KirOp::Shl, bid32, c3);
    let row32 = op2(&mut b, U32, KirOp::Add, row_base32, warp32);
    let row = var(&mut b, U64);
    b.emit(KirOp::Cast(row, row32, U64));
    let past = cmp(&mut b, row, rows, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(past, KirEdge::to(exit), KirEdge::to(work)));

    b.set_block(work);
    let lane = var(&mut b, U64);
    b.emit(KirOp::Cast(lane, lane32, U64));
    let base = op2(&mut b, U64, KirOp::Mul, row, cols);
    let in_row = var(&mut b, input.ptr());
    b.emit(KirOp::PtrOffset(in_row, inp, base));
    let out_row = var(&mut b, output.ptr());
    b.emit(KirOp::PtrOffset(out_row, out, base));
    let residual_rows = residual.map(|(xp, op_, xs, os)| {
        let x_row = var(&mut b, xs.ptr());
        b.emit(KirOp::PtrOffset(x_row, xp, base));
        let o_row = var(&mut b, os.ptr());
        b.emit(KirOp::PtrOffset(o_row, op_, base));
        (x_row, o_row, xs, os)
    });

    let n = warp_slots as usize;
    let mut ks = Vec::with_capacity(n);
    let mut h_regs = Vec::with_capacity(n);
    let mut sq = konst(&mut b, F32, ConstValue::F32(0.0));
    for s in 0..n {
        let off = konst(&mut b, U64, ConstValue::U64((s as u64) * 32));
        let k = op2(&mut b, U64, KirOp::Add, lane, off);
        ks.push(k);
        let x_val = match residual_rows {
            None => load_as_f32(&mut b, in_row, k, input),
            Some((x_row, o_row, xs, os)) => {
                let xv = load_as_f32(&mut b, x_row, k, xs);
                let ov = load_as_f32(&mut b, o_row, k, os);
                let h = op2(&mut b, F32, KirOp::AddRn, xv, ov);
                let h_round = match input {
                    Storage::F32 => h,
                    Storage::Bf16 => {
                        let hb = var(&mut b, KirType::Bf16);
                        b.emit(KirOp::Cast(hb, h, KirType::Bf16));
                        let hw = var(&mut b, F32);
                        b.emit(KirOp::Cast(hw, hb, F32));
                        hw
                    }
                };
                store_from_f32(&mut b, in_row, k, h, input);
                h_round
            }
        };
        h_regs.push(x_val);
        let sq_next = var(&mut b, F32);
        b.emit(KirOp::Fma(sq_next, x_val, x_val, sq));
        sq = sq_next;
    }
    let total = warp_sum(&mut b, sq);
    let inv = inv_std(&mut b, total, cols, eps);
    for s in 0..n {
        let k = ks[s];
        let norm_v = op2(&mut b, F32, KirOp::MulRn, h_regs[s], inv);
        let g = load_at(&mut b, Global, gamma, k);
        let y = op2(&mut b, F32, KirOp::MulRn, norm_v, g);
        store_from_f32(&mut b, out_row, k, y, output);
    }
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([NORM_BLOCK, 1, 1]);
    b.set_launch_bounds(NORM_BLOCK, None);
    b.finalize()
}

fn build_fast_impl(source: RowSource, output: Storage, slots: Option<u32>) -> KernelIR {
    use AddressSpace::{Global, Shared};
    use KirType::{F32, U32, U64};
    if let Some(s) = slots {
        assert!((1..=8).contains(&s), "fast norm slots must be 1..=8, got {s}");
    }
    let names: &[&str] = match source {
        RowSource::Load(_) => NormOp::RmsNorm.params(),
        RowSource::AddResidual { .. } => &ADD_RMSNORM_PARAMS,
    };
    let kernel_name = match source {
        RowSource::Load(input) => fast_rmsnorm_name(input, output, slots),
        RowSource::AddResidual { x, o, h } => fast_add_rmsnorm_name(x, o, h, output, slots),
    };
    let input = match source {
        RowSource::Load(input) => input,
        RowSource::AddResidual { h, .. } => h,
    };
    let mut b = KirBuilder::new(&kernel_name);
    let (inp, residual) = match source {
        RowSource::Load(input) => (b.add_param(names[0], input.ptr(), Global), None),
        RowSource::AddResidual { x, o, h } => {
            let xp = b.add_param(names[0], x.ptr(), Global);
            let op_ = b.add_param(names[1], o.ptr(), Global);
            let hp = b.add_param(names[2], h.ptr(), Global);
            (hp, Some((xp, op_, x, o)))
        }
    };
    let first_out = if residual.is_some() { 3 } else { 1 };
    let out = b.add_param(names[first_out], output.ptr(), Global);
    let gamma = b.add_param(names[first_out + 1], f32_ptr(), Global);
    let at = names.len() - 3;
    let rows = b.add_param(names[at], U64, Global);
    let cols = b.add_param(names[at + 1], U64, Global);
    let eps = b.add_param(names[at + 2], F32, Global);
    b.set_smem_layout(SmemLayout {
        regions: vec![SmemRegion {
            name: "swarp".to_string(),
            bytes: WARPS * 4,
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
    let row = var(&mut b, U64);
    b.emit(KirOp::Cast(row, row32, U64));
    let past = cmp(&mut b, row, rows, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(past, KirEdge::to(exit), KirEdge::to(setup)));

    b.set_block(setup);
    let tid32 = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid32, 0));
    let tid = var(&mut b, U64);
    b.emit(KirOp::Cast(tid, tid32, U64));
    let base = op2(&mut b, U64, KirOp::Mul, row, cols);
    let in_row = var(&mut b, input.ptr());
    b.emit(KirOp::PtrOffset(in_row, inp, base));
    let out_row = var(&mut b, output.ptr());
    b.emit(KirOp::PtrOffset(out_row, out, base));
    let residual_rows = residual.map(|(xp, op_, xs, os)| {
        let x_row = var(&mut b, xs.ptr());
        b.emit(KirOp::PtrOffset(x_row, xp, base));
        let o_row = var(&mut b, os.ptr());
        b.emit(KirOp::PtrOffset(o_row, op_, base));
        (x_row, o_row, xs, os)
    });
    let sm_warp = var(&mut b, KirType::Ptr(Box::new(F32), Shared));
    b.emit(KirOp::SharedRegion { dst: sm_warp, region: 0 });
    let zero = konst(&mut b, F32, ConstValue::F32(0.0));

    if let Some(slots) = slots {
        let n = slots as usize;
        let last = n - 1;
        let ks: Vec<VarId> = (0..slots)
            .map(|s| {
                let off = konst(&mut b, U64, ConstValue::U64(u64::from(s * NORM_BLOCK)));
                op2(&mut b, U64, KirOp::Add, tid, off)
            })
            .collect();
        let valid_last = cmp(&mut b, ks[last], cols, CmpOp::Lt);
        let zero64 = konst(&mut b, U64, ConstValue::U64(0));
        let k_last = var(&mut b, U64);
        b.emit(KirOp::Select(k_last, valid_last, ks[last], zero64));
        let idx: Vec<VarId> = (0..n)
            .map(|s| if s == last { k_last } else { ks[s] })
            .collect();

        let mut h_regs = Vec::with_capacity(n);
        let mut sq = zero;
        for s in 0..n {
            let k = idx[s];
            let x_val = match residual_rows {
                None => load_as_f32(&mut b, in_row, k, input),
                Some((x_row, o_row, xs, os)) => {
                    let xv = load_as_f32(&mut b, x_row, k, xs);
                    let ov = load_as_f32(&mut b, o_row, k, os);
                    let h = op2(&mut b, F32, KirOp::AddRn, xv, ov);
                    let h_round = match input {
                        Storage::F32 => h,
                        Storage::Bf16 => {
                            let hb = var(&mut b, KirType::Bf16);
                            b.emit(KirOp::Cast(hb, h, KirType::Bf16));
                            let hw = var(&mut b, F32);
                            b.emit(KirOp::Cast(hw, hb, F32));
                            hw
                        }
                    };
                    if s < last {
                        store_from_f32(&mut b, in_row, k, h, input);
                    } else {
                        let st_blk = b.new_block();
                        let skip_blk = b.new_block();
                        b.terminate(KirTerminator::CondBranch(
                            valid_last,
                            KirEdge::to(st_blk),
                            KirEdge::to(skip_blk),
                        ));
                        b.set_block(st_blk);
                        store_from_f32(&mut b, in_row, k, h, input);
                        b.terminate(KirTerminator::Branch(KirEdge::to(skip_blk)));
                        b.set_block(skip_blk);
                    }
                    h_round
                }
            };
            h_regs.push(x_val);
            let sq_next = var(&mut b, F32);
            b.emit(KirOp::Fma(sq_next, x_val, x_val, sq));
            if s == last {
                let masked = var(&mut b, F32);
                b.emit(KirOp::Select(masked, valid_last, sq_next, sq));
                sq = masked;
            } else {
                sq = sq_next;
            }
        }
        let inv = block_sum_warp(&mut b, sm_warp, tid32, sq, |b, total| inv_std(b, total, cols, eps));
        for s in 0..n {
            let k = idx[s];
            let norm_v = op2(&mut b, F32, KirOp::MulRn, h_regs[s], inv);
            let g = load_at(&mut b, Global, gamma, k);
            let y = op2(&mut b, F32, KirOp::MulRn, norm_v, g);
            if s < last {
                store_from_f32(&mut b, out_row, k, y, output);
            } else {
                let st_blk = b.new_block();
                let done_blk = b.new_block();
                b.terminate(KirTerminator::CondBranch(
                    valid_last,
                    KirEdge::to(st_blk),
                    KirEdge::to(done_blk),
                ));
                b.set_block(st_blk);
                store_from_f32(&mut b, out_row, k, y, output);
                b.terminate(KirTerminator::Branch(KirEdge::to(done_blk)));
                b.set_block(done_blk);
            }
        }
    } else {
        let q = column_loop(&mut b, tid, cols, Some(zero), |b, k, acc| {
            let x = match residual_rows {
                None => load_as_f32(b, in_row, k, input),
                Some((x_row, o_row, xs, os)) => {
                    let xv = load_as_f32(b, x_row, k, xs);
                    let ov = load_as_f32(b, o_row, k, os);
                    let h = op2(b, F32, KirOp::AddRn, xv, ov);
                    match input {
                        Storage::F32 => {
                            store_at(b, Global, in_row, k, h);
                            h
                        }
                        Storage::Bf16 => {
                            let hb = var(b, KirType::Bf16);
                            b.emit(KirOp::Cast(hb, h, KirType::Bf16));
                            let addr = var(b, Storage::Bf16.ptr());
                            b.emit(KirOp::PtrOffset(addr, in_row, k));
                            b.emit(KirOp::Store(addr, hb, Global));
                            let hw = var(b, F32);
                            b.emit(KirOp::Cast(hw, hb, F32));
                            hw
                        }
                    }
                }
            };
            let sq = op2(b, F32, KirOp::MulRn, x, x);
            Some(op2(b, F32, KirOp::AddRn, acc.expect("acc"), sq))
        })
        .expect("acc");
        let inv = block_sum_warp(&mut b, sm_warp, tid32, q, |b, total| inv_std(b, total, cols, eps));
        column_loop(&mut b, tid, cols, None, |b, k, _| {
            let x = load_as_f32(b, in_row, k, input);
            let n = op2(b, F32, KirOp::MulRn, x, inv);
            let g = load_at(b, Global, gamma, k);
            let y = op2(b, F32, KirOp::MulRn, n, g);
            store_from_f32(b, out_row, k, y, output);
            None
        });
    }
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([NORM_BLOCK, 1, 1]);
    b.set_launch_bounds(NORM_BLOCK, None);
    b.finalize()
}

fn build_impl(op: NormOp, source: RowSource, output: Storage) -> KernelIR {
    use AddressSpace::{Global, Shared};
    use KirType::{F32, U32, U64};
    // The fused residual add exists for RMSNorm only (pre-norm transformer blocks).
    assert!(
        matches!(source, RowSource::Load(_)) || op == NormOp::RmsNorm,
        "the residual-add prologue is built for RMSNorm only"
    );
    let names: &[&str] = match source {
        RowSource::Load(_) => op.params(),
        RowSource::AddResidual { .. } => &ADD_RMSNORM_PARAMS,
    };
    let kernel_name = match source {
        RowSource::Load(input) => variant_name(op.kernel_name(), &[input], output),
        RowSource::AddResidual { x, o, h } => add_rmsnorm_name(x, o, h, output),
    };
    // The storage the normalize loop reads its rows in: the input, or the stored sum.
    let input = match source {
        RowSource::Load(input) => input,
        RowSource::AddResidual { h, .. } => h,
    };
    let mut b = KirBuilder::new(&kernel_name);
    // Load: `inp`. AddResidual: `x`, `o` and the sum `h` (which the rows are read from).
    let (inp, residual) = match source {
        RowSource::Load(input) => (b.add_param(names[0], input.ptr(), Global), None),
        RowSource::AddResidual { x, o, h } => {
            let xp = b.add_param(names[0], x.ptr(), Global);
            let op_ = b.add_param(names[1], o.ptr(), Global);
            let hp = b.add_param(names[2], h.ptr(), Global);
            (hp, Some((xp, op_, x, o)))
        }
    };
    let first_out = if residual.is_some() { 3 } else { 1 };
    let out = b.add_param(names[first_out], output.ptr(), Global);
    let gamma = b.add_param(names[first_out + 1], f32_ptr(), Global);
    let beta = (op == NormOp::LayerNorm).then(|| b.add_param(names[3], f32_ptr(), Global));
    let at = names.len() - 3;
    let rows = b.add_param(names[at], U64, Global);
    let cols = b.add_param(names[at + 1], U64, Global);
    let eps = b.add_param(names[at + 2], F32, Global);
    let regions = op
        .regions()
        .iter()
        .map(|name| SmemRegion { name: name.to_string(), bytes: NORM_BLOCK * 4, align: 4, elem: F32 })
        .collect();
    b.set_smem_layout(SmemLayout { regions, dynamic: false });

    let entry = b.new_block();
    let setup = b.new_block();
    let exit: BlockId = b.new_block();

    b.set_block(entry);
    let row32 = var(&mut b, U32);
    b.emit(KirOp::BlockIdx(row32, 0));
    let row = var(&mut b, U64);
    b.emit(KirOp::Cast(row, row32, U64));
    let past = cmp(&mut b, row, rows, CmpOp::Ge);
    b.terminate(KirTerminator::CondBranch(past, KirEdge::to(exit), KirEdge::to(setup)));

    b.set_block(setup);
    let tid32 = var(&mut b, U32);
    b.emit(KirOp::ThreadId(tid32, 0));
    let tid = var(&mut b, U64);
    b.emit(KirOp::Cast(tid, tid32, U64));
    let base = op2(&mut b, U64, KirOp::Mul, row, cols);
    let in_row = var(&mut b, input.ptr());
    b.emit(KirOp::PtrOffset(in_row, inp, base));
    let out_row = var(&mut b, output.ptr());
    b.emit(KirOp::PtrOffset(out_row, out, base));
    // The residual add's operand rows (`x`, `o`); `in_row` is then the sum's row.
    let residual_rows = residual.map(|(xp, op_, xs, os)| {
        let x_row = var(&mut b, xs.ptr());
        b.emit(KirOp::PtrOffset(x_row, xp, base));
        let o_row = var(&mut b, os.ptr());
        b.emit(KirOp::PtrOffset(o_row, op_, base));
        (x_row, o_row, xs, os)
    });
    // The row loads and the output store through the operand storages: the
    // f32 forms are `load_at` / `store_at` themselves (the same op sequence),
    // so the f32 kernel's bytes do not move.
    let load_x = move |b: &mut KirBuilder, k: VarId| match input {
        Storage::F32 => load_at(b, Global, in_row, k),
        Storage::Bf16 => load_as_f32(b, in_row, k, Storage::Bf16),
    };
    let store_y = move |b: &mut KirBuilder, k: VarId, y: VarId| match output {
        Storage::F32 => store_at(b, Global, out_row, k, y),
        Storage::Bf16 => store_from_f32(b, out_row, k, y, Storage::Bf16),
    };
    let sm: Vec<VarId> = (0..op.regions().len() as u32)
        .map(|region| {
            let p = var(&mut b, KirType::Ptr(Box::new(F32), Shared));
            b.emit(KirOp::SharedRegion { dst: p, region });
            p
        })
        .collect();
    let zero = konst(&mut b, F32, ConstValue::F32(0.0));

    match op {
        NormOp::LayerNorm => {
            let s = column_loop(&mut b, tid, cols, Some(zero), |b, k, acc| {
                let x = load_x(b, k);
                Some(op2(b, F32, KirOp::AddRn, acc.expect("acc"), x))
            })
            .expect("acc");
            let mean = block_sum(&mut b, sm[0], tid32, s, |b, total| per_column(b, total, cols));
            let zero = konst(&mut b, F32, ConstValue::F32(0.0));
            let q = column_loop(&mut b, tid, cols, Some(zero), |b, k, acc| {
                let x = load_x(b, k);
                let d = op2(b, F32, KirOp::SubRn, x, mean);
                let sq = op2(b, F32, KirOp::MulRn, d, d);
                Some(op2(b, F32, KirOp::AddRn, acc.expect("acc"), sq))
            })
            .expect("acc");
            let inv = block_sum(&mut b, sm[1], tid32, q, |b, total| inv_std(b, total, cols, eps));
            let beta = beta.expect("LayerNorm has beta");
            column_loop(&mut b, tid, cols, None, |b, k, _| {
                let x = load_x(b, k);
                let d = op2(b, F32, KirOp::SubRn, x, mean);
                let n = op2(b, F32, KirOp::MulRn, d, inv);
                let g = load_at(b, Global, gamma, k);
                let scaled = op2(b, F32, KirOp::MulRn, n, g);
                let bt = load_at(b, Global, beta, k);
                let y = op2(b, F32, KirOp::AddRn, scaled, bt);
                store_y(b, k, y);
                None
            });
        }
        NormOp::RmsNorm => {
            let q = column_loop(&mut b, tid, cols, Some(zero), |b, k, acc| {
                let x = match residual_rows {
                    None => load_x(b, k),
                    // h = x + o, stored; the square reads the value as stored.
                    Some((x_row, o_row, xs, os)) => {
                        let xv = load_as_f32(b, x_row, k, xs);
                        let ov = load_as_f32(b, o_row, k, os);
                        let h = op2(b, F32, KirOp::AddRn, xv, ov);
                        match input {
                            Storage::F32 => {
                                store_at(b, Global, in_row, k, h);
                                h
                            }
                            Storage::Bf16 => {
                                let hb = var(b, KirType::Bf16);
                                b.emit(KirOp::Cast(hb, h, KirType::Bf16));
                                let addr = var(b, Storage::Bf16.ptr());
                                b.emit(KirOp::PtrOffset(addr, in_row, k));
                                b.emit(KirOp::Store(addr, hb, Global));
                                let hw = var(b, F32);
                                b.emit(KirOp::Cast(hw, hb, F32));
                                hw
                            }
                        }
                    }
                };
                let sq = op2(b, F32, KirOp::MulRn, x, x);
                Some(op2(b, F32, KirOp::AddRn, acc.expect("acc"), sq))
            })
            .expect("acc");
            let inv = block_sum(&mut b, sm[0], tid32, q, |b, total| inv_std(b, total, cols, eps));
            column_loop(&mut b, tid, cols, None, |b, k, _| {
                let x = load_x(b, k);
                let n = op2(b, F32, KirOp::MulRn, x, inv);
                let g = load_at(b, Global, gamma, k);
                let y = op2(b, F32, KirOp::MulRn, n, g);
                store_y(b, k, y);
                None
            });
        }
    }
    b.terminate(KirTerminator::Branch(KirEdge::to(exit)));

    b.set_block(exit);
    b.terminate(KirTerminator::Return);
    b.set_workgroup_size([NORM_BLOCK, 1, 1]);
    b.set_launch_bounds(NORM_BLOCK, None);
    b.finalize()
}

/// [`build`] lowered to a NUL-terminated PTX module.
///
/// # Panics
///
/// If the built kernel fails verification: a bug in this module.
pub fn ptx(op: NormOp) -> Vec<u8> {
    verified_ptx(build(op))
}

/// [`build_st`] lowered to a NUL-terminated PTX module.
pub fn ptx_st(op: NormOp, input: Storage, output: Storage) -> Vec<u8> {
    verified_ptx(build_st(op, input, output))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(op: NormOp) -> String {
        String::from_utf8(ptx(op)).expect("ASCII")
    }

    #[test]
    fn every_kernel_verifies_and_keeps_its_entry_and_parameters() {
        for op in NormOp::ALL {
            let p = text(op);
            assert!(p.ends_with('\0'), "{op:?}");
            assert!(p.contains(&format!(".visible .entry {}(", op.kernel_name())), "{p}");
            for name in op.params() {
                assert!(p.contains(&format!("[param_{name}]")), "{op:?}: {name}\n{p}");
            }
            let bytes = 1024 * op.regions().len();
            assert!(p.contains(&format!(".shared .align 4 .b8 shared_mem[{bytes}]")), "{p}");
        }
    }

    /// One `rsqrt`, one `div.approx` per statistic, two barriers per
    /// statistic, and no `fma` or contractible spelling.
    #[test]
    fn the_arithmetic_follows_the_hand_kernels() {
        for op in NormOp::ALL {
            let p = text(op);
            let stats = op.regions().len();
            assert_eq!(p.matches("rsqrt.approx.f32").count(), 1, "{p}");
            assert_eq!(p.matches("div.approx.f32").count(), stats, "{p}");
            assert_eq!(p.matches("cvt.rn.f32.u64").count(), stats, "{p}");
            assert_eq!(p.matches("bar.sync 0;").count(), 2 * stats, "{p}");
            assert!(!p.contains("fma") && !p.contains("add.f32") && !p.contains("mul.f32 "), "{p}");
            assert!(!p.contains("sub.f32"), "{p}");
        }
    }

    /// Every storage combination the bf16 plan can produce (and all-f32): the fused
    /// kernel verifies, keeps its entry and parameters, and is the RMSNorm kernel of
    /// its sum plus exactly the residual add (one `add.rn`) and the sum's store; no
    /// contractible spelling, the same statistic.
    #[test]
    fn the_fused_residual_add_is_the_norm_kernel_plus_one_add_and_one_store() {
        use Storage::{Bf16, F32};
        for x in Storage::ALL {
            for o in Storage::ALL {
                for h in Storage::ALL {
                    for n in Storage::ALL {
                        let p = String::from_utf8(ptx_add_rmsnorm(x, o, h, n)).expect("ASCII");
                        let name = add_rmsnorm_name(x, o, h, n);
                        assert!(p.contains(&format!(".visible .entry {name}(")), "{p}");
                        for param in ADD_RMSNORM_PARAMS {
                            assert!(p.contains(&format!("[param_{param}]")), "{name}: {param}");
                        }
                        let norm = String::from_utf8(ptx_st(NormOp::RmsNorm, h, n)).expect("ASCII");
                        let count = |t: &str, pat: &str| t.matches(pat).count();
                        assert_eq!(
                            count(&p, "add.rn.f32"),
                            count(&norm, "add.rn.f32") + 1,
                            "{name}"
                        );
                        assert_eq!(
                            count(&p, "mul.rn.f32"),
                            count(&norm, "mul.rn.f32"),
                            "{name}"
                        );
                        assert_eq!(count(&p, "rsqrt.approx.f32"), 1, "{name}");
                        assert_eq!(count(&p, "div.approx.f32"), 1, "{name}");
                        assert_eq!(count(&p, "bar.sync 0;"), 2, "{name}");
                        assert_eq!(
                            count(&p, "st.global."),
                            count(&norm, "st.global.") + 1,
                            "{name}"
                        );
                        assert!(
                            !p.contains("fma") && !p.contains("add.f32") && !p.contains("mul.f32 "),
                            "{p}"
                        );
                        // A bf16 operand is read with a 16-bit load; an f32 sum is not rounded.
                        let b16_loads = [x, o, h].iter().filter(|s| **s == Bf16).count();
                        assert_eq!(count(&p, "ld.global.b16") >= b16_loads, true, "{name}");
                        if h == F32 && n == F32 {
                            assert!(
                                !p.contains("cvt.rn.bf16.f32"),
                                "{name}: nothing is narrowed\n{p}"
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(add_rmsnorm_name(F32, F32, F32, F32), "nsl_add_rmsnorm_f32");
        assert_eq!(
            add_rmsnorm_name(F32, Bf16, F32, Bf16),
            "nsl_add_rmsnorm_fb_fb"
        );
    }

    /// The refactor that added the prologue leaves the plain norms' instruction stream
    /// alone (the f32 bytes are also pinned by `tests/f32_ptx_golden.rs`).
    #[test]
    fn the_plain_norm_kernels_have_no_residual_parameters() {
        for op in NormOp::ALL {
            for i in Storage::ALL {
                for o in Storage::ALL {
                    let p = String::from_utf8(ptx_st(op, i, o)).expect("ASCII");
                    assert!(!p.contains("[param_x]") && !p.contains("[param_h]"), "{p}");
                }
            }
        }
    }

    #[test]
    fn no_conditional_edge_carries_copies() {
        for op in NormOp::ALL {
            let p = text(op);
            assert!(!p.contains("_t:") && !p.contains("_f:") && !p.contains("_else"), "{p}");
        }
    }
}
