// crates/nsl-kir/src/kernels/flash_attn/bwd.rs
//! The flash-attention backward on tensor cores: three kernels, no output
//! atomics.
//!
//! 1. **Pre-pass** ([`build_pre`]): one warp per query row computes
//!    `D[r] = Σ_d dO[r, d] · O[r, d]` (f32) and folds `max_d |dO[r, d]|`
//!    into its head's word of `gmax` with `red.global.max.u32` on the f32
//!    bit pattern (non-negative floats order as their bits do).
//! 2. **dQ** ([`build_dq`]): one CTA per `(query tile, batch·head)`, as the
//!    forward; per key/value tile each warp recomputes `S = Q·Kᵀ`, `P =
//!    exp(S·scale - lse)`, `dP = dO·Vᵀ`, `dS = P ∘ (dP - D)` and accumulates
//!    `dQ += dS·K`. Every `dQ` row has one writer.
//! 3. **dK/dV** ([`build_dkdv`]): one CTA per `(key tile, batch·kv-head)`;
//!    it walks every query head of its group and every query tile at or
//!    after its keys, and per tile each warp (16 keys) computes `Sᵀ = K·Qᵀ`,
//!    `Pᵀ`, `dV += Pᵀ·dO`, `dPᵀ = V·dOᵀ`, `dSᵀ = Pᵀ ∘ (dPᵀ - D)`, `dK +=
//!    dSᵀ·Q`. Every `dK`/`dV` row has one writer, so grouped-query attention
//!    needs no expanded K/V and no group sum.
//!
//! # Gradient prescale
//!
//! `dO` reaches the tensor cores as f16. The backward is linear in `dO`, so
//! it is multiplied by an exact power of two `gs` before rounding (putting
//! the largest scaled magnitude in `[2^GRAD_SCALE_EXP, 2^(GRAD_SCALE_EXP+1))`,
//! see [`super::grad_scale_for_max`]) and the results by `1/gs` as they
//! leave the f32 accumulators; `D` is scaled by the same `gs` so `dP - D`
//! stays consistent. A power-of-two multiply moves only the exponent, so the
//! scaling rounds nothing itself.
//!
//! - In the dQ kernel each query row's `dS` row depends on that row's `dO`
//!   alone, so the scale is **per row**: every row's `dO` uses f16's full
//!   precision whatever the other rows hold.
//! - In the dK/dV kernel a product sums over query rows, so one scale must
//!   hold across the rows summed: it is **per batch and kv-head group**,
//!   from the largest `|dO|` over the group's query heads. Rows far below
//!   that maximum contribute proportionally little to `dK`/`dV`; 20 binades
//!   of f16's normal range sit below the scaled maximum.
//!
//! `dS` is clamped to f16's finite range before rounding (ordered compares,
//! so a NaN stays visible).

use super::fwd::{acc_to_a_frags, load_a_frags, mma_b_rows, mma_b_trans, Lane, TileMap};
use super::{
    f32_global, f32_shared, frag_shared, frag_ty, grad_scale_from_max_bits, io_global,
    load_seg_u32, stage_seg_tile, u16_global, u16_shared, u32_global, warp_tile_seg_minmax,
    CpAsyncTileMap, RowStride, G, F16_MAX, LOG2_E, SMEM_ROW_PAD,
};
use crate::kernels::storage::Storage;
use crate::kernel_ir::{
    AddressSpace, CmpOp, KernelIR, KirEdge, KirOp, KirTerminator, KirType, MmaOperandTy,
    SmemLayout, SmemRegion, VarId, SMEM_STATIC_BUDGET,
};

/// One backward variant: the problem (`head_dim`, `causal`) and the
/// tilings of the dQ kernel (`dq_warps` of 16 query rows, `dq_block_n` keys
/// per tile) and the dK/dV kernel (`dkdv_warps` of 16 keys, `dkdv_block_q`
/// queries per tile).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BwdConfig {
    pub head_dim: u32,
    pub causal: bool,
    pub dq_warps: u32,
    pub dq_block_n: u32,
    pub dkdv_warps: u32,
    pub dkdv_block_q: u32,
    /// How Q, K, V, O, dO, dQ, dK and dV are stored (see
    /// [`super::fwd::FwdConfig::io`]); `lse`, `D` and `gmax` stay f32.
    pub io: Storage,
    /// Heaviest-first grid order for the dQ and dK/dV kernels (causal only;
    /// see [`super::fwd::FwdConfig::lpt`] and [`super::grid_order`]).
    pub lpt: bool,
    /// Q, K, V, O, dO, dQ, dK and dV in the `[batch, seq, heads, head_dim]`
    /// layout (see [`super::fwd::FwdConfig::bshd`]); `lse`, `D` and `gmax`
    /// keep theirs. The pre-pass then takes `heads` too.
    pub bshd: bool,
    /// `.minnctapersm` of the dQ kernel: the CTAs per SM its registers must
    /// leave room for (0: ptxas chooses). See [`BwdConfig::default_min_ctas`].
    pub dq_min_ctas: u32,
    /// `.minnctapersm` of the dK/dV kernel (0: ptxas chooses).
    pub dkdv_min_ctas: u32,
    /// Tensor-core MMA operand type: `F16` (historical f32/f16 path with
    /// dynamic `dO` prescaling & `gmax` atomic max) or native `Bf16` (full
    /// f32 exponent range: atomic-free pre-pass, no prescaling, no `dS` clamp,
    /// and 4-warp / 2-CTA-per-SM low-register tiling at `head_dim = 128`).
    pub mma_ty: MmaOperandTy,
    /// Double-buffered `cp.async.cg` SMEM pipelining (active when
    /// `io == Storage::Bf16 && mma_ty == MmaOperandTy::Bf16`).
    pub pipelined: bool,
    /// Packed-sequence masking via a trailing `[batch, seq]` `u16`
    /// `segment_ids` parameter, with native warp-level tile-skip.
    pub packed: bool,
}

/// Warps per CTA of the pre-pass, and rows each warp reduces.
pub const PRE_WARPS: u32 = 8;
pub const PRE_ROWS_PER_WARP: u32 = 4;

impl BwdConfig {
    pub const HEAD_DIMS: [u32; 2] = [64, 128];

    /// The tilings the runtime launches (chosen by measurement, see
    /// `tc_attention_kernel_times` in nsl-runtime's `attention_tc.rs`).
    pub fn new(head_dim: u32, causal: bool) -> BwdConfig {
        // Measured on an RTX PRO 4500 (sm_120) at Coder-1B's shape (batch
        // 2, 32 heads, seq 2048, causal): head_dim 64 dQ 0.57 ms and dK/dV
        // 0.76 ms at 4 warps x 32, against 0.57-0.84 / 0.76-1.28 for the
        // other tilings of 4 or 8 warps x 32 / 64 / 128; head_dim 128 dQ
        // 0.60 ms and dK/dV 0.76 ms at 8 warps x 32.
        let (dq_warps, dq_block_n, dkdv_warps, dkdv_block_q) =
            if head_dim > 64 { (8, 32, 8, 32) } else { (4, 32, 4, 32) };
        BwdConfig {
            head_dim,
            causal,
            dq_warps,
            dq_block_n,
            dkdv_warps,
            dkdv_block_q,
            io: Storage::F32,
            lpt: false,
            bshd: false,
            dq_min_ctas: Self::default_min_ctas(head_dim),
            dkdv_min_ctas: Self::default_min_ctas(head_dim),
            mma_ty: MmaOperandTy::F16,
            pipelined: false,
            packed: false,
        }
    }

    /// The register bound the dQ and dK/dV kernels get by default for the
    /// historical F16 MMA tiling: 3 CTAs per SM at head_dim 64, none at 128.
    pub fn default_min_ctas(head_dim: u32) -> u32 {
        if head_dim > 64 { 0 } else { 3 }
    }

    /// Default CTA-per-SM bound for `(head_dim, mma_ty)`: 3 at hd=64, 2 at
    /// hd=128 under native BF16 MMA (4 warps = 128 threads, low-register
    /// streamed ldmatrix + zero prescale), 0 at hd=128 under F16 MMA.
    pub fn default_min_ctas_for(head_dim: u32, mma_ty: MmaOperandTy) -> u32 {
        if head_dim <= 64 {
            3
        } else if mma_ty == MmaOperandTy::Bf16 {
            2
        } else {
            0
        }
    }

    /// `_m<n>` when the dQ or dK/dV bound `n` is not the default, so a
    /// non-default kernel is told apart in traces.
    fn min_ctas_suffix(&self, n: u32) -> String {
        if n == Self::default_min_ctas_for(self.head_dim, self.mma_ty) {
            String::new()
        } else {
            format!("_m{n}")
        }
    }

    pub fn supported(head_dim: u32) -> bool {
        Self::HEAD_DIMS.contains(&head_dim)
    }

    fn tag(&self) -> String {
        format!("d{}_{}", self.head_dim, if self.causal { "causal" } else { "full" })
    }

    /// This variant with its activations and their gradients stored as `io`.
    pub fn with_io(self, io: Storage) -> BwdConfig {
        let pipelined = self.pipelined && io == Storage::Bf16 && self.mma_ty == MmaOperandTy::Bf16;
        BwdConfig { io, pipelined, ..self }
    }

    /// This variant with the heaviest-first grid order (a no-op without
    /// causal masking).
    pub fn with_lpt(self, on: bool) -> BwdConfig {
        BwdConfig { lpt: on && self.causal, ..self }
    }

    /// This variant with its operands in the `[b, s, h, d]` layout.
    pub fn with_bshd(self, on: bool) -> BwdConfig {
        BwdConfig { bshd: on, ..self }
    }

    /// This variant with the dQ kernel's registers bounded so that `n` CTAs
    /// fit on an SM (0: unbounded).
    pub fn with_dq_min_ctas(self, n: u32) -> BwdConfig {
        BwdConfig { dq_min_ctas: n, ..self }
    }

    /// This variant with the dK/dV kernel's registers bounded so that `n` CTAs
    /// fit on an SM (0: unbounded).
    pub fn with_dkdv_min_ctas(self, n: u32) -> BwdConfig {
        BwdConfig { dkdv_min_ctas: n, ..self }
    }

    /// This variant with MMA operand type `mma_ty`. At `head_dim = 128`,
    /// native `Bf16` MMA uses the low-register 4-warp (128-thread) tiling
    /// (`dQ`: 4×32 with SMEM-staged Q/dO, `dK/dV`: 4×16 with streamed ldmatrix)
    /// bounded to 2 CTAs/SM so registers stay `<= 168` with 0 spills.
    pub fn with_mma_ty(self, mma_ty: MmaOperandTy) -> BwdConfig {
        let pipelined = self.pipelined && self.io == Storage::Bf16 && mma_ty == MmaOperandTy::Bf16;
        if self.head_dim > 64 && mma_ty == MmaOperandTy::Bf16 {
            BwdConfig {
                dq_warps: 4,
                dq_block_n: 16,
                dkdv_warps: 4,
                dkdv_block_q: 16,
                dq_min_ctas: Self::default_min_ctas_for(self.head_dim, mma_ty),
                dkdv_min_ctas: Self::default_min_ctas_for(self.head_dim, mma_ty),
                mma_ty,
                pipelined,
                ..self
            }
        } else {
            BwdConfig {
                dq_min_ctas: Self::default_min_ctas_for(self.head_dim, mma_ty),
                dkdv_min_ctas: Self::default_min_ctas_for(self.head_dim, mma_ty),
                mma_ty,
                pipelined,
                ..self
            }
        }
    }

    /// This variant with double-buffered `cp.async` SMEM pipelining (active
    /// only when `io == Storage::Bf16 && mma_ty == MmaOperandTy::Bf16`).
    pub fn with_pipelined(self, on: bool) -> BwdConfig {
        let pipelined = on && self.io == Storage::Bf16 && self.mma_ty == MmaOperandTy::Bf16;
        BwdConfig { pipelined, ..self }
    }

    /// This variant with packed-sequence `segment_ids` masking and tile-skip.
    pub fn with_packed(self, on: bool) -> BwdConfig {
        BwdConfig { packed: on, ..self }
    }

    fn io_suffix(&self) -> &'static str {
        if self.io == Storage::Bf16 { "_bf16" } else { "" }
    }

    fn lpt_suffix(&self) -> &'static str {
        if self.lpt { "_lpt" } else { "" }
    }

    fn bshd_suffix(&self) -> &'static str {
        if self.bshd { "_bshd" } else { "" }
    }

    fn mma_suffix(&self) -> &'static str {
        if self.mma_ty == MmaOperandTy::Bf16 { "_bf16mma" } else { "" }
    }

    fn pipe_suffix(&self) -> &'static str {
        if self.pipelined { "_cpasync" } else { "" }
    }

    fn packed_suffix(&self) -> &'static str {
        if self.packed { "_packed" } else { "" }
    }

    /// The same problem with the pre-pass's (tiling-independent) identity.
    pub fn pre_only(head_dim: u32) -> BwdConfig {
        BwdConfig::new(head_dim, false)
    }

    fn row_words(&self) -> u32 {
        (self.head_dim + SMEM_ROW_PAD) / 2
    }

    // ── pre-pass ──

    pub fn pre_kernel_name(&self) -> String {
        format!(
            "nsl_flash_tc_bwd_pre_d{}{}{}{}",
            self.head_dim,
            self.io_suffix(),
            self.bshd_suffix(),
            self.mma_suffix(),
        )
    }

    pub fn pre_threads(&self) -> u32 {
        32 * PRE_WARPS
    }

    /// `[ceil(rows / rows per CTA), 1, 1]` for `rows = batch · heads · seq`.
    pub fn pre_grid(&self, rows: u32) -> [u32; 3] {
        [rows.div_ceil(PRE_WARPS * PRE_ROWS_PER_WARP), 1, 1]
    }

    /// F16 MMA: `dout, out, dvec, gmax, rows, seq` (+ `heads` if `bshd`).
    /// BF16 MMA omits `gmax` (atomic-free): `dout, out, dvec, rows, seq` (+ `heads` if `bshd`).
    pub fn pre_param_names() -> [&'static str; 6] {
        ["dout", "out", "dvec", "gmax", "rows", "seq"]
    }

    // ── dQ ──

    pub fn dq_kernel_name(&self) -> String {
        format!(
            "nsl_flash_tc_bwd_dq_{}_w{}_n{}{}{}{}{}{}{}{}",
            self.tag(),
            self.dq_warps,
            self.dq_block_n,
            self.io_suffix(),
            self.lpt_suffix(),
            self.bshd_suffix(),
            self.mma_suffix(),
            self.pipe_suffix(),
            self.packed_suffix(),
            self.min_ctas_suffix(self.dq_min_ctas)
        )
    }

    pub fn dq_block_m(&self) -> u32 {
        16 * self.dq_warps
    }

    pub fn dq_block_n(&self) -> u32 {
        self.dq_block_n
    }

    pub fn dq_threads(&self) -> u32 {
        32 * self.dq_warps
    }

    pub fn dq_grid(&self, batch: u32, heads: u32, seq: u32) -> [u32; 3] {
        super::grid_order(self.lpt, seq.div_ceil(self.dq_block_m()), batch * heads)
    }

    /// Dynamic shared-memory bytes required by the dQ launch (0 when static).
    pub fn dq_smem_bytes(&self) -> u32 {
        let layout = dq_layout(self);
        if layout.dynamic {
            layout.total_bytes().expect("dQ layout fits u32")
        } else {
            0
        }
    }

    /// `q, k, v, dout, lse, dvec, dq` device pointers, `seq, heads, kv_heads`
    /// u32, `scale` f32 (+ `seg_ids` u16 device pointer when `packed`).
    pub fn dq_param_names() -> [&'static str; 11] {
        ["q", "k", "v", "dout", "lse", "dvec", "dq", "seq", "heads", "kv_heads", "scale"]
    }

    // ── dK/dV ──

    pub fn dkdv_kernel_name(&self) -> String {
        format!(
            "nsl_flash_tc_bwd_dkdv_{}_w{}_q{}{}{}{}{}{}{}{}",
            self.tag(),
            self.dkdv_warps,
            self.dkdv_block_q,
            self.io_suffix(),
            self.lpt_suffix(),
            self.bshd_suffix(),
            self.mma_suffix(),
            self.pipe_suffix(),
            self.packed_suffix(),
            self.min_ctas_suffix(self.dkdv_min_ctas)
        )
    }

    pub fn dkdv_block_n(&self) -> u32 {
        16 * self.dkdv_warps
    }

    pub fn dkdv_block_q(&self) -> u32 {
        self.dkdv_block_q
    }

    pub fn dkdv_threads(&self) -> u32 {
        32 * self.dkdv_warps
    }

    pub fn dkdv_grid(&self, batch: u32, kv_heads: u32, seq: u32) -> [u32; 3] {
        super::grid_order(self.lpt, seq.div_ceil(self.dkdv_block_n()), batch * kv_heads)
    }

    /// The dK/dV kernel's dynamic shared memory, in bytes (the launch
    /// requests exactly this).
    pub fn dkdv_smem_bytes(&self) -> u32 {
        dkdv_layout(self).total_bytes().expect("the layout fits u32")
    }

    /// F16 MMA: `q, k, v, dout, lse, dvec, gmax, dk, dv, seq, heads, kv_heads, scale`
    /// (+ `seg_ids` when `packed`). BF16 MMA omits `gmax`.
    pub fn dkdv_param_names() -> [&'static str; 13] {
        ["q", "k", "v", "dout", "lse", "dvec", "gmax", "dk", "dv", "seq", "heads", "kv_heads", "scale"]
    }
}

fn dq_uses_smem_qdo(cfg: &BwdConfig) -> bool {
    cfg.head_dim > 64 && cfg.mma_ty == MmaOperandTy::Bf16
}

fn dq_layout(cfg: &BwdConfig) -> SmemLayout {
    let stages = if cfg.pipelined { 2 } else { 1 };
    let kv_tile_bytes = cfg.dq_block_n() * cfg.row_words() * 4;
    let fty = frag_ty(cfg.mma_ty);
    let mut regions = vec![
        SmemRegion { name: "k".into(), bytes: stages * kv_tile_bytes, align: 16, elem: fty.clone() },
        SmemRegion { name: "v".into(), bytes: stages * kv_tile_bytes, align: 16, elem: fty.clone() },
    ];
    if cfg.packed {
        regions.push(SmemRegion {
            name: "kv_seg".into(),
            bytes: cfg.dq_block_n() * 2,
            align: 16,
            elem: KirType::U16,
        });
    }
    if dq_uses_smem_qdo(cfg) {
        let q_tile_bytes = cfg.dq_block_m() * cfg.row_words() * 4;
        regions.push(SmemRegion { name: "q".into(), bytes: q_tile_bytes, align: 16, elem: fty.clone() });
        regions.push(SmemRegion { name: "do".into(), bytes: q_tile_bytes, align: 16, elem: fty });
    }
    let tmp = SmemLayout { regions, dynamic: false };
    let dynamic = tmp.total_bytes().is_none_or(|b| b > SMEM_STATIC_BUDGET);
    SmemLayout { dynamic, ..tmp }
}

// ─────────────────────────────── pre-pass ───────────────────────────────

/// Build the pre-pass for one head_dim (it does not depend on causality).
pub fn build_pre(cfg: BwdConfig) -> KernelIR {
    use KirType::U32;
    let hd = cfg.head_dim;
    let per_lane = hd / 32; // 2 or 4 consecutive elements
    let names = BwdConfig::pre_param_names();
    let need_gmax = cfg.mma_ty == MmaOperandTy::F16;
    let mut g = G::with_mma(&cfg.pre_kernel_name(), cfg.mma_ty);
    let dout = g.b.add_param(names[0], io_global(cfg.io), AddressSpace::Global);
    let out = g.b.add_param(names[1], io_global(cfg.io), AddressSpace::Global);
    let dvec = g.b.add_param(names[2], f32_global(), AddressSpace::Global);
    let gmax = need_gmax.then(|| g.b.add_param(names[3], u32_global(), AddressSpace::Global));
    let rows = g.b.add_param(names[4], U32, AddressSpace::Local);
    let seq = g.b.add_param(names[5], U32, AddressSpace::Local);
    let heads = cfg.bshd.then(|| g.b.add_param("heads", U32, AddressSpace::Local));
    g.b.set_workgroup_size([cfg.pre_threads(), 1, 1]);
    g.b.set_launch_bounds(cfg.pre_threads(), None);
    let entry = g.b.new_block();
    g.b.set_block(entry);

    let tid = g.var(U32);
    g.b.emit(KirOp::ThreadId(tid, 0));
    let ln = Lane::new(&mut g, tid);
    let cta = g.var(U32);
    g.b.emit(KirOp::BlockIdx(cta, 0));
    let per_cta = PRE_WARPS * PRE_ROWS_PER_WARP;
    let first = g.mul_u32c(cta, per_cta);
    let wfirst = {
        let w = g.mul_u32c(ln.warp, PRE_ROWS_PER_WARP);
        g.add(first, w)
    };
    let one = g.u32c(1);
    let rows_m1 = g.sub(rows, one);
    let lane_off = g.mul_u32c(ln.lane, per_lane);
    let zero_u = g.u32c(0);
    let lane0 = g.cmp(ln.lane, zero_u, CmpOp::Eq);
    for i in 0..PRE_ROWS_PER_WARP {
        let row = g.add_u32c(wfirst, i);
        let valid = g.cmp(row, rows, CmpOp::Lt);
        let rc = g.min(row, rows_m1);
        // Row rc is (batch·head, position) = (rc / seq, rc % seq) in `D`'s
        // order; its dO / O row in memory is rc itself (contiguous) or
        // (b · seq + s) · heads + h ([b, s, h, d]).
        let mem_row = match heads {
            None => rc,
            Some(heads) => {
                let bh = g.div(rc, seq);
                let pos = g.rem(rc, seq);
                let bi = g.div(bh, heads);
                let hh = g.rem(bh, heads);
                let bs = g.mul(bi, seq);
                let bs = g.add(bs, pos);
                let r = g.mul(bs, heads);
                g.add(r, hh)
            }
        };
        let off = {
            let r64 = g.cast(mem_row, KirType::U64);
            let hd64 = g.u64c(hd as u64);
            let ro = g.mul(r64, hd64);
            let lo = g.cast(lane_off, KirType::U64);
            g.add(ro, lo)
        };
        let pd = g.ptr(dout, off);
        let po = g.ptr(out, off);
        let dv = g.load_vec_f32(pd, per_lane as usize, AddressSpace::Global);
        let ov = g.load_vec_f32(po, per_lane as usize, AddressSpace::Global);
        let mut dot = g.mul(dv[0], ov[0]);
        let mut amax = need_gmax.then(|| g.abs(dv[0]));
        for e in 1..per_lane as usize {
            dot = g.fma(dv[e], ov[e], dot);
            if let Some(ref mut am) = amax {
                let a = g.abs(dv[e]);
                *am = g.max(*am, a);
            }
        }
        for m in [16u32, 8, 4, 2, 1] {
            let o = g.shfl_xor(dot, m);
            dot = g.add(dot, o);
            if let Some(ref mut am) = amax {
                let a = g.shfl_xor(*am, m);
                *am = g.max(*am, a);
            }
        }
        let w = g.and(valid, lane0);
        let pdv = g.ptr(dvec, rc);
        g.when(w, KirOp::Store(pdv, dot, AddressSpace::Global));
        if let (Some(gmax_ptr), Some(am)) = (gmax, amax) {
            let head = g.div(rc, seq);
            let bits = g.bitcast(am, U32);
            let pg = g.ptr(gmax_ptr, head);
            g.when(w, KirOp::AtomicMax(pg, bits, AddressSpace::Global));
        }
    }
    g.b.terminate(KirTerminator::Return);
    g.b.finalize()
}

// ─────────────────────────────── dQ ───────────────────────────────

/// Build one dQ variant.
pub fn build_dq(cfg: BwdConfig) -> KernelIR {
    use KirType::{F32, U32, U64};
    assert!(BwdConfig::supported(cfg.head_dim));
    let hd = cfg.head_dim;
    let bm = cfg.dq_block_m();
    let bn = cfg.dq_block_n();
    let rw = cfg.row_words();
    let n_dn = (hd / 8) as usize;
    let n_sn = (bn / 8) as usize;
    let names = BwdConfig::dq_param_names();
    let use_prescale = cfg.mma_ty == MmaOperandTy::F16;

    let mut g = G::with_mma(&cfg.dq_kernel_name(), cfg.mma_ty);
    let q = g.b.add_param(names[0], io_global(cfg.io), AddressSpace::Global);
    let k = g.b.add_param(names[1], io_global(cfg.io), AddressSpace::Global);
    let v = g.b.add_param(names[2], io_global(cfg.io), AddressSpace::Global);
    let dout = g.b.add_param(names[3], io_global(cfg.io), AddressSpace::Global);
    let lse = g.b.add_param(names[4], f32_global(), AddressSpace::Global);
    let dvec = g.b.add_param(names[5], f32_global(), AddressSpace::Global);
    let dq = g.b.add_param(names[6], io_global(cfg.io), AddressSpace::Global);
    let seq = g.b.add_param(names[7], U32, AddressSpace::Local);
    let heads = g.b.add_param(names[8], U32, AddressSpace::Local);
    let kv_heads = g.b.add_param(names[9], U32, AddressSpace::Local);
    let scale = g.b.add_param(names[10], F32, AddressSpace::Local);
    let seg_ids = cfg.packed.then(|| g.b.add_param("seg_ids", u16_global(), AddressSpace::Global));

    g.b.set_smem_layout(dq_layout(&cfg));
    g.b.set_workgroup_size([cfg.dq_threads(), 1, 1]);
    g.b.set_launch_bounds(cfg.dq_threads(), (cfg.dq_min_ctas > 0).then_some(cfg.dq_min_ctas));
    if hd > 64 && cfg.mma_ty == MmaOperandTy::Bf16 && cfg.dq_min_ctas >= 2 {
        g.b.set_max_registers(168);
    }

    let entry = g.b.new_block();
    g.b.set_block(entry);
    let smem_qdo = dq_uses_smem_qdo(&cfg);
    let fsh = frag_shared(cfg.mma_ty);
    let k_s = g.var(fsh.clone());
    g.b.emit(KirOp::SharedRegion { dst: k_s, region: 0 });
    let v_s = g.var(fsh.clone());
    g.b.emit(KirOp::SharedRegion { dst: v_s, region: 1 });
    let kv_seg_s = cfg.packed.then(|| {
        let d = g.var(u16_shared());
        g.b.emit(KirOp::SharedRegion { dst: d, region: 2 });
        d
    });
    let qdo_smem = smem_qdo.then(|| {
        let base_reg = if cfg.packed { 3 } else { 2 };
        let q_s = g.var(fsh.clone());
        g.b.emit(KirOp::SharedRegion { dst: q_s, region: base_reg });
        let do_s = g.var(fsh);
        g.b.emit(KirOp::SharedRegion { dst: do_s, region: base_reg + 1 });
        (q_s, do_s)
    });
    let tid = g.var(U32);
    g.b.emit(KirOp::ThreadId(tid, 0));
    let ln = Lane::new(&mut g, tid);
    let (qt_raw, bh) = super::tile_and_row(&mut g, cfg.lpt);
    let one = g.u32c(1);

    let n_qt = {
        let s = g.add_u32c(seq, bm - 1);
        let sh = g.u32c(bm.trailing_zeros());
        g.shr(s, sh)
    };
    let q_tile = if cfg.causal {
        let last = g.sub(n_qt, one);
        g.sub(last, qt_raw)
    } else {
        qt_raw
    };
    let q0 = g.mul_u32c(q_tile, bm);
    let b_idx = g.div(bh, heads);
    let h = g.rem(bh, heads);
    let group = g.div(heads, kv_heads);
    let kvh = g.div(h, group);
    let kvb = g.mul(b_idx, kv_heads);
    let kv_bh = g.add(kvb, kvh);

    let seq64 = g.cast(seq, U64);
    let hd64 = g.u64c(hd as u64);
    let head_elems = g.mul(seq64, hd64);
    let bh64 = g.cast(bh, U64);
    let kvbh64 = g.cast(kv_bh, U64);
    let (q_off, kv_off, q_rs, kv_rs) = if cfg.bshd {
        let (qo, qrs) = super::bshd_head(&mut g, b_idx, h, heads, seq64, hd);
        let (ko, krs) = super::bshd_head(&mut g, b_idx, kvh, kv_heads, seq64, hd);
        (qo, ko, qrs, krs)
    } else {
        let qo = g.mul(bh64, head_elems);
        let ko = g.mul(kvbh64, head_elems);
        (qo, ko, RowStride::Const(hd), RowStride::Const(hd))
    };
    let row_off = g.mul(bh64, seq64);
    let q_base = g.ptr(q, q_off);
    let do_base = g.ptr(dout, q_off);
    let dq_base = g.ptr(dq, q_off);
    let k_base = g.ptr(k, kv_off);
    let v_base = g.ptr(v, kv_off);
    let lse_base = g.ptr(lse, row_off);
    let dvec_base = g.ptr(dvec, row_off);

    let seq_m1 = g.sub(seq, one);
    let wrow0 = {
        let w16 = g.mul_u32c(ln.warp, 16);
        g.add(q0, w16)
    };
    let r_lo = g.add(wrow0, ln.lr);
    let r_hi = g.add_u32c(r_lo, 8);
    let r_lo_c = g.min(r_lo, seq_m1);
    let r_hi_c = g.min(r_hi, seq_m1);
    let rows = [r_lo, r_hi];
    let rows_c = [r_lo_c, r_hi_c];

    let packed_q = seg_ids.map(|sptr| {
        let b64 = g.cast(b_idx, U64);
        let boff = g.mul(b64, seq64);
        let sbase = g.ptr(sptr, boff);
        let q_seg_lo = load_seg_u32(&mut g, sbase, r_lo_c, AddressSpace::Global);
        let q_seg_hi = load_seg_u32(&mut g, sbase, r_hi_c, AddressSpace::Global);
        let max_sent = g.u32c(u32::MAX);
        let min_sent = g.u32c(0);
        let lo_v = g.cmp(r_lo, seq, CmpOp::Lt);
        let hi_v = g.cmp(r_hi, seq, CmpOp::Lt);
        let lo_min = g.sel(lo_v, q_seg_lo, max_sent);
        let hi_min = g.sel(hi_v, q_seg_hi, max_sent);
        let lo_max = g.sel(lo_v, q_seg_lo, min_sent);
        let hi_max = g.sel(hi_v, q_seg_hi, min_sent);
        let wmin = g.min(lo_min, hi_min);
        let wmax = g.max(lo_max, hi_max);
        let wmin = g.warp_reduce(wmin, KirOp::Min);
        let wmax = g.warp_reduce(wmax, KirOp::Max);
        (sbase, [q_seg_lo, q_seg_hi], wmin, wmax)
    });

    let l2e = g.f32c(LOG2_E);
    let sl2 = g.mul(scale, l2e);
    let (qa, doa, gs_opt, ginv_opt, qdo_a_smem) = if let Some((q_s, do_s)) = qdo_smem {
        // Stage Q and dO once into SMEM so hd=128 frees 64 A-fragment regs.
        if cfg.pipelined {
            let atm_q = CpAsyncTileMap::new(&mut g, tid, hd, bm, cfg.dq_threads(), rw);
            atm_q.stage_async(&mut g, q_s, q_base, q0, seq, seq_m1, q_rs, rw, None);
            atm_q.stage_async(&mut g, do_s, do_base, q0, seq, seq_m1, q_rs, rw, None);
            g.cp_async_commit();
            g.cp_async_wait(0);
        } else {
            let tm_q = TileMap::new(&mut g, tid, hd, bm, cfg.dq_threads());
            let qv = tm_q.load(&mut g, q_base, q0, seq, seq_m1, q_rs, None);
            tm_q.store(&mut g, q_s, &qv, rw);
            let dov = tm_q.load(&mut g, do_base, q0, seq, seq_m1, q_rs, None);
            tm_q.store(&mut g, do_s, &dov, rw);
        }
        let r2 = ln.ldm_rows2_off(&mut g, rw);
        let wr = g.mul_u32c(ln.warp, 16 * rw);
        let a_off = g.add(r2, wr);
        let q_a = g.ptr(q_s, a_off);
        let do_a = g.ptr(do_s, a_off);
        (Vec::new(), Vec::new(), None, None, Some((q_a, do_a)))
    } else {
        let qa = load_a_frags(&mut g, q_base, r_lo_c, r_hi_c, ln.lc, hd, q_rs, None);
        // dO rows: under F16 MMA compute per-row power-of-two prescale; under
        // native BF16 MMA load directly with no prescaling.
        let (doa, gs_opt, ginv_opt) = if use_prescale {
            let raw = load_raw_rows(&mut g, do_base, r_lo_c, r_hi_c, ln.lc, hd, q_rs);
            let mut gs = [0; 2];
            let mut ginv = [0; 2];
            for half in 0..2 {
                let vals: Vec<VarId> = raw
                    .iter()
                    .flat_map(|t| [t[half], t[half + 2]])
                    .flat_map(|(x, y)| [x, y])
                    .collect();
                let abs: Vec<VarId> = vals.iter().map(|&x| g.abs(x)).collect();
                let m = g.max_all(&abs);
                let m = g.quad_reduce(m, KirOp::Max);
                let bits = g.bitcast(m, U32);
                let (s, i) = grad_scale_from_max_bits(&mut g, bits);
                gs[half] = s;
                ginv[half] = i;
            }
            let frags: Vec<[VarId; 4]> = raw
                .iter()
                .map(|t| {
                    let mut f = [0; 4];
                    for (r, &(x0, x1)) in t.iter().enumerate() {
                        let s = gs[r % 2];
                        let a = g.mul(x0, s);
                        let b = g.mul(x1, s);
                        f[r] = g.pack(a, b);
                    }
                    f
                })
                .collect();
            (frags, Some(gs), Some(ginv))
        } else {
            let frags = load_a_frags(&mut g, do_base, r_lo_c, r_hi_c, ln.lc, hd, q_rs, None);
            (frags, None, None)
        };
        (qa, doa, gs_opt, ginv_opt, None)
    };
    // Per row: -lse·log2 e and D (scaled by gs under F16 MMA).
    let mut neg_lse2 = [0; 2];
    let mut dsc = [0; 2];
    for half in 0..2 {
        let pl = g.ptr(lse_base, rows_c[half]);
        let lv = g.load(pl, AddressSpace::Global);
        let l2 = g.mul(lv, l2e);
        neg_lse2[half] = g.neg(l2);
        let pd = g.ptr(dvec_base, rows_c[half]);
        let dv = g.load(pd, AddressSpace::Global);
        dsc[half] = match gs_opt {
            Some(gs) => g.mul(dv, gs[half]),
            None => dv,
        };
    }

    let kv_end = if cfg.causal {
        let e = g.add_u32c(q0, bm);
        g.min(e, seq)
    } else {
        seq
    };
    let n_kv = {
        let e = g.add_u32c(kv_end, bn - 1);
        let sh = g.u32c(bn.trailing_zeros());
        g.shr(e, sh)
    };
    let n_kv_m1 = g.sub(n_kv, one);

    let tm = (!cfg.pipelined).then(|| TileMap::new(&mut g, tid, hd, bn, cfg.dq_threads()));
    let cols4 = ln.ldm_cols4_off(&mut g, rw);
    let rows2 = ln.ldm_rows2_off(&mut g, rw);
    let k_rows = g.ptr(k_s, cols4);
    let k_trans = g.ptr(k_s, rows2);
    let v_rows = g.ptr(v_s, cols4);
    let key_lane = g.mul_u32c(ln.lc, 2);
    let neg_inf = g.f32c(f32::NEG_INFINITY);
    let zero_f = g.f32c(0.0);
    let warp_last_row = g.add_u32c(wrow0, 15);
    let zero_u = g.u32c(0);

    let dq_acc = if cfg.pipelined {
        // ── Double-buffered cp.async path ──
        let atm = CpAsyncTileMap::new(&mut g, tid, hd, bn, cfg.dq_threads(), rw);
        let stage_words = bn * rw;
        let has0 = g.cmp(zero_u, n_kv, CmpOp::Lt);
        atm.stage_async(&mut g, k_s, k_base, zero_u, seq, seq_m1, kv_rs, rw, Some(has0));
        atm.stage_async(&mut g, v_s, v_base, zero_u, seq, seq_m1, kv_rs, rw, Some(has0));
        g.cp_async_commit();

        let header = g.b.new_block();
        let body = g.b.new_block();
        let exit = g.b.new_block();
        let j = g.b.add_block_param(header, U32);
        let buf = g.b.add_block_param(header, U32);
        let dq_acc: Vec<[VarId; 4]> = (0..n_dn)
            .map(|_| {
                [
                    g.b.add_block_param(header, F32),
                    g.b.add_block_param(header, F32),
                    g.b.add_block_param(header, F32),
                    g.b.add_block_param(header, F32),
                ]
            })
            .collect();
        let mut init = vec![zero_u, zero_u];
        init.extend(std::iter::repeat_n(zero_f, n_dn * 4));
        g.b.terminate(KirTerminator::Branch(KirEdge::with(header, init)));

        g.b.set_block(header);
        let done = g.cmp(j, n_kv, CmpOp::Ge);
        g.b.terminate(KirTerminator::CondBranch(done, KirEdge::to(exit), KirEdge::to(body)));

        g.b.set_block(body);
        g.b.emit(KirOp::Barrier);
        let j1 = g.add(j, one);
        let has_next = g.cmp(j1, n_kv, CmpOp::Lt);
        let buf_next = g.xor(buf, one);
        let next_off = g.mul_u32c(buf_next, stage_words);
        let k_next = g.ptr(k_s, next_off);
        let v_next = g.ptr(v_s, next_off);
        let jn = g.min(j1, n_kv_m1);
        let kvn = g.mul_u32c(jn, bn);
        atm.stage_async(&mut g, k_next, k_base, kvn, seq, seq_m1, kv_rs, rw, Some(has_next));
        atm.stage_async(&mut g, v_next, v_base, kvn, seq, seq_m1, kv_rs, rw, Some(has_next));
        g.cp_async_commit();
        g.cp_async_wait(1);
        let kv0 = g.mul_u32c(j, bn);
        if let (Some(seg_s), Some((sbase, _, _, _))) = (kv_seg_s, packed_q) {
            stage_seg_tile(&mut g, seg_s, sbase, kv0, seq_m1, tid, bn);
        }
        g.b.emit(KirOp::Barrier);

        let cur_off = g.mul_u32c(buf, stage_words);
        let k_rows_cur = g.ptr(k_rows, cur_off);
        let k_trans_cur = g.ptr(k_trans, cur_off);
        let v_rows_cur = g.ptr(v_rows, cur_off);
        let flat: Vec<VarId> = dq_acc.iter().flatten().copied().collect();
        let next_args = |acc: &[VarId]| -> Vec<VarId> {
            let mut a = vec![j1, buf_next];
            a.extend_from_slice(acc);
            a
        };

        emit_dq_tile_dispatch(
            &mut g,
            cfg,
            &qa,
            &doa,
            qdo_a_smem,
            &dq_acc,
            neg_lse2,
            dsc,
            k_rows_cur,
            k_trans_cur,
            v_rows_cur,
            rw,
            n_sn,
            sl2,
            kv0,
            key_lane,
            rows,
            wrow0,
            warp_last_row,
            seq,
            neg_inf,
            zero_f,
            use_prescale,
            ln.lane,
            kv_seg_s,
            packed_q.map(|(_, qs, wmin, wmax)| (qs, wmin, wmax)),
            header,
            &flat,
            &next_args,
        );

        g.b.set_block(exit);
        g.cp_async_wait(0);
        dq_acc
    } else {
        // ── Register-prefetched TileMap path (golden-pinned for f32/f16) ──
        let tm = tm.expect("TileMap built when !pipelined");
        let pf_k0 = tm.load(&mut g, k_base, zero_u, seq, seq_m1, kv_rs, None);
        let pf_v0 = tm.load(&mut g, v_base, zero_u, seq, seq_m1, kv_rs, None);

        let header = g.b.new_block();
        let body = g.b.new_block();
        let exit = g.b.new_block();
        let j = g.b.add_block_param(header, U32);
        let dq_acc: Vec<[VarId; 4]> = (0..n_dn)
            .map(|_| {
                [
                    g.b.add_block_param(header, F32),
                    g.b.add_block_param(header, F32),
                    g.b.add_block_param(header, F32),
                    g.b.add_block_param(header, F32),
                ]
            })
            .collect();
        let pf_k: Vec<VarId> = (0..pf_k0.len()).map(|_| g.b.add_block_param(header, F32)).collect();
        let pf_v: Vec<VarId> = (0..pf_v0.len()).map(|_| g.b.add_block_param(header, F32)).collect();
        let mut init = vec![zero_u];
        init.extend(std::iter::repeat_n(zero_f, n_dn * 4));
        init.extend(&pf_k0);
        init.extend(&pf_v0);
        g.b.terminate(KirTerminator::Branch(KirEdge::with(header, init)));

        g.b.set_block(header);
        let done = g.cmp(j, n_kv, CmpOp::Ge);
        g.b.terminate(KirTerminator::CondBranch(done, KirEdge::to(exit), KirEdge::to(body)));

        g.b.set_block(body);
        g.b.emit(KirOp::Barrier);
        tm.store(&mut g, k_s, &pf_k, rw);
        tm.store(&mut g, v_s, &pf_v, rw);
        let packed_kv0 = if let (Some(seg_s), Some((sbase, _, _, _))) = (kv_seg_s, packed_q) {
            let k0 = g.mul_u32c(j, bn);
            stage_seg_tile(&mut g, seg_s, sbase, k0, seq_m1, tid, bn);
            Some(k0)
        } else {
            None
        };
        g.b.emit(KirOp::Barrier);
        let j1 = g.add(j, one);
        let jn = g.min(j1, n_kv_m1);
        let kvn = g.mul_u32c(jn, bn);
        let nk = tm.load(&mut g, k_base, kvn, seq, seq_m1, kv_rs, None);
        let nv = tm.load(&mut g, v_base, kvn, seq, seq_m1, kv_rs, None);
        let kv0 = packed_kv0.unwrap_or_else(|| g.mul_u32c(j, bn));
        let flat: Vec<VarId> = dq_acc.iter().flatten().copied().collect();
        let next_args = |acc: &[VarId]| -> Vec<VarId> {
            let mut a = vec![j1];
            a.extend_from_slice(acc);
            a.extend(&nk);
            a.extend(&nv);
            a
        };

        emit_dq_tile_dispatch(
            &mut g,
            cfg,
            &qa,
            &doa,
            qdo_a_smem,
            &dq_acc,
            neg_lse2,
            dsc,
            k_rows,
            k_trans,
            v_rows,
            rw,
            n_sn,
            sl2,
            kv0,
            key_lane,
            rows,
            wrow0,
            warp_last_row,
            seq,
            neg_inf,
            zero_f,
            use_prescale,
            ln.lane,
            kv_seg_s,
            packed_q.map(|(_, qs, wmin, wmax)| (qs, wmin, wmax)),
            header,
            &flat,
            &next_args,
        );

        g.b.set_block(exit);
        dq_acc
    };

    // dQ = scale · (1/gs) · acc  (or scale · acc under BF16 MMA)
    let c2 = g.mul_u32c(ln.lc, 2);
    for half in 0..2 {
        let f = match ginv_opt {
            Some(ginv) => g.mul(scale, ginv[half]),
            None => scale,
        };
        let valid = g.cmp(rows[half], seq, CmpOp::Lt);
        let roff = q_rs.off(&mut g, rows[half]);
        let roff = g.add(roff, c2);
        let prow = g.ptr(dq_base, roff);
        for (n, acc) in dq_acc.iter().enumerate() {
            let x0 = g.mul(acc[half * 2], f);
            let x1 = g.mul(acc[half * 2 + 1], f);
            let p = g.ptr_c(prow, n as u32 * 8);
            let vals = g.narrow_to(p, vec![x0, x1]);
            g.when(valid, KirOp::StoreVec { ptr: p, vals, space: AddressSpace::Global });
        }
    }
    g.b.terminate(KirTerminator::Return);
    g.b.finalize()
}

#[allow(clippy::too_many_arguments)]
fn emit_dq_tile_dispatch(
    g: &mut G,
    cfg: BwdConfig,
    qa: &[[VarId; 4]],
    doa: &[[VarId; 4]],
    qdo_a_smem: Option<(VarId, VarId)>,
    dq_acc: &[[VarId; 4]],
    neg_lse2: [VarId; 2],
    dsc: [VarId; 2],
    k_rows: VarId,
    k_trans: VarId,
    v_rows: VarId,
    rw: u32,
    n_sn: usize,
    sl2: VarId,
    kv0: VarId,
    key_lane: VarId,
    rows: [VarId; 2],
    wrow0: VarId,
    warp_last_row: VarId,
    seq: VarId,
    neg_inf: VarId,
    zero_f: VarId,
    clamp_ds: bool,
    lane: VarId,
    kv_seg_s: Option<VarId>,
    packed_q: Option<([VarId; 2], VarId, VarId)>,
    header: u32,
    flat: &[VarId],
    next_args: &dyn Fn(&[VarId]) -> Vec<VarId>,
) {
    let hd = cfg.head_dim;
    let bn = cfg.dq_block_n();
    let kv_last = g.add_u32c(kv0, bn - 1);
    let kv_end_tile = g.add_u32c(kv0, bn);
    let tail = g.cmp(kv_end_tile, seq, CmpOp::Gt);
    let mut needs_mask = if cfg.causal {
        let diag = g.cmp(kv_last, wrow0, CmpOp::Gt);
        g.or(diag, tail)
    } else {
        tail
    };
    let masked_blk = g.b.new_block();
    let plain_blk = g.b.new_block();
    let mut skip_opt = if cfg.causal {
        Some(g.cmp(kv0, warp_last_row, CmpOp::Gt))
    } else {
        None
    };

    if let (Some(seg_s), Some((_, wq_min, wq_max))) = (kv_seg_s, packed_q) {
        let (kv_min, kv_max) = warp_tile_seg_minmax(g, seg_s, kv0, seq, lane, bn);
        let below = g.cmp(kv_max, wq_min, CmpOp::Lt);
        let above = g.cmp(kv_min, wq_max, CmpOp::Gt);
        let seg_disjoint = g.or(below, above);
        skip_opt = Some(match skip_opt {
            Some(cskip) => g.or(cskip, seg_disjoint),
            None => seg_disjoint,
        });
        let kv_uniform = g.cmp(kv_min, kv_max, CmpOp::Eq);
        let q_uniform = g.cmp(wq_min, wq_max, CmpOp::Eq);
        let same_id = g.cmp(kv_min, wq_min, CmpOp::Eq);
        let u2 = g.and(kv_uniform, q_uniform);
        let all_same = g.and(u2, same_id);
        let seg_diff = g.var(KirType::Bool);
        g.b.emit(KirOp::Not(seg_diff, all_same));
        needs_mask = g.or(needs_mask, seg_diff);
    }

    if let Some(skip) = skip_opt {
        let check = g.b.new_block();
        g.b.terminate(KirTerminator::CondBranch(skip, KirEdge::with(header, next_args(flat)), KirEdge::to(check)));
        g.b.set_block(check);
    }
    g.b.terminate(KirTerminator::CondBranch(needs_mask, KirEdge::to(masked_blk), KirEdge::to(plain_blk)));

    for (blk, masked) in [(masked_blk, true), (plain_blk, false)] {
        g.b.set_block(blk);
        let z = zero_f;
        // S = Q·Kᵀ, masked.
        let mut s: Vec<[VarId; 4]> = vec![[z, z, z, z]; n_sn];
        if let Some((q_a, _)) = qdo_a_smem {
            mma_b_rows_smem_a(g, &mut s, q_a, k_rows, hd, rw);
        } else {
            mma_b_rows(g, &mut s, qa, k_rows, rw);
        }
        if masked {
            mask_scores(
                g,
                &mut s,
                kv0,
                key_lane,
                rows,
                seq,
                cfg.causal,
                neg_inf,
                kv_seg_s,
                packed_q.map(|(qs, _, _)| qs),
            );
        }
        // P = 2^(S·sl2 - lse·log2 e).
        for acc in s.iter_mut() {
            for (idx, slot) in acc.iter_mut().enumerate() {
                let arg = g.fma(*slot, sl2, neg_lse2[idx / 2]);
                *slot = g.exp2(arg);
            }
        }
        // dP = dO·Vᵀ (scaled by gs per row under F16 MMA).
        let mut dp: Vec<[VarId; 4]> = vec![[z, z, z, z]; n_sn];
        if let Some((_, do_a)) = qdo_a_smem {
            mma_b_rows_smem_a(g, &mut dp, do_a, v_rows, hd, rw);
        } else {
            mma_b_rows(g, &mut dp, doa, v_rows, rw);
        }
        // dS = P ∘ (dP - D), clamped to f16's range under F16 MMA.
        let dsa = if clamp_ds {
            let ds: Vec<[VarId; 4]> = s
                .iter()
                .zip(&dp)
                .map(|(p, d)| {
                    let mut out = [0; 4];
                    for idx in 0..4 {
                        let t = g.sub(d[idx], dsc[idx / 2]);
                        let x = g.mul(p[idx], t);
                        out[idx] = clamp_f16(g, x);
                    }
                    out
                })
                .collect();
            acc_to_a_frags(g, &ds)
        } else {
            // Stream pair packing to minimize live register footprint.
            (0..n_sn / 2)
                .map(|u| {
                    let mut pair = [[0; 4]; 2];
                    for (k, row) in pair.iter_mut().enumerate() {
                        let n = 2 * u + k;
                        for idx in 0..4 {
                            let t = g.sub(dp[n][idx], dsc[idx / 2]);
                            row[idx] = g.mul(s[n][idx], t);
                        }
                    }
                    [
                        g.pack(pair[0][0], pair[0][1]),
                        g.pack(pair[0][2], pair[0][3]),
                        g.pack(pair[1][0], pair[1][1]),
                        g.pack(pair[1][2], pair[1][3]),
                    ]
                })
                .collect()
        };
        let mut acc = dq_acc.to_vec();
        mma_b_trans(g, &mut acc, &dsa, k_trans, rw);
        let flat_new: Vec<VarId> = acc.into_iter().flatten().collect();
        g.b.terminate(KirTerminator::Branch(KirEdge::with(header, next_args(&flat_new))));
    }
}

/// The raw f32 values a lane holds of rows `lo`/`hi` (`rs` apart) in m16k16
/// A-fragment order: per k-step, registers 0..4 as `(x, x+1)` pairs (`[lo
/// c, hi c, lo c+8, hi c+8]`).
fn load_raw_rows(
    g: &mut G,
    base: VarId,
    row_lo: VarId,
    row_hi: VarId,
    lc: VarId,
    head_dim: u32,
    rs: RowStride,
) -> Vec<[(VarId, VarId); 4]> {
    let lo_off = rs.off(g, row_lo);
    let hi_off = rs.off(g, row_hi);
    let c2 = g.mul_u32c(lc, 2);
    let lo_off = g.add(lo_off, c2);
    let hi_off = g.add(hi_off, c2);
    let p_lo = g.ptr(base, lo_off);
    let p_hi = g.ptr(base, hi_off);
    (0..head_dim / 16)
        .map(|t| {
            let mut regs = [(0, 0); 4];
            for (r, (p, col)) in [(p_lo, 0u32), (p_hi, 0), (p_lo, 8), (p_hi, 8)].into_iter().enumerate() {
                let pp = g.ptr_c(p, 16 * t + col);
                let v = g.load_vec_f32(pp, 2, AddressSpace::Global);
                regs[r] = (v[0], v[1]);
            }
            regs
        })
        .collect()
}

/// `x` saturated at ±65504 with ordered compares (a NaN stays NaN).
fn clamp_f16(g: &mut G, x: VarId) -> VarId {
    let hi = g.f32c(F16_MAX);
    let lo = g.f32c(-F16_MAX);
    let over = g.cmp(x, hi, CmpOp::Gt);
    let x = g.sel(over, hi, x);
    let under = g.cmp(x, lo, CmpOp::Lt);
    g.sel(under, lo, x)
}

/// Score-shaped masking for a tile whose keys start at `kv0`: a lane's
/// element `(row, kv0 + 8n + key_lane + e)` becomes `-inf` when the key is
/// at or past `seq`, (causal) after the row, or (packed) in a different segment.
#[allow(clippy::too_many_arguments)]
fn mask_scores(
    g: &mut G,
    s: &mut [[VarId; 4]],
    kv0: VarId,
    key_lane: VarId,
    rows: [VarId; 2],
    seq: VarId,
    causal: bool,
    neg_inf: VarId,
    kv_seg_s: Option<VarId>,
    q_segs: Option<[VarId; 2]>,
) {
    let key0 = g.add(kv0, key_lane);
    for (n, acc) in s.iter_mut().enumerate() {
        for e in 0..2u32 {
            let key = g.add_u32c(key0, n as u32 * 8 + e);
            let oob = g.cmp(key, seq, CmpOp::Ge);
            let k_seg = kv_seg_s.map(|seg_s| {
                let local_k = g.add_u32c(key_lane, n as u32 * 8 + e);
                load_seg_u32(g, seg_s, local_k, AddressSpace::Shared)
            });
            for (half, &row) in rows.iter().enumerate() {
                let idx = half * 2 + e as usize;
                let mut dead = if causal {
                    let future = g.cmp(key, row, CmpOp::Gt);
                    g.or(future, oob)
                } else {
                    oob
                };
                if let (Some(ks), Some(qs)) = (k_seg, q_segs) {
                    let diff = g.cmp(qs[half], ks, CmpOp::Ne);
                    dead = g.or(dead, diff);
                }
                acc[idx] = g.sel(dead, neg_inf, acc[idx]);
            }
        }
    }
}

/// Streamed `acc[n] += A · Bᵀ` where `A` lives in shared memory at `a_base`
/// (`rows2_off + 16*warp*rw`): streams 1 k-step at a time (4 A-frag regs +
/// 2 B-frag regs via `ldmatrix.x2` = 6 regs total vs 32+4 preloaded), keeping
/// `head_dim = 128` backward at `<= 168` registers with 0 spill bytes.
fn mma_b_rows_smem_a(
    g: &mut G,
    acc: &mut [[VarId; 4]],
    a_base: VarId,
    b_base: VarId,
    head_dim: u32,
    row_words: u32,
) {
    for t in 0..head_dim / 16 {
        let a = g_ldm_a(g, a_base, t * 8);
        for (n, slot) in acc.iter_mut().enumerate() {
            let addr = g.ptr_c(b_base, n as u32 * 8 * row_words + t * 8);
            let b = g.ldmatrix_x2(addr, false);
            *slot = g.mma(a, b, *slot);
        }
    }
}

// ─────────────────────────────── dK/dV ───────────────────────────────

fn dkdv_layout(cfg: &BwdConfig) -> SmemLayout {
    let rw = cfg.row_words();
    let bn = cfg.dkdv_block_n();
    let bq = cfg.dkdv_block_q();
    let stages = if cfg.pipelined { 2 } else { 1 };
    let fty = frag_ty(cfg.mma_ty);
    let mut regions = vec![
        SmemRegion { name: "k".into(), bytes: bn * rw * 4, align: 16, elem: fty.clone() },
        SmemRegion { name: "v".into(), bytes: bn * rw * 4, align: 16, elem: fty.clone() },
        SmemRegion { name: "q".into(), bytes: stages * bq * rw * 4, align: 16, elem: fty.clone() },
        SmemRegion { name: "do".into(), bytes: stages * bq * rw * 4, align: 16, elem: fty },
        SmemRegion { name: "neg_lse2".into(), bytes: bq * 4, align: 16, elem: KirType::F32 },
        SmemRegion { name: "dsc".into(), bytes: bq * 4, align: 16, elem: KirType::F32 },
    ];
    if cfg.packed {
        regions.push(SmemRegion {
            name: "q_seg".into(),
            bytes: bq * 2,
            align: 16,
            elem: KirType::U16,
        });
    }
    SmemLayout { regions, dynamic: true }
}

/// Build one dK/dV variant.
pub fn build_dkdv(cfg: BwdConfig) -> KernelIR {
    use KirType::{F32, U32, U64};
    assert!(BwdConfig::supported(cfg.head_dim));
    let hd = cfg.head_dim;
    let bn = cfg.dkdv_block_n();
    let bq = cfg.dkdv_block_q();
    let rw = cfg.row_words();
    let n_dn = (hd / 8) as usize;
    let n_qn = (bq / 8) as usize;
    let threads = cfg.dkdv_threads();
    let names = BwdConfig::dkdv_param_names();
    let use_prescale = cfg.mma_ty == MmaOperandTy::F16;

    let mut g = G::with_mma(&cfg.dkdv_kernel_name(), cfg.mma_ty);
    let q = g.b.add_param(names[0], io_global(cfg.io), AddressSpace::Global);
    let k = g.b.add_param(names[1], io_global(cfg.io), AddressSpace::Global);
    let v = g.b.add_param(names[2], io_global(cfg.io), AddressSpace::Global);
    let dout = g.b.add_param(names[3], io_global(cfg.io), AddressSpace::Global);
    let lse = g.b.add_param(names[4], f32_global(), AddressSpace::Global);
    let dvec = g.b.add_param(names[5], f32_global(), AddressSpace::Global);
    let gmax = use_prescale.then(|| g.b.add_param(names[6], u32_global(), AddressSpace::Global));
    let dk = g.b.add_param(names[7], io_global(cfg.io), AddressSpace::Global);
    let dv = g.b.add_param(names[8], io_global(cfg.io), AddressSpace::Global);
    let seq = g.b.add_param(names[9], U32, AddressSpace::Local);
    let heads = g.b.add_param(names[10], U32, AddressSpace::Local);
    let kv_heads = g.b.add_param(names[11], U32, AddressSpace::Local);
    let scale = g.b.add_param(names[12], F32, AddressSpace::Local);
    let seg_ids = cfg.packed.then(|| g.b.add_param("seg_ids", u16_global(), AddressSpace::Global));

    g.b.set_smem_layout(dkdv_layout(&cfg));
    g.b.set_workgroup_size([threads, 1, 1]);
    g.b.set_launch_bounds(threads, (cfg.dkdv_min_ctas > 0).then_some(cfg.dkdv_min_ctas));
    if hd > 64 && cfg.mma_ty == MmaOperandTy::Bf16 && cfg.dkdv_min_ctas >= 2 {
        g.b.set_max_registers(168);
    }

    let entry = g.b.new_block();
    g.b.set_block(entry);
    let reg = |g: &mut G, i: u32, ty: KirType| {
        let d = g.var(ty);
        g.b.emit(KirOp::SharedRegion { dst: d, region: i });
        d
    };
    let fsh = frag_shared(cfg.mma_ty);
    let k_s = reg(&mut g, 0, fsh.clone());
    let v_s = reg(&mut g, 1, fsh.clone());
    let q_s = reg(&mut g, 2, fsh.clone());
    let do_s = reg(&mut g, 3, fsh);
    let lse_s = reg(&mut g, 4, f32_shared());
    let dsc_s = reg(&mut g, 5, f32_shared());
    let q_seg_s = cfg.packed.then(|| reg(&mut g, 6, u16_shared()));

    let tid = g.var(U32);
    g.b.emit(KirOp::ThreadId(tid, 0));
    let ln = Lane::new(&mut g, tid);
    let (kt, bkv) = super::tile_and_row(&mut g, cfg.lpt);
    let one = g.u32c(1);
    let k0 = g.mul_u32c(kt, bn);
    let b_idx = g.div(bkv, kv_heads);
    let kvh = g.rem(bkv, kv_heads);
    let group = g.div(heads, kv_heads);
    // first query head of the group, as a batch·head index
    let bh_first = {
        let bhd = g.mul(b_idx, heads);
        let kg = g.mul(kvh, group);
        g.add(bhd, kg)
    };

    let seq64 = g.cast(seq, U64);
    let hd64 = g.u64c(hd as u64);
    let head_elems = g.mul(seq64, hd64);
    let bkv64 = g.cast(bkv, U64);
    // [b, s, h, d]: this kv head's base and stride, and the batch's first
    // query row (`b · seq · heads`) and the query row stride.
    let (kv_off, kv_rs, q_lay) = if cfg.bshd {
        let (ko, krs) = super::bshd_head(&mut g, b_idx, kvh, kv_heads, seq64, hd);
        let b64 = g.cast(b_idx, U64);
        let heads64 = g.cast(heads, U64);
        let bs = g.mul(b64, seq64);
        let bsh = g.mul(bs, heads64);
        let h_first = g.mul(kvh, group);
        let qrs = g.mul_u32c(heads, hd);
        (ko, krs, Some((bsh, h_first, RowStride::Var(qrs))))
    } else {
        (g.mul(bkv64, head_elems), RowStride::Const(hd), None)
    };
    let q_rs = q_lay.map_or(RowStride::Const(hd), |l| l.2);
    let k_base = g.ptr(k, kv_off);
    let v_base = g.ptr(v, kv_off);
    let defer_out_bases = cfg.mma_ty == MmaOperandTy::Bf16;
    let out_bases = (!defer_out_bases).then(|| (g.ptr(dk, kv_off), g.ptr(dv, kv_off)));
    let seq_m1 = g.sub(seq, one);

    // The group's prescale: the largest |dO| over its query heads (F16 MMA only).
    let (gs_opt, ginv_opt) = if let Some(gmax_ptr) = gmax {
        let head_loop = g.b.new_block();
        let head_body = g.b.new_block();
        let head_done = g.b.new_block();
        let i = g.b.add_block_param(head_loop, U32);
        let acc = g.b.add_block_param(head_loop, U32);
        let zero_u = g.u32c(0);
        g.b.terminate(KirTerminator::Branch(KirEdge::with(head_loop, vec![zero_u, zero_u])));
        g.b.set_block(head_loop);
        let fin = g.cmp(i, group, CmpOp::Ge);
        g.b.terminate(KirTerminator::CondBranch(fin, KirEdge::to(head_done), KirEdge::to(head_body)));
        g.b.set_block(head_body);
        let hi = g.add(bh_first, i);
        let p = g.ptr(gmax_ptr, hi);
        let w = g.load(p, AddressSpace::Global);
        let m = g.max(acc, w);
        let i1 = g.add(i, one);
        g.b.terminate(KirTerminator::Branch(KirEdge::with(head_loop, vec![i1, m])));
        g.b.set_block(head_done);
        let (gs, ginv) = grad_scale_from_max_bits(&mut g, acc);
        (Some(gs), Some(ginv))
    } else {
        (None, None)
    };

    // Stage this CTA's K and V tiles once.
    if cfg.pipelined {
        let atm_kv = CpAsyncTileMap::new(&mut g, tid, hd, bn, threads, rw);
        atm_kv.stage_async(&mut g, k_s, k_base, k0, seq, seq_m1, kv_rs, rw, None);
        atm_kv.stage_async(&mut g, v_s, v_base, k0, seq, seq_m1, kv_rs, rw, None);
        g.cp_async_commit();
        g.cp_async_wait(0);
    } else {
        let tm_kv = TileMap::new(&mut g, tid, hd, bn, threads);
        let kv_vals = tm_kv.load(&mut g, k_base, k0, seq, seq_m1, kv_rs, None);
        tm_kv.store(&mut g, k_s, &kv_vals, rw);
        let vv = tm_kv.load(&mut g, v_base, k0, seq, seq_m1, kv_rs, None);
        tm_kv.store(&mut g, v_s, &vv, rw);
    }

    let l2e = g.f32c(LOG2_E);
    let neg_l2e = g.f32c(-LOG2_E);
    let sl2 = g.mul(scale, l2e);
    let cols4 = ln.ldm_cols4_off(&mut g, rw);
    let rows2 = ln.ldm_rows2_off(&mut g, rw);
    // This warp's 16 keys as A fragments come from rows 16·warp.
    let wrow_words = g.mul_u32c(ln.warp, 16 * rw);
    let a_off = g.add(rows2, wrow_words);
    let k_a = g.ptr(k_s, a_off);
    let v_a = g.ptr(v_s, a_off);
    let q_rows = g.ptr(q_s, cols4);
    let q_trans = g.ptr(q_s, rows2);
    let do_rows = g.ptr(do_s, cols4);
    let do_trans = g.ptr(do_s, rows2);
    let c2 = g.mul_u32c(ln.lc, 2);
    let lse_lane = g.ptr(lse_s, c2);
    let dsc_lane = g.ptr(dsc_s, c2);

    let wk0 = {
        let w16 = g.mul_u32c(ln.warp, 16);
        g.add(k0, w16)
    };
    let key_lo = g.add(wk0, ln.lr);
    let key_hi = g.add_u32c(key_lo, 8);
    let wk_last = g.add_u32c(wk0, 15);

    // Packed segment IDs for this warp's 16 keys.
    let packed_k = seg_ids.map(|sptr| {
        let b64 = g.cast(b_idx, U64);
        let boff = g.mul(b64, seq64);
        let sbase = g.ptr(sptr, boff);
        let k_lo_c = g.min(key_lo, seq_m1);
        let k_hi_c = g.min(key_hi, seq_m1);
        let k_seg_lo = load_seg_u32(&mut g, sbase, k_lo_c, AddressSpace::Global);
        let k_seg_hi = load_seg_u32(&mut g, sbase, k_hi_c, AddressSpace::Global);
        let max_sent = g.u32c(u32::MAX);
        let min_sent = g.u32c(0);
        let lo_v = g.cmp(key_lo, seq, CmpOp::Lt);
        let hi_v = g.cmp(key_hi, seq, CmpOp::Lt);
        let lo_min = g.sel(lo_v, k_seg_lo, max_sent);
        let hi_min = g.sel(hi_v, k_seg_hi, max_sent);
        let lo_max = g.sel(lo_v, k_seg_lo, min_sent);
        let hi_max = g.sel(hi_v, k_seg_hi, min_sent);
        let wmin = g.min(lo_min, hi_min);
        let wmax = g.max(lo_max, hi_max);
        let wmin = g.warp_reduce(wmin, KirOp::Min);
        let wmax = g.warp_reduce(wmax, KirOp::Max);
        (sbase, [k_seg_lo, k_seg_hi], wmin, wmax)
    });

    // Query tiles: causal starts at the tile holding key k0.
    let n_qt = {
        let s = g.add_u32c(seq, bq - 1);
        let sh = g.u32c(bq.trailing_zeros());
        g.shr(s, sh)
    };
    let qt_start = if cfg.causal {
        let sh = g.u32c(bq.trailing_zeros());
        g.shr(k0, sh)
    } else {
        g.u32c(0)
    };
    let nq = g.sub(n_qt, qt_start);
    let total = g.mul(nq, group);
    let total_m1 = g.sub(total, one);

    let tm = (!cfg.pipelined).then(|| TileMap::new(&mut g, tid, hd, bq, threads));
    let neg_inf = g.f32c(f32::NEG_INFINITY);
    let zero_f = g.f32c(0.0);
    let zero_u = g.u32c(0);
    let bq_c = g.u32c(bq);
    let t_small = g.cmp(tid, bq_c, CmpOp::Lt);
    let bq_m1 = g.u32c(bq - 1);
    let tid_c = g.min(tid, bq_m1);

    let it_addrs = |g: &mut G, it: VarId| -> (VarId, VarId, VarId, VarId) {
        let gi = g.div(it, nq);
        let r = g.rem(it, nq);
        let qt = g.add(qt_start, r);
        let q0 = g.mul_u32c(qt, bq);
        let bhq = g.add(bh_first, gi);
        let bhq64 = g.cast(bhq, U64);
        let off = match q_lay {
            None => g.mul(bhq64, head_elems),
            Some((bsh, h_first, _)) => {
                // ((b · seq) · heads + h) · head_dim, h = h_first + gi.
                let hq = g.add(h_first, gi);
                let hq64 = g.cast(hq, U64);
                let r = g.add(bsh, hq64);
                let hd64 = g.u64c(hd as u64);
                g.mul(r, hd64)
            }
        };
        let qb = g.ptr(q, off);
        let db = g.ptr(dout, off);
        (qb, db, bhq64, q0)
    };

    let load_lse_d = |g: &mut G, bhq64: VarId, q0: VarId| -> (VarId, VarId) {
        let row = g.add(q0, tid_c);
        let valid = g.cmp(row, seq, CmpOp::Lt);
        let rc = g.min(row, seq_m1);
        let roff64 = g.mul(bhq64, seq64);
        let rc64 = g.cast(rc, U64);
        let ro = g.add(roff64, rc64);
        let pl = g.ptr(lse, ro);
        let lv = g.load(pl, AddressSpace::Global);
        let lv = g.mul(lv, neg_l2e);
        let lv = g.sel(valid, lv, zero_f);
        let pd = g.ptr(dvec, ro);
        let dvv = g.load(pd, AddressSpace::Global);
        let dvv = match gs_opt {
            Some(gs) => g.mul(dvv, gs),
            None => dvv,
        };
        let dvv = g.sel(valid, dvv, zero_f);
        (lv, dvv)
    };

    let accs = if cfg.pipelined {
        // ── Double-buffered cp.async Q/dO path (zero TileMap staging regs!) ──
        let stage_words = bq * rw;
        {
            let atm0 = CpAsyncTileMap::new(&mut g, tid, hd, bq, threads, rw);
            let has0 = g.cmp(zero_u, total, CmpOp::Lt);
            let (qb0, db0, _, q0_0) = it_addrs(&mut g, zero_u);
            atm0.stage_async(&mut g, q_s, qb0, q0_0, seq, seq_m1, q_rs, rw, Some(has0));
            atm0.stage_async(&mut g, do_s, db0, q0_0, seq, seq_m1, q_rs, rw, Some(has0));
            g.cp_async_commit();
        }

        let header = g.b.new_block();
        let body = g.b.new_block();
        let exit = g.b.new_block();
        let it = g.b.add_block_param(header, U32);
        let buf = g.b.add_block_param(header, U32);
        let mut accs: Vec<[VarId; 4]> = Vec::new();
        for _ in 0..2 * n_dn {
            accs.push([
                g.b.add_block_param(header, F32),
                g.b.add_block_param(header, F32),
                g.b.add_block_param(header, F32),
                g.b.add_block_param(header, F32),
            ]);
        }
        let mut init = vec![zero_u, zero_u];
        init.extend(std::iter::repeat_n(zero_f, 2 * n_dn * 4));
        g.b.terminate(KirTerminator::Branch(KirEdge::with(header, init)));

        g.b.set_block(header);
        let done = g.cmp(it, total, CmpOp::Ge);
        g.b.terminate(KirTerminator::CondBranch(done, KirEdge::to(exit), KirEdge::to(body)));

        g.b.set_block(body);
        g.b.emit(KirOp::Barrier);
        let it1 = g.add(it, one);
        let has_next = g.cmp(it1, total, CmpOp::Lt);
        let buf_next = g.xor(buf, one);
        {
            let atm = CpAsyncTileMap::new(&mut g, tid, hd, bq, threads, rw);
            let next_off = g.mul_u32c(buf_next, stage_words);
            let q_next = g.ptr(q_s, next_off);
            let do_next = g.ptr(do_s, next_off);
            let itn = g.min(it1, total_m1);
            let (qbn, dbn, _, q0_n) = it_addrs(&mut g, itn);
            atm.stage_async(&mut g, q_next, qbn, q0_n, seq, seq_m1, q_rs, rw, Some(has_next));
            atm.stage_async(&mut g, do_next, dbn, q0_n, seq, seq_m1, q_rs, rw, Some(has_next));
        }
        g.cp_async_commit();
        g.cp_async_wait(1);

        // Stage lse, D (and q_seg if packed) for current iteration `it`.
        let gi = g.div(it, nq);
        let r = g.rem(it, nq);
        let qt = g.add(qt_start, r);
        let q0 = g.mul_u32c(qt, bq);
        let bhq = g.add(bh_first, gi);
        let bhq64 = g.cast(bhq, U64);
        {
            let bq_loc = g.u32c(bq);
            let t_sm = g.cmp(tid, bq_loc, CmpOp::Lt);
            let bq_m1_loc = g.u32c(bq - 1);
            let tc = g.min(tid, bq_m1_loc);
            let row = g.add(q0, tc);
            let valid = g.cmp(row, seq, CmpOp::Lt);
            let rc = g.min(row, seq_m1);
            let roff64 = g.mul(bhq64, seq64);
            let rc64 = g.cast(rc, U64);
            let ro = g.add(roff64, rc64);
            let pl = g.ptr(lse, ro);
            let lv = g.load(pl, AddressSpace::Global);
            let nl2e = g.f32c(-LOG2_E);
            let lv = g.mul(lv, nl2e);
            let lv = g.sel(valid, lv, zero_f);
            let pd = g.ptr(dvec, ro);
            let dvv = g.load(pd, AddressSpace::Global);
            let dvv = match gs_opt {
                Some(gs) => g.mul(dvv, gs),
                None => dvv,
            };
            let dvv = g.sel(valid, dvv, zero_f);
            let pls = g.ptr(lse_s, tc);
            g.when(t_sm, KirOp::Store(pls, lv, AddressSpace::Shared));
            let pds = g.ptr(dsc_s, tc);
            g.when(t_sm, KirOp::Store(pds, dvv, AddressSpace::Shared));
        }
        if let (Some(seg_s), Some((sbase, _, _, _))) = (q_seg_s, packed_k) {
            stage_seg_tile(&mut g, seg_s, sbase, q0, seq_m1, tid, bq);
        }
        g.b.emit(KirOp::Barrier);

        let cur_off = g.mul_u32c(buf, stage_words);
        let flat: Vec<VarId> = accs.iter().flatten().copied().collect();
        let next_args = |acc: &[VarId]| -> Vec<VarId> {
            let mut a = vec![it1, buf_next];
            a.extend_from_slice(acc);
            a
        };

        emit_dkdv_tile_dispatch(
            &mut g,
            cfg,
            &accs,
            tid,
            k_a,
            v_a,
            q_rows,
            q_trans,
            do_rows,
            do_trans,
            Some(cur_off),
            lse_lane,
            dsc_lane,
            rw,
            n_dn,
            n_qn,
            sl2,
            q0,
            c2,
            [key_lo, key_hi],
            wk0,
            wk_last,
            seq,
            neg_inf,
            zero_f,
            use_prescale,
            ln.lane,
            q_seg_s,
            packed_k.map(|(_, ks, wmin, wmax)| (ks, wmin, wmax)),
            header,
            &flat,
            &next_args,
        );

        g.b.set_block(exit);
        g.cp_async_wait(0);
        accs
    } else {
        // ── Register-prefetched TileMap path (golden-pinned for f32/f16) ──
        let tm = tm.expect("TileMap built when !pipelined");
        let load_tile = |g: &mut G, it: VarId| -> (Vec<VarId>, Vec<VarId>, VarId, VarId, VarId) {
            let (qb, db, bhq64, q0) = it_addrs(g, it);
            let qv = tm.load(g, qb, q0, seq, seq_m1, q_rs, None);
            let dov = tm.load(g, db, q0, seq, seq_m1, q_rs, gs_opt);
            let (lv, dvv) = load_lse_d(g, bhq64, q0);
            (qv, dov, lv, dvv, q0)
        };

        let (pq0, pdo0, plse0, pd0, _) = load_tile(&mut g, zero_u);

        let header = g.b.new_block();
        let body = g.b.new_block();
        let exit = g.b.new_block();
        let it = g.b.add_block_param(header, U32);
        let mut accs: Vec<[VarId; 4]> = Vec::new(); // dK n-tiles then dV n-tiles
        for _ in 0..2 * n_dn {
            accs.push([
                g.b.add_block_param(header, F32),
                g.b.add_block_param(header, F32),
                g.b.add_block_param(header, F32),
                g.b.add_block_param(header, F32),
            ]);
        }
        let pq: Vec<VarId> = (0..pq0.len()).map(|_| g.b.add_block_param(header, F32)).collect();
        let pdo: Vec<VarId> = (0..pdo0.len()).map(|_| g.b.add_block_param(header, F32)).collect();
        let plse = g.b.add_block_param(header, F32);
        let pd = g.b.add_block_param(header, F32);
        let mut init = vec![zero_u];
        init.extend(std::iter::repeat_n(zero_f, 2 * n_dn * 4));
        init.extend(&pq0);
        init.extend(&pdo0);
        init.extend([plse0, pd0]);
        g.b.terminate(KirTerminator::Branch(KirEdge::with(header, init)));

        g.b.set_block(header);
        let done = g.cmp(it, total, CmpOp::Ge);
        g.b.terminate(KirTerminator::CondBranch(done, KirEdge::to(exit), KirEdge::to(body)));

        g.b.set_block(body);
        g.b.emit(KirOp::Barrier);
        tm.store(&mut g, q_s, &pq, rw);
        tm.store(&mut g, do_s, &pdo, rw);
        let pls = g.ptr(lse_s, tid_c);
        g.when(t_small, KirOp::Store(pls, plse, AddressSpace::Shared));
        let pds = g.ptr(dsc_s, tid_c);
        g.when(t_small, KirOp::Store(pds, pd, AddressSpace::Shared));
        let packed_q0 = if let (Some(seg_s), Some((sbase, _, _, _))) = (q_seg_s, packed_k) {
            let r = g.rem(it, nq);
            let qt = g.add(qt_start, r);
            let q0 = g.mul_u32c(qt, bq);
            stage_seg_tile(&mut g, seg_s, sbase, q0, seq_m1, tid, bq);
            Some(q0)
        } else {
            None
        };
        g.b.emit(KirOp::Barrier);
        let it1 = g.add(it, one);
        let itn = g.min(it1, total_m1);
        let (nq_v, ndo_v, nl, nd, _) = load_tile(&mut g, itn);
        // This iteration's first query row.
        let q0 = packed_q0.unwrap_or_else(|| {
            let r = g.rem(it, nq);
            let qt = g.add(qt_start, r);
            g.mul_u32c(qt, bq)
        });
        let flat: Vec<VarId> = accs.iter().flatten().copied().collect();
        let next_args = |acc: &[VarId]| -> Vec<VarId> {
            let mut a = vec![it1];
            a.extend_from_slice(acc);
            a.extend(&nq_v);
            a.extend(&ndo_v);
            a.extend([nl, nd]);
            a
        };

        emit_dkdv_tile_dispatch(
            &mut g,
            cfg,
            &accs,
            tid,
            k_a,
            v_a,
            q_rows,
            q_trans,
            do_rows,
            do_trans,
            None,
            lse_lane,
            dsc_lane,
            rw,
            n_dn,
            n_qn,
            sl2,
            q0,
            c2,
            [key_lo, key_hi],
            wk0,
            wk_last,
            seq,
            neg_inf,
            zero_f,
            use_prescale,
            ln.lane,
            q_seg_s,
            packed_k.map(|(_, ks, wmin, wmax)| (ks, wmin, wmax)),
            header,
            &flat,
            &next_args,
        );

        g.b.set_block(exit);
        accs
    };

    // dK = scale/gs · acc, dV = 1/gs · acc (or scale · acc / acc under BF16 MMA).
    let (dk_base, dv_base) = match out_bases {
        Some(bases) => bases,
        None => {
            let exit_kv_off = if cfg.head_dim > 64 {
                let (_, bkv_x) = super::tile_and_row(&mut g, cfg.lpt);
                let seq64_x = g.cast(seq, U64);
                if cfg.bshd {
                    let bi_x = g.div(bkv_x, kv_heads);
                    let kvh_x = g.rem(bkv_x, kv_heads);
                    super::bshd_head(&mut g, bi_x, kvh_x, kv_heads, seq64_x, hd).0
                } else {
                    let bkv64_x = g.cast(bkv_x, U64);
                    let hd64_x = g.u64c(hd as u64);
                    let he_x = g.mul(seq64_x, hd64_x);
                    g.mul(bkv64_x, he_x)
                }
            } else {
                kv_off
            };
            (g.ptr(dk, exit_kv_off), g.ptr(dv, exit_kv_off))
        }
    };
    let (exit_keys, exit_c2, exit_kv_rs) = if cfg.mma_ty == MmaOperandTy::Bf16 && cfg.head_dim > 64 {
        let lnx = Lane::new(&mut g, tid);
        let (kt_x, _) = super::tile_and_row(&mut g, cfg.lpt);
        let k0_x = g.mul_u32c(kt_x, bn);
        let w16_x = g.mul_u32c(lnx.warp, 16);
        let wk0_x = g.add(k0_x, w16_x);
        let klo = g.add(wk0_x, lnx.lr);
        let khi = g.add_u32c(klo, 8);
        let c2x = g.mul_u32c(lnx.lc, 2);
        let rs_x = if cfg.bshd {
            RowStride::Var(g.mul_u32c(kv_heads, hd))
        } else {
            RowStride::Const(hd)
        };
        ([klo, khi], c2x, rs_x)
    } else {
        ([key_lo, key_hi], c2, kv_rs)
    };
    let fk = match ginv_opt {
        Some(ginv) => g.mul(scale, ginv),
        None => scale,
    };
    for (half, &key) in exit_keys.iter().enumerate() {
        let valid = g.cmp(key, seq, CmpOp::Lt);
        let roff = exit_kv_rs.off(&mut g, key);
        let roff = g.add(roff, exit_c2);
        let pk = g.ptr(dk_base, roff);
        let pv = g.ptr(dv_base, roff);
        for n in 0..n_dn {
            let a = accs[n];
            let x0 = g.mul(a[half * 2], fk);
            let x1 = g.mul(a[half * 2 + 1], fk);
            let p = g.ptr_c(pk, n as u32 * 8);
            let vals = g.narrow_to(p, vec![x0, x1]);
            g.when(valid, KirOp::StoreVec { ptr: p, vals, space: AddressSpace::Global });
            let b = accs[n_dn + n];
            let (y0, y1) = match ginv_opt {
                Some(ginv) => (g.mul(b[half * 2], ginv), g.mul(b[half * 2 + 1], ginv)),
                None => (b[half * 2], b[half * 2 + 1]),
            };
            let p = g.ptr_c(pv, n as u32 * 8);
            let vals = g.narrow_to(p, vec![y0, y1]);
            g.when(valid, KirOp::StoreVec { ptr: p, vals, space: AddressSpace::Global });
        }
    }
    g.b.terminate(KirTerminator::Return);
    g.b.finalize()
}

#[allow(clippy::too_many_arguments)]
fn emit_dkdv_tile_dispatch(
    g: &mut G,
    cfg: BwdConfig,
    accs: &[[VarId; 4]],
    tid: VarId,
    k_a: VarId,
    v_a: VarId,
    q_rows: VarId,
    q_trans: VarId,
    do_rows: VarId,
    do_trans: VarId,
    stage_off: Option<VarId>,
    lse_lane: VarId,
    dsc_lane: VarId,
    rw: u32,
    n_dn: usize,
    n_qn: usize,
    sl2: VarId,
    q0: VarId,
    c2: VarId,
    keys: [VarId; 2],
    wk0: VarId,
    wk_last: VarId,
    seq: VarId,
    neg_inf: VarId,
    zero_f: VarId,
    clamp_ds: bool,
    lane: VarId,
    q_seg_s: Option<VarId>,
    packed_k: Option<([VarId; 2], VarId, VarId)>,
    header: u32,
    flat: &[VarId],
    next_args: &dyn Fn(&[VarId]) -> Vec<VarId>,
) {
    let hd = cfg.head_dim;
    let bq = cfg.dkdv_block_q();
    let stream_a = cfg.mma_ty == MmaOperandTy::Bf16;
    let remat_smem = stream_a && cfg.head_dim > 64;
    let has_mask_path = cfg.causal || cfg.packed;
    let (masked_blk, plain_blk) = if !remat_smem {
        let mb = if has_mask_path { g.b.new_block() } else { 0 };
        let pb = g.b.new_block();
        (mb, pb)
    } else {
        (0, 0)
    };

    // Emit the optional tile-skip check and compute `needs_mask` (if any).
    let needs_mask_opt = if has_mask_path {
        let wk0_use = if remat_smem {
            let (kt_l, _) = super::tile_and_row(g, cfg.lpt);
            let k0_l = g.mul_u32c(kt_l, cfg.dkdv_block_n());
            let sh5 = g.u32c(5);
            let w_l = g.shr(tid, sh5);
            let w16_l = g.mul_u32c(w_l, 16);
            g.add(k0_l, w16_l)
        } else {
            wk0
        };
        let mut skip_opt = if cfg.causal {
            let q_last = g.add_u32c(q0, bq - 1);
            Some(g.cmp(q_last, wk0_use, CmpOp::Lt))
        } else {
            None
        };
        let packed_minmax = if let (Some(seg_s), Some((_, wk_min, wk_max))) = (q_seg_s, packed_k) {
            let (q_min, q_max) = warp_tile_seg_minmax(g, seg_s, q0, seq, lane, bq);
            let below = g.cmp(q_max, wk_min, CmpOp::Lt);
            let above = g.cmp(q_min, wk_max, CmpOp::Gt);
            let seg_disjoint = g.or(below, above);
            skip_opt = Some(match skip_opt {
                Some(cs) => g.or(cs, seg_disjoint),
                None => seg_disjoint,
            });
            Some((q_min, q_max, wk_min, wk_max))
        } else {
            None
        };
        if let Some(skip) = skip_opt {
            let check = g.b.new_block();
            g.b.terminate(KirTerminator::CondBranch(skip, KirEdge::with(header, next_args(flat)), KirEdge::to(check)));
            g.b.set_block(check);
        }
        let mut nm_opt = if cfg.causal {
            let wkl = if remat_smem { g.add_u32c(wk0_use, 15) } else { wk_last };
            Some(g.cmp(q0, wkl, CmpOp::Lt))
        } else {
            None
        };
        if let Some((q_min, q_max, wk_min, wk_max)) = packed_minmax {
            let q_uniform = g.cmp(q_min, q_max, CmpOp::Eq);
            let k_uniform = g.cmp(wk_min, wk_max, CmpOp::Eq);
            let same_id = g.cmp(q_min, wk_min, CmpOp::Eq);
            let u2 = g.and(q_uniform, k_uniform);
            let all_same = g.and(u2, same_id);
            let seg_diff = g.var(KirType::Bool);
            g.b.emit(KirOp::Not(seg_diff, all_same));
            let q_end = g.add_u32c(q0, bq);
            let tail = g.cmp(q_end, seq, CmpOp::Gt);
            let pack_mask = g.or(seg_diff, tail);
            nm_opt = Some(match nm_opt {
                Some(cm) => g.or(cm, pack_mask),
                None => pack_mask,
            });
        }
        Some(nm_opt.expect("has_mask_path implies a mask predicate"))
    } else {
        None
    };

    let fsh = frag_shared(cfg.mma_ty);
    let reg_at = |g: &mut G, idx: u32, ty: KirType| {
        let d = g.var(ty);
        g.b.emit(KirOp::SharedRegion { dst: d, region: idx });
        d
    };
    let at_stage = |g: &mut G, base: VarId| match stage_off {
        Some(off) => g.ptr(base, off),
        None => base,
    };

    if remat_smem {
        // Single-tail path for hd=128 BF16 MMA: compute S^T once, branch around
        // the lightweight score mask only, then merge into one straight-line
        // P^T -> dV -> dP^T -> dS^T -> dK tail where causal/packed state is dead.
        let z = g.f32c(0.0);
        let mut st: Vec<[VarId; 4]> = vec![[z, z, z, z]; n_qn];
        {
            let lnb = Lane::new(g, tid);
            let r2 = lnb.ldm_rows2_off(g, rw);
            let wr = g.mul_u32c(lnb.warp, 16 * rw);
            let a_off = g.add(r2, wr);
            let ks_loc = reg_at(g, 0, fsh.clone());
            let ka_loc = g.ptr(ks_loc, a_off);
            let c4 = lnb.ldm_cols4_off(g, rw);
            let off_q = match stage_off {
                Some(so) => g.add(c4, so),
                None => c4,
            };
            let qs_loc = reg_at(g, 2, fsh.clone());
            let qr_loc = g.ptr(qs_loc, off_q);
            mma_b_rows_smem_a(g, &mut st, ka_loc, qr_loc, hd, rw);
        }
        let mut st = if let Some(needs_mask) = needs_mask_opt {
            let mask_blk = g.b.new_block();
            let merge_blk = g.b.new_block();
            let merged_st: Vec<[VarId; 4]> = (0..n_qn)
                .map(|_| {
                    [
                        g.b.add_block_param(merge_blk, KirType::F32),
                        g.b.add_block_param(merge_blk, KirType::F32),
                        g.b.add_block_param(merge_blk, KirType::F32),
                        g.b.add_block_param(merge_blk, KirType::F32),
                    ]
                })
                .collect();
            let plain_st: Vec<VarId> = st.iter().flatten().copied().collect();
            g.b.terminate(KirTerminator::CondBranch(
                needs_mask,
                KirEdge::to(mask_blk),
                KirEdge::with(merge_blk, plain_st),
            ));

            g.b.set_block(mask_blk);
            let neg_inf_loc = g.f32c(f32::NEG_INFINITY);
            let lnm = Lane::new(g, tid);
            let c2_loc = g.mul_u32c(lnm.lc, 2);
            let (kt_m, _) = super::tile_and_row(g, cfg.lpt);
            let k0_m = g.mul_u32c(kt_m, cfg.dkdv_block_n());
            let w16_m = g.mul_u32c(lnm.warp, 16);
            let wk0_m = g.add(k0_m, w16_m);
            let klo = g.add(wk0_m, lnm.lr);
            let khi = g.add_u32c(klo, 8);
            let m_keys = [klo, khi];
            let qcol0 = g.add(q0, c2_loc);
            for (n, acc) in st.iter_mut().enumerate() {
                for e in 0..2u32 {
                    let qcol = g.add_u32c(qcol0, n as u32 * 8 + e);
                    let q_oob = q_seg_s.map(|_| g.cmp(qcol, seq, CmpOp::Ge));
                    let q_seg = q_seg_s.map(|seg_s| {
                        let local_q = g.add_u32c(c2_loc, n as u32 * 8 + e);
                        load_seg_u32(g, seg_s, local_q, AddressSpace::Shared)
                    });
                    for (half, &key) in m_keys.iter().enumerate() {
                        let idx = half * 2 + e as usize;
                        let mut dead = if cfg.causal {
                            Some(g.cmp(key, qcol, CmpOp::Gt))
                        } else {
                            None
                        };
                        if let Some(oob) = q_oob {
                            dead = Some(match dead {
                                Some(d) => g.or(d, oob),
                                None => oob,
                            });
                        }
                        if let (Some(qs), Some((k_segs, _, _))) = (q_seg, packed_k) {
                            let diff = g.cmp(k_segs[half], qs, CmpOp::Ne);
                            dead = Some(match dead {
                                Some(d) => g.or(d, diff),
                                None => diff,
                            });
                        }
                        if let Some(d) = dead {
                            acc[idx] = g.sel(d, neg_inf_loc, acc[idx]);
                        }
                    }
                }
            }
            let masked_st: Vec<VarId> = st.iter().flatten().copied().collect();
            g.b.terminate(KirTerminator::Branch(KirEdge::with(merge_blk, masked_st)));
            g.b.set_block(merge_blk);
            merged_st
        } else {
            st
        };

        // Pᵀ = 2^(Sᵀ·sl2 - lse·log2 e[column])
        let m3 = g.u32c(3);
        let lc_loc = g.and(tid, m3);
        let c2_loc = g.mul_u32c(lc_loc, 2);
        let ls_loc = reg_at(g, 4, f32_shared());
        let lse_cur = g.ptr(ls_loc, c2_loc);
        for (n, acc) in st.iter_mut().enumerate() {
            let pl = g.ptr_c(lse_cur, n as u32 * 8);
            let cl = g.load_vec(pl, 2, AddressSpace::Shared);
            for (idx, slot) in acc.iter_mut().enumerate() {
                let arg = g.fma(*slot, sl2, cl[idx % 2]);
                *slot = g.exp2(arg);
            }
        }
        let (dk_acc, dv_acc) = accs.split_at(n_dn);
        let mut dk_acc = dk_acc.to_vec();
        let mut dv_acc = dv_acc.to_vec();
        // dV += Pᵀ·dO
        let pa = acc_to_a_frags(g, &st);
        let do_trans_cur = {
            let lnb = Lane::new(g, tid);
            let r2 = lnb.ldm_rows2_off(g, rw);
            let off = match stage_off {
                Some(so) => g.add(r2, so),
                None => r2,
            };
            let dos_loc = reg_at(g, 3, fsh.clone());
            g.ptr(dos_loc, off)
        };
        mma_b_trans(g, &mut dv_acc, &pa, do_trans_cur, rw);
        // dPᵀ = V·dOᵀ
        let z2 = g.f32c(0.0);
        let mut dpt: Vec<[VarId; 4]> = vec![[z2, z2, z2, z2]; n_qn];
        {
            let lnb = Lane::new(g, tid);
            let r2 = lnb.ldm_rows2_off(g, rw);
            let wr = g.mul_u32c(lnb.warp, 16 * rw);
            let a_off = g.add(r2, wr);
            let vs_loc = reg_at(g, 1, fsh.clone());
            let va_loc = g.ptr(vs_loc, a_off);
            let c4 = lnb.ldm_cols4_off(g, rw);
            let off_do = match stage_off {
                Some(so) => g.add(c4, so),
                None => c4,
            };
            let dos_loc = reg_at(g, 3, fsh.clone());
            let dor_loc = g.ptr(dos_loc, off_do);
            mma_b_rows_smem_a(g, &mut dpt, va_loc, dor_loc, hd, rw);
        }
        // dSᵀ = Pᵀ ∘ (dPᵀ - D[column])
        let dsc_cur = {
            let m3d = g.u32c(3);
            let lc_d = g.and(tid, m3d);
            let c2_d = g.mul_u32c(lc_d, 2);
            let ds_loc = reg_at(g, 5, f32_shared());
            g.ptr(ds_loc, c2_d)
        };
        let dsa: Vec<[VarId; 4]> = (0..n_qn / 2)
            .map(|u| {
                let mut pair = [[0; 4]; 2];
                for (k, row) in pair.iter_mut().enumerate() {
                    let n = 2 * u + k;
                    let pd = g.ptr_c(dsc_cur, n as u32 * 8);
                    let cd = g.load_vec(pd, 2, AddressSpace::Shared);
                    for idx in 0..4 {
                        let t = g.sub(dpt[n][idx], cd[idx % 2]);
                        row[idx] = g.mul(st[n][idx], t);
                    }
                }
                [
                    g.pack(pair[0][0], pair[0][1]),
                    g.pack(pair[0][2], pair[0][3]),
                    g.pack(pair[1][0], pair[1][1]),
                    g.pack(pair[1][2], pair[1][3]),
                ]
            })
            .collect();
        // dK += dSᵀ·Q
        let q_trans_cur = {
            let lnb = Lane::new(g, tid);
            let r2 = lnb.ldm_rows2_off(g, rw);
            let off = match stage_off {
                Some(so) => g.add(r2, so),
                None => r2,
            };
            let qs_loc = reg_at(g, 2, fsh);
            g.ptr(qs_loc, off)
        };
        mma_b_trans(g, &mut dk_acc, &dsa, q_trans_cur, rw);
        let flat_new: Vec<VarId> = dk_acc.iter().chain(dv_acc.iter()).flatten().copied().collect();
        g.b.terminate(KirTerminator::Branch(KirEdge::with(header, next_args(&flat_new))));
        return;
    }

    // Standard two-arm path (hd=64 and F16 MMA golden path).
    if let Some(needs_mask) = needs_mask_opt {
        g.b.terminate(KirTerminator::CondBranch(needs_mask, KirEdge::to(masked_blk), KirEdge::to(plain_blk)));
    } else {
        g.b.terminate(KirTerminator::Branch(KirEdge::to(plain_blk)));
    }
    let paths: &[(_, bool)] =
        if has_mask_path { &[(masked_blk, true), (plain_blk, false)] } else { &[(plain_blk, false)] };
    for &(blk, masked) in paths {
        g.b.set_block(blk);
        let z = zero_f;
        // Sᵀ = K·Qᵀ: rows are this warp's keys, columns the tile's queries.
        let mut st: Vec<[VarId; 4]> = vec![[z, z, z, z]; n_qn];
        let q_rows_cur = at_stage(g, q_rows);
        if stream_a {
            mma_b_rows_smem_a(g, &mut st, k_a, q_rows_cur, hd, rw);
        } else {
            let ka: Vec<[VarId; 4]> = (0..hd / 16).map(|t| g_ldm_a(g, k_a, t * 8)).collect();
            mma_b_rows(g, &mut st, &ka, q_rows_cur, rw);
        }
        if masked {
            let qcol0 = g.add(q0, c2);
            for (n, acc) in st.iter_mut().enumerate() {
                for e in 0..2u32 {
                    let qcol = g.add_u32c(qcol0, n as u32 * 8 + e);
                    let q_oob = q_seg_s.map(|_| g.cmp(qcol, seq, CmpOp::Ge));
                    let q_seg = q_seg_s.map(|seg_s| {
                        let local_q = g.add_u32c(c2, n as u32 * 8 + e);
                        load_seg_u32(g, seg_s, local_q, AddressSpace::Shared)
                    });
                    for (half, &key) in keys.iter().enumerate() {
                        let idx = half * 2 + e as usize;
                        let mut dead = if cfg.causal {
                            Some(g.cmp(key, qcol, CmpOp::Gt))
                        } else {
                            None
                        };
                        if let Some(oob) = q_oob {
                            dead = Some(match dead {
                                Some(d) => g.or(d, oob),
                                None => oob,
                            });
                        }
                        if let (Some(qs), Some((k_segs, _, _))) = (q_seg, packed_k) {
                            let diff = g.cmp(k_segs[half], qs, CmpOp::Ne);
                            dead = Some(match dead {
                                Some(d) => g.or(d, diff),
                                None => diff,
                            });
                        }
                        if let Some(d) = dead {
                            acc[idx] = g.sel(d, neg_inf, acc[idx]);
                        }
                    }
                }
            }
        }
        // Pᵀ = 2^(Sᵀ·sl2 - lse·log2 e[column]) (the tile holds -lse·log2 e).
        let mut cols_l = Vec::with_capacity(n_qn);
        let mut cols_d_early = Vec::with_capacity(if stream_a { 0 } else { n_qn });
        for n in 0..n_qn {
            let pl = g.ptr_c(lse_lane, n as u32 * 8);
            cols_l.push(g.load_vec(pl, 2, AddressSpace::Shared));
            if !stream_a {
                let pd = g.ptr_c(dsc_lane, n as u32 * 8);
                cols_d_early.push(g.load_vec(pd, 2, AddressSpace::Shared));
            }
        }
        for (n, acc) in st.iter_mut().enumerate() {
            for (idx, slot) in acc.iter_mut().enumerate() {
                let arg = g.fma(*slot, sl2, cols_l[n][idx % 2]);
                *slot = g.exp2(arg);
            }
        }
        let (dk_acc, dv_acc) = accs.split_at(n_dn);
        let mut dk_acc = dk_acc.to_vec();
        let mut dv_acc = dv_acc.to_vec();
        // dV += Pᵀ·dO (scaled by gs under F16 MMA)
        let pa = acc_to_a_frags(g, &st);
        let do_trans_cur = at_stage(g, do_trans);
        mma_b_trans(g, &mut dv_acc, &pa, do_trans_cur, rw);
        // dPᵀ = V·dOᵀ
        let mut dpt: Vec<[VarId; 4]> = vec![[z, z, z, z]; n_qn];
        let do_rows_cur = at_stage(g, do_rows);
        if stream_a {
            mma_b_rows_smem_a(g, &mut dpt, v_a, do_rows_cur, hd, rw);
        } else {
            let va: Vec<[VarId; 4]> = (0..hd / 16).map(|t| g_ldm_a(g, v_a, t * 8)).collect();
            mma_b_rows(g, &mut dpt, &va, do_rows_cur, rw);
        }
        // dSᵀ = Pᵀ ∘ (dPᵀ - D[column])
        let dsa = if clamp_ds {
            let ds: Vec<[VarId; 4]> = st
                .iter()
                .zip(&dpt)
                .enumerate()
                .map(|(n, (p, d))| {
                    let mut out = [0; 4];
                    for idx in 0..4 {
                        let t = g.sub(d[idx], cols_d_early[n][idx % 2]);
                        let x = g.mul(p[idx], t);
                        out[idx] = clamp_f16(g, x);
                    }
                    out
                })
                .collect();
            acc_to_a_frags(g, &ds)
        } else {
            (0..n_qn / 2)
                .map(|u| {
                    let mut pair = [[0; 4]; 2];
                    for (k, row) in pair.iter_mut().enumerate() {
                        let n = 2 * u + k;
                        let pd = g.ptr_c(dsc_lane, n as u32 * 8);
                        let cd = g.load_vec(pd, 2, AddressSpace::Shared);
                        for idx in 0..4 {
                            let t = g.sub(dpt[n][idx], cd[idx % 2]);
                            row[idx] = g.mul(st[n][idx], t);
                        }
                    }
                    [
                        g.pack(pair[0][0], pair[0][1]),
                        g.pack(pair[0][2], pair[0][3]),
                        g.pack(pair[1][0], pair[1][1]),
                        g.pack(pair[1][2], pair[1][3]),
                    ]
                })
                .collect()
        };
        // dK += dSᵀ·Q
        let q_trans_cur = at_stage(g, q_trans);
        mma_b_trans(g, &mut dk_acc, &dsa, q_trans_cur, rw);
        let flat_new: Vec<VarId> = dk_acc.iter().chain(dv_acc.iter()).flatten().copied().collect();
        g.b.terminate(KirTerminator::Branch(KirEdge::with(header, next_args(&flat_new))));
    }
}

/// An m16k16 A fragment from a row-major shared tile: one non-transposed
/// `ldmatrix.x4` at `base + word_off` (`base` already holds the lane's
/// rows-2 offset).
fn g_ldm_a(g: &mut G, base: VarId, word_off: u32) -> [VarId; 4] {
    let addr = g.ptr_c(base, word_off);
    g.ldmatrix_x4(addr, false)
}

pub fn pre_ptx(cfg: BwdConfig) -> Vec<u8> {
    super::super::elementwise::verified_ptx(build_pre(cfg))
}

pub fn dq_ptx(cfg: BwdConfig) -> Vec<u8> {
    super::super::elementwise::verified_ptx(build_dq(cfg))
}

pub fn dkdv_ptx(cfg: BwdConfig) -> Vec<u8> {
    super::super::elementwise::verified_ptx(build_dkdv(cfg))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes the production tensor-core attention kernels' PTX (forward,
    /// dQ and dK/dV; both head dims, causal, bf16, heaviest first, both head
    /// layouts) into `NSL_FLASH_BWD_PTX_DIR`, for `ptxas -v` register counts
    /// (strip the trailing NUL first).
    #[test]
    #[ignore = "diagnostic: writes PTX files into NSL_FLASH_BWD_PTX_DIR"]
    fn write_production_backward_ptx() {
        use super::super::fwd;
        let Ok(dir) = std::env::var("NSL_FLASH_BWD_PTX_DIR") else {
            return;
        };
        for hd in BwdConfig::HEAD_DIMS {
            for bshd in [false, true] {
                let cfg = BwdConfig::new(hd, true).with_io(Storage::Bf16).with_lpt(true).with_bshd(bshd);
                let f = fwd::FwdConfig::new(hd, true).with_io(Storage::Bf16).with_lpt(true).with_bshd(bshd);
                for (name, ptx) in [
                    (cfg.dq_kernel_name(), dq_ptx(cfg)),
                    (cfg.dkdv_kernel_name(), dkdv_ptx(cfg)),
                    (f.kernel_name(), fwd::ptx(f)),
                ] {
                    std::fs::write(format!("{dir}/{name}.ptx"), ptx).expect("write PTX");
                }
            }
        }
    }

    /// head_dim 64's dQ and dK/dV kernels carry the 3-CTA register bound by
    /// default and head_dim 128's none; the default keeps the kernel names,
    /// and any other bound is in the name and in the PTX.
    #[test]
    fn the_head_dim_64_kernels_are_bounded_to_three_ctas() {
        let text = |ptx: Vec<u8>| String::from_utf8(ptx).expect("PTX is UTF-8");
        for io in [Storage::F32, Storage::Bf16] {
            for bshd in [false, true] {
                let d64 = BwdConfig::new(64, true).with_io(io).with_bshd(bshd);
                assert_eq!((d64.dq_min_ctas, d64.dkdv_min_ctas), (3, 3));
                assert!(text(dq_ptx(d64)).contains(".maxntid 128, 1, 1\n.minnctapersm 3\n"));
                assert!(text(dkdv_ptx(d64)).contains(".maxntid 128, 1, 1\n.minnctapersm 3\n"));
                assert!(!d64.dq_kernel_name().contains("_m") && !d64.dkdv_kernel_name().contains("_m"));

                let free = d64.with_dq_min_ctas(0).with_dkdv_min_ctas(0);
                assert!(!text(dq_ptx(free)).contains(".minnctapersm"));
                assert!(!text(dkdv_ptx(free)).contains(".minnctapersm"));
                assert!(free.dq_kernel_name().ends_with("_m0") && free.dkdv_kernel_name().ends_with("_m0"));
                assert_ne!(free, d64, "the bound is part of the runtime's kernel cache key");

                let d128 = BwdConfig::new(128, true).with_io(io).with_bshd(bshd);
                assert_eq!((d128.dq_min_ctas, d128.dkdv_min_ctas), (0, 0));
                assert!(!text(dq_ptx(d128)).contains(".minnctapersm"));
                assert!(!text(dkdv_ptx(d128)).contains(".minnctapersm"));
                assert!(!d128.dq_kernel_name().contains("_m"));
            }
        }
    }

    #[test]
    fn every_backward_variant_verifies_and_lowers() {
        for hd in BwdConfig::HEAD_DIMS {
            for (causal, lpt, bshd) in
                [(false, false, false), (true, false, false), (true, true, false), (false, false, true), (true, true, true)]
            {
                let cfg = BwdConfig::new(hd, causal).with_lpt(lpt).with_bshd(bshd);
                assert_eq!(cfg.lpt, lpt);
                assert_eq!(cfg.dkdv_kernel_name().contains("_lpt"), lpt);
                assert_eq!(cfg.dq_kernel_name().contains("_lpt"), lpt);
                for name in [cfg.pre_kernel_name(), cfg.dq_kernel_name(), cfg.dkdv_kernel_name()] {
                    assert_eq!(name.ends_with("_bshd"), bshd, "{name}");
                }
                for (name, ir) in [
                    (cfg.pre_kernel_name(), build_pre(cfg)),
                    (cfg.dq_kernel_name(), build_dq(cfg)),
                    (cfg.dkdv_kernel_name(), build_dkdv(cfg)),
                ] {
                    assert_eq!(ir.verify(), Ok(()), "{name}");
                }
                let pre = String::from_utf8(pre_ptx(cfg)).unwrap();
                assert!(pre.contains("red.global.max.u32"), "{pre}");
                let dq = String::from_utf8(dq_ptx(cfg)).unwrap();
                // two paths x three products x n-tiles x k-steps
                let per = (cfg.dq_block_n() / 8) * (hd / 16);
                assert_eq!(dq.matches("mma.sync.aligned").count() as u32, 2 * 3 * per);
                let dkdv = String::from_utf8(dkdv_ptx(cfg)).unwrap();
                let per = (cfg.dkdv_block_q() / 8) * (hd / 16);
                let paths = if causal { 2 } else { 1 };
                assert_eq!(dkdv.matches("mma.sync.aligned").count() as u32, paths * 4 * per);
                assert!(dkdv.contains(".extern .shared"));
                assert!(cfg.dkdv_smem_bytes() <= crate::kernel_ir::SMEM_DYNAMIC_BUDGET);
            }
        }
    }
}
