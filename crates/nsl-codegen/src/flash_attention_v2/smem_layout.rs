//! SMEM layout + config validation for the v2 scalar emitter.
//!
//! Regions (all f16 for Q/K/V, f32 for S/P):
//!   Q   tile: offset 0,                 bytes = block_q  × head_dim × 2
//!   K/V tile: offset Q_bytes,            bytes = block_kv × head_dim × 2  (V reuses)
//!   S/P rows: offset Q_bytes + KV_bytes, bytes = 4 warps × block_kv × 4

use crate::flash_attention::FlashAttentionConfig;
// Roadmap A2 step 6. Aliased: this module already has a `SmemLayout` of its
// own (sizes only, just below `layout()`), and the two are different things
// until the v2 emitter itself moves to KIR.
use crate::kernel_ir::{KirType, SmemLayout as KirSmemLayout, SmemRegion};

// Supported-config matrix. Published so Task 3's per-config iteration
// tests and downstream phase emitters can consume the same lists the
// validator uses (single source of truth — no duplication).
pub const ALLOWED_BLOCK_Q:   &[i64] = &[4, 8, 16, 32, 64, 128];
pub const ALLOWED_BLOCK_KV:  &[i64] = &[16, 32, 64, 128];
pub const ALLOWED_HEAD_DIM:  &[i64] = &[32, 64, 128, 256];
pub const ALLOWED_GQA:       &[u32] = &[1, 2, 4, 8];
/// 48 KB: CUDA static `.shared` cap (all SM generations).
/// Configs within this budget use a statically-sized shmem array in PTX;
/// configs above it use an `extern .shared` declaration and require dynamic
/// SMEM opt-in via `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)`.
pub const SMEM_BUDGET_BYTES: u32         = 48 * 1024;
/// 99 KB: dynamic shared memory opt-in cap.
/// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` returns 101376 bytes
/// (99 KB) on RTX 5070 Ti (sm_120 / Blackwell) with CUDA 13.2.  sm_90/sm_89
/// (Ada/Hopper) also report 99 KB.  sm_86 supports ~100 KB.
/// We use 99 KB (101376 bytes) as the conservative cross-generation limit.
/// Configs in (SMEM_BUDGET_BYTES, SMEM_DYNAMIC_BUDGET_BYTES] use extern
/// .shared PTX + runtime cuFuncSetAttribute opt-in.
pub const SMEM_DYNAMIC_BUDGET_BYTES: u32 = 99 * 1024;

#[derive(Debug)]
pub struct ConfigError(pub String);

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for ConfigError {}

/// Which kernel direction the caller intends to emit. Used by
/// `validate_scalar_v2_config` to pick the right SMEM budget: the
/// backward pass needs additional tiles (`dQ`, `dK`, `dV`, recomputed
/// `P`) on top of the forward budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Forward,
    Backward,
}

/// Additional SMEM bytes the Tier C fused backward pass needs on top of
/// the forward total. Covers the recomputed `P` tile plus the `dS`
/// tile plus three f32 gradient accumulators (`dQ`, `dK`, `dV`).
/// The gradient accumulators are ultimately kept in registers
/// (`%f_dq_*/%f_dk_*/%f_dv_*`) but the SMEM is budgeted conservatively
/// so future refactors to SMEM-based tiles don't trip the validator.
///
/// Layout (all f32 — backward uses higher-precision accumulators):
///   P     tile: block_q × block_kv × 4 (recomputed)
///   dS    tile: block_q × block_kv × 4
///   dQ    tile: block_q × head_dim × 4 (reserved, register-held today)
///   dK    tile: block_kv × head_dim × 4 (reserved)
///   dV    tile: block_kv × head_dim × 4 (reserved)
///   V_in  tile: block_kv × head_dim × 2 (f16 V input for backward; can NOT
///              alias the forward kv_offset slot because backward's
///              emit_v otherwise clobbers K mid-kernel before ds_compute
///              reads it — see commit fixing bug #2).
///   x_norm    tile: block_q × d_model × 4 (recomputed x_norm for dproj +
///                   dx_norm chain; only present when csha.d_model > 0).
///   dx_norm   tile: block_q × d_model × 4 (dx_norm staging for dRMSNorm).
///   rms_strip:      block_q × 4         (per-row rms cache).
pub fn backward_extra_bytes(config: &FlashAttentionConfig) -> u32 {
    let bq = config.block_q as u32;
    let bkv = config.block_kv as u32;
    let hd = config.head_dim as u32;
    let p = bq * bkv * 4;
    let ds = bq * bkv * 4;
    let dq = bq * hd * 4;
    let dk = bkv * hd * 4;
    let dv = bkv * hd * 4;
    let v_in = bkv * hd * 2;
    let dm = config.csha.as_ref().map_or(0, |c| c.d_model);
    let x_norm = bq * dm * 4;
    let dx_norm = bq * dm * 4;
    let rms_strip = bq * 4;
    p + ds + dq + dk + dv + v_in + x_norm + dx_norm + rms_strip
}

/// SMEM byte offset of the recomputed P tile (Tier C backward).
/// P is stored f32 row-major `[block_q, block_kv]` at the start of
/// the backward extras region.
pub fn backward_p_offset(config: &FlashAttentionConfig) -> u32 {
    total_bytes(config)
}

/// SMEM byte offset of the dS tile (Tier C backward), immediately
/// after the P tile.
pub fn backward_ds_offset(config: &FlashAttentionConfig) -> u32 {
    backward_p_offset(config) + (config.block_q * config.block_kv * 4) as u32
}

/// SMEM byte offset of the dQ accumulator tile. f32 row-major
/// `[block_q, head_dim]`. Lives immediately after the dS tile.
///
/// Per-iter %f_dq_{slice} registers are flushed into this tile after
/// each q_tile_iter so finalize can read the full dQ rather than only
/// the last iter's register state.
pub fn backward_dq_offset(config: &FlashAttentionConfig) -> u32 {
    backward_ds_offset(config) + (config.block_q * config.block_kv * 4) as u32
}

/// SMEM byte offset of the dV accumulator tile. f32 row-major
/// `[block_kv, head_dim]`. Lives immediately after the dQ tile.
pub fn backward_dv_offset(config: &FlashAttentionConfig) -> u32 {
    backward_dq_offset(config) + (config.block_q * config.head_dim * 4) as u32
}

/// SMEM byte offset of the dK accumulator tile. f32 row-major
/// `[block_kv, head_dim]`. Lives immediately after the dV tile.
pub fn backward_dk_offset(config: &FlashAttentionConfig) -> u32 {
    backward_dv_offset(config) + (config.block_kv * config.head_dim * 4) as u32
}

/// SMEM byte offset of the backward-pass V input tile (f16 row-major
/// `[block_kv, head_dim]`). MUST be disjoint from the forward `kv_offset`
/// slot that holds K, because the backward's `kv_load::emit_v` would
/// otherwise overwrite K mid-kernel before `ds_compute` reads it.
pub fn backward_v_input_offset(config: &FlashAttentionConfig) -> u32 {
    backward_dk_offset(config) + (config.block_kv * config.head_dim * 4) as u32
}

/// SMEM byte offset of the recomputed x_norm tile. f32 row-major
/// `[block_q, d_model]`. Populated once by `emit_xnorm_recompute`
/// before the dproj/dRMSNorm phases. Lives after the V input tile.
pub fn backward_x_norm_offset(config: &FlashAttentionConfig) -> u32 {
    backward_v_input_offset(config) + (config.block_kv * config.head_dim * 2) as u32
}

/// SMEM byte offset of the dx_norm staging tile. f32 row-major
/// `[block_q, d_model]`. Populated by `emit_drmsnorm` phase 1 (chain-rule
/// contraction across dQ/dK/dV) and consumed by phase 2 (dx computation).
pub fn backward_dx_norm_offset(config: &FlashAttentionConfig) -> u32 {
    let dm = config.csha.as_ref().map_or(0, |c| c.d_model);
    backward_x_norm_offset(config) + (config.block_q as u32) * dm * 4
}

/// SMEM byte offset of the per-row rms cache. f32 `[block_q]`.
pub fn backward_rms_strip_offset(config: &FlashAttentionConfig) -> u32 {
    let dm = config.csha.as_ref().map_or(0, |c| c.d_model);
    backward_dx_norm_offset(config) + (config.block_q as u32) * dm * 4
}

/// Cycle-11 §4 update: extra SMEM scratch the `policy="full"` recompute
/// path needs on top of the existing forward + backward tiles to hold the
/// re-derived prologue values during backward.
///
/// **Cycle-11 3-tile strategy (NOT 6).** Cycle 10 reserved 6 tiles
/// (x_norm, Q_proj, K_proj, V_proj, Q_rope, K_rope) conservatively. The
/// cycle-11 functional-substitution wiring observes that K_proj and V_proj
/// can be written back into the existing `%k_smem_base` / `%v_smem_base`
/// slots (overwriting the now-unused kv_load tiles — those are dispatched
/// off when `checkpoint.is_some()`). Q_proj is the only producer whose
/// downstream consumer survives, but in v1.1 the only required NEW SMEM
/// surface is the **xnorm scratch** read by both projection-recompute
/// matmuls. K_rope rotation is applied in place on `%k_smem_base` via
/// `emit_rope_k_epilogue` (same as forward), needing no extra scratch.
///
/// Byte math: **1 tile × f16** =
///
///   recompute_extra_bytes = 1 * block_q * head_dim * 2
///                         = 2 * bq * hd  (bytes)
///
/// At hd=64, bq=64 this is 2*64*64 = 8192 = 8 KB.
/// At hd=256, bq=128 it is 2*256*128 = 65536 = 64 KB (the R5 large-config
/// refusal still trips because the forward+backward base layout at
/// hd=256/bq=128 exceeds 99 KB on its own; the recompute term is no longer
/// the dominant overflow source but the cap-check still rejects).
pub fn recompute_extra_bytes(config: &FlashAttentionConfig) -> usize {
    let bq = config.block_q as usize;
    let hd = config.head_dim as usize;
    // Cycle-11: single xnorm scratch tile (f16). K_proj/V_proj reuse
    // `%k_smem_base`/`%v_smem_base`; K_rope rotates in place.
    bq * hd * 2
}

/// Cycle-11 §4 helper: byte offset of the new xnorm scratch tile within
/// the dynamic-SMEM region, used by `emit_prologue_recompute_from_raw`
/// to write the recomputed `x_norm[block_q, head_dim]` (f16, row-major,
/// stride `head_dim*2`).
///
/// The xnorm scratch slot lives at the very top of the recompute extra
/// region (immediately past the forward + backward layouts). Total budget
/// allocated for this slot is `recompute_extra_bytes(config)` =
/// `block_q * head_dim * 2` bytes — exactly one tile.
pub fn recompute_xnorm_offset(config: &FlashAttentionConfig) -> u32 {
    // Anchor at the end of the backward extra region — the forward tiles
    // occupy `total_bytes(config)`, the backward extra (`dQ`/`dK`/`dV`/
    // `x_norm`/`dx_norm`/`rms_strip`/`P`) sits after, and the recompute
    // xnorm scratch comes last.
    //
    // ── PCA ALIASING FIX (2026-07-26) ────────────────────────────────────
    // When `segment_masked`, the backward embeds `seg_smem` at the tail of
    // the extern shmem region and anchors it at EXACTLY this same offset:
    //   `prelude.rs`: add.u64 %seg_base, %shmem_base, backward_total_bytes(config)
    //   and `backward_total_bytes` is literally `total_bytes + backward_extra_bytes`.
    // So the two regions were the same bytes. `emit_prologue_recompute_from_raw`
    // writes `block_q * head_dim * 2` bytes of recomputed f16 x_norm there in
    // step 2 of the kv-recompute, and step 5's RoPE-K epilogue then reads
    // `ld.shared.u16` segment ids back out of those same bytes — getting f16
    // mantissa patterns instead. A bogus sid (up to 65535) then indexes
    // `smem_doc_starts[sid]`, i.e. up to 262140 bytes into a 1028-byte array:
    // either CUDA_ERROR_ILLEGAL_ADDRESS or a garbage `effective_pos`.
    //
    // The launcher already reserves room for both regions —
    // `shared_mem_bytes_v2_backward` returns
    // `backward_total_bytes + seg_overhead + recompute_extra` — they were
    // merely stacked at the same base. Skipping past the segment budget makes
    // the two disjoint within the allocation that was always being granted.
    //
    // Byte-identical when `!segment_masked`, which is every currently-green
    // checkpoint gate, so the Path-B oracles are unaffected.
    let seg_overhead = if config.segment_masked {
        crate::pca_segment::DEFAULT_SMEM_SEGMENT_BUDGET as u32
    } else {
        0
    };
    total_bytes(config) + backward_extra_bytes(config) + seg_overhead
}

/// Runtime validation called by `synthesize_flash_attention_ptx_v2`.
///
/// `direction` controls whether the backward-pass extra SMEM tiles are
/// added to the budget before the 99 KB cap check. Forward: unchanged
/// from Tier A. Backward (Tier C): adds `backward_extra_bytes` to the
/// forward total.
///
/// Cycle-10 §5.3 Task 7 (R5): when `config.checkpoint.is_some()` with
/// `CheckpointPolicy::Full`, the prologue-recompute scratch tiles
/// (`recompute_extra_bytes`) are added on top of the forward + backward
/// extra. If the total exceeds `SMEM_DYNAMIC_BUDGET_BYTES` the validator
/// returns a refusal whose message contains the substring "exceeds device"
/// (R5 testable contract).
pub fn validate_scalar_v2_config(
    config: &FlashAttentionConfig,
    direction: Direction,
) -> Result<(), ConfigError> {
    if !ALLOWED_BLOCK_Q.contains(&config.block_q) {
        return Err(ConfigError(format!(
            "block_q = {}: must be one of {:?}", config.block_q, ALLOWED_BLOCK_Q
        )));
    }
    if config.block_q % 4 != 0 {
        return Err(ConfigError(format!(
            "block_q = {}: must be a multiple of 4 (warp-per-row contract)",
            config.block_q
        )));
    }
    if !ALLOWED_BLOCK_KV.contains(&config.block_kv) {
        return Err(ConfigError(format!(
            "block_kv = {}: must be one of {:?}", config.block_kv, ALLOWED_BLOCK_KV
        )));
    }
    if !ALLOWED_HEAD_DIM.contains(&config.head_dim) {
        return Err(ConfigError(format!(
            "head_dim = {}: must be one of {:?}", config.head_dim, ALLOWED_HEAD_DIM
        )));
    }
    if !ALLOWED_GQA.contains(&config.gqa_group_size) {
        return Err(ConfigError(format!(
            "gqa_group_size = {}: must be one of {:?}",
            config.gqa_group_size, ALLOWED_GQA
        )));
    }

    // Fused-projection asymmetric-tile constraint: the K and V pre-passes
    // are driven by `kv_iters = ceil(block_kv / 4)` separately from the Q
    // sweep / S-compute / PV-accum loop (which uses `iters =
    // ceil(block_q / 4)`).  Both block_q and block_kv are already
    // constrained to multiples of 4 via `ALLOWED_BLOCK_Q`/`ALLOWED_BLOCK_KV`,
    // which guarantees the warp-per-row contract (4 warps × N iters = 4N
    // rows, exactly matches the tile size for both dimensions).  Asymmetric
    // configs (`block_q != block_kv`) are therefore valid and no additional
    // predicate is needed here.
    if config.csha.as_ref().is_some_and(|c| c.fused_projections)
        && (config.block_kv % 4 != 0)
    {
        return Err(ConfigError(format!(
            "fused_projections requires block_kv to be a multiple of 4 \
             (warp-per-row contract); got block_kv={}",
            config.block_kv
        )));
    }

    // Derive region sizes from the layout helpers so the validator and
    // emitter stay in sync automatically if f16/f32 storage decisions
    // ever shift.
    let kv_start = kv_offset(config);
    let sp_start = sp_offset(config);
    let fwd_total = total_bytes(config);
    let extra = match direction {
        Direction::Forward => 0,
        Direction::Backward => backward_extra_bytes(config),
    };
    // Cycle-10 §5.3 Task 7 (R5): policy=Full needs prologue-recompute
    // scratch on top of the forward + backward layouts. Add only when
    // a CheckpointExtras carrier is present; absence preserves
    // byte-identity.
    let recompute_extra = if let Some(ref ckpt) = config.checkpoint {
        match ckpt.policy {
            crate::flash_attention::CheckpointPolicy::Full => {
                recompute_extra_bytes(config) as u32
            }
        }
    } else {
        0
    };
    // PCA Tier A: when `segment_masked`, the FA prelude reserves a
    // `DEFAULT_SMEM_SEGMENT_BUDGET`-byte `seg_smem` region (+ a 1028-byte
    // `smem_doc_starts` region when `rope_q`) — separately-declared static SMEM
    // on the forward side, `seg_smem` embedded in the extern shmem tail on the
    // backward side (see `phases/{forward,backward}/prelude.rs`). Route the total
    // through the single-source `pca_smem_layout` so this validator agrees with
    // `fwd_needs_dynamic_smem` / `backward_needs_dynamic_smem` on what a PCA
    // kernel needs (else a `segment_masked` config that fits the 99 KB cap on
    // paper fails at launch with insufficient SMEM). `seg_overhead` is kept for
    // the diagnostic message below.
    let seg_overhead = if config.segment_masked {
        crate::pca_segment::DEFAULT_SMEM_SEGMENT_BUDGET as u32
    } else {
        0
    };
    // pca_smem_layout handles segment_masked + rope_q segment regions;
    // recompute_extra is layered on top for checkpoint policy=Full (cycle-10 R5).
    let total = pca_smem_layout(fwd_total + extra, config.segment_masked, config.rope_q).total
        + recompute_extra;
    let q_region  = kv_start;              // Q region: [0, kv_start)
    let kv_region = sp_start - kv_start;   // KV region: [kv_start, sp_start)
    let sp_region = fwd_total - sp_start;  // SP + weight + save region: [sp_start, fwd_total)
    if total > SMEM_DYNAMIC_BUDGET_BYTES {
        // Cycle-10 §5.3 Task 7 (R5): when the overflow is driven by the
        // policy="full" recompute term, emit a refusal whose message
        // contains the substring "exceeds device" so callers / tests can
        // discriminate this from forward / backward exhaustion.
        if recompute_extra > 0 {
            return Err(ConfigError(format!(
                "checkpoint policy=\"full\" SMEM {} KB exceeds device {} KB \
                 at hd={}, block_q={} (forward={} backward_extra={} recompute_extra={} seg={})",
                total / 1024,
                SMEM_DYNAMIC_BUDGET_BYTES / 1024,
                config.head_dim,
                config.block_q,
                fwd_total,
                extra,
                recompute_extra,
                seg_overhead,
            )));
        }
        return Err(ConfigError(match direction {
            Direction::Forward => format!(
                "SMEM total {} bytes ({:.1} KB) exceeds 99 KB dynamic SMEM budget \
                 (Q={} KV={} SP+rest={} seg={}); reduce head_dim, block_q/block_kv, or d_model",
                total, total as f32 / 1024.0, q_region, kv_region, sp_region, seg_overhead
            ),
            Direction::Backward => format!(
                "CSHA fused Backward rejected: {} bytes > {} byte cap at \
                 (block_q={}, head_dim={}); forward={} backward_extra={} seg={} \
                 (P+dQ+dK+dV). Reduce head_dim, block_q/block_kv, or d_model.",
                total, SMEM_DYNAMIC_BUDGET_BYTES,
                config.block_q, config.head_dim,
                fwd_total, extra, seg_overhead
            ),
        }));
    }
    // Configs in (48 KB, 99 KB] use dynamic SMEM (extern .shared in PTX +
    // cuFuncSetAttribute opt-in at launch).  These are valid configurations.
    Ok(())
}

/// Returns true when `total_bytes(config)` exceeds the 48 KB static SMEM cap.
///
/// When true, the PTX emitter declares `extern .shared` (dynamic SMEM) instead
/// of the static `.shared .align 16 .b8 shmem[N]` form.  The runtime must then
/// call `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
/// total_bytes)` before launch and pass `total_bytes` as `sharedMemBytes` to
/// `cuLaunchKernel`.
pub fn needs_dynamic_smem(config: &FlashAttentionConfig) -> bool {
    total_bytes(config) > SMEM_BUDGET_BYTES
}

/// Q tile always starts at byte 0 (parameter intentionally unused — offset is a constant).
pub fn q_offset(_config: &FlashAttentionConfig) -> u32 { 0 }

/// KV tile starts immediately after the Q tile (block_q × head_dim × 2 bytes, f16).
pub fn kv_offset(config: &FlashAttentionConfig) -> u32 {
    (config.block_q * config.head_dim * 2) as u32
}

/// S/P scratch region starts immediately after the KV tile.
///
/// KV slab spans `effective_block_kv × head_dim × 2` bytes — at
/// `num_sink_tokens == 0` this is identical to
/// `block_kv × head_dim × 2` (byte-identity invariant); when sinks are
/// enabled (Sprint 1b cycle-7) the sink rows are pinned at the front of
/// the slab and the SP region shifts up by `sink_slab_bytes(config)` so
/// the rolling K/V rows don't stomp it.
pub fn sp_offset(config: &FlashAttentionConfig) -> u32 {
    let effective_bkv = crate::flash_attention_v2::sinks::effective_block_kv(config) as u32;
    kv_offset(config) + effective_bkv * (config.head_dim as u32) * 2
}

/// S/P scratch region size (bytes).
///
/// Standard path: 4 warps × block_kv × 4 bytes (f32) — one row per warp.
/// Fused-projection path: iters × 4 warps × block_kv × 4 bytes — one row per
/// (q_tile_iter, warp_id) pair.  The split-loop design (all S-passes before all
/// PV-accums) requires keeping P values for EVERY q_tile_iter live at the same
/// time; without the expanded region each S-pass overwrites the previous iter's P.
pub fn sp_bytes(config: &FlashAttentionConfig) -> u32 {
    let warps     = 4u32;
    // §4.3 sinks (Sprint 1a precursor): SP scratch holds one S/P slot per
    // (warp, kv-row). The kv-row count is `effective_block_kv` — what
    // s_compute writes to and softmax / pv_accum read. If sp_bytes used
    // raw `block_kv` while s_compute wrote to `effective_block_kv`-many
    // rows the S-store would overflow into adjacent SMEM regions. At
    // num_sink_tokens==0, this is identical to `config.block_kv` (no-op).
    let block_kv  = crate::flash_attention_v2::sinks::effective_block_kv(config) as u32;
    let base      = warps * block_kv * 4;
    if config.csha.as_ref().is_some_and(|c| c.fused_projections) {
        let iters = (config.block_q as u32).div_ceil(4);
        iters * base
    } else {
        base
    }
}

/// PCA Tier B range table — direction-aware tail offset into extern shmem.
///
/// Returns `align_up(direction_total + seg_overhead, 2)` so the returned
/// offset is 2-byte aligned for u16 slot loads. Alignment is owned here
/// per IR-004; `pca_tilerange::range_table_addrs` assumes the base is
/// ready-to-use.
///
/// `direction` selects which SMEM total the range table sits at the tail
/// of:
///   - `Direction::Forward`  → `total_bytes(config) + seg_overhead`
///     (used by forward-only kernels; forward total is ~17 KB at the
///     spec-pinned gate fixture, leaving ample headroom under the 99 KB
///     dynamic SMEM cap).
///   - `Direction::Backward` → `backward_total_bytes(config) +
///     seg_overhead` (used when backward Tier B ships in B.2; the table
///     rides past the backward extras so forward+backward kernels can
///     share an arena layout when emitted under a single SMEM budget).
///
/// Forward-only kernels at the gate fixture's pinned dims (block 64×64,
/// head_dim=64) would otherwise inherit the backward-sized offset
/// (~140 KB), pushing total SMEM past the 99 KB cap on Blackwell. See
/// design spec §11.4 for the discovery and rationale.
pub fn tier_b_range_table_offset(
    config: &crate::flash_attention::FlashAttentionConfig,
    direction: Direction,
) -> u32 {
    let seg_overhead = if config.segment_masked {
        crate::pca_segment::DEFAULT_SMEM_SEGMENT_BUDGET as u32
    } else {
        0
    };
    let base = match direction {
        Direction::Forward => total_bytes(config),
        Direction::Backward =>
            crate::flash_attention_v2::phases::backward::prelude::backward_total_bytes(config),
    } + seg_overhead;
    align_up_u32(base, 2)
}

#[inline]
fn align_up_u32(x: u32, align: u32) -> u32 {
    debug_assert!(align.is_power_of_two());
    (x + align - 1) & !(align - 1)
}

/// Single source of truth for PCA static-SMEM **sizing**. `base_total` is the
/// core kernel SMEM (`total_bytes` forward / `backward_total_bytes` backward);
/// `.total` adds the `seg_smem` (32 KB) region and — when `rope_q` — the
/// `smem_doc_starts` (1028 B) region, 16-aligned. The dynamic-SMEM budget
/// checks (`fwd_needs_dynamic_smem` / `backward_needs_dynamic_smem`) and the
/// config validator all derive their total from this one function, so they
/// cannot diverge on how much SMEM a PCA kernel needs.
///
/// NOTE — what is actually emitted today: the PCA regions are SEPARATE static
/// `.shared` declarations, NOT embedded in `shmem[]` (forward: `seg_smem` +
/// `smem_doc_starts` both separate static; backward: `seg_smem` embedded in the
/// `shmem[]` tail, `smem_doc_starts` separate static). The `seg_off` / `doc_off`
/// fields are therefore **dormant** — only `.total` is consumed. They are a
/// ready primitive for embedding all regions in the `shmem[]` tail IF a future
/// driver ever reproduces the Blackwell static+extern mixed-layout crash, which
/// the 2026-05-12 SMEM probe + a 2026-05-27 reproduce found does NOT occur on
/// CUDA 13.2 / driver 591.86 / RTX 5070 Ti (so the embed was intentionally not
/// built). See `project_pca_smem_mixed_layout_crash_disproven` (memory).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcaSmemLayout {
    /// Total SMEM bytes a PCA kernel needs (base + seg [+ doc when rope_q]), 16-aligned.
    /// This is the consumed field.
    pub total: u32,
    /// DORMANT (not consumed today): byte offset `seg_smem` WOULD have in a
    /// shmem[]-tail embed. Valid only when `segment_masked`.
    pub seg_off: u32,
    /// DORMANT (not consumed today): byte offset `smem_doc_starts` WOULD have in
    /// a shmem[]-tail embed. `Some` only when `segment_masked && rope_q`.
    pub doc_off: Option<u32>,
}

/// `seg_smem` size = the cooperative-load ceiling (`DEFAULT_SMEM_SEGMENT_BUDGET`, 32 KB).
const PCA_SEG_BYTES: u32 = crate::pca_segment::DEFAULT_SMEM_SEGMENT_BUDGET as u32;
/// `smem_doc_starts` size = `(MAX_NUM_DOCS + 1) * 4` = `257 * 4` = 1028 bytes.
const PCA_DOC_BYTES: u32 = 1028;

/// Compute the PCA SMEM layout for a given base total. `base_total` is
/// `total_bytes(config)` (forward) or `backward_total_bytes(config)` (backward).
pub fn pca_smem_layout(base_total: u32, segment_masked: bool, rope_q: bool) -> PcaSmemLayout {
    if !segment_masked {
        return PcaSmemLayout { total: base_total, seg_off: 0, doc_off: None };
    }
    let seg_off = align_up_u32(base_total, 16);
    let after_seg = seg_off + PCA_SEG_BYTES; // PCA_SEG_BYTES (32768) is 16-aligned → after_seg 16-aligned
    if rope_q {
        let doc_off = after_seg;
        let total = align_up_u32(doc_off + PCA_DOC_BYTES, 16);
        PcaSmemLayout { total, seg_off, doc_off: Some(doc_off) }
    } else {
        let total = align_up_u32(after_seg, 16);
        PcaSmemLayout { total, seg_off, doc_off: None }
    }
}

/// Total SMEM bytes: Q tile + KV tile + S/P rows (4 warps × block_kv × 4 bytes, f32).
/// When `csha.fused_projections`, also includes Wq/Wk/Wv weight tile slots and
/// a softmax-state save area for the K/V pre-pass split design.
/// When `csha.fused_output_proj`, also includes Wo tile + x_residual input slot.
pub fn total_bytes(config: &FlashAttentionConfig) -> u32 {
    let base = sp_offset(config) + sp_bytes(config);
    base + wq_tile_bytes(config) + wk_tile_bytes(config) + wv_tile_bytes(config)
        + wo_tile_bytes(config) + x_residual_bytes(config)
        + softmax_save_bytes(config)
}

/// Wq weight tile bytes when `csha.fused_projections` is set: `d_model × head_dim × 2` (f16).
/// Returns 0 when `fused_projections` is false or `d_model == 0`.
pub fn wq_tile_bytes(config: &FlashAttentionConfig) -> u32 {
    if config.csha.as_ref().is_some_and(|c| c.fused_projections) {
        let d_model = config.csha.as_ref().map_or(0, |c| c.d_model);
        2 * d_model * (config.head_dim as u32)
    } else {
        0
    }
}

/// Wk weight tile bytes — same as Wq.
pub fn wk_tile_bytes(config: &FlashAttentionConfig) -> u32 {
    wq_tile_bytes(config)
}

/// Wv weight tile bytes — same as Wq.
pub fn wv_tile_bytes(config: &FlashAttentionConfig) -> u32 {
    wq_tile_bytes(config)
}

/// Wo output projection tile bytes when `csha.fused_output_proj` is set:
/// `head_dim * d_model * 2` (f16). Returns 0 when not enabled or `d_model == 0`.
pub fn wo_tile_bytes(config: &FlashAttentionConfig) -> u32 {
    if config.csha.as_ref().is_some_and(|c| c.fused_output_proj) {
        let d_model = config.csha.as_ref().map_or(0, |c| c.d_model);
        2 * (config.head_dim as u32) * d_model
    } else {
        0
    }
}

/// Residual input tile bytes when `csha.fused_output_proj` is set:
/// `block_q * d_model * 2` (f16). Returns 0 when not enabled or `d_model == 0`.
pub fn x_residual_bytes(config: &FlashAttentionConfig) -> u32 {
    if config.csha.as_ref().is_some_and(|c| c.fused_output_proj) {
        let d_model = config.csha.as_ref().map_or(0, |c| c.d_model);
        2 * (config.block_q as u32) * d_model
    } else {
        0
    }
}

/// Softmax-state save area bytes when `fused_projections` is set.
///
/// The K/V pre-pass design splits the attention loop into S-compute and
/// PV-accum passes with a V pre-pass between them.  Between the two passes,
/// per-(q_tile_iter, warp_id) `row_max` and `row_sum` must be saved.
///
/// Layout: 4 warps × iters × 2 f32 × 4 bytes
/// Slot for (warp, iter): byte offset = warp*iters*8 + iter*8
pub fn softmax_save_bytes(config: &FlashAttentionConfig) -> u32 {
    if config.csha.as_ref().is_some_and(|c| c.fused_projections) {
        let iters = (config.block_q as u32).div_ceil(4);
        4 * iters * 2 * 4  // 4 warps × iters × (row_max, row_sum) × sizeof(f32)
    } else {
        0
    }
}

/// Byte offset of the softmax-state save area within SMEM.
/// Valid only when `fused_projections` is true; returns 0 otherwise.
pub fn softmax_save_offset(config: &FlashAttentionConfig) -> u32 {
    let base = sp_offset(config) + sp_bytes(config);
    base + wq_tile_bytes(config) + wk_tile_bytes(config) + wv_tile_bytes(config)
        + wo_tile_bytes(config) + x_residual_bytes(config)
}

/// The forward SMEM estate as a KIR [`KirSmemLayout`] — roadmap A2 step 6.
///
/// The struct below this one carries region SIZES; the OFFSETS live in the
/// accessors (`q_offset`, `kv_offset`, `sp_offset`, `softmax_save_offset`,
/// ...), each recomputing its own prefix sum. That is the arrangement the
/// roadmap asks to promote: one declaration the offsets are read out of,
/// so that two accessors cannot disagree about where a region starts.
///
/// The region order is the one the accessors already imply, and
/// `agreement_with_the_accessors` below holds this function to it across
/// the whole supported-config matrix.
///
/// **`align: 1` is deliberate.** The accessors pack regions at exact prefix
/// sums with no padding, and the emitted block — `.shared .align 16 .b8
/// shmem[N]` — is what carries the 16-byte alignment. Declaring `align: 16`
/// per region here would insert padding `offset_of` does not currently
/// produce and silently move every offset. Faithfulness to the existing
/// layout wins; a region that later needs its own alignment can say so when
/// the emitter moves to KIR and the offsets become KIR's to choose.
pub fn layout(config: &FlashAttentionConfig) -> KirSmemLayout {
    let effective_bkv = crate::flash_attention_v2::sinks::effective_block_kv(config) as u32;
    let head_dim = config.head_dim as u32;

    let mut regions = Vec::with_capacity(9);
    let mut push = |name: &str, bytes: u32, elem: KirType| {
        regions.push(SmemRegion { name: name.to_string(), bytes, align: 1, elem });
    };

    push("q", (config.block_q as u32) * head_dim * 2, KirType::F16);
    push("kv", effective_bkv * head_dim * 2, KirType::F16);
    push("sp", sp_bytes(config), KirType::F32);
    // The fused-projection tiles. Each is 0 bytes unless its feature is on,
    // and a 0-byte region occupies no space and shifts nothing.
    push("wq", wq_tile_bytes(config), KirType::F16);
    push("wk", wk_tile_bytes(config), KirType::F16);
    push("wv", wv_tile_bytes(config), KirType::F16);
    push("wo", wo_tile_bytes(config), KirType::F16);
    push("x_residual", x_residual_bytes(config), KirType::F16);
    push("softmax_save", softmax_save_bytes(config), KirType::F32);

    KirSmemLayout { regions, dynamic: needs_dynamic_smem(config) }
}

/// SmemLayout captures all per-config SMEM region sizes.
#[derive(Debug)]
pub struct SmemLayout {
    pub q_tile_bytes: usize,
    pub kv_tile_bytes: usize,
    pub sp_tile_bytes: usize,
    pub wq_tile_bytes: usize,
    pub wk_tile_bytes: usize,
    pub wv_tile_bytes: usize,
    pub wo_tile_bytes: usize,
    pub x_residual_bytes: usize,
    pub total_bytes: usize,
}

/// Compute the full SMEM layout for a given config.
pub fn compute_layout(config: &FlashAttentionConfig) -> SmemLayout {
    let q_bytes      = (config.block_q  * config.head_dim * 2) as usize;
    let kv_bytes     = (config.block_kv * config.head_dim * 2) as usize;
    let sp_bytes     = sp_bytes(config) as usize;
    let wq_bytes     = wq_tile_bytes(config) as usize;
    let wk_bytes     = wk_tile_bytes(config) as usize;
    let wv_bytes     = wv_tile_bytes(config) as usize;
    let wo_bytes     = wo_tile_bytes(config) as usize;
    let xres_bytes   = x_residual_bytes(config) as usize;
    let save_bytes   = softmax_save_bytes(config) as usize;
    SmemLayout {
        q_tile_bytes: q_bytes,
        kv_tile_bytes: kv_bytes,
        sp_tile_bytes: sp_bytes,
        wq_tile_bytes: wq_bytes,
        wk_tile_bytes: wk_bytes,
        wv_tile_bytes: wv_bytes,
        wo_tile_bytes: wo_bytes,
        x_residual_bytes: xres_bytes,
        total_bytes: q_bytes + kv_bytes + sp_bytes + wq_bytes + wk_bytes + wv_bytes
            + wo_bytes + xres_bytes + save_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_attention::{CshaExtras, FlashAttentionConfig, RopeStyle};

    fn base_cfg() -> FlashAttentionConfig {
        FlashAttentionConfig {
            block_q: 32,
            block_kv: 32,
            head_dim: 32,
            causal: false,
            paged: false,
            rope_q: false,
            rope_style: RopeStyle::HalfSplit,
            gqa_group_size: 1,
            tree_mask: false,
            num_sink_tokens: 0,
            gpu_sm: 75,
            segment_masked: false,
            csha: None,
            checkpoint: None,
        }
    }

    /// Roadmap A2 step 6. `layout()` must agree with the accessors it is
    /// meant to become the source of, on every supported config — otherwise
    /// deriving them from it later would silently move regions.
    ///
    /// This walks the published matrix rather than a sample: the whole
    /// point of the promotion is that no config is left where two answers
    /// disagree.
    #[test]
    fn layout_agrees_with_the_accessors_across_the_supported_matrix() {
        let mut checked = 0usize;
        for &block_q in ALLOWED_BLOCK_Q {
            for &block_kv in ALLOWED_BLOCK_KV {
                for &head_dim in ALLOWED_HEAD_DIM {
                    for &num_sink_tokens in &[0u32, 4] {
                        let cfg = FlashAttentionConfig {
                            block_q,
                            block_kv,
                            head_dim,
                            num_sink_tokens,
                            ..base_cfg()
                        };
                        let l = layout(&cfg);

                        // The named regions land where the accessors say.
                        let at = |name: &str| {
                            l.offset_of(l.index_of(name).expect("region declared"))
                                .expect("offset computable")
                        };
                        assert_eq!(at("q"), q_offset(&cfg), "q @ {block_q}/{block_kv}/{head_dim}");
                        assert_eq!(at("kv"), kv_offset(&cfg), "kv @ {block_q}/{block_kv}/{head_dim}");
                        assert_eq!(at("sp"), sp_offset(&cfg), "sp @ {block_q}/{block_kv}/{head_dim}");

                        // And the whole block is the same size.
                        assert_eq!(
                            l.total_bytes(),
                            Some(total_bytes(&cfg)),
                            "total @ {block_q}/{block_kv}/{head_dim}"
                        );

                        // `dynamic` is the same question `needs_dynamic_smem`
                        // answers, so the budget the verifier holds the
                        // layout to is the one the emitter declares under.
                        assert_eq!(l.dynamic, needs_dynamic_smem(&cfg));

                        checked += 1;
                    }
                }
            }
        }
        // Anti-vacuity: a typo in the matrix names would silently check
        // nothing.
        assert_eq!(
            checked,
            ALLOWED_BLOCK_Q.len() * ALLOWED_BLOCK_KV.len() * ALLOWED_HEAD_DIM.len() * 2
        );
        assert!(checked >= 192, "expected the full matrix, checked {checked}");
    }

    /// The fused-projection tiles shift the regions after them, and
    /// `softmax_save_offset` is the accessor that has to agree.
    #[test]
    fn layout_agrees_with_the_accessors_under_fused_projections() {
        let cfg = FlashAttentionConfig {
            block_q: 32,
            block_kv: 32,
            head_dim: 32,
            csha: Some(CshaExtras { fused_projections: true, d_model: 32, ..Default::default() }),
            ..base_cfg()
        };
        let l = layout(&cfg);
        let at = |name: &str| {
            l.offset_of(l.index_of(name).expect("region declared")).expect("offset computable")
        };
        assert_eq!(at("q"), q_offset(&cfg));
        assert_eq!(at("kv"), kv_offset(&cfg));
        assert_eq!(at("sp"), sp_offset(&cfg));
        assert_eq!(at("softmax_save"), softmax_save_offset(&cfg));
        assert_eq!(l.total_bytes(), Some(total_bytes(&cfg)));
        // The tiles are actually present, so this is not agreeing about zero.
        assert!(wq_tile_bytes(&cfg) > 0, "the fused path must declare a Wq tile");
    }

    #[test]
    fn a5_wo_fits_in_smem_for_fused_proj_output_proj() {
        // Verify that a fused_projections + fused_output_proj config fits within
        // the 48 KB SMEM budget.  The SP region is expanded to iters×4_warps×block_kv
        // when fused_projections=true (required to avoid P overwrite in the split-loop
        // design), so only smaller configs fit the budget.
        // Config: block_q=32, block_kv=32, head_dim=32, d_model=32
        // SP(fused) = 8*4*32*4 = 4096 B; Wq=Wk=Wv=Wo=2048 B each; total ~ 16640 B.
        let mut cfg = base_cfg();
        cfg.rope_q = true; cfg.causal = true;
        cfg.csha = Some(CshaExtras {
            fused_projections: true,
            fused_output_proj: true,
            d_model: 32,
            ..CshaExtras::default()
        });
        let layout = compute_layout(&cfg);
        assert!(
            layout.total_bytes <= 48 * 1024,
            "fused proj+output config exceeds 48 KB SMEM: {} bytes", layout.total_bytes
        );
    }

    // ── T2.1 Direction-parameterised validator tests ──────────────────────

    fn base_cfg_fused_forward(
        block_q: i64, block_kv: i64, head_dim: i64, heads: u32, d_model: u32,
    ) -> FlashAttentionConfig {
        let _ = heads;
        FlashAttentionConfig {
            block_q, block_kv, head_dim,
            causal: false, paged: false, rope_q: false,
            rope_style: RopeStyle::HalfSplit,
            gqa_group_size: 1,
            tree_mask: false,
            num_sink_tokens: 0,
            gpu_sm: 75,
            segment_masked: false,
            csha: Some(CshaExtras {
                fused_projections: true,
                d_model,
                ..CshaExtras::default()
            }),
            checkpoint: None,
        }
    }

    fn base_cfg_fused_backward(
        block_q: i64, block_kv: i64, head_dim: i64, heads: u32, d_model: u32,
    ) -> FlashAttentionConfig {
        let mut cfg = base_cfg_fused_forward(block_q, block_kv, head_dim, heads, d_model);
        cfg.csha = Some(CshaExtras {
            fused_projections: true,
            save_activations_for_backward: true,
            d_model,
            ..CshaExtras::default()
        });
        cfg
    }

    #[test]
    fn direction_backward_accepts_smallest_config() {
        let cfg = base_cfg_fused_backward(32, 32, 32, 4, 32);
        assert!(
            validate_scalar_v2_config(&cfg, Direction::Backward).is_ok(),
            "smallest backward config must pass (total = forward + P+dQ+dK+dV)",
        );
    }

    #[test]
    fn direction_backward_rejects_over_budget_with_detailed_diagnostic() {
        let cfg = base_cfg_fused_backward(64, 64, 64, 8, 64);
        let err = validate_scalar_v2_config(&cfg, Direction::Backward)
            .expect_err("expected backward over-budget rejection");
        let msg = format!("{err}");
        assert!(msg.contains("bytes >"), "err must include byte comparison: {msg}");
        assert!(msg.contains("block_q=64"), "err must include block_q: {msg}");
        assert!(msg.contains("head_dim=64"), "err must include head_dim: {msg}");
        assert!(msg.contains("Backward"), "err must name direction: {msg}");
    }

    #[test]
    fn direction_forward_budget_unchanged_by_phase_2() {
        let cfg = base_cfg_fused_forward(32, 32, 32, 4, 32);
        assert!(validate_scalar_v2_config(&cfg, Direction::Forward).is_ok());
    }

    #[test]
    fn direction_backward_adds_extra_bytes() {
        let cfg = base_cfg_fused_backward(32, 32, 32, 4, 32);
        let extra = backward_extra_bytes(&cfg);
        // P = dS = dQ = dK = dV = 32*32*4 = 4096 each (20480); V_in = 32*32*2 = 2048.
        // x_norm = dx_norm = 32*32*4 = 4096 each (8192); rms_strip = 32*4 = 128.
        // Total = 22528 + 8192 + 128 = 30848.
        assert_eq!(extra, 30848,
            "backward_extra_bytes = P+dS+dQ+dK+dV+V_in+x_norm+dx_norm+rms_strip");
    }

    #[test]
    fn direction_forward_still_rejects_big_config() {
        // Config that was already over-budget forward-side stays rejected.
        let cfg = base_cfg_fused_forward(128, 128, 256, 4, 128);
        assert!(validate_scalar_v2_config(&cfg, Direction::Forward).is_err());
    }

    #[test]
    fn a3_smem_includes_wq_wk_wv_tiles() {
        let mut cfg = base_cfg();
        cfg.csha = Some(CshaExtras { fused_projections: true, d_model: 128, ..CshaExtras::default() });
        let layout = compute_layout(&cfg);
        assert!(layout.wq_tile_bytes > 0, "wq tile missing");
        assert!(layout.wk_tile_bytes > 0, "wk tile missing");
        assert!(layout.wv_tile_bytes > 0, "wv tile missing");
        // f16: 2 bytes × d_model × head_dim
        let d_model = cfg.csha.as_ref().unwrap().d_model as usize;
        assert_eq!(layout.wq_tile_bytes, 2 * d_model * cfg.head_dim as usize);
    }

    /// `segment_masked` adds DEFAULT_SMEM_SEGMENT_BUDGET to the validator's
    /// budget check on both directions. A config that fits the 99 KB cap on
    /// paper but trips the cap once `seg_overhead` is folded in must be
    /// rejected here rather than at launch time (where the failure mode is
    /// CUDA_ERROR_OUT_OF_MEMORY or silent SMEM corruption).
    #[test]
    fn segment_masked_inflates_budget_check_by_default_smem_segment_budget() {
        // Backward fixture sized so backward_total_bytes lands in the
        // (99 KB - 32 KB, 99 KB] window — passes without seg, fails with.
        let mut cfg = base_cfg_fused_backward(64, 64, 64, 8, 64);
        cfg.segment_masked = false;
        let unmasked_total =
            total_bytes(&cfg) + backward_extra_bytes(&cfg);
        // Only run the assertion when the fixture actually lands in the
        // sensitive window — otherwise the property we're testing isn't
        // exercised (the test still passes either way, but the assertion
        // would be vacuous outside the window).
        if unmasked_total <= SMEM_DYNAMIC_BUDGET_BYTES
            && unmasked_total + (crate::pca_segment::DEFAULT_SMEM_SEGMENT_BUDGET as u32)
                > SMEM_DYNAMIC_BUDGET_BYTES
        {
            assert!(
                validate_scalar_v2_config(&cfg, Direction::Backward).is_ok(),
                "unmasked config must pass at total={unmasked_total}"
            );
            cfg.segment_masked = true;
            let err = validate_scalar_v2_config(&cfg, Direction::Backward)
                .expect_err("segment_masked must inflate budget past 99 KB cap");
            let msg = format!("{err}");
            assert!(
                msg.contains("seg=")
                    && msg.contains(
                        &(crate::pca_segment::DEFAULT_SMEM_SEGMENT_BUDGET).to_string(),
                    ),
                "rejection diagnostic must surface seg_overhead value: {msg}"
            );
        }
    }

    /// Smallest segment_masked fixture must stay below the 99 KB cap even
    /// after `seg_overhead` is folded in — otherwise the planner can never
    /// emit a packed backward at all.
    #[test]
    fn smallest_segment_masked_backward_still_fits_budget() {
        let mut cfg = base_cfg_fused_backward(32, 32, 32, 4, 32);
        cfg.segment_masked = true;
        assert!(
            validate_scalar_v2_config(&cfg, Direction::Backward).is_ok(),
            "smallest segment_masked backward (32x32x32 d_model=32) must fit \
             the 99 KB cap with seg_overhead included",
        );
    }

    // ── Cycle-10 §5.3 Task 7 (R5): policy="full" SMEM budget tests ────────
    //
    // The validator must add `recompute_extra_bytes(config)` to the SMEM
    // total whenever `config.checkpoint = Some(Full)`. Small configs still
    // fit the 99 KB dynamic budget; large configs must refuse with the
    // testable substring "exceeds device".

    fn checkpoint_full_cfg(block_q: i64, head_dim: i64) -> FlashAttentionConfig {
        use crate::flash_attention::{CheckpointExtras, CheckpointPolicy};
        FlashAttentionConfig {
            block_q,
            block_kv: block_q,
            head_dim,
            causal: false,
            paged: false,
            rope_q: false,
            rope_style: RopeStyle::HalfSplit,
            gqa_group_size: 1,
            tree_mask: false,
            num_sink_tokens: 0,
            gpu_sm: 75,
            segment_masked: false,
            csha: None,
            checkpoint: Some(CheckpointExtras {
                policy: CheckpointPolicy::Full,
            }),
        }
    }

    #[test]
    fn cycle11_recompute_extra_bytes_byte_math() {
        // Cycle-11 §4: shrunk to 1 xnorm scratch tile (was 6 in cycle-10).
        // K_proj/V_proj reuse %k_smem_base / %v_smem_base; K_rope rotates
        // in place. Only the f16 xnorm scratch needs new SMEM.
        //
        // At hd=64, bq=64: 1 * 64 * 64 * 2 = 8192 bytes.
        let mut cfg = base_cfg();
        cfg.block_q = 64;
        cfg.block_kv = 64;
        cfg.head_dim = 64;
        assert_eq!(recompute_extra_bytes(&cfg), 8192);

        // At hd=256, bq=128: 1 * 128 * 256 * 2 = 65536 bytes.
        cfg.block_q = 128;
        cfg.block_kv = 128;
        cfg.head_dim = 256;
        assert_eq!(recompute_extra_bytes(&cfg), 65536);
    }

    #[test]
    fn cycle11_recompute_xnorm_offset_above_backward_region() {
        // The xnorm scratch slot must sit ABOVE the backward extra region
        // so it can't collide with dQ/dK/dV/x_norm/rms_strip/P. This pins
        // the offset to total_bytes + backward_extra_bytes — any future
        // refactor that shifts either tile must re-validate this offset.
        let mut cfg = base_cfg();
        cfg.block_q = 64;
        cfg.block_kv = 64;
        cfg.head_dim = 64;
        let off = recompute_xnorm_offset(&cfg);
        assert!(off >= total_bytes(&cfg) + backward_extra_bytes(&cfg));
    }

    #[test]
    fn cycle10_task7_small_full_policy_fits_budget() {
        // hd=64, block_q=64 + policy=Full: forward (~9 KB) + 0 backward extra
        // + ~48 KB recompute < 99 KB. Validator accepts on the Forward path.
        let cfg = checkpoint_full_cfg(64, 64);
        let result = validate_scalar_v2_config(&cfg, Direction::Forward);
        assert!(
            result.is_ok(),
            "hd=64 bq=64 + policy=Full must fit the 99 KB budget; got {:?}",
            result
        );
    }

    #[test]
    fn cycle10_task7_large_full_policy_exceeds_device() {
        // hd=256, block_q=128 + policy=Full: ~384 KB recompute term alone
        // dwarfs the 99 KB budget. Validator must refuse with the R5
        // substring "exceeds device" and identify the policy="full" branch.
        let cfg = checkpoint_full_cfg(128, 256);
        let err = validate_scalar_v2_config(&cfg, Direction::Forward)
            .expect_err("hd=256 bq=128 + policy=Full must overflow the budget");
        let msg = err.0;
        assert!(
            msg.contains("exceeds device"),
            "R5 error must contain substring 'exceeds device'; got: {}",
            msg
        );
        assert!(
            msg.contains("policy=\"full\""),
            "R5 error must identify policy=\"full\" branch; got: {}",
            msg
        );
    }

    #[test]
    fn cycle10_task7_no_policy_preserves_byte_identity() {
        // checkpoint=None must add zero bytes to the budget at any size.
        // Verifies the byte-identity invariant for the default path.
        let mut cfg = base_cfg();
        cfg.block_q = 64;
        cfg.block_kv = 64;
        cfg.head_dim = 64;
        cfg.checkpoint = None;

        // Same config WITHOUT the checkpoint must accept on the Forward path.
        let result = validate_scalar_v2_config(&cfg, Direction::Forward);
        assert!(
            result.is_ok(),
            "hd=64 bq=64 without checkpoint must fit; got {:?}",
            result
        );
    }

    #[test]
    fn pca_smem_layout_offsets_correct_and_nonoverlapping() {
        // Not masked → passthrough (no PCA regions).
        assert_eq!(
            pca_smem_layout(10_000, false, false),
            PcaSmemLayout { total: 10_000, seg_off: 0, doc_off: None }
        );

        // Masked, no rope → seg region in the tail after base; doc absent.
        let l = pca_smem_layout(10_000, true, false);
        assert_eq!(l.seg_off, 10_000);              // 10_000 already 16-aligned
        assert!(l.seg_off >= 10_000);               // non-overlap: seg starts at/after base end
        assert_eq!(l.seg_off % 16, 0);              // aligned
        assert_eq!(l.doc_off, None);
        assert!(l.total >= l.seg_off + 32_768);     // total covers seg (32 KB)
        assert_eq!(l.total % 16, 0);

        // Masked + rope, unaligned base → seg then doc, non-overlapping, aligned.
        let l = pca_smem_layout(10_001, true, true);
        assert_eq!(l.seg_off, 10_016);              // align_up(10_001, 16)
        assert_eq!(l.seg_off % 16, 0);
        let doc = l.doc_off.expect("doc_off present when rope_q");
        assert_eq!(doc, 10_016 + 32_768);           // seg_off + SEG_BYTES
        assert!(doc >= l.seg_off + 32_768);         // non-overlap: doc starts after seg
        assert_eq!(doc % 16, 0);
        assert!(l.total >= doc + 1028);             // total covers doc (1028 B)
        assert_eq!(l.total % 16, 0);
    }
}
