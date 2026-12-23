// PTX generation uses format!() extensively, including for strings with no interpolation
// (for consistency and readability in the emit_* helpers). Suppress clippy's advice
// to rewrite these as .to_string().
#![allow(clippy::useless_format)]

//! Attention kernel configuration, and the backward kernel's PTX.
//!
//! The forward kernel comes from [`crate::flash_attention_v2`], which reads the
//! configuration types defined here.
//!
//! On sm_80 and later the backward kernel multiplies with
//! `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`: each warp computes one
//! 16x8 output tile, and thread `t` holds rows `(t % 4) * 2 + t / 16` and that
//! plus 8. Tiles sit in shared memory as f32 and are converted to f16 as the
//! fragments load. It works one m-tile at a time, since unrolling all of them
//! passes the 255-register limit. Older GPUs use scalar `fma.rn.f32`; see
//! [`use_mma_path`].

/// MMA tile dimensions for mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
const MMA_M: usize = 16;
const MMA_N: usize = 8;
const MMA_K: usize = 16;

/// Minimum SM version required for f16 MMA tensor core instructions.
const MMA_MIN_SM: u32 = 80;

// ---- PTX literal helpers (see docs/superpowers/specs/2026-04-13-fa-emitter-ptx-fix-design.md) ----

/// Format a u32 bit pattern as a PTX f32 literal: `0f########`.
/// PTX rejects `0x########` for f32 immediates.
fn f32_bits(bits: u32) -> String {
    format!("0f{:08X}", bits)
}

const F32_ZERO: u32    = 0x0000_0000;

/// Emit a shared-memory store through `%smem_addr` / `%shmem_base`.
/// Callers must have emitted `.reg .u64 %smem_addr` + `.reg .u64 %shmem_base`
/// and `cvta.shared.u64 %shmem_base, shmem;` in the kernel prolog
/// (see `emit_register_declarations`).
fn emit_smem_store(ptx: &mut String, ty: &str, offset_reg: &str, val_reg: &str) {
    use std::fmt::Write;
    writeln!(ptx, "    add.s64 %smem_addr, %shmem_base, {};", offset_reg).unwrap();
    writeln!(ptx, "    st.shared.{} [%smem_addr], {};", ty, val_reg).unwrap();
}

/// Emit a shared-memory load through `%smem_addr` / `%shmem_base`.
/// The `offset_reg` must be a `.u64` register (widen with `cvt.u64.u32` first if
/// needed): it is fed to `add.s64`, so a `.u32` operand makes ptxas reject the PTX
/// with "Arguments mismatch for instruction 'add'".
fn emit_smem_load(ptx: &mut String, ty: &str, dst_reg: &str, offset_reg: &str) {
    use std::fmt::Write;
    writeln!(ptx, "    add.s64 %smem_addr, %shmem_base, {};", offset_reg).unwrap();
    writeln!(ptx, "    ld.shared.{} {}, [%smem_addr];", ty, dst_reg).unwrap();
}

/// Emit a shared load addressed by the u32 `%bwd_mma_addr` offset used throughout
/// the MMA backward tile loaders. That address arithmetic runs in u32 (byte offsets
/// into the shared window fit in 32 bits), but the load feeds the offset into
/// `add.s64`, which needs a `.u64` operand — so widen into `%bwd_mma_addr_64` first,
/// mirroring the store path's `%bwd_mma_store_addr_64`. Without this, every MMA
/// backward tile load was invalid PTX and the whole `flash_attn_bwd_main` kernel
/// failed to JIT on sm_80+ (the path real GQA pretraining runs on the RTX 5070 Ti).
fn emit_smem_load_mma(ptx: &mut String, ty: &str, dst_reg: &str) {
    ptx.push_str("    cvt.u64.u32 %bwd_mma_addr_64, %bwd_mma_addr;\n");
    emit_smem_load(ptx, ty, dst_reg, "%bwd_mma_addr_64");
}

/// Emit an `atom.shared.add.f32` through `%smem_addr` / `%shmem_base`.
/// The `offset_reg` must be a `.u64` register (widen with `cvt.u64.u32` first if needed).
fn emit_smem_atom_add_f32(ptx: &mut String, dst_reg: &str, offset_reg: &str, val_reg: &str) {
    use std::fmt::Write;
    writeln!(ptx, "    add.s64 %smem_addr, %shmem_base, {};", offset_reg).unwrap();
    writeln!(ptx, "    atom.shared.add.f32 {}, [%smem_addr], {};", dst_reg, val_reg).unwrap();
}

/// Check whether the MMA path should be used for this GPU.
pub fn use_mma_path(gpu_sm: u32) -> bool {
    gpu_sm >= MMA_MIN_SM
}

/// Whether the backward main kernel should take the MMA (tensor-core) path.
///
/// Beyond the sm gate, every backward tile dimension must divide the m16n8k16
/// fragment shape evenly. Unlike the forward, `block_kv` is an M-dimension here
/// (dV/dK tile over `block_kv` rows), so both `block_q` and `block_kv` need
/// `MMA_M`; `head_dim` is the S/dP reduction (`MMA_K`) and the dV/dK/dQ output
/// (`MMA_N`), so it needs `MMA_K` (which implies `MMA_N`). A non-dividing dim would
/// silently truncate the `k_iters`/`n_tiles`/`m_tiles` counts and drop the tail —
/// a silent-wrong gradient, not a launch failure the runtime could catch — so we
/// fall back to the scalar q-loop (correct for any head_dim) instead of emitting
/// MMA PTX.
///
/// `block_q` must additionally be a multiple of **32** (a full warp): the CTA runs
/// `block_q` threads and every warp redundantly evaluates the MMA output tile (the
/// per-warp `atom.add` accumulate is gated to warp 0 — see the PR #325 fix). A
/// sub-warp `block_q` (e.g. 16) launches a partial warp, so `mma.sync`'s missing
/// lanes yield NaN/garbage — the GPU sweep (`diag_block_size_sweep`) confirms
/// `block_q=16` MMA produces NaN. Any sub-warp `block_q` therefore routes here to
/// the (warp-count-agnostic) scalar path. Every current `backward_select_blocks`
/// entry (64/64, 32/32, 32/16) is MMA-eligible; hd128 runs tensor cores at 32/16
/// since the causal floor-start fix made asymmetric tiles safe.
fn backward_uses_mma(config: &FlashAttentionBackwardConfig) -> bool {
    use_mma_path(config.gpu_sm)
        && config.block_q % 32 == 0
        && config.block_kv % MMA_M as i64 == 0
        && config.head_dim % MMA_K as i64 == 0
}

/// Biased-exponent target for the backward's gradient prescale.
///
/// The MMA backward feeds `dO` and `dS` to `mma.sync ... f16.f16` as f16
/// operands. A gradient is not an activation: its magnitude is set by the
/// loss normalisation and the depth, and in a real pretraining step `dO`
/// elements sit around 1e-6..1e-8 — below f16's smallest NORMAL (6.1e-5) and
/// largely below its smallest subnormal (6.0e-8). Rounded to f16 as they
/// are, they keep a handful of mantissa bits or flush to zero, and `dS`
/// (`P * (dP - D)`, smaller again by the attention weight) is worse. Measured
/// against an f64 reference at Coder-1B, batch 1 x seq 2048: dQ/dK lost half
/// their norm in the top block (cosine 0.63), and the error that left behind
/// in the residual stream put 6-12% on every other parameter's gradient.
///
/// The backward is LINEAR in `dO`, so the fix is exact: phase 1 records each
/// (batch-head, q-tile)'s `max|dO|`, and phase 2 multiplies that tile's `dO`
/// and `D` by the power of two `gs` that puts the maximum in
/// `[2^BWD_GRAD_SCALE_EXP, 2^(BWD_GRAD_SCALE_EXP+1))` before any f16
/// conversion, then multiplies the tile's dQ / dK / dV contributions by
/// `1/gs` as they leave the f32 accumulators. A power-of-two multiply only
/// moves the exponent, so nothing is rounded by the scaling itself; what
/// remains is f16's 11-bit significand on each operand, the same operand
/// precision the forward has always had.
///
/// 2^6: the largest `dO` element of a tile becomes 64..128, leaving 20
/// binades of normal f16 range below it for the tile's smaller elements and
/// for `dS`, and 9 above it before `dS` could reach f16's maximum (it is
/// clamped there rather than left to become infinity — see
/// `emit_bwd_clamp_ds`).
pub const BWD_GRAD_SCALE_EXP: u32 = 6;

/// Smallest biased f32 exponent the prescale derives a scale from. Keeps both
/// `gs = 2^(127 + BWD_GRAD_SCALE_EXP - (e - 127))` and its reciprocal NORMAL
/// f32 values (a subnormal reciprocal would round the unscale). A tile whose
/// maximum is below 2^(MIN-127) — including an all-zero tile — is scaled as
/// if its maximum were exactly that.
const BWD_GRAD_EXP_MIN: u32 = BWD_GRAD_SCALE_EXP + 1;

/// Largest biased exponent of a finite f32. An infinite tile maximum (biased
/// exponent 255) is clamped to it so the derived scale stays a valid float;
/// the infinity itself still propagates to the outputs.
const BWD_GRAD_EXP_MAX: u32 = 254;

/// Derive this q-tile's gradient prescale from the phase-1 `max|dO|` word.
///
/// Reads `gmax[(bh_seq_offset + q_start) / block_q]` — `seq_len` is a
/// multiple of `block_q` (the launcher refuses ragged shapes), so that is
/// `bh * num_q_tiles + i_block` — and leaves, on every thread:
///   * `%bwd_gs`     the power-of-two scale applied to `dO` and `D`;
///   * `%bwd_ginv`   its exact reciprocal, applied to the dV contribution;
///   * `%bwd_kscale` `%scale * %bwd_ginv`, applied to the dQ / dK contributions
///     (which the unscaled kernel multiplied by `%scale` alone).
fn emit_bwd_load_grad_scale(ptx: &mut String, config: &FlashAttentionBackwardConfig) {
    ptx.push_str("    // === Gradient prescale for this q-tile (see BWD_GRAD_SCALE_EXP) ===\n");
    ptx.push_str("    add.u64 %rd_gidx, %rd16, %rd25;  // bh_seq_offset + q_start\n");
    ptx.push_str(&format!(
        "    div.u64 %rd_gidx, %rd_gidx, {};  // / block_q = bh*num_q_tiles + i_block\n",
        config.block_q
    ));
    ptx.push_str("    shl.b64 %rd_gidx, %rd_gidx, 2;\n");
    ptx.push_str("    add.u64 %rd_gidx, %rd_gmax, %rd_gidx;\n");
    ptx.push_str("    ld.global.u32 %r_gexp, [%rd_gidx];  // bits of max|dO| over the tile\n");
    ptx.push_str("    shr.u32 %r_gexp, %r_gexp, 23;      // biased exponent (sign bit is 0)\n");
    ptx.push_str(&format!("    max.u32 %r_gexp, %r_gexp, {BWD_GRAD_EXP_MIN};\n"));
    ptx.push_str(&format!("    min.u32 %r_gexp, %r_gexp, {BWD_GRAD_EXP_MAX};\n"));
    ptx.push_str(&format!(
        "    sub.u32 %r_gbits, {}, %r_gexp;     // 127 + target - (e - 127)\n",
        254 + BWD_GRAD_SCALE_EXP
    ));
    ptx.push_str("    shl.b32 %r_gbits, %r_gbits, 23;\n");
    ptx.push_str("    mov.b32 %bwd_gs, %r_gbits;         // gs = 2^(target - (e - 127))\n");
    ptx.push_str(&format!(
        "    sub.u32 %r_gbits, %r_gexp, {BWD_GRAD_SCALE_EXP};\n"
    ));
    ptx.push_str("    shl.b32 %r_gbits, %r_gbits, 23;\n");
    ptx.push_str("    mov.b32 %bwd_ginv, %r_gbits;       // 1/gs, exact\n");
    ptx.push_str("    mul.f32 %bwd_kscale, %scale, %bwd_ginv;\n\n");
}

/// Saturate `%f_ds` at f16's largest finite magnitude before it is stored for
/// the dQ / dK MMAs. `dS` is bounded by `|dO_row| * |V_row|` in the prescaled
/// units, which a pathological tile (a value vector hundreds of times its
/// usual norm, aligned with a gradient row that is all maximum) could push
/// past 65504; `cvt.rn.f16.f32` would turn that into infinity and the whole
/// step's gradient into NaN, where saturating costs one element its tail.
/// Ordered compares, so a NaN `dS` stays NaN and is still visible downstream.
fn emit_bwd_clamp_ds(ptx: &mut String) {
    ptx.push_str("    setp.gt.f32 %p_gclamp, %f_ds, 0f477FE000;  // > 65504 (f16 max)\n");
    ptx.push_str("    @%p_gclamp mov.f32 %f_ds, 0f477FE000;\n");
    ptx.push_str("    setp.lt.f32 %p_gclamp, %f_ds, 0fC77FE000;  // < -65504\n");
    ptx.push_str("    @%p_gclamp mov.f32 %f_ds, 0fC77FE000;\n");
}

/// Compile-time kill switch for the multi-warp backward launch
/// (`NSL_FA_BWD_MULTIWARP=0` -> single-warp emission, DEFAULT ON). Mirrors
/// the `NSL_FA_FWD_MMA` pattern: bit-for-bit A/B needs per-arm builds.
fn bwd_multiwarp_enabled() -> bool {
    std::env::var("NSL_FA_BWD_MULTIWARP")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// Per-step warp partition for the multi-warp MMA backward: `m_w` warp
/// groups stride the m-tiles and `w_nt` warps within a group split the
/// unrolled n-tiles. Returns None when the step's tile counts do not divide
/// evenly (exotic diag-sweep shapes) — the caller then stays single-warp.
fn bwd_step_partition(m_tiles: usize, n_tiles: usize, warps: usize) -> Option<(usize, usize)> {
    let m_w = m_tiles.min(warps);
    if !warps.is_multiple_of(m_w) {
        return None;
    }
    let w_nt = warps / m_w;
    if !w_nt.is_power_of_two() || !n_tiles.is_multiple_of(w_nt) {
        return None;
    }
    Some((m_w, w_nt))
}

/// Partition-aware head for a backward MMA m-loop: each warp's m-tile starts
/// at wid / w_nt and strides by m_w; %bwd_mma_wpart is set to wid % w_nt for
/// the nt arms. With w_nt = 1 each warp starts at m-tile wid; a single
/// launched warp degenerates to the historical m_tile=0/byte_off=0 init. `m_adv_bytes` is the per-m-tile advance of
/// %bwd_mma_m_byte_off (the same constant the loop tail adds).
fn emit_bwd_m_loop_init(ptx: &mut String, w_nt: usize, m_adv_bytes: usize) {
    let shift = w_nt.trailing_zeros();
    ptx.push_str(&format!(
        "    shr.u32 %bwd_mma_m_tile, %bwd_mma_wid, {shift};  // m-group = wid / {w_nt}\n"
    ));
    ptx.push_str(&format!(
        "    and.b32 %bwd_mma_wpart, %bwd_mma_wid, {};  // nt-part = wid % {w_nt}\n",
        w_nt - 1
    ));
    ptx.push_str(&format!(
        "    mul.lo.u32 %bwd_mma_m_byte_off, %bwd_mma_m_tile, {m_adv_bytes};\n"
    ));
}

/// Per-warp-partition arms over the unrolled n-tiles: for part p, only warps
/// with (wid % w_nt) == p execute `body(ptx, nt_range_of_p)`. Warp-uniform
/// branches, so skipping is safe (no bar.sync may appear inside `body`).
/// w_nt == 1 emits the body unguarded over the whole range.
fn emit_bwd_nt_arms(
    ptx: &mut String,
    label: &str,
    n_tiles: usize,
    w_nt: usize,
    body: &mut dyn FnMut(&mut String, std::ops::Range<usize>),
) {
    if w_nt <= 1 {
        body(ptx, 0..n_tiles);
        return;
    }
    let slice = n_tiles / w_nt;
    for part in 0..w_nt {
        ptx.push_str(&format!(
            "    setp.ne.u32 %bwd_mma_pw, %bwd_mma_wpart, {part};\n"
        ));
        ptx.push_str(&format!("    @%bwd_mma_pw bra {label}_ARM{part}_END;\n"));
        body(ptx, part * slice..(part + 1) * slice);
        ptx.push_str(&format!("{label}_ARM{part}_END:\n"));
    }
}

/// Number of warps the backward MAIN kernel is emitted for (and must be
/// launched with: the runtime derives the thread count from the `_w<N>`
/// kernel-name suffix, so name and body can never disagree).
///
/// 4 on the MMA path — the five matmul steps partition (m-tile x n-tile)
/// ownership across warps and the scalar P/dS sections go element-linear.
/// 1 otherwise: the scalar q-loop is thread-per-row by construction, and the
/// segment-masked variant keeps the audited single-warp emission (its mask
/// helpers assume the row-per-thread P/dS flow).
pub fn backward_main_warps(config: &FlashAttentionBackwardConfig) -> i64 {
    const WARPS: usize = 4;
    if !backward_uses_mma(config) || config.segment_masked || !bwd_multiwarp_enabled() {
        return 1;
    }
    let bq = config.block_q as usize;
    let bkv = config.block_kv as usize;
    let hd = config.head_dim as usize;
    // The element-linear P/dS rewrite indexes rows via shr/and.
    if !bkv.is_power_of_two() {
        return 1;
    }
    let m_tiles_q = bq / MMA_M;
    let m_tiles_kv = bkv / MMA_M;
    let n_tiles_s = bkv / MMA_N;
    let n_tiles_hd = hd / MMA_N;
    // S/dP: [m_tiles_q x n_tiles_s]; dV/dK: [m_tiles_kv x n_tiles_hd];
    // dQ: [m_tiles_q x n_tiles_hd]. All three must partition cleanly.
    if bwd_step_partition(m_tiles_q, n_tiles_s, WARPS).is_none()
        || bwd_step_partition(m_tiles_kv, n_tiles_hd, WARPS).is_none()
        || bwd_step_partition(m_tiles_q, n_tiles_hd, WARPS).is_none()
    {
        return 1;
    }
    // The persistent dK/dV register accumulators need each warp to own
    // exactly ONE dV/dK m-tile (register names carry no m index): true iff
    // m_tiles_kv <= warps, which every selector shape satisfies (1/2/4).
    if m_tiles_kv > WARPS {
        return 1;
    }
    WARPS as i64
}

/// Budget-aware backward tile-size selector, keyed by `head_dim`.
///
/// The Phase-2 backward keeps six resident SMEM tiles (Q, K, V, dO, dK-local,
/// dV-local) plus S and (on the MMA path) dP. At `block_q = block_kv = 64` that
/// footprint is ~134 KB at head_dim=64 and ~230 KB at head_dim=128 — well past the
/// 99 KB (`101376`-byte) `MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` cap shared by sm_80
/// through sm_120, so those launches fail the opt-in guard and the runtime falls
/// back to the (correct but slow) CPU backward. This picks smaller tiles for the
/// large head_dims so the footprint fits and the GPU kernel actually runs.
///
/// Asymmetric tiles (`block_q != block_kv`) are allowed: the causal q-loop start is
/// tile-ratio-aware (`emit_bwd_causal_q_loop_start` floors `j*block_kv/block_q`), which
/// fixed the historical "wrong dV under a causal mask at asymmetric tiles" bug (the old
/// start `i_block = j_block` assumed equal tile sizes and skipped live q-tiles).
/// **MMA needs full 32-lane warps**, so a `block_q < 32` deliberately routes to the
/// scalar path (see `backward_uses_mma`). Every entry must fit the *MMA-inclusive* SMEM
/// layout under 99 KB because the runtime always requests that maximum (it cannot
/// distinguish the scalar and MMA PTX it is handed).
///
/// The runtime keeps a byte-identical copy at
/// `nsl_runtime::flash_attention::select_backward_blocks` (it cannot depend on
/// nsl-codegen); `select_backward_blocks_matches_codegen` in the GPU tests pins the
/// two together. Both sides must agree because the block sizes are baked into the
/// Phase-2 kernel name (`flash_attention_bwd_main_kernel_name`) and its SMEM offsets
/// on the codegen side, and into the launch grid + dynamic-SMEM request on the
/// runtime side.
pub fn backward_select_blocks(head_dim: i64) -> (i64, i64) {
    match head_dim {
        // ≤32: the classic 64/64 tile fits (88.6 KB at hd=32). MMA. Unchanged.
        hd if hd <= 32 => (64, 64),
        // 64: 32/32 → 59 KB, 1 warp. MMA (block_q=32 % 32 == 0). GPU-verified correct
        // causal + non-causal (coder-rl head_dim; runs on tensor cores).
        64 => (32, 32),
        // 128: 32/16 → 70 KB. block_q=32 is one full warp → MMA (tensor cores).
        // Asymmetric is safe now that the causal q-loop start floors the tile ratio;
        // GPU-verified correct causal + non-causal (coder7b head_dim). Previously
        // 16/16 scalar (sub-warp block_q forced the scalar path).
        128 => (32, 16),
        // >128: nothing fits 99 KB even asymmetric (hd256 at 16/16 is ~102 KB). Keep
        // 64/64 so the launch cleanly overflows the opt-in guard → loud CPU fallback.
        _ => (64, 64),
    }
}

/// Emit the initial `i_block` (q-tile index) for the backward main kernel's inner
/// Q-tile loop into `%rd24`, given `%rd13` = `j_block` (this CTA's kv-tile index).
///
/// Causal: the first q-tile that can attend kv-tile `j` is
/// `floor(j * block_kv / block_q)` — every earlier q-tile ends before `kv_start`,
/// so all its positions are masked. The historical form `i_block = j_block`
/// implicitly assumed `block_q == block_kv`; with asymmetric tiles it started the
/// loop too LATE and silently skipped live (q-tile, kv-tile) pairs — dropping
/// dV/dK contributions for the skipped q-rows (and their dQ) — the
/// "asymmetric-causal wrong-dV" bug `diag_block_size_sweep` exposed on both the
/// MMA and scalar paths. Flooring may start on a partially-masked tile; that is
/// numerically exact because the in-tile mask is element-level on absolute
/// positions (`global_i < global_j` → P = 0), so masked elements contribute
/// nothing to any gradient. Non-causal starts at 0.
/// PCA Stage C: monotone segment break for the backward inner q-tile loop.
///
/// Emitted (segment-masked variant only) right after `%rd25 = q_start` at the
/// top of `BWD_MAIN_Q_LOOP`, before any tile loads or `bar.sync`. Packed
/// sequences carry non-decreasing segment ids, so once a q tile STARTS past
/// this KV tile's last segment (`seg[q_start] > seg[kv_end]`, the latter
/// preloaded into `%r_seg_kend` by the index prologue), every remaining q
/// tile is entirely cross-document — all its P entries are masked to zero
/// and it contributes nothing to dQ/dK/dV — so the loop can break, not just
/// skip. The branch is block-uniform (all operands are CTA-uniform), so
/// jumping over the body's `bar.sync`s is safe.
/// PCA Stage C: load `seg[global_i]` once per q row (hoisted out of the nj
/// loop — the row's segment id is nj-invariant). Emitted right after
/// `%rd31 = global_i` in both backward bodies. `%rd26` is free at both call
/// sites (its last use is the D/L shmem addressing above).
fn emit_bwd_segment_load_seg_i(ptx: &mut String, config: &FlashAttentionBackwardConfig) {
    if !config.segment_masked {
        return;
    }
    ptx.push_str("    // PCA Stage C: seg[global_i] (row-invariant, hoisted)\n");
    ptx.push_str("    add.u64 %rd26, %rd31, %rd_segrow;\n");
    ptx.push_str("    shl.b64 %rd26, %rd26, 1;           // *2 (u16)\n");
    ptx.push_str("    add.u64 %rd26, %rd26, %rd_seg;\n");
    ptx.push_str("    ld.global.u16 %r_seg_i, [%rd26];\n\n");
}

/// PCA Stage C: per-(mi,nj) segment predicate — `S = -inf` when the pair
/// crosses a document boundary, folded in exactly like the causal arm so
/// `P = exp(S - L)` underflows to zero. `recompute_gj` covers the MMA body,
/// where `%rd33 = global_j` is otherwise only computed under `causal`.
/// `tmp` must be a free u64 scratch register at the call site.
fn emit_bwd_segment_mask_pre_exp(
    ptx: &mut String,
    config: &FlashAttentionBackwardConfig,
    recompute_gj: bool,
    tmp: &str,
) {
    if !config.segment_masked {
        return;
    }
    ptx.push_str("    // PCA Stage C: segment mask -- S = -inf when seg[i] != seg[j]\n");
    if recompute_gj {
        ptx.push_str("    add.u64 %rd33, %rd14, %rd32;  // global_j = kv_start + nj\n");
    }
    ptx.push_str(&format!("    add.u64 {tmp}, %rd33, %rd_segrow;\n"));
    ptx.push_str(&format!("    shl.b64 {tmp}, {tmp}, 1;           // *2 (u16)\n"));
    ptx.push_str(&format!("    add.u64 {tmp}, {tmp}, %rd_seg;\n"));
    ptx.push_str(&format!("    ld.global.u16 %r_seg_j, [{tmp}];\n"));
    ptx.push_str("    setp.ne.u32 %p_seg, %r_seg_i, %r_seg_j;\n");
    ptx.push_str("    @%p_seg mov.f32 %f_s, 0fFF800000;  // -inf -> exp = 0\n");
}

/// PCA Stage C: force `P = 0` for cross-document pairs after the `ex2`
/// (mirrors the causal belt-and-braces store; also neutralises the
/// `-inf - (-inf) = NaN` case for rows whose LSE is `-inf`).
fn emit_bwd_segment_mask_post_exp(ptx: &mut String, config: &FlashAttentionBackwardConfig) {
    if !config.segment_masked {
        return;
    }
    ptx.push_str("    @%p_seg mov.f32 %f_p, 0f00000000;  // force P = 0 cross-doc\n");
}

fn emit_bwd_segment_qtile_break(ptx: &mut String, config: &FlashAttentionBackwardConfig) {
    if !config.segment_masked {
        return;
    }
    ptx.push_str("    // PCA Stage C: break once q tiles start past this KV tile's docs\n");
    ptx.push_str("    add.u64 %rd18, %rd25, %rd_segrow;  // segrow + q_start\n");
    ptx.push_str("    shl.b64 %rd18, %rd18, 1;           // *2 (u16)\n");
    ptx.push_str("    add.u64 %rd18, %rd18, %rd_seg;\n");
    ptx.push_str("    ld.global.u16 %r_seg_i, [%rd18];   // seg[q_start]\n");
    ptx.push_str("    setp.gt.u32 %p_seg_break, %r_seg_i, %r_seg_kend;\n");
    ptx.push_str("    @%p_seg_break bra BWD_MAIN_Q_LOOP_END;\n\n");
}

fn emit_bwd_causal_q_loop_start(ptx: &mut String, config: &FlashAttentionBackwardConfig) {
    if !config.causal {
        ptx.push_str("    mov.u64 %rd24, 0;  // i_block = 0 (non-causal)\n");
    } else if config.block_q == config.block_kv {
        // Equal tiles: floor(j*bkv/bq) == j. Keep the historical emission
        // byte-identical so symmetric configs (hd<=32 production) don't churn.
        ptx.push_str("    mov.u64 %rd24, %rd13;  // i_block = j_block (causal)\n");
    } else {
        // General floor(j_block * block_kv / block_q); one mul+div per CTA launch,
        // cost is negligible. Works for any tile sizes (no power-of-two assumption).
        ptx.push_str(&format!(
            "    mul.lo.u64 %rd24, %rd13, {};  // j_block * block_kv\n",
            config.block_kv
        ));
        ptx.push_str(&format!(
            "    div.u64 %rd24, %rd24, {};  // i_block = j_block*block_kv/block_q (causal floor start)\n",
            config.block_q
        ));
    }
}

/// RoPE interleaving style.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RopeStyle {
    /// (x[i], x[i + head_dim/2]) — LLaMA, Qwen, Mistral
    HalfSplit,
    /// (x[2i], x[2i+1]) — GPT-NeoX, GPT-J
    Adjacent,
}

/// Configuration for a FlashAttention PTX kernel variant.
///
/// Construction sites: ~115 across the codebase (no `#[derive(Default)]` —
/// every site must thread every field). When adding a new field, search for
/// `FlashAttentionConfig {` and update all literals (cycle-4 Sprint 2 worked
/// example: `num_sink_tokens` threading at 113 sites).
#[derive(Clone, Debug)]
pub struct FlashAttentionConfig {
    /// Q-tile height: rows of `Q` (and `O`) loaded into SMEM per CTA.
    /// Must be a power of two ≥ 16 (kernels emit 16-row warp bands).
    /// Cycle-2 Sprint 3 split the dkdv backward `%band_row_base` into
    /// `_q`/`_kv` axes so this can differ from `block_kv` (asymmetric
    /// tiles per forward PR #101); the dkdv dispatch predicate still
    /// gates `bq==bkv` until a caller surfaces demand.
    pub block_q: i64,
    /// KV-tile height: rows of `K`/`V` loaded into SMEM per CTA. Same
    /// constraints as `block_q`. Common values: 32, 64, 128 (the SMEM
    /// ladder in `compiler/kernel.rs`).
    pub block_kv: i64,
    /// Per-head dimension. Drives the SMEM ladder dispatch — Cycle 1
    /// shipped hd=32/64/128/256 variants per paper §6.4.
    pub head_dim: i64,
    /// Lower-triangular mask: `S[q, k] = -inf` when `k > q`. Defaults
    /// to `true` for the `@flash_attention` decorator (cycle-1 invariant).
    /// Cycle 1 added intra-tile element masking (paper §4.1); the
    /// compile-time `num_q_iters` elision is also gated here.
    pub causal: bool,
    /// Paged KV cache: K/V are sourced via a `block_table_ptr`
    /// indirection (M25 runtime, paper §3.2 inference-only).
    /// **Mutually exclusive with `segment_masked`** — see
    /// `validate()` for the enforcement.
    pub paged: bool,
    /// Apply RoPE rotation to Q (and K when `csha.fused_projections`)
    /// inside the kernel. Cycle-1 shipped the rotation PTX; cycle-2
    /// Sprint 1 wired cos/sin through `CshaSavePointers` so the
    /// forward/backward share pointers. Today both are null in the
    /// production path (rope-effectively-off) — Phase 3c-2 will source
    /// non-null tensors per `WIRE-HERE` callouts.
    pub rope_q: bool,
    /// RoPE pairing convention. The scalar forward emitter handles
    /// BOTH `RopeStyle::Adjacent` (GPT-NeoX / GPT-J: pair `x[2i]`
    /// with `x[2i+1]`) and `RopeStyle::HalfSplit` (LLaMA / Qwen: pair
    /// `x[i]` with `x[i + hd/2]`) — see `flash_attention.rs:1324` for
    /// the match. The CSHA-fused kernel emitter (`emit_rope_pair_sweep`
    /// in `csha_hooks.rs`) currently only implements `Adjacent` and
    /// asserts on `HalfSplit`; CSHA-fused `HalfSplit` support is
    /// reserved for future work.
    pub rope_style: RopeStyle,
    /// Grouped-query attention group size: `H_q / H_kv`. `1` is MHA
    /// (no sharing); `8` is typical for Llama-3-8B. Cycle-1 Sprint 5
    /// added the zero-copy stride pattern in Tier B/CSHA codegen (paper
    /// §4.2) so K/V are read with `kv_head = q_head / gqa_group_size`
    /// rather than replicated in HBM.
    pub gqa_group_size: u32,
    /// M33: Whether this attention uses a tree-structured causal mask for speculative decoding.
    pub tree_mask: bool,
    /// Paper §4.3: attention sinks. Number of always-attended initial
    /// tokens (typically 4) to stabilize streaming attention with rolling
    /// KV cache.
    ///
    /// v0 API-surface state (Sprint 2 cycle-4 + Sprint 2 cycle-5 refusal):
    /// the decorator + config + semantic validation ARE wired through,
    /// but the SMEM-cache codegen is DEFERRED to a future sprint. Configs
    /// with `num_sink_tokens > 0` are REFUSED at codegen with a clear
    /// error rather than silently producing rope-effectively-off output.
    /// The only value that flows through to PTX synthesis today is `0`
    /// (the sentinel "sinks disabled" state — users who want disabled
    /// simply omit the `@attention_sink` decorator entirely). When the
    /// SMEM-emission sprint lands, lift the refusal in
    /// `compiler/kernel.rs::attention_sink` and extend the integration
    /// test in `attention_sink_decorator_integration.rs` with a gated
    /// PTX probe.
    pub num_sink_tokens: u32,
    /// Target GPU SM version for PTX target selection (default: 52).
    pub gpu_sm: u32,
    /// PCA Tier A: when `true`, the emitter produces a segment-aware
    /// attention kernel that masks `S[i, j]` by
    /// `segment_ids[i] == segment_ids[j]` alongside the causal mask.
    /// Mutually exclusive with `paged: true` (spec §3.2).
    pub segment_masked: bool,
    /// CSHA (Compiler-Synthesized Holistic Attention) extensions.  `None`
    /// (the default) leaves the kernel functionally identical to classic
    /// FlashAttention-2.  `Some(..)` selects a CSHA-fused variant per
    /// `NSL-CSHA-Research.PDF`.
    #[doc(hidden)]
    pub csha: Option<CshaExtras>,
    /// Paper §5.3 checkpointing-aware backward extensions. `None` (the
    /// default) preserves classic backward (M14 tape fallback or fused
    /// CSHA backward). `Some(..)` selects a compiler-synthesized
    /// checkpointing strategy that recomputes prologue activations
    /// during backward instead of materializing/retaining them.
    ///
    /// v1 ships `policy="full"` only (single-variant invariant inversion
    /// per cycle-10 Refuter 3). Other policies are reserved for v2/v3.
    /// See `docs/superpowers/specs/2026-06-24-csha-checkpointing-aware-backward-design.md`.
    #[doc(hidden)]
    pub checkpoint: Option<CheckpointExtras>,
}

/// Paper §5.3 checkpointing-aware backward policy.
///
/// v1 ships a single variant (`Full`) per cycle-10 Refuter 3 invariant
/// inversion: the policy enum exists so that the kwarg parser can refuse
/// unsupported variants without inventing API surface that has no test
/// coverage. `Selective`, `SelectivePostnorm`, `Custom` are reserved for
/// v2/v3 and are explicitly refused at the semantic layer.
///
/// `Full` recomputes the entire prologue (RMSNorm + Q/K/V projections +
/// RoPE) during backward instead of materializing it from HBM saves.
/// See `docs/superpowers/specs/2026-06-24-csha-checkpointing-aware-backward-design.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CheckpointPolicy {
    /// Full prologue recompute during backward (v1 only variant).
    Full,
}

/// Paper §5.3 checkpointing-aware backward configuration carrier.
///
/// Mirrors the `CshaExtras` sub-struct pattern: adding a single
/// `Option<CheckpointExtras>` field to `FlashAttentionConfig` keeps
/// the ~371 in-tree construction sites near-zero churn (cycle-10 T2).
#[derive(Clone, Debug)]
pub struct CheckpointExtras {
    /// Active checkpointing policy. v1 ships `CheckpointPolicy::Full`.
    pub policy: CheckpointPolicy,
    /// Cycle-10 §5.3 Task 9 R9 carrier: set to `true` at wire-up time when
    /// the enclosing `@checkpoint` function is invoked from inside a
    /// `@paged_kv`-decorated model. The codegen-side dispatch fork in
    /// `flash_attention_v2/mod.rs::synthesize_backward_with_recompute`
    /// refuses (R9 substring) when this is true.
    ///
    /// Full call-graph propagation is deferred to v4 (T6). v1 trusts the
    /// wire-up site to set this; unit tests exercise the refusal directly.
    pub paged_kv_collision: bool,

    /// Cycle-11 §2 test-only R0 bypass seam. When `true`, the R0 refusal
    /// at `flash_attention_v2/mod.rs::synthesize_backward_with_recompute`
    /// is skipped and the structurally-validated PTX recompute path is
    /// emitted instead. Field exists ONLY under the `test` cfg or the
    /// `test-helpers` Cargo feature — in production builds the field is
    /// removed at compile time and R0 is unconditional.
    ///
    /// Construct via `bypass_r0_for_testing()` (chained builder), never
    /// directly. Audit production by grepping `bypass_r0_for_testing` —
    /// it must occur ONLY in `#[cfg(test)]` or test-helper modules.
    #[cfg(any(test, feature = "test-helpers"))]
    pub r0_bypass: bool,
}

impl CheckpointExtras {
    /// Construct a `Full`-policy carrier with no paged-kv collision (the
    /// default v1 shape). Used by tests and by the semantic wire-up when
    /// `@paged_kv` is NOT in the enclosing model's decorator set.
    pub fn full() -> Self {
        Self {
            policy: CheckpointPolicy::Full,
            paged_kv_collision: false,
            #[cfg(any(test, feature = "test-helpers"))]
            r0_bypass: false,
        }
    }

    /// Cycle-11 §2 test-only R0-bypass builder.
    ///
    /// **Cycle-12 status: test-helpers seam, no longer needed for R0 lift.**
    /// R0 was retired in cycle 12 (see `synthesize_backward_with_recompute`
    /// doc comment). The cfg-gated `r0_bypass` field and this builder
    /// remain so cycle-11 tests that constructed configs with the bypass
    /// continue to compile and pass — the field is now a no-op flag, and
    /// the production R0 refusal it once skipped no longer exists.
    ///
    /// Returns a carrier with `r0_bypass=true`. In cycle 11 the R0
    /// refusal at `synthesize_backward_with_recompute` consulted
    /// `r0_bypass` and skipped the refusal when set. In production the
    /// field doesn't exist (cfg-gated out) — so calls to this builder
    /// from non-test code would fail to compile, which is the desired
    /// audit posture.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn bypass_r0_for_testing(mut self) -> Self {
        self.r0_bypass = true;
        self
    }
}

/// CSHA kernel-level fusion extensions.
///
/// Stored as an optional sub-struct so that adding CSHA doesn't force
/// the many existing `FlashAttentionConfig { .. }` construction sites
/// in the codebase to change.  Callers that don't want CSHA leave
/// `csha: None`.
#[derive(Clone, Debug, Default)]
pub struct CshaExtras {
    /// Fusion level this kernel realises (1=boundary, 2=pipeline,
    /// 3=block).  0 is invalid — use `FlashAttentionConfig { csha: None
    /// }` for "no CSHA" instead.
    pub level: u8,
    /// Prologue fusion: read raw `x` and compute `RMSNorm(x)` on tiles
    /// before projecting into Q/K/V (paper §2.1).  Requires
    /// `rmsnorm_eps` and passing the norm weight pointer at launch.
    pub fused_rmsnorm: bool,
    /// Pipelined fusion (paper §2.2): compute Q/K/V projections inside
    /// the attention kernel rather than reading pre-materialised
    /// tensors.  Requires `d_model` to size the projection-weight tile.
    pub fused_projections: bool,
    /// Epilogue fusion: apply `Attn_out @ Wo` before writing out
    /// (§2.2 end, §2.3).
    pub fused_output_proj: bool,
    /// Number of attention heads actually computed.  `0` means "use
    /// the full head count from the launch parameter" — i.e. no
    /// weight-informed pruning.  A non-zero value indicates the
    /// kernel has been specialised to skip pruned heads entirely
    /// (§3.1 / §5.2 dead-head-gradient-elimination).
    pub active_heads: u32,
    /// RMSNorm epsilon baked into the prologue.  Ignored if
    /// `fused_rmsnorm` is false.
    pub rmsnorm_eps: f32,
    /// `d_model` — feature dimension fed into the fused projections.
    /// Ignored unless `fused_projections` is true.
    pub d_model: u32,
    /// When true, forward writes Q_proj, K_proj, V_proj, row_max, row_sum
    /// to HBM for backward consumption. Gated on @train mode by the
    /// compiler. Inference builds leave this false; forward pays zero
    /// extra HBM cost.
    pub save_activations_for_backward: bool,
    /// **Tier B.1 only.** When true, `tier_b1::synthesize` omits the
    /// RMSNorm prologue (`csha_hooks::emit_prologue`) entirely and
    /// expects the caller to provide `csha_x_ptr` as already-normalized,
    /// already-narrowed-to-f16, already-chunkified data in the
    /// `[d_model/chunk, bq | bkv, chunk]` f16 chunks-major HBM layout
    /// the projection cp.async expects. Used by the N4 end-to-end
    /// validation test and by future CSHA pipelines that own the
    /// narrow+chunkify pre-pass externally. Default false (RMSNorm
    /// prologue runs as before; current callers see no behavior change).
    pub skip_rmsnorm_prologue: bool,
    /// **Sprint 8 (paper §4.1) — compile-time seq_len.**  When `Some(s)`,
    /// the Tier B.2 dq/dkdv emitters treat the sequence length as a
    /// compile-time constant and elide the runtime `ceil(seq_len / bq)` /
    /// `ceil(seq_len / bkv)` shift sequence in `emit_q_iter_count_setup` /
    /// `emit_kv_iter_count_setup`, replacing it with a single
    /// `mov.u32 %num_q_iters, <const>` (and same for `%num_kv_iters`).
    /// When the single-tile criterion holds (`s <= block_q` and
    /// `s <= block_kv`) and `causal` is true, the outer tile-skip
    /// predicate is folded to the constant `1` (single tile is always
    /// active; per-element intra-tile masking still handles correctness).
    /// `None` (default) preserves the existing runtime path and produces
    /// byte-identical PTX to the pre-Sprint-8 emitters.
    pub static_seq_len: Option<u32>,
}

impl CshaExtras {
    /// CSHA level 1 preset — boundary fusion (prologue norm + epilogue
    /// RoPE).  `rope_q` should also be set on the parent config.
    pub fn level1(rmsnorm_eps: f32) -> Self {
        Self {
            level: 1,
            fused_rmsnorm: true,
            fused_projections: false,
            fused_output_proj: false,
            active_heads: 0,
            rmsnorm_eps,
            d_model: 0,
            save_activations_for_backward: false,
            skip_rmsnorm_prologue: false,
            static_seq_len: None,
        }
    }

    /// Cycle-12 R3 augmentation: Level-1 preset with `fused_projections=true`
    /// AND `save_activations_for_backward=true` so the forward path stages
    /// `x_raw` + `Wk/Wv` for the backward kv-recompute. Matches the
    /// cycle-12-eligible R3 predicate
    /// (`level >= 1 && fused_rmsnorm && fused_projections`).
    ///
    /// `d_model` must be set externally (mirrors `level2`/`level3`); the
    /// fused-projections SMEM tile size depends on it.
    ///
    /// Used by:
    ///   - tests/checkpoint_cycle11_structural.rs build_bypass_config
    ///   - tests/checkpoint_v1_integration.rs base_fusible (via field set)
    ///   - compiler/kernel.rs T1 wire-up (when @checkpoint policy=Full is
    ///     present on a fn in the @train block)
    pub fn level1_with_fused_proj(rmsnorm_eps: f32) -> Self {
        let mut x = Self::level1(rmsnorm_eps);
        x.fused_projections = true;
        // T4 (cycle 12): auto-enable forward x_raw save so backward
        // kv-recompute reads non-null x_raw_ptr.
        x.save_activations_for_backward = true;
        x
    }

    /// CSHA level 2 preset — full projection pipelining.
    pub fn level2(rmsnorm_eps: f32, d_model: u32) -> Self {
        Self {
            level: 2,
            fused_rmsnorm: true,
            fused_projections: true,
            fused_output_proj: true,
            active_heads: 0,
            rmsnorm_eps,
            d_model,
            save_activations_for_backward: false,
            skip_rmsnorm_prologue: false,
            static_seq_len: None,
        }
    }

    /// CSHA level 3 preset — full-block fusion.  At emit time this is
    /// identical to level 2; the difference is that the memory planner
    /// has confirmed the subsequent FFN also fits in SMEM, so the
    /// compiler chains them together.
    pub fn level3(rmsnorm_eps: f32, d_model: u32) -> Self {
        Self {
            level: 3,
            ..Self::level2(rmsnorm_eps, d_model)
        }
    }
}

/// Compute the kernel name encoding variant flags and tile sizes.
///
/// Format: `flash_attn_p{paged}_r{rope}_{style}_g{gqa}_c{causal}_t{tree}_q{block_q}_kv{block_kv}`
///
/// When CSHA extras are present, the name gets a `_cshaL{level}[_nN_pN_oN_hN]`
/// suffix so compiler-cached kernel bytes don't collide with the
/// non-fused baseline.
pub fn flash_attention_kernel_name(config: &FlashAttentionConfig) -> String {
    let base = format!(
        "flash_attn_p{}_r{}_{}_g{}_c{}_t{}_q{}_kv{}",
        config.paged as u8,
        config.rope_q as u8,
        match config.rope_style {
            RopeStyle::HalfSplit => "hs",
            RopeStyle::Adjacent => "adj",
        },
        config.gqa_group_size,
        config.causal as u8,
        config.tree_mask as u8,
        config.block_q,
        config.block_kv,
    );
    let with_csha = match &config.csha {
        None => base,
        Some(c) => {
            // Encode which fusion phases are active so kernel-bytes
            // caches never collide between specialisations.
            let n = c.fused_rmsnorm as u8;
            let p = c.fused_projections as u8;
            let o = c.fused_output_proj as u8;
            let h = c.active_heads;
            format!("{base}_cshaL{}_n{n}_p{p}_o{o}_h{h}", c.level)
        }
    };
    // PCA §4.3 Task 10 — append `_rope_reset_max{N}` suffix when the kernel
    // is compiled with `segment_masked && rope_q`. This differentiates the
    // RoPE-reset-aware variant from the sentinel-disabled (identity-position)
    // variant so a single binary can host BOTH variants without colliding in
    // the runtime PTX cache. `MAX_NUM_DOCS` is the compile-time SMEM bound
    // (see `pca_rope`); the suffix bakes it in so a future bound change forces
    // a fresh cache key.
    if config.segment_masked && config.rope_q {
        format!("{with_csha}_rope_reset_max{}", crate::pca_rope::MAX_NUM_DOCS)
    } else {
        with_csha
    }
}

// ── PTX emission helpers ──────────────────────────────────────────

fn emit_ptx_header(ptx: &mut String, gpu_sm: u32) {
    let version = if gpu_sm >= 90 { "8.0" } else { "7.0" };
    let target = if gpu_sm >= 90 {
        "sm_90"
    } else if gpu_sm >= 80 {
        "sm_80"
    } else {
        "sm_52"
    };
    ptx.push_str(&format!(".version {version}\n"));
    ptx.push_str(&format!(".target {target}\n"));
    ptx.push_str(".address_size 64\n\n");
}

// ── FlashAttention-2 Backward Pass ───────────────────────────────────────

/// Configuration for a FlashAttention backward PTX kernel variant.
#[derive(Clone, Debug)]
pub struct FlashAttentionBackwardConfig {
    pub block_q: i64,
    pub block_kv: i64,
    pub head_dim: i64,
    pub causal: bool,
    pub gpu_sm: u32,
    /// PCA Tier A: propagated from the upstream
    /// `FlashAttentionConfig::segment_masked`. When `true`, the
    /// backward kernel accepts a `segment_ids: *const u16` parameter
    /// and masks `dS[i, j]` by `segment_ids[i] == segment_ids[j]`
    /// alongside the causal mask (spec §3.4). No mutual-exclusion
    /// check is needed here because backward configs are always
    /// derived from a validated forward config.
    pub segment_masked: bool,
}

/// Kernel name for the Phase 1 D-correction vector kernel.
///
/// The D vector (`D[i] = sum_d dO[i,d]*O[i,d]`) is mask-independent, so the
/// segment-masked variant shares the phase-1 kernel with the plain one — no
/// `_segmask` suffix here on purpose.
pub fn flash_attention_bwd_d_kernel_name(config: &FlashAttentionBackwardConfig) -> String {
    format!("flash_attn_bwd_d_c{}_q{}", config.causal as u8, config.block_q)
}

/// Kernel name for the Phase 2 main backward kernel (dQ/dK/dV).
///
/// PCA Stage C: `_segmask` differentiates the segment-masked variant (14
/// params, reads `param_segment_ids`/`param_heads`) from the plain 12-param
/// kernel so the two never collide in the runtime PTX cache and the launch
/// arg-count always matches the entry signature.
pub fn flash_attention_bwd_main_kernel_name(config: &FlashAttentionBackwardConfig) -> String {
    let base = format!(
        "flash_attn_bwd_main_c{}_q{}_kv{}",
        config.causal as u8, config.block_q, config.block_kv
    );
    if config.segment_masked {
        format!("{base}_segmask")
    } else {
        // The `_w<N>` suffix is the launch contract: the runtime derives the
        // thread count (32*N) from the embedded name, so a multi-warp body
        // can never be launched single-warp or vice versa.
        let warps = backward_main_warps(config);
        if warps > 1 {
            format!("{base}_w{warps}")
        } else {
            base
        }
    }
}

/// Kernel name for the native-GQA Phase 2 backward entry.
///
/// P4 (pretraining memory reduction): the grouped kernel lives in the SAME
/// PTX module as the plain Phase-2 entry (`synthesize_flash_attention_backward_ptx`
/// emits both for non-segment configs), and the runtime derives this name by
/// appending `_gqa` to the plain name it was handed — keep the suffix rule and
/// this function in sync with `nsl_flash_attention_backward`'s name derivation.
/// Only emitted for `!segment_masked` configs: the segment path requires the
/// forward-saved LSE, and the fused forward declines GQA inputs, so a
/// segment-masked grouped kernel would be unreachable, untested code.
pub fn flash_attention_bwd_main_gqa_kernel_name(config: &FlashAttentionBackwardConfig) -> String {
    format!("{}_gqa", flash_attention_bwd_main_kernel_name(config))
}

/// Compute shared memory bytes needed by the Phase 2 backward kernel.
pub fn backward_shared_mem_bytes(config: &FlashAttentionBackwardConfig) -> u32 {
    let pad = 4i64;
    let hd_padded = config.head_dim + pad;
    let tile_bytes = |rows: i64, cols: i64| -> i64 { rows * cols * 4 };
    let q_tile = tile_bytes(config.block_q, hd_padded);
    let k_tile = tile_bytes(config.block_kv, hd_padded);
    let v_tile = tile_bytes(config.block_kv, hd_padded);
    let do_tile = tile_bytes(config.block_q, hd_padded);
    // Multi-warp: dK/dV accumulate in persistent per-warp registers — no
    // SMEM tiles (17.4 KB back at 32/32/hd64 => 2 CTAs/SM). The runtime's
    // launch-time twin keys the same branch off the `_w<N>` kernel-name
    // suffix it already parses for the thread count.
    let (dk_local, dv_local) = if backward_main_warps(config) > 1 {
        (0, 0)
    } else {
        (
            tile_bytes(config.block_kv, hd_padded),
            tile_bytes(config.block_kv, hd_padded),
        )
    };
    let s_tile = tile_bytes(config.block_q, config.block_kv);
    // dP tile: workspace for MMA dP = dO@V^T results (needed alongside P in S_tile for dS computation)
    let dp_tile = if backward_uses_mma(config) {
        tile_bytes(config.block_q, config.block_kv)
    } else {
        0
    };
    let d_vec = config.block_q * 4;
    let l_vec = config.block_q * 4;
    (q_tile + k_tile + v_tile + do_tile + dk_local + dv_local + s_tile + dp_tile + d_vec + l_vec)
        as u32
}

/// Synthesize PTX for the FlashAttention-2 backward pass.
///
/// Returns a tuple of two null-terminated PTX byte vectors:
///   - `.0` — Phase 1: D-correction vector kernel
///   - `.1` — Phase 2: main dQ/dK/dV kernel module. For non-segment configs
///     this module carries TWO entries: the classic MHA kernel and the
///     native-GQA grouped kernel (`<name>_gqa`, see
///     `flash_attention_bwd_main_gqa_kernel_name`). The runtime picks the
///     entry at launch time from the K tensor's head count, so the variant
///     table, FFI signature, and wengert lowering stay unchanged.
pub fn synthesize_flash_attention_backward_ptx(
    config: &FlashAttentionBackwardConfig,
) -> (Vec<u8>, Vec<u8>) {
    // Phase 1: D-correction vector
    let mut ptx1 = String::with_capacity(2048);
    emit_ptx_header(&mut ptx1, config.gpu_sm);
    emit_flash_attention_bwd_d(&mut ptx1, config);
    ptx1.push('\0');

    // Phase 2: main backward kernel (dQ/dK/dV)
    let mut ptx2 = String::with_capacity(32768);
    emit_ptx_header(&mut ptx2, config.gpu_sm);
    // Dynamic shared memory, declared ONCE at MODULE scope (before the
    // entries; both entries `cvta` the same window and the launcher sizes it
    // per launch). `backward_shared_mem_bytes` exceeds the 48 KB static cap
    // for all but the smallest head_dim (e.g. 70.5 KB at head_dim=32), so a
    // fixed-size static `.shared` array inside the function fails at launch
    // with CUDA_ERROR_INVALID_VALUE. PTX requires the `.extern .shared`
    // declaration at module scope, mirroring the v2 emitter
    // (flash_attention_v2/mod.rs). `kernel_launch` opts in via
    // cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES) for non-zero requests.
    ptx2.push_str(".extern .shared .align 16 .b8 shmem[];\n\n");
    emit_flash_attention_bwd_main(&mut ptx2, config, false);
    if !config.segment_masked {
        // Native-GQA grouped entry (P4): grid.x is the fused batch*kv_head
        // index; the kernel loops the group's q-heads internally, so dK/dV
        // accumulate deterministically in one CTA's SMEM instead of via the
        // expand-KV envelope's materialized tensors. Not emitted for
        // segment-masked configs — see flash_attention_bwd_main_gqa_kernel_name.
        emit_flash_attention_bwd_main(&mut ptx2, config, true);
    }
    ptx2.push('\0');

    (ptx1.into_bytes(), ptx2.into_bytes())
}

/// Emit the Phase 1 D-correction vector kernel.
///
/// Computes `D[bh, i] = sum_d( dO[bh, i, d] * O[bh, i, d] )` for each position i.
/// Grid: `(B*nh, ceil(S/block_q), 1)` with `block_q` threads per block.
fn emit_flash_attention_bwd_d(ptx: &mut String, config: &FlashAttentionBackwardConfig) {
    let kernel_name = flash_attention_bwd_d_kernel_name(config);

    // Entry point and parameters
    ptx.push_str(&format!(".visible .entry {} (\n", kernel_name));
    ptx.push_str("    .param .u64 dout_ptr,\n");
    ptx.push_str("    .param .u64 out_ptr,\n");
    ptx.push_str("    .param .u64 d_ptr,\n");
    ptx.push_str("    .param .u64 seq_len,\n");
    ptx.push_str("    .param .u64 head_dim,\n");
    ptx.push_str("    .param .u64 gmax_ptr\n");
    ptx.push_str(")\n");
    ptx.push_str("{\n");

    // Register declarations
    ptx.push_str("    .reg .u32 %r<10>;\n");
    ptx.push_str("    .reg .u64 %rd<20>;\n");
    ptx.push_str("    .reg .f32 %f<6>;\n");
    ptx.push_str("    .reg .pred %p<3>;\n\n");

    // Load parameters
    ptx.push_str("    ld.param.u64 %rd1, [dout_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd2, [out_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd3, [d_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd4, [seq_len];\n");
    ptx.push_str("    ld.param.u64 %rd5, [head_dim];\n\n");

    // Compute bh = blockIdx.x
    ptx.push_str("    // bh = blockIdx.x\n");
    ptx.push_str("    mov.u32 %r1, %ctaid.x;\n");
    ptx.push_str("    cvt.u64.u32 %rd6, %r1;\n\n");

    // Compute pos = blockIdx.y * blockDim.x + threadIdx.x
    ptx.push_str("    // pos = blockIdx.y * blockDim.x + threadIdx.x\n");
    ptx.push_str("    mov.u32 %r2, %ctaid.y;\n");
    ptx.push_str("    mov.u32 %r3, %ntid.x;\n");
    ptx.push_str("    mul.lo.u32 %r4, %r2, %r3;\n");
    ptx.push_str("    mov.u32 %r5, %tid.x;\n");
    ptx.push_str("    add.u32 %r4, %r4, %r5;\n");
    ptx.push_str("    cvt.u64.u32 %rd7, %r4;\n\n");

    // Bounds check: if pos >= seq_len, skip
    ptx.push_str("    // Bounds check\n");
    ptx.push_str("    setp.ge.u64 %p1, %rd7, %rd4;\n");
    ptx.push_str(&format!("    @%p1 bra {}_DONE;\n\n", kernel_name));

    // base = (bh * seq_len + pos) * head_dim, byte offset = base * 4
    ptx.push_str("    // base = (bh * seq_len + pos) * head_dim\n");
    ptx.push_str("    mul.lo.u64 %rd8, %rd6, %rd4;\n");  // bh * seq_len
    ptx.push_str("    add.u64 %rd8, %rd8, %rd7;\n");      // + pos
    ptx.push_str("    mul.lo.u64 %rd8, %rd8, %rd5;\n");   // * head_dim
    ptx.push_str("    shl.b64 %rd8, %rd8, 2;\n\n");       // * 4 (sizeof f32)

    // Compute dout_base and out_base pointers
    ptx.push_str("    // dout_base, out_base pointers\n");
    ptx.push_str("    add.u64 %rd9, %rd1, %rd8;\n");
    ptx.push_str("    add.u64 %rd10, %rd2, %rd8;\n\n");

    // Dot product loop: sum = sum_d(dO[base+d] * O[base+d])
    ptx.push_str("    // Dot product across head_dim\n");
    ptx.push_str("    mov.f32 %f1, 0f00000000;\n");        // sum = 0.0
    ptx.push_str("    mov.f32 %f4, 0f00000000;\n");        // row max|dO| = 0.0
    ptx.push_str("    mov.u64 %rd11, 0;\n");               // d = 0
    ptx.push_str(&format!("{}_LOOP:\n", kernel_name));
    ptx.push_str("    setp.ge.u64 %p2, %rd11, %rd5;\n");
    ptx.push_str(&format!("    @%p2 bra {}_STORE;\n", kernel_name));
    ptx.push_str("    shl.b64 %rd12, %rd11, 2;\n");        // d * 4
    ptx.push_str("    add.u64 %rd13, %rd9, %rd12;\n");
    ptx.push_str("    add.u64 %rd14, %rd10, %rd12;\n");
    ptx.push_str("    ld.global.f32 %f2, [%rd13];\n");
    ptx.push_str("    ld.global.f32 %f3, [%rd14];\n");
    ptx.push_str("    fma.rn.f32 %f1, %f2, %f3, %f1;\n"); // sum += dout * out
    ptx.push_str("    abs.f32 %f5, %f2;\n");
    ptx.push_str("    max.f32 %f4, %f4, %f5;\n");          // a NaN operand is ignored
    ptx.push_str("    add.u64 %rd11, %rd11, 1;\n");
    ptx.push_str(&format!("    bra {}_LOOP;\n\n", kernel_name));

    // Store D[bh * seq_len + pos]
    ptx.push_str(&format!("{}_STORE:\n", kernel_name));
    ptx.push_str("    // D[bh * seq_len + pos] = sum\n");
    ptx.push_str("    mul.lo.u64 %rd15, %rd6, %rd4;\n");  // bh * seq_len
    ptx.push_str("    add.u64 %rd15, %rd15, %rd7;\n");     // + pos
    ptx.push_str("    shl.b64 %rd15, %rd15, 2;\n");        // * 4
    ptx.push_str("    add.u64 %rd15, %rd3, %rd15;\n");
    ptx.push_str("    st.global.f32 [%rd15], %f1;\n\n");

    // gmax[bh * num_q_tiles + q_tile] = max(.., row max|dO|). The bit pattern
    // of a non-negative float orders like the float, so an unsigned atomic max
    // over the bits is the float max; the launcher zeroes the buffer. Phase 2
    // turns each word into that tile's power-of-two gradient prescale
    // (BWD_GRAD_SCALE_EXP).
    ptx.push_str("    // gmax[bh * nctaid.y + ctaid.y] = max(.., max_d |dO|)\n");
    ptx.push_str("    ld.param.u64 %rd16, [gmax_ptr];\n");
    ptx.push_str("    mov.u32 %r6, %nctaid.y;\n");
    ptx.push_str("    mul.lo.u32 %r7, %r1, %r6;\n");      // bh * num_q_tiles
    ptx.push_str("    add.u32 %r7, %r7, %r2;\n");         // + q_tile
    ptx.push_str("    cvt.u64.u32 %rd17, %r7;\n");
    ptx.push_str("    shl.b64 %rd17, %rd17, 2;\n");
    ptx.push_str("    add.u64 %rd17, %rd16, %rd17;\n");
    ptx.push_str("    mov.b32 %r8, %f4;\n");
    ptx.push_str("    atom.global.max.u32 %r9, [%rd17], %r8;\n\n");

    ptx.push_str(&format!("{}_DONE:\n", kernel_name));
    ptx.push_str("    ret;\n");
    ptx.push_str("}\n");
}

// ---------------------------------------------------------------------------
// Phase 2: Main backward kernel (dQ / dK / dV)
// ---------------------------------------------------------------------------
//
// Grid: (B*nh, ceil(S/block_kv), 1)
// Each thread-block owns one (batch-head, kv-tile). The inner loop sweeps over
// Q tiles, computing dK/dV locally and atomicAdd-ing into dQ.
//
// Thread assignment: block_q threads per block. Each thread owns one Q-row (mi)
// and iterates over KV positions and head_dim sequentially (scalar FMA path).

/// Shared memory padding (f32 elements) added to head_dim in 2-D tiles to avoid
/// bank conflicts during transpose-style access patterns.
const BWD_PAD: i64 = 4;

/// Emit the complete Phase 2 backward main kernel PTX (one `.visible .entry`).
///
/// The module-scope `.extern .shared` window is declared by the caller
/// (`synthesize_flash_attention_backward_ptx`) — PTX allows exactly one such
/// declaration per module, shared by the plain and `_gqa` entries.
///
/// `gqa == false` — the classic MHA kernel: `blockIdx.x` is the fused
/// `batch*head` index, K/V/dK/dV share Q's head count. Emission is
/// byte-identical to the historical single-entry module.
///
/// `gqa == true` (P4, native grouped-query backward) — `blockIdx.x` is the
/// fused `batch*kv_head` index. K/V (and dK/dV) are `[b, kv_h, s, d]`; the
/// kernel loads this CTA's K/V tile ONCE, then loops the group's q-heads
/// (`groups = heads / kv_heads`, both runtime params) around the unchanged
/// q-tile loop, rebasing the Q/dO/dQ/D/L offsets (`%rd15`/`%rd16`) per group
/// member. dK/dV accumulate across ALL group members in this CTA's SMEM
/// accumulators and store once — the group reduction never touches global
/// atomics, so determinism matches the MHA kernel (dQ keeps the same
/// cross-CTA `atom.global.add` it always had). Labels are function-scoped in
/// PTX, so both entries reuse the same `BWD_MAIN_*` label set.
fn emit_flash_attention_bwd_main(
    ptx: &mut String,
    config: &FlashAttentionBackwardConfig,
    gqa: bool,
) {
    let kernel_name = if gqa {
        flash_attention_bwd_main_gqa_kernel_name(config)
    } else {
        flash_attention_bwd_main_kernel_name(config)
    };

    // Entry point
    ptx.push_str(&format!(".visible .entry {} (\n", kernel_name));
    ptx.push_str("    .param .u64 param_dout,\n");
    ptx.push_str("    .param .u64 param_q,\n");
    ptx.push_str("    .param .u64 param_k,\n");
    ptx.push_str("    .param .u64 param_v,\n");
    ptx.push_str("    .param .u64 param_dq,\n");
    ptx.push_str("    .param .u64 param_dk,\n");
    ptx.push_str("    .param .u64 param_dv,\n");
    ptx.push_str("    .param .u64 param_d,\n");
    ptx.push_str("    .param .u64 param_lse,\n");
    ptx.push_str("    .param .f32 param_scale,\n");
    ptx.push_str("    .param .u64 param_seq_len,\n");
    if config.segment_masked {
        // PCA Stage C: segment-masked variant appends two params at the END
        // so the plain 12-param signature stays byte-identical (SASS
        // baselines). `param_heads` exists because the kernel's blockIdx.x
        // is a fused batch*head index and segment_ids is per-batch-row
        // ([B, S] u16) — recovering batch_idx needs the head count, which
        // the plain param list never carried.
        ptx.push_str("    .param .u64 param_head_dim,\n");
        ptx.push_str("    .param .u64 param_segment_ids,\n");
        ptx.push_str("    .param .u64 param_heads,\n");
    } else if gqa {
        // P4: grouped entry appends the head counts at the END (same
        // stay-byte-identical rule as the segmask params above). Runtime
        // values so the per-head_dim variant table needs no per-ratio rows.
        ptx.push_str("    .param .u64 param_head_dim,\n");
        ptx.push_str("    .param .u64 param_heads,\n");
        ptx.push_str("    .param .u64 param_kv_heads,\n");
    } else {
        ptx.push_str("    .param .u64 param_head_dim,\n");
    }
    // Per-(batch-head, q-tile) max|dO| words written by phase 1, LAST in every
    // variant's list. The scalar body does not read it (it has no f16
    // operands); it is declared there too because the launcher cannot tell
    // which body it was handed.
    ptx.push_str("    .param .u64 param_gmax\n");
    ptx.push_str(")\n");
    ptx.push_str("{\n");

    // Launch thread count: 32*warps on the multi-warp MMA path, block_q
    // otherwise (the historical contract). Must match the runtime's parse of
    // the `_w<N>` kernel-name suffix.
    let warps = backward_main_warps(config);
    let nthreads = if warps > 1 {
        32 * warps
    } else {
        config.block_q
    };
    emit_bwd_main_registers(ptx, config, gqa);
    if backward_uses_mma(config) {
        emit_bwd_mma_registers(ptx, config, warps);
    }
    emit_bwd_main_param_loads(ptx, config, gqa);
    emit_bwd_main_index_computation(ptx, config, gqa);
    emit_bwd_main_load_kv_tiles(ptx, config, gqa, nthreads);
    if warps > 1 {
        // Multi-warp: dK/dV accumulate in persistent per-warp registers, so
        // there are no SMEM tiles to zero (and no barrier needed — registers
        // are thread-private). Zeroing ALL nt slices on every thread is
        // harmless; each warp only ever accumulates and stores its own.
        ptx.push_str("    // === Zero persistent dK/dV register accumulators ===\n");
        let n_tiles_hd = (config.head_dim as usize) / MMA_N;
        for nt in 0..n_tiles_hd {
            for r in 0..4 {
                ptx.push_str(&format!(
                    "    mov.f32 %bwd_dvp_{nt}_{r}, {};\n",
                    f32_bits(F32_ZERO)
                ));
                ptx.push_str(&format!(
                    "    mov.f32 %bwd_dkp_{nt}_{r}, {};\n",
                    f32_bits(F32_ZERO)
                ));
            }
        }
    } else {
        emit_bwd_main_init_dk_dv(ptx, config, nthreads);
    }
    if gqa {
        // Group loop head: iterate the q-heads sharing this CTA's kv-head.
        // The trip count (%rd_gqa_g) is CTA-uniform, so the loop branches are
        // uniform and jumping around the body's bar.syncs is safe. Each
        // iteration rebases the Q-side offsets the q-tile loop reads:
        //   %rd15 = qh * seq_len * head_dim   (Q/dO/dQ element offset)
        //   %rd16 = qh * seq_len              (D/L row offset)
        // The q-tile loop body only READS %rd15/%rd16, so re-deriving them
        // here is the entire per-head state change.
        ptx.push_str("    // === Native-GQA group loop over this kv-head's q-heads ===\n");
        ptx.push_str("    mov.u64 %rd_gqa_gi, 0;\n");
        ptx.push_str("BWD_MAIN_GQA_GROUP:\n");
        ptx.push_str("    setp.ge.u64 %p_gqa, %rd_gqa_gi, %rd_gqa_g;\n");
        ptx.push_str("    @%p_gqa bra BWD_MAIN_GQA_GROUP_DONE;\n");
        ptx.push_str("    add.u64 %rd15, %rd_gqa_qh0, %rd_gqa_gi;  // qh = qh_base + gi\n");
        ptx.push_str("    mul.lo.u64 %rd16, %rd15, %rd9;   // qh * seq_len => bh_seq_offset\n");
        ptx.push_str("    mul.lo.u64 %rd15, %rd16, %rd10;  // * head_dim => bh_elem_offset\n\n");
    }
    if backward_uses_mma(config) {
        emit_bwd_main_q_tile_loop_mma(ptx, config, warps);
    } else {
        emit_bwd_main_q_tile_loop_scalar(ptx, config);
    }
    if gqa {
        ptx.push_str("    add.u64 %rd_gqa_gi, %rd_gqa_gi, 1;  // next q-head in group\n");
        ptx.push_str("    bra BWD_MAIN_GQA_GROUP;\n");
        ptx.push_str("BWD_MAIN_GQA_GROUP_DONE:\n\n");
    }
    if warps > 1 {
        emit_bwd_main_store_dk_dv_regs(ptx, config, gqa, warps);
    } else {
        emit_bwd_main_store_dk_dv(ptx, config, gqa, nthreads);
    }

    ptx.push_str("    ret;\n");
    ptx.push_str("}\n");
}

/// Register declarations for the backward main kernel.
fn emit_bwd_main_registers(ptx: &mut String, config: &FlashAttentionBackwardConfig, gqa: bool) {
    if config.segment_masked {
        // PCA Stage C: segment-mask registers. Declared first (and only for
        // the segment variant) so the plain kernel's register block stays
        // byte-identical.
        ptx.push_str("    .reg .u64 %rd_seg, %rd_segrow;\n");
        ptx.push_str("    .reg .u32 %r_seg_i, %r_seg_j, %r_seg_kend;\n");
        ptx.push_str("    .reg .pred %p_seg, %p_seg_break;\n");
    }
    if gqa {
        // P4: named GQA registers (group loop + kv-side base). Named so they
        // can never collide with the numbered scratch (%rd18..%rd63) the
        // q-tile loop bodies burn through, and declared first so the plain
        // kernel's register block stays byte-identical.
        ptx.push_str("    .reg .u64 %rd_gqa_h, %rd_gqa_kvh, %rd_gqa_g;\n");
        ptx.push_str("    .reg .u64 %rd_gqa_gi, %rd_gqa_qh0, %rd_gqa_kvoff;\n");
        ptx.push_str("    .reg .pred %p_gqa;\n");
    }
    ptx.push_str("    // === Register declarations ===\n");
    ptx.push_str("    .reg .u32 %r<32>;\n");
    ptx.push_str("    .reg .u64 %rd<64>;\n");
    ptx.push_str("    .reg .f32 %f<32>;\n");
    ptx.push_str("    .reg .pred %p<16>;\n");
    ptx.push_str("    .reg .f32 %scale;\n");
    ptx.push_str("    .reg .f32 %log2e;\n");
    ptx.push_str("    mov.f32 %log2e, 0f3FB8AA3B;  // 1.4426950408 (log2(e))\n");
    // Named accumulators for clarity
    ptx.push_str("    .reg .f32 %f_sum;\n");
    ptx.push_str("    .reg .f32 %f_s;\n");
    ptx.push_str("    .reg .f32 %f_p;\n");
    ptx.push_str("    .reg .f32 %f_dp;\n");
    ptx.push_str("    .reg .f32 %f_ds;\n");
    ptx.push_str("    .reg .f32 %f_val;\n");
    ptx.push_str("    .reg .f32 %f_d_val;\n");
    ptx.push_str("    .reg .f32 %f_l_val;\n");
    ptx.push_str("    .reg .f32 %f_tmp;\n");
    ptx.push_str("    .reg .f32 %f_discard;  // sink for atom.shared.add.f32 return value\n");
    // Dedicated scratch for the coalesced tile-copy helper
    // (emit_bwd_coalesced_tile_copy). Named so the copy loops can never
    // collide with the numbered scratch the surrounding q-loop bodies hold
    // live across a copy (%rd24 = i_block, %rd25 = q_start, %rd26 = the
    // tile's global base).
    ptx.push_str("    .reg .u64 %rd_cp<6>;\n");
    ptx.push_str("    .reg .f32 %f_cp;\n");
    // Gradient prescale (emit_bwd_load_grad_scale): the phase-1 max|dO|
    // buffer, the index/exponent scratch, and the per-q-tile scale triple.
    ptx.push_str("    .reg .u64 %rd_gmax, %rd_gidx;\n");
    ptx.push_str("    .reg .u32 %r_gexp, %r_gbits;\n");
    ptx.push_str("    .reg .f32 %bwd_gs, %bwd_ginv, %bwd_kscale;\n");
    ptx.push_str("    .reg .pred %p_gclamp;\n");
    // SMEM addressing prolog — the emit_smem_store / emit_smem_load / emit_smem_atom
    // helpers (used throughout both the scalar and MMA q-tile loops) address shared
    // memory as `add.s64 %smem_addr, %shmem_base, <offset>` + `st/ld/atom.shared
    // [%smem_addr]`. Without these declarations and the generic-address init the
    // whole Phase 2 kernel is invalid PTX (undeclared %smem_addr/%shmem_base). The
    // `.shared shmem[...]` array is declared by `emit_flash_attention_bwd_main`
    // before this function runs, so `cvta.shared.u64 %shmem_base, shmem` resolves.
    ptx.push_str("    .reg .u64 %smem_addr;\n");
    ptx.push_str("    .reg .u64 %shmem_base;\n");
    ptx.push_str("    cvta.shared.u64 %shmem_base, shmem;\n\n");
}

/// Load kernel parameters into registers.
fn emit_bwd_main_param_loads(ptx: &mut String, config: &FlashAttentionBackwardConfig, gqa: bool) {
    ptx.push_str("    // === Parameter loads ===\n");
    ptx.push_str("    ld.param.u64 %rd0, [param_dout];\n");
    ptx.push_str("    ld.param.u64 %rd1, [param_q];\n");
    ptx.push_str("    ld.param.u64 %rd2, [param_k];\n");
    ptx.push_str("    ld.param.u64 %rd3, [param_v];\n");
    ptx.push_str("    ld.param.u64 %rd4, [param_dq];\n");
    ptx.push_str("    ld.param.u64 %rd5, [param_dk];\n");
    ptx.push_str("    ld.param.u64 %rd6, [param_dv];\n");
    ptx.push_str("    ld.param.u64 %rd7, [param_d];\n");
    ptx.push_str("    ld.param.u64 %rd8, [param_lse];\n");
    ptx.push_str("    ld.param.f32 %scale, [param_scale];\n");
    ptx.push_str("    ld.param.u64 %rd9, [param_seq_len];\n");
    ptx.push_str("    ld.param.u64 %rd10, [param_head_dim];\n");
    ptx.push_str("    ld.param.u64 %rd_gmax, [param_gmax];\n\n");
    if config.segment_masked {
        // PCA Stage C: base pointer of the [B, S] u16 segment-id buffer and
        // the head count (to recover batch_idx from the fused bh block index).
        ptx.push_str("    ld.param.u64 %rd_seg, [param_segment_ids];\n");
        ptx.push_str("    ld.param.u64 %rd_segrow, [param_heads];\n\n");
    }
    if gqa {
        // P4: runtime head counts — the grouped kernel derives batch/kv/group
        // indices from these, keeping the variant table per-head_dim only.
        ptx.push_str("    ld.param.u64 %rd_gqa_h, [param_heads];\n");
        ptx.push_str("    ld.param.u64 %rd_gqa_kvh, [param_kv_heads];\n\n");
    }
}

/// Compute thread/block indices and the base pointers for this thread-block's
/// (batch-head, kv-tile) assignment.
///
/// GQA entry (P4): `blockIdx.x` is the fused `batch*kv_head` index. This
/// prologue derives the kv-side element offset (`%rd_gqa_kvoff`, consumed by
/// the K/V tile loads and the dK/dV stores) and the group's first fused
/// q-head index (`%rd_gqa_qh0 = batch*heads + kv*groups` — the same
/// consecutive-block head mapping as `flash_attention_backward_cpu_gqa` and
/// the expand envelope). `%rd15`/`%rd16` are NOT set here — the group loop in
/// `emit_flash_attention_bwd_main` rebases them per q-head.
fn emit_bwd_main_index_computation(
    ptx: &mut String,
    config: &FlashAttentionBackwardConfig,
    gqa: bool,
) {
    ptx.push_str("    // === Index computation ===\n");
    if gqa {
        ptx.push_str("    // blockIdx.x = bkv (batch*kv_head), blockIdx.y = j_block (KV tile)\n");
    } else {
        ptx.push_str("    // blockIdx.x = bh (batch*head), blockIdx.y = j_block (KV tile)\n");
    }
    ptx.push_str("    mov.u32 %r0, %tid.x;\n");
    ptx.push_str("    mov.u32 %r1, %ctaid.x;\n");
    ptx.push_str("    mov.u32 %r2, %ctaid.y;\n");
    ptx.push_str("    cvt.u64.u32 %rd11, %r0;  // tid\n");
    if gqa {
        ptx.push_str("    cvt.u64.u32 %rd12, %r1;  // bkv\n");
    } else {
        ptx.push_str("    cvt.u64.u32 %rd12, %r1;  // bh\n");
    }
    ptx.push_str("    cvt.u64.u32 %rd13, %r2;  // j_block\n\n");

    // kv_start = j_block * block_kv
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd14, %rd13, {};  // kv_start = j_block * block_kv\n",
        config.block_kv
    ));

    if gqa {
        // kv-side element offset into [B*kv_h, S, hd] — K/V and dK/dV bases.
        ptx.push_str("    mul.lo.u64 %rd_gqa_kvoff, %rd12, %rd9;   // bkv * seq_len\n");
        ptx.push_str("    mul.lo.u64 %rd_gqa_kvoff, %rd_gqa_kvoff, %rd10;  // * head_dim\n");
        // groups = heads / kv_heads (caller guarantees exact division — the
        // runtime only dispatches this entry when heads % kv_heads == 0).
        ptx.push_str("    div.u64 %rd_gqa_g, %rd_gqa_h, %rd_gqa_kvh;  // groups = heads / kv_heads\n");
        // qh_base = (bkv / kv_heads) * heads + (bkv % kv_heads) * groups.
        // %rd15/%rd16 are free scratch until the group loop assigns them.
        ptx.push_str("    div.u64 %rd15, %rd12, %rd_gqa_kvh;  // batch = bkv / kv_heads\n");
        ptx.push_str("    rem.u64 %rd16, %rd12, %rd_gqa_kvh;  // kv = bkv % kv_heads\n");
        ptx.push_str("    mul.lo.u64 %rd_gqa_qh0, %rd15, %rd_gqa_h;  // batch * heads\n");
        ptx.push_str("    mul.lo.u64 %rd16, %rd16, %rd_gqa_g;        // kv * groups\n");
        ptx.push_str("    add.u64 %rd_gqa_qh0, %rd_gqa_qh0, %rd16;   // qh_base\n\n");
    } else {
        // bh_offset = bh * seq_len * head_dim  (element offset into [B*nh, S, hd])
        ptx.push_str("    mul.lo.u64 %rd15, %rd12, %rd9;   // bh * seq_len\n");
        ptx.push_str("    mul.lo.u64 %rd15, %rd15, %rd10;   // * head_dim  => bh_elem_offset\n");

        // bh_seq_offset = bh * seq_len  (element offset into [B*nh, S])
        ptx.push_str("    mul.lo.u64 %rd16, %rd12, %rd9;    // bh * seq_len => bh_seq_offset\n\n");
    }

    if config.segment_masked {
        // PCA Stage C: %rd_segrow currently holds `heads` (see param loads).
        // Convert it in place to the batch's row offset into the [B, S] u16
        // segment-id buffer: segrow = (bh / heads) * seq_len.
        ptx.push_str("    // segment row base: (bh / heads) * seq_len\n");
        ptx.push_str("    div.u64 %rd_segrow, %rd12, %rd_segrow;  // batch_idx = bh / heads\n");
        ptx.push_str("    mul.lo.u64 %rd_segrow, %rd_segrow, %rd9;  // * seq_len\n");
        // Preload this KV tile's LAST row segment id once — the q-tile loop
        // uses it for the monotone break test (segment ids are non-decreasing
        // along a packed sequence, so once a q tile starts past this segment
        // every later q tile does too).
        ptx.push_str(&format!(
            "    add.u64 %rd18, %rd14, {};  // kv_start + block_kv\n",
            config.block_kv
        ));
        ptx.push_str("    min.u64 %rd18, %rd18, %rd9;   // clamp to seq_len\n");
        ptx.push_str("    sub.u64 %rd18, %rd18, 1;      // kv tile last row\n");
        ptx.push_str("    add.u64 %rd18, %rd18, %rd_segrow;\n");
        ptx.push_str("    shl.b64 %rd18, %rd18, 1;      // *2 (u16)\n");
        ptx.push_str("    add.u64 %rd18, %rd18, %rd_seg;\n");
        ptx.push_str("    ld.global.u16 %r_seg_kend, [%rd18];\n\n");
    }

    // num_q_tiles = ceil(seq_len / block_q)
    ptx.push_str(&format!(
        "    add.u64 %rd17, %rd9, {};  // seq_len + block_q - 1\n",
        config.block_q - 1
    ));
    ptx.push_str(&format!(
        "    div.u64 %rd17, %rd17, {};  // num_q_tiles = ceil(seq_len / block_q)\n\n",
        config.block_q
    ));
}

/// Load K[j_block] and V[j_block] tiles into shared memory.
///
/// GQA entry: K/V are `[b, kv_h, s, d]`, so the base offset is the kv-side
/// `%rd_gqa_kvoff` instead of the q-side `%rd15` — the only difference from
/// the plain emission (the tile is loaded once per CTA and reused by every
/// q-head in the group).
/// Coalesced global<->shared tile copy for the backward's [rows, head_dim]
/// tiles (K/V once per CTA, Q/dO every q-iteration, dK/dV at store time).
///
/// The historical loops assigned thread = row (outer) and walked head_dim
/// serially (inner), so at any instant the active lanes touched addresses
/// `head_dim * 4` bytes apart — every warp-wide access split into 32 separate
/// transactions. This helper assigns warp w -> rows w, w+nwarps, ... and lane
/// l -> columns l, l+32, ...: consecutive lanes hit consecutive f32s, one
/// 128B transaction per warp access. The per-thread element count is
/// unchanged and each element is read/written exactly once by exactly one
/// thread, so the copy is numerics-identical to the old loop — only the
/// access ORDER across lanes changes.
///
/// `nthreads` is the launch's thread count (block_q today; the Phase-B
/// multi-warp launch passes its larger count). The coalesced form needs full
/// warps; a sub-warp or non-multiple-of-32 count (diag sweeps use bq=16)
/// falls back to the historical row-per-thread loop, which is correct for
/// any count.
///
/// `global_base_reg` holds the tile's global BYTE base and is only read.
/// Clobbers: %rd_cp0..%rd_cp5, %f_cp, %p1, %p2 (declared in
/// emit_bwd_main_registers; the numbered scratch the q-loop keeps live
/// across copies — %rd24/%rd25/%rd26 — is untouched).
fn emit_bwd_coalesced_tile_copy(
    ptx: &mut String,
    label: &str,
    rows: i64,
    head_dim: i64,
    hd_padded: i64,
    nthreads: i64,
    global_base_reg: &str,
    smem_byte_off: i64,
    to_smem: bool,
    // Multiply each element by this f32 register on its way into SMEM (the
    // gradient prescale of the dO tile); `None` copies verbatim.
    scale_reg: Option<&str>,
) {
    assert!(scale_reg.is_none() || to_smem, "a scaled copy is a load into SMEM");
    let hd_bytes = head_dim * 4;
    let hdp_bytes = hd_padded * 4;
    if nthreads % 32 != 0 {
        // Historical row-per-thread loop (any thread count).
        ptx.push_str(&format!("    mov.u64 %rd_cp0, %rd11;  // row = tid\n"));
        ptx.push_str(&format!("{label}:\n"));
        ptx.push_str(&format!("    setp.ge.u64 %p1, %rd_cp0, {rows};\n"));
        ptx.push_str(&format!("    @%p1 bra {label}_DONE;\n"));
        ptx.push_str("    mov.u64 %rd_cp4, 0;  // col byte = 0\n");
        ptx.push_str(&format!(
            "    mul.lo.u64 %rd_cp2, %rd_cp0, {hd_bytes};\n"
        ));
        ptx.push_str(&format!(
            "    add.u64 %rd_cp2, {global_base_reg}, %rd_cp2;  // global row base\n"
        ));
        ptx.push_str(&format!(
            "    mul.lo.u64 %rd_cp3, %rd_cp0, {hdp_bytes};\n"
        ));
        ptx.push_str(&format!(
            "    add.u64 %rd_cp3, %rd_cp3, {smem_byte_off};  // smem row byte off\n"
        ));
        ptx.push_str(&format!("{label}_C:\n"));
        ptx.push_str(&format!("    setp.ge.u64 %p2, %rd_cp4, {hd_bytes};\n"));
        ptx.push_str(&format!("    @%p2 bra {label}_C_DONE;\n"));
        emit_bwd_tile_copy_element(ptx, to_smem, scale_reg);
        ptx.push_str("    add.u64 %rd_cp4, %rd_cp4, 4;\n");
        ptx.push_str(&format!("    bra {label}_C;\n"));
        ptx.push_str(&format!("{label}_C_DONE:\n"));
        ptx.push_str(&format!("    add.u64 %rd_cp0, %rd_cp0, {nthreads};\n"));
        ptx.push_str(&format!("    bra {label};\n"));
        ptx.push_str(&format!("{label}_DONE:\n\n"));
        return;
    }
    let nwarps = nthreads / 32;
    ptx.push_str(&format!(
        "    // coalesced copy: warp w -> rows w, w+{nwarps}, ...; lane l -> cols l, l+32, ...\n"
    ));
    ptx.push_str("    shr.b64 %rd_cp0, %rd11, 5;   // row = warp id\n");
    ptx.push_str("    and.b64 %rd_cp1, %rd11, 31;  // lane\n");
    ptx.push_str("    shl.b64 %rd_cp1, %rd_cp1, 2; // lane byte offset\n");
    ptx.push_str(&format!("{label}:\n"));
    ptx.push_str(&format!("    setp.ge.u64 %p1, %rd_cp0, {rows};\n"));
    ptx.push_str(&format!("    @%p1 bra {label}_DONE;\n"));
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd_cp2, %rd_cp0, {hd_bytes};\n"
    ));
    ptx.push_str(&format!(
        "    add.u64 %rd_cp2, {global_base_reg}, %rd_cp2;  // global row base\n"
    ));
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd_cp3, %rd_cp0, {hdp_bytes};\n"
    ));
    ptx.push_str(&format!(
        "    add.u64 %rd_cp3, %rd_cp3, {smem_byte_off};  // smem row byte off\n"
    ));
    ptx.push_str("    mov.u64 %rd_cp4, %rd_cp1;    // col byte = lane*4\n");
    ptx.push_str(&format!("{label}_C:\n"));
    ptx.push_str(&format!("    setp.ge.u64 %p2, %rd_cp4, {hd_bytes};\n"));
    ptx.push_str(&format!("    @%p2 bra {label}_C_DONE;\n"));
    emit_bwd_tile_copy_element(ptx, to_smem, scale_reg);
    ptx.push_str("    add.u64 %rd_cp4, %rd_cp4, 128;  // += 32 lanes * 4B\n");
    ptx.push_str(&format!("    bra {label}_C;\n"));
    ptx.push_str(&format!("{label}_C_DONE:\n"));
    ptx.push_str(&format!("    add.u64 %rd_cp0, %rd_cp0, {nwarps};\n"));
    ptx.push_str(&format!("    bra {label};\n"));
    ptx.push_str(&format!("{label}_DONE:\n\n"));
}

/// One element move for emit_bwd_coalesced_tile_copy: %rd_cp2 = global row
/// base, %rd_cp3 = smem row byte offset, %rd_cp4 = column byte offset.
fn emit_bwd_tile_copy_element(ptx: &mut String, to_smem: bool, scale_reg: Option<&str>) {
    if to_smem {
        ptx.push_str("    add.u64 %rd_cp5, %rd_cp2, %rd_cp4;\n");
        ptx.push_str("    ld.global.f32 %f_cp, [%rd_cp5];\n");
        if let Some(scale) = scale_reg {
            ptx.push_str(&format!("    mul.f32 %f_cp, %f_cp, {scale};\n"));
        }
        ptx.push_str("    add.u64 %rd_cp5, %rd_cp3, %rd_cp4;\n");
        emit_smem_store(ptx, "f32", "%rd_cp5", "%f_cp");
    } else {
        ptx.push_str("    add.u64 %rd_cp5, %rd_cp3, %rd_cp4;\n");
        emit_smem_load(ptx, "f32", "%f_cp", "%rd_cp5");
        ptx.push_str("    add.u64 %rd_cp5, %rd_cp2, %rd_cp4;\n");
        ptx.push_str("    st.global.f32 [%rd_cp5], %f_cp;\n");
    }
}

fn emit_bwd_main_load_kv_tiles(
    ptx: &mut String,
    config: &FlashAttentionBackwardConfig,
    gqa: bool,
    nthreads: i64,
) {
    let hd_padded = config.head_dim + BWD_PAD;
    let k_tile_elems = config.block_kv * hd_padded;
    let _v_tile_elems = config.block_kv * hd_padded;
    let k_tile_bytes = k_tile_elems * 4;
    let v_offset = k_tile_bytes;
    let kv_base_reg = if gqa { "%rd_gqa_kvoff" } else { "%rd15" };

    ptx.push_str("    // === Load K[j_block] and V[j_block] into shared memory ===\n");

    // K global base = k_ptr + (kv_elem_offset + kv_start * head_dim) * 4
    ptx.push_str("    mul.lo.u64 %rd18, %rd14, %rd10;   // kv_start * head_dim\n");
    ptx.push_str(&format!(
        "    add.u64 %rd18, {kv_base_reg}, %rd18;       // bh_elem_offset + kv_start*hd\n"
    ));
    ptx.push_str("    shl.b64 %rd18, %rd18, 2;           // * 4 bytes\n");
    ptx.push_str("    add.u64 %rd18, %rd2, %rd18;        // k_global_base\n\n");

    // V global base (same layout)
    ptx.push_str("    mul.lo.u64 %rd19, %rd14, %rd10;   // kv_start * head_dim\n");
    ptx.push_str(&format!("    add.u64 %rd19, {kv_base_reg}, %rd19;\n"));
    ptx.push_str("    shl.b64 %rd19, %rd19, 2;\n");
    ptx.push_str("    add.u64 %rd19, %rd3, %rd19;        // v_global_base\n\n");

    // Cooperative coalesced load of the K tile (padded rows) into shmem[0..]
    ptx.push_str("    // Load K tile (with padding) into shmem[0..]\n");
    emit_bwd_coalesced_tile_copy(
        ptx,
        "BWD_MAIN_LOAD_K",
        config.block_kv,
        config.head_dim,
        hd_padded,
        nthreads,
        "%rd18",
        0,
        true,
        None,
    );

    // Load V tile: shmem offset = v_offset
    ptx.push_str(&format!(
        "    // Load V tile into shmem[{}..]\n",
        v_offset
    ));
    emit_bwd_coalesced_tile_copy(
        ptx,
        "BWD_MAIN_LOAD_V",
        config.block_kv,
        config.head_dim,
        hd_padded,
        nthreads,
        "%rd19",
        v_offset,
        true,
        None,
    );

    ptx.push_str("    bar.sync 0;  // K and V tiles loaded\n\n");
}

/// Zero-initialize dK_local and dV_local in shared memory.
fn emit_bwd_main_init_dk_dv(
    ptx: &mut String,
    config: &FlashAttentionBackwardConfig,
    nthreads: i64,
) {
    let hd_padded = config.head_dim + BWD_PAD;
    let k_tile_bytes = config.block_kv * hd_padded * 4;
    let v_tile_bytes = config.block_kv * hd_padded * 4;
    let q_tile_bytes = config.block_q * hd_padded * 4;
    let do_tile_bytes = config.block_q * hd_padded * 4;
    let dk_offset = k_tile_bytes + v_tile_bytes + q_tile_bytes + do_tile_bytes;
    let dk_elems = config.block_kv * hd_padded;
    let dv_offset = dk_offset + dk_elems * 4;
    let dv_elems = config.block_kv * hd_padded;

    ptx.push_str("    // === Zero-initialize dK_local and dV_local in shared memory ===\n");
    ptx.push_str("    mov.u64 %rd20, %rd11;  // idx = tid\n");
    ptx.push_str("BWD_MAIN_ZERO_DK:\n");
    ptx.push_str(&format!(
        "    setp.ge.u64 %p0, %rd20, {};\n",
        dk_elems
    ));
    ptx.push_str("    @%p0 bra BWD_MAIN_ZERO_DK_DONE;\n");
    ptx.push_str("    shl.b64 %rd21, %rd20, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd21, %rd21, {};  // + dK shmem offset\n",
        dk_offset
    ));
    emit_smem_store(ptx, "f32", "%rd21", "0f00000000");
    ptx.push_str(&format!(
        "    add.u64 %rd20, %rd20, {};  // stride by launch threads\n",
        nthreads
    ));
    ptx.push_str("    bra BWD_MAIN_ZERO_DK;\n");
    ptx.push_str("BWD_MAIN_ZERO_DK_DONE:\n\n");

    ptx.push_str("    mov.u64 %rd20, %rd11;  // idx = tid\n");
    ptx.push_str("BWD_MAIN_ZERO_DV:\n");
    ptx.push_str(&format!(
        "    setp.ge.u64 %p0, %rd20, {};\n",
        dv_elems
    ));
    ptx.push_str("    @%p0 bra BWD_MAIN_ZERO_DV_DONE;\n");
    ptx.push_str("    shl.b64 %rd21, %rd20, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd21, %rd21, {};  // + dV shmem offset\n",
        dv_offset
    ));
    emit_smem_store(ptx, "f32", "%rd21", "0f00000000");
    ptx.push_str(&format!(
        "    add.u64 %rd20, %rd20, {};  // stride by launch threads\n",
        nthreads
    ));
    ptx.push_str("    bra BWD_MAIN_ZERO_DV;\n");
    ptx.push_str("BWD_MAIN_ZERO_DV_DONE:\n");

    ptx.push_str("    bar.sync 0;  // dK/dV zeroed\n\n");
}

/// Emit the inner Q-tile loop using scalar FMA path (sm_52+).
/// All 7 computation steps (3a-3g) use per-thread scalar dot products.
fn emit_bwd_main_q_tile_loop_scalar(ptx: &mut String, config: &FlashAttentionBackwardConfig) {
    let hd_padded = config.head_dim + BWD_PAD;
    let k_tile_bytes = config.block_kv * hd_padded * 4;
    let v_tile_bytes = config.block_kv * hd_padded * 4;
    let q_shmem_offset = k_tile_bytes + v_tile_bytes;
    let do_shmem_offset = q_shmem_offset + config.block_q * hd_padded * 4;
    let dk_shmem_offset = do_shmem_offset + config.block_q * hd_padded * 4;
    let dv_shmem_offset = dk_shmem_offset + config.block_kv * hd_padded * 4;
    let s_shmem_offset = dv_shmem_offset + config.block_kv * hd_padded * 4;
    let d_shmem_offset = s_shmem_offset + config.block_q * config.block_kv * 4;
    let l_shmem_offset = d_shmem_offset + config.block_q * 4;

    ptx.push_str("    // === Inner Q-tile loop ===\n");

    // i_block loop start: causal-aware floor start (see emit_bwd_causal_q_loop_start).
    emit_bwd_causal_q_loop_start(ptx, config);

    ptx.push_str("BWD_MAIN_Q_LOOP:\n");
    ptx.push_str("    setp.ge.u64 %p0, %rd24, %rd17;  // i_block >= num_q_tiles?\n");
    ptx.push_str("    @%p0 bra BWD_MAIN_Q_LOOP_END;\n\n");

    // q_start = i_block * block_q
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd25, %rd24, {};  // q_start = i_block * block_q\n",
        config.block_q
    ));
    emit_bwd_segment_qtile_break(ptx, config);

    // Load Q[i_block] into shmem[q_shmem_offset..]
    ptx.push_str(&format!(
        "    // Load Q[i_block] into shmem[{}..]\n",
        q_shmem_offset
    ));
    // q_global_base = q_ptr + (bh_elem_offset + q_start * head_dim) * 4
    ptx.push_str("    mul.lo.u64 %rd26, %rd25, %rd10;  // q_start * head_dim\n");
    ptx.push_str("    add.u64 %rd26, %rd15, %rd26;\n");
    ptx.push_str("    shl.b64 %rd26, %rd26, 2;\n");
    ptx.push_str("    add.u64 %rd26, %rd1, %rd26;  // q_global_base\n");

    // Cooperative coalesced load of the Q tile rows
    emit_bwd_coalesced_tile_copy(
        ptx,
        "BWD_MAIN_LOAD_Q",
        config.block_q,
        config.head_dim,
        hd_padded,
        config.block_q,
        "%rd26",
        q_shmem_offset,
        true,
        None,
    );

    // Load dO[i_block] into shmem[do_shmem_offset..]
    ptx.push_str(&format!(
        "    // Load dO[i_block] into shmem[{}..]\n",
        do_shmem_offset
    ));
    ptx.push_str("    mul.lo.u64 %rd26, %rd25, %rd10;\n");
    ptx.push_str("    add.u64 %rd26, %rd15, %rd26;\n");
    ptx.push_str("    shl.b64 %rd26, %rd26, 2;\n");
    ptx.push_str("    add.u64 %rd26, %rd0, %rd26;  // dO_global_base\n");

    emit_bwd_coalesced_tile_copy(
        ptx,
        "BWD_MAIN_LOAD_DO",
        config.block_q,
        config.head_dim,
        hd_padded,
        config.block_q,
        "%rd26",
        do_shmem_offset,
        true,
        None,
    );

    // Load D[i_block] and L[i_block] vectors into shmem
    ptx.push_str("    // Load D[i_block] and L[i_block] into shmem\n");
    // Each thread loads one element if tid < block_q
    ptx.push_str(&format!(
        "    setp.ge.u64 %p1, %rd11, {};  // tid >= block_q?\n",
        config.block_q
    ));
    ptx.push_str("    @%p1 bra BWD_MAIN_LOAD_DL_DONE;\n");
    // D[bh * seq_len + q_start + tid]
    ptx.push_str("    add.u64 %rd26, %rd16, %rd25;  // bh_seq_offset + q_start\n");
    ptx.push_str("    add.u64 %rd26, %rd26, %rd11;  // + tid\n");
    ptx.push_str("    shl.b64 %rd26, %rd26, 2;\n");
    ptx.push_str("    add.u64 %rd27, %rd7, %rd26;   // d_ptr + offset\n");
    ptx.push_str("    ld.global.f32 %f0, [%rd27];\n");
    // Store to D_vec in shmem
    ptx.push_str("    shl.b64 %rd28, %rd11, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd28, %rd28, {};  // + D_vec shmem offset\n",
        d_shmem_offset
    ));
    emit_smem_store(ptx, "f32", "%rd28", "%f0");
    // L[bh * seq_len + q_start + tid]
    ptx.push_str("    add.u64 %rd27, %rd8, %rd26;   // lse_ptr + offset\n");
    ptx.push_str("    ld.global.f32 %f0, [%rd27];\n");
    ptx.push_str("    shl.b64 %rd28, %rd11, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd28, %rd28, {};  // + L_vec shmem offset\n",
        l_shmem_offset
    ));
    emit_smem_store(ptx, "f32", "%rd28", "%f0");
    ptx.push_str("BWD_MAIN_LOAD_DL_DONE:\n");
    ptx.push_str("    bar.sync 0;  // Q, dO, D, L loaded\n\n");

    // Each thread is assigned mi = tid (one Q row per thread).
    // Thread iterates over all KV positions nj in the tile.
    ptx.push_str("    // === Compute steps 3a-3g for mi = tid ===\n");
    ptx.push_str("    // Each thread handles one Q row (mi = tid)\n");
    ptx.push_str(&format!(
        "    setp.ge.u64 %p0, %rd11, {};  // skip if tid >= block_q\n",
        config.block_q
    ));
    ptx.push_str("    @%p0 bra BWD_MAIN_STEPS_DONE;\n\n");

    // Load D[mi] and L[mi] from shmem
    ptx.push_str("    shl.b64 %rd26, %rd11, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd27, %rd26, {};\n",
        d_shmem_offset
    ));
    emit_smem_load(ptx, "f32", "%f_d_val", "%rd27"); // D[mi]
    ptx.push_str(&format!(
        "    add.u64 %rd27, %rd26, {};\n",
        l_shmem_offset
    ));
    emit_smem_load(ptx, "f32", "%f_l_val", "%rd27"); // L[mi] (logsumexp)
    ptx.push('\n');

    // global_i = q_start + mi
    ptx.push_str("    add.u64 %rd31, %rd25, %rd11;  // global_i = q_start + tid\n\n");
    emit_bwd_segment_load_seg_i(ptx, config);

    // Inner loop over nj (KV positions in tile)
    ptx.push_str("    mov.u64 %rd32, 0;  // nj = 0\n");
    ptx.push_str("BWD_MAIN_NJ_LOOP:\n");
    ptx.push_str(&format!(
        "    setp.ge.u64 %p1, %rd32, {};  // nj >= block_kv?\n",
        config.block_kv
    ));
    ptx.push_str("    @%p1 bra BWD_MAIN_NJ_DONE;\n\n");

    // global_j = kv_start + nj
    ptx.push_str("    add.u64 %rd33, %rd14, %rd32;  // global_j = kv_start + nj\n\n");

    // Step 3a: S[mi][nj] = sum_d(Q[mi,d] * K[nj,d]) * scale
    ptx.push_str("    // Step 3a: S[mi][nj] = Q[mi,:] . K[nj,:] * scale\n");
    ptx.push_str("    mov.f32 %f_sum, 0f00000000;\n");
    ptx.push_str("    mov.u64 %rd34, 0;  // d = 0\n");
    ptx.push_str("BWD_MAIN_S_DOT:\n");
    ptx.push_str("    setp.ge.u64 %p2, %rd34, %rd10;\n");
    ptx.push_str("    @%p2 bra BWD_MAIN_S_DOT_DONE;\n");
    // Q[mi, d] from shmem: q_shmem_offset + (mi * hd_padded + d) * 4
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd35, %rd11, {};  // mi * hd_padded\n",
        hd_padded
    ));
    ptx.push_str("    add.u64 %rd35, %rd35, %rd34;  // + d\n");
    ptx.push_str("    shl.b64 %rd35, %rd35, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd35, %rd35, {};\n",
        q_shmem_offset
    ));
    emit_smem_load(ptx, "f32", "%f_val", "%rd35");
    // K[nj, d] from shmem: (nj * hd_padded + d) * 4
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd36, %rd32, {};  // nj * hd_padded\n",
        hd_padded
    ));
    ptx.push_str("    add.u64 %rd36, %rd36, %rd34;  // + d\n");
    ptx.push_str("    shl.b64 %rd36, %rd36, 2;\n");
    emit_smem_load(ptx, "f32", "%f_tmp", "%rd36");
    ptx.push_str("    fma.rn.f32 %f_sum, %f_val, %f_tmp, %f_sum;\n");
    ptx.push_str("    add.u64 %rd34, %rd34, 1;\n");
    ptx.push_str("    bra BWD_MAIN_S_DOT;\n");
    ptx.push_str("BWD_MAIN_S_DOT_DONE:\n");
    ptx.push_str("    mul.f32 %f_s, %f_sum, %scale;  // S *= scale\n\n");

    // Step 3b: P = exp(S - L), with causal mask
    ptx.push_str("    // Step 3b: P = exp(S - L), causal mask\n");
    if config.causal {
        // If global_i < global_j then P = 0 (causal mask)
        ptx.push_str("    // Causal: P = 0 if global_i < global_j\n");
        ptx.push_str("    setp.lt.u64 %p3, %rd31, %rd33;  // global_i < global_j?\n");
        ptx.push_str("    @%p3 mov.f32 %f_s, 0fFF800000;  // set S = -inf so exp = 0\n");
    }
    emit_bwd_segment_mask_pre_exp(ptx, config, false, "%rd36");
    ptx.push_str("    sub.f32 %f_tmp, %f_s, %f_l_val;  // S - L\n");
    ptx.push_str("    mul.f32 %f_tmp, %f_tmp, %log2e;   // * log2(e)\n");
    ptx.push_str("    ex2.approx.f32 %f_p, %f_tmp;      // P = exp(S - L)\n");
    if config.causal {
        // Ensure exactly zero for masked positions (exp(-inf) should be 0 but be safe)
        ptx.push_str("    @%p3 mov.f32 %f_p, 0f00000000;  // force P = 0 for masked\n");
    }
    emit_bwd_segment_mask_post_exp(ptx, config);
    ptx.push('\n');

    // Store S[mi][nj] = P (actually store P, the attention weight) into S_tile in shmem
    // for later use in steps 3c, 3e
    ptx.push_str("    // Store P[mi][nj] into S_tile in shmem\n");
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd35, %rd11, {};  // mi * block_kv\n",
        config.block_kv
    ));
    ptx.push_str("    add.u64 %rd35, %rd35, %rd32;  // + nj\n");
    ptx.push_str("    shl.b64 %rd35, %rd35, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd35, %rd35, {};  // + S_tile shmem offset\n",
        s_shmem_offset
    ));
    emit_smem_store(ptx, "f32", "%rd35", "%f_p");

    // Step 3c: dV_local[nj][d] += P[mi][nj] * dO[mi][d]
    ptx.push_str("    // Step 3c: dV_local[nj][d] += P[mi][nj] * dO[mi][d]\n");
    ptx.push_str("    mov.u64 %rd34, 0;  // d = 0\n");
    ptx.push_str("BWD_MAIN_DV_ACCUM:\n");
    ptx.push_str("    setp.ge.u64 %p2, %rd34, %rd10;\n");
    ptx.push_str("    @%p2 bra BWD_MAIN_DV_ACCUM_DONE;\n");
    // dO[mi, d] from shmem
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd35, %rd11, {};  // mi * hd_padded\n",
        hd_padded
    ));
    ptx.push_str("    add.u64 %rd35, %rd35, %rd34;\n");
    ptx.push_str("    shl.b64 %rd35, %rd35, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd35, %rd35, {};\n",
        do_shmem_offset
    ));
    emit_smem_load(ptx, "f32", "%f_val", "%rd35"); // dO[mi][d]
    // dV_local[nj, d] shmem address
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd36, %rd32, {};  // nj * hd_padded\n",
        hd_padded
    ));
    ptx.push_str("    add.u64 %rd36, %rd36, %rd34;\n");
    ptx.push_str("    shl.b64 %rd36, %rd36, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd36, %rd36, {};\n",
        dv_shmem_offset
    ));
    // Atomic add to shared memory — multiple threads (different mi values)
    // accumulate to the same dV[nj][d] slot concurrently. Without atomics,
    // the read-modify-write would race and produce wrong gradients.
    // atom.shared.add.f32 requires sm_60+ (Pascal); our scalar path targets
    // sm_52 minimum but correctness on sm_52 would need a bar.sync restructure.
    // For the target hardware (RTX 5070 Ti, sm_120) this is optimal.
    ptx.push_str("    mul.f32 %f_tmp, %f_p, %f_val;     // P * dO[d]\n");
    ptx.push_str("    // dV[nj][d] += P * dO[d]\n");
    emit_smem_atom_add_f32(ptx, "%f_discard", "%rd36", "%f_tmp");
    ptx.push_str("    add.u64 %rd34, %rd34, 1;\n");
    ptx.push_str("    bra BWD_MAIN_DV_ACCUM;\n");
    ptx.push_str("BWD_MAIN_DV_ACCUM_DONE:\n\n");

    // Step 3d: dP[mi][nj] = sum_d(dO[mi,d] * V[nj,d])
    ptx.push_str("    // Step 3d: dP[mi][nj] = dO[mi,:] . V[nj,:]\n");
    ptx.push_str("    mov.f32 %f_sum, 0f00000000;\n");
    ptx.push_str("    mov.u64 %rd34, 0;\n");
    ptx.push_str("BWD_MAIN_DP_DOT:\n");
    ptx.push_str("    setp.ge.u64 %p2, %rd34, %rd10;\n");
    ptx.push_str("    @%p2 bra BWD_MAIN_DP_DOT_DONE;\n");
    // dO[mi, d]
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd35, %rd11, {};  // mi * hd_padded\n",
        hd_padded
    ));
    ptx.push_str("    add.u64 %rd35, %rd35, %rd34;\n");
    ptx.push_str("    shl.b64 %rd35, %rd35, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd35, %rd35, {};\n",
        do_shmem_offset
    ));
    emit_smem_load(ptx, "f32", "%f_val", "%rd35");
    // V[nj, d]
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd36, %rd32, {};  // nj * hd_padded\n",
        hd_padded
    ));
    ptx.push_str("    add.u64 %rd36, %rd36, %rd34;\n");
    ptx.push_str("    shl.b64 %rd36, %rd36, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd36, %rd36, {};  // V tile shmem offset\n",
        k_tile_bytes  // V comes right after K
    ));
    emit_smem_load(ptx, "f32", "%f_tmp", "%rd36");
    ptx.push_str("    fma.rn.f32 %f_sum, %f_val, %f_tmp, %f_sum;\n");
    ptx.push_str("    add.u64 %rd34, %rd34, 1;\n");
    ptx.push_str("    bra BWD_MAIN_DP_DOT;\n");
    ptx.push_str("BWD_MAIN_DP_DOT_DONE:\n");
    ptx.push_str("    mov.f32 %f_dp, %f_sum;  // dP[mi][nj]\n\n");

    // Step 3e: dS = P * (dP - D)
    ptx.push_str("    // Step 3e: dS[mi][nj] = P[mi][nj] * (dP[mi][nj] - D[mi])\n");
    ptx.push_str("    sub.f32 %f_tmp, %f_dp, %f_d_val;  // dP - D\n");
    ptx.push_str("    mul.f32 %f_ds, %f_p, %f_tmp;       // P * (dP - D)\n\n");

    // Step 3f: atomicAdd dQ[i_block][mi][d] += dS[mi][nj] * K[nj][d] * scale
    ptx.push_str("    // Step 3f: dQ[global_i][d] += dS * K[nj][d] * scale (atomicAdd)\n");
    // dq_base = dq_ptr + (bh_elem_offset + global_i * head_dim) * 4
    ptx.push_str("    mul.lo.u64 %rd35, %rd31, %rd10;  // global_i * head_dim\n");
    ptx.push_str("    add.u64 %rd35, %rd15, %rd35;\n");
    ptx.push_str("    shl.b64 %rd35, %rd35, 2;\n");
    ptx.push_str("    add.u64 %rd35, %rd4, %rd35;  // dq_global_base for this row\n");
    ptx.push_str("    mov.u64 %rd34, 0;  // d = 0\n");
    ptx.push_str("BWD_MAIN_DQ_ACCUM:\n");
    ptx.push_str("    setp.ge.u64 %p2, %rd34, %rd10;\n");
    ptx.push_str("    @%p2 bra BWD_MAIN_DQ_ACCUM_DONE;\n");
    // K[nj, d] from shmem
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd36, %rd32, {};  // nj * hd_padded\n",
        hd_padded
    ));
    ptx.push_str("    add.u64 %rd36, %rd36, %rd34;\n");
    ptx.push_str("    shl.b64 %rd36, %rd36, 2;\n");
    emit_smem_load(ptx, "f32", "%f_val", "%rd36"); // K[nj][d]
    // dQ_contrib = dS * K[d] * scale
    ptx.push_str("    mul.f32 %f_tmp, %f_ds, %f_val;   // dS * K[d]\n");
    ptx.push_str("    mul.f32 %f_tmp, %f_tmp, %scale;   // * scale\n");
    // atomicAdd to global dQ
    ptx.push_str("    shl.b64 %rd37, %rd34, 2;\n");
    ptx.push_str("    add.u64 %rd37, %rd35, %rd37;  // dQ_addr = dq_base + d*4\n");
    ptx.push_str("    atom.global.add.f32 %f_val, [%rd37], %f_tmp;\n");
    ptx.push_str("    add.u64 %rd34, %rd34, 1;\n");
    ptx.push_str("    bra BWD_MAIN_DQ_ACCUM;\n");
    ptx.push_str("BWD_MAIN_DQ_ACCUM_DONE:\n\n");

    // Step 3g: dK_local[nj][d] += dS[mi][nj] * Q[mi][d] * scale
    ptx.push_str("    // Step 3g: dK_local[nj][d] += dS * Q[mi][d] * scale\n");
    ptx.push_str("    mov.u64 %rd34, 0;  // d = 0\n");
    ptx.push_str("BWD_MAIN_DK_ACCUM:\n");
    ptx.push_str("    setp.ge.u64 %p2, %rd34, %rd10;\n");
    ptx.push_str("    @%p2 bra BWD_MAIN_DK_ACCUM_DONE;\n");
    // Q[mi, d] from shmem
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd36, %rd11, {};  // mi * hd_padded\n",
        hd_padded
    ));
    ptx.push_str("    add.u64 %rd36, %rd36, %rd34;\n");
    ptx.push_str("    shl.b64 %rd36, %rd36, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd36, %rd36, {};\n",
        q_shmem_offset
    ));
    emit_smem_load(ptx, "f32", "%f_val", "%rd36"); // Q[mi][d]
    // dK contribution
    ptx.push_str("    mul.f32 %f_tmp, %f_ds, %f_val;   // dS * Q[d]\n");
    ptx.push_str("    mul.f32 %f_tmp, %f_tmp, %scale;   // * scale\n");
    // dK_local[nj, d] shmem address
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd37, %rd32, {};  // nj * hd_padded\n",
        hd_padded
    ));
    ptx.push_str("    add.u64 %rd37, %rd37, %rd34;\n");
    ptx.push_str("    shl.b64 %rd37, %rd37, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd37, %rd37, {};\n",
        dk_shmem_offset
    ));
    // Atomic add to shared memory — same race condition as dV: multiple
    // threads (different mi) accumulate to the same dK[nj][d] slot.
    ptx.push_str("    // dK[nj][d] += dS * Q[d] * scale\n");
    emit_smem_atom_add_f32(ptx, "%f_discard", "%rd37", "%f_tmp");
    ptx.push_str("    add.u64 %rd34, %rd34, 1;\n");
    ptx.push_str("    bra BWD_MAIN_DK_ACCUM;\n");
    ptx.push_str("BWD_MAIN_DK_ACCUM_DONE:\n\n");

    // End of nj loop
    ptx.push_str("    add.u64 %rd32, %rd32, 1;  // nj++\n");
    ptx.push_str("    bra BWD_MAIN_NJ_LOOP;\n");
    ptx.push_str("BWD_MAIN_NJ_DONE:\n\n");

    ptx.push_str("BWD_MAIN_STEPS_DONE:\n");
    ptx.push_str("    bar.sync 0;  // all threads done with steps 3a-3g\n\n");

    // Advance i_block
    ptx.push_str("    add.u64 %rd24, %rd24, 1;  // i_block++\n");
    ptx.push_str("    bra BWD_MAIN_Q_LOOP;\n");
    ptx.push_str("BWD_MAIN_Q_LOOP_END:\n\n");
}

/// MMA register declarations for the backward kernel (sm_80+).
/// Declares accumulators and fragment registers for all 5 backward matmuls:
///   S = Q@K^T, dP = dO@V^T, dV += P^T@dO, dQ += dS@K, dK += dS^T@Q
fn emit_bwd_mma_registers(
    ptx: &mut String,
    config: &FlashAttentionBackwardConfig,
    warps: i64,
) {
    let n_tiles_s = config.block_kv as usize / MMA_N; // S/dP: [block_q, block_kv]
    let n_tiles_hd = config.head_dim as usize / MMA_N; // dV/dQ/dK: [*, head_dim]
    let k_iters_qk = config.head_dim as usize / MMA_K;

    ptx.push_str("    // === MMA registers for backward (all 5 matmuls) ===\n");

    if warps > 1 {
        // Persistent per-warp dV/dK accumulators (multi-warp only): each warp
        // owns exactly one dV/dK m-tile and a fixed nt slice, accumulating
        // across the whole q-loop (and the GQA group loop) in registers — the
        // dK/dV SMEM tiles and their per-iteration atom.shared.add are gone.
        // Declared for every nt; each warp's arm touches only its slice.
        for nt in 0..n_tiles_hd {
            ptx.push_str(&format!(
                "    .reg .f32 %bwd_dvp_{nt}_0, %bwd_dvp_{nt}_1, %bwd_dvp_{nt}_2, %bwd_dvp_{nt}_3;\n"
            ));
            ptx.push_str(&format!(
                "    .reg .f32 %bwd_dkp_{nt}_0, %bwd_dkp_{nt}_1, %bwd_dkp_{nt}_2, %bwd_dkp_{nt}_3;\n"
            ));
        }
    }

    // S accumulators: one m-tile at a time, n_tiles_s n-tiles
    for nt in 0..n_tiles_s {
        ptx.push_str(&format!(
            "    .reg .f32 %bwd_acc_s_{nt}_0, %bwd_acc_s_{nt}_1, %bwd_acc_s_{nt}_2, %bwd_acc_s_{nt}_3;\n"
        ));
    }

    // dP accumulators: same shape as S
    for nt in 0..n_tiles_s {
        ptx.push_str(&format!(
            "    .reg .f32 %bwd_acc_dp_{nt}_0, %bwd_acc_dp_{nt}_1, %bwd_acc_dp_{nt}_2, %bwd_acc_dp_{nt}_3;\n"
        ));
    }

    // Generic accumulators for dV/dQ/dK — reused sequentially (n_tiles_hd n-tiles)
    for nt in 0..n_tiles_hd {
        ptx.push_str(&format!(
            "    .reg .f32 %bwd_acc_g_{nt}_0, %bwd_acc_g_{nt}_1, %bwd_acc_g_{nt}_2, %bwd_acc_g_{nt}_3;\n"
        ));
    }

    // A-fragment registers for Q (4 .b32) — used in S = Q@K^T
    ptx.push_str("    .reg .b32 %bwd_aq_0, %bwd_aq_1, %bwd_aq_2, %bwd_aq_3;\n");

    // B-fragment registers for K^T (n_tiles_s * 2 .b32) — used in S = Q@K^T
    for nt in 0..n_tiles_s {
        ptx.push_str(&format!("    .reg .b32 %bwd_bk_{nt}_0, %bwd_bk_{nt}_1;\n"));
    }

    // A-fragment registers for dO (4 .b32) — used in dP = dO@V^T
    ptx.push_str("    .reg .b32 %bwd_ado_0, %bwd_ado_1, %bwd_ado_2, %bwd_ado_3;\n");

    // B-fragment registers for V^T (n_tiles_s * 2 .b32) — used in dP = dO@V^T
    for nt in 0..n_tiles_s {
        ptx.push_str(&format!("    .reg .b32 %bwd_bv_{nt}_0, %bwd_bv_{nt}_1;\n"));
    }

    // Generic A-fragment (4 .b32) — reused for transposed loads (P^T, dS^T) and dS
    ptx.push_str("    .reg .b32 %bwd_ag_0, %bwd_ag_1, %bwd_ag_2, %bwd_ag_3;\n");

    // Generic B-fragment for head_dim output tiles (n_tiles_hd * 2 .b32)
    for nt in 0..n_tiles_hd {
        ptx.push_str(&format!("    .reg .b32 %bwd_bg_{nt}_0, %bwd_bg_{nt}_1;\n"));
    }

    // MMA temporaries
    ptx.push_str("    .reg .f16 %bwd_mma_h0, %bwd_mma_h1;     // f32->f16 conversion temps\n");
    ptx.push_str("    .reg .u32 %bwd_mma_addr;                  // shared memory address temp\n");
    ptx.push_str("    .reg .u32 %bwd_mma_k_iter;                // K-dimension loop counter\n");
    ptx.push_str("    .reg .pred %bwd_mma_pk;                   // K-loop predicate\n");
    ptx.push_str("    .reg .u32 %bwd_mma_laneid;                // warp lane ID\n");
    ptx.push_str("    .reg .u32 %bwd_mma_gid;                   // mma.sync groupID = laneid/4\n");
    ptx.push_str("    .reg .u32 %bwd_mma_tid2;                  // mma.sync (laneid%4)*2\n");
    ptx.push_str("    .reg .f32 %bwd_mma_f32_lo, %bwd_mma_f32_hi;  // shmem load temps\n");
    ptx.push_str("    .reg .u32 %bwd_mma_m_tile;                // m-tile loop counter\n");
    ptx.push_str("    .reg .u32 %bwd_mma_m_byte_off;            // m-tile byte offset\n");
    ptx.push_str("    .reg .u32 %bwd_mma_store_row;             // row for storing MMA results\n");
    ptx.push_str("    .reg .u32 %bwd_mma_wid;                   // warp id = tid.x/32 (accumulate guard)\n");
    ptx.push_str("    .reg .u32 %bwd_mma_wpart;                 // wid % w_nt: this warp's n-tile partition\n");
    ptx.push_str("    .reg .pred %bwd_mma_pw;                   // warp-partition predicate\n");
    ptx.push_str("    .reg .u32 %bwd_mma_store_addr;            // shmem addr for MMA result store\n");
    ptx.push_str("    .reg .u64 %bwd_mma_store_addr_64;         // widened copy of %bwd_mma_store_addr for add.s64\n");
    ptx.push_str("    .reg .u64 %bwd_mma_addr_64;               // widened copy of %bwd_mma_addr for add.s64 (MMA tile loads)\n");
    // Additional temps for transposed loads and global atomics
    ptx.push_str("    .reg .u32 %bwd_mma_addr2;                 // second address temp\n");
    ptx.push_str("    .reg .u64 %bwd_mma_gaddr;                 // global address for atomicAdd\n");

    // Canonical mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 lane→fragment map
    // (validated forward reference: flash_attention.rs:1344). groupID g = laneid/4
    // (0..7), threadID_in_group t = laneid%4 (0..3):
    //   A row-major (M×K): reg i → row = g + 8*(i&1),  col = 2t + 8*(i>=2), packs cols {c,c+1}
    //   B col-major (K×N): reg bi → Krow = 2t + 8*bi,  Ncol = g,            packs Krows {k,k+1}
    //   C f32     (M×N):   reg r  → row = g + 8*(r>=2), col = 2t + (r&1)
    // %bwd_mma_gid = g, %bwd_mma_tid2 = 2t. The per-register +8/+1 deltas are folded
    // into each helper's addressing as compile-time constants.
    ptx.push_str("    mov.u32 %bwd_mma_laneid, %tid.x;\n");
    ptx.push_str("    and.b32 %bwd_mma_laneid, %bwd_mma_laneid, 31;  // laneid = tid.x % 32\n");
    ptx.push_str("    shr.u32 %bwd_mma_gid, %bwd_mma_laneid, 2;      // groupID = laneid / 4\n");
    ptx.push_str("    and.b32 %bwd_mma_tid2, %bwd_mma_laneid, 3;     // laneid % 4\n");
    ptx.push_str("    shl.b32 %bwd_mma_tid2, %bwd_mma_tid2, 1;       // (laneid%4) * 2\n");
    // Warp id = tid.x/32. The CTA is block_q threads (2 warps at block_q=64); every
    // warp redundantly computes the FULL MMA output tile (fragment addresses use
    // laneid = tid.x & 31, and the m/k loop counters are per-thread uniform). For the
    // S/dP stores that is harmless (both warps write the same value, last-wins), but
    // for the dV/dK/dQ atom.add accumulates it would add each result once per warp →
    // an exact Nwarps× over-count. Gate those accumulates to warp 0, whose 32 lanes
    // already hold the complete 16×8 C tile. (Perf follow-up: partition m-tiles across
    // warps instead of leaving warp 1 idle during the accumulate.)
    ptx.push_str("    mov.u32 %bwd_mma_wid, %tid.x;\n");
    ptx.push_str("    shr.u32 %bwd_mma_wid, %bwd_mma_wid, 5;         // warp id = tid.x / 32\n");

    ptx.push_str(&format!(
        "    // n_tiles_s={}, n_tiles_hd={}, k_iters_qk={}\n\n",
        n_tiles_s, n_tiles_hd, k_iters_qk
    ));
}

/// Emit the inner Q-tile loop using MMA tensor cores for all matmuls (sm_80+).
///
/// All 5 matmuls use `mma.sync.aligned.m16n8k16`:
///   3a: S = Q@K^T * scale
///   3d: dP = dO@V^T
///   3c: dV += P^T@dO
///   3f: dQ += dS@K * scale (atomicAdd to global)
///   3g: dK += dS^T@Q * scale (atomicAdd to dK_local shmem)
///
/// Steps 3b (softmax) and 3e (dS = P*(dP-D)) remain scalar elementwise.
fn emit_bwd_main_q_tile_loop_mma(
    ptx: &mut String,
    config: &FlashAttentionBackwardConfig,
    warps: i64,
) {
    let hd_padded = config.head_dim + BWD_PAD;
    let k_tile_bytes = config.block_kv * hd_padded * 4;
    let v_tile_bytes = config.block_kv * hd_padded * 4;
    let q_shmem_offset = k_tile_bytes + v_tile_bytes;
    let do_shmem_offset = q_shmem_offset + config.block_q * hd_padded * 4;
    // Multi-warp: dK/dV live in persistent per-warp REGISTERS, so their SMEM
    // tiles are gone and S/dP/D/L shift down by 2 kv-tiles (the 2-CTAs/SM
    // occupancy win). Single-warp keeps the historical layout; the dk/dv
    // offsets below are only meaningful (and only used) when warps == 1.
    let dkdv_tiles = if warps > 1 {
        0
    } else {
        2 * config.block_kv * hd_padded * 4
    };
    let dk_shmem_offset = do_shmem_offset + config.block_q * hd_padded * 4;
    let dv_shmem_offset = dk_shmem_offset + config.block_kv * hd_padded * 4;
    let s_shmem_offset = do_shmem_offset + config.block_q * hd_padded * 4 + dkdv_tiles;
    let dp_shmem_offset = s_shmem_offset + config.block_q * config.block_kv * 4;
    let d_shmem_offset = dp_shmem_offset + config.block_q * config.block_kv * 4;
    let l_shmem_offset = d_shmem_offset + config.block_q * 4;

    let block_q_u = config.block_q as usize;
    let block_kv_u = config.block_kv as usize;
    let head_dim_u = config.head_dim as usize;
    let n_tiles_s = block_kv_u / MMA_N;
    let n_tiles_hd = head_dim_u / MMA_N;
    let k_iters_hd = head_dim_u / MMA_K; // k-iters for S/dP (reduction over head_dim)
    let k_iters_q = block_q_u / MMA_K; // k-iters for dV/dK (reduction over block_q)
    let k_iters_kv = block_kv_u / MMA_K; // k-iters for dQ (reduction over block_kv)
    let m_tiles_q = block_q_u / MMA_M; // m-tiles for S/dP/dQ (rows = block_q)
    let m_tiles_kv = block_kv_u / MMA_M; // m-tiles for dV/dK (rows = block_kv)
    let hd_padded_u = hd_padded as usize;

    // Warp partition per step (backward_main_warps guaranteed divisibility).
    //
    // The single-warp BODY (warps == 1: segment-masked, the multi-warp kill
    // switch, or a shape the 4-warp partition refuses) is still LAUNCHED with
    // block_q threads — no `_w<N>` suffix — which is block_q / 32 physical
    // warps (2 at the 64/64 tiles head_dim <= 32 selects). Every m-loop
    // starts at m_tile = wid, so those warps must stride by their own count:
    // each warp takes m-tiles wid, wid + W, ..., and every (m, n) unit is
    // accumulated exactly once. A stride of 1 (the old `(1, 1)`) let warp 1
    // repeat tiles 1..m_tiles, double-counting their dQ / dK / dV atomics.
    let warps_u = warps as usize;
    let nthreads = if warps > 1 { 32 * warps } else { config.block_q };
    let launched_warps = (nthreads as usize / 32).max(1);
    let partition = |m_tiles: usize, n_tiles: usize| {
        if warps > 1 {
            bwd_step_partition(m_tiles, n_tiles, warps_u)
        } else {
            Some((launched_warps, 1))
        }
    };
    let (s_mw, s_wnt) = partition(m_tiles_q, n_tiles_s).expect("S/dP partition");
    let (g_mw, g_wnt) = partition(m_tiles_kv, n_tiles_hd).expect("dV/dK partition");
    let (q_mw, q_wnt) = partition(m_tiles_q, n_tiles_hd).expect("dQ partition");

    // Helper: V tile starts right after K tile
    let v_shmem_offset = k_tile_bytes;

    ptx.push_str("    // === Inner Q-tile loop (full MMA path for all matmuls) ===\n");

    // i_block loop start: causal-aware floor start (see emit_bwd_causal_q_loop_start).
    emit_bwd_causal_q_loop_start(ptx, config);

    ptx.push_str("BWD_MAIN_Q_LOOP:\n");
    ptx.push_str("    setp.ge.u64 %p0, %rd24, %rd17;  // i_block >= num_q_tiles?\n");
    ptx.push_str("    @%p0 bra BWD_MAIN_Q_LOOP_END;\n\n");

    // q_start = i_block * block_q
    ptx.push_str(&format!(
        "    mul.lo.u64 %rd25, %rd24, {};  // q_start = i_block * block_q\n",
        config.block_q
    ));
    emit_bwd_segment_qtile_break(ptx, config);
    emit_bwd_load_grad_scale(ptx, config);

    // Load Q[i_block] into shmem[q_shmem_offset..]
    ptx.push_str(&format!(
        "    // Load Q[i_block] into shmem[{}..]\n",
        q_shmem_offset
    ));
    ptx.push_str("    mul.lo.u64 %rd26, %rd25, %rd10;  // q_start * head_dim\n");
    ptx.push_str("    add.u64 %rd26, %rd15, %rd26;\n");
    ptx.push_str("    shl.b64 %rd26, %rd26, 2;\n");
    ptx.push_str("    add.u64 %rd26, %rd1, %rd26;  // q_global_base\n");

    emit_bwd_coalesced_tile_copy(
        ptx,
        "BWD_MAIN_LOAD_Q",
        config.block_q,
        config.head_dim,
        hd_padded,
        nthreads,
        "%rd26",
        q_shmem_offset,
        true,
        None,
    );

    // Load dO[i_block] into shmem[do_shmem_offset..]
    ptx.push_str(&format!(
        "    // Load dO[i_block] into shmem[{}..]\n",
        do_shmem_offset
    ));
    ptx.push_str("    mul.lo.u64 %rd26, %rd25, %rd10;\n");
    ptx.push_str("    add.u64 %rd26, %rd15, %rd26;\n");
    ptx.push_str("    shl.b64 %rd26, %rd26, 2;\n");
    ptx.push_str("    add.u64 %rd26, %rd0, %rd26;  // dO_global_base\n");

    emit_bwd_coalesced_tile_copy(
        ptx,
        "BWD_MAIN_LOAD_DO",
        config.block_q,
        config.head_dim,
        hd_padded,
        nthreads,
        "%rd26",
        do_shmem_offset,
        true,
        Some("%bwd_gs"),
    );

    // Load D[i_block] and L[i_block] vectors into shmem
    ptx.push_str("    // Load D[i_block] and L[i_block] into shmem\n");
    ptx.push_str(&format!(
        "    setp.ge.u64 %p1, %rd11, {};  // tid >= block_q?\n",
        config.block_q
    ));
    ptx.push_str("    @%p1 bra BWD_MAIN_LOAD_DL_DONE;\n");
    ptx.push_str("    add.u64 %rd26, %rd16, %rd25;  // bh_seq_offset + q_start\n");
    ptx.push_str("    add.u64 %rd26, %rd26, %rd11;  // + tid\n");
    ptx.push_str("    shl.b64 %rd26, %rd26, 2;\n");
    ptx.push_str("    add.u64 %rd27, %rd7, %rd26;   // d_ptr + offset\n");
    ptx.push_str("    ld.global.f32 %f0, [%rd27];\n");
    ptx.push_str("    mul.f32 %f0, %f0, %bwd_gs;    // D in the tile's prescaled units\n");
    ptx.push_str("    shl.b64 %rd28, %rd11, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd28, %rd28, {};  // + D_vec shmem offset\n",
        d_shmem_offset
    ));
    emit_smem_store(ptx, "f32", "%rd28", "%f0");
    ptx.push_str("    add.u64 %rd27, %rd8, %rd26;   // lse_ptr + offset\n");
    ptx.push_str("    ld.global.f32 %f0, [%rd27];\n");
    ptx.push_str("    shl.b64 %rd28, %rd11, 2;\n");
    ptx.push_str(&format!(
        "    add.u64 %rd28, %rd28, {};  // + L_vec shmem offset\n",
        l_shmem_offset
    ));
    emit_smem_store(ptx, "f32", "%rd28", "%f0");
    ptx.push_str("BWD_MAIN_LOAD_DL_DONE:\n");
    ptx.push_str("    bar.sync 0;  // Q, dO, D, L loaded\n\n");

    // ══════════════════════════════════════════════════════════════════
    // MMA Step 3a: S = Q @ K^T * scale  →  S_tile shmem
    // Shape: [block_q, head_dim] @ [head_dim, block_kv] → [block_q, block_kv]
    // ══════════════════════════════════════════════════════════════════
    ptx.push_str("    // === MMA Step 3a: S = Q @ K^T * scale ===\n");
    ptx.push_str(&format!(
        "    // m_tiles={}, n_tiles_s={}, k_iters_hd={}\n",
        m_tiles_q, n_tiles_s, k_iters_hd
    ));

    emit_bwd_m_loop_init(ptx, s_wnt, MMA_M * hd_padded_u * 4);
    ptx.push_str("BWD_MAIN_MMA_S_M_LOOP:\n");
    ptx.push_str(&format!(
        "    setp.ge.u32 %p0, %bwd_mma_m_tile, {};\n",
        m_tiles_q
    ));
    ptx.push_str("    @%p0 bra BWD_MAIN_MMA_S_M_DONE;\n\n");

    // Zero S accumulators
    for nt in 0..n_tiles_s {
        for r in 0..4 {
            ptx.push_str(&format!(
                "    mov.f32 %bwd_acc_s_{}_{}, {};\n",
                nt, r, f32_bits(F32_ZERO)
            ));
        }
    }

    // K-dimension loop (over head_dim)
    ptx.push_str("    mov.u32 %bwd_mma_k_iter, 0;\n");
    ptx.push_str("BWD_MAIN_MMA_S_K_LOOP:\n");

    // Load A-fragment from Q shmem
    emit_load_a_fragment_row_major(
        ptx,
        "%bwd_aq",
        q_shmem_offset as usize,
        hd_padded_u,
        "%bwd_mma_m_byte_off",
    );

    // Load B-fragments from K shmem and issue MMAs — each warp partition owns
    // its n-tile slice (K stored as [block_kv, hd_padded])
    emit_bwd_nt_arms(ptx, "BWD_MMA_S_NT", n_tiles_s, s_wnt, &mut |ptx, nts| {
        for nt in nts.clone() {
            emit_load_b_fragment_row_major(ptx, &format!("%bwd_bk_{nt}"), 0, hd_padded_u, nt);
        }
        for nt in nts {
            ptx.push_str("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n");
            ptx.push_str(&format!(
                "        {{%bwd_acc_s_{nt}_0, %bwd_acc_s_{nt}_1, %bwd_acc_s_{nt}_2, %bwd_acc_s_{nt}_3}},\n"
            ));
            ptx.push_str("        {%bwd_aq_0, %bwd_aq_1, %bwd_aq_2, %bwd_aq_3},\n");
            ptx.push_str(&format!("        {{%bwd_bk_{nt}_0, %bwd_bk_{nt}_1}},\n"));
            ptx.push_str(&format!(
                "        {{%bwd_acc_s_{nt}_0, %bwd_acc_s_{nt}_1, %bwd_acc_s_{nt}_2, %bwd_acc_s_{nt}_3}};\n"
            ));
        }
    });

    ptx.push_str("    add.u32 %bwd_mma_k_iter, %bwd_mma_k_iter, 1;\n");
    ptx.push_str(&format!(
        "    setp.lt.u32 %bwd_mma_pk, %bwd_mma_k_iter, {};\n",
        k_iters_hd
    ));
    ptx.push_str("    @%bwd_mma_pk bra BWD_MAIN_MMA_S_K_LOOP;\n\n");

    // Scale and store S to S_tile shmem (each partition stores its slice)
    emit_bwd_nt_arms(ptx, "BWD_MMA_S_ST", n_tiles_s, s_wnt, &mut |ptx, nts| {
        emit_scale_and_store_mma_tile(
            ptx,
            "%bwd_acc_s",
            nts,
            s_shmem_offset as usize,
            block_kv_u,
            true, // apply scale
        );
    });

    // Advance m-tile (stride = warp m-groups)
    ptx.push_str(&format!(
        "    add.u32 %bwd_mma_m_byte_off, %bwd_mma_m_byte_off, {};  // += m_w * MMA_M * hd_padded * 4\n",
        s_mw * MMA_M * hd_padded_u * 4
    ));
    ptx.push_str(&format!(
        "    add.u32 %bwd_mma_m_tile, %bwd_mma_m_tile, {s_mw};\n"
    ));
    ptx.push_str("    bra BWD_MAIN_MMA_S_M_LOOP;\n");
    ptx.push_str("BWD_MAIN_MMA_S_M_DONE:\n");
    ptx.push_str("    bar.sync 0;  // S_tile fully computed via MMA\n\n");

    // ══════════════════════════════════════════════════════════════════
    // Scalar Step 3b: P = exp(S - L), with causal mask → overwrite S_tile with P
    // Each thread handles one row (mi = tid), iterates over columns
    // ══════════════════════════════════════════════════════════════════
    if warps > 1 {
        // Element-linear P: all launch threads stride the block_q*block_kv
        // tile (idx = mi*block_kv + nj, so the S address is simply idx*4).
        // Multi-warp implies !segment_masked, so no segment hooks here.
        ptx.push_str(
            "    // === Scalar Step 3b: P = exp(S - L) (element-linear over all warps) ===\n",
        );
        let total_elems = block_q_u * block_kv_u;
        let bkv_shift = block_kv_u.trailing_zeros();
        ptx.push_str("    mov.u64 %rd32, %rd11;  // idx = tid\n");
        ptx.push_str("BWD_MAIN_MMA_P_ELEM:\n");
        ptx.push_str(&format!("    setp.ge.u64 %p1, %rd32, {total_elems};\n"));
        ptx.push_str("    @%p1 bra BWD_MAIN_MMA_P_DONE;\n");
        ptx.push_str(&format!(
            "    shr.b64 %rd27, %rd32, {bkv_shift};  // mi = idx / block_kv\n"
        ));
        ptx.push_str(&format!(
            "    and.b64 %rd28, %rd32, {};  // nj = idx % block_kv\n",
            block_kv_u - 1
        ));
        // L[mi]
        ptx.push_str("    shl.b64 %rd26, %rd27, 2;\n");
        ptx.push_str(&format!(
            "    add.u64 %rd26, %rd26, {};\n",
            l_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_l_val", "%rd26");
        // S[idx]
        ptx.push_str("    shl.b64 %rd35, %rd32, 2;\n");
        ptx.push_str(&format!(
            "    add.u64 %rd35, %rd35, {};\n",
            s_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_s", "%rd35");
        if config.causal {
            ptx.push_str("    add.u64 %rd31, %rd25, %rd27;  // global_i = q_start + mi\n");
            ptx.push_str("    add.u64 %rd33, %rd14, %rd28;  // global_j = kv_start + nj\n");
            ptx.push_str("    setp.lt.u64 %p3, %rd31, %rd33;  // global_i < global_j?\n");
            ptx.push_str("    @%p3 mov.f32 %f_s, 0fFF800000;  // -inf\n");
        }
        ptx.push_str("    sub.f32 %f_tmp, %f_s, %f_l_val;\n");
        ptx.push_str("    mul.f32 %f_tmp, %f_tmp, %log2e;\n");
        ptx.push_str("    ex2.approx.f32 %f_p, %f_tmp;\n");
        if config.causal {
            ptx.push_str("    @%p3 mov.f32 %f_p, 0f00000000;  // force P = 0 for masked\n");
        }
        emit_smem_store(ptx, "f32", "%rd35", "%f_p");
        ptx.push_str(&format!("    add.u64 %rd32, %rd32, {nthreads};\n"));
        ptx.push_str("    bra BWD_MAIN_MMA_P_ELEM;\n");
        ptx.push_str("BWD_MAIN_MMA_P_DONE:\n");
        ptx.push_str("    bar.sync 0;  // P stored in S_tile\n\n");
    } else {
        ptx.push_str("    // === Scalar Step 3b: P = exp(S - L) ===\n");
        ptx.push_str(&format!(
            "    setp.ge.u64 %p0, %rd11, {};  // skip if tid >= block_q\n",
            config.block_q
        ));
        ptx.push_str("    @%p0 bra BWD_MAIN_MMA_P_DONE;\n\n");

        // Load D[mi] and L[mi]
        ptx.push_str("    shl.b64 %rd26, %rd11, 2;\n");
        ptx.push_str(&format!(
            "    add.u64 %rd27, %rd26, {};\n",
            d_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_d_val", "%rd27"); // D[mi]
        ptx.push_str(&format!(
            "    add.u64 %rd27, %rd26, {};\n",
            l_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_l_val", "%rd27"); // L[mi]
        ptx.push('\n');

        // global_i = q_start + mi
        ptx.push_str("    add.u64 %rd31, %rd25, %rd11;  // global_i = q_start + tid\n\n");
        emit_bwd_segment_load_seg_i(ptx, config);

        ptx.push_str("    mov.u64 %rd32, 0;  // nj = 0\n");
        ptx.push_str("BWD_MAIN_MMA_P_NJ:\n");
        ptx.push_str(&format!(
            "    setp.ge.u64 %p1, %rd32, {};  // nj >= block_kv?\n",
            config.block_kv
        ));
        ptx.push_str("    @%p1 bra BWD_MAIN_MMA_P_NJ_DONE;\n\n");

        // Read S[mi][nj]
        ptx.push_str(&format!(
            "    mul.lo.u64 %rd35, %rd11, {};  // mi * block_kv\n",
            config.block_kv
        ));
        ptx.push_str("    add.u64 %rd35, %rd35, %rd32;\n");
        ptx.push_str("    shl.b64 %rd35, %rd35, 2;\n");
        ptx.push_str(&format!(
            "    add.u64 %rd35, %rd35, {};\n",
            s_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_s", "%rd35");

        // Causal mask
        if config.causal {
            ptx.push_str("    add.u64 %rd33, %rd14, %rd32;  // global_j = kv_start + nj\n");
            ptx.push_str("    setp.lt.u64 %p3, %rd31, %rd33;  // global_i < global_j?\n");
            ptx.push_str("    @%p3 mov.f32 %f_s, 0fFF800000;  // -inf\n");
        }
        // Segment mask (recomputes %rd33 — the causal arm above only sets it
        // when `causal`, and the segment variant must not depend on that).
        emit_bwd_segment_mask_pre_exp(ptx, config, true, "%rd27");

        // P = exp(S - L)
        ptx.push_str("    sub.f32 %f_tmp, %f_s, %f_l_val;\n");
        ptx.push_str("    mul.f32 %f_tmp, %f_tmp, %log2e;\n");
        ptx.push_str("    ex2.approx.f32 %f_p, %f_tmp;\n");
        if config.causal {
            ptx.push_str("    @%p3 mov.f32 %f_p, 0f00000000;  // force P = 0 for masked\n");
        }
        emit_bwd_segment_mask_post_exp(ptx, config);

        // Overwrite S_tile with P
        emit_smem_store(ptx, "f32", "%rd35", "%f_p");
        ptx.push_str("    add.u64 %rd32, %rd32, 1;\n");
        ptx.push_str("    bra BWD_MAIN_MMA_P_NJ;\n");
        ptx.push_str("BWD_MAIN_MMA_P_NJ_DONE:\n\n");

        ptx.push_str("BWD_MAIN_MMA_P_DONE:\n");
        ptx.push_str("    bar.sync 0;  // P stored in S_tile\n\n");
    }

    // ══════════════════════════════════════════════════════════════════
    // MMA Step 3d: dP = dO @ V^T → dP_tile shmem
    // Shape: [block_q, head_dim] @ [head_dim, block_kv] → [block_q, block_kv]
    // Same shape as S; A = dO, B = V (transposed via col-major B-fragment read)
    // ══════════════════════════════════════════════════════════════════
    ptx.push_str("    // === MMA Step 3d: dP = dO @ V^T ===\n");

    emit_bwd_m_loop_init(ptx, s_wnt, MMA_M * hd_padded_u * 4);
    ptx.push_str("BWD_MAIN_MMA_DP_M_LOOP:\n");
    ptx.push_str(&format!(
        "    setp.ge.u32 %p0, %bwd_mma_m_tile, {};\n",
        m_tiles_q
    ));
    ptx.push_str("    @%p0 bra BWD_MAIN_MMA_DP_M_DONE;\n\n");

    // Zero dP accumulators
    for nt in 0..n_tiles_s {
        for r in 0..4 {
            ptx.push_str(&format!(
                "    mov.f32 %bwd_acc_dp_{}_{}, {};\n",
                nt, r, f32_bits(F32_ZERO)
            ));
        }
    }

    // K-dimension loop (over head_dim)
    ptx.push_str("    mov.u32 %bwd_mma_k_iter, 0;\n");
    ptx.push_str("BWD_MAIN_MMA_DP_K_LOOP:\n");

    // A-fragment from dO shmem
    emit_load_a_fragment_row_major(
        ptx,
        "%bwd_ado",
        do_shmem_offset as usize,
        hd_padded_u,
        "%bwd_mma_m_byte_off",
    );

    // B-fragments from V shmem + MMAs, per warp partition (V stored as
    // [block_kv, hd_padded], same layout as K)
    emit_bwd_nt_arms(ptx, "BWD_MMA_DP_NT", n_tiles_s, s_wnt, &mut |ptx, nts| {
        for nt in nts.clone() {
            emit_load_b_fragment_row_major(
                ptx,
                &format!("%bwd_bv_{nt}"),
                v_shmem_offset as usize,
                hd_padded_u,
                nt,
            );
        }
        for nt in nts {
            ptx.push_str("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n");
            ptx.push_str(&format!(
                "        {{%bwd_acc_dp_{nt}_0, %bwd_acc_dp_{nt}_1, %bwd_acc_dp_{nt}_2, %bwd_acc_dp_{nt}_3}},\n"
            ));
            ptx.push_str("        {%bwd_ado_0, %bwd_ado_1, %bwd_ado_2, %bwd_ado_3},\n");
            ptx.push_str(&format!("        {{%bwd_bv_{nt}_0, %bwd_bv_{nt}_1}},\n"));
            ptx.push_str(&format!(
                "        {{%bwd_acc_dp_{nt}_0, %bwd_acc_dp_{nt}_1, %bwd_acc_dp_{nt}_2, %bwd_acc_dp_{nt}_3}};\n"
            ));
        }
    });

    ptx.push_str("    add.u32 %bwd_mma_k_iter, %bwd_mma_k_iter, 1;\n");
    ptx.push_str(&format!(
        "    setp.lt.u32 %bwd_mma_pk, %bwd_mma_k_iter, {};\n",
        k_iters_hd
    ));
    ptx.push_str("    @%bwd_mma_pk bra BWD_MAIN_MMA_DP_K_LOOP;\n\n");

    // Store dP to dP_tile shmem (no scaling; each partition stores its slice)
    emit_bwd_nt_arms(ptx, "BWD_MMA_DP_ST", n_tiles_s, s_wnt, &mut |ptx, nts| {
        emit_scale_and_store_mma_tile(
            ptx,
            "%bwd_acc_dp",
            nts,
            dp_shmem_offset as usize,
            block_kv_u,
            false, // no scale
        );
    });

    // Advance m-tile (stride = warp m-groups)
    ptx.push_str(&format!(
        "    add.u32 %bwd_mma_m_byte_off, %bwd_mma_m_byte_off, {};  // += m_w * MMA_M * hd_padded * 4\n",
        s_mw * MMA_M * hd_padded_u * 4
    ));
    ptx.push_str(&format!(
        "    add.u32 %bwd_mma_m_tile, %bwd_mma_m_tile, {s_mw};\n"
    ));
    ptx.push_str("    bra BWD_MAIN_MMA_DP_M_LOOP;\n");
    ptx.push_str("BWD_MAIN_MMA_DP_M_DONE:\n");
    ptx.push_str("    bar.sync 0;  // dP_tile fully computed via MMA\n\n");

    // ══════════════════════════════════════════════════════════════════
    // MMA Step 3c: dV += P^T @ dO → accumulate to dV_local shmem
    // Shape: [block_kv, block_q] @ [block_q, head_dim] → [block_kv, head_dim]
    // A = P^T (transposed read from S_tile[block_q, block_kv])
    // B = dO (row-major [block_q, hd_padded])
    // ══════════════════════════════════════════════════════════════════
    ptx.push_str("    // === MMA Step 3c: dV += P^T @ dO ===\n");
    ptx.push_str(&format!(
        "    // m_tiles_kv={}, n_tiles_hd={}, k_iters_q={}\n",
        m_tiles_kv, n_tiles_hd, k_iters_q
    ));

    emit_bwd_m_loop_init(ptx, g_wnt, MMA_M * hd_padded_u * 4);
    ptx.push_str("BWD_MAIN_MMA_DV_M_LOOP:\n");
    ptx.push_str(&format!(
        "    setp.ge.u32 %p0, %bwd_mma_m_tile, {};\n",
        m_tiles_kv
    ));
    ptx.push_str("    @%p0 bra BWD_MAIN_MMA_DV_M_DONE;\n\n");

    // Zero accumulators
    for nt in 0..n_tiles_hd {
        for r in 0..4 {
            ptx.push_str(&format!(
                "    mov.f32 %bwd_acc_g_{}_{}, {};\n",
                nt, r, f32_bits(F32_ZERO)
            ));
        }
    }

    // K-dimension loop (over block_q, reduction dimension)
    ptx.push_str("    mov.u32 %bwd_mma_k_iter, 0;\n");
    ptx.push_str("BWD_MAIN_MMA_DV_K_LOOP:\n");

    // A-fragment from P^T: load transposed from S_tile[block_q, block_kv]
    // P^T[kv_row, q_col] = S_tile[q_col * block_kv + kv_row]
    // m_tile indexes rows of P^T = rows of KV dimension
    // k_iter indexes columns of P^T = rows of Q dimension
    emit_load_a_fragment_transposed(
        ptx,
        "%bwd_ag",
        s_shmem_offset as usize,
        block_kv_u, // col stride of source matrix (S_tile row width)
    );

    // B-fragments from dO shmem [block_q, hd_padded] + MMAs, per warp
    // partition (k_iter indexes rows of dO, the Q dimension)
    emit_bwd_nt_arms(ptx, "BWD_MMA_DV_NT", n_tiles_hd, g_wnt, &mut |ptx, nts| {
        for nt in nts.clone() {
            emit_load_b_fragment_row_major_k_is_q(
                ptx,
                &format!("%bwd_bg_{nt}"),
                do_shmem_offset as usize,
                hd_padded_u,
                nt,
            );
        }
        for nt in nts {
            ptx.push_str("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n");
            ptx.push_str(&format!(
                "        {{%bwd_acc_g_{nt}_0, %bwd_acc_g_{nt}_1, %bwd_acc_g_{nt}_2, %bwd_acc_g_{nt}_3}},\n"
            ));
            ptx.push_str("        {%bwd_ag_0, %bwd_ag_1, %bwd_ag_2, %bwd_ag_3},\n");
            ptx.push_str(&format!("        {{%bwd_bg_{nt}_0, %bwd_bg_{nt}_1}},\n"));
            ptx.push_str(&format!(
                "        {{%bwd_acc_g_{nt}_0, %bwd_acc_g_{nt}_1, %bwd_acc_g_{nt}_2, %bwd_acc_g_{nt}_3}};\n"
            ));
        }
    });

    ptx.push_str("    add.u32 %bwd_mma_k_iter, %bwd_mma_k_iter, 1;\n");
    ptx.push_str(&format!(
        "    setp.lt.u32 %bwd_mma_pk, %bwd_mma_k_iter, {};\n",
        k_iters_q
    ));
    ptx.push_str("    @%bwd_mma_pk bra BWD_MAIN_MMA_DV_K_LOOP;\n\n");

    // Accumulate dV. Each (m-tile, n-tile) unit is owned by exactly one warp
    // partition, so ownership replaces the historical warp-0 redundancy gate:
    // every unit is accumulated once, in the same per-element q-iteration
    // order. Multi-warp accumulates into persistent per-warp REGISTERS
    // (each warp runs exactly ONE dV m-tile — backward_main_warps guarantees
    // m_tiles_kv == g_mw — so the register names need no m index); the
    // plain add per q-iteration keeps the summation order bit-identical to
    // the historical atom.shared.add flow. Single-warp keeps the SMEM tile.
    emit_bwd_nt_arms(ptx, "BWD_MMA_DV_ACC", n_tiles_hd, g_wnt, &mut |ptx, nts| {
        if warps > 1 {
            for nt in nts {
                for r in 0..4 {
                    ptx.push_str(&format!(
                        "    mul.f32 %bwd_mma_f32_lo, %bwd_acc_g_{nt}_{r}, %bwd_ginv;\n"
                    ));
                    ptx.push_str(&format!(
                        "    add.f32 %bwd_dvp_{nt}_{r}, %bwd_dvp_{nt}_{r}, %bwd_mma_f32_lo;\n"
                    ));
                }
            }
        } else {
            emit_accumulate_mma_to_shmem(
                ptx,
                "%bwd_acc_g",
                nts,
                dv_shmem_offset as usize,
                hd_padded_u,
            );
        }
    });

    // Advance m-tile (stride = warp m-groups; row stride for dV_local is hd_padded)
    ptx.push_str(&format!(
        "    add.u32 %bwd_mma_m_byte_off, %bwd_mma_m_byte_off, {};  // += m_w * MMA_M * hd_padded * 4\n",
        g_mw * MMA_M * hd_padded_u * 4
    ));
    ptx.push_str(&format!(
        "    add.u32 %bwd_mma_m_tile, %bwd_mma_m_tile, {g_mw};\n"
    ));
    ptx.push_str("    bra BWD_MAIN_MMA_DV_M_LOOP;\n");
    ptx.push_str("BWD_MAIN_MMA_DV_M_DONE:\n");
    ptx.push_str("    bar.sync 0;  // dV accumulation done\n\n");

    // ══════════════════════════════════════════════════════════════════
    // Scalar Step 3e: dS = P * (dP - D) → overwrite S_tile with dS
    // Now P is in S_tile and dP is in dP_tile
    // ══════════════════════════════════════════════════════════════════
    if warps > 1 {
        // Element-linear dS: all launch threads stride the tile; the S/dP
        // addresses are idx*4 plus each tile's base.
        ptx.push_str(
            "    // === Scalar Step 3e: dS = P * (dP - D) (element-linear over all warps) ===\n",
        );
        let total_elems = block_q_u * block_kv_u;
        let bkv_shift = block_kv_u.trailing_zeros();
        ptx.push_str("    mov.u64 %rd32, %rd11;  // idx = tid\n");
        ptx.push_str("BWD_MAIN_MMA_DS_ELEM:\n");
        ptx.push_str(&format!("    setp.ge.u64 %p1, %rd32, {total_elems};\n"));
        ptx.push_str("    @%p1 bra BWD_MAIN_MMA_DS_DONE;\n");
        // D[mi]
        ptx.push_str(&format!(
            "    shr.b64 %rd27, %rd32, {bkv_shift};  // mi = idx / block_kv\n"
        ));
        ptx.push_str("    shl.b64 %rd26, %rd27, 2;\n");
        ptx.push_str(&format!(
            "    add.u64 %rd26, %rd26, {};\n",
            d_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_d_val", "%rd26");
        ptx.push_str("    shl.b64 %rd35, %rd32, 2;\n");
        ptx.push_str(&format!(
            "    add.u64 %rd36, %rd35, {};  // S_tile offset\n",
            s_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_p", "%rd36");
        ptx.push_str(&format!(
            "    add.u64 %rd37, %rd35, {};  // dP_tile offset\n",
            dp_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_dp", "%rd37");
        ptx.push_str("    sub.f32 %f_tmp, %f_dp, %f_d_val;\n");
        ptx.push_str("    mul.f32 %f_ds, %f_p, %f_tmp;\n");
        emit_bwd_clamp_ds(ptx);
        emit_smem_store(ptx, "f32", "%rd36", "%f_ds");
        ptx.push_str(&format!("    add.u64 %rd32, %rd32, {nthreads};\n"));
        ptx.push_str("    bra BWD_MAIN_MMA_DS_ELEM;\n");
        ptx.push_str("BWD_MAIN_MMA_DS_DONE:\n");
        ptx.push_str("    bar.sync 0;  // dS stored in S_tile\n\n");
    } else {
        ptx.push_str("    // === Scalar Step 3e: dS = P * (dP - D) ===\n");
        ptx.push_str(&format!(
            "    setp.ge.u64 %p0, %rd11, {};  // skip if tid >= block_q\n",
            config.block_q
        ));
        ptx.push_str("    @%p0 bra BWD_MAIN_MMA_DS_DONE;\n\n");

        // Reload D[mi]
        ptx.push_str("    shl.b64 %rd26, %rd11, 2;\n");
        ptx.push_str(&format!(
            "    add.u64 %rd27, %rd26, {};\n",
            d_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_d_val", "%rd27");
        ptx.push('\n');

        ptx.push_str("    mov.u64 %rd32, 0;  // nj = 0\n");
        ptx.push_str("BWD_MAIN_MMA_DS_NJ:\n");
        ptx.push_str(&format!(
            "    setp.ge.u64 %p1, %rd32, {};  // nj >= block_kv?\n",
            config.block_kv
        ));
        ptx.push_str("    @%p1 bra BWD_MAIN_MMA_DS_NJ_DONE;\n\n");

        // S_tile addr for [mi][nj]
        ptx.push_str(&format!(
            "    mul.lo.u64 %rd35, %rd11, {};  // mi * block_kv\n",
            config.block_kv
        ));
        ptx.push_str("    add.u64 %rd35, %rd35, %rd32;\n");
        ptx.push_str("    shl.b64 %rd35, %rd35, 2;\n");

        // Read P[mi][nj] from S_tile
        ptx.push_str(&format!(
            "    add.u64 %rd36, %rd35, {};  // S_tile offset\n",
            s_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_p", "%rd36");

        // Read dP[mi][nj] from dP_tile
        ptx.push_str(&format!(
            "    add.u64 %rd37, %rd35, {};  // dP_tile offset\n",
            dp_shmem_offset
        ));
        emit_smem_load(ptx, "f32", "%f_dp", "%rd37");

        // dS = P * (dP - D)
        ptx.push_str("    sub.f32 %f_tmp, %f_dp, %f_d_val;\n");
        ptx.push_str("    mul.f32 %f_ds, %f_p, %f_tmp;\n");
        emit_bwd_clamp_ds(ptx);

        // Overwrite S_tile with dS (reuse same location)
        emit_smem_store(ptx, "f32", "%rd36", "%f_ds");
        ptx.push_str("    add.u64 %rd32, %rd32, 1;\n");
        ptx.push_str("    bra BWD_MAIN_MMA_DS_NJ;\n");
        ptx.push_str("BWD_MAIN_MMA_DS_NJ_DONE:\n\n");

        ptx.push_str("BWD_MAIN_MMA_DS_DONE:\n");
        ptx.push_str("    bar.sync 0;  // dS stored in S_tile\n\n");
    }

    // ══════════════════════════════════════════════════════════════════
    // MMA Step 3f: dQ += dS @ K * scale → atomicAdd to global dQ
    // Shape: [block_q, block_kv] @ [block_kv, head_dim] → [block_q, head_dim]
    // A = dS (row-major from S_tile[block_q, block_kv])
    // B = K (row-major [block_kv, hd_padded])
    // ══════════════════════════════════════════════════════════════════
    ptx.push_str("    // === MMA Step 3f: dQ += dS @ K * scale ===\n");
    ptx.push_str(&format!(
        "    // m_tiles_q={}, n_tiles_hd={}, k_iters_kv={}\n",
        m_tiles_q, n_tiles_hd, k_iters_kv
    ));

    emit_bwd_m_loop_init(ptx, q_wnt, MMA_M * block_kv_u * 4);
    ptx.push_str("BWD_MAIN_MMA_DQ_M_LOOP:\n");
    ptx.push_str(&format!(
        "    setp.ge.u32 %p0, %bwd_mma_m_tile, {};\n",
        m_tiles_q
    ));
    ptx.push_str("    @%p0 bra BWD_MAIN_MMA_DQ_M_DONE;\n\n");

    // Zero accumulators
    for nt in 0..n_tiles_hd {
        for r in 0..4 {
            ptx.push_str(&format!(
                "    mov.f32 %bwd_acc_g_{}_{}, {};\n",
                nt, r, f32_bits(F32_ZERO)
            ));
        }
    }

    // K-dimension loop (over block_kv, reduction)
    ptx.push_str("    mov.u32 %bwd_mma_k_iter, 0;\n");
    ptx.push_str("BWD_MAIN_MMA_DQ_K_LOOP:\n");

    // A-fragment from dS (stored in S_tile [block_q, block_kv], row-major)
    // row stride = block_kv (not hd_padded!)
    emit_load_a_fragment_s_tile(
        ptx,
        "%bwd_ag",
        s_shmem_offset as usize,
        block_kv_u,
    );

    // B-fragments from K shmem [block_kv, hd_padded] + MMAs, per warp
    // partition (k_iter indexes rows of K, the KV reduction dimension)
    emit_bwd_nt_arms(ptx, "BWD_MMA_DQ_NT", n_tiles_hd, q_wnt, &mut |ptx, nts| {
        for nt in nts.clone() {
            emit_load_b_fragment_row_major_k_is_q(
                ptx,
                &format!("%bwd_bg_{nt}"),
                0, // K at shmem[0..]
                hd_padded_u,
                nt,
            );
        }
        for nt in nts {
            ptx.push_str("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n");
            ptx.push_str(&format!(
                "        {{%bwd_acc_g_{nt}_0, %bwd_acc_g_{nt}_1, %bwd_acc_g_{nt}_2, %bwd_acc_g_{nt}_3}},\n"
            ));
            ptx.push_str("        {%bwd_ag_0, %bwd_ag_1, %bwd_ag_2, %bwd_ag_3},\n");
            ptx.push_str(&format!("        {{%bwd_bg_{nt}_0, %bwd_bg_{nt}_1}},\n"));
            ptx.push_str(&format!(
                "        {{%bwd_acc_g_{nt}_0, %bwd_acc_g_{nt}_1, %bwd_acc_g_{nt}_2, %bwd_acc_g_{nt}_3}};\n"
            ));
        }
    });

    ptx.push_str("    add.u32 %bwd_mma_k_iter, %bwd_mma_k_iter, 1;\n");
    ptx.push_str(&format!(
        "    setp.lt.u32 %bwd_mma_pk, %bwd_mma_k_iter, {};\n",
        k_iters_kv
    ));
    ptx.push_str("    @%bwd_mma_pk bra BWD_MAIN_MMA_DQ_K_LOOP;\n\n");

    // Scale and atomicAdd dQ results to global dQ
    // dQ[global_q_row, d] += acc * scale
    // global_q_row = q_start + m_tile*16 + thread_row
    // Unit ownership replaces the historical warp-0 redundancy gate: each
    // (m-tile, n-tile) unit is atomically added exactly once, by its owner.
    emit_bwd_nt_arms(ptx, "BWD_MMA_DQ_ACC", n_tiles_hd, q_wnt, &mut |ptx, nts| {
        emit_atomicadd_mma_to_global_dq(ptx, "%bwd_acc_g", nts, config);
    });

    // Advance m-tile (stride = warp m-groups; row stride for the S_tile
    // A-fragment is block_kv, so m_byte_off advances by that stride here)
    ptx.push_str(&format!(
        "    add.u32 %bwd_mma_m_byte_off, %bwd_mma_m_byte_off, {};  // += m_w * MMA_M * block_kv * 4 (S_tile row stride)\n",
        q_mw * MMA_M * block_kv_u * 4
    ));
    ptx.push_str(&format!(
        "    add.u32 %bwd_mma_m_tile, %bwd_mma_m_tile, {q_mw};\n"
    ));
    ptx.push_str("    bra BWD_MAIN_MMA_DQ_M_LOOP;\n");
    ptx.push_str("BWD_MAIN_MMA_DQ_M_DONE:\n");
    ptx.push_str("    bar.sync 0;  // dQ accumulation done\n\n");

    // ══════════════════════════════════════════════════════════════════
    // MMA Step 3g: dK += dS^T @ Q * scale → accumulate to dK_local shmem
    // Shape: [block_kv, block_q] @ [block_q, head_dim] → [block_kv, head_dim]
    // A = dS^T (transposed read from S_tile[block_q, block_kv])
    // B = Q (row-major [block_q, hd_padded])
    // ══════════════════════════════════════════════════════════════════
    ptx.push_str("    // === MMA Step 3g: dK += dS^T @ Q * scale ===\n");
    ptx.push_str(&format!(
        "    // m_tiles_kv={}, n_tiles_hd={}, k_iters_q={}\n",
        m_tiles_kv, n_tiles_hd, k_iters_q
    ));

    emit_bwd_m_loop_init(ptx, g_wnt, MMA_M * hd_padded_u * 4);
    ptx.push_str("BWD_MAIN_MMA_DK_M_LOOP:\n");
    ptx.push_str(&format!(
        "    setp.ge.u32 %p0, %bwd_mma_m_tile, {};\n",
        m_tiles_kv
    ));
    ptx.push_str("    @%p0 bra BWD_MAIN_MMA_DK_M_DONE;\n\n");

    // Zero accumulators
    for nt in 0..n_tiles_hd {
        for r in 0..4 {
            ptx.push_str(&format!(
                "    mov.f32 %bwd_acc_g_{}_{}, {};\n",
                nt, r, f32_bits(F32_ZERO)
            ));
        }
    }

    // K-dimension loop (over block_q, reduction)
    ptx.push_str("    mov.u32 %bwd_mma_k_iter, 0;\n");
    ptx.push_str("BWD_MAIN_MMA_DK_K_LOOP:\n");

    // A-fragment from dS^T: transposed from S_tile[block_q, block_kv]
    // Same transpose pattern as P^T in step 3c
    emit_load_a_fragment_transposed(
        ptx,
        "%bwd_ag",
        s_shmem_offset as usize,
        block_kv_u,
    );

    // B-fragments from Q shmem [block_q, hd_padded] + MMAs, per warp partition
    emit_bwd_nt_arms(ptx, "BWD_MMA_DK_NT", n_tiles_hd, g_wnt, &mut |ptx, nts| {
        for nt in nts.clone() {
            emit_load_b_fragment_row_major_k_is_q(
                ptx,
                &format!("%bwd_bg_{nt}"),
                q_shmem_offset as usize,
                hd_padded_u,
                nt,
            );
        }
        for nt in nts {
            ptx.push_str("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n");
            ptx.push_str(&format!(
                "        {{%bwd_acc_g_{nt}_0, %bwd_acc_g_{nt}_1, %bwd_acc_g_{nt}_2, %bwd_acc_g_{nt}_3}},\n"
            ));
            ptx.push_str("        {%bwd_ag_0, %bwd_ag_1, %bwd_ag_2, %bwd_ag_3},\n");
            ptx.push_str(&format!("        {{%bwd_bg_{nt}_0, %bwd_bg_{nt}_1}},\n"));
            ptx.push_str(&format!(
                "        {{%bwd_acc_g_{nt}_0, %bwd_acc_g_{nt}_1, %bwd_acc_g_{nt}_2, %bwd_acc_g_{nt}_3}};\n"
            ));
        }
    });

    ptx.push_str("    add.u32 %bwd_mma_k_iter, %bwd_mma_k_iter, 1;\n");
    ptx.push_str(&format!(
        "    setp.lt.u32 %bwd_mma_pk, %bwd_mma_k_iter, {};\n",
        k_iters_q
    ));
    ptx.push_str("    @%bwd_mma_pk bra BWD_MAIN_MMA_DK_K_LOOP;\n\n");

    // Scale and accumulate dK. Unit ownership replaces the warp-0 redundancy
    // gate (see the dV note). Multi-warp: mul-then-add into the persistent
    // registers — the SAME two-rounding shape as the historical
    // scale-then-atom.shared.add, so dK stays bit-identical (a single fma
    // here would round differently).
    emit_bwd_nt_arms(ptx, "BWD_MMA_DK_ACC", n_tiles_hd, g_wnt, &mut |ptx, nts| {
        if warps > 1 {
            for nt in nts {
                for r in 0..4 {
                    ptx.push_str(&format!(
                        "    mul.f32 %bwd_mma_f32_lo, %bwd_acc_g_{nt}_{r}, %bwd_kscale;\n"
                    ));
                    ptx.push_str(&format!(
                        "    add.f32 %bwd_dkp_{nt}_{r}, %bwd_dkp_{nt}_{r}, %bwd_mma_f32_lo;\n"
                    ));
                }
            }
        } else {
            emit_accumulate_mma_to_shmem_scaled(
                ptx,
                "%bwd_acc_g",
                nts,
                dk_shmem_offset as usize,
                hd_padded_u,
            );
        }
    });

    // Advance m-tile (stride = warp m-groups)
    ptx.push_str(&format!(
        "    add.u32 %bwd_mma_m_byte_off, %bwd_mma_m_byte_off, {};  // += m_w * MMA_M * hd_padded * 4\n",
        g_mw * MMA_M * hd_padded_u * 4
    ));
    ptx.push_str(&format!(
        "    add.u32 %bwd_mma_m_tile, %bwd_mma_m_tile, {g_mw};\n"
    ));
    ptx.push_str("    bra BWD_MAIN_MMA_DK_M_LOOP;\n");
    ptx.push_str("BWD_MAIN_MMA_DK_M_DONE:\n");
    ptx.push_str("BWD_MAIN_STEPS_DONE:\n");
    ptx.push_str("    bar.sync 0;  // all steps 3a-3g done (MMA path)\n\n");

    // Advance i_block
    ptx.push_str("    add.u64 %rd24, %rd24, 1;  // i_block++\n");
    ptx.push_str("    bra BWD_MAIN_Q_LOOP;\n");
    ptx.push_str("BWD_MAIN_Q_LOOP_END:\n\n");
}

// ────────────────────────────────────────────────────────────────────────
// MMA fragment load / store helpers for backward kernel
// ────────────────────────────────────────────────────────────────────────

/// Load A-fragment from a row-major tile in shmem.
/// The tile is stored as f32 and converted to f16 on load.
/// `frag_prefix`: e.g. "%bwd_aq" → registers %bwd_aq_0..3
/// `shmem_base`: byte offset of the tile in shmem
/// `row_stride_elems`: row stride in elements (e.g. hd_padded)
/// `m_byte_off_reg`: register holding m_tile * MMA_M * row_stride * 4
fn emit_load_a_fragment_row_major(
    ptx: &mut String,
    frag_prefix: &str,
    shmem_base: usize,
    row_stride_elems: usize,
    m_byte_off_reg: &str,
) {
    ptx.push_str(&format!(
        "    // Load A-fragment (row-major, hw m16n8k16 layout) from shmem[{}..]\n",
        shmem_base
    ));
    // reg i → A[row = m*16 + g + 8*(i&1), col = k_iter*16 + 2t + 8*(i>=2)] and col+1.
    // byte addr = (row*row_stride + col)*4 + base
    //           = m_byte_off + (g + row_add)*row_stride*4 + (k_iter*16 + 2t + col_add)*4 + base
    for i in 0..4 {
        let row_add = if i & 1 == 1 { 8 } else { 0 };
        let col_add = if i >= 2 { 8 } else { 0 };
        ptx.push_str(&format!(
            "    mul.lo.u32 %bwd_mma_addr, %bwd_mma_gid, {};  // g * row_stride * 4\n",
            row_stride_elems * 4
        ));
        if row_add > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + 8 rows (i&1)\n",
                row_add * row_stride_elems * 4
            ));
        }
        ptx.push_str(&format!(
            "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + m_tile row byte offset\n",
            m_byte_off_reg
        ));
        ptx.push_str(&format!(
            "    mad.lo.u32 %bwd_mma_addr, %bwd_mma_k_iter, {}, %bwd_mma_addr;  // + k_iter*16*4\n",
            MMA_K * 4
        ));
        ptx.push_str("    mad.lo.u32 %bwd_mma_addr, %bwd_mma_tid2, 4, %bwd_mma_addr;  // + 2t*4\n");
        let const_add = col_add * 4 + shmem_base;
        if const_add > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + 8*4 (i>=2 col) + shmem base\n",
                const_add
            ));
        }
        emit_smem_load_mma(ptx, "f32", "%bwd_mma_f32_lo");
        ptx.push_str("    add.u32 %bwd_mma_addr, %bwd_mma_addr, 4;  // next col\n");
        emit_smem_load_mma(ptx, "f32", "%bwd_mma_f32_hi");
        ptx.push_str("    cvt.rn.f16.f32 %bwd_mma_h0, %bwd_mma_f32_lo;\n");
        ptx.push_str("    cvt.rn.f16.f32 %bwd_mma_h1, %bwd_mma_f32_hi;\n");
        ptx.push_str(&format!(
            "    mov.b32 {frag_prefix}_{i}, {{%bwd_mma_h0, %bwd_mma_h1}};\n"
        ));
    }
}

/// Load A-fragment from S_tile (row-major [block_q, block_kv]) where the row stride
/// is block_kv (not hd_padded). Used for dS in step 3f.
fn emit_load_a_fragment_s_tile(
    ptx: &mut String,
    frag_prefix: &str,
    shmem_base: usize,
    row_stride_elems: usize, // block_kv
) {
    ptx.push_str(&format!(
        "    // Load A-fragment from S_tile (hw m16n8k16 layout, row stride={}) at shmem[{}..]\n",
        row_stride_elems, shmem_base
    ));
    // Same hardware A layout as emit_load_a_fragment_row_major, but the row byte
    // offset comes from %bwd_mma_m_byte_off (which the 3f caller advances by
    // MMA_M*block_kv*4) and the row stride is block_kv.
    for i in 0..4 {
        let row_add = if i & 1 == 1 { 8 } else { 0 };
        let col_add = if i >= 2 { 8 } else { 0 };
        ptx.push_str(&format!(
            "    mul.lo.u32 %bwd_mma_addr, %bwd_mma_gid, {};  // g * row_stride * 4\n",
            row_stride_elems * 4
        ));
        if row_add > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + 8 rows (i&1)\n",
                row_add * row_stride_elems * 4
            ));
        }
        ptx.push_str("    add.u32 %bwd_mma_addr, %bwd_mma_addr, %bwd_mma_m_byte_off;  // + m_tile row byte offset\n");
        ptx.push_str(&format!(
            "    mad.lo.u32 %bwd_mma_addr, %bwd_mma_k_iter, {}, %bwd_mma_addr;  // + k_iter*16*4\n",
            MMA_K * 4
        ));
        ptx.push_str("    mad.lo.u32 %bwd_mma_addr, %bwd_mma_tid2, 4, %bwd_mma_addr;  // + 2t*4\n");
        let const_add = col_add * 4 + shmem_base;
        if const_add > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + 8*4 (i>=2 col) + shmem base\n",
                const_add
            ));
        }
        emit_smem_load_mma(ptx, "f32", "%bwd_mma_f32_lo");
        ptx.push_str("    add.u32 %bwd_mma_addr, %bwd_mma_addr, 4;  // next col\n");
        emit_smem_load_mma(ptx, "f32", "%bwd_mma_f32_hi");
        ptx.push_str("    cvt.rn.f16.f32 %bwd_mma_h0, %bwd_mma_f32_lo;\n");
        ptx.push_str("    cvt.rn.f16.f32 %bwd_mma_h1, %bwd_mma_f32_hi;\n");
        ptx.push_str(&format!(
            "    mov.b32 {frag_prefix}_{i}, {{%bwd_mma_h0, %bwd_mma_h1}};\n"
        ));
    }
}

/// Load A-fragment from a TRANSPOSED matrix stored in S_tile shmem.
///
/// Source matrix: S_tile[block_q, block_kv] stored row-major.
/// We want A^T[kv_row, q_col] = S_tile[q_col, kv_row].
///
/// m_tile indexes rows of A^T (= columns of S_tile = KV dimension)
/// k_iter indexes cols of A^T (= rows of S_tile = Q dimension)
///
/// For A-fragment, thread needs:
///   row_in_tile = a_row (from laneid mapping)
///   actual_m_row = m_tile*16 + a_row
///   For register i, k values are at k_iter*16 + k_pair (k_pair = i*4, i*4+1)
///
/// S_tile address for A^T[actual_m_row, k_val]:
///   = S_tile[k_val][actual_m_row]
///   = shmem_base + (k_val * col_stride + actual_m_row) * 4
///
/// `col_stride`: block_kv (S_tile row width)
fn emit_load_a_fragment_transposed(
    ptx: &mut String,
    frag_prefix: &str,
    shmem_base: usize,
    col_stride: usize, // block_kv
) {
    ptx.push_str(&format!(
        "    // Load A-fragment TRANSPOSED (hw m16n8k16 layout) from S_tile at shmem[{}..] (col_stride={})\n",
        shmem_base, col_stride
    ));
    // A = S_tile^T. A[m,k] = S_tile[k, m], where m is the M-dim (KV index, a COLUMN
    // of S_tile) and k is the K-dim (Q index, a ROW of S_tile).
    // reg i → m = m_tile*16 + g + 8*(i&1),  k = k_iter*16 + 2t + 8*(i>=2).
    // A[m,k]=S_tile[k,m] at (k*col_stride + m)*4 + base; the pair packs consecutive
    // k (k, k+1) which are col_stride apart in S_tile → hi at + col_stride*4.
    for i in 0..4 {
        let row_add = if i & 1 == 1 { 8 } else { 0 }; // M (kv column) +8
        let col_add = if i >= 2 { 8 } else { 0 }; // K (q row) +8
        // m (S_tile column index) = m_tile*16 + g + row_add  → %bwd_mma_addr2
        ptx.push_str(&format!(
            "    mul.lo.u32 %bwd_mma_addr2, %bwd_mma_m_tile, {};  // m_tile*16\n",
            MMA_M
        ));
        ptx.push_str("    add.u32 %bwd_mma_addr2, %bwd_mma_addr2, %bwd_mma_gid;  // + g = m\n");
        if row_add > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr2, %bwd_mma_addr2, {};  // + 8 (i&1, M column)\n",
                row_add
            ));
        }
        // k*col_stride (elements): k = k_iter*16 + 2t + col_add
        ptx.push_str(&format!(
            "    mul.lo.u32 %bwd_mma_addr, %bwd_mma_k_iter, {};  // k_iter*16*col_stride\n",
            MMA_K * col_stride
        ));
        ptx.push_str(&format!(
            "    mad.lo.u32 %bwd_mma_addr, %bwd_mma_tid2, {}, %bwd_mma_addr;  // + 2t*col_stride\n",
            col_stride
        ));
        if col_add > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + 8*col_stride (i>=2, K row)\n",
                col_add * col_stride
            ));
        }
        ptx.push_str("    add.u32 %bwd_mma_addr, %bwd_mma_addr, %bwd_mma_addr2;  // + m\n");
        ptx.push_str("    shl.b32 %bwd_mma_addr, %bwd_mma_addr, 2;  // * 4 bytes\n");
        if shmem_base > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + shmem base\n",
                shmem_base
            ));
        }
        emit_smem_load_mma(ptx, "f32", "%bwd_mma_f32_lo");
        // next k (k+1): + col_stride*4 bytes
        ptx.push_str(&format!(
            "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + col_stride*4 (next k row of S_tile)\n",
            col_stride * 4
        ));
        emit_smem_load_mma(ptx, "f32", "%bwd_mma_f32_hi");

        ptx.push_str("    cvt.rn.f16.f32 %bwd_mma_h0, %bwd_mma_f32_lo;\n");
        ptx.push_str("    cvt.rn.f16.f32 %bwd_mma_h1, %bwd_mma_f32_hi;\n");
        ptx.push_str(&format!(
            "    mov.b32 {frag_prefix}_{i}, {{%bwd_mma_h0, %bwd_mma_h1}};\n"
        ));
    }
}

/// Load B-fragment from a row-major tile where the B-operand's row dimension is indexed
/// by b_row (from laneid mapping) and the k-iteration indexes rows of the source tile.
///
/// Used for K/V tiles stored as [block_kv, hd_padded] where the k-dimension iterates over
/// the head_dim (columns) and n-tiles index different row groups.
///
/// This is the standard B-fragment load from the forward kernel.
fn emit_load_b_fragment_row_major(
    ptx: &mut String,
    frag_name: &str,
    shmem_base: usize,
    row_stride_elems: usize,
    n_tile: usize,
) {
    ptx.push_str(&format!(
        "    // B-fragment (col-major K^T/V^T, hw m16n8k16) for n_tile={} from shmem[{}..]\n",
        n_tile, shmem_base
    ));
    // B[k,n] = T[n, k] where T=[block_kv, row_stride] row-major, n=block_kv row,
    // k=head_dim col. reg bi → Ncol n = nt*8 + g, Krow k = k_iter*16 + 2t + 8*bi;
    // the pair packs consecutive k (T[n,k], T[n,k+1] contiguous) → hi at +4.
    // byte addr = (n*row_stride + k)*4 + base
    //           = (g + nt*8)*row_stride*4 + (k_iter*16 + 2t + 8*bi)*4 + base
    for bi in 0..2 {
        let k_add = bi * 8;
        ptx.push_str(&format!(
            "    mul.lo.u32 %bwd_mma_addr, %bwd_mma_gid, {};  // g * row_stride * 4 (N row)\n",
            row_stride_elems * 4
        ));
        ptx.push_str(&format!(
            "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + nt*8 rows\n",
            n_tile * MMA_N * row_stride_elems * 4
        ));
        ptx.push_str(&format!(
            "    mad.lo.u32 %bwd_mma_addr, %bwd_mma_k_iter, {}, %bwd_mma_addr;  // + k_iter*16*4\n",
            MMA_K * 4
        ));
        ptx.push_str("    mad.lo.u32 %bwd_mma_addr, %bwd_mma_tid2, 4, %bwd_mma_addr;  // + 2t*4 (K)\n");
        let const_add = k_add * 4 + shmem_base;
        if const_add > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + 8*4 (bi, K) + shmem base\n",
                const_add
            ));
        }
        emit_smem_load_mma(ptx, "f32", "%bwd_mma_f32_lo");
        ptx.push_str("    add.u32 %bwd_mma_addr, %bwd_mma_addr, 4;  // next k\n");
        emit_smem_load_mma(ptx, "f32", "%bwd_mma_f32_hi");
        ptx.push_str("    cvt.rn.f16.f32 %bwd_mma_h0, %bwd_mma_f32_lo;\n");
        ptx.push_str("    cvt.rn.f16.f32 %bwd_mma_h1, %bwd_mma_f32_hi;\n");
        ptx.push_str(&format!(
            "    mov.b32 {frag_name}_{bi}, {{%bwd_mma_h0, %bwd_mma_h1}};\n"
        ));
    }
}

/// Load B-fragment from a row-major tile where k_iter indexes ROWS of the source
/// (used for dV/dK/dQ where the reduction dimension is block_q or block_kv and
/// the output columns come from head_dim).
///
/// Source tile: [reduction_dim, hd_padded]
/// B-fragment for n_tile nt covers columns [nt*8 .. nt*8+8)
/// k_iter covers rows [k_iter*16 .. k_iter*16+16)
/// b_row maps to the thread's row within the 16-row k-tile
///
/// Unlike the standard B load, here the k_iter multiplies by row_stride (not column stride)
/// because we're iterating over rows of the source tile.
fn emit_load_b_fragment_row_major_k_is_q(
    ptx: &mut String,
    frag_name: &str,
    shmem_base: usize,
    row_stride_elems: usize,
    n_tile: usize,
) {
    ptx.push_str(&format!(
        "    // B-fragment (col-major, K=row-of-source, hw m16n8k16) for n_tile={} from shmem[{}..]\n",
        n_tile, shmem_base
    ));
    // B[k,n] = T[k, n] where T=[reduction_dim, row_stride] row-major, k=reduction row,
    // n=head_dim col. reg bi → Krow k = k_iter*16 + 2t + 8*bi, Ncol n = nt*8 + g;
    // the pair packs consecutive k (T[k,n], T[k+1,n] are row_stride apart) → hi at
    // + row_stride*4. byte addr_lo = (k*row_stride + n)*4 + base.
    for bi in 0..2 {
        let k_add = bi * 8;
        // k = k_iter*16 + 2t + k_add  (elements)
        ptx.push_str(&format!(
            "    mul.lo.u32 %bwd_mma_addr, %bwd_mma_k_iter, {};  // k_iter*16\n",
            MMA_K
        ));
        ptx.push_str("    add.u32 %bwd_mma_addr, %bwd_mma_addr, %bwd_mma_tid2;  // + 2t\n");
        if k_add > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + 8 (bi)\n",
                k_add
            ));
        }
        ptx.push_str(&format!(
            "    mul.lo.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // k * row_stride (elements)\n",
            row_stride_elems
        ));
        // + n = nt*8 + g
        ptx.push_str("    add.u32 %bwd_mma_addr, %bwd_mma_addr, %bwd_mma_gid;  // + g (N col)\n");
        if n_tile > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + nt*8 (N col)\n",
                n_tile * MMA_N
            ));
        }
        ptx.push_str("    shl.b32 %bwd_mma_addr, %bwd_mma_addr, 2;  // * 4 bytes\n");
        if shmem_base > 0 {
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + shmem base\n",
                shmem_base
            ));
        }
        emit_smem_load_mma(ptx, "f32", "%bwd_mma_f32_lo");
        ptx.push_str(&format!(
            "    add.u32 %bwd_mma_addr, %bwd_mma_addr, {};  // + row_stride*4 (next k)\n",
            row_stride_elems * 4
        ));
        emit_smem_load_mma(ptx, "f32", "%bwd_mma_f32_hi");
        ptx.push_str("    cvt.rn.f16.f32 %bwd_mma_h0, %bwd_mma_f32_lo;\n");
        ptx.push_str("    cvt.rn.f16.f32 %bwd_mma_h1, %bwd_mma_f32_hi;\n");
        ptx.push_str(&format!(
            "    mov.b32 {frag_name}_{bi}, {{%bwd_mma_h0, %bwd_mma_h1}};\n"
        ));
    }
}

/// Store MMA accumulator tile results to shared memory.
/// Optionally applies the %scale factor before storing.
fn emit_scale_and_store_mma_tile(
    ptx: &mut String,
    acc_prefix: &str,
    nts: std::ops::Range<usize>,
    shmem_base: usize,
    row_width: usize, // number of columns in the output tile (e.g. block_kv)
    apply_scale: bool,
) {
    ptx.push_str("    // Store MMA accumulator results to shmem\n");

    for nt in nts {
        for r in 0..4 {
            if apply_scale {
                ptx.push_str(&format!(
                    "    mul.f32 {acc_prefix}_{nt}_{r}, {acc_prefix}_{nt}_{r}, %scale;\n"
                ));
            }
            // hw C layout: reg r → row = m_tile*16 + g + 8*(r>=2), col = nt*8 + 2t + (r&1)
            let row_add = if r >= 2 { 8 } else { 0 };
            let col_add = r & 1;
            ptx.push_str(&format!(
                "    mul.lo.u32 %bwd_mma_store_row, %bwd_mma_m_tile, {};\n",
                MMA_M
            ));
            ptx.push_str(
                "    add.u32 %bwd_mma_store_row, %bwd_mma_store_row, %bwd_mma_gid;  // + g\n",
            );
            if row_add > 0 {
                ptx.push_str(&format!(
                    "    add.u32 %bwd_mma_store_row, %bwd_mma_store_row, {};  // + 8 (r>=2)\n",
                    row_add
                ));
            }
            // addr = shmem_base + (row * row_width + nt*8 + 2t + (r&1)) * 4
            ptx.push_str(&format!(
                "    mul.lo.u32 %bwd_mma_store_addr, %bwd_mma_store_row, {};\n",
                row_width
            ));
            ptx.push_str(
                "    add.u32 %bwd_mma_store_addr, %bwd_mma_store_addr, %bwd_mma_tid2;  // + 2t\n",
            );
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_store_addr, %bwd_mma_store_addr, {};  // + nt*MMA_N + (r&1)\n",
                nt * MMA_N + col_add
            ));
            ptx.push_str("    shl.b32 %bwd_mma_store_addr, %bwd_mma_store_addr, 2;\n");
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_store_addr, %bwd_mma_store_addr, {};\n",
                shmem_base
            ));
            ptx.push_str("    cvt.u64.u32 %bwd_mma_store_addr_64, %bwd_mma_store_addr;\n");
            emit_smem_store(ptx, "f32", "%bwd_mma_store_addr_64", &format!("{acc_prefix}_{nt}_{r}"));
        }
    }
}

/// Accumulate MMA results to shared memory via atom.shared.add.f32 (no scaling).
/// Used for dV += P^T @ dO.
fn emit_accumulate_mma_to_shmem(
    ptx: &mut String,
    acc_prefix: &str,
    nts: std::ops::Range<usize>,
    shmem_base: usize,
    row_stride_elems: usize, // hd_padded
) {
    ptx.push_str("    // Accumulate MMA results to shmem via atomicAdd (undoing the gradient prescale)\n");

    for nt in nts {
        for r in 0..4 {
            ptx.push_str(&format!(
                "    mul.f32 {acc_prefix}_{nt}_{r}, {acc_prefix}_{nt}_{r}, %bwd_ginv;\n"
            ));
            // hw C layout: reg r → row = m_tile*16 + g + 8*(r>=2), col = nt*8 + 2t + (r&1)
            let row_add = if r >= 2 { 8 } else { 0 };
            let col_add = r & 1;
            ptx.push_str(&format!(
                "    mul.lo.u32 %bwd_mma_store_row, %bwd_mma_m_tile, {};\n",
                MMA_M
            ));
            ptx.push_str(
                "    add.u32 %bwd_mma_store_row, %bwd_mma_store_row, %bwd_mma_gid;  // + g\n",
            );
            if row_add > 0 {
                ptx.push_str(&format!(
                    "    add.u32 %bwd_mma_store_row, %bwd_mma_store_row, {};  // + 8 (r>=2)\n",
                    row_add
                ));
            }
            // addr = shmem_base + (row * row_stride + nt*8 + 2t + (r&1)) * 4
            ptx.push_str(&format!(
                "    mul.lo.u32 %bwd_mma_store_addr, %bwd_mma_store_row, {};\n",
                row_stride_elems
            ));
            ptx.push_str(
                "    add.u32 %bwd_mma_store_addr, %bwd_mma_store_addr, %bwd_mma_tid2;  // + 2t\n",
            );
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_store_addr, %bwd_mma_store_addr, {};  // + nt*MMA_N + (r&1)\n",
                nt * MMA_N + col_add
            ));
            ptx.push_str("    shl.b32 %bwd_mma_store_addr, %bwd_mma_store_addr, 2;\n");
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_store_addr, %bwd_mma_store_addr, {};\n",
                shmem_base
            ));
            ptx.push_str("    cvt.u64.u32 %bwd_mma_store_addr_64, %bwd_mma_store_addr;\n");
            emit_smem_atom_add_f32(ptx, "%bwd_mma_f32_lo", "%bwd_mma_store_addr_64", &format!("{acc_prefix}_{nt}_{r}"));
        }
    }
}

/// Accumulate MMA results to shared memory via atom.shared.add.f32 WITH scale factor.
/// Used for dK += dS^T @ Q * scale.
fn emit_accumulate_mma_to_shmem_scaled(
    ptx: &mut String,
    acc_prefix: &str,
    nts: std::ops::Range<usize>,
    shmem_base: usize,
    row_stride_elems: usize,
) {
    ptx.push_str("    // Accumulate MMA results to shmem via atomicAdd (with scale)\n");

    for nt in nts {
        for r in 0..4 {
            // Scale first (attention scale and the gradient-prescale reciprocal)
            ptx.push_str(&format!(
                "    mul.f32 {acc_prefix}_{nt}_{r}, {acc_prefix}_{nt}_{r}, %bwd_kscale;\n"
            ));
            // hw C layout: reg r → row = m_tile*16 + g + 8*(r>=2), col = nt*8 + 2t + (r&1)
            let row_add = if r >= 2 { 8 } else { 0 };
            let col_add = r & 1;
            ptx.push_str(&format!(
                "    mul.lo.u32 %bwd_mma_store_row, %bwd_mma_m_tile, {};\n",
                MMA_M
            ));
            ptx.push_str(
                "    add.u32 %bwd_mma_store_row, %bwd_mma_store_row, %bwd_mma_gid;  // + g\n",
            );
            if row_add > 0 {
                ptx.push_str(&format!(
                    "    add.u32 %bwd_mma_store_row, %bwd_mma_store_row, {};  // + 8 (r>=2)\n",
                    row_add
                ));
            }
            ptx.push_str(&format!(
                "    mul.lo.u32 %bwd_mma_store_addr, %bwd_mma_store_row, {};\n",
                row_stride_elems
            ));
            ptx.push_str(
                "    add.u32 %bwd_mma_store_addr, %bwd_mma_store_addr, %bwd_mma_tid2;  // + 2t\n",
            );
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_store_addr, %bwd_mma_store_addr, {};  // + nt*MMA_N + (r&1)\n",
                nt * MMA_N + col_add
            ));
            ptx.push_str("    shl.b32 %bwd_mma_store_addr, %bwd_mma_store_addr, 2;\n");
            ptx.push_str(&format!(
                "    add.u32 %bwd_mma_store_addr, %bwd_mma_store_addr, {};\n",
                shmem_base
            ));
            ptx.push_str("    cvt.u64.u32 %bwd_mma_store_addr_64, %bwd_mma_store_addr;\n");
            emit_smem_atom_add_f32(ptx, "%bwd_mma_f32_lo", "%bwd_mma_store_addr_64", &format!("{acc_prefix}_{nt}_{r}"));
        }
    }
}

/// Emit atomicAdd of MMA dQ results to global dQ memory (with scale).
/// dQ[global_q_row, d] += acc * scale
/// global_q_row = q_start + m_tile*16 + thread_row
fn emit_atomicadd_mma_to_global_dq(
    ptx: &mut String,
    acc_prefix: &str,
    nts: std::ops::Range<usize>,
    config: &FlashAttentionBackwardConfig,
) {
    ptx.push_str("    // AtomicAdd MMA dQ results to global dQ (with scale)\n");

    for nt in nts {
        for r in 0..4 {
            // Scale (attention scale and the gradient-prescale reciprocal)
            ptx.push_str(&format!(
                "    mul.f32 {acc_prefix}_{nt}_{r}, {acc_prefix}_{nt}_{r}, %bwd_kscale;\n"
            ));
            // hw C layout: reg r → q_row_local = m_tile*16 + g + 8*(r>=2),
            //              d (col) = nt*8 + 2t + (r&1)
            let row_add: usize = if r >= 2 { 8 } else { 0 };
            let col_add: usize = r & 1;

            // global_q_row = q_start + m_tile*16 + g + row_add
            // dQ_addr = dq_ptr + (bh_elem_offset + global_q_row * head_dim + d) * 4
            ptx.push_str(&format!(
                "    mul.lo.u32 %bwd_mma_store_row, %bwd_mma_m_tile, {};\n",
                MMA_M
            ));
            ptx.push_str(
                "    add.u32 %bwd_mma_store_row, %bwd_mma_store_row, %bwd_mma_gid;  // + g\n",
            );
            if row_add > 0 {
                ptx.push_str(&format!(
                    "    add.u32 %bwd_mma_store_row, %bwd_mma_store_row, {};  // + 8 (r>=2)\n",
                    row_add
                ));
            }
            // Convert to u64 and add q_start (%rd25)
            ptx.push_str(
                "    cvt.u64.u32 %bwd_mma_gaddr, %bwd_mma_store_row;  // row as u64\n",
            );
            ptx.push_str(
                "    add.u64 %bwd_mma_gaddr, %bwd_mma_gaddr, %rd25;   // + q_start\n",
            );
            // global_q_row * head_dim
            ptx.push_str(
                "    mul.lo.u64 %bwd_mma_gaddr, %bwd_mma_gaddr, %rd10;  // * head_dim\n",
            );
            // + bh_elem_offset (%rd15)
            ptx.push_str(
                "    add.u64 %bwd_mma_gaddr, %bwd_mma_gaddr, %rd15;\n",
            );
            // + d = nt*8 + 2t + (r&1)
            ptx.push_str(
                "    cvt.u64.u32 %rd35, %bwd_mma_tid2;  // 2t as u64\n",
            );
            ptx.push_str(&format!(
                "    add.u64 %bwd_mma_gaddr, %bwd_mma_gaddr, {};  // + nt*MMA_N + (r&1)\n",
                nt * MMA_N + col_add
            ));
            ptx.push_str(
                "    add.u64 %bwd_mma_gaddr, %bwd_mma_gaddr, %rd35;  // + 2t\n",
            );
            // * 4 bytes
            ptx.push_str(
                "    shl.b64 %bwd_mma_gaddr, %bwd_mma_gaddr, 2;\n",
            );
            // + dq_ptr (%rd4)
            ptx.push_str(
                "    add.u64 %bwd_mma_gaddr, %bwd_mma_gaddr, %rd4;  // + dq_ptr\n",
            );
            ptx.push_str(&format!(
                "    atom.global.add.f32 %bwd_mma_f32_lo, [%bwd_mma_gaddr], {acc_prefix}_{nt}_{r};\n"
            ));
        }
    }

    let _ = config; // config used for documentation/future extensions
}

/// Store dK_local and dV_local from shared memory to global dK/dV arrays.
///
/// GQA entry: dK/dV are `[b, kv_h, s, d]` and this runs AFTER the group loop
/// (where `%rd15` holds the LAST group member's q-head offset), so the base
/// must be the kv-side `%rd_gqa_kvoff`. The SMEM accumulators at this point
/// hold the sum over ALL of the group's q-heads — the group reduction is the
/// serial in-CTA accumulation, not a global-memory reduce.
fn emit_bwd_main_store_dk_dv(
    ptx: &mut String,
    config: &FlashAttentionBackwardConfig,
    gqa: bool,
    nthreads: i64,
) {
    let hd_padded = config.head_dim + BWD_PAD;
    let k_tile_bytes = config.block_kv * hd_padded * 4;
    let v_tile_bytes = config.block_kv * hd_padded * 4;
    let q_tile_bytes = config.block_q * hd_padded * 4;
    let do_tile_bytes = config.block_q * hd_padded * 4;
    let dk_shmem_offset = k_tile_bytes + v_tile_bytes + q_tile_bytes + do_tile_bytes;
    let dv_shmem_offset = dk_shmem_offset + config.block_kv * hd_padded * 4;
    let kv_base_reg = if gqa { "%rd_gqa_kvoff" } else { "%rd15" };

    ptx.push_str("    // === Store dK_local and dV_local to global memory ===\n");

    // dK global base: dk_ptr + (kv_elem_offset + kv_start * head_dim) * 4
    ptx.push_str("    mul.lo.u64 %rd20, %rd14, %rd10;  // kv_start * head_dim\n");
    ptx.push_str(&format!("    add.u64 %rd20, {kv_base_reg}, %rd20;\n"));
    ptx.push_str("    shl.b64 %rd20, %rd20, 2;\n");
    ptx.push_str("    add.u64 %rd20, %rd5, %rd20;  // dk_global_base\n\n");

    // dV global base
    ptx.push_str("    mul.lo.u64 %rd21, %rd14, %rd10;\n");
    ptx.push_str(&format!("    add.u64 %rd21, {kv_base_reg}, %rd21;\n"));
    ptx.push_str("    shl.b64 %rd21, %rd21, 2;\n");
    ptx.push_str("    add.u64 %rd21, %rd6, %rd21;  // dv_global_base\n\n");

    // Store dK: coalesced smem -> global copy of the CTA-exclusive kv slice
    emit_bwd_coalesced_tile_copy(
        ptx,
        "BWD_MAIN_STORE_DK",
        config.block_kv,
        config.head_dim,
        hd_padded,
        nthreads,
        "%rd20",
        dk_shmem_offset,
        false,
        None,
    );

    // Store dV
    emit_bwd_coalesced_tile_copy(
        ptx,
        "BWD_MAIN_STORE_DV",
        config.block_kv,
        config.head_dim,
        hd_padded,
        nthreads,
        "%rd21",
        dv_shmem_offset,
        false,
        None,
    );
}

/// Multi-warp store epilogue: scatter the persistent per-warp dK/dV register
/// accumulators straight to global memory (the SMEM tiles no longer exist).
///
/// Each warp owns exactly one dV/dK m-tile (m_tile = wid / w_nt) and a fixed
/// nt slice; the per-register C-layout mapping is the same as the accumulate
/// helpers': reg r -> row = m_tile*16 + g + 8*(r>=2), col = nt*8 + 2t + (r&1).
/// The kv slice is CTA-exclusive (GQA included — the group reduction already
/// happened in the registers), so these are plain `st.global.f32`. dK was
/// scaled during accumulation; no scale here.
fn emit_bwd_main_store_dk_dv_regs(
    ptx: &mut String,
    config: &FlashAttentionBackwardConfig,
    gqa: bool,
    warps: i64,
) {
    let n_tiles_hd = (config.head_dim as usize) / MMA_N;
    let m_tiles_kv = (config.block_kv as usize) / MMA_M;
    let (_g_mw, g_wnt) = bwd_step_partition(m_tiles_kv, n_tiles_hd, warps as usize)
        .expect("dV/dK partition (store)");
    let kv_base_reg = if gqa { "%rd_gqa_kvoff" } else { "%rd15" };
    let head_dim = config.head_dim;

    ptx.push_str("    // === Store persistent dK/dV registers to global memory ===\n");

    // dK global base: dk_ptr + (kv_elem_offset + kv_start * head_dim) * 4
    ptx.push_str("    mul.lo.u64 %rd20, %rd14, %rd10;  // kv_start * head_dim\n");
    ptx.push_str(&format!("    add.u64 %rd20, {kv_base_reg}, %rd20;\n"));
    ptx.push_str("    shl.b64 %rd20, %rd20, 2;\n");
    ptx.push_str("    add.u64 %rd20, %rd5, %rd20;  // dk_global_base\n\n");

    // dV global base
    ptx.push_str("    mul.lo.u64 %rd21, %rd14, %rd10;\n");
    ptx.push_str(&format!("    add.u64 %rd21, {kv_base_reg}, %rd21;\n"));
    ptx.push_str("    shl.b64 %rd21, %rd21, 2;\n");
    ptx.push_str("    add.u64 %rd21, %rd6, %rd21;  // dv_global_base\n\n");

    // This warp's dV/dK m-tile and nt partition (single m-tile per warp).
    let shift = g_wnt.trailing_zeros();
    ptx.push_str(&format!(
        "    shr.u32 %bwd_mma_m_tile, %bwd_mma_wid, {shift};  // m-tile = wid / {g_wnt}\n"
    ));
    ptx.push_str(&format!(
        "    and.b32 %bwd_mma_wpart, %bwd_mma_wid, {};  // nt-part = wid % {g_wnt}\n",
        g_wnt - 1
    ));

    for (which, base_reg) in [("DK", "%rd20"), ("DV", "%rd21")] {
        let acc = if which == "DK" { "%bwd_dkp" } else { "%bwd_dvp" };
        emit_bwd_nt_arms(
            ptx,
            &format!("BWD_STORE_{which}_REGS"),
            n_tiles_hd,
            g_wnt,
            &mut |ptx, nts| {
                for nt in nts {
                    for r in 0..4 {
                        let row_add: usize = if r >= 2 { 8 } else { 0 };
                        let col_add: usize = r & 1;
                        // row = m_tile*16 + g (+8 for r>=2)
                        ptx.push_str(&format!(
                            "    mul.lo.u32 %bwd_mma_store_row, %bwd_mma_m_tile, {};\n",
                            MMA_M
                        ));
                        ptx.push_str(
                            "    add.u32 %bwd_mma_store_row, %bwd_mma_store_row, %bwd_mma_gid;\n",
                        );
                        if row_add > 0 {
                            ptx.push_str(&format!(
                                "    add.u32 %bwd_mma_store_row, %bwd_mma_store_row, {row_add};\n"
                            ));
                        }
                        // addr = base + (row*head_dim + nt*8 + 2t + (r&1)) * 4
                        ptx.push_str(
                            "    cvt.u64.u32 %bwd_mma_gaddr, %bwd_mma_store_row;\n",
                        );
                        ptx.push_str(&format!(
                            "    mul.lo.u64 %bwd_mma_gaddr, %bwd_mma_gaddr, {head_dim};\n"
                        ));
                        ptx.push_str("    cvt.u64.u32 %rd35, %bwd_mma_tid2;\n");
                        ptx.push_str("    add.u64 %bwd_mma_gaddr, %bwd_mma_gaddr, %rd35;\n");
                        ptx.push_str(&format!(
                            "    add.u64 %bwd_mma_gaddr, %bwd_mma_gaddr, {};  // + nt*MMA_N + (r&1)\n",
                            nt * MMA_N + col_add
                        ));
                        ptx.push_str("    shl.b64 %bwd_mma_gaddr, %bwd_mma_gaddr, 2;\n");
                        ptx.push_str(&format!(
                            "    add.u64 %bwd_mma_gaddr, %bwd_mma_gaddr, {base_reg};\n"
                        ));
                        ptx.push_str(&format!(
                            "    st.global.f32 [%bwd_mma_gaddr], {acc}_{nt}_{r};\n"
                        ));
                    }
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── CshaExtras field tests ─────────────────────────────────────────

    #[test]
    fn cshaextras_save_activations_defaults_false() {
        let e = CshaExtras::default();
        assert!(!e.save_activations_for_backward);
    }

    #[test]
    fn cshaextras_save_activations_independent_of_fused_projections() {
        let mut e = CshaExtras::default();
        e.save_activations_for_backward = true;
        assert!(e.save_activations_for_backward);
        assert!(!e.fused_projections); // independent flags
    }

    // ── MMA tile validation tests ─────────────────────────────────────

    #[test]
    fn test_use_mma_path() {
        assert!(!use_mma_path(52)); // Kepler
        assert!(!use_mma_path(70)); // Volta (has wmma but not f16 mma.sync)
        assert!(use_mma_path(80)); // Ampere
        assert!(use_mma_path(89)); // Ada Lovelace
        assert!(use_mma_path(90)); // Hopper
    }

    // ── MMA PTX emission tests ─────────────────────────────────────

    #[test]
    fn test_mma_instruction_emission() {
        let mut ptx = String::new();
        let d = ["d0".into(), "d1".into(), "d2".into(), "d3".into()];
        let a = ["a0".into(), "a1".into(), "a2".into(), "a3".into()];
        let b = ["b0".into(), "b1".into()];
        let c = ["c0".into(), "c1".into(), "c2".into(), "c3".into()];
        crate::matmul_mma::emit_mma_instruction(&mut ptx, &d, &a, &b, &c);

        assert!(
            ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"),
            "must contain MMA instruction"
        );
        assert!(ptx.contains("{d0, d1, d2, d3}"), "D accumulator regs");
        assert!(ptx.contains("{a0, a1, a2, a3}"), "A fragment regs");
        assert!(ptx.contains("{b0, b1}"), "B fragment regs");
        assert!(ptx.contains("{c0, c1, c2, c3}"), "C accumulator regs");
    }

    // ── wgmma (Hopper sm_90) tests ──────────────────────────────────

    // ── mma.sync (Ampere sm_80) tests ─────────────────────────────────

    #[test]
    fn test_load_a_fragment_emission() {
        let mut ptx = String::new();
        let regs: [String; 4] = ["aq0".into(), "aq1".into(), "aq2".into(), "aq3".into()];
        crate::matmul_mma::emit_load_a_fragment_smem(&mut ptx, &regs, "shmem_q", 256);

        assert!(ptx.contains("Load A-fragment"), "comment present");
        assert!(ptx.contains("ld.shared.b32 %aq0"), "loads first register");
        assert!(ptx.contains("ld.shared.b32 %aq3"), "loads last register");
        // Should have 4 load instructions
        assert_eq!(ptx.matches("ld.shared.b32").count(), 4, "4 fragment loads");
    }

    #[test]
    fn test_load_b_fragment_emission() {
        let mut ptx = String::new();
        let regs: [String; 2] = ["bk0".into(), "bk1".into()];
        crate::matmul_mma::emit_load_b_fragment_smem(&mut ptx, &regs, "shmem_k", 128);

        assert!(ptx.contains("Load B-fragment"), "comment present");
        assert_eq!(ptx.matches("ld.shared.b32").count(), 2, "2 fragment loads");
    }

    // ── Existing tests ────────────────────────────────────────────────

    #[test]
    fn test_kernel_name_encoding() {
        let config = FlashAttentionConfig {
            block_q: 64,
            block_kv: 64,
            head_dim: 128,
            causal: true,
            paged: false,
            rope_q: false,
            rope_style: RopeStyle::HalfSplit,
            gqa_group_size: 1,
            tree_mask: false,
            num_sink_tokens: 0,
            gpu_sm: 80,
        segment_masked: false,
        csha: None,
        checkpoint: None,
        };
        assert_eq!(
            flash_attention_kernel_name(&config),
            "flash_attn_p0_r0_hs_g1_c1_t0_q64_kv64"
        );
    }

    // Cycle-10 Task 1: verify the sub-struct pattern keeps `checkpoint`
    // disabled by default so that classic kernels remain byte-identical
    // (per §5.3 v1 invariant inversion and T2 mitigation).
    #[test]
    fn flash_attention_config_default_checkpoint_is_none() {
        let config = FlashAttentionConfig {
            block_q: 64,
            block_kv: 64,
            head_dim: 128,
            causal: true,
            paged: false,
            rope_q: false,
            rope_style: RopeStyle::HalfSplit,
            gqa_group_size: 1,
            tree_mask: false,
            num_sink_tokens: 0,
            gpu_sm: 80,
            segment_masked: false,
            csha: None,
            checkpoint: None,
        };
        assert!(config.checkpoint.is_none());
        // Also verify the Some(..) constructor works and round-trips.
        let policied = FlashAttentionConfig {
            checkpoint: Some(CheckpointExtras {
                policy: CheckpointPolicy::Full,
                paged_kv_collision: false,
                #[cfg(any(test, feature = "test-helpers"))]
                r0_bypass: false,
            }),
            ..config.clone()
        };
        assert_eq!(
            policied.checkpoint.as_ref().map(|c| c.policy),
            Some(CheckpointPolicy::Full)
        );
    }

    #[test]
    fn test_kernel_name_full_variant() {
        let config = FlashAttentionConfig {
            block_q: 128,
            block_kv: 32,
            head_dim: 64,
            causal: true,
            paged: true,
            rope_q: true,
            rope_style: RopeStyle::Adjacent,
            gqa_group_size: 4,
            tree_mask: false,
            num_sink_tokens: 0,
            gpu_sm: 80,
        segment_masked: false,
        csha: None,
        checkpoint: None,
        };
        assert_eq!(
            flash_attention_kernel_name(&config),
            "flash_attn_p1_r1_adj_g4_c1_t0_q128_kv32"
        );
    }

    // ── Backward main kernel (Phase 2) tests ──────────────────────────

    fn bwd_config(causal: bool) -> FlashAttentionBackwardConfig {
        FlashAttentionBackwardConfig {
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            causal,
            gpu_sm: 80,
            segment_masked: false,
        }
    }

    #[test]
    fn test_bwd_main_kernel_name() {
        // The `_w4` suffix IS the launch contract (32*4 threads) — the
        // runtime parses it, so the name must carry it whenever the
        // multi-warp MMA emission is active (default-on for this config).
        let cfg = bwd_config(true);
        assert_eq!(
            flash_attention_bwd_main_kernel_name(&cfg),
            "flash_attn_bwd_main_c1_q64_kv64_w4"
        );
        let cfg2 = bwd_config(false);
        assert_eq!(
            flash_attention_bwd_main_kernel_name(&cfg2),
            "flash_attn_bwd_main_c0_q64_kv64_w4"
        );
        // The scalar path (no MMA => single warp) keeps the unsuffixed name.
        let mut cfg3 = bwd_config(true);
        cfg3.gpu_sm = 75;
        assert_eq!(
            flash_attention_bwd_main_kernel_name(&cfg3),
            "flash_attn_bwd_main_c1_q64_kv64"
        );
    }

    #[test]
    fn test_bwd_main_synthesize_noncausal() {
        let cfg = bwd_config(false);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();

        // Entry point
        assert!(
            ptx.contains("flash_attn_bwd_main_c0_q64_kv64"),
            "kernel name in entry"
        );
        // Parameters
        assert!(ptx.contains("param_dout"), "dout param");
        assert!(ptx.contains("param_dq"), "dq param");
        assert!(ptx.contains("param_dk"), "dk param");
        assert!(ptx.contains("param_dv"), "dv param");
        assert!(ptx.contains("param_lse"), "lse param");
        assert!(ptx.contains("param_scale"), "scale param");
        assert!(ptx.contains("param_seq_len"), "seq_len param");
        assert!(ptx.contains("param_head_dim"), "head_dim param");
    }

    #[test]
    fn test_bwd_main_has_atomic_dq() {
        let cfg = bwd_config(false);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        assert!(
            ptx.contains("atom.global.add.f32"),
            "dQ must use atomicAdd"
        );
    }

    #[test]
    fn test_bwd_main_has_regular_store_dk_dv() {
        // Multi-warp (default): dK/dV persist in registers and the store is
        // the per-warp fragment scatter (BWD_STORE_*_REGS); there is no SMEM
        // tile store and NO shared atomics anywhere in the body.
        let cfg = bwd_config(false);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        // (The BWD_STORE_*_REGS arm labels only appear when the dV/dK
        // partition has w_nt > 1; at 64/64 all four warps split by m-tile,
        // so probe the persistent registers themselves.)
        assert!(
            ptx.contains("st.global.f32 [%bwd_mma_gaddr], %bwd_dkp_"),
            "dK register-scatter store"
        );
        assert!(
            ptx.contains("st.global.f32 [%bwd_mma_gaddr], %bwd_dvp_"),
            "dV register-scatter store"
        );
        // dK/dV use regular st.global, not atomic
        assert!(
            ptx.contains("st.global.f32"),
            "dK/dV use regular global store"
        );
        // Instruction form only — the %f_discard declaration's comment also
        // says "atom.shared.add.f32".
        assert!(
            !ptx.contains("atom.shared.add.f32 %"),
            "multi-warp body must not use shared atomics (register accumulators)"
        );
        assert!(
            !ptx.contains("BWD_MAIN_ZERO_DK"),
            "multi-warp body must not zero SMEM dK/dV tiles"
        );
    }

    #[test]
    fn test_bwd_main_has_barriers() {
        let cfg = bwd_config(false);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        let barrier_count = ptx.matches("bar.sync 0").count();
        // At least 3: after KV load, after dK/dV zero init, after steps 3a-3g
        assert!(
            barrier_count >= 3,
            "need at least 3 bar.sync 0, got {}",
            barrier_count
        );
    }

    #[test]
    fn test_bwd_main_has_exp_via_ex2() {
        let cfg = bwd_config(false);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        assert!(ptx.contains("ex2.approx.f32"), "exp via ex2.approx");
        assert!(
            ptx.contains("0f3FB8AA3B") || ptx.contains("0x3FB8AA3B"),
            "log2(e) constant"
        );
    }

    #[test]
    fn test_bwd_main_causal_mask() {
        let cfg = bwd_config(true);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        // Causal: i_block starts at j_block
        assert!(
            ptx.contains("i_block = j_block (causal)"),
            "causal loop start"
        );
        // Causal mask check
        assert!(
            ptx.contains("global_i < global_j"),
            "causal mask predicate"
        );
        // Force P = 0
        assert!(
            ptx.contains("force P = 0 for masked"),
            "masked P zeroing"
        );
    }

    /// Asymmetric tiles must emit the tile-ratio-aware causal floor start, not the
    /// symmetric shortcut. `i_block = j_block` at `block_q != block_kv` starts the
    /// q-loop too late and silently drops dV/dK contributions (the asymmetric-causal
    /// wrong-dV bug) — this pins the floor(j*block_kv/block_q) emission on BOTH the
    /// scalar and MMA q-loops.
    #[test]
    fn test_bwd_main_causal_start_asymmetric_floors_tile_ratio() {
        for gpu_sm in [75u32, 80] {
            let cfg = FlashAttentionBackwardConfig {
                block_q: 32,
                block_kv: 16,
                head_dim: 128,
                causal: true,
                gpu_sm,
                segment_masked: false,
            };
            let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
            let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
            assert!(
                ptx.contains("causal floor start"),
                "sm{gpu_sm}: asymmetric causal must emit the floor start"
            );
            assert!(
                !ptx.contains("i_block = j_block (causal)"),
                "sm{gpu_sm}: asymmetric causal must NOT emit the symmetric shortcut"
            );
            // floor(j * 16 / 32): the emitted mul/div constants must be the tile sizes.
            assert!(
                ptx.contains("mul.lo.u64 %rd24, %rd13, 16") && ptx.contains("div.u64 %rd24, %rd24, 32"),
                "sm{gpu_sm}: floor start must compute j_block*block_kv/block_q"
            );
        }
    }

    #[test]
    fn test_bwd_main_noncausal_no_mask() {
        let cfg = bwd_config(false);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        // Non-causal: i_block starts at 0
        assert!(
            ptx.contains("i_block = 0 (non-causal)"),
            "non-causal loop start"
        );
        assert!(
            !ptx.contains("force P = 0 for masked"),
            "no causal mask in non-causal variant"
        );
    }

    #[test]
    fn test_bwd_main_shared_mem_size() {
        let cfg = bwd_config(false);
        let shmem = backward_shared_mem_bytes(&cfg);
        // `backward_shared_mem_bytes` is the authoritative layout size the runtime
        // passes as the DYNAMIC shared request (the runtime keeps its own matching
        // copy of this formula). For head_dim=64, pad=4, hd_padded=68:
        //   6*17408 (K,V,Q,dO,dK,dV) + 16384 (S) + 256 (D) + 256 (L) = 121344 bytes.
        // That exceeds the 48 KB static cap (and the 99 KB opt-in for hd>=64), so
        // Phase 2 declares a module-scope DYNAMIC `.extern .shared` window rather
        // than a fixed-size static array (a static array > 48 KB fails to launch
        // with CUDA_ERROR_INVALID_VALUE). See emit_flash_attention_bwd_main.
        assert!(shmem > 0, "shmem must be > 0");
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        assert!(
            ptx.contains(".extern .shared .align 16 .b8 shmem[]"),
            "Phase 2 must declare dynamic (module-scope) shared memory `.extern .shared ... shmem[]`"
        );
        assert!(
            !ptx.contains(&format!("shmem[{}]", shmem)),
            "Phase 2 must NOT declare a fixed-size static shared array (exceeds the static cap)"
        );
    }

    #[test]
    fn test_bwd_main_all_7_steps_present() {
        let cfg = bwd_config(true);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        assert!(ptx.contains("Step 3a"), "step 3a: S = Q.K * scale");
        assert!(ptx.contains("Step 3b"), "step 3b: P = exp(S - L)");
        assert!(ptx.contains("Step 3c"), "step 3c: dV += P^T @ dO");
        assert!(ptx.contains("Step 3d"), "step 3d: dP = dO @ V^T");
        assert!(ptx.contains("Step 3e"), "step 3e: dS = P * (dP - D)");
        assert!(ptx.contains("Step 3f"), "step 3f: dQ += dS @ K * scale");
        assert!(ptx.contains("Step 3g"), "step 3g: dK += dS^T @ Q * scale");
    }

    #[test]
    fn test_bwd_main_null_terminated() {
        let cfg = bwd_config(false);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        assert_eq!(
            *ptx2_bytes.last().unwrap(),
            0,
            "PTX must be null-terminated"
        );
    }

    #[test]
    fn test_bwd_main_mma_path_sm80() {
        let cfg = FlashAttentionBackwardConfig {
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            causal: false,
            gpu_sm: 80,
            segment_masked: false,
        };
        assert!(use_mma_path(cfg.gpu_sm), "sm_80 should use MMA path");
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();

        // MMA path indicators
        assert!(
            ptx.contains("MMA Step 3a"),
            "MMA Step 3a comment (S = Q@K^T)"
        );
        assert!(
            ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"),
            "MMA instruction present in backward kernel"
        );
        assert!(
            ptx.contains("cvt.rn.f16.f32"),
            "f32->f16 conversion for MMA fragments"
        );
        assert!(
            ptx.contains("%bwd_acc_s_"),
            "backward S accumulator registers"
        );
        assert!(
            ptx.contains("%bwd_aq_"),
            "backward A-fragment registers for Q"
        );
        assert!(
            ptx.contains("%bwd_bk_"),
            "backward B-fragment registers for K"
        );
        assert!(
            ptx.contains("BWD_MAIN_MMA_S_K_LOOP"),
            "MMA K-dimension loop label"
        );
        // MMA results stored to S_tile shmem
        assert!(
            ptx.contains("S_tile fully computed via MMA"),
            "S_tile store barrier comment"
        );
        // All 7 steps still present
        assert!(ptx.contains("Step 3a"), "step 3a");
        assert!(ptx.contains("Step 3b"), "step 3b");
        assert!(ptx.contains("Step 3c"), "step 3c");
        assert!(ptx.contains("Step 3d"), "step 3d");
        assert!(ptx.contains("Step 3e"), "step 3e");
        assert!(ptx.contains("Step 3f"), "step 3f");
        assert!(ptx.contains("Step 3g"), "step 3g");
        // MMA path should NOT contain the scalar S dot product loop
        assert!(
            !ptx.contains("BWD_MAIN_S_DOT:"),
            "scalar S dot loop should NOT be in MMA path"
        );
    }

    #[test]
    fn test_bwd_main_scalar_path_sm52() {
        let cfg = FlashAttentionBackwardConfig {
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            causal: false,
            gpu_sm: 52,
            segment_masked: false,
        };
        assert!(!use_mma_path(cfg.gpu_sm), "sm_52 should NOT use MMA path");
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();

        // Scalar path indicators
        assert!(
            ptx.contains("BWD_MAIN_S_DOT:"),
            "scalar S dot product loop"
        );
        assert!(
            ptx.contains("BWD_MAIN_DP_DOT:"),
            "scalar dP dot product loop"
        );
        // Should NOT contain MMA instructions
        assert!(
            !ptx.contains("mma.sync.aligned"),
            "no MMA instructions in scalar path"
        );
        assert!(
            !ptx.contains("%bwd_acc_s_"),
            "no MMA accumulator registers in scalar path"
        );
        // All 7 steps still present
        assert!(ptx.contains("Step 3a"), "step 3a");
        assert!(ptx.contains("Step 3b"), "step 3b");
        assert!(ptx.contains("Step 3c"), "step 3c");
        assert!(ptx.contains("Step 3d"), "step 3d");
        assert!(ptx.contains("Step 3e"), "step 3e");
        assert!(ptx.contains("Step 3f"), "step 3f");
        assert!(ptx.contains("Step 3g"), "step 3g");
    }

    #[test]
    fn test_bwd_main_mma_tile_count() {
        // Verify correct number of MMA instructions for block_kv=64, head_dim=64
        // 5 matmuls: S, dP (n_tiles_s=8 each), dV, dQ, dK (n_tiles_hd=8 each)
        // Total = 5 * 8 = 40 — per ENTRY. The non-segment module carries two
        // entries (plain + native-GQA), each with its own full MMA q-tile
        // loop, so count within each entry, not across the module.
        let cfg = bwd_config(false);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        let entries: Vec<&str> = ptx.split(".visible .entry").skip(1).collect();
        assert_eq!(entries.len(), 2, "plain + gqa entries expected");
        for entry in entries {
            let mma_count = entry.matches("mma.sync.aligned.m16n8k16").count();
            assert_eq!(
                mma_count, 40,
                "expected 40 MMA instructions per entry (5 matmuls * 8 n-tiles), got {}",
                mma_count
            );
        }
    }

    #[test]
    fn test_bwd_main_labels_unique_prefix() {
        let cfg = bwd_config(false);
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        // All labels should start with BWD_MAIN_
        for line in ptx.lines() {
            let trimmed = line.trim();
            if trimmed.ends_with(':') && !trimmed.starts_with("//") && !trimmed.starts_with('.') {
                assert!(
                    trimmed.starts_with("BWD_MAIN_"),
                    "label '{}' does not have BWD_MAIN_ prefix",
                    trimmed
                );
            }
        }
    }

    // ── Native-GQA grouped backward entry (P4) ─────────────────────────

    /// Split the two-entry Phase-2 module into (plain, gqa) entry bodies.
    fn split_bwd_entries(ptx: &str) -> (String, String) {
        let parts: Vec<&str> = ptx.split(".visible .entry").collect();
        assert_eq!(
            parts.len(),
            3,
            "non-segment Phase-2 module must contain exactly 2 entries"
        );
        (parts[1].to_string(), parts[2].to_string())
    }

    #[test]
    fn test_bwd_main_gqa_kernel_name() {
        // `_gqa` appends AFTER the `_w4` launch suffix, matching the
        // runtime's read-name-then-append-`_gqa` selection.
        let cfg = bwd_config(true);
        assert_eq!(
            flash_attention_bwd_main_gqa_kernel_name(&cfg),
            "flash_attn_bwd_main_c1_q64_kv64_w4_gqa"
        );
    }

    /// The non-segment module carries plain + `_gqa` entries; the grouped
    /// entry takes runtime head counts at the END of the param list (the
    /// runtime marshals 12 args for plain, 14 for gqa) and the plain entry's
    /// signature stays untouched.
    #[test]
    fn test_bwd_main_gqa_entry_present_with_head_count_params() {
        for causal in [false, true] {
            let cfg = bwd_config(causal);
            let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
            let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
            let (plain, gqa) = split_bwd_entries(ptx);
            assert!(
                plain.starts_with(&format!(" {} (", flash_attention_bwd_main_kernel_name(&cfg))),
                "first entry must be the plain kernel"
            );
            assert!(
                gqa.starts_with(&format!(
                    " {} (",
                    flash_attention_bwd_main_gqa_kernel_name(&cfg)
                )),
                "second entry must be the _gqa kernel"
            );
            assert!(
                !plain.contains("param_kv_heads") && !plain.contains("param_heads"),
                "plain entry must keep the 12-param signature"
            );
            assert!(
                gqa.contains("param_heads") && gqa.contains("param_kv_heads"),
                "gqa entry must take runtime head counts"
            );
        }
    }

    /// Segment-masked modules must NOT grow a grouped entry: the segment
    /// backward requires the forward-saved LSE, the fused forward declines
    /// GQA, so a `_segmask_gqa` kernel would be unreachable untested code —
    /// deferral-must-refuse says don't emit it.
    #[test]
    fn test_bwd_main_gqa_entry_absent_for_segmask() {
        let cfg = FlashAttentionBackwardConfig {
            segment_masked: true,
            ..bwd_config(true)
        };
        let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
        let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
        assert_eq!(
            ptx.matches(".visible .entry").count(),
            1,
            "segment-masked module must stay single-entry"
        );
        assert!(!ptx.contains("_gqa"), "no _gqa entry for segmask configs");
    }

    /// The grouped entry must index K/V and dK/dV by the kv-side offset
    /// (`%rd_gqa_kvoff`), wrap the q-tile loop in the group loop, and leave
    /// the plain entry's `%rd15`-based addressing byte-identical.
    #[test]
    fn test_bwd_main_gqa_kv_side_indexing_and_group_loop() {
        for gpu_sm in [52u32, 80] {
            let cfg = FlashAttentionBackwardConfig {
                gpu_sm,
                ..bwd_config(true)
            };
            let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
            let ptx = std::str::from_utf8(&ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
            let (plain, gqa) = split_bwd_entries(ptx);

            // Plain entry: no GQA registers/labels leak in.
            assert!(
                !plain.contains("%rd_gqa_") && !plain.contains("BWD_MAIN_GQA_GROUP"),
                "sm{gpu_sm}: plain entry must not reference GQA registers/labels"
            );

            // GQA entry: group loop present, K/V + dK/dV bases are kv-side.
            assert!(
                gqa.contains("BWD_MAIN_GQA_GROUP:") && gqa.contains("BWD_MAIN_GQA_GROUP_DONE:"),
                "sm{gpu_sm}: gqa entry must carry the group loop"
            );
            assert!(
                gqa.contains("add.u64 %rd18, %rd_gqa_kvoff, %rd18")
                    && gqa.contains("add.u64 %rd19, %rd_gqa_kvoff, %rd19"),
                "sm{gpu_sm}: K/V tile loads must use the kv-side base"
            );
            assert!(
                gqa.contains("add.u64 %rd20, %rd_gqa_kvoff, %rd20")
                    && gqa.contains("add.u64 %rd21, %rd_gqa_kvoff, %rd21"),
                "sm{gpu_sm}: dK/dV stores must use the kv-side base"
            );
            // Q-side rebase per group member (the loop body reads %rd15/%rd16).
            assert!(
                gqa.contains("add.u64 %rd15, %rd_gqa_qh0, %rd_gqa_gi"),
                "sm{gpu_sm}: group loop must rebase the q-head offsets"
            );
            // Consecutive-block head mapping (matches the CPU reference).
            assert!(
                gqa.contains("div.u64 %rd_gqa_g, %rd_gqa_h, %rd_gqa_kvh"),
                "sm{gpu_sm}: groups = heads / kv_heads"
            );
        }
    }

    /// ptxas assembly gate for the two-entry module: PTX labels are
    /// function-scoped, so both entries reuse the `BWD_MAIN_*` label set —
    /// this proves the assembler agrees (a duplicate-symbol error here would
    /// otherwise only surface as CUDA_ERROR_INVALID_PTX at launch). Skips
    /// when ptxas is not installed.
    #[test]
    fn test_bwd_main_gqa_module_assembles() {
        let ptxas = ["ptxas", "/opt/cuda/bin/ptxas", "/usr/local/cuda/bin/ptxas"]
            .iter()
            .find(|p| {
                std::process::Command::new(p)
                    .arg("--version")
                    .output()
                    .is_ok()
            })
            .copied();
        let Some(ptxas) = ptxas else {
            nsl_log::nsl_log!(WARN, "flash-attention", "ptxas not found; skipping assembly gate");
            return;
        };
        for gpu_sm in [52u32, 80] {
            for causal in [false, true] {
                let cfg = FlashAttentionBackwardConfig {
                    gpu_sm,
                    causal,
                    ..bwd_config(causal)
                };
                let (_, ptx2_bytes) = synthesize_flash_attention_backward_ptx(&cfg);
                let dir = std::env::temp_dir();
                let path = dir.join(format!("nsl_bwd_gqa_sm{gpu_sm}_c{causal}.ptx"));
                std::fs::write(&path, &ptx2_bytes[..ptx2_bytes.len() - 1]).unwrap();
                let arch = format!("sm_{}", gpu_sm.max(80));
                let out = std::process::Command::new(ptxas)
                    .args(["-arch", arch.as_str(), "-o", "/dev/null"])
                    .arg(&path)
                    .output()
                    .expect("ptxas spawn");
                assert!(
                    out.status.success(),
                    "ptxas rejected the two-entry module (sm{gpu_sm}, causal={causal}):\n{}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let _ = std::fs::remove_file(&path);
            }
        }
    }

    // ── CSHA A.2.2: RMSNorm prologue emission tests ──────────────────

    // ── CSHA A.2.3: matmul projection emission tests ─────────────────

    // ── CSHA A.4: active_heads guard emission tests ──────────────────

    // ── CSHA A.2.4: RoPE epilogue emission tests ────────────────────

    // ── FlashAttentionConfig::validate() tests ────────────────────────
}
