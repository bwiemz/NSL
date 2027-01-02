//! R7 refusal pin: `rope_q = true` + `@checkpoint` must be REFUSED.
//!
//! Path B (the kv-recompute backward) has a known GROSS numerical error at
//! multi-tile under `RopeStyle::Adjacent`, and `RopeStyle::HalfSplit` is not
//! implemented there at all — `emit_rope_k_epilogue` panics. Rather than emit
//! silently-wrong gradients for what is a perfectly ordinary training config
//! (RoPE + gradient checkpointing), `validate_checkpoint_eligibility` refuses
//! the composition outright.
//!
//! That refusal is load-bearing and invisible: nothing else fails if it is
//! removed. The four `csha_checkpoint_recompute_gpu` gates that used to cover
//! this ground now cannot run *because* of the refusal, so deleting it would
//! turn them from blocked into silently-wrong rather than into failures. This
//! file exists so the refusal itself has a gate.
//!
//! MEASURED 2026-07-26 (RTX 5070 Ti sm_120), R7 temporarily bypassed in a
//! local experiment, `t_recompute_hd64_s512_bq32` three-way oracle:
//!
//!     path A vs cpu_ref   dq 7.695e-3   dx 8.755e-2   (max|ref| ~4.4 / ~47)
//!     path B vs cpu_ref   dq 2.152e3    dx 1.485e4    max_rel up to 3.26e6
//!     path B vs path A    dq 2.152e3    dx 1.485e4
//!
//! Path B is 2-3 orders of magnitude LARGER than the reference values and
//! diverges from the working Path A by the same amount. Two other "gross
//! numerical error" claims in this subsystem turned out to be harness
//! artifacts with the `max_abs == max|ref|` (gpu==0) signature; this one is
//! not that, and is real. The refusal stays until Path B's math is fixed.
//!
//! Costs nothing to run: pure PTX synthesis, no device required.

// moved inner #![cfg(feature = "cuda")]

use nsl_codegen::flash_attention::{
    CheckpointExtras, CshaExtras, FlashAttentionConfig, RopeStyle,
};
use nsl_codegen::flash_attention_v2::synthesize_backward_with_tier_b;

fn cfg(rope_q: bool, checkpoint: bool, segment_masked: bool) -> FlashAttentionConfig {
    FlashAttentionConfig {
        block_q: 32,
        block_kv: 32,
        head_dim: 64,
        causal: true,
        paged: false,
        rope_q,
        rope_style: RopeStyle::Adjacent,
        gqa_group_size: 1,
        tree_mask: false,
        num_sink_tokens: 0,
        gpu_sm: 80,
        segment_masked,
        csha: Some({
            let mut e = CshaExtras::level1_with_fused_proj(1e-6);
            e.d_model = 64;
            e
        }),
        checkpoint: checkpoint.then(CheckpointExtras::full),
    }
}

#[test]
fn rope_q_with_checkpoint_adjacent_now_synthesizes() {
    // R7 NARROWED 2026-07-26. This test previously asserted a refusal. Path
    // B's Adjacent kv-recompute numerics were two %q_start-vs-%k_start
    // confusions (x_norm row base, and the cos/sin index in the K RoPE
    // epilogue); both are fixed and the three-way oracle is GREEN at hd=64
    // for S=32/512/2048. Keeping the old assertion would have pinned a
    // refusal that no longer has a reason to exist.
    synthesize_backward_with_tier_b(&cfg(true, true, false), None)
        .expect("rope_q + @checkpoint with RopeStyle::Adjacent must now synthesize");
}

#[test]
fn rope_q_with_checkpoint_halfsplit_now_synthesizes() {
    // Was refused, because emit_rope_k_epilogue asserted Adjacent-only.
    // Both the forward sweep and the backward emit_drope now select the
    // element pairing from config.rope_style, and the CPU oracle became
    // style-aware in the same change, so HalfSplit is compared against a
    // HalfSplit reference. Three-way oracle GREEN at hd=64, S=32 and S=512.
    let mut c = cfg(true, true, false);
    c.rope_style = RopeStyle::HalfSplit;
    synthesize_backward_with_tier_b(&c, None)
        .expect("rope_q + @checkpoint + HalfSplit must now synthesize");
}

#[test]
fn rope_q_with_checkpoint_and_segment_masking_at_hd64_refused_by_r14_envelope() {
    // SUPERSEDED 2026-07-26 — R7 is RETIRED, but this shape is STILL refused,
    // for a different and more honest reason. The distinction matters: a test
    // that merely checked "it refuses" would have kept passing through the
    // retirement while silently changing meaning.
    //
    // `cfg()` here is head_dim=64, which is OUTSIDE the GPU-measured envelope
    // (only head_dim=32 has a green three-way oracle), so R14 refuses it.
    //
    // An intermediate version of this test asserted the SMEM validator caught
    // it instead. That was true only because `cfg()` also has d_model=64
    // (127360 bytes vs the 101376 cap); at d_model=8 the same head_dim fits in
    // 91520 and would have sailed through. The budget correlated with the
    // envelope, it did not define it — which is exactly why R14 exists.
    let err = synthesize_backward_with_tier_b(&cfg(true, true, true), None)
        .expect_err("segment_masked + rope_q + @checkpoint at hd=64 must refuse");
    assert!(
        err.contains("GPU-validated only at head_dim"),
        "hd=64 packed checkpoint must be refused by R14's measured-envelope \
         gate; got: {err}"
    );
    assert!(
        !err.contains("deferred to v4"),
        "R7's deferral message must be gone — it was retired after the packed \
         path was fixed and GPU-validated; got: {err}"
    );
}

#[test]
fn rope_q_with_checkpoint_and_segment_masking_synthesizes_when_it_fits() {
    // ANTI-VACUITY for the test above: prove the hd=64 refusal is a BUDGET
    // limit, not a reinstated categorical refusal of the packed composition.
    // The same config at head_dim=32 fits (80256 <= 101376) and must
    // synthesize — this is the shape the GPU oracles in
    // `csha_checkpoint_recompute_gpu::t_segmask_recompute_hd32_s32_*` validate.
    let mut small = cfg(true, true, true);
    small.head_dim = 32;
    if let Some(e) = small.csha.as_mut() {
        e.d_model = 32;
    }
    synthesize_backward_with_tier_b(&small, None).unwrap_or_else(|e| {
        panic!(
            "segment_masked + rope_q + @checkpoint must synthesize at hd=32 \
             (it fits the SMEM cap and is GPU-validated): {e}"
        )
    });
}

#[test]
fn checkpoint_without_rope_q_still_synthesizes() {
    // ANTI-VACUITY: the refusal must be specific to rope_q. If this ever
    // starts failing, R7 has widened into refusing all of @checkpoint and the
    // two assertions above would still pass while covering nothing.
    synthesize_backward_with_tier_b(&cfg(false, true, false), None)
        .expect("@checkpoint without rope_q must still synthesize");
}

#[test]
fn rope_q_without_checkpoint_still_synthesizes() {
    // ANTI-VACUITY, other axis: rope_q alone is fine — it is only the
    // composition with @checkpoint that is unsound today.
    synthesize_backward_with_tier_b(&cfg(true, false, false), None)
        .expect("rope_q without @checkpoint must still synthesize");
}
