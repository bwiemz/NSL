//! Sprint 2 cycle-7 paper §4.3: defense-in-depth backward refusals for
//! attention sinks v1.
//!
//! Sprint 1b lifted the cycle-5 unconditional `num_sink_tokens > 0`
//! refusal for the narrow Tier A forward single-tile config. The
//! `attention_sinks_v1_eligible` predicate refuses
//! `csha.save_activations_for_backward = true` at the
//! `compiler/kernel.rs::attention_sink` decorator-extraction site —
//! the FORWARD front door.
//!
//! The cycle-5 `feedback_deferral_must_refuse` invariant says refusals
//! must be at EVERY entry point, not just the decorator, so the backward
//! entry point `flash_attention_v2::synthesize_backward_with_tier_b`
//! (reached by `synthesize_backward`) refuses too.
//!
//! Each test below constructs a `FlashAttentionConfig` with
//! `num_sink_tokens > 0` AND `csha.save_activations_for_backward = true`
//! (bypassing the kernel.rs front-door refusal) and asserts the
//! backward entry point refuses with a Sprint-2-naming message.
//!
//! Also pins the kernel.rs front-door cross-check (Task F): the
//! decorator-extraction site must refuse `save_activations_for_backward
//! = true` + `num_sink_tokens > 0` via the
//! `attention_sinks_v1_eligible` axis check, naming Sprint 2.

#![cfg(feature = "test-helpers")]

use nsl_codegen::flash_attention::{CshaExtras, FlashAttentionConfig, RopeStyle};
use nsl_codegen::flash_attention_v2::sinks::attention_sinks_v1_eligible;
use nsl_codegen::flash_attention_v2::{synthesize_backward, synthesize_backward_with_tier_b};

/// Build a config that bypasses the kernel.rs front-door refusal:
/// `num_sink_tokens > 0` AND `csha.save_activations_for_backward = true`.
/// This is the canonical "caller bypassed the front door" config — any
/// backward entry point reached with this config MUST refuse.
///
/// The base config is accepted without sinks (`zero_sinks_is_accepted`), so
/// the refusal is about sinks and nothing else.
fn sinks_enabled_bypass_cfg() -> FlashAttentionConfig {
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
        num_sink_tokens: 4,
        gpu_sm: 80,
        segment_masked: false,
        csha: Some(CshaExtras {
            level: 2,
            d_model: 32,
            active_heads: 1,
            save_activations_for_backward: true,
            ..CshaExtras::default()
        }),
        checkpoint: None,
    }
}

/// Same base config with `num_sink_tokens = 0` — the "sinks disabled
/// sentinel" path. Used to prove the refusal axis is sinks, not some
/// other regression on the base hybrid config.
fn zero_sinks_bypass_cfg() -> FlashAttentionConfig {
    FlashAttentionConfig {
        num_sink_tokens: 0,
        ..sinks_enabled_bypass_cfg()
    }
}

// -----------------------------------------------------------------
// Task B / C / E.1 — synthesize_backward_with_tier_b refusal
// -----------------------------------------------------------------

#[test]
fn synthesize_backward_with_tier_b_refuses_sinks_enabled() {
    let cfg = sinks_enabled_bypass_cfg();
    let err = synthesize_backward_with_tier_b(&cfg, None)
        .expect_err("must refuse sinks-enabled backward");
    assert!(
        err.contains("Sprint 2 cycle-7"),
        "refusal must name Sprint 2 cycle-7: '{err}'"
    );
    assert!(
        err.contains("v2") || err.contains("forward-only"),
        "refusal must cite v2 sprint or 'forward-only': '{err}'"
    );
}

/// `synthesize_backward` is a thin wrapper around
/// `synthesize_backward_with_tier_b(config, None)` — the refusal
/// propagates transitively.
#[test]
fn synthesize_backward_refuses_sinks_enabled_via_with_tier_b() {
    let cfg = sinks_enabled_bypass_cfg();
    let err = synthesize_backward(&cfg).expect_err("must refuse sinks-enabled backward");
    assert!(
        err.contains("Sprint 2 cycle-7"),
        "refusal must name Sprint 2 cycle-7: '{err}'"
    );
}

/// The same config without sinks synthesizes.
#[test]
fn zero_sinks_is_accepted() {
    synthesize_backward(&zero_sinks_bypass_cfg()).expect("the base config must synthesize");
}

// -----------------------------------------------------------------
// Task F — kernel.rs front-door cross-check
// -----------------------------------------------------------------

/// The decorator-extraction site at `compiler/kernel.rs::attention_sink`
/// calls `attention_sinks_v1_eligible` BEFORE any backward synthesis is
/// reached. That predicate's `save_activations_for_backward` axis must
/// refuse the combination `num_sink_tokens > 0` AND
/// `csha.save_activations_for_backward = true` — closing the gap that
/// Sprint 2's defense-in-depth then back-stops at the codegen layer.
///
/// This test pins the message contains both "save_activations_for_backward"
/// (the axis name) and "Sprint 2" (the future-sprint citation per
/// cycle-5 `feedback_deferral_must_refuse`).
#[test]
fn kernel_front_door_refuses_save_activations_with_sinks() {
    let cfg = sinks_enabled_bypass_cfg();
    let (eligible, why) = attention_sinks_v1_eligible(&cfg);
    assert!(!eligible, "front door must refuse save_activations + sinks");
    let msg = why.expect("blocking reason must be Some for ineligible");
    assert!(
        msg.contains("save_activations_for_backward"),
        "front door message must name the axis: '{msg}'"
    );
    assert!(
        msg.contains("Sprint 2"),
        "front door message must cite Sprint 2: '{msg}'"
    );
}

/// Cross-check: the front door accepts the SAME config at
/// `num_sink_tokens = 0` (sentinel short-circuit). Pins the axis exercise.
#[test]
fn kernel_front_door_accepts_save_activations_at_zero_sinks() {
    let cfg = zero_sinks_bypass_cfg();
    let (eligible, why) = attention_sinks_v1_eligible(&cfg);
    assert!(
        eligible,
        "zero-sinks sentinel must short-circuit even with save_activations_for_backward=true"
    );
    assert!(why.is_none());
}
