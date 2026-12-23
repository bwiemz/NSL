//! Milestone A: the decorator namespace, closed.
//!
//! Before this module, `Decorator { name: Vec<Symbol> }` was an open string
//! namespace: `@totally_not_a_real_feature(alpha = 1)` above a train block
//! passed `nsl check` and built a byte-identical binary. Argument KEYS were
//! validated per-name (`@cpdt(mdoe = off)` errored), but the NAME itself was
//! not — a typo'd decorator name was the one misspelling the compiler never
//! caught. The only closed positions were inside `datatype` blocks and
//! `serve` blocks, both enforced by the parser before a `Decorator` node
//! exists; this registry closes everything else.
//!
//! # What a row claims
//!
//! Membership, not behaviour: "this name is part of the NSL surface, and
//! HERE is the component that reads it". The activation contract (owner +
//! witness) lives in `nsl_codegen::activation`; the drift gate in
//! `crates/nsl-semantic/tests/decorator_namespace_gate.rs` checks the
//! `read_by` breadcrumb still holds, so a consumer that moves or dies takes
//! this table with it (item-21 lesson: anchor names to CODE, and gate in the
//! direction tree -> registry).
//!
//! # The unimplemented list
//!
//! Names the DOCUMENTATION advertises with no implementation anywhere in the
//! tree get a per-name typed refusal instead of the generic unknown-name
//! error — "@tie_weights is not implemented" is actionable; "unknown
//! decorator @tie_weights" reads like a typo accusation for a name the spec
//! itself uses (deferral-must-refuse: the refusal names what was requested,
//! why it cannot be honoured, and what to do instead).

/// One name in the closed namespace and the code that reads it.
#[derive(Debug, Clone, Copy)]
pub struct KnownDecorator {
    /// The name as written after `@`, single segment.
    pub name: &'static str,
    /// Repo-relative breadcrumb of the primary consumer (validator or
    /// codegen reader). Gated: the file must still mention the name.
    pub read_by: &'static str,
}

const fn k(name: &'static str, read_by: &'static str) -> KnownDecorator {
    KnownDecorator { name, read_by }
}

/// Every decorator name the toolchain reads anywhere, with the file that
/// reads it. Names the parser consumes before a `Decorator` node exists (`pack`, `unpack` in datatype blocks; `endpoint`
/// in serve blocks) are absent: their namespaces are closed at the parse
/// sites. So is `layout`, which nothing ever dispatched and which is refused
/// (see UNIMPLEMENTED_DECORATORS).
pub static KNOWN_DECORATORS: &[KnownDecorator] = &[
    // --- validated in nsl-semantic/src/checker/stmt.rs ---
    k("adapter", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("attention_sink", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("autotune", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("cep_prune", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("cep_search", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("cfie", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("checkpoint", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("cpdt", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("csha", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("deterministic", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("fase", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("flash_attention", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("freeze", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("fuse", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("fused_kl_ce", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("fused_lm_ce", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("gqa", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("inspect", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("pca", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("pure", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("test", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("vmap", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("wrga", "crates/nsl-semantic/src/checker/stmt.rs"),
    k("quantize", "crates/nsl-semantic/src/checker/stmt.rs"),
    // --- validated in nsl-semantic/src/checker/model.rs ---
    k("context_parallel", "crates/nsl-semantic/src/checker/model.rs"),
    k("fp8_compute", "crates/nsl-semantic/src/checker/model.rs"),
    k("moe", "crates/nsl-semantic/src/checker/model.rs"),
    k("pipeline", "crates/nsl-semantic/src/checker/model.rs"),
    k("speculative", "crates/nsl-semantic/src/checker/model.rs"),
    // --- validated elsewhere in nsl-semantic ---
    k("export", "crates/nsl-semantic/src/export.rs"),
    // --- read only by nsl-codegen ---
    k("no_grad", "crates/nsl-codegen/src/compiler/declaration.rs"),
    k("param_role", "crates/nsl-codegen/src/compiler/collection.rs"),
    k("search", "crates/nsl-codegen/src/cep_extract.rs"),
];

/// Documentation-advertised names with NO implementation anywhere in the
/// tree. Each gets a typed refusal that says so — being told a documented
/// name is "unknown" reads like a typo accusation; being told it is
/// unimplemented is actionable. Names whose subsystem was removed in the
/// Phase 0.6 scope freeze are here too: the refusal names the attic tag, and
/// unlike an unknown name it stays an error under
/// `--allow-unknown-decorators`, so a removed feature cannot be silently
/// ignored.
pub static UNIMPLEMENTED_DECORATORS: &[(&str, &str)] = &[
    (
        // Was validated in checker/stmt.rs and then dropped: the validator's
        // result was discarded, so `@wggo(mode=full)` on a train block
        // produced no plan and changed nothing, while the activation report
        // counted the request as witnessed.
        "wggo",
        "@wggo has no effect in this toolchain version: whole-graph \
         optimization is selected with the `--wggo <full|greedy|off>` flag, \
         and nothing reads the decorator; remove it and pass the flag",
    ),
    (
        "tie_weights",
        "@tie_weights is documented (spec/04-model-definition, wiki) but has no \
         implementation in this toolchain version; share weights by assigning \
         the same tensor to both fields, or remove the decorator",
    ),
    (
        "custom_vjp",
        "@custom_vjp appears in the spec's annotation grammar \
         (spec/03-automatic-differentiation) but is not implemented; remove the \
         decorator",
    ),
    (
        "broadcast",
        "@broadcast is documentation prose (spec/02-tensor-type-system), not an \
         implemented decorator; broadcasting is inferred from shapes",
    ),
    (
        "mac_array",
        "@mac_array is a documented hardware intrinsic \
         (spec/09-hardware-abstraction) with no implementation; remove the \
         decorator",
    ),
    (
        "unchecked",
        "@unchecked is documentation prose (spec/02-tensor-type-system), not an \
         implemented decorator",
    ),
    (
        "torch",
        "@torch is documentation prose (spec/11-interoperability), not an \
         implemented decorator",
    ),
    (
        // Validated by the checker and threaded into the kernel config, but
        // every launch site passes null cos/sin tables (expr/advanced.rs
        // WIRE-HERE, wengert_lower.rs), and the non-CSHA kernel it selects
        // rotates Q only and has no null guard. Refused rather than left to
        // read from address ~0 on the first launch.
        "rope",
        "@rope asks @flash_attention for in-kernel RoPE, which was never wired: \
         no launch passes the kernel its cos/sin tables, and that kernel \
         rotates Q only. Apply RoPE to Q and K before the attention call (as \
         nsl.nn.gqa does) and remove the decorator",
    ),
    (
        // Its validator accepted `method = ...` and refused `scheme = ...`;
        // codegen read only `scheme`. So every spelling the checker let
        // through reached the KV cache as "no compression", and the cache
        // never had a compressed store in any case: the scheme was recorded
        // on the manager and read by nothing.
        "kv_compress",
        "@kv_compress is not implemented: the paged KV cache has no compressed \
         storage, and the decorator's arguments were validated and then \
         dropped, so the cache stayed uncompressed whatever it said. Remove \
         the decorator",
    ),
    (
        // Validated (`pattern = "2:4" | "block"`), then read by nothing: the
        // decorated weight stayed dense and its matmul was the dense one.
        "sparse",
        "@sparse is not implemented: no pruning, mask or sparse kernel is \
         generated for the decorated weight, which stayed fully dense with \
         no message. Remove the decorator",
    ),
    (
        // `extract_fp4_compute_decorator` existed in nsl-codegen and nothing
        // called it, so the decorator was accepted and the function ran in
        // full precision.
        "fp4_compute",
        "@fp4_compute is not implemented: no code generation path reads it, \
         so the decorated function ran exactly as if it were absent. Remove \
         the decorator (for FP8 compute use @fp8_compute)",
    ),
    // ---- accepted, sometimes validated, and read by nothing ----------
    (
        "fuse_graph",
        "@fuse_graph had no effect: nothing read it, and fusion does not \
         depend on it. Remove the decorator; to require that a function \
         fuses, put @fuse on it",
    ),
    (
        "no_fuse",
        "@no_fuse had no effect: nothing read it, so the binding it marked \
         was fused like any other. Remove the decorator",
    ),
    (
        "no_trace",
        "@no_trace had no effect: no generated code turns tracing off. Remove \
         the decorator",
    ),
    (
        "trace_breakpoint",
        "@trace_breakpoint had no effect: no trace stopped at the function it \
         marked. Remove the decorator",
    ),
    (
        "shape_assert",
        "@shape_assert had no effect: its constraint was never checked, true \
         or false. Remove the decorator, or write the shape in the tensor's \
         type, which is checked",
    ),
    (
        "perf_budget",
        "@perf_budget had no effect: its arguments were checked and no cost \
         was ever compared with them. Remove the decorator; \
         `nsl check --perf` prints the cost estimate",
    ),
    (
        "target",
        "@target had no effect: nothing read it, and cuda is the only GPU \
         target. Remove the decorator; `nsl build --target` picks the target",
    ),
    (
        "shared",
        "@shared had no effect: the ownership check treated the tensor it \
         marked like any other. Remove the decorator",
    ),
    (
        "shard",
        "@shard had no effect: the layer it marked was never split across \
         devices. Remove the decorator",
    ),
    (
        "grammar",
        "@grammar had no effect: nothing constrained the output of the \
         function it marked. Remove the decorator",
    ),
    (
        "multimodal",
        "@multimodal had no effect: nothing read it. Remove the decorator",
    ),
    // ---- removed with general sparse tensors (2026-11) ---------------
    (
        // Its validator (sparse_layout.rs) had unit tests and no dispatch:
        // no checker arm ever called it, so the decorator was refused as
        // inert. The validator went to the attic with the sparse type.
        "layout",
        "@layout was removed with general sparse tensors (M50): its validator \
         was never dispatched, so the decorator had no effect; the code is \
         preserved at tag `attic/sparse-tensors-2026-11`. Remove the decorator",
    ),
    // ---- validated, then read by nothing (removed 2026-12) -----------
    (
        "grammar",
        "@grammar is not implemented: its arguments were validated and then \
         dropped, and generation was never constrained by the grammar. Remove \
         the decorator",
    ),
    (
        "medusa",
        "@medusa is not implemented: no Medusa head is built or trained, and \
         the decorator's arguments were validated and then dropped. For \
         speculative decoding use a draft model in the serve block's \
         `speculative:` section. Remove the decorator",
    ),
    (
        "multimodal",
        "@multimodal is not implemented: its arguments were validated and \
         then dropped, and no image or audio encoder was generated. Remove \
         the decorator",
    ),
    // ---- accepted, then ignored by the kernel that runs (2026-12) -----
    (
        "tree_mask",
        "@tree_mask is not implemented: the attention kernel that is emitted \
         has no ancestor check, so the decorator renamed the kernel and \
         every token still attended across branches. Remove the decorator",
    ),
    (
        "paged_kv",
        "@paged_kv is not implemented: the attention kernel that is emitted \
         reads contiguous keys and values, and on a model the decorator \
         allocated a cache that nothing used. Call the `kv_cache_*` \
         functions to manage a paged cache directly. Remove the decorator",
    ),
    // ---- removed with the calibration harness (2026-12) --------------
    (
        // It named the attention projections whose gradients the calibration
        // harness would sample, and no command ran the harness.
        "wggo_target",
        "@wggo_target was removed with the calibration harness: it marked the \
         attention layers whose gradients that harness would sample, and no \
         `nsl` command ever ran it, so the decorator had no effect. Head \
         importance comes from the weights file given to `--wggo-weights`. \
         Remove the decorator",
    ),
    // ---- removed in the Phase 0.6 scope freeze -----------------------
    (
        "zk_proof",
        "@zk_proof was removed with the ZK circuit subsystem (M55) in the \
         Phase 0.6 scope freeze; the code is preserved at tag \
         `attic/scope-freeze-2026-10`. Remove the decorator",
    ),
    (
        "zk_lookup",
        "@zk_lookup was removed with the ZK circuit subsystem (M55) in the \
         Phase 0.6 scope freeze; the code is preserved at tag \
         `attic/scope-freeze-2026-10`. Remove the decorator",
    ),
    (
        "real_time",
        "@real_time was removed with WCET analysis (M53) in the Phase 0.6 \
         scope freeze; the code is preserved at tag \
         `attic/scope-freeze-2026-10`. Remove the decorator",
    ),
    (
        "wcet_budget",
        "@wcet_budget was removed with WCET analysis (M53) in the Phase 0.6 \
         scope freeze; the code is preserved at tag \
         `attic/scope-freeze-2026-10`. Remove the decorator",
    ),
    (
        "pipeline_agent",
        "@pipeline_agent was removed with the agents subsystem (M56) in the \
         Phase 0.6 scope freeze; the code is preserved at tag \
         `attic/scope-freeze-2026-10`. Remove the decorator",
    ),
    (
        "auto_device_transfer",
        "@auto_device_transfer was removed with the agents subsystem (M56) \
         in the Phase 0.6 scope freeze; the code is preserved at tag \
         `attic/scope-freeze-2026-10`. Remove the decorator",
    ),
];

/// Is `name` in the closed namespace?
pub fn find(name: &str) -> Option<&'static KnownDecorator> {
    KNOWN_DECORATORS.iter().find(|d| d.name == name)
}

/// The refusal message for a documented-but-unimplemented name, if any.
pub fn unimplemented_refusal(name: &str) -> Option<&'static str> {
    UNIMPLEMENTED_DECORATORS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, msg)| *msg)
}

/// Nearest known name within edit distance 2, for did-you-mean. Prefers the
/// smallest distance; ties resolve to the first in registry order so the
/// suggestion is deterministic.
pub fn suggest(name: &str) -> Option<&'static str> {
    let mut best: Option<(usize, &'static str)> = None;
    // Unimplemented names participate too: a typo of @tie_weights should
    // point at @tie_weights, whose typed refusal is the actionable message
    // — the bare unknown-name error is a dead end for a name the spec uses.
    let candidates = KNOWN_DECORATORS
        .iter()
        .map(|d| d.name)
        .chain(UNIMPLEMENTED_DECORATORS.iter().map(|(n, _)| *n));
    for cand in candidates {
        let dist = edit_distance(name, cand);
        if dist <= 2 && best.is_none_or(|(b, _)| dist < b) {
            best = Some((dist, cand));
        }
    }
    best.map(|(_, n)| n)
}

/// Plain Levenshtein, small inputs only (decorator names are short; the
/// registry is a few dozen entries — no need for anything cleverer).
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let sub = prev[j - 1] + usize::from(a[i - 1] != b[j - 1]);
            cur[j] = sub.min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_names_resolve_and_ghosts_do_not() {
        assert!(find("cpdt").is_some());
        assert!(find("fase").is_some());
        assert!(find("tie_weights").is_none(), "ghosts are not KNOWN");
        assert!(unimplemented_refusal("tie_weights").is_some());
        assert!(unimplemented_refusal("cpdt").is_none());
    }

    #[test]
    fn rope_is_refused_because_no_launch_supplies_its_tables() {
        assert!(find("rope").is_none(), "@rope is no longer a known decorator");
        let msg = unimplemented_refusal("rope").expect("@rope must get a typed refusal");
        assert!(msg.contains("never wired"), "{msg}");
        assert!(msg.contains("nsl.nn.gqa"), "{msg}");
    }

    /// Decorators that were accepted, some validated, and then read by
    /// nothing. Each now says so.
    #[test]
    fn accepted_and_ignored_decorators_are_refused() {
        for name in [
            "fuse_graph",
            "no_fuse",
            "no_trace",
            "trace_breakpoint",
            "shape_assert",
            "perf_budget",
            "target",
            "shared",
            "shard",
            "grammar",
            "multimodal",
        ] {
            assert!(find(name).is_none(), "@{name} must not be a known decorator");
            let msg = unimplemented_refusal(name).unwrap_or_else(|| panic!("@{name} must get a typed refusal"));
            assert!(msg.contains(&format!("@{name} had no effect")) && msg.contains("Remove the decorator"), "{msg}");
        }
        for (name, needle) in [
            ("kv_compress", "no compressed"),
            ("sparse", "stayed fully dense"),
            ("fp4_compute", "no code generation path reads it"),
        ] {
            assert!(find(name).is_none(), "@{name} must not be a known decorator");
            let msg = unimplemented_refusal(name).unwrap_or_else(|| panic!("@{name} must get a typed refusal"));
            assert!(msg.contains("is not implemented") && msg.contains(needle), "{msg}");
        }
    }

    #[test]
    fn layout_refuses_with_the_sparse_attic_tag() {
        assert!(find("layout").is_none());
        let msg = unimplemented_refusal("layout").expect("@layout must get a typed refusal");
        assert!(msg.contains("general sparse tensors") && msg.contains("attic/sparse-tensors-2026-11"), "{msg}");
    }

    #[test]
    fn removed_names_refuse_with_the_attic_tag() {
        for name in [
            "zk_proof",
            "zk_lookup",
            "real_time",
            "wcet_budget",
            "pipeline_agent",
            "auto_device_transfer",
        ] {
            assert!(find(name).is_none(), "@{name} was removed");
            let msg = unimplemented_refusal(name)
                .unwrap_or_else(|| panic!("@{name} must get a typed refusal"));
            assert!(msg.contains("attic/scope-freeze-2026-10"), "{msg}");
        }
    }

    #[test]
    fn suggestion_catches_the_typo_class_that_motivated_the_close() {
        assert_eq!(suggest("cpdtt"), Some("cpdt"));
        assert_eq!(suggest("flash_atention"), Some("flash_attention"));
        assert_eq!(suggest("totally_not_a_real_feature"), None);
    }

    #[test]
    fn the_registry_has_no_duplicate_names() {
        let mut seen = std::collections::HashSet::new();
        for d in KNOWN_DECORATORS {
            assert!(seen.insert(d.name), "duplicate registry row: {}", d.name);
        }
        for (n, _) in UNIMPLEMENTED_DECORATORS {
            assert!(
                find(n).is_none(),
                "{n} cannot be both known and unimplemented"
            );
        }
    }
}
