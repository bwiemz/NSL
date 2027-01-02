//! M51: Effect system — tracks IO, Random, Mutation, Communication through the type system.
//!
//! Pipeline: Phase 1 (local inference) → Phase 2 (call graph propagation) → Phase 3 (assertion validation)

use std::collections::{HashMap, HashSet};
use nsl_errors::{Diagnostic, FileId};

// ---------------------------------------------------------------------------
// CheckpointPolicy — cycle-10 §5.3 paper checkpointing-aware backward policy
// ---------------------------------------------------------------------------
//
// Mirrors `nsl_codegen::flash_attention::CheckpointPolicy` deliberately:
// the semantic layer must NOT depend on nsl-codegen (would invert the
// crate-dependency direction). The codegen-side reads this semantic
// effect record via `EffectChecker::checkpoint_policies()` and translates.
//
// v1 ships a single variant (`Full`) per cycle-10 Refuter 3 invariant
// inversion: `SelectivePostnorm` and `Custom` are reserved for v2/v3 and
// are refused at the kwarg parser. `policy="selective"` is refused there
// too: the selective recompute policy of block checkpointing belongs to a
// train block and is chosen with `--checkpoint-selective`. See
// `docs/superpowers/specs/2026-06-24-csha-checkpointing-aware-backward-design.md`.

/// Paper §5.3 checkpointing-aware backward policy (semantic-layer copy).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CheckpointPolicy {
    /// Full prologue recompute during backward (the cycle-10 CSHA
    /// attention-prologue machinery).
    Full,
}

// ---------------------------------------------------------------------------
// EffectSet — bitset of computational effects
// ---------------------------------------------------------------------------

/// Set of effects a function may perform. Bitset for efficient composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct EffectSet(pub u16);

impl EffectSet {
    pub const PURE: EffectSet = EffectSet(0);
    pub const IO: EffectSet = EffectSet(1 << 0);
    pub const FS: EffectSet = EffectSet(1 << 1);
    pub const RANDOM: EffectSet = EffectSet(1 << 2);
    pub const MUTATION: EffectSet = EffectSet(1 << 3);
    pub const GPU: EffectSet = EffectSet(1 << 4);
    pub const GRAD: EffectSet = EffectSet(1 << 5);
    pub const COMMUNICATION: EffectSet = EffectSet(1 << 6);
    pub const COMM: EffectSet = Self::COMMUNICATION;

    /// Union of two effect sets (caller inherits callee's effects).
    pub fn union(self, other: EffectSet) -> EffectSet {
        EffectSet(self.0 | other.0)
    }

    /// Subtract effects handled locally (e.g. via `provide { ... }:`).
    pub fn without(self, handled: EffectSet) -> EffectSet {
        EffectSet(self.0 & !handled.0)
    }

    /// Parse a canonical or legacy effect name from `needs { ... }` / `provide { ... }`.
    pub fn parse(name: &str) -> Option<EffectSet> {
        match name {
            "Io" | "IO" | "io" => Some(Self::IO),
            "Fs" | "FS" | "fs" => Some(Self::FS),
            "Random" | "random" => Some(Self::RANDOM),
            "Mutation" | "mutation" => Some(Self::MUTATION),
            "Gpu" | "GPU" | "gpu" => Some(Self::GPU),
            "Grad" | "grad" => Some(Self::GRAD),
            "Comm" | "Communication" | "comm" | "communication" => Some(Self::COMMUNICATION),
            "Pure" | "pure" => Some(Self::PURE),
            _ => None,
        }
    }

    /// Check if this set contains a specific effect.
    pub fn contains(self, effect: EffectSet) -> bool {
        (self.0 & effect.0) == effect.0
    }

    /// Check if this set is pure (no effects).
    pub fn is_pure(self) -> bool {
        self.0 == 0
    }

    /// Canonical NSL source names for `needs { ... }` clauses.
    pub fn canonical_names(self) -> Vec<&'static str> {
        let mut parts = Vec::new();
        if self.contains(Self::IO) { parts.push("Io"); }
        if self.contains(Self::FS) { parts.push("Fs"); }
        if self.contains(Self::RANDOM) { parts.push("Random"); }
        if self.contains(Self::MUTATION) { parts.push("Mutation"); }
        if self.contains(Self::GPU) { parts.push("Gpu"); }
        if self.contains(Self::GRAD) { parts.push("Grad"); }
        if self.contains(Self::COMMUNICATION) { parts.push("Comm"); }
        parts
    }

    /// Human-readable effect list.
    pub fn display(&self) -> String {
        if self.is_pure() { return "Pure".to_string(); }
        let mut parts = Vec::new();
        if self.contains(Self::IO) { parts.push("IO"); }
        if self.contains(Self::FS) { parts.push("Fs"); }
        if self.contains(Self::RANDOM) { parts.push("Random"); }
        if self.contains(Self::MUTATION) { parts.push("Mutation"); }
        if self.contains(Self::GPU) { parts.push("Gpu"); }
        if self.contains(Self::GRAD) { parts.push("Grad"); }
        if self.contains(Self::COMMUNICATION) { parts.push("Communication"); }
        parts.join(" + ")
    }

    /// Check if this set is deterministic (no Random effect).
    pub fn is_deterministic(self) -> bool {
        !self.contains(Self::RANDOM)
    }
}

impl std::ops::BitOr for EffectSet {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self { self.union(rhs) }
}

impl std::ops::BitOrAssign for EffectSet {
    fn bitor_assign(&mut self, rhs: Self) { self.0 |= rhs.0; }
}

// ---------------------------------------------------------------------------
// Built-in effect classification
// ---------------------------------------------------------------------------

/// Classify a known function/builtin by its effects.
pub fn classify_builtin_effects(name: &str) -> EffectSet {
    match name {
        // IO effects
        "print" | "println" | "eprint" | "eprintln"
        | "read_line"
        | "nsl_trace_record_op" | "nsl_trace_flush"
        => EffectSet::IO,

        // Filesystem + in-place model mutation
        "model_load"
        | "nsl_model_load" | "nsl_model_load_named"
        | "nsl_model_load_with_adapters"
        => EffectSet::FS | EffectSet::MUTATION,

        // Filesystem effects
        "read_file" | "write_file" | "open" | "close"
        | "model_save" | "nsl_model_save"
        | "load_safetensors" | "save_safetensors"
        | "load_mmap" | "load_jsonl" | "load_csv" | "load_csv_tensor"
        | "from_hf" | "to_onnx"
        | "nsl_weights_bind" | "nsl_weights_load_field"
        => EffectSet::FS,

        // Random effects
        "rand" | "randn" | "random" | "random_normal" | "random_uniform"
        | "dropout" | "bernoulli" | "randint" | "randperm" | "multinomial"
        => EffectSet::RANDOM,

        // Mutation effects
        "nsl_tensor_add_inplace" | "nsl_tensor_zero_inplace"
        | "nsl_tensor_copy_data" | "nsl_grad_zero"
        => EffectSet::MUTATION,

        // GPU effects
        "gpu_peak_bytes" | "gpu_alloc_count" | "gpu_surface_peak_bytes"
        | "gpu_surface_at_peak_bytes" | "gpu_reset_mem_stats"
        | "nsl_cuda_sync" | "cuda_sync"
        => EffectSet::GPU,

        // Communication effects
        "nsl_tp_all_reduce_sum" | "nsl_tp_all_gather" | "nsl_tp_broadcast"
        | "nsl_tp_barrier" | "nsl_pipeline_send" | "nsl_pipeline_recv"
        | "nsl_pipeline_send_grad" | "nsl_pipeline_recv_grad"
        | "nccl_all_reduce" | "nccl_all_gather" | "nccl_broadcast"
        => EffectSet::COMMUNICATION,

        // Known pure operations (tensor math, reductions, activations, creation)
        "relu" | "gelu" | "silu" | "sigmoid" | "tanh" | "softmax" | "log_softmax"
        | "exp" | "log" | "sqrt" | "sin" | "cos" | "abs" | "sign" | "clamp" | "tensor_sin" | "tensor_cos" | "rotate_half" | "rope"
        | "cast_like" | "half_to_f32"
        | "matmul" | "nsl_tensor_matmul" | "nsl_tensor_add" | "nsl_tensor_sub"
        | "nsl_tensor_mul" | "nsl_tensor_div" | "nsl_tensor_neg"
        | "sum" | "mean" | "max" | "min" | "argmax"
        | "nsl_tensor_sum" | "nsl_tensor_mean" | "nsl_tensor_reduce_max"
        | "reshape" | "transpose" | "unsqueeze" | "squeeze" | "cat" | "stack" | "slice" | "contiguous"
        | "tensor_slice" | "tensor_cat" | "causal_mask" | "scaled_dot_product_attention"
        | "select" | "expand" | "cumsum" | "argmin"
        | "zeros" | "ones" | "full" | "arange" | "empty" | "floor" | "ceil" | "round"
        | "zeros_like" | "ones_like" | "full_like" | "one_hot" | "eye" | "linspace" | "tensor"
        | "topk" | "bias_add" | "gather" | "lt_scalar"
        | "len" | "range" | "clock" | "int" | "float" | "str" | "bool" | "list" | "dict" | "tuple"
        | "assert" | "assert_eq" | "assert_close"
        | "DataLoader" | "TensorLoader"
        | "Error" | "IoError" | "ShapeMismatch" | "ParseError" | "KeyError"
        | "ValueError" | "RuntimeError" | "GradError" | "DeviceError"
        | "nsl_tensor_zeros" | "nsl_tensor_ones" | "nsl_tensor_full"
        | "nsl_tensor_reshape" | "nsl_tensor_transpose" | "nsl_tensor_clone"
        | "cross_entropy" | "mse_loss" | "l1_loss" | "bce_loss"
        | "layernorm" | "rmsnorm" | "embedding_lookup"
        | "nsl_tensor_softmax" | "nsl_tensor_gather"
        => EffectSet::PURE,

        // Unknown/unclassified: conservatively assume MUTATION only.
        // Most unrecognized builtins are tensor ops that mutate state but
        // don't perform IO, randomness, or communication. Using all 4 effects
        // caused false positives for @pure functions calling user-defined
        // functions not yet in the known list.
        _ => EffectSet::MUTATION,
    }
}

// ---------------------------------------------------------------------------
// EffectChecker
// ---------------------------------------------------------------------------

/// Semantic pass that infers and validates function effects.
pub struct EffectChecker {
    /// Inferred effect set for each function.
    fn_effects: HashMap<String, EffectSet>,

    /// Effect sets for imported functions and model methods (`fn_name` or `Model.method`).
    imported_effects: HashMap<String, EffectSet>,

    /// Call graph: caller → list of (callee, effects masked by `provide` at call site).
    call_graph: HashMap<String, Vec<(String, EffectSet)>>,

    /// Functions with explicit `needs { ... }` declarations and their span.
    declared_needs: HashMap<String, (EffectSet, nsl_errors::Span)>,

    /// Functions annotated @pure.
    pure_fns: HashSet<String>,

    /// Functions annotated @deterministic.
    deterministic_fns: HashSet<String>,

    /// Functions annotated @checkpoint.
    checkpointed_fns: HashSet<String>,

    /// Cycle-10 §5.3 paper checkpointing-aware backward: functions
    /// annotated `@checkpoint(policy="full")` carry an explicit
    /// `CheckpointPolicy::Full` entry here. `@checkpoint(policy="none")`
    /// and bare `@checkpoint` (with deprecation warning, Path B per T3)
    /// only populate `checkpointed_fns` so the M14 tape-fallback
    /// backward continues to apply. The codegen-side dispatch fork
    /// (Task 9) reads this map to decide whether to emit the
    /// prologue-recompute kernel namespace.
    checkpoint_policies: HashMap<String, CheckpointPolicy>,

    /// Cycle-10 §5.3 Path B (T3): track which source files have already
    /// received the bare-`@checkpoint` deprecation warning so we emit at
    /// most one diagnostic per file (vs once per call site). Cycle 11
    /// promotes the warning to a hard error and this set goes away.
    pub emitted_checkpoint_deprecation: HashSet<FileId>,

    pub diagnostics: Vec<Diagnostic>,
}

impl EffectChecker {
    pub fn new() -> Self {
        EffectChecker {
            fn_effects: HashMap::new(),
            imported_effects: HashMap::new(),
            call_graph: HashMap::new(),
            declared_needs: HashMap::new(),
            pure_fns: HashSet::new(),
            deterministic_fns: HashSet::new(),
            checkpointed_fns: HashSet::new(),
            checkpoint_policies: HashMap::new(),
            emitted_checkpoint_deprecation: HashSet::new(),
            diagnostics: Vec::new(),
        }
    }

    // --- Phase 0: Registration ---

    /// Register a function's direct (local) effects and its callees.
    pub fn register_function(&mut self, name: &str, local_effects: EffectSet, callees: Vec<String>) {
        let masked = callees.into_iter().map(|c| (c, EffectSet::PURE)).collect();
        self.register_function_with_provides(name, local_effects, masked);
    }

    /// Register a function's direct (local) effects and callees with per-call `provide` masks.
    pub fn register_function_with_provides(
        &mut self,
        name: &str,
        local_effects: EffectSet,
        callees: Vec<(String, EffectSet)>,
    ) {
        self.fn_effects.insert(name.to_string(), local_effects);
        self.call_graph.insert(name.to_string(), callees);
    }

    /// Record imported functions' and model methods' effective `EffectSet`s.
    pub fn set_imported_effects(&mut self, effects: HashMap<String, EffectSet>) {
        self.imported_effects = effects;
    }

    /// Return the resolved effect map for all functions and methods in this module
    /// (declared `needs` takes precedence over inferred `fn_effects`).
    pub fn resolved_fn_effects(&self) -> HashMap<String, EffectSet> {
        let mut out = self.fn_effects.clone();
        for (name, &(declared, _)) in &self.declared_needs {
            out.insert(name.clone(), declared);
        }
        out
    }

    /// Record a function's explicit `needs { ... }` capability contract.
    pub fn declare_needs(&mut self, name: &str, needs: EffectSet, span: nsl_errors::Span) {
        self.declared_needs.insert(name.to_string(), (needs, span));
    }

    /// Mark a function as @pure.
    pub fn mark_pure(&mut self, name: &str) {
        self.pure_fns.insert(name.to_string());
    }

    /// Mark a function as @deterministic.
    pub fn mark_deterministic(&mut self, name: &str) {
        self.deterministic_fns.insert(name.to_string());
    }

    /// Mark a function as @checkpoint.
    pub fn mark_checkpointed(&mut self, name: &str) {
        self.checkpointed_fns.insert(name.to_string());
    }

    /// Cycle-10 §5.3 paper checkpointing-aware backward (Task 3):
    /// associate an explicit policy with a `@checkpoint(...)` function.
    /// Callers that flow through here MUST also call `mark_checkpointed`
    /// so the R4 validator (`@checkpoint requires @pure`) still applies.
    pub fn mark_checkpointed_with_policy(&mut self, name: &str, policy: CheckpointPolicy) {
        self.checkpoint_policies.insert(name.to_string(), policy);
    }

    /// Cycle-10 §5.3 paper checkpointing-aware backward (Task 3):
    /// public accessor consumed by the codegen-side wire-up at
    /// `crates/nsl-cli/src/loader.rs` (Task 6) to pass policies into
    /// `WengertExtractor::with_checkpoint_policy`.
    pub fn checkpoint_policies(&self) -> &HashMap<String, CheckpointPolicy> {
        &self.checkpoint_policies
    }

    // --- Phase 2: Propagation ---

    /// Propagate effects through the call graph (transitive closure).
    ///
    /// After this, fn_effects[f] contains the union of f's local effects
    /// and all effects of functions f calls (directly or transitively).
    pub fn propagate(&mut self) {
        // Fixed-point iteration: keep propagating until no changes
        let mut changed = true;
        while changed {
            changed = false;
            let names: Vec<String> = self.fn_effects.keys().cloned().collect();
            for name in &names {
                let callees = self.call_graph.get(name).cloned().unwrap_or_default();
                let mut total = self.fn_effects.get(name).copied().unwrap_or(EffectSet::PURE);
                for (callee, provided_mask) in &callees {
                    let callee_effects = if let Some((declared, _)) = self.declared_needs.get(callee) {
                        *declared
                    } else if let Some(&local) = self.fn_effects.get(callee) {
                        local
                    } else if let Some(&imported) = self.imported_effects.get(callee) {
                        imported
                    } else {
                        classify_builtin_effects(callee)
                    };
                    total |= callee_effects.without(*provided_mask);
                }
                if total != self.fn_effects.get(name).copied().unwrap_or(EffectSet::PURE) {
                    self.fn_effects.insert(name.clone(), total);
                    changed = true;
                }
            }
        }
    }

    // --- Phase 3: Validation ---

    /// Validate all @pure, @deterministic, @checkpoint assertions.
    pub fn validate(&mut self) {
        // Explicit `needs { ... }` contracts
        let declared: Vec<(String, EffectSet, nsl_errors::Span)> = self
            .declared_needs
            .iter()
            .map(|(k, &(e, s))| (k.clone(), e, s))
            .collect();
        for (name, allowed, span) in declared {
            let inferred = self.fn_effects.get(&name).copied().unwrap_or(EffectSet::PURE);
            let missing = inferred.without(allowed);
            if !missing.is_pure() {
                let needed_list = (allowed | missing).canonical_names().join(", ");
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "function `{name}` performs effect(s) {} not declared in `needs {{ ... }}`",
                        missing.display()
                    ))
                    .with_code("E0401")
                    .with_rule("effects.undeclared_need")
                    .with_label(span, format!("requires {}", missing.canonical_names().join(", ")))
                    .with_suggestion(nsl_errors::Suggestion::new(
                        span,
                        format!("needs {{ {needed_list} }}"),
                        "declare the missing capabilities in `needs { ... }`",
                    )),
                );
            }
        }

        // @pure: must have no effects
        for name in self.pure_fns.clone() {
            let effects = self.fn_effects.get(&name).copied().unwrap_or(EffectSet::PURE);
            if !effects.is_pure() {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "@pure function '{}' has effects: {}",
                        name, effects.display()
                    )),
                );
            }
        }

        // @deterministic: must have no Random effect
        for name in self.deterministic_fns.clone() {
            let effects = self.fn_effects.get(&name).copied().unwrap_or(EffectSet::PURE);
            if !effects.is_deterministic() {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "@deterministic function '{}' has Random effect — \
                         pass the random tensor in as an argument, or remove @deterministic",
                        name
                    )),
                );
            }
        }

        // @checkpoint: requires @pure (recomputation must produce same result).
        //
        // Cycle-10 §5.3 (T10): the generic `is_pure()` check covers all four
        // non-pure flags (IO, Random, Mutation, Communication) — not just
        // Random. We keep the existing message wording for backwards
        // compatibility, and append a one-sentence note for the
        // Random-effect case explaining that per-Q-tile RNG channel routing
        // is deferred to v2.
        for name in self.checkpointed_fns.clone() {
            let effects = self.fn_effects.get(&name).copied().unwrap_or(EffectSet::PURE);
            if !effects.is_pure() {
                let mut msg = format!(
                    "@checkpoint function '{}' has effects: {} — \
                     @checkpoint recomputes during backward, requires @pure",
                    name, effects.display()
                );
                if effects.contains(EffectSet::RANDOM) {
                    msg.push_str(
                        "; per-Q-tile RNG channel for Random effects deferred to v2"
                    );
                }
                self.diagnostics.push(Diagnostic::error(msg));
            }
        }
    }

    // --- Queries ---

    /// Get the inferred effects for a function.
    pub fn get_effects(&self, name: &str) -> EffectSet {
        self.fn_effects.get(name).copied().unwrap_or(EffectSet::PURE)
    }

    /// Check if a function is pure.
    pub fn is_pure(&self, name: &str) -> bool {
        self.get_effects(name).is_pure()
    }

    /// Run the full analysis: propagate + validate.
    pub fn analyze(&mut self) {
        self.propagate();
        self.validate();
    }
}

impl Default for EffectChecker {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- EffectSet tests ---

    #[test]
    fn pure_is_zero() {
        assert!(EffectSet::PURE.is_pure());
        assert_eq!(EffectSet::PURE.0, 0);
    }

    #[test]
    fn union_combines_effects() {
        let io_random = EffectSet::IO | EffectSet::RANDOM;
        assert!(io_random.contains(EffectSet::IO));
        assert!(io_random.contains(EffectSet::RANDOM));
        assert!(!io_random.contains(EffectSet::MUTATION));
    }

    #[test]
    fn display_single() {
        assert_eq!(EffectSet::IO.display(), "IO");
        assert_eq!(EffectSet::RANDOM.display(), "Random");
        assert_eq!(EffectSet::PURE.display(), "Pure");
    }

    #[test]
    fn display_combined() {
        let effects = EffectSet::IO | EffectSet::RANDOM;
        assert_eq!(effects.display(), "IO + Random");
    }

    #[test]
    fn deterministic_check() {
        assert!(EffectSet::PURE.is_deterministic());
        assert!(EffectSet::IO.is_deterministic()); // IO is deterministic
        assert!(!EffectSet::RANDOM.is_deterministic()); // Random is not
        assert!(EffectSet::COMMUNICATION.is_deterministic()); // Communication alone is ok
    }

    // --- classify_builtin_effects tests ---

    #[test]
    fn classify_known_builtins() {
        assert_eq!(classify_builtin_effects("print"), EffectSet::IO);
        assert_eq!(classify_builtin_effects("rand"), EffectSet::RANDOM);
        assert_eq!(classify_builtin_effects("dropout"), EffectSet::RANDOM);
        assert_eq!(classify_builtin_effects("nsl_tp_all_reduce_sum"), EffectSet::COMMUNICATION);
        assert_eq!(classify_builtin_effects("nsl_tensor_add_inplace"), EffectSet::MUTATION);
    }

    #[test]
    fn classify_known_pure_ops() {
        assert_eq!(classify_builtin_effects("relu"), EffectSet::PURE);
        assert_eq!(classify_builtin_effects("matmul"), EffectSet::PURE);
        assert_eq!(classify_builtin_effects("softmax"), EffectSet::PURE);
        assert_eq!(classify_builtin_effects("cross_entropy"), EffectSet::PURE);
    }

    #[test]
    fn classify_unknown_is_conservative() {
        // Unknown builtins conservatively assumed to have MUTATION effect.
        // We don't assume IO/RANDOM/COMMUNICATION because most unrecognized
        // builtins are tensor ops, and over-approximating with all 4 effects
        // causes false @pure violations for user-defined functions.
        let effects = classify_builtin_effects("some_unknown_function");
        assert!(effects.contains(EffectSet::MUTATION));
        assert!(!effects.contains(EffectSet::IO));
        assert!(!effects.contains(EffectSet::RANDOM));
    }

    // --- EffectChecker tests ---

    #[test]
    fn pure_function_validates() {
        let mut checker = EffectChecker::new();
        checker.register_function("attention", EffectSet::PURE, vec!["matmul".into(), "softmax".into()]);
        checker.mark_pure("attention");
        checker.analyze();
        assert!(checker.diagnostics.is_empty());
        assert!(checker.is_pure("attention"));
    }

    #[test]
    fn pure_function_with_io_fails() {
        let mut checker = EffectChecker::new();
        checker.register_function("noisy", EffectSet::PURE, vec!["print".into()]);
        checker.mark_pure("noisy");
        checker.analyze();
        assert_eq!(checker.diagnostics.len(), 1);
        assert!(checker.diagnostics[0].message.contains("IO"));
    }

    #[test]
    fn effect_propagation_through_call_graph() {
        let mut checker = EffectChecker::new();
        // f calls g, g calls print (IO)
        checker.register_function("g", EffectSet::PURE, vec!["print".into()]);
        checker.register_function("f", EffectSet::PURE, vec!["g".into()]);
        checker.analyze();
        assert!(checker.get_effects("g").contains(EffectSet::IO));
        assert!(checker.get_effects("f").contains(EffectSet::IO)); // propagated
    }

    #[test]
    fn deterministic_with_random_fails() {
        let mut checker = EffectChecker::new();
        checker.register_function("train_step", EffectSet::PURE, vec!["dropout".into()]);
        checker.mark_deterministic("train_step");
        checker.analyze();
        assert_eq!(checker.diagnostics.len(), 1);
        assert!(checker.diagnostics[0].message.contains("Random"));
    }

    #[test]
    fn deterministic_without_random_passes() {
        let mut checker = EffectChecker::new();
        checker.register_function("forward", EffectSet::PURE, vec!["matmul".into(), "relu".into()]);
        checker.mark_deterministic("forward");
        checker.analyze();
        assert!(checker.diagnostics.is_empty());
    }

    #[test]
    fn checkpoint_requires_pure() {
        let mut checker = EffectChecker::new();
        checker.register_function("block", EffectSet::PURE, vec!["dropout".into()]);
        checker.mark_checkpointed("block");
        checker.analyze();
        assert_eq!(checker.diagnostics.len(), 1);
        assert!(checker.diagnostics[0].message.contains("@checkpoint"));
    }

    // Cycle-10 §5.3 Task 3: R4 message picks up the RNG note for
    // Random-effect functions while preserving the generic wording.
    #[test]
    fn checkpoint_random_effect_appends_rng_v2_note() {
        let mut checker = EffectChecker::new();
        // `block` calls `randn` which is a builtin Random source.
        checker.register_function("block", EffectSet::PURE, vec!["randn".into()]);
        checker.mark_checkpointed("block");
        checker.analyze();
        assert_eq!(checker.diagnostics.len(), 1);
        assert!(
            checker.diagnostics[0].message.contains("requires @pure"),
            "generic message must remain"
        );
        assert!(
            checker.diagnostics[0]
                .message
                .contains("per-Q-tile RNG channel for Random effects deferred to v2"),
            "Random effect must append the v2-deferral note"
        );
    }

    // Cycle-10 §5.3 Task 3: R4 message does NOT append the RNG note for
    // non-Random non-pure effects (IO/Mutation/Communication).
    #[test]
    fn checkpoint_io_effect_does_not_append_rng_note() {
        let mut checker = EffectChecker::new();
        checker.register_function("block", EffectSet::PURE, vec!["print".into()]);
        checker.mark_checkpointed("block");
        checker.analyze();
        assert_eq!(checker.diagnostics.len(), 1);
        assert!(
            !checker.diagnostics[0]
                .message
                .contains("RNG channel"),
            "non-Random effects must NOT append the RNG v2 note"
        );
    }

    #[test]
    fn checkpoint_pure_passes() {
        let mut checker = EffectChecker::new();
        checker.register_function("block", EffectSet::PURE, vec!["matmul".into(), "relu".into()]);
        checker.mark_checkpointed("block");
        checker.analyze();
        assert!(checker.diagnostics.is_empty());
    }

    #[test]
    fn transitive_closure_multi_hop() {
        let mut checker = EffectChecker::new();
        // a → b → c → rand (Random)
        checker.register_function("c", EffectSet::PURE, vec!["rand".into()]);
        checker.register_function("b", EffectSet::PURE, vec!["c".into()]);
        checker.register_function("a", EffectSet::PURE, vec!["b".into()]);
        checker.mark_pure("a");
        checker.analyze();
        // a should fail @pure because it transitively calls rand
        assert_eq!(checker.diagnostics.len(), 1);
        assert!(checker.get_effects("a").contains(EffectSet::RANDOM));
    }

    #[test]
    fn deterministic_rejects_random() {
        let mut checker = EffectChecker::new();
        checker.register_function("bad_sample", EffectSet::RANDOM, vec![]);
        checker.mark_deterministic("bad_sample");
        checker.analyze();

        assert_eq!(checker.diagnostics.len(), 1,
            "Should reject Random");
        let msg = format!("{:?}", checker.diagnostics[0]);
        assert!(msg.contains("Random"), "Error should mention Random: {msg}");
    }
}
