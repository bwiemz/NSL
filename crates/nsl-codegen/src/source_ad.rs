//! M40: Source-to-source AD — adjoint generation, dead gradient elimination,
//! and saved tensor analysis.

use crate::ad_rules::{
    apply_ad_rule, csha_dispatch_for_op, AdjointExpr, CshaDispatchDecision, InputAdjoint,
};
use crate::csha_apply::FusionMark;
use crate::wengert::{
    result_type, type_for_op, CompareKind, NormEps, OpId, PrimalOp, SubgraphId, VarId, WengertList, WengertOp,
    WengertType,
};
use std::collections::{HashMap, HashSet};

mod block;
pub use block::{FieldLeaf, LeafKind};

// Cycle-10 §5.3 (Task 5): semantic-layer CheckpointPolicy. nsl-codegen
// already depends on nsl-semantic via Cargo.toml; the loader (Task 6)
// passes the per-function map collected by `EffectChecker` into
// `WengertExtractor::with_checkpoint_policies`.
use nsl_semantic::effects::CheckpointPolicy;

// M40b: Wengert extraction from typed AST
use nsl_ast::expr::ExprKind;
use nsl_ast::operator::{BinOp, UnaryOp as AstUnaryOp};
use nsl_ast::stmt::StmtKind;
use nsl_lexer::Interner;

/// A model field whose constructor-folded value may be baked into emitted
/// code: one the parameter list excludes, so nothing can have moved it.
///
/// A STRICT SUBSET of what `is_trainable_param_leaf_name`
/// (nsl-codegen/src/stmt.rs) keeps out of the parameter list — not the same
/// rule. That function excludes `_`-prefixed leaves AND `inv_freq`; this one
/// claims only the `_` half, because the required property is one-directional:
/// everything folded here must be non-trainable, but not everything
/// non-trainable need be folded. `inv_freq` simply keeps its runtime read.
///
/// The implication is what matters and is asserted against the real predicate
/// in `const_config_field_tests`: if a `_`-prefixed leaf ever became
/// trainable, folding its reads would pin it at its constructor value while
/// the optimizer moved the real tensor — a wrong weight with no error
/// anywhere.
fn is_const_config_field(leaf_name: &str) -> bool {
    leaf_name.starts_with('_')
}

/// Kill switch for the config-`.item()` constant fold, read at COMPILE time
/// (`NSL_SOURCE_AD_ITEM_FOLD=0` restores the runtime readback).
///
/// Same shape as `NSL_FA_BWD_MULTIWARP`: the env var decides what gets
/// EMITTED, so an A/B needs two model builds from one compiler rather than two
/// compilers — which is what makes the comparison exact, since everything
/// except the emitted tape is then provably identical. This fold changes both
/// throughput and cuda-graph capture behaviour in ways that were not obvious
/// in advance (it made one configuration 1.5% SLOWER), so being able to
/// re-measure it against any future tape shape is worth one env read.
fn item_fold_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("NSL_SOURCE_AD_ITEM_FOLD").ok().as_deref() != Some("0")
    })
}

/// Whether a source-AD dropout keeps a key and redraws its mask in the
/// backward (the default) instead of storing the mask. Read at COMPILE time,
/// once; `NSL_DROPOUT_REGEN=0` restores the stored mask.
///
/// The GPU dropout's draw is a pure function of a 64-bit counter
/// (`nsl_kir::kernels::dropout`), so the forward can keep 32 bytes (the
/// counter base, threshold, scale and length: `nsl_tensor_dropout_fwd_key`)
/// where it kept an f32 tensor the size of its input, and the backward
/// (`nsl_tensor_dropout_bwd`) draws the same bits again. With it, the dropout
/// OUTPUT stops being force-saved too (`ccr::plan`), since the backward reads
/// it only for its shape. The stream, the forward, the mask and the gradient
/// arithmetic are those of the stored-mask path bit for bit, so the switch is
/// not part of the execution fingerprint. The extraction, the adjoint, the
/// lowering and CCR all read this one function.
pub fn dropout_regen_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NSL_DROPOUT_REGEN").ok().as_deref() != Some("0"))
}

/// `dropout_backward:<p as 16 hex digits of its f64 bits>` -- inputs
/// `[grad, key]`: the dropout backward that redraws its mask from the key
/// the forward kept (`nsl_tensor_dropout_bwd`). `p` travels in the name so
/// the backward uses the forward's value exactly.
pub(crate) const DROPOUT_BACKWARD_PREFIX: &str = "dropout_backward:";

/// The `dropout_backward:` op name for probability `p`.
pub(crate) fn dropout_backward_name(p: f64) -> String {
    format!("{DROPOUT_BACKWARD_PREFIX}{:016x}", p.to_bits())
}

/// The `p` of a `dropout_backward:` op name; `None` for any other name.
pub(crate) fn dropout_backward_p(name: &str) -> Option<f64> {
    let hex = name.strip_prefix(DROPOUT_BACKWARD_PREFIX)?;
    (hex.len() == 16)
        .then(|| u64::from_str_radix(hex, 16).ok())
        .flatten()
        .map(f64::from_bits)
}

/// Invariant I4 of the regenerated dropout mask: every `DropoutMask` result
/// (a key under regeneration) is read only as operand 1 of a `Dropout` apply
/// op (in the forward its own, which reads no data; in the backward a CCR
/// recompute clone, `nsl_tensor_dropout_apply`), of a `dropout_backward:` op
/// in the backward, and by frees. Anything else would hand a 32-byte key to
/// an op that reads it as a tensor the size of the input. Checked on the
/// final lists, before lowering. Returns the number of dropouts, or the
/// offending op.
pub(crate) fn check_dropout_key_readers(
    primal: &WengertList,
    adjoint: &WengertList,
) -> Result<usize, String> {
    let keys: HashSet<VarId> = primal
        .ops
        .iter()
        .filter(|op| matches!(op.op, PrimalOp::DropoutMask { .. }))
        .map(|op| op.result)
        .collect();
    for (list, op) in primal
        .ops
        .iter()
        .map(|o| ("forward", o))
        .chain(adjoint.ops.iter().map(|o| ("backward", o)))
    {
        for (i, v) in op.inputs.iter().enumerate() {
            if !keys.contains(v) {
                continue;
            }
            let allowed = match &op.op {
                PrimalOp::Dropout { .. } => i == 1,
                PrimalOp::Passthrough(name) => {
                    list == "backward" && i == 1 && dropout_backward_p(name).is_some()
                }
                PrimalOp::FreeTensor => true,
                _ => false,
            };
            if !allowed {
                return Err(format!(
                    "internal compiler error: the dropout key VarId {v} is read by {list} op {:?} \
                     (result VarId {}, operand {i}); only its dropout and that dropout's backward \
                     may read it. Build with NSL_DROPOUT_REGEN=0 to store the mask instead, and \
                     please report this",
                    op.op, op.result
                ));
            }
        }
    }
    Ok(keys.len())
}

// ---------------------------------------------------------------------------
// Adjoint generation
// ---------------------------------------------------------------------------

/// T7.1: CSHA backward dispatch claims threaded into the adjoint generator.
///
/// Built by `collect_chain_dispatch_map` in `csha_apply.rs`.  When
/// present, the reverse walk checks each op against `op_to_chain`
/// before falling through to `apply_ad_rule`.
pub struct CshaBackwardClaims {
    /// Maps Wengert op index → chain index in `chain_marks`.
    pub op_to_chain: HashMap<u32, usize>,
    /// One canonical FusionMark per boundary chain.  All ops in a chain
    /// share the same mark (and its `backward_emitted` Cell).
    pub chain_marks: Vec<FusionMark>,
}

/// T7.2: a single "fused backward would be emitted" event produced by
/// the dispatcher when a claimed chain's config is accepted.
///
/// Records the chain metadata downstream tooling (`nsl profile`, sidecar
/// reports, planner consumers) needs to show the user which layers
/// WOULD go through the fused path — even while the full kernel-launch
/// codegen is deferred behind the forward save-buffer plumbing.
///
/// When the actual kernel-launch emission is wired up (see the
/// architectural-gaps list in `generate`), consumers can diff
/// `csha_fused_events.len()` against a run that uses per-op AD to
/// quantify the fusion coverage.
#[derive(Debug, Clone, PartialEq)]
pub struct CshaFusedBackwardEvent {
    /// Layer prefix (e.g. `blocks.0`) the chain targets.
    pub layer: String,
    /// The chain's output-op Wengert index (RoPE when present, else
    /// the Q/K/V projection matmul). Used by downstream tools to
    /// correlate fused events with primal ops in a profile trace.
    pub output_op_id: u32,
    /// Head dim from the resolved config — useful to tell Track A
    /// (head_dim=32/64) from Track B (head_dim=128) chains apart in
    /// reports without hauling the full FlashAttentionConfig around.
    pub head_dim: i64,
    /// block_q/block_kv pair — recorded so the smoke-config gate can
    /// be audited from downstream tests.
    pub block_q: i64,
    pub block_kv: i64,
    /// `true` when this event fired on the smoke config and the
    /// dispatcher took the `EmitFused` path (stub today; kernel-launch
    /// codegen deferred). `false` when the dispatcher scope-gated the
    /// chain to per-op AD even though the backward validator accepted
    /// it (e.g. head_dim > 32). Kept so tests can pin the scope gate.
    pub smoke_config: bool,
    /// Gap I step K: `true` when this fused emission also emitted the
    /// standalone `NormGammaBackward` adjoint (for `norm_weight_var`
    /// gamma trainables). `false` when the chain had no trainable
    /// gamma (`norm_weight_var = None`) or `x_raw_var` resolution
    /// failed. Load-bearing so the toy-pretrain smoke test can pin
    /// that the gamma gradient is actually wired.
    pub dgamma_emitted: bool,
}

/// Memoization key for `MaterializeConvOutputGrad`. Two sibling gradients
/// (input/weight/bias) of ONE `Conv2d` node may share a reified `grad_output`
/// only when every input to the materialize op matches: the same `grad` VarId
/// (identical contents) reified against the same output geometry — which is a
/// function of `input`/`weight` shapes plus `stride`/`padding`. This is exactly
/// the materialize op's own identity `(grad, input, weight, stride, padding)`,
/// so the cache is CSE scoped to that op: it shares among siblings (identical
/// keys) but keeps DISTINCT `Conv2d` nodes separate even when they happen to
/// share one upstream `grad` VarId (e.g. a broadcast scalar sum-loss seed feeding
/// two convs of different geometry) — where reusing the first node's differently
/// shaped materialized tensor would be silently wrong.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ConvGradMaterializeKey {
    grad: VarId,
    input: VarId,
    weight: VarId,
    stride: usize,
    padding: usize,
}

/// Generates the backward (adjoint) Wengert list from a forward (primal) list.
pub struct AdjointGenerator {
    adjoint_ops: Vec<WengertOp>,
    adjoint_vars: HashMap<VarId, VarId>,
    var_counter: VarId,
    op_counter: OpId,
    /// T7.1: optional CSHA claims for fused backward dispatch.
    csha_claims: Option<CshaBackwardClaims>,
    /// T7.1: diagnostics emitted when a CSHA chain falls back to per-op AD.
    csha_diagnostics: Vec<String>,
    /// T7.2: one event per claimed chain whose config was accepted by the
    /// backward validator (regardless of whether the smoke-config scope
    /// gate caused the dispatcher to actually take the fused path). See
    /// [`CshaFusedBackwardEvent`].
    csha_fused_events: Vec<CshaFusedBackwardEvent>,
    /// Conv2d's 2-3 gradient adjoints (input/weight/bias) all reify the same
    /// `grad_output` to the conv output shape. Memoizes the reified VarId by the
    /// materialize op's full identity ([`ConvGradMaterializeKey`]) so only the
    /// first sibling emits the `MaterializeConvOutputGrad` op; the rest reuse it.
    /// Without this, each sibling reifies (and, for a scalar sum-loss gradient,
    /// allocates) its own copy — up to 3x the necessary allocations per conv2d
    /// node per step. Keying on the full geometry (not `grad` alone) keeps two
    /// different-geometry conv nodes that share an upstream `grad` VarId from
    /// colliding on a mismatched output shape.
    conv_grad_materialize_cache: HashMap<ConvGradMaterializeKey, VarId>,
    /// Item 9 (`--fuse-rmsnorm-backward`): when set, `RmsNormInputBackward`
    /// lowers to a SINGLE fused `nsl_rmsnorm_dx_backward` op (native GPU kernel /
    /// CPU reference) instead of the ~11-op decomposition. Off by default so the
    /// bit-close decomposition stays the reference; the fused kernel matches it
    /// to an f32 tolerance (approx rsqrt/div), so this is an opt-in speedup.
    fuse_rmsnorm_backward: bool,
    /// The primal list's var types, taken at `generate()`: a reduce or
    /// expand target must be a tensor handle.
    primal_var_types: HashMap<VarId, WengertType>,
}

impl AdjointGenerator {
    pub fn new(start_var: VarId) -> Self {
        Self {
            adjoint_ops: Vec::new(),
            adjoint_vars: HashMap::new(),
            var_counter: start_var,
            // Adjoint ids number from the adjoint half, not from 0: a
            // primal-keyed table (the CSHA claim map) is consulted against
            // every op the lowerer walks, including this list's.
            op_counter: crate::wengert::ADJOINT_ID_BASE,
            csha_claims: None,
            csha_diagnostics: Vec::new(),
            csha_fused_events: Vec::new(),
            conv_grad_materialize_cache: HashMap::new(),
            fuse_rmsnorm_backward: false,
            primal_var_types: HashMap::new(),
        }
    }

    /// Item 9: enable the fused RMSNorm dx op. Call before `generate()`.
    pub fn set_fuse_rmsnorm_backward(&mut self, on: bool) {
        self.fuse_rmsnorm_backward = on;
    }

    /// T7.1: attach CSHA backward claims to this generator.  Must be
    /// called before `generate()`.  When set, the reverse walk will
    /// check each op against the claims map and route to the fused
    /// backward path (or skip) instead of per-op AD rules.
    pub fn set_csha_claims(&mut self, claims: CshaBackwardClaims) {
        self.csha_claims = Some(claims);
    }

    /// CSLA D2b part 2: hand the claims back after `generate()`. The
    /// hoisted pipeline runs adjoint generation BEFORE the forward
    /// lowering, but the forward's fused-SDPA claim dispatch still needs
    /// the table (`bus.csha_backward_claims`); the compiler restores
    /// it from here and clears its slot after the forward, preserving the
    /// old invariant that the ADJOINT lowering never sees claims. The
    /// forward reads only `op_to_chain` / `chain_marks` metadata — never
    /// the `backward_emitted` cells generation flipped — so the ordering
    /// change is invisible to it.
    pub fn take_csha_claims(&mut self) -> Option<CshaBackwardClaims> {
        self.csha_claims.take()
    }

    /// T7.1: return diagnostics collected during the reverse walk for
    /// CSHA chains that fell back to per-op AD.
    pub fn csha_diagnostics(&self) -> &[String] {
        &self.csha_diagnostics
    }

    /// T7.2: return the per-chain "fused backward accepted" events
    /// recorded during the reverse walk. See [`CshaFusedBackwardEvent`].
    pub fn csha_fused_events(&self) -> &[CshaFusedBackwardEvent] {
        &self.csha_fused_events
    }

    fn next_var(&mut self) -> VarId {
        let v = self.var_counter;
        self.var_counter += 1;
        v
    }

    fn next_op(&mut self) -> OpId {
        let o = self.op_counter;
        self.op_counter += 1;
        // A real assert, not `debug_assert!` — CI ships release builds, and
        // this is one compare against a minting path that already allocates.
        assert_eq!(
            crate::wengert::id_space(o),
            crate::wengert::IdSpace::Adjoint,
            "adjoint op counter left the adjoint id half"
        );
        o
    }

    /// Expose primal→adjoint VarId map for passes that need to translate
    /// primal-space VarIds (e.g. `wrga_prune::backward_live`) into the
    /// adjoint namespace produced by `generate`.
    pub fn adjoint_vars_map(&self) -> &HashMap<VarId, VarId> {
        &self.adjoint_vars
    }

    pub fn get_or_create_adjoint(&mut self, primal_var: VarId) -> VarId {
        if let Some(&adj) = self.adjoint_vars.get(&primal_var) {
            adj
        } else {
            // Allocate a new adjoint VarId. No op is emitted yet —
            // the VarId is a "ghost" that gets populated by accumulate_adjoint
            // when a gradient arrives. If no gradient arrives, the VarId
            // stays unmapped and the lowerer should produce zeros_like(primal).
            let adj = self.next_var();
            self.adjoint_vars.insert(primal_var, adj);
            adj
        }
    }

    /// Generate the backward Wengert list by walking primal ops in reverse.
    pub fn generate(&mut self, primal: &WengertList) -> WengertList {
        self.primal_var_types = primal.var_types.clone();
        let loss_bar = self.next_var();
        let seed_op_id = self.next_op();
        self.adjoint_vars.insert(primal.output, loss_bar);
        self.adjoint_ops.push(WengertOp {
            id: seed_op_id,
            result: loss_bar,
            op: PrimalOp::Constant(1.0),
            inputs: vec![],
            saved_for_backward: false,
            checkpointed: false,
        });

        // T7.2: track chain indices whose fused event has already been
        // recorded in this generate() call. Because the stub resets
        // `backward_emitted = false` after recording the event (so the
        // other claimed ops in the chain still go through per-op AD),
        // we can't rely on the mark's Cell for single-event semantics —
        // local state gives us one event per chain.
        let mut fused_event_emitted: HashSet<usize> = HashSet::new();

        for op in primal.ops.iter().rev() {
            // T7.1: check CSHA backward dispatch before per-op AD.
            if let Some(ref claims) = self.csha_claims
                && let Some(&chain_idx) = claims.op_to_chain.get(&op.id)
            {
                let mark = &claims.chain_marks[chain_idx];
                match csha_dispatch_for_op(mark, op.id) {
                    CshaDispatchDecision::EmitFused => {
                        // Gap D: real kernel-launch emission for the fused
                        // backward.  See `PrimalOp::FusedCshaBackward` in
                        // wengert.rs + its lowerer arm in wengert_lower.rs
                        // for the mechanical details of the launch.
                        //
                        // Gap D.1 claim-site fix:
                        //   - When the dispatch map was built with a
                        //     Wengert list that contained the SDPA op
                        //     (production path), the primary claim is
                        //     the SDPA op itself — by the time the
                        //     reverse walk hits it, `y_bar(SDPA_output)`
                        //     is already populated by downstream ops
                        //     (output projection, residual add, etc.),
                        //     so we consume that as `dO`. The fused
                        //     kernel's 7 outputs then land on the
                        //     correct VarIds (q_out/k_out/v_out/wq/wk/
                        //     wv/x_norm) via `mark.chain_varids`. The
                        //     Q/K/V matmul ops + RMSNorm + RoPE ops in
                        //     the same chain map to the same chain_idx
                        //     and return `AlreadyEmitted` on subsequent
                        //     reverse-walk visits, suppressing their
                        //     per-op AD (no double-accumulation).
                        //   - When `chain_varids` is absent (structural
                        //     tests, open-coded attention, or a partial
                        //     chain group), we fall back to the legacy
                        //     best-effort routing that treats `op` as a
                        //     matmul. This is the path the T7.x unit
                        //     tests in ad_csha_reverse_walk_wiring.rs
                        //     exercise.
                        let mark_layer = mark.layer.clone();
                        let mark_kind = mark.kind;
                        let cfg = mark.config.clone().expect(
                            "dispatcher accepted EmitFused with None config — \
                                 csha_dispatch_for_op contract violated",
                        );
                        let chain_varids = mark.chain_varids;
                        let is_smoke = cfg.head_dim == 32
                            && cfg.block_q == 32
                            && cfg.block_kv == 32
                            && cfg.csha.as_ref().is_some_and(|c| c.d_model == 32);

                        // One event per chain.
                        if fused_event_emitted.insert(chain_idx) {
                            self.csha_fused_events.push(CshaFusedBackwardEvent {
                                layer: mark_layer.clone(),
                                output_op_id: op.id,
                                head_dim: cfg.head_dim,
                                block_q: cfg.block_q,
                                block_kv: cfg.block_kv,
                                smoke_config: is_smoke,
                                // Gap I step K: flipped below if the
                                // chain has a trainable gamma.
                                dgamma_emitted: false,
                            });
                            let this_event_idx = self.csha_fused_events.len() - 1;

                            nsl_log::nsl_log!(INFO, "nsl", 
                                "[nsl] CSHA fused backward: emitting fused launch for \
                                     layer '{}' (hd={}, block_q/kv={}x{}, d_model={}, smoke={})",
                                mark_layer,
                                cfg.head_dim,
                                cfg.block_q,
                                cfg.block_kv,
                                cfg.csha.as_ref().map_or(0, |c| c.d_model),
                                is_smoke,
                            );

                            // Chain-key VarId: the op's result (the SDPA
                            // output when chain_varids is present, or
                            // the matmul/rope output in the legacy
                            // path). All 7 extract ops share this as
                            // their first input so they hit the same
                            // cache entry at lowering time.
                            let chain_key = op.result;

                            // dO (adjoint of the fused kernel's "output"
                            // tensor) — the Gap D.1 routing:
                            //   - With `chain_varids`: read y_bar of the
                            //     SDPA output (already populated by
                            //     downstream reverse-walk iterations).
                            //   - Without: fall back to the current op's
                            //     y_bar (legacy best-effort placeholder).
                            let do_source_var = chain_varids
                                .as_ref()
                                .map(|v| v.sdpa_out_var)
                                .unwrap_or(op.result);
                            let do_var = self.get_or_create_adjoint(do_source_var);

                            // Launch-op inputs (Gap I.4): the lowerer's
                            // `FusedCshaBackward` arm indexes:
                            //
                            //   [0]  chain_key  — cache key; NOT a
                            //                    real tensor read
                            //   [1]  do_ptr    — dO adjoint
                            //   [2]  q_ptr     — SDPA op.inputs[0]
                            //   [3]  k_ptr     — SDPA op.inputs[1]
                            //   [4]  v_ptr     — SDPA op.inputs[2]
                            //   [5]  x_ptr     — RMSNorm output (x_norm)
                            //   [6]  wq_ptr    — Q projection weight
                            //   [7]  wk_ptr    — K projection weight
                            //   [8]  wv_ptr    — V projection weight
                            //   [9]  norm_w_ptr — RMSNorm gamma (or null)
                            //
                            // Pre-Gap-I.4 the launch only carried 5
                            // entries (chain_key, dO, q, k, v). The
                            // lowerer's null-default branches left
                            // wq/wk/wv/x/norm_weight at null, and the
                            // backward PTX's per-weight null-guard
                            // (csha_hooks_backward.rs:348-350) then
                            // skipped `V2_BWD_DPROJ_{WQ,WK,WV}_LOOP`,
                            // returning zero-filled dwq/dwk/dwv. This
                            // is Gap I step J's fix: push the 5 extra
                            // VarIds when chain_varids is populated,
                            // so the kernel receives real device
                            // pointers and weight gradients are no
                            // longer zero.
                            //
                            // When `chain_varids` is None (legacy
                            // per-chain marks, structural tests, or
                            // floating chains without SDPA), stick
                            // to the 5-entry shape so the lowerer's
                            // null-default path kicks in — those
                            // code paths don't populate CSHA saves
                            // and can't safely launch the backward
                            // kernel anyway.
                            // Launch-op inputs contract (from the
                            // doc block above): positions [2..5) carry
                            // **only** q, k, v — the SDPA op's first
                            // three tensor inputs. `op.inputs` can hold
                            // more than 3 entries (scaled_dot_product_attention
                            // has a 4th scalar `scale` VarId, and
                            // optionally a 5th causal-flag VarId;
                            // matmul chains have exactly 2). We clip
                            // to 3 so the x_norm/wq/wk/wv/norm_w
                            // pushes below land at the positions the
                            // FusedCshaBackward lowerer reads
                            // (inputs[5..10]). Passing SDPA's `scale`
                            // scalar at inputs[5] would shift every
                            // subsequent slot and make the lowerer
                            // marshal a scalar as x_ptr, wq's
                            // shape as norm_w_ptr, etc. — the exact
                            // symptom seen in the device-placement
                            // trace (a CU_MEMORYTYPE_DEVICE address
                            // read from what should have been a
                            // 4 KB f32 tensor but was interpreted as
                            // a scale-bits i64 scalar handle).
                            let mut launch_inputs = vec![chain_key, do_var];
                            launch_inputs.extend(op.inputs.iter().copied().take(3));
                            if let Some(v) = chain_varids.as_ref() {
                                launch_inputs.push(v.x_norm_var); // [5]
                                launch_inputs.push(v.wq_var); // [6]
                                launch_inputs.push(v.wk_var); // [7]
                                launch_inputs.push(v.wv_var); // [8]
                                // Null (VarId 0) when the RMSNorm
                                // has no trainable gamma param. The
                                // backward PTX null-guards on
                                // `csha_norm_weight_ptr`.
                                launch_inputs.push(v.norm_weight_var.unwrap_or(0)); // [9]
                            }

                            let launch_result = self.emit_op(
                                PrimalOp::FusedCshaBackward {
                                    layer: mark_layer.clone(),
                                },
                                launch_inputs,
                            );

                            // Gap I.2 + M: each extract op now lists the
                            // launch op's result VarId as its FIRST input
                            // so `eliminate_dead_gradients`' worklist walk
                            // (which traverses `op.inputs` back from
                            // `needed_vars`) reaches the launch op via any
                            // live extract. Without this, the launch's
                            // result is referenced by nothing and the pass
                            // prunes it — leaving the extracts to fail
                            // with "no cache entry".
                            //
                            // The launch's Cranelift Value (inputs[0] in
                            // the lowerer) is a placeholder zero tensor
                            // and is not actually consumed; inputs[1] is
                            // the `chain_key` used to look up the cache.
                            let mut extract_results: [VarId; 8] = [0u32; 8];
                            for component in 0u8..=7u8 {
                                let r = self.emit_op(
                                    PrimalOp::CshaFusedBackwardExtract { component },
                                    vec![launch_result, chain_key],
                                );
                                extract_results[component as usize] = r;
                            }

                            // Route the 8 outputs to the right VarIds.
                            if let Some(v) = chain_varids {
                                // Gap D.1 primary routing (extended by
                                // Gap I.5 Option A): outputs land on the
                                // correct primal VarIds, so downstream
                                // accumulate_adjoint calls for the
                                // SUPPRESSED per-op backward
                                // (matmul/RMSNorm/RoPE) don't run and no
                                // double-accumulation occurs.
                                //   0 = dq      → q_out_var (Q matmul or RoPE-Q output)
                                //   1 = dk      → k_out_var
                                //   2 = dv      → v_out_var
                                //   3 = dwq     → wq_var
                                //   4 = dwk     → wk_var
                                //   5 = dwv     → wv_var
                                //   6 = dx_raw  → x_raw_var (pre-RMSNorm input)
                                //   7 = dx_norm → x_norm_var (RMSNorm output — dy_norm)
                                //
                                // Pre-Gap-I.5 Option A the routing sent
                                // extract[6] (dx_raw) to `x_norm_var`,
                                // which was semantically wrong but
                                // benign (nothing downstream read it).
                                // Now extract[6] goes to `x_raw_var`
                                // (correct — it's the gradient w.r.t.
                                // the pre-RMSNorm input) and the new
                                // extract[7] (dx_norm) goes to
                                // `x_norm_var` (correct — it's the
                                // gradient w.r.t. the RMSNorm output).
                                self.accumulate_adjoint(v.q_out_var, extract_results[0]);
                                self.accumulate_adjoint(v.k_out_var, extract_results[1]);
                                self.accumulate_adjoint(v.v_out_var, extract_results[2]);
                                self.accumulate_adjoint(v.wq_var, extract_results[3]);
                                self.accumulate_adjoint(v.wk_var, extract_results[4]);
                                self.accumulate_adjoint(v.wv_var, extract_results[5]);
                                // Route dx_raw to x_raw_var when known;
                                // fall back to x_norm_var (legacy
                                // routing) when the chain didn't
                                // resolve x_raw_var. This keeps the
                                // Gap D.1 contract for chains without a
                                // trainable RMSNorm (no x_raw_var
                                // resolution is performed in that case).
                                let x_raw_target =
                                    v.x_raw_var.unwrap_or(v.x_norm_var);
                                self.accumulate_adjoint(x_raw_target, extract_results[6]);
                                self.accumulate_adjoint(v.x_norm_var, extract_results[7]);

                                // Gap I step K: standalone RMSNorm
                                // gamma gradient. The suppressed per-op
                                // backward for the RMSNorm op
                                // (`AlreadyEmitted`) would have
                                // emitted the RMSNorm gamma adjoint via
                                // `ad_rules.rs:~388`; we replicate
                                // that here so gamma receives a real
                                // gradient instead of cascade-skipping
                                // out of the lowered grad var set.
                                //
                                // Option B from the Gap I design
                                // doc § K: reuse the existing per-op
                                // AD lowering rather than adding an
                                // 8th kernel output. Zero PTX
                                // changes; zero new primal ops.
                                //
                                // Formula: `dgamma = reduce(y_bar * x / rms)`
                                // matches `RmsNormGammaBackward`'s
                                // lowering. Gap I.5 Option-A fix: now
                                // uses `extract_results[7]` (= dx_norm,
                                // the gradient w.r.t. the RMSNorm
                                // OUTPUT), which is exactly `dy_norm` —
                                // the semantically correct input for
                                // `RmsNormGammaBackward`'s `grad`
                                // argument. Previously extract[6]
                                // (dx_raw, post-dRMSNorm) was used,
                                // producing numerically incorrect
                                // dgamma values when the CSHA
                                // dispatcher claim fired on programs
                                // with trainable gamma.
                                if let (Some(gamma_var), Some(x_raw_var), Some(norm_eps)) =
                                    (v.norm_weight_var, v.x_raw_var, v.rmsnorm_eps)
                                {
                                    let dgamma = self.lower_adjoint_expr(
                                        AdjointExpr::RmsNormGammaBackward(
                                            extract_results[7],
                                            x_raw_var,
                                            norm_eps,
                                            gamma_var,
                                        ),
                                    );
                                    self.accumulate_adjoint(gamma_var, dgamma);
                                    if let Some(ev) =
                                        self.csha_fused_events.get_mut(this_event_idx)
                                    {
                                        ev.dgamma_emitted = true;
                                    }
                                    nsl_log::nsl_log!(INFO, "nsl", 
                                        "[nsl] CSHA fused backward: emitted dgamma \
                                             (NormGammaBackward) for layer '{}' → \
                                             gamma VarId {} (x_raw VarId {}, eps={:?})",
                                        mark_layer,
                                        gamma_var,
                                        x_raw_var,
                                        norm_eps,
                                    );
                                }
                            } else {
                                // Legacy best-effort routing: treat `op`
                                // as a matmul. Wrong for RoPE/norm, but
                                // kept for the structural unit tests
                                // that don't construct a full SDPA op.
                                use crate::csha_boundary::ProjKind;
                                let (proj_component, weight_component) = match mark_kind {
                                    Some(ProjKind::Q) => (0u8, 3u8),
                                    Some(ProjKind::K) => (1u8, 4u8),
                                    Some(ProjKind::V) => (2u8, 5u8),
                                    None => (0u8, 3u8),
                                };
                                self.accumulate_adjoint(
                                    op.result,
                                    extract_results[proj_component as usize],
                                );
                                if let Some(&weight_vid) = op.inputs.get(1) {
                                    self.accumulate_adjoint(
                                        weight_vid,
                                        extract_results[weight_component as usize],
                                    );
                                }
                                if let Some(&x_vid) = op.inputs.first() {
                                    self.accumulate_adjoint(x_vid, extract_results[6]);
                                }
                            }

                            // We emitted the fused launch + extracts;
                            // skip per-op AD for this op (the fused
                            // kernel's gradients already cover it).
                            continue;
                        }

                        // Already emitted for this chain — skip per-op AD
                        // so we don't double-accumulate.
                        continue;
                    }
                    CshaDispatchDecision::AlreadyEmitted => {
                        // The fused kernel already handles this op's gradient.
                        // Skip per-op AD entirely.
                        continue;
                    }
                    CshaDispatchDecision::Fallback { diagnostic } => {
                        self.csha_diagnostics.push(diagnostic);
                        // Fall through to per-op AD below.
                    }
                }
            }

            // Ops are visited after every op that reads their result, so a
            // result with no adjoint by now never gets one: the value is
            // unused, or used only as a shape, a condition or an index. A
            // rule applied to it anyway makes an adjoint nothing computes,
            // which `accumulate_adjoint` then adds into a live gradient.
            let Some(output_bar) = self.adjoint_of(op.result) else {
                continue;
            };

            // WRGA B.3 fused LoRA forward AD rule.
            //
            // Forward: y = x @ W + scale * (x @ A @ B).
            // Given dy:
            //   dy_sc = dy * scale
            //   dx  += dy @ W.T + dy_sc @ B.T @ A.T
            //   dW  += x.T @ dy
            //   dA  += x.T @ dy_sc @ B.T
            //   dB  += (x @ A).T @ dy_sc
            //
            // `x` may carry leading dimensions (`[batch, seq, k]`), which the
            // 2-D W, A and B were broadcast across: each of their gradients
            // is then a batched product with those dimensions still on it,
            // and is summed over them (`reduce_to`), as the plain matmul rule
            // does. Without the sum an adapter on a 3-D activation produced a
            // weight gradient of `[batch, k, n]` and the optimizer step
            // aborted on the length.
            if let PrimalOp::FusedLoraMatmul { scale, .. } = op.op {
                let x = op.inputs[0];
                let w = op.inputs[1];
                let a = op.inputs[2];
                let b_in = op.inputs[3];
                let dy = output_bar;

                let scale_c = self.emit_constant(scale as f64);
                let dy_sc = self.emit_op(PrimalOp::Mul, vec![dy, scale_c]);
                let xa = self.emit_op(PrimalOp::Matmul, vec![x, a]);

                let x_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![x]);
                let w_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![w]);
                let a_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![a]);
                let b_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![b_in]);
                let xa_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![xa]);

                let dw = self.emit_op(PrimalOp::Matmul, vec![x_t, dy]);
                let dw = self.reduce_to(dw, w);
                self.accumulate_adjoint(w, dw);

                let xt_dysc = self.emit_op(PrimalOp::Matmul, vec![x_t, dy_sc]);
                let da = self.emit_op(PrimalOp::Matmul, vec![xt_dysc, b_t]);
                let da = self.reduce_to(da, a);
                self.accumulate_adjoint(a, da);

                let db = self.emit_op(PrimalOp::Matmul, vec![xa_t, dy_sc]);
                let db = self.reduce_to(db, b_in);
                self.accumulate_adjoint(b_in, db);

                let dx_base = self.emit_op(PrimalOp::Matmul, vec![dy, w_t]);
                let dy_sc_bt = self.emit_op(PrimalOp::Matmul, vec![dy_sc, b_t]);
                let dx_ad = self.emit_op(PrimalOp::Matmul, vec![dy_sc_bt, a_t]);
                let dx = self.emit_op(PrimalOp::Add, vec![dx_base, dx_ad]);
                self.accumulate_adjoint(x, dx);
                continue;
            }

            // WRGA B.3 fused IA³ forward AD rule.
            //
            // Forward: y[B, N] = (x[B, K] @ W[K, N]) * gamma[N] (broadcast).
            // Given dy:
            //   dxw = dy * gamma
            //   dx  += dxw @ W.T
            //   dW  += x.T @ dxw
            //   dgamma += dy * (x @ W), summed over every dimension but the last
            //
            // W and gamma are summed over x's leading dimensions, as in the
            // LoRA rule above (the gamma sum used to be over axis 0 only).
            if let PrimalOp::FusedIa3Matmul { .. } = op.op {
                let x = op.inputs[0];
                let w = op.inputs[1];
                let gamma = op.inputs[2];
                let dy = output_bar;

                let xw = self.emit_op(PrimalOp::Matmul, vec![x, w]);
                let dxw = self.emit_op(PrimalOp::Mul, vec![dy, gamma]);

                let x_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![x]);
                let w_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![w]);

                let dw = self.emit_op(PrimalOp::Matmul, vec![x_t, dxw]);
                let dw = self.reduce_to(dw, w);
                self.accumulate_adjoint(w, dw);

                let dx = self.emit_op(PrimalOp::Matmul, vec![dxw, w_t]);
                self.accumulate_adjoint(x, dx);

                let dy_xw = self.emit_op(PrimalOp::Mul, vec![dy, xw]);
                let dgamma = self.reduce_to(dy_xw, gamma);
                self.accumulate_adjoint(gamma, dgamma);
                continue;
            }

            // WRGA B.3.2 Option 3 revised: fused GatedLoRA forward AD rule.
            //
            // Forward:
            //   y[B, N] = x[B, K] @ W[K, N]
            //           + sigmoid(gate[N]) ⊙ (x @ A @ B)[B, N] * scale
            //
            // Given upstream adjoint dy[B, N]:
            //   sig[N]          = Sigmoid(gate)
            //   sig_prime[N]    = sig * (1 - sig)
            //   xa[B, R]        = Matmul(x, A)
            //   xab[B, N]       = Matmul(xa, B)
            //   dy_sig[B, N]    = Mul(dy, sig)       (broadcast over batch)
            //   dy_sig_sc[B, N] = Mul(dy_sig, scale) (scale factored once)
            //
            //   dx  += Matmul(dy, W.T)
            //       +  Matmul(Matmul(dy_sig_sc, B.T), A.T)
            //   dW  += Matmul(x.T, dy)
            //   dA  += Matmul(Matmul(x.T, dy_sig_sc), B.T)
            //   dB  += Matmul(xa.T, dy_sig_sc)
            //   dgate += (dy * xab * sig_prime, summed over every dimension
            //            but the last) * scale
            //
            // Load-bearing:
            //   - dy_sig is elementwise Mul with broadcast, NOT Matmul.
            //   - dgate, dW, dA and dB are summed over x's leading
            //     dimensions (`reduce_to`), as in the LoRA rule above.
            //   - scale is applied once (into dy_sig_sc) and reused.
            if let PrimalOp::FusedGatedLoraMatmul { scale, .. } = op.op {
                let x = op.inputs[0];
                let w = op.inputs[1];
                let a = op.inputs[2];
                let b_in = op.inputs[3];
                let gate = op.inputs[4];
                let dy = output_bar;

                let sig = self.emit_op(PrimalOp::Sigmoid, vec![gate]);
                let one = self.emit_constant(1.0);
                let one_minus_sig = self.emit_op(PrimalOp::Sub, vec![one, sig]);
                let sig_prime = self.emit_op(PrimalOp::Mul, vec![sig, one_minus_sig]);
                let xa = self.emit_op(PrimalOp::Matmul, vec![x, a]);
                let xab = self.emit_op(PrimalOp::Matmul, vec![xa, b_in]);

                let dy_sig = self.emit_op(PrimalOp::Mul, vec![dy, sig]);
                let scale_c = self.emit_constant(scale as f64);
                let dy_sig_sc = self.emit_op(PrimalOp::Mul, vec![dy_sig, scale_c]);

                let x_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![x]);
                let dw = self.emit_op(PrimalOp::Matmul, vec![x_t, dy]);
                let dw = self.reduce_to(dw, w);
                self.accumulate_adjoint(w, dw);

                let b_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![b_in]);
                let xt_dysigsc = self.emit_op(PrimalOp::Matmul, vec![x_t, dy_sig_sc]);
                let da = self.emit_op(PrimalOp::Matmul, vec![xt_dysigsc, b_t]);
                let da = self.reduce_to(da, a);
                self.accumulate_adjoint(a, da);

                let xa_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![xa]);
                let db = self.emit_op(PrimalOp::Matmul, vec![xa_t, dy_sig_sc]);
                let db = self.reduce_to(db, b_in);
                self.accumulate_adjoint(b_in, db);

                let w_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![w]);
                let dx_base = self.emit_op(PrimalOp::Matmul, vec![dy, w_t]);
                let dy_sig_sc_bt = self.emit_op(PrimalOp::Matmul, vec![dy_sig_sc, b_t]);
                let a_t = self.emit_op(PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX }, vec![a]);
                let dx_adapter = self.emit_op(PrimalOp::Matmul, vec![dy_sig_sc_bt, a_t]);
                let dx = self.emit_op(PrimalOp::Add, vec![dx_base, dx_adapter]);
                self.accumulate_adjoint(x, dx);

                let dy_xab = self.emit_op(PrimalOp::Mul, vec![dy, xab]);
                let dy_xab_sp = self.emit_op(PrimalOp::Mul, vec![dy_xab, sig_prime]);
                let reduced = self.reduce_to(dy_xab_sp, gate);
                let dgate = self.emit_op(PrimalOp::Mul, vec![reduced, scale_c]);
                self.accumulate_adjoint(gate, dgate);
                continue;
            }

            let input_adjoints = apply_ad_rule(op, output_bar);

            for InputAdjoint { input_var, expr } in input_adjoints {
                let adj_val = self.lower_adjoint_expr(expr);
                self.accumulate_adjoint(input_var, adj_val);
            }
        }

        // Build var_types for the adjoint graph from its ops. A number or a
        // list the forward pass made (the 2 of `x * 2`, a norm's run-time eps)
        // keeps its type: untyped, it would lower as a tensor pointer.
        let mut adjoint_var_types = HashMap::new();
        for op in &self.adjoint_ops {
            for v in op.inputs.iter().filter(|&&v| !self.is_tensor_var(v)) {
                adjoint_var_types.insert(*v, self.primal_var_types[v]);
            }
            let ty = result_type(op, &adjoint_var_types);
            adjoint_var_types.insert(op.result, ty);
        }
        WengertList {
            ops: self.adjoint_ops.clone(),
            output: loss_bar,
            var_names: HashMap::new(),
            var_types: adjoint_var_types,
        }
    }

    /// Emit a single intermediate op and return its result VarId.
    fn emit_op(&mut self, op: PrimalOp, inputs: Vec<VarId>) -> VarId {
        let result = self.next_var();
        let op_id = self.next_op();
        self.adjoint_ops.push(WengertOp {
            id: op_id,
            result,
            op,
            inputs,
            saved_for_backward: false,
            checkpointed: false,
        });
        result
    }

    /// Emit a constant value and return its VarId.
    fn emit_constant(&mut self, value: f64) -> VarId {
        self.emit_op(PrimalOp::Constant(value), vec![])
    }

    /// A norm backward's eps operand: the constant, or the forward's run-time
    /// scalar operand itself (a binary op promotes it to its partner's dtype).
    fn eps_operand(&mut self, eps: NormEps) -> VarId {
        match eps {
            NormEps::Const(v) => self.emit_constant(v),
            NormEps::Var(v) => v,
        }
    }

    /// A fused norm-backward passthrough: `<base>:<eps bits>` for a constant,
    /// `<base>:var` with the eps var appended as the last input otherwise
    /// (wengert_lower reads it back from the name or that input).
    fn emit_eps_passthrough(&mut self, base: &str, eps: NormEps, mut inputs: Vec<VarId>) -> VarId {
        let name = match eps {
            NormEps::Const(v) => format!("{base}:{}", v.to_bits()),
            NormEps::Var(v) => {
                inputs.push(v);
                format!("{base}:var")
            }
        };
        self.emit_op(PrimalOp::Passthrough(name), inputs)
    }

    /// Whether a primal var lowers to a tensor handle. A float literal lowers
    /// to a raw `f64` and a shape subscript to an `i64`; an untyped var lowers
    /// as a tensor.
    fn is_tensor_var(&self, v: VarId) -> bool {
        self.primal_var_types
            .get(&v)
            .is_none_or(|t| *t == WengertType::Tensor)
    }

    /// `grad` summed over whatever dims `target` was broadcast along, so it
    /// has `target`'s shape (the runtime returns `grad` itself when nothing
    /// was broadcast). A non-tensor target has no shape and was never
    /// broadcast; its adjoint is `grad`.
    fn reduce_to(&mut self, grad: VarId, target: VarId) -> VarId {
        if !self.is_tensor_var(target) {
            return grad;
        }
        self.emit_op(PrimalOp::Passthrough("reduce_to_shape".into()), vec![grad, target])
    }

    /// `grad` broadcast to `target`'s shape and materialized: the adjoint of
    /// a full reduction, as the tape's `SumReduce`/`MeanReduce` backward
    /// builds it.
    fn expand_like(&mut self, grad: VarId, target: VarId) -> VarId {
        let shape = self.emit_op(PrimalOp::Passthrough("shape".into()), vec![target]);
        let view = self.emit_op(PrimalOp::Passthrough("expand".into()), vec![grad, shape]);
        self.emit_op(PrimalOp::Passthrough("contiguous".into()), vec![view])
    }

    /// The adjoint of a reduction over `dim` (keepdim off): `grad` with the
    /// reduced dim re-inserted at `dim`, expanded to `input`'s shape.
    fn unreduce_dim(&mut self, grad: VarId, input: VarId, dim: i64) -> VarId {
        let kept = self.emit_op(
            PrimalOp::Passthrough(format!("{UNSQUEEZE_AT_PREFIX}{dim}")),
            vec![grad, input],
        );
        self.expand_like(kept, input)
    }

    /// `x` summed along `dim` with the dim kept (size 1), for a backward that
    /// broadcasts it straight back. `sum_keepdim_last` for the last dim.
    fn sum_keepdim(&mut self, x: VarId, dim: i64) -> VarId {
        let name = if dim == -1 {
            "sum_keepdim_last".to_string()
        } else {
            format!("{SUM_KEEPDIM_AT_PREFIX}{dim}")
        };
        self.emit_op(PrimalOp::Passthrough(name), vec![x])
    }

    fn lower_adjoint_expr(&mut self, expr: AdjointExpr) -> VarId {
        // Identity: pass-through, no op needed
        if let AdjointExpr::Identity(v) = expr {
            return v;
        }

        match expr {
            AdjointExpr::Identity(v) => {
                // Gradient passes through unchanged — emit a "copy" op
                // so the VarId gets registered in the var_map during lowering.
                self.emit_op(PrimalOp::Broadcast, vec![v])
            }

            // --- Simple pass-through ops (single instruction, mathematically correct) ---
            AdjointExpr::Negate(v) => self.emit_op(PrimalOp::Neg, vec![v]),
            AdjointExpr::MulElementwise(grad, other, target) => {
                // Broadcast-aware backward for elementwise multiply.
                // The raw product `grad * other` carries the broadcast output
                // shape; the gradient accumulating into `target` must be
                // reduced (summed) over any broadcast axes so it matches
                // target's storage shape. Mirrors the broadcast-correct
                // sibling arms MatmulTransposeRight, Expand/ReduceToShape,
                // and the RMSNorm dgamma path.
                let raw = self.emit_op(PrimalOp::Mul, vec![grad, other]);
                self.reduce_to(raw, target)
            }
            AdjointExpr::MatmulTransposeLeft(grad, b, a) => {
                // d_loss/d_A = grad @ B^T (transpose last two dims for N-D support),
                // summed over any batch dims a 2-D A was broadcast across.
                let b_t = self.emit_op(
                    PrimalOp::Transpose {
                        dim0: usize::MAX - 1,
                        dim1: usize::MAX,
                    },
                    vec![b],
                );
                let raw_grad = self.emit_op(PrimalOp::Matmul, vec![grad, b_t]);
                self.reduce_to(raw_grad, a)
            }
            AdjointExpr::MatmulTransposeRight(a, grad, b) => {
                // d_loss/d_B = A^T @ grad (transpose last two dims for N-D support)
                // When the forward matmul broadcasts (A has more dims than B),
                // the gradient must be summed over the extra batch dimensions
                // so it matches B's shape.
                let a_t = self.emit_op(
                    PrimalOp::Transpose {
                        dim0: usize::MAX - 1,
                        dim1: usize::MAX,
                    },
                    vec![a],
                );
                let raw_grad = self.emit_op(PrimalOp::Matmul, vec![a_t, grad]);
                // Reduce to match B's shape: nsl_tensor_reduce_to_shape(raw_grad, B)
                self.emit_op(
                    PrimalOp::Passthrough("reduce_to_shape".into()),
                    vec![raw_grad, b],
                )
            }
            AdjointExpr::Scale(v, s) => {
                let scale = self.emit_constant(s);
                self.emit_op(PrimalOp::Mul, vec![v, scale])
            }
            AdjointExpr::Broadcast(v) => self.emit_op(PrimalOp::Broadcast, vec![v]),
            AdjointExpr::MeanBackward(v, input, result) => {
                let scaled =
                    self.emit_op(PrimalOp::Passthrough("mean_grad_scale".into()), vec![v, input, result]);
                self.expand_like(scaled, input)
            }
            AdjointExpr::SumDimBackward(v, input, dim) => self.unreduce_dim(v, input, dim),
            AdjointExpr::MeanDimBackward(v, input, result, dim) => {
                let scaled =
                    self.emit_op(PrimalOp::Passthrough("mean_grad_scale".into()), vec![v, input, result]);
                self.unreduce_dim(scaled, input, dim)
            }
            AdjointExpr::ExpandLike(v, input) => self.expand_like(v, input),
            AdjointExpr::ScaleBroadcast(v, n) => {
                let scale = self.emit_constant(n);
                let scaled = self.emit_op(PrimalOp::Mul, vec![v, scale]);
                self.emit_op(PrimalOp::Broadcast, vec![scaled])
            }
            AdjointExpr::Transpose(v, d0, d1) => {
                self.emit_op(PrimalOp::Transpose { dim0: d0, dim1: d1 }, vec![v])
            }
            AdjointExpr::ReshapeLike(v, target) => {
                let shape = self.emit_op(PrimalOp::Passthrough("shape".into()), vec![target]);
                self.emit_op(PrimalOp::Passthrough("reshape".into()), vec![v, shape])
            }
            // --- Expand backward: sum-reduce gradient over broadcast-expanded dims ---
            AdjointExpr::ReduceToShape(grad, target) => self.reduce_to(grad, target),
            // Reduce first: when the operand was broadcast the negation then
            // runs on the smaller tensor, and negation is exact either way.
            AdjointExpr::NegReduceToShape(grad, target) => {
                let reduced = self.reduce_to(grad, target);
                self.emit_op(PrimalOp::Neg, vec![reduced])
            }

            // --- Exp backward: d(exp(x))/dx = exp(x) = y. grad * y (correct as-is) ---
            AdjointExpr::ExpBackward(y_bar, y) => self.emit_op(PrimalOp::Mul, vec![y_bar, y]),
            AdjointExpr::CosBackward(y_bar, x) => {
                let sin_x = self.emit_op(PrimalOp::Passthrough("sin".into()), vec![x]);
                let prod = self.emit_op(PrimalOp::Mul, vec![y_bar, sin_x]);
                self.emit_op(PrimalOp::Neg, vec![prod])
            }
            AdjointExpr::SinBackward(y_bar, x) => {
                let cos_x = self.emit_op(PrimalOp::Passthrough("cos".into()), vec![x]);
                self.emit_op(PrimalOp::Mul, vec![y_bar, cos_x])
            }

            // --- ReLU backward: grad * (x <= 0 ? 0 : 1), NOT grad * x ---
            // So a NaN input passes the gradient, as the tape's and PyTorch's
            // do: a diverged value is not dropped from it.
            AdjointExpr::ReluBackward(y_bar, x) => {
                let zero = self.emit_constant(0.0);
                let cond = self.emit_op(PrimalOp::Condition(CompareKind::NotLtEq), vec![x, zero]);
                self.emit_op(PrimalOp::Select, vec![cond, y_bar, zero])
            }

            // --- Sigmoid backward: grad * σ(x) * (1 - σ(x)), where y = σ(x) ---
            // Fused (Milestone C · p4 slice 3): the three-op expansion (Sub, Mul,
            // Mul → three kernels + two intermediates) collapses to a single
            // `nsl_tensor_sigmoid_backward(grad, y)` launch, BIT-EXACT with the
            // decomposed path — see `nsl_sigmoid_backward_srcad_f32`.
            AdjointExpr::SigmoidBackward(y_bar, y) => {
                self.emit_op(PrimalOp::Passthrough("sigmoid_backward".into()), vec![y_bar, y])
            }

            // --- Tanh backward: grad * (1 - tanh²(x)), where y = tanh(x) ---
            // Fused (Milestone C · p4 slice 3): the three-op expansion (Mul, Sub,
            // Mul) collapses to a single `nsl_tensor_tanh_backward(grad, y)`
            // launch, BIT-EXACT with the decomposed path (LOAD-BEARING `.rn`
            // blocks the y*y→1-y*y fma-contraction) — see
            // `nsl_tanh_backward_srcad_f32`.
            AdjointExpr::TanhBackward(y_bar, y) => {
                self.emit_op(PrimalOp::Passthrough("tanh_backward".into()), vec![y_bar, y])
            }

            // --- Log backward: grad / x (correct as-is) ---
            AdjointExpr::LogBackward(y_bar, x) => self.emit_op(PrimalOp::Div, vec![y_bar, x]),

            // --- Sqrt backward: grad / (2 * sqrt(x)), where y = sqrt(x) ---
            AdjointExpr::SqrtBackward(y_bar, y) => {
                let two = self.emit_constant(2.0);
                let two_y = self.emit_op(PrimalOp::Mul, vec![two, y]);
                self.emit_op(PrimalOp::Div, vec![y_bar, two_y])
            }

            // --- Div numerator backward: d(a/b)/da = 1/b, so grad / b ---
            AdjointExpr::DivNumeratorBackward(y_bar, b, a) => {
                let raw = self.emit_op(PrimalOp::Div, vec![y_bar, b]);
                self.reduce_to(raw, a)
            }

            // --- Div denominator backward: d(a/b)/db = -a/b², so grad * (-a/b²) ---
            AdjointExpr::DivDenominatorBackward(y_bar, a, b) => {
                let b_sq = self.emit_op(PrimalOp::Mul, vec![b, b]);
                let a_over_b_sq = self.emit_op(PrimalOp::Div, vec![a, b_sq]);
                let neg = self.emit_op(PrimalOp::Neg, vec![a_over_b_sq]);
                let raw = self.emit_op(PrimalOp::Mul, vec![y_bar, neg]);
                self.reduce_to(raw, b)
            }

            // --- Select backward (control flow) ---
            AdjointExpr::SelectTrue(y_bar, cond) => {
                let zero = self.emit_constant(0.0);
                self.emit_op(PrimalOp::Select, vec![cond, y_bar, zero])
            }
            AdjointExpr::SelectFalse(y_bar, cond) => {
                let zero = self.emit_constant(0.0);
                self.emit_op(PrimalOp::Select, vec![cond, zero, y_bar])
            }

            // =================================================================
            // Compound backward rules — multi-instruction lowerings
            // =================================================================

            // --- GELU backward: grad * gelu'(x) ---
            // Fused (Milestone C · p4 GELU fix): a single
            // `nsl_tensor_gelu_backward(grad, x)` launch computing the derivative
            // of the forward: the tanh approximation, on every device, the
            // same derivative tape AD uses.
            //
            // The previous 7-op expansion here was numerically WRONG: its
            // internal temp `kx = Mul(1.702, x)` had refcount 1, and the
            // expansion's own `Sigmoid(kx)` FBIP-mutated it in place during the
            // adjoint pass (where the in-place-suppression guard is deliberately
            // clear), so the later `Mul(kx, 1−s)` read σ(kx) and the result was
            // s·(1+s·(1−s)) — 0.625 instead of 0.5 at x=0. This was the ONLY
            // adjoint expansion creating an internal temp that is consumed by an
            // FBIP-capable unary op and then read again; do not reintroduce that
            // pattern (fuse instead, or keep temps single-use).
            AdjointExpr::GeluBackward(y_bar, x) => {
                self.emit_op(PrimalOp::Passthrough("gelu_backward".into()), vec![y_bar, x])
            }

            // --- SiLU backward: d/dx[x * σ(x)] = σ(x) * (1 + x * (1 - σ(x))) ---
            // Fused (Milestone C · p4 slice 2): the six-op expansion below
            // (Sigmoid, Sub, Mul, Add, Mul, Mul → six kernels + five
            // intermediates) collapses to a single `nsl_tensor_silu_backward`
            // launch. The runtime kernel reproduces this exact operation order,
            // so it is BIT-EXACT with the decomposed path — see
            // `nsl_tensor_silu_backward` / `nsl_silu_backward_srcad_f32`.
            AdjointExpr::SiluBackward(y_bar, x) => {
                self.emit_op(PrimalOp::Passthrough("silu_backward".into()), vec![y_bar, x])
            }
            AdjointExpr::FakeQuantBackward {
                y_bar,
                x,
                mode,
                group_size,
                clip_grad,
            } => self.emit_op(
                PrimalOp::FakeQuantBackward {
                    mode,
                    group_size,
                    clip_grad,
                },
                vec![y_bar, x],
            ),

            // --- The fused SwiGLU's two adjoints (`fuse_swiglu_forward`) ---
            // The gate's is the op the gate-pair peephole emits for the
            // unfused graph (`fuse_swiglu_gate_backward`): the same value.
            // The up operand's is `grad * silu(gate)`, the unfused
            // `MulElementwise(grad, silu(gate), up)` without the stored silu;
            // reduced to `up`'s shape as that one was.
            AdjointExpr::SwigluGateBackward(y_bar, up, gate) => {
                self.emit_op(PrimalOp::Passthrough("swiglu_gate_backward".into()), vec![y_bar, up, gate])
            }
            AdjointExpr::SwigluUpBackward(y_bar, gate, up) => {
                let raw = self.emit_op(PrimalOp::Passthrough("swiglu_up_backward".into()), vec![y_bar, gate]);
                self.reduce_to(raw, up)
            }

            // --- Abs backward: grad * sign(x) ---
            AdjointExpr::SignMul(y_bar, x) => {
                let zero = self.emit_constant(0.0);
                let pos_cond = self.emit_op(PrimalOp::Condition(CompareKind::Gt), vec![x, zero]);
                let one = self.emit_constant(1.0);
                let neg_one = self.emit_constant(-1.0);
                // sign(0) = 0, as the tape has it: a two-way select gave
                // d|x|/dx = -1 at exactly zero, so an L1 penalty pushed every
                // zero parameter up by lr * lambda per step.
                let zero_again = self.emit_constant(0.0);
                let neg_cond = self.emit_op(PrimalOp::Condition(CompareKind::Lt), vec![x, zero_again]);
                let zero_val = self.emit_constant(0.0);
                let neg_or_zero = self.emit_op(PrimalOp::Select, vec![neg_cond, neg_one, zero_val]);
                let sign = self.emit_op(PrimalOp::Select, vec![pos_cond, one, neg_or_zero]);
                self.emit_op(PrimalOp::Mul, vec![y_bar, sign])
            }

            // --- Clamp backward: grad * (min < x < max) ---
            // At a bound the gradient is 0, as the tape's and PyTorch's is.
            AdjointExpr::ClampBackward(y_bar, x, min, max) => {
                let zero = self.emit_constant(0.0);
                let min_val = self.emit_constant(min);
                let max_val = self.emit_constant(max);
                let above_min = self.emit_op(PrimalOp::Condition(CompareKind::Gt), vec![x, min_val]);
                let below_max = self.emit_op(PrimalOp::Condition(CompareKind::Lt), vec![x, max_val]);
                let pass_if_below = self.emit_op(PrimalOp::Select, vec![below_max, y_bar, zero]);
                self.emit_op(PrimalOp::Select, vec![above_min, pass_if_below, zero])
            }

            // --- Softmax backward: s * (grad - dot(grad, s)) where s = softmax output ---
            // The sum along the last dimension (the softmax axis) is emitted
            // as sum_keepdim_last which resolves at lowering time to
            // nsl_tensor_sum_dim(input, ndim-1, keepdim=1). Using keepdim=1
            // preserves the trailing dimension as size-1, so the subsequent
            // Sub broadcasts naturally (e.g. [B,nh,S,1] against [B,nh,S,S]).
            // A softmax over another dim sums along THAT dim (`sum_keepdim`);
            // summing the last one regardless was the `softmax(x, 0)` bug.
            AdjointExpr::SoftmaxBackward(y_bar, y, dim) => {
                let dot = self.emit_op(PrimalOp::Mul, vec![y_bar, y]);
                let dot_sum = self.sum_keepdim(dot, dim);
                let diff = self.emit_op(PrimalOp::Sub, vec![y_bar, dot_sum]);
                self.emit_op(PrimalOp::Mul, vec![y, diff])
            }

            // --- LogSoftmax backward: grad - exp(y) * sum(grad) ---
            // Same keepdim-sum pattern as softmax backward.
            AdjointExpr::LogSoftmaxBackward(y_bar, y, dim) => {
                let exp_y = self.emit_op(PrimalOp::Exp, vec![y]);
                let grad_sum = self.sum_keepdim(y_bar, dim);
                let correction = self.emit_op(PrimalOp::Mul, vec![exp_y, grad_sum]);
                self.emit_op(PrimalOp::Sub, vec![y_bar, correction])
            }

            // --- LayerNorm backward: dx = rstd * (grad - mean(grad) - x_hat * mean(grad * x_hat)) ---
            // Recomputes mean/rstd from input (not op.result) for correctness.
            // Every Mean{dim} reduction MUST be followed by Broadcast before use in
            // Sub/Mul with full-shape tensors to avoid shape mismatch.
            AdjointExpr::LayerNormBackward(y_bar, x, gamma, eps_val) => {
                // The input gradient of `gamma * x_hat + beta` is the plain
                // normalization backward of `grad * gamma`; leaving gamma out
                // was right only for gamma = 1.
                let y_bar = match gamma {
                    Some(g) => self.emit_op(PrimalOp::Mul, vec![y_bar, g]),
                    None => y_bar,
                };
                // Recompute mean and rstd from input (standard approach, matches PyTorch).
                // All mean_keepdim_last calls reduce the last dim with keepdim=1,
                // so the result broadcasts naturally against the full-shape tensors
                // (e.g. [B,S,1] against [B,S,D]). No Broadcast op needed.
                let mean = self.emit_op(PrimalOp::Passthrough("mean_keepdim_last".into()), vec![x]);
                let x_centered = self.emit_op(PrimalOp::Sub, vec![x, mean]);
                let x_sq = self.emit_op(PrimalOp::Mul, vec![x_centered, x_centered]);
                let var = self.emit_op(PrimalOp::Passthrough("mean_keepdim_last".into()), vec![x_sq]);
                let eps = self.eps_operand(eps_val);
                let var_eps = self.emit_op(PrimalOp::Add, vec![var, eps]);
                let std = self.emit_op(PrimalOp::Sqrt, vec![var_eps]);
                let one = self.emit_constant(1.0);
                let rstd = self.emit_op(PrimalOp::Div, vec![one, std]);
                let x_hat = self.emit_op(PrimalOp::Mul, vec![x_centered, rstd]);
                // Compute gradient corrections
                let mean_grad = self.emit_op(PrimalOp::Passthrough("mean_keepdim_last".into()), vec![y_bar]);
                let grad_x_hat = self.emit_op(PrimalOp::Mul, vec![y_bar, x_hat]);
                let mean_gxh = self.emit_op(PrimalOp::Passthrough("mean_keepdim_last".into()), vec![grad_x_hat]);
                let correction = self.emit_op(PrimalOp::Mul, vec![x_hat, mean_gxh]);
                let t1 = self.emit_op(PrimalOp::Sub, vec![y_bar, mean_grad]);
                let t2 = self.emit_op(PrimalOp::Sub, vec![t1, correction]);
                self.emit_op(PrimalOp::Mul, vec![t2, rstd])
            }

            // --- BatchNorm backward: same structure as LayerNorm but over batch dim (dim=0) ---
            // Recomputes mean/rstd from input for correctness.
            // Every Mean{dim} reduction MUST be followed by Broadcast before use in
            // Sub/Mul with full-shape tensors to avoid shape mismatch.
            AdjointExpr::BatchNormBackward(y_bar, x, _mean_unused, _rstd_unused, eps_val) => {
                // Recompute mean and rstd from input over batch dimension
                let mean = self.emit_op(PrimalOp::Mean { dim: Some(0) }, vec![x]);
                let mean_bc = self.emit_op(PrimalOp::Broadcast, vec![mean]);
                let x_centered = self.emit_op(PrimalOp::Sub, vec![x, mean_bc]);
                let x_sq = self.emit_op(PrimalOp::Mul, vec![x_centered, x_centered]);
                let var = self.emit_op(PrimalOp::Mean { dim: Some(0) }, vec![x_sq]);
                let eps = self.emit_constant(eps_val);
                let var_eps = self.emit_op(PrimalOp::Add, vec![var, eps]);
                let std = self.emit_op(PrimalOp::Sqrt, vec![var_eps]);
                let one = self.emit_constant(1.0);
                let rstd = self.emit_op(PrimalOp::Div, vec![one, std]);
                let rstd_bc = self.emit_op(PrimalOp::Broadcast, vec![rstd]);
                let x_hat = self.emit_op(PrimalOp::Mul, vec![x_centered, rstd_bc]);
                // Compute gradient corrections
                let mean_grad = self.emit_op(PrimalOp::Mean { dim: Some(0) }, vec![y_bar]);
                let mean_grad_bc = self.emit_op(PrimalOp::Broadcast, vec![mean_grad]);
                let grad_x_hat = self.emit_op(PrimalOp::Mul, vec![y_bar, x_hat]);
                let mean_gxh = self.emit_op(PrimalOp::Mean { dim: Some(0) }, vec![grad_x_hat]);
                let mean_gxh_bc = self.emit_op(PrimalOp::Broadcast, vec![mean_gxh]);
                let correction = self.emit_op(PrimalOp::Mul, vec![x_hat, mean_gxh_bc]);
                let t1 = self.emit_op(PrimalOp::Sub, vec![y_bar, mean_grad_bc]);
                let t2 = self.emit_op(PrimalOp::Sub, vec![t1, correction]);
                self.emit_op(PrimalOp::Mul, vec![t2, rstd_bc])
            }

            // --- RMSNorm gamma backward: grad * (x / rms) ---
            //
            // RMSNorm's forward is `y = gamma * x / rms` where
            // `rms = sqrt(mean(x^2) + eps)` over the LAST dim.  Unlike
            // LayerNorm, RMSNorm does NOT subtract the per-row mean from x.
            //
            // Therefore dgamma[d] = sum_i (dy[i,d] * x[i,d] / rms[i]).
            //
            // Using `NormGammaBackward`'s `(x - mean(x)) / std` formulation
            // here would yield dgamma = 0 whenever every row of x is constant
            // (e.g. the all-ones smoke input), silently masking the real
            // gradient.  That bug surfaced as "w_norm delta = 0" in the
            // end-to-end CSHA GPU smoke on 2026-04-16.
            AdjointExpr::RmsNormGammaBackward(y_bar, x, eps_val, weight) => {
                // P5 item 20 slice A: fused single-op path (two deterministic
                // GPU launches inside the FFI, no [rows, cols] temporaries),
                // opt-in behind the same flag as the dx fusion. eps rides as in
                // the dx path (`emit_eps_passthrough`); `weight` supplies the
                // output shape.
                if self.fuse_rmsnorm_backward {
                    return self.emit_eps_passthrough(
                        "rmsnorm_dgamma_backward",
                        eps_val,
                        vec![y_bar, x, weight],
                    );
                }
                // Recompute rms = sqrt(mean(x^2) + eps) over the last dim,
                // keepdim so it broadcasts against x.
                let x_sq = self.emit_op(PrimalOp::Mul, vec![x, x]);
                let mean_sq = self.emit_op(
                    PrimalOp::Passthrough("mean_keepdim_last".into()),
                    vec![x_sq],
                );
                let eps = self.eps_operand(eps_val);
                let ms_eps = self.emit_op(PrimalOp::Add, vec![mean_sq, eps]);
                let rms = self.emit_op(PrimalOp::Sqrt, vec![ms_eps]);
                // x_hat = x / rms (elementwise, with rms broadcasting along
                // the last dim from shape [..., 1] to [..., D]).
                let x_hat = self.emit_op(PrimalOp::Div, vec![x, rms]);
                // dgamma = reduce_to_shape(y_bar * x_hat, weight).
                let grad_x_hat = self.emit_op(PrimalOp::Mul, vec![y_bar, x_hat]);
                self.emit_op(
                    PrimalOp::Passthrough("reduce_to_shape".into()),
                    vec![grad_x_hat, weight],
                )
            }

            // --- RMSNorm INPUT backward (correct, NO mean-subtract) ---
            // y = gamma * x / rms, rms = sqrt(mean(x²)+eps) over the last dim.
            //   dx_j = g_j·ȳ_j/rms − x_j·mean_k(ȳ_k·g_k·x_k)/rms³
            // (mean = Σ/N, so mean(ȳ·g·x)/rms³ == Σ(ȳ·g·x)/(N·rms³).) All
            // reductions are keepdim over the last dim so the [.,1] results
            // broadcast against the full-shape tensors — no Broadcast op needed.
            AdjointExpr::RmsNormInputBackward(y_bar, x, gamma, eps_val) => {
                // Item 9: fused single-op path (native GPU kernel / CPU ref),
                // opt-in — collapses the ~11-op decomposition below into one
                // `nsl_rmsnorm_dx_backward` launch. A constant eps rides
                // bit-exact in the passthrough name (wengert_lower parses it
                // back to f64); a run-time eps is the last input.
                if self.fuse_rmsnorm_backward {
                    return self.emit_eps_passthrough(
                        "rmsnorm_dx_backward",
                        eps_val,
                        vec![y_bar, x, gamma],
                    );
                }
                let x_sq = self.emit_op(PrimalOp::Mul, vec![x, x]);
                let mean_sq =
                    self.emit_op(PrimalOp::Passthrough("mean_keepdim_last".into()), vec![x_sq]);
                let eps = self.eps_operand(eps_val);
                let ms_eps = self.emit_op(PrimalOp::Add, vec![mean_sq, eps]);
                let rms = self.emit_op(PrimalOp::Sqrt, vec![ms_eps]);
                // g·ȳ (gamma [D] broadcasts against ȳ [.,D], as in the forward).
                let gyb = self.emit_op(PrimalOp::Mul, vec![y_bar, gamma]);
                let term1 = self.emit_op(PrimalOp::Div, vec![gyb, rms]);
                // mean_k(ȳ_k·g_k·x_k) over the last dim.
                let ygx = self.emit_op(PrimalOp::Mul, vec![gyb, x]);
                let mean_ygx =
                    self.emit_op(PrimalOp::Passthrough("mean_keepdim_last".into()), vec![ygx]);
                let rms_sq = self.emit_op(PrimalOp::Mul, vec![rms, rms]);
                let rms_cubed = self.emit_op(PrimalOp::Mul, vec![rms_sq, rms]);
                let coeff = self.emit_op(PrimalOp::Div, vec![mean_ygx, rms_cubed]);
                let term2 = self.emit_op(PrimalOp::Mul, vec![x, coeff]);
                self.emit_op(PrimalOp::Sub, vec![term1, term2])
            }

            // --- LayerNorm / BatchNorm gamma backward: grad * x_hat ---
            // Recomputes x_hat = (x - mean) / std from input to get the correct
            // normalized values (NOT the output, which is gamma * x_hat + beta).
            AdjointExpr::NormGammaBackward(y_bar, x, eps_val, dim, weight) => {
                // When dim == -1 (LayerNorm/RMSNorm), use keepdim variants for
                // correct broadcasting. When dim == 0 (BatchNorm), the standard
                // Mean + Broadcast(clone) pattern works because reducing dim=0
                // of [B,D] gives [D] which broadcasts as [1,D] → [B,D].
                let (mean_op, use_broadcast) = if dim == -1 {
                    (PrimalOp::Passthrough("mean_keepdim_last".into()), false)
                } else {
                    (PrimalOp::Mean { dim: Some(dim) }, true)
                };
                let mean = self.emit_op(mean_op.clone(), vec![x]);
                let mean_val = if use_broadcast {
                    self.emit_op(PrimalOp::Broadcast, vec![mean])
                } else {
                    mean
                };
                let x_centered = self.emit_op(PrimalOp::Sub, vec![x, mean_val]);
                let x_sq = self.emit_op(PrimalOp::Mul, vec![x_centered, x_centered]);
                let var = self.emit_op(mean_op, vec![x_sq]);
                let eps = self.eps_operand(eps_val);
                let var_eps = self.emit_op(PrimalOp::Add, vec![var, eps]);
                let std = self.emit_op(PrimalOp::Sqrt, vec![var_eps]);
                let one = self.emit_constant(1.0);
                let rstd = self.emit_op(PrimalOp::Div, vec![one, std]);
                let rstd_val = if use_broadcast {
                    self.emit_op(PrimalOp::Broadcast, vec![rstd])
                } else {
                    rstd
                };
                let x_hat = self.emit_op(PrimalOp::Mul, vec![x_centered, rstd_val]);
                // dgamma = reduce_to_shape(grad * x_hat, weight)
                // The weight has shape [last_dim], so we sum over all dims except the last.
                // Using reduce_to_shape handles arbitrary input ndim.
                let grad_x_hat = self.emit_op(PrimalOp::Mul, vec![y_bar, x_hat]);
                self.emit_op(
                    PrimalOp::Passthrough("reduce_to_shape".into()),
                    vec![grad_x_hat, weight],
                )
            }

            // --- Dropout backward: grad * mask * (1/(1-p)) ---
            // One op that redraws the mask from the forward's key, or (the
            // NSL_DROPOUT_REGEN=0 kill switch) the stored mask's two
            // multiplies. Both compute (grad * m) * f32(1/(1-p)).
            AdjointExpr::DropoutBackward(y_bar, mask, p) => {
                if dropout_regen_enabled() {
                    self.emit_op(
                        PrimalOp::Passthrough(dropout_backward_name(p)),
                        vec![y_bar, mask],
                    )
                } else {
                    let masked = self.emit_op(PrimalOp::Mul, vec![y_bar, mask]);
                    let inv_keep = self.emit_constant(1.0 / (1.0 - p));
                    self.emit_op(PrimalOp::Mul, vec![masked, inv_keep])
                }
            }

            // --- Embedding backward: scatter_add(grad, indices) into weight-shaped gradient ---
            // Uses dedicated runtime function that creates a zeros tensor matching
            // the weight's shape and scatter-adds gradient rows at index positions.
            AdjointExpr::EmbeddingBackward(y_bar, indices, weight) => self.emit_op(
                PrimalOp::Passthrough("embedding_backward".into()),
                vec![y_bar, indices, weight],
            ),

            // --- Gather backward: scatter_add(grad, indices, dim) ---
            // It used to emit `ScatterAdd(grad, indices)`, which lowers to the
            // EMBEDDING scatter (rows into a table sized by the largest index)
            // and never saw the input's shape.
            AdjointExpr::GatherBackward(y_bar, input, indices, dim) => self.emit_op(
                PrimalOp::Passthrough(format!("{GATHER_BACKWARD_PREFIX}{dim}")),
                vec![y_bar, input, indices],
            ),

            // --- ScatterAdd src backward: gather(grad, indices, dim) ---
            AdjointExpr::ScatterAddSrcBackward(y_bar, indices, dim) => {
                self.emit_op(PrimalOp::Gather { dim }, vec![y_bar, indices])
            }

            // --- Shape backward ops ---
            // The slice used to be the static [index, index + 1): right only
            // when every operand was one wide along `dim`.
            AdjointExpr::ConcatSplit(y_bar, dim, index, parts) => {
                let mut inputs = vec![y_bar];
                inputs.extend(parts);
                self.emit_op(
                    PrimalOp::Passthrough(format!("{CONCAT_GRAD_SLICE_PREFIX}{dim}:{index}")),
                    inputs,
                )
            }
            AdjointExpr::SplitConcat(y_bar, _dim) => {
                // Split backward = concat the gradient pieces (handled by accumulate_adjoint)
                self.emit_op(PrimalOp::Reshape { target_ndim: 0 }, vec![y_bar])
            }
            AdjointExpr::SliceBackward(y_bar, dim, start, end, orig_dim_size) => {
                // Slice backward = zero-pad grad into original shape along the sliced dim.
                // pad_before = start (zeros before the slice region)
                // pad_after = orig_dim_size - end (zeros after the slice region)
                let pad_after = orig_dim_size - end;
                self.emit_op(
                    PrimalOp::PadZero {
                        dim,
                        pad_before: start,
                        pad_after,
                    },
                    vec![y_bar],
                )
            }

            // --- Conv/Pool backward ---
            // Conv2d gradients delegate to the runtime `nsl_conv2d_*_backward`
            // FFIs, which wrap the same `conv2d_backward` kernels
            // the tape path uses — so source-AD conv gradients are byte-identical
            // to the tape gradients. `kind` selects input/weight/bias; inputs are
            // [grad_output, input, weight]. (This replaced an earlier
            // transpose+matmul lowering that was wrong for 4D convolution and was
            // subsequently turned into a hard refusal; it is now implemented.)
            //
            // Conv2d's 2-3 gradients (input/weight/bias) all reify the same
            // `grad` to the conv output shape (e.g. broadcasting a scalar
            // sum-loss gradient). Emit that reification once per (grad, input,
            // weight, stride, padding) tuple and have every sibling gradient
            // consume the shared result, instead of each independently reifying
            // (and, for a scalar gradient, allocating) its own copy. The full
            // tuple — not `grad` alone — is the key so two different-geometry
            // conv nodes sharing one upstream `grad` VarId each get their own
            // correctly shaped materialize, never a collided one.
            AdjointExpr::Conv2dBackward(kind, grad, input, weight, stride, padding) => {
                let key = ConvGradMaterializeKey {
                    grad,
                    input,
                    weight,
                    stride,
                    padding,
                };
                let materialized_grad = if let Some(&v) = self.conv_grad_materialize_cache.get(&key) {
                    v
                } else {
                    let v = self.emit_op(
                        PrimalOp::MaterializeConvOutputGrad { stride, padding },
                        vec![grad, input, weight],
                    );
                    self.conv_grad_materialize_cache.insert(key, v);
                    v
                };
                self.emit_op(
                    PrimalOp::Conv2dBackward {
                        kind,
                        stride,
                        padding,
                    },
                    vec![materialized_grad, input, weight],
                )
            }
            AdjointExpr::MaxPoolBackward(y_bar, indices) => {
                // MaxPool backward: scatter grad to argmax positions
                self.emit_op(PrimalOp::ScatterAdd { dim: 0 }, vec![y_bar, indices])
            }
            AdjointExpr::AvgPoolBackward(y_bar, pool_size) => {
                // Repeat (upsample) each element to cover the pool region,
                // then scale by 1/pool_size to distribute the gradient evenly.
                let repeated = self.emit_op(PrimalOp::Repeat { kernel: pool_size }, vec![y_bar]);
                let scale = self.emit_constant(1.0 / pool_size as f64);
                self.emit_op(PrimalOp::Mul, vec![repeated, scale])
            }

            // --- CrossEntropy backward: (softmax(logits) - one_hot(targets)) * y_bar / N ---
            // Uses dedicated runtime function that handles class-index targets
            // (not one-hot), computes softmax internally, and fuses the /N scaling.
            AdjointExpr::CrossEntropyBackward(y_bar, logits, targets) => self.emit_op(
                PrimalOp::Passthrough("cross_entropy_backward".into()),
                vec![y_bar, logits, targets],
            ),

            // --- MSE backward: d/d(diff_i) = grad_output * 2 * diff_i / N ---
            // Forward `PrimalOp::MSELoss` lowers to a global
            // `mean((pred-target)^2)`, a scalar over the N elements of the
            // BROADCAST difference. `nsl_mse_backward` returns the gradient
            // with respect to that difference, in its broadcast shape, with
            // N read at run time; each operand's adjoint is that gradient
            // summed down to the operand's own shape (negated for `target`).
            // Without the `reduce_to` on `pred`, a `pred` smaller than
            // `target` received a gradient of the wrong shape, scaled by
            // 1/numel(pred) instead of 1/N.
            AdjointExpr::MSEBackward(y_bar, pred, target) => {
                let d_diff = self.emit_op(
                    PrimalOp::Passthrough("mse_backward".into()),
                    vec![y_bar, pred, target],
                );
                self.reduce_to(d_diff, pred)
            }

            // --- L1 backward: d/d(diff_i) = grad_output * sign(diff_i) / N ---
            // Same shape as MSE: `nsl_l1_backward` returns the gradient with
            // respect to the broadcast difference.
            AdjointExpr::L1Backward(y_bar, pred, target) => {
                let d_diff = self.emit_op(
                    PrimalOp::Passthrough("l1_backward".into()),
                    vec![y_bar, pred, target],
                );
                self.reduce_to(d_diff, pred)
            }
            AdjointExpr::MSETargetBackward(y_bar, pred, target) => {
                let d_diff = self.emit_op(
                    PrimalOp::Passthrough("mse_backward".into()),
                    vec![y_bar, pred, target],
                );
                let neg = self.emit_op(PrimalOp::Neg, vec![d_diff]);
                self.reduce_to(neg, target)
            }
            AdjointExpr::L1TargetBackward(y_bar, pred, target) => {
                let d_diff = self.emit_op(
                    PrimalOp::Passthrough("l1_backward".into()),
                    vec![y_bar, pred, target],
                );
                let neg = self.emit_op(PrimalOp::Neg, vec![d_diff]);
                self.reduce_to(neg, target)
            }

            // --- Attention backward: per-component extraction from fused kernel ---
            // Each component (dQ=0, dK=1, dV=2) is extracted via a dedicated op
            // that carries the causal flag so the runtime can apply the correct mask.
            AdjointExpr::AttentionBackwardQ(y_bar, q, k, v, fwd_out, causal, scale) => self.emit_op(
                PrimalOp::FlashAttentionBackwardExtract {
                    causal,
                    component: 0,
                },
                [y_bar, q, k, v, fwd_out].into_iter().chain(scale).collect(),
            ),
            AdjointExpr::AttentionBackwardK(y_bar, q, k, v, fwd_out, causal, scale) => self.emit_op(
                PrimalOp::FlashAttentionBackwardExtract {
                    causal,
                    component: 1,
                },
                [y_bar, q, k, v, fwd_out].into_iter().chain(scale).collect(),
            ),
            AdjointExpr::AttentionBackwardV(y_bar, q, k, v, fwd_out, causal, scale) => self.emit_op(
                PrimalOp::FlashAttentionBackwardExtract {
                    causal,
                    component: 2,
                },
                [y_bar, q, k, v, fwd_out].into_iter().chain(scale).collect(),
            ),

            // PCA Stage C: packed (segment-masked) attention backward — same
            // extract pattern with the segment tensor threaded as a sixth
            // input so the lowering can reach the `_segmask` variant table
            // and the 19-arg backward FFI.
            AdjointExpr::AttentionBackwardQPacked(y_bar, q, k, v, fwd_out, seg, scale) => self.emit_op(
                PrimalOp::FlashAttentionBackwardExtractPacked { component: 0 },
                vec![y_bar, q, k, v, fwd_out, seg, scale],
            ),
            AdjointExpr::AttentionBackwardKPacked(y_bar, q, k, v, fwd_out, seg, scale) => self.emit_op(
                PrimalOp::FlashAttentionBackwardExtractPacked { component: 1 },
                vec![y_bar, q, k, v, fwd_out, seg, scale],
            ),
            AdjointExpr::AttentionBackwardVPacked(y_bar, q, k, v, fwd_out, seg, scale) => self.emit_op(
                PrimalOp::FlashAttentionBackwardExtractPacked { component: 2 },
                vec![y_bar, q, k, v, fwd_out, seg, scale],
            ),

            // CFTP §4.4 G3 (Sprint 4): fused linear-CE backward extract.
            // Lowers to a `FusedLinearCeBackwardExtract` op with the inputs
            // the wengert lowerer expects:
            //   [grad, x, W, bias, targets, fwd_result]
            AdjointExpr::FusedLinearCeBackward {
                grad,
                x,
                w,
                bias,
                targets,
                fwd_result,
                component,
                vocab_size,
                hidden_size,
                batch_size,
                seq_len,
                vocab_tile,
                ignore_index,
                has_bias,
                x_rank3,
            } => self.emit_op(
                PrimalOp::FusedLinearCeBackwardExtract {
                    component,
                    vocab_size,
                    hidden_size,
                    batch_size,
                    seq_len,
                    vocab_tile,
                    ignore_index,
                    has_bias,
                    x_rank3,
                },
                vec![grad, x, w, bias, targets, fwd_result],
            ),

            // CPKD: fused KL-CE backward extract. Lowers to a
            // `FusedKlCeBackwardExtract` op with the inputs the wengert
            // lowerer expects:
            //   [grad, x_s, W_s, bias_s, x_t, W_t, bias_t, targets, fwd_result]
            AdjointExpr::FusedKlCeBackward {
                grad,
                fwd_inputs,
                fwd_result,
                component,
                vocab_size,
                student_hidden,
                teacher_hidden,
                batch_size,
                seq_len,
                vocab_tile,
                ignore_index,
                alpha_bits,
                temperature_bits,
            } => {
                let mut inputs = Vec::with_capacity(9);
                inputs.push(grad);
                inputs.extend_from_slice(&fwd_inputs);
                inputs.push(fwd_result);
                self.emit_op(
                    PrimalOp::FusedKlCeBackwardExtract {
                        component,
                        vocab_size,
                        student_hidden,
                        teacher_hidden,
                        batch_size,
                        seq_len,
                        vocab_tile,
                        ignore_index,
                        alpha_bits,
                        temperature_bits,
                    },
                    inputs,
                )
            }

            // --- RoPE backward: apply inverse rotation (rotate by -θ) ---
            // RoPE(x, θ) = R(θ)·x, so d/dx = R(θ)^T = R(-θ).
            // Negating the input is WRONG (that's reflection, not inverse rotation).
            // Emit as RoPE with negated sin component.
            AdjointExpr::RoPEBackward(y_bar, dim) => {
                self.emit_op(PrimalOp::RoPEInverse { dim }, vec![y_bar])
            }

            // --- rope backward: one fused op, the transpose of the rotation ---
            AdjointExpr::RopeBackward(y_bar, cos, sin) => {
                self.emit_op(PrimalOp::Passthrough("rope_backward".into()), vec![y_bar, cos, sin])
            }

            // --- rotate_half backward: -rotate_half(grad) ---
            // forward: y[..h] = -x[h..], y[h..] = x[..h]
            // backward: dx[..h] = dy[h..], dx[h..] = -dy[..h]
            // which equals -rotate_half(dy). Fused as one rotate_half_neg op
            // (a permutation with a sign flip — rounding-free, so bit-exact
            // against the decomposed pair). NSL_FUSE_ROPE_NEG=0 (compile-time
            // env) restores the rotate_half + Neg pair for differential gating.
            AdjointExpr::RotateHalfBackward(y_bar) => {
                if std::env::var("NSL_FUSE_ROPE_NEG").ok().as_deref() == Some("0") {
                    let rotated = self.emit_op(
                        PrimalOp::Passthrough("rotate_half".into()),
                        vec![y_bar],
                    );
                    self.emit_op(PrimalOp::Neg, vec![rotated])
                } else {
                    self.emit_op(
                        PrimalOp::Passthrough("rotate_half_neg".into()),
                        vec![y_bar],
                    )
                }
            }
        }
    }

    fn accumulate_adjoint(&mut self, var: VarId, value: VarId) {
        if let Some(&existing) = self.adjoint_vars.get(&var) {
            let sum = self.next_var();
            let op_id = self.next_op();
            self.adjoint_ops.push(WengertOp {
                id: op_id,
                result: sum,
                op: PrimalOp::Add,
                inputs: vec![existing, value],
                saved_for_backward: false,
                checkpointed: false,
            });
            self.adjoint_vars.insert(var, sum);
        } else {
            self.adjoint_vars.insert(var, value);
        }
    }

    /// Get the adjoint variable for a primal variable (after generation).
    pub fn adjoint_of(&self, primal_var: VarId) -> Option<VarId> {
        self.adjoint_vars.get(&primal_var).copied()
    }
}

// ---------------------------------------------------------------------------
// Dead gradient elimination
// ---------------------------------------------------------------------------

/// Prune backward ops whose results are never needed by any parameter gradient.
/// P5 item 20 slice B: fuse the SwiGLU gate-gradient pair.
///
/// For `f = silu(g) * u` the adjoint contains
///     raw = Mul(y_bar, u)                              (gate-branch upstream grad)
///     t   = Passthrough("reduce_to_shape")(raw, s)     (s = silu(g))
///     dg  = Passthrough("silu_backward")(t, g)
/// (`MulElementwise` always wraps its product in `reduce_to_shape` for
/// broadcasting; a bare `t = Mul(y_bar, u)` is accepted too). When every
/// intermediate has exactly ONE reader, rewrite to
///     dg = Passthrough("swiglu_gate_backward")(y_bar, u, g)
/// and drop the Mul (and the reduce) — one launch and one full-size temporary
/// saved per SwiGLU per micro-step. The peephole used to require `t` to be
/// the Mul itself, so the `reduce_to_shape` wrapper kept it from ever
/// firing.
///
/// The reduce is an identity whenever `y_bar * u` already has `g`'s shape,
/// which is the only case the fused kernel takes. Otherwise the runtime op
/// runs the decomposed chain, reducing to `g`'s shape (`silu` is elementwise,
/// so `g` and `s` have one shape). `NSL_FUSE_SWIGLU_GATE=0` (compile-time
/// env) disables the fusion for differential gating.
///
/// BIT-EXACT: the fused kernel computes
/// `t = mul.rn(y_bar, u)` exactly as the standalone Mul kernel rounds it,
/// then runs the identical silu-backward sequence (see
/// `nsl_swiglu_gate_backward_f32` / the FFI's CPU arm).
///
/// Returns the number of pairs fused. Op ids are renumbered positionally
/// (they are positional-only at every call site — the CCR splice does the
/// same).
/// P5 slice C: fold the residual-gradient accumulate into the fused
/// RMSNorm dx op.
///
/// Residual blocks produce
///     dxv = Passthrough("rmsnorm_dx_backward:<eps>")(dy, x, gamma)
///     acc = Add(other, dxv)        (or Add(dxv, other))
/// When `dxv` has exactly ONE reader (that Add) and is not itself a needed
/// gradient, rewrite the Add into
///     acc = Passthrough("rmsnorm_dx_backward_add:<eps>")(dy, x, gamma, other)
/// and drop the dx op — one launch and one full-size temporary saved per
/// residual+norm block per micro-step. BIT-EXACT: the kernel's epilogue
/// performs the same single rn-rounded add the standalone Add kernel did,
/// and IEEE addition is commutative so both operand orders match.
///
/// Only fires when `--fuse-rmsnorm-backward` emitted the dx passthrough.
/// `NSL_FUSE_NORM_RESIDUAL=0` (compile-time env) disables the fold for
/// differential gating. Ops are renumbered positionally.
pub fn fuse_rmsnorm_dx_residual(
    ops: &mut Vec<crate::wengert::WengertOp>,
    needed: &std::collections::HashSet<crate::wengert::VarId>,
) -> usize {
    // These take a BARE `&mut Vec<WengertOp>`, and both `adjoint.ops` and
    // `primal.ops` have that type — so passing the primal here compiles, and
    // the positional renumber at the end would rewrite every primal id into
    // the adjoint half, invalidating every CSHA claim key and CCR's exemption
    // set with nothing to say so. This is the one place that slip is
    // detectable, because after the renumber the evidence is gone.
    crate::wengert::assert_ids_in_space(
        ops,
        crate::wengert::IdSpace::Adjoint,
        "source_ad::fuse_rmsnorm_dx_residual (argument)",
    );
    use crate::wengert::PrimalOp;
    use std::collections::HashMap;

    if std::env::var("NSL_FUSE_NORM_RESIDUAL").ok().as_deref() == Some("0") {
        return 0;
    }
    debug_assert!(
        !ops.iter().any(|op| matches!(op.op, PrimalOp::FreeTensor)),
        "fuse_rmsnorm_dx_residual must run before free insertion"
    );

    let mut reads: HashMap<crate::wengert::VarId, usize> = HashMap::new();
    let mut producer: HashMap<crate::wengert::VarId, usize> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        for inp in &op.inputs {
            *reads.entry(*inp).or_default() += 1;
        }
        producer.insert(op.result, i);
    }

    // A constant eps is in the name; a run-time one (`:var`) is a 4th input.
    let is_dx = |op: &crate::wengert::WengertOp| -> Option<String> {
        if let PrimalOp::Passthrough(name) = &op.op
            && let Some(suffix) = name.strip_prefix("rmsnorm_dx_backward:")
            && op.inputs.len() == if suffix == "var" { 4 } else { 3 }
        {
            return Some(suffix.to_string());
        }
        None
    };

    let mut remove: Vec<usize> = Vec::new();
    for i in 0..ops.len() {
        if !matches!(ops[i].op, PrimalOp::Add) || ops[i].inputs.len() != 2 {
            continue;
        }
        // Try each operand as the dx product (accumulate emits both orders).
        let (a, b) = (ops[i].inputs[0], ops[i].inputs[1]);
        let cand = [(a, b), (b, a)].into_iter().find_map(|(dxv, other)| {
            if reads.get(&dxv).copied() != Some(1) || needed.contains(&dxv) {
                return None;
            }
            let &j = producer.get(&dxv)?;
            if j >= i || remove.contains(&j) {
                return None;
            }
            let suffix = is_dx(&ops[j])?;
            Some((j, other, suffix))
        });
        let Some((j, other, suffix)) = cand else { continue };
        let (dy, xv, gv) = (ops[j].inputs[0], ops[j].inputs[1], ops[j].inputs[2]);
        let mut inputs = vec![dy, xv, gv, other];
        if suffix == "var" {
            inputs.push(ops[j].inputs[3]);
        }
        ops[i].op = PrimalOp::Passthrough(format!("rmsnorm_dx_backward_add:{suffix}"));
        ops[i].inputs = inputs;
        remove.push(j);
    }
    if remove.is_empty() {
        return 0;
    }
    let fused = remove.len();
    let removed: std::collections::HashSet<usize> = remove.into_iter().collect();
    let mut idx = 0;
    ops.retain(|_| {
        let keep = !removed.contains(&idx);
        idx += 1;
        keep
    });
    crate::wengert::renumber_adjoint_ops(ops);
    fused
}

/// `NSL_FUSE_DGRAD_ACCUM=0` (compile time) turns [`fuse_dgrad_accumulate`] off.
pub fn dgrad_accumulate_enabled() -> bool {
    std::env::var("NSL_FUSE_DGRAD_ACCUM").ok().as_deref() != Some("0")
}

/// Round-2 item 6, part 2: sum a value's input gradients from several GEMMs by GEMM
/// accumulation instead of separate GEMM outputs and add kernels.
///
/// A value read by several linear layers (`x -> q, k, v`; `x -> gate, up`) receives one
/// gradient per layer, accumulated as each arrives (`Add(existing, value)`), each term
/// the layer's input gradient `reduce_to_shape(Matmul(G, T(W)), x)`. Rewrite
///
/// ```text
///   g = Matmul(a, T(W))   r = reduce_to_shape(g, like)   s = Add(c, r)
///     =>  s = Passthrough("matmul_acc")(a, T(W), c)
/// ```
///
/// deleting `g` and `r`. `matmul_acc(a, b, c) = c + reduce_to_shape(a @ b, c)`: one GEMM
/// that adds `c` in its epilogue (beta = 1) where the shapes allow, the three ops
/// otherwise (`nsl_tensor_matmul_acc`). Conditions, each a real hazard:
///
/// - `g` and `r` each have one reader (they are deleted) and neither is a needed
///   parameter gradient;
/// - `W` is a parameter read through the `[-2, -1]` transpose source AD emits: this is
///   a linear layer's INPUT gradient. Weight gradients (`Matmul(T(x), G)`) belong to the
///   FASE hook and `--fuse-wgrad-accum`, and are never matched;
/// - `c` has `like`'s shape by construction: it is itself `reduce_to_shape(_, like)` for
///   the same `like`, or an earlier `matmul_acc` onto it. So `like` is not an operand
///   (CCR's shape-only read accounting is untouched; the deleted reduce was one of
///   `like`'s shape reads);
/// - the sum `s` is not a needed parameter gradient.
///
/// The latest term (`value`, operand 1) is the one folded first, so `(dv + dk) + dq`
/// becomes v's GEMM -> accumulate k -> accumulate q: the same association, so the same
/// sum (the runtime's fast path rounds `acc + c` once, as the add kernel did).
///
/// Runs on the adjoint before free insertion and before the CCR splice (`ops` must be
/// free of `FreeTensor`), so the GEMM's move from `g`'s position to the Add's crosses no
/// free of its operands. `params` holds every `Param` VarId of both tapes. Ops are
/// renumbered positionally. Returns the number of accumulations.
pub fn fuse_dgrad_accumulate(
    ops: &mut Vec<crate::wengert::WengertOp>,
    needed: &std::collections::HashSet<crate::wengert::VarId>,
    params: &std::collections::HashSet<crate::wengert::VarId>,
) -> usize {
    crate::wengert::assert_ids_in_space(
        ops,
        crate::wengert::IdSpace::Adjoint,
        "source_ad::fuse_dgrad_accumulate (argument)",
    );
    use crate::wengert::{PrimalOp, VarId};
    use std::collections::HashMap;

    if !dgrad_accumulate_enabled() {
        return 0;
    }
    debug_assert!(
        !ops.iter().any(|op| matches!(op.op, PrimalOp::FreeTensor)),
        "fuse_dgrad_accumulate must run before free insertion"
    );

    let mut reads: HashMap<VarId, usize> = HashMap::new();
    let mut producer: HashMap<VarId, usize> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        for inp in &op.inputs {
            *reads.entry(*inp).or_default() += 1;
        }
        producer.insert(op.result, i);
    }
    let is_pt = |op: &crate::wengert::WengertOp, name: &str, n: usize| {
        matches!(&op.op, PrimalOp::Passthrough(p) if p == name) && op.inputs.len() == n
    };
    // The `like` of each value known to have its shape: reduce_to_shape results, and the
    // accumulations made below.
    let mut like_of: HashMap<VarId, VarId> = ops
        .iter()
        .filter(|op| is_pt(op, "reduce_to_shape", 2))
        .map(|op| (op.result, op.inputs[1]))
        .collect();

    let mut remove: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut fused = 0usize;
    for i in 0..ops.len() {
        if !matches!(ops[i].op, PrimalOp::Add)
            || ops[i].inputs.len() != 2
            || needed.contains(&ops[i].result)
        {
            continue;
        }
        let (p, q) = (ops[i].inputs[0], ops[i].inputs[1]);
        if p == q {
            continue;
        }
        // `value` (operand 1, the latest contribution) first.
        let found = [(p, q), (q, p)].into_iter().find_map(|(c, r)| {
            if reads.get(&r).copied() != Some(1) || needed.contains(&r) {
                return None;
            }
            let &jr = producer.get(&r)?;
            if jr >= i || remove.contains(&jr) || !is_pt(&ops[jr], "reduce_to_shape", 2) {
                return None;
            }
            let (g, like) = (ops[jr].inputs[0], ops[jr].inputs[1]);
            if reads.get(&g).copied() != Some(1) || needed.contains(&g) {
                return None;
            }
            let &jg = producer.get(&g)?;
            if jg >= jr
                || remove.contains(&jg)
                || ops[jg].op != PrimalOp::Matmul
                || ops[jg].inputs.len() != 2
            {
                return None;
            }
            let (a, bt) = (ops[jg].inputs[0], ops[jg].inputs[1]);
            // `bt` = T(W), W a parameter: an input gradient.
            let &jt = producer.get(&bt)?;
            let input_gradient = matches!(
                ops[jt].op,
                PrimalOp::Transpose { dim0, dim1 } if dim0 == usize::MAX - 1 && dim1 == usize::MAX
            ) && ops[jt].inputs.len() == 1
                && params.contains(&ops[jt].inputs[0]);
            if !input_gradient || a == c || bt == c {
                return None;
            }
            // `c` has `like`'s shape.
            if like_of.get(&c) != Some(&like) {
                return None;
            }
            Some((a, bt, c, like, jg, jr))
        });
        let Some((a, bt, c, like, jg, jr)) = found else {
            continue;
        };
        ops[i].op = PrimalOp::Passthrough("matmul_acc".into());
        ops[i].inputs = vec![a, bt, c];
        like_of.insert(ops[i].result, like);
        remove.insert(jg);
        remove.insert(jr);
        fused += 1;
    }
    if fused == 0 {
        return 0;
    }
    let mut idx = 0;
    ops.retain(|_| {
        let keep = !remove.contains(&idx);
        idx += 1;
        keep
    });
    crate::wengert::renumber_adjoint_ops(ops);
    fused
}

pub fn fuse_swiglu_gate_backward(
    ops: &mut Vec<crate::wengert::WengertOp>,
    needed: &std::collections::HashSet<crate::wengert::VarId>,
) -> usize {
    // These take a BARE `&mut Vec<WengertOp>`, and both `adjoint.ops` and
    // `primal.ops` have that type — so passing the primal here compiles, and
    // the positional renumber at the end would rewrite every primal id into
    // the adjoint half, invalidating every CSHA claim key and CCR's exemption
    // set with nothing to say so. This is the one place that slip is
    // detectable, because after the renumber the evidence is gone.
    crate::wengert::assert_ids_in_space(
        ops,
        crate::wengert::IdSpace::Adjoint,
        "source_ad::fuse_swiglu_gate_backward (argument)",
    );
    use crate::wengert::PrimalOp;
    use std::collections::HashMap;

    if std::env::var("NSL_FUSE_SWIGLU_GATE").ok().as_deref() == Some("0") {
        return 0;
    }
    // Both in-tree call sites run right after eliminate_dead_gradients and
    // BEFORE the CCR splice, so no FreeTensor markers exist yet — fusing
    // across a free would hoist a read past it (review L3).
    debug_assert!(
        !ops.iter().any(|op| matches!(op.op, PrimalOp::FreeTensor)),
        "fuse_swiglu_gate_backward must run before free insertion"
    );

    let mut reads: HashMap<crate::wengert::VarId, usize> = HashMap::new();
    let mut producer: HashMap<crate::wengert::VarId, usize> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        for inp in &op.inputs {
            *reads.entry(*inp).or_default() += 1;
        }
        producer.insert(op.result, i);
    }

    let mut remove: Vec<usize> = Vec::new();
    let mut fused = 0usize;
    for i in 0..ops.len() {
        let is_silu_bwd = matches!(
            &ops[i].op,
            PrimalOp::Passthrough(name) if name == "silu_backward"
        );
        if !is_silu_bwd || ops[i].inputs.len() != 2 {
            continue;
        }
        let ds = ops[i].inputs[0];
        let g = ops[i].inputs[1];
        if reads.get(&ds).copied() != Some(1) {
            continue; // the product is read elsewhere — keep it materialized
        }
        if needed.contains(&ds) {
            continue; // the product IS a needed gradient output — keep it
        }
        let Some(&j) = producer.get(&ds) else { continue };
        if j >= i || remove.contains(&j) {
            continue;
        }
        // See through `reduce_to_shape(raw, s)` to the product it wraps.
        let mut dropped = vec![j];
        let mut mul_at = j;
        if matches!(&ops[j].op, PrimalOp::Passthrough(name) if name == "reduce_to_shape")
            && ops[j].inputs.len() == 2
        {
            let raw = ops[j].inputs[0];
            if reads.get(&raw).copied() != Some(1) || needed.contains(&raw) {
                continue;
            }
            let Some(&k) = producer.get(&raw) else { continue };
            if k >= j || remove.contains(&k) {
                continue;
            }
            mul_at = k;
            dropped.push(k);
        }
        if !matches!(ops[mul_at].op, PrimalOp::Mul) || ops[mul_at].inputs.len() != 2 {
            continue;
        }
        let y_bar = ops[mul_at].inputs[0];
        let u = ops[mul_at].inputs[1];
        ops[i].op = PrimalOp::Passthrough("swiglu_gate_backward".into());
        ops[i].inputs = vec![y_bar, u, g];
        remove.extend(dropped);
        fused += 1;
    }
    if remove.is_empty() {
        return 0;
    }
    let removed: std::collections::HashSet<usize> = remove.into_iter().collect();
    let mut idx = 0;
    ops.retain(|_| {
        let keep = !removed.contains(&idx);
        idx += 1;
        keep
    });
    crate::wengert::renumber_adjoint_ops(ops);
    fused
}

/// The kill switch of the SwiGLU fusion (`NSL_FUSE_SWIGLU`, compile-time):
/// `0` keeps the unfused lowering everywhere (no `swiglu` op, no fused
/// backward); `fwd` fuses the forward but lowers the two adjoints as two
/// launches (a diagnostic, to measure the paired backward alone); anything
/// else, or unset, fuses both.
pub fn swiglu_fusion_mode() -> SwigluFusion {
    match std::env::var("NSL_FUSE_SWIGLU").ok().as_deref() {
        Some("0") => SwigluFusion::Off,
        Some("fwd") => SwigluFusion::ForwardOnly,
        _ => SwigluFusion::Full,
    }
}

/// See [`swiglu_fusion_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwigluFusion {
    Off,
    ForwardOnly,
    Full,
}

/// Fuse the forward SwiGLU pair of a PRIMAL tape:
///     s = Silu(g)
///     p = Mul(s, u)        (or Mul(u, s))
/// becomes
///     p = Passthrough("swiglu")(g, u)
/// when `s` has exactly that one reader. The Silu op is deleted (ids are
/// not renumbered: `OpId`s are stable across deletion, see
/// [`crate::wengert::WengertList`]); the fused op keeps the Mul's id, result
/// and position, where `g` and `u` are both defined.
///
/// Why: the pair is two launches with `silu(g)` written to memory and read
/// back, in the forward and again in every CCR recompute, and the adjoint
/// of the Mul reads the stored `silu(g)` once more. The fused op's adjoint
/// (`ad_rules`, `"swiglu"`) is the gate-branch op the gate peephole already
/// emits plus `grad * silu(g)` computed from `g`, so nothing stores `silu(g)`
/// at all. Shapes are not known here: the runtime ops take one kernel when
/// every operand has one shape and fall back to the decomposed chain (which
/// broadcasts) otherwise.
///
/// Values: with f32 storage the fused kernels compute the chain's values bit
/// for bit; with bf16 storage they skip its rounding of `silu(g)` to bf16
/// (see `nsl_runtime::swiglu`).
///
/// Run before anything plans over the primal (CCR's segments and recompute
/// set, the bf16 storage plan) and before the adjoint is generated. `keep`
/// names values a caller reads by VarId after the tape is built (a grad
/// block's target and named locals); a `silu` result among them is not
/// fused away. `NSL_FUSE_SWIGLU=0` disables it. Returns the number of pairs
/// fused.
pub fn fuse_swiglu_forward(list: &mut WengertList, keep: &HashSet<VarId>) -> usize {
    list.assert_ids_in_space(crate::wengert::IdSpace::Primal, "source_ad::fuse_swiglu_forward (argument)");
    if swiglu_fusion_mode() == SwigluFusion::Off {
        return 0;
    }
    let mut readers: HashMap<VarId, Vec<usize>> = HashMap::new();
    for (i, op) in list.ops.iter().enumerate() {
        for &v in &op.inputs {
            readers.entry(v).or_default().push(i);
        }
    }
    let is_tensor = |list: &WengertList, v: VarId| {
        list.var_types.get(&v).is_none_or(|t| *t == WengertType::Tensor)
    };
    let mut delete: HashSet<usize> = HashSet::new();
    let mut rewrites: Vec<(usize, VarId, VarId)> = Vec::new();
    for (i, op) in list.ops.iter().enumerate() {
        if !matches!(op.op, PrimalOp::Silu) || op.inputs.len() != 1 || op.checkpointed {
            continue;
        }
        let (s, g) = (op.result, op.inputs[0]);
        if s == list.output || keep.contains(&s) {
            continue;
        }
        let Some([j]) = readers.get(&s).map(Vec::as_slice) else { continue };
        let j = *j;
        let mul = &list.ops[j];
        if !matches!(mul.op, PrimalOp::Mul) || mul.inputs.len() != 2 || mul.checkpointed || j <= i {
            continue;
        }
        // Exactly one operand is `s` (`s * s` is silu(g)², not SwiGLU).
        let u = match (mul.inputs[0] == s, mul.inputs[1] == s) {
            (true, false) => mul.inputs[1],
            (false, true) => mul.inputs[0],
            _ => continue,
        };
        if !is_tensor(list, g) || !is_tensor(list, u) || !is_tensor(list, s) {
            continue;
        }
        delete.insert(i);
        rewrites.push((j, g, u));
    }
    for &(j, g, u) in &rewrites {
        let op = &mut list.ops[j];
        op.op = PrimalOp::Passthrough("swiglu".into());
        op.inputs = vec![g, u];
    }
    if delete.is_empty() {
        return 0;
    }
    let mut idx = 0;
    list.ops.retain(|_| {
        let keep = !delete.contains(&idx);
        idx += 1;
        keep
    });
    list.assert_unique_op_ids("source_ad::fuse_swiglu_forward (post-commit)");
    rewrites.len()
}

/// Step 2 of the SwiGLU fusion: let the backward launch that produces the
/// two adjoints also produce the forward value the down projection's weight
/// gradient reads, instead of CCR recomputing it with a forward launch.
///
/// For a fused `p = swiglu(g, u)` (`fuse_swiglu_forward`) that CCR will
/// recompute (`recompute` holds `p`), the adjoint reads `p` twice: for its
/// VALUE in the down projection's weight-gradient chain
///     t = Transpose(p); m = Matmul(t, d̄); dW = reduce_to_shape(m, W)
/// and for its SHAPE in `p̄ = reduce_to_shape(x, p)`. The value read is moved
/// onto a new adjoint op `h = swiglu(g, u)` placed right after the fused
/// adjoints `swiglu_gate_backward(p̄, u, g)` / `swiglu_up_backward(p̄, g)`,
/// and the chain is moved (as a unit: the wgrad fusion needs its three ops
/// adjacent) to right after `h`. `p` is then read for shape only, which CCR
/// serves with a shape stub, so nothing recomputes it in a forward launch;
/// the lowering folds `h` into the adjoints' launch
/// (`nsl_tensor_swiglu_backward_recompute`): 6 passes over the activation
/// instead of 3 (recompute) + 5 (adjoints).
///
/// Values: `h` is the forward kernel's arithmetic on the same operands, the
/// value the clone would have computed.
///
/// Runs before the CCR splice and free insertion, and only where the caller
/// knows CCR serves a shape-only read with a stub (`ccr_frees_per_segment`)
/// and will not flip `p` back to a save. `fresh` must be above every VarId of
/// both lists; it is advanced. Returns the number of chains rewritten.
pub fn fuse_swiglu_recompute_into_backward(
    adjoint: &mut WengertList,
    primal: &WengertList,
    recompute: &HashSet<VarId>,
    fresh: &mut VarId,
) -> usize {
    adjoint.assert_ids_in_space(
        crate::wengert::IdSpace::Adjoint,
        "source_ad::fuse_swiglu_recompute_into_backward (adjoint argument)",
    );
    if swiglu_fusion_mode() != SwigluFusion::Full {
        return 0;
    }
    debug_assert!(
        !adjoint.ops.iter().any(|op| matches!(op.op, PrimalOp::FreeTensor)),
        "fuse_swiglu_recompute_into_backward must run before free insertion"
    );
    let is = |op: &WengertOp, name: &str, n: usize| {
        matches!(&op.op, PrimalOp::Passthrough(p) if p == name) && op.inputs.len() == n
    };
    let mut done = 0;
    for pop in &primal.ops {
        if !is(pop, "swiglu", 2) || !recompute.contains(&pop.result) {
            continue;
        }
        let (p, g, u) = (pop.result, pop.inputs[0], pop.inputs[1]);
        let ops = &adjoint.ops;
        let readers_of = |v: VarId| -> Vec<usize> {
            ops.iter().enumerate().filter(|(_, o)| o.inputs.contains(&v)).map(|(i, _)| i).collect()
        };
        // Every reader of `p`: shape reads, and exactly one value read, the
        // transpose opening a weight-gradient chain.
        let mut chain_at = None;
        let mut ok = true;
        for i in readers_of(p) {
            let o = &ops[i];
            if is(o, "reduce_to_shape", 2) && o.inputs[1] == p && o.inputs[0] != p {
                continue;
            }
            if matches!(o.op, PrimalOp::Transpose { .. }) && o.inputs == [p] && chain_at.is_none() {
                chain_at = Some(i);
                continue;
            }
            ok = false;
        }
        let Some(t) = chain_at.filter(|_| ok) else { continue };
        if t + 2 >= ops.len() {
            continue;
        }
        let (tr, mm, red) = (&ops[t], &ops[t + 1], &ops[t + 2]);
        if !matches!(mm.op, PrimalOp::Matmul)
            || mm.inputs.first() != Some(&tr.result)
            || !is(red, "reduce_to_shape", 2)
            || red.inputs[0] != mm.result
            || readers_of(tr.result) != [t + 1]
            || readers_of(mm.result) != [t + 2]
        {
            continue;
        }
        // The fused adjoints of this `p`.
        let Some(gi) = ops.iter().position(|o| is(o, "swiglu_gate_backward", 3) && o.inputs[1] == u && o.inputs[2] == g)
        else {
            continue;
        };
        let pbar = ops[gi].inputs[0];
        let Some(ui) = ops
            .iter()
            .enumerate()
            .skip(gi + 1)
            .find(|(_, o)| is(o, "swiglu_up_backward", 2) && o.inputs == [pbar, g])
            .map(|(i, _)| i)
        else {
            continue;
        };
        // `h` goes right after the adjoints, the chain right after `h`. A
        // chain that sits before the adjoints moves later: nothing between
        // may read what it produces (its reduce is the weight's gradient).
        let at = gi.max(ui);
        if t < at {
            let produced = [tr.result, mm.result, red.result];
            if ops[t + 3..=at].iter().any(|o| o.inputs.iter().any(|v| produced.contains(v))) {
                continue;
            }
        }
        let h = *fresh;
        *fresh += 1;
        let h_op = WengertOp {
            // Renumbered below, as every adjoint rewriter's ids are.
            id: crate::wengert::ADJOINT_ID_BASE,
            result: h,
            op: PrimalOp::Passthrough("swiglu".into()),
            inputs: vec![g, u],
            saved_for_backward: false,
            checkpointed: false,
        };
        adjoint.var_types.insert(h, WengertType::Tensor);
        let name = primal.var_names.get(&p).cloned().unwrap_or_else(|| format!("v{p}"));
        adjoint.var_names.insert(h, format!("{name}.swiglu_backward"));
        let ops = &mut adjoint.ops;
        if t < at {
            let mut chain: Vec<WengertOp> = ops.drain(t..t + 3).collect();
            chain[0].inputs = vec![h];
            // `at` moved down by the three drained ops.
            let insert_at = at - 3 + 1;
            ops.splice(insert_at..insert_at, std::iter::once(h_op).chain(chain));
        } else {
            ops[t].inputs = vec![h];
            ops.insert(at + 1, h_op);
        }
        done += 1;
    }
    if done > 0 {
        crate::wengert::renumber_adjoint_ops(&mut adjoint.ops);
    }
    done
}

pub fn eliminate_dead_gradients(
    adjoint_ops: &[WengertOp],
    needed_vars: &HashSet<VarId>,
) -> Vec<WengertOp> {
    let mut live_ops = HashSet::new();
    let mut worklist: Vec<VarId> = needed_vars.iter().copied().collect();

    while let Some(var) = worklist.pop() {
        for (i, op) in adjoint_ops.iter().enumerate() {
            if op.result == var && !live_ops.contains(&i) {
                live_ops.insert(i);
                worklist.extend(op.inputs.iter().copied());
            }
        }
    }

    adjoint_ops
        .iter()
        .enumerate()
        .filter(|(i, _)| live_ops.contains(i))
        .map(|(_, op)| op.clone())
        .collect()
}

/// Compute the set of op `result` VarIds that are LIVE — structurally
/// reachable, backward through `op.inputs`, from at least one `needed`
/// parameter-gradient VarId.
///
/// This is the same reverse reachability walk that [`eliminate_dead_gradients`]
/// performs, but it returns the *result VarIds* of the live ops rather than a
/// filtered op list. The gradient-integrity guard (P0.2) uses it to classify,
/// in the Wengert lowerer, whether an op with an unresolved input is LIVE (its
/// result contributes to a real parameter gradient → a hard compile error, a
/// silently-dropped gradient) or dead/ghost (safe to skip). It is computed over
/// the FINAL adjoint op list (post dead-gradient elimination, post-CCR splice
/// and last-use frees) so recompute clones are classified correctly.
///
/// Note: this over-approximates true value-liveness — an op that structurally
/// feeds `needed` but evaluates to a genuine zero is still reported live. On
/// the paths that use this guard (FASE / FullBuffer / grad-block), an op that
/// structurally reaches a needed gradient yet cannot resolve an input is the
/// #396 defect (a dropped gradient), which is exactly what we want to surface.
pub fn reachable_result_vars(
    ops: &[WengertOp],
    needed: &HashSet<VarId>,
) -> HashSet<VarId> {
    let mut live_ops: HashSet<usize> = HashSet::new();
    let mut reachable: HashSet<VarId> = HashSet::new();
    let mut worklist: Vec<VarId> = needed.iter().copied().collect();

    while let Some(var) = worklist.pop() {
        for (i, op) in ops.iter().enumerate() {
            if op.result == var && !live_ops.contains(&i) {
                live_ops.insert(i);
                reachable.insert(op.result);
                worklist.extend(op.inputs.iter().copied());
            }
        }
    }
    reachable
}

/// `unsqueeze_at:<d>` -- inputs `[grad, input]`: `grad` (a reduction of
/// `input` over dim `d`, keepdim off) with that dim re-inserted. A negative
/// `d` counts from the end of `input`'s rank. Lowered in `wengert_lower`.
pub(crate) const UNSQUEEZE_AT_PREFIX: &str = "unsqueeze_at:";
/// `gather_backward:<d>` -- inputs `[grad, input, indices]`: `grad` scattered
/// into zeros shaped like `input` along `d` (`nsl_tensor_gather_backward`).
pub(crate) const GATHER_BACKWARD_PREFIX: &str = "gather_backward:";
/// `concat_grad_slice:<d>:<i>` -- inputs `[grad, part_0, ..]`: the slice of
/// `grad` along `d` that concat operand `i` occupied, at the offset given by
/// the preceding parts' sizes. Lowered in `wengert_lower`.
pub(crate) const CONCAT_GRAD_SLICE_PREFIX: &str = "concat_grad_slice:";
/// `sum_keepdim_at:<d>` -- input `[x]`: `x` summed along `d`, keepdim on; a
/// negative `d` counts from the end of `x`'s rank. Lowered in `wengert_lower`.
pub(crate) const SUM_KEEPDIM_AT_PREFIX: &str = "sum_keepdim_at:";

#[cfg(test)]
mod const_config_field_tests {
    /// The soundness rule for folding a config `.item()` into emitted code:
    /// anything we are willing to bake in must be something the parameter
    /// list excludes. If it were trainable, the optimizer would move it and a
    /// checkpoint would restore whatever it became, while the compiled code
    /// went on asserting the constructor's value — a wrong weight with no
    /// error anywhere.
    ///
    /// Asserted as an IMPLICATION against the real predicate, not as equality:
    /// `inv_freq` is non-trainable but is not a `_` config leaf, so the
    /// converse does not hold and must not be asserted. Written this way, the
    /// gate survives someone widening the non-trainable set and fails exactly
    /// when someone narrows it under our feet.
    #[test]
    fn folding_is_confined_to_non_trainable_leaves() {
        let names = [
            "_n_heads", "_dropout_p", "_head_dim", "_d_model", "_n_rep",
            "weight", "wq", "w_down", "embed", "scale", "inv_freq",
            "m.blocks.0.attn._n_heads", "m.blocks.0.attn.wq",
        ];
        let mut folded = 0;
        for n in names {
            if super::is_const_config_field(n.rsplit('.').next().unwrap()) {
                assert!(
                    !crate::stmt::is_trainable_param_leaf_name(n),
                    "{n} would be constant-folded into emitted code, but the \
                     parameter list treats it as TRAINABLE — the optimizer can \
                     move it and a checkpoint can restore a different value"
                );
                folded += 1;
            }
        }
        // Anti-vacuity: the implication above is trivially true if nothing
        // folds. Six of the names are `_` config leaves.
        assert_eq!(folded, 6, "expected six foldable names in {names:?}");
    }

    #[test]
    fn a_trainable_one_element_field_is_not_foldable() {
        // The case the gate exists for: `scale: Tensor = full([1], 1.0)` is a
        // 1-element field with a constructor-folded value, so it reaches
        // `known_scalar_values` exactly like `_dropout_p` does — and must NOT
        // reach `const_config_vars`.
        assert!(!super::is_const_config_field("scale"));
        assert!(crate::stmt::is_trainable_param_leaf_name("scale"));
    }
}

#[cfg(test)]
mod backward_live_tests {
    use super::*;
    use crate::wengert::{PrimalOp, WengertOp};

    fn mk(id: u32, result: u32, op: PrimalOp, inputs: Vec<u32>) -> WengertOp {
        WengertOp {
            id,
            result,
            op,
            inputs,
            saved_for_backward: false,
            checkpointed: false,
        }
    }

    #[test]
    fn reachable_result_vars_walks_backward_from_needed() {
        // op0 (result 100) is the needed parameter gradient = Add(50, 60).
        // op1 (result 50) and op2 (result 60) feed it → live. op3 (result 999)
        // is an unrelated dead op → NOT reachable. The walk descends into
        // inputs 1 and 2 but they have no producer, so they never appear as
        // reachable *result* vars.
        let ops = vec![
            mk(0, 100, PrimalOp::Add, vec![50, 60]),
            mk(1, 50, PrimalOp::Mul, vec![1]),
            mk(2, 60, PrimalOp::Neg, vec![2]),
            mk(3, 999, PrimalOp::Relu, vec![]),
        ];
        let needed: HashSet<VarId> = HashSet::from([100]);
        let reachable = super::reachable_result_vars(&ops, &needed);
        assert_eq!(reachable, HashSet::from([100, 50, 60]));
        assert!(!reachable.contains(&999), "dead op must not be reachable");
    }

    #[test]
    fn reachable_result_vars_empty_needed_is_empty() {
        let ops = vec![mk(0, 10, PrimalOp::Neg, vec![1])];
        let reachable = super::reachable_result_vars(&ops, &HashSet::new());
        assert!(reachable.is_empty());
    }
}

// ---------------------------------------------------------------------------
// Saved tensor analysis
// ---------------------------------------------------------------------------

/// Item 6: which of the four required `@fused_lm_ce` shape hints are absent.
///
/// Shared by the auto-substitution arm and the explicit `fused_linear_ce(...)`
/// arm so the two cannot drift into disagreeing about what "fully hinted"
/// means.
fn missing_shape_hints(
    cfg: &crate::FusedCeDecoratorConfig,
) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if cfg.vocab_size.is_none() {
        missing.push("vocab_size");
    }
    if cfg.hidden_size.is_none() {
        missing.push("hidden_size");
    }
    if cfg.batch_size.is_none() {
        missing.push("batch_size");
    }
    if cfg.seq_len.is_none() {
        missing.push("seq_len");
    }
    missing
}

/// Item 6: a short human name for a `PrimalOp`, for decline diagnostics.
///
/// `PrimalOp`'s `Debug` includes every field (tile sizes, eps, dims), which
/// makes a diagnostic unreadable. The consumer only needs to know *which* op
/// it was, so take the discriminant name and drop any payload — except for
/// the three variants whose payload IS the identity.
fn describe_primal_op(op: &PrimalOp) -> String {
    // A bare "Passthrough" tells the reader nothing, while
    // `Passthrough("reshape")` points straight at the offending line. That is
    // the single most common decline (every model that flattens [B,S,V]
    // logits before the loss); `Input("logits")` / `Param("w")` likewise name
    // the exact binding.
    match op {
        PrimalOp::Passthrough(name) => return format!("Passthrough(\"{name}\")"),
        PrimalOp::Input(name) => return format!("Input(\"{name}\")"),
        PrimalOp::Param(name) => return format!("Param(\"{name}\")"),
        _ => {}
    }
    let full = format!("{op:?}");
    let name = full
        .split(['{', '(', ' '])
        .next()
        .unwrap_or(&full)
        .trim()
        .to_string();
    if name.is_empty() { full } else { name }
}

/// Item 6: render a transpose's dim pair, decoding the negative-dim sentinels
/// `encode_transpose_dim` uses (`usize::MAX` is `-1`, not
/// 18446744073709551615 — printing the raw value would be actively misleading
/// in a diagnostic).
fn format_transpose_dims(dim0: usize, dim1: usize) -> String {
    // Match `encode_transpose_dim` EXACTLY: it emits precisely two sentinels,
    // `usize::MAX` for -1 and `usize::MAX - 1` for -2, and passes any
    // non-negative dim through as-is. An open-ended `d >= usize::MAX - k`
    // guard would claim a range the encoder never produces, so decode only
    // the two values that exist.
    let decode = |d: usize| -> String {
        match d {
            usize::MAX => "-1".to_string(),
            d if d == usize::MAX - 1 => "-2".to_string(),
            d => d.to_string(),
        }
    };
    format!("({}, {})", decode(dim0), decode(dim1))
}

/// Information about a tensor that must be saved from forward for backward.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedTensorInfo {
    pub var: VarId,
    pub checkpointed: bool,
}

/// Identify which forward-pass intermediates must be saved for the backward pass.
pub fn analyze_saved_tensors(primal: &WengertList, adjoint: &WengertList) -> Vec<SavedTensorInfo> {
    let primal_vars: HashSet<VarId> = primal.ops.iter().map(|op| op.result).collect();
    let adjoint_vars: HashSet<VarId> = adjoint.ops.iter().map(|op| op.result).collect();

    let mut saved = Vec::new();
    for adj_op in &adjoint.ops {
        for &input in &adj_op.inputs {
            if primal_vars.contains(&input) && !adjoint_vars.contains(&input) {
                saved.push(SavedTensorInfo {
                    var: input,
                    checkpointed: primal.is_checkpointed(input),
                });
            }
        }
    }

    saved.sort_by_key(|s| s.var);
    saved.dedup_by_key(|s| s.var);
    saved
}

// ---------------------------------------------------------------------------
// M40b: Wengert Extraction from AST
// ---------------------------------------------------------------------------

/// Extracts a WengertList from a sequence of AST statements.
///
/// Returns `Some(WengertList)` if the computation is fully static (no
/// data-dependent control flow). Returns `None` if dynamic control flow
/// is detected, signaling fallback to tape-based AD.
pub struct WengertExtractor<'a> {
    interner: &'a Interner,
    /// The checker's types, when the caller installs them (`set_type_map`).
    /// Read to refuse what the Wengert lowering cannot honour: an f64 tensor
    /// (`refused_f64`).
    type_map: Option<&'a nsl_semantic::checker::TypeMap>,
    /// Set when an expression the checker typed an f64 tensor was reached.
    /// The Wengert lowering makes its constants f32 rank-0 tensors and lowers
    /// creation calls to the f32 FFIs, which an f64 graph would mix with its
    /// f64 operands -- refused at run time since C5 step 4 -- so such a grad
    /// block stays on the tape, whose codegen keeps every dtype. Checked by
    /// `extract_stmts` as well as propagated as `None`, so no caller that
    /// tolerates a failed sub-extraction can carry on past it.
    refused_f64: bool,
    list: WengertList,
    /// Maps AST symbol -> WengertList VarId.
    symbol_to_var: HashMap<nsl_ast::Symbol, VarId>,
    /// Next VarId to allocate.
    next_var: VarId,
    /// Whether this computation graph is fully static.
    is_static: bool,
    /// Symbols that are model parameters (need gradients).
    param_symbols: HashSet<nsl_ast::Symbol>,
    /// Current "self" context prefix for model method inlining (e.g., "m", "m.blocks.0").
    self_context: Option<String>,
    /// Model method bodies: model_type_name -> method_name -> FnDef
    model_method_bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    /// The `@no_grad` methods (see [`Self::set_no_grad_defs`]).
    no_grad_defs: HashSet<nsl_ast::Span>,
    /// Model field type info: model_type -> field_name -> type_string
    model_field_types: HashMap<String, HashMap<String, String>>,
    /// CFTP v10 (item 5): model field rank info: `model_type -> field_name -> rank`.
    /// Mirrors `Compiler::models.model_field_ranks`; threaded here by
    /// `set_model_field_ranks` from the compile-train-block prologue so
    /// the two model-field `Param` registration sites in `extract_expr`
    /// (`MemberAccess` and pipe-RHS-as-ident) can look up rank BEFORE
    /// pushing a `PrimalOp::Param` and populate `known_ranks` — which
    /// closes the fused-LCE matcher's LATENT 3-D+ RISK on weights
    /// accessed via `self.field` (e.g. an MoE expert stack).
    model_field_ranks: HashMap<String, HashMap<String, usize>>,
    /// Item 4: FULL literal dims of model fields, `model_type -> field_name ->
    /// dims`. Mirrors `Compiler::models.model_field_dims`, installed by
    /// `set_model_field_dims` from the same prologue as the rank map above.
    ///
    /// Ranks were enough to REFUSE a bad `W`; inferring a fused LM head needs
    /// to *affirm* one, and `[V, H]` is only readable from the dims. The two
    /// maps come from one `extract_shape_from_tensor_init` site in
    /// `collection.rs`, so they cannot disagree about a field's rank.
    model_field_dims: HashMap<String, HashMap<String, Vec<i64>>>,
    /// Item 5: constructor-folded VALUES of 1-element config fields,
    /// `model_type -> field_name -> value` (`_n_heads` = 8.0). Same two
    /// registration sites as the dims; feeds `known_scalar_values`, which
    /// is what lets the arena's shape propagation fold
    /// `int(self._n_heads.item())` and with it every attention reshape.
    model_field_scalar_values: HashMap<String, HashMap<String, f64>>,
    /// Context prefix -> model type name mapping (e.g., "m" -> "NSLCoder", "m.blocks.0" -> "TransformerBlock")
    context_to_model_type: HashMap<String, String>,
    /// Override resolved names for symbols (loop var -> "m.blocks.0")
    symbol_name_overrides: HashMap<nsl_ast::Symbol, String>,
    /// Model instance type for symbols (loop var -> "TransformerBlock")
    model_instance_types: HashMap<nsl_ast::Symbol, String>,
    /// Named parameter VarIds with their compound names (e.g., "m.blocks.0.attn.w_q" -> VarId).
    /// Used for gradient collection since compound params don't have unique AST Symbols.
    named_param_vars: Vec<(String, VarId)>,
    /// WRGA B.3.2 Option 3: the AST rewrite emits synthesized `Call`
    /// nodes whose callee `Ident` carries a sentinel Symbol (e.g., `'w'`
    /// — whatever field symbol the rewriter had on hand). The real FFI
    /// callee name lives in this map, keyed by the Call callee's NodeId.
    /// Parallel to `compiler.synth_call_names` in the Cranelift path.
    synth_call_names: HashMap<nsl_ast::NodeId, String>,
    /// WRGA B.3.2 Option 3: same pattern as `synth_call_names` but for
    /// `MemberAccess` nodes (e.g. the synthesized `self.lora_A_<site>`
    /// accesses whose member Symbol is a sentinel field symbol).
    synth_member_names: HashMap<nsl_ast::NodeId, String>,

    /// Cycle-10 §5.3 Task 5: per-function `@checkpoint(policy=...)` policies
    /// flowed from the semantic layer (`EffectChecker::checkpoint_policies()`)
    /// through the loader wire-up at `crates/nsl-cli/src/loader.rs` (Task 6).
    /// Empty map = no checkpointing = byte-identity preserved at default.
    pub(crate) checkpoint_policies: HashMap<String, CheckpointPolicy>,

    /// Cycle-10 §5.3 Task 5: monotonic allocator for `SubgraphId` values.
    /// Each call to `apply_checkpoint_policy` for a `policy=Full` function
    /// allocates a fresh id and emits exactly one
    /// `PrimalOp::PrologueRecompute { subgraph_id }` marker into the tape.
    pub(crate) next_subgraph_id: u32,
    /// CFTP §4.4 G3 (Sprint 4): the active `@fused_lm_ce(...)` config
    /// for this train block, if any.  When `enabled = true` AND all
    /// shape hints (`vocab_size`, `hidden_size`, `batch_size`, `seq_len`)
    /// are populated, the builtin-recognition pass emits a
    /// `PrimalOp::FusedLinearCe` for matching `fused_linear_ce(...)` calls
    /// instead of stepping into the composite stdlib body.  Otherwise the
    /// composite path is used (preserving v1's safety + the composite-
    /// fallback regression invariant required by Sprint 4 spec).
    fused_ce_config: Option<crate::FusedCeDecoratorConfig>,
    /// CPKD: the active `@fused_kl_ce(...)` config for this distill block
    /// plus the `loss:` section's alpha/temperature for cross-checking the
    /// call-site literals (None outside distill blocks — the builtin arm
    /// then falls through to the stdlib composite, which forces tape AD
    /// and is refused by the distill lowering).
    fused_kl_ce_config: Option<crate::FusedKlCeDecoratorConfig>,
    /// CPKD: (alpha, temperature) from the distill `loss:` section, used
    /// only to refuse a divergent call-site literal (loud consistency
    /// check between the report surface and the kernel constants).
    distill_loss_alpha_temp: (Option<f64>, Option<f64>),
    /// CPKD: one entry per `fused_kl_ce(...)` call the extraction lowered,
    /// whichever way: the call-site alpha and temperature when they are
    /// literals, and whether the fused kernel took it (`true`) or the
    /// stdlib composite was inlined (`false`). The distill lowering reads
    /// it to report the loss that is actually computed, and to refuse a
    /// `loss:` section nothing consumed.
    kl_ce_calls: Vec<KlCeCall>,
    /// Free functions declared in the module being compiled, by name.
    /// A call written in that module (the block's own body, a function or
    /// a method of that module) to one of them is inlined into the Wengert
    /// list, ahead of the by-name builtin table: a user's own `fn gelu` is
    /// the function the program calls, whatever a builtin of that name
    /// computes. A call written inside an imported body never sees these:
    /// that module cannot name them.
    local_fn_bodies: HashMap<String, nsl_ast::decl::FnDef>,
    /// The functions and models of the imported modules (the standard
    /// library included). A call written in an imported module resolves
    /// against that module's own functions first, as `local_fn_bodies` does
    /// for the module being compiled; a callee the builtin table does not
    /// know, and the `fused_kl_ce` composite, come from the by-name view.
    imported_fns: crate::ImportedFunctions,
    /// The bodies being inlined, innermost last (empty: the block's own
    /// body). They say which module a call is written in, and whether
    /// names are a free function's parameters and locals (see
    /// [`InlineFrame`]).
    inline_frames: Vec<InlineFrame>,
    /// Why the innermost inlined free function could not be extracted, when
    /// the failure point knows better than "an expression source AD does
    /// not extract". Taken by `inline_user_fn` for its message.
    inline_decline: Option<String>,
    /// Free functions that were inlined, for the caller's log line.
    inlined_user_fns: std::collections::BTreeSet<String>,
    /// How many method calls on a FROZEN model (the distill teacher) the
    /// extraction is currently inside. Non-zero means "this is the
    /// teacher's forward": it runs in evaluation mode, so `dropout` is the
    /// identity and `is_training()` is false there.
    frozen_inline_depth: usize,
    /// CFTP v10 (item 5): known tensor rank per VarId, when the frontend
    /// could derive it (from an annotated function-parameter type or a
    /// rank-preserving op).  Populated by `register_input_with_rank` /
    /// `register_param_with_rank` when the compiler threads the AST
    /// `TypeExpr` rank through, and by the extractor for rank-preserving
    /// ops emitted downstream (e.g. `Transpose`).
    ///
    /// Consulted by `try_match_fused_linear_ce_pattern` to refuse the
    /// auto-substitution when `W` is known to be non-2D — closes the
    /// LATENT 3-D+ RISK documented on the matcher (rank-3 W stack of a
    /// per-expert MoE layout that would otherwise silently produce
    /// wrong forward logits + wrong dW gradients with no diagnostic).
    ///
    /// Absent-key semantics: the matcher CANNOT prove non-2D from the
    /// current information, so it falls through to the pre-v10 behaviour
    /// (fire).  This preserves backwards compatibility with tests that
    /// use unannotated `Tensor` params while structurally rejecting
    /// programs that DID annotate a non-2D `W`.
    known_ranks: HashMap<VarId, usize>,
    /// Item 4: declared dims per VarId, for the model-field weights the
    /// inference path has to size `[V, H]` from.
    ///
    /// Absent-key semantics are the OPPOSITE of `known_ranks`: a missing entry
    /// makes the matcher fire conservatively, but makes *inference* decline.
    /// Inference is installing a rewrite nobody asked for by name, so it may
    /// only proceed on what it can actually read.
    known_dims: HashMap<VarId, Vec<i64>>,
    /// Item 5: per-var VALUES of 1-element config tensors, resolved
    /// through the owning model type like `known_dims`.
    known_scalar_values: HashMap<VarId, f64>,
    /// The subset of `known_scalar_values` that is safe to BAKE INTO THE
    /// EMITTED CODE, not merely to reason with.
    ///
    /// `known_scalar_values` holds the constructor-folded value of any
    /// 1-element config tensor. That is enough to decide a shape, but not
    /// enough to replace a runtime read: a TRAINABLE 1-element field
    /// (`scale: Tensor = full([1], 1.0)`) is in the parameter list, so the
    /// optimizer moves it and a checkpoint restores whatever it became —
    /// folding its `.item()` to 1.0 would silently pin a weight at its
    /// initial value. Only `_`-prefixed leaves are excluded from the
    /// parameter list (`is_trainable_param_leaf_name`, nsl-codegen/stmt.rs),
    /// so only those are provably still equal to what the constructor put
    /// there. Membership here is that proof.
    const_config_vars: std::collections::HashSet<VarId>,
    /// Item 4: `None` disables inference entirely (the pre-item-4 behaviour,
    /// and what every non-`--pretrain-optimized` compile gets).
    lm_head_inference: Option<LmHeadInferenceCtx>,
    /// Item 4: one entry per head this compile INFERRED (not per decorator),
    /// read by the train-block lowering to print the execution marker.
    ///
    /// Keyed by the fused op's result VarId rather than kept as a bare list:
    /// a rolled-back inference has to remove ITS entry, and a step body with
    /// two inferred losses would otherwise have the rollback pop whichever
    /// happened to be last.
    inferred_heads: Vec<(VarId, InferredHead)>,
    /// Item 4: why inference declined, one line per `cross_entropy` it looked
    /// at and passed on. `Auto` prints these; `Require` refuses on them.
    ///
    /// Separate from `fused_lce_declines`, which feeds the decorator's
    /// nothing-fused refusal — merging the two would make a program with no
    /// decorator at all trip a refusal written for programs that have one.
    inference_declines: Vec<String>,
    /// CFTP §4.4 G3 (Sprint v3-1, review Finding 1): each successful
    /// `cross_entropy → FusedLinearCe` auto-substitution records its
    /// dead upstream chain (`Transpose → Matmul → Add`) here.  The
    /// prune itself runs at `finalize()` time — by then the entire
    /// tape is complete, so the "is this VarId still consumed by
    /// anything else?" check is exact (no false negatives from
    /// substitution-time scans that haven't yet seen later uses).
    pending_fused_lce_prunes: Vec<PendingFusedLcePrune>,
    /// Item 6: every `cross_entropy` call this extractor saw while an
    /// `@fused_lm_ce(enabled = true)` decorator was active, paired with the
    /// reason the fused substitution did NOT happen.
    ///
    /// The substitution declines for twelve distinct reasons (thirteen
    /// `return Err` sites — `WeightNotTransposed` fires from two) and, before
    /// item 6, every one of them fell silently through to
    /// `PrimalOp::CrossEntropyLoss`.  A user who added the decorator to a
    /// biasless or post-reshape LM head — which is what every production
    /// coder model in this repo has — got no error, no warning, and full
    /// `[N, V]` logits-gradient materialization while believing the fused
    /// kernel was running.  That is the failure shape
    /// `feedback_deferral_must_refuse` exists to prevent, so the reasons are
    /// recorded here and the train block lowering refuses when NONE of the
    /// block's `cross_entropy` calls fused.
    fused_lce_declines: Vec<FusedLceDecline>,
    /// Item 9 phase 2: model methods carrying `@fp8_compute`, keyed
    /// `"ModelName::method_name"` — mirrors `Compiler::features
    /// .fp8_compute_methods`, threaded here by `set_fp8_compute_methods`.
    fp8_compute_methods: HashSet<String>,
    /// Item 9 phase 2: the subset of `fp8_compute_methods` this extractor
    /// actually INLINED into the Wengert list.
    ///
    /// `wengert_lower.rs` has no FP8 lowering — `PrimalOp::Matmul` emits an
    /// unconditional `nsl_tensor_matmul`, and neither this file nor
    /// `wengert_lower.rs` contains a single occurrence of "fp8".  So every
    /// matmul inside an inlined `@fp8_compute` method computes in plain f32
    /// while the user believes FP8 is active.  That is the same silent-
    /// degradation shape as item 6's fused-CE declines, and
    /// `feedback_deferral_must_refuse` says it must refuse.
    ///
    /// Recorded rather than refused on the spot so the diagnostic can name
    /// every offending method at once, and so a non-training extraction
    /// (e.g. the WGGO pre-pass, which builds a throwaway extractor purely
    /// for importance scoring) does not abort the compile.
    ///
    /// `BTreeSet` for a deterministic message order.
    inlined_fp8_methods: std::collections::BTreeSet<String>,
    /// A refusal the extractor recorded before returning `None`: the body
    /// must NOT fall back to tape AD — the compile must abort with this
    /// message. Set by the dropout arm for an unresolvable or out-of-range
    /// probability (the old behavior silently defaulted an unresolved p to
    /// 0.1 — the bug class Milestone B measured at ~1.5 GiB of phantom
    /// dropout state). Checked at every `!extraction_ok` fallback site in
    /// `stmt.rs` (train block + grad blocks); a fallback site that ignores
    /// this field reintroduces a silent-default path.
    pending_refusal: Option<String>,
    /// Item 6: how many calls this extractor DID substitute — both
    /// auto-substituted `cross_entropy` and explicit `fused_linear_ce(...)`.
    ///
    /// Kept separately from `pending_fused_lce_prunes` because that vector is
    /// drained by `apply_pending_fused_lce_prunes`, and the refusal above
    /// must stay answerable after the drain.
    fused_lce_substitutions: usize,
    /// CPKD (I-11): variable roots whose model fields are FROZEN — the
    /// distill block's teacher instance.  A model-field access whose
    /// compound name is rooted at one of these (e.g. `teacher.wq`,
    /// `teacher.blocks.0.attn.wk`) registers as a `PrimalOp::Input`
    /// leaf instead of a `Param`.  No adjoint is ever generated for an
    /// Input, so the teacher's backward is structurally absent from the
    /// tape (composition-paper invariant I-11 / failure mode F-06: no
    /// teacher gradient buffers, no teacher weight drift).
    frozen_model_roots: HashSet<String>,
    /// CPKD: compound names + VarIds of frozen model-field Input leaves
    /// (parallel to `named_param_vars` but explicitly non-trainable).
    /// The distill lowering resolves these to Cranelift values via
    /// `load_source_ad_named_param` so the teacher forward can read its
    /// weights; they are never handed to the optimizer or gradient
    /// collection.
    frozen_input_vars: Vec<(String, VarId)>,
    /// Dev-tools profile capture: producing AST node per result VarId,
    /// recorded by the `extract_expr` wrapper. `entry().or_insert` keeps
    /// the INNERMOST (producing) expression when an outer expression
    /// passes a var through unchanged (e.g. an ident reference). Used by
    /// `profiling::captures::size_hints_from_var_nodes` to resolve
    /// concrete typed shapes into byte sizes; never read by lowering.
    var_nodes: HashMap<VarId, nsl_ast::NodeId>,
    /// The block being compiled, when the compiler said so (`begin_block`):
    /// see `source_ad/block.rs` for what that refuses.
    block: Option<block::BlockScope>,
    /// The module's literal `const`s, for model methods.
    module_consts: HashMap<nsl_ast::Symbol, crate::compiler::ModuleConst>,
    /// What each model or struct field holds: `model type -> field -> kind`.
    field_leaves: HashMap<String, HashMap<String, FieldLeaf>>,
    /// The `dict_get` of each `(dict, key)` already read.
    field_reads: HashMap<(VarId, String), VarId>,
    /// Set by a `return` in the body being extracted: what follows it does
    /// not run.
    returned: bool,
}

/// Item 6: why a `cross_entropy` call under an active `@fused_lm_ce`
/// decorator did not become a `PrimalOp::FusedLinearCe`.
///
/// One variant per decline REASON in the substitution arm and in
/// [`WengertExtractor::try_match_fused_linear_ce_pattern`].  The point of
/// the taxonomy is that a decline must be *actionable*: "the fused kernel
/// did not engage" tells a user nothing they can fix, whereas "your LM head
/// has no bias term, and the matcher requires `Add(Matmul(x, W^T), bias)`"
/// names the edit.
///
/// These are diagnostics, not a semantic contract — falling back to the
/// composite `PrimalOp::CrossEntropyLoss` is always numerically correct,
/// just slower and `[N, V]`-sized.  What is NOT acceptable is doing it
/// silently, which is what [`FusedLceDecline::describe`] plus the train
/// block refusal in `stmt.rs` exist to fix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FusedLceDecline {
    /// `cross_entropy` was called with an arity the substitution does not
    /// recognise (it expects exactly `(logits, targets)`).
    Arity { args: usize },
    /// One or more of the four shape hints on the decorator is absent.
    /// Carries the missing hint names so the message can list them.
    MissingShapeHints { missing: Vec<&'static str> },
    /// `logits` is a leaf — no producing op on the tape at all.
    LogitsHasNoProducer,
    /// The op producing `logits` is not an `Add`.  This is the biasless LM
    /// head case (`x @ W.transpose(0, 1)` produces a bare `Matmul`) and the
    /// reshape-before-loss case (the producer is the reshape).
    LogitsProducerNotAdd { producer: String },
    /// `Add` with an operand count other than two.
    AddArity { inputs: usize },
    /// Neither `Add` operand is produced by a `Matmul`.
    NoMatmulOperand,
    /// Both `Add` operands are high-rank producers, so whichever one landed
    /// in the bias slot would be dereferenced as a dense `[V]` vector.
    /// Deliberate guard, not a limitation.
    BiasSlotIsHighRank { producer: String },
    /// The `Matmul` does not have exactly two operands.
    MatmulArity { inputs: usize },
    /// The `Matmul`'s right operand is not a transpose: the head was written
    /// `x @ W_t` with a pre-transposed `[H, V]` weight.
    WeightNotTransposed,
    /// The right operand is a transpose, but not one of the four
    /// last-two-dims forms the `[V, H]` indexing can honour.
    TransposeNotLastTwoDims { dims: String },
    /// The transpose op carries no input operand (malformed tape).
    TransposeHasNoOperand,
    /// `W`'s rank is known from a type annotation and is not 2.  Deliberate
    /// guard (CFTP v10 item 5) against striding a rank-3 expert stack as if
    /// it were `[V, H]`.
    WeightRankNot2 { rank: usize },
}

impl FusedLceDecline {
    /// Variant name without its payload, for coverage bookkeeping.
    ///
    /// The match is deliberately exhaustive (no `_` arm): adding a variant is
    /// a compile error here, which is what forces the new bail point to be
    /// classified by `fused_lce_decline_reasons::classify_coverage` rather
    /// than silently joining the taxonomy unexercised.
    pub fn discriminant_name(&self) -> &'static str {
        match self {
            Self::Arity { .. } => "Arity",
            Self::MissingShapeHints { .. } => "MissingShapeHints",
            Self::LogitsHasNoProducer => "LogitsHasNoProducer",
            Self::LogitsProducerNotAdd { .. } => "LogitsProducerNotAdd",
            Self::AddArity { .. } => "AddArity",
            Self::NoMatmulOperand => "NoMatmulOperand",
            Self::BiasSlotIsHighRank { .. } => "BiasSlotIsHighRank",
            Self::MatmulArity { .. } => "MatmulArity",
            Self::WeightNotTransposed => "WeightNotTransposed",
            Self::TransposeNotLastTwoDims { .. } => "TransposeNotLastTwoDims",
            Self::TransposeHasNoOperand => "TransposeHasNoOperand",
            Self::WeightRankNot2 { .. } => "WeightRankNot2",
        }
    }

    /// A one-line, actionable explanation.  Phrased as "<what the matcher
    /// found> — <what it needs>" so the reader can tell whether their code is
    /// wrong or the feature simply does not cover their shape yet.
    pub fn describe(&self) -> String {
        match self {
            Self::Arity { args } => format!(
                "cross_entropy was called with {args} argument(s); the fused \
                 substitution recognises exactly cross_entropy(logits, targets)"
            ),
            Self::MissingShapeHints { missing } => format!(
                "@fused_lm_ce is missing required shape hint(s): {}. All four of \
                 vocab_size, hidden_size, batch_size and seq_len must be given \
                 when enabled = true",
                missing.join(", ")
            ),
            Self::LogitsHasNoProducer => "the logits operand is not computed in \
                 this step body (no producing op on the tape), so the LM head \
                 chain the fused kernel needs to absorb is not visible here"
                .to_string(),
            Self::LogitsProducerNotAdd { producer } => format!(
                "the logits operand is produced by {producer}, but the fused \
                 substitution requires the canonical head chain \
                 Add(Matmul(x, Transpose(W)), bias) feeding cross_entropy \
                 directly. Two shapes hit this: a BIASLESS head \
                 (`x @ W.transpose(0, 1)` with no `+ bias`), and a RESHAPE \
                 between the head and cross_entropy (flatten x to [B*S, H] \
                 BEFORE the head matmul instead)"
            ),
            Self::AddArity { inputs } => format!(
                "the logits Add has {inputs} operand(s); the fused substitution \
                 requires exactly two (the matmul result and the bias)"
            ),
            Self::NoMatmulOperand => "neither operand of the logits Add is a \
                 matmul, so there is no LM-head GEMM for the fused kernel to \
                 absorb"
                .to_string(),
            Self::BiasSlotIsHighRank { producer } => format!(
                "the bias operand of the logits Add is produced by {producer}, \
                 a high-rank op. The fused kernel dereferences that slot as a \
                 dense [V] vector, so substituting here would read garbage; \
                 refused deliberately"
            ),
            Self::MatmulArity { inputs } => format!(
                "the LM-head matmul has {inputs} operand(s); the fused \
                 substitution requires exactly two"
            ),
            Self::WeightNotTransposed => "the LM-head matmul's weight operand \
                 is not produced by a transpose. The fused kernel indexes W as \
                 [V, H], which is what `W.transpose(0, 1)` in the head \
                 expresses; a pre-transposed [H, V] weight is not recognised"
                .to_string(),
            Self::TransposeNotLastTwoDims { dims } => format!(
                "the LM-head weight is transposed over {dims}; the fused kernel \
                 needs a last-two-dims transpose (0,1 / 1,0 / -2,-1 / -1,-2)"
            ),
            Self::TransposeHasNoOperand => "the LM-head weight transpose has no \
                 input operand (malformed tape)"
                .to_string(),
            Self::WeightRankNot2 { rank } => format!(
                "the LM-head weight W is rank {rank}; the fused kernel strides \
                 it as a 2-D [V, H] matrix, so a rank-{rank} weight would be \
                 read incorrectly. Refused deliberately (CFTP v10 item 5)"
            ),
        }
    }
}

/// CFTP §4.4 G3 (Sprint v3-1, review Finding 1):
/// matcher output for `try_match_fused_linear_ce_pattern`.
///
/// Carries both the substitution inputs (`x_var`, `w_var`,
/// `bias_var`) AND the three upstream op result VarIds that produced
/// the now-dead `Transpose(W) → Matmul(x, W^T) → Add(matmul, bias)`
/// chain.  After the substitution emits a `PrimalOp::FusedLinearCe`,
/// `prune_fused_lce_dead_chain` uses the three result-VarIds to
/// surgically remove the upstream ops — the lowerer has no DCE and
/// would otherwise physically run the dead chain, allocating + freeing
/// a `[B*S, V]` tensor per training step (1.5 GB at the v3-2 fp16
/// fixture shape).
#[derive(Debug, Clone, Copy)]
struct FusedLceMatch {
    x_var: VarId,
    w_var: VarId,
    /// `None` for a biasless head (bare `Matmul(x, Transpose(W))` with no
    /// `+ bias`) — Sprint 2.5. The substitution then places `w_var` in the
    /// bias input slot as a never-read placeholder and sets
    /// `has_bias: false` on the op.
    bias_var: Option<VarId>,
    transpose_result_var: VarId,
    matmul_result_var: VarId,
    /// `None` when there is no Add (biasless head).
    add_result_var: Option<VarId>,
    /// Sprint 2.5 reshape see-through: result VarIds of up to two chained
    /// `Passthrough("reshape")` ops between the head and the loss
    /// (`[B,S,V] -> [B*S,V]` flattening). Members of the dead chain for
    /// pruning purposes; `None` slots are unused.
    reshape_result_vars: [Option<VarId>; 2],
}

impl FusedLceMatch {
    /// True when the matcher descended through at least one reshape —
    /// the tape-level x is then 3-D `[B, S, H]` (the flatten the user
    /// wrote applied to the logits, not to x).
    fn saw_reshape(&self) -> bool {
        self.reshape_result_vars.iter().any(Option::is_some)
    }
}

/// One queued dead-chain prune, plus what it takes to UNDO the substitution
/// that queued it.
///
/// Item 4: an explicit `@fused_lm_ce` that leaves the composite chain live is
/// a broken promise and must be a hard error — the user named the kernel. An
/// *inferred* fusion is a different contract: the program compiled fine
/// yesterday, and `--pretrain-optimized` turning it into a compile error would
/// be a regression caused entirely by the compiler's own initiative. So an
/// inferred substitution that turns out to have a live logits consumer is
/// rolled back to the composite `CrossEntropyLoss` instead.
///
/// The rollback is exact because the prune is DEFERRED: nothing has been
/// removed from the tape yet, so restoring the op's kind and inputs restores
/// the pre-substitution tape byte for byte.
#[derive(Debug, Clone)]
struct PendingFusedLcePrune {
    m: FusedLceMatch,
    /// `false` for an explicit decorator — a live consumer is then fatal.
    inferred: bool,
    /// Result VarId of the emitted `FusedLinearCe` op (== the `cross_entropy`
    /// result), so the undo can find the one op to rewrite.
    fused_result_var: VarId,
    /// The two operands the composite `CrossEntropyLoss` had.
    logits_var: VarId,
    targets_var: VarId,
    /// `Some([B, S, V])` when the pre-reshape logits' shape is proven and
    /// `.shape` reads of it may be folded to a constant. `None` for the
    /// explicit-decorator path, which must keep declining on a live consumer:
    /// the decorator's hints are the user's assertion about the head, not a
    /// derivation the compiler made, so folding on them would put a number
    /// nobody checked into a shape the program then reshapes by.
    logits_dims: Option<Vec<i64>>,
}

/// The four numbers `PrimalOp::FusedLinearCe` is built from.
///
/// A named struct rather than four positional `u32`s because `batch_size` and
/// `seq_len` are adjacent, same-typed, and only ever consumed as a product —
/// transposing them is invisible everywhere downstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FusedHeadDims {
    vocab_size: u32,
    hidden_size: u32,
    batch_size: u32,
    seq_len: u32,
}

/// A proven inference, ready to emit.
#[derive(Debug, Clone, Copy)]
struct InferredSubstitution {
    m: FusedLceMatch,
    dims: FusedHeadDims,
    /// Chosen, not defaulted: the codegen default (1024) exceeds any vocab
    /// below 1024 and `validate` would reject it as a hard CodegenError with
    /// no source span. A decorator's author can pass `vocab_tile=`; inference
    /// has to pick one that is valid for the vocab it just read.
    vocab_tile: u32,
}

/// What an inferred head resolved to, for the execution marker.
///
/// Item 4: the marker is not decoration. `[fused-lm-ce]` declines were already
/// visible, but a SILENT success is indistinguishable from the fusion never
/// having been considered — which is the exact ambiguity that let the 8.5%
/// live only in a benchmark harness. Printing the four numbers also makes an
/// inference bug legible: a wrong `rows` shows up here before the runtime
/// target-length guard fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferredHead {
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub batch_size: u32,
    pub seq_len: u32,
    pub has_bias: bool,
}

/// Everything the `cross_entropy` arm needs to decide whether it may install a
/// fused head the user did not ask for by name.
#[derive(Debug, Clone)]
pub struct LmHeadInferenceCtx {
    pub mode: crate::lm_head_inference::LmHeadFusion,
    /// Proven row count, or the reason it could not be proven.
    pub loader: crate::lm_head_inference::LoaderScan,
}

// There is deliberately no dtype field here. The decorator's `dtype=` is an
// opt-in DOWNCAST (CFTP v6 inserts `nsl_tensor_to_bf16` on x/W/bias), which
// trades numerics for bandwidth. An inferred head leaves
// `active_fused_ce_config` unset, so `fused_ce_dtype_for_compiler` resolves
// tag 0 = f32 — the byte-identity path. Inferring a downcast the user did not
// ask for would change training numerics on the strength of a flag whose
// stated job is to pick the best VALIDATED stack.

/// One `fused_kl_ce(...)` call as the extraction lowered it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlCeCall {
    /// The call-site alpha, when it is a numeric literal.
    pub alpha: Option<f64>,
    /// The call-site temperature, when it is a numeric literal.
    pub temperature: Option<f64>,
    /// `true`: the fused kernel computes it. `false`: the standard-library
    /// composite was inlined.
    pub fused: bool,
}

/// One body being inlined into the block's Wengert list.
#[derive(Debug, Clone)]
enum InlineFrame {
    /// A free function (`inline_user_fn`). Inside it, a name is one of its
    /// parameters or locals, and a value, never a model resolved by name.
    Function {
        name: String,
        /// `None`: declared in the module being compiled; `Some(path)`:
        /// in that imported module.
        module: Option<String>,
    },
    /// A model method (`inline_method_body`), with the module that declares
    /// the model.
    Method { module: Option<String> },
}

/// The parameters of `fn_def` and every name a `let` in its body declares,
/// at any depth: the names an inlined body may assign to.
fn function_own_names(fn_def: &nsl_ast::decl::FnDef) -> HashSet<nsl_ast::Symbol> {
    fn collect(stmts: &[nsl_ast::stmt::Stmt], out: &mut HashSet<nsl_ast::Symbol>) {
        for stmt in stmts {
            match &stmt.kind {
                StmtKind::VarDecl { pattern, .. } => {
                    if let nsl_ast::pattern::PatternKind::Ident(sym) = &pattern.kind {
                        out.insert(*sym);
                    }
                }
                StmtKind::If { then_block, elif_clauses, else_block, .. } => {
                    collect(&then_block.stmts, out);
                    for (_, block) in elif_clauses {
                        collect(&block.stmts, out);
                    }
                    if let Some(block) = else_block {
                        collect(&block.stmts, out);
                    }
                }
                _ => {}
            }
        }
    }
    let mut out: HashSet<nsl_ast::Symbol> = fn_def.params.iter().map(|p| p.name).collect();
    collect(&fn_def.body.stmts, &mut out);
    out
}

/// Whether every statement of a function body, at any depth, is one the
/// extraction implements; otherwise why not. `extract_stmt` lets other kinds
/// pass as a no-op (a decorated statement, a `match`, a nested block), but
/// for an inlined function the extraction IS the function: a statement it
/// skipped would simply not happen.
///
/// Assignments are the subtle case. The extraction rebinds a name to a new
/// value; it implements no write into a tensor, a container or a field, and
/// a name the function does not own (one of its parameters or a `let` of
/// its own) would be an outer variable whose update the graph never makes.
/// Such a body is not inlined. (It used to be: `y[0, 0] = 0.0` vanished
/// from the inlined function, and the loss came out as if it had not been
/// written.)
fn body_is_extractable(
    stmts: &[nsl_ast::stmt::Stmt],
    own: &HashSet<nsl_ast::Symbol>,
    interner: &Interner,
) -> Result<(), String> {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, value: Some(_), .. } => {
                if !matches!(pattern.kind, nsl_ast::pattern::PatternKind::Ident(_)) {
                    return Err("it destructures a value in a `let`".to_string());
                }
            }
            StmtKind::Return(Some(_)) | StmtKind::Expr(_) => {}
            StmtKind::Assign { target, .. } => match &target.kind {
                ExprKind::Ident(sym) if own.contains(sym) => {}
                ExprKind::Ident(sym) => {
                    return Err(format!(
                        "it assigns to `{}`, which is neither one of its parameters nor one of \
                         its locals",
                        interner.resolve(sym.0).unwrap_or("?")
                    ));
                }
                _ => {
                    return Err(
                        "it writes through a subscript or a field (`y[i, j] = ...`, \
                         `obj.field = ...`), which source AD does not implement"
                            .to_string(),
                    );
                }
            },
            StmtKind::If { then_block, elif_clauses, else_block, .. } => {
                body_is_extractable(&then_block.stmts, own, interner)?;
                for (_, block) in elif_clauses {
                    body_is_extractable(&block.stmts, own, interner)?;
                }
                if let Some(block) = else_block {
                    body_is_extractable(&block.stmts, own, interner)?;
                }
            }
            // A loop is unrolled only over a model array, and models do not
            // reach a free function.
            StmtKind::For { .. } => return Err("it has a `for` loop".to_string()),
            _ => return Err("its body has a statement source AD does not extract".to_string()),
        }
    }
    Ok(())
}

/// Whether `stmts` contains a `return` at any depth. Only called on bodies
/// [`body_is_extractable`] accepted, so `if` is the only nesting kind.
fn contains_return(stmts: &[nsl_ast::stmt::Stmt]) -> bool {
    stmts.iter().any(|stmt| match &stmt.kind {
        StmtKind::Return(_) => true,
        StmtKind::If { then_block, elif_clauses, else_block, .. } => {
            contains_return(&then_block.stmts)
                || elif_clauses.iter().any(|(_, b)| contains_return(&b.stmts))
                || else_block.as_ref().is_some_and(|b| contains_return(&b.stmts))
        }
        _ => false,
    })
}

/// Whether every statement of `block` binds or assigns one name.
fn only_binds_names(block: &nsl_ast::stmt::Block) -> bool {
    use nsl_ast::stmt::StmtKind;
    block.stmts.iter().all(|stmt| match &stmt.kind {
        StmtKind::VarDecl { pattern, value, .. } => {
            value.is_some() && matches!(pattern.kind, nsl_ast::pattern::PatternKind::Ident(_))
        }
        StmtKind::Assign { target, .. } => matches!(target.kind, nsl_ast::expr::ExprKind::Ident(_)),
        _ => false,
    })
}

/// Whether every `return` of a function body is its last action: the body
/// ends in a `return`, or in an if/else whose every arm does, and nothing
/// before that returns. This is the shape the extraction's if/else merge
/// turns into a `Select`; an early return followed by more statements is
/// not (the later `return` would simply replace it).
fn returns_only_in_tail_position(stmts: &[nsl_ast::stmt::Stmt]) -> bool {
    let Some((last, before)) = stmts.split_last() else {
        return false;
    };
    if contains_return(before) {
        return false;
    }
    match &last.kind {
        StmtKind::Return(Some(_)) => true,
        StmtKind::If { then_block, elif_clauses, else_block: Some(else_block), .. } => {
            returns_only_in_tail_position(&then_block.stmts)
                && elif_clauses.iter().all(|(_, b)| returns_only_in_tail_position(&b.stmts))
                && returns_only_in_tail_position(&else_block.stmts)
        }
        _ => false,
    }
}

impl<'a> WengertExtractor<'a> {
    pub fn new(interner: &'a Interner) -> Self {
        WengertExtractor {
            interner,
            type_map: None,
            list: WengertList {
                ops: Vec::new(),
                output: 0,
                var_names: HashMap::new(),
                var_types: HashMap::new(),
            },
            refused_f64: false,
            symbol_to_var: HashMap::new(),
            next_var: 0,
            is_static: true,
            param_symbols: HashSet::new(),
            self_context: None,
            model_method_bodies: HashMap::new(),
            no_grad_defs: HashSet::new(),
            model_field_types: HashMap::new(),
            model_field_ranks: HashMap::new(),
            model_field_dims: HashMap::new(),
            model_field_scalar_values: HashMap::new(),
            context_to_model_type: HashMap::new(),
            symbol_name_overrides: HashMap::new(),
            model_instance_types: HashMap::new(),
            named_param_vars: Vec::new(),
            synth_call_names: HashMap::new(),
            synth_member_names: HashMap::new(),
            checkpoint_policies: HashMap::new(),
            next_subgraph_id: 0,
            fused_ce_config: None,
            known_ranks: HashMap::new(),
            known_dims: HashMap::new(),
            known_scalar_values: HashMap::new(),
            const_config_vars: std::collections::HashSet::new(),
            lm_head_inference: None,
            inferred_heads: Vec::new(),
            inference_declines: Vec::new(),
            pending_fused_lce_prunes: Vec::new(),
            fused_lce_declines: Vec::new(),
            fp8_compute_methods: HashSet::new(),
            inlined_fp8_methods: std::collections::BTreeSet::new(),
            pending_refusal: None,
            fused_lce_substitutions: 0,
            fused_kl_ce_config: None,
            distill_loss_alpha_temp: (None, None),
            kl_ce_calls: Vec::new(),
            local_fn_bodies: HashMap::new(),
            imported_fns: crate::ImportedFunctions::default(),
            inline_frames: Vec::new(),
            inline_decline: None,
            inlined_user_fns: std::collections::BTreeSet::new(),
            frozen_inline_depth: 0,
            frozen_model_roots: HashSet::new(),
            frozen_input_vars: Vec::new(),
            var_nodes: HashMap::new(),
            block: None,
            module_consts: HashMap::new(),
            field_leaves: HashMap::new(),
            field_reads: HashMap::new(),
            returned: false,
        }
    }

    /// Cycle-10 §5.3 Task 5: builder-style installer for per-function
    /// `@checkpoint(policy=...)` policies. Sibling to the existing
    /// `set_model_method_bodies` / `set_model_field_types` / `set_synth_*`
    /// installers. Wire-up flows from `EffectChecker::checkpoint_policies()`
    /// through `crates/nsl-cli/src/loader.rs` (Task 6).
    ///
    /// Empty map = no checkpointing transformations = byte-identity preserved
    /// at default. Non-empty map activates `apply_checkpoint_policy` after
    /// extraction to perform transitive stamping + `PrologueRecompute` emission.
    pub fn with_checkpoint_policies(
        mut self,
        policies: HashMap<String, CheckpointPolicy>,
    ) -> Self {
        self.checkpoint_policies = policies;
        self
    }

    /// A refusal recorded during a failed extraction (see the field doc):
    /// the caller must abort the compile with this message instead of
    /// falling back to tape AD. Only meaningful when extraction failed —
    /// a successful extraction never leaves one set on the emitting paths.
    pub fn pending_refusal(&self) -> Option<&str> {
        self.pending_refusal.as_deref()
    }

    /// Cycle-10 §5.3 Task 5: allocate a fresh `SubgraphId` for a recompute
    /// subgraph. v1 is singleton-per-`@checkpoint`-fn so a single allocation
    /// per call site suffices. Monotonically increments for tests + multi-fn
    /// compile units.
    pub(crate) fn alloc_subgraph_id(&mut self) -> SubgraphId {
        let id = self.next_subgraph_id;
        self.next_subgraph_id = self.next_subgraph_id.saturating_add(1);
        SubgraphId(id)
    }

    /// Cycle-10 §5.3 Task 5: transitive stamping pass.
    ///
    /// Caller is the per-fn extraction site (`stmt.rs` grad-block or
    /// `binary_codegen.rs` forward-fn). Pre: `extract_stmts(fn_body)` ran
    /// successfully on the extractor.
    ///
    /// Behavior:
    ///   - If `checkpoint_policies` does not contain `fn_name`, no-op.
    ///     This is the byte-identity branch.
    ///   - If keyed with `CheckpointPolicy::Full`, walk the entire current
    ///     tape and stamp every previously-emitted `WengertOp.checkpointed = true`
    ///     (the prologue subgraph in v1 = everything upstream of the
    ///     persisted attention residency). v1 prologue is everything in
    ///     scope because the @checkpoint fn body IS the prologue +
    ///     attention chain, and only forward-input `Input` / `Param` ops
    ///     are exempt (they are entry-of-function args, not recomputed).
    ///   - Allocate a fresh `SubgraphId` via `alloc_subgraph_id` and emit
    ///     exactly one `PrimalOp::PrologueRecompute { subgraph_id }` marker
    ///     onto the tape at the boundary point (the current tape tail).
    ///     The codegen-side dispatch fork at Task 9 consumes this marker.
    ///
    /// W13 invariant: cos/sin saves channel lives at the PTX-param layer
    /// (`flash_attention.rs:1138-1142` cos_ptr/sin_ptr), NOT on
    /// `CshaSavePointers`. This pass therefore does NOT touch
    /// `csha_apply.rs:365-382`. Wengert-level suppression here applies
    /// only to RoPE primal-op intermediates (mul/sub/add/tensor_cat) by
    /// virtue of stamping `checkpointed=true` — the lowerer reads this
    /// flag to skip save-pointer emission.
    pub fn apply_checkpoint_policy(&mut self, fn_name: &str) {
        let Some(policy) = self.checkpoint_policies.get(fn_name).copied() else {
            return;
        };
        match policy {
            CheckpointPolicy::Full => {
                // Stamp every previously-emitted op as checkpointed EXCEPT
                // function-entry roots (Input / Param). The roots are not
                // "recomputed" — they are the args the caller passed in.
                for op in self.list.ops.iter_mut() {
                    match op.op {
                        PrimalOp::Input(_) | PrimalOp::Param(_) => {}
                        _ => op.checkpointed = true,
                    }
                }

                // Emit exactly one PrologueRecompute marker at the boundary.
                // alloc_subgraph_id() returns a fresh, monotonic id.
                let subgraph_id = self.alloc_subgraph_id();
                let marker_var = self.alloc_var();
                let op_id = self.list.ops.len() as u32;
                self.push_op(WengertOp {
                    id: op_id,
                    result: marker_var,
                    op: PrimalOp::PrologueRecompute { subgraph_id },
                    inputs: vec![],
                    saved_for_backward: false,
                    checkpointed: true,
                });
            }
        }
    }

    /// CFTP §4.4 G3 (Sprint 4): builder method for plumbing the
    /// `@fused_lm_ce` decorator config into builtin recognition.  Callers
    /// (compiler/train-block lowering) thread
    /// `compiler.active_fused_ce_config` (CFTP v10 item 3; pre-v10:
    /// `compiler.fused_ce_configs[0]`) here when the active train block
    /// carries the decorator and v1's opt-in gate is satisfied.
    /// Item 6: reasons the fused linear-CE substitution declined, in the
    /// order the `cross_entropy` calls were seen.
    ///
    /// Only populated while an `@fused_lm_ce(enabled = true)` decorator is
    /// active — with the decorator absent or disabled the composite path is
    /// what the program asked for, so there is nothing to report.
    pub fn fused_lce_declines(&self) -> &[FusedLceDecline] {
        &self.fused_lce_declines
    }

    /// Item 9 phase 2: mirror `Compiler::features.fp8_compute_methods` into
    /// this extractor so inline sites can recognise a decorated method.
    ///
    /// Leaving this unset (the default) disables the refusal entirely, which
    /// is what every extractor built outside the train/grad lowering wants.
    pub fn set_fp8_compute_methods(&mut self, methods: HashSet<String>) {
        self.fp8_compute_methods = methods;
    }

    /// Item 9 phase 2: the `@fp8_compute` model methods whose bodies were
    /// inlined into this Wengert list, `"ModelName::method_name"`, sorted.
    ///
    /// Non-empty means the decorator was silently dropped — source-AD
    /// lowering has no FP8 path — so the caller must refuse rather than emit
    /// f32 matmuls under an FP8 banner.
    pub fn inlined_fp8_methods(&self) -> Vec<String> {
        self.inlined_fp8_methods.iter().cloned().collect()
    }

    /// Item 6: how many `cross_entropy` / `fused_linear_ce` calls actually
    /// became a `PrimalOp::FusedLinearCe`.
    ///
    /// Survives `apply_pending_fused_lce_prunes` (which drains the prune
    /// queue), so it stays answerable after lowering has begun.
    pub fn fused_lce_substitution_count(&self) -> usize {
        self.fused_lce_substitutions
    }

    pub fn with_fused_ce_config(
        mut self,
        cfg: Option<crate::FusedCeDecoratorConfig>,
    ) -> Self {
        self.fused_ce_config = cfg;
        self
    }

    /// CPKD: install the active `@fused_kl_ce` decorator config plus the
    /// distill `loss:` section's (alpha, temperature) for the call-site
    /// literal cross-check.
    pub fn with_fused_kl_ce_config(
        mut self,
        cfg: Option<crate::FusedKlCeDecoratorConfig>,
        loss_alpha: Option<f64>,
        loss_temperature: Option<f64>,
    ) -> Self {
        self.fused_kl_ce_config = cfg;
        self.distill_loss_alpha_temp = (loss_alpha, loss_temperature);
        self
    }

    /// Install the free functions source AD may inline: those of the module
    /// being compiled, and those of the modules it imports (see the
    /// `local_fn_bodies` / `imported_fns` field docs for how the two
    /// differ).
    pub fn set_user_fn_bodies(
        &mut self,
        local: HashMap<String, nsl_ast::decl::FnDef>,
        imported: crate::ImportedFunctions,
    ) {
        self.local_fn_bodies = local;
        self.imported_fns = imported;
    }

    /// The module a call being extracted is written in: `None` for the
    /// module being compiled, `Some(path)` for an imported one.
    fn current_module(&self) -> Option<&str> {
        self.inline_frames.last().and_then(|frame| match frame {
            InlineFrame::Function { module, .. } | InlineFrame::Method { module } => module.as_deref(),
        })
    }

    /// Whether the code being extracted is the body of an inlined free
    /// function (and not a method that function's caller inlined).
    fn in_function_frame(&self) -> bool {
        matches!(self.inline_frames.last(), Some(InlineFrame::Function { .. }))
    }

    /// The function a call to `name` written in the current module names,
    /// when that module declares one: the module being compiled, or the
    /// imported module the body being extracted came from.
    fn own_module_fn(&self, name: &str) -> Option<nsl_ast::decl::FnDef> {
        match self.current_module() {
            None => self.local_fn_bodies.get(name).cloned(),
            Some(module) => self.imported_fns.by_module.get(module).and_then(|fns| fns.get(name)).cloned(),
        }
    }

    /// Record why the innermost inlined function cannot be extracted; the
    /// first reason wins.
    fn note_inline_decline(&mut self, why: String) {
        if self.in_function_frame() && self.inline_decline.is_none() {
            self.inline_decline = Some(why);
        }
    }

    /// Whether `expr`, in the code being extracted, denotes a model
    /// instance (or an array of them) rather than a value: `self`, an
    /// instance the block registered, or a field path that names a nested
    /// model. Inside an inlined free function nothing does: models cannot
    /// be passed in (see `inline_user_fn`).
    fn expr_denotes_model(&self, expr: &nsl_ast::expr::Expr) -> bool {
        if self.in_function_frame() {
            return false;
        }
        match &expr.kind {
            ExprKind::Paren(inner) => self.expr_denotes_model(inner),
            ExprKind::SelfRef => self.self_context.is_some(),
            ExprKind::Ident(sym) => {
                let name = self
                    .symbol_name_overrides
                    .get(sym)
                    .cloned()
                    .unwrap_or_else(|| self.interner.resolve(sym.0).unwrap_or("?").to_string());
                self.model_instance_types.contains_key(sym) || self.context_to_model_type.contains_key(&name)
            }
            ExprKind::MemberAccess { .. } | ExprKind::Subscript { .. } => {
                let Some(path) = self.resolve_member_access_prefix(expr) else {
                    return false;
                };
                if self.context_to_model_type.contains_key(&path) {
                    return true;
                }
                // A field whose declared type is a model or an array of
                // models (only those are in `model_field_types`).
                path.rsplit_once('.').is_some_and(|(parent, field)| {
                    self.context_to_model_type
                        .get(parent)
                        .and_then(|ty| self.model_field_types.get(ty))
                        .is_some_and(|fields| fields.contains_key(field))
                })
            }
            _ => false,
        }
    }

    /// The `fused_kl_ce(...)` calls this extraction lowered (see the field).
    pub fn kl_ce_calls(&self) -> &[KlCeCall] {
        &self.kl_ce_calls
    }

    fn alloc_var(&mut self) -> VarId {
        let id = self.next_var;
        self.next_var += 1;
        id
    }

    /// The trainable parameter (its name) a gradient into `v` would reach,
    /// if any: a walk back over the tape so far along the edges the AD rules
    /// differentiate (an embedding's table, not its indices; nothing through
    /// a shape read) to the `Param` leaves, trainable as `stmt.rs` decides
    /// (`is_trainable_param_leaf_name`).
    fn trainable_param_behind(&self, v: VarId) -> Option<String> {
        let producers: HashMap<VarId, &WengertOp> = self.list.ops.iter().map(|o| (o.result, o)).collect();
        let mut stack = vec![v];
        let mut seen = HashSet::new();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            let Some(op) = producers.get(&v) else { continue };
            match &op.op {
                PrimalOp::Param(name) if crate::stmt::is_trainable_param_leaf_name(name) => return Some(name.clone()),
                PrimalOp::Param(_) => {}
                _ => stack.extend(crate::ad_rules::apply_ad_rule(op, v).into_iter().map(|a| a.input_var)),
            }
        }
        None
    }

    /// Push a WengertOp and auto-tag its result VarId with the correct WengertType.
    fn push_op(&mut self, op: WengertOp) {
        let ty = result_type(&op, &self.list.var_types);
        self.list.var_types.insert(op.result, ty);
        self.list.ops.push(op);
    }

    /// Item 4: the four numbers a fused head is built from, whether they came
    /// from a hand-written decorator or from inference.
    ///
    /// Bundled so `emit_fused_lce_substitution` cannot be called with the
    /// batch and sequence arguments transposed — they are both `u32`, they are
    /// adjacent, and only their PRODUCT is ever used downstream, so swapping
    /// them is both easy and undetectable at runtime.
    fn emit_fused_lce_substitution(
        &mut self,
        result: VarId,
        dims: FusedHeadDims,
        vocab_tile: Option<u32>,
        m: FusedLceMatch,
        logits_var: VarId,
        targets_var: VarId,
        inferred: bool,
    ) {
        let vt = vocab_tile.unwrap_or(
            crate::fused_linear_ce::FusedLinearCEConfig::default().vocab_tile,
        );
        let is_large = dims.vocab_size > crate::fused_linear_ce::LARGE_VOCAB_THRESHOLD;
        // Sprint 2.5: a biasless head has no bias VarId — carry w_var as a
        // never-read placeholder so the 4-wide input convention (and targets
        // at inputs[3]) survives.
        let has_bias = m.bias_var.is_some();
        let four = vec![
            m.x_var,
            m.w_var,
            m.bias_var.unwrap_or(m.w_var),
            targets_var,
        ];
        self.push_op(WengertOp {
            id: self.list.ops.len() as u32,
            result,
            op: PrimalOp::FusedLinearCe {
                vocab_size: dims.vocab_size,
                hidden_size: dims.hidden_size,
                batch_size: dims.batch_size,
                seq_len: dims.seq_len,
                vocab_tile: vt,
                ignore_index: -100,
                is_large,
                has_bias,
                x_rank3: m.saw_reshape(),
            },
            inputs: four,
            saved_for_backward: false,
            checkpointed: false,
        });
        // Review Finding 1: defer the prune of the now-dead upstream composite
        // chain (Transpose → Matmul → Add) until finalize(). By then the whole
        // tape is built, so the "is this VarId consumed elsewhere?" check is
        // exact — no false-positive prunes from later ops that haven't been
        // pushed yet.
        // Only an INFERRED head folds shape reads, and only when the matcher
        // saw a reshape (so the pre-reshape logits are rank-3 `[B, S, V]`).
        let logits_dims = (inferred && m.saw_reshape()).then(|| {
            vec![
                dims.batch_size as i64,
                dims.seq_len as i64,
                dims.vocab_size as i64,
            ]
        });
        self.pending_fused_lce_prunes.push(PendingFusedLcePrune {
            m,
            inferred,
            fused_result_var: result,
            logits_var,
            targets_var,
            logits_dims,
        });
        self.fused_lce_substitutions += 1;
    }

    /// Item 4 — decide whether this `cross_entropy` may become a fused head
    /// that nobody wrote a decorator for.
    ///
    /// Every "no" is recorded with its reason, because the whole failure mode
    /// this closes is a fusion that quietly does not happen. `Auto` prints the
    /// reasons; `Require` refuses on them.
    fn try_infer_fused_lm_head(&mut self, logits_var: VarId) -> Option<InferredSubstitution> {
        let ctx = self.lm_head_inference.clone()?;
        if !ctx.mode.is_on() {
            return None;
        }

        // Order matters for the diagnostic, not for correctness: check the
        // CHAIN first, so a program whose loss is not an LM head at all (an
        // auxiliary classifier, a distillation term) reports "this is not an
        // LM head" rather than complaining about its DataLoader.
        let m = match self.try_match_fused_linear_ce_pattern(logits_var) {
            Ok(m) => m,
            Err(reason) => {
                self.inference_declines.push(reason.describe());
                return None;
            }
        };

        let Some(dims) = self.known_dims.get(&m.w_var) else {
            self.inference_declines.push(
                "the LM-head weight's dimensions are not derivable at compile time \
                 (its model field has no shape-literal initializer or Tensor<[..]> \
                 annotation), so vocab_size and hidden_size cannot be proven"
                    .to_string(),
            );
            return None;
        };
        // The matcher's `known_ranks` guard already refuses a non-rank-2 W when
        // the rank is known — but it FIRES when the rank is unknown, and this
        // is the affirming direction, so re-check rather than inherit.
        if dims.len() != 2 {
            self.inference_declines.push(format!(
                "the LM-head weight is rank {}; the fused kernel strides it as a \
                 2-D [V, H] matrix",
                dims.len()
            ));
            return None;
        }
        let (Ok(vocab_size), Ok(hidden_size)) =
            (u32::try_from(dims[0]), u32::try_from(dims[1]))
        else {
            self.inference_declines.push(format!(
                "the LM-head weight's dims {:?} are not representable as the u32 \
                 (vocab_size, hidden_size) the fused op carries",
                dims
            ));
            return None;
        };
        // `FusedLinearCEConfig::validate` rejects these deeper in the pipeline,
        // as a CodegenError with no source location. A decorator earns that:
        // the user asserted the shape. Inference has to check them here, or
        // `--fuse-lm-head auto` would turn "this head is not eligible" into a
        // hard build failure for a program that compiled fine before the flag.
        if !hidden_size.is_multiple_of(32) {
            self.inference_declines.push(format!(
                "the LM-head hidden size is {hidden_size}; the fused kernel needs \
                 a multiple of 32"
            ));
            return None;
        }
        if vocab_size > crate::fused_linear_ce::MAX_VOCAB_HARD_CEILING {
            self.inference_declines.push(format!(
                "the LM-head vocab is {vocab_size}, above the fused kernel's hard \
                 ceiling of {}",
                crate::fused_linear_ce::MAX_VOCAB_HARD_CEILING
            ));
            return None;
        }
        // The inner vocab-tile fill is done by 128 threads in lockstep, so the
        // tile must be a positive multiple of 128 that fits in the vocab —
        // which no vocab below 128 admits.
        const TILE_GRANULE: u32 = 128;
        let default_tile =
            crate::fused_linear_ce::FusedLinearCEConfig::default().vocab_tile;
        let vocab_tile = default_tile.min(vocab_size - vocab_size % TILE_GRANULE);
        if vocab_tile == 0 {
            self.inference_declines.push(format!(
                "the LM-head vocab is {vocab_size}; the fused kernel's vocab tile \
                 must be a multiple of {TILE_GRANULE} and fit inside the vocab, \
                 which no vocab below {TILE_GRANULE} allows"
            ));
            return None;
        }

        // The row count is the one fact the tape cannot supply.
        let Some(facts) = ctx.loader.facts() else {
            self.inference_declines.push(
                ctx.loader
                    .reason()
                    .unwrap_or("the token-row count could not be proven")
                    .to_string(),
            );
            return None;
        };

        Some(InferredSubstitution {
            m,
            dims: FusedHeadDims {
                vocab_size,
                hidden_size,
                batch_size: facts.batch_size,
                seq_len: facts.seq_len,
            },
            vocab_tile,
        })
    }

    /// CFTP §4.4 G3 (Sprint v3-1) — auto-substitution pattern matcher.
    ///
    /// Walks the Wengert list backwards from `logits_var` looking for the
    /// canonical stdlib `fused_linear_ce` decomposition:
    ///
    /// ```text
    ///   logits_var = Add(Matmul(x, Transpose(W, 0, 1)), bias)
    /// ```
    ///
    /// On match, returns `Some((x_var, W_var, bias_var))`. Returns `None` on
    /// any structural mismatch (different op chain, missing transpose,
    /// missing bias add, producers not present in `self.list`, etc.).
    ///
    /// The caller (the `"cross_entropy"` builtin recognition arm) checks
    /// `Some(_)` together with `fused_ce_config.enabled` AND fully-populated
    /// shape hints before emitting a `PrimalOp::FusedLinearCe` substitution.
    /// In all other cases the caller falls through to the standard
    /// `PrimalOp::CrossEntropyLoss` lowering — preserving the regression
    /// invariant that programs without `@fused_lm_ce` keep the composite path.
    ///
    /// Edge cases handled:
    ///   * `bias` is required by v1's fused FFI signature, so a bare
    ///     `Matmul(x, Transpose(W))` (no add) does NOT match.  Sprint v4-3
    ///     deferral: a bias-free PTX variant is feasible but would require
    ///     emitter forks (`emit_fwd_kernel_no_bias` + `emit_bwd_kernel_no_bias`
    ///     etc. — comparable LOC to the bf16 sprint).  A cheaper host-side
    ///     workaround (caller allocates+zeros a `[V]` scratch buffer) was
    ///     considered for v4-3 but not landed because the upstream
    ///     decorator/wengert path has no hook to inject scratch alloc
    ///     today; tracked for v5+.
    ///   * `Transpose` must be over the last two dims of a 2D weight tensor.
    ///     Sprint v4-3 widens this beyond the strict stdlib
    ///     `transpose(W, 0, 1)` rewrite — `transpose(W, 1, 0)` and the
    ///     negative-dim form `transpose(W, -2, -1)` (encoded via
    ///     `encode_transpose_dim` as `(usize::MAX - 1, usize::MAX)`) and its
    ///     swap `transpose(W, -1, -2)` are now all accepted.  All three
    ///     forms are semantically identical on a 2D tensor — the previous
    ///     refusal was over-strict and forced idiomatic NSL code (which
    ///     prefers negative dims for rank-agnostic transposes) onto the
    ///     slower composite path.
    ///
    ///     LATENT 3-D+ RISK (adversarial review Findings 1 + 8): the matcher
    ///     does NOT structurally verify that `W` is rank-2 — it accepts
    ///     `W` via the transpose's first input slot regardless of declared
    ///     rank.  Every PTX emitter indexes `W` as `W[v*H + h]` (rank-2
    ///     `[V, H]`); a user who wrote `matmul(x, transpose(W3D, -2, -1))
    ///     + bias` over a rank-3 `W3D` (e.g. an MoE expert stack `[D, V, H]`
    ///     or a head-major `[heads, V, H]` layout) would have the matcher
    ///     silently fire, the fused FFI stride through `W3D` as if it were
    ///     `[V, H]`, and produce wrong forward logits + wrong dW gradients
    ///     with no diagnostic.
    ///
    ///     RESOLVED (v10, PR #294): structural rank enforcement now exists
    ///     for known-rank `W` — the matcher consults the `known_ranks`
    ///     table (populated via `register_input_with_rank` /
    ///     `register_param_with_rank` and, for model-field weights,
    ///     `set_model_field_ranks` + `resolvable_tensor_rank`) and returns
    ///     `None` when `W`'s declared rank is not exactly 2 (guard at the
    ///     `known_ranks.get(&w_var)` check below).  Only the
    ///     unknown/absent-shape-hint path remains conservative-fire; the
    ///     defensive layers there are the upstream type system, the
    ///     decorator's `(vocab_size, hidden_size)` shape contract, and the
    ///     negative-test coverage in
    ///     `fused_linear_ce_auto_substitution.rs` (rank-3 W → no
    ///     substitution).
    ///   * No-transpose W layout (`Matmul(x, W)` with W already `[H, V]`)
    ///     is NOT accepted.  Sprint v4-3 deferral: the runtime FFI at
    ///     `crates/nsl-runtime/src/fused_linear_ce.rs` (`w_ptr` doc) and
    ///     every PTX emitter indexes W as `[V, H]` (`W[v*H + h]`).  An
    ///     `[H, V]` path needs a new emitter variant + new FFI symbol
    ///     (`nsl_fused_linear_ce_forward_w_hv` or similar) — comparable
    ///     LOC to the bf16 sprint; tracked for v5+.
    ///   * Add operands may appear in either order:
    ///     `Add(Matmul(...), bias)` and `Add(bias, Matmul(...))` both match.
    ///
    /// Returns `FusedLceMatch` carrying both the substitution inputs
    /// (`x_var`, `w_var`, `bias_var`) AND the three upstream op result
    /// VarIds (`logits_var` = add result, `matmul_result_var`,
    /// `w_transposed_var` = transpose result).  The caller uses the
    /// upstream VarIds to prune the now-dead composite chain from
    /// `self.list.ops` — without pruning, the lowerer (which iterates
    /// every op with no DCE — see `wengert_lower.rs:72-94`) would
    /// physically run the transpose + matmul + add producing a
    /// `[B*S, V]` tensor that nothing consumes, wasting ~1.5 GB at
    /// V=49152/H=4096/B=2/S=4096 per training step (review Finding 1).
    fn try_match_fused_linear_ce_pattern(
        &self,
        logits_var: VarId,
    ) -> Result<FusedLceMatch, FusedLceDecline> {
        // Sprint 2.5 — reshape see-through. Every model that produces
        // 3-D `[B, S, V]` logits flattens them before the loss
        // (`logits.reshape([B*S, V])`), which used to be the single most
        // common decline. A row-major flatten is a layout no-op for the
        // fused kernel (it operates on `rows = B*S` regardless), and the
        // decorator's four mandatory shape hints pin the intended
        // interpretation, so the matcher descends through up to two
        // chained single-tensor `Passthrough("reshape")` producers and
        // records their result VarIds as members of the dead chain.
        // A reshape the kernel could NOT honour (e.g. `[B,S,V] -> [B, S*V]`)
        // is unverifiable from the tape (shape args are runtime lists) but
        // also changes the composite CE's semantics itself — the decorator
        // opt-in with explicit vocab/hidden/batch/seq hints is the user's
        // assertion of the head shape.
        let mut reshape_result_vars: [Option<VarId>; 2] = [None, None];
        let mut head_var = logits_var;
        for slot in reshape_result_vars.iter_mut() {
            match self.list.find_producer(head_var) {
                Some(op)
                    if matches!(&op.op, PrimalOp::Passthrough(name) if name == "reshape")
                        && !op.inputs.is_empty() =>
                {
                    *slot = Some(op.result);
                    head_var = op.inputs[0];
                }
                _ => break,
            }
        }
        let Some(head_op) = self.list.find_producer(head_var) else {
            return Err(FusedLceDecline::LogitsHasNoProducer);
        };
        // Sprint 2.5 — biasless heads. `Add(Matmul(x, W^T), bias)` and a
        // bare `Matmul(x, W^T)` (the weight-tied coder50m head) both match;
        // the latter sets `has_bias: false` downstream.
        let (matmul_op, bias_var, add_result_var) = match &head_op.op {
            PrimalOp::Matmul => (head_op, None, None),
            PrimalOp::Add => {
                let add_op = head_op;
                if add_op.inputs.len() != 2 {
                    return Err(FusedLceDecline::AddArity {
                        inputs: add_op.inputs.len(),
                    });
                }
                // Inspect both Add operands — Matmul may be on either side.
                let lhs = add_op.inputs[0];
                let rhs = add_op.inputs[1];
                let lhs_op = self.list.find_producer(lhs);
                let rhs_op = self.list.find_producer(rhs);
                let (matmul_op, bias_var) = match (
                    lhs_op.map(|o| &o.op),
                    rhs_op.map(|o| &o.op),
                ) {
                    // `lhs_op`/`rhs_op` are already `Some` in the arms that
                    // read them — the pattern matched on their contents — so
                    // the `expect` is unreachable rather than a silent `?`
                    // bail that would report the wrong decline reason.
                    (Some(PrimalOp::Matmul), _) => {
                        (lhs_op.expect("matched Some above"), rhs)
                    }
                    (_, Some(PrimalOp::Matmul)) => {
                        (rhs_op.expect("matched Some above"), lhs)
                    }
                    _ => return Err(FusedLceDecline::NoMatmulOperand),
                };
                (matmul_op, Some(bias_var), Some(add_op.result))
            }
            other => {
                return Err(FusedLceDecline::LogitsProducerNotAdd {
                    producer: describe_primal_op(other),
                })
            }
        };
        // Review Finding 3: reject `Add(Matmul, Matmul)` and other
        // patterns where the "bias" slot would receive a high-rank
        // tensor.  The arm above picks the FIRST Matmul-producing
        // operand as the matmul leg and treats the OTHER Add operand
        // as `bias_var`.  If `bias_var` is itself the output of a
        // Matmul (e.g. `matmul(x1, W1^T) + matmul(x2, W2^T)`), the
        // substituted fused FFI will dereference its bias_ptr as a
        // dense `[V]` vector — reading garbage from a `[B*S, V]`
        // matmul intermediate.  Same hazard for
        // `ScaledDotProductAttention` (high-rank output) and `Conv2d`
        // (if/when it appears).  Refuse the substitution and fall
        // through to the composite path.
        if let Some(bv) = bias_var
            && let Some(bias_producer) = self.list.find_producer(bv)
            && matches!(
                bias_producer.op,
                PrimalOp::Matmul | PrimalOp::ScaledDotProductAttention { .. }
            )
        {
            return Err(FusedLceDecline::BiasSlotIsHighRank {
                producer: describe_primal_op(&bias_producer.op),
            });
        }
        if matmul_op.inputs.len() != 2 {
            return Err(FusedLceDecline::MatmulArity {
                inputs: matmul_op.inputs.len(),
            });
        }
        let matmul_result_var = matmul_op.result;
        let x_var = matmul_op.inputs[0];
        let w_transposed_var = matmul_op.inputs[1];
        let Some(transpose_op) = self.list.find_producer(w_transposed_var) else {
            return Err(FusedLceDecline::WeightNotTransposed);
        };
        // Sprint v4-3: accept any of the four semantically-equivalent
        // last-two-dim transposes of a 2D weight tensor:
        //   * `transpose(W, 0, 1)` → `{0, 1}` (stdlib form)
        //   * `transpose(W, 1, 0)` → `{1, 0}` (operand swap; same matrix)
        //   * `transpose(W, -2, -1)` → `{usize::MAX - 1, usize::MAX}`
        //     (negative-dim encoding from `encode_transpose_dim`)
        //   * `transpose(W, -1, -2)` → `{usize::MAX, usize::MAX - 1}` (swap)
        //
        // These four forms are bit-identical on a 2D tensor.  The
        // pre-v4-3 matcher accepted only the first form, forcing
        // idiomatic NSL code (which prefers negative-dim transposes for
        // rank-agnostic code, see `source_ad.rs` lines 556-560/597-598/
        // 656-672/746-761 where the AD rules themselves emit
        // `{usize::MAX - 1, usize::MAX}`) onto the slower composite
        // path.  Higher-dim transposes (e.g. `transpose(W, 0, 2)`) are
        // STILL refused — those reshape a >2D tensor in ways that the
        // fused FFI's `[V, H]` indexing cannot honour.
        const NEG_MINUS_2: usize = usize::MAX - 1;
        const NEG_MINUS_1: usize = usize::MAX;
        match transpose_op.op {
            PrimalOp::Transpose { dim0: 0, dim1: 1 }
            | PrimalOp::Transpose { dim0: 1, dim1: 0 }
            | PrimalOp::Transpose {
                dim0: NEG_MINUS_2,
                dim1: NEG_MINUS_1,
            }
            | PrimalOp::Transpose {
                dim0: NEG_MINUS_1,
                dim1: NEG_MINUS_2,
            } => {}
            // A transpose over other dims is a DIFFERENT decline from "the
            // weight was not transposed at all" — the first is a shape the
            // fused kernel cannot honour, the second is usually a
            // pre-transposed `[H, V]` weight. Keep them distinguishable.
            PrimalOp::Transpose { dim0, dim1 } => {
                return Err(FusedLceDecline::TransposeNotLastTwoDims {
                    dims: format_transpose_dims(dim0, dim1),
                });
            }
            _ => return Err(FusedLceDecline::WeightNotTransposed),
        }
        // `transpose(W, 0, 1)` is recognised in `extract_expr` with inputs
        // `[W, dim0_const, dim1_const]` (the two dim args get folded to
        // `PrimalOp::Constant` VarIds even though they aren't used by AD).
        // Pull W from the first input slot; reject if missing.
        if transpose_op.inputs.is_empty() {
            return Err(FusedLceDecline::TransposeHasNoOperand);
        }
        let w_var = transpose_op.inputs[0];
        // CFTP v10 (item 5): structural rank-2 enforcement.
        //
        // When the compiler was able to derive the rank of `w_var` from the
        // enclosing AST type annotation (via
        // `register_input_with_rank` / `register_param_with_rank`) OR
        // propagated the rank through a rank-preserving op (Transpose),
        // consult it.  A `known_ranks` entry != 2 means the matcher would
        // otherwise silently fire on a rank-3 W3D (e.g. an MoE expert
        // stack `[D, V, H]`), stride through it as if it were `[V, H]`,
        // and produce wrong forward logits + wrong dW gradients with no
        // diagnostic (documented LATENT 3-D+ RISK).  Refuse the
        // substitution so the composite CE path takes over.
        //
        // Absent-key semantics: we can't PROVE non-2D, so we conservatively
        // fire — matching the pre-v10 behaviour for unannotated
        // `Tensor` params.
        if let Some(&r) = self.known_ranks.get(&w_var)
            && r != 2
        {
            return Err(FusedLceDecline::WeightRankNot2 { rank: r });
        }
        Ok(FusedLceMatch {
            x_var,
            w_var,
            bias_var,
            transpose_result_var: w_transposed_var,
            matmul_result_var,
            add_result_var,
            reshape_result_vars,
        })
    }

    /// Review Finding 1: prune the upstream `Transpose → Matmul → Add`
    /// chain that produced `logits_var` after auto-substitution succeeds.
    ///
    /// Called by `finalize()` once the entire tape is built, so the
    /// "is this VarId consumed elsewhere?" check is exact — every op
    /// that will ever be pushed has already been pushed.  We deliberately
    /// do NOT consult `self.symbol_to_var`: symbol-bound VarIds that no
    /// op actually consumes are still dead (Cranelift lowering iterates
    /// `list.ops`, not the symbol map).
    ///
    /// Strategy: for each of the three chain ops, surgically remove it
    /// from `list.ops` IF its result VarId has no consumers outside the
    /// chain itself AND isn't the function output.
    ///
    /// Returns the number of ops actually removed.  Conservative on
    /// ambiguity (leaves the op in place) — correctness over pruning.
    fn prune_fused_lce_dead_chain(
        list: &mut WengertList,
        m: &FusedLceMatch,
    ) -> Result<usize, String> {
        // The three op-result VarIds we'd like to remove.  In-chain
        // consumers don't block removal (Matmul reads transpose, Add
        // reads matmul) since they themselves are about to be removed.
        let chain_results: Vec<VarId> = [
            Some(m.transpose_result_var),
            Some(m.matmul_result_var),
            m.add_result_var,
            m.reshape_result_vars[0],
            m.reshape_result_vars[1],
        ]
        .into_iter()
        .flatten()
        .collect();

        let is_dead = |var: VarId, list: &WengertList| -> bool {
            // Never remove the function output.
            if list.output == var {
                return false;
            }
            // Scan all ops; a consumer that's NOT itself in the chain
            // blocks removal.
            for op in &list.ops {
                if chain_results.contains(&op.result) {
                    continue;
                }
                if op.inputs.contains(&var) {
                    return false;
                }
            }
            true
        };

        // Item 4: decide EVERYTHING before removing ANYTHING.
        //
        // This loop used to remove each dead member as it went and only then
        // scan for survivors, so the live-consumer error was raised from a
        // half-pruned tape. That was survivable while the only caller threw
        // the whole extraction away on `Err` — but an inferred substitution
        // rolls back and keeps compiling, and the CE op it restores points at
        // a reshape result the partial prune had already deleted ("source AD:
        // loss VarId not found in compiled forward graph", reproduced on
        // `models/coder50m/pretrain.nsl`). `is_dead` ignores in-chain
        // consumers, so its answer never depended on removal order and
        // hoisting the check changes nothing else.
        for &target in &chain_results {
            if is_dead(target, list) {
                continue;
            }
            let op = list
                .ops
                .iter()
                .find(|op| op.result == target)
                .map(|op| describe_primal_op(&op.op))
                .unwrap_or_else(|| "an already-removed op".to_string());
            let consumer = list
                .ops
                .iter()
                .find(|c| !chain_results.contains(&c.result) && c.inputs.contains(&target))
                .map(|c| describe_primal_op(&c.op))
                .unwrap_or_else(|| "the function output".to_string());
            return Err(format!(
                "@fused_lm_ce substituted the loss, but the composite logits \
                 chain is still LIVE: {op} (VarId {target}) is consumed by \
                 {consumer} outside the chain. A live consumer forces the \
                 [batch*seq, vocab] logits to materialize every step, defeating \
                 the fusion, and its backward would corrupt gradient \
                 accumulation. Replace runtime reads of the logits (e.g. `let \
                 ls = logits.shape` before the flatten) with compile-time dims, \
                 or set enabled = false on @fused_lm_ce."
            ));
        }

        let mut removed = 0usize;
        for &target in &chain_results {
            // Remove the op producing `target`.  Linear scan is O(N)
            // but we run this at most once per cross_entropy
            // substitution; N is bounded by the per-fn op count.
            let before = list.ops.len();
            list.ops.retain(|op| op.result != target);
            if list.ops.len() < before {
                removed += 1;
                // Leave `var_types` and `var_names` entries in place —
                // they're lookup-only and harmless once the producing
                // op is gone.  Removing them would risk breaking
                // downstream type queries on still-live VarIds that
                // happen to share an entry.
            }
        }
        // No survivor scan here: the pre-check above returns before anything
        // is removed, and this loop removes every chain member unconditionally,
        // so a chain op cannot outlive it. A second scan would read as an
        // independent backstop while being unreachable — which is worse than
        // no backstop, because it invites the next reader to believe two
        // checks exist. (The live-consumer refusal lives in the PRE-check,
        // with the same consumer-naming diagnostic.)
        //
        // Commit-point belt (see WengertList::assert_unique_op_ids): this
        // prune deletes WITHOUT renumbering — deliberately, since id-space
        // references depend on id stability — and it runs BEFORE every
        // scan-and-claim pass, so from here on `op.id != index` and only
        // ids may outlive a scan.
        list.assert_unique_op_ids("fused-LCE dead-chain prune");
        Ok(removed)
    }

    fn extract_int_literal(expr: &nsl_ast::expr::Expr) -> Option<i64> {
        match &expr.kind {
            ExprKind::IntLiteral(v) => Some(*v),
            ExprKind::UnaryOp {
                op: AstUnaryOp::Neg,
                operand,
            } => match &operand.kind {
                ExprKind::IntLiteral(v) => Some(-*v),
                _ => None,
            },
            _ => None,
        }
    }

    /// The eps of a norm call whose eps is argument `index`.
    ///
    /// A literal, or the constant the argument provably still holds
    /// (`resolve_const_config_scalar`, the resolver for values baked into
    /// emitted code), is `Const`. A scalar leaf -- a model field such as the
    /// stdlib norms' `self.eps`, or a float variable -- is `Var`: the op reads
    /// it at run time, so a reassigned field is honoured (it used to be
    /// replaced by a baked 1e-5). Anything else is declined (`None`), and the
    /// block falls back to the tape, which evaluates the argument as written.
    fn norm_eps(
        &mut self,
        args: &[nsl_ast::expr::Arg],
        input_vars: &[VarId],
        index: usize,
        op_name: &str,
    ) -> Option<NormEps> {
        let Some(arg) = args.get(index) else {
            return Some(NormEps::Const(1e-5));
        };
        if let Some(v) = Self::extract_f64_literal(&arg.value) {
            return Some(NormEps::Const(v));
        }
        let var = *input_vars.get(index)?;
        if let Some(v) = self.resolve_const_config_scalar(var) {
            return Some(NormEps::Const(v));
        }
        let leaf = self
            .list
            .ops
            .iter()
            .find(|op| op.result == var)
            .is_some_and(|op| matches!(op.op, PrimalOp::Param(_) | PrimalOp::Input(_)));
        if !leaf {
            nsl_log::nsl_log!(WARN, "source-ad",
                "[source-ad] the eps of {op_name}() is computed by an expression source AD \
                 cannot pass at run time; falling back to tape-based AD for this grad block"
            );
            return None;
        }
        if matches!(self.list.var_types.get(&var), Some(WengertType::Integer | WengertType::List)) {
            self.refuse(format!("the eps of {op_name}() is not a float"));
            return None;
        }
        // A scalar operand: lowered as the raw f64 the caller binds (a field
        // load), not as a tensor pointer.
        self.list.var_types.insert(var, WengertType::Scalar);
        Some(NormEps::Var(var))
    }

    /// A numeric literal (int or float, optionally negated) as f64.
    fn extract_f64_literal(expr: &nsl_ast::expr::Expr) -> Option<f64> {
        match &expr.kind {
            ExprKind::FloatLiteral(v) => Some(*v),
            ExprKind::IntLiteral(v) => Some(*v as f64),
            ExprKind::UnaryOp {
                op: AstUnaryOp::Neg,
                operand,
            } => Self::extract_f64_literal(operand).map(|v| -v),
            _ => None,
        }
    }

    fn encode_transpose_dim(dim: i64) -> Option<usize> {
        match dim {
            -2 => Some(usize::MAX - 1),
            -1 => Some(usize::MAX),
            value if value >= 0 => Some(value as usize),
            _ => None,
        }
    }

    fn extract_transpose_dims(args: &[nsl_ast::expr::Arg]) -> Option<(usize, usize)> {
        let dim0 = args
            .first()
            .and_then(|arg| Self::extract_int_literal(&arg.value))?;
        let dim1 = args
            .get(1)
            .and_then(|arg| Self::extract_int_literal(&arg.value))?;
        Some((
            Self::encode_transpose_dim(dim0)?,
            Self::encode_transpose_dim(dim1)?,
        ))
    }

    /// Register a parameter symbol (needs gradient).
    pub fn register_param(&mut self, sym: nsl_ast::Symbol) {
        self.register_param_with_rank(sym, None);
    }

    /// CFTP v10 (item 5): register a parameter symbol AND record its
    /// declared tensor rank when the compiler can derive it from the
    /// enclosing AST type annotation.  A `Some(2)` here is what unlocks
    /// the rank-2 acceptance path in
    /// `try_match_fused_linear_ce_pattern`; a `Some(3+)` triggers the
    /// structural refusal.  Pass `None` when rank is unknown to preserve
    /// the pre-v10 behaviour (matcher fires).
    pub fn register_param_with_rank(
        &mut self,
        sym: nsl_ast::Symbol,
        rank: Option<usize>,
    ) {
        let var = self.alloc_var();
        self.symbol_to_var.insert(sym, var);
        self.param_symbols.insert(sym);

        let name = self.interner.resolve(sym.0).unwrap_or("?").to_string();
        self.list.var_names.insert(var, name.clone());
        if let Some(r) = rank {
            self.known_ranks.insert(var, r);
        }
        self.push_op(WengertOp {
            id: self.list.ops.len() as u32,
            result: var,
            op: PrimalOp::Param(name),
            inputs: vec![],
            saved_for_backward: false,
            checkpointed: false,
        });
    }

    /// Register an input symbol (data, no gradient).
    pub fn register_input(&mut self, sym: nsl_ast::Symbol) {
        self.register_input_with_rank(sym, None);
    }

    /// CFTP v10 (item 5): register an input symbol AND record its
    /// declared tensor rank when the compiler can derive it from the
    /// enclosing AST type annotation.  See
    /// [`register_param_with_rank`] for the load-bearing invariant this
    /// unlocks.
    pub fn register_input_with_rank(
        &mut self,
        sym: nsl_ast::Symbol,
        rank: Option<usize>,
    ) {
        let var = self.alloc_var();
        self.symbol_to_var.insert(sym, var);

        let name = self.interner.resolve(sym.0).unwrap_or("?").to_string();
        self.list.var_names.insert(var, name.clone());
        if let Some(r) = rank {
            self.known_ranks.insert(var, r);
        }
        self.push_op(WengertOp {
            id: self.list.ops.len() as u32,
            result: var,
            op: PrimalOp::Input(name),
            inputs: vec![],
            saved_for_backward: false,
            checkpointed: false,
        });
    }

    /// Set model method bodies for inline expansion during extraction.
    /// Maps model_type_name -> method_name -> FnDef.
    /// Install the checker's types (see the `type_map` field).
    pub fn set_type_map(&mut self, type_map: &'a nsl_semantic::checker::TypeMap) {
        self.type_map = Some(type_map);
    }

    /// Whether the checker typed `expr` an f64 tensor.
    fn typed_f64_tensor(&self, expr: &nsl_ast::expr::Expr) -> bool {
        self.type_map
            .and_then(|tm| tm.get(&expr.id))
            .and_then(|ty| ty.as_tensor_parts())
            .is_some_and(|(_, dtype, _)| matches!(dtype, nsl_semantic::types::DType::F64))
    }

    /// The `@no_grad` methods (by definition), which are not inlined.
    pub fn set_no_grad_defs(&mut self, defs: HashSet<nsl_ast::Span>) {
        self.no_grad_defs = defs;
    }

    pub fn set_model_method_bodies(
        &mut self,
        bodies: HashMap<String, HashMap<String, nsl_ast::decl::FnDef>>,
    ) {
        self.model_method_bodies = bodies;
    }

    /// Set model field type info for for-loop unrolling.
    /// Maps model_type -> field_name -> type_string (e.g., "[TransformerBlock;8]").
    pub fn set_model_field_types(&mut self, types: HashMap<String, HashMap<String, String>>) {
        self.model_field_types = types;
    }

    /// CFTP v10 (item 5): install per-model-field rank info so the two
    /// model-field `Param` registration sites in `extract_expr` can
    /// populate `known_ranks` — closing the LATENT 3-D+ RISK for W
    /// operands loaded via `self.field`.  Maps
    /// `model_type -> field_name -> rank`.
    pub fn set_model_field_ranks(
        &mut self,
        ranks: HashMap<String, HashMap<String, usize>>,
    ) {
        self.model_field_ranks = ranks;
    }

    /// Item 4: install per-model-field literal dims so the two model-field
    /// `Param` registration sites can populate `known_dims`, which is what
    /// lets an inferred head read `[V, H]` off the weight instead of taking
    /// it on faith from a hand-written decorator.
    pub fn set_model_field_dims(
        &mut self,
        dims: HashMap<String, HashMap<String, Vec<i64>>>,
    ) {
        self.model_field_dims = dims;
    }

    /// Item 5: install constructor-folded scalar VALUES of 1-element config
    /// fields (`_n_heads` = 8.0), same keying and same registration sites
    /// as the dims map above.
    pub fn set_model_field_scalar_values(
        &mut self,
        values: HashMap<String, HashMap<String, f64>>,
    ) {
        self.model_field_scalar_values = values;
    }

    /// Item 4: authorize compiler-inferred LM-head fusion for this
    /// extraction. Absent (the default) means inference never runs.
    pub fn set_lm_head_inference(&mut self, ctx: LmHeadInferenceCtx) {
        self.lm_head_inference = Some(ctx);
    }

    /// Item 4: heads this extraction inferred, for the execution marker.
    /// Rolled-back inferences are already gone from this list.
    pub fn inferred_heads(&self) -> Vec<InferredHead> {
        self.inferred_heads.iter().map(|(_, h)| *h).collect()
    }

    /// Item 4: one line per `cross_entropy` that inference looked at and
    /// passed on, in tape order. Empty when inference was off, when it
    /// succeeded everywhere, or when there was no `cross_entropy` at all —
    /// the caller distinguishes those with `inferred_heads()`.
    pub fn inference_declines(&self) -> &[String] {
        &self.inference_declines
    }

    /// WRGA B.3.2 Option 3: install the compiler's synth_call_names map so
    /// the Call extractor can resolve sentinel-Ident callees back to their
    /// real FFI name (e.g. `nsl_adapter_fused_gatedlora_matmul`).
    pub fn set_synth_call_names(&mut self, names: HashMap<nsl_ast::NodeId, String>) {
        self.synth_call_names = names;
    }

    /// WRGA B.3.2 Option 3: install the compiler's synth_member_names map
    /// so MemberAccess extraction resolves sentinel field symbols back to
    /// their real names (e.g. `self.lora_A_<site>`).
    pub fn set_synth_member_names(&mut self, names: HashMap<nsl_ast::NodeId, String>) {
        self.synth_member_names = names;
    }

    /// Register a model instance: maps a variable symbol to a model type name
    /// and sets up the context-to-type mapping for method inlining.
    pub fn register_model_instance(&mut self, sym: nsl_ast::Symbol, model_type: &str) {
        let name = self.interner.resolve(sym.0).unwrap_or("?").to_string();
        self.model_instance_types
            .insert(sym, model_type.to_string());
        self.context_to_model_type
            .insert(name, model_type.to_string());
    }

    /// Set the current self-context string directly.
    ///
    /// Required when extracting a model method body directly (i.e., not via
    /// method inlining from an outer training loop).  Call this with the name
    /// of the `self` parameter (typically `"self"`) after calling
    /// `register_model_instance`, so that `ExprKind::SelfRef` and
    /// `ExprKind::Pipe` with bare field-name RHS can be resolved correctly.
    pub fn set_self_context(&mut self, ctx: Option<String>) {
        self.self_context = ctx;
    }

    /// CPKD (I-11): mark variable roots (e.g. the distill teacher instance
    /// name) whose model fields must register as non-trainable `Input`
    /// leaves.  Must be called BEFORE `extract_stmts` — freezing is applied
    /// at field-registration time, not retroactively.
    pub fn set_frozen_model_roots(&mut self, roots: HashSet<String>) {
        self.frozen_model_roots = roots;
    }

    /// CPKD: compound-name/VarId pairs for frozen model-field Input leaves
    /// (teacher weights).  The distill lowering resolves each to a Cranelift
    /// value; they never reach the optimizer.
    pub fn frozen_input_var_ids(&self) -> &[(String, VarId)] {
        &self.frozen_input_vars
    }

    /// CPKD: true when a model-field compound name (`teacher.wq`,
    /// `teacher.blocks.0.attn.wk`) is rooted at a frozen model instance.
    fn is_frozen_compound(&self, compound: &str) -> bool {
        if self.frozen_model_roots.is_empty() {
            return false;
        }
        let root = compound.split('.').next().unwrap_or("");
        self.frozen_model_roots.contains(root)
    }

    /// Get named parameter VarIds with their compound names.
    /// Returns (compound_name, VarId) pairs for gradient collection.
    pub fn named_param_var_ids(&self) -> &[(String, VarId)] {
        &self.named_param_vars
    }

    /// Per-var literal dims resolved through the owning MODEL TYPE at the
    /// `Param` registration sites. Item 5 seeds the arena's shape
    /// propagation from this map first: unlike the bare-leaf-name field
    /// bridge, a field called `weight` in five different modules resolves
    /// to five different vars with five different (correct) dims here
    /// instead of being dropped as ambiguous.
    pub fn known_param_dims(&self) -> &HashMap<VarId, Vec<i64>> {
        &self.known_dims
    }

    /// Item 5: per-var constructor-folded scalar values of 1-element config
    /// tensors — see [`Self::known_param_dims`] for the resolution story.
    pub fn known_param_scalar_values(&self) -> &HashMap<VarId, f64> {
        &self.known_scalar_values
    }

    /// Resolve a var to a compile-time scalar VALUE where one is statically
    /// known: a tracked 1-element config tensor (`known_scalar_values`), a
    /// `Constant`, or a value-preserving `Passthrough` chain (`.item()`,
    /// `reshape`, …) over either — the house style passes config scalars as
    /// `self._field.item()`, which is exactly one Passthrough hop over a
    /// tracked field read. The walk is bounded as belt-and-suspenders; SSA
    /// makes chains acyclic and short.
    fn resolve_scalar_var(&self, mut var: VarId) -> Option<f64> {
        for _ in 0..16 {
            if let Some(&v) = self.known_scalar_values.get(&var) {
                return Some(v);
            }
            let op = self.list.ops.iter().find(|op| op.result == var)?;
            match &op.op {
                PrimalOp::Constant(c) => return Some(*c),
                // WHITELIST, not `Passthrough(_)`: several passthroughs are
                // not value-preserving — constructors put the SHAPE LIST in
                // inputs[0] (`full([1], 0.3)` would resolve to 1.0, the
                // shape dim), `subscript` discards its index, `list` walks
                // to an arbitrary element, and cos/sin/int transform the
                // value. Walking any of those returns a confidently WRONG
                // scalar; an unlisted name returns None (unresolved), which
                // downstream treats conservatively.
                PrimalOp::Passthrough(name) => match name.as_str() {
                    "item" | "reshape" | "contiguous" | "squeeze" | "unsqueeze"
                    | "expand" | "transpose" | "float" => {
                        var = *op.inputs.first()?;
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
        None
    }

    /// The value of `var` when it is safe to EMIT as a literal — i.e. it
    /// bottoms out in a non-trainable config field or a literal constant.
    ///
    /// Deliberately narrower than [`resolve_scalar_var`] in two ways, both
    /// because this one changes the generated code rather than informing a
    /// decision about it:
    ///   * the terminal must be in `const_config_vars` (see that field), so
    ///     a trainable 1-element weight is never baked in;
    ///   * the hop whitelist is only `item` / `float`, the value-preserving
    ///     pair a config read actually goes through. `reshape` and friends
    ///     preserve the value too, but a config scalar does not travel that
    ///     way, and every name admitted here is a name that can be wrong.
    fn resolve_const_config_scalar(&self, mut var: VarId) -> Option<f64> {
        for _ in 0..16 {
            if self.const_config_vars.contains(&var) {
                return self.known_scalar_values.get(&var).copied();
            }
            let op = self.list.ops.iter().find(|op| op.result == var)?;
            match &op.op {
                PrimalOp::Constant(c) => return Some(*c),
                PrimalOp::Passthrough(name) if matches!(name.as_str(), "item" | "float") => {
                    var = *op.inputs.first()?;
                }
                _ => return None,
            }
        }
        None
    }

    /// Extract statements into the Wengert list.
    /// Returns false if dynamic control flow is detected.
    pub fn extract_stmts(&mut self, stmts: &[nsl_ast::stmt::Stmt]) -> bool {
        for stmt in stmts {
            if !self.extract_stmt(stmt) || self.refused_f64 {
                self.is_static = false;
                nsl_log::nsl_log!(ERROR, "source-ad", 
                    "[source-ad] extraction failed at {:?} (line {:?})",
                    std::mem::discriminant(&stmt.kind),
                    stmt.span
                );
                return false;
            }
            if self.returned {
                break;
            }
        }
        true
    }

    fn extract_stmt(&mut self, stmt: &nsl_ast::stmt::Stmt) -> bool {
        match &stmt.kind {
            StmtKind::VarDecl {
                pattern,
                value: Some(val),
                ..
            } => {
                let _var_name = if let nsl_ast::pattern::PatternKind::Ident(sym) = &pattern.kind {
                    self.interner.resolve(sym.0).unwrap_or("?").to_string()
                } else {
                    "?".to_string()
                };
                // A pattern's names would be left with the values they had.
                if self.is_block()
                    && !matches!(
                        pattern.kind,
                        nsl_ast::pattern::PatternKind::Ident(_)
                            | nsl_ast::pattern::PatternKind::Wildcard
                    )
                {
                    return self.refuse("it unpacks a value in a `let`".to_string());
                }
                if let Some(var) = self.extract_expr(val) {
                    if let nsl_ast::pattern::PatternKind::Ident(sym) = &pattern.kind {
                        if !self.may_bind(*sym, true) {
                            return false;
                        }
                        self.symbol_to_var.insert(*sym, var);
                        let name = self.interner.resolve(sym.0).unwrap_or("?").to_string();
                        self.list.var_names.insert(var, name);
                    }
                    true
                } else {
                    nsl_log::nsl_log!(ERROR, "source-ad", 
                        "[source-ad] VarDecl '{}' extraction failed at expr {:?}",
                        _var_name,
                        std::mem::discriminant(&val.kind)
                    );
                    false
                }
            }

            StmtKind::Return(Some(expr)) => {
                if self.is_block() && self.inline_frames.is_empty() {
                    return self.refuse("it returns from inside the block".to_string());
                }
                if let Some(var) = self.extract_expr(expr) {
                    self.list.output = var;
                    self.returned = self.is_block();
                    true
                } else {
                    false
                }
            }

            StmtKind::Expr(expr) => self.extract_expr(expr).is_some(),

            // Dynamic control flow -> not static
            StmtKind::While { .. } => {
                self.is_static = false;
                false
            }

            // For loops: try to unroll if iterating over a model's FixedArray field
            StmtKind::For {
                pattern,
                iterable,
                body,
            } => self.try_unroll_for(pattern, iterable, body),

            // If/else: extract both branches, emit Select ops for variables
            // that differ between branches. The condition is saved for backward.
            StmtKind::If {
                condition,
                then_block,
                elif_clauses,
                else_block,
            } => self.extract_if(condition, then_block, elif_clauses, else_block.as_ref()),

            // Assignment: x = expr (rebind variable to new value)
            StmtKind::Assign { target, op, value } => {
                use nsl_ast::operator::AssignOp;
                // A write through a subscript or a field (`y[i, j] = v`,
                // `obj.field = v`) is not implemented: nothing in the graph
                // stores into a tensor or a container. It used to be skipped
                // (`return true`), so the forward computed the value as if
                // the write had not happened -- `y[0, 0] = 0.0` after
                // `let y = w * 2.0` gave a loss of 20 where the program
                // computes 18. Decline instead: a train or grad block runs
                // on the tape, which performs the write; a distill block
                // refuses.
                let nsl_ast::expr::ExprKind::Ident(sym) = &target.kind else {
                    nsl_log::nsl_log!(WARN, "source-ad",
                        "[source-ad] warning: an assignment through a subscript or a field \
                         (`y[i, j] = ...`, `obj.field = ...`) is not differentiated at compile \
                         time; this block falls back to tape-based AD"
                    );
                    return false;
                };
                // `y op= e` is `y = y op e`. A compound assignment used to
                // fall through to `true` here: the statement vanished from
                // the forward graph AND the adjoint, so `y += sum(w * 10.0)`
                // after `let y = sum(w * w)` reported a loss of 16 and a
                // gradient of 2w where the program computes 96 and 2w + 10.
                let primal = match op {
                    AssignOp::Assign => None,
                    AssignOp::AddAssign => Some(PrimalOp::Add),
                    AssignOp::SubAssign => Some(PrimalOp::Sub),
                    AssignOp::MulAssign => Some(PrimalOp::Mul),
                    AssignOp::DivAssign => Some(PrimalOp::Div),
                    // Neither has a derivative rule: the tape decides.
                    AssignOp::FloorDivAssign | AssignOp::ModAssign => return false,
                };
                let Some(primal) = primal else {
                    let Some(var) = self.extract_expr(value) else {
                        return false;
                    };
                    if !self.may_bind(*sym, false) {
                        return false;
                    }
                    self.symbol_to_var.insert(*sym, var);
                    return true;
                };
                // A name the graph never bound (a host-side counter) is not
                // part of the differentiated program; leave it to codegen.
                // Inside an inlined function there is no codegen to leave it
                // to -- the extraction is the function -- so decline.
                let Some(&current) = self.symbol_to_var.get(sym) else {
                    if self.in_function_frame() {
                        let name = self.interner.resolve(sym.0).unwrap_or("?").to_string();
                        self.note_inline_decline(format!(
                            "it updates `{name}` where no value of that name is bound"
                        ));
                        return false;
                    }
                    if self.is_block() {
                        let name = self.interner.resolve(sym.0).unwrap_or("?").to_string();
                        return self.refuse(format!("it updates `{name}`, which it has no value for"));
                    }
                    return true;
                };
                let Some(rhs) = self.extract_expr(value) else {
                    return false;
                };
                if !self.may_bind(*sym, false) {
                    return false;
                }
                let result = self.alloc_var();
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: primal,
                    inputs: vec![current, rhs],
                    saved_for_backward: false,
                    checkpointed: false,
                });
                self.symbol_to_var.insert(*sym, result);
                true
            }

            // A `let` without a value binds nothing.
            StmtKind::VarDecl { value: None, .. } => true,

            // Anything else (`match`, `while let`, `break`, a nested block or
            // definition, a decorated statement) is not in the graph: the
            // block may not be compiled as if it were not there.
            _ => {
                !self.is_block()
                    || self.refuse(
                        "it has a statement source AD does not extract (`match`, `while`, \
                         `break`, `continue`, a decorator, or a nested block or definition)"
                            .to_string(),
                    )
            }
        }
    }

    /// Dev-tools profile capture: read-only view of the producing AST node
    /// per result VarId (see the `var_nodes` field doc).
    pub fn var_nodes(&self) -> &HashMap<VarId, nsl_ast::NodeId> {
        &self.var_nodes
    }

    /// Extract an expression into a WengertOp, returning its VarId.
    /// Returns None if the expression contains dynamic control flow.
    ///
    /// Thin wrapper over `extract_expr_inner` that additionally attributes
    /// each result VarId to the AST expression that produced it. `or_insert`
    /// keeps the first (innermost/producing) attribution when outer
    /// expressions return an already-mapped var unchanged. Recursive
    /// extraction calls go through this wrapper, so every subexpression is
    /// attributed.
    fn extract_expr(&mut self, expr: &nsl_ast::expr::Expr) -> Option<VarId> {
        if self.typed_f64_tensor(expr) {
            if !self.refused_f64 {
                nsl_log::nsl_log!(WARN, "source-ad",
                    "[source-ad] this grad block computes on f64 tensors, which source AD \
                     does not lower (its constants are f32); falling back to tape-based AD \
                     for this grad block"
                );
            }
            self.refused_f64 = true;
            return None;
        }
        let result = self.extract_expr_inner(expr);
        if let Some(var) = result {
            self.var_nodes.entry(var).or_insert(expr.id);
        }
        result
    }

    /// The `Param` or `Input` leaf registered under the compound name `name`.
    fn leaf_named(&self, name: &str) -> Option<VarId> {
        self.list
            .var_names
            .iter()
            .filter(|(_, n)| n.as_str() == name)
            .map(|(&var, _)| var)
            .filter(|&var| {
                self.list.ops.iter().any(|op| {
                    op.result == var && matches!(op.op, PrimalOp::Param(_) | PrimalOp::Input(_))
                })
            })
            .min()
    }

    /// `object.field` read out of the value `object`, a dict at run time.
    fn extract_key_read(
        &mut self,
        object: &nsl_ast::expr::Expr,
        expr: &nsl_ast::expr::Expr,
        field: &str,
        compound: Option<String>,
    ) -> Option<VarId> {
        if !self.may_read_key(object, expr, field) {
            return None;
        }
        let dict = self.extract_expr(object)?;
        let key = (dict, field.to_string());
        if let Some(&var) = self.field_reads.get(&key) {
            return Some(var);
        }
        let result = self.alloc_var();
        if let Some(compound) = compound {
            self.list.var_names.insert(result, compound);
        }
        self.push_op(WengertOp {
            id: self.list.ops.len() as u32,
            result,
            op: PrimalOp::Passthrough(format!("dict_get:{field}")),
            inputs: vec![dict],
            saved_for_backward: false,
            checkpointed: false,
        });
        self.field_reads.insert(key, result);
        Some(result)
    }

    /// Core expression extraction (formerly `extract_expr`; the attribution
    /// wrapper above now owns that name). Returns None on dynamic control
    /// flow.
    fn extract_expr_inner(&mut self, expr: &nsl_ast::expr::Expr) -> Option<VarId> {
        match &expr.kind {
            ExprKind::Ident(sym) => {
                if let Some(var) = self.symbol_to_var.get(sym).copied() {
                    return self.read_binding(*sym, var, expr);
                }
                let found = self.module_const(*sym);
                if found.is_none() {
                    let name = self.interner.resolve(sym.0).unwrap_or("?").to_string();
                    self.note_inline_decline(format!(
                        "it refers to `{name}`, which is neither one of its parameters nor one \
                         of its locals"
                    ));
                }
                found
            }

            // Inside an inlined free function a field read is a read of a
            // value: the object is one of the function's parameters or
            // locals, never a model found by its NAME. The name-based path
            // below would bind a parameter called `m` to the block's model
            // `m` whatever the caller passed (models themselves cannot be
            // passed in; see `inline_user_fn`). Only `.shape`, `.ndim` and a
            // field of a dict (the step's batch) are values source AD can
            // read; anything else declines.
            ExprKind::MemberAccess { object, member } if self.in_function_frame() => {
                let member_name = self.interner.resolve(member.0).unwrap_or("?").to_string();
                let is_dict = matches!(
                    self.type_map.and_then(|tm| tm.get(&object.id)),
                    Some(nsl_semantic::types::Type::Dict(..))
                );
                let op = match member_name.as_str() {
                    "shape" | "ndim" => PrimalOp::Passthrough(member_name.clone()),
                    _ if is_dict && self.may_read_key(object, expr, &member_name) => {
                        PrimalOp::Passthrough(format!("dict_get:{member_name}"))
                    }
                    _ => {
                        self.note_inline_decline(format!(
                            "it reads the field `.{member_name}` of a value whose type source \
                             AD cannot resolve inside a function"
                        ));
                        return None;
                    }
                };
                let obj_var = self.extract_expr(object)?;
                let result = self.alloc_var();
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op,
                    inputs: vec![obj_var],
                    saved_for_backward: false,
                    checkpointed: false,
                });
                Some(result)
            }

            // Field access: self.w, m.w, block.attn → treat as a parameter reference
            // `x.T` of a tensor is not a model field named `T`.
            ExprKind::MemberAccess { object, member }
                if self.interner.resolve(member.0) == Some("T")
                    && self
                        .type_map
                        .is_some_and(|tm| tm.get(&object.id).is_some_and(|ty| ty.is_tensor())) =>
            {
                None
            }

            ExprKind::MemberAccess { object, member } => {
                // G6.1.2 — paper §3.2 closure: pre-register all nested
                // model contexts implied by this MemberAccess chain
                // BEFORE computing `is_model_param` below.  Top-down
                // extraction otherwise computes the classification
                // before recursing into the inner object, so
                // `self.blocks[0].attn.wq` would check
                // `is_model_param("m.blocks.0.attn")` against an empty
                // map, fall to the data-access branch, then only
                // register "m.blocks.0" once it recurses all the way
                // down — too late to fix the classification of the
                // ancestor frames.  The pre-pass walks bottom-up so all
                // intermediate contexts are in place before the
                // classification check.
                self.preregister_chain_contexts(expr);

                // WRGA B.3.2 Option 3: synthesized adapter accesses carry a
                // sentinel member Symbol; the real field name lives in
                // synth_member_names. Consult it FIRST so we recover e.g.
                // `lora_A_<site>` instead of the sentinel 'w'.
                let synth_name = self.synth_member_names.get(&expr.id).cloned();
                let member_name_owned = synth_name.unwrap_or_else(|| {
                    self.interner.resolve(member.0).unwrap_or("?").to_string()
                });
                let member_name = member_name_owned.as_str();
                if (member_name == "shape" || member_name == "ndim")
                    && let Some(obj_var) = self.extract_expr(object)
                {
                    let result = self.alloc_var();
                    self.push_op(WengertOp {
                        id: self.list.ops.len() as u32,
                        result,
                        op: PrimalOp::Passthrough(member_name.to_string()),
                        inputs: vec![obj_var],
                        saved_for_backward: false,
                        checkpointed: false,
                    });
                    return Some(result);
                }

                // Resolve the object prefix to a string
                let obj_prefix = match &object.kind {
                    ExprKind::SelfRef => self.self_context.clone(),
                    ExprKind::Ident(obj_sym) => self.model_prefix(*obj_sym),
                    // Nested member access: self.attn.w_q -> resolve recursively
                    ExprKind::MemberAccess { .. } => {
                        // Try to extract the inner object as a compound name
                        // by recursively resolving the member access chain
                        self.resolve_member_access_prefix(object)
                    }
                    // G6.1.2 — paper §3.2 closure: subscript on `[Model; N]`
                    // produces a compound prefix like `"m.blocks.0"` that
                    // matches what `enumerate_model_tensor_paths` emits in
                    // the runtime tensor-path table (stmt.rs ~line 6396).
                    // The `Subscript` arm in `extract_expr` will have
                    // already registered the indexed context into
                    // `context_to_model_type` by the time we reach the
                    // first `.field` access on the result, so the
                    // Param-classification check below sees it.
                    ExprKind::Subscript { .. } => self.resolve_member_access_prefix(object),
                    _ => None,
                };

                // shape/ndim already handled by early check above

                let Some(prefix) = obj_prefix else {
                    // A value this scope holds under its own name.
                    if self.is_block() && matches!(object.kind, ExprKind::Ident(_)) {
                        return self.extract_key_read(object, expr, &member_name_owned, None);
                    }
                    return None; // Can't resolve object prefix
                };
                {
                    // Reuse the synth-aware member_name resolved above.
                    let field_name = member_name_owned.clone();
                    let compound = format!("{}.{}", prefix, field_name);

                    // Determine if this is a model parameter (prefix is a known model context)
                    // or a data access (e.g., batch.input_ids). Only model params get gradients.
                    //
                    // G6.1.2 — paper §3.2 closure: not every field access on a
                    // model context is a tensor Param. `self.blocks` on
                    // `TinyCoder` is a `[TransformerBlock; N]` array, not a
                    // tensor. `self.attn` on `TransformerBlock` is a nested
                    // model, not a tensor. Both must NOT be registered as
                    // Params — otherwise the gradient-collection scan at
                    // stmt.rs ~line 4856 fails to match them against the
                    // runtime `trainable_tensor_param_paths`, surfacing as
                    // the "0/N trainable params connected" silent grad-miss
                    // that regressed the prior partial fix attempt.
                    //
                    // Discriminator: `model_field_types[parent_model_type]`
                    // (built by `compiler/collection.rs:411-728`) is
                    // populated ONLY with non-built-in named types — i.e.
                    // nested model fields and `[Model; N]` array fields.
                    // Tensor / int / float / bool / str fields are NEVER
                    // present (filtered at collection.rs:507-510).  So if
                    // `field_name` IS in the map, it's a nested model or
                    // model-array (NOT a tensor) and must be classified as
                    // a context, not a Param.
                    let parent_model = self.context_to_model_type.get(&prefix).cloned();
                    let nested_field_type = parent_model
                        .as_ref()
                        .and_then(|pt| self.model_field_types.get(pt))
                        .and_then(|fields| fields.get(&field_name))
                        .cloned();
                    let is_model_param = parent_model.is_some() && nested_field_type.is_none();

                    // One leaf per weight, however often it is read.
                    if is_model_param && let Some(var) = self.leaf_named(&compound) {
                        return Some(var);
                    }

                    // G6.1.2 — when the field is a SINGULAR nested model
                    // (not a `[Model; N]` array), register the compound as
                    // a new context so the next chain link (`.tensor` or
                    // `.method()`) resolves correctly.  Array fields are
                    // registered per-index by the `Subscript` arm below;
                    // doing it here for `[Model; N]` would register a
                    // mis-shaped "array-context" that wouldn't match any
                    // runtime path.
                    //
                    // Format coupling: `starts_with('[')` here recognizes
                    // the `format!("[{};{}]", elem_name, size)` produced
                    // by `compiler/collection.rs::~line 481` for
                    // `TypeExprKind::FixedArray`.  The two sites must
                    // stay in sync — if the collection-side format ever
                    // grows a leading whitespace or a different bracket
                    // shape, this check silently mis-classifies and
                    // downstream `is_model_param` accepts the array
                    // name as a tensor Param.  No test currently catches
                    // that drift; the coupling is documented here so a
                    // future maintainer touching collection.rs:481 sees
                    // the dependency.
                    if let Some(ref ft) = nested_field_type
                        && !ft.starts_with('[')
                    {
                        self.context_to_model_type
                            .entry(compound.clone())
                            .or_insert_with(|| ft.clone());
                    }

                    if is_model_param {
                        let leaf_type = self
                            .field_leaf_type(parent_model.as_deref(), &field_name, expr)
                            .ok()?;
                        let var = self.alloc_var();
                        self.list.var_names.insert(var, compound.clone());
                        // CFTP v10 (item 5): populate `known_ranks` when
                        // the enclosing model recorded a declared rank
                        // for this field (via `collection.rs`).  Without
                        // this, a rank-3 model-field weight (e.g. an MoE
                        // expert stack `self.experts.weight:[D,V,H]`)
                        // would leave `known_ranks` empty and the
                        // fused-LCE matcher would silently fire on it —
                        // reintroducing the LATENT 3-D+ RISK on the
                        // most common weight-access path.
                        if let Some(pt) = parent_model.as_ref() {
                            if let Some(&r) = self
                                .model_field_ranks
                                .get(pt)
                                .and_then(|fields| fields.get(&field_name))
                            {
                                self.known_ranks.insert(var, r);
                            }
                            // Item 4: same key, same site — a weight whose
                            // rank is known here is exactly the weight whose
                            // dims an inferred head must read.
                            if let Some(d) = self
                                .model_field_dims
                                .get(pt)
                                .and_then(|fields| fields.get(&field_name))
                            {
                                self.known_dims.insert(var, d.clone());
                            }
                            if let Some(&sv) = self
                                .model_field_scalar_values
                                .get(pt)
                                .and_then(|fields| fields.get(&field_name))
                            {
                                self.known_scalar_values.insert(var, sv);
                                if is_const_config_field(&field_name) {
                                    self.const_config_vars.insert(var);
                                }
                            }
                        }
                        if self.is_frozen_compound(&compound) {
                            // CPKD (I-11): frozen (teacher) model field —
                            // register as an Input leaf.  Inputs receive no
                            // adjoint, so the teacher backward is
                            // structurally absent (F-06 guard).
                            self.frozen_input_vars.push((compound.clone(), var));
                            self.push_op(WengertOp {
                                id: self.list.ops.len() as u32,
                                result: var,
                                op: PrimalOp::Input(compound),
                                inputs: vec![],
                                saved_for_backward: false,
                                checkpointed: false,
                            });
                        } else {
                            self.param_symbols.insert(*member);
                            self.named_param_vars.push((compound.clone(), var));
                            self.push_op(WengertOp {
                                id: self.list.ops.len() as u32,
                                result: var,
                                op: PrimalOp::Param(compound),
                                inputs: vec![],
                                saved_for_backward: false,
                                checkpointed: false,
                            });
                        }
                        if let Some(leaf_type) = leaf_type {
                            self.list.var_types.insert(var, leaf_type);
                        }
                        Some(var)
                    } else {
                        // Data access (e.g., batch.input_ids) — emit a dict_get op
                        // that depends on the object value, not a disconnected leaf.
                        // This preserves the computation edge: batch -> dict_get -> tensor.
                        self.extract_key_read(object, expr, &field_name, Some(compound))
                    }
                }
            }

            ExprKind::BinaryOp { left, op, right } => {
                // A mask of tensors is the tape's: its comparison broadcasts
                // and compares exactly, which `Condition` below does not.
                let of_tensors = self.type_map.is_some_and(|tm| {
                    [left, right]
                        .iter()
                        .any(|e| tm.get(&e.id).is_some_and(|ty| ty.is_tensor()))
                });
                if op.is_comparison() && of_tensors {
                    return None;
                }
                let l = self.extract_expr(left)?;
                let r = self.extract_expr(right)?;
                let result = self.alloc_var();
                let primal_op = match op {
                    BinOp::Add => PrimalOp::Add,
                    BinOp::Sub => PrimalOp::Sub,
                    BinOp::Mul => PrimalOp::Mul,
                    BinOp::Div => PrimalOp::Div,
                    // Comparison operators (non-differentiable, used for branch conditions)
                    BinOp::Gt => PrimalOp::Condition(CompareKind::Gt),
                    BinOp::Lt => PrimalOp::Condition(CompareKind::Lt),
                    BinOp::GtEq => PrimalOp::Condition(CompareKind::GtEq),
                    BinOp::LtEq => PrimalOp::Condition(CompareKind::LtEq),
                    BinOp::Eq => PrimalOp::Condition(CompareKind::Eq),
                    BinOp::NotEq => PrimalOp::Condition(CompareKind::NotEq),
                    BinOp::MatMul => PrimalOp::Matmul,
                    _ => return None, // Unsupported op for AD
                };
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: primal_op,
                    inputs: vec![l, r],
                    saved_for_backward: false,
                    checkpointed: false,
                });
                Some(result)
            }

            // Pipe operator: `x |> f`
            //
            // Semantics depend on `f`:
            //   • `x |> tensor_field`  (bare Ident that resolves to a model Tensor param)
            //     → equivalent to `x @ tensor_field`, i.e. Matmul.
            //   • `x |> func`          (bare Ident that resolves to an input/local var)
            //     → Matmul(x, func_var).
            //   • Anything else        → extract RHS as a full expression, Matmul(x, rhs).
            //
            // The special case for bare model-field identifiers handles forward
            // bodies of the form `x |> q_proj |> k_proj |> …` where `q_proj` etc.
            // are model fields, not function names.  We resolve them via
            // `self_context` + `context_to_model_type` just as `ExprKind::MemberAccess`
            // with `SelfRef` would.
            ExprKind::Pipe { left, right } => {
                // Otherwise `x |> f` calls `f`, which this graph does not.
                if self.is_block() && !self.pipes_into_weight(right) {
                    self.refuse(
                        "it has a `|>` that is not a product with one of the model's weights"
                            .to_string(),
                    );
                    return None;
                }
                let left_var = self.extract_expr(left)?;

                // Try to resolve the RHS.  For a bare Ident we first attempt the
                // model-field path (registers a Param op if needed), then fall back
                // to symbol_to_var lookup.
                let right_var = if let ExprKind::Ident(sym) = &right.kind {
                    // Fast path: already registered.
                    if let Some(&v) = self.symbol_to_var.get(sym) {
                        v
                    } else {
                        // Try model-field path: look up "<self_context>.<ident_name>".
                        let ident_name = self.interner.resolve(sym.0).unwrap_or("?").to_string();
                        let resolved = if let Some(ctx) = self.self_context.clone() {
                            if self.context_to_model_type.contains_key(&ctx) {
                                let compound = format!("{}.{}", ctx, ident_name);
                                // Check if already present in var_names (idempotent).
                                let existing = self
                                    .list
                                    .var_names
                                    .iter()
                                    .find_map(|(&vid, n)| if n == &compound { Some(vid) } else { None });
                                if let Some(vid) = existing {
                                    Some(vid)
                                } else {
                                    // Register as a Param leaf (or a frozen
                                    // Input leaf for CPKD teacher fields).
                                    let var = self.alloc_var();
                                    self.list.var_names.insert(var, compound.clone());
                                    // CFTP v10 (item 5): mirror the
                                    // MemberAccess-site rank plumbing so
                                    // pipe-RHS model-field accesses
                                    // (`x |> q_proj`) also populate
                                    // `known_ranks` — otherwise a rank-3
                                    // `q_proj` field would slip past the
                                    // matcher via the pipe form only.
                                    if let Some(pt) = self
                                        .context_to_model_type
                                        .get(&ctx)
                                        .cloned()
                                    {
                                        if let Some(&r) = self
                                            .model_field_ranks
                                            .get(&pt)
                                            .and_then(|fields| fields.get(&ident_name))
                                        {
                                            self.known_ranks.insert(var, r);
                                        }
                                        // Item 4: mirror the dims for the
                                        // pipe form too, or a head written
                                        // `x |> lm_head` would be inferable
                                        // through one syntax and not the
                                        // other.
                                        if let Some(d) = self
                                            .model_field_dims
                                            .get(&pt)
                                            .and_then(|fields| fields.get(&ident_name))
                                        {
                                            self.known_dims.insert(var, d.clone());
                                        }
                                        if let Some(&sv) = self
                                            .model_field_scalar_values
                                            .get(&pt)
                                            .and_then(|fields| fields.get(&ident_name))
                                        {
                                            self.known_scalar_values.insert(var, sv);
                                            if is_const_config_field(&ident_name) {
                                                self.const_config_vars.insert(var);
                                            }
                                        }
                                    }
                                    if self.is_frozen_compound(&compound) {
                                        // CPKD (I-11): teacher field via
                                        // pipe — Input leaf, no adjoint.
                                        self.frozen_input_vars
                                            .push((compound.clone(), var));
                                        self.push_op(WengertOp {
                                            id: self.list.ops.len() as u32,
                                            result: var,
                                            op: PrimalOp::Input(compound),
                                            inputs: vec![],
                                            saved_for_backward: false,
                                            checkpointed: false,
                                        });
                                    } else {
                                        self.param_symbols.insert(*sym);
                                        self.named_param_vars
                                            .push((compound.clone(), var));
                                        self.push_op(WengertOp {
                                            id: self.list.ops.len() as u32,
                                            result: var,
                                            op: PrimalOp::Param(compound),
                                            inputs: vec![],
                                            saved_for_backward: false,
                                            checkpointed: false,
                                        });
                                    }
                                    Some(var)
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        // If the model-field path failed (e.g., `relu` is a free
                        // function, not a model field), fall through to extracting
                        // the RHS as a normal expression.  Without this, `x |> relu
                        // |> q_proj` would return None here and collapse the whole
                        // pipe chain to a stub.
                        if let Some(vid) = resolved {
                            vid
                        } else {
                            self.extract_expr(right)?
                        }
                    }
                } else {
                    // Non-Ident RHS (e.g. a function call or nested pipe):
                    // extract it normally.
                    self.extract_expr(right)?
                };

                // Emit Matmul(left, right) — `x |> w` ≡ `x @ w`.
                let result = self.alloc_var();
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: PrimalOp::Matmul,
                    inputs: vec![left_var, right_var],
                    saved_for_backward: false,
                    checkpointed: false,
                });
                Some(result)
            }

            // `-N` is an integer literal too. Lowered as `Neg(Constant)` it
            // became a tensor, and a shape list (`reshape([-1, d])`) then
            // received that tensor's handle as a dimension.
            ExprKind::UnaryOp { op: AstUnaryOp::Neg, operand }
                if matches!(operand.kind, ExprKind::IntLiteral(_)) =>
            {
                let value = Self::extract_int_literal(expr)?;
                let result = self.alloc_var();
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: PrimalOp::Constant(value as f64),
                    inputs: vec![],
                    saved_for_backward: false,
                    checkpointed: false,
                });
                self.list.var_types.insert(result, WengertType::Integer);
                Some(result)
            }

            ExprKind::UnaryOp { op, operand } => {
                let input = self.extract_expr(operand)?;
                let result = self.alloc_var();
                let primal_op = match op {
                    AstUnaryOp::Neg => PrimalOp::Neg,
                    _ => return None,
                };
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: primal_op,
                    inputs: vec![input],
                    saved_for_backward: false,
                    checkpointed: false,
                });
                Some(result)
            }

            ExprKind::Call { callee, args } => {
                // Check for model method calls: obj.method(args) → inline the method body.
                // Not inside an inlined free function: there the receiver is
                // a value, and dispatching on its NAME would bind a
                // parameter called `m` to the block's model `m`.
                if !self.in_function_frame()
                    && let ExprKind::MemberAccess { object, member } = &callee.kind
                {
                    let method_name = self.interner.resolve(member.0).unwrap_or("?").to_string();

                    // Case 1: obj.method(args) where obj is an Ident (e.g., m.forward_train(...))
                    if let ExprKind::Ident(obj_sym) = &object.kind {
                        let obj_type = self
                            .model_instance_types
                            .get(obj_sym)
                            .filter(|_| self.model_prefix(*obj_sym).is_some())
                            .cloned();
                        if let Some(model_type) = obj_type {
                            let fn_def = self
                                .model_method_bodies
                                .get(&model_type)
                                .and_then(|methods| methods.get(&method_name))
                                .cloned();
                            if let Some(fn_def) = fn_def {
                                return self.inline_method_call(
                                    *obj_sym,
                                    &fn_def,
                                    args,
                                    Some(model_type.as_str()),
                                );
                            } else {
                                nsl_log::nsl_log!(INFO, "source-ad", "[source-ad] method '{}' not found in model type '{}' (available: {:?})",
                                    method_name, model_type,
                                    self.model_method_bodies.get(&model_type)
                                        .map(|m| m.keys().collect::<Vec<_>>())
                                        .unwrap_or_default());
                            }
                        }
                    }

                    // Case 2: self.sub_model.method(args) — nested model field
                    if let ExprKind::MemberAccess {
                        object: inner_obj,
                        member: field_sym,
                    } = &object.kind
                    {
                        let obj_prefix = match &inner_obj.kind {
                            ExprKind::SelfRef => self.self_context.clone(),
                            ExprKind::Ident(sym) => self.model_prefix(*sym),
                            _ => None,
                        };
                        if let Some(prefix) = obj_prefix {
                            let sub_field_name = self
                                .interner
                                .resolve(field_sym.0)
                                .unwrap_or("?")
                                .to_string();
                            let compound_prefix = format!("{}.{}", prefix, sub_field_name);

                            // Find the sub-model's type
                            let parent_type = self.context_to_model_type.get(&prefix).cloned();
                            let sub_type = parent_type
                                .as_ref()
                                .and_then(|pt| self.model_field_types.get(pt))
                                .and_then(|fields| fields.get(&sub_field_name))
                                .cloned();

                            if let Some(ref sub_type) = sub_type {
                                // Don't try to inline array types
                                if !sub_type.starts_with('[') {
                                    self.context_to_model_type
                                        .insert(compound_prefix.clone(), sub_type.clone());
                                    let fn_def = self
                                        .model_method_bodies
                                        .get(sub_type)
                                        .and_then(|methods| methods.get(&method_name))
                                        .cloned();
                                    if let Some(fn_def) = fn_def {
                                        // Pre-extract args in CALLER's context before switching to callee's context.
                                        // This is critical: args like `self.attn_norm.forward(x)` use `self` referring
                                        // to the caller's model (TransformerBlock), not the callee (GQA).
                                        let extracted = self.pre_extract_args(&fn_def, args)?;
                                        let saved_self = self.self_context.clone();
                                        // `teacher.encoder.forward(x)` from
                                        // the step body is the teacher's
                                        // forward too (`frozen_inline_depth`).
                                        let frozen = self.is_frozen_compound(&compound_prefix);
                                        self.self_context = Some(compound_prefix);
                                        if frozen {
                                            self.frozen_inline_depth += 1;
                                        }
                                        let sub_type_owned = sub_type.clone();
                                        let result = self.inline_method_body(
                                            &fn_def,
                                            extracted,
                                            Some(sub_type_owned.as_str()),
                                        );
                                        if frozen {
                                            self.frozen_inline_depth -= 1;
                                        }
                                        self.self_context = saved_self;
                                        return result;
                                    }
                                }
                            }
                        }
                    }

                    // Case 3: self.method(args) — method call on self
                    if let ExprKind::SelfRef = &object.kind
                        && let Some(ctx) = self.self_context.clone()
                    {
                        let model_type = self.context_to_model_type.get(&ctx).cloned();
                        if let Some(model_type) = model_type {
                            let fn_def = self
                                .model_method_bodies
                                .get(&model_type)
                                .and_then(|methods| methods.get(&method_name))
                                .cloned();
                            if let Some(fn_def) = fn_def {
                                // Pre-extract args in caller's context
                                let extracted = self.pre_extract_args(&fn_def, args)?;
                                let saved_self = self.self_context.clone();
                                self.self_context = Some(ctx);
                                let result = self.inline_method_body(
                                    &fn_def,
                                    extracted,
                                    Some(model_type.as_str()),
                                );
                                self.self_context = saved_self;
                                return result;
                            }
                        }
                    }
                }

                // Tensor method calls: tensor.reshape(arg), tensor.transpose(d0, d1), etc.
                if let ExprKind::MemberAccess { object, member } = &callee.kind {
                    let method_name = self.interner.resolve(member.0).unwrap_or("?").to_string();
                    match method_name.as_str() {
                        "transpose" => {
                            let obj = self.extract_expr(object)?;
                            if let Some((dim0, dim1)) = Self::extract_transpose_dims(args) {
                                let result = self.alloc_var();
                                self.push_op(WengertOp {
                                    id: self.list.ops.len() as u32,
                                    result,
                                    op: PrimalOp::Transpose { dim0, dim1 },
                                    inputs: vec![obj],
                                    saved_for_backward: false,
                                    checkpointed: false,
                                });
                                return Some(result);
                            }

                            // Dims that are not integer literals cannot be
                            // baked into `PrimalOp::Transpose`. This used to
                            // emit `Passthrough("transpose")`, which has no AD
                            // rule: the forward was right and the gradient
                            // through it was silently ZERO
                            // (`x.transpose(i, j)` with `let i = 0`). Decline
                            // the extraction instead, so the block runs on
                            // tape AD, which reads the dims at run time.
                            let _ = obj;
                            return None;
                        }
                        "reshape" | "contiguous" | "item" | "expand" | "squeeze" | "unsqueeze" => {
                            let obj = self.extract_expr(object)?;
                            // `.item()` on a CONFIG tensor is a compile-time
                            // constant — emit it as one instead of a readback.
                            //
                            // The house idiom stores dims as `full([1],
                            // float(n))` fields and reads them back on every
                            // forward. On device that lowers to
                            // `nsl_tensor_item`, which is a
                            // `cuCtxSynchronize()` plus a 4-byte DtoH: a full
                            // pipeline drain to re-learn a number `ctor_fold`
                            // already proved constant. At 500M/24 blocks
                            // (2026-08-26) that was 432 reads per MICRO-BATCH
                            // — 24 blocks x 9 reads x (forward + the CCR
                            // recompute clone in the adjoint) — at ~500 us
                            // each.
                            //
                            // Read that ~500 us as a STALL, not as removable
                            // host work: `cuCtxSynchronize` blocks until the
                            // queue drains, so most of what the timer
                            // attributes is GPU work the host is waiting on,
                            // and deleting the read reclaims the lost
                            // host/device OVERLAP rather than 216 ms of
                            // compute. The measured, unambiguous win is
                            // elsewhere: a synchronous readback cannot be
                            // captured into a cuda graph, and these reads
                            // tainted 25 of the 51 regions — every per-block
                            // forward slice plus the monolithic adjoint
                            // region — into permanent eager mode. Taints go
                            // 200 -> 0.
                            //
                            // This also removes a real inconsistency rather
                            // than adding one: the dropout backward ALREADY
                            // bakes the folded constant into its 1/(1-p)
                            // scale (see the `dropout` arm), while the
                            // forward was reading the tensor. Folding both
                            // makes them agree by construction.
                            if method_name == "item" && item_fold_enabled()
                                && let Some(v) = self.resolve_const_config_scalar(obj)
                            {
                                let result = self.alloc_var();
                                self.known_scalar_values.insert(result, v);
                                self.const_config_vars.insert(result);
                                self.push_op(WengertOp {
                                    id: self.list.ops.len() as u32,
                                    result,
                                    op: PrimalOp::Constant(v),
                                    inputs: vec![],
                                    saved_for_backward: false,
                                    checkpointed: false,
                                });
                                return Some(result);
                            }
                            let mut inputs = vec![obj];
                            for arg in args {
                                inputs.push(self.extract_expr(&arg.value)?);
                            }
                            let result = self.alloc_var();
                            self.push_op(WengertOp {
                                id: self.list.ops.len() as u32,
                                result,
                                op: PrimalOp::Passthrough(method_name),
                                inputs,
                                saved_for_backward: false,
                                checkpointed: false,
                            });
                            return Some(result);
                        }
                        "shape" | "ndim" => {
                            // Property access compiled as method — non-diff metadata
                            let obj = self.extract_expr(object)?;
                            let result = self.alloc_var();
                            self.push_op(WengertOp {
                                id: self.list.ops.len() as u32,
                                result,
                                op: PrimalOp::Passthrough(method_name),
                                inputs: vec![obj],
                                saved_for_backward: false,
                                checkpointed: false,
                            });
                            return Some(result);
                        }
                        _ => {} // fall through to model method handling
                    }
                }

                // Regular function call: extract function name.
                //
                // WRGA B.3.2 Option 3: synth Calls emitted by the adapter
                // rewrite use a sentinel Symbol for the callee Ident. The
                // real FFI name lives in `synth_call_names` keyed by the
                // callee's NodeId — consult it FIRST so the fused-FFI
                // dispatch below can match.
                let func_name = if let Some(synth) = self.synth_call_names.get(&callee.id) {
                    synth.clone()
                } else if let ExprKind::Ident(sym) = &callee.kind {
                    self.interner.resolve(sym.0).unwrap_or("").to_string()
                } else if let ExprKind::MemberAccess { object, member } = &callee.kind {
                    let method = self.interner.resolve(member.0).unwrap_or("?");
                    let obj_desc = match &object.kind {
                        ExprKind::Ident(s) => {
                            format!("Ident({})", self.interner.resolve(s.0).unwrap_or("?"))
                        }
                        ExprKind::SelfRef => "self".to_string(),
                        ExprKind::MemberAccess {
                            object: inner,
                            member: m,
                        } => {
                            let m_name = self.interner.resolve(m.0).unwrap_or("?");
                            match &inner.kind {
                                ExprKind::SelfRef => format!("self.{}", m_name),
                                ExprKind::Ident(s) => format!(
                                    "{}.{}",
                                    self.interner.resolve(s.0).unwrap_or("?"),
                                    m_name
                                ),
                                _ => format!("?.{}", m_name),
                            }
                        }
                        _ => format!("{:?}", std::mem::discriminant(&object.kind)),
                    };
                    nsl_log::nsl_log!(INFO, "source-ad", "[source-ad] unresolved method call: {}.{}() — model type not found in method bodies", obj_desc, method);
                    self.note_inline_decline(format!("it calls the method `.{method}()`, which source AD does not resolve inside a function"));
                    return None;
                } else {
                    nsl_log::nsl_log!(WARN, "source-ad", 
                        "[source-ad] unsupported callee expression: {:?}",
                        std::mem::discriminant(&callee.kind)
                    );
                    return None; // Complex callee -- can't extract
                };

                // A variable called by its name is the function it holds,
                // whatever a builtin of that name computes.
                if self.is_block()
                    && !self.synth_call_names.contains_key(&callee.id)
                    && let ExprKind::Ident(sym) = &callee.kind
                    && self.symbol_to_var.contains_key(sym)
                {
                    self.refuse(format!("it calls `{func_name}`, a function held in a variable"));
                    return None;
                }

                // QAT / STE fake_quant(x, dtype, group_size [, clip_grad]) —
                // extract only the tensor operand `x` and parse mode/group_size/clip_grad
                // literals directly so string dtype names don't fail tensor extraction.
                if matches!(
                    func_name.as_str(),
                    "fake_quant" | "fake_quant_ste" | "nsl_tensor_fake_quant"
                ) && args.len() >= 3
                    && self.own_module_fn(&func_name).is_none()
                {
                    let x_var = self.extract_expr(&args[0].value)?;
                    let mode: i64 = match &args[1].value.kind {
                        ExprKind::StringLiteral(s) => match s.as_str() {
                            "int8" => 0,
                            "int4" => 1,
                            "ternary158" | "bitnet158" => 2,
                            "fp8_e4m3" | "fp8" => 3,
                            "fp4_e2m1" | "fp4" | "nvfp4" => 4,
                            _ => return None,
                        },
                        ExprKind::IntLiteral(v) => *v,
                        _ => return None,
                    };
                    let group_size: i64 = match &args[2].value.kind {
                        ExprKind::IntLiteral(v) => *v,
                        ExprKind::UnaryOp {
                            op: AstUnaryOp::Neg,
                            operand,
                        } => match &operand.kind {
                            ExprKind::IntLiteral(v) => -*v,
                            _ => return None,
                        },
                        _ => return None,
                    };
                    let clip_grad: bool = match args.get(3).map(|a| &a.value.kind) {
                        None => true,
                        Some(ExprKind::IntLiteral(v)) => *v != 0,
                        Some(ExprKind::BoolLiteral(b)) => *b,
                        _ => return None,
                    };
                    let result = self.alloc_var();
                    self.push_op(WengertOp {
                        id: self.list.ops.len() as u32,
                        result,
                        op: PrimalOp::FakeQuant {
                            mode,
                            group_size,
                            clip_grad,
                        },
                        inputs: vec![x_var],
                        saved_for_backward: false,
                        checkpointed: false,
                    });
                    return Some(result);
                }

                // Extract arguments
                let mut input_vars = Vec::new();
                for arg in args {
                    input_vars.push(self.extract_expr(&arg.value)?);
                }

                // A function the module this call is written in declares is
                // the function the call names, whatever a builtin of the same
                // name computes: inline its body. "The module this call is
                // written in" is the module being compiled for the block's
                // own body and its functions, and the imported module for a
                // body inlined from one: a library function never calls the
                // user's `fn sq` because the user happens to declare one.
                // Synthesised callees carry a sentinel symbol and are never
                // user functions; a local binding of the same name is a
                // value, not this fn.
                if !self.synth_call_names.contains_key(&callee.id)
                    && let ExprKind::Ident(callee_sym) = &callee.kind
                    && !self.symbol_to_var.contains_key(callee_sym)
                    && let Some(fn_def) = self.own_module_fn(&func_name)
                {
                    let module = self.current_module().map(str::to_string);
                    return self.inline_user_fn(&func_name, module, &fn_def, args, &input_vars);
                }
                // The same for a function imported from another of the user's
                // modules: the names in the table below are the builtins' and
                // the standard library's.
                if !self.synth_call_names.contains_key(&callee.id)
                    && let ExprKind::Ident(callee_sym) = &callee.kind
                    && !self.symbol_to_var.contains_key(callee_sym)
                    && let Some(body) = self.imported_fns.by_name.get(&func_name).filter(|b| !b.stdlib).cloned()
                {
                    return self.inline_user_fn(&func_name, Some(body.module), &body.def, args, &input_vars);
                }

                // `cast_like` and `half_to_f32` as the standard library uses
                // them change nothing in an f32 program, so there they are
                // their first argument. A call the program writes itself may
                // convert, and is left to the tape.
                if matches!(func_name.as_str(), "cast_like" | "half_to_f32")
                    && self.current_module().is_some_and(|m| self.imported_fns.stdlib_modules.contains(m))
                {
                    return input_vars.first().copied();
                }

                let result = self.alloc_var();
                let primal_op = match func_name.as_str() {
                    // Elementwise unary
                    "relu" => PrimalOp::Relu,
                    "sigmoid" => PrimalOp::Sigmoid,
                    "tanh" => PrimalOp::Tanh,
                    "gelu" => PrimalOp::Gelu,
                    "silu" | "swish" => PrimalOp::Silu,
                    "exp" => PrimalOp::Exp,
                    "log" => PrimalOp::Log,
                    "sqrt" => PrimalOp::Sqrt,
                    "abs" => PrimalOp::Abs,
                    // `bias_add(x, b)` is `x + b` with `b` broadcast along
                    // the last dimension: the Add rule, whose adjoint sums
                    // each operand's gradient down to its shape. The block
                    // fell back to the tape on it.
                    "bias_add" if input_vars.len() == 2 => PrimalOp::Add,
                    // Linear algebra
                    "matmul" => PrimalOp::Matmul,
                    // Reductions — extract dim from second arg if present
                    "softmax" => {
                        // No dim argument means the last dim. A dim that is
                        // present but not an integer literal is NOT the last
                        // dim: it used to be taken as -1 here, so forward and
                        // adjoint agreed with each other and both computed
                        // the wrong function. Decline, as the reductions do.
                        let dim = match args.get(1) {
                            None => -1,
                            Some(a) => match &a.value.kind {
                                ExprKind::IntLiteral(v) => *v,
                                ExprKind::UnaryOp {
                                    op: AstUnaryOp::Neg,
                                    operand,
                                } => match &operand.kind {
                                    ExprKind::IntLiteral(v) => -*v,
                                    _ => return None,
                                },
                                _ => return None,
                            },
                        };
                        PrimalOp::Softmax { dim }
                    }
                    "log_softmax" => {
                        // No dim argument means the last dim. A dim that is
                        // present but not an integer literal is NOT the last
                        // dim: it used to be taken as -1 here, so forward and
                        // adjoint agreed with each other and both computed
                        // the wrong function. Decline, as the reductions do.
                        let dim = match args.get(1) {
                            None => -1,
                            Some(a) => match &a.value.kind {
                                ExprKind::IntLiteral(v) => *v,
                                ExprKind::UnaryOp {
                                    op: AstUnaryOp::Neg,
                                    operand,
                                } => match &operand.kind {
                                    ExprKind::IntLiteral(v) => -*v,
                                    _ => return None,
                                },
                                _ => return None,
                            },
                        };
                        PrimalOp::LogSoftmax { dim }
                    }
                    // Normalization. eps: a constant is baked into the op; a
                    // model field (`self.eps`, the stdlib modules) or other
                    // scalar leaf is read at run time (`norm_eps`);
                    // certificates `layernorm_field_eps` / `rmsnorm_field_eps`.
                    "layer_norm" | "layernorm" => PrimalOp::LayerNorm {
                        eps: self.norm_eps(args, &input_vars, 3, "layernorm")?,
                    },
                    "batch_norm" | "batchnorm" => PrimalOp::BatchNorm {
                        eps: 1e-5,
                        training: true,
                    },
                    "rmsnorm" | "rms_norm" => PrimalOp::RMSNorm {
                        eps: self.norm_eps(args, &input_vars, 2, "rmsnorm")?,
                    },
                    // CFTP §4.4 G3 (Sprint 4): user-facing `fused_linear_ce`.
                    //
                    // When the active train block carries `@fused_lm_ce(enabled=true)`
                    // AND all four shape hints are populated, recognise the call
                    // as a single `PrimalOp::FusedLinearCe` instead of stepping
                    // into the stdlib composite (matmul + cross_entropy).
                    //
                    // When the decorator is absent or shape hints are missing,
                    // we INTENTIONALLY return `None` so callers fall through to
                    // the regular function-body lowering — preserving the
                    // composite path's bit-identity for inference / disabled
                    // decorators.  This honours the Sprint 4 regression
                    // invariant: a program without `@fused_lm_ce` always emits
                    // the composite.
                    // CPKD: user-facing `fused_kl_ce(x_s, W_s, b_s, x_t, W_t,
                    // b_t, targets, alpha, temperature)`.
                    //
                    // With `@fused_kl_ce(enabled = true)` and all five shape
                    // hints on the enclosing distill block it becomes one
                    // `PrimalOp::FusedKlCe`; alpha and temperature must then
                    // be numeric LITERALS (they bake into the kernel as
                    // compile-time constants). Without an enabled decorator
                    // -- none written, `enabled = false`, a `--target cpu`
                    // or `--training-reference` compile -- the standard
                    // library's composite of the same name is inlined, so the
                    // call computes the same loss everywhere. (It used to
                    // fail the extraction instead, which a distill block
                    // turns into a hard error: `fused_kl_ce` could only be
                    // used where the kernel could fire.)
                    //
                    // Either way the call-site alpha and temperature are
                    // range-checked, and must agree with the distill `loss:`
                    // section when it states them.
                    "fused_kl_ce" => {
                        if args.len() != 9 {
                            nsl_log::nsl_log!(INFO, "source-ad", 
                                "[source-ad] fused_kl_ce expected 9 args (x_s, W_s, bias_s, \
                                 x_t, W_t, bias_t, targets, alpha, temperature), got {}",
                                args.len()
                            );
                            return None;
                        }
                        let alpha = Self::extract_f64_literal(&args[7].value);
                        let temperature = Self::extract_f64_literal(&args[8].value);
                        if let Some(a) = alpha
                            && !(0.0..=1.0).contains(&a)
                        {
                            self.pending_refusal = Some(format!(
                                "fused_kl_ce: alpha = {a} is outside [0, 1]. alpha weights the \
                                 hard-label cross-entropy and 1 - alpha the KL term, so a value \
                                 outside that range gives one of them a negative weight."
                            ));
                            return None;
                        }
                        if let Some(t) = temperature
                            && t <= 0.0
                        {
                            self.pending_refusal = Some(format!(
                                "fused_kl_ce: temperature = {t} is not positive. The logits are \
                                 divided by it."
                            ));
                            return None;
                        }
                        // Consistency with the distill `loss:` section: the
                        // section states the loss, the call computes it, and
                        // the two must be the same numbers.
                        let (loss_alpha, loss_temp) = self.distill_loss_alpha_temp;
                        for (key, declared, written) in [
                            ("alpha", loss_alpha, alpha),
                            ("temperature", loss_temp, temperature),
                        ] {
                            let Some(declared) = declared else { continue };
                            match written {
                                Some(w) if (w - declared).abs() <= 1e-12 => {}
                                Some(w) => {
                                    self.pending_refusal = Some(format!(
                                        "fused_kl_ce is called with {key} = {w}, but the distill \
                                         block's `loss:` section declares {key} = {declared}. \
                                         Make them agree, or remove the key from the section."
                                    ));
                                    return None;
                                }
                                None => {
                                    self.pending_refusal = Some(format!(
                                        "the distill block's `loss:` section declares {key} = \
                                         {declared}, but fused_kl_ce is called with a {key} \
                                         that is not a numeric literal, so the two cannot be \
                                         checked against each other. Write the literal at the \
                                         call, or remove the key from the section."
                                    ));
                                    return None;
                                }
                            }
                        }
                        if let Some(cfg) = self.fused_kl_ce_config.as_ref()
                            && cfg.enabled
                        {
                            let (Some(v), Some(hs), Some(ht), Some(b), Some(sl)) = (
                                cfg.vocab_size,
                                cfg.student_hidden,
                                cfg.teacher_hidden,
                                cfg.batch_size,
                                cfg.seq_len,
                            ) else {
                                self.pending_refusal = Some(
                                    "@fused_kl_ce(enabled = true) is missing one of its shape \
                                     hints (vocab_size, hidden_size, teacher_hidden, batch_size, \
                                     seq_len), so the fused kernel cannot be built. Add the \
                                     hints, or set enabled = false to compute fused_kl_ce with \
                                     the standard-library composite."
                                        .to_string(),
                                );
                                return None;
                            };
                            let (Some(alpha), Some(temperature)) = (alpha, temperature) else {
                                self.pending_refusal = Some(
                                    "@fused_kl_ce(enabled = true): alpha and temperature must \
                                     be numeric literals at the fused_kl_ce(...) call, because \
                                     the kernel takes them as compile-time constants. Write \
                                     literals, or set enabled = false to compute fused_kl_ce \
                                     with the standard-library composite."
                                        .to_string(),
                                );
                                return None;
                            };
                            let vt = cfg.vocab_tile.unwrap_or(
                                crate::cpkd_fused_loss::FusedKlCeConfig::default()
                                    .vocab_tile,
                            );
                            let seven: Vec<VarId> =
                                input_vars[0..7].to_vec();
                            self.push_op(WengertOp {
                                id: self.list.ops.len() as u32,
                                result,
                                op: PrimalOp::FusedKlCe {
                                    vocab_size: v,
                                    student_hidden: hs,
                                    teacher_hidden: ht,
                                    batch_size: b,
                                    seq_len: sl,
                                    vocab_tile: vt,
                                    ignore_index: -100,
                                    alpha_bits: alpha.to_bits(),
                                    temperature_bits: temperature.to_bits(),
                                },
                                inputs: seven,
                                saved_for_backward: false,
                                checkpointed: false,
                            });
                            self.kl_ce_calls.push(KlCeCall {
                                alpha: Some(alpha),
                                temperature: Some(temperature),
                                fused: true,
                            });
                            return Some(result);
                        }
                        // No enabled decorator: the composite.
                        let Some(body) = self.imported_fns.by_name.get("fused_kl_ce").cloned()
                        else {
                            nsl_log::nsl_log!(WARN, "source-ad",
                                "[source-ad] fused_kl_ce: the standard-library definition is not \
                                 available to inline (import it with `from nsl.nn.losses import \
                                 fused_kl_ce`), and no enabled @fused_kl_ce decorator selects the \
                                 fused kernel"
                            );
                            return None;
                        };
                        let composite = self.inline_user_fn(
                            "fused_kl_ce",
                            Some(body.module),
                            &body.def,
                            args,
                            &input_vars,
                        )?;
                        self.kl_ce_calls.push(KlCeCall { alpha, temperature, fused: false });
                        return Some(composite);
                    }
                    "fused_linear_ce" => {
                        if args.len() != 4 {
                            nsl_log::nsl_log!(INFO, "source-ad", 
                                "[source-ad] fused_linear_ce expected 4 args (x, W, bias, targets), got {}",
                                args.len()
                            );
                            return None;
                        }
                        // Item 6: an EXPLICIT `fused_linear_ce(...)` call that
                        // silently expands to the stdlib composite is the same
                        // broken promise as the auto-substitution case — more
                        // so, because the user named the fused function
                        // directly, so there is no reading under which the
                        // composite was the request.
                        //
                        // Diagnose HERE rather than recording a decline for the
                        // train-block refusal to report: every path out of this
                        // arm without a substitution `return None`s, which fails
                        // source-AD extraction outright, and the refusal in
                        // `stmt.rs` is gated on `extraction_ok`. A decline
                        // pushed here would be recorded and then never read —
                        // silence with extra steps. This mirrors the
                        // `fused_kl_ce` arm above, which diagnoses in place for
                        // the same reason.
                        match self.fused_ce_config.as_ref() {
                            None => nsl_log::nsl_log!(WARN, "fused-lm-ce", 
                                "[fused-lm-ce] fused_linear_ce(...) called without an \
                                 active @fused_lm_ce decorator; the stdlib composite \
                                 (matmul + cross_entropy) will run instead, \
                                 materializing the full [batch*seq, vocab] logits. \
                                 Add @fused_lm_ce(enabled=true, vocab_size=, \
                                 hidden_size=, batch_size=, seq_len=) to the train block"
                            ),
                            Some(cfg) if !cfg.enabled => nsl_log::nsl_log!(INFO, "fused-lm-ce", 
                                "[fused-lm-ce] fused_linear_ce(...): @fused_lm_ce is \
                                 present but enabled=false; the stdlib composite will \
                                 run instead"
                            ),
                            Some(cfg) => {
                                let missing = missing_shape_hints(cfg);
                                if !missing.is_empty() {
                                    nsl_log::nsl_log!(INFO, "fused-lm-ce", 
                                        "[fused-lm-ce] fused_linear_ce(...): {}",
                                        FusedLceDecline::MissingShapeHints { missing }
                                            .describe()
                                    );
                                }
                            }
                        }
                        if let Some(cfg) = self.fused_ce_config.as_ref()
                            && cfg.enabled
                            && let (Some(v), Some(h), Some(b), Some(s)) = (
                                cfg.vocab_size,
                                cfg.hidden_size,
                                cfg.batch_size,
                                cfg.seq_len,
                            )
                        {
                            let vt = cfg.vocab_tile.unwrap_or(
                                crate::fused_linear_ce::FusedLinearCEConfig::default().vocab_tile,
                            );
                            let is_large = v
                                > crate::fused_linear_ce::LARGE_VOCAB_THRESHOLD;
                            let four = vec![
                                input_vars[0], input_vars[1],
                                input_vars[2], input_vars[3],
                            ];
                            self.push_op(WengertOp {
                                id: self.list.ops.len() as u32,
                                result,
                                op: PrimalOp::FusedLinearCe {
                                    vocab_size: v,
                                    hidden_size: h,
                                    batch_size: b,
                                    seq_len: s,
                                    vocab_tile: vt,
                                    ignore_index: -100,
                                    is_large,
                                    // The explicit 4-arg call always
                                    // has a real bias and a flat
                                    // [rows, H] x by its stdlib
                                    // signature contract.
                                    has_bias: true,
                                    x_rank3: false,
                                },
                                inputs: four,
                                saved_for_backward: false,
                                checkpointed: false,
                            });
                            self.fused_lce_substitutions += 1;
                            return Some(result);
                        }
                        // Fall through: composite expansion via the regular
                        // function-body lowering (stdlib `fused_linear_ce`
                        // body in stdlib/nsl/nn/losses.nsl).
                        return None;
                    }
                    // Loss functions
                    //
                    // CFTP §4.4 G3 (Sprint v3-1): auto-substitution into the
                    // fused linear-CE kernel when the surrounding `train` block
                    // carries `@fused_lm_ce(enabled = true, ...)` AND the
                    // `cross_entropy(logits, targets)` input was produced by
                    // the canonical `Add(Matmul(x, Transpose(W, 0, 1)), bias)`
                    // pattern (the same expansion the stdlib's
                    // `fused_linear_ce(x, W, bias, targets)` decomposes to).
                    //
                    // On a successful match we synthesise a single
                    // `PrimalOp::FusedLinearCe` with inputs `[x, W, bias,
                    // targets]` (the same four-input shape Sprint 4's
                    // explicit-call path uses) and return immediately.  The
                    // AD rule in `ad_rules.rs` then produces the three
                    // backward components automatically.
                    //
                    // On ANY of the following, we fall through to the
                    // standard `PrimalOp::CrossEntropyLoss` emission below —
                    // preserving the composite path's bit-identity:
                    //   * decorator absent, or `enabled = false`
                    //   * any of the four shape hints (vocab_size,
                    //     hidden_size, batch_size, seq_len) is `None`
                    //   * the upstream chain doesn't match the canonical
                    //     stdlib decomposition (see
                    //     `try_match_fused_linear_ce_pattern`)
                    //
                    // Item 6: the first bullet is a legitimate opt-out, but the
                    // other two are a BROKEN PROMISE — the user asked for the
                    // fused kernel and did not get it. Before item 6 all three
                    // fell through identically and silently, so
                    // `@fused_lm_ce(enabled = true)` on any production coder
                    // head (biasless, or reshaped between head and CE) compiled
                    // clean and materialized the full `[N, V]` logits gradient
                    // every step. Every decline is now recorded with its
                    // reason; `fused_lce_declines()` +
                    // `fused_lce_substitution_count()` let the train-block
                    // lowering refuse when NOTHING fused.
                    //
                    // This is the substitution site that the wengert_lower.rs
                    // Sprint 2.5 comment near `PrimalOp::CrossEntropyLoss`
                    // forward-referenced.
                    "cross_entropy" | "cross_entropy_loss" => {
                        // Only an ENABLED decorator makes a decline
                        // interesting. With no decorator, or `enabled = false`,
                        // the composite path is what was asked for.
                        let active = matches!(
                            self.fused_ce_config.as_ref(),
                            Some(cfg) if cfg.enabled
                        );
                        if active && !(args.len() == 2 && input_vars.len() == 2) {
                            self.fused_lce_declines
                                .push(FusedLceDecline::Arity { args: args.len() });
                        } else if active {
                            // `active` proves `fused_ce_config` is `Some`.
                            let cfg = self
                                .fused_ce_config
                                .clone()
                                .expect("active implies Some");
                            let missing = missing_shape_hints(&cfg);
                            if !missing.is_empty() {
                                self.fused_lce_declines.push(
                                    FusedLceDecline::MissingShapeHints { missing },
                                );
                            } else {
                                // All four hints present — the `expect`s cannot
                                // fire, `missing_shape_hints` just checked each.
                                let dims = FusedHeadDims {
                                    vocab_size: cfg.vocab_size.expect("checked above"),
                                    hidden_size: cfg.hidden_size.expect("checked above"),
                                    batch_size: cfg.batch_size.expect("checked above"),
                                    seq_len: cfg.seq_len.expect("checked above"),
                                };
                                let logits_var = input_vars[0];
                                let targets_var = input_vars[1];
                                match self.try_match_fused_linear_ce_pattern(logits_var) {
                                    Ok(m) => {
                                        self.emit_fused_lce_substitution(
                                            result,
                                            dims,
                                            cfg.vocab_tile,
                                            m,
                                            logits_var,
                                            targets_var,
                                            false,
                                        );
                                        return Some(result);
                                    }
                                    Err(reason) => {
                                        self.fused_lce_declines.push(reason);
                                    }
                                }
                            }
                        } else if args.len() == 2 && input_vars.len() == 2 {
                            // Item 4 — compiler inference. Reached only when no
                            // ENABLED decorator claimed this loss, so it can
                            // never override an explicit `enabled = false`
                            // opt-out or an explicit hint the user wrote.
                            //
                            // An `Arity` mismatch is deliberately NOT a decline
                            // here: `cross_entropy(logits, targets,
                            // label_smoothing=...)` is a perfectly good program
                            // that this fusion simply does not cover, and
                            // nobody asked for the fusion.
                            let logits_var = input_vars[0];
                            let targets_var = input_vars[1];
                            if let Some(sub) =
                                self.try_infer_fused_lm_head(logits_var)
                            {
                                self.emit_fused_lce_substitution(
                                    result,
                                    sub.dims,
                                    Some(sub.vocab_tile),
                                    sub.m,
                                    logits_var,
                                    targets_var,
                                    true,
                                );
                                self.inferred_heads.push((
                                    result,
                                    InferredHead {
                                        vocab_size: sub.dims.vocab_size,
                                        hidden_size: sub.dims.hidden_size,
                                        batch_size: sub.dims.batch_size,
                                        seq_len: sub.dims.seq_len,
                                        has_bias: sub.m.bias_var.is_some(),
                                    },
                                ));
                                return Some(result);
                            }
                        }
                        PrimalOp::CrossEntropyLoss
                    }
                    "mse_loss" => PrimalOp::MSELoss,
                    "l1_loss" => PrimalOp::L1Loss,
                    // Reductions
                    // `sum(x)` reduces everything; `sum(x, d, 0)` reduces one
                    // literal dim (a negative one counts from the end, as in
                    // the general call path). A non-literal dim, or keepdim
                    // on, stays on the tape: this extractor used to return a
                    // FULL reduction for all of them. The general path takes
                    // only these two arities, so neither does this.
                    "sum" | "mean" => {
                        // Named arguments may be out of order, and this binds
                        // by position.
                        if args.iter().any(|a| a.name.is_some()) {
                            return None;
                        }
                        let dim = match args.len() {
                            1 => None,
                            3 => {
                                let d = Self::extract_int_literal(&args[1].value);
                                let keepdim = Self::extract_int_literal(&args[2].value);
                                match (d, keepdim) {
                                    (Some(d), Some(0)) => Some(d),
                                    _ => {
                                        nsl_log::nsl_log!(WARN, "source-ad",
                                            "[source-ad] {}() needs a literal dim and keepdim off; \
                                             falling back to tape-based AD for this grad block",
                                            func_name
                                        );
                                        return None;
                                    }
                                }
                            }
                            _ => return None,
                        };
                        if func_name == "sum" {
                            PrimalOp::Sum { dim }
                        } else {
                            PrimalOp::Mean { dim }
                        }
                    }
                    // Regularization — extract p from second arg if literal.
                    //
                    // CRITICAL: dropout(x, p, training) — when the training
                    // arg statically resolves to a Constant(0.0), we MUST
                    // skip emitting Dropout entirely and pass the input
                    // through. Otherwise the wengert lower hardcodes
                    // training=1 in nsl_tensor_dropout, ablating ~p% of
                    // every activation on every step regardless of the
                    // user's training=false. The model never sees a stable
                    // representation and loss plateaus near random.
                    "dropout" => {
                        // A frozen model's forward (the distill teacher) is
                        // evaluated, not trained: dropout there is the
                        // identity whatever its training argument says.
                        // Emitting it made the teacher's logits -- the
                        // target the student is fitted to -- different on
                        // every step.
                        if self.frozen_inline_depth > 0 {
                            return input_vars.first().copied();
                        }
                        // Check the training arg (input_vars[2]) — if it
                        // resolves to PrimalOp::Constant(0.0), this is an
                        // inference-mode dropout call: emit identity.
                        let training_is_false = input_vars.get(2).is_some_and(|&tv| {
                            self.list.ops.iter().any(|op| {
                                op.result == tv
                                    && matches!(op.op, PrimalOp::Constant(c) if c == 0.0)
                            })
                        });
                        if training_is_false {
                            // Skip allocating a fresh result var — return
                            // the input directly so downstream uses see the
                            // passthrough.
                            return Some(input_vars[0]);
                        }
                        // Resolve p beyond the literal case: the house style
                        // passes `self._dropout_p.item()` — a ctor-folded
                        // 1-element config tensor, one Passthrough hop over a
                        // field read Item 5 already tracks. The bare
                        // `.unwrap_or(0.1)` default here silently ran REAL
                        // dropout at p=0.1 on models whose config said 0.0 —
                        // measured at 1B@2048 as ~1.5 GB of force-saved
                        // dropout outputs+masks at the peak (CCR force-saves
                        // Dropout: RNG is not replayable), multiplied per
                        // micro-batch by the CSLA window buffer.
                        let p_resolved = args
                            .get(1)
                            .and_then(|a| match &a.value.kind {
                                ExprKind::FloatLiteral(v) => Some(*v),
                                ExprKind::IntLiteral(v) => Some(*v as f64),
                                _ => None,
                            })
                            .or_else(|| {
                                input_vars
                                    .get(1)
                                    .and_then(|&pv| self.resolve_scalar_var(pv))
                            });
                        if p_resolved == Some(0.0) {
                            // p=0 dropout is the identity; emitting it anyway
                            // allocates an output AND a same-size mask per
                            // call and force-saves both.
                            return Some(input_vars[0]);
                        }
                        // The op emitted below always trains. A flag known
                        // only at run time (a number from outside the block,
                        // a field, a comparison) leaves a block to the tape.
                        if self.is_block()
                            && input_vars.get(2).is_some_and(|&flag| !self.is_constant(flag))
                        {
                            self.refuse(
                                "it calls dropout() with a training flag known only at run time"
                                    .to_string(),
                            );
                            return None;
                        }
                        // An unresolved p must REFUSE, not silently default:
                        // the old `.unwrap_or(0.1)` here is the exact bug
                        // class Milestone B measured (~1.5 GiB of phantom
                        // dropout state on p=0 configs). `pending_refusal`
                        // turns the extraction failure into a hard compile
                        // error instead of a silent tape fallback.
                        let Some(p) = p_resolved else {
                            self.pending_refusal = Some(
                                "dropout probability could not be resolved to a \
                                 compile-time constant under source AD. The \
                                 backward needs the compile-time scale 1/(1-p), \
                                 and a silent default (the old behavior assumed \
                                 0.1) trains a different model than the config \
                                 describes. Make p a literal or a ctor-folded \
                                 1-element config tensor read via `.item()` \
                                 (e.g. `_dropout_p: Tensor = full([1], 0.1)`), \
                                 set it to 0.0 to elide dropout, or drop \
                                 --source-ad/--pretrain-optimized (tape AD, the \
                                 default path, handles a runtime p correctly)."
                                    .to_string(),
                            );
                            return None;
                        };
                        if !(0.0..1.0).contains(&p) {
                            self.pending_refusal = Some(format!(
                                "dropout p={p} is outside [0, 1) — the \
                                 inverted-dropout scale 1/(1-p) is undefined at \
                                 p=1 and negative p is meaningless. Fix the \
                                 config value."
                            ));
                            return None;
                        }
                        // Two-op split (see wengert.rs): the mask becomes a
                        // first-class SSA value so the adjoint multiplies the
                        // gradient by the EXACT forward mask — not the p
                        // argument var, which is what the old single-op
                        // layout put at inputs[1].
                        let x = input_vars[0];
                        let mask_var = result;
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result: mask_var,
                            op: PrimalOp::DropoutMask { p },
                            inputs: vec![x],
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        let out_var = self.alloc_var();
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result: out_var,
                            op: PrimalOp::Dropout { p },
                            inputs: vec![x, mask_var],
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        return Some(out_var);
                    }
                    // Indexing
                    "embedding" | "embedding_lookup" => PrimalOp::Embedding,
                    // gather(tensor, dim, indices): the dim is baked into the
                    // op and only the two tensors are its operands. All three
                    // arguments used to become operands, so the lowering and
                    // the backward read the dim CONSTANT as the index tensor.
                    "gather" => {
                        let dim = (args.len() == 3)
                            .then(|| Self::extract_int_literal(&args[1].value))
                            .flatten();
                        let Some(dim) = dim else {
                            nsl_log::nsl_log!(WARN, "source-ad",
                                "[source-ad] gather() needs a literal dim; \
                                 falling back to tape-based AD for this grad block"
                            );
                            return None;
                        };
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result,
                            op: PrimalOp::Gather { dim },
                            inputs: vec![input_vars[0], input_vars[2]],
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        return Some(result);
                    }
                    // Conv2d: conv2d(input, weight, bias, stride_h, stride_w, pad_h, pad_w).
                    // Extract square stride/padding as compile-time constants and
                    // emit PrimalOp::Conv2d with only the tensor inputs
                    // [input, weight, bias]. Non-constant or non-square stride/
                    // padding is not representable by the single-valued
                    // PrimalOp::Conv2d, so it returns None and falls back to tape AD
                    // (whose conv2d_backward handles the general case).
                    "conv2d" => {
                        if args.len() != 7 {
                            nsl_log::nsl_log!(INFO, "source-ad", 
                                "[source-ad] conv2d expected 7 args (input, weight, bias, \
                                 stride_h, stride_w, pad_h, pad_w), got {}",
                                args.len()
                            );
                            return None;
                        }
                        let as_const_int = |k: &ExprKind| -> Option<i64> {
                            match k {
                                ExprKind::IntLiteral(v) => Some(*v),
                                ExprKind::UnaryOp {
                                    op: AstUnaryOp::Neg,
                                    operand,
                                } => match &operand.kind {
                                    ExprKind::IntLiteral(v) => Some(-*v),
                                    _ => None,
                                },
                                _ => None,
                            }
                        };
                        let (sh, sw, ph, pw) = match (
                            as_const_int(&args[3].value.kind),
                            as_const_int(&args[4].value.kind),
                            as_const_int(&args[5].value.kind),
                            as_const_int(&args[6].value.kind),
                        ) {
                            (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
                            _ => return None,
                        };
                        if sh != sw || ph != pw || sh < 1 || ph < 0 {
                            return None;
                        }
                        let conv_inputs = vec![input_vars[0], input_vars[1], input_vars[2]];
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result,
                            op: PrimalOp::Conv2d {
                                stride: sh as usize,
                                padding: ph as usize,
                            },
                            inputs: conv_inputs,
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        return Some(result);
                    }
                    // Attention — emit as fused ScaledDotProductAttention.
                    // The backward is handled by FlashAttentionBackwardExtract
                    // which calls nsl_flash_attention_backward (CPU reference path).
                    //
                    // Previously this was decomposed into primitive ops (transpose,
                    // matmul, softmax, etc.) — see commit e8d5a76. That approach
                    // worked but prevented using the fused backward kernel.
                    "scaled_dot_product_attention" => {
                        if self.is_block()
                            && input_vars.get(4).is_some_and(|&flag| !self.is_constant(flag))
                        {
                            self.refuse(
                                "it calls scaled_dot_product_attention() with a causal flag \
                                 known only at run time"
                                    .to_string(),
                            );
                            return None;
                        }
                        // Causal flag: check whether input_vars[4] resolves to
                        // Constant(1.0) (the extracted form of BoolLiteral(true)).
                        // Default to causal=true to match the prior behavior
                        // when the arg is missing or non-literal.
                        let causal = input_vars.get(4).is_none_or(|&cv| {
                            self.list.ops.iter().any(|op| {
                                op.result == cv
                                    && matches!(op.op, PrimalOp::Constant(c) if c != 0.0)
                            }) || !self.list.ops.iter().any(|op| op.result == cv)
                        });
                        PrimalOp::ScaledDotProductAttention { causal }
                    }
                    // PCA Stage B: masked attention for packed sequences —
                    // DECOMPOSED into primitive ops (transpose/matmul/mul/
                    // add/softmax/matmul), the pre-#347 SDPA shape (commit
                    // e8d5a76). The fused op's FlashAttentionBackwardExtract
                    // backward only understands a `causal` flag; an additive
                    // mask through that kernel would silently produce wrong
                    // dQ/dK/dV. Decomposition gives every step its standard
                    // source-AD adjoint (the mask enters via Add, whose
                    // gradient reduces to the mask shape and is discarded for
                    // non-param masks) at decomposed-forward speed — masked
                    // flash kernels are the Stage C work.
                    "scaled_dot_product_attention_masked" => {
                        if input_vars.len() < 5 {
                            nsl_log::nsl_log!(WARN, "source-ad", 
                                "[source-ad] scaled_dot_product_attention_masked \
                                 requires 5 args (q, k, v, scale, mask)"
                            );
                            return None;
                        }
                        let q_var = input_vars[0];
                        let k_var = input_vars[1];
                        let v_var = input_vars[2];
                        let scale_var = input_vars[3];
                        let mask_var = input_vars[4];

                        // k_t = transpose(k, -2, -1) — the (MAX-1, MAX)
                        // sentinel means "last two dims" in wengert_lower.
                        let k_t = self.alloc_var();
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result: k_t,
                            op: PrimalOp::Transpose {
                                dim0: usize::MAX - 1,
                                dim1: usize::MAX,
                            },
                            inputs: vec![k_var],
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        // scores = q @ k_t
                        let scores = self.alloc_var();
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result: scores,
                            op: PrimalOp::Matmul,
                            inputs: vec![q_var, k_t],
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        // scaled = scores * scale
                        let scaled = self.alloc_var();
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result: scaled,
                            op: PrimalOp::Mul,
                            inputs: vec![scores, scale_var],
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        // masked = scaled + mask (additive; REPLACES causal —
                        // a packed block-diagonal mask already encodes
                        // within-doc causality)
                        let masked = self.alloc_var();
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result: masked,
                            op: PrimalOp::Add,
                            inputs: vec![scaled, mask_var],
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        // attn = softmax(masked, -1)
                        let attn = self.alloc_var();
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result: attn,
                            op: PrimalOp::Softmax { dim: -1 },
                            inputs: vec![masked],
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        // out = attn @ v — allocate the result var and return
                        // it directly (the shared tail below would wrap the
                        // WHOLE call in one more op otherwise).
                        let out = self.alloc_var();
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result: out,
                            op: PrimalOp::Matmul,
                            inputs: vec![attn, v_var],
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        return Some(out);
                    }
                    // PCA Stage C: PACKED attention — a single fused op
                    // (unlike the masked builtin above, which decomposes).
                    // The lowering dispatches to the fused segment-masked
                    // flash kernel on GPU and falls back to the decomposed
                    // additive-mask chain at RUNTIME (CPU tensors, unmatched
                    // head_dim, launch failure). Backward is the `_segmask`
                    // FlashAttentionBackwardExtractPacked family. See the
                    // PrimalOp doc for the mask ≡ causal-within-segment
                    // contract.
                    "scaled_dot_product_attention_packed" => {
                        if input_vars.len() < 5 {
                            nsl_log::nsl_log!(WARN, "source-ad", 
                                "[source-ad] scaled_dot_product_attention_packed \
                                 requires 5 args (q, k, v, scale, segment_ids)"
                            );
                            return None;
                        }
                        PrimalOp::ScaledDotProductAttentionPacked
                    }
                    // Transpose (default: swap last two dims)
                    "transpose" => {
                        let dim_args = args.get(1..).unwrap_or(&[]);
                        let (dim0, dim1) = Self::extract_transpose_dims(dim_args).unwrap_or((0, 1));
                        PrimalOp::Transpose { dim0, dim1 }
                    }
                    // Shape ops (non-differentiable passthrough for AD)
                    "reshape" | "contiguous" | "expand" | "squeeze" | "unsqueeze" => {
                        PrimalOp::Passthrough(func_name.clone())
                    }
                    // Trigonometric (for RoPE)
                    "tensor_cos" | "cos" => PrimalOp::Passthrough("cos".into()),
                    "tensor_sin" | "sin" => PrimalOp::Passthrough("sin".into()),
                    "rotate_half" => PrimalOp::Passthrough("rotate_half".into()),
                    "rope" => {
                        // rope's adjoint differentiates x only: its tables are
                        // the model's position constants (ad_rules.rs). A
                        // table computed from a trainable parameter needs a
                        // gradient too; tape AD gets one (the runtime records
                        // the decomposition), here it would be dropped
                        // without a word. Refuse instead.
                        if let Some(p) = input_vars.iter().skip(1).take(2).find_map(|&t| self.trainable_param_behind(t)) {
                            self.pending_refusal = Some(format!(
                                "rope(x, cos, sin): a position table is computed from the \
                                 trainable parameter `{p}`, but rope's adjoint differentiates x \
                                 only (the tables are position constants), so source AD would \
                                 drop that parameter's gradient. Make the table a `_`-prefixed \
                                 (non-trainable) field or compute it from constants, or train \
                                 without source AD (tape AD differentiates the tables)."
                            ));
                            return None;
                        }
                        PrimalOp::Passthrough("rope".into())
                    }
                    // Tensor construction (non-differentiable). An f64-annotated
                    // creation (C5 step 3) never gets here: `extract_expr`
                    // refuses every f64-typed expression.
                    "arange" | "zeros" | "ones" | "full" | "randn" | "zeros_like" | "ones_like" => {
                        PrimalOp::Passthrough(func_name.clone())
                    }
                    // Concatenation
                    // tensor_cat([a, b, ..], dim): the operands are the list
                    // literal's ELEMENTS, so each gets its own slice of the
                    // gradient. With the list itself as the operand (as it
                    // was), no element got any gradient. A list held in a
                    // variable, or a non-literal dim, stays on the tape.
                    "tensor_cat" | "cat" => {
                        let dim = (args.len() == 2)
                            .then(|| Self::extract_int_literal(&args[1].value))
                            .flatten();
                        let parts = input_vars.first().and_then(|&list| {
                            let op = self.list.ops.iter().rev().find(|o| o.result == list)?;
                            matches!(&op.op, PrimalOp::Passthrough(n) if n == "list")
                                .then(|| op.inputs.clone())
                        });
                        let (Some(dim), Some(parts)) = (dim, parts) else {
                            nsl_log::nsl_log!(WARN, "source-ad",
                                "[source-ad] {}() needs a list literal and a literal dim; \
                                 falling back to tape-based AD for this grad block",
                                func_name
                            );
                            return None;
                        };
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result,
                            op: PrimalOp::Concat { dim },
                            inputs: parts,
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        return Some(result);
                    }
                    // Negative
                    "neg" => PrimalOp::Neg,
                    // Clamp
                    // The bounds are baked into the op; only literal bounds
                    // can be. Anything else stays on the tape rather than
                    // silently clamping to (-inf, inf).
                    "clamp" => {
                        let bound = |i: usize| {
                            args.get(i).and_then(|a| Self::extract_f64_literal(&a.value))
                        };
                        let (Some(min), Some(max)) = (bound(1), bound(2)) else {
                            nsl_log::nsl_log!(WARN, "source-ad",
                                "[source-ad] clamp bounds are not numeric literals; \
                                 falling back to tape-based AD for this grad block"
                            );
                            return None;
                        };
                        PrimalOp::Clamp { min, max }
                    }
                    // Scalar extraction (non-differentiable)
                    "int" | "float" => PrimalOp::Passthrough(func_name.clone()),
                    // WRGA B.3 fused LoRA forward FFI.
                    //
                    // Call shape: [x, W, A, B, FloatLit(scale), IntLit(kh)]
                    // Forward: y = x @ W + scale * (x @ A @ B).
                    "nsl_adapter_fused_lora_matmul" => {
                        if args.len() != 6 {
                            nsl_log::nsl_log!(INFO, "source-ad", 
                                "[source-ad] nsl_adapter_fused_lora_matmul expected 6 args, got {}",
                                args.len()
                            );
                            return None;
                        }
                        let scale = match &args[4].value.kind {
                            ExprKind::FloatLiteral(v) => *v as f32,
                            ExprKind::IntLiteral(v) => *v as f32,
                            ExprKind::UnaryOp { op: AstUnaryOp::Neg, operand } => match &operand.kind {
                                ExprKind::FloatLiteral(v) => -(*v) as f32,
                                ExprKind::IntLiteral(v) => -(*v) as f32,
                                _ => return None,
                            },
                            _ => return None,
                        };
                        let kernel_handle = match &args[5].value.kind {
                            ExprKind::IntLiteral(v) => *v,
                            ExprKind::UnaryOp { op: AstUnaryOp::Neg, operand } => match &operand.kind {
                                ExprKind::IntLiteral(v) => -*v,
                                _ => return None,
                            },
                            _ => return None,
                        };
                        let four_inputs = vec![
                            input_vars[0], input_vars[1], input_vars[2], input_vars[3],
                        ];
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result,
                            op: PrimalOp::FusedLoraMatmul { scale, kernel_handle },
                            inputs: four_inputs,
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        return Some(result);
                    }
                    // WRGA B.3 fused IA³ forward FFI.
                    //
                    // Call shape: [x, W, gamma, IntLit(kh)]
                    // Forward: y = (x @ W) * gamma (gamma broadcasts over out dim).
                    "nsl_adapter_fused_ia3_matmul" => {
                        if args.len() != 4 {
                            nsl_log::nsl_log!(INFO, "source-ad", 
                                "[source-ad] nsl_adapter_fused_ia3_matmul expected 4 args, got {}",
                                args.len()
                            );
                            return None;
                        }
                        let kernel_handle = match &args[3].value.kind {
                            ExprKind::IntLiteral(v) => *v,
                            ExprKind::UnaryOp { op: AstUnaryOp::Neg, operand } => match &operand.kind {
                                ExprKind::IntLiteral(v) => -*v,
                                _ => return None,
                            },
                            _ => return None,
                        };
                        let three_inputs = vec![input_vars[0], input_vars[1], input_vars[2]];
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result,
                            op: PrimalOp::FusedIa3Matmul { kernel_handle },
                            inputs: three_inputs,
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        return Some(result);
                    }
                    // WRGA B.3.2 Option 3: fused GatedLoRA forward FFI.
                    //
                    // Call shape (see wrga_adapter_rewrite::synthesize_gatedlora_fused_call):
                    //   args = [x, W, A, B, FloatLit(scale), gate, IntLit(kh)]
                    //
                    // PrimalOp has 5 tensor inputs [x, W, A, B, gate];
                    // scale + kernel_handle carried on the variant.
                    "nsl_adapter_fused_gatedlora_matmul" => {
                        if args.len() != 7 {
                            nsl_log::nsl_log!(INFO, "source-ad", 
                                "[source-ad] nsl_adapter_fused_gatedlora_matmul expected 7 args, got {}",
                                args.len()
                            );
                            return None;
                        }
                        let scale = match &args[4].value.kind {
                            ExprKind::FloatLiteral(v) => *v as f32,
                            ExprKind::IntLiteral(v) => *v as f32,
                            ExprKind::UnaryOp { op: AstUnaryOp::Neg, operand } => match &operand.kind {
                                ExprKind::FloatLiteral(v) => -(*v) as f32,
                                ExprKind::IntLiteral(v) => -(*v) as f32,
                                _ => return None,
                            },
                            _ => return None,
                        };
                        let kernel_handle = match &args[6].value.kind {
                            ExprKind::IntLiteral(v) => *v,
                            ExprKind::UnaryOp { op: AstUnaryOp::Neg, operand } => match &operand.kind {
                                ExprKind::IntLiteral(v) => -*v,
                                _ => return None,
                            },
                            _ => return None,
                        };
                        let five_inputs = vec![
                            input_vars[0], input_vars[1], input_vars[2], input_vars[3], input_vars[5],
                        ];
                        self.push_op(WengertOp {
                            id: self.list.ops.len() as u32,
                            result,
                            op: PrimalOp::FusedGatedLoraMatmul { scale, kernel_handle },
                            inputs: five_inputs,
                            saved_for_backward: false,
                            checkpointed: false,
                        });
                        return Some(result);
                    }
                    // The teacher of a distill block runs in evaluation mode
                    // (see `frozen_inline_depth`). Outside it the training
                    // flag is run-time state this extraction cannot read.
                    "is_training" if self.frozen_inline_depth > 0 && args.is_empty() => {
                        PrimalOp::Constant(0.0)
                    }
                    _ => {
                        // A function of an imported module (the standard
                        // library included) that the table above has no entry
                        // for: inline its body, as for a function of this
                        // module.
                        if !self.synth_call_names.contains_key(&callee.id)
                            && let Some(body) = self.imported_fns.by_name.get(&func_name).cloned()
                        {
                            return self.inline_user_fn(
                                &func_name,
                                Some(body.module),
                                &body.def,
                                args,
                                &input_vars,
                            );
                        }
                        self.note_inline_decline(format!(
                            "it calls `{func_name}`, which source AD has no rule for"
                        ));
                        nsl_log::nsl_log!(WARN, "source-ad",
                            "[source-ad] warning: unrecognized FFI callee '{}': source AD has \
                             no rule for it, and it is not a function whose body can be \
                             inlined. This block falls back to tape-based AD.",
                            func_name
                        );
                        return None;
                    }
                };

                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: primal_op,
                    inputs: input_vars,
                    saved_for_backward: false,
                    checkpointed: false,
                });
                Some(result)
            }

            ExprKind::IntLiteral(v) => {
                let result = self.alloc_var();
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: PrimalOp::Constant(*v as f64),
                    inputs: vec![],
                    saved_for_backward: false,
                    checkpointed: false,
                });
                // Override type: integer literals are raw i64, not tensor pointers.
                // push_op defaults to Tensor (for adjoint seed constants), but
                // IntLiterals are used for subscript indices and shape dimensions.
                self.list.var_types.insert(result, WengertType::Integer);
                Some(result)
            }

            ExprKind::FloatLiteral(v) => {
                let result = self.alloc_var();
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: PrimalOp::Constant(*v),
                    inputs: vec![],
                    saved_for_backward: false,
                    checkpointed: false,
                });
                Some(result)
            }

            ExprKind::BoolLiteral(v) => {
                let result = self.alloc_var();
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: PrimalOp::Constant(if *v { 1.0 } else { 0.0 }),
                    inputs: vec![],
                    saved_for_backward: false,
                    checkpointed: false,
                });
                Some(result)
            }

            ExprKind::Paren(inner) => self.extract_expr(inner),

            // Subscript: list[index] — non-differentiable metadata access
            ExprKind::Subscript { object, index } => {
                // `t[i]` and `t[a:b]` of a tensor carry gradient, and there is
                // no adjoint rule for a copied range: the tape has one.
                if self
                    .type_map
                    .and_then(|types| types.get(&object.id))
                    .is_some_and(|ty| ty.is_tensor())
                {
                    return None;
                }
                // G6.1.2 — paper §3.2 closure: pre-register all nested
                // model contexts implied by this chain before recursing.
                // See `preregister_chain_contexts` for the rationale —
                // top-down extraction would otherwise compute
                // `is_model_param` before the recursive descent that
                // would register intermediate contexts, locking in the
                // wrong classification.
                // Not inside an inlined free function: there the object is a
                // value, and the pre-pass resolves names.
                if !self.in_function_frame() {
                    self.preregister_chain_contexts(expr);
                }

                let obj = self.extract_expr(object)?;
                if self.is_block() && !self.holds_int_list(obj) {
                    self.refuse(
                        "it indexes a value that is not a list of ints (a tuple, a list of \
                         tensors or a dict)"
                            .to_string(),
                    );
                    return None;
                }
                if let nsl_ast::expr::SubscriptKind::Index(idx_expr) = index.as_ref() {
                    let idx = self.extract_expr(idx_expr)?;
                    // Note: idx type is NOT overridden here — the subscript lowerer
                    // handles type conversion (extracts i64 from tensor/scalar).
                    let result = self.alloc_var();
                    self.push_op(WengertOp {
                        id: self.list.ops.len() as u32,
                        result,
                        op: PrimalOp::Passthrough("subscript".into()),
                        inputs: vec![obj, idx],
                        saved_for_backward: false,
                        checkpointed: false,
                    });
                    Some(result)
                } else {
                    None
                }
            }

            // List literal: [a, b, c] — non-differentiable
            ExprKind::ListLiteral(elements) => {
                let mut inputs = Vec::new();
                for elem in elements {
                    inputs.push(self.extract_expr(elem)?);
                }
                let result = self.alloc_var();
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: PrimalOp::Passthrough("list".into()),
                    inputs,
                    saved_for_backward: false,
                    checkpointed: false,
                });
                Some(result)
            }

            // Anything else we can't extract -> fallback
            _ => None,
        }
    }

    /// Extract an if/else statement into the Wengert list.
    ///
    /// Strategy: flatten branches into linear SSA by extracting both branches
    /// independently, then emitting `Select(cond, true_val, false_val)` ops
    /// for any variables that differ between branches.
    ///
    /// For `if cond { return x*x } else { return -x }`, this produces:
    ///   cond_var = Condition(Gt, x, 0)
    ///   true_val = Mul(x, x)        // from then-branch
    ///   false_val = Neg(x)           // from else-branch
    ///   result = Select(cond_var, true_val, false_val)
    ///
    /// # Speculative (Eager) Evaluation of Both Branches
    ///
    /// **Both branches are eagerly evaluated**: all ops from both the then-branch
    /// and the else-branch appear unconditionally in the Wengert list. Only the
    /// `Select` op at the end chooses which result to use based on the condition.
    ///
    /// This design is **intentional** for two reasons:
    /// 1. **SSA flattening**: the Wengert list is a linear DAG with no control flow;
    ///    both paths must be materialized so that reverse-mode AD can propagate
    ///    gradients through the chosen branch.
    /// 2. **AD correctness**: the `SelectTrue`/`SelectFalse` adjoint rules mask
    ///    gradient flow to the non-taken branch (multiplying by 0), which is the
    ///    correct sub-gradient for a piecewise-linear selection.
    ///
    /// **Known limitation — side effects and expensive computations**: Because both
    /// branches execute unconditionally, any side-effectful code (I/O, mutations,
    /// random sampling) inside a branch will run on *every* evaluation regardless of
    /// the condition. Similarly, expensive computations in the unused branch still
    /// pay their full cost. This is a deliberate trade-off for AD correctness; users
    /// with side-effectful branches should use the dynamic tape fallback (`@no_static`
    /// or constructs that prevent static extraction) instead.
    fn extract_if(
        &mut self,
        condition: &nsl_ast::expr::Expr,
        then_block: &nsl_ast::stmt::Block,
        elif_clauses: &[(nsl_ast::expr::Expr, nsl_ast::stmt::Block)],
        else_block: Option<&nsl_ast::stmt::Block>,
    ) -> bool {
        // In a compiled block only the branch that runs is in the graph: a
        // `Select` of both computes both, broadcasts their shapes together and
        // passes a NaN from the branch not taken into the gradient. None of
        // that reaches a choice between two numbers, which may be made at run
        // time.
        let mut choice_from = None;
        if self.is_block() {
            if let Some(taken) = self.static_value(condition) {
                if taken != 0.0 {
                    return self.extract_stmts(&then_block.stmts);
                }
                if let Some(((elif_condition, elif_block), rest)) = elif_clauses.split_first() {
                    return self.extract_if(elif_condition, elif_block, rest, else_block);
                }
                return else_block.is_none_or(|block| self.extract_stmts(&block.stmts));
            }
            if !elif_clauses.is_empty()
                || !only_binds_names(then_block)
                || !else_block.is_none_or(only_binds_names)
            {
                return self.refuse_run_time_branch();
            }
        }

        // Extract the condition expression
        let cond_var = match self.extract_expr(condition) {
            Some(v) => v,
            None => return false,
        };

        // Snapshot the current symbol -> var mapping before entering branches
        let snapshot = self.symbol_to_var.clone();
        let output_before = self.list.output;
        if self.is_block() {
            choice_from = Some(self.list.ops.len());
        }

        // --- Extract then-branch ---
        if !self.extract_stmts(&then_block.stmts) {
            return false;
        }
        let then_symbols = self.symbol_to_var.clone();
        let then_output = self.list.output;

        // Restore snapshot for else-branch extraction
        self.symbol_to_var = snapshot.clone();
        self.list.output = output_before;

        // --- Extract else-branch ---
        // Handle elif as nested if/else: `elif c2: B2 else: B3` becomes
        // `else: if c2: B2 else: B3` — we support at most simple else for now.
        // If there are elif clauses, desugar the first one as a nested if.
        if !elif_clauses.is_empty() {
            // Desugar: elif chain becomes nested if/else.
            // `elif c2: B2 elif c3: B3 else: B4` is treated as
            // `else: if c2: B2 elif c3: B3 else: B4`, recursively.
            let (elif_cond, elif_block) = &elif_clauses[0];
            let remaining_elifs = &elif_clauses[1..];
            // Pass the remaining elif clauses into the recursive call so the
            // entire chain is desugared, not just the first level.
            if !self.extract_if(elif_cond, elif_block, remaining_elifs, else_block) {
                return false;
            }
        } else if let Some(else_blk) = else_block
            && !self.extract_stmts(&else_blk.stmts)
        {
            return false;
        }
        // If no else block: variables retain their pre-branch values (identity)

        let else_symbols = self.symbol_to_var.clone();
        let else_output = self.list.output;

        if let Some(start) = choice_from {
            // A float literal carries no type; it is a number all the same.
            let constants: HashSet<VarId> = self
                .list
                .ops
                .iter()
                .filter(|op| matches!(op.op, PrimalOp::Constant(_)))
                .map(|op| op.result)
                .collect();
            let number = |var: &VarId| {
                constants.contains(var)
                    || matches!(
                        self.list.var_types.get(var),
                        Some(WengertType::Scalar | WengertType::Integer)
                    )
            };
            let changed = |sym: &nsl_ast::Symbol| {
                then_symbols.get(sym) != snapshot.get(sym) || else_symbols.get(sym) != snapshot.get(sym)
            };
            let numbers = self.list.ops[start..].iter().all(|op| number(&op.result))
                && then_symbols
                    .iter()
                    .chain(&else_symbols)
                    .filter(|(sym, _)| changed(sym))
                    .all(|(_, var)| number(var));
            if !numbers {
                return self.refuse_run_time_branch();
            }
        }

        // --- Merge branches with Select ops ---
        // Collect all symbols that exist in either branch
        let all_symbols: HashSet<nsl_ast::Symbol> = then_symbols
            .keys()
            .chain(else_symbols.keys())
            .copied()
            .collect();

        for sym in &all_symbols {
            let then_var = then_symbols.get(sym).copied();
            let else_var = else_symbols.get(sym).copied();
            let before_var = snapshot.get(sym).copied();

            let tv = then_var.or(before_var);
            let ev = else_var.or(before_var);

            if let (Some(t), Some(e)) = (tv, ev) {
                if t != e {
                    // Different values in each branch — emit Select
                    let result = self.alloc_var();
                    self.push_op(WengertOp {
                        id: self.list.ops.len() as u32,
                        result,
                        op: PrimalOp::Select,
                        inputs: vec![cond_var, t, e],
                        saved_for_backward: false,
                        checkpointed: false,
                    });
                    self.symbol_to_var.insert(*sym, result);
                    // Propagate variable name
                    if let Some(name) = self
                        .list
                        .var_names
                        .get(&t)
                        .cloned()
                        .or_else(|| self.list.var_names.get(&e).cloned())
                    {
                        self.list.var_names.insert(result, name);
                    }
                } else {
                    // Same value in both branches — no Select needed
                    self.symbol_to_var.insert(*sym, t);
                }
            }
        }

        // Handle output (return value) merging
        if then_output != output_before || else_output != output_before {
            let t_out = if then_output != output_before {
                then_output
            } else {
                output_before
            };
            let e_out = if else_output != output_before {
                else_output
            } else {
                output_before
            };
            if t_out != e_out {
                let result = self.alloc_var();
                self.push_op(WengertOp {
                    id: self.list.ops.len() as u32,
                    result,
                    op: PrimalOp::Select,
                    inputs: vec![cond_var, t_out, e_out],
                    saved_for_backward: false,
                    checkpointed: false,
                });
                self.list.output = result;
            } else {
                self.list.output = t_out;
            }
        }

        true
    }

    /// Try to unroll a for-loop over a model's FixedArray field.
    ///
    /// Handles patterns like `for block in self.blocks: x = block.forward(x, training)`
    /// by resolving the iterable to a model field with a known array type (e.g.,
    /// `[TransformerBlock; 8]`), then expanding the loop body N times with the loop
    /// variable bound to each element's context prefix (e.g., "m.blocks.0", "m.blocks.1", ...).
    fn try_unroll_for(
        &mut self,
        pattern: &nsl_ast::pattern::Pattern,
        iterable: &nsl_ast::expr::Expr,
        body: &nsl_ast::stmt::Block,
    ) -> bool {
        // 1. Get the loop variable symbol
        let loop_var_sym = match &pattern.kind {
            nsl_ast::pattern::PatternKind::Ident(sym) => *sym,
            _ => {
                self.is_static = false;
                return false;
            }
        };

        // The loop variable is left in scope by the tape.
        if !self.may_bind(loop_var_sym, false) {
            return false;
        }

        // 2. Resolve the iterable to get the context prefix and field name.
        // The iterable is `self.blocks` (MemberAccess { SelfRef, "blocks" })
        // or `m.blocks` (MemberAccess { Ident(m), "blocks" }).
        let (context_prefix, field_name) = match &iterable.kind {
            ExprKind::MemberAccess { object, member } => {
                let ctx = match &object.kind {
                    ExprKind::SelfRef => self.self_context.clone(),
                    ExprKind::Ident(sym) => self.model_prefix(*sym),
                    _ => None,
                };
                let fname = self.interner.resolve(member.0).unwrap_or("?").to_string();
                match ctx {
                    Some(c) => (c, fname),
                    None => {
                        self.is_static = false;
                        return false;
                    }
                }
            }
            _ => {
                self.is_static = false;
                return false;
            }
        };

        // 3. Look up the model type for this context, then the field type
        let model_type = self.context_to_model_type.get(&context_prefix).cloned();
        let field_info = model_type
            .as_ref()
            .and_then(|mt| self.model_field_types.get(mt))
            .and_then(|fields| fields.get(&field_name))
            .cloned();

        // Parse field type — look for "[ModelType;N]" pattern
        let (element_type, size) = match field_info {
            Some(ref ft) if ft.starts_with('[') && ft.contains(';') => {
                // Parse "[TransformerBlock;8]"
                let inner = ft.trim_start_matches('[').trim_end_matches(']');
                let parts: Vec<&str> = inner.split(';').collect();
                if parts.len() == 2 {
                    let elem = parts[0].trim().to_string();
                    let n = parts[1].trim().parse::<usize>().unwrap_or(0);
                    // The elements of a `[Tensor; N]` are tensors, not models:
                    // there is nothing to unroll into, so the tape takes it.
                    if n > 0 && !matches!(elem.as_str(), "Tensor" | "Param" | "Buffer") {
                        (elem, n)
                    } else {
                        self.is_static = false;
                        return false;
                    }
                } else {
                    self.is_static = false;
                    return false;
                }
            }
            _ => {
                self.is_static = false;
                return false;
            }
        };

        // 4. Unroll: for i in 0..size, expand loop body with adjusted context
        // The loop variable may have the name of a model of the enclosing
        // scope, which the code after the loop means again.
        let shadowed_prefix = self.symbol_name_overrides.get(&loop_var_sym).cloned();
        let shadowed_type = self.model_instance_types.get(&loop_var_sym).cloned();
        for i in 0..size {
            let iter_prefix = format!("{}.{}.{}", context_prefix, field_name, i);

            // Register this iteration's context -> model type
            self.context_to_model_type
                .insert(iter_prefix.clone(), element_type.clone());

            // Map loop variable to this iteration's context
            self.symbol_name_overrides
                .insert(loop_var_sym, iter_prefix.clone());
            self.model_instance_types
                .insert(loop_var_sym, element_type.clone());

            // Save and set self_context for nested self.field resolution
            let saved_self = self.self_context.clone();

            // Extract loop body
            if !self.extract_stmts(&body.stmts) {
                self.self_context = saved_self;
                self.is_static = false;
                return false;
            }

            self.self_context = saved_self;
            if self.returned {
                break;
            }
        }

        match shadowed_prefix {
            Some(prefix) => self.symbol_name_overrides.insert(loop_var_sym, prefix),
            None => self.symbol_name_overrides.remove(&loop_var_sym),
        };
        match shadowed_type {
            Some(ty) => self.model_instance_types.insert(loop_var_sym, ty),
            None => self.model_instance_types.remove(&loop_var_sym),
        };
        true
    }

    /// Inline a model method call, given the model instance symbol and FnDef.
    /// Sets up self_context from the symbol name (or override), pre-extracts
    /// args in the caller's context, then inlines the method body.
    fn inline_method_call(
        &mut self,
        model_sym: nsl_ast::Symbol,
        fn_def: &nsl_ast::decl::FnDef,
        call_args: &[nsl_ast::expr::Arg],
        model_type: Option<&str>,
    ) -> Option<VarId> {
        // Pre-extract args in caller's context before switching to callee's
        let extracted = self.pre_extract_args(fn_def, call_args)?;
        let name = self
            .symbol_name_overrides
            .get(&model_sym)
            .cloned()
            .unwrap_or_else(|| {
                self.interner
                    .resolve(model_sym.0)
                    .unwrap_or("?")
                    .to_string()
            });
        let saved_self = self.self_context.clone();
        // A method called on the frozen model (or on anything reached
        // through it) is the teacher's forward; see `frozen_inline_depth`.
        let frozen = self.is_frozen_compound(&name);
        self.self_context = Some(name);
        if frozen {
            self.frozen_inline_depth += 1;
        }
        let result = self.inline_method_body(fn_def, extracted, model_type);
        if frozen {
            self.frozen_inline_depth -= 1;
        }
        self.self_context = saved_self;
        result
    }

    /// Inline a call to a free function: bind its parameters to the
    /// already-extracted arguments and extract its body into the current
    /// Wengert list, so the function is differentiated as part of the
    /// block that calls it.
    ///
    /// Returns `None` -- and the block falls back to the tape, with the
    /// reason logged -- for what cannot be inlined: a recursive function, a
    /// variadic one, a call whose named arguments are out of position, a
    /// missing argument with no default, or a body with something the
    /// extraction does not handle.
    fn inline_user_fn(
        &mut self,
        name: &str,
        module: Option<String>,
        fn_def: &nsl_ast::decl::FnDef,
        call_args: &[nsl_ast::expr::Arg],
        arg_vars: &[VarId],
    ) -> Option<VarId> {
        /// Nesting bound: far above any hand-written call chain, and a
        /// guard against mutual recursion the name check cannot see.
        const MAX_INLINE_DEPTH: usize = 64;
        /// `list.output` while a body that has not yet returned is being
        /// extracted. No real variable has this id.
        const NO_RETURN: VarId = VarId::MAX;

        let decline = |why: &str| {
            nsl_log::nsl_log!(WARN, "source-ad",
                "[source-ad] warning: function '{}' cannot be inlined for compile-time \
                 differentiation ({}); this block falls back to tape-based AD.",
                name, why
            );
        };
        let recursive = self.inline_frames.iter().any(|frame| {
            matches!(frame, InlineFrame::Function { name: n, module: m } if n == name && *m == module)
        });
        if recursive {
            decline("it is recursive");
            return None;
        }
        if self.inline_frames.len() >= MAX_INLINE_DEPTH {
            decline("the call chain is too deep");
            return None;
        }
        if fn_def.params.iter().any(|p| p.is_variadic) {
            decline("it has a variadic parameter");
            return None;
        }
        if call_args.len() > fn_def.params.len() || call_args.len() != arg_vars.len() {
            decline("the call passes more arguments than it declares");
            return None;
        }
        if let Err(why) =
            body_is_extractable(&fn_def.body.stmts, &function_own_names(fn_def), self.interner)
        {
            decline(&why);
            return None;
        }
        // The if/else merge handles a `return` in both arms of a final
        // if/else; a return anywhere else (an early return followed by more
        // code) would be overwritten by the later one.
        if !returns_only_in_tail_position(&fn_def.body.stmts) {
            decline("it returns from somewhere other than the end of its body");
            return None;
        }
        // Arguments bind by position; a name must agree with the position
        // it sits in (the checker refuses anything else where it can see
        // the declaration).
        if call_args
            .iter()
            .zip(&fn_def.params)
            .any(|(a, p)| a.name.is_some_and(|n| n != p.name))
        {
            decline("a named argument is not in its parameter's position");
            return None;
        }
        // A model passed in would have to be found again through the
        // parameter by name, which is how a parameter called `m` used to
        // bind to the block's model `m` whatever the caller passed. Inside
        // the inlined body every name is a value; a model argument is left
        // to the tape.
        if let Some(i) = call_args.iter().position(|a| self.expr_denotes_model(&a.value)) {
            decline(&format!("argument {} is a model instance", i + 1));
            return None;
        }

        // The callee sees its own parameters and locals and nothing else: a
        // function body cannot name the caller's variables (the checker
        // refuses a free name there), and none of them may leak in by
        // accident. `self` means nothing in a free function.
        let saved_symbols = std::mem::take(&mut self.symbol_to_var);
        let saved_self = self.self_context.take();
        let saved_output = self.list.output;
        let saved_decline = self.inline_decline.take();
        let saved_returned = std::mem::replace(&mut self.returned, false);
        // `frozen_inline_depth` is deliberately left alone: a helper called
        // from inside the teacher's forward is still the teacher's forward.
        self.inline_frames.push(InlineFrame::Function { name: name.to_string(), module });

        let mut ok = true;
        for (i, param) in fn_def.params.iter().enumerate() {
            let var = match (arg_vars.get(i), &param.default) {
                (Some(&v), _) => Some(v),
                (None, Some(default)) => self.extract_expr(default),
                (None, None) => None,
            };
            let Some(var) = var else {
                ok = false;
                break;
            };
            self.symbol_to_var.insert(param.name, var);
            // Name the value after the parameter only if it has no name: an
            // argument that is a model parameter is found again BY its name
            // (`m.w`), and renaming it would register it a second time.
            let pname = self.interner.resolve(param.name.0).unwrap_or("?").to_string();
            self.list.var_names.entry(var).or_insert(pname);
        }

        if ok {
            self.list.output = NO_RETURN;
            ok = self.extract_stmts(&fn_def.body.stmts);
        }
        let result = self.list.output;
        let why = self.inline_decline.take();

        self.inline_frames.pop();
        self.symbol_to_var = saved_symbols;
        self.self_context = saved_self;
        self.list.output = saved_output;
        self.inline_decline = saved_decline;
        self.returned = saved_returned;

        if !ok {
            decline(why.as_deref().unwrap_or(
                "its body or a default argument has an expression source AD does not extract",
            ));
            return None;
        }
        if result == NO_RETURN {
            decline("it does not return a value on every path");
            return None;
        }
        self.inlined_user_fns.insert(name.to_string());
        Some(result)
    }

    /// Inline a model method call's body into the current Wengert list.
    /// Assumes `self.self_context` is already set to the correct prefix.
    ///
    /// Binds call arguments to the method's parameter names (skipping `self`),
    /// then extracts the method body statements. The return value of the method
    /// becomes the result of this expression.
    /// Pre-extract call arguments in the current (caller's) context.
    /// Returns (param_symbol, param_name, VarId) triples for binding.
    fn pre_extract_args(
        &mut self,
        fn_def: &nsl_ast::decl::FnDef,
        call_args: &[nsl_ast::expr::Arg],
    ) -> Option<Vec<(nsl_ast::Symbol, String, VarId)>> {
        let mut result = Vec::new();
        let mut arg_idx = 0;
        for param in &fn_def.params {
            let param_name = self
                .interner
                .resolve(param.name.0)
                .unwrap_or("?")
                .to_string();
            if param_name == "self" {
                continue;
            }
            if arg_idx < call_args.len() {
                let var = self.extract_expr(&call_args[arg_idx].value)?;
                result.push((param.name, param_name, var));
                arg_idx += 1;
            }
        }
        Some(result)
    }

    /// Inline a method body with pre-extracted argument bindings.
    fn inline_method_body(
        &mut self,
        fn_def: &nsl_ast::decl::FnDef,
        extracted_args: Vec<(nsl_ast::Symbol, String, VarId)>,
        model_type: Option<&str>,
    ) -> Option<VarId> {
        // The result of a `@no_grad` method is a constant, which the graph
        // has no way to say: the block is left to the tape, which stops
        // recording inside the method. (The frozen teacher of a distill
        // block is a constant already.)
        if self.frozen_inline_depth == 0 && self.no_grad_defs.contains(&fn_def.span) {
            nsl_log::nsl_log!(WARN, "source-ad",
                "[source-ad] warning: a `@no_grad` method cannot be inlined; this block falls \
                 back to tape-based AD."
            );
            return None;
        }
        // A call written in the method resolves in the module that declares
        // the model; names in it are resolved as the method's own.
        let module = model_type.and_then(|ty| self.imported_fns.model_modules.get(ty)).cloned();
        self.inline_frames.push(InlineFrame::Method { module });
        let result = self.inline_method_body_in_frame(fn_def, extracted_args, model_type);
        self.inline_frames.pop();
        result
    }

    fn inline_method_body_in_frame(
        &mut self,
        fn_def: &nsl_ast::decl::FnDef,
        extracted_args: Vec<(nsl_ast::Symbol, String, VarId)>,
        model_type: Option<&str>,
    ) -> Option<VarId> {
        // Inline callee locals in an isolated symbol scope so names like
        // `batch` inside a model method do not overwrite caller bindings such
        // as the train-step batch dict.
        let saved_symbols = self.symbol_to_var.clone();
        let saved_overrides = self.symbol_name_overrides.clone();
        let saved_returned = std::mem::replace(&mut self.returned, false);
        // A method sees its parameters, its locals and the module's consts,
        // and nothing of the caller's: a caller's `let K = 100.0` is not the
        // `K` the method means.
        if self.is_block() {
            self.symbol_to_var.clear();
            self.symbol_name_overrides.clear();
        }

        // Bind the pre-extracted argument VarIds to parameter symbols
        for (sym, name, var) in extracted_args {
            self.symbol_to_var.insert(sym, var);
            // A weight passed on is still found by its own name (`m.w`).
            if !self.list.var_names.get(&var).is_some_and(|known| known.contains('.')) {
                self.list.var_names.insert(var, name);
            }
        }

        // Save the output before extraction
        let saved_output = self.list.output;

        // Extract the method body
        let extracted = self.extract_stmts(&fn_def.body.stmts);
        self.symbol_name_overrides = saved_overrides;
        self.returned = saved_returned;
        if !extracted {
            self.symbol_to_var = saved_symbols;
            self.list.output = saved_output;
            return None;
        }

        // Cycle-10 §5.3 Task 6: if this method is registered as
        // `@checkpoint(policy=Full)` in the semantic-layer-published
        // policy map, stamp the just-extracted prologue ops and emit
        // a `PrologueRecompute` marker at the tape tail. No-op when
        // the policy map is empty (byte-identity preserved).
        let fn_name = self
            .interner
            .resolve(fn_def.name.0)
            .unwrap_or("?")
            .to_string();
        self.apply_checkpoint_policy(&fn_name);

        // Item 9 phase 2: this method's body is now part of the Wengert list,
        // where `PrimalOp::Matmul` lowers to an unconditional
        // `nsl_tensor_matmul`.  If it carried `@fp8_compute`, that decorator
        // has just been dropped on the floor — record it so the train/grad
        // lowering can refuse instead of emitting f32 under an FP8 banner.
        //
        // Recorded AFTER the body extracted successfully: a method whose
        // extraction bailed contributed no ops, so it neither degraded
        // silently nor deserves to fail the compile.
        if let Some(mt) = model_type {
            let key = format!("{mt}::{fn_name}");
            if self.fp8_compute_methods.contains(&key) {
                self.inlined_fp8_methods.insert(key);
            }
        }

        // The method's return value is the list output (set by Return stmt extraction)
        let result = self.list.output;

        // Restore caller scope now that the callee result has been captured.
        self.symbol_to_var = saved_symbols;
        self.list.output = saved_output;

        // If the method didn't set output (no return statement), check if a variable
        // was assigned that should be the result
        if result == saved_output {
            // No return found — method might use implicit return via last expression
            return None;
        }

        Some(result)
    }

    /// G6.1.2 — paper §3.2 closure: walk a MemberAccess/Subscript chain
    /// bottom-up and eagerly register all nested-model contexts implied
    /// by the chain into `context_to_model_type`.
    ///
    /// Called from `extract_expr` at the top of every `MemberAccess`
    /// and `Subscript` arm.  Without this pre-pass, the top-down
    /// extraction order causes the parent `is_model_param` check to
    /// run BEFORE the recursive descent that would register an
    /// intermediate context, locking in a wrong-classification frame
    /// at every chain depth.
    ///
    /// Registration uses `model_field_types` (populated by
    /// `compiler/collection.rs:411-728`), which contains ONLY non-
    /// built-in named field types (nested models + `[Model; N]`
    /// arrays) — Tensor / int / float / bool / str are excluded at
    /// collection.rs:507-510, so presence in the map is the
    /// discriminator for "this field is a nested model context, not a
    /// tensor Param".
    ///
    /// Indices must be static integer literals; dynamic indices skip
    /// registration so the static-AD path falls back safely (tape-AD
    /// handles dynamic indexing at runtime).
    fn preregister_chain_contexts(&mut self, expr: &nsl_ast::expr::Expr) {
        match &expr.kind {
            ExprKind::MemberAccess { object, member } => {
                // Descend first so deeper contexts are registered before
                // we compute this access's compound.
                self.preregister_chain_contexts(object);

                // If the object resolves to a prefix and the parent
                // model has this field as a SINGULAR nested model,
                // register `{prefix}.{field} -> field_type`.  Skip
                // array fields here — those are handled per-index by
                // the Subscript arm below (registering a bare-array
                // compound would mis-shape the context map).
                if let Some(obj_prefix) = self.resolve_member_access_prefix(object) {
                    let parent_model = self.context_to_model_type.get(&obj_prefix).cloned();
                    let field_name = self.interner.resolve(member.0).unwrap_or("?").to_string();
                    if let Some(parent) = parent_model
                        && let Some(field_ty) = self
                            .model_field_types
                            .get(&parent)
                            .and_then(|fields| fields.get(&field_name))
                            .cloned()
                        && !field_ty.starts_with('[')
                    {
                        let compound = format!("{}.{}", obj_prefix, field_name);
                        self.context_to_model_type
                            .entry(compound)
                            .or_insert(field_ty);
                    }
                }
            }
            ExprKind::Subscript { object, index } => {
                self.preregister_chain_contexts(object);

                // Static-index subscript on a `[Model; N]` field:
                // register the indexed compound -> element model type.
                if let nsl_ast::expr::SubscriptKind::Index(idx_expr) = index.as_ref()
                    && let ExprKind::IntLiteral(i) = &idx_expr.kind
                    && *i >= 0
                    && let Some(obj_prefix) = self.resolve_member_access_prefix(object)
                    && let Some((parent_pref, field_name)) =
                        obj_prefix.rsplit_once('.')
                {
                    let parent_model = self
                        .context_to_model_type
                        .get(parent_pref)
                        .cloned();
                    if let Some(field_ty) = parent_model
                        .as_ref()
                        .and_then(|pt| self.model_field_types.get(pt))
                        .and_then(|fields| fields.get(field_name))
                        .cloned()
                    {
                        // Same format coupling as the
                        // singular-Model arm above —
                        // recognises the
                        // `format!("[{};{}]", elem, n)`
                        // from
                        // `compiler/collection.rs::~481`.
                        // Any drift on either side breaks
                        // silently; keep these two
                        // recognizers in sync.
                        if field_ty.starts_with('[') && field_ty.contains(';') {
                            let inner = field_ty
                                .trim_start_matches('[')
                                .trim_end_matches(']');
                            if let Some(elem) = inner.split(';').next() {
                                let indexed_ctx = format!("{}.{}", obj_prefix, i);
                                self.context_to_model_type
                                    .entry(indexed_ctx)
                                    .or_insert_with(|| elem.trim().to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Resolve a nested MemberAccess chain to a compound prefix string.
    /// E.g., `self.attn` -> "m.blocks.0.attn", `block.ffn` -> "m.blocks.0.ffn"
    ///
    /// G6.1.2: also handles `Subscript` of array-of-models fields. For
    /// `self.blocks[0]` this yields `"m.blocks.0"` — matching the
    /// runtime tensor-path format that `enumerate_model_tensor_paths`
    /// (stmt.rs ~line 6396) emits.  Subscript indices must be static
    /// integer literals; dynamic indices return None so the AD path
    /// falls back safely (tape-AD handles dynamic indexing at runtime).
    ///
    /// This is intentionally a PURE STRING WALK with no side effects —
    /// eager registration of intermediate contexts happens in
    /// `preregister_chain_contexts`, called at the top of the
    /// `extract_expr` `MemberAccess` / `Subscript` arms.  Mixing
    /// registration into resolution would re-introduce the
    /// lazy-vs-eager asymmetry that regressed the prior partial fix
    /// attempt.
    fn resolve_member_access_prefix(&self, expr: &nsl_ast::expr::Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::MemberAccess { object, member } => {
                let obj_prefix = match &object.kind {
                    ExprKind::SelfRef => self.self_context.clone(),
                    ExprKind::Ident(sym) => self.model_prefix(*sym),
                    ExprKind::MemberAccess { .. } => self.resolve_member_access_prefix(object),
                    ExprKind::Subscript { .. } => self.resolve_member_access_prefix(object),
                    _ => None,
                };
                let field_name = self.interner.resolve(member.0).unwrap_or("?").to_string();
                obj_prefix.map(|p| format!("{}.{}", p, field_name))
            }
            // G6.1.2: array-of-models subscript. `self.blocks[0]` -> "m.blocks.0".
            ExprKind::Subscript { object, index } => {
                let obj_prefix = match &object.kind {
                    ExprKind::SelfRef => self.self_context.clone(),
                    ExprKind::Ident(sym) => self.model_prefix(*sym),
                    ExprKind::MemberAccess { .. } => self.resolve_member_access_prefix(object),
                    ExprKind::Subscript { .. } => self.resolve_member_access_prefix(object),
                    _ => None,
                }?;
                let nsl_ast::expr::SubscriptKind::Index(idx_expr) = index.as_ref() else {
                    return None;
                };
                let ExprKind::IntLiteral(i) = &idx_expr.kind else {
                    return None;
                };
                if *i < 0 {
                    return None;
                }
                Some(format!("{}.{}", obj_prefix, i))
            }
            _ => None,
        }
    }

    /// Finalize extraction. Returns the WengertList if the graph is static.
    ///
    /// Side-effect: drains `pending_fused_lce_prunes` and removes the
    /// dead `Transpose → Matmul → Add` chains the auto-substitution
    /// path queued during extraction (review Finding 1).  Conservative —
    /// each chain is only removed once verified to have no remaining
    /// consumers in the completed tape.
    pub fn finalize(mut self) -> Option<WengertList> {
        if !self.is_static || self.list.ops.is_empty() {
            return None;
        }
        // Review Finding 1: run all pending fused-LCE prunes against
        // the COMPLETED tape so the consumer-scan sees every op.
        if let Err(msg) = self.apply_pending_fused_lce_prunes() {
            // finalize() has no error channel — surface the diagnosis and
            // fail extraction (callers fall back to the tape/composite
            // path, which is correct, just slower).
            nsl_log::nsl_log!(INFO, "fused-lm-ce", "[fused-lm-ce] {msg}");
            return None;
        }
        Some(self.list)
    }

    /// Drain queued fused-LCE dead-chain prunes against the completed tape.
    ///
    /// The train-block codegen path borrows the tape via `wengert_list()`
    /// and never calls `finalize()`, so without an explicit drain the dead
    /// composite `Transpose → Matmul → Add` chain stays in the tape. That
    /// is NOT benign dead weight: `AdjointGenerator::generate` walks every
    /// op and `get_or_create_adjoint` fabricates ghost adjoints for the
    /// dead chain, and `accumulate_adjoint` then merges those ghosts into
    /// the SAME accumulation `Add`s as the live
    /// `FusedLinearCeBackwardExtract` results. The wengert lowerer skips
    /// any op with an unresolved (ghost) input, so the merged `Add`s — and
    /// with them EVERY parameter gradient downstream of the fused loss
    /// (lm_head W via the transpose chain, x via reshape → rmsnorm →
    /// embedding_backward) — silently vanish: the model "trains" on
    /// weight decay alone. Call this after `set_output` and BEFORE any
    /// consumer of `wengert_list()` (adjoint generation, WGGO, lowering).
    ///
    /// Returns the number of ops removed (0 when no fused substitution
    /// fired — the common non-decorated path).
    pub fn apply_pending_fused_lce_prunes(&mut self) -> Result<usize, String> {
        let prunes = std::mem::take(&mut self.pending_fused_lce_prunes);
        let mut removed = 0usize;
        for p in &prunes {
            if let Some(dims) = p.logits_dims.as_deref() {
                Self::fold_chain_shape_reads(&mut self.list, &p.m, dims);
            }
            match Self::prune_fused_lce_dead_chain(&mut self.list, &p.m) {
                Ok(n) => removed += n,
                // Item 4: a live logits consumer under an EXPLICIT decorator
                // stays fatal — the user named the kernel and is entitled to
                // learn that they did not get it. Under inference the compiler
                // volunteered, so it takes the substitution back rather than
                // failing a build that would have succeeded without the flag.
                Err(msg) if p.inferred => {
                    self.undo_fused_lce_substitution(p);
                    // `saturating_sub` rather than `-`: the counter was
                    // incremented by the emit that queued this prune, so it
                    // cannot be zero — but a release build wraps instead of
                    // panicking, and a wrapped counter would make the
                    // decorator's nothing-fused refusal read as "plenty
                    // fused" forever after.
                    self.fused_lce_substitutions =
                        self.fused_lce_substitutions.saturating_sub(1);
                    self.inferred_heads
                        .retain(|(v, _)| *v != p.fused_result_var);
                    // Keep the rejected diagnostic verbatim: it names the exact
                    // surviving op and its consumer, which is the only part a
                    // reader can act on.
                    self.inference_declines.push(msg);
                }
                Err(msg) => return Err(msg),
            }
        }
        Ok(removed)
    }

    /// Item 4: replace `logits.shape` with the shape the compiler proved.
    ///
    /// # Why this exists
    ///
    /// Every pretraining script in this repo flattens the logits like this:
    ///
    /// ```text
    ///   let ls = logits.shape
    ///   let flat_logits = logits.reshape([ls[0] * ls[1], ls[2]])
    /// ```
    ///
    /// That `.shape` is a live consumer of the `[B, S, V]` logits, so the
    /// fusion cannot delete them and declines — on the house style, which
    /// would have left `--fuse-lm-head` firing only on programs that already
    /// hard-code their dims. The read is the ONLY thing keeping the tensor
    /// alive, and its answer is `[B, S, V]`: `B` and `S` from the DataLoader,
    /// `V` from the weight. So the compiler answers it directly and the
    /// tensor becomes dead.
    ///
    /// # Why `[B, S, V]` is the right answer and not a guess
    ///
    /// Only the pre-reshape members (the matmul result, and the add result on
    /// a head with a bias) are folded, and only when the matcher descended
    /// through a reshape — the same fact that sets `x_rank3` on the emitted
    /// op. A rank-2 `[B*S, V]` logits tensor makes `ls[2]` an out-of-bounds
    /// read, so any program written this way already required rank-3 logits
    /// to work at all.
    ///
    /// The reshape RESULTS are never folded: their shape is whatever the
    /// runtime list said, which the tape does not carry. A `.shape` read on a
    /// reshape result therefore still declines, as it should.
    ///
    /// # If the row count were wrong anyway
    ///
    /// The same constants also size `batch.labels.reshape([ls[0] * ls[1]])`,
    /// which fails loudly on an element-count mismatch, and
    /// `nsl_fused_lce_targets_i64_alloc` refuses when the label count
    /// disagrees with the pinned `rows`. A wrong fold is a hard runtime
    /// refusal, not a silent miscompile.
    fn fold_chain_shape_reads(list: &mut WengertList, m: &FusedLceMatch, dims: &[i64]) {
        let foldable: Vec<VarId> = [Some(m.matmul_result_var), m.add_result_var]
            .into_iter()
            .flatten()
            .collect();
        let name = crate::lm_head_inference::const_shape_name(dims);
        let mut folded: Vec<VarId> = Vec::new();
        for op in list.ops.iter_mut() {
            let is_shape_read =
                matches!(&op.op, PrimalOp::Passthrough(n) if n == "shape");
            if is_shape_read && op.inputs.iter().any(|i| foldable.contains(i)) {
                op.op = PrimalOp::Passthrough(name.clone());
                // Clearing the inputs is what actually kills the liveness —
                // rewriting the op kind alone would leave the chain member in
                // `op.inputs` and `is_dead` would still see a consumer.
                op.inputs.clear();
                folded.push(op.result);
            }
        }
        // `push_op` stamps `var_types` when an op is CREATED; this rewrite
        // happens afterwards, so the type has to be restamped by hand. Both
        // names map to `List`, so this is currently a no-op — but leaving the
        // stamp to a coincidence between two independent `match` arms is how
        // the next rename gets a `Tensor`-typed list handed to
        // `nsl_tensor_free`.
        let ty = type_for_op(&PrimalOp::Passthrough(name));
        for v in folded {
            list.var_types.insert(v, ty);
        }
    }

    /// Item 4: put a `FusedLinearCe` op back the way it was.
    ///
    /// Sound because the prune is deferred: the composite `Transpose → Matmul
    /// → Add [→ reshape]` ops are all still on the tape at this point (that is
    /// precisely what "still live" means), so restoring the loss op's kind and
    /// its two original operands restores the pre-substitution tape exactly.
    /// The op's *position* is unchanged, and `FusedLinearCe` and
    /// `CrossEntropyLoss` both produce a scalar, so no downstream index or
    /// type moves.
    fn undo_fused_lce_substitution(&mut self, p: &PendingFusedLcePrune) {
        if let Some(op) = self
            .list
            .ops
            .iter_mut()
            .find(|op| op.result == p.fused_result_var)
        {
            op.op = PrimalOp::CrossEntropyLoss;
            op.inputs = vec![p.logits_var, p.targets_var];
        }
        // `push_op` tagged the result with `type_for_op(FusedLinearCe)`; retag
        // so a downstream type query does not see the fused op's type on an op
        // that is no longer fused.
        let ty = type_for_op(&PrimalOp::CrossEntropyLoss);
        self.list.var_types.insert(p.fused_result_var, ty);
    }

    /// Get the symbol-to-VarId mapping for resolving primal vars to Cranelift Values.
    pub fn symbol_var_map(&self) -> &HashMap<nsl_ast::Symbol, VarId> {
        &self.symbol_to_var
    }

    /// Get the next available VarId (for AdjointGenerator::new start_var).
    pub fn next_var_id(&self) -> VarId {
        self.next_var
    }

    /// Access the extracted WengertList.
    pub fn wengert_list(&self) -> &WengertList {
        &self.list
    }

    /// Mutably access the extracted WengertList.
    /// Used by `wggo_prune::run()` to perform in-place IR rewrites before
    /// downstream passes (WRGA, source-AD adjoint generation) consume the list.
    pub fn wengert_list_mut(&mut self) -> &mut WengertList {
        &mut self.list
    }

    /// Set the output VarId of the extracted WengertList.
    /// This is needed when the step body uses `let loss = ...` (VarDecl) rather
    /// than `return loss`, since VarDecl extraction does not set list.output.
    pub fn set_output(&mut self, var: VarId) {
        self.list.output = var;
    }
}

#[cfg(test)]
mod tests {
    /// The q/k/v input gradients of one norm output `n` (5) as source AD emits them:
    /// v, k, q (reverse order), each `reduce_to_shape(Matmul(G, T(W)), n)`, accumulated
    /// with `Add(existing, value)`, k's and q's weight-gradient chains interleaved, then
    /// the norm backward reading the sum. Parameters 1, 2, 3 (Wv, Wk, Wq).
    fn qkv_dgrad_tape() -> Vec<crate::wengert::WengertOp> {
        use crate::wengert::{adjoint_op_id, PrimalOp, WengertOp};
        let t = PrimalOp::Transpose { dim0: usize::MAX - 1, dim1: usize::MAX };
        let r = || PrimalOp::Passthrough("reduce_to_shape".into());
        let rows: Vec<(u32, PrimalOp, Vec<u32>)> = vec![
            (200, t.clone(), vec![1]),
            (201, PrimalOp::Matmul, vec![10, 200]),
            (202, r(), vec![201, 5]),
            (220, t.clone(), vec![5]),
            (221, PrimalOp::Matmul, vec![220, 10]),
            (222, r(), vec![221, 1]),
            (203, t.clone(), vec![2]),
            (204, PrimalOp::Matmul, vec![11, 203]),
            (205, r(), vec![204, 5]),
            (206, PrimalOp::Add, vec![202, 205]),
            (223, t.clone(), vec![5]),
            (224, PrimalOp::Matmul, vec![223, 11]),
            (225, r(), vec![224, 2]),
            (207, t.clone(), vec![3]),
            (208, PrimalOp::Matmul, vec![12, 207]),
            (209, r(), vec![208, 5]),
            (210, PrimalOp::Add, vec![206, 209]),
            (226, t, vec![5]),
            (227, PrimalOp::Matmul, vec![226, 12]),
            (228, r(), vec![227, 3]),
            (
                211,
                PrimalOp::Passthrough("rmsnorm_dx_backward_add:var".into()),
                vec![210, 6, 7, 8, 9],
            ),
        ];
        rows.into_iter()
            .enumerate()
            .map(|(i, (result, op, inputs))| WengertOp {
                id: adjoint_op_id(i),
                result,
                op,
                inputs,
                saved_for_backward: false,
                checkpointed: false,
            })
            .collect()
    }

    fn qkv_params() -> std::collections::HashSet<u32> {
        [1, 2, 3].into_iter().collect()
    }

    #[test]
    fn dgrad_accumulation_folds_the_qkv_sum_in_its_order_and_leaves_weight_gradients() {
        use crate::wengert::PrimalOp;
        let mut ops = qkv_dgrad_tape();
        let needed: std::collections::HashSet<u32> = [222, 225, 228].into_iter().collect();
        assert_eq!(super::fuse_dgrad_accumulate(&mut ops, &needed, &qkv_params()), 2);
        let by = |v: u32| ops.iter().find(|o| o.result == v).unwrap_or_else(|| panic!("no {v}"));
        // v's GEMM and its reduce stay; k accumulates onto v; q onto the sum.
        assert!(matches!(by(201).op, PrimalOp::Matmul) && by(202).inputs == vec![201, 5]);
        assert!(matches!(&by(206).op, PrimalOp::Passthrough(n) if n == "matmul_acc"));
        assert_eq!(by(206).inputs, vec![11, 203, 202]);
        assert!(matches!(&by(210).op, PrimalOp::Passthrough(n) if n == "matmul_acc"));
        assert_eq!(by(210).inputs, vec![12, 207, 206]);
        for gone in [204, 205, 208, 209] {
            assert!(
                !ops.iter().any(|o| o.result == gone),
                "{gone} must be deleted"
            );
        }
        // The weight-gradient chains are untouched and still contiguous.
        for (t, m, r) in [(220, 221, 222), (223, 224, 225), (226, 227, 228)] {
            let i = ops.iter().position(|o| o.result == t).expect("transpose");
            assert_eq!((ops[i + 1].result, ops[i + 2].result), (m, r));
        }
        // Ids renumbered positionally in the adjoint space.
        for (i, o) in ops.iter().enumerate() {
            assert_eq!(o.id, crate::wengert::adjoint_op_id(i));
        }
    }

    #[test]
    fn dgrad_accumulation_refuses_what_it_cannot_prove() {
        use crate::wengert::PrimalOp;
        let none: std::collections::HashSet<u32> = Default::default();
        // W not a parameter: not a linear layer's input gradient.
        let mut ops = qkv_dgrad_tape();
        assert_eq!(
            super::fuse_dgrad_accumulate(&mut ops, &none, &Default::default()),
            0
        );
        // A term's GEMM output read elsewhere.
        let mut ops = qkv_dgrad_tape();
        ops.push(ops[0].clone());
        let last = ops.len() - 1;
        ops[last].result = 300;
        ops[last].op = PrimalOp::Mul;
        ops[last].inputs = vec![204, 208];
        crate::wengert::renumber_adjoint_ops(&mut ops);
        // k's and q's GEMM outputs are shared, so they stay; v's term folds onto k's
        // (the other operand order: one rounding of a commutative add, the same sum).
        assert_eq!(
            super::fuse_dgrad_accumulate(&mut ops, &none, &qkv_params()),
            1
        );
        let s1 = ops.iter().find(|o| o.result == 206).expect("the first sum");
        assert_eq!(s1.inputs, vec![10, 200, 205]);
        assert!(ops.iter().any(|o| o.result == 204) && ops.iter().any(|o| o.result == 208));
        // The sum itself needed (a parameter gradient), and a needed term.
        let mut ops = qkv_dgrad_tape();
        let needed: std::collections::HashSet<u32> = [206, 209].into_iter().collect();
        assert_eq!(
            super::fuse_dgrad_accumulate(&mut ops, &needed, &qkv_params()),
            0
        );
        // The accumulator not of the term's shape (another `like`).
        let mut ops = qkv_dgrad_tape();
        for o in ops.iter_mut().filter(|o| o.result == 202) {
            o.inputs = vec![201, 99];
        }
        // k's Add then has nothing proven; q's Add folds onto nothing either (206 unproven).
        assert_eq!(
            super::fuse_dgrad_accumulate(&mut ops, &none, &qkv_params()),
            0
        );
        // A sum of weight gradients (a parameter used twice) is never matched.
        let t = PrimalOp::Transpose {
            dim0: usize::MAX - 1,
            dim1: usize::MAX,
        };
        let r = PrimalOp::Passthrough("reduce_to_shape".into());
        let mk =
            |i: usize, result: u32, op: PrimalOp, inputs: Vec<u32>| crate::wengert::WengertOp {
                id: crate::wengert::adjoint_op_id(i),
                result,
                op,
                inputs,
                saved_for_backward: false,
                checkpointed: false,
            };
        let mut ops = vec![
            mk(0, 400, t.clone(), vec![40]),
            mk(1, 401, PrimalOp::Matmul, vec![400, 41]),
            mk(2, 402, r.clone(), vec![401, 1]),
            mk(3, 403, t, vec![42]),
            mk(4, 404, PrimalOp::Matmul, vec![403, 43]),
            mk(5, 405, r, vec![404, 1]),
            mk(6, 406, PrimalOp::Add, vec![402, 405]),
        ];
        assert_eq!(
            super::fuse_dgrad_accumulate(&mut ops, &none, &qkv_params()),
            0
        );
    }

    #[test]
    fn rmsnorm_residual_fold_fuses_both_operand_orders() {
        use crate::wengert::{adjoint_op_id, PrimalOp, WengertOp};
        // These fixtures are ADJOINT tapes — that is the whole point of the
        // rewriters under test — so they must carry adjoint-space ids. `id`
        // is the position within the adjoint; `adjoint_op_id` rebases it.
        let op = |id: u32, result: u32, op: PrimalOp, inputs: Vec<u32>| WengertOp {
            id: adjoint_op_id(id as usize),
            result,
            op,
            inputs,
            saved_for_backward: false,
            checkpointed: false,
        };
        for dx_first in [true, false] {
            // dxv = rmsnorm_dx_backward(dy=10, x=11, g=12); acc = Add(...)
            let add_inputs = if dx_first { vec![100, 20] } else { vec![20, 100] };
            let mut ops = vec![
                op(0, 100, PrimalOp::Passthrough("rmsnorm_dx_backward:42".into()), vec![10, 11, 12]),
                op(1, 101, PrimalOp::Add, add_inputs),
            ];
            let fused = super::fuse_rmsnorm_dx_residual(&mut ops, &Default::default());
            assert_eq!(fused, 1, "dx_first={dx_first}");
            assert_eq!(ops.len(), 1);
            assert!(matches!(
                &ops[0].op,
                PrimalOp::Passthrough(n) if n == "rmsnorm_dx_backward_add:42"
            ));
            assert_eq!(ops[0].inputs, vec![10, 11, 12, 20], "dx_first={dx_first}");
            assert_eq!(ops[0].result, 101, "the Add's result survives");
        }
    }

    #[test]
    fn rmsnorm_residual_fold_keeps_multi_reader_dx() {
        use crate::wengert::{adjoint_op_id, PrimalOp, WengertOp};
        // These fixtures are ADJOINT tapes — that is the whole point of the
        // rewriters under test — so they must carry adjoint-space ids. `id`
        // is the position within the adjoint; `adjoint_op_id` rebases it.
        let op = |id: u32, result: u32, op: PrimalOp, inputs: Vec<u32>| WengertOp {
            id: adjoint_op_id(id as usize),
            result,
            op,
            inputs,
            saved_for_backward: false,
            checkpointed: false,
        };
        let mut ops = vec![
            op(0, 100, PrimalOp::Passthrough("rmsnorm_dx_backward:42".into()), vec![10, 11, 12]),
            op(1, 101, PrimalOp::Add, vec![100, 20]),
            op(2, 102, PrimalOp::Mul, vec![100, 101]),
        ];
        let fused = super::fuse_rmsnorm_dx_residual(&mut ops, &Default::default());
        assert_eq!(fused, 0);
        assert_eq!(ops.len(), 3);
    }

    #[test]
    fn swiglu_peephole_fuses_single_reader_pair() {
        use crate::wengert::{adjoint_op_id, PrimalOp, WengertOp};
        // These fixtures are ADJOINT tapes — that is the whole point of the
        // rewriters under test — so they must carry adjoint-space ids. `id`
        // is the position within the adjoint; `adjoint_op_id` rebases it.
        let op = |id: u32, result: u32, op: PrimalOp, inputs: Vec<u32>| WengertOp {
            id: adjoint_op_id(id as usize),
            result,
            op,
            inputs,
            saved_for_backward: false,
            checkpointed: false,
        };
        // t = Mul(yb=10, u=11); dg = silu_backward(t, g=12)
        let mut ops = vec![
            op(0, 100, PrimalOp::Mul, vec![10, 11]),
            op(1, 101, PrimalOp::Passthrough("silu_backward".into()), vec![100, 12]),
        ];
        let fused = super::fuse_swiglu_gate_backward(&mut ops, &Default::default());
        assert_eq!(fused, 1);
        assert_eq!(ops.len(), 1);
        assert!(matches!(
            &ops[0].op,
            PrimalOp::Passthrough(n) if n == "swiglu_gate_backward"
        ));
        assert_eq!(ops[0].inputs, vec![10, 11, 12]);
        // Positional WITHIN the adjoint half: this is a backward-tape
        // rewriter, so index 0 is `ADJOINT_ID_BASE`, not 0. Pinning the raw
        // 0 here would pin the primal/adjoint id collision back into place.
        assert_eq!(
            ops[0].id,
            crate::wengert::adjoint_op_id(0),
            "ids renumbered positionally within the adjoint id space"
        );
    }

    #[test]
    fn swiglu_peephole_sees_through_reduce_to_shape() {
        use crate::wengert::{adjoint_op_id, PrimalOp, WengertOp};
        let op = |id: u32, result: u32, op: PrimalOp, inputs: Vec<u32>| WengertOp {
            id: adjoint_op_id(id as usize),
            result,
            op,
            inputs,
            saved_for_backward: false,
            checkpointed: false,
        };
        // What `MulElementwise` actually emits for `silu(g) * u`:
        // raw = Mul(yb=10, u=11); t = reduce_to_shape(raw, s=13);
        // dg = silu_backward(t, g=12). Both intermediates are dropped.
        let mut ops = vec![
            op(0, 100, PrimalOp::Mul, vec![10, 11]),
            op(1, 101, PrimalOp::Passthrough("reduce_to_shape".into()), vec![100, 13]),
            op(2, 102, PrimalOp::Passthrough("silu_backward".into()), vec![101, 12]),
        ];
        assert_eq!(super::fuse_swiglu_gate_backward(&mut ops, &Default::default()), 1);
        assert_eq!(ops.len(), 1);
        assert!(matches!(&ops[0].op, PrimalOp::Passthrough(n) if n == "swiglu_gate_backward"));
        assert_eq!(ops[0].inputs, vec![10, 11, 12]);
        assert_eq!(ops[0].result, 102);

        // The raw product read elsewhere, or the reduced value a needed
        // gradient: leave the chain alone.
        let chain = || {
            vec![
                op(0, 100, PrimalOp::Mul, vec![10, 11]),
                op(1, 101, PrimalOp::Passthrough("reduce_to_shape".into()), vec![100, 13]),
                op(2, 102, PrimalOp::Passthrough("silu_backward".into()), vec![101, 12]),
            ]
        };
        let mut shared = chain();
        shared.push(op(3, 103, PrimalOp::Add, vec![100, 102]));
        assert_eq!(super::fuse_swiglu_gate_backward(&mut shared, &Default::default()), 0);
        assert_eq!(shared.len(), 4);
        let mut needed_raw = chain();
        assert_eq!(super::fuse_swiglu_gate_backward(&mut needed_raw, &[100].into_iter().collect()), 0);
        let mut needed_reduced = chain();
        assert_eq!(super::fuse_swiglu_gate_backward(&mut needed_reduced, &[101].into_iter().collect()), 0);
        // A reduce over something other than a Mul is not a SwiGLU gate.
        let mut not_mul = chain();
        not_mul[0].op = PrimalOp::Add;
        assert_eq!(super::fuse_swiglu_gate_backward(&mut not_mul, &Default::default()), 0);
    }

    #[test]
    fn swiglu_peephole_keeps_multi_reader_product() {
        use crate::wengert::{adjoint_op_id, PrimalOp, WengertOp};
        // These fixtures are ADJOINT tapes — that is the whole point of the
        // rewriters under test — so they must carry adjoint-space ids. `id`
        // is the position within the adjoint; `adjoint_op_id` rebases it.
        let op = |id: u32, result: u32, op: PrimalOp, inputs: Vec<u32>| WengertOp {
            id: adjoint_op_id(id as usize),
            result,
            op,
            inputs,
            saved_for_backward: false,
            checkpointed: false,
        };
        // t read by silu_backward AND a later Add — must stay materialized.
        let mut ops = vec![
            op(0, 100, PrimalOp::Mul, vec![10, 11]),
            op(1, 101, PrimalOp::Passthrough("silu_backward".into()), vec![100, 12]),
            op(2, 102, PrimalOp::Add, vec![100, 101]),
        ];
        let fused = super::fuse_swiglu_gate_backward(&mut ops, &Default::default());
        assert_eq!(fused, 0);
        assert_eq!(ops.len(), 3);
        assert!(matches!(&ops[1].op, PrimalOp::Passthrough(n) if n == "silu_backward"));
    }

    /// A primal list of `ops` (primal-space ids = positions), every value a tensor.
    fn primal_list(ops: Vec<(u32, PrimalOp, Vec<u32>)>, output: u32) -> crate::wengert::WengertList {
        let ops: Vec<WengertOp> = ops
            .into_iter()
            .enumerate()
            .map(|(i, (result, op, inputs))| WengertOp {
                id: i as u32,
                result,
                op,
                inputs,
                saved_for_backward: false,
                checkpointed: false,
            })
            .collect();
        crate::wengert::WengertList {
            ops,
            output,
            var_names: Default::default(),
            var_types: Default::default(),
        }
    }

    #[test]
    fn swiglu_forward_fuses_the_silu_mul_pair_either_operand_order() {
        for silu_first in [true, false] {
            // g = Param, u = Param, s = silu(g), p = s*u (or u*s), out = p + p
            let mul_in = if silu_first { vec![12, 11] } else { vec![11, 12] };
            let mut list = primal_list(
                vec![
                    (10, PrimalOp::Param("g".into()), vec![]),
                    (11, PrimalOp::Param("u".into()), vec![]),
                    (12, PrimalOp::Silu, vec![10]),
                    (13, PrimalOp::Mul, mul_in),
                    (14, PrimalOp::Add, vec![13, 13]),
                ],
                14,
            );
            assert_eq!(super::fuse_swiglu_forward(&mut list, &Default::default()), 1);
            assert_eq!(list.ops.len(), 4, "the silu op is deleted");
            let f = &list.ops[2];
            assert!(matches!(&f.op, PrimalOp::Passthrough(n) if n == "swiglu"));
            assert_eq!(f.inputs, vec![10, 11], "inputs are [gate, up] whatever the multiply's order");
            assert_eq!((f.result, f.id), (13, 3), "the Mul's result and id survive");
            assert_eq!(list.ops[3].id, 4, "ids are not renumbered");
        }
    }

    #[test]
    fn swiglu_forward_keeps_a_silu_with_another_reader_or_a_kept_value() {
        let build = || {
            primal_list(
                vec![
                    (10, PrimalOp::Param("g".into()), vec![]),
                    (11, PrimalOp::Param("u".into()), vec![]),
                    (12, PrimalOp::Silu, vec![10]),
                    (13, PrimalOp::Mul, vec![12, 11]),
                    (14, PrimalOp::Add, vec![13, 12]),
                ],
                14,
            )
        };
        // `s` is read twice (the Mul and the Add).
        let mut list = build();
        assert_eq!(super::fuse_swiglu_forward(&mut list, &Default::default()), 0);
        assert_eq!(list.ops.len(), 5);
        // A single-reader silu the caller keeps (a grad target, a named local).
        let mut list = build();
        list.ops[4].inputs = vec![13, 13];
        let keep: HashSet<VarId> = [12].into_iter().collect();
        assert_eq!(super::fuse_swiglu_forward(&mut list, &keep), 0);
        // `silu(g) * silu(g)` is not SwiGLU.
        let mut list = build();
        list.ops[3].inputs = vec![12, 12];
        list.ops[4].inputs = vec![13, 13];
        assert_eq!(super::fuse_swiglu_forward(&mut list, &Default::default()), 0);
        // The silu is the list's output.
        let mut list = build();
        list.ops.truncate(3);
        list.output = 12;
        assert_eq!(super::fuse_swiglu_forward(&mut list, &Default::default()), 0);
    }

    /// The adjoint of a fused SwiGLU block before the CCR splice: `p` (138)
    /// is read for its shape by `p̄`'s reduce and for its value by the down
    /// projection's weight-gradient chain (503..505), which sits before the
    /// fused adjoints (516, 508).
    fn swiglu_block_adjoint(extra_reader: bool) -> (crate::wengert::WengertList, crate::wengert::WengertList) {
        let primal = primal_list(
            vec![
                (132, PrimalOp::Param("n".into()), vec![]),
                (134, PrimalOp::Matmul, vec![132, 133]),
                (137, PrimalOp::Matmul, vec![132, 136]),
                (138, PrimalOp::Passthrough("swiglu".into()), vec![134, 137]),
                (140, PrimalOp::Matmul, vec![138, 139]),
            ],
            140,
        );
        let pt = |n: &str| PrimalOp::Passthrough(n.into());
        let tr = PrimalOp::Transpose { dim0: 0, dim1: 1 };
        let mut ops = vec![
            (501, PrimalOp::Matmul, vec![497, 500]),
            (502, pt("reduce_to_shape"), vec![501, 138]),
            (503, tr, vec![138]),
            (504, PrimalOp::Matmul, vec![503, 497]),
            (505, pt("reduce_to_shape"), vec![504, 139]),
            (516, pt("swiglu_gate_backward"), vec![502, 137, 134]),
            (508, pt("swiglu_up_backward"), vec![502, 134]),
            (509, pt("reduce_to_shape"), vec![508, 137]),
        ];
        if extra_reader {
            ops.push((510, PrimalOp::Mul, vec![138, 509]));
        }
        let ops = ops
            .into_iter()
            .enumerate()
            .map(|(i, (result, op, inputs))| WengertOp {
                id: crate::wengert::adjoint_op_id(i),
                result,
                op,
                inputs,
                saved_for_backward: false,
                checkpointed: false,
            })
            .collect();
        let adjoint = crate::wengert::WengertList {
            ops,
            output: 0,
            var_names: Default::default(),
            var_types: Default::default(),
        };
        (primal, adjoint)
    }

    #[test]
    fn swiglu_recompute_moves_the_down_wgrad_after_the_backwards_own_value() {
        let (primal, mut adjoint) = swiglu_block_adjoint(false);
        let recompute: HashSet<VarId> = [138].into_iter().collect();
        let mut fresh = 1000;
        assert_eq!(super::fuse_swiglu_recompute_into_backward(&mut adjoint, &primal, &recompute, &mut fresh), 1);
        assert_eq!(fresh, 1001);
        let order: Vec<u32> = adjoint.ops.iter().map(|o| o.result).collect();
        assert_eq!(order, vec![501, 502, 516, 508, 1000, 503, 504, 505, 509]);
        let h = &adjoint.ops[4];
        assert!(matches!(&h.op, PrimalOp::Passthrough(n) if n == "swiglu"));
        assert_eq!(h.inputs, vec![134, 137]);
        assert_eq!(adjoint.ops[5].inputs, vec![1000], "the chain reads the backward's value");
        // `p` is now read for its shape only.
        let readers: Vec<u32> = adjoint.ops.iter().filter(|o| o.inputs.contains(&138)).map(|o| o.result).collect();
        assert_eq!(readers, vec![502]);
        // Positional adjoint ids.
        for (i, o) in adjoint.ops.iter().enumerate() {
            assert_eq!(o.id, crate::wengert::adjoint_op_id(i));
        }
    }

    #[test]
    fn swiglu_recompute_is_left_alone_unless_ccr_recomputes_p_and_the_chain_is_its_only_value_read() {
        let mut fresh = 1000;
        // Not recomputed (saved): reading it costs nothing.
        let (primal, mut adjoint) = swiglu_block_adjoint(false);
        assert_eq!(super::fuse_swiglu_recompute_into_backward(&mut adjoint, &primal, &HashSet::new(), &mut fresh), 0);
        // Another value reader of `p`: it would still have to be recomputed.
        let (primal, mut adjoint) = swiglu_block_adjoint(true);
        let recompute: HashSet<VarId> = [138].into_iter().collect();
        assert_eq!(super::fuse_swiglu_recompute_into_backward(&mut adjoint, &primal, &recompute, &mut fresh), 0);
        assert_eq!(adjoint.ops.len(), 9);
        assert_eq!(fresh, 1000);
    }

    /// The fused op's adjoint: the gate op the peephole emits for the
    /// unfused graph, then the up adjoint reduced to `u`'s shape.
    #[test]
    fn swiglu_forward_adjoint_is_the_gate_op_then_the_reduced_up_op() {
        let mut list = primal_list(
            vec![
                (10, PrimalOp::Param("g".into()), vec![]),
                (11, PrimalOp::Param("u".into()), vec![]),
                (12, PrimalOp::Silu, vec![10]),
                (13, PrimalOp::Mul, vec![12, 11]),
                (14, PrimalOp::Sum { dim: None }, vec![13]),
            ],
            14,
        );
        assert_eq!(super::fuse_swiglu_forward(&mut list, &Default::default()), 1);
        let mut generator = AdjointGenerator::new(100);
        let adjoint = generator.generate(&list);
        let names: Vec<String> = adjoint
            .ops
            .iter()
            .filter_map(|o| match &o.op {
                PrimalOp::Passthrough(n) => Some(n.clone()),
                _ => None,
            })
            .collect();
        let at = |n: &str| names.iter().position(|x| x == n).unwrap_or_else(|| panic!("no {n} in {names:?}"));
        assert!(at("swiglu_gate_backward") < at("swiglu_up_backward"), "{names:?}");
        let gate = adjoint.ops.iter().find(|o| matches!(&o.op, PrimalOp::Passthrough(n) if n == "swiglu_gate_backward")).unwrap();
        let up = adjoint.ops.iter().find(|o| matches!(&o.op, PrimalOp::Passthrough(n) if n == "swiglu_up_backward")).unwrap();
        assert_eq!(gate.inputs[1..], [11, 10], "gate op reads (grad, up, gate)");
        assert_eq!(up.inputs[1], 10, "up op reads (grad, gate)");
        assert_eq!(gate.inputs[0], up.inputs[0], "both read the same upstream gradient");
        let reduce = adjoint
            .ops
            .iter()
            .find(|o| matches!(&o.op, PrimalOp::Passthrough(n) if n == "reduce_to_shape") && o.inputs[0] == up.result)
            .expect("the up adjoint is reduced to u's shape");
        assert_eq!(reduce.inputs[1], 11);
        assert_eq!(generator.adjoint_of(10), Some(gate.result));
        assert_eq!(generator.adjoint_of(11), Some(reduce.result));
    }

    use super::*;
    use crate::wengert::{PrimalOp, WengertList, WengertOp};

    fn make_op(id: OpId, result: VarId, op: PrimalOp, inputs: Vec<VarId>) -> WengertOp {
        WengertOp {
            id,
            result,
            op,
            inputs,
            saved_for_backward: false,
            checkpointed: false,
        }
    }

    #[test]
    fn test_adjoint_generator_simple_add() {
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Input("a".into()), vec![]),
                make_op(1, 1, PrimalOp::Input("b".into()), vec![]),
                make_op(2, 2, PrimalOp::Add, vec![0, 1]),
            ],
            output: 2,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };
        let mut generator = AdjointGenerator::new(10);
        let adjoint = generator.generate(&primal);
        assert!(!adjoint.ops.is_empty());
        assert!(generator.adjoint_of(0).is_some());
        assert!(generator.adjoint_of(1).is_some());
    }

    #[test]
    fn test_adjoint_generator_matmul() {
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("A".into()), vec![]),
                make_op(1, 1, PrimalOp::Input("B".into()), vec![]),
                make_op(2, 2, PrimalOp::Matmul, vec![0, 1]),
            ],
            output: 2,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };
        let mut generator = AdjointGenerator::new(10);
        let _adjoint = generator.generate(&primal);
        assert!(generator.adjoint_of(0).is_some());
        assert!(generator.adjoint_of(1).is_some());
    }

    /// CPDT Part II activation: directly tests `lower_adjoint_expr` against
    /// a single `MulElementwise` adjoint, independent of the full
    /// `AdjointGenerator::generate` flow. Catches a bug class that
    /// `mul_backward_emits_reduce_to_shape_per_arm` cannot — e.g. accidentally
    /// swapping `raw` and `target` inside the Mul lowering's emit_op call
    /// would still produce two ops and a `Passthrough("reduce_to_shape")`
    /// op, but with the wrong target VarId.
    #[test]
    fn lower_adjoint_expr_mul_elementwise_uses_target_as_shape_anchor() {
        let mut generator = AdjointGenerator::new(200);
        // grad=100, other=42, target=7 — chosen to be unambiguous in the
        // result inputs vector.
        let _ = generator.lower_adjoint_expr(AdjointExpr::MulElementwise(100, 42, 7));
        let ops = &generator.adjoint_ops;
        assert_eq!(
            ops.len(),
            2,
            "MulElementwise must lower to exactly 2 ops (Mul + reduce_to_shape), got {} (ops: {:?})",
            ops.len(),
            ops.iter().map(|o| &o.op).collect::<Vec<_>>(),
        );
        assert!(
            matches!(ops[0].op, PrimalOp::Mul),
            "op[0] must be PrimalOp::Mul, got {:?}",
            ops[0].op,
        );
        assert_eq!(
            ops[0].inputs,
            vec![100, 42],
            "Mul inputs must be (grad, other), got {:?}",
            ops[0].inputs,
        );
        let raw_var = ops[0].result;
        match &ops[1].op {
            PrimalOp::Passthrough(name) => assert_eq!(name, "reduce_to_shape"),
            other => panic!("op[1] must be Passthrough(\"reduce_to_shape\"), got {:?}", other),
        }
        assert_eq!(
            ops[1].inputs,
            vec![raw_var, 7],
            "reduce_to_shape inputs must be (raw_mul_result, target), got {:?}",
            ops[1].inputs,
        );
    }

    /// Conv2d gradients are now implemented in source AD (the deferral is
    /// closed). Each `Conv2dBackward` adjoint lowers to a `MaterializeConvOutputGrad`
    /// op (reifying `grad` to the conv output shape) feeding a
    /// `PrimalOp::Conv2dBackward` op carrying the same kind/stride/padding —
    /// which in turn calls the runtime `nsl_conv2d_{input,weight,bias}_backward`
    /// FFI, which wraps the `conv2d_backward` shared with the tape path.
    /// (Previously both arms refused loudly because the old transpose+matmul
    /// lowering was wrong for 4D convolution.)
    #[test]
    fn lower_adjoint_expr_conv_grads_emit_backward_ops() {
        use crate::wengert::ConvGradKind;
        for (kind, stride, padding) in [
            (ConvGradKind::Input, 1usize, 0usize),
            (ConvGradKind::Weight, 2, 1),
            (ConvGradKind::Bias, 1, 0),
        ] {
            let mut generator = AdjointGenerator::new(200);
            // grad=100, input=5, weight=6 — distinct for an unambiguous inputs check.
            let _ = generator.lower_adjoint_expr(AdjointExpr::Conv2dBackward(
                kind, 100, 5, 6, stride, padding,
            ));
            let ops = &generator.adjoint_ops;
            assert_eq!(
                ops.len(),
                2,
                "Conv2dBackward must lower to exactly 2 ops (materialize + backward), got {:?}",
                ops.iter().map(|o| &o.op).collect::<Vec<_>>(),
            );
            assert_eq!(
                ops[0].op,
                PrimalOp::MaterializeConvOutputGrad { stride, padding },
                "unexpected materialize op for kind {:?}",
                kind,
            );
            assert_eq!(
                ops[0].inputs,
                vec![100, 5, 6],
                "MaterializeConvOutputGrad inputs must be [grad, input, weight]",
            );
            let materialized = ops[0].result;
            assert_eq!(
                ops[1].op,
                PrimalOp::Conv2dBackward {
                    kind,
                    stride,
                    padding
                },
                "unexpected lowered op for kind {:?}",
                kind,
            );
            assert_eq!(
                ops[1].inputs,
                vec![materialized, 5, 6],
                "Conv2dBackward inputs must be [materialized_grad, input, weight]",
            );
        }
    }

    /// Regression for the hidden-allocation invariant: Conv2d's 2-3 sibling
    /// gradients (input/weight/bias) must share ONE `MaterializeConvOutputGrad`
    /// call for a given `grad` VarId, not one each. Before this memoization,
    /// a scalar sum-loss gradient (the common case — see
    /// `conv2d_source_ad_grad_e2e`) was reified — and allocated — up to 3x per
    /// conv2d node per backward step, a silent violation of the "no dynamic
    /// allocation on the backward hot path" invariant.
    #[test]
    fn conv2d_backward_siblings_share_one_materialize_call() {
        use crate::wengert::ConvGradKind;
        let mut generator = AdjointGenerator::new(200);
        // Same grad=100/input=5/weight=6 for all three sibling gradients,
        // as apply_ad_rule produces for one Conv2d node with a bias.
        let _ = generator.lower_adjoint_expr(AdjointExpr::Conv2dBackward(
            ConvGradKind::Input,
            100,
            5,
            6,
            1,
            0,
        ));
        let _ = generator.lower_adjoint_expr(AdjointExpr::Conv2dBackward(
            ConvGradKind::Weight,
            100,
            5,
            6,
            1,
            0,
        ));
        let _ = generator.lower_adjoint_expr(AdjointExpr::Conv2dBackward(
            ConvGradKind::Bias,
            100,
            5,
            6,
            1,
            0,
        ));

        let materialize_ops: Vec<_> = generator
            .adjoint_ops
            .iter()
            .filter(|op| matches!(op.op, PrimalOp::MaterializeConvOutputGrad { .. }))
            .collect();
        assert_eq!(
            materialize_ops.len(),
            1,
            "expected exactly 1 MaterializeConvOutputGrad shared by all 3 sibling \
             gradients, got {}: {:?}",
            materialize_ops.len(),
            materialize_ops,
        );
        let materialized = materialize_ops[0].result;

        let backward_ops: Vec<_> = generator
            .adjoint_ops
            .iter()
            .filter(|op| matches!(op.op, PrimalOp::Conv2dBackward { .. }))
            .collect();
        assert_eq!(backward_ops.len(), 3, "expected 3 Conv2dBackward ops (input/weight/bias)");
        for op in backward_ops {
            assert_eq!(
                op.inputs[0], materialized,
                "every sibling Conv2dBackward must consume the shared materialized grad, got {:?}",
                op,
            );
        }
    }

    /// Regression for the cache-collision hazard: the memoization key is the
    /// materialize op's FULL identity `(grad, input, weight, stride, padding)`,
    /// not `grad` alone. Two DIFFERENT-geometry `Conv2d` nodes that share one
    /// upstream `grad` VarId (as a broadcast scalar sum-loss seed does when it
    /// feeds two convs) must each reify their own correctly shaped grad — the
    /// conv output shape differs by node, so reusing node A's materialized
    /// tensor for node B would be a silent shape/gradient miscompile. Keyed on
    /// `grad` alone, node B would reuse node A's op; keyed on the full tuple,
    /// it does not.
    #[test]
    fn conv2d_backward_distinct_geometry_shared_grad_does_not_collide() {
        use crate::wengert::ConvGradKind;
        let mut generator = AdjointGenerator::new(300);
        // Node A: grad=100, input=5, weight=6. Node B: SAME grad=100, but
        // input=7, weight=8 (a differently shaped conv). Emit both siblings of
        // each node so the intra-node sharing path is also exercised.
        for kind in [ConvGradKind::Input, ConvGradKind::Weight] {
            let _ = generator.lower_adjoint_expr(AdjointExpr::Conv2dBackward(kind, 100, 5, 6, 1, 0));
        }
        for kind in [ConvGradKind::Input, ConvGradKind::Weight] {
            let _ = generator.lower_adjoint_expr(AdjointExpr::Conv2dBackward(kind, 100, 7, 8, 1, 0));
        }

        let materialize_ops: Vec<_> = generator
            .adjoint_ops
            .iter()
            .filter(|op| matches!(op.op, PrimalOp::MaterializeConvOutputGrad { .. }))
            .collect();
        assert_eq!(
            materialize_ops.len(),
            2,
            "two different-geometry conv nodes sharing grad=100 must each emit \
             their own MaterializeConvOutputGrad (no collision), got {}: {:?}",
            materialize_ops.len(),
            materialize_ops,
        );
        // The two materializations reify grad=100 against each node's own
        // input/weight — the inputs must differ, proving they are not aliased.
        assert_eq!(materialize_ops[0].inputs, vec![100, 5, 6]);
        assert_eq!(materialize_ops[1].inputs, vec![100, 7, 8]);
        let mat_a = materialize_ops[0].result;
        let mat_b = materialize_ops[1].result;
        assert_ne!(mat_a, mat_b, "materialized grads must be distinct VarIds");

        // Node A's Conv2dBackward ops consume mat_a; node B's consume mat_b.
        let bwd_inputs: Vec<u32> = generator
            .adjoint_ops
            .iter()
            .filter(|op| matches!(op.op, PrimalOp::Conv2dBackward { .. }))
            .map(|op| op.inputs[0])
            .collect();
        assert_eq!(
            bwd_inputs,
            vec![mat_a, mat_a, mat_b, mat_b],
            "each node's backward ops must consume that node's own materialized grad",
        );
    }

    /// The materialize key includes `stride`/`padding`, not just the tensor
    /// VarIds: two convs over the SAME `grad`/`input`/`weight` but with
    /// different stride (e.g. dilated vs plain) produce different output
    /// shapes, so they must not share a materialized grad either.
    #[test]
    fn conv2d_backward_materialize_key_includes_stride_padding() {
        use crate::wengert::ConvGradKind;
        let mut generator = AdjointGenerator::new(400);
        // Identical grad/input/weight VarIds; stride 1 vs 2.
        let _ = generator.lower_adjoint_expr(AdjointExpr::Conv2dBackward(
            ConvGradKind::Input,
            100,
            5,
            6,
            1,
            0,
        ));
        let _ = generator.lower_adjoint_expr(AdjointExpr::Conv2dBackward(
            ConvGradKind::Input,
            100,
            5,
            6,
            2,
            0,
        ));
        let materialize_ops: Vec<_> = generator
            .adjoint_ops
            .iter()
            .filter(|op| matches!(op.op, PrimalOp::MaterializeConvOutputGrad { .. }))
            .collect();
        assert_eq!(
            materialize_ops.len(),
            2,
            "differing stride must NOT collide in the materialize cache, got {}: {:?}",
            materialize_ops.len(),
            materialize_ops,
        );
    }

    /// CPDT Part II activation: the source-AD lowering of `Mul`'s backward
    /// must reduce each grad arm to the shape of the input whose adjoint it
    /// feeds, otherwise broadcast multiplies (e.g. `h[2,64] * scale[64]`)
    /// produce mismatched grad shapes and crash at
    /// `nsl_tensor_add_inplace`. This regression test confirms that BOTH
    /// arms of `Mul`'s backward emit a `reduce_to_shape` passthrough whose
    /// second input is the corresponding original primal input — the
    /// shape-anchor used by `nsl_tensor_reduce_to_shape` at runtime.
    #[test]
    fn mul_backward_emits_reduce_to_shape_per_arm() {
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Input("a".into()), vec![]),
                make_op(1, 1, PrimalOp::Input("b".into()), vec![]),
                make_op(2, 2, PrimalOp::Mul, vec![0, 1]),
            ],
            output: 2,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };
        let mut generator = AdjointGenerator::new(10);
        let adjoint = generator.generate(&primal);
        let reduce_ops: Vec<_> = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Passthrough(s) if s == "reduce_to_shape"))
            .collect();
        assert_eq!(
            reduce_ops.len(),
            2,
            "expected one reduce_to_shape per Mul backward arm, got {} (ops: {:?})",
            reduce_ops.len(),
            adjoint.ops.iter().map(|o| &o.op).collect::<Vec<_>>(),
        );
        // Targets are the original Mul inputs, in arm order: 0 then 1.
        let targets: Vec<VarId> = reduce_ops.iter().map(|op| op.inputs[1]).collect();
        assert_eq!(
            targets,
            vec![0, 1],
            "reduce_to_shape targets must match the primal inputs whose grads they shape",
        );
    }

    #[test]
    fn test_dead_gradient_elimination() {
        let ops = vec![
            make_op(0, 10, PrimalOp::Mul, vec![3, 4]),
            make_op(1, 11, PrimalOp::Add, vec![5, 6]),
            make_op(2, 12, PrimalOp::Neg, vec![7]),
            make_op(3, 3, PrimalOp::Add, vec![10, 8]),
            make_op(4, 13, PrimalOp::Mul, vec![9, 10]),
        ];
        let needed = HashSet::from([3_u32]);
        let pruned = eliminate_dead_gradients(&ops, &needed);
        assert!(pruned.len() < ops.len());
        assert!(pruned.iter().any(|op| op.result == 3));
    }

    #[test]
    fn test_dead_gradient_empty_needed() {
        let ops = vec![make_op(0, 10, PrimalOp::Add, vec![0, 1])];
        let pruned = eliminate_dead_gradients(&ops, &HashSet::new());
        assert!(pruned.is_empty());
    }

    /// Gap I.2+M regression: a `FusedCshaBackward` launch op and its
    /// seven `CshaFusedBackwardExtract` consumers form a coupled
    /// multi-result primitive. The launch's result VarId is never read
    /// directly (the extracts pull the real outputs from a side-channel
    /// cache), so the dead-gradient worklist walk would normally prune
    /// the launch.
    ///
    /// The Gap I.2+M fix lists the launch's result VarId as the FIRST
    /// input of every extract op, giving the worklist walk a data-
    /// dependency edge to reach back through. This test pins that
    /// behavior: marking any ONE extract output as needed must keep the
    /// launch op alive in the pruned output.
    #[test]
    fn gap_i2_launch_op_kept_alive_via_extract_dependency() {
        // Layout:
        //   op 0 → launch  (FusedCshaBackward, result = 100, inputs = [chain_key=1])
        //   op 1 → extract(0)  (result = 200, inputs = [launch_result=100, chain_key=1])
        //   op 2..7 → extract(1..6)  (results 201..206, same input shape)
        //   op 8 → Mul(200, 999) → result = 300  (consumer of the dq extract)
        //
        // `needed = {300}` — we need the consumer's adjoint. Dead-grad
        // elim must walk back: 300 → Mul → 200 → extract(0) → launch
        // → chain_key. Without the I.2+M fix, the extract's inputs
        // would be only [chain_key] and the launch would be pruned.
        let mut ops = vec![
            make_op(
                0,
                100,
                PrimalOp::FusedCshaBackward {
                    layer: "blocks.0".into(),
                },
                vec![1 /* chain_key */],
            ),
        ];
        for c in 0u8..=6u8 {
            ops.push(make_op(
                (c as u32) + 1,
                200 + c as VarId,
                PrimalOp::CshaFusedBackwardExtract { component: c },
                vec![100 /* launch_result */, 1 /* chain_key */],
            ));
        }
        // A downstream consumer of the dq extract (component 0).
        ops.push(make_op(8, 300, PrimalOp::Mul, vec![200, 999]));

        let needed = HashSet::from([300_u32]);
        let pruned = eliminate_dead_gradients(&ops, &needed);

        // Launch op MUST survive — it's now reachable via extract(0)'s
        // inputs[0].
        let launch_kept = pruned.iter().any(|o| {
            matches!(
                &o.op,
                PrimalOp::FusedCshaBackward { layer } if layer == "blocks.0"
            )
        });
        assert!(
            launch_kept,
            "I.2+M regression: FusedCshaBackward launch op must survive \
             dead-grad elimination when any extract's output is live; \
             pruned ops = {:?}",
            pruned.iter().map(|o| (o.result, &o.op)).collect::<Vec<_>>()
        );

        // The live extract (component 0) must also be kept.
        let extract0_kept = pruned.iter().any(|o| {
            matches!(
                &o.op,
                PrimalOp::CshaFusedBackwardExtract { component: 0 }
            )
        });
        assert!(
            extract0_kept,
            "extract(0) feeds the consumer at var 300 and must survive"
        );
    }

    #[test]
    fn test_saved_tensor_analysis() {
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Input("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Relu, vec![0]),
            ],
            output: 1,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };
        let adjoint = WengertList {
            ops: vec![
                make_op(0, 10, PrimalOp::Constant(1.0), vec![]),
                make_op(1, 11, PrimalOp::Mul, vec![10, 0]),
            ],
            output: 10,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };
        let saved = analyze_saved_tensors(&primal, &adjoint);
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].var, 0);
    }

    #[test]
    fn test_saved_tensor_no_cross_reference() {
        let primal = WengertList {
            ops: vec![make_op(0, 0, PrimalOp::Input("x".into()), vec![])],
            output: 0,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };
        let adjoint = WengertList {
            ops: vec![make_op(0, 10, PrimalOp::Constant(1.0), vec![])],
            output: 10,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };
        assert!(analyze_saved_tensors(&primal, &adjoint).is_empty());
    }

    // --- M40b: WengertExtractor tests ---

    use nsl_ast::expr::ExprKind;
    use nsl_ast::stmt::StmtKind;
    use nsl_lexer::Interner;

    fn test_expr(kind: ExprKind) -> nsl_ast::expr::Expr {
        nsl_ast::expr::Expr {
            kind,
            span: nsl_errors::Span::dummy(),
            id: nsl_ast::NodeId::dummy(),
        }
    }

    fn test_arg(value: nsl_ast::expr::Expr) -> nsl_ast::expr::Arg {
        nsl_ast::expr::Arg {
            name: None,
            value,
            span: nsl_errors::Span::dummy(),
        }
    }

    #[test]
    fn extract_simple_input() {
        let mut interner = Interner::new();
        // Pre-intern before borrowing into extractor
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));
        let extractor = {
            let mut ext = WengertExtractor::new(&interner);
            ext.register_input(x_sym);
            ext
        };
        let list = extractor.finalize();
        assert!(list.is_some());
        assert_eq!(list.unwrap().ops.len(), 1);
    }

    #[test]
    fn extract_method_transpose_as_primal_transpose() {
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));
        let transpose_sym = nsl_ast::Symbol(interner.get_or_intern("transpose"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_input(x_sym);

        let call = test_expr(ExprKind::Call {
            callee: Box::new(test_expr(ExprKind::MemberAccess {
                object: Box::new(test_expr(ExprKind::Ident(x_sym))),
                member: transpose_sym,
            })),
            args: vec![
                test_arg(test_expr(ExprKind::IntLiteral(1))),
                test_arg(test_expr(ExprKind::IntLiteral(2))),
            ],
        });

        let result = extractor.extract_expr(&call);
        assert!(result.is_some());

        let list = extractor
            .finalize()
            .expect("static transpose extraction should succeed");
        let transpose_op = list.ops.last().expect("transpose op should be emitted");
        assert_eq!(transpose_op.op, PrimalOp::Transpose { dim0: 1, dim1: 2 });
        assert_eq!(transpose_op.inputs.len(), 1);
    }

    #[test]
    fn extract_function_transpose_preserves_literal_dims() {
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));
        let transpose_sym = nsl_ast::Symbol(interner.get_or_intern("transpose"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_input(x_sym);

        let call = test_expr(ExprKind::Call {
            callee: Box::new(test_expr(ExprKind::Ident(transpose_sym))),
            args: vec![
                test_arg(test_expr(ExprKind::Ident(x_sym))),
                test_arg(test_expr(ExprKind::IntLiteral(1))),
                test_arg(test_expr(ExprKind::IntLiteral(2))),
            ],
        });

        let result = extractor.extract_expr(&call);
        assert!(result.is_some());

        let list = extractor
            .finalize()
            .expect("static transpose extraction should succeed");
        let transpose_op = list.ops.last().expect("transpose op should be emitted");
        assert_eq!(transpose_op.op, PrimalOp::Transpose { dim0: 1, dim1: 2 });
    }

    #[test]
    fn extract_detects_dynamic_while() {
        let interner = Interner::new();
        let mut extractor = WengertExtractor::new(&interner);

        let while_stmt = nsl_ast::stmt::Stmt {
            kind: StmtKind::While {
                condition: nsl_ast::expr::Expr {
                    kind: ExprKind::BoolLiteral(true),
                    span: nsl_errors::Span::dummy(),
                    id: nsl_ast::NodeId(0),
                },
                body: nsl_ast::stmt::Block {
                    stmts: vec![],
                    span: nsl_errors::Span::dummy(),
                },
            },
            span: nsl_errors::Span::dummy(),
            id: nsl_ast::NodeId(1),
        };

        let result = extractor.extract_stmts(&[while_stmt]);
        assert!(!result);
    }

    #[test]
    fn extract_detects_dynamic_for() {
        let interner = Interner::new();
        let mut extractor = WengertExtractor::new(&interner);

        let for_stmt = nsl_ast::stmt::Stmt {
            kind: StmtKind::For {
                pattern: nsl_ast::pattern::Pattern {
                    kind: nsl_ast::pattern::PatternKind::Wildcard,
                    span: nsl_errors::Span::dummy(),
                    id: nsl_ast::NodeId(0),
                },
                iterable: nsl_ast::expr::Expr {
                    kind: ExprKind::IntLiteral(10),
                    span: nsl_errors::Span::dummy(),
                    id: nsl_ast::NodeId(0),
                },
                body: nsl_ast::stmt::Block {
                    stmts: vec![],
                    span: nsl_errors::Span::dummy(),
                },
            },
            span: nsl_errors::Span::dummy(),
            id: nsl_ast::NodeId(1),
        };

        let result = extractor.extract_stmts(&[for_stmt]);
        assert!(!result);
    }

    #[test]
    fn extractor_finalize_none_when_empty() {
        let interner = Interner::new();
        let extractor = WengertExtractor::new(&interner);
        assert!(extractor.finalize().is_none());
    }

    // --- Helper: build AST nodes for if/else tests ---

    fn dummy_span() -> nsl_errors::Span {
        nsl_errors::Span::dummy()
    }

    fn make_ident_expr(sym: nsl_ast::Symbol) -> nsl_ast::expr::Expr {
        nsl_ast::expr::Expr {
            kind: ExprKind::Ident(sym),
            span: dummy_span(),
            id: nsl_ast::NodeId::next(),
        }
    }

    fn make_float_expr(v: f64) -> nsl_ast::expr::Expr {
        nsl_ast::expr::Expr {
            kind: ExprKind::FloatLiteral(v),
            span: dummy_span(),
            id: nsl_ast::NodeId::next(),
        }
    }

    fn make_binop_expr(
        left: nsl_ast::expr::Expr,
        op: nsl_ast::operator::BinOp,
        right: nsl_ast::expr::Expr,
    ) -> nsl_ast::expr::Expr {
        nsl_ast::expr::Expr {
            kind: ExprKind::BinaryOp {
                left: Box::new(left),
                op,
                right: Box::new(right),
            },
            span: dummy_span(),
            id: nsl_ast::NodeId::next(),
        }
    }

    fn make_neg_expr(operand: nsl_ast::expr::Expr) -> nsl_ast::expr::Expr {
        nsl_ast::expr::Expr {
            kind: ExprKind::UnaryOp {
                op: nsl_ast::operator::UnaryOp::Neg,
                operand: Box::new(operand),
            },
            span: dummy_span(),
            id: nsl_ast::NodeId::next(),
        }
    }

    fn make_return_stmt(expr: nsl_ast::expr::Expr) -> nsl_ast::stmt::Stmt {
        nsl_ast::stmt::Stmt {
            kind: StmtKind::Return(Some(expr)),
            span: dummy_span(),
            id: nsl_ast::NodeId::next(),
        }
    }

    fn make_let_stmt(sym: nsl_ast::Symbol, value: nsl_ast::expr::Expr) -> nsl_ast::stmt::Stmt {
        nsl_ast::stmt::Stmt {
            kind: StmtKind::VarDecl {
                is_const: false,
                pattern: nsl_ast::pattern::Pattern {
                    kind: nsl_ast::pattern::PatternKind::Ident(sym),
                    span: dummy_span(),
                    id: nsl_ast::NodeId::next(),
                },
                type_ann: None,
                value: Some(value),
            },
            span: dummy_span(),
            id: nsl_ast::NodeId::next(),
        }
    }

    fn make_block(stmts: Vec<nsl_ast::stmt::Stmt>) -> nsl_ast::stmt::Block {
        nsl_ast::stmt::Block {
            stmts,
            span: dummy_span(),
        }
    }

    fn make_if_stmt(
        condition: nsl_ast::expr::Expr,
        then_stmts: Vec<nsl_ast::stmt::Stmt>,
        else_stmts: Option<Vec<nsl_ast::stmt::Stmt>>,
    ) -> nsl_ast::stmt::Stmt {
        nsl_ast::stmt::Stmt {
            kind: StmtKind::If {
                condition,
                then_block: make_block(then_stmts),
                elif_clauses: vec![],
                else_block: else_stmts.map(make_block),
            },
            span: dummy_span(),
            id: nsl_ast::NodeId::next(),
        }
    }

    fn make_if_elif_stmt(
        condition: nsl_ast::expr::Expr,
        then_stmts: Vec<nsl_ast::stmt::Stmt>,
        elif_cond: nsl_ast::expr::Expr,
        elif_stmts: Vec<nsl_ast::stmt::Stmt>,
        else_stmts: Option<Vec<nsl_ast::stmt::Stmt>>,
    ) -> nsl_ast::stmt::Stmt {
        nsl_ast::stmt::Stmt {
            kind: StmtKind::If {
                condition,
                then_block: make_block(then_stmts),
                elif_clauses: vec![(elif_cond, make_block(elif_stmts))],
                else_block: else_stmts.map(make_block),
            },
            span: dummy_span(),
            id: nsl_ast::NodeId::next(),
        }
    }

    // ---------------------------------------------------------------
    // Task 1: Source AD accepts simple if/else (no longer marks dynamic)
    // ---------------------------------------------------------------

    #[test]
    fn extract_accepts_simple_if_else() {
        // f(x) = if x > 0: return x else: return 0.0
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_param(x_sym);

        let cond = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Gt,
            make_float_expr(0.0),
        );
        let then_stmts = vec![make_return_stmt(make_ident_expr(x_sym))];
        let else_stmts = vec![make_return_stmt(make_float_expr(0.0))];
        let if_stmt = make_if_stmt(cond, then_stmts, Some(else_stmts));

        let result = extractor.extract_stmts(&[if_stmt]);
        assert!(result, "Source AD should accept simple if/else");

        let list = extractor.finalize();
        assert!(list.is_some(), "Should produce a valid WengertList");
    }

    #[test]
    fn extract_still_rejects_while_loops() {
        // Ensure while loops are still dynamic
        let interner = Interner::new();
        let mut extractor = WengertExtractor::new(&interner);

        let while_stmt = nsl_ast::stmt::Stmt {
            kind: StmtKind::While {
                condition: nsl_ast::expr::Expr {
                    kind: ExprKind::BoolLiteral(true),
                    span: dummy_span(),
                    id: nsl_ast::NodeId(0),
                },
                body: make_block(vec![]),
            },
            span: dummy_span(),
            id: nsl_ast::NodeId(1),
        };

        assert!(!extractor.extract_stmts(&[while_stmt]));
    }

    #[test]
    fn extract_still_rejects_for_loops() {
        let interner = Interner::new();
        let mut extractor = WengertExtractor::new(&interner);

        let for_stmt = nsl_ast::stmt::Stmt {
            kind: StmtKind::For {
                pattern: nsl_ast::pattern::Pattern {
                    kind: nsl_ast::pattern::PatternKind::Wildcard,
                    span: dummy_span(),
                    id: nsl_ast::NodeId(0),
                },
                iterable: nsl_ast::expr::Expr {
                    kind: ExprKind::IntLiteral(10),
                    span: dummy_span(),
                    id: nsl_ast::NodeId(0),
                },
                body: make_block(vec![]),
            },
            span: dummy_span(),
            id: nsl_ast::NodeId(1),
        };

        assert!(!extractor.extract_stmts(&[for_stmt]));
    }

    // ---------------------------------------------------------------
    // Task 2: Forward pass saves branch condition + emits Select
    // ---------------------------------------------------------------

    #[test]
    fn extract_if_else_produces_select_op() {
        // f(x) = if x > 0: return x*x else: return -x
        // Should produce: cond = Condition(Gt, x, 0); t = Mul(x,x); e = Neg(x); out = Select(cond, t, e)
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_param(x_sym);

        let cond = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Gt,
            make_float_expr(0.0),
        );
        let then_stmts = vec![make_return_stmt(make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Mul,
            make_ident_expr(x_sym),
        ))];
        let else_stmts = vec![make_return_stmt(make_neg_expr(make_ident_expr(x_sym)))];
        let if_stmt = make_if_stmt(cond, then_stmts, Some(else_stmts));

        let result = extractor.extract_stmts(&[if_stmt]);
        assert!(result, "Should extract if/else successfully");

        let list = extractor.finalize().expect("Should produce WengertList");

        // Verify a Condition op was emitted
        let has_condition = list
            .ops
            .iter()
            .any(|op| matches!(&op.op, PrimalOp::Condition(CompareKind::Gt)));
        assert!(
            has_condition,
            "Should contain a Condition(Gt) op for `x > 0`"
        );

        // Verify a Select op was emitted
        let select_ops: Vec<_> = list
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .collect();
        assert!(
            !select_ops.is_empty(),
            "Should contain at least one Select op"
        );

        // The Select op should have 3 inputs: [cond, true_val, false_val]
        for sel in &select_ops {
            assert_eq!(
                sel.inputs.len(),
                3,
                "Select should have 3 inputs (cond, true, false)"
            );
        }

        // The output should be the Select result
        let last_select = select_ops.last().unwrap();
        assert_eq!(
            list.output, last_select.result,
            "Output should be the Select result"
        );
    }

    #[test]
    fn extract_if_else_condition_saved_as_var() {
        // Verify the condition comparison result is captured in the Wengert list
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_param(x_sym);

        let cond = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Gt,
            make_float_expr(0.0),
        );
        let then_stmts = vec![make_return_stmt(make_ident_expr(x_sym))];
        let else_stmts = vec![make_return_stmt(make_float_expr(0.0))];
        let if_stmt = make_if_stmt(cond, then_stmts, Some(else_stmts));

        extractor.extract_stmts(&[if_stmt]);
        let list = extractor.finalize().unwrap();

        // Find the Condition op
        let cond_op = list
            .ops
            .iter()
            .find(|op| matches!(&op.op, PrimalOp::Condition(_)))
            .unwrap();
        let cond_var = cond_op.result;

        // Find the Select op that uses this condition
        let select_op = list
            .ops
            .iter()
            .find(|op| matches!(&op.op, PrimalOp::Select) && op.inputs[0] == cond_var);
        assert!(
            select_op.is_some(),
            "Select should reference the saved condition variable"
        );
    }

    // ---------------------------------------------------------------
    // Task 3: Backward pass produces conditional adjoint selection
    // ---------------------------------------------------------------

    #[test]
    fn adjoint_of_select_produces_conditional_gradient() {
        // Primal: x (param), 0.0 (const), cond = x > 0, t = x, e = 0.0, out = Select(cond, t, e)
        // This is relu: f(x) = max(x, 0)
        // Backward: d(out)/dx = cond ? 1 : 0
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Constant(0.0), vec![]),
                make_op(2, 2, PrimalOp::Condition(CompareKind::Gt), vec![0, 1]),
                make_op(3, 3, PrimalOp::Select, vec![2, 0, 1]),
            ],
            output: 3,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };

        let mut generator = AdjointGenerator::new(10);
        let adjoint = generator.generate(&primal);

        // The output (var 3) should have an adjoint
        assert!(generator.adjoint_of(3).is_some(), "Output should have adjoint");

        // The param x (var 0) should have an adjoint (from Select true-branch)
        assert!(
            generator.adjoint_of(0).is_some(),
            "Param x should have adjoint through Select"
        );

        // Verify Select ops appear in adjoint list (for conditional gradient selection)
        let has_select_in_adjoint = adjoint
            .ops
            .iter()
            .any(|op| matches!(&op.op, PrimalOp::Select));
        assert!(
            has_select_in_adjoint,
            "Backward pass should contain Select ops for conditional adjoint selection"
        );
    }

    #[test]
    fn adjoint_select_has_zero_for_inactive_branch() {
        // For Select(cond, a, b), backward should create:
        //   adj_a = Select(cond, adj_out, 0)
        //   adj_b = Select(cond, 0, adj_out)
        // Verify zero constants are generated
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Constant(0.0), vec![]),
                make_op(2, 2, PrimalOp::Condition(CompareKind::Gt), vec![0, 1]),
                make_op(3, 3, PrimalOp::Select, vec![2, 0, 1]),
            ],
            output: 3,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };

        let mut generator = AdjointGenerator::new(10);
        let adjoint = generator.generate(&primal);

        // Should have Constant(0.0) ops in the adjoint for the zero branches
        let zero_consts: Vec<_> = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Constant(v) if *v == 0.0))
            .collect();
        assert!(
            !zero_consts.is_empty(),
            "Backward pass should contain Constant(0.0) for inactive branch adjoints"
        );
    }

    #[test]
    fn adjoint_quadratic_linear_branch() {
        // f(x) = if x > 0 { x * x } else { -x }
        // Primal ops: x(0), zero(1), cond(2)=x>0, t(3)=x*x, e(4)=-x, out(5)=Select(cond, t, e)
        // d/dx for true branch (x*x): 2x
        // d/dx for false branch (-x): -1
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Constant(0.0), vec![]),
                make_op(2, 2, PrimalOp::Condition(CompareKind::Gt), vec![0, 1]),
                make_op(3, 3, PrimalOp::Mul, vec![0, 0]), // x * x (then-branch)
                make_op(4, 4, PrimalOp::Neg, vec![0]),    // -x (else-branch)
                make_op(5, 5, PrimalOp::Select, vec![2, 3, 4]),
            ],
            output: 5,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };

        let mut generator = AdjointGenerator::new(10);
        let adjoint = generator.generate(&primal);

        // x should have adjoint (from both Mul and Neg, gated by Select)
        assert!(generator.adjoint_of(0).is_some(), "x should have an adjoint");
        // The true result and false result should have adjoints
        assert!(
            generator.adjoint_of(3).is_some(),
            "true-branch result (x*x) should have adjoint"
        );
        assert!(
            generator.adjoint_of(4).is_some(),
            "false-branch result (-x) should have adjoint"
        );

        // Both branch results' adjoints should be Select ops (conditional on saved cond)
        let select_count = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .count();
        assert!(select_count >= 2,
            "Should have at least 2 Select ops in backward (one per branch input), got {select_count}");
    }

    // ---------------------------------------------------------------
    // Task 4: Nested if/else
    // ---------------------------------------------------------------

    #[test]
    fn extract_nested_if_else() {
        // f(x) = if x > 0 { if x > 1 { x*x*x } else { x*x } } else { 0 }
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_param(x_sym);

        // Inner if: if x > 1 { x*x*x } else { x*x }
        let inner_cond = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Gt,
            make_float_expr(1.0),
        );
        let x_cubed = make_binop_expr(
            make_binop_expr(
                make_ident_expr(x_sym),
                nsl_ast::operator::BinOp::Mul,
                make_ident_expr(x_sym),
            ),
            nsl_ast::operator::BinOp::Mul,
            make_ident_expr(x_sym),
        );
        let x_squared = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Mul,
            make_ident_expr(x_sym),
        );

        let inner_if = make_if_stmt(
            inner_cond,
            vec![make_return_stmt(x_cubed)],
            Some(vec![make_return_stmt(x_squared)]),
        );

        // Outer if: if x > 0 { <inner_if> } else { 0 }
        let outer_cond = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Gt,
            make_float_expr(0.0),
        );
        let outer_if = make_if_stmt(
            outer_cond,
            vec![inner_if],
            Some(vec![make_return_stmt(make_float_expr(0.0))]),
        );

        let result = extractor.extract_stmts(&[outer_if]);
        assert!(result, "Nested if/else should be extractable");

        let list = extractor.finalize().expect("Should produce WengertList");

        // Should have 2 Condition ops (one per if)
        let cond_count = list
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Condition(_)))
            .count();
        assert_eq!(
            cond_count, 2,
            "Should have 2 Condition ops for nested if/else, got {cond_count}"
        );

        // Should have at least 2 Select ops (one per merge point)
        let select_count = list
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .count();
        assert!(
            select_count >= 2,
            "Should have at least 2 Select ops, got {select_count}"
        );
    }

    #[test]
    fn adjoint_nested_branches_propagates() {
        // Nested: if x > 0 { if x > 1 { x*x } else { x } } else { 0 }
        // We build the flat Wengert for this manually:
        //   x(0), zero(1), one(2)
        //   cond_outer(3) = x > 0
        //   cond_inner(4) = x > 1
        //   t_inner(5) = x * x
        //   inner_select(6) = Select(cond_inner, t_inner, x)  -- inner merge
        //   outer_select(7) = Select(cond_outer, inner_select, zero) -- outer merge
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Constant(0.0), vec![]),
                make_op(2, 2, PrimalOp::Constant(1.0), vec![]),
                make_op(3, 3, PrimalOp::Condition(CompareKind::Gt), vec![0, 1]),
                make_op(4, 4, PrimalOp::Condition(CompareKind::Gt), vec![0, 2]),
                make_op(5, 5, PrimalOp::Mul, vec![0, 0]),
                make_op(6, 6, PrimalOp::Select, vec![4, 5, 0]),
                make_op(7, 7, PrimalOp::Select, vec![3, 6, 1]),
            ],
            output: 7,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };

        let mut generator = AdjointGenerator::new(20);
        let adjoint = generator.generate(&primal);

        // x (var 0) should have an adjoint — gradient propagates through both Select ops
        assert!(
            generator.adjoint_of(0).is_some(),
            "x should have adjoint through nested Select"
        );

        // The adjoint list should contain multiple Select ops (from both nesting levels)
        let adj_selects = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .count();
        assert!(
            adj_selects >= 2,
            "Adjoint should have >= 2 Select ops for nested branching, got {adj_selects}"
        );
    }

    // ---------------------------------------------------------------
    // Task 5: If-without-else (identity for missing branch)
    // ---------------------------------------------------------------

    #[test]
    fn extract_if_without_else() {
        // f(x):
        //   let y = x
        //   if x > 5: y = x * 2
        //   return y
        // For x > 5: f(x) = 2x, f'(x) = 2
        // For x <= 5: f(x) = x, f'(x) = 1
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));
        let y_sym = nsl_ast::Symbol(interner.get_or_intern("y"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_param(x_sym);

        // let y = x
        let let_y = make_let_stmt(y_sym, make_ident_expr(x_sym));

        // if x > 5: let y = x * 2.0
        let cond = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Gt,
            make_float_expr(5.0),
        );
        let x_times_2 = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Mul,
            make_float_expr(2.0),
        );
        let reassign_y = make_let_stmt(y_sym, x_times_2);
        let if_stmt = make_if_stmt(cond, vec![reassign_y], None); // No else!

        // return y
        let return_y = make_return_stmt(make_ident_expr(y_sym));

        let result = extractor.extract_stmts(&[let_y, if_stmt, return_y]);
        assert!(result, "If-without-else should be extractable");

        let list = extractor.finalize().expect("Should produce WengertList");

        // Should have a Select op that chooses between modified y (x*2) and original y (x)
        let select_ops: Vec<_> = list
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .collect();
        assert!(
            !select_ops.is_empty(),
            "If-without-else should produce Select op (modified vs identity)"
        );

        // The Select should use the pre-branch value as the false (else) input
        // This is the identity case — when condition is false, y retains its original value
        let sel = select_ops.last().unwrap();
        assert_eq!(sel.inputs.len(), 3);
    }

    #[test]
    fn adjoint_if_without_else_identity_passthrough() {
        // Manual Wengert for: y = x; if x > 5: y = x * 2; return y
        //   x(0), five(1), two(2)
        //   cond(3) = x > 5
        //   modified_y(4) = x * 2
        //   y_merged(5) = Select(cond, modified_y, x)  // else branch is identity (x)
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Constant(5.0), vec![]),
                make_op(2, 2, PrimalOp::Constant(2.0), vec![]),
                make_op(3, 3, PrimalOp::Condition(CompareKind::Gt), vec![0, 1]),
                make_op(4, 4, PrimalOp::Mul, vec![0, 2]), // x * 2
                make_op(5, 5, PrimalOp::Select, vec![3, 4, 0]), // cond ? x*2 : x
            ],
            output: 5,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };

        let mut generator = AdjointGenerator::new(20);
        let adjoint = generator.generate(&primal);

        // x should have an adjoint
        assert!(generator.adjoint_of(0).is_some(), "x should have adjoint");

        // The backward pass should produce Select ops for conditional adjoint
        let adj_selects = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .count();
        assert!(
            adj_selects >= 1,
            "Backward should use Select for conditional adjoint, got {adj_selects}"
        );
    }

    #[test]
    fn extract_elif_desugars_to_nested() {
        // f(x) = if x > 1: x*x*x  elif x > 0: x*x  else: 0
        // This tests elif desugaring (single elif clause + else)
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_param(x_sym);

        let x_cubed = make_binop_expr(
            make_binop_expr(
                make_ident_expr(x_sym),
                nsl_ast::operator::BinOp::Mul,
                make_ident_expr(x_sym),
            ),
            nsl_ast::operator::BinOp::Mul,
            make_ident_expr(x_sym),
        );
        let x_squared = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Mul,
            make_ident_expr(x_sym),
        );

        let if_stmt = make_if_elif_stmt(
            make_binop_expr(
                make_ident_expr(x_sym),
                nsl_ast::operator::BinOp::Gt,
                make_float_expr(1.0),
            ),
            vec![make_return_stmt(x_cubed)],
            make_binop_expr(
                make_ident_expr(x_sym),
                nsl_ast::operator::BinOp::Gt,
                make_float_expr(0.0),
            ),
            vec![make_return_stmt(x_squared)],
            Some(vec![make_return_stmt(make_float_expr(0.0))]),
        );

        let result = extractor.extract_stmts(&[if_stmt]);
        assert!(result, "elif should be desugared and extractable");

        let list = extractor.finalize().expect("Should produce WengertList");

        // Should have 2 Condition ops (outer and elif)
        let cond_count = list
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Condition(_)))
            .count();
        assert_eq!(
            cond_count, 2,
            "Should have 2 Condition ops for if/elif/else, got {cond_count}"
        );
    }

    // ---------------------------------------------------------------
    // Integration: end-to-end extraction + adjoint generation
    // ---------------------------------------------------------------

    #[test]
    fn end_to_end_relu_extraction_and_adjoint() {
        // Build AST for: if x > 0 { return x } else { return 0 }
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_param(x_sym);

        let cond = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Gt,
            make_float_expr(0.0),
        );
        let if_stmt = make_if_stmt(
            cond,
            vec![make_return_stmt(make_ident_expr(x_sym))],
            Some(vec![make_return_stmt(make_float_expr(0.0))]),
        );

        assert!(extractor.extract_stmts(&[if_stmt]));
        let primal = extractor.finalize().unwrap();

        // Generate adjoint
        let max_primal_var = primal.ops.iter().map(|op| op.result).max().unwrap_or(0);
        let mut generator = AdjointGenerator::new(max_primal_var + 1);
        let adjoint = generator.generate(&primal);

        // Verify the full pipeline works
        assert!(!adjoint.ops.is_empty(), "Adjoint list should not be empty");
        // x should have an adjoint
        let x_var = primal
            .ops
            .iter()
            .find(|op| matches!(&op.op, PrimalOp::Param(n) if n == "x"))
            .map(|op| op.result)
            .unwrap();
        assert!(
            generator.adjoint_of(x_var).is_some(),
            "Param x should have adjoint in relu"
        );
    }

    #[test]
    fn end_to_end_quadratic_branch_extraction_and_adjoint() {
        // Build AST for: if x > 0 { return x*x } else { return -x }
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_param(x_sym);

        let cond = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Gt,
            make_float_expr(0.0),
        );
        let x_squared = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Mul,
            make_ident_expr(x_sym),
        );
        let neg_x = make_neg_expr(make_ident_expr(x_sym));
        let if_stmt = make_if_stmt(
            cond,
            vec![make_return_stmt(x_squared)],
            Some(vec![make_return_stmt(neg_x)]),
        );

        assert!(extractor.extract_stmts(&[if_stmt]));
        let primal = extractor.finalize().unwrap();

        let max_var = primal.ops.iter().map(|op| op.result).max().unwrap_or(0);
        let mut generator = AdjointGenerator::new(max_var + 1);
        let adjoint = generator.generate(&primal);

        assert!(!adjoint.ops.is_empty());
        // Both branches contribute to the adjoint of x
        let x_var = primal
            .ops
            .iter()
            .find(|op| matches!(&op.op, PrimalOp::Param(n) if n == "x"))
            .map(|op| op.result)
            .unwrap();
        assert!(generator.adjoint_of(x_var).is_some());
    }

    // ---------------------------------------------------------------
    // Task 6: E2E-style tests for branching gradients
    //
    // These tests exercise the full pipeline (extractor → primal list →
    // adjoint generator) for the three canonical patterns from the plan.
    // Full NSL-file E2E tests are not practical without a live runtime,
    // so we use the AST-level API which is exactly what the compiler uses.
    // ---------------------------------------------------------------

    // ---------------------------------------------------------------
    // Task 6.1: Leaky ReLU
    //   f(x) = if x > 0 { x } else { 0.01 * x }
    //   f'(x) = 1.0  when x > 0
    //   f'(x) = 0.01 when x <= 0
    //
    // Primal Wengert:
    //   x(0), zero(1), alpha(2)=0.01
    //   cond(3) = x > 0          Condition(Gt, x, zero)
    //   scaled(4) = alpha * x    Mul(alpha, x)
    //   out(5) = Select(cond, x, scaled)
    //
    // Backward:
    //   adj(x) should come from Select(cond, 1·adj_out, 0.01·adj_out)
    // ---------------------------------------------------------------
    #[test]
    fn leaky_relu_gradient_structure() {
        // Build using the AST extractor to stay close to the real compiler path.
        let mut interner = Interner::new();
        let x_sym = nsl_ast::Symbol(interner.get_or_intern("x"));
        let alpha_sym = nsl_ast::Symbol(interner.get_or_intern("alpha"));

        let mut extractor = WengertExtractor::new(&interner);
        extractor.register_param(x_sym);
        extractor.register_input(alpha_sym);

        // cond: x > 0
        let cond = make_binop_expr(
            make_ident_expr(x_sym),
            nsl_ast::operator::BinOp::Gt,
            make_float_expr(0.0),
        );
        // then branch: return x
        let then_branch = vec![make_return_stmt(make_ident_expr(x_sym))];
        // else branch: return alpha * x
        let alpha_times_x = make_binop_expr(
            make_ident_expr(alpha_sym),
            nsl_ast::operator::BinOp::Mul,
            make_ident_expr(x_sym),
        );
        let else_branch = vec![make_return_stmt(alpha_times_x)];

        let if_stmt = make_if_stmt(cond, then_branch, Some(else_branch));

        let ok = extractor.extract_stmts(&[if_stmt]);
        assert!(ok, "Leaky ReLU if/else should be extractable by source AD");

        let primal = extractor.finalize().expect("Should produce WengertList");

        // Structural checks on the primal
        let cond_count = primal
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Condition(_)))
            .count();
        assert_eq!(cond_count, 1, "Leaky ReLU needs exactly 1 Condition op");

        let select_count = primal
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .count();
        assert_eq!(select_count, 1, "Leaky ReLU needs exactly 1 Select op");

        // Generate the adjoint
        let max_var = primal.ops.iter().map(|op| op.result).max().unwrap_or(0);
        let mut generator = AdjointGenerator::new(max_var + 1);
        let adjoint = generator.generate(&primal);

        // x (the param) must have an adjoint
        let x_var = primal
            .ops
            .iter()
            .find(|op| matches!(&op.op, PrimalOp::Param(n) if n == "x"))
            .map(|op| op.result)
            .expect("x must be in primal");
        assert!(
            generator.adjoint_of(x_var).is_some(),
            "Param x should have an adjoint in leaky ReLU"
        );

        // The adjoint must use Select to conditionally route gradient
        let adj_selects = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .count();
        assert!(
            adj_selects >= 1,
            "Leaky ReLU backward should use at least 1 Select op for conditional gradient, \
             got {adj_selects}"
        );

        // There must be no tape-style Input ops in the adjoint (source AD is tape-free)
        let tape_ops = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Input(_)))
            .count();
        assert_eq!(
            tape_ops, 0,
            "Source AD adjoint must not contain Input (tape-push) ops, got {tape_ops}"
        );
    }

    // ---------------------------------------------------------------
    // Task 6.2: Nested clamp gradient
    //   f(x, lo, hi) = if x < lo { lo } else { if x > hi { hi } else { x } }
    //   f'(x) = 0  when x < lo  (gradient killed — lo is constant)
    //   f'(x) = 0  when x > hi  (gradient killed — hi is constant)
    //   f'(x) = 1  when lo <= x <= hi (pass-through)
    //
    // We build the flat Wengert directly (as the adjoint generator sees it):
    //   x(0), lo(1), hi(2)
    //   cond_low(3)  = x < lo       Condition(Lt)
    //   cond_high(4) = x > hi       Condition(Gt)
    //   inner(5) = Select(cond_high, hi, x)   -- inner if: x>hi ? hi : x
    //   out(6)   = Select(cond_low, lo, inner) -- outer if: x<lo ? lo : inner
    //
    // In the true branch of cond_low the result is lo (Input, not Param of x),
    // so x gets gradient 0 from that branch.  In the false branch x's gradient
    // flows through inner_select, again gated by cond_high.
    // ---------------------------------------------------------------
    #[test]
    fn nested_clamp_gradient_structure() {
        // x is the param we differentiate w.r.t.; lo and hi are inputs (constants).
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Input("lo".into()), vec![]),
                make_op(2, 2, PrimalOp::Input("hi".into()), vec![]),
                // cond_low = x < lo
                make_op(3, 3, PrimalOp::Condition(CompareKind::Lt), vec![0, 1]),
                // cond_high = x > hi
                make_op(4, 4, PrimalOp::Condition(CompareKind::Gt), vec![0, 2]),
                // inner = cond_high ? hi : x
                make_op(5, 5, PrimalOp::Select, vec![4, 2, 0]),
                // out = cond_low ? lo : inner
                make_op(6, 6, PrimalOp::Select, vec![3, 1, 5]),
            ],
            output: 6,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };

        let max_var = 6;
        let mut generator = AdjointGenerator::new(max_var + 1);
        let adjoint = generator.generate(&primal);

        // x must have an adjoint
        assert!(
            generator.adjoint_of(0).is_some(),
            "x should have an adjoint through the nested clamp Select chain"
        );

        // The adjoint should use multiple Select ops to gate the gradient
        let adj_selects = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .count();
        assert!(
            adj_selects >= 2,
            "Nested clamp backward needs >= 2 Select ops (one per nesting level), \
             got {adj_selects}"
        );

        // lo (var 1) and hi (var 2) are Inputs — no gradient expected
        // (they are not Params so AdjointGenerator will not produce a path to them
        //  that matters for x's gradient, but the adjoint list should still be sound)
        assert!(!adjoint.ops.is_empty(), "Adjoint list must not be empty");
    }

    // ---------------------------------------------------------------
    // Task 6.3: Multiple differentiable variables in branches
    //   f(cond_flag, a, b) = if cond_flag > 0.5 { a * b } else { a + b }
    //
    // Gradient w.r.t. a:
    //   true  branch: d(a*b)/da = b  → adjoint contributes b * adj_out
    //   false branch: d(a+b)/da = 1  → adjoint contributes 1 * adj_out
    //   Combined via Select: adj_a = Select(cond, b·adj_out, adj_out)
    //
    // Gradient w.r.t. b:
    //   true  branch: d(a*b)/db = a  → a * adj_out
    //   false branch: d(a+b)/db = 1  → adj_out
    //   Combined via Select: adj_b = Select(cond, a·adj_out, adj_out)
    //
    // Primal Wengert (flat):
    //   cond_raw(0), a(1), b(2)  — all Params
    //   half(3) = Constant(0.5)
    //   cond(4)  = cond_raw > 0.5
    //   t_mul(5) = a * b
    //   f_add(6) = a + b
    //   out(7)   = Select(cond, t_mul, f_add)
    // ---------------------------------------------------------------
    #[test]
    fn multi_variable_branch_adjoint_structure() {
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("cond_flag".into()), vec![]),
                make_op(1, 1, PrimalOp::Param("a".into()), vec![]),
                make_op(2, 2, PrimalOp::Param("b".into()), vec![]),
                make_op(3, 3, PrimalOp::Constant(0.5), vec![]),
                // cond = cond_flag > 0.5
                make_op(4, 4, PrimalOp::Condition(CompareKind::Gt), vec![0, 3]),
                // true branch: a * b
                make_op(5, 5, PrimalOp::Mul, vec![1, 2]),
                // false branch: a + b
                make_op(6, 6, PrimalOp::Add, vec![1, 2]),
                // output: Select(cond, t_mul, f_add)
                make_op(7, 7, PrimalOp::Select, vec![4, 5, 6]),
            ],
            output: 7,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };

        let max_var = 7;
        let mut generator = AdjointGenerator::new(max_var + 1);
        let adjoint = generator.generate(&primal);

        // Both a and b must have adjoints
        assert!(
            generator.adjoint_of(1).is_some(),
            "Param a should have an adjoint"
        );
        assert!(
            generator.adjoint_of(2).is_some(),
            "Param b should have an adjoint"
        );

        // The true-branch result and false-branch result should have adjoints
        assert!(
            generator.adjoint_of(5).is_some(),
            "True-branch Mul result should have adjoint"
        );
        assert!(
            generator.adjoint_of(6).is_some(),
            "False-branch Add result should have adjoint"
        );

        // The backward pass must contain Select ops (one per branch input of the primal Select)
        let adj_selects = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .count();
        assert!(
            adj_selects >= 2,
            "Multi-variable branch backward needs >= 2 Select ops, got {adj_selects}"
        );

        // No tape-style markers in source AD adjoint
        let tape_inputs = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Input(_)))
            .count();
        assert_eq!(
            tape_inputs, 0,
            "Source AD adjoint must be tape-free (no Input ops), got {tape_inputs}"
        );
    }

    // ---------------------------------------------------------------
    // Task 7: Source AD produces no tape push/pop for branching code.
    //
    // Tape-based AD would introduce Input("__tape_push__") / Param markers
    // to record intermediate values at runtime.  Source AD encodes all
    // branching information structurally via Condition + Select ops, so
    // the adjoint Wengert list must be entirely free of tape markers.
    //
    // We verify this for three representative branching functions.
    // ---------------------------------------------------------------
    #[test]
    fn source_ad_no_tape_ops_for_simple_branch() {
        // f(x) = if x > 0 { x * x } else { -x }
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Constant(0.0), vec![]),
                make_op(2, 2, PrimalOp::Condition(CompareKind::Gt), vec![0, 1]),
                make_op(3, 3, PrimalOp::Mul, vec![0, 0]),
                make_op(4, 4, PrimalOp::Neg, vec![0]),
                make_op(5, 5, PrimalOp::Select, vec![2, 3, 4]),
            ],
            output: 5,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };

        let mut generator = AdjointGenerator::new(20);
        let adjoint = generator.generate(&primal);

        // Structural: must not contain Input ops (tape-push markers)
        let has_tape_input = adjoint
            .ops
            .iter()
            .any(|op| matches!(&op.op, PrimalOp::Input(_)));
        assert!(
            !has_tape_input,
            "Source AD adjoint for branching code must not contain tape Input ops"
        );

        // Must not contain Param ops (tape-checkpoint markers) beyond what primal already has
        // (AdjointGenerator never introduces Param ops; it only uses Constant/Select/arithmetic)
        let has_new_param = adjoint
            .ops
            .iter()
            .any(|op| matches!(&op.op, PrimalOp::Param(_)));
        assert!(
            !has_new_param,
            "Source AD adjoint must not introduce new Param ops"
        );

        // Must contain Select ops to encode the branch gradient
        let has_select = adjoint
            .ops
            .iter()
            .any(|op| matches!(&op.op, PrimalOp::Select));
        assert!(
            has_select,
            "Source AD adjoint must use Select (not tape push/pop) for branch gradients"
        );

        // x must have an adjoint — the whole point of AD
        assert!(generator.adjoint_of(0).is_some(), "x must have adjoint");
    }

    #[test]
    fn source_ad_no_tape_ops_for_nested_branch() {
        // Nested: if x > 0 { if x > 1 { x*x } else { x } } else { 0 }
        // Flat Wengert (same as adjoint_nested_branches_propagates)
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Constant(0.0), vec![]),
                make_op(2, 2, PrimalOp::Constant(1.0), vec![]),
                make_op(3, 3, PrimalOp::Condition(CompareKind::Gt), vec![0, 1]),
                make_op(4, 4, PrimalOp::Condition(CompareKind::Gt), vec![0, 2]),
                make_op(5, 5, PrimalOp::Mul, vec![0, 0]),
                make_op(6, 6, PrimalOp::Select, vec![4, 5, 0]),
                make_op(7, 7, PrimalOp::Select, vec![3, 6, 1]),
            ],
            output: 7,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };

        let mut generator = AdjointGenerator::new(20);
        let adjoint = generator.generate(&primal);

        // No tape-style ops in the backward pass
        assert!(
            !adjoint
                .ops
                .iter()
                .any(|op| matches!(&op.op, PrimalOp::Input(_))),
            "Nested-branch adjoint must be tape-free"
        );
        assert!(
            !adjoint
                .ops
                .iter()
                .any(|op| matches!(&op.op, PrimalOp::Param(_))),
            "Nested-branch adjoint must not introduce Param ops"
        );

        // Must be richer in Select ops than a straight-line function would be
        let adj_selects = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Select))
            .count();
        assert!(
            adj_selects >= 2,
            "Nested-branch adjoint should have >= 2 Select ops (source AD encodes branches \
             structurally, not via tape), got {adj_selects}"
        );
    }

    #[test]
    fn source_ad_adjoint_op_count_dominated_by_arithmetic_not_tape() {
        // For a branching function the adjoint ops should be entirely arithmetic /
        // Select / Constant — zero tape-style bookkeeping.
        //
        // Tape AD would add O(branch_depth) Input ops for each checkpoint save.
        // Source AD adds exactly 0.
        //
        // f(x) = if x > 0 { x } else { 0.01 * x }  (leaky ReLU)
        let primal = WengertList {
            ops: vec![
                make_op(0, 0, PrimalOp::Param("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Constant(0.01), vec![]),
                make_op(2, 2, PrimalOp::Constant(0.0), vec![]),
                make_op(3, 3, PrimalOp::Condition(CompareKind::Gt), vec![0, 2]),
                make_op(4, 4, PrimalOp::Mul, vec![1, 0]), // 0.01 * x
                make_op(5, 5, PrimalOp::Select, vec![3, 0, 4]), // cond ? x : 0.01*x
            ],
            output: 5,
            var_names: HashMap::new(),
            var_types: HashMap::new(),
        };

        let mut generator = AdjointGenerator::new(20);
        let adjoint = generator.generate(&primal);

        // Count op types
        let tape_ops = adjoint
            .ops
            .iter()
            .filter(|op| matches!(&op.op, PrimalOp::Input(_) | PrimalOp::Param(_)))
            .count();
        let structural_ops = adjoint
            .ops
            .iter()
            .filter(|op| {
                matches!(
                    &op.op,
                    PrimalOp::Select | PrimalOp::Condition(_) | PrimalOp::Constant(_)
                )
            })
            .count();
        let arithmetic_ops = adjoint
            .ops
            .iter()
            .filter(|op| {
                matches!(
                    &op.op,
                    PrimalOp::Add | PrimalOp::Mul | PrimalOp::Neg | PrimalOp::Sub
                )
            })
            .count();

        assert_eq!(
            tape_ops, 0,
            "Source AD for leaky ReLU must have 0 tape ops, got {tape_ops}"
        );
        assert!(
            structural_ops + arithmetic_ops > 0,
            "Adjoint must have actual gradient computation ops"
        );

        // x must have an adjoint
        assert!(generator.adjoint_of(0).is_some(), "x must have an adjoint");
    }

    // -----------------------------------------------------------------
    // Cycle-10 §5.3 Task 5: WengertExtractor checkpoint policy tests
    // -----------------------------------------------------------------

    #[test]
    fn cycle10_task5_empty_policies_no_transitive_stamping() {
        let interner = Interner::new();
        let mut ext = WengertExtractor::new(&interner);
        // Manually push a synthetic op so we can observe (no extraction
        // needed for the byte-identity contract).
        let v = ext.alloc_var();
        let op_id = ext.list.ops.len() as u32;
        ext.push_op(WengertOp {
            id: op_id,
            result: v,
            op: PrimalOp::Relu,
            inputs: vec![],
            saved_for_backward: false,
            checkpointed: false,
        });

        // With no policies configured, apply_checkpoint_policy is a no-op.
        ext.apply_checkpoint_policy("any_fn_name");

        assert_eq!(ext.list.ops.len(), 1, "no marker should be emitted");
        assert!(
            !ext.list.ops[0].checkpointed,
            "no stamping should occur with empty policies"
        );
        assert_eq!(ext.next_subgraph_id, 0, "allocator must not advance");
    }

    #[test]
    fn cycle10_task5_full_policy_stamps_and_emits_marker() {
        let interner = Interner::new();
        let mut ext = WengertExtractor::new(&interner);

        // Simulate a prologue: Input (entry root) + Relu + Sigmoid (intermediates).
        let v_in = ext.alloc_var();
        ext.push_op(WengertOp {
            id: 0,
            result: v_in,
            op: PrimalOp::Input("x".to_string()),
            inputs: vec![],
            saved_for_backward: false,
            checkpointed: false,
        });
        let v1 = ext.alloc_var();
        ext.push_op(WengertOp {
            id: 1,
            result: v1,
            op: PrimalOp::Relu,
            inputs: vec![v_in],
            saved_for_backward: false,
            checkpointed: false,
        });
        let v2 = ext.alloc_var();
        ext.push_op(WengertOp {
            id: 2,
            result: v2,
            op: PrimalOp::Sigmoid,
            inputs: vec![v1],
            saved_for_backward: false,
            checkpointed: false,
        });

        // Configure a Full policy for "csha_fwd".
        let mut policies = HashMap::new();
        policies.insert("csha_fwd".to_string(), CheckpointPolicy::Full);
        let mut ext = ext.with_checkpoint_policies(policies);
        ext.apply_checkpoint_policy("csha_fwd");

        // Expect: Input root NOT stamped, Relu + Sigmoid stamped, ONE
        // PrologueRecompute marker emitted at the tail.
        assert_eq!(
            ext.list.ops.len(),
            4,
            "exactly one marker op should be emitted"
        );
        assert!(
            !ext.list.ops[0].checkpointed,
            "Input root must not be stamped"
        );
        assert!(ext.list.ops[1].checkpointed, "Relu must be stamped");
        assert!(ext.list.ops[2].checkpointed, "Sigmoid must be stamped");
        match ext.list.ops[3].op {
            PrimalOp::PrologueRecompute { subgraph_id } => {
                assert_eq!(subgraph_id, SubgraphId(0), "fresh id starts at 0");
            }
            ref other => panic!("expected PrologueRecompute, got {:?}", other),
        }

        // Allocator advanced exactly once.
        assert_eq!(ext.next_subgraph_id, 1);
    }

    #[test]
    fn cycle10_task5_subgraph_id_allocator_monotonic() {
        let interner = Interner::new();
        let mut ext = WengertExtractor::new(&interner);
        let a = ext.alloc_subgraph_id();
        let b = ext.alloc_subgraph_id();
        let c = ext.alloc_subgraph_id();
        assert_eq!(a, SubgraphId(0));
        assert_eq!(b, SubgraphId(1));
        assert_eq!(c, SubgraphId(2));
    }

    #[test]
    fn cycle10_task6_with_checkpoint_policies_is_byte_identity_when_empty() {
        // Wire-up contract: the loader passes an empty HashMap when no
        // @checkpoint decorators are present. The extractor must be
        // observationally indistinguishable from one constructed without
        // any installer.
        let interner = Interner::new();
        let ext_baseline = WengertExtractor::new(&interner);
        let ext_wired = WengertExtractor::new(&interner)
            .with_checkpoint_policies(HashMap::new());

        assert!(ext_baseline.checkpoint_policies.is_empty());
        assert!(ext_wired.checkpoint_policies.is_empty());
        assert_eq!(ext_baseline.next_subgraph_id, ext_wired.next_subgraph_id);
        assert_eq!(ext_baseline.list.ops.len(), ext_wired.list.ops.len());
    }

    #[test]
    fn cycle10_task6_with_checkpoint_policies_carries_full_for_named_fn() {
        // Simulate the loader → CompileOptions → WengertExtractor flow:
        // a single fn_name keyed to Full lands in the extractor and
        // apply_checkpoint_policy fires only for that name.
        let interner = Interner::new();
        let mut policies = HashMap::new();
        policies.insert("forward".to_string(), CheckpointPolicy::Full);
        let mut ext = WengertExtractor::new(&interner)
            .with_checkpoint_policies(policies);

        // Inject one intermediate op so stamping has something to flip.
        let v = ext.alloc_var();
        ext.push_op(WengertOp {
            id: 0,
            result: v,
            op: PrimalOp::Relu,
            inputs: vec![],
            saved_for_backward: false,
            checkpointed: false,
        });

        // Applying for a non-keyed fn is a no-op (byte-identity).
        ext.apply_checkpoint_policy("not_forward");
        assert!(!ext.list.ops[0].checkpointed);
        assert_eq!(ext.list.ops.len(), 1);

        // Applying for the keyed fn flips the stamp + emits exactly one
        // PrologueRecompute marker.
        ext.apply_checkpoint_policy("forward");
        assert!(ext.list.ops[0].checkpointed);
        assert_eq!(ext.list.ops.len(), 2);
        assert!(matches!(
            ext.list.ops[1].op,
            PrimalOp::PrologueRecompute { .. }
        ));
    }

    #[test]
    fn cycle10_task5_policy_for_unrelated_fn_is_noop() {
        let interner = Interner::new();
        let mut ext = WengertExtractor::new(&interner);
        let v = ext.alloc_var();
        ext.push_op(WengertOp {
            id: 0,
            result: v,
            op: PrimalOp::Relu,
            inputs: vec![],
            saved_for_backward: false,
            checkpointed: false,
        });

        // Policy set for "other_fn", but we apply for "this_fn".
        let mut policies = HashMap::new();
        policies.insert("other_fn".to_string(), CheckpointPolicy::Full);
        let mut ext = ext.with_checkpoint_policies(policies);
        ext.apply_checkpoint_policy("this_fn");

        assert_eq!(ext.list.ops.len(), 1, "no marker should be emitted");
        assert!(
            !ext.list.ops[0].checkpointed,
            "no stamping for mismatched fn name"
        );
    }
}
