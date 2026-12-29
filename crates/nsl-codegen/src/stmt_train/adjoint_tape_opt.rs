//! Sections 6a–6b.5 of the train block's source-AD arm: the adjoint tape
//! optimizations that run between adjoint generation and the CCR splice —
//! the WRGA backward-live filter (6a), dead-gradient elimination and the
//! bit-exact backward folds (6b: SwiGLU gate pairs, RMSNorm dx + residual,
//! the elementwise-chain fuser and the scalar-immediate sweep, plus the
//! RoPE fold witness count) and the `NSL_CSLA_REPORT` schedule report
//! (6b.5).
//!
//! Moved out of `compile_train_block_inner` (roadmap A1): 120 lines,
//! 4 inputs ([`AdjointTapeOptInputs`]); a pure tape rewrite — no IR
//! is emitted, the adjoint is updated in place. Returns `adjoint_needed`,
//! the trainable parameter-gradient adjoint VarIds, which the driver's
//! P0.2 gradient-integrity guard reuses over the final (post-CCR) tape.
//! The train-block CLIF snapshots (`tests/train_clif_snapshots.rs`) pin
//! the resulting backward tapes.

use std::collections::HashSet;

use crate::compiler::Compiler;
use crate::wengert::VarId;

/// Every binding of `compile_train_block_inner` the tape optimizations
/// read; names are the driver's.
pub(crate) struct AdjointTapeOptInputs<'a> {
    /// The freshly generated adjoint tape; rewritten in place.
    pub(crate) adjoint: &'a mut crate::wengert::WengertList,
    /// The forward extractor (its named parameter VarIds pick the trainable gradients).
    pub(crate) extractor: &'a crate::source_ad::WengertExtractor<'a>,
    /// The adjoint generator (primal → adjoint VarId map).
    pub(crate) generator: &'a crate::source_ad::AdjointGenerator,
    /// The WRGA plan; `Some` carries the backward-live set of the prune pass.
    pub(crate) wrga_plan: &'a Option<crate::wrga::WrgaPlan>,
    /// The forward the adjoint was generated from (the SwiGLU recompute
    /// fold reads its fused ops).
    pub(crate) effective_primal: &'a crate::wengert::WengertList,
    /// The CCR plan, before its splice (`None` without checkpointing).
    pub(crate) ccr_plan: &'a Option<crate::ccr::CcrPlan>,
}

impl Compiler<'_> {
    /// Run the adjoint tape optimizations (see the module header) and
    /// return the trainable parameter-gradient adjoint VarIds.
    pub(crate) fn optimize_adjoint_tape(&self, inputs: AdjointTapeOptInputs<'_>) -> HashSet<VarId> {
        let AdjointTapeOptInputs {
            adjoint,
            extractor,
            generator,
            wrga_plan,
            effective_primal,
            ccr_plan,
        } = inputs;

        // 6a. (removed) The WRGA backward-live filter used to run here and
        // drop every adjoint op outside the WRGA prune pass's live set.
        // That set is built by matching `@wrga` patterns against parameter
        // names, and for `mode = manual` and `mode = hybrid` the patterns
        // (`Class.field`, a bare layer prefix) never match an instance path
        // (`m.b1.wq`): the set came out empty, every adjoint op was
        // dropped, and the train block ran to completion having trained
        // nothing, under source AD only -- tape AD ignored the mode and
        // trained everything. Where the set was right the filter was
        // redundant with step 6b, which prunes to the parameters `@freeze`
        // leaves trainable. So 6b alone decides, in both AD modes; the WRGA
        // plan's live set remains in its report.
        let _ = wrga_plan;

        // 6b. Dead gradient elimination: prune adjoint ops not needed
        // by any parameter gradient. This removes ghost VarId chains
        // from non-differentiable ops (shape, subscript, list) that
        // would cascade skip in the lowerer.
        //
        // `adjoint_needed` (the trainable parameter-gradient adjoint
        // VarIds) is hoisted here so the P0.2 gradient-integrity guard
        // below can reuse it to classify LIVE vs dead/ghost adjoint ops
        // over the FINAL (post-CCR) op list.
        let adjoint_needed: HashSet<VarId> = {
            let named_params = extractor.named_param_var_ids();
            named_params
                .iter()
                .filter(|(name, _)| self.is_trainable_param_name(name))
                .filter_map(|(_, vid)| generator.adjoint_of(*vid))
                .collect()
        };
        if !adjoint_needed.is_empty() {
            adjoint.ops =
                crate::source_ad::eliminate_dead_gradients(&adjoint.ops, &adjoint_needed);
        }
        let shape_elided = elide_identity_shape_ops(&mut adjoint.ops, &adjoint_needed);
        if shape_elided > 0 {
            nsl_log::nsl_log!(
                INFO,
                "fuse",
                "[fuse] adjoint identity shape ops elided: {shape_elided}"
            );
        }
        // P5 item 20 slice B: fuse SwiGLU gate-gradient pairs
        // (bit-exact — see fuse_swiglu_gate_backward).
        let swiglu_fused = crate::source_ad::fuse_swiglu_gate_backward(&mut adjoint.ops, &adjoint_needed);
        if swiglu_fused > 0 {
            nsl_log::nsl_log!(INFO, "fuse", "[fuse] swiglu gate-backward pairs: {swiglu_fused}");
        }
        // The SwiGLU fusion, step 2: where CCR recomputes a fused
        // `swiglu` value only for the down projection's weight gradient,
        // the backward's adjoint launch produces it instead (see
        // `fuse_swiglu_recompute_into_backward`). Only where CCR will serve
        // the remaining shape read with a stub (segment-end frees), will not
        // flip the value back to a save (no byte budget), and does not
        // partition this tape by position (`--layerwise-accum`).
        if let Some(plan) = ccr_plan
            && self.ccr_frees_per_segment()
            && self.compile_options.checkpoint.budget_mib.is_none()
            && !self.compile_options.train.layerwise_accum
        {
            let mut fresh = effective_primal
                .ops
                .iter()
                .chain(adjoint.ops.iter())
                .flat_map(|o| std::iter::once(o.result).chain(o.inputs.iter().copied()))
                .max()
                .map_or(0, |m| m + 1);
            // Only a victim CCR may free: a shape read of any other is still
            // served by a clone (`ccr::backward_reads`), and the fold would then
            // compute `p` twice.
            let foldable: HashSet<VarId> = plan.recompute.intersection(&plan.free_eligible).copied().collect();
            let folded = crate::source_ad::fuse_swiglu_recompute_into_backward(
                adjoint,
                effective_primal,
                &foldable,
                &mut fresh,
            );
            if folded > 0 {
                nsl_log::nsl_log!(INFO, "fuse", "[fuse] swiglu recompute folded into the backward: {folded}");
            }
        }
        // P5 slice C: fold residual-gradient accumulates into fused
        // RMSNorm dx ops (bit-exact; no-op unless
        // --fuse-rmsnorm-backward emitted them).
        let norm_res_folds =
            crate::source_ad::fuse_rmsnorm_dx_residual(&mut adjoint.ops, &adjoint_needed);
        if norm_res_folds > 0 {
            nsl_log::nsl_log!(INFO, "fuse", "[fuse] rmsnorm dx+residual folds: {norm_res_folds}");
        }
        // Round-2 item 6: a value's input gradients from several GEMMs (x -> q, k, v;
        // x -> gate, up) summed by GEMM accumulation (beta = 1) instead of separate
        // outputs and add kernels. Before the elementwise-chain fuser, which would
        // otherwise claim the adds.
        let params: HashSet<VarId> = effective_primal
            .ops
            .iter()
            .chain(adjoint.ops.iter())
            .filter(|o| matches!(o.op, crate::wengert::PrimalOp::Param(_)))
            .map(|o| o.result)
            .collect();
        let dgrad_accs =
            crate::source_ad::fuse_dgrad_accumulate(&mut adjoint.ops, &adjoint_needed, &params);
        if dgrad_accs > 0 {
            nsl_log::nsl_log!(INFO, "fuse", "[fuse] dgrad accumulations: {dgrad_accs}");
        }
        // MFU campaign C2: the RoPE backward fold is generation-time
        // (rotate_half_neg emitted instead of rotate_half + Neg);
        // count the ops here so gates have an anti-vacuity witness.
        let rope_folds = adjoint
            .ops
            .iter()
            .filter(|op| {
                matches!(&op.op,
                    crate::wengert::PrimalOp::Passthrough(n) if n == "rotate_half_neg")
            })
            .count();
        if rope_folds > 0 {
            nsl_log::nsl_log!(INFO, "fuse", "[fuse] rope backward folds: {rope_folds}");
        }
        // MFU campaign C3: generic elementwise-chain fusion + the
        // standalone scalar-immediate sweep. Chain fuser first so
        // chains absorb Constants as immediates; the sweep catches
        // standalone leftovers (reversed order would turn const
        // sites into Passthrough barriers and starve chains). Runs
        // after the specialized folds above so they claim their
        // better patterns first; skipped under --layerwise-accum
        // (the CSLA range partition is positional over this tape —
        // v1 defers, see ew_chain_fusion module docs).
        if !self.compile_options.train.layerwise_accum {
            let ew_stats = crate::ew_chain_fusion::run_backward_ew_fusion(
                &mut adjoint.ops,
                &adjoint_needed,
                &adjoint.var_types,
            );
            if ew_stats.chains > 0 {
                nsl_log::nsl_log!(INFO, "fuse", 
                    "[fuse] elementwise backward chains: {} ({} device ops elided, \
                     {} reduces absorbed, {} imms baked)",
                    ew_stats.chains,
                    ew_stats.device_ops_elided,
                    ew_stats.reduces_absorbed,
                    ew_stats.imms_baked
                );
            }
            let scalar_imms = crate::ew_chain_fusion::rewrite_scalar_immediates(
                &mut adjoint.ops,
                &adjoint_needed,
                &adjoint.var_types,
            );
            if scalar_imms > 0 {
                nsl_log::nsl_log!(INFO, "fuse", "[fuse] scalar immediates: {scalar_imms}");
            }
            if (ew_stats.chains > 0 || scalar_imms > 0)
                && std::env::var("NSL_PROFILE_ADJOINT").is_ok()
            {
                nsl_log::nsl_log!(INFO, "adjoint-profile", 
                    "[adjoint-profile] post-fusion: {} backward ops:",
                    adjoint.ops.len()
                );
                for (k, c) in crate::ew_chain_fusion::histogram(&adjoint.ops) {
                    nsl_log::nsl_log!(INFO, "adjoint-profile", "[adjoint-profile]   {c:>5}  {k}");
                }
            }
        } else {
            nsl_log::nsl_log!(WARN, "fuse", "[fuse] elementwise backward fusion skipped (--layerwise-accum)");
        }

        // 6b.5 CSLA (Milestone B): report the layerwise-accumulation
        // schedule when NSL_CSLA_REPORT=1. Pure analysis over the final
        // adjoint — no codegen change. Element counts are left
        // unquantified here (Stage-2 wires the memory planner's shapes);
        // the layer grouping + tied/cross-layer classification is the
        // correctness-relevant part.
        if std::env::var("NSL_CSLA_REPORT").ok().as_deref() == Some("1") {
            let params: Vec<(String, crate::wengert::VarId)> = extractor
                .named_param_var_ids()
                .iter()
                .filter(|(name, _)| self.is_trainable_param_name(name))
                .map(|(n, v)| (n.clone(), *v))
                .collect();
            let plan = crate::layerwise::analyze(adjoint, &params, &|_| None);
            nsl_log::nsl_log!(INFO, "csla", "[csla]\n{}", plan.render_report("  "));
        }

        adjoint_needed
    }
}

/// Elide 1-input adjoint-only `PrimalOp::Reshape` and `PrimalOp::Broadcast`
/// identity clones by copy-propagating `remap[op.result] = remap[op.inputs[0]]`.
///
/// Both variants lower in `wengert_lower.rs` to `nsl_tensor_clone(inputs[0])`
/// with no shape transformation (NSL `.reshape` lowers through
/// `Passthrough("reshape")` and elementwise ops broadcast implicitly). Running
/// this immediately after `eliminate_dead_gradients` — before CCR splice,
/// `ccr_adjoint_frees`, and `StoragePlanPass` — drops redundant runtime clones
/// while letting liveness and arena passes see the true source `VarId`.
///
/// Any `op.result` listed in `param_adj_set` is preserved so trainable
/// parameter-gradient leaves retain their `VarId` identity and independent
/// tensor ownership (avoiding missing `var_map` entries or UAF).
///
/// Note: the `NSL_ELIDE_ADJOINT_CLONES=0` kill-switch hooks in here in Wave 2B
/// once registered in `nsl-env/src/registry.rs`.
pub(crate) fn elide_identity_shape_ops(
    ops: &mut Vec<crate::wengert::WengertOp>,
    param_adj_set: &HashSet<VarId>,
) -> usize {
    crate::wengert::assert_ids_in_space(
        ops,
        crate::wengert::IdSpace::Adjoint,
        "stmt_train::adjoint_tape_opt::elide_identity_shape_ops (argument)",
    );
    debug_assert!(
        !ops.iter()
            .any(|op| matches!(op.op, crate::wengert::PrimalOp::FreeTensor)),
        "elide_identity_shape_ops must run before free insertion"
    );

    let mut remap: std::collections::HashMap<VarId, VarId> = std::collections::HashMap::new();
    let mut elided = 0usize;

    let old_ops = std::mem::take(ops);
    ops.reserve(old_ops.len());

    for mut op in old_ops {
        for inp in &mut op.inputs {
            if let Some(&mapped) = remap.get(inp) {
                *inp = mapped;
            }
        }
        match &mut op.op {
            crate::wengert::PrimalOp::LayerNorm {
                eps: crate::wengert::NormEps::Var(v),
            }
            | crate::wengert::PrimalOp::RMSNorm {
                eps: crate::wengert::NormEps::Var(v),
            } => {
                if let Some(&mapped) = remap.get(v) {
                    *v = mapped;
                }
            }
            _ => {}
        }

        let is_identity_shape = matches!(
            op.op,
            crate::wengert::PrimalOp::Reshape { .. } | crate::wengert::PrimalOp::Broadcast
        ) && op.inputs.len() == 1;

        if is_identity_shape
            && !param_adj_set.contains(&op.result)
            && op.inputs[0] != op.result
        {
            // Inputs were rewritten above, so `op.inputs[0]` already points to
            // the transitive root for chained identity ops.
            remap.insert(op.result, op.inputs[0]);
            elided += 1;
            continue;
        }

        ops.push(op);
    }

    if elided > 0 {
        crate::wengert::renumber_adjoint_ops(ops);
    }
    elided
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wengert::{IdSpace, PrimalOp, WengertOp, adjoint_op_id, assert_ids_in_space};

    fn adj_op(idx: usize, result: VarId, op: PrimalOp, inputs: Vec<VarId>) -> WengertOp {
        WengertOp {
            id: adjoint_op_id(idx),
            result,
            op,
            inputs,
            saved_for_backward: false,
            checkpointed: false,
        }
    }

    #[test]
    fn elides_single_reshape_and_broadcast_and_rewrites_consumers() {
        let mut ops = vec![
            adj_op(0, 10, PrimalOp::Mean { dim: Some(0) }, vec![1]),
            adj_op(1, 11, PrimalOp::Broadcast, vec![10]),
            adj_op(2, 12, PrimalOp::Reshape { target_ndim: 2 }, vec![11]),
            adj_op(3, 13, PrimalOp::Sub, vec![2, 12]),
            adj_op(4, 14, PrimalOp::Mul, vec![13, 11]),
        ];
        let param_adj_set: HashSet<VarId> = [14].into_iter().collect();

        let elided = elide_identity_shape_ops(&mut ops, &param_adj_set);

        assert_eq!(elided, 2, "both Broadcast and Reshape should be elided");
        assert_eq!(ops.len(), 3);
        assert_eq!(ops[0].result, 10);
        assert_eq!(ops[1].result, 13);
        assert_eq!(ops[1].inputs, vec![2, 10], "Sub consumer reads transitive source 10");
        assert_eq!(ops[2].result, 14);
        assert_eq!(ops[2].inputs, vec![13, 10], "Mul consumer reads source 10");
        assert_ids_in_space(&ops, IdSpace::Adjoint, "elide_identity_shape_ops unit test");
        assert_eq!(ops[0].id, adjoint_op_id(0));
        assert_eq!(ops[1].id, adjoint_op_id(1));
        assert_eq!(ops[2].id, adjoint_op_id(2));
    }

    #[test]
    fn elides_long_chain_of_identity_ops_transitively() {
        let mut ops = vec![
            adj_op(0, 20, PrimalOp::Broadcast, vec![5]),
            adj_op(1, 21, PrimalOp::Reshape { target_ndim: 0 }, vec![20]),
            adj_op(2, 22, PrimalOp::Broadcast, vec![21]),
            adj_op(3, 23, PrimalOp::Reshape { target_ndim: 3 }, vec![22]),
            adj_op(4, 24, PrimalOp::Add, vec![23, 6]),
        ];
        let param_adj_set: HashSet<VarId> = [24].into_iter().collect();

        let elided = elide_identity_shape_ops(&mut ops, &param_adj_set);

        assert_eq!(elided, 4);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].result, 24);
        assert_eq!(ops[0].inputs, vec![5, 6], "primal VarId 5 propagated through 4-op chain");
    }

    #[test]
    fn preserves_param_adj_set_leaves_while_rewriting_their_inputs() {
        let mut ops = vec![
            // Intermediate Broadcast (NOT a param leaf) -> should be elided.
            adj_op(0, 30, PrimalOp::Broadcast, vec![7]),
            // Distinct param-gradient leaves -> MUST NOT be elided so each
            // parameter keeps its own VarId and independent tensor ownership.
            adj_op(1, 31, PrimalOp::Reshape { target_ndim: 1 }, vec![30]),
            adj_op(2, 32, PrimalOp::Broadcast, vec![30]),
            // Consumer reading a preserved leaf still sees leaf 31 (not 7).
            adj_op(3, 33, PrimalOp::Add, vec![31, 32]),
        ];
        let param_adj_set: HashSet<VarId> = [31, 32].into_iter().collect();

        let elided = elide_identity_shape_ops(&mut ops, &param_adj_set);

        assert_eq!(elided, 1, "only non-leaf intermediate 30 should be elided");
        assert_eq!(ops.len(), 3);
        assert_eq!(ops[0].result, 31);
        assert_eq!(ops[0].inputs, vec![7], "preserved leaf 31 has its input rewritten 30 -> 7");
        assert_eq!(ops[1].result, 32);
        assert_eq!(ops[1].inputs, vec![7], "preserved leaf 32 has its input rewritten 30 -> 7");
        assert_eq!(ops[2].result, 33);
        assert_eq!(ops[2].inputs, vec![31, 32], "preserved leaves keep their identity");
    }

    #[test]
    fn does_not_touch_passthrough_reshape_or_non_unary_ops() {
        let mut ops = vec![
            adj_op(0, 40, PrimalOp::Passthrough("reshape".to_string()), vec![1, 2]),
            adj_op(1, 41, PrimalOp::Reshape { target_ndim: 2 }, vec![40, 2]),
            adj_op(2, 42, PrimalOp::Add, vec![40, 41]),
        ];
        let param_adj_set: HashSet<VarId> = [42].into_iter().collect();

        let elided = elide_identity_shape_ops(&mut ops, &param_adj_set);

        assert_eq!(elided, 0, "Passthrough(\"reshape\") and non-1-input ops must not be elided");
        assert_eq!(ops.len(), 3);
    }
}
