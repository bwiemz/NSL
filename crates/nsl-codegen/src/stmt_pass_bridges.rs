//! The pass bridges the train-block driver calls into: `invoke_wrga_if_enabled`,
//! `invoke_cpdt_if_enabled` and `invoke_csha_if_enabled`, plus the CPDT
//! stale-plan test knob they share. Each builds a pass input from the state
//! stashed on the `Compiler` (decorator configs, the WGGO applied plan, the
//! cluster topology), runs the pass, records its disposition on the pass
//! trace and publishes the product on the bus. Moved whole out of `stmt.rs`
//! (roadmap A1); the driver sites are `stmt_train/driver.rs`,
//! `stmt_train/plan_wrga_cpdt.rs` and `stmt_train/plan_csha_prune.rs`.

use crate::error::CodegenError;
#[cfg(feature = "experimental-cpdt")]
use crate::stmt::adamw_from_train_block;

/// Task 4: WRGA bridge — build a `WrgaInput` from decorator configs stashed on
/// the Compiler and run `wrga::run` against the primal Wengert list.
///
/// Returns `None` when WRGA is disabled (`wrga_inputs == None`) or when all
/// three decorator sets (`wrga`, `freeze`, `adapter`) are empty.  In that case
/// callers fall back to the unpruned primal/adjoint lists — this matches the
/// Task 5 sanity expectation that an empty `WrgaInputs` is a no-op.
///
/// When a plan is produced, it is published to `compiler.bus.wrga_plan` for
/// later observability (`nsl check --wrga-report`).
/// CPDT driver bridge — mirrors `invoke_wrga_if_enabled`. Builds a `CpdtInput`
/// from the WGGO `AppliedPlan` (when one exists), the optional `@train` block
/// (for AdamW hyperparameters), and the cluster topology stashed on the
/// Compiler, then stores the resulting plan on the `cpdt_plan` bus channel.
///
/// `applied_plan: None` is the weights-only path: the precision plan — the
/// only CPDT product the moment consult reads — is a pure function of the
/// WeightMap (`cpdt::run` step 4 never touches the applied plan), so blocks
/// that get no WGGO plan (distill's synthetic train block, loop-bound train
/// blocks) can still type their optimizer moments from CPDT. The plan-derived
/// inputs degrade explicitly: the ZeRO/comm halves see an empty cost model,
/// the shard recommendation is absent, and the weight-map/plan cross-check
/// has no layers to check.
///
/// No-op when `compiler.cpdt_mode == CpdtMode::Off` or when no cluster is
/// configured.
/// The staleness-refusal test knob, parsed in ONE place: both the
/// pre-plan-path re-arbitration and the weights-only re-check honor it,
/// and a drifted parse between the two arms would make one refusal
/// gate-testable and the other silently not.
#[cfg(feature = "experimental-cpdt")]
pub(crate) fn cpdt_forced_stale_plan() -> bool {
    std::env::var("NSL_CPDT_FORCE_STALE_PLAN")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Plan CPDT for one train block and publish the plan on the bus. `Err` is
/// a compile failure — today only the weight-map validation refusal, which
/// the CLI renders and exits on; every "CPDT does not apply here" outcome
/// is a typed decline on the pass trace and `Ok(())`.
pub(crate) fn invoke_cpdt_if_enabled(
    compiler: &mut crate::compiler::Compiler,
    applied_plan: Option<&crate::wggo_apply::AppliedPlan>,
    train_block: Option<&nsl_ast::block::TrainBlock>,
) -> Result<(), CodegenError> {
    // Experimental subsystem (CPDT). Compiled in by default; a build that opts
    // out (`--no-default-features` without `experimental-cpdt`) turns CPDT
    // planning into a no-op here. See STATUS.md / docs/architecture/.
    #[cfg(not(feature = "experimental-cpdt"))]
    {
        let _ = (applied_plan, train_block);
        // Milestone A: a build compiled without the feature cannot honour a
        // CPDT request — say so as a typed decline instead of a silent no-op,
        // or the activation reconciler reports the request as silently inert
        // with no way for the user to tell why.
        // Record unconditionally: `@cpdt(mode = off)` maps to CpdtMode::Off,
        // so gating the record on mode != Off left exactly that request
        // unanswered on feature-stripped builds (review finding). ModeOff is
        // the honest reason when off was requested-or-default; FeatureDisabled
        // when the request wanted CPDT active.
        crate::pass_trace::record("CPDT");
        crate::pass_trace::record_disposition(
            "CPDT",
            crate::pass_trace::PassDisposition::Declined {
                reason: if compiler.cpdt_mode == crate::cpdt::CpdtMode::Off {
                    crate::pass_trace::DeclineReason::ModeOff
                } else {
                    crate::pass_trace::DeclineReason::FeatureDisabled(
                        "this nsl was built without the experimental-cpdt feature",
                    )
                },
            },
        );
        return Ok(());
    }
    #[cfg(feature = "experimental-cpdt")]
    {
        return invoke_cpdt_if_enabled_impl(compiler, applied_plan, train_block);
    }
}

#[cfg(feature = "experimental-cpdt")]
fn invoke_cpdt_if_enabled_impl(
    compiler: &mut crate::compiler::Compiler,
    applied_plan: Option<&crate::wggo_apply::AppliedPlan>,
    train_block: Option<&nsl_ast::block::TrainBlock>,
) -> Result<(), CodegenError> {
    use crate::cpdt::{CpdtInput, CpdtMode, run as cpdt_run};
    use crate::cpdt_expert::ExpertConfig;
    use crate::cpdt_joint::JointConfig;
    use crate::cpdt_tier_apply::{compute_tier_agreement, plan_map_noweights, PrecisionConfig};
    use crate::cpdt_zero::ModelSize;
    use crate::wggo_overrides::WggoOverrides;

    // Milestone A: these two early returns were SILENT — `cpdt::run` records
    // the pass's dispositions, but neither exit ever reaches it, so a compile
    // that requested CPDT (flag or decorator) and got nothing looked exactly
    // like one that never asked. Record here, at the decision, mirroring
    // FASE's mode-off recording. `record` first: disposition presupposes it.
    if compiler.cpdt_mode == CpdtMode::Off {
        crate::pass_trace::record("CPDT");
        crate::pass_trace::record_disposition(
            "CPDT",
            crate::pass_trace::PassDisposition::Declined {
                reason: crate::pass_trace::DeclineReason::ModeOff,
            },
        );
        return Ok(());
    }
    let Some(cluster) = compiler.cpdt_cluster.clone() else {
        // Reachable from source alone: `@cpdt(mode = full)` with no cluster
        // argument and no CLI cluster flags leaves `cpdt_cluster` None.
        crate::pass_trace::record("CPDT");
        crate::pass_trace::record_disposition(
            "CPDT",
            crate::pass_trace::PassDisposition::Declined {
                reason: crate::pass_trace::DeclineReason::PreconditionViolated(
                    "no cluster specification — pass --cpdt-num-gpus or give \
                     @cpdt a cluster argument",
                ),
            },
        );
        return Ok(());
    };

    // Weights-only path: an absent plan contributes an empty override set and
    // an empty cost model. `ModelSize::from_applied_plan` on the default
    // (layerless) plan yields empty per-layer vectors, which every consumer
    // treats as a zero-size model rather than an error.
    let overrides = applied_plan.map(WggoOverrides::from_applied);
    let mut model = match applied_plan {
        Some(p) => ModelSize::from_applied_plan(p),
        None => ModelSize::from_applied_plan(&crate::wggo_apply::AppliedPlan::default()),
    };
    // Cost-model audit finding 3: tell the ZeRO evaluator whether
    // @checkpoint(policy=...) activation checkpointing is active for this
    // compile (non-empty checkpoint_policies map). Without it the evaluator
    // charges the full sequential live-set (sum of per-layer activations);
    // with it, a documented checkpoint-aware estimate.
    //
    // Granularity caveat: checkpoint_policies is per-FUNCTION while this
    // flag is per-MODEL — a single checkpointed helper flips the whole
    // model to the sqrt-style estimate, under-charging any layers that are
    // NOT actually checkpointed. The estimate is clamped to the
    // no-checkpoint sum so the optimism is bounded; a per-layer coverage
    // blend needs a layer->function map that AppliedPlan does not carry.
    // P1.7 --training-reference: report no checkpointing in the memory estimate,
    // matching codegen (which ignores @checkpoint decorators in that mode).
    model.activation_checkpointing = !compiler.compile_options.diagnostics.training_reference
        && !compiler.compile_options.checkpoint.policies.is_empty();
    // Micro-batches per optimizer step: the plan's compute times are per
    // micro-batch, and sharded parameters are gathered once per micro-batch.
    model.micro_batches_per_step = train_block
        .and_then(|t| train_block_grad_accumulation(&compiler.arena, t, compiler.interner))
        .unwrap_or(1);
    let adamw = adamw_from_train_block(&compiler.arena, train_block, compiler.interner);

    // Phase 1 weight-aware CPDT: the compiler holds a WeightMap loaded from
    // the CLI's --weights flag. Thread it into the CpdtInput so plan_map
    // runs on real weights.
    let weight_map_ref = compiler.features.weight_map.as_ref();

    // Phase 1 opt-out: `@cpdt(weight_aware=false)` suppresses the weight-aware
    // path entirely. Shadowing `weight_map_ref` to `None` here propagates
    // through every downstream guard:
    //   * plan_map in cpdt::run receives None → returns PrecisionPlan::default().
    //   * tier-agreement diagnostic + CPDT_CALIB_K warning gate on
    //     `weights_present` (derived from weight_map_ref.is_some()) → skipped.
    //   * validate (when PR #90 merges) gates on `if let Some(wm) = weight_map_ref`
    //     → skipped.
    // Design: docs/superpowers/specs/2026-04-20-cpdt-weight-aware-opt-out-design.md.
    let weight_map_ref = if compiler.cpdt_weight_aware {
        weight_map_ref
    } else {
        None
    };

    let weights_present = weight_map_ref.is_some();
    // The number of blocks decides which block is the last one (the first
    // and last are held at full precision) and which sit next to them. It
    // is the model's, counted from the train block's own parameters; the
    // planner used to assume 8, so on a 12-block model block 7 was pinned
    // as "last" and block 11 was treated as a middle block.
    let precision_cfg = match train_block_layer_count(compiler, train_block, applied_plan) {
        Some(n_layers) => PrecisionConfig {
            n_layers,
            ..PrecisionConfig::default()
        },
        None => {
            if weights_present && compiler.cpdt_mode == CpdtMode::Full {
                nsl_log::nsl_log!(WARN, "cpdt",
                    "[cpdt] the number of blocks in this train block's model could not be \
                     determined; no block is treated as first or last, so only embeddings \
                     and norms are held at full moment precision by position."
                );
            }
            PrecisionConfig {
                n_layers: 0,
                ..PrecisionConfig::default()
            }
        }
    };

    // Phase 1 weight-map validation: when weights + CpdtMode::Full, verify
    // every hierarchical AppliedPlan layer has matching tensors in the
    // WeightMap. Fails fast with an aggregated error naming all missing
    // layers plus a WeightMap-prefix summary. Catches "wrong checkpoint
    // entirely" at plan-time rather than letting CPDT produce corrupt tier
    // assignments for downstream consumers. See
    // docs/superpowers/specs/2026-04-20-cpdt-validate-body-design.md.
    // On the weights-only path there is no plan to validate the WeightMap
    // against — `validate` iterates the plan's layers, so an empty plan would
    // vacuously pass; skipping is the same answer stated honestly.
    if let (Some(wm), Some(plan_for_validation)) = (weight_map_ref, applied_plan)
        && compiler.cpdt_mode == CpdtMode::Full
        && let Err(e) = crate::cpdt_sensitivity::validate(wm, plan_for_validation)
    {
        // KNOWN LIMIT: on the pre-plan offer (compile_train_block),
        // `applied_plan` is the pre-pass's — a plan the fingerprint
        // check has not yet accepted. A checkpoint that would
        // validate against the fresh in-place replan can therefore
        // die here on the stale one; say so, because a validation
        // error that names the wrong plan generation sends the user
        // at the wrong artifact.
        let mut err = CodegenError::new(e.to_string()).with_note(
            "checked against the WGGO plan available at this point — \
                     the pre-pass offer when one exists; if the graph changed \
                     since the pre-pass, recompile so it regenerates",
        );
        if let Some(train) = train_block {
            // The header's `model = …`, not the whole block: the
            // refusal is about that model's weights.
            err = err.with_span(crate::wggo_prepass::model_arg_span(
                &compiler.arena,
                train,
                compiler.interner,
            ));
        }
        return Err(err);
    }

    let input = CpdtInput {
        mode: compiler.cpdt_mode,
        model,
        cluster,
        weights: weight_map_ref,
        precision_cfg: precision_cfg.clone(),
        adamw,
        moe_shape: None,
        moe_router: None,
        moe_roofline_slack: 0.0,
        expert_cfg: ExpertConfig::default(),
        joint_cfg: JointConfig::default(),
        wggo_recommended_shard: overrides.as_ref().and_then(|o| o.min_shard_factor()),
    };

    let mut plan = cpdt_run(input);
    plan.planned_without_wggo = applied_plan.is_none();
    // The stage the program will actually run; the report prints it beside
    // the planner's recommendation, which nothing applies.
    plan.applied_zero_stage = compiler.features.zero_stage.filter(|&s| s >= 1);

    // Say which capacity CPDT planned in. The precision half, when one was
    // built at all, is fully valid (it never reads the applied plan); the
    // ZeRO/comm halves ran over an empty cost model and their numbers
    // describe a zero-size model. Do not claim a weight-derived precision
    // plan on configurations that build none (zero_only mode, or the
    // @cpdt(weight_aware=false) opt-out) — the review caught the first
    // wording overclaiming exactly that.
    if applied_plan.is_none() {
        if compiler.cpdt_mode == CpdtMode::Full && weights_present {
            nsl_log::nsl_log!(WARN, "cpdt", 
                "[cpdt] planned without a WGGO plan for this block \
                 (weights-only): optimizer-moment precision derives from \
                 the weight map; the ZeRO/comm halves saw an empty cost \
                 model."
            );
        } else {
            nsl_log::nsl_log!(WARN, "cpdt", 
                "[cpdt] planned without a WGGO plan for this block: the \
                 ZeRO/comm halves saw an empty cost model, and this \
                 configuration builds no per-param precision plan (mode \
                 {} / weight-aware {}).",
                compiler.cpdt_mode.as_str(),
                compiler.cpdt_weight_aware,
            );
        }
    }

    // Tier-agreement diagnostic requires a populated precision plan, which
    // cpdt::run only builds under CpdtMode::Full. Under ZeroOnly the precision
    // field is default-empty regardless of whether weights were supplied, so
    // gating only on `weights_present` would emit a meaningless 100% / 0-of-0
    // line. Tie the diagnostic to the mode that actually exercises the scorer.
    let precision_plan_built = compiler.cpdt_mode == CpdtMode::Full;

    if weights_present && precision_plan_built
        && let Some(wm) = weight_map_ref
    {
        let plan_nw = plan_map_noweights(wm, &precision_cfg);
        let (agree_layers, total_layers, agree_params, total_params) =
            compute_tier_agreement(&plan.precision, &plan_nw);
        let layer_pct = if total_layers == 0 {
            100.0
        } else {
            100.0 * agree_layers as f64 / total_layers as f64
        };
        let param_pct = if total_params == 0 {
            100.0
        } else {
            100.0 * agree_params as f64 / total_params as f64
        };
        nsl_log::nsl_log!(INFO, "cpdt", 
            "[cpdt] weight-aware tier agreement: {:.2}% ({}/{} layers, \
                 parameter-weighted {:.2}%)",
            layer_pct, agree_layers, total_layers, param_pct,
        );
        if param_pct < 95.0 {
            nsl_log::nsl_log!(WARN, "codegen", 
                "warning: weight-aware tier agreement below 95% (parameter-weighted \
                     {:.2}%). This may indicate that the calibration constants do not fit \
                     this weight distribution well. Phase 2's spectral factor + sidecar \
                     cache narrow this gap; see docs/superpowers/specs/\
                     2026-04-18-cpdt-weight-aware-phase2-stub.md.",
                param_pct
            );
        }

        if let Ok(val) = std::env::var("CPDT_CALIB_K") {
            nsl_log::nsl_log!(WARN, "codegen", 
                "warning: CPDT_CALIB_K={val} is set but ignored. Weights are present, \
                     so the computed gradient_magnitude_est is authoritative. If CPDT_CALIB_K \
                     is vestigial in your shell, you can unset it to silence this warning."
            );
        }
    }

    // Publish to the CLI-owned output slot (if any) so `nsl build` can
    // render the plan after compile returns without threading it through
    // every entry-point's return tuple.
    if let Some(slot) = compiler.compile_options.cpdt.plan_out.as_ref()
        && let Ok(mut guard) = slot.lock()
    {
        *guard = Some(plan.clone());
    }
    compiler.bus.publish_cpdt_plan(plan);
    Ok(())
}

/// The number of repeated blocks in the model a train block trains: one more
/// than the highest `blocks.N` / `layers.N` / `h.N` index among the model's
/// tensor parameters.
///
/// The parameters are enumerated from the model's type (the same walk that
/// builds the runtime parameter list). When the model's type cannot be
/// resolved here, the WGGO plan's layer names, which come from the same
/// parameters, are used. `None` when neither names a block.
#[cfg(feature = "experimental-cpdt")]
fn train_block_layer_count(
    compiler: &crate::compiler::Compiler,
    train_block: Option<&nsl_ast::block::TrainBlock>,
    applied_plan: Option<&crate::wggo_apply::AppliedPlan>,
) -> Option<u32> {
    let from_model = train_block
        .and_then(|train| train_block_param_paths(compiler, train))
        .and_then(|paths| crate::cpdt_sensitivity::layer_count(paths.iter().map(String::as_str)));
    from_model.or_else(|| {
        let plan = applied_plan?;
        // A layer name is a bare prefix (`blocks.3`); `layer_count` reads
        // the index of a parameter path, so give it one.
        let names: Vec<String> = plan
            .layers
            .iter()
            .map(|l| format!("{}.w", l.layer_name))
            .collect();
        crate::cpdt_sensitivity::layer_count(names.iter().map(String::as_str))
    })
}

/// The trained tensor parameters of the model a train block names in its
/// header, as `<model variable>.<field path>`: the walk that builds the
/// runtime parameter list. `None` when the header's `model` is not a plain
/// variable or its type cannot be resolved here.
#[cfg(feature = "experimental-cpdt")]
pub(crate) fn train_block_param_paths(
    compiler: &crate::compiler::Compiler,
    train: &nsl_ast::block::TrainBlock,
) -> Option<Vec<String>> {
    use nsl_semantic::types::Type;
    let arg = compiler
        .arena
        .args(train.config)
        .iter()
        .find(|a| a.name.is_some_and(|n| compiler.resolve_sym(n) == "model"))?;
    let nsl_ast::expr::ExprKind::Ident(sym) = *compiler.arena.expr_kind(arg.value) else {
        return None;
    };
    let type_name = compiler
        .models
        .model_var_types
        .get(&sym)
        .cloned()
        .or_else(|| match compiler.type_map.get(&compiler.arena.expr_id(arg.value)) {
            Some(Type::Model { name, .. }) | Some(Type::Struct { name, .. }) => {
                Some(compiler.resolve_sym(*name).to_string())
            }
            _ => None,
        })?;
    let var_name = compiler.resolve_sym(sym).to_string();
    Some(compiler.enumerate_model_tensor_paths(&var_name, &type_name))
}

/// `grad_accumulation = N` from a train block's header, when it is an
/// integer literal of at least 1.
#[cfg(feature = "experimental-cpdt")]
fn train_block_grad_accumulation(
    arena: &nsl_ast::arena::AstArena,
    train: &nsl_ast::block::TrainBlock,
    interner: &nsl_lexer::Interner,
) -> Option<u32> {
    arena.args(train.config).iter().find_map(|arg| {
        let name = arg.name.and_then(|n| interner.resolve(n.0))?;
        if name != "grad_accumulation" {
            return None;
        }
        match *arena.expr_kind(arg.value) {
            nsl_ast::expr::ExprKind::IntLiteral(n) if n >= 1 => u32::try_from(n).ok(),
            _ => None,
        }
    })
}

pub(crate) fn invoke_wrga_if_enabled(
    compiler: &mut crate::compiler::Compiler,
    list: &crate::wengert::WengertTape,
) -> Result<Option<crate::wrga::WrgaPlan>, CodegenError> {
    // Experimental subsystem (WRGA). Compiled in by default; a build that opts
    // out (`--no-default-features` without `experimental-wrga`) turns WRGA
    // adapter/freeze codegen into a no-op here. See STATUS.md / docs/architecture/.
    #[cfg(not(feature = "experimental-wrga"))]
    {
        let _ = (compiler, list);
        return Ok(None);
    }
    #[cfg(feature = "experimental-wrga")]
    {
        return invoke_wrga_if_enabled_impl(compiler, list);
    }
}

#[cfg(feature = "experimental-wrga")]
fn invoke_wrga_if_enabled_impl(
    compiler: &mut crate::compiler::Compiler,
    list: &crate::wengert::WengertTape,
) -> Result<Option<crate::wrga::WrgaPlan>, CodegenError> {
    let Some(inputs) = compiler.wrga_inputs.as_ref() else {
        return Ok(None);
    };
    if inputs.wrga.is_empty() && inputs.freeze.is_empty() && inputs.adapter.is_empty() {
        return Ok(None);
    }

    let mode = inputs
        .wrga
        .first()
        .map(|c| c.mode)
        .unwrap_or(nsl_ast::block::WrgaMode::Auto);

    // `WrgaInput` takes a "trainable" allowlist. With an `@freeze`, it is
    // every parameter of the Wengert list that `is_frozen_param_path` does not
    // freeze: the same predicate that keeps a frozen parameter out of the
    // train block's param_list, so WRGA's analysis and the training agree.
    let mut trainable_owned: Vec<String> = Vec::new();
    if inputs.freeze.is_empty() {
        // No freeze config at all → everything trainable.
        trainable_owned.push("*".to_string());
    } else {
        for op in &list.ops {
            if let crate::wengert::PrimalOp::Param(name) = op
                && !compiler.is_frozen_param_path(name)
            {
                trainable_owned.push(name.clone());
            }
        }
    }
    // Deduplicate to keep the allowlist compact.
    trainable_owned.sort();
    trainable_owned.dedup();

    let budget_params = inputs
        .wrga
        .iter()
        .find_map(|c| c.budget)
        .unwrap_or(0)
        .max(0) as usize;

    // Borrow the owned strings into the `&'a str` slots `WrgaInput` expects.
    let trainable_patterns: Vec<&str> = trainable_owned.iter().map(|s| s.as_str()).collect();

    // The first `target=` among the `@wrga(...)` decorators (the CLI's
    // `--wrga-target` overwrites it on every one). None given is "", for
    // which the analysis uses its default GPU and says so; the fallback used
    // to be the name "rtx5070ti", which matched no entry of the GPU table.
    // An unknown name is refused before this point
    // (`Compiler::check_wrga_decorators`).
    let target = inputs
        .wrga
        .iter()
        .find_map(|c| c.target.as_deref().filter(|s| !s.is_empty()))
        .unwrap_or("");

    // What the compiler knows about each parameter of the list: the class
    // and field that own it, hence its literal shape and whether an
    // `@adapter` targets it. A parameter is named by its path
    // (`m.blocks.0.wq`) and a target by `Class.field`; the targets used to be
    // matched against the paths as globs, which a `Class.field` never
    // matches.
    let root = compiler.freeze_ctx.as_ref().map(|t| t.model.clone());
    let mut declared_adapters = std::collections::BTreeMap::new();
    let mut param_shapes = std::collections::HashMap::new();
    for op in &list.ops {
        let crate::wengert::PrimalOp::Param(name) = op else {
            continue;
        };
        let Some((class, field)) =
            root.as_deref().and_then(|root| compiler.resolve_param_owner(root, name))
        else {
            continue;
        };
        if let Some(dims) = compiler.models.model_field_dims.get(&class).and_then(|m| m.get(&field))
            && let [d0, d1] = dims[..]
            && d0 > 0
            && d1 > 0
        {
            param_shapes.insert(name.clone(), [d0 as usize, d1 as usize]);
        }
        if let Some(site) = compiler
            .bus
            .adapter_sites()
            .iter()
            .find(|s| s.target_model == class && s.target_field == field)
        {
            declared_adapters.insert(
                name.clone(),
                crate::wrga::DeclaredAdapter {
                    kind: site.kind,
                    rank: site.rank.max(1) as usize,
                    params: site.param_count(),
                },
            );
        }
    }

    let wrga_input = crate::wrga::WrgaInput {
        mode,
        trainable_patterns,
        declared_adapters,
        param_shapes,
        fused_kernels_active: crate::wrga_adapter_rewrite::fused_path_selected(
            compiler.target_sm(),
        ),
        wengert: list,
        loss_output: list.output,
        // M52 weights (--weights safetensors) feed WRGA's spectral rank
        // allocator directly: `run_spectral` consumes &WeightMap, and with
        // None it silently fell back to the roofline suggested_rank clamp —
        // `allocate_ranks` (the actual paper allocator) never ran in the
        // build path. Same field wggo_prune dereferences further down.
        weights: compiler.features.weight_map.as_ref(),
        target,
        budget_params,
        r_min: 2,
        r_max: 16,
        seed: 0xC0DE_FACE,
        inspect_pinned_vars: compiler.inspect_pinned_vars.clone(),
        wggo_overrides: compiler.bus.wggo_overrides(),
        // Paper §9.3 ablation flags — forwarded verbatim from `WrgaInputs`.
        // No-op for normal `nsl build` (default `WrgaAblation::default()`);
        // populated by `apply_wrga_check_overrides` in nsl-cli (the bridge
        // that handles both `--wrga-target` and `--wrga-ablate`).
        ablation: inputs.ablation,
        // Paper §8.2 user-defined custom adapter name (`@wrga(adapter=...)`).
        // First matching `WrgaDecoratorConfig` wins, falling back to None.
        custom_adapter: inputs
            .wrga
            .iter()
            .find_map(|c| c.custom_adapter.as_deref()),
    };
    let mut plan = crate::wrga::run(wrga_input);

    // Give each placement on an adapted weight that adapter's alpha and the
    // names of its tensors. The sites themselves are the pre-scan's: every
    // model constructor built its side-table from them and the methods were
    // rewritten against their names, before any train block was reached.
    if let Some(root) = root {
        for placement in plan.placements.iter_mut() {
            let Some((class, field)) = compiler.resolve_param_owner(&root, &placement.name) else {
                continue;
            };
            let Some(site) = compiler
                .bus
                .adapter_sites()
                .iter()
                .find(|s| s.target_model == class && s.target_field == field)
            else {
                continue;
            };
            let (fields, inits) =
                crate::wrga_adapter_inject::synthesized_for(site.kind, &site.site_id);
            placement.alpha = Some(site.alpha);
            placement.synthesized_fields = fields;
            placement.init_strategies = inits;
        }
    }
    compiler.bus.publish_wrga_plan(plan.clone());
    Ok(Some(plan))
}

/// Head count of the nominal layer CSHA plans on when the model's attention
/// shape is unknown.
#[cfg(feature = "experimental-csha")]
const NOMINAL_CSHA_HEADS: u32 = 8;

/// CSHA driver bridge — mirrors `invoke_wrga_if_enabled` (Milestone C).
///
/// Hoisted out of `compile_train_block_inner` so the scheduler has a body to
/// schedule: resolves the per-model `@csha(...)` config, runs the planner
/// against `list`, and performs the pass's three bus publishes
/// (`csha_bridge`, `csha_claimed_ops`, conditionally
/// `csha_backward_claims`). Everything a `finish(&bus)` postcondition judges
/// happens INSIDE this function — `csha_bridge` declares
/// `applied_implies_published: Enforced`, and `Applied` is recorded inside
/// `csha::run`, so calling finish before the publish would refuse every
/// applying compile.
///
/// No-op when `--csha` was not passed, when the flag or the per-model
/// decorator disables it, or when the planner returns no plan.
///
/// `attention` is the attention shape of the model being trained
/// (`ModelGeometry::uniform_attention`), `None` when the compiler could not
/// determine it or the model's attention layers differ. The plan is made on
/// it; without it the plan falls back to a nominal layer, and says so.
#[cfg(feature = "experimental-csha")]
pub(crate) fn invoke_csha_if_enabled(
    compiler: &mut crate::compiler::Compiler,
    list: &crate::wengert::WengertTape,
    model_type_name: &str,
    attention: Option<crate::wggo_model_shape::AttentionGeometry>,
) {
    #[cfg(not(feature = "experimental-csha"))]
    {
        let _ = (compiler, list, model_type_name, attention);
        return;
    }
    #[cfg(feature = "experimental-csha")]
    invoke_csha_if_enabled_impl(compiler, list, model_type_name, attention);
}

#[cfg(feature = "experimental-csha")]
fn invoke_csha_if_enabled_impl(
    compiler: &mut crate::compiler::Compiler,
    list: &crate::wengert::WengertTape,
    model_type_name: &str,
    attention: Option<crate::wggo_model_shape::AttentionGeometry>,
) {
    let Some(ref mode_str) = compiler.compile_options.csha.mode else {
        return;
    };
    // Sprint 2 (paper §6.2 binding fix): consult the per-model `@csha(...)`
    // config captured by the semantic checker, keyed by the model type the
    // current train block is compiling against.  We resolve effective
    // mode_str / target / disable HERE so the rest of the hook stays uniform.
    let per_model_cfg = compiler
        .compile_options
        .analysis
        .csha_configs
        .get(model_type_name)
        .cloned();
    let model_disabled = per_model_cfg
        .as_ref()
        .map(|c| c.disabled)
        .unwrap_or(false);
    // `level=` on the decorator clamps the planner's mode.
    // We prefer the decorator over `--csha` because the
    // decorator is the per-model authorial intent, not the
    // global build switch.  Mapping mirrors `CshaMode::parse`.
    let effective_mode_string: String = per_model_cfg
        .as_ref()
        .and_then(|c| {
            c.level.map(|l| match l {
                nsl_semantic::csha::CshaLevel::Boundary => {
                    "boundary".to_string()
                }
                nsl_semantic::csha::CshaLevel::Pipeline => {
                    "pipeline".to_string()
                }
                nsl_semantic::csha::CshaLevel::Block => {
                    "block".to_string()
                }
            })
        })
        .unwrap_or_else(|| mode_str.clone());
    let effective_mode_str = effective_mode_string.as_str();
    // `target=` on the decorator overrides the global GPU
    // target for CSHA planning only (does NOT affect the
    // rest of codegen — that runs on the global target).
    let effective_target: &str = per_model_cfg
        .as_ref()
        .and_then(|c| c.target.as_deref())
        .unwrap_or(compiler.compile_options.target.as_str());

    let disabled_by_decorator = model_disabled;
    let disabled_by_flag = mode_str == "off"
        || mode_str == "disable"
        || mode_str == "disabled";
    if !disabled_by_decorator && !disabled_by_flag {
        // H.1: when `@flash_attention(head_dim=N)` is on a
        // method, `compile_flash_attention_kernels` has
        // already populated `flash_attention_context.config.head_dim`
        // with the user-specified N. Without threading that
        // value into CSHA's `LayerShape`, the planner's
        // `roofline_tile_config` sees `head_dim=64` (from
        // `run_on_wengert`'s default shape), every downstream
        // `FlashAttentionConfig` carries `head_dim=64`, and
        // the Tier C backward SMEM validator rejects the
        // fused backward ("713472 bytes > 101376 byte cap").
        // The dispatcher then silently falls back to per-op
        // adjoints and the toy pretrain smoke never emits
        // `nsl_flash_attention_csha_backward`.
        //
        // The rest of the shape is the model's: batch, sequence length,
        // stream width, head and KV-head counts come from the attention call
        // on the tape. They used to be fixed at batch 1, sequence 1024,
        // d_model 512, 8 heads and 4 KV heads for every model. The element
        // width stays 2 bytes: it is the width of the kernel's f16 tiles,
        // which is what the shared-memory figures size, not the model's
        // dtype. When the model's shape is unknown the nominal layer is
        // still planned (the kernels a decorated model already gets depend
        // on this plan), and the plan is marked nominal.
        let decorator_head_dim = compiler
            .kernels
            .flash_attention_context
            .as_ref()
            .map(|ctx| ctx.config.head_dim as u64);
        let (csha_shape, csha_heads) = match attention {
            Some(a) => (
                crate::wggo_cost::LayerShape {
                    batch: a.batch,
                    seq: a.seq,
                    d_model: a.d_model,
                    head_dim: decorator_head_dim.unwrap_or(a.head_dim),
                    n_kv_heads: a.n_kv_heads,
                    dtype_bytes: 2,
                },
                a.n_heads as u32,
            ),
            None => (
                crate::wggo_cost::LayerShape {
                    head_dim: decorator_head_dim
                        .unwrap_or(crate::wggo::NOMINAL_LAYER_SHAPE.head_dim),
                    ..crate::wggo::NOMINAL_LAYER_SHAPE
                },
                NOMINAL_CSHA_HEADS,
            ),
        };
        if let Some(mut plan) = crate::csha::run_on_wengert(
            list,
            effective_target,
            effective_mode_str,
            None, // weight-aware analysis hooked up via CompileOptions.weight_file in follow-up
            Some(csha_shape),
            csha_heads,
            compiler.bus.wggo_overrides(),
        ) {
            plan.shape_from_model = attention.is_some();
            // The attention kernels this build emits, by the names the
            // synthesis gives them, so the report can tell a planned kernel
            // spec from an emitted kernel.
            if let Some(ctx) = compiler.kernels.flash_attention_context.as_ref() {
                let mut names = vec![
                    crate::flash_attention_selector::flash_attention_kernel_name_selected(
                        &ctx.config,
                    ),
                ];
                if let Some(cfg) = ctx.csha_training_config.as_ref() {
                    let name =
                        crate::flash_attention_selector::flash_attention_kernel_name_selected(cfg);
                    if !names.contains(&name) {
                        names.push(name);
                    }
                }
                plan.emitted_kernels = names;
                if attention.is_none() {
                    nsl_log::nsl_log!(WARN, "csha",
                        "[csha] this model's attention shape could not be determined at \
                         compile time; the plan is made on a nominal layer (batch 1, sequence \
                         1024, d_model 512, 8 heads, 4 KV heads) with the decorator's head_dim."
                    );
                }
            }
            // CSHA's kernels are emitted only for attention inside an
            // `@flash_attention` method. A model without one (every stock
            // model: `stdlib/nsl/nn/gqa.nsl` calls
            // `scaled_dot_product_attention` directly) gets the fused flash
            // forward and backward whatever `--csha` says, and the object is
            // byte-identical with and without the flag. The planner still
            // ran above on a nominal layer shape, and its report used to be
            // printed as if it described this build: "L2-pipeline, 6.00x
            // speedup, Backward: Tier B.2" for kernels that are never
            // emitted, and `CSHA disposition=Applied` in the pass trace. Say
            // what happened instead.
            let lowered = compiler.kernels.flash_attention_context.is_some();
            if !lowered {
                let chains = plan.boundary.num_chains();
                nsl_log::nsl_log!(INFO, "csha",
                    "[csha] not applied: {chains} attention projection chain(s) found, but this \
                     train block's attention is not inside an `@flash_attention` method, and \
                     CSHA rewrites only those. The fused flash-attention forward and backward \
                     run as they do without `--csha`; no CSHA kernel is emitted and the \
                     compiled program is unchanged by this flag."
                );
                if !plan.kernels.is_empty() {
                    crate::pass_trace::record_disposition(
                        "CSHA",
                        crate::pass_trace::PassDisposition::Declined {
                            reason: crate::pass_trace::DeclineReason::NoCandidates(
                                "attention is not inside an @flash_attention method",
                            ),
                        },
                    );
                }
            } else if compiler.compile_options.csha.report {
                nsl_log::nsl_log!(INFO, "codegen", "{}", plan.render_report());
            } else {
                nsl_log::nsl_log!(INFO, "csha", "[csha] {}", plan.summary());
            }
            // Emit override-rejection diagnostics after the summary line
            // so CLI readers see summary first, per-layer details after.
            for diag in &plan.override_diagnostics {
                let reason_str = match &diag.reason {
                    crate::wggo_overrides::OverrideRejectReason::SmemBudgetExceeded {
                        actual_kb,
                        limit_kb,
                    } => {
                        format!("smem_{}kb_exceeds_{}kb", actual_kb, limit_kb)
                    }
                    other => format!("{:?}", other),
                };
                nsl_log::nsl_log!(INFO, "csha", 
                    "[csha] layer:{} wggo-override-rejected requested={} applied={} reason={}",
                    diag.layer_index,
                    diag.requested,
                    diag.applied,
                    reason_str
                );
            }
            // A.1: persist the bridge result so the FA call
            // site can route CSHA-active layers through the
            // CSHA-aware FFI. `csha::run` already called
            // `csha_apply::bridge`; we reconstruct it here
            // to keep the kernels / marks / configs map
            // available to downstream code.
            let mut diags = Vec::<String>::new();
            let mut bridge_out = crate::csha_apply::bridge(
                &plan,
                plan.per_layer
                    .first()
                    .map(|lp| lp.tiles.head_dim as i64)
                    .unwrap_or(64),
                &mut diags,
            );
            // Gap A: we're inside `compile_train_block`, so
            // `@train` is active — flip the save flag on
            // every per-layer CshaExtras. The forward FA
            // call site (`compile_flash_attention_call`)
            // reads this to decide between the no-saves
            // and with-saves FFI variants.
            for extras in bridge_out.extras.values_mut() {
                extras.save_activations_for_backward = true;
            }
            // A plan made on the nominal layer knows no head count of this
            // model; its 8 must not reach the forward launch as a limit.
            if attention.is_none() {
                bridge_out.forget_nominal_head_count(NOMINAL_CSHA_HEADS);
            }
            compiler.bus.publish_csha_bridge(bridge_out);
            for d in diags { nsl_log::nsl_log!(WARN, "codegen", "warning: {d}"); }
            // A.2.1d: record the Wengert OpIds CSHA has
            // claimed across all boundary chains so
            // downstream passes (A.2.2 RMSNorm prologue,
            // A.2.3 matmul projection, A.2.4 RoPE
            // epilogue) can ask `is_csha_claimed(op)`
            // before emitting a redundant launch. The list
            // argument is the id-space conversion boundary:
            // chain fields are positions in the scanned
            // list, and positions stop equaling ids the
            // moment any earlier prune deleted an op.
            compiler.bus.publish_csha_claimed_ops(
                crate::csha_apply::collect_claimed_ops(
                    &plan,
                    list,
                ),
            );
            // T7.1 / Gap D.1: build the chain-level dispatch
            // map for the AD reverse walk. Gap D.1 passes the
            // Wengert list so the dispatcher can resolve
            // per-chain VarIds (Q/K/V outputs, weights,
            // RMSNorm-out) and detect the shared SDPA op —
            // which is the correct primary claim site for
            // `EmitFused`.
            // Computed into a local FIRST so the read borrow of
            // `compiler.bus` ends before the publish below takes it
            // mutably. Both values used to be separate public
            // fields, which let the read and the write overlap;
            // they are one struct now, so the sequence has to be
            // written out. Same values, same order.
            // No claims without an `@flash_attention` forward: the fused
            // backward reads activations only that forward saves, so on the
            // decorator-free path every claim was planned, rejected by the
            // shared-memory validator on the nominal geometry, and announced
            // as "CSHA fused backward rejected ... falling back" four times
            // per layer — for a kernel that could never have run.
            let backward_claims = if let Some(bridge) = compiler
                .bus
                .csha_bridge()
                .filter(|_| lowered)
            {
                // Gap I.1: pass the TRAINING config (clamped, no
                // fusion flags) so the dispatcher's backward SMEM
                // validator sees the same geometry the real
                // launch will fire. Falls back to plan-level
                // config when `csha_training_config` is absent
                // (inference-only builds).
                let training_config = compiler
                    .kernels
                    .flash_attention_context
                    .as_ref()
                    .and_then(|c| c.csha_training_config.as_ref());
                let (op_to_chain, chain_marks) =
                    crate::csha_apply::collect_chain_dispatch_map_with_wengert(
                        &plan,
                        bridge,
                        Some(list),
                        training_config,
                    );
                (!chain_marks.is_empty()).then_some(
                    crate::source_ad::CshaBackwardClaims {
                        op_to_chain,
                        chain_marks,
                    },
                )
            } else {
                None
            };
            if let Some(claims) = backward_claims {
                compiler.bus.publish_csha_backward_claims(claims);
            }
        }
    }
}
