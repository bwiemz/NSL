//! The WRGA fork and the CCR planning of the train block's source-AD arm:
//! the positional-reference guard (the WRGA plan indexes the list state it
//! was scanned from), the fork of the extractor's list onto that plan —
//! `effective_primal`, the forward every later phase reads — and the CCR
//! plan under `PassScheduler::schedule`: the checkpoint blocks, the stride
//! (fixed, `dp` or `auto`), the VRAM budget's save/recompute flips, the
//! compressed saves and the owned-tensor restriction the forward's
//! ownership classification must later confirm.
//!
//! Moved out of `compile_train_block_inner` (roadmap A1): 390 lines,
//! 5 inputs ([`PreForwardPlanInputs`]); pure planning — no IR is
//! emitted. Returns a [`PreForwardPlans`]: the effective primal, the CCR
//! plan (`None` when checkpointing is off or declined), the next fresh
//! VarId past both tapes and the compressed-save map. The train-block CLIF
//! snapshots (`tests/train_clif_snapshots.rs`) pin the lowering every plan
//! drives, checkpointed fixtures included.
//!
//! Named after the driver phase (`plan_ccr`) rather than `ccr_*`: the
//! pass-bus drift gate classifies a `ccr_*` stem as one of the CCR pass's
//! own modules, while this is the driver's planning SITE.

use crate::compiler::Compiler;
use crate::error::CodegenError;

/// Every binding of `compile_train_block_inner` the WRGA fork and the CCR
/// planning read; names are the driver's.
pub(crate) struct PreForwardPlanInputs<'a> {
    /// Whether the CSLA window schedule is active (it leans on a CCR plan).
    pub(crate) csla_active: bool,
    /// The forward extractor (the WRGA fork reads its list; the CCR plan starts its fresh VarIds after it).
    pub(crate) extractor: &'a crate::source_ad::WengertExtractor<'a>,
    /// The accumulation window (the CCR budget accounts per-step).
    pub(crate) grad_accumulation_steps: i64,
    /// The primal VarIds the driver seeds the forward lowering with; the
    /// stride search classifies the block tensors against them.
    pub(crate) planned_primal_keys: &'a std::collections::HashSet<crate::wengert::VarId>,
    /// The pass scheduler handle the driver took before the pipeline (the WRGA guard re-digests through it).
    pub(crate) sched: crate::pass_manager::PassScheduler,
    /// The WRGA plan; `Some` forks the effective primal onto it.
    pub(crate) wrga_plan: &'a Option<crate::wrga::WrgaPlan>,
}

/// What the WRGA fork and the CCR planning hand back to the driver.
pub(crate) struct PreForwardPlans {
    /// The forward tape every later phase reads: the extractor's list
    /// forked onto the WRGA plan, or the list itself.
    pub(crate) effective_primal: crate::wengert::WengertTape,
    /// The CCR plan (`None` when checkpointing is off or declined).
    pub(crate) ccr_plan: Option<crate::ccr::CcrPlan>,
    /// The next fresh VarId, advanced past the CCR clones.
    pub(crate) ccr_fresh: crate::wengert::VarId,
    /// The compressed-save map (`--checkpoint-compress`).
    pub(crate) ccr_compress_map: std::collections::HashMap<crate::wengert::VarId, crate::wengert::VarId>,
}

/// What is statically known about the size of the forward's tensors, for the
/// CCR planner's byte accounting.
pub(crate) struct StaticSizes {
    /// Bytes per tensor.
    pub(crate) bytes: std::collections::HashMap<crate::wengert::VarId, u64>,
    /// Dimensions per tensor, where the dimensions (not only the element
    /// count) are known.
    pub(crate) shapes: std::collections::HashMap<crate::wengert::VarId, Vec<u64>>,
}

/// Bytes as MiB, for the decision lines. Printed with two decimals: whole
/// MiB read "0 MiB" for every candidate of a small model, and a decision
/// line whose numbers are all zero cannot be told from a search that had
/// no sizes to work with.
fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

impl Compiler<'_> {
    /// Fork the forward onto the WRGA plan and plan CCR (see the module
    /// header).
    pub(crate) fn fork_wrga_and_plan_ccr(
        &mut self,
        inputs: PreForwardPlanInputs<'_>,
    ) -> Result<PreForwardPlans, CodegenError> {
        let PreForwardPlanInputs {
            csla_active,
            extractor,
            grad_accumulation_steps,
            planned_primal_keys,
            sched,
            wrga_plan,
        } = inputs;

        // Item 2 step 7: WRGA's plan is consumed HERE, several hundred
        // lines after the scan that produced it, and it holds
        // `TapeRef::PositionalIndex` (declared in `pass_registry`).
        // Positional references are valid only against the list state
        // they were captured from, so if anything moved the extractor's
        // list in between, forking onto this plan indexes the wrong
        // ops. Nothing checked that until the pass was scheduled.
        // Only when a plan actually exists. The `None` arm below clones
        // the extractor list directly — no positional references are
        // being consumed, so there is nothing to invalidate, and
        // asserting there would refuse builds with WRGA entirely off
        // (the common case) for a mutation that harmed nobody.
        if wrga_plan.is_some() {
            sched
                .assert_tape_unchanged_since("WRGA", extractor.wengert_list())
                .map_err(CodegenError::new)?;
        }
        let mut effective_primal: crate::wengert::WengertTape = match wrga_plan {
            Some(plan) => plan.prune.pruned.clone(),
            None => extractor.wengert_list().clone(),
        };
        // `silu(g) * u` -> one `swiglu` op, on the fork every later phase
        // reads: CCR plans its recompute set over the fused op, the adjoint
        // is generated from it, the storage plan stores it. Here, after the
        // positional consumers of the extractor's list (WRGA above) and
        // before the first planner of the fork (CCR below).
        // `NSL_FUSE_SWIGLU=0` keeps the unfused pair.
        let swiglu_fused = crate::source_ad::fuse_swiglu_forward(&mut effective_primal, &Default::default());
        if swiglu_fused > 0 {
            nsl_log::nsl_log!(INFO, "fuse", "[fuse] swiglu forward: {swiglu_fused}");
        }

        // Dev-tools paper completion: snapshot the REAL train-block
        // artifacts for `nsl profile`'s real path. The slot is
        // installed only by `compile_with_profile_captures` (None in
        // normal builds), and lives OUTSIDE the compiler so the
        // snapshot survives downstream codegen errors (e.g.
        // unresolved optimizer stdlib symbols on minimal compiles).
        if let Some(slot) = self.profile_capture_slot.clone() {
            let size_hints = crate::profiling::captures::size_hints_from_var_nodes(
                extractor.var_nodes(),
                self.type_map,
            );
            *slot.borrow_mut() = Some(crate::profiling::captures::ProfileCaptures {
                train_wengert: Some(effective_primal.clone()),
                var_size_hints: size_hints,
                fusion: wrga_plan.as_ref().map(|p| p.fusion.clone()),
            });
        }

        // WRGA B.1 Task 4: feed MemoryPlan.assignments to the real
        // memory planner as coalescing hints.  Conservative: only
        // merges pairs that pass size + liveness-disjoint checks.
        // B.2 Task 3: when `--wrga-fold-allocations` is set, also
        // run the typed-key `consume_hints` path on a transient
        // allocator so the side-channel counter bumps. The real
        // folding into the production allocator is wired in later
        // tasks; this branch exists so the flag has observable
        // effect today.
        if let Some(plan) = wrga_plan {
            if self.compile_options.wrga.fold_allocations {
                let mut transient = crate::memory_planner::LivenessAnalyzer::new();
                for a in &plan.memory.assignments {
                    transient.record_activation_alloc(a.var, a.size_bytes);
                }
                let _ = crate::memory_planner::consume_hints(&mut transient, plan);
            } else {
                let _ = crate::memory_planner::apply_wrga_hints(plan);
            }
        }

        // CCR P1.a (--checkpoint-blocks): segment the final primal
        // tape and decide the per-block recompute set BEFORE any
        // lowering. Reads the CSHA claim table non-destructively
        // (the generator `take()`s it later) so claimed segments
        // can be exempted — the claim table is keyed by primal
        // OpId, which a recompute clone cannot satisfy.
        // Switched on by --checkpoint-blocks only. A
        // `@checkpoint(policy="selective")` decorator used to switch it on
        // too, for the whole train block and whether or not the step called
        // the decorated function; the checker now refuses that policy.
        let mut ccr_compress_map: std::collections::HashMap<
            crate::wengert::VarId,
            crate::wengert::VarId,
        > = Default::default();
        // Fresh-id watermark for CCR-created vars: starts above the
        // extractor's range so tail (half) ids can never collide
        // with adjoint-generator ids (the generator start is bumped
        // to this watermark below).
        let mut ccr_fresh: crate::wengert::VarId = extractor.next_var_id();
        // A request the planning below cannot honour (a stride search with
        // no static sizes, a compression with nothing to compress). Set
        // inside the scheduled region and raised after it, so the pass
        // scheduler sees the region close either way.
        let mut request_refused: Option<String> = None;
        let ccr_plan = if self.compile_options.checkpoint.blocks {
            // Milestone C: SCHEDULED as ONE region — the whole
            // search (DP partition, stride candidates, final plan)
            // is one CCR invocation; recording stays at the callee
            // (plan_impl) and last-wins dispositions already model
            // the candidate sweep. tape=None at schedule time
            // because the body itself mutates the scanned list
            // (insert_compressed_saves inserts the compressed saves
            // at each segment's end), so the entry digest would be stale by the
            // pass's own declared mutation — rescan_tape below
            // captures the state the pass LEFT, which is what the
            // consumption forks must see intact.
            let sched = self.passes.scheduler();
            let scheduled = sched
                .schedule("CCR", None, || {
            let claimed_ids: Option<std::collections::HashSet<u32>> =
                self.bus.csha_backward_claims().map(|claims| {
                    claims.op_to_chain.keys().copied().collect()
                });
            let policy = if self.compile_options.checkpoint.selective {
                if self.activation_bf16
                    && !self.compile_options.determinism.enabled
                    && self.cuda_sm().is_some()
                    && std::env::var("NSL_CCR_SAVE_NORMS").ok().as_deref() != Some("0")
                {
                    crate::ccr::CcrPolicy::SelectiveWithNorms
                } else {
                    crate::ccr::CcrPolicy::Selective
                }
            } else {
                crate::ccr::CcrPolicy::Block
            };
            let compress_requested = self.compile_options.checkpoint.compress.is_some();
            // Item 8: resolve the periodic-checkpoint stride. `Fixed(k)`
            // passes straight through (ccr::plan logs the coalescing);
            // `Auto` searches strides against the projected activation
            // peak — with the CSLA accumulation window G applied to the
            // saved boundaries — and the checkpoint byte budget.
            // P5 item 21: `dp` resolves to a NON-UNIFORM kept-anchor
            // set rather than a stride; carried out-of-band to the
            // plan construction below.
            let mut dp_kept_anchors: Option<Vec<usize>> = None;
            let resolved_stride = match self.compile_options.checkpoint.stride {
                crate::CheckpointStride::Fixed(k) => k,
                crate::CheckpointStride::Dp => {
                    let sizes = self.ccr_static_sizes(extractor, &effective_primal).bytes;
                    let window = if csla_active {
                        (grad_accumulation_steps.max(1)) as u64
                    } else {
                        1
                    };
                    let budget_bytes = self
                        .compile_options
                        .checkpoint.budget_mib
                        .map(|m| m.saturating_mul(1024 * 1024));
                    // The launch overhead and bandwidth of the machine
                    // this build runs on, when the driver can name it and
                    // the database has that card. The configured target name
                    // is a fixed "h100" on every machine, so reading it here
                    // priced every partition with H100 constants.
                    let spec = match crate::gpu_specs::resolve_local_gpu() {
                        Some(local) => {
                            nsl_log::nsl_log!(INFO, "ccr",
                                "[ccr] --checkpoint-stride dp: cost model uses the local \
                                 GPU's constants ({})",
                                local.name
                            );
                            local
                        }
                        None => {
                            let fallback =
                                crate::gpu_specs::find_gpu(&self.compile_options.target_gpu)
                                    .unwrap_or_else(crate::gpu_specs::default_gpu);
                            nsl_log::nsl_log!(WARN, "ccr",
                                "[ccr] --checkpoint-stride dp: the local GPU is not \
                                 identified (no CUDA device, a build without CUDA, or a \
                                 card with no GPU-database entry); the cost model uses {} \
                                 constants, which are not this machine's",
                                fallback.name
                            );
                            fallback
                        }
                    };
                    let model = crate::ccr::DpCostModel {
                        window,
                        budget_bytes,
                        launch_overhead_ns: spec.kernel_launch_overhead_ns,
                        hbm_gbps: spec.peak_bandwidth_gbs,
                        // #403 measured −37% backward launches from the
                        // dx fusion alone; gamma fusion (P5 slice A)
                        // removes the remaining norm decompositions.
                        bwd_launch_factor: if self.compile_options.fusion.rmsnorm_backward {
                            1.3
                        } else {
                            2.0
                        },
                        // Conservative overlap credit: only the fixed
                        // PCIe latency any in-flight prefetch is
                        // guaranteed to hide (10 us), and only when the
                        // prefetch machinery is actually on.
                        overlap_credit_ns: if self.compile_options.weight_stream.prefetch {
                            10_000
                        } else {
                            0
                        },
                    };
                    let mut fell_back = true;
                    if let Some(why) = self.stride_search_blocker(
                        "dp",
                        &effective_primal,
                        claimed_ids.as_ref(),
                        policy,
                        planned_primal_keys,
                        &sizes,
                    ) {
                        request_refused = Some(why);
                        return None;
                    } else if let Some(choice) = crate::ccr::select_partition_dp(
                        &effective_primal,
                        claimed_ids.as_ref(),
                        policy,
                        &sizes,
                        &model,
                    ) {
                        // Verify the DP's projection against the TRUE
                        // plan before committing (the DP models
                        // coalesced escapes from stride-1 metrics; the
                        // real segment analysis is the authority).
                        if let Some(p) = crate::ccr::plan_with_kept_anchors(
                            &effective_primal,
                            claimed_ids.as_ref(),
                            policy,
                            false,
                            &choice.keep,
                        ) {
                            let true_peak =
                                crate::ccr::project_activation_peak(&p, &sizes)
                                    .peak_bytes(window);
                            let budget_ok = budget_bytes
                                .is_none_or(|b| true_peak <= b)
                                || !choice.fits_budget;
                            if budget_ok {
                                nsl_log::nsl_log!(INFO, "ccr", 
                                    "[ccr] --checkpoint-stride dp: kept {} of {} block \
                                     anchors {:?} (block-activation peak {:.2} MiB, DP \
                                     projected {:.2} MiB, est recompute {:.2} ms/step, window \
                                     G={window}{}; tensors outside the blocks and backward \
                                     temporaries are not counted)",
                                    choice.keep.len(),
                                    choice.total_anchors,
                                    choice.keep,
                                    mib(true_peak),
                                    mib(choice.projected_peak_bytes),
                                    choice.est_recompute_ns as f64 / 1e6,
                                    if choice.fits_budget {
                                        ""
                                    } else {
                                        ", NO partition fits the budget — min-peak"
                                    },
                                );
                                dp_kept_anchors = Some(choice.keep);
                                fell_back = false;
                            } else {
                                nsl_log::nsl_log!(WARN, "ccr", 
                                    "[ccr] --checkpoint-stride dp: true plan peak \
                                     {:.2} MiB contradicts the DP projection ({:.2} MiB) \
                                     over budget — falling back to the uniform search",
                                    mib(true_peak),
                                    mib(choice.projected_peak_bytes),
                                );
                            }
                        }
                    } else {
                        nsl_log::nsl_log!(WARN, "ccr", 
                            "[ccr] --checkpoint-stride dp: DP declined (single block \
                             or no plan) — falling back to the uniform-stride search"
                        );
                    }
                    if fell_back {
                        match crate::ccr::select_stride(
                            &effective_primal,
                            claimed_ids.as_ref(),
                            policy,
                            &sizes,
                            window,
                            budget_bytes,
                            crate::ccr::DEFAULT_STRIDE_CANDIDATES,
                        ) {
                            Some(c) => {
                                nsl_log::nsl_log!(WARN, "ccr", 
                                    "[ccr] --checkpoint-stride dp fallback: uniform \
                                     stride {} (peak {:.2} MiB)",
                                    c.stride,
                                    mib(c.peak_bytes)
                                );
                                c.stride
                            }
                            None => 1,
                        }
                    } else {
                        1 // unused: dp_kept_anchors drives the plan below
                    }
                }
                crate::CheckpointStride::Auto => {
                    let sizes = self.ccr_static_sizes(extractor, &effective_primal).bytes;
                    // With symbolic shapes the size map is empty or
                    // partial, every candidate projects to an under-counted
                    // peak (zero, when it is empty) and the search returns
                    // stride 1 with a decision line that looks real. Refuse.
                    if let Some(why) = self.stride_search_blocker(
                        "auto",
                        &effective_primal,
                        claimed_ids.as_ref(),
                        policy,
                        planned_primal_keys,
                        &sizes,
                    ) {
                        request_refused = Some(why);
                        return None;
                    }
                    let window = if csla_active {
                        (grad_accumulation_steps.max(1)) as u64
                    } else {
                        1
                    };
                    let budget_bytes = self
                        .compile_options
                        .checkpoint.budget_mib
                        .map(|m| m.saturating_mul(1024 * 1024));
                    match crate::ccr::select_stride(
                        &effective_primal,
                        claimed_ids.as_ref(),
                        policy,
                        &sizes,
                        window,
                        budget_bytes,
                        crate::ccr::DEFAULT_STRIDE_CANDIDATES,
                    ) {
                        Some(choice) => {
                            let log: Vec<String> = choice
                                .considered
                                .iter()
                                .map(|(k, pb)| format!("k={k}:{:.2}MiB", mib(*pb)))
                                .collect();
                            nsl_log::nsl_log!(INFO, "ccr", 
                                "[ccr] --checkpoint-stride auto: chose stride {} \
                                 (projected block-activation peak {:.2} MiB{}, window \
                                 G={window}; tensors outside the blocks and backward \
                                 temporaries are not counted); candidates [{}]",
                                choice.stride,
                                mib(choice.peak_bytes),
                                if choice.fits_budget {
                                    ""
                                } else {
                                    ", NO stride fits the budget — using min-peak"
                                },
                                log.join(", ")
                            );
                            choice.stride
                        }
                        None => {
                            nsl_log::nsl_log!(INFO, "ccr", 
                                "[ccr] --checkpoint-stride auto: no candidate produced a \
                                 plan; using stride 1"
                            );
                            1
                        }
                    }
                }
            };
            let plan = if let Some(keep) = &dp_kept_anchors {
                crate::ccr::plan_with_kept_anchors(
                    &effective_primal,
                    claimed_ids.as_ref(),
                    policy,
                    compress_requested,
                    keep,
                )
            } else {
                crate::ccr::plan(
                    &effective_primal,
                    claimed_ids.as_ref(),
                    policy,
                    compress_requested,
                    resolved_stride,
                )
            };
            // Item 8: one coalescing note for the FINAL stride (the Auto
            // search above ran plan() per candidate silently).
            if resolved_stride > 1
                && let Some(p) = &plan
            {
                nsl_log::nsl_log!(INFO, "ccr", 
                    "[ccr] periodic checkpointing: stride {resolved_stride} → \
                         {} CCR super-segment(s) (saving every {resolved_stride}th block \
                         boundary, recomputing each span — bit-exact)",
                    p.segments.len()
                );
            }
            let mut plan = plan;
            if let (Some(p), Some(dtype)) =
                (&mut plan, self.compile_options.checkpoint.compress.as_deref())
            {
                if dtype != crate::ccr::COMPRESS_DTYPE {
                    request_refused = Some(format!(
                        "--checkpoint-compress {dtype} is not supported: the only format \
                         is {}. IEEE half precision (fp16) was withdrawn because it \
                         overflows to infinity above 65504 and the cast does not check \
                         the range, which turned the loss into NaN; bf16 has the range \
                         of f32 and the same size.",
                        crate::ccr::COMPRESS_DTYPE
                    ));
                    return None;
                }
                if p.compress.is_empty() {
                    // Used to be a warning and a build that ran uncompressed.
                    request_refused = Some(
                        "--checkpoint-compress cannot be honoured: the selective policy \
                         saves no matmul-, convolution- or attention-class tensor inside \
                         this model's blocks, so there is nothing to compress. Drop the \
                         flag."
                            .to_string(),
                    );
                    return None;
                }
                ccr_compress_map =
                    crate::ccr::insert_compressed_saves(&mut effective_primal, p, &mut ccr_fresh);
                nsl_log::nsl_log!(INFO, "ccr", 
                    "[ccr] compressed saves: {} matmul-class tensors -> {dtype}, each cast \
                     at the end of its segment",
                    ccr_compress_map.len()
                );
            }
            plan
                })
                .map_err(CodegenError::new)?;
            // The body inserted the compressed saves into
            // `effective_primal` at each segment's end and moved the
            // plan's segment bounds with them (an exact-equality
            // digest from entry would now refuse every
            // --checkpoint-compress build).
            // Re-digest the state the pass left; the
            // apply_to_adjoint / CSLA seg_bounds forks below assert
            // against THIS.
            scheduled.rescan_tape(&effective_primal);
            let plan = scheduled.finish(&self.bus).map_err(CodegenError::new)?;
            if let Some(why) = request_refused {
                return Err(CodegenError::new(why));
            }
            plan
        } else {
            None
        };

        Ok(PreForwardPlans {
            effective_primal,
            ccr_plan,
            ccr_fresh,
            ccr_compress_map,
        })
    }

    /// Static sizes of the forward's tensors.
    ///
    /// The declared semantic types give a size only to a value whose own
    /// expression has a concrete tensor type, and most do not: the result of
    /// `rmsnorm(h, g, eps)` or `silu(u)` is an open-shaped `Tensor` even when
    /// the `let` that binds it is annotated, so on a fully annotated model a
    /// quarter of the block tensors had no size and counted as zero bytes.
    /// The sizes are therefore completed by propagating shapes through the
    /// tape, from the same seeds the transient arena uses: the declared
    /// shapes, the model fields' initializer shapes, and the `[batch_size,
    /// seq_len]` of the batch fields when the DataLoader's literals prove it.
    /// A model with no shape annotation at all is sized this way when its
    /// loader is proven.
    ///
    /// A derived size is billed at four bytes per element (f32, what an
    /// unannotated tensor is at run time); a declared one at its dtype.
    pub(crate) fn ccr_static_sizes(
        &self,
        extractor: &crate::source_ad::WengertExtractor<'_>,
        primal: &crate::wengert::WengertTape,
    ) -> StaticSizes {
        let mut bytes = crate::profiling::captures::size_hints_from_var_nodes(
            extractor.var_nodes(),
            self.type_map,
        );
        let mut dim_seeds: std::collections::HashMap<crate::wengert::VarId, Vec<i64>> =
            crate::profiling::captures::dim_hints_from_var_nodes(
                extractor.var_nodes(),
                self.type_map,
            );
        for (vid, dims) in extractor.known_param_dims() {
            dim_seeds.entry(*vid).or_insert_with(|| dims.clone());
        }
        let field_dims = self.models.unique_field_dims();
        for (name, vid) in extractor.named_param_var_ids() {
            if dim_seeds.contains_key(vid) {
                continue;
            }
            let leaf = name.rsplit('.').next().unwrap_or(name);
            if let Some(dims) = field_dims.get(leaf) {
                dim_seeds.insert(*vid, dims.clone());
            }
        }
        // The DataLoader proof: every batch is exactly [batch_size, seq_len].
        // Only fields the runtime emits at that shape, and only reads of the
        // step's own batch (an Input leaf).
        if let Some(facts) = self.lm_head_loader_scan.facts() {
            let input_leaves: std::collections::HashSet<crate::wengert::VarId> = primal
                .iter()
                .filter(|o| matches!(o.op, crate::wengert::PrimalOp::Input(_)))
                .map(|o| o.result)
                .collect();
            for op in primal.iter() {
                let crate::wengert::PrimalOp::Passthrough(name) = op.op else {
                    continue;
                };
                let Some(field) = name.strip_prefix("dict_get:") else {
                    continue;
                };
                if matches!(field, "input_ids" | "labels" | "segment_ids" | "position_ids")
                    && op.inputs.len() == 1
                    && input_leaves.contains(&op.inputs[0])
                {
                    dim_seeds
                        .entry(op.result)
                        .or_insert_with(|| vec![facts.batch_size as i64, facts.seq_len as i64]);
                }
            }
        }
        let scalar_seeds = extractor.known_param_scalar_values();
        let no_adjoint = crate::wengert::WengertTape::new();
        let derived = crate::transient_arena::propagate_size_info(
            primal,
            &no_adjoint,
            &|v| dim_seeds.get(&v).cloned(),
            &|v| scalar_seeds.get(&v).copied(),
            &[],
        );
        let mut shapes = std::collections::HashMap::new();
        for (var, info) in &derived {
            if let Some(elems) = info.numel() {
                bytes.entry(*var).or_insert(elems.saturating_mul(4));
            }
            if let crate::transient_arena::SizeInfo::Shape(dims) = info {
                shapes.insert(*var, dims.iter().map(|d| (*d).max(0) as u64).collect());
            }
        }
        // A dropout key is 32 bytes whatever its input is. The extractor
        // gives the key the dropout call's VarId, whose annotation is the
        // output's shape, so the annotation-derived size above bills it the
        // size of the mask it replaced.
        if crate::source_ad::dropout_regen_enabled() {
            for op in primal.iter() {
                if matches!(op.op, crate::wengert::PrimalOp::DropoutMask { .. }) {
                    let key = (nsl_kir::kernels::dropout::DROPOUT_KEY_WORDS * 4) as u64;
                    bytes.insert(op.result, key);
                    shapes.remove(&op.result);
                }
            }
        }
        StaticSizes { bytes, shapes }
    }

    /// Why `--checkpoint-stride auto|dp` cannot search this model, or `None`
    /// when it can.
    ///
    /// Both searches compare projected block-activation peaks, and the
    /// projection adds up static tensor sizes. A tensor whose shape is not
    /// literal has none and counts as zero bytes, so with symbolic shapes
    /// every candidate projects to the same under-count (zero, when no shape
    /// is literal at all) and the search "chooses" stride 1. That used to be
    /// a note on stderr and exit status 0; the request is refused instead.
    ///
    /// A model the block planner declines altogether returns `None` here:
    /// that refusal has its own message and its own guard.
    fn stride_search_blocker(
        &self,
        mode: &str,
        primal: &crate::wengert::WengertTape,
        claimed_ids: Option<&std::collections::HashSet<u32>>,
        policy: crate::ccr::CcrPolicy,
        planned_primal_keys: &std::collections::HashSet<crate::wengert::VarId>,
        sizes: &std::collections::HashMap<crate::wengert::VarId, u64>,
    ) -> Option<String> {
        let base = crate::ccr::plan(primal, claimed_ids, policy, false, 1)?;
        let owned = crate::wengert_lower::infer_primal_owned(primal, planned_primal_keys);
        let missing = crate::ccr::unsized_segment_tensors(&base, &owned, sizes);
        if missing.is_empty() {
            return None;
        }
        let total = base
            .segments
            .iter()
            .flat_map(|seg| seg.escaping.iter().chain(seg.interior.iter()))
            .filter(|v| matches!(owned.get(v), Some(crate::wengert::WengertType::Tensor)))
            .count();
        let examples: Vec<String> = missing
            .iter()
            .take(4)
            .map(|&v| match primal.var_name(v) {
                Some(name) => format!("`{name}`"),
                None => match primal.find_producer(v) {
                    Some(op) => format!("the result of {:?}", op.op),
                    None => format!("v{v}"),
                },
            })
            .collect();
        Some(format!(
            "--checkpoint-stride {mode} cannot be honoured: {} of the {total} tensors \
             computed inside the model's blocks have no static size (for example {}), so \
             the activation peak of a candidate stride cannot be projected. Sizes come \
             from literal shapes (for example `Tensor<[2, 64, 256], f32>`) and from a \
             DataLoader with literal batch_size and seq_len and drop_last=true, carried \
             through the forward; where they do not reach every value computed inside \
             the blocks, pass an explicit --checkpoint-stride N instead.",
            missing.len(),
            examples.join(", "),
        ))
    }
}

impl Compiler<'_> {
    /// Section 6d.1: the dropout keys and the build-log witness of what each
    /// dropout keeps for its backward.
    ///
    /// Under `NSL_DROPOUT_REGEN` (the default) a `DropoutMask` result is a
    /// 32-byte key, not a mask: `source_ad::check_dropout_key_readers` holds
    /// every reader of it on the final lists to its own dropout and that
    /// dropout's backward, and refuses the build otherwise. The witness line
    /// counts the dropouts, the outputs CCR frees after their block (the
    /// backward reads them for shape only) and those it redraws from the key
    /// in the backward (read for value under full block recompute).
    pub(crate) fn report_dropout_storage(
        &self,
        primal: &crate::wengert::WengertTape,
        adjoint: &crate::wengert::WengertTape,
        ccr_plan: &Option<crate::ccr::CcrPlan>,
    ) -> Result<(), CodegenError> {
        use crate::wengert::PrimalOp;
        let outputs: std::collections::HashSet<crate::wengert::VarId> = primal
            .iter()
            .filter(|o| matches!(o.op, PrimalOp::Dropout { .. }))
            .map(|o| o.result)
            .collect();
        if outputs.is_empty() {
            return Ok(());
        }
        if !crate::source_ad::dropout_regen_enabled() {
            nsl_log::nsl_log!(
                INFO,
                "dropout",
                "[dropout] NSL_DROPOUT_REGEN=0: {} dropout(s) store an f32 mask and their output for the backward",
                outputs.len()
            );
            return Ok(());
        }
        let keys = crate::source_ad::check_dropout_key_readers(primal, adjoint)
            .map_err(CodegenError::new)?;
        // Freed after their block and not recomputed: kept saves released
        // (Selective) and recompute victims no adjoint op reads for value
        // (Block); the backward reads them for shape only (a stub) or not at
        // all. Recomputed: victims the backward reads for value, redrawn from
        // the key by `nsl_tensor_dropout_apply`.
        let (freed, replayed) = match ccr_plan {
            Some(p) => {
                let replayed: std::collections::HashSet<crate::wengert::VarId> = p
                    .recompute_clones
                    .values()
                    .filter(|v| outputs.contains(v))
                    .copied()
                    .collect();
                let freed = outputs
                    .iter()
                    .filter(|v| !replayed.contains(v))
                    .filter(|v| {
                        p.per_segment_released.iter().flatten().any(|r| r == *v)
                            || p.free_eligible.contains(v)
                    })
                    .count();
                (freed, replayed.len())
            }
            None => (0, 0),
        };
        nsl_log::nsl_log!(
            INFO,
            "dropout",
            "[dropout] {keys} dropout(s) keep a 32-byte key and redraw their mask in the backward; \
             {freed} of {} output(s) freed after their block (read for shape only), \
             {replayed} recomputed from the key",
            outputs.len()
        );
        Ok(())
    }
}
