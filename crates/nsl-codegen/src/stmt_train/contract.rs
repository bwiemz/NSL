//! Section 2 of the train block: resolve the optimizer / scheduler /
//! callbacks contract, compile the `data:` section and the bare
//! statements, refuse the compositions the Muon perf flags do not lower,
//! and plan FASE.
//!
//! Moved out of `compile_train_block_inner` byte-for-byte (roadmap A1).
//! This is the block the roadmap calls the natural `TrainPlan` seed: it
//! reads the train block and the resolved configuration and produces the
//! eighteen bindings everything after it lowers from — which is what
//! [`TrainContract`] is. The driver destructures it, so every binding
//! keeps the name it had as a local, and the rest of the function is
//! untouched.
//!
//! The accept path is pinned by `tests/train_clif_snapshots.rs` (28
//! snapshots across the optimizer / scheduler / callback fixtures); the
//! refusal paths by the CLI composition gates, which pin each message to
//! this file (`feature_rules.rs`, `STMT_CONTRACT`); the `[fase]` planner
//! lines by `exec_markers.rs` and `fase_decorator_activation_gate.rs`.

use cranelift_frontend::FunctionBuilder;
use nsl_ast::block::TrainSection;
use nsl_semantic::train_config::TrainConfigPurpose;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::param_roles::NoDecayScope;
use crate::stmt::is_data_section_config_pair;

/// What section 2 resolves: the optimizer's scalars, the scheduler, the
/// step body and callbacks, the pass-scheduler handle and the FASE plan.
/// Field names are the driver's binding names.
pub(crate) struct TrainContract {
    pub(crate) optimizer_name: String,
    pub(crate) lr_value: f64,
    pub(crate) momentum_value: f64,
    pub(crate) dampening_value: f64,
    pub(crate) weight_decay_value: f64,
    pub(crate) no_decay_scope: NoDecayScope,
    pub(crate) nesterov_value: bool,
    pub(crate) beta1_value: f64,
    pub(crate) beta2_value: f64,
    pub(crate) eps_value: f64,
    pub(crate) ns_steps_value: f64,
    pub(crate) adamw_lr_value: Option<f64>,
    pub(crate) scheduler: Option<nsl_semantic::optim_config::ResolvedScheduler>,
    /// The `step(param):` body and its parameter symbol (a train block
    /// without a step section is refused inside).
    pub(crate) step_body: nsl_ast::stmt::Block,
    pub(crate) step_param_sym: nsl_ast::Symbol,
    pub(crate) callbacks: Vec<nsl_ast::block::CallbackDef>,
    pub(crate) fase_plan: crate::fase::FasePlan,
    pub(crate) fase_deferred: bool,
    /// `first_moment_dtype="bf16"`: Adam/AdamW keep `m` in bf16.
    pub(crate) first_moment_bf16: bool,
}

/// Whether any train or distill block in `stmts` — at any depth: top level,
/// decorated, inside a function body or a loop — asks its optimizer for
/// `first_moment_dtype="bf16"`. `main` reads this to record `m1=bf16` in the
/// execution fingerprint before any block compiles; the train-block lowering
/// refuses a block that asks for it when this scan did not see it. A
/// syntactic scan: the resolver validates the value when the block compiles.
pub(crate) fn program_requests_bf16_first_moment(
    arena: &nsl_ast::arena::AstArena,
    stmts: &[nsl_ast::StmtId],
    resolve_sym: &dyn Fn(nsl_ast::Symbol) -> String,
) -> bool {
    use nsl_ast::arena::AstArena;
    use nsl_ast::TrainSectionSlice;
    use nsl_ast::expr::ExprKind;
    use nsl_ast::stmt::StmtKind;
use nsl_ast::StmtId;
    use nsl_ast::visitor::{walk_stmt, Visitor};

    struct Scan<'a> {
        resolve_sym: &'a dyn Fn(nsl_ast::Symbol) -> String,
        found: bool,
    }
    impl Scan<'_> {
        fn expr_asks_bf16(&self, arena: &AstArena, expr: nsl_ast::ExprId) -> bool {
            let ExprKind::Call { args, .. } = arena.expr_kind(expr) else {
                return false;
            };
            arena.args(*args).iter().any(|a| {
                a.name.is_some_and(|n| (self.resolve_sym)(n) == "first_moment_dtype")
                    && matches!(arena.expr_kind(a.value), ExprKind::StringLiteral(s) if arena.str(*s) == "bf16")
            })
        }

        fn asks(&self, arena: &AstArena, config: nsl_ast::ArgSlice, sections: TrainSectionSlice) -> bool {
            let in_config = arena.args(config).iter().any(|arg| {
                arg.name.is_some_and(|n| (self.resolve_sym)(n) == "optimizer")
                    && self.expr_asks_bf16(arena, arg.value)
            });
            in_config
                || arena.train_sections(sections).iter().any(|section| {
                    let TrainSection::Optimizer(expr) = section else {
                        return false;
                    };
                    self.expr_asks_bf16(arena, *expr)
                })
        }
    }
    impl Visitor for Scan<'_> {
        fn visit_stmt(&mut self, arena: &AstArena, stmt_id: StmtId) {
            if self.found {
                return;
            }
            self.found = match arena.stmt_kind(stmt_id) {
                StmtKind::TrainBlock(train) => self.asks(arena, train.config, train.sections),
                StmtKind::DistillBlock(distill) => self.asks(arena, distill.config, distill.sections),
                _ => false,
            };
            walk_stmt(self, arena, stmt_id);
        }
    }

    let mut scan = Scan { resolve_sym, found: false };
    for &stmt in stmts {
        scan.visit_stmt(arena, stmt);
    }
    scan.found
}

impl Compiler<'_> {
    /// Resolve the train block's contract (see the module header).
    pub(crate) fn resolve_train_contract(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        train: &nsl_ast::block::TrainBlock,
        grad_accumulation_steps: i64,
        grad_clip: f64,
        purpose: TrainConfigPurpose,
    ) -> Result<TrainContract, CodegenError> {
        // Same ONE-resolver pattern as the header above: nsl-semantic owns
        // the closed per-optimizer kwarg tables, the scheduler name/kwarg
        // tables WITH their defaults (per optimizer and per scheduler), and
        // the no_decay role validation. The old inline parse here matched
        // known kwargs with `_ => {}` (a typo'd `lrr=` silently trained at
        // the default lr), dropped known kwargs whose literal shape didn't
        // match (`momentum=1` — an int — kept 0.0), skipped positional
        // args, resolved duplicates last-wins, and let an unknown
        // scheduler name fall through to "no change" (constant lr).
        let header_optimizer = self
            .arena
            .args(train.config)
            .iter()
            .find(|a| a.name.is_some_and(|n| self.resolve_sym(n) == "optimizer"))
            .map(|a| a.value);
        let optim_cfg = nsl_semantic::optim_config::resolve_optim_config_with_header(
            &self.arena,
            header_optimizer,
            train.sections,
            train.span,
            &|sym| self.resolve_sym(sym).to_string(),
            purpose,
        )
        .map_err(|diags| {
            let msgs: Vec<String> = diags.into_iter().map(|d| d.message).collect();
            CodegenError::new(format!(
                "optimizer config refused: {}",
                msgs.join("; ")
            ))
        })?;

        let optimizer_name = optim_cfg.optimizer.kind.as_str().to_string();
        let lr_value: f64 = optim_cfg.optimizer.lr;
        let momentum_value: f64 = optim_cfg.optimizer.momentum;
        let dampening_value: f64 = optim_cfg.optimizer.dampening;
        let weight_decay_value: f64 = optim_cfg.optimizer.weight_decay;
        // AdamW parameter groups (`no_decay=[...]`). Empty = every param
        // decays, bit-identical to before this existed.
        let no_decay_scope = crate::param_roles::NoDecayScope {
            static_roles: optim_cfg.optimizer.no_decay_static_roles.clone(),
            exempt_non_rank2: optim_cfg.optimizer.no_decay_exempt_non_rank2,
        };
        let nesterov_value: bool = optim_cfg.optimizer.nesterov;
        let beta1_value: f64 = optim_cfg.optimizer.beta1;
        let beta2_value: f64 = optim_cfg.optimizer.beta2;
        let eps_value: f64 = optim_cfg.optimizer.eps;
        // P5 Muon: Newton-Schulz iteration depth (spec default 5).
        let ns_steps_value: f64 = optim_cfg.optimizer.ns_steps;
        // P1 Muon item 5: separate learning rate for the AdamW arm of the
        // mixed Muon/AdamW step (embeddings/head/vectors). None → the
        // AdamW arm follows `lr` exactly. Threaded as a RATIO of lr so a
        // scheduler modulates both arms coherently.
        let adamw_lr_value: Option<f64> = optim_cfg.optimizer.adamw_lr;
        // Fully validated, defaults applied (including one_cycle's
        // max_lr = 10x lr) — the lowering at 7g2 just emits constants.
        let scheduler: Option<nsl_semantic::optim_config::ResolvedScheduler> =
            optim_cfg.scheduler;
        let mut step_body: Option<(nsl_ast::stmt::Block, nsl_ast::Symbol)> = None;
        let mut callbacks: Vec<nsl_ast::block::CallbackDef> = Vec::new();
        let loaders_before = state.cleanup.dataloader_vars.len();

        let sections: Vec<_> = self.arena.train_sections(train.sections).to_vec();
        for section in &sections {
            match section {
                TrainSection::Optimizer(_) => {
                    // Fully consumed by resolve_optim_config above —
                    // constructor name, per-optimizer kwarg namespace,
                    // literal/range validation, no_decay roles, and the
                    // per-optimizer defaults all live in the resolver.
                }
                TrainSection::Step { param, body } => {
                    step_body = Some((*body, *param));
                }
                TrainSection::Callbacks(cbs) => {
                    callbacks.extend_from_slice(self.arena.callbacks(*cbs));
                }
                TrainSection::Scheduler(_) => {
                    // Fully consumed by resolve_optim_config above — name
                    // canonicalization, per-scheduler kwarg namespace, and
                    // the defaults all live in the resolver.
                }
                TrainSection::Data(stmts) => {
                    // Compile data section stmts — typically creates a DataLoader.
                    // `key = expr` config pairs (e.g. `source = PretrainCorpus`)
                    // are PCA-detection metadata consumed via the AST walker in
                    // `pca_activation.rs`; they MUST NOT flow through
                    // `compile_assign`, which would try to look up `key` as a
                    // variable. Skip the allowlisted keys here and let
                    // anything else (statements, future loader builders) go
                    // through the standard compile path. Keep this list in
                    // sync with `nsl-semantic/src/checker/block.rs`
                    // (`DATA_SECTION_KEYS`).
                    let stmts: Vec<_> = self.arena.stmts(*stmts).to_vec();
                    for stmt in stmts {
                        if is_data_section_config_pair(&self.arena, stmt, self.interner) {
                            continue;
                        }
                        self.compile_stmt(builder, state, stmt)?;
                    }
                }
                // Bare statements in a train block execute once, pre-training,
                // in source position — same treatment as Data-section
                // statements (the semantic checker already declared their
                // symbols). These were previously silently dropped.
                TrainSection::Stmt(s) => {
                    self.compile_stmt(builder, state, *s)?;
                }
                // Deferral-must-refuse: these sections parse and type-check but
                // are not executed — silently dropping them meant documented
                // eval/best-checkpoint logic never ran with no diagnostic.
                TrainSection::Eval { .. } => {
                    return Err(CodegenError::new(
                        "train block `eval:` sections are not yet executed; move \
                         evaluation logic into an `on_epoch` callback (which \
                         receives the epoch and loss) so it actually runs",
                    ));
                }
                TrainSection::Distribute(_) => {
                    return Err(CodegenError::new(
                        "train block `distribute:` sections are not supported; \
                         configure distribution via the @pipeline decorator / \
                         CLI options instead",
                    ));
                }
            }
        }

        // The loop trains on the most recently created loader. With several in
        // scope and a TensorLoader among them, that is easily the evaluation
        // loader, so the train block has to create its own.
        let loaders = &state.cleanup.dataloader_vars;
        if loaders.len() - loaders_before != 1
            && loaders.len() > 1
            && loaders.iter().any(|dl| state.cleanup.row_loader_vars.contains(dl))
        {
            return Err(CodegenError::new(format!(
                "this train block would train on the last of the {} data loaders in scope; \
                 say which one to train on by creating it in the block's `data:` section \
                 (`data:` then `let loader = TensorLoader(x, y, batch_size=32)`), or create the \
                 other loaders after the train block",
                loaders.len()
            )));
        }

        // (Missing-optimizer refusal, the per-optimizer defaults, and
        // the adamw_lr x lr guard all moved into resolve_optim_config —
        // they now fire at `nsl check` time too, and identically on the
        // pipelined path.)

        // Muon perf campaign (`--muon-batch-ns`): the batched engine is
        // wired into the FullBuffer optimizer loop only. Every path where
        // it would silently not batch (or corrupt state) refuses loudly.
        if self.compile_options.muon.batch_ns {
            if optimizer_name != "muon" {
                return Err(CodegenError::new(format!(
                    "--muon-batch-ns requires the muon optimizer (train block \
                     uses '{optimizer_name}'). Drop the flag"
                )));
            }
            if self.compile_options.train.layerwise_accum {
                return Err(CodegenError::new(
                    "--muon-batch-ns does not compose with --layerwise-accum \
                     yet: CSLA fires per-layer group updates at window \
                     boundaries, and cross-layer batching there would change \
                     the accumulation discipline. Drop one of the flags",
                ));
            }
            if self.compile_options.train.optim_state_offload {
                return Err(CodegenError::new(
                    "--muon-batch-ns does not compose with \
                     --optim-state-offload: the batched kernels update the \
                     momentum in place on the DEVICE, but offload keeps it \
                     host-resident. Use --muon-resident-momentum (device m) \
                     or drop one of the flags",
                ));
            }
            if self.compile_options.muon.state_bf16 {
                return Err(CodegenError::new(
                    "--muon-batch-ns does not compose with --muon-state-dtype \
                     bf16: the batched kernels read/write f32 momentum \
                     directly. Drop one of the flags",
                ));
            }
            if self.compile_options.train.param_dtype_bf16sr {
                return Err(CodegenError::new(
                    "--muon-batch-ns does not compose with --param-dtype \
                     bf16-sr: the batched kernels read/write f32 params \
                     directly. Drop one of the flags",
                ));
            }
            if self.features.zero_stage.filter(|&s| s >= 1).is_some() {
                return Err(CodegenError::new(
                    "--muon-batch-ns does not compose with --zero-stage: the \
                     batch call updates every listed param, but ZeRO shards \
                     ownership per rank. Drop one of the flags",
                ));
            }
        }

        // Muon perf campaign (`--muon-resident-momentum`): only meaningful
        // under offload, and only for the muon optimizer's routed params.
        if self.compile_options.muon.resident_momentum {
            if optimizer_name != "muon" {
                return Err(CodegenError::new(format!(
                    "--muon-resident-momentum requires the muon optimizer \
                     (train block uses '{optimizer_name}'). Drop the flag"
                )));
            }
            if !self.compile_options.train.optim_state_offload {
                return Err(CodegenError::new(
                    "--muon-resident-momentum is only meaningful with \
                     --optim-state-offload (without offload the momentum is \
                     already device-resident). Drop the flag",
                ));
            }
            if self.compile_options.muon.state_bf16 {
                return Err(CodegenError::new(
                    "--muon-resident-momentum does not compose with \
                     --muon-state-dtype bf16 (the bf16 envelope owns the \
                     momentum layout). Drop one of the flags",
                ));
            }
            if self.features.zero_stage.filter(|&s| s >= 1).is_some() {
                return Err(CodegenError::new(
                    "--muon-resident-momentum does not compose with \
                     --zero-stage (owner-gated moment allocation). Drop one \
                     of the flags",
                ));
            }
        }

        let (step_body, step_param_sym) =
            step_body.ok_or_else(|| CodegenError::new("train block requires a step section"))?;

        // FASE: plan the backward rewrite.  Passthrough (N=1) and FullBuffer
        // (Lion, Unknown) fall through to the existing accum-buffer path
        // below.  Deferred routes through stmt_fase.
        //
        // Milestone A: the `@fase(...)` decorator captured by the Decorated
        // arm configures the plan here — previously its validated config was
        // discarded at the checker and the two knobs below were hard-coded.
        // `take()` so a later train block never inherits this one's config.
        let fase_decorator = self.fase_decorator.take();
        let fase_forced_mode = fase_decorator.as_ref().and_then(|d| match d.mode {
            nsl_semantic::cftp::FaseMode::Auto => None,
            nsl_semantic::cftp::FaseMode::Off => Some(crate::fase::FaseForce::Off),
            nsl_semantic::cftp::FaseMode::FullBuffer => {
                Some(crate::fase::FaseForce::FullBuffer)
            }
            nsl_semantic::cftp::FaseMode::Deferred => Some(crate::fase::FaseForce::Deferred),
        });
        let fase_cfg = crate::fase::FaseConfig {
            accumulation: grad_accumulation_steps.max(1) as u32,
            optimizer: crate::fase::FaseOptimizer::parse(&optimizer_name),
            grad_clip: if grad_clip < f64::MAX { Some(grad_clip) } else { None },
            lr: lr_value,
            beta1: beta1_value,
            beta2: beta2_value,
            eps: eps_value,
            weight_decay: weight_decay_value,
            momentum: momentum_value,
            allow_v_approx: fase_decorator.as_ref().map(|d| d.allow_v_approx).unwrap_or(true),
            forced_mode: fase_forced_mode,
        };
        // SGD under accumulation is lowered as the bare `theta -= lr *
        // mean(g)` (`fase_optimizer::emit_sgd`): the plan carries no
        // momentum, the velocity buffer is allocated and never read, and
        // weight decay, dampening and Nesterov are not applied at all. With
        // `grad_accumulation = 1` the same optimizer line runs the stdlib
        // `sgd_step`, which honours all four — so the same source trained
        // two different models. Refuse until the accumulated step implements
        // them, as `Adam(weight_decay=..)` is refused for the same reason.
        if grad_accumulation_steps > 1
            && fase_cfg.optimizer == crate::fase::FaseOptimizer::Sgd
            && (momentum_value != 0.0 || weight_decay_value != 0.0 || dampening_value != 0.0 || nesterov_value)
        {
            return Err(CodegenError::new(format!(
                "SGD(momentum={momentum_value}, dampening={dampening_value}, weight_decay={weight_decay_value},                  nesterov={nesterov_value}) with grad_accumulation={grad_accumulation_steps} is not supported:                  the accumulated SGD step applies plain `theta -= lr * mean(g)` and would silently ignore                  momentum, dampening, weight decay and Nesterov. Use grad_accumulation=1, plain SGD(lr=..),                  or AdamW"
            )));
        }
        // Milestone C: SCHEDULED, with the body widened through the driver's
        // muon x --layerwise-accum rewrite and the disposition re-record —
        // the scheduler prints `<- FASE disposition=` right after the body
        // returns, and a body that ended at `fase::plan` would print the
        // pass's self-report which the driver overwrites just below
        // (Declined flipped to Applied on the muon arm), leaving the trace
        // line disagreeing with the report. tape=None: TapeAccess::None, and
        // no WengertTape exists yet (the extractor is built ~1,900 lines
        // down). finish() is vacuous (FASE publishes no channel) but keeps
        // the template uniform. FASE's real staleness guard is value-level —
        // the fase_fused divergence refusal at the WGGO replan site — and
        // stays where it is.
        //
        // The body is fallible (the Milestone A `@fase(...)` decorator
        // refusals below), so it returns a Result that the site unwraps
        // AFTER finish() — the same `??` shape as the WGGO site. The
        // postconditions still run on the refusal path; keeping the checks
        // inside the window is what makes the decorator's verdict part of
        // the scheduled pass rather than a driver-side afterthought.
        let sched = self.passes.scheduler();
        let fase_plan = sched.schedule("FASE", None, || {
        let plan = match self.bus.wggo_overrides() {
            Some(o) => {
                let mut fused: Vec<bool> = o.per_layer.iter().map(|p| p.fase_fused).collect();
                // Diagnostic knob: NSL_FASE_FUSED_OVERRIDE="1,0,..." replaces
                // the plan's per-layer fase_fused pattern (layer order = the
                // WGGO override order). Used by the mixed-mode differential
                // tests to pin a deterministic mode table; the layer registry
                // (names → params) still comes from the real WGGO overrides.
                if let Ok(spec) = std::env::var("NSL_FASE_FUSED_OVERRIDE") {
                    // Strict parse: only 0/1/true/false are meaningful. Any
                    // other token (including an empty-but-set variable, or
                    // "True"/"yes") rejects the WHOLE spec with a warning —
                    // silently mapping unrecognized tokens to FullBuffer
                    // would flip production mode tables on a typo'd or
                    // stray exported variable.
                    let forced: Option<Vec<bool>> = spec
                        .split(',')
                        .map(|t| match t.trim() {
                            "1" | "true" => Some(true),
                            "0" | "false" => Some(false),
                            _ => None,
                        })
                        .collect();
                    match forced {
                        Some(forced) if forced.len() == fused.len() => {
                            nsl_log::nsl_log!(INFO, "fase", 
                                "[fase] NSL_FASE_FUSED_OVERRIDE applied: {spec} \
                                 (replacing plan fase_fused for {} layers)",
                                fused.len()
                            );
                            fused = forced;
                        }
                        Some(forced) => {
                            nsl_log::nsl_log!(WARN, "fase", 
                                "[fase] NSL_FASE_FUSED_OVERRIDE ignored: {} entries \
                                 for {} WGGO layers",
                                forced.len(),
                                fused.len()
                            );
                        }
                        None => {
                            nsl_log::nsl_log!(WARN, "fase", 
                                "[fase] NSL_FASE_FUSED_OVERRIDE ignored: \
                                 unrecognized token in '{spec}' (only 0/1/true/false)"
                            );
                        }
                    }
                }
                crate::fase::plan_with_overrides(&fase_cfg, &fused)
            }
            None => crate::fase::plan(&fase_cfg),
        };

        // Render FaseModeInfeasible diagnostics to stderr in the same format
        // as CSHA / WRGA / CPDT so the Phase 3 decision explainer parses
        // uniformly.
        for diag in &plan.override_diagnostics {
            let reason_str = match &diag.reason {
                crate::wggo_overrides::OverrideRejectReason::FaseModeInfeasible {
                    optimizer,
                    global_mode,
                } => format!("{:?}_optimizer_global_mode_{:?}", optimizer, global_mode)
                    .to_lowercase(),
                other => format!("{:?}", other),
            };
            nsl_log::nsl_log!(INFO, "fase", 
                "[fase] layer:{} wggo-override-rejected requested={} applied={} reason={}",
                diag.layer_index, diag.requested, diag.applied, reason_str
            );
        }
        // FASE Codegen Phase 2+3 shipped: the accumulation loop `ga_body`
        // below dispatches per-param via a `.rodata` mode table built from
        // WGGO's per-layer decisions (see `mode_table_base` allocation below
        // + `emit_fase_mode_branch` in stmt_fase.rs), and the optimizer step
        // dispatches per-param through `emit_unified_optim_step_dispatch`.
        // Two-phase clip honors mixed tables on the source-AD hook path
        // (the only one where a mode table exists): the hook accumulates
        // every param with the scaled window-mean convention, so Phase A's
        // global norm is uniform across modes, and Phase B applies the
        // shared clip factor in both dispatch arms.
        // See docs/superpowers/specs/2026-04-15-fase-codegen-phase2-design.md.
        //
        // P1 Muon item 11: under the layerwise schedule, muon runs a
        // Deferred-SHAPED "separate-accumulator" plan — the window backward
        // accumulates the window-MEAN gradient into m_partial (the plan's
        // own accum_scale of 1/N, the convention of every other
        // accumulation path, so the boundary muon_step consumes
        // bit-identical input to the non-CSLA path) and the
        // per-layer group updates dispatch the stdlib muon_step instead of
        // a fused elementwise recipe (see emit_csla_group_update's muon
        // arm). Off the layerwise path muon keeps its FullBuffer plan —
        // this override is CSLA-scoped on purpose. The exact one-buffer
        // "classical Muon" accumulation (folding the window sum into the
        // momentum buffer itself) is intentionally NOT this mode; it would
        // ship as a separately named mode when it lands.
        let mut plan = plan;
        if optimizer_name == "muon" && self.compile_options.train.layerwise_accum {
            plan.mode = crate::fase::FaseMode::Deferred;
            plan.rationale = format!(
                "{} (muon x layerwise-accum: Deferred-shaped window-mean \
                 accumulation, stdlib muon_step at group updates)",
                plan.rationale
            );
        }
        let plan = plan;

        // Milestone A: the decorator checks sit AFTER the muon x
        // --layerwise-accum rewrite above — review caught the first version
        // running them before it, which refused `@fase(mode = deferred)` on
        // exactly the build that delivers Deferred, and let the rewrite
        // silently override `@fase(mode = off)` while the witness printed
        // the stale mode.
        //
        // A forced-off/full_buffer decorator that the muon rewrite would
        // override is a CONFLICT, not a precedence question: the rewrite
        // exists because layerwise muon requires the Deferred window, so
        // honouring the decorator would break the schedule and ignoring it
        // would break the decorator's contract. Refuse with both facts.
        if matches!(
            fase_forced_mode,
            Some(crate::fase::FaseForce::Off | crate::fase::FaseForce::FullBuffer)
        ) && plan.mode == crate::fase::FaseMode::Deferred
        {
            return Err(CodegenError::new(
                "@fase(mode = off/full_buffer) conflicts with the muon x \
                 --layerwise-accum schedule, which requires the Deferred \
                 accumulation window. Remove the decorator, or drop \
                 --layerwise-accum / switch the optimizer"
                    .to_string(),
            ));
        }

        // `@fase(mode = deferred)` is a REQUIREMENT, not a preference —
        // checked against the FINAL mode (post-rewrite). If the build could
        // not produce Deferred, refuse with requested-vs-derived rather than
        // silently downgrading (transformation-precondition-refusal).
        if matches!(fase_forced_mode, Some(crate::fase::FaseForce::Deferred))
            && plan.mode != crate::fase::FaseMode::Deferred
        {
            return Err(CodegenError::new(format!(
                "@fase(mode = deferred) cannot be honoured: requested the \
                 Deferred envelope, but the build derived {:?} — {}. \
                 Use @fase(mode = auto) to accept the derived mode, or \
                 change the optimizer/accumulation so Deferred is feasible",
                plan.mode, plan.rationale,
            )));
        }

        // The @fase activation witness — the FINAL mode, after every
        // rewrite. Emitted only when the decorator is present, so vanilla
        // builds' stderr is unchanged.
        if fase_decorator.is_some() {
            nsl_log::nsl_log!(INFO, "fase", 
                "[fase] @fase decorator applied: mode={:?} v_approx={} — {}",
                plan.mode, fase_cfg.allow_v_approx, plan.rationale,
            );
        }
        // Item 3: re-record FASE's disposition AFTER the driver's own rewrite
        // above. `fase::plan` is accurate about the pass and can be wrong
        // about the build: the muon x --layerwise-accum arm overwrites `mode`
        // and `rationale` here, and a `Passthrough` plan flipped to `Deferred`
        // would otherwise leave the report saying "declined, mode off" for a
        // build in which FASE is active. Last-wins in `record_disposition` is
        // what makes the later, build-truthful statement the one that shows.
        //
        // The disposition payload deliberately carries no mode string
        // (`&'static str` only, and `rationale` is a runtime `String`), so the
        // phase count is what is reported; the mode itself stays visible in
        // the existing `[fase]` diagnostics.
        if matches!(fase_forced_mode, Some(crate::fase::FaseForce::Off)) {
            // Milestone A: `@fase(mode = off)` with accumulation > 1 plans
            // the FullBuffer fallback, but reporting that as "applied" would
            // tell a user who turned FASE OFF that it ran — record the
            // decline the request actually was.
            crate::pass_trace::record_disposition("FASE", crate::pass_trace::PassDisposition::Declined {
                reason: crate::pass_trace::DeclineReason::FeatureDisabled("@fase(mode = off)"),
            });
        } else if plan.mode == crate::fase::FaseMode::Passthrough {
            crate::pass_trace::record_disposition("FASE", crate::pass_trace::PassDisposition::Declined {
                reason: crate::pass_trace::DeclineReason::ModeOff,
            });
        } else {
            crate::pass_trace::record_disposition("FASE", crate::pass_trace::PassDisposition::Applied {
                rewrites: plan.backward_phases.len(),
            });
        }
        Ok(plan)
        })
        .map_err(CodegenError::new)?
        .finish(&self.bus)
        .map_err(CodegenError::new)??;
        let fase_deferred = fase_plan.mode == crate::fase::FaseMode::Deferred;

        // Single-step GPU BF16 FASE unification: when targeting CUDA with
        // `precision="bf16"` and `grad_accumulation=1`, promote Adam/AdamW into
        // the Deferred FASE hook + multi-tensor fused optimizer path (without
        // altering `fase::plan` unit semantics or refusing `first_moment_dtype="bf16"`
        // on single-step GPU BF16).
        let first_moment_bf16 = optim_cfg.optimizer.first_moment_dtype
            == nsl_semantic::optim_config::MomentDtype::Bf16;
        let os4_storage =
            self.param_storage == Some(nsl_semantic::train_config::ParamDtype::Os4);
        let (fase_plan, fase_deferred) = if os4_storage
            && self.activation_bf16
            && matches!(optimizer_name.as_str(), "adamw" | "adam" | "muon")
            && !self.compile_options.diagnostics.training_reference
            && !self.compile_options.train.layerwise_accum
            && !self.compile_options.train.optim_state_offload
            && self.features.zero_stage.is_none()
            && !self.bus.has_wggo_overrides()
        {
            let mut p = fase_plan;
            p.mode = crate::fase::FaseMode::Deferred;
            p.two_phase_clip = grad_clip < f64::MAX;
            #[cfg(feature = "experimental-fase")]
            {
                p.backward_phases = vec![if p.two_phase_clip {
                    crate::fase::BackwardPhase::FinalTwoPhase
                } else {
                    crate::fase::BackwardPhase::FinalFused
                }];
            }
            #[cfg(not(feature = "experimental-fase"))]
            {
                p.backward_phases = vec![crate::fase::BackwardPhase];
            }
            p.rationale = format!("{optimizer_name} (OS4 zero-master FASE compressed-grad path)");
            (p, true)
        } else if grad_accumulation_steps == 1
            && self.cuda_sm().is_some()
            && self.activation_bf16
            && matches!(optimizer_name.as_str(), "adamw" | "adam")
            && !self.compile_options.diagnostics.training_reference
            && !self.compile_options.diagnostics.grad_integrity
            && !self.compile_options.train.layerwise_accum
            && !self.compile_options.train.optim_state_offload
            && self.features.zero_stage.is_none()
            && !self.bus.has_wggo_overrides()
            && !matches!(
                fase_forced_mode,
                Some(crate::fase::FaseForce::Off | crate::fase::FaseForce::FullBuffer)
            )
            && std::env::var("NSL_GPU_SINGLE_STEP_FASE").ok().as_deref() != Some("0")
        {
            let mut p = fase_plan;
            p.mode = crate::fase::FaseMode::Deferred;
            p.two_phase_clip = grad_clip < f64::MAX;
            #[cfg(feature = "experimental-fase")]
            {
                p.backward_phases = vec![if p.two_phase_clip {
                    crate::fase::BackwardPhase::FinalTwoPhase
                } else {
                    crate::fase::BackwardPhase::FinalFused
                }];
            }
            #[cfg(not(feature = "experimental-fase"))]
            {
                p.backward_phases = vec![crate::fase::BackwardPhase];
            }
            p.rationale = format!("{optimizer_name} (single-step GPU bf16 FASE fused path)");
            (p, true)
        } else {
            (fase_plan, fase_deferred)
        };

        // `first_moment_dtype="bf16"` lives in the fused AdamW kernels (the
        // multi-tensor step and its per-parameter twin read and write a bf16
        // `m`) and in the state allocation. Every path that would hand the
        // bf16 buffer to arithmetic written for f32 refuses here.
        if first_moment_bf16 {
            let refuse = |why: &str| {
                Err(CodegenError::new(format!(
                    "first_moment_dtype=\"bf16\" {why}. Drop the argument (or the \
                     conflicting setting)"
                )))
            };
            if !fase_deferred && optimizer_name != "lion" {
                return refuse(&format!(
                    "needs the FASE-Deferred plan (grad_accumulation >= 2 with Adam/AdamW) or \
                     Lion's fused multi-tensor step; this block's plan is {:?} — {}",
                    fase_plan.mode, fase_plan.rationale
                ));
            }
            if self.compile_options.diagnostics.training_reference {
                return refuse("needs the fused multi-tensor step, which --training-reference disables");
            }
            if std::env::var("NSL_FASE_FUSED_STEP").ok().as_deref() == Some("0") {
                return refuse("needs the fused multi-tensor step, which NSL_FASE_FUSED_STEP=0 disables");
            }
            if self.compile_options.train.optim_state_offload {
                return refuse("does not compose with --optim-state-offload yet (the offload staging is f32)");
            }
            if self.compile_options.train.layerwise_accum {
                return refuse("does not compose with --layerwise-accum yet");
            }
            if self.features.zero_stage.is_some() {
                return refuse("does not compose with --zero-stage yet (sharded moments are f32)");
            }
            if self.features.param_dtype_bf16sr {
                return refuse("does not compose with --param-dtype bf16-sr yet");
            }
            if self.compile_options.wggo.moment_precision
                || self.compile_options.wggo.memory_budget_bytes.is_some()
            {
                return refuse(
                    "does not compose with --wggo-moment-precision / --wggo-memory-budget \
                     (two owners for the first moment's dtype)",
                );
            }
            if self.bus.has_wggo_overrides() {
                return refuse(
                    "does not compose with a WGGO plan's per-layer optimizer modes (a \
                     FullBuffer-routed parameter would take the f32 stdlib step); drop --wggo",
                );
            }
            if !self.features.program_first_moment_bf16 {
                // A checkpoint must say which m it holds: without the
                // fingerprint key a resume could not refuse the other dtype.
                return Err(CodegenError::new(
                    "first_moment_dtype=\"bf16\" is supported only in train blocks of the \
                     program being built, where the execution fingerprint records it; this \
                     block was not seen by that scan (a train block in an imported module, \
                     or compiled without the program's main, e.g. under `nsl test`)",
                ));
            }
        }

        Ok(TrainContract {
            optimizer_name,
            lr_value,
            momentum_value,
            dampening_value,
            weight_decay_value,
            no_decay_scope,
            nesterov_value,
            beta1_value,
            beta2_value,
            eps_value,
            ns_steps_value,
            adamw_lr_value,
            scheduler,
            step_body,
            step_param_sym,
            callbacks,
            fase_plan,
            fase_deferred,
            first_moment_bf16,
        })
    }
}

/// Eligibility predicate for Lion's fused multi-tensor KIR step
/// (`nsl_fase_fused_lion_multi_f32{,_mbf16}{,_keepmp}`).
///
/// Lion always takes `FaseMode::FullBuffer` (because `sign(β₁·m + (1-β₁)·g)`
/// requires the full window gradient), so its multi-tensor eligibility checks
/// the optimizer name plus the absence of incompatible envelopes rather than
/// `fase_deferred`.
pub(crate) fn lion_multi_tensor_eligible(
    optimizer_name: &str,
    training_reference: bool,
    fused_step_enabled: bool,
    multi_step_enabled: bool,
    optim_state_offload: bool,
    layerwise_accum: bool,
    zero_enabled: bool,
    has_mode_table: bool,
    has_cpdt_precision: bool,
) -> bool {
    optimizer_name == "lion"
        && !training_reference
        && fused_step_enabled
        && multi_step_enabled
        && !optim_state_offload
        && !layerwise_accum
        && !zero_enabled
        && !has_mode_table
        && !has_cpdt_precision
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lion_multi_tensor_eligibility_respects_all_envelopes() {
        assert!(lion_multi_tensor_eligible(
            "lion", false, true, true, false, false, false, false, false
        ));
        assert!(!lion_multi_tensor_eligible(
            "adamw", false, true, true, false, false, false, false, false
        ));
        assert!(!lion_multi_tensor_eligible(
            "lion", true, true, true, false, false, false, false, false
        ));
        assert!(!lion_multi_tensor_eligible(
            "lion", false, false, true, false, false, false, false, false
        ));
        assert!(!lion_multi_tensor_eligible(
            "lion", false, true, false, false, false, false, false, false
        ));
        assert!(!lion_multi_tensor_eligible(
            "lion", false, true, true, true, false, false, false, false
        ));
        assert!(!lion_multi_tensor_eligible(
            "lion", false, true, true, false, true, false, false, false
        ));
        assert!(!lion_multi_tensor_eligible(
            "lion", false, true, true, false, false, true, false, false
        ));
        assert!(!lion_multi_tensor_eligible(
            "lion", false, true, true, false, false, false, true, false
        ));
        assert!(!lion_multi_tensor_eligible(
            "lion", false, true, true, false, false, false, false, true
        ));
    }
}
