//! Item 20: a declarative registry of feature-composition rules.
//!
//! NSL has ~14 composable training features and a large body of pairwise rules
//! governing them — "A requires B", "A does not compose with B". Fifteen are
//! clap attributes (spread over twelve constrained fields); the rest live as
//! hand-written refusals deep in `stmt.rs` / `stmt_fase.rs` / the CLI, each
//! covered (if at all) by a bespoke test. Nothing tied the two halves
//! together, so three things can rot silently:
//!
//! 1. **`nsl run` and `nsl build` drift.** `args.rs` declares every shared flag
//!    TWICE (`BuildArgs`, `RunArgs`). A `conflicts_with` added to one and not
//!    the other means the same composition is refused by one subcommand and
//!    accepted by the other. They agree today; nothing enforces that.
//! 2. **A refusal is deleted or reworded** and the composition becomes
//!    silently permitted. The repo's `Deferral must refuse` doctrine says an
//!    unsupported combination must fail loudly — but a deferral with no gate
//!    is one edit away from gone.
//! 3. **The registry itself lies.** The obvious failure of a hand-maintained
//!    table: it says a rule is enforced, the enforcement is gone, and the
//!    table's existence makes everyone stop checking.
//!
//! The gates in `tests/feature_composition_gate.rs` attack all three. (3) is
//! why nothing here is transcribed on trust: every entry is cross-checked
//! against the actual source — clap rules against the parsed attributes in
//! BOTH arg blocks, codegen rules against the refusal text in the file that
//! is supposed to contain it.
//!
//! # Rules can be enforced at two layers
//!
//! Several compositions are refused by BOTH clap and a source-level check —
//! `--weight-stream requires --layerwise-accum` is a clap attribute *and* a
//! `stmt.rs` refusal. Measured 2026-07-26: clap wins, so the `stmt.rs` arm is
//! unreachable by driving the binary and exists as defense-in-depth for
//! callers that build `CompileOptions` directly. Both are registered on
//! purpose — the source rule still needs the deleted-refusal gate — but only
//! the clap layer can be exercised end-to-end, which is why the subprocess
//! tier covers fewer rules than the registry holds.
//!
//! # What a rule does NOT assert
//!
//! That the composition is *correctly* refused for a good reason. This
//! registry pins the refusal's existence, location and message — not its
//! justification. Reading a rule as "this combination is genuinely
//! impossible" would be over-reading it; several are `yet`-flavoured
//! deferrals that should eventually become supported compositions, at which
//! point the rule is deleted rather than "fixed".

/// Which direction the constraint runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleKind {
    /// `flag` is meaningless or unsound without `other`.
    Requires,
    /// `flag` and `other` cannot both be active.
    Conflicts,
}

/// Where the rule is actually enforced — and therefore how it can be checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Enforcement {
    /// A clap attribute, rejected at argument-parse time. Must be present and
    /// IDENTICAL in both `BuildArgs` and `RunArgs`.
    Clap,
    /// A hand-written refusal in compiler or CLI code. `file` is repo-relative
    /// and `fragment` is a distinctive, whitespace-normalized slice of the
    /// user-facing message.
    Source {
        file: &'static str,
        fragment: &'static str,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct FeatureRule {
    /// The flag the rule is about, as the user types it (`--weight-stream`).
    pub flag: &'static str,
    pub kind: RuleKind,
    /// The partner flag. For clap rules this is whatever the attribute
    /// contains: usually the clap FIELD name (`weight_stream`), but it may also
    /// be an ArgGroup id (`source_ad_mode`) when the requirement is satisfiable
    /// by more than one flag. `flag_to_field` therefore does not necessarily
    /// map it to a real field.
    pub other: &'static str,
    pub enforcement: Enforcement,
}

const fn clap_rule(flag: &'static str, kind: RuleKind, other: &'static str) -> FeatureRule {
    FeatureRule {
        flag,
        kind,
        other,
        enforcement: Enforcement::Clap,
    }
}

const fn src_rule(
    flag: &'static str,
    kind: RuleKind,
    other: &'static str,
    file: &'static str,
    fragment: &'static str,
) -> FeatureRule {
    FeatureRule {
        flag,
        kind,
        other,
        enforcement: Enforcement::Source { file, fragment },
    }
}

/// The train-block driver (`compile_train_block` and its body), moved out
/// of `stmt.rs` whole (roadmap A1).
const STMT_DRIVER: &str = "crates/nsl-codegen/src/stmt_train/driver.rs";
/// Refusals raised once per COMPILE rather than per train block — see
/// `Compiler::finish_wgrad_admission`.
const CODEGEN_COMPILER: &str = "crates/nsl-codegen/src/compiler/mod.rs";
const STMT_FASE: &str = "crates/nsl-codegen/src/stmt_fase.rs";
const STMT_ADMISSION: &str = "crates/nsl-codegen/src/stmt_admission.rs";
/// Section 3 of the train block — the model/parameter-list build and the CPDT
/// moment-precision plan (roadmap A1).
const STMT_MODEL_PARAMS: &str = "crates/nsl-codegen/src/stmt_train/model_params.rs";
/// Sections 7e4–7g of the train block — the optimizer step (roadmap A1).
const STMT_OPTIMIZER_STEP: &str = "crates/nsl-codegen/src/stmt_train/optimizer_step.rs";
/// Section 7e3b, the CSLA window backward, peeled out of the driver
/// (roadmap A1).
const STMT_CSLA_WINDOW: &str = "crates/nsl-codegen/src/stmt_train/csla_window.rs";
/// Section 2 of the train block — the optimizer/scheduler contract and the
/// Muon perf-flag compositions (roadmap A1).
const STMT_CONTRACT: &str = "crates/nsl-codegen/src/stmt_train/contract.rs";
const CLI_RUN: &str = "crates/nsl-cli/src/commands/run.rs";
const CALIB: &str = "crates/nsl-codegen/src/calibration/binary_codegen.rs";
const CLI_CHECK: &str = "crates/nsl-cli/src/commands/check.rs";
const CLI_REPORTS: &str = "crates/nsl-cli/src/commands/build/reports.rs";
const CLI_OPTIONS: &str = "crates/nsl-cli/src/commands/build/options.rs";
const CLI_AST_SCAN: &str = "crates/nsl-cli/src/ast_scan.rs";
const CLI_CEP: &str = "crates/nsl-cli/src/commands/cep.rs";
const WGGO_SCORER: &str = "crates/nsl-codegen/src/wggo_gradient_scorer.rs";
const WGGO_FORCED_PRUNE: &str = "crates/nsl-codegen/src/wggo_forced_prune.rs";
const CPDT_CALIB: &str = "crates/nsl-codegen/src/bin/cpdt_calibrate.rs";
const ENTRY_POINTS: &str = "crates/nsl-codegen/src/compiler/entry_points.rs";

/// Every composition rule the compiler enforces, measured from the source
/// rather than recalled. Ordered by subsystem so a reader can see the shape
/// of each feature's envelope in one place.
pub const FEATURE_RULES: &[FeatureRule] = &[
    // ── clap-enforced (parse time; must match in BuildArgs AND RunArgs) ────
    // Item 10: the pin is meaningless without a DB to pin.
    clap_rule("--autotune-db-sha256", RuleKind::Requires, "autotune_db"),
    clap_rule("--zero-elementwise", RuleKind::Requires, "zero_stage"),
    clap_rule("--checkpoint-selective", RuleKind::Requires, "checkpoint_blocks"),
    clap_rule("--checkpoint-budget-mib", RuleKind::Requires, "checkpoint_blocks"),
    clap_rule("--checkpoint-stride", RuleKind::Requires, "checkpoint_blocks"),
    clap_rule("--checkpoint-compress", RuleKind::Requires, "checkpoint_selective"),
    clap_rule("--layerwise-accum", RuleKind::Requires, "checkpoint_blocks"),
    clap_rule("--weight-stream", RuleKind::Requires, "layerwise_accum"),
    clap_rule("--stream-arena", RuleKind::Requires, "weight_stream"),
    clap_rule("--stream-prefetch", RuleKind::Requires, "stream_arena"),
    clap_rule("--stream-async-writeback", RuleKind::Requires, "stream_arena"),
    // `source_ad_mode`, not `source_ad`: the group is satisfied by EITHER
    // `--source-ad` or `--pretrain-optimized`, because the bundle expands to
    // include source-AD long after clap has finished validating. Requiring the
    // bare field rejected `--pretrain-optimized --fuse-wgrad-accum` outright —
    // the pretraining bundle could not be combined with the two fusions it
    // exists to complement. See `source_ad_mode_group!` in args.rs.
    clap_rule("--fuse-rmsnorm-backward", RuleKind::Requires, "source_ad_mode"),
    clap_rule("--pretrain-optimized", RuleKind::Conflicts, "tape_ad"),
    // Item 7 (`--fuse-wgrad-accum`) — added 2026-07-26.
    clap_rule("--fuse-wgrad-accum", RuleKind::Requires, "source_ad_mode"),
    clap_rule("--fuse-wgrad-accum", RuleKind::Conflicts, "grad_integrity"),
    clap_rule("--fuse-wgrad-accum", RuleKind::Conflicts, "optim_state_offload"),
    clap_rule("--fuse-wgrad-accum", RuleKind::Conflicts, "layerwise_accum"),
    // Item 4 (`--fuse-lm-head`). A SOURCE refusal rather than a clap rule
    // because it fires only on `--fuse-lm-head require`: the other modes
    // degrade to an unfused head instead of refusing, so clap — which sees
    // the flag but not its value's strictness — cannot express it.
    src_rule(
        "--fuse-lm-head",
        RuleKind::Requires,
        "--source-ad",
        ENTRY_POINTS,
        "--fuse-lm-head require needs --source-ad",
    ),
    // ── CSLA (`--layerwise-accum`) envelope ────────────────────────────────
    src_rule(
        "--weight-stream",
        RuleKind::Requires,
        "--layerwise-accum",
        STMT_ADMISSION,
        "--weight-stream requires --layerwise-accum",
    ),
    src_rule(
        "--layerwise-accum",
        RuleKind::Requires,
        "--source-ad",
        STMT_ADMISSION,
        "--layerwise-accum requires --source-ad",
    ),
    src_rule(
        "--layerwise-accum",
        RuleKind::Requires,
        "--checkpoint-blocks",
        STMT_DRIVER,
        "--layerwise-accum requires an active checkpoint plan: pass --checkpoint-blocks",
    ),
    src_rule(
        "--layerwise-accum",
        RuleKind::Conflicts,
        "--checkpoint-compress",
        STMT_ADMISSION,
        "--layerwise-accum is incompatible with --checkpoint-compress",
    ),
    src_rule(
        "--layerwise-accum",
        RuleKind::Conflicts,
        "--zero-stage",
        STMT_ADMISSION,
        "--layerwise-accum is incompatible with --zero-stage 1/2",
    ),
    src_rule(
        "--layerwise-accum",
        RuleKind::Conflicts,
        "--wggo",
        STMT_MODEL_PARAMS,
        "Drop --wggo overrides or --layerwise-accum",
    ),
    // grad_clip= is a train-block key, not a flag — same shape as the
    // `no_decay=[...]` partner entries below. Two-phase clipping needs the
    // GLOBAL L2 norm over every completed m_partial, which the layerwise
    // schedule never materializes.
    src_rule(
        "--layerwise-accum",
        RuleKind::Conflicts,
        "grad_clip=",
        STMT_ADMISSION,
        "--layerwise-accum is incompatible with grad_clip",
    ),
    // CORRECTED after review: the guard here is
    // `wrap_precision && optim_state_offload`, NOT `layerwise_accum &&
    // optim_state_offload`. Plain CSLA + offload is a SUPPORTED path (see the
    // staging note above the guard); only the reduced-precision moment plan
    // on top of it is ungated. The original entry claimed a refusal that does
    // not exist — precisely the "registry lies about coverage" rot this
    // module names, found in the registry's own first version.
    src_rule(
        "--optim-state-offload",
        RuleKind::Conflicts,
        "CPDT reduced-precision moment plan",
        STMT_CSLA_WINDOW,
        "--layerwise-accum with --optim-state-offload does not yet support a CPDT reduced-precision moment plan",
    ),
    // ── ZeRO ───────────────────────────────────────────────────────────────
    src_rule(
        "--zero-stage",
        RuleKind::Requires,
        "--weight-stream",
        STMT_ADMISSION,
        "--zero-stage 3 requires --layerwise-accum --weight-stream",
    ),
    src_rule(
        "--zero-stage",
        RuleKind::Conflicts,
        "--optim-state-offload",
        STMT_ADMISSION,
        "--zero-stage 3 with --optim-state-offload is not lowered",
    ),
    // grad_clip= is a train-block key partner (see the no_decay group note).
    // The all-reduce precedes the two-phase clip, whose norm is rank-local —
    // clipped multi-rank training would be silently wrong.
    src_rule(
        "--zero-stage",
        RuleKind::Conflicts,
        "grad_clip=",
        STMT_ADMISSION,
        "--zero-stage is incompatible with grad_clip",
    ),
    src_rule(
        "--zero-stage",
        RuleKind::Conflicts,
        "--wggo-moment-precision",
        STMT_MODEL_PARAMS,
        "Drop --wggo-moment-precision / the CPDT precision plan, or use --zero-stage 2",
    ),
    src_rule(
        "--zero-stage",
        RuleKind::Conflicts,
        "--wggo",
        STMT_OPTIMIZER_STEP,
        "Drop --wggo mode overrides or --zero-stage",
    ),
    // ── Elementwise ZeRO-3 (item 11, `--zero-elementwise`) ─────────────────
    src_rule(
        "--zero-elementwise",
        RuleKind::Requires,
        "--zero-stage 3",
        STMT_ADMISSION,
        "--zero-elementwise requires --zero-stage 3",
    ),
    src_rule(
        "--zero-elementwise",
        RuleKind::Requires,
        "AdamW/Adam optimizer",
        STMT_ADMISSION,
        "--zero-elementwise requires the AdamW/Adam optimizer",
    ),
    src_rule(
        "--zero-elementwise",
        RuleKind::Conflicts,
        "--training-reference",
        STMT_CSLA_WINDOW,
        "--zero-elementwise does not compose with a CPDT reduced-precision moment plan or --training-reference",
    ),
    // ── SR-BF16 (`--param-dtype bf16-sr`) envelope ─────────────────────────
    src_rule(
        "--param-dtype",
        RuleKind::Requires,
        "--weight-stream",
        STMT_MODEL_PARAMS,
        "--param-dtype bf16-sr requires --weight-stream",
    ),
    src_rule(
        "--param-dtype",
        RuleKind::Requires,
        "FASE-Deferred plan",
        STMT_MODEL_PARAMS,
        "--param-dtype bf16-sr requires the FASE-Deferred plan",
    ),
    // ── Frozen tuning DB (item 10) ─────────────────────────────────────────
    src_rule(
        "--autotune-db",
        RuleKind::Conflicts,
        "--autotune-fresh",
        CLI_OPTIONS,
        "--autotune-db does not compose with --autotune-fresh",
    ),
    src_rule(
        "--autotune-db",
        RuleKind::Conflicts,
        "--no-autotune",
        CLI_OPTIONS,
        "--autotune-db does not compose with --no-autotune",
    ),
    // Item 16×11: bf16-sr composes with elementwise stage 3 (every rank
    // SR-steps its own bf16 slice); stages 1/2 and tensor-granular 3 stay
    // refused. The 1/2 arm is defense-in-depth — bf16-sr's --weight-stream
    // requirement already clap-chains to --layerwise-accum, which refuses
    // stages 1/2 first.
    src_rule(
        "--param-dtype",
        RuleKind::Conflicts,
        "--zero-stage 1/2",
        STMT_MODEL_PARAMS,
        "--param-dtype bf16-sr does not compose with --zero-stage 1/2",
    ),
    // Encoded as a CONFLICT against tensor-granular stage 3, not as
    // "--param-dtype Requires --zero-elementwise": Requires is defined above
    // as unconditional, and plain bf16-sr with no ZeRO flag is the feature's
    // primary shipped configuration. The real constraint is conditional
    // (bf16-sr AND stage 3 => elementwise), which is what the partner spells.
    // The partner deliberately does NOT lead with `--`: this is a conflict
    // with a MODE of --zero-stage 3 (tensor-granular, i.e. stage 3 without
    // --zero-elementwise), not with the flag. Encoding it as
    // "--param-dtype Requires --zero-elementwise" would state something
    // false about plain bf16-sr, the feature's primary shipped config,
    // since Requires is defined above as unconditional.
    src_rule(
        "--param-dtype",
        RuleKind::Conflicts,
        "tensor-granular --zero-stage 3",
        STMT_MODEL_PARAMS,
        "--param-dtype bf16-sr composes with --zero-stage 3 only under --zero-elementwise",
    ),
    src_rule(
        "--param-dtype",
        RuleKind::Conflicts,
        "--optim-state-offload",
        STMT_MODEL_PARAMS,
        "--param-dtype bf16-sr does not compose with --optim-state-offload",
    ),
    src_rule(
        "--param-dtype",
        RuleKind::Conflicts,
        "--wggo-moment-precision",
        STMT_MODEL_PARAMS,
        "--param-dtype bf16-sr does not compose with reduced-precision optimizer moments (drop --wggo-moment-precision",
    ),
    src_rule(
        "--param-dtype",
        RuleKind::Conflicts,
        "--training-reference",
        STMT_MODEL_PARAMS,
        "--param-dtype bf16-sr requires the fused optimizer step, which --training-reference disables",
    ),
    // Found by the completeness sweep below — the registry had CSLA x --wggo
    // and ZeRO x --wggo but not this one.
    src_rule(
        "--param-dtype",
        RuleKind::Conflicts,
        "WGGO per-layer FASE overrides",
        STMT_MODEL_PARAMS,
        "--param-dtype bf16-sr does not compose with WGGO per-layer FASE overrides",
    ),
    src_rule(
        "--param-dtype",
        RuleKind::Conflicts,
        "--optim-state-offload",
        STMT_FASE,
        "--param-dtype bf16-sr does not compose with reduced-precision moment plans or --optim-state-offload",
    ),
    // ── AdamW parameter groups (`no_decay=[...]`) ──────────────────────────
    // Each of these arms hoists ONE weight_decay scalar out of the
    // per-parameter optimizer loop, so a per-parameter exemption cannot be
    // expressed there. They refuse rather than train with decay applied to the
    // parameters the user asked to exempt.
    //
    // Direction: the FLAG is `flag` and `no_decay=[...]` is the partner, so the
    // fragment names a real flag — the same shape as the `@fp8_compute` x
    // `--source-ad` entry, and what
    // `refusal_fragments_are_distinctive_enough_to_be_meaningful` requires.
    //
    // NOT registered: `no_decay=[...]` x `@pipeline`. That refusal exists (in
    // `compile_train_block_pipelined_inner`) but it is source-feature x
    // source-feature with no flag on either side, so its fragment cannot name
    // one and this registry cannot express it. It is covered by
    // weight_decay_groups_gate.rs instead.
    src_rule(
        "--muon-batch-ns",
        RuleKind::Conflicts,
        "no_decay=[...]",
        STMT_ADMISSION,
        "no_decay=[...] is not supported with --muon-batch-ns",
    ),
    src_rule(
        "--layerwise-accum",
        RuleKind::Conflicts,
        "no_decay=[...]",
        STMT_ADMISSION,
        "no_decay=[...] is not supported with --layerwise-accum",
    ),
    src_rule(
        "--optim-state-offload",
        RuleKind::Conflicts,
        "no_decay=[...]",
        STMT_ADMISSION,
        "no_decay=[...] is not supported with --optim-state-offload",
    ),
    // ── Muon envelope ──────────────────────────────────────────────────────
    src_rule(
        "--muon-batch-ns",
        RuleKind::Conflicts,
        "--layerwise-accum",
        STMT_CONTRACT,
        "--muon-batch-ns does not compose with --layerwise-accum",
    ),
    src_rule(
        "--muon-batch-ns",
        RuleKind::Conflicts,
        "--optim-state-offload",
        STMT_CONTRACT,
        "--muon-batch-ns does not compose with --optim-state-offload",
    ),
    src_rule(
        "--muon-batch-ns",
        RuleKind::Conflicts,
        "--muon-state-dtype",
        STMT_CONTRACT,
        "--muon-batch-ns does not compose with --muon-state-dtype bf16",
    ),
    src_rule(
        "--muon-batch-ns",
        RuleKind::Conflicts,
        "--param-dtype",
        STMT_CONTRACT,
        "--muon-batch-ns does not compose with --param-dtype bf16-sr",
    ),
    src_rule(
        "--muon-batch-ns",
        RuleKind::Conflicts,
        "--zero-stage",
        STMT_CONTRACT,
        "--muon-batch-ns does not compose with --zero-stage",
    ),
    src_rule(
        "--muon-resident-momentum",
        RuleKind::Requires,
        "--optim-state-offload",
        STMT_CONTRACT,
        "--muon-resident-momentum is only meaningful with --optim-state-offload",
    ),
    src_rule(
        "--muon-resident-momentum",
        RuleKind::Conflicts,
        "--muon-state-dtype",
        STMT_CONTRACT,
        "--muon-resident-momentum does not compose with --muon-state-dtype bf16",
    ),
    src_rule(
        "--muon-resident-momentum",
        RuleKind::Conflicts,
        "--zero-stage",
        STMT_CONTRACT,
        "--muon-resident-momentum does not compose with --zero-stage",
    ),
    src_rule(
        "--muon-state-dtype",
        RuleKind::Requires,
        "--layerwise-accum",
        STMT_MODEL_PARAMS,
        "--muon-state-dtype bf16 requires --layerwise-accum",
    ),
    src_rule(
        "--muon-state-dtype",
        RuleKind::Conflicts,
        "--zero-stage",
        STMT_MODEL_PARAMS,
        "--muon-state-dtype bf16 does not compose with --zero-stage",
    ),
    src_rule(
        "--muon-state-dtype",
        RuleKind::Conflicts,
        "--optim-state-offload",
        STMT_MODEL_PARAMS,
        "--muon-state-dtype bf16 does not compose with --optim-state-offload",
    ),
    // CORRECTED after review: the guard is `optimizer_name != "muon"`. This is
    // a flag x OPTIMIZER constraint, not flag x flag — `--wggo-moment-precision`
    // appears only as advice in the message. Recorded with a non-flag `other`
    // rather than deleted, so the refusal keeps its deleted-refusal gate.
    src_rule(
        "--muon-state-dtype",
        RuleKind::Requires,
        "muon optimizer",
        STMT_MODEL_PARAMS,
        "--muon-state-dtype bf16 applies to the Muon optimizer only",
    ),
    // Second enforcement site for --param-dtype x --training-reference (the
    // stmt.rs one guards the plan, this one the optimizer program shape).
    // Found by the completeness sweep, not by hand.
    src_rule(
        "--param-dtype",
        RuleKind::Conflicts,
        "--training-reference",
        STMT_FASE,
        "NSL_FASE_FUSED_STEP=0 / --training-reference, or drop --param-dtype bf16-sr",
    ),
    // ── CPDT ───────────────────────────────────────────────────────────────
    src_rule(
        "--cpdt",
        RuleKind::Requires,
        "--cpdt-num-gpus",
        CLI_RUN,
        "--cpdt requires --cpdt-num-gpus N",
    ),
    src_rule(
        "--cpdt",
        RuleKind::Requires,
        "--weights",
        CLI_AST_SCAN,
        "1. Add --weights <path.safetensors> to this invocation.",
    ),
    // ── nsl check / report subcommands ─────────────────────────────────────
    // Found by widening the sweep's search set beyond the files the registry
    // already cited — a bootstrapping blind spot: a refusal in a file with no
    // registry entry was invisible to the sweep that is supposed to find it.
    src_rule(
        "--gpu",
        RuleKind::Requires,
        "--perf",
        CLI_CHECK,
        "error: --gpu requires --perf",
    ),
    src_rule(
        "--cpkd-target",
        RuleKind::Requires,
        "--cpkd-design-student",
        CLI_CHECK,
        "--cpkd-target requires --cpkd-design-student",
    ),
    // MODEL LIMITATION, stated rather than hidden: the guard is
    // `ablate_active && wrga_analyze.is_none() && wrga_compare.is_none()`, i.e.
    // "requires analyze OR compare". `RuleKind` has no disjunction, so `other`
    // names one arm and the fragment carries the full truth. Reading this as
    // "--wrga-ablate --wrga-compare is refused" would be wrong — it is legal.
    src_rule(
        "--wrga-ablate",
        RuleKind::Requires,
        "--wrga-analyze",
        CLI_CHECK,
        "--wrga-ablate requires --wrga-analyze or --wrga-compare",
    ),
    src_rule(
        "--wrga-report",
        RuleKind::Requires,
        "--source-ad",
        CLI_REPORTS,
        "--wrga-report requires --source-ad when WRGA decorators are present",
    ),
    src_rule(
        "--muon-batch-ns",
        RuleKind::Requires,
        "muon optimizer",
        STMT_CONTRACT,
        "--muon-batch-ns requires the muon optimizer",
    ),
    // ── build / cep / calibration subcommands ──────────────────────────────
    // Found by the widened sweep, none by hand. (The `--calibrate best-effort`
    // rule is gone: every calibration flag now refuses outright, roadmap 8.)
    src_rule(
        "--standalone",
        RuleKind::Requires,
        "--weights",
        CLI_OPTIONS,
        "--standalone requires -w/--weights <path>",
    ),
    src_rule(
        "--cep-prune",
        RuleKind::Conflicts,
        "--cep-joint",
        CLI_OPTIONS,
        "--cep-prune and --cep-joint are mutually exclusive",
    ),
    src_rule(
        "--cep-prune",
        RuleKind::Requires,
        "--weights",
        CLI_CEP,
        "--cep-prune requires --weights <file.nslm|file.safetensors>",
    ),
    src_rule(
        "--cep-joint",
        RuleKind::Requires,
        "--weights",
        CLI_CEP,
        "--cep-joint requires --weights <file.nslm|file.safetensors>",
    ),
    // An .nslm output is read back by position, and only an .nslm input
    // records the order to write it in.
    src_rule(
        "--cep-emit-weights",
        RuleKind::Requires,
        "--weights",
        CLI_CEP,
        "but --weights is a .safetensors file and that format does not record",
    ),
    src_rule(
        "--cep-search",
        RuleKind::Conflicts,
        "--cep-profile",
        CLI_CHECK,
        "--cep-search and --cep-profile are mutually exclusive",
    ),
    src_rule(
        "--cpkd-design-student",
        RuleKind::Conflicts,
        "--cep-search",
        CLI_CHECK,
        "--cpkd-design-student is mutually exclusive with --cep-search/--cep-profile",
    ),
    // The guard is `cpkd_design_student.is_some() && (cep_search || cep_profile)`.
    // Registering only the --cep-search half would let the --cep-profile arm be
    // dropped from the condition with the message — and every gate — untouched.
    src_rule(
        "--cpkd-design-student",
        RuleKind::Conflicts,
        "--cep-profile",
        CLI_CHECK,
        "--cpkd-design-student is mutually exclusive with --cep-search/--cep-profile",
    ),
    src_rule(
        "--wrga-analyze",
        RuleKind::Conflicts,
        "--wrga-compare",
        CLI_CHECK,
        "--wrga-analyze and --wrga-compare are mutually exclusive",
    ),
    src_rule(
        "--weight-analysis",
        RuleKind::Requires,
        "--weights",
        CLI_CHECK,
        "--weight-analysis requires --weights <path>",
    ),
    src_rule(
        "--wggo-importance",
        RuleKind::Requires,
        "--calibration-data",
        WGGO_SCORER,
        "--wggo-importance=grad requires --calibration-data",
    ),
    src_rule(
        "--emit-calibration",
        RuleKind::Requires,
        "--medium-dir",
        CPDT_CALIB,
        "--emit-calibration requires --medium-dir <path>",
    ),
    // ── WGGO layer prune (`--wggo-prune-layers` / `--wggo-layer-prune-fraction`)
    // The prune rewrites the source-AD forward Wengert list as a WGGO plan
    // decision: no source-AD, no list to rewrite; WGGO off, no plan. One
    // message names both flags, so both rules pin the same fragment.
    src_rule(
        "--wggo-prune-layers",
        RuleKind::Requires,
        "--source-ad",
        STMT_DRIVER,
        "--wggo-prune-layers / --wggo-layer-prune-fraction requires --source-ad",
    ),
    src_rule(
        "--wggo-layer-prune-fraction",
        RuleKind::Requires,
        "--source-ad",
        STMT_DRIVER,
        "--wggo-prune-layers / --wggo-layer-prune-fraction requires --source-ad",
    ),
    src_rule(
        "--wggo-prune-layers",
        RuleKind::Requires,
        "--wggo",
        STMT_DRIVER,
        "--wggo-prune-layers / --wggo-layer-prune-fraction requires --wggo <full|greedy|auto>",
    ),
    src_rule(
        "--wggo-layer-prune-fraction",
        RuleKind::Requires,
        "--wggo",
        STMT_DRIVER,
        "--wggo-prune-layers / --wggo-layer-prune-fraction requires --wggo <full|greedy|auto>",
    ),
    // The magnitude ranking reads the weights file; without one there is
    // nothing to rank, and pruning nothing must not look like success.
    src_rule(
        "--wggo-layer-prune-fraction",
        RuleKind::Requires,
        "--wggo-weights",
        WGGO_FORCED_PRUNE,
        "--wggo-layer-prune-fraction requires --wggo-weights",
    ),
    // ── CUDA graphs ────────────────────────────────────────────────────────
    src_rule(
        "--cuda-graphs",
        RuleKind::Requires,
        "--source-ad",
        STMT_DRIVER,
        "--cuda-graphs requires --source-ad",
    ),
    src_rule(
        "--cuda-graphs",
        RuleKind::Conflicts,
        "--zero-stage",
        STMT_DRIVER,
        "--cuda-graphs does not compose with --zero-stage",
    ),
    src_rule(
        "--cuda-graphs",
        RuleKind::Conflicts,
        "--cuda-sync",
        CLI_RUN,
        "--cuda-graphs does not compose with --cuda-sync",
    ),
    src_rule(
        "--cuda-graphs",
        RuleKind::Conflicts,
        "--profile-kernels",
        CLI_RUN,
        "--cuda-graphs does not compose with --profile-kernels",
    ),
    // ── Item 7: refusals that clap CANNOT express ──────────────────────────
    // Both are unreachable while the clap conflicts above hold; they exist so
    // the reason survives if a clap attribute is ever dropped, and so the
    // deleted-refusal gate can see them.
    src_rule(
        "--fuse-wgrad-accum",
        RuleKind::Conflicts,
        "CSLA window replay",
        STMT_CSLA_WINDOW,
        "--fuse-wgrad-accum fired inside the CSLA window replay",
    ),
    src_rule(
        "--fuse-wgrad-accum",
        RuleKind::Conflicts,
        "calibration binary",
        CALIB,
        "--fuse-wgrad-accum cannot be used when emitting a calibration binary",
    ),
    // Flag x TRAIN-BLOCK ARGUMENT, not flag x flag — same shape as the
    // `--muon-state-dtype` x "muon optimizer" entry above, and recorded with a
    // non-flag `other` for the same reason: `RuleKind` has no direction for
    // "flag needs a source construct", but the refusal still needs the
    // deleted-refusal gate. `--fuse-wgrad-accum` can only fire through the
    // FASE-Deferred `on_param_grad` hook, and `grad_accumulation` defaults to
    // 1 (⇒ FASE Passthrough ⇒ no hook ⇒ zero chains fused AND no counter line,
    // because the counter is gated on the same hook). It shipped silently
    // inert on exactly that configuration; a typed flag now refuses. The
    // `--pretrain-optimized` path only warns and is NOT this rule — a bundle
    // that errors would break both shipped pretrain scripts.
    //
    // Enforced in `compiler/mod.rs`, not `stmt.rs`, because the flag is per
    // COMPILE while the precondition is per TRAIN BLOCK: refusing inside
    // `compile_train_block_inner` aborted programs in which an EARLIER block
    // had already fused. `stmt.rs` still emits the per-block
    // `[wgrad-fusion] declined:` note (registered in `exec_markers.rs`);
    // `Compiler::finish_wgrad_admission` raises this refusal once, and only
    // when no block anywhere reached the hook.
    src_rule(
        "--fuse-wgrad-accum",
        RuleKind::Requires,
        "grad_accumulation >= 2 (train block)",
        CODEGEN_COMPILER,
        "--fuse-wgrad-accum requires grad_accumulation >= 2 and a FASE-Deferred plan",
    ),
    // ── Item 9 phase 2: `@fp8_compute` × source AD — added 2026-07-28 ──────
    // The decorator's only effect is routing matmuls to
    // `nsl_fp8_matmul_training` on the TAPE path (`expr/advanced.rs`); source
    // AD lowers every `PrimalOp::Matmul` to plain `nsl_tensor_matmul`, so the
    // composition refuses instead of silently training f32 under a decorator
    // that claims otherwise. `yet`-flavoured: an FP8 lowering in
    // `wengert_lower.rs` would delete this rule. The flag column holds the
    // decorator as the user types it — the subprocess sweep cannot drive a
    // source-level decorator from the command line, so this rule is covered
    // by the source tier only (fragment + deleted-refusal gates).
    src_rule(
        "@fp8_compute",
        RuleKind::Conflicts,
        "--source-ad",
        STMT_DRIVER,
        "@fp8_compute has no effect under --source-ad",
    ),
];

/// Rules whose enforcement is a clap attribute.
pub fn clap_rules() -> impl Iterator<Item = &'static FeatureRule> {
    FEATURE_RULES
        .iter()
        .filter(|r| matches!(r.enforcement, Enforcement::Clap))
}

/// Rules enforced by a hand-written refusal in compiler / CLI source.
pub fn source_rules() -> impl Iterator<Item = &'static FeatureRule> {
    FEATURE_RULES
        .iter()
        .filter(|r| matches!(r.enforcement, Enforcement::Source { .. }))
}

/// `--flag-name` → the clap field identifier (`flag_name`).
pub fn flag_to_field(flag: &str) -> String {
    flag.trim_start_matches("--").replace('-', "_")
}
