//! The `train(...)` configuration contract: the config-key namespace, CLOSED.
//!
//! Before this module, the two layers disagreed about the same header:
//! the semantic checker type-checked config VALUES but never read a key
//! name (`epochz=8` passed `nsl check` clean), and codegen matched seven
//! known keys with `_ => {} // ignore unknown config for forward compat` —
//! so a typo silently trained with defaults. A non-literal
//! `grad_accumulation` was silently clamped to 1; a non-literal `grad_clip`
//! was dropped with no record at all; `epochs = 0` compiled and trained
//! zero epochs; duplicate keys resolved last-wins; positional args were
//! skipped before the key match even ran. Ignored configuration is not a
//! compatibility strategy — it trains a different model than the source
//! describes (the same defect class as the Milestone B dropout-default
//! bug, and the asymmetry `check_distill_block` already refused for
//! distill: "the asymmetry was the bug, not the strictness").
//!
//! ONE resolver, TWO callers. `resolve_train_config` is a pure function:
//! the semantic checker calls it (span-labelled diagnostics on
//! `nsl check` and every build), and codegen calls it again as the
//! backstop and single source of truth for the values it lowers
//! (`compile_train_block_inner` / the pipelined twin). This is the
//! `cftp::validate_fase_decorator` pattern — validated here, invoked from
//! both layers — chosen over the `DATA_SECTION_KEYS` pattern of two
//! comment-synced tables precisely because the tables drift.
//!
//! Forward compatibility is refusal, not silence: a program using a key
//! this compiler does not recognize fails with the key named, which is
//! safer than pretending to support syntax from a newer NSL.

use nsl_ast::block::TrainBlock;
use nsl_ast::expr::ExprKind;
use nsl_ast::{AstArena, ExprId, Symbol};
use nsl_errors::Diagnostic;

const EXPECTED_KEYS_LABEL: &str = "expected model=, optimizer=, epochs=, grad_accumulation=, \
     grad_clip=, checkpoint_save=, checkpoint_every=, checkpoint_load=, schedule_unit=, \
     precision=, param_dtype=, or gemm_dtype=";

/// How a train block stores its activations (`precision=`).
///
/// `F32` (the default) is f32 storage throughout, GEMMs per `--matmul-mode`.
/// `Bf16` is bf16 activation storage: activations and activation gradients
/// the compiler's storage plan marks are stored bf16, parameters, their
/// gradients and the optimizer state stay f32, every kernel computes in f32
/// and rounds once on a bf16 store, and the GEMMs run on bf16 operands (the
/// program's matmul mode is bf16). Source-AD train steps only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    Bf16,
}

/// How a train block stores the weight matrices its GEMMs read
/// (`param_dtype=`), under `precision="bf16"`.
///
/// `F32` (the default) keeps every parameter f32; the GEMMs read a bf16
/// image of each matrix from the weight-cast cache. `Bf16Split` stores
/// those matrices bf16 (the GEMMs borrow them; no image) and keeps the low
/// 16 bits of each f32 master in optimizer state: the optimizer steps the
/// exact f32 master, and the parameter is its top half rounded (a tie toward
/// the truncation). `Bf16Master` and `Bf16MasterTz` keep the whole f32 master
/// instead; they exist to test the plumbing (the compiler refuses them
/// outside a test build environment). `"bf16-sr"` (no master, stochastic
/// rounding) is reserved for a later step and refused.
///
/// Inside the train block the stored matrices are bf16 tensors, and after
/// it they are f32 again. Inside it: `model_save` and checkpoints write the
/// exact f32 masters, and `--monitor`'s weight norms read them (so does a
/// callback's `model_save` of the model); any other reference to the model in
/// a callback, by name or through a model-typed alias, is a compile error,
/// and a host read of a stored matrix through a tensor alias the compiler
/// cannot see stops the run when the matrix is read. Tied weights (one tensor at two parameter names)
/// cannot be stored: the run stops at its first step and says to untie them
/// or drop `param_dtype=`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamDtype {
    F32,
    Bf16Split,
    Bf16Sr,
    Os4,
    Bf16Master,
    Bf16MasterTz,
}

impl ParamDtype {
    /// The spelling accepted in source.
    pub fn as_str(self) -> &'static str {
        match self {
            ParamDtype::F32 => "f32",
            ParamDtype::Bf16Split => "bf16-split",
            ParamDtype::Bf16Sr => "bf16-sr",
            ParamDtype::Os4 => "os4",
            ParamDtype::Bf16Master => "bf16-master",
            ParamDtype::Bf16MasterTz => "bf16-master-tz",
        }
    }

    /// The test-only modes (the f32 master kept whole).
    pub fn is_test_only(self) -> bool {
        matches!(self, ParamDtype::Bf16Master | ParamDtype::Bf16MasterTz)
    }
}

/// The operand format of the GEMMs that read a weight matrix
/// (`gemm_dtype=`), under `precision="bf16"`.
///
/// `Bf16` (the default) multiplies bf16 operands. `Mxfp8` runs the
/// projection GEMMs (every GEMM whose right operand is a parameter or its
/// transpose: the forward `x @ W`, the input gradient `g @ W^T`, and the
/// fused weight gradient) with both operands quantized to E4M3 and one
/// UE8M0 scale per 32 elements along K, accumulating in f32 (compute
/// capability 10.0 or newer). The LM head and attention stay bf16. A GEMM
/// whose shape is outside the MXFP8 contract (K or N not a multiple of 32)
/// takes the bf16 path and is counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmDtype {
    Bf16,
    Fp8,
    Mxfp8,
    Nvfp4,
}

impl GemmDtype {
    /// The spelling accepted in source.
    pub fn as_str(self) -> &'static str {
        match self {
            GemmDtype::Bf16 => "bf16",
            GemmDtype::Fp8 => "fp8",
            GemmDtype::Mxfp8 => "mxfp8",
            GemmDtype::Nvfp4 => "nvfp4",
        }
    }
}

/// What one step of the learning-rate schedule is, under gradient
/// accumulation: the unit of `warmup_steps`, `total_steps`, `step_size`
/// and `t_max` in the `scheduler:` section.
///
/// Without accumulation the two are the same thing. With
/// `grad_accumulation = N` the default is optimizer steps, the unit every
/// other framework's scheduler counts. Until 2026-11 a train block counted
/// micro-batches, so a schedule written for that reaches its `warmup_steps`
/// and `total_steps` N times later under the default; the checker warns
/// when the choice was not written down ([`schedule_unit_warning`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduleUnit {
    /// The schedule advances once per micro-batch: the rate changes inside
    /// an accumulation window, and the update at the end of a window uses
    /// the rate of its last micro-batch.
    MicroBatch,
    /// The schedule advances once per optimizer step (the default): every
    /// micro-batch of an accumulation window runs at `schedule(window index)`.
    OptimizerStep,
}

impl ScheduleUnit {
    /// The unit a train header means: what it wrote, or optimizer steps.
    pub fn resolve(written: Option<ScheduleUnit>) -> ScheduleUnit {
        written.unwrap_or(ScheduleUnit::OptimizerStep)
    }
}

/// The compile-time warning for a schedule combined with accumulation
/// when `schedule_unit` was not written. `None` when there is nothing
/// ambiguous: no accumulation, the unit given, or `has_stepped_schedule`
/// false (no `scheduler:` section, or one that ignores the step).
pub fn schedule_unit_warning(
    grad_accumulation: i64,
    schedule_unit: Option<ScheduleUnit>,
    has_stepped_schedule: bool,
) -> Option<String> {
    if grad_accumulation <= 1 || schedule_unit.is_some() || !has_stepped_schedule {
        return None;
    }
    Some(format!(
        "the learning-rate schedule counts optimizer steps, not micro-batches: with \
         grad_accumulation = {grad_accumulation}, the scheduler's step arguments \
         (warmup_steps, total_steps, step_size, t_max) are reached after \
         {grad_accumulation} times that many micro-batches. Toolchains before 2026-11 \
         counted micro-batches here, so a schedule written for them now runs \
         {grad_accumulation} times slower. Write schedule_unit = \"optimizer_step\" in \
         the train or distill header to confirm this unit and silence the warning, or schedule_unit = \
         \"micro_batch\" to count micro-batches as before"
    ))
}

/// A fully validated train header. Produced once; every consumer reads
/// these fields instead of re-scanning `TrainBlock.config`.
#[derive(Debug, Clone)]
pub struct ResolvedTrainConfig {
    /// `None` only under [`TrainConfigPurpose::DistillLowering`] — a
    /// user-written train block without `model=` is refused.
    pub model: Option<Symbol>,
    /// >= 1 (validated).
    pub epochs: i64,
    /// >= 1 (validated). 1 when omitted.
    pub grad_accumulation: i64,
    /// Whether `grad_accumulation=` was written at all — drives the
    /// wgrad-fusion decline diagnostic's wording, nothing else.
    pub grad_accumulation_explicit: bool,
    /// `Some(v)` with v > 0 when `grad_clip=` was written. 0 would zero
    /// every gradient each step (training silently frozen) and a negative
    /// value flips gradient signs — both refused, not stored.
    pub grad_clip: Option<f64>,
    pub checkpoint_save: Option<String>,
    /// Optimizer steps between checkpoints; 0 = checkpointing off (only
    /// when `checkpoint_save` is absent — the pairing is validated).
    pub checkpoint_every: i64,
    pub checkpoint_load: Option<String>,
    /// `Some` when `schedule_unit=` was written. `None` means the default,
    /// optimizer steps (see [`ScheduleUnit::resolve`]).
    pub schedule_unit: Option<ScheduleUnit>,
    /// `Some` when `precision=` was written; `None` is f32 storage.
    pub precision: Option<Precision>,
    /// `Some` when `optimizer=` was passed in the `train(...)` header.
    pub optimizer: Option<ExprId>,
    /// `Some` when `param_dtype=` was written; `None` is f32 parameters.
    pub param_dtype: Option<ParamDtype>,
    /// `Some` when `gemm_dtype=` was written; `None` is bf16 operands under
    /// `precision="bf16"` (and the GEMMs `--matmul-mode` picks otherwise).
    pub gemm_dtype: Option<GemmDtype>,
}

/// Who is asking. Distill lowering synthesizes a `TrainBlock` whose model
/// and epochs travel as typed `DistillAsTrain` fields (cpkd.rs documents
/// why: a second copy in config is "a divergence waiting for one side to
/// be edited"), so `model=` is legitimately absent there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainConfigPurpose {
    UserTrainBlock,
    DistillLowering,
}

/// Fold an integer literal INCLUDING a leading unary minus and parens:
/// `-3` parses as `UnaryOp(Neg, IntLiteral(3))` and `(2)` as
/// `Paren(IntLiteral(2))` — telling either author "must be an integer
/// literal" reads as nonsense. (Parenthesized literals were refused by the
/// old codegen match too; transparency here is an improvement, not a
/// compatibility need.)
pub(crate) fn fold_int_literal(arena: &AstArena, expr: ExprId) -> Option<i64> {
    match *arena.expr_kind(expr) {
        ExprKind::IntLiteral(n) => Some(n),
        ExprKind::Paren(inner) => fold_int_literal(arena, inner),
        ExprKind::UnaryOp {
            op: nsl_ast::operator::UnaryOp::Neg,
            operand,
        } => match *arena.expr_kind(operand) {
            ExprKind::IntLiteral(n) => Some(-n),
            _ => None,
        },
        _ => None,
    }
}

/// Same folding for a numeric (float-or-int) literal.
pub(crate) fn fold_numeric_literal(arena: &AstArena, expr: ExprId) -> Option<f64> {
    match *arena.expr_kind(expr) {
        ExprKind::FloatLiteral(f) => Some(f),
        ExprKind::IntLiteral(n) => Some(n as f64),
        ExprKind::Paren(inner) => fold_numeric_literal(arena, inner),
        ExprKind::UnaryOp {
            op: nsl_ast::operator::UnaryOp::Neg,
            operand,
        } => match *arena.expr_kind(operand) {
            ExprKind::FloatLiteral(f) => Some(-f),
            ExprKind::IntLiteral(n) => Some(-(n as f64)),
            _ => None,
        },
        _ => None,
    }
}

/// Validate the config args of a train block against the closed key set
/// and produce the typed config. All violations are collected (not
/// first-error-wins) so one `nsl check` shows every problem in the header.
pub fn resolve_train_config(
    arena: &AstArena,
    train: &TrainBlock,
    resolve_sym: &dyn Fn(Symbol) -> String,
    purpose: TrainConfigPurpose,
) -> Result<ResolvedTrainConfig, Vec<Diagnostic>> {
    let mut diags: Vec<Diagnostic> = Vec::new();

    let mut model: Option<Symbol> = None;
    let mut epochs: i64 = 1;
    let mut grad_accumulation: i64 = 1;
    let mut grad_accumulation_explicit = false;
    let mut grad_clip: Option<f64> = None;
    let mut checkpoint_save: Option<String> = None;
    let mut checkpoint_every: i64 = 0;
    let mut checkpoint_load: Option<String> = None;
    let mut schedule_unit: Option<ScheduleUnit> = None;
    let mut precision: Option<Precision> = None;
    let mut optimizer: Option<ExprId> = None;
    let mut param_dtype: Option<ParamDtype> = None;
    let mut gemm_dtype: Option<GemmDtype> = None;

    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    // Spans for the pairing diagnostics below, so the label lands on the
    // key that needs the counterpart rather than on the whole header.
    let mut save_span = None;
    let mut every_span = None;

    for arg in arena.args(train.config) {
        let Some(name_sym) = arg.name else {
            // The old parsers guarded `if let Some(name) = arg.name` and
            // silently skipped positional args — `train(m, 5):` compiled
            // and ignored both.
            diags.push(
                Diagnostic::error("train config takes named arguments only")
                    .with_label(arg.span, "write key=value, e.g. model=m or epochs=5"),
            );
            continue;
        };
        let name = resolve_sym(name_sym);

        if !seen.insert(name.clone()) {
            // The old codegen loop reassigned locals: last occurrence
            // silently won.
            diags.push(
                Diagnostic::error(format!("duplicate train config key '{name}'"))
                    .with_label(arg.span, "already specified"),
            );
            continue;
        }

        match name.as_str() {
            "model" => match *arena.expr_kind(arg.value) {
                ExprKind::Ident(sym) => model = Some(sym),
                _ => diags.push(
                    Diagnostic::error("train 'model' arg must be an identifier")
                        .with_label(arg.span, "expected a model variable, e.g. model=m"),
                ),
            },
            "epochs" => match fold_int_literal(arena, arg.value) {
                Some(n) if n >= 1 => epochs = n,
                Some(n) => diags.push(
                    Diagnostic::error(format!(
                        "train 'epochs' must be >= 1 (got {n}) — the epoch loop \
                         would run zero iterations and silently train nothing"
                    ))
                    .with_label(arg.span, "expected an integer literal >= 1"),
                ),
                None => diags.push(
                    Diagnostic::error("train 'epochs' must be an integer literal")
                        .with_label(arg.span, "expected an integer literal >= 1"),
                ),
            },
            "grad_accumulation" => {
                grad_accumulation_explicit = true;
                match fold_int_literal(arena, arg.value) {
                    Some(n) if n >= 1 => grad_accumulation = n,
                    _ => diags.push(
                        // The old behavior silently clamped non-literals to 1
                        // — accumulation OFF while the source plainly asked
                        // for it. Same contract as distill's (which always
                        // refused; the asymmetry was the bug).
                        Diagnostic::error(
                            "train 'grad_accumulation' must be a positive \
                             integer literal",
                        )
                        .with_label(arg.span, "expected an integer literal >= 1"),
                    ),
                }
            }
            "grad_clip" => {
                let lit = fold_numeric_literal(arena, arg.value);
                match lit {
                    // Finite and strictly below the f64::MAX sentinel codegen
                    // uses for "no clipping" — an inf/MAX threshold would be
                    // accepted-but-inert, the exact defect class this
                    // contract refuses.
                    Some(v) if v > 0.0 && v.is_finite() && v < f64::MAX => {
                        grad_clip = Some(v)
                    }
                    Some(v) => diags.push(
                        Diagnostic::error(format!(
                            "train 'grad_clip' must be a positive finite \
                             threshold (got {v}) — the runtime scales \
                             gradients by max_norm/norm, so 0 zeroes every \
                             gradient each step, a negative value flips their \
                             signs, and an infinite threshold never clips"
                        ))
                        .with_label(arg.span, "expected a positive finite numeric literal"),
                    ),
                    None => diags.push(
                        // Previously the ONLY key with a fully silent bad-value
                        // path: no else arm at all.
                        Diagnostic::error(
                            "train 'grad_clip' must be a numeric literal",
                        )
                        .with_label(arg.span, "expected a positive numeric literal"),
                    ),
                }
            }
            "checkpoint_save" => match *arena.expr_kind(arg.value) {
                ExprKind::StringLiteral(s) if !arena.str(s).is_empty() => {
                    checkpoint_save = Some(arena.str(s).to_owned());
                    save_span = Some(arg.span);
                }
                _ => diags.push(
                    Diagnostic::error(
                        "train 'checkpoint_save' arg must be a non-empty string \
                         literal (file path)",
                    )
                    .with_label(arg.span, "expected a string literal path"),
                ),
            },
            "checkpoint_every" => match fold_int_literal(arena, arg.value) {
                Some(n) if n >= 1 => {
                    checkpoint_every = n;
                    every_span = Some(arg.span);
                }
                _ => diags.push(
                    Diagnostic::error(
                        "train 'checkpoint_every' must be a positive integer \
                         literal (optimizer steps between checkpoints)",
                    )
                    .with_label(arg.span, "expected an integer literal >= 1"),
                ),
            },
            "checkpoint_load" => match *arena.expr_kind(arg.value) {
                ExprKind::StringLiteral(s) if !arena.str(s).is_empty() => {
                    checkpoint_load = Some(arena.str(s).to_owned());
                }
                _ => diags.push(
                    Diagnostic::error(
                        "train 'checkpoint_load' arg must be a non-empty string \
                         literal (file path)",
                    )
                    .with_label(arg.span, "expected a string literal path"),
                ),
            },
            "schedule_unit" => match *arena.expr_kind(arg.value) {
                ExprKind::StringLiteral(s) if arena.str(s) == "micro_batch" => {
                    schedule_unit = Some(ScheduleUnit::MicroBatch);
                }
                ExprKind::StringLiteral(s) if arena.str(s) == "optimizer_step" => {
                    schedule_unit = Some(ScheduleUnit::OptimizerStep);
                }
                _ => diags.push(
                    Diagnostic::error(
                        "train 'schedule_unit' must be \"micro_batch\" or \
                         \"optimizer_step\" (a string literal): what one step of \
                         the scheduler: section counts under grad_accumulation",
                    )
                    .with_label(arg.span, "expected \"micro_batch\" or \"optimizer_step\""),
                ),
            },
            "precision" => match *arena.expr_kind(arg.value) {
                ExprKind::StringLiteral(s) if arena.str(s) == "f32" => precision = Some(Precision::F32),
                ExprKind::StringLiteral(s) if arena.str(s) == "bf16" => precision = Some(Precision::Bf16),
                ExprKind::Ident(sym) if resolve_sym(sym) == "f32" => precision = Some(Precision::F32),
                ExprKind::Ident(sym) if resolve_sym(sym) == "bf16" => precision = Some(Precision::Bf16),
                _ => diags.push(
                    Diagnostic::error(
                        "train 'precision' must be `f32` or `bf16` (or \"f32\" / \"bf16\"): how \
                         the train step stores its activations",
                    )
                    .with_label(arg.span, "expected `f32` or `bf16`"),
                ),
            },
            "optimizer" => {
                optimizer = Some(arg.value);
            }
            "param_dtype" => match *arena.expr_kind(arg.value) {
                ExprKind::StringLiteral(s) if arena.str(s) == "f32" => param_dtype = Some(ParamDtype::F32),
                ExprKind::StringLiteral(s) if arena.str(s) == "bf16-split" => param_dtype = Some(ParamDtype::Bf16Split),
                ExprKind::StringLiteral(s) if arena.str(s) == "bf16-sr" => param_dtype = Some(ParamDtype::Bf16Sr),
                ExprKind::StringLiteral(s) if arena.str(s) == "os4" => param_dtype = Some(ParamDtype::Os4),
                ExprKind::StringLiteral(s) if arena.str(s) == "bf16-master" => param_dtype = Some(ParamDtype::Bf16Master),
                ExprKind::StringLiteral(s) if arena.str(s) == "bf16-master-tz" => param_dtype = Some(ParamDtype::Bf16MasterTz),
                _ => diags.push(
                    Diagnostic::error(
                        "train 'param_dtype' must be \"f32\", \"bf16-split\", \"bf16-sr\", or \"os4\" (a string literal): how the \
                         train step stores the weight matrices its GEMMs read",
                    )
                    .with_label(arg.span, "expected \"f32\", \"bf16-split\", \"bf16-sr\", or \"os4\""),
                ),
            },
            "gemm_dtype" => match *arena.expr_kind(arg.value) {
                ExprKind::StringLiteral(s) if arena.str(s) == "bf16" => gemm_dtype = Some(GemmDtype::Bf16),
                ExprKind::StringLiteral(s) if arena.str(s) == "fp8" => gemm_dtype = Some(GemmDtype::Fp8),
                ExprKind::StringLiteral(s) if arena.str(s) == "mxfp8" => gemm_dtype = Some(GemmDtype::Mxfp8),
                ExprKind::StringLiteral(s) if arena.str(s) == "nvfp4" => gemm_dtype = Some(GemmDtype::Nvfp4),
                _ => diags.push(
                    Diagnostic::error(
                        "train 'gemm_dtype' must be \"bf16\", \"fp8\", \"mxfp8\", or \"nvfp4\" (a string literal): \
                         the operand format of the GEMMs that read a weight matrix, under precision=\"bf16\"",
                    )
                    .with_label(arg.span, "expected \"bf16\", \"fp8\", \"mxfp8\", or \"nvfp4\""),
                ),
            },
            other => diags.push(
                Diagnostic::error(format!("unknown train config key '{other}'"))
                    .with_label(arg.span, EXPECTED_KEYS_LABEL),
            ),
        }
    }

    // Pairing: a save path with no cadence would never fire, and a cadence
    // with no path is inert — both are the accepted-but-ignored shape this
    // contract refuses. Presence is judged from the KEYS WRITTEN (`seen`),
    // not the validated values: `checkpoint_save="x", checkpoint_every=0`
    // already got the range error, and telling that author checkpoint_every
    // is MISSING would be factually false.
    if checkpoint_save.is_some() && !seen.contains("checkpoint_every") {
        let mut d = Diagnostic::error(
            "train 'checkpoint_save' requires checkpoint_every=<N optimizer \
             steps> (a positive integer literal)",
        );
        if let Some(span) = save_span {
            d = d.with_label(span, "checkpoint_save has no cadence");
        }
        diags.push(d);
    }
    if checkpoint_every > 0 && !seen.contains("checkpoint_save") {
        let mut d = Diagnostic::error(
            "train 'checkpoint_every' without checkpoint_save= is inert — \
             nothing would be saved",
        );
        if let Some(span) = every_span {
            d = d.with_label(span, "add checkpoint_save=\"path\" or remove this");
        }
        diags.push(d);
    }

    // Presence judged from the KEY WRITTEN, not the validated value: a
    // `model = 5` already got the identifier error, and telling that author
    // the key is MISSING would be factually false (same rule as the
    // checkpoint pairing above).
    if !seen.contains("model") && purpose == TrainConfigPurpose::UserTrainBlock {
        diags.push(
            Diagnostic::error("train block requires a 'model' config arg")
                .with_label(train.span, "add model=<your model variable>"),
        );
    }

    if diags.is_empty() {
        Ok(ResolvedTrainConfig {
            model,
            epochs,
            grad_accumulation,
            grad_accumulation_explicit,
            grad_clip,
            checkpoint_save,
            checkpoint_every,
            checkpoint_load,
            schedule_unit,
            precision,
            optimizer,
            param_dtype,
            gemm_dtype,
        })
    } else {
        Err(diags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_unit_is_optimizer_steps() {
        assert_eq!(ScheduleUnit::resolve(None), ScheduleUnit::OptimizerStep);
        assert_eq!(
            ScheduleUnit::resolve(Some(ScheduleUnit::MicroBatch)),
            ScheduleUnit::MicroBatch
        );
    }

    #[test]
    fn the_schedule_unit_warning_fires_only_when_the_unit_is_ambiguous() {
        // Accumulation, a stepped schedule, no unit written: ambiguous.
        let w = schedule_unit_warning(4, None, true).expect("a warning");
        assert!(w.contains("grad_accumulation = 4"), "{w}");
        assert!(w.contains("counts optimizer steps, not micro-batches"), "{w}");
        assert!(w.contains("schedule_unit = \"optimizer_step\""), "{w}");
        assert!(w.contains("schedule_unit = \"micro_batch\""), "{w}");
        // No accumulation: the two units are the same.
        assert_eq!(schedule_unit_warning(1, None, true), None);
        // The unit was written, either way.
        assert_eq!(schedule_unit_warning(4, Some(ScheduleUnit::MicroBatch), true), None);
        assert_eq!(schedule_unit_warning(4, Some(ScheduleUnit::OptimizerStep), true), None);
        // No schedule that reads the step.
        assert_eq!(schedule_unit_warning(4, None, false), None);
    }

    /// The label names every key. (The resolver's match arms are pinned by the checker-level
    /// `train_valid_full_header_produces_no_config_errors` test, which
    /// writes every key from source and asserts no unknown-key error.)
    #[test]
    fn the_expected_keys_label_lists_every_accepted_key() {
        let keys = [
            "model", "epochs", "grad_accumulation", "grad_clip", "checkpoint_save",
            "checkpoint_every", "checkpoint_load", "schedule_unit", "precision",
            "param_dtype", "gemm_dtype",
        ];
        for key in keys {
            assert!(
                EXPECTED_KEYS_LABEL.contains(&format!("{key}=")),
                "EXPECTED_KEYS_LABEL is missing '{key}=' — the unknown-key \
                 diagnostic would list a stale set"
            );
        }
    }

    #[test]
    fn gemm_dtype_accepts_bf16_fp8_mxfp8_and_nvfp4() {
        for (lit, want) in [
            ("bf16", GemmDtype::Bf16),
            ("fp8", GemmDtype::Fp8),
            ("mxfp8", GemmDtype::Mxfp8),
            ("nvfp4", GemmDtype::Nvfp4),
        ] {
            assert_eq!(want.as_str(), lit);
        }
        assert_eq!(ParamDtype::Os4.as_str(), "os4");
        assert!(!ParamDtype::Os4.is_test_only());
    }
}
