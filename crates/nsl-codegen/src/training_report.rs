//! Training-pipeline decision audit emitted by `nsl check --training-report`.
//!
//! Walks the AST for training blocks — `train(...)` **and** `distill(...)` —
//! invokes the FASE and PCA planners for each, and produces a report suitable
//! for text display or JSON serialization.  Pure data computation — no codegen.
//!
//! Task 2 establishes data structures + text formatter.  Task 3 adds
//! the AST walker (`build_report`).
//!
//! A `distill(...)` block is a training loop over the student, and it reaches
//! the planners through the same synthetic `TrainBlock` codegen lowers it
//! through ([`crate::cpkd::distill_as_train_block`]). Before that it matched
//! nothing here, so the audit whose entire job is explaining the accumulation
//! decision answered "Training blocks found: 0" for a `distill(..., epochs = 8,
//! grad_accumulation = 4)` block that was, in fact, planning FASE-Deferred
//! with a window of 4.

use std::collections::HashMap;

use nsl_ast::arena::AstArena;
use nsl_ast::block::TrainSection;
use nsl_ast::TrainSectionSlice;
use nsl_ast::expr::{Arg, ExprKind};
use nsl_ast::stmt::StmtKind;
use nsl_errors::Span;
use nsl_lexer::Interner;
use serde::Serialize;

use crate::fase::{self, FaseConfig, FaseOptimizer, FasePlan};
use crate::pca_activation::{collect_dataset_configs, extract_dataset_ref_in};
use crate::pca_detect::{DatasetPackingConfig, PcaDetection, PcaDetectConfig};

#[derive(Debug, Clone, Serialize)]
pub struct TrainingReport {
    pub source_path: String,
    pub train_blocks: Vec<TrainBlockReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrainBlockReport {
    /// Which block spelling produced this entry. Rendered for BOTH kinds:
    /// showing it only for `distill` would read as "train blocks are the
    /// untyped default", and a JSON consumer diffing two reports needs to
    /// know which block moved.
    pub kind: BlockKind,
    /// For a `distill` block this is the STUDENT — the teacher's fields are
    /// frozen `Input` leaves with no adjoints (invariant I-11) and are not in
    /// the block's parameter list at all.
    pub model_name: Option<String>,
    pub fase: FaseSection,
    pub pca: Option<PcaSection>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BlockKind {
    Train,
    Distill,
}

impl BlockKind {
    fn as_str(self) -> &'static str {
        match self {
            BlockKind::Train => "train",
            BlockKind::Distill => "distill",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct FaseSection {
    pub plan: FasePlan,
}

#[derive(Debug, Clone, Serialize)]
pub struct PcaSection {
    pub detection: PcaDetection,
    pub packing_config: DatasetPackingConfig,
}

// ─── AST walker ─────────────────────────────────────────────────────────────

/// Walk an AST's top-level items for training blocks — `train(...)` and
/// `distill(...)` — and build a report.
///
/// Pure-data traversal — no codegen, no semantic re-analysis.  Each train
/// block's config is extracted from its AST args and optimizer section, fed
/// to [`fase::plan`] (and optionally [`pca_detect::detect`] when a packing-
/// enabled dataset is referenced), and the results assembled into
/// [`TrainBlockReport`]s.
///
/// Fields that cannot be resolved from the AST (e.g. a non-literal
/// `grad_accumulation` expression) fall back to [`FaseConfig::default`]
/// values so the planner sees the most conservative intent without panicking.
///
/// **Scope note (Task 3):** `model_name` extraction, dataset-block packing
/// config, and `data: source = <ident>` resolution are all implemented.
/// The report carries no memory figures: accumulation with a fused step
/// holds the same buffers as ordinary in-place accumulation.
pub fn build_report(ast: &nsl_ast::Module, interner: &Interner, source_path: &std::path::Path) -> TrainingReport {
    // Item 2 step 2: this is a real pass driver — it produces the report BY
    // running the FASE and PCA planners — but it is not the compile pipeline.
    // Naming it is what stops `nsl check --training-report` reporting an
    // unattributed pass.
    let _phase = crate::pass_trace::enter_phase(crate::pass_registry::CompilePhase::Analysis);
    let arena = &ast.arena;
    let top_stmts = arena.stmts(ast.stmts);
    let dataset_configs = collect_dataset_configs(arena, top_stmts, interner);
    let mut blocks = Vec::new();
    for &stmt_id in top_stmts {
        // Both spellings, and both bare and decorated — a train block often
        // sits inside a test/bench decorator.
        let inner = match arena.stmt_kind(stmt_id) {
            StmtKind::Decorated { stmt: inner, .. } => arena.stmt_kind(*inner),
            other => other,
        };
        match inner {
            StmtKind::TrainBlock(train) => {
                blocks.push(build_block_report(
                    arena,
                    BlockKind::Train,
                    arena.args(train.config),
                    train.sections,
                    train.span,
                    None,
                    interner,
                    &dataset_configs,
                ));
            }
            #[cfg(feature = "experimental-cpkd")]
            StmtKind::DistillBlock(distill) => {
                // A header the presentation refuses cannot compile either (the
                // semantic checker refuses the same spellings with a span), so
                // no successful build reaches here with one. But `build_report`
                // is `pub` and runs no semantic analysis, so a caller that
                // hands it an unchecked AST would otherwise get "Training
                // blocks found: 0" — character for character the defect this
                // arm exists to fix. Say why instead of dropping it silently.
                match crate::cpkd::distill_as_train_block(arena, distill, interner) {
                    Ok(presented) => {
                        let student = presented
                            .student_sym
                            .map(|s| resolve(interner, s).to_string());
                        blocks.push(build_block_report(
                            arena,
                            BlockKind::Distill,
                            &presented.config,
                            presented.sections,
                            presented.span,
                            student,
                            interner,
                            &dataset_configs,
                        ));
                    }
                    Err(why) => nsl_log::nsl_log!(WARN, "codegen", 
                        "note: --training-report skipped a distill block whose \
                         header cannot be planned: {why}"
                    ),
                }
            }
            _ => {}
        }
    }
    TrainingReport {
        source_path: source_path.display().to_string(),
        train_blocks: blocks,
    }
}

/// `model_name_override` carries the name a synthetic block cannot express in
/// its config: a distill block trains the STUDENT, and `student =` is not a
/// train config key, so the presentation returns the symbol separately rather
/// than smuggling it in under `model =` (see
/// [`crate::cpkd::distill_as_train_block`]).
fn build_block_report(
    arena: &AstArena,
    kind: BlockKind,
    config: &[Arg],
    sections: TrainSectionSlice,
    block_span: Span,
    model_name_override: Option<String>,
    interner: &Interner,
    datasets: &HashMap<String, DatasetPackingConfig>,
) -> TrainBlockReport {
    let model_name = model_name_override.or_else(|| extract_model_name(arena, config, interner));
    let fase_config = extract_fase_config(arena, config, sections, block_span, interner);
    let plan = fase::plan(&fase_config);

    let pca = extract_dataset_ref_in(arena, sections, interner)
        .and_then(|ds| datasets.get(&ds))
        .filter(|cfg| cfg.enabled)
        .map(|cfg| PcaSection {
            detection: crate::pca_detect::detect(cfg, &PcaDetectConfig::default(), 2),
            packing_config: cfg.clone(),
        });

    TrainBlockReport {
        kind,
        model_name,
        fase: FaseSection { plan },
        pca,
    }
}

/// Resolve a `Symbol` to a `&str` using the interner.
fn resolve(interner: &Interner, sym: nsl_ast::Symbol) -> &str {
    interner.resolve(sym.0).unwrap_or("<unknown>")
}

fn extract_model_name(arena: &AstArena, config: &[Arg], interner: &Interner) -> Option<String> {
    for arg in config {
        if let Some(name_sym) = arg.name
            && resolve(interner, name_sym) == "model"
            && let ExprKind::Ident(sym) = arena.expr_kind(arg.value)
        {
            return Some(resolve(interner, *sym).to_string());
        }
    }
    None
}

fn extract_fase_config(
    arena: &AstArena,
    config: &[Arg],
    sections: TrainSectionSlice,
    block_span: Span,
    interner: &Interner,
) -> FaseConfig {
    let mut accumulation: u32 = 1;
    let mut grad_clip: Option<f64> = None;

    for arg in config {
        if let Some(name_sym) = arg.name {
            match resolve(interner, name_sym) {
                "grad_accumulation" => {
                    if let ExprKind::IntLiteral(n) = arena.expr_kind(arg.value) {
                        accumulation = (*n).max(1) as u32;
                    }
                }
                "grad_clip" => {
                    if let ExprKind::FloatLiteral(f) = arena.expr_kind(arg.value) {
                        grad_clip = Some(*f);
                    } else if let ExprKind::IntLiteral(n) = arena.expr_kind(arg.value) {
                        grad_clip = Some(*n as f64);
                    }
                }
                _ => {}
            }
        }
    }

    let optimizer = extract_optimizer(arena, config, sections, interner);

    let mut config = FaseConfig {
        optimizer,
        accumulation,
        grad_clip,
        allow_v_approx: true,
        ..Default::default()
    };
    // The JSON report prints the recipe's hyperparameters, so take them
    // from the resolver the compile uses: what the program wrote, and the
    // optimizer's own defaults for the rest. A block the resolver refuses
    // does not compile, and keeps the planner's placeholders.
    if let Ok(resolved) = nsl_semantic::optim_config::resolve_optim_config(
        arena,
        sections,
        block_span,
        &|sym| resolve(interner, sym).to_string(),
        nsl_semantic::train_config::TrainConfigPurpose::UserTrainBlock,
    ) {
        let o = resolved.optimizer;
        config.lr = o.lr;
        config.beta1 = o.beta1;
        config.beta2 = o.beta2;
        config.eps = o.eps;
        config.weight_decay = o.weight_decay;
        config.momentum = o.momentum;
    }
    config
}

fn extract_optimizer(
    arena: &AstArena,
    config: &[Arg],
    sections: TrainSectionSlice,
    interner: &Interner,
) -> FaseOptimizer {
    let from_expr = |expr: nsl_ast::ExprId| -> Option<FaseOptimizer> {
        if let ExprKind::Call { callee, .. } = arena.expr_kind(expr)
            && let ExprKind::Ident(sym) = arena.expr_kind(*callee)
        {
            return Some(FaseOptimizer::parse(resolve(interner, *sym)));
        }
        if let ExprKind::Ident(sym) = arena.expr_kind(expr) {
            return Some(FaseOptimizer::parse(resolve(interner, *sym)));
        }
        None
    };
    for arg in config {
        if arg.name.is_some_and(|s| resolve(interner, s) == "optimizer")
            && let Some(opt) = from_expr(arg.value)
        {
            return opt;
        }
    }
    for section in arena.train_sections(sections) {
        if let TrainSection::Optimizer(expr) = section
            && let Some(opt) = from_expr(*expr)
        {
            return opt;
        }
    }
    FaseOptimizer::Unknown
}

// ─── Display / formatting ────────────────────────────────────────────────────

impl std::fmt::Display for TrainingReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "=== Training Pipeline Report ===")?;
        writeln!(f, "File: {}", self.source_path)?;
        writeln!(f, "Training blocks found: {}", self.train_blocks.len())?;
        writeln!(f)?;

        if self.train_blocks.is_empty() {
            writeln!(f, "No training blocks found in {}.", self.source_path)?;
            return Ok(());
        }

        for (i, block) in self.train_blocks.iter().enumerate() {
            writeln!(f, "[Block {}]", i + 1)?;
            writeln!(f, "  Kind: {}", block.kind.as_str())?;
            if let Some(name) = &block.model_name {
                writeln!(f, "  Model: {}", name)?;
            }
            writeln!(f)?;
            render_fase_section(f, &block.fase)?;
            if let Some(pca) = &block.pca {
                writeln!(f)?;
                render_pca_section(f, pca)?;
            }
            if i + 1 < self.train_blocks.len() {
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

fn render_fase_section(f: &mut std::fmt::Formatter<'_>, sec: &FaseSection) -> std::fmt::Result {
    writeln!(f, "  FASE (Fused Accumulation-Step Elimination):")?;
    writeln!(f, "    grad_accumulation: {}", sec.plan.accumulation)?;
    writeln!(f, "    optimizer:         {:?}", sec.plan.recipe.optimizer)?;
    writeln!(f, "    mode:              {:?}", sec.plan.mode)?;
    writeln!(f, "    rationale:         {}", sec.plan.rationale)?;
    writeln!(
        f,
        "    backward_phases:   {}",
        format_phases(&sec.plan.backward_phases)
    )?;
    writeln!(f, "    two_phase_clip:    {}", sec.plan.two_phase_clip)?;
    Ok(())
}

fn render_pca_section(f: &mut std::fmt::Formatter<'_>, sec: &PcaSection) -> std::fmt::Result {
    writeln!(f, "  PCA (Packed Causal Attention):")?;
    if !sec.packing_config.enabled {
        writeln!(f, "    packing: disabled")?;
        return Ok(());
    }
    writeln!(f, "    packing:              enabled")?;
    writeln!(f, "    strategy:             {:?}", sec.detection.strategy)?;
    writeln!(
        f,
        "    max_sequence_length:  {}",
        sec.packing_config.max_sequence_length
    )?;
    if let Some(m) = sec.packing_config.mean_doc_length {
        writeln!(f, "    mean_doc_length:      {}", m)?;
    }
    if let Some(s) = sec.packing_config.doc_length_stddev {
        writeln!(f, "    doc_length_stddev:    {}", s)?;
    }
    Ok(())
}

fn format_phases(phases: &[fase::BackwardPhase]) -> String {
    if phases.is_empty() {
        return "(none)".to_string();
    }
    let mut runs: Vec<(String, usize)> = Vec::new();
    for p in phases {
        let label = format!("{:?}", p);
        if let Some(last) = runs.last_mut()
            && last.0 == label
        {
            last.1 += 1;
            continue;
        }
        runs.push((label, 1));
    }
    runs.into_iter()
        .map(|(label, n)| {
            if n == 1 {
                label
            } else {
                format!("{} x {}", label, n)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "experimental-fase")]
    use crate::fase::{FaseConfig, FaseOptimizer};

    #[cfg(feature = "experimental-fase")]
    fn sample_report_deferred_adamw() -> TrainingReport {
        let cfg = FaseConfig {
            optimizer: FaseOptimizer::AdamW,
            accumulation: 4,
            grad_clip: None,
            allow_v_approx: true,
            ..Default::default()
        };
        let plan = fase::plan(&cfg);
        TrainingReport {
            source_path: "pretrain.nsl".to_string(),
            train_blocks: vec![TrainBlockReport {
                kind: BlockKind::Train,
                model_name: Some("NSLCoder".to_string()),
                fase: FaseSection { plan },
                pca: None,
            }],
        }
    }

    #[cfg(feature = "experimental-fase")]
    #[test]
    fn text_formatter_mentions_fase_mode_and_accumulation() {
        let r = sample_report_deferred_adamw();
        let text = format!("{}", r);
        assert!(
            text.contains("FASE"),
            "report text missing FASE section:\n{}",
            text
        );
        assert!(
            text.contains("Deferred"),
            "report text missing mode: Deferred:\n{}",
            text
        );
        assert!(
            text.contains("4") && text.contains("accumulation"),
            "report text missing grad_accumulation: 4:\n{}",
            text
        );
    }

    #[cfg(feature = "experimental-fase")]
    #[test]
    fn json_serialization_round_trips_plan_mode() {
        let r = sample_report_deferred_adamw();
        let json = serde_json::to_string(&r).expect("serialize");
        assert!(
            json.contains("\"Deferred\""),
            "json missing mode:\n{}",
            json
        );
        assert!(
            json.contains("\"AdamW\""),
            "json missing optimizer:\n{}",
            json
        );
    }

    #[test]
    fn no_train_blocks_is_a_valid_empty_report() {
        let r = TrainingReport {
            source_path: "model_only.nsl".to_string(),
            train_blocks: vec![],
        };
        let text = format!("{}", r);
        assert!(
            text.contains("No training blocks found"),
            "empty report text missing the no-blocks message:\n{}",
            text
        );
    }

    // ── Task 3 tests ─────────────────────────────────────────────────────────

    /// Compile-time signature check.  If `build_report` doesn't have the right
    /// signature this won't compile.
    #[test]
    fn build_report_has_expected_signature() {
        fn _assert_sig() {
            let _f: fn(
                &nsl_ast::Module,
                &nsl_lexer::Interner,
                &std::path::Path,
            ) -> TrainingReport = build_report;
        }
    }

    /// Parse the `fase_deferred_adamw_equivalence.nsl` fixture, call
    /// `build_report`, and verify the FASE planner sees 1 train block in
    /// Deferred mode with accumulation == 4.
    #[test]
    fn build_report_on_parsed_fixture_finds_train_block() {
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/fase_deferred_adamw_equivalence.nsl");

        let source = std::fs::read_to_string(&fixture)
            .unwrap_or_else(|e| panic!("failed to read fixture {:?}: {}", fixture, e));

        let mut interner = nsl_lexer::Interner::new();
        let (tokens, lex_diags) =
            nsl_lexer::tokenize(&source, nsl_errors::FileId(0), &mut interner);
        let lex_errors: Vec<_> = lex_diags
            .iter()
            .filter(|d| matches!(d.level, nsl_errors::Level::Error))
            .collect();
        assert!(lex_errors.is_empty(), "lex errors: {:?}", lex_errors);

        let parsed = nsl_parser::parse(&tokens, &mut interner);
        let parse_errors: Vec<_> = parsed
            .diagnostics
            .iter()
            .filter(|d| matches!(d.level, nsl_errors::Level::Error))
            .collect();
        assert!(parse_errors.is_empty(), "parse errors: {:?}", parse_errors);

        let report = build_report(&parsed.module, &interner, &fixture);

        assert_eq!(
            report.train_blocks.len(),
            1,
            "expected 1 train block, found {}",
            report.train_blocks.len()
        );

        let block = &report.train_blocks[0];

        assert_eq!(
            block.fase.plan.accumulation, 4,
            "expected accumulation == 4, got {}",
            block.fase.plan.accumulation
        );

        #[cfg(feature = "experimental-fase")]
        assert_eq!(
            block.fase.plan.mode,
            crate::fase::FaseMode::Deferred,
            "expected FaseMode::Deferred, got {:?}",
            block.fase.plan.mode
        );

        // Model name should be extracted as "m" from `train(model = m, ...)`.
        assert_eq!(
            block.model_name.as_deref(),
            Some("m"),
            "expected model_name == Some(\"m\"), got {:?}",
            block.model_name
        );
    }

    /// The recipe in the report carries the hyperparameters the compile
    /// would use, including the defaults of the arguments left out.
    #[test]
    fn the_report_recipe_carries_the_optimizers_values() {
        for (optimizer, lr, beta2, weight_decay) in [
            ("AdamW()", 1e-3, 0.999, 0.01),
            ("Lion()", 1e-4, 0.99, 0.0),
            ("AdamW(lr = 0.05, weight_decay = 0.0)", 0.05, 0.999, 0.0),
        ] {
            let source = format!(
                "train(model = m, epochs = 1, grad_accumulation = 2):\n    \
                 optimizer: {optimizer}\n    step(batch):\n        let loss = batch\n"
            );
            let mut interner = nsl_lexer::Interner::new();
            let (tokens, _) =
                nsl_lexer::tokenize(&source, nsl_errors::FileId(0), &mut interner);
            let parsed = nsl_parser::parse(&tokens, &mut interner);
            let report =
                build_report(&parsed.module, &interner, std::path::Path::new("d.nsl"));
            let recipe = &report.train_blocks[0].fase.plan.recipe;
            assert_eq!(
                (recipe.lr, recipe.beta2, recipe.weight_decay),
                (lr, beta2, weight_decay),
                "{optimizer}"
            );
        }
    }

    /// A source file with no train blocks should yield an empty report.
    #[test]
    fn build_report_no_train_blocks() {
        let source = "let x = 1\nlet y = 2\n";
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize(source, nsl_errors::FileId(0), &mut interner);
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        let path = std::path::Path::new("dummy.nsl");
        let report = build_report(&parsed.module, &interner, path);
        assert!(report.train_blocks.is_empty(), "expected no train blocks");
    }
}
