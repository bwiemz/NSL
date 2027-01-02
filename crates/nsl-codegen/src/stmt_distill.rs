//! The `distill` block lowering: `compile_distill_block` builds a synthetic
//! `TrainBlock` from the distill sections, installs the
//! `active_distill_context` (student/teacher symbols, epochs, the frozen
//! teacher instance) on the compiler and delegates to the train-block
//! driver, then renders the CPKD report.
//!
//! Moved out of `stmt.rs` whole, byte-for-byte (roadmap A1); the statement
//! dispatch (`stmt.rs::compile_stmt_dispatch`) still calls it.

use cranelift_frontend::FunctionBuilder;

use nsl_ast::expr::ExprKind;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;

impl Compiler<'_> {
    /// CPKD: lower a `distill(teacher=t, student=s, epochs=N):` block.
    ///
    /// v1 strategy: distillation IS a training loop over the student, so we
    /// delegate to `compile_train_block` with (a) a synthetic `TrainBlock`
    /// carrying the distill sections and (b) an `active_distill_context`
    /// installed on the compiler.  Inside `compile_train_block_inner` the
    /// context: seeds `model_sym = student` / `epochs`, registers the
    /// teacher instance for method inlining with its fields FROZEN on the
    /// Wengert extractor (I-11: teacher fields become Input leaves → no
    /// adjoints → teacher backward structurally absent), forbids the tape
    /// fallback (F-06: a tape would record teacher ops and allocate teacher
    /// grad buffers), and resolves teacher-field Input leaves to Cranelift
    /// values via `load_source_ad_named_param`.
    pub(crate) fn compile_distill_block(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        distill: &nsl_ast::block::DistillBlock,
        distill_block_stmt_id: nsl_ast::NodeId,
    ) -> Result<(), CodegenError> {
        // Deferred compositions refuse loudly rather than degrade.
        if self.features.pipeline_config.is_some() {
            return Err(CodegenError::new(
                "distill blocks do not support pipeline-parallel training in CPKD v1 \
                 (remove the pipeline configuration or use a train block)",
            ));
        }
        if !self.features.source_ad_enabled {
            return Err(CodegenError::new(
                "distill blocks require source AD (build with --source-ad): the \
                 teacher-freeze guarantee (I-11) is enforced structurally on the \
                 Wengert list; tape AD would record teacher ops and allocate \
                 teacher gradient buffers (F-06)",
            ));
        }

        // ── Present the distill header as a train header ────────────────
        // `cpkd::distill_as_train_block` is the ONE place that says which
        // header keys travel and how, shared with `training_report` — which
        // is the point: a distill block is a training loop, and before this
        // the module-level AST scans matched `StmtKind::TrainBlock` and saw
        // nothing at all, reporting "Training blocks found: 0" for a block
        // that trains and computing `segment_masked = false` for a packed
        // corpus. Keeping the extraction here, private to codegen, is what
        // left those scans nothing to read.
        let presented =
            crate::cpkd::distill_as_train_block(&self.arena, distill, self.interner)
                .map_err(CodegenError::new)?;
        let epochs = presented.epochs;
        let teacher_sym = presented.teacher_sym.ok_or_else(|| {
            CodegenError::new("distill block requires 'teacher=<model ident>'")
        })?;
        let student_sym = presented.student_sym.ok_or_else(|| {
            CodegenError::new("distill block requires 'student=<model ident>'")
        })?;

        // ── Read the loss: section ──────────────────────────────────────
        // `alpha` and `temperature` are the only keys that reach codegen
        // with a meaning: the semantic layer refuses the feature-matching
        // keys and `attn_transfer = true`, none of which is implemented.
        // The values do not define the loss (the step body does); they are
        // checked against the `fused_kl_ce(...)` call that must consume
        // them (`WengertExtractor`, `plan_cpkd_report`).
        let mut loss_alpha_explicit: Option<f64> = None;
        let mut loss_temperature_explicit: Option<f64> = None;
        for entry in self.arena.args(distill.loss) {
            let Some(name_sym) = entry.name else { continue };
            let value = match *self.arena.expr_kind(entry.value) {
                ExprKind::FloatLiteral(v) => Some(v),
                ExprKind::IntLiteral(v) => Some(v as f64),
                _ => None,
            };
            match self.resolve_sym(name_sym) {
                "alpha" => loss_alpha_explicit = value,
                "temperature" => loss_temperature_explicit = value,
                _ => {}
            }
        }

        let synthetic_config = self.arena.to_mut().alloc_args(presented.config);
        let synthetic = nsl_ast::block::TrainBlock {
            config: synthetic_config,
            sections: presented.sections,
            span: presented.span,
        };
        let distill_config = self.arena.args(distill.config).to_vec();
        self.record_model_types(state, &distill_config);

        // Per-block @fused_kl_ce dispatch (mirrors CFTP v10 item 3's
        // per-train-block @fused_lm_ce lookup by stmt id).
        let fused_kl_ce = self
            .fused_kl_ce_configs
            .iter()
            .find(|c| c.distill_block_stmt_id == distill_block_stmt_id)
            .cloned();

        let saved_context = self.active_distill_context.replace(crate::cpkd::DistillContext {
            teacher_sym,
            student_sym,
            epochs,
            fused_kl_ce,
            loss_alpha_explicit,
            loss_temperature_explicit,
        });
        let result = self.compile_train_block(builder, state, &synthetic, distill_block_stmt_id);
        self.active_distill_context = saved_context;

        // Render the Distillation Build Report (facts collected during the
        // source-AD extraction inside the inner lowering). Stderr, CFIE
        // convention for in-codegen build reports.
        if result.is_ok()
            && let Some(plan) = self.bus.take_cpkd_plan()
        {
            eprint!("{}", plan.render_report());
        }
        result
    }
}
