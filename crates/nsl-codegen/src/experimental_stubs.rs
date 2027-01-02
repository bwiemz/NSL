//! Minimal POD compatibility types when experimental features are compiled out.
//! This keeps public config/bus/report structs (`CompileOptions`, `PassBus`,
//! `ProfileReport`, etc.) stable across feature combinations without compiling
//! the ~74K LOC of experimental research passes in default builds.
#![allow(dead_code, unused_variables, clippy::all)]

#[cfg(not(feature = "experimental-cfie"))]
pub mod cfie {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub enum CfieMode {
        Full,
        Sampling,
        #[default]
        Off,
    }
    impl CfieMode {
        pub fn as_str(self) -> &'static str {
            match self {
                CfieMode::Full => "full",
                CfieMode::Sampling => "sampling",
                CfieMode::Off => "off",
            }
        }
        pub fn parse(s: &str) -> Option<Self> {
            match s {
                "full" | "auto" => Some(CfieMode::Full),
                "sampling" => Some(CfieMode::Sampling),
                "off" | "disable" | "disabled" => Some(CfieMode::Off),
                _ => None,
            }
        }
    }

    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    pub struct CfiePlan {
        pub mode: CfieMode,
        pub target_gpu: String,
    }
}

#[cfg(not(feature = "experimental-cfie"))]
pub mod cfie_persistent {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
    pub enum FusionLevel {
        None,
        Level1,
        Level2,
        Level3,
    }
}

#[cfg(not(feature = "experimental-cfie"))]
pub mod serve {
    #[derive(Debug, Clone, Default)]
    pub struct CfieServeGen {
        pub refusal: Option<String>,
        pub max_new_tokens: i64,
        pub eos_token_id: i64,
        pub rng_seed: i64,
        pub prompt_len: i64,
    }
}

#[cfg(not(feature = "experimental-cfie"))]
pub mod speculative {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SpeculativeMethod {
        Draft,
        Medusa,
        Eagle2,
        Lookahead,
    }
    #[derive(Debug, Clone, PartialEq)]
    pub struct SpeculativeInfo {
        pub method: SpeculativeMethod,
        pub draft_model: Option<String>,
        pub num_tokens: usize,
        pub temperature: f32,
        pub tree_width: usize,
        pub token_budget: usize,
        pub expansion_k: usize,
        pub ngram_size: usize,
    }
}

#[cfg(not(feature = "experimental-cpkd"))]
pub mod cpkd {
    #[derive(Debug, Clone, PartialEq)]
    pub enum DistillLoss {
        KlCe { alpha: Option<f64>, temperature: Option<f64>, fused: bool },
        StepBody,
    }

    #[derive(Debug, Clone)]
    pub struct DistillContext {
        pub teacher_sym: nsl_ast::Symbol,
        pub student_sym: nsl_ast::Symbol,
        pub epochs: i64,
        pub fused_kl_ce: Option<crate::FusedKlCeDecoratorConfig>,
        pub alpha: Option<f64>,
        pub temperature: Option<f64>,
        pub matched_loss_call: Option<DistillLoss>,
        pub loss_alpha_explicit: Option<f64>,
        pub loss_temperature_explicit: Option<f64>,
    }

    #[derive(Debug, Clone, Default)]
    pub struct CpkdPlan {
        pub loss: Option<DistillLoss>,
    }
}

#[cfg(not(feature = "experimental-cpkd"))]
pub mod cpkd_fused_loss {
    #[derive(Debug, Clone, Default)]
    pub struct FusedKlCeConfig {
        pub vocab_size: u32,
        pub student_hidden: u32,
        pub teacher_hidden: u32,
        pub batch_size: u32,
        pub seq_len: u32,
        pub vocab_tile: u32,
        pub gpu_sm: u32,
        pub ignore_index: i64,
    }
}

#[cfg(not(feature = "experimental-csha"))]
pub mod csha_boundary {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ProjKind {
        Q,
        K,
        V,
    }
}

#[cfg(not(feature = "experimental-csha"))]
pub mod csha_apply {
    use crate::csha_boundary::ProjKind;
    use crate::flash_attention::FlashAttentionConfig;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum MarkRole {
        NormPrologue,
        RoPEEpilogue,
        OutputProjEpilogue,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct CshaChainVarIds {
        pub x_norm_var: crate::wengert::VarId,
        pub norm_weight_var: Option<crate::wengert::VarId>,
        pub wq_var: crate::wengert::VarId,
        pub wk_var: crate::wengert::VarId,
        pub wv_var: crate::wengert::VarId,
        pub rmsnorm_eps: Option<crate::wengert::NormEps>,
    }

    #[derive(Debug, Clone)]
    pub struct FusionMark {
        pub layer: String,
        pub kind: Option<ProjKind>,
        pub param_name: String,
        pub role: MarkRole,
        pub config: Option<FlashAttentionConfig>,
        pub backward_emitted: std::cell::Cell<bool>,
        pub chain_varids: Option<CshaChainVarIds>,
    }

    #[derive(Debug, Clone, Default)]
    pub struct CshaExtrasStub {
        pub save_activations_for_backward: bool,
    }

    #[derive(Debug, Clone, Default)]
    pub struct BridgeResult {
        pub marks: Vec<FusionMark>,
    }

    impl BridgeResult {
        pub fn extras_for_layer(&self, _layer: &str) -> Option<&CshaExtrasStub> {
            None
        }
    }

    #[derive(Debug, Clone, Copy)]
    pub struct CshaSavePointers {
        pub q_proj: cranelift_codegen::ir::Value,
        pub k_proj: cranelift_codegen::ir::Value,
        pub v_proj: cranelift_codegen::ir::Value,
        pub row_max: cranelift_codegen::ir::Value,
        pub row_sum: cranelift_codegen::ir::Value,
        pub x_raw: cranelift_codegen::ir::Value,
        pub out: cranelift_codegen::ir::Value,
        pub cos: cranelift_codegen::ir::Value,
        pub sin: cranelift_codegen::ir::Value,
        pub eps_bits: cranelift_codegen::ir::Value,
        pub backward_ptx_data_id: Option<cranelift_module::DataId>,
        pub backward_name_data_id: Option<cranelift_module::DataId>,
        pub backward_tier_b_on_ptx_data_id: Option<cranelift_module::DataId>,
        pub backward_tier_b_on_name_data_id: Option<cranelift_module::DataId>,
    }
}

#[cfg(not(feature = "experimental-csha"))]
pub mod pca_segment {
    use serde::Serialize;
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
    pub enum SegmentResidency {
        Shared,
        Streamed,
    }
    pub const DEFAULT_SMEM_SEGMENT_BUDGET: u64 =
        nsl_abi::wire::pca_tier_b::SEGMENT_IDS_SMEM_BYTES as u64;
}

#[cfg(not(feature = "experimental-csha"))]
pub mod pca_rope {
    pub const MAX_NUM_DOCS: u32 = 256;
    pub fn emit_doc_starts_smem_load(_ptx: &mut String) {}
}

#[cfg(not(feature = "experimental-csha"))]
pub mod pca_detect {
    use serde::Serialize;
    #[derive(Debug, Clone, Serialize, Default)]
    pub struct DatasetPackingConfig {
        pub enabled: bool,
        pub max_sequence_length: u32,
        pub mean_doc_length: Option<u32>,
        pub doc_length_stddev: Option<u32>,
        pub separator_token_id: Option<i64>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
    pub enum PcaStrategy {
        NoPacking,
        SegmentIdMasked,
        PerDocumentCta,
    }

    #[derive(Debug, Clone, Serialize)]
    pub struct PcaDetection {
        pub strategy: PcaStrategy,
        pub expected_doc_fraction: f64,
        pub rationale: String,
        pub segment_id_bytes_per_batch: u64,
        pub eliminated_mask_bytes_per_batch: u64,
    }

    #[derive(Debug, Clone, Default)]
    pub struct PcaDetectConfig;

    pub fn detect(
        cfg: &DatasetPackingConfig,
        _params: &PcaDetectConfig,
        _dtype_bytes: u64,
    ) -> PcaDetection {
        PcaDetection {
            strategy: if cfg.enabled {
                PcaStrategy::SegmentIdMasked
            } else {
                PcaStrategy::NoPacking
            },
            expected_doc_fraction: 1.0,
            rationale: "experimental-csha disabled".to_string(),
            segment_id_bytes_per_batch: 0,
            eliminated_mask_bytes_per_batch: 0,
        }
    }

    pub fn apply_user_strategy_override(det: PcaDetection, _force_per_doc: bool) -> PcaDetection {
        det
    }
}

#[cfg(not(feature = "experimental-csha"))]
pub mod pca_per_doc {
    use crate::flash_attention::FlashAttentionConfig;
    use crate::pca_detect::{DatasetPackingConfig, PcaDetection};

    #[derive(Debug, Clone)]
    pub struct PerDocCtaPlan {
        pub fa_config: FlashAttentionConfig,
        pub max_doc_len: u32,
        pub num_docs_per_batch: u32,
        pub mean_doc_len: u32,
        pub reason: String,
    }

    #[derive(Debug, Clone, Default)]
    pub struct PerDocAdmitConfig {
        pub enable_per_doc_cta: bool,
    }

    pub fn admit(
        _det: &PcaDetection,
        _fa: &FlashAttentionConfig,
        _ds: &DatasetPackingConfig,
        _cfg: &PerDocAdmitConfig,
    ) -> Result<PerDocCtaPlan, String> {
        Err("experimental-csha disabled".to_string())
    }
}

#[cfg(not(feature = "experimental-csha"))]
pub mod pca_tier_b {
    use cranelift_codegen::ir::{InstBuilder, Value, types as cl_types};
    use cranelift_frontend::FunctionBuilder;
    use crate::flash_attention::FlashAttentionConfig;

    pub const TIER_B_MAX_BAKED_SEQ_LEN: u32 = 0;

    pub struct TierBEmission {
        pub base_kernel_name: String,
        pub base_ptx: Vec<u8>,
        pub tier_b_on_ptx: Option<Vec<u8>>,
        pub tier_b_on_kernel_name: Option<String>,
    }

    pub fn tier_b_disabled_sentinel(builder: &mut FunctionBuilder) -> [Value; 2] {
        let z = builder.ins().iconst(cl_types::I64, 0);
        [z, z]
    }

    pub fn tier_b_enabled(
        builder: &mut FunctionBuilder,
        _module: &mut cranelift_object::ObjectModule,
        _pid: cranelift_module::DataId,
        _nid: cranelift_module::DataId,
    ) -> [Value; 2] {
        tier_b_disabled_sentinel(builder)
    }

    pub fn should_emit_tier_b_at_codegen(_cfg: &FlashAttentionConfig) -> bool {
        false
    }

    pub fn emit_tier_b_variants_for_config(cfg: &FlashAttentionConfig) -> TierBEmission {
        let base_kernel_name =
            crate::flash_attention_selector::flash_attention_kernel_name_selected(cfg);
        let base_ptx =
            crate::flash_attention_selector::synthesize_flash_attention_ptx_selected(cfg);
        TierBEmission {
            base_kernel_name,
            base_ptx,
            tier_b_on_ptx: None,
            tier_b_on_kernel_name: None,
        }
    }
}

#[cfg(not(feature = "experimental-csha"))]
pub mod pca_tilerange {
    use crate::flash_attention::FlashAttentionConfig;
    use crate::pca_segment::SegmentResidency;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum IterationOrder {
        QOuter,
        KVOuter,
    }

    pub fn should_emit_tier_b(
        _cfg: &FlashAttentionConfig,
        _seq_len: u64,
        _residency: SegmentResidency,
    ) -> bool {
        false
    }

    pub fn tier_b_range_table_bytes(_cfg: &FlashAttentionConfig, _seq_len: u32) -> u32 {
        0
    }

    pub fn emit_range_table_preamble(
        _ptx: &mut String,
        _cfg: &FlashAttentionConfig,
        _seq_len: u32,
        _label: &str,
        _offset: u32,
    ) {}

    pub fn emit_skip_predicate(
        _ptx: &mut String,
        _cfg: &FlashAttentionConfig,
        _seq_len: u32,
        _q_tile_reg: &str,
        _kv_tile_reg: &str,
        _range_table_base: u32,
        _skip_label: &str,
        _order: IterationOrder,
    ) {}
}

#[cfg(not(feature = "experimental-csha"))]
pub mod pca_activation {
    use crate::pca_detect::DatasetPackingConfig;

    pub fn collect_dataset_configs(
        _arena: &nsl_ast::AstArena,
        _stmts: &[nsl_ast::StmtId],
        _interner: &nsl_lexer::Interner,
    ) -> std::collections::HashMap<String, DatasetPackingConfig> {
        std::collections::HashMap::new()
    }

    pub fn extract_dataset_ref(
        _arena: &nsl_ast::AstArena,
        _train: &nsl_ast::block::TrainBlock,
        _interner: &nsl_lexer::Interner,
    ) -> Option<String> {
        None
    }

    pub fn extract_dataset_ref_in(
        _arena: &nsl_ast::AstArena,
        _sections: nsl_ast::TrainSectionSlice,
        _interner: &nsl_lexer::Interner,
    ) -> Option<String> {
        None
    }

    pub fn detect_packing_for_stmts(
        _arena: &nsl_ast::AstArena,
        _stmts: &[nsl_ast::StmtId],
        _interner: &nsl_lexer::Interner,
    ) -> bool {
        false
    }

    pub fn resolve_packing_config_for_stmts(
        _arena: &nsl_ast::AstArena,
        _stmts: &[nsl_ast::StmtId],
        _interner: &nsl_lexer::Interner,
    ) -> Option<DatasetPackingConfig> {
        None
    }
}

#[cfg(not(feature = "experimental-cpdt"))]
pub mod cpdt {
    use serde::Serialize;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
    pub enum CpdtMode {
        Full,
        ZeroOnly,
        #[default]
        Off,
    }
    impl CpdtMode {
        pub fn as_str(self) -> &'static str {
            match self {
                CpdtMode::Full => "full",
                CpdtMode::ZeroOnly => "zero_only",
                CpdtMode::Off => "off",
            }
        }
        pub fn parse(s: &str) -> Option<Self> {
            match s {
                "full" | "auto" => Some(CpdtMode::Full),
                "zero_only" | "zero" => Some(CpdtMode::ZeroOnly),
                "off" | "disable" | "disabled" => Some(CpdtMode::Off),
                _ => None,
            }
        }
    }

    #[derive(Debug, Clone, Default)]
    pub struct CpdtPlan {
        pub mode: CpdtMode,
        pub memory_budget_bytes: u64,
        pub applied_zero_stage: Option<u8>,
    }
}

#[cfg(not(feature = "experimental-cpdt"))]
pub mod cpdt_zero {
    #[derive(Debug, Clone, PartialEq)]
    pub struct ClusterSpec {
        pub num_gpus: u32,
        pub intra_node_bw_gbps: f64,
        pub inter_node_bw_gbps: f64,
        pub gpu_vram_bytes: u64,
        pub nvlink_domain_gpus: u32,
    }
    impl Default for ClusterSpec {
        fn default() -> Self {
            Self {
                num_gpus: 1,
                intra_node_bw_gbps: 900.0,
                inter_node_bw_gbps: 50.0,
                gpu_vram_bytes: 80 * 1024 * 1024 * 1024,
                nvlink_domain_gpus: 8,
            }
        }
    }
}

#[cfg(not(feature = "experimental-cpdt"))]
pub mod cpdt_optim {
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct AdamWHyperparams {
        pub lr: f64,
        pub beta1: f64,
        pub beta2: f64,
        pub eps: f64,
        pub weight_decay: f64,
    }
    impl Default for AdamWHyperparams {
        fn default() -> Self {
            Self {
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
            }
        }
    }
}

#[cfg(not(feature = "experimental-cpdt"))]
pub mod context_parallel {
    #[derive(Debug, Clone, PartialEq)]
    pub struct ContextParallelInfo {
        pub ring_size: usize,
    }
}

#[cfg(not(feature = "experimental-cpdt"))]
pub mod pipeline {
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum ScheduleType {
        OneF1B,
        GPipe,
    }
    #[derive(Debug, Clone)]
    pub struct PipelineConfig {
        pub num_stages: usize,
        pub schedule_type: ScheduleType,
        pub checkpoint_stages: bool,
    }
    #[derive(Debug, Clone)]
    pub struct ParallelismConfig {
        pub data_parallel: usize,
        pub tensor_parallel: usize,
        pub pipeline_parallel: usize,
    }
}

#[cfg(not(feature = "experimental-cpdt"))]
pub mod moe {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub enum MoeActivation {
        Identity = 0,
        #[default]
        Silu = 1,
        Gelu = 2,
        Relu = 3,
    }
    #[derive(Debug, Clone, PartialEq)]
    pub struct MoeInfo {
        pub num_experts: usize,
        pub top_k: usize,
        pub capacity_factor: f32,
        pub aux_loss_coeff: f32,
        pub activation: MoeActivation,
    }
}

#[cfg(not(feature = "experimental-wggo"))]
pub mod wggo_model_shape {
    #[derive(Debug, Clone, Copy, Default)]
    pub struct AttentionGeometry {
        pub batch: u64,
        pub seq: u64,
        pub d_model: u64,
        pub head_dim: u64,
        pub n_heads: u64,
        pub n_kv_heads: u64,
    }
}

#[cfg(not(feature = "experimental-wggo"))]
pub mod wggo {
    #[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
    pub struct WggoPlan {
        pub applied: crate::wggo_apply::AppliedPlan,
    }
}

#[cfg(not(feature = "experimental-wggo"))]
pub mod wggo_apply {
    #[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
    pub struct AppliedLayer {
        pub layer_index: u32,
        pub layer_name: String,
    }
    #[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
    pub struct AppliedPlan {
        pub layers: Vec<AppliedLayer>,
        pub total_us: f64,
        pub peak_memory_bytes: u64,
    }
}

#[cfg(not(feature = "experimental-wggo"))]
pub mod wggo_overrides {
    use serde::Serialize;

    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    pub enum OverrideRejectReason {
        SmemBudgetExceeded { actual_kb: u32, limit_kb: u32 },
        RankClampedToBounds { r_min: u32, r_max: u32 },
        RankForbiddenByWggo,
        BudgetExceededDowngraded { original_rank: u32, final_rank: u32 },
        AdapterSiteOutsidePlacement { placement: String },
        FaseModeInfeasible {
            optimizer: crate::fase::FaseOptimizer,
            global_mode: crate::fase::FaseMode,
        },
        PackingRequiresPackedDataset { requested_mode: String },
        PackingMaskingMandatoryForPackedDataset,
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    pub struct OverrideDiagnostic {
        pub layer_index: u32,
        pub layer_name: String,
        pub requested: String,
        pub applied: String,
        pub reason: OverrideRejectReason,
    }

    #[derive(Debug, Clone, Serialize)]
    pub struct PerLayerOverride {
        pub layer_index: u32,
        pub layer_name: String,
        pub requested_csha_level: Option<crate::cfie_persistent::FusionLevel>,
        pub fase_fused: bool,
        pub packing_mode: u8,
        pub shard_factor: u32,
        pub optim_m_bits: u8,
        pub optim_v_bits: u8,
    }

    #[derive(Debug, Clone, Default, Serialize)]
    pub struct WggoOverrides {
        pub per_layer: Vec<PerLayerOverride>,
    }

    impl WggoOverrides {
        pub fn from_applied(_applied: &crate::wggo_apply::AppliedPlan) -> Self {
            Self::default()
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PackingKernelState {
        NoMaskedKernels,
        SourceMasked,
        FusedSegmentMasked,
        TierBMasked,
        PerDocCta,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum PackingVerdict {
        Consumed { kernel: &'static str },
        Rejected(OverrideRejectReason),
    }

    #[derive(Debug, Clone)]
    pub struct PackingDiagnostic {
        pub layer_name: String,
        pub packing_mode: u8,
        pub verdict: PackingVerdict,
    }

    pub fn collect_packing_diagnostics(
        _applied: &crate::wggo_apply::AppliedPlan,
        _state: PackingKernelState,
    ) -> Vec<PackingDiagnostic> {
        Vec::new()
    }

    pub fn packing_mode_name(mode: u8) -> &'static str {
        match mode {
            0 => "none",
            1 => "segment_id",
            2 => "tile_skip",
            3 => "multi_seq",
            _ => "invalid",
        }
    }
}

#[cfg(not(feature = "experimental-wggo"))]
pub mod wggo_prepass {
    use crate::error::CodegenError;
    use nsl_ast::{AstArena, StmtId};

    #[derive(Debug, Clone)]
    pub struct WggoPrePlan {
        pub train_block_stmt_id: nsl_ast::NodeId,
        pub is_first_train_block: bool,
        pub contains_attention: bool,
        pub overrides: crate::wggo_overrides::WggoOverrides,
        pub plan: crate::wggo::WggoPlan,
    }

    pub fn wggo_mode_enabled(_options: &crate::CompileOptions) -> bool {
        false
    }

    pub fn plan_prefers_segment_id(_overrides: &crate::wggo_overrides::WggoOverrides) -> bool {
        false
    }

    pub fn stmts_contain_masked_sdpa(
        _arena: &AstArena,
        _stmts: &[StmtId],
        _interner: &nsl_lexer::Interner,
    ) -> bool {
        false
    }

    pub fn model_arg_span(
        _arena: &AstArena,
        train: &nsl_ast::block::TrainBlock,
        _interner: &nsl_lexer::Interner,
    ) -> nsl_errors::Span {
        train.span
    }

    pub fn run(
        _compiler: &mut crate::compiler::Compiler,
        _stmts: &[StmtId],
    ) -> Result<Vec<WggoPrePlan>, CodegenError> {
        Ok(Vec::new())
    }
}

#[cfg(not(feature = "experimental-wggo"))]
pub mod wggo_graph {
    pub fn layer_prefix(name: &str) -> Option<String> {
        for pat in ["blocks.", "layers.", "h."] {
            let start = if name.starts_with(pat) {
                Some(0)
            } else {
                name.find(&format!(".{pat}")).map(|i| i + 1)
            };
            if let Some(s) = start {
                let rest = &name[s + pat.len()..];
                if let Some(end) = rest.find('.') {
                    return Some(format!("{}{}", pat, &rest[..end]));
                }
            }
        }
        None
    }
}

#[cfg(not(feature = "experimental-wrga"))]
pub mod wrga {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct WrgaAblation {
        pub skip_wengert_pruning: bool,
        pub skip_roofline_placement: bool,
        pub skip_spectral_allocation: bool,
        pub skip_fusion_integration: bool,
        pub skip_memory_planning: bool,
    }
    impl WrgaAblation {
        pub fn is_active(&self) -> bool {
            self.skip_wengert_pruning
                || self.skip_roofline_placement
                || self.skip_spectral_allocation
                || self.skip_fusion_integration
                || self.skip_memory_planning
        }
    }

    #[derive(Debug, Clone)]
    pub struct PruneResult {
        pub pruned: crate::wengert::WengertTape,
    }

    #[derive(Debug, Clone)]
    pub struct WrgaPlan {
        pub prune: PruneResult,
        pub fusion: crate::wrga_fusion::FusionPlan,
        pub memory: crate::wrga_memory::MemoryPlan,
        pub override_diagnostics: Vec<crate::wggo_overrides::OverrideDiagnostic>,
    }

    impl crate::compiler::Compiler<'_> {
        pub(crate) fn check_wrga_decorators(
            &self,
            _model_var_name: &str,
            _model_type_name: &str,
            _param_paths: &[String],
        ) -> Result<(), crate::error::CodegenError> {
            Ok(())
        }
    }
}

#[cfg(not(feature = "experimental-wrga"))]
pub mod wrga_fusion {
    use serde::{Deserialize, Serialize};
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub enum FusionTarget {
        Standalone,
        FusedLora,
        FusedIa3,
    }
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct FusionDecision {
        pub site: String,
        pub target: FusionTarget,
        pub extra_hbm_bytes: u64,
        pub rationale: String,
    }
    #[derive(Debug, Clone, Default, Serialize, Deserialize)]
    pub struct FusionPlan {
        pub decisions: Vec<FusionDecision>,
        pub constituents: std::collections::HashMap<nsl_ast::NodeId, Vec<nsl_ast::NodeId>>,
    }
    impl FusionPlan {
        pub fn constituents_of(&self, root: nsl_ast::NodeId) -> Vec<nsl_ast::NodeId> {
            self.constituents.get(&root).cloned().unwrap_or_else(|| vec![root])
        }
    }
}

#[cfg(not(feature = "experimental-wrga"))]
pub mod wrga_memory {
    use crate::wengert::VarId;
    pub type SlotId = u32;
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct SlotAssignment {
        pub var: VarId,
        pub slot: SlotId,
        pub size_bytes: u64,
        pub birth: u32,
        pub death: u32,
    }
    #[derive(Debug, Clone, Default, PartialEq)]
    pub struct MemoryPlanStats {
        pub live_activations: usize,
        pub slots_used: usize,
        pub naive_peak_bytes: u64,
        pub planned_peak_bytes: u64,
    }
    #[derive(Debug, Clone, Default)]
    pub struct MemoryPlan {
        pub assignments: Vec<SlotAssignment>,
        pub stats: MemoryPlanStats,
    }
}

#[cfg(not(feature = "experimental-wrga"))]
pub mod wrga_adapter_inject {
    #[derive(Debug, Clone, Default)]
    pub struct AdapterSite {
        pub param_path: String,
        pub target_model: String,
        pub synthesized_fields: Vec<String>,
    }
}

#[cfg(not(feature = "experimental-wrga"))]
pub mod wrga_fused_ptx {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct LoraKernelKey {
        pub m: u32,
        pub n: u32,
        pub k: u32,
        pub rank: u32,
        pub target_sm: u32,
    }
}

#[cfg(not(feature = "experimental-wrga"))]
pub mod wrga_adapter_init {
    pub fn sidetable_len(_compiler: &crate::compiler::Compiler, _model_name: &str) -> usize {
        0
    }
}

#[cfg(not(feature = "experimental-fase"))]
pub mod fase {
    use serde::Serialize;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
    pub enum FaseOptimizer {
        #[default]
        AdamW,
        Adam,
        Sgd,
        Lion,
        Unknown,
    }
    impl FaseOptimizer {
        pub fn parse(name: &str) -> Self {
            match name.to_ascii_lowercase().as_str() {
                "adamw" => FaseOptimizer::AdamW,
                "adam" => FaseOptimizer::Adam,
                "sgd" => FaseOptimizer::Sgd,
                "lion" => FaseOptimizer::Lion,
                _ => FaseOptimizer::Unknown,
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
    pub enum FaseMode {
        #[default]
        Passthrough,
        Deferred,
        FullBuffer,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
    pub enum FaseForce {
        Off,
        FullBuffer,
        Deferred,
    }

    #[derive(Debug, Clone)]
    pub struct FaseConfig {
        pub optimizer: FaseOptimizer,
        pub accumulation: u32,
        pub grad_clip: Option<f64>,
        pub lr: f64,
        pub beta1: f64,
        pub beta2: f64,
        pub eps: f64,
        pub weight_decay: f64,
        pub momentum: f64,
        pub allow_v_approx: bool,
        pub forced_mode: Option<FaseForce>,
    }

    impl Default for FaseConfig {
        fn default() -> Self {
            Self {
                optimizer: FaseOptimizer::AdamW,
                accumulation: 1,
                grad_clip: None,
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                momentum: 0.0,
                allow_v_approx: true,
                forced_mode: None,
            }
        }
    }

    #[derive(Debug, Clone, Serialize)]
    pub struct UpdateRecipe {
        pub optimizer: FaseOptimizer,
        pub accum_scale: f64,
        pub one_minus_beta1: f64,
        pub one_minus_beta2: f64,
        pub lr: f64,
        pub eps: f64,
        pub weight_decay: f64,
        pub beta1: f64,
        pub beta2: f64,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
    pub struct BackwardPhase;

    #[derive(Debug, Clone, Serialize)]
    pub struct FasePlan {
        pub mode: FaseMode,
        pub accumulation: u32,
        pub backward_phases: Vec<BackwardPhase>,
        pub recipe: UpdateRecipe,
        pub two_phase_clip: bool,
        pub rationale: String,
        pub per_layer_modes: Option<Vec<FaseMode>>,
        pub override_diagnostics: Vec<crate::wggo_overrides::OverrideDiagnostic>,
    }

    pub fn plan(cfg: &FaseConfig) -> FasePlan {
        crate::pass_trace::record("FASE");
        let accumulation = cfg.accumulation.max(1);
        let (mode, rationale) = if accumulation == 1 {
            crate::pass_trace::record_disposition(
                "FASE",
                crate::pass_trace::PassDisposition::Declined {
                    reason: crate::pass_trace::DeclineReason::ModeOff,
                },
            );
            (FaseMode::Passthrough, "accumulation=1 — no FASE rewrite needed".to_string())
        } else {
            crate::pass_trace::record_disposition(
                "FASE",
                crate::pass_trace::PassDisposition::Declined {
                    reason: crate::pass_trace::DeclineReason::FeatureDisabled(
                        "experimental-fase feature disabled",
                    ),
                },
            );
            (
                FaseMode::FullBuffer,
                "experimental-fase feature disabled — using full gradient buffer".to_string(),
            )
        };
        FasePlan {
            mode,
            accumulation,
            backward_phases: Vec::new(),
            recipe: UpdateRecipe {
                optimizer: cfg.optimizer,
                accum_scale: 1.0 / (accumulation as f64),
                one_minus_beta1: 1.0 - cfg.beta1,
                one_minus_beta2: 1.0 - cfg.beta2,
                lr: cfg.lr,
                eps: cfg.eps,
                weight_decay: cfg.weight_decay,
                beta1: cfg.beta1,
                beta2: cfg.beta2,
            },
            two_phase_clip: false,
            rationale,
            per_layer_modes: None,
            override_diagnostics: Vec::new(),
        }
    }

    pub fn plan_with_overrides(cfg: &FaseConfig, _fused: &[bool]) -> FasePlan {
        plan(cfg)
    }
}

#[cfg(not(feature = "experimental-fase"))]
pub mod stmt_fase {
    use cranelift_codegen::ir::Value;
    use cranelift_frontend::FunctionBuilder;

    pub(crate) struct FusedAdamwScalars {
        pub(crate) wd: f64,
        pub(crate) beta1: f64,
        pub(crate) one_minus_beta1: f64,
        pub(crate) beta2: f64,
        pub(crate) one_minus_beta2: f64,
        pub(crate) eps: f64,
    }

    impl crate::compiler::Compiler<'_> {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn fase_emit_final_step(
            &mut self,
            _builder: &mut FunctionBuilder,
            _theta_ptr: Value,
            _m_ptr: Value,
            _m_partial_ptr: Value,
            _v_ptr: Value,
            _recipe: &crate::fase::UpdateRecipe,
            _lr_runtime: Value,
            _bc_params: Option<(Value, Value)>,
            _wrap_precision: bool,
            _wrap_offload: bool,
            _sr_step: Option<Value>,
        ) -> Result<(), crate::error::CodegenError> {
            Err(crate::error::CodegenError::new(
                "FASE deferred optimizer emission requires `--features experimental-fase`",
            ))
        }

        pub(crate) fn emit_fase_mode_branch(
            &mut self,
            _builder: &mut FunctionBuilder,
            _mode_table_base: Value,
            _gai: Value,
            _deferred_block: cranelift_codegen::ir::Block,
            _fullbuffer_block: cranelift_codegen::ir::Block,
        ) {}

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn emit_deferred_step_with_groups(
            &mut self,
            _builder: &mut FunctionBuilder,
            _groups: Option<(Value, bool)>,
            _idx: Value,
            _theta: Value,
            _m: Value,
            _m_partial: Value,
            _v: Value,
            _recipe: &crate::fase::UpdateRecipe,
            _lr_runtime: Value,
            _bc: (Value, Value),
            _wrap_precision: bool,
            _sr_step: Option<Value>,
        ) -> Result<Option<cranelift_codegen::ir::Block>, crate::error::CodegenError> {
            Err(crate::error::CodegenError::new(
                "FASE deferred optimizer emission requires `--features experimental-fase`",
            ))
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn emit_unified_optim_step_dispatch(
            &mut self,
            _builder: &mut FunctionBuilder,
            _state: &mut crate::context::FuncState,
            _mode_table_base: Value,
            _num_params_val: Value,
            _param_list: Value,
            _state_list_1: Value,
            _state_list_2: Value,
            _num_state_buffers: usize,
            _accum_list: Option<Value>,
            _opt_grads: Value,
            _fase_hook_active: bool,
            _step_count_var: cranelift_frontend::Variable,
            _fase_plan: &crate::fase::FasePlan,
            _optimizer_name: &str,
            _opt_fn: &str,
            _lr: Value,
            _momentum_const: Value,
            _dampening_const: Value,
            _weight_decay_const: Value,
            _nesterov_const: Value,
            _beta1_const: Value,
            _beta2_const: Value,
            _eps_const: Value,
            _grad_accumulation_steps: i64,
            _grad_clip_threshold: f64,
            _cpdt_precision_dtypes: Option<(Value, Value)>,
            _wd_groups: Option<(Value, bool)>,
        ) -> Result<(), crate::error::CodegenError> {
            Err(crate::error::CodegenError::new(
                "FASE unified optimizer dispatch requires `--features experimental-fase`",
            ))
        }
    }
}
