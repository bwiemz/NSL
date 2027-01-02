//! Semantic validation for CFTP training-pipeline optimisations.
//!
//! Two feature surfaces:
//!
//!   * `@fase(...)` — optional decorator on the `train` block that lets the
//!     user pin a specific FASE mode (`auto` / `deferred` / `full_buffer`
//!     / `off`) and explicitly toggle the AdamW v_t approximation.
//!   * `@pca(...)` — optional decorator on the `dataset` or `train` block
//!     that forces a specific PCA strategy (`auto` / `segment_id` /
//!     `per_document` / `off`).
//!
//! When no decorator is present, the compiler applies FASE/PCA
//! automatically based on the other configuration (grad_accumulation,
//! packing, etc.) — this mirrors the design intent in Section 7 of the
//! CFTP paper.

use nsl_ast::decl::Decorator;
use nsl_ast::expr::ExprKind;
use nsl_ast::{AstArena, Span, Symbol};
use nsl_errors::Diagnostic;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaseMode {
    Auto,
    Deferred,
    FullBuffer,
    Off,
}

impl FaseMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(FaseMode::Auto),
            "deferred" => Some(FaseMode::Deferred),
            "full_buffer" | "full" => Some(FaseMode::FullBuffer),
            "off" | "disable" | "disabled" => Some(FaseMode::Off),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FaseConfig {
    pub mode: FaseMode,
    pub allow_v_approx: bool,
    pub span: Span,
}

pub fn validate_fase_decorator(
    arena: &AstArena,
    deco: &Decorator,
    resolve_sym: &dyn Fn(Symbol) -> String,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<FaseConfig> {
    let mut mode = FaseMode::Auto;
    let mut allow_v_approx = true;

    if let Some(args) = deco.args {
        for arg in arena.args(args) {
            let Some(name_sym) = arg.name else {
                diagnostics.push(
                    Diagnostic::error("@fase: positional arguments are not allowed".to_string())
                        .with_label(arg.span, "expected `key = value`"),
                );
                continue;
            };
            let aname = resolve_sym(name_sym);
            match aname.as_str() {
                "mode" => {
                    let parsed = match *arena.expr_kind(arg.value) {
                        ExprKind::Ident(sym) => FaseMode::parse(&resolve_sym(sym)),
                        ExprKind::StringLiteral(s) => FaseMode::parse(arena.str(s)),
                        _ => None,
                    };
                    match parsed {
                        Some(m) => mode = m,
                        None => diagnostics.push(
                            Diagnostic::error(
                                "@fase: mode must be auto, deferred, full_buffer, or off"
                                    .to_string(),
                            )
                            .with_label(arg.span, "invalid mode"),
                        ),
                    }
                }
                "allow_v_approx" | "v_approx" => match *arena.expr_kind(arg.value) {
                    ExprKind::BoolLiteral(b) => allow_v_approx = b,
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@fase: allow_v_approx must be a bool literal".to_string(),
                        )
                        .with_label(arg.span, "expected bool"),
                    ),
                },
                _ => diagnostics.push(
                    Diagnostic::error(format!("@fase: unknown argument '{aname}'"))
                        .with_label(arg.span, "unknown argument"),
                ),
            }
        }
    }

    Some(FaseConfig {
        mode,
        allow_v_approx,
        span: deco.span,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcaStrategy {
    Auto,
    SegmentId,
    PerDocument,
    Off,
}

impl PcaStrategy {
    pub fn as_str(self) -> &'static str {
        match self {
            PcaStrategy::Auto => "auto",
            PcaStrategy::SegmentId => "segment_id",
            PcaStrategy::PerDocument => "per_document",
            PcaStrategy::Off => "off",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(PcaStrategy::Auto),
            "segment_id" | "segment" => Some(PcaStrategy::SegmentId),
            "per_document" | "per_doc" | "perdoc" => Some(PcaStrategy::PerDocument),
            "off" | "disable" | "disabled" => Some(PcaStrategy::Off),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PcaConfig {
    pub strategy: PcaStrategy,
    pub span: Span,
}

/// `@pca(strategy = per_document)`: accepted until 2026-11, and unable to
/// run. Admission built a per-document kernel, every attention call site
/// then passed it a document count of 0, the launcher refused that and
/// returned an error code, and the program trapped.
pub const PCA_PER_DOCUMENT_UNSUPPORTED: &str =
    "@pca(strategy = per_document) is not supported: the per-document attention \
     kernels exist, but no attention call site passes them a document count, so \
     every launch is refused at run time. Remove the decorator; packed attention \
     uses the segment-id path";

/// `@pca(strategy = off)`: accepted until 2026-11, and read by nothing, so
/// it did not turn packing off.
pub const PCA_OFF_UNSUPPORTED: &str =
    "@pca(strategy = off) is not supported: nothing reads it, so it would not \
     turn packing off. Packing is decided by the data: drop `packing = true` \
     from the dataset block or the DataLoader instead";

/// Parse + validate the `@pca(strategy=...)` decorator on a train block.
///
/// `auto` and `segment_id` both name what happens anyway (the segment-id
/// path). `per_document` and `off` are refused; see the two messages above.
///
/// # Wiring
///
/// The returned `PcaConfig` is collected by the caller in
/// `checker/stmt.rs` onto `self.pca_configs` (mirroring how `@wrga` pushes
/// onto `self.wrga_configs`) and plumbed through the CLI
/// (`pipeline.rs` → `CompileOptions::pca_user_strategies`) to codegen.
pub fn validate_pca_decorator(
    arena: &AstArena,
    deco: &Decorator,
    resolve_sym: &dyn Fn(Symbol) -> String,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<PcaConfig> {
    let mut strategy = PcaStrategy::Auto;
    if let Some(args) = deco.args {
        for arg in arena.args(args) {
            let Some(name_sym) = arg.name else {
                diagnostics.push(
                    Diagnostic::error("@pca: positional arguments are not allowed".to_string())
                        .with_label(arg.span, "expected `key = value`"),
                );
                continue;
            };
            let aname = resolve_sym(name_sym);
            match aname.as_str() {
                "strategy" | "mode" => {
                    let parsed = match *arena.expr_kind(arg.value) {
                        ExprKind::Ident(sym) => PcaStrategy::parse(&resolve_sym(sym)),
                        ExprKind::StringLiteral(s) => PcaStrategy::parse(arena.str(s)),
                        _ => None,
                    };
                    match parsed {
                        // Recognised, and refused: nothing can honour them.
                        // The strategy stays `Auto`, so the refused request
                        // never travels on to code generation.
                        Some(PcaStrategy::PerDocument) => diagnostics.push(
                            Diagnostic::error(PCA_PER_DOCUMENT_UNSUPPORTED.to_string())
                                .with_label(arg.span, "not supported"),
                        ),
                        Some(PcaStrategy::Off) => diagnostics.push(
                            Diagnostic::error(PCA_OFF_UNSUPPORTED.to_string())
                                .with_label(arg.span, "not supported"),
                        ),
                        Some(s) => strategy = s,
                        None => diagnostics.push(
                            Diagnostic::error(
                                "@pca: strategy must be auto or segment_id".to_string(),
                            )
                            .with_label(arg.span, "invalid strategy"),
                        ),
                    }
                }
                _ => diagnostics.push(
                    Diagnostic::error(format!("@pca: unknown argument '{aname}'"))
                        .with_label(arg.span, "unknown argument"),
                ),
            }
        }
    }
    Some(PcaConfig {
        strategy,
        span: deco.span,
    })
}

// ---------------------------------------------------------------------------
// G3: @fused_lm_ce decorator
// ---------------------------------------------------------------------------

/// CFTP §4.4 G3 v4-2: dtype hint extracted from `@fused_lm_ce(dtype="...")`.
///
/// Forwarded as a sentinel through the codegen + runtime FFI:
/// * `F32` → `dtype_tag = 0` (pre-v3-2 byte-identical behavior)
/// * `F16` → `dtype_tag = 1` (Sprint v3-2 emitters)
/// * `Bf16` → `dtype_tag = 2` (Sprint v4-1 emitters)
///
/// Lives in nsl-semantic alongside [`FusedCeConfig`]; the codegen-side
/// mirror is `nsl_codegen::FusedCeDtypeHint` so nsl-codegen does NOT
/// depend on nsl-semantic types directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedCeDtypeHint {
    F32,
    F16,
    Bf16,
}

/// Configuration extracted from a `@fused_lm_ce(...)` decorator on a `train`
/// block.  Parsed by [`validate_fused_ce_decorator`].
///
/// v1 is OPT-IN ONLY.  No automatic substitution of `cross_entropy` happens
/// unless this config is present with `enabled = true`.
#[derive(Debug, Clone)]
pub struct FusedCeConfig {
    /// Whether the fused kernel is enabled for this train block.
    pub enabled: bool,
    /// Vocabulary tile size passed through to `FusedLinearCEConfig::vocab_tile`.
    /// `None` → use the codegen default (1024).
    pub vocab_tile: Option<u32>,
    /// CFTP §4.4 G3 (Sprint 4): vocabulary size baked into the synthesised
    /// PTX.  Required when `enabled = true` for the fused kernel to actually
    /// fire — codegen falls back to the composite cross_entropy path when
    /// `vocab_size` is `None`.  Range: (0, 262144].
    pub vocab_size: Option<u32>,
    /// CFTP §4.4 G3 (Sprint 4): hidden dimension baked into the synthesised
    /// PTX.  Required when `enabled = true`.  Must be divisible by 32.
    pub hidden_size: Option<u32>,
    /// CFTP §4.4 G3 (Sprint 4): batch dimension used to size per-row
    /// output buffers (`loss_out`, `lse_out`).  Required when `enabled = true`.
    pub batch_size: Option<u32>,
    /// CFTP §4.4 G3 (Sprint 4): sequence length used to size per-row
    /// output buffers.  Required when `enabled = true`.
    pub seq_len: Option<u32>,
    /// CFTP §4.4 G3 v4-2: dtype hint from `@fused_lm_ce(dtype = "...")`.
    /// `None` → codegen defaults to F32 (preserves pre-v4-2 behavior).
    /// Accepted string values (case-sensitive): `"f32"`, `"fp32"`,
    /// `"f16"`, `"fp16"`, `"bf16"`.
    pub dtype: Option<FusedCeDtypeHint>,
    /// Source span of the decorator (for diagnostics).
    pub span: Span,
    /// CFTP v10 (item 3): AST NodeId of the enclosing `train` block Stmt.
    /// Codegen uses this to dispatch the correct config for each train block
    /// when multiple `@fused_lm_ce` decorators appear in the same compilation
    /// unit.  Set by the checker at the push site after
    /// [`validate_fused_ce_decorator`] returns; the validator itself writes
    /// [`nsl_ast::NodeId::dummy`] here.
    pub train_block_stmt_id: nsl_ast::NodeId,
}

/// Parse and validate a `@fused_lm_ce(enabled = true, vocab_tile = 1024)`
/// decorator.
///
/// Mirrors the shape of [`validate_fase_decorator`] / [`validate_pca_decorator`].
pub fn validate_fused_ce_decorator(
    arena: &AstArena,
    deco: &Decorator,
    resolve_sym: &dyn Fn(Symbol) -> String,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<FusedCeConfig> {
    let mut enabled = false;
    let mut vocab_tile: Option<u32> = None;
    let mut vocab_size: Option<u32> = None;
    let mut hidden_size: Option<u32> = None;
    let mut batch_size: Option<u32> = None;
    let mut seq_len: Option<u32> = None;
    let mut dtype: Option<FusedCeDtypeHint> = None;

    if let Some(args) = deco.args {
        for arg in arena.args(args) {
            let Some(name_sym) = arg.name else {
                diagnostics.push(
                    Diagnostic::error(
                        "@fused_lm_ce: positional arguments are not allowed".to_string(),
                    )
                    .with_label(arg.span, "expected `key = value`"),
                );
                continue;
            };
            let aname = resolve_sym(name_sym);
            match aname.as_str() {
                "enabled" => match *arena.expr_kind(arg.value) {
                    ExprKind::BoolLiteral(b) => enabled = b,
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@fused_lm_ce: `enabled` must be a bool literal".to_string(),
                        )
                        .with_label(arg.span, "expected bool"),
                    ),
                },
                "vocab_tile" => match *arena.expr_kind(arg.value) {
                    ExprKind::IntLiteral(n) => {
                        if n > 0 && n <= 8192 && (n % 128 == 0) {
                            vocab_tile = Some(n as u32);
                        } else if n > 0 && n <= 8192 {
                            // Same invariant as FusedLinearCEConfig::validate:
                            // the v1 kernel's inner fill is 128-thread-wide;
                            // a non-128-aligned tile leaves the tail
                            // uninitialised in smem and silently corrupts the
                            // online-softmax reduction (see fused_linear_ce.rs).
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "@fused_lm_ce: vocab_tile {n} must be a multiple of 128 \
                                     (the v1 inner fill is 128-thread-wide; non-128-aligned \
                                     tiles silently corrupt the online-softmax reduction)"
                                ))
                                .with_label(arg.span, "must be a multiple of 128"),
                            );
                        } else {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "@fused_lm_ce: vocab_tile {n} out of range [1, 8192]"
                                ))
                                .with_label(arg.span, "invalid vocab_tile"),
                            );
                        }
                    }
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@fused_lm_ce: `vocab_tile` must be an integer literal".to_string(),
                        )
                        .with_label(arg.span, "expected integer"),
                    ),
                },
                "vocab_size" => match *arena.expr_kind(arg.value) {
                    ExprKind::IntLiteral(n) => {
                        if n > 0 && n <= 262_144 {
                            vocab_size = Some(n as u32);
                        } else {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "@fused_lm_ce: vocab_size {n} out of range (0, 262144]"
                                ))
                                .with_label(arg.span, "invalid vocab_size"),
                            );
                        }
                    }
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@fused_lm_ce: `vocab_size` must be an integer literal".to_string(),
                        )
                        .with_label(arg.span, "expected integer"),
                    ),
                },
                "hidden_size" => match *arena.expr_kind(arg.value) {
                    ExprKind::IntLiteral(n) => {
                        if n > 0 && n <= 65536 && (n % 32 == 0) {
                            hidden_size = Some(n as u32);
                        } else if n > 0 && n <= 65536 {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "@fused_lm_ce: hidden_size {n} must be divisible by 32"
                                ))
                                .with_label(arg.span, "must be divisible by 32"),
                            );
                        } else {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "@fused_lm_ce: hidden_size {n} out of range (0, 65536]"
                                ))
                                .with_label(arg.span, "invalid hidden_size"),
                            );
                        }
                    }
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@fused_lm_ce: `hidden_size` must be an integer literal".to_string(),
                        )
                        .with_label(arg.span, "expected integer"),
                    ),
                },
                "batch_size" => match *arena.expr_kind(arg.value) {
                    ExprKind::IntLiteral(n) => {
                        if n > 0 && n <= 65536 {
                            batch_size = Some(n as u32);
                        } else {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "@fused_lm_ce: batch_size {n} out of range (0, 65536]"
                                ))
                                .with_label(arg.span, "invalid batch_size"),
                            );
                        }
                    }
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@fused_lm_ce: `batch_size` must be an integer literal".to_string(),
                        )
                        .with_label(arg.span, "expected integer"),
                    ),
                },
                "dtype" => match *arena.expr_kind(arg.value) {
                    ExprKind::StringLiteral(sid) => match arena.str(sid) {
                        "f32" | "fp32" => dtype = Some(FusedCeDtypeHint::F32),
                        "f16" | "fp16" => dtype = Some(FusedCeDtypeHint::F16),
                        "bf16" => dtype = Some(FusedCeDtypeHint::Bf16),
                        other => diagnostics.push(
                            Diagnostic::error(format!(
                                "@fused_lm_ce: dtype '{other}' not recognised; \
                                 accepted: \"f32\", \"fp32\", \"f16\", \"fp16\", \"bf16\""
                            ))
                            .with_label(arg.span, "invalid dtype string"),
                        ),
                    },
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@fused_lm_ce: `dtype` must be a string literal".to_string(),
                        )
                        .with_label(arg.span, "expected string literal"),
                    ),
                },
                "seq_len" => match *arena.expr_kind(arg.value) {
                    ExprKind::IntLiteral(n) => {
                        if n > 0 && n <= 65536 {
                            seq_len = Some(n as u32);
                        } else {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "@fused_lm_ce: seq_len {n} out of range (0, 65536]"
                                ))
                                .with_label(arg.span, "invalid seq_len"),
                            );
                        }
                    }
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@fused_lm_ce: `seq_len` must be an integer literal".to_string(),
                        )
                        .with_label(arg.span, "expected integer"),
                    ),
                },
                _ => diagnostics.push(
                    Diagnostic::error(format!("@fused_lm_ce: unknown argument '{aname}'"))
                        .with_label(arg.span, "unknown argument"),
                ),
            }
        }
    }

    Some(FusedCeConfig {
        enabled,
        vocab_tile,
        vocab_size,
        hidden_size,
        batch_size,
        seq_len,
        dtype,
        span: deco.span,
        // CFTP v10 (item 3): the validator has no view of the enclosing
        // train-block Stmt; the caller (`checker/stmt.rs`) overwrites this
        // with the real Stmt id after we return.  See the push site.
        train_block_stmt_id: nsl_ast::NodeId::dummy(),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fase_mode_names() {
        for (text, want) in [
            ("auto", FaseMode::Auto),
            ("deferred", FaseMode::Deferred),
            ("full_buffer", FaseMode::FullBuffer),
            ("off", FaseMode::Off),
        ] {
            assert_eq!(FaseMode::parse(text), Some(want));
        }
        assert_eq!(FaseMode::parse("nonsense"), None);
    }

    #[test]
    fn pca_strategy_roundtrip() {
        for s in [
            PcaStrategy::Auto,
            PcaStrategy::SegmentId,
            PcaStrategy::PerDocument,
            PcaStrategy::Off,
        ] {
            assert_eq!(PcaStrategy::parse(s.as_str()), Some(s));
        }
        assert_eq!(PcaStrategy::parse("nonsense"), None);
    }
}
