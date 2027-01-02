use nsl_ast::decl::Decorator;
use nsl_ast::expr::ExprKind;
use nsl_ast::{AstArena, Symbol};

use nsl_errors::Diagnostic;

/// CPDT Part III v2.10 fix F2 (LOW adversarial review) — semantic-layer
/// shape validation for `@moe(weight_prefix="…")`.
///
/// Mirrors `crate::moe::validate_weight_prefix` in `nsl-codegen`. Cannot
/// share the function because `nsl-semantic` does not depend on
/// `nsl-codegen`; duplication is by policy (matches v2.4's activation
/// precedent where the semantic allow-list duplicates codegen's
/// INVALID-VALUE-FATAL parse). Returns Some(error message) on a
/// malformed prefix, None on accept. Caller has already confirmed the
/// string is non-empty.
fn validate_weight_prefix_shape(s: &str) -> Option<String> {
    if s.starts_with('.') {
        return Some(format!(
            "@moe: weight_prefix cannot start with '.' (got \"{s}\"). \
             Resolution would compose to `..router.weight`. Drop the leading dot."
        ));
    }
    if s.ends_with('.') {
        return Some(format!(
            "@moe: weight_prefix cannot end with '.' (got \"{s}\"). \
             Resolution would compose to `{s}.router.weight` (empty segment between \
             the prefix tail and `router`). Drop the trailing dot."
        ));
    }
    if s.contains("..") {
        return Some(format!(
            "@moe: weight_prefix cannot contain consecutive dots '..' (got \"{s}\"). \
             Each dot must separate non-empty path segments."
        ));
    }
    if let Some(ws) = s.chars().find(|c| c.is_ascii_whitespace()) {
        return Some(format!(
            "@moe: weight_prefix cannot contain whitespace (found {ws:?} in \"{s}\"). \
             Safetensors keys never contain whitespace."
        ));
    }
    None
}

/// Validate @moe decorator arguments.
/// Returns (num_experts, top_k, capacity_factor, aux_loss_coeff) or None on error.
pub fn validate_moe_decorator(
    arena: &AstArena,
    deco: &Decorator,
    resolve_sym: &dyn Fn(Symbol) -> String,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<(usize, usize, f64, f64)> {
    let mut num_experts: Option<usize> = None;
    let mut top_k: usize = 2;
    let mut capacity_factor: f64 = 1.25;
    // No auxiliary loss is applied (see the `aux_loss_coeff` arm), so the
    // coefficient a decorator carries is 0.
    let mut aux_loss_coeff: f64 = 0.0;

    if let Some(args) = deco.args {
        for arg in arena.args(args) {
            if let Some(name_sym) = arg.name {
                let aname = resolve_sym(name_sym);
                match aname.as_str() {
                    "num_experts" => {
                        if let ExprKind::IntLiteral(n) = *arena.expr_kind(arg.value) {
                            if n <= 0 {
                                diagnostics.push(
                                    Diagnostic::error(
                                        "@moe: num_experts must be a positive integer".to_string(),
                                    )
                                    .with_label(arg.span, "must be > 0"),
                                );
                            } else {
                                num_experts = Some(n as usize);
                            }
                        } else {
                            diagnostics.push(
                                Diagnostic::error(
                                    "@moe: num_experts must be an integer literal".to_string(),
                                )
                                .with_label(arg.span, "expected integer"),
                            );
                        }
                    }
                    "top_k" => {
                        if let ExprKind::IntLiteral(n) = *arena.expr_kind(arg.value) {
                            if n != 1 && n != 2 {
                                diagnostics.push(
                                    Diagnostic::error(
                                        "@moe: top_k must be 1 or 2".to_string(),
                                    )
                                    .with_label(arg.span, "must be 1 or 2"),
                                );
                            } else {
                                top_k = n as usize;
                            }
                        }
                    }
                    "capacity_factor" => {
                        if let ExprKind::FloatLiteral(f) = *arena.expr_kind(arg.value) {
                            if f < 1.0 {
                                diagnostics.push(
                                    Diagnostic::error(
                                        "@moe: capacity_factor must be >= 1.0".to_string(),
                                    )
                                    .with_label(arg.span, "must be >= 1.0"),
                                );
                            } else {
                                capacity_factor = f;
                            }
                        }
                    }
                    // A load-balancing loss needs a trainable router, and
                    // MoE here is inference-only: `moe_dispatch` has no
                    // backward rule and no call to the auxiliary-loss
                    // routine is emitted. A coefficient used to be accepted
                    // and ignored, which reads as "balanced by 0.01" to
                    // anyone looking at the decorator. An explicit 0.0 asks
                    // for what happens and is accepted.
                    "aux_loss_coeff" => match *arena.expr_kind(arg.value) {
                        ExprKind::FloatLiteral(f) if f == 0.0 => aux_loss_coeff = 0.0,
                        ExprKind::IntLiteral(0) => aux_loss_coeff = 0.0,
                        _ => diagnostics.push(
                            Diagnostic::error(
                                "@moe: aux_loss_coeff is not supported: no auxiliary \
                                 load-balancing loss is applied, because MoE dispatch has no \
                                 backward rule and the router cannot be trained. Remove the \
                                 argument (or pass 0.0)"
                                    .to_string(),
                            )
                            .with_label(arg.span, "accepted before, but never applied"),
                        ),
                    },
                    // CPDT Part III v2.5 (closes a v2.4 surface gap):
                    // `activation` selects the per-expert nonlinearity
                    // for the v3 paper-faithful MoE FFN, AND drives the
                    // v4 SwiGLU activation-mismatch refusal. Accepted
                    // values match `MoeActivation::from_str` in the
                    // codegen side (canonical names + lowercase aliases).
                    // INVALID-VALUE-FATAL: unknown strings are rejected
                    // at semantic time, not silently defaulted, matching
                    // the v2.4 convention. The set is intentionally
                    // duplicated here (not factored into a shared crate)
                    // because nsl-semantic does not depend on nsl-codegen.
                    "activation" => {
                        if let ExprKind::StringLiteral(sid) = *arena.expr_kind(arg.value) {
                            let s = arena.str(sid);
                            let kind = s.to_ascii_lowercase();
                            let allowed = matches!(
                                kind.as_str(),
                                "identity" | "none" | "silu" | "swish" | "gelu" | "relu"
                            );
                            if !allowed {
                                diagnostics.push(
                                    Diagnostic::error(format!(
                                        "@moe: unknown activation kind '{s}' — \
                                         allowed: identity, none, silu, swish, gelu, relu"
                                    ))
                                    .with_label(arg.span, "unknown activation"),
                                );
                            }
                        } else {
                            diagnostics.push(
                                Diagnostic::error(
                                    "@moe: activation must be a string literal".to_string(),
                                )
                                .with_label(arg.span, "expected string literal"),
                            );
                        }
                    }
                    // CPDT Part III v2.7 — explicit WeightMap-key
                    // prefix override for the v3/v4 lowering. Required
                    // when the user's safetensors key segments contain
                    // `.` (e.g., HF Mixtral `model.layers.0.
                    // block_sparse_moe`) because NSL field names cannot.
                    // Empty-string is REJECTED at the codegen layer's
                    // extract_moe_decorator path; we only validate the
                    // STRING-LITERAL-NESS here (the codegen layer does
                    // the empty-string check so the error message can
                    // reference the v2.7 use case).
                    //
                    // CPDT Part III v2.10 fix F2 (LOW adversarial review):
                    // mirror the codegen-layer `validate_weight_prefix`
                    // shape checks (leading dot, trailing dot, consecutive
                    // dots, whitespace) here too. nsl-semantic does NOT
                    // depend on nsl-codegen, so the four checks are
                    // duplicated by policy — mirrors v2.4's activation
                    // precedent (semantic allow-list duplicates codegen's
                    // INVALID-VALUE-FATAL parse). LSP / `nsl check` /
                    // pre-commit IDE hooks that run semantic without
                    // codegen will surface the diagnostic at the source
                    // line of the typo.
                    "weight_prefix" => {
                        if let ExprKind::StringLiteral(sid) = *arena.expr_kind(arg.value) {
                            let s = arena.str(sid);
                            if !s.is_empty()
                                && let Some(msg) = validate_weight_prefix_shape(s)
                            {
                                diagnostics.push(
                                    Diagnostic::error(msg)
                                        .with_label(arg.span, "malformed weight_prefix"),
                                );
                            }
                            // Empty-string itself stays codegen-rejected
                            // (the v2.7 ordering convention).
                        } else {
                            diagnostics.push(
                                Diagnostic::error(
                                    "@moe: weight_prefix must be a string literal".to_string(),
                                )
                                .with_label(arg.span, "expected string literal"),
                            );
                        }
                    }
                    _ => {
                        diagnostics.push(
                            Diagnostic::error(format!("@moe: unknown argument '{}'", aname))
                                .with_label(arg.span, "unknown argument"),
                        );
                    }
                }
            }
        }
    }

    if num_experts.is_none() {
        diagnostics.push(
            Diagnostic::error("@moe: num_experts is required".to_string())
                .with_label(deco.span, "missing num_experts"),
        );
        return None;
    }

    Some((num_experts.unwrap(), top_k, capacity_factor, aux_loss_coeff))
}

#[cfg(test)]
mod tests {
    use super::validate_weight_prefix_shape;

    fn moe_diagnostics(decorator: &str) -> Vec<String> {
        let src = format!(
            "model MoEModel:\n    {decorator}\n    experts: int = 2\n\n    \
             fn forward(self, x: Tensor) -> Tensor:\n        return x\n"
        );
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize(&src, nsl_errors::FileId(0), &mut interner);
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        assert!(parsed.diagnostics.is_empty(), "fixture must parse: {:?}", parsed.diagnostics);
        crate::analyze(&parsed.module, &mut interner)
            .diagnostics
            .iter()
            .map(|d| format!("{d:?}"))
            .collect()
    }

    /// `@moe(aux_loss_coeff=…)` used to be accepted and to change nothing.
    #[test]
    fn a_nonzero_aux_loss_coeff_is_refused() {
        let diags = moe_diagnostics("@moe(num_experts=2, top_k=1, aux_loss_coeff=0.05)");
        assert!(
            diags.iter().any(|d| d.contains("aux_loss_coeff is not supported")),
            "expected a refusal naming aux_loss_coeff, got: {diags:?}"
        );
    }

    #[test]
    fn a_zero_or_absent_aux_loss_coeff_is_accepted() {
        for deco in [
            "@moe(num_experts=2, top_k=1)",
            "@moe(num_experts=2, top_k=1, aux_loss_coeff=0.0)",
        ] {
            let diags = moe_diagnostics(deco);
            assert!(
                !diags.iter().any(|d| d.contains("aux_loss_coeff")),
                "`{deco}` must not be refused, got: {diags:?}"
            );
        }
    }

    // CPDT Part III v2.10 fix F2 (LOW adversarial review). Pin the
    // semantic-layer duplicate of the codegen `validate_weight_prefix`
    // so a future refactor that drops one of the four checks (leading
    // dot, trailing dot, consecutive dots, whitespace) is caught here
    // even if the codegen-layer test still passes.

    #[test]
    fn semantic_validate_weight_prefix_accepts_canonical_hf_form() {
        assert!(validate_weight_prefix_shape("model.layers.0.block_sparse_moe").is_none());
        assert!(validate_weight_prefix_shape("transformer.h.3.ffn").is_none());
        assert!(validate_weight_prefix_shape("bare_name").is_none());
    }

    #[test]
    fn semantic_validate_weight_prefix_rejects_leading_dot() {
        let err = validate_weight_prefix_shape(".hf.layer").unwrap();
        assert!(err.contains("cannot start with '.'"), "msg was: {err}");
        assert!(err.contains(".hf.layer"), "msg must echo prefix");
    }

    #[test]
    fn semantic_validate_weight_prefix_rejects_trailing_dot() {
        let err = validate_weight_prefix_shape("hf.layer.").unwrap();
        assert!(err.contains("cannot end with '.'"), "msg was: {err}");
        assert!(err.contains("hf.layer."), "msg must echo prefix");
    }

    #[test]
    fn semantic_validate_weight_prefix_rejects_consecutive_dots() {
        let err = validate_weight_prefix_shape("model..layers").unwrap();
        assert!(err.contains("consecutive dots"), "msg was: {err}");
        assert!(err.contains("model..layers"), "msg must echo prefix");
    }

    #[test]
    fn semantic_validate_weight_prefix_rejects_whitespace() {
        let err = validate_weight_prefix_shape("model. layers").unwrap();
        assert!(err.contains("whitespace"), "msg was: {err}");
        assert!(err.contains("model. layers"), "msg must echo prefix");
    }
}
