//! Semantic validation for the `@cep_prune` and `@cep_search` decorators.
//!
//! `@cep_prune(target, sparsity, constraints={...}, granularity, preserve=[...])`
//!     — attach to a `let model = ...` binding to request compilation-
//!     verified pruning.
//!
//! `@cep_search(target, constraints={...}, objective)` — attach to a
//!     model block with `@search(name, [values])` annotations inside.

use nsl_ast::decl::Decorator;
use nsl_ast::expr::ExprKind;
use nsl_ast::{AstArena, Span, Symbol};
use nsl_errors::Diagnostic;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Granularity {
    Head,
    Ffn,
    HeadAndFfn,
}

impl Granularity {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "head" | "heads" => Some(Granularity::Head),
            "ffn" => Some(Granularity::Ffn),
            "head+ffn" | "both" => Some(Granularity::HeadAndFfn),
            _ => None,
        }
    }
}

/// Structured optimization constraints parsed from `constraints={...}`.
/// A `None` field means "unconstrained"; the codegen bridge (added in a later
/// task) will map it to the permissive default (`u64::MAX` / `f64::INFINITY`).
#[derive(Debug, Clone, Default)]
pub struct CepConstraints {
    pub peak_memory_bytes: Option<u64>,
    pub latency_us: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct CepPruneConfig {
    pub target: Option<Symbol>,
    pub sparsity: f64,
    pub granularity: Granularity,
    pub preserve: Vec<String>,
    pub constraints: CepConstraints,
    pub span: Span,
}

/// Pattern check only; out-of-range layer indices are caught at build time by
/// `parse_preserve_layers` in the bridge (the semantic pass does not know `n_layers`).
///
/// Returns `true` if the pattern is structurally valid (bare non-negative integer,
/// "blocks.<n>", or "blocks.<n>.<suffix>"), `false` if it should be rejected.
fn is_valid_preserve_pattern(p: &str) -> bool {
    // Bare non-negative integer.
    if p.parse::<u32>().is_ok() {
        return true;
    }
    // "blocks.<N>" or "blocks.<N>.<suffix>"
    if let Some(rest) = p.strip_prefix("blocks.") {
        let head = rest.split('.').next().unwrap_or("");
        // "blocks.*" or "blocks.*.X" — wildcard spanning layers: reject.
        if head == "*" || head.is_empty() {
            return false;
        }
        if head.parse::<u32>().is_ok() {
            return true;
        }
    }
    false
}

fn parse_cep_constraints(
    arena: &AstArena,
    arg: &nsl_ast::expr::Arg,
    deco_label: &str,
    resolve_sym: &dyn Fn(Symbol) -> String,
    diagnostics: &mut Vec<Diagnostic>,
) -> CepConstraints {
    let mut constraints = CepConstraints::default();
    match *arena.expr_kind(arg.value) {
        ExprKind::DictLiteral(pairs) => {
            for &(k, v) in arena.pair_exprs(pairs) {
                let key = match *arena.expr_kind(k) {
                    ExprKind::Ident(sym) => resolve_sym(sym),
                    ExprKind::StringLiteral(s) => arena.str(s).to_owned(),
                    _ => continue,
                };
                match key.as_str() {
                    "peak_memory_bytes" => match *arena.expr_kind(v) {
                        ExprKind::IntLiteral(n) if n >= 0 => {
                            constraints.peak_memory_bytes = Some(n as u64)
                        }
                        _ => diagnostics.push(
                            Diagnostic::error(format!(
                                "{deco_label}: peak_memory_bytes must be a non-negative integer (bytes)"
                            ))
                            .with_label(arena.expr_span(v), "expected integer bytes"),
                        ),
                    },
                    "latency_us" => match *arena.expr_kind(v) {
                        ExprKind::FloatLiteral(f) => constraints.latency_us = Some(f),
                        ExprKind::IntLiteral(n) => constraints.latency_us = Some(n as f64),
                        _ => diagnostics.push(
                            Diagnostic::error(format!(
                                "{deco_label}: latency_us must be a number (microseconds)"
                            ))
                            .with_label(arena.expr_span(v), "expected number"),
                        ),
                    },
                    other => diagnostics.push(
                        Diagnostic::error(format!(
                            "{deco_label}: unknown constraint '{other}' (expected peak_memory_bytes or latency_us)"
                        ))
                        .with_label(arena.expr_span(k), "unknown constraint"),
                    ),
                }
            }
        }
        _ => diagnostics.push(
            Diagnostic::error(format!(
                "{deco_label}: constraints must be a dict, e.g. {{peak_memory_bytes: 6000000000, latency_us: 3000.0}}"
            ))
            .with_label(arg.span, "expected dict"),
        ),
    }
    constraints
}

pub fn validate_cep_prune_decorator(
    arena: &AstArena,
    deco: &Decorator,
    resolve_sym: &dyn Fn(Symbol) -> String,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<CepPruneConfig> {
    let mut target: Option<Symbol> = None;
    let mut sparsity: f64 = 0.3;
    let mut granularity = Granularity::HeadAndFfn;
    let mut preserve: Vec<String> = Vec::new();
    let mut constraints = CepConstraints::default();

    if let Some(args) = deco.args {
        for arg in arena.args(args) {
            let Some(name_sym) = arg.name else {
                diagnostics.push(
                    Diagnostic::error(
                        "@cep_prune: positional arguments are not allowed".to_string(),
                    )
                    .with_label(arg.span, "expected `key = value`"),
                );
                continue;
            };
            let aname = resolve_sym(name_sym);
            match aname.as_str() {
                "target" => match *arena.expr_kind(arg.value) {
                    ExprKind::Ident(sym) => target = Some(sym),
                    ExprKind::StringLiteral(_) => target = Some(name_sym),
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@cep_prune: target must be an identifier (e.g. h100)".to_string(),
                        )
                        .with_label(arg.span, "expected ident"),
                    ),
                },
                "sparsity" => match *arena.expr_kind(arg.value) {
                    ExprKind::FloatLiteral(f) => {
                        if !(0.0..=1.0).contains(&f) {
                            diagnostics.push(
                                Diagnostic::error(
                                    "@cep_prune: sparsity must be in [0, 1]".to_string(),
                                )
                                .with_label(arg.span, "out of range"),
                            );
                        } else {
                            sparsity = f;
                        }
                    }
                    ExprKind::IntLiteral(n) => sparsity = n as f64,
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@cep_prune: sparsity must be a numeric literal".to_string(),
                        )
                        .with_label(arg.span, "expected number"),
                    ),
                },
                "granularity" => {
                    let s = match *arena.expr_kind(arg.value) {
                        ExprKind::Ident(sym) => Some(resolve_sym(sym)),
                        ExprKind::StringLiteral(s) => Some(arena.str(s).to_owned()),
                        _ => None,
                    };
                    match s.as_deref().and_then(Granularity::parse) {
                        Some(g) => granularity = g,
                        None => diagnostics.push(
                            Diagnostic::error(
                                "@cep_prune: granularity must be head, ffn, or head+ffn"
                                    .to_string(),
                            )
                            .with_label(arg.span, "invalid granularity"),
                        ),
                    }
                }
                "preserve" => match *arena.expr_kind(arg.value) {
                    ExprKind::ListLiteral(items) => {
                        for &item in arena.exprs(items) {
                            match *arena.expr_kind(item) {
                                ExprKind::StringLiteral(sid) => {
                                    let s = arena.str(sid);
                                    if !is_valid_preserve_pattern(s) {
                                        diagnostics.push(
                                            Diagnostic::error(format!(
                                                "@cep_prune: preserve pattern '{s}' is not recognized; \
                                                use a layer index (e.g. '7') or 'blocks.<n>' / 'blocks.<n>.*' \
                                                (e.g. 'blocks.0.*')"
                                            ))
                                            .with_label(arena.expr_span(item), "unrecognized preserve pattern"),
                                        );
                                    }
                                    preserve.push(s.to_owned());
                                }
                                _ => diagnostics.push(
                                    Diagnostic::error(
                                        "@cep_prune: preserve entries must be strings"
                                            .to_string(),
                                    )
                                    .with_label(arena.expr_span(item), "expected string"),
                                ),
                            }
                        }
                    }
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@cep_prune: preserve must be a list of glob strings".to_string(),
                        )
                        .with_label(arg.span, "expected list"),
                    ),
                },
                "constraints" => {
                    constraints = parse_cep_constraints(arena, arg, "@cep_prune", resolve_sym, diagnostics);
                }
                _ => diagnostics.push(
                    Diagnostic::error(format!("@cep_prune: unknown argument '{aname}'"))
                        .with_label(arg.span, "unknown argument"),
                ),
            }
        }
    }

    Some(CepPruneConfig {
        target,
        sparsity,
        granularity,
        preserve,
        constraints,
        span: deco.span,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NasObjective {
    ParamEfficiency,
    MinLatency,
    MinMemory,
    MinParams,
}

impl NasObjective {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "param_efficiency" | "maximize param_efficiency" | "params_per_us" => {
                Some(NasObjective::ParamEfficiency)
            }
            "min_latency" | "minimize_latency" => Some(NasObjective::MinLatency),
            "min_memory" | "minimize_memory" => Some(NasObjective::MinMemory),
            "min_params" | "minimize_params" => Some(NasObjective::MinParams),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CepSearchConfig {
    pub target: Option<Symbol>,
    pub objective: NasObjective,
    pub constraints: CepConstraints,
    pub span: Span,
}

pub fn validate_cep_search_decorator(
    arena: &AstArena,
    deco: &Decorator,
    resolve_sym: &dyn Fn(Symbol) -> String,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<CepSearchConfig> {
    let mut target: Option<Symbol> = None;
    // There is no default objective. The one the proposal recommends,
    // `param_efficiency`, is nearly constant across architectures and ranks
    // the smallest block stack first, so applying it unasked would hand back
    // a ranking the user never chose.
    let mut objective: Option<NasObjective> = None;
    let mut objective_given = false;
    let mut constraints = CepConstraints::default();

    if let Some(args) = deco.args {
        for arg in arena.args(args) {
            let Some(name_sym) = arg.name else {
                diagnostics.push(
                    Diagnostic::error(
                        "@cep_search: positional arguments are not allowed".to_string(),
                    )
                    .with_label(arg.span, "expected `key = value`"),
                );
                continue;
            };
            let aname = resolve_sym(name_sym);
            match aname.as_str() {
                "target" => match *arena.expr_kind(arg.value) {
                    ExprKind::Ident(sym) => target = Some(sym),
                    ExprKind::StringLiteral(_) => target = Some(name_sym),
                    _ => diagnostics.push(
                        Diagnostic::error(
                            "@cep_search: target must be an identifier".to_string(),
                        )
                        .with_label(arg.span, "expected ident"),
                    ),
                },
                "objective" => {
                    let s = match *arena.expr_kind(arg.value) {
                        ExprKind::Ident(sym) => Some(resolve_sym(sym)),
                        ExprKind::StringLiteral(s) => Some(arena.str(s).to_owned()),
                        _ => None,
                    };
                    objective_given = true;
                    match s.as_deref().and_then(NasObjective::parse) {
                        Some(o) => objective = Some(o),
                        None => diagnostics.push(
                            Diagnostic::error(
                                "@cep_search: objective must be param_efficiency, \
                                 min_latency, min_memory, or min_params"
                                    .to_string(),
                            )
                            .with_label(arg.span, "invalid objective"),
                        ),
                    }
                }
                "constraints" => {
                    constraints = parse_cep_constraints(arena, arg, "@cep_search", resolve_sym, diagnostics);
                }
                _ => diagnostics.push(
                    Diagnostic::error(format!("@cep_search: unknown argument '{aname}'"))
                        .with_label(arg.span, "unknown argument"),
                ),
            }
        }
    }

    if !objective_given {
        diagnostics.push(
            Diagnostic::error(
                "@cep_search: an objective is required: objective = min_latency, min_memory, \
                 min_params, or param_efficiency"
                    .to_string(),
            )
            .with_label(deco.span, "no objective given"),
        );
    }

    Some(CepSearchConfig {
        target,
        // An error was pushed above when this is absent or invalid; the
        // placeholder is never used for a ranking.
        objective: objective.unwrap_or(NasObjective::MinLatency),
        constraints,
        span: deco.span,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn granularity_names() {
        for (text, want) in [
            ("head", Granularity::Head),
            ("ffn", Granularity::Ffn),
            ("head+ffn", Granularity::HeadAndFfn),
        ] {
            assert_eq!(Granularity::parse(text), Some(want));
        }
        assert_eq!(Granularity::parse("heads"), Some(Granularity::Head));
        assert!(Granularity::parse("bogus").is_none());
    }

    #[test]
    fn nas_objective_names() {
        for (text, want) in [
            ("param_efficiency", NasObjective::ParamEfficiency),
            ("min_latency", NasObjective::MinLatency),
            ("min_memory", NasObjective::MinMemory),
            ("min_params", NasObjective::MinParams),
        ] {
            assert_eq!(NasObjective::parse(text), Some(want));
        }
        assert!(NasObjective::parse("bogus").is_none());
    }

    /// Verify that `@cep_prune(constraints={peak_memory_bytes: 6000000000, latency_us: 3000.0})`
    /// parses into the correct `CepConstraints` fields with zero diagnostics.
    #[test]
    fn cep_prune_constraints_dict_parsed() {
        // Parse a minimal NSL snippet carrying the decorator we want to test.
        // The model body only needs to be syntactically valid; we only care
        // about the decorator that wraps it.
        let src = "\
@cep_prune(constraints={peak_memory_bytes: 6000000000, latency_us: 3000.0})\n\
model M:\n    fn forward(self) -> f32:\n        return 0.0\n";

        let mut interner = nsl_lexer::Interner::new();
        let (tokens, lex_diags) =
            nsl_lexer::tokenize(src, nsl_errors::FileId(0), &mut interner);
        assert!(lex_diags.is_empty(), "lex errors: {lex_diags:?}");

        let parse_result = nsl_parser::parse(&tokens, &mut interner);
        assert!(
            parse_result.diagnostics.is_empty(),
            "parse errors: {:?}",
            parse_result.diagnostics
        );

        // Pull the single decorator out of the Decorated statement.
        let arena = &parse_result.module.arena;
        let stmt = *parse_result.module.stmts().first().expect("expected one stmt");
        let nsl_ast::stmt::StmtKind::Decorated { decorators, .. } = *arena.stmt_kind(stmt) else {
            panic!("expected Decorated stmt, got {:?}", arena.stmt_kind(stmt));
        };
        let deco = arena.decorators(decorators).first().expect("expected one decorator");

        let resolve_sym = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let mut diagnostics = Vec::new();
        let cfg = validate_cep_prune_decorator(arena, deco, &resolve_sym, &mut diagnostics)
            .expect("validate_cep_prune_decorator returned None");

        assert!(
            diagnostics.is_empty(),
            "unexpected diagnostics: {diagnostics:?}"
        );
        assert_eq!(
            cfg.constraints.peak_memory_bytes,
            Some(6_000_000_000u64),
            "peak_memory_bytes mismatch"
        );
        assert_eq!(
            cfg.constraints.latency_us,
            Some(3000.0f64),
            "latency_us mismatch"
        );
    }

    /// Verify that `is_valid_preserve_pattern` accepts and rejects the correct patterns.
    #[test]
    fn is_valid_preserve_pattern_rules() {
        // Valid patterns.
        assert!(is_valid_preserve_pattern("0"));
        assert!(is_valid_preserve_pattern("7"));
        assert!(is_valid_preserve_pattern("blocks.0"));
        assert!(is_valid_preserve_pattern("blocks.7"));
        assert!(is_valid_preserve_pattern("blocks.0.*"));
        assert!(is_valid_preserve_pattern("blocks.7.*"));
        assert!(is_valid_preserve_pattern("blocks.3.attn"));
        assert!(is_valid_preserve_pattern("blocks.1.ffn.gate"));
        // Invalid patterns.
        assert!(!is_valid_preserve_pattern("foo"));
        assert!(!is_valid_preserve_pattern("blocks"));
        assert!(!is_valid_preserve_pattern("blocks.*"));
        assert!(!is_valid_preserve_pattern("blocks.*.attn"));
        assert!(!is_valid_preserve_pattern("blocks.abc"));
        assert!(!is_valid_preserve_pattern("*"));
        assert!(!is_valid_preserve_pattern(""));
    }

    /// Verify that a malformed preserve pattern (e.g. "foo") produces a diagnostic
    /// at check time via the semantic validator.
    #[test]
    fn semantic_diagnoses_malformed_preserve_patterns() {
        let src = "\
@cep_prune(preserve=[\"foo\", \"blocks.*\"])\n\
model M:\n    fn forward(self) -> f32:\n        return 0.0\n";

        let mut interner = nsl_lexer::Interner::new();
        let (tokens, lex_diags) =
            nsl_lexer::tokenize(src, nsl_errors::FileId(0), &mut interner);
        assert!(lex_diags.is_empty(), "lex errors: {lex_diags:?}");

        let parse_result = nsl_parser::parse(&tokens, &mut interner);
        assert!(
            parse_result.diagnostics.is_empty(),
            "parse errors: {:?}",
            parse_result.diagnostics
        );

        let arena = &parse_result.module.arena;
        let stmt = *parse_result.module.stmts().first().expect("expected one stmt");
        let nsl_ast::stmt::StmtKind::Decorated { decorators, .. } = *arena.stmt_kind(stmt) else {
            panic!("expected Decorated stmt, got {:?}", arena.stmt_kind(stmt));
        };
        let deco = arena.decorators(decorators).first().expect("expected one decorator");

        let resolve_sym = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let mut diagnostics = Vec::new();
        let _cfg = validate_cep_prune_decorator(arena, deco, &resolve_sym, &mut diagnostics);

        // Both "foo" and "blocks.*" should each produce a diagnostic.
        assert!(
            diagnostics.len() >= 2,
            "expected at least 2 diagnostics for 2 bad patterns, got: {diagnostics:?}"
        );
        let any_mentions_preserve = diagnostics
            .iter()
            .any(|d| d.message.contains("preserve pattern"));
        assert!(
            any_mentions_preserve,
            "expected a diagnostic mentioning 'preserve pattern', got: {diagnostics:?}"
        );
    }

    /// Verify that `@cep_prune(preserve=["blocks.0.*", "blocks.7.*"])` (paper §6.1 syntax)
    /// produces zero diagnostics and the correct preserve list.
    #[test]
    fn semantic_accepts_paper_glob_preserve_syntax() {
        let src = "\
@cep_prune(preserve=[\"blocks.0.*\", \"blocks.7.*\"])\n\
model M:\n    fn forward(self) -> f32:\n        return 0.0\n";

        let mut interner = nsl_lexer::Interner::new();
        let (tokens, lex_diags) =
            nsl_lexer::tokenize(src, nsl_errors::FileId(0), &mut interner);
        assert!(lex_diags.is_empty(), "lex errors: {lex_diags:?}");

        let parse_result = nsl_parser::parse(&tokens, &mut interner);
        assert!(
            parse_result.diagnostics.is_empty(),
            "parse errors: {:?}",
            parse_result.diagnostics
        );

        let arena = &parse_result.module.arena;
        let stmt = *parse_result.module.stmts().first().expect("expected one stmt");
        let nsl_ast::stmt::StmtKind::Decorated { decorators, .. } = *arena.stmt_kind(stmt) else {
            panic!("expected Decorated stmt, got {:?}", arena.stmt_kind(stmt));
        };
        let deco = arena.decorators(decorators).first().expect("expected one decorator");

        let resolve_sym = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let mut diagnostics = Vec::new();
        let cfg = validate_cep_prune_decorator(arena, deco, &resolve_sym, &mut diagnostics)
            .expect("validate_cep_prune_decorator returned None");

        assert!(
            diagnostics.is_empty(),
            "unexpected diagnostics for valid glob patterns: {diagnostics:?}"
        );
        assert_eq!(cfg.preserve, vec!["blocks.0.*", "blocks.7.*"]);
    }

    /// Verify that `@cep_prune(constraints=5)` (a non-dict value) produces a
    /// diagnostic whose message mentions "must be a dict".
    #[test]
    fn cep_prune_constraints_non_dict_is_error() {
        let src = "\
@cep_prune(constraints=5)\n\
model M:\n    fn forward(self) -> f32:\n        return 0.0\n";

        let mut interner = nsl_lexer::Interner::new();
        let (tokens, lex_diags) =
            nsl_lexer::tokenize(src, nsl_errors::FileId(0), &mut interner);
        assert!(lex_diags.is_empty(), "lex errors: {lex_diags:?}");

        let parse_result = nsl_parser::parse(&tokens, &mut interner);
        assert!(
            parse_result.diagnostics.is_empty(),
            "parse errors: {:?}",
            parse_result.diagnostics
        );

        let arena = &parse_result.module.arena;
        let stmt = *parse_result.module.stmts().first().expect("expected one stmt");
        let nsl_ast::stmt::StmtKind::Decorated { decorators, .. } = *arena.stmt_kind(stmt) else {
            panic!("expected Decorated stmt, got {:?}", arena.stmt_kind(stmt));
        };
        let deco = arena.decorators(decorators).first().expect("expected one decorator");

        let resolve_sym = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let mut diagnostics = Vec::new();
        let _cfg = validate_cep_prune_decorator(arena, deco, &resolve_sym, &mut diagnostics);

        assert!(
            !diagnostics.is_empty(),
            "expected a diagnostic for non-dict constraints, but got none"
        );
        let any_mentions_dict = diagnostics
            .iter()
            .any(|d| d.message.contains("must be a dict"));
        assert!(
            any_mentions_dict,
            "expected a diagnostic mentioning 'must be a dict', got: {diagnostics:?}"
        );
    }
}
