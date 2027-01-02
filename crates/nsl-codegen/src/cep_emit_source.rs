//! CEP — pruned-model source emission (a text rewrite guided by the AST).
//!
//! Given the original NSL source and the prune delta the weight slicer
//! consumes, emit a source whose block constructor carries the surviving
//! `n_heads`, `n_kv_heads` and `d_ff`, and whose block array has the surviving
//! layer count. Pure: no I/O.
//!
//! NSL declares all layers with one constructor call
//! (`blocks: [Block; N] = Block(...)`), so only a plan that leaves every
//! surviving layer at the same shape can be written. Any other plan is
//! refused; the search has a uniform mode for this.

use nsl_ast::arena::AstArena;
use nsl_ast::decl::ModelMember;
use nsl_ast::expr::{Arg, ExprKind};
use nsl_ast::ExprId;
use nsl_ast::stmt::StmtKind;
use nsl_ast::{Module, Symbol};

use crate::cep_oracle::ModelSpec;
use crate::cep_rewrite::PruneDelta;

type Resolve<'a> = &'a dyn Fn(Symbol) -> String;

/// The one shape every surviving layer has, and how many layers survive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniformPrunedSpec {
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub d_ff: u32,
    pub n_layers: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CepEmitError {
    HeterogeneousDelta { detail: String },
    UnrewritableExpr { dim: &'static str, detail: String },
    MissingArg { what: &'static str },
    SpecMismatch { detail: String },
    /// A single source span is targeted by two slots whose chosen pruned values differ
    /// (e.g. `const SHARED = 8` used as both `n_heads` and `d_ff` while the delta wants
    /// them rewritten to different values). Refuse rather than silently keep one and drop
    /// the other.
    SharedConstCollision {
        span: (usize, usize),
        replacements: Vec<String>,
    },
    /// Reserved for future callers that propagate a recognizer-side refusal (currently
    /// unused — `find_top_model` returns `Option`; this variant lets a v2 broaden the
    /// recognizer surface without breaking the error API).
    Extract(crate::cep_extract::CepExtractError),
}

impl std::fmt::Display for CepEmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CepEmitError::HeterogeneousDelta { detail } => write!(
                f,
                "CEP emit: the plan leaves layers at different shapes, and the source declares all \
                 layers with one block constructor\n  detail: {detail}\n  (a different block per \
                 layer cannot be written; prune without `preserve`, so the plan is uniform)"
            ),
            CepEmitError::UnrewritableExpr { dim, detail } => write!(
                f,
                "CEP emit: cannot rewrite '{dim}' arg\n  detail: {detail}\n  (expected an int literal or an ident bound to a top-level `const NAME = <int>`)"
            ),
            CepEmitError::MissingArg { what } => write!(
                f,
                "CEP emit: block constructor is missing positional arg: {what}"
            ),
            CepEmitError::SpecMismatch { detail } => write!(
                f,
                "CEP emit: source disagrees with ModelSpec: {detail}"
            ),
            CepEmitError::SharedConstCollision { span, replacements } => write!(
                f,
                "CEP emit: a single source span [{}, {}) is targeted by multiple slots with conflicting replacement values {:?}\n  (a `const NAME = ...` is shared across slots whose chosen pruned values differ; introduce a separate const per slot)",
                span.0, span.1, replacements
            ),
            CepEmitError::Extract(err) => write!(f, "CEP emit: recognizer refusal: {err}"),
        }
    }
}

/// Derive the surviving `(n_heads, n_kv_heads, d_ff)` and layer count implied
/// by `delta`, requiring all surviving layers to agree. Pruned heads must be
/// whole key/value groups (`group = n_heads / n_kv_heads`).
pub fn derive_uniform_pruned_spec(
    baseline: &ModelSpec,
    delta: &PruneDelta,
) -> Result<UniformPrunedSpec, CepEmitError> {
    if baseline.n_layers == 0 {
        return Err(CepEmitError::SpecMismatch {
            detail: "baseline has zero layers".into(),
        });
    }

    let by_layer: std::collections::HashMap<u32, &crate::cep_rewrite::LayerDelta> =
        delta.per_layer.iter().map(|ld| (ld.layer, ld)).collect();

    let mut first: Option<(usize, UniformPrunedSpec)> = None;
    let mut n_layers = 0u32;
    for l in 0..baseline.n_layers as usize {
        let ld = by_layer.get(&(l as u32));
        if ld.is_some_and(|d| d.drop_layer) {
            continue;
        }
        n_layers += 1;
        let base_h = baseline.n_heads[l];
        let base_kv = baseline.n_kv_heads[l].max(1);
        let group = (base_h / base_kv).max(1);

        let pruned_heads = ld.map(|d| d.pruned_heads.len() as u32).unwrap_or(0);
        let new_d_ff = ld.and_then(|d| d.new_d_ff).unwrap_or(baseline.d_ff[l]);

        if !pruned_heads.is_multiple_of(group) || pruned_heads >= base_h {
            return Err(CepEmitError::SpecMismatch {
                detail: format!(
                    "layer {l}: {pruned_heads} pruned heads is not a number of whole key/value \
                     groups of {group} that leaves a head"
                ),
            });
        }
        let n_heads = base_h - pruned_heads;
        let n_kv_heads = base_kv - (pruned_heads / group);
        let triple = UniformPrunedSpec { n_heads, n_kv_heads, d_ff: new_d_ff, n_layers: 0 };

        match &first {
            None => first = Some((l, triple)),
            Some((_, prev)) if prev == &triple => {}
            Some((l0, prev)) => {
                return Err(CepEmitError::HeterogeneousDelta {
                    detail: format!(
                        "layer {l0} -> (n_heads={}, n_kv_heads={}, d_ff={}); layer {l} -> (n_heads={}, n_kv_heads={}, d_ff={})",
                        prev.n_heads, prev.n_kv_heads, prev.d_ff,
                        triple.n_heads, triple.n_kv_heads, triple.d_ff,
                    ),
                });
            }
        }
    }
    let Some((_, mut spec)) = first else {
        return Err(CepEmitError::SpecMismatch { detail: "the plan drops every layer".into() });
    };
    spec.n_layers = n_layers;
    Ok(spec)
}

/// The edit that changes `[Block; N]` to `[Block; new]` in the block array's
/// type annotation, located through the field whose initializer is
/// `block_init`.
fn edit_for_layer_count(
    source: &str,
    arena: &AstArena,
    top_md: &nsl_ast::decl::ModelDef,
    block_init: ExprId,
    baseline_layers: u32,
    new_layers: u32,
) -> Result<(usize, usize, String), CepEmitError> {
    let mismatch = |detail: String| CepEmitError::SpecMismatch { detail };
    let type_ann = arena
        .model_members(top_md.members)
        .iter()
        .find_map(|m| match m {
            ModelMember::LayerDecl { type_ann, init: Some(init), .. }
                if *init == block_init =>
            {
                Some(*type_ann)
            }
            _ => None,
        })
        .ok_or_else(|| mismatch("the block array field was not found".to_string()))?;
    let type_span = arena.type_span(type_ann);
    let (start, end) = (type_span.start.0 as usize, type_span.end.0 as usize);
    let text = source
        .get(start..end)
        .ok_or_else(|| mismatch(format!("type span [{start}, {end}) is outside the source")))?;
    // `[Block; N]`: the count is what lies between the last `;` and the `]`.
    let semi = text.rfind(';').ok_or_else(|| mismatch(format!("`{text}` is not `[Block; N]`")))?;
    let close = text.rfind(']').filter(|&c| c > semi).ok_or_else(|| {
        mismatch(format!("`{text}` is not `[Block; N]`"))
    })?;
    let digits = text[semi + 1..close].trim();
    if digits.parse::<u32>().ok() != Some(baseline_layers) {
        return Err(mismatch(format!(
            "the block array is declared `{text}`, but the model has {baseline_layers} layers"
        )));
    }
    let lead = text[semi + 1..close].len() - text[semi + 1..close].trim_start().len();
    let at = start + semi + 1 + lead;
    Ok((at, at + digits.len(), new_layers.to_string()))
}

/// Find the block model's positional parameter index whose declared NAME matches `param_name`.
/// Returns None if absent. Robust to constructor parameter reordering across NSL versions.
fn block_param_index(
    arena: &AstArena,
    block_def: &nsl_ast::decl::ModelDef,
    resolve: Resolve,
    param_name: &str,
) -> Option<usize> {
    arena
        .params(block_def.params)
        .iter()
        .position(|p| resolve(p.name) == param_name)
}

/// Locate the top-level `const NAME = <IntLiteral>` initializer expr by name. Returns None
/// when no matching const decl exists or the initializer isn't a plain int literal.
fn find_int_const_init(
    module: &Module,
    resolve: Resolve,
    name: &str,
) -> Option<ExprId> {
    let arena = &module.arena;
    for &stmt_id in arena.stmts(module.stmts) {
        if let StmtKind::VarDecl { is_const: true, pattern, value: Some(init), .. } =
            arena.stmt_kind(stmt_id)
            && let nsl_ast::pattern::PatternKind::Ident(sym) = arena.pattern_kind(*pattern)
            && resolve(*sym) == name
        {
            if matches!(arena.expr_kind(*init), ExprKind::IntLiteral(_)) {
                return Some(*init);
            }
            return None;
        }
    }
    None
}

/// Compute one `(start_byte, end_byte, replacement)` edit for a single ctor positional arg.
/// `IntLiteral(n)` -> rewrite the arg span. `Ident(sym)` -> walk to its top-level int const
/// init and rewrite that span. Anything else -> refuse.
fn edit_for_arg(
    module: &Module,
    resolve: Resolve,
    dim: &'static str,
    arg: ExprId,
    expected_baseline: u32,
    new_val: u32,
) -> Result<(usize, usize, String), CepEmitError> {
    let arena = &module.arena;
    match arena.expr_kind(arg) {
        ExprKind::IntLiteral(n) => {
            if *n as u32 != expected_baseline {
                return Err(CepEmitError::SpecMismatch {
                    detail: format!(
                        "ctor '{dim}' arg = {n}, but baseline.{dim} = {expected_baseline}"
                    ),
                });
            }
            let span = arena.expr_span(arg);
            Ok((span.start.0 as usize, span.end.0 as usize, new_val.to_string()))
        }
        ExprKind::Ident(sym) => {
            let name = resolve(*sym);
            let init = find_int_const_init(module, resolve, &name).ok_or(
                CepEmitError::UnrewritableExpr {
                    dim,
                    detail: format!("ident '{name}' is not a top-level `const NAME = <int literal>`"),
                },
            )?;
            if let ExprKind::IntLiteral(n) = arena.expr_kind(init) {
                if *n as u32 != expected_baseline {
                    return Err(CepEmitError::SpecMismatch {
                        detail: format!(
                            "const '{name}' = {n}, but baseline.{dim} = {expected_baseline}"
                        ),
                    });
                }
                let span = arena.expr_span(init);
                Ok((span.start.0 as usize, span.end.0 as usize, new_val.to_string()))
            } else {
                Err(CepEmitError::UnrewritableExpr {
                    dim,
                    detail: format!("const '{name}' init is not an int literal"),
                })
            }
        }
        _ => Err(CepEmitError::UnrewritableExpr {
            dim,
            detail: "expected IntLiteral or Ident, found a more complex expression".to_string(),
        }),
    }
}

/// Rewrite the NSL source so the block constructor call's positional args
/// `n_heads`, `n_kv_heads`, `d_ff` carry the chosen uniform pruned values and
/// the block array has the surviving layer count.
pub fn apply_prune_delta_to_source(
    source: &str,
    module: &Module,
    resolve: Resolve,
    baseline: &ModelSpec,
    delta: &PruneDelta,
) -> Result<String, CepEmitError> {
    let arena = &module.arena;
    let pruned = derive_uniform_pruned_spec(baseline, delta)?;

    // Locate the top model + its block ctor call site (reuse cep_extract).
    let (top_md, block_type, _n_layers, block_init) =
        crate::cep_extract::find_top_model(module, resolve).ok_or(CepEmitError::SpecMismatch {
            detail: "no top-level model with a `blocks: [Block; N]` field".to_string(),
        })?;

    // The block model definition (for parameter-name lookup).
    let block_def = arena
        .stmts(module.stmts)
        .iter()
        .find_map(|&s| match arena.stmt_kind(s) {
            StmtKind::ModelDef(md) if resolve(md.name) == block_type => Some(md),
            StmtKind::Decorated { stmt, .. } => match arena.stmt_kind(*stmt) {
                StmtKind::ModelDef(md) if resolve(md.name) == block_type => Some(md),
                _ => None,
            },
            _ => None,
        })
        .ok_or(CepEmitError::SpecMismatch {
            detail: format!("block model '{block_type}' not found"),
        })?;

    // Positional args at the block ctor call site.
    let block_args: &[Arg] = match arena.expr_kind(block_init) {
        ExprKind::Call { callee, args } => match arena.expr_kind(*callee) {
            ExprKind::Ident(_) => arena.args(*args),
            _ => return Err(CepEmitError::SpecMismatch {
                detail: "block initializer is not a simple identifier call".to_string(),
            }),
        },
        _ => return Err(CepEmitError::SpecMismatch {
            detail: "block initializer is not a constructor call".to_string(),
        }),
    };

    // For each slot, find the positional index by NAME, then the arg expr,
    // then either rewrite the arg literal in place or (if Ident) rewrite the
    // const decl. Slots whose value does not change are looked at too, when
    // they are bound to a const: rewriting `const K` for one slot changes
    // every slot that uses `K`, so a slot that must keep its value turns a
    // shared const into a collision instead of a silent change.
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for (dim, baseline_val, new_val) in [
        ("d_model", baseline.d_model, baseline.d_model),
        ("n_heads", baseline.n_heads[0], pruned.n_heads),
        ("n_kv_heads", baseline.n_kv_heads[0], pruned.n_kv_heads),
        ("head_dim", baseline.head_dim[0], baseline.head_dim[0]),
        ("d_ff", baseline.d_ff[0], pruned.d_ff),
        // The stdlib attention scales its output projection's initial
        // values by the block's `n_layers`, when it has one.
        ("n_layers", baseline.n_layers, pruned.n_layers),
    ] {
        let changed = baseline_val != new_val;
        let arg: Option<&Arg> =
            block_param_index(arena, block_def, resolve, dim).and_then(|idx| block_args.get(idx));
        let Some(arg) = arg else {
            // `n_layers` is optional; the others are needed only to change them.
            if changed && dim != "n_layers" {
                return Err(CepEmitError::MissingArg { what: dim });
            }
            continue;
        };
        if changed {
            edits.push(edit_for_arg(module, resolve, dim, arg.value, baseline_val, new_val)?);
        } else if matches!(arena.expr_kind(arg.value), ExprKind::Ident(_))
            && let Ok((start, end, _)) =
                edit_for_arg(module, resolve, dim, arg.value, baseline_val, new_val)
            && let Some(original) = source.get(start..end)
        {
            // Keeps its text; present only so a clash is seen below.
            edits.push((start, end, original.to_string()));
        }
    }

    // Dropped layers: the array's declared length.
    if pruned.n_layers != baseline.n_layers {
        edits.push(edit_for_layer_count(
            source,
            arena,
            top_md,
            block_init,
            baseline.n_layers,
            pruned.n_layers,
        )?);
    }

    // Sort right-to-left so earlier spans aren't invalidated by later splices.
    edits.sort_by_key(|e| std::cmp::Reverse(e.0));
    // Refuse on shared-const collisions: a single span can only be replaced by one value;
    // two edits targeting the same (start, end) with DIFFERENT replacements means a const
    // is shared across slots whose chosen values disagree. Silent dedupe would corrupt.
    let mut i = 0;
    while i + 1 < edits.len() {
        if edits[i].0 == edits[i + 1].0 && edits[i].1 == edits[i + 1].1 {
            if edits[i].2 != edits[i + 1].2 {
                return Err(CepEmitError::SharedConstCollision {
                    span: (edits[i].0, edits[i].1),
                    replacements: vec![edits[i].2.clone(), edits[i + 1].2.clone()],
                });
            }
            edits.remove(i + 1); // identical edit — safe to drop
        } else {
            i += 1;
        }
    }

    let mut out = source.to_string();
    for (start, end, replacement) in edits {
        if end > out.len() || start > end {
            return Err(CepEmitError::SpecMismatch {
                detail: format!("span [{start}, {end}) out of source bounds (len {})", out.len()),
            });
        }
        if !out.is_char_boundary(start) || !out.is_char_boundary(end) {
            return Err(CepEmitError::SpecMismatch {
                detail: format!(
                    "span [{start}, {end}) is not on UTF-8 char boundaries (refusing to split a codepoint)"
                ),
            });
        }
        out.replace_range(start..end, &replacement);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cep_oracle::{Activation, NormType};
    use crate::cep_rewrite::{LayerDelta, PruneDelta};

    fn parse(src: &str) -> (nsl_ast::Module, nsl_lexer::Interner) {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _d) = nsl_lexer::tokenize(src, nsl_errors::FileId(0), &mut interner);
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        (parsed.module, interner)
    }

    fn baseline_spec_2layer() -> ModelSpec {
        ModelSpec {
            d_model: 64, n_layers: 2,
            n_heads: vec![4, 4], n_kv_heads: vec![2, 2],
            head_dim: vec![16, 16], d_ff: vec![128, 128],
            vocab: 256, max_seq: 512, batch: 1,
            activation: Activation::SwiGlu, norm: NormType::RmsNorm,
            dtype_bytes: 4, tied_lm_head: true,
        }
    }

    #[test]
    fn derive_uniform_passes_when_all_layers_agree() {
        let baseline = baseline_spec_2layer();
        let delta = PruneDelta {
            per_layer: vec![
                LayerDelta { layer: 0, pruned_heads: vec![0, 1], new_d_ff: Some(64), drop_layer: false },
                LayerDelta { layer: 1, pruned_heads: vec![0, 1], new_d_ff: Some(64), drop_layer: false },
            ],
        };
        let u = derive_uniform_pruned_spec(&baseline, &delta).unwrap();
        assert_eq!(u, UniformPrunedSpec { n_heads: 2, n_kv_heads: 1, d_ff: 64, n_layers: 2 });
    }

    #[test]
    fn derive_uniform_refuses_when_layers_disagree() {
        let baseline = baseline_spec_2layer();
        let delta = PruneDelta {
            per_layer: vec![
                LayerDelta { layer: 0, pruned_heads: vec![0, 1], new_d_ff: Some(64), drop_layer: false },
                LayerDelta { layer: 1, pruned_heads: vec![], new_d_ff: None, drop_layer: false },
            ],
        };
        let err = derive_uniform_pruned_spec(&baseline, &delta).unwrap_err();
        assert!(matches!(err, CepEmitError::HeterogeneousDelta { .. }), "got: {err}");
        let msg = err.to_string();
        assert!(msg.contains("one block constructor"), "the message must say why: {msg}");
        assert!(msg.contains("layer 0 -> (n_heads=2") && msg.contains("layer 1 -> (n_heads=4"), "{msg}");
    }

    /// A dropped layer has no shape to disagree about; the survivors' count
    /// is reported.
    #[test]
    fn derive_uniform_skips_dropped_layers() {
        let baseline = baseline_spec_2layer();
        let delta = PruneDelta {
            per_layer: vec![
                LayerDelta { layer: 0, pruned_heads: vec![], new_d_ff: None, drop_layer: true },
                LayerDelta { layer: 1, pruned_heads: vec![2, 3], new_d_ff: Some(96), drop_layer: false },
            ],
        };
        let u = derive_uniform_pruned_spec(&baseline, &delta).unwrap();
        assert_eq!(u, UniformPrunedSpec { n_heads: 2, n_kv_heads: 1, d_ff: 96, n_layers: 1 });
    }

    #[test]
    fn derive_uniform_refuses_half_a_group() {
        let baseline = baseline_spec_2layer(); // groups of 2
        let delta = PruneDelta {
            per_layer: vec![
                LayerDelta { layer: 0, pruned_heads: vec![0], new_d_ff: None, drop_layer: false },
                LayerDelta { layer: 1, pruned_heads: vec![0], new_d_ff: None, drop_layer: false },
            ],
        };
        let err = derive_uniform_pruned_spec(&baseline, &delta).unwrap_err();
        assert!(matches!(err, CepEmitError::SpecMismatch { .. }), "got: {err}");
    }

    #[test]
    fn derive_uniform_zero_layers_returns_baseline_uniform() {
        let baseline = baseline_spec_2layer();
        let delta = PruneDelta {
            per_layer: vec![
                LayerDelta { layer: 0, pruned_heads: vec![], new_d_ff: None, drop_layer: false },
                LayerDelta { layer: 1, pruned_heads: vec![], new_d_ff: None, drop_layer: false },
            ],
        };
        let u = derive_uniform_pruned_spec(&baseline, &delta).unwrap();
        assert_eq!(u, UniformPrunedSpec { n_heads: 4, n_kv_heads: 2, d_ff: 128, n_layers: 2 });
    }

    const CANONICAL: &str = r#"
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
    fn forward(self, x: Tensor) -> Tensor:
        return silu(x @ self.w_gate)
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float):
    attn_norm: RMSNorm = RMSNorm(d_model)
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout_p)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
model TinyCoder:
    embed: Tensor = randn([4096, 384]) * full([1], 0.02)
    blocks: [TransformerBlock; 6] = TransformerBlock(384, 6, 3, 64, 1024, 0.1)
    norm: RMSNorm = RMSNorm(384)
"#;

    fn baseline_canonical() -> ModelSpec {
        ModelSpec {
            d_model: 384, n_layers: 6,
            n_heads: vec![6; 6], n_kv_heads: vec![3; 6],
            head_dim: vec![64; 6], d_ff: vec![1024; 6],
            vocab: 4096, max_seq: 2048, batch: 1,
            activation: Activation::SwiGlu, norm: NormType::RmsNorm,
            dtype_bytes: 4, tied_lm_head: true,
        }
    }

    #[test]
    fn direct_literal_round_trip() {
        let (module, interner) = parse(CANONICAL);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let baseline = baseline_canonical();

        let delta = PruneDelta {
            per_layer: (0..6).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![0, 1],
                new_d_ff: Some(512), drop_layer: false,
            }).collect(),
        };

        let out = apply_prune_delta_to_source(CANONICAL, &module, &resolve, &baseline, &delta)
            .expect("rewrite ok");

        let (module2, interner2) = parse(&out);
        let resolve2 = |s: Symbol| interner2.resolve(s.0).unwrap_or("").to_string();
        let spec2 = crate::cep_extract::extract_model_spec(&module2, &resolve2).expect("re-extract");
        assert_eq!(spec2.n_heads, vec![4; 6], "n_heads (6 - 2 pruned)");
        assert_eq!(spec2.n_kv_heads, vec![2; 6], "n_kv_heads (3 - 1 group)");
        assert_eq!(spec2.d_ff, vec![512; 6], "d_ff halved");
        assert_eq!(spec2.d_model, 384);
        assert_eq!(spec2.n_layers, 6);
        assert_eq!(spec2.vocab, 4096);

        // head_dim (64) is INVARIANT under CEP pruning; SP2 must not rewrite it.
        assert!(out.contains("blocks: [TransformerBlock; 6] = TransformerBlock(384, 4, 2, 64, 512, 0.1)"),
                "rewritten ctor call must match expected form, got:\n{out}");
        assert!(out.contains("randn([4096, 384])"),
                "embed shape must not be touched");
    }

    const WITH_LAYER_COUNT: &str = r#"
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float, n_layers: int):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float, n_layers: int):
    attn_norm: RMSNorm = RMSNorm(d_model)
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout_p, n_layers)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
model TinyCoder:
    embed: Tensor = randn([4096, 384]) * full([1], 0.02)
    blocks: [TransformerBlock;  6 ] = TransformerBlock(384, 6, 3, 64, 1024, 0.1, 6)
    norm: RMSNorm = RMSNorm(384)
"#;

    /// Dropping layers 1 and 4 of six leaves four: the array's length and the
    /// block's `n_layers` argument both become 4, and nothing else moves
    /// (the 6 in `n_heads` position stays a 6).
    #[test]
    fn dropped_layers_shrink_the_block_array() {
        let (module, interner) = parse(WITH_LAYER_COUNT);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let baseline = baseline_canonical();
        let delta = PruneDelta {
            per_layer: (0..6).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![], new_d_ff: None, drop_layer: l == 1 || l == 4,
            }).collect(),
        };
        let out = apply_prune_delta_to_source(WITH_LAYER_COUNT, &module, &resolve, &baseline, &delta)
            .expect("rewrite ok");
        assert!(
            out.contains("blocks: [TransformerBlock;  4 ] = TransformerBlock(384, 6, 3, 64, 1024, 0.1, 4)"),
            "got:\n{out}"
        );
        // One line changed, by two characters.
        let changed: Vec<(&str, &str)> = WITH_LAYER_COUNT
            .lines()
            .zip(out.lines())
            .filter(|(a, b)| a != b)
            .collect();
        assert_eq!(changed.len(), 1, "{changed:?}");
        let (module2, interner2) = parse(&out);
        let resolve2 = |s: Symbol| interner2.resolve(s.0).unwrap_or("").to_string();
        let spec2 = crate::cep_extract::extract_model_spec(&module2, &resolve2).expect("re-extract");
        assert_eq!(spec2.n_layers, 4);
        assert_eq!(spec2.n_heads, vec![6; 4]);
    }

    #[test]
    fn empty_delta_is_identity() {
        let (module, interner) = parse(CANONICAL);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let baseline = baseline_canonical();

        let delta = PruneDelta {
            per_layer: (0..6).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![], new_d_ff: None, drop_layer: false,
            }).collect(),
        };
        let out = apply_prune_delta_to_source(CANONICAL, &module, &resolve, &baseline, &delta).unwrap();
        assert_eq!(out, CANONICAL, "empty delta must not change a single byte");
    }

    const CONST_BOUND: &str = r#"
const D_MODEL = 256
const N_HEADS = 8
const N_KV_HEADS = 4
const HEAD_DIM = 32
const D_FF = 512
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float):
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout_p)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
    norm: RMSNorm = RMSNorm(d_model)
model ConstNet:
    embed: Tensor = randn([1000, 256])
    blocks: [TransformerBlock; 2] = TransformerBlock(D_MODEL, N_HEADS, N_KV_HEADS, HEAD_DIM, D_FF, 0.1)
"#;

    fn baseline_const_bound() -> ModelSpec {
        ModelSpec {
            d_model: 256, n_layers: 2,
            n_heads: vec![8; 2], n_kv_heads: vec![4; 2],
            head_dim: vec![32; 2], d_ff: vec![512; 2],
            vocab: 1000, max_seq: 2048, batch: 1,
            activation: Activation::SwiGlu, norm: NormType::RmsNorm,
            dtype_bytes: 4, tied_lm_head: true,
        }
    }

    #[test]
    fn const_bound_round_trip_rewrites_const_decls_not_call_site() {
        let (module, interner) = parse(CONST_BOUND);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let baseline = baseline_const_bound();
        let delta = PruneDelta {
            per_layer: (0..2).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![0, 1, 2, 3],
                new_d_ff: Some(256), drop_layer: false,
            }).collect(),
        };
        let out = apply_prune_delta_to_source(CONST_BOUND, &module, &resolve, &baseline, &delta)
            .expect("rewrite ok");

        let (module2, interner2) = parse(&out);
        let resolve2 = |s: Symbol| interner2.resolve(s.0).unwrap_or("").to_string();
        let spec2 = crate::cep_extract::extract_model_spec(&module2, &resolve2).unwrap();
        assert_eq!(spec2.n_heads, vec![4; 2]);
        assert_eq!(spec2.n_kv_heads, vec![2; 2]);
        assert_eq!(spec2.d_ff, vec![256; 2]);

        assert!(out.contains("const N_HEADS = 4"), "N_HEADS const must be rewritten, got:\n{out}");
        assert!(out.contains("const N_KV_HEADS = 2"), "N_KV_HEADS const must be rewritten");
        assert!(out.contains("const D_FF = 256"), "D_FF const must be rewritten");
        // head_dim is invariant under CEP — HEAD_DIM const is unchanged AND the call-site
        // arg order is preserved by reference (consts unchanged for invariant slots).
        assert!(out.contains("TransformerBlock(D_MODEL, N_HEADS, N_KV_HEADS, HEAD_DIM, D_FF, 0.1)"),
                "call site must keep referring to consts by name");
        assert!(out.contains("const HEAD_DIM = 32"), "HEAD_DIM must not be rewritten (invariant)");
        assert!(out.contains("const D_MODEL = 256"), "D_MODEL must not be rewritten");
    }

    const ARITHMETIC_ARG: &str = r#"
const N_HEADS = 8
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float):
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout_p)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
    norm: RMSNorm = RMSNorm(d_model)
model Net:
    embed: Tensor = randn([1000, 256])
    blocks: [TransformerBlock; 2] = TransformerBlock(256, N_HEADS * 2, 4, 16, 512, 0.1)
"#;

    #[test]
    fn arithmetic_arg_refuses() {
        let (module, interner) = parse(ARITHMETIC_ARG);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let baseline = ModelSpec {
            d_model: 256, n_layers: 2,
            n_heads: vec![16; 2], n_kv_heads: vec![4; 2],
            head_dim: vec![16; 2], d_ff: vec![512; 2],
            vocab: 1000, max_seq: 2048, batch: 1,
            activation: Activation::SwiGlu, norm: NormType::RmsNorm,
            dtype_bytes: 4, tied_lm_head: true,
        };
        let delta = PruneDelta {
            per_layer: (0..2).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![0, 1, 2, 3],
                new_d_ff: None, drop_layer: false,
            }).collect(),
        };
        let err = apply_prune_delta_to_source(ARITHMETIC_ARG, &module, &resolve, &baseline, &delta)
            .unwrap_err();
        assert!(matches!(err, CepEmitError::UnrewritableExpr { dim: "n_heads", .. }),
                "got: {err}");
    }

    const MISSING_ARG: &str = r#"
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int):
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, 4, 2, 0.1)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, 128, 0.1)
    norm: RMSNorm = RMSNorm(d_model)
model Net:
    embed: Tensor = randn([1000, 256])
    blocks: [TransformerBlock; 2] = TransformerBlock(256)
"#;

    #[test]
    fn missing_param_refuses() {
        let (module, interner) = parse(MISSING_ARG);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let baseline = ModelSpec {
            d_model: 256, n_layers: 2,
            n_heads: vec![4; 2], n_kv_heads: vec![2; 2],
            head_dim: vec![64; 2], d_ff: vec![128; 2],
            vocab: 1000, max_seq: 2048, batch: 1,
            activation: Activation::SwiGlu, norm: NormType::RmsNorm,
            dtype_bytes: 4, tied_lm_head: true,
        };
        let delta = PruneDelta {
            per_layer: (0..2).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![0, 1],
                new_d_ff: Some(64), drop_layer: false,
            }).collect(),
        };
        let err = apply_prune_delta_to_source(MISSING_ARG, &module, &resolve, &baseline, &delta)
            .unwrap_err();
        assert!(matches!(err, CepEmitError::MissingArg { what: "n_heads" }), "got: {err}");
    }

    #[test]
    fn spec_mismatch_refuses_literal_with_wrong_value() {
        let (module, interner) = parse(CANONICAL);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let mut baseline = baseline_canonical();
        baseline.n_heads = vec![8; 6];
        let delta = PruneDelta {
            per_layer: (0..6).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![0, 1],
                new_d_ff: None, drop_layer: false,
            }).collect(),
        };
        let err = apply_prune_delta_to_source(CANONICAL, &module, &resolve, &baseline, &delta)
            .unwrap_err();
        assert!(matches!(err, CepEmitError::SpecMismatch { .. }), "got: {err}");
    }

    /// `const K = 6` is both the head count and the block's `n_layers`. A
    /// head prune wants K = 4; the layer count must stay 6. Rewriting K would
    /// change both, so the rewrite is refused.
    #[test]
    fn const_shared_with_a_slot_that_keeps_its_value_refuses() {
        let src = WITH_LAYER_COUNT
            .replace("\nmodel GroupedQueryAttention", "\nconst K = 6\nmodel GroupedQueryAttention")
            .replace("TransformerBlock(384, 6, 3, 64, 1024, 0.1, 6)", "TransformerBlock(384, K, 3, 64, 1024, 0.1, K)");
        assert!(src.contains("const K = 6") && src.contains("(384, K, 3, 64, 1024, 0.1, K)"));
        let (module, interner) = parse(&src);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let baseline = baseline_canonical();
        let delta = PruneDelta {
            per_layer: (0..6).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![0, 1], new_d_ff: None, drop_layer: false,
            }).collect(),
        };
        let err = apply_prune_delta_to_source(&src, &module, &resolve, &baseline, &delta).unwrap_err();
        assert!(matches!(err, CepEmitError::SharedConstCollision { .. }), "got: {err}");
    }

    /// A single top-level const is used to initialize TWO different slots whose chosen
    /// pruned values disagree (n_heads -> 4 but d_ff -> 6). A naive dedupe would silently
    /// keep one and drop the other; SP2 must refuse with `SharedConstCollision`.
    #[test]
    fn shared_const_used_for_two_slots_with_conflicting_values_refuses() {
        let src = r#"
const X = 8
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float):
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout_p)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
    norm: RMSNorm = RMSNorm(d_model)
model Net:
    embed: Tensor = randn([1000, 256])
    blocks: [TransformerBlock; 2] = TransformerBlock(256, X, 4, 32, X, 0.1)
"#;
        let (module, interner) = parse(src);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        // baseline: n_heads=X=8, n_kv_heads=4, d_ff=X=8 (yes, contrived but legal).
        let baseline = ModelSpec {
            d_model: 256, n_layers: 2,
            n_heads: vec![8; 2], n_kv_heads: vec![4; 2],
            head_dim: vec![32; 2], d_ff: vec![8; 2],
            vocab: 1000, max_seq: 2048, batch: 1,
            activation: Activation::SwiGlu, norm: NormType::RmsNorm,
            dtype_bytes: 4, tied_lm_head: true,
        };
        // Prune 4 query heads (= 2 groups of 2) -> n_heads=4, n_kv_heads=2. Narrow d_ff
        // to 6 (NOT 4). Now: n_heads slot wants "4", d_ff slot wants "6", both target the
        // SAME const X span. Must refuse, not silently keep one.
        let delta = PruneDelta {
            per_layer: (0..2).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![0, 1, 2, 3],
                new_d_ff: Some(6), drop_layer: false,
            }).collect(),
        };
        let err = apply_prune_delta_to_source(src, &module, &resolve, &baseline, &delta)
            .unwrap_err();
        assert!(matches!(err, CepEmitError::SharedConstCollision { .. }),
                "expected SharedConstCollision, got: {err}");
        let msg = err.to_string();
        assert!(msg.contains("conflicting replacement values"),
                "error must explain conflict, got: {msg}");
    }

    /// SP2's emitted source extracts the chosen pruned (n_heads, n_kv_heads, d_ff) triple.
    /// d_model AND head_dim are invariant (CEP design); the stdlib GQA constructor now
    /// takes head_dim as an explicit positional arg (slot 3 — between n_kv_heads and
    /// dropout_p), so SP2's rewrite leaves head_dim untouched and the recognizer extracts
    /// the same head_dim across the round-trip. (The prior "known limitation" comment
    /// referring to derived head_dim is now closed — see project_cep_gqa_head_dim_explicit.)
    #[test]
    fn sp2_emitted_source_extracts_chosen_dim_triple() {
        let (module, interner) = parse(CANONICAL);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let baseline = baseline_canonical();
        let delta = PruneDelta {
            per_layer: (0..6).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![0, 1],
                new_d_ff: Some(512), drop_layer: false,
            }).collect(),
        };
        let uniform = derive_uniform_pruned_spec(&baseline, &delta).unwrap();

        let out = apply_prune_delta_to_source(CANONICAL, &module, &resolve, &baseline, &delta).unwrap();
        let (module2, interner2) = parse(&out);
        let resolve2 = |s: Symbol| interner2.resolve(s.0).unwrap_or("").to_string();
        let spec2 = crate::cep_extract::extract_model_spec(&module2, &resolve2).unwrap();

        // d_model invariant
        assert_eq!(spec2.d_model, baseline.d_model);
        assert_eq!(spec2.n_layers, baseline.n_layers);
        // The chosen dim triple round-trips identically.
        assert_eq!(spec2.n_heads[0], uniform.n_heads);
        assert_eq!(spec2.n_kv_heads[0], uniform.n_kv_heads);
        assert_eq!(spec2.d_ff[0], uniform.d_ff);
    }

    /// Direct SP1/SP2 cross-consistency (spec §6.6): build a WeightMap matching the
    /// canonical fixture, run SP1's `apply_prune_delta_to_weights` AND SP2's
    /// `apply_prune_delta_to_source` on the same delta, then assert the shapes that
    /// MUST agree do (d_ff axis, KV head count, query head count). Head-dim discrepancy
    /// (recognizer derives hd = d_model/n_heads) is the documented limitation and is
    /// asserted around, not into.
    #[test]
    fn sp1_sliced_and_sp2_emitted_agree_on_dff_and_head_counts() {
        use crate::weight_aware::{WeightDType, WeightEntry, WeightMap};
        use std::collections::HashMap;

        fn zero_entry(name: &str, shape: Vec<usize>) -> WeightEntry {
            let n: usize = shape.iter().product();
            WeightEntry {
                name: name.to_string(),
                data: vec![0u8; n * 4],
                shape,
                dtype: WeightDType::F32,
                num_elements: n,
                sparsity: None,
                eliminated: false,
            }
        }

        let (module, interner) = parse(CANONICAL);
        let resolve = |s: Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let baseline = baseline_canonical();

        let mut entries: HashMap<String, WeightEntry> = HashMap::new();
        for l in 0..6 {
            entries.insert(format!("blocks.{l}.attn.wq"), zero_entry(&format!("blocks.{l}.attn.wq"), vec![384, 384]));
            entries.insert(format!("blocks.{l}.attn.wk"), zero_entry(&format!("blocks.{l}.attn.wk"), vec![384, 192]));
            entries.insert(format!("blocks.{l}.attn.wv"), zero_entry(&format!("blocks.{l}.attn.wv"), vec![384, 192]));
            entries.insert(format!("blocks.{l}.attn.wo"), zero_entry(&format!("blocks.{l}.attn.wo"), vec![384, 384]));
            entries.insert(format!("blocks.{l}.ffn.w_gate"), zero_entry(&format!("blocks.{l}.ffn.w_gate"), vec![384, 1024]));
            entries.insert(format!("blocks.{l}.ffn.w_up"), zero_entry(&format!("blocks.{l}.ffn.w_up"), vec![384, 1024]));
            entries.insert(format!("blocks.{l}.ffn.w_down"), zero_entry(&format!("blocks.{l}.ffn.w_down"), vec![1024, 384]));
        }
        let wm = crate::cep_weights::CepWeights::from_map(WeightMap::from_entries(entries));

        let delta = PruneDelta {
            per_layer: (0..6).map(|l| LayerDelta {
                layer: l, pruned_heads: vec![0, 1],
                new_d_ff: Some(512), drop_layer: false,
            }).collect(),
        };

        let sliced = crate::cep_slice::apply_prune_delta_to_weights(&wm, &baseline, &delta)
            .expect("SP1 slice ok");
        let tensor = |name: &str| sliced.iter().find(|e| e.name == name);
        let out = apply_prune_delta_to_source(CANONICAL, &module, &resolve, &baseline, &delta)
            .expect("SP2 rewrite ok");
        let (module2, interner2) = parse(&out);
        let resolve2 = |s: Symbol| interner2.resolve(s.0).unwrap_or("").to_string();
        let spec2 = crate::cep_extract::extract_model_spec(&module2, &resolve2).unwrap();

        // d_ff axis: SP1 sliced w_gate has [d_model, new_d_ff] cols; SP2 recognizes the same.
        let sliced_wgate = tensor("blocks.0.ffn.w_gate").expect("layer 0 w_gate sliced");
        assert_eq!(sliced_wgate.shape[1] as u32, spec2.d_ff[0],
                   "SP1 sliced w_gate cols {} must equal SP2 emitted d_ff {}",
                   sliced_wgate.shape[1], spec2.d_ff[0]);

        // head_dim is invariant (CEP design): SP1 slices using baseline head_dim, SP2
        // emits a source that preserves the head_dim arg literal, so the recognizer
        // extracts the SAME head_dim across the round-trip.
        assert_eq!(spec2.head_dim[0], baseline.head_dim[0],
                   "head_dim must round-trip unchanged: SP2 emitted {} vs baseline {}",
                   spec2.head_dim[0], baseline.head_dim[0]);

        // KV head count + projection width: SP1's sliced wk has shape
        // [d_model, surviving_kv * head_dim]. With head_dim now explicit, the SP2-emitted
        // spec's `n_kv_heads * head_dim` projection width MUST equal SP1's sliced wk cols.
        let sliced_wk = tensor("blocks.0.attn.wk").expect("layer 0 wk sliced");
        let sp1_kv_proj = sliced_wk.shape[1] as u32;
        let sp2_kv_proj = spec2.n_kv_heads[0] * spec2.head_dim[0];
        assert_eq!(sp1_kv_proj, sp2_kv_proj,
                   "SP1 sliced wk cols {} must equal SP2 n_kv_heads*head_dim = {}*{} = {}",
                   sp1_kv_proj, spec2.n_kv_heads[0], spec2.head_dim[0], sp2_kv_proj);

        // Query projection width: same invariant for wq cols = n_heads * head_dim.
        let sliced_wq = tensor("blocks.0.attn.wq").expect("layer 0 wq sliced");
        let sp1_q_proj = sliced_wq.shape[1] as u32;
        let sp2_q_proj = spec2.n_heads[0] * spec2.head_dim[0];
        assert_eq!(sp1_q_proj, sp2_q_proj,
                   "SP1 sliced wq cols {} must equal SP2 n_heads*head_dim = {}*{} = {}",
                   sp1_q_proj, spec2.n_heads[0], spec2.head_dim[0], sp2_q_proj);
    }
}
