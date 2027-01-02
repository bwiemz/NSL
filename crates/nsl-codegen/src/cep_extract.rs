//! CEP frontend — AST recognizer: canonical NSL transformer block -> ModelSpec / SearchAxes.

use std::collections::HashMap;

use nsl_ast::arena::AstArena;
use nsl_ast::decl::{Decorator, ModelDef, ModelMember};
use nsl_ast::expr::{Arg, ExprKind};
use nsl_ast::ExprId;
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::StmtKind;
use nsl_ast::types::TypeExprKind;
use nsl_ast::TypeExprId;
use nsl_ast::{Module, Symbol};

use crate::cep_oracle::{Activation, ModelSpec, NormType};
use crate::cep_rewrite::SearchAxes;
use crate::weight_aware::WeightMap;

/// Recognizer refusals — each names what was expected vs. what was found.
#[derive(Debug, Clone, PartialEq)]
pub enum CepExtractError {
    MissingStructure(String),
    UnrecognizedAttention { expected: String, found: String },
    UnresolvableBinding { dim: String, detail: String },
    UnknownFfnActivation { ffn_type: String },
    UnknownSearchAxis { axis: String },
    UnrecognizedActivation { name: String },
    UnrecognizedNorm { name: String },
    InvalidSpec(String),
}

impl std::fmt::Display for CepExtractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CepExtractError::MissingStructure(m) => write!(f, "CEP: cannot recognize model: {m}"),
            CepExtractError::UnrecognizedAttention { expected, found } => write!(
                f,
                "CEP: unrecognized attention\n  expected: {expected}\n  found:    {found}\n  (GPT-2 fused-QKV and stdlib Attention are a v2 recognizer broadening)"
            ),
            CepExtractError::UnresolvableBinding { dim, detail } => {
                write!(f, "CEP: cannot resolve {dim} to a concrete value: {detail}")
            }
            CepExtractError::UnknownFfnActivation { ffn_type } => {
                write!(
                    f,
                    "CEP: cannot determine activation for FFN type '{ffn_type}' (known: SwiGLUFFN)"
                )
            }
            CepExtractError::UnknownSearchAxis { axis } => {
                write!(
                    f,
                    "CEP: unknown @search axis '{axis}' (known: d_model, n_layers, n_heads, n_kv_heads, d_ff, activation, norm)"
                )
            }
            CepExtractError::UnrecognizedActivation { name } => {
                write!(
                    f,
                    "CEP: unrecognized activation '{name}' (known: relu, gelu, silu, swiglu)"
                )
            }
            CepExtractError::UnrecognizedNorm { name } => {
                write!(
                    f,
                    "CEP: unrecognized norm '{name}' (known: layernorm, layer_norm, ln, rmsnorm, rms_norm, rms)"
                )
            }
            CepExtractError::InvalidSpec(m) => write!(f, "CEP: extracted spec is invalid: {m}"),
        }
    }
}

pub struct BindingCtx {
    pub params: HashMap<String, i64>,
    pub consts: HashMap<String, i64>,
}

type Resolve<'a> = &'a dyn Fn(Symbol) -> String;

pub fn resolve_binding(
    arena: &AstArena,
    arg: ExprId,
    ctx: &BindingCtx,
    resolve: Resolve,
    dim: &str,
) -> Result<i64, CepExtractError> {
    match arena.expr_kind(arg) {
        ExprKind::IntLiteral(n) => Ok(*n),
        ExprKind::Ident(sym) => {
            let name = resolve(*sym);
            if let Some(v) = ctx.params.get(&name) {
                Ok(*v)
            } else if let Some(v) = ctx.consts.get(&name) {
                Ok(*v)
            } else {
                Err(CepExtractError::UnresolvableBinding {
                    dim: dim.to_string(),
                    detail: format!(
                        "identifier '{name}' is not a constructor parameter or const"
                    ),
                })
            }
        }
        _ => Err(CepExtractError::UnresolvableBinding {
            dim: dim.to_string(),
            detail: "expected an integer literal, const, or constructor parameter".to_string(),
        }),
    }
}

fn collect_models<'a>(
    module: &'a Module,
    resolve: Resolve,
) -> HashMap<String, (&'a ModelDef, &'a [Decorator])> {
    let arena = &module.arena;
    let mut out = HashMap::new();
    for &stmt_id in arena.stmts(module.stmts) {
        let (md, decos): (&ModelDef, &[Decorator]) = match arena.stmt_kind(stmt_id) {
            StmtKind::ModelDef(md) => (md, &[]),
            StmtKind::Decorated { decorators, stmt } => match arena.stmt_kind(*stmt) {
                StmtKind::ModelDef(md) => (md, arena.decorators(*decorators)),
                _ => continue,
            },
            _ => continue,
        };
        out.insert(resolve(md.name), (md, decos));
    }
    out
}

/// Extract `(name, &init.kind)` from a top-level const/let `VarDecl` whose
/// binding is a single identifier. Returns `None` for destructuring binds or
/// declarations with no value.
fn var_decl_name_and_init<'a>(
    arena: &'a AstArena,
    kind: &'a StmtKind,
    resolve: Resolve,
) -> Option<(String, &'a ExprKind)> {
    if let StmtKind::VarDecl { is_const, pattern, value, .. } = kind {
        if !is_const {
            return None;
        }
        if let PatternKind::Ident(sym) = arena.pattern_kind(*pattern)
            && let Some(init_expr) = value
        {
            return Some((resolve(*sym), arena.expr_kind(*init_expr)));
        }
    }
    None
}

/// Collect top-level `const NAME = <int>` declarations.
fn collect_int_consts(module: &Module, resolve: Resolve) -> HashMap<String, i64> {
    let arena = &module.arena;
    let mut consts = HashMap::new();
    for &stmt_id in arena.stmts(module.stmts) {
        if let Some((name, ExprKind::IntLiteral(n))) =
            var_decl_name_and_init(arena, arena.stmt_kind(stmt_id), resolve)
        {
            consts.insert(name, *n);
        }
    }
    consts
}

/// Read the simple named-type name from a TypeExpr.
/// `TypeExprKind::Named(Symbol)` is confirmed in crates/nsl-ast/src/types.rs:15.
fn named_type(arena: &AstArena, ty: TypeExprId, resolve: Resolve) -> Option<String> {
    if let TypeExprKind::Named(sym) = arena.type_kind(ty) {
        Some(resolve(*sym))
    } else {
        None
    }
}

fn as_call<'a>(arena: &'a AstArena, expr: ExprId, resolve: Resolve) -> Option<(String, &'a [Arg])> {
    if let ExprKind::Call { callee, args } = arena.expr_kind(expr)
        && let ExprKind::Ident(sym) = arena.expr_kind(*callee)
    {
        return Some((resolve(*sym), arena.args(*args)));
    }
    None
}

/// Recursively find the first ListLiteral of exactly `rank` integer literals.
fn first_int_list(arena: &AstArena, expr: ExprId, rank: usize) -> Option<Vec<i64>> {
    match arena.expr_kind(expr) {
        ExprKind::ListLiteral(items) if items.len as usize == rank => {
            let mut out = Vec::with_capacity(rank);
            for &it in arena.exprs(*items) {
                if let ExprKind::IntLiteral(n) = arena.expr_kind(it) {
                    out.push(*n);
                } else {
                    return None;
                }
            }
            Some(out)
        }
        ExprKind::BinaryOp { left, right, .. } => {
            first_int_list(arena, *left, rank).or_else(|| first_int_list(arena, *right, rank))
        }
        ExprKind::Call { args, .. } => arena
            .args(*args)
            .iter()
            .find_map(|a| first_int_list(arena, a.value, rank)),
        _ => None,
    }
}

fn ffn_activation(ffn_type: &str) -> Result<Activation, CepExtractError> {
    match ffn_type {
        "SwiGLUFFN" => Ok(Activation::SwiGlu),
        other => Err(CepExtractError::UnknownFfnActivation {
            ffn_type: other.to_string(),
        }),
    }
}

fn norm_type(name: &str) -> Option<NormType> {
    match name {
        "RMSNorm" => Some(NormType::RmsNorm),
        "LayerNorm" => Some(NormType::LayerNorm),
        _ => None,
    }
}

fn arg_missing(what: &'static str) -> impl Fn() -> CepExtractError {
    move || CepExtractError::MissingStructure(format!("missing constructor argument: {what}"))
}

/// Find the top-level model in source order: the first model that has a
/// `FixedArray`-typed `LayerDecl` field with a concrete initializer.
/// Within a model, a field named `"blocks"` is preferred; otherwise the
/// first such field is taken.  Returns `(model_def, element_type_name,
/// array_size, init_expr)`.
pub(crate) fn find_top_model<'a>(
    module: &'a Module,
    resolve: Resolve,
) -> Option<(&'a ModelDef, String, i64, ExprId)> {
    let arena = &module.arena;
    for &stmt_id in arena.stmts(module.stmts) {
        let md: &ModelDef = match arena.stmt_kind(stmt_id) {
            StmtKind::ModelDef(md) => md,
            StmtKind::Decorated { stmt, .. } => match arena.stmt_kind(*stmt) {
                StmtKind::ModelDef(md) => md,
                _ => continue,
            },
            _ => continue,
        };

        // Scan fields: collect FixedArray candidates, preferring "blocks".
        let mut preferred: Option<(String, i64, ExprId)> = None; // field named "blocks"
        let mut fallback: Option<(String, i64, ExprId)> = None; // first FixedArray field

        for member in arena.model_members(md.members) {
            let ModelMember::LayerDecl { name, type_ann, init, .. } = member else {
                continue;
            };
            let TypeExprKind::FixedArray { element_type, size } = arena.type_kind(*type_ann) else {
                continue;
            };
            let (Some(elem_name), Some(init_expr)) =
                (named_type(arena, *element_type, resolve), *init)
            else {
                continue;
            };
            if resolve(*name) == "blocks" {
                // Preferred field — take it immediately and stop scanning this model.
                preferred = Some((elem_name, *size, init_expr));
                break;
            } else if fallback.is_none() {
                fallback = Some((elem_name, *size, init_expr));
            }
        }

        if let Some((elem, size, init_expr)) = preferred.or(fallback) {
            return Some((md, elem, size, init_expr));
        }
    }
    None
}

pub fn extract_model_spec(module: &Module, resolve: Resolve) -> Result<ModelSpec, CepExtractError> {
    let arena = &module.arena;
    let models = collect_models(module, resolve);
    let consts = collect_int_consts(module, resolve);

    // 1. Find the top-level model: the first (in source order) model with a
    //    `blocks: [Block; N]`-style field, preferring a field named "blocks".
    let (top_md, block_type, n_layers_i, block_init) =
        find_top_model(module, resolve).ok_or_else(|| {
            CepExtractError::MissingStructure(
                "no top-level model with a `blocks: [Block; N]` field".to_string(),
            )
        })?;

    // Fix 2: guard non-positive n_layers before casting to u32.
    if n_layers_i <= 0 {
        return Err(CepExtractError::InvalidSpec(
            "n_layers must be positive".to_string(),
        ));
    }
    let n_layers = n_layers_i as u32;

    // 2. Resolve the block constructor's positional args into a BindingCtx.
    let (_call_name, block_args) = as_call(arena, block_init, resolve).ok_or_else(|| {
        CepExtractError::MissingStructure(format!(
            "`blocks` initializer is not a {block_type}(...) call"
        ))
    })?;
    let block_arg_ctx = BindingCtx { params: HashMap::new(), consts: consts.clone() };

    let (d_model, n_heads, n_kv_heads, head_dim, activation, d_ff, norm, ctx) =
        if block_type == "DecoderBlock" && !models.contains_key(&block_type) {
            // Imported stdlib `nsl.nn.decoder.DecoderBlock`:
            //   DecoderBlock(d_model, n_heads, n_kv_heads, head_dim, d_ff, dropout_p, n_layers)
            // Always uses GQAttention (QK-Norm GQA) + SwiGLUFFN + RMSNorm.
            let d_model = resolve_binding(
                arena,
                block_args.first().ok_or_else(arg_missing("DecoderBlock d_model"))?.value,
                &block_arg_ctx,
                resolve,
                "d_model",
            )? as u32;
            let n_heads = resolve_binding(
                arena,
                block_args.get(1).ok_or_else(arg_missing("DecoderBlock n_heads"))?.value,
                &block_arg_ctx,
                resolve,
                "n_heads",
            )? as u32;
            let n_kv_heads = resolve_binding(
                arena,
                block_args.get(2).ok_or_else(arg_missing("DecoderBlock n_kv_heads"))?.value,
                &block_arg_ctx,
                resolve,
                "n_kv_heads",
            )? as u32;
            if n_heads == 0 {
                return Err(CepExtractError::InvalidSpec("n_heads is 0".to_string()));
            }
            let head_dim = resolve_binding(
                arena,
                block_args.get(3).ok_or_else(arg_missing("DecoderBlock head_dim"))?.value,
                &block_arg_ctx,
                resolve,
                "head_dim",
            )? as u32;
            if head_dim == 0 {
                return Err(CepExtractError::InvalidSpec("head_dim is 0".to_string()));
            }
            let d_ff = resolve_binding(
                arena,
                block_args.get(4).ok_or_else(arg_missing("DecoderBlock d_ff"))?.value,
                &block_arg_ctx,
                resolve,
                "d_ff",
            )? as u32;
            (
                d_model,
                n_heads,
                n_kv_heads,
                head_dim,
                Activation::SwiGlu,
                d_ff,
                NormType::RmsNorm,
                BindingCtx { params: HashMap::new(), consts },
            )
        } else {
            let (block_md, _) = models.get(&block_type).ok_or_else(|| {
                CepExtractError::MissingStructure(format!(
                    "block type '{block_type}' is not defined in the module"
                ))
            })?;
            let mut params = HashMap::new();
            for (i, param) in arena.params(block_md.params).iter().enumerate() {
                if let Some(arg) = block_args.get(i)
                    && let Ok(v) = resolve_binding(
                        arena,
                        arg.value,
                        &block_arg_ctx,
                        resolve,
                        "block-param",
                    )
                {
                    params.insert(resolve(param.name), v);
                }
            }
            let ctx = BindingCtx { params, consts };

            // 3. Read attention (GroupedQueryAttention / GQAttention) + FFN + norm from the block.
            let mut attn: Option<Vec<Arg>> = None;
            let mut ffn: Option<(String, Vec<Arg>)> = None;
            let mut norm: Option<NormType> = None;
            for member in arena.model_members(block_md.members) {
                let ModelMember::LayerDecl { type_ann, init, .. } = member else {
                    continue;
                };
                let tname = named_type(arena, *type_ann, resolve);
                if let Some(init_expr) = init
                    && let Some((call_name, args)) = as_call(arena, *init_expr, resolve)
                {
                    if call_name == "GroupedQueryAttention" || call_name == "GQAttention" {
                        attn = Some(args.to_vec());
                    } else if ffn_activation(&call_name).is_ok() {
                        ffn = Some((call_name, args.to_vec()));
                    }
                }
                if let Some(t) = tname.as_deref().and_then(norm_type) {
                    norm.get_or_insert(t);
                }
            }

            let attn_args = attn.ok_or_else(|| {
                let found = arena
                    .model_members(block_md.members)
                    .iter()
                    .find_map(|m| {
                        let ModelMember::LayerDecl {
                            init: Some(init), ..
                        } = m
                        else {
                            return None;
                        };
                        as_call(arena, *init, resolve).map(|(n, _)| n)
                    })
                    .unwrap_or_else(|| "no constructor call".to_string());
                CepExtractError::UnrecognizedAttention {
                    expected: "GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout)".to_string(),
                    found: format!("attention field is `{found}(...)`, not GroupedQueryAttention"),
                }
            })?;

            let d_model = resolve_binding(
                arena,
                attn_args
                    .first()
                    .ok_or_else(arg_missing("GQA d_model"))?
                    .value,
                &ctx,
                resolve,
                "d_model",
            )? as u32;
            let n_heads = resolve_binding(
                arena,
                attn_args
                    .get(1)
                    .ok_or_else(arg_missing("GQA n_heads"))?
                    .value,
                &ctx,
                resolve,
                "n_heads",
            )? as u32;
            let n_kv_heads = resolve_binding(
                arena,
                attn_args
                    .get(2)
                    .ok_or_else(arg_missing("GQA n_kv_heads"))?
                    .value,
                &ctx,
                resolve,
                "n_kv_heads",
            )? as u32;
            if n_heads == 0 {
                return Err(CepExtractError::InvalidSpec("n_heads is 0".to_string()));
            }
            let head_dim = resolve_binding(
                arena,
                attn_args
                    .get(3)
                    .ok_or_else(arg_missing("GQA head_dim"))?
                    .value,
                &ctx,
                resolve,
                "head_dim",
            )? as u32;
            if head_dim == 0 {
                return Err(CepExtractError::InvalidSpec("head_dim is 0".to_string()));
            }

            let (ffn_type, ffn_args) = ffn.ok_or_else(|| {
                CepExtractError::MissingStructure(
                    "no recognized FFN field in the block (expected SwiGLUFFN(...))".to_string(),
                )
            })?;
            let activation = ffn_activation(&ffn_type)?;
            let d_ff = resolve_binding(
                arena,
                ffn_args
                    .get(1)
                    .ok_or_else(arg_missing("FFN d_ff"))?
                    .value,
                &ctx,
                resolve,
                "d_ff",
            )? as u32;

            let norm = norm.unwrap_or(NormType::RmsNorm);
            (d_model, n_heads, n_kv_heads, head_dim, activation, d_ff, norm, ctx)
        };

    // 4. Embedding: first 2-int ListLiteral on an Embedding-role field.
    let mut vocab = None;
    let mut embed_field = None;
    for member in arena.model_members(top_md.members) {
        let ModelMember::LayerDecl {
            name,
            init: Some(init),
            ..
        } = member
        else {
            continue;
        };
        if crate::wggo_graph::infer_role(&resolve(*name))
            == crate::wggo_graph::LayerRole::Embedding
            && let Some(shape) = first_int_list(arena, *init, 2)
        {
            vocab = Some(shape[0] as u32);
            embed_field = Some(*name);
            break;
        }
    }
    let vocab = vocab.ok_or_else(|| {
        CepExtractError::MissingStructure(
            "no embedding tensor (a 2-D `embed`/`embedding` field) found".to_string(),
        )
    })?;

    // 5. Output head. The shipped models reuse the embedding
    //    (`x @ self.embed.transpose(0, 1)`) and declare no second matrix. A
    //    separate head shows up as another top-level field shaped
    //    `[d_model, vocab]` or `[vocab, d_model]`; only then is it counted.
    let tied_lm_head = !arena.model_members(top_md.members).iter().any(|member| {
        let ModelMember::LayerDecl { name, init: Some(init), .. } = member else {
            return false;
        };
        if Some(*name) == embed_field {
            return false;
        }
        first_int_list(arena, *init, 2).is_some_and(|shape| {
            let (a, b) = (shape[0], shape[1]);
            (a == vocab as i64 && b == d_model as i64) || (a == d_model as i64 && b == vocab as i64)
        })
    });

    let max_seq = ctx
        .consts
        .get("MAX_SEQ_LEN")
        .copied()
        .unwrap_or(2048) as u32;

    let spec = ModelSpec {
        d_model,
        n_layers,
        n_heads: vec![n_heads; n_layers as usize],
        n_kv_heads: vec![n_kv_heads; n_layers as usize],
        head_dim: vec![head_dim; n_layers as usize],
        d_ff: vec![d_ff; n_layers as usize],
        vocab,
        max_seq,
        // The source does not say what batch or precision the model will
        // run at. One sequence of f32 values is what an NSL model is unless
        // told otherwise; callers that know better (a weights file states
        // its dtype) overwrite these, and every report prints them.
        batch: 1,
        activation,
        norm,
        dtype_bytes: 4,
        tied_lm_head,
    };
    spec.validate().map_err(CepExtractError::InvalidSpec)?;
    Ok(spec)
}

/// Collect every `@search(axis, [values])` decorator whose values are integer
/// literals.
fn collect_search_axes(module: &Module, resolve: Resolve) -> Vec<(String, Vec<u32>)> {
    let arena = &module.arena;
    let mut out = Vec::new();
    for &stmt_id in arena.stmts(module.stmts) {
        let StmtKind::Decorated { decorators, .. } = arena.stmt_kind(stmt_id) else { continue };
        for deco in arena.decorators(*decorators) {
            let names = arena.symbols(deco.name);
            if names.len() != 1 || resolve(names[0]) != "search" {
                continue;
            }
            let Some(args) = deco.args else { continue };
            let args = arena.args(args);
            let (Some(a0), Some(a1)) = (args.first(), args.get(1)) else { continue };
            let ExprKind::Ident(axis_sym) = arena.expr_kind(a0.value) else { continue };
            let ExprKind::ListLiteral(items) = arena.expr_kind(a1.value) else { continue };
            let mut values = Vec::new();
            for &it in arena.exprs(*items) {
                if let ExprKind::IntLiteral(n) = arena.expr_kind(it) {
                    values.push(*n as u32);
                }
            }
            if !values.is_empty() {
                out.push((resolve(*axis_sym), values));
            }
        }
    }
    out
}

/// Collect every `@search(axis, [values])` decorator whose values are string
/// literals or identifiers (used for categorical axes like `activation` / `norm`).
fn collect_search_string_axes(module: &Module, resolve: Resolve) -> Vec<(String, Vec<String>)> {
    let arena = &module.arena;
    let mut out = Vec::new();
    for &stmt_id in arena.stmts(module.stmts) {
        let StmtKind::Decorated { decorators, .. } = arena.stmt_kind(stmt_id) else { continue };
        for deco in arena.decorators(*decorators) {
            let names = arena.symbols(deco.name);
            if names.len() != 1 || resolve(names[0]) != "search" {
                continue;
            }
            let Some(args) = deco.args else { continue };
            let args = arena.args(args);
            let (Some(a0), Some(a1)) = (args.first(), args.get(1)) else { continue };
            let ExprKind::Ident(axis_sym) = arena.expr_kind(a0.value) else { continue };
            let ExprKind::ListLiteral(items) = arena.expr_kind(a1.value) else { continue };
            let mut values = Vec::new();
            for &it in arena.exprs(*items) {
                match arena.expr_kind(it) {
                    ExprKind::StringLiteral(s) => values.push(arena.str(*s).to_owned()),
                    ExprKind::Ident(sym) => values.push(resolve(*sym)),
                    _ => {}
                }
            }
            if !values.is_empty() {
                out.push((resolve(*axis_sym), values));
            }
        }
    }
    out
}

/// Parse an activation name string (from a `@search(activation, [...])` axis).
/// Case-insensitive: "SiLU", "silu", "SILU" all match.
fn parse_activation(name: &str) -> Result<Activation, CepExtractError> {
    match name.to_lowercase().as_str() {
        "relu" => Ok(Activation::Relu),
        "gelu" => Ok(Activation::Gelu),
        "silu" => Ok(Activation::SiLU),
        "swiglu" => Ok(Activation::SwiGlu),
        _ => Err(CepExtractError::UnrecognizedActivation { name: name.to_string() }),
    }
}

/// Parse a norm-type name string (from a `@search(norm, [...])` axis).
/// Case-insensitive: "RMSNorm", "rmsnorm", "rms_norm" all match.
fn parse_norm(name: &str) -> Result<NormType, CepExtractError> {
    match name.to_lowercase().as_str() {
        "layernorm" | "layer_norm" | "ln" => Ok(NormType::LayerNorm),
        "rmsnorm" | "rms_norm" | "rms" => Ok(NormType::RmsNorm),
        _ => Err(CepExtractError::UnrecognizedNorm { name: name.to_string() }),
    }
}

pub fn extract_search_axes(module: &Module, resolve: Resolve) -> Result<SearchAxes, CepExtractError> {
    let base = extract_model_spec(module, resolve)?;
    let mut axes = SearchAxes {
        d_model: vec![base.d_model],
        n_layers: vec![base.n_layers],
        n_heads: vec![base.n_heads[0]],
        n_kv_heads: vec![base.n_kv_heads[0]],
        d_ff: vec![base.d_ff[0]],
        activation: vec![base.activation],
        norm: vec![base.norm],
        vocab: base.vocab,
        head_dim: base.head_dim[0],
        max_seq: base.max_seq,
        batch: base.batch,
        dtype_bytes: base.dtype_bytes,
        tied_lm_head: base.tied_lm_head,
    };
    // Integer-valued axes (d_model, n_layers, n_heads, n_kv_heads, d_ff).
    for (axis, values) in collect_search_axes(module, resolve) {
        match axis.as_str() {
            "d_model" => axes.d_model = values,
            "n_layers" => axes.n_layers = values,
            "n_heads" => axes.n_heads = values,
            "n_kv_heads" => axes.n_kv_heads = values,
            "d_ff" => axes.d_ff = values,
            // Categorical axes are handled below via collect_search_string_axes;
            // ignore them here so we don't double-error.
            "activation" | "norm" | "norm_type" => {}
            other => return Err(CepExtractError::UnknownSearchAxis { axis: other.to_string() }),
        }
    }
    // String-valued categorical axes (activation, norm / norm_type).
    for (axis, values) in collect_search_string_axes(module, resolve) {
        match axis.as_str() {
            "activation" => {
                let parsed: Result<Vec<Activation>, _> =
                    values.iter().map(|s| parse_activation(s)).collect();
                axes.activation = parsed?;
            }
            "norm" | "norm_type" => {
                let parsed: Result<Vec<NormType>, _> =
                    values.iter().map(|s| parse_norm(s)).collect();
                axes.norm = parsed?;
            }
            // Numeric axes that slip through as string values are rejected — they
            // were already handled (or errored) in the integer-axis loop above.
            // Any other name is an unknown axis: typos like `actvation` must not
            // silently no-op, they must be reported.
            other => {
                return Err(CepExtractError::UnknownSearchAxis { axis: other.to_string() });
            }
        }
    }
    Ok(axes)
}

/// Mutual-consistency disagreement between AST-extracted dims and weight shapes.
/// Names the disagreement, not the culprit.
#[derive(Debug, Clone, PartialEq)]
pub struct CepCrossCheckError {
    pub tensor: String,
    pub expected: String,
    pub found: String,
}

impl std::fmt::Display for CepCrossCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CEP: model source and weights disagree\n  tensor:   {}\n  expected: {}\n  found:    {}\n  (cannot tell which side is wrong — check the model source AND the weights file)",
            self.tensor, self.expected, self.found
        )
    }
}

/// Cross-check the dims read from the source against the weights file: every
/// layer must have its four attention projections and three FFN matrices, in
/// NSL's `[in, out]` layout. Accepts both spellings of a layer's name
/// (`blocks[0].attn.wq`, as `model_save` writes it, and `blocks.0.attn.wq`).
/// The embedding is not checked (a vocabulary may be padded). Returns the
/// first disagreement.
pub fn cross_check_dims(
    spec: &ModelSpec,
    wm: &WeightMap,
    _resolve: Resolve,
) -> Result<(), CepCrossCheckError> {
    let index = crate::cep_weights::BlockIndex::build(wm).map_err(|e| CepCrossCheckError {
        tensor: "blocks[N].*".to_string(),
        expected: "each tensor stored once".to_string(),
        found: e,
    })?;
    if index.is_empty() {
        return Err(CepCrossCheckError {
            tensor: "blocks[0].attn.wq".to_string(),
            expected: "tensors named blocks[N].attn.* / blocks[N].ffn.* (or blocks.N.…)".to_string(),
            found: "no tensors matching the model's attention/FFN naming convention".to_string(),
        });
    }
    for l in 0..spec.n_layers as usize {
        // u64: the factors come from the model source.
        let q_proj = spec.n_heads[l] as u64 * spec.head_dim[l] as u64;
        let kv_proj = spec.n_kv_heads[l] as u64 * spec.head_dim[l] as u64;
        let d_ff = spec.d_ff[l] as u64;
        let dm = spec.d_model as u64;

        // (path inside the block, [rows, cols], what the shape means)
        let checks: [(&str, [u64; 2], String); 7] = [
            ("attn.wq", [dm, q_proj], format!("[d_model, n_heads·head_dim] = [{dm}, {q_proj}]")),
            ("attn.wk", [dm, kv_proj], format!("[d_model, n_kv_heads·head_dim] = [{dm}, {kv_proj}]")),
            ("attn.wv", [dm, kv_proj], format!("[d_model, n_kv_heads·head_dim] = [{dm}, {kv_proj}]")),
            ("attn.wo", [q_proj, dm], format!("[n_heads·head_dim, d_model] = [{q_proj}, {dm}]")),
            ("ffn.w_gate", [dm, d_ff], format!("[d_model, d_ff] = [{dm}, {d_ff}]")),
            ("ffn.w_up", [dm, d_ff], format!("[d_model, d_ff] = [{dm}, {d_ff}]")),
            ("ffn.w_down", [d_ff, dm], format!("[d_ff, d_model] = [{d_ff}, {dm}]")),
        ];
        for (rest, shape, label) in checks {
            let tensor = format!("blocks[{l}].{rest}");
            let Some(entry) = index.get(wm, l as u32, rest) else {
                return Err(CepCrossCheckError {
                    tensor,
                    expected: format!("{label} from GroupedQueryAttention/SwiGLUFFN args"),
                    found: "no such tensor in the weights file".to_string(),
                });
            };
            if entry.shape.iter().map(|&d| d as u64).ne(shape) {
                return Err(CepCrossCheckError {
                    tensor: entry.name.clone(),
                    expected: format!("{label} from GroupedQueryAttention/SwiGLUFFN args"),
                    found: format!("weight shape {:?}", entry.shape),
                });
            }
        }
    }
    Ok(())
}

/// The byte width of the model's weights as stored, read from the first
/// layer's query projection. `None` when that tensor is absent.
pub fn weights_dtype_bytes(wm: &WeightMap) -> Option<u32> {
    let index = crate::cep_weights::BlockIndex::build(wm).ok()?;
    index.get(wm, 0, "attn.wq").map(|e| e.dtype.byte_width() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cep_oracle::{Activation, NormType};
    use crate::weight_aware::WeightMap;

    // Write a minimal safetensors file with the given named f32 tensors (zero data).
    fn write_safetensors(path: &std::path::Path, tensors: &[(String, Vec<usize>)]) {
        use safetensors::tensor::TensorView;
        use safetensors::Dtype;
        use std::collections::HashMap as StdHashMap;
        let owned: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, s)| {
                let len: usize = s.iter().product();
                (n.clone(), s.clone(), vec![0u8; len * 4])
            })
            .collect();
        let views: StdHashMap<String, TensorView<'_>> = owned
            .iter()
            .map(|(n, s, d)| {
                (n.clone(), TensorView::new(Dtype::F32, s.clone(), d).unwrap())
            })
            .collect();
        let bytes = safetensors::tensor::serialize(&views, None).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn canonical_spec() -> ModelSpec {
        ModelSpec {
            d_model: 384,
            n_layers: 6,
            n_heads: vec![6; 6],
            n_kv_heads: vec![3; 6],
            head_dim: vec![64; 6],
            d_ff: vec![1024; 6],
            vocab: 4096,
            max_seq: 2048,
            batch: 1,
            activation: Activation::SwiGlu,
            norm: NormType::RmsNorm,
            dtype_bytes: 4, tied_lm_head: true,
        }
    }

    /// The seven weight tensors of each of the six layers, named as a
    /// train-block checkpoint names them (`blocks.0.…`) or as `model_save`
    /// does (`blocks[0].…`).
    fn matching_tensors_named(bracket: bool) -> Vec<(String, Vec<usize>)> {
        let mut t = Vec::new();
        for l in 0..6 {
            let p = |rest: &str| {
                if bracket { format!("blocks[{l}].{rest}") } else { format!("blocks.{l}.{rest}") }
            };
            t.push((p("attn.wq"), vec![384, 384])); // [d_model, n_heads*head_dim]
            t.push((p("attn.wk"), vec![384, 192])); // [d_model, n_kv_heads*head_dim]
            t.push((p("attn.wv"), vec![384, 192]));
            t.push((p("attn.wo"), vec![384, 384])); // [n_heads*head_dim, d_model]
            t.push((p("ffn.w_gate"), vec![384, 1024]));
            t.push((p("ffn.w_up"), vec![384, 1024]));
            t.push((p("ffn.w_down"), vec![1024, 384]));
        }
        t.push(("embed".to_string(), vec![4224, 384])); // padded vocab — must NOT be flagged
        t
    }

    fn matching_tensors() -> Vec<(String, Vec<usize>)> {
        matching_tensors_named(false)
    }

    fn check(tensors: &[(String, Vec<usize>)]) -> Result<(), CepCrossCheckError> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.safetensors");
        write_safetensors(&path, tensors);
        let wm = WeightMap::load(&path).unwrap();
        let resolve = |_s: nsl_ast::Symbol| String::new();
        cross_check_dims(&canonical_spec(), &wm, &resolve)
    }

    /// `model_save` and `nsl export` write `blocks[0].attn.wq`.
    #[test]
    fn cross_check_accepts_model_save_names() {
        check(&matching_tensors_named(true)).expect("bracketed layer names are the toolchain's own");
    }

    #[test]
    fn cross_check_refuses_a_missing_tensor() {
        let mut t = matching_tensors();
        t.retain(|(n, _)| n != "blocks.3.attn.wo");
        let err = check(&t).unwrap_err();
        assert_eq!(err.tensor, "blocks[3].attn.wo");
        assert!(err.found.contains("no such tensor"), "{err}");
    }

    /// `[d_ff, d_model]` where NSL stores `w_gate` as `[d_model, d_ff]`: the
    /// right numbers on the wrong axes.
    #[test]
    fn cross_check_refuses_a_transposed_tensor() {
        let mut t = matching_tensors();
        let i = t.iter().position(|(n, _)| n == "blocks.0.ffn.w_gate").unwrap();
        t[i].1 = vec![1024, 384];
        let err = check(&t).unwrap_err();
        assert_eq!(err.tensor, "blocks.0.ffn.w_gate");
        assert!(err.expected.contains("[384, 1024]"), "{err}");
    }

    #[test]
    fn cross_check_refuses_weights_with_no_layer_tensors() {
        let err = check(&[("embed".to_string(), vec![4096, 384])]).unwrap_err();
        assert!(err.found.contains("no tensors matching"), "{err}");
    }

    #[test]
    fn cross_check_matching_weights_pass() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.safetensors");
        write_safetensors(&path, &matching_tensors());
        let wm = WeightMap::load(&path).unwrap();
        let resolve = |_s: nsl_ast::Symbol| String::new();
        assert!(cross_check_dims(&canonical_spec(), &wm, &resolve).is_ok());
    }

    #[test]
    fn cross_check_wrong_wq_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.safetensors");
        let mut t = matching_tensors();
        t[0].1 = vec![384, 768]; // blocks.0.attn.wq disagrees (768 != 384)
        write_safetensors(&path, &t);
        let wm = WeightMap::load(&path).unwrap();
        let resolve = |_s: nsl_ast::Symbol| String::new();
        let err = cross_check_dims(&canonical_spec(), &wm, &resolve).unwrap_err();
        assert_eq!(err.tensor, "blocks.0.attn.wq");
        assert!(err.to_string().contains("disagree"));
    }

    fn parse(src: &str) -> (nsl_ast::Module, nsl_lexer::Interner) {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _d) = nsl_lexer::tokenize(src, nsl_errors::FileId(0), &mut interner);
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        (parsed.module, interner)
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

    /// The canonical source has no second `[d_model, vocab]` matrix: the head
    /// reuses the embedding, and must not be counted again.
    #[test]
    fn a_model_without_a_head_matrix_has_a_tied_head() {
        let (module, interner) = parse(CANONICAL);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let spec = extract_model_spec(&module, &resolve).expect("recognized");
        assert!(spec.tied_lm_head);
        // embed 4096·384; six blocks of (2·384·384 + 2·384·192 + 3·384·1024 + 2·384); final norm.
        assert_eq!(spec.param_count(), 1_572_864 + 6 * 1_622_784 + 384);
    }

    #[test]
    fn a_separate_head_matrix_is_counted() {
        let src = CANONICAL.replace(
            "    norm: RMSNorm = RMSNorm(384)\n",
            "    norm: RMSNorm = RMSNorm(384)\n    lm_head: Tensor = randn([384, 4096])\n",
        );
        assert_ne!(src, CANONICAL);
        let (module, interner) = parse(&src);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let spec = extract_model_spec(&module, &resolve).expect("recognized");
        assert!(!spec.tied_lm_head);
        assert_eq!(spec.param_count(), 2 * 1_572_864 + 6 * 1_622_784 + 384);
    }

    #[test]
    fn extracts_canonical_modelspec() {
        let (module, interner) = parse(CANONICAL);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let spec = extract_model_spec(&module, &resolve).expect("recognized");
        assert_eq!(spec.d_model, 384);
        assert_eq!(spec.n_layers, 6);
        assert_eq!(spec.n_heads, vec![6; 6]);
        assert_eq!(spec.n_kv_heads, vec![3; 6]);
        assert_eq!(spec.head_dim, vec![64; 6]); // 384 / 6
        assert_eq!(spec.d_ff, vec![1024; 6]);
        assert_eq!(spec.vocab, 4096);
        assert_eq!(spec.activation, Activation::SwiGlu);
        assert_eq!(spec.norm, NormType::RmsNorm);
    }

    const HAND_ROLLED: &str = r#"
model ToyAttention:
    wq: Tensor = ones([32, 32])
    fn forward(self, x: Tensor) -> Tensor:
        return softmax(x @ self.wq)
model ToyNet:
    blocks: [ToyAttention; 4] = ToyAttention()
    embed: Tensor = randn([100, 32])
"#;

    const FUSED_QKV: &str = r#"
model GPT2Block(d_model: int, n_heads: int, d_ff: int):
    c_attn: Linear = Linear(d_model, 3 * d_model)
    ln1: LayerNorm = LayerNorm(d_model)
model GPT2:
    blocks: [GPT2Block; 4] = GPT2Block(768, 12, 3072)
    embed: Tensor = randn([50257, 768])
"#;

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

    const UNRESOLVABLE: &str = r#"
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float):
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, mystery, n_kv_heads, head_dim, dropout_p)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
    norm: RMSNorm = RMSNorm(d_model)
model BadNet:
    embed: Tensor = randn([1000, 256])
    blocks: [TransformerBlock; 2] = TransformerBlock(256, 8, 4, 32, 512, 0.1)
"#;

    #[test]
    fn refuses_hand_rolled_attention() {
        let (module, interner) = parse(HAND_ROLLED);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let err = extract_model_spec(&module, &resolve).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("GroupedQueryAttention") || msg.contains("FFN"), "got: {msg}");
    }

    #[test]
    fn refuses_fused_qkv() {
        let (module, interner) = parse(FUSED_QKV);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let err = extract_model_spec(&module, &resolve).unwrap_err();
        assert!(matches!(err, CepExtractError::UnrecognizedAttention { .. } | CepExtractError::MissingStructure(_)));
        assert!(err.to_string().contains("GroupedQueryAttention"));
    }

    #[test]
    fn resolves_const_bound_dims() {
        let (module, interner) = parse(CONST_BOUND);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let spec = extract_model_spec(&module, &resolve).expect("recognized");
        assert_eq!(spec.d_model, 256);
        assert_eq!(spec.n_heads, vec![8; 2]);
        assert_eq!(spec.n_kv_heads, vec![4; 2]);
        assert_eq!(spec.d_ff, vec![512; 2]);
        assert_eq!(spec.n_layers, 2);
    }

    #[test]
    fn refuses_unresolvable_binding() {
        let (module, interner) = parse(UNRESOLVABLE);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let err = extract_model_spec(&module, &resolve).unwrap_err();
        assert!(matches!(err, CepExtractError::UnresolvableBinding { .. }), "got: {err}");
    }

    const SEARCHABLE: &str = r#"
@cep_search(target = h100, objective = param_efficiency)
@search(d_model, [256, 384, 512])
@search(n_heads, [4, 6, 8])
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float):
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout_p)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
    norm: RMSNorm = RMSNorm(d_model)
model SearchNet:
    embed: Tensor = randn([4096, 384]) * full([1], 0.02)
    blocks: [TransformerBlock; 6] = TransformerBlock(384, 6, 3, 64, 1024, 0.1)
"#;

    #[test]
    fn extracts_search_axes() {
        let (module, interner) = parse(SEARCHABLE);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let axes = extract_search_axes(&module, &resolve).expect("axes");
        assert_eq!(axes.d_model, vec![256, 384, 512]);
        assert_eq!(axes.n_heads, vec![4, 6, 8]);
        // Un-searched axes default to the base spec's single value.
        assert_eq!(axes.n_kv_heads, vec![3]);
        assert_eq!(axes.d_ff, vec![1024]);
        assert_eq!(axes.n_layers, vec![6]);
        assert_eq!(axes.vocab, 4096);
    }

    #[test]
    fn refuses_unknown_search_axis() {
        let src = r#"
@search(bogus_axis, [1, 2, 3])
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float):
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout_p)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
    norm: RMSNorm = RMSNorm(d_model)
model AxNet:
    embed: Tensor = randn([1000, 256])
    blocks: [TransformerBlock; 2] = TransformerBlock(256, 8, 4, 32, 512, 0.1)
"#;
        let (module, interner) = parse(src);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let err = extract_search_axes(&module, &resolve).unwrap_err();
        assert!(matches!(err, CepExtractError::UnknownSearchAxis { .. }), "got: {err}");
    }

    // G17 — @search(activation, [...]) and @search(norm, [...]) axes.
    const ACTIVATION_NORM_SEARCHABLE: &str = r#"
@search(activation, ["silu", "swiglu"])
@search(norm, ["rmsnorm"])
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float):
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout_p)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
    norm: RMSNorm = RMSNorm(d_model)
model ActNormNet:
    embed: Tensor = randn([4096, 384]) * full([1], 0.02)
    blocks: [TransformerBlock; 6] = TransformerBlock(384, 6, 3, 64, 1024, 0.1)
"#;

    #[test]
    fn extracts_activation_and_norm_axes() {
        let (module, interner) = parse(ACTIVATION_NORM_SEARCHABLE);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let axes = extract_search_axes(&module, &resolve).expect("axes");
        // Both activation variants must be present.
        assert!(
            axes.activation.contains(&Activation::SiLU),
            "SiLU should be in activation axes: {:?}", axes.activation
        );
        assert!(
            axes.activation.contains(&Activation::SwiGlu),
            "SwiGlu should be in activation axes: {:?}", axes.activation
        );
        assert_eq!(axes.activation.len(), 2);
        // Norm axis.
        assert_eq!(axes.norm, vec![NormType::RmsNorm]);
    }

    // W2-2: unknown categorical @search axis must return UnknownSearchAxis (not silently no-op).
    #[test]
    fn extract_search_axes_rejects_unknown_string_axis() {
        // `@search(actvation, ["silu"])` — note the typo.  Must return UnknownSearchAxis.
        let src = r#"
@search(actvation, ["silu"])
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float):
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout_p)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
    norm: RMSNorm = RMSNorm(d_model)
model TypoAxisNet:
    embed: Tensor = randn([4096, 384]) * full([1], 0.02)
    blocks: [TransformerBlock; 6] = TransformerBlock(384, 6, 3, 64, 1024, 0.1)
"#;
        let (module, interner) = parse(src);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let err = extract_search_axes(&module, &resolve).unwrap_err();
        assert!(
            matches!(err, CepExtractError::UnknownSearchAxis { .. }),
            "expected UnknownSearchAxis for typo 'actvation', got: {err:?}"
        );
    }

    #[test]
    fn unrecognized_activation_returns_error() {
        let src = r#"
@search(activation, ["bogus_act"])
model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float):
    wq: Tensor = randn([d_model, d_model])
model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float):
    w_gate: Tensor = randn([d_model, d_ff])
model TransformerBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float):
    attn: GroupedQueryAttention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, head_dim, dropout_p)
    ffn: SwiGLUFFN = SwiGLUFFN(d_model, d_ff, dropout_p)
    norm: RMSNorm = RMSNorm(d_model)
model BadActNet:
    embed: Tensor = randn([4096, 384]) * full([1], 0.02)
    blocks: [TransformerBlock; 6] = TransformerBlock(384, 6, 3, 64, 1024, 0.1)
"#;
        let (module, interner) = parse(src);
        let resolve = |s: nsl_ast::Symbol| interner.resolve(s.0).unwrap_or("").to_string();
        let err = extract_search_axes(&module, &resolve).unwrap_err();
        assert!(
            matches!(err, CepExtractError::UnrecognizedActivation { .. }),
            "got: {err}"
        );
    }
}
