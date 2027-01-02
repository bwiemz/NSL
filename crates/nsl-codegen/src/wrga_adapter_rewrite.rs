//! WRGA Milestone B.2.1 Tasks 3+4: LoRA / IA³ / GatedLoRA forward-pass AST rewrite.
//!
//! Walks each model-method body and replaces every matmul whose right
//! operand is an adapted weight — `x @ self.W`, or `x @ self.W.transpose(0,
//! 1)` as the standard library's `Linear` writes it — with the
//! adapter-specific rewritten expression (`M` below is that matmul,
//! unchanged):
//!
//! ```text
//! LoRA:       M + ((x @ self.lora_A_<site>) @ self.lora_B_<site>) * (alpha / rank)
//! IA³:        M * self.ia3_scale_<site>
//! GatedLoRA:  M + sigmoid(self.gate_<site>)
//!                 * ((x @ self.lora_A_<site>) @ self.lora_B_<site>)
//!                 * (alpha / rank)
//! ```
//!
//! `lora_A` is `[in, rank]` and `lora_B` is `[rank, out]` for both forms; the
//! form only decides which axis of `W` is `in` (see
//! [`crate::wrga_adapter_inject::WeightUse`]).
//!
//! # Risk #6 — Step-0 invariant for GatedLoRA (LOAD-BEARING)
//!
//! `gate_<site>` is initialized to zeros, and `sigmoid(0) == 0.5` — NOT 0.
//! The gate is HALF-OPEN at step 0. Base-model equivalence at step 0
//! depends ENTIRELY on `lora_B = 0` zeroing the entire adapter contribution.
//! A refactor that changes `lora_B`'s init without simultaneously changing
//! the gate's init (or vice versa) will silently break the equivalence
//! invariant. Task 5 Build 4 is the load-bearing runtime assertion.
//!
//! Synthesized `MemberAccess` nodes use a sentinel `Symbol` (reusing the
//! original `W` field's Symbol) paired with an override entry in
//! `Compiler::synth_member_names` keyed by the synthesized node's
//! `NodeId`. `compile_member_access` consults this override map first
//! before falling back to `resolve_sym`. This avoids the need for mutable
//! interner access during codegen.

use std::collections::HashMap;

use nsl_ast::arena::AstArena;
use nsl_ast::expr::{Arg, ExprKind, FStringPart, MatchArm, SubscriptKind};
use nsl_ast::ExprId;
use nsl_ast::operator::BinOp;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::{StmtId, StmtSlice};
use nsl_ast::{NodeId, Symbol};

use crate::wrga_adapter_inject::{AdapterSite, WeightUse};
use crate::AdapterKind;

/// How often a model's methods use one weight field in each matmul form an
/// adapter can attach to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WeightUseCounts {
    /// `x @ self.w`
    pub direct: usize,
    /// `x @ self.w.transpose(0, 1)`
    pub transposed: usize,
}

/// Context for a single model-method rewrite pass.
pub struct RewriteContext<'a> {
    /// Sites targeting THIS model (already filtered by target_model).
    pub sites: Vec<&'a AdapterSite>,
    /// Map from the original `W` field name to its interned `Symbol`, so
    /// synthesized `MemberAccess` nodes can reuse a valid sentinel Symbol.
    /// The actual string resolution at codegen time comes from
    /// `synth_member_names`.
    pub field_symbols: HashMap<String, Symbol>,
    /// Function used to mint a fresh `NodeId` for each synthesized node.
    /// `NodeId::next()` is the default; tests may override.
    /// Populated via closure for flexibility, but we default to `NodeId::next`.
    /// Overrides from the rewrite are accumulated here so the caller can
    /// apply them to `Compiler::synth_member_names`.
    pub synth_overrides: HashMap<NodeId, String>,
    /// Resolved `self` symbol from the enclosing method, used to verify that
    /// `MemberAccess { object: Ident(self_sym), .. }` patterns are actually
    /// `self`-rooted.
    pub self_sym: Option<Symbol>,
    /// B.3 Task 4: CUDA sm version resolved from the compile target.
    /// `None` when the target is plain `cuda` (no sm pinned) or non-CUDA.
    /// The fused single-FFI rewrite path activates only when this is
    /// `Some(sm)` with `sm >= 80`.
    pub target_sm: Option<u32>,
    /// B.3 Task 4: overrides emitted for synthesized `ExprKind::Call`
    /// callees.  Keyed by the callee Ident's `NodeId`; value is the real
    /// FFI name the codegen should dispatch to.  Mirrors `synth_overrides`
    /// but for call sites, not member accesses.
    pub synth_call_overrides: HashMap<NodeId, String>,
    /// B.3 Task 5: deterministic ordering of fused PTX kernel keys, used
    /// to assign a stable `kernel_handle` index per call site.  Sorted by
    /// `(m, n, k, rank, target_sm)`.  Empty when the prescan didn't
    /// populate `Compiler::fused_ptx_kernels` (e.g. non-sm_80 target).
    pub fused_kernel_order: Vec<crate::wrga_fused_ptx::LoraKernelKey>,
    /// B.3.1 Task 5.0.c: parallel ordering for GatedLoRA kernels.
    /// GatedLoRA handles = `fused_kernel_order.len() + position_in_this_vec`.
    /// Sorted by the same key tuple as `fused_kernel_order`.
    pub fused_gatedlora_kernel_order: Vec<crate::wrga_fused_ptx::LoraKernelKey>,
    /// The same for IA³ kernels (keyed with `rank = 0`); their handles
    /// follow the gated-LoRA ones.
    pub fused_ia3_kernel_order: Vec<crate::wrga_fused_ptx::LoraKernelKey>,
    /// The interned `transpose`, when the program mentions it at all: what
    /// lets the matcher recognise `self.W.transpose(0, 1)`.
    pub transpose_sym: Option<Symbol>,
    /// Probe mode: count the matmuls on each field in `use_counts` and
    /// rewrite nothing. A site matches in either form.
    pub probe: bool,
    /// Matmuls seen per target field, by form.
    pub use_counts: HashMap<String, WeightUseCounts>,
    /// `(old_node_id, new_node_id)` pairs emitted by `rewrite_expr` so `Compiler::type_overrides`
    /// preserves semantic types on freshly allocated expressions.
    pub copied_node_types: Vec<(NodeId, NodeId)>,
}

impl<'a> RewriteContext<'a> {
    pub fn new(sites: Vec<&'a AdapterSite>) -> Self {
        Self {
            sites,
            field_symbols: HashMap::new(),
            synth_overrides: HashMap::new(),
            self_sym: None,
            target_sm: None,
            synth_call_overrides: HashMap::new(),
            fused_kernel_order: Vec::new(),
            fused_gatedlora_kernel_order: Vec::new(),
            fused_ia3_kernel_order: Vec::new(),
            transpose_sym: None,
            probe: false,
            use_counts: HashMap::new(),
            copied_node_types: Vec::new(),
        }
    }
}

/// Count, over every method of `model_name`, the matmuls whose right operand
/// is `self.<field>` in each form an adapter can attach to.
///
/// This runs the rewrite's own matcher in probe mode, so "the adapter has a
/// place to attach" and "the rewrite attaches it" cannot disagree.
pub(crate) fn count_weight_uses(
    compiler: &crate::compiler::Compiler<'_>,
    model_name: &str,
    field: &str,
) -> WeightUseCounts {
    use nsl_ast::visitor::{walk_expr, Visitor};

    let Some(methods) = compiler.models.model_method_bodies.get(model_name) else {
        return WeightUseCounts::default();
    };
    let arena = compiler.model_arena(model_name);
    let probe_site = AdapterSite {
        site_id: String::new(),
        kind: AdapterKind::Lora,
        target_param: String::new(),
        rank: 1,
        alpha: 1,
        synthesized_fields: Vec::new(),
        input_dim: 0,
        output_dim: 0,
        target_model: model_name.to_string(),
        target_field: field.to_string(),
        weight_use: WeightUse::Direct,
        fusion_decision: None,
    };
    struct ProbeVisitor<'c> {
        ctx: RewriteContext<'c>,
    }
    impl Visitor for ProbeVisitor<'_> {
        fn visit_expr(&mut self, arena: &AstArena, expr_id: ExprId) {
            if matches!(arena.expr_kind(expr_id), ExprKind::Lambda { .. }) {
                return;
            }
            walk_expr(self, arena, expr_id);
            if let Some((site, _lhs, form)) = match_adapter_site(arena, expr_id, &self.ctx) {
                let counts = self
                    .ctx
                    .use_counts
                    .entry(site.target_field.clone())
                    .or_default();
                match form {
                    WeightUse::Direct => counts.direct += 1,
                    WeightUse::Transposed => counts.transposed += 1,
                }
            }
        }
    }
    let mut counts = WeightUseCounts::default();
    for fn_def in methods.values() {
        let mut ctx = RewriteContext::new(vec![&probe_site]);
        ctx.probe = true;
        fill_symbols(&mut ctx, compiler, model_name, fn_def);
        let mut visitor = ProbeVisitor { ctx };
        visitor.visit_block(arena, &fn_def.body);
        if let Some(c) = visitor.ctx.use_counts.get(field) {
            counts.direct += c.direct;
            counts.transposed += c.transposed;
        }
    }
    counts
}

/// Give `ctx` the symbols the matcher compares against: the method's `self`
/// parameter, the model's field names, `transpose`, and `sigmoid` (the
/// callee the gated-LoRA rewrite synthesizes).
fn fill_symbols(
    ctx: &mut RewriteContext<'_>,
    compiler: &crate::compiler::Compiler<'_>,
    model_name: &str,
    fn_def: &nsl_ast::decl::FnDef,
) {
    let arena = compiler.model_arena(model_name);
    ctx.self_sym = arena
        .params(fn_def.params)
        .iter()
        .find(|p| compiler.resolve_sym(p.name) == "self")
        .map(|p| p.name);
    // Every field of the model, whichever map knows it: nested models and
    // arrays (`model_field_types`), tensors with a literal shape
    // (`model_tensor_field_shapes`), and the struct layout, which has them
    // all, including a tensor whose shape comes from a constructor argument
    // and the fields of a model imported from another module.
    let mut names: Vec<String> = Vec::new();
    if let Some(m) = compiler.models.model_field_types.get(model_name) {
        names.extend(m.keys().cloned());
    }
    if let Some(m) = compiler.models.model_tensor_field_shapes.get(model_name) {
        names.extend(m.keys().cloned());
    }
    if let Some(layout) = compiler.types.struct_layouts.get(model_name) {
        names.extend(layout.fields.iter().map(|f| f.name.clone()));
    }
    for fname in names {
        if let Some(s) = compiler.interner.get(&fname) {
            ctx.field_symbols.insert(fname, nsl_ast::Symbol(s));
        }
    }
    ctx.transpose_sym = compiler.interner.get("transpose").map(nsl_ast::Symbol);
    // The gated-LoRA rewrite builds a `sigmoid(self.gate_<site>)` call and
    // takes the callee symbol from here; without it the fallback would be an
    // arbitrary field symbol and the call would name that field.
    if let Some(s) = compiler.interner.get("sigmoid") {
        ctx.field_symbols
            .insert("sigmoid".to_string(), nsl_ast::Symbol(s));
    }
}

/// Apply the adapter rewrite to a sequence of statements for a given model.
///
/// Shared between `compile_user_functions` (Cranelift path, see
/// `compiler/functions.rs`) and `wrga_prescan::rewrite_model_method_bodies_\
/// with_adapter_sites` (source-AD path, which re-rewrites
/// `compiler.models.model_method_bodies`). Using this single function
/// prevents drift between the two paths — they must see the same rewritten
/// AST or source-AD and Cranelift will diverge silently. See
/// `docs/superpowers/specs/2026-04-19-wrga-b32-option3-revised-design.md`
/// §4 for the rationale.
///
/// Preconditions: `compiler.adapter_sites` is populated (by
/// `prescan_adapter_sites_from_decorators` or the train-block WRGA pass).
/// The rewrite only fires when `adapter_sites` has at least one site with
/// `target_model == model_name`; otherwise returns the input stmts cloned
/// unchanged (cheap no-op).
///
/// Side effects: on a non-empty rewrite this inserts into
/// `compiler.synth_member_names` and `compiler.synth_call_names` so
/// downstream codegen can resolve the synthesized member accesses and call
/// callees.
pub fn rewrite_stmts_for_model(
    compiler: &mut crate::compiler::Compiler<'_>,
    model_name: &str,
    fn_def: &nsl_ast::decl::FnDef,
    stmts: StmtSlice,
) -> Vec<StmtId> {
    // B.2.1 Task 3: run the LoRA forward-pass AST rewrite over each
    // statement before lowering. Only active when adapter sites target
    // this model class.
    let sites_for_model: Vec<&crate::wrga_adapter_inject::AdapterSite> = compiler
        .bus
        .adapter_sites()
        .iter()
        .filter(|s| s.target_model == model_name)
        .collect();
    if sites_for_model.is_empty() {
        return compiler.model_arena(model_name).stmts(stmts).to_vec();
    }

    let mut ctx = RewriteContext::new(sites_for_model);
    // B.3 Task 4: expose the compile target's sm version so the rewrite
    // can choose between the fused single-FFI path and the B.2.1 unfused
    // triple.
    ctx.target_sm = compiler.target_sm();
    // B.3 Task 5: deterministic ordering of fused PTX kernel keys, used
    // by the rewrite to assign a stable per-site `kernel_handle`. Sort by
    // the full key tuple.
    let mut order: Vec<crate::wrga_fused_ptx::LoraKernelKey> =
        compiler.fused_ptx_kernels.keys().cloned().collect();
    order.sort_by_key(|k| (k.m, k.n, k.k, k.rank, k.target_sm));
    ctx.fused_kernel_order = order;
    // B.3.1 Task 5.0.c: build GatedLoRA kernel order from the parallel
    // map. Handles for GatedLoRA are assigned at lora_count + idx in this
    // vec.
    let mut gl_order: Vec<crate::wrga_fused_ptx::LoraKernelKey> = compiler
        .fused_gatedlora_ptx_kernels
        .keys()
        .cloned()
        .collect();
    gl_order.sort_by_key(|k| (k.m, k.n, k.k, k.rank, k.target_sm));
    ctx.fused_gatedlora_kernel_order = gl_order;
    let mut ia3_order: Vec<crate::wrga_fused_ptx::LoraKernelKey> =
        compiler.fused_ia3_ptx_kernels.keys().cloned().collect();
    ia3_order.sort_by_key(|k| (k.m, k.n, k.k, k.rank, k.target_sm));
    ctx.fused_ia3_kernel_order = ia3_order;
    fill_symbols(&mut ctx, compiler, model_name, fn_def);
    let arena = compiler.arena.to_mut();
    let stmt_ids: Vec<StmtId> = arena.stmts(stmts).to_vec();
    let out: Vec<StmtId> = stmt_ids
        .into_iter()
        .map(|s| rewrite_stmt(arena, s, &mut ctx))
        .collect();
    // Commit synth overrides to the compiler so compile_member_access
    // can resolve them.
    compiler.synth_member_names.extend(ctx.synth_overrides);
    // B.3 Task 4: commit fused-call callee overrides so expr_as_func_name
    // can resolve them.
    compiler.synth_call_names.extend(ctx.synth_call_overrides);
    for (old_id, new_id) in ctx.copied_node_types {
        if let Some(ty) = compiler
            .type_overrides
            .get(&old_id)
            .or_else(|| compiler.type_map.get(&old_id))
            .cloned()
        {
            compiler.type_overrides.insert(new_id, ty);
        }
    }
    out
}

/// Is the given expression the `self` reference, given the optional
/// known `self_sym` (from the method's `self` parameter)?
fn is_self_expr(arena: &AstArena, expr: ExprId, self_sym: Option<Symbol>) -> bool {
    match arena.expr_kind(expr) {
        ExprKind::SelfRef => true,
        ExprKind::Ident(sym) => match self_sym {
            Some(ss) => *sym == ss,
            None => false,
        },
        _ => false,
    }
}

/// An integer literal, with or without a leading minus.
fn int_literal(arena: &AstArena, expr: ExprId) -> Option<i64> {
    match arena.expr_kind(expr) {
        ExprKind::IntLiteral(n) => Some(*n),
        ExprKind::UnaryOp { op: nsl_ast::operator::UnaryOp::Neg, operand } => {
            match arena.expr_kind(*operand) {
                ExprKind::IntLiteral(n) => Some(-*n),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether `(a, b)` swaps the two axes of a 2-D tensor.
fn swaps_matrix_axes(a: i64, b: i64) -> bool {
    matches!((a, b), (0, 1) | (1, 0) | (-2, -1) | (-1, -2))
}

/// The weight operand of a matmul, when it is one an adapter can attach to:
/// `self.<field>` or `self.<field>.transpose(0, 1)`. Returns the field's
/// symbol and the form.
fn weight_operand(arena: &AstArena, mut right: ExprId, ctx: &RewriteContext<'_>) -> Option<(Symbol, WeightUse)> {
    while let ExprKind::Paren(inner) = arena.expr_kind(right) {
        right = *inner;
    }
    match arena.expr_kind(right) {
        ExprKind::MemberAccess { object, member } if is_self_expr(arena, *object, ctx.self_sym) => {
            Some((*member, WeightUse::Direct))
        }
        ExprKind::Call { callee, args } => {
            let ExprKind::MemberAccess { object, member } = arena.expr_kind(*callee) else {
                return None;
            };
            let args = arena.args(*args);
            if Some(*member) != ctx.transpose_sym || args.len() != 2 {
                return None;
            }
            if args.iter().any(|a| a.name.is_some()) {
                return None;
            }
            let (a, b) = (
                int_literal(arena, args[0].value)?,
                int_literal(arena, args[1].value)?,
            );
            if !swaps_matrix_axes(a, b) {
                return None;
            }
            match arena.expr_kind(*object) {
                ExprKind::MemberAccess { object: owner, member: field }
                    if is_self_expr(arena, *owner, ctx.self_sym) =>
                {
                    Some((*field, WeightUse::Transposed))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Attempt to match a `BinaryOp MatMul` whose right operand is the
/// `target_field` of an active adapter site (any kind) in `ctx`, in the form
/// the site was resolved for. On match, returns `(site, lhs_expr, form)`.
///
/// The matcher is shared across all adapter kinds; only the synthesized
/// replacement differs. In probe mode the site matches in either form.
pub fn match_adapter_site<'a>(
    arena: &AstArena,
    expr: ExprId,
    ctx: &'a RewriteContext<'a>,
) -> Option<(&'a AdapterSite, ExprId, WeightUse)> {
    let (left, right) = match arena.expr_kind(expr) {
        ExprKind::BinaryOp { left, op: BinOp::MatMul, right } => (*left, *right),
        _ => return None,
    };
    let (member, form) = weight_operand(arena, right, ctx)?;
    // Resolve member symbol to a string via the context's field_symbols
    // reverse lookup.
    let member_name = ctx
        .field_symbols
        .iter()
        .find_map(|(name, sym)| if *sym == member { Some(name.as_str()) } else { None })?;
    ctx.sites
        .iter()
        .find(|site| {
            site.target_field == member_name && (ctx.probe || site.weight_use == form)
        })
        .map(|site| (*site, left, form))
}

/// Build a `MemberAccess { self, <field>_name }` expression whose
/// resolution at codegen time will come from `synth_overrides`.
fn make_synth_member_access(
    arena: &mut AstArena,
    ctx: &mut RewriteContext<'_>,
    object_self: ExprId,
    field_name: &str,
    span: nsl_errors::Span,
    sentinel_sym: Symbol,
) -> ExprId {
    let expr_id = arena.alloc_expr(
        ExprKind::MemberAccess {
            object: object_self,
            member: sentinel_sym,
        },
        span,
    );
    let node_id = arena.expr_id(expr_id);
    ctx.synth_overrides
        .insert(node_id, field_name.to_string());
    expr_id
}

fn make_self_expr(arena: &mut AstArena, span: nsl_errors::Span) -> ExprId {
    arena.alloc_expr(ExprKind::SelfRef, span)
}

fn make_bin(arena: &mut AstArena, op: BinOp, left: ExprId, right: ExprId, span: nsl_errors::Span) -> ExprId {
    arena.alloc_expr(ExprKind::BinaryOp { left, op, right }, span)
}

fn make_float(arena: &mut AstArena, v: f64, span: nsl_errors::Span) -> ExprId {
    arena.alloc_expr(ExprKind::FloatLiteral(v), span)
}

/// Whether an adapter site may be rewritten to the fused single-FFI call.
///
/// Needs a pinned target of sm_80 or later AND `NSL_WRGA_FUSED_CUDA=1` in
/// the compiler's environment -- the same variable the runtime reads before
/// launching the synthesized kernel. A pinned target alone used to be
/// enough, which put every `--target sm_80`-style build on the fused call
/// and its adjoints with no opt-in. Those adjoints assume 2-D activations
/// (`dW = x^T @ dy` with no sum over leading dimensions), so any adapter on
/// a `[batch, seq, d]` activation produced gradients of the wrong shape and
/// aborted at the first optimizer step; and the kernel itself measured 15
/// to 67 times slower than the ordinary GEMMs (Appendix B, section B.6).
/// The unfused triple is correct for every rank.
pub(crate) fn fused_path_selected(target_sm: Option<u32>) -> bool {
    target_sm.is_some_and(|sm| sm >= 80)
        && std::env::var("NSL_WRGA_FUSED_CUDA").ok().as_deref() == Some("1")
}

/// B.3 Task 4: dispatch between the fused single-FFI path and the B.2.1
/// unfused triple based on the site's `fusion_decision` and target sm.
///
/// * Fused path: `site.fusion_decision == Some(EpilogueFusedLora)` AND
///   [`fused_path_selected`] → emit one Call to `nsl_adapter_fused_lora_matmul`.
/// * Unfused path (B.2.1): any other condition → emit the three-FFI
///   triple `x @ W + ((x @ A) @ B) * scale`.
///
/// Renamed from its B.2.1 name to preserve the dispatch seam; the
/// unfused body now lives in `synthesize_lora_unfused_triple`.
pub fn synthesize_lora_adapted(
    arena: &mut AstArena,
    original: ExprId,
    lhs: ExprId,
    site: &AdapterSite,
    ctx: &mut RewriteContext<'_>,
) -> ExprId {
    let is_fused = matches!(
        site.fusion_decision,
        Some(crate::wrga_fusion::FusionTarget::EpilogueFusedLora { .. })
    );
    let sm_ok = fused_path_selected(ctx.target_sm);
    if is_fused && sm_ok && lora_kernel_handle(site, ctx).is_some() {
        return synthesize_lora_fused_call(arena, original, lhs, site, ctx);
    }
    synthesize_lora_unfused_triple(arena, original, lhs, site, ctx)
}

/// The runtime handle of the fused LoRA kernel synthesized for `site`'s
/// shape, or `None` when there is none (the weight's shape is not a literal,
/// or this compile registered no kernel). A site without a kernel takes the
/// ordinary operations rather than a fused call that could only fall back.
fn lora_kernel_handle(site: &AdapterSite, ctx: &RewriteContext<'_>) -> Option<i64> {
    let rank = match &site.fusion_decision {
        Some(crate::wrga_fusion::FusionTarget::EpilogueFusedLora { rank }) => *rank as u32,
        _ => site.rank as u32,
    };
    let key = crate::wrga_fused_ptx::LoraKernelKey {
        m: 1,
        n: site.output_dim,
        k: site.input_dim,
        rank,
        target_sm: ctx.target_sm.unwrap_or(0),
    };
    ctx.fused_kernel_order
        .iter()
        .position(|k| k == &key)
        .map(|p| p as i64)
}

/// As [`lora_kernel_handle`], for gated LoRA. Its handles follow the LoRA
/// ones so the two kinds never share a handle for the same shape.
fn gatedlora_kernel_handle(site: &AdapterSite, ctx: &RewriteContext<'_>) -> Option<i64> {
    let rank = match &site.fusion_decision {
        Some(crate::wrga_fusion::FusionTarget::EpilogueFusedGatedLora { rank }) => *rank as u32,
        _ => site.rank as u32,
    };
    let key = crate::wrga_fused_ptx::LoraKernelKey {
        m: 1,
        n: site.output_dim,
        k: site.input_dim,
        rank,
        target_sm: ctx.target_sm.unwrap_or(0),
    };
    let lora_offset = ctx.fused_kernel_order.len() as i64;
    ctx.fused_gatedlora_kernel_order
        .iter()
        .position(|k| k == &key)
        .map(|p| lora_offset + p as i64)
}

/// B.3 Task 4: synthesize a single `Call` to `nsl_adapter_fused_lora_matmul`
/// with args `[lhs, self.W, self.lora_A_<site>, self.lora_B_<site>,
/// FloatLit(scale), IntLit(kernel_handle)]`.  The callee Ident carries a
/// sentinel Symbol; the real FFI name is stashed in
/// `ctx.synth_call_overrides` keyed by the callee's NodeId.
pub fn synthesize_lora_fused_call(
    arena: &mut AstArena,
    original: ExprId,
    lhs: ExprId,
    site: &AdapterSite,
    ctx: &mut RewriteContext<'_>,
) -> ExprId {
    let span = arena.expr_span(original);
    let sentinel = ctx
        .field_symbols
        .values()
        .next()
        .copied()
        .expect("RewriteContext must have at least one field symbol");

    // Recover `self.W` from the original `x @ self.W` matmul we're replacing.
    let self_w = match arena.expr_kind(original) {
        ExprKind::BinaryOp { right, .. } => *right,
        _ => {
            // Shouldn't happen — `match_adapter_site` guarantees a
            // matmul-shaped original.  Fall back to unfused to be safe.
            return synthesize_lora_unfused_triple(arena, original, lhs, site, ctx);
        }
    };

    let a_name = format!("lora_A_{}", site.site_id);
    let b_name = format!("lora_B_{}", site.site_id);
    let self_a = make_self_expr(arena, span);
    let ma_a = make_synth_member_access(arena, ctx, self_a, &a_name, span, sentinel);
    let self_b = make_self_expr(arena, span);
    let ma_b = make_synth_member_access(arena, ctx, self_b, &b_name, span, sentinel);

    let rank = site.rank.max(1) as f64;
    let alpha = site.alpha.max(1) as f64;
    let scale = alpha / rank;

    // -1 is unreachable from `synthesize_lora_adapted`, which takes this
    // path only for a site with a kernel; the runtime treats it as "no
    // kernel" and runs the ordinary operations.
    let kernel_handle: i64 = lora_kernel_handle(site, ctx).unwrap_or(-1);

    // Build the callee Ident with a sentinel symbol + override entry
    // pointing at the FFI name.
    let callee = arena.alloc_expr(ExprKind::Ident(sentinel), span);
    let callee_id = arena.expr_id(callee);
    ctx.synth_call_overrides
        .insert(callee_id, "nsl_adapter_fused_lora_matmul".to_string());

    let scale_lit = make_float(arena, scale, span);
    let kh_lit = arena.alloc_expr(ExprKind::IntLiteral(kernel_handle), span);
    let args = arena.alloc_args([
        Arg { name: None, value: lhs, span },
        Arg { name: None, value: self_w, span },
        Arg { name: None, value: ma_a, span },
        Arg { name: None, value: ma_b, span },
        Arg { name: None, value: scale_lit, span },
        Arg { name: None, value: kh_lit, span },
    ]);

    arena.alloc_expr(ExprKind::Call { callee, args }, span)
}

/// B.2.1's original body, preserved verbatim.  Synthesize
/// `original + ((lhs @ self.lora_A_<site>) @ self.lora_B_<site>) * scale`.
/// `original` is the already-recursively-rewritten `x @ self.W` matmul.
pub fn synthesize_lora_unfused_triple(
    arena: &mut AstArena,
    original: ExprId,
    lhs: ExprId,
    site: &AdapterSite,
    ctx: &mut RewriteContext<'_>,
) -> ExprId {
    let span = arena.expr_span(original);
    // Sentinel Symbol: reuse any Symbol from field_symbols (any arbitrary
    // interned symbol works — the override map overrides its resolution).
    let sentinel = ctx
        .field_symbols
        .values()
        .next()
        .copied()
        .expect("RewriteContext must have at least one field symbol");

    let a_name = format!("lora_A_{}", site.site_id);
    let b_name = format!("lora_B_{}", site.site_id);

    let self_a = make_self_expr(arena, span);
    let ma_a = make_synth_member_access(arena, ctx, self_a, &a_name, span, sentinel);
    let x_at_a = make_bin(arena, BinOp::MatMul, lhs, ma_a, span);

    let self_b = make_self_expr(arena, span);
    let ma_b = make_synth_member_access(arena, ctx, self_b, &b_name, span, sentinel);
    let xa_at_b = make_bin(arena, BinOp::MatMul, x_at_a, ma_b, span);

    let rank = site.rank.max(1) as f64;
    let alpha = site.alpha.max(1) as f64;
    let scale = alpha / rank;
    let scale_lit = make_float(arena, scale, span);
    let scaled = make_bin(arena, BinOp::Mul, xa_at_b, scale_lit, span);

    make_bin(arena, BinOp::Add, original, scaled, span)
}

/// Synthesize `(original) * self.ia3_scale_<site>`.
///
/// `original` is the already-recursively-rewritten `x @ self.W` matmul.
/// IA³ multiplies the matmul result elementwise by a per-output-channel
/// scale vector initialized to ones (base-model equivalent at step 0).
/// Broadcast semantics: matmul result has shape `[..., d_out]`, scale has
/// shape `[d_out]`, standard NSL tensor broadcasting applies.
pub fn synthesize_ia3_adapted(
    arena: &mut AstArena,
    original: ExprId,
    site: &AdapterSite,
    ctx: &mut RewriteContext<'_>,
) -> ExprId {
    let is_fused = matches!(
        site.fusion_decision,
        Some(crate::wrga_fusion::FusionTarget::ActivationFusedIa3)
    );
    let sm_ok = fused_path_selected(ctx.target_sm);
    if is_fused && sm_ok && ia3_kernel_handle(site, ctx).is_some() {
        return synthesize_ia3_fused_call(arena, original, site, ctx);
    }
    synthesize_ia3_unfused_mul(arena, original, site, ctx)
}

/// As [`lora_kernel_handle`], for IA³: its handles follow the LoRA and
/// gated-LoRA ones.
fn ia3_kernel_handle(site: &AdapterSite, ctx: &RewriteContext<'_>) -> Option<i64> {
    let key = crate::wrga_fused_ptx::LoraKernelKey {
        m: 1,
        n: site.output_dim,
        k: site.input_dim,
        rank: 0,
        target_sm: ctx.target_sm.unwrap_or(0),
    };
    let offset = (ctx.fused_kernel_order.len() + ctx.fused_gatedlora_kernel_order.len()) as i64;
    ctx.fused_ia3_kernel_order
        .iter()
        .position(|k| k == &key)
        .map(|p| offset + p as i64)
}

/// B.3 Task 4: single-Call fused IA³ entry —
/// `nsl_adapter_fused_ia3_matmul(x, self.W, self.ia3_scale_<site>, handle)`.
pub fn synthesize_ia3_fused_call(
    arena: &mut AstArena,
    original: ExprId,
    site: &AdapterSite,
    ctx: &mut RewriteContext<'_>,
) -> ExprId {
    let span = arena.expr_span(original);
    let sentinel = ctx
        .field_symbols
        .values()
        .next()
        .copied()
        .expect("RewriteContext must have at least one field symbol");

    let (lhs_expr, self_w) = match arena.expr_kind(original) {
        ExprKind::BinaryOp { left, right, .. } => (*left, *right),
        _ => return synthesize_ia3_unfused_mul(arena, original, site, ctx),
    };

    let scale_name = format!("ia3_scale_{}", site.site_id);
    let self_s = make_self_expr(arena, span);
    let ma_scale = make_synth_member_access(arena, ctx, self_s, &scale_name, span, sentinel);

    // -1 is unreachable from `synthesize_ia3_adapted`, which takes this path
    // only for a site with a kernel.
    let kernel_handle: i64 = ia3_kernel_handle(site, ctx).unwrap_or(-1);

    let callee = arena.alloc_expr(ExprKind::Ident(sentinel), span);
    let callee_id = arena.expr_id(callee);
    ctx.synth_call_overrides
        .insert(callee_id, "nsl_adapter_fused_ia3_matmul".to_string());

    let kh_lit = arena.alloc_expr(ExprKind::IntLiteral(kernel_handle), span);
    let args = arena.alloc_args([
        Arg { name: None, value: lhs_expr, span },
        Arg { name: None, value: self_w, span },
        Arg { name: None, value: ma_scale, span },
        Arg { name: None, value: kh_lit, span },
    ]);

    arena.alloc_expr(ExprKind::Call { callee, args }, span)
}

/// B.2.1's original IA³ body, preserved verbatim.
pub fn synthesize_ia3_unfused_mul(
    arena: &mut AstArena,
    original: ExprId,
    site: &AdapterSite,
    ctx: &mut RewriteContext<'_>,
) -> ExprId {
    let span = arena.expr_span(original);
    let sentinel = ctx
        .field_symbols
        .values()
        .next()
        .copied()
        .expect("RewriteContext must have at least one field symbol");

    let scale_name = format!("ia3_scale_{}", site.site_id);
    let self_s = make_self_expr(arena, span);
    let ma_scale = make_synth_member_access(arena, ctx, self_s, &scale_name, span, sentinel);

    make_bin(arena, BinOp::Mul, original, ma_scale, span)
}

/// B.3.1: synthesize a single `Call` to `nsl_adapter_fused_gatedlora_matmul`
/// with args `[lhs, self.W, self.lora_A_<site>, self.lora_B_<site>,
/// FloatLit(scale), self.gate_<site>, IntLit(kernel_handle)]`.
///
/// The callee Ident carries a sentinel Symbol; the real FFI name is stashed in
/// `ctx.synth_call_overrides` keyed by the callee's NodeId (same pattern as
/// `synthesize_lora_fused_call`).
///
/// `kernel_handle` is resolved by looking the kernel's `LoraKernelKey` up in
/// `ctx.fused_gatedlora_kernel_order` (offset past `ctx.fused_kernel_order` to
/// avoid colliding with LoRA handles of the same shape); it is `-1` when the
/// key is not registered.
pub fn synthesize_gatedlora_fused_call(
    arena: &mut AstArena,
    original: ExprId,
    lhs: ExprId,
    site: &AdapterSite,
    ctx: &mut RewriteContext<'_>,
) -> ExprId {
    let span = arena.expr_span(original);
    let sentinel = ctx
        .field_symbols
        .values()
        .next()
        .copied()
        .expect("RewriteContext must have at least one field symbol");

    // Recover `self.W` from the original `x @ self.W` matmul.
    let self_w = match arena.expr_kind(original) {
        ExprKind::BinaryOp { right, .. } => *right,
        _ => {
            // Shouldn't happen — match_adapter_site guarantees a
            // matmul-shaped original.  Fall back to unfused to be safe.
            return synthesize_gatedlora_unfused(arena, original, lhs, site, ctx);
        }
    };

    let a_name = format!("lora_A_{}", site.site_id);
    let b_name = format!("lora_B_{}", site.site_id);
    let g_name = format!("gate_{}", site.site_id);

    let self_a = make_self_expr(arena, span);
    let ma_a = make_synth_member_access(arena, ctx, self_a, &a_name, span, sentinel);
    let self_b = make_self_expr(arena, span);
    let ma_b = make_synth_member_access(arena, ctx, self_b, &b_name, span, sentinel);
    let self_g = make_self_expr(arena, span);
    let ma_g = make_synth_member_access(arena, ctx, self_g, &g_name, span, sentinel);

    let rank = site.rank.max(1) as f64;
    let alpha = site.alpha.max(1) as f64;
    let scale = alpha / rank;

    let kernel_handle: i64 = gatedlora_kernel_handle(site, ctx).unwrap_or(-1);

    let callee = arena.alloc_expr(ExprKind::Ident(sentinel), span);
    let callee_id = arena.expr_id(callee);
    ctx.synth_call_overrides
        .insert(callee_id, "nsl_adapter_fused_gatedlora_matmul".to_string());

    let scale_lit = make_float(arena, scale, span);
    let kh_lit = arena.alloc_expr(ExprKind::IntLiteral(kernel_handle), span);
    let args = arena.alloc_args([
        Arg { name: None, value: lhs, span },
        Arg { name: None, value: self_w, span },
        Arg { name: None, value: ma_a, span },
        Arg { name: None, value: ma_b, span },
        Arg { name: None, value: scale_lit, span },
        Arg { name: None, value: ma_g, span },
        Arg { name: None, value: kh_lit, span },
    ]);

    arena.alloc_expr(ExprKind::Call { callee, args }, span)
}

pub fn synthesize_gatedlora_adapted(
    arena: &mut AstArena,
    original: ExprId,
    lhs: ExprId,
    site: &AdapterSite,
    ctx: &mut RewriteContext<'_>,
) -> ExprId {
    // Fused-dispatch branch (B.3.1): mirror synthesize_lora_adapted's pattern.
    let is_fused = matches!(
        site.fusion_decision,
        Some(crate::wrga_fusion::FusionTarget::EpilogueFusedGatedLora { .. })
    );
    let sm_ok = fused_path_selected(ctx.target_sm);
    if is_fused && sm_ok && gatedlora_kernel_handle(site, ctx).is_some() {
        return synthesize_gatedlora_fused_call(arena, original, lhs, site, ctx);
    }
    synthesize_gatedlora_unfused(arena, original, lhs, site, ctx)
}

/// Unfused GatedLoRA body, preserved verbatim from B.3.
/// Synthesize
/// `original + sigmoid(self.gate_<site>) * ((x @ self.lora_A_<site>) @ self.lora_B_<site>) * scale`.
pub fn synthesize_gatedlora_unfused(
    arena: &mut AstArena,
    original: ExprId,
    lhs: ExprId,
    site: &AdapterSite,
    ctx: &mut RewriteContext<'_>,
) -> ExprId {
    let span = arena.expr_span(original);
    let sentinel = ctx
        .field_symbols
        .values()
        .next()
        .copied()
        .expect("RewriteContext must have at least one field symbol");

    let a_name = format!("lora_A_{}", site.site_id);
    let b_name = format!("lora_B_{}", site.site_id);
    let g_name = format!("gate_{}", site.site_id);

    // LoRA contribution: (x @ A) @ B
    let self_a = make_self_expr(arena, span);
    let ma_a = make_synth_member_access(arena, ctx, self_a, &a_name, span, sentinel);
    let x_at_a = make_bin(arena, BinOp::MatMul, lhs, ma_a, span);

    let self_b = make_self_expr(arena, span);
    let ma_b = make_synth_member_access(arena, ctx, self_b, &b_name, span, sentinel);
    let xa_at_b = make_bin(arena, BinOp::MatMul, x_at_a, ma_b, span);

    // sigmoid(self.gate_<site>)
    let self_g = make_self_expr(arena, span);
    let ma_g = make_synth_member_access(arena, ctx, self_g, &g_name, span, sentinel);
    let sigmoid_sym = ctx
        .field_symbols
        .values()
        .next()
        .copied()
        .expect("sentinel symbol required");
    let sigmoid_ident_sym = ctx
        .field_symbols
        .get("sigmoid")
        .copied()
        .unwrap_or(sigmoid_sym);
    let sigmoid_callee = arena.alloc_expr(ExprKind::Ident(sigmoid_ident_sym), span);
    let sigmoid_args = arena.alloc_args([Arg { name: None, value: ma_g, span }]);
    let sigmoid_call = arena.alloc_expr(
        ExprKind::Call {
            callee: sigmoid_callee,
            args: sigmoid_args,
        },
        span,
    );

    // sigmoid(gate) * ((x @ A) @ B)
    let gated = make_bin(arena, BinOp::Mul, sigmoid_call, xa_at_b, span);

    let rank = site.rank.max(1) as f64;
    let alpha = site.alpha.max(1) as f64;
    let scale = alpha / rank;
    let scale_lit = make_float(arena, scale, span);
    let scaled = make_bin(arena, BinOp::Mul, gated, scale_lit, span);

    make_bin(arena, BinOp::Add, original, scaled, span)
}

/// Post-order recursive walk. Recurses into children first, THEN checks
/// pattern and may replace the current node with a synthesized adapted
/// expression. This avoids re-visiting the synthesized output.
pub fn rewrite_expr(
    arena: &mut AstArena,
    expr_id: ExprId,
    ctx: &mut RewriteContext<'_>,
) -> ExprId {
    let span = arena.expr_span(expr_id);
    // Recurse into children first.
    let new_kind = match arena.expr_kind(expr_id).clone() {
        ExprKind::BinaryOp { left, op, right } => ExprKind::BinaryOp {
            left: rewrite_expr(arena, left, ctx),
            op,
            right: rewrite_expr(arena, right, ctx),
        },
        ExprKind::UnaryOp { op, operand } => ExprKind::UnaryOp {
            op,
            operand: rewrite_expr(arena, operand, ctx),
        },
        ExprKind::Pipe { left, right } => ExprKind::Pipe {
            left: rewrite_expr(arena, left, ctx),
            right: rewrite_expr(arena, right, ctx),
        },
        ExprKind::MemberAccess { object, member } => ExprKind::MemberAccess {
            object: rewrite_expr(arena, object, ctx),
            member,
        },
        ExprKind::Subscript { object, index } => ExprKind::Subscript {
            object: rewrite_expr(arena, object, ctx),
            index: rewrite_subscript(arena, index, ctx),
        },
        ExprKind::Call { callee, args } => {
            let callee = rewrite_expr(arena, callee, ctx);
            let old_args: Vec<Arg> = arena.args(args).to_vec();
            let new_args: Vec<Arg> = old_args
                .into_iter()
                .map(|a| Arg {
                    name: a.name,
                    value: rewrite_expr(arena, a.value, ctx),
                    span: a.span,
                })
                .collect();
            let args = arena.alloc_args(new_args);
            ExprKind::Call { callee, args }
        }
        ExprKind::ListLiteral(items) => {
            let old: Vec<ExprId> = arena.exprs(items).to_vec();
            let new_ids: Vec<ExprId> = old.into_iter().map(|e| rewrite_expr(arena, e, ctx)).collect();
            ExprKind::ListLiteral(arena.alloc_exprs(new_ids))
        }
        ExprKind::TupleLiteral(items) => {
            let old: Vec<ExprId> = arena.exprs(items).to_vec();
            let new_ids: Vec<ExprId> = old.into_iter().map(|e| rewrite_expr(arena, e, ctx)).collect();
            ExprKind::TupleLiteral(arena.alloc_exprs(new_ids))
        }
        ExprKind::DictLiteral(pairs) => {
            let old: Vec<(ExprId, ExprId)> = arena.pair_exprs(pairs).to_vec();
            let new_pairs: Vec<(ExprId, ExprId)> = old
                .into_iter()
                .map(|(k, v)| (rewrite_expr(arena, k, ctx), rewrite_expr(arena, v, ctx)))
                .collect();
            ExprKind::DictLiteral(arena.alloc_pair_exprs(new_pairs))
        }
        ExprKind::FString(parts) => {
            let old: Vec<FStringPart> = arena.fstring_parts(parts).to_vec();
            let new_parts: Vec<FStringPart> = old
                .into_iter()
                .map(|p| match p {
                    FStringPart::Text(t) => FStringPart::Text(t),
                    FStringPart::Spec(s) => FStringPart::Spec(s),
                    FStringPart::Expr(e) => FStringPart::Expr(rewrite_expr(arena, e, ctx)),
                })
                .collect();
            ExprKind::FString(arena.alloc_fstring_parts(new_parts))
        }
        ExprKind::Paren(inner) => ExprKind::Paren(rewrite_expr(arena, inner, ctx)),
        ExprKind::IfExpr { condition, then_expr, else_expr } => ExprKind::IfExpr {
            condition: rewrite_expr(arena, condition, ctx),
            then_expr: rewrite_expr(arena, then_expr, ctx),
            else_expr: rewrite_expr(arena, else_expr, ctx),
        },
        ExprKind::BlockExpr(block) => ExprKind::BlockExpr(rewrite_block(arena, block, ctx)),
        ExprKind::Range { start, end, inclusive } => ExprKind::Range {
            start: start.map(|e| rewrite_expr(arena, e, ctx)),
            end: end.map(|e| rewrite_expr(arena, e, ctx)),
            inclusive,
        },
        ExprKind::ListComp { element, generators } => {
            let element = rewrite_expr(arena, element, ctx);
            let old_gens = arena.comp_gens(generators).to_vec();
            let mut new_gens = Vec::with_capacity(old_gens.len());
            for mut g in old_gens {
                g.iterable = rewrite_expr(arena, g.iterable, ctx);
                let old_conds = arena.exprs(g.conditions).to_vec();
                let new_conds: Vec<ExprId> =
                    old_conds.into_iter().map(|c| rewrite_expr(arena, c, ctx)).collect();
                g.conditions = arena.alloc_exprs(new_conds);
                new_gens.push(g);
            }
            ExprKind::ListComp {
                element,
                generators: arena.alloc_comp_gens(new_gens),
            }
        }
        // Catch-all: leaf kinds (literals, idents, SelfRef, Error, Lambda body)
        other => other,
    };
    let old_id = arena.expr_id(expr_id);
    let rewritten = arena.alloc_expr(new_kind, span);
    let new_id = arena.expr_id(rewritten);
    ctx.copied_node_types.push((old_id, new_id));

    // Post-order pattern match on the rewritten node.
    if let Some((site, lhs, form)) = match_adapter_site(arena, rewritten, ctx) {
        // Clone the site handle before we mutate ctx.
        let site_copy: AdapterSite = site.clone();
        let counts = ctx
            .use_counts
            .entry(site_copy.target_field.clone())
            .or_default();
        match form {
            WeightUse::Direct => counts.direct += 1,
            WeightUse::Transposed => counts.transposed += 1,
        }
        if ctx.probe {
            return rewritten;
        }
        let synth = match site_copy.kind {
            AdapterKind::Lora => synthesize_lora_adapted(arena, rewritten, lhs, &site_copy, ctx),
            AdapterKind::Ia3 => synthesize_ia3_adapted(arena, rewritten, &site_copy, ctx),
            AdapterKind::GatedLora => {
                synthesize_gatedlora_adapted(arena, rewritten, lhs, &site_copy, ctx)
            }
        };
        let synth_id = arena.expr_id(synth);
        ctx.copied_node_types.push((old_id, synth_id));
        return synth;
    }

    rewritten
}

fn rewrite_subscript(
    arena: &mut AstArena,
    sub_id: nsl_ast::SubscriptId,
    ctx: &mut RewriteContext<'_>,
) -> nsl_ast::SubscriptId {
    let new_sub = match arena.subscript(sub_id).clone() {
        SubscriptKind::Index(e) => SubscriptKind::Index(rewrite_expr(arena, e, ctx)),
        SubscriptKind::Slice { lower, upper, step } => SubscriptKind::Slice {
            lower: lower.map(|e| rewrite_expr(arena, e, ctx)),
            upper: upper.map(|e| rewrite_expr(arena, e, ctx)),
            step: step.map(|e| rewrite_expr(arena, e, ctx)),
        },
        SubscriptKind::MultiDim(parts) => {
            let old = arena.subscript_slice(parts).to_vec();
            let new_parts: Vec<_> = old
                .into_iter()
                .map(|p| rewrite_subscript(arena, p, ctx))
                .collect();
            SubscriptKind::MultiDim(arena.alloc_subscripts(new_parts))
        }
    };
    arena.alloc_subscript(new_sub)
}

fn rewrite_block(arena: &mut AstArena, block: Block, ctx: &mut RewriteContext<'_>) -> Block {
    let old = arena.stmts(block.stmts).to_vec();
    let new_stmts: Vec<StmtId> = old.into_iter().map(|s| rewrite_stmt(arena, s, ctx)).collect();
    Block {
        stmts: arena.alloc_stmts(new_stmts),
        span: block.span,
    }
}

pub fn rewrite_stmt(
    arena: &mut AstArena,
    stmt_id: StmtId,
    ctx: &mut RewriteContext<'_>,
) -> StmtId {
    let span = arena.stmt_span(stmt_id);
    let kind = match arena.stmt_kind(stmt_id).clone() {
        StmtKind::Expr(e) => StmtKind::Expr(rewrite_expr(arena, e, ctx)),
        StmtKind::Return(opt) => StmtKind::Return(opt.map(|e| rewrite_expr(arena, e, ctx))),
        StmtKind::VarDecl { is_const, pattern, type_ann, value } => StmtKind::VarDecl {
            is_const,
            pattern,
            type_ann,
            value: value.map(|e| rewrite_expr(arena, e, ctx)),
        },
        StmtKind::Assign { target, op, value } => StmtKind::Assign {
            target: rewrite_expr(arena, target, ctx),
            op,
            value: rewrite_expr(arena, value, ctx),
        },
        StmtKind::If { condition, then_block, elif_clauses, else_block } => {
            let condition = rewrite_expr(arena, condition, ctx);
            let then_block = rewrite_block(arena, then_block, ctx);
            let old_elifs = arena.elifs(elif_clauses).to_vec();
            let new_elifs: Vec<_> = old_elifs
                .into_iter()
                .map(|(c, b)| (rewrite_expr(arena, c, ctx), rewrite_block(arena, b, ctx)))
                .collect();
            let elif_clauses = arena.alloc_elifs(new_elifs);
            let else_block = else_block.map(|b| rewrite_block(arena, b, ctx));
            StmtKind::If {
                condition,
                then_block,
                elif_clauses,
                else_block,
            }
        }
        StmtKind::For { pattern, iterable, body } => StmtKind::For {
            pattern,
            iterable: rewrite_expr(arena, iterable, ctx),
            body: rewrite_block(arena, body, ctx),
        },
        StmtKind::While { condition, body } => StmtKind::While {
            condition: rewrite_expr(arena, condition, ctx),
            body: rewrite_block(arena, body, ctx),
        },
        StmtKind::WhileLet { pattern, expr, body } => StmtKind::WhileLet {
            pattern,
            expr: rewrite_expr(arena, expr, ctx),
            body: rewrite_block(arena, body, ctx),
        },
        StmtKind::Match { subject, arms } => {
            let subject = rewrite_expr(arena, subject, ctx);
            let old_arms = arena.match_arms(arms).to_vec();
            let new_arms: Vec<MatchArm> = old_arms
                .into_iter()
                .map(|a| MatchArm {
                    pattern: a.pattern,
                    guard: a.guard.map(|g| rewrite_expr(arena, g, ctx)),
                    body: rewrite_block(arena, a.body, ctx),
                    span: a.span,
                })
                .collect();
            StmtKind::Match {
                subject,
                arms: arena.alloc_match_arms(new_arms),
            }
        }
        other => other,
    };
    arena.alloc_stmt(kind, span)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_errors::{BytePos, FileId, Span};
    use nsl_lexer::Interner;

    fn dummy_span() -> Span {
        Span::new(FileId(0), BytePos(0), BytePos(0))
    }

    fn mk_site(target_field: &str) -> AdapterSite {
        AdapterSite {
            site_id: format!("m_{}__lora", target_field),
            kind: AdapterKind::Lora,
            target_param: format!("m.{}", target_field),
            rank: 8,
            alpha: 16,
            synthesized_fields: vec![
                format!("lora_A_m_{}__lora", target_field),
                format!("lora_B_m_{}__lora", target_field),
            ],
            input_dim: 16,
            output_dim: 32,
            target_model: "Toy".to_string(),
            target_field: target_field.to_string(),
            weight_use: WeightUse::Direct,
            fusion_decision: None,
        }
    }

    fn ident(arena: &mut AstArena, sym: Symbol) -> ExprId {
        arena.alloc_expr(ExprKind::Ident(sym), dummy_span())
    }

    fn self_ref(arena: &mut AstArena) -> ExprId {
        arena.alloc_expr(ExprKind::SelfRef, dummy_span())
    }

    fn member(arena: &mut AstArena, object: ExprId, sym: Symbol) -> ExprId {
        arena.alloc_expr(ExprKind::MemberAccess { object, member: sym }, dummy_span())
    }

    fn bin(arena: &mut AstArena, left: ExprId, op: BinOp, right: ExprId) -> ExprId {
        arena.alloc_expr(ExprKind::BinaryOp { left, op, right }, dummy_span())
    }

    fn make_ctx<'a>(
        sites: Vec<&'a AdapterSite>,
        interner: &mut Interner,
        field_name: &str,
    ) -> (RewriteContext<'a>, Symbol) {
        let mut ctx = RewriteContext::new(sites);
        let w_sym: Symbol = interner.get_or_intern(field_name).into();
        ctx.field_symbols.insert(field_name.to_string(), w_sym);
        (ctx, w_sym)
    }

    fn mk_site_with_kind(target_field: &str, kind: AdapterKind) -> AdapterSite {
        let tag = match kind {
            AdapterKind::Lora => "lora",
            AdapterKind::Ia3 => "ia3",
            AdapterKind::GatedLora => "gatedlora",
        };
        AdapterSite {
            site_id: format!("m_{}__{}", target_field, tag),
            kind,
            target_param: format!("m.{}", target_field),
            rank: 8,
            alpha: 16,
            synthesized_fields: vec![],
            input_dim: 16,
            output_dim: 32,
            target_model: "Toy".to_string(),
            target_field: target_field.to_string(),
            weight_use: WeightUse::Direct,
            fusion_decision: None,
        }
    }

    #[test]
    fn ia3_rewrite_multiplies_matmul_result_by_scale() {
        let mut arena = AstArena::new();
        let site = mk_site_with_kind("w", AdapterKind::Ia3);
        let mut interner = Interner::new();
        let x_sym: Symbol = interner.get_or_intern("x").into();
        let (mut ctx, w_sym) = make_ctx(vec![&site], &mut interner, "w");

        let x = ident(&mut arena, x_sym);
        let s = self_ref(&mut arena);
        let sw = member(&mut arena, s, w_sym);
        let matmul = bin(&mut arena, x, BinOp::MatMul, sw);

        let out = rewrite_expr(&mut arena, matmul, &mut ctx);
        // Expected: (x @ self.w) * self.ia3_scale_<site>
        match arena.expr_kind(out) {
            ExprKind::BinaryOp { op: BinOp::Mul, left, right } => {
                // left: matmul x @ self.w
                match arena.expr_kind(*left) {
                    ExprKind::BinaryOp { op: BinOp::MatMul, .. } => {}
                    other => panic!("expected MatMul on left, got {:?}", other),
                }
                // right: MemberAccess (self, ia3_scale_<site>)
                match arena.expr_kind(*right) {
                    ExprKind::MemberAccess { .. } => {}
                    other => panic!("expected MemberAccess on right, got {:?}", other),
                }
            }
            other => panic!("expected top-level Mul for IA3, got {:?}", other),
        }
        // Exactly one synth override (ia3_scale_<site>).
        assert_eq!(ctx.synth_overrides.len(), 1);
        let name = ctx.synth_overrides.values().next().unwrap();
        assert!(name.starts_with("ia3_scale_"), "got {name}");
    }

    #[test]
    fn gatedlora_rewrite_adds_sigmoid_gate_times_lora_contrib() {
        // STEP-0 INVARIANT (keep this comment forever):
        //   `gate_<site>` is initialized to zeros. `sigmoid(0) == 0.5`, NOT 0.
        //   The gate is HALF-OPEN at step 0. Base-model equivalence at step 0
        //   depends ENTIRELY on `lora_B = 0`. A refactor that changes B's init
        //   without simultaneously changing the gate's init will silently break
        //   the equivalence invariant. Task 5 Build 4 is the load-bearing
        //   runtime assertion.
        let mut arena = AstArena::new();
        let site = mk_site_with_kind("w", AdapterKind::GatedLora);
        let mut interner = Interner::new();
        let x_sym: Symbol = interner.get_or_intern("x").into();
        let sig_sym: Symbol = interner.get_or_intern("sigmoid").into();
        let (mut ctx, w_sym) = make_ctx(vec![&site], &mut interner, "w");
        ctx.field_symbols.insert("sigmoid".to_string(), sig_sym);

        let x = ident(&mut arena, x_sym);
        let s = self_ref(&mut arena);
        let sw = member(&mut arena, s, w_sym);
        let matmul = bin(&mut arena, x, BinOp::MatMul, sw);

        let out = rewrite_expr(&mut arena, matmul, &mut ctx);
        // Top-level should be Add (original + scaled gated LoRA).
        match arena.expr_kind(out) {
            ExprKind::BinaryOp { op: BinOp::Add, left, right } => {
                // left: original matmul
                match arena.expr_kind(*left) {
                    ExprKind::BinaryOp { op: BinOp::MatMul, .. } => {}
                    other => panic!("expected original MatMul on left, got {:?}", other),
                }
                // right: Mul(..., scale_float)
                match arena.expr_kind(*right) {
                    ExprKind::BinaryOp { op: BinOp::Mul, left: inner_left, right: inner_right } => {
                        // inner_right must be a float literal (alpha/rank scale)
                        match arena.expr_kind(*inner_right) {
                            ExprKind::FloatLiteral(_) => {}
                            other => panic!("expected scale FloatLiteral, got {:?}", other),
                        }
                        // inner_left: Mul(sigmoid(gate), (x @ A) @ B)
                        match arena.expr_kind(*inner_left) {
                            ExprKind::BinaryOp {
                                op: BinOp::Mul,
                                left: gate_side,
                                right: lora_side,
                            } => {
                                // gate_side: sigmoid(self.gate_<site>)
                                match arena.expr_kind(*gate_side) {
                                    ExprKind::Call { .. } => {}
                                    other => panic!(
                                        "expected sigmoid Call, got {:?}",
                                        other
                                    ),
                                }
                                // lora_side: (x @ A) @ B
                                match arena.expr_kind(*lora_side) {
                                    ExprKind::BinaryOp { op: BinOp::MatMul, .. } => {}
                                    other => panic!(
                                        "expected LoRA chain MatMul, got {:?}",
                                        other
                                    ),
                                }
                            }
                            other => panic!("expected gated Mul, got {:?}", other),
                        }
                    }
                    other => panic!("expected scale Mul on right, got {:?}", other),
                }
            }
            other => panic!("expected top-level Add for GatedLoRA, got {:?}", other),
        }
        // Three synth overrides: lora_A_<site>, lora_B_<site>, gate_<site>.
        assert_eq!(ctx.synth_overrides.len(), 3);
        let names: Vec<&String> = ctx.synth_overrides.values().collect();
        assert!(names.iter().any(|n| n.starts_with("lora_A_")));
        assert!(names.iter().any(|n| n.starts_with("lora_B_")));
        assert!(names.iter().any(|n| n.starts_with("gate_")));
    }

    #[test]
    fn rewrite_expr_replaces_matching_matmul_with_scaled_sum() {
        let mut arena = AstArena::new();
        let site = mk_site("w");
        let mut interner = Interner::new();
        let x_sym: Symbol = interner.get_or_intern("x").into();
        let (mut ctx, w_sym) = make_ctx(vec![&site], &mut interner, "w");

        let x = ident(&mut arena, x_sym);
        let s = self_ref(&mut arena);
        let sw = member(&mut arena, s, w_sym);
        let matmul = bin(&mut arena, x, BinOp::MatMul, sw);

        let out = rewrite_expr(&mut arena, matmul, &mut ctx);
        // Output should be Add (scaled LoRA wrapper).
        match arena.expr_kind(out) {
            ExprKind::BinaryOp { op: BinOp::Add, .. } => {}
            other => panic!("expected Add wrapper, got {:?}", other),
        }
        // And we should have registered two synth overrides (A and B fields).
        assert_eq!(ctx.synth_overrides.len(), 2);
        let names: Vec<&String> = ctx.synth_overrides.values().collect();
        assert!(names.iter().any(|n| n.starts_with("lora_A_")));
        assert!(names.iter().any(|n| n.starts_with("lora_B_")));
    }
}
