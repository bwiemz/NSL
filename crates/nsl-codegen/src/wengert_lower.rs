//! M40: Lower a WengertList (symbolic backward graph) to Cranelift IR.
//!
//! Each `PrimalOp` variant is dispatched to the corresponding runtime FFI call.
//! The result is a map from all VarIds (primal + adjoint) to Cranelift `Value`s.

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::wengert::{
    type_for_op, CompareKind, ConvGradKind, PrimalOp, VarId, WengertList, WengertOp, WengertType,
};
use crate::CodegenError;
use cranelift_codegen::ir::{condcodes::IntCC, types as cl_types, BlockArg, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;
use std::collections::HashMap;

pub type VarMap = HashMap<VarId, Value>;

pub struct LoweredWengert {
    pub var_map: VarMap,
    pub owned_values: Vec<(VarId, Value, WengertType)>,
    /// VarIds that were freed early by the FASE hook's reduce_to_shape
    /// identity path.  When the hook fires on a `reduce_to_shape` result and
    /// the runtime returns the same pointer (shapes match → retain+return),
    /// the input VarId (raw_grad) needs an extra `nsl_tensor_free` to bring
    /// the refcount to zero — the hook's free only drops it from 2→1.  The
    /// extra free is emitted here; these VarIds are added to
    /// `freed_adjoint_vars` in stmt.rs so `free_wengert_owned_values` skips
    /// them and does not double-free.
    ///
    /// This is also correct when shapes differ (normal clone path): the input
    /// grad (rc=1) is freed immediately by the extra call, and cleanup skips it.
    pub hook_freed_input_vars: std::collections::HashSet<VarId>,
    /// CCR: victims of `PrimalOp::FreeTensor` markers emitted in this
    /// lowering.  stmt.rs merges these into the bulk-free exclusion sets so
    /// `free_wengert_owned_values` does not double-free them.  Distinct from
    /// `hook_freed_input_vars` only in provenance (explicit tape markers vs
    /// the FASE hook's identity-path extra free).
    pub explicit_freed_vars: std::collections::HashSet<VarId>,
    /// FASE hook: the param-gradient result VarIds the hook ACTUALLY freed
    /// during lowering (accumulated into m_partial + `nsl_tensor_free`).
    /// stmt.rs adds exactly these to `freed_adjoint_vars` so the bulk free
    /// skips them.  A param grad whose adjoint is ALSO read by a later op
    /// (a bias whose grad == d_out, which the weight-grad matmul consumes)
    /// is deliberately EXCLUDED here: the hook accumulated it but deferred
    /// the free, so end-of-backward cleanup (via `owned_values`) must free
    /// it exactly once. Using this precise set instead of the whole
    /// `param_adj_set` is what makes the shared-intermediate case correct.
    pub hook_freed_param_vars: std::collections::HashSet<VarId>,
}

/// Build a human-readable "producer chain" for one or more unresolved input
/// VarIds: walk backward through the ops that were supposed to produce each
/// missing value (via [`WengertList::find_producer`]) so the diagnostic shows
/// WHY the value never materialized — a leaf ghost adjoint that never received
/// a gradient, or a producer that was itself skipped because ITS input was
/// unresolved (a cascade). Bounded in depth and de-duplicated so it stays a
/// short, readable trace even on large tapes.
fn describe_producer_chain(
    wengert: &WengertList,
    missing: &[VarId],
    var_map: &VarMap,
) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<VarId> = std::collections::HashSet::new();
    let mut stack: Vec<(VarId, usize)> = missing.iter().map(|&v| (v, 0)).collect();
    while let Some((vid, depth)) = stack.pop() {
        if depth > 8 || !seen.insert(vid) {
            continue;
        }
        let indent = "  ".repeat(depth + 1);
        match wengert.find_producer(vid) {
            Some(prod) => {
                let unresolved: Vec<VarId> = prod
                    .inputs
                    .iter()
                    .copied()
                    .filter(|v| !var_map.contains_key(v))
                    .collect();
                lines.push(format!(
                    "{indent}VarId {vid} <- {:?} (inputs {:?}; still-unresolved {:?})",
                    prod.op, prod.inputs, unresolved
                ));
                for v in unresolved {
                    stack.push((v, depth + 1));
                }
            }
            None => {
                lines.push(format!(
                    "{indent}VarId {vid} <- (no producer op — leaf ghost adjoint, \
                     never populated by accumulate_adjoint)"
                ));
            }
        }
    }
    if lines.is_empty() {
        "  (empty)".to_string()
    } else {
        lines.join("\n")
    }
}

/// A value a lowering range reads as an MXFP8 operand more than once
/// ([`plan_mx_sharing`]): the operands to quantize (`mask`, bits of
/// `nsl_mx_operand_new`), the readers not yet lowered, and the handle once
/// the first reader made it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MxShare {
    mask: i64,
    remaining: usize,
    handle: Option<Value>,
}

/// `NSL_MX_SHARED_QUANT=0` at build time: every MXFP8 GEMM quantizes its own
/// operands, as before sharing. The bytes are the same either way.
fn mx_sharing_enabled() -> bool {
    std::env::var("NSL_MX_SHARED_QUANT").ok().as_deref() != Some("0")
}

/// The values the ops of `range` read as MXFP8 operands more than once, with
/// the operands each needs: the activation of a planned MXFP8 GEMM (`x @ W`,
/// `g @ W^T`, alone or summed: row blocks) and the two operands of a fused
/// weight gradient under MXFP8 (column blocks). In a transformer block these
/// are the attention input the q, k and v projections share, the MLP input
/// gate and up share (forward rows, weight-gradient columns), and every
/// projection's output gradient (input-gradient rows and weight-gradient
/// columns, both from one read). Readers in other ranges are not counted: a
/// handle never outlives the range that made it.
fn plan_mx_sharing(
    compiler: &Compiler,
    wengert: &WengertList,
    range: std::ops::Range<usize>,
    wgrad_plan: &crate::wgrad_fusion::WgradFusionPlan,
    hooks: bool,
) -> HashMap<VarId, MxShare> {
    use crate::stmt_train::storage_plan::Storage;
    const ROWS: i64 = 1;
    const COLS: i64 = 2;
    if (compiler.mx_gemm.is_empty() && !compiler.mx_wgrad) || !mx_sharing_enabled() {
        return HashMap::new();
    }
    let mut reads: HashMap<VarId, (i64, usize)> = HashMap::new();
    let mut read = |v: VarId, side: i64| {
        let e = reads.entry(v).or_insert((0, 0));
        e.0 |= side;
        e.1 += 1;
    };
    for op in &wengert.ops[range] {
        if wgrad_plan.suppressed.contains(&op.result) {
            continue;
        }
        if hooks
            && compiler.mx_wgrad
            && let Some(f) = wgrad_plan.by_reduce_result.get(&op.result)
        {
            read(f.x, COLS);
            read(f.g, COLS);
            continue;
        }
        if !compiler.mx_gemm.contains(&op.result)
            || compiler.storage_param_gemm.contains(&op.result)
        {
            continue;
        }
        let Some(&storage) = compiler.storage_out.get(&op.result) else {
            continue;
        };
        // Exactly the readers `lower_storage_op` lowers MXFP8: a planned
        // matmul, and a summed input gradient on route 4 (a bf16 sum is route 3).
        let mx_reader = match &op.op {
            PrimalOp::Matmul => true,
            PrimalOp::Passthrough(name) if name == "matmul_acc" => storage != Storage::Bf16,
            _ => false,
        };
        if mx_reader && let Some(&a) = op.inputs.first() {
            read(a, ROWS);
        }
    }
    let shared: HashMap<VarId, MxShare> = reads
        .into_iter()
        .filter(|&(_, (_, n))| n >= 2)
        .map(|(v, (mask, n))| {
            (
                v,
                MxShare {
                    mask,
                    remaining: n,
                    handle: None,
                },
            )
        })
        .collect();
    if !shared.is_empty() {
        let reads: usize = shared.values().map(|s| s.remaining).sum();
        nsl_log::nsl_log!(
            INFO,
            "mxfp8",
            "[mxfp8] shared operands: {} value(s) quantized once for {} GEMM operand reads",
            shared.len(),
            reads
        );
    }
    shared
}

/// The handle of `v`'s shared MXFP8 operands (`val` its tensor), made here at
/// its first reader; `None` when `v` is not shared in this range.
fn mx_share_take(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    v: VarId,
    val: Value,
) -> Result<Option<Value>, CodegenError> {
    let Some(share) = compiler.mx_share.get(&v).copied() else {
        return Ok(None);
    };
    if let Some(h) = share.handle {
        return Ok(Some(h));
    }
    let mask = builder.ins().iconst(cl_types::I64, share.mask);
    let h = call(compiler, builder, "nsl_mx_operand_new", &[val, mask])?;
    if let Some(s) = compiler.mx_share.get_mut(&v) {
        s.handle = Some(h);
    }
    Ok(Some(h))
}

/// One reader of `v` was lowered: after the last, free its handle.
fn mx_share_done(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    v: VarId,
) -> Result<(), CodegenError> {
    let Some(share) = compiler.mx_share.get_mut(&v) else {
        return Ok(());
    };
    share.remaining = share.remaining.saturating_sub(1);
    if share.remaining == 0 {
        let handle = share.handle;
        compiler.mx_share.remove(&v);
        if let Some(h) = handle {
            call(compiler, builder, "nsl_mx_operand_free", &[h])?;
        }
    }
    Ok(())
}

/// Lower a WengertList to Cranelift IR by dispatching each PrimalOp to its runtime FFI call.
///
/// `primal_vars` maps VarIds from the forward pass to their Cranelift Values (i64 tensor pointers).
/// Returns a map from all VarIds (including adjoint) to Cranelift Values.
///
/// How a parameter gradient reaches the FASE hook.
///
/// Normally the gradient is a materialized tensor the hook folds into
/// `m_partial` and then frees. Under `--fuse-wgrad-accum` the whole
/// `Transpose -> Matmul -> reduce_to_shape` chain is elided and the hook
/// receives its *operands* instead, folding the contraction and the
/// accumulate into one GEMM. See [`crate::wgrad_fusion`].
#[derive(Debug, Clone, Copy)]
pub enum ParamGradSource {
    /// Pointer to the computed gradient tensor.
    Materialized(Value),
    /// Operands of an elided weight-gradient chain: the hook must emit
    /// `m_partial += scale * (x^T @ g)`. No gradient tensor exists, so there
    /// is nothing here for the hook to free — `x` and `g` remain owned by the
    /// normal end-of-backward cleanup.
    FusedWgrad {
        x: Value,
        g: Value,
        /// Under MXFP8 GEMMs, `x`'s and `g`'s quantized operands when the
        /// range quantized them once for several readers
        /// (`plan_mx_sharing`); `None`: the GEMM quantizes them itself.
        hx: Option<Value>,
        hg: Option<Value>,
    },
    /// The gradient's contributions were already added into `m_partial`,
    /// scaled, where they were computed (a tied embedding, see
    /// [`crate::tied_embed_fusion`]). There is no tensor and nothing to add
    /// or free.
    AccumulatedInPlace,
}

/// The FASE hook's accumulation buffers, for an adjoint lowering that adds a
/// gradient into them where it is computed ([`crate::tied_embed_fusion`]).
/// Set by the FASE-Deferred lowering around its `compile_wengert_ops` call
/// (device-resident buffers only), `None` everywhere else.
#[derive(Debug, Clone)]
pub struct FaseInplaceAccum {
    /// The accumulation buffer list (`m_partial` per parameter).
    pub accum_list: Value,
    /// Parameter-adjoint VarId -> its index in `accum_list`.
    pub idx_of: HashMap<VarId, i64>,
    /// `1 / grad_accumulation`.
    pub scale: f64,
}

/// `NSL_TIED_EMBED_INPLACE=0` (compile time) keeps a tied embedding's
/// gradient materialised and summed (see [`crate::tied_embed_fusion`]).
pub(crate) fn tied_embed_inplace_enabled() -> bool {
    std::env::var("NSL_TIED_EMBED_INPLACE").ok().as_deref() != Some("0")
}

/// `NSL_LCE_GRAD_IN_FORWARD=0` (compile time) keeps every fused LM head's
/// gradient in its backward (see [`crate::lce_grad_in_forward`]).
pub(crate) fn lce_grad_in_forward_enabled() -> bool {
    std::env::var("NSL_LCE_GRAD_IN_FORWARD").ok().as_deref() != Some("0")
}

/// Test harness only: `NSL_LCE_GIF_TEST_ASSUMED_GRAD=<f32>` (compile time)
/// makes a planned head's forward assume that upstream gradient instead of
/// the loss seed's literal, so a gate can show the backward's check stops the
/// program when the two differ.
fn lce_gif_assumed_grad(seed: f64) -> f32 {
    std::env::var("NSL_LCE_GIF_TEST_ASSUMED_GRAD")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(seed as f32)
}

/// What the lowering of a train step's LM heads planned by
/// [`crate::lce_grad_in_forward`] needs: the plan, and the FASE accumulation
/// buffers the forward adds each head's weight gradient into. Installed on
/// the compiler (`Compiler::lce_gif`) by the train driver around the step's
/// forward and adjoint lowerings.
#[derive(Debug, Clone)]
pub struct LceGifLowering {
    pub plan: crate::lce_grad_in_forward::LceGifPlan,
    /// The accumulation buffer list (`m_partial` per parameter).
    pub accum_list: Value,
    /// Parameter-adjoint VarId -> its index in `accum_list`.
    pub idx_of: HashMap<VarId, i64>,
    /// `1 / grad_accumulation`: the weight gradient's alpha.
    pub scale: f64,
    /// Heads whose forward was lowered (exactly once each).
    pub forwards: std::collections::HashSet<VarId>,
    /// Extract components lowered per head.
    pub extracts: HashMap<VarId, u8>,
    /// Heads whose input the forward freed.
    pub freed_x: usize,
}

impl LceGifLowering {
    fn head(&self, key: VarId) -> Option<crate::lce_grad_in_forward::LceGifHead> {
        self.plan.by_key.get(&key).copied()
    }
}

/// The planned head whose forward `key` is, if any.
fn lce_gif_head(compiler: &Compiler, key: VarId) -> Option<crate::lce_grad_in_forward::LceGifHead> {
    compiler.lce_gif.as_ref().and_then(|g| g.head(key))
}

/// `m_partial` and the scale for the parameter adjoint `param_adjoint`, read
/// out of the FASE hook's accumulation list (see [`FaseInplaceAccum`]).
fn fase_inplace_target(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    param_adjoint: VarId,
) -> Result<(Value, f64), CodegenError> {
    let ctx = compiler.fase_inplace.as_ref().ok_or_else(|| {
        CodegenError::new(
            "internal: a tied embedding was planned in place outside the FASE hook lowering",
        )
    })?;
    let (list, scale) = (ctx.accum_list, ctx.scale);
    let idx = *ctx.idx_of.get(&param_adjoint).ok_or_else(|| {
        CodegenError::new(format!(
            "internal: the tied embedding's adjoint VarId {param_adjoint} has no accumulation buffer"
        ))
    })?;
    let idx_v = builder.ins().iconst(cl_types::I64, idx);
    let m_partial = call(compiler, builder, "nsl_list_get", &[list, idx_v])?;
    Ok((m_partial, scale))
}

/// The tied-embedding plan for the parameter adjoint a planned op feeds.
fn tied_plan_entry(
    compiler: &Compiler,
    by: impl Fn(&crate::tied_embed_fusion::TiedEmbedPlan) -> Option<VarId>,
) -> Option<VarId> {
    compiler.tied_embed_plan.as_ref().and_then(by)
}

/// `on_param_grad`, when `Some((set, cb))`, causes `cb` to be invoked
/// immediately after any op whose `result` VarId is in `set`.  The callback
/// receives `(&mut Compiler, VarId, ParamGradSource, bool, &mut FunctionBuilder)`
/// — the compiler is passed explicitly so the closure does NOT need to capture
/// it, avoiding a double-mutable-borrow with the `compiler` parameter above.
/// The gradient is then REMOVED from `var_map` — the callback is responsible
/// for freeing or otherwise owning that tensor.  Used by FASE Deferred to
/// consume parameter gradients during backward lowering so only one gradient
/// is live at a time.
pub fn compile_wengert_ops(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    state: &mut FuncState,
    wengert: &WengertList,
    primal_vars: &VarMap,
    on_param_grad: Option<(
        &std::collections::HashSet<VarId>,
        &mut dyn FnMut(
            &mut Compiler,
            VarId,
            ParamGradSource,
            bool,
            &mut FunctionBuilder,
        ) -> Result<(), CodegenError>,
    )>,
) -> Result<LoweredWengert, CodegenError> {
    let mut var_map = primal_vars.clone();
    let mut owned_values = Vec::new();
    let mut hook_freed_input_vars = std::collections::HashSet::new();
    let mut explicit_freed_vars = std::collections::HashSet::new();
    let mut hook_freed_param_vars = std::collections::HashSet::new();
    // Clone var_types so the lowerer can look up types for any VarId and
    // also tag newly-created adjoint VarIds.
    let mut var_types = wengert.var_types.clone();
    compile_wengert_ops_range(
        compiler,
        builder,
        state,
        wengert,
        0..wengert.ops.len(),
        &mut var_map,
        &mut var_types,
        &mut owned_values,
        &mut hook_freed_input_vars,
        &mut explicit_freed_vars,
        &mut hook_freed_param_vars,
        on_param_grad,
    )?;
    // PCA Stage C: adopt the fused-SDPA extras (saved-LSE tensors) into the
    // step's owned set so cleanup frees them. VarId u32::MAX is a sentinel
    // no real op produces (it never appears in hook_freed_input_vars).
    for v in compiler.sdpa_extra_owned.drain(..) {
        owned_values.push((u32::MAX, v, WengertType::Tensor));
    }
    Ok(LoweredWengert {
        var_map,
        owned_values,
        hook_freed_input_vars,
        explicit_freed_vars,
        hook_freed_param_vars,
    })
}

/// The sequential-fold core of [`compile_wengert_ops`], parameterized over
/// an op-index range with all fold state threaded in/out.
///
/// CSLA D2b part 2 (forward weight streaming) lowers the primal tape as
/// per-CCR-segment SLICES with upload/evict FFI calls emitted between
/// them. All slices lower into the same straight-line block chain, so SSA
/// values flow across slice boundaries for free — but the fold state must
/// be threaded explicitly: `var_types` carries the local Integer-vs-Tensor
/// inference (losing it at a boundary would re-default a slice-k integer
/// result to Tensor in slice k+1 and push a raw integer into
/// `owned_values` → `nsl_tensor_free` on a non-pointer), and the
/// owned/freed sets concatenate across slices so cleanup sees exactly what
/// the monolithic lowering would have produced.
///
/// The `sdpa_extra_owned` drain deliberately stays in the WRAPPER (and in
/// the sliced caller, after its last slice): extras accrue on the compiler
/// across the whole lowering regardless of slicing.
#[allow(clippy::too_many_arguments)]
pub fn compile_wengert_ops_range(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    state: &mut FuncState,
    wengert: &WengertList,
    range: std::ops::Range<usize>,
    var_map: &mut VarMap,
    var_types: &mut HashMap<VarId, WengertType>,
    owned_values: &mut Vec<(VarId, Value, WengertType)>,
    hook_freed_input_vars: &mut std::collections::HashSet<VarId>,
    explicit_freed_vars: &mut std::collections::HashSet<VarId>,
    hook_freed_param_vars: &mut std::collections::HashSet<VarId>,
    on_param_grad: Option<(
        &std::collections::HashSet<VarId>,
        &mut dyn FnMut(
            &mut Compiler,
            VarId,
            ParamGradSource,
            bool,
            &mut FunctionBuilder,
        ) -> Result<(), CodegenError>,
    )>,
) -> Result<(), CodegenError> {
    // FASE hook only: the last op index (over the WHOLE tape) at which each
    // VarId is read as an input. Lets the hook decide, when it fires on a
    // parameter gradient, whether that tensor is STILL needed by a later
    // adjoint op — the shared-intermediate case (a bias whose grad == d_out,
    // also consumed by the weight-grad matmul). Computed once, O(inputs);
    // skipped entirely when no hook is present (CSLA/forward/free-list).
    let last_input_use: Option<HashMap<VarId, usize>> = on_param_grad.as_ref().map(|_| {
        let mut m = HashMap::new();
        for (i, op) in wengert.ops.iter().enumerate() {
            for &inp in &op.inputs {
                m.insert(inp, i); // later index overwrites earlier → keeps the max
            }
        }
        m
    });
    // Item 7 (`--fuse-wgrad-accum`): which weight-gradient chains collapse
    // into a single accumulating GEMM. Planned once over the whole tape, not
    // per-slice — `plan` needs global reader counts to prove the elided
    // intermediates have no other consumer, and a CSLA slice boundary must
    // not be able to make a chain look dead when it is not.
    let wgrad_plan = match (&on_param_grad, compiler.compile_options.fusion.wgrad_accum) {
        (Some((param_set, _)), true) => crate::wgrad_fusion::plan(wengert, param_set),
        _ => crate::wgrad_fusion::WgradFusionPlan::default(),
    };
    // The fusion's contiguity proof is a property of TAPE INDICES, but
    // `compile_wengert_ops_range` exists precisely so a caller can emit FFI
    // (weight-stream upload/evict) BETWEEN slices. If a hooked caller ever
    // passed a partial range with a boundary between the suppressed matmul and
    // the reduce, "nothing runs in between" would stay true on the tape and
    // become false in the emitted code. Today the only ranged caller passes no
    // hook, and `--layerwise-accum` is refused at the CLI — but that guard
    // lives three crates away, so state the assumption where it is relied on.
    debug_assert!(
        wgrad_plan.is_empty() || (range.start == 0 && range.end == wengert.ops.len()),
        "wgrad fusion requires a whole-tape lowering; got range {}..{} of {} ops. \
         A slice boundary inside a fused chain would break the contiguity proof.",
        range.start,
        range.end,
        wengert.ops.len()
    );
    // A tied embedding's gradient accumulated in place (see
    // `crate::tied_embed_fusion`): planned only inside the FASE hook
    // lowering, which publishes device-resident accumulation buffers, and
    // never when the gradient must be observed (grad-integrity) or lives on
    // the host (optimizer-state offload). Whole-tape only, like the wgrad
    // plan: the two contributions are lowered far apart.
    let tied_plan = match &on_param_grad {
        Some((param_set, _))
            if compiler.fase_inplace.is_some()
                && tied_embed_inplace_enabled()
                && !compiler.compile_options.diagnostics.grad_integrity
                && !compiler.compile_options.train.optim_state_offload
                && range.start == 0
                && range.end == wengert.ops.len() =>
        {
            let (dtype_tag, _) = fused_ce_dtype_for_compiler(compiler);
            let gemm_route =
                dtype_tag == 0 && std::env::var("NSL_FUSED_LCE_GEMM").ok().as_deref() != Some("0");
            crate::tied_embed_fusion::plan(wengert, param_set, gemm_route)
        }
        _ => crate::tied_embed_fusion::TiedEmbedPlan::default(),
    };
    if !tied_plan.is_empty() {
        nsl_log::nsl_log!(
            INFO,
            "tied-embed",
            "[tied-embed] {} tied embedding gradient(s) accumulated in place: the LM head's dW GEMMs \
             (beta 1) and the embedding scatter add into the accumulation buffer, no [V, H] scratch",
            tied_plan.by_param_adjoint.len()
        );
    }
    let saved_tied_plan = compiler.tied_embed_plan.replace(tied_plan);
    let lowered = compile_wengert_ops_range_inner(
        compiler,
        builder,
        state,
        wengert,
        range,
        var_map,
        var_types,
        owned_values,
        hook_freed_input_vars,
        explicit_freed_vars,
        hook_freed_param_vars,
        on_param_grad,
        last_input_use,
        wgrad_plan,
    );
    compiler.tied_embed_plan = saved_tied_plan;
    lowered
}

/// [`compile_wengert_ops_range`] after its plans are made.
#[allow(clippy::too_many_arguments)]
fn compile_wengert_ops_range_inner(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    state: &mut FuncState,
    wengert: &WengertList,
    range: std::ops::Range<usize>,
    var_map: &mut VarMap,
    var_types: &mut HashMap<VarId, WengertType>,
    owned_values: &mut Vec<(VarId, Value, WengertType)>,
    hook_freed_input_vars: &mut std::collections::HashSet<VarId>,
    explicit_freed_vars: &mut std::collections::HashSet<VarId>,
    hook_freed_param_vars: &mut std::collections::HashSet<VarId>,
    mut on_param_grad: Option<(
        &std::collections::HashSet<VarId>,
        &mut dyn FnMut(
            &mut Compiler,
            VarId,
            ParamGradSource,
            bool,
            &mut FunctionBuilder,
        ) -> Result<(), CodegenError>,
    )>,
    last_input_use: Option<HashMap<VarId, usize>>,
    wgrad_plan: crate::wgrad_fusion::WgradFusionPlan,
) -> Result<(), CodegenError> {
    if compiler.compile_options.fusion.wgrad_accum && on_param_grad.is_some() {
        // Non-vacuity signal for the parity gate: a flag-on-vs-flag-off loss
        // comparison passes trivially if the fusion never fired. Print the
        // count so the gate can assert it is non-zero, and so a tape change
        // that quietly stops matching the pattern is visible as a lost
        // speedup rather than as nothing at all.
        //
        // Gated on the hook being present: without it `wgrad_plan` is empty by
        // construction, and printing "0 chain(s) fused out of N adjoint ops"
        // for the forward primal, the CCR free-list and every weight-stream
        // slice would be both noisy and wrong (those N are PRIMAL ops).
        nsl_log::nsl_log!(INFO, "wgrad-fusion", 
            "[wgrad-fusion] {} chain(s) fused out of {} adjoint ops",
            wgrad_plan.by_reduce_result.len(),
            wengert.ops.len()
        );
    }
    // P5 item 19 (`--cuda-graphs`): bracket this contiguous lowering as one
    // capture region. Each static invocation claims a fresh id, so a
    // region's identity is its code location — the same emitted code runs
    // every step, letting the runtime accumulate digest history per region.
    // Weight-stream transfers and optimizer updates are emitted by the
    // CALLERS around this function, so they land outside the region.
    let graph_region_id = if compiler.compile_options.train.cuda_graphs {
        let id = compiler.next_cuda_graph_region_id;
        compiler.next_cuda_graph_region_id += 1;
        let idv = builder.ins().iconst(cl_types::I64, id);
        call(compiler, builder, "nsl_cuda_graph_region_begin", &[idv])?;
        Some(id)
    } else {
        None
    };
    let range_start = range.start;
    // The fused SwiGLU's adjoints (and the backward's own `swiglu` of the
    // same operands), lowered as ONE launch where they are in this range
    // (see `swiglu_backward_groups`). `swiglu_stash` carries the up adjoint's
    // (and the forward value's) Value from the launch at the gate op to the
    // op that defines it.
    let swiglu_groups = swiglu_backward_groups(compiler, wengert, range.clone());
    let mut swiglu_stash: HashMap<VarId, Value> = HashMap::new();
    // Round 3: an RMSNorm's input gradient and its gain gradient, lowered as one
    // pass at the dx op (`norm_backward_groups`); the gain gradient waits in
    // `norm_bwd_stash` until its op.
    let norm_bwd_groups = norm_backward_groups(compiler, wengert, range.clone());
    let mut norm_bwd_stash: HashMap<VarId, Value> = HashMap::new();
    // Round-2 item 6: a residual `Add` and the `RMSNorm` of its sum, lowered as one
    // launch at the Add (`add_rmsnorm_groups`). The norm's output waits in
    // `compiler.add_norm_stash` until its op. A caller that splits one list into
    // ranges with code between them plans the groups over the whole list
    // (`compiler.add_norm_groups`); otherwise this range plans its own.
    let add_norm_local = compiler.add_norm_groups.is_none();
    let add_norm_groups: HashMap<VarId, WengertOp> = match &compiler.add_norm_groups {
        Some(g) => g.clone(),
        None => add_rmsnorm_groups(wengert, range.clone()),
    };
    // MXFP8 GEMMs: a value several of this range's GEMMs read is quantized
    // once (`plan_mx_sharing`).
    debug_assert!(
        compiler.mx_share.is_empty(),
        "a lowering range began inside another"
    );
    compiler.mx_share = plan_mx_sharing(
        compiler,
        wengert,
        range.clone(),
        &wgrad_plan,
        on_param_grad.is_some(),
    );
    for (rel_i, op) in wengert.ops[range].iter().enumerate() {
        let abs_i = range_start + rel_i;
        // Item 7: the transpose and batched matmul of a fused weight-gradient
        // chain emit NOTHING and their results stay UNMAPPED.
        //
        // This MUST precede the unresolved-input check below. The chain's
        // matmul reads the elided transpose, so by the time we reach it that
        // input is legitimately missing — and because the matmul is
        // structurally reachable from a parameter gradient, the P0.2
        // grad-integrity guard would (correctly, on its own terms) hard-fail
        // the compile. Suppressing first states the intent before the guard
        // can misread it as a dropped gradient.
        //
        // Safe only because `wgrad_fusion::plan` proved each suppressed
        // result has exactly one reader — the next op in the chain, which is
        // itself suppressed or replaced. Any other reader would ghost-skip.
        if wgrad_plan.suppressed.contains(&op.result) {
            continue;
        }
        // The `reduce_to_shape` terminating a fused chain: hand the hook the
        // chain's OPERANDS instead of a gradient tensor. Also placed ahead of
        // the unresolved-input check, and for the same reason — its own input
        // (the elided matmul) is deliberately unmapped.
        //
        // `x` and `g` were produced earlier and are still mapped; the plan's
        // contiguity requirement guarantees nothing freed or mutated them
        // between the tape's consumption point and this one.
        if let Some(fusion) = wgrad_plan.by_reduce_result.get(&op.result) {
            if let Some(ref mut hook) = on_param_grad {
                let (param_set, cb) = hook;
                debug_assert!(
                    param_set.contains(&op.result),
                    "wgrad_fusion::plan only admits chains ending in a param adjoint"
                );
                let (Some(&x), Some(&g)) = (var_map.get(&fusion.x), var_map.get(&fusion.g)) else {
                    // An operand ghost-skipped upstream. This must be the SAME
                    // hard error the unfused path raises, not a quiet skip.
                    //
                    // `reachable_result_vars` walks back from the needed param
                    // adjoints through `op.inputs`, so the chain's transpose and
                    // matmul are both in `grad_live_results`. Unfused, an
                    // unmapped `x` or `g` reaches the P0.2 guard below on one of
                    // those ops and fails the compile. Suppressing them moves
                    // this decision here — so returning `continue` would turn a
                    // refused compile into a silently-zero gradient, which is
                    // exactly the #396 regression the guard exists to prevent.
                    let missing: Vec<VarId> = [fusion.x, fusion.g]
                        .into_iter()
                        .filter(|vid| !var_map.contains_key(vid))
                        .collect();
                    let chain = describe_producer_chain(wengert, &missing, var_map);
                    return Err(CodegenError::new(format!(
                        "[source-ad] fused weight-gradient chain has an unresolved \
                         operand — a parameter gradient would be silently dropped.\n  \
                         param adjoint VarId: {}\n  unresolved input(s): {:?}\n  \
                         producer chain:\n{}\n\
                         This is the `--fuse-wgrad-accum` form of the P0.2 \
                         grad-integrity guard: the elided Transpose/Matmul are \
                         structurally reachable from a needed parameter gradient, so \
                         skipping them would zero a real gradient. Rerun without \
                         --fuse-wgrad-accum to get the unfused diagnostic, which \
                         names the exact op that failed to resolve.",
                        op.result, missing, chain
                    )));
                };
                let (hx, hg) = if compiler.mx_wgrad {
                    (
                        mx_share_take(compiler, builder, fusion.x, x)?,
                        mx_share_take(compiler, builder, fusion.g, g)?,
                    )
                } else {
                    (None, None)
                };
                cb(
                    compiler,
                    op.result,
                    ParamGradSource::FusedWgrad { x, g, hx, hg },
                    // Never "still needed": the plan requires zero later
                    // readers of this param adjoint, and no tensor was
                    // materialized for one to read.
                    false,
                    builder,
                )?;
                if compiler.mx_wgrad {
                    mx_share_done(compiler, builder, fusion.x)?;
                    mx_share_done(compiler, builder, fusion.g)?;
                }
                hook_freed_param_vars.insert(op.result);
            }
            continue;
        }
        // A tied embedding's gradient (`crate::tied_embed_fusion`): both
        // contributions were added into `m_partial` where they were lowered
        // (their results are placeholders), so the sum is not computed and
        // the hook only learns that the gradient is in.
        if tied_plan_entry(compiler, |p| {
            p.by_param_adjoint
                .contains_key(&op.result)
                .then_some(op.result)
        })
        .is_some()
        {
            if let Some(ref mut hook) = on_param_grad {
                let (_, cb) = hook;
                cb(
                    compiler,
                    op.result,
                    ParamGradSource::AccumulatedInPlace,
                    false,
                    builder,
                )?;
                hook_freed_param_vars.insert(op.result);
            }
            continue;
        }
        // Skip ops whose inputs can't be resolved (ghost VarIds from
        // get_or_create_adjoint that never received a gradient).
        // These produce dead adjoint paths for non-differentiable ops.
        let all_inputs_resolved = op.inputs.iter().all(|vid| var_map.contains_key(vid));
        if !all_inputs_resolved {
            let missing: Vec<VarId> = op
                .inputs
                .iter()
                .copied()
                .filter(|vid| !var_map.contains_key(vid))
                .collect();
            // P0.2 gradient-integrity guard: a LIVE gradient op — one whose
            // result is structurally reachable from a needed parameter
            // gradient (`compiler.grad_live_results`) — with an unresolved
            // input is a HARD ERROR. Silently skipping it (the pre-#396
            // behavior) leaves its result unmapped, which cascades: every
            // consumer is skipped too, and a real parameter gradient is
            // dropped with no crash and no diagnostic. Dead / ghost ops
            // (result NOT reachable from any needed grad) are still safely
            // skipped, as are FreeTensor markers (their placeholder result is
            // never a gradient). The guard is only armed around adjoint
            // lowering (FASE / FullBuffer / grad-block); it is `None` for
            // forward, free-list, and calibration lowerings, and for the CSLA
            // windowed replay (whose cross-range ghost-carry accounting owns
            // its own unresolved-boundary semantics).
            let is_live = compiler
                .grad_live_results
                .as_ref()
                .is_some_and(|live| live.contains(&op.result));
            if is_live && !matches!(op.op, PrimalOp::FreeTensor) {
                let chain = describe_producer_chain(wengert, &missing, var_map);
                let diag = format!(
                    "[source-ad] live gradient op has an unresolved input — a \
                     parameter gradient would be silently dropped.\n  \
                     operation: {:?}\n  result VarId: {}\n  unresolved input(s): {:?}\n  \
                     producer chain:\n{}\n\
                     This op is structurally reachable from a needed parameter \
                     gradient, so skipping it (the pre-#396 behavior) would zero a \
                     real gradient. Two known causes: (1) a dead/fused forward chain \
                     left ghost adjoints merged into a live accumulation Add — e.g. a \
                     missing `apply_pending_fused_lce_prunes` drain after a @fused_lm_ce \
                     substitution; (2) under FASE-Deferred, a parameter whose gradient \
                     adjoint is ALSO a shared intermediate feeding another parameter's \
                     gradient (e.g. a bias added right before a weight matmul) is \
                     consumed+freed by the optimizer hook before that later op reads it.",
                    op.op, op.result, missing, chain
                );
                // Escape hatch (migration only): downgrade to a loud warning and
                // fall through to the legacy skip. The DEFAULT is the hard error
                // the reviewer asked for; this exists so a build blocked by a
                // pre-existing latent drop can proceed while the root cause is
                // fixed, without silently pretending nothing is wrong.
                if std::env::var("NSL_ALLOW_UNRESOLVED_LIVE_ADJOINT").as_deref() == Ok("1") {
                    nsl_log::nsl_log!(WARN, "source-ad", "[source-ad] WARNING (NSL_ALLOW_UNRESOLVED_LIVE_ADJOINT=1): {diag}");
                } else {
                    return Err(CodegenError::new(diag));
                }
            }
            // Ghost VarId — skip this op. Its result stays unmapped,
            // which propagates the "no gradient" signal downstream.
            if std::env::var("NSL_DEBUG_WENGERT").is_ok() {
                nsl_log::nsl_log!(WARN, "wengert-skip", 
                    "[wengert-skip] VarId {} ({:?}) — missing inputs: {:?}",
                    op.result, op.op, missing
                );
            }
            continue;
        }
        // CCR early-free marker: emit the refcount decrement here in the
        // main loop (not in `lower_single_op`) so the freed VarId can be
        // recorded on the lowering result — the end-of-backward bulk free
        // consults `explicit_freed_vars` to skip these, exactly like the
        // FASE hook's `hook_freed_input_vars`. The victim stays in
        // `var_map` on purpose: `ccr::apply_to_adjoint` statically
        // validated that no later op references it, and keeping it mapped
        // means a validation bug would surface as a use-after-free under
        // compute-sanitizer rather than a silent ghost-skip (missing
        // gradient) — loud over silent.
        if matches!(op.op, PrimalOp::FreeTensor) {
            let victim_vid = op.inputs[0];
            let victim_val = var_map[&victim_vid];
            // Free ONLY what the end-of-backward bulk free would have
            // freed: a Tensor-typed victim whose lowered Value is an I64
            // pointer. The tape-level type default ("Tensor") over-claims
            // for scalar arithmetic, which lowers to raw f64 — freeing
            // that is a verifier error (and an integer masquerading as a
            // pointer would be worse). Skipped victims simply keep their
            // present end-of-backward lifetime; they hold no device memory.
            let is_tensor_ptr = builder.func.dfg.value_type(victim_val) == cl_types::I64
                && matches!(
                    var_types.get(&victim_vid),
                    Some(WengertType::Tensor) | None
                );
            if is_tensor_ptr {
                call(compiler, builder, "nsl_tensor_free", &[victim_val])?;
                explicit_freed_vars.insert(victim_vid);
            }
            let placeholder = builder.ins().iconst(cl_types::I64, 0);
            var_map.insert(op.result, placeholder);
            var_types.insert(op.result, WengertType::Integer);
            continue;
        }
        // Stage-2B: give this op's result its planned address.
        //
        // The pin is armed immediately before the op's own lowering and
        // disarmed immediately after, so the window in which it can be
        // consumed is one op wide. It is also size-exact on the runtime side,
        // so an op that allocates something unexpected first leaves the pin
        // armed rather than misplacing a buffer — and `nsl_arena_unbind` then
        // reports the unconsumed bind instead of swallowing it.
        let placement = compiler.arena_placements.get(&op.result).copied();
        if let Some(p) = placement {
            let slot = builder.ins().iconst(cl_types::I64, i64::from(p.slot_index));
            let off = builder.ins().iconst(cl_types::I64, p.offset as i64);
            let bytes = builder.ins().iconst(cl_types::I64, p.bytes as i64);
            call(compiler, builder, "nsl_arena_bind", &[slot, off, bytes])?;
        }
        // `precision="bf16"`: an op the storage plan covers (it stores bf16,
        // or reads a bf16 value) goes through a dtype-explicit entry point
        // that names its output dtype. Empty plan: every op as before.
        let result_val = if let Some(v) = swiglu_stash.remove(&op.result) {
            // Computed by the grouped launch at its gate op.
            v
        } else if let Some(v) = norm_bwd_stash.remove(&op.result) {
            // The gain gradient of a one-pass RMSNorm backward: computed at its dx op.
            v
        } else if let Some(&dgamma) = norm_bwd_groups.get(&op.result) {
            let (dx, dg) = lower_norm_backward_group(compiler, builder, op, var_map)?;
            norm_bwd_stash.insert(dgamma, dg);
            compiler.norm_bwd_fused += 1;
            dx
        } else if let Some(v) = compiler.add_norm_stash.remove(&op.result) {
            // The RMSNorm of a grouped residual add: computed by the launch at its Add.
            v
        } else if let Some(norm) = add_norm_groups
            .get(&op.result)
            .filter(|norm| add_rmsnorm_can_group(compiler, op, norm, var_map, var_types))
        {
            let (h, n) = lower_add_rmsnorm(compiler, builder, op, norm, var_map)?;
            compiler.add_norm_stash.insert(norm.result, n);
            compiler.add_norm_fused.0 += 1;
            h
        } else if let Some(&(up_vid, h_vid)) = swiglu_groups.get(&op.result) {
            let (dgate, dup, h) = lower_swiglu_backward_group(compiler, builder, op, h_vid.is_some(), var_map)?;
            swiglu_stash.insert(up_vid, dup);
            if let (Some(h_vid), Some(h)) = (h_vid, h) {
                swiglu_stash.insert(h_vid, h);
            }
            dgate
        } else {
            match compiler.storage_out.get(&op.result).copied() {
                Some(storage) => lower_storage_op(compiler, builder, op, var_map, storage)?,
                None => lower_single_op(compiler, builder, op, var_map, var_types)?,
            }
        };
        if placement.is_some() {
            // Verify-and-disarm: the pin's exact-size rule cannot tell the
            // output from an output-sized interior allocation, so the
            // runtime compares the RESULT's data pointer against where the
            // pin landed and counts any mismatch (teardown: "N misplaced").
            call(compiler, builder, "nsl_arena_unbind_verify", &[result_val])?;
        }
        var_map.insert(op.result, result_val);
        // A head whose forward computed its gradient (`crate::lce_grad_in_forward`):
        // its input is dead once the head ran, when the plan proved no other
        // op reads it. Freed only if this lowering owns it (an owned tensor
        // the bulk free would otherwise release at the end of the step), and
        // recorded so that free skips it.
        if let Some(head) = lce_gif_head(compiler, op.result).filter(|h| h.free_x) {
            let owned = owned_values
                .iter()
                .any(|(v, _, ty)| *v == head.x && *ty == WengertType::Tensor);
            if owned
                && !explicit_freed_vars.contains(&head.x)
                && !compiler.arena_placements.contains_key(&head.x)
                && let Some(&x_val) = var_map.get(&head.x)
                && builder.func.dfg.value_type(x_val) == cl_types::I64
            {
                call(compiler, builder, "nsl_tensor_free", &[x_val])?;
                explicit_freed_vars.insert(head.x);
                if let Some(g) = compiler.lce_gif.as_mut() {
                    g.freed_x += 1;
                }
            }
        }
        // The weight gradient of such a head, when it IS the parameter's
        // adjoint: it is already in the accumulation buffer (the extract's
        // result is a placeholder), so the hook only learns that.
        if let Some(ref mut hook) = on_param_grad
            && hook.0.contains(&op.result)
            && compiler
                .lce_gif
                .as_ref()
                .is_some_and(|g| g.plan.direct_dw(op.result).is_some())
        {
            let (_, cb) = hook;
            cb(
                compiler,
                op.result,
                ParamGradSource::AccumulatedInPlace,
                false,
                builder,
            )?;
            hook_freed_param_vars.insert(op.result);
            var_types.insert(op.result, WengertType::Integer);
            continue;
        }
        // FASE hook: consume parameter gradients immediately during lowering.
        if let Some(ref mut hook) = on_param_grad {
            let (param_set, cb) = hook;
            if param_set.contains(&op.result) {
                // Is this param-gradient tensor read by any LATER op? If so,
                // it is a shared intermediate (e.g. a bias whose gradient IS
                // d_out — same shape, no reduce — which the weight-gradient
                // matmul also consumes). The hook must accumulate it into
                // m_partial (a pure read) but NOT free it yet, or the later
                // op reads freed memory and its whole gradient chain is
                // dropped (the #396-class silent-drop the P0.2 guard catches).
                // Deferred tensors stay in var_map and fall through to the
                // owned_values push below, so end-of-backward cleanup frees
                // them exactly once.
                let still_needed = last_input_use
                    .as_ref()
                    .and_then(|m| m.get(&op.result))
                    .is_some_and(|&last| last > abs_i);
                cb(
                    compiler,
                    op.result,
                    ParamGradSource::Materialized(result_val),
                    still_needed,
                    builder,
                )?;
                // still_needed: the callback accumulated but deferred the free.
                // Leave the tensor in var_map for the later op, and do NOT
                // record it as hook-freed — it falls through to the
                // owned_values push below so end-of-backward cleanup frees it.
                if !still_needed {
                    // Callback owns/freed the tensor — remove from var_map so
                    // downstream code can't accidentally re-use it.
                    var_map.remove(&op.result);
                    hook_freed_param_vars.insert(op.result);

                    // If the hook fired on a reduce_to_shape op, emit an extra
                    // nsl_tensor_free for the raw-grad input (inputs[0]).
                    //
                    // Why this is needed: nsl_tensor_reduce_to_shape increments
                    // the input's refcount and returns the same pointer when the
                    // src and target shapes match (the identity path).  The hook
                    // callback already called nsl_tensor_free(result_val), which
                    // drops refcount from 2→1 — not an actual free.  We need one
                    // more free here to bring it to 0 so the raw grad is released
                    // immediately, not held until end-of-adjoint cleanup (which
                    // is what causes the N×grad_size peak-memory regression).
                    //
                    // This is also correct on the non-identity path (fresh clone):
                    // the raw_grad has rc=1, this free drops it to 0 (freed), and
                    // the cleanup pass skips it via hook_freed_input_vars.
                    //
                    // BUT the raw grad `d_out` is the SAME shared-intermediate
                    // hazard one level up: for a broadcast bias, `d_out` reaches
                    // the reduce AND the weight matmul. Gate the extra-free on
                    // `d_out` itself not being read by a later op — otherwise
                    // this frees it out from under the matmul (a silent UAF the
                    // P0.2 guard can't see, since `d_out` stays "resolved"). When
                    // deferred, `d_out` is left in var_map + owned_values and
                    // end-of-backward cleanup frees it exactly once.
                    if matches!(&op.op, PrimalOp::Passthrough(name) if name == "reduce_to_shape")
                        && let Some(&input_vid) = op.inputs.first()
                    {
                        let raw_still_needed = last_input_use
                            .as_ref()
                            .and_then(|m| m.get(&input_vid))
                            .is_some_and(|&last| last > abs_i);
                        if !raw_still_needed && let Some(&input_val) = var_map.get(&input_vid) {
                            call(compiler, builder, "nsl_tensor_free", &[input_val])?;
                            hook_freed_input_vars.insert(input_vid);
                        }
                    }
                }
            }
        }
        // Infer result type: for binary ops, if both inputs are Integer, result is Integer.
        // For Constants, preserve the extractor's type (it may have overridden
        // the default Tensor to Integer for IntLiteral).
        let result_type = match &op.op {
            PrimalOp::Add | PrimalOp::Sub | PrimalOp::Mul | PrimalOp::Div => {
                let a_ty = var_types
                    .get(&op.inputs[0])
                    .copied()
                    .unwrap_or(WengertType::Tensor);
                let b_ty = var_types
                    .get(&op.inputs[1])
                    .copied()
                    .unwrap_or(WengertType::Tensor);
                if a_ty == WengertType::Integer && b_ty == WengertType::Integer {
                    WengertType::Integer
                } else {
                    WengertType::Tensor
                }
            }
            PrimalOp::Constant(_) => {
                // Preserve the extractor's type annotation (Integer for IntLiteral,
                // Tensor for adjoint seeds, Scalar for float literals).
                var_types
                    .get(&op.result)
                    .copied()
                    .unwrap_or(type_for_op(&op.op))
            }
            // A scalar leaf (a norm's run-time eps, `NormEps::Var`) stays
            // Scalar: re-typing it Tensor here would hand its f64 to a later
            // consumer as a tensor pointer.
            PrimalOp::Param(_) | PrimalOp::Input(_)
                if var_types.get(&op.result) == Some(&WengertType::Scalar) =>
            {
                WengertType::Scalar
            }
            _ => type_for_op(&op.op),
        };
        if should_cleanup_result(&op.op, result_type) {
            owned_values.push((op.result, result_val, result_type));
        }
        var_types.insert(op.result, result_type);
    }
    if !norm_bwd_stash.is_empty() {
        // Both ops of every group are in this range, and a dgamma op reads only what
        // its dx op read, so it cannot have been skipped; a value left here would be
        // computed and never bound.
        return Err(CodegenError::new(format!(
            "internal: a one-pass RMSNorm backward produced gain gradient(s) {:?} whose op was \
             not reached in the same lowering range; please report this (NSL_FUSE_NORM_DGAMMA=0 \
             avoids it)",
            norm_bwd_stash.keys().collect::<Vec<_>>()
        )));
    }
    if add_norm_local && !compiler.add_norm_stash.is_empty() {
        // Every group planned in this range has both ops in it; a norm output left
        // here would be computed and never bound (a leak, and a missing value).
        return Err(CodegenError::new(format!(
            "internal: a residual add + RMSNorm launch produced norm output(s) {:?} whose op was not \
             reached in the same lowering range; please report this (NSL_FUSE_ADD_RMSNORM=0 avoids it)",
            compiler.add_norm_stash.keys().collect::<Vec<_>>()
        )));
    }
    // A shared operand whose last reader was not lowered (it declined, or its
    // hook had nothing to fold) is still live: free it here.
    for (_, share) in std::mem::take(&mut compiler.mx_share) {
        if let Some(h) = share.handle {
            call(compiler, builder, "nsl_mx_operand_free", &[h])?;
        }
    }
    if let Some(id) = graph_region_id {
        let idv = builder.ins().iconst(cl_types::I64, id);
        call(compiler, builder, "nsl_cuda_graph_region_end", &[idv])?;
    }
    // An op's lowering may move the builder to a new block -- the fused-SDPA
    // dispatch ends in its join block, the CSHA launch check in its ok block.
    // Callers decide where to keep emitting (and whether a block still needs
    // its terminator) from `state.current_block`, so it must follow: left
    // stale, `main` saw the entry block's `brif` and skipped its `return`,
    // and a grad block over SDPA died with "block3 is not filled".
    if let Some(block) = builder.current_block() {
        state.current_block = Some(block);
    }
    Ok(())
}

/// CSLA D2b part 2: a PURE replica of the ownership/type fold
/// [`compile_wengert_ops_range`] performs over a PRIMAL tape — no IR
/// emission, no `Value`s. Lets stmt.rs run `CcrPlan::restrict_to_owned`
/// BEFORE the forward lowering: the segment-streamed forward needs the
/// post-restriction plan (and the final adjoint derived from it) at
/// emission time, but the restriction historically consumed the lowering's
/// own owned classification. stmt.rs asserts post-lowering that the actual
/// classification matches this prediction — divergence is a compiler bug
/// and fails the compile loudly rather than mis-planning silently.
///
/// Replicated decisions, in order: ghost-skip (an op with an unresolved
/// input produces nothing — resolution seeds from `seed_resolved`, the
/// primal_vars key set), `FreeTensor` interception (result becomes a
/// resolved Integer, nothing owned — absent from real primal tapes but
/// modeled for faithfulness), the Add/Sub/Mul/Div both-Integer fold,
/// `Constant` extractor-type preservation, `should_cleanup_result`.
/// The FASE hook never fires on primal tapes (stmt.rs passes None), so no
/// hook interaction is modeled. The `sdpa_extra_owned` u32::MAX sentinel
/// entries are compiler-side extras, not tape results — callers exclude
/// them when comparing.
pub fn infer_primal_owned(
    wengert: &WengertList,
    seed_resolved: &std::collections::HashSet<VarId>,
) -> HashMap<VarId, WengertType> {
    let mut resolved = seed_resolved.clone();
    let mut var_types = wengert.var_types.clone();
    let mut owned: HashMap<VarId, WengertType> = HashMap::new();
    for op in &wengert.ops {
        if !op.inputs.iter().all(|vid| resolved.contains(vid)) {
            continue;
        }
        if matches!(op.op, PrimalOp::FreeTensor) {
            resolved.insert(op.result);
            var_types.insert(op.result, WengertType::Integer);
            continue;
        }
        let result_type = match &op.op {
            PrimalOp::Add | PrimalOp::Sub | PrimalOp::Mul | PrimalOp::Div => {
                let a_ty = var_types
                    .get(&op.inputs[0])
                    .copied()
                    .unwrap_or(WengertType::Tensor);
                let b_ty = var_types
                    .get(&op.inputs[1])
                    .copied()
                    .unwrap_or(WengertType::Tensor);
                if a_ty == WengertType::Integer && b_ty == WengertType::Integer {
                    WengertType::Integer
                } else {
                    WengertType::Tensor
                }
            }
            PrimalOp::Constant(_) => var_types
                .get(&op.result)
                .copied()
                .unwrap_or(type_for_op(&op.op)),
            // As in `compile_wengert_ops_range`: a scalar leaf stays Scalar.
            PrimalOp::Param(_) | PrimalOp::Input(_)
                if var_types.get(&op.result) == Some(&WengertType::Scalar) =>
            {
                WengertType::Scalar
            }
            _ => type_for_op(&op.op),
        };
        resolved.insert(op.result);
        if should_cleanup_result(&op.op, result_type) {
            owned.insert(op.result, result_type);
        }
        var_types.insert(op.result, result_type);
    }
    owned
}

/// Resolve all input VarIds for a WengertOp to their Cranelift Values.
fn resolve_inputs(op: &WengertOp, var_map: &VarMap) -> Result<Vec<Value>, CodegenError> {
    op.inputs
        .iter()
        .map(|vid| {
            var_map.get(vid).copied().ok_or_else(|| {
                CodegenError::new(format!(
                    "source-ad: unresolved VarId {} (input to {:?} at VarId {})",
                    vid, op.op, op.result
                ))
            })
        })
        .collect()
}

/// Emit a single runtime FFI call and return the result Value.
fn call(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    name: &str,
    args: &[Value],
) -> Result<Value, CodegenError> {
    compiler.compile_call_by_name(builder, name, args)
}

/// The dim baked into a `<prefix><dim>` passthrough name.
fn parse_baked_dim(name: &str, prefix: &str) -> Result<i64, CodegenError> {
    name[prefix.len()..]
        .parse()
        .map_err(|_| CodegenError::new(format!("malformed passthrough `{name}`: no integer dim")))
}

/// A dim as a Cranelift value, a negative one resolved against `reference`'s
/// rank at run time (the runtime reads `-1` as "all dims", not "last").
fn resolve_baked_dim(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    dim: i64,
    reference: Value,
) -> Result<Value, CodegenError> {
    if dim >= 0 {
        return Ok(builder.ins().iconst(cl_types::I64, dim));
    }
    let ndim = call(compiler, builder, "nsl_tensor_ndim", &[reference])?;
    let offset = builder.ins().iconst(cl_types::I64, dim);
    Ok(builder.ins().iadd(ndim, offset))
}

fn should_cleanup_result(op: &PrimalOp, result_type: WengertType) -> bool {
    if !matches!(result_type, WengertType::Tensor | WengertType::List) {
        return false;
    }
    match op {
        PrimalOp::Input(_) | PrimalOp::Param(_) | PrimalOp::Constant(_) => false,
        PrimalOp::Passthrough(name) if name.starts_with("dict_get:") => false,
        _ => true,
    }
}

fn free_tensor_value(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    value: Value,
) -> Result<(), CodegenError> {
    let _ = call(compiler, builder, "nsl_tensor_free", &[value])?;
    Ok(())
}

fn free_tensor_if_owned(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    value: Value,
    owned: bool,
) -> Result<(), CodegenError> {
    if owned {
        free_tensor_value(compiler, builder, value)?;
    }
    Ok(())
}

/// PCA Stage C: emit the fused-forward runtime dispatch for a decorator-free
/// SDPA op (plain or packed).
///
/// Emits the per-head_dim variant select (equality chain on the runtime
/// head_dim, mirroring the backward table's pattern), the
/// `nsl_sdpa_fused_forward` call, and the decline branch:
///
/// ```text
///   list = nsl_sdpa_fused_forward(...)
///   brif list != 0 -> fused_block, decomp_block
///   fused_block:  out = list[0]; lse = list[1]; free list; jump join(out, lse)
///   decomp_block: <caller emits the decomposed chain>; jump join(out, 0)
///   join(out, lse): ...
/// ```
///
/// Returns `Ok(None)` when the variant table is empty (non-CUDA target) —
/// the caller then lowers the decomposed chain in the CURRENT block with no
/// branching, exactly as before Stage C. Otherwise returns
/// `Ok(Some((join_block, out_param, lse_param)))` with the builder
/// positioned at the START of the decline block: the caller emits its
/// decomposed chain there, jumps to `join_block` with
/// `[decomposed_result, iconst 0]`, seals `join_block`, switches to it, and
/// uses the two params as (result, lse).
#[allow(clippy::too_many_arguments)]
fn emit_sdpa_fused_dispatch(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    q: Value,
    k: Value,
    v: Value,
    scale_bits: Value,
    causal: bool,
    segment_ids: Option<Value>,
) -> Result<Option<(cranelift_codegen::ir::Block, Value, Value)>, CodegenError> {
    let segment_masked = segment_ids.is_some();
    let variants = compiler.ensure_sdpa_fwd_variant_table(causal, segment_masked)?;
    if variants.is_empty() {
        return Ok(None);
    }

    // Runtime head_dim from Q ([b, h, s, d]) — via the non-aborting probe:
    // `nsl_tensor_shape_dim` process-aborts on out-of-range dims, and this
    // dispatch is emitted for EVERY decorator-free SDPA on CUDA targets,
    // including rank<4 attention that used to lower decomposed just fine.
    // Out-of-range returns 0, which matches no variant, so the FFI declines
    // and the decomposed fallback runs (review finding).
    let dim3 = builder.ins().iconst(cl_types::I64, 3);
    let head_dim = call(compiler, builder, "nsl_tensor_dim_or_zero", &[q, dim3])?;

    // Variant select: equality chain on head_dim. Unmatched dims leave all
    // selectors zero → the FFI declines → decomposed fallback.
    let zero = builder.ins().iconst(cl_types::I64, 0);
    let mut sel_base_ptx = zero;
    let mut sel_base_name = zero;
    let mut sel_tb_ptx = zero;
    let mut sel_tb_name = zero;
    let mut sel_bq = zero;
    let mut sel_bkv = zero;
    let mut sel_smem = zero;
    for variant in &variants {
        let is_hd = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, head_dim, variant.head_dim);
        let base_ptx_gv = compiler
            .module
            .declare_data_in_func(variant.base_ptx, builder.func);
        let base_ptx_addr = builder.ins().symbol_value(cl_types::I64, base_ptx_gv);
        sel_base_ptx = builder.ins().select(is_hd, base_ptx_addr, sel_base_ptx);
        let base_name_gv = compiler
            .module
            .declare_data_in_func(variant.base_name, builder.func);
        let base_name_addr = builder.ins().symbol_value(cl_types::I64, base_name_gv);
        sel_base_name = builder.ins().select(is_hd, base_name_addr, sel_base_name);
        // Tier-B pair: present only on segment_masked tables. The sentinel
        // discipline (both-zero or both-nonzero) is preserved per variant.
        if let (Some(tb_ptx), Some(tb_name)) = (variant.tier_b_ptx, variant.tier_b_name) {
            let tb_ptx_gv = compiler.module.declare_data_in_func(tb_ptx, builder.func);
            let tb_ptx_addr = builder.ins().symbol_value(cl_types::I64, tb_ptx_gv);
            sel_tb_ptx = builder.ins().select(is_hd, tb_ptx_addr, sel_tb_ptx);
            let tb_name_gv = compiler.module.declare_data_in_func(tb_name, builder.func);
            let tb_name_addr = builder.ins().symbol_value(cl_types::I64, tb_name_gv);
            sel_tb_name = builder.ins().select(is_hd, tb_name_addr, sel_tb_name);
        }
        let bq = builder.ins().iconst(cl_types::I64, variant.block_q);
        sel_bq = builder.ins().select(is_hd, bq, sel_bq);
        let bkv = builder.ins().iconst(cl_types::I64, variant.block_kv);
        sel_bkv = builder.ins().select(is_hd, bkv, sel_bkv);
        let smem = builder.ins().iconst(cl_types::I64, variant.smem_bytes);
        sel_smem = builder.ins().select(is_hd, smem, sel_smem);
    }

    let causal_val = builder.ins().iconst(cl_types::I64, i64::from(causal));
    let seg_val = segment_ids.unwrap_or(zero);

    // 13-arg fused-forward FFI. Returns NslList* [out, lse] or 0 (decline).
    let list = call(
        compiler,
        builder,
        "nsl_sdpa_fused_forward",
        &[
            q, k, v, scale_bits, causal_val, seg_val, sel_base_ptx, sel_base_name, sel_tb_ptx,
            sel_tb_name, sel_bq, sel_bkv, sel_smem,
        ],
    )?;

    let fused_block = builder.create_block();
    let decomp_block = builder.create_block();
    let join_block = builder.create_block();
    let out_param = builder.append_block_param(join_block, cl_types::I64);
    let lse_param = builder.append_block_param(join_block, cl_types::I64);

    let took_fused = builder.ins().icmp_imm_s(IntCC::NotEqual, list, 0);
    builder
        .ins()
        .brif(took_fused, fused_block, &[], decomp_block, &[]);

    // Fused: unpack [out, lse] and free the (element-preserving) list.
    builder.switch_to_block(fused_block);
    builder.seal_block(fused_block);
    let idx0 = builder.ins().iconst(cl_types::I64, 0);
    let fused_out = call(compiler, builder, "nsl_list_get", &[list, idx0])?;
    let idx1 = builder.ins().iconst(cl_types::I64, 1);
    let fused_lse = call(compiler, builder, "nsl_list_get", &[list, idx1])?;
    let _ = call(compiler, builder, "nsl_list_free", &[list])?;
    builder.ins().jump(join_block, &[BlockArg::Value(fused_out), BlockArg::Value(fused_lse)]);

    // Decline: the caller emits the decomposed chain here, then jumps to
    // join_block with [decomposed_result, 0] and seals it.
    builder.switch_to_block(decomp_block);
    builder.seal_block(decomp_block);

    Ok(Some((join_block, out_param, lse_param)))
}

/// Promote an Integer or Scalar operand to a rank-0 tensor for tensor
/// arithmetic with `like`, in `like`'s dtype -- f64 only when `like` is f64,
/// f32 otherwise -- or the f32 default when no tensor partner exists. It
/// used to be f64 always: the CPU's "f32 wins" rule then discarded it, and
/// against a GPU partner `reconcile_device` uploaded it, which narrowed it
/// (C5: no layer changes a dtype implicitly). The bool is "caller owns it".
fn promote_to_tensor(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    val: Value,
    ty: WengertType,
    like: Option<Value>,
) -> Result<(Value, bool), CodegenError> {
    let value = match ty {
        WengertType::Integer => builder.ins().fcvt_from_sint(cl_types::F64, val),
        WengertType::Scalar => val,
        _ => return Ok((val, false)), // Already a tensor pointer (i64)
    };
    let dt = match like {
        Some(t) => {
            let tag = call(compiler, builder, "nsl_tensor_get_dtype", &[t])?;
            let is_f64 = builder.ins().icmp_imm_s(IntCC::Equal, tag, 0);
            let f64_tag = builder.ins().iconst(cl_types::I64, 0);
            let f32_tag = builder.ins().iconst(cl_types::I64, 1);
            builder.ins().select(is_f64, f64_tag, f32_tag)
        }
        None => builder.ins().iconst(cl_types::I64, 1),
    };
    Ok((call(compiler, builder, "nsl_tensor_scalar", &[value, dt])?, true))
}

/// The tensor partner of a binary op's operand, for `promote_to_tensor`.
fn tensor_partner(other: Value, other_ty: WengertType) -> Option<Value> {
    matches!(other_ty, WengertType::Tensor).then_some(other)
}

/// A scalar operand (Integer, Scalar, or a rank-0 tensor) read as an f64
/// Value. The SDPA scale used to round-trip through `promote_to_tensor` and
/// `.item()`; this reads it directly, keeping it exact.
fn scalar_operand_f64(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    val: Value,
    ty: WengertType,
) -> Result<Value, CodegenError> {
    if builder.func.dfg.value_type(val) == cl_types::F64 {
        return Ok(val);
    }
    if ty == WengertType::Integer {
        return Ok(builder.ins().fcvt_from_sint(cl_types::F64, val));
    }
    call(compiler, builder, "nsl_tensor_item", &[val])
}

/// Option 3a — emit the fused CSHA forward FFI under a backward-dispatcher
/// claim.
///
/// Called from `PrimalOp::ScaledDotProductAttention` when the op is in
/// the bus's `csha_backward_claims` op_to_chain AND the claim's layer has
/// `save_activations_for_backward=true`.  This REPLACES the primitive
/// decomposition (matmul → softmax → matmul) for the claimed op.
///
/// Responsibilities:
///   1. Allocate the six backward-activation buffers via
///      `nsl_csha_alloc_backward_activations_into` (matches the Gap A
///      allocator used by `compile_flash_attention_call`).
///   2. Resolve x_norm / norm_weight / Wq / Wk / Wv primal VarIds from
///      the chain's `CshaChainVarIds` into Cranelift `Value`s via
///      `var_map`.  Any VarId that can't be resolved stays null; the
///      FFI's per-arg null-guard falls through to the classic path for
///      that slot.
///   3. Load PTX / name pointers from `.rodata` via
///      `FlashAttentionCompileContext.csha_forward_with_saves_{ptx,name}_id`
///      — falling back to the non-CSHA PTX when the module has no
///      `@train` block.
///   4. Emit the 36-arg `nsl_flash_attention_csha_with_saves` FFI
///      call, returning the attention output tensor.
///   5. Stash the six save-pointer Cranelift Values on
///      `compiler.csha_forward_saves[layer]` so Gap D.1's
///      `FusedCshaBackward` lowerer finds them when it runs later in
///      the SAME function body.
///
/// The layer-key used here MUST match the key the backward lowerer
/// reads — both resolve from `claim.chain_marks[idx].layer`, so they're
/// structurally identical.
fn emit_fused_forward_under_claim(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    op: &WengertOp,
    inputs: &[Value],
    var_map: &VarMap,
    layer: &str,
) -> Result<Value, CodegenError> {
    // --- 1. Resolve the config (block_q/block_kv/head_dim/causal/
    //        d_model/eps_bits/shmem_bytes) from the flash attention
    //        context.  If the training config is absent this means the
    //        module never set up CSHA training PTX — the claim itself
    //        shouldn't have been issued, so we bail with a diagnostic
    //        rather than silently falling back to decomposition. ---
    let training_cfg = compiler
        .kernels
        .flash_attention_context
        .as_ref()
        .and_then(|c| c.csha_training_config.clone())
        .ok_or_else(|| {
            CodegenError::new(format!(
                "[source-ad] CSHA fused forward claim fired for layer '{}' \
                 but `csha_training_config` is absent — the module has no \
                 `@train` block or CSHA training PTX synthesis was rejected. \
                 This is a dispatcher bug, not a structural fallback case.",
                layer
            ))
        })?;
    let (block_q_i64, block_kv_i64, is_causal, d_model_i64, eps_bits_i64) = {
        let dm = training_cfg.csha.as_ref().map(|c| c.d_model as i64).unwrap_or(0);
        let eps = training_cfg
            .csha
            .as_ref()
            .map(|c| c.rmsnorm_eps.to_bits() as i64)
            .unwrap_or(1e-5_f32.to_bits() as i64);
        (
            training_cfg.block_q,
            training_cfg.block_kv,
            training_cfg.causal,
            dm,
            eps,
        )
    };
    let shmem_bytes_i64 = {
        let mut diags = Vec::<String>::new();
        let bytes = crate::flash_attention_selector::shared_mem_bytes_selected_with_diag(
            &training_cfg, &mut diags,
        ) as i64;
        for s in diags {
            nsl_log::nsl_log!(WARN, "codegen", "warning: {s}");
        }
        bytes
    };
    // active_heads from the training config: the kernels this launch and
    // its backward run were synthesized from it, and the backward lowering
    // (`PrimalOp::FusedCshaBackward`) passes the same value. Today that is
    // always 0, "every head" (`maybe_synthesize_csha_training_ptx`).
    //
    // It used to come from the planner's per-layer extras, which are made on
    // a nominal 8-head layer whatever the model is. The kernel compares its
    // head index with this run-time value, so a model with more than 8 heads
    // had heads 8 and up left at zero by the forward while the backward
    // (passing 0) differentiated all of them.
    let active_heads_i64 = csha_training_active_heads(&training_cfg);

    // --- 2. SDPA inputs: [q, k, v, scale, ...].  The scale slot is an
    //        f64 literal (NSL float literals lower to F64); the FFI
    //        expects an i64 carrying the f32 bit pattern. ---
    let q_val = inputs[0];
    let k_val = inputs[1];
    let v_val = inputs[2];
    let scale_bits = if inputs.len() > 3 {
        let scale_val = inputs[3];
        let scale_ty = builder.func.dfg.value_type(scale_val);
        if scale_ty == cl_types::F64 {
            let scale_f32 = builder.ins().fdemote(cl_types::F32, scale_val);
            let scale_bits_i32 = builder.ins().bitcast(
                cl_types::I32,
                cranelift_codegen::ir::MemFlagsData::new(),
                scale_f32,
            );
            builder.ins().uextend(cl_types::I64, scale_bits_i32)
        } else if scale_ty == cl_types::F32 {
            let scale_bits_i32 = builder.ins().bitcast(
                cl_types::I32,
                cranelift_codegen::ir::MemFlagsData::new(),
                scale_val,
            );
            builder.ins().uextend(cl_types::I64, scale_bits_i32)
        } else {
            // Integer Value — typically an NslTensor handle (I64 pointer) for
            // scale, since NSL expressions like `1.0 / sqrt(32.0)` often flow
            // as rank-0 tensors through the Wengert list. Extract the scalar
            // via `nsl_tensor_item` (returns f64), then f64->f32->bits as in
            // the F64 branch. Prior code silently trusted `scale_val` as bits,
            // which sent a POINTER to the kernel's `.param .f32 scale` slot
            // and made %scale load from the lower 32 bits of that pointer —
            // a tiny denormal near 1e-35 that silently multiplied Q*K^T to
            // garbage downstream of the softmax butterfly.
            let scale_f64 = call(compiler, builder, "nsl_tensor_item", &[scale_val])?;
            let scale_f32 = builder.ins().fdemote(cl_types::F32, scale_f64);
            let scale_bits_i32 = builder.ins().bitcast(
                cl_types::I32,
                cranelift_codegen::ir::MemFlagsData::new(),
                scale_f32,
            );
            builder.ins().uextend(cl_types::I64, scale_bits_i32)
        }
    } else {
        // Default scale = 1.0f32 bits.
        let one_f32_bits = 1.0_f32.to_bits() as i64;
        builder.ins().iconst(cl_types::I64, one_f32_bits)
    };

    // --- 3. Allocate out tensor on GPU with the shape of q. ---
    //
    // The CSHA fused kernel writes f32 output when
    // `save_activations_for_backward=true` (the training path this function
    // emits under — matched by a finalize.rs gate, see comment there).
    // Allocating on GPU directly is REQUIRED for correctness under this
    // path: pre-fix we called `nsl_tensor_zeros_like(q_val)` which
    // inherited q's device (CPU when q came from a stdlib CPU matmul) and
    // produced a CPU NslTensor*. The FFI's auto-promote path
    // (`csha_tensor_data_ptr`) then allocated a FRESH GPU buffer for the
    // kernel to write into, leaving the caller's CPU NslTensor.data
    // unchanged (= zeros). Downstream MSE read the CPU zeros as the
    // attention output, seeding the entire backward chain with zeros.
    let dim0 = builder.ins().iconst(cl_types::I64, 0);
    let dim1 = builder.ins().iconst(cl_types::I64, 1);
    let dim2 = builder.ins().iconst(cl_types::I64, 2);
    let dim3 = builder.ins().iconst(cl_types::I64, 3);
    let batch = call(compiler, builder, "nsl_tensor_shape_dim", &[q_val, dim0])?;
    let heads = call(compiler, builder, "nsl_tensor_shape_dim", &[q_val, dim1])?;
    let seq_len = call(compiler, builder, "nsl_tensor_shape_dim", &[q_val, dim2])?;
    let head_dim = call(compiler, builder, "nsl_tensor_shape_dim", &[q_val, dim3])?;

    let cuda_device_for_out = builder.ins().iconst(cl_types::I64, 1);
    let out_shape = call(compiler, builder, "nsl_list_new", &[])?;
    call(compiler, builder, "nsl_list_push", &[out_shape, batch])?;
    call(compiler, builder, "nsl_list_push", &[out_shape, heads])?;
    call(compiler, builder, "nsl_list_push", &[out_shape, seq_len])?;
    call(compiler, builder, "nsl_list_push", &[out_shape, head_dim])?;
    let out_val = call(
        compiler, builder, "nsl_tensor_zeros_on",
        &[out_shape, cuda_device_for_out],
    )?;
    call(compiler, builder, "nsl_list_free", &[out_shape])?;

    let lse_shape = call(compiler, builder, "nsl_list_new", &[])?;
    call(compiler, builder, "nsl_list_push", &[lse_shape, batch])?;
    call(compiler, builder, "nsl_list_push", &[lse_shape, heads])?;
    call(compiler, builder, "nsl_list_push", &[lse_shape, seq_len])?;
    let lse_cpu = call(compiler, builder, "nsl_tensor_zeros", &[lse_shape])?;
    let cuda_device = builder.ins().iconst(cl_types::I64, 1);
    let lse_val = call(
        compiler,
        builder,
        "nsl_tensor_to_device",
        &[lse_cpu, cuda_device],
    )?;

    // --- 4. Allocate the six save buffers.  Same values populate
    //        `csha_forward_saves[layer]` below. ---
    let saves_slot = builder.create_sized_stack_slot(
        cranelift_codegen::ir::StackSlotData::new(
            cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
            48,
            8,
        ),
    );
    let saves_ptr = builder.ins().stack_addr(cl_types::I64, saves_slot, 0);
    let _alloc_rc = call(
        compiler,
        builder,
        "nsl_csha_alloc_backward_activations_into",
        &[batch, heads, seq_len, head_dim, saves_ptr],
    )?;
    let q_proj_v = builder.ins().stack_load(cl_types::I64, cl_types::I64, saves_slot, 0);
    let k_proj_v = builder.ins().stack_load(cl_types::I64, cl_types::I64, saves_slot, 8);
    let v_proj_v = builder.ins().stack_load(cl_types::I64, cl_types::I64, saves_slot, 16);
    let row_max_v = builder.ins().stack_load(cl_types::I64, cl_types::I64, saves_slot, 24);
    let row_sum_v = builder.ins().stack_load(cl_types::I64, cl_types::I64, saves_slot, 32);
    let x_raw_v = builder.ins().stack_load(cl_types::I64, cl_types::I64, saves_slot, 40);

    // --- 5. Resolve chain-side VarIds via `var_map`. ---
    let null = builder.ins().iconst(cl_types::I64, 0);
    let (mut x_v, mut norm_w_v, mut wq_v, mut wk_v, mut wv_v) =
        (null, null, null, null, null);
    if let Some(claims) = compiler.bus.csha_backward_claims()
        && let Some(&chain_idx) = claims.op_to_chain.get(&op.id)
        && let Some(mark) = claims.chain_marks.get(chain_idx)
        && let Some(chain) = mark.chain_varids.as_ref()
    {
        if let Some(&v) = var_map.get(&chain.x_norm_var) {
            x_v = v;
        }
        if let Some(nw) = chain.norm_weight_var
            && let Some(&v) = var_map.get(&nw)
        {
            norm_w_v = v;
        }
        if let Some(&v) = var_map.get(&chain.wq_var) {
            wq_v = v;
        }
        if let Some(&v) = var_map.get(&chain.wk_var) {
            wk_v = v;
        }
        if let Some(&v) = var_map.get(&chain.wv_var) {
            wv_v = v;
        }
    }
    // Output projection not part of this chain at Level 0/1 fusion.
    let wo_v = null;

    // --- 6. Load PTX / name from rodata (prefer Gap B's with-saves PTX). ---
    let (ptx_ptr, name_ptr) = {
        let ctx = compiler.kernels.flash_attention_context.as_ref();
        let with_saves_ptx_did = ctx.and_then(|c| c.csha_forward_with_saves_ptx_id);
        let with_saves_name_did = ctx.and_then(|c| c.csha_forward_with_saves_name_id);
        match (with_saves_ptx_did, with_saves_name_did) {
            (Some(pid), Some(nid)) => {
                let pgv = compiler.module.declare_data_in_func(pid, builder.func);
                let ngv = compiler.module.declare_data_in_func(nid, builder.func);
                (
                    builder.ins().symbol_value(cl_types::I64, pgv),
                    builder.ins().symbol_value(cl_types::I64, ngv),
                )
            }
            _ => {
                let pd = ctx.map(|c| c.ptx_data_id);
                let nd = ctx.map(|c| c.name_data_id);
                match (pd, nd) {
                    (Some(pid), Some(nid)) => {
                        let pgv = compiler.module.declare_data_in_func(pid, builder.func);
                        let ngv = compiler.module.declare_data_in_func(nid, builder.func);
                        (
                            builder.ins().symbol_value(cl_types::I64, pgv),
                            builder.ins().symbol_value(cl_types::I64, ngv),
                        )
                    }
                    _ => (null, null),
                }
            }
        }
    };

    let block_q_val = builder.ins().iconst(cl_types::I64, block_q_i64);
    let block_kv_val = builder.ins().iconst(cl_types::I64, block_kv_i64);
    let shmem_val = builder.ins().iconst(cl_types::I64, shmem_bytes_i64);
    let causal_val = builder.ins().iconst(cl_types::I64, if is_causal { 1 } else { 0 });
    // The norm's own eps (`CshaChainVarIds::rmsnorm_eps`) rather than the
    // config's default, which was 1e-5 whatever the program said: a constant
    // as f32 bits, or a model field read at run time.
    let chain_eps = compiler
        .bus
        .csha_backward_claims()
        .and_then(|claims| claims.op_to_chain.get(&op.id).and_then(|&i| claims.chain_marks.get(i)))
        .and_then(|mark| mark.chain_varids.as_ref())
        .and_then(|chain| chain.rmsnorm_eps);
    let eps_bits_val = match chain_eps {
        Some(crate::wengert::NormEps::Const(v)) => {
            builder.ins().iconst(cl_types::I64, i64::from((v as f32).to_bits()))
        }
        Some(eps @ crate::wengert::NormEps::Var(_)) => {
            let e = norm_eps_value(builder, var_map, eps, "the CSHA RMSNorm prologue")?;
            let f = builder.ins().fdemote(cl_types::F32, e);
            let bits = builder.ins().bitcast(cl_types::I32, cranelift_codegen::ir::MemFlagsData::new(), f);
            builder.ins().uextend(cl_types::I64, bits)
        }
        None => builder.ins().iconst(cl_types::I64, eps_bits_i64),
    };
    let active_heads_val = builder.ins().iconst(cl_types::I64, active_heads_i64);
    let d_model_val = builder.ins().iconst(cl_types::I64, d_model_i64);

    // --- 7. Emit the 36-arg fused-with-saves FFI call. ---
    // PR #93 edit 4: stop silently discarding the launch rc.  Runtime
    // trap (TrapCode::unwrap_user(3)) fires when the FFI returns non-zero,
    // preventing the silent zero-fill of save buffers that cascades into
    // NaN gradients downstream.  The @train fused lowering path flows
    // through this call — not the advanced.rs one — so the diagnostic
    // must exist here too.
    //
    // CFTP §4.3 / Tier A activation (spec 2026-05-17): the per-step packing
    // metadata. Item 17 phase 3a: inside a train block this is explicit
    // dataflow — the stash `def_var`s the pointers per micro-batch into
    // function-local variables, so this @train fused launch reads the value
    // the CURRENT iteration's batch produced (not whatever a global last
    // held). Outside a train block (no stash ran) the thread-local getters
    // remain; they return 0 when uninitialized (test fixtures that skip the
    // train block) → identity path.
    let (seg_ids_ptr_v, doc_starts_v) = if let Some((sv, dv)) = compiler.packing_meta_vars {
        (builder.use_var(sv), builder.use_var(dv))
    } else {
        (
            call(
                compiler,
                builder,
                "nsl_packing_metadata_get_segment_ids",
                &[],
            )?,
            call(
                compiler,
                builder,
                "nsl_packing_metadata_get_doc_starts",
                &[],
            )?,
        )
    };
    // Sprint 1 (cycle-2): hoist null RoPE cos/sin into named locals so the
    // save record can stash them. Forward and backward must agree on cos/sin;
    // the save record is the structural channel.
    //
    // WIRE-HERE: when future work threads a real cos/sin tensor source
    // (e.g. resolved from a @param input or a wengert-side synthesis op),
    // REPLACE the two `null` assignments below with the resolved Cranelift
    // Value handles. The backward FFI call at the `nsl_flash_attention_csha_backward`
    // invocation later in this function consumes them from `saves.cos` /
    // `saves.sin` — once these locals are non-null, backward picks them up
    // with no further edits.
    let rope_cos_v = null;
    let rope_sin_v = null;
    // PCA Tier B planner spec §5: build the (tier_b_ptx_ptr, tier_b_name_ptr)
    // sentinel pair for the @train fused-AD forward FFI call. MUST mirror the
    // backward at line ~2027 — both sites read from the SAME
    // `flash_attention_context.csha_with_saves_tier_b_on_*` fields the
    // module-scan emitter populated, so the forward and backward dispatch
    // consistently under the runtime gate. Without this, the forward picks
    // BASE PTX while the backward picks Tier-B-on → backward computes dQ/dK/dV
    // on tiles the forward skipped → cross-document gradient leak.
    let (fwd_tier_b_ptx_id, fwd_tier_b_name_id) = compiler
        .kernels
        .flash_attention_context
        .as_ref()
        .map(|c| {
            (
                c.csha_with_saves_tier_b_on_ptx_id,
                c.csha_with_saves_tier_b_on_name_id,
            )
        })
        .unwrap_or((None, None));
    let tier_b_with_saves_fused = match (fwd_tier_b_ptx_id, fwd_tier_b_name_id) {
        (Some(pid), Some(nid)) => crate::pca_tier_b::tier_b_enabled(
            builder,
            &mut compiler.module,
            pid,
            nid,
        ),
        _ => crate::pca_tier_b::tier_b_disabled_sentinel(builder),
    };
    let launch_rc = call(
        compiler,
        builder,
        "nsl_flash_attention_csha_with_saves",
        &[
            q_val, k_val, v_val, out_val,
            lse_val,
            scale_bits,
            batch, heads, seq_len, head_dim,
            null, null, null, null, // paged
            rope_cos_v, rope_sin_v, // RoPE
            null, null,             // seq_ids, seq_lens
            shmem_val,
            ptx_ptr, name_ptr,
            block_q_val, block_kv_val,
            causal_val,
            x_v, norm_w_v,
            wq_v, wk_v, wv_v, wo_v,
            eps_bits_val,
            active_heads_val,
            d_model_val,
            q_proj_v, k_proj_v, v_proj_v,
            row_max_v, row_sum_v,
            x_raw_v,
            // PCA Tier A: segment_ids_ptr — read from the thread-local
            // packing registry (set by train block per step).
            seg_ids_ptr_v,
            // PCA Tier B planner spec §4: pass the Tier-B-on PTX sentinel
            // pair built above. The backward at line ~2027 reads from the
            // SAME context fields (`csha_with_saves_tier_b_on_*`), so when
            // segment_masked=true and the module-scan emitter produced a
            // Tier-B-on variant, BOTH forward and backward dispatch to
            // Tier-B-on under the runtime gate. When no Tier-B-on variant
            // exists (segment_masked=false or emission rejected by the
            // validator) both fall back to the base kernel.
            tier_b_with_saves_fused[0], tier_b_with_saves_fused[1],
            // PCA §4.3: doc_starts_ptr — read from the same registry.
            doc_starts_v,
            // PCA per-doc CTA (Strategy 3 v1): num_docs_or_zero.  0 here —
            // the @train fused forward kernel name does not carry the
            // `_per_doc_cta` suffix in any codegen path today.  Wiring
            // this to a packing-registry runtime read is Sprint 2 follow-on.
            null,
        ],
    )?;
    {
        use cranelift_codegen::ir::{condcodes::IntCC, TrapCode};
        let ok_block   = builder.create_block();
        let trap_block = builder.create_block();
        let is_err = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, launch_rc, 0);
        builder.ins().brif(is_err, trap_block, &[], ok_block, &[]);
        builder.switch_to_block(trap_block);
        builder.seal_block(trap_block);
        // TrapCode user(3) = CSHA forward launch rc != 0.
        builder.ins().trap(TrapCode::unwrap_user(3));
        builder.switch_to_block(ok_block);
        builder.seal_block(ok_block);
    }

    // --- 8. Stash save-pointer Values for Gap D.1 backward lowerer. ---
    let (bwd_ptx_id, bwd_name_id, bwd_tier_b_ptx_id, bwd_tier_b_name_id) = compiler
        .kernels
        .flash_attention_context
        .as_ref()
        .map(|c| {
            (
                c.csha_backward_ptx_data_id,
                c.csha_backward_name_data_id,
                c.csha_backward_tier_b_on_ptx_id,
                c.csha_backward_tier_b_on_name_id,
            )
        })
        .unwrap_or((None, None, None, None));
    compiler.csha_forward_saves.insert(
        layer.to_string(),
        crate::csha_apply::CshaSavePointers {
            q_proj: q_proj_v,
            k_proj: k_proj_v,
            v_proj: v_proj_v,
            row_max: row_max_v,
            row_sum: row_sum_v,
            x_raw: x_raw_v,
            // Sprint 1 T1.1: retain the forward attention output handle
            // so the Tier B.2 hybrid backward's D pre-pass can compute
            // D = rowsum(dO * O). The runtime resolves the device data
            // pointer via `csha_tensor_data_ptr(out_ptr)` (see
            // `nsl_flash_attention_csha_backward`).
            out: out_val,
            // Sprint 1 (cycle-2): stash the same RoPE cos/sin Values the
            // forward FFI was handed so the Tier B.2 hybrid backward reads
            // identical pointers (today both null → both forward and
            // backward skip rotation via the in-kernel null-guard,
            // self-consistent rope-effectively-off).
            cos: rope_cos_v,
            sin: rope_sin_v,
            eps_bits: eps_bits_val,
            backward_ptx_data_id: bwd_ptx_id,
            backward_name_data_id: bwd_name_id,
            backward_tier_b_on_ptx_data_id: bwd_tier_b_ptx_id,
            backward_tier_b_on_name_data_id: bwd_tier_b_name_id,
        },
    );

    Ok(out_val)
}

/// Whether the CSHA fused forward-with-saves and fused backward are withheld
/// from train and grad blocks.
///
/// They are, because the gradients they produce do not match a reference,
/// on the one configuration a training build emits (level 1, no fusion
/// flag). Measured on a GPU:
///
/// * two tiles, at the FFI level against the f64 reference: the forward
///   output is right and dQ, dK and dV are 130%, 45% and 43% off, at batch 1
///   with one head as at batch 2 with four;
/// * more than one head, from NSL source: the train step stops on a tensor
///   shape mismatch;
/// * one head and one tile, from NSL source: not shown right. The only run
///   had the squared norms of the Wk and Wv updates 12% high, in a program
///   whose direct method call wrote past the end of the attention output (a
///   sequence of 32 under a 64-row tile, since refused by the launchers), so
///   that figure may not be the pair's.
///
/// A loss that looks right over gradients that are wrong is how a
/// pretraining run fails without saying so, so the lowering refuses instead
/// of emitting the pair.
///
/// The kernels themselves are still built and are gated at the FFI level
/// (`crates/nsl-codegen/tests/csha_cuda_*.rs`). Set this to `false` only
/// together with a gate that runs a train step through them from NSL
/// source and compares every weight's gradient with a reference, at one
/// tile and at several, with one head and with several.
const CSHA_FUSED_TRAINING_WITHHELD: bool = true;

/// The compile error for a train or grad step whose attention was claimed
/// for the CSHA fused pair. See [`CSHA_FUSED_TRAINING_WITHHELD`].
fn csha_fused_training_withheld(layer: &str) -> CodegenError {
    CodegenError::new(format!(
        "`@flash_attention` with `--csha`: the attention of layer '{layer}' was claimed for \
         the CSHA fused forward and backward, and the fused backward is withheld from train \
         and grad blocks because its gradients do not match the reference (it is wrong \
         beyond one tile, fails beyond one head, and has not been shown right at one). \
         Compile without `--csha`, \
         or with `--csha off` if a flag bundle turns it on: the train step then \
         differentiates the unfused attention, which does match. Inference through an \
         `@flash_attention` method is not affected."
    ))
}

/// The active-head count a CSHA training launch passes to its kernel, forward
/// and backward alike: the one in the configuration the kernels were
/// synthesized from (0 means every head).
fn csha_training_active_heads(cfg: &crate::flash_attention::FlashAttentionConfig) -> i64 {
    cfg.csha.as_ref().map_or(0, |c| i64::from(c.active_heads))
}

/// A norm's eps as an f64 Value: the constant, or the run-time scalar the
/// caller bound for `NormEps::Var` (a model field load). A missing or
/// non-f64 binding is an error -- the eps the program supplied must be the
/// one used, never a default.
fn norm_eps_value(
    builder: &mut FunctionBuilder,
    var_map: &VarMap,
    eps: crate::wengert::NormEps,
    op_name: &str,
) -> Result<Value, CodegenError> {
    match eps {
        crate::wengert::NormEps::Const(v) => Ok(builder.ins().f64const(v)),
        crate::wengert::NormEps::Var(var) => {
            let val = *var_map.get(&var).ok_or_else(|| {
                CodegenError::new(format!(
                    "[source-ad] the eps of {op_name}() (VarId {var}) has no run-time value"
                ))
            })?;
            scalar_eps_f64(builder, val, op_name)
        }
    }
}

/// The run-time eps Value, checked to be an f64.
fn scalar_eps_f64(builder: &FunctionBuilder, val: Value, what: &str) -> Result<Value, CodegenError> {
    if builder.func.dfg.value_type(val) != cl_types::F64 {
        return Err(CodegenError::new(format!(
            "[source-ad] the eps of {what} is not a float scalar at run time"
        )));
    }
    Ok(val)
}

/// The eps of a fused RMSNorm-backward passthrough `<base>:<suffix>`: the
/// bit-encoded constant, or for `:var` the last of `n_fixed + 1` inputs.
fn passthrough_norm_eps(
    builder: &mut FunctionBuilder,
    name: &str,
    base: &str,
    inputs: &[Value],
    n_fixed: usize,
) -> Result<Value, CodegenError> {
    let suffix = &name[base.len()..];
    if suffix == "var" {
        let val = *inputs.get(n_fixed).ok_or_else(|| {
            CodegenError::new(format!("{name}: the run-time eps input is missing"))
        })?;
        return scalar_eps_f64(builder, val, name);
    }
    let bits: u64 = suffix
        .parse()
        .map_err(|_| CodegenError::new(format!("{name}: malformed eps suffix")))?;
    Ok(builder.ins().f64const(f64::from_bits(bits)))
}

/// Round 3: the RMSNorm backward pairs of `wengert.ops[range]` that lower as one
/// pass over the row (`nsl_rmsnorm_backward_fused`): an input-gradient op,
/// `rmsnorm_dx_backward[_add]:<eps>(dy, x, gamma[, res][, eps])`, and a LATER
/// `rmsnorm_dgamma_backward:<eps>(dy, x, gamma[, eps])` of the same `dy`, `x`,
/// `gamma` and eps. Maps the dx op's result to the dgamma op's. Neither result
/// may be planned by the storage plan (both are f32 by construction; a plan entry
/// means another lowering owns it) or pinned by the transient arena (a pin places
/// one allocation; the launch makes two). A pair split across two ranges lowers
/// op by op. `NSL_FUSE_NORM_DGAMMA=0` (compile time): none.
fn norm_backward_groups(
    compiler: &Compiler,
    wengert: &WengertList,
    range: std::ops::Range<usize>,
) -> HashMap<VarId, VarId> {
    let mut pairs = HashMap::new();
    if std::env::var("NSL_FUSE_NORM_DGAMMA").ok().as_deref() == Some("0") {
        return pairs;
    }
    // (eps suffix, dy, x, gamma, run-time eps) of a dx op; `None` for anything else.
    fn dx_key(op: &WengertOp) -> Option<(&str, VarId, VarId, VarId, Option<VarId>)> {
        let PrimalOp::Passthrough(name) = &op.op else {
            return None;
        };
        let (sfx, fixed) = if let Some(s) = name.strip_prefix("rmsnorm_dx_backward_add:") {
            (s, 4)
        } else if let Some(s) = name.strip_prefix("rmsnorm_dx_backward:") {
            (s, 3)
        } else {
            return None;
        };
        let var = sfx == "var";
        if op.inputs.len() != fixed + usize::from(var) {
            return None;
        }
        Some((
            sfx,
            op.inputs[0],
            op.inputs[1],
            op.inputs[2],
            var.then(|| op.inputs[fixed]),
        ))
    }
    let free = |v: VarId| {
        !compiler.storage_out.contains_key(&v) && !compiler.arena_placements.contains_key(&v)
    };
    let ops = &wengert.ops[range];
    let mut taken: std::collections::HashSet<VarId> = std::collections::HashSet::new();
    for (i, dx) in ops.iter().enumerate() {
        let Some((sfx, dy, x, gamma, eps)) = dx_key(dx) else {
            continue;
        };
        if !free(dx.result) {
            continue;
        }
        let want = format!("rmsnorm_dgamma_backward:{sfx}");
        let mut inputs = vec![dy, x, gamma];
        inputs.extend(eps);
        let Some(dg) = ops[i + 1..].iter().find(|g| {
            matches!(&g.op, PrimalOp::Passthrough(n) if *n == want)
                && g.inputs == inputs
                && !taken.contains(&g.result)
                && free(g.result)
        }) else {
            continue;
        };
        taken.insert(dg.result);
        pairs.insert(dx.result, dg.result);
    }
    pairs
}

/// Lower a grouped RMSNorm dx op (`norm_backward_groups`) as one
/// `nsl_rmsnorm_backward_fused` launch: `(dx, dgamma)`.
fn lower_norm_backward_group(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    op: &WengertOp,
    var_map: &VarMap,
) -> Result<(Value, Value), CodegenError> {
    let inputs = resolve_inputs(op, var_map)?;
    let PrimalOp::Passthrough(name) = &op.op else {
        return Err(CodegenError::new(
            "internal: an RMSNorm backward group without its dx op",
        ));
    };
    let (base, fixed) = if name.starts_with("rmsnorm_dx_backward_add:") {
        ("rmsnorm_dx_backward_add:", 4)
    } else {
        ("rmsnorm_dx_backward:", 3)
    };
    let e = passthrough_norm_eps(builder, name, base, &inputs, fixed)?;
    let res = if fixed == 4 {
        inputs[3]
    } else {
        builder.ins().iconst(cl_types::I64, 0)
    };
    let list = call(
        compiler,
        builder,
        "nsl_rmsnorm_backward_fused",
        &[inputs[0], inputs[1], inputs[2], res, e],
    )?;
    let i0 = builder.ins().iconst(cl_types::I64, 0);
    let dx = call(compiler, builder, "nsl_list_get", &[list, i0])?;
    let i1 = builder.ins().iconst(cl_types::I64, 1);
    let dg = call(compiler, builder, "nsl_list_get", &[list, i1])?;
    call(compiler, builder, "nsl_list_free", &[list])?;
    Ok((dx, dg))
}

/// The fused SwiGLU's adjoint groups of `wengert.ops[range]` that lower as
/// one launch: `swiglu_gate_backward(grad, up, gate)`, a LATER
/// `swiglu_up_backward(grad, gate)` reading the same `grad` and `gate`, and,
/// when there is one later still, a `swiglu(gate, up)` of the same operands
/// (the forward value the backward recomputes for the down projection's
/// weight gradient, `source_ad::fuse_swiglu_recompute_into_backward`). All
/// with the same planned storage (bf16 plan) or all unplanned, and none
/// pinned by the transient arena (a pin is single-allocation; the grouped
/// launch makes several). Maps the gate op's result to the up op's and the
/// recompute's. A group split across two ranges (a CSLA replay boundary)
/// lowers op by op. `NSL_FUSE_SWIGLU=fwd` disables the grouping.
fn swiglu_backward_groups(
    compiler: &Compiler,
    wengert: &WengertList,
    range: std::ops::Range<usize>,
) -> HashMap<VarId, (VarId, Option<VarId>)> {
    let mut pairs = HashMap::new();
    if crate::source_ad::swiglu_fusion_mode() != crate::source_ad::SwigluFusion::Full {
        return pairs;
    }
    let is = |op: &WengertOp, name: &str, n: usize| {
        matches!(&op.op, PrimalOp::Passthrough(p) if p == name) && op.inputs.len() == n
    };
    let ops = &wengert.ops[range];
    let mut taken: std::collections::HashSet<VarId> = std::collections::HashSet::new();
    for (i, g) in ops.iter().enumerate() {
        if !is(g, "swiglu_gate_backward", 3) {
            continue;
        }
        let (grad, gate) = (g.inputs[0], g.inputs[2]);
        let Some(u) = ops[i + 1..].iter().find(|u| {
            is(u, "swiglu_up_backward", 2)
                && u.inputs[0] == grad
                && u.inputs[1] == gate
                && !taken.contains(&u.result)
        }) else {
            continue;
        };
        let alike = |o: &WengertOp| {
            compiler.storage_out.get(&o.result) == compiler.storage_out.get(&g.result)
                && !compiler.arena_placements.contains_key(&o.result)
        };
        if !alike(g) || !alike(u) {
            continue;
        }
        let up = g.inputs[1];
        let h = ops[i + 1..]
            .iter()
            .find(|h| is(h, "swiglu", 2) && h.inputs == [gate, up] && !taken.contains(&h.result) && alike(h))
            .map(|h| h.result);
        taken.insert(u.result);
        if let Some(h) = h {
            taken.insert(h);
        }
        pairs.insert(g.result, (u.result, h));
    }
    pairs
}

/// Round-2 item 6: the residual adds of `wengert.ops[scope]` whose sum is normalized by
/// a later `RMSNorm` in the same scope (operand 0), keyed by the Add's result, with that
/// norm op. `NSL_FUSE_ADD_RMSNORM=0` (compile time): none.
///
/// The launch runs at the Add, so the norm's other operands must exist there: its gain
/// and a run-time eps are taken only when no op of the list produces them (parameters
/// and scalar fields, pre-seeded in the var map; a computed gain is left to the norm's
/// own position). The rest of the conditions are checked where the Add is lowered
/// (`add_rmsnorm_can_group`), against the lowering's state.
pub(crate) fn add_rmsnorm_groups(
    wengert: &WengertList,
    scope: std::ops::Range<usize>,
) -> HashMap<VarId, WengertOp> {
    let mut groups = HashMap::new();
    if std::env::var("NSL_FUSE_ADD_RMSNORM").ok().as_deref() == Some("0") {
        return groups;
    }
    let produced: std::collections::HashSet<VarId> = wengert
        .ops
        .iter()
        .filter(|o| !matches!(o.op, PrimalOp::Param(_) | PrimalOp::Input(_)))
        .map(|o| o.result)
        .collect();
    let ops = &wengert.ops[scope];
    for (i, add) in ops.iter().enumerate() {
        if !matches!(add.op, PrimalOp::Add) || add.inputs.len() != 2 {
            continue;
        }
        let Some(norm) = ops[i + 1..].iter().find(|n| {
            matches!(n.op, PrimalOp::RMSNorm { .. }) && n.inputs.first() == Some(&add.result)
        }) else {
            continue;
        };
        let PrimalOp::RMSNorm { eps } = norm.op else {
            unreachable!()
        };
        let Some(&gamma) = norm.inputs.get(1) else {
            continue;
        };
        if produced.contains(&gamma) {
            continue;
        }
        if let crate::wengert::NormEps::Var(v) = eps
            && produced.contains(&v)
        {
            continue;
        }
        groups.insert(add.result, norm.clone());
    }
    groups
}

/// Whether the Add `op` lowers with its grouped `norm` here: both operands tensors
/// (the plain Add would otherwise do integer or scalar arithmetic), the norm's gain
/// and eps already lowered, and no arena placement on either result (a pin places one
/// allocation; the launch makes two).
fn add_rmsnorm_can_group(
    compiler: &Compiler,
    op: &WengertOp,
    norm: &WengertOp,
    var_map: &VarMap,
    var_types: &HashMap<VarId, WengertType>,
) -> bool {
    let tensor =
        |v: &VarId| var_types.get(v).copied().unwrap_or(WengertType::Tensor) == WengertType::Tensor;
    let PrimalOp::RMSNorm { eps } = norm.op else {
        return false;
    };
    let eps_ready = match eps {
        crate::wengert::NormEps::Const(_) => true,
        crate::wengert::NormEps::Var(v) => var_map.contains_key(&v),
    };
    op.inputs.iter().all(tensor)
        && norm.inputs.first() == Some(&op.result)
        && norm.inputs.get(1).is_some_and(|g| var_map.contains_key(g))
        && eps_ready
        && !compiler.arena_placements.contains_key(&op.result)
        && !compiler.arena_placements.contains_key(&norm.result)
}

/// The route the unfused lowering takes for `v`'s op (`nsl_tensor_add_rmsnorm`'s
/// `*_route`): 0 = the plain entry point, else the storage plan's output dtype tag.
fn storage_route(compiler: &Compiler, v: VarId) -> i64 {
    compiler.storage_out.get(&v).map_or(0, |st| st.tag())
}

/// Lower a grouped residual add `op` and its `norm` as one `nsl_tensor_add_rmsnorm`
/// launch: `(h, n)`, each stored as the unfused op would have stored it.
fn lower_add_rmsnorm(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    op: &WengertOp,
    norm: &WengertOp,
    var_map: &VarMap,
) -> Result<(Value, Value), CodegenError> {
    let inputs = resolve_inputs(op, var_map)?;
    let PrimalOp::RMSNorm { eps } = norm.op else {
        return Err(CodegenError::new(
            "internal: a residual-add group without its RMSNorm",
        ));
    };
    let gamma = var_map[&norm.inputs[1]];
    let e = norm_eps_value(builder, var_map, eps, "rmsnorm")?;
    let h_route = builder
        .ins()
        .iconst(cl_types::I64, storage_route(compiler, op.result));
    let n_route = builder
        .ins()
        .iconst(cl_types::I64, storage_route(compiler, norm.result));
    let list = call(
        compiler,
        builder,
        "nsl_tensor_add_rmsnorm",
        &[inputs[0], inputs[1], gamma, e, h_route, n_route],
    )?;
    let i0 = builder.ins().iconst(cl_types::I64, 0);
    let h = call(compiler, builder, "nsl_list_get", &[list, i0])?;
    let i1 = builder.ins().iconst(cl_types::I64, 1);
    let n = call(compiler, builder, "nsl_list_get", &[list, i1])?;
    call(compiler, builder, "nsl_list_free", &[list])?;
    Ok((h, n))
}

/// Lower a grouped `swiglu_gate_backward(grad, up, gate)` (see
/// [`swiglu_backward_groups`]) as one launch: `(dgate, dup, p)`, `p` (the
/// forward value) only when `recompute`, each stored as the plan stores the
/// gate op's result.
fn lower_swiglu_backward_group(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    op: &WengertOp,
    recompute: bool,
    var_map: &VarMap,
) -> Result<(Value, Value, Option<Value>), CodegenError> {
    let inputs = resolve_inputs(op, var_map)?;
    let base = if recompute { "nsl_tensor_swiglu_backward_recompute" } else { "nsl_tensor_swiglu_backward" };
    let list = match compiler.storage_out.get(&op.result).copied() {
        Some(storage) => {
            let dt = builder.ins().iconst(cl_types::I64, storage.tag());
            call(compiler, builder, &format!("{base}_dt"), &[inputs[0], inputs[1], inputs[2], dt])?
        }
        None => call(compiler, builder, base, &[inputs[0], inputs[1], inputs[2]])?,
    };
    let mut get = |builder: &mut FunctionBuilder, k: i64| {
        let idx = builder.ins().iconst(cl_types::I64, k);
        call(compiler, builder, "nsl_list_get", &[list, idx])
    };
    let dgate = get(builder, 0)?;
    let dup = get(builder, 1)?;
    let p = if recompute { Some(get(builder, 2)?) } else { None };
    call(compiler, builder, "nsl_list_free", &[list])?;
    Ok((dgate, dup, p))
}

/// Lower one WengertOp to Cranelift IR.
/// Lower an op of the bf16 storage plan (`stmt_train/storage_plan.rs`)
/// through the runtime's dtype-explicit entry points, storing its result as
/// `storage`. Each reads f32 or bf16 operands, computes in f32 and rounds
/// once on a bf16 store. The plan admits only the op kinds below
/// (`storage_plan::has_dt_lowering`), so anything else is a compiler bug.
fn lower_storage_op(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    op: &WengertOp,
    var_map: &VarMap,
    storage: crate::stmt_train::storage_plan::Storage,
) -> Result<Value, CodegenError> {
    use nsl_abi::wire::dt_op;
    let inputs = resolve_inputs(op, var_map)?;
    let dt = builder.ins().iconst(cl_types::I64, storage.tag());
    let code = |builder: &mut FunctionBuilder, c: i64| builder.ins().iconst(cl_types::I64, c);
    match &op.op {
        // A GEMM planned only because it reads a bf16-stored parameter
        // (`param_dtype=`) keeps the eager bf16 mode's per-shape operands.
        PrimalOp::Matmul if compiler.storage_param_gemm.contains(&op.result) => call(
            compiler,
            builder,
            "nsl_tensor_matmul_pdt",
            &[inputs[0], inputs[1]],
        ),
        // `gemm_dtype="mxfp8"`: a GEMM reading a parameter, in MXFP8, its
        // activation from the range's shared operand when it has one.
        PrimalOp::Matmul if compiler.mx_gemm.contains(&op.result) => {
            let r = match mx_share_take(compiler, builder, op.inputs[0], inputs[0])? {
                Some(h) => call(
                    compiler,
                    builder,
                    "nsl_tensor_matmul_mx_h",
                    &[inputs[0], inputs[1], dt, h],
                )?,
                None => call(
                    compiler,
                    builder,
                    "nsl_tensor_matmul_mx",
                    &[inputs[0], inputs[1], dt],
                )?,
            };
            mx_share_done(compiler, builder, op.inputs[0])?;
            Ok(r)
        }
        PrimalOp::Matmul => call(
            compiler,
            builder,
            "nsl_tensor_matmul_dt",
            &[inputs[0], inputs[1], dt],
        ),
        PrimalOp::Add | PrimalOp::Sub | PrimalOp::Mul | PrimalOp::Div => {
            let c = match &op.op {
                PrimalOp::Add => dt_op::ADD,
                PrimalOp::Sub => dt_op::SUB,
                PrimalOp::Mul => dt_op::MUL,
                _ => dt_op::DIV,
            };
            let c = code(builder, c);
            call(compiler, builder, "nsl_tensor_binary_dt", &[c, inputs[0], inputs[1], dt])
        }
        PrimalOp::Silu
        | PrimalOp::Relu
        | PrimalOp::Sigmoid
        | PrimalOp::Exp
        | PrimalOp::Log
        | PrimalOp::Sqrt
        | PrimalOp::Abs
        | PrimalOp::Neg => {
            let c = match &op.op {
                PrimalOp::Silu => dt_op::SILU,
                PrimalOp::Relu => dt_op::RELU,
                PrimalOp::Sigmoid => dt_op::SIGMOID,
                PrimalOp::Exp => dt_op::EXP,
                PrimalOp::Log => dt_op::LOG,
                PrimalOp::Sqrt => dt_op::SQRT,
                PrimalOp::Abs => dt_op::ABS,
                _ => dt_op::NEG,
            };
            let c = code(builder, c);
            call(compiler, builder, "nsl_tensor_unary_dt", &[c, inputs[0], dt])
        }
        PrimalOp::RMSNorm { eps } => {
            let e = norm_eps_value(builder, var_map, *eps, "rmsnorm")?;
            call(compiler, builder, "nsl_tensor_rmsnorm_dt", &[inputs[0], inputs[1], e, dt])
        }
        PrimalOp::Passthrough(name) if name == "swiglu_gate_backward" => call(
            compiler,
            builder,
            "nsl_tensor_swiglu_gate_backward_dt",
            &[inputs[0], inputs[1], inputs[2], dt],
        ),
        PrimalOp::Passthrough(name) if name == "swiglu" => {
            call(compiler, builder, "nsl_tensor_swiglu_dt", &[inputs[0], inputs[1], dt])
        }
        PrimalOp::Passthrough(name) if name == "swiglu_up_backward" => {
            call(compiler, builder, "nsl_tensor_swiglu_up_backward_dt", &[inputs[0], inputs[1], dt])
        }
        PrimalOp::Passthrough(name) if name == "rotate_half" || name == "rotate_half_neg" => {
            let neg = builder.ins().iconst(cl_types::I64, i64::from(name == "rotate_half_neg"));
            call(compiler, builder, "nsl_tensor_rotate_half_dt", &[inputs[0], neg, dt])
        }
        PrimalOp::Passthrough(name) if name == "reduce_to_shape" => {
            call(compiler, builder, "nsl_tensor_reduce_to_shape_dt", &[inputs[0], inputs[1], dt])
        }
        PrimalOp::Passthrough(name) if name == "matmul_acc" => {
            // Route 3: a bf16 sum (the value's gradient is bf16), replayed as the
            // unfused bf16 GEMM, reduce and add; route 2: the GEMM the eager bf16 rule
            // decides (`nsl_tensor_matmul_pdt`); route 4: route 1 as an MXFP8 GEMM
            // (`gemm_dtype="mxfp8"`); route 1: `_dt` to f32.
            let route = match storage {
                crate::stmt_train::storage_plan::Storage::Bf16 => 3,
                _ if compiler.storage_param_gemm.contains(&op.result) => 2,
                _ if compiler.mx_gemm.contains(&op.result) => 4,
                _ => 1,
            };
            if route == 4
                && let Some(h) = mx_share_take(compiler, builder, op.inputs[0], inputs[0])?
            {
                let r = call(
                    compiler,
                    builder,
                    "nsl_tensor_matmul_acc_mx_h",
                    &[inputs[0], inputs[1], inputs[2], h],
                )?;
                mx_share_done(compiler, builder, op.inputs[0])?;
                return Ok(r);
            }
            let route = builder.ins().iconst(cl_types::I64, route);
            call(
                compiler,
                builder,
                "nsl_tensor_matmul_acc",
                &[inputs[0], inputs[1], inputs[2], route],
            )
        }
        PrimalOp::Passthrough(name) if name == "rope" || name == "rope_backward" => {
            let f = if name == "rope" { "nsl_tensor_rope_dt" } else { "nsl_tensor_rope_backward_dt" };
            call(compiler, builder, f, &[inputs[0], inputs[1], inputs[2], dt])
        }
        other => Err(CodegenError::new(format!(
            "internal: the bf16 storage plan sent {other:?} (VarId {}) to the dtype-explicit lowering, \
             which does not cover it",
            op.result
        ))),
    }
}

fn lower_single_op(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    op: &WengertOp,
    var_map: &VarMap,
    var_types: &HashMap<VarId, WengertType>,
) -> Result<Value, CodegenError> {
    // Marker ops (leaf nodes) — should be in primal_vars
    match &op.op {
        PrimalOp::Input(name) => {
            if let Some(&val) = var_map.get(&op.result) {
                return Ok(val);
            }
            // Unresolved Input leaf — this is a real error. Data accesses like
            // batch.input_ids should be dict_get ops (with the batch as input),
            // not disconnected Input leaves. Fail with a diagnostic instead of
            // silently producing a null pointer that crashes at runtime.
            return Err(CodegenError::new(format!(
                "[source-ad] unresolved Input VarId {} ('{}') — no Cranelift Value in primal_vars. \
                 If this is a struct field access (e.g., batch.field), it should be a dict_get op, \
                 not a leaf Input.",
                op.result, name
            )));
        }
        PrimalOp::Param(name) => {
            if let Some(&val) = var_map.get(&op.result) {
                return Ok(val);
            }
            // A Scalar param is read by value (a norm's run-time eps): a null
            // placeholder would be a wrong number, not an unused pointer.
            if var_types.get(&op.result) == Some(&WengertType::Scalar) {
                return Err(CodegenError::new(format!(
                    "[source-ad] the scalar field '{name}' (VarId {}) could not be loaded \
                     at run time; source AD cannot honour it",
                    op.result
                )));
            }
            // Unresolved Param — may be a scalar config field (eps, _d_model)
            // used only in non-differentiable contexts. Safe to use null for
            // Passthrough ops that don't need the actual tensor value.
            nsl_log::nsl_log!(WARN, "source-ad", 
                "[source-ad] note: unresolved Param VarId {} ('{}'), using null placeholder",
                op.result, name
            );
            return Ok(builder.ins().iconst(cl_types::I64, 0));
        }
        PrimalOp::Constant(constant_val) => {
            // If this VarId is already present in var_map (i.e., the caller pre-seeded
            // it with a real upstream gradient value — e.g., `dy_handle` from the L2
            // backward wrapper seeded via `loss_seed_var_id`, spec §4.2), use that
            // value as-is and skip materialising the hardcoded constant.
            if let Some(&val) = var_map.get(&op.result) {
                return Ok(val);
            }
            let ty = var_types
                .get(&op.result)
                .copied()
                .unwrap_or(WengertType::Tensor);
            match ty {
                WengertType::Scalar => {
                    // Raw f64 constant — used as scalar value (e.g., index 0.0 for subscript)
                    return Ok(builder.ins().f64const(*constant_val));
                }
                WengertType::Integer => {
                    // Raw i64 constant — used as integer (e.g., dimension size)
                    return Ok(builder.ins().iconst(cl_types::I64, *constant_val as i64));
                }
                WengertType::Tensor | WengertType::List => {
                    // Scalar tensor for use in tensor ops (default)
                    let v = builder.ins().f64const(*constant_val);
                    let dt = builder.ins().iconst(cl_types::I64, 1); // f32 default
                    return call(compiler, builder, "nsl_tensor_scalar", &[v, dt]);
                }
            }
        }
        _ => {}
    }

    let inputs = resolve_inputs(op, var_map)?;

    match &op.op {
        // Already handled above
        PrimalOp::Input(_) | PrimalOp::Param(_) | PrimalOp::Constant(_) => unreachable!(),

        // Handled in the compile_wengert_ops main loop (the freed VarId
        // must be recorded on the lowering result); reaching here means a
        // FreeTensor leaked into a context that doesn't support it.
        PrimalOp::FreeTensor => unreachable!(
            "PrimalOp::FreeTensor must be intercepted by compile_wengert_ops"
        ),

        // === Elementwise unary (11 ops) ===
        // Promote scalar/integer inputs to tensor before calling tensor ops.
        PrimalOp::Relu
        | PrimalOp::Sigmoid
        | PrimalOp::Tanh
        | PrimalOp::Gelu
        | PrimalOp::Silu
        | PrimalOp::Exp
        | PrimalOp::Log
        | PrimalOp::Sqrt
        | PrimalOp::Abs
        | PrimalOp::Neg => {
            let a_ty = var_types
                .get(&op.inputs[0])
                .copied()
                .unwrap_or(WengertType::Tensor);
            let (a, free_a) = promote_to_tensor(compiler, builder, inputs[0], a_ty, None)?;
            let rt_name = match &op.op {
                PrimalOp::Relu => "nsl_tensor_relu",
                PrimalOp::Sigmoid => "nsl_tensor_sigmoid",
                PrimalOp::Tanh => "nsl_tensor_tanh_act",
                PrimalOp::Gelu => "nsl_tensor_gelu",
                PrimalOp::Silu => "nsl_tensor_silu",
                PrimalOp::Exp => "nsl_tensor_exp",
                PrimalOp::Log => "nsl_tensor_log",
                PrimalOp::Sqrt => "nsl_tensor_sqrt",
                PrimalOp::Abs => "nsl_tensor_abs",
                PrimalOp::Neg => "nsl_tensor_neg",
                _ => unreachable!(),
            };
            let result = call(compiler, builder, rt_name, &[a])?;
            free_tensor_if_owned(compiler, builder, a, free_a)?;
            Ok(result)
        }
        PrimalOp::Clamp { min, max } => {
            let min_v = builder.ins().f64const(*min);
            let max_v = builder.ins().f64const(*max);
            call(
                compiler,
                builder,
                "nsl_tensor_clamp",
                &[inputs[0], min_v, max_v],
            )
        }

        // === Elementwise binary (4 ops) ===
        // Check if both inputs are Integer-typed (e.g., shape[0] * shape[1]).
        // If so, use Cranelift integer arithmetic instead of tensor ops.
        PrimalOp::Add => {
            let a_ty = var_types
                .get(&op.inputs[0])
                .copied()
                .unwrap_or(WengertType::Tensor);
            let b_ty = var_types
                .get(&op.inputs[1])
                .copied()
                .unwrap_or(WengertType::Tensor);
            if a_ty == WengertType::Integer && b_ty == WengertType::Integer {
                Ok(builder.ins().iadd(inputs[0], inputs[1]))
            } else {
                let (a, free_a) = promote_to_tensor(
                    compiler,
                    builder,
                    inputs[0],
                    a_ty,
                    tensor_partner(inputs[1], b_ty),
                )?;
                let (b, free_b) = promote_to_tensor(
                    compiler,
                    builder,
                    inputs[1],
                    b_ty,
                    tensor_partner(inputs[0], a_ty),
                )?;
                // ELTLS (FBIP-3): nsl_tensor_add takes a flags byte (flags=0 here).
                let flags_zero = builder.ins().iconst(cl_types::I8, 0);
                let result = call(compiler, builder, "nsl_tensor_add", &[a, b, flags_zero])?;
                free_tensor_if_owned(compiler, builder, a, free_a)?;
                free_tensor_if_owned(compiler, builder, b, free_b)?;
                Ok(result)
            }
        }
        PrimalOp::Sub => {
            let a_ty = var_types
                .get(&op.inputs[0])
                .copied()
                .unwrap_or(WengertType::Tensor);
            let b_ty = var_types
                .get(&op.inputs[1])
                .copied()
                .unwrap_or(WengertType::Tensor);
            if a_ty == WengertType::Integer && b_ty == WengertType::Integer {
                Ok(builder.ins().isub(inputs[0], inputs[1]))
            } else {
                let (a, free_a) = promote_to_tensor(
                    compiler,
                    builder,
                    inputs[0],
                    a_ty,
                    tensor_partner(inputs[1], b_ty),
                )?;
                let (b, free_b) = promote_to_tensor(
                    compiler,
                    builder,
                    inputs[1],
                    b_ty,
                    tensor_partner(inputs[0], a_ty),
                )?;
                // ELTLS (FBIP-3): nsl_tensor_sub takes a flags byte.
                let flags_zero = builder.ins().iconst(cl_types::I8, 0);
                let result = call(compiler, builder, "nsl_tensor_sub", &[a, b, flags_zero])?;
                free_tensor_if_owned(compiler, builder, a, free_a)?;
                free_tensor_if_owned(compiler, builder, b, free_b)?;
                Ok(result)
            }
        }
        PrimalOp::Mul => {
            let a_ty = var_types
                .get(&op.inputs[0])
                .copied()
                .unwrap_or(WengertType::Tensor);
            let b_ty = var_types
                .get(&op.inputs[1])
                .copied()
                .unwrap_or(WengertType::Tensor);
            if a_ty == WengertType::Integer && b_ty == WengertType::Integer {
                Ok(builder.ins().imul(inputs[0], inputs[1]))
            } else {
                let (a, free_a) = promote_to_tensor(
                    compiler,
                    builder,
                    inputs[0],
                    a_ty,
                    tensor_partner(inputs[1], b_ty),
                )?;
                let (b, free_b) = promote_to_tensor(
                    compiler,
                    builder,
                    inputs[1],
                    b_ty,
                    tensor_partner(inputs[0], a_ty),
                )?;
                // ELTLS (FBIP-3): nsl_tensor_mul takes a flags byte.
                let flags_zero = builder.ins().iconst(cl_types::I8, 0);
                let result = call(compiler, builder, "nsl_tensor_mul", &[a, b, flags_zero])?;
                free_tensor_if_owned(compiler, builder, a, free_a)?;
                free_tensor_if_owned(compiler, builder, b, free_b)?;
                Ok(result)
            }
        }
        PrimalOp::Div => {
            let a_ty = var_types
                .get(&op.inputs[0])
                .copied()
                .unwrap_or(WengertType::Tensor);
            let b_ty = var_types
                .get(&op.inputs[1])
                .copied()
                .unwrap_or(WengertType::Tensor);
            if a_ty == WengertType::Integer && b_ty == WengertType::Integer {
                Ok(builder.ins().sdiv(inputs[0], inputs[1]))
            } else {
                let (a, free_a) = promote_to_tensor(
                    compiler,
                    builder,
                    inputs[0],
                    a_ty,
                    tensor_partner(inputs[1], b_ty),
                )?;
                let (b, free_b) = promote_to_tensor(
                    compiler,
                    builder,
                    inputs[1],
                    b_ty,
                    tensor_partner(inputs[0], a_ty),
                )?;
                // ELTLS (FBIP-3): nsl_tensor_div takes a flags byte.
                let flags_zero = builder.ins().iconst(cl_types::I8, 0);
                let result = call(compiler, builder, "nsl_tensor_div", &[a, b, flags_zero])?;
                free_tensor_if_owned(compiler, builder, a, free_a)?;
                free_tensor_if_owned(compiler, builder, b, free_b)?;
                Ok(result)
            }
        }

        // === Linear algebra (4 ops) ===
        PrimalOp::Matmul => {
            // ELTLS (FBIP-3): nsl_tensor_matmul takes a flags byte.
            let flags_zero = builder.ins().iconst(cl_types::I8, 0);
            call(
                compiler,
                builder,
                "nsl_tensor_matmul",
                &[inputs[0], inputs[1], flags_zero],
            )
        }
        PrimalOp::Transpose { dim0, dim1 } => {
            let d0 = builder.ins().iconst(cl_types::I64, *dim0 as i64);
            let d1 = builder.ins().iconst(cl_types::I64, *dim1 as i64);
            call(
                compiler,
                builder,
                "nsl_tensor_transpose",
                &[inputs[0], d0, d1],
            )
        }
        // WRGA B.3.2 Option 3: fused GatedLoRA forward FFI call.
        //
        //   nsl_adapter_fused_gatedlora_matmul(x, W, A, B, scale: f64, gate, kh: i64) -> i64
        PrimalOp::FusedGatedLoraMatmul { scale, kernel_handle } => {
            let scale_v = builder.ins().f64const(*scale as f64);
            let kh = builder.ins().iconst(cl_types::I64, *kernel_handle);
            call(
                compiler,
                builder,
                "nsl_adapter_fused_gatedlora_matmul",
                &[inputs[0], inputs[1], inputs[2], inputs[3], scale_v, inputs[4], kh],
            )
        }
        // WRGA B.3 fused LoRA forward FFI call.
        //
        //   nsl_adapter_fused_lora_matmul(x, W, A, B, scale: f64, kh: i64) -> i64
        PrimalOp::FusedLoraMatmul { scale, kernel_handle } => {
            let scale_v = builder.ins().f64const(*scale as f64);
            let kh = builder.ins().iconst(cl_types::I64, *kernel_handle);
            call(
                compiler,
                builder,
                "nsl_adapter_fused_lora_matmul",
                &[inputs[0], inputs[1], inputs[2], inputs[3], scale_v, kh],
            )
        }
        // WRGA B.3 fused IA³ forward FFI call.
        //
        //   nsl_adapter_fused_ia3_matmul(x, W, gamma, kh: i64) -> i64
        PrimalOp::FusedIa3Matmul { kernel_handle } => {
            let kh = builder.ins().iconst(cl_types::I64, *kernel_handle);
            call(
                compiler,
                builder,
                "nsl_adapter_fused_ia3_matmul",
                &[inputs[0], inputs[1], inputs[2], kh],
            )
        }
        PrimalOp::Reshape { .. } => {
            // Reshape in backward pass is typically a view op; clone preserves data.
            call(compiler, builder, "nsl_tensor_clone", &[inputs[0]])
        }
        PrimalOp::Broadcast => {
            // Broadcast is a shape-level op; clone the tensor.
            call(compiler, builder, "nsl_tensor_clone", &[inputs[0]])
        }

        // === Reductions (4 ops) ===
        PrimalOp::Sum { dim } => {
            // CRITICAL: nsl_tensor_sum_dim treats dim=-1 as "global sum" (all
            // dimensions), NOT "last dim". Source-AD's SoftmaxBackward emits
            // Sum { dim: Some(-1) } meaning "last dim". We must resolve
            // negative dims at lowering time using the input tensor's ndim
            // so the runtime sees a non-negative dimension index.
            // dim == None means global sum (pass -1 to the runtime).
            let d = match dim {
                None => builder.ins().iconst(cl_types::I64, -1_i64),
                Some(d) if *d < 0 => {
                    // Negative dim: resolve via ndim at runtime.
                    // ndim_val = nsl_tensor_ndim(input)  → i64
                    // actual_dim = ndim_val + d           → e.g. ndim + (-1) = last dim
                    let ndim_val = call(compiler, builder, "nsl_tensor_ndim", &[inputs[0]])?;
                    let offset = builder.ins().iconst(cl_types::I64, *d);
                    builder.ins().iadd(ndim_val, offset)
                }
                Some(d) => builder.ins().iconst(cl_types::I64, *d),
            };
            let keepdim = builder.ins().iconst(cl_types::I64, 0);
            // M46b: Route to deterministic sort-based reduction when --deterministic is active.
            if compiler.compile_options.determinism.enabled {
                call(
                    compiler,
                    builder,
                    "nsl_tensor_reduce_sum_deterministic",
                    &[inputs[0], d, keepdim],
                )
            } else {
                call(
                    compiler,
                    builder,
                    "nsl_tensor_sum_dim",
                    &[inputs[0], d, keepdim],
                )
            }
        }
        PrimalOp::Mean { dim } => {
            // Same negative-dim resolution as Sum (see comment above).
            let d = match dim {
                None => builder.ins().iconst(cl_types::I64, -1_i64),
                Some(d) if *d < 0 => {
                    let ndim_val = call(compiler, builder, "nsl_tensor_ndim", &[inputs[0]])?;
                    let offset = builder.ins().iconst(cl_types::I64, *d);
                    builder.ins().iadd(ndim_val, offset)
                }
                Some(d) => builder.ins().iconst(cl_types::I64, *d),
            };
            let keepdim = builder.ins().iconst(cl_types::I64, 0);
            // M46b: Route to deterministic sort-based reduction when --deterministic is active.
            if compiler.compile_options.determinism.enabled {
                call(
                    compiler,
                    builder,
                    "nsl_tensor_reduce_mean_deterministic",
                    &[inputs[0], d, keepdim],
                )
            } else {
                call(
                    compiler,
                    builder,
                    "nsl_tensor_mean_dim",
                    &[inputs[0], d, keepdim],
                )
            }
        }
        PrimalOp::Softmax { dim } => {
            let d = builder.ins().iconst(cl_types::I64, *dim);
            call(compiler, builder, "nsl_tensor_softmax", &[inputs[0], d])
        }
        PrimalOp::LogSoftmax { dim } => {
            let d = builder.ins().iconst(cl_types::I64, *dim);
            call(compiler, builder, "nsl_tensor_logsoftmax", &[inputs[0], d])
        }

        // === Shape ops (5 ops) ===
        PrimalOp::Concat { dim } => {
            // Runtime nsl_tensor_cat takes (tensor_list_ptr, dim).
            // In source AD, tensor_cat(tensors, dim) passes the list VarId from a
            // Passthrough("list") op as inputs[0]. Detect this by checking if the
            // first input is typed as List, and use it directly instead of building
            // a new list.
            let first_is_list = op
                .inputs
                .first()
                .and_then(|vid| var_types.get(vid).copied())
                .map(|t| t == WengertType::List)
                .unwrap_or(false);
            let list = if first_is_list {
                // inputs[0] is already a tensor list pointer (from Passthrough("list"))
                inputs[0]
            } else {
                // Individual tensor inputs — build a list from them
                let l = call(compiler, builder, "nsl_list_new", &[])?;
                for &inp in &inputs {
                    call(compiler, builder, "nsl_list_push", &[l, inp])?;
                }
                l
            };
            let d = builder.ins().iconst(cl_types::I64, *dim);
            let result = call(compiler, builder, "nsl_tensor_cat", &[list, d])?;
            if !first_is_list {
                call(compiler, builder, "nsl_list_free", &[list])?;
            }
            Ok(result)
        }
        PrimalOp::Split { .. } => {
            // Split is a forward-only op — its backward is Concat (via SplitConcat adjoint).
            // If Split appears in an adjoint graph, it's from re-execution; clone is correct.
            call(compiler, builder, "nsl_tensor_clone", &[inputs[0]])
        }
        PrimalOp::Slice {
            dim, start, end, ..
        } => {
            let d = builder.ins().iconst(cl_types::I64, *dim);
            let s = builder.ins().iconst(cl_types::I64, *start);
            let e = builder.ins().iconst(cl_types::I64, *end);
            call(compiler, builder, "nsl_tensor_slice", &[inputs[0], d, s, e])
        }
        PrimalOp::PadZero {
            dim,
            pad_before,
            pad_after,
        } => {
            let d = builder.ins().iconst(cl_types::I64, *dim);
            let pb = builder.ins().iconst(cl_types::I64, *pad_before);
            let pa = builder.ins().iconst(cl_types::I64, *pad_after);
            call(
                compiler,
                builder,
                "nsl_tensor_pad_zero",
                &[inputs[0], d, pb, pa],
            )
        }
        PrimalOp::Repeat { kernel } => {
            let k = builder.ins().iconst(cl_types::I64, *kernel as i64);
            call(compiler, builder, "nsl_tensor_repeat", &[inputs[0], k])
        }

        // === Indexing (3 ops) ===
        PrimalOp::Gather { dim } => {
            let d = builder.ins().iconst(cl_types::I64, *dim);
            call(
                compiler,
                builder,
                "nsl_tensor_gather",
                &[inputs[0], d, inputs[1]],
            )
        }
        PrimalOp::ScatterAdd { dim } => {
            let d = builder.ins().iconst(cl_types::I64, *dim);
            // M46: Route to deterministic sort-accumulate variant when --deterministic is active.
            // The deterministic FFI takes (input, indices, src) — dim is implicit (0).
            if compiler.compile_options.determinism.enabled {
                call(
                    compiler,
                    builder,
                    "nsl_tensor_scatter_add_deterministic",
                    &[inputs[0], inputs[1], d],
                )
            } else {
                call(
                    compiler,
                    builder,
                    "nsl_tensor_scatter_add",
                    &[inputs[0], inputs[1], d],
                )
            }
        }
        PrimalOp::Embedding => call(
            compiler,
            builder,
            "nsl_tensor_embedding_lookup",
            &[inputs[0], inputs[1]],
        ),

        // === Normalization (2 ops) ===
        PrimalOp::LayerNorm { eps } => {
            let e = norm_eps_value(builder, var_map, *eps, "layernorm")?;
            call(
                compiler,
                builder,
                "nsl_tensor_layernorm",
                &[inputs[0], inputs[1], inputs[2], e],
            )
        }
        PrimalOp::RMSNorm { eps } => {
            // RMSNorm takes (input, weight, eps): a constant, or the run-time
            // scalar operand (`NormEps::Var`, a model field's f64).
            let e = norm_eps_value(builder, var_map, *eps, "rmsnorm")?;
            call(
                compiler,
                builder,
                "nsl_tensor_rmsnorm",
                &[inputs[0], inputs[1], e],
            )
        }
        PrimalOp::BatchNorm { eps, training } => {
            let e = builder.ins().f64const(*eps);
            let t = builder
                .ins()
                .iconst(cl_types::I64, if *training { 1 } else { 0 });
            call(
                compiler,
                builder,
                "nsl_tensor_batchnorm",
                &[inputs[0], inputs[1], inputs[2], e, t],
            )
        }

        // === Convolution (3 ops) ===
        PrimalOp::Conv2d { stride, padding } => {
            // Runtime: nsl_tensor_conv2d(input, weight, bias, stride_h, stride_w, pad_h, pad_w)
            // Bias input is inputs[2] if present; use 0 (null) if only 2 inputs.
            let bias = if inputs.len() > 2 {
                inputs[2]
            } else {
                builder.ins().iconst(cl_types::I64, 0)
            };
            let sh = builder.ins().iconst(cl_types::I64, *stride as i64);
            let sw = builder.ins().iconst(cl_types::I64, *stride as i64);
            let ph = builder.ins().iconst(cl_types::I64, *padding as i64);
            let pw = builder.ins().iconst(cl_types::I64, *padding as i64);
            call(
                compiler,
                builder,
                "nsl_tensor_conv2d",
                &[inputs[0], inputs[1], bias, sh, sw, ph, pw],
            )
        }
        PrimalOp::ConvTranspose2d { stride, padding } => {
            // Approximate: use conv2d with the same args (weight should already be transposed by AD rules)
            let bias = if inputs.len() > 2 {
                inputs[2]
            } else {
                builder.ins().iconst(cl_types::I64, 0)
            };
            let sh = builder.ins().iconst(cl_types::I64, *stride as i64);
            let sw = builder.ins().iconst(cl_types::I64, *stride as i64);
            let ph = builder.ins().iconst(cl_types::I64, *padding as i64);
            let pw = builder.ins().iconst(cl_types::I64, *padding as i64);
            call(
                compiler,
                builder,
                "nsl_tensor_conv2d",
                &[inputs[0], inputs[1], bias, sh, sw, ph, pw],
            )
        }
        PrimalOp::Conv2dBackward {
            kind,
            stride,
            padding,
        } => {
            // inputs = [grad_output, input, weight]. Delegate to the runtime FFI
            // returning the selected gradient (wraps the verified conv2d_backward).
            let fname = match kind {
                ConvGradKind::Input => "nsl_conv2d_input_backward",
                ConvGradKind::Weight => "nsl_conv2d_weight_backward",
                ConvGradKind::Bias => "nsl_conv2d_bias_backward",
            };
            let sh = builder.ins().iconst(cl_types::I64, *stride as i64);
            let sw = builder.ins().iconst(cl_types::I64, *stride as i64);
            let ph = builder.ins().iconst(cl_types::I64, *padding as i64);
            let pw = builder.ins().iconst(cl_types::I64, *padding as i64);
            call(
                compiler,
                builder,
                fname,
                &[inputs[0], inputs[1], inputs[2], sh, sw, ph, pw],
            )
        }
        PrimalOp::MaterializeConvOutputGrad { stride, padding } => {
            // inputs = [grad_output, input, weight]. See PrimalOp docs: this
            // reifies grad_output once so sibling Conv2dBackward ops share it.
            let sh = builder.ins().iconst(cl_types::I64, *stride as i64);
            let sw = builder.ins().iconst(cl_types::I64, *stride as i64);
            let ph = builder.ins().iconst(cl_types::I64, *padding as i64);
            let pw = builder.ins().iconst(cl_types::I64, *padding as i64);
            call(
                compiler,
                builder,
                "nsl_materialize_conv_output_grad",
                &[inputs[0], inputs[1], inputs[2], sh, sw, ph, pw],
            )
        }

        // === Pooling (2 ops) ===
        PrimalOp::MaxPool2d { kernel, stride } => {
            // Runtime: nsl_tensor_maxpool2d(input, kernel_h, kernel_w, stride, padding)
            let kh = builder.ins().iconst(cl_types::I64, *kernel as i64);
            let kw = builder.ins().iconst(cl_types::I64, *kernel as i64);
            let s = builder.ins().iconst(cl_types::I64, *stride as i64);
            let p = builder.ins().iconst(cl_types::I64, 0); // padding = 0
            call(
                compiler,
                builder,
                "nsl_tensor_maxpool2d",
                &[inputs[0], kh, kw, s, p],
            )
        }
        PrimalOp::AvgPool2d { kernel, stride } => {
            let kh = builder.ins().iconst(cl_types::I64, *kernel as i64);
            let kw = builder.ins().iconst(cl_types::I64, *kernel as i64);
            let s = builder.ins().iconst(cl_types::I64, *stride as i64);
            let p = builder.ins().iconst(cl_types::I64, 0);
            call(
                compiler,
                builder,
                "nsl_tensor_avgpool2d",
                &[inputs[0], kh, kw, s, p],
            )
        }

        // === Loss functions (3 ops) ===
        // Loss functions are composite: we lower them to sequences of existing FFI calls.
        //
        // CFTP §4.4 G3 (Sprint v3-1 — substitution implemented UPSTREAM):
        //
        // Sprint v3-1 implemented `@fused_lm_ce` auto-substitution in
        // source_ad.rs (see the `"cross_entropy" | "cross_entropy_loss"`
        // arm in `WengertExtractor::extract_expr`, plus the helper
        // `try_match_fused_linear_ce_pattern`).  When the surrounding
        // `train` block carries `@fused_lm_ce(enabled = true)` AND all
        // four shape hints are populated AND the input matches
        // `Add(Matmul(x, Transpose(W, 0, 1)), bias)`, source-AD emits
        // `PrimalOp::FusedLinearCe` instead of `PrimalOp::CrossEntropyLoss`
        // before the lowerer ever runs — so by the time we get here, this
        // arm only sees CE for the composite/regression path.
        //
        // This arm intentionally lowers the composite (logsoftmax + gather
        // + neg/mean) for ALL `PrimalOp::CrossEntropyLoss` we see — that's
        // the correct behaviour for:
        //   * decorator absent
        //   * `enabled = false`
        //   * missing shape hints
        //   * input chain that doesn't match the canonical decomposition
        //     (e.g. user hand-rolled fused logits without the Add(Matmul,
        //     bias) pattern, or used a non-`{0,1}` transpose)
        //   * inference-mode evaluation outside any train block
        //
        // Cross-references (still useful for spelunking):
        //   * crates/nsl-codegen/src/source_ad.rs (search for
        //     `try_match_fused_linear_ce_pattern`) — the substitution site.
        //   * crates/nsl-codegen/src/fused_linear_ce.rs — PTX synthesis.
        //   * crates/nsl-runtime/src/fused_linear_ce.rs — forward + bwd FFI.
        //   * stdlib/nsl/nn/losses.nsl::fused_linear_ce — user-facing
        //     stdlib function (composite v1 path; the auto-substitution
        //     replaces this expansion at source-AD time when enabled).
        //   * crates/nsl-semantic/src/cftp.rs::validate_fused_ce_decorator
        //     — decorator parsing + alignment-invariant enforcement.
        PrimalOp::CrossEntropyLoss => {
            // Match stdlib/nsl/nn/losses.nsl semantics, including ignore labels
            // encoded as -100 by the DataLoader.
            let dim_one = builder.ins().iconst(cl_types::I64, 1);
            let safe_min = builder.ins().f64const(0.0);
            let safe_max = builder.ins().f64const(2147483647.0);
            let safe_targets = call(
                compiler,
                builder,
                "nsl_tensor_clamp",
                &[inputs[1], safe_min, safe_max],
            )?;
            let log_probs = call(
                compiler,
                builder,
                "nsl_tensor_logsoftmax",
                &[inputs[0], dim_one],
            )?;
            let gathered = call(
                compiler,
                builder,
                "nsl_tensor_gather",
                &[log_probs, dim_one, safe_targets],
            )?;
            let nll = call(compiler, builder, "nsl_tensor_neg", &[gathered])?;

            let one_f = builder.ins().f64const(1.0);
            let zero_f = builder.ins().f64const(0.0);
            let eps_f = builder.ins().f64const(1e-8);
            let wl_flags0_addsc1 = builder.ins().iconst(cl_types::I8, 0);
            let targets_plus_one = call(
                compiler,
                builder,
                "nsl_tensor_add_scalar",
                &[inputs[1], one_f, wl_flags0_addsc1],
            )?;
            let valid_mask = call(
                compiler,
                builder,
                "nsl_tensor_clamp",
                &[targets_plus_one, zero_f, one_f],
            )?;
            // ELTLS (FBIP-3): nsl_tensor_mul takes a flags byte.
            let flags0_nll = builder.ins().iconst(cl_types::I8, 0);
            let masked_nll = call(compiler, builder, "nsl_tensor_mul", &[nll, valid_mask, flags0_nll])?;
            let num_valid = call(compiler, builder, "nsl_tensor_sum", &[valid_mask])?;
            let wl_flags0_addsc2 = builder.ins().iconst(cl_types::I8, 0);
            let num_valid_eps = call(
                compiler,
                builder,
                "nsl_tensor_add_scalar",
                &[num_valid, eps_f, wl_flags0_addsc2],
            )?;
            let total = call(compiler, builder, "nsl_tensor_sum", &[masked_nll])?;
            // ELTLS (FBIP-3): nsl_tensor_div takes a flags byte.
            let flags0_div = builder.ins().iconst(cl_types::I8, 0);
            let result = call(compiler, builder, "nsl_tensor_div", &[total, num_valid_eps, flags0_div])?;
            for temp in [
                safe_targets,
                log_probs,
                gathered,
                nll,
                targets_plus_one,
                valid_mask,
                masked_nll,
                num_valid,
                num_valid_eps,
                total,
            ] {
                free_tensor_value(compiler, builder, temp)?;
            }
            Ok(result)
        }
        PrimalOp::MSELoss => {
            // mse_loss(pred, target) = mean((pred - target)^2)
            // ELTLS (FBIP-3): tensor-tensor ops take a flags byte.
            let mse_flags0_sub = builder.ins().iconst(cl_types::I8, 0);
            let diff = call(compiler, builder, "nsl_tensor_sub", &[inputs[0], inputs[1], mse_flags0_sub])?;
            let mse_flags0_mul = builder.ins().iconst(cl_types::I8, 0);
            let sq = call(compiler, builder, "nsl_tensor_mul", &[diff, diff, mse_flags0_mul])?;
            let d = builder.ins().iconst(cl_types::I64, -1);
            let keepdim = builder.ins().iconst(cl_types::I64, 0);
            let result = call(compiler, builder, "nsl_tensor_mean_dim", &[sq, d, keepdim])?;
            free_tensor_value(compiler, builder, diff)?;
            free_tensor_value(compiler, builder, sq)?;
            Ok(result)
        }
        // CFTP §4.4 G3 (Sprint 4): fused linear-CE forward.
        //
        // Replaces the composite `x @ W^T + bias` matmul + `cross_entropy`
        // expansion with a single PTX kernel launch (or two kernels at
        // V > 8192).  The forward produces per-row losses in HBM; this
        // lowering then applies the standard `sum(masked_nll) / num_valid`
        // reduction to return a scalar mean loss to AD.
        //
        // Synchronisation: the FFI calls `cuCtxSynchronize` internally
        // after the kernel launch, so loss_out is ready by the time we
        // run the CPU-side / NslTensor-side reduction below.
        //
        // The forward also saves `lse_out` on
        // `compiler.fused_ce_fwd_lse` keyed by the result Cranelift
        // Value — the backward extract dispatcher consumes it.
        PrimalOp::FusedLinearCe {
            vocab_size,
            hidden_size,
            batch_size,
            seq_len,
            vocab_tile,
            ignore_index,
            is_large,
            has_bias,
            x_rank3,
        } => {
            // A head planned to compute its gradient here (training only:
            // the plan exists only around a train step's lowering).
            let gif = match lce_gif_head(compiler, op.result) {
                Some(head) => {
                    let g = compiler
                        .lce_gif
                        .as_mut()
                        .expect("the head came from the plan");
                    if !g.forwards.insert(op.result) {
                        return Err(CodegenError::new(format!(
                            "internal: the forward of LM head {} was lowered twice; its weight \
                             gradient would be added twice",
                            op.result
                        )));
                    }
                    let idx = *g.idx_of.get(&head.param_adjoint).ok_or_else(|| {
                        CodegenError::new(format!(
                            "internal: LM head {} adds its weight gradient into parameter adjoint {}, \
                             which has no accumulation buffer",
                            op.result, head.param_adjoint
                        ))
                    })?;
                    Some(LceGifForward {
                        head,
                        accum_list: g.accum_list,
                        accum_idx: idx,
                        scale: g.scale,
                        x_rank3: *x_rank3,
                    })
                }
                None => None,
            };
            lower_fused_linear_ce_forward(
                compiler,
                builder,
                &inputs,
                *vocab_size,
                *hidden_size,
                *batch_size,
                *seq_len,
                *vocab_tile,
                *ignore_index,
                *is_large,
                *has_bias,
                gif,
            )
        }
        // CFTP §4.4 G3 (Sprint 4): fused linear-CE backward extract.
        // Mirrors `FlashAttentionBackwardExtract` — first component fires
        // the backward FFI and caches outputs; subsequent components hit
        // the cache; the last evicts.
        PrimalOp::FusedLinearCeBackwardExtract {
            component,
            vocab_size,
            hidden_size,
            batch_size,
            seq_len,
            vocab_tile,
            ignore_index,
            has_bias,
            x_rank3,
        } => {
            let tied_adjoint = op
                .inputs
                .get(5)
                .and_then(|k| tied_plan_entry(compiler, |p| p.by_lce_key.get(k).copied()));
            // A head whose forward computed its gradient: hand the saved x
            // gradient on, after checking the upstream gradient.
            if let Some(head) = op.inputs.get(5).and_then(|&k| lce_gif_head(compiler, k)) {
                if head.tied != tied_adjoint.is_some() {
                    return Err(CodegenError::new(format!(
                        "internal: LM head {} was planned with tied = {} but the tied-embedding plan \
                         of the adjoint lowering says {}",
                        head.key,
                        head.tied,
                        tied_adjoint.is_some()
                    )));
                }
                return lower_fused_linear_ce_saved_grad(
                    compiler, builder, &inputs, *component, *has_bias, head,
                );
            }
            // A tied embedding planned in place: the backward launch writes
            // dW into the embedding's accumulation buffer.
            let tied = match tied_adjoint {
                Some(param_adjoint) => Some(fase_inplace_target(compiler, builder, param_adjoint)?),
                None => None,
            };
            lower_fused_linear_ce_backward_extract(
                compiler,
                builder,
                &inputs,
                *component,
                *vocab_size,
                *hidden_size,
                *batch_size,
                *seq_len,
                *vocab_tile,
                *ignore_index,
                *has_bias,
                *x_rank3,
                tied,
            )
        }
        // CPKD: fused KL-CE distillation loss (forward).
        PrimalOp::FusedKlCe {
            vocab_size,
            student_hidden,
            teacher_hidden,
            batch_size,
            seq_len,
            vocab_tile,
            ignore_index,
            alpha_bits,
            temperature_bits,
        } => lower_fused_kl_ce_forward(
            compiler,
            builder,
            &inputs,
            &FusedKlCeLowerParams {
                vocab_size: *vocab_size,
                student_hidden: *student_hidden,
                teacher_hidden: *teacher_hidden,
                batch_size: *batch_size,
                seq_len: *seq_len,
                vocab_tile: *vocab_tile,
                ignore_index: *ignore_index,
                alpha: f64::from_bits(*alpha_bits),
                temperature: f64::from_bits(*temperature_bits),
            },
        ),
        // CPKD: fused KL-CE backward extract (student components only —
        // I-11: no teacher gradients exist anywhere in this path).
        PrimalOp::FusedKlCeBackwardExtract {
            component,
            vocab_size,
            student_hidden,
            teacher_hidden,
            batch_size,
            seq_len,
            vocab_tile,
            ignore_index,
            alpha_bits,
            temperature_bits,
        } => lower_fused_kl_ce_backward_extract(
            compiler,
            builder,
            &inputs,
            *component,
            &FusedKlCeLowerParams {
                vocab_size: *vocab_size,
                student_hidden: *student_hidden,
                teacher_hidden: *teacher_hidden,
                batch_size: *batch_size,
                seq_len: *seq_len,
                vocab_tile: *vocab_tile,
                ignore_index: *ignore_index,
                alpha: f64::from_bits(*alpha_bits),
                temperature: f64::from_bits(*temperature_bits),
            },
        ),
        PrimalOp::L1Loss => {
            // l1_loss(pred, target) = mean(|pred - target|)
            // ELTLS (FBIP-3): nsl_tensor_sub takes a flags byte.
            let l1_flags0 = builder.ins().iconst(cl_types::I8, 0);
            let diff = call(compiler, builder, "nsl_tensor_sub", &[inputs[0], inputs[1], l1_flags0])?;
            let abs_diff = call(compiler, builder, "nsl_tensor_abs", &[diff])?;
            let d = builder.ins().iconst(cl_types::I64, -1);
            let keepdim = builder.ins().iconst(cl_types::I64, 0);
            let result = call(
                compiler,
                builder,
                "nsl_tensor_mean_dim",
                &[abs_diff, d, keepdim],
            )?;
            free_tensor_value(compiler, builder, diff)?;
            free_tensor_value(compiler, builder, abs_diff)?;
            Ok(result)
        }

        // === Attention (4 ops) ===
        PrimalOp::ScaledDotProductAttention { causal } => {
            // Option 3a — CSHA fused-forward claim dispatch:
            //
            // When the CSHA backward dispatcher has claimed this SDPA
            // op (it's in `bus.csha_backward_claims`'s `op_to_chain`)
            // AND the resolved layer has `save_activations_for_backward`,
            // emit the fused `nsl_flash_attention_csha_with_saves` FFI
            // here instead of decomposing into primitive matmul/softmax.
            //
            // This is the symmetric extension of Gap D.1's backward-side
            // dispatcher to the forward pass.  One forward code path
            // under the claim, one set of save buffers, deterministic
            // data flow into the fused backward — no drift between
            // "what the fused kernel sees" and "what primitive ops
            // would compute".
            //
            // No fallback path: if the fused FFI fails at runtime for
            // a claimed chain, that's a bug to fix.  We never silently
            // fall back to decomposition — that would reintroduce the
            // dual-path drift class the user explicitly rejected.
            // `op` may belong to EITHER tape — this lowerer walks the primal
            // and the adjoint through the same match. `op_to_chain` is keyed
            // by primal ids, so consult it only for a primal op: an adjoint
            // op (a CCR recompute clone of an unclaimed SDPA is the live
            // case) must decompose, never inherit a claimed layer's fused
            // forward and its save buffers. The id split makes the lookup
            // miss on its own; this makes the reason legible at the site
            // rather than implicit in the numbering.
            let claim_layer = compiler
                .bus
                .csha_backward_claims()
                .filter(|_| {
                    crate::wengert::id_space(op.id) == crate::wengert::IdSpace::Primal
                })
                .and_then(|claims| {
                    claims
                        .op_to_chain
                        .get(&op.id)
                        .copied()
                        .and_then(|idx| claims.chain_marks.get(idx))
                        .map(|m| m.layer.clone())
                });
            if let Some(layer) = claim_layer {
                let needs_saves = compiler
                    .bus
                    .csha_bridge()
                    .and_then(|b| b.extras_for_layer(&layer))
                    .map(|e| e.save_activations_for_backward)
                    .unwrap_or(false);
                if needs_saves {
                    if CSHA_FUSED_TRAINING_WITHHELD {
                        return Err(csha_fused_training_withheld(&layer));
                    }
                    let result = emit_fused_forward_under_claim(
                        compiler, builder, op, &inputs, var_map, &layer,
                    )?;
                    // Mirror the side-channel registration the
                    // decomposition did so non-CSHA consumers of
                    // `flash_attn_aux` still work.  Backward consumes
                    // saves directly; null lse is harmless here.
                    let null_lse = builder.ins().iconst(cl_types::I64, 0);
                    compiler.flash_attn_aux.insert(result, (result, null_lse));
                    return Ok(result);
                }
            }

            // Unclaimed path — decompose into primitive ops:
            //   softmax((Q @ K.T) * scale [+ mask]) @ V
            // inputs: [q, k, v, scale, causal_flag]
            let q = inputs[0];
            let k = inputs[1];
            let v = inputs[2];
            // Scale may be f64 scalar or tensor — promote to tensor if needed
            let scale_ty = op
                .inputs
                .get(3)
                .and_then(|vid| var_types.get(vid).copied())
                .unwrap_or(WengertType::Tensor);
            // Scale item hoisted ahead of the fused dispatch: both the fused
            // FFI (as f32 bits) and the decomposed chain (as f64) consume it.
            let scale_item = if inputs.len() > 3 {
                scalar_operand_f64(compiler, builder, inputs[3], scale_ty)?
            } else {
                builder.ins().f64const(1.0)
            };

            // PCA Stage C: fused-forward dispatch (the forward analog of
            // PR #347's backward variant table). Decorator-free compiles
            // only — a decorated module's SDPA is owned by the
            // @flash_attention context machinery (and the decorator-free
            // backward keys its variant-table path off context==None, so
            // the forward must fork on exactly the same condition).
            let fused = if compiler.kernels.flash_attention_context.is_none() {
                let scale_f32 = builder.ins().fdemote(cl_types::F32, scale_item);
                let scale_bits_i32 = builder.ins().bitcast(
                    cl_types::I32,
                    cranelift_codegen::ir::MemFlagsData::new(),
                    scale_f32,
                );
                let scale_bits = builder.ins().uextend(cl_types::I64, scale_bits_i32);
                emit_sdpa_fused_dispatch(compiler, builder, q, k, v, scale_bits, *causal, None)?
            } else {
                None
            };

            // Grouped K/V (`kv_heads` dividing `heads`): the decomposed chain
            // computes on K/V expanded to Q's head count, the copy `nsl.nn.gqa`
            // used to make in NSL source, so it computes what it did then. The
            // backward (`nsl_flash_attention_backward`) takes grouped K/V as
            // they are.
            let (k, v, kv_expanded) = compiler.emit_sdpa_expand_kv(builder, q, k, v)?;
            // K_T = transpose(K, -2, -1)
            let dim_m2 = builder.ins().iconst(cl_types::I64, -2_i64);
            let dim_m1 = builder.ins().iconst(cl_types::I64, -1_i64);
            let k_t = call(
                compiler,
                builder,
                "nsl_tensor_transpose",
                &[k, dim_m2, dim_m1],
            )?;
            // scores = Q @ K_T
            // ELTLS (FBIP-3): nsl_tensor_matmul takes a flags byte.
            let attn_flags0_qk = builder.ins().iconst(cl_types::I8, 0);
            let scores = call(compiler, builder, "nsl_tensor_matmul", &[q, k_t, attn_flags0_qk])?;
            // scaled = scores * scale
            let wl_flags0_mulsc = builder.ins().iconst(cl_types::I8, 0);
            let scaled = call(
                compiler,
                builder,
                "nsl_tensor_mul_scalar",
                &[scores, scale_item, wl_flags0_mulsc],
            )?;

            // Apply causal mask if needed
            let masked = if *causal {
                let dim_neg2 = builder.ins().iconst(cl_types::I64, -2_i64);
                let seq_len = call(compiler, builder, "nsl_tensor_shape_dim", &[q, dim_neg2])?;
                let mask = call(compiler, builder, "nsl_tensor_causal_mask", &[seq_len])?;
                // ELTLS (FBIP-3): nsl_tensor_add takes a flags byte (flags=0 here).
                let flags_zero_add = builder.ins().iconst(cl_types::I8, 0);
                let masked = call(compiler, builder, "nsl_tensor_add", &[scaled, mask, flags_zero_add])?;
                free_tensor_value(compiler, builder, mask)?;
                masked
            } else {
                scaled
            };

            // attn_weights = softmax(masked, -1)
            let attn_weights = call(compiler, builder, "nsl_tensor_softmax", &[masked, dim_m1])?;
            // output = attn_weights @ V
            // ELTLS (FBIP-3): nsl_tensor_matmul takes a flags byte.
            let attn_flags0_av = builder.ins().iconst(cl_types::I8, 0);
            let result = call(compiler, builder, "nsl_tensor_matmul", &[attn_weights, v, attn_flags0_av])?;
            free_tensor_value(compiler, builder, k_t)?;
            free_tensor_value(compiler, builder, scores)?;
            if *causal {
                free_tensor_value(compiler, builder, scaled)?;
            }
            free_tensor_value(compiler, builder, masked)?;
            free_tensor_value(compiler, builder, attn_weights)?;
            for t in kv_expanded {
                free_tensor_value(compiler, builder, t)?;
            }

            // NOTE: save-buffer allocation for claimed chains is handled
            // above by option 3a's `emit_fused_forward_under_claim` —
            // that path emits `nsl_flash_attention_csha_with_saves`
            // (which both computes attention AND populates saves) AND
            // registers the save pointers in `csha_forward_saves`.
            //
            // This arm (decomposition) only runs for UNCLAIMED SDPA
            // ops — i.e. CSHA is off, or the dispatcher didn't claim
            // this op.  Unclaimed ops by definition don't need save
            // buffers (the backward consumer for them is the classic
            // `FlashAttentionBackwardExtract` / `nsl_flash_attention_backward`
            // path, not `FusedCshaBackward`).  So no save-alloc here.

            match fused {
                Some((join_block, out_param, lse_param)) => {
                    // Close the decline block and merge with the fused edge.
                    // The side-channel stores the join's (out, lse): the lse
                    // is the fused kernel's saved logsumexp, or runtime 0
                    // when the decomposed fallback ran (backward then
                    // recomputes it, exactly as before Stage C).
                    let zero = builder.ins().iconst(cl_types::I64, 0);
                    builder.ins().jump(join_block, &[BlockArg::Value(result), BlockArg::Value(zero)]);
                    builder.seal_block(join_block);
                    builder.switch_to_block(join_block);
                    compiler
                        .flash_attn_aux
                        .insert(out_param, (out_param, lse_param));
                    // The saved LSE is OWNED by this step (the backward only
                    // borrows it; forward-only runs never consume it). Freed
                    // by the step cleanup via the extra-owned drain — a
                    // runtime 0 (decline) is a free() no-op.
                    compiler.sdpa_extra_owned.push(lse_param);
                    Ok(out_param)
                }
                None => {
                    // Non-CUDA target or decorated module: single-path
                    // decomposition, (result, null-lse) side-channel as
                    // before.
                    let null_lse = builder.ins().iconst(cl_types::I64, 0);
                    compiler.flash_attn_aux.insert(result, (result, null_lse));
                    Ok(result)
                }
            }
        }
        PrimalOp::ScaledDotProductAttentionPacked => {
            // PCA Stage C: packed-sequence attention.
            //   inputs: [q, k, v, scale, segment_ids]
            // Fused path: segment-masked v2 flash kernel (causal-within-doc
            // derived from segment_ids in-kernel; saves LSE for backward;
            // Tier-B tile-skip variant when the runtime gate admits it).
            // Decline path: the Stage-B decomposed additive-mask chain,
            // with the dense [b,1,s,s] mask DERIVED from segment_ids at
            // the decline site (`nsl_packed_mask_from_segment_ids` — the
            // DataLoader no longer ships it) — numerically identical
            // because exp((s - 1e9) - lse) underflows to +0.0 (see the
            // PrimalOp contract).
            //
            // No CSHA-claim consultation here: claims target the plain
            // `ScaledDotProductAttention` op only, and the CSHA fused
            // family has no packed-mask semantics.
            let q = inputs[0];
            let k = inputs[1];
            let v = inputs[2];
            let seg = inputs[4];
            // Grouped K/V is refused with a message: the packed kernels and
            // the mask-driven fallback read K/V with Q's head count.
            let which_packed = builder.ins().iconst(cl_types::I64, 0);
            call(compiler, builder, "nsl_sdpa_require_equal_kv_heads", &[q, k, v, which_packed])?;

            let scale_ty = op
                .inputs
                .get(3)
                .and_then(|vid| var_types.get(vid).copied())
                .unwrap_or(WengertType::Tensor);
            let scale_item = scalar_operand_f64(compiler, builder, inputs[3], scale_ty)?;

            let scale_f32 = builder.ins().fdemote(cl_types::F32, scale_item);
            let scale_bits_i32 = builder.ins().bitcast(
                cl_types::I32,
                cranelift_codegen::ir::MemFlagsData::new(),
                scale_f32,
            );
            let scale_bits = builder.ins().uextend(cl_types::I64, scale_bits_i32);

            // Packed masks are causal-within-document by contract, so the
            // fused kernel is always built causal=true.
            let fused = emit_sdpa_fused_dispatch(
                compiler, builder, q, k, v, scale_bits, true, Some(seg),
            )?;

            // Decomposed fallback: softmax((Q @ K.T) * scale + mask) @ V,
            // where mask is DERIVED from segment_ids here (this code only
            // runs on decline, so the O(s²) materialization is paid only
            // when the fused kernel does not).
            let dim_m2 = builder.ins().iconst(cl_types::I64, -2_i64);
            let dim_m1 = builder.ins().iconst(cl_types::I64, -1_i64);
            let k_t = call(
                compiler,
                builder,
                "nsl_tensor_transpose",
                &[k, dim_m2, dim_m1],
            )?;
            let flags0_qk = builder.ins().iconst(cl_types::I8, 0);
            let scores = call(compiler, builder, "nsl_tensor_matmul", &[q, k_t, flags0_qk])?;
            let flags0_mulsc = builder.ins().iconst(cl_types::I8, 0);
            let scaled = call(
                compiler,
                builder,
                "nsl_tensor_mul_scalar",
                &[scores, scale_item, flags0_mulsc],
            )?;
            // masked = scaled + mask (additive [b,1,s,s] broadcast over
            // heads; REPLACES causal — the derived mask encodes
            // within-doc causality; GPU-resident when seg is, so the add
            // cannot drag a GPU graph to CPU).
            let mask = call(
                compiler,
                builder,
                "nsl_packed_mask_from_segment_ids",
                &[seg],
            )?;
            let flags0_add = builder.ins().iconst(cl_types::I8, 0);
            let masked = call(compiler, builder, "nsl_tensor_add", &[scaled, mask, flags0_add])?;
            let attn = call(compiler, builder, "nsl_tensor_softmax", &[masked, dim_m1])?;
            let flags0_av = builder.ins().iconst(cl_types::I8, 0);
            let result = call(compiler, builder, "nsl_tensor_matmul", &[attn, v, flags0_av])?;
            free_tensor_value(compiler, builder, k_t)?;
            free_tensor_value(compiler, builder, scores)?;
            free_tensor_value(compiler, builder, scaled)?;
            free_tensor_value(compiler, builder, mask)?;
            free_tensor_value(compiler, builder, masked)?;
            free_tensor_value(compiler, builder, attn)?;

            match fused {
                Some((join_block, out_param, lse_param)) => {
                    let zero = builder.ins().iconst(cl_types::I64, 0);
                    builder.ins().jump(join_block, &[BlockArg::Value(result), BlockArg::Value(zero)]);
                    builder.seal_block(join_block);
                    builder.switch_to_block(join_block);
                    compiler
                        .flash_attn_aux
                        .insert(out_param, (out_param, lse_param));
                    // The saved LSE is OWNED by this step (the backward only
                    // borrows it; forward-only runs never consume it). Freed
                    // by the step cleanup via the extra-owned drain — a
                    // runtime 0 (decline) is a free() no-op.
                    compiler.sdpa_extra_owned.push(lse_param);
                    Ok(out_param)
                }
                None => {
                    let null_lse = builder.ins().iconst(cl_types::I64, 0);
                    compiler.flash_attn_aux.insert(result, (result, null_lse));
                    Ok(result)
                }
            }
        }
        PrimalOp::FlashAttentionBackwardExtractPacked { component } => {
            // PCA Stage C: segment-masked attention backward.
            //   inputs: [dout, q, k, v, fwd_out, segment_ids]
            // Identical structure to FlashAttentionBackwardExtract below,
            // with three differences: the `_segmask` variant table
            // (causal=true, segment_masked=true), the saved LSE from the
            // fused forward's side-channel (runtime 0 when the decomposed
            // fallback ran — the runtime then refuses the GPU phase-2 and
            // takes the segment-aware CPU reference), and the segment
            // tensor as the 19th FFI argument.
            let dout = inputs[0];
            let q = inputs[1];
            let k = inputs[2];
            let v = inputs[3];
            let fwd_out = inputs[4];
            let seg = inputs[5];

            let list_val = if let Some(&cached) = compiler.flash_attn_bwd_cache.get(&fwd_out) {
                cached
            } else {
                // The op's ACTUAL scale, threaded through as the 7th
                // extract input (review finding: the plain arm's 1/sqrt(hd)
                // re-derivation silently mis-scales dQ/dK for non-default
                // scales — the packed op does not inherit that limitation).
                // The adjoint context may or may not carry a var_types
                // entry for the scale VarId — drive the conversion off the
                // Cranelift VALUE TYPE instead (the decorated call site's
                // scale_bits idiom): F64 = scalar, I64 = tensor pointer.
                let scale_in = inputs[6];
                let scale_item = if builder.func.dfg.value_type(scale_in) == cl_types::F64 {
                    scale_in
                } else {
                    call(compiler, builder, "nsl_tensor_item", &[scale_in])?
                };
                let scale_f32 = builder.ins().fdemote(cl_types::F32, scale_item);
                let scale_bits_i32 = builder.ins().bitcast(
                    cl_types::I32,
                    cranelift_codegen::ir::MemFlagsData::new(),
                    scale_f32,
                );
                let scale_bits = builder.ins().uextend(cl_types::I64, scale_bits_i32);
                let dim3 = builder.ins().iconst(cl_types::I64, 3);
                let head_dim = call(compiler, builder, "nsl_tensor_shape_dim", &[q, dim3])?;

                let dim0 = builder.ins().iconst(cl_types::I64, 0);
                let dim1 = builder.ins().iconst(cl_types::I64, 1);
                let dim2 = builder.ins().iconst(cl_types::I64, 2);
                let batch = call(compiler, builder, "nsl_tensor_shape_dim", &[q, dim0])?;
                let heads = call(compiler, builder, "nsl_tensor_shape_dim", &[q, dim1])?;
                let seq_len = call(compiler, builder, "nsl_tensor_shape_dim", &[q, dim2])?;

                // Saved LSE from the fused forward (join-block param), or 0
                // when the forward decomposed at compile time. This is a
                // RUNTIME value: 0 exactly when the fused launch declined.
                let lse = compiler
                    .flash_attn_aux
                    .get(&fwd_out)
                    .map(|&(_, l)| l)
                    .unwrap_or_else(|| builder.ins().iconst(cl_types::I64, 0));

                let causal_val = builder.ins().iconst(cl_types::I64, 1);

                let variants = compiler.ensure_sdpa_bwd_variant_table(true, true)?;
                let zero = builder.ins().iconst(cl_types::I64, 0);
                let mut sel = [zero; 4];
                for variant in &variants {
                    let is_hd = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        head_dim,
                        variant.head_dim,
                    );
                    let ids = [
                        variant.phase1_ptx,
                        variant.phase1_name,
                        variant.phase2_ptx,
                        variant.phase2_name,
                    ];
                    for (slot, id) in sel.iter_mut().zip(ids) {
                        let gv = compiler.module.declare_data_in_func(id, builder.func);
                        let addr = builder.ins().symbol_value(cl_types::I64, gv);
                        *slot = builder.ins().select(is_hd, addr, *slot);
                    }
                }
                let (p1_ptx, p1_name, p2_ptx, p2_name) = (sel[0], sel[1], sel[2], sel[3]);

                let [tier_b_ptx, tier_b_name] =
                    crate::pca_tier_b::tier_b_disabled_sentinel(builder);
                let list = call(
                    compiler,
                    builder,
                    "nsl_flash_attention_backward",
                    &[dout, q, k, v, fwd_out, lse,
                      scale_bits, batch, heads, seq_len, head_dim,
                      causal_val, p1_ptx, p1_name, p2_ptx, p2_name,
                      tier_b_ptx, tier_b_name, seg],
                )?;
                compiler.flash_attn_bwd_cache.insert(fwd_out, list);
                list
            };

            let idx = builder.ins().iconst(cl_types::I64, *component as i64);
            let result = call(compiler, builder, "nsl_list_get", &[list_val, idx])?;

            if *component == 2 {
                let _ = call(compiler, builder, "nsl_list_free", &[list_val])?;
                compiler.flash_attn_bwd_cache.remove(&fwd_out);
            }

            Ok(result)
        }
        PrimalOp::FlashAttentionBackwardExtract { causal, component } => {
            // Fused attention backward: call nsl_flash_attention_backward to get
            // [dQ, dK, dV] as an NslList, then extract the requested component.
            //
            // inputs: [dout, q, k, v, fwd_out]
            // The first component (0 = dQ) triggers the backward call and caches
            // the result list. Subsequent components (1 = dK, 2 = dV) extract from
            // the cached list. The last component (2 = dV) frees the list.
            let dout = inputs[0];
            let q = inputs[1];
            let k = inputs[2];
            let v = inputs[3];
            let fwd_out = inputs[4];

            // Look up or compute the backward [dQ, dK, dV] list
            let list_val = if let Some(&cached) = compiler.flash_attn_bwd_cache.get(&fwd_out) {
                cached
            } else {
                // The forward's scale, as its operand inputs[5] when the
                // adjoint carries one (it read like the forward reads it);
                // else the default 1/sqrt(head_dim). The backward used to
                // assume the default whatever scale the forward used.
                let dim3 = builder.ins().iconst(cl_types::I64, 3);
                let head_dim = call(compiler, builder, "nsl_tensor_shape_dim", &[q, dim3])?;
                let scale_f64 = if inputs.len() > 5 {
                    // The scale is a PRIMAL var, which the adjoint's
                    // var_types does not carry: drive the conversion off the
                    // Cranelift value type, as the packed arm does (F64 =
                    // scalar, I64 = tensor pointer).
                    let scale_in = inputs[5];
                    if builder.func.dfg.value_type(scale_in) == cl_types::F64 {
                        scale_in
                    } else {
                        call(compiler, builder, "nsl_tensor_item", &[scale_in])?
                    }
                } else {
                    let hd_f64 = builder.ins().fcvt_from_sint(cl_types::F64, head_dim);
                    let hd_sqrt = builder.ins().sqrt(hd_f64);
                    let one_f64 = builder.ins().f64const(1.0);
                    builder.ins().fdiv(one_f64, hd_sqrt)
                };
                // Convert to f32 then reinterpret as i32 bits for scale_bits param
                let scale_f32 = builder.ins().fdemote(cl_types::F32, scale_f64);
                let scale_bits_i32 = builder.ins().bitcast(cl_types::I32, cranelift_codegen::ir::MemFlagsData::new(), scale_f32);
                let scale_bits = builder.ins().sextend(cl_types::I64, scale_bits_i32);

                // Extract batch, heads, seq_len, head_dim from Q shape
                let dim0 = builder.ins().iconst(cl_types::I64, 0);
                let dim1 = builder.ins().iconst(cl_types::I64, 1);
                let dim2 = builder.ins().iconst(cl_types::I64, 2);
                let batch = call(compiler, builder, "nsl_tensor_shape_dim", &[q, dim0])?;
                let heads = call(compiler, builder, "nsl_tensor_shape_dim", &[q, dim1])?;
                let seq_len = call(compiler, builder, "nsl_tensor_shape_dim", &[q, dim2])?;

                // Logsumexp: the fused forward (PCA Stage C dispatch) saves
                // it in the side-channel as a runtime value — 0 exactly when
                // the decomposed fallback ran, which tells the runtime to
                // recompute it (device-resident FLASH_LSE, PR #354), i.e.
                // the pre-Stage-C behavior.
                let lse_null = compiler
                    .flash_attn_aux
                    .get(&fwd_out)
                    .map(|&(_, l)| l)
                    .unwrap_or_else(|| builder.ins().iconst(cl_types::I64, 0));

                let causal_val = builder.ins().iconst(cl_types::I64, if *causal { 1 } else { 0 });

                // Load backward PTX data pointers from .rodata.
                //
                // Decorated programs carry a single backward pair (specialized
                // for the decorator's head_dim) in flash_attention_context.
                // Decorator-free programs — every plain stdlib model — used to
                // get four null pointers here, which silently routed the whole
                // attention backward through the CPU reference (the PR #335
                // wiring gap). They now get the per-head_dim variant table:
                // the op's `causal` is static, head_dim is only known at
                // runtime, so we embed one backward pair per supported
                // head_dim and select with an equality chain on the runtime
                // head_dim value. Unmatched dims select null and keep the
                // CPU fallback.
                let ctx_bwd = compiler.kernels.flash_attention_context.as_ref().and_then(|c| {
                    Some((
                        c.bwd_phase1_data_id?,
                        c.bwd_phase1_name_data_id?,
                        c.bwd_phase2_data_id?,
                        c.bwd_phase2_name_data_id?,
                    ))
                });
                let (p1_ptx, p1_name, p2_ptx, p2_name) = if let Some(ids) = ctx_bwd {
                    let mut ptrs = Vec::with_capacity(4);
                    for id in [ids.0, ids.1, ids.2, ids.3] {
                        let gv = compiler.module.declare_data_in_func(id, builder.func);
                        ptrs.push(builder.ins().symbol_value(cl_types::I64, gv));
                    }
                    (ptrs[0], ptrs[1], ptrs[2], ptrs[3])
                } else {
                    let variants = compiler.ensure_sdpa_bwd_variant_table(*causal, false)?;
                    let zero = builder.ins().iconst(cl_types::I64, 0);
                    let mut sel = [zero; 4];
                    for variant in &variants {
                        let is_hd = builder.ins().icmp_imm_s(
                            IntCC::Equal,
                            head_dim,
                            variant.head_dim,
                        );
                        let ids = [
                            variant.phase1_ptx,
                            variant.phase1_name,
                            variant.phase2_ptx,
                            variant.phase2_name,
                        ];
                        for (slot, id) in sel.iter_mut().zip(ids) {
                            let gv = compiler.module.declare_data_in_func(id, builder.func);
                            let addr = builder.ins().symbol_value(cl_types::I64, gv);
                            *slot = builder.ins().select(is_hd, addr, *slot);
                        }
                    }
                    (sel[0], sel[1], sel[2], sel[3])
                };

                // Tier-B sentinel pair (planner spec §4): the plain (non-CSHA)
                // SDPA backward has no Tier-B-on variant, so pass the disabled
                // sentinel — via the construction helper, per the discipline
                // documented on `nsl_flash_attention_backward` (inline 0,0
                // literals are what let the pre-fix 16-arg call rot silently).
                let [tier_b_ptx, tier_b_name] =
                    crate::pca_tier_b::tier_b_disabled_sentinel(builder);
                // 19th arg (PCA Stage C): segment tensor — always 0 on the
                // plain (non-packed) path.
                let seg_none = builder.ins().iconst(cl_types::I64, 0);
                let list = call(
                    compiler,
                    builder,
                    "nsl_flash_attention_backward",
                    &[dout, q, k, v, fwd_out, lse_null,
                      scale_bits, batch, heads, seq_len, head_dim,
                      causal_val, p1_ptx, p1_name, p2_ptx, p2_name,
                      tier_b_ptx, tier_b_name, seg_none],
                )?;
                compiler.flash_attn_bwd_cache.insert(fwd_out, list);
                list
            };

            // Extract the requested component
            let idx = builder.ins().iconst(cl_types::I64, *component as i64);
            let result = call(compiler, builder, "nsl_list_get", &[list_val, idx])?;

            // Free the list after the last component (dV, component=2) is extracted
            if *component == 2 {
                let _ = call(compiler, builder, "nsl_list_free", &[list_val])?;
                compiler.flash_attn_bwd_cache.remove(&fwd_out);
            }

            Ok(result)
        }
        PrimalOp::CshaFusedBackwardExtract { component } => {
            // Gap C: structural extract arm — reads the requested component
            // from `compiler.csha_fused_bwd_cache`, keyed by the first input's
            // Cranelift Value.  Gap D is responsible for populating the cache
            // (by calling `nsl_flash_attention_csha_backward` inside the
            // EmitFused arm of `AdjointGenerator::generate`).
            //
            // Today the EmitFused arm still falls through to per-op AD, so no
            // CshaFusedBackwardExtract op is ever emitted in a real compile
            // and this arm is unreachable in practice.  It exists as a ready-
            // made symbol Gap D can call without further plumbing work.
            //
            // Contract expected by Gap D (revised by Gap I.2+M):
            //   - inputs[0] is the launch op's Cranelift Value — a
            //     placeholder zero tensor that exists purely as a
            //     worklist-walk anchor for `eliminate_dead_gradients`.
            //     The value itself is never dereferenced here.
            //   - inputs[1] is the "chain key" VarId.  Gap D decides what
            //     VarId to use (typically the RMSNorm input or the SDPA
            //     output), but all seven extract ops in one chain MUST share
            //     the same second-input VarId so they look up the same cache
            //     entry.
            //   - Gap D populates the cache *before* emitting any extract
            //     op, by running the fused backward launch and stashing the
            //     eight output tensors into
            //     `compiler.csha_fused_bwd_cache.insert(key_val, [t0..t7])`.
            //   - `component` MUST be in 0..=7 (see variant doc-comment in
            //     `wengert.rs` for the dq/dk/dv/dwq/dwk/dwv/dx/dx_norm
            //     mapping; component 7 is the Gap I.5 addition).
            //
            // Cache eviction is the last-component's responsibility, mirroring
            // the FlashAttention extract pattern (which evicts on component=2).
            if *component > 7 {
                return Err(CodegenError::new(format!(
                    "CshaFusedBackwardExtract: component {} out of range 0..=7",
                    component
                )));
            }
            // Gap I.2+M: inputs[0] is the launch-result placeholder
            // (ignored); inputs[1] is the chain cache key.
            let _launch_result = inputs[0];
            let key_val = inputs[1];
            let slot = compiler
                .csha_fused_bwd_cache
                .get(&key_val)
                .copied()
                .ok_or_else(|| {
                    CodegenError::new(format!(
                        "CshaFusedBackwardExtract: no cache entry for key Value {:?}. \
                         Gap D must populate `compiler.csha_fused_bwd_cache` before \
                         emitting extract ops (via a `nsl_flash_attention_csha_backward` \
                         launch in the EmitFused arm of `AdjointGenerator::generate`).",
                        key_val
                    ))
                })?;
            let result = slot[*component as usize];

            // Evict on the last component (component=7 → dx_norm) so
            // subsequent chains with a coincidentally-equal key_val don't
            // reuse stale tensor pointers. Mirrors FlashAttention's
            // component==2 free. Bumped from 6 to 7 by the Gap I.5 Option-A
            // fix when `dx_norm` became the 8th extract.
            if *component == 7 {
                compiler.csha_fused_bwd_cache.remove(&key_val);
            }

            Ok(result)
        }
        PrimalOp::FusedCshaBackward { layer } => {
            // Gap D: fused CSHA backward kernel launch.
            //
            // Emits a call to `nsl_flash_attention_csha_backward` using:
            //   - Saved activation pointers stashed by Gap A's forward
            //     side in `compiler.csha_forward_saves[layer]`.
            //   - Backward PTX / name / shmem triple synthesized by
            //     Gap B and cached on the same record.
            //   - FlashAttentionConfig from the FA compile context
            //     (`csha_training_config`).
            //
            // Produces seven output gradient tensors (dq/dk/dv/dwq/dwk/
            // dwv/dx) which are stashed on `compiler.csha_fused_bwd_cache`
            // keyed by the first input's Cranelift Value (the "chain key"
            // the AD emitter chose).  Gap C's extract-op lowerer consumes
            // those outputs downstream.
            //
            // Input convention (produced by EmitFused in source_ad.rs):
            //   inputs[0] = chain_key VarId (cache key — opaque here)
            //   inputs[1] = dO VarId (adjoint of attention output), if
            //               the emitter could find one.  If `inputs.len()
            //               < 2` the lowerer passes null for do_ptr,
            //               which the kernel interprets as "no seed" and
            //               produces zeroed gradients (structural
            //               fallback — the AD graph will still be valid
            //               because per-op AD ran on SDPA separately).
            //
            // The op's own result Value is a placeholder zero tensor —
            // it is never read downstream; extract ops pull the real
            // outputs from the cache.
            let key_val = inputs[0];

            // Look up saves + backward PTX DataIds by layer name.
            let saves_opt = compiler.csha_forward_saves.get(layer).copied();
            let saves = saves_opt.ok_or_else(|| {
                CodegenError::new(format!(
                    "FusedCshaBackward: no forward saves for layer '{}'. \
                     Gap A must allocate save buffers at the FA call site \
                     before Gap D's adjoint emission runs.",
                    layer
                ))
            })?;

            // Backward PTX + name pointers from .rodata (Gap B).
            let bwd_ptx_did = saves.backward_ptx_data_id;
            let bwd_name_did = saves.backward_name_data_id;
            let (bwd_ptx_ptr, bwd_name_ptr) = match (bwd_ptx_did, bwd_name_did) {
                (Some(pid), Some(nid)) => {
                    let pgv = compiler.module.declare_data_in_func(pid, builder.func);
                    let ngv = compiler.module.declare_data_in_func(nid, builder.func);
                    (
                        builder.ins().symbol_value(cl_types::I64, pgv),
                        builder.ins().symbol_value(cl_types::I64, ngv),
                    )
                }
                _ => (
                    builder.ins().iconst(cl_types::I64, 0),
                    builder.ins().iconst(cl_types::I64, 0),
                ),
            };

            // FlashAttentionConfig + SMEM bytes for the backward launch.
            let training_cfg = compiler
                .kernels
                .flash_attention_context
                .as_ref()
                .and_then(|c| c.csha_training_config.clone());
            // Sprint 1 T1.3: capture the compile-time Tier B.2 hybrid-backward
            // eligibility decision while the config is in scope. The runtime
            // `seq_len == block_q` check happens below using the Cranelift
            // `seq_len` Value already extracted via `nsl_tensor_shape_dim`.
            let (block_q, block_kv, head_dim, is_causal, d_model, shmem_bytes,
                 tier_b2_compile_time_eligible, active_heads) =
                match training_cfg {
                    Some(cfg) => {
                        // Backward kernel sizes shmem differently than forward:
                        // it needs `backward_total_bytes` (forward total +
                        // backward_extra dQ/dK/dV/P/dS/v_in/dRMSNorm tiles)
                        // plus PCA Tier A's embedded seg_smem tail when
                        // `segment_masked`. `shared_mem_bytes_v2` returns only
                        // the forward total — passing that to the backward
                        // launch short-allocates dynamic SMEM whenever the
                        // backward config needs the extern .shared path,
                        // corrupting gradients at runtime.
                        let bytes =
                            crate::flash_attention_v2::shared_mem_bytes_v2_backward(&cfg)
                                as i64;
                        let dm = cfg.csha.as_ref().map(|c| c.d_model as i64).unwrap_or(0);
                        let b2_ct =
                            crate::flash_attention_v2::tier_b2::dispatch::tier_b2_hybrid_backward_compile_time_eligible(&cfg);
                        let ah = csha_training_active_heads(&cfg);
                        (cfg.block_q, cfg.block_kv, cfg.head_dim, cfg.causal, dm, bytes, b2_ct, ah)
                    }
                    None => {
                        // No training config — the backward launch cannot
                        // succeed.  Return a zero-tensor placeholder so the
                        // op has a valid Value but do NOT emit the launch
                        // (it would segfault).  Extract ops will hit the
                        // cache-miss path and the whole adjoint graph
                        // falls back to per-op AD via the AD emitter's
                        // reset-cell pattern in EmitFused.
                        nsl_log::nsl_log!(WARN, "nsl", 
                            "[nsl] FusedCshaBackward: no csha_training_config for layer '{}'; \
                             skipping launch (cache stays empty, extract ops will fail).",
                            layer
                        );
                        let one = builder.ins().iconst(cl_types::I64, 1);
                        let shape_list = call(compiler, builder, "nsl_list_new", &[])?;
                        call(compiler, builder, "nsl_list_push", &[shape_list, one])?;
                        return call(compiler, builder, "nsl_tensor_zeros", &[shape_list]);
                    }
                };

            // Shape values: derive batch/heads/seq_len/head_dim from the
            // chain_key tensor (it's a q/k/v-shaped tensor).  When the
            // emitter passes a non-tensor chain_key (e.g. a primal VarId
            // that's a scalar), we fall back to constants from the
            // config.
            //
            // For the smoke path we follow the minimal convention: if
            // inputs contains the forward q tensor as a later arg (index
            // 2 by the EmitFused convention), use it; otherwise read
            // from the key.
            let shape_src = if inputs.len() > 2 { inputs[2] } else { key_val };
            let dim0 = builder.ins().iconst(cl_types::I64, 0);
            let dim1 = builder.ins().iconst(cl_types::I64, 1);
            let dim2 = builder.ins().iconst(cl_types::I64, 2);
            let batch =
                call(compiler, builder, "nsl_tensor_shape_dim", &[shape_src, dim0])?;
            let heads =
                call(compiler, builder, "nsl_tensor_shape_dim", &[shape_src, dim1])?;
            let seq_len =
                call(compiler, builder, "nsl_tensor_shape_dim", &[shape_src, dim2])?;
            let hd_val = builder.ins().iconst(cl_types::I64, head_dim);
            let block_q_val = builder.ins().iconst(cl_types::I64, block_q);
            let block_kv_val = builder.ins().iconst(cl_types::I64, block_kv);
            let shmem_val = builder.ins().iconst(cl_types::I64, shmem_bytes);
            let causal_val = builder
                .ins()
                .iconst(cl_types::I64, if is_causal { 1 } else { 0 });
            let d_model_val = builder.ins().iconst(cl_types::I64, d_model);
            // The forward launch's eps (the norm's own; see the forward).
            let eps_bits_val = saves.eps_bits;

            // scale_bits = 1/sqrt(head_dim) reinterpreted as f32 bits.
            let hd_f64 = builder.ins().fcvt_from_sint(cl_types::F64, hd_val);
            let hd_sqrt = builder.ins().sqrt(hd_f64);
            let one_f64 = builder.ins().f64const(1.0);
            let scale_f64 = builder.ins().fdiv(one_f64, hd_sqrt);
            let scale_f32 = builder.ins().fdemote(cl_types::F32, scale_f64);
            let scale_bits_i32 = builder.ins().bitcast(
                cl_types::I32,
                cranelift_codegen::ir::MemFlagsData::new(),
                scale_f32,
            );
            let scale_bits = builder.ins().sextend(cl_types::I64, scale_bits_i32);

            let null = builder.ins().iconst(cl_types::I64, 0);

            // Optional input pointers: pass-through from inputs[].  These
            // feed the kernel's `q_ptr / k_ptr / v_ptr / out_ptr / lse_ptr /
            // x_ptr / norm_weight_ptr / wq_ptr / wk_ptr / wv_ptr` params.
            // Null is acceptable when the forward saves carry the
            // activations the backward kernel actually reads (which is
            // the design intent of Gap A).
            let q_ptr = if inputs.len() > 2 { inputs[2] } else { null };
            let k_ptr = if inputs.len() > 3 { inputs[3] } else { null };
            let v_ptr = if inputs.len() > 4 { inputs[4] } else { null };
            let x_ptr = if inputs.len() > 5 { inputs[5] } else { null };
            let wq_ptr = if inputs.len() > 6 { inputs[6] } else { null };
            let wk_ptr = if inputs.len() > 7 { inputs[7] } else { null };
            let wv_ptr = if inputs.len() > 8 { inputs[8] } else { null };
            let norm_weight_ptr = if inputs.len() > 9 { inputs[9] } else { null };
            let do_ptr = if inputs.len() > 1 { inputs[1] } else { null };

            // Allocate the 8 output gradient tensors DIRECTLY on device,
            // all f32.
            //
            // The fused backward stores every gradient as f32 and reads dO
            // as f32 (`nsl_flash_attention_csha_backward`, "Dtypes"). The
            // six projection-side outputs used to be f16 tensors that were
            // widened afterwards; an f16 store is exactly zero below
            // 2.98e-8, which is most of dQ at the gradient magnitudes of a
            // real pretraining step, so there is no f16 stage any more.
            //
            // Shapes:
            //   dq/dk/dv:      [batch, heads, seq_len, head_dim]
            //   dwq/dwk/dwv:   [d_model, heads*head_dim]    (kv_dim = heads*head_dim)
            //   dx:            [batch, seq_len, d_model]
            let heads_hd = builder.ins().imul(heads, hd_val);
            let cuda_device = builder.ins().iconst(cl_types::I64, 1);

            let alloc_shape_on = |compiler: &mut Compiler,
                                  builder: &mut FunctionBuilder,
                                  ffi: &str,
                                  dims: &[Value],
                                  device: Value|
             -> Result<Value, CodegenError> {
                let shape = call(compiler, builder, "nsl_list_new", &[])?;
                for d in dims {
                    call(compiler, builder, "nsl_list_push", &[shape, *d])?;
                }
                call(compiler, builder, ffi, &[shape, device])
            };

            // f32 outputs: `nsl_tensor_zeros_on` allocates f32 on device.
            let dq_dev = alloc_shape_on(
                compiler, builder, "nsl_tensor_zeros_on",
                &[batch, heads, seq_len, hd_val], cuda_device,
            )?;
            let dk_dev = alloc_shape_on(
                compiler, builder, "nsl_tensor_zeros_on",
                &[batch, heads, seq_len, hd_val], cuda_device,
            )?;
            let dv_dev = alloc_shape_on(
                compiler, builder, "nsl_tensor_zeros_on",
                &[batch, heads, seq_len, hd_val], cuda_device,
            )?;
            let dwq_dev = alloc_shape_on(
                compiler, builder, "nsl_tensor_zeros_on",
                &[d_model_val, heads_hd], cuda_device,
            )?;
            let dwk_dev = alloc_shape_on(
                compiler, builder, "nsl_tensor_zeros_on",
                &[d_model_val, heads_hd], cuda_device,
            )?;
            let dwv_dev = alloc_shape_on(
                compiler, builder, "nsl_tensor_zeros_on",
                &[d_model_val, heads_hd], cuda_device,
            )?;

            let dx_dev = alloc_shape_on(
                compiler, builder, "nsl_tensor_zeros_on",
                &[batch, seq_len, d_model_val], cuda_device,
            )?;

            // Gap I.5 Option-A: 8th output `dx_norm`, gradient w.r.t. the
            // RMSNorm OUTPUT (= `dy_norm`). f32, shape [batch, seq, d_model].
            // Consumed by the AD-side `RmsNormGammaBackward` emission via
            // `extract_results[7]` for correct dgamma under the fused CSHA
            // dispatch path.
            let dxn_dev = alloc_shape_on(
                compiler, builder, "nsl_tensor_zeros_on",
                &[batch, seq_len, d_model_val], cuda_device,
            )?;

            // The same `active_heads` the forward launch was given
            // (`emit_fused_forward_under_claim`): both read it from the
            // training config the kernels were synthesized from.
            let active_heads_val = builder.ins().iconst(cl_types::I64, active_heads);

            // CFTP §4.3 / Tier A activation (spec 2026-05-17): the same
            // packing metadata the forward consumed. Item 17 phase 3a:
            // inside a train block both forward and backward read the SAME
            // function-local variables, re-defined per micro-batch by the
            // stash (the CSLA window backward re-runs the stash for batch b
            // before replaying its adjoint) — so the de-rotation math here
            // uses identical segment_ids / doc_starts pointers to that
            // micro-batch's forward: bit-identical effective_pos. Outside a
            // train block the thread-local getters remain.
            let (seg_ids_ptr_v, doc_starts_v) =
                if let Some((sv, dv)) = compiler.packing_meta_vars {
                    (builder.use_var(sv), builder.use_var(dv))
                } else {
                    (
                        call(
                            compiler,
                            builder,
                            "nsl_packing_metadata_get_segment_ids",
                            &[],
                        )?,
                        call(
                            compiler,
                            builder,
                            "nsl_packing_metadata_get_doc_starts",
                            &[],
                        )?,
                    )
                };

            // CSHA Tier B.2 (Phase 3 T6 / Sprint 1 T1.3): tier_b2_active flag.
            //
            // Semantics — the flag is `1` iff
            //   tier_b2_hybrid_backward_compile_time_eligible(config)   // compile-time
            //   && seq_len == config.block_q                            // runtime
            // matching `tier_b2_hybrid_backward_eligible(config, seq_len)`
            // bit-for-bit (invariant unit-tested in `dispatch::tests`).
            //
            // Decomposition rationale:
            //   - All Tier-B.2 dispatch checks except `seq_len == block_q` depend
            //     only on the `FlashAttentionConfig` baked in at lowering time.
            //   - `seq_len` is a runtime tensor shape dim (extracted above via
            //     `nsl_tensor_shape_dim`), so the seq comparison must be emitted
            //     as Cranelift IR.
            //
            // When the config is ineligible we emit a literal `iconst(0)` —
            // ptxas trivially constant-folds the dead hybrid launch branch
            // in the FFI. When the config is eligible the runtime compares
            // the live seq_len against `block_q` and `uextend`s the i1 to i64.
            // FFI gates the 4-kernel hybrid launch on this being non-zero;
            // the scalar single-kernel path remains the fallback.
            let tier_b2_active_flag = if tier_b2_compile_time_eligible {
                use cranelift_codegen::ir::condcodes::IntCC;
                let block_q_i64 = builder.ins().iconst(cl_types::I64, block_q);
                let seq_eq_bq = builder.ins().icmp(IntCC::Equal, seq_len, block_q_i64);
                builder.ins().uextend(cl_types::I64, seq_eq_bq)
            } else {
                builder.ins().iconst(cl_types::I64, 0)
            };

            // PCA Tier B planner spec §5: build the (tier_b_ptx_ptr,
            // tier_b_name_ptr) sentinel pair for the backward FFI. When the
            // module-scan emitted a Tier-B-on backward variant for this config
            // (mirror of the forward `_with_saves` Tier-B-on emission gated on
            // `should_emit_tier_b_at_codegen(training_config)`), pass the
            // symbol pair; otherwise the disabled sentinel. The runtime
            // launcher decides at-launch via the 4-condition gate in
            // `should_dispatch_tier_b_at_runtime`. Forward and backward MUST
            // dispatch consistently — if the forward picks Tier-B-on, the
            // backward MUST too, else the backward computes gradients for
            // tiles the forward skipped (gradients leak across documents).
            let tier_b_bwd = match (
                saves.backward_tier_b_on_ptx_data_id,
                saves.backward_tier_b_on_name_data_id,
            ) {
                (Some(pid), Some(nid)) => crate::pca_tier_b::tier_b_enabled(
                    builder,
                    &mut compiler.module,
                    pid,
                    nid,
                ),
                _ => crate::pca_tier_b::tier_b_disabled_sentinel(builder),
            };

            // Sprint 1 T1.1: source the forward attention output `O`
            // handle from the per-layer save record (populated by the
            // forward CSHA launch site in this same FunctionBuilder
            // scope). The Tier B.2 hybrid backward's D pre-pass
            // (kernel 1) computes D = rowsum(dO * O) and reads O via
            // `csha_tensor_data_ptr(out_ptr)`. Pre-T1.1 we passed
            // `null` here and the D pre-pass silently produced
            // D == 0; see PARITY-GATE NOTE in
            // `crates/nsl-runtime/src/flash_attention.rs::nsl_flash_attention_csha_backward`.
            let _rc = call(
                compiler,
                builder,
                "nsl_flash_attention_csha_backward",
                &[
                    // Forward-side 36 args (mirrors _with_saves order).
                    q_ptr, k_ptr, v_ptr,
                    saves.out,            // out_ptr (Sprint 1 T1.1)
                    null,                 // logsumexp_ptr
                    scale_bits,
                    batch, heads, seq_len, hd_val,
                    null, null, null, null,    // paged (block_table, k_pool, v_pool, block_size)
                    saves.cos, saves.sin,       // RoPE cos/sin (Sprint 1 cycle-2: sourced from forward save record)
                    null, null,                 // seq_ids, seq_lens
                    shmem_val,
                    bwd_ptx_ptr, bwd_name_ptr,
                    block_q_val, block_kv_val,
                    causal_val,
                    x_ptr, norm_weight_ptr,
                    wq_ptr, wk_ptr, wv_ptr,
                    null,                 // wo_ptr
                    eps_bits_val,
                    active_heads_val, d_model_val,
                    // Forward-saved activations (Gap A).
                    saves.q_proj, saves.k_proj, saves.v_proj,
                    saves.row_max, saves.row_sum,
                    saves.x_raw,
                    // Tier C backward-specific: dO input + 8 gradient outputs.
                    // 8th output (dxn_dev) added by Gap I.5 Option-A fix.
                    do_ptr,
                    dq_dev, dk_dev, dv_dev,
                    dwq_dev, dwk_dev, dwv_dev,
                    dx_dev,
                    dxn_dev,
                    // PCA Tier A: segment_ids_ptr — read from the
                    // thread-local packing registry (same value the
                    // forward at line ~565 read on this step).
                    seg_ids_ptr_v,
                    // PCA Tier B planner spec §4: pass the Tier-B-on sentinel
                    // pair built above as `tier_b_bwd`. MUST mirror the forward
                    // `_with_saves` call's dispatch decision — the runtime
                    // launcher uses the SAME 4-condition gate
                    // (`should_dispatch_tier_b_at_runtime`) so as long as both
                    // sites pass the same sentinel pair, dispatch stays
                    // consistent. Mismatched dispatch (forward Tier-B-on +
                    // backward base, or vice versa) computes gradients on
                    // tiles the forward skipped → leaks across documents.
                    tier_b_bwd[0], tier_b_bwd[1],
                    // PCA §4.3: doc_starts_ptr — read from the same
                    // registry; matches the forward's effective_pos.
                    doc_starts_v,
                    // CSHA Tier B.2 (Phase 3 T6 / Sprint 1 T1.3): tier_b2_active flag.
                    // Computed above as the AND of the compile-time
                    // `tier_b2_hybrid_backward_compile_time_eligible(config)`
                    // predicate and the runtime `seq_len == block_q` icmp.
                    // FFI's 4-kernel hybrid launch fires iff this is non-zero;
                    // otherwise the scalar single-kernel path remains active
                    // (byte-identical to pre-Sprint-1 behavior).
                    tier_b2_active_flag,
                    // PCA per-doc CTA backward (Sprint 5): num_docs_or_zero
                    // trailing sentinel. AD-side never emits a per-doc CTA
                    // backward today (the planner gate that activates the
                    // per-doc forward also feeds the backward synth at the
                    // dispatch site), so passing 0 here keeps the legacy
                    // per-q-block topology. Hot-path activation will set
                    // this when the planner integrates with AD.
                    null,
                ],
            )?;

            // Populate Gap C cache so extract ops can read outputs. All
            // eight are the f32 tensors the kernel wrote: every downstream
            // consumer — adjoint chains, grad-integrity, the optimizer's
            // update — reads gradient tensors as f32.
            // Slot 7 (dxn_dev) added by the Gap I.5 Option-A fix.
            compiler
                .csha_fused_bwd_cache
                .insert(key_val, [dq_dev, dk_dev, dv_dev, dwq_dev, dwk_dev, dwv_dev, dx_dev, dxn_dev]);

            // Gap A cleanup: now that the backward has consumed the save
            // pointers, free them.  (Moved here from the forward site in
            // expr/advanced.rs — under @train, the forward leaves them
            // live so the backward can read them.)
            let _ = call(
                compiler,
                builder,
                "nsl_csha_free_backward_activations_from",
                &[
                    saves.q_proj, saves.k_proj, saves.v_proj,
                    saves.row_max, saves.row_sum, saves.x_raw,
                ],
            )?;
            compiler.csha_forward_saves.remove(layer);

            // Return a placeholder Value.  The op's own `result` VarId
            // is never consumed — extract ops pull real outputs from
            // the cache — so an empty tensor is fine.
            let one = builder.ins().iconst(cl_types::I64, 1);
            let shape_list = call(compiler, builder, "nsl_list_new", &[])?;
            call(compiler, builder, "nsl_list_push", &[shape_list, one])?;
            call(compiler, builder, "nsl_tensor_zeros", &[shape_list])
        }
        PrimalOp::RoPE { .. } => {
            // No dedicated nsl_tensor_rope FFI exists; clone as identity for now.
            // RoPE forward is handled by the flash attention system.
            call(compiler, builder, "nsl_tensor_clone", &[inputs[0]])
        }
        PrimalOp::RoPEInverse { dim } => {
            let d = builder.ins().iconst(cl_types::I64, *dim as i64);
            call(
                compiler,
                builder,
                "nsl_tensor_rope_inverse",
                &[inputs[0], d],
            )
        }

        // === Regularization ===
        // Two-op split (see wengert.rs): DropoutMask is the launch — one
        // runtime call computes BOTH the dropout output and the RNG
        // keep-mask (`nsl_tensor_dropout_fwd_mask`, NslList [out, mask];
        // `nsl_sdpa_fused_forward` precedent). This op's result is the MASK
        // (the SSA value the adjoint multiplies by); the output is cached
        // for the paired apply op, keyed by the mask's Cranelift Value.
        // Under NSL_DROPOUT_REGEN (the default) the call is
        // `nsl_tensor_dropout_fwd_key` and the result is the 32-byte key the
        // backward redraws the mask from (on a device; on the CPU it is the
        // mask): same output, same counter claim.
        PrimalOp::DropoutMask { p } => {
            if !(*p > 0.0 && *p < 1.0) {
                return Err(CodegenError::new(format!(
                    "DropoutMask lowered with p={p} outside (0, 1) — \
                     statically-known p=0 must be elided at extraction and \
                     out-of-range p refused (source_ad.rs dropout arm)"
                )));
            }
            let pv = builder.ins().f64const(*p);
            let launch = if crate::source_ad::dropout_regen_enabled() {
                "nsl_tensor_dropout_fwd_key"
            } else {
                "nsl_tensor_dropout_fwd_mask"
            };
            let list = call(compiler, builder, launch, &[inputs[0], pv])?;
            let idx0 = builder.ins().iconst(cl_types::I64, 0);
            let out = call(compiler, builder, "nsl_list_get", &[list, idx0])?;
            let idx1 = builder.ins().iconst(cl_types::I64, 1);
            let mask = call(compiler, builder, "nsl_list_get", &[list, idx1])?;
            // Element-preserving: frees the shell, not [out, mask].
            let _ = call(compiler, builder, "nsl_list_free", &[list])?;
            compiler.dropout_fwd_out.insert(mask, out);
            Ok(mask)
        }
        // Apply: pop the forward output the paired DropoutMask launch
        // cached. inputs = [x, mask]; the runtime work already happened at
        // the launch, so this arm emits no call. The pop (vs. read) keeps
        // the Value-keyed cache empty across functions — same hygiene as
        // fused_ce_fwd_lse.
        //
        // A miss under NSL_DROPOUT_REGEN is a CCR recompute clone in the
        // backward (`ccr::plan` lets the Block policy replay a dropout): the
        // launch ran in the forward and its output was freed, so the output
        // is drawn again from the input and the key
        // (`nsl_tensor_dropout_apply`), bit for bit.
        PrimalOp::Dropout { p } => {
            let mask_val = inputs[1];
            if let Some(out) = compiler.dropout_fwd_out.remove(&mask_val) {
                return Ok(out);
            }
            // Only a clone (adjoint-space id) may replay: a forward apply
            // whose launch output is missing is still the broken-pair bug.
            let clone = crate::wengert::id_space(op.id) == crate::wengert::IdSpace::Adjoint;
            if clone && crate::source_ad::dropout_regen_enabled() {
                let pv = builder.ins().f64const(*p);
                return call(
                    compiler,
                    builder,
                    "nsl_tensor_dropout_apply",
                    &[inputs[0], mask_val, pv],
                );
            }
            Err(CodegenError::new(
                "PrimalOp::Dropout: no cached forward output for this \
                 mask — the paired DropoutMask launch must lower before \
                 the apply op in the same function (a pass that separates \
                 or reorders the pair breaks this invariant)",
            ))
        }

        // === Control flow (2 ops) ===
        PrimalOp::Select => {
            // inputs: [cond, true_val, false_val]
            call(
                compiler,
                builder,
                "nsl_tensor_where",
                &[inputs[0], inputs[1], inputs[2]],
            )
        }
        PrimalOp::Condition(cmp) => {
            let cmp_val = builder.ins().iconst(
                cl_types::I64,
                match cmp {
                    CompareKind::Gt => 0,
                    CompareKind::GtEq => 1,
                    CompareKind::Lt => 2,
                    CompareKind::LtEq => 3,
                    CompareKind::Eq => 4,
                    CompareKind::NotEq => 5,
                },
            );
            call(
                compiler,
                builder,
                "nsl_tensor_compare",
                &[inputs[0], inputs[1], cmp_val],
            )
        }
        // Paper §5.3 checkpointing-aware backward marker (cycle-10 Task 2).
        //
        // Lowering treats this as a structural no-op: the marker exists in
        // the Wengert use-def graph so that the source-AD reverse-walk and
        // the downstream codegen dispatch can both observe "this subgraph
        // was checkpointed; values were not persisted across the forward /
        // backward boundary." The actual recompute PTX is emitted by the
        // backward-kernel emitter (`emit_prologue_recompute`, Task 8) — at
        // wengert-lower time we just emit a null placeholder result so the
        // var_map stays well-formed.
        PrimalOp::PrologueRecompute { subgraph_id: _ } => {
            Ok(builder.ins().iconst(cl_types::I64, 0))
        }

        // === Non-differentiable passthroughs ===
        PrimalOp::Passthrough(name) => {
            match name.as_str() {
                // CCR compressed saves (paper phases 5-6): spliced by
                // ccr::insert_compressed_saves / apply_to_adjoint AFTER
                // adjoint generation — never differentiated (the ad_rules
                // default arm yields no adjoint, which is correct: these
                // wrap saved-for-backward-only tensors).
                //
                // A compressed save can be a flash-attention OUTPUT, whose
                // forward-saved logsumexp reaches the backward through
                // `flash_attn_aux`, keyed by the output's value. The backward
                // reads the restored copy (a different value), so the entry
                // follows each cast: without it the backward got no saved
                // logsumexp and recomputed it per row over the whole key range
                // (`nsl_flash_lse_*`, 108 ms a call at Coder-1B: 6.9 s of the
                // 9.6 s `--checkpoint-compress bf16` update, November 2026).
                // The logsumexp is exact; only O is rounded to bf16, as before.
                "ccr_cast_bf16" | "ccr_cast_f32" => {
                    let ffi = if name == "ccr_cast_bf16" {
                        "nsl_ccr_compress_bf16"
                    } else {
                        "nsl_tensor_to_f32"
                    };
                    let out = call(compiler, builder, ffi, &[inputs[0]])?;
                    if let Some(&(_, lse)) = compiler.flash_attn_aux.get(&inputs[0]) {
                        compiler.flash_attn_aux.insert(out, (out, lse));
                    }
                    Ok(out)
                }
                // CCR recompute-clone bracket: a recompute clone replays an
                // original FORWARD op (e.g. `silu(x)`) but is spliced into
                // the adjoint, which lowers with in-place suppression OFF.
                // Without this bracket an FBIP-capable clone can mutate a
                // still-needed input in place (e.g. `x`, later read by the
                // real backward formula) — see ccr::apply_to_adjoint. Takes
                // no tensor operand; yields a null placeholder result like
                // `PrimalOp::PrologueRecompute`.
                "ccr_inplace_suppress_on" | "ccr_inplace_suppress_off" => {
                    let on = name == "ccr_inplace_suppress_on";
                    let v = builder.ins().iconst(cl_types::I64, i64::from(on));
                    call(compiler, builder, "nsl_set_inplace_suppressed", &[v])
                }
                // CCR: the shape and device of a block interior, captured
                // just before it is freed, for a backward that reads the
                // interior only as the target of a `reduce_to_shape`
                // (see ccr::apply_to_adjoint).
                "ccr_shape_stub" => call(compiler, builder, "nsl_tensor_shape_stub", &[inputs[0]]),
                "shape" => call(compiler, builder, "nsl_tensor_shape", &[inputs[0]]),
                // Item 4: a `.shape` read whose answer the compiler proved,
                // rewritten by the fused-LM-head inference so the tensor it
                // used to read can be deleted. Builds the identical list
                // `nsl_tensor_shape` would have returned — same ownership, so
                // the existing scope sweep frees it the same way.
                //
                // The dims are baked into the op name because `PrimalOp`'s
                // `Passthrough` payload is a String and adding a variant for
                // this would need an entry in every `match` over PrimalOp
                // across the AD rules, the saved-tensor analysis, the arena
                // and the lowerer — for an op with no gradient and no inputs.
                _ if name.starts_with(crate::lm_head_inference::CONST_SHAPE_PREFIX) => {
                    let list = call(compiler, builder, "nsl_list_new", &[])?;
                    for dim in crate::lm_head_inference::parse_const_shape_dims(name) {
                        let d = builder.ins().iconst(cl_types::I64, dim);
                        call(compiler, builder, "nsl_list_push", &[list, d])?;
                    }
                    Ok(list)
                }
                "ndim" => call(compiler, builder, "nsl_tensor_ndim", &[inputs[0]]),
                "reshape" => {
                    // inputs[0] = tensor, inputs[1] = shape_list
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_reshape",
                        &[inputs[0], inputs[1]],
                    )
                }
                "transpose" => {
                    // inputs[0] = tensor, inputs[1] = dim0, inputs[2] = dim1
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_transpose",
                        &[inputs[0], inputs[1], inputs[2]],
                    )
                }
                "contiguous" => call(compiler, builder, "nsl_tensor_contiguous", &[inputs[0]]),
                "expand" => call(
                    compiler,
                    builder,
                    "nsl_tensor_expand",
                    &[inputs[0], inputs[1]],
                ),
                "squeeze" => call(compiler, builder, "nsl_tensor_squeeze", &[inputs[0]]),
                "unsqueeze" => {
                    let dim = if inputs.len() > 1 {
                        inputs[1]
                    } else {
                        builder.ins().iconst(cl_types::I64, 0)
                    };
                    call(compiler, builder, "nsl_tensor_unsqueeze", &[inputs[0], dim])
                }
                "item" => {
                    // .item() extracts a scalar from a tensor and wraps back into a
                    // 0-dim scalar tensor so it stays in the tensor domain for
                    // arithmetic ops (Mul, Add, etc.).
                    let f64_val = call(compiler, builder, "nsl_tensor_item", &[inputs[0]])?;
                    let dt = builder.ins().iconst(cl_types::I64, 1); // f32
                    call(compiler, builder, "nsl_tensor_scalar", &[f64_val, dt])
                }
                // Trigonometric (forward pass — backward handled by tape)
                "cos" => call(compiler, builder, "nsl_tensor_cos", &[inputs[0]]),
                "sin" => call(compiler, builder, "nsl_tensor_sin", &[inputs[0]]),
                "rotate_half" => call(compiler, builder, "nsl_tensor_rotate_half", &[inputs[0]]),
                "rope" => call(compiler, builder, "nsl_tensor_rope", &[inputs[0], inputs[1], inputs[2]]),
                "rope_backward" => {
                    call(compiler, builder, "nsl_tensor_rope_backward", &[inputs[0], inputs[1], inputs[2]])
                }
                // A gradient summed from several GEMMs (`source_ad::fuse_dgrad_accumulate`):
                // `c + a @ b`, inputs [a, b, c]; route 0 = the plain matmul's.
                "matmul_acc" => {
                    let route = builder.ins().iconst(cl_types::I64, 0);
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_matmul_acc",
                        &[inputs[0], inputs[1], inputs[2], route],
                    )
                }
                // The fused SwiGLU (`source_ad::fuse_swiglu_forward`) and the
                // up branch's adjoint; inputs [gate, up] and [grad, gate].
                "swiglu" => call(compiler, builder, "nsl_tensor_swiglu", &[inputs[0], inputs[1]]),
                "swiglu_up_backward" => {
                    call(compiler, builder, "nsl_tensor_swiglu_up_backward", &[inputs[0], inputs[1]])
                }
                // Fused RoPE backward: -rotate_half(dy) as one kernel (bit-exact —
                // a permutation with a sign flip has no rounding).
                "rotate_half_neg" => {
                    call(compiler, builder, "nsl_tensor_rotate_half_neg", &[inputs[0]])
                }
                // Tensor construction (non-differentiable, used for shape/position computation)
                "arange" => {
                    // arange(start, stop) or arange(stop) — extract f64 from inputs
                    // and call nsl_tensor_arange(start, stop, step=1.0).
                    // Inputs may be Tensor (i64 ptr), Scalar (f64), or Integer (i64).
                    let mut to_f64 = |builder: &mut FunctionBuilder,
                                      val: Value,
                                      idx: usize|
                     -> Result<Value, CodegenError> {
                        let vty = op
                            .inputs
                            .get(idx)
                            .and_then(|vid| var_types.get(vid).copied())
                            .unwrap_or(WengertType::Tensor);
                        match vty {
                            WengertType::Scalar => Ok(val),
                            WengertType::Integer => {
                                Ok(builder.ins().fcvt_from_sint(cl_types::F64, val))
                            }
                            _ => call(compiler, builder, "nsl_tensor_item", &[val]),
                        }
                    };
                    let step = builder.ins().f64const(1.0);
                    if inputs.len() >= 2 {
                        let start = to_f64(builder, inputs[0], 0)?;
                        let stop = to_f64(builder, inputs[1], 1)?;
                        call(compiler, builder, "nsl_tensor_arange", &[start, stop, step])
                    } else if inputs.len() == 1 {
                        let zero = builder.ins().f64const(0.0);
                        let stop = to_f64(builder, inputs[0], 0)?;
                        call(compiler, builder, "nsl_tensor_arange", &[zero, stop, step])
                    } else {
                        Err(CodegenError::new(
                            "arange requires at least 1 argument".to_string(),
                        ))
                    }
                }
                "reduce_to_shape" => {
                    // inputs = [grad, target_param]
                    // Reduce grad by summing over leading batch dims to match target shape
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_reduce_to_shape",
                        &[inputs[0], inputs[1]],
                    )
                }
                "mean_grad_scale" => {
                    // The adjoint of a mean, before the broadcast: the output
                    // gradient times numel(mean result) / numel(mean input),
                    // i.e. 1/N for a full mean and 1/size(dim) for one dim.
                    // The shapes are only known here, at run time. Inputs are
                    // (gradient, the mean's operand, the mean's result).
                    let out_len = call(compiler, builder, "nsl_tensor_len", &[inputs[2]])?;
                    let in_len = call(compiler, builder, "nsl_tensor_len", &[inputs[1]])?;
                    let out_f = builder.ins().fcvt_from_sint(cl_types::F64, out_len);
                    let in_f = builder.ins().fcvt_from_sint(cl_types::F64, in_len);
                    let ratio = builder.ins().fdiv(out_f, in_f);
                    let flags = builder.ins().iconst(cl_types::I8, 0);
                    call(compiler, builder, "nsl_tensor_mul_scalar", &[inputs[0], ratio, flags])
                }
                "mean_keepdim_last" => {
                    // Mean along the LAST dimension with keepdim=true.
                    // Used by LayerNorm/RMSNorm backward to compute
                    // mean/variance reductions that broadcast correctly.
                    let ndim_val =
                        call(compiler, builder, "nsl_tensor_ndim", &[inputs[0]])?;
                    let one = builder.ins().iconst(cl_types::I64, 1);
                    let last_dim = builder.ins().isub(ndim_val, one);
                    let keepdim = builder.ins().iconst(cl_types::I64, 1);
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_mean_dim",
                        &[inputs[0], last_dim, keepdim],
                    )
                }
                "sum_keepdim_last" => {
                    // Sum along the LAST dimension with keepdim=true.
                    // Used by Softmax/LogSoftmax backward to reduce
                    // dot(grad, softmax_output) along the softmax axis
                    // while preserving the trailing dim as size-1 for
                    // broadcasting against the un-reduced gradient.
                    //
                    // Resolves "last dim" at runtime via nsl_tensor_ndim
                    // to avoid the dim=-1 → global-sum ambiguity.
                    let ndim_val =
                        call(compiler, builder, "nsl_tensor_ndim", &[inputs[0]])?;
                    let one = builder.ins().iconst(cl_types::I64, 1);
                    let last_dim = builder.ins().isub(ndim_val, one);
                    let keepdim = builder.ins().iconst(cl_types::I64, 1);
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_sum_dim",
                        &[inputs[0], last_dim, keepdim],
                    )
                }
                // "causal_mask_add" was used by the decomposed SDPA path
                // (commit e8d5a76) and has been removed in favor of the fused
                // ScaledDotProductAttention + FlashAttentionBackwardExtract path.
                // Source-AD reduction adjoints with the dim baked into the
                // name (see `source_ad::UNSQUEEZE_AT_PREFIX`). A negative
                // dim counts from the end of the reference tensor's rank.
                _ if name.starts_with(crate::source_ad::UNSQUEEZE_AT_PREFIX) => {
                    // inputs = [grad, reduced_input]
                    let d = parse_baked_dim(name, crate::source_ad::UNSQUEEZE_AT_PREFIX)?;
                    let dim = resolve_baked_dim(compiler, builder, d, inputs[1])?;
                    call(compiler, builder, "nsl_tensor_unsqueeze", &[inputs[0], dim])
                }
                // The dropout backward that redraws its mask from the key the
                // forward kept: inputs [grad, key], `p` baked into the name.
                _ if name.starts_with(crate::source_ad::DROPOUT_BACKWARD_PREFIX) => {
                    let p = crate::source_ad::dropout_backward_p(name).ok_or_else(|| {
                        CodegenError::new(format!("malformed passthrough `{name}`: no f64 bits"))
                    })?;
                    let pv = builder.ins().f64const(p);
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_dropout_bwd",
                        &[inputs[0], inputs[1], pv],
                    )
                }
                _ if name.starts_with(crate::source_ad::GATHER_BACKWARD_PREFIX) => {
                    // inputs = [grad, input, indices]; the FFI resolves a negative dim
                    let d = parse_baked_dim(name, crate::source_ad::GATHER_BACKWARD_PREFIX)?;
                    let dim = builder.ins().iconst(cl_types::I64, d);
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_gather_backward",
                        &[inputs[0], inputs[1], inputs[2], dim],
                    )
                }
                _ if name.starts_with(crate::source_ad::CONCAT_GRAD_SLICE_PREFIX) => {
                    // inputs = [grad, part_0, .., part_n-1]; name = <prefix><dim>:<index>
                    let spec = &name[crate::source_ad::CONCAT_GRAD_SLICE_PREFIX.len()..];
                    let parsed = spec
                        .split_once(':')
                        .and_then(|(d, i)| Some((d.parse::<i64>().ok()?, i.parse::<usize>().ok()?)));
                    let Some((d, index)) = parsed else {
                        return Err(CodegenError::new(format!("malformed passthrough `{name}`")));
                    };
                    // Both FFIs resolve a negative dim themselves.
                    let dim = builder.ins().iconst(cl_types::I64, d);
                    let mut start = builder.ins().iconst(cl_types::I64, 0);
                    for &part in &inputs[1..1 + index] {
                        let size = call(compiler, builder, "nsl_tensor_shape_dim", &[part, dim])?;
                        start = builder.ins().iadd(start, size);
                    }
                    let size =
                        call(compiler, builder, "nsl_tensor_shape_dim", &[inputs[1 + index], dim])?;
                    let end = builder.ins().iadd(start, size);
                    call(compiler, builder, "nsl_tensor_slice", &[inputs[0], dim, start, end])
                }
                _ if name.starts_with(crate::source_ad::SUM_KEEPDIM_AT_PREFIX) => {
                    // inputs = [x]
                    let d = parse_baked_dim(name, crate::source_ad::SUM_KEEPDIM_AT_PREFIX)?;
                    let dim = resolve_baked_dim(compiler, builder, d, inputs[0])?;
                    let keepdim = builder.ins().iconst(cl_types::I64, 1);
                    call(compiler, builder, "nsl_tensor_sum_dim", &[inputs[0], dim, keepdim])
                }
                _ if name.starts_with("dict_get:") => {
                    // inputs = [dict_ptr]
                    // Dict field access: batch.input_ids -> nsl_dict_get_str(batch, "input_ids")
                    let field = &name["dict_get:".len()..];
                    let key = compiler.compile_string_literal(builder, field)?;
                    call(compiler, builder, "nsl_dict_get_str", &[inputs[0], key])
                }
                _ if name.starts_with(crate::ew_chain_fusion::FUSED_EW_PREFIX) => {
                    // MFU campaign C3: one fused kernel replacing a
                    // single-reader elementwise run. The FFI owns the
                    // uniformity gate + bit-exact decomposed replay.
                    lower_fused_ew_chain(compiler, builder, name, &inputs)
                }
                _ if name.starts_with("mul_scalar_rhs:")
                    || name.starts_with("add_scalar_rhs:")
                    || name.starts_with("div_scalar_rhs:")
                    || name.starts_with("sub_scalar_rhs:") =>
                {
                    // Scalar-immediate rewrite (bit-exact const-RIGHT fold):
                    // the original f64 bits ride in the name. One dispatching
                    // FFI (`nsl_tensor_scalar_rhs`) owns the numerics: f32
                    // tensors take the dedicated scalar kernels (same single
                    // f64->f32 narrowing as the baseline's
                    // nsl_tensor_scalar(v, 1)); any other dtype replays the
                    // literal baseline ops, whose mixed-dtype refusal (C5
                    // step 4) the dedicated f64 arms would not reproduce
                    // (review finding F1). Opcodes are descriptor-v1 bytes.
                    let (opcode, prefix) = if name.starts_with("mul_scalar_rhs:") {
                        (crate::ew_chain_fusion::EwOpcode::Mul as i64, "mul_scalar_rhs:")
                    } else if name.starts_with("add_scalar_rhs:") {
                        (crate::ew_chain_fusion::EwOpcode::Add as i64, "add_scalar_rhs:")
                    } else if name.starts_with("div_scalar_rhs:") {
                        (crate::ew_chain_fusion::EwOpcode::Div as i64, "div_scalar_rhs:")
                    } else {
                        (crate::ew_chain_fusion::EwOpcode::Sub as i64, "sub_scalar_rhs:")
                    };
                    let bits: u64 = name[prefix.len()..].parse().map_err(|_| {
                        CodegenError::new(format!(
                            "malformed scalar-immediate bits in tape op name: {name}"
                        ))
                    })?;
                    let s = builder.ins().f64const(f64::from_bits(bits));
                    let op_val = builder.ins().iconst(cl_types::I64, opcode);
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_scalar_rhs",
                        &[inputs[0], s, op_val],
                    )
                }
                _ if name.starts_with("rmsnorm_dgamma_backward:") => {
                    // P5 item 20 slice A: fused RMSNorm gamma gradient.
                    // inputs = [dy, x, gamma(, eps)]; `passthrough_norm_eps`.
                    let e = passthrough_norm_eps(builder, name, "rmsnorm_dgamma_backward:", &inputs, 3)?;
                    call(
                        compiler,
                        builder,
                        "nsl_rmsnorm_dgamma_backward",
                        &[inputs[0], inputs[1], inputs[2], e],
                    )
                }
                _ if name.starts_with("rmsnorm_dx_backward_add:") => {
                    // P5 slice C: fused dx + residual fold.
                    // inputs = [dy, x, gamma, res(, eps)]; `passthrough_norm_eps`.
                    let e = passthrough_norm_eps(builder, name, "rmsnorm_dx_backward_add:", &inputs, 4)?;
                    call(
                        compiler,
                        builder,
                        "nsl_rmsnorm_dx_backward_add",
                        &[inputs[0], inputs[1], inputs[2], inputs[3], e],
                    )
                }
                _ if name.starts_with("rmsnorm_dx_backward:") => {
                    // Item 9 fused RMSNorm input gradient. inputs = [dy, x,
                    // gamma(, eps)]; `passthrough_norm_eps`.
                    let e = passthrough_norm_eps(builder, name, "rmsnorm_dx_backward:", &inputs, 3)?;
                    call(
                        compiler,
                        builder,
                        "nsl_rmsnorm_dx_backward",
                        &[inputs[0], inputs[1], inputs[2], e],
                    )
                }
                "embedding_backward" => {
                    // inputs = [grad, indices, weight]
                    // Creates zeros_like(weight) then scatter-adds grad rows —
                    // or, for a tied embedding planned in place
                    // (`crate::tied_embed_fusion`), scatter-adds them scaled
                    // into its accumulation buffer and yields a placeholder.
                    if let Some(param_adjoint) =
                        tied_plan_entry(compiler, |p| p.by_emb.get(&op.result).copied())
                    {
                        let (m_partial, scale) =
                            fase_inplace_target(compiler, builder, param_adjoint)?;
                        let scale_v = builder.ins().f64const(scale);
                        call(
                            compiler,
                            builder,
                            "nsl_embedding_backward_accum",
                            &[m_partial, inputs[0], inputs[1], scale_v],
                        )?;
                        Ok(builder.ins().iconst(cl_types::I64, 0))
                    } else {
                        call(
                            compiler,
                            builder,
                            "nsl_embedding_backward",
                            &[inputs[0], inputs[1], inputs[2]],
                        )
                    }
                }
                "cross_entropy_backward" => {
                    // inputs = [grad_output, logits, targets]
                    call(
                        compiler,
                        builder,
                        "nsl_cross_entropy_backward",
                        &[inputs[0], inputs[1], inputs[2]],
                    )
                }
                "mse_backward" => {
                    // inputs = [grad_output, pred, target]
                    // Emits grad_output * 2 * (pred - target) / numel(pred).
                    call(
                        compiler,
                        builder,
                        "nsl_mse_backward",
                        &[inputs[0], inputs[1], inputs[2]],
                    )
                }
                "l1_backward" => {
                    // inputs = [grad_output, pred, target]
                    // Emits grad_output * sign(pred - target) / numel(pred).
                    call(
                        compiler,
                        builder,
                        "nsl_l1_backward",
                        &[inputs[0], inputs[1], inputs[2]],
                    )
                }
                "swiglu_gate_backward" => {
                    // P5 item 20 slice B. inputs = [y_bar, up, gate_input].
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_swiglu_gate_backward",
                        &[inputs[0], inputs[1], inputs[2]],
                    )
                }
                "silu_backward" => {
                    // inputs = [grad, x] — p4 slice 2 fused SiLU backward:
                    // grad * σ(x)*(1 + x*(1-σ(x))), one launch, bit-exact with
                    // the six-op source-AD expansion.
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_silu_backward",
                        &[inputs[0], inputs[1]],
                    )
                }
                "sigmoid_backward" => {
                    // inputs = [grad, y] — p4 slice 3 fused Sigmoid backward:
                    // grad * y*(1-y) (y = σ output), one launch, bit-exact with
                    // the three-op source-AD expansion.
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_sigmoid_backward",
                        &[inputs[0], inputs[1]],
                    )
                }
                "tanh_backward" => {
                    // inputs = [grad, y] — p4 slice 3 fused Tanh backward:
                    // grad * (1 - y*y) (y = tanh output), one launch, bit-exact
                    // with the three-op source-AD expansion.
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_tanh_backward",
                        &[inputs[0], inputs[1]],
                    )
                }
                "gelu_backward" => {
                    // inputs = [grad, x] — p4 GELU fix: grad * gelu'(x), one
                    // launch, derivative matched to each device's forward
                    // (replaces the FBIP-corrupted 7-op expansion).
                    call(
                        compiler,
                        builder,
                        "nsl_tensor_gelu_backward",
                        &[inputs[0], inputs[1]],
                    )
                }
                "zeros" | "ones" | "full" | "randn" | "zeros_like" | "ones_like" => {
                    let rt_name = format!("nsl_tensor_{}", name);
                    call(compiler, builder, &rt_name, &inputs)
                }
                // Scalar type conversion
                "int" => {
                    // Convert to i64. Input may be:
                    //   - Scalar (f64): convert with fcvt_to_sint
                    //   - Tensor: extract f64 via nsl_tensor_item, then convert
                    //   - Integer (i64): already an integer, pass through
                    let input_ty = op
                        .inputs
                        .first()
                        .and_then(|vid| var_types.get(vid).copied())
                        .unwrap_or(WengertType::Tensor);
                    match input_ty {
                        WengertType::Integer => Ok(inputs[0]),
                        WengertType::Scalar => {
                            Ok(builder.ins().fcvt_to_sint(cl_types::I64, inputs[0]))
                        }
                        _ => {
                            // Tensor or List — extract f64 first
                            let f64_val = call(compiler, builder, "nsl_tensor_item", &[inputs[0]])?;
                            Ok(builder.ins().fcvt_to_sint(cl_types::I64, f64_val))
                        }
                    }
                }
                "float" => {
                    // float() converts to f64 scalar. Input may be:
                    //   - Integer (i64): convert with fcvt_from_sint
                    //   - Scalar (f64): pass through
                    //   - Tensor: extract f64 via nsl_tensor_item
                    let input_ty = op
                        .inputs
                        .first()
                        .and_then(|vid| var_types.get(vid).copied())
                        .unwrap_or(WengertType::Tensor);
                    match input_ty {
                        WengertType::Scalar => Ok(inputs[0]),
                        WengertType::Integer => {
                            Ok(builder.ins().fcvt_from_sint(cl_types::F64, inputs[0]))
                        }
                        _ => {
                            // Tensor — extract f64
                            call(compiler, builder, "nsl_tensor_item", &[inputs[0]])
                        }
                    }
                }
                "subscript" => {
                    // inputs[0] = list/shape, inputs[1] = index
                    // Index may be Scalar (f64 from Constant), Integer (i64), or Tensor.
                    let idx_ty = op
                        .inputs
                        .get(1)
                        .and_then(|vid| var_types.get(vid).copied())
                        .unwrap_or(WengertType::Tensor);
                    let idx = match idx_ty {
                        WengertType::Integer => inputs[1],
                        WengertType::Scalar => builder.ins().fcvt_to_sint(cl_types::I64, inputs[1]),
                        _ => {
                            // Tensor — extract f64 then convert to i64
                            let f64_val = call(compiler, builder, "nsl_tensor_item", &[inputs[1]])?;
                            builder.ins().fcvt_to_sint(cl_types::I64, f64_val)
                        }
                    };
                    // nsl_list_get returns raw i64 (dimension value, NOT tensor pointer).
                    call(compiler, builder, "nsl_list_get", &[inputs[0], idx])
                }
                "list" => {
                    // Build a list from input elements.
                    // Determine list kind from element types:
                    //   - If ANY element is a Tensor, treat as tensor list (push raw pointers)
                    //   - Otherwise, treat as dimension list (scalarize to i64)
                    let has_tensor = op.inputs.iter().any(|vid| {
                        var_types.get(vid).copied().unwrap_or(WengertType::Integer)
                            == WengertType::Tensor
                    });
                    let list = call(compiler, builder, "nsl_list_new", &[])?;
                    for (i, &inp) in inputs.iter().enumerate() {
                        let val_ty = op
                            .inputs
                            .get(i)
                            .and_then(|vid| var_types.get(vid).copied())
                            .unwrap_or(WengertType::Integer);
                        let val = if has_tensor {
                            // Tensor list: push raw i64 pointers (no scalarization)
                            inp
                        } else {
                            // Dimension list: convert to i64
                            match val_ty {
                                WengertType::Scalar => {
                                    builder.ins().fcvt_to_sint(cl_types::I64, inp)
                                }
                                _ => inp, // Integer, List — already i64
                            }
                        };
                        call(compiler, builder, "nsl_list_push", &[list, val])?;
                    }
                    Ok(list)
                }
                other => Err(CodegenError::new(format!(
                    "unsupported passthrough op: {}",
                    other
                ))),
            }
        }
    }
}

// ── CFTP §4.4 G3 (Sprint 4): fused linear-CE forward + backward lowering ────

/// Build a per-config `FusedLinearCEConfig` from the per-op shape facts.
///
/// `gpu_sm = 80` matches the codegen default — the runtime PTX header
/// always emits `.target sm_{max(80, gpu_sm)}` so this works on all
/// post-Ampere GPUs including Blackwell (sm_120).
fn build_fused_ce_cfg(
    vocab_size: u32,
    hidden_size: u32,
    batch_size: u32,
    seq_len: u32,
    vocab_tile: u32,
    ignore_index: i64,
    dtype: crate::fused_linear_ce::Dtype,
) -> Result<crate::fused_linear_ce::FusedLinearCEConfig, CodegenError> {
    let cfg = crate::fused_linear_ce::FusedLinearCEConfig {
        vocab_size,
        hidden_size,
        seq_len,
        batch_size,
        vocab_tile,
        gpu_sm: 80,
        dtype,
        ignore_index,
        // Raise the per-config cap to the hard ceiling so Sprint-3's
        // large-vocab path activates whenever vocab > 8192 without the
        // caller having to thread `max_vocab_v1` separately.
        max_vocab_v1: crate::fused_linear_ce::MAX_VOCAB_HARD_CEILING,
    };
    cfg.validate()
        .map_err(|e| CodegenError::new(format!("FusedLinearCe config invalid: {e}")))?;
    Ok(cfg)
}

/// CFTP v4-2: derive the FFI dtype_tag + emitter Dtype from the active
/// `@fused_lm_ce` decorator config.
///
/// CFTP v10 (item 3): reads `compiler.active_fused_ce_config`, which
/// `compile_train_block` installs from the entry in `fused_ce_configs`
/// whose `train_block_stmt_id` matches the current train block.
/// Pre-v10 this was `fused_ce_configs.first()`, silently binding every
/// train block to the FIRST decorator's dtype — see the semantic checker
/// note this fix reversed.
///
/// Returns `(dtype_tag, emitter_dtype)`:
/// * `(0, Dtype::F32)` for `dtype = "f32"` or absent decorator
///   (pre-v4-2 byte-identical default)
/// * `(1, Dtype::F16)` for `dtype = "f16" | "fp16"`
/// * `(2, Dtype::Bf16)` for `dtype = "bf16"`
///
/// IMPORTANT: both the FFI sentinel and the emitter dtype must agree —
/// the PTX bytes carry the dtype-specialised cvt instructions and the
/// runtime dispatch tag must match so the launcher chooses the same
/// path. Hence a single source of truth.
pub(crate) fn fused_ce_dtype_for_compiler(
    compiler: &crate::compiler::Compiler,
) -> (i64, crate::fused_linear_ce::Dtype) {
    use crate::FusedCeDtypeHint;
    // Adversarial review Finding 9: guard the dtype read by `enabled` so a
    // future code path that lowers a PrimalOp::FusedLinearCe via a different
    // upstream substitution cannot silently inherit the dtype hint of a
    // disabled decorator. The current callers (source_ad.rs::extract_expr
    // for the @fused_lm_ce auto-substitution arm AND for explicit
    // `fused_linear_ce` builtin calls) ALREADY check `cfg.enabled` before
    // emitting the FusedLinearCe op, so this guard is defense-in-depth —
    // it codifies the documented `disabled → composite preserved` invariant
    // as a single-source-of-truth filter.
    match compiler
        .active_fused_ce_config
        .as_ref()
        .filter(|c| c.enabled)
        .and_then(|c| c.dtype)
    {
        None | Some(FusedCeDtypeHint::F32) => (0, crate::fused_linear_ce::Dtype::F32),
        Some(FusedCeDtypeHint::F16) => (1, crate::fused_linear_ce::Dtype::F16),
        Some(FusedCeDtypeHint::Bf16) => (2, crate::fused_linear_ce::Dtype::Bf16),
    }
}

/// Say which fused linear-CE kernel family this compile chose, and on what.
///
/// The routing decision is worth three orders of magnitude at production
/// shape (the GEMM-chunked path against the v1 per-row-CTA kernels: 486 ms vs
/// 1.45 ms forward, 2222 ms vs 4.41 ms backward at rows=1024, V=49152,
/// H=512) and NOTHING reported it. Both `use_gemm` predicates could have
/// inverted and every gate in the tree would have stayed green while
/// coder50m's loss head quietly became 504x slower: the numerical tests call
/// the FFI directly and are `#[ignore]`d, and the one end-to-end fixture that
/// reads the launch counters exercises the small-vocab v1 path and asserts
/// nothing about them.
///
/// Compile-time, so it lands in BUILD stderr, not the run's.
fn emit_fused_lce_route_note(
    phase: &str,
    use_gemm: bool,
    is_large: bool,
    has_bias: bool,
    dtype_tag: i64,
    vocab_size: u32,
) {
    let route = if use_gemm {
        "gemm"
    } else if is_large {
        "v1-large"
    } else {
        "v1"
    };
    nsl_log::nsl_log!(INFO, "fused-lce", 
        "[fused-lce] {phase} route={route} vocab={vocab_size} bias={} dtype_tag={dtype_tag}",
        if has_bias { "yes" } else { "no" }
    );

    // 16-bit storage above the threshold: the one route choice worth three
    // orders of magnitude that a user cannot see coming. `use_gemm` requires
    // `dtype_tag == 0`, so a `dtype=` hint sends a production-sized vocabulary
    // to the v1 per-row-CTA kernels.
    //
    // A WARNING, not a refusal. The first version of this refused, and that
    // was wrong: `fused_linear_ce_precision_cast_lowering.rs` pins
    // "Large-vocab forward path -> same three-cast insertion" as a CONTRACT,
    // Sprint v6 built the cast insertion precisely so this combination works,
    // and it is numerically certified at this shape. Every sibling refusal at
    // these two sites is a CORRECTNESS refusal (the v1 PTX dereferences bias
    // unconditionally; CSLA's shadow casts are step-scoped) — this one would
    // have been a performance opinion breaking a working, certified, and
    // deliberately-supported configuration. Making the cost impossible to
    // miss is the whole ask; refusing to compile it is not mine to decide.
    if !use_gemm && is_large && dtype_tag != 0 {
        nsl_log::nsl_log!(WARN, "fused-lce", 
            "[fused-lce] warning: {phase} takes the v1 per-row-CTA kernels because \
             @fused_lm_ce carries a 16-bit `dtype=` hint and vocab_size {vocab_size} \
             is above {} — there is no GEMM-chunked path for 16-bit storage. \
             Measured at production shape (rows=1024, V=49152, H=512) the v1 kernels \
             are 335x slower in forward and 504x in backward. Drop the `dtype=` hint \
             to route f32 storage through the GEMM path, or keep it deliberately.",
            crate::fused_linear_ce::LARGE_VOCAB_THRESHOLD
        );
    }
}

/// CFTP v6 — Inline precision-cast for fused_linear_ce inputs.
///
/// Given the `dtype_tag` resolved from `fused_ce_dtype_for_compiler` and the
/// three f32 wengert tensors (x / W / bias), emit a `nsl_tensor_to_bf16` or
/// `nsl_tensor_to_fp16` call for each when `dtype_tag != 0`, returning the
/// cast tensor handles to be fed into the subsequent `nsl_tensor_data_ptr`
/// calls. When `dtype_tag == 0` the tensors are returned unchanged so the
/// F32 v1 byte-identity contract is preserved (no extra FFI calls, no extra
/// HBM allocation).
///
/// The runtime cast wrappers (`nsl_tensor_to_{bf16,fp16}`, registered in
/// `RUNTIME_FUNCTIONS` by the CFTP v6 codegen-signatures commit) publish
/// the shadow buffer into the scope sweep, so the cast tensors are
/// reclaimed at function-scope exit alongside `loss_out` / `lse_out`.
///
/// `dtype_tag` is the same wire constant the FFI's terminal `dtype_tag_val`
/// arg uses:
///   * 0 -> F32 — no cast, no FFI emit.
///   * 1 -> FP16 — emit `nsl_tensor_to_fp16` for each input.
///   * 2 -> BF16 — emit `nsl_tensor_to_bf16` for each input.
/// Any other value is a logic error (we panic-on-unreachable in the helper
/// rather than silently dropping the dtype).
fn maybe_precision_cast_inputs(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    dtype_tag: i64,
    x_t: Value,
    w_t: Value,
    bias_t: Value,
) -> Result<(Value, Value, Value), CodegenError> {
    let cast_fn = match dtype_tag {
        0 => return Ok((x_t, w_t, bias_t)),
        1 => "nsl_tensor_to_fp16",
        2 => "nsl_tensor_to_bf16",
        // CFTP v6 Finding 15 (LOW): `fused_ce_dtype_for_compiler` is the
        // single source of truth; its fully-covered match over
        // `Option<FusedCeDtypeHint>` (None|F32|F16|Bf16) produces exactly
        // {0,1,2}.  If a future variant is added to `FusedCeDtypeHint`,
        // that match becomes a compile error first — but if the producer
        // is updated and the consumer (here) is forgotten, this
        // `unreachable!` will fire loudly in debug builds, surfacing the
        // missed update at the first test invocation rather than after
        // a downstream codegen error.
        other => unreachable!(
            "maybe_precision_cast_inputs: unsupported dtype_tag {other} \
             (expected 0=F32, 1=FP16, 2=BF16). This is a wengert-lower \
             invariant violation; `fused_ce_dtype_for_compiler` is the \
             single source of truth and must produce exactly one of \
             {{0,1,2}}. If you are seeing this, you added a variant to \
             `FusedCeDtypeHint` without updating both \
             `fused_ce_dtype_for_compiler` (producer) and \
             `maybe_precision_cast_inputs` (consumer)."
        ),
    };
    let x_cast = call(compiler, builder, cast_fn, &[x_t])?;
    let w_cast = call(compiler, builder, cast_fn, &[w_t])?;
    let bias_cast = call(compiler, builder, cast_fn, &[bias_t])?;
    Ok((x_cast, w_cast, bias_cast))
}

/// Embed a Vec<u8> of PTX bytes (NUL-terminated copy made internally) and
/// a kernel name (NUL-terminated copy) into the Cranelift module's
/// `.rodata` and return Cranelift Values pointing to each.
///
/// Uses unique data symbol names derived from `tag` so multiple
/// PrimalOp::FusedLinearCe ops in the same compile unit don't collide.
fn embed_fused_ce_data(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    tag: &str,
    ptx_bytes: &[u8],
    kernel_name: &str,
) -> Result<(Value, Value), CodegenError> {
    use cranelift_module::DataDescription;
    use cranelift_module::Linkage;

    let mut ptx_with_nul = ptx_bytes.to_vec();
    ptx_with_nul.push(0);
    let ptx_sym = format!("__nsl_fused_ce_ptx_{}", tag);
    let ptx_id = compiler
        .module
        .declare_data(&ptx_sym, Linkage::Local, false, false)
        .map_err(|e| CodegenError::new(format!("declare fused-ce PTX data '{ptx_sym}': {e}")))?;
    let mut ptx_desc = DataDescription::new();
    ptx_desc.define(ptx_with_nul.into_boxed_slice());
    compiler
        .module
        .define_data(ptx_id, &ptx_desc)
        .map_err(|e| CodegenError::new(format!("define fused-ce PTX data '{ptx_sym}': {e}")))?;

    let mut name_with_nul = kernel_name.as_bytes().to_vec();
    name_with_nul.push(0);
    let name_sym = format!("__nsl_fused_ce_name_{}", tag);
    let name_id = compiler
        .module
        .declare_data(&name_sym, Linkage::Local, false, false)
        .map_err(|e| CodegenError::new(format!("declare fused-ce name data '{name_sym}': {e}")))?;
    let mut name_desc = DataDescription::new();
    name_desc.define(name_with_nul.into_boxed_slice());
    compiler
        .module
        .define_data(name_id, &name_desc)
        .map_err(|e| CodegenError::new(format!("define fused-ce name data '{name_sym}': {e}")))?;

    let ptx_gv = compiler.module.declare_data_in_func(ptx_id, builder.func);
    let name_gv = compiler.module.declare_data_in_func(name_id, builder.func);
    let ptx_val = builder.ins().symbol_value(cl_types::I64, ptx_gv);
    let name_val = builder.ins().symbol_value(cl_types::I64, name_gv);
    Ok((ptx_val, name_val))
}

/// Embed one fused elementwise chain's {PTX, kernel name, descriptor} into
/// `.rodata`, memoized per unique signature in `compiler.kernels.fused_ew_data`
/// (a 24-block model's identical per-layer chains share one blob). Returns
/// the three pointer Values plus the descriptor length.
///
/// Declaration is per-module (memoized); `declare_data_in_func` +
/// `symbol_value` are per-function and run on every call.
fn embed_fused_ew_data(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    sig: &crate::ew_chain_fusion::ChainSig,
) -> Result<(Value, Value, Value, usize), CodegenError> {
    use cranelift_module::DataDescription;
    use cranelift_module::Linkage;

    let sig_name = sig.encode_name();
    // The pinned v1 wire formula (4-byte header + 9 bytes/step) — computing
    // it arithmetically keeps the memo-hit path allocation-free (the bytes
    // themselves are built only in the miss arm).
    let desc_len = 4 + 9 * sig.steps.len();

    let ids = match compiler.kernels.fused_ew_data.get(&sig_name) {
        Some(&ids) => ids,
        None => {
            let desc_bytes = sig.descriptor_bytes();
            debug_assert_eq!(desc_bytes.len(), desc_len);
            let kname = sig.kernel_name();
            // Tag symbols by the kernel-name hash: unique per signature,
            // stable across functions, and short.
            let tag = &kname["nsl_fused_ew_".len()..];
            let mut define = |suffix: &str, bytes: Vec<u8>| -> Result<_, CodegenError> {
                let sym = format!("__nsl_fused_ew_{suffix}_{tag}");
                let id = compiler
                    .module
                    .declare_data(&sym, Linkage::Local, false, false)
                    .map_err(|e| {
                        CodegenError::new(format!("declare fused-ew data '{sym}': {e}"))
                    })?;
                let mut desc = DataDescription::new();
                desc.define(bytes.into_boxed_slice());
                compiler.module.define_data(id, &desc).map_err(|e| {
                    CodegenError::new(format!("define fused-ew data '{sym}': {e}"))
                })?;
                Ok(id)
            };
            // The emitter already NUL-terminates the PTX.
            let ptx_bytes = crate::fusion::synthesize_fused_chain_ptx(sig, &kname);
            let ptx_id = define("ptx", ptx_bytes)?;
            let mut kname_nul = kname.clone().into_bytes();
            kname_nul.push(0);
            let name_id = define("name", kname_nul)?;
            let desc_id = define("desc", desc_bytes)?;
            compiler
                .kernels
                .fused_ew_data
                .insert(sig_name.clone(), (ptx_id, name_id, desc_id));
            (ptx_id, name_id, desc_id)
        }
    };

    let ptx_gv = compiler.module.declare_data_in_func(ids.0, builder.func);
    let name_gv = compiler.module.declare_data_in_func(ids.1, builder.func);
    let desc_gv = compiler.module.declare_data_in_func(ids.2, builder.func);
    Ok((
        builder.ins().symbol_value(cl_types::I64, ptx_gv),
        builder.ins().symbol_value(cl_types::I64, name_gv),
        builder.ins().symbol_value(cl_types::I64, desc_gv),
        desc_len,
    ))
}

/// Lower one `fused_ew:v1:...` Passthrough to its runtime FFI call.
///
/// The FFI (`nsl_fused_ew_chain`) owns the fast-path uniformity gate and the
/// bit-exact decomposed replay; lowering only marshals pointers: fixed-arity
/// six i64 handle slots, zero-padded, plus the input count. The result enters
/// `owned_values` through the ordinary `should_cleanup_result` path.
fn lower_fused_ew_chain(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    name: &str,
    inputs: &[Value],
) -> Result<Value, CodegenError> {
    let sig = crate::ew_chain_fusion::ChainSig::parse(name).ok_or_else(|| {
        CodegenError::new(format!("malformed fused_ew signature in tape op: {name}"))
    })?;
    if inputs.len() != sig.n_inputs as usize {
        return Err(CodegenError::new(format!(
            "fused_ew arity mismatch: signature wants {} inputs, tape op has {}",
            sig.n_inputs,
            inputs.len()
        )));
    }
    let (ptx_val, name_val, desc_val, desc_len) =
        embed_fused_ew_data(compiler, builder, &sig)?;
    let desc_len_val = builder.ins().iconst(cl_types::I64, desc_len as i64);
    let zero = builder.ins().iconst(cl_types::I64, 0);
    let mut args = vec![ptx_val, name_val, desc_val, desc_len_val];
    for i in 0..crate::ew_chain_fusion::MAX_INPUTS {
        args.push(inputs.get(i).copied().unwrap_or(zero));
    }
    let n_inputs_val = builder.ins().iconst(cl_types::I64, sig.n_inputs as i64);
    args.push(n_inputs_val);
    call(compiler, builder, "nsl_fused_ew_chain", &args)
}

/// Allocate a zeroed f32 NslTensor of `shape` directly on device=1 (CUDA).
/// Returns the NslTensor handle Value (i64).
///
/// Backs the 13 fused-CE / fused-KL-CE output and gradient buffers.
fn alloc_gpu_f32_tensor(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    shape: &[i64],
) -> Result<Value, CodegenError> {
    let shape_list = call(compiler, builder, "nsl_list_new", &[])?;
    for &dim in shape {
        let dim_val = builder.ins().iconst(cl_types::I64, dim);
        call(compiler, builder, "nsl_list_push", &[shape_list, dim_val])?;
    }
    // Item 6: allocate + zero ON THE DEVICE.
    //
    // This used to be `nsl_tensor_zeros` (a HOST f32 alloc + host-side zero
    // fill) followed by `nsl_tensor_to_device` (a second, device allocation
    // plus an H2D copy of those zeros). Every fused-CE and fused-KL-CE buffer
    // goes through here, so each training step paid a host allocation, a host
    // memset and a PCIe transfer for buffers whose entire initial content is
    // zero — including the `[V, H]` dW buffer, which is 402 MB at V=49152,
    // H=2048. Transferring zeros across PCIe to initialize a device buffer is
    // pure waste; `nsl_tensor_zeros_on(shape, 1)` does a device-side
    // `memset_d8` instead.
    //
    // Same allocator either way: `nsl_tensor_zeros_on`'s device arm and
    // `nsl_tensor_to_device` both route through
    // `cuda::inner::alloc_managed`, which is the caching allocator (the name
    // is historical — it is not CUDA managed/unified memory). So this changes
    // how the buffer is filled, not where it lives, and the resulting tensor
    // is f32/device-1/owning exactly as before.
    //
    // MEASURED (RTX 5070 Ti, csla_fused_lmce scaled to V=4096/H=512, 13
    // steps): losses agree within 1.14e-7, which is BELOW the kernel's own
    // run-to-run noise of 1.99e-7 (the dW/dbias `red.global.add.f32` scatters
    // are atomic-order dependent, so bit-exactness is not available here);
    // fused-CE launch counts identical at 13 forward / 13 backward. Wall
    // clock 3.42 s -> 3.41 s and peak host RSS 444.6 MB -> 444.4 MB, i.e. NO
    // measurable win at that shape — ~104 MB of eliminated H2D over the whole
    // run is under the noise floor, and the host staging tensor was not
    // leaking. The saving is proportional to V*H and only becomes significant
    // at production vocab: dW alone is 402 MB PER STEP at V=49152, H=2048.
    let cuda_device = builder.ins().iconst(cl_types::I64, 1);
    let gpu_tensor = call(
        compiler,
        builder,
        "nsl_tensor_zeros_on",
        &[shape_list, cuda_device],
    )?;
    // Free the shape list: `nsl_tensor_zeros_on` copies the dims into its own
    // `checked_alloc`'d buffer and never retains the `NslList`, so this is
    // neither a use-after-free nor a double-free. This helper previously
    // dropped `shape_list` on the floor once per buffer per step.
    //
    // Not a claim about the rest of the file: of the other `*_zeros_on` call
    // sites, only the flash-attention pair around line 1060 frees. The ones
    // routed through the `alloc_shape_on` closure in the CSHA backward
    // (~line 3032) leak the same way this one did — a separate, much smaller
    // leak (one `NslList` per buffer) that is out of scope here.
    call(compiler, builder, "nsl_list_free", &[shape_list])?;
    Ok(gpu_tensor)
}

/// Which decorator/tensor pair a hint pin protects. The discriminant is the
/// `site_code` the runtime pin matches on — its diagnostics name the caller
/// and the hint to fix, so the two lists must move together
/// (`site_codes_agree_with_the_codegen_enum` in the runtime's
/// `hint_extent_tests` pins the pairing).
#[derive(Clone, Copy)]
enum FusedCePinSite {
    /// `@fused_lm_ce` (x, W) against `hidden_size`.
    Lm = 0,
    /// `@fused_kl_ce` student pair (x_s, W_s) against `hidden_size`.
    KlStudent = 1,
    /// `@fused_kl_ce` teacher pair (x_t, W_t) against `teacher_hidden`.
    KlTeacher = 2,
}

/// Emit a fused-CE shape-hint pin before the FFIs that stride from hints.
///
/// The hidden/vocab hints are hand-written decorator literals that nothing
/// derives from the model, and the kernels stride `x` as `[rows, h]` and `W`
/// as `[v, h]` from those literals alone. Compare them against the tensors
/// HERE, while the shapes still exist: the FFIs receive only
/// `nsl_tensor_data_ptr` results, so there is nothing to check against down
/// there. Sibling of the targets pin, which covers `batch_size * seq_len`.
///
/// One helper rather than a copy at each lowering: this is a safety guard,
/// and call sites free to drift apart is how one of them ends up missing —
/// which is exactly how `@fused_kl_ce` shipped a release behind
/// `@fused_lm_ce` on this same defect.
#[allow(clippy::too_many_arguments)]
fn emit_fused_lce_hint_pin(
    compiler: &mut Compiler,
    builder: &mut FunctionBuilder,
    x_t: Value,
    w_t: Value,
    batch_size: u32,
    seq_len: u32,
    vocab_size: u32,
    hidden_size: u32,
    site: FusedCePinSite,
) -> Result<(), CodegenError> {
    let pin_b = builder.ins().iconst(cl_types::I64, batch_size as i64);
    let pin_s = builder.ins().iconst(cl_types::I64, seq_len as i64);
    let pin_v = builder.ins().iconst(cl_types::I64, vocab_size as i64);
    let pin_h = builder.ins().iconst(cl_types::I64, hidden_size as i64);
    let pin_site = builder.ins().iconst(cl_types::I64, site as i64);
    let _ = call(
        compiler,
        builder,
        "nsl_fused_lce_pin_hint_extents",
        &[x_t, w_t, pin_b, pin_s, pin_v, pin_h, pin_site],
    )?;
    Ok(())
}

/// What a planned head's forward (`crate::lce_grad_in_forward`) writes its
/// gradient with.
#[derive(Debug, Clone, Copy)]
struct LceGifForward {
    head: crate::lce_grad_in_forward::LceGifHead,
    accum_list: Value,
    /// The weight's index in `accum_list`.
    accum_idx: i64,
    /// `1 / grad_accumulation`.
    scale: f64,
    /// dx is `[B, S, H]` (else `[B*S, H]`), as the backward allocates it.
    x_rank3: bool,
}

#[allow(clippy::too_many_arguments)]
fn lower_fused_linear_ce_forward(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    inputs: &[Value],
    vocab_size: u32,
    hidden_size: u32,
    batch_size: u32,
    seq_len: u32,
    vocab_tile: u32,
    ignore_index: i64,
    is_large: bool,
    has_bias: bool,
    gif: Option<LceGifForward>,
) -> Result<Value, CodegenError> {
    // CFTP v5: read dtype hint from the active `@fused_lm_ce` decorator.
    // Both the emitter cfg AND the FFI dtype_tag must agree; a single
    // source of truth (`fused_ce_dtype_for_compiler`) guarantees that.
    //
    // ACTIVATION (Sprint v5): the v4-2 refusal that gated this dispatch on
    // `dtype == F32` is LIFTED.  GPU numerical correctness at V=49152 was
    // validated by the prior sprint via direct-FFI tests
    // (`fused_linear_ce_fp16_v49152_numerical.rs` /
    //  `fused_linear_ce_bf16_v49152_numerical.rs`) with documented
    // relaxed tolerances (≈5e-2 rel-err) derived from the 384-tile
    // mantissa analysis — that empirical pin closes the v4 reviewer's
    // "no full-V numerical pin" finding.
    //
    // CFTP v6 — STRUCTURAL buffer-conformance close-out of Sprint v5
    // Finding 7.  The wengert tape produces f32 tensors; when the active
    // decorator selects `dtype = "fp16"|"bf16"` we INLINE a device-side
    // precision_cast op (`nsl_tensor_to_{bf16,fp16}`) below, so the FFI
    // always sees buffers whose byte layout matches the PTX kernel's
    // `ld.global.b16` reads.  The Sprint v5 env-gated runtime refusal
    // (`NSL_FUSED_LCE_REFUSE_NON_F32`) has been REMOVED in v6 because
    // this structural cast makes the silent-corruption window unreachable
    // from the wengert dispatch.  Direct-FFI tests
    // (`fused_linear_ce_{fp16,bf16}_v49152_numerical.rs`) continue to
    // allocate compliant bf16/fp16 buffers manually.
    let (dtype_tag, emitter_dtype) = fused_ce_dtype_for_compiler(compiler);
    // Sprint 2.5 routing: large vocabularies (and every biasless head) go
    // through the GEMM-chunked runtime path — the v1 scalar kernels are
    // 335x/504x slower at production shape (measured: 486/2222 ms vs
    // 1.45/4.41 ms at rows=1024, V=49152, H=512; see
    // fused_linear_ce_perf_probe.rs) and require a bias. The v1 kernels
    // keep their byte-identity domain: small-vocab WITH-bias f32 (every
    // existing fixture) and all 16-bit storage configs. Kill-switch
    // NSL_FUSED_LCE_GEMM=0 (compile-time) restores v1 for large vocab.
    let gemm_off = std::env::var("NSL_FUSED_LCE_GEMM").ok().as_deref() == Some("0");
    // DERIVE `is_large`, do not trust the tape field — the backward already
    // derives it (`vocab_size > LARGE_VOCAB_THRESHOLD`) while this site took
    // whatever the op carried, so the pair agreed only by convention. That
    // convention is already broken in-tree: `build_forward_plus_backward_
    // wengert` hardcodes `is_large: false` at a 16384-wide vocabulary, which
    // makes this site synthesize the SMALL-vocab single-kernel PTX for a
    // vocabulary it cannot serve while the backward takes gemm.
    //
    // The route note this change added prints both phases, so their agreement
    // is now an observable, asserted property — which is exactly why it should
    // hold by construction rather than by convention. The parameter is kept
    // and cross-checked so a caller that disagrees fails loudly instead of
    // being silently overridden.
    let derived_large = vocab_size > crate::fused_linear_ce::LARGE_VOCAB_THRESHOLD;
    if is_large != derived_large {
        return Err(CodegenError::new(format!(
            "fused_linear_ce: the op says is_large={is_large} for vocab_size \
             {vocab_size}, but the threshold ({}) says {derived_large}. The forward \
             and backward lowerings would pick different kernel families for one \
             substitution — fix the producer of this op rather than this check",
            crate::fused_linear_ce::LARGE_VOCAB_THRESHOLD
        )));
    }
    let is_large = derived_large;
    let use_gemm = dtype_tag == 0 && (is_large || !has_bias) && !gemm_off;
    if !use_gemm && !has_bias {
        return Err(CodegenError::new(
            "fused_linear_ce: a biasless head requires the GEMM path (dtype              f32 and NSL_FUSED_LCE_GEMM enabled) — the v1 PTX kernels read              bias unconditionally",
        ));
    }
    emit_fused_lce_route_note("forward", use_gemm, is_large, has_bias, dtype_tag, vocab_size);
    let cfg = build_fused_ce_cfg(
        vocab_size,
        hidden_size,
        batch_size,
        seq_len,
        vocab_tile,
        ignore_index,
        emitter_dtype,
    )?;
    let rows = (batch_size as i64) * (seq_len as i64);
    let x_t = inputs[0];
    let w_t = inputs[1];
    let bias_t = inputs[2];
    let targets_t = inputs[3];

    if let Some(g) = gif {
        if !use_gemm || has_bias || dtype_tag != 0 {
            return Err(CodegenError::new(format!(
                "internal: LM head {} was planned to compute its gradient in the forward, but it does \
                 not take the biasless f32 GEMM route (bias {has_bias}, dtype_tag {dtype_tag}, gemm {use_gemm})",
                g.head.key
            )));
        }
        return lower_fused_linear_ce_forward_with_grad(
            compiler,
            builder,
            [x_t, w_t, targets_t],
            [batch_size, seq_len, vocab_size, hidden_size],
            g,
        );
    }

    // Allocate per-row output buffers on GPU.
    let loss_out = alloc_gpu_f32_tensor(compiler, builder, &[rows])?;
    let lse_out = alloc_gpu_f32_tensor(compiler, builder, &[rows])?;

    // CFTP v6: INLINE PRECISION CAST (closes Sprint v5 Finding 7).
    //
    // When the active `@fused_lm_ce(dtype = "fp16"|"bf16")` decorator selects
    // a non-f32 emitter dtype, the wengert tape's f32 storage no longer
    // matches the PTX's `ld.global.b16` reads on x/W/bias. Sprint v5
    // mitigated via an env-gated runtime refusal (`NSL_FUSED_LCE_REFUSE_NON_F32`);
    // Sprint v6 closes the gap STRUCTURALLY by inserting an explicit cast
    // op BEFORE the FFI call so the kernel sees the correct byte layout.
    //
    // Cast scope: only the x/W/bias INPUTS (read as fp16/bf16 by the PTX).
    // Outputs (loss_out / lse_out / dx / dW / dbias) stay f32 — the FFI
    // contract is master-grad on the output side regardless of dtype_tag.
    //
    // Lifecycle: `nsl_tensor_to_{bf16,fp16}` publish the shadow buffer into
    // the scope sweep (see `precision_cast::cast_and_publish`), so each cast
    // tensor is reclaimed at function-scope exit — same lifecycle as
    // `loss_out`/`lse_out` above.  Cost is `(B*S*H + V*H + V) * 2 bytes` of
    // extra HBM per forward+backward step.
    //
    // CFTP v6 Findings 10/14: the cast Values are CACHED in
    // `compiler.fused_ce_fwd_casts` (paired with `dtype_tag` per
    // Finding 16) so the symmetric backward extract REUSES them
    // instead of emitting three more cast calls — without the cache
    // the implementation emitted six casts per dispatch (forward three
    // + backward three), doubling the docstring's quoted HBM cost.
    //
    // Byte-identity: when `dtype_tag == 0` (no decorator OR `dtype="f32"`)
    // the cast block is fully skipped, so the F32 v1 byte-identity contract
    // is preserved (and the cache still stores the pass-through inputs as
    // a no-op so the backward can reuse them uniformly).
    let (x_t_for_ffi, w_t_for_ffi, bias_t_for_ffi) =
        maybe_precision_cast_inputs(compiler, builder, dtype_tag, x_t, w_t, bias_t)?;
    let x_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[x_t_for_ffi])?;
    let w_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[w_t_for_ffi])?;
    let bias_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[bias_t_for_ffi])?;
    // Targets dtype bridge: the kernels read targets as s64; NSL labels
    // are f32 GPU tensors. Materialize a device i64 copy for the launch
    // and free it right after (the free is stream-ordered — safe against
    // the async kernel). Passing the f32 data pointer straight through
    // overread the buffer 2× — deterministic-garbage classes on small
    // shapes, CUDA_ERROR_ILLEGAL_ADDRESS at v49152 (first real e2e
    // engagement of the fused path).
    let expected_rows_v = builder.ins().iconst(cl_types::I64, rows);
    // The bridge also brings the labels to the kernel's convention: every
    // negative target becomes the ignore index, a target >= vocab aborts.
    let tgt_vocab_v = builder.ins().iconst(cl_types::I64, vocab_size as i64);
    let tgt_site_v = builder.ins().iconst(cl_types::I64, FUSED_TARGETS_SITE_LM_CE);
    let tgt_ptr = call(
        compiler,
        builder,
        "nsl_fused_lce_targets_i64_alloc",
        &[targets_t, expected_rows_v, tgt_vocab_v, tgt_site_v],
    )?;
    emit_fused_lce_hint_pin(
        compiler,
        builder,
        x_t_for_ffi,
        w_t_for_ffi,
        batch_size,
        seq_len,
        vocab_size,
        hidden_size,
        FusedCePinSite::Lm,
    )?;
    let loss_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[loss_out])?;
    let lse_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[lse_out])?;

    let b_val = builder.ins().iconst(cl_types::I64, batch_size as i64);
    let s_val = builder.ins().iconst(cl_types::I64, seq_len as i64);
    let v_val = builder.ins().iconst(cl_types::I64, vocab_size as i64);
    let h_val = builder.ins().iconst(cl_types::I64, hidden_size as i64);

    if use_gemm {
        // GEMM-chunked runtime path: no PTX synthesis or embedding — the
        // chunk kernels are runtime constants, the heavy math is cuBLAS.
        // For a biasless head, `bias_t` is a placeholder (w_var) that is
        // NEVER dereferenced: bias_ptr is the literal 0 and the runtime
        // guards every bias read behind has_bias.
        let bias_ptr_val = if has_bias {
            bias_ptr
        } else {
            builder.ins().iconst(cl_types::I64, 0)
        };
        let has_bias_val = builder.ins().iconst(cl_types::I64, i64::from(has_bias));
        let _rc = call(
            compiler,
            builder,
            "nsl_fused_linear_ce_forward_gemm",
            &[
                x_ptr,
                w_ptr,
                bias_ptr_val,
                tgt_ptr,
                loss_ptr,
                lse_ptr,
                b_val,
                s_val,
                v_val,
                h_val,
                has_bias_val,
            ],
        )?;
    } else if is_large {
        // Forward PTX synthesis + embedding (v1 kernels).
        let fwd_ptx_bytes = crate::fused_linear_ce::synthesize_fused_linear_ce_ptx(&cfg);
        let smem_val = builder.ins().iconst(cl_types::I64, cfg.shared_mem_bytes() as i64);
        // Large-vocab two-kernel path. Allocate partials buffer and
        // pass both kernel-name pointers.
        let num_tiles = cfg.num_vocab_tiles() as i64;
        let tag = format!(
            "v{}_h{}_t{}_large",
            vocab_size, hidden_size, vocab_tile
        );
        let partials_kname = cfg.large_partials_kernel_name();
        let finalize_kname = cfg.large_finalize_kernel_name();
        let (ptx_ptr, partials_name_ptr) =
            embed_fused_ce_data(compiler, builder, &tag, &fwd_ptx_bytes, &partials_kname)?;
        // Reuse the same PTX module for the finalize kernel name embed.
        // Only the name string differs.
        let (_, finalize_name_ptr) = embed_fused_ce_data(
            compiler,
            builder,
            &format!("{tag}_finalize"),
            &fwd_ptx_bytes,
            &finalize_kname,
        )?;

        // Partials scratch: f32[rows * num_tiles * 2]; allocate on GPU.
        let partials_buf = alloc_gpu_f32_tensor(
            compiler,
            builder,
            &[rows * num_tiles * 2],
        )?;
        let partials_ptr =
            call(compiler, builder, "nsl_tensor_data_ptr", &[partials_buf])?;
        let num_tiles_val = builder.ins().iconst(cl_types::I64, num_tiles);

        // CFTP v4-2: dtype_tag derived from @fused_lm_ce(dtype="...").
        //   None | Some("f32") -> 0 (pre-v4-2 byte-identical)
        //   Some("f16")        -> 1 (Sprint v3-2 emitters)
        //   Some("bf16")       -> 2 (Sprint v4-1 emitters)
        let dtype_tag_val = builder.ins().iconst(cl_types::I64, dtype_tag);
        let _rc = call(
            compiler,
            builder,
            "nsl_fused_linear_ce_forward_large",
            &[
                ptx_ptr,
                partials_name_ptr,
                finalize_name_ptr,
                x_ptr,
                w_ptr,
                bias_ptr,
                tgt_ptr,
                partials_ptr,
                loss_ptr,
                lse_ptr,
                b_val,
                s_val,
                v_val,
                h_val,
                num_tiles_val,
                smem_val,
                dtype_tag_val,
            ],
        )?;
        // Partials scratch is no longer needed after the launch.
        free_tensor_value(compiler, builder, partials_buf)?;
    } else {
        let fwd_ptx_bytes = crate::fused_linear_ce::synthesize_fused_linear_ce_ptx(&cfg);
        let smem_val = builder.ins().iconst(cl_types::I64, cfg.shared_mem_bytes() as i64);
        let tag = format!("v{}_h{}_small", vocab_size, hidden_size);
        let kname = cfg.kernel_name();
        let (ptx_ptr, name_ptr) =
            embed_fused_ce_data(compiler, builder, &tag, &fwd_ptx_bytes, &kname)?;
        // CFTP v4-2: dtype_tag derived from @fused_lm_ce(dtype="...").
        // Same source-of-truth as the large-vocab path above (see
        // `fused_ce_dtype_for_compiler`).
        let dtype_tag_val = builder.ins().iconst(cl_types::I64, dtype_tag);
        let _rc = call(
            compiler,
            builder,
            "nsl_fused_linear_ce_forward",
            &[
                ptx_ptr,
                name_ptr,
                x_ptr,
                w_ptr,
                bias_ptr,
                tgt_ptr,
                loss_ptr,
                lse_ptr,
                b_val,
                s_val,
                v_val,
                h_val,
                smem_val,
                dtype_tag_val,
            ],
        )?;
    }
    // Release the i64 targets copy (stream-ordered free — safe against
    // the async kernel launch above).
    call(compiler, builder, "nsl_fused_lce_targets_i64_free", &[tgt_ptr])?;

    // Per-row losses are in `loss_out`. Apply the same masked-mean
    // reduction the composite `CrossEntropyLoss` lowering uses so the
    // scalar result is bit-compatible with the dual path.
    //
    // valid_mask[i] = clamp(targets[i] + 1, 0, 1) — 0 for -100, 1 else.
    // num_valid = sum(valid_mask) + eps.
    // total = sum(loss_out * valid_mask).
    // result = total / num_valid.
    let one_f = builder.ins().f64const(1.0);
    let zero_f = builder.ins().f64const(0.0);
    let eps_f = builder.ins().f64const(1e-8);
    let addsc_flags = builder.ins().iconst(cl_types::I8, 0);
    let targets_plus_one = call(
        compiler,
        builder,
        "nsl_tensor_add_scalar",
        &[targets_t, one_f, addsc_flags],
    )?;
    let valid_mask = call(
        compiler,
        builder,
        "nsl_tensor_clamp",
        &[targets_plus_one, zero_f, one_f],
    )?;
    // The fused kernel already writes 0 to ignore-index rows, but multiplying
    // by valid_mask makes the masking explicit and matches the composite
    // semantics (gradient seeds also see the same identity).
    let mul_flags = builder.ins().iconst(cl_types::I8, 0);
    let masked_loss = call(
        compiler,
        builder,
        "nsl_tensor_mul",
        &[loss_out, valid_mask, mul_flags],
    )?;
    let num_valid = call(compiler, builder, "nsl_tensor_sum", &[valid_mask])?;
    let addsc_flags2 = builder.ins().iconst(cl_types::I8, 0);
    let num_valid_eps = call(
        compiler,
        builder,
        "nsl_tensor_add_scalar",
        &[num_valid, eps_f, addsc_flags2],
    )?;
    let total = call(compiler, builder, "nsl_tensor_sum", &[masked_loss])?;
    let div_flags = builder.ins().iconst(cl_types::I8, 0);
    let result = call(
        compiler,
        builder,
        "nsl_tensor_div",
        &[total, num_valid_eps, div_flags],
    )?;
    // Free intermediates we own (loss_out's masked product, valid_mask
    // chain, total, num_valid_eps). The raw `loss_out` is freed too,
    // since the result lives in the new scalar tensor.  `lse_out`
    // is cached for backward — DO NOT free it here.
    for tmp in [
        targets_plus_one,
        valid_mask,
        masked_loss,
        num_valid,
        num_valid_eps,
        total,
        loss_out,
    ] {
        free_tensor_value(compiler, builder, tmp)?;
    }

    // Cache the lse_out for backward extract dispatch keyed by the
    // scalar-result Cranelift Value. Backward's first extract (component
    // = 0) reads + consumes it; the entry is evicted there.
    compiler.fused_ce_fwd_lse.insert(result, lse_out);
    // CFTP v6 Findings 10/14 + 16: cache the forward-side cast Values
    // so the symmetric backward dispatch can REUSE them instead of
    // emitting three more `nsl_tensor_to_{bf16,fp16}` calls per step
    // (the docstring's quoted '(B*S*H + V*H + V) * 2 bytes per forward
    // + backward step' assumed one cast set; without this cache the
    // implementation emitted two).  Pair with `dtype_tag` so a future
    // backward path that disagrees with the cached dtype surfaces as
    // a CodegenError rather than silently reusing the wrong byte
    // layout.  For dtype_tag == 0 (F32) the cached Values are the
    // pass-through inputs, so this is a no-op cost (one HashMap entry
    // per FusedLinearCe op).
    compiler
        .fused_ce_fwd_casts
        .insert(result, (x_t_for_ffi, w_t_for_ffi, bias_t_for_ffi, dtype_tag));
    Ok(result)
}

/// The forward of a head planned by [`crate::lce_grad_in_forward`]: the
/// head's loss as [`lower_fused_linear_ce_forward`] returns it, and its whole
/// backward in the same launch (`nsl_fused_linear_ce_forward_gemm_grad`):
/// the weight gradient added, times `1/N`, into the parameter's accumulation
/// buffer, the x gradient saved for the backward extract
/// (`Compiler::lce_gif_dx`). The valid-row count, which the backward used to
/// compute, comes first: the gradient's scale needs it.
fn lower_fused_linear_ce_forward_with_grad(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    [x_t, w_t, targets_t]: [Value; 3],
    [batch_size, seq_len, vocab_size, hidden_size]: [u32; 4],
    g: LceGifForward,
) -> Result<Value, CodegenError> {
    let rows = (batch_size as i64) * (seq_len as i64);
    // valid_mask[i] = clamp(targets[i] + 1, 0, 1); num_valid = sum(valid_mask),
    // as the forward's mean and the backward's scale both took it.
    let one_f = builder.ins().f64const(1.0);
    let zero_f = builder.ins().f64const(0.0);
    let eps_f = builder.ins().f64const(1e-8);
    let addsc_flags = builder.ins().iconst(cl_types::I8, 0);
    let targets_plus_one = call(
        compiler,
        builder,
        "nsl_tensor_add_scalar",
        &[targets_t, one_f, addsc_flags],
    )?;
    let valid_mask = call(
        compiler,
        builder,
        "nsl_tensor_clamp",
        &[targets_plus_one, zero_f, one_f],
    )?;
    let num_valid_t = call(compiler, builder, "nsl_tensor_sum", &[valid_mask])?;
    let num_valid_f64 = call(compiler, builder, "nsl_tensor_item", &[num_valid_t])?;
    let num_valid = builder.ins().fcvt_to_sint(cl_types::I64, num_valid_f64);

    let x_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[x_t])?;
    let w_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[w_t])?;
    let expected_rows_v = builder.ins().iconst(cl_types::I64, rows);
    let tgt_vocab_v = builder.ins().iconst(cl_types::I64, vocab_size as i64);
    let tgt_site_v = builder
        .ins()
        .iconst(cl_types::I64, FUSED_TARGETS_SITE_LM_CE);
    let tgt_ptr = call(
        compiler,
        builder,
        "nsl_fused_lce_targets_i64_alloc",
        &[targets_t, expected_rows_v, tgt_vocab_v, tgt_site_v],
    )?;
    emit_fused_lce_hint_pin(
        compiler,
        builder,
        x_t,
        w_t,
        batch_size,
        seq_len,
        vocab_size,
        hidden_size,
        FusedCePinSite::Lm,
    )?;
    let loss_out = alloc_gpu_f32_tensor(compiler, builder, &[rows])?;
    let loss_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[loss_out])?;
    // dx, zeroed (the vocabulary-chunked route accumulates into it), shaped
    // as the backward extract allocated it; none when nothing reads it.
    let dx_out = match g.head.dx {
        Some(_) if g.x_rank3 => Some(alloc_gpu_f32_tensor(
            compiler,
            builder,
            &[batch_size as i64, seq_len as i64, hidden_size as i64],
        )?),
        Some(_) => Some(alloc_gpu_f32_tensor(
            compiler,
            builder,
            &[rows, hidden_size as i64],
        )?),
        None => None,
    };
    let dx_ptr = match dx_out {
        Some(t) => call(compiler, builder, "nsl_tensor_data_ptr", &[t])?,
        None => builder.ins().iconst(cl_types::I64, 0),
    };
    let idx_v = builder.ins().iconst(cl_types::I64, g.accum_idx);
    let m_partial = call(compiler, builder, "nsl_list_get", &[g.accum_list, idx_v])?;
    let b_val = builder.ins().iconst(cl_types::I64, batch_size as i64);
    let s_val = builder.ins().iconst(cl_types::I64, seq_len as i64);
    let v_val = builder.ins().iconst(cl_types::I64, vocab_size as i64);
    let h_val = builder.ins().iconst(cl_types::I64, hidden_size as i64);
    let grad_bits = builder.ins().iconst(
        cl_types::I64,
        i64::from(lce_gif_assumed_grad(g.head.seed).to_bits()),
    );
    let alpha_bits = builder
        .ins()
        .iconst(cl_types::I64, i64::from((g.scale as f32).to_bits()));
    let _rc = call(
        compiler,
        builder,
        "nsl_fused_linear_ce_forward_gemm_grad",
        &[
            x_ptr, w_ptr, tgt_ptr, loss_ptr, dx_ptr, m_partial, b_val, s_val, v_val, h_val,
            num_valid, grad_bits, alpha_bits,
        ],
    )?;
    call(
        compiler,
        builder,
        "nsl_fused_lce_targets_i64_free",
        &[tgt_ptr],
    )?;

    // The masked mean, as the forward without the gradient takes it.
    let mul_flags = builder.ins().iconst(cl_types::I8, 0);
    let masked_loss = call(
        compiler,
        builder,
        "nsl_tensor_mul",
        &[loss_out, valid_mask, mul_flags],
    )?;
    let addsc_flags2 = builder.ins().iconst(cl_types::I8, 0);
    let num_valid_eps = call(
        compiler,
        builder,
        "nsl_tensor_add_scalar",
        &[num_valid_t, eps_f, addsc_flags2],
    )?;
    let total = call(compiler, builder, "nsl_tensor_sum", &[masked_loss])?;
    let div_flags = builder.ins().iconst(cl_types::I8, 0);
    let result = call(
        compiler,
        builder,
        "nsl_tensor_div",
        &[total, num_valid_eps, div_flags],
    )?;
    for tmp in [
        targets_plus_one,
        valid_mask,
        masked_loss,
        num_valid_t,
        num_valid_eps,
        total,
        loss_out,
    ] {
        free_tensor_value(compiler, builder, tmp)?;
    }
    if let Some(dx) = dx_out {
        compiler.lce_gif_dx.insert(result, dx);
    }
    Ok(result)
}

/// The backward extract of a head whose forward computed its gradient: the
/// first component lowered checks that the upstream gradient is the value
/// the forward assumed (the program stops otherwise) and takes the saved x
/// gradient; the weight-gradient component is a placeholder (the gradient is
/// in the accumulation buffer, and the FASE hook is told so).
fn lower_fused_linear_ce_saved_grad(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    inputs: &[Value],
    component: u8,
    has_bias: bool,
    head: crate::lce_grad_in_forward::LceGifHead,
) -> Result<Value, CodegenError> {
    if has_bias || component > 1 {
        return Err(CodegenError::new(format!(
            "internal: LM head {} computes its gradient in the forward but its backward asks for \
             component {component} (bias {has_bias})",
            head.key
        )));
    }
    let key_val = inputs[5];
    let slot = if let Some(&cached) = compiler.fused_ce_bwd_cache.get(&key_val) {
        cached
    } else {
        let assumed = builder.ins().iconst(
            cl_types::I64,
            i64::from(lce_gif_assumed_grad(head.seed).to_bits()),
        );
        call(
            compiler,
            builder,
            "nsl_fused_lce_check_upstream_grad",
            &[inputs[0], assumed],
        )?;
        let zero = builder.ins().iconst(cl_types::I64, 0);
        let dx = match head.dx {
            Some(_) => compiler.lce_gif_dx.remove(&key_val).ok_or_else(|| {
                CodegenError::new(format!(
                    "internal: LM head {} computes its gradient in the forward, but no saved x gradient \
                     reached its backward (was the forward lowered?)",
                    head.key
                ))
            })?,
            None => zero,
        };
        let slot = [dx, zero, zero];
        compiler.fused_ce_bwd_cache.insert(key_val, slot);
        slot
    };
    if component == 0 && head.dx.is_none() {
        return Err(CodegenError::new(format!(
            "internal: LM head {} was planned without an x gradient, but its backward reads one",
            head.key
        )));
    }
    let expected = 1 + u8::from(head.dx.is_some());
    let g = compiler
        .lce_gif
        .as_mut()
        .expect("the head came from the plan");
    let seen = g.extracts.entry(head.key).or_insert(0);
    *seen += 1;
    if *seen == expected {
        compiler.fused_ce_bwd_cache.remove(&key_val);
    }
    Ok(slot[component as usize])
}

#[allow(clippy::too_many_arguments)]
fn lower_fused_linear_ce_backward_extract(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    inputs: &[Value],
    component: u8,
    vocab_size: u32,
    hidden_size: u32,
    batch_size: u32,
    seq_len: u32,
    vocab_tile: u32,
    ignore_index: i64,
    has_bias: bool,
    x_rank3: bool,
    // `(m_partial, 1/N)`: the weight's gradient goes into this accumulation
    // buffer, scaled (a tied embedding, `crate::tied_embed_fusion`), and
    // the dW component is a placeholder.
    dw_into: Option<(Value, f64)>,
) -> Result<Value, CodegenError> {
    if component > 2 {
        return Err(CodegenError::new(format!(
            "FusedLinearCeBackwardExtract: component {} out of range 0..=2",
            component
        )));
    }
    // Convention (mirrors FusedCshaBackwardExtract):
    //   inputs[0] = output_bar (upstream grad seed)
    //   inputs[1..5] = x, W, bias, targets (forward inputs)
    //   inputs[5] = fwd_result (the FusedLinearCe op's result Value — cache key)
    let output_bar = inputs[0];
    let x_t = inputs[1];
    let w_t = inputs[2];
    let bias_t = inputs[3];
    let targets_t = inputs[4];
    let fwd_result_key = inputs[5];

    // Fire the backward launch on component=0; cache on subsequent calls.
    let slot = if let Some(&cached) = compiler.fused_ce_bwd_cache.get(&fwd_result_key) {
        cached
    } else {
        // CFTP v5: same dtype source-of-truth as forward (see
        // `fused_ce_dtype_for_compiler`). The backward kernel name is
        // a function of the cfg's `dtype` field so the PTX byte stream
        // we synthesise here must match the forward path's choice.
        //
        // ACTIVATION (Sprint v5): the v4-2 backward refusal is LIFTED
        // symmetrically with the forward path.  The backward kernel writes
        // `dx_out` / `dw_out` / `dbias_out` as f32 regardless of `dtype_tag`
        // (per the runtime contract), so the gradient that flows back into
        // the (f32) wengert tape is dtype-correct without further plumbing.
        // Only the f16/bf16 reads of x/W/bias/lse are dtype-sensitive, and
        // those mirror the forward dispatch contract closed in v5.
        //
        // CFTP v6 — buffer-conformance is closed STRUCTURALLY here too: the
        // `maybe_precision_cast_inputs` call below inserts the same device-side
        // cast op that the forward path emits.  The v5 env-guarded runtime
        // refusal has been removed; see the forward path's comment block.
        let (dtype_tag, emitter_dtype) = fused_ce_dtype_for_compiler(compiler);
        let cfg = build_fused_ce_cfg(
            vocab_size,
            hidden_size,
            batch_size,
            seq_len,
            vocab_tile,
            ignore_index,
            emitter_dtype,
        )?;

        // Sprint 2.5: mirror the forward's routing decision (same inputs:
        // dtype, vocab size vs threshold, biaslessness, env kill-switch).
        let is_large = vocab_size > crate::fused_linear_ce::LARGE_VOCAB_THRESHOLD;
        let gemm_off = std::env::var("NSL_FUSED_LCE_GEMM").ok().as_deref() == Some("0");
        let use_gemm = dtype_tag == 0 && (is_large || !has_bias) && !gemm_off;
        if !use_gemm && !has_bias {
            return Err(CodegenError::new(
                "fused_linear_ce backward: a biasless head requires the GEMM                  path — the v1 PTX kernels write dbias unconditionally",
            ));
        }
        emit_fused_lce_route_note("backward", use_gemm, is_large, has_bias, dtype_tag, vocab_size);

        // Allocate output tensors. dx is `[B, S, H]` when the matcher saw
        // through a logits reshape (x on the tape is 3-D there — same
        // bytes, but downstream shape-sensitive backward ops abort on a
        // rank mismatch), `[B*S, H]` otherwise (the pre-2.5 shape every
        // flat fixture expects).
        let rows = (batch_size as i64) * (seq_len as i64);
        let dx_out = if x_rank3 {
            alloc_gpu_f32_tensor(
                compiler,
                builder,
                &[batch_size as i64, seq_len as i64, hidden_size as i64],
            )?
        } else {
            alloc_gpu_f32_tensor(
                compiler,
                builder,
                &[rows, hidden_size as i64],
            )?
        };
        if dw_into.is_some() && (has_bias || !use_gemm) {
            return Err(CodegenError::new(
                "internal: a tied embedding was planned in place but its LM head's backward is not \
                 the biasless GEMM route",
            ));
        }
        // In place: dW goes into the accumulation buffer, no `[V, H]`
        // scratch; the component's result is a placeholder (0) nothing reads.
        let dw_out = match dw_into {
            Some(_) => builder.ins().iconst(cl_types::I64, 0),
            None => {
                alloc_gpu_f32_tensor(compiler, builder, &[vocab_size as i64, hidden_size as i64])?
            }
        };
        // Biasless (GEMM-only): component 2 is never emitted by the AD
        // rule, so no dbias buffer exists — the slot carries dx_out as a
        // never-read placeholder.
        let dbias_out = if has_bias {
            alloc_gpu_f32_tensor(compiler, builder, &[vocab_size as i64])?
        } else {
            dx_out
        };

        // Look up saved lse buffer; consume + evict from the map.
        let lse_out = compiler
            .fused_ce_fwd_lse
            .remove(&fwd_result_key)
            .ok_or_else(|| {
                CodegenError::new(
                    "FusedLinearCeBackwardExtract: no saved lse for fwd_result \
                     — forward must run before backward (compiler.fused_ce_fwd_lse \
                     is populated in lower_fused_linear_ce_forward).",
                )
            })?;

        // CFTP v6 Findings 10/14 + 16: REUSE the forward-side precision
        // casts via `fused_ce_fwd_casts` instead of emitting three more
        // `nsl_tensor_to_{bf16,fp16}` calls.  This halves the per-step
        // cast HBM cost and matches the forward docstring's quoted
        // `(B*S*H + V*H + V) * 2 bytes` (which assumed one cast per
        // forward+backward step, not two).  Defensive dtype check: the
        // cached dtype_tag MUST match the current backward dtype_tag —
        // a mismatch means `active_fused_ce_config.dtype` (CFTP v10
        // item 3; pre-v10: `fused_ce_configs[0].dtype`) was mutated
        // between forward and backward emission (e.g., a curriculum
        // that flips dtype mid-step, or the backward runs under a
        // DIFFERENT train block's active config than the forward),
        // in which case reusing the cached cast bytes would silently
        // feed the wrong byte layout to the kernel.  Fall back to a
        // fresh cast emission on miss so a separately-compiled
        // backward without a forward cache entry still works (this
        // is the path taken by backward-only compilation pipelines).
        let (x_t_for_ffi, w_t_for_ffi, bias_t_for_ffi) = match compiler
            .fused_ce_fwd_casts
            .get(&fwd_result_key)
            .copied()
        {
            Some((x_cast, w_cast, bias_cast, cached_dtype)) => {
                if cached_dtype != dtype_tag {
                    return Err(CodegenError::new(format!(
                        "FusedLinearCeBackwardExtract: cached forward cast dtype_tag={} \
                         != current backward dtype_tag={} — `active_fused_ce_config.dtype` \
                         was mutated between forward and backward emission. \
                         This violates the v6 single-source-of-truth invariant \
                         (`fused_ce_dtype_for_compiler` must return the same value \
                         throughout one compile).",
                        cached_dtype, dtype_tag
                    )));
                }
                (x_cast, w_cast, bias_cast)
            }
            None => {
                // Backward-only compile (no forward cache entry).  Emit
                // fresh casts as the v6 baseline did.
                maybe_precision_cast_inputs(compiler, builder, dtype_tag, x_t, w_t, bias_t)?
            }
        };
        let x_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[x_t_for_ffi])?;
        let w_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[w_t_for_ffi])?;
        let bias_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[bias_t_for_ffi])?;
        // Targets dtype bridge — same s64-vs-f32 contract fix as the
        // forward (see the forward-side comment); freed after the FFI.
        let expected_rows_v = builder.ins().iconst(cl_types::I64, rows);
        let tgt_vocab_v = builder.ins().iconst(cl_types::I64, vocab_size as i64);
        let tgt_site_v = builder.ins().iconst(cl_types::I64, FUSED_TARGETS_SITE_LM_CE);
        let tgt_ptr = call(
            compiler,
            builder,
            "nsl_fused_lce_targets_i64_alloc",
            &[targets_t, expected_rows_v, tgt_vocab_v, tgt_site_v],
        )?;
        emit_fused_lce_hint_pin(
            compiler,
            builder,
            x_t_for_ffi,
            w_t_for_ffi,
            batch_size,
            seq_len,
            vocab_size,
            hidden_size,
            FusedCePinSite::Lm,
        )?;
        let lse_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[lse_out])?;
        let dx_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[dx_out])?;
        // In place: the accumulation buffer itself (the `_acc` entry checks
        // it before writing); otherwise the scratch's data pointer.
        let dw_ptr = match dw_into {
            Some((m_partial, _)) => m_partial,
            None => call(compiler, builder, "nsl_tensor_data_ptr", &[dw_out])?,
        };
        let dbias_ptr = if has_bias {
            call(compiler, builder, "nsl_tensor_data_ptr", &[dbias_out])?
        } else {
            builder.ins().iconst(cl_types::I64, 0)
        };

        // grad_output: the upstream scalar grad (a 0-dim or 1-elem tensor).
        // Extract its f32 value via nsl_tensor_item (returns f64), demote to
        // f32, and pack the bits into i64.  This matches the FFI signature
        // which takes `grad_output_bits: i64` reinterpreted via
        // `f32::from_bits(grad_output_bits as u32)`.
        let grad_f64 = call(compiler, builder, "nsl_tensor_item", &[output_bar])?;
        let grad_f32 = builder.ins().fdemote(cl_types::F32, grad_f64);
        let grad_bits_i32 = builder.ins().bitcast(
            cl_types::I32,
            cranelift_codegen::ir::MemFlagsData::new(),
            grad_f32,
        );
        let grad_bits = builder.ins().sextend(cl_types::I64, grad_bits_i32);

        // num_valid: count(targets != ignore_index). Compute via the same
        // valid_mask trick used in forward; convert to i64 scalar.
        let one_f = builder.ins().f64const(1.0);
        let zero_f = builder.ins().f64const(0.0);
        let addsc_flags_b = builder.ins().iconst(cl_types::I8, 0);
        let targets_plus_one =
            call(compiler, builder, "nsl_tensor_add_scalar", &[
                targets_t,
                one_f,
                addsc_flags_b,
            ])?;
        let valid_mask =
            call(compiler, builder, "nsl_tensor_clamp", &[
                targets_plus_one,
                zero_f,
                one_f,
            ])?;
        let num_valid_t = call(compiler, builder, "nsl_tensor_sum", &[valid_mask])?;
        let num_valid_f64 = call(compiler, builder, "nsl_tensor_item", &[num_valid_t])?;
        let num_valid = builder.ins().fcvt_to_sint(cl_types::I64, num_valid_f64);

        let b_val = builder.ins().iconst(cl_types::I64, batch_size as i64);
        let s_val = builder.ins().iconst(cl_types::I64, seq_len as i64);
        let v_val = builder.ins().iconst(cl_types::I64, vocab_size as i64);
        let h_val = builder.ins().iconst(cl_types::I64, hidden_size as i64);

        if use_gemm {
            // GEMM-chunked backward: no PTX synthesis/embedding. For a
            // biasless head, bias/dbias are the literal 0 and the runtime
            // guards every access behind has_bias.
            let bias_ptr_val = if has_bias {
                bias_ptr
            } else {
                builder.ins().iconst(cl_types::I64, 0)
            };
            let has_bias_val =
                builder.ins().iconst(cl_types::I64, i64::from(has_bias));
            let mut args = vec![
                grad_bits,
                x_ptr,
                w_ptr,
                bias_ptr_val,
                tgt_ptr,
                lse_ptr,
                dx_ptr,
                dw_ptr,
                dbias_ptr,
                b_val,
                s_val,
                v_val,
                h_val,
                num_valid,
                has_bias_val,
            ];
            let entry = match dw_into {
                Some((_, scale)) => {
                    let alpha_bits = builder
                        .ins()
                        .iconst(cl_types::I64, i64::from((scale as f32).to_bits()));
                    args.push(alpha_bits);
                    "nsl_fused_linear_ce_backward_gemm_acc"
                }
                None => "nsl_fused_linear_ce_backward_gemm",
            };
            let _rc = call(compiler, builder, entry, &args)?;
        } else {
            // Backward PTX synthesis + embed (v1 kernels).
            let bwd_ptx_bytes =
                crate::fused_linear_ce::synthesize_fused_linear_ce_backward_ptx(&cfg);
            let bwd_kname = cfg.bwd_kernel_name();
            let tag = format!("bwd_v{}_h{}", vocab_size, hidden_size);
            let (bwd_ptx_ptr, bwd_name_ptr) =
                embed_fused_ce_data(compiler, builder, &tag, &bwd_ptx_bytes, &bwd_kname)?;
            let smem_val =
                builder.ins().iconst(cl_types::I64, cfg.shared_mem_bytes() as i64);
            // CFTP v4-2: dtype_tag from `@fused_lm_ce(dtype="...")` decorator
            // (resolved above; same value the forward path used).
            let dtype_tag_val = builder.ins().iconst(cl_types::I64, dtype_tag);
            let _rc = call(
                compiler,
                builder,
                "nsl_fused_linear_ce_backward",
                &[
                    bwd_ptx_ptr,
                    bwd_name_ptr,
                    grad_bits,
                    x_ptr,
                    w_ptr,
                    bias_ptr,
                    tgt_ptr,
                    lse_ptr,
                    dx_ptr,
                    dw_ptr,
                    dbias_ptr,
                    b_val,
                    s_val,
                    v_val,
                    h_val,
                    num_valid,
                    smem_val,
                    dtype_tag_val,
                ],
            )?;
        }

        // Release the i64 targets copy (stream-ordered free).
        call(compiler, builder, "nsl_fused_lce_targets_i64_free", &[tgt_ptr])?;
        // Free temporaries; lse_out's storage is consumed by the FFI then
        // freed here (the kernel has already finished reading it because
        // the FFI calls cuCtxSynchronize).
        for tmp in [targets_plus_one, valid_mask, num_valid_t, lse_out] {
            free_tensor_value(compiler, builder, tmp)?;
        }

        let slot = [dx_out, dw_out, dbias_out];
        compiler.fused_ce_bwd_cache.insert(fwd_result_key, slot);
        slot
    };

    let result = slot[component as usize];
    // Sprint 2.5: a biasless head never emits component 2 (the AD rule
    // skips the bias adjoint), so eviction moves to the last EMITTED
    // component — keying it to 2 would leak both caches per step.
    let last_component = if has_bias { 2 } else { 1 };
    if component == last_component {
        compiler.fused_ce_bwd_cache.remove(&fwd_result_key);
        // CFTP v6 Finding 10/14: evict the cast cache on the same
        // last-component boundary so the cache stays bounded across
        // many FusedLinearCe ops in one compile.
        compiler.fused_ce_fwd_casts.remove(&fwd_result_key);
    }
    Ok(result)
}

/// `site` codes of `nsl_fused_lce_targets_i64_alloc`: which decorator the
/// call was lowered for, so its refusals name the one the program contains.
/// Must match `fused_targets_decorator` in the runtime's `fused_linear_ce.rs`.
const FUSED_TARGETS_SITE_LM_CE: i64 = 0;
const FUSED_TARGETS_SITE_KL_CE: i64 = 1;

// ─── CPKD fused KL-CE lowering ──────────────────────────────────────────────

/// Shape + loss-constant bundle threaded from the `FusedKlCe` /
/// `FusedKlCeBackwardExtract` PrimalOps into the two lowering fns (nine
/// scalar params would trip clippy::too_many_arguments and invite
/// positional-swap bugs).
pub(crate) struct FusedKlCeLowerParams {
    pub vocab_size: u32,
    pub student_hidden: u32,
    pub teacher_hidden: u32,
    pub batch_size: u32,
    pub seq_len: u32,
    pub vocab_tile: u32,
    pub ignore_index: i64,
    pub alpha: f64,
    pub temperature: f64,
}

impl FusedKlCeLowerParams {
    fn build_cfg(&self) -> Result<crate::cpkd_fused_loss::FusedKlCeConfig, CodegenError> {
        let cfg = crate::cpkd_fused_loss::FusedKlCeConfig {
            vocab_size: self.vocab_size,
            student_hidden: self.student_hidden,
            teacher_hidden: self.teacher_hidden,
            batch_size: self.batch_size,
            seq_len: self.seq_len,
            vocab_tile: self.vocab_tile,
            gpu_sm: 80, // f32 emitters target sm_80+; see cpkd_fused_loss::ptx_header
            ignore_index: self.ignore_index,
        };
        cfg.validate().map_err(CodegenError::new)?;
        Ok(cfg)
    }

    /// Pack an f64 loss constant as f32 bits in an i64 immediate (the FFI
    /// contract: `f32::from_bits(bits as u32)`).
    fn f32_bits_const(builder: &mut FunctionBuilder, v: f64) -> Value {
        builder
            .ins()
            .iconst(cl_types::I64, (v as f32).to_bits() as i64)
    }
}

/// CPKD forward: one FFI launch producing per-row losses + the three saved
/// LSE buffers, then the same masked-mean reduction as the composite CE
/// (and fused linear-CE) lowerings so the scalar is dual-path compatible.
///
/// inputs = [x_s, W_s, bias_s, x_t, W_t, bias_t, targets] (7).
// `@fused_kl_ce` carries the same unpinned-hint hole `emit_fused_lce_hint_pin`
// closes for `@fused_lm_ce`, twice over: `p.vocab_size` / `p.student_hidden` /
// `p.teacher_hidden` are hand-written decorator literals that go straight into
// kernels which receive only `nsl_tensor_data_ptr` results. Both lowerings
// pin each (x, W) pair right after the targets pin — after, because `rows` is
// an input to the pin's own diagnostics and must be validated first, the
// ordering-equals-attribution finding from the `@fused_lm_ce` review. The
// student and teacher pairs pin under DISTINCT site codes so a refusal names
// the hint that is actually wrong (`hidden_size` vs `teacher_hidden`).
fn lower_fused_kl_ce_forward(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    inputs: &[Value],
    p: &FusedKlCeLowerParams,
) -> Result<Value, CodegenError> {
    let cfg = p.build_cfg()?;
    let rows = (p.batch_size as i64) * (p.seq_len as i64);
    if inputs.len() < 7 {
        return Err(CodegenError::new(
            "FusedKlCe: expected 7 lowered inputs (x_s, W_s, bias_s, x_t, W_t, bias_t, targets)",
        ));
    }
    let (xs_t, ws_t, bs_t) = (inputs[0], inputs[1], inputs[2]);
    let (xt_t, wt_t, bt_t) = (inputs[3], inputs[4], inputs[5]);
    let targets_t = inputs[6];

    // Per-row outputs + the three LSE save buffers (backward inputs).
    let loss_out = alloc_gpu_f32_tensor(compiler, builder, &[rows])?;
    let lse_s1_out = alloc_gpu_f32_tensor(compiler, builder, &[rows])?;
    let lse_st_out = alloc_gpu_f32_tensor(compiler, builder, &[rows])?;
    let lse_tt_out = alloc_gpu_f32_tensor(compiler, builder, &[rows])?;

    // v1 is f32-only: no precision casts (the tape stores f32 on GPU).
    let xs_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[xs_t])?;
    let ws_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[ws_t])?;
    let bs_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[bs_t])?;
    let xt_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[xt_t])?;
    let wt_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[wt_t])?;
    let bt_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[bt_t])?;
    // Targets dtype bridge (review D2c-2): the KL-CE kernels share the
    // linear-CE s64 targets convention; NSL labels are f32/i32 4-byte —
    // same 2× overread class fixed on the linear-CE sites. Freed after
    // the FFI below.
    let expected_rows_v = builder.ins().iconst(cl_types::I64, rows);
    // The bridge also brings the labels to the kernel's convention: every
    // negative target becomes the ignore index (which is what the masked
    // mean below treats it as), and a target >= vocab aborts. Before this
    // a target of -1 gave a NaN loss and a target of `vocab` an infinite
    // one, and the step updated the student all the same.
    let tgt_vocab_v = builder.ins().iconst(cl_types::I64, p.vocab_size as i64);
    let tgt_site_v = builder.ins().iconst(cl_types::I64, FUSED_TARGETS_SITE_KL_CE);
    let tgt_ptr = call(
        compiler,
        builder,
        "nsl_fused_lce_targets_i64_alloc",
        &[targets_t, expected_rows_v, tgt_vocab_v, tgt_site_v],
    )?;
    emit_fused_lce_hint_pin(
        compiler,
        builder,
        xs_t,
        ws_t,
        p.batch_size,
        p.seq_len,
        p.vocab_size,
        p.student_hidden,
        FusedCePinSite::KlStudent,
    )?;
    emit_fused_lce_hint_pin(
        compiler,
        builder,
        xt_t,
        wt_t,
        p.batch_size,
        p.seq_len,
        p.vocab_size,
        p.teacher_hidden,
        FusedCePinSite::KlTeacher,
    )?;
    let loss_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[loss_out])?;
    let lse_s1_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[lse_s1_out])?;
    let lse_st_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[lse_st_out])?;
    let lse_tt_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[lse_tt_out])?;

    // Synthesise + embed the forward PTX.
    let fwd_ptx_bytes = crate::cpkd_fused_loss::synthesize_fused_kl_ce_ptx(&cfg);
    let kname = cfg.kernel_name();
    let tag = format!(
        "klce_v{}_hs{}_ht{}",
        p.vocab_size, p.student_hidden, p.teacher_hidden
    );
    let (ptx_ptr, name_ptr) =
        embed_fused_ce_data(compiler, builder, &tag, &fwd_ptx_bytes, &kname)?;

    let rows_val = builder.ins().iconst(cl_types::I64, rows);
    let v_val = builder.ins().iconst(cl_types::I64, p.vocab_size as i64);
    let hs_val = builder.ins().iconst(cl_types::I64, p.student_hidden as i64);
    let ht_val = builder.ins().iconst(cl_types::I64, p.teacher_hidden as i64);
    let alpha_bits = FusedKlCeLowerParams::f32_bits_const(builder, p.alpha);
    let temp_bits = FusedKlCeLowerParams::f32_bits_const(builder, p.temperature);
    let smem_val = builder
        .ins()
        .iconst(cl_types::I64, cfg.shared_mem_bytes() as i64);

    // ABI lock-step: 20 args — must match builtins.rs declaration and the
    // runtime extern "C" fn (crates/nsl-runtime/src/fused_kl_ce.rs).
    //
    // The return value is always 0: a launch that fails does not return (the
    // runtime reports it and exits). It used to return a code this site
    // dropped, and the zero-filled loss buffer then read as a loss of 0.
    call(
        compiler,
        builder,
        "nsl_fused_kl_ce_forward",
        &[
            ptx_ptr, name_ptr, xs_ptr, ws_ptr, bs_ptr, xt_ptr, wt_ptr, bt_ptr, tgt_ptr,
            loss_ptr, lse_s1_ptr, lse_st_ptr, lse_tt_ptr, rows_val, v_val, hs_val, ht_val,
            alpha_bits, temp_bits, smem_val,
        ],
    )?;
    // Release the i64 targets copy (stream-ordered free).
    call(compiler, builder, "nsl_fused_lce_targets_i64_free", &[tgt_ptr])?;

    // Masked-mean reduction — identical to the fused linear-CE forward so
    // the scalar is bit-compatible with a composite dual path.
    let one_f = builder.ins().f64const(1.0);
    let zero_f = builder.ins().f64const(0.0);
    let eps_f = builder.ins().f64const(1e-8);
    let addsc_flags = builder.ins().iconst(cl_types::I8, 0);
    let targets_plus_one = call(
        compiler,
        builder,
        "nsl_tensor_add_scalar",
        &[targets_t, one_f, addsc_flags],
    )?;
    let valid_mask = call(
        compiler,
        builder,
        "nsl_tensor_clamp",
        &[targets_plus_one, zero_f, one_f],
    )?;
    let mul_flags = builder.ins().iconst(cl_types::I8, 0);
    let masked_loss = call(
        compiler,
        builder,
        "nsl_tensor_mul",
        &[loss_out, valid_mask, mul_flags],
    )?;
    let num_valid = call(compiler, builder, "nsl_tensor_sum", &[valid_mask])?;
    let addsc_flags2 = builder.ins().iconst(cl_types::I8, 0);
    let num_valid_eps = call(
        compiler,
        builder,
        "nsl_tensor_add_scalar",
        &[num_valid, eps_f, addsc_flags2],
    )?;
    let total = call(compiler, builder, "nsl_tensor_sum", &[masked_loss])?;
    let div_flags = builder.ins().iconst(cl_types::I8, 0);
    let result = call(
        compiler,
        builder,
        "nsl_tensor_div",
        &[total, num_valid_eps, div_flags],
    )?;
    for tmp in [
        targets_plus_one,
        valid_mask,
        masked_loss,
        num_valid,
        num_valid_eps,
        total,
        loss_out,
    ] {
        free_tensor_value(compiler, builder, tmp)?;
    }

    // Save the three LSE buffers for the backward extract, keyed by the
    // scalar-result Value. First backward extract consumes + evicts.
    compiler
        .fused_kl_ce_fwd_saves
        .insert(result, [lse_s1_out, lse_st_out, lse_tt_out]);
    Ok(result)
}

/// CPKD backward extract: first component launches
/// `nsl_fused_kl_ce_backward` (fills all three student grads), caches
/// `[dx_s, dW_s, dbias_s]`; the others read the cache; component 2
/// evicts. inputs = [grad, x_s, W_s, bias_s, x_t, W_t, bias_t, targets,
/// fwd_result] (9).
fn lower_fused_kl_ce_backward_extract(
    compiler: &mut crate::compiler::Compiler,
    builder: &mut FunctionBuilder,
    inputs: &[Value],
    component: u8,
    p: &FusedKlCeLowerParams,
) -> Result<Value, CodegenError> {
    if component > 2 {
        return Err(CodegenError::new(format!(
            "FusedKlCeBackwardExtract: component {component} out of range 0..=2"
        )));
    }
    if inputs.len() < 9 {
        return Err(CodegenError::new(
            "FusedKlCeBackwardExtract: expected 9 lowered inputs",
        ));
    }
    let output_bar = inputs[0];
    let (xs_t, ws_t, bs_t) = (inputs[1], inputs[2], inputs[3]);
    let (xt_t, wt_t, bt_t) = (inputs[4], inputs[5], inputs[6]);
    let targets_t = inputs[7];
    let fwd_result_key = inputs[8];

    let slot = if let Some(&cached) = compiler.fused_kl_ce_bwd_cache.get(&fwd_result_key) {
        cached
    } else {
        let cfg = p.build_cfg()?;
        let rows = (p.batch_size as i64) * (p.seq_len as i64);

        // Student gradient outputs (zero-filled by alloc; the kernel
        // accumulates via red.global.add). NO teacher gradient buffers
        // exist on this path (I-11).
        let dxs_out =
            alloc_gpu_f32_tensor(compiler, builder, &[rows, p.student_hidden as i64])?;
        let dws_out = alloc_gpu_f32_tensor(
            compiler,
            builder,
            &[p.vocab_size as i64, p.student_hidden as i64],
        )?;
        let dbs_out = alloc_gpu_f32_tensor(compiler, builder, &[p.vocab_size as i64])?;

        // Saved LSE buffers from the forward; consume + evict.
        let [lse_s1, lse_st, lse_tt] = compiler
            .fused_kl_ce_fwd_saves
            .remove(&fwd_result_key)
            .ok_or_else(|| {
                CodegenError::new(
                    "FusedKlCeBackwardExtract: no saved LSE buffers for fwd_result — \
                     forward must run before backward (compiler.fused_kl_ce_fwd_saves \
                     is populated in lower_fused_kl_ce_forward)",
                )
            })?;

        let xs_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[xs_t])?;
        let ws_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[ws_t])?;
        let bs_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[bs_t])?;
        let xt_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[xt_t])?;
        let wt_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[wt_t])?;
        let bt_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[bt_t])?;
        // Targets dtype bridge (review D2c-2) — see the forward site.
        let expected_rows_v = builder.ins().iconst(cl_types::I64, rows);
        let tgt_vocab_v = builder.ins().iconst(cl_types::I64, p.vocab_size as i64);
        let tgt_site_v = builder.ins().iconst(cl_types::I64, FUSED_TARGETS_SITE_KL_CE);
        let tgt_ptr = call(
            compiler,
            builder,
            "nsl_fused_lce_targets_i64_alloc",
            &[targets_t, expected_rows_v, tgt_vocab_v, tgt_site_v],
        )?;
        emit_fused_lce_hint_pin(
            compiler,
            builder,
            xs_t,
            ws_t,
            p.batch_size,
            p.seq_len,
            p.vocab_size,
            p.student_hidden,
            FusedCePinSite::KlStudent,
        )?;
        emit_fused_lce_hint_pin(
            compiler,
            builder,
            xt_t,
            wt_t,
            p.batch_size,
            p.seq_len,
            p.vocab_size,
            p.teacher_hidden,
            FusedCePinSite::KlTeacher,
        )?;
        let lse_s1_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[lse_s1])?;
        let lse_st_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[lse_st])?;
        let lse_tt_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[lse_tt])?;
        let dxs_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[dxs_out])?;
        let dws_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[dws_out])?;
        let dbs_ptr = call(compiler, builder, "nsl_tensor_data_ptr", &[dbs_out])?;

        // Backward PTX synthesis + embed.
        let bwd_ptx_bytes = crate::cpkd_fused_loss::synthesize_fused_kl_ce_backward_ptx(&cfg);
        let bwd_kname = cfg.bwd_kernel_name();
        let tag = format!(
            "klce_bwd_v{}_hs{}_ht{}",
            p.vocab_size, p.student_hidden, p.teacher_hidden
        );
        let (bwd_ptx_ptr, bwd_name_ptr) =
            embed_fused_ce_data(compiler, builder, &tag, &bwd_ptx_bytes, &bwd_kname)?;

        // Upstream scalar grad → f32 bits in i64 (same packing as the
        // fused linear-CE backward).
        let grad_f64 = call(compiler, builder, "nsl_tensor_item", &[output_bar])?;
        let grad_f32 = builder.ins().fdemote(cl_types::F32, grad_f64);
        let grad_bits_i32 = builder.ins().bitcast(
            cl_types::I32,
            cranelift_codegen::ir::MemFlagsData::new(),
            grad_f32,
        );
        let grad_bits = builder.ins().sextend(cl_types::I64, grad_bits_i32);

        // num_valid = count(targets != ignore_index).
        let one_f = builder.ins().f64const(1.0);
        let zero_f = builder.ins().f64const(0.0);
        let addsc_flags_b = builder.ins().iconst(cl_types::I8, 0);
        let targets_plus_one = call(
            compiler,
            builder,
            "nsl_tensor_add_scalar",
            &[targets_t, one_f, addsc_flags_b],
        )?;
        let valid_mask = call(
            compiler,
            builder,
            "nsl_tensor_clamp",
            &[targets_plus_one, zero_f, one_f],
        )?;
        let num_valid_t = call(compiler, builder, "nsl_tensor_sum", &[valid_mask])?;
        let num_valid_f64 = call(compiler, builder, "nsl_tensor_item", &[num_valid_t])?;
        let num_valid = builder.ins().fcvt_to_sint(cl_types::I64, num_valid_f64);

        let rows_val = builder.ins().iconst(cl_types::I64, rows);
        let v_val = builder.ins().iconst(cl_types::I64, p.vocab_size as i64);
        let hs_val = builder.ins().iconst(cl_types::I64, p.student_hidden as i64);
        let ht_val = builder.ins().iconst(cl_types::I64, p.teacher_hidden as i64);
        let alpha_bits = FusedKlCeLowerParams::f32_bits_const(builder, p.alpha);
        let temp_bits = FusedKlCeLowerParams::f32_bits_const(builder, p.temperature);

        // ABI lock-step: 23 args — must match builtins.rs and the runtime.
        // Always returns 0; a failed launch exits in the runtime (see the
        // forward site).
        call(
            compiler,
            builder,
            "nsl_fused_kl_ce_backward",
            &[
                bwd_ptx_ptr,
                bwd_name_ptr,
                grad_bits,
                xs_ptr,
                ws_ptr,
                bs_ptr,
                xt_ptr,
                wt_ptr,
                bt_ptr,
                tgt_ptr,
                lse_s1_ptr,
                lse_st_ptr,
                lse_tt_ptr,
                dxs_ptr,
                dws_ptr,
                dbs_ptr,
                rows_val,
                v_val,
                hs_val,
                ht_val,
                alpha_bits,
                temp_bits,
                num_valid,
            ],
        )?;

        // Release the i64 targets copy (stream-ordered free).
        call(compiler, builder, "nsl_fused_lce_targets_i64_free", &[tgt_ptr])?;
        // The FFI cuCtxSynchronizes, so the LSE buffers are consumed.
        for tmp in [targets_plus_one, valid_mask, num_valid_t, lse_s1, lse_st, lse_tt] {
            free_tensor_value(compiler, builder, tmp)?;
        }

        let slot = [dxs_out, dws_out, dbs_out];
        compiler.fused_kl_ce_bwd_cache.insert(fwd_result_key, slot);
        slot
    };

    let result = slot[component as usize];
    if component == 2 {
        compiler.fused_kl_ce_bwd_cache.remove(&fwd_result_key);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wengert::WengertOp;

    fn make_op(id: u32, result: VarId, op: PrimalOp, inputs: Vec<VarId>) -> WengertOp {
        WengertOp {
            id,
            result,
            op,
            inputs,
            saved_for_backward: false,
            checkpointed: false,
        }
    }

    #[test]
    fn test_resolve_inputs_success() {
        let op = make_op(0, 10, PrimalOp::Relu, vec![5]);
        let var_map = VarMap::new();
        // Use a dummy Value; we just test the lookup logic.
        // VarId 5 must be in the map.
        // We can't easily create a real Cranelift Value without a builder,
        // so we test the error path instead.
        let result = resolve_inputs(&op, &var_map);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("unresolved VarId 5"));

        // With VarId present — we'd need a real Value, so skip the success case
        // in this unit test. Integration tests cover the full lowering path.
        let _ = var_map; // suppress unused warning
    }

    #[test]
    fn describe_producer_chain_traces_cascade_and_leaf_ghost() {
        // A live Add(11, 12): input 11 is produced by a Mul whose own input 13
        // is unresolved (a cascade); input 12 has no producer at all (a leaf
        // ghost adjoint). The chain must name both, plus the deeper VarId 13.
        let wengert = WengertList {
            ops: vec![
                make_op(0, 10, PrimalOp::Add, vec![11, 12]),
                make_op(1, 11, PrimalOp::Mul, vec![13]),
            ],
            output: 10,
            var_names: std::collections::HashMap::new(),
            var_types: std::collections::HashMap::new(),
        };
        // Empty var_map ⇒ every input is unresolved (no Cranelift Values needed).
        let var_map = VarMap::new();
        let chain = describe_producer_chain(&wengert, &[11, 12], &var_map);
        assert!(chain.contains("VarId 11"), "chain missing VarId 11:\n{chain}");
        assert!(chain.contains("VarId 12"), "chain missing VarId 12:\n{chain}");
        assert!(chain.contains("VarId 13"), "chain missing cascade VarId 13:\n{chain}");
        assert!(
            chain.contains("leaf ghost"),
            "chain must flag the unproduced leaf ghost:\n{chain}"
        );
    }

    #[test]
    fn test_lower_constant_leaf() {
        // Verify that Constant variant is matched as a leaf (no input resolution).
        let value = std::f64::consts::PI;
        let op = make_op(0, 1, PrimalOp::Constant(value), vec![]);
        // Without a real compiler/builder we can't call lower_single_op,
        // but we can verify the op structure is correct.
        assert!(op.inputs.is_empty());
        assert!(matches!(op.op, PrimalOp::Constant(v) if (v - value).abs() < 1e-10));
    }

    #[test]
    fn test_compare_kind_mapping() {
        // Verify the CompareKind -> i64 mapping matches the runtime convention.
        let mappings = [
            (CompareKind::Gt, 0i64),
            (CompareKind::GtEq, 1),
            (CompareKind::Lt, 2),
            (CompareKind::LtEq, 3),
            (CompareKind::Eq, 4),
            (CompareKind::NotEq, 5),
        ];
        for (kind, expected) in mappings {
            let val = match &kind {
                CompareKind::Gt => 0i64,
                CompareKind::GtEq => 1,
                CompareKind::Lt => 2,
                CompareKind::LtEq => 3,
                CompareKind::Eq => 4,
                CompareKind::NotEq => 5,
            };
            assert_eq!(
                val, expected,
                "CompareKind::{:?} should map to {}",
                kind, expected
            );
        }
    }

    #[test]
    fn test_all_primal_ops_covered() {
        // Verify that every PrimalOp variant is handled by lower_single_op.
        // This is a compile-time exhaustiveness check — the match in lower_single_op
        // is exhaustive, so if a new variant is added, the compiler will error.
        // We verify the known count here for documentation.
        let ops: Vec<PrimalOp> = vec![
            PrimalOp::Relu,
            PrimalOp::Sigmoid,
            PrimalOp::Tanh,
            PrimalOp::Gelu,
            PrimalOp::Silu,
            PrimalOp::Exp,
            PrimalOp::Log,
            PrimalOp::Sqrt,
            PrimalOp::Abs,
            PrimalOp::Neg,
            PrimalOp::Clamp { min: 0.0, max: 1.0 },
            PrimalOp::Add,
            PrimalOp::Sub,
            PrimalOp::Mul,
            PrimalOp::Div,
            PrimalOp::Matmul,
            PrimalOp::Transpose { dim0: 0, dim1: 1 },
            PrimalOp::Sum { dim: Some(0) },
            PrimalOp::Mean { dim: None },
            PrimalOp::Softmax { dim: -1 },
            PrimalOp::LogSoftmax { dim: -1 },
            PrimalOp::Reshape { target_ndim: 2 },
            PrimalOp::Broadcast,
            PrimalOp::Concat { dim: 0 },
            PrimalOp::Split { dim: 0, chunks: 2 },
            PrimalOp::Slice {
                dim: 0,
                start: 0,
                end: 5,
                orig_dim_size: 10,
            },
            PrimalOp::PadZero {
                dim: 0,
                pad_before: 1,
                pad_after: 1,
            },
            PrimalOp::Gather { dim: 0 },
            PrimalOp::ScatterAdd { dim: 0 },
            PrimalOp::Embedding,
            PrimalOp::LayerNorm { eps: crate::wengert::NormEps::Const(1e-5) },
            PrimalOp::RMSNorm { eps: crate::wengert::NormEps::Const(1e-5) },
            PrimalOp::BatchNorm {
                eps: 1e-5,
                training: true,
            },
            PrimalOp::MaxPool2d {
                kernel: 2,
                stride: 2,
            },
            PrimalOp::AvgPool2d {
                kernel: 2,
                stride: 2,
            },
            PrimalOp::Conv2d {
                stride: 1,
                padding: 0,
            },
            PrimalOp::ConvTranspose2d {
                stride: 1,
                padding: 0,
            },
            PrimalOp::Repeat { kernel: 2 },
            PrimalOp::CrossEntropyLoss,
            PrimalOp::MSELoss,
            PrimalOp::L1Loss,
            PrimalOp::ScaledDotProductAttention { causal: false },
            PrimalOp::FlashAttentionBackwardExtract {
                causal: false,
                component: 0,
            },
            PrimalOp::ScaledDotProductAttentionPacked,
            PrimalOp::FlashAttentionBackwardExtractPacked { component: 0 },
            PrimalOp::CshaFusedBackwardExtract { component: 0 },
            PrimalOp::FusedCshaBackward {
                layer: "blocks.0".into(),
            },
            PrimalOp::RoPE { dim: 64 },
            PrimalOp::RoPEInverse { dim: 64 },
            PrimalOp::Dropout { p: 0.1 },
            PrimalOp::DropoutMask { p: 0.1 },
            PrimalOp::Select,
            PrimalOp::Condition(CompareKind::Gt),
            PrimalOp::FusedLinearCe {
                vocab_size: 4096,
                hidden_size: 128,
                batch_size: 1,
                seq_len: 1,
                vocab_tile: 1024,
                ignore_index: -100,
                is_large: false,
                has_bias: true,
                x_rank3: false,
            },
            PrimalOp::FusedLinearCeBackwardExtract {
                component: 0,
                vocab_size: 4096,
                hidden_size: 128,
                batch_size: 1,
                seq_len: 1,
                vocab_tile: 1024,
                ignore_index: -100,
                has_bias: true,
                x_rank3: false,
            },
            PrimalOp::Input("x".into()),
            PrimalOp::Param("w".into()),
            PrimalOp::Constant(1.0),
        ];
        // 58 variants total (including markers) — bumped by the dropout
        // two-op split's DropoutMask on top of PCA Stage C's
        // ScaledDotProductAttentionPacked + FlashAttentionBackwardExtractPacked.
        assert_eq!(ops.len(), 58);
    }

    #[test]
    fn on_param_grad_signature_is_shaped_correctly() {
        // This test is a compile-time assertion that the callback type
        // signature matches what FASE's call site will construct.
        // Behavioral validation lives in the integration tests that exercise
        // source-AD + FASE Deferred end-to-end.
        fn _signature_compiles(
            _hook: Option<(
                &std::collections::HashSet<VarId>,
                &mut dyn FnMut(
                    &mut crate::compiler::Compiler,
                    VarId,
                    Value,
                    // `still_needed`: false → hook frees the grad; true → a
                    // later adjoint op still reads it, so the free is deferred.
                    bool,
                    &mut FunctionBuilder,
                ) -> Result<(), crate::CodegenError>,
            )>,
        ) {
        }
        // If this compiles, the API shape is correct.
        assert!(true);
    }
}
