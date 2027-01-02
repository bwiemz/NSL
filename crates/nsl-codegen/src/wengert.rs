//! M40: Wengert tape (flat SoA straight-line SSA) for source-to-source AD.

pub type OpId = u32;
pub type VarId = u32;

/// The low bound of the ADJOINT half of the `OpId` space.
///
/// # Why the two tapes may not share an id space
///
/// The primal and the adjoint are separate [`WengertTape`]s, and until this
/// split they both numbered from 0 — the adjoint rewriters renumber their
/// list to `id == index` after every splice, so adjoint id `k` and primal id
/// `k` were the same `u32`. That is only safe while no id-keyed table built
/// from ONE list is consulted against ops from the OTHER, and the lowerer
/// does exactly that: [`crate::wengert_lower::compile_wengert_ops`] lowers
/// both lists and looks up `claims.op_to_chain.get(&op.id)` — a map keyed by
/// PRIMAL ids — on every op it walks. A CCR recompute clone of an unclaimed
/// SDPA, renumbered into a claimed primal id, would take the claimed
/// chain's fused-forward path under another layer's save buffers.
///
/// Today that is held off by a single `bus.clear_csha_backward_claims()`
/// placed between the forward and adjoint lowerings — a TEMPORAL invariant
/// at one call site, with nothing enforcing it against a new call site, an
/// early return, or a reordering. Splitting the space makes the collision
/// unrepresentable instead: primal ids stay below this bound, adjoint ids
/// start at it, so a primal-keyed lookup structurally cannot match an
/// adjoint op no matter when it runs.
///
/// `1 << 31` (not `u32::MAX / 2`) so the discriminator is a single high bit:
/// each half holds 2^31 ops, ~5 orders of magnitude above the largest tape
/// this compiler has ever built. [`adjoint_op_id`] refuses to wrap.
pub const ADJOINT_ID_BASE: OpId = 1 << 31;

/// Which tape an [`OpId`] belongs to. Recoverable from the id alone — that
/// is the point of the split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdSpace {
    Primal,
    Adjoint,
}

/// The tape an id belongs to, from the id alone.
pub fn id_space(id: OpId) -> IdSpace {
    if id >= ADJOINT_ID_BASE {
        IdSpace::Adjoint
    } else {
        IdSpace::Primal
    }
}

/// The adjoint-space id for positional index `index`.
///
/// Panics rather than wrapping: a wrapped index would land back in the
/// PRIMAL half, which is precisely the collision this split exists to make
/// unrepresentable. A silent wrap here would be worse than the bug it
/// replaces, because the header would then promise a disjointness that no
/// longer held.
pub fn adjoint_op_id(index: usize) -> OpId {
    let off = u32::try_from(index).unwrap_or_else(|_| {
        panic!(
            "adjoint tape index {index} exceeds the u32 id space — the \
             adjoint/primal id split cannot be maintained"
        )
    });
    ADJOINT_ID_BASE.checked_add(off).unwrap_or_else(|| {
        panic!(
            "adjoint tape index {index} overflows the adjoint id half \
             (base {ADJOINT_ID_BASE}) — ids would wrap into the primal \
             space and alias a claim key"
        )
    })
}

/// Renumber an adjoint op slice to `ADJOINT_ID_BASE + index`.
///
/// THE ONLY sanctioned way to renumber an adjoint tape. The adjoint
/// rewriters each used to write `op.id = i as u32` inline; every one of
/// those was a site that could silently reintroduce the primal collision,
/// so they now funnel through here and a static gate
/// (`tests/adjoint_id_space_gate.rs`) refuses new raw ones.
///
/// Ids stay positional WITHIN the adjoint (the property `ccr.rs`'s splice
/// renumbering relies on) — only the base moves.
pub fn renumber_adjoint_ids(ids: &mut [OpId]) {
    for (i, id) in ids.iter_mut().enumerate() {
        *id = adjoint_op_id(i);
    }
}

pub fn renumber_adjoint_ops(ops: &mut [WengertOp]) {
    for (i, op) in ops.iter_mut().enumerate() {
        op.id = adjoint_op_id(i);
    }
}

/// Slice form of [`WengertTape::assert_ids_in_space`], for slices of [`OpId`].
pub fn assert_op_ids_in_space(ids: &[OpId], space: IdSpace, context: &str) {
    for &id in ids {
        let actual = id_space(id);
        assert!(
            actual == space,
            "Wengert op id {id} is in the {actual:?} id space after \
             {context}, expected {space:?} — an id-keyed table built from \
             the other tape (CSHA claims, CCR's exemption set) can alias \
             this op the moment the two halves overlap",
        );
    }
}

/// Slice form of [`WengertTape::assert_ids_in_space`], for the rewriters
/// that hold a bare `Vec<WengertOp>` rather than a whole tape.
pub fn assert_ids_in_space(ops: &[WengertOp], space: IdSpace, context: &str) {
    for op in ops {
        let actual = id_space(op.id);
        assert!(
            actual == space,
            "Wengert op id {} is in the {actual:?} id space after \
             {context}, expected {space:?} — an id-keyed table built from \
             the other tape (CSHA claims, CCR's exemption set) can alias \
             this op the moment the two halves overlap",
            op.id
        );
    }
}

/// Paper §5.3 checkpointing-aware backward: identifier for a
/// "recompute subgraph" — a connected slice of the forward Wengert list
/// whose values are intentionally NOT persisted across the forward /
/// backward boundary and are recomputed on demand during backward.
///
/// v1 ships a singleton: only one prologue subgraph per @checkpoint
/// function (RMSNorm + Q/K/V projections + RoPE). Multi-subgraph
/// (e.g. selective post-norm) is deferred to v2 (`SubgraphId(1..)`).
///
/// Wire-up: assigned by the `WengertExtractor::with_checkpoint_policy`
/// stamping pass (cycle-10 Task 5), consumed by the dispatch fork at
/// `flash_attention_v2/mod.rs::synthesize_backward_with_tier` (Task 9).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubgraphId(pub u32);

/// Cranelift-level type tag for a VarId in the Wengert graph.
///
/// The lowerer needs to know whether a VarId is a tensor pointer (i64),
/// a raw f64 scalar, a raw i64 integer, or an NslList pointer so it can
/// emit the correct IR (e.g., skip `nsl_tensor_item` on non-tensor values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WengertType {
    /// i64 — NslTensor pointer (from param_list, forward ops like matmul, relu, etc.)
    Tensor,
    /// f64 — raw scalar float (from nsl_tensor_item)
    Scalar,
    /// i64 — raw integer (dimension size, index, from shape subscript or int())
    Integer,
    /// i64 — NslList pointer (from nsl_tensor_shape, list literals)
    List,
}

/// Determine the `WengertType` produced by a `PrimalOp`.
///
/// `Constant` defaults to `Tensor` because most constants in the graph
/// (especially adjoint seeds) are used in tensor arithmetic.  The
/// `WengertExtractor` overrides specific constants to `Scalar`/`Integer`
/// when it knows from context (e.g., subscript index, list element).
pub fn type_for_op(op: &PrimalOp) -> WengertType {
    match op {
        PrimalOp::Constant(_) => WengertType::Tensor, // overridden by extractor when needed
        PrimalOp::Passthrough(name) => match name.as_str() {
            "shape" | "list" => WengertType::List,
            // Item 4: a `.shape` read the compiler answered from proven dims.
            // It yields the SAME `NslList` handle `nsl_tensor_shape` would
            // have, so it must be typed `List` — the default `Tensor` arm
            // sends the handle to `nsl_tensor_free` at scope exit, which is a
            // `free(): invalid pointer` abort on the first step.
            n if n.starts_with(crate::lm_head_inference::CONST_SHAPE_PREFIX) => {
                WengertType::List
            }
            "ndim" | "subscript" | "int" => WengertType::Integer,
            "float" => WengertType::Scalar,
            // "item" stays Tensor: the lowerer wraps the f64 back into a 0-dim
            // scalar tensor so the result can be used in tensor arithmetic (Mul, Add, etc.).
            // If the consumer is "int()", it handles Tensor input via nsl_tensor_item + fcvt.
            _ => WengertType::Tensor, // reshape, contiguous, cos, sin, item, etc.
        },
        _ => WengertType::Tensor, // All tensor ops (Input, Param, Relu, Matmul, ...)
    }
}

/// The type of `op`'s result, given the types of what it reads. Arithmetic on
/// whole numbers makes a number, not a tensor: a whole one, except that `/`
/// is true division, as everywhere in the language.
pub fn result_type(
    op: &PrimalOp,
    result: VarId,
    inputs: &[VarId],
    var_types: &VarTypeTable,
) -> WengertType {
    let stamped = var_types.get(result);
    match op {
        PrimalOp::Add | PrimalOp::Sub | PrimalOp::Mul | PrimalOp::Div
            if inputs
                .iter()
                .all(|&v| var_types.get(v) == Some(WengertType::Integer)) =>
        {
            if matches!(op, PrimalOp::Div) { WengertType::Scalar } else { WengertType::Integer }
        }
        // The extractor says what a literal is.
        PrimalOp::Constant(_) => stamped.unwrap_or(type_for_op(op)),
        // A leaf that holds a number or a list of numbers (a captured
        // `float`/`int`, a numeric model field, a shape): as a tensor, its
        // bits would be read as a pointer.
        PrimalOp::Param(_) | PrimalOp::Input(_)
            if matches!(
                stamped,
                Some(WengertType::Scalar | WengertType::Integer | WengertType::List)
            ) =>
        {
            stamped.unwrap_or(WengertType::Tensor)
        }
        _ => type_for_op(op),
    }
}

/// Does this `PrimalOp` produce a tensor that (zero-copy) aliases one of
/// its inputs' storage — a "view"? CSLA weight-streaming's `view_of`
/// chain (stmt.rs) uses this to keep a param resident whenever a view of
/// it is still live, since evicting the param would free the storage the
/// view's data pointer aliases.
///
/// `Transpose`/`Reshape` are the AD-internal struct variants (the latter
/// only synthesized for backward-pass shape restoration). User-facing
/// `.reshape()`/`.contiguous()`/`.expand()`/`.squeeze()`/`.unsqueeze()`
/// calls compile to `Passthrough` and are runtime view ops too (see
/// `nsl_tensor_{reshape,contiguous,expand,squeeze,unsqueeze}` — reshape is
/// zero-copy for a contiguous source, contiguous returns the same pointer
/// when already contiguous, expand/unsqueeze always alias).
pub fn is_view_producing_op(op: &PrimalOp) -> bool {
    match op {
        PrimalOp::Transpose { .. } | PrimalOp::Reshape { .. } => true,
        PrimalOp::Passthrough(name) => {
            matches!(
                name.as_str(),
                "reshape" | "contiguous" | "expand" | "squeeze" | "unsqueeze"
            ) || name.starts_with(crate::source_ad::UNSQUEEZE_AT_PREFIX)
        }
        _ => false,
    }
}

/// A single operation in the primal (forward) computation trace.
#[derive(Debug, Clone)]
pub struct WengertOp {
    pub id: OpId,
    pub result: VarId,
    pub op: PrimalOp,
    pub inputs: Vec<VarId>,
    pub saved_for_backward: bool,
    pub checkpointed: bool,
}

/// Which gradient a `PrimalOp::Conv2dBackward` computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvGradKind {
    Input,
    Weight,
    Bias,
}

/// The epsilon of a LayerNorm / RMSNorm.
///
/// `Const` is a compile-time value: a literal, or one the extractor proves the
/// argument still holds. `Var` is the op's scalar eps operand, read at run
/// time -- a model field such as the stdlib norms' `self.eps`. Source AD used
/// to bake 1e-5 for any eps it could not read at compile time, silently
/// replacing a field the program had set (external review 2026-10-06).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NormEps {
    Const(f64),
    /// A Scalar-typed var holding the eps at run time.
    Var(VarId),
}

/// Primitive operations in the computation graph.
#[derive(Debug, Clone, PartialEq)]
pub enum PrimalOp {
    // Elementwise unary
    Relu,
    Sigmoid,
    Tanh,
    Gelu,
    Silu,
    Exp,
    Log,
    Sqrt,
    Abs,
    Neg,
    Clamp {
        min: f64,
        max: f64,
    },
    // Elementwise binary
    Add,
    Sub,
    Mul,
    Div,
    // Linear algebra
    Matmul,
    Transpose {
        dim0: usize,
        dim1: usize,
    },
    // Reductions
    Sum {
        dim: Option<i64>,
    },
    Mean {
        dim: Option<i64>,
    },
    Softmax {
        dim: i64,
    },
    LogSoftmax {
        dim: i64,
    },
    // Shape ops
    Reshape {
        target_ndim: usize,
    },
    Broadcast,
    Concat {
        dim: i64,
    },
    Split {
        dim: i64,
        chunks: usize,
    },
    Slice {
        dim: i64,
        start: i64,
        end: i64,
        orig_dim_size: i64,
    },
    /// Zero-pad a sliced gradient back to the original shape along a dimension.
    PadZero {
        dim: i64,
        pad_before: i64,
        pad_after: i64,
    },
    // Indexing
    Gather {
        dim: i64,
    },
    ScatterAdd {
        dim: i64,
    },
    Embedding,
    // Normalization
    LayerNorm {
        eps: NormEps,
    },
    RMSNorm {
        eps: NormEps,
    },
    BatchNorm {
        eps: f64,
        training: bool,
    },
    // Pooling
    MaxPool2d {
        kernel: usize,
        stride: usize,
    },
    AvgPool2d {
        kernel: usize,
        stride: usize,
    },
    // Convolution
    Conv2d {
        stride: usize,
        padding: usize,
    },
    /// Transposed convolution (deconvolution) — used in Conv2d backward for input gradient.
    ConvTranspose2d {
        stride: usize,
        padding: usize,
    },
    /// Conv2d gradient (source AD). `kind` selects grad_input/grad_weight/grad_bias;
    /// inputs are `[grad_output, input, weight]`. Lowers to the matching
    /// `nsl_conv2d_{input,weight,bias}_backward` FFI, which wraps the same
    /// `conv2d_backward` the tape path uses.
    Conv2dBackward {
        kind: ConvGradKind,
        stride: usize,
        padding: usize,
    },
    /// Reify `grad_output` to the conv2d output shape `[N, C_out, H_out, W_out]`
    /// (broadcasting a scalar sum-loss gradient, or copying a same-count
    /// differently-laid-out one). Emitted once per `Conv2d` node so its 2-3
    /// sibling `Conv2dBackward` gradients (input/weight/bias) share a single
    /// materialized tensor instead of each reifying (and, for a scalar loss,
    /// allocating) their own copy. Inputs are `[grad_output, input, weight]`.
    /// Lowers to `nsl_materialize_conv_output_grad`.
    MaterializeConvOutputGrad {
        stride: usize,
        padding: usize,
    },
    /// Repeat (upsample) tensor elements by kernel factor — used in AvgPool backward.
    Repeat {
        kernel: usize,
    },
    // Loss functions
    CrossEntropyLoss,
    MSELoss,
    L1Loss,
    // Attention
    ScaledDotProductAttention {
        causal: bool,
    },
    /// Extract one component (0=dQ, 1=dK, 2=dV) from FlashAttention backward.
    FlashAttentionBackwardExtract {
        causal: bool,
        component: u8,
    },
    /// PCA Stage C: packed-sequence attention — causal WITHIN each document,
    /// fully blocked across documents (`softmax((QK^T)*scale + mask) @ V`,
    /// mask derived from segment ids).
    ///
    /// inputs: `[q, k, v, scale, segment_ids]`.
    ///
    /// CONTRACT: masking is causal-within-`segment_ids` on BOTH paths.
    /// The fused GPU lowering derives it from `segment_ids` + in-kernel
    /// causality; the decomposed fallback derives the dense additive
    /// `[b, 1, s, s]` mask (0 = attend / -1e9 = blocked) from the SAME
    /// `segment_ids` at the decline site via
    /// `nsl_packed_mask_from_segment_ids` (bit-identical to the mask the
    /// DataLoader used to ship) and applies it additively. The two agree
    /// exactly because `exp((s - 1e9) - lse)` underflows to +0.0.
    /// Arbitrary masks belong to `scaled_dot_product_attention_masked`
    /// (always decomposed, takes an explicit mask argument).
    ///
    /// `segment_ids` is a non-differentiable input: no adjoint is produced
    /// (Stage B's decomposed form produced — and discarded — a mask
    /// adjoint; this op never materialises one).
    ScaledDotProductAttentionPacked,
    /// PCA Stage C: extract one component (0=dQ, 1=dK, 2=dV) from the
    /// segment-masked FlashAttention backward (`_segmask` phase-2 kernels,
    /// 19-arg `nsl_flash_attention_backward` with the segment tensor).
    ///
    /// inputs: `[dout, q, k, v, fwd_out, segment_ids]`. Causality is
    /// implied (packed masks are causal-within-document by contract), so
    /// no `causal` field: the variant table is always built causal=true.
    FlashAttentionBackwardExtractPacked {
        component: u8,
    },
    /// Gap C (extended by Gap I.5 Option A): extract one component from the
    /// fused CSHA backward kernel.
    ///
    /// The CSHA fused backward produces **eight** output tensors — dq, dk,
    /// dv, dwq, dwk, dwv, dx, dx_norm — and the AD graph represents every
    /// op with a single `VarId` result.  To plumb eight results through the
    /// graph without restructuring `WengertOp`, we mirror the
    /// `FlashAttentionBackwardExtract` pattern: one dedicated extract op per
    /// component, all sharing a cache keyed by the first input (the "chain
    /// key" VarId chosen by the caller).
    ///
    /// Component mapping:
    ///   - 0 = dq      (gradient w.r.t. Q projection output)
    ///   - 1 = dk      (gradient w.r.t. K projection output)
    ///   - 2 = dv      (gradient w.r.t. V projection output)
    ///   - 3 = dwq     (gradient w.r.t. Wq weight)
    ///   - 4 = dwk     (gradient w.r.t. Wk weight)
    ///   - 5 = dwv     (gradient w.r.t. Wv weight)
    ///   - 6 = dx      (gradient w.r.t. the RAW layer input — post dRMSNorm)
    ///   - 7 = dx_norm (gradient w.r.t. the RMSNorm OUTPUT — pre dRMSNorm)
    ///
    /// Component 7 was added by the Gap I.5 Option-A fix so the AD-side
    /// `RmsNormGammaBackward` receives the correct semantic input
    /// (`dy_norm`) — previously the CSHA dispatcher claim path fed
    /// component 6 (dx_raw) which produced wrong dgamma values.
    ///
    /// Gap C lands the variant + the lowerer + the `Compiler`-level cache.
    /// Gap D constructs these ops inside the EmitFused arm of
    /// `AdjointGenerator::generate` and populates the cache via a real
    /// `nsl_flash_attention_csha_backward` FFI call.
    CshaFusedBackwardExtract {
        component: u8,
    },
    /// Gap D: fused CSHA backward kernel launch op.
    ///
    /// Represents a call to `nsl_flash_attention_csha_backward` — the
    /// 44-arg FFI that consumes the forward kernel's saved activations
    /// (q_proj / k_proj / v_proj / row_max / row_sum / x_raw, stashed
    /// per-layer on `Compiler.csha_forward_saves`) and the adjoint of
    /// the attention output (`do_ptr`), and writes seven gradient
    /// tensors: dq / dk / dv / dwq / dwk / dwv / dx.
    ///
    /// The op produces a single placeholder result VarId (a `Broadcast`
    /// over a constant zero from the lowerer's perspective) — the seven
    /// *real* outputs are side-channeled through
    /// `Compiler.csha_fused_bwd_cache`, keyed by the op's first input
    /// Cranelift Value.  Gap D's `EmitFused` arm pairs one
    /// `FusedCshaBackward` with seven `CshaFusedBackwardExtract` ops
    /// that share the same chain-key VarId as their first input, so
    /// they all look up the same cache entry.
    ///
    /// Inputs (variadic, but conventionally):
    ///   `[chain_key, do_adjoint, q_proj_result, k_proj_result,
    ///     v_proj_result, x_input, wq, wk, wv]`
    ///
    /// `chain_key` is any VarId chosen by the AD emitter that's both
    /// (a) distinct across layers in the same compile unit and (b)
    /// shared verbatim by the seven extracts that follow.  Typical
    /// choice: the chain's `matmul_op` result VarId.  The lowerer uses
    /// the lowered Cranelift Value of `chain_key` as the cache key.
    ///
    /// `layer` carries the layer name so the lowerer can look up the
    /// saved-activation pointer record on `Compiler.csha_forward_saves`.
    FusedCshaBackward {
        layer: String,
    },
    /// Paper §5.3 checkpointing-aware backward marker op (cycle-10 Task 2).
    ///
    /// Inserted by `WengertExtractor::with_checkpoint_policy` (Task 5) at
    /// the boundary between the forward prologue and the persisted
    /// attention residency: the marker tells the codegen-side dispatch
    /// at `synthesize_backward_with_tier` (Task 9) "this subgraph's
    /// values must be recomputed during backward, not loaded from HBM
    /// saves."
    ///
    /// The op itself is a structural no-op at lowering time — `wengert_lower`
    /// treats it as `Identity` over a zero-valued placeholder result so it
    /// participates in the use-def chain without emitting any work. The
    /// `subgraph_id` is consumed by the backward-kernel PTX emitter
    /// (`emit_prologue_recompute`, Task 8) to namespace the recomputed
    /// register state and keep it disjoint from the persisted side.
    ///
    /// v1 only inserts `SubgraphId(0)` (singleton prologue per Task 2 / T9).
    PrologueRecompute {
        subgraph_id: SubgraphId,
    },
    /// CCR (P1.a block-granular recompute): explicit early-free marker.
    ///
    /// `inputs = [victim]` — the lowering emits `nsl_tensor_free(victim)`
    /// (refcount decrement; views holding a reference keep the storage
    /// alive) and records the freed `VarId` on the lowering result so the
    /// end-of-backward bulk free excludes it. The op's own `result` is a
    /// zero placeholder that must never be consumed.
    ///
    /// Spliced ONLY by `ccr::apply_to_adjoint` after adjoint generation —
    /// it never appears in a primal list handed to `AdjointGenerator`, so
    /// no AD rule exists for it (by construction, not by accident: an
    /// adjoint of a free is meaningless).
    ///
    /// Placement invariant (validated at splice time): no op after a
    /// `FreeTensor` may reference its victim. The ghost-VarId skip guard
    /// in `wengert_lower` would otherwise turn such a bug into a silently
    /// missing gradient.
    FreeTensor,
    RoPE {
        dim: usize,
    },
    /// Inverse RoPE rotation (rotate by -θ) — used in backward pass.
    RoPEInverse {
        dim: usize,
    },
    /// WRGA B.3.2 Option 3 revised: fused GatedLoRA forward matmul.
    ///
    /// Single FFI call (`nsl_adapter_fused_gatedlora_matmul`) that computes
    ///   y[B, N] = x[B, K] @ W[K, N] + sigmoid(gate[N]) ⊙ (x @ A @ B) * scale
    /// in one CUDA kernel. Inputs (5): `[x, W, A, B, gate]`. `scale` is a
    /// compile-time constant from the adapter decorator; `kernel_handle`
    /// indexes the PTX kernel registry (-1 = CPU fallback).
    ///
    /// The forward is a recognized primal; the backward is emitted as
    /// unfused primitive ops (no fused backward kernel) per spec §2.
    FusedGatedLoraMatmul {
        scale: f32,
        kernel_handle: i64,
    },
    /// WRGA B.3 fused LoRA forward matmul.
    ///
    /// `y = x @ W + scale * (x @ A @ B)`. Inputs (4): `[x, W, A, B]`.
    /// Forward lowers to `nsl_adapter_fused_lora_matmul`.
    FusedLoraMatmul {
        scale: f32,
        kernel_handle: i64,
    },
    /// WRGA B.3 fused IA³ forward matmul.
    ///
    /// `y = (x @ W) * gamma` (gamma broadcasts over output dim).
    /// Inputs (3): `[x, W, gamma]`. Forward lowers to
    /// `nsl_adapter_fused_ia3_matmul`.
    FusedIa3Matmul {
        kernel_handle: i64,
    },
    /// CFTP §4.4 G3 (Sprint 4): fused linear + cross-entropy.
    ///
    /// Single PrimalOp that emits one call to either
    /// `nsl_fused_linear_ce_forward` (v1, vocab ≤ 8192) or
    /// `nsl_fused_linear_ce_forward_large` (Sprint 3, vocab > 8192)
    /// followed by a `sum / num_valid` scalar reduction.
    ///
    /// Inputs: `[x, W, bias, targets]` where
    ///   x:       `[B*S, H]` f32
    ///   W:       `[V, H]`   f32 (row-major)
    ///   bias:    `[V]`      f32
    ///   targets: `[B*S]`    i64 (with -100 = ignore_index)
    ///
    /// All shape parameters (`vocab_size`, `hidden_size`, `batch_size`,
    /// `seq_len`, `vocab_tile`) are compile-time constants required to
    /// synthesise the PTX kernel.  `is_large` is derived from
    /// `vocab_size > LARGE_VOCAB_THRESHOLD` at construction time.
    ///
    /// The result is the scalar mean loss tensor.  The forward kernel
    /// writes per-row losses + per-row LSE; the lowerer applies the
    /// final `sum(loss_out) / num_valid` reduction using the same
    /// formula as the composite `PrimalOp::CrossEntropyLoss` lowering.
    ///
    /// Backward is dispatched via `FusedLinearCeBackwardExtract` —
    /// see that variant's docs for the cache/extract pattern.
    FusedLinearCe {
        vocab_size: u32,
        hidden_size: u32,
        batch_size: u32,
        seq_len: u32,
        vocab_tile: u32,
        ignore_index: i64,
        is_large: bool,
        /// Sprint 2.5: false for a biasless LM head (`x @ W^T` with no
        /// `+ bias`). The bias input slot (inputs[2]) then carries `w_var`
        /// as a placeholder — it is never read by the lowering and never
        /// receives an adjoint (the AD rule skips component 2).
        has_bias: bool,
        /// Sprint 2.5: true when the matcher saw through a
        /// `[B,S,V] -> [B*S,V]` reshape between the head and the loss —
        /// x on the tape is then 3-D `[B,S,H]` and dx must be allocated
        /// with that shape so downstream shape-sensitive backward ops
        /// (rmsnorm dx, residual adds) see the rank they expect.
        x_rank3: bool,
    },
    /// CFTP §4.4 G3 (Sprint 4): fused linear + cross-entropy backward extract.
    ///
    /// Component mapping:
    ///   - 0 = dx     (gradient w.r.t. activations `x`)
    ///   - 1 = dW     (gradient w.r.t. weight `W`)
    ///   - 2 = dbias  (gradient w.r.t. `bias`)
    ///
    /// Inputs:
    ///   inputs[0] = output_bar (upstream scalar gradient seed)
    ///   inputs[1] = x          (forward activation)
    ///   inputs[2] = W          (forward weight)
    ///   inputs[3] = bias       (forward bias)
    ///   inputs[4] = targets    (forward targets, for num_valid recompute)
    ///   inputs[5] = fwd_result (the FusedLinearCe op's result VarId — used as cache key)
    ///
    /// The component=0 lowerer launches `nsl_fused_linear_ce_backward`
    /// and caches `[dx, dW, dbias]` in `compiler.fused_ce_bwd_cache`
    /// keyed by `fwd_result`.  Components 1 and 2 look up the same
    /// cache entry; the last component (2) evicts.
    FusedLinearCeBackwardExtract {
        component: u8,
        /// Shape parameters baked at op-construction time so the
        /// lowerer can re-synthesise the backward PTX without
        /// re-querying the decorator config.
        vocab_size: u32,
        hidden_size: u32,
        batch_size: u32,
        seq_len: u32,
        vocab_tile: u32,
        ignore_index: i64,
        /// See `FusedLinearCe::has_bias`. When false, component 2 is never
        /// emitted and the backward cache evicts on component 1.
        has_bias: bool,
        /// See `FusedLinearCe::x_rank3` — dx allocates `[B, S, H]`.
        x_rank3: bool,
    },
    /// CPKD: fused KL-CE distillation loss.
    ///
    /// Inputs (7): `[x_s, W_s, bias_s, x_t, W_t, bias_t, targets]` —
    /// student hidden/LM-head/bias, teacher hidden/LM-head/bias (frozen
    /// Input leaves under a distill block), and integer targets. Result =
    /// scalar mean loss (masked over `ignore_index`, same convention as
    /// `FusedLinearCe`).
    ///
    /// `alpha`/`temperature` are compile-time constants baked into the op
    /// (the source call site must pass numeric literals in v1; the
    /// extractor cross-checks them against the distill block's `loss:`
    /// section and refuses on divergence).
    ///
    /// Backward dispatches via `FusedKlCeBackwardExtract`; ONLY the three
    /// student inputs receive adjoints — the teacher inputs get none by
    /// rule construction (composition-paper invariant I-11: teacher
    /// backward structurally absent).
    FusedKlCe {
        vocab_size: u32,
        student_hidden: u32,
        teacher_hidden: u32,
        batch_size: u32,
        seq_len: u32,
        vocab_tile: u32,
        ignore_index: i64,
        /// f64 bits of alpha (PrimalOp must be Eq-able/hashable in some
        /// contexts; storing bits keeps the enum free of raw f64).
        alpha_bits: u64,
        /// f64 bits of temperature.
        temperature_bits: u64,
    },
    /// CPKD: fused KL-CE backward extract.
    ///
    /// Component mapping (STUDENT gradients only — I-11):
    ///   - 0 = dx_s    (gradient w.r.t. student hidden)
    ///   - 1 = dW_s    (gradient w.r.t. student LM head)
    ///   - 2 = dbias_s (gradient w.r.t. student bias)
    ///
    /// Inputs:
    ///   inputs[0]    = output_bar (upstream scalar gradient seed)
    ///   inputs[1..7] = x_s, W_s, bias_s, x_t, W_t, bias_t
    ///   inputs[7]    = targets
    ///   inputs[8]    = fwd_result (the FusedKlCe op's result VarId — cache key)
    ///
    /// The first-lowered component launches `nsl_fused_kl_ce_backward`
    /// (which fills all three grads) and caches `[dx_s, dW_s, dbias_s]`
    /// in `compiler.fused_kl_ce_bwd_cache` keyed by `fwd_result`; the
    /// remaining components read the cache; the last one evicts.
    FusedKlCeBackwardExtract {
        component: u8,
        vocab_size: u32,
        student_hidden: u32,
        teacher_hidden: u32,
        batch_size: u32,
        seq_len: u32,
        vocab_tile: u32,
        ignore_index: i64,
        alpha_bits: u64,
        temperature_bits: u64,
    },
    // Regularization — two-op split so the RNG mask is a first-class SSA
    // value the adjoint can consume (DropoutBackward(dy, mask, 1/(1-p))):
    //
    //   DropoutMask { p }  result = MASK,  inputs = [x]
    //       lowers `nsl_tensor_dropout_fwd_mask` (NslList [out, mask]) —
    //       ONE runtime call computes both; the output is cached in
    //       `Compiler::dropout_fwd_out` keyed by the mask's Cranelift Value.
    //   Dropout { p }      result = OUT,   inputs = [x, mask_var]
    //       pops the cached output; no runtime work of its own.
    //
    // The split keeps SSA order (the apply op references the mask var
    // defined one op earlier) and makes the mask forward-live (the apply
    // reads it) AND adjoint-live (the backward multiplies by it), so CSLA
    // window buffering and lifetime handling treat it like any saved
    // activation. Both ops are force-saved by CCR: the RNG draw must never
    // be replayed, and the apply's cached-output pop cannot re-run.
    Dropout {
        p: f64,
    },
    DropoutMask {
        p: f64,
    },
    // Quantization-Aware Training (QAT / STE)
    /// Differentiable fake-quantization (`nsl_tensor_fake_quant`).
    /// `mode`: 0=Int8, 1=Int4, 2=Ternary158 (BitNet b1.58), 3=Fp8E4m3, 4=Fp4E2m1.
    FakeQuant {
        mode: i64,
        group_size: i64,
        clip_grad: bool,
    },
    /// Straight-Through Estimator (STE) backward for [`PrimalOp::FakeQuant`]
    /// (`nsl_tensor_fake_quant_backward(dy, x, mode, group_size, clip_grad)`).
    FakeQuantBackward {
        mode: i64,
        group_size: i64,
        clip_grad: bool,
    },
    // Control flow
    /// Conditional select: result = inputs[0] (cond) ? inputs[1] (true_val) : inputs[2] (false_val)
    Select,
    /// Boolean comparison (non-differentiable). Used to save branch conditions.
    /// inputs = [lhs, rhs], stores the comparison kind.
    Condition(CompareKind),
    // Markers
    Input(String),
    Param(String),
    Constant(f64),
    /// Non-differentiable passthrough: compiled via the regular codegen path.
    /// The string identifies the operation for the lowering to dispatch.
    /// Zero gradient — these are shape/metadata ops that don't affect gradients.
    Passthrough(String),
}

/// Comparison operators for branch conditions.
#[derive(Debug, Clone, PartialEq)]
pub enum CompareKind {
    Gt,
    Lt,
    GtEq,
    LtEq,
    Eq,
    NotEq,
    /// Not `LtEq`: greater, or either side a NaN. ReLU's backward passes a
    /// NaN input its gradient with this.
    NotLtEq,
}

/// Linearized forward computation graph.
///
/// # Reference discipline (item 2: tape-mediated ordering)
///
/// Three kinds of reference into this list coexist, with different
/// staleness rules, and passes MUST know which they hold:
///
/// * **`VarId`** — stable. No pass renumbers VarIds; safe to hold across
///   any mutation.
/// * **`OpId`** — stable across DELETION (the in-place mutators delete
///   without renumbering, precisely so id-space references survive), and
///   unique as long as fresh ids are minted ABOVE the maximum
///   ([`WengertTape::fresh_op_id`] — minting from `ops.len()` after a
///   deletion collides with surviving ids, which is how a claim table can
///   silently route an appended op through a fused backward).
/// * **Positional index** — valid only at capture time. Extraction pushes
///   ops with `id == index`, and every in-place deletion breaks that
///   equality for the tail, so a positional reference may only be consumed
///   against the same list state it was captured from. A position that must
///   OUTLIVE the scan must be converted to the op's `id` at the boundary
///   (`csha_apply` converts its boundary-chain positions exactly there).
///
/// The passes that mutate a tape and the reference kinds each pass's plan
/// captures are DECLARED per pass in `pass_registry.rs` (`tape:` field) and
/// drift-checked; every in-place structural mutator re-asserts id
/// uniqueness at its commit point — see [`WengertTape::assert_unique_op_ids`].
///
/// ## Ids carry their tape: the primal and adjoint halves are DISJOINT
///
/// The primal and the adjoint are separate `WengertTape` instances, and
/// their ids no longer overlap: primal ids number from 0, adjoint ids from
/// [`ADJOINT_ID_BASE`] (see that constant for why). The adjoint rewriters
/// still renumber their list positionally after every splice — through
/// [`renumber_adjoint_ops`], which keeps the base — so adjoint ids remain
/// `base + index` and nothing that relied on adjoint ids being positional
/// changed.
///
/// This is what makes a table keyed by PRIMAL ids safe to consult while
/// lowering walks BOTH lists (the CSHA claim tables, via
/// `compile_wengert_ops`): a claim key is a primal id by construction, so
/// it cannot match an adjoint op — including a CCR recompute clone of an
/// unclaimed SDPA, which is the case that used to be able to route an
/// adjoint op through another layer's fused backward. Before the split,
/// the only thing preventing that was a `clear_csha_backward_claims()`
/// call placed between the two lowerings; the split replaces that timing
/// argument with a structural one. Enforced by
/// [`WengertTape::assert_ids_in_space`] at the mutators' commit points and
/// by `tests/adjoint_id_space_gate.rs`.
/// Read-only borrowed view of one op in [`WengertTape`].
#[derive(Debug, Clone, Copy)]
pub struct WengertOpRef<'a> {
    pub idx: usize,
    pub id: OpId,
    pub result: VarId,
    pub op: &'a PrimalOp,
    pub inputs: &'a [VarId],
    pub saved_for_backward: bool,
    pub checkpointed: bool,
}

/// Maximum dense `VarId` stored in flat `Vec` lookup tables (`var_op`,
/// `var_types`, `var_names`). Sentinel / sparse IDs at or above this limit
/// (such as `u32::MAX - 1 - i` used for dummy `FreeTensor` markers in CCR)
/// spill into compact sparse maps so they never trigger multi-GiB `Vec::resize`
/// allocations.
pub const DENSE_VAR_LIMIT: usize = 1 << 20;

/// Dense-plus-sparse lookup table mapping `VarId` -> `WengertType`.
/// Any `VarId >= DENSE_VAR_LIMIT` (e.g. CCR synthetic `FreeTensor` sentinels
/// descending from `u32::MAX - 1`) spills to a compact `HashMap` so it never
/// triggers multi-GiB `Vec::resize` allocations.
#[derive(Debug, Clone, Default)]
pub struct VarTypeTable {
    dense: Vec<Option<WengertType>>,
    sparse: std::collections::HashMap<VarId, WengertType>,
}

impl VarTypeTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            dense: Vec::with_capacity(cap),
            sparse: std::collections::HashMap::new(),
        }
    }

    #[inline]
    pub fn get(&self, var: VarId) -> Option<WengertType> {
        let v = var as usize;
        if v < DENSE_VAR_LIMIT {
            self.dense.get(v).and_then(|t| *t)
        } else {
            self.sparse.get(&var).copied()
        }
    }

    #[inline]
    pub fn set(&mut self, var: VarId, ty: WengertType) {
        let v = var as usize;
        if v >= DENSE_VAR_LIMIT {
            self.sparse.insert(var, ty);
            return;
        }
        if v >= self.dense.len() {
            self.dense.resize(v + 1, None);
        }
        self.dense[v] = Some(ty);
    }

    pub fn retain_vars(&mut self, mut keep: impl FnMut(VarId) -> bool) {
        for (v, slot) in self.dense.iter_mut().enumerate() {
            if slot.is_some() && !keep(v as VarId) {
                *slot = None;
            }
        }
        self.sparse.retain(|&vid, _| keep(vid));
    }

    pub fn clear(&mut self) {
        self.dense.clear();
        self.sparse.clear();
    }

    pub fn iter(&self) -> impl Iterator<Item = (VarId, WengertType)> + '_ {
        self.dense
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.map(|ty| (i as VarId, ty)))
            .chain(self.sparse.iter().map(|(&k, &v)| (k, v)))
    }
}

/// Flat Structure-of-Arrays (SoA) Wengert computation tape for source-to-source AD.
#[derive(Debug, Clone, Default)]
pub struct WengertTape {
    pub ids: Vec<OpId>,
    pub ops: Vec<PrimalOp>,
    pub results: Vec<VarId>,
    pub input_ranges: Vec<(u32, u32)>,
    pub saved_for_backward: Vec<bool>,
    pub checkpointed: Vec<bool>,
    pub inputs_pool: Vec<VarId>,
    pub output: VarId,
    pub var_names: Vec<Option<String>>,
    /// Cranelift-level type per VarId (Tensor / Scalar / Integer / List).
    pub var_types: VarTypeTable,
    /// Dense O(1) lookup from VarId to producing op index in `ops`.
    pub var_op: Vec<Option<u32>>,
    sparse_var_names: std::collections::HashMap<VarId, String>,
    sparse_var_op: std::collections::HashMap<VarId, u32>,
}

impl WengertTape {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(ops_cap: usize) -> Self {
        Self {
            ids: Vec::with_capacity(ops_cap),
            ops: Vec::with_capacity(ops_cap),
            results: Vec::with_capacity(ops_cap),
            input_ranges: Vec::with_capacity(ops_cap),
            saved_for_backward: Vec::with_capacity(ops_cap),
            checkpointed: Vec::with_capacity(ops_cap),
            inputs_pool: Vec::with_capacity(ops_cap * 2),
            output: 0,
            var_names: Vec::with_capacity(ops_cap),
            var_types: VarTypeTable::with_capacity(ops_cap),
            var_op: Vec::with_capacity(ops_cap),
            sparse_var_names: std::collections::HashMap::new(),
            sparse_var_op: std::collections::HashMap::new(),
        }
    }

    pub fn from_ops(ops: Vec<WengertOp>, output: VarId) -> Self {
        let mut tape = Self::with_capacity(ops.len());
        tape.output = output;
        for op in ops {
            tape.push_op(op);
        }
        tape
    }

    pub fn push(
        &mut self,
        id: OpId,
        result: VarId,
        op: PrimalOp,
        inputs: &[VarId],
        saved_for_backward: bool,
        checkpointed: bool,
    ) -> usize {
        let idx = self.ops.len();
        let start = self.inputs_pool.len() as u32;
        self.inputs_pool.extend_from_slice(inputs);
        let len = inputs.len() as u32;
        self.ids.push(id);
        self.ops.push(op);
        self.results.push(result);
        self.input_ranges.push((start, len));
        self.saved_for_backward.push(saved_for_backward);
        self.checkpointed.push(checkpointed);
        self.set_var_op(result, Some(idx as u32));
        idx
    }

    pub fn push_op(&mut self, op: WengertOp) -> usize {
        self.push(
            op.id,
            op.result,
            op.op,
            &op.inputs,
            op.saved_for_backward,
            op.checkpointed,
        )
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    #[inline]
    pub fn inputs(&self, idx: usize) -> &[VarId] {
        let (start, len) = self.input_ranges[idx];
        let s = start as usize;
        &self.inputs_pool[s..s + len as usize]
    }

    #[inline]
    pub fn inputs_mut(&mut self, idx: usize) -> &mut [VarId] {
        let (start, len) = self.input_ranges[idx];
        let s = start as usize;
        &mut self.inputs_pool[s..s + len as usize]
    }

    pub fn set_inputs(&mut self, idx: usize, inputs: &[VarId]) {
        let (_, old_len) = self.input_ranges[idx];
        if inputs.len() <= old_len as usize {
            let start = self.input_ranges[idx].0 as usize;
            self.inputs_pool[start..start + inputs.len()].copy_from_slice(inputs);
            self.input_ranges[idx].1 = inputs.len() as u32;
        } else {
            let start = self.inputs_pool.len() as u32;
            self.inputs_pool.extend_from_slice(inputs);
            self.input_ranges[idx] = (start, inputs.len() as u32);
        }
    }

    pub fn push_input(&mut self, idx: usize, var: VarId) {
        let (start, len) = self.input_ranges[idx];
        let s = start as usize;
        let l = len as usize;
        let mut new_inputs = Vec::with_capacity(l + 1);
        new_inputs.extend_from_slice(&self.inputs_pool[s..s + l]);
        new_inputs.push(var);
        self.set_inputs(idx, &new_inputs);
    }

    #[inline]
    pub fn op_view(&self, idx: usize) -> WengertOpRef<'_> {
        WengertOpRef {
            idx,
            id: self.ids[idx],
            result: self.results[idx],
            op: &self.ops[idx],
            inputs: self.inputs(idx),
            saved_for_backward: self.saved_for_backward[idx],
            checkpointed: self.checkpointed[idx],
        }
    }

    #[inline]
    pub fn get_op(&self, idx: usize) -> Option<WengertOpRef<'_>> {
        if idx < self.ops.len() {
            Some(self.op_view(idx))
        } else {
            None
        }
    }

    pub fn to_wengert_op(&self, idx: usize) -> WengertOp {
        WengertOp {
            id: self.ids[idx],
            result: self.results[idx],
            op: self.ops[idx].clone(),
            inputs: self.inputs(idx).to_vec(),
            saved_for_backward: self.saved_for_backward[idx],
            checkpointed: self.checkpointed[idx],
        }
    }

    pub fn to_ops(&self) -> Vec<WengertOp> {
        (0..self.ops.len()).map(|i| self.to_wengert_op(i)).collect()
    }

    pub fn slice(&self, range: std::ops::Range<usize>) -> Self {
        let mut out = Self::from_ops(
            range.map(|i| self.to_wengert_op(i)).collect(),
            self.output,
        );
        out.var_names = self.var_names.clone();
        out.var_types = self.var_types.clone();
        out.sparse_var_names = self.sparse_var_names.clone();
        out
    }

    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = WengertOpRef<'_>> + DoubleEndedIterator + '_ {
        (0..self.ops.len()).map(move |i| self.op_view(i))
    }

    #[inline]
    fn set_var_op(&mut self, var: VarId, idx: Option<u32>) {
        let v = var as usize;
        if v >= DENSE_VAR_LIMIT {
            match idx {
                Some(i) => {
                    self.sparse_var_op.insert(var, i);
                }
                None => {
                    self.sparse_var_op.remove(&var);
                }
            }
            return;
        }
        if v >= self.var_op.len() {
            if idx.is_none() {
                return;
            }
            self.var_op.resize(v + 1, None);
        }
        self.var_op[v] = idx;
    }

    pub fn rebuild_var_op(&mut self) {
        self.var_op.fill(None);
        self.sparse_var_op.clear();
        let max_dense = self
            .results
            .iter()
            .copied()
            .filter(|&v| (v as usize) < DENSE_VAR_LIMIT)
            .max();
        if let Some(m) = max_dense {
            let m = m as usize;
            if self.var_op.len() <= m {
                self.var_op.resize(m + 1, None);
            }
        }
        for (i, &res) in self.results.iter().enumerate() {
            if (res as usize) < DENSE_VAR_LIMIT {
                if self.var_op[res as usize].is_none() {
                    self.var_op[res as usize] = Some(i as u32);
                }
            } else {
                self.sparse_var_op.entry(res).or_insert(i as u32);
            }
        }
    }

    #[inline]
    pub fn find_producer_idx(&self, var: VarId) -> Option<usize> {
        let v = var as usize;
        if v < DENSE_VAR_LIMIT {
            self.var_op.get(v).and_then(|o| *o).map(|i| i as usize)
        } else {
            self.sparse_var_op.get(&var).copied().map(|i| i as usize)
        }
    }

    #[inline]
    pub fn find_producer(&self, var: VarId) -> Option<WengertOpRef<'_>> {
        self.find_producer_idx(var).map(|i| self.op_view(i))
    }

    #[inline]
    pub fn defines(&self, var: VarId) -> bool {
        self.find_producer_idx(var).is_some()
    }

    #[inline]
    pub fn is_checkpointed(&self, var: VarId) -> bool {
        self.find_producer_idx(var)
            .map(|i| self.checkpointed[i])
            .unwrap_or(false)
    }

    #[inline]
    pub fn var_type(&self, var: VarId) -> Option<WengertType> {
        self.var_types.get(var)
    }

    #[inline]
    pub fn set_var_type(&mut self, var: VarId, ty: WengertType) {
        self.var_types.set(var, ty);
    }

    pub fn retain_var_metadata(&mut self, mut keep: impl FnMut(VarId) -> bool) {
        for (v, slot) in self.var_names.iter_mut().enumerate() {
            if slot.is_some() && !keep(v as VarId) {
                *slot = None;
            }
        }
        self.sparse_var_names.retain(|&vid, _| keep(vid));
        self.var_types.retain_vars(keep);
    }

    #[inline]
    pub fn var_name(&self, var: VarId) -> Option<&str> {
        let v = var as usize;
        if v < DENSE_VAR_LIMIT {
            self.var_names.get(v).and_then(|n| n.as_deref())
        } else {
            self.sparse_var_names.get(&var).map(String::as_str)
        }
    }

    #[inline]
    pub fn set_var_name(&mut self, var: VarId, name: String) {
        let v = var as usize;
        if v >= DENSE_VAR_LIMIT {
            self.sparse_var_names.insert(var, name);
            return;
        }
        if v >= self.var_names.len() {
            self.var_names.resize(v + 1, None);
        }
        self.var_names[v] = Some(name);
    }

    #[inline]
    pub fn set_var_name_if_absent(&mut self, var: VarId, name: String) {
        if self.var_name(var).is_none() {
            self.set_var_name(var, name);
        }
    }

    pub fn iter_var_names(&self) -> impl Iterator<Item = (VarId, &str)> + '_ {
        self.var_names
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.as_deref().map(|s| (i as VarId, s)))
            .chain(
                self.sparse_var_names
                    .iter()
                    .map(|(&v, s)| (v, s.as_str())),
            )
    }

    pub fn fresh_op_id(&self) -> OpId {
        self.ids.iter().copied().max().map_or(0, |m| m + 1)
    }

    pub fn assert_unique_op_ids(&self, context: &str) {
        let mut seen = std::collections::HashSet::with_capacity(self.ops.len());
        for &id in &self.ids {
            assert!(
                seen.insert(id),
                "duplicate Wengert OpId {id} after {context} — id-space \
                 references (CSHA claims, CCR's exemption set) are unsound \
                 the moment two ops share an id",
            );
        }
    }

    pub fn assert_ids_in_space(&self, space: IdSpace, context: &str) {
        assert_op_ids_in_space(&self.ids, space, context);
    }

    pub fn renumber_adjoint(&mut self) {
        renumber_adjoint_ids(&mut self.ids);
    }

    pub fn retain(&mut self, mut keep: impl FnMut(usize) -> bool) {
        let n = self.ops.len();
        let mut new_ids = Vec::with_capacity(n);
        let mut new_ops = Vec::with_capacity(n);
        let mut new_results = Vec::with_capacity(n);
        let mut new_ranges = Vec::with_capacity(n);
        let mut new_saved = Vec::with_capacity(n);
        let mut new_cp = Vec::with_capacity(n);
        let mut new_pool = Vec::with_capacity(self.inputs_pool.len());

        let old_ops = std::mem::take(&mut self.ops);
        for (i, op) in old_ops.into_iter().enumerate() {
            if keep(i) {
                let (s, l) = self.input_ranges[i];
                let start = new_pool.len() as u32;
                new_pool.extend_from_slice(&self.inputs_pool[s as usize..(s + l) as usize]);
                new_ids.push(self.ids[i]);
                new_ops.push(op);
                new_results.push(self.results[i]);
                new_ranges.push((start, l));
                new_saved.push(self.saved_for_backward[i]);
                new_cp.push(self.checkpointed[i]);
            }
        }
        self.ids = new_ids;
        self.ops = new_ops;
        self.results = new_results;
        self.input_ranges = new_ranges;
        self.saved_for_backward = new_saved;
        self.checkpointed = new_cp;
        self.inputs_pool = new_pool;
        self.rebuild_var_op();
    }

    pub fn insert(&mut self, idx: usize, op: WengertOp) {
        let start = self.inputs_pool.len() as u32;
        let len = op.inputs.len() as u32;
        self.inputs_pool.extend_from_slice(&op.inputs);
        self.ids.insert(idx, op.id);
        self.ops.insert(idx, op.op);
        self.results.insert(idx, op.result);
        self.input_ranges.insert(idx, (start, len));
        self.saved_for_backward.insert(idx, op.saved_for_backward);
        self.checkpointed.insert(idx, op.checkpointed);
        self.rebuild_var_op();
    }

    pub fn remove(&mut self, idx: usize) -> WengertOp {
        let op = self.to_wengert_op(idx);
        self.ids.remove(idx);
        self.ops.remove(idx);
        self.results.remove(idx);
        self.input_ranges.remove(idx);
        self.saved_for_backward.remove(idx);
        self.checkpointed.remove(idx);
        self.rebuild_var_op();
        op
    }

    pub fn splice_ops(
        &mut self,
        start: usize,
        delete_len: usize,
        new_ops: impl IntoIterator<Item = WengertOp>,
    ) {
        let mut ins_ids = Vec::new();
        let mut ins_ops = Vec::new();
        let mut ins_res = Vec::new();
        let mut ins_ranges = Vec::new();
        let mut ins_saved = Vec::new();
        let mut ins_cp = Vec::new();
        for op in new_ops {
            let s = self.inputs_pool.len() as u32;
            let l = op.inputs.len() as u32;
            self.inputs_pool.extend_from_slice(&op.inputs);
            ins_ids.push(op.id);
            ins_ops.push(op.op);
            ins_res.push(op.result);
            ins_ranges.push((s, l));
            ins_saved.push(op.saved_for_backward);
            ins_cp.push(op.checkpointed);
        }
        let end = start + delete_len;
        self.ids.splice(start..end, ins_ids);
        self.ops.splice(start..end, ins_ops);
        self.results.splice(start..end, ins_res);
        self.input_ranges.splice(start..end, ins_ranges);
        self.saved_for_backward.splice(start..end, ins_saved);
        self.checkpointed.splice(start..end, ins_cp);
        self.rebuild_var_op();
    }

    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.ops.len() {
            self.ids.truncate(new_len);
            self.ops.truncate(new_len);
            self.results.truncate(new_len);
            self.input_ranges.truncate(new_len);
            self.saved_for_backward.truncate(new_len);
            self.checkpointed.truncate(new_len);
            self.rebuild_var_op();
        }
    }

    pub fn pop(&mut self) -> Option<WengertOp> {
        if self.ops.is_empty() {
            return None;
        }
        let idx = self.ops.len() - 1;
        Some(self.remove(idx))
    }

    pub fn replace_ops(&mut self, ops: Vec<WengertOp>) {
        let output = self.output;
        let var_names = std::mem::take(&mut self.var_names);
        let var_types = std::mem::take(&mut self.var_types);
        let sparse_var_names = std::mem::take(&mut self.sparse_var_names);
        *self = Self::from_ops(ops, output);
        self.var_names = var_names;
        self.var_types = var_types;
        self.sparse_var_names = sparse_var_names;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_sentinel_var_ids_do_not_oom() {
        let mut tape = WengertTape::from_ops(
            vec![
                make_op(0, 0, PrimalOp::Input("x".into()), vec![]),
                make_op(1, u32::MAX - 1, PrimalOp::FreeTensor, vec![0]),
            ],
            0,
        );
        tape.set_var_type(u32::MAX - 1, WengertType::Tensor);
        tape.set_var_name(u32::MAX - 1, "sentinel".to_string());
        assert!(tape.var_op.len() < 16);
        assert_eq!(tape.find_producer_idx(u32::MAX - 1), Some(1));
        assert_eq!(tape.var_type(u32::MAX - 1), Some(WengertType::Tensor));
        assert_eq!(tape.var_name(u32::MAX - 1), Some("sentinel"));
    }

    fn make_op(id: OpId, result: VarId, op: PrimalOp, inputs: Vec<VarId>) -> WengertOp {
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
    fn view_producing_op_covers_struct_and_passthrough_view_methods() {
        // Struct-variant AD ops.
        assert!(is_view_producing_op(&PrimalOp::Transpose {
            dim0: 0,
            dim1: 1
        }));
        assert!(is_view_producing_op(&PrimalOp::Reshape { target_ndim: 2 }));

        // User-facing `.method()` calls compile to Passthrough, not the
        // struct variants above (source_ad.rs) — CSLA weight-streaming's
        // view_of chain (stmt.rs) relies on this to keep a streamed param
        // resident whenever one of these still-live views aliases it.
        for name in ["reshape", "contiguous", "expand", "squeeze", "unsqueeze"] {
            assert!(
                is_view_producing_op(&PrimalOp::Passthrough(name.into())),
                "{name} must be treated as view-producing"
            );
        }

        // Non-aliasing passthroughs and ordinary ops must NOT be treated
        // as views (over-inclusion would just pin params resident
        // needlessly, but these are useful negative cases regardless).
        for name in ["item", "shape", "ndim", "int", "float"] {
            assert!(!is_view_producing_op(&PrimalOp::Passthrough(name.into())));
        }
        assert!(!is_view_producing_op(&PrimalOp::Relu));
        assert!(!is_view_producing_op(&PrimalOp::Matmul));
    }

    #[test]
    fn test_wengert_list_defines() {
        let list = WengertTape::from_ops(
            vec![
                make_op(0, 0, PrimalOp::Input("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Relu, vec![0]),
            ],
            1,
        );
        assert!(list.defines(0));
        assert!(list.defines(1));
        assert!(!list.defines(99));
    }

    #[test]
    fn test_find_producer() {
        let list = WengertTape::from_ops(
            vec![
                make_op(0, 0, PrimalOp::Input("x".into()), vec![]),
                make_op(1, 1, PrimalOp::Relu, vec![0]),
            ],
            1,
        );
        assert_eq!(list.find_producer(1).unwrap().op, &PrimalOp::Relu);
        assert!(list.find_producer(99).is_none());
    }

    #[test]
    fn test_checkpoint_detection() {
        let list = WengertTape::from_ops(
            vec![
                make_op(0, 0, PrimalOp::Input("x".into()), vec![]),
                WengertOp {
                    id: 1,
                    result: 1,
                    op: PrimalOp::Relu,
                    inputs: vec![0],
                    saved_for_backward: true,
                    checkpointed: true,
                },
            ],
            1,
        );
        assert!(!list.is_checkpointed(0));
        assert!(list.is_checkpointed(1));
    }

    /// Gap C (extended by Gap I.5 Option A): `CshaFusedBackwardExtract`
    /// is now an **eight**-slot extract primitive
    /// (dq/dk/dv/dwq/dwk/dwv/dx/dx_norm).  Each component value MUST be
    /// distinct and in the documented 0..=7 range so the lowerer's
    /// cache-lookup (`compiler.csha_fused_bwd_cache[key][component]`)
    /// selects the right output tensor. Component 7 (dx_norm) is the
    /// Gap I.5 addition for correct dgamma semantics.
    #[test]
    fn test_csha_fused_backward_extract_components_are_distinct() {
        let components: Vec<PrimalOp> = (0u8..=7)
            .map(|c| PrimalOp::CshaFusedBackwardExtract { component: c })
            .collect();
        assert_eq!(components.len(), 8, "CSHA fused backward has 8 outputs (7+dx_norm)");
        // All seven variants are PartialEq-distinct.
        for (i, a) in components.iter().enumerate() {
            for (j, b) in components.iter().enumerate() {
                if i == j {
                    assert_eq!(a, b, "same component must equal itself");
                } else {
                    assert_ne!(
                        a, b,
                        "components {i} and {j} must be distinct PrimalOp values"
                    );
                }
            }
        }
        // Produces the Tensor type (every output is a tensor).
        for op in &components {
            assert_eq!(type_for_op(op), WengertType::Tensor);
        }
    }

    /// Gap C (amended by Gap I.2+M, extended by Gap I.5 Option A): eight
    /// distinct `CshaFusedBackwardExtract` ops, each declaring two inputs —
    /// `[launch_result, chain_key]`. All eight share the same second-input
    /// VarId (the cache key) so they look up the same cache entry, and all
    /// eight list the launch op's result VarId as their first input so the
    /// dead-gradient elimination worklist reaches the launch via any live
    /// extract.
    #[test]
    fn test_csha_fused_backward_extract_seven_distinct_results() {
        let chain_key_var: VarId = 42;
        let launch_result_var: VarId = 99;
        let mut ops = vec![
            WengertOp {
                id: 0,
                result: chain_key_var,
                op: PrimalOp::Input("chain_key".into()),
                inputs: vec![],
                saved_for_backward: false,
                checkpointed: false,
            },
            WengertOp {
                id: 1,
                result: launch_result_var,
                op: PrimalOp::FusedCshaBackward {
                    layer: "blocks.0".into(),
                },
                inputs: vec![chain_key_var],
                saved_for_backward: false,
                checkpointed: false,
            },
        ];
        for c in 0u8..=7 {
            ops.push(WengertOp {
                id: (c as u32) + 2,
                result: 100 + c as VarId,
                op: PrimalOp::CshaFusedBackwardExtract { component: c },
                inputs: vec![launch_result_var, chain_key_var],
                saved_for_backward: false,
                checkpointed: false,
            });
        }
        let list = WengertTape::from_ops(ops, 107);
        // All eight extract ops are distinct VarIds.
        let mut seen = std::collections::HashSet::new();
        for c in 0u8..=7 {
            let vid = 100 + c as VarId;
            assert!(list.defines(vid), "extract {c} should define VarId {vid}");
            assert!(seen.insert(vid), "extract VarIds must be distinct");
            let producer = list.find_producer(vid).unwrap();
            assert_eq!(
                producer.op,
                &PrimalOp::CshaFusedBackwardExtract { component: c }
            );
            assert_eq!(
                producer.inputs,
                &[launch_result_var, chain_key_var],
                "all extracts share [launch_result, chain_key]"
            );
        }
        assert_eq!(seen.len(), 8);
    }

    #[test]
    fn test_len_and_empty() {
        let list = WengertTape::from_ops(
            vec![make_op(0, 0, PrimalOp::Constant(1.0), vec![])],
            0,
        );
        assert_eq!(list.len(), 1);
    }

    // Cycle-10 Task 2: verify SubgraphId(0) round-trips through
    // PrimalOp::PrologueRecompute construction. v1 is singleton.
    #[test]
    fn prologue_recompute_singleton_subgraph_id_round_trips() {
        let id = SubgraphId(0);
        let op = PrimalOp::PrologueRecompute { subgraph_id: id };
        match &op {
            PrimalOp::PrologueRecompute { subgraph_id } => {
                assert_eq!(*subgraph_id, SubgraphId(0));
                assert_eq!(subgraph_id.0, 0);
            }
            _ => panic!("expected PrologueRecompute"),
        }
        // type_for_op treats the marker as Tensor (downstream lowerer
        // emits a null placeholder result).
        assert_eq!(type_for_op(&op), WengertType::Tensor);
    }
}
