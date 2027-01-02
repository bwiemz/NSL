use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{BlockArg, InstBuilder, StackSlotData, StackSlotKind};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use nsl_ast::arena::AstArena;
use nsl_ast::expr::ExprKind;
use nsl_ast::ExprId;
use nsl_ast::operator::AssignOp;
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::StmtId;
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::{FieldKind, FuncState};
use crate::error::CodegenError;

use crate::tuple_ownership::unparen;
use crate::types::{is_block_filled, nsl_type_to_cl};
use cranelift_codegen::ir::Value;

// P0.1 per-surface VRAM accounting: the wire values of
// `nsl_gpu_set_alloc_surface` / `nsl_gpu_get_alloc_surface`. Declared once in
// `nsl_abi::wire::surface` (roadmap A3), which is also where the runtime's
// `SurfaceTag` (#[repr(u8)]) takes its discriminants — so the two cannot
// drift. Widened to i64 here because they are emitted as `iconst I64`.
// Each train-block bracket sets a surface for its allocation region and
// restores the caller's surface afterwards (get/set — nesting-safe).
pub(crate) const SURFACE_WEIGHTS: i64 = nsl_abi::wire::surface::SURFACE_WEIGHTS as i64;
pub(crate) const SURFACE_OPTIM_M: i64 = nsl_abi::wire::surface::SURFACE_OPTIM_M as i64;
pub(crate) const SURFACE_OPTIM_V: i64 = nsl_abi::wire::surface::SURFACE_OPTIM_V as i64;
pub(crate) const SURFACE_M_PARTIAL: i64 = nsl_abi::wire::surface::SURFACE_M_PARTIAL as i64;
pub(crate) const SURFACE_GRADS: i64 = nsl_abi::wire::surface::SURFACE_GRADS as i64;
pub(crate) const SURFACE_ACTIVATIONS: i64 = nsl_abi::wire::surface::SURFACE_ACTIVATIONS as i64;

/// FASE hook: one parameter's primal Value and its `accum_list` /
/// `param_list` index, keyed by its adjoint gradient VarId in the driver's
/// `adj_vid_to_hook_entry` (the CSLA save phase copies the indices into
/// its pending carrier; the FASE Deferred arm consumes the entries).
pub(crate) struct ParamHookEntry {
    pub(crate) primal_val: Value,
    // i64 index into accum_list (== param_list index for this param)
    pub(crate) accum_idx: i64,
}

/// Item C: how ONE parameter's optimizer moments are allocated under
/// `--zero-stage 3`, decided from its `ParameterPlan` entry and consumed by
/// `Compiler::emit_deferred_moment_fill`. Section 4 allocates nothing under
/// stage 3 (the plan and the runtime carve both post-date it), so this is
/// the single place the three shapes are spelled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MomentFill {
    /// `--zero-elementwise` eligible: a persistent 1/world_size SLICE on
    /// every rank, sized by the runtime from the carved shard.
    Elementwise,
    /// Tensor-granular sharded: the owner allocates the full moment, the
    /// rest keep the null placeholder (the stages-1/2 machinery, reused).
    OwnerGated,
    /// Replicated (tied / view-rooted / epilogue): full m/v on every rank,
    /// because every rank updates it from all-reduced gradients.
    Full,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SourceAdParamDiagnosticKind {
    Trainable,
    IgnoredConfig,
    IgnoredNonTensor,
}

/// HOW a train block arrived at its `grad_accumulation` window — kept apart
/// from the window VALUE because a diagnostic that says "1" needs to say why.
///
/// A `NonLiteral` variant used to live here: `train(..., grad_accumulation=GA)`
/// with a `const GA = 4` parsed, type-checked, and then lowered a window of
/// **1** with no diagnostic. The Training Configuration Contract
/// (`nsl_semantic::train_config`) now REFUSES a non-literal window — the
/// same contract `distill` always had — so a Literal here means the window
/// is exactly what the source says.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GradAccumulationDecl {
    /// No `grad_accumulation=` in the train block's config at all.
    Omitted,
    /// Present as an integer literal — the window is what it says.
    Literal,
}

/// Item 12: result of analyzing whether a train-loop callback body touches
/// the streamed model θ (see `Compiler::analyze_callback_model_touch`).
#[derive(Default, Debug)]
struct CallbackModelTouch {
    /// The callback references the model (a field read, a method call, an
    /// `Ident` passed to `model_save`/a helper, …). Requires a scoped upload
    /// under `--weight-stream` or its reads launch on evicted (null) data.
    touches: bool,
    /// The callback may MUTATE θ (an assignment rooted at the model, or a
    /// method call on the model/one of its fields). Drives writeback=1 on the
    /// closing re-evict so the mutation survives the next window's upload.
    may_write: bool,
    /// First model-rooted access path seen, for the compile-time diagnostic.
    first_path: Option<String>,
}

/// Item 11 calibration: fixed DMA issue+completion latency (μs) added to every
/// pack-transfer estimate — small PCIe copies are latency-bound, not
/// bandwidth-bound, so a bytes/BW model alone would price a 4 KiB pack at
/// ~0.1 μs and activate overlap that cannot pay. Combined with the target
/// `GpuSpec`'s `pcie_bandwidth_gbps` / `kernel_launch_overhead_ns` /
/// `peak_bandwidth_gbs`, this closes the deferred WGGO-ILP cost integration:
/// each prefetch edge is priced per-range compute μs vs pack-byte transfer μs.
pub(crate) const WS_PCIE_FIXED_LAT_US: f64 = 10.0;

/// Fallback for UNPRICED packs (a member's shape is not statically concrete —
/// e.g. a bare `Tensor` field annotation): the v1 structural heuristic, which
/// the GPU bit-exactness gates shipped and validated under. A priced edge is
/// calibrated-safe; an unpriced edge is merely heuristic (review M3: never
/// treat a 0-byte pricing as a real transfer estimate).
pub(crate) const WS_PREFETCH_MIN_OPS_PER_RANGE: usize = 4;

/// A number or a flag: a returned value that cannot be a local's tensor.
pub(crate) fn is_scalar_result(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Int
            | Type::Float
            | Type::Bool
            | Type::F32
            | Type::F64
            | Type::Int8
            | Type::Int16
            | Type::Int32
            | Type::Int64
            | Type::Uint8
    )
}

/// Whether a value of type `ty` holds no tensor, so nothing a returned one is
/// built of can be a local's.
pub(crate) fn holds_no_tensor_result(ty: &Type) -> bool {
    match ty.strip_borrow() {
        Type::List(item) | Type::Optional(item) => holds_no_tensor_result(item),
        Type::Dict(_, value) => holds_no_tensor_result(value),
        Type::Tuple(items) => items.iter().all(holds_no_tensor_result),
        Type::Struct { fields, .. } => fields.iter().all(|(_, ty)| holds_no_tensor_result(ty)),
        ty => {
            is_scalar_result(ty)
                || matches!(
                    ty,
                    Type::Str
                        | Type::Void
                        | Type::NoneType
                        | Type::Fp16
                        | Type::Bf16
                        | Type::Fp8E4m3
                        | Type::Fp8E5m2
                        | Type::Int4
                )
        }
    }
}

/// CFTP v10 (item 5): return the declared tensor rank of `ty` when it is
/// unambiguously a tensor with a non-empty shape.
///
/// `nsl_semantic::types::Shape::unknown()` and `Shape::scalar()` both
/// produce `Shape { dims: vec![] }`, so we cannot distinguish an
/// unannotated `Tensor` from a genuine rank-0 scalar tensor.  We treat
/// empty shape as UNKNOWN (`None`) so the matcher preserves its
/// conservative-fire behaviour for unannotated code — the load-bearing
/// rank check runs only when the frontend gave us a rank ≥ 1 to check.
/// A `Borrow(Tensor)` is unwrapped so annotated `&Tensor<[V,H]>`
/// parameters (common for `W` in NSL step signatures) participate too.
pub(crate) fn resolvable_tensor_rank(ty: &Type) -> Option<usize> {
    let inner = match ty {
        Type::Borrow(inner) => inner.as_ref(),
        other => other,
    };
    let rank = match inner {
        Type::Tensor { shape, .. } => shape.rank(),
        _ => return None,
    };
    if rank == 0 {
        None
    } else {
        Some(rank)
    }
}

/// Allowlist of legal `data:` section config keys. Mirrors
/// `nsl-semantic/src/checker/block.rs::DATA_SECTION_KEYS` — both must stay
/// in sync. A key present here but missing in the semantic table will reach
/// `compile_assign` and fail with an undefined-variable error; a key
/// present in the semantic table but missing here will reach
/// `compile_assign` with the same failure mode. v8 ships with a single
/// canonical key (`source`); future keys should land in both places.
const DATA_SECTION_KEYS: &[&str] = &["source"];

/// Why a packed batch may not reach segment-masked `@flash_attention`
/// training kernels. One text for the compile-time refusal at the
/// `DataLoader(packing = true)` call and for the run-time one in the train
/// block's batch prologue.
pub(crate) const PACKED_BATCH_TO_MASKED_CSHA_MESSAGE: &str =
    "a packed batch cannot be fed to this module's `@flash_attention` training \
     kernels. A `dataset` block with `packing = true` made those kernels \
     segment-masked; they read segment ids as 16-bit integers and document starts \
     as 32-bit integers, and the loader stores both as 32-bit floats, so they \
     would mask on reinterpreted bits. Packed attention is supported through \
     `GroupedQueryAttention.forward_packed(x, batch.segment_ids, \
     batch.position_ids, training)`: use it and drop `packing = true` from the \
     dataset block, or drop `packing = true` from the DataLoader";

/// Returns true iff `stmt` is a `data:` section config pair of the form
/// `<allowlisted-key> = <expr>` (plain `Assign`, plain ident target). These
/// are PCA-detection metadata consumed via the AST walker in
/// `pca_activation.rs`; they must not be lowered as variable assignments.
pub(crate) fn is_data_section_config_pair(
    arena: &AstArena,
    stmt: StmtId,
    interner: &nsl_lexer::Interner,
) -> bool {
    let StmtKind::Assign {
        target,
        op: AssignOp::Assign,
        ..
    } = *arena.stmt_kind(stmt)
    else {
        return false;
    };
    let ExprKind::Ident(name_sym) = *arena.expr_kind(target) else {
        return false;
    };
    let name = match interner.resolve(name_sym.0) {
        Some(n) => n,
        None => return false,
    };
    DATA_SECTION_KEYS.contains(&name)
}

/// Dev Tools Phase 4 Task 4: extract a layer index from a parameter path.
/// Finds the last numeric segment (e.g. "blocks.3.attn.wq" -> 3).  Returns
/// `u32::MAX` when no numeric segment is present.
pub(crate) fn parse_layer_idx_for_health(path: &str) -> u32 {
    path.split('.')
        .rev()
        .find_map(|seg| seg.parse::<u32>().ok())
        .unwrap_or(u32::MAX)
}

/// The model a train block trains: its variable, its model type, and the
/// `let` statement that bound the variable (`None` for a parameter or a
/// destructured name). A scoped `@freeze` is checked against it.
#[derive(Debug, Clone)]
pub(crate) struct TrainedModel {
    pub(crate) var: String,
    pub(crate) model: String,
    pub(crate) binding: Option<nsl_ast::NodeId>,
}

/// Sort a source-AD parameter leaf by the train block's own sets:
/// `tensor_param_paths` is every tensor field of the model (parameters and
/// non-trainable state), `trainable_tensor_param_paths` the ones the
/// optimizer updates. A tensor outside the trainable set (`_`-prefixed,
/// `inv_freq`, or a `Buffer<...>` field) is configuration; anything that is
/// not a tensor field at all (`eps: float`) is non-tensor noise.
pub(crate) fn classify_source_ad_param_name(
    param_name: &str,
    tensor_param_paths: &std::collections::HashSet<String>,
    trainable_tensor_param_paths: &std::collections::HashSet<String>,
) -> SourceAdParamDiagnosticKind {
    if trainable_tensor_param_paths.contains(param_name) {
        SourceAdParamDiagnosticKind::Trainable
    } else if tensor_param_paths.contains(param_name) {
        SourceAdParamDiagnosticKind::IgnoredConfig
    } else {
        SourceAdParamDiagnosticKind::IgnoredNonTensor
    }
}

impl Compiler<'_> {
    /// Compile one statement. An error raised anywhere beneath it — by this
    /// dispatcher, an expression, or a helper that never sees a span — leaves
    /// here pointing at the innermost statement or expression that was being
    /// compiled (`CodegenError::with_span_if_unset`: the first node on the
    /// way out to attach a span wins, so nested statements keep theirs).
    pub fn compile_stmt(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        stmt: StmtId,
    ) -> Result<(), CodegenError> {
        let holds = self.begin_statement_holds(state, stmt);
        let span = self.arena.stmt_span(stmt);
        self.compile_stmt_dispatch(builder, state, stmt)
            .and_then(|()| self.store_owned(builder, state, stmt))
            .and_then(|()| self.store_tuple(builder, state, stmt))
            .and_then(|()| self.end_statement_holds(builder, state, holds))
            .map_err(|e| e.with_span_if_unset(span))
    }

    fn compile_stmt_dispatch(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        stmt: StmtId,
    ) -> Result<(), CodegenError> {
        if let Some(block) = state.current_block
            && is_block_filled(builder, block)
        {
            return Ok(());
        }

        // ELTLS v2a: dispatch-fresh membership is a PER-STATEMENT fact
        // (see TensorCleanupState::dispatch_fresh) — a value that survives
        // into the next statement is variable-bound, and SSA use_var can
        // hand a later dispatch that very Value; tracking it there would
        // free the live binding.
        state.cleanup.dispatch_fresh.clear();

        let stmt_node_id = self.arena.stmt_id(stmt);
        let stmt_kind = *self.arena.stmt_kind(stmt);
        match stmt_kind {
            StmtKind::VarDecl { pattern, value, .. } => {
                let mut declared_names = std::collections::HashSet::new();
                self.collect_pattern_bound_symbols(pattern, &mut declared_names);
                state.loop_only_names.retain(|name| !declared_names.contains(name));
                match *self.arena.pattern_kind(pattern) {
                    PatternKind::Ident(sym) => {
                        state.binding_stmts.insert(sym, stmt_node_id);
                        if let Some(expr) = value
                            && self.expr_is_borrowed_batch_handle(state, expr)
                        {
                            return Err(CodegenError::new(format!(
                                "cannot bind DataLoader batch handle '{}' directly; access batch fields instead",
                                self.resolve_sym(sym)
                            )));
                        }
                        let init_val = if let Some(expr) = value {
                            // M36: Check if this variable is slab-planned for zero-alloc
                            let slab_result =
                                self.try_compile_slab_tensor(builder, state, &sym, expr);
                            match slab_result {
                                Ok(Some(val)) => val,                          // Slab allocation succeeded
                                // Normal path; `let again = loader` is allowed.
                                _ => self.compile_loader_handle(builder, state, expr)?,
                            }
                        } else {
                            builder.ins().iconst(cl_types::I64, 0)
                        };

                        // Whether the new name got a reference of its own here.
                        let mut took_reference = false;

                        // `let t = t0`, both tensors (or of unknown type,
                        // which may be one): the new name is a second OWNER
                        // of the tensor (it is swept, and freed on rebind,
                        // like any other such local), so it takes its own
                        // reference -- as `t = t0` already does in
                        // `compile_assign`. Without the retain two owning
                        // names shared one reference: the teardown sweep
                        // freed the tensor once per name (`free(): double
                        // free detected` at exit when a train or distill
                        // block had used it), and an in-place op on one name
                        // could overwrite the other, since the tensor looked
                        // uniquely owned. A source that is itself a borrow
                        // (a parameter, a view of a field) stays a borrow:
                        // `update_non_owning_binding` below marks the new
                        // name non-owning and nothing frees it.
                        if let Some(expr) = value
                            && builder.func.dfg.value_type(init_val) == cl_types::I64
                            && Self::names_releasing_local(&self.arena, state, expr)
                        {
                            let ty = self.node_type(self.arena.expr_id(expr));
                            let retain = match (ty.is_tensor(), ty.is_indeterminate()) {
                                (true, _) => Some("nsl_tensor_retain"),
                                // Retains only what turns out to be a tensor.
                                (_, true) => Some("nsl_value_retain"),
                                _ => None,
                            };
                            if let Some(retain) = retain {
                                self.compile_call_by_name(builder, retain, &[init_val])?;
                                took_reference = true;
                            }
                        }

                        // `let old = b.t`: a store to the field, or this
                        // function's own cleanup, must not free the tensor
                        // under the other holder.
                        if let Some(expr) = value
                            && self.field_read_takes_reference(expr)
                            && builder.func.dfg.value_type(init_val) == cl_types::I64
                            && !state.flags.in_dtype_method
                        {
                            self.compile_call_by_name(builder, "nsl_tensor_retain", &[init_val])?;
                            took_reference = true;
                        }

                        // A name whose paths could disagree on whether it
                        // owns its tensor takes a reference to a borrow too.
                        if let Some(expr) = value
                            && !took_reference
                            && builder.func.dfg.value_type(init_val) == cl_types::I64
                            && self.owning_name_takes_reference(state, sym, expr)
                        {
                            self.compile_call_by_name(builder, "nsl_tensor_retain", &[init_val])?;
                            took_reference = true;
                        }

                        // See `releasing.rs`.
                        took_reference |=
                            value.is_some_and(|v| self.hands_its_own_reference(v));
                        // `let t = xs[i]` may read the tensor the name already
                        // has: the reference it had is given up all the same.
                        took_reference |= value
                            .is_some_and(|v| self.reads_list_tensor_for_a_name(state, v));

                        // The checker recorded the declared type; `let x: float = 3`
                        // holds a float, whatever the type of its initializer.
                        let declared = match (self.node_type(self.arena.pattern_id(pattern)), value) {
                            (Type::Unknown | Type::Error, Some(expr)) => {
                                self.node_type(self.arena.expr_id(expr))
                            }
                            (ty, _) => ty,
                        }
                        .clone();
                        let init_val = match declared {
                            Type::Unknown | Type::Error => init_val,
                            _ => self.coerce(builder, init_val, nsl_type_to_cl(&declared)),
                        };
                        let cl_type = builder.func.dfg.value_type(init_val);

                        // A redeclaration reuses the name's slot, unless the
                        // new value does not fit it.
                        let slot = state.variables.get(&sym).filter(|(_, ty)| *ty == cl_type);
                        if let Some((var, _)) = slot.copied() {
                            if state.dataloader_symbols.contains(&sym) {
                                return Err(CodegenError::new(format!(
                                    "redeclaring DataLoader handle '{}' is unsupported; use a fresh symbol instead",
                                    self.resolve_sym(sym)
                                )));
                            }
                            // ELTLS §6.5: unified slot clear before rebind.
                            // Not for `let x = x` on a value that got no
                            // reference above: that would free the new one.
                            if took_reference || builder.use_var(var) != init_val {
                                let incoming = value
                                    .filter(|&e| !took_reference && self.may_hand_back_unknown(e))
                                    .map(|_| init_val);
                                self.eltls_clear_old_slot_unless(builder, state, sym, incoming);
                            }
                            // Dict twin of the slot clear: scan-admitted
                            // loop-body dict locals free the previous
                            // iteration's dict (values + structure) here.
                            // The tensor clear above no-ops on them (their
                            // Dict type fails its filter and they are not
                            // in eltls_loop_predeclared); iteration one
                            // frees the predeclared 0, a no-op. Keyed off
                            // dict_loop_predeclared — slots the predeclare
                            // actually created — NOT the plan set: a decl
                            // shadowing a function parameter is in the
                            // plan but keeps the caller's slot (review
                            // HIGH-1 on d114b5d7, reproduced corruption).
                            if state.dict_loop_predeclared.contains(&sym) {
                                let old_val = builder.use_var(var);
                                let _ = self.compile_call_by_name(
                                    builder,
                                    "nsl_dict_free_tensor_values",
                                    &[old_val],
                                );
                            }
                            builder.def_var(var, init_val);
                        } else {
                            let var = builder.declare_var(cl_type);
                            builder.def_var(var, init_val);
                            state.variables.insert(sym, (var, cl_type));
                        }

                        // Record semantic type for step-variable cleanup
                        if let Some(expr) = value {
                            state.variable_types.insert(sym, declared);
                            // Function-valued binding (lambda, fn alias,
                            // call returning a fn): register scoped
                            // liveness for the shadow-dispatch guard.
                            if matches!(
                                self.node_type(self.arena.expr_id(expr)),
                                nsl_semantic::types::Type::Function { .. }
                            ) {
                                state.register_fn_binding(sym);
                            }
                            if self.expr_is_dataloader_handle(state, expr) {
                                state.dataloader_symbols.insert(sym);
                            } else {
                                state.dataloader_symbols.remove(&sym);
                            }
                        } else {
                            state.dataloader_symbols.remove(&sym);
                        }
                        // `let q = (p)` borrows as `let q = p` does.
                        self.update_non_owning_binding(
                            state,
                            sym,
                            value.map(|v| unparen(&self.arena, v)),
                        );
                        self.note_binding(builder, state, sym, value, took_reference);

                        // Free intermediate tensor temporaries (keep init_val which is now owned by the variable)
                        self.free_tensor_temporaries(builder, state, Some(init_val));
                        // M38b: Free linear tensors consumed during this let-binding's RHS
                        self.free_linear_consumes(builder, state, Some(init_val));
                    }
                    PatternKind::Tuple(sub_patterns_slice)
                    | PatternKind::List(sub_patterns_slice) => {
                        let Some(expr) = value else {
                            return Err(CodegenError::new(
                                "tuple/list destructuring requires a value",
                            ));
                        };
                        let sub_patterns = self.arena.patterns(sub_patterns_slice).to_vec();
                        let tuple_val = if self.expr_is_borrowed_batch_handle(state, expr) {
                            self.compile_batch_unpack(builder, state, &sub_patterns, expr)?
                        } else {
                            self.compile_destructuring_let(builder, state, &sub_patterns, expr)?
                        };
                        // Review F2 on 67b9ba13: destructuring arms had no
                        // statement-end drain — a sub-expression temp (the
                        // inner `t * 2.0` of a tuple element `t * 2.0 + 1.0`;
                        // the element itself transfers into the tuple)
                        // straddled into the train step loop and was freed
                        // once per step. The destructured value is kept
                        // defensively: if an indeterminate-typed RHS ever
                        // lands it in the list, freeing a list pointer via
                        // nsl_tensor_free would abort on the magic probe.
                        self.free_tensor_temporaries(builder, state, Some(tuple_val));
                        self.free_linear_consumes(builder, state, Some(tuple_val));
                    }
                    PatternKind::Wildcard => {
                        if let Some(expr) = value {
                            self.compile_discarded_expr(builder, state, expr)?;
                        }
                    }
                    _ => {
                        return Err(CodegenError::new(
                            "only ident, tuple, list, and struct patterns supported",
                        ))
                    }
                }
            }

            StmtKind::Assign { target, op, value } => {
                self.compile_assign(builder, state, target, op, value)?;
            }

            StmtKind::Return(expr) => {
                // Out of a train block's callback: the runtime stops watching
                // its model's fields.
                for handle in state.param_syncs.clone() {
                    self.compile_call_by_name(builder, "nsl_train_params_free", &[handle])?;
                }
                // `return print(x)` under `-> void`: the value is evaluated for
                // what it does, as a statement of its own, and the function
                // has no result to carry it in.
                let expr = match expr {
                    Some(e) if builder.func.signature.returns.is_empty() => {
                        self.compile_discarded_expr(builder, state, e)?;
                        None
                    }
                    _ => expr,
                };
                if let Some(e) = expr {
                    if self.expr_is_dataloader_handle(state, e) {
                        return Err(CodegenError::new(
                            "cannot return a DataLoader handle directly; create and consume loaders within the same function",
                        ));
                    }
                    if self.expr_is_borrowed_batch_handle(state, e) {
                        return Err(CodegenError::new(
                            "cannot return a DataLoader batch handle directly; return batch fields instead",
                        ));
                    }
                    let mut val = self.compile_expr(builder, state, e)?;
                    // ELTLS §6.5: consult return-value ownership and emit the
                    // correct transfer/retain path for tensor-typed returns.
                    // Require Cranelift value to be I64 AND semantic type to be
                    // a real tensor (NOT indeterminate — BYOD dtype method
                    // returns have Unknown semantic type but are scalars).
                    // Also skip inside dtype methods entirely.
                    let e_node_id = self.arena.expr_id(e);
                    let ret_ty = self.node_type(e_node_id).clone();
                    let val_is_ptr = builder.func.dfg.value_type(val) == cl_types::I64;
                    if val_is_ptr && ret_ty.is_tensor() && !state.flags.in_dtype_method {
                        use crate::ownership_expr::Ownership;
                        // Upgrade Unknown to Owned when the return expr is a
                        // call contractually returning an owning ref (see
                        // expr_call_returns_owning_ref) — the conservative
                        // retain below would double-own it and strand one
                        // reference per call.
                        let mut own = self.get_ownership(state, val);
                        if matches!(own, Ownership::Unknown)
                            && self.expr_call_returns_owning_ref(e)
                        {
                            own = Ownership::Owned;
                        }
                        match own {
                            Ownership::Owned => {
                                self.consume_ownership(state, val);
                            }
                            // A lent value is an operator's operand and
                            // does not get here; it would be shared.
                            Ownership::BorrowedFromVar(_)
                            | Ownership::BorrowedWeight
                            | Ownership::Lent => {
                                let _ = self.compile_call_by_name(
                                    builder,
                                    "nsl_tensor_retain",
                                    &[val],
                                );
                            }
                            Ownership::Unknown => {
                                let _ = self.compile_call_by_name(
                                    builder,
                                    "nsl_tensor_retain",
                                    &[val],
                                );
                                self.note_unknown_fallback(state, val);
                            }
                        }
                    }
                    // Under `-> Tensor` the caller takes what comes back for
                    // its own, whatever the checker knows of it here.
                    if state.returns_tensor
                        && val_is_ptr
                        && ret_ty.is_indeterminate()
                        && !state.flags.in_dtype_method
                    {
                        self.retain_lent_return(builder, state, e, val)?;
                    }
                    // The caller gets a reference with the tuple, also where
                    // the value returned is not tuple-typed.
                    if state.tuples.returns_tuple && !self.hands_tuple_reference(e) {
                        self.compile_call_by_name(builder, "nsl_tuple_retain", &[val])?;
                    }
                    // Free intermediate tensor temporaries before returning (keep return value)
                    self.free_tensor_temporaries(builder, state, Some(val));
                    self.free_enclosing_loop_temporaries(builder, state);
                    // M38b: Free linear tensors consumed during the return expression
                    self.free_linear_consumes(builder, state, Some(val));
                    // Free non-parameter tensor locals (see emit_return_local_sweep).
                    //
                    // Tensor returns: safe because the retain above compensates
                    // for the returned value aliasing a swept local.
                    //
                    // SCALAR returns: also swept, and previously missed. Note
                    // what the return type does and does not buy us. A
                    // `-> f64` / `-> int` / `-> bool` result is a value, not a
                    // handle, so it cannot alias a swept local and needs no
                    // retain to protect it. The precondition the SWEEP itself
                    // needs is different and orthogonal: no swept local may
                    // have ESCAPED. That is carried by `non_owning_symbols`
                    // (member reads, borrowed batch handles and — since the
                    // 2026-07-24 review — non-Dict subscripts are all marked
                    // non-owning and skipped), exactly as it already is for
                    // the `-> void` and fall-through return paths this merely
                    // brings into line. Skipping the sweep here stranded one
                    // tensor per call for the extremely common
                    // `fn loss(...) -> f64: let d = a - b; return sum(d*d).item()`
                    // shape (measured: live_blocks 5 -> 11 over 3 -> 9 calls,
                    // while the identical `-> void` twin stayed flat at 2).
                    //
                    // A string, a list of numbers and the like hold no tensor,
                    // but what built them may have kept one without a
                    // reference: only the locals of which no use does so go.
                    // Other aggregate returns stay excluded: they can alias a
                    // local without a retain.
                    let ret_is_scalar = is_scalar_result(&ret_ty);
                    // Two kinds of returned value hold references of their own,
                    // so that locals can be released under them. A tuple built
                    // right here holds one to every tensor in it: all locals
                    // go, except those that may hold a tensor they have no
                    // reference to. A lambda holds one to each tensor it
                    // captured: those go, and no others, which may still be
                    // reachable through something else it captured.
                    let kept = if self.returns_own_tuple(e) {
                        self.stored_refs.borrowed_at_return(e_node_id).cloned()
                    } else {
                        None
                    };
                    if !state.flags.in_dtype_method && !state.flags.in_tape_region {
                        if ret_is_scalar || (val_is_ptr && ret_ty.is_tensor()) {
                            self.emit_return_local_sweep(builder, state);
                        } else if let Some(kept) = kept {
                            self.emit_local_sweep(builder, state, None, Some(&kept));
                        } else if holds_no_tensor_result(&ret_ty) {
                            let plain = std::mem::take(&mut state.plain_release);
                            self.emit_local_sweep(builder, state, Some(&plain), None);
                            state.plain_release = plain;
                        } else if let Some(held) = self.tensors_held_by_lambda(state, e) {
                            self.emit_local_sweep(builder, state, Some(&held), None);
                        }
                    }
                    self.free_owned(builder, state, Some(e))?;
                    self.cleanup_active_loop_batches(builder, state);
                    // Stop and free any DataLoaders created in this scope
                    self.teardown_dataloaders(builder, state);
                    // @no_grad: resume tape before explicit return
                    if state.flags.is_no_grad {
                        self.compile_call_by_name(builder, "nsl_tape_resume", &[])?;
                    }
                    // In element-wise unpack methods, bitcast f64→i64 for the return value
                    if state.flags.dtype_unpack_ret_bitcast {
                        let vt = builder.func.dfg.value_type(val);
                        if vt == cranelift_codegen::ir::types::F64 {
                            val = builder.ins().bitcast(
                                cranelift_codegen::ir::types::I64,
                                cranelift_codegen::ir::MemFlagsData::new(),
                                val,
                            );
                        }
                    }
                    if let [ret] = builder.func.signature.returns.as_slice() {
                        let to = ret.value_type;
                        val = self.coerce(builder, val, to);
                    }
                    self.emit_hold_releases(builder, state, 0)?;
                    builder.ins().return_(&[val]);
                } else {
                    self.free_enclosing_loop_temporaries(builder, state);
                    // Bare `return`: same local sweep as the implicit path.
                    if !state.flags.in_dtype_method && !state.flags.in_tape_region {
                        self.emit_return_local_sweep(builder, state);
                    }
                    self.free_owned(builder, state, None)?;
                    self.cleanup_active_loop_batches(builder, state);
                    // Stop and free any DataLoaders created in this scope
                    self.teardown_dataloaders(builder, state);
                    // @no_grad: resume tape before explicit return
                    if state.flags.is_no_grad {
                        self.compile_call_by_name(builder, "nsl_tape_resume", &[])?;
                    }
                    self.emit_hold_releases(builder, state, 0)?;
                    // A method with no declared return type still has a
                    // result in its signature: zero, as at its end.
                    let result = builder.func.signature.returns.first().map(|ret| ret.value_type);
                    match result {
                        None => builder.ins().return_(&[]),
                        Some(ty) => {
                            let zero = if ty == cl_types::F64 {
                                builder.ins().f64const(0.0)
                            } else if ty == cl_types::F32 {
                                builder.ins().f32const(0.0)
                            } else {
                                builder.ins().iconst(ty, 0)
                            };
                            builder.ins().return_(&[zero])
                        }
                    };
                }
            }

            StmtKind::Expr(expr) => self.compile_discarded_expr(builder, state, expr)?,

            StmtKind::If {
                condition,
                then_block,
                elif_clauses,
                else_block,
            } => {
                self.compile_if_stmt(
                    builder,
                    state,
                    condition,
                    &then_block,
                    elif_clauses,
                    else_block.as_ref(),
                )?;
            }

            StmtKind::While { condition, body } => {
                self.compile_while(builder, state, condition, &body)?;
            }

            StmtKind::For {
                pattern,
                iterable,
                body,
            } => {
                self.compile_for(builder, state, pattern, iterable, &body)?;
            }

            StmtKind::Match { subject, arms } => {
                self.compile_match(builder, state, subject, arms)?;
            }

            StmtKind::Break => {
                let exit = state
                    .loop_stack
                    .last()
                    .map(|lc| lc.exit_block)
                    .ok_or_else(|| CodegenError::new("break outside loop"))?;
                // Free tensor temporaries from current loop iteration before jumping out
                self.emit_loop_scope_cleanup(builder, state);
                let body_holds = state.holds.loop_mark();
                self.emit_hold_releases(builder, state, body_holds)?;
                builder.ins().jump(exit, &[]);
            }

            StmtKind::Continue => {
                let cont = state
                    .loop_stack
                    .last()
                    .map(|lc| lc.continue_block)
                    .ok_or_else(|| CodegenError::new("continue outside loop"))?;
                // Free tensor temporaries from current loop iteration before restarting
                self.emit_loop_scope_cleanup(builder, state);
                let body_holds = state.holds.loop_mark();
                self.emit_hold_releases(builder, state, body_holds)?;
                builder.ins().jump(cont, &[]);
            }

            StmtKind::FnDef(fn_def) => {
                // Nested function definition: declare, compile, and bind name
                let base_name = self.resolve_sym(fn_def.name).to_string();
                let unique_name = format!("__nsl_nested_{}_{}", base_name, self.next_func_index());
                let sig = self.build_fn_signature(&fn_def);
                let func_id = self
                    .module
                    .declare_function(&unique_name, cranelift_module::Linkage::Local, &sig)
                    .map_err(|e| {
                        CodegenError::new(format!("failed to declare nested fn '{base_name}': {e}"))
                    })?;
                // Temporarily insert under base_name for compile_fn_def lookup, then restore
                let prev_entry = self.registry.functions.remove(&base_name);
                self.registry
                    .functions
                    .insert(base_name.clone(), (func_id, sig.clone()));

                let kept = self.stored_refs.value_mask(stmt_node_id);
                self.registry.nested_masks.insert(func_id, kept);

                // Compile the nested function body. While it compiles, the
                // name is this function, not a top-level one that returns
                // only new closures.
                let was_new_closure_fn = self.registry.new_closure_fns.remove(&base_name);
                self.compile_fn_def(&fn_def)?;
                if was_new_closure_fn {
                    self.registry.new_closure_fns.insert(base_name.clone());
                }

                // Remove temp entry and restore any previous function with the same name
                self.registry.functions.remove(&base_name);
                if let Some(prev) = prev_entry {
                    self.registry.functions.insert(base_name, prev);
                }

                // Bind the name as a variable holding the function value
                let value = self.named_function_value(builder, func_id)?;
                let var = builder.declare_var(cl_types::I64);
                builder.def_var(var, value);
                state.variables.insert(fn_def.name, (var, cl_types::I64));
                // Scoped liveness for the shadow-dispatch guard — the
                // flat `variables` entry above never unbinds, but the
                // checker scopes this fn to the enclosing block.
                state.register_fn_binding(fn_def.name);
            }

            StmtKind::GradBlock(grad) => {
                let outer = std::mem::replace(&mut state.flags.in_ad_block, true);
                self.compile_grad_block(builder, state, &grad)?;
                state.flags.in_ad_block = outer;
            }

            StmtKind::TrainBlock(train) => {
                // CFTP v10 (item 3): thread the enclosing `Stmt.id` so
                // `compile_train_block` can look up its `@fused_lm_ce`
                // config by AST NodeId instead of hitting
                // `fused_ce_configs.first()`.
                let outer = std::mem::replace(&mut state.flags.in_ad_block, true);
                self.compile_train_block(builder, state, &train, stmt_node_id)?;
                state.flags.in_ad_block = outer;
            }

            StmtKind::DistillBlock(distill) => {
                #[cfg(feature = "experimental-cpkd")]
                {
                    let outer = std::mem::replace(&mut state.flags.in_ad_block, true);
                    self.compile_distill_block(builder, state, &distill, stmt_node_id)?;
                    state.flags.in_ad_block = outer;
                }
                #[cfg(not(feature = "experimental-cpkd"))]
                {
                    let _ = distill;
                    return Err(CodegenError::new(
                        "distill block requires building with `--features experimental-cpkd`",
                    ));
                }
            }

            StmtKind::StructDef(_)
            | StmtKind::ModelDef(_)
            | StmtKind::EnumDef(_)
            | StmtKind::Import(_)
            | StmtKind::FromImport(_)
            | StmtKind::DatasetDef(_) => {}

            StmtKind::DatatypeDef(_) => {
                // M23: custom datatype codegen — implemented in Task 9
            }

            StmtKind::ServeBlock(serve) => {
                #[cfg(feature = "experimental-cfie")]
                self.compile_serve_block(builder, state, &serve)?;
                #[cfg(not(feature = "experimental-cfie"))]
                {
                    let _ = serve;
                    return Err(CodegenError::new(
                        "serve block requires building with `--features experimental-cfie`",
                    ));
                }
            }

            StmtKind::KernelDef(_) => {
                // Kernels are compiled in the compile_kernels pass (before functions).
            }

            StmtKind::QuantBlock(quant) => {
                self.compile_quant_block(builder, state, &quant)?;
            }

            StmtKind::WhileLet {
                pattern,
                expr,
                body,
            } => {
                self.compile_while_let(builder, state, pattern, expr, &body)?;
            }

            StmtKind::Decorated { decorators, stmt } => {
                // Module-scoped decorator configs that apply regardless of
                // the inner stmt kind (i.e. not FnDef-specific). `@cpdt`
                // wraps a TrainBlock but the `weight_aware` kwarg is global
                // compiler state: nsl-semantic enforces exactly-one-@cpdt-
                // per-program so the single-writer semantics are safe.
                // See docs/superpowers/specs/2026-04-20-cpdt-weight-aware-opt-out-design.md.
                let decorators = self.arena.decorators(decorators).to_vec();
                let inner_kind = *self.arena.stmt_kind(stmt);
                for d in &decorators {
                    let d_name = self.arena.symbols(d.name);
                    if d_name.len() == 1 && self.resolve_sym(d_name[0]) == "cpdt"
                        && let Some(args_slice) = d.args
                    {
                        let args = self.arena.args(args_slice).to_vec();
                        for arg in args {
                            if let Some(name_sym) = arg.name
                                && self.resolve_sym(name_sym) == "weight_aware"
                                && let nsl_ast::expr::ExprKind::BoolLiteral(b) =
                                    *self.arena.expr_kind(arg.value)
                            {
                                self.cpdt_weight_aware = b;
                            }
                        }
                    }

                    // CFIE Tier-A wiring (audit gap G4): capture
                    // `@cfie(mode=..., target=...)` on a serve block so
                    // `compile_serve_block` consumes it instead of the
                    // config being validated-then-dropped.
                    if d_name.len() == 1
                        && self.resolve_sym(d_name[0]) == "cfie"
                        && matches!(inner_kind, StmtKind::ServeBlock(_))
                    {
                        // A bare `@cfie` means "enable, full mode".
                        self.cfie_decorator_mode = Some(crate::cfie::CfieMode::Full);
                        if let Some(args_slice) = d.args {
                            let args = self.arena.args(args_slice).to_vec();
                            for arg in args {
                                let Some(name_sym) = arg.name else { continue };
                                let aname = self.resolve_sym(name_sym).to_string();
                                match (aname.as_str(), *self.arena.expr_kind(arg.value)) {
                                    ("mode", nsl_ast::expr::ExprKind::Ident(sym)) => {
                                        let m = self.resolve_sym(sym).to_string();
                                        self.cfie_decorator_mode =
                                            crate::cfie::CfieMode::parse(&m);
                                    }
                                    ("mode", nsl_ast::expr::ExprKind::StringLiteral(s)) => {
                                        self.cfie_decorator_mode =
                                            crate::cfie::CfieMode::parse(self.arena.str(s));
                                    }
                                    ("target", nsl_ast::expr::ExprKind::Ident(sym)) => {
                                        self.cfie_decorator_target =
                                            Some(self.resolve_sym(sym).to_string());
                                    }
                                    ("target", nsl_ast::expr::ExprKind::StringLiteral(s)) => {
                                        self.cfie_decorator_target =
                                            Some(self.arena.str(s).to_string());
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }

                    // Milestone A: capture `@fase(...)` on a train block so
                    // the FASE planner consumes it instead of the config
                    // being validated-then-dropped (the checker's arm at
                    // nsl-semantic/checker/stmt.rs validated and discarded
                    // it; same defect class as the @cfie gap above).
                    if d_name.len() == 1
                        && self.resolve_sym(d_name[0]) == "fase"
                        && matches!(inner_kind, StmtKind::TrainBlock(_))
                    {
                        let interner = self.interner;
                        let resolve = |s: nsl_ast::Symbol| -> String {
                            interner.resolve(s.0).unwrap_or("").to_string()
                        };
                        let mut diags = Vec::new();
                        if let Some(cfg) = nsl_semantic::cftp::validate_fase_decorator(
                            &self.arena,
                            d,
                            &resolve,
                            &mut diags,
                        ) {
                            // Invalid configs never get here: nsl-semantic
                            // already failed the compile during analysis.
                            if diags.is_empty() {
                                self.fase_decorator = Some(cfg);
                            }
                        }
                    }
                }

                // Check for @no_grad and @fuse on nested function definitions
                if let StmtKind::FnDef(fn_def) = inner_kind {
                    for d in &decorators {
                        let d_name = self.arena.symbols(d.name);
                        if d_name.len() == 1 {
                            let dname = self.resolve_sym(d_name[0]);
                            if dname == "no_grad" {
                                self.registry.no_grad_defs.insert(fn_def.span);
                            } else if dname == "fp8_compute" {
                                let fname = self.resolve_sym(fn_def.name).to_string();
                                self.features.fp8_compute_fns.insert(fname);
                            } else if dname == "fuse" {
                                self.validate_fuse_body(&fn_def)?;
                                // Extract the op chain from the function body's return expression
                                // and register it for fused kernel launch at call sites.
                                let fname = self.resolve_sym(fn_def.name).to_string();
                                let num_params = self.arena.params(fn_def.params).len();
                                if let Some(ret_expr) = self
                                    .arena
                                    .stmts(fn_def.body.stmts)
                                    .iter()
                                    .rev()
                                    .find_map(|&s| match *self.arena.stmt_kind(s) {
                                        StmtKind::Return(Some(e)) => Some(e),
                                        StmtKind::Expr(e) => Some(e),
                                        _ => None,
                                    })
                                {
                                    let interner = self.interner;
                                    let resolve = |sym: nsl_ast::Symbol| -> Option<String> {
                                        interner.resolve(sym.0).map(|s| s.to_string())
                                    };
                                    if let Some((ops, _inputs)) =
                                        crate::fusion::analyze_fusible_chain(
                                            &self.arena,
                                            ret_expr,
                                            &resolve,
                                        )
                                        && ops.len() >= 2
                                    {
                                        self.fusion
                                            .fused_fns
                                            .insert(fname.clone(), (ops, num_params));
                                    }
                                }
                                // Still compile the function normally as fallback (CPU or when
                                // fusion is disabled). The fused path is selected at call site.
                            }
                        }
                    }
                }
                self.compile_stmt(builder, state, stmt)?;

                // Phase 5 Task 7: after the inner VarDecl has bound the
                // target, emit @inspect hooks.  Only active when
                // `compile_options.dev_tools.inspect_enabled` is true and the stmt
                // is a `let x = ...`.
                if self.compile_options.dev_tools.inspect_enabled
                    && let StmtKind::VarDecl { pattern, .. } = inner_kind
                    && let PatternKind::Ident(target_sym) = *self.arena.pattern_kind(pattern)
                {
                    for d in &decorators {
                        let d_name = self.arena.symbols(d.name);
                        if d_name.len() == 1
                            && self.resolve_sym(d_name[0]) == "inspect"
                        {
                            self.emit_inspect_hook(builder, state, d, target_sym)?;
                        }
                    }
                }
            }
            StmtKind::Fail(expr) => {
                let err_val = self.compile_expr(builder, state, expr)?;
                let expr_ty = self.node_type(self.arena.expr_id(expr)).clone();
                let (tag_name, msg_val) = match &expr_ty {
                    Type::Struct { name, fields } => {
                        let tag = self.resolve_sym(*name).to_string();
                        let msg = if fields
                            .first()
                            .is_some_and(|(fsym, _)| self.resolve_sym(*fsym) == "message")
                        {
                            builder.ins().load(
                                cl_types::I64,
                                cranelift_codegen::ir::MemFlagsData::trusted(),
                                err_val,
                                0,
                            )
                        } else {
                            builder.ins().iconst(cl_types::I64, 0)
                        };
                        (tag, msg)
                    }
                    Type::Enum { name, .. } => {
                        (self.resolve_sym(*name).to_string(), builder.ins().iconst(cl_types::I64, 0))
                    }
                    Type::Str => ("Error".to_string(), err_val),
                    _ => ("Error".to_string(), builder.ins().iconst(cl_types::I64, 0)),
                };
                let tag_val = self.compile_string_literal(builder, &tag_name)?;
                self.compile_call_by_name(builder, "nsl_error_set", &[tag_val, msg_val, err_val])?;
                if state.in_main && state.catch_depth == 0 {
                    self.compile_call_by_name(builder, "nsl_error_abort_if_uncaught", &[])?;
                    let zero = builder.ins().iconst(cl_types::I32, 0);
                    builder.ins().return_(&[zero]);
                } else if !state.in_main {
                    self.emit_dummy_fail_return(builder, state)?;
                }
            }
            StmtKind::Provide { body, .. } => {
                let stmts = self.arena.stmts(body.stmts).to_vec();
                for s in stmts {
                    self.compile_stmt(builder, state, s)?;
                }
            }
            StmtKind::WithGrad { enabled, body } => {
                let mode_val = builder.ins().iconst(cl_types::I8, i64::from(enabled));
                self.compile_call_by_name(builder, "nsl_set_training_mode", &[mode_val])?;
                let stmts = self.arena.stmts(body.stmts).to_vec();
                for s in stmts {
                    self.compile_stmt(builder, state, s)?;
                }
                let restore = builder.ins().iconst(cl_types::I8, 0);
                self.compile_call_by_name(builder, "nsl_set_training_mode", &[restore])?;
            }
        }
        Ok(())
    }

    pub(crate) fn emit_dummy_fail_return(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
    ) -> Result<(), CodegenError> {
        for handle in state.param_syncs.clone() {
            self.compile_call_by_name(builder, "nsl_train_params_free", &[handle])?;
        }
        self.free_tensor_temporaries(builder, state, None);
        self.free_enclosing_loop_temporaries(builder, state);
        self.emit_return_local_sweep(builder, state);
        let _ = self.free_owned(builder, state, None);
        let rets: Vec<cl_types::Type> = builder
            .func
            .signature
            .returns
            .iter()
            .map(|p| p.value_type)
            .collect();
        let vals: Vec<Value> = rets
            .iter()
            .map(|&ty| {
                if ty == cl_types::F64 {
                    builder.ins().f64const(0.0)
                } else if ty == cl_types::F32 {
                    builder.ins().f32const(0.0)
                } else {
                    builder.ins().iconst(ty, 0)
                }
            })
            .collect();
        builder.ins().return_(&vals);
        Ok(())
    }

    /// Evaluate an expression whose value nobody keeps: an expression
    /// statement, or `let _ = ...`.
    fn compile_discarded_expr(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
    ) -> Result<(), CodegenError> {
        // compile_nested_expr so a discarded owning result (bare
        // `user_fn(x)`, `y.sum()`) registers as a temporary and the
        // sweep below frees it.
        // A loader may stand alone: the `data:` section of a train block can
        // create one without naming it.
        let saved = state.flags.loader_handle_ok;
        state.flags.loader_handle_ok = self.expr_is_dataloader_handle(state, expr);
        let value = self.compile_nested_expr(builder, state, expr)?;
        state.flags.loader_handle_ok = saved;
        // A tuple that nothing binds is given up here.
        if self.is_tuple(expr) {
            self.compile_call_by_name(builder, "nsl_tuple_release", &[value])?;
        }
        self.free_tensor_temporaries(builder, state, None);
        // M38b: Free linear tensors consumed during this expression statement
        self.free_linear_consumes(builder, state, None);
        Ok(())
    }

    pub(crate) fn eltls_collect_loop_let_idents(
        &self,
        stmts: &[StmtId],
    ) -> Vec<nsl_ast::Symbol> {
        let mut out = Vec::new();
        for &stmt in stmts {
            let inner = match *self.arena.stmt_kind(stmt) {
                nsl_ast::stmt::StmtKind::Decorated { stmt, .. } => *self.arena.stmt_kind(stmt),
                other => other,
            };
            if let nsl_ast::stmt::StmtKind::VarDecl { pattern, value, .. } = inner {
                // Only top-level simple Ident targets
                if let nsl_ast::pattern::PatternKind::Ident(sym) = *self.arena.pattern_kind(pattern) {
                    // Skip declarations with no initializer — nothing useful
                    // to free, and they wouldn't trigger eltls anyway.
                    if value.is_some() {
                        out.push(sym);
                    }
                }
            }
        }
        out
    }

    /// ELTLS Task 16.1: pre-declare the collected loop-body let-ident
    /// symbols in the current (pre-loop) scope. Each slot reads as an i64
    /// zero, which nsl_tensor_free_if_valid treats as a no-op, until a
    /// binding (see below for the names that are not emptied again when an
    /// enclosing loop comes round).
    /// Also records the symbol in state.eltls_loop_predeclared so that
    /// eltls_clear_old_slot unlocks the slot-free path without requiring
    /// a variable_types entry (which is only recorded once the VarDecl
    /// has been compiled).
    ///
    /// Skips symbols already present in state.variables (parameter,
    /// outer-scope let, etc.) — those are not loop-local rebinds and
    /// should not be touched here.
    /// Returns the symbols ACTUALLY inserted — callers must remove exactly
    /// these from state.eltls_loop_predeclared after the body compiles.
    /// Returning skipped (already-declared) syms would let an inner
    /// same-name loop's removal strip a sym the OUTER loop armed.
    pub(crate) fn eltls_predeclare_loop_lets(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        syms: &[nsl_ast::Symbol],
    ) -> Vec<nsl_ast::Symbol> {
        let mut inserted = Vec::new();
        if syms.is_empty() {
            return inserted;
        }
        let zero = builder.ins().iconst(cl_types::I64, 0);
        for &sym in syms {
            if state.variables.contains_key(&sym) {
                continue;
            }
            if state.param_symbols.contains(&sym) {
                continue;
            }
            let var = builder.declare_var(cl_types::I64);
            // A name that takes a reference at every binding is not emptied
            // here: a later binding of it, after this loop, leaves one in the
            // slot when an enclosing loop comes round, for the next binding
            // to release. Before any binding it reads as zero.
            if state.owning_names.get(&sym) != Some(&true) {
                builder.def_var(var, zero);
            }
            state.variables.insert(sym, (var, cl_types::I64));
            state.eltls_loop_predeclared.insert(sym);
            inserted.push(sym);
        }
        inserted
    }

    /// Collect + ownership-vet + predeclare loop-body let symbols in one
    /// step. This is the only entry point loop lowerings should use.
    ///
    /// Predeclaring a symbol activates a loop-top free of the loop-carried
    /// value at its first rebind (eltls_clear_old_slot). That is only sound
    /// when EVERY binding of the symbol anywhere in the loop body yields an
    /// OWNING reference: ident copies and member reads hand out the
    /// referent's own pointer with no retain, and freeing a loop-carried
    /// borrow frees the referent itself (a model weight, another local's
    /// tensor). Symbols with any unowned binding are left out — they keep
    /// the old declare-in-body behavior (worst case a status-quo strand,
    /// never a double-free).
    ///
    /// Returns the predeclared symbols; callers must remove them from
    /// state.eltls_loop_predeclared after compiling the body.
    pub(crate) fn eltls_predeclare_loop_lets_checked(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        body: &Block,
    ) -> Vec<nsl_ast::Symbol> {
        let body_stmts = self.arena.stmts(body.stmts);
        let mut syms = self.eltls_collect_loop_let_idents(body_stmts);
        for sym in self.loop_owned_bindings(state, body) {
            if !syms.contains(&sym) {
                syms.push(sym);
            }
        }
        self.owning_lets_in(state, body, &mut syms);
        syms.retain(|s| {
            state.owning_names.get(s) == Some(&true)
                || self.sym_bindings_all_owning_in_block(state, body, *s)
        });
        let inserted = self.eltls_predeclare_loop_lets(builder, state, &syms);

        let dict_syms: Vec<_> = body_stmts
            .iter()
            .filter_map(|&s| {
                let nsl_ast::stmt::StmtKind::VarDecl { pattern, .. } = *self.arena.stmt_kind(s)
                else {
                    return None;
                };
                let nsl_ast::pattern::PatternKind::Ident(sym) = *self.arena.pattern_kind(pattern)
                else {
                    return None;
                };
                (state.dict_loop_rebind.contains(&sym)
                    && !state.variables.contains_key(&sym)
                    && !state.param_symbols.contains(&sym))
                .then_some(sym)
            })
            .collect();
        if !dict_syms.is_empty() {
            let zero = builder.ins().iconst(cl_types::I64, 0);
            for sym in dict_syms {
                let var = builder.declare_var(cl_types::I64);
                builder.def_var(var, zero);
                state.variables.insert(sym, (var, cl_types::I64));
                // The rebind clear keys off this set — ONLY slots this
                // predeclare created may be dict-freed at rebind. A
                // plan sym skipped here (e.g. it shadows a function
                // parameter, whose slot already exists and holds the
                // caller's value) must never reach the clear (review
                // HIGH-1 on d114b5d7).
                state.dict_loop_predeclared.insert(sym);
            }
        }
        inserted
    }

    /// Where a loop has ended: free what its predeclared `let`s last held.
    /// An enclosing loop would otherwise zero the slots, and lose one tensor
    /// for each, every time it reached this loop again.
    pub(crate) fn free_loop_lets(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        predeclared: &[nsl_ast::Symbol],
    ) {
        for &sym in predeclared {
            let Some((var, cl_types::I64)) = state.variables.get(&sym).copied() else { continue };
            state.eltls_loop_predeclared.insert(sym);
            self.eltls_clear_old_slot(builder, state, sym);
            state.eltls_loop_predeclared.remove(&sym);
            let none = builder.ins().iconst(cl_types::I64, 0);
            builder.def_var(var, none);
        }
    }

    /// Whether `value` names a local that releases what it holds, so that
    /// another name bound to it needs a reference of its own.
    pub(crate) fn names_releasing_local(
        arena: &AstArena,
        state: &FuncState,
        value: ExprId,
    ) -> bool {
        Self::bare_ident(arena, value).is_some_and(|source| {
            state.variables.contains_key(&source)
                && !state.param_symbols.contains(&source)
                && !state.non_owning_symbols.contains(&source)
                && !state.borrowed_batch_symbols.contains(&source)
                && !state.flags.in_dtype_method
                // Under linear types the binding MOVES the tensor: the
                // source gives its reference up.
                && state.ownership.lowering.is_none()
        })
    }

    /// The symbol an expression names when it is a bare identifier, through
    /// any parentheses.
    fn bare_ident(arena: &AstArena, expr: ExprId) -> Option<nsl_ast::Symbol> {
        match *arena.expr_kind(expr) {
            nsl_ast::expr::ExprKind::Ident(sym) => Some(sym),
            nsl_ast::expr::ExprKind::Paren(inner) => Self::bare_ident(arena, inner),
            _ => None,
        }
    }

    /// ELTLS (spec §6.5): clear a tensor-typed variable's old value before
    /// reassignment. Emits nsl_tensor_free on the old pointer and purges all
    /// tracking queues (new AND legacy). Skipped for initial let bindings
    /// (symbol not yet in state.variables), parameters, non-owning symbols,
    /// borrowed batch handles, and non-tensor variables.
    ///
    /// Safe while a tape records: an op holds its own reference to each value
    /// its backward reads.
    pub(crate) fn eltls_clear_old_slot(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        sym: nsl_ast::Symbol,
    ) {
        self.eltls_clear_old_slot_unless(builder, state, sym, None);
    }

    /// [`Compiler::eltls_clear_old_slot`], releasing nothing where the slot
    /// already holds `incoming`: a call that may hand back an argument of
    /// unknown type can return the very tensor the name has, with no second
    /// reference for it, as in `z = g(z)` with `g = |v| v`.
    pub(crate) fn eltls_clear_old_slot_unless(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        sym: nsl_ast::Symbol,
        incoming: Option<cranelift_codegen::ir::Value>,
    ) {
        // Dtype method bodies run on scalar-valued slots — do NOT emit
        // tensor frees on them, even if the slot type says indeterminate.
        if state.flags.in_dtype_method {
            return;
        }
        // Only act on reassignments: the symbol must already exist.
        let Some((var, cl_type)) = state.variables.get(&sym).copied() else {
            return; // initial let — slot uninitialized, use_var would be UB
        };
        if cl_type != cl_types::I64 {
            return; // non-tensor variable
        }
        if state.param_symbols.contains(&sym) {
            return; // parameter — caller owns it
        }
        if state.non_owning_symbols.contains(&sym) {
            return; // view or borrow alias
        }
        if state.borrowed_batch_symbols.contains(&sym) {
            return; // DataLoader batch handle — freed by loader teardown
        }
        if state.dataloader_symbols.contains(&sym) {
            return; // DataLoader handle itself
        }
        // Additional semantic filter: only emit free if the variable's type is
        // actually a tensor or indeterminate, OR the slot was pre-declared by
        // the loop-predeclare pass (which records the sym in
        // eltls_loop_predeclared). Values stored in I64 slots that are
        // integers, booleans, lists, or dicts should NOT be freed via
        // nsl_tensor_free — but nsl_tensor_free_if_valid handles them as
        // no-ops by probing the magic field, so loop-predeclared slots are
        // safe to unconditionally attempt the free on.
        let is_loop_predeclared = state.eltls_loop_predeclared.contains(&sym);
        if !is_loop_predeclared {
            match state.variable_types.get(&sym) {
                Some(ty) if ty.is_tensor() || ty.is_indeterminate() => {}
                _ => return,
            }
        }
        // Don't emit frees into a filled block.
        if let Some(block) = state.current_block
            && is_block_filled(builder, block)
        {
            return;
        }
        // Read the old value and free it via the safe variant that handles
        // null pointers, invalid magic, and non-tensor i64 values as no-ops.
        // This is required for loop-pre-declared slots that start at zero on
        // the first iteration, and is a safer default for reassignment
        // paths generally (a stale non-tensor would otherwise crash).
        let old_val = builder.use_var(var);
        let released = match incoming {
            Some(new) if builder.func.dfg.value_type(new) == cl_types::I64 => {
                let same = builder.ins().icmp(IntCC::Equal, old_val, new);
                let zero = builder.ins().iconst(cl_types::I64, 0);
                builder.ins().select(same, zero, old_val)
            }
            _ => old_val,
        };
        let released = self.unless_borrowed(builder, state, sym, released);
        let _ = self.compile_call_by_name(builder, "nsl_tensor_free_if_valid", &[released]);
        // Purge tracking queues so the statement/function cleanup paths don't
        // try to free this value again.
        state.cleanup.expr_ownership.remove(&old_val);
        state.cleanup.owned_temporaries.retain(|&v| v != old_val);
        state.cleanup.tensor_temporaries.retain(|&v| v != old_val);
    }

    /// Free intermediate tensor temporaries accumulated during expression compilation.
    /// `keep` is the final result value that should NOT be freed (it's owned by a variable).
    /// All other temporaries are intermediates from compound expressions (e.g. `a + b` in `a + b + c`).
    /// Free all I64-typed non-parameter local variables (potential tensors)
    /// at a function-return point. Twin of the implicit-return sweep in
    /// func.rs — until 2026-07 only the fall-off-the-end path had it, so
    /// every `let`-bound tensor local in a function ending with an explicit
    /// `return <expr>` leaked its final reference (`mse_loss`'s `diff`, the
    /// residual-block `f`, the loop-carried `h` — the tape-mode per-step
    /// leak AND the @no_grad inference leak were this hole).
    ///
    /// Safe against the returned value aliasing a swept variable: the
    /// Return arm retains BorrowedFromVar/Unknown returns before calling
    /// this, so the variable's own free leaves the returned reference
    /// intact. `nsl_tensor_free_if_valid` skips non-tensor pointers and
    /// already-poisoned boxes, so aliased vars double-swept in sequence
    /// are no-ops on the second hit.
    pub(crate) fn emit_return_local_sweep(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
    ) {
        self.emit_local_sweep(builder, state, None, None);
    }

    /// Whether `expr` is a tuple literal that holds its own reference to every
    /// tensor in it, and holds nothing else that could reach a local's.
    pub(crate) fn returns_own_tuple(&self, expr: ExprId) -> bool {
        let ExprKind::TupleLiteral(items) = *self.arena.expr_kind(unparen(&self.arena, expr))
        else {
            return false;
        };
        self.arena.exprs(items).iter().all(|&item| {
            let ty = self.node_type(self.arena.expr_id(item));
            ty.is_tensor()
                || matches!(ty, Type::Int | Type::Float | Type::Bool | Type::Str)
                || matches!(ty, Type::F32 | Type::F64 | Type::Int32 | Type::Int64)
                || self.returns_own_tuple(item)
        })
    }

    /// The sweep: over `only` those names when given, and over all but
    /// `except` when a tuple is returned.
    pub(crate) fn emit_local_sweep(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        only: Option<&std::collections::HashSet<nsl_ast::Symbol>>,
        except: Option<&std::collections::HashSet<nsl_ast::Symbol>>,
    ) {
        // Name order: this sweep is a call per variable, and its order
        // is the function's text (see `variables_in_name_order`).
        let locals: Vec<_> = self
            .variables_in_name_order(state)
            .into_iter()
            .filter(|sym| only.is_none_or(|only| only.contains(sym)))
            .filter(|sym| !state.param_symbols.contains(sym))
            .filter(|sym| !state.non_owning_symbols.contains(sym))
            .filter(|sym| except.is_none_or(|names| !names.contains(sym)))
            // Semantic-type filter: only tensor (or indeterminate) locals.
            // free_if_valid's pointer probes are NOT sufficient for plain
            // integers — a large 8-aligned int (e.g. a byte count from
            // gpu_peak_bytes()) passes the null/low/alignment checks and the
            // magic probe DEREFERENCES it, segfaulting on unmapped memory.
            .filter(|sym| {
                // A function that returns a tuple releases only what is
                // known to be a tensor.
                matches!(state.variable_types.get(sym),
                         Some(ty) if ty.is_tensor() || (except.is_none() && ty.is_indeterminate()))
            })
            .filter_map(|sym| {
                let (var, cl_type) = state.variables[&sym];
                if cl_type == cl_types::I64 {
                    Some((sym, var))
                } else {
                    None
                }
            })
            .collect();
        for (sym, var) in locals {
            let val = builder.use_var(var);
            let val = self.unless_borrowed(builder, state, sym, val);
            let _ = self.compile_call_by_name(builder, "nsl_tensor_free_if_valid", &[val]);
        }

        // Dict-local pass (the aggregate-lifetime gap, 2026-07-28). A
        // tensor-valued dict local owns its stored tensors outright — every
        // read CLONES (compile_subscript's Dict arm), so no borrow of a
        // stored tensor exists anywhere and freeing the dict with its
        // values cannot free anything reachable. Only symbols the
        // conservative usage scan admitted are freed here (single top-level
        // call binding — so the slot dominates every return that can see it
        // in `state.variables` — subscript reads only, never
        // returned/passed/stored-into); see dict_lifetime.rs for the veto
        // rules. An unscanned body has an empty set: status quo, the dict
        // strands (leak, not crash).
        // Not where a tuple is returned: it may hold a string the dict owns.
        let dict_locals: Vec<_> = self
            .variables_in_name_order(state)
            .into_iter()
            .filter(|_| except.is_none())
            .filter(|sym| only.is_none_or(|only| only.contains(sym)))
            .filter(|sym| state.sweepable_dict_locals.contains(sym))
            .filter(|sym| !state.param_symbols.contains(sym))
            .filter_map(|sym| {
                let (var, cl_type) = state.variables[&sym];
                if cl_type == cl_types::I64 {
                    Some(var)
                } else {
                    None
                }
            })
            .collect();
        for var in dict_locals {
            let val = builder.use_var(var);
            let _ =
                self.compile_call_by_name(builder, "nsl_dict_free_tensor_values", &[val]);
        }
    }

    pub(crate) fn free_tensor_temporaries(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        keep: Option<Value>,
    ) {
        // Drain only the temporaries registered ABOVE the innermost loop-scope
        // mark. A `mem::take` of the whole list here stole entries that a loop
        // CONDITION / for-ITERABLE registered before `temp_scope_stack` pushed
        // its mark: the first body statement drained them (emitting their
        // frees INSIDE the body = once per iteration), left `scope_start`
        // pointing past the now-empty list, and the loop-exit cleanups'
        // `[scope_start..]` slices panicked at compile time — a pre-existing
        // ICE (method-form condition temps hit it on main) made trivially
        // reachable once nested-arg tracking covered every dispatch arm
        // (review HIGH on 3b7f085f, red-proven with a 6-line while loop).
        // Below-mark entries stay listed; the loop statement's own
        // statement-end cleanup frees the final condition evaluation's temp
        // after the loop exits.
        let start = state
            .cleanup
            .temp_scope_stack
            .last()
            .copied()
            .unwrap_or(0)
            .max(state.cleanup.temp_floor)
            .min(state.cleanup.tensor_temporaries.len());
        let temps = state.cleanup.tensor_temporaries.split_off(start);
        // Tape ID identity: intermediates can now be safely freed during tape recording
        // because TapeOps use monotonic tape_ids as identity keys (not raw pointers).
        for temp in &temps {
            if Some(*temp) == keep {
                continue;
            }
            // Emit nsl_tensor_free(temp) — but only if block is not already filled
            if let Some(block) = state.current_block
                && is_block_filled(builder, block)
            {
                break;
            }
            let _ = self.compile_call_by_name(builder, "nsl_tensor_free", &[*temp]);
        }
    }

    /// Before a `return` from inside loops: free the temporaries of the loop
    /// statements themselves, such as the tensor a `for` walks. They stay
    /// listed, for the path that leaves each loop normally.
    fn free_enclosing_loop_temporaries(&mut self, builder: &mut FunctionBuilder, state: &FuncState) {
        for temp in state.cleanup.tensor_temporaries.clone() {
            let _ = self.compile_call_by_name(builder, "nsl_tensor_free", &[temp]);
        }
        for (list, strs) in state.cleanup.loop_containers.clone() {
            let _ = self.free_loop_list(builder, list, strs);
        }
    }

    /// Free the tensor temporaries a loop CONDITION registered during one
    /// evaluation, inside the block that evaluates it (the loop header),
    /// and drain them from `tensor_temporaries` so the loop statement's
    /// end-of-statement cleanup does not free them a second time.
    ///
    /// `base` is the list length snapshotted immediately before the
    /// condition compiled — everything at or above it was registered by
    /// this evaluation. `keep` is the condition's own result value
    /// (while-let binds it into the body; excluded defensively — a
    /// tracked keep would otherwise become freed-then-read).
    ///
    /// Emitting the frees in the HEADER is what makes this per-iteration:
    /// the header re-executes before every body entry AND before the
    /// exit branch, so the final evaluation's temps are freed exactly
    /// once too. Entries BELOW `base` (an outer statement's temps) stay
    /// listed and untouched.
    pub(crate) fn free_condition_temporaries(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        base: usize,
        keep: Value,
    ) {
        let base = base.min(state.cleanup.tensor_temporaries.len());
        let temps = state.cleanup.tensor_temporaries.split_off(base);
        for temp in &temps {
            if *temp == keep {
                continue;
            }
            if let Some(block) = state.current_block
                && is_block_filled(builder, block)
            {
                break;
            }
            let _ = self.compile_call_by_name(builder, "nsl_tensor_free", &[*temp]);
        }
    }

    /// M38b: Free linear tensors that were consumed during the current statement.
    /// Called after `free_tensor_temporaries` at each statement boundary.
    /// `keep` is the value being assigned to a variable (should NOT be freed).
    ///
    /// Only active when `state.ownership.lowering.is_some()` — the pending list
    /// is empty otherwise so the loop is a no-op.
    pub(crate) fn free_linear_consumes(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        keep: Option<Value>,
    ) {
        if state.ownership.linear_consume_pending.is_empty() {
            return;
        }
        // Don't free inside tape-recorded regions — backward needs the data alive.
        // Tape ID identity: linear consumes can now be freed during tape recording.
        let pending = std::mem::take(&mut state.ownership.linear_consume_pending);
        for val in &pending {
            if Some(*val) == keep {
                continue;
            }
            if let Some(block) = state.current_block
                && is_block_filled(builder, block)
            {
                break;
            }
            let _ = self.compile_call_by_name(builder, "nsl_tensor_free", &[*val]);
        }
    }

    /// Emit nsl_tensor_free calls for all tensor temporaries accumulated since the
    /// current loop scope started. Used at break/continue points.
    /// CRITICAL: Does NOT truncate tensor_temporaries — that only happens at natural scope exit.
    fn emit_loop_scope_cleanup(&mut self, builder: &mut FunctionBuilder, state: &mut FuncState) {
        if let Some(&scope_start) = state.cleanup.temp_scope_stack.last() {
            // Clamp defensively: the statement-end drain above now preserves
            // below-mark entries, but a stale mark must degrade to a no-op,
            // never a slice panic.
            let scope_start = scope_start.min(state.cleanup.tensor_temporaries.len());
            for &temp in &state.cleanup.tensor_temporaries[scope_start..] {
                if let Some(block) = state.current_block
                    && is_block_filled(builder, block)
                {
                    break;
                }
                let _ = self.compile_call_by_name(builder, "nsl_tensor_free", &[temp]);
            }
        }
    }

    /// Emit cleanup AND truncate temporaries at natural loop exit.
    pub(crate) fn cleanup_loop_scope(&mut self, builder: &mut FunctionBuilder, state: &mut FuncState) {
        if let Some(scope_start) = state.cleanup.temp_scope_stack.pop() {
            // Clamp defensively — see emit_loop_scope_cleanup.
            let scope_start = scope_start.min(state.cleanup.tensor_temporaries.len());
            for &temp in &state.cleanup.tensor_temporaries[scope_start..] {
                if let Some(block) = state.current_block
                    && is_block_filled(builder, block)
                {
                    break;
                }
                let _ = self.compile_call_by_name(builder, "nsl_tensor_free", &[temp]);
            }
            state.cleanup.tensor_temporaries.truncate(scope_start);
        }
    }

    fn cleanup_active_loop_batches(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
    ) {
        for &batch_var in state.cleanup.active_batch_vars.iter().rev() {
            if let Some(block) = state.current_block
                && is_block_filled(builder, block)
            {
                break;
            }
            let batch_ptr = builder.use_var(batch_var);
            let _ = self.compile_call_by_name(builder, "nsl_dict_free_tensor_values", &[batch_ptr]);
        }
        for loop_ctx in state.loop_stack.iter().rev() {
            let Some(batch_var) = loop_ctx.batch_var else {
                continue;
            };
            if let Some(block) = state.current_block
                && is_block_filled(builder, block)
            {
                break;
            }
            let batch_ptr = builder.use_var(batch_var);
            let _ = self.compile_call_by_name(builder, "nsl_dict_free_tensor_values", &[batch_ptr]);
        }
    }

    /// Emit nsl_dataloader_stop + nsl_dataloader_free for all DataLoaders
    /// created in this scope. Called before function returns to prevent
    /// thread leaks and resource leaks.
    pub(crate) fn teardown_dataloaders(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
    ) {
        let loaders = std::mem::take(&mut state.cleanup.dataloader_vars);
        for dl in &loaders {
            if let Some(block) = state.current_block
                && is_block_filled(builder, block)
            {
                break;
            }
            let _ = self.compile_call_by_name(builder, "nsl_dataloader_stop", &[*dl]);
            let _ = self.compile_call_by_name(builder, "nsl_dataloader_free", &[*dl]);
        }
    }

    pub(crate) fn expr_is_dataloader_handle(&self, state: &FuncState, expr: ExprId) -> bool {
        match *self.arena.expr_kind(expr) {
            ExprKind::Call { callee, .. } => {
                if let ExprKind::Ident(fn_sym) = *self.arena.expr_kind(callee) {
                    let name = self.resolve_sym(fn_sym);
                    matches!(name, "DataLoader" | "TensorLoader")
                        && !self.registry.functions.contains_key(name)
                } else {
                    false
                }
            }
            ExprKind::Ident(sym) => state.dataloader_symbols.contains(&sym),
            ExprKind::Paren(inner) => self.expr_is_dataloader_handle(state, inner),
            ExprKind::BlockExpr(block) => self
                .arena
                .stmts(block.stmts)
                .last()
                .is_some_and(|&stmt| {
                    matches!(
                        *self.arena.stmt_kind(stmt),
                        StmtKind::Expr(expr) if self.expr_is_dataloader_handle(state, expr)
                    )
                }),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.expr_is_dataloader_handle(state, then_expr)
                    && self.expr_is_dataloader_handle(state, else_expr)
            }
            _ => false,
        }
    }

    pub(crate) fn expr_is_borrowed_batch_handle(&self, state: &FuncState, expr: ExprId) -> bool {
        match *self.arena.expr_kind(expr) {
            ExprKind::Ident(sym) => state.borrowed_batch_symbols.contains(&sym),
            ExprKind::Paren(inner) => self.expr_is_borrowed_batch_handle(state, inner),
            ExprKind::BlockExpr(block) => self
                .arena
                .stmts(block.stmts)
                .last()
                .is_some_and(|&stmt| {
                    matches!(
                        *self.arena.stmt_kind(stmt),
                        StmtKind::Expr(expr) if self.expr_is_borrowed_batch_handle(state, expr)
                    )
                }),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.expr_is_borrowed_batch_handle(state, then_expr)
                    && self.expr_is_borrowed_batch_handle(state, else_expr)
            }
            _ => false,
        }
    }

    /// Check if an iterable expression is a real DataLoader handle.
    pub(crate) fn is_dataloader_iterable(&self, state: &FuncState, iterable: ExprId) -> bool {
        self.expr_is_dataloader_handle(state, iterable)
    }

    /// Emit a `zeros_like` allocation for ONE optimizer-moment buffer (m or
    /// v), honoring the offload / CPDT-precision variants. `precision_list` is
    /// the per-param dtype-code list for THIS moment when a precision plan is
    /// active (`None` = verbatim f32). Factored out of the optimizer-state
    /// init loop so the D3-v2 owner-gated (ZeRO-1 shard) path can reuse the
    /// exact same allocation logic inside its owned branch.
    pub(crate) fn emit_moment_zeros_like(
        &mut self,
        builder: &mut FunctionBuilder,
        param_i: Value,
        idx: Value,
        precision_list: Option<Value>,
        offload: bool,
    ) -> Result<Value, CodegenError> {
        let buf = if offload {
            if let Some(code_list) = precision_list {
                // P0.3 composition: HOST-resident state at the planned
                // reduced-precision dtype.
                let code = self.compile_call_by_name(builder, "nsl_list_get", &[code_list, idx])?;
                self.compile_call_by_name(
                    builder,
                    "nsl_tensor_zeros_like_host_dtype",
                    &[param_i, code],
                )?
            } else {
                // Offload-only: HOST-resident f32 state.
                self.compile_call_by_name(builder, "nsl_tensor_zeros_like_host_f32", &[param_i])?
            }
        } else if let Some(code_list) = precision_list {
            let code = self.compile_call_by_name(builder, "nsl_list_get", &[code_list, idx])?;
            self.compile_call_by_name(builder, "nsl_tensor_zeros_like_dtype", &[param_i, code])?
        } else {
            self.compile_call_by_name(builder, "nsl_tensor_zeros_like", &[param_i])?
        };
        Ok(buf)
    }

    /// D3 v2 (ZeRO-1): emit an owner-gated optimizer-moment allocation. When
    /// this rank owns `idx` (owner = idx % world_size, decided at RUNTIME by
    /// nsl_zero_owns_param — the same predicate the update gate uses) it
    /// allocates the real zeros_like buffer and records its element count
    /// (nsl_zero_note_optim_alloc → the G3 memory-shrink gate); otherwise it
    /// allocates NOTHING and yields a null (0) placeholder. Returns the value
    /// to push into the moment list — real or null — keeping the list
    /// length==num_params and global-index-addressable. Non-owned nulls are
    /// never dereferenced (m/v are read only inside the owner-gated update
    /// branch; the free loop is null-safe).
    pub(crate) fn emit_owner_gated_moment(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        param_i: Value,
        idx: Value,
        precision_list: Option<Value>,
        offload: bool,
    ) -> Result<Value, CodegenError> {
        let owns = self.compile_call_by_name(builder, "nsl_zero_owns_param", &[idx])?;
        let one = builder.ins().iconst(cl_types::I64, 1);
        let owned = builder.ins().icmp(IntCC::Equal, owns, one);
        let alloc_b = builder.create_block();
        let skip_b = builder.create_block();
        let merge_b = builder.create_block();
        builder.append_block_param(merge_b, cl_types::I64);
        builder.ins().brif(owned, alloc_b, &[], skip_b, &[]);

        // Owned: allocate the real moment buffer and record its elements.
        builder.switch_to_block(alloc_b);
        builder.seal_block(alloc_b);
        state.current_block = Some(alloc_b);
        let real = self.emit_moment_zeros_like(builder, param_i, idx, precision_list, offload)?;
        self.compile_call_by_name(builder, "nsl_zero_note_optim_alloc", &[real])?;
        builder.ins().jump(merge_b, &[BlockArg::Value(real)]);

        // Non-owner: allocate nothing — push a null (0) placeholder.
        builder.switch_to_block(skip_b);
        builder.seal_block(skip_b);
        state.current_block = Some(skip_b);
        let null = builder.ins().iconst(cl_types::I64, 0);
        builder.ins().jump(merge_b, &[BlockArg::Value(null)]);

        // Merge — both predecessors connected, safe to seal.
        builder.switch_to_block(merge_b);
        builder.seal_block(merge_b);
        state.current_block = Some(merge_b);
        Ok(builder.block_params(merge_b)[0])
    }

    /// Item C: one slot's moment allocation under the ZeRO-3 deferred fill.
    /// Shared by m and v so the two can never drift into different sharding
    /// decisions for the same parameter.
    fn emit_filled_moment(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        mode: MomentFill,
        param_i: Value,
        idx: Value,
        precision_list: Option<Value>,
        offload: bool,
    ) -> Result<Value, CodegenError> {
        Ok(match mode {
            // Elementwise: every rank holds a persistent 1/ws SLICE and
            // steps it, so there is no owner gate — the runtime sizes the
            // buffer from the carved shard and notes its own elements.
            MomentFill::Elementwise => self.compile_call_by_name(
                builder,
                "nsl_zero3_alloc_elem_moment",
                &[param_i, idx],
            )?,
            // Tensor-granular sharded: the SAME owner gate stages 1/2 ship,
            // reused verbatim — one rank allocates the full moment, the
            // rest carry the established null placeholder.
            MomentFill::OwnerGated => {
                self.emit_owner_gated_moment(builder, state, param_i, idx, precision_list, offload)?
            }
            // Replicated (tied / view-rooted / epilogue params): every rank
            // updates these from all-reduced gradients, so every rank needs
            // full m/v. Deliberately NOT noted against `optim_elems` — see
            // that counter's doc for why counting them would break the
            // `r0 + r1 == full` partition identity.
            //
            // It IS noted against the replica counter. Before that counter
            // existed this arm was invisible to every instrument in the tree:
            // the partition assertion the ZeRO-3 gates rest on stayed green
            // for an arbitrarily large replicated remainder, because `Full`
            // dropped out of BOTH sides of the identity. The epilogue set is
            // not a corner case — it is every parameter with no `blocks.N`
            // key, i.e. embedding / final norm / LM head.
            MomentFill::Full => {
                let real =
                    self.emit_moment_zeros_like(builder, param_i, idx, precision_list, offload)?;
                self.compile_call_by_name(
                    builder,
                    "nsl_zero_note_replicated_optim_alloc",
                    &[real],
                )?;
                real
            }
        })
    }

    /// Item C: fill the ZeRO-3 moment lists that section 4 left null.
    ///
    /// Emitted ONCE, inline at the WINDOW register belt — not the
    /// pre-forward belt, which is guarded by `if let Some(ws_fwd_plan)` and
    /// would make this loop silently vacuous when that plan is None (the
    /// PR #482 failure mode). It is a compile-time loop over EVERY parameter
    /// index, not over `wsplan.register_idxs`: replicated and
    /// tensor-granular params are not in the streamed register set but
    /// still need their moments.
    ///
    /// The whole fill is behind ONE runtime latch (`latch[0] == 0`), not a
    /// per-slot `state_list_1[idx] == 0` test: a non-owner's tensor-granular
    /// slot is legitimately null forever, so a per-slot guard would never
    /// latch and would re-run the owner gate for ~(ws-1)/ws of the sharded
    /// set on every optimizer step, inside the hot window region. One pass
    /// covers every slot, so one flag is equally correct and free after the
    /// first window.
    ///
    /// The alloc-surface bracket is re-opened here because setup's bracket
    /// only wraps section 4; without it the moment bytes land on whatever
    /// surface the step body left current (Activations) and
    /// `mem_accounting_gpu_gate`'s attribution is silently wrong. The pool
    /// bracket matters just as much: the step body runs on the TRANSIENT
    /// pool, whose segments are drained at end of step — moments must be
    /// Persistent or they would be handed back under the optimizer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_deferred_moment_fill(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        modes: &[MomentFill],
        param_list: Value,
        state_list_1: Value,
        state_list_2: Value,
        num_state_buffers: usize,
        m_codes: Option<Value>,
        v_codes: Option<Value>,
        muon_v_gate: Option<Value>,
        offload: bool,
        latch: Value,
    ) -> Result<(), CodegenError> {
        if m_codes.is_some() && modes.contains(&MomentFill::Elementwise) {
            // deferral-must-refuse: the elementwise slice allocator sizes
            // from the carve and hands back θ's own dtype — it has no
            // reduced-precision arm. Today this is unreachable (CPDT and
            // muon-state-bf16 are both refused alongside --zero-elementwise),
            // so refuse loudly instead of silently ignoring the plan.
            return Err(CodegenError::new(
                "--zero-elementwise does not compose with a per-parameter \
                 moment-precision plan: the elementwise slice moment is \
                 allocated at the parameter's own dtype. Drop one",
            ));
        }

        let slot0 = builder.ins().iconst(cl_types::I64, 0);
        let done = self.compile_call_by_name(builder, "nsl_list_get", &[latch, slot0])?;
        let first_window = builder.ins().icmp_imm_s(IntCC::Equal, done, 0);
        let fill_b = builder.create_block();
        let after_b = builder.create_block();
        builder.ins().brif(first_window, fill_b, &[], after_b, &[]);
        builder.switch_to_block(fill_b);
        builder.seal_block(fill_b);
        state.current_block = Some(fill_b);

        // The step body runs on the TRANSIENT pool (set at its top, flipped
        // back to Persistent at its bottom) and the allocator DRAINS
        // transient segments at end of step. Optimizer moments must outlive
        // every step, so flip to Persistent for the fill and back after —
        // there is no get/set for the pool, and this site is only ever
        // reached from inside that transient region.
        self.compile_call_by_name(builder, "nsl_gpu_set_persistent_pool", &[])?;
        let surface_prev = self.compile_call_by_name(builder, "nsl_gpu_get_alloc_surface", &[])?;
        for (i, &mode) in modes.iter().enumerate() {
            let idx = builder.ins().iconst(cl_types::I64, i as i64);
            let param_i = self.compile_call_by_name(builder, "nsl_list_get", &[param_list, idx])?;

            let s_m = builder.ins().iconst(cl_types::I8, SURFACE_OPTIM_M);
            self.compile_call_by_name(builder, "nsl_gpu_set_alloc_surface", &[s_m])?;
            let m_buf =
                self.emit_filled_moment(builder, state, mode, param_i, idx, m_codes, offload)?;
            self.compile_call_by_name(builder, "nsl_list_set", &[state_list_1, idx, m_buf])?;

            if num_state_buffers >= 2 {
                let s_v = builder.ins().iconst(cl_types::I8, SURFACE_OPTIM_V);
                self.compile_call_by_name(builder, "nsl_gpu_set_alloc_surface", &[s_v])?;
                let v_buf = if let Some(route_list) = muon_v_gate {
                    // P1 Muon item 9, carried onto the deferred path: v (the
                    // AdamW second moment) is UNREAD on the Muon route, so
                    // route-gate it here exactly as section 4 does for the
                    // non-zero3 case. The route gate wraps the sharding gate
                    // — a Muon-routed param allocates no v on ANY rank, and
                    // an AdamW-routed one still allocates only its share.
                    let routed =
                        self.emit_muon_route_predicate(builder, route_list, idx, param_i)?;
                    let needs_v = builder.ins().icmp_imm_s(IntCC::Equal, routed, 0);
                    let alloc_b = builder.create_block();
                    let skip_b = builder.create_block();
                    let merge_b = builder.create_block();
                    builder.append_block_param(merge_b, cl_types::I64);
                    builder.ins().brif(needs_v, alloc_b, &[], skip_b, &[]);

                    builder.switch_to_block(alloc_b);
                    builder.seal_block(alloc_b);
                    state.current_block = Some(alloc_b);
                    let real = self.emit_filled_moment(
                        builder, state, mode, param_i, idx, v_codes, offload,
                    )?;
                    builder.ins().jump(merge_b, &[BlockArg::Value(real)]);

                    builder.switch_to_block(skip_b);
                    builder.seal_block(skip_b);
                    state.current_block = Some(skip_b);
                    let null_v = builder.ins().iconst(cl_types::I64, 0);
                    builder.ins().jump(merge_b, &[BlockArg::Value(null_v)]);

                    builder.switch_to_block(merge_b);
                    builder.seal_block(merge_b);
                    state.current_block = Some(merge_b);
                    builder.block_params(merge_b)[0]
                } else {
                    self.emit_filled_moment(builder, state, mode, param_i, idx, v_codes, offload)?
                };
                self.compile_call_by_name(builder, "nsl_list_set", &[state_list_2, idx, v_buf])?;
            }
        }
        self.compile_call_by_name(builder, "nsl_gpu_set_alloc_surface", &[surface_prev])?;
        self.compile_call_by_name(builder, "nsl_gpu_set_transient_pool", &[])?;
        let one = builder.ins().iconst(cl_types::I64, 1);
        self.compile_call_by_name(builder, "nsl_list_set", &[latch, slot0, one])?;
        builder.ins().jump(after_b, &[]);

        builder.switch_to_block(after_b);
        builder.seal_block(after_b);
        state.current_block = Some(after_b);
        Ok(())
    }

    /// THE Muon-route predicate: `route_flag == 0 && runtime_rank == 2` —
    /// the one definition of "this parameter is stepped by Muon's matrix
    /// path". Item 8 (dispatcher unification): this rule was previously
    /// hand-spelled at three emission sites (batch-skip, resident-momentum,
    /// v-allocation — the last as its own De Morgan inverse) plus twice in
    /// the runtime, with a comment at each pleading that they stay equal.
    ///
    /// It must mirror, EXACTLY:
    ///   - `nsl_muon_step_batch`'s filter (muon_batch.rs): `route != 0` →
    ///     skip, `ndim != 2` → skip, and every LATER exit (device / dtype /
    ///     contiguity / empty matrix) is an ABORT, never a skip. That
    ///     asymmetry is load-bearing: a graceful `continue` added past the
    ///     first two tests would silently DROP params the batch-skip site
    ///     already jumped over. `muon_route_contract_drift` pins both sides.
    ///   - the stdlib branch (`stdlib/nsl/optim/muon.nsl`:
    ///     `adamw_route > 0.5 or len(s) != 2`).
    ///
    /// Callers needing the negation (v-allocation) invert the returned
    /// value (`icmp_imm == 0`) rather than re-deriving the inverse.
    pub(crate) fn emit_muon_route_and_rank2(
        &mut self,
        builder: &mut FunctionBuilder,
        is_muon: Value,
        param: Value,
    ) -> Result<Value, CodegenError> {
        let ndim = self.compile_call_by_name(builder, "nsl_tensor_ndim", &[param])?;
        let two_c = builder.ins().iconst(cl_types::I64, 2);
        let is_rank2 = builder.ins().icmp(IntCC::Equal, ndim, two_c);
        Ok(builder.ins().band(is_muon, is_rank2))
    }

    pub(crate) fn emit_muon_route_predicate(
        &mut self,
        builder: &mut FunctionBuilder,
        route_list: Value,
        idx: Value,
        param: Value,
    ) -> Result<Value, CodegenError> {
        let flag_i = self.compile_call_by_name(builder, "nsl_list_get", &[route_list, idx])?;
        let ndim = self.compile_call_by_name(builder, "nsl_tensor_ndim", &[param])?;
        let zero_c = builder.ins().iconst(cl_types::I64, 0);
        let two_c = builder.ins().iconst(cl_types::I64, 2);
        let is_muon = builder.ins().icmp(IntCC::Equal, flag_i, zero_c);
        let is_r2 = builder.ins().icmp(IntCC::Equal, ndim, two_c);
        Ok(builder.ins().band(is_muon, is_r2))
    }

    /// Item 8: emit ONE batched fused-AdamW launch over the FullBuffer
    /// parameter list — the whole list normally, this rank's OWNER SUBSET
    /// under `--zero-stage 1/2`.
    ///
    /// Both Phase-B forks (clipped and unclipped) call this so the ZeRO
    /// decision cannot drift between them; they differ only in `mp_scale`
    /// (the clip factor, folded into the kernel's `m_partial` read, vs 1.0).
    ///
    /// Under ZeRO the subset is not an optimization, it is the correctness
    /// condition: a non-owned parameter's moment buffers are NULL
    /// placeholders (`emit_owner_gated_moment` allocates nothing for
    /// non-owners), so the batched launcher must never be handed one — and
    /// `nsl_zero_owned_step_indices` also performs the non-owner
    /// `m_partial` zero that the per-param loop's skip arm used to do.
    /// Handing the launcher only owners leaves its null assert intact as a
    /// belt rather than something to relax.
    ///
    /// **`owner_gated_moments` is the STAGES-1/2 predicate, not "ZeRO is
    /// on".** That is the whole invariant: the subset is valid exactly when
    /// every parameter's moments were owner-gated, which is true for stages
    /// 1/2 and for no other configuration. The old `&& !zero_enabled`
    /// exclusion was safe under `>= 1` only because it disabled batching for
    /// EVERY stage; narrowing the exclusion without narrowing the predicate
    /// is what opened the gap.
    ///
    /// **Stage 3 is not a third value of this boolean — it has no correct
    /// value.** Item C made stage-3 moments per-parameter: the deferred fill
    /// (`emit_deferred_moment_fill`, see the note at the allocation site)
    /// picks `MomentFill::Elementwise` (a 1/ws SLICE), `OwnerGated` (NULL on
    /// non-owners) or `Full` (replicated — tied / view-rooted / epilogue
    /// params every rank must step) per entry. `nsl_zero_owned_step_indices`
    /// describes none of those three, so `true` would skip the replicated
    /// params on non-owner ranks — the very freeze this paragraph used to
    /// warn about — while `false` hands the launcher the null placeholders
    /// its own assert exists to reject. The invariant for stage 3 is
    /// therefore "must not reach this launcher at all", not "must be
    /// correctly parameterised".
    ///
    /// That is structural, not incidental: stage 3 is refused unless
    /// `csla_active` (and `--weight-stream`, itself requiring
    /// `--layerwise-accum`), and both call sites sit in the `!csla_active`
    /// sub-arm — the SAME local, so `stage 3 => csla_active => short-circuit`
    /// is one implication, not a coincidence of two guards. The CSLA
    /// in-window batched arm is independently gated on
    /// `zero3.is_none() && zero3_elem.is_none()`. Verified by construction:
    /// a hard refusal planted at the top of this function never fires under
    /// any shipped stage-3 configuration.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_fused_multi_launch(
        &mut self,
        builder: &mut FunctionBuilder,
        owner_gated_moments: bool,
        num_params_val: Value,
        lists: (Value, Value, Value, Value),
        sc: &crate::stmt_fase::FusedAdamwScalars,
        // Live learning rate — see `fase_emit_final_step`. `sc.lr` is the
        // plan's base rate and folding it here discards the schedule.
        lr_runtime: Value,
        bc: (Value, Value),
        groups: (Value, Value),
        mp_scale: Value,
        // Leave the accumulators in place and mark them fresh
        // (`nsl_runtime::accum_fresh`, admitted by `accum_keep_mp_admitted`).
        keep_mp: bool,
    ) -> Result<(), CodegenError> {
        let (param_list, state_list_1, state_list_2, accum) = lists;
        if keep_mp && owner_gated_moments {
            return Err(CodegenError::new(
                "internal: the fresh-accumulator step was admitted under ZeRO, whose owner-subset \
                 launch and non-owner zeroing it does not cover",
            ));
        }
        let lr_v = lr_runtime;
        let b1_v = builder.ins().f64const(sc.beta1);
        let omb1_v = builder.ins().f64const(sc.one_minus_beta1);
        let b2_v = builder.ins().f64const(sc.beta2);
        let omb2_v = builder.ins().f64const(sc.one_minus_beta2);
        let eps_v = builder.ins().f64const(sc.eps);
        let wd_v = builder.ins().f64const(sc.wd);

        if owner_gated_moments {
            let il = self.compile_call_by_name(
                builder,
                "nsl_zero_owned_step_indices",
                &[accum, num_params_val],
            )?;
            self.compile_call_by_name(
                builder,
                "nsl_fase_fused_adamw_step_multi_idx",
                &[
                    param_list,
                    state_list_1,
                    state_list_2,
                    accum,
                    il,
                    lr_v,
                    b1_v,
                    omb1_v,
                    b2_v,
                    omb2_v,
                    eps_v,
                    wd_v,
                    bc.0,
                    bc.1,
                    // Parameter-group arguments stay ORIGINAL-position
                    // indexed; the subset launcher documents that it resolves
                    // λ by the caller's numbering, which is why the exempt
                    // list is passed unfiltered alongside a filtered index
                    // list.
                    groups.0,
                    groups.1,
                    mp_scale,
                ],
            )?;
            self.compile_call_by_name(builder, "nsl_list_free", &[il])?;
        } else {
            self.compile_call_by_name(
                builder,
                if keep_mp {
                    "nsl_fase_fused_adamw_step_multi_keep_mp"
                } else {
                    "nsl_fase_fused_adamw_step_multi"
                },
                &[
                    param_list,
                    state_list_1,
                    state_list_2,
                    accum,
                    lr_v,
                    b1_v,
                    omb1_v,
                    b2_v,
                    omb2_v,
                    eps_v,
                    wd_v,
                    bc.0,
                    bc.1,
                    groups.0,
                    groups.1,
                    mp_scale,
                ],
            )?;
            if keep_mp {
                self.compile_call_by_name(builder, "nsl_accum_mark_fresh", &[accum])?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_clip_and_adamw_multi_launch(
        &mut self,
        builder: &mut FunctionBuilder,
        lists: (Value, Value, Value, Value),
        sc: &crate::stmt_fase::FusedAdamwScalars,
        lr: Value,
        bcs: (Value, Value),
        exempt: (Value, Value),
        max_norm: Value,
        keep_mp: bool,
    ) -> Result<(), CodegenError> {
        let (param_list, state_list_1, state_list_2, accum) = lists;
        let (bc1_inv, bc2_inv) = bcs;
        let (exempt_list, exempt_nr2) = exempt;
        let b1 = builder.ins().f64const(sc.beta1);
        let omb1 = builder.ins().f64const(sc.one_minus_beta1);
        let b2 = builder.ins().f64const(sc.beta2);
        let omb2 = builder.ins().f64const(sc.one_minus_beta2);
        let eps = builder.ins().f64const(sc.eps);
        let wd = builder.ins().f64const(sc.wd);
        let keep_v = builder.ins().iconst(cl_types::I64, i64::from(keep_mp));
        let args = [
            param_list,
            state_list_1,
            state_list_2,
            accum,
            lr,
            b1,
            omb1,
            b2,
            omb2,
            eps,
            wd,
            bc1_inv,
            bc2_inv,
            exempt_list,
            exempt_nr2,
            max_norm,
            keep_v,
        ];
        self.compile_call_by_name(builder, "nsl_fase_clip_and_adamw_step_multi", &args)?;
        if keep_mp {
            self.compile_call_by_name(builder, "nsl_accum_mark_fresh", &[accum])?;
        }
        Ok(())
    }

    /// Item 12: how a train-loop callback body touches the streamed model θ.
    /// Under `--weight-stream` params are EVICTED (`t.data == null`) when a
    /// callback runs, so a model-field read launches on a null pointer (the
    /// #395 crash). This drives a scoped `upload_all` / `reevict_all` bracket
    /// around any body that references the model, turning the runtime crash
    /// into a compile-time-inserted residency window.
    fn analyze_callback_model_touch(
        &self,
        block: &Block,
        model_sym: nsl_ast::Symbol,
    ) -> CallbackModelTouch {
        let mut acc = CallbackModelTouch::default();
        for &stmt in self.arena.stmts(block.stmts) {
            self.walk_stmt_model_touch(stmt, model_sym, &mut acc);
        }
        // The walker above classifies reads and writes, but it walks only the
        // statement and expression kinds it names: a model read inside a
        // conditional expression, a comprehension, a lambda or a subscript,
        // or through an alias of the model bound before the block, escapes
        // it, and the body then runs without the residency bracket. The
        // conservative scan finds those; what the walker could not classify
        // is bracketed with writeback (always safe: an unmutated parameter
        // writes back its own bytes).
        if !acc.touches
            && let Some(path) = self.callback_references_model(block, model_sym, false)
        {
            acc.touches = true;
            acc.may_write = true;
            acc.first_path = Some(path);
        }
        acc
    }

    fn callback_references_model(
        &self,
        block: &Block,
        model_sym: nsl_ast::Symbol,
        exempt_model_save: bool,
    ) -> Option<String> {
        use nsl_ast::expr::ExprKind as E;
        use nsl_ast::visitor::{Visitor, walk_expr, walk_stmt};

        struct Scan<'a> {
            is_model: &'a dyn Fn(ExprId) -> bool,
            describe: &'a dyn Fn(ExprId) -> String,
            is_model_save: &'a dyn Fn(nsl_ast::Symbol) -> bool,
            exempt_model_save: bool,
            found: Option<String>,
        }
        impl Visitor for Scan<'_> {
            fn visit_stmt(&mut self, arena: &AstArena, s: StmtId) {
                if self.found.is_some() {
                    return;
                }
                if matches!(
                    *arena.stmt_kind(s),
                    StmtKind::QuantBlock(_) | StmtKind::ServeBlock(_) | StmtKind::DatatypeDef(_)
                ) {
                    // Not walked by the visitor: count it as a reference.
                    self.found = Some("a statement the analysis does not walk".to_string());
                    return;
                }
                walk_stmt(self, arena, s);
            }
            fn visit_expr(&mut self, arena: &AstArena, e: ExprId) {
                if self.found.is_some() {
                    return;
                }
                if (self.is_model)(e) {
                    self.found = Some((self.describe)(e));
                    return;
                }
                if let E::Call { callee, args } = *arena.expr_kind(e)
                    && self.exempt_model_save
                    && matches!(*arena.expr_kind(callee), E::Ident(s) if (self.is_model_save)(s))
                {
                    for (i, a) in arena.args(args).iter().enumerate() {
                        if i == 0
                            && (self.is_model)(a.value)
                            && matches!(*arena.expr_kind(a.value), E::Ident(_))
                        {
                            continue;
                        }
                        self.visit_expr(arena, a.value);
                    }
                    return;
                }
                walk_expr(self, arena, e);
            }
        }

        let is_model = |e: ExprId| {
            matches!(*self.arena.expr_kind(e), E::Ident(s) if s == model_sym)
                || matches!(self.node_type(self.arena.expr_id(e)), Type::Model { .. })
        };
        let describe = |e: ExprId| {
            self.model_access_path(e)
                .unwrap_or_else(|| self.resolve_sym(model_sym).to_string())
        };
        let is_model_save = |s: nsl_ast::Symbol| self.resolve_sym(s) == "model_save";
        let mut scan = Scan {
            is_model: &is_model,
            describe: &describe,
            is_model_save: &is_model_save,
            exempt_model_save,
            found: None,
        };
        for &stmt in self.arena.stmts(block.stmts) {
            scan.visit_stmt(&self.arena, stmt);
        }
        scan.found
    }

    pub(crate) fn callback_model_access(
        &self,
        block: &Block,
        model_sym: nsl_ast::Symbol,
    ) -> Option<String> {
        self.callback_references_model(block, model_sym, true)
    }

    fn is_inplace_mutator(name: &str) -> bool {
        matches!(name, "copy_data" | "copy_") || name.ends_with("_inplace")
    }

    /// Root identifier of an lvalue/access chain (`model.enc.w[0]` -> `model`).
    fn expr_root_ident(&self, e: ExprId) -> Option<nsl_ast::Symbol> {
        use nsl_ast::expr::ExprKind as E;
        match *self.arena.expr_kind(e) {
            E::Ident(s) => Some(s),
            E::MemberAccess { object, .. } => self.expr_root_ident(object),
            E::Subscript { object, .. } => self.expr_root_ident(object),
            E::Paren(inner) => self.expr_root_ident(inner),
            _ => None,
        }
    }

    /// Dotted path of a model-rooted member chain, for the diagnostic
    /// (`model.encoder.weight`). Best-effort — falls back to the model name.
    fn model_access_path(&self, e: ExprId) -> Option<String> {
        use nsl_ast::expr::ExprKind as E;
        match *self.arena.expr_kind(e) {
            E::Ident(s) => Some(self.resolve_sym(s).to_string()),
            E::MemberAccess { object, member } => {
                let base = self.model_access_path(object)?;
                Some(format!("{base}.{}", self.resolve_sym(member)))
            }
            E::Subscript { object, .. } => self.model_access_path(object),
            E::Paren(inner) => self.model_access_path(inner),
            _ => None,
        }
    }

    fn walk_stmt_model_touch(
        &self,
        stmt: StmtId,
        model_sym: nsl_ast::Symbol,
        acc: &mut CallbackModelTouch,
    ) {
        use nsl_ast::stmt::StmtKind as S;
        match *self.arena.stmt_kind(stmt) {
            S::Assign { target, value, .. } => {
                // A write whose lvalue is rooted at the model mutates θ.
                if self.expr_root_ident(target) == Some(model_sym) {
                    acc.touches = true;
                    acc.may_write = true;
                    if acc.first_path.is_none() {
                        acc.first_path = self.model_access_path(target);
                    }
                }
                self.walk_expr_model_touch(target, model_sym, acc);
                self.walk_expr_model_touch(value, model_sym, acc);
            }
            S::VarDecl { value: Some(v), .. } => {
                // Binding a model-derived value to a local (`let w = m.field`)
                // creates an ALIAS onto the resident streamed buffer; a later
                // `copy_data(w, ..)` would mutate θ through it without the root
                // ever being `model_sym`. We can't cheaply track the alias, so
                // conservatively treat any model-rooted binding as a possible
                // write (writeback=1 is always safe — for an unmutated param
                // device==mirror, so the extra DtoH is byte-identical).
                if self.expr_root_ident(v) == Some(model_sym) {
                    acc.touches = true;
                    acc.may_write = true;
                    if acc.first_path.is_none() {
                        acc.first_path = self.model_access_path(v);
                    }
                }
                self.walk_expr_model_touch(v, model_sym, acc)
            }
            S::Expr(e) | S::Return(Some(e)) => {
                self.walk_expr_model_touch(e, model_sym, acc)
            }
            S::If {
                condition,
                then_block,
                elif_clauses,
                else_block,
            } => {
                self.walk_expr_model_touch(condition, model_sym, acc);
                for &s in self.arena.stmts(then_block.stmts) {
                    self.walk_stmt_model_touch(s, model_sym, acc);
                }
                for &(elif_cond, elif_body) in self.arena.elifs(elif_clauses) {
                    self.walk_expr_model_touch(elif_cond, model_sym, acc);
                    for &s in self.arena.stmts(elif_body.stmts) {
                        self.walk_stmt_model_touch(s, model_sym, acc);
                    }
                }
                if let Some(b) = else_block {
                    for &s in self.arena.stmts(b.stmts) {
                        self.walk_stmt_model_touch(s, model_sym, acc);
                    }
                }
            }
            S::For { iterable, body, .. } => {
                self.walk_expr_model_touch(iterable, model_sym, acc);
                for &s in self.arena.stmts(body.stmts) {
                    self.walk_stmt_model_touch(s, model_sym, acc);
                }
            }
            S::While { condition, body } => {
                self.walk_expr_model_touch(condition, model_sym, acc);
                for &s in self.arena.stmts(body.stmts) {
                    self.walk_stmt_model_touch(s, model_sym, acc);
                }
            }
            // A model read inside any of these still dereferences evicted θ —
            // walk them too, or the residency bracket is silently skipped and
            // the #395 crash returns (e.g. `@no_grad: print(m.x.sum())`).
            S::WhileLet { expr, body, .. } => {
                self.walk_expr_model_touch(expr, model_sym, acc);
                for &s in self.arena.stmts(body.stmts) {
                    self.walk_stmt_model_touch(s, model_sym, acc);
                }
            }
            S::Match { subject, arms } => {
                self.walk_expr_model_touch(subject, model_sym, acc);
                for arm in self.arena.match_arms(arms) {
                    for &s in self.arena.stmts(arm.body.stmts) {
                        self.walk_stmt_model_touch(s, model_sym, acc);
                    }
                }
            }
            S::Decorated { stmt, .. } => {
                self.walk_stmt_model_touch(stmt, model_sym, acc);
            }
            _ => {}
        }
    }

    fn walk_expr_model_touch(
        &self,
        e: ExprId,
        model_sym: nsl_ast::Symbol,
        acc: &mut CallbackModelTouch,
    ) {
        use nsl_ast::expr::ExprKind as E;
        match *self.arena.expr_kind(e) {
            E::Ident(s) if s == model_sym => {
                acc.touches = true;
                if acc.first_path.is_none() {
                    acc.first_path = Some(self.resolve_sym(s).to_string());
                }
            }
            E::MemberAccess { object, .. } => {
                if self.expr_root_ident(e) == Some(model_sym) {
                    acc.touches = true;
                    if acc.first_path.is_none() {
                        acc.first_path = self.model_access_path(e);
                    }
                }
                self.walk_expr_model_touch(object, model_sym, acc);
            }
            E::Call { callee, args } => {
                let callee_name = match *self.arena.expr_kind(callee) {
                    E::Ident(s) => Some(self.resolve_sym(s).to_string()),
                    E::MemberAccess { member, .. } => {
                        Some(self.resolve_sym(member).to_string())
                    }
                    _ => None,
                };
                let is_mutator = callee_name.as_deref().is_some_and(Self::is_inplace_mutator);
                let is_free_fn = matches!(*self.arena.expr_kind(callee), E::Ident(_));
                let is_readonly_sink = callee_name
                    .as_deref()
                    .is_some_and(|n| matches!(n, "print" | "model_save"));
                let unknown_free_fn_write =
                    is_free_fn && !is_readonly_sink && !Self::is_inplace_mutator(callee_name.as_deref().unwrap_or(""));
                let args_slice = self.arena.args(args);
                if is_mutator || unknown_free_fn_write {
                    let receiver_model = matches!(*self.arena.expr_kind(callee), E::MemberAccess { object, .. }
                        if self.expr_root_ident(object) == Some(model_sym));
                    let arg_model = args_slice
                        .iter()
                        .any(|a| self.expr_root_ident(a.value) == Some(model_sym));
                    if receiver_model || arg_model {
                        acc.touches = true;
                        acc.may_write = true;
                        if acc.first_path.is_none() {
                            acc.first_path = args_slice
                                .iter()
                                .find_map(|a| {
                                    (self.expr_root_ident(a.value) == Some(model_sym))
                                        .then(|| self.model_access_path(a.value))
                                        .flatten()
                                })
                                .or_else(|| match *self.arena.expr_kind(callee) {
                                    E::MemberAccess { object, .. } => {
                                        self.model_access_path(object)
                                    }
                                    _ => None,
                                });
                        }
                    }
                }
                self.walk_expr_model_touch(callee, model_sym, acc);
                for a in args_slice {
                    self.walk_expr_model_touch(a.value, model_sym, acc);
                }
            }
            E::BinaryOp { left, right, .. } => {
                self.walk_expr_model_touch(left, model_sym, acc);
                self.walk_expr_model_touch(right, model_sym, acc);
            }
            E::UnaryOp { operand, .. } | E::Paren(operand) => {
                self.walk_expr_model_touch(operand, model_sym, acc)
            }
            E::Pipe { left, right } => {
                self.walk_expr_model_touch(left, model_sym, acc);
                self.walk_expr_model_touch(right, model_sym, acc);
            }
            E::Subscript { object, .. } => {
                self.walk_expr_model_touch(object, model_sym, acc)
            }
            E::ListLiteral(xs) | E::TupleLiteral(xs) => {
                for &x in self.arena.exprs(xs) {
                    self.walk_expr_model_touch(x, model_sym, acc);
                }
            }
            E::FString(parts) => {
                for p in self.arena.fstring_parts(parts) {
                    if let nsl_ast::expr::FStringPart::Expr(x) = *p {
                        self.walk_expr_model_touch(x, model_sym, acc);
                    }
                }
            }
            _ => {}
        }
    }

    /// Item 12 — open bracket: if `--weight-stream` is active and the
    /// callback body references model θ, make every streamed param resident
    /// (`upload_all`) so the body's reads don't launch on evicted (null)
    /// data. Returns `Some(may_write)` when a bracket was opened — the caller
    /// passes it to `emit_callback_residency_close`. Returns `None` (no-op)
    /// when streaming is off or the callback never touches the model, so the
    /// steady-state transfer arithmetic the CSLA gates assert is unchanged.
    pub(crate) fn emit_callback_residency_open(
        &mut self,
        builder: &mut FunctionBuilder,
        body: &Block,
        model_sym: nsl_ast::Symbol,
        cb_name: &str,
    ) -> Result<Option<bool>, CodegenError> {
        if !self.compile_options.weight_stream.enabled {
            return Ok(None);
        }
        let touch = self.analyze_callback_model_touch(body, model_sym);
        if !touch.touches {
            return Ok(None);
        }
        nsl_log::nsl_log!(WARN, "weight-stream", 
            "[weight-stream] callback '{}' reads model state ({}); inserting a \
             scoped upload/re-evict bracket ({} writeback) so its reads see \
             resident \u{3b8} instead of crashing on evicted (null) data",
            cb_name,
            touch.first_path.as_deref().unwrap_or("model"),
            if touch.may_write { "with" } else { "without" },
        );
        self.compile_call_by_name(builder, "nsl_weight_stream_upload_all", &[])?;
        Ok(Some(touch.may_write))
    }

    /// Item 12 — close bracket: restore the streamed (evicted) invariant after
    /// a guarded callback body. `writeback=1` when the body might have mutated
    /// θ so the change survives the next window's upload; `0` for a read-only
    /// body (logging, `model_save`).
    pub(crate) fn emit_callback_residency_close(
        &mut self,
        builder: &mut FunctionBuilder,
        guard: Option<bool>,
    ) -> Result<(), CodegenError> {
        if let Some(may_write) = guard {
            let wb = builder
                .ins()
                .iconst(cl_types::I64, if may_write { 1 } else { 0 });
            self.compile_call_by_name(builder, "nsl_weight_stream_reevict_all", &[wb])?;
        }
        Ok(())
    }

    /// Item 10: emit a contiguous layer-pack UPLOAD. Builds an `NslList` of
    /// the pack's param tensor pointers (from their `param_list` indices) and
    /// hands it to the runtime, which stages the whole pack into ONE device
    /// arena transfer. The list build is a few cheap CPU calls; the win is the
    /// single HtoD it replaces N of.
    pub(crate) fn emit_ws_pack_upload(
        &mut self,
        builder: &mut FunctionBuilder,
        param_list: Value,
        idxs: &[i64],
    ) -> Result<(), CodegenError> {
        if idxs.is_empty() {
            return Ok(());
        }
        let pwlist = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        for &idx in idxs {
            let iv = builder.ins().iconst(cl_types::I64, idx);
            let pw = self.compile_call_by_name(builder, "nsl_list_get", &[param_list, iv])?;
            self.compile_call_by_name(builder, "nsl_list_push", &[pwlist, pw])?;
        }
        self.compile_call_by_name(builder, "nsl_weight_stream_upload_pack", &[pwlist])?;
        self.compile_call_by_name(builder, "nsl_list_free", &[pwlist])?;
        Ok(())
    }

    /// Item 10: emit a contiguous layer-pack EVICT (one DtoH when writeback).
    pub(crate) fn emit_ws_pack_evict(
        &mut self,
        builder: &mut FunctionBuilder,
        param_list: Value,
        idxs: &[i64],
        writeback: i64,
    ) -> Result<(), CodegenError> {
        if idxs.is_empty() {
            return Ok(());
        }
        let pwlist = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        for &idx in idxs {
            let iv = builder.ins().iconst(cl_types::I64, idx);
            let pw = self.compile_call_by_name(builder, "nsl_list_get", &[param_list, iv])?;
            self.compile_call_by_name(builder, "nsl_list_push", &[pwlist, pw])?;
        }
        let wb = builder.ins().iconst(cl_types::I64, writeback);
        self.compile_call_by_name(builder, "nsl_weight_stream_evict_pack", &[pwlist, wb])?;
        self.compile_call_by_name(builder, "nsl_list_free", &[pwlist])?;
        Ok(())
    }

    /// Item 11: emit an ASYNC pack transfer (`fn_name` is upload_pack's async
    /// sibling `nsl_weight_stream_prefetch_pack`, or the `nsl_weight_stream_
    /// await_pack` consumer). Shares the pw-list build with the sync helpers.
    pub(crate) fn emit_ws_pack_single(
        &mut self,
        builder: &mut FunctionBuilder,
        param_list: Value,
        idxs: &[i64],
        fn_name: &str,
    ) -> Result<(), CodegenError> {
        if idxs.is_empty() {
            return Ok(());
        }
        let pwlist = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        for &idx in idxs {
            let iv = builder.ins().iconst(cl_types::I64, idx);
            let pw = self.compile_call_by_name(builder, "nsl_list_get", &[param_list, iv])?;
            self.compile_call_by_name(builder, "nsl_list_push", &[pwlist, pw])?;
        }
        self.compile_call_by_name(builder, fn_name, &[pwlist])?;
        self.compile_call_by_name(builder, "nsl_list_free", &[pwlist])?;
        Ok(())
    }

    /// CFTP §4.3 / Tier A activation (spec 2026-05-17): probe a batch dict
    /// for segment_ids + doc_starts. When the DataLoader has packing=true,
    /// the packer (packing.rs::packed_batch_to_dict) emits both tensors per
    /// batch. Extract device pointers and stash them in the thread-local
    /// packing registry; the model's compiled @flash_attention call sites
    /// read them per launch.
    ///
    /// Probing at runtime (not codegen time) lets a single train block
    /// tolerate mixed-batch workloads or DataLoader implementations that
    /// conditionally emit segment_ids based on actual document structure.
    /// The probe is one CStr lookup — negligible cost vs kernel launches.
    ///
    /// Called once per micro-batch in the train loop, and again per buffered
    /// micro-batch at the head of the CSLA window-backward body (the registry
    /// holds the LAST batch's pointers otherwise, which would mis-mask every
    /// earlier micro-batch's replayed attention backward).
    pub(crate) fn emit_packing_registry_stash(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        batch_val: Value,
    ) -> Result<(), CodegenError> {
        use cranelift_codegen::ir::condcodes::IntCC;
        let k_seg = self.compile_string_literal(builder, "segment_ids")?;
        let has_seg =
            self.compile_call_by_name(builder, "nsl_dict_contains", &[batch_val, k_seg])?;
        let has_seg_block = builder.create_block();
        let no_seg_block = builder.create_block();
        let after_block = builder.create_block();
        let has_seg_cond = builder.ins().icmp_imm_s(IntCC::NotEqual, has_seg, 0);
        builder
            .ins()
            .brif(has_seg_cond, has_seg_block, &[], no_seg_block, &[]);

        // Packing-enabled batch: extract device pointers and set the
        // registry. Both segment_ids and doc_starts must be present
        // together — the packer emits them as a pair.
        builder.switch_to_block(has_seg_block);
        builder.seal_block(has_seg_block);
        // The pointers stashed below are read only by segment-masked CSHA
        // kernels, which load segment ids as 16-bit integers and document
        // starts as 32-bit integers. The loader stores both as 32-bit
        // floats (and leaves `doc_starts` on the host), so a masked kernel
        // would mask on reinterpreted bits. `DataLoader(packing = true)` is
        // refused at compile time in a module that has such kernels
        // (`expr/calls.rs`); this is the same refusal for a packed batch
        // that reaches the train block some other way.
        if self.module_has_segment_masked_csha_kernels() {
            let no = builder.ins().iconst(cl_types::I8, 0);
            self.intern_string(PACKED_BATCH_TO_MASKED_CSHA_MESSAGE)?;
            let msg = self.compile_string_literal(builder, PACKED_BATCH_TO_MASKED_CSHA_MESSAGE)?;
            self.compile_call_by_name(builder, "nsl_assert", &[no, msg])?;
        }
        let seg_tensor =
            self.compile_call_by_name(builder, "nsl_dict_get_str", &[batch_val, k_seg])?;
        let k_doc = self.compile_string_literal(builder, "doc_starts")?;
        let doc_tensor =
            self.compile_call_by_name(builder, "nsl_dict_get_str", &[batch_val, k_doc])?;
        let seg_data_ptr =
            self.compile_call_by_name(builder, "nsl_tensor_data_ptr", &[seg_tensor])?;
        let doc_data_ptr =
            self.compile_call_by_name(builder, "nsl_tensor_data_ptr", &[doc_tensor])?;
        // Item 17 phase 3a: the fused-AD reads consume these VARIABLES; the
        // thread-local set below stays for the model-METHOD readers
        // (`expr/advanced.rs`), which live in a different Cranelift function
        // until the phase-3b ABI change.
        if let Some((sv, dv)) = self.packing_meta_vars {
            builder.def_var(sv, seg_data_ptr);
            builder.def_var(dv, doc_data_ptr);
        }
        self.compile_call_by_name(
            builder,
            "nsl_packing_metadata_set",
            &[seg_data_ptr, doc_data_ptr],
        )?;
        builder.ins().jump(after_block, &[]);

        // Packing-disabled batch: clear the registry so stale state
        // from a prior step doesn't leak. Setting to (0, 0) is the
        // spec-defined sentinel for "identity path" at the kernel.
        builder.switch_to_block(no_seg_block);
        builder.seal_block(no_seg_block);
        let zero = builder.ins().iconst(cl_types::I64, 0);
        if let Some((sv, dv)) = self.packing_meta_vars {
            builder.def_var(sv, zero);
            builder.def_var(dv, zero);
        }
        self.compile_call_by_name(builder, "nsl_packing_metadata_set", &[zero, zero])?;
        builder.ins().jump(after_block, &[]);

        builder.switch_to_block(after_block);
        builder.seal_block(after_block);
        // The probe's brif TERMINATED the block the caller was in; leaving
        // `state.current_block` pointing at it makes compile_stmt's
        // filled-block guard silently SKIP every subsequent statement.
        // That was the entire tape×DataLoader failure: the step body
        // compiled to nothing, so the 'loss' binding never landed and the
        // tape path refused with "must assign to a variable named 'loss'"
        // (source AD never noticed — it lowers the extracted Wengert list
        // without consulting current_block).
        state.current_block = Some(after_block);

        // PCA Tier A (spec §6.1): when a segment-masked kernel was
        // synthesized for this module, warn once if no segment_ids ever
        // appear in the first N steps (DataLoader-never-packs footgun).
        // Gated on the ACTUAL synthesized config so non-packed training
        // (the common case) never sees this call. has_seg is the
        // nsl_dict_contains("segment_ids") i64 result from above.
        if self.module_has_segment_masked_csha_kernels() {
            // `nsl_dict_contains` returns an i8 and this takes an i64. The
            // i8 used to be passed as it was, which Cranelift's verifier
            // rejects: a module with segment-masked kernels and a train
            // block that reads any DataLoader failed to compile with an
            // internal "failed to define main" error.
            let had_segments = builder.ins().uextend(cl_types::I64, has_seg);
            self.compile_call_by_name(
                builder,
                "nsl_pca_packing_mismatch_check",
                &[had_segments],
            )?;
        }
        Ok(())
    }

    /// Whether kernel synthesis built segment-masked CSHA training kernels
    /// for this module (a train block whose `dataset` declares
    /// `packing = true`, on a model with `@flash_attention`).
    pub(crate) fn module_has_segment_masked_csha_kernels(&self) -> bool {
        self.kernels
            .flash_attention_context
            .as_ref()
            .and_then(|c| c.csha_training_config.as_ref())
            .map(|cfg| cfg.segment_masked)
            .unwrap_or(false)
    }

    pub(crate) fn free_wengert_owned_values(
        &mut self,
        builder: &mut FunctionBuilder,
        owned_values: &[(crate::wengert::VarId, Value, crate::wengert::WengertType)],
        retained: &std::collections::HashSet<crate::wengert::VarId>,
    ) -> Result<(), CodegenError> {
        for (var_id, value, value_type) in owned_values {
            if retained.contains(var_id) {
                continue;
            }
            match value_type {
                crate::wengert::WengertType::Tensor => {
                    self.compile_call_by_name(builder, "nsl_tensor_free", &[*value])?;
                }
                crate::wengert::WengertType::List => {
                    self.compile_call_by_name(builder, "nsl_list_free", &[*value])?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// M43b: Emit pipeline-parallel training loop with gradient serialization.
    ///
    /// When a model carries `@pipeline(stages=N)`, the train block emits:
    ///   1. `nsl_pipeline_init(num_stages, schedule_type, num_micro_batches)`
    ///   2. Extract model param_list, optimizer config, and step body.
    ///   3. Forward pass under tape recording — compile step body to produce
    ///      activations and loss.
    ///   4. Activation send — serialize the loss tensor to the next pipeline
    ///      stage via `nsl_pipeline_send`.
    ///   5. Backward pass — `nsl_tape_backward` computes per-parameter
    ///      gradients from the recorded tape.
    ///   6. Gradient send — serialize each parameter gradient to the previous
    ///      pipeline stage via `nsl_pipeline_send_grad`.
    ///   7. Optimizer step — apply optimizer update using the computed
    ///      gradients (same dispatch as the non-pipelined path).
    ///   8. `nsl_pipeline_barrier()` — synchronize all stages.
    ///   9. Cleanup — free gradient tensors, param_list, optimizer buffers,
    ///      and `nsl_pipeline_destroy()`.
    ///
    pub(crate) fn is_trainable_param_name(&self, param_name: &str) -> bool {
        !self.is_buffer_param_path(param_name) && !self.is_frozen_param_path(param_name)
    }

    /// Whether `path` (`m.blocks.0.buf`) names a `Buffer<...>` field of the
    /// model the current train block trains: non-trainable state, whatever
    /// its leaf name. The walk that builds the parameter list sees the field
    /// kind directly; this is for the callers that only hold a source-AD
    /// parameter name. Outside a train block there is no model to resolve
    /// against, and nothing asks.
    pub(crate) fn is_buffer_param_path(&self, path: &str) -> bool {
        let Some(trained) = self.freeze_ctx.as_ref() else {
            return false;
        };
        if path.split('.').next() != Some(trained.var.as_str()) {
            return false;
        }
        self.model_field_kind(&trained.model, path) == Some(FieldKind::Buffer)
    }

    /// The declared kind of the field a parameter path ends at, walking from
    /// `root_model` (the type of the path's first component). `None` when the
    /// path does not end at a struct field (an adapter's side-table tensor,
    /// or a path the layouts cannot resolve).
    pub(crate) fn model_field_kind(
        &self,
        root_model: &str,
        path: &str,
    ) -> Option<FieldKind> {
        let (owner, leaf) = self.resolve_param_owner(root_model, path)?;
        let layout = self.types.struct_layouts.get(&owner)?;
        layout.fields.iter().find(|f| f.name == leaf).map(|f| f.kind)
    }

    /// Refuse an `@freeze` pattern that matches no parameter it reaches (a
    /// typo would otherwise freeze nothing, silently), and warn when a freeze
    /// leaves nothing to train. Only the
    /// decorators that reach this train block's model are checked; one on
    /// another model is that model's business. `param_paths` is the train
    /// block's parameter list, frozen ones already left out.
    pub(crate) fn check_freeze_patterns(
        &self,
        model_var_name: &str,
        model_type_name: &str,
        param_paths: &[String],
    ) -> Result<(), crate::error::CodegenError> {
        let Some(inputs) = self.wrga_inputs.as_ref() else {
            return Ok(());
        };
        if inputs.freeze.is_empty() {
            return Ok(());
        }
        let candidates: Vec<String> = self
            .enumerate_all_model_tensor_paths(model_var_name, model_type_name)
            .into_iter()
            .filter(|p| {
                let leaf = p.rsplit('.').next().unwrap_or(p);
                !self.is_buffer_param_path(p)
                    && !crate::expr::access::is_synthesized_adapter_field_name(leaf)
            })
            .collect();
        for f in &inputs.freeze {
            let reached: Vec<(&String, Vec<String>)> = candidates
                .iter()
                .map(|p| (p, self.freeze_views(f, p)))
                .filter(|(_, views)| !views.is_empty())
                .collect();
            if reached.is_empty() {
                continue;
            }
            for pat in f.include.iter().chain(&f.exclude) {
                if !reached.iter().any(|(_, views)| views.iter().any(|v| glob_match(pat, v))) {
                    let names: Vec<&str> = reached.iter().map(|(p, _)| p.as_str()).collect();
                    return Err(crate::error::CodegenError::new(format!(
                        "@freeze pattern '{pat}' matches no parameter it reaches in \
                         '{model_var_name}' (a pattern matches a full path, or the path \
                         below the binding or model the @freeze decorates); those \
                         parameters are: {}",
                        names.join(", ")
                    )));
                }
            }
        }
        // Freezing every parameter is an explicit request (a bare `@freeze`,
        // or patterns naming them all), not a silent miss like a pattern that
        // matches nothing, and `nsl check --wrga-analyze` / `--wrga-report`
        // analyse fully frozen models on purpose. The train block runs and
        // updates nothing; say so.
        if param_paths.is_empty() {
            nsl_log::nsl_log!(
                WARN,
                "nsl",
                "[nsl] @freeze leaves '{model_var_name}' with no trainable parameter: \
                 the train block will update nothing (add an @adapter to train \
                 against the frozen base)"
            );
        }
        Ok(())
    }

    /// Whether `@freeze` freezes the parameter at `path` (`m.blocks.0.w`).
    ///
    /// Each `@freeze` reaches only what it decorates ([`Self::freeze_views`]):
    /// - `@freeze(include=[...])` freezes the parameters a pattern matches;
    /// - `@freeze(exclude=[...])` freezes every parameter no pattern matches;
    /// - a bare `@freeze` freezes every parameter.
    ///
    /// Several decorators freeze the union. Patterns use `*` and `?`
    /// ([`glob_match`]). An adapter's synthesized tensor (`lora_A_*`, ...) is
    /// never frozen: it exists to be trained against a frozen base.
    pub(crate) fn is_frozen_param_path(&self, path: &str) -> bool {
        let Some(inputs) = self.wrga_inputs.as_ref() else {
            return false;
        };
        if inputs.freeze.is_empty() {
            return false;
        }
        let leaf = path.rsplit('.').next().unwrap_or(path);
        if crate::expr::access::is_synthesized_adapter_field_name(leaf) {
            return false;
        }
        inputs.freeze.iter().any(|f| {
            let views = self.freeze_views(f, path);
            if views.is_empty() {
                false
            } else if !f.include.is_empty() {
                f.include.iter().any(|pat| views.iter().any(|v| glob_match(pat, v)))
            } else if !f.exclude.is_empty() {
                !f.exclude.iter().any(|pat| views.iter().any(|v| glob_match(pat, v)))
            } else {
                true
            }
        })
    }

    /// The names one `@freeze` matches its patterns against for `path`, or
    /// none when the decorator does not reach `path`. A scoped freeze reaches
    /// only the model the current train block trains ([`TrainedModel`]):
    /// - on `let m = ...`: when that model is the one this `let` bound, the
    ///   path as written and below `m` (`m.blocks.0.w` and `blocks.0.w`);
    /// - on `model Blk:`: the path below every `Blk` instance the model holds
    ///   (`w` for `m.blocks.0.w`), plus the full path.
    ///
    /// A hand-built unscoped config reaches any path, the same two ways.
    fn freeze_views(&self, cfg: &crate::FreezeDecoratorConfig, path: &str) -> Vec<String> {
        let parts: Vec<&str> = path.split('.').collect();
        let rooted = || -> Vec<String> {
            let mut v = vec![path.to_string()];
            if parts.len() > 1 {
                v.push(parts[1..].join("."));
            }
            v
        };
        let trained = self
            .freeze_ctx
            .as_ref()
            .filter(|t| parts.first() == Some(&t.var.as_str()));
        match &cfg.scope {
            None => rooted(),
            Some(crate::FreezeScope::Binding { var, stmt }) => match trained {
                Some(t) if t.var == *var && t.binding == Some(*stmt) => rooted(),
                _ => Vec::new(),
            },
            Some(crate::FreezeScope::Model(model)) => match trained {
                Some(t) => {
                    let mut v = self.model_instance_suffixes(&t.model, &parts, model);
                    if !v.is_empty() {
                        v.push(path.to_string());
                    }
                    v
                }
                None => Vec::new(),
            },
        }
    }

    /// For a parameter path of the trained model (of type `root_model`), the
    /// path below each instance of `model` along it: the root itself, a
    /// sub-model field, or an element of an inline `[Model; N]` array.
    fn model_instance_suffixes(&self, root_model: &str, parts: &[&str], model: &str) -> Vec<String> {
        let mut current = root_model.to_string();
        let mut out = Vec::new();
        if current == model && parts.len() > 1 {
            out.push(parts[1..].join("."));
        }
        // The last component is the tensor itself; every earlier one walks
        // into a sub-model or an array element.
        let mut i = 1;
        while i + 1 < parts.len() {
            let Some(field_type) =
                self.models.model_field_types.get(&current).and_then(|f| f.get(parts[i])).cloned()
            else {
                break;
            };
            if field_type.starts_with('[') && field_type.contains(';') {
                // `blocks: [Blk; N]`: the next component is the element index.
                let inner = field_type.trim_start_matches('[').trim_end_matches(']');
                current = inner.split(';').next().unwrap_or("").trim().to_string();
                i += 1;
            } else if self.types.struct_layouts.contains_key(&field_type) {
                current = field_type;
            } else {
                break;
            }
            if current == model && i + 1 < parts.len() {
                out.push(parts[i + 1..].join("."));
            }
            i += 1;
        }
        out
    }

    /// Refuse `what` (`train`, `model_save`, `model_load`) on a model with
    /// parameters in a `list`, `dict`, tuple or `[Tensor; N]` field: the walk
    /// over a model's parameters does not enter them, so they would be left
    /// untrained and unsaved without a word.
    pub(crate) fn check_no_container_params(
        &self,
        what: &str,
        type_name: &str,
    ) -> Result<(), CodegenError> {
        match self.container_param_path(type_name, type_name, 0) {
            None => Ok(()),
            Some((path, true)) => Err(CodegenError::new(format!(
                "{what}(): `{path}` is a `[Tensor; N]` field, whose tensors are never trained or \
                 saved: declare them as separate fields, or mark the field `buffer` if it holds \
                 no trainable parameters"
            ))),
            Some((path, false)) => Err(CodegenError::new(format!(
                "{what}(): `{path}` holds parameters in a list, dict or tuple, which are never \
                 trained or saved: a model's parameters are its tensor fields, its sub-models \
                 and its `[Block; N]` arrays. Declare it as `[Block; N]` (or as separate fields), \
                 or give it a name starting with `_` if it holds no parameters"
            ))),
        }
    }

    /// The first such field at or below `type_name`, and whether it is a
    /// `[Tensor; N]`.
    fn container_param_path(
        &self,
        prefix: &str,
        type_name: &str,
        depth: usize,
    ) -> Option<(String, bool)> {
        if depth > 16 {
            return None;
        }
        if let Some(fields) = self.models.model_container_fields.get(type_name) {
            for (field, elements) in fields {
                if elements.iter().any(|e| self.type_holds_tensors(e, 0)) {
                    return Some((format!("{prefix}.{field}"), false));
                }
            }
        }
        let layout = self.types.struct_layouts.get(type_name)?;
        let field_types = self.models.model_field_types.get(type_name)?;
        for field in &layout.fields {
            let Some(field_type) = field_types.get(&field.name) else {
                continue;
            };
            let path = format!("{prefix}.{}", field.name);
            let found = match field_type.strip_prefix('[') {
                Some(array) => {
                    let element = array.split(';').next().unwrap_or("").trim();
                    // Not `Buffer`: the optimizer never updates one, so
                    // there is nothing to refuse.
                    if matches!(element, "Tensor" | "Param") {
                        (!self
                            .models
                            .model_buffer_fields
                            .contains(&(type_name.to_string(), field.name.clone())))
                        .then(|| (path.clone(), true))
                    } else {
                        self.container_param_path(&format!("{path}.0"), element, depth + 1)
                    }
                }
                None => self.container_param_path(&path, field_type, depth + 1),
            };
            if found.is_some() {
                return found;
            }
        }
        None
    }

    /// Whether a value of the type `name` is a tensor or has one inside.
    fn type_holds_tensors(&self, name: &str, depth: usize) -> bool {
        if matches!(name, "Tensor" | "Param") {
            return true;
        }
        if depth > 16 {
            return false;
        }
        let in_fields = self.types.struct_layouts.get(name).is_some_and(|layout| {
            layout
                .fields
                .iter()
                .any(|f| matches!(f.kind, FieldKind::Tensor | FieldKind::Nested))
        });
        in_fields
            || self.models.model_container_fields.get(name).is_some_and(|fields| {
                fields
                    .iter()
                    .any(|(_, elements)| elements.iter().any(|e| self.type_holds_tensors(e, depth + 1)))
            })
    }

    pub(crate) fn enumerate_all_model_tensor_paths(&self, var_name: &str, type_name: &str) -> Vec<String> {
        let mut paths = Vec::new();
        self.enumerate_tensor_paths_recursive(var_name, type_name, &mut paths, 0, true);
        paths
    }

    /// Enumerate all tensor field paths in a model struct via DFS.
    ///
    /// This mirrors the compiler's view of nested models and fixed arrays, so
    /// the emitted param_list and source-AD parameter resolution stay aligned.
    pub(crate) fn enumerate_model_tensor_paths(&self, var_name: &str, type_name: &str) -> Vec<String> {
        let mut paths = Vec::new();
        self.enumerate_tensor_paths_recursive(var_name, type_name, &mut paths, 0, false);
        paths
    }

    fn enumerate_tensor_paths_recursive(
        &self,
        prefix: &str,
        type_name: &str,
        paths: &mut Vec<String>,
        depth: usize,
        include_nontrainable: bool,
    ) {
        if depth > 16 {
            return;
        }

        let layout = match self.types.struct_layouts.get(type_name) {
            Some(layout) => layout.clone(),
            None => return,
        };
        let field_types = self.models.model_field_types.get(type_name).cloned();

        for field in &layout.fields {
            let field_path = format!("{}.{}", prefix, field.name);
            let field_type = field_types
                .as_ref()
                .and_then(|types| types.get(&field.name));

            if let Some(field_type) = field_type {
                if field_type.starts_with('[') && field_type.contains(';') {
                    let inner = field_type.trim_start_matches('[').trim_end_matches(']');
                    let parts: Vec<&str> = inner.split(';').collect();
                    if parts.len() == 2 {
                        let elem_type = parts[0].trim();
                        let count: usize = parts[1].trim().parse().unwrap_or(0);
                        for index in 0..count {
                            let elem_path = format!("{}.{}", field_path, index);
                            self.enumerate_tensor_paths_recursive(
                                &elem_path,
                                elem_type,
                                paths,
                                depth + 1,
                                include_nontrainable,
                            );
                        }
                    }
                    continue;
                }

                self.enumerate_tensor_paths_recursive(
                    &field_path,
                    field_type,
                    paths,
                    depth + 1,
                    include_nontrainable,
                );
                continue;
            }

            // The declared kind decides, not the slot's `I64`: an `int` or
            // `str` field is no tensor, and a `Buffer<...>` is state the
            // optimizer must never see.
            let wanted = match field.kind {
                FieldKind::Tensor => {
                    include_nontrainable || self.is_trainable_param_name(&field_path)
                }
                FieldKind::Buffer => include_nontrainable,
                FieldKind::Nested | FieldKind::Scalar => false,
            };
            if wanted {
                paths.push(field_path);
            }
        }

        // WRGA: the synthesized adapter tensors (lora_A_*, lora_B_*,
        // ia3_scale_*, gate_*) are trainable parameters of this instance, in
        // the runtime param_list like any other: the optimizer updates them
        // and the tape tracks them. They live in the instance's side-table,
        // built by its constructor; `load_nested_field` reaches them through
        // a `FieldStep::AdapterSlot`. Same filter and order as
        // `adapter_field_index`.
        for site in self.bus.adapter_sites() {
            if site.target_model != type_name {
                continue;
            }
            for synth in &site.synthesized_fields {
                paths.push(format!("{}.{}", prefix, synth));
            }
        }
    }

    /// Load a nested model field by traversing struct layouts along a compound name path.
    ///
    /// For a compound name like `m.blocks.0.attn.wq`, emits Cranelift IR to:
    /// 1. Start at `base_ptr` (pointer to top-level model struct)
    /// 2. Load `blocks` field from the top-level layout (FixedArray base)
    /// 3. Index element `0` from the array (load pointer at offset 0*8)
    /// 4. Load `attn` field from the TransformerBlock layout (sub-model pointer)
    /// 5. Load `wq` field from the GroupedQueryAttention layout (tensor pointer)
    ///
    /// Returns None if the path cannot be resolved through the struct layouts.
    pub(crate) fn load_nested_field(
        &mut self,
        builder: &mut FunctionBuilder,
        base_ptr: Value,
        top_layout: &crate::context::StructLayout,
        top_type_name: &str,
        compound_name: &str,
    ) -> Option<Value> {
        let plan = self.plan_nested_field(top_layout, top_type_name, compound_name);
        self.emit_field_walk(builder, base_ptr, &plan).ok().flatten()
    }

    /// [`emit_field_plan`], null where the walk passes through a field that
    /// is unset: each load then answers null for a null object instead of
    /// reading through it. Calls, not branches: the caller's block is kept.
    pub(crate) fn emit_field_walk(
        &mut self,
        builder: &mut FunctionBuilder,
        base_ptr: Value,
        plan: &FieldPlan,
    ) -> Result<Option<Value>, CodegenError> {
        if !plan.may_be_unset {
            return Ok(emit_field_plan(builder, base_ptr, plan));
        }
        // A scalar at the end of the walk (a config field the forward reads)
        // is loaded as its own type: it is not the pointer-sized word the
        // calls hand back, and may be narrower.
        let scalar = match plan.steps.last() {
            Some(&FieldStep::Load { ty, offset }) if ty != cl_types::I64 => Some((ty, offset)),
            _ => None,
        };
        let walked = plan.steps.len() - usize::from(scalar.is_some());
        let (mut current, inline) =
            self.emit_null_safe_steps(builder, base_ptr, &plan.steps[..walked])?;
        if let Some((ty, offset)) = scalar {
            // Zero for a null object, read from a zeroed stack slot.
            let slot = builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
            let zero = builder.ins().iconst(cl_types::I64, 0);
            builder.ins().stack_store(cl_types::I64, zero, slot, 0);
            let none = builder.ins().stack_addr(cl_types::I64, slot, 0);
            let field = builder.ins().iadd_imm_s(current, inline + i64::from(offset));
            let addr = builder.ins().select(current, field, none);
            let flags = cranelift_codegen::ir::MemFlagsData::trusted();
            current = builder.ins().load(ty, flags, addr, 0);
        }
        Ok(plan.resolved.then_some(current))
    }

    /// The loads of `steps`, each null for a null object, and the offset of
    /// an inline array still to be added to the next one. It is not added to
    /// the pointer, where it would turn a null object into a pointer.
    fn emit_null_safe_steps(
        &mut self,
        builder: &mut FunctionBuilder,
        base_ptr: Value,
        steps: &[FieldStep],
    ) -> Result<(Value, i64), CodegenError> {
        let mut current = base_ptr;
        let mut inline = 0;
        for step in steps {
            let loads = match *step {
                FieldStep::InlineArrayBase { offset } => {
                    inline += offset;
                    continue;
                }
                FieldStep::ArrayElement { offset } | FieldStep::Load { offset, .. } => {
                    [Some(inline + i64::from(offset)), None]
                }
                FieldStep::AdapterSlot { slot_offset, byte_offset } => {
                    [Some(inline + i64::from(slot_offset)), Some(i64::from(byte_offset))]
                }
            };
            inline = 0;
            for offset in loads.into_iter().flatten() {
                let offset = builder.ins().iconst(cl_types::I64, offset);
                current =
                    self.compile_call_by_name(builder, "nsl_field_or_null", &[current, offset])?;
            }
        }
        Ok((current, inline))
    }

    /// [`emit_field_slot`], zero where the walk passes through an object that
    /// is unset.
    pub(crate) fn emit_field_slot_walk(
        &mut self,
        builder: &mut FunctionBuilder,
        base_ptr: Value,
        plan: &FieldPlan,
    ) -> Result<Option<Value>, CodegenError> {
        if !plan.may_be_unset {
            return Ok(emit_field_slot(builder, base_ptr, plan));
        }
        let Some((last, before)) = plan.steps.split_last().filter(|_| plan.resolved) else {
            return Ok(None);
        };
        let (mut object, inline) = self.emit_null_safe_steps(builder, base_ptr, before)?;
        let offset = match *last {
            FieldStep::ArrayElement { offset } | FieldStep::Load { offset, .. } => {
                inline + i64::from(offset)
            }
            FieldStep::InlineArrayBase { .. } => return Ok(None),
            FieldStep::AdapterSlot { slot_offset, byte_offset } => {
                let at = builder.ins().iconst(cl_types::I64, inline + i64::from(slot_offset));
                object = self.compile_call_by_name(builder, "nsl_field_or_null", &[object, at])?;
                i64::from(byte_offset) | 1
            }
        };
        let address = builder.ins().iadd_imm_s(object, offset);
        let none = builder.ins().iconst(cl_types::I64, 0);
        Ok(Some(builder.ins().select(object, address, none)))
    }

    /// The walk [`Self::load_nested_field`] makes, as data (TrainPlan step
    /// 5b). Compound names like "m.blocks.0.attn.wq" are split into path
    /// components (the first, the model variable, is skipped) and walked
    /// through struct layouts and inline fixed-array slots. The plan records
    /// every step the walk takes, INCLUDING the steps before a component
    /// fails to resolve: the emitter replays them all, so a failed walk
    /// leaves the same dead loads it always did and the IR is unchanged.
    pub(crate) fn plan_nested_field(
        &self,
        top_layout: &crate::context::StructLayout,
        top_type_name: &str,
        compound_name: &str,
    ) -> FieldPlan {
        let mut plan = FieldPlan { steps: Vec::new(), resolved: false, may_be_unset: false };
        let parts: Vec<&str> = compound_name.split('.').collect();
        if parts.len() < 2 {
            return plan;
        }

        // State: current type name (for layout/field_type lookup).
        let mut current_type_name = top_type_name.to_string();
        let mut current_layout = top_layout.clone();

        // Skip first component (model variable name like "m")
        let path = &parts[1..];

        let mut i = 0;
        while i < path.len() {
            let part = path[i];
            let is_last = i == path.len() - 1;

            // Check if this is a numeric array index (from FixedArray unrolling)
            if let Ok(array_idx) = part.parse::<usize>() {
                // The pointer is already at the base of the inline array
                // region (set by the preceding FixedArray field handler).
                // Each element is an i64 pointer at offset array_idx * 8.
                plan.steps.push(FieldStep::ArrayElement { offset: (array_idx * 8) as i32 });
                if is_last {
                    plan.resolved = true;
                    return plan;
                }
                // current_layout and current_type_name were already set to the
                // element type by the preceding array field handler.
                i += 1;
                continue;
            }

            // Named field: look up in current struct layout
            let Some(field) = current_layout.fields.iter().find(|f| f.name == part) else {
                // A synthesized adapter tensor (`lora_A_*`, ...) is no struct
                // field: it lives in the instance's adapter side-table, which
                // the constructor built (`wrga_adapter_init`).
                if is_last
                    && crate::expr::access::is_synthesized_adapter_field_name(part)
                    && let Some(slot_offset) = current_layout.adapter_sidetable_offset
                    && let Some(index) = self.adapter_field_index(&current_type_name, part)
                {
                    plan.steps.push(FieldStep::AdapterSlot {
                        slot_offset: slot_offset as i32,
                        byte_offset: (index * 8) as i32,
                    });
                    plan.resolved = true;
                }
                return plan;
            };

            plan.may_be_unset |= field.may_be_unset;

            // Check if this field is a FixedArray type
            let field_type = self
                .models
                .model_field_types
                .get(&current_type_name)
                .and_then(|ft| ft.get(part))
                .cloned();

            if let Some(ref ft) = field_type
                && ft.starts_with('[') && ft.contains(';')
            {
                // FixedArray field: slots are stored inline in the parent struct.
                // DON'T load the field value — instead compute the address of the
                // array base region within the parent struct.
                let inner = ft.trim_start_matches('[').trim_end_matches(']');
                let elem_type = inner.split(';').next().unwrap_or("").trim();

                plan.steps.push(FieldStep::InlineArrayBase { offset: field.offset as i64 });
                current_type_name = elem_type.to_string();
                let Some(elem_layout) = self.types.struct_layouts.get(elem_type) else {
                    return plan;
                };
                current_layout = elem_layout.clone();
                // Next component should be a numeric index
                i += 1;
                continue;
            }

            // Regular field: load the value
            plan.steps.push(FieldStep::Load { ty: field.cl_type, offset: field.offset as i32 });

            if is_last {
                plan.resolved = true;
                return plan;
            }

            // Navigate into sub-model struct
            if let Some(ref ft) = field_type {
                let Some(sub_layout) = self.types.struct_layouts.get(ft) else {
                    return plan;
                };
                current_type_name = ft.clone();
                current_layout = sub_layout.clone();
            } else {
                // No type info — can't continue traversal
                return plan;
            }

            i += 1;
        }

        plan
    }

    /// Emit the runtime in-place-suppression guard around a source-AD FORWARD
    /// primal pass. Raise (`on=true`) before lowering the forward `WengertTape`
    /// so FBIP does not overwrite a uniquely-owned input the adjoint still reads
    /// (e.g. `silu(x@W)`'s matmul temp, refcount 1, feeding an input-reading
    /// `SiluBackward`); lower (`on=false`) before the adjoint pass so backward
    /// FBIP still reclaims memory. Tape-AD gets this for free from
    /// `is_recording()`; source-AD builds no tape, so every source-AD forward
    /// site — grad blocks, train blocks, and model calibration — must bracket
    /// its primal lowering with this. Paired inc/dec so nested blocks compose.
    pub(crate) fn emit_inplace_suppress(
        &mut self,
        builder: &mut FunctionBuilder,
        on: bool,
    ) -> Result<(), CodegenError> {
        let v = builder.ins().iconst(cl_types::I64, i64::from(on));
        self.compile_call_by_name(builder, "nsl_set_inplace_suppressed", &[v])?;
        Ok(())
    }

    /// Item 3: bake the derived [`crate::parameter_plan::ParameterPlan`] into
    /// the binary and assert the runtime realized it.
    ///
    /// `nsl_weight_stream_register` chooses a parameter's residency backend
    /// from *global* flags (`zero3_active()` > `srbf16_active()` > host
    /// mirrors) while the plan is per-parameter and compile-time. Nothing
    /// otherwise connects the two, and a mismatch is silent: a parameter that
    /// reached `register` before its mode was enabled lands in the host-mirror
    /// table, trains in f32, and the run exits 0 with a plausible loss curve.
    /// One `declare` per parameter plus one `verify` closes that gap. Both
    /// are emitted inside the per-micro-batch registration region, so the
    /// check re-runs every micro-batch (catching drift, not just the first
    /// step).
    ///
    /// Cost, stated precisely because the two populations differ: the belt
    /// above emits `2s` calls per micro-batch (a `nsl_list_get` + a
    /// `register` for each of the `s` STREAMED parameters); this adds
    /// `2p + 1`, where `p` is ALL parameters — `p >= s`, since residents are
    /// declared too (see below). Measured as no wall-clock change on the
    /// CSLA FFN fixture.
    ///
    /// EVERY parameter is declared, not only the streamed ones. A resident
    /// parameter expects "registered with no backend", which is falsifiable
    /// and worth checking: the streaming schedule deliberately excludes
    /// view-rooted parameters (a buffered `transpose(w)` caches a pointer
    /// into θ's storage, so registering θ would free it under the live view —
    /// the #397 corruption hazard). If such a parameter ever leaks back into
    /// a registration belt, this is what says so.
    pub(crate) fn emit_param_plan_check(
        &mut self,
        builder: &mut FunctionBuilder,
        plan: &crate::parameter_plan::ParameterPlan,
        param_list: Value,
    ) -> Result<(), CodegenError> {
        // Nothing is registered anywhere, so there is no cross-check to make
        // and no call is emitted at all.
        if !plan.has_streamed() {
            return Ok(());
        }
        // Collected first so `plan` is not borrowed across the &mut self calls.
        let declares: Vec<(i64, i64)> = plan
            .entries()
            .iter()
            .map(|e| (e.idx, e.runtime_flags()))
            .collect();
        for (idx, flags) in declares {
            let iv = builder.ins().iconst(cl_types::I64, idx);
            let fv = builder.ins().iconst(cl_types::I64, flags);
            let pw = self.compile_call_by_name(builder, "nsl_list_get", &[param_list, iv])?;
            self.compile_call_by_name(builder, "nsl_param_plan_declare", &[pw, iv, fv])?;
        }
        self.compile_call_by_name(builder, "nsl_param_plan_verify", &[])?;
        Ok(())
    }

    pub(crate) fn register_source_ad_model_instances(
        &self,
        extractor: &mut crate::source_ad::WengertExtractor<'_>,
        state: &FuncState,
    ) {
        for sym in self.variables_in_name_order(state) {
            if let Some(model_type_name) = self.resolve_source_ad_model_type_name(state, sym) {
                extractor.register_model_instance(sym, &model_type_name);
            }
        }
    }

    /// Start extracting a grad block (`step_param` is `None`) or a train
    /// step: every variable in scope becomes an input leaf typed by what it
    /// holds, and the extractor learns what it must refuse
    /// (`source_ad/block.rs`). A train step's leaves carry their tensor rank.
    pub(crate) fn begin_source_ad_block(
        &self,
        extractor: &mut crate::source_ad::WengertExtractor<'_>,
        state: &FuncState,
        step_param: Option<nsl_ast::Symbol>,
    ) {
        extractor.begin_block(step_param);
        extractor.set_module_consts(self.types.module_consts.clone());
        extractor.set_field_leaves(self.source_ad_field_leaves());
        for sym in self.variables_in_name_order(state) {
            let rank = step_param
                .and_then(|_| state.variable_types.get(&sym))
                .and_then(resolvable_tensor_rank);
            extractor.register_outer(sym, rank, self.source_ad_leaf_kind(state, sym));
        }
    }

    /// What the variable `sym` holds, from its machine type and the type
    /// recorded for it. A read in the block has the checker's type to go by
    /// as well (`WengertExtractor::read_binding`).
    fn source_ad_leaf_kind(&self, state: &FuncState, sym: nsl_ast::Symbol) -> crate::source_ad::LeafKind {
        use crate::source_ad::LeafKind;
        match state.variables[&sym].1 {
            cl_types::F64 => LeafKind::Float,
            cl_types::I8 => LeafKind::Narrow("a `bool`"),
            cl_types::I64 => state
                .variable_types
                .get(&sym)
                .and_then(LeafKind::of_type)
                .unwrap_or(LeafKind::Tensor),
            _ => LeafKind::Narrow("a number of a narrow type"),
        }
    }

    /// What each field of each model and struct holds, for the leaf source
    /// AD makes of it.
    fn source_ad_field_leaves(
        &self,
    ) -> std::collections::HashMap<String, std::collections::HashMap<String, crate::source_ad::FieldLeaf>>
    {
        use crate::context::FieldKind;
        use crate::source_ad::FieldLeaf;
        self.types
            .struct_layouts
            .iter()
            .map(|(name, layout)| {
                let fields = layout
                    .fields
                    .iter()
                    .map(|field| {
                        let leaf = match field.kind {
                            FieldKind::Tensor | FieldKind::Nested => FieldLeaf::Tensor,
                            FieldKind::Buffer => FieldLeaf::Buffer,
                            FieldKind::Scalar if field.cl_type == cl_types::F64 => FieldLeaf::Float,
                            FieldKind::Scalar if field.cl_type == cl_types::I64 => FieldLeaf::Int,
                            FieldKind::Scalar => FieldLeaf::Opaque("a `bool` or a narrow number"),
                        };
                        (field.name.clone(), leaf)
                    })
                    .collect();
                (name.clone(), fields)
            })
            .collect()
    }

    /// The variables in scope, by name — the order for any walk over
    /// `state.variables` that emits as it goes.
    ///
    /// `state.variables` is a `HashMap`; walking it in iteration order
    /// while calling `use_var` (which numbers a value per call) or
    /// emitting a call per entry laid `main` out differently from one
    /// compile of the same program to the next — same instructions, but
    /// the value numbers and the order of the cleanup frees moved, so no
    /// two `--dump-ir` runs could be compared and the CLIF snapshot tests
    /// (`tests/train_clif_snapshots.rs`) could not exist.
    ///
    /// One interner per compile makes the name injective over symbols
    /// today; the symbol index breaks a tie should that ever change, so
    /// the order never falls back to the map's.
    pub(crate) fn variables_in_name_order(&self, state: &FuncState) -> Vec<nsl_ast::Symbol> {
        let mut syms: Vec<nsl_ast::Symbol> = state.variables.keys().copied().collect();
        syms.sort_by_key(|&sym| (self.resolve_sym(sym), string_interner::Symbol::to_usize(sym.0)));
        syms
    }

    pub(crate) fn resolve_source_ad_model_type_name(
        &self,
        state: &FuncState,
        sym: nsl_ast::Symbol,
    ) -> Option<String> {
        self.models
            .model_var_types
            .get(&sym)
            .cloned()
            .or_else(|| {
                state.variable_types.get(&sym).and_then(|ty| match ty {
                    Type::Model { name, .. } | Type::Struct { name, .. } => {
                        Some(self.resolve_sym(*name).to_string())
                    }
                    _ => None,
                })
            })
            .filter(|name| self.types.struct_layouts.contains_key(name))
    }

    fn resolve_source_ad_expr_name(&self, expr: ExprId) -> Option<String> {
        match *self.arena.expr_kind(expr) {
            ExprKind::Ident(sym) => Some(self.resolve_sym(sym).to_string()),
            ExprKind::MemberAccess { object, member } => {
                let prefix = self.resolve_source_ad_expr_name(object)?;
                let member_name = self.resolve_sym(member).to_string();
                Some(format!("{}.{}", prefix, member_name))
            }
            _ => None,
        }
    }

    pub(crate) fn resolve_source_ad_expr_var_id(
        &self,
        extractor: &crate::source_ad::WengertExtractor<'_>,
        expr: ExprId,
    ) -> Option<crate::wengert::VarId> {
        match *self.arena.expr_kind(expr) {
            ExprKind::Ident(sym) => extractor.symbol_var_map().get(&sym).copied(),
            ExprKind::MemberAccess { .. } => {
                let name = self.resolve_source_ad_expr_name(expr)?;
                extractor
                    .named_param_var_ids()
                    .iter()
                    .find_map(|(compound_name, vid)| (compound_name == &name).then_some(*vid))
                    .or_else(|| {
                        extractor
                            .wengert_list()
                            .var_names
                            .iter()
                            .enumerate()
                            .find_map(|(vid, existing_name)| {
                                (existing_name.as_deref() == Some(name.as_str()))
                                    .then_some(vid as crate::wengert::VarId)
                            })
                    })
            }
            _ => None,
        }
    }

    pub(crate) fn load_source_ad_named_param(
        &self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
        compound_name: &str,
    ) -> Option<Value> {
        let (root_sym, plan) = self.plan_source_ad_named_param(state, compound_name)?;
        let (root_var, _) = state.variables[&root_sym];
        let root_ptr = builder.use_var(root_var);
        emit_field_plan(builder, root_ptr, &plan)
    }

    /// [`Self::load_source_ad_named_param`] as data: the root variable the
    /// compound name starts at and the walk from it. `None` when the root,
    /// its model type or that type's layout does not resolve, in which case
    /// the loader emits nothing at all.
    pub(crate) fn plan_source_ad_named_param(
        &self,
        state: &FuncState,
        compound_name: &str,
    ) -> Option<(nsl_ast::Symbol, FieldPlan)> {
        let root_name = compound_name.split('.').next()?;
        let (&root_sym, _) = state
            .variables
            .iter()
            .find(|(sym, _)| self.resolve_sym(**sym) == root_name)?;
        let model_type_name = self.resolve_source_ad_model_type_name(state, root_sym)?;
        let layout = self.types.struct_layouts.get(&model_type_name)?;
        Some((root_sym, self.plan_nested_field(layout, &model_type_name, compound_name)))
    }
}

/// A nested-field walk as data: the steps [`Compiler::plan_nested_field`]
/// took, and whether the last one reached the named field. Planning code
/// holds these and knows, without a builder, which fields resolve.
#[derive(Clone, Debug)]
pub(crate) struct FieldPlan {
    pub(crate) steps: Vec<FieldStep>,
    pub(crate) resolved: bool,
    /// A field on the way can be null (see [`Compiler::emit_field_walk`]).
    pub(crate) may_be_unset: bool,
}

/// One step of a [`FieldPlan`], applied to the running pointer.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FieldStep {
    /// Load the i64 element pointer of an inline fixed array at `offset`.
    ArrayElement { offset: i32 },
    /// Point at an inline fixed array's base, `offset` bytes in (no load).
    InlineArrayBase { offset: i64 },
    /// Load a struct field of type `ty` at `offset`.
    Load { ty: cranelift_codegen::ir::Type, offset: i32 },
    /// Load the adapter side-table pointer at `slot_offset`, then the
    /// adapter tensor at `byte_offset` in it.
    AdapterSlot { slot_offset: i32, byte_offset: i32 },
}

/// Emit a [`FieldPlan`]'s steps from `base_ptr`, in order, and return the
/// field's value if the plan resolved. An unresolved plan still emits its
/// steps: [`Compiler::load_nested_field`] always emitted the loads it made
/// before a component failed, and the IR keeps them.
pub(crate) fn emit_field_plan(builder: &mut FunctionBuilder, base_ptr: Value, plan: &FieldPlan) -> Option<Value> {
    let flags = cranelift_codegen::ir::MemFlagsData::trusted();
    let mut current = base_ptr;
    for step in &plan.steps {
        current = match *step {
            FieldStep::ArrayElement { offset } => builder.ins().load(cl_types::I64, flags, current, offset),
            FieldStep::InlineArrayBase { offset } => builder.ins().iadd_imm_s(current, offset),
            FieldStep::Load { ty, offset } => builder.ins().load(ty, flags, current, offset),
            FieldStep::AdapterSlot { slot_offset, byte_offset } => {
                let table = builder.ins().load(cl_types::I64, flags, current, slot_offset);
                builder.ins().load(cl_types::I64, flags, table, byte_offset)
            }
        };
    }
    plan.resolved.then_some(current)
}

/// The address of the field a resolved [`FieldPlan`] ends at, with bit 0 set
/// when it is in an adapter side table. `None` for an unresolved plan.
pub(crate) fn emit_field_slot(
    builder: &mut FunctionBuilder,
    base_ptr: Value,
    plan: &FieldPlan,
) -> Option<Value> {
    let flags = cranelift_codegen::ir::MemFlagsData::trusted();
    let (last, before) = plan.steps.split_last().filter(|_| plan.resolved)?;
    let before = FieldPlan { steps: before.to_vec(), resolved: true, may_be_unset: false };
    let current = emit_field_plan(builder, base_ptr, &before)?;
    Some(match *last {
        FieldStep::ArrayElement { offset } | FieldStep::Load { offset, .. } => {
            builder.ins().iadd_imm_s(current, i64::from(offset))
        }
        FieldStep::InlineArrayBase { .. } => return None,
        FieldStep::AdapterSlot { slot_offset, byte_offset } => {
            let table = builder.ins().load(cl_types::I64, flags, current, slot_offset);
            builder.ins().iadd_imm_s(table, i64::from(byte_offset) | 1)
        }
    })
}

/// Simple glob matching supporting `*` (any sequence) and `?` (single char) wildcards.
pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
    let pb = pattern.as_bytes();
    let tb = text.as_bytes();
    let mut pi = 0usize;
    let mut ti = 0usize;
    let mut star_pi = usize::MAX;
    let mut star_ti = 0usize;

    while ti < tb.len() {
        if pi < pb.len() && (pb[pi] == b'?' || pb[pi] == tb[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pb.len() && pb[pi] == b'*' {
            star_pi = pi;
            star_ti = ti;
            pi += 1;
        } else if star_pi != usize::MAX {
            pi = star_pi + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pb.len() && pb[pi] == b'*' {
        pi += 1;
    }
    pi == pb.len()
}

/// Derive [`crate::cpdt_optim::AdamWHyperparams`] from a `@train` block's
/// optimizer section — via the SAME resolver the train lowering consumes,
/// so this can no longer drift from the main parse (pre-contract it was an
/// independent third parse: first-section-wins where the lowering was
/// last-wins, int-tolerant where the lowering was float-only, and unknown
/// kwargs silently ignored).
///
/// Returns library defaults when:
/// - `train` is `None`
/// - the sections fail the optimizer contract (the train lowering itself
///   is the refusal site — CPDT output never outlives a refused compile)
/// - the optimizer is not `AdamW`
///
/// `lr` and `weight_decay` are intentionally NOT read here — CPDT's
/// hyperparams cover only the running-moment constants.
///
/// Takes the `Interner` directly so this helper stays free-standing (callable
/// from `invoke_cpdt_if_enabled` via `&compiler.interner`) and is
/// straightforward to unit-test with a local `Interner`. Missing symbols
/// resolve to `"<unknown>"` to mirror `Compiler::resolve_sym`.
#[cfg(feature = "experimental-cpdt")]
pub(crate) fn adamw_from_train_block(
    arena: &AstArena,
    train: Option<&nsl_ast::block::TrainBlock>,
    interner: &nsl_lexer::Interner,
) -> crate::cpdt_optim::AdamWHyperparams {
    let mut hp = crate::cpdt_optim::AdamWHyperparams::default();

    let Some(train) = train else {
        return hp;
    };

    let Ok(cfg) = nsl_semantic::optim_config::resolve_optim_config(
        arena,
        train.sections,
        train.span,
        &|sym| interner.resolve(sym.0).unwrap_or("<unknown>").to_string(),
        nsl_semantic::train_config::TrainConfigPurpose::UserTrainBlock,
    ) else {
        return hp;
    };
    if cfg.optimizer.kind != nsl_semantic::optim_config::OptimizerKind::AdamW {
        return hp;
    }

    hp.beta1 = cfg.optimizer.beta1;
    hp.beta2 = cfg.optimizer.beta2;
    hp.eps = cfg.optimizer.eps;
    hp
}

#[cfg(test)]
mod tests {
    use super::{classify_source_ad_param_name, SourceAdParamDiagnosticKind};
    use std::collections::HashSet;

    #[test]
    fn source_ad_param_classification_separates_tensor_and_non_tensor_noise() {
        // `m.blocks.0.pos_cache` and `m.blocks.0.attn.rope.inv_freq` stand
        // for `buffer` fields excluded from the trainable set by FieldKind::Buffer.
        let tensor_paths: HashSet<String> = [
            "m.blocks.0.attn.wq".to_string(),
            "m.blocks.0.attn._dropout_p".to_string(),
            "m.blocks.0.attn.rope.inv_freq".to_string(),
            "m.blocks.0.pos_cache".to_string(),
        ]
        .into_iter()
        .collect();
        let trainable: HashSet<String> = [
            "m.blocks.0.attn.wq".to_string(),
            "m.blocks.0.attn._dropout_p".to_string(),
        ]
        .into_iter()
        .collect();

        let classify = |name: &str| classify_source_ad_param_name(name, &tensor_paths, &trainable);
        assert_eq!(classify("m.blocks.0.attn.wq"), SourceAdParamDiagnosticKind::Trainable);
        assert_eq!(classify("m.blocks.0.attn._dropout_p"), SourceAdParamDiagnosticKind::Trainable);
        assert_eq!(
            classify("m.blocks.0.attn.rope.inv_freq"),
            SourceAdParamDiagnosticKind::IgnoredConfig,
        );
        assert_eq!(classify("m.blocks.0.pos_cache"), SourceAdParamDiagnosticKind::IgnoredConfig);
        assert_eq!(classify("m.blocks.0.attn_norm.eps"), SourceAdParamDiagnosticKind::IgnoredNonTensor);
    }
}

#[cfg(all(test, feature = "experimental-cpdt"))]
mod cpdt_tests {
    use super::adamw_from_train_block;
    use nsl_ast::arena::{AstArena, ExprId};
    use nsl_ast::block::{TrainBlock, TrainSection};
    use nsl_ast::expr::{Arg, ExprKind};
    use nsl_ast::{Span, Symbol};
    use nsl_lexer::Interner;

    fn mk_arg(name: Option<Symbol>, value: ExprId) -> Arg {
        Arg {
            name,
            value,
            span: Span::dummy(),
        }
    }

    #[test]
    fn adamw_hyperparams_default_when_no_train_block() {
        let interner: Interner = Interner::new();
        let arena = AstArena::new();
        let hp = adamw_from_train_block(&arena, None, &interner);
        let d = crate::cpdt_optim::AdamWHyperparams::default();
        assert!((hp.beta1 - d.beta1).abs() < 1e-12);
        assert!((hp.beta2 - d.beta2).abs() < 1e-12);
        assert!((hp.eps - d.eps).abs() < 1e-12);
    }

    #[test]
    fn adamw_hyperparams_derived_from_train_block() {
        let mut interner: Interner = Interner::new();
        let mut arena = AstArena::new();
        let adamw_sym = Symbol(interner.get_or_intern("AdamW"));
        let beta1_sym = Symbol(interner.get_or_intern("beta1"));
        let beta2_sym = Symbol(interner.get_or_intern("beta2"));

        // optimizer = AdamW(beta1=0.85, beta2=0.99)
        let callee = arena.alloc_expr(ExprKind::Ident(adamw_sym), Span::dummy());
        let v1 = arena.alloc_expr(ExprKind::FloatLiteral(0.85), Span::dummy());
        let v2 = arena.alloc_expr(ExprKind::FloatLiteral(0.99), Span::dummy());
        let args = arena.alloc_args([mk_arg(Some(beta1_sym), v1), mk_arg(Some(beta2_sym), v2)]);
        let opt_call = arena.alloc_expr(ExprKind::Call { callee, args }, Span::dummy());

        let config = arena.alloc_args(std::iter::empty());
        let sections = arena.alloc_train_sections([TrainSection::Optimizer(opt_call)]);
        let train = TrainBlock {
            config,
            sections,
            span: Span::dummy(),
        };

        let hp = adamw_from_train_block(&arena, Some(&train), &interner);
        let d = crate::cpdt_optim::AdamWHyperparams::default();
        assert!((hp.beta1 - 0.85).abs() < 1e-12, "beta1 = {}", hp.beta1);
        assert!((hp.beta2 - 0.99).abs() < 1e-12, "beta2 = {}", hp.beta2);
        // eps was not overridden — should stay at library default.
        assert!((hp.eps - d.eps).abs() < 1e-12, "eps = {}", hp.eps);
    }

    #[test]
    fn adamw_hyperparams_default_when_block_fails_the_contract() {
        // AdamW(beta1=0.85, lrr=0.01): the typo'd kwarg fails
        // resolve_optim_config, so CPDT sees library defaults — never the
        // half-parsed beta1. (The train lowering itself refuses the block,
        // so those defaults cannot train anything; pre-contract this
        // helper would have silently returned beta1=0.85 while the typo
        // trained at the default lr.)
        let mut interner: Interner = Interner::new();
        let mut arena = AstArena::new();
        let adamw_sym = Symbol(interner.get_or_intern("AdamW"));
        let beta1_sym = Symbol(interner.get_or_intern("beta1"));
        let lrr_sym = Symbol(interner.get_or_intern("lrr"));

        let callee = arena.alloc_expr(ExprKind::Ident(adamw_sym), Span::dummy());
        let v1 = arena.alloc_expr(ExprKind::FloatLiteral(0.85), Span::dummy());
        let v2 = arena.alloc_expr(ExprKind::FloatLiteral(0.01), Span::dummy());
        let args = arena.alloc_args([mk_arg(Some(beta1_sym), v1), mk_arg(Some(lrr_sym), v2)]);
        let opt_call = arena.alloc_expr(ExprKind::Call { callee, args }, Span::dummy());

        let config = arena.alloc_args(std::iter::empty());
        let sections = arena.alloc_train_sections([TrainSection::Optimizer(opt_call)]);
        let train = TrainBlock {
            config,
            sections,
            span: Span::dummy(),
        };

        let hp = adamw_from_train_block(&arena, Some(&train), &interner);
        let d = crate::cpdt_optim::AdamWHyperparams::default();
        assert!(
            (hp.beta1 - d.beta1).abs() < 1e-12,
            "contract-refused block must not leak half-parsed values"
        );
    }

    #[test]
    fn adamw_hyperparams_falls_back_for_non_adamw_optimizer() {
        // SGD(momentum=0.9) should yield library defaults — no silent β1 override.
        let mut interner: Interner = Interner::new();
        let mut arena = AstArena::new();
        let sgd_sym = Symbol(interner.get_or_intern("SGD"));
        let momentum_sym = Symbol(interner.get_or_intern("momentum"));

        let callee = arena.alloc_expr(ExprKind::Ident(sgd_sym), Span::dummy());
        let v1 = arena.alloc_expr(ExprKind::FloatLiteral(0.9), Span::dummy());
        let args = arena.alloc_args([mk_arg(Some(momentum_sym), v1)]);
        let opt_call = arena.alloc_expr(ExprKind::Call { callee, args }, Span::dummy());

        let config = arena.alloc_args(std::iter::empty());
        let sections = arena.alloc_train_sections([TrainSection::Optimizer(opt_call)]);
        let train = TrainBlock {
            config,
            sections,
            span: Span::dummy(),
        };

        let hp = adamw_from_train_block(&arena, Some(&train), &interner);
        let d = crate::cpdt_optim::AdamWHyperparams::default();
        assert!((hp.beta1 - d.beta1).abs() < 1e-12);
        assert!((hp.beta2 - d.beta2).abs() < 1e-12);
        assert!((hp.eps - d.eps).abs() < 1e-12);
    }
}
