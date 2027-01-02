pub(crate) mod access;
mod advanced;
mod array_ops;
mod binary_ops;
mod calls;
mod literals;
mod scalar;

use literals::Elements;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::ownership_expr::Ownership;
use crate::types::{is_block_filled, is_float_type};
use nsl_ast::arena::{AstArena, ExprId};
use nsl_ast::expr::{Arg, ExprKind, FStringPart};
use nsl_ast::operator::{BinOp, UnaryOp};
use nsl_semantic::types::Type;

/// `expr` without the parentheses around it: `(x.max(0))` owns its result as
/// `x.max(0)` does.
fn unparenthesized(arena: &AstArena, mut expr: ExprId) -> ExprId {
    while let ExprKind::Paren(inner) = *arena.expr_kind(expr) {
        expr = inner;
    }
    expr
}

/// Free-function builtins whose result is always an owning reference: a fresh
/// tensor, or a view that holds its own count on its source. None of them
/// keeps its arguments. A missing entry costs a leak; a wrong one, a
/// use-after-free.
pub(crate) fn builtin_returns_owned_ref(name: &str) -> bool {
    matches!(
        name,
        "exp"
            | "log"
            | "sqrt"
            | "sin"
            | "cos"
            | "empty"
            | "abs"
            | "sign"
            | "neg"
            | "zeros"
            | "ones"
            | "full"
            | "rand"
            | "randn"
            | "arange"
            | "zeros_like"
            | "relu"
            | "gelu"
            | "silu"
            | "sigmoid"
            | "tensor_sin"
            | "tensor_cos"
            | "rotate_half"
            | "rope"
            | "tanh"
            | "softmax"
            | "log_softmax"
            | "mean"
            | "sum"
            | "matmul"
            // The attention family always finishes on a fresh
            // `nsl_tensor_matmul(attn_weights, v)` (or the fused
            // flash kernel's fresh output), so the result is an
            // owning ref. Their absence here made
            // `return scaled_dot_product_attention(...)` take
            // the Unknown-ownership arm in stmt.rs's Return
            // handler, which RETAINS — double-owning the result
            // so the caller's single free left one reference
            // behind. That stranded one attention output per
            // call (caught by fn_lifetime_leak_gate).
            //
            // NOTE: this allowlist is hand-maintained and drifts
            // silently — a missing fresh-result builtin costs a
            // leak, never a crash, so nothing fails loudly. New
            // fresh-result builtins belong here.
            | "scaled_dot_product_attention"
            | "scaled_dot_product_attention_masked"
            | "scaled_dot_product_attention_packed"
            // The free-function forms of the shape/view and
            // materialise family (roadmap item 1 residual,
            // 2026-07-28). Each entry verified against its
            // runtime implementation, because a wrong entry
            // here is a use-after-free rather than a leak:
            // - contiguous → nsl_tensor_contiguous: fresh
            //   tensor, or the receiver AFTER
            //   refcount.fetch_add(1) when already contiguous
            //   — a counted reference either way.
            // - unsqueeze → nsl_tensor_unsqueeze: view via
            //   new_view_i64 (fresh handle + root refcount
            //   bump).
            // - tensor_slice → nsl_tensor_slice: fresh output
            //   on both the CPU (publish) and GPU
            //   (gpu_slice_f32_with_shape / device-roundtrip)
            //   paths. NOTE the spelling: the free-function
            //   form is `tensor_slice(t, d, s, e)`
            //   (expr/calls.rs early return; builtins.rs) —
            //   there is no free function named `slice`, and
            //   a `"slice"` entry here is dead (review
            //   finding on 734c548e).
            // - stack/tensor_cat → nsl_tensor_{stack,cat}:
            //   fresh output, CPU and GPU paths.
            // - cumsum → nsl_tensor_cumsum, argmax →
            //   nsl_tensor_argmax: fresh via
            //   create_tensor_with_shape_rs*.
            // - causal_mask → nsl_tensor_causal_mask: fresh
            //   via publish.
            // Measured before this entry: the method chain
            // `x.transpose(0,1).contiguous().sum()` retained
            // 1 block/call while the free-function spelling
            // `contiguous(x.transpose(0,1)).sum()` retained 2
            // — same runtime call, different books.
            // - squeeze → nsl_tensor_squeeze: view via new_view_i64.
            // - reshape/transpose → nsl_tensor_{reshape,transpose}: view/owned.
            | "contiguous"
            | "unsqueeze"
            | "squeeze"
            | "reshape"
            | "transpose"
            | "tensor_slice"
            | "slice"
            | "stack"
            | "tensor_cat"
            | "cat"
            | "cumsum"
            | "argmax"
            | "causal_mask"
            // The stdlib RETURN-position builtins (Coder-50M
            // TransformerBlock residual, 2026-07-28). A
            // compiled fn's Return arm retains any result it
            // cannot prove owning, so `return rmsnorm(...)` /
            // `return dropout(...)` double-owned their fresh
            // outputs: the caller's single free left rc=1 and
            // the block stranded — 4 blocks per TB call (two
            // RMSNorm outputs + two eval-dropout clones), 32
            // of Coder-50M's +33 blocks/forward. Same class
            // as the scaled_dot_product_attention entry
            // above. Per-runtime verification:
            // - rmsnorm → nsl_tensor_rmsnorm: fresh via
            //   gpu_rmsnorm_f32 / publish on CPU; frees its
            //   own contiguous/device temps.
            // - dropout → nsl_tensor_dropout: eval/p==0
            //   returns nsl_tensor_clone, which ALWAYS
            //   allocates ("clone always allocates to
            //   maintain memory accounting invariants");
            //   training paths are fresh kernel outputs. The
            //   codegen-level `.clone()` FBIP elision does
            //   not apply — this free-function form always
            //   reaches the runtime FFI.
            // - layernorm/bias_add/embedding_lookup →
            //   publish-fresh on every path; gather → fresh
            //   on GPU and CPU (create_tensor_with_shape).
            | "rmsnorm"
            | "dropout"
            | "layernorm"
            | "bias_add"
            | "gather"
            | "embedding_lookup"
            // The remaining sampling family (device-blind
            // sampling fix, 2026-07-28). `return
            // multinomial(x, 1)` / `return lt_scalar(x, p)`
            // took the Unknown arm and double-owned — 1
            // strand per call each (sampling_device_gate).
            // Per-runtime verification:
            // - lt_scalar → nsl_tensor_lt_scalar: fresh via
            //   create_tensor_with_shape_rs_dtype; the GPU
            //   arm returns the fresh upload from
            //   redirect_gpu_input_to_host.
            // - multinomial → nsl_tensor_multinomial: fresh
            //   via create_tensor_with_shape_rs; GPU arm as
            //   above.
            // `topk` is deliberately ABSENT: it returns a
            // DICT handle, not a tensor — listing it would
            // hand the dict to nsl_tensor_free.
            | "lt_scalar"
            | "multinomial"
            // The NumPy / PyTorch array builtins (`tensor/array_ops.rs`), all
            // fresh. `max`, `min`, `floor`, `ceil` and `round` of numbers
            // are numbers, which the callers' tensor-type filter leaves out.
            | "tensor"
            | "ones_like"
            | "full_like"
            // The argument itself (with a new reference) when nothing is
            // converted.
            | "cast_like"
            | "half_to_f32"
            | "one_hot"
            | "randint"
            | "randperm"
            | "eye"
            | "linspace"
            | "max"
            | "min"
            | "argmin"
            | "reduce_max"
            | "floor"
            | "ceil"
            | "round"
    )
}

/// Whether a tensor method's result is an OWNING reference the caller must
/// release.
///
/// Covers every method `compile_tensor_method_call` (`expr/advanced.rs`) can
/// lower — `every_tensor_method_is_classified` enforces that direction. The
/// converse does NOT hold and is not enforced: the reduction/elementwise names
/// below are inherited from the predecessor allowlist and most of them
/// (`exp`, `relu`, `softmax`, ...) are not dispatchable as methods at all —
/// `x.relu()` fails with "unknown tensor method". They are harmless and are
/// kept so the classification survives if method forms are ever added.
///
/// `Some(true)`  — caller owns a reference; failing to free it leaks.
/// `Some(false)` — result may alias the receiver, or is not a tensor at all;
///                 freeing it would double-free or corrupt.
/// `None`        — unclassified. `every_tensor_method_is_classified` in
///                 `tests/tensor_method_ownership.rs` fails on any dispatchable
///                 method that lands here, so the table cannot silently fall
///                 behind the dispatcher.
///
/// # Why this is a table and not an allowlist
///
/// It used to be a bare `matches!` allowlist carrying its own warning: *"this
/// allowlist is hand-maintained and drifts silently — a missing fresh-result
/// builtin costs a leak, never a crash, so nothing fails loudly."* That is
/// exactly what happened. The entire shape/view family was absent, so every
/// such call in NESTED position produced a handle nothing ever freed. In
/// `nsl.nn.gqa`'s `GroupedQueryAttention::forward`,
///
/// ```text
/// let q4    = q.reshape([...]).transpose(1, 2)          # reshape result is anonymous
/// let k_exp = k5.expand([...]).contiguous().reshape([...])  # expand AND contiguous are
/// ```
///
/// there are seven anonymous intermediates. Registering them recovered 3 of
/// the 8 blocks retained per call (24 MB -> 16 MB), ×8 layers on every
/// Coder-50M forward. NOT one block per intermediate: a view shares the root's
/// data pointer, so leaked *handles* and leaked *blocks* do not correspond.
/// The remaining 4 blocks per call were closed on 2026-07-28: the semantic
/// member table typed `expand`/`contiguous` (and the rest of this family)
/// results as Unknown, which made `track_owned_tensor_expr_result`'s
/// result-type filter drop links this table had already classified owning —
/// see `the_gqa_residual_is_closed_exactly` in view_chain_leak_gate.rs and
/// the member table in nsl-semantic/src/checker/ops.rs.
///
/// The classification is a property of the RUNTIME function, so each entry
/// records why. Do not add an entry without reading the implementation.
///
/// # The free-function forms
///
/// This table governs METHOD calls only. The free-function spellings
/// (`contiguous(t)`, `unsqueeze(t,d)`, `tensor_slice(t,..)`, `stack(l,d)`,
/// `tensor_cat(l,d)`, `cumsum(t,d)`, ...) take dedicated early-return paths
/// in `expr/calls.rs` and are classified by the `ExprKind::Ident` allowlist
/// in `expr_result_is_owned_temporary` below — kept in sync per-function,
/// gated by `free_function_chain_links_do_not_strand_per_call`. A wrong entry
/// THERE is a use-after-free rather than a leak, so entries are only added
/// with a per-function read of the runtime.
pub(crate) fn tensor_method_returns_owned_ref(method: &str) -> Option<bool> {
    let owned = match method {
        // ── Reductions and elementwise maths: freshly allocated results. ──
        "sum" | "mean" | "exp" | "log" | "sqrt" | "abs" | "relu" | "gelu" | "silu"
        | "sigmoid" | "tanh" | "softmax" | "log_softmax" => true,
        // `nsl_tensor_{extreme,arg_extreme,rounding}` (`tensor/array_ops.rs`)
        // allocate their results.
        "max" | "min" | "argmax" | "argmin" | "floor" | "ceil" | "round" => true,

        // ── Shape / view family (`tensor/shape_ops.rs`). ──
        //
        // A "view" is still an OWNING reference: `NslTensor::new_view_i64`
        // allocates a fresh handle AND bumps the root owner's refcount, so the
        // caller holds a real reference and must release it.
        "reshape" | "transpose" | "unsqueeze" | "squeeze" => true,
        // `expand` likewise shares the data pointer and bumps the root's
        // refcount (shape_ops.rs, "ZERO-COPY: share data pointer, bump the
        // root owner's refcount to keep it alive").
        "expand" => true,
        // `contiguous` is the subtle one and the reason this needs prose. When
        // the tensor is ALREADY contiguous it returns `tensor_ptr` — the
        // receiver itself — which looks like an aliasing hazard. It is not:
        // it does `t.refcount.fetch_add(1)` *before* returning, so the caller
        // owns a counted reference either way. Not freeing it is the leak.
        "contiguous" => true,
        // Both return a freshly built tensor, never the receiver.
        "select" | "slice" => true,
        // `nsl_tensor_cumsum` (sampling.rs) allocates via
        // `create_tensor_with_shape_rs_dtype`.
        "cumsum" => true,

        // ── Results that can be the receiver's own handle. ──
        //
        // `.to()` with the dtype or device the receiver already has copies
        // nothing, and a `.clone()` elided under ownership lowering returns
        // the receiver. Both count the reference first (the runtime in
        // `nsl_tensor_to_{dtype,custom_dtype,device}`, the advanced.rs arm
        // with `nsl_tensor_retain`), so each result is the caller's to
        // release, as with `contiguous`. An uncounted one is a
        // use-after-free here. (A model's `.to()` returns the model itself;
        // it is not a tensor and never reaches this table.)
        "clone" | "to" => true,
        // Not tensors: `.item()` yields a scalar, `.shape` an NslList. The
        // caller's tensor-type filter would reject them anyway; they are named
        // here so the completeness gate has something to match.
        "item" | "shape" => false,

        _ => return None,
    };
    Some(owned)
}

/// The error for a module-level binding named inside a function or method.
fn unseen_module_binding(name: &str) -> CodegenError {
    CodegenError::new(format!(
        "'{name}' is bound at the module's top level, which a function or a \
         model method does not see: only a module `const` whose value is a \
         literal (int, float, bool or string, or arithmetic on them) is \
         visible there. Pass '{name}' as an argument."
    ))
}

impl Compiler<'_> {
    /// The value of a module `const` at a use site, in the machine type the
    /// checker gave the name there (`const PI: f32 = ...` is an f32).
    fn compile_module_const(
        &mut self,
        builder: &mut FunctionBuilder,
        expr: ExprId,
        c: &crate::compiler::ModuleConst,
    ) -> Result<Value, CodegenError> {
        use crate::compiler::ModuleConst as C;
        let ty = self.node_type(self.arena.expr_id(expr)).clone();
        let numeric = matches!(
            ty,
            Type::Int
                | Type::Int64
                | Type::Int32
                | Type::Int16
                | Type::Int8
                | Type::Int4
                | Type::Uint8
                | Type::Float
                | Type::F64
                | Type::F32
                | Type::Fp16
                | Type::Bf16
                | Type::Fp8E4m3
                | Type::Fp8E5m2
        );
        let cl = if numeric { crate::types::nsl_type_to_cl(&ty) } else { cl_types::I64 };
        let int_const = |builder: &mut FunctionBuilder, t: cl_types::Type, v: i64| {
            let bits = t.bits();
            let v = if bits < 64 { v & ((1i64 << bits) - 1) } else { v };
            builder.ins().iconst(t, v)
        };
        Ok(match c {
            C::Int(v) => match cl {
                t if t == cl_types::F64 => builder.ins().f64const(*v as f64),
                t if t == cl_types::F32 => builder.ins().f32const(*v as f32),
                t if t.is_int() => int_const(builder, t, *v),
                _ => builder.ins().iconst(cl_types::I64, *v),
            },
            C::Float(v) => match cl {
                t if t == cl_types::F32 => builder.ins().f32const(*v as f32),
                _ => builder.ins().f64const(*v),
            },
            C::Bool(v) => builder.ins().iconst(cl_types::I8, i64::from(*v)),
            C::Str(v) => {
                let v = v.clone();
                return self.compile_string_literal(builder, &v);
            }
        })
    }

    /// Compile one expression. An error raised beneath it leaves here
    /// pointing at the innermost expression that was being compiled (see
    /// `compile_stmt`; `CodegenError::with_span_if_unset` keeps the first
    /// span attached on the way out).
    pub fn compile_expr(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
    ) -> Result<Value, CodegenError> {
        let span = self.arena.expr_span(expr);
        let value = self
            .compile_expr_dispatch(builder, state, expr)
            .map_err(|e| e.with_span_if_unset(span))?;
        self.take_tuple_reference(builder, state, expr, value)?;
        self.take_statement_hold(builder, state, expr, value)?;
        Ok(value)
    }

    fn compile_expr_dispatch(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
    ) -> Result<Value, CodegenError> {
        // Auto-fusion: check for fusible chains before normal dispatch
        if let Some(fused_result) = self.try_auto_fuse(builder, state, expr)? {
            return Ok(fused_result);
        }

        let expr_node_id = self.arena.expr_id(expr);
        let expr_span = self.arena.expr_span(expr);
        match *self.arena.expr_kind(expr) {
            ExprKind::IntLiteral(n) => Ok(builder.ins().iconst(cl_types::I64, n)),
            ExprKind::FloatLiteral(f) => Ok(builder.ins().f64const(f)),
            ExprKind::BoolLiteral(b) => {
                Ok(builder.ins().iconst(cl_types::I8, if b { 1 } else { 0 }))
            }
            ExprKind::StringLiteral(s) => {
                let s = self.arena.str(s).to_string();
                self.compile_string_literal(builder, &s)
            }
            ExprKind::NoneLiteral => Ok(builder.ins().iconst(cl_types::I64, 0)),

            ExprKind::Ident(sym) => {
                if state.dataloader_symbols.contains(&sym) && !state.flags.loader_handle_ok {
                    return Err(CodegenError::new(format!(
                        "`{}` is a data loader, which cannot be stored in a value; iterate it with \
                         `for batch in {0}:` in the function that creates it",
                        self.resolve_sym(sym)
                    )));
                }
                if let Some((var, _)) = state.variables.get(&sym) {
                    let var = *var;
                    let val = builder.use_var(var);
                    let ident_ty = self.node_type(expr_node_id).clone();
                    if ident_ty.is_tensor() || ident_ty.is_indeterminate() {
                        self.set_ownership(
                            builder,
                            state,
                            val,
                            Ownership::BorrowedFromVar(var),
                        );
                    }
                    if let Some(ref lowering) = state.ownership.lowering
                        && lowering.should_free_at_consumption(&sym)
                        && !state.param_symbols.contains(&sym)
                        && !state.non_owning_symbols.contains(&sym)
                    {
                        state.ownership.linear_consume_pending.push(val);
                    }
                    Ok(val)
                } else {
                    let name = self.resolve_sym(sym).to_string();
                    if name == "cuda" {
                        return Ok(builder.ins().iconst(cl_types::I64, 1));
                    }
                    if name == "cpu" {
                        return Ok(builder.ins().iconst(cl_types::I64, 0));
                    }
                    if let Some(dtype_id) = self.resolve_custom_dtype(&name) {
                        return Ok(builder.ins().iconst(cl_types::I64, dtype_id as i64));
                    }
                    if let Some(c) = self.types.module_consts.get(&sym).cloned() {
                        return self.compile_module_const(builder, expr, &c);
                    }
                    if let Some(tag) = self.lookup_enum_variant_tag(&name) {
                        self.refuse_variant_constructor_value(expr, &name)?;
                        Ok(builder.ins().iconst(cl_types::I64, tag))
                    } else if let Some(&(func_id, _)) = self.registry.functions.get(&name) {
                        self.function_reference(builder, expr, func_id)
                    } else if self.types.module_bindings.contains_key(&(expr_span.file_id, sym)) {
                        Err(unseen_module_binding(&name))
                    } else {
                        Err(CodegenError::new(format!("undefined variable '{name}'")))
                    }
                }
            }

            ExprKind::BinaryOp { left, op, right } => {
                if matches!(op, BinOp::Eq | BinOp::NotEq) && self.is_tuple(left) {
                    Self::read_tuple(&self.arena, state, left);
                    Self::read_tuple(&self.arena, state, right);
                }
                self.compile_binary_op(builder, state, left, op, right, expr)
            }
            ExprKind::UnaryOp { op, operand } => self.compile_unary_op(builder, state, op, operand),
            ExprKind::Call { callee, args } => {
                let args = self.arena.args(args).to_vec();
                let ffi_counter_before = self.ffi_emission_counter;
                let passed = self.pass_tuples(state, callee, args.iter().map(|a| a.value));
                let result = self.compile_call(builder, state, callee, &args, expr)?;
                self.register_dispatch_result_ownership(builder, state, result, ffi_counter_before);
                self.release_passed_tuples(builder, state, passed)?;
                Ok(result)
            }
            ExprKind::MemberAccess { object, member } => {
                self.compile_member_access(builder, state, object, member, expr)
            }
            ExprKind::ListLiteral(elements) => {
                let elements = self.arena.exprs(elements).to_vec();
                let ty = self.node_type(expr_node_id).clone();
                let takes = state.owned.takes_tensors(expr_node_id);
                self.compile_list_literal(builder, state, &elements, &ty, takes)
            }
            ExprKind::Subscript { object, index } => {
                self.compile_subscript(builder, state, object, index, expr)
            }
            ExprKind::ListComp {
                element,
                generators,
            } => {
                let generators = self.arena.comp_gens(generators).to_vec();
                let takes = if state.owned.takes_tensors(expr_node_id) {
                    Elements::Held
                } else {
                    Elements::Stored
                };
                self.compile_list_comp(builder, state, element, &generators, takes)
            }
            ExprKind::Lambda { params, body } => {
                self.compile_lambda(builder, state, expr_node_id, params, body)
            }
            ExprKind::BlockExpr(block) => self.compile_block_expr(builder, state, &block),
            ExprKind::TupleLiteral(elements) => {
                let elements = self.arena.exprs(elements).to_vec();
                let ty = self.node_type(expr_node_id).clone();
                self.compile_tuple_literal(builder, state, &elements, &ty)
            }
            ExprKind::DictLiteral(pairs) => {
                let pairs = self.arena.pair_exprs(pairs).to_vec();
                let ty = self.node_type(expr_node_id).clone();
                self.compile_dict_literal(builder, state, &pairs, &ty)
            }
            ExprKind::Range { .. } => self.compile_range_list(builder, state, expr),
            ExprKind::FString(parts) => {
                let parts = self.arena.fstring_parts(parts).to_vec();
                for &part in &parts {
                    if let FStringPart::Expr(value) = part
                        && self.is_tuple(value)
                    {
                        Self::read_tuple(&self.arena, state, value);
                    }
                }
                self.compile_fstring(builder, state, &parts)
            }
            ExprKind::Paren(inner) => self.compile_expr(builder, state, inner),
            ExprKind::IfExpr {
                condition,
                then_expr,
                else_expr,
            } => self.compile_if_expr(builder, state, condition, then_expr, else_expr, expr),
            ExprKind::Pipe { left, right } => {
                let (callee, rest): (ExprId, Vec<Arg>) = match *self.arena.expr_kind(right) {
                    ExprKind::Call { callee, args } => (callee, self.arena.args(args).to_vec()),
                    _ => (right, Vec::new()),
                };
                let args = std::iter::once(left).chain(rest.iter().map(|a| a.value));
                let passed = self.pass_tuples(state, callee, args);
                let result = self.compile_pipe(builder, state, left, right, expr)?;
                self.release_passed_tuples(builder, state, passed)?;
                Ok(result)
            }

            ExprKind::SelfRef => {
                match &state.self_resolution {
                    crate::context::SelfResolution::StructPointer => {
                        for (sym, (var, _ty)) in &state.variables {
                            if self.resolve_sym(*sym) == "self" {
                                return Ok(builder.use_var(*var));
                            }
                        }
                        Err(CodegenError::new("`self` used outside of model method"))
                    }
                    crate::context::SelfResolution::WeightPtrsArray { .. } => {
                        Err(CodegenError::new(
                            "@export method: bare `self` has no runtime value — only `self.<weight_field>` access is supported",
                        ))
                    }
                }
            }

            ExprKind::TryPropagate(inner) => {
                let val = self.compile_expr(builder, state, inner)?;
                let has = self.compile_call_by_name(builder, "nsl_error_has", &[])?;
                let zero_i8 = builder.ins().iconst(cl_types::I8, 0);
                let is_err = builder.ins().icmp(IntCC::NotEqual, has, zero_i8);
                let err_block = builder.create_block();
                let ok_block = builder.create_block();
                builder.ins().brif(is_err, err_block, &[], ok_block, &[]);

                builder.switch_to_block(err_block);
                builder.seal_block(err_block);
                state.current_block = Some(err_block);
                if state.in_main && state.catch_depth == 0 {
                    self.compile_call_by_name(builder, "nsl_error_abort_if_uncaught", &[])?;
                    builder.ins().jump(ok_block, &[]);
                } else if !state.in_main {
                    self.emit_dummy_fail_return(builder, state)?;
                } else {
                    builder.ins().jump(ok_block, &[]);
                }

                builder.switch_to_block(ok_block);
                builder.seal_block(ok_block);
                state.current_block = Some(ok_block);
                Ok(val)
            }
            ExprKind::Catch { expr: inner, arms } => {
                state.catch_depth += 1;
                let val = self.compile_expr(builder, state, inner);
                state.catch_depth -= 1;
                let val = val?;
                let arms_vec = self.arena.catch_arms(arms).to_vec();
                if arms_vec.is_empty() {
                    return Ok(val);
                }

                let val_cl_type = builder.func.dfg.value_type(val);
                let has = self.compile_call_by_name(builder, "nsl_error_has", &[])?;
                let zero_i8 = builder.ins().iconst(cl_types::I8, 0);
                let is_err = builder.ins().icmp(IntCC::NotEqual, has, zero_i8);

                let no_err_block = builder.create_block();
                let on_err_block = builder.create_block();
                let join_block = builder.create_block();
                builder.append_block_param(join_block, val_cl_type);
                builder.ins().brif(is_err, on_err_block, &[], no_err_block, &[]);

                builder.switch_to_block(no_err_block);
                builder.seal_block(no_err_block);
                builder.ins().jump(join_block, &[val.into()]);

                builder.switch_to_block(on_err_block);
                builder.seal_block(on_err_block);
                state.current_block = Some(on_err_block);

                let tag = self.compile_call_by_name(builder, "nsl_error_tag", &[])?;
                let err_val = self.compile_call_by_name(builder, "nsl_error_take", &[])?;

                let mut terminated = false;
                for arm in &arms_vec {
                    let match_info = self.classify_catch_pattern(arm.pattern);
                    match match_info {
                        CatchPatternMatch::Always { bind_err } => {
                            let saved = bind_err.map(|sym| (sym, state.variables.get(&sym).copied(), state.variable_types.get(&sym).cloned()));
                            if let Some(sym) = bind_err {
                                let var = builder.declare_var(cl_types::I64);
                                builder.def_var(var, err_val);
                                state.variables.insert(sym, (var, cl_types::I64));
                                state.variable_types.insert(sym, Type::Unknown);
                            }
                            let arm_val_raw = self.compile_expr(builder, state, arm.body)?;
                            if let Some((sym, prev_v, prev_t)) = saved {
                                match prev_v {
                                    Some(v) => { state.variables.insert(sym, v); }
                                    None => { state.variables.remove(&sym); }
                                }
                                match prev_t {
                                    Some(t) => { state.variable_types.insert(sym, t); }
                                    None => { state.variable_types.remove(&sym); }
                                }
                            }
                            let cur = state.current_block.unwrap_or(on_err_block);
                            if !is_block_filled(builder, cur) {
                                let coerced = self.coerce_arg(builder, arm_val_raw, val_cl_type);
                                builder.ins().jump(join_block, &[coerced.into()]);
                            }
                            terminated = true;
                            break;
                        }
                        CatchPatternMatch::Tags { tag_names, bind_msg } => {
                            let zero_i64 = builder.ins().iconst(cl_types::I64, 0);
                            let mut any_match = builder.ins().iconst(cl_types::I8, 0);
                            for tname in &tag_names {
                                let expected_ptr = self.compile_string_literal(builder, tname)?;
                                let eq = self.compile_call_by_name(builder, "nsl_str_eq", &[tag, expected_ptr])?;
                                let is_eq = builder.ins().icmp(IntCC::NotEqual, eq, zero_i64);
                                any_match = builder.ins().bor(any_match, is_eq);
                            }
                            let matched_i8 = any_match;
                            let arm_match_block = builder.create_block();
                            let arm_next_block = builder.create_block();
                            builder.ins().brif(matched_i8, arm_match_block, &[], arm_next_block, &[]);

                            builder.switch_to_block(arm_match_block);
                            builder.seal_block(arm_match_block);
                            state.current_block = Some(arm_match_block);
                            let saved = bind_msg.map(|sym| (sym, state.variables.get(&sym).copied(), state.variable_types.get(&sym).cloned()));
                            if let Some(sym) = bind_msg {
                                let empty_msg = self.compile_string_literal(builder, "")?;
                                let has_ptr = builder.ins().icmp(IntCC::NotEqual, err_val, zero_i64);
                                let load_blk = builder.create_block();
                                let no_ptr_blk = builder.create_block();
                                let msg_join = builder.create_block();
                                builder.append_block_param(msg_join, cl_types::I64);
                                builder.ins().brif(has_ptr, load_blk, &[], no_ptr_blk, &[]);
                                builder.switch_to_block(load_blk);
                                builder.seal_block(load_blk);
                                let loaded = builder.ins().load(cl_types::I64, MemFlagsData::trusted(), err_val, 0);
                                builder.ins().jump(msg_join, &[loaded.into()]);
                                builder.switch_to_block(no_ptr_blk);
                                builder.seal_block(no_ptr_blk);
                                builder.ins().jump(msg_join, &[empty_msg.into()]);
                                builder.switch_to_block(msg_join);
                                builder.seal_block(msg_join);
                                state.current_block = Some(msg_join);
                                let msg_val = builder.block_params(msg_join)[0];
                                let var = builder.declare_var(cl_types::I64);
                                builder.def_var(var, msg_val);
                                state.variables.insert(sym, (var, cl_types::I64));
                                state.variable_types.insert(sym, Type::Str);
                            }
                            let arm_val_raw = self.compile_expr(builder, state, arm.body)?;
                            if let Some((sym, prev_v, prev_t)) = saved {
                                match prev_v {
                                    Some(v) => { state.variables.insert(sym, v); }
                                    None => { state.variables.remove(&sym); }
                                }
                                match prev_t {
                                    Some(t) => { state.variable_types.insert(sym, t); }
                                    None => { state.variable_types.remove(&sym); }
                                }
                            }
                            let cur = state.current_block.unwrap_or(arm_match_block);
                            if !is_block_filled(builder, cur) {
                                let coerced = self.coerce_arg(builder, arm_val_raw, val_cl_type);
                                builder.ins().jump(join_block, &[coerced.into()]);
                            }

                            builder.switch_to_block(arm_next_block);
                            builder.seal_block(arm_next_block);
                            state.current_block = Some(arm_next_block);
                        }
                    }
                }

                if !terminated {
                    let cur = state.current_block.unwrap_or(on_err_block);
                    if !is_block_filled(builder, cur) {
                        let zero_i64 = builder.ins().iconst(cl_types::I64, 0);
                        self.compile_call_by_name(builder, "nsl_error_set", &[tag, zero_i64, err_val])?;
                        if !state.in_main {
                            self.emit_dummy_fail_return(builder, state)?;
                        } else {
                            if state.catch_depth == 0 {
                                self.compile_call_by_name(builder, "nsl_error_abort_if_uncaught", &[])?;
                            }
                            builder.ins().jump(join_block, &[val.into()]);
                        }
                    }
                }

                builder.switch_to_block(join_block);
                builder.seal_block(join_block);
                state.current_block = Some(join_block);
                Ok(builder.block_params(join_block)[0])
            }
            ExprKind::Coalesce { lhs, rhs } => {
                state.catch_depth += 1;
                let lval = self.compile_expr(builder, state, lhs);
                state.catch_depth -= 1;
                let lval = lval?;
                let l_cl_ty = builder.func.dfg.value_type(lval);

                let rhs_block = builder.create_block();
                let keep_block = builder.create_block();
                let join_block = builder.create_block();
                builder.append_block_param(join_block, l_cl_ty);

                let has_err = self.compile_call_by_name(builder, "nsl_error_has", &[])?;
                let zero_i8 = builder.ins().iconst(cl_types::I8, 0);
                let is_err = builder.ins().icmp(IntCC::NotEqual, has_err, zero_i8);
                let err_clear_block = builder.create_block();
                let check_null_block = builder.create_block();
                builder.ins().brif(is_err, err_clear_block, &[], check_null_block, &[]);

                builder.switch_to_block(err_clear_block);
                builder.seal_block(err_clear_block);
                state.current_block = Some(err_clear_block);
                self.compile_call_by_name(builder, "nsl_error_take", &[])?;
                builder.ins().jump(rhs_block, &[]);

                builder.switch_to_block(check_null_block);
                builder.seal_block(check_null_block);
                state.current_block = Some(check_null_block);
                if l_cl_ty == cl_types::I64
                    && matches!(
                        self.node_type(self.arena.expr_id(lhs)),
                        Type::Optional(_) | Type::NoneType | Type::Unknown
                    )
                {
                    let is_null = builder.ins().icmp_imm_s(IntCC::Equal, lval, 0);
                    builder.ins().brif(is_null, rhs_block, &[], keep_block, &[]);
                } else {
                    builder.ins().jump(keep_block, &[]);
                }

                builder.switch_to_block(rhs_block);
                builder.seal_block(rhs_block);
                state.current_block = Some(rhs_block);
                let rval_raw = self.compile_expr(builder, state, rhs)?;
                let cur_rhs = state.current_block.unwrap_or(rhs_block);
                if !is_block_filled(builder, cur_rhs) {
                    let coerced = self.coerce_arg(builder, rval_raw, l_cl_ty);
                    builder.ins().jump(join_block, &[coerced.into()]);
                }

                builder.switch_to_block(keep_block);
                builder.seal_block(keep_block);
                builder.ins().jump(join_block, &[lval.into()]);

                builder.switch_to_block(join_block);
                builder.seal_block(join_block);
                state.current_block = Some(join_block);
                Ok(builder.block_params(join_block)[0])
            }
            ExprKind::Error => Ok(builder.ins().iconst(cl_types::I64, 0)),
        }
    }

    pub(crate) fn refuse_hidden_module_binding(
        &self,
        state: &FuncState,
        callee: ExprId,
    ) -> Result<(), CodegenError> {
        let ExprKind::Ident(sym) = *self.arena.expr_kind(callee) else {
            return Ok(());
        };
        let name = self.resolve_sym(sym);
        let span = self.arena.expr_span(callee);
        let bound_above = self
            .types
            .module_bindings
            .get(&(span.file_id, sym))
            .is_some_and(|at| *at < span.start);
        if bound_above
            && !state.variables.contains_key(&sym)
            && !self.registry.functions.contains_key(name)
        {
            return Err(unseen_module_binding(name));
        }
        Ok(())
    }

    /// `left |> right`: `right` called with `left` as its first argument.
    fn compile_pipe(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        left: ExprId,
        right: ExprId,
        pipe: ExprId,
    ) -> Result<Value, CodegenError> {
        match *self.arena.expr_kind(right) {
            ExprKind::Ident(sym) if self.is_tensor_field(self.resolve_sym(sym)) => {}
            ExprKind::Ident(_) => self.refuse_hidden_module_binding(state, right)?,
            ExprKind::Call { callee, .. } => self.refuse_hidden_module_binding(state, callee)?,
            _ => {}
        }
        match *self.arena.expr_kind(right) {
            ExprKind::Ident(_) if self.is_local_function_value(state, right) => {
                let left_val = self.compile_expr(builder, state, left)?;
                let function = self.compile_callee(builder, state, right)?;
                self.finish_indirect_call(builder, state, right, &function, &[(left, left_val)])
            }
            ExprKind::Ident(_) => {
                let func_name = self.expr_as_func_name(right);
                if let Some(name) = func_name {
                    let left_val = self.compile_pipe_argument(builder, state, &name, 0, left)?;
                    if let Some(result) =
                        self.try_compile_model_tensor_pipe(builder, state, &name, left_val)?
                    {
                        if self.node_type(self.arena.expr_id(pipe)).is_tensor() {
                            self.own_new_tensor(builder, state, result);
                        }
                        return Ok(result);
                    }
                    self.hold_if_kept(builder, state, &name, 0, left, left_val)?;
                    let arg = self.narrow_int_param(builder, &name, 0, left, left_val);
                    let result = self.compile_call_by_name(builder, &name, &[arg])?;
                    self.own_pipe_result(builder, state, pipe, &name, result);
                    Ok(result)
                } else {
                    Err(CodegenError::new("pipe target is not a function"))
                }
            }
            ExprKind::Call { callee, args } => {
                let func_name = self.expr_as_func_name(callee);
                let args = self.arena.args(args).to_vec();
                if let Some(name) = func_name {
                    let left_val = self.compile_pipe_argument(builder, state, &name, 0, left)?;
                    self.hold_if_kept(builder, state, &name, 0, left, left_val)?;
                    let mut arg_vals = vec![self.narrow_int_param(builder, &name, 0, left, left_val)];
                    for (i, arg) in args.iter().enumerate() {
                        let v =
                            self.compile_pipe_argument(builder, state, &name, i + 1, arg.value)?;
                        self.hold_if_kept(builder, state, &name, i + 1, arg.value, v)?;
                        arg_vals.push(self.narrow_int_param(builder, &name, i + 1, arg.value, v));
                    }
                    let result = self.compile_call_by_name(builder, &name, &arg_vals)?;
                    self.own_pipe_result(builder, state, pipe, &name, result);
                    Ok(result)
                } else {
                    Err(CodegenError::new("pipe call target is not a function"))
                }
            }
            _ => Err(CodegenError::new("unsupported pipe target")),
        }
    }

    fn compile_pipe_argument(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        name: &str,
        index: usize,
        arg: ExprId,
    ) -> Result<Value, CodegenError> {
        if !self.registry.functions.contains_key(name)
            || self.releases_argument(name, index, arg)
        {
            self.compile_released_operand(builder, state, arg)
        } else {
            self.compile_expr(builder, state, arg)
        }
    }

    pub(crate) fn releases_argument(&self, callee: &str, index: usize, arg: ExprId) -> bool {
        if self.node_type(self.arena.expr_id(arg)).is_tensor()
            && self.plain_functions.contains(callee)
            && self.library_reads(callee, index)
        {
            self.escape.temporary_is_captive(callee, index)
        } else {
            self.escape.param_is_captive(callee, index)
        }
    }

    fn own_pipe_result(
        &mut self,
        builder: &FunctionBuilder,
        state: &mut FuncState,
        pipe: ExprId,
        name: &str,
        result: Value,
    ) {
        let hands_over = if self.registry.functions.contains_key(name) {
            self.handle_returns.contains(name)
        } else {
            builtin_returns_owned_ref(name)
        };
        if hands_over && self.node_type(self.arena.expr_id(pipe)).is_tensor() {
            self.own_new_tensor(builder, state, result);
        }
    }

    pub(crate) fn own_new_tensor(
        &mut self,
        builder: &FunctionBuilder,
        state: &mut FuncState,
        value: Value,
    ) {
        if state.flags.in_dtype_method || builder.func.dfg.value_type(value) != cl_types::I64 {
            return;
        }
        self.set_ownership(builder, state, value, Ownership::Owned);
        Self::track_tensor_temporary(state, value);
    }

    pub(crate) fn compile_released_operand(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
    ) -> Result<Value, CodegenError> {
        match *self.arena.expr_kind(unparenthesized(&self.arena, expr)) {
            ExprKind::Call { callee, .. }
                if self.registry.indirect_callees.contains(&self.arena.expr_id(callee)) =>
            {
                self.compile_expr(builder, state, expr)
            }
            _ => self.compile_nested_expr(builder, state, expr),
        }
    }

    // ── Unary ops ───────────────────────────────────────────────────

    fn compile_unary_op(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        op: UnaryOp,
        operand: ExprId,
    ) -> Result<Value, CodegenError> {
        if let UnaryOp::Not = op {
            let holds = self.compile_condition(builder, state, operand)?;
            return Ok(builder.ins().icmp_imm_s(IntCC::Equal, holds, 0));
        }
        let val = self.compile_released_operand(builder, state, operand)?;
        let ty = self.node_type(self.arena.expr_id(operand)).clone();
        match op {
            UnaryOp::Neg
                if ty.is_tensor()
                    || (ty.is_indeterminate()
                        && !state.flags.in_dtype_method
                        && !builder.func.dfg.value_type(val).is_float()) =>
            {
                let result = self.compile_call_by_name(builder, "nsl_tensor_neg", &[val])?;
                if ty.is_tensor() {
                    self.own_new_tensor(builder, state, result);
                }
                Ok(result)
            }
            UnaryOp::Neg if is_float_type(&ty) || builder.func.dfg.value_type(val).is_float() => {
                Ok(builder.ins().fneg(val))
            }
            UnaryOp::Neg => Ok(builder.ins().ineg(val)),
            UnaryOp::Not => unreachable!("handled above"),
        }
    }

    pub fn expr_as_func_name(&self, expr: ExprId) -> Option<String> {
        if let Some(name) = self.synth_call_names.get(&self.arena.expr_id(expr)) {
            return Some(name.clone());
        }
        match *self.arena.expr_kind(expr) {
            ExprKind::Ident(sym) => Some(self.resolve_sym(sym).to_string()),
            _ => None,
        }
    }

    fn try_compile_model_tensor_pipe(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        field_name: &str,
        input_val: Value,
    ) -> Result<Option<Value>, CodegenError> {
        let Some(model_name) = self.current_method_model_name.clone() else {
            return Ok(None);
        };
        if !self.is_tensor_field(field_name) {
            return Ok(None);
        }

        let self_var = state
            .variables
            .iter()
            .find_map(|(sym, (var, _ty))| (self.resolve_sym(*sym) == "self").then_some(*var))
            .ok_or_else(|| CodegenError::new("model tensor pipe missing self binding"))?;
        let field_offset = self
            .types
            .struct_layouts
            .get(&model_name)
            .and_then(|layout| {
                layout
                    .fields
                    .iter()
                    .find(|field| field.name == field_name)
                    .map(|field| field.offset)
            })
            .ok_or_else(|| {
                CodegenError::new(format!(
                    "model '{}' has no tensor field '{}'",
                    model_name, field_name
                ))
            })?;

        let self_ptr = builder.use_var(self_var);
        let field_val = builder.ins().load(
            cl_types::I64,
            MemFlagsData::trusted(),
            self_ptr,
            field_offset as i32,
        );

        if let Some(ref weight_map) = self.features.weight_map {
            let candidates = [format!("{}.{}", model_name, field_name), field_name.to_string()];
            for key in &candidates {
                if weight_map.get(key).is_some() {
                    state.weight_values.insert(field_val, key.clone());
                    state.weights_by_name.insert(key.clone(), field_val);
                    break;
                }
            }
        }
        if state.weight_values.contains_key(&field_val) {
            self.set_ownership(builder, state, field_val, Ownership::BorrowedWeight);
        }

        let flags_zero = builder.ins().iconst(cl_types::I8, 0);
        self.compile_traced_call(builder, "nsl_tensor_matmul", &[input_val, field_val, flags_zero])
            .map(Some)
    }

    // ── M38b: Ownership-aware helpers ──────────────────────────────

    pub(crate) fn track_tensor_temporary(state: &mut FuncState, value: Value) {
        if !state.cleanup.tensor_temporaries.contains(&value) {
            state.cleanup.tensor_temporaries.push(value);
        }
    }

    /// Whether the builtin `name` is `min` or `max` of two or more values, or
    /// of a list, which hands back one of them. Only of a tensor are they
    /// reductions, which make a new one.
    pub(crate) fn extremum_hands_back(&self, name: &str, args: &[Arg]) -> bool {
        matches!(name, "min" | "max")
            && args.first().is_some_and(|first| {
                let ty = self.node_type(self.arena.expr_id(first.value));
                !ty.is_tensor() && (args.len() > 1 || matches!(ty.strip_borrow(), Type::List(_)))
            })
    }

    fn expr_result_is_owned_temporary(&self, expr: ExprId) -> bool {
        match *self.arena.expr_kind(unparenthesized(&self.arena, expr)) {
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(sym) = *self.arena.expr_kind(callee) {
                    let name = self.resolve_sym(sym);
                    return builtin_returns_owned_ref(name)
                        && !self.extremum_hands_back(name, self.arena.args(args));
                }
                if let ExprKind::MemberAccess { object, member } = *self.arena.expr_kind(callee) {
                    let obj_ty = self.node_type(self.arena.expr_id(object));
                    if obj_ty.is_tensor()
                        || (obj_ty.is_indeterminate()
                            && self.indeterminate_receiver_takes_tensor_dispatch(object))
                    {
                        return tensor_method_returns_owned_ref(self.resolve_sym(member))
                            .unwrap_or(false);
                    }
                    if matches!(obj_ty, Type::Model { .. }) {
                        return self.resolve_sym(member) != "to";
                    }
                }
                false
            }
            // `x.T` is a view with its own reference, as `x.transpose(0, 1)`.
            ExprKind::MemberAccess { .. } => self.is_tensor_transpose_property(expr),
            _ => self.is_tensor_copy_subscript(unparenthesized(&self.arena, expr)),
        }
    }

    pub(crate) fn is_tensor_transpose_property(&self, expr: ExprId) -> bool {
        matches!(
            *self.arena.expr_kind(unparenthesized(&self.arena, expr)),
            ExprKind::MemberAccess { object, member }
                if self.resolve_sym(member) == "T" && self.node_type(self.arena.expr_id(object)).is_tensor()
        )
    }

    /// True when `expr` is a call whose result is guaranteed to be an OWNING
    /// reference: either a fresh-tensor builtin (allowlist above) or a call
    /// to a compiled NSL function (`registry.functions` — user code and the
    /// NSL-level stdlib).
    pub(crate) fn expr_call_returns_owning_ref(&self, expr: ExprId) -> bool {
        let expr = unparenthesized(&self.arena, expr);
        if self.expr_result_is_owned_temporary(expr) {
            return true;
        }
        if let ExprKind::Call { callee, .. } = *self.arena.expr_kind(expr) {
            let callee_node_id = self.arena.expr_id(callee);
            if self.registry.indirect_callees.contains(&callee_node_id) {
                return !self.lent_calls.lends(callee_node_id);
            }
            if let ExprKind::Ident(sym) = *self.arena.expr_kind(callee) {
                let name = self.resolve_sym(sym);
                return self.registry.functions.contains_key(name)
                    || (matches!(self.node_type(callee_node_id), Type::Model { .. })
                        && self.node_type(self.arena.expr_id(expr)).is_tensor());
            }
        }
        false
    }

    /// The value of a registered function named by `expr`.
    pub(crate) fn function_reference(
        &mut self,
        builder: &mut FunctionBuilder,
        expr: ExprId,
        func_id: cranelift_module::FuncId,
    ) -> Result<Value, CodegenError> {
        let ty = self.node_type(self.arena.expr_id(expr));
        if matches!(ty, Type::Function { .. }) || ty.is_indeterminate() {
            return self.named_function_value(builder, func_id);
        }
        let func = self.module.declare_func_in_func(func_id, builder.func);
        Ok(builder.ins().func_addr(crate::types::pointer_type(), func))
    }

    pub(crate) fn refuse_variant_constructor_value(
        &self,
        expr: ExprId,
        name: &str,
    ) -> Result<(), CodegenError> {
        if matches!(self.node_type(self.arena.expr_id(expr)), Type::Function { .. }) {
            return Err(CodegenError::new(format!(
                "enum variant '{name}' carries values, which compiled programs do not support yet"
            )));
        }
        Ok(())
    }

    fn indeterminate_receiver_takes_tensor_dispatch(&self, object: ExprId) -> bool {
        if let ExprKind::Ident(sym) = *self.arena.expr_kind(object)
            && self.models.model_var_types.contains_key(&sym)
        {
            return false;
        }
        true
    }

    pub(crate) fn expr_is_owning_tensor_method_call(&self, expr: ExprId) -> bool {
        if let ExprKind::Call { callee, .. } = *self.arena.expr_kind(expr)
            && let ExprKind::MemberAccess { object, member } = *self.arena.expr_kind(callee)
        {
            let obj_ty = self.node_type(self.arena.expr_id(object));
            if obj_ty.is_tensor()
                || (obj_ty.is_indeterminate()
                    && self.indeterminate_receiver_takes_tensor_dispatch(object))
            {
                return tensor_method_returns_owned_ref(self.resolve_sym(member))
                    == Some(true);
            }
        }
        false
    }

    fn track_owned_tensor_expr_result(
        &self,
        builder: &FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
        value: Value,
    ) {
        if self.expr_result_is_owned_tensor(builder, state, expr, value) {
            Self::track_tensor_temporary(state, value);
        }
    }

    pub(crate) fn expr_result_is_owned_tensor(
        &self,
        builder: &FunctionBuilder,
        state: &FuncState,
        expr: ExprId,
        value: Value,
    ) -> bool {
        let dispatch_fresh_call =
            matches!(self.arena.expr_kind(unparenthesized(&self.arena, expr)), ExprKind::Call { .. })
                && state.cleanup.dispatch_fresh.contains(&value);
        if !self.expr_call_returns_owning_ref(expr) && !dispatch_fresh_call {
            return false;
        }
        if builder.func.dfg.value_type(value) != cl_types::I64 {
            return false;
        }
        let ty = self.node_type(self.arena.expr_id(expr));
        ty.is_tensor()
            || (ty.is_indeterminate()
                && (dispatch_fresh_call || self.expr_is_owning_tensor_method_call(expr)))
    }

    pub(crate) fn compile_nested_expr(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
    ) -> Result<Value, CodegenError> {
        let value = self.compile_expr(builder, state, expr)?;
        self.track_nested_result(builder, state, expr, value);
        Ok(value)
    }

    pub(crate) fn track_nested_result(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
        value: Value,
    ) {
        if self.is_field_tensor_pipe(state, expr) {
            self.own_new_tensor(builder, state, value);
        } else {
            self.track_owned_tensor_expr_result(builder, state, expr, value);
        }
    }

    fn is_field_tensor_pipe(&self, state: &FuncState, expr: ExprId) -> bool {
        matches!(
            *self.arena.expr_kind(unparenthesized(&self.arena, expr)),
            ExprKind::Pipe { right, .. }
                if matches!(self.arena.expr_kind(right), ExprKind::Ident(_))
                    && !self.is_local_function_value(state, right)
                    && self.expr_as_func_name(right).is_some_and(|name| self.is_tensor_field(&name))
        )
    }

    fn is_tensor_field(&self, field_name: &str) -> bool {
        self.current_method_model_name.as_ref().is_some_and(|model| {
            self.models
                .model_tensor_field_shapes
                .get(model)
                .is_some_and(|fields| fields.contains_key(field_name))
        })
    }

    // ── Trace instrumentation (M45) ─────────────────────────────────

    pub(crate) fn fbip_select_variant(
        &self,
        state: &FuncState,
        arg_expr: ExprId,
        op_name: &str,
    ) -> String {
        if !state.flags.in_tape_region
            && let ExprKind::Ident(sym) = *self.arena.expr_kind(arg_expr)
        {
            if let Some(ref lowering) = state.ownership.lowering
                && lowering.should_use_inplace(&sym)
            {
                let inplace = format!("nsl_tensor_{op_name}_inplace");
                if self.registry.functions.contains_key(&inplace) {
                    return inplace;
                }
            }
        }
        format!("nsl_tensor_{op_name}")
    }

    /// Emit a tensor FFI call, optionally followed by trace recording
    /// when `compile_options.diagnostics.trace_ops` is enabled.
    pub(crate) fn compile_traced_call(
        &mut self,
        builder: &mut FunctionBuilder,
        fn_name: &str,
        args: &[Value],
    ) -> Result<Value, CodegenError> {
        let result = self.compile_call_by_name(builder, fn_name, args)?;

        if self.compile_options.diagnostics.trace_ops {
            // Emit: nsl_trace_record_op(op_type_id, input0, input1_or_0, result)
            let op_id = builder
                .ins()
                .iconst(cl_types::I64, self.trace_op_id(fn_name) as i64);
            // Only forward pointer-typed (I64) args — scalar-op FFI calls like
            // `nsl_tensor_mul_scalar(tensor, f64)` would otherwise pass an f64
            // where the trace hook expects an i64, tripping Cranelift's verifier.
            let zero_i64 = builder.ins().iconst(cl_types::I64, 0);
            let in0 = if !args.is_empty()
                && builder.func.dfg.value_type(args[0]) == cl_types::I64
            {
                args[0]
            } else {
                zero_i64
            };
            let in1 = if args.len() > 1
                && builder.func.dfg.value_type(args[1]) == cl_types::I64
            {
                args[1]
            } else {
                zero_i64
            };
            let nan_flag = self.compile_call_by_name(
                builder,
                "nsl_trace_record_op",
                &[op_id, in0, in1, result],
            )?;

            // M45: Pass NaN flag to warning function — it only prints when flag==1
            self.compile_call_by_name(builder, "nsl_trace_nan_warning", &[nan_flag, op_id])?;
        }

        Ok(result)
    }

    /// Map FFI function name to a trace op type ID.
    fn trace_op_id(&self, fn_name: &str) -> u16 {
        match fn_name {
            "nsl_tensor_add" | "nsl_tensor_add_scalar" => 0,
            "nsl_tensor_sub" => 1,
            "nsl_tensor_mul" | "nsl_tensor_mul_scalar" => 2,
            "nsl_tensor_div" | "nsl_tensor_div_scalar" => 3,
            "nsl_tensor_matmul" => 4,
            "nsl_tensor_relu" => 5,
            "nsl_tensor_sigmoid" => 6,
            "nsl_tensor_softmax" => 7,
            "nsl_tensor_sum" | "nsl_tensor_sum_dim" => 8,
            "nsl_tensor_mean" | "nsl_tensor_mean_dim" => 9,
            _ => 255, // unknown op
        }
    }

    fn classify_catch_pattern(&self, pattern: nsl_ast::PatternId) -> CatchPatternMatch {
        use nsl_ast::pattern::PatternKind;
        match *self.arena.pattern_kind(pattern) {
            PatternKind::Wildcard => CatchPatternMatch::Always { bind_err: None },
            PatternKind::Ident(sym) => {
                let name = self.resolve_sym(sym).to_string();
                if self.types.struct_layouts.contains_key(&name) {
                    if name == "Error" {
                        CatchPatternMatch::Always { bind_err: None }
                    } else {
                        CatchPatternMatch::Tags {
                            tag_names: vec![name],
                            bind_msg: None,
                        }
                    }
                } else {
                    CatchPatternMatch::Always {
                        bind_err: Some(sym),
                    }
                }
            }
            PatternKind::Constructor { path, args } => {
                let path_syms = self.arena.symbols(path).to_vec();
                let tag_name = path_syms
                    .last()
                    .map(|s| self.resolve_sym(*s).to_string())
                    .unwrap_or_else(|| "Error".to_string());
                let bind_msg = self.arena.patterns(args).iter().find_map(|&p| {
                    match *self.arena.pattern_kind(p) {
                        PatternKind::Ident(s) => Some(s),
                        _ => None,
                    }
                });
                if tag_name == "Error" {
                    CatchPatternMatch::Always { bind_err: None }
                } else {
                    CatchPatternMatch::Tags {
                        tag_names: vec![tag_name],
                        bind_msg,
                    }
                }
            }
            PatternKind::Or(ps) => {
                let sub = self.arena.patterns(ps).to_vec();
                let mut tags = Vec::new();
                for p in sub {
                    match self.classify_catch_pattern(p) {
                        CatchPatternMatch::Always { .. } => {
                            return CatchPatternMatch::Always { bind_err: None };
                        }
                        CatchPatternMatch::Tags { tag_names, .. } => {
                            tags.extend(tag_names);
                        }
                    }
                }
                CatchPatternMatch::Tags {
                    tag_names: tags,
                    bind_msg: None,
                }
            }
            _ => CatchPatternMatch::Always { bind_err: None },
        }
    }
}

enum CatchPatternMatch {
    Always {
        bind_err: Option<nsl_ast::Symbol>,
    },
    Tags {
        tag_names: Vec<String>,
        bind_msg: Option<nsl_ast::Symbol>,
    },
}
