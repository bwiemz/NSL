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
use crate::types::is_float_type;
use nsl_ast::expr::{Arg, Expr, ExprKind};
use nsl_ast::operator::{BinOp, UnaryOp};
use nsl_semantic::types::Type;

/// `expr` without the parentheses around it: `(x.max(0))` owns its result as
/// `x.max(0)` does.
fn unparenthesized(mut expr: &Expr) -> &Expr {
    while let ExprKind::Paren(inner) = &expr.kind {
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
            | "contiguous"
            | "unsqueeze"
            | "tensor_slice"
            | "stack"
            | "tensor_cat"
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
        "reshape" | "transpose" | "unsqueeze" => true,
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
        expr: &Expr,
        c: &crate::compiler::ModuleConst,
    ) -> Result<Value, CodegenError> {
        use crate::compiler::ModuleConst as C;
        let ty = self.node_type(expr.id).clone();
        // The machine type every other use of a value of this type has
        // (`nsl_type_to_cl`): an `int16` is an i16, an `fp16` an f32. Picking
        // it by hand for a few types left `int16`/`int8` consts as i64 and
        // `fp16`/`bf16` ones as f64, which failed Cranelift's verifier at a
        // `return` or a call typed by the signature.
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
        // A narrow integer immediate is given in its own width (Cranelift
        // refuses a sign-extended negative one).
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
        expr: &Expr,
    ) -> Result<Value, CodegenError> {
        let value = self
            .compile_expr_dispatch(builder, state, expr)
            .map_err(|e| e.with_span_if_unset(expr.span))?;
        self.take_tuple_reference(builder, state, expr, value)?;
        self.take_statement_hold(builder, state, expr, value)?;
        Ok(value)
    }

    fn compile_expr_dispatch(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
    ) -> Result<Value, CodegenError> {
        // Auto-fusion: check for fusible chains before normal dispatch
        if let Some(fused_result) = self.try_auto_fuse(builder, state, expr)? {
            return Ok(fused_result);
        }

        match &expr.kind {
            ExprKind::IntLiteral(n) => Ok(builder.ins().iconst(cl_types::I64, *n)),
            ExprKind::FloatLiteral(f) => Ok(builder.ins().f64const(*f)),
            ExprKind::BoolLiteral(b) => {
                Ok(builder.ins().iconst(cl_types::I8, if *b { 1 } else { 0 }))
            }
            ExprKind::StringLiteral(s) => self.compile_string_literal(builder, s),
            ExprKind::NoneLiteral => Ok(builder.ins().iconst(cl_types::I64, 0)),

            ExprKind::Ident(sym) => {
                if state.dataloader_symbols.contains(sym) && !state.flags.loader_handle_ok {
                    return Err(CodegenError::new(format!(
                        "`{}` is a data loader, which cannot be stored in a value; iterate it with \
                         `for batch in {0}:` in the function that creates it",
                        self.resolve_sym(*sym)
                    )));
                }
                if let Some((var, _)) = state.variables.get(sym) {
                    let var = *var;
                    let val = builder.use_var(var);
                    // ELTLS: register tensor-typed Ident references as
                    // BorrowedFromVar for ownership tracking. Must be done
                    // BEFORE the M38b linear-consume path below because
                    // subsequent consumer commits may inspect the map.
                    let ident_ty = self.node_type(expr.id).clone();
                    if ident_ty.is_tensor() || ident_ty.is_indeterminate() {
                        self.set_ownership(
                            builder,
                            state,
                            val,
                            Ownership::BorrowedFromVar(var),
                        );
                    }
                    // M38b: If ownership lowering says this linear binding should be
                    // freed at consumption, enqueue it for post-statement cleanup.
                    // The actual nsl_tensor_free is emitted in free_linear_consumes()
                    // after the statement finishes using the value.
                    if let Some(ref lowering) = state.ownership.lowering
                        && lowering.should_free_at_consumption(sym)
                        && !state.param_symbols.contains(sym)
                        && !state.non_owning_symbols.contains(sym)
                    {
                        state.ownership.linear_consume_pending.push(val);
                    }
                    Ok(val)
                } else {
                    let name = self.resolve_sym(*sym).to_string();
                    // Device constants for .to(device) calls
                    if name == "cuda" {
                        return Ok(builder.ins().iconst(cl_types::I64, 1));
                    }
                    if name == "cpu" {
                        return Ok(builder.ins().iconst(cl_types::I64, 0));
                    }
                    // Check if it's a custom dtype constant (for .to(CustomDtype) etc.)
                    if let Some(dtype_id) = self.resolve_custom_dtype(&name) {
                        return Ok(builder.ins().iconst(cl_types::I64, dtype_id as i64));
                    }
                    // A module-level `const` with a literal value, read
                    // from a function, a model method or a field
                    // initialiser, which do not see `main`'s variables.
                    if let Some(c) = self.types.module_consts.get(sym).cloned() {
                        return self.compile_module_const(builder, expr, &c);
                    }
                    // Check if it's an enum variant
                    if let Some(tag) = self.lookup_enum_variant_tag(&name) {
                        self.refuse_variant_constructor_value(expr, &name)?;
                        Ok(builder.ins().iconst(cl_types::I64, tag))
                    } else if let Some(&(func_id, _)) = self.registry.functions.get(&name) {
                        // A function used as a value: `map(f, xs)`.
                        self.function_reference(builder, expr, func_id)
                    } else if self.types.module_bindings.contains_key(&(expr.span.file_id, *sym)) {
                        Err(unseen_module_binding(&name))
                    } else {
                        Err(CodegenError::new(format!("undefined variable '{name}'")))
                    }
                }
            }

            ExprKind::BinaryOp { left, op, right } => {
                // A comparison only reads; `+` keeps what is in its operands.
                if matches!(op, BinOp::Eq | BinOp::NotEq) && self.is_tuple(left) {
                    Self::read_tuple(state, left);
                    Self::read_tuple(state, right);
                }
                self.compile_binary_op(builder, state, left, *op, right, expr)
            }
            ExprKind::UnaryOp { op, operand } => self.compile_unary_op(builder, state, *op, operand),
            ExprKind::Call { callee, args } => {
                // ELTLS v2a: after the dispatch returns, classify its result
                // from the ffi_ownership table when it is provably the fresh
                // output of the FFI the dispatch emitted — see
                // register_dispatch_result_ownership for the proof shape.
                let ffi_counter_before = self.ffi_emission_counter;
                let passed = self.pass_tuples(state, callee, args.iter().map(|a| &a.value));
                let result = self.compile_call(builder, state, callee, args, expr)?;
                self.register_dispatch_result_ownership(builder, state, result, ffi_counter_before);
                self.release_passed_tuples(builder, state, passed)?;
                Ok(result)
            }
            ExprKind::MemberAccess { object, member } => {
                self.compile_member_access(builder, state, object, *member, expr)
            }
            ExprKind::ListLiteral(elements) => {
                let ty = self.node_type(expr.id).clone();
                let takes = state.owned.takes_tensors(expr.id);
                self.compile_list_literal(builder, state, elements, &ty, takes)
            }
            ExprKind::Subscript { object, index } => {
                self.compile_subscript(builder, state, object, index, expr)
            }
            ExprKind::ListComp {
                element,
                generators,
            } => {
                let takes = if state.owned.takes_tensors(expr.id) {
                    Elements::Held
                } else {
                    Elements::Stored
                };
                self.compile_list_comp(builder, state, element, generators, takes)
            }
            ExprKind::Lambda { params, body } => {
                self.compile_lambda(builder, state, expr.id, params, body)
            }
            ExprKind::BlockExpr(block) => self.compile_block_expr(builder, state, block),
            ExprKind::TupleLiteral(elements) => {
                let ty = self.node_type(expr.id).clone();
                self.compile_tuple_literal(builder, state, elements, &ty)
            }
            ExprKind::DictLiteral(pairs) => {
                let ty = self.node_type(expr.id).clone();
                self.compile_dict_literal(builder, state, pairs, &ty)
            }
            ExprKind::Range { .. } => self.compile_range_list(builder, state, expr),
            ExprKind::FString(parts) => {
                for part in parts {
                    if let nsl_ast::expr::FStringPart::Expr(value) = part
                        && self.is_tuple(value)
                    {
                        Self::read_tuple(state, value);
                    }
                }
                self.compile_fstring(builder, state, parts)
            }
            ExprKind::Paren(inner) => self.compile_expr(builder, state, inner),
            ExprKind::IfExpr {
                condition,
                then_expr,
                else_expr,
            } => self.compile_if_expr(builder, state, condition, then_expr, else_expr, expr),
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match &right.kind {
                    ExprKind::Call { callee, args } => (callee, args.as_slice()),
                    _ => (right, &[][..]),
                };
                let args = std::iter::once(left.as_ref()).chain(rest.iter().map(|a| &a.value));
                let passed = self.pass_tuples(state, callee, args);
                let result = self.compile_pipe(builder, state, left, right, expr)?;
                self.release_passed_tuples(builder, state, passed)?;
                Ok(result)
            }

            ExprKind::SelfRef => {
                match &state.self_resolution {
                    crate::context::SelfResolution::StructPointer => {
                        // Find the "self" variable in state (set by model method compilation)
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

            ExprKind::Error => Ok(builder.ins().iconst(cl_types::I64, 0)),
        }
    }

    /// A call, in a function or method, of a name the module binds above it:
    /// the checker resolved it to that binding, which is not visible here.
    /// Dispatching by name ran the builtin of that name instead
    /// (`let cos = |x| x`, then `cos(t)` in a function).
    pub(crate) fn refuse_hidden_module_binding(
        &self,
        state: &FuncState,
        callee: &Expr,
    ) -> Result<(), CodegenError> {
        let ExprKind::Ident(sym) = &callee.kind else {
            return Ok(());
        };
        let name = self.resolve_sym(*sym);
        let bound_above = self
            .types
            .module_bindings
            .get(&(callee.span.file_id, *sym))
            .is_some_and(|at| *at < callee.span.start);
        if bound_above
            && !state.variables.contains_key(sym)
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
        left: &Expr,
        right: &Expr,
        pipe: &Expr,
    ) -> Result<Value, CodegenError> {
        match &right.kind {
            // A tensor field of the model whose method this is multiplies;
            // the name is not the module's.
            ExprKind::Ident(sym) if self.is_tensor_field(self.resolve_sym(*sym)) => {}
            ExprKind::Ident(_) => self.refuse_hidden_module_binding(state, right)?,
            ExprKind::Call { callee, .. } => self.refuse_hidden_module_binding(state, callee)?,
            _ => {}
        }
        match &right.kind {
            // `x |> f` where `f` holds a function. It may hand back what it
            // was given with no reference of its own, so the result is left
            // alone.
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
                        // A matmul with the field, so a new tensor. The
                        // checker may not type the pipe, and then nothing
                        // that stores it takes a reference: it is left to
                        // them, and released only as an operand; see
                        // `compile_nested_expr`.
                        if self.node_type(pipe.id).is_tensor() {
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
                if let Some(name) = func_name {
                    let left_val = self.compile_pipe_argument(builder, state, &name, 0, left)?;
                    self.hold_if_kept(builder, state, &name, 0, left, left_val)?;
                    let mut arg_vals = vec![self.narrow_int_param(builder, &name, 0, left, left_val)];
                    for (i, arg) in args.iter().enumerate() {
                        let v =
                            self.compile_pipe_argument(builder, state, &name, i + 1, &arg.value)?;
                        self.hold_if_kept(builder, state, &name, i + 1, &arg.value, v)?;
                        arg_vals.push(self.narrow_int_param(builder, &name, i + 1, &arg.value, v));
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

    /// Argument `index` of the call a pipe makes to `name`. As for a direct
    /// call, a result may only be released with the statement where the
    /// callee is known not to keep it without a reference of its own.
    fn compile_pipe_argument(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        name: &str,
        index: usize,
        arg: &Expr,
    ) -> Result<Value, CodegenError> {
        if !self.registry.functions.contains_key(name)
            || self.releases_argument(name, index, arg)
        {
            self.compile_released_operand(builder, state, arg)
        } else {
            self.compile_expr(builder, state, arg)
        }
    }

    /// Whether a temporary passed as argument `index` of a call of `callee`
    /// is this statement's to release. A tensor is also released where the
    /// rules for list slots prove that a function called as written (as those
    /// slots require) only reads it; see [`crate::escape`].
    pub(crate) fn releases_argument(&self, callee: &str, index: usize, arg: &Expr) -> bool {
        if self.node_type(arg.id).is_tensor()
            && self.plain_functions.contains(callee)
            && self.library_reads(callee, index)
        {
            self.escape.temporary_is_captive(callee, index)
        } else {
            self.escape.param_is_captive(callee, index)
        }
    }

    /// The result of the call a pipe makes to `name` is the statement's to
    /// release where the callee is sure to hand over a reference: a builtin
    /// that allocates, or a function every return of which is a new tensor or
    /// a view of its own (`handle_returns`).
    /// Anything else is left alone: a function typed to return a tensor may
    /// pass on what a function value handed back with no reference.
    fn own_pipe_result(
        &mut self,
        builder: &FunctionBuilder,
        state: &mut FuncState,
        pipe: &Expr,
        name: &str,
        result: Value,
    ) {
        let hands_over = if self.registry.functions.contains_key(name) {
            self.handle_returns.contains(name)
        } else {
            builtin_returns_owned_ref(name)
        };
        if hands_over && self.node_type(pipe.id).is_tensor() {
            self.own_new_tensor(builder, state, result);
        }
    }

    /// `value` is a tensor this statement made: the statement releases it
    /// unless something takes it over, as with the result of a binary
    /// operator.
    pub(crate) fn own_new_tensor(
        &mut self,
        builder: &FunctionBuilder,
        state: &mut FuncState,
        value: Value,
    ) {
        // In a dtype method a value typed as a tensor may be one element.
        if state.flags.in_dtype_method || builder.func.dfg.value_type(value) != cl_types::I64 {
            return;
        }
        self.set_ownership(builder, state, value, Ownership::Owned);
        Self::track_tensor_temporary(state, value);
    }

    /// [`Self::compile_nested_expr`], except that the result of calling a
    /// function value is left alone: it may hand back what it was given with
    /// no reference of its own.
    pub(crate) fn compile_released_operand(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
    ) -> Result<Value, CodegenError> {
        match &unparenthesized(expr).kind {
            ExprKind::Call { callee, .. }
                if self.registry.indirect_callees.contains(&callee.id) =>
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
        operand: &Expr,
    ) -> Result<Value, CodegenError> {
        if let UnaryOp::Not = op {
            let holds = self.compile_condition(builder, state, operand)?;
            return Ok(builder.ins().icmp_imm_s(IntCC::Equal, holds, 0));
        }
        let val = self.compile_released_operand(builder, state, operand)?;
        let ty = self.node_type(operand.id).clone();
        match op {
            UnaryOp::Neg
                if ty.is_tensor()
                    || (ty.is_indeterminate()
                        && !state.flags.in_dtype_method
                        && !builder.func.dfg.value_type(val).is_float()) =>
            {
                let result = self.compile_call_by_name(builder, "nsl_tensor_neg", &[val])?;
                // Of an operand of unknown type the result stays as it was:
                // it may be in a container that was not given a reference.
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

    pub fn expr_as_func_name(&self, expr: &Expr) -> Option<String> {
        // WRGA B.3 Task 4: fused-adapter rewrite emits synthesized Call
        // nodes whose callee Ident carries a sentinel Symbol; the real
        // FFI name lives in `synth_call_names` keyed by the callee's
        // NodeId.
        if let Some(name) = self.synth_call_names.get(&expr.id) {
            return Some(name.clone());
        }
        match &expr.kind {
            ExprKind::Ident(sym) => Some(self.resolve_sym(*sym).to_string()),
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
                let ty = self.node_type(first.value.id);
                !ty.is_tensor() && (args.len() > 1 || matches!(ty.strip_borrow(), Type::List(_)))
            })
    }

    fn expr_result_is_owned_temporary(&self, expr: &Expr) -> bool {
        match &unparenthesized(expr).kind {
            // Only calls whose result is a reference of the caller's own are
            // eligible. Broad call tracking interferes with training lowering
            // because some calls alias existing buffers (model .to() returns
            // the model itself) or are already handled by normal statement
            // ownership paths.
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(sym) = &callee.kind {
                    let name = self.resolve_sym(*sym);
                    // A function of the user's by one of these names owns its
                    // result: `expr_call_returns_owning_ref` says so.
                    return builtin_returns_owned_ref(name) && !self.extremum_hands_back(name, args);
                }
                // Method-form calls. `y.sum()` parses as Call with a
                // MemberAccess callee — the Ident arm above never matched it,
                // so statement-position method temps were never registered
                // and stranded one block per call (the inference-loop
                // `print(y.sum())` leak).
                //
                // Indeterminate (Unknown/Error) receivers are classified by
                // the SAME table — but only when tensor dispatch is what will
                // actually run. The dispatcher in `compile_call` defaults an
                // Unknown-typed receiver to tensor dispatch (the "defaulting
                // to tensor dispatch" warning path in expr/calls.rs) EXCEPT
                // for Idents registered as model-array variables, which it
                // routes to compiled model methods FIRST —
                // `indeterminate_receiver_takes_tensor_dispatch` mirrors that
                // precedence. Requiring a proven Tensor type here while the
                // dispatcher does not was the second half of the item-1 chain
                // leak: one semantic-table gap (`expand` typed Unknown)
                // silently switched every later chain link from tracked to
                // stranded.
                if let ExprKind::MemberAccess { object, member } = &callee.kind {
                    let obj_ty = self.node_type(object.id);
                    if obj_ty.is_tensor()
                        || (obj_ty.is_indeterminate()
                            && self.indeterminate_receiver_takes_tensor_dispatch(object))
                    {
                        return tensor_method_returns_owned_ref(self.resolve_sym(*member))
                            .unwrap_or(false);
                    }
                    // Model methods are compiled NSL functions, whose Return
                    // arm always hands back an owning reference (Owned
                    // results transfer; Borrowed/Unknown are retained before
                    // return). The one exception is .to(device), which
                    // returns the model value itself.
                    if matches!(obj_ty, Type::Model { .. }) {
                        return self.resolve_sym(*member) != "to";
                    }
                }
                false
            }
            // `x.T` is a view with its own reference, as `x.transpose(0, 1)`.
            ExprKind::MemberAccess { .. } => self.is_tensor_transpose_property(expr),
            _ => self.is_tensor_copy_subscript(unparenthesized(expr)),
        }
    }

    /// Whether `expr` is `x.T` of a tensor, which hands back a reference of
    /// its own, unlike a read of a field.
    pub(crate) fn is_tensor_transpose_property(&self, expr: &Expr) -> bool {
        matches!(
            &unparenthesized(expr).kind,
            ExprKind::MemberAccess { object, member }
                if self.resolve_sym(*member) == "T" && self.node_type(object.id).is_tensor()
        )
    }

    /// True when `expr` is a call whose result is guaranteed to be an OWNING
    /// reference: either a fresh-tensor builtin (allowlist above) or a call
    /// to a compiled NSL function (`registry.functions` — user code and the
    /// NSL-level stdlib). A compiled function's Return arm always hands back
    /// an owning ref (Owned results transfer; Borrowed/Unknown results are
    /// retained before return), so treating the call result as Unknown and
    /// retaining AGAIN double-owns it — the caller then frees once and one
    /// reference strands. That double-own was the last per-step leak on the
    /// tape path (mse_loss's `return mean(...)`) and a per-call leak for any
    /// user fn returning another user fn's result.
    pub(crate) fn expr_call_returns_owning_ref(&self, expr: &Expr) -> bool {
        let expr = unparenthesized(expr);
        if self.expr_result_is_owned_temporary(expr) {
            return true;
        }
        if let ExprKind::Call { callee, .. } = &expr.kind {
            // Every function value's code returns as a compiled function does,
            // except where it may hand back an argument of unknown type.
            if self.registry.indirect_callees.contains(&callee.id) {
                return !self.lent_calls.lends(callee.id);
            }
            if let ExprKind::Ident(sym) = &callee.kind {
                let name = self.resolve_sym(*sym);
                // `m(x)` on a model instance is a call of its compiled `forward`.
                return self.registry.functions.contains_key(name)
                    || (matches!(self.node_type(callee.id), Type::Model { .. })
                        && self.node_type(expr.id).is_tensor());
            }
        }
        false
    }

    /// The value of a registered function named by `expr`.
    pub(crate) fn function_reference(
        &mut self,
        builder: &mut FunctionBuilder,
        expr: &Expr,
        func_id: cranelift_module::FuncId,
    ) -> Result<Value, CodegenError> {
        let ty = self.node_type(expr.id);
        if matches!(ty, Type::Function { .. }) || ty.is_indeterminate() {
            return self.named_function_value(builder, func_id);
        }
        // A struct or model constructor named as something that is not a
        // function: it cannot be called, so it is left as an address.
        let func = self.module.declare_func_in_func(func_id, builder.func);
        Ok(builder.ins().func_addr(crate::types::pointer_type(), func))
    }

    /// A variant that carries values has no function behind it: its tag used
    /// as one would be called, or counted, as an address.
    pub(crate) fn refuse_variant_constructor_value(
        &self,
        expr: &Expr,
        name: &str,
    ) -> Result<(), CodegenError> {
        if matches!(self.node_type(expr.id), Type::Function { .. }) {
            return Err(CodegenError::new(format!(
                "enum variant '{name}' carries values, which compiled programs do not support yet"
            )));
        }
        Ok(())
    }

    /// Mirror of the dispatcher's precedence for an indeterminate-typed
    /// method receiver (`compile_call`, expr/calls.rs): an Unknown/Error-typed
    /// IDENT that is a registered model-array loop variable
    /// (`models.model_var_types`, populated at the `for blk in self.blocks`
    /// lowering) dispatches to `compile_model_method_call` — a compiled NSL
    /// function, NOT an `nsl_tensor_*` FFI — so the tensor ownership table
    /// must not classify it. A model method that happens to share a table
    /// name (`fn mean(self) -> int`) returns an I64 that is not a tensor
    /// handle; tracking it would make statement cleanup call
    /// `nsl_tensor_free` on it — memory corruption, not a leak (review
    /// finding on 734c548e). Everything else genuinely falls through to
    /// tensor dispatch.
    fn indeterminate_receiver_takes_tensor_dispatch(&self, object: &Expr) -> bool {
        if let ExprKind::Ident(sym) = &object.kind
            && self.models.model_var_types.contains_key(sym)
        {
            return false;
        }
        true
    }

    /// True when `expr` is a tensor-METHOD call whose method the ownership
    /// table (`tensor_method_returns_owned_ref`) marks owning, on a receiver
    /// that is tensor-typed — or indeterminate AND actually bound for tensor
    /// dispatch (`indeterminate_receiver_takes_tensor_dispatch`). This is the
    /// ONLY shape for which an indeterminate RESULT type may still be
    /// tracked: whatever the checker failed to infer, the dispatcher lowers
    /// these to `nsl_tensor_*` calls that return real tensor handles.
    /// Ident-callee builtins and compiled NSL functions do NOT qualify — an
    /// Unknown-typed `neg(i)` is an integer at runtime, and an unannotated
    /// user fn can return a list; freeing either as a tensor is memory
    /// corruption, so those keep the strict tensor-type requirement
    /// (leak-not-crash).
    pub(crate) fn expr_is_owning_tensor_method_call(&self, expr: &Expr) -> bool {
        if let ExprKind::Call { callee, .. } = &expr.kind
            && let ExprKind::MemberAccess { object, member } = &callee.kind
        {
            let obj_ty = self.node_type(object.id);
            if obj_ty.is_tensor()
                || (obj_ty.is_indeterminate()
                    && self.indeterminate_receiver_takes_tensor_dispatch(object))
            {
                return tensor_method_returns_owned_ref(self.resolve_sym(*member))
                    == Some(true);
            }
        }
        false
    }

    /// Call-like expression lowering bypasses the per-op temporary registration
    /// used by binary tensor ops. Track those owned tensor results here so
    /// anonymous subexpressions participate in statement cleanup.
    ///
    /// Uses the full owning-ref predicate: fresh-result builtins, method
    /// forms, AND compiled NSL functions — a user fn's result in nested or
    /// statement position (`print(user_fn(x))`, bare `user_fn(x)`) has no
    /// other owner and stranded before this. The tensor-type filter below
    /// keeps non-tensor results out of the free list either way; an
    /// indeterminate result type is accepted only for the tensor-method form
    /// (see `expr_is_owning_tensor_method_call`), and never for a non-pointer
    /// Cranelift value.
    fn track_owned_tensor_expr_result(
        &self,
        builder: &FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        value: Value,
    ) {
        if self.expr_result_is_owned_tensor(builder, state, expr, value) {
            Self::track_tensor_temporary(state, value);
        }
    }

    /// Whether `value`, the result of compiling `expr`, is an owning tensor
    /// temporary. Decided from the emission as well as the checker's type,
    /// so it is also the answer to "is this value a tensor" for an
    /// expression the checker could not type (`print` uses it for that).
    pub(crate) fn expr_result_is_owned_tensor(
        &self,
        builder: &FunctionBuilder,
        state: &FuncState,
        expr: &Expr,
        value: Value,
    ) -> bool {
        // ELTLS v2a: a value the dispatch boundary registered as the fresh
        // output of a table-classified FFI DURING THIS STATEMENT is an
        // owning anonymous temporary even when its NSL-level name has no
        // allowlist entry (the recurring drift class: reduce_max, and every
        // future arm composing table-listed FFIs). The Call-shape
        // requirement matters: dispatch_fresh is keyed by Cranelift Value,
        // and a variable READ can be the same SSA value as its defining
        // statement's RHS — but an Ident expr never enters here as owning.
        let dispatch_fresh_call = matches!(unparenthesized(expr).kind, ExprKind::Call { .. })
            && state.cleanup.dispatch_fresh.contains(&value);
        if !self.expr_call_returns_owning_ref(expr) && !dispatch_fresh_call {
            return false;
        }
        if builder.func.dfg.value_type(value) != cl_types::I64 {
            return false;
        }
        let ty = self.node_type(expr.id);
        // For dispatch-fresh values the emission is ground truth — the
        // table only classifies tensor-returning externs — so an
        // indeterminate checker type is acceptable (the `expand`-typed-
        // Unknown lesson). A CONCRETE non-tensor type still refuses:
        // when the checker and the emission disagree, leak-not-crash.
        ty.is_tensor()
            || (ty.is_indeterminate()
                && (dispatch_fresh_call || self.expr_is_owning_tensor_method_call(expr)))
    }

    pub(crate) fn compile_nested_expr(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
    ) -> Result<Value, CodegenError> {
        let value = self.compile_expr(builder, state, expr)?;
        self.track_nested_result(builder, state, expr, value);
        Ok(value)
    }

    /// Mark `value`, the result of compiling `expr`, as this statement's to
    /// free if it is a tensor the statement owns, for a use that only reads it.
    pub(crate) fn track_nested_result(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        value: Value,
    ) {
        if self.is_field_tensor_pipe(state, expr) {
            self.own_new_tensor(builder, state, value);
        } else {
            self.track_owned_tensor_expr_result(builder, state, expr, value);
        }
    }

    /// Whether `expr` is `x |> w`, `w` being a tensor field of the model
    /// whose method this is: a matmul, typed or not.
    fn is_field_tensor_pipe(&self, state: &FuncState, expr: &Expr) -> bool {
        matches!(
            &unparenthesized(expr).kind,
            ExprKind::Pipe { right, .. }
                if matches!(right.kind, ExprKind::Ident(_))
                    && !self.is_local_function_value(state, right)
                    && self.expr_as_func_name(right).is_some_and(|name| self.is_tensor_field(&name))
        )
    }

    /// Whether the model whose method is being compiled has a tensor field
    /// of that name.
    fn is_tensor_field(&self, field_name: &str) -> bool {
        self.current_method_model_name.as_ref().is_some_and(|model| {
            self.models
                .model_tensor_field_shapes
                .get(model)
                .is_some_and(|fields| fields.contains_key(field_name))
        })
    }

    // ── Trace instrumentation (M45) ─────────────────────────────────

    /// FBIP Phase 2: Select inplace or normal variant for a unary tensor op.
    /// Returns `nsl_tensor_{op}_inplace` when the argument is a single-use Ident
    /// binding and we're not in a tape-recording region, otherwise `nsl_tensor_{op}`.
    ///
    /// M38b: Also selects inplace when ownership lowering proves the binding is
    /// linear with no borrows or shared ownership — the compiler guarantees
    /// exclusive access so the runtime refcount check can be bypassed entirely.
    pub(crate) fn fbip_select_variant(
        &self,
        state: &FuncState,
        arg_expr: &nsl_ast::expr::Expr,
        op_name: &str,
    ) -> String {
        // Only optimize when not recording autodiff tape
        if !state.flags.in_tape_region
            && let nsl_ast::expr::ExprKind::Ident(sym) = &arg_expr.kind
        {
            // M38b: Ownership lowering can prove exclusive access even when
            // use-count heuristics cannot (e.g., multi-use linear binding
            // where all but this use have already been consumed).
            if let Some(ref lowering) = state.ownership.lowering
                && lowering.should_use_inplace(sym)
            {
                let inplace = format!("nsl_tensor_{op_name}_inplace");
                if self.registry.functions.contains_key(&inplace) {
                    return inplace;
                }
            }
            // The use-count heuristic fallback that used to live here
            // (`uc.is_single_use(sym)`) is removed: a textually single-use
            // Ident is not proof of exclusive ownership — `sym` may be
            // bound to a model field or another live alias whose owner
            // is reachable elsewhere (see the identical-class fix in
            // `expr/advanced.rs`'s `.clone()` handling and ad59b929).
            // Only the ownership-lowering branch above, which proves the
            // absence of borrows/sharing, may select the inplace variant.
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
}
