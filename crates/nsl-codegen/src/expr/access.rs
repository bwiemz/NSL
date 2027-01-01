use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{BlockArg, InstBuilder, MemFlagsData, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use nsl_ast::expr::{Expr, ExprKind, SubscriptKind};
use nsl_ast::operator::{BinOp, UnaryOp};
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::expr::array_ops::is_number;
use crate::ownership_expr::Ownership;
use crate::tuple_ownership::unparen;

impl Compiler<'_> {
    pub(crate) fn compile_member_access(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        object: &Expr,
        member: nsl_ast::Symbol,
        expr: &Expr,
    ) -> Result<Value, CodegenError> {
        // B.2.1 Task 3: the WRGA LoRA AST rewrite synthesizes MemberAccess
        // nodes whose field names (`lora_A_<site>`, `lora_B_<site>`) may not
        // be present in the Interner. Prefer the synth override map.
        let member_name = match self.synth_member_names.get(&expr.id) {
            Some(name) => name.clone(),
            None => self.resolve_sym(member).to_string(),
        };

        // Check if this is a module alias access: math.clamp (non-call context)
        {
            let obj_type = self.node_type(object.id).clone();
            if matches!(obj_type, Type::Module { .. }) {
                if let Some(&(func_id, _)) = self.registry.functions.get(&member_name) {
                    return self.function_reference(builder, expr, func_id);
                }
                return Err(CodegenError::new(format!(
                    "module has no export '{member_name}'"
                )));
            }
        }

        // Check if this is an enum variant access: EnumName.VariantName
        if let ExprKind::Ident(obj_sym) = &object.kind {
            let obj_name = self.resolve_sym(*obj_sym).to_string();
            if self.types.enum_defs.contains_key(&obj_name) {
                if let Some(tag) = self.lookup_qualified_variant(&obj_name, &member_name) {
                    self.refuse_variant_constructor_value(expr, &member_name)?;
                    return Ok(builder.ins().iconst(cl_types::I64, tag));
                }
                return Err(CodegenError::new(format!(
                    "enum '{obj_name}' has no variant '{member_name}'"
                )));
            }
        }

        // M62 Task 4: @export weight-array self resolution.
        // self.<field> → load(weight_ptrs + idx*8)
        // Must fire before compile_expr(object) to avoid the bare-SelfRef error
        // that WeightPtrsArray mode emits for phantom `self`.
        if matches!(object.kind, ExprKind::SelfRef)
            && let crate::context::SelfResolution::WeightPtrsArray { weight_ptrs_var } =
                state.self_resolution.clone()
        {
            let idx = self
                .weight_index_map
                .get(&expr.id)
                .copied()
                .ok_or_else(|| {
                    CodegenError::new(format!(
                        "@export method: self.{} missing weight-index annotation \
                             (semantic bug — expected in weight_index_map)",
                        member_name
                    ))
                })?;
            let weight_ptrs = builder.use_var(weight_ptrs_var);
            let offset_bytes = (idx as i64) * 8;
            let tensor_ptr = builder.ins().load(
                cl_types::I64,
                MemFlagsData::trusted(),
                weight_ptrs,
                offset_bytes as i32,
            );
            return Ok(tensor_ptr);
        }

        let obj_val = self.compile_expr(builder, state, object)?;
        let mut obj_type = self.node_type(object.id).clone();
        // B.2.1 Task 5.5: synthesized SelfRef nodes produced by the LoRA
        // AST rewrite pass have no type-map entry (fresh NodeId). Fall
        // back to the current model context so the Type::Model branch
        // below fires and the side-table route-through happens.
        if matches!(obj_type, Type::Unknown)
            && matches!(object.kind, ExprKind::SelfRef)
            && let Some(ref model_name) = self.current_method_model_name
            && let Some(sym) = self.interner.get(model_name)
        {
            obj_type = Type::Model {
                name: nsl_ast::Symbol(sym),
                fields: Vec::new(),
                methods: Vec::new(),
            };
        }

        if let Type::Struct { name, .. } = &obj_type {
            let struct_name = self.resolve_sym(*name).to_string();
            if let Some(layout) = self.types.struct_layouts.get(&struct_name) {
                for field in &layout.fields {
                    if field.name == member_name {
                        let val = builder.ins().load(
                            field.cl_type,
                            MemFlagsData::trusted(),
                            obj_val,
                            field.offset as i32,
                        );
                        // ELTLS: non-weight struct field accesses stay
                        // Unknown for Phase 1 — plumbing the receiver
                        // variable's Cranelift Variable to build a
                        // BorrowedFromVar entry is out of scope for this
                        // task. Consumers reading expr_ownership will hit
                        // the Unknown fallback and bump the counter.
                        return Ok(val);
                    }
                }
                return Err(CodegenError::new(format!(
                    "struct '{struct_name}' has no field '{member_name}'"
                )));
            }
        }

        if let Type::Model { name, .. } = &obj_type {
            let model_name = self.resolve_sym(*name).to_string();
            if let Some(field_type_map) = self.models.model_field_types.get(&model_name).cloned()
                && let Some(array_marker) = field_type_map.get(&member_name).cloned()
                && array_marker.starts_with('[')
                && let Some(layout) = self.types.struct_layouts.get(&model_name).cloned()
            {
                for field in &layout.fields {
                    if field.name == member_name {
                        let offset_val =
                            builder.ins().iconst(cl_types::I64, field.offset as i64);
                        return Ok(builder.ins().iadd(obj_val, offset_val));
                    }
                }
            }
            // B.2.1: Route synthesized adapter field accesses through the
            // per-model side-table. Names of the form `lora_A_*`, `lora_B_*`,
            // `ia3_scale_*`, `gate_*` are NOT physically laid out as struct
            // fields — they live in a heap table whose pointer is stored at
            // `layout.adapter_sidetable_offset`. The index used here must
            // match the insertion order used by the init pass, i.e. the
            // flattened `synthesized_fields` sequence across all sites
            // targeting this model in `bus.wrga_plan`.
            if is_synthesized_adapter_field_name(&member_name)
                && let Some(layout) = self.types.struct_layouts.get(&model_name).cloned()
                && let Some(slot_off) = layout.adapter_sidetable_offset
            {
                let index = self
                    .adapter_field_index(&model_name, &member_name)
                    .ok_or_else(|| {
                        CodegenError::new(format!(
                            "synthesized adapter field '{member_name}' not found \
                                     for model '{model_name}' in current WRGA plan"
                        ))
                    })?;
                let table_ptr = builder.ins().load(
                    cl_types::I64,
                    MemFlagsData::trusted(),
                    obj_val,
                    slot_off as i32,
                );
                let byte_off = (index * 8) as i32;
                // Guard the side-table base for null. Every constructor of
                // a model an adapter targets builds the table
                // (`wrga_adapter_init::emit_adapter_init_sidetable`), so a
                // null slot means a model no adapter targets. Return a null
                // tensor pointer (0) for it rather than dereferencing 0;
                // the adapter FFI (`nsl_adapter_fused_*_matmul`) detects
                // null adapters and falls back to the base `x @ W` forward.
                // See docs/plans/2026-05-23-wrga-b4-fused-forward-staging-scope.md.
                let deref_blk = builder.create_block();
                let null_blk = builder.create_block();
                let merge_blk = builder.create_block();
                builder.append_block_param(merge_blk, cl_types::I64);
                let base_is_null =
                    builder.ins().icmp_imm_s(IntCC::Equal, table_ptr, 0);
                builder
                    .ins()
                    .brif(base_is_null, null_blk, &[], deref_blk, &[]);

                builder.switch_to_block(null_blk);
                builder.seal_block(null_blk);
                state.current_block = Some(null_blk);
                let null_tensor = builder.ins().iconst(cl_types::I64, 0);
                builder.ins().jump(merge_blk, &[BlockArg::Value(null_tensor)]);

                builder.switch_to_block(deref_blk);
                builder.seal_block(deref_blk);
                state.current_block = Some(deref_blk);
                let loaded = builder.ins().load(
                    cl_types::I64,
                    MemFlagsData::trusted(),
                    table_ptr,
                    byte_off,
                );
                builder.ins().jump(merge_blk, &[BlockArg::Value(loaded)]);

                builder.switch_to_block(merge_blk);
                builder.seal_block(merge_blk);
                // Keep `state.current_block` in sync with the builder's
                // insertion point so downstream tensor-cleanup emitters
                // (which gate on `current_block` + `is_block_filled`)
                // operate on the live merge block, not the now-filled
                // pre-branch block. Mirrors `compile_short_circuit` in
                // binary_ops.rs.
                state.current_block = Some(merge_blk);
                let tensor_ptr = builder.block_params(merge_blk)[0];
                return Ok(tensor_ptr);
            }

            if let Some(layout) = self.types.struct_layouts.get(&model_name).cloned() {
                for field in &layout.fields {
                    if field.name == member_name {
                        let val = builder.ins().load(
                            field.cl_type,
                            MemFlagsData::trusted(),
                            obj_val,
                            field.offset as i32,
                        );
                        if let Some(ref wmap) = self.features.weight_map {
                            let candidates = [
                                format!("{}.{}", model_name, member_name),
                                member_name.clone(),
                            ];
                            for key in &candidates {
                                if wmap.get(key).is_some() {
                                    state.weight_values.insert(val, key.clone());
                                    state.weights_by_name.insert(key.clone(), val);
                                    break;
                                }
                            }
                        }
                        // ELTLS: register model weight field accesses as
                        // BorrowedWeight. state.weight_values is populated
                        // just above when the loaded field matches a known
                        // model weight.
                        if state.weight_values.contains_key(&val) {
                            self.set_ownership(
                                builder,
                                state,
                                val,
                                Ownership::BorrowedWeight,
                            );
                        }
                        return Ok(val);
                    }
                }
                return Err(CodegenError::new(format!(
                    "model '{model_name}' has no field '{member_name}'"
                )));
            }
        }

        // Tensor property access
        if obj_type.is_tensor() {
            // A temporary whose property is read (`f(x).shape`, `(a @ b).T`)
            // is this statement's to free: the shape and the rank are copies,
            // and a transpose holds a reference of its own.
            self.track_nested_result(builder, state, object, obj_val);
            return match member_name.as_str() {
                "shape" => self.compile_call_by_name(builder, "nsl_tensor_shape", &[obj_val]),
                "ndim" => self.compile_call_by_name(builder, "nsl_tensor_ndim", &[obj_val]),
                "T" => self.compile_call_by_name(builder, "nsl_tensor_matrix_t", &[obj_val]),
                _ => Err(CodegenError::new(format!(
                    "unknown tensor property '.{member_name}'"
                ))),
            };
        }

        // `s.upper` or `xs.append` without a call: there is no value to make,
        // and the dict access below would read the object as a dict.
        if matches!(obj_type, Type::Str | Type::List(_))
            && matches!(self.node_type(expr.id), Type::Function { .. })
        {
            return Err(CodegenError::new(format!(
                "'.{member_name}' is a method and can only be called; to pass it on, \
                 wrap it in a lambda such as `|x| value.{member_name}(x)`"
            )));
        }

        // Dict-like member access: obj.field → nsl_dict_get_str(obj, "field")
        // This is the correct path for Dict<String, Tensor> types (e.g., train block batches).
        // Warn if the object type is Unknown — this means type inference failed upstream.
        if matches!(obj_type, Type::Unknown) {
            nsl_log::nsl_log!(WARN, "nsl-codegen", 
                "[nsl-codegen] warning: member access '.{member_name}' on Unknown-typed object — \
                 falling through to dict access. This may be a type inference gap."
            );
        }
        {
            // Ensure the key string is in the string pool
            if !self.string_pool.contains_key(member_name.as_str()) {
                self.intern_string(&member_name)?;
            }
            if let Ok(key_str) = self.compile_string_literal(builder, &member_name) {
                // A tensor of a dict is read as `d["k"]` reads it: copied, or
                // given one more reference, at once, so the dict keeps its own
                // and releases it when the entry is stored over. Only of a
                // value known to be a dict: this arm also reads what the
                // compiler could not type.
                let peeks = self.node_type(expr.id).is_tensor()
                    && matches!(obj_type, Type::Dict(_, _));
                let get = if peeks { "nsl_dict_peek_str" } else { "nsl_dict_get_str" };
                let result = self.compile_call_by_name(builder, get, &[obj_val, key_str]);
                if let Ok(value) = result {
                    if self.node_type(expr.id).is_tensor() {
                        // Lent only by a value known to be a dict: this arm
                        // also reads what the compiler could not type.
                        let lend = state.lend_read == Some(expr.id)
                            && matches!(obj_type, Type::Dict(_, _));
                        return self.take_stored_tensor(builder, state, value, lend);
                    }
                    // A float's slot holds its bits, and an int's or a bool's
                    // is wider than the value: read as `d["k"]` does.
                    return Ok(match &obj_type {
                        Type::Dict(_, value_ty) => self.read_slot(builder, value, value_ty),
                        _ => value,
                    });
                }
            }
        }

        Err(CodegenError::new(format!(
            "member access not supported: .{member_name}"
        )))
    }

    /// The statement's own reference to `value`, a tensor a dict read found:
    /// to a copy of it, or, where `compile_operand` asked, to it.
    fn take_stored_tensor(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        value: Value,
        lend: bool,
    ) -> Result<Value, CodegenError> {
        // Traced: inside a grad or train block the copy is an identity of the
        // stored tensor, so the gradient reaches it.
        let (name, ownership) = if lend {
            ("nsl_tensor_lend_stored", Ownership::Lent)
        } else {
            ("nsl_tensor_clone_stored", Ownership::Owned)
        };
        let taken = self.compile_call_by_name(builder, name, &[value])?;
        state.cleanup.tensor_temporaries.push(taken);
        self.set_ownership(builder, state, taken, ownership);
        Ok(taken)
    }

    /// [`Self::compile_nested_expr`] of an operand that an operator only
    /// reads, `later` being the operands evaluated after it and before the
    /// operator runs. Where `expr` reads a tensor from a dict and no such
    /// operand can write a tensor, the operator is lent the dict's own tensor
    /// instead of a copy of it. A grad, train or distill block reads copies.
    pub(crate) fn compile_operand(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
        later: &[&Expr],
    ) -> Result<Value, CodegenError> {
        let read = unparen(expr);
        let lends = !state.flags.in_tape_region
            && !state.flags.in_ad_block
            && self.is_dict_tensor_read(read)
            && later.iter().all(|e| self.evaluates_without_a_call(e));
        if !lends {
            return self.compile_nested_expr(builder, state, expr);
        }
        let outer = state.lend_read.replace(read.id);
        let value = self.compile_nested_expr(builder, state, expr);
        state.lend_read = outer;
        value
    }

    /// `d["k"]` or `d.k` of a dict of tensors.
    fn is_dict_tensor_read(&self, expr: &Expr) -> bool {
        let object = match &expr.kind {
            ExprKind::Subscript { object, index }
                if matches!(index.as_ref(), SubscriptKind::Index(_)) => object,
            ExprKind::MemberAccess { object, .. } => object,
            _ => return false,
        };
        matches!(self.node_type(object.id), Type::Dict(_, value) if value.is_tensor())
    }

    /// Whether evaluating `expr` calls no function and writes no tensor. Only
    /// what is listed here: a name, a number, a dict or list read by a name or
    /// a literal, and arithmetic of those.
    fn evaluates_without_a_call(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::Ident(_) => true,
            ExprKind::Paren(inner) => self.evaluates_without_a_call(inner),
            ExprKind::UnaryOp { op: UnaryOp::Neg, operand } => {
                self.evaluates_without_a_call(operand)
            }
            ExprKind::Subscript { object, index } => {
                matches!(object.kind, ExprKind::Ident(_))
                    && matches!(self.node_type(object.id), Type::Dict(_, _) | Type::List(_))
                    && matches!(index.as_ref(), SubscriptKind::Index(key) if is_name_or_literal(key))
            }
            ExprKind::MemberAccess { object, .. } => {
                matches!(object.kind, ExprKind::Ident(_))
                    && matches!(self.node_type(object.id), Type::Dict(_, _))
            }
            ExprKind::BinaryOp { left, op, right } => {
                is_arithmetic(*op)
                    && [left, right].into_iter().all(|e| {
                        let ty = self.node_type(e.id);
                        (ty.is_tensor() || is_number(ty)) && self.evaluates_without_a_call(e)
                    })
            }
            _ => false,
        }
    }

    /// `d["k"]` or `d.k` where it is a grad block's target: the tensor the
    /// dict holds, not the copy a read of it makes. The block's reads record
    /// their copies against that tensor, so their gradient is its gradient.
    /// `None` where `expr` is not such a read.
    pub(crate) fn compile_dict_entry(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
    ) -> Result<Option<Value>, CodegenError> {
        let (object, key) = match &expr.kind {
            ExprKind::Paren(inner) => return self.compile_dict_entry(builder, state, inner),
            ExprKind::MemberAccess { object, member } => (object, Err(*member)),
            ExprKind::Subscript { object, index } => match index.as_ref() {
                SubscriptKind::Index(key) => (object, Ok(key)),
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };
        if !self.node_type(expr.id).is_tensor()
            || !matches!(self.node_type(object.id), Type::Dict(_, _))
        {
            return Ok(None);
        }
        let dict = self.compile_expr(builder, state, object)?;
        let key = match key {
            Ok(key) => self.compile_expr(builder, state, key)?,
            Err(member) => {
                let name = self.resolve_sym(member).to_string();
                self.intern_string(&name)?;
                self.compile_string_literal(builder, &name)?
            }
        };
        self.compile_call_by_name(builder, "nsl_dict_get_str", &[dict, key])
            .map(Some)
    }

    /// Whether `expr` is a subscript of a tensor that makes a new tensor: a
    /// row `t[i]`, a range `t[a:b]`, or both, `t[:, 0]`. (`t[i, j]`, an index
    /// for every axis, reads a float.)
    pub(crate) fn is_tensor_copy_subscript(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Subscript { object, index } => {
                self.node_type(object.id).is_tensor() && !indexes_one_element(index)
            }
            _ => false,
        }
    }

    /// `t[...]` for the subscripts of `is_tensor_copy_subscript`: one
    /// `select` or `slice` per axis named, the result an owned tensor.
    fn compile_tensor_copy(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        tensor: Value,
        index: &SubscriptKind,
    ) -> Result<Value, CodegenError> {
        let axes = match index {
            SubscriptKind::MultiDim(axes) => axes.as_slice(),
            one => std::slice::from_ref(one),
        };
        let mut copy: Option<Value> = None;
        let mut axis = 0;
        for (i, part) in axes.iter().enumerate() {
            let last = i + 1 == axes.len();
            let source = copy.unwrap_or(tensor);
            let at = builder.ins().iconst(cl_types::I64, axis);
            let next = match part {
                SubscriptKind::Index(index) => {
                    let index = self.compile_int(builder, state, index)?;
                    self.compile_call_by_name(builder, "nsl_tensor_select", &[source, at, index])?
                }
                // `:` keeps the axis whole; only `t[:]` has to copy for it.
                SubscriptKind::Slice { lower: None, upper: None, .. } if !last || copy.is_some() => {
                    axis += 1;
                    continue;
                }
                SubscriptKind::Slice { lower, upper, step: None } => {
                    let start = match lower {
                        Some(e) => self.compile_int(builder, state, e)?,
                        None => builder.ins().iconst(cl_types::I64, 0),
                    };
                    let end = match upper {
                        Some(e) => self.compile_int(builder, state, e)?,
                        None => builder.ins().iconst(cl_types::I64, i64::MAX),
                    };
                    axis += 1;
                    self.compile_call_by_name(builder, "nsl_tensor_slice", &[source, at, start, end])?
                }
                _ => return Err(CodegenError::new("a tensor slice has no step")),
            };
            // Each step's input but the tensor itself is a temporary.
            if let Some(done) = copy.replace(next) {
                Self::track_tensor_temporary(state, done);
            }
        }
        copy.ok_or_else(|| CodegenError::new("an empty subscript"))
    }

    /// A bound or the step of a list or str slice; `i64::MIN` where none is
    /// written.
    fn compile_slice_bound(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        bound: Option<&Expr>,
    ) -> Result<Value, CodegenError> {
        let Some(expr) = bound else {
            return Ok(builder.ins().iconst(cl_types::I64, i64::MIN));
        };
        let val = self.compile_expr(builder, state, expr)?;
        Ok(self.widen_position(builder, val, expr))
    }

    /// `val`, the value of `expr`, as a position the runtime takes: an
    /// `int32`, `int16`, `int8` or `uint8` is narrower, the last unsigned.
    fn widen_position(&self, builder: &mut FunctionBuilder, val: Value, expr: &Expr) -> Value {
        if matches!(self.node_type(expr.id).strip_borrow(), Type::Uint8)
            && builder.func.dfg.value_type(val) == cl_types::I8
        {
            builder.ins().uextend(cl_types::I64, val)
        } else {
            self.coerce_arg(builder, val, cl_types::I64)
        }
    }

    pub(crate) fn compile_subscript(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        object: &Expr,
        index: &SubscriptKind,
        full_expr: &Expr,
    ) -> Result<Value, CodegenError> {
        self.refuse_loader_value(state, object, "indexed")?;
        if self.is_tensor_copy_subscript(full_expr) {
            let tensor = self.compile_nested_expr(builder, state, object)?;
            return self.compile_tensor_copy(builder, state, tensor, index);
        }
        if self.is_tuple(object) {
            Self::read_tuple(state, object);
        }
        let obj_val = self.compile_expr(builder, state, object)?;
        match index {
            SubscriptKind::Index(idx_expr) => {
                let idx_val = self.compile_expr(builder, state, idx_expr)?;
                let obj_type = self.node_type(object.id).clone();
                match &obj_type {
                    Type::Dict(_, value_ty) => {
                        // A tensor is copied, or given one more reference, at
                        // once, so the dict may go on to release it.
                        let get = if value_ty.is_tensor() {
                            "nsl_dict_peek_str"
                        } else {
                            "nsl_dict_get_str"
                        };
                        let fid = self.registry.runtime_fns[get].0;
                        let fref = self.module.declare_func_in_func(fid, builder.func);
                        let call = builder.ins().call(fref, &[obj_val, idx_val]);
                        let value = builder.inst_results(call)[0];
                        // A key made for this lookup is done with.
                        self.free_consumed_str(builder, state, idx_expr, idx_val)?;
                        if value_ty.is_tensor() {
                            let lend = state.lend_read == Some(full_expr.id);
                            return self.take_stored_tensor(builder, state, value, lend);
                        }
                        Ok(self.read_slot(builder, value, value_ty))
                    }
                    Type::Str => {
                        // One character; `s[-1]` is the last, whose end is
                        // the end of the string rather than position 0.
                        let idx_val = self.widen_position(builder, idx_val, idx_expr);
                        let last = builder.ins().icmp_imm_s(IntCC::Equal, idx_val, -1);
                        let next = builder.ins().iadd_imm_s(idx_val, 1);
                        let open = builder.ins().iconst(cl_types::I64, i64::MIN);
                        let end = builder.ins().select(last, open, next);
                        let one = self.compile_call_by_name(builder, "nsl_str_slice", &[obj_val, idx_val, end, open])?;
                        // The character is a copy.
                        self.free_consumed_str(builder, state, object, obj_val)?;
                        Ok(one)
                    }
                    Type::FixedModelArray { size, .. } | Type::FixedTensorArray { size, .. } => {
                        // `blocks[i]` on a `[Block; N]` or `[Tensor; N]`
                        // field. The array is N inline element pointers (the
                        // layout the `for block in self.blocks` loop walks),
                        // not an NslList, and the list path below read its
                        // first words as a list header: `m.blocks[0].w`
                        // yielded a garbage handle and aborted on first use.
                        let size = *size;
                        let array = match &obj_type {
                            Type::FixedTensorArray { .. } => "tensor array",
                            _ => "model array",
                        };
                        if let ExprKind::IntLiteral(i) = &idx_expr.kind
                            && !(0..size).contains(i)
                        {
                            return Err(CodegenError::new(format!(
                                "index {i} is out of range for a {array} of {size} element(s)"
                            )));
                        }
                        // An `int32` index, at the width of the address.
                        let idx_val = self.coerce_arg(builder, idx_val, cl_types::I64);
                        let zero = builder.ins().iconst(cl_types::I64, 0);
                        let limit = builder.ins().iconst(cl_types::I64, size);
                        let non_negative = builder.ins().icmp(
                            IntCC::SignedGreaterThanOrEqual,
                            idx_val,
                            zero,
                        );
                        let below_limit = builder.ins().icmp(
                            IntCC::SignedLessThan,
                            idx_val,
                            limit,
                        );
                        let in_range = builder.ins().band(non_negative, below_limit);
                        let message = format!("nsl: {array} index out of range");
                        self.intern_string(&message)?;
                        let message_ptr = self.compile_string_literal(builder, &message)?;
                        self.compile_call_by_name(builder, "nsl_assert", &[in_range, message_ptr])?;
                        let eight = builder.ins().iconst(cl_types::I64, 8);
                        let offset = builder.ins().imul(idx_val, eight);
                        let addr = builder.ins().iadd(obj_val, offset);
                        Ok(builder
                            .ins()
                            .load(cl_types::I64, MemFlagsData::trusted(), addr, 0))
                    }
                    _ => {
                        // Default: list subscript. Warn if the type is Unknown.
                        if matches!(obj_type, Type::Unknown)
                            && self.node_type(idx_expr.id) != &Type::Str
                        {
                            nsl_log::nsl_log!(WARN, "nsl-codegen", 
                                "[nsl-codegen] warning: subscript on Unknown-typed object — \
                                 defaulting to list access"
                            );
                        }
                        let elem_ty = match &obj_type {
                            Type::List(elem) => elem.as_ref().clone(),
                            // The checker resolved which element this is.
                            Type::Tuple(_) => self.node_type(full_expr.id).clone(),
                            _ => Type::Unknown,
                        };
                        // Untyped, the object may be a tensor as well, or,
                        // with a string key, a dict.
                        // A list may give up the reference it has to a
                        // tensor, so a read that is done with it, or that a
                        // name owns, takes one and leaves the list's.
                        let for_name = self.reads_list_tensor_for_a_name(state, full_expr);
                        let held = !for_name
                            && self.reads_list_tensor_for_the_statement(state, full_expr);
                        let get = if for_name || held {
                            "nsl_list_get_tensor"
                        } else if state.owned.counts_read(full_expr.id) {
                            // `let n = xs[i]` of a list, which `n` releases.
                            "nsl_list_get_shared"
                        } else if !obj_type.is_indeterminate() {
                            "nsl_list_get"
                        } else if self.node_type(idx_expr.id) == &Type::Str {
                            "nsl_dict_get_str"
                        } else {
                            "nsl_value_get"
                        };
                        let slot = self.compile_call_by_name(builder, get, &[obj_val, idx_val])?;
                        // An untyped dict's key made for this lookup.
                        self.free_consumed_str(builder, state, idx_expr, idx_val)?;
                        let element = self.read_slot(builder, slot, &elem_ty);
                        // A tensor read out of a tuple gets a reference of
                        // its own: the tuple may give its up first.
                        if self.reads_tuple_tensor(full_expr) {
                            self.compile_call_by_name(builder, "nsl_tensor_retain", &[element])?;
                        }
                        if held {
                            state.holds.push(element);
                        } else if for_name || self.reads_tuple_tensor(full_expr) {
                            state.cleanup.tensor_temporaries.push(element);
                            self.set_ownership(builder, state, element, Ownership::Owned);
                        }
                        Ok(element)
                    }
                }
            }
            SubscriptKind::Slice { lower, upper, step } => {
                let lo = self.compile_slice_bound(builder, state, lower.as_ref())?;
                let hi = self.compile_slice_bound(builder, state, upper.as_ref())?;
                let st = self.compile_slice_bound(builder, state, step.as_ref())?;

                let obj_type = self.node_type(object.id).clone();
                let fn_name = match obj_type {
                    Type::Str => "nsl_str_slice",
                    ty if ty.is_indeterminate() => "nsl_value_slice",
                    _ => "nsl_list_slice",
                };
                let fid = self.registry.runtime_fns[fn_name].0;
                let fref = self.module.declare_func_in_func(fid, builder.func);
                let call = builder.ins().call(fref, &[obj_val, lo, hi, st]);
                let part = builder.inst_results(call)[0];
                if fn_name == "nsl_str_slice" {
                    self.free_consumed_str(builder, state, object, obj_val)?;
                }
                Ok(part)
            }
            SubscriptKind::MultiDim(dims) => {
                // Tensor element read: t[i, j, ...] → nsl_tensor_get(t, [i, j, ...]).
                // The runtime validates arity against ndim, bounds-checks each
                // index, and applies strides; it returns the element as F64.
                let obj_type = self.node_type(object.id).clone();
                if !obj_type.is_tensor() && !obj_type.is_indeterminate() {
                    return Err(CodegenError::new(format!(
                        "multi-dim subscript requires a tensor, got {obj_type:?}"
                    )));
                }
                let indices_list = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
                for dim in dims {
                    let SubscriptKind::Index(idx_expr) = dim else {
                        return Err(CodegenError::new(
                            "`x[a:b, i]` needs `x` to be declared a Tensor",
                        ));
                    };
                    let idx_raw = self.compile_expr(builder, state, idx_expr)?;
                    // Indices must be I64 for the runtime; coerce float indices.
                    let idx_val = if matches!(
                        self.node_type(idx_expr.id),
                        nsl_semantic::types::Type::Float
                    ) {
                        builder.ins().fcvt_to_sint(cl_types::I64, idx_raw)
                    } else {
                        idx_raw
                    };
                    self.compile_call_by_name(builder, "nsl_list_push", &[indices_list, idx_val])?;
                }
                let elem = self.compile_call_by_name(
                    builder,
                    "nsl_tensor_get",
                    &[obj_val, indices_list],
                )?;
                self.compile_call_by_name(builder, "nsl_list_free", &[indices_list])?;
                // The element is a copy, so a tensor made only to be read
                // here (`f(x)[0, 1]`) is this statement's to free.
                self.track_nested_result(builder, state, object, obj_val);
                Ok(elem)
            }
        }
    }

    pub(crate) fn compile_type_conversion(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        target_type: &str,
        args: &[nsl_ast::expr::Arg],
    ) -> Result<Value, CodegenError> {
        if args.len() != 1 {
            return Err(CodegenError::new(format!(
                "{target_type}() takes exactly 1 argument"
            )));
        }
        // `str(x * 2)` copies what it needs, so the temporary is freed with
        // the statement. The other conversions may return their argument.
        let base = state.cleanup.tensor_temporaries.len();
        let val = if target_type == "str" {
            self.compile_nested_expr(builder, state, &args[0].value)?
        } else {
            self.compile_expr(builder, state, &args[0].value)?
        };
        let mut src_type = self.node_type(args[0].value.id).clone();
        // What the checker could not type and is a float is converted as one.
        // Not in a `datatype` method: nothing types its body, so `int()` of a
        // float there leaves a float, as its `return` expects.
        if src_type.is_indeterminate()
            && !state.flags.in_dtype_method
            && builder.func.dfg.value_type(val) == cl_types::F64 {
            src_type = Type::Float;
        }

        // A tensor converts as the number its one element holds (the pointer
        // itself is never the answer).
        if target_type != "str" && self.is_tensor_value(builder, state, &args[0].value, val) {
            self.track_owned_tensor_expr_result(builder, state, &args[0].value, val);
            // `bool()` asks what a condition asks, so `none` is false.
            if target_type == "bool" {
                let holds = self.tensor_truth(builder, state, val)?;
                self.free_condition_temporaries(builder, state, base, holds);
                return Ok(holds);
            }
            let number = self.tensor_number(builder, val)?;
            self.free_condition_temporaries(builder, state, base, number);
            return Ok(match target_type {
                "int" => builder.ins().fcvt_to_sint_sat(cl_types::I64, number),
                _ => number,
            });
        }

        match target_type {
            "int" => match &src_type {
                Type::Int | Type::Int64 => Ok(val),
                Type::Int32 => Ok(builder.ins().sextend(cl_types::I64, val)),
                Type::Int16 => Ok(builder.ins().sextend(cl_types::I64, val)),
                Type::Int8 => Ok(builder.ins().sextend(cl_types::I64, val)),
                Type::Float | Type::F64 => Ok(builder.ins().fcvt_to_sint_sat(cl_types::I64, val)),
                // The narrow float types are all held as f32.
                Type::F32 | Type::Fp16 | Type::Bf16 | Type::Fp8E4m3 | Type::Fp8E5m2 => {
                    let promoted = builder.ins().fpromote(cl_types::F64, val);
                    Ok(builder.ins().fcvt_to_sint_sat(cl_types::I64, promoted))
                }
                Type::Bool => Ok(builder.ins().uextend(cl_types::I64, val)),
                Type::Str => {
                    let fid = self.registry.runtime_fns["nsl_str_to_int"].0;
                    let fref = self.module.declare_func_in_func(fid, builder.func);
                    let call = builder.ins().call(fref, &[val]);
                    let number = builder.inst_results(call)[0];
                    self.free_consumed_str(builder, state, &args[0].value, val)?;
                    Ok(number)
                }
                _ => Ok(val),
            },
            "float" => match &src_type {
                Type::Float | Type::F64 => Ok(val),
                Type::F32 | Type::Fp16 | Type::Bf16 | Type::Fp8E4m3 | Type::Fp8E5m2 => {
                    Ok(builder.ins().fpromote(cl_types::F64, val))
                }
                Type::Int | Type::Int64 => Ok(builder.ins().fcvt_from_sint(cl_types::F64, val)),
                Type::Int32 | Type::Int16 | Type::Int8 => {
                    let widened = builder.ins().sextend(cl_types::I64, val);
                    Ok(builder.ins().fcvt_from_sint(cl_types::F64, widened))
                }
                Type::Bool => {
                    let ext = builder.ins().uextend(cl_types::I64, val);
                    Ok(builder.ins().fcvt_from_sint(cl_types::F64, ext))
                }
                Type::Str => {
                    let fid = self.registry.runtime_fns["nsl_str_to_float"].0;
                    let fref = self.module.declare_func_in_func(fid, builder.func);
                    let call = builder.ins().call(fref, &[val]);
                    let number = builder.inst_results(call)[0];
                    self.free_consumed_str(builder, state, &args[0].value, val)?;
                    Ok(number)
                }
                _ => Ok(builder.ins().fcvt_from_sint(cl_types::F64, val)),
            },
            "str" => self.value_to_string(builder, val, &src_type),
            "bool" => match &src_type {
                Type::Bool => Ok(val),
                Type::Int | Type::Int64 | Type::Int32 | Type::Int16 | Type::Int8 => {
                    Ok(builder.ins().icmp_imm_s(IntCC::NotEqual, val, 0))
                }
                Type::Float | Type::F64 => {
                    let zero = builder.ins().f64const(0.0);
                    Ok(builder.ins().fcmp(FloatCC::NotEqual, val, zero))
                }
                Type::F32 | Type::Fp16 | Type::Bf16 | Type::Fp8E4m3 | Type::Fp8E5m2 => {
                    let zero = builder.ins().f32const(0.0);
                    Ok(builder.ins().fcmp(FloatCC::NotEqual, val, zero))
                }
                _ => Ok(builder.ins().icmp_imm_s(IntCC::NotEqual, val, 0)),
            },
            _ => Err(CodegenError::new(format!(
                "unknown type conversion: {target_type}()"
            ))),
        }
    }
}

/// B.2.1: recognise synthesized adapter field names. These are never
/// physically laid out in the model struct — they are routed through the
/// side-table pointer stored at `StructLayout::adapter_sidetable_offset`.
pub(crate) fn is_synthesized_adapter_field_name(name: &str) -> bool {
    name.starts_with("lora_A_")
        || name.starts_with("lora_B_")
        || name.starts_with("ia3_scale_")
        || name.starts_with("gate_")
}

impl Compiler<'_> {
    /// B.2.1: linear index of a synthesized adapter field within the
    /// flattened `synthesized_fields` sequence across every active adapter
    /// site targeting `model_name`, in insertion order as produced by
    /// `wrga_adapter_inject::run`.
    ///
    /// **Ordering invariant:** this MUST match the iteration order used by
    /// the future init pass that populates the side-table, otherwise an
    /// access to `self.lora_A_<site>` would dereference the wrong tensor.
    /// The insertion order is: outer loop over `plan.placements` in the
    /// order produced by WRGA; inner loop over each placement's
    /// `synthesized_fields` vec. Only placements whose target field is
    /// declared on `model_name` participate. Every site in the bus resolved
    /// (an unresolved target is a compile error), so there is nothing to
    /// skip here or in the init pass.
    pub(crate) fn adapter_field_index(
        &self,
        model_name: &str,
        field_name: &str,
    ) -> Option<usize> {
        // B.2.1 Task 5.5: read directly from `adapter_sites` (set by the
        // pre-scan pass) rather than `bus.wrga_plan` — the latter is
        // overwritten inside @train-block lowering with a real Wengert plan
        // that has no decorated placements when its placement names don't
        // syntactically match the @adapter target pattern.
        let mut idx: usize = 0;
        for site in self.bus.adapter_sites() {
            if site.target_model != model_name {
                continue;
            }
            for synth in &site.synthesized_fields {
                if synth == field_name {
                    return Some(idx);
                }
                idx += 1;
            }
        }
        None
    }
}

/// `+ - * / @`, the operators whose tensor forms only read their operands.
pub(super) fn is_arithmetic(op: BinOp) -> bool {
    matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::MatMul)
}

/// A name or a literal, as a dict key or a list index.
fn is_name_or_literal(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Ident(_) | ExprKind::IntLiteral(_) | ExprKind::StringLiteral(_) => true,
        ExprKind::Paren(inner) => is_name_or_literal(inner),
        ExprKind::UnaryOp { op: UnaryOp::Neg, operand } => {
            matches!(operand.kind, ExprKind::IntLiteral(_))
        }
        _ => false,
    }
}

/// Whether a subscript of a tensor names one element: `t[i, j]`.
pub(crate) fn indexes_one_element(index: &SubscriptKind) -> bool {
    matches!(index, SubscriptKind::MultiDim(axes)
        if axes.iter().all(|axis| matches!(axis, SubscriptKind::Index(_))))
}
