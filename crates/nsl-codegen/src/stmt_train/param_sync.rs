//! Emission of the calls into `nsl_runtime::train_params`, which keep the
//! tensors the optimizer steps the ones the model reads when the program
//! assigns a field of the trained model. A train block whose model is not
//! assigned gets none of them; the call after a store to a model field
//! ([`Compiler::emit_param_written`]) is in every program with a train block,
//! since the store may be in any function the step calls.

use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{InstBuilder, StackSlot, StackSlotData, StackSlotKind, Value};
use cranelift_frontend::{FunctionBuilder, Variable};
use nsl_ast::Symbol;
use nsl_ast::arena::AstArena;
use nsl_ast::block::CallbackDef;
use nsl_ast::expr::{ExprKind, SubscriptKind};
use nsl_ast::ExprId;
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::StmtId;
use nsl_ast::visitor::{Visitor, walk_expr, walk_stmt};

use crate::compiler::Compiler;
use crate::context::{FuncState, StructLayout};
use crate::error::CodegenError;
use crate::stmt::FieldPlan;

pub(crate) struct ParamSync {
    /// What `nsl_train_params_new` returned.
    pub(crate) handle: Value,
    /// The model's variable when the block started: a later `let` of the same
    /// name is another one, which the step body does not read.
    model_var: Variable,
    /// The field addresses, as last computed.
    slots: StackSlot,
    /// Per parameter path, in list order, then per tensor of the model that
    /// is not trained.
    plans: Vec<FieldPlan>,
}

/// What a sync follows.
pub(crate) enum SyncAfter {
    /// A callback.
    Code,
    /// A backward, with the step's gradients, each filed by the tensor it
    /// was taken for.
    Backward(Value),
    /// A backward that filed its gradients by the path read: the
    /// accumulators of a deferred window under `--source-ad`.
    BackwardByPath(Value),
}

/// Whether a statement assigns the name `sym` itself.
struct Rebinds {
    sym: Symbol,
    found: bool,
}

impl Visitor for Rebinds {
    fn visit_stmt(&mut self, arena: &AstArena, stmt_id: StmtId) {
        if let StmtKind::Assign { target, .. } = arena.stmt_kind(stmt_id)
            && matches!(arena.expr_kind(*target), ExprKind::Ident(name) if *name == self.sym)
        {
            self.found = true;
        }
        walk_stmt(self, arena, stmt_id);
    }
}

/// The tensors an expression names: whether the field `place` is one, and
/// whether there is any other.
struct Names<'a, 'c> {
    compiler: &'a Compiler<'c>,
    place: ExprId,
    place_read: bool,
    other: bool,
}

impl Visitor for Names<'_, '_> {
    fn visit_expr(&mut self, arena: &AstArena, expr_id: ExprId) {
        if same_place(arena, self.place, expr_id) {
            self.place_read = true;
            return;
        }
        // A call names a function or a method, not a tensor of its own.
        if let ExprKind::Call { callee, args } = arena.expr_kind(expr_id) {
            if let ExprKind::MemberAccess { object, .. } = arena.expr_kind(*callee) {
                self.visit_expr(arena, *object);
            }
            for arg in arena.args(*args) {
                self.visit_expr(arena, arg.value);
            }
            return;
        }
        if matches!(arena.expr_kind(expr_id), ExprKind::Ident(_) | ExprKind::MemberAccess { .. }) {
            let ty = self.compiler.node_type(arena.expr_id(expr_id));
            self.other |= ty.is_tensor() || ty.is_indeterminate();
        }
        walk_expr(self, arena, expr_id);
    }
}

/// Whether two expressions name one field, by their shape: `m.blocks[0].w`.
fn same_place(arena: &AstArena, a: ExprId, b: ExprId) -> bool {
    match (arena.expr_kind(a), arena.expr_kind(b)) {
        (ExprKind::Ident(a), ExprKind::Ident(b)) => a == b,
        (ExprKind::SelfRef, ExprKind::SelfRef) => true,
        (ExprKind::IntLiteral(a), ExprKind::IntLiteral(b)) => a == b,
        (
            ExprKind::MemberAccess { object: a, member: x },
            ExprKind::MemberAccess { object: b, member: y },
        ) => x == y && same_place(arena, *a, *b),
        (
            ExprKind::Subscript { object: a, index: i },
            ExprKind::Subscript { object: b, index: j },
        ) => match (arena.subscript(*i), arena.subscript(*j)) {
            (SubscriptKind::Index(i), SubscriptKind::Index(j)) => {
                same_place(arena, *a, *b) && same_place(arena, *i, *j)
            }
            _ => false,
        },
        _ => false,
    }
}

impl Compiler<'_> {
    /// Whether the program can put another tensor under one of the model's
    /// parameter paths: it assigns a field named like one on the way there
    /// (a weight, a sub-model, an array) or an element of it, or the block
    /// assigns the model.
    pub(crate) fn trained_model_is_assigned(
        &self,
        model_sym: Symbol,
        param_paths: &[String],
        step_body: &Block,
        callbacks: &[CallbackDef],
    ) -> bool {
        let field_assigned = param_paths.iter().any(|path| {
            let parts: Vec<&str> = path.split('.').skip(1).collect();
            parts.iter().enumerate().any(|(i, part)| {
                // An element store replaces a sub-model where the field is a
                // model array, which the path goes on from by index. (A
                // tensor's element store writes the tensor in place.)
                let array = parts.get(i + 1).is_some_and(|next| next.parse::<usize>().is_ok());
                self.stored_refs.field_reassigned(part)
                    || (array && self.stored_refs.element_stored(part))
            })
        });
        let mut rebinds = Rebinds { sym: model_sym, found: false };
        for block in std::iter::once(step_body).chain(callbacks.iter().map(|cb| &cb.body)) {
            for &stmt_id in self.arena.stmts(block.stmts) {
                rebinds.visit_stmt(&self.arena, stmt_id);
            }
        }
        !param_paths.is_empty() && (field_assigned || rebinds.found)
    }

    /// Start following the parameters' fields, before the first step.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_param_sync_new(
        &mut self,
        builder: &mut FunctionBuilder,
        model_var: Variable,
        layout: &StructLayout,
        model_type_name: &str,
        param_paths: &[String],
        param_list: Value,
        windowed: bool,
    ) -> Result<ParamSync, CodegenError> {
        let mut plans: Vec<FieldPlan> = param_paths
            .iter()
            .map(|path| self.plan_nested_field(layout, model_type_name, path))
            .collect();
        // The buffers and frozen weights: what a method computes from them
        // and a weight is still that weight.
        let root = param_paths[0].split('.').next().unwrap_or_default();
        for path in self.enumerate_all_model_tensor_paths(root, model_type_name) {
            if !param_paths.contains(&path) {
                let plan = self.plan_nested_field(layout, model_type_name, &path);
                if plan.resolved {
                    plans.push(plan);
                }
            }
        }
        let slots = builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            8 * plans.len() as u32,
            3,
        ));
        let addresses = self.emit_param_slots(builder, model_var, slots, &plans, param_paths)?;
        let names = param_paths
            .iter()
            .map(|path| path.strip_prefix("$model.").unwrap_or(path))
            .collect::<Vec<_>>()
            .join("\n");
        let names = self.compile_string_literal(builder, &names)?;
        let count = builder.ins().iconst(cl_types::I64, plans.len() as i64);
        // `names` says how many of the `count` slots are parameters.
        let windowed = builder.ins().iconst(cl_types::I8, i64::from(windowed));
        let handle = self.compile_call_by_name(
            builder,
            "nsl_train_params_new",
            &[param_list, addresses, names, count, windowed],
        )?;
        Ok(ParamSync { handle, model_var, slots, plans })
    }

    /// The step's differentiation plan (source AD) says the loss reaches the
    /// parameter at `index`: a gradient list cannot say so for a gradient that
    /// is zero, and `--layerwise-accum` leaves none to read.
    pub(crate) fn emit_param_sync_connect(
        &mut self,
        builder: &mut FunctionBuilder,
        sync: &ParamSync,
        index: i64,
    ) -> Result<(), CodegenError> {
        let index = builder.ins().iconst(cl_types::I64, index);
        self.compile_call_by_name(builder, "nsl_train_params_connect", &[sync.handle, index])?;
        Ok(())
    }

    /// Copy what the program assigned into the parameters.
    pub(crate) fn emit_param_sync(
        &mut self,
        builder: &mut FunctionBuilder,
        sync: &ParamSync,
        after: SyncAfter,
    ) -> Result<(), CodegenError> {
        let addresses =
            self.emit_param_slots(builder, sync.model_var, sync.slots, &sync.plans, &[])?;
        // The second value is what `nsl_runtime::train_params` takes it for.
        let (grads, after) = match after {
            SyncAfter::Code => (builder.ins().iconst(cl_types::I64, 0), 0),
            SyncAfter::Backward(grads) => (grads, 1),
            SyncAfter::BackwardByPath(accum) => (accum, 2),
        };
        let after = builder.ins().iconst(cl_types::I8, after);
        self.compile_call_by_name(
            builder,
            "nsl_train_params_sync",
            &[sync.handle, addresses, grads, after],
        )?;
        Ok(())
    }

    /// The end of the block: release what `nsl_train_params_new` took.
    pub(crate) fn emit_param_sync_free(
        &mut self,
        builder: &mut FunctionBuilder,
        sync: Option<&ParamSync>,
    ) -> Result<(), CodegenError> {
        if let Some(sync) = sync {
            self.compile_call_by_name(builder, "nsl_train_params_free", &[sync.handle])?;
        }
        Ok(())
    }

    /// After `value` was stored in the model field `target`, which is at
    /// `slot`: inside a train block the runtime keeps the block's parameters in
    /// step with it.
    pub(crate) fn emit_param_written(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
        slot: Value,
        target: ExprId,
        value: ExprId,
        compound: bool,
    ) -> Result<(), CodegenError> {
        if !self.stored_refs.trains() {
            return Ok(());
        }
        // What a method of a model stores may be the model's own state.
        let in_method = state.variables.keys().any(|&s| self.resolve_sym(s) == "self");
        // An update computes the field's new value from its old one and no
        // other tensor: a clip or a decay, not an average with the weights.
        let mut names = Names { compiler: self, place: target, place_read: compound, other: false };
        names.visit_expr(&self.arena, value);
        let update = names.place_read && !names.other;
        // `nsl_runtime::train_params`: 1 by a method, 2 an update.
        let flags = i64::from(in_method) | (i64::from(update) << 1);
        let flags = builder.ins().iconst(cl_types::I8, flags);
        self.compile_call_by_name(builder, "nsl_train_param_written", &[slot, flags])?;
        Ok(())
    }

    /// Store each parameter field's address, walked from the model the
    /// variable holds now, and return where they are. Zero for a field of a
    /// sub-model that is unset.
    fn emit_param_slots(
        &mut self,
        builder: &mut FunctionBuilder,
        model_var: Variable,
        slots: StackSlot,
        plans: &[FieldPlan],
        param_paths: &[String],
    ) -> Result<Value, CodegenError> {
        let model = builder.use_var(model_var);
        for (i, plan) in plans.iter().enumerate() {
            let address = self.emit_field_slot_walk(builder, model, plan)?.ok_or_else(|| {
                CodegenError::new(format!(
                    "could not resolve model parameter '{}' in train block",
                    param_paths.get(i).map_or("?", String::as_str),
                ))
            })?;
            builder.ins().stack_store(cl_types::I64, address, slots, 8 * i as i32);
        }
        Ok(builder.ins().stack_addr(cl_types::I64, slots, 0))
    }
}
