//! A trained weight the step reads under a name the compiler takes for a
//! constant: a variable bound outside the step (`let t = m.w`), or a
//! `@freeze`-frozen field tied to a trainable one. The tape keys on the
//! tensor, so it keeps the gradient of that read; only the run can tell that
//! the two names hold one tensor.
//!
//! The gradients with respect to those names are therefore lowered a second
//! time, behind a runtime test that fails unless one of them is such an alias,
//! and added into the trainable slot that holds the tensor.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::wengert::{PrimalOp, VarId, WengertList};

/// What [`Compiler::emit_alias_gradients`] reads.
pub(crate) struct AliasGradInputs<'a> {
    /// The primal tape the forward was lowered from.
    pub(crate) primal: &'a WengertList,
    /// The second adjoint's first VarId, above every one already in use.
    pub(crate) first_var: VarId,
    /// The lowered primal: every value an adjoint may read is still live.
    pub(crate) full_vars: &'a crate::wengert_lower::VarMap,
    /// The primal VarIds of the names that could be aliases.
    pub(crate) candidates: &'a [VarId],
    pub(crate) param_list: Value,
    /// Where each parameter's gradient goes, by `param_list` slot: the FASE
    /// accumulation buffers, or the gradient list.
    pub(crate) dest_list: Value,
    pub(crate) scale: f64,
    /// Whether `dest_list` lives on the host (`--optim-state-offload`).
    pub(crate) offload: bool,
    /// Whether the forward left what a second backward reads. Where it did
    /// not (checkpointing, weight streaming, a backward planned with the
    /// forward, a fused loss, a storage plan), an alias stops the run.
    pub(crate) supported: bool,
}

impl Compiler<'_> {
    pub(crate) fn emit_alias_gradients(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        inputs: AliasGradInputs<'_>,
    ) -> Result<(), CodegenError> {
        let AliasGradInputs {
            primal,
            first_var,
            full_vars,
            candidates,
            param_list,
            dest_list,
            scale,
            offload,
            supported,
        } = inputs;

        // Only a pointer can be a parameter.
        let candidates: Vec<(VarId, Value)> = candidates
            .iter()
            .filter_map(|&vid| full_vars.get(&vid).map(|&v| (vid, v)))
            .filter(|&(_, v)| builder.func.dfg.value_type(v) == cl_types::I64)
            .collect();
        if candidates.is_empty() {
            return Ok(());
        }

        let mut generator = crate::source_ad::AdjointGenerator::new(first_var);
        let mut adjoint = generator.generate(primal);
        // A name with no adjoint is read only where no gradient passes
        // (its shape, `.item()`), so there is nothing to lose through it.
        let wanted: Vec<(VarId, VarId, Value)> = candidates
            .iter()
            .filter_map(|&(vid, v)| generator.adjoint_of(vid).map(|adj| (vid, adj, v)))
            .collect();
        if wanted.is_empty() {
            return Ok(());
        }
        let needed: std::collections::HashSet<VarId> = wanted.iter().map(|&(_, adj, _)| adj).collect();
        adjoint.ops = crate::source_ad::eliminate_dead_gradients(&adjoint.ops, &needed);
        // A fused loss's backward takes what its forward saved, so it lowers
        // once: the plain adjoint has done that already.
        let lowers_once = adjoint.ops.iter().any(|op| {
            matches!(
                op.op,
                PrimalOp::FusedLinearCeBackwardExtract { .. }
                    | PrimalOp::FusedKlCeBackwardExtract { .. }
            )
        });
        if !supported || lowers_once {
            for (_, _, value) in wanted {
                self.compile_call_by_name(builder, "nsl_train_param_alias_guard", &[value, param_list])?;
            }
            return Ok(());
        }

        let mut slots = Vec::with_capacity(wanted.len());
        let mut any = builder.ins().iconst(cl_types::I8, 0);
        for &(_, _, value) in &wanted {
            let slot = self.compile_call_by_name(builder, "nsl_train_param_slot", &[value, param_list])?;
            let found = builder.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, slot, 0);
            any = builder.ins().bor(any, found);
            slots.push((slot, found));
        }
        let aliased = builder.create_block();
        let done = builder.create_block();
        builder.ins().brif(any, aliased, &[], done, &[]);
        builder.switch_to_block(aliased);
        builder.seal_block(aliased);
        state.current_block = Some(aliased);

        let lowered = crate::wengert_lower::compile_wengert_ops(
            self, builder, state, &adjoint, full_vars, None,
        )?;
        for (&(_, adj, value), (slot, found)) in wanted.iter().zip(slots) {
            let Some(&grad) = lowered.var_map.get(&adj) else {
                self.compile_call_by_name(builder, "nsl_train_param_alias_guard", &[value, param_list])?;
                continue;
            };
            let add = builder.create_block();
            let next = builder.create_block();
            builder.ins().brif(found, add, &[], next, &[]);
            builder.switch_to_block(add);
            builder.seal_block(add);
            state.current_block = Some(add);
            let dest = self.compile_call_by_name(builder, "nsl_list_get", &[dest_list, slot])?;
            self.fase_emit_accumulate(builder, dest, grad, scale, offload)?;
            builder.ins().jump(next, &[]);
            builder.switch_to_block(next);
            builder.seal_block(next);
            state.current_block = Some(next);
        }
        self.free_wengert_owned_values(builder, &lowered.owned_values, &lowered.explicit_freed_vars)?;
        builder.ins().jump(done, &[]);
        builder.switch_to_block(done);
        builder.seal_block(done);
        state.current_block = Some(done);
        Ok(())
    }
}
