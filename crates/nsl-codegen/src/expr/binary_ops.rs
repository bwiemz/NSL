use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{BlockArg, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use nsl_ast::expr::{Expr, ExprKind};
use nsl_ast::operator::BinOp;
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::expr::access::is_arithmetic;
use crate::expr::array_ops::is_number;
use crate::expr::scalar::constant_int;
use crate::types::is_float_type;

impl Compiler<'_> {
    /// ELTLS: compute the FBIP-3 flag byte for a tensor binary op from operand
    /// ownership. Returns a Cranelift I8 constant Value. In a future task
    /// only operands with `Ownership::Owned` will have their relinquish bit
    /// set — `BorrowedFromVar`, `BorrowedWeight`, and `Unknown`
    /// will all leave the bit clear. So must `Lent`: it is a dict's stored
    /// tensor, freed with the temporaries but never this operator's to write.
    ///
    /// Currently returns 0 unconditionally. The reason is that the autodiff
    /// tape is GLOBAL runtime state — when a train/grad block runs, the
    /// tape is live across every function call transitively reachable from
    /// the step body, including model methods (forward_train etc.). Those
    /// methods are compiled as independent Cranelift functions with
    /// `in_tape_region = false`; the codegen has no per-function knowledge
    /// of whether a callee may execute while a tape is active.
    ///
    /// Relinquishing an operand inside such a callee violates the tape's
    /// invariant (the tape holds a raw pointer to input data). Until we
    /// have an interprocedural analysis that propagates "may run under
    /// tape" through the call graph, we conservatively emit flags=0
    /// everywhere. The signature plumbing, consume_ownership bookkeeping,
    /// and phi-merge coordination all land in this task so later commits
    /// can flip the switch with a one-line change.
    fn compute_fbip_flags(
        &self,
        builder: &mut FunctionBuilder,
        _state: &FuncState,
        _lhs: Value,
        _rhs: Value,
    ) -> Value {
        builder.ins().iconst(cl_types::I8, 0)
    }

    pub(crate) fn compile_binary_op(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        left: &Expr,
        op: BinOp,
        right: &Expr,
        full_expr: &Expr,
    ) -> Result<Value, CodegenError> {
        if matches!(op, BinOp::And | BinOp::Or) {
            return self.compile_short_circuit(builder, state, left, op, right);
        }

        if matches!(op, BinOp::In) {
            let lhs = self.compile_expr(builder, state, left)?;
            let rhs = self.compile_expr(builder, state, right)?;
            let rhs_type = self.node_type(right.id).clone();
            let found = self.compile_membership(builder, lhs, rhs, &rhs_type)?;
            // The test reads both sides and keeps neither.
            self.free_consumed_str(builder, state, left, lhs)?;
            self.free_consumed_str(builder, state, right, rhs)?;
            self.free_consumed_list(builder, state, right, rhs)?;
            return Ok(found);
        }

        let left_type = self.node_type(left.id).clone();
        let right_type = self.node_type(right.id).clone();
        // A tensor read from a dict is lent to `+ - * / @` rather than copied,
        // where the other side cannot be a str (see `compile_operand`).
        let beside = |other: &Type| {
            is_arithmetic(op) && (other.is_tensor() || is_number(other) || other.is_indeterminate())
        };
        let mut lhs = if beside(&right_type) {
            self.compile_operand(builder, state, left, &[right])?
        } else {
            self.compile_nested_expr(builder, state, left)?
        };
        let mut rhs = if beside(&left_type) {
            self.compile_operand(builder, state, right, &[])?
        } else {
            self.compile_nested_expr(builder, state, right)?
        };

        // String concatenation with +
        if matches!(op, BinOp::Add)
            && (matches!(left_type, Type::Str) || matches!(right_type, Type::Str))
        {
            // Convert non-string operand to string if needed
            let (lhs_val, rhs_val) = (lhs, rhs);
            if !matches!(left_type, Type::Str) {
                lhs = self.value_to_string(builder, lhs, &left_type)?;
            }
            if !matches!(right_type, Type::Str) {
                rhs = self.value_to_string(builder, rhs, &right_type)?;
            }
            let joined = self.compile_call_by_name(builder, "nsl_str_concat", &[lhs, rhs])?;
            // An operand only this expression holds (a number's text, an
            // inner `a + b`) is freed once copied; `"x" + str(i) + "y"` used
            // to strand both inner strings on every evaluation.
            let lhs_fresh = lhs != lhs_val || self.string_expr_is_fresh(state, left);
            let rhs_fresh = rhs != rhs_val || self.string_expr_is_fresh(state, right);
            self.free_string_if(builder, lhs, lhs_fresh)?;
            self.free_string_if(builder, rhs, rhs_fresh)?;
            return Ok(joined);
        }

        // String repeat with *
        if matches!(op, BinOp::Mul)
            && (matches!(left_type, Type::Str) || matches!(right_type, Type::Str))
        {
            let (str_val, int_val) = if matches!(left_type, Type::Str) {
                (lhs, rhs)
            } else {
                (rhs, lhs)
            };
            let fid = self.registry.runtime_fns["nsl_str_repeat"].0;
            let fref = self.module.declare_func_in_func(fid, builder.func);
            let call = builder.ins().call(fref, &[str_val, int_val]);
            let repeated = builder.inst_results(call)[0];
            let repeated_of = if matches!(left_type, Type::Str) { left } else { right };
            self.free_consumed_str(builder, state, repeated_of, str_val)?;
            return Ok(repeated);
        }

        // `t == none` / `t != none` asks whether there is a tensor at all, as
        // for a field declared `= none`. A condition on the tensor itself
        // reads its one element, so it cannot ask that of a larger one.
        if matches!(op, BinOp::Eq | BinOp::NotEq)
            && ((matches!(right.kind, ExprKind::NoneLiteral) && left_type.is_tensor())
                || (matches!(left.kind, ExprKind::NoneLiteral) && right_type.is_tensor()))
        {
            let cc = if matches!(op, BinOp::Eq) { IntCC::Equal } else { IntCC::NotEqual };
            return Ok(builder.ins().icmp(cc, lhs, rhs));
        }

        // Tensor operations
        // Unknown (indeterminate) types are treated as tensors when:
        //  - The op is MatMul (@ is tensor-only)
        //  - The other operand is a tensor
        //  - Both operands are indeterminate (likely from .to(device) or other runtime returns)
        // Exception: inside datatype method bodies, indeterminate types are always scalars
        //   (the semantic checker does not descend into method bodies).
        // B.2.1 Task 5.5: the LoRA AST rewrite emits synthesized nodes
        // (e.g. `tensor * f64_literal`) whose NodeIds aren't in the
        // type-map, so both sides read as Unknown. Without this carve-out,
        // `both_indeterminate` promotes the f64 literal to "tensor",
        // which routes the op through `nsl_tensor_mul` (expects two
        // tensor pointers) and fails verification with an f64 arg mismatch.
        let left_is_float_literal = matches!(
            &left.kind,
            nsl_ast::expr::ExprKind::FloatLiteral(_) | nsl_ast::expr::ExprKind::IntLiteral(_)
        );
        let right_is_float_literal = matches!(
            &right.kind,
            nsl_ast::expr::ExprKind::FloatLiteral(_) | nsl_ast::expr::ExprKind::IntLiteral(_)
        );
        // A float in hand is a number, whatever the checker could say of it: a
        // tensor is an address. `.item()` of a parameter with no type is one.
        let left_is_float_value = builder.func.dfg.value_type(lhs).is_float();
        let right_is_float_value = builder.func.dfg.value_type(rhs).is_float();
        let both_indeterminate = left_type.is_indeterminate()
            && right_type.is_indeterminate()
            && !state.flags.in_dtype_method
            && !left_is_float_literal
            && !right_is_float_literal;
        let left_is_tensor = (left_type.is_tensor() && !left_is_float_literal)
            || (left_type.is_indeterminate()
                && !state.flags.in_dtype_method
                && !left_is_float_literal
                && !left_is_float_value
                && (matches!(op, BinOp::MatMul)
                    || right_type.is_tensor()
                    || both_indeterminate
                    || right_is_float_literal));
        let right_is_tensor = (right_type.is_tensor() && !right_is_float_literal)
            || (right_type.is_indeterminate()
                && !state.flags.in_dtype_method
                && !right_is_float_literal
                && !right_is_float_value
                && (matches!(op, BinOp::MatMul)
                    || left_type.is_tensor()
                    || both_indeterminate
                    || left_is_float_literal));
        self.check_tensor_operands(
            op,
            left,
            right,
            left_is_tensor,
            right_is_tensor,
            left_is_float_value,
            right_is_float_value,
        )?;
        if left_is_tensor || right_is_tensor {
            let flags = self.compute_fbip_flags(builder, state, lhs, rhs);
            return self.compile_tensor_binary_op(
                builder,
                state,
                lhs,
                rhs,
                flags,
                op,
                left_is_tensor,
                right_is_tensor,
            );
        }

        // `/` on two integers is true division, which the checker types as a
        // float. Only an expression it could not type (a datatype method's
        // body) keeps integer division.
        let exact_int_div = !is_float_type(self.node_type(full_expr.id));
        let result = self.compile_scalar_binop(builder, state, op, lhs, rhs, &left_type, exact_int_div)?;
        if op.is_comparison() {
            // A comparison of two strs reads them and keeps neither.
            self.free_consumed_str(builder, state, left, lhs)?;
            self.free_consumed_str(builder, state, right, rhs)?;
        }
        Ok(result)
    }

    pub(crate) fn compile_short_circuit(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        left: &Expr,
        op: BinOp,
        right: &Expr,
    ) -> Result<Value, CodegenError> {
        let lhs = self.compile_condition(builder, state, left)?;

        let rhs_block = builder.create_block();
        let merge_block = builder.create_block();
        builder.append_block_param(merge_block, cl_types::I8);

        match op {
            BinOp::And => builder.ins().brif(lhs, rhs_block, &[], merge_block, &[BlockArg::Value(lhs)]),
            BinOp::Or => builder.ins().brif(lhs, merge_block, &[BlockArg::Value(lhs)], rhs_block, &[]),
            _ => unreachable!(),
        };

        builder.switch_to_block(rhs_block);
        builder.seal_block(rhs_block);
        state.current_block = Some(rhs_block);
        let rhs = self.compile_condition(builder, state, right)?;
        builder.ins().jump(merge_block, &[BlockArg::Value(rhs)]);

        builder.switch_to_block(merge_block);
        builder.seal_block(merge_block);
        state.current_block = Some(merge_block);
        Ok(builder.block_params(merge_block)[0])
    }

    /// Emit a runtime check that the integer divisor of `op` is non-zero: a
    /// zero one is reported, instead of the SIGFPE `sdiv` raises.
    pub(crate) fn compile_divmod_guard(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        divisor: Value,
        op: BinOp,
    ) -> Result<(), CodegenError> {
        if constant_int(builder, divisor).is_some_and(|c| c != 0) {
            return Ok(());
        }
        let ok_block = builder.create_block();
        let error_block = builder.create_block();
        builder.set_cold_block(error_block);

        let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, divisor, 0);
        builder.ins().brif(is_zero, error_block, &[], ok_block, &[]);

        builder.switch_to_block(error_block);
        builder.seal_block(error_block);
        // The tensor operators' codes, which name the operator in the report.
        let code = match op {
            BinOp::FloorDiv => 1,
            BinOp::Mod => 2,
            _ => 3,
        };
        let code = builder.ins().iconst(cl_types::I64, code);
        self.compile_call_by_name(builder, "nsl_integer_zero_division", &[code])?;
        builder.ins().trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));

        builder.switch_to_block(ok_block);
        builder.seal_block(ok_block);
        state.current_block = Some(ok_block);
        Ok(())
    }
}
