//! Scalars: arithmetic, conversion, and the container slots that hold them.
//!
//! Every store of a scalar (a variable, a field, an argument, a return, a
//! list element) goes through [`Compiler::coerce`] or [`Compiler::to_slot`],
//! and every arithmetic operator (`a + b` and `a += b` alike) through
//! [`Compiler::compile_scalar_binop`], so one set of rules decides what a
//! value becomes.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{BlockArg, InstBuilder, InstructionData, MemFlagsData, Opcode, Value, ValueDef};
use cranelift_frontend::FunctionBuilder;

use nsl_ast::arena::ExprId;
use nsl_ast::expr::Arg;
use nsl_ast::operator::BinOp;
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::types::{is_float_type, is_int_type, nsl_type_to_cl};

type ClType = cranelift_codegen::ir::Type;

/// The value of an integer that is a constant in the code being emitted.
pub(crate) fn constant_int(builder: &FunctionBuilder, value: Value) -> Option<i64> {
    let ValueDef::Result(inst, _) = builder.func.dfg.value_def(value) else {
        return None;
    };
    match builder.func.dfg.insts[inst] {
        InstructionData::UnaryImm { opcode: Opcode::Iconst, imm } => Some(imm.bits()),
        _ => None,
    }
}

impl Compiler<'_> {
    /// `val` as a `to`: the implicit conversions of the language (int to
    /// float, and between widths of one family). A value that needs none, or
    /// that has none (a float where an integer is stored, which the checker
    /// refuses), comes back unchanged.
    pub(crate) fn coerce(&self, builder: &mut FunctionBuilder, val: Value, to: ClType) -> Value {
        let from = builder.func.dfg.value_type(val);
        match (from.is_float(), to.is_float()) {
            _ if from == to => val,
            (false, true) => {
                // A bool is 0 or 1 in one byte; every other integer is signed.
                let wide = if from.bits() < 32 { builder.ins().sextend(cl_types::I64, val) } else { val };
                builder.ins().fcvt_from_sint(to, wide)
            }
            (true, true) if from.bits() < to.bits() => builder.ins().fpromote(to, val),
            (true, true) => builder.ins().fdemote(to, val),
            (false, false) if from.bits() < to.bits() => builder.ins().sextend(to, val),
            (false, false) => builder.ins().ireduce(to, val),
            (true, false) => val,
        }
    }

    /// Bring two operands to one type: float if either is, else the wider.
    fn unify(&self, builder: &mut FunctionBuilder, a: Value, b: Value) -> (Value, Value, bool) {
        let (ta, tb) = (builder.func.dfg.value_type(a), builder.func.dfg.value_type(b));
        let is_float = ta.is_float() || tb.is_float();
        let to = match (ta.is_float(), tb.is_float()) {
            (true, false) if ta.bits() < 64 => cl_types::F64,
            (false, true) if tb.bits() < 64 => cl_types::F64,
            (true, false) => ta,
            (false, true) => tb,
            _ if ta.bits() >= tb.bits() => ta,
            _ => tb,
        };
        (self.coerce(builder, a, to), self.coerce(builder, b, to), is_float)
    }

    /// `lhs op rhs` on two values that are not tensors. `ty` is the type both
    /// operands share when that type is not a number (a string, a list, a
    /// tuple, a dict).
    ///
    /// `/` is true division: two integers give a float. Only where no type is
    /// known (`exact_int_div`, inside datatype methods) does it stay integer
    /// division. `//` and `%` round toward negative infinity, as in Python.
    pub(crate) fn compile_scalar_binop(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        op: BinOp,
        lhs: Value,
        rhs: Value,
        ty: &Type,
        exact_int_div: bool,
    ) -> Result<Value, CodegenError> {
        if op.is_comparison() {
            return self.compile_comparison(builder, op, lhs, rhs, ty);
        }
        let (mut lhs, mut rhs, mut is_float) = self.unify(builder, lhs, rhs);
        if !is_float && matches!(op, BinOp::Div | BinOp::FloorDiv | BinOp::Mod) {
            // A zero divisor stops the program instead of raising SIGFPE.
            self.compile_divmod_guard(builder, state, rhs, op)?;
            if matches!(op, BinOp::Div) && !exact_int_div {
                lhs = self.coerce(builder, lhs, cl_types::F64);
                rhs = self.coerce(builder, rhs, cl_types::F64);
                is_float = true;
            }
        }
        Ok(match op {
            BinOp::Add if is_float => builder.ins().fadd(lhs, rhs),
            BinOp::Sub if is_float => builder.ins().fsub(lhs, rhs),
            BinOp::Mul if is_float => builder.ins().fmul(lhs, rhs),
            BinOp::Div if is_float => builder.ins().fdiv(lhs, rhs),
            BinOp::Add => builder.ins().iadd(lhs, rhs),
            BinOp::Sub => builder.ins().isub(lhs, rhs),
            BinOp::Mul => builder.ins().imul(lhs, rhs),
            BinOp::FloorDiv | BinOp::Mod if is_float => {
                // The tensor kernels' rule, which is Python's: `floor(a / b)`
                // is wrong when the quotient rounds (`1.0 // 0.1` is 9).
                let ty = builder.func.dfg.value_type(lhs);
                let (l, r) = (self.coerce(builder, lhs, cl_types::F64), self.coerce(builder, rhs, cl_types::F64));
                let name = if matches!(op, BinOp::FloorDiv) { "nsl_float_floordiv" } else { "nsl_float_mod" };
                let out = self.compile_call_by_name(builder, name, &[l, r])?;
                self.coerce(builder, out, ty)
            }
            BinOp::Div | BinOp::FloorDiv | BinOp::Mod => self.compile_int_division(builder, op, lhs, rhs),
            BinOp::Pow if is_float => {
                let ty = builder.func.dfg.value_type(lhs);
                let (l, r) = (self.coerce(builder, lhs, cl_types::F64), self.coerce(builder, rhs, cl_types::F64));
                let pow = self.compile_call_by_name(builder, "nsl_pow_float", &[l, r])?;
                self.coerce(builder, pow, ty)
            }
            BinOp::Pow => {
                let ty = builder.func.dfg.value_type(lhs);
                let (l, r) = (self.coerce(builder, lhs, cl_types::I64), self.coerce(builder, rhs, cl_types::I64));
                let pow = self.compile_call_by_name(builder, "nsl_pow_int", &[l, r])?;
                self.coerce(builder, pow, ty)
            }
            BinOp::BitAnd if !is_float => builder.ins().band(lhs, rhs),
            BinOp::BitOr if !is_float => builder.ins().bor(lhs, rhs),
            _ => return Err(CodegenError::new(format!("unsupported binary op: {op:?}"))),
        })
    }

    /// `/` (the exact kind), `//` or `%` on two integers, the divisor known
    /// not to be zero. `//` and `%` round toward negative infinity.
    fn compile_int_division(&mut self, builder: &mut FunctionBuilder, op: BinOp, lhs: Value, rhs: Value) -> Value {
        // `sdiv` faults on `INT_MIN / -1`, so there the divisor is 1 and the
        // quotient is negated, which wraps to `INT_MIN` as NumPy and PyTorch
        // do. A constant divisor other than -1 needs none of this.
        let minus_one = match constant_int(builder, rhs) {
            Some(c) if c != -1 => None,
            _ => Some(builder.ins().icmp_imm_s(IntCC::Equal, rhs, -1)),
        };
        let divisor = match minus_one {
            Some(minus_one) => {
                let ty = builder.func.dfg.value_type(rhs);
                let one = builder.ins().iconst(ty, 1);
                builder.ins().select(minus_one, one, rhs)
            }
            None => rhs,
        };
        let mut quotient = builder.ins().sdiv(lhs, divisor);
        if !matches!(op, BinOp::Div) {
            // The machine truncates toward zero: adjust when the remainder is
            // nonzero and the operands' signs differ. (Dividing by the 1 that
            // stands for -1 leaves no remainder, so neither is adjusted.)
            let whole = builder.ins().imul(quotient, divisor);
            let rem = builder.ins().isub(lhs, whole);
            let inexact = builder.ins().icmp_imm_s(IntCC::NotEqual, rem, 0);
            let signs = builder.ins().bxor(lhs, divisor);
            let differ = builder.ins().icmp_imm_s(IntCC::SignedLessThan, signs, 0);
            let adjust = builder.ins().band(inexact, differ);
            if matches!(op, BinOp::Mod) {
                let shifted = builder.ins().iadd(rem, divisor);
                return builder.ins().select(adjust, shifted, rem);
            }
            let lower = builder.ins().iadd_imm_s(quotient, -1);
            quotient = builder.ins().select(adjust, lower, quotient);
        }
        match minus_one {
            Some(minus_one) => {
                let negated = builder.ins().ineg(lhs);
                builder.ins().select(minus_one, negated, quotient)
            }
            None => quotient,
        }
    }

    /// `lhs op rhs` for the six comparisons, by value: strings and containers
    /// compare their contents, never their addresses.
    fn compile_comparison(
        &mut self,
        builder: &mut FunctionBuilder,
        op: BinOp,
        lhs: Value,
        rhs: Value,
        ty: &Type,
    ) -> Result<Value, CodegenError> {
        let int_cc = match op {
            BinOp::Eq => IntCC::Equal,
            BinOp::NotEq => IntCC::NotEqual,
            BinOp::Lt => IntCC::SignedLessThan,
            BinOp::Gt => IntCC::SignedGreaterThan,
            BinOp::LtEq => IntCC::SignedLessThanOrEqual,
            _ => IntCC::SignedGreaterThanOrEqual,
        };
        match ty {
            Type::Str if matches!(op, BinOp::Eq | BinOp::NotEq) => {
                let eq = self.compile_call_by_name(builder, "nsl_str_eq", &[lhs, rhs])?;
                let want = if matches!(op, BinOp::Eq) { IntCC::NotEqual } else { IntCC::Equal };
                return Ok(builder.ins().icmp_imm_s(want, eq, 0));
            }
            Type::Str => {
                let order = self.compile_call_by_name(builder, "nsl_str_cmp", &[lhs, rhs])?;
                return Ok(builder.ins().icmp_imm_s(int_cc, order, 0));
            }
            Type::List(_) | Type::Tuple(_) | Type::Dict(..) => {
                let desc = self.compile_type_descriptor(builder, ty)?;
                let eq = self.compile_call_by_name(builder, "nsl_value_eq", &[lhs, rhs, desc])?;
                let want = if matches!(op, BinOp::Eq) { IntCC::NotEqual } else { IntCC::Equal };
                return Ok(builder.ins().icmp_imm_s(want, eq, 0));
            }
            _ => {}
        }
        let (lhs, rhs, is_float) = self.unify(builder, lhs, rhs);
        if !is_float {
            return Ok(builder.ins().icmp(int_cc, lhs, rhs));
        }
        let cc = match op {
            BinOp::Eq => FloatCC::Equal,
            BinOp::NotEq => FloatCC::NotEqual,
            BinOp::Lt => FloatCC::LessThan,
            BinOp::Gt => FloatCC::GreaterThan,
            BinOp::LtEq => FloatCC::LessThanOrEqual,
            _ => FloatCC::GreaterThanOrEqual,
        };
        Ok(builder.ins().fcmp(cc, lhs, rhs))
    }

    /// The math builtins on numbers, and `len`, `sum`, `mean`, `min` and
    /// `max` on lists and strings. None when an argument is a tensor (or its
    /// type is not known), which the tensor builtins of these names take.
    pub(crate) fn compile_scalar_builtin(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        name: &str,
        call: ExprId,
        args: &[Arg],
    ) -> Result<Option<Value>, CodegenError> {
        let number = |t: &Type| is_float_type(t) || is_int_type(t) || matches!(t, Type::Bool);
        let types: Vec<Type> = args
            .iter()
            .map(|a| self.node_type(self.arena.expr_id(a.value)).strip_borrow().clone())
            .collect();
        let to = nsl_type_to_cl(self.node_type(self.arena.expr_id(call)));
        Ok(Some(match (name, args) {
            ("len", [arg]) => {
                let value = self.compile_loader_handle(builder, state, arg.value)?;
                // A loader's length is its batches per epoch. Its static type
                // is a list, which it is not.
                if self.expr_is_dataloader_handle(state, arg.value) {
                    let batches =
                        self.compile_call_by_name(builder, "nsl_dataloader_total_batches", &[value])?;
                    return Ok(Some(batches));
                }
                match &types[0] {
                    Type::FixedModelArray { size, .. } | Type::FixedTensorArray { size, .. } => {
                        builder.ins().iconst(cl_types::I64, *size)
                    }
                    Type::Str => {
                        let length = self.compile_call_by_name(builder, "nsl_str_len", &[value])?;
                        self.free_consumed_str(builder, state, arg.value, value)?;
                        length
                    }
                    Type::Dict(..) => self.compile_call_by_name(builder, "nsl_dict_len", &[value])?,
                    _ => {
                        let length = self.compile_call_by_name(builder, "nsl_list_len", &[value])?;
                        self.free_consumed_list(builder, state, arg.value, value)?;
                        length
                    }
                }
            }
            ("abs", [arg]) if number(&types[0]) => {
                let value = self.compile_nested_expr(builder, state, arg.value)?;
                let value = self.coerce(builder, value, to);
                if to.is_float() { builder.ins().fabs(value) } else { builder.ins().iabs(value) }
            }
            ("neg", [arg]) if number(&types[0]) => {
                let value = self.compile_nested_expr(builder, state, arg.value)?;
                let value = self.coerce(builder, value, to);
                if to.is_float() { builder.ins().fneg(value) } else { builder.ins().ineg(value) }
            }
            // `min(max(x, lo), hi)`, as `torch.clamp`: `hi` wins when the
            // bounds are the wrong way round, and NaN stays NaN.
            ("clamp", [x, lo, hi]) if number(&types[0]) => {
                let x = self.compile_nested_expr(builder, state, x.value)?;
                let lo = self.compile_nested_expr(builder, state, lo.value)?;
                let hi = self.compile_nested_expr(builder, state, hi.value)?;
                let raised = self.compile_extremum(builder, "max", x, lo, &types[0])?;
                let best = self.compile_extremum(builder, "min", raised, hi, &types[0])?;
                self.coerce(builder, best, to)
            }
            ("sqrt" | "floor" | "ceil" | "round" | "log" | "exp" | "sin" | "cos", [arg])
                if number(&types[0]) =>
            {
                let value = self.compile_nested_expr(builder, state, arg.value)?;
                let value = self.coerce(builder, value, cl_types::F64);
                match name {
                    "sqrt" => builder.ins().sqrt(value),
                    "floor" => builder.ins().floor(value),
                    "ceil" => builder.ins().ceil(value),
                    // Halves to even, as Python's `round`.
                    "round" => builder.ins().nearest(value),
                    _ => self.compile_call_by_name(builder, &format!("nsl_{name}"), &[value])?,
                }
            }
            // Python's `round(x, n)`, which keeps an int an int.
            ("round", [x, n]) if number(&types[0]) && number(&types[1]) => {
                let value = self.compile_nested_expr(builder, state, x.value)?;
                let digits = self.compile_nested_expr(builder, state, n.value)?;
                let digits = self.coerce(builder, digits, cl_types::I64);
                let (ty, runtime) = if is_float_type(&types[0]) {
                    (cl_types::F64, "nsl_float_round_digits")
                } else {
                    (cl_types::I64, "nsl_int_round_digits")
                };
                let value = self.coerce(builder, value, ty);
                self.compile_call_by_name(builder, runtime, &[value, digits])?
            }
            ("min" | "max", [first, second, rest @ ..]) => {
                let mut best = self.compile_nested_expr(builder, state, first.value)?;
                for arg in std::iter::once(second).chain(rest) {
                    let value = self.compile_nested_expr(builder, state, arg.value)?;
                    best = self.compile_extremum(builder, name, best, value, &types[0])?;
                }
                if number(self.node_type(self.arena.expr_id(call))) { self.coerce(builder, best, to) } else { best }
            }
            ("min" | "max", [list]) if matches!(types[0], Type::List(_)) => {
                let it = self.begin_iteration(builder, state, list.value)?;
                let nonempty = self.iteration_has_next(builder, &it);
                let message = self.compile_string_literal(builder, &format!("{name}() of an empty list"))?;
                self.compile_call_by_name(builder, "nsl_assert", &[nonempty, message])?;
                let first = self.iteration_element(builder, &it)?;
                let best = builder.declare_var(builder.func.dfg.value_type(first));
                builder.def_var(best, first);
                let Type::List(elem) = &types[0] else { unreachable!() };
                self.for_each(builder, state, &it, |this, builder, _, element, _| {
                    let so_far = builder.use_var(best);
                    let next = this.compile_extremum(builder, name, so_far, element, elem)?;
                    builder.def_var(best, next);
                    Ok(())
                })?;
                self.release_made_list(builder, state, &it)?;
                let best = builder.use_var(best);
                if number(elem) { self.coerce(builder, best, to) } else { best }
            }
            ("sum" | "mean", [list]) if matches!(&types[0], Type::List(e) if number(e)) => {
                let it = self.begin_iteration(builder, state, list.value)?;
                let total = builder.declare_var(to);
                let count = builder.declare_var(cl_types::I64);
                let none = builder.ins().iconst(cl_types::I64, 0);
                builder.def_var(count, none);
                let zero = self.coerce(builder, none, to);
                builder.def_var(total, zero);
                self.for_each(builder, state, &it, |this, builder, _, element, _| {
                    let element = this.coerce(builder, element, to);
                    let so_far = builder.use_var(total);
                    let next = if to.is_float() {
                        builder.ins().fadd(so_far, element)
                    } else {
                        builder.ins().iadd(so_far, element)
                    };
                    builder.def_var(total, next);
                    let seen = builder.use_var(count);
                    let seen = builder.ins().iadd_imm_s(seen, 1);
                    builder.def_var(count, seen);
                    Ok(())
                })?;
                self.release_made_list(builder, state, &it)?;
                let total = builder.use_var(total);
                if name == "sum" {
                    return Ok(Some(total));
                }
                let count = builder.use_var(count);
                let nonempty = builder.ins().icmp_imm_s(IntCC::NotEqual, count, 0);
                let message = self.compile_string_literal(builder, "mean() of an empty list")?;
                self.compile_call_by_name(builder, "nsl_assert", &[nonempty, message])?;
                let count = self.coerce(builder, count, to);
                builder.ins().fdiv(total, count)
            }
            _ => return Ok(None),
        }))
    }

    /// The lesser (`min`) or greater of two values; NaN if either is NaN.
    fn compile_extremum(
        &mut self,
        builder: &mut FunctionBuilder,
        name: &str,
        a: Value,
        b: Value,
        ty: &Type,
    ) -> Result<Value, CodegenError> {
        let (a, b, is_float) = self.unify(builder, a, b);
        if is_float {
            return Ok(if name == "min" { builder.ins().fmin(a, b) } else { builder.ins().fmax(a, b) });
        }
        let op = if name == "min" { BinOp::Lt } else { BinOp::Gt };
        let second_wins = self.compile_comparison(builder, op, b, a, ty)?;
        Ok(builder.ins().select(second_wins, b, a))
    }

    /// Compile a condition: anything an `if`, `while`, `and`, `or`, `not`,
    /// `assert`, ternary, match guard or comprehension filter tests.
    pub(crate) fn compile_condition(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        condition: ExprId,
    ) -> Result<Value, CodegenError> {
        let base = state.cleanup.tensor_temporaries.len();
        let held = state.holds.mark();
        let val = self.compile_nested_expr(builder, state, condition)?;
        let holds = if self.is_tensor_value(builder, state, condition, val) {
            self.tensor_truth(builder, state, val)?
        } else {
            let ty = self.node_type(self.arena.expr_id(condition)).clone();
            self.truth(builder, state, val, &ty)?
        };
        // The tensors the test made are done with once it is decided. They
        // are freed here, in the block that made them: a loop header tests
        // every iteration, and `and`/`or` evaluate their right side on one
        // path only, where a free at the end of the statement cannot reach.
        self.free_condition_temporaries(builder, state, base, holds);
        self.release_holds(builder, state, held)?;
        Ok(holds)
    }

    /// Whether `val`, compiled from `expr`, is a tensor: by the checker's
    /// type, or by what was emitted where the checker could not tell.
    pub(crate) fn is_tensor_value(
        &self,
        builder: &FunctionBuilder,
        state: &FuncState,
        expr: ExprId,
        val: Value,
    ) -> bool {
        let ty = self.node_type(self.arena.expr_id(expr));
        ty.is_tensor()
            || (ty.is_indeterminate()
                && self.expr_result_is_owned_tensor(builder, state, expr, val))
    }

    /// The number a tensor of one element holds, as an f64. Any other size
    /// aborts at run time, as `.item()` does.
    pub(crate) fn tensor_number(
        &mut self,
        builder: &mut FunctionBuilder,
        tensor: Value,
    ) -> Result<Value, CodegenError> {
        self.compile_call_by_name(builder, "nsl_tensor_item", &[tensor])
    }

    /// A tensor of one element is as true as that element. `none`, which a
    /// field declared `= none` holds as a null handle, is false: `if
    /// self.cache:` is how a program asks whether there is a tensor yet.
    pub(crate) fn tensor_truth(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        tensor: Value,
    ) -> Result<Value, CodegenError> {
        let some_block = builder.create_block();
        let merge_block = builder.create_block();
        builder.append_block_param(merge_block, cl_types::I8);
        let no = builder.ins().iconst(cl_types::I8, 0);
        builder.ins().brif(tensor, some_block, &[], merge_block, &[BlockArg::Value(no)]);

        builder.switch_to_block(some_block);
        builder.seal_block(some_block);
        state.current_block = Some(some_block);
        let number = self.tensor_number(builder, tensor)?;
        let zero = builder.ins().f64const(0.0);
        let holds = builder.ins().fcmp(FloatCC::NotEqual, number, zero);
        builder.ins().jump(merge_block, &[BlockArg::Value(holds)]);

        builder.switch_to_block(merge_block);
        builder.seal_block(merge_block);
        state.current_block = Some(merge_block);
        Ok(builder.block_params(merge_block)[0])
    }

    /// Whether a value counts as true: a nonzero number, a string or
    /// container that is not empty, a one-element tensor whose element is
    /// nonzero (never a tensor's address).
    pub(crate) fn truth(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        val: Value,
        ty: &Type,
    ) -> Result<Value, CodegenError> {
        if ty.is_tensor() {
            return self.tensor_truth(builder, state, val);
        }
        let val = match ty.strip_borrow() {
            Type::Str => builder.ins().load(cl_types::I8, MemFlagsData::trusted(), val, 0),
            Type::List(_) | Type::Tuple(_) => self.compile_call_by_name(builder, "nsl_list_len", &[val])?,
            Type::Dict(..) => self.compile_call_by_name(builder, "nsl_dict_len", &[val])?,
            _ => val,
        };
        let cl_ty = builder.func.dfg.value_type(val);
        Ok(if cl_ty == cl_types::F64 {
            let zero = builder.ins().f64const(0.0);
            builder.ins().fcmp(FloatCC::NotEqual, val, zero)
        } else if cl_ty == cl_types::F32 {
            let zero = builder.ins().f32const(0.0);
            builder.ins().fcmp(FloatCC::NotEqual, val, zero)
        } else if matches!(ty, Type::Bool) {
            val
        } else {
            builder.ins().icmp_imm_s(IntCC::NotEqual, val, 0)
        })
    }

    /// `needle in haystack`.
    pub(crate) fn compile_membership(
        &mut self,
        builder: &mut FunctionBuilder,
        needle: Value,
        haystack: Value,
        haystack_ty: &Type,
    ) -> Result<Value, CodegenError> {
        let elem = match haystack_ty {
            Type::Str => {
                return self.compile_call_by_name(builder, "nsl_str_contains", &[haystack, needle]);
            }
            Type::Dict(..) => {
                return self.compile_call_by_name(builder, "nsl_dict_contains", &[haystack, needle]);
            }
            Type::List(elem) => elem.as_ref().clone(),
            Type::Tuple(elems) => elems.first().cloned().unwrap_or(Type::Unknown),
            _ => Type::Unknown,
        };
        let slot = self.element_slot(builder, needle, &elem);
        let desc = self.compile_type_descriptor(builder, &elem)?;
        self.compile_call_by_name(builder, "nsl_list_contains", &[haystack, slot, desc])
    }

    // ── Container slots ──────────────────────────────────────────────

    /// A scalar as the 64-bit slot a list, tuple or dict stores: a float by
    /// its bits, an integer or bool widened, a pointer as it is.
    pub(crate) fn to_slot(&self, builder: &mut FunctionBuilder, val: Value) -> Value {
        let ty = builder.func.dfg.value_type(val);
        if ty.is_float() {
            let wide = self.coerce(builder, val, cl_types::F64);
            builder.ins().bitcast(cl_types::I64, MemFlagsData::new(), wide)
        } else {
            self.coerce(builder, val, cl_types::I64)
        }
    }

    /// `val` as the slot of an element of type `elem`: `xs[0] = 1` on a list
    /// of floats stores 1.0.
    pub(crate) fn element_slot(&self, builder: &mut FunctionBuilder, val: Value, elem: &Type) -> Value {
        let val = if elem.is_indeterminate() {
            val
        } else {
            self.coerce(builder, val, nsl_type_to_cl(elem))
        };
        self.to_slot(builder, val)
    }

    /// A slot read back as an element of type `ty`.
    pub(crate) fn read_slot(&self, builder: &mut FunctionBuilder, slot: Value, ty: &Type) -> Value {
        if ty.is_indeterminate() {
            return slot;
        }
        let to = nsl_type_to_cl(ty);
        if to.is_float() {
            let wide = builder.ins().bitcast(cl_types::F64, MemFlagsData::new(), slot);
            self.coerce(builder, wide, to)
        } else {
            self.coerce(builder, slot, to)
        }
    }

    /// The runtime descriptor of `ty` (grammar in `nsl_runtime::value`).
    pub(crate) fn compile_type_descriptor(
        &mut self,
        builder: &mut FunctionBuilder,
        ty: &Type,
    ) -> Result<Value, CodegenError> {
        fn describe(ty: &Type, out: &mut String) {
            match ty {
                Type::List(elem) => {
                    out.push('[');
                    describe(elem, out);
                }
                Type::Tuple(elems) => {
                    out.push('(');
                    elems.iter().for_each(|e| describe(e, out));
                    out.push(')');
                }
                Type::Dict(_, value) => {
                    out.push('{');
                    describe(value, out);
                }
                Type::Borrow(inner) => describe(inner, out),
                Type::Bool => out.push('b'),
                Type::Str => out.push('s'),
                t if is_float_type(t) => out.push('f'),
                t if t.is_tensor() => out.push('t'),
                Type::Enum { .. } => out.push('i'),
                t if crate::types::is_int_type(t) => out.push('i'),
                _ => out.push('?'),
            }
        }
        let mut desc = String::new();
        describe(ty, &mut desc);
        self.intern_string(&desc)?;
        self.compile_string_literal(builder, &desc)
    }
}
