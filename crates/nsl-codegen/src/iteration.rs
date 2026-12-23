//! What a `for` loop or a list comprehension steps over.
//!
//! `a..b`, `a..=b` and `range(...)` count in a register: no list is built,
//! so a loop over a billion integers allocates nothing. Everything else is a
//! runtime list walked by index (a string becomes the list of its
//! characters, a dict the list of its keys), whose slots are read back as
//! the element's type.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{Block, InstBuilder, Value};
use cranelift_frontend::{FunctionBuilder, Variable};

use nsl_ast::expr::{Arg, Expr, ExprKind};
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;

pub(crate) struct Iteration {
    cursor: Variable,
    stop: Value,
    step: Step,
    /// The list being indexed; `None` when the cursor is the element itself.
    list: Option<Value>,
    elem: Type,
}

#[derive(Clone, Copy)]
enum Step {
    Constant(i64),
    /// A step only known at run time, so its direction is too.
    Dynamic(Value),
}

impl Compiler<'_> {
    fn compile_int(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: &Expr,
    ) -> Result<Value, CodegenError> {
        let val = self.compile_nested_expr(builder, state, expr)?;
        Ok(self.coerce(builder, val, cl_types::I64))
    }

    /// Evaluate the bounds of an integer range, once.
    fn compile_range_bounds(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        iterable: &Expr,
    ) -> Result<Option<(Value, Value, Step)>, CodegenError> {
        match &iterable.kind {
            ExprKind::Paren(inner) => self.compile_range_bounds(builder, state, inner),
            ExprKind::Range { start, end, inclusive } => {
                let start = match start {
                    Some(e) => self.compile_int(builder, state, e)?,
                    None => builder.ins().iconst(cl_types::I64, 0),
                };
                let end = end
                    .as_ref()
                    .ok_or_else(|| CodegenError::new("open-ended range not supported"))?;
                let mut stop = self.compile_int(builder, state, end)?;
                if *inclusive {
                    stop = builder.ins().iadd_imm_s(stop, 1);
                }
                Ok(Some((start, stop, Step::Constant(1))))
            }
            ExprKind::Call { callee, args } if self.is_builtin_range(callee) => {
                let literal = |arg: &Arg| match &arg.value.kind {
                    ExprKind::IntLiteral(n) => Some(*n),
                    ExprKind::UnaryOp { op: nsl_ast::operator::UnaryOp::Neg, operand } => {
                        match operand.kind {
                            ExprKind::IntLiteral(n) => Some(-n),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let (start, stop, step) = match args.as_slice() {
                    [stop] => (None, stop, None),
                    [start, stop] => (Some(start), stop, None),
                    [start, stop, step] => (Some(start), stop, Some(step)),
                    _ => return Err(CodegenError::new("range() takes 1-3 arguments")),
                };
                let start = match start {
                    Some(arg) => self.compile_int(builder, state, &arg.value)?,
                    None => builder.ins().iconst(cl_types::I64, 0),
                };
                let stop = self.compile_int(builder, state, &stop.value)?;
                let step = match step {
                    None => Step::Constant(1),
                    Some(arg) => match literal(arg) {
                        Some(n) if n != 0 => Step::Constant(n),
                        _ => {
                            let step = self.compile_int(builder, state, &arg.value)?;
                            let valid = builder.ins().icmp_imm_s(IntCC::NotEqual, step, 0);
                            let message = "range() step must not be zero";
                            let message = self.compile_string_literal(builder, message)?;
                            self.compile_call_by_name(builder, "nsl_assert", &[valid, message])?;
                            Step::Dynamic(step)
                        }
                    },
                };
                Ok(Some((start, stop, step)))
            }
            _ => Ok(None),
        }
    }

    /// Does `callee` name the builtin `range`, not a program's own function?
    fn is_builtin_range(&self, callee: &Expr) -> bool {
        matches!(callee.kind, ExprKind::Ident(sym)
            if self.resolve_sym(sym) == "range" && !self.registry.functions.contains_key("range"))
    }

    /// A range used as a value (`let r = range(5)`): the list of its ints.
    pub(crate) fn compile_range_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        range: &Expr,
    ) -> Result<Value, CodegenError> {
        let (start, stop, step) = self
            .compile_range_bounds(builder, state, range)?
            .ok_or_else(|| CodegenError::new("expected a range"))?;
        let step = match step {
            Step::Constant(n) => builder.ins().iconst(cl_types::I64, n),
            Step::Dynamic(v) => v,
        };
        self.compile_call_by_name(builder, "nsl_range", &[start, stop, step])
    }

    /// Evaluate `iterable` and stand before its first element.
    pub(crate) fn begin_iteration(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        iterable: &Expr,
    ) -> Result<Iteration, CodegenError> {
        let cursor = builder.declare_var(cl_types::I64);
        if let Some((start, stop, step)) = self.compile_range_bounds(builder, state, iterable)? {
            builder.def_var(cursor, start);
            return Ok(Iteration { cursor, stop, step, list: None, elem: Type::Int });
        }
        let value = self.compile_expr(builder, state, iterable)?;
        let (list, elem) = match self.node_type(iterable.id).clone() {
            Type::Str => {
                let whole = self.compile_string_literal(builder, "")?;
                let chars = self.compile_call_by_name(builder, "nsl_str_split", &[value, whole])?;
                (chars, Type::Str)
            }
            Type::Dict(..) => {
                (self.compile_call_by_name(builder, "nsl_dict_keys", &[value])?, Type::Str)
            }
            Type::List(elem) => (value, *elem),
            Type::Tuple(elems) => (value, elems.first().cloned().unwrap_or(Type::Unknown)),
            _ => (value, Type::Unknown),
        };
        let stop = self.compile_call_by_name(builder, "nsl_list_len", &[list])?;
        let start = builder.ins().iconst(cl_types::I64, 0);
        builder.def_var(cursor, start);
        Ok(Iteration { cursor, stop, step: Step::Constant(1), list: Some(list), elem })
    }

    /// Is there an element at the cursor?
    pub(crate) fn iteration_has_next(&self, builder: &mut FunctionBuilder, it: &Iteration) -> Value {
        let cursor = builder.use_var(it.cursor);
        match it.step {
            Step::Constant(n) => {
                let cc = if n > 0 { IntCC::SignedLessThan } else { IntCC::SignedGreaterThan };
                builder.ins().icmp(cc, cursor, it.stop)
            }
            Step::Dynamic(step) => {
                let up = builder.ins().icmp(IntCC::SignedLessThan, cursor, it.stop);
                let down = builder.ins().icmp(IntCC::SignedGreaterThan, cursor, it.stop);
                let rising = builder.ins().icmp_imm_s(IntCC::SignedGreaterThan, step, 0);
                builder.ins().select(rising, up, down)
            }
        }
    }

    /// The element at the cursor, as a value of its own type.
    pub(crate) fn iteration_element(
        &mut self,
        builder: &mut FunctionBuilder,
        it: &Iteration,
    ) -> Result<Value, CodegenError> {
        let cursor = builder.use_var(it.cursor);
        let Some(list) = it.list else { return Ok(cursor) };
        let slot = self.compile_call_by_name(builder, "nsl_list_get", &[list, cursor])?;
        Ok(self.read_slot(builder, slot, &it.elem))
    }

    /// Emit a loop running `body` once per element. `body` gets the element
    /// and the block to jump to in order to skip the rest of its work, and
    /// leaves the block it ends in open.
    pub(crate) fn for_each(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        it: &Iteration,
        body: impl FnOnce(
            &mut Self,
            &mut FunctionBuilder,
            &mut FuncState,
            Value,
            Block,
        ) -> Result<(), CodegenError>,
    ) -> Result<(), CodegenError> {
        let header = builder.create_block();
        let body_block = builder.create_block();
        let next = builder.create_block();
        let exit = builder.create_block();

        builder.ins().jump(header, &[]);
        builder.switch_to_block(header);
        let more = self.iteration_has_next(builder, it);
        builder.ins().brif(more, body_block, &[], exit, &[]);

        builder.switch_to_block(body_block);
        builder.seal_block(body_block);
        state.current_block = Some(body_block);
        let element = self.iteration_element(builder, it)?;
        body(self, builder, state, element, next)?;
        builder.ins().jump(next, &[]);

        builder.switch_to_block(next);
        builder.seal_block(next);
        self.advance_iteration(builder, it);
        builder.ins().jump(header, &[]);

        builder.seal_block(header);
        builder.switch_to_block(exit);
        builder.seal_block(exit);
        state.current_block = Some(exit);
        Ok(())
    }

    pub(crate) fn advance_iteration(&self, builder: &mut FunctionBuilder, it: &Iteration) {
        let cursor = builder.use_var(it.cursor);
        let next = match it.step {
            Step::Constant(n) => builder.ins().iadd_imm_s(cursor, n),
            Step::Dynamic(step) => builder.ins().iadd(cursor, step),
        };
        builder.def_var(it.cursor, next);
    }

    /// Bring the names a loop pattern binds into scope before the loop, as
    /// zero: the pre-loop passes ask which names already exist, and a name
    /// read after a loop that never ran reads zero.
    pub(crate) fn predeclare_pattern(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: &nsl_ast::pattern::Pattern,
    ) {
        let mut names = std::collections::HashSet::new();
        self.collect_pattern_bound_symbols(pattern, &mut names);
        let placeholder = builder.declare_var(cl_types::I64);
        let zero = builder.ins().iconst(cl_types::I64, 0);
        builder.def_var(placeholder, zero);
        for name in names {
            state.variables.insert(name, (placeholder, cl_types::I64));
        }
    }

    /// Bind one element to a loop pattern.
    ///
    /// The list keeps its reference to a tensor element, so the bound name is
    /// a borrow: `variable_types`, which the end-of-scope sweep reads to find
    /// tensors to free, is left as it was.
    pub(crate) fn bind_iteration_element(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: &nsl_ast::pattern::Pattern,
        it: &Iteration,
        element: Value,
    ) -> Result<(), CodegenError> {
        use nsl_ast::pattern::PatternKind;
        match &pattern.kind {
            PatternKind::Ident(sym) => {
                let ty = builder.func.dfg.value_type(element);
                let var = builder.declare_var(ty);
                builder.def_var(var, element);
                state.variables.insert(*sym, (var, ty));
                Ok(())
            }
            PatternKind::Tuple(parts) | PatternKind::List(parts) => {
                let saved = state.variable_types.clone();
                self.compile_destructure_patterns(builder, state, parts, element, Some(&it.elem))?;
                state.variable_types = saved;
                Ok(())
            }
            PatternKind::Wildcard => Ok(()),
            _ => Err(CodegenError::new("only ident, tuple, and list patterns in for loops")),
        }
    }
}
