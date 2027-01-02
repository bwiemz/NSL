//! What a `for` loop or a list comprehension steps over.
//!
//! `a..b`, `a..=b` and `range(...)` count in a register: no list is built,
//! so a loop over a billion integers allocates nothing. Everything else is a
//! runtime list walked by index (a string becomes the list of its
//! characters, a dict the list of its keys), whose slots are read back as
//! the element's type, or a tensor, which gives a copy of each row.
//!
//! A `for` that takes apart what `zip` or `enumerate` make builds no list of
//! pairs: it counts, and reads element i of each list. A list that the body
//! could write, one a name or a container holds, is copied first, so the loop
//! reads what the pairs would have held.
//!
//! A list made for the loop is freed when it ends, or by a `return` out of
//! it. Only the list itself, as what was read from it may be kept, but for
//! the strs of a split or of a str's characters where nothing keeps the
//! loop's name (see `owned_locals`).

use std::collections::HashSet;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{Block, InstBuilder, Value};
use cranelift_frontend::{FunctionBuilder, Variable};

use nsl_ast::arena::AstArena;
use nsl_ast::block::TrainSection;
use nsl_ast::decl::Param;
use nsl_ast::expr::{Arg, ExprKind, SubscriptKind};
use nsl_ast::ExprId;
use nsl_ast::pattern::PatternKind;
use nsl_ast::PatternId;
use nsl_ast::stmt::StmtKind;
use nsl_ast::StmtId;
use nsl_ast::types::TypeExprKind;
use nsl_ast::visitor::{walk_pattern, walk_stmt, Visitor};
use nsl_ast::{NodeId, Symbol};
use nsl_semantic::types::{Shape, Type};

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::stmt::is_scalar_result;

pub(crate) struct Iteration {
    cursor: Variable,
    stop: Value,
    step: Step,
    source: Source,
    elem: Type,
    /// The lists in `source` that nothing but this iteration can reach.
    made: [Option<Value>; 2],
    /// The strs in `made` are freed with it: only a walk of one list sets it.
    strs: bool,
}

/// What the cursor indexes.
#[derive(Clone, Copy)]
enum Source {
    /// Nothing: the cursor is the element.
    Range,
    List(Value),
    /// `zip(a, b)` that the loop takes apart: element i of each.
    Zip(Value, Value),
    /// `enumerate(a)` that the loop takes apart: i and element i.
    Enumerate(Value),
    /// The inline element slots of a model's `[Tensor; N]` field.
    Slots(Value),
    /// A tensor this iteration holds a reference to.
    Rows(Value),
    /// A value of unknown type: a list, or a tensor.
    Untyped(Value),
}

impl Iteration {
    /// Is each element a new tensor, for whoever runs the loop to free?
    pub(crate) fn makes_rows(&self) -> bool {
        matches!(self.source, Source::Rows(_))
    }
}

#[derive(Clone, Copy)]
enum Step {
    Constant(i64),
    /// A step only known at run time, so its direction is too.
    Dynamic(Value),
}

/// A name a loop's pattern binds that already had a value, see
/// [`Compiler::predeclare_pattern`].
pub(crate) struct Carried {
    name: nsl_ast::Symbol,
    var: Variable,
    ty: cl_types::Type,
    owns_tensor: bool,
    /// The variable the name had when the loop began.
    before: Variable,
    /// That variable again, where it was declared for a number or a flag and
    /// is to be given the loop's last value.
    outer: Option<Variable>,
}

impl Compiler<'_> {
    pub(crate) fn compile_int(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        expr: ExprId,
    ) -> Result<Value, CodegenError> {
        let val = self.compile_nested_expr(builder, state, expr)?;
        Ok(self.coerce(builder, val, cl_types::I64))
    }

    /// Evaluate the bounds of an integer range, once.
    fn compile_range_bounds(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        iterable: ExprId,
    ) -> Result<Option<(Value, Value, Step)>, CodegenError> {
        match *self.arena.expr_kind(iterable) {
            ExprKind::Paren(inner) => self.compile_range_bounds(builder, state, inner),
            ExprKind::Range { start, end, inclusive } => {
                let start = match start {
                    Some(e) => self.compile_int(builder, state, e)?,
                    None => builder.ins().iconst(cl_types::I64, 0),
                };
                let end = end.ok_or_else(|| CodegenError::new("open-ended range not supported"))?;
                let mut stop = self.compile_int(builder, state, end)?;
                if inclusive {
                    stop = builder.ins().iadd_imm_s(stop, 1);
                }
                Ok(Some((start, stop, Step::Constant(1))))
            }
            ExprKind::Call { callee, args } if self.is_builtin_range(callee) => {
                let literal = |arena: &AstArena, arg: &Arg| match *arena.expr_kind(arg.value) {
                    ExprKind::IntLiteral(n) => Some(n),
                    ExprKind::UnaryOp { op: nsl_ast::operator::UnaryOp::Neg, operand } => {
                        match *arena.expr_kind(operand) {
                            ExprKind::IntLiteral(n) => Some(-n),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let args_slice = self.arena.args(args).to_vec();
                let (start, stop, step) = match args_slice.as_slice() {
                    [stop] => (None, stop, None),
                    [start, stop] => (Some(start), stop, None),
                    [start, stop, step] => (Some(start), stop, Some(step)),
                    _ => return Err(CodegenError::new("range() takes 1-3 arguments")),
                };
                let start = match start {
                    Some(arg) => self.compile_int(builder, state, arg.value)?,
                    None => builder.ins().iconst(cl_types::I64, 0),
                };
                let stop = self.compile_int(builder, state, stop.value)?;
                let step = match step {
                    None => Step::Constant(1),
                    Some(arg) => match literal(&self.arena, arg) {
                        Some(n) if n != 0 => Step::Constant(n),
                        _ => {
                            let step = self.compile_int(builder, state, arg.value)?;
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
    fn is_builtin_range(&self, callee: ExprId) -> bool {
        matches!(*self.arena.expr_kind(callee), ExprKind::Ident(sym)
            if self.resolve_sym(sym) == "range" && !self.registry.functions.contains_key("range"))
    }

    /// A range used as a value (`let r = range(5)`): the list of its ints.
    pub(crate) fn compile_range_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        range: ExprId,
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

    fn makes_its_list(&self, state: &FuncState, iterable: ExprId) -> bool {
        match *self.arena.expr_kind(iterable) {
            ExprKind::Paren(inner) => self.makes_its_list(state, inner),
            ExprKind::ListLiteral(_) | ExprKind::ListComp { .. } => true,
            ExprKind::Subscript { object, index } => {
                matches!(self.arena.subscript(index), SubscriptKind::Slice { .. })
                    && matches!(self.node_type(self.arena.expr_id(object)), Type::List(_))
            }
            ExprKind::Call { callee, .. } => match *self.arena.expr_kind(callee) {
                ExprKind::MemberAccess { object, member } => {
                    *self.node_type(self.arena.expr_id(object)) == Type::Str
                        && self.resolve_sym(member) == "split"
                }
                _ => matches!(
                    self.builtin_called(state, callee),
                    Some("sorted" | "reversed" | "zip" | "enumerate" | "map" | "filter")
                ),
            },
            _ => false,
        }
    }

    fn builtin_called(&self, state: &FuncState, callee: ExprId) -> Option<&str> {
        let ExprKind::Ident(sym) = *self.arena.expr_kind(callee) else {
            return None;
        };
        let name = self.resolve_sym(sym);
        let hidden = state.variables.contains_key(&sym)
            || self.registry.functions.contains_key(name)
            || self.registry.nested_fns.contains(name)
            || self.kernels.kernel_ptx_data.contains_key(name)
            || self.refuse_hidden_module_binding(state, callee).is_err();
        (!hidden).then_some(name)
    }

    fn paired_lists(
        &self,
        state: &FuncState,
        pattern: PatternId,
        mut iterable: ExprId,
    ) -> Option<Vec<Arg>> {
        while let ExprKind::Paren(inner) = *self.arena.expr_kind(iterable) {
            iterable = inner;
        }
        let ExprKind::Call { callee, args } = *self.arena.expr_kind(iterable) else {
            return None;
        };
        let (PatternKind::Tuple(parts) | PatternKind::List(parts)) =
            *self.arena.pattern_kind(pattern)
        else {
            return None;
        };
        let &[first, second] = self.arena.patterns(parts) else {
            return None;
        };
        let plain = |part: PatternId| {
            matches!(
                self.arena.pattern_kind(part),
                PatternKind::Ident(_) | PatternKind::Wildcard
            )
        };
        let takes_apart = |part: PatternId| {
            plain(part)
                || matches!(
                    self.arena.pattern_kind(part),
                    PatternKind::Tuple(_) | PatternKind::List(_)
                )
        };
        let count = match self.builtin_called(state, callee)? {
            "zip" if takes_apart(first) && takes_apart(second) => 2,
            "enumerate" if plain(first) && takes_apart(second) => 1,
            _ => return None,
        };
        let pairs = matches!(self.node_type(self.arena.expr_id(iterable)), Type::List(elem)
            if matches!(elem.as_ref(), Type::Tuple(items) if items.len() == 2));
        let args_slice = self.arena.args(args);
        let lists = args_slice.len() == count
            && args_slice.iter().all(|arg| {
                arg.name.is_none()
                    && matches!(self.node_type(self.arena.expr_id(arg.value)), Type::List(_))
            });
        (pairs && lists).then(|| args_slice.to_vec())
    }

    pub(crate) fn begin_pattern_iteration(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
        iterable: ExprId,
    ) -> Result<Iteration, CodegenError> {
        let Some(args) = self.paired_lists(state, pattern, iterable) else {
            return self.begin_iteration(builder, state, iterable);
        };
        let what = if args.len() == 2 { "given to `zip`" } else { "given to `enumerate`" };
        for arg in &args {
            self.refuse_loader_value(state, arg.value, what)?;
        }
        let mut lists = Vec::with_capacity(2);
        let mut made = [None; 2];
        for (arg, made) in args.iter().zip(&mut made) {
            let list = self.compile_expr(builder, state, arg.value)?;
            if self.makes_its_list(state, arg.value) {
                *made = Some(list);
                state.cleanup.loop_containers.push((list, false));
            }
            lists.push(list);
        }
        let mut stop = self.compile_call_by_name(builder, "nsl_list_len", &[lists[0]])?;
        if let [_, b] = lists[..] {
            let other = self.compile_call_by_name(builder, "nsl_list_len", &[b])?;
            let shorter = builder.ins().icmp(IntCC::SignedLessThan, other, stop);
            stop = builder.ins().select(shorter, other, stop);
        }
        for (list, made) in lists.iter_mut().zip(&mut made) {
            if made.is_none() {
                *list = self.compile_call_by_name(builder, "nsl_list_snapshot", &[*list, stop])?;
                *made = Some(*list);
                state.cleanup.loop_containers.push((*list, false));
            }
        }
        let source = match lists[..] {
            [a] => Source::Enumerate(a),
            _ => Source::Zip(lists[0], lists[1]),
        };
        let cursor = builder.declare_var(cl_types::I64);
        let start = builder.ins().iconst(cl_types::I64, 0);
        builder.def_var(cursor, start);
        let step = Step::Constant(1);
        let elem = match self.node_type(self.arena.expr_id(iterable)) {
            Type::List(elem) => elem.as_ref().clone(),
            _ => Type::Unknown,
        };
        Ok(Iteration { cursor, stop, step, source, elem, made, strs: false })
    }

    /// Evaluate `iterable` and stand before its first element.
    pub(crate) fn begin_iteration(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        iterable: ExprId,
    ) -> Result<Iteration, CodegenError> {
        let cursor = builder.declare_var(cl_types::I64);
        if let Some((start, stop, step)) = self.compile_range_bounds(builder, state, iterable)? {
            builder.def_var(cursor, start);
            let source = Source::Range;
            let elem = Type::Int;
            let made = [None; 2];
            return Ok(Iteration { cursor, stop, step, source, elem, made, strs: false });
        }
        let start = builder.ins().iconst(cl_types::I64, 0);
        builder.def_var(cursor, start);
        let step = Step::Constant(1);
        let iter_id = self.arena.expr_id(iterable);
        let ty = self.node_type(iter_id).clone();
        if let Some((_, dtype, device)) = ty.as_tensor_parts() {
            let elem = Type::Tensor { shape: Shape::unknown(), dtype: *dtype, device };
            let tensor = self.compile_nested_expr(builder, state, iterable)?;
            if !state.cleanup.tensor_temporaries.contains(&tensor) {
                self.compile_call_by_name(builder, "nsl_tensor_retain", &[tensor])?;
                Self::track_tensor_temporary(state, tensor);
            }
            let stop = self.compile_call_by_name(builder, "nsl_tensor_shape_dim", &[tensor, start])?;
            let source = Source::Rows(tensor);
            return Ok(Iteration { cursor, stop, step, source, elem, made: [None; 2], strs: false });
        }
        let value = self.compile_expr(builder, state, iterable)?;
        if let Type::FixedTensorArray { element, size } = ty.strip_borrow() {
            let stop = builder.ins().iconst(cl_types::I64, *size);
            let source = Source::Slots(value);
            let elem = element.as_ref().clone();
            return Ok(Iteration { cursor, stop, step, source, elem, made: [None; 2], strs: false });
        }
        if ty.is_indeterminate() {
            let stop = self.compile_call_by_name(builder, "nsl_value_len", &[value])?;
            let source = Source::Untyped(value);
            let elem = Type::Unknown;
            return Ok(Iteration { cursor, stop, step, source, elem, made: [None; 2], strs: false });
        }
        let made = match ty {
            Type::Str | Type::Dict(..) => true,
            Type::List(_) => self.makes_its_list(state, iterable),
            _ => false,
        };
        let strs = made
            && !matches!(ty, Type::Dict(..))
            && state.owned.walks_strs(iter_id)
            && self.containers_release_here(state);
        let (list, elem) = match ty {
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
        let made = [made.then_some(list), None];
        state.cleanup.loop_containers.extend(made[0].map(|list| (list, strs)));
        Ok(Iteration { cursor, stop, step, source: Source::List(list), elem, made, strs })
    }

    /// Stand before the first element of `list`, already compiled, whose
    /// elements are `elem`.
    pub(crate) fn list_iteration(
        &mut self,
        builder: &mut FunctionBuilder,
        list: Value,
        elem: Type,
    ) -> Result<Iteration, CodegenError> {
        let cursor = builder.declare_var(cl_types::I64);
        let start = builder.ins().iconst(cl_types::I64, 0);
        builder.def_var(cursor, start);
        let stop = self.compile_call_by_name(builder, "nsl_list_len", &[list])?;
        let step = Step::Constant(1);
        // Its caller made the list or borrowed it, and frees it if it made it.
        Ok(Iteration { cursor, stop, step, source: Source::List(list), elem, made: [None; 2], strs: false })
    }

    /// Let go of what `begin_iteration` took, after the loop's last block.
    pub(crate) fn end_iteration(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        it: &Iteration,
    ) -> Result<(), CodegenError> {
        if let Source::Rows(tensor) = it.source {
            state.cleanup.tensor_temporaries.retain(|&v| v != tensor);
            self.compile_call_by_name(builder, "nsl_tensor_free", &[tensor])?;
        }
        self.release_made_list(builder, state, it)
    }

    /// Free the lists made for `it`, after the loop's last block.
    pub(crate) fn release_made_list(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        it: &Iteration,
    ) -> Result<(), CodegenError> {
        for list in it.made.into_iter().flatten() {
            state.cleanup.loop_containers.retain(|&(v, _)| v != list);
            self.free_loop_list(builder, list, it.strs)?;
        }
        Ok(())
    }

    /// Free a list made for a loop, with its strs where `strs`.
    pub(crate) fn free_loop_list(
        &mut self,
        builder: &mut FunctionBuilder,
        list: Value,
        strs: bool,
    ) -> Result<(), CodegenError> {
        let free = if strs { "nsl_list_free_strs" } else { "nsl_list_free" };
        self.compile_call_by_name(builder, free, &[list])?;
        Ok(())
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

    /// The element at the cursor, as a value of its own type. A loop over
    /// `zip` or `enumerate` has none: this is the cursor, and
    /// `bind_iteration_element` reads each part.
    pub(crate) fn iteration_element(
        &mut self,
        builder: &mut FunctionBuilder,
        it: &Iteration,
    ) -> Result<Value, CodegenError> {
        let cursor = builder.use_var(it.cursor);
        let (get, list) = match it.source {
            Source::Range | Source::Zip(..) | Source::Enumerate(_) => return Ok(cursor),
            Source::Rows(tensor) => {
                let axis = builder.ins().iconst(cl_types::I64, 0);
                return self.compile_call_by_name(builder, "nsl_tensor_select", &[tensor, axis, cursor]);
            }
            Source::Slots(base) => {
                let offset = builder.ins().imul_imm_s(cursor, 8);
                let addr = builder.ins().iadd(base, offset);
                let flags = cranelift_codegen::ir::MemFlagsData::trusted();
                return Ok(builder.ins().load(cl_types::I64, flags, addr, 0));
            }
            Source::List(list) => ("nsl_list_get", list),
            Source::Untyped(value) => ("nsl_value_get", value),
        };
        let slot = self.compile_call_by_name(builder, get, &[list, cursor])?;
        Ok(self.read_slot(builder, slot, &it.elem))
    }

    /// Bind a tensor's row to the loop's name, as `let row = t[i]` at the top
    /// of the body would: the name owns it, and the next row frees it.
    pub(crate) fn bind_row(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        name: nsl_ast::Symbol,
        it: &Iteration,
        row: Value,
    ) {
        let slot = state.variables.get(&name).filter(|(_, ty)| *ty == cl_types::I64);
        if let Some((var, _)) = slot.copied() {
            self.eltls_clear_old_slot(builder, state, name);
            builder.def_var(var, row);
        } else {
            let var = builder.declare_var(cl_types::I64);
            builder.def_var(var, row);
            state.variables.insert(name, (var, cl_types::I64));
        }
        state.variable_types.insert(name, it.elem.clone());
        state.non_owning_symbols.remove(&name);
        state.dataloader_symbols.remove(&name);
        self.note_slot(builder, state, name, false);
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

    /// Bring the names a loop pattern binds into scope before the loop: the
    /// pre-loop passes ask which names already exist. A new name is zero. One
    /// the program can already read gets a variable that starts with its
    /// value, so a loop that binds nothing leaves it as it was, and is
    /// returned.
    pub(crate) fn predeclare_pattern(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
    ) -> Vec<Carried> {
        let mut names = std::collections::HashSet::new();
        self.collect_pattern_bound_symbols(pattern, &mut names);
        let mut names: Vec<_> = names.into_iter().collect();
        names.sort_by_key(|&name| self.resolve_sym(name));
        let placeholder = builder.declare_var(cl_types::I64);
        let zero = builder.ins().iconst(cl_types::I64, 0);
        builder.def_var(placeholder, zero);
        let mut carried = Vec::new();
        for name in names {
            let before = state.variables.get(&name).copied();
            let Some((before, ty)) = before.filter(|_| !state.loop_only_names.contains(&name)) else {
                state.loop_only_names.insert(name);
                state.variables.insert(name, (placeholder, cl_types::I64));
                continue;
            };
            let value = builder.use_var(before);
            let var = builder.declare_var(ty);
            builder.def_var(var, value);
            state.variables.insert(name, (var, ty));
            self.move_slot_flag(builder, state, name, before);
            let outer = state.number_names.contains(&name).then_some(before);
            let owns_tensor = state.variable_types.get(&name).is_some_and(Type::is_tensor)
                && !state.param_symbols.contains(&name)
                && !state.non_owning_symbols.contains(&name)
                && !state.borrowed_batch_symbols.contains(&name);
            carried.push(Carried { name, var, ty, owns_tensor, before, outer });
        }
        carried
    }

    /// The pattern has just been bound: write each carried name's new value
    /// into the variable that outlives the loop. A value of another machine
    /// type stays in its own.
    pub(crate) fn bind_carried(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        carried: &[Carried],
    ) {
        for name in carried {
            let Some(&(bound, ty)) = state.variables.get(&name.name) else {
                continue;
            };
            if ty == name.ty {
                let value = builder.use_var(bound);
                builder.def_var(name.var, value);
                state.variables.insert(name.name, (name.var, ty));
                self.move_slot_flag(builder, state, name.name, bound);
            }
        }
    }

    /// After a loop: give each number or flag it carried the variable it had
    /// before. The name is then one variable to
    /// all that surrounds the loop, so a path that skips the loop, and the
    /// next turn of an enclosing one, read what it holds.
    pub(crate) fn return_carried(
        &self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        carried: &[Carried],
    ) {
        for name in carried {
            let Some(outer) = name.outer else { continue };
            if state.variables.get(&name.name) == Some(&(name.var, name.ty)) {
                let value = builder.use_var(name.var);
                builder.def_var(outer, value);
                state.variables.insert(name.name, (outer, name.ty));
            }
        }
    }

    /// Where the loop bound nothing (`bound` is false), a carried name still
    /// reads the tensor it owned before. It takes a reference for that: the
    /// name counts as borrowed from here on, while a rebinding compiled
    /// earlier in an enclosing loop still releases what it used to hold.
    pub(crate) fn hold_unbound(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        carried: &[Carried],
        bound: Value,
    ) -> Result<(), CodegenError> {
        for name in carried.iter().filter(|name| name.owns_tensor) {
            let value = builder.use_var(name.var);
            let none = builder.ins().iconst(cl_types::I64, 0);
            let held = builder.ins().select(bound, none, value);
            self.compile_call_by_name(builder, "nsl_tensor_retain", &[held])?;
            self.own_unless(builder, state, name.name, [name.before, name.var], bound);
        }
        Ok(())
    }

    /// Bind one element to a loop pattern.
    ///
    /// The list keeps its reference to a tensor element, so the bound name is
    /// a borrow: `variable_types`, which the end-of-scope sweep reads to find
    /// tensors to free, must not call it a tensor, whatever an earlier local
    /// of the same name was.
    pub(crate) fn bind_iteration_element(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
        it: &Iteration,
        element: Value,
    ) -> Result<(), CodegenError> {
        match it.source {
            Source::Zip(a, b) => {
                let lists = [Some(a), Some(b)];
                return self.bind_pair(builder, state, pattern, &it.elem, lists, element);
            }
            Source::Enumerate(a) => {
                let lists = [None, Some(a)];
                return self.bind_pair(builder, state, pattern, &it.elem, lists, element);
            }
            _ => {}
        }
        match *self.arena.pattern_kind(pattern) {
            PatternKind::Ident(sym) => {
                let ty = builder.func.dfg.value_type(element);
                let var = builder.declare_var(ty);
                builder.def_var(var, element);
                state.variables.insert(sym, (var, ty));
                self.mark_borrowed_binding(state, sym, &it.elem);
                self.note_slot(builder, state, sym, true);
                state.pattern_bound_symbols.insert(sym);
                Ok(())
            }
            PatternKind::Tuple(parts) | PatternKind::List(parts) => {
                let saved = state.variable_types.clone();
                let parts = self.arena.patterns(parts).to_vec();
                self.compile_destructure_patterns(
                    builder,
                    state,
                    &parts,
                    element,
                    Some(&it.elem),
                    false,
                )?;
                state.variable_types = saved;
                self.borrow_parts(state, pattern);
                Ok(())
            }
            PatternKind::Wildcard => Ok(()),
            _ => Err(CodegenError::new("only ident, tuple, and list patterns in for loops")),
        }
    }

    fn bind_pair(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: PatternId,
        pair: &Type,
        lists: [Option<Value>; 2],
        cursor: Value,
    ) -> Result<(), CodegenError> {
        let (PatternKind::Tuple(parts) | PatternKind::List(parts)) =
            *self.arena.pattern_kind(pattern)
        else {
            return Err(CodegenError::new("a loop over pairs takes two names"));
        };
        let parts = self.arena.patterns(parts).to_vec();
        let saved = state.variable_types.clone();
        for (i, (&part, list)) in parts.iter().zip(lists).enumerate() {
            if matches!(self.arena.pattern_kind(part), PatternKind::Wildcard) {
                continue;
            }
            let slot = match list {
                Some(list) => self.compile_call_by_name(builder, "nsl_list_get", &[list, cursor])?,
                None => cursor,
            };
            let ty = self.destructure_element_type(Some(pair), i, None, parts.len());
            match *self.arena.pattern_kind(part) {
                PatternKind::Ident(sym) => self.bind_slot(builder, state, sym, slot, ty, false),
                PatternKind::Tuple(nested) | PatternKind::List(nested) => {
                    let nested = self.arena.patterns(nested).to_vec();
                    let ty = ty.as_ref();
                    self.compile_destructure_patterns(builder, state, &nested, slot, ty, false)?;
                }
                _ => {}
            }
        }
        state.variable_types = saved;
        self.borrow_parts(state, pattern);
        Ok(())
    }

    /// The names of a pattern that took a value apart borrow what it holds.
    fn borrow_parts(&self, state: &mut FuncState, pattern: PatternId) {
        let mut names = std::collections::HashSet::new();
        self.collect_pattern_bound_symbols(pattern, &mut names);
        for sym in names {
            self.mark_borrowed_binding(state, sym, &Type::Unknown);
        }
    }
}

/// The bindings of a function body, for [`Compiler::number_names`].
struct Numbers<'a, 'c> {
    compiler: &'a Compiler<'c>,
    declared: HashSet<Symbol>,
    other: HashSet<Symbol>,
    unseen: bool,
}

impl Numbers<'_, '_> {
    fn is_number(&self, id: NodeId) -> bool {
        is_scalar_result(self.compiler.node_type(id))
    }

    fn step_params(&mut self, arena: &AstArena, sections: &[TrainSection]) {
        for section in sections {
            match section {
                TrainSection::Step { param, .. } | TrainSection::Eval { param, .. } => {
                    self.other.insert(*param);
                }
                TrainSection::Callbacks(callbacks) => {
                    let params = arena
                        .callbacks(*callbacks)
                        .iter()
                        .flat_map(|callback| arena.params(callback.params));
                    self.other.extend(params.map(|param| param.name));
                }
                _ => {}
            }
        }
    }
}

impl Visitor for Numbers<'_, '_> {
    fn visit_pattern(&mut self, arena: &AstArena, pattern: PatternId) {
        if let PatternKind::Ident(name) | PatternKind::Rest(Some(name)) =
            *arena.pattern_kind(pattern)
            && !self.is_number(arena.pattern_id(pattern))
        {
            self.other.insert(name);
        }
        walk_pattern(self, arena, pattern);
    }

    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match arena.stmt_kind(stmt) {
            StmtKind::VarDecl { pattern, value, .. } => {
                if let PatternKind::Ident(name) = *arena.pattern_kind(*pattern)
                    && value.is_some_and(|value| !self.is_number(arena.expr_id(value)))
                {
                    self.other.insert(name);
                }
                self.compiler.collect_pattern_bound_symbols(*pattern, &mut self.declared);
            }
            StmtKind::Assign { target, value, .. } => match *arena.expr_kind(*target) {
                ExprKind::Ident(name) => {
                    if !self.is_number(arena.expr_id(*target))
                        || !self.is_number(arena.expr_id(*value))
                    {
                        self.other.insert(name);
                    }
                }
                ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items) => {
                    for &item in arena.exprs(items) {
                        if let ExprKind::Ident(name) = *arena.expr_kind(item) {
                            self.other.insert(name);
                        }
                    }
                }
                _ => {}
            },
            StmtKind::FnDef(def) => {
                self.other.insert(def.name);
                return;
            }
            StmtKind::TrainBlock(train) => self.step_params(arena, arena.train_sections(train.sections)),
            StmtKind::DistillBlock(distill) => {
                self.step_params(arena, arena.train_sections(distill.sections))
            }
            StmtKind::QuantBlock(_) | StmtKind::ServeBlock(_) => self.unseen = true,
            _ => {}
        }
        walk_stmt(self, arena, stmt);
    }
}

impl Compiler<'_> {
    pub(crate) fn number_names(&self, params: &[Param], body: &[StmtId]) -> HashSet<Symbol> {
        let mut scan = Numbers {
            compiler: self,
            declared: HashSet::new(),
            other: HashSet::new(),
            unseen: false,
        };
        for &stmt in body {
            scan.visit_stmt(&self.arena, stmt);
        }
        for param in params {
            let number = matches!(
                param.type_ann.map(|ty| self.arena.type_kind(ty)),
                Some(TypeExprKind::Named(ty))
                    if matches!(self.resolve_sym(*ty), "int" | "float" | "bool")
            );
            let names = if number { &mut scan.declared } else { &mut scan.other };
            names.insert(param.name);
        }
        if scan.unseen {
            return HashSet::new();
        }
        scan.declared.retain(|name| !scan.other.contains(name));
        scan.declared
    }
}
