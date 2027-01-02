//! Tensor comparisons, `**` / `//` / `%`, and the array builtins and methods:
//! reductions with `dim` / `keepdim`, rounding, and construction.
//!
//! Arguments are bound by `nsl_semantic::array_args`, the checker's rule, and
//! evaluated in the order they are written.

use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;

use nsl_ast::arena::{AstArena, ExprId};
use nsl_ast::expr::{Arg, ExprKind};
use nsl_ast::operator::BinOp;
use nsl_semantic::array_args::{bind_array_args, is_array_builtin, is_array_constructor};
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::ownership_expr::Ownership;
use crate::tuple_ownership::{is_place, unparen};
use crate::types::{is_float_type, is_int_type};

/// How the runtime reads a leaf of `tensor(..)`.
const LEAF_FLOAT: i64 = 0;
const LEAF_INT: i64 = 1;
const LEAF_BOOL: i64 = 2;

pub(super) fn is_none_literal(arena: &AstArena, expr: ExprId) -> bool {
    matches!(arena.expr_kind(unparen(arena, expr)), ExprKind::NoneLiteral)
}

pub(super) fn is_number(ty: &Type) -> bool {
    let ty = ty.strip_borrow();
    is_float_type(ty) || is_int_type(ty) || matches!(ty, Type::Bool)
}

/// The operators `compile_tensor_operator` lowers, beyond `+ - * / @`.
/// `scalar_left` distinguishes `s / t` from `t / s`.
pub(crate) fn is_tensor_operator(op: BinOp, scalar_left: bool) -> bool {
    op.is_comparison()
        || matches!(op, BinOp::Pow | BinOp::FloorDiv | BinOp::Mod)
        || (op == BinOp::Div && scalar_left)
}

impl Compiler<'_> {
    pub(crate) fn int_const(&self, builder: &mut FunctionBuilder, v: i64) -> Value {
        builder.ins().iconst(cl_types::I64, v)
    }

    /// The operators of [`is_tensor_operator`] with a tensor operand. `None`
    /// for any other operator. The result is this statement's temporary.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compile_tensor_operator(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        lhs: Value,
        rhs: Value,
        op: BinOp,
        left_is_tensor: bool,
        right_is_tensor: bool,
    ) -> Result<Option<Value>, CodegenError> {
        if !is_tensor_operator(op, !left_is_tensor) {
            return Ok(None);
        }
        // `>` `>=` `<` `<=` `==` `!=`, numbered as the runtime numbers them.
        let compare = match op {
            BinOp::Gt => Some(0),
            BinOp::GtEq => Some(1),
            BinOp::Lt => Some(2),
            BinOp::LtEq => Some(3),
            BinOp::Eq => Some(4),
            BinOp::NotEq => Some(5),
            _ => None,
        };
        let arithmetic = match op {
            BinOp::Pow => 0,
            BinOp::FloorDiv => 1,
            BinOp::Mod => 2,
            _ => 3,
        };
        let (name, args) = if left_is_tensor && right_is_tensor {
            match compare {
                Some(kind) => (
                    "nsl_tensor_compare_exact",
                    vec![lhs, rhs, self.int_const(builder, kind)],
                ),
                None => (
                    "nsl_tensor_elementwise_pair",
                    vec![lhs, rhs, self.int_const(builder, arithmetic)],
                ),
            }
        } else {
            let (tensor, number) = if left_is_tensor {
                (lhs, rhs)
            } else {
                (rhs, lhs)
            };
            let number = self.coerce(builder, number, cl_types::F64);
            match compare {
                Some(kind) => {
                    // `s < t` is `t > s`.
                    let kind = match kind {
                        0..=3 if !left_is_tensor => (kind + 2) % 4,
                        _ => kind,
                    };
                    let kind = self.int_const(builder, kind);
                    ("nsl_tensor_compare_number", vec![tensor, number, kind])
                }
                None => {
                    let op = self.int_const(builder, arithmetic);
                    let reversed = self.int_const(builder, i64::from(!left_is_tensor));
                    (
                        "nsl_tensor_elementwise_number",
                        vec![tensor, number, op, reversed],
                    )
                }
            }
        };
        let result = self.compile_traced_call(builder, name, &args)?;
        self.set_ownership(builder, state, result, Ownership::Owned);
        Self::track_tensor_temporary(state, result);
        Ok(Some(result))
    }

    /// Refuse an operator of [`is_tensor_operator`] unless its operands are
    /// known to be a tensor and a tensor or number: the kernels would read
    /// anything else as a pointer.
    pub(crate) fn check_tensor_operands(
        &self,
        op: BinOp,
        left: ExprId,
        right: ExprId,
        left_is_tensor: bool,
        right_is_tensor: bool,
        left_is_float: bool,
        right_is_float: bool,
    ) -> Result<(), CodegenError> {
        if !(left_is_tensor || right_is_tensor) || !is_tensor_operator(op, !left_is_tensor) {
            return Ok(());
        }
        let (lty, rty) = (
            self.node_type(self.arena.expr_id(left)),
            self.node_type(self.arena.expr_id(right)),
        );
        let literal = |e: ExprId| {
            matches!(
                self.arena.expr_kind(e),
                ExprKind::IntLiteral(_) | ExprKind::FloatLiteral(_)
            )
        };
        // `float`: the value in hand is one, whatever its type says.
        let usable = |is_tensor: bool, float: bool, ty: &Type, e: ExprId| {
            is_tensor || float || is_number(ty) || literal(e)
        };
        if (lty.is_tensor() || rty.is_tensor())
            && usable(left_is_tensor, left_is_float, lty, left)
            && usable(right_is_tensor, right_is_float, rty, right)
        {
            return Ok(());
        }
        Err(CodegenError::new(format!(
            "cannot tell whether the operands of this {op:?} are tensors or numbers: annotate them"
        )))
    }

    /// A call of an array builtin, or `None` when the call is not one (`max`
    /// of two numbers, `sum` of a list).
    pub(crate) fn compile_array_builtin(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        name: &str,
        call: ExprId,
        args: &[Arg],
    ) -> Result<Option<Value>, CodegenError> {
        if !is_array_builtin(name, false) {
            return Ok(None);
        }
        // As in the checker (`check_array_builtin`).
        let of_a_tensor = args.first().is_some_and(|a| {
            let ty = self.node_type(self.arena.expr_id(a.value));
            ty.is_tensor() || (matches!(name, "argmax" | "argmin") && ty.is_indeterminate())
        });
        let always = is_array_constructor(name)
            || matches!(
                name,
                "zeros_like" | "ones_like" | "full_like" | "one_hot" | "cast_like" | "half_to_f32"
            );
        // `reduce_max(t, dim, keepdim)` has its own lowering.
        let positional_reduce_max =
            name == "reduce_max" && args.len() == 3 && args.iter().all(|a| a.name.is_none());
        if !(always || of_a_tensor) || positional_reduce_max {
            return Ok(None);
        }
        let bound = bind_array_args(name, false, args, |s| self.resolve_sym(s))
            .map_err(|(message, _)| CodegenError::new(message))?;

        if name == "tensor" {
            let Some(data) = bound[0] else {
                return Ok(None);
            };
            return self
                .compile_tensor_from_data(builder, state, call, data.value)
                .map(Some);
        }

        let dim = matches!(
            name,
            "sum" | "mean" | "max" | "min" | "argmax" | "argmin" | "reduce_max"
        )
        .then(|| bound.get(1).copied().flatten())
        .flatten()
        .map(|arg| arg.value);
        let listed = self.listed_dims(state, dim);
        let bound_size_expr = bound.get(2).copied().flatten().map(|arg| arg.value);
        let bound_indices: Vec<Option<usize>> = bound
            .iter()
            .map(|slot| {
                slot.and_then(|arg| args.iter().position(|a| std::ptr::eq(a, arg)))
            })
            .collect();
        // Each argument's value, in the order written.
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            values.push(self.compile_nested_expr(builder, state, arg.value)?);
        }
        let mut slots: Vec<Option<Value>> = bound_indices
            .iter()
            .map(|idx| idx.map(|i| values[i]))
            .collect();
        // `dim=none` is no dim at all, as in NumPy and PyTorch.
        if dim.is_some_and(|d| is_none_literal(&self.arena, d)) {
            slots[1] = None;
        }
        let needed = |i: usize| {
            slots[i].ok_or_else(|| CodegenError::new(format!("`{name}` is missing an argument")))
        };
        let dtype = i64::from(!self.creation_is_f64(call));

        let result = match name {
            "sum" | "mean" | "max" | "min" | "argmax" | "argmin" | "reduce_max" => {
                self.compile_reduction(builder, name, false, needed(0)?, slots[1], listed, slots[2])?
            }
            "floor" | "ceil" | "round" => self.compile_rounding(builder, name, needed(0)?)?,
            "zeros_like" => {
                self.compile_call_by_name(builder, "nsl_tensor_zeros_like", &[needed(0)?])?
            }
            "ones_like" => {
                self.compile_call_by_name(builder, "nsl_tensor_ones_like", &[needed(0)?])?
            }
            "full_like" => {
                let value = self.coerce(builder, needed(1)?, cl_types::F64);
                self.compile_call_by_name(builder, "nsl_tensor_full_like", &[needed(0)?, value])?
            }
            "cast_like" => self.compile_call_by_name(
                builder,
                "nsl_tensor_cast_like",
                &[needed(0)?, needed(1)?],
            )?,
            "half_to_f32" => {
                self.compile_call_by_name(builder, "nsl_tensor_half_to_f32", &[needed(0)?])?
            }
            "one_hot" => {
                let classes = self.coerce(builder, needed(1)?, cl_types::I64);
                self.compile_call_by_name(builder, "nsl_tensor_one_hot", &[needed(0)?, classes])?
            }
            "randint" => {
                let low = match slots[0] {
                    Some(v) => self.coerce(builder, v, cl_types::I64),
                    None => self.int_const(builder, 0),
                };
                let high = self.coerce(builder, needed(1)?, cl_types::I64);
                let size = needed(2)?;
                let result =
                    self.compile_call_by_name(builder, "nsl_tensor_randint", &[low, high, size])?;
                if let Some(arg_expr) = bound_size_expr {
                    self.free_shape_literal(builder, arg_expr, size)?;
                }
                result
            }
            "randperm" => {
                let n = self.coerce(builder, needed(0)?, cl_types::I64);
                self.compile_call_by_name(builder, "nsl_tensor_randperm", &[n])?
            }
            "eye" => {
                let n = self.coerce(builder, needed(0)?, cl_types::I64);
                let m = match slots[1] {
                    Some(v) => self.coerce(builder, v, cl_types::I64),
                    None => n,
                };
                let dtype = self.int_const(builder, dtype);
                self.compile_call_by_name(builder, "nsl_tensor_eye", &[n, m, dtype])?
            }
            "linspace" => {
                let start = self.coerce(builder, needed(0)?, cl_types::F64);
                let stop = self.coerce(builder, needed(1)?, cl_types::F64);
                let steps = self.coerce(builder, needed(2)?, cl_types::I64);
                let dtype = self.int_const(builder, dtype);
                self.compile_call_by_name(
                    builder,
                    "nsl_tensor_linspace",
                    &[start, stop, steps, dtype],
                )?
            }
            _ => return Err(CodegenError::new(format!("`{name}` has no lowering"))),
        };
        Ok(Some(result))
    }

    /// `x.sum(..)`, `x.max(..)`, `x.floor()` and the like, `x` being `obj`.
    pub(crate) fn compile_array_method(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        obj: Value,
        method: &str,
        args: &[Arg],
    ) -> Result<Value, CodegenError> {
        let bound = bind_array_args(method, true, args, |s| self.resolve_sym(s))
            .map_err(|(message, _)| CodegenError::new(message))?;
        let dim = (!matches!(method, "floor" | "ceil" | "round"))
            .then(|| bound.first().copied().flatten())
            .flatten()
            .map(|arg| arg.value);
        let listed = self.listed_dims(state, dim);
        let bound_indices: Vec<Option<usize>> = bound
            .iter()
            .map(|slot| {
                slot.and_then(|arg| args.iter().position(|a| std::ptr::eq(a, arg)))
            })
            .collect();
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            values.push(self.compile_nested_expr(builder, state, arg.value)?);
        }
        let slot = |i: usize| {
            bound_indices
                .get(i)
                .copied()
                .flatten()
                .map(|idx| values[idx])
        };
        match method {
            "floor" | "ceil" | "round" => self.compile_rounding(builder, method, obj),
            _ => {
                let at = slot(0).filter(|_| !dim.is_some_and(|d| is_none_literal(&self.arena, d)));
                self.compile_reduction(builder, method, true, obj, at, listed, slot(1))
            }
        }
    }

    fn compile_rounding(
        &mut self,
        builder: &mut FunctionBuilder,
        name: &str,
        tensor: Value,
    ) -> Result<Value, CodegenError> {
        let mode = match name {
            "floor" => 0,
            "ceil" => 1,
            _ => 2,
        };
        let mode = self.int_const(builder, mode);
        self.compile_call_by_name(builder, "nsl_tensor_rounding", &[tensor, mode])
    }

    pub(crate) fn compile_reduction(
        &mut self,
        builder: &mut FunctionBuilder,
        name: &str,
        method: bool,
        tensor: Value,
        dim: Option<Value>,
        listed: Option<ExprId>,
        keepdim: Option<Value>,
    ) -> Result<Value, CodegenError> {
        if let (Some(dims), Some(written)) = (dim, listed) {
            return self.compile_reduction_over(builder, name, tensor, (written, dims), keepdim);
        }
        // A constant is emitted only where a call takes it: `sum(t)` and
        // `argmax(t)` lower to exactly the calls they always did.
        let dim = dim.map(|v| self.coerce(builder, v, cl_types::I64));
        match name {
            "sum" | "mean" => {
                let Some(dim) = dim else {
                    if keepdim.is_some() {
                        return Err(CodegenError::new(format!(
                            "{name}() takes `keepdim` only together with a `dim`"
                        )));
                    }
                    return self.compile_traced_call(
                        builder,
                        &format!("nsl_tensor_{name}"),
                        &[tensor],
                    );
                };
                let keep = self.keepdim_flag(builder, keepdim);
                // To the user `-1` is the last dim; to the dim kernels it is
                // the whole tensor. This also refuses a dim out of range.
                let dim =
                    self.compile_call_by_name(builder, "nsl_tensor_resolve_dim", &[tensor, dim])?;
                let kernel = if self.compile_options.determinism.enabled {
                    format!("nsl_tensor_reduce_{name}_deterministic")
                } else {
                    format!("nsl_tensor_{name}_dim")
                };
                self.compile_traced_call(builder, &kernel, &[tensor, dim, keep])
            }
            "max" | "min" | "reduce_max" => {
                let has_dim = self.int_const(builder, i64::from(dim.is_some()));
                let dim = dim.unwrap_or_else(|| self.int_const(builder, 0));
                let keep = self.keepdim_flag(builder, keepdim);
                let is_min = self.int_const(builder, i64::from(name == "min"));
                self.compile_traced_call(
                    builder,
                    "nsl_tensor_extreme",
                    &[tensor, dim, has_dim, keep, is_min],
                )
            }
            "argmax" | "argmin" => {
                // The function `argmax(x[, dim])` looks along the last dim
                // unless told otherwise; `x.argmax()` over the flattened
                // tensor, as in PyTorch.
                if name == "argmax" && !method && keepdim.is_none() {
                    let dim = dim.unwrap_or_else(|| self.int_const(builder, -1));
                    return self.compile_call_by_name(builder, "nsl_tensor_argmax", &[tensor, dim]);
                }
                let (dim, has_dim) = match dim {
                    Some(dim) => (dim, 1),
                    None if method => (self.int_const(builder, 0), 0),
                    None => (self.int_const(builder, -1), 1),
                };
                let has_dim = self.int_const(builder, has_dim);
                let keep = self.keepdim_flag(builder, keepdim);
                let is_min = self.int_const(builder, i64::from(name == "argmin"));
                self.compile_call_by_name(
                    builder,
                    "nsl_tensor_arg_extreme",
                    &[tensor, dim, has_dim, keep, is_min],
                )
            }
            _ => Err(CodegenError::new(format!("`{name}` is not a reduction"))),
        }
    }

    /// `dim`, when it is a list or a tuple of dims. A tuple that lives
    /// somewhere else is only read by the reduction.
    pub(crate) fn listed_dims(
        &self,
        state: &mut FuncState,
        dim: Option<ExprId>,
    ) -> Option<ExprId> {
        let dim = dim.filter(|&e| {
            matches!(
                self.node_type(self.arena.expr_id(e)).strip_borrow(),
                Type::List(_) | Type::Tuple(_)
            )
        })?;
        if is_place(&self.arena, dim) {
            Self::read_tuple(&self.arena, state, dim);
        }
        Some(dim)
    }

    /// `x.sum((0, 1))`: one reduction over every dim `dims`, a list or a
    /// tuple of ints, names.
    pub(crate) fn compile_reduction_over(
        &mut self,
        builder: &mut FunctionBuilder,
        name: &str,
        tensor: Value,
        (written, dims): (ExprId, Value),
        keepdim: Option<Value>,
    ) -> Result<Value, CodegenError> {
        let kind = match name {
            "sum" => 0,
            "mean" => 1,
            "max" | "reduce_max" => 2,
            "min" => 3,
            _ => {
                return Err(CodegenError::new(format!(
                    "`{name}` looks along one dim, so its dim must be an int"
                )))
            }
        };
        let keep = self.keepdim_flag(builder, keepdim);
        let kind = self.int_const(builder, kind);
        let exact = i64::from(self.compile_options.determinism.enabled);
        let exact = self.int_const(builder, exact);
        let result = self.compile_traced_call(
            builder,
            "nsl_tensor_reduce_dims",
            &[tensor, dims, keep, kind, exact],
        )?;
        // The runtime reads the dims and keeps nothing: what was made for
        // this call goes with it.
        if !is_place(&self.arena, written) && self.is_tuple(written) {
            self.compile_call_by_name(builder, "nsl_tuple_release", &[dims])?;
        } else {
            self.free_shape_literal(builder, written, dims)?;
        }
        Ok(result)
    }

    /// A reduction's `keepdim` argument as the kernels take it, false when not
    /// given. A bool is one byte holding 0 or 1.
    fn keepdim_flag(&mut self, builder: &mut FunctionBuilder, keepdim: Option<Value>) -> Value {
        match keepdim {
            Some(v) => self.coerce(builder, v, cl_types::I64),
            None => self.int_const(builder, 0),
        }
    }

    /// `tensor(data)`: a number, a list literal of them nested to any depth,
    /// or a list value.
    fn compile_tensor_from_data(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        call: ExprId,
        data: ExprId,
    ) -> Result<Value, CodegenError> {
        let dtype = i64::from(!self.creation_is_f64(call));
        let dtype = self.int_const(builder, dtype);
        let mut shape = Vec::new();
        let mut leaves = Vec::new();
        if self.literal_leaves(data, 0, &mut shape, &mut leaves) {
            let types: Vec<Type> = leaves
                .iter()
                .map(|&e| self.node_type(self.arena.expr_id(e)).strip_borrow().clone())
                .collect();
            let kind = if types.iter().any(is_float_type) {
                LEAF_FLOAT
            } else if !types.is_empty() && types.iter().all(|t| matches!(t, Type::Bool)) {
                LEAF_BOOL
            } else if types.is_empty() {
                LEAF_FLOAT
            } else {
                LEAF_INT
            };
            let values = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
            for leaf in leaves {
                let value = self.compile_nested_expr(builder, state, leaf)?;
                let as_type = if kind == LEAF_FLOAT {
                    cl_types::F64
                } else {
                    cl_types::I64
                };
                let value = self.coerce(builder, value, as_type);
                let value = self.to_slot(builder, value);
                self.compile_call_by_name(builder, "nsl_list_push", &[values, value])?;
            }
            let sizes = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
            for size in shape {
                let size = self.int_const(builder, size);
                self.compile_call_by_name(builder, "nsl_list_push", &[sizes, size])?;
            }
            let kind = self.int_const(builder, kind);
            let result = self.compile_call_by_name(
                builder,
                "nsl_tensor_from_values",
                &[values, sizes, kind, dtype],
            )?;
            self.compile_call_by_name(builder, "nsl_list_free", &[values])?;
            self.compile_call_by_name(builder, "nsl_list_free", &[sizes])?;
            return Ok(result);
        }

        let mut leaf = self.node_type(self.arena.expr_id(data)).strip_borrow().clone();
        let mut depth = 0;
        while let Type::List(elem) = leaf {
            leaf = elem.strip_borrow().clone();
            depth += 1;
        }
        let kind = if is_float_type(&leaf) {
            LEAF_FLOAT
        } else if is_int_type(&leaf) {
            LEAF_INT
        } else if matches!(leaf, Type::Bool) {
            LEAF_BOOL
        } else {
            return Err(CodegenError::new(
                "`tensor` takes numbers or nested lists of numbers; annotate the list's type \
                 if it holds numbers (for a tensor, use `x.clone()`)",
            ));
        };
        if depth == 0 {
            return Err(CodegenError::new(
                "`tensor` takes a number or a list of numbers",
            ));
        }
        let list = self.compile_nested_expr(builder, state, data)?;
        let depth = self.int_const(builder, depth);
        let kind = self.int_const(builder, kind);
        let result = self.compile_call_by_name(
            builder,
            "nsl_tensor_from_list",
            &[list, depth, kind, dtype],
        )?;
        self.free_shape_literal(builder, data, list)?;
        Ok(result)
    }

    /// The numbers of a list literal nested to any depth, in row-major order,
    /// and its shape. False when `data` is not numbers all the way down, so
    /// that its shape is only known at run time.
    fn literal_leaves(
        &self,
        data: ExprId,
        depth: usize,
        shape: &mut Vec<i64>,
        leaves: &mut Vec<ExprId>,
    ) -> bool {
        let ExprKind::ListLiteral(elements) = *self.arena.expr_kind(data) else {
            // A number at the bottom of the shape.
            leaves.push(data);
            return depth == shape.len() && is_number(self.node_type(self.arena.expr_id(data)));
        };
        let elements = self.arena.exprs(elements);
        let len = elements.len() as i64;
        match shape.get(depth) {
            None if leaves.is_empty() => shape.push(len),
            Some(&expected) if expected == len => {}
            _ => return false,
        }
        elements
            .iter()
            .all(|&e| self.literal_leaves(e, depth + 1, shape, leaves))
    }
}
