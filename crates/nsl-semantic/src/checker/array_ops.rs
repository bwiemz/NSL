//! The types of comparisons with tensors and of the array builtins and methods:
//! reductions with `dim` / `keepdim`, rounding, and construction.

use super::*;
use crate::array_args::{bind_array_args, is_array_builtin, is_array_constructor};

/// An integer literal, `-2` included.
fn literal_int(arena: &AstArena, e: ExprId) -> Option<i64> {
    match *arena.expr_kind(e) {
        ExprKind::IntLiteral(v) => Some(v),
        ExprKind::Paren(inner) => literal_int(arena, inner),
        ExprKind::UnaryOp {
            op: UnaryOp::Neg,
            operand,
        } => literal_int(arena, operand).and_then(i64::checked_neg),
        _ => None,
    }
}

fn unparen(arena: &AstArena, mut e: ExprId) -> ExprId {
    while let ExprKind::Paren(inner) = *arena.expr_kind(e) {
        e = inner;
    }
    e
}

/// Whether a value of type `ty` can name a dim.
fn is_dim_type(ty: &Type) -> bool {
    ty.is_indeterminate()
        || matches!(
            ty.strip_borrow(),
            Type::Int | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Uint8
        )
}

/// The shape a reduction over every dim in `dims` leaves.
fn reduced_shape_over(shape: &Shape, dims: &[i64], keepdim: bool) -> Result<Shape, i64> {
    let rank = shape.dims.len() as i64;
    let mut named = vec![false; shape.dims.len()];
    for &dim in dims {
        let d = if dim < 0 { dim + rank } else { dim };
        // Out of range is left to the runtime, which knows the rank.
        if d < 0 || d >= rank {
            return Ok(Shape::unknown());
        }
        if std::mem::replace(&mut named[d as usize], true) {
            return Err(dim);
        }
    }
    let left = shape.dims.iter().zip(named).filter_map(|(size, named)| match named {
        false => Some(size.clone()),
        true => keepdim.then_some(Dim::Concrete(1)),
    });
    Ok(Shape {
        dims: left.collect(),
    })
}

/// `keepdim`, when it is written out: a bool, or 0 / 1.
fn literal_flag(arena: &AstArena, e: ExprId) -> Option<bool> {
    match *arena.expr_kind(e) {
        ExprKind::BoolLiteral(b) => Some(b),
        _ => literal_int(arena, e).map(|v| v != 0),
    }
}

/// The dtype of values computed from a tensor of `dtype` that are not of its
/// kind (indices, masks of an integer tensor): f64 for f64, else f32.
fn float_companion(dtype: DType) -> DType {
    if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

/// The dtype `zeros_like` and `ones_like` make from a tensor of `dtype`, as the
/// runtime does: f64 stays f64, fp16 and bf16 are kept in host memory, and
/// anything else is f32. A device's fp16 or bf16 template also gets f32; where
/// the device is not known the dtype is left open.
fn like_dtype(dtype: DType, device: &Device) -> DType {
    match (dtype, device) {
        (DType::Fp16 | DType::Bf16, Device::Cpu) => dtype,
        (DType::Fp16 | DType::Bf16, Device::Unknown) | (DType::Unknown, _) => DType::Unknown,
        _ => float_companion(dtype),
    }
}

/// The shape a reduction leaves. `dim` is `None` when the call has none and
/// `Some(None)` when it is not a literal; unknown wherever it cannot be told.
fn reduced_shape(shape: &Shape, dim: Option<Option<i64>>, keepdim: Option<bool>) -> Shape {
    let rank = shape.dims.len() as i64;
    match (dim, keepdim) {
        (None, Some(true)) => Shape {
            dims: vec![Dim::Concrete(1); shape.dims.len()],
        },
        (Some(Some(d)), Some(keepdim)) => {
            let d = if d < 0 { d + rank } else { d };
            if d < 0 || d >= rank {
                return Shape::unknown();
            }
            let mut dims = shape.dims.clone();
            if keepdim {
                dims[d as usize] = Dim::Concrete(1);
            } else {
                dims.remove(d as usize);
            }
            Shape { dims }
        }
        _ => Shape::unknown(),
    }
}

impl<'a> TypeChecker<'a> {
    /// `a < b`, `a == b`, ... with a tensor on one side or both: a 0/1 tensor
    /// of the broadcast shape. `None` when the other side is neither a tensor
    /// nor a number.
    pub(crate) fn tensor_comparison(&mut self, lty: &Type, rty: &Type, span: Span) -> Option<Type> {
        let number = |t: &Type| {
            matches!(t, Type::Int | Type::Float | Type::Bool)
                || (!t.is_tensor() && dtype_rank(t).0 > 0)
        };
        let (shape, dtype, device) = match (lty.as_tensor_parts(), rty.as_tensor_parts()) {
            (Some((ls, ld, ldev)), Some((rs, rd, _))) => {
                match shapes::check_elementwise(ls, rs, span) {
                    Ok(shape) => (shape, wider_dtype(*ld, *rd), ldev),
                    Err(diag) => {
                        self.diagnostics.push(diag);
                        return Some(Type::Error);
                    }
                }
            }
            (Some((shape, dtype, device)), None) if number(rty) => (shape.clone(), *dtype, device),
            (None, Some((shape, dtype, device))) if number(lty) => (shape.clone(), *dtype, device),
            // Codegen takes an operand it has no type for to be a tensor, as
            // it does in `t * x`, so the result is a mask.
            (Some((_, dtype, device)), None) if rty.is_indeterminate() => {
                (Shape::unknown(), *dtype, device)
            }
            (None, Some((_, dtype, device))) if lty.is_indeterminate() => {
                (Shape::unknown(), *dtype, device)
            }
            _ => return None,
        };
        let dtype = match dtype {
            DType::F64 | DType::F32 | DType::Fp16 | DType::Bf16 | DType::Unknown => dtype,
            _ => DType::F32,
        };
        Some(Type::Tensor {
            shape,
            dtype,
            device,
        })
    }

    /// The type of a call of an array builtin, or `None` when the call is not
    /// one (`max` of two numbers, `sum` of a list).
    pub(crate) fn check_array_builtin(
        &mut self,
        name: &str,
        args: &[Arg],
        arg_types: &[Type],
        span: Span,
    ) -> Option<Type> {
        if !is_array_builtin(name, false) {
            return None;
        }
        // `argmax` and `argmin` take only a tensor, so an operand of unknown
        // type is one, and `keepdim` and `dim=none` mean what they do there.
        let of_a_tensor = arg_types.first().is_some_and(|ty| {
            ty.is_tensor() || (matches!(name, "argmax" | "argmin") && ty.is_indeterminate())
        });
        let always = is_array_constructor(name)
            || matches!(
                name,
                "zeros_like" | "ones_like" | "full_like" | "one_hot" | "cast_like" | "half_to_f32"
            );
        if !(always || of_a_tensor) {
            return None;
        }
        let bound = match self.bind_array_call(name, false, args, span) {
            Ok(bound) => bound,
            Err(error) => return Some(error),
        };
        let ty_of = |arg: &Arg| {
            args.iter()
                .position(|a| std::ptr::eq(a, arg))
                .map_or(Type::Unknown, |i| arg_types[i].clone())
        };
        let host = |shape: Shape| Type::Tensor {
            shape,
            dtype: DType::F32,
            device: Device::Cpu,
        };
        match name {
            "sum" | "mean" | "max" | "min" | "argmax" | "argmin" | "reduce_max" => {
                let input = ty_of(bound[0]?);
                let types: Vec<Type> = bound[1..]
                    .iter()
                    .map(|a| a.map_or(Type::Unknown, ty_of))
                    .collect();
                Some(self.reduction_type(name, &input, &bound[1..], &types, span))
            }
            "floor" | "ceil" | "round" => Some(ty_of(bound[0]?)),
            "tensor" => {
                let data = bound[0]?;
                let data_ty = ty_of(data);
                Some(self.tensor_from_data_type(data.value, &data_ty))
            }
            "zeros_like" | "ones_like" | "full_like" => {
                let input = ty_of(bound[0]?);
                let Some((shape, dtype, device)) = input.as_tensor_parts() else {
                    return Some(self.needs_a_tensor(name, &input, span));
                };
                let dtype = if name == "full_like" {
                    *dtype
                } else {
                    like_dtype(*dtype, &device)
                };
                Some(Type::Tensor {
                    shape: shape.clone(),
                    dtype,
                    device,
                })
            }
            "cast_like" | "half_to_f32" => {
                let input = ty_of(bound[0]?);
                let like = match name {
                    "cast_like" => Some(ty_of(bound[1]?)),
                    _ => None,
                };
                // An operand of unknown type is taken to be a tensor.
                let (shape, dtype, device) = match input.as_tensor_parts() {
                    Some((shape, dtype, device)) => (shape.clone(), *dtype, device),
                    None if input.is_indeterminate() => {
                        (Shape::unknown(), DType::Unknown, Device::Unknown)
                    }
                    None => return Some(self.needs_a_tensor(name, &input, span)),
                };
                let dtype = match like {
                    Some(like) => match like.as_tensor_parts() {
                        Some((_, dtype, _)) => *dtype,
                        None if like.is_indeterminate() => DType::Unknown,
                        None => return Some(self.needs_a_tensor(name, &like, span)),
                    },
                    None if matches!(dtype, DType::Fp16 | DType::Bf16) => DType::F32,
                    None => dtype,
                };
                Some(Type::Tensor {
                    shape,
                    dtype,
                    device,
                })
            }
            "one_hot" => {
                let input = ty_of(bound[0]?);
                let classes = bound[1]?;
                self.refuse_float_where_int("num_classes", classes.value, &ty_of(classes));
                let Some((shape, _, device)) = input.as_tensor_parts() else {
                    return Some(self.needs_a_tensor(name, &input, span));
                };
                let shape = match literal_int(self.arena, classes.value) {
                    Some(c) if !shape.dims.is_empty() => {
                        let mut dims = shape.dims.clone();
                        dims.push(Dim::Concrete(c));
                        Shape { dims }
                    }
                    _ => Shape::unknown(),
                };
                Some(Type::Tensor {
                    shape,
                    dtype: DType::F32,
                    device,
                })
            }
            "randint" => {
                for bound_arg in [bound[0], bound[1]].into_iter().flatten() {
                    self.refuse_float_where_int(
                        "a randint bound",
                        bound_arg.value,
                        &ty_of(bound_arg),
                    );
                }
                let shape = bound[2]?;
                let ty = ty_of(shape);
                if !(ty.is_indeterminate() || matches!(ty, Type::List(_))) {
                    let message = format!(
                        "`randint` takes its shape as a list of ints, not {}",
                        self.describe(&ty)
                    );
                    self.diagnostics.push(
                        Diagnostic::error(message)
                            .with_label(self.arena.expr_span(shape.value), "as in `randint(0, 10, [4])`"),
                    );
                    return Some(Type::Error);
                }
                let size = std::slice::from_ref(shape);
                self.check_shape_list_dims("randint", size, self.arena.expr_span(shape.value));
                Some(host(self.extract_shape_from_args(size)))
            }
            "randperm" | "eye" => {
                let mut dims = Vec::new();
                for arg in bound.iter().flatten() {
                    self.refuse_float_where_int(&format!("a {name} size"), arg.value, &ty_of(arg));
                    dims.extend(literal_int(self.arena, arg.value).map(Dim::Concrete));
                }
                if name == "eye" && dims.len() == 1 && bound[1].is_none() {
                    dims.push(dims[0].clone());
                }
                let rank = if name == "eye" { 2 } else { 1 };
                Some(host(if dims.len() == rank {
                    Shape { dims }
                } else {
                    Shape::unknown()
                }))
            }
            "linspace" => {
                let steps = bound[2]?;
                self.refuse_float_where_int(
                    "the number of linspace points",
                    steps.value,
                    &ty_of(steps),
                );
                let shape = literal_int(self.arena, steps.value).map_or_else(Shape::unknown, |n| Shape {
                    dims: vec![Dim::Concrete(n)],
                });
                Some(host(shape))
            }
            _ => None,
        }
    }

    /// The type of `x.sum(..)`, `x.max(..)`, `x.floor()` and the like on a
    /// tensor, or `None` for any other method.
    pub(crate) fn check_array_method(
        &mut self,
        receiver: &Type,
        method: &str,
        args: &[Arg],
        arg_types: &[Type],
        span: Span,
    ) -> Option<Type> {
        if !is_array_builtin(method, true) {
            return None;
        }
        let bound = match self.bind_array_call(method, true, args, span) {
            Ok(bound) => bound,
            Err(error) => return Some(error),
        };
        if matches!(method, "floor" | "ceil" | "round") {
            return Some(receiver.clone());
        }
        let types: Vec<Type> = bound
            .iter()
            .map(|slot| {
                slot.and_then(|arg| args.iter().position(|a| std::ptr::eq(a, arg)))
                    .map_or(Type::Unknown, |i| arg_types[i].clone())
            })
            .collect();
        Some(self.reduction_type(method, receiver, &bound, &types, span))
    }

    fn bind_array_call<'x>(
        &mut self,
        name: &str,
        method: bool,
        args: &'x [Arg],
        span: Span,
    ) -> Result<Vec<Option<&'x Arg>>, Type> {
        let interner = &*self.interner;
        let bound = bind_array_args(name, method, args, |s| interner.resolve(s.0).unwrap_or(""));
        bound.map_err(|(message, at)| {
            let span = at.map_or(span, |i| args[i].span);
            self.diagnostics
                .push(Diagnostic::error(message).with_label(span, "in this call"));
            Type::Error
        })
    }

    fn needs_a_tensor(&mut self, name: &str, got: &Type, span: Span) -> Type {
        if got.is_indeterminate() {
            return Type::Unknown;
        }
        let described = self.describe(got);
        self.diagnostics.push(
            Diagnostic::error(format!("`{name}` takes a tensor, not {described}"))
                .with_label(span, "`tensor(..)` makes one from a number or a list"),
        );
        Type::Error
    }

    /// `rest` is the bound `dim` and `keepdim`, `types` their types.
    fn reduction_type(
        &mut self,
        name: &str,
        input: &Type,
        rest: &[Option<&Arg>],
        types: &[Type],
        span: Span,
    ) -> Type {
        // `dim=none` is no dim at all.
        let dim = rest
            .first()
            .copied()
            .flatten()
            .filter(|arg| !matches!(*self.arena.expr_kind(unparen(self.arena, arg.value)), ExprKind::NoneLiteral));
        let keepdim = rest.get(1).copied().flatten();
        if let Some(arg) = keepdim {
            self.refuse_tensor_where_number(&format!("{name}() argument"), arg.value, &types[1]);
        }
        let listed = match dim.map(|arg| self.listed_dims(name, arg, &types[0])) {
            Some(Err(error)) => return error,
            Some(Ok(listed)) => listed,
            None => None,
        };
        if let (Some(arg), None) = (dim, &listed) {
            if types[0].is_tensor() {
                // `max(a, b)` of two tensors is asked for by name elsewhere.
                if matches!(name, "max" | "min") {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "`{name}`: the dim must be an int, not a tensor"
                        ))
                        .with_label(arg.span, "to bound each element of a tensor, use `clamp`"),
                    );
                } else {
                    self.refuse_tensor_where_number(
                        &format!("{name}() argument"),
                        arg.value,
                        &types[0],
                    );
                }
                return Type::Error;
            }
            // `max(t, 0.0)` is meant as NumPy's `maximum`, not as a reduction.
            if matches!(name, "max" | "min") && is_float_scalar(&types[0]) {
                self.diagnostics.push(
                    Diagnostic::error(format!("`{name}`: the dim must be an int, not a float"))
                        .with_label(arg.span, "to bound each element by a number, use `clamp`"),
                );
                return Type::Error;
            }
            self.refuse_float_where_int(&format!("the {name} dim"), arg.value, &types[0]);
        }
        let Some((shape, dtype, device)) = input.as_tensor_parts() else {
            // `argmax` and `argmin` take only a tensor, so an operand of
            // unknown type is one and the result is one. Left untyped, it
            // was printed, compared and converted as the tensor's handle.
            if input.is_indeterminate() && matches!(name, "argmax" | "argmin") {
                return Type::Tensor {
                    shape: Shape::unknown(),
                    dtype: DType::Unknown,
                    device: Device::Unknown,
                };
            }
            return self.needs_a_tensor(name, input, span);
        };
        let keep = match keepdim {
            None => Some(false),
            Some(arg) => literal_flag(self.arena, arg.value),
        };
        let dtype = if matches!(name, "argmax" | "argmin") {
            float_companion(*dtype)
        } else {
            *dtype
        };
        // `argmax(x)` without a dim looks along the last one, as it always has.
        let shape = if let Some(listed) = listed {
            match (listed, keep) {
                (Some(dims), Some(keep)) => match reduced_shape_over(shape, &dims, keep) {
                    Ok(shape) => shape,
                    Err(twice) => {
                        let message = format!("`{name}`: dim {twice} is listed twice");
                        self.diagnostics
                            .push(Diagnostic::error(message).with_label(span, "in this call"));
                        return Type::Error;
                    }
                },
                _ => Shape::unknown(),
            }
        } else if matches!(name, "argmax" | "argmin") && dim.is_none() {
            Shape::unknown()
        } else {
            reduced_shape(shape, dim.map(|a| literal_int(self.arena, a.value)), keep)
        };
        Type::Tensor {
            shape,
            dtype,
            device,
        }
    }

    /// A `dim` given as a list or a tuple of ints: the ints, where all are
    /// written out. `Ok(None)` for any other dim, `Err` once reported.
    fn listed_dims(
        &mut self,
        name: &str,
        arg: &Arg,
        ty: &Type,
    ) -> Result<Option<Option<Vec<i64>>>, Type> {
        let arg_span = self.arena.expr_span(arg.value);
        let items: Vec<&Type> = match ty.strip_borrow() {
            Type::Tuple(items) => items.iter().collect(),
            Type::List(item) => vec![item.as_ref()],
            Type::Str | Type::Dict(..) => {
                let message = format!(
                    "`{name}`: the dim must be an int, not {}",
                    self.describe(ty)
                );
                self.diagnostics
                    .push(Diagnostic::error(message).with_label(arg_span, "here"));
                return Err(Type::Error);
            }
            _ => return Ok(None),
        };
        let written = match *self.arena.expr_kind(unparen(self.arena, arg.value)) {
            ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items) => {
                Some(self.arena.exprs(items))
            }
            _ => None,
        };
        let problem = if matches!(name, "argmax" | "argmin") {
            Some("looks along one dim, so its dim must be an int")
        } else if written.is_some_and(|items| items.is_empty()) {
            Some("was given an empty list of dims: leave the dim out to reduce every element")
        } else if !items.iter().all(|t| is_dim_type(t)) {
            Some("takes dims that are ints")
        } else {
            None
        };
        if let Some(problem) = problem {
            self.diagnostics.push(
                Diagnostic::error(format!("`{name}` {problem}"))
                    .with_label(arg_span, "here"),
            );
            return Err(Type::Error);
        }
        Ok(Some(written.and_then(|items| {
            items
                .iter()
                .map(|&e| literal_int(self.arena, e))
                .collect::<Option<Vec<_>>>()
        })))
    }

    /// The type of `tensor(data)`, with the shape of a literal `data`.
    fn tensor_from_data_type(&mut self, data: ExprId, data_ty: &Type) -> Type {
        let mut shape = Vec::new();
        let literal = self.literal_tensor_shape(data, 0, &mut shape);
        if literal == Some(false) {
            return Type::Error;
        }
        if literal.is_none() {
            let mut leaf = data_ty;
            while let Type::List(elem) = leaf {
                leaf = elem;
            }
            let number = matches!(leaf, Type::Int | Type::Float | Type::Bool)
                || (!leaf.is_tensor() && dtype_rank(leaf).0 > 0);
            if !number && !matches!(data_ty, Type::Error) {
                let message = if data_ty.is_tensor() {
                    "`tensor` of a tensor: use `x.clone()` for a copy".to_string()
                } else if leaf.is_indeterminate() {
                    "`tensor` needs to know what the list holds: annotate it, as in \
                     `let xs: list[float]`"
                        .to_string()
                } else {
                    format!(
                        "`tensor` takes numbers or nested lists of numbers, not {}",
                        self.describe(data_ty)
                    )
                };
                self.diagnostics.push(
                    Diagnostic::error(message)
                        .with_label(self.arena.expr_span(data), "in this `tensor` call"),
                );
                return Type::Error;
            }
            shape.clear();
        }
        Type::Tensor {
            shape: Shape {
                dims: shape.into_iter().map(Dim::Concrete).collect(),
            },
            dtype: DType::F32,
            device: Device::Cpu,
        }
    }

    /// Walk a list literal into `shape`. `Some(true)` when it is literal all
    /// the way down with numbers at the bottom, `None` when its shape is only
    /// known at run time, `Some(false)` when it was reported as wrong.
    fn literal_tensor_shape(
        &mut self,
        data: ExprId,
        depth: usize,
        shape: &mut Vec<i64>,
    ) -> Option<bool> {
        let data_span = self.arena.expr_span(data);
        let ExprKind::ListLiteral(elements) = *self.arena.expr_kind(data) else {
            let ty = self
                .type_map
                .get(&self.arena.expr_id(data))
                .cloned()
                .unwrap_or(Type::Unknown);
            let number = matches!(ty, Type::Int | Type::Float | Type::Bool)
                || (!ty.is_tensor() && dtype_rank(&ty).0 > 0);
            return number.then_some(true);
        };
        let elements = self.arena.exprs(elements);
        let len = elements.len() as i64;
        match shape.get(depth) {
            None => shape.push(len),
            Some(&expected) if expected != len => {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "`tensor`: the nested list is ragged: lists of {expected} and of {len} \
                         elements at the same depth"
                    ))
                    .with_label(data_span, "this one differs"),
                );
                return Some(false);
            }
            Some(_) => {}
        }
        let nested = elements
            .first()
            .is_some_and(|&e| matches!(self.arena.expr_kind(e), ExprKind::ListLiteral(_)));
        if elements
            .iter()
            .any(|&e| matches!(self.arena.expr_kind(e), ExprKind::ListLiteral(_)) != nested)
        {
            // `[row, [1.0, 2.0]]`: lists held in values beside literals.
            return None;
        }
        for &element in elements {
            match self.literal_tensor_shape(element, depth + 1, shape) {
                Some(true) => {}
                other => return other,
            }
        }
        // Numbers at one depth and lists at another.
        if !nested && shape.len() > depth + 1 {
            self.diagnostics.push(
                Diagnostic::error("`tensor`: the nested list is ragged: numbers beside lists")
                    .with_label(data_span, "this one differs"),
            );
            return Some(false);
        }
        Some(true)
    }
}
