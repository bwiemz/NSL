//! Rules for comparing values and for what lists, tuples and dicts hold.
//!
//! A container slot does not record what it stores, so its static type is
//! all the generated code has to go on. These rules keep that type true.

use super::*;
use nsl_ast::expr::SubscriptKind;
use nsl_ast::operator::{AssignOp, UnaryOp};

/// Types that compare with one another.
#[derive(PartialEq)]
enum Family {
    Number,
    Text,
    Tensor,
    List,
    Tuple,
    Dict,
    Enum(Symbol),
    Other,
}

fn family(ty: &Type) -> Family {
    match ty.strip_borrow() {
        Type::Bool => Family::Number,
        Type::Str => Family::Text,
        Type::List(_) => Family::List,
        Type::Tuple(_) => Family::Tuple,
        Type::Dict(..) => Family::Dict,
        Type::Enum { name, .. } => Family::Enum(*name),
        t if dtype_rank(t).0 > 0 => Family::Number,
        t if t.is_tensor() => Family::Tensor,
        _ => Family::Other,
    }
}

/// Can a `value` be stored where `slot` is held? Tensors of any shape and
/// dtype can: a slot holds the handle, not the elements.
fn fits(value: &Type, slot: &Type) -> bool {
    match (value.strip_borrow(), slot.strip_borrow()) {
        (Type::Tuple(values), Type::Tuple(slots)) => {
            values.len() == slots.len() && values.iter().zip(slots).all(|(v, s)| reads_as(v, s))
        }
        (Type::List(value), Type::List(slot)) => reads_as(value, slot),
        (Type::Dict(_, value), Type::Dict(_, slot)) => reads_as(value, slot),
        _ => (value.is_tensor() && slot.is_tensor()) || is_assignable(value, slot),
    }
}

/// Can a slot already holding a `stored` be read as a `wanted`? An int fits a
/// float, but only by conversion: its bits, read as a float, are another number.
fn reads_as(stored: &Type, wanted: &Type) -> bool {
    fits(stored, wanted) && (dtype_rank(stored).0, dtype_rank(wanted).0) != (1, 2)
}

/// Do a tuple's elements need different types to be read back? Code that
/// walks a tuple reads every element as the first one's type.
fn is_mixed(elems: &[Type]) -> bool {
    elems
        .first()
        .is_some_and(|first| elems.iter().any(|e| family(e) != family(first) || !reads_as(e, first)))
}

/// The type that holds both an `a` and a `b`, ints becoming floats where they
/// meet, also inside containers. An empty container takes the other's type.
fn join(a: &Type, b: &Type) -> Option<Type> {
    let inner = |a: &Type, b: &Type| match (a.is_indeterminate(), b.is_indeterminate()) {
        (true, _) => Some(b.clone()),
        (_, true) => Some(a.clone()),
        _ => join(a, b),
    };
    match (a.strip_borrow(), b.strip_borrow()) {
        (Type::List(x), Type::List(y)) => Some(Type::List(Box::new(inner(x, y)?))),
        (Type::Dict(k, x), Type::Dict(l, y)) => {
            Some(Type::Dict(Box::new(inner(k, l)?), Box::new(inner(x, y)?)))
        }
        (Type::Tuple(xs), Type::Tuple(ys)) if xs.len() == ys.len() => {
            xs.iter().zip(ys).map(|(x, y)| inner(x, y)).collect::<Option<_>>().map(Type::Tuple)
        }
        // Neither shape describes both.
        (
            Type::Tensor { shape: s, dtype: d, device },
            Type::Tensor { shape: t, dtype: e, .. },
        ) if (s, d) != (t, e) => Some(Type::Tensor {
            shape: if s == t { s.clone() } else { Shape::unknown() },
            dtype: if d == e { *d } else { DType::Unknown },
            device: device.clone(),
        }),
        _ if fits(b, a) => Some(a.clone()),
        _ if fits(a, b) => Some(b.clone()),
        _ => None,
    }
}

/// Is a float stored in a slot of `ty`, at any depth?
fn holds_float(ty: &Type) -> bool {
    match ty.strip_borrow() {
        Type::List(elem) | Type::Dict(_, elem) => holds_float(elem),
        Type::Tuple(elems) => elems.iter().any(holds_float),
        ty => is_float_scalar(ty),
    }
}

/// The type of each element of a list, or of a tuple whose places agree.
pub(super) fn sequence_element(ty: &Type) -> Option<Type> {
    match ty.strip_borrow() {
        Type::List(elem) => Some(elem.as_ref().clone()),
        Type::Tuple(items) if !is_mixed(items) => items.first().cloned(),
        _ => None,
    }
}

/// Whether the runtime can order two values of this type. It compared dicts
/// and structs by their addresses. A tensor is ordered by its one number, or
/// stops the program.
fn orderable(ty: &Type) -> bool {
    match ty.strip_borrow() {
        Type::List(item) => orderable(item),
        Type::Tuple(items) => items.iter().all(orderable),
        Type::Dict(..)
        | Type::Struct { .. }
        | Type::Model { .. }
        | Type::Module { .. }
        | Type::Function { .. }
        | Type::FixedModelArray { .. }
        | Type::FixedTensorArray { .. }
        | Type::QuantizedTensor
        | Type::NoneType
        | Type::Optional(_)
        | Type::Void => false,
        _ => true,
    }
}

/// `[]` or `{}`.
pub(super) fn is_empty_container(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::ListLiteral(items) => items.is_empty(),
        ExprKind::DictLiteral(entries) => entries.is_empty(),
        ExprKind::Paren(inner) => is_empty_container(inner),
        _ => false,
    }
}

/// Whether a `match` arm's pattern compares its subject with strs alone.
pub(super) fn matches_strs_only(pattern: &Pattern) -> bool {
    match &pattern.kind {
        PatternKind::Wildcard => true,
        PatternKind::Literal(literal) => matches!(literal.kind, ExprKind::StringLiteral(_)),
        PatternKind::Or(alternatives) => alternatives.iter().all(matches_strs_only),
        _ => false,
    }
}

/// `ty` as a `let` can annotate it, if it is made of numbers, bools, strs,
/// lists and dicts alone. Tensors are left out: annotating a dict of them
/// changes whether a write through a read reaches the dict.
fn annotation(ty: &Type) -> Option<String> {
    Some(match ty {
        Type::List(elem) => format!("List<{}>", annotation(elem)?),
        Type::Dict(key, elem) if **key == Type::Str => format!("Dict<str, {}>", annotation(elem)?),
        Type::Int | Type::Int32 | Type::Int64 | Type::Float | Type::F32 | Type::F64 => display_type(ty),
        Type::Bool | Type::Str => display_type(ty),
        _ => return None,
    })
}

/// A read of a `[]` or `{}` that has no element type yet: where it is, and the
/// element types generated code gets right there all the same.
pub(crate) type UntypedRead = (Span, fn(&Type) -> bool);

/// A warning to annotate a `[]` or `{}`, given only if the module still
/// checks with the annotation: see [`TypeChecker::note_element_read`].
pub(crate) struct LateType {
    /// The span of the name the `let` binds.
    pub def: Span,
    pub ty: Type,
    pub warning: Diagnostic,
}

fn int_literal(expr: &Expr) -> Option<i64> {
    match &expr.kind {
        ExprKind::IntLiteral(n) => Some(*n),
        ExprKind::UnaryOp { op: UnaryOp::Neg, operand } => int_literal(operand).map(|n| -n),
        ExprKind::Paren(inner) => int_literal(inner),
        _ => None,
    }
}

impl TypeChecker<'_> {
    pub(crate) fn error(&mut self, message: impl Into<String>, span: Span, label: impl Into<String>) {
        self.diagnostics.push(Diagnostic::error(message.into()).with_label(span, label.into()));
    }

    /// `ty` as an error message names it.
    pub(crate) fn describe(&self, ty: &Type) -> String {
        match ty {
            Type::Struct { name, .. } | Type::Enum { name, .. } | Type::Model { name, .. } => {
                self.resolve_name(*name)
            }
            Type::List(elem) => format!("list<{}>", self.describe(elem)),
            _ => display_type(ty),
        }
    }

    /// Refuse a comparison that has no meaning. Values of unrelated types
    /// were compared by their bits, a struct by its address.
    pub(crate) fn check_comparable(&mut self, lty: &Type, op: BinOp, rty: &Type, span: Span) {
        let none = |t: &Type| matches!(t, Type::NoneType | Type::Optional(_));
        if none(lty) || none(rty) {
            return;
        }
        let (l, r) = (family(lty), family(rty));
        let ordering = !matches!(op, BinOp::Eq | BinOp::NotEq);
        let ok = match (&l, &r) {
            (Family::Tensor, _) | (_, Family::Tensor) => {
                self.error(
                    format!("`{}` cannot compare tensors", super::ops::binop_symbol(op)),
                    span,
                    "take a number first: `t.item()` for a tensor of one element",
                );
                return;
            }
            (Family::Other, _) => false,
            (Family::Number | Family::Text, _) => l == r,
            _ => l == r && !ordering && (is_assignable(lty, rty) || is_assignable(rty, lty)),
        };
        if !ok {
            self.error(
                format!(
                    "`{}` cannot compare {} and {}",
                    super::ops::binop_symbol(op),
                    self.describe(lty),
                    self.describe(rty)
                ),
                span,
                if l == Family::Other && l == r {
                    "compare the fields that matter"
                } else if l == r && ordering {
                    "these have no order"
                } else {
                    "different types"
                },
            );
        }
    }

    pub(crate) fn check_membership(&mut self, needle: &Type, haystack: &Type, span: Span) {
        if let Type::Tuple(elems) = haystack.strip_borrow()
            && is_mixed(elems)
        {
            self.error(
                format!("`in` cannot search {}: its elements have different types", self.describe(haystack)),
                span,
                "compare with the elements one by one",
            );
            return;
        }
        let ok = match haystack.strip_borrow() {
            Type::Str | Type::Dict(..) => matches!(needle, Type::Str),
            Type::List(elem) => fits(needle, elem),
            Type::Tuple(elems) => elems.iter().all(|e| fits(needle, e)),
            _ => false,
        };
        if !ok {
            self.error(
                format!("`in` cannot look for {} in {}", self.describe(needle), self.describe(haystack)),
                span,
                "a list holds elements of its type; a str contains strs; a dict has str keys",
            );
        }
    }

    /// The arguments of a str method. The runtime reads each as what the
    /// method takes, so another count was a compiler crash and another type a
    /// segfault.
    pub(crate) fn check_str_method(
        &mut self,
        method: &str,
        args: &[Arg],
        types: &[Type],
        span: Span,
    ) {
        #[derive(Clone, Copy)]
        enum Takes {
            Str,
            /// A str, or `none` for white space.
            Space,
            Int,
            Strs,
        }
        let (params, required): (&[(&str, Takes)], usize) = match method {
            "upper" | "lower" => (&[], 0),
            "strip" => (&[("chars", Takes::Space)], 0),
            "split" => (&[("sep", Takes::Space), ("maxsplit", Takes::Int)], 0),
            "replace" => (&[("old", Takes::Str), ("new", Takes::Str)], 2),
            "join" => (&[("parts", Takes::Strs)], 1),
            "find" | "contains" => (&[("sub", Takes::Str)], 1),
            "startswith" => (&[("prefix", Takes::Str)], 1),
            "endswith" => (&[("suffix", Takes::Str)], 1),
            _ => return,
        };
        // Which parameter each argument is for.
        let mut filled = vec![false; params.len()];
        for (i, (arg, ty)) in args.iter().zip(types).enumerate() {
            let slot = match arg.name {
                // Only `split` takes its arguments by name.
                Some(name) if method == "split" => {
                    let name = self.resolve_name(name);
                    params.iter().position(|(param, _)| *param == name)
                }
                Some(_) => None,
                None => (i < params.len()).then_some(i),
            };
            let Some(slot) = slot.filter(|&slot| !filled[slot]) else {
                let takes = match params.len() {
                    0 => "no arguments".to_string(),
                    1 => "one argument, by position".to_string(),
                    _ => format!(
                        "`{}`",
                        params.iter().map(|(p, _)| *p).collect::<Vec<_>>().join("` and `")
                    ),
                };
                self.error(
                    format!("str.{method}() takes {takes}"),
                    arg.span,
                    "this argument is not one of them",
                );
                return;
            };
            filled[slot] = true;
            let ty = ty.strip_borrow();
            let text = |t: &Type| t.is_indeterminate() || matches!(t, Type::Str);
            let (ok, wanted) = match params[slot].1 {
                Takes::Str => (text(ty) || matches!(ty, Type::Optional(t) if text(t)), "a str"),
                Takes::Space => (
                    text(ty)
                        || matches!(ty, Type::NoneType)
                        || matches!(ty, Type::Optional(t) if text(t)),
                    "a str or none",
                ),
                Takes::Int => (ty.is_indeterminate() || matches!(ty, Type::Int), "an int"),
                Takes::Strs => (
                    ty.is_indeterminate()
                        || matches!(ty, Type::List(item) if text(item))
                        || matches!(ty, Type::Tuple(items) if items.iter().all(text)),
                    "a list of strs",
                ),
            };
            if !ok {
                let got = self.describe(ty);
                self.error(
                    format!("str.{method}() takes {wanted}, not {got}"),
                    arg.value.span,
                    "here",
                );
            }
        }
        if filled.iter().take(required).any(|&given| !given) {
            let s = if required == 1 { "" } else { "s" };
            self.error(
                format!("str.{method}() takes {required} argument{s}"),
                span,
                "too few here",
            );
        }
    }

    /// The runtime's dicts are keyed by strs: any other key was read as the
    /// address of one.
    pub(crate) fn refuse_non_str_key(&mut self, ty: &Type, span: Span) {
        let str_key = match ty.strip_borrow() {
            Type::Str => true,
            Type::Optional(inner) => matches!(**inner, Type::Str),
            other => other.is_indeterminate(),
        };
        if !str_key {
            self.error(
                format!("a dict key must be a str, not {}", self.describe(ty)),
                span,
                "`str(x)` makes one",
            );
        }
    }

    /// `target op= value` is `target = target op value`, so the result must
    /// be something the target can hold.
    pub(crate) fn check_compound_assign(
        &mut self,
        target: &Type,
        op: AssignOp,
        value: &Type,
        span: Span,
    ) {
        let Some(bin) = op.binary() else { return };
        if target.is_indeterminate() || value.is_indeterminate() {
            return;
        }
        let result = self.check_arithmetic(target, value, bin, span);
        if target.is_tensor() || is_assignable(&result, target) {
            return;
        }
        self.error(
            format!(
                "`{}=` gives {}, but the target is {}",
                super::ops::binop_symbol(bin),
                self.describe(&result),
                self.describe(target)
            ),
            span,
            if bin == BinOp::Div {
                "`/` is true division; use `//=` for integer division"
            } else {
                "convert the value, or declare the target with the wider type"
            },
        );
    }

    /// A `let` in an `if` or loop body assigns the function's variable of
    /// that name when there is one, so it must keep that variable's type:
    /// code after the block still reads it.
    pub(crate) fn refuse_retyping_outer(&mut self, name: Symbol, ty: &Type, span: Span) {
        let Some(outer) = self.scopes.enclosing_local(self.current_scope, name) else { return };
        let outer = outer.ty.clone();
        if outer.is_indeterminate()
            || ty.is_indeterminate()
            || (fits(ty, &outer) && fits(&outer, ty))
        {
            return;
        }
        let name = self.resolve_name(name);
        self.error(
            format!(
                "`{name}` is {} outside this block and cannot become {} in it",
                self.describe(&outer),
                self.describe(ty)
            ),
            span,
            "use another name",
        );
    }

    /// [`Self::refuse_retyping_outer`] for every name an unpacking `let` has
    /// just bound.
    pub(crate) fn refuse_retyping_by_pattern(&mut self, pattern: &Pattern) {
        for (name, ty, span) in self.bound_by(pattern) {
            self.refuse_retyping_outer(name, &ty, span);
        }
    }

    /// The names `pattern` has just bound in the current scope.
    fn bound_by(&self, pattern: &Pattern) -> Vec<(Symbol, Type, Span)> {
        match &pattern.kind {
            PatternKind::Ident(name) | PatternKind::Rest(Some(name)) => self
                .scopes
                .lookup(self.current_scope, *name)
                .map(|(_, info)| (*name, info.ty.clone(), pattern.span))
                .into_iter()
                .collect(),
            PatternKind::Tuple(parts) | PatternKind::List(parts) => {
                parts.iter().flat_map(|part| self.bound_by(part)).collect()
            }
            _ => Vec::new(),
        }
    }

    /// A `for` or `while let` leaves what it bound in the function's variable
    /// of that name (a `match` arm and a comprehension do not). Where that is
    /// a value of another type, the variable cannot be used afterwards; inside
    /// an enclosing loop, or a train body that runs again, whose next turn
    /// could use it, the loop itself is refused. Call with the loop's scope
    /// current, its pattern declared.
    pub(crate) fn note_retyping_by_loop(&mut self, pattern: &Pattern) {
        let function = self.scopes.enclosing_function(self.current_scope);
        // The blocks around the loop, innermost first, then what holds them.
        let mut around = Vec::new();
        let mut scope = self.scopes.parent(self.current_scope);
        while let Some(s) = scope {
            around.push(s);
            if !matches!(self.scopes.kind(s), ScopeKind::Block | ScopeKind::Loop) {
                break;
            }
            scope = self.scopes.parent(s);
        }
        let nested = around.iter().any(|&s| self.scopes.kind(s) == ScopeKind::Loop);
        // The innermost of them that runs again, a `step`, `eval` or callback body.
        let repeating = around.iter().position(|s| self.repeating_scopes.contains(s));
        for (name, ty, span) in self.bound_by(pattern) {
            // A `let` in a nested block writes the variable an outer one
            // declared, so what the loop leaves is read through any of them.
            let mut changed = Vec::new();
            for (depth, &s) in around.iter().enumerate() {
                let Some((declared_in, info)) = self.scopes.lookup(s, name) else { break };
                if declared_in != s || info.is_builtin {
                    continue;
                }
                let outer = &info.ty;
                // An element of unknown type may be anything, a tensor handle
                // included, which only a tensor's name can take.
                let unknown = ty == Type::Unknown && !outer.is_indeterminate() && !outer.is_tensor();
                let same = outer.is_indeterminate()
                    || ty.is_indeterminate()
                    || (fits(&ty, outer) && fits(outer, &ty));
                if !same || unknown {
                    changed.push((depth, s, outer.clone(), unknown));
                }
                // The loop cannot reach past a variable of its own.
                if self.own_bindings.contains(&(s, name)) {
                    break;
                }
            }
            let Some((_, _, outer, unknown)) = changed.first() else { continue };
            // Declared outside a body that runs again: its next run could use it.
            let between_runs = !nested
                && repeating.is_some_and(|body| changed.iter().any(|&(depth, ..)| depth > body));
            if nested || between_runs {
                let now = if *unknown { "a value of unknown type".to_string() } else { self.describe(&ty) };
                self.error(
                    format!(
                        "`{}` is {} outside this loop and cannot become {now} in it: {}",
                        self.resolve_name(name),
                        self.describe(outer),
                        if between_runs {
                            "the body around the loop runs again and could use it"
                        } else {
                            "an enclosing loop could use it again"
                        },
                    ),
                    span,
                    "use another name",
                );
                continue;
            }
            for (_, declared_in, ..) in changed {
                let retype = LoopRetype { function, ty: ty.clone(), at: span, around: around.clone() };
                self.retyped_by_loop.insert((declared_in, name), retype);
            }
        }
    }

    /// `name`, declared in `scope`, is being used: see
    /// [`Self::note_retyping_by_loop`].
    pub(crate) fn refuse_retyped_use(&mut self, scope: ScopeId, name: Symbol, was: &Type, span: Span) {
        let Some(retype) = self.retyped_by_loop.get(&(scope, name)) else { return };
        // A function reading a module's variable of that name is unaffected.
        if retype.function != self.scopes.enclosing_function(self.current_scope) {
            return;
        }
        let now = match &retype.ty {
            Type::Unknown => "of unknown type".to_string(),
            ty => self.describe(ty),
        };
        let at = retype.at;
        let name_text = self.resolve_name(name);
        self.diagnostics.push(
            Diagnostic::error(format!(
                "`{name_text}` cannot be used here: the loop above reused it for a value {now}, \
                 and it does not get its {} back",
                self.describe(was)
            ))
            .with_label(span, "used after the loop")
            .with_label(at, "give the loop variable another name"),
        );
        // Once per variable.
        self.retyped_by_loop.remove(&(scope, name));
    }

    /// The type of one element of `ty` in a `for` loop or comprehension.
    pub(crate) fn iterated_type(&mut self, ty: &Type, span: Span) -> Type {
        match ty.strip_borrow() {
            Type::List(elem) => elem.as_ref().clone(),
            Type::Dict(key, _) => key.as_ref().clone(),
            Type::Str => Type::Str,
            Type::Tuple(elems) => {
                let first = elems.first().cloned().unwrap_or(Type::Unknown);
                if is_mixed(elems) {
                    self.error(
                        format!("cannot loop over {}: its elements have different types", self.describe(ty)),
                        span,
                        "unpack it instead: `let (a, b) = ...`",
                    );
                    return Type::Error;
                }
                first
            }
            // The element is the model the array was declared with, fields
            // and methods included, exactly as `blocks[i]` resolves it.
            Type::FixedModelArray { element_model, .. } => self.element_model_type(*element_model),
            Type::FixedTensorArray { element, .. } => *element.clone(),
            // The rows, `t[0]` to `t[-1]`.
            t if t.is_tensor() => tensor_with_dims(t, |dims| {
                dims.remove(0);
            }),
            Type::Int | Type::Float | Type::Bool => {
                self.error(
                    format!("cannot loop over {}", self.describe(ty)),
                    span,
                    "use `0..n` or `range(n)` to count",
                );
                Type::Error
            }
            _ => Type::Unknown,
        }
    }

    /// `t[...]`: an index takes one position of its axis away, a slice keeps a
    /// range of it, and axes not mentioned are kept whole. An index for each
    /// of several axes, `t[i, j]`, reads one element, a float.
    pub(crate) fn tensor_subscript(&mut self, tensor: &Type, index: &SubscriptKind, span: Span) -> Type {
        let axes = match index {
            SubscriptKind::MultiDim(axes) => axes.as_slice(),
            one => std::slice::from_ref(one),
        };
        for axis in axes {
            match axis {
                SubscriptKind::Index(index) => {
                    let ty = self.type_map.get(&index.id).cloned().unwrap_or(Type::Unknown);
                    // A float has been refused already (`refuse_float_subscript`).
                    if !ty.is_indeterminate() && ty != Type::Bool && dtype_rank(&ty).0 == 0 {
                        self.error(
                            format!("a tensor index must be an int, not {}", self.describe(&ty)),
                            index.span,
                            "`gather` and `embedding_lookup` index by a tensor",
                        );
                        return Type::Error;
                    }
                }
                SubscriptKind::Slice { step: Some(step), .. } => {
                    self.error("a tensor slice has no step", step.span, "take every position with `a:b`");
                    return Type::Error;
                }
                SubscriptKind::Slice { .. } | SubscriptKind::MultiDim(_) => {}
            }
        }
        if axes.len() > 1 && axes.iter().all(|axis| matches!(axis, SubscriptKind::Index(_))) {
            return Type::Float;
        }
        let rank = tensor.as_tensor_parts().map_or(0, |(shape, ..)| shape.rank());
        if rank != 0 && axes.len() > rank {
            self.error(
                format!("{} subscripts for a tensor of {rank} dimension(s)", axes.len()),
                span,
                "too many subscripts",
            );
            return Type::Error;
        }
        tensor_with_dims(tensor, |dims| {
            let mut at = 0;
            for axis in axes {
                match axis {
                    SubscriptKind::Index(_) => {
                        dims.remove(at);
                    }
                    SubscriptKind::Slice { lower: None, upper: None, .. } => at += 1,
                    _ => {
                        dims[at] = Dim::Wildcard;
                        at += 1;
                    }
                }
            }
        })
    }

    /// The type of `t[...]` as the target of an assignment, if `t` is a
    /// tensor: one element, which is a number. (Read, `t[i]` is a row.)
    pub(crate) fn tensor_element_target(&mut self, target: &Expr) -> Option<Type> {
        let ExprKind::Subscript { object, index } = &target.kind else { return None };
        let object_ty = self.type_map.get(&object.id).filter(|ty| ty.is_tensor())?;
        let rank = object_ty.as_tensor_parts().map_or(0, |(shape, ..)| shape.rank());
        let axes = match index.as_ref() {
            SubscriptKind::MultiDim(axes) => axes.as_slice(),
            one => std::slice::from_ref(one),
        };
        let by_index = axes.iter().all(|axis| matches!(axis, SubscriptKind::Index(_)));
        if !by_index || (rank != 0 && axes.len() != rank) {
            self.error(
                "an assignment into a tensor writes one element",
                target.span,
                match rank {
                    0 | 1 => "give one index for each dimension".to_string(),
                    _ => format!("give an index for each of its {rank} dimensions"),
                },
            );
            return Some(Type::Error);
        }
        Some(Type::Float)
    }

    /// The model type an array of `name` holds.
    pub(crate) fn element_model_type(&self, name: Symbol) -> Type {
        match self.scopes.lookup(self.current_scope, name).map(|(_, info)| info.ty.clone()) {
            Some(ty @ Type::Model { .. }) => ty,
            _ => Type::Model {
                name,
                fields: Vec::new(),
                methods: Vec::new(),
            },
        }
    }

    /// `tuple[index]`. A tuple of mixed types is only indexable by a literal:
    /// nothing else says which element's type the result has.
    pub(crate) fn tuple_element(&mut self, elems: &[Type], index: &SubscriptKind, span: Span) -> Type {
        let SubscriptKind::Index(index) = index else { return Type::Unknown };
        let Some(first) = elems.first() else { return Type::Unknown };
        if let Some(i) = int_literal(index) {
            let at = if i < 0 { i + elems.len() as i64 } else { i };
            if let Some(ty) = usize::try_from(at).ok().and_then(|at| elems.get(at)) {
                return ty.clone();
            }
            self.error(
                format!("index {i} is out of range for a tuple of {}", elems.len()),
                span,
                "no such element",
            );
            return Type::Error;
        }
        if elems.iter().all(|e| e == first) {
            return first.clone();
        }
        self.error(
            "a tuple whose elements have different types needs a literal index",
            span,
            "which element this is, and so its type, is not known here",
        );
        Type::Error
    }

    /// The type all of `types` share, for a list or dict literal. Ints and
    /// floats together are floats, as arithmetic would join them, also inside
    /// nested literals: `[(1, 2.5), (2, 3)]` holds pairs of an int and a float.
    ///
    /// Elements of unrelated types make the container's element type unknown,
    /// which is fine for handles. A float among them, at any depth, is an
    /// error: a slot read back without its type would show the float's bits.
    pub(crate) fn common_element<'e>(
        &mut self,
        exprs: impl Iterator<Item = &'e Expr> + Clone,
        types: &[Type],
        what: &str,
    ) -> Type {
        let mut common = types[0].clone();
        for (expr, ty) in exprs.clone().zip(types).skip(1) {
            if common.is_indeterminate() {
                return Type::Unknown;
            }
            if ty.is_indeterminate() {
                continue;
            }
            match join(&common, ty) {
                Some(joined) => common = joined,
                None => return self.no_common_element(expr, ty, &common, types, what),
            }
        }
        // A nested literal is built as the joined type; a container that
        // already exists keeps what it holds.
        for (expr, ty) in exprs.zip(types) {
            let adapted = self.adapt_literal(expr, ty.clone(), &common);
            if !fits(&adapted, &common) {
                return self.no_common_element(expr, ty, &common, types, what);
            }
        }
        common
    }

    fn no_common_element(&mut self, expr: &Expr, ty: &Type, common: &Type, types: &[Type], what: &str) -> Type {
        if !types.iter().any(holds_float) {
            return Type::Unknown;
        }
        self.error(
            format!("{what} have different types: {} and {}", self.describe(common), self.describe(ty)),
            expr.span,
            "every element must have the same type",
        );
        Type::Error
    }

    /// The type of `expr`, checked as `ty`, where a `target` is wanted. A
    /// literal of ints makes a container of floats if that is the target;
    /// a container that already exists cannot change what it holds.
    pub(crate) fn adapt_literal(&mut self, expr: &Expr, ty: Type, target: &Type) -> Type {
        // A str, list or dict of no known type is handed on as it is.
        if matches!(target.strip_borrow(), Type::Str | Type::List(_) | Type::Dict(..)) {
            self.excuse_element_read(expr, |_| true);
        }
        let mut fits_as = |parts: Vec<(&Expr, &Type)>| {
            parts.into_iter().all(|(part, target)| {
                let ty = self.type_map.get(&part.id).cloned().unwrap_or(Type::Unknown);
                is_assignable(&self.adapt_literal(part, ty, target), target)
            })
        };
        let target = target.strip_borrow();
        let fits = match (&expr.kind, target) {
            (ExprKind::Paren(inner), _) => {
                let ty = self.adapt_literal(inner, ty, target);
                self.type_map.insert(expr.id, ty.clone());
                return ty;
            }
            (ExprKind::ListLiteral(items), Type::List(elem)) if !elem.is_indeterminate() => {
                fits_as(items.iter().map(|item| (item, elem.as_ref())).collect())
            }
            (ExprKind::DictLiteral(entries), Type::Dict(_, elem)) if !elem.is_indeterminate() => {
                fits_as(entries.iter().map(|(_, value)| (value, elem.as_ref())).collect())
            }
            (ExprKind::TupleLiteral(items), Type::Tuple(elems)) if items.len() == elems.len() => {
                fits_as(items.iter().zip(elems).collect())
            }
            _ => false,
        };
        if !fits {
            return ty;
        }
        self.type_map.insert(expr.id, target.clone());
        target.clone()
    }

    /// `[]` and `{}` have no element type until something is stored. The
    /// first value stored through a name decides it; later ones must fit.
    pub(crate) fn learn_element_type(&mut self, target: &Expr, value: &Type) {
        let ExprKind::Subscript { object, .. } = &target.kind else { return };
        self.learn_container_type(object, value);
    }

    pub(crate) fn learn_container_type(&mut self, container: &Expr, value: &Type) {
        let ExprKind::Ident(name) = &container.kind else { return };
        if value.is_indeterminate() {
            return;
        }
        let Some(info) = self.scopes.lookup_mut(self.current_scope, *name) else { return };
        match &mut info.ty {
            Type::List(elem) if elem.is_indeterminate() => **elem = value.clone(),
            Type::Dict(key, elem) if elem.is_indeterminate() && key.is_indeterminate() => {
                **key = Type::Str;
                **elem = value.clone();
            }
            _ => return,
        }
        let (def, ty) = (info.def_span, info.ty.clone());
        self.note_late_type(*name, def, ty);
    }

    /// What `container` holds is read. Where its type is not known yet,
    /// generated code takes it for an int.
    pub(crate) fn note_element_read(&mut self, container: &Expr) {
        self.note_read(container, |_| false);
    }

    /// [`Self::note_element_read`], for a read that comes out right all the
    /// same for the element types `right` accepts.
    pub(crate) fn note_read(&mut self, container: &Expr, right: fn(&Type) -> bool) {
        match &container.kind {
            ExprKind::Paren(inner) => self.note_read(inner, right),
            // Printing or walking a literal reads what is nested in it.
            ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
                items.iter().for_each(|item| self.note_read(item, right));
            }
            ExprKind::DictLiteral(entries) => {
                entries.iter().for_each(|(_, value)| self.note_read(value, right));
            }
            ExprKind::Ident(name) => {
                if let Some(reads) = self.untyped_reads_of(*name) {
                    reads.push((container.span, right));
                }
            }
            _ => {}
        }
    }

    /// `expr`, if it reads an element (`xs[0]`, `d.key`), comes out right
    /// without a type for the element types `right` accepts.
    pub(crate) fn excuse_element_read(&mut self, expr: &Expr, right: fn(&Type) -> bool) {
        let mut container = match &expr.kind {
            ExprKind::Paren(inner) => return self.excuse_element_read(inner, right),
            ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. } => object,
            _ => return,
        };
        while let ExprKind::Paren(inner) = &container.kind {
            container = inner;
        }
        let ExprKind::Ident(name) = container.kind else { return };
        let Some(reads) = self.untyped_reads_of(name) else { return };
        if let Some(read) = reads.iter_mut().rev().find(|read| read.0 == container.span) {
            read.1 = right;
        }
    }

    /// The reads of `name`, if it is a `[]` or `{}` whose type is yet to come.
    fn untyped_reads_of(&mut self, name: Symbol) -> Option<&mut Vec<UntypedRead>> {
        let (_, info) = self.scopes.lookup(self.current_scope, name)?;
        self.untyped_reads.get_mut(&info.def_span)
    }

    /// The `[]` or `{}` that `name` was declared as at `def` is now a `ty`.
    /// That deserves a warning if it was read before and holds something an
    /// int is the wrong reading of.
    fn note_late_type(&mut self, name: Symbol, def: Span, ty: Type) {
        let Some(reads) = self.untyped_reads.remove(&def) else { return };
        let (Type::List(elem) | Type::Dict(_, elem)) = &ty else { return };
        let Some(&(read, _)) = reads.iter().find(|(_, right)| !right(elem)) else { return };
        let misread = is_float_scalar(elem)
            || matches!(**elem, Type::Str | Type::List(_) | Type::Dict(..));
        let Some(annotation) = annotation(&ty).filter(|_| misread) else { return };
        // A copy of a function made for a model declares the same name.
        if self.late_types.iter().any(|late| late.def == def) {
            return;
        }
        let name = self.resolve_name(name);
        let warning = Diagnostic::warning(format!(
            "`{name}` is read before its element type is known: annotate it, `{name}: {annotation}`"
        ))
        .with_label(read, "an element read here is taken for an int")
        .with_label(def, "add the type here");
        self.late_types.push(LateType { def, ty, warning });
    }

    /// The arguments of `map(f, xs)` and `filter(f, xs)`: the list first, as
    /// its element type is what `f` takes.
    pub(crate) fn check_map_arguments(&mut self, args: &[Arg], span: Span) -> Vec<Type> {
        let [function, list] = args else {
            self.error(
                format!("this takes exactly 2 arguments, not {}", args.len()),
                span,
                "a function, then a list",
            );
            return args.iter().map(|a| self.check_expr(&a.value)).collect();
        };
        let list_ty = self.check_expr(&list.value);
        let elem = self.iterated_type(&list_ty, list.span);
        let wanted = Type::Function {
            params: vec![elem.clone()],
            ret: Box::new(Type::Unknown),
        };
        let function_ty = self.check_expr_as(&function.value, Some(&wanted));
        if let Type::Function { params, .. } = &function_ty {
            match params.as_slice() {
                [Type::Unknown] if elem.is_indeterminate() => self.error(
                    "this function's parameter has no known type",
                    function.span,
                    "annotate it: `|x: int| ...`",
                ),
                [param] if is_assignable(&elem, param) => {}
                [param] => self.error(
                    format!(
                        "the list holds {}, but the function takes {}",
                        self.describe(&elem),
                        self.describe(param)
                    ),
                    function.span,
                    "called once with each element",
                ),
                _ => self.error(
                    format!("the function must take 1 argument, not {}", params.len()),
                    function.span,
                    "called once with each element",
                ),
            }
        }
        vec![function_ty, list_ty]
    }

    /// `enumerate`, `zip` and `reversed` walk a list or a tuple. Given
    /// anything else, the runtime read it as one.
    pub(crate) fn check_sequence_arguments(
        &mut self,
        name: &str,
        args: &[Arg],
        types: &[Type],
        span: Span,
    ) {
        let wanted = if name == "zip" { 2 } else { 1 };
        if args.len() != wanted || args.iter().any(|a| a.name.is_some()) {
            let lists = if wanted == 1 { "list" } else { "lists" };
            self.error(
                format!("`{name}` takes {wanted} {lists} and nothing else"),
                span,
                "in this call",
            );
            return;
        }
        for (arg, ty) in args.iter().zip(types) {
            self.refuse_non_sequence(name, arg.value.span, ty);
        }
    }

    fn refuse_non_sequence(&mut self, name: &str, span: Span, ty: &Type) {
        let hint = match ty.strip_borrow() {
            Type::List(_) | Type::Tuple(_) | Type::Unknown | Type::Error | Type::Optional(_) => {
                return
            }
            t if t.is_tensor() => {
                "make a list first: `[row for row in t]`, or `[x.item() for x in t]` for the \
                 numbers of a 1-d tensor"
            }
            Type::Str => "`[c for c in s]` is the list of its characters",
            Type::Dict(..) => "`[k for k in d]` is the list of its keys",
            _ => "give it a list",
        };
        self.error(
            format!("`{name}` takes a list, not {}", self.describe(ty)),
            span,
            hint,
        );
    }

    /// The arguments of `sorted(xs, key=f, reverse=b)`: the list first, as its
    /// element type is what `f` takes.
    pub(crate) fn check_sorted_arguments(&mut self, args: &[Arg], span: Span) -> Vec<Type> {
        let positional = args.iter().filter(|a| a.name.is_none()).count();
        if positional != 1 || args.first().is_none_or(|a| a.name.is_some()) {
            self.error(
                "`sorted` takes one list, then `key=` and `reverse=`",
                span,
                "in this call",
            );
            return args.iter().map(|a| self.check_expr(&a.value)).collect();
        }
        let list = &args[0];
        let list_ty = self.check_expr(&list.value);
        self.refuse_non_sequence("sorted", list.value.span, &list_ty);
        let elem = sequence_element(&list_ty);
        if let Type::Tuple(items) = list_ty.strip_borrow()
            && elem.is_none()
            && !items.is_empty()
        {
            self.error(
                format!("cannot sort {}: its elements have different types", self.describe(&list_ty)),
                list.value.span,
                "in this call",
            );
        }
        let elem = elem.unwrap_or(Type::Unknown);

        let mut types = vec![list_ty];
        let mut key = None;
        let mut given = Vec::new();
        for arg in &args[1..] {
            let name = arg.name.map(|sym| self.resolve_name(sym)).unwrap_or_default();
            if given.contains(&name) {
                self.error(format!("`{name}` is given twice"), arg.span, "in this call");
            }
            let ty = match name.as_str() {
                "key" => {
                    let wanted = Type::Function {
                        params: vec![elem.clone()],
                        ret: Box::new(Type::Unknown),
                    };
                    let ty = self.check_expr_as(&arg.value, Some(&wanted));
                    key = Some((self.check_key(&ty, &elem, arg.value.span), arg.value.span));
                    ty
                }
                "reverse" => {
                    let ty = self.check_expr(&arg.value);
                    if !(ty.is_indeterminate() || matches!(ty.strip_borrow(), Type::Bool | Type::Int))
                    {
                        self.error(
                            format!("`reverse` is true or false, not {}", self.describe(&ty)),
                            arg.value.span,
                            "in this call",
                        );
                    }
                    ty
                }
                _ => {
                    self.error(
                        format!("`sorted` has no argument `{name}`"),
                        arg.span,
                        "it takes `key=` and `reverse=`",
                    );
                    self.check_expr(&arg.value)
                }
            };
            given.push(name);
            types.push(ty);
        }

        match key {
            Some((compared, at)) => {
                if compared.is_indeterminate() && compared != Type::Error {
                    self.error(
                        "the type of what `key` returns is not known, so it cannot be ordered",
                        at,
                        "annotate the parameter it reads, or the list it comes from",
                    );
                } else if !orderable(&compared) || compared.is_tensor() {
                    // A key that is a tensor would have to be kept alive for
                    // the sort: its number serves as well.
                    self.error(
                        format!("cannot order by {}", self.describe(&compared)),
                        at,
                        "`key` must return a number, a bool, a str, or a tuple or list of them \
                         (`t.item()` for a tensor)",
                    );
                }
            }
            None if !orderable(&elem) => self.error(
                format!("cannot order {}", self.describe(&elem)),
                list.value.span,
                "give a `key` that returns a number or a str",
            ),
            None => {}
        }
        types
    }

    /// What a `key` function of type `ty`, called with each `elem`, returns.
    fn check_key(&mut self, ty: &Type, elem: &Type, span: Span) -> Type {
        let Type::Function { params, ret } = ty else {
            if !ty.is_indeterminate() {
                self.error(
                    format!("`key` must be a function, not {}", self.describe(ty)),
                    span,
                    "called once with each element",
                );
            }
            return Type::Error;
        };
        match params.as_slice() {
            [Type::Unknown] if elem.is_indeterminate() => self.error(
                "this function's parameter has no known type",
                span,
                "annotate it: `|x: int| ...`",
            ),
            [param] if is_assignable(elem, param) => {}
            [param] => self.error(
                format!(
                    "the list holds {}, but the function takes {}",
                    self.describe(elem),
                    self.describe(param)
                ),
                span,
                "called once with each element",
            ),
            _ => self.error(
                format!("the function must take 1 argument, not {}", params.len()),
                span,
                "called once with each element",
            ),
        }
        ret.as_ref().clone()
    }

    /// An argument for a parameter with no type annotation, whose body was
    /// compiled for a tensor.
    pub(crate) fn check_untyped_argument(&mut self, i: usize, arg: &Arg, ty: &Type) {
        if !matches!(family(ty), Family::Tensor | Family::Other) {
            self.error(
                format!(
                    "argument {} is {}, but the function's parameter has no type",
                    i + 1,
                    self.describe(ty)
                ),
                arg.span,
                format!("annotate the parameter: `x: {}`", self.describe(ty)),
            );
        }
    }

    /// A `[Tensor; N]` field given to a parameter with no type. The value is
    /// the address of the field's slots inside the model, which the body would
    /// read as a tensor's or a list's. No annotation declares such a parameter
    /// (`[Tensor; N]` there names no type), so there is none to suggest.
    pub(crate) fn refuse_tensor_array_argument(&mut self, i: usize, span: Span, ty: &Type) {
        self.error(
            format!("argument {} is {}, a model's field that no parameter can take", i + 1, self.describe(ty)),
            span,
            "pass the model, or one element of the field",
        );
    }

    /// The result of a builtin that reduces numbers, a list or a string to
    /// one value, or None where the tensor rules decide.
    pub(crate) fn check_reduction(&mut self, name: &str, args: &[Type], span: Span) -> Option<Type> {
        let first = args.first()?.strip_borrow().clone();
        if args.iter().any(Type::is_indeterminate) {
            return None;
        }
        let number = |t: &Type| family(t) == Family::Number;
        let whole = |t: &Type| if matches!(t, Type::Bool) { Type::Int } else { t.clone() };
        let refuse = |this: &mut Self, message: String, label: &str| {
            this.error(message, span, label);
            Some(Type::Error)
        };
        let described = self.describe(&first);
        match (name, args) {
            ("len", [_]) => match first {
                Type::Str
                | Type::List(_)
                | Type::Dict(..)
                | Type::Tuple(_)
                | Type::FixedModelArray { .. }
                | Type::FixedTensorArray { .. } => Some(Type::Int),
                _ if first.is_tensor() => {
                    refuse(self, format!("{described} has no `len`"), "a tensor's sizes are in `x.shape`")
                }
                _ => refuse(self, format!("{described} has no `len`"), "takes a str, list, tuple or dict"),
            },
            ("abs", [_]) if number(&first) => Some(whole(&first)),
            ("sum" | "mean" | "min" | "max", [_]) => match &first {
                Type::List(elem) if elem.is_indeterminate() => None,
                Type::List(elem) if number(elem) => {
                    Some(if name == "mean" { Type::Float } else { whole(elem) })
                }
                Type::List(elem) if matches!(name, "min" | "max") && matches!(**elem, Type::Str) => Some(Type::Str),
                _ if first.is_tensor() && matches!(name, "sum" | "mean") => None,
                _ => refuse(self, format!("`{name}` cannot reduce {described}"), "takes a list of numbers"),
            },
            ("min" | "max", [_, rest @ ..]) => {
                if !args.iter().all(number) {
                    return refuse(self, format!("`{name}` compares numbers"), "one of these is not a number");
                }
                Some(rest.iter().fold(whole(&first), |wide, t| {
                    if dtype_rank(&wide) >= dtype_rank(t) { wide } else { whole(t) }
                }))
            }
            _ => None,
        }
    }

    /// `list.append(value)`.
    pub(crate) fn check_append(&mut self, list: &Expr, elem: &Type, arg: &Arg, value: &Type) {
        let value = &self.adapt_literal(&arg.value, value.clone(), elem);
        if elem.is_indeterminate() {
            self.learn_container_type(list, value);
        } else if !fits(value, elem) {
            self.error(
                format!("cannot append {} to a list of {}", self.describe(value), self.describe(elem)),
                arg.span,
                "wrong element type",
            );
        }
    }

    /// Check a `case` pattern against its subject's type and declare what it
    /// binds. `alternative` is true inside `a | b`, which binds nothing.
    pub(crate) fn check_match_pattern(&mut self, pattern: &Pattern, subject: &Type, alternative: bool) {
        let variants = match subject.strip_borrow() {
            Type::Enum { name, variants, .. } => {
                Some((self.resolve_name(*name), variants.iter().map(|v| v.0).collect::<Vec<_>>()))
            }
            _ => None,
        };
        match &pattern.kind {
            PatternKind::Wildcard => {}
            PatternKind::Ident(name) => match &variants {
                Some((_, variants)) if variants.contains(name) => {}
                // It used to bind the subject, so a misspelled variant
                // accepted every value.
                Some((owner, variants)) => {
                    let all: Vec<String> = variants.iter().map(|v| self.resolve_name(*v)).collect();
                    let name = self.resolve_name(*name);
                    self.error(
                        format!("`{owner}` has no variant `{name}`"),
                        pattern.span,
                        format!("one of {}, or `_` for any other", all.join(", ")),
                    );
                }
                None if alternative && !subject.is_indeterminate() => {
                    self.error("a name cannot be one of several alternatives", pattern.span, "it accepts everything");
                }
                None => self.declare_pattern(pattern, subject),
            },
            PatternKind::Literal(literal) => {
                let ty = self.check_expr(literal);
                if !subject.is_indeterminate() && !ty.is_indeterminate() {
                    self.check_comparable(subject, BinOp::Eq, &ty, pattern.span);
                }
            }
            PatternKind::Constructor { path, args } => {
                if !args.is_empty() {
                    self.error(
                        "a pattern cannot unpack a variant's values yet",
                        pattern.span,
                        "match the variant by name alone",
                    );
                } else if let (Some((owner, variants)), Some(name)) = (&variants, path.last())
                    && !variants.contains(name)
                {
                    let name = self.resolve_name(*name);
                    self.error(format!("`{owner}` has no variant `{name}`"), pattern.span, "unknown variant");
                }
            }
            PatternKind::Or(patterns) => {
                for p in patterns {
                    self.check_match_pattern(p, subject, true);
                }
            }
            _ => self.error(
                "this pattern is not supported in `case`",
                pattern.span,
                "use a literal, an enum variant, a name or `_`",
            ),
        }
    }
}

/// A tensor like `tensor` whose shape, where it is known, `change` edits. It
/// is a value of its own, not the parameter or buffer it was read from.
pub(super) fn tensor_with_dims(tensor: &Type, change: impl FnOnce(&mut Vec<Dim>)) -> Type {
    let Some((shape, dtype, device)) = tensor.as_tensor_parts() else { return Type::Unknown };
    let mut dims = shape.dims.clone();
    if !dims.is_empty() {
        change(&mut dims);
    }
    Type::Tensor { shape: Shape { dims }, dtype: *dtype, device }
}
