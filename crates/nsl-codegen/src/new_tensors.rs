//! Which tensors are new: held by nothing but the statement that made them.
//!
//! A list is freed with its tensors only when each of them came from here (see
//! `owned_locals::tensor_lists`). A function may hand back a tensor it was
//! lent, and a name bound to one releases a reference it never took; neither
//! does harm while nothing else releases that tensor, which a list would. The
//! forms named here are a closed set: anything else is not new.

use std::collections::{HashMap, HashSet};

use nsl_ast::arena::AstArena;
use nsl_ast::expr::ExprKind;
use nsl_ast::ExprId;
use nsl_ast::operator::{BinOp, UnaryOp};
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::{NodeId, Symbol};
use nsl_semantic::types::Type;

use crate::escape::method_key;
use crate::expr::access::indexes_one_element;
use crate::tuple_ownership::unparen;

/// Builtins that always allocate their result. Not `contiguous` or
/// `unsqueeze`, which hand back the argument or a view of it.
const BUILTINS: &[&str] = &[
    "abs",
    "arange",
    "bias_add",
    "cat",
    "causal_mask",
    "cos",
    "cumsum",
    "dropout",
    "embedding_lookup",
    "empty",
    "exp",
    "eye",
    "full",
    "full_like",
    "gather",
    "gelu",
    "layernorm",
    "linspace",
    "log",
    "log_softmax",
    "lt_scalar",
    "matmul",
    "multinomial",
    "neg",
    "one_hot",
    "ones",
    "ones_like",
    "rand",
    "randint",
    "randn",
    "randperm",
    "reshape",
    "relu",
    "rmsnorm",
    "rope",
    "rotate_half",
    "scaled_dot_product_attention",
    "scaled_dot_product_attention_masked",
    "scaled_dot_product_attention_packed",
    "sigmoid",
    "sign",
    "silu",
    "sin",
    "slice",
    "softmax",
    "sqrt",
    "squeeze",
    "stack",
    "tanh",
    "tensor",
    "tensor_cat",
    "tensor_cos",
    "tensor_sin",
    "tensor_slice",
    "transpose",
    "zeros",
    "zeros_like",
];

/// Builtins that allocate only when their argument is a tensor: of a list,
/// some hand back one of its values.
const BUILTINS_OF_A_TENSOR: &[&str] = &[
    "argmax",
    "argmin",
    "ceil",
    "clamp",
    "floor",
    "max",
    "mean",
    "min",
    "reduce_max",
    "round",
    "sum",
];

/// Tensor methods that always hand back a view: a handle of its own, holding
/// its own reference to the data it shares.
const VIEWS: &[&str] = &["expand", "reshape", "squeeze", "transpose", "unsqueeze"];

/// Tensor methods that may hand back the receiver itself, counted: their
/// result is new only when the receiver is.
const MAY_HAND_BACK: &[&str] = &["contiguous", "to"];

/// Tensor methods that always allocate their result.
const METHODS: &[&str] = &[
    "abs",
    "argmax",
    "argmin",
    "ceil",
    "clone",
    "cumsum",
    "exp",
    "floor",
    "gelu",
    "log",
    "log_softmax",
    "max",
    "mean",
    "min",
    "relu",
    "round",
    "select",
    "sigmoid",
    "silu",
    "slice",
    "softmax",
    "sqrt",
    "sum",
    "tanh",
];

/// What a new tensor rests on, for the caller to check.
#[derive(Debug, Default, Clone)]
pub(crate) struct Rests {
    /// Functions and methods (`Model::method`) every return of which must be
    /// new.
    pub functions: Vec<String>,
    /// Callees taken for the function or builtin of their name, which the body
    /// must not bind.
    pub names: Vec<Symbol>,
}

/// What a body's expressions are asked.
pub(crate) struct Values<'a> {
    /// `None` for the body of an imported module, whose types are not known
    /// here: only operators and builtins are recognised in it.
    pub node_type: Option<&'a dyn Fn(NodeId) -> Type>,
    pub name: &'a dyn Fn(Symbol) -> String,
    /// Whether the program declares a function of that name.
    pub is_function: &'a dyn Fn(&str) -> bool,
}

impl Values<'_> {
    fn ty(&self, arena: &AstArena, expr: ExprId) -> Option<Type> {
        self.node_type
            .map(|of| of(arena.expr_id(expr)).strip_borrow().clone())
    }

    fn is_tensor(&self, arena: &AstArena, expr: ExprId) -> bool {
        self.ty(arena, expr).is_some_and(|ty| ty.is_tensor())
    }

    /// Whether `expr`, a tensor, is a new one, given that what it adds to
    /// `rests` holds.
    pub(crate) fn is_new(&self, arena: &AstArena, expr: ExprId, rests: &mut Rests) -> bool {
        let expr = unparen(arena, expr);
        // Where the types are unknown the caller has checked that the value
        // is a tensor, and these make a new one of any.
        let tensor = self.node_type.is_none() || self.is_tensor(arena, expr);
        match arena.expr_kind(expr) {
            // Not `and` / `or`, which hand an operand back.
            ExprKind::BinaryOp { op, .. } => {
                tensor && !matches!(op, BinOp::And | BinOp::Or | BinOp::In | BinOp::Is)
            }
            ExprKind::UnaryOp { op: UnaryOp::Neg, .. } => tensor,
            // `t[a:b]` and `t[i]` copy.
            ExprKind::Subscript { object, index } => {
                tensor
                    && self.is_tensor(arena, *object)
                    && !indexes_one_element(arena, *index)
            }
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.is_new(arena, *then_expr, rests) && self.is_new(arena, *else_expr, rests)
            }
            ExprKind::Call { callee, args } => {
                let model = |ty: Option<Type>| match ty {
                    Some(Type::Model { name, .. }) => Some((self.name)(name)),
                    _ => None,
                };
                // `m(x)` runs the model's `forward`.
                if let Some(model) = model(self.ty(arena, *callee)) {
                    rests.functions.push(method_key(&model, "forward"));
                    return true;
                }
                let u = unparen(arena, *callee);
                match arena.expr_kind(u) {
                    ExprKind::Ident(symbol) => {
                        let first = arena.args(*args).first().map(|a| a.value);
                        self.calls_new(arena, *symbol, first, rests)
                    }
                    ExprKind::MemberAccess { object, member } => {
                        let method = (self.name)(*member);
                        if self.is_tensor(arena, *object) {
                            let method = method.as_str();
                            return METHODS.contains(&method)
                                || VIEWS.contains(&method)
                                || (MAY_HAND_BACK.contains(&method)
                                    && self.is_new(arena, *object, rests));
                        }
                        match model(self.ty(arena, *object)) {
                            Some(model) if method != "to" => {
                                rests.functions.push(method_key(&model, &method));
                                true
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                }
            }
            // `x |> f` is `f(x)`, and `x |> f(y)` is `f(x, y)`.
            ExprKind::Pipe { left, right } => {
                let callee = match arena.expr_kind(*right) {
                    ExprKind::Call { callee, .. } => *callee,
                    _ => *right,
                };
                let u = unparen(arena, callee);
                match arena.expr_kind(u) {
                    ExprKind::Ident(symbol) => self.calls_new(arena, *symbol, Some(*left), rests),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether a call of the name `symbol`, `first` being its first argument,
    /// makes a new tensor.
    fn calls_new(
        &self,
        arena: &AstArena,
        symbol: Symbol,
        first: Option<ExprId>,
        rests: &mut Rests,
    ) -> bool {
        let name = (self.name)(symbol);
        rests.names.push(symbol);
        if (self.is_function)(&name) {
            let known = self.node_type.is_some();
            rests.functions.push(name);
            return known;
        }
        BUILTINS.contains(&name.as_str())
            || (BUILTINS_OF_A_TENSOR.contains(&name.as_str())
                && first.is_some_and(|first| self.is_tensor(arena, first)))
    }
}

/// Whether control cannot fall off the end of `block`.
pub(crate) fn always_returns(arena: &AstArena, block: &Block) -> bool {
    match arena
        .stmts(block.stmts)
        .last()
        .map(|&stmt| arena.stmt_kind(stmt))
    {
        Some(StmtKind::Return(_)) => true,
        Some(StmtKind::If {
            then_block,
            elif_clauses,
            else_block: Some(else_block),
            ..
        }) => {
            always_returns(arena, then_block)
                && arena
                    .elifs(*elif_clauses)
                    .iter()
                    .all(|(_, block)| always_returns(arena, block))
                && always_returns(arena, else_block)
        }
        _ => false,
    }
}

/// The functions every return of which is a new tensor, `bodies` giving for
/// each the functions that must be so first, or `None` for one that is not.
/// One that rests on itself, alone or through others, is left out.
pub(crate) fn new_returns(bodies: HashMap<String, Option<Vec<String>>>) -> HashSet<String> {
    let mut unmet: HashMap<String, usize> = HashMap::new();
    let mut resting: HashMap<String, Vec<String>> = HashMap::new();
    let mut ready = Vec::new();
    for (key, needs) in bodies {
        let Some(mut needs) = needs else { continue };
        needs.sort();
        needs.dedup();
        if needs.is_empty() {
            ready.push(key);
            continue;
        }
        unmet.insert(key.clone(), needs.len());
        for need in needs {
            resting.entry(need).or_default().push(key.clone());
        }
    }
    let mut new = HashSet::new();
    while let Some(key) = ready.pop() {
        for waiting in resting.remove(&key).unwrap_or_default() {
            if let Some(count) = unmet.get_mut(&waiting) {
                *count -= 1;
                if *count == 0 {
                    ready.push(waiting);
                }
            }
        }
        new.insert(key);
    }
    new
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_function_is_new_only_when_all_it_rests_on_is() {
        let bodies = |entries: &[(&str, Option<&[&str]>)]| {
            entries
                .iter()
                .map(|(key, needs)| {
                    let needs = needs.map(|n| n.iter().map(|s| s.to_string()).collect());
                    (key.to_string(), needs)
                })
                .collect()
        };
        let none: &[&str] = &[];
        let new = new_returns(bodies(&[
            ("leaf", Some(none)),
            ("forwards", Some(&["leaf", "leaf"])),
            ("twice", Some(&["forwards", "leaf"])),
            ("lends", None),
            ("forwards_lent", Some(&["leaf", "lends"])),
            ("forwards_unknown", Some(&["nowhere"])),
            ("itself", Some(&["itself"])),
            ("one", Some(&["other"])),
            ("other", Some(&["one"])),
        ]));
        let mut new: Vec<_> = new.into_iter().collect();
        new.sort();
        assert_eq!(new, ["forwards", "leaf", "twice"]);
    }
}
