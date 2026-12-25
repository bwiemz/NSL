//! Which local lists of tensors are freed with their tensors.
//!
//! Such a list holds a reference of its own to every element (compiled code
//! takes one for each value stored in it), so freeing it releases them all.
//! That is sound only while no element pointer is left anywhere that the
//! list's reference was keeping alive, so both the list and the values read
//! from it are held to closed allowlists. A form this walk does not know
//! leaves the list alone, which leaks as before.
//!
//! The list (`xs`) may only be:
//! - bound, and assigned, a list literal or comprehension;
//! - the receiver of `append`, `push` or `len`;
//! - an argument of `len` or `print`;
//! - the list `stack` or `tensor_cat` reads;
//! - read or written one element at a time, `xs[i]` and `xs[i] = v`;
//! - walked by a `for` or a comprehension, which does not bind or write it.
//!
//! An element (`xs[i]`, or the variable of such a loop, inside the loop) may
//! only be:
//! - an operand of arithmetic, a comparison, `@` or unary minus;
//! - the receiver of `.item()`, or of a method that returns a tensor of its
//!   own, or the object of `.shape` or `.ndim`;
//! - an argument of `print`, of a builtin that keeps nothing of it, or part of
//!   an f-string;
//! - a tensor put into a list, which takes its own reference;
//! - an item of a literal written as the argument of `stack` or `tensor_cat`.
//!
//! Every value put into the list must have a tensor type.

use std::collections::{HashMap, HashSet};

use nsl_ast::expr::{Arg, CompGenerator, Expr, ExprKind, FStringPart, SubscriptKind};
use nsl_ast::operator::{AssignOp, BinOp, UnaryOp};
use nsl_ast::pattern::{Pattern, PatternKind};
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::visitor::{Visitor, walk_expr, walk_stmt};
use nsl_ast::{NodeId, Symbol};
use nsl_semantic::types::Type;

use super::Facts;
use crate::dict_lifetime::collect_pattern_syms;
use crate::expr::{builtin_returns_owned_ref, tensor_method_returns_owned_ref};
use crate::tuple_ownership::unparen;

#[derive(Debug, Default)]
pub(super) struct TensorLists {
    pub names: HashSet<Symbol>,
    /// The list literals and comprehensions those names are bound to.
    pub values: HashSet<NodeId>,
}

/// The names a `let` binds to a list literal or comprehension.
#[derive(Default)]
struct Candidates(HashSet<Symbol>);

impl Visitor for Candidates {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if let StmtKind::VarDecl {
            pattern,
            value: Some(value),
            ..
        } = &stmt.kind
            && let PatternKind::Ident(name) = pattern.kind
            && matches!(
                unparen(value).kind,
                ExprKind::ListLiteral(_) | ExprKind::ListComp { .. }
            )
        {
            self.0.insert(name);
        }
        walk_stmt(self, stmt);
    }
}

struct Walk<'a, 'f> {
    facts: &'a Facts<'f>,
    candidates: HashSet<Symbol>,
    refused: HashSet<Symbol>,
    /// How often each name is bound, by anything.
    bound: HashMap<Symbol, u32>,
    lets: HashMap<Symbol, u32>,
    assigns: HashMap<Symbol, u32>,
    values: Vec<(Symbol, NodeId)>,
    /// The variables of the loops over each candidate.
    variables: Vec<(Symbol, Symbol)>,
    /// The loops over candidates the walk is inside: the list, and the
    /// loop's variable.
    loops: Vec<(Symbol, Option<Symbol>)>,
    /// Names read other than as the element their enclosing loop binds.
    stray: HashSet<Symbol>,
    /// Callees taken for the builtin of their name.
    builtins: HashSet<Symbol>,
    /// Inside a lambda, a nested function or a block expression.
    capturing: u32,
}

impl Walk<'_, '_> {
    fn refuse(&mut self, list: Symbol) {
        self.refused.insert(list);
    }

    fn bind(&mut self, name: Symbol) {
        *self.bound.entry(name).or_default() += 1;
    }

    fn is_tensor(&self, expr: &Expr) -> bool {
        self.facts.ty(expr).is_tensor()
    }

    /// The candidate list `expr` names. One named from a closure is refused.
    fn candidate(&mut self, expr: &Expr) -> Option<Symbol> {
        let ExprKind::Ident(name) = unparen(expr).kind else {
            return None;
        };
        if !self.candidates.contains(&name) {
            return None;
        }
        if self.capturing > 0 {
            self.refuse(name);
        }
        Some(name)
    }

    /// The list of the enclosing loop that binds `name`.
    fn loop_binding(&self, name: Symbol) -> Option<Symbol> {
        let found = self
            .loops
            .iter()
            .rev()
            .find(|(_, variable)| *variable == Some(name));
        found.map(|(list, _)| *list)
    }

    fn is_element(&self, expr: &Expr) -> bool {
        match &unparen(expr).kind {
            ExprKind::Subscript { object, index } => {
                matches!(**index, SubscriptKind::Index(_))
                    && matches!(unparen(object).kind, ExprKind::Ident(name) if self.candidates.contains(&name))
            }
            ExprKind::Ident(name) => self.loop_binding(*name).is_some(),
            _ => false,
        }
    }

    /// `expr` in a place where an element's value is read and its address is
    /// not kept.
    fn operand(&mut self, expr: &Expr) {
        if self.capturing > 0 || !self.is_element(expr) {
            return self.visit_expr(expr);
        }
        if let ExprKind::Subscript { index, .. } = &unparen(expr).kind {
            for part in index.exprs() {
                self.visit_expr(part);
            }
        }
    }

    /// `value` put into a list, which takes a reference of its own to it.
    fn put(&mut self, value: &Expr) {
        if self.is_tensor(value) {
            self.operand(value);
        } else {
            self.visit_expr(value);
        }
    }

    /// `value` put into the candidate `list` by `append` or `xs[i] = value`.
    fn put_into(&mut self, list: Symbol, value: &Expr) {
        if !self.is_tensor(value) {
            self.refuse(list);
        }
        self.put(value);
    }

    /// The value the candidate `list` is bound or assigned.
    fn list_value(&mut self, list: Symbol, value: &Expr) {
        let value = unparen(value);
        match &value.kind {
            ExprKind::ListLiteral(items) => {
                self.values.push((list, value.id));
                for item in items {
                    if !self.is_tensor(item) {
                        self.refuse(list);
                    }
                    self.visit_expr(item);
                }
            }
            ExprKind::ListComp {
                element,
                generators,
            } => {
                self.values.push((list, value.id));
                if !self.is_tensor(element) {
                    self.refuse(list);
                }
                self.comprehension(element, generators);
            }
            _ => {
                self.refuse(list);
                self.visit_expr(value);
            }
        }
    }

    /// The head of a `for` or of a comprehension's generator.
    fn loop_over(&mut self, iterable: &Expr, pattern: &Pattern) {
        match self.candidate(iterable) {
            Some(list) => match pattern.kind {
                PatternKind::Ident(variable) => {
                    self.bind(variable);
                    self.variables.push((list, variable));
                    self.loops.push((list, Some(variable)));
                }
                PatternKind::Wildcard => self.loops.push((list, None)),
                _ => {
                    self.refuse(list);
                    self.visit_pattern(pattern);
                }
            },
            None => {
                self.visit_expr(iterable);
                self.visit_pattern(pattern);
            }
        }
    }

    fn comprehension(&mut self, element: &Expr, generators: &[CompGenerator]) {
        let outside = self.loops.len();
        for generator in generators {
            self.loop_over(&generator.iterable, &generator.pattern);
            for condition in &generator.conditions {
                self.visit_expr(condition);
            }
        }
        self.visit_expr(element);
        self.loops.truncate(outside);
    }

    /// Whether the walk is inside a loop over `list`, which holds its
    /// elements without references of their own.
    fn walking(&self, list: Symbol) -> bool {
        self.loops.iter().any(|(walked, _)| *walked == list)
    }

    fn builtin(&mut self, callee: Symbol, builtins: &[&str]) -> bool {
        let found = self.facts.calls_builtin(callee, builtins);
        if found {
            self.builtins.insert(callee);
        }
        found
    }

    fn call(&mut self, callee: &Expr, args: &[Arg]) {
        match &unparen(callee).kind {
            ExprKind::MemberAccess { object, member } => {
                let method = (self.facts.name)(*member);
                let appends = matches!(method.as_str(), "append" | "push");
                if let Some(list) = self.candidate(object) {
                    if appends {
                        for arg in args {
                            self.put_into(list, &arg.value);
                        }
                        return;
                    }
                    if method != "len" {
                        self.refuse(list);
                    }
                } else if self.is_element(object) {
                    if method == "item" || tensor_method_returns_owned_ref(&method) == Some(true) {
                        self.operand(object);
                    } else {
                        self.visit_expr(object);
                    }
                } else {
                    self.visit_expr(object);
                    if appends && matches!(self.facts.ty(object), Type::List(_)) {
                        for arg in args {
                            self.put(&arg.value);
                        }
                        return;
                    }
                }
                for arg in args {
                    self.visit_expr(&arg.value);
                }
            }
            ExprKind::Ident(name) if self.builtin(*name, &["print", "len"]) => {
                for arg in args {
                    if self.candidate(&arg.value).is_none() {
                        self.operand(&arg.value);
                    }
                }
            }
            ExprKind::Ident(name) if self.builtin(*name, &["stack", "tensor_cat"]) => {
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        self.visit_expr(&arg.value);
                    } else if let ExprKind::ListLiteral(items) = &arg.value.kind {
                        for item in items {
                            self.operand(item);
                        }
                    } else if self.candidate(&arg.value).is_none() {
                        self.visit_expr(&arg.value);
                    }
                }
            }
            ExprKind::Ident(name) => {
                let text = (self.facts.name)(*name);
                let reads =
                    builtin_returns_owned_ref(&text) && !(self.facts.is_user_function)(&text);
                if reads {
                    self.builtins.insert(*name);
                } else {
                    self.visit_expr(callee);
                }
                for arg in args {
                    if reads {
                        self.operand(&arg.value);
                    } else {
                        self.visit_expr(&arg.value);
                    }
                }
            }
            _ => {
                self.visit_expr(callee);
                for arg in args {
                    self.visit_expr(&arg.value);
                }
            }
        }
    }

    fn assign(&mut self, target: &Expr, op: AssignOp, value: &Expr) {
        match &target.kind {
            ExprKind::Ident(name) => {
                self.bind(*name);
                *self.assigns.entry(*name).or_default() += 1;
                if self.candidates.contains(name) {
                    if op != AssignOp::Assign || self.walking(*name) || self.capturing > 0 {
                        self.refuse(*name);
                    }
                    self.list_value(*name, value);
                } else if op != AssignOp::Assign && self.is_tensor(target) {
                    // `total += v` is `total = total + v`.
                    self.operand(value);
                } else {
                    self.visit_expr(value);
                }
            }
            ExprKind::Subscript { object, index } => {
                if let Some(list) = self.candidate(object) {
                    if op != AssignOp::Assign
                        || !matches!(**index, SubscriptKind::Index(_))
                        || self.walking(list)
                    {
                        self.refuse(list);
                    }
                    for part in index.exprs() {
                        self.visit_expr(part);
                    }
                    self.put_into(list, value);
                } else if op == AssignOp::Assign && matches!(self.facts.ty(object), Type::List(_)) {
                    self.visit_expr(object);
                    for part in index.exprs() {
                        self.visit_expr(part);
                    }
                    self.put(value);
                } else {
                    self.visit_expr(target);
                    self.visit_expr(value);
                }
            }
            _ => {
                self.visit_expr(target);
                self.visit_expr(value);
            }
        }
    }
}

impl Visitor for Walk<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, value, .. } => match pattern.kind {
                PatternKind::Ident(name) => {
                    self.bind(name);
                    *self.lets.entry(name).or_default() += 1;
                    if !self.candidates.contains(&name) {
                        if let Some(value) = value {
                            self.visit_expr(value);
                        }
                        return;
                    }
                    if self.walking(name) || self.capturing > 0 {
                        self.refuse(name);
                    }
                    match value {
                        Some(value) => self.list_value(name, value),
                        None => self.refuse(name),
                    }
                }
                _ => walk_stmt(self, stmt),
            },
            StmtKind::Assign { target, op, value } => self.assign(target, *op, value),
            StmtKind::For {
                pattern,
                iterable,
                body,
            } => {
                let outside = self.loops.len();
                self.loop_over(iterable, pattern);
                self.visit_block(body);
                self.loops.truncate(outside);
            }
            StmtKind::FnDef(def) => {
                self.bind(def.name);
                for param in &def.params {
                    self.bind(param.name);
                }
                self.capturing += 1;
                walk_stmt(self, stmt);
                self.capturing -= 1;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_pattern(&mut self, pattern: &Pattern) {
        let mut names = HashSet::new();
        collect_pattern_syms(pattern, &mut names);
        for name in names {
            self.bind(name);
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            // A use none of the other arms claimed.
            ExprKind::Ident(name) => {
                if self.candidates.contains(name) {
                    self.refuse(*name);
                } else if let Some(list) = self.loop_binding(*name) {
                    self.refuse(list);
                } else {
                    self.stray.insert(*name);
                }
            }
            // Likewise an element or a slice.
            ExprKind::Subscript { object, index } => {
                match self.candidate(object) {
                    Some(list) => self.refuse(list),
                    None => self.visit_expr(object),
                }
                for part in index.exprs() {
                    self.visit_expr(part);
                }
            }
            // Not `and` / `or`, which can hand an operand back.
            ExprKind::BinaryOp {
                left,
                op:
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::FloorDiv
                    | BinOp::Mod
                    | BinOp::Pow
                    | BinOp::MatMul
                    | BinOp::Eq
                    | BinOp::NotEq
                    | BinOp::Lt
                    | BinOp::Gt
                    | BinOp::LtEq
                    | BinOp::GtEq,
                right,
            } if self.is_tensor(expr) => {
                self.operand(left);
                self.operand(right);
            }
            ExprKind::UnaryOp {
                op: UnaryOp::Neg,
                operand,
            } if self.is_tensor(expr) => {
                self.operand(operand);
            }
            ExprKind::MemberAccess { object, member } => {
                if matches!((self.facts.name)(*member).as_str(), "shape" | "ndim") {
                    self.operand(object);
                } else {
                    self.visit_expr(object);
                }
            }
            ExprKind::Call { callee, args } => self.call(callee, args),
            ExprKind::FString(parts) => {
                for part in parts {
                    if let FStringPart::Expr(value) = part {
                        self.operand(value);
                    }
                }
            }
            ExprKind::ListComp {
                element,
                generators,
            } => self.comprehension(element, generators),
            ExprKind::Lambda { params, .. } => {
                for param in params {
                    self.bind(param.name);
                }
                self.capturing += 1;
                walk_expr(self, expr);
                self.capturing -= 1;
            }
            ExprKind::BlockExpr(_) => {
                self.capturing += 1;
                walk_expr(self, expr);
                self.capturing -= 1;
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// The lists of `body` that are freed with their tensors.
pub(super) fn find(body: &[Stmt], params: &HashSet<Symbol>, facts: &Facts) -> TensorLists {
    let mut candidates = Candidates::default();
    for stmt in body {
        candidates.visit_stmt(stmt);
    }
    if candidates.0.is_empty() {
        return TensorLists::default();
    }
    let mut walk = Walk {
        facts,
        candidates: candidates.0,
        refused: HashSet::new(),
        bound: HashMap::new(),
        lets: HashMap::new(),
        assigns: HashMap::new(),
        values: Vec::new(),
        variables: Vec::new(),
        loops: Vec::new(),
        stray: HashSet::new(),
        builtins: HashSet::new(),
        capturing: 0,
    };
    for stmt in body {
        walk.visit_stmt(stmt);
    }
    let count = |counts: &HashMap<Symbol, u32>, name: &Symbol| *counts.get(name).unwrap_or(&0);
    // A local or parameter called `print` is not the builtin.
    let shadowed = |name: &Symbol| walk.bound.contains_key(name) || params.contains(name);
    if walk.builtins.iter().any(shadowed) {
        return TensorLists::default();
    }
    // A loop's variable names an element only inside that loop, so it must
    // be bound nowhere else and read nowhere else.
    for &(list, variable) in &walk.variables {
        if count(&walk.bound, &variable) != 1
            || walk.stray.contains(&variable)
            || params.contains(&variable)
        {
            walk.refused.insert(list);
        }
    }
    let names: HashSet<Symbol> = walk
        .candidates
        .iter()
        .filter(|name| {
            let lets = count(&walk.lets, name);
            let assigns = count(&walk.assigns, name);
            !walk.refused.contains(name)
                && !params.contains(name)
                // Bound by nothing but its `let`s and assignments.
                && count(&walk.bound, name) == lets + assigns
                // An assignment must write the one slot its name has.
                && (assigns == 0 || lets == 1)
        })
        .copied()
        .collect();
    let values = walk
        .values
        .iter()
        .filter(|(name, _)| names.contains(name))
        .map(|&(_, value)| value)
        .collect();
    TensorLists { names, values }
}
