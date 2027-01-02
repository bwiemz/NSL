//! Which local lists of tensors are freed with their tensors.
//!
//! Such a list holds a reference of its own to every element (compiled code
//! takes one for each value stored in it), so freeing it releases them all.
//! That is sound only while nothing else holds one of them without a reference
//! it has counted, which the list's own would have kept alive. So the list,
//! the values read from it and the values stored in it are held to closed
//! allowlists. A form this walk does not know leaves the list alone, which
//! leaks as before.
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
//! - the receiver of `.item()`, or of a method that returns a tensor or a view
//!   of its own (not `to` or `contiguous`, which may hand the element back), or
//!   the object of `.shape` or `.ndim`;
//! - an argument of `print`, of a builtin that keeps nothing of it, or part of
//!   an f-string;
//! - put into another such list, which is freed with its tensors only if this
//!   one is, and the other way round;
//! - an item of a literal written as the argument of `stack` or `tensor_cat`.
//!
//! Every value put into the list must have a tensor type, and be:
//! - a new tensor (see [`crate::new_tensors`]);
//! - read from a field of a model or struct: the field's own reference stays,
//!   and what else borrowed the tensor from it is the field's to answer for
//!   (see `nsl_tensor_lend_uncounted`);
//! - an element of a list that is itself freed with its tensors; or
//! - a name bound only to new tensors, which is used only as an element may be,
//!   put only into lists that are freed with their tensors, and, if a list took
//!   it, not returned.
//!
//! A tensor that some other code may hold without a reference is never one of
//! these: a parameter, what a function lends back, an alias.
//!
//! Any other list may still hold a reference to a tensor in one of its slots
//! (`nsl_list_push_owned`, `nsl_list_set_owned`) and give it up when the slot
//! is written over. A read that may keep the handle forfeits that reference,
//! in the runtime, so [`list_slots`] names the reads that keep none, and the
//! names whose tensors such a slot may take. One may come out of a tuple, at
//! a position [`tuple_returns`] finds every `return` of the callee fills with
//! a new tensor of its own.

use std::collections::{HashMap, HashSet};

use nsl_ast::arena::{AstArena, ExprId, PatternId, StmtId, SubscriptId};
use nsl_ast::decl::FnDef;
use nsl_ast::expr::{Arg, CompGenerator, ExprKind, FStringPart, SubscriptKind};
use nsl_ast::operator::{AssignOp, BinOp, UnaryOp};
use nsl_ast::pattern::{PatternKind};
use nsl_ast::stmt::StmtKind;
use nsl_ast::visitor::{Visitor, walk_expr, walk_stmt};
use nsl_ast::{NodeId, Symbol};
use nsl_semantic::types::Type;

use super::{for_each_subscript_expr, Facts};
use crate::dict_lifetime::collect_pattern_syms;
use crate::expr::{builtin_returns_owned_ref, tensor_method_returns_owned_ref};
use crate::new_tensors::{Rests, always_returns};
use crate::tuple_ownership::unparen;

/// What the slots of the lists in a body may release.
#[derive(Debug, Default)]
pub(super) struct ListSlots {
    /// Reads `xs[i]` whose value is done with when their statement ends.
    pub transient: HashSet<NodeId>,
    /// Reads `name = xs[i]` where the name takes a reference of its own.
    pub bound: HashSet<NodeId>,
    /// Names whose tensors a list that takes a reference to them may release.
    pub sources: HashSet<Symbol>,
}

/// What the walk gathers for [`list_slots`] besides.
#[derive(Default)]
struct Slots {
    transient: HashSet<NodeId>,
    /// The reads each name is bound to.
    reads: HashMap<Symbol, Vec<NodeId>>,
    /// Names put into a list by `append` or `xs[i] = name`.
    listed: HashSet<Symbol>,
}

#[derive(Debug, Default)]
pub(super) struct TensorLists {
    pub names: HashSet<Symbol>,
    /// The list literals and comprehensions those names are bound to.
    pub values: HashSet<NodeId>,
}

/// Whether the builtin or tensor method `name` keeps nothing of its operand: its
/// result is a reference of its own, to a tensor of its own or to a view. Not
/// one that may hand the operand itself back, counted: whoever releases that
/// holds the operand, and one that releases it once too often would take the
/// list's reference.
fn may_hand_back(name: &str) -> bool {
    matches!(name, "contiguous" | "to")
}

/// The parts of `expr`, when it reads one element: `xs[i]`.
fn element_read(arena: &AstArena, expr: ExprId) -> Option<(ExprId, ExprId, SubscriptId)> {
    let u = unparen(arena, expr);
    match *arena.expr_kind(u) {
        ExprKind::Subscript { object, index }
            if matches!(arena.subscript(index), SubscriptKind::Index(_)) =>
        {
            Some((u, object, index))
        }
        _ => None,
    }
}

/// The names a `let` binds to a list literal or comprehension.
#[derive(Default)]
struct Candidates(HashSet<Symbol>);

impl Visitor for Candidates {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        if let StmtKind::VarDecl {
            pattern,
            value: Some(value),
            ..
        } = *arena.stmt_kind(stmt)
            && let PatternKind::Ident(name) = *arena.pattern_kind(pattern)
            && matches!(
                arena.expr_kind(unparen(arena, value)),
                ExprKind::ListLiteral(_) | ExprKind::ListComp { .. }
            )
        {
            self.0.insert(name);
        }
        walk_stmt(self, arena, stmt);
    }
}

/// Where a value put into a list comes from, when not new itself.
enum Source {
    Name(Symbol),
    /// An element of that list.
    Element(Symbol),
}

/// What one `return` of a body hands back.
enum Returned {
    Name(Symbol),
    /// A new tensor, resting on those functions.
    New(Vec<String>),
    Other,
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
    /// Callees taken for the function or builtin of their name.
    named: HashSet<Symbol>,
    /// Names used in a way that may keep the value's address.
    shared: HashSet<Symbol>,
    /// What each name other than a candidate's is bound and assigned: the
    /// functions its new tensors rest on, or `None` for any other value.
    held: HashMap<Symbol, Option<HashSet<String>>>,
    /// `Some` for the walks of [`returns`] and [`tuple_returns`]: each name
    /// bound or assigned another's tensor, with that other.
    aliases: Option<Vec<(Symbol, Symbol)>>,
    /// The values put into each candidate that are not new themselves.
    stored: Vec<(Symbol, Source)>,
    /// The functions the new values put into each candidate rest on.
    needs: Vec<(Symbol, Vec<String>)>,
    returned: Vec<Returned>,
    /// Inside a lambda, a nested function or a block expression.
    capturing: u32,
    /// Whether a value put into a dict is read there and its address not kept
    /// without a reference (see [`given_to_dicts`]).
    dicts_count: bool,
    /// The names put into a dict, when `dicts_count`.
    in_dicts: HashSet<Symbol>,
    /// `Some` for the walk of [`list_slots`], which has no candidates.
    slots: Option<Slots>,
    /// `Some` for the walk of [`tuple_returns`]: what each `return` hands back
    /// at each position, `None` for one that is not a tuple literal.
    tuples: Option<Vec<Option<Vec<Returned>>>>,
}

impl Walk<'_, '_> {
    fn refuse(&mut self, list: Symbol) {
        self.refused.insert(list);
    }

    fn bind(&mut self, name: Symbol) {
        *self.bound.entry(name).or_default() += 1;
    }

    fn is_tensor(&self, expr: ExprId) -> bool {
        self.facts.ty(expr).is_tensor()
    }

    /// The candidate list `expr` names. One named from a closure is refused.
    fn candidate(&mut self, expr: ExprId) -> Option<Symbol> {
        let arena = self.facts.arena;
        let ExprKind::Ident(name) = *arena.expr_kind(unparen(arena, expr)) else {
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

    fn is_element(&self, expr: ExprId) -> bool {
        let arena = self.facts.arena;
        match *arena.expr_kind(unparen(arena, expr)) {
            ExprKind::Subscript { object, index } => {
                matches!(arena.subscript(index), SubscriptKind::Index(_))
                    && matches!(arena.expr_kind(unparen(arena, object)), ExprKind::Ident(name) if self.candidates.contains(name))
            }
            ExprKind::Ident(name) => self.loop_binding(name).is_some(),
            _ => false,
        }
    }

    /// `value` put into a dict by a literal or `d[k] = value`.
    fn put_into_dict(&mut self, value: ExprId) {
        let arena = self.facts.arena;
        match self.plain_name(value) {
            Some(name) if self.dicts_count && self.capturing == 0 => {
                self.stray.insert(name);
                self.in_dicts.insert(name);
            }
            _ => self.visit_expr(arena, value),
        }
    }

    /// The name `expr` is, when it is neither a candidate nor an element.
    fn plain_name(&self, expr: ExprId) -> Option<Symbol> {
        match *self.facts.arena.expr_kind(expr) {
            ExprKind::Ident(name)
                if !self.candidates.contains(&name) && self.loop_binding(name).is_none() =>
            {
                Some(name)
            }
            _ => None,
        }
    }

    /// `expr` in a place where its value is read and its address is not kept.
    fn operand(&mut self, expr: ExprId) {
        let arena = self.facts.arena;
        if self.capturing > 0 {
            return self.visit_expr(arena, expr);
        }
        if let Some(name) = self.plain_name(expr) {
            self.stray.insert(name);
        } else if let (Some(slots), Some((read, object, index))) =
            (&mut self.slots, element_read(arena, expr))
        {
            slots.transient.insert(arena.expr_id(read));
            self.visit_expr(arena, object);
            for_each_subscript_expr(arena, index, &mut |part| self.visit_expr(arena, part));
        } else if !self.is_element(expr) {
            self.visit_expr(arena, expr);
        } else if let ExprKind::Subscript { index, .. } = *arena.expr_kind(unparen(arena, expr)) {
            for_each_subscript_expr(arena, index, &mut |part| self.visit_expr(arena, part));
        }
    }

    /// Whether `expr` is a read [`list_slots`] may find done with.
    fn slot_read(&self, expr: ExprId) -> bool {
        self.slots.is_some() && element_read(self.facts.arena, expr).is_some()
    }

    /// `value` put into a list by `append` or `xs[i] = value`, which takes a
    /// reference of its own to a name's tensor.
    fn put_into_slot(&mut self, value: ExprId) {
        let arena = self.facts.arena;
        match self.plain_name(value) {
            Some(name) if self.capturing == 0 && self.slots.is_some() => {
                self.stray.insert(name);
                if let Some(slots) = &mut self.slots {
                    slots.listed.insert(name);
                }
            }
            _ => self.visit_expr(arena, value),
        }
    }

    /// `value` put into the candidate `list`, which takes a reference of its
    /// own to it: by a literal, a comprehension, `append` or `xs[i] = value`.
    fn put_into(&mut self, list: Symbol, value: ExprId) {
        let arena = self.facts.arena;
        if !self.is_tensor(value) || self.capturing > 0 {
            self.refuse(list);
            return self.visit_expr(arena, value);
        }
        if self.is_element(value) {
            let source = match *arena.expr_kind(unparen(arena, value)) {
                ExprKind::Subscript { object, .. } => match *arena.expr_kind(unparen(arena, object)) {
                    ExprKind::Ident(source) => Some(source),
                    _ => None,
                },
                ExprKind::Ident(variable) => self.loop_binding(variable),
                _ => None,
            };
            match source {
                Some(source) => self.stored.push((list, Source::Element(source))),
                None => self.refuse(list),
            }
            return self.operand(value);
        }
        if let Some(name) = self.plain_name(value) {
            self.stray.insert(name);
            self.stored.push((list, Source::Name(name)));
            return;
        }
        if self.is_field_read(value) {
            return self.visit_expr(arena, value);
        }
        match self.new_value(value) {
            Some(functions) => self.needs.push((list, functions)),
            None => self.refuse(list),
        }
        self.visit_expr(arena, value);
    }

    fn is_field_read(&self, expr: ExprId) -> bool {
        let arena = self.facts.arena;
        matches!(*arena.expr_kind(unparen(arena, expr)), ExprKind::MemberAccess { object, .. }
            if matches!(
                self.facts.ty(object).strip_borrow(),
                Type::Model { .. } | Type::Struct { .. }
            ))
    }

    /// The functions `value` rests on, when it is a new tensor.
    fn new_value(&mut self, value: ExprId) -> Option<Vec<String>> {
        let mut rests = Rests::default();
        let new = self.is_tensor(value) && (self.facts.new_value)(self.facts.arena, value, &mut rests);
        self.named.extend(rests.names);
        new.then_some(rests.functions)
    }

    /// `name` bound or assigned `value`, when that is another name's tensor
    /// and this walk follows such aliases: the value is then accounted for.
    fn holds_alias(&mut self, name: Symbol, value: Option<ExprId>) -> bool {
        let Some(value) = value.filter(|value| self.capturing == 0 && self.is_tensor(*value)) else {
            return false;
        };
        let Some(source) = self.plain_name(value) else {
            return false;
        };
        let Some(aliases) = &mut self.aliases else {
            return false;
        };
        aliases.push((name, source));
        self.hold(name, Some(Vec::new()));
        true
    }

    /// `name` bound or assigned `value`, or something this walk does not see.
    fn holds(&mut self, name: Symbol, value: Option<ExprId>) {
        let arena = self.facts.arena;
        let new = value.and_then(|value| {
            if self.is_tensor(value)
                && self.capturing == 0
                && let Some((read, ..)) = element_read(arena, value)
                && let Some(slots) = &mut self.slots
            {
                // The name takes a reference of its own, as to a new tensor.
                slots.reads.entry(name).or_default().push(arena.expr_id(read));
                return Some(Vec::new());
            }
            self.new_value(value)
        });
        self.hold(name, new);
    }

    /// `name` holds a new tensor resting on `new`, or something else.
    fn hold(&mut self, name: Symbol, new: Option<Vec<String>>) {
        let held = self.held.entry(name).or_insert_with(|| Some(HashSet::new()));
        match (held.as_mut(), new) {
            (Some(held), Some(new)) => held.extend(new),
            _ => *held = None,
        }
    }

    /// The key of the function or method `value` calls, when `parts` take the
    /// tensors of the tuple it returns apart: each may then be new.
    fn tuple_call(&mut self, parts: &[PatternId], value: ExprId) -> Option<String> {
        let arena = self.facts.arena;
        if (self.slots.is_none() && self.tuples.is_none())
            || self.capturing > 0
            || parts.iter().any(|&part| matches!(arena.pattern_kind(part), PatternKind::Rest(_)))
            || !matches!(self.facts.ty(value).strip_borrow(), Type::Tuple(items) if items.len() == parts.len())
            || !crate::tuple_ownership::settled(&self.facts.ty(value))
        {
            return None;
        }
        let ExprKind::Call { callee, .. } = *arena.expr_kind(unparen(arena, value)) else {
            return None;
        };
        let (key, function) = match *arena.expr_kind(unparen(arena, callee)) {
            ExprKind::Ident(name) => ((self.facts.name)(name), Some(name)),
            ExprKind::MemberAccess { object, member } => {
                let Type::Model { name, .. } = self.facts.ty(object).strip_borrow().clone() else {
                    return None;
                };
                let model = (self.facts.name)(name);
                let method = (self.facts.name)(member);
                (crate::escape::method_key(&model, &method), None)
            }
            _ => return None,
        };
        if !(self.facts.is_plain_function)(&key) {
            return None;
        }
        self.named.extend(function);
        Some(key)
    }

    /// `let (a, b) = f()`, where `key` is `f`.
    fn destructure(&mut self, parts: &[PatternId], value: ExprId, key: &str) {
        let arena = self.facts.arena;
        let ty = self.facts.ty(value);
        let Type::Tuple(items) = ty.strip_borrow() else {
            return;
        };
        for (i, (&part, item)) in parts.iter().zip(items).enumerate() {
            match *arena.pattern_kind(part) {
                PatternKind::Ident(name) if item.is_tensor() => {
                    self.bind(name);
                    *self.lets.entry(name).or_default() += 1;
                    let needs = HashSet::from([format!("{key}#{i}")]);
                    self.hold(name, Some(needs.into_iter().collect()));
                }
                _ => self.visit_pattern(arena, part),
            }
        }
    }

    /// One item of a returned tuple literal: a name it holds once leaves with
    /// it as a returned name does.
    fn returned_item(&mut self, items: &[ExprId], item: ExprId) -> Returned {
        let arena = self.facts.arena;
        match self.plain_name(item) {
            Some(name)
                if items
                    .iter()
                    .filter(|&&other| matches!(*arena.expr_kind(unparen(arena, other)), ExprKind::Ident(n) if n == name))
                    .count()
                    == 1 =>
            {
                self.stray.insert(name);
                Returned::Name(name)
            }
            _ => {
                let new = self.new_value(item);
                self.visit_expr(arena, item);
                new.map_or(Returned::Other, Returned::New)
            }
        }
    }

    /// The value the candidate `list` is bound or assigned.
    fn list_value(&mut self, list: Symbol, value: ExprId) {
        let arena = self.facts.arena;
        let value = unparen(arena, value);
        match *arena.expr_kind(value) {
            ExprKind::ListLiteral(items) => {
                self.values.push((list, arena.expr_id(value)));
                for &item in arena.exprs(items) {
                    self.put_into(list, item);
                }
            }
            ExprKind::ListComp {
                element,
                generators,
            } => {
                self.values.push((list, arena.expr_id(value)));
                self.comprehension(element, arena.comp_gens(generators), Some(list));
            }
            _ => {
                self.refuse(list);
                self.visit_expr(arena, value);
            }
        }
    }

    /// The head of a `for` or of a comprehension's generator.
    fn loop_over(&mut self, iterable: ExprId, pattern: PatternId) {
        let arena = self.facts.arena;
        match self.candidate(iterable) {
            Some(list) => match *arena.pattern_kind(pattern) {
                PatternKind::Ident(variable) => {
                    self.bind(variable);
                    self.variables.push((list, variable));
                    self.loops.push((list, Some(variable)));
                }
                PatternKind::Wildcard => self.loops.push((list, None)),
                _ => {
                    self.refuse(list);
                    self.visit_pattern(arena, pattern);
                }
            },
            None => {
                self.visit_expr(arena, iterable);
                self.visit_pattern(arena, pattern);
            }
        }
    }

    fn comprehension(
        &mut self,
        element: ExprId,
        generators: &[CompGenerator],
        into: Option<Symbol>,
    ) {
        let arena = self.facts.arena;
        let outside = self.loops.len();
        for generator in generators {
            self.loop_over(generator.iterable, generator.pattern);
            for &condition in arena.exprs(generator.conditions) {
                self.visit_expr(arena, condition);
            }
        }
        match into {
            Some(list) => self.put_into(list, element),
            None => self.visit_expr(arena, element),
        }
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
            self.named.insert(callee);
        }
        found
    }

    fn call(&mut self, callee: ExprId, args: &[Arg]) {
        let arena = self.facts.arena;
        match *arena.expr_kind(unparen(arena, callee)) {
            ExprKind::MemberAccess { object, member } => {
                let method = (self.facts.name)(member);
                let appends = matches!(method.as_str(), "append" | "push");
                if let Some(list) = self.candidate(object) {
                    if appends {
                        for arg in args {
                            self.put_into(list, arg.value);
                        }
                        return;
                    }
                    if method != "len" {
                        self.refuse(list);
                    }
                } else if self.is_element(object)
                    || self.plain_name(object).is_some()
                    || self.slot_read(object)
                {
                    let reads = method == "item"
                        || (tensor_method_returns_owned_ref(&method) == Some(true)
                            && !may_hand_back(&method));
                    if reads {
                        self.operand(object);
                    } else {
                        self.visit_expr(arena, object);
                    }
                } else {
                    self.visit_expr(arena, object);
                }
                match self.facts.ty(object).strip_borrow() {
                    Type::List(_) if appends => {
                        for arg in args {
                            self.put_into_slot(arg.value);
                        }
                    }
                    Type::Model { name, .. } => {
                        let key = crate::escape::method_key(&(self.facts.name)(*name), &method);
                        self.arguments(&key, args);
                    }
                    _ => {
                        for arg in args {
                            self.visit_expr(arena, arg.value);
                        }
                    }
                }
            }
            ExprKind::Ident(name) if self.builtin(name, &["print", "len"]) => {
                for arg in args {
                    if self.candidate(arg.value).is_none() {
                        self.operand(arg.value);
                    }
                }
            }
            ExprKind::Ident(name) if self.builtin(name, &["stack", "tensor_cat", "cat"]) => {
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        self.visit_expr(arena, arg.value);
                    } else if let ExprKind::ListLiteral(items) = *arena.expr_kind(arg.value) {
                        for &item in arena.exprs(items) {
                            self.operand(item);
                        }
                    } else if self.candidate(arg.value).is_none() {
                        self.visit_expr(arena, arg.value);
                    }
                }
            }
            // `half_to_f32(x)` and `cast_like(x, like)` hand `x` itself back
            // where nothing is converted, and a callee or a list may keep that
            // result with no reference of its own. A slot is not released
            // after one. (The lists freed with their tensors are found as
            // before.)
            ExprKind::Ident(name)
                if self.slots.is_some()
                    && self.builtin(name, &["half_to_f32", "cast_like"]) =>
            {
                for (i, arg) in args.iter().enumerate() {
                    if i == 0 {
                        self.visit_expr(arena, arg.value);
                    } else {
                        self.operand(arg.value);
                    }
                }
            }
            ExprKind::Ident(name) => {
                let text = (self.facts.name)(name);
                let reads = builtin_returns_owned_ref(&text)
                    && !may_hand_back(&text)
                    && !(self.facts.is_user_function)(&text);
                if reads {
                    self.named.insert(name);
                    for arg in args {
                        self.operand(arg.value);
                    }
                    return;
                }
                self.visit_expr(arena, callee);
                if self.slots.is_some() && (self.facts.is_plain_function)(&text) {
                    self.named.insert(name);
                }
                self.arguments(&text, args);
            }
            _ => {
                self.visit_expr(arena, callee);
                for arg in args {
                    self.visit_expr(arena, arg.value);
                }
            }
        }
    }

    /// The arguments of a call of the function or method `key`. For
    /// [`list_slots`], an element or name passed to a parameter that a plain
    /// function is known not to keep is only read.
    fn arguments(&mut self, key: &str, args: &[Arg]) {
        let arena = self.facts.arena;
        let plain = self.slots.is_some()
            && (self.facts.is_plain_function)(key)
            && args.iter().all(|arg| arg.name.is_none());
        for (i, arg) in args.iter().enumerate() {
            if plain && (self.facts.reads_slot_argument)(key, i) {
                self.operand(arg.value);
            } else {
                self.visit_expr(arena, arg.value);
            }
        }
    }

    fn assign(&mut self, target: ExprId, op: AssignOp, value: ExprId) {
        let arena = self.facts.arena;
        match *arena.expr_kind(target) {
            ExprKind::Ident(name) => {
                self.bind(name);
                *self.assigns.entry(name).or_default() += 1;
                if self.candidates.contains(&name) {
                    if op != AssignOp::Assign || self.walking(name) || self.capturing > 0 {
                        self.refuse(name);
                    }
                    self.list_value(name, value);
                } else if op != AssignOp::Assign && self.is_tensor(target) {
                    // `total += v` is `total = total + v`.
                    self.holds(name, None);
                    self.operand(value);
                } else if op != AssignOp::Assign || !self.holds_alias(name, Some(value)) {
                    self.holds(name, (op == AssignOp::Assign).then_some(value));
                    self.visit_expr(arena, value);
                }
            }
            ExprKind::Subscript { object, index } => {
                if let Some(list) = self.candidate(object) {
                    // `xs[i] -= g` puts in the result of the operator, which
                    // is a new tensor, and only reads `g`.
                    let update = op != AssignOp::Assign;
                    if (update && !self.is_tensor(target))
                        || !matches!(arena.subscript(index), SubscriptKind::Index(_))
                        || self.walking(list)
                    {
                        self.refuse(list);
                    }
                    for_each_subscript_expr(arena, index, &mut |part| self.visit_expr(arena, part));
                    if update {
                        self.operand(value);
                    } else {
                        self.put_into(list, value);
                    }
                } else {
                    self.visit_expr(arena, target);
                    match self.facts.ty(object).strip_borrow() {
                        Type::Dict { .. } if op == AssignOp::Assign => self.put_into_dict(value),
                        Type::List(_) if op == AssignOp::Assign => self.put_into_slot(value),
                        // `xs[i] += v` only reads `v`.
                        _ if op != AssignOp::Assign && self.slots.is_some() => self.operand(value),
                        _ => self.visit_expr(arena, value),
                    }
                }
            }
            _ => {
                self.visit_expr(arena, target);
                self.visit_expr(arena, value);
            }
        }
    }
}

impl Visitor for Walk<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match *arena.stmt_kind(stmt) {
            StmtKind::VarDecl { pattern, value, .. } => match *arena.pattern_kind(pattern) {
                PatternKind::Ident(name) => {
                    self.bind(name);
                    *self.lets.entry(name).or_default() += 1;
                    if !self.candidates.contains(&name) {
                        if self.holds_alias(name, value) {
                            return;
                        }
                        self.holds(name, value);
                        if let Some(value) = value {
                            self.visit_expr(arena, value);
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
                PatternKind::Tuple(parts) => match value
                    .and_then(|value| Some((value, self.tuple_call(arena.patterns(parts), value)?)))
                {
                    Some((value, key)) => {
                        self.destructure(arena.patterns(parts), value, &key);
                        self.visit_expr(arena, value);
                    }
                    None => walk_stmt(self, arena, stmt),
                },
                _ => walk_stmt(self, arena, stmt),
            },
            StmtKind::Assign { target, op, value } => self.assign(target, op, value),
            StmtKind::For {
                pattern,
                iterable,
                body,
            } => {
                let outside = self.loops.len();
                self.loop_over(iterable, pattern);
                self.visit_block(arena, &body);
                self.loops.truncate(outside);
            }
            StmtKind::Return(value) if self.tuples.is_some() => {
                let items = value.and_then(|value| match *arena.expr_kind(unparen(arena, value)) {
                    ExprKind::TupleLiteral(items) => Some(arena.exprs(items)),
                    _ => None,
                });
                let returned = match items {
                    Some(items) if self.capturing == 0 => {
                        Some(items.iter().map(|&item| self.returned_item(items, item)).collect())
                    }
                    _ => {
                        walk_stmt(self, arena, stmt);
                        None
                    }
                };
                if let Some(tuples) = &mut self.tuples {
                    tuples.push(returned);
                }
            }
            StmtKind::Return(value) => {
                // Returning takes a reference for the caller.
                let value = value.filter(|_| self.capturing == 0);
                let returned = match value.and_then(|value| self.plain_name(value)) {
                    Some(name) => {
                        self.stray.insert(name);
                        Returned::Name(name)
                    }
                    None => {
                        let new = value.and_then(|value| self.new_value(value));
                        walk_stmt(self, arena, stmt);
                        new.map_or(Returned::Other, Returned::New)
                    }
                };
                self.returned.push(returned);
            }
            StmtKind::FnDef(def) => {
                self.bind(def.name);
                for param in arena.params(def.params) {
                    self.bind(param.name);
                }
                self.capturing += 1;
                walk_stmt(self, arena, stmt);
                self.capturing -= 1;
            }
            _ => walk_stmt(self, arena, stmt),
        }
    }

    fn visit_pattern(&mut self, arena: &AstArena, pattern: PatternId) {
        let mut names = HashSet::new();
        collect_pattern_syms(arena, pattern, &mut names);
        for name in names {
            self.bind(name);
        }
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        match *arena.expr_kind(expr) {
            // A use none of the other arms claimed.
            ExprKind::Ident(name) => {
                if self.candidates.contains(&name) {
                    self.refuse(name);
                } else if let Some(list) = self.loop_binding(name) {
                    self.refuse(list);
                } else {
                    self.stray.insert(name);
                    self.shared.insert(name);
                }
            }
            // Likewise an element or a slice.
            ExprKind::Subscript { object, index } => {
                match self.candidate(object) {
                    Some(list) => self.refuse(list),
                    None => self.visit_expr(arena, object),
                }
                for_each_subscript_expr(arena, index, &mut |part| self.visit_expr(arena, part));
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
                if matches!((self.facts.name)(member).as_str(), "shape" | "ndim") {
                    self.operand(object);
                } else {
                    self.visit_expr(arena, object);
                }
            }
            ExprKind::Call { callee, args } => self.call(callee, arena.args(args)),
            ExprKind::DictLiteral(pairs) if self.dicts_count => {
                for &(key, value) in arena.pair_exprs(pairs) {
                    // A bare name as a key is a string, not a use of it.
                    if !matches!(arena.expr_kind(key), ExprKind::Ident(_)) {
                        self.visit_expr(arena, key);
                    }
                    self.put_into_dict(value);
                }
            }
            ExprKind::FString(parts) => {
                for &part in arena.fstring_parts(parts) {
                    if let FStringPart::Expr(value) = part {
                        self.operand(value);
                    }
                }
            }
            ExprKind::ListComp {
                element,
                generators,
            } => self.comprehension(element, arena.comp_gens(generators), None),
            ExprKind::Lambda { params, .. } => {
                for param in arena.lambda_params(params) {
                    self.bind(param.name);
                }
                self.capturing += 1;
                walk_expr(self, arena, expr);
                self.capturing -= 1;
            }
            ExprKind::BlockExpr(_) => {
                self.capturing += 1;
                walk_expr(self, arena, expr);
                self.capturing -= 1;
            }
            _ => walk_expr(self, arena, expr),
        }
    }
}

/// Everything the walk of `body` finds.
fn walk<'a, 'f>(
    body: &[StmtId],
    facts: &'a Facts<'f>,
    candidates: HashSet<Symbol>,
    dicts_count: bool,
    slots: Option<Slots>,
    tuples: Option<Vec<Option<Vec<Returned>>>>,
    aliases: Option<Vec<(Symbol, Symbol)>>,
) -> Walk<'a, 'f> {
    let arena = facts.arena;
    let mut walk = Walk {
        facts,
        candidates,
        refused: HashSet::new(),
        bound: HashMap::new(),
        lets: HashMap::new(),
        assigns: HashMap::new(),
        values: Vec::new(),
        variables: Vec::new(),
        loops: Vec::new(),
        stray: HashSet::new(),
        named: HashSet::new(),
        shared: HashSet::new(),
        held: HashMap::new(),
        aliases,
        stored: Vec::new(),
        needs: Vec::new(),
        returned: Vec::new(),
        capturing: 0,
        dicts_count,
        in_dicts: HashSet::new(),
        slots,
        tuples,
    };
    for &stmt in body {
        walk.visit_stmt(arena, stmt);
    }
    walk
}

fn candidates(arena: &AstArena, body: &[StmtId]) -> HashSet<Symbol> {
    let mut candidates = Candidates::default();
    for &stmt in body {
        candidates.visit_stmt(arena, stmt);
    }
    candidates.0
}

impl Walk<'_, '_> {
    fn count(counts: &HashMap<Symbol, u32>, name: Symbol) -> u32 {
        counts.get(&name).copied().unwrap_or(0)
    }

    /// The names a block mentions are used in ways this walk does not follow:
    /// none of those lists is released, nor one sharing with it, no dict, slot
    /// or list source is keyed on one, and a list whose loop variable is one
    /// is kept.
    ///
    /// Reads that do not bind a name (`transient`) are left as found: inside
    /// a block every element read takes the plain `nsl_list_get`, which
    /// forfeits the slot's reference, so a later store outside the block
    /// releases nothing still held.
    fn used_in_blocks(&mut self, names: &HashSet<Symbol>) {
        self.refused.extend(names);
        self.shared.extend(names);
        self.stray.extend(names);
    }

    /// Whether a callee taken for its name is a local or a parameter instead.
    fn shadowed(&self, params: &HashSet<Symbol>) -> bool {
        self.named
            .iter()
            .any(|name| self.bound.contains_key(name) || params.contains(name))
    }

    /// The functions the tensors of `name` rest on, when the name is all that
    /// holds them: bound by nothing but `let`s and assignments, of new tensors
    /// only, and used only to read them.
    fn alone(&self, name: Symbol, params: &HashSet<Symbol>) -> Option<&HashSet<String>> {
        let lets = Self::count(&self.lets, name);
        let only = lets > 0
            && Self::count(&self.bound, name) == lets + Self::count(&self.assigns, name)
            && !self.candidates.contains(&name)
            && !params.contains(&name)
            && !self.shared.contains(&name);
        only.then(|| self.held.get(&name)?.as_ref()).flatten()
    }

    /// `name` and every name it shares tensors with through `a = b`.
    fn alias_group(&self, name: Symbol) -> HashSet<Symbol> {
        let aliases = self.aliases.as_deref().unwrap_or_default();
        let mut group = HashSet::from([name]);
        let mut next = vec![name];
        while let Some(member) = next.pop() {
            for &(a, b) in aliases {
                for (from, to) in [(a, b), (b, a)] {
                    if from == member && group.insert(to) {
                        next.push(to);
                    }
                }
            }
        }
        group
    }

    /// The functions the tensor a returned `name` holds rests on, when the
    /// caller's reference is the only one to outlive the function: the name and
    /// those it is aliased with are each [`Self::alone`] and in no list. Each
    /// took a reference of its own, and ends with the function.
    fn leaves_alone(
        &self,
        name: Symbol,
        params: &HashSet<Symbol>,
        listed: &HashSet<Symbol>,
    ) -> Option<Vec<String>> {
        let mut needs = Vec::new();
        for member in self.alias_group(name) {
            if listed.contains(&member) {
                return None;
            }
            needs.extend(self.alone(member, params)?.iter().cloned());
        }
        Some(needs)
    }

    /// The names put into a candidate list.
    fn listed_names(&self) -> HashSet<Symbol> {
        self.stored
            .iter()
            .filter_map(|(_, source)| match source {
                Source::Name(name) => Some(*name),
                Source::Element(_) => None,
            })
            .collect()
    }

    /// The candidates that are freed with their tensors.
    fn released(&mut self, params: &HashSet<Symbol>) -> HashSet<Symbol> {
        // A loop's variable names an element only inside that loop, so it must
        // be bound nowhere else and read nowhere else.
        for &(list, variable) in &self.variables {
            if Self::count(&self.bound, variable) != 1
                || self.stray.contains(&variable)
                || params.contains(&variable)
            {
                self.refused.insert(list);
            }
        }
        let mut released: HashSet<Symbol> = self
            .candidates
            .iter()
            .copied()
            .filter(|&name| {
                let lets = Self::count(&self.lets, name);
                let assigns = Self::count(&self.assigns, name);
                !self.refused.contains(&name)
                    && !params.contains(&name)
                    // Bound by nothing but its `let`s and assignments.
                    && Self::count(&self.bound, name) == lets + assigns
                    // An assignment must write the one slot its name has.
                    && (assigns == 0 || lets == 1)
            })
            .collect();
        for (list, functions) in &self.needs {
            if !functions.iter().all(|f| self.facts.new_returns.contains(f)) {
                released.remove(list);
            }
        }
        // A name that leaves the function takes its tensor to a caller that
        // may give it up once too often.
        let returned: HashSet<Symbol> = self
            .returned
            .iter()
            .filter_map(|returned| match returned {
                Returned::Name(name) => Some(*name),
                Returned::New(_) | Returned::Other => None,
            })
            .collect();
        // The lists that take each name, and those that share elements.
        let mut takers: HashMap<Symbol, Vec<Symbol>> = HashMap::new();
        let mut takes: HashMap<Symbol, Vec<Symbol>> = HashMap::new();
        let mut shares: HashMap<Symbol, Vec<Symbol>> = HashMap::new();
        // Asked once a name, however often it is put into a list.
        let mut new_names: HashMap<Symbol, bool> = HashMap::new();
        for (list, source) in &self.stored {
            match *source {
                Source::Name(name) => {
                    takers.entry(name).or_default().push(*list);
                    takes.entry(*list).or_default().push(name);
                    let new = *new_names.entry(name).or_insert_with(|| {
                        self.alone(name, params).is_some_and(|functions| {
                            functions.iter().all(|f| self.facts.new_returns.contains(f))
                        })
                    });
                    if !new || returned.contains(&name) {
                        released.remove(list);
                    }
                }
                Source::Element(source) => {
                    shares.entry(source).or_default().push(*list);
                    shares.entry(*list).or_default().push(source);
                }
            }
        }
        // A list that is not released may be read by anything, so what it holds
        // may be given up once too often: neither a list that shares a tensor
        // with it nor one that took a name it took can count on being alone.
        let mut refused: Vec<Symbol> =
            self.candidates.iter().copied().filter(|name| !released.contains(name)).collect();
        while let Some(list) = refused.pop() {
            for other in shares.get(&list).into_iter().flatten() {
                if released.remove(other) {
                    refused.push(*other);
                }
            }
            for name in takes.remove(&list).unwrap_or_default() {
                for taker in takers.remove(&name).unwrap_or_default() {
                    if released.remove(&taker) {
                        refused.push(taker);
                    }
                }
            }
        }
        released
    }
}

/// The lists of `body` that are freed with their tensors. `blocks` are the
/// names a block's lowering reaches ([`super::names_in_lowered_blocks`]).
pub(super) fn find(
    body: &[StmtId],
    params: &HashSet<Symbol>,
    facts: &Facts,
    blocks: &HashSet<Symbol>,
) -> TensorLists {
    let candidates = candidates(facts.arena, body);
    if candidates.is_empty() {
        return TensorLists::default();
    }
    let mut walk = walk(body, facts, candidates, false, None, None, None);
    walk.used_in_blocks(blocks);
    if walk.shadowed(params) {
        return TensorLists::default();
    }
    let names = walk.released(params);
    let values = walk
        .values
        .iter()
        .filter(|(name, _)| names.contains(name))
        .map(|&(_, value)| value)
        .collect();
    TensorLists { names, values }
}

/// The names of `body` whose tensors a dict may release the reference it takes
/// to: each is alone in the sense of a list's names, and is neither returned
/// nor put into a list.
pub(super) fn given_to_dicts(
    body: &[StmtId],
    params: &HashSet<Symbol>,
    facts: &Facts,
    blocks: &HashSet<Symbol>,
) -> HashSet<Symbol> {
    let mut walk = walk(body, facts, candidates(facts.arena, body), true, None, None, None);
    walk.used_in_blocks(blocks);
    if walk.shadowed(params) {
        return HashSet::new();
    }
    let elsewhere: HashSet<Symbol> = walk
        .stored
        .iter()
        .filter_map(|(_, source)| match source {
            Source::Name(name) => Some(*name),
            Source::Element(_) => None,
        })
        .chain(walk.returned.iter().filter_map(|returned| match returned {
            Returned::Name(name) => Some(*name),
            Returned::New(_) | Returned::Other => None,
        }))
        .collect();
    walk.in_dicts
        .iter()
        .copied()
        .filter(|name| {
            !elsewhere.contains(name)
                && walk.alone(*name, params).is_some_and(|functions| {
                    functions.iter().all(|f| facts.new_returns.contains(f))
                })
        })
        .collect()
}

/// What the slots of the lists in `body` may release.
pub(super) fn list_slots(
    body: &[StmtId],
    params: &HashSet<Symbol>,
    facts: &Facts,
    blocks: &HashSet<Symbol>,
) -> ListSlots {
    let mut walk = walk(body, facts, HashSet::new(), false, Some(Slots::default()), None, None);
    walk.used_in_blocks(blocks);
    let slots = walk.slots.take().unwrap_or_default();
    if walk.shadowed(params) {
        return ListSlots::default();
    }
    let returned: HashSet<Symbol> = walk
        .returned
        .iter()
        .filter_map(|returned| match returned {
            Returned::Name(name) => Some(*name),
            Returned::New(_) | Returned::Other => None,
        })
        .collect();
    // A name that alone holds its tensor, and does not leave with it.
    let kept = |name: Symbol| {
        !returned.contains(&name)
            && walk.alone(name, params).is_some_and(|functions| {
                functions.iter().all(|f| facts.new_returns.contains(f))
            })
    };
    // One that reads a slot is not also put into one.
    let bound = slots
        .reads
        .iter()
        .filter(|&(name, _)| !slots.listed.contains(name) && kept(*name))
        .flat_map(|(_, reads)| reads.iter().copied())
        .collect();
    let sources = slots
        .listed
        .iter()
        .copied()
        .filter(|&name| !slots.reads.contains_key(&name) && kept(name))
        .collect();
    ListSlots { transient: slots.transient, bound, sources }
}

/// The functions that must return new tensors for every `return` of this
/// function's body to, or `None` when one does not whatever they do.
pub(super) fn returns(def: &FnDef, facts: &Facts) -> Option<Vec<String>> {
    let arena = facts.arena;
    if !always_returns(arena, &def.body) {
        return None;
    }
    let body = arena.stmts(def.body.stmts);
    let params: HashSet<Symbol> = arena.params(def.params).iter().map(|param| param.name).collect();
    let walk = walk(body, facts, candidates(arena, body), false, None, None, Some(Vec::new()));
    if walk.shadowed(&params) {
        return None;
    }
    let listed = walk.listed_names();
    let mut needs = Vec::new();
    let mut named = HashSet::new();
    for returned in &walk.returned {
        match returned {
            Returned::New(functions) => needs.extend_from_slice(functions),
            // A name a list also took is not the caller's alone.
            Returned::Name(name) => {
                if named.insert(*name) {
                    needs.extend(walk.leaves_alone(*name, &params, &listed)?);
                }
            }
            Returned::Other => return None,
        }
    }
    (!walk.returned.is_empty()).then_some(needs)
}

/// For a body that returns a tuple literal on every path: what each position
/// rests on to be a new tensor of its own every time, or `None`.
pub(super) fn tuple_returns(def: &FnDef, facts: &Facts) -> Option<Vec<Option<Vec<String>>>> {
    let arena = facts.arena;
    if !always_returns(arena, &def.body) {
        return None;
    }
    let body = arena.stmts(def.body.stmts);
    let params: HashSet<Symbol> = arena.params(def.params).iter().map(|param| param.name).collect();
    let tuples = Some(Vec::new());
    let mut walk = walk(body, facts, candidates(arena, body), false, None, tuples, Some(Vec::new()));
    if walk.shadowed(&params) {
        return None;
    }
    let returns = walk.tuples.take()?.into_iter().collect::<Option<Vec<_>>>()?;
    let arity = returns.first()?.len();
    if returns.iter().any(|items| items.len() != arity) {
        return None;
    }
    let listed = walk.listed_names();
    let position = |i: usize| {
        let mut needs = Vec::new();
        for items in &returns {
            match &items[i] {
                Returned::New(functions) => needs.extend_from_slice(functions),
                // Each position takes a reference of its own, also where two
                // hold one tensor.
                Returned::Name(name) => {
                    needs.extend(walk.leaves_alone(*name, &params, &listed)?);
                }
                Returned::Other => return None,
            }
        }
        Some(needs)
    };
    Some((0..arity).map(position).collect())
}
