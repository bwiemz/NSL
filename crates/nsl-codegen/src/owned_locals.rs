//! Which names own a heap value that nothing else can reach, so that it can be
//! freed: a string, list, dict literal, struct or closure. (Tuples are
//! reference counted apart from these, see [`crate::tuple_ownership`].)
//!
//! An owning `let` gets a slot beside the variable. The slot holds the value
//! only when its expression allocated it, and is freed when the same `let`
//! (or an assignment to the name) runs again, and before the function returns.
//!
//! The rule is an allowlist. A name owns its values only when every use of it
//! reads the value and cannot keep its address. Any other use (an alias, an
//! argument to a function not known to only read it, an element of a
//! container, a capture) leaves the name alone, which leaks as before. A use
//! this walk allows by mistake is a use after free, so a form it does not know
//! is not allowed. Nor does a name bound again inside a loop over it own
//! anything: that `let` would free what the loop is walking.
//!
//! Some of the module's own functions are known to hand their caller a new
//! list or dict, or to only read one they are given: see [`call_facts`].
//!
//! `return name` moves a string, list or dict to the caller: that return frees
//! what every other name owns, and the values `name` held before.
//!
//! `b = a` of a list of plain values, where `b` gets a slot, is no alias to
//! fear: `b` takes a share of the list, which its slot gives back, so the use
//! of `a` is a read.
//!
//! Nor is `xs.append(a)` or `xs[i] = a` of such a list: the slot of `xs` takes a
//! reference of its own, which it gives up when it is written over or `xs` is
//! freed, so the use of `a` is a read too. And `let n = xs[i]` takes one for
//! `n`, where `n` gets a slot, and leaves the slot of `xs` its own. Any other
//! read of that slot forfeits it, in the runtime, so the list in it leaks
//! rather than being freed under the reader.
//!
//! A `for` or a comprehension over a dict of plain values reads it too: the
//! loop walks a list of the keys, not the dict. But the loop variable is the
//! address of a key the dict holds, which the body may put anywhere, so a dict
//! walked so is freed without its keys ([`Heap::WalkedDict`]).
//!
//! A closure is reference counted, so the name only drops its own reference:
//! one that another closure captured lives on in that closure.
//!
//! A `train`, `grad` or `distill` block is lowered in ways this walk does not
//! follow, so a name one mentions owns nothing but closures (see
//! [`names_in_lowered_blocks`]).
//!
//! A list of tensors may hold a reference to each and be freed with them,
//! which has rules of its own: see [`tensor_lists`].

use std::collections::{HashMap, HashSet};

use cranelift_codegen::ir::types as cl_types;
use cranelift_codegen::ir::InstBuilder;
use cranelift_frontend::{FunctionBuilder, Variable};
use nsl_ast::expr::{Arg, Expr, ExprKind, FStringPart, SubscriptKind};
use nsl_ast::operator::{AssignOp, BinOp};
use nsl_ast::pattern::{Pattern, PatternKind};
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::block::TrainSection;
use nsl_ast::visitor::{walk_expr, walk_pattern, walk_stmt, Visitor};
use nsl_ast::{NodeId, Symbol};
use nsl_semantic::types::Type;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::dict_lifetime::collect_pattern_syms;
use crate::error::CodegenError;
use crate::new_tensors::{Rests, Values};
use crate::tuple_ownership::unparen;

mod call_facts;
mod tensor_lists;

pub(crate) use call_facts::CallFacts;

/// What a slot holds, which decides how it is freed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Heap {
    Str,
    /// Freeing it leaves its elements alone, but for the lists its slots have
    /// references of their own to. (A tuple is reference counted, see
    /// [`crate::tuple_ownership`].)
    List,
    /// A list of tensors that holds a reference to each element, and releases
    /// them when it is freed.
    TensorList,
    /// A dict and its keys, not its values.
    Dict,
    /// A dict that is walked: not its keys either, which the loop variable
    /// points into, and whatever was given the loop variable.
    WalkedDict,
    Struct,
    Closure,
}

impl Heap {
    /// Whether `return name` hands this to the caller, so that the name's
    /// other values can still be freed.
    fn can_move(self) -> bool {
        matches!(self, Heap::Str | Heap::List | Heap::Dict | Heap::WalkedDict)
    }

    fn free_fn(self) -> &'static str {
        match self {
            Heap::Str => "nsl_string_free",
            Heap::List => "nsl_list_free",
            Heap::TensorList => "nsl_list_release_tensors",
            Heap::Dict => "nsl_dict_free",
            Heap::WalkedDict => "nsl_dict_free_keep_keys",
            Heap::Struct => "nsl_free",
            Heap::Closure => "nsl_closure_release",
        }
    }
}

/// Where a name's value is kept to be freed.
#[derive(Debug, Clone, Copy)]
struct Slot {
    name: Symbol,
    heap: Heap,
    /// A counted read `let n = xs[i]` fills it.
    reads: bool,
}

impl Slot {
    fn free_fn(&self) -> &'static str {
        // A read may have found something that is no list in the slot it read.
        if self.reads { "nsl_list_release" } else { self.heap.free_fn() }
    }
}

/// A `let` or assignment that writes a slot.
#[derive(Debug, Clone, Copy)]
struct Store {
    name: Symbol,
    slot: usize,
    /// The statement's value is newly allocated, so the slot takes it.
    /// Otherwise the slot is cleared: a literal, or a value made elsewhere.
    fresh: bool,
    /// The read `xs[i]` that takes the slot's reference, where one does.
    read: Option<NodeId>,
}

#[derive(Debug, Default)]
struct Plan {
    /// One per owning `let` site, in source order.
    slots: Vec<Slot>,
    /// By statement.
    stores: HashMap<NodeId, Store>,
    /// Names whose lists are freed with their tensors.
    tensor_lists: HashSet<Symbol>,
    /// The list literals and comprehensions those names are bound to.
    tensor_list_values: HashSet<NodeId>,
    /// Names whose tensors a dict that takes a reference to them may release.
    dict_values: HashSet<Symbol>,
    /// What the other lists may release.
    list_slots: tensor_lists::ListSlots,
    /// The `b = a` statements where `b`'s slot takes a share of `a`'s list.
    shares: HashSet<NodeId>,
    /// The values `append` and `xs[i] = v` store with a reference of the list's
    /// own. What the walk took for a read on that account is exactly these.
    counted_stores: HashSet<NodeId>,
    /// The reads `xs[i]` that take a reference for the name they are bound to.
    counted_reads: HashSet<NodeId>,
}

/// A function body's slots.
#[derive(Default)]
pub(crate) struct OwnedSlots {
    plan: Plan,
    vars: Vec<Variable>,
    /// The counted reads emitted with their reference.
    read: HashSet<NodeId>,
}

impl OwnedSlots {
    /// Whether `list` names a list that is freed with its tensors: what is
    /// put in it takes a reference of the list's own.
    pub(crate) fn holds_tensors(&self, list: &Expr) -> bool {
        matches!(unparen(list).kind, ExprKind::Ident(name) if self.plan.tensor_lists.contains(&name))
    }

    /// Whether the list literal or comprehension `value` makes such a list.
    pub(crate) fn takes_tensors(&self, value: NodeId) -> bool {
        self.plan.tensor_list_values.contains(&value)
    }

    /// Whether a dict may release the reference it takes to the tensor `name`
    /// holds: nothing holds that tensor without a reference of its own.
    pub(crate) fn releases_from_dict(&self, name: Symbol) -> bool {
        self.plan.dict_values.contains(&name)
    }

    /// The same for a slot of a list, see [`tensor_lists::list_slots`].
    pub(crate) fn releases_from_list(&self, name: Symbol) -> bool {
        self.plan.list_slots.sources.contains(&name)
    }

    /// Whether the value of the read `id` is done with when its statement
    /// ends.
    pub(crate) fn reads_for_the_statement(&self, id: NodeId) -> bool {
        self.plan.list_slots.transient.contains(&id)
    }

    /// Whether the name the read `id` is bound to takes a reference.
    pub(crate) fn reads_for_a_name(&self, id: NodeId) -> bool {
        self.plan.list_slots.bound.contains(&id)
    }

    /// Whether `append` or `xs[i] = v` gives the list a reference of its own to
    /// the value `v` of this id.
    pub(crate) fn counts_store(&self, v: NodeId) -> bool {
        self.plan.counted_stores.contains(&v)
    }

    /// Whether the read `id` is to take a reference to the list it reads, for
    /// the name it is bound to. The caller emits it so.
    pub(crate) fn counts_read(&mut self, id: NodeId) -> bool {
        let counts = self.plan.counted_reads.contains(&id);
        if counts {
            self.read.insert(id);
        }
        counts
    }

    /// Whether `value` names something freed as a list, which a list may only
    /// be given with a reference of its own.
    pub(crate) fn frees_list(&self, value: &Expr) -> bool {
        matches!(unparen(value).kind, ExprKind::Ident(name)
            if self.plan.slots.iter().any(|slot| slot.name == name && slot.heap == Heap::List))
    }
}

/// A value that owns nothing.
fn plain(ty: &Type) -> bool {
    matches!(ty, Type::Int | Type::Float | Type::Bool | Type::Str)
}

/// A list whose elements own nothing. Only such a list is given references of
/// their own by slots and names, so that releasing one releases nothing else.
fn plain_list(ty: &Type) -> bool {
    matches!(ty, Type::List(elem) if plain(elem))
}

/// The list or dict of plain values `ty` is: what a function can be known to
/// make, or to only read.
fn container(ty: &Type) -> Option<Heap> {
    match ty {
        Type::List(elem) if plain(elem) => Some(Heap::List),
        Type::Dict(key, value) if **key == Type::Str && plain(value) => Some(Heap::Dict),
        _ => None,
    }
}

/// What the walk asks the compiler.
struct Facts<'a> {
    node_type: &'a dyn Fn(NodeId) -> Type,
    name: &'a dyn Fn(Symbol) -> String,
    is_user_function: &'a dyn Fn(&str) -> bool,
    /// The function only returns closures it makes there and then.
    returns_new_closure: &'a dyn Fn(&str) -> bool,
    /// The function is known not to keep its argument of that number.
    reads_argument: &'a dyn Fn(&str, usize) -> bool,
    /// The same by the stricter rules a list slot is released on: nor does it
    /// hand back that very tensor.
    reads_slot_argument: &'a dyn Fn(&str, usize) -> bool,
    /// A function, or a model method by its `Model::method` key, that is
    /// called as written: what is known of its body holds of the call.
    is_plain_function: &'a dyn Fn(&str) -> bool,
    /// Whether a tensor is new, given that what it adds to the rests holds.
    new_value: &'a dyn Fn(&Expr, &mut Rests) -> bool,
    /// The functions every return of which is a new tensor.
    new_returns: &'a HashSet<String>,
}

impl Facts<'_> {
    /// The type codegen dispatches this expression on.
    fn ty(&self, expr: &Expr) -> Type {
        (self.node_type)(expr.id)
    }

    /// `str(x)` and `f"{x}"` hand a string, borrowed or not, back as it is.
    fn passes_through(&self, expr: &Expr) -> bool {
        *self.ty(expr).strip_borrow() == Type::Str
    }

    /// The builtin `builtin`, not a function the program defines by that name.
    fn calls_builtin(&self, callee: Symbol, builtins: &[&str]) -> bool {
        let name = (self.name)(callee);
        builtins.contains(&name.as_str()) && !(self.is_user_function)(&name)
    }

    /// What `expr` allocates, when its value is always new and unshared.
    fn allocates(&self, expr: &Expr) -> Option<Heap> {
        let text_of = |value: &Expr| {
            if self.passes_through(value) {
                self.allocates(value).filter(|heap| *heap == Heap::Str)
            } else {
                Some(Heap::Str)
            }
        };
        match &expr.kind {
            ExprKind::Paren(inner) => self.allocates(inner),
            ExprKind::ListLiteral(_) | ExprKind::ListComp { .. } | ExprKind::Range { .. } => {
                Some(Heap::List)
            }
            ExprKind::DictLiteral(_) => Some(Heap::Dict),
            // Releasing the static value of a lambda that captures nothing
            // does nothing.
            ExprKind::Lambda { .. } => Some(Heap::Closure),
            ExprKind::FString(parts) => match parts.as_slice() {
                [FStringPart::Expr(value)] => text_of(value),
                _ => (parts.len() >= 2).then_some(Heap::Str),
            },
            ExprKind::BinaryOp { left, op: BinOp::Add | BinOp::Mul, right } => {
                (self.ty(left) == Type::Str || self.ty(right) == Type::Str).then_some(Heap::Str)
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Ident(sym) => {
                    if self.calls_builtin(*sym, &["str"]) {
                        match args.as_slice() {
                            [arg] => text_of(&arg.value),
                            _ => None,
                        }
                    } else if (self.returns_new_closure)(&(self.name)(*sym)) {
                        Some(Heap::Closure)
                    } else {
                        // A struct's constructor, which carries its name.
                        match self.ty(expr) {
                            Type::Struct { name, .. } if name == *sym => {
                                Some(Heap::Struct)
                            }
                            _ => None,
                        }
                    }
                }
                ExprKind::MemberAccess { object, member } if self.ty(object) == Type::Str => {
                    match (self.name)(*member).as_str() {
                        "upper" | "lower" | "strip" | "replace" | "join" => Some(Heap::Str),
                        "split" => Some(Heap::List),
                        _ => None,
                    }
                }
                _ => None,
            },
            ExprKind::Subscript { object, index } => match (self.ty(object), &**index) {
                (Type::Str, SubscriptKind::Index(_) | SubscriptKind::Slice { .. }) => {
                    Some(Heap::Str)
                }
                (Type::List(_), SubscriptKind::Slice { .. }) => Some(Heap::List),
                _ => None,
            },
            ExprKind::MemberAccess { object, member } => {
                (self.ty(object).is_tensor() && (self.name)(*member) == "shape")
                    .then_some(Heap::List)
            }
            _ => None,
        }
    }
}

struct Binding {
    stmt: NodeId,
    name: Symbol,
    is_let: bool,
    heap: Option<Heap>,
    /// `heap` is by what is known of a function, not by the form of the value.
    called: bool,
}

/// Every name a `train`, `grad` or `distill` block among `body` mentions, at
/// any depth: read, assigned, bound, or taken as a parameter. The block
/// lowerings free tensors and rewrite statements in ways the ownership walks
/// do not follow, so no slot, tensor list, dict value or list source is keyed
/// on one of these names. A block reaches a container only by naming it.
pub(crate) fn names_in_lowered_blocks(body: &[Stmt]) -> HashSet<Symbol> {
    #[derive(Default)]
    struct Mentions {
        names: HashSet<Symbol>,
        depth: u32,
    }
    impl Mentions {
        /// What [`walk_stmt`] does not reach of a block.
        fn unwalked(&mut self, stmt: &Stmt) {
            let sections = match &stmt.kind {
                StmtKind::TrainBlock(block) => {
                    block.config.iter().for_each(|arg| self.visit_expr(&arg.value));
                    &block.sections
                }
                StmtKind::DistillBlock(block) => {
                    let settings = block.config.iter().chain(&block.loss);
                    settings.for_each(|arg| self.visit_expr(&arg.value));
                    &block.sections
                }
                _ => return,
            };
            for section in sections {
                match section {
                    TrainSection::Step { param, .. } | TrainSection::Eval { param, .. } => {
                        self.names.insert(*param);
                    }
                    TrainSection::Callbacks(callbacks) => {
                        let params = callbacks.iter().flat_map(|callback| &callback.params);
                        self.names.extend(params.map(|param| param.name));
                    }
                    _ => {}
                }
            }
        }
    }
    impl Visitor for Mentions {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            let kind = match &stmt.kind {
                StmtKind::Decorated { stmt, .. } => &stmt.kind,
                kind => kind,
            };
            let enters = matches!(
                kind,
                StmtKind::GradBlock(_) | StmtKind::TrainBlock(_) | StmtKind::DistillBlock(_)
            );
            self.depth += u32::from(enters);
            self.unwalked(stmt);
            if let StmtKind::FnDef(def) = &stmt.kind
                && self.depth > 0
            {
                self.names.insert(def.name);
                self.names.extend(def.params.iter().map(|param| param.name));
            }
            walk_stmt(self, stmt);
            self.depth -= u32::from(enters);
        }

        fn visit_pattern(&mut self, pattern: &Pattern) {
            if self.depth > 0 {
                collect_pattern_syms(pattern, &mut self.names);
            }
            walk_pattern(self, pattern);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if self.depth > 0 {
                match &expr.kind {
                    ExprKind::Ident(name) => {
                        self.names.insert(*name);
                    }
                    ExprKind::Lambda { params, .. } => {
                        self.names.extend(params.iter().map(|param| param.name));
                    }
                    _ => {}
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut mentions = Mentions::default();
    for stmt in body {
        mentions.visit_stmt(stmt);
    }
    mentions.names
}

struct Scan<'a, 'f> {
    facts: &'a Facts<'f>,
    bindings: Vec<Binding>,
    /// Names used in a way that may keep the value's address.
    escaped: HashSet<Symbol>,
    /// Names only read, but from a lambda, a nested function or a block
    /// expression. A closure holds a reference of its own on a function value
    /// it captures; on nothing else here.
    captured: HashSet<Symbol>,
    /// Lists, strings and dicts of plain values that a `for` walks.
    iterated: HashSet<Symbol>,
    /// Those of the loops the walk is inside.
    walking: Vec<Symbol>,
    /// Names a `return` hands over as they are.
    returned: HashSet<Symbol>,
    /// Every name bound in the body.
    bound: HashSet<Symbol>,
    /// `b = a` statements to take as shares, with `a` only read.
    aliases: HashSet<NodeId>,
    /// Those to take as any other use of `a`, since `b` gets no slot.
    refused: &'a HashSet<NodeId>,
    /// Whether lists and names take references of their own to lists here.
    counts: bool,
    /// Whether `b = a` may be a share: not where the walk is after what a
    /// function keeps of its parameters.
    shares: bool,
    /// What is known of the module's functions, where it is to be used.
    calls: Option<&'a CallFacts>,
    /// Functions whose facts are not to be used: the body binds their names.
    withheld: HashSet<Symbol>,
    /// Functions whose facts the walk used.
    relied: HashSet<Symbol>,
    /// Names of dicts lent to a function, which may hold their keys, having
    /// walked them.
    keys_outside: HashSet<Symbol>,
    /// See [`Plan::counted_stores`], and the names of those values.
    stored: HashSet<NodeId>,
    stored_names: HashSet<Symbol>,
    /// Each `let n = xs[i]` where `n` may take a reference: the statement, and
    /// the read.
    reads: HashMap<NodeId, NodeId>,
    /// Callees taken for what their name says: a builtin, or a struct.
    named_callees: HashSet<Symbol>,
    /// Inside a lambda, a nested function or a block expression.
    capturing: u32,
    /// A `train`, `grad` or `distill` block, which keeps what a function
    /// returns from counting as new.
    lowered: bool,
    /// [`names_in_lowered_blocks`]. Closures are only ever made and released
    /// by the statements themselves, so theirs are still released.
    in_blocks: HashSet<Symbol>,
    /// A `quant` or `serve` block, which this walk does not follow at all.
    opaque: bool,
}

impl<'a, 'f> Scan<'a, 'f> {
    fn of(body: &[Stmt], facts: &'a Facts<'f>, refused: &'a HashSet<NodeId>, counts: bool) -> Self {
        Self::new(body, facts, refused, counts).walk(body)
    }

    /// A walk of `body` that has not begun, with no function's facts.
    fn new(body: &[Stmt], facts: &'a Facts<'f>, refused: &'a HashSet<NodeId>, counts: bool) -> Self {
        Scan {
            facts,
            bindings: Vec::new(),
            escaped: HashSet::new(),
            captured: HashSet::new(),
            iterated: HashSet::new(),
            walking: Vec::new(),
            returned: HashSet::new(),
            bound: HashSet::new(),
            aliases: HashSet::new(),
            refused,
            counts,
            shares: true,
            calls: None,
            withheld: HashSet::new(),
            relied: HashSet::new(),
            keys_outside: HashSet::new(),
            stored: HashSet::new(),
            stored_names: HashSet::new(),
            reads: HashMap::new(),
            named_callees: HashSet::new(),
            capturing: 0,
            lowered: false,
            in_blocks: names_in_lowered_blocks(body),
            opaque: false,
        }
    }

    fn walk(mut self, body: &[Stmt]) -> Self {
        for stmt in body {
            self.visit_stmt(stmt);
        }
        self
    }

    /// What is known of the function the name `sym` calls.
    fn known(&self, sym: Symbol) -> Option<&'a call_facts::Summary> {
        let calls = self.calls.filter(|_| !self.withheld.contains(&sym))?;
        calls.get(&(self.facts.name)(sym))
    }
}

impl Scan<'_, '_> {
    /// Whether the statement `stmt`, binding a name to `value`, is taken as a
    /// share of another name's list. Not of a list that may hold tensors: one
    /// freed with its tensors releases them however many names share it.
    fn takes_share(&mut self, stmt: NodeId, value: &Expr) -> bool {
        let takes = self.shares
            && plain_list(&self.facts.ty(value))
            && self.capturing == 0
            && matches!(unparen(value).kind, ExprKind::Ident(_))
            && !self.refused.contains(&stmt);
        if takes {
            self.aliases.insert(stmt);
        }
        takes
    }

    /// What `expr` allocates: [`Facts::allocates`], or the list or dict a
    /// function makes for its caller.
    fn allocates(&mut self, expr: &Expr) -> Option<Heap> {
        if let Some(heap) = self.facts.allocates(expr) {
            return Some(heap);
        }
        let expr = unparen(expr);
        let ExprKind::Call { callee, .. } = &expr.kind else {
            return None;
        };
        // Not `(f)(x)`, which calls the value `f` holds.
        let ExprKind::Ident(sym) = callee.kind else {
            return None;
        };
        let heap = self.known(sym)?.result?;
        if container(&self.facts.ty(expr)) != Some(heap) {
            return None;
        }
        self.relied.insert(sym);
        Some(heap)
    }

    /// [`Self::allocates`] for a `let` or an assignment, and whether it is by
    /// what is known of a function: see [`Binding::called`].
    fn allocates_for(&mut self, value: &Expr) -> (Option<Heap>, bool) {
        if let Some(heap) = self.facts.allocates(value) {
            return (Some(heap), false);
        }
        let heap = self.allocates(value);
        (heap, heap.is_some())
    }

    /// Whether `callee` names a function that only reads the list or dict it is
    /// given as argument `i` of `count`.
    fn only_reads(&mut self, callee: &Expr, count: usize, i: usize) -> bool {
        let ExprKind::Ident(sym) = callee.kind else {
            return false;
        };
        let reads = self.known(sym).is_some_and(|f| f.lends.len() == count && f.lends[i])
            && matches!(self.facts.ty(callee), Type::Function { params, .. }
                if params.get(i).is_some_and(|param| container(param).is_some()));
        if reads {
            self.relied.insert(sym);
        }
        reads
    }

    /// The read `xs[i]` a `let` of `value` may take a reference of its own to:
    /// a plain list, out of a list.
    fn counted_read(&self, value: &Expr) -> Option<NodeId> {
        let value = unparen(value);
        let ExprKind::Subscript { object, index } = &value.kind else {
            return None;
        };
        let counted = self.counts
            && self.capturing == 0
            && matches!(**index, SubscriptKind::Index(_))
            && matches!(self.facts.ty(object), Type::List(elem) if plain_list(&elem));
        counted.then_some(value.id)
    }

    /// `value`, which `append` or `xs[i] = value` puts in the list `object`. A
    /// name of a plain list is only read where the list takes a reference.
    fn store_in(&mut self, object: &Expr, value: &Expr) {
        match unparen(value).kind {
            ExprKind::Ident(name)
                if self.counts
                    && self.capturing == 0
                    && matches!(self.facts.ty(object), Type::List(_))
                    && plain_list(&self.facts.ty(value)) =>
            {
                self.stored.insert(value.id);
                self.stored_names.insert(name);
                self.read(value);
            }
            _ => self.visit_expr(value),
        }
    }

    /// A use of `expr` that reads it and keeps nothing.
    fn read(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Paren(inner) => self.read(inner),
            ExprKind::Ident(sym) => {
                if self.capturing > 0 {
                    self.captured.insert(*sym);
                }
            }
            _ => self.visit_expr(expr),
        }
    }

    fn bind(&mut self, pattern: &Pattern) {
        let mut syms = HashSet::new();
        collect_pattern_syms(pattern, &mut syms);
        self.bound.extend(syms.iter().copied());
        self.escaped.extend(syms);
    }

    /// The iterable of a `for` or a comprehension. A list's elements are
    /// copied out one by one, and so are a string's characters. A dict's keys
    /// are listed for the loop, which keeps nothing of the dict but the keys;
    /// one of anything but plain values is left alone.
    fn walk_over(&mut self, iterable: &Expr) {
        let walked = |ty: Type| match ty {
            Type::List(_) | Type::Str => true,
            Type::Dict(_, value) => plain(&value),
            _ => false,
        };
        match &iterable.kind {
            ExprKind::Ident(sym) if walked(self.facts.ty(iterable)) => {
                self.iterated.insert(*sym);
                self.read(iterable);
            }
            _ => self.visit_expr(iterable),
        }
    }

    fn call(&mut self, callee: &Expr, args: &[Arg]) {
        match &callee.kind {
            ExprKind::Ident(sym) if self.facts.calls_builtin(*sym, &["print", "len", "str", "int", "float"]) => {
                self.named_callees.insert(*sym);
                let is_str = self.facts.calls_builtin(*sym, &["str"]);
                for arg in args {
                    if is_str && self.facts.passes_through(&arg.value) {
                        self.visit_expr(&arg.value);
                    } else {
                        self.read(&arg.value);
                    }
                }
            }
            ExprKind::MemberAccess { object, member } => {
                let method = (self.facts.name)(*member);
                let (reads_object, reads_args) = match self.facts.ty(object) {
                    Type::Str => {
                        let known = matches!(
                            method.as_str(),
                            "upper" | "lower" | "strip" | "split" | "join" | "replace" | "find"
                                | "startswith" | "endswith" | "contains"
                        );
                        (known, known)
                    }
                    // What is appended is kept by the list.
                    Type::List(_) => (matches!(method.as_str(), "append" | "push" | "len"), false),
                    // The runtime copies the dimensions out of a shape list
                    // and keeps nothing (see `free_shape_literal`).
                    ref ty if ty.is_tensor() => {
                        (false, matches!(method.as_str(), "reshape" | "expand"))
                    }
                    _ => (false, false),
                };
                if reads_object {
                    self.read(object);
                } else {
                    self.visit_expr(object);
                }
                let appends = matches!(method.as_str(), "append" | "push") && args.len() == 1;
                for arg in args {
                    if reads_args {
                        self.read(&arg.value);
                    } else if appends {
                        self.store_in(object, &arg.value);
                    } else {
                        self.visit_expr(&arg.value);
                    }
                }
            }
            // `map` and `filter` call the function they are given and drop it.
            ExprKind::Ident(sym) if self.facts.calls_builtin(*sym, &["map", "filter"]) => {
                self.named_callees.insert(*sym);
                for (i, arg) in args.iter().enumerate() {
                    if i == 0 {
                        self.read(&arg.value);
                    } else {
                        self.visit_expr(&arg.value);
                    }
                }
            }
            // Calling a closure reads it, and so does handing one to a
            // function that does not keep it, or a list or dict to one that
            // only reads it.
            _ => {
                self.read(callee);
                for (i, arg) in args.iter().enumerate() {
                    if let ExprKind::Ident(sym) = &callee.kind
                        && matches!(self.facts.ty(&arg.value), Type::Function { .. })
                        && (self.facts.reads_argument)(&(self.facts.name)(*sym), i)
                    {
                        self.named_callees.insert(*sym);
                        self.read(&arg.value);
                    } else if let ExprKind::Ident(name) = unparen(&arg.value).kind
                        && self.only_reads(callee, args.len(), i)
                    {
                        self.keys_outside.insert(name);
                        self.read(&arg.value);
                    } else {
                        self.visit_expr(&arg.value);
                    }
                }
            }
        }
    }
}

impl Visitor for Scan<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::QuantBlock(_) | StmtKind::ServeBlock(_) => self.opaque = true,
            StmtKind::GradBlock(_) => {
                self.lowered = true;
                walk_stmt(self, stmt);
            }
            // The walk below does not reach a block's settings.
            StmtKind::TrainBlock(block) => {
                self.lowered = true;
                for arg in &block.config {
                    self.visit_expr(&arg.value);
                }
                walk_stmt(self, stmt);
            }
            StmtKind::DistillBlock(block) => {
                self.lowered = true;
                for arg in block.config.iter().chain(&block.loss) {
                    self.visit_expr(&arg.value);
                }
                walk_stmt(self, stmt);
            }
            StmtKind::VarDecl { pattern, value, .. } => {
                let mut shares = false;
                if let PatternKind::Ident(sym) = &pattern.kind {
                    self.bound.insert(*sym);
                    // A `let` in a loop body is not scoped at run time: the
                    // loop around this one can walk what it bound last, and
                    // binding again would free that mid-walk.
                    if self.capturing > 0 || self.walking.contains(sym) {
                        self.escaped.insert(*sym);
                    }
                    shares = value.as_ref().is_some_and(|v| self.takes_share(stmt.id, v));
                    let read = value.as_ref().and_then(|v| self.counted_read(v));
                    self.reads.extend(read.map(|read| (stmt.id, read)));
                    let (heap, called) = match value {
                        _ if shares || read.is_some() => (Some(Heap::List), false),
                        Some(value) => self.allocates_for(value),
                        None => (None, false),
                    };
                    let binding = Binding { stmt: stmt.id, name: *sym, is_let: true, heap, called };
                    self.bindings.push(binding);
                } else {
                    self.bind(pattern);
                }
                match value {
                    Some(value) if shares => self.read(value),
                    Some(value) => self.visit_expr(value),
                    None => {}
                }
            }
            StmtKind::Assign { target, op, value } => {
                // `s += x` on a str is `s = s + x`: a new string that holds
                // a copy of both.
                let appends = matches!(target.kind, ExprKind::Ident(_))
                    && *op == AssignOp::AddAssign
                    && self.capturing == 0
                    && self.facts.ty(target) == Type::Str;
                let shares = matches!(target.kind, ExprKind::Ident(_))
                    && *op == AssignOp::Assign
                    && self.takes_share(stmt.id, value);
                if let ExprKind::Ident(sym) = &target.kind {
                    if !appends && (*op != AssignOp::Assign || self.capturing > 0) {
                        self.escaped.insert(*sym);
                    }
                    let (heap, called) = if appends {
                        (Some(Heap::Str), false)
                    } else if shares {
                        (Some(Heap::List), false)
                    } else {
                        self.allocates_for(value)
                    };
                    let binding = Binding { stmt: stmt.id, name: *sym, is_let: false, heap, called };
                    self.bindings.push(binding);
                } else {
                    // `xs[i] = v` and `p.a = v` read the object.
                    self.visit_expr(target);
                }
                match &target.kind {
                    ExprKind::Subscript { object, index }
                        if *op == AssignOp::Assign
                            && matches!(**index, SubscriptKind::Index(_)) =>
                    {
                        self.store_in(object, value);
                    }
                    _ if appends || shares => self.read(value),
                    _ => self.visit_expr(value),
                }
            }
            StmtKind::For { pattern, iterable, body } => {
                self.bind(pattern);
                self.walk_over(iterable);
                let outside = self.walking.len();
                if let ExprKind::Ident(sym) = iterable.kind {
                    self.walking.push(sym);
                }
                self.visit_block(body);
                self.walking.truncate(outside);
            }
            StmtKind::Return(Some(value))
                if self.capturing == 0 && matches!(unparen(value).kind, ExprKind::Ident(_)) =>
            {
                if let ExprKind::Ident(sym) = unparen(value).kind {
                    self.returned.insert(sym);
                }
            }
            StmtKind::WhileLet { pattern, .. } => {
                self.bind(pattern);
                walk_stmt(self, stmt);
            }
            StmtKind::Match { arms, .. } => {
                for arm in arms {
                    self.bind(&arm.pattern);
                }
                walk_stmt(self, stmt);
            }
            StmtKind::FnDef(def) => {
                self.bound.insert(def.name);
                self.bound.extend(def.params.iter().map(|p| p.name));
                self.capturing += 1;
                walk_stmt(self, stmt);
                self.capturing -= 1;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_pattern(&mut self, pattern: &Pattern) {
        self.bind(pattern);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            // A use none of the arms below claimed.
            ExprKind::Ident(sym) => {
                self.escaped.insert(*sym);
            }
            ExprKind::Lambda { params, .. } => {
                self.bound.extend(params.iter().map(|p| p.name));
                self.capturing += 1;
                walk_expr(self, expr);
                self.capturing -= 1;
            }
            ExprKind::BlockExpr(_) => {
                self.capturing += 1;
                walk_expr(self, expr);
                self.capturing -= 1;
            }
            // An element, a field or a slice is copied out of its holder.
            ExprKind::Subscript { object, index } => {
                self.read(object);
                for part in index.exprs() {
                    self.read(part);
                }
            }
            ExprKind::MemberAccess { object, .. } => self.read(object),
            // `x |> f` calls `f`.
            ExprKind::Pipe { left, right } if matches!(right.kind, ExprKind::Ident(_)) => {
                self.visit_expr(left);
                self.read(right);
            }
            // `x |> f(y)` passes `f` the left side first, so no argument is at
            // the parameter its place says: nothing known of a function is
            // used there.
            ExprKind::Pipe { left, right } => {
                self.visit_expr(left);
                let calls = self.calls.take();
                self.visit_expr(right);
                self.calls = calls;
            }
            // Not `and` / `or`, which can hand an operand back.
            ExprKind::BinaryOp {
                left,
                op:
                    BinOp::Add
                    | BinOp::Mul
                    | BinOp::Eq
                    | BinOp::NotEq
                    | BinOp::Lt
                    | BinOp::Gt
                    | BinOp::LtEq
                    | BinOp::GtEq
                    | BinOp::In,
                right,
            } => {
                self.read(left);
                self.read(right);
            }
            ExprKind::FString(parts) => {
                for part in parts {
                    if let FStringPart::Expr(value) = part {
                        if parts.len() >= 2 || !self.facts.passes_through(value) {
                            self.read(value);
                        } else {
                            self.visit_expr(value);
                        }
                    }
                }
            }
            ExprKind::ListComp { element, generators } => {
                for generator in generators {
                    self.walk_over(&generator.iterable);
                    self.bind(&generator.pattern);
                    for condition in &generator.conditions {
                        self.visit_expr(condition);
                    }
                }
                self.visit_expr(element);
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(sym) = &callee.kind
                    && matches!(self.facts.allocates(expr), Some(Heap::Struct | Heap::Closure))
                {
                    self.named_callees.insert(*sym);
                }
                self.call(callee, args);
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// The ways out of a body: its `return`s and its end.
fn exits(body: &[Stmt]) -> usize {
    struct Returns(usize);
    impl Visitor for Returns {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt.kind {
                // Its returns are its own.
                StmtKind::FnDef(_) => return,
                StmtKind::Return(_) => self.0 += 1,
                _ => {}
            }
            walk_stmt(self, stmt);
        }
    }
    let mut returns = Returns(1);
    for stmt in body {
        returns.visit_stmt(stmt);
    }
    returns.0
}

/// Every way out of a body frees every slot, and each of those frees is
/// compiled. Where there would be more than this, the body is planned without
/// what is known of functions, which is what gives a call's result or a lent
/// list its slot.
const MOST_FREES: usize = 10_000;

/// `release_tensors`: whether a list may be freed with its tensors here.
/// `counts`: whether lists and names take references of their own to lists,
/// and what is known of functions (`calls`) is used.
fn plan(
    body: &[Stmt],
    params: &HashSet<Symbol>,
    facts: &Facts,
    calls: &CallFacts,
    release_tensors: bool,
    mut counts: bool,
) -> Plan {
    // A share is only given back by `b`'s slot. Where `b` gets none, `a` is
    // kept by the use after all, which can cost another name its slot, so
    // plan until every share has a slot.
    let mut refused = HashSet::new();
    let mut withheld: HashSet<Symbol> = HashSet::new();
    let (mut calls, exits) = (Some(calls), exits(body));
    loop {
        let mut scan = Scan::new(body, facts, &refused, counts);
        scan.calls = calls.filter(|_| counts);
        scan.withheld.clone_from(&withheld);
        let scan = scan.walk(body);
        // A block the walk does not follow stores and frees in ways of its own.
        if counts && (scan.lowered || scan.opaque) {
            counts = false;
            continue;
        }
        // A local or parameter may be called as a function is. That costs the
        // function's facts here, not every slot of the body.
        let bound: Vec<Symbol> = scan
            .relied
            .iter()
            .copied()
            .filter(|f| scan.bound.contains(f) || params.contains(f))
            .collect();
        if !bound.is_empty() {
            withheld.extend(bound);
            continue;
        }
        let mut plan = slots_for(&scan, body, params, facts, release_tensors);
        if scan.calls.is_some() && plan.slots.len().saturating_mul(exits) > MOST_FREES {
            calls = None;
            continue;
        }
        let slot_is_list = |stmt: &NodeId| {
            plan.stores.get(stmt).is_some_and(|s| plan.slots[s.slot].heap == Heap::List)
        };
        let without: Vec<NodeId> =
            scan.aliases.iter().copied().filter(|s| !slot_is_list(s)).collect();
        if without.is_empty() {
            plan.shares = scan.aliases;
            return plan;
        }
        refused.extend(without);
    }
}

fn slots_for(
    scan: &Scan,
    body: &[Stmt],
    params: &HashSet<Symbol>,
    facts: &Facts,
    release_tensors: bool,
) -> Plan {
    // A local or parameter called `print`, or after a struct, is not the thing
    // of that name.
    let shadowed = |sym: &Symbol| scan.bound.contains(sym) || params.contains(sym);
    let mut seen = HashSet::new();
    if scan.opaque
        || scan.named_callees.iter().any(shadowed)
        // Slots are found by statement.
        || !scan.bindings.iter().all(|b| seen.insert(b.stmt))
    {
        return Plan::default();
    }

    // What each name holds, or `None` when two of its values disagree.
    let mut heaps: HashMap<Symbol, Option<Heap>> = HashMap::new();
    let hold = |heaps: &mut HashMap<Symbol, Option<Heap>>, name, heap| {
        let entry = heaps.entry(name).or_insert(Some(heap));
        if *entry != Some(heap) {
            *entry = None;
        }
    };
    let mut lets: HashMap<Symbol, usize> = HashMap::new();
    let mut assigned = HashSet::new();
    for binding in &scan.bindings {
        if let Some(heap) = binding.heap
            && !binding.called
            && !scan.reads.contains_key(&binding.stmt)
        {
            hold(&mut heaps, binding.name, heap);
        }
        if binding.is_let {
            *lets.entry(binding.name).or_default() += 1;
        } else {
            assigned.insert(binding.name);
        }
    }
    // A read only makes a list slot: a name that holds something else keeps the
    // slot it has for that, and reads as before.
    for binding in &scan.bindings {
        if scan.reads.contains_key(&binding.stmt) {
            heaps.entry(binding.name).or_insert(Some(Heap::List));
        }
    }
    // What functions make comes last: where a name's other values are of
    // another kind, the result is not taken, rather than cost them their slot.
    let others: HashSet<Symbol> = heaps.keys().copied().collect();
    for binding in &scan.bindings {
        if let Some(heap) = binding.heap
            && binding.called
            && !others.contains(&binding.name)
        {
            hold(&mut heaps, binding.name, heap);
        }
    }
    // Names a `{...}` fills and an assignment writes: one slot for all of it.
    let mixed: HashSet<Symbol> = scan
        .bindings
        .iter()
        .filter(|b| !b.called && b.heap == Some(Heap::Dict) && assigned.contains(&b.name))
        .map(|b| b.name)
        .collect();
    let (lists, dict_values, list_slots) = if release_tensors {
        let blocks = &scan.in_blocks;
        let lists = tensor_lists::find(body, params, facts, blocks);
        let dict_values = tensor_lists::given_to_dicts(body, params, facts, blocks);
        (lists, dict_values, tensor_lists::list_slots(body, params, facts, blocks))
    } else {
        Default::default()
    };
    let owns = |name: &Symbol| -> Option<Heap> {
        // Held to rules of its own, which allow more uses than these.
        if lists.names.contains(name) {
            return Some(Heap::TensorList);
        }
        let heap = (*heaps.get(name)?)?;
        if scan.escaped.contains(name) || params.contains(name) {
            return None;
        }
        // A store into a list only lends a list: for a name of anything else
        // it may be what keeps the value.
        if heap != Heap::List && scan.stored_names.contains(name) {
            return None;
        }
        if heap != Heap::Closure
            && (scan.in_blocks.contains(name) || scan.captured.contains(name))
        {
            return None;
        }
        // A returned struct or closure is left alone, as any other use of one
        // that keeps it is.
        if scan.returned.contains(name) && !heap.can_move() {
            return None;
        }
        // An assignment must write the one slot its name has, and must not
        // free a list that a `for` may still be walking.
        if assigned.contains(name)
            && (lets.get(name) != Some(&1) || scan.iterated.contains(name))
        {
            return None;
        }
        // A walk leaves pointers into a dict's keys, which nothing tracks,
        // and a function the dict was lent to may have walked it.
        Some(match heap {
            Heap::Dict if scan.iterated.contains(name) || scan.keys_outside.contains(name) => {
                Heap::WalkedDict
            }
            heap => heap,
        })
    };

    let mut plan = Plan::default();
    // A `let` comes before the assignments to its name.
    let mut slot_of: HashMap<Symbol, usize> = HashMap::new();
    for binding in &scan.bindings {
        let Some(heap) = owns(&binding.name) else { continue };
        let read = scan.reads.get(&binding.stmt).copied().filter(|_| heap == Heap::List);
        // Nor does a slot that frees the keys of a `{...}` take a dict a
        // function made, whose keys have to be kept.
        let refuses = heap == Heap::Dict && mixed.contains(&binding.name);
        let made = binding.heap.filter(|&h| {
            !binding.called || !refuses && heaps.get(&binding.name) == Some(&Some(h))
        });
        let fresh = made.is_some() && (read.is_some() || !scan.reads.contains_key(&binding.stmt));
        let slot = if binding.is_let {
            // Without an assignment, a `let` of a shared value writes nothing.
            if !fresh && !assigned.contains(&binding.name) {
                continue;
            }
            plan.slots.push(Slot { name: binding.name, heap, reads: read.is_some() });
            slot_of.insert(binding.name, plan.slots.len() - 1);
            plan.slots.len() - 1
        } else {
            let Some(&slot) = slot_of.get(&binding.name) else { continue };
            slot
        };
        // A function may have walked the dict it made and kept a key: the slot
        // that takes it keeps keys, and the name's other slots need not.
        if binding.called && made == Some(Heap::Dict) {
            plan.slots[slot].heap = Heap::WalkedDict;
        }
        plan.counted_reads.extend(read);
        plan.stores.insert(binding.stmt, Store { name: binding.name, slot, fresh, read });
    }
    plan.counted_stores = scan.stored.clone();
    plan.tensor_lists = lists.names;
    plan.tensor_list_values = lists.values;
    plan.dict_values = dict_values;
    plan.list_slots = list_slots;
    plan
}

impl Compiler<'_> {
    /// Before the statements of a body: an empty slot for each owning `let` in
    /// it. The entry block must be current.
    pub(crate) fn open_owned_slots(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        body: &[Stmt],
    ) {
        // The same walk over the body, for tensors. Under linear types a
        // binding moves its tensor instead.
        if state.ownership.lowering.is_none() {
            (state.owning_names, state.flagged_names) = self.names_owning_their_tensor(body);
        }
        // Under linear types a use gives a reference up, and a dtype method's
        // values are bits.
        let release_tensors =
            !self.features.linear_types_enabled && !state.flags.in_dtype_method;
        // Nor, under --source-ad, do lists take references of their own.
        let counts = self.containers_release_here(state);
        let plan = self.with_facts(|facts| {
            plan(body, &state.param_symbols, facts, &self.call_facts, release_tensors, counts)
        });
        state.owned.vars = plan
            .slots
            .iter()
            .map(|_| {
                let var = builder.declare_var(cl_types::I64);
                let empty = builder.ins().iconst(cl_types::I64, 0);
                builder.def_var(var, empty);
                var
            })
            .collect();
        state.owned.plan = plan;
        self.open_tuple_slots(builder, state, body);
    }

    pub(crate) fn with_values<R>(&self, ask: impl FnOnce(&Values) -> R) -> R {
        ask(&Values {
            node_type: Some(&|id| self.node_type(id).clone()),
            name: &|sym| self.resolve_sym(sym).to_string(),
            is_function: &|name| self.registry.functions.contains_key(name),
        })
    }

    fn with_facts<R>(&self, ask: impl FnOnce(&Facts) -> R) -> R {
        ask(&Facts {
            node_type: &|id| self.node_type(id).clone(),
            name: &|sym| self.resolve_sym(sym).to_string(),
            is_user_function: &|name| self.registry.functions.contains_key(name),
            returns_new_closure: &|name| self.registry.new_closure_fns.contains(name),
            reads_argument: &|name, i| self.escape.param_is_captive(name, i),
            reads_slot_argument: &|name, i| self.escape.param_only_reads(name, i),
            is_plain_function: &|name| self.plain_functions.contains(name),
            new_value: &|expr, rests| self.with_values(|values| values.is_new(expr, rests)),
            new_returns: &self.new_returns,
        })
    }

    /// The functions that must return new tensors for every `return` of `def`
    /// to, or `None` when one does not whatever they do.
    pub(crate) fn new_return_needs(&self, def: &nsl_ast::decl::FnDef) -> Option<Vec<String>> {
        self.with_facts(|facts| {
            // A `train`, `grad` or `quant` block frees and rewrites in ways the
            // walk does not follow.
            let refused = HashSet::new();
            let scan = Scan::of(&def.body.stmts, facts, &refused, false);
            if scan.lowered || scan.opaque {
                return None;
            }
            tensor_lists::returns(def, facts)
        })
    }

    /// The same for each position of the tuple `def` returns.
    pub(crate) fn tuple_return_needs(
        &self,
        def: &nsl_ast::decl::FnDef,
    ) -> Option<Vec<Option<Vec<String>>>> {
        self.with_facts(|facts| {
            let refused = HashSet::new();
            let scan = Scan::of(&def.body.stmts, facts, &refused, false);
            if scan.lowered || scan.opaque {
                return None;
            }
            tensor_lists::tuple_returns(def, facts)
        })
    }

    /// Whether the value of `expr` is a tensor the statement made and alone
    /// holds.
    pub(crate) fn is_new_tensor(&self, expr: &Expr) -> bool {
        let mut rests = Rests::default();
        self.with_values(|values| values.is_new(expr, &mut rests))
            && rests.functions.iter().all(|f| self.new_returns.contains(f))
    }

    /// After a statement: if it writes a slot, free what the slot held and
    /// hand it the new value.
    pub(crate) fn store_owned(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        stmt: &Stmt,
    ) -> Result<(), CodegenError> {
        let Some(store) = state.owned.plan.stores.get(&stmt.id).copied() else {
            return Ok(());
        };
        if state.current_block.is_some_and(|b| crate::types::is_block_filled(builder, b)) {
            return Ok(());
        }
        let Some(&(var, cl_type)) = state.variables.get(&store.name) else {
            return Ok(());
        };
        // The value is another name's: the slot takes a share of its own,
        // before what it held goes, which may be the same list. (A tuple is
        // a list, counted the same way.)
        if state.owned.plan.shares.contains(&stmt.id) {
            let value = builder.use_var(var);
            self.compile_call_by_name(builder, "nsl_tuple_retain", &[value])?;
        }
        let free = state.owned.plan.slots[store.slot].free_fn();
        let slot = state.owned.vars[store.slot];
        let old = builder.use_var(slot);
        self.compile_call_by_name(builder, free, &[old])?;
        // A counted read compiled without its reference has none to give.
        let counted = store.read.is_none_or(|read| state.owned.read.contains(&read));
        debug_assert!(counted, "a counted read was not emitted with its reference");
        let keep = store.fresh && counted && cl_type == cl_types::I64;
        let new = if keep {
            builder.use_var(var)
        } else {
            builder.ins().iconst(cl_types::I64, 0)
        };
        builder.def_var(slot, new);
        Ok(())
    }

    /// Before a return: free what the slots hold, except what `returned` moves
    /// to the caller.
    pub(crate) fn free_owned(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &FuncState,
        returned: Option<&Expr>,
    ) -> Result<(), CodegenError> {
        self.release_tuple_slots(builder, state)?;
        let moved = returned.and_then(|value| match unparen(value).kind {
            ExprKind::Ident(name) => Some(name),
            _ => None,
        });
        for (slot, var) in state.owned.plan.slots.iter().zip(&state.owned.vars) {
            if moved == Some(slot.name) && slot.heap.can_move() {
                continue;
            }
            let value = builder.use_var(*var);
            self.compile_call_by_name(builder, slot.free_fn(), &[value])?;
        }
        Ok(())
    }
}
