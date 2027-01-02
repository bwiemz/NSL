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
//! loop walks a list of the keys, not the dict. The keys listed are interned
//! (see `nsl_dict_keys`), so the loop variable outlives the dict wherever the
//! body puts it.
//!
//! A closure is reference counted, so the name only drops its own reference:
//! one that another closure captured lives on in that closure.
//!
//! A `for` or a comprehension over what `str.split` returns, or over a str's
//! characters, has its list and the strs in it made for the walk alone. Where
//! nothing keeps the loop's name, they are freed with the list.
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
use nsl_ast::arena::{AstArena, ExprId, PatternId, StmtId, SubscriptId};
use nsl_ast::block::TrainSection;
use nsl_ast::expr::{Arg, ExprKind, FStringPart, SubscriptKind};
use nsl_ast::operator::{AssignOp, BinOp};
use nsl_ast::pattern::PatternKind;
use nsl_ast::stmt::StmtKind;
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
    Struct,
    Closure,
}

impl Heap {
    /// Whether `return name` hands this to the caller, so that the name's
    /// other values can still be freed.
    fn can_move(self) -> bool {
        matches!(self, Heap::Str | Heap::List | Heap::Dict)
    }

    fn free_fn(self) -> &'static str {
        match self {
            Heap::Str => "nsl_string_free",
            Heap::List => "nsl_list_free",
            Heap::TensorList => "nsl_list_release_tensors",
            Heap::Dict => "nsl_dict_free",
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
    /// The iterables of the `for`s and comprehensions that free the strs of
    /// the list made for them, each with the loop's name.
    str_walks: HashMap<NodeId, Symbol>,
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
    pub(crate) fn holds_tensors(&self, arena: &AstArena, list: ExprId) -> bool {
        matches!(
            arena.expr_kind(unparen(arena, list)),
            ExprKind::Ident(name) if self.plan.tensor_lists.contains(name)
        )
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

    /// Whether the strs of the list made to walk `iterable` are freed with it.
    pub(crate) fn walks_strs(&self, iterable: NodeId) -> bool {
        self.plan.str_walks.contains_key(&iterable)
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
    pub(crate) fn frees_list(&self, arena: &AstArena, value: ExprId) -> bool {
        matches!(arena.expr_kind(unparen(arena, value)), ExprKind::Ident(name)
            if self.plan.slots.iter().any(|slot| slot.name == *name && slot.heap == Heap::List))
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
    arena: &'a AstArena,
    node_type: &'a dyn Fn(NodeId) -> Type,
    name: &'a dyn Fn(Symbol) -> String,
    is_user_function: &'a dyn Fn(&str) -> bool,
    /// See `Compiler::defines_callable`: nested functions and kernels too.
    defines_callable: &'a dyn Fn(&str) -> bool,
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
    new_value: &'a dyn Fn(&AstArena, ExprId, &mut Rests) -> bool,
    /// The functions every return of which is a new tensor.
    new_returns: &'a HashSet<String>,
}

impl Facts<'_> {
    /// The type codegen dispatches this expression on.
    fn ty(&self, expr: ExprId) -> Type {
        (self.node_type)(self.arena.expr_id(expr))
    }

    /// `str(x)` and `f"{x}"` hand a string, borrowed or not, back as it is.
    fn passes_through(&self, expr: ExprId) -> bool {
        *self.ty(expr).strip_borrow() == Type::Str
    }

    /// Whether a loop over `iterable` walks strs made for it: what
    /// `str.split` returns, or the characters of a str. Never a dict's keys,
    /// which are interned and shared.
    fn walks_new_strs(&self, iterable: ExprId) -> bool {
        if self.ty(iterable) == Type::Str {
            return true;
        }
        match arena_expr_kind(self.arena, unparen(self.arena, iterable)) {
            ExprKind::Call { callee, .. } => matches!(
                self.arena.expr_kind(*callee),
                ExprKind::MemberAccess { object, member }
                    if self.ty(*object) == Type::Str && (self.name)(*member) == "split"
            ),
            _ => false,
        }
    }

    /// The builtin `builtin`, not a function the program defines by that name.
    fn calls_builtin(&self, callee: Symbol, builtins: &[&str]) -> bool {
        let name = (self.name)(callee);
        builtins.contains(&name.as_str()) && !(self.is_user_function)(&name)
    }

    /// What `expr` allocates, when its value is always new and unshared.
    fn allocates(&self, expr: ExprId) -> Option<Heap> {
        // A nested function or a kernel of the name is not the builtin either.
        // A local of the name needs no test: the front end writes its call
        // `(f)(x)`.
        let builtin = |sym, name: &str| (self.name)(sym) == name && !(self.defines_callable)(name);
        if makes_new_str(self.arena, expr, self.node_type, self.name, &builtin) {
            return Some(Heap::Str);
        }
        match self.arena.expr_kind(expr) {
            ExprKind::Paren(inner) => self.allocates(*inner),
            ExprKind::ListLiteral(_) | ExprKind::ListComp { .. } | ExprKind::Range { .. } => {
                Some(Heap::List)
            }
            ExprKind::DictLiteral(_) => Some(Heap::Dict),
            // Releasing the static value of a lambda that captures nothing
            // does nothing.
            ExprKind::Lambda { .. } => Some(Heap::Closure),
            ExprKind::Call { callee, .. } => match self.arena.expr_kind(*callee) {
                ExprKind::Ident(sym) => {
                    if (self.returns_new_closure)(&(self.name)(*sym)) {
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
                ExprKind::MemberAccess { object, member } => (self.ty(*object) == Type::Str
                    && (self.name)(*member) == "split")
                    .then_some(Heap::List),
                _ => None,
            },
            ExprKind::Subscript { object, index } => (matches!(self.ty(*object), Type::List(_))
                && matches!(self.arena.subscript(*index), SubscriptKind::Slice { .. }))
            .then_some(Heap::List),
            ExprKind::MemberAccess { object, member } => {
                (self.ty(*object).is_tensor() && (self.name)(*member) == "shape")
                    .then_some(Heap::List)
            }
            _ => None,
        }
    }
}

#[inline]
fn arena_expr_kind(arena: &AstArena, expr: ExprId) -> &ExprKind {
    arena.expr_kind(expr)
}

pub(super) fn for_each_subscript_expr(
    arena: &AstArena,
    sub: SubscriptId,
    f: &mut impl FnMut(ExprId),
) {
    match arena.subscript(sub) {
        SubscriptKind::Index(e) => f(*e),
        SubscriptKind::Slice { lower, upper, step } => {
            if let Some(e) = lower {
                f(*e);
            }
            if let Some(e) = upper {
                f(*e);
            }
            if let Some(e) = step {
                f(*e);
            }
        }
        SubscriptKind::MultiDim(subs) => {
            for &s in arena.subscript_slice(*subs) {
                for_each_subscript_expr(arena, s, f);
            }
        }
    }
}

/// Whether `expr` always gives a new str that nothing but its consumer can
/// reach. One answer for both who ask: what a name's slot may own
/// ([`Facts::allocates`]) and what a consumer that only reads may free
/// (`Compiler::string_expr_is_fresh`). `ty` is the type codegen dispatches on,
/// and `builtin` whether a callee of that symbol is the builtin so named.
///
/// `or`, `and`, `if`, `match`, a pipe and a user function's call can hand back
/// a str somebody else holds, and are not among the forms.
pub(crate) fn makes_new_str(
    arena: &AstArena,
    expr: ExprId,
    ty: &dyn Fn(NodeId) -> Type,
    name: &dyn Fn(Symbol) -> String,
    builtin: &dyn Fn(Symbol, &str) -> bool,
) -> bool {
    let again = |value: ExprId| makes_new_str(arena, value, ty, name, builtin);
    // `str(x)` and `f"{x}"` make a str of what is not one, and hand a str back
    // as it is.
    let converted = |value: ExprId| *ty(arena.expr_id(value)).strip_borrow() != Type::Str || again(value);
    match arena.expr_kind(expr) {
        ExprKind::Paren(inner) => again(*inner),
        ExprKind::FString(parts) => match arena.fstring_parts(*parts) {
            [FStringPart::Expr(value)] => converted(*value),
            parts => parts.len() >= 2,
        },
        // Concatenation and repetition.
        ExprKind::BinaryOp { left, op: BinOp::Add | BinOp::Mul, right } => {
            ty(arena.expr_id(*left)) == Type::Str || ty(arena.expr_id(*right)) == Type::Str
        }
        ExprKind::Call { callee, args } => match arena.expr_kind(*callee) {
            ExprKind::Ident(sym) if builtin(*sym, "str") => {
                matches!(arena.args(*args), [arg] if converted(arg.value))
            }
            ExprKind::Ident(sym) => builtin(*sym, "read_file"),
            ExprKind::MemberAccess { object, member } => {
                ty(arena.expr_id(*object)) == Type::Str
                    && matches!(name(*member).as_str(), "upper" | "lower" | "strip" | "replace" | "join")
            }
            _ => false,
        },
        // A character or a slice is copied out.
        ExprKind::Subscript { object, index } => {
            ty(arena.expr_id(*object)) == Type::Str
                && matches!(arena.subscript(*index), SubscriptKind::Index(_) | SubscriptKind::Slice { .. })
        }
        _ => false,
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
pub(crate) fn names_in_lowered_blocks(arena: &AstArena, body: &[StmtId]) -> HashSet<Symbol> {
    #[derive(Default)]
    struct Mentions {
        names: HashSet<Symbol>,
        depth: u32,
    }
    impl Mentions {
        /// What [`walk_stmt`] does not reach of a block.
        fn unwalked(&mut self, arena: &AstArena, stmt: StmtId) {
            let sections = match arena.stmt_kind(stmt) {
                StmtKind::TrainBlock(block) => {
                    for arg in arena.args(block.config) {
                        self.visit_expr(arena, arg.value);
                    }
                    block.sections
                }
                StmtKind::DistillBlock(block) => {
                    for arg in arena.args(block.config).iter().chain(arena.args(block.loss)) {
                        self.visit_expr(arena, arg.value);
                    }
                    block.sections
                }
                _ => return,
            };
            for section in arena.train_sections(sections) {
                match section {
                    TrainSection::Step { param, .. } | TrainSection::Eval { param, .. } => {
                        self.names.insert(*param);
                    }
                    TrainSection::Callbacks(callbacks) => {
                        for callback in arena.callbacks(*callbacks) {
                            for param in arena.params(callback.params) {
                                self.names.insert(param.name);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    impl Visitor for Mentions {
        fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
            let kind = match arena.stmt_kind(stmt) {
                StmtKind::Decorated { stmt, .. } => arena.stmt_kind(*stmt),
                kind => kind,
            };
            let enters = matches!(
                kind,
                StmtKind::GradBlock(_) | StmtKind::TrainBlock(_) | StmtKind::DistillBlock(_)
            );
            self.depth += u32::from(enters);
            self.unwalked(arena, stmt);
            if let StmtKind::FnDef(def) = arena.stmt_kind(stmt)
                && self.depth > 0
            {
                self.names.insert(def.name);
                for param in arena.params(def.params) {
                    self.names.insert(param.name);
                }
            }
            walk_stmt(self, arena, stmt);
            self.depth -= u32::from(enters);
        }

        fn visit_pattern(&mut self, arena: &AstArena, pattern: PatternId) {
            if self.depth > 0 {
                collect_pattern_syms(arena, pattern, &mut self.names);
            }
            walk_pattern(self, arena, pattern);
        }

        fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
            if self.depth > 0 {
                match arena.expr_kind(expr) {
                    ExprKind::Ident(name) => {
                        self.names.insert(*name);
                    }
                    ExprKind::Lambda { params, .. } => {
                        for param in arena.lambda_params(*params) {
                            self.names.insert(param.name);
                        }
                    }
                    _ => {}
                }
            }
            walk_expr(self, arena, expr);
        }
    }
    let mut mentions = Mentions::default();
    for &stmt in body {
        mentions.visit_stmt(arena, stmt);
    }
    mentions.names
}

struct Scan<'a, 'f> {
    facts: &'a Facts<'f>,
    bindings: Vec<Binding>,
    /// Names used in a way that may keep the value's address.
    escaped: HashSet<Symbol>,
    /// Those the uses alone say that of: `escaped` also has every name a
    /// pattern binds.
    kept: HashSet<Symbol>,
    /// How many times each name is bound.
    sites: HashMap<Symbol, u32>,
    /// Each `for` or comprehension over strs made for it, and its name.
    str_walks: Vec<(NodeId, Symbol)>,
    /// The names of those the walk is inside.
    looping: Vec<Symbol>,
    /// Names mentioned where they are not in `looping`.
    outside: HashSet<Symbol>,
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
    fn of(body: &[StmtId], facts: &'a Facts<'f>, refused: &'a HashSet<NodeId>, counts: bool) -> Self {
        Self::new(body, facts, refused, counts).walk(body)
    }

    /// A walk of `body` that has not begun, with no function's facts.
    fn new(body: &[StmtId], facts: &'a Facts<'f>, refused: &'a HashSet<NodeId>, counts: bool) -> Self {
        Scan {
            facts,
            bindings: Vec::new(),
            escaped: HashSet::new(),
            kept: HashSet::new(),
            sites: HashMap::new(),
            str_walks: Vec::new(),
            looping: Vec::new(),
            outside: HashSet::new(),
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
            stored: HashSet::new(),
            stored_names: HashSet::new(),
            reads: HashMap::new(),
            named_callees: HashSet::new(),
            capturing: 0,
            lowered: false,
            in_blocks: names_in_lowered_blocks(facts.arena, body),
            opaque: false,
        }
    }

    fn walk(mut self, body: &[StmtId]) -> Self {
        let arena = self.facts.arena;
        for &stmt in body {
            self.visit_stmt(arena, stmt);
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
    fn takes_share(&mut self, stmt: NodeId, value: ExprId) -> bool {
        let arena = self.facts.arena;
        let takes = self.shares
            && plain_list(&self.facts.ty(value))
            && self.capturing == 0
            && matches!(arena.expr_kind(unparen(arena, value)), ExprKind::Ident(_))
            && !self.refused.contains(&stmt);
        if takes {
            self.aliases.insert(stmt);
        }
        takes
    }

    /// What `expr` allocates: [`Facts::allocates`], or the list or dict a
    /// function makes for its caller.
    fn allocates(&mut self, expr: ExprId) -> Option<Heap> {
        if let Some(heap) = self.facts.allocates(expr) {
            return Some(heap);
        }
        let arena = self.facts.arena;
        let expr = unparen(arena, expr);
        let ExprKind::Call { callee, .. } = arena.expr_kind(expr) else {
            return None;
        };
        // Not `(f)(x)`, which calls the value `f` holds.
        let ExprKind::Ident(sym) = *arena.expr_kind(*callee) else {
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
    fn allocates_for(&mut self, value: ExprId) -> (Option<Heap>, bool) {
        if let Some(heap) = self.facts.allocates(value) {
            return (Some(heap), false);
        }
        let heap = self.allocates(value);
        (heap, heap.is_some())
    }

    /// Whether `callee` names a function that only reads the list or dict it is
    /// given as argument `i` of `count`.
    fn only_reads(&mut self, callee: ExprId, count: usize, i: usize) -> bool {
        let arena = self.facts.arena;
        let ExprKind::Ident(sym) = *arena.expr_kind(callee) else {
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
    fn counted_read(&self, value: ExprId) -> Option<NodeId> {
        let arena = self.facts.arena;
        let value = unparen(arena, value);
        let ExprKind::Subscript { object, index } = arena.expr_kind(value) else {
            return None;
        };
        let counted = self.counts
            && self.capturing == 0
            && matches!(arena.subscript(*index), SubscriptKind::Index(_))
            && matches!(self.facts.ty(*object), Type::List(elem) if plain_list(&elem));
        counted.then_some(arena.expr_id(value))
    }

    /// `value`, which `append` or `xs[i] = value` puts in the list `object`. A
    /// name of a plain list is only read where the list takes a reference.
    fn store_in(&mut self, object: ExprId, value: ExprId) {
        let arena = self.facts.arena;
        match *arena.expr_kind(unparen(arena, value)) {
            ExprKind::Ident(name)
                if self.counts
                    && self.capturing == 0
                    && matches!(self.facts.ty(object), Type::List(_))
                    && plain_list(&self.facts.ty(value)) =>
            {
                self.stored.insert(arena.expr_id(value));
                self.stored_names.insert(name);
                self.read(value);
            }
            _ => self.visit_expr(arena, value),
        }
    }

    /// A use of `expr` that reads it and keeps nothing.
    fn read(&mut self, expr: ExprId) {
        let arena = self.facts.arena;
        match *arena.expr_kind(expr) {
            ExprKind::Paren(inner) => self.read(inner),
            ExprKind::Ident(sym) => {
                self.mention(sym);
                if self.capturing > 0 {
                    self.captured.insert(sym);
                }
            }
            _ => self.visit_expr(arena, expr),
        }
    }

    fn bind(&mut self, pattern: PatternId) {
        let mut syms = HashSet::new();
        collect_pattern_syms(self.facts.arena, pattern, &mut syms);
        self.bound.extend(syms.iter().copied());
        for &sym in &syms {
            self.site(sym);
        }
        self.escaped.extend(syms);
    }

    /// `sym` is bound here.
    fn site(&mut self, sym: Symbol) {
        *self.sites.entry(sym).or_default() += 1;
    }

    /// `sym` is used here.
    fn mention(&mut self, sym: Symbol) {
        if !self.looping.contains(&sym) {
            self.outside.insert(sym);
        }
    }

    /// Notes a walk of `iterable` that may free its strs, and takes its name
    /// into `looping`: the caller takes it out where the loop's scope ends.
    fn str_walk(&mut self, pattern: PatternId, iterable: ExprId) {
        let arena = self.facts.arena;
        let PatternKind::Ident(name) = *arena.pattern_kind(pattern) else {
            return;
        };
        if self.capturing == 0 && self.facts.walks_new_strs(iterable) {
            self.str_walks.push((arena.expr_id(iterable), name));
            self.looping.push(name);
        }
    }

    /// The iterable of a `for` or a comprehension. A list's elements are
    /// copied out one by one, and so are a string's characters. A dict's keys
    /// are listed for the loop, which keeps nothing of the dict: they are
    /// interned. One of anything but plain values is left alone.
    fn walk_over(&mut self, iterable: ExprId) {
        let arena = self.facts.arena;
        let walked = |ty: Type| match ty {
            Type::List(_) | Type::Str => true,
            Type::Dict(_, value) => plain(&value),
            _ => false,
        };
        match *arena.expr_kind(iterable) {
            ExprKind::Ident(sym) if walked(self.facts.ty(iterable)) => {
                self.iterated.insert(sym);
                self.read(iterable);
            }
            _ => self.visit_expr(arena, iterable),
        }
    }

    fn call(&mut self, callee: ExprId, args: &[Arg]) {
        let arena = self.facts.arena;
        match *arena.expr_kind(callee) {
            ExprKind::Ident(sym) if self.facts.calls_builtin(sym, &["print", "len", "str", "int", "float"]) => {
                self.named_callees.insert(sym);
                let is_str = self.facts.calls_builtin(sym, &["str"]);
                for arg in args {
                    if is_str && self.facts.passes_through(arg.value) {
                        self.visit_expr(arena, arg.value);
                    } else {
                        self.read(arg.value);
                    }
                }
            }
            ExprKind::MemberAccess { object, member } => {
                let method = (self.facts.name)(member);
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
                    self.visit_expr(arena, object);
                }
                let appends = matches!(method.as_str(), "append" | "push") && args.len() == 1;
                for arg in args {
                    if reads_args {
                        self.read(arg.value);
                    } else if appends {
                        self.store_in(object, arg.value);
                    } else {
                        self.visit_expr(arena, arg.value);
                    }
                }
            }
            // `map` and `filter` call the function they are given and drop it.
            ExprKind::Ident(sym) if self.facts.calls_builtin(sym, &["map", "filter"]) => {
                self.named_callees.insert(sym);
                for (i, arg) in args.iter().enumerate() {
                    if i == 0 {
                        self.read(arg.value);
                    } else {
                        self.visit_expr(arena, arg.value);
                    }
                }
            }
            // Calling a closure reads it, and so does handing one to a
            // function that does not keep it, or a list or dict to one that
            // only reads it.
            _ => {
                self.read(callee);
                for (i, arg) in args.iter().enumerate() {
                    if let ExprKind::Ident(sym) = *arena.expr_kind(callee)
                        && matches!(self.facts.ty(arg.value), Type::Function { .. })
                        && (self.facts.reads_argument)(&(self.facts.name)(sym), i)
                    {
                        self.named_callees.insert(sym);
                        self.read(arg.value);
                    } else if matches!(arena.expr_kind(unparen(arena, arg.value)), ExprKind::Ident(_))
                        && self.only_reads(callee, args.len(), i)
                    {
                        self.read(arg.value);
                    } else {
                        self.visit_expr(arena, arg.value);
                    }
                }
            }
        }
    }
}

impl Visitor for Scan<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        let stmt_id = arena.stmt_id(stmt);
        match *arena.stmt_kind(stmt) {
            StmtKind::QuantBlock(_) | StmtKind::ServeBlock(_) => self.opaque = true,
            StmtKind::GradBlock(_) => {
                self.lowered = true;
                walk_stmt(self, arena, stmt);
            }
            // The walk below does not reach a block's settings.
            StmtKind::TrainBlock(block) => {
                self.lowered = true;
                for arg in arena.args(block.config) {
                    self.visit_expr(arena, arg.value);
                }
                walk_stmt(self, arena, stmt);
            }
            StmtKind::DistillBlock(block) => {
                self.lowered = true;
                for arg in arena.args(block.config).iter().chain(arena.args(block.loss)) {
                    self.visit_expr(arena, arg.value);
                }
                walk_stmt(self, arena, stmt);
            }
            StmtKind::VarDecl { pattern, value, .. } => {
                let mut shares = false;
                if let PatternKind::Ident(sym) = *arena.pattern_kind(pattern) {
                    self.bound.insert(sym);
                    self.site(sym);
                    // A `let` in a loop body is not scoped at run time: the
                    // loop around this one can walk what it bound last, and
                    // binding again would free that mid-walk.
                    if self.capturing > 0 || self.walking.contains(&sym) {
                        self.escaped.insert(sym);
                    }
                    shares = value.is_some_and(|v| self.takes_share(stmt_id, v));
                    let read = value.and_then(|v| self.counted_read(v));
                    self.reads.extend(read.map(|read| (stmt_id, read)));
                    let (heap, called) = match value {
                        _ if shares || read.is_some() => (Some(Heap::List), false),
                        Some(value) => self.allocates_for(value),
                        None => (None, false),
                    };
                    let binding = Binding { stmt: stmt_id, name: sym, is_let: true, heap, called };
                    self.bindings.push(binding);
                } else {
                    self.bind(pattern);
                }
                match value {
                    Some(value) if shares => self.read(value),
                    Some(value) => self.visit_expr(arena, value),
                    None => {}
                }
            }
            StmtKind::Assign { target, op, value } => {
                // `s += x` on a str is `s = s + x`: a new string that holds
                // a copy of both.
                let appends = matches!(arena.expr_kind(target), ExprKind::Ident(_))
                    && op == AssignOp::AddAssign
                    && self.capturing == 0
                    && self.facts.ty(target) == Type::Str;
                let shares = matches!(arena.expr_kind(target), ExprKind::Ident(_))
                    && op == AssignOp::Assign
                    && self.takes_share(stmt_id, value);
                if let ExprKind::Ident(sym) = *arena.expr_kind(target) {
                    self.site(sym);
                    if !appends && (op != AssignOp::Assign || self.capturing > 0) {
                        self.escaped.insert(sym);
                    }
                    let (heap, called) = if appends {
                        (Some(Heap::Str), false)
                    } else if shares {
                        (Some(Heap::List), false)
                    } else {
                        self.allocates_for(value)
                    };
                    let binding = Binding { stmt: stmt_id, name: sym, is_let: false, heap, called };
                    self.bindings.push(binding);
                } else {
                    // `xs[i] = v` and `p.a = v` read the object.
                    self.visit_expr(arena, target);
                }
                match *arena.expr_kind(target) {
                    ExprKind::Subscript { object, index }
                        if op == AssignOp::Assign
                            && matches!(arena.subscript(index), SubscriptKind::Index(_)) =>
                    {
                        self.store_in(object, value);
                    }
                    _ if appends || shares => self.read(value),
                    _ => self.visit_expr(arena, value),
                }
            }
            StmtKind::For { pattern, iterable, body } => {
                self.bind(pattern);
                self.walk_over(iterable);
                let (outside, looping) = (self.walking.len(), self.looping.len());
                if let ExprKind::Ident(sym) = *arena.expr_kind(iterable) {
                    self.walking.push(sym);
                }
                self.str_walk(pattern, iterable);
                self.visit_block(arena, &body);
                self.walking.truncate(outside);
                self.looping.truncate(looping);
            }
            StmtKind::Return(Some(value))
                if self.capturing == 0
                    && matches!(arena.expr_kind(unparen(arena, value)), ExprKind::Ident(_)) =>
            {
                if let ExprKind::Ident(sym) = *arena.expr_kind(unparen(arena, value)) {
                    self.returned.insert(sym);
                }
            }
            StmtKind::WhileLet { pattern, .. } => {
                self.bind(pattern);
                walk_stmt(self, arena, stmt);
            }
            StmtKind::Match { arms, .. } => {
                for arm in arena.match_arms(arms) {
                    self.bind(arm.pattern);
                }
                walk_stmt(self, arena, stmt);
            }
            StmtKind::FnDef(def) => {
                self.bound.insert(def.name);
                for param in arena.params(def.params) {
                    self.bound.insert(param.name);
                }
                self.site(def.name);
                for param in arena.params(def.params) {
                    self.site(param.name);
                }
                self.capturing += 1;
                walk_stmt(self, arena, stmt);
                self.capturing -= 1;
            }
            _ => walk_stmt(self, arena, stmt),
        }
    }

    fn visit_pattern(&mut self, _arena: &AstArena, pattern: PatternId) {
        self.bind(pattern);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        match *arena.expr_kind(expr) {
            // A use none of the arms below claimed.
            ExprKind::Ident(sym) => {
                self.mention(sym);
                self.escaped.insert(sym);
                self.kept.insert(sym);
            }
            ExprKind::Lambda { params, .. } => {
                for param in arena.lambda_params(params) {
                    self.bound.insert(param.name);
                    self.site(param.name);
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
            // An element, a field or a slice is copied out of its holder.
            ExprKind::Subscript { object, index } => {
                self.read(object);
                for_each_subscript_expr(arena, index, &mut |part| self.read(part));
            }
            ExprKind::MemberAccess { object, .. } => self.read(object),
            // `x |> f` calls `f`.
            ExprKind::Pipe { left, right } if matches!(arena.expr_kind(right), ExprKind::Ident(_)) => {
                self.visit_expr(arena, left);
                self.read(right);
            }
            // `x |> f(y)` passes `f` the left side first, so no argument is at
            // the parameter its place says: nothing known of a function is
            // used there.
            ExprKind::Pipe { left, right } => {
                self.visit_expr(arena, left);
                let calls = self.calls.take();
                self.visit_expr(arena, right);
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
                let parts_slice = arena.fstring_parts(parts);
                let len = parts_slice.len();
                for &part in parts_slice {
                    if let FStringPart::Expr(value) = part {
                        if len >= 2 || !self.facts.passes_through(value) {
                            self.read(value);
                        } else {
                            self.visit_expr(arena, value);
                        }
                    }
                }
            }
            ExprKind::ListComp { element, generators } => {
                let looping = self.looping.len();
                for generator in arena.comp_gens(generators) {
                    self.walk_over(generator.iterable);
                    self.bind(generator.pattern);
                    self.str_walk(generator.pattern, generator.iterable);
                    for &condition in arena.exprs(generator.conditions) {
                        self.visit_expr(arena, condition);
                    }
                }
                self.visit_expr(arena, element);
                self.looping.truncate(looping);
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(sym) = *arena.expr_kind(callee)
                    && matches!(self.facts.allocates(expr), Some(Heap::Struct | Heap::Closure))
                {
                    self.named_callees.insert(sym);
                }
                self.call(callee, arena.args(args));
            }
            _ => walk_expr(self, arena, expr),
        }
    }
}

/// The ways out of a body: its `return`s and its end.
fn exits(arena: &AstArena, body: &[StmtId]) -> usize {
    struct Returns(usize);
    impl Visitor for Returns {
        fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
            match arena.stmt_kind(stmt) {
                // Its returns are its own.
                StmtKind::FnDef(_) => return,
                StmtKind::Return(_) => self.0 += 1,
                _ => {}
            }
            walk_stmt(self, arena, stmt);
        }
    }
    let mut returns = Returns(1);
    for &stmt in body {
        returns.visit_stmt(arena, stmt);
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
    body: &[StmtId],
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
    let (mut calls, exits) = (Some(calls), exits(facts.arena, body));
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
    body: &[StmtId],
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
        Some(heap)
    };

    let mut plan = Plan::default();
    // A `let` comes before the assignments to its name.
    let mut slot_of: HashMap<Symbol, usize> = HashMap::new();
    for binding in &scan.bindings {
        let Some(heap) = owns(&binding.name) else { continue };
        let read = scan.reads.get(&binding.stmt).copied().filter(|_| heap == Heap::List);
        let made =
            binding.heap.filter(|&h| !binding.called || heaps.get(&binding.name) == Some(&Some(h)));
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
        plan.counted_reads.extend(read);
        plan.stores.insert(binding.stmt, Store { name: binding.name, slot, fresh, read });
    }
    // A str the loop's name holds is freed with the list it came in, so no
    // use of the name may keep it. The name means that str nowhere else: one
    // binding, and no mention outside the loop, where the code would still
    // read the last str for a name of the module's.
    plan.str_walks = scan.str_walks.iter().copied().filter(|(_, name)| {
        scan.sites.get(name) == Some(&1)
            && !scan.kept.contains(name)
            && !scan.captured.contains(name)
            && !scan.returned.contains(name)
            && !scan.outside.contains(name)
            && !scan.in_blocks.contains(name)
            && !params.contains(name)
    }).collect();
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
        body: &[StmtId],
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
        let mut plan = self.with_facts(|facts| {
            plan(body, &state.param_symbols, facts, &self.call_facts, release_tensors, counts)
        });
        if !counts {
            plan.str_walks.clear();
        }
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
            arena: &self.arena,
            node_type: &|id| self.node_type(id).clone(),
            name: &|sym| self.resolve_sym(sym).to_string(),
            is_user_function: &|name| self.registry.functions.contains_key(name),
            defines_callable: &|name| self.defines_callable(name),
            returns_new_closure: &|name| self.registry.new_closure_fns.contains(name),
            reads_argument: &|name, i| self.escape.param_is_captive(name, i),
            reads_slot_argument: &|name, i| {
                self.escape.param_only_reads(name, i) && self.library_reads(name, i)
            },
            is_plain_function: &|name| self.plain_functions.contains(name),
            new_value: &|arena, expr, rests| self.with_values(|values| values.is_new(arena, expr, rests)),
            new_returns: &self.new_returns,
        })
    }

    /// The functions that must return new tensors for every `return` of `def`
    /// to, or `None` when one does not whatever they do.
    pub(crate) fn new_return_needs(&self, def: &nsl_ast::decl::FnDef) -> Option<Vec<String>> {
        self.with_facts(|facts| {
            // A `train`, `grad` or `distill` block frees and rewrites in ways the
            // walk does not follow.
            let refused = HashSet::new();
            let scan = Scan::of(self.arena.stmts(def.body.stmts), facts, &refused, false);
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
            let scan = Scan::of(self.arena.stmts(def.body.stmts), facts, &refused, false);
            if scan.lowered || scan.opaque {
                return None;
            }
            tensor_lists::tuple_returns(def, facts)
        })
    }

    /// Whether the value of `expr` is a tensor the statement made and alone
    /// holds.
    pub(crate) fn is_new_tensor(&self, expr: ExprId) -> bool {
        let mut rests = Rests::default();
        self.with_values(|values| values.is_new(&self.arena, expr, &mut rests))
            && rests.functions.iter().all(|f| self.new_returns.contains(f))
    }

    /// After a statement: if it writes a slot, free what the slot held and
    /// hand it the new value.
    pub(crate) fn store_owned(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        stmt: StmtId,
    ) -> Result<(), CodegenError> {
        let stmt_id = self.arena.stmt_id(stmt);
        let Some(store) = state.owned.plan.stores.get(&stmt_id).copied() else {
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
        if state.owned.plan.shares.contains(&stmt_id) {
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
        returned: Option<ExprId>,
    ) -> Result<(), CodegenError> {
        self.release_tuple_slots(builder, state)?;
        let moved = returned.and_then(|value| match *self.arena.expr_kind(unparen(&self.arena, value)) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_errors::{FileId, Level};

    /// The names of the loops in function `f` of `src` whose strs are freed
    /// with the list made for them, in order.
    fn freed(src: &str) -> Vec<String> {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize(src, FileId(0), &mut interner);
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        let analysis = nsl_semantic::analyze(&parsed.module, &mut interner);
        let errors: Vec<_> = (parsed.diagnostics.iter().chain(&analysis.diagnostics))
            .filter(|d| matches!(d.level, Level::Error))
            .map(|d| &d.message)
            .collect();
        assert!(errors.is_empty(), "{errors:?}\n{src}");
        let options = crate::CompileOptions::default();
        let mut compiler = Compiler::new(&parsed.module.arena, &interner, &analysis.type_map, &options).unwrap();
        compiler.declare_runtime_functions().unwrap();
        compiler.collect_module_consts(parsed.module.stmts()).unwrap();
        compiler.declare_user_functions(parsed.module.stmts()).unwrap();
        compiler.build_escape_analysis(parsed.module.stmts());
        let def = parsed.module.stmts().iter().find_map(|&stmt| match parsed.module.arena.stmt_kind(stmt) {
            StmtKind::FnDef(def) if compiler.resolve_sym(def.name) == "f" => Some(*def),
            _ => None,
        });
        let def = def.expect("a function f");
        let params = parsed.module.arena.params(def.params).iter().map(|p| p.name).collect();
        let found = compiler.with_facts(|facts| {
            plan(parsed.module.arena.stmts(def.body.stmts), &params, facts, &compiler.call_facts, true, true)
        });
        let mut names: Vec<_> = found.str_walks.into_iter().collect();
        names.sort_by_key(|(id, _)| id.0);
        names.into_iter().map(|(_, name)| compiler.resolve_sym(name).to_string()).collect()
    }

    /// `body` as the lines of `fn f(s: str, xs: list<str>, d: dict<str, str>)`.
    fn in_f(body: &str) -> String {
        let body = body.replace('\n', "\n    ");
        format!("fn f(s: str, xs: list<str>, d: dict<str, str>):\n    {body}\n")
    }

    #[test]
    fn a_name_that_is_only_read_has_its_strs_freed() {
        for body in [
            "for w in s.split(\" \"):\n    print(w)",
            "for w in s.split():\n    print(w, len(w), int(w), float(w))",
            "for w in s:\n    print(w == \"a\", w < \"b\", w in s, \"a\" in w, w in d)",
            "for w in s.split():\n    print(w.upper(), w.split(\",\"), w.find(\"a\"), w[0], w[1:])",
            "let out = \"\"\nfor w in s.split():\n    out += w\n    out = out + w + \"!\"",
            "for w in s.split():\n    print(f\"<{w}>\", \"x\".join(w.split(\",\")), w * 2)",
            "for w in s.split():\n    if w in d:\n        print(d[w])\n    d[w] = \"1\"",
            "for w in s.split():\n    for c in w:\n        print(c)\n        break",
            "let ns = [len(w) for w in s.split()]",
            "let ns = [w.upper() for w in s.split() if w != \"\"]",
            "for w in (s.split()):\n    print(w)",
        ] {
            let mut found = freed(&in_f(body));
            found.retain(|name| name == "w");
            assert_eq!(found, ["w"], "{body}");
        }
        let two = "for line in s.split(\"\\n\"):\n    for w in line.split():\n        print(w)";
        assert_eq!(freed(&in_f(two)), ["line", "w"]);
        let chars = "let n = [c for w in s.split() for c in w if c != \"a\"]";
        assert_eq!(freed(&in_f(chars)), ["w"]);
    }

    #[test]
    fn a_name_that_may_keep_its_str_leaks_it() {
        for body in [
            "for w in s.split():\n    xs.append(w)",
            "for w in s.split():\n    d[\"k\"] = w",
            "for w in s.split():\n    xs[0] = w",
            "for w in s.split():\n    let k = w\n    print(k)",
            "let k = \"\"\nfor w in s.split():\n    k = w\nprint(k)",
            "for w in s.split():\n    print(str(w))",
            "for w in s.split():\n    print(f\"{w}\")",
            "for w in s.split():\n    print(w if len(w) > 1 else \"x\")",
            "for w in s.split():\n    print([w])",
            "for w in s.split():\n    print((w, 1))",
            "for w in s.split():\n    print({\"k\": w})",
            "for w in s.split():\n    print(g(w))",
            "for w in s.split():\n    let h = || len(w)\n    print(h())",
            "for w in s.split():\n    print(w |> len)",
            "for w in s.split():\n    if w:\n        print(1)",
            "for w in s.split():\n    for c in (w):\n        print(c)",
            "let ns = [w for w in s.split()]",
            "let ns = [x for x in xs for w in s.split() if x == w or w]",
            "for w in s.split():\n    print(w)\nfor w in s.split():\n    print(w)",
            "for w in s.split():\n    for w in w.split():\n        print(w)\n    print(w)",
            "let w = \"before\"\nfor w in s.split():\n    print(w)\nprint(w)",
            "for w in xs:\n    print(w)",
            "for w in d:\n    print(w)",
            "for w in sorted(s.split()):\n    print(w)",
            "let x = ones([3])\nfor w in s.split():\n    let (l, g) = grad(x):\n        print(len(w))\n        x.sum()",
        ] {
            let src = format!("fn g(x: str) -> int:\n    return len(x)\n\n{}", in_f(body));
            let found = freed(&src);
            assert!(!found.iter().any(|name| name == "w"), "{body}: {found:?}");
        }
        for returned in ["return w", "return (w)"] {
            let src = format!("fn f(s: str) -> str:\n    for w in s.split():\n        {returned}\n    return \"\"\n");
            assert!(freed(&src).is_empty(), "{returned}");
        }
        let copied = "fn f(s: str) -> str:\n    for w in s.split():\n        return w + \"!\"\n    return \"\"\n";
        assert_eq!(freed(copied), ["w"]);
    }

    #[test]
    fn a_name_that_means_something_else_after_the_loop_leaks_its_strs() {
        // The checker gives `K` and `g` their module meaning after the loop,
        // while the code still reads the loop's last str.
        let constant = "const K = \"k\"\n\nfn f(s: str):\n    for K in s.split():\n        print(K)\n    print(K)\n";
        assert!(freed(constant).is_empty());
        let function = "fn g() -> int:\n    return 1\n\nfn f(s: str):\n    for g in s.split():\n        print(g)\n    let h = g\n";
        assert!(freed(function).is_empty());
        // Nothing after the loop says the name.
        let unread = "const K = \"k\"\n\nfn f(s: str):\n    for K in s.split():\n        print(K)\n";
        assert_eq!(freed(unread), ["K"]);
    }
}
