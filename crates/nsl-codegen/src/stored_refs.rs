//! Which values a program puts into a container that outlives their owner.
//!
//! A struct, model, list or dict holds a tensor's handle. A tensor computed
//! in place (`Box(t=x * 2.0)`) has to be moved into the container. A named
//! one needs a reference of its own when the container outlives the name,
//! which releases its reference when it is rebound or its loop iteration
//! ends. Codegen cannot see either at the store, so this pass answers:
//!
//! * [`StoredRefs::keeps`]: the call leaves this argument in what it returns
//!   (a constructor, or `fn wrap(p): return Box(t=p)`) with no reference of
//!   its own.
//! * [`StoredRefs::outlives`]: this element is in a container that is
//!   appended, stored or assigned somewhere, or one that is read after the
//!   element's name is rebound, or one with a name (or returned) whose
//!   element is read from a field the program stores into.
//!
//! * [`StoredRefs::field_reassigned`]: some statement stores into a field of
//!   this name, which releases the tensor the field held.
//! * [`StoredRefs::only_read`]: this element is in a list literal that is
//!   only read where it is written, so it lends the tensor to nothing that
//!   lasts.
//!
//! A callee that appends its parameter, or stores it in a field, takes the
//! reference there, so it does not `keep` it. A container handed to such a
//! callee does outlive its elements' names. A reference taken for a
//! container that is later dropped is never released, so both answers are
//! "no" unless the program shows otherwise.
//!
//! The same walk answers what codegen needs before it lets a name release a
//! tensor when it is bound again (see [`crate::tuple_ownership`]):
//!
//! * [`StoredRefs::releases_on_rebind`]: the name this pattern binds never
//!   holds a tensor it has no reference to.
//! * [`StoredRefs::borrowed_at_return`]: the names a function that returns a
//!   tuple of its own must not release.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use nsl_ast::arena::AstArena;
use nsl_ast::decl::{FnDef, ModelDef, ModelMember};
use nsl_ast::expr::{Arg, ExprKind, SubscriptKind};
use nsl_ast::ExprId;
use nsl_ast::pattern::PatternKind;
use nsl_ast::{PatternId, PatternSlice};
use nsl_ast::stmt::{Block, StmtKind};
use nsl_ast::StmtId;
use nsl_ast::TypeExprId;
use nsl_ast::visitor::{Visitor, walk_block, walk_expr, walk_pattern, walk_stmt};
use nsl_ast::{NodeId, Symbol};

use crate::escape::method_key;
use crate::expr::builtin_returns_owned_ref;
use crate::tuple_ownership::unparen;

mod loop_borrows;

#[derive(Debug, Clone, Default)]
struct Callee {
    /// 1 for a method, whose first parameter is the receiver.
    offset: usize,
    /// Parameters the value it returns holds.
    kept: Vec<bool>,
    /// Parameters it appends or stores somewhere.
    stored: Vec<bool>,
    /// The parameters that the result may be or hold.
    passes: Vec<bool>,
}

impl Callee {
    fn new(params: Vec<String>) -> Self {
        let offset = usize::from(params.first().is_some_and(|p| p == "self"));
        let kept = vec![false; params.len()];
        let stored = kept.clone();
        let passes = kept.clone();
        Callee { offset, kept, stored, passes }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StoredRefs {
    callees: HashMap<String, Callee>,
    /// Struct and model names. One without an entry in `callees` keeps
    /// every argument.
    constructors: HashSet<String>,
    outlives: HashSet<NodeId>,
    /// See [`Self::borrowed_element`].
    borrowed_elements: HashSet<NodeId>,
    /// See [`Self::value_mask`], by the lambda or the nested `fn` statement.
    value_masks: HashMap<NodeId, u16>,
    /// Arguments that what a call returns may hold once the call is over.
    escaping_args: HashSet<NodeId>,
    /// Calls, by callee, whose result may outlast the statement.
    escaping_calls: HashSet<NodeId>,
    /// Elements that take a reference because a loop's names borrow them
    /// beyond the loop. Apart from `outlives`: a mark does not show that a
    /// reference is taken (a call to a function value takes none), so it must
    /// not let a destructured name release what it holds.
    lent_to_loops: HashSet<NodeId>,
    /// Field names a statement of the program assigns to.
    reassigned_fields: HashSet<String>,
    only_read: HashSet<NodeId>,
    element_stored_fields: HashSet<String>,
    /// Whether the program has a `train` or `distill` block.
    trains: bool,
    /// Binding patterns whose name may release its tensor when bound again.
    releases: HashSet<NodeId>,
    /// By the node of a returned value.
    borrowed_at_return: HashMap<NodeId, HashSet<Symbol>>,
    /// Returned values that are a parameter, or another name for one.
    returned_params: HashSet<NodeId>,
    /// Functions and methods (`Model::method`) every `return` of which hands
    /// the caller a reference.
    hands_references: HashSet<String>,
}

/// The types of the module being compiled, for [`StoredRefs::analyze`].
pub(crate) struct Types<'a> {
    /// The names `let (..) = value` binds that are not tensors it takes a
    /// reference to.
    pub untaken: &'a dyn Fn(&AstArena, &[PatternId], ExprId) -> Vec<Symbol>,
    /// Whether an element read takes a reference, as `t[0]` of a tuple does.
    pub reads_tuple_tensor: &'a dyn Fn(&AstArena, ExprId) -> bool,
    /// Whether a value of this module has a tensor type, by which `return`
    /// takes a reference.
    pub is_tensor: &'a dyn Fn(&AstArena, ExprId) -> bool,
    /// Whether a value of this module can hold no tensor: a number, a str,
    /// or a container of such.
    pub holds_no_tensor: &'a dyn Fn(&AstArena, ExprId) -> bool,
    /// Whether a value of this module is known to be a list, dict, tuple or
    /// struct: what is read out of one is not a copy of it.
    pub is_container: &'a dyn Fn(&AstArena, ExprId) -> bool,
    /// Whether a value of this module is known to be a list of containers.
    pub lists_containers: &'a dyn Fn(&AstArena, ExprId) -> bool,
    /// Whether a function declared to return this returns a tensor.
    pub declares_tensor: &'a dyn Fn(&AstArena, Option<TypeExprId>) -> bool,
    /// Whether `object` in `object.method(..)` is a model, so that the call
    /// runs a method. A struct or dict may hold a function under that name.
    pub is_model: &'a dyn Fn(&AstArena, ExprId) -> bool,
    /// Whether a `for` over this value binds what the value holds: not the
    /// rows of a tensor, the keys of a dict or the numbers of a range.
    pub lends_elements: &'a dyn Fn(&AstArena, ExprId) -> bool,
    /// Whether a loop body may leave the value of one of the loop's names
    /// somewhere, given which names are locals there.
    pub keeps: &'a dyn Fn(&AstArena, &dyn Fn(Symbol) -> bool, Symbol, &Block) -> bool,
}

/// What [`StoredRefs::analyze`] reads.
pub struct Program<'a> {
    pub local_arena: &'a AstArena,
    pub imported_arena: &'a dyn Fn(&str) -> &'a AstArena,
    /// The function and method bodies of the module being compiled, by the
    /// name a call reaches them by (`Model::method` for a method).
    pub local: HashMap<String, &'a FnDef>,
    /// The same for imported modules.
    pub imported: HashMap<String, &'a FnDef>,
    /// The top-level statements of the module being compiled.
    pub stmts: &'a [StmtId],
    /// The models that module declares.
    pub models: Vec<ModelDef>,
    /// Every struct and model name in the program.
    pub constructors: HashSet<String>,
    /// The fields another module of the build assigns to.
    pub stored_elsewhere: &'a HashSet<String>,
    /// The functions and methods every return of which has a reference of
    /// the caller's own.
    pub handle_returns: &'a HashSet<String>,
    pub(crate) types: Types<'a>,
}

impl StoredRefs {
    /// Whether the call to `callee` leaves its argument number `arg` in the
    /// value it returns. A named argument is bound by its position too.
    pub fn keeps(&self, callee: &str, arg: usize) -> bool {
        match self.callees.get(callee) {
            Some(info) => info.kept.get(arg + info.offset).copied().unwrap_or(false),
            None => self.constructors.contains(callee),
        }
    }

    /// The mask of the parameters that the result of the lambda or nested
    /// function `id` holds without a reference of its own. A call through the
    /// value takes it one: see [`mask_bit`].
    pub fn value_mask(&self, id: NodeId) -> u16 {
        self.value_masks.get(&id).copied().unwrap_or(0)
    }

    /// Whether, where `arg` is given to a function value, the call's result
    /// may still hold it when the call is over: it is stored, returned, or
    /// outlives a rebinding of the name `arg` reads.
    pub fn escaping_arg(&self, arg: NodeId) -> bool {
        self.escaping_args.contains(&arg)
    }

    /// Whether what the call of `callee` returns may outlast the statement:
    /// it is stored, returned, or outlives a rebinding.
    pub fn escaping_call(&self, callee: NodeId) -> bool {
        self.escaping_calls.contains(&callee)
    }

    /// Whether the expression is what a lambda or nested function was lent
    /// and puts where nothing else takes a reference for it.
    pub fn borrowed_element(&self, element: NodeId) -> bool {
        self.borrowed_elements.contains(&element)
    }

    /// Whether the element expression is to take a reference where it is
    /// stored: its container may outlive the name the element is read from,
    /// or a loop's name borrows it beyond the loop.
    pub fn outlives(&self, element: NodeId) -> bool {
        self.outlives.contains(&element) || self.lent_to_loops.contains(&element)
    }

    /// Whether the program stores into a field named `field`, on any object.
    /// A statement of another module of the program stores into these.
    pub(crate) fn also_reassigned(&mut self, fields: &HashSet<String>) {
        self.reassigned_fields.extend(fields.iter().cloned());
    }

    pub fn field_reassigned(&self, field: &str) -> bool {
        self.reassigned_fields.contains(field)
    }

    /// Whether this element is in a list literal that is only read where it
    /// is written.
    pub fn only_read(&self, element: NodeId) -> bool {
        self.only_read.contains(&element)
    }

    /// Whether the program stores an element of a field named `field`. For a
    /// model array that replaces a sub-model.
    pub fn element_stored(&self, field: &str) -> bool {
        self.element_stored_fields.contains(field)
    }

    /// Whether the program has a `train` or `distill` block anywhere.
    pub fn trains(&self) -> bool {
        self.trains
    }

    /// Whether the name `pattern` binds holds a reference to every tensor it
    /// is ever bound to in its body, so that binding it again may release the
    /// one before.
    pub fn releases_on_rebind(&self, pattern: NodeId) -> bool {
        self.releases.contains(&pattern)
    }

    /// The names that, where `returned` is returned, may hold a tensor they
    /// have no reference to.
    pub fn borrowed_at_return(&self, returned: NodeId) -> Option<&HashSet<Symbol>> {
        self.borrowed_at_return.get(&returned)
    }

    /// Name no binding as one that may release what it holds.
    /// Whether `returned` is a name still holding what the caller lent.
    pub fn returns_param(&self, returned: NodeId) -> bool {
        self.returned_params.contains(&returned)
    }

    /// Whether the function may return a tensor it was only lent, with no
    /// reference for the caller.
    pub fn may_lend(&self, function: &str) -> bool {
        !self.hands_references.contains(function)
    }

    pub(crate) fn forget_bindings(&mut self) {
        self.releases.clear();
        self.borrowed_at_return.clear();
    }

    pub fn analyze<'a>(program: Program<'a>, resolve: &'a dyn Fn(Symbol) -> String) -> Self {
        let Program {
            local_arena,
            imported_arena,
            local,
            imported,
            stmts,
            models,
            constructors,
            stored_elsewhere,
            handle_returns,
            types,
        } = program;
        let mut refs = StoredRefs {
            constructors,
            ..StoredRefs::default()
        };
        let mut bodies = vec![Body {
            key: None,
            local: true,
            params: Vec::new(),
            facts: Facts::of_stmts(local_arena, stmts, &[], resolve),
            lent: HashSet::new(),
        }];
        for (is_local, defs) in [(false, &imported), (true, &local)] {
            for (key, def) in defs {
                let arena = if is_local { local_arena } else { imported_arena(key) };
                let params: Vec<String> =
                    arena.params(def.params).iter().map(|p| resolve(p.name)).collect();
                refs.callees.insert(key.clone(), Callee::new(params));
                let params: Vec<Symbol> = arena.params(def.params).iter().map(|p| p.name).collect();
                let body_stmts = arena.stmts(def.body.stmts);
                let facts = Facts::of_stmts(arena, body_stmts, &params, resolve);
                let lent = if is_local {
                    let names = with_aliases(params.iter().copied().collect(), &facts);
                    Reads::in_body(arena, body_stmts, &names, types.is_tensor).found
                } else {
                    HashSet::new()
                };
                bodies.push(Body {
                    key: Some(key.clone()),
                    local: is_local,
                    params,
                    facts,
                    lent,
                });
            }
        }
        // Every store, also one in a `fn` declared inside another body.
        let mut stores = FieldStores::default();
        stmts.iter().for_each(|&stmt| stores.visit_stmt(local_arena, stmt));
        for (key, def) in local.iter().map(|(_k, d)| (local_arena, d)).chain(
            imported
                .iter()
                .map(|(k, d)| (imported_arena(k), d)),
        ) {
            stores.visit_block(key, &def.body);
        }
        refs.reassigned_fields.extend(stores.fields.iter().map(|&field| resolve(field)));
        refs.reassigned_fields.extend(stored_elsewhere.iter().cloned());
        refs.element_stored_fields.extend(stores.elements.iter().map(|&field| resolve(field)));
        let calls = Callees {
            local_arena,
            imported_arena,
            local: &local,
            imported: &imported,
            bound: HashSet::new(),
            resolve,
            is_model: types.is_model,
        };
        refs.only_read = only_read(local_arena, stmts, calls, &refs.constructors);
        let unannounced = unannounced(local_arena, stmts, resolve, types.is_tensor);
        for body in &bodies {
            refs.trains |= body.facts.trains;
        }
        for body in &bodies {
            let Some(key) = &body.key else { continue };
            let Some(def) = local.get(key).or_else(|| imported.get(key)) else {
                continue;
            };
            let facts = &body.facts;
            let arena = facts.arena;
            let declared_tensor = (types.declares_tensor)(arena, def.return_type);
            let mut every = true;
            for &returned in &facts.returned {
                let value = unparen(arena, returned);
                let lent_param = matches!(*arena.expr_kind(value),
                    ExprKind::Ident(name) if declared_tensor && facts.still_lent(name));
                if body.local && lent_param {
                    refs.returned_params.insert(arena.expr_id(returned));
                }
                every &= lent_param
                    || (body.local && (types.is_tensor)(arena, value))
                    || matches!(
                        arena.expr_kind(value),
                        ExprKind::BinaryOp { .. } | ExprKind::UnaryOp { .. }
                    );
            }
            if every {
                refs.hands_references.insert(key.clone());
            }
        }
        // A model's constructor stores the values of its field initializers.
        for model in &models {
            let params: Vec<String> = local_arena
                .params(model.params)
                .iter()
                .map(|p| resolve(p.name))
                .collect();
            let mut callee = Callee::new(params.clone());
            let mut facts = Facts::empty(local_arena);
            for member in local_arena.model_members(model.members) {
                match member {
                    ModelMember::LayerDecl { init: Some(init), .. } => {
                        facts.fields.push(*init);
                    }
                    ModelMember::LayerDecl { name, init: None, .. } => {
                        let field = resolve(*name);
                        if let Some(i) = params.iter().position(|p| *p == field) {
                            callee.kept[i] = true;
                        }
                    }
                    ModelMember::Method(..) => {}
                }
            }
            refs.callees.insert(resolve(model.name), callee);
            bodies.push(Body {
                key: Some(resolve(model.name)),
                local: true,
                params: local_arena
                    .params(model.params)
                    .iter()
                    .map(|p| p.name)
                    .collect(),
                facts,
                lent: HashSet::new(),
            });
        }

        // Only where the types say so: an imported module has none, and a
        // parameter without one is a tensor.
        let nested = |arena: &AstArena, value: ExprId| {
            (types.is_container)(arena, value) && !(types.holds_no_tensor)(arena, value)
        };
        // What a body keeps depends on what the functions it calls keep.
        loop {
            let mut changed = false;
            let mut outlives = HashSet::new();
            let mut found = Vec::new();
            let mut handed = HashSet::new();
            for body in &bodies {
                let arena = body.facts.arena;
                let walk = Walk {
                    refs: &refs,
                    facts: &body.facts,
                    resolve,
                    values_keep: None,
                    itself: None,
                    nested: Some(&nested),
                    is_model: Some(types.is_model),
                    returns_from_values: None,
                    lists_containers: types.lists_containers,
                    lambdas: &RefCell::default(),
                };
                let mut returned = Marks::default();
                for &expr in &body.facts.returned {
                    walk.value(expr, &mut returned);
                }
                for &expr in &body.facts.fields {
                    walk.hold(expr, &mut returned);
                }
                let mut kept = walk.kept();
                let stored: HashSet<Symbol> =
                    kept.held.iter().chain(&kept.seen).copied().collect();
                walk.rebound(&mut kept);
                if body.local {
                    let stored_values =
                        body.facts.stored.iter().map(|&expr| arena.expr_id(expr));
                    handed.extend(stored_values.filter(|id| body.lent.contains(id)));
                    handed.extend(kept.elements.intersection(&body.lent).copied());
                    let tupled = walk.in_leaving_tuples(true);
                    handed.extend(tupled.intersection(&body.lent).copied());
                    outlives.extend(kept.elements);
                    outlives.extend(walk.fields_in_named_containers());
                    outlives.extend(returned.fields.iter().copied());
                }
                if let Some(key) = &body.key {
                    let kept_params: Vec<bool> =
                        body.params.iter().map(|p| returned.holds(p)).collect();
                    let stored_params: Vec<bool> =
                        body.params.iter().map(|p| stored.contains(p)).collect();
                    let passed_params: Vec<bool> = body
                        .params
                        .iter()
                        .map(|p| returned.seen.contains(p) || returned.holds(p))
                        .collect();
                    found.push((key.clone(), kept_params, stored_params, passed_params));
                }
            }
            let mut borrowed = handed;
            let mut value_masks = HashMap::new();
            for body in &unannounced {
                let mut walk = Walk {
                    refs: &refs,
                    facts: &body.facts,
                    resolve,
                    values_keep: None,
                    itself: None,
                    nested: Some(&nested),
                    is_model: Some(types.is_model),
                    returns_from_values: None,
                    lists_containers: types.lists_containers,
                    lambdas: &RefCell::default(),
                };
                let mut kept = walk.kept();
                walk.rebound(&mut kept);
                let mut mask = 0;
                let returned = loop {
                    walk.itself = body.name.map(|name| (name, mask));
                    let mut returned = Marks::default();
                    for &expr in &body.facts.returned {
                        walk.value(expr, &mut returned);
                    }
                    let unshared = walk.unshared(&body.params, &types);
                    let found = body
                        .params
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| returned.holds(p) || unshared.contains(p))
                        .fold(mask, |mask, (i, _)| mask | mask_bit(i));
                    if found == mask || body.name.is_none() {
                        mask = found;
                        break returned;
                    }
                    mask = found;
                };
                borrowed.extend(kept.elements.intersection(&body.lent).copied());
                borrowed.extend(returned.elements.intersection(&body.choices).copied());
                borrowed.extend(body.assigned.iter().copied());
                let tupled = walk.in_leaving_tuples(body.name.is_some());
                borrowed.extend(tupled.intersection(&body.lent).copied());
                outlives.extend(kept.elements);
                outlives.extend(walk.fields_in_named_containers());
                outlives.extend(returned.fields.iter().copied());
                if !returned.elements.is_disjoint(&body.captured) {
                    mask |= CAPTURES_HELD;
                }
                value_masks.insert(body.id, mask);
            }
            for (key, kept, stored, passes) in found {
                let Some(callee) = refs.callees.get_mut(&key) else {
                    continue;
                };
                for (flags, new) in [
                    (&mut callee.kept, kept),
                    (&mut callee.stored, stored),
                    (&mut callee.passes, passes),
                ] {
                    for (flag, new) in flags.iter_mut().zip(new) {
                        changed |= new && !*flag;
                        *flag |= new;
                    }
                }
            }
            if !changed {
                outlives.extend(borrowed.iter().copied());
                refs.outlives = outlives;
                refs.value_masks = value_masks;
                let mut escaping = HashSet::new();
                let mut escaping_calls = HashSet::new();
                let local_bodies = bodies.iter().filter(|body| body.local).map(|body| &body.facts);
                for facts in local_bodies.chain(unannounced.iter().map(|body| &body.facts)) {
                    let walk = Walk {
                        refs: &refs,
                        facts,
                        resolve,
                        values_keep: Some(types.is_model),
                        itself: None,
                        nested: Some(&nested),
                        is_model: Some(types.is_model),
                        returns_from_values: None,
                        lists_containers: types.lists_containers,
                        lambdas: &RefCell::default(),
                    };
                    let mut marks = walk.kept();
                    for &expr in &facts.returned {
                        walk.value(expr, &mut marks);
                    }
                    for &expr in &facts.fields {
                        walk.hold(expr, &mut marks);
                    }
                    walk.rebound(&mut marks);
                    escaping_calls.extend(marks.all_calls().copied());
                    escaping.extend(marks.elements);
                }
                for body in &unannounced {
                    let arena = body.facts.arena;
                    for (_, args) in &body.facts.calls {
                        let lent = args
                            .iter()
                            .map(|&arg| arena.expr_id(arg))
                            .filter(|id| body.lent.contains(id));
                        borrowed.extend(lent.filter(|id| escaping.contains(id)));
                    }
                }
                refs.escaping_args = escaping;
                refs.escaping_calls = escaping_calls;
                refs.borrowed_elements = borrowed;
                for body in bodies.iter().filter(|body| body.local) {
                    refs.lend_to_loops(&body.facts, resolve, &types);
                    let exposed = refs.exposed(&body.facts, resolve);
                    refs.bindings(&body.facts, &exposed, resolve, handle_returns, &types);
                }
                return refs;
            }
        }
    }
}

/// Builtins that copy what a list literal holds and keep nothing of it. Any
/// other may hand on the pointers (`zip`, `enumerate`, `sorted`).
const COPYING_BUILTINS: [&str; 6] = ["print", "len", "stack", "tensor_cat", "cat", "save_safetensors"];

impl StoredRefs {
    /// The names taken apart that something may hold without a reference of
    /// its own: a list or dict literal, or a constructor, that no rule gives
    /// one. Releasing such a name early would leave that holder, and whatever
    /// reads through it, pointing at freed memory.
    fn exposed(&self, facts: &Facts<'_>, resolve: &dyn Fn(Symbol) -> String) -> HashSet<Symbol> {
        let arena = facts.arena;
        let mut exposed = HashSet::new();
        if facts.taken_apart.is_empty() {
            return exposed;
        }
        let walk = Walk {
            refs: self,
            facts,
            resolve,
            values_keep: None,
            itself: None,
            nested: None,
            is_model: None,
            returns_from_values: None,
            lists_containers: &|_, _| false,
            lambdas: &RefCell::default(),
        };
        // Literals handed straight to a builtin that is done with them.
        let mut consumed = HashSet::new();
        for &(callee, ref args) in &facts.calls {
            let local_callee = match *arena.expr_kind(callee) {
                ExprKind::Ident(sym) => {
                    let name = resolve(sym);
                    if !facts.is_local(sym)
                        && !self.callees.contains_key(&name)
                        && COPYING_BUILTINS.contains(&name.as_str())
                    {
                        consumed.extend(
                            args.iter()
                                .map(|&arg| arena.expr_id(unparen(arena, arg))),
                        );
                    }
                    facts.is_local(sym)
                }
                _ => false,
            };
            let keys = walk.callee_keys(callee);
            for (i, &arg) in args.iter().enumerate() {
                if let ExprKind::Ident(name) = *arena.expr_kind(unparen(arena, arg))
                    && facts.taken_apart.contains(&name)
                    && !self.outlives.contains(&arena.expr_id(arg))
                    && (local_callee || keys.iter().any(|key| self.keeps(key, i)))
                {
                    exposed.insert(name);
                }
            }
        }
        for (literal, element, name) in &facts.elements {
            if facts.taken_apart.contains(name)
                && !self.outlives.contains(element)
                && !consumed.contains(literal)
            {
                exposed.insert(*name);
            }
        }
        exposed
    }

    /// Which names of a body may release what they hold.
    fn bindings(
        &mut self,
        facts: &Facts<'_>,
        exposed: &HashSet<Symbol>,
        resolve: &dyn Fn(Symbol) -> String,
        handle_returns: &HashSet<String>,
        types: &Types<'_>,
    ) {
        let arena = facts.arena;
        let mut borrows = facts.borrows.clone();
        borrows.extend(&facts.captured);
        borrows.extend(exposed);
        for &(name, function) in &facts.piped {
            let function = resolve(function);
            let hands_over = if self.callees.contains_key(&function) {
                handle_returns.contains(&function)
            } else {
                builtin_returns_owned_ref(&function)
            };
            if !hands_over {
                borrows.insert(name);
            }
        }
        for &(patterns, value) in &facts.destructures {
            borrows.extend((types.untaken)(arena, arena.patterns(patterns), value));
        }
        for &(name, value) in &facts.element_reads {
            if !(types.reads_tuple_tensor)(arena, value) {
                borrows.insert(name);
            }
        }
        for &(name, pattern) in &facts.patterns {
            if !borrows.contains(&name) {
                self.releases.insert(pattern);
            }
        }
        for &returned in &facts.returned {
            self.borrowed_at_return.insert(arena.expr_id(returned), borrows.clone());
        }
    }
}

/// Every name `pattern` binds.
pub(crate) fn pattern_names(arena: &AstArena, pattern: PatternId, names: &mut HashSet<Symbol>) {
    match *arena.pattern_kind(pattern) {
        PatternKind::Ident(name) | PatternKind::Rest(Some(name)) => {
            names.insert(name);
        }
        PatternKind::Tuple(items)
        | PatternKind::List(items)
        | PatternKind::Or(items)
        | PatternKind::Constructor { args: items, .. } => {
            for &item in arena.patterns(items) {
                pattern_names(arena, item, names);
            }
        }
        PatternKind::Wildcard | PatternKind::Literal(_) | PatternKind::Rest(None) => {}
    }
}

struct Body<'a> {
    key: Option<String>,
    /// Written in the module being compiled, so its node ids are the ones
    /// codegen asks about.
    local: bool,
    params: Vec<Symbol>,
    facts: Facts<'a>,
    /// Expressions that read a parameter, by its name or another. Only of a
    /// function of this module.
    lent: HashSet<NodeId>,
}

/// The places in one body where a value goes somewhere.
struct Facts<'a> {
    arena: &'a AstArena,
    returned: Vec<ExprId>,
    /// Assigned to a name, field or element that already exists.
    stored: Vec<ExprId>,
    /// Those of `stored` assigned to a name.
    renamed: HashSet<NodeId>,
    /// A `train` or `distill` block is among the statements.
    trains: bool,
    /// Passed to `append`, `push` or `insert`.
    appended: Vec<ExprId>,
    /// A model's field initializers.
    fields: Vec<ExprId>,
    /// Every call: what is called, and its arguments.
    calls: Vec<(ExprId, Vec<ExprId>)>,
    /// What each name is bound to.
    bound: HashMap<Symbol, Vec<ExprId>>,
    /// Each `let name = value`, and where it starts.
    lets: Vec<(Symbol, ExprId, u32)>,
    /// Where each name is assigned again: each statement's start and end.
    reassigned: HashMap<Symbol, Vec<(u32, u32)>>,
    /// The start and end of each loop.
    loops: Vec<(u32, u32)>,
    /// The patterns that bind names to what a value holds.
    binders: Vec<loop_borrows::Binder>,
    /// Where each name is read, but for where it is only assigned.
    reads: HashMap<Symbol, Vec<u32>>,
    /// Where each `let` or `grad` block binds a name.
    declared_at: HashMap<Symbol, Vec<u32>>,
    /// The last place each name is read.
    last_read: HashMap<Symbol, u32>,
    params: HashSet<Symbol>,
    /// Names bound so far, in source order: binding one again rebinds it.
    declared: HashSet<Symbol>,
    /// Names a `for`, `while let`, `match` or closure binds.
    shadows: HashSet<Symbol>,
    /// Names bound somewhere to a tensor they have no reference to.
    borrows: HashSet<Symbol>,
    /// Each name bound to a pipe's result, with the function piped into.
    piped: Vec<(Symbol, Symbol)>,
    /// Names a closure captures.
    captured: HashSet<Symbol>,
    /// Each name a `let` or a `grad` block binds, and the pattern's node.
    patterns: Vec<(Symbol, NodeId)>,
    /// Each `let (..) = value`: its patterns and the value.
    destructures: Vec<(PatternSlice, ExprId)>,
    /// Names bound in a loop to an element read, which borrows unless the
    /// container is a tuple.
    element_reads: Vec<(Symbol, ExprId)>,
    /// The names a destructuring `let` or a `grad` block binds.
    taken_apart: HashSet<Symbol>,
    /// Each element of a list or dict literal that is a name: the literal,
    /// the element and the name.
    elements: Vec<(NodeId, NodeId, Symbol)>,
}

impl<'a> Facts<'a> {
    fn empty(arena: &'a AstArena) -> Self {
        Facts {
            arena,
            returned: Vec::new(),
            stored: Vec::new(),
            renamed: HashSet::new(),
            trains: false,
            appended: Vec::new(),
            fields: Vec::new(),
            calls: Vec::new(),
            bound: HashMap::new(),
            lets: Vec::new(),
            reassigned: HashMap::new(),
            loops: Vec::new(),
            binders: Vec::new(),
            reads: HashMap::new(),
            declared_at: HashMap::new(),
            last_read: HashMap::new(),
            params: HashSet::new(),
            declared: HashSet::new(),
            shadows: HashSet::new(),
            borrows: HashSet::new(),
            piped: Vec::new(),
            captured: HashSet::new(),
            patterns: Vec::new(),
            destructures: Vec::new(),
            element_reads: Vec::new(),
            taken_apart: HashSet::new(),
            elements: Vec::new(),
        }
    }

    fn of_stmts(
        arena: &'a AstArena,
        stmts: &[StmtId],
        params: &[Symbol],
        resolve: &dyn Fn(Symbol) -> String,
    ) -> Self {
        let mut facts = Facts::empty(arena);
        facts.params = params.iter().copied().collect();
        let mut collect = Collect { facts, resolve };
        for &stmt in stmts {
            collect.visit_stmt(arena, stmt);
        }
        collect.facts
    }

    fn of_expr(
        arena: &'a AstArena,
        expr: ExprId,
        params: &[Symbol],
        resolve: &dyn Fn(Symbol) -> String,
    ) -> Self {
        let mut facts = Facts::empty(arena);
        facts.params = params.iter().copied().collect();
        facts.returned.push(expr);
        let mut collect = Collect { facts, resolve };
        collect.visit_expr(arena, expr);
        collect.facts
    }

    fn is_local(&self, name: Symbol) -> bool {
        self.params.contains(&name)
            || self.declared.contains(&name)
            || self.shadows.contains(&name)
    }

    /// Whether `name` holds what the caller lent: it is a parameter, or only
    /// another name for one, and is never bound again.
    fn still_lent(&self, mut name: Symbol) -> bool {
        for _ in 0..16 {
            if self.shadows.contains(&name) || self.reassigned.contains_key(&name) {
                return false;
            }
            if self.params.contains(&name) {
                return !self.declared.contains(&name);
            }
            let Some([value]) = self.bound.get(&name).map(Vec::as_slice) else {
                return false;
            };
            let ExprKind::Ident(other) = *self.arena.expr_kind(unparen(self.arena, *value)) else {
                return false;
            };
            name = other;
        }
        false
    }

    fn in_loop(&self, at: u32) -> bool {
        self.loops.iter().any(|&(from, to)| from <= at && at < to)
    }
}

struct Collect<'a, 'r> {
    facts: Facts<'a>,
    resolve: &'r dyn Fn(Symbol) -> String,
}

impl Collect<'_, '_> {
    fn declare(&mut self, arena: &AstArena, name: Symbol, stmt: StmtId) {
        let span = arena.stmt_span(stmt);
        self.facts.declared_at.entry(name).or_default().push(span.start.0);
        if !self.facts.declared.insert(name) {
            self.facts
                .reassigned
                .entry(name)
                .or_default()
                .push((span.start.0, span.end.0));
        }
    }

    /// The names a destructuring `let` or a `grad` block binds.
    fn declare_pattern(&mut self, arena: &AstArena, pattern: PatternId, stmt: StmtId) {
        match *arena.pattern_kind(pattern) {
            PatternKind::Ident(name) => {
                self.declare(arena, name, stmt);
                self.facts.patterns.push((name, arena.pattern_id(pattern)));
                self.facts.taken_apart.insert(name);
            }
            PatternKind::Rest(Some(name)) => {
                self.declare(arena, name, stmt);
                self.facts.taken_apart.insert(name);
            }
            PatternKind::Tuple(items) | PatternKind::List(items) => {
                for &item in arena.patterns(items) {
                    self.declare_pattern(arena, item, stmt);
                }
            }
            _ => {}
        }
    }

    fn stored_parts(&mut self, arena: &AstArena, value: ExprId) {
        match *arena.expr_kind(unparen(arena, value)) {
            ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items) => {
                for &item in arena.exprs(items) {
                    self.stored_parts(arena, item);
                }
            }
            ExprKind::Call { .. } | ExprKind::DictLiteral(_) | ExprKind::ListComp { .. } => {
                self.facts.stored.push(value);
            }
            _ => {}
        }
    }

    fn borrow_pattern(&mut self, arena: &AstArena, pattern: PatternId, stmt: StmtId) {
        pattern_names(arena, pattern, &mut self.facts.shadows);
        if self.facts.in_loop(arena.stmt_span(stmt).start.0) {
            pattern_names(arena, pattern, &mut self.facts.borrows);
        }
    }

    fn elements(&mut self, arena: &AstArena, literal: NodeId, items: &[ExprId]) {
        for &item in items {
            if let ExprKind::Ident(name) = *arena.expr_kind(unparen(arena, item)) {
                self.facts.elements.push((literal, arena.expr_id(item), name));
            }
        }
    }

    fn piped(&mut self, arena: &AstArena, name: Symbol, value: ExprId) {
        let mut functions = Vec::new();
        piped_into(arena, value, &mut functions);
        self.facts.piped.extend(functions.into_iter().map(|function| (name, function)));
    }

    /// Whether a name bound to `value` has a reference of its own to the
    /// tensor it gets.
    fn owns(&self, arena: &AstArena, value: ExprId) -> bool {
        match *arena.expr_kind(value) {
            ExprKind::Paren(inner) => self.owns(arena, inner),
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::BinaryOp { .. }
            | ExprKind::UnaryOp { .. } => true,
            ExprKind::Call { callee, .. } => match *arena.expr_kind(callee) {
                ExprKind::Ident(function) => !self.facts.is_local(function),
                ExprKind::MemberAccess { member, .. } => !matches!(
                    (self.resolve)(member).as_str(),
                    "get" | "pop" | "first" | "last" | "remove" | "to"
                ),
                _ => false,
            },
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.owns(arena, then_expr) && self.owns(arena, else_expr)
            }
            ExprKind::Pipe { right, .. } => {
                pipe_callee(arena, right).is_some_and(|function| !self.facts.is_local(function))
            }
            _ => false,
        }
    }
}

/// The name `x |> right` calls.
fn pipe_callee(arena: &AstArena, right: ExprId) -> Option<Symbol> {
    let callee = match *arena.expr_kind(right) {
        ExprKind::Call { callee, .. } => callee,
        _ => right,
    };
    match *arena.expr_kind(callee) {
        ExprKind::Ident(function) => Some(function),
        _ => None,
    }
}

/// The names of the functions `value` may be a pipe into.
fn piped_into(arena: &AstArena, value: ExprId, functions: &mut Vec<Symbol>) {
    match *arena.expr_kind(value) {
        ExprKind::Paren(inner) => piped_into(arena, inner, functions),
        ExprKind::IfExpr { then_expr, else_expr, .. } => {
            piped_into(arena, then_expr, functions);
            piped_into(arena, else_expr, functions);
        }
        ExprKind::Pipe { right, .. } => functions.extend(pipe_callee(arena, right)),
        _ => {}
    }
}

fn only_read<'c, 'a>(
    arena: &'a AstArena,
    stmts: &[StmtId],
    callees: Callees<'c, 'a>,
    constructors: &'c HashSet<String>,
) -> HashSet<NodeId> {
    let local = callees.local;
    let mut names = BoundAndRead::default();
    stmts.iter().for_each(|&stmt| names.visit_stmt(arena, stmt));
    local.values().for_each(|def| names.function(arena, def));
    let mut literals = ReadLiterals {
        arena,
        callees,
        read: names.read,
        constructors,
        elements: HashSet::new(),
        rebound: HashSet::new(),
    };
    let top = stmts.iter().copied().filter(|&stmt| !declares(arena, stmt)).collect::<Vec<_>>();
    let bodies = local
        .values()
        .map(|&def| (Some(def), arena.stmts(def.body.stmts).to_vec()));
    for (def, body) in std::iter::once((None, top)).chain(bodies) {
        let mut own = BoundAndRead::default();
        match def {
            Some(def) => own.function(arena, def),
            None => body.iter().for_each(|&stmt| own.visit_stmt(arena, stmt)),
        }
        literals.callees.bound = own.bound;
        let mut containers = NameContainers::default();
        body.iter().for_each(|&stmt| containers.visit_stmt(arena, stmt));
        let again = containers.bindings.iter().filter(|(_, n)| **n > 1);
        literals.rebound = again.map(|(name, _)| *name).collect();
        body.iter().for_each(|&stmt| literals.visit_stmt(arena, stmt));
        for &(name, value) in &containers.found {
            if literals.callees.only_reads_let(name, arena.expr_id(value), &body) {
                literals.read_only(value);
            }
        }
    }
    literals.elements
}

/// Every name a pattern or a parameter binds, every function declared inside
/// a block, and every name an expression mentions.
#[derive(Default)]
struct BoundAndRead {
    bound: HashSet<Symbol>,
    read: HashSet<Symbol>,
    /// The blocks the walk is inside.
    depth: u32,
}

impl BoundAndRead {
    fn function(&mut self, arena: &AstArena, def: &FnDef) {
        self.bound
            .extend(arena.params(def.params).iter().map(|param| param.name));
        self.visit_block(arena, &def.body);
    }
}

impl Visitor for BoundAndRead {
    fn visit_block(&mut self, arena: &AstArena, block: &Block) {
        self.depth += 1;
        walk_block(self, arena, block);
        self.depth -= 1;
    }

    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        if let StmtKind::FnDef(def) = arena.stmt_kind(stmt) {
            self.bound
                .extend(arena.params(def.params).iter().map(|param| param.name));
            if self.depth > 0 {
                self.bound.insert(def.name);
            }
        }
        walk_stmt(self, arena, stmt);
    }

    fn visit_pattern(&mut self, arena: &AstArena, pattern: PatternId) {
        if let PatternKind::Ident(name) = *arena.pattern_kind(pattern) {
            self.bound.insert(name);
        }
        walk_pattern(self, arena, pattern);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        match *arena.expr_kind(expr) {
            ExprKind::Ident(name) => {
                self.read.insert(name);
            }
            ExprKind::Lambda { params, .. } => {
                self.bound
                    .extend(arena.lambda_params(params).iter().map(|param| param.name));
            }
            _ => {}
        }
        walk_expr(self, arena, expr);
    }
}

/// The functions a call by name runs.
struct Callees<'c, 'a> {
    local_arena: &'a AstArena,
    imported_arena: &'a dyn Fn(&str) -> &'a AstArena,
    local: &'c HashMap<String, &'a FnDef>,
    imported: &'c HashMap<String, &'a FnDef>,
    /// The names that are variables or nested functions in the body being
    /// walked, which a call there may mean instead of the function of that
    /// name.
    bound: HashSet<Symbol>,
    resolve: &'c dyn Fn(Symbol) -> String,
    is_model: &'c dyn Fn(&AstArena, ExprId) -> bool,
}

impl<'c, 'a> Callees<'c, 'a> {
    fn arena_for(&self, key: &str) -> &'a AstArena {
        if self.local.contains_key(key) {
            self.local_arena
        } else {
            (self.imported_arena)(key)
        }
    }

    fn get(&self, arena: &AstArena, callee: ExprId) -> Option<(String, Option<&'a FnDef>)> {
        let ExprKind::Ident(callee) = *arena.expr_kind(callee) else {
            return None;
        };
        if self.bound.contains(&callee) {
            return None;
        }
        let name = (self.resolve)(callee);
        let def = self.local.get(&name).or_else(|| self.imported.get(&name));
        let def = def.copied();
        Some((name, def))
    }

    fn methods(&self, arena: &AstArena, callee: ExprId) -> Option<Vec<(String, &'a FnDef, usize)>> {
        let ExprKind::MemberAccess { object, member } = *arena.expr_kind(callee) else {
            return None;
        };
        let method = (self.resolve)(member);
        if is_store_method(&method) || !(self.is_model)(arena, object) {
            return None;
        }
        let suffix = method_key("", &method);
        let found: Vec<_> = self
            .local
            .iter()
            .chain(self.imported)
            .filter(|(key, _)| key.ends_with(&suffix))
            .map(|(key, def)| {
                let def_arena = self.arena_for(key);
                let receiver = def_arena
                    .params(def.params)
                    .first()
                    .map(|p| (self.resolve)(p.name));
                (key.clone(), *def, usize::from(receiver.is_some_and(|p| p == "self")))
            })
            .collect();
        (!found.is_empty()).then_some(found)
    }

    fn takes_elements_only(
        &self,
        name: &str,
        def: &FnDef,
        param: Symbol,
        seen: &mut HashSet<(String, Symbol)>,
    ) -> bool {
        if !seen.insert((name.to_string(), param)) {
            return true;
        }
        let def_arena = self.arena_for(name);
        let mut names = BoundAndRead::default();
        names.function(def_arena, def);
        let inside = Callees { bound: names.bound, ..*self };
        let mut uses = ElementUses {
            name: param,
            callees: &inside,
            inside: false,
            only: true,
            passed: Vec::new(),
            declared: None,
        };
        uses.visit_block(def_arena, &def.body);
        uses.only
            && uses
                .passed
                .iter()
                .all(|(name, def, param)| self.takes_elements_only(name, def, *param, seen))
    }

    fn only_reads_let(&self, name: Symbol, value: NodeId, body: &[StmtId]) -> bool {
        let mut uses = ElementUses {
            name,
            callees: self,
            inside: false,
            only: true,
            passed: Vec::new(),
            declared: Some(value),
        };
        body.iter().for_each(|&stmt| uses.visit_stmt(self.local_arena, stmt));
        let mut seen = HashSet::new();
        uses.only
            && uses
                .passed
                .iter()
                .all(|(name, def, param)| self.takes_elements_only(name, def, *param, &mut seen))
    }
}

pub(crate) fn mask_bit(i: usize) -> u16 {
    1 << i.min(14)
}

pub(crate) const CAPTURES_HELD: u16 = 1 << 15;

struct Unannounced<'a> {
    id: NodeId,
    name: Option<Symbol>,
    params: Vec<Symbol>,
    facts: Facts<'a>,
    lent: HashSet<NodeId>,
    captured: HashSet<NodeId>,
    assigned: HashSet<NodeId>,
    choices: HashSet<NodeId>,
}

fn each_read(arena: &AstArena, expr: ExprId, read: &mut dyn FnMut(Symbol)) {
    match *arena.expr_kind(unparen(arena, expr)) {
        ExprKind::Ident(name) => read(name),
        ExprKind::IfExpr { then_expr, else_expr, .. } => {
            each_read(arena, then_expr, read);
            each_read(arena, else_expr, read);
        }
        ExprKind::BlockExpr(ref block) => {
            if let Some(&last_stmt) = arena.stmts(block.stmts).last()
                && let StmtKind::Expr(last) = *arena.stmt_kind(last_stmt)
            {
                each_read(arena, last, read);
            }
        }
        _ => {}
    }
}

fn reads(arena: &AstArena, names: &HashSet<Symbol>, expr: ExprId) -> bool {
    let mut any = false;
    each_read(arena, expr, &mut |name| any |= names.contains(&name));
    any
}

fn with_aliases(mut names: HashSet<Symbol>, facts: &Facts<'_>) -> HashSet<Symbol> {
    let arena = facts.arena;
    let mut flows: HashMap<Symbol, Vec<Symbol>> = HashMap::new();
    let mut flow = |value: ExprId, into: &[Symbol]| {
        each_read(arena, value, &mut |read| {
            flows.entry(read).or_default().extend_from_slice(into);
        });
    };
    for (&name, values) in &facts.bound {
        for &value in values {
            flow(value, &[name]);
        }
    }
    for &(patterns, value) in &facts.destructures {
        let pats = arena.patterns(patterns);
        if let ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items) =
            *arena.expr_kind(unparen(arena, value))
            && arena.exprs(items).len() == pats.len()
        {
            for (&pattern, &item) in pats.iter().zip(arena.exprs(items)) {
                let mut bound = HashSet::new();
                pattern_names(arena, pattern, &mut bound);
                flow(item, &bound.into_iter().collect::<Vec<_>>());
            }
        }
    }
    for (bound, source) in facts.binders.iter().filter_map(loop_borrows::Binder::of_match) {
        flow(source, &bound.iter().copied().collect::<Vec<_>>());
    }
    let mut next: Vec<Symbol> = names.iter().copied().collect();
    while let Some(name) = next.pop() {
        for &into in flows.get(&name).into_iter().flatten() {
            if names.insert(into) {
                next.push(into);
            }
        }
    }
    names
}

struct Reads<'a> {
    of: &'a HashSet<Symbol>,
    is_tensor: &'a dyn Fn(&AstArena, ExprId) -> bool,
    found: HashSet<NodeId>,
    assigned: HashSet<NodeId>,
    choices: HashSet<NodeId>,
}

impl<'a> Reads<'a> {
    fn in_body(
        arena: &AstArena,
        stmts: &[StmtId],
        of: &'a HashSet<Symbol>,
        is_tensor: &'a dyn Fn(&AstArena, ExprId) -> bool,
    ) -> Self {
        let mut found = Reads {
            of,
            is_tensor,
            found: HashSet::new(),
            assigned: HashSet::new(),
            choices: HashSet::new(),
        };
        stmts.iter().for_each(|&stmt| found.visit_stmt(arena, stmt));
        found
    }

    fn in_expr(
        arena: &AstArena,
        expr: ExprId,
        of: &'a HashSet<Symbol>,
        is_tensor: &'a dyn Fn(&AstArena, ExprId) -> bool,
    ) -> Self {
        let mut found = Reads {
            of,
            is_tensor,
            found: HashSet::new(),
            assigned: HashSet::new(),
            choices: HashSet::new(),
        };
        found.visit_expr(arena, expr);
        found
    }
}

impl Visitor for Reads<'_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        if let StmtKind::Assign { value, .. } = *arena.stmt_kind(stmt)
            && reads(arena, self.of, value)
        {
            self.assigned.insert(arena.expr_id(value));
        }
        walk_stmt(self, arena, stmt);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        if reads(arena, self.of, expr) {
            let eid = arena.expr_id(expr);
            self.found.insert(eid);
            if matches!(arena.expr_kind(expr), ExprKind::IfExpr { .. })
                && !(self.is_tensor)(arena, expr)
            {
                self.choices.insert(eid);
            }
        }
        walk_expr(self, arena, expr);
    }
}

fn unannounced<'a>(
    arena: &'a AstArena,
    stmts: &[StmtId],
    resolve: &'a dyn Fn(Symbol) -> String,
    is_tensor: &'a dyn Fn(&AstArena, ExprId) -> bool,
) -> Vec<Unannounced<'a>> {
    struct Find<'a> {
        arena: &'a AstArena,
        depth: u32,
        found: Vec<Unannounced<'a>>,
        resolve: &'a dyn Fn(Symbol) -> String,
        is_tensor: &'a dyn Fn(&AstArena, ExprId) -> bool,
    }
    impl<'a> Find<'a> {
        fn record(&mut self, id: NodeId, params: Vec<Symbol>, facts: Facts<'a>, lambda: bool, lambda_expr: Option<ExprId>) {
            let own: HashSet<Symbol> = params.iter().copied().collect();
            let captures: HashSet<Symbol> = facts
                .reads
                .keys()
                .filter(|name| lambda && !own.contains(name))
                .copied()
                .collect();
            let lent_names = with_aliases(own.union(&captures).copied().collect(), &facts);
            let Reads {
                found: lent,
                assigned,
                choices,
                ..
            } = match lambda_expr {
                Some(expr) => Reads::in_expr(self.arena, expr, &lent_names, self.is_tensor),
                None => unreachable!(),
            };
            let captures = with_aliases(captures, &facts);
            let captured = match lambda_expr {
                Some(expr) => Reads::in_expr(self.arena, expr, &captures, self.is_tensor).found,
                None => unreachable!(),
            };
            self.found.push(Unannounced {
                id,
                name: None,
                params,
                facts,
                lent,
                captured,
                assigned,
                choices,
            });
        }

        fn body_stmts(&mut self, id: NodeId, stmts: &[StmtId], params: Vec<Symbol>, lambda: bool) {
            let facts = Facts::of_stmts(self.arena, stmts, &params, self.resolve);
            let own: HashSet<Symbol> = params.iter().copied().collect();
            let captures: HashSet<Symbol> = facts
                .reads
                .keys()
                .filter(|name| lambda && !own.contains(name))
                .copied()
                .collect();
            let lent_names = with_aliases(own.union(&captures).copied().collect(), &facts);
            let Reads {
                found: lent,
                assigned,
                choices,
                ..
            } = Reads::in_body(self.arena, stmts, &lent_names, self.is_tensor);
            let captures = with_aliases(captures, &facts);
            let captured = Reads::in_body(self.arena, stmts, &captures, self.is_tensor).found;
            self.found.push(Unannounced {
                id,
                name: None,
                params,
                facts,
                lent,
                captured,
                assigned,
                choices,
            });
        }
    }
    impl Visitor for Find<'_> {
        fn visit_block(&mut self, arena: &AstArena, block: &Block) {
            self.depth += 1;
            walk_block(self, arena, block);
            self.depth -= 1;
        }

        fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
            if let StmtKind::FnDef(def) = arena.stmt_kind(stmt)
                && self.depth > 0
            {
                let params = arena.params(def.params).iter().map(|p| p.name).collect();
                let sid = arena.stmt_id(stmt);
                let name = def.name;
                self.body_stmts(sid, arena.stmts(def.body.stmts), params, false);
                if let Some(body) = self.found.iter_mut().find(|body| body.id == sid) {
                    body.name = Some(name);
                }
            }
            walk_stmt(self, arena, stmt);
        }

        fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
            if let ExprKind::Lambda { params, body } = *arena.expr_kind(expr) {
                let params: Vec<Symbol> =
                    arena.lambda_params(params).iter().map(|p| p.name).collect();
                let facts = Facts::of_expr(self.arena, body, &params, self.resolve);
                self.record(arena.expr_id(expr), params, facts, true, Some(body));
            }
            walk_expr(self, arena, expr);
        }
    }
    let mut find = Find {
        arena,
        depth: 0,
        found: Vec::new(),
        resolve,
        is_tensor,
    };
    stmts.iter().for_each(|&stmt| find.visit_stmt(arena, stmt));
    find.found
}

/// The parameters of unknown type that a tuple or an inner closure of the
/// returned value holds: neither takes a reference of its own to such a value.
/// Only what can reach the result is looked at.
struct Unshared<'w, 'b, 'a, 't> {
    walk: &'w Walk<'b, 'a>,
    types: &'w Types<'t>,
    params: &'w [Symbol],
    inside_lambda: bool,
    followed: HashSet<Symbol>,
    found: HashSet<Symbol>,
}

impl Unshared<'_, '_, '_, '_> {
    fn note(&mut self, expr: ExprId) {
        let arena = self.walk.facts.arena;
        if let ExprKind::Ident(name) = *arena.expr_kind(unparen(arena, expr))
            && self.params.contains(&name)
            && !(self.types.is_tensor)(arena, expr)
        {
            self.found.insert(name);
        }
    }

    fn call(&mut self, call: ExprId, callee: ExprId, args: &[ExprId]) {
        let walk = self.walk;
        let arena = walk.facts.arena;
        let keys = walk.callee_keys(callee);
        let (stores, copies) = match *arena.expr_kind(callee) {
            ExprKind::MemberAccess { member, .. } => {
                (is_store_method(&(walk.resolve)(member)), false)
            }
            ExprKind::Ident(name) => {
                let builtin = !walk.facts.is_local(name)
                    && !walk.refs.callees.contains_key(&(walk.resolve)(name))
                    && COPYING_BUILTINS.contains(&(walk.resolve)(name).as_str());
                (false, builtin)
            }
            _ => (false, false),
        };
        let holds = stores
            || !(copies
                || (self.types.holds_no_tensor)(arena, call)
                || (self.types.is_tensor)(arena, call));
        self.visit_expr(arena, callee);
        for (i, &arg) in args.iter().enumerate() {
            let stored = keys.iter().any(|key| {
                walk.refs.callees.get(key).is_some_and(|info| {
                    info.stored.get(i + info.offset).copied().unwrap_or(false)
                })
            });
            if holds || stored {
                self.visit_expr(arena, arg);
            }
        }
    }
}

impl Visitor for Unshared<'_, '_, '_, '_> {
    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        match *arena.expr_kind(expr) {
            ExprKind::Call { callee, args } => {
                let args: Vec<ExprId> = arena.args(args).iter().map(|a| a.value).collect();
                self.call(expr, callee, &args);
            }
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match *arena.expr_kind(right) {
                    ExprKind::Call { callee, args } => (callee, arena.args(args)),
                    _ => (right, &[][..]),
                };
                let args: Vec<ExprId> =
                    std::iter::once(left).chain(rest.iter().map(|a| a.value)).collect();
                self.call(expr, callee, &args);
            }
            _ if (self.types.holds_no_tensor)(arena, expr) => {}
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.visit_expr(arena, then_expr);
                self.visit_expr(arena, else_expr);
            }
            ExprKind::TupleLiteral(items) => {
                for &item in arena.exprs(items) {
                    self.note(item);
                }
                walk_expr(self, arena, expr);
            }
            ExprKind::Subscript { object, index }
                if matches!(
                    (arena.expr_kind(unparen(arena, object)), arena.subscript(index)),
                    (ExprKind::TupleLiteral(_), SubscriptKind::Index(at))
                        if matches!(arena.expr_kind(*at), ExprKind::IntLiteral(_))
                ) =>
            {
                if let (ExprKind::TupleLiteral(items), SubscriptKind::Index(at)) =
                    (arena.expr_kind(unparen(arena, object)), arena.subscript(index))
                    && let ExprKind::IntLiteral(at) = *arena.expr_kind(*at)
                    && let Some(&item) =
                        usize::try_from(at).ok().and_then(|at| arena.exprs(*items).get(at))
                {
                    self.note(item);
                    self.visit_expr(arena, item);
                }
            }
            ExprKind::Lambda { .. } => {
                let outer = std::mem::replace(&mut self.inside_lambda, true);
                walk_expr(self, arena, expr);
                self.inside_lambda = outer;
            }
            ExprKind::Ident(name) => {
                if self.inside_lambda {
                    self.note(expr);
                }
                let facts = self.walk.facts;
                if !self.params.contains(&name) && self.followed.insert(name) {
                    for &value in facts.bound.get(&name).into_iter().flatten() {
                        self.visit_expr(arena, value);
                    }
                }
            }
            _ => walk_expr(self, arena, expr),
        }
    }
}

impl Walk<'_, '_> {
    fn unshared(&self, params: &[Symbol], types: &Types<'_>) -> HashSet<Symbol> {
        let mut unshared = Unshared {
            walk: self,
            types,
            params,
            inside_lambda: false,
            followed: HashSet::new(),
            found: HashSet::new(),
        };
        for &returned in &self.facts.returned {
            unshared.visit_expr(self.facts.arena, returned);
        }
        unshared.found
    }
}

fn named_items(arena: &AstArena, value: ExprId) -> Vec<Symbol> {
    let name = |item: ExprId| match *arena.expr_kind(unparen(arena, item)) {
        ExprKind::Ident(name) => Some(name),
        _ => None,
    };
    match *arena.expr_kind(unparen(arena, value)) {
        ExprKind::ListLiteral(items) => arena.exprs(items).iter().copied().filter_map(name).collect(),
        ExprKind::DictLiteral(pairs) => {
            arena.pair_exprs(pairs).iter().map(|&(_, v)| v).filter_map(name).collect()
        }
        ExprKind::Call { args, .. } => {
            arena.args(args).iter().map(|arg| arg.value).filter_map(name).collect()
        }
        _ => Vec::new(),
    }
}

#[derive(Default)]
struct NameContainers {
    found: Vec<(Symbol, ExprId)>,
    bindings: HashMap<Symbol, u32>,
}

impl Visitor for NameContainers {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match *arena.stmt_kind(stmt) {
            StmtKind::VarDecl { pattern, value, .. } => {
                if let PatternKind::Ident(name) = *arena.pattern_kind(pattern) {
                    *self.bindings.entry(name).or_default() += 1;
                    if let Some(value) = value
                        && !named_items(arena, value).is_empty()
                    {
                        self.found.push((name, value));
                    }
                }
            }
            StmtKind::Assign { target, .. } => {
                if let ExprKind::Ident(name) = *arena.expr_kind(target) {
                    *self.bindings.entry(name).or_default() += 1;
                }
            }
            _ => {}
        }
        walk_stmt(self, arena, stmt);
    }
}

fn declares(arena: &AstArena, stmt: StmtId) -> bool {
    match *arena.stmt_kind(stmt) {
        StmtKind::FnDef(_) | StmtKind::ModelDef(_) => true,
        StmtKind::Decorated { stmt, .. } => declares(arena, stmt),
        _ => false,
    }
}

fn walked_lists(
    arena: &AstArena,
    callees: &Callees<'_, '_>,
    pattern: PatternId,
    iterable: ExprId,
) -> Option<Vec<Arg>> {
    let ExprKind::Call { callee, args } = *arena.expr_kind(unparen(arena, iterable)) else {
        return None;
    };
    let apart = matches!(*arena.pattern_kind(pattern), PatternKind::Tuple(parts)
        if arena.patterns(parts).iter().all(|&p| matches!(arena.pattern_kind(p), PatternKind::Ident(_) | PatternKind::Wildcard)));
    let (name, None) = callees.get(arena, callee)? else {
        return None;
    };
    (name == "reversed" || (apart && matches!(name.as_str(), "zip" | "enumerate")))
        .then(|| arena.args(args).to_vec())
}

fn parameter(arena: &AstArena, def: &FnDef, i: usize, arg: &Arg) -> Option<Symbol> {
    let params = arena.params(def.params);
    match arg.name {
        Some(named) => params.iter().find(|p| p.name == named),
        None => params.get(i),
    }
    .map(|p| p.name)
}

struct ReadLiterals<'c, 'a> {
    arena: &'a AstArena,
    callees: Callees<'c, 'a>,
    read: HashSet<Symbol>,
    constructors: &'c HashSet<String>,
    elements: HashSet<NodeId>,
    rebound: HashSet<Symbol>,
}

impl ReadLiterals<'_, '_> {
    fn borrowed(&mut self, items: impl Iterator<Item = ExprId>) {
        let arena = self.arena;
        let borrowed = items.filter(|&item| match *arena.expr_kind(unparen(arena, item)) {
            ExprKind::MemberAccess { .. } => true,
            ExprKind::Ident(name) => !self.rebound.contains(&name),
            _ => false,
        });
        self.elements.extend(borrowed.map(|item| arena.expr_id(item)));
    }

    fn list(&mut self, list: ExprId) {
        let arena = self.arena;
        if let ExprKind::ListLiteral(items) = *arena.expr_kind(unparen(arena, list)) {
            self.borrowed(arena.exprs(items).iter().copied());
        }
    }

    fn walked(&mut self, pattern: PatternId, iterable: ExprId) {
        self.list(iterable);
        let walked = walked_lists(self.arena, &self.callees, pattern, iterable);
        for arg in walked.into_iter().flatten() {
            self.list(arg.value);
        }
    }

    fn read_only(&mut self, value: ExprId) {
        let arena = self.arena;
        match *arena.expr_kind(unparen(arena, value)) {
            ExprKind::ListLiteral(items) => self.borrowed(arena.exprs(items).iter().copied()),
            ExprKind::DictLiteral(pairs) => {
                self.borrowed(arena.pair_exprs(pairs).iter().map(|&(_, value)| value))
            }
            ExprKind::Call { callee, args }
                if self
                    .callees
                    .get(arena, callee)
                    .is_some_and(|(name, _)| self.constructors.contains(&name)) =>
            {
                self.borrowed(arena.args(args).iter().map(|arg| arg.value));
            }
            _ => {}
        }
    }
}

impl Visitor for ReadLiterals<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match *arena.stmt_kind(stmt) {
            StmtKind::For { pattern, iterable, .. } => self.walked(pattern, iterable),
            StmtKind::VarDecl { pattern, value: Some(value), .. }
                if matches!(*arena.pattern_kind(pattern), PatternKind::Ident(name) if !self.read.contains(&name)) =>
            {
                self.read_only(value);
            }
            _ => {}
        }
        walk_stmt(self, arena, stmt);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        if let ExprKind::Call { callee, args } = *arena.expr_kind(expr) {
            let reads = |name: &str, def: &FnDef, i: usize, arg: &Arg| {
                let def_arena = self.callees.arena_for(name);
                parameter(def_arena, def, i, arg).is_some_and(|param| {
                    self.callees.takes_elements_only(name, def, param, &mut HashSet::new())
                })
            };
            let args = arena.args(args);
            let mut read = Vec::new();
            match self.callees.get(arena, callee) {
                Some((name, Some(def))) => {
                    for (i, arg) in args.iter().enumerate() {
                        if reads(&name, def, i, arg) {
                            read.push(arg.value);
                        }
                    }
                }
                Some((name, None)) if COPYING_BUILTINS.contains(&name.as_str()) => {
                    read.extend(args.iter().map(|arg| arg.value));
                }
                Some(_) => {}
                None => {
                    if let Some(methods) = self.callees.methods(arena, callee) {
                        for (i, arg) in args.iter().enumerate() {
                            if methods
                                .iter()
                                .all(|(key, def, before)| reads(key, def, i + before, arg))
                            {
                                read.push(arg.value);
                            }
                        }
                    }
                }
            }
            read.into_iter().for_each(|value| self.read_only(value));
        }
        if let ExprKind::ListComp { generators, .. } = *arena.expr_kind(expr) {
            for generator in arena.comp_gens(generators) {
                self.walked(generator.pattern, generator.iterable);
            }
        }
        walk_expr(self, arena, expr);
    }
}

struct ElementUses<'c, 'a> {
    name: Symbol,
    callees: &'c Callees<'c, 'a>,
    inside: bool,
    only: bool,
    passed: Vec<(String, &'a FnDef, Symbol)>,
    declared: Option<NodeId>,
}

impl ElementUses<'_, '_> {
    fn is_param(&self, arena: &AstArena, expr: ExprId) -> bool {
        !self.inside
            && matches!(*arena.expr_kind(unparen(arena, expr)), ExprKind::Ident(name) if name == self.name)
    }
}

impl Visitor for ElementUses<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match *arena.stmt_kind(stmt) {
            StmtKind::VarDecl { value: Some(value), .. }
                if self.declared == Some(arena.expr_id(value)) =>
            {
                self.visit_expr(arena, value);
            }
            StmtKind::For { pattern, iterable, ref body }
                if walked_lists(arena, self.callees, pattern, iterable).is_some() =>
            {
                let args = walked_lists(arena, self.callees, pattern, iterable).unwrap();
                for arg in &args {
                    if !self.is_param(arena, arg.value) {
                        self.visit_expr(arena, arg.value);
                    }
                }
                self.visit_pattern(arena, pattern);
                self.visit_block(arena, body);
            }
            StmtKind::For { pattern, iterable, ref body } if self.is_param(arena, iterable) => {
                self.visit_pattern(arena, pattern);
                self.visit_block(arena, body);
            }
            StmtKind::FnDef(ref def) => {
                let outside = std::mem::replace(&mut self.inside, true);
                self.visit_block(arena, &def.body);
                self.inside = outside;
            }
            _ => walk_stmt(self, arena, stmt),
        }
    }

    fn visit_pattern(&mut self, arena: &AstArena, pattern: PatternId) {
        if matches!(*arena.pattern_kind(pattern), PatternKind::Ident(name) if name == self.name) {
            self.only = false;
        }
        walk_pattern(self, arena, pattern);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        match *arena.expr_kind(expr) {
            ExprKind::Ident(name) => self.only &= name != self.name,
            ExprKind::Subscript { object, index } if self.is_param(arena, object) => {
                match *arena.subscript(index) {
                    SubscriptKind::Index(index) => self.visit_expr(arena, index),
                    _ => self.only = false,
                }
            }
            ExprKind::MemberAccess { object, .. } if self.is_param(arena, object) => {}
            ExprKind::ListComp { element, generators } => {
                for generator in arena.comp_gens(generators) {
                    let walked =
                        walked_lists(arena, self.callees, generator.pattern, generator.iterable);
                    if let Some(args) = walked {
                        for arg in args {
                            if !self.is_param(arena, arg.value) {
                                self.visit_expr(arena, arg.value);
                            }
                        }
                    } else if !self.is_param(arena, generator.iterable) {
                        self.visit_expr(arena, generator.iterable);
                    }
                    self.visit_pattern(arena, generator.pattern);
                    for &c in arena.exprs(generator.conditions) {
                        self.visit_expr(arena, c);
                    }
                }
                self.visit_expr(arena, element);
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::MemberAccess { object, member } = *arena.expr_kind(callee) {
                    self.only &=
                        !self.is_param(arena, object) || (self.callees.resolve)(member) == "len";
                }
                let args = arena.args(args);
                let Some((name, def)) = self.callees.get(arena, callee) else {
                    let Some(methods) = self.callees.methods(arena, callee) else {
                        return walk_expr(self, arena, expr);
                    };
                    self.visit_expr(arena, callee);
                    for (i, arg) in args.iter().enumerate() {
                        if !self.is_param(arena, arg.value) {
                            self.visit_expr(arena, arg.value);
                            continue;
                        }
                        for (key, def, before) in &methods {
                            let def_arena = self.callees.arena_for(key);
                            match parameter(def_arena, def, i + before, arg) {
                                Some(param) => self.passed.push((key.clone(), *def, param)),
                                None => self.only = false,
                            }
                        }
                    }
                    return;
                };
                let copies = COPYING_BUILTINS.contains(&name.as_str());
                for (i, arg) in args.iter().enumerate() {
                    if !self.is_param(arena, arg.value) {
                        self.visit_expr(arena, arg.value);
                        continue;
                    }
                    match def {
                        Some(def) => {
                            let def_arena = self.callees.arena_for(&name);
                            match parameter(def_arena, def, i, arg) {
                                Some(param) => self.passed.push((name.clone(), def, param)),
                                None => self.only = false,
                            }
                        }
                        None => self.only &= copies,
                    }
                }
            }
            ExprKind::Lambda { body, .. } => {
                let outside = std::mem::replace(&mut self.inside, true);
                self.visit_expr(arena, body);
                self.inside = outside;
            }
            _ => walk_expr(self, arena, expr),
        }
    }
}

pub fn stored_field_names(
    modules: &[&nsl_ast::Module],
    interner: &nsl_lexer::Interner,
) -> HashSet<String> {
    let mut stores = FieldStores::default();
    for module in modules {
        nsl_ast::visitor::walk_module(&mut stores, module);
    }
    stores
        .fields
        .iter()
        .filter_map(|field| interner.resolve(field.0))
        .map(str::to_string)
        .collect()
}

#[derive(Default)]
struct FieldStores {
    fields: Vec<Symbol>,
    elements: Vec<Symbol>,
}

impl Visitor for FieldStores {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        if let StmtKind::Assign { target, .. } = *arena.stmt_kind(stmt) {
            match *arena.expr_kind(target) {
                ExprKind::MemberAccess { member, .. } => self.fields.push(member),
                ExprKind::Subscript { object, .. } => {
                    if let ExprKind::MemberAccess { member, .. } = *arena.expr_kind(object) {
                        self.elements.push(member);
                    }
                }
                _ => {}
            }
        }
        if let StmtKind::ServeBlock(ref serve) = *arena.stmt_kind(stmt) {
            for endpoint in arena.endpoints(serve.endpoints) {
                self.visit_block(arena, &endpoint.body);
            }
        }
        walk_stmt(self, arena, stmt);
    }
}

struct NameSet(HashSet<Symbol>);

impl Visitor for NameSet {
    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        if let ExprKind::Ident(name) = *arena.expr_kind(expr) {
            self.0.insert(name);
        }
        walk_expr(self, arena, expr);
    }
}

impl Visitor for Collect<'_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        let span = arena.stmt_span(stmt);
        match *arena.stmt_kind(stmt) {
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => return,
            StmtKind::Decorated { stmt: inner, .. }
                if matches!(arena.stmt_kind(inner), StmtKind::FnDef(_) | StmtKind::ModelDef(_)) =>
            {
                return;
            }
            StmtKind::VarDecl { pattern, value: Some(value), .. } => match *arena.pattern_kind(pattern) {
                PatternKind::Ident(name) => {
                    let place = matches!(
                        *arena.expr_kind(unparen(arena, value)),
                        ExprKind::Ident(_)
                            | ExprKind::Subscript { .. }
                            | ExprKind::MemberAccess { .. }
                    );
                    if !self.owns(arena, value) && (!place || self.facts.in_loop(span.start.0)) {
                        if matches!(arena.expr_kind(value), ExprKind::Subscript { .. }) {
                            self.facts.element_reads.push((name, value));
                        } else {
                            self.facts.borrows.insert(name);
                        }
                    }
                    self.declare(arena, name, stmt);
                    self.piped(arena, name, value);
                    self.facts.patterns.push((name, arena.pattern_id(pattern)));
                    self.facts.bound.entry(name).or_default().push(value);
                    self.facts.lets.push((name, value, span.start.0));
                }
                PatternKind::Tuple(items) | PatternKind::List(items) => {
                    self.declare_pattern(arena, pattern, stmt);
                    self.facts.destructures.push((items, value));
                    self.stored_parts(arena, value);
                }
                _ => {}
            },
            StmtKind::GradBlock(ref grad) => {
                if let Some(outputs) = grad.outputs {
                    self.declare_pattern(arena, outputs, stmt);
                }
            }
            StmtKind::Assign { target, op, value } => {
                if let ExprKind::Ident(name) = *arena.expr_kind(target) {
                    let borrowed = match *arena.expr_kind(unparen(arena, value)) {
                        ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => false,
                        ExprKind::Subscript { .. } => {
                            if self.facts.in_loop(span.start.0) {
                                self.facts.element_reads.push((name, value));
                            }
                            false
                        }
                        _ => !self.owns(arena, value),
                    };
                    if borrowed {
                        self.facts.borrows.insert(name);
                    }
                    self.piped(arena, name, value);
                    self.facts.declared.insert(name);
                    self.facts.renamed.insert(arena.expr_id(value));
                    self.facts.bound.entry(name).or_default().push(value);
                    self.facts
                        .reassigned
                        .entry(name)
                        .or_default()
                        .push((span.start.0, span.end.0));
                }
                self.facts.stored.push(value);
                if matches!(arena.expr_kind(target), ExprKind::Ident(_)) && op.binary().is_none() {
                    self.visit_expr(arena, value);
                    return;
                }
            }
            StmtKind::Return(Some(value)) => self.facts.returned.push(value),
            StmtKind::For { pattern, iterable: source, body }
            | StmtKind::WhileLet { pattern, expr: source, body } => {
                self.borrow_pattern(arena, pattern, stmt);
                self.facts.loops.push((span.start.0, span.end.0));
                let walked = matches!(arena.stmt_kind(stmt), StmtKind::For { .. });
                self.facts.binders.push(loop_borrows::Binder::of_loop(
                    arena, pattern, source, body, stmt, walked,
                ));
            }
            StmtKind::While { .. } => {
                self.facts.loops.push((span.start.0, span.end.0));
            }
            StmtKind::TrainBlock(_) | StmtKind::DistillBlock(_) => {
                self.facts.trains = true;
                self.facts.loops.push((span.start.0, span.end.0));
            }
            StmtKind::Match { subject, arms } => {
                for arm in arena.match_arms(arms) {
                    self.borrow_pattern(arena, arm.pattern, stmt);
                    let binder = loop_borrows::Binder::of_arm(arena, arm.pattern, subject);
                    self.facts.binders.push(binder);
                }
            }
            _ => {}
        }
        walk_stmt(self, arena, stmt);
    }

    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        let span = arena.expr_span(expr);
        match *arena.expr_kind(expr) {
            ExprKind::Ident(name) => {
                let last = self.facts.last_read.entry(name).or_insert(0);
                *last = (*last).max(span.start.0);
                self.facts.reads.entry(name).or_default().push(span.start.0);
            }
            ExprKind::Lambda { params, body } => {
                let mut names = NameSet(HashSet::new());
                names.visit_expr(arena, body);
                for param in arena.lambda_params(params) {
                    names.0.remove(&param.name);
                }
                self.facts.captured.extend(names.0);
                self.facts
                    .shadows
                    .extend(arena.lambda_params(params).iter().map(|param| param.name));
            }
            ExprKind::Call { callee, args } => {
                let args: Vec<ExprId> = arena.args(args).iter().map(|a| a.value).collect();
                if let ExprKind::MemberAccess { member, .. } = *arena.expr_kind(callee)
                    && is_store_method(&(self.resolve)(member))
                {
                    self.facts.appended.extend(args);
                } else {
                    self.facts.calls.push((callee, args));
                }
            }
            ExprKind::ListLiteral(items) => {
                self.elements(arena, arena.expr_id(expr), arena.exprs(items))
            }
            ExprKind::DictLiteral(pairs) => {
                let vals: Vec<ExprId> = arena.pair_exprs(pairs).iter().map(|&(_, v)| v).collect();
                self.elements(arena, arena.expr_id(expr), &vals);
            }
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match *arena.expr_kind(right) {
                    ExprKind::Call { callee, args } => (callee, arena.args(args)),
                    _ => (right, &[][..]),
                };
                let args = std::iter::once(left).chain(rest.iter().map(|a| a.value)).collect();
                self.facts.calls.push((callee, args));
            }
            _ => {}
        }
        walk_expr(self, arena, expr);
    }
}

struct Names(Vec<ExprId>);

impl Visitor for Names {
    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        if matches!(arena.expr_kind(expr), ExprKind::Ident(_)) {
            self.0.push(expr);
        }
        walk_expr(self, arena, expr);
    }
}

fn is_store_method(name: &str) -> bool {
    matches!(name, "append" | "push" | "insert")
}

#[derive(Default)]
struct Marks {
    /// Element expressions of the containers reached.
    elements: HashSet<NodeId>,
    /// Names that are elements of them.
    held: HashSet<Symbol>,
    /// Calls reached, by callee.
    calls: HashSet<NodeId>,
    /// The function values those calls go through, by name, where calls are
    /// taken to keep.
    called: HashSet<Symbol>,
    /// Elements that read a field the program stores into. No name holds the
    /// tensor for the container, and the store may be inside any call.
    fields: HashSet<NodeId>,
    seen: HashSet<Symbol>,
    /// The elements of the tuples reached.
    in_tuples: HashSet<NodeId>,
    /// Names an element was read out of. What they hold matters to a rebind
    /// and to a caller, but only the element read takes a reference.
    read: HashSet<Symbol>,
    /// The reads already followed to their source.
    followed: HashSet<NodeId>,
    /// The calls, reads and pipes [`Walk::value`] has walked, and by which
    /// walk. Several paths reach each one, so walking it again every time
    /// takes time exponential in how deep they nest.
    walked: HashSet<(NodeId, bool)>,
    /// Set on the [`Self::asides`] of another, which follow no read aside of
    /// their own.
    is_aside: bool,
    /// Where [`Walk::hold_read`] follows what was read, one for each walk.
    /// What they reach counts as read. All the reads share one, so that each
    /// name and call is walked once however many reads lead to it.
    asides: [Option<Box<Marks>>; 2],
}

impl Marks {
    /// Whether a container reached holds `name`, or something read out of it.
    fn holds(&self, name: &Symbol) -> bool {
        self.held.contains(name)
            || self.read.contains(name)
            || self.asides().any(|aside| aside.held.contains(name))
    }

    fn asides(&self) -> impl Iterator<Item = &Marks> {
        self.asides.iter().flatten().map(|aside| &**aside)
    }

    /// The names something was read out of.
    fn read_names(&self) -> impl Iterator<Item = &Symbol> {
        self.read.iter().chain(self.asides().flat_map(|aside| &aside.held))
    }

    fn called_names(&self) -> impl Iterator<Item = &Symbol> {
        self.called.iter().chain(self.asides().flat_map(|aside| &aside.called))
    }

    fn all_calls(&self) -> impl Iterator<Item = &NodeId> {
        self.calls.iter().chain(self.asides().flat_map(|aside| &aside.calls))
    }
}

/// What [`Walk::lambda_returns`] has found of the lambda bodies.
#[derive(Default)]
struct Lambdas {
    /// The names each result may be or hold, as far as found.
    returns: HashMap<NodeId, Rc<HashSet<Symbol>>>,
    /// The bodies whose names are all found.
    done: HashSet<NodeId>,
    /// The bodies analysed in this round, and whether any result grew.
    visited: HashSet<NodeId>,
    grew: bool,
    in_round: bool,
}

#[derive(Clone, Copy)]
struct Walk<'b, 'a> {
    refs: &'b StoredRefs,
    facts: &'b Facts<'a>,
    resolve: &'b dyn Fn(Symbol) -> String,
    values_keep: Option<&'b dyn Fn(&AstArena, ExprId) -> bool>,
    itself: Option<(Symbol, u16)>,
    is_model: Option<&'b dyn Fn(&AstArena, ExprId) -> bool>,
    nested: Option<&'b dyn Fn(&AstArena, ExprId) -> bool>,
    returns_from_values: Option<&'b dyn Fn(&AstArena, ExprId) -> bool>,
    lists_containers: &'b dyn Fn(&AstArena, ExprId) -> bool,
    lambdas: &'b RefCell<Lambdas>,
}

impl Walk<'_, '_> {
    fn sources(&self, name: Symbol) -> impl Iterator<Item = ExprId> + '_ {
        let arena = self.facts.arena;
        let whole = self.facts.bound.get(&name).into_iter().flatten().copied();
        let apart = self.facts.destructures.iter().filter_map(move |&(patterns, value)| {
            let pats = arena.patterns(patterns);
            let at = pats.iter().position(|&pattern| {
                let mut names = HashSet::new();
                pattern_names(arena, pattern, &mut names);
                names.contains(&name)
            })?;
            Some(match *arena.expr_kind(unparen(arena, value)) {
                ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items)
                    if arena.exprs(items).len() == pats.len() =>
                {
                    arena.exprs(items)[at]
                }
                _ => value,
            })
        });
        whole.chain(apart)
    }

    fn hold_read(&self, expr: ExprId, marks: &mut Marks) {
        self.hold(expr, marks);
        let Some(nested) = self.nested else {
            return;
        };
        let arena = self.facts.arena;
        let mut source = unparen(arena, expr);
        while let ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. } =
            *arena.expr_kind(source)
        {
            if !nested(arena, object) {
                return;
            }
            source = unparen(arena, object);
        }
        let sid = arena.expr_id(source);
        if sid == arena.expr_id(unparen(arena, expr)) || !marks.followed.insert(sid) {
            return;
        }
        if nested(arena, expr)
            || !matches!(arena.expr_kind(source), ExprKind::Ident(_))
            || marks.is_aside
        {
            self.hold(source, marks);
            return;
        }
        let walk = usize::from(self.returns_from_values.is_some());
        let mut aside = marks.asides[walk].take().unwrap_or_else(|| {
            Box::new(Marks {
                is_aside: true,
                ..Marks::default()
            })
        });
        aside.followed = std::mem::take(&mut marks.followed);
        self.hold(source, &mut aside);
        marks.followed = std::mem::take(&mut aside.followed);
        marks.asides[walk] = Some(aside);
    }

    fn hold_given(&self, arg: ExprId, marks: &mut Marks) {
        let arena = self.facts.arena;
        let aid = arena.expr_id(arg);
        let new = !marks.elements.contains(&aid);
        self.hold_read(arg, marks);
        if new && matches!(arena.expr_kind(unparen(arena, arg)), ExprKind::Ident(_)) {
            marks.elements.remove(&aid);
        }
    }

    fn copies(&self, callee: ExprId, args: &[ExprId], marks: &mut Marks) {
        let arena = self.facts.arena;
        let ExprKind::Ident(sym) = *arena.expr_kind(unparen(arena, callee)) else {
            return;
        };
        let name = (self.resolve)(sym);
        if self.facts.is_local(sym)
            || self.refs.callees.contains_key(&name)
            || self.refs.constructors.contains(&name)
        {
            return;
        }
        let lists = match name.as_str() {
            "reversed" | "sorted" | "enumerate" => args.get(..1),
            "filter" => args.get(1..),
            "zip" => Some(args),
            _ => None,
        };
        for &list in lists.into_iter().flatten() {
            self.hold(list, marks);
        }
    }

    fn hold(&self, expr: ExprId, marks: &mut Marks) {
        let arena = self.facts.arena;
        let eid = arena.expr_id(expr);
        marks.elements.insert(eid);
        match *arena.expr_kind(expr) {
            ExprKind::Paren(inner) => {
                self.hold(inner, marks);
                if marks.fields.contains(&arena.expr_id(inner)) {
                    marks.fields.insert(eid);
                }
            }
            ExprKind::MemberAccess { member, .. }
                if self.refs.field_reassigned(&(self.resolve)(member)) =>
            {
                marks.fields.insert(eid);
            }
            ExprKind::Ident(name) => {
                if marks.held.insert(name) {
                    for value in self.sources(name) {
                        self.hold(value, marks);
                    }
                }
            }
            _ => self.value(expr, marks),
        }
    }

    fn value(&self, expr: ExprId, marks: &mut Marks) {
        let arena = self.facts.arena;
        let eid = arena.expr_id(expr);
        if matches!(
            arena.expr_kind(expr),
            ExprKind::Call { .. }
                | ExprKind::Pipe { .. }
                | ExprKind::Subscript { .. }
                | ExprKind::MemberAccess { .. }
        ) && !marks.walked.insert((eid, self.returns_from_values.is_some()))
        {
            return;
        }
        match *arena.expr_kind(expr) {
            ExprKind::Ident(name) => {
                if !marks.seen.insert(name) {
                    return;
                }
                for value in self.sources(name) {
                    self.value(value, marks);
                }
            }
            ExprKind::ListLiteral(items) => {
                for &item in arena.exprs(items) {
                    self.hold(item, marks);
                }
            }
            ExprKind::DictLiteral(pairs) => {
                for &(_, value) in arena.pair_exprs(pairs) {
                    self.hold_read(value, marks);
                }
            }
            ExprKind::TupleLiteral(items) => {
                for &item in arena.exprs(items) {
                    let u = unparen(arena, item);
                    marks.in_tuples.extend([arena.expr_id(item), arena.expr_id(u)]);
                    self.value(item, marks);
                }
            }
            ExprKind::ListComp { element, .. } => self.hold(element, marks),
            ExprKind::Lambda { body, .. } => {
                self.value(body, marks);
                let mut names = Names(Vec::new());
                names.visit_expr(arena, body);
                for name in names.0 {
                    self.value(name, marks);
                }
            }
            ExprKind::Paren(inner) => self.value(inner, marks),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.value(then_expr, marks);
                self.value(else_expr, marks);
            }
            ExprKind::Call { callee, args } => {
                let args: Vec<ExprId> = arena.args(args).iter().map(|a| a.value).collect();
                self.call_result(expr, callee, args, marks);
            }
            ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. }
                if self.nested.is_some_and(|nested| nested(arena, expr)) =>
            {
                self.hold(object, marks);
                if self.values_keep.is_some() {
                    self.value(object, marks);
                }
            }
            ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. }
                if self.values_keep.is_some() =>
            {
                self.value(object, marks);
            }
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match *arena.expr_kind(right) {
                    ExprKind::Call { callee, args } => (callee, arena.args(args)),
                    _ => (right, &[][..]),
                };
                let args: Vec<ExprId> =
                    std::iter::once(left).chain(rest.iter().map(|a| a.value)).collect();
                self.call_result(expr, callee, args, marks);
            }
            _ => {}
        }
    }

    fn call_result(&self, call: ExprId, callee: ExprId, args: Vec<ExprId>, marks: &mut Marks) {
        let arena = self.facts.arena;
        marks.calls.insert(arena.expr_id(callee));
        if self.values_keep.is_some()
            && let ExprKind::Ident(name) = *arena.expr_kind(callee)
            && self.facts.is_local(name)
        {
            marks.called.insert(name);
        }
        self.copies(callee, &args, marks);
        if let Some(is_model) = self.returns_from_values
            && self.nested.is_some_and(|nested| nested(arena, call))
            && self.calls_a_value(callee, &self.callee_keys(callee), is_model)
        {
            self.handed_back(call, callee, &args, is_model, marks);
        }
        self.arguments(callee, args.into_iter(), marks);
    }

    fn handed_back(
        &self,
        call: ExprId,
        callee: ExprId,
        args: &[ExprId],
        is_model: &dyn Fn(&AstArena, ExprId) -> bool,
        marks: &mut Marks,
    ) {
        let arena = self.facts.arena;
        if is_model(arena, callee) {
            let suffix = method_key("", "forward");
            for (i, &arg) in args.iter().enumerate() {
                let mut forwards =
                    self.refs.callees.iter().filter(|(key, _)| key.ends_with(&suffix));
                if forwards.any(|(_, c)| c.passes.get(i + c.offset) == Some(&true)) {
                    self.hold_given(arg, marks);
                }
            }
            return;
        }
        if let ExprKind::Ident(sym) = *arena.expr_kind(unparen(arena, callee))
            && !self.facts.is_local(sym)
        {
            if (self.resolve)(sym) != "map" {
                args.iter().for_each(|&arg| self.hold_given(arg, marks));
            } else if let &[function, list] = args
                && (self.lists_containers)(arena, call)
                && self.returned_by(function, 1, marks).is_some_and(|back| back[0])
            {
                self.hold_given(list, marks);
            }
            return;
        }
        if let Some(back) = self.returned_by(callee, args.len(), marks) {
            for (&arg, _) in args.iter().zip(back).filter(|(_, back)| *back) {
                self.hold_given(arg, marks);
            }
        }
    }

    fn returned_by(&self, function: ExprId, count: usize, marks: &mut Marks) -> Option<Vec<bool>> {
        let arena = self.facts.arena;
        let function = unparen(arena, function);
        let sources: Vec<ExprId> = match *arena.expr_kind(function) {
            ExprKind::Ident(sym) if self.facts.is_local(sym) => self.sources(sym).collect(),
            _ => vec![function],
        };
        if sources.is_empty() {
            return None;
        }
        let mut back = vec![false; count];
        for source in sources {
            match *arena.expr_kind(unparen(arena, source)) {
                ExprKind::Ident(sym) if !self.facts.is_local(sym) => {
                    let callee = self.refs.callees.get(&(self.resolve)(sym))?;
                    for (i, back) in back.iter_mut().enumerate() {
                        *back |= callee.passes.get(i + callee.offset) == Some(&true);
                    }
                }
                ExprKind::Lambda { params, body } => {
                    let params = arena.lambda_params(params);
                    let names = self.lambda_returns(body);
                    for (i, back) in back.iter_mut().enumerate() {
                        *back |= params.get(i).is_some_and(|p| names.contains(&p.name));
                    }
                    for &name in names.iter() {
                        let container = self
                            .sources(name)
                            .any(|value| self.nested.is_some_and(|nested| nested(arena, value)));
                        if container
                            && !params.iter().any(|p| p.name == name)
                            && marks.held.insert(name)
                        {
                            for value in self.sources(name) {
                                self.hold(value, marks);
                            }
                        }
                    }
                }
                _ => return None,
            }
        }
        Some(back)
    }

    fn lambda_returns(&self, body: ExprId) -> Rc<HashSet<Symbol>> {
        let bid = self.facts.arena.expr_id(body);
        if self.lambdas.borrow().in_round {
            return self.lambda_round(body);
        }
        if !self.lambdas.borrow().done.contains(&bid) {
            loop {
                self.lambdas.borrow_mut().in_round = true;
                self.lambda_round(body);
                let lambdas = &mut *self.lambdas.borrow_mut();
                lambdas.in_round = false;
                let visited = std::mem::take(&mut lambdas.visited);
                if !std::mem::take(&mut lambdas.grew) {
                    lambdas.done.extend(visited);
                    break;
                }
            }
        }
        self.lambdas.borrow().returns[&bid].clone()
    }

    fn lambda_round(&self, body: ExprId) -> Rc<HashSet<Symbol>> {
        let bid = self.facts.arena.expr_id(body);
        {
            let lambdas = &mut *self.lambdas.borrow_mut();
            if lambdas.done.contains(&bid) || !lambdas.visited.insert(bid) {
                return lambdas.returns.entry(bid).or_default().clone();
            }
        }
        let mut inside = Marks::default();
        self.value(body, &mut inside);
        let lambdas = &mut *self.lambdas.borrow_mut();
        let known = lambdas.returns.entry(bid).or_default();
        for &name in inside.seen.iter().chain(&inside.held).chain(inside.read_names()) {
            if !known.contains(&name) {
                Rc::make_mut(known).insert(name);
                lambdas.grew = true;
            }
        }
        known.clone()
    }

    fn callee_keys(&self, callee: ExprId) -> Vec<String> {
        let arena = self.facts.arena;
        match *arena.expr_kind(callee) {
            ExprKind::Ident(sym) => vec![(self.resolve)(sym)],
            ExprKind::MemberAccess { member, .. } => {
                let method = (self.resolve)(member);
                if is_store_method(&method) {
                    return Vec::new();
                }
                let suffix = method_key("", &method);
                let mut keys: Vec<String> = self
                    .refs
                    .callees
                    .keys()
                    .filter(|k| k.ends_with(&suffix))
                    .cloned()
                    .collect();
                if keys.is_empty() {
                    keys.push(method);
                }
                keys
            }
            _ => Vec::new(),
        }
    }

    fn arguments(
        &self,
        callee: ExprId,
        args: impl Iterator<Item = ExprId>,
        marks: &mut Marks,
    ) {
        if let Some((name, mask)) = self.itself
            && matches!(*self.facts.arena.expr_kind(callee), ExprKind::Ident(called) if called == name)
        {
            for (i, arg) in args.enumerate() {
                if mask & mask_bit(i) != 0 {
                    self.hold_read(arg, marks);
                }
            }
            return;
        }
        let keys = self.callee_keys(callee);
        let unseen = self
            .values_keep
            .is_some_and(|is_model| self.calls_a_value(callee, &keys, is_model));
        for (i, arg) in args.enumerate() {
            if unseen || keys.iter().any(|key| self.refs.keeps(key, i)) {
                self.hold_read(arg, marks);
            }
        }
    }

    fn calls_a_value(
        &self,
        callee: ExprId,
        keys: &[String],
        is_model: &dyn Fn(&AstArena, ExprId) -> bool,
    ) -> bool {
        let arena = self.facts.arena;
        let known = |key: &String| {
            self.refs.callees.contains_key(key) || self.refs.constructors.contains(key)
        };
        match *arena.expr_kind(callee) {
            ExprKind::Ident(sym) => {
                let name = (self.resolve)(sym);
                self.facts.is_local(sym)
                    || (!keys.iter().any(known)
                        && (name == "map" || !builtin_returns_owned_ref(&name)))
            }
            ExprKind::MemberAccess { object, .. } => !is_model(arena, object),
            _ => true,
        }
    }

    fn kept(&self) -> Marks {
        self.kept_of(self.facts.stored.iter().copied())
    }

    fn in_leaving_tuples(&self, returns: bool) -> HashSet<NodeId> {
        let arena = self.facts.arena;
        let elsewhere = self
            .facts
            .stored
            .iter()
            .copied()
            .filter(|&v| !self.facts.renamed.contains(&arena.expr_id(v)));
        let mut marks = self.kept_of(elsewhere);
        for &expr in self.facts.returned.iter().filter(|_| returns) {
            self.value(expr, &mut marks);
        }
        for &expr in &self.facts.fields {
            self.hold(expr, &mut marks);
        }
        marks.in_tuples
    }

    fn kept_of(&self, stored: impl IntoIterator<Item = ExprId>) -> Marks {
        let mut kept = Marks::default();
        for expr in stored {
            self.value(expr, &mut kept);
        }
        for &expr in &self.facts.appended {
            self.hold(expr, &mut kept);
        }
        for &(callee, ref args) in &self.facts.calls {
            for key in self.callee_keys(callee) {
                let Some(info) = self.refs.callees.get(&key) else {
                    continue;
                };
                for (i, &arg) in args.iter().enumerate() {
                    if info.stored.get(i + info.offset).copied().unwrap_or(false) {
                        self.value(arg, &mut kept);
                    }
                }
            }
        }
        kept
    }

    fn fields_in_named_containers(&self) -> HashSet<NodeId> {
        let mut inside = Marks::default();
        for &(name, value, _) in &self.facts.lets {
            if self.facts.last_read.contains_key(&name) {
                self.value(value, &mut inside);
            }
        }
        inside.fields
    }

    fn rebound(&self, kept: &mut Marks) {
        if self.facts.reassigned.is_empty() {
            return;
        }
        let walk = Walk { returns_from_values: self.is_model, ..*self };
        for &(name, value, bound_at) in &self.facts.lets {
            let Some(&read) = self.facts.last_read.get(&name) else {
                continue;
            };
            let mut inside = Marks::default();
            walk.value(value, &mut inside);
            let held = inside
                .held
                .iter()
                .chain(inside.called_names())
                .chain(inside.read_names());
            let stale = held.into_iter().any(|held| {
                let assignments = self.facts.reassigned.get(held).into_iter().flatten();
                assignments.into_iter().any(|&(start, end)| {
                    (start >= bound_at && end <= read)
                        || self.facts.loops.iter().any(|&(from, to)| {
                            let inside_loop = |at: u32| from <= at && at < to;
                            inside_loop(start) && inside_loop(read) && !inside_loop(bound_at)
                        })
                })
            });
            if stale {
                walk.value(value, kept);
            }
        }
    }
}
