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

use nsl_ast::decl::{FnDef, ModelDef, ModelMember};
use nsl_ast::expr::{Arg, Expr, ExprKind, SubscriptKind};
use nsl_ast::pattern::{Pattern, PatternKind};
use nsl_ast::stmt::{Block, Stmt, StmtKind};
use nsl_ast::types::TypeExpr;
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
    pub untaken: &'a dyn Fn(&[Pattern], &Expr) -> Vec<Symbol>,
    /// Whether an element read takes a reference, as `t[0]` of a tuple does.
    pub reads_tuple_tensor: &'a dyn Fn(&Expr) -> bool,
    /// Whether a value of this module has a tensor type, by which `return`
    /// takes a reference.
    pub is_tensor: &'a dyn Fn(&Expr) -> bool,
    /// Whether a value of this module can hold no tensor: a number, a str,
    /// or a container of such.
    pub holds_no_tensor: &'a dyn Fn(&Expr) -> bool,
    /// Whether a value of this module is known to be a list, dict, tuple or
    /// struct: what is read out of one is not a copy of it.
    pub is_container: &'a dyn Fn(&Expr) -> bool,
    /// Whether a value of this module is known to be a list of containers.
    pub lists_containers: &'a dyn Fn(&Expr) -> bool,
    /// Whether a function declared to return this returns a tensor.
    pub declares_tensor: &'a dyn Fn(Option<&TypeExpr>) -> bool,
    /// Whether `object` in `object.method(..)` is a model, so that the call
    /// runs a method. A struct or dict may hold a function under that name.
    pub is_model: &'a dyn Fn(&Expr) -> bool,
    /// Whether a `for` over this value binds what the value holds: not the
    /// rows of a tensor, the keys of a dict or the numbers of a range.
    pub lends_elements: &'a dyn Fn(&Expr) -> bool,
    /// Whether a loop body may leave the value of one of the loop's names
    /// somewhere, given which names are locals there.
    pub keeps: &'a dyn Fn(&dyn Fn(Symbol) -> bool, Symbol, &Block) -> bool,
}

/// What [`StoredRefs::analyze`] reads.
pub struct Program<'a> {
    /// The function and method bodies of the module being compiled, by the
    /// name a call reaches them by (`Model::method` for a method).
    pub local: HashMap<String, &'a FnDef>,
    /// The same for imported modules.
    pub imported: HashMap<String, &'a FnDef>,
    /// The top-level statements of the module being compiled.
    pub stmts: &'a [Stmt],
    /// The models that module declares.
    pub models: Vec<&'a ModelDef>,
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

    pub fn analyze(program: Program<'_>, resolve: &dyn Fn(Symbol) -> String) -> Self {
        let Program {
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
            facts: Facts::of(stmts, &[], resolve),
            lent: HashSet::new(),
        }];
        for (is_local, defs) in [(false, &imported), (true, &local)] {
            for (key, def) in defs {
                let params = def.params.iter().map(|p| resolve(p.name)).collect();
                refs.callees.insert(key.clone(), Callee::new(params));
                let params: Vec<Symbol> = def.params.iter().map(|p| p.name).collect();
                let facts = Facts::of(&def.body.stmts, &params, resolve);
                let lent = if is_local {
                    let names = with_aliases(params.iter().copied().collect(), &facts);
                    Reads::in_body(&def.body.stmts, &names, types.is_tensor).found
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
        stmts.iter().for_each(|stmt| stores.visit_stmt(stmt));
        for def in local.values().chain(imported.values()) {
            stores.visit_block(&def.body);
        }
        refs.reassigned_fields.extend(stores.fields.iter().map(|&field| resolve(field)));
        refs.reassigned_fields.extend(stored_elsewhere.iter().cloned());
        refs.element_stored_fields.extend(stores.elements.iter().map(|&field| resolve(field)));
        let calls = Callees {
            local: &local,
            imported: &imported,
            bound: HashSet::new(),
            resolve,
            is_model: types.is_model,
        };
        refs.only_read = only_read(stmts, calls, &refs.constructors);
        let unannounced = unannounced(stmts, resolve, types.is_tensor);
        for body in &bodies {
            refs.trains |= body.facts.trains;
        }
        for body in &bodies {
            let Some(key) = &body.key else { continue };
            let Some(def) = local.get(key).or_else(|| imported.get(key)) else {
                continue;
            };
            let facts = &body.facts;
            let declared_tensor = (types.declares_tensor)(def.return_type.as_ref());
            let mut every = true;
            for returned in &facts.returned {
                let value = unparen(returned);
                let lent_param = matches!(value.kind,
                    ExprKind::Ident(name) if declared_tensor && facts.still_lent(name));
                // The types of an imported body are not known here.
                if body.local && lent_param {
                    refs.returned_params.insert(returned.id);
                }
                every &= lent_param
                    || (body.local && (types.is_tensor)(value))
                    || matches!(value.kind, ExprKind::BinaryOp { .. } | ExprKind::UnaryOp { .. });
            }
            if every {
                refs.hands_references.insert(key.clone());
            }
        }
        // A model's constructor stores the values of its field initializers.
        for model in &models {
            let params: Vec<String> = model.params.iter().map(|p| resolve(p.name)).collect();
            let mut callee = Callee::new(params.clone());
            let mut facts = Facts::default();
            for member in &model.members {
                match member {
                    ModelMember::LayerDecl { init: Some(init), .. } => {
                        facts.fields.push(init.clone());
                    }
                    // A field with no initializer takes the parameter of its name.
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
                params: model.params.iter().map(|p| p.name).collect(),
                facts,
                lent: HashSet::new(),
            });
        }

        // Only where the types say so: an imported module has none, and a
        // parameter without one is a tensor.
        let nested =
            |value: &Expr| (types.is_container)(value) && !(types.holds_no_tensor)(value);
        // What a body keeps depends on what the functions it calls keep.
        loop {
            let mut changed = false;
            let mut outlives = HashSet::new();
            let mut found = Vec::new();
            // What a function was lent and stores: a parameter with no type
            // is only known to be a tensor where it is stored, and the store
            // takes the reference there that a typed one's would.
            let mut handed = HashSet::new();
            for body in &bodies {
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
                for expr in &body.facts.returned {
                    walk.value(expr, &mut returned);
                }
                for expr in &body.facts.fields {
                    walk.hold(expr, &mut returned);
                }
                let mut kept = walk.kept();
                // What is stored, before the names rebinding adds: a name
                // only read after a rebind is not one the body gives away.
                let stored: HashSet<Symbol> =
                    kept.held.iter().chain(&kept.seen).copied().collect();
                walk.rebound(&mut kept);
                if body.local {
                    let stored_values = body.facts.stored.iter().map(|expr| expr.id);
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
            // What a nested function or a lambda stores takes its reference
            // there, as in any body. What it returns is for the call through
            // the value to hold, by its mask; only what a lambda captured and
            // returns has no caller that could.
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
                // What a function hands back through a call of itself counts
                // too, so its own mask is read until it stops growing.
                let mut mask = 0;
                let returned = loop {
                    walk.itself = body.name.map(|name| (name, mask));
                    let mut returned = Marks::default();
                    for expr in &body.facts.returned {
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
                // What a lambda returns has no type its caller could release
                // a tuple by, so a reference in one would never be given up.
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
                    for expr in &facts.returned {
                        walk.value(expr, &mut marks);
                    }
                    // A model's field initializers are stored in the model.
                    for expr in &facts.fields {
                        walk.hold(expr, &mut marks);
                    }
                    walk.rebound(&mut marks);
                    escaping_calls.extend(marks.all_calls().copied());
                    escaping.extend(marks.elements);
                }
                // What a lambda was lent and hands on to a function value
                // that may hand it straight back.
                for body in &unannounced {
                    for (_, args) in &body.facts.calls {
                        let lent = args.iter().filter(|arg| body.lent.contains(&arg.id));
                        borrowed.extend(lent.filter(|arg| escaping.contains(&arg.id)).map(|arg| arg.id));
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
const COPYING_BUILTINS: [&str; 5] = ["print", "len", "stack", "tensor_cat", "save_safetensors"];

impl StoredRefs {
    /// The names taken apart that something may hold without a reference of
    /// its own: a list or dict literal, or a constructor, that no rule gives
    /// one. Releasing such a name early would leave that holder, and whatever
    /// reads through it, pointing at freed memory.
    fn exposed(&self, facts: &Facts, resolve: &dyn Fn(Symbol) -> String) -> HashSet<Symbol> {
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
            lists_containers: &|_| false,
            lambdas: &RefCell::default(),
        };
        // Literals handed straight to a builtin that is done with them.
        let mut consumed = HashSet::new();
        for (callee, args) in &facts.calls {
            let local_callee = match callee.kind {
                ExprKind::Ident(sym) => {
                    let name = resolve(sym);
                    if !facts.is_local(sym)
                        && !self.callees.contains_key(&name)
                        && COPYING_BUILTINS.contains(&name.as_str())
                    {
                        consumed.extend(args.iter().map(|arg| unparen(arg).id));
                    }
                    facts.is_local(sym)
                }
                _ => false,
            };
            let keys = walk.callee_keys(callee);
            for (i, arg) in args.iter().enumerate() {
                if let ExprKind::Ident(name) = unparen(arg).kind
                    && facts.taken_apart.contains(&name)
                    && !self.outlives.contains(&arg.id)
                    // A closure may build a container out of its argument.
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
        facts: &Facts,
        exposed: &HashSet<Symbol>,
        resolve: &dyn Fn(Symbol) -> String,
        handle_returns: &HashSet<String>,
        types: &Types<'_>,
    ) {
        let mut borrows = facts.borrows.clone();
        borrows.extend(&facts.captured);
        borrows.extend(exposed);
        // A pipe's result has a reference only where its callee is sure to
        // hand one over, as codegen decides it: a builtin that allocates, or a
        // function in `handle_returns`. Not a nested function or a model's
        // tensor field.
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
        for (patterns, value) in &facts.destructures {
            borrows.extend((types.untaken)(patterns, value));
        }
        for (name, value) in &facts.element_reads {
            if !(types.reads_tuple_tensor)(value) {
                borrows.insert(*name);
            }
        }
        for (name, pattern) in &facts.patterns {
            if !borrows.contains(name) {
                self.releases.insert(*pattern);
            }
        }
        for returned in &facts.returned {
            self.borrowed_at_return.insert(returned.id, borrows.clone());
        }
    }
}

/// Every name `pattern` binds.
pub(crate) fn pattern_names(pattern: &Pattern, names: &mut HashSet<Symbol>) {
    match &pattern.kind {
        PatternKind::Ident(name) | PatternKind::Rest(Some(name)) => {
            names.insert(*name);
        }
        PatternKind::Tuple(items)
        | PatternKind::List(items)
        | PatternKind::Or(items)
        | PatternKind::Constructor { args: items, .. } => {
            items.iter().for_each(|item| pattern_names(item, names));
        }
        PatternKind::Wildcard | PatternKind::Literal(_) | PatternKind::Rest(None) => {}
    }
}

struct Body {
    key: Option<String>,
    /// Written in the module being compiled, so its node ids are the ones
    /// codegen asks about.
    local: bool,
    params: Vec<Symbol>,
    facts: Facts,
    /// Expressions that read a parameter, by its name or another. Only of a
    /// function of this module.
    lent: HashSet<NodeId>,
}

/// The places in one body where a value goes somewhere.
#[derive(Default)]
struct Facts {
    returned: Vec<Expr>,
    /// Assigned to a name, field or element that already exists.
    stored: Vec<Expr>,
    /// Those of `stored` assigned to a name.
    renamed: HashSet<NodeId>,
    /// A `train` or `distill` block is among the statements.
    trains: bool,
    /// Passed to `append`, `push` or `insert`.
    appended: Vec<Expr>,
    /// A model's field initializers.
    fields: Vec<Expr>,
    /// Every call: what is called, and its arguments.
    calls: Vec<(Expr, Vec<Expr>)>,
    /// What each name is bound to.
    bound: HashMap<Symbol, Vec<Expr>>,
    /// Each `let name = value`, and where it starts.
    lets: Vec<(Symbol, Expr, u32)>,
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
    destructures: Vec<(Vec<Pattern>, Expr)>,
    /// Names bound in a loop to an element read, which borrows unless the
    /// container is a tuple.
    element_reads: Vec<(Symbol, Expr)>,
    /// The names a destructuring `let` or a `grad` block binds.
    taken_apart: HashSet<Symbol>,
    /// Each element of a list or dict literal that is a name: the literal,
    /// the element and the name.
    elements: Vec<(NodeId, NodeId, Symbol)>,
}

impl Facts {
    fn of(stmts: &[Stmt], params: &[Symbol], resolve: &dyn Fn(Symbol) -> String) -> Self {
        let mut collect = Collect {
            facts: Facts {
                params: params.iter().copied().collect(),
                ..Facts::default()
            },
            resolve,
        };
        for stmt in stmts {
            collect.visit_stmt(stmt);
        }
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
        // Bounded: two names can be bound to each other in separate blocks.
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
            let ExprKind::Ident(other) = unparen(value).kind else {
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

struct Collect<'r> {
    facts: Facts,
    resolve: &'r dyn Fn(Symbol) -> String,
}

impl Collect<'_> {
    fn declare(&mut self, name: Symbol, stmt: &Stmt) {
        self.facts.declared_at.entry(name).or_default().push(stmt.span.start.0);
        if !self.facts.declared.insert(name) {
            self.facts
                .reassigned
                .entry(name)
                .or_default()
                .push((stmt.span.start.0, stmt.span.end.0));
        }
    }

    /// The names a destructuring `let` or a `grad` block binds.
    fn declare_pattern(&mut self, pattern: &Pattern, stmt: &Stmt) {
        match &pattern.kind {
            PatternKind::Ident(name) => {
                self.declare(*name, stmt);
                self.facts.patterns.push((*name, pattern.id));
                self.facts.taken_apart.insert(*name);
            }
            PatternKind::Rest(Some(name)) => {
                self.declare(*name, stmt);
                self.facts.taken_apart.insert(*name);
            }
            PatternKind::Tuple(items) | PatternKind::List(items) => {
                items.iter().for_each(|item| self.declare_pattern(item, stmt));
            }
            _ => {}
        }
    }

    /// Which of a destructured name's tensors end up in a container is not
    /// followed from the name back to what was built for it, so a struct or
    /// container built in the value keeps references of its own.
    fn stored_parts(&mut self, value: &Expr) {
        match &unparen(value).kind {
            ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items) => {
                items.iter().for_each(|item| self.stored_parts(item));
            }
            ExprKind::Call { .. } | ExprKind::DictLiteral(_) | ExprKind::ListComp { .. } => {
                self.facts.stored.push(value.clone());
            }
            _ => {}
        }
    }

    /// The names of a `for`, `while let` or `match` pattern borrow. That
    /// matters where a loop can bring the borrow back to an earlier statement.
    fn borrow_pattern(&mut self, pattern: &Pattern, stmt: &Stmt) {
        pattern_names(pattern, &mut self.facts.shadows);
        if self.facts.in_loop(stmt.span.start.0) {
            pattern_names(pattern, &mut self.facts.borrows);
        }
    }

    fn elements<'e>(&mut self, literal: NodeId, items: impl Iterator<Item = &'e Expr>) {
        for item in items {
            if let ExprKind::Ident(name) = unparen(item).kind {
                self.facts.elements.push((literal, item.id, name));
            }
        }
    }

    fn piped(&mut self, name: Symbol, value: &Expr) {
        let mut functions = Vec::new();
        piped_into(value, &mut functions);
        self.facts.piped.extend(functions.into_iter().map(|function| (name, function)));
    }

    /// Whether a name bound to `value` has a reference of its own to the
    /// tensor it gets.
    fn owns(&self, value: &Expr) -> bool {
        match &value.kind {
            ExprKind::Paren(inner) => self.owns(inner),
            ExprKind::IntLiteral(_)
            | ExprKind::FloatLiteral(_)
            | ExprKind::BoolLiteral(_)
            | ExprKind::NoneLiteral
            | ExprKind::BinaryOp { .. }
            | ExprKind::UnaryOp { .. } => true,
            ExprKind::Call { callee, .. } => match &callee.kind {
                // A closure can return a tensor it captured.
                ExprKind::Ident(function) => !self.facts.is_local(*function),
                // An element read hands out what the container holds, and
                // `.to()` may hand back the tensor it was called on.
                ExprKind::MemberAccess { member, .. } => !matches!(
                    (self.resolve)(*member).as_str(),
                    "get" | "pop" | "first" | "last" | "remove" | "to"
                ),
                _ => false,
            },
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.owns(then_expr) && self.owns(else_expr)
            }
            // `x |> f` calls `f`, and as for `f(x)` a closure can hand back
            // a tensor it did not make. Which other callees do is asked once
            // every function is known; see `Facts::piped`.
            ExprKind::Pipe { right, .. } => {
                pipe_callee(right).is_some_and(|function| !self.facts.is_local(function))
            }
            _ => false,
        }
    }
}

/// The name `x |> right` calls.
fn pipe_callee(right: &Expr) -> Option<Symbol> {
    let callee = match &right.kind {
        ExprKind::Call { callee, .. } => callee,
        _ => right,
    };
    match callee.kind {
        ExprKind::Ident(function) => Some(function),
        _ => None,
    }
}

/// The names of the functions `value` may be a pipe into.
fn piped_into(value: &Expr, functions: &mut Vec<Symbol>) {
    match &value.kind {
        ExprKind::Paren(inner) => piped_into(inner, functions),
        ExprKind::IfExpr { then_expr, else_expr, .. } => {
            piped_into(then_expr, functions);
            piped_into(else_expr, functions);
        }
        ExprKind::Pipe { right, .. } => functions.extend(pipe_callee(right)),
        _ => {}
    }
}

/// The elements of the containers that lend them to nothing that lasts: a
/// list literal that a `for` or comprehension (also through `zip`,
/// `enumerate` or `reversed`), a `print` or a `len` goes over where it is
/// written; a container or constructor given to a function which only takes
/// elements out of it; and one bound to a name that is never read or only
/// read. Only elements read straight from a field, which the statement holds
/// for as long as it runs, or from a name.
fn only_read<'a>(
    stmts: &[Stmt],
    callees: Callees<'a>,
    constructors: &'a HashSet<String>,
) -> HashSet<NodeId> {
    let local = callees.local;
    let mut names = BoundAndRead::default();
    stmts.iter().for_each(|stmt| names.visit_stmt(stmt));
    local.values().for_each(|def| names.function(def));
    let mut literals = ReadLiterals {
        callees,
        read: names.read,
        constructors,
        elements: HashSet::new(),
        rebound: HashSet::new(),
    };
    // A top-level function sees none of the top level's names.
    let top = stmts.iter().filter(|stmt| !declares(stmt)).collect::<Vec<_>>();
    let bodies = local
        .values()
        .map(|def| (Some(*def), def.body.stmts.iter().collect::<Vec<_>>()));
    for (def, body) in std::iter::once((None, top)).chain(bodies) {
        // A name means a variable only in the body that binds it.
        let mut own = BoundAndRead::default();
        match def {
            Some(def) => own.function(def),
            None => body.iter().for_each(|stmt| own.visit_stmt(stmt)),
        }
        literals.callees.bound = own.bound;
        let mut containers = NameContainers::default();
        body.iter().for_each(|stmt| containers.visit_stmt(stmt));
        let again = containers.bindings.iter().filter(|(_, n)| **n > 1);
        literals.rebound = again.map(|(name, _)| *name).collect();
        body.iter().for_each(|stmt| literals.visit_stmt(stmt));
        for (name, value) in &containers.found {
            if literals.callees.only_reads_let(*name, value.id, &body) {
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
    fn function(&mut self, def: &FnDef) {
        self.bound.extend(def.params.iter().map(|param| param.name));
        self.visit_block(&def.body);
    }
}

impl Visitor for BoundAndRead {
    fn visit_block(&mut self, block: &Block) {
        self.depth += 1;
        walk_block(self, block);
        self.depth -= 1;
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        if let StmtKind::FnDef(def) = &stmt.kind {
            self.bound.extend(def.params.iter().map(|param| param.name));
            // A call of a nested function's name means that one.
            if self.depth > 0 {
                self.bound.insert(def.name);
            }
        }
        walk_stmt(self, stmt);
    }

    fn visit_pattern(&mut self, pattern: &Pattern) {
        if let PatternKind::Ident(name) = pattern.kind {
            self.bound.insert(name);
        }
        walk_pattern(self, pattern);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Ident(name) => {
                self.read.insert(*name);
            }
            ExprKind::Lambda { params, .. } => {
                self.bound.extend(params.iter().map(|param| param.name));
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// The functions a call by name runs.
struct Callees<'a> {
    local: &'a HashMap<String, &'a FnDef>,
    imported: &'a HashMap<String, &'a FnDef>,
    /// The names that are variables or nested functions in the body being
    /// walked, which a call there may mean instead of the function of that
    /// name.
    bound: HashSet<Symbol>,
    resolve: &'a dyn Fn(Symbol) -> String,
    is_model: &'a dyn Fn(&Expr) -> bool,
}

impl<'a> Callees<'a> {
    fn get(&self, callee: &Expr) -> Option<(String, Option<&'a FnDef>)> {
        let ExprKind::Ident(callee) = callee.kind else {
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

    /// What `object.method(..)` may run when `object` is a model: every
    /// model's method of that name, each with how many of its parameters come
    /// before the first argument. Not for `append` and its like, which are the
    /// list's own and keep what they are given.
    fn methods(&self, callee: &Expr) -> Option<Vec<(String, &'a FnDef, usize)>> {
        let ExprKind::MemberAccess { object, member } = &callee.kind else {
            return None;
        };
        let method = (self.resolve)(*member);
        if is_store_method(&method) || !(self.is_model)(object) {
            return None;
        }
        let suffix = method_key("", &method);
        let found: Vec<_> = self
            .local
            .iter()
            .chain(self.imported)
            .filter(|(key, _)| key.ends_with(&suffix))
            .map(|(key, def)| {
                let receiver = def.params.first().map(|p| (self.resolve)(p.name));
                (key.clone(), *def, usize::from(receiver.is_some_and(|p| p == "self")))
            })
            .collect();
        (!found.is_empty()).then_some(found)
    }

    /// Whether all the function `name` does with the list it is given as
    /// `param` is to index it, go over it, or hand it to a builtin that
    /// copies or to a function that does no more. `seen` breaks recursion.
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
        // Its own parameters and names are not the functions of those names.
        let mut names = BoundAndRead::default();
        names.function(def);
        let inside = Callees { bound: names.bound, ..*self };
        let mut uses = ElementUses {
            name: param,
            callees: &inside,
            inside: false,
            only: true,
            passed: Vec::new(),
            declared: None,
        };
        uses.visit_block(&def.body);
        uses.only
            && uses
                .passed
                .iter()
                .all(|(name, def, param)| self.takes_elements_only(name, def, *param, seen))
    }

    /// Whether all `body` does with the container that `let name = value`
    /// binds in it is to read what it holds.
    fn only_reads_let(&self, name: Symbol, value: NodeId, body: &[&Stmt]) -> bool {
        let mut uses = ElementUses {
            name,
            callees: self,
            inside: false,
            only: true,
            passed: Vec::new(),
            declared: Some(value),
        };
        body.iter().for_each(|stmt| uses.visit_stmt(stmt));
        let mut seen = HashSet::new();
        uses.only
            && uses
                .passed
                .iter()
                .all(|(name, def, param)| self.takes_elements_only(name, def, *param, &mut seen))
    }
}

/// The bit of parameter `i` in a function value's mask. The bit of the
/// fifteenth parameter stands for every later one too.
pub(crate) fn mask_bit(i: usize) -> u16 {
    1 << i.min(14)
}

/// The mask bit of a lambda whose result holds something it captured: a
/// caller that keeps the result keeps the closure, which holds it.
pub(crate) const CAPTURES_HELD: u16 = 1 << 15;

/// A lambda, or a function declared inside another body: it is only ever
/// called through its value, so no caller knows what it keeps.
struct Unannounced {
    /// The lambda expression or the `fn` statement.
    id: NodeId,
    /// The name a nested function calls itself by.
    name: Option<Symbol>,
    params: Vec<Symbol>,
    facts: Facts,
    /// Expressions that read a parameter or a capture.
    lent: HashSet<NodeId>,
    /// Those of `lent` that read a capture.
    captured: HashSet<NodeId>,
    /// Those of `lent` assigned to a name, a field or an element.
    assigned: HashSet<NodeId>,
    /// Those of `lent` that are an `if` of unknown type: which value it
    /// gives is only known where it is stored.
    choices: HashSet<NodeId>,
}

/// The names `expr` may give the value of.
fn each_read(expr: &Expr, read: &mut dyn FnMut(Symbol)) {
    match &unparen(expr).kind {
        ExprKind::Ident(name) => read(*name),
        ExprKind::IfExpr { then_expr, else_expr, .. } => {
            each_read(then_expr, read);
            each_read(else_expr, read);
        }
        // The block of an `if` gives its last expression.
        ExprKind::BlockExpr(block) => {
            if let Some(StmtKind::Expr(last)) = block.stmts.last().map(|stmt| &stmt.kind) {
                each_read(last, read);
            }
        }
        _ => {}
    }
}

/// Whether `expr` may give the value of one of `names`.
fn reads(names: &HashSet<Symbol>, expr: &Expr) -> bool {
    let mut any = false;
    each_read(expr, &mut |name| any |= names.contains(&name));
    any
}

/// `names`, and the names of a body that get what one of them holds: `let u =
/// t`, `u = t`, `let (u, _) = (t, 1)`, `case u` of a `match t`.
fn with_aliases(mut names: HashSet<Symbol>, facts: &Facts) -> HashSet<Symbol> {
    // From each name to those that get its value.
    let mut flows: HashMap<Symbol, Vec<Symbol>> = HashMap::new();
    let mut flow = |value: &Expr, into: &[Symbol]| {
        each_read(value, &mut |read| flows.entry(read).or_default().extend_from_slice(into));
    };
    for (name, values) in &facts.bound {
        values.iter().for_each(|value| flow(value, &[*name]));
    }
    for (patterns, value) in &facts.destructures {
        if let ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items) = &unparen(value).kind
            && items.len() == patterns.len()
        {
            for (pattern, item) in patterns.iter().zip(items) {
                let mut bound = HashSet::new();
                pattern_names(pattern, &mut bound);
                flow(item, &bound.into_iter().collect::<Vec<_>>());
            }
        }
    }
    // A `for` binds what its source holds, not the source.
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

/// The reads of the names in `of`, and the values assigned that are one.
struct Reads<'a> {
    of: &'a HashSet<Symbol>,
    is_tensor: &'a dyn Fn(&Expr) -> bool,
    found: HashSet<NodeId>,
    assigned: HashSet<NodeId>,
    choices: HashSet<NodeId>,
}

impl<'a> Reads<'a> {
    fn in_body(
        stmts: &[Stmt],
        of: &'a HashSet<Symbol>,
        is_tensor: &'a dyn Fn(&Expr) -> bool,
    ) -> Self {
        let mut found = Reads {
            of,
            is_tensor,
            found: HashSet::new(),
            assigned: HashSet::new(),
            choices: HashSet::new(),
        };
        stmts.iter().for_each(|stmt| found.visit_stmt(stmt));
        found
    }
}

impl Visitor for Reads<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if let StmtKind::Assign { value, .. } = &stmt.kind
            && reads(self.of, value)
        {
            self.assigned.insert(value.id);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if reads(self.of, expr) {
            self.found.insert(expr.id);
            if matches!(expr.kind, ExprKind::IfExpr { .. }) && !(self.is_tensor)(expr) {
                self.choices.insert(expr.id);
            }
        }
        walk_expr(self, expr);
    }
}

fn unannounced(
    stmts: &[Stmt],
    resolve: &dyn Fn(Symbol) -> String,
    is_tensor: &dyn Fn(&Expr) -> bool,
) -> Vec<Unannounced> {
    struct Find<'a> {
        /// How many blocks deep.
        depth: u32,
        found: Vec<Unannounced>,
        resolve: &'a dyn Fn(Symbol) -> String,
        is_tensor: &'a dyn Fn(&Expr) -> bool,
    }
    impl Find<'_> {
        fn body(&mut self, id: NodeId, stmts: &[Stmt], params: Vec<Symbol>, lambda: bool) {
            let facts = Facts::of(stmts, &params, self.resolve);
            let own: HashSet<Symbol> = params.iter().copied().collect();
            // A lambda reads the names around it; a nested `fn` reads none.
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
            } = Reads::in_body(stmts, &lent_names, self.is_tensor);
            let captures = with_aliases(captures, &facts);
            let captured = Reads::in_body(stmts, &captures, self.is_tensor).found;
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
        fn visit_block(&mut self, block: &Block) {
            self.depth += 1;
            walk_block(self, block);
            self.depth -= 1;
        }

        fn visit_stmt(&mut self, stmt: &Stmt) {
            if let StmtKind::FnDef(def) = &stmt.kind
                && self.depth > 0
            {
                let params = def.params.iter().map(|p| p.name).collect();
                self.body(stmt.id, &def.body.stmts, params, false);
                if let Some(body) = self.found.iter_mut().find(|body| body.id == stmt.id) {
                    body.name = Some(def.name);
                }
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if let ExprKind::Lambda { params, body } = &expr.kind {
                let params = params.iter().map(|p| p.name).collect();
                let returned = Stmt {
                    span: body.span,
                    id: NodeId(u32::MAX),
                    kind: StmtKind::Return(Some(body.as_ref().clone())),
                };
                self.body(expr.id, &[returned], params, true);
            }
            walk_expr(self, expr);
        }
    }
    let mut find = Find {
        depth: 0,
        found: Vec::new(),
        resolve,
        is_tensor,
    };
    stmts.iter().for_each(|stmt| find.visit_stmt(stmt));
    find.found
}

/// The parameters of unknown type that a tuple or an inner closure of the
/// returned value holds: neither takes a reference of its own to such a value.
/// Only what can reach the result is looked at.
struct Unshared<'w, 'b, 't> {
    walk: &'w Walk<'b>,
    types: &'w Types<'t>,
    params: &'w [Symbol],
    inside_lambda: bool,
    followed: HashSet<Symbol>,
    found: HashSet<Symbol>,
}

impl Unshared<'_, '_, '_> {
    fn note(&mut self, expr: &Expr) {
        if let ExprKind::Ident(name) = unparen(expr).kind
            && self.params.contains(&name)
            && !(self.types.is_tensor)(expr)
        {
            self.found.insert(name);
        }
    }

    /// An argument reaches the result of a call only where the result can
    /// hold it, or where the callee stores it.
    fn call(&mut self, call: &Expr, callee: &Expr, args: &[&Expr]) {
        let walk = self.walk;
        let keys = walk.callee_keys(callee);
        let (stores, copies) = match &callee.kind {
            ExprKind::MemberAccess { member, .. } => {
                (is_store_method(&(walk.resolve)(*member)), false)
            }
            ExprKind::Ident(name) => {
                let builtin = !walk.facts.is_local(*name)
                    && !walk.refs.callees.contains_key(&(walk.resolve)(*name))
                    && COPYING_BUILTINS.contains(&(walk.resolve)(*name).as_str());
                (false, builtin)
            }
            _ => (false, false),
        };
        let holds = stores
            || !(copies || (self.types.holds_no_tensor)(call) || (self.types.is_tensor)(call));
        self.visit_expr(callee);
        for (i, arg) in args.iter().enumerate() {
            let stored = keys.iter().any(|key| {
                walk.refs.callees.get(key).is_some_and(|info| {
                    info.stored.get(i + info.offset).copied().unwrap_or(false)
                })
            });
            if holds || stored {
                self.visit_expr(arg);
            }
        }
    }
}

impl Visitor for Unshared<'_, '_, '_> {
    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Call { callee, args } => {
                let args: Vec<&Expr> = args.iter().map(|a| &a.value).collect();
                self.call(expr, callee, &args);
            }
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match &right.kind {
                    ExprKind::Call { callee, args } => (callee.as_ref(), args.as_slice()),
                    _ => (right.as_ref(), &[][..]),
                };
                let args: Vec<&Expr> = std::iter::once(left.as_ref())
                    .chain(rest.iter().map(|a| &a.value))
                    .collect();
                self.call(expr, callee, &args);
            }
            _ if (self.types.holds_no_tensor)(expr) => {}
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.visit_expr(then_expr);
                self.visit_expr(else_expr);
            }
            ExprKind::TupleLiteral(items) => {
                items.iter().for_each(|item| self.note(item));
                walk_expr(self, expr);
            }
            // `(a, b)[1]` is one of them.
            ExprKind::Subscript { object, index }
                if matches!(
                    (&unparen(object).kind, index.as_ref()),
                    (ExprKind::TupleLiteral(_), SubscriptKind::Index(at))
                        if matches!(at.kind, ExprKind::IntLiteral(_))
                ) =>
            {
                if let (ExprKind::TupleLiteral(items), SubscriptKind::Index(at)) =
                    (&unparen(object).kind, index.as_ref())
                    && let ExprKind::IntLiteral(at) = at.kind
                    && let Some(item) = usize::try_from(at).ok().and_then(|at| items.get(at))
                {
                    self.note(item);
                    self.visit_expr(item);
                }
            }
            ExprKind::Lambda { .. } => {
                let outer = std::mem::replace(&mut self.inside_lambda, true);
                walk_expr(self, expr);
                self.inside_lambda = outer;
            }
            ExprKind::Ident(name) => {
                if self.inside_lambda {
                    self.note(expr);
                }
                let facts = self.walk.facts;
                if !self.params.contains(name) && self.followed.insert(*name) {
                    for value in facts.bound.get(name).into_iter().flatten() {
                        self.visit_expr(value);
                    }
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}

impl Walk<'_> {
    fn unshared(&self, params: &[Symbol], types: &Types<'_>) -> HashSet<Symbol> {
        let mut unshared = Unshared {
            walk: self,
            types,
            params,
            inside_lambda: false,
            followed: HashSet::new(),
            found: HashSet::new(),
        };
        for returned in &self.facts.returned {
            unshared.visit_expr(returned);
        }
        unshared.found
    }
}

/// The names among the elements of a list or dict literal, or the arguments
/// of a constructor.
fn named_items(value: &Expr) -> Vec<Symbol> {
    let name = |item: &Expr| match unparen(item).kind {
        ExprKind::Ident(name) => Some(name),
        _ => None,
    };
    match &unparen(value).kind {
        ExprKind::ListLiteral(items) => items.iter().filter_map(name).collect(),
        ExprKind::DictLiteral(pairs) => pairs.iter().filter_map(|(_, value)| name(value)).collect(),
        ExprKind::Call { args, .. } => args.iter().filter_map(|arg| name(&arg.value)).collect(),
        _ => Vec::new(),
    }
}

/// Of one body: each `let name = value` whose value is a container that names
/// a variable, and how often the body binds each name, a function declared in
/// it included.
#[derive(Default)]
struct NameContainers {
    found: Vec<(Symbol, Expr)>,
    bindings: HashMap<Symbol, u32>,
}

impl Visitor for NameContainers {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, value, .. } => {
                if let PatternKind::Ident(name) = pattern.kind {
                    *self.bindings.entry(name).or_default() += 1;
                    if let Some(value) = value
                        && !named_items(value).is_empty()
                    {
                        self.found.push((name, value.clone()));
                    }
                }
            }
            StmtKind::Assign { target, .. } => {
                if let ExprKind::Ident(name) = target.kind {
                    *self.bindings.entry(name).or_default() += 1;
                }
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }
}

/// Whether `stmt` declares a function or a model.
fn declares(stmt: &Stmt) -> bool {
    match &stmt.kind {
        StmtKind::FnDef(_) | StmtKind::ModelDef(_) => true,
        StmtKind::Decorated { stmt, .. } => declares(stmt),
        _ => false,
    }
}

/// The arguments of a `for` over `zip`, `enumerate` or `reversed` that takes
/// apart what the call makes, and so keeps none of it.
fn walked_lists<'e>(
    callees: &Callees<'_>,
    pattern: &Pattern,
    iterable: &'e Expr,
) -> Option<&'e [Arg]> {
    let ExprKind::Call { callee, args } = &unparen(iterable).kind else {
        return None;
    };
    let apart = matches!(&pattern.kind, PatternKind::Tuple(parts)
        if parts.iter().all(|p| matches!(p.kind, PatternKind::Ident(_) | PatternKind::Wildcard)));
    let (name, None) = callees.get(callee)? else {
        return None;
    };
    (name == "reversed" || (apart && matches!(name.as_str(), "zip" | "enumerate")))
        .then_some(args)
}

/// The parameter of `def` that `arg`, the argument number `i`, is bound to.
fn parameter(def: &FnDef, i: usize, arg: &Arg) -> Option<Symbol> {
    match arg.name {
        Some(named) => def.params.iter().find(|p| p.name == named),
        None => def.params.get(i),
    }
    .map(|p| p.name)
}

struct ReadLiterals<'a> {
    callees: Callees<'a>,
    read: HashSet<Symbol>,
    constructors: &'a HashSet<String>,
    elements: HashSet<NodeId>,
    /// The names the body being walked binds more than once. One of them
    /// gives its reference up when bound again, maybe while what a loop or a
    /// caller took from a container that borrowed it is still in use.
    rebound: HashSet<Symbol>,
}

impl ReadLiterals<'_> {
    /// Note the values among `items` that are read straight from a field or
    /// a name.
    fn borrowed<'e>(&mut self, items: impl Iterator<Item = &'e Expr>) {
        let borrowed = items.filter(|item| match unparen(item).kind {
            ExprKind::MemberAccess { .. } => true,
            ExprKind::Ident(name) => !self.rebound.contains(&name),
            _ => false,
        });
        self.elements.extend(borrowed.map(|item| item.id));
    }

    fn list(&mut self, list: &Expr) {
        if let ExprKind::ListLiteral(items) = &unparen(list).kind {
            self.borrowed(items.iter());
        }
    }

    /// The head of a loop: `for pattern in iterable`.
    fn walked(&mut self, pattern: &Pattern, iterable: &Expr) {
        self.list(iterable);
        let walked = walked_lists(&self.callees, pattern, iterable);
        walked.into_iter().flatten().for_each(|arg| self.list(&arg.value));
    }

    /// A literal or constructor whose container is only read: one handed to
    /// a callee that only reads what it holds, or bound to a name that is
    /// never read or only read.
    fn read_only(&mut self, value: &Expr) {
        match &unparen(value).kind {
            ExprKind::ListLiteral(items) => self.borrowed(items.iter()),
            ExprKind::DictLiteral(pairs) => self.borrowed(pairs.iter().map(|(_, value)| value)),
            ExprKind::Call { callee, args }
                if self
                    .callees
                    .get(callee)
                    .is_some_and(|(name, _)| self.constructors.contains(&name)) =>
            {
                self.borrowed(args.iter().map(|arg| &arg.value));
            }
            _ => {}
        }
    }
}

impl Visitor for ReadLiterals<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::For { pattern, iterable, .. } => self.walked(pattern, iterable),
            StmtKind::VarDecl { pattern, value: Some(value), .. }
                if matches!(pattern.kind, PatternKind::Ident(name) if !self.read.contains(&name)) =>
            {
                self.read_only(value);
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::Call { callee, args } = &expr.kind {
            let reads = |name: &str, def: &FnDef, i: usize, arg: &Arg| {
                parameter(def, i, arg).is_some_and(|param| {
                    self.callees.takes_elements_only(name, def, param, &mut HashSet::new())
                })
            };
            let mut read = Vec::new();
            match self.callees.get(callee) {
                Some((name, Some(def))) => {
                    for (i, arg) in args.iter().enumerate() {
                        if reads(&name, def, i, arg) {
                            read.push(&arg.value);
                        }
                    }
                }
                Some((name, None)) if COPYING_BUILTINS.contains(&name.as_str()) => {
                    read.extend(args.iter().map(|arg| &arg.value));
                }
                Some(_) => {}
                None => {
                    if let Some(methods) = self.callees.methods(callee) {
                        for (i, arg) in args.iter().enumerate() {
                            if methods.iter().all(|(key, def, before)| reads(key, def, i + before, arg)) {
                                read.push(&arg.value);
                            }
                        }
                    }
                }
            }
            read.into_iter().for_each(|value| self.read_only(value));
        }
        // A comprehension goes over its iterables as a `for` does.
        if let ExprKind::ListComp { generators, .. } = &expr.kind {
            for generator in generators {
                self.walked(&generator.pattern, &generator.iterable);
            }
        }
        walk_expr(self, expr);
    }
}

struct ElementUses<'c, 'a> {
    name: Symbol,
    callees: &'c Callees<'a>,
    /// In a lambda or a nested function, which may be called later.
    inside: bool,
    only: bool,
    /// The functions the list is handed to, and as which parameter.
    passed: Vec<(String, &'a FnDef, Symbol)>,
    /// The value of the `let` that binds `name`, when that is looked into.
    declared: Option<NodeId>,
}

impl ElementUses<'_, '_> {
    fn is_param(&self, expr: &Expr) -> bool {
        !self.inside && matches!(unparen(expr).kind, ExprKind::Ident(name) if name == self.name)
    }
}

impl Visitor for ElementUses<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { value: Some(value), .. } if self.declared == Some(value.id) => {
                self.visit_expr(value);
            }
            StmtKind::For { pattern, iterable, body }
                if let Some(args) = walked_lists(self.callees, pattern, iterable) =>
            {
                for arg in args {
                    if !self.is_param(&arg.value) {
                        self.visit_expr(&arg.value);
                    }
                }
                self.visit_pattern(pattern);
                self.visit_block(body);
            }
            StmtKind::For { pattern, iterable, body } if self.is_param(iterable) => {
                self.visit_pattern(pattern);
                self.visit_block(body);
            }
            StmtKind::FnDef(def) => {
                let outside = std::mem::replace(&mut self.inside, true);
                self.visit_block(&def.body);
                self.inside = outside;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_pattern(&mut self, pattern: &Pattern) {
        if matches!(pattern.kind, PatternKind::Ident(name) if name == self.name) {
            self.only = false;
        }
        walk_pattern(self, pattern);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Ident(name) => self.only &= *name != self.name,
            ExprKind::Subscript { object, index } if self.is_param(object) => match index.as_ref() {
                SubscriptKind::Index(index) => self.visit_expr(index),
                _ => self.only = false,
            },
            // A field of the struct or model.
            ExprKind::MemberAccess { object, .. } if self.is_param(object) => {}
            ExprKind::ListComp { element, generators } => {
                for generator in generators {
                    let walked =
                        walked_lists(self.callees, &generator.pattern, &generator.iterable);
                    if let Some(args) = walked {
                        for arg in args {
                            if !self.is_param(&arg.value) {
                                self.visit_expr(&arg.value);
                            }
                        }
                    } else if !self.is_param(&generator.iterable) {
                        self.visit_expr(&generator.iterable);
                    }
                    self.visit_pattern(&generator.pattern);
                    generator.conditions.iter().for_each(|c| self.visit_expr(c));
                }
                self.visit_expr(element);
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::MemberAccess { object, member } = &callee.kind {
                    // A list's own `len()` keeps nothing.
                    self.only &= !self.is_param(object) || (self.callees.resolve)(*member) == "len";
                }
                let Some((name, def)) = self.callees.get(callee) else {
                    let Some(methods) = self.callees.methods(callee) else {
                        return walk_expr(self, expr);
                    };
                    self.visit_expr(callee);
                    for (i, arg) in args.iter().enumerate() {
                        if !self.is_param(&arg.value) {
                            self.visit_expr(&arg.value);
                            continue;
                        }
                        for (key, def, before) in &methods {
                            match parameter(def, i + before, arg) {
                                Some(param) => self.passed.push((key.clone(), *def, param)),
                                None => self.only = false,
                            }
                        }
                    }
                    return;
                };
                let copies = COPYING_BUILTINS.contains(&name.as_str());
                for (i, arg) in args.iter().enumerate() {
                    if !self.is_param(&arg.value) {
                        self.visit_expr(&arg.value);
                        continue;
                    }
                    match def {
                        Some(def) => match parameter(def, i, arg) {
                            Some(param) => self.passed.push((name.clone(), def, param)),
                            None => self.only = false,
                        },
                        None => self.only &= copies,
                    }
                }
            }
            ExprKind::Lambda { body, .. } => {
                let outside = std::mem::replace(&mut self.inside, true);
                self.visit_expr(body);
                self.inside = outside;
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// The names of the fields that `modules` assign to. A module reads fields
/// that another one stores into, so a build of several modules takes these
/// over all of them.
pub fn stored_field_names(
    modules: &[&nsl_ast::Module],
    interner: &nsl_lexer::Interner,
) -> HashSet<String> {
    let mut stores = FieldStores::default();
    for module in modules {
        stores.visit_module(module);
    }
    stores
        .fields
        .iter()
        .filter_map(|field| interner.resolve(field.0))
        .map(str::to_string)
        .collect()
}

/// The fields assigned to.
#[derive(Default)]
struct FieldStores {
    fields: Vec<Symbol>,
    /// The fields an element of which is stored: `m.blocks[i] = block`.
    elements: Vec<Symbol>,
}

impl Visitor for FieldStores {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if let StmtKind::Assign { target, .. } = &stmt.kind {
            match &target.kind {
                ExprKind::MemberAccess { member, .. } => self.fields.push(*member),
                ExprKind::Subscript { object, .. } => {
                    if let ExprKind::MemberAccess { member, .. } = object.kind {
                        self.elements.push(member);
                    }
                }
                _ => {}
            }
        }
        // The walk does not go into these.
        if let StmtKind::ServeBlock(serve) = &stmt.kind {
            for endpoint in &serve.endpoints {
                self.visit_block(&endpoint.body);
            }
        }
        walk_stmt(self, stmt);
    }
}

/// Every name read in an expression.
struct NameSet(HashSet<Symbol>);

impl Visitor for NameSet {
    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::Ident(name) = expr.kind {
            self.0.insert(name);
        }
        walk_expr(self, expr);
    }
}

impl Visitor for Collect<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            // Bodies of their own.
            StmtKind::FnDef(_) | StmtKind::ModelDef(_) => return,
            StmtKind::Decorated { stmt: inner, .. }
                if matches!(inner.kind, StmtKind::FnDef(_) | StmtKind::ModelDef(_)) =>
            {
                return;
            }
            StmtKind::VarDecl { pattern, value: Some(value), .. } => match &pattern.kind {
                PatternKind::Ident(name) => {
                    // A name bound to what another holds is flagged by codegen
                    // for the statements after it; only a loop runs an earlier
                    // one again.
                    let place = matches!(
                        unparen(value).kind,
                        ExprKind::Ident(_)
                            | ExprKind::Subscript { .. }
                            | ExprKind::MemberAccess { .. }
                    );
                    if !self.owns(value) && (!place || self.facts.in_loop(stmt.span.start.0)) {
                        if matches!(value.kind, ExprKind::Subscript { .. }) {
                            self.facts.element_reads.push((*name, value.clone()));
                        } else {
                            self.facts.borrows.insert(*name);
                        }
                    }
                    self.declare(*name, stmt);
                    self.piped(*name, value);
                    self.facts.patterns.push((*name, pattern.id));
                    self.facts.bound.entry(*name).or_default().push(value.clone());
                    self.facts.lets.push((*name, value.clone(), stmt.span.start.0));
                }
                PatternKind::Tuple(items) | PatternKind::List(items) => {
                    self.declare_pattern(pattern, stmt);
                    self.facts.destructures.push((items.clone(), value.clone()));
                    self.stored_parts(value);
                }
                _ => {}
            },
            StmtKind::GradBlock(grad) => {
                if let Some(outputs) = &grad.outputs {
                    self.declare_pattern(outputs, stmt);
                }
            }
            StmtKind::Assign { target, op, value } => {
                if let ExprKind::Ident(name) = target.kind {
                    // An assigned tensor gets a reference, a name's or a
                    // field's too; what else may hand out a borrow is read
                    // from its shape, as for a `let`.
                    let borrowed = match unparen(value).kind {
                        ExprKind::Ident(_) | ExprKind::MemberAccess { .. } => false,
                        ExprKind::Subscript { .. } => {
                            if self.facts.in_loop(stmt.span.start.0) {
                                self.facts.element_reads.push((name, value.clone()));
                            }
                            false
                        }
                        _ => !self.owns(value),
                    };
                    if borrowed {
                        self.facts.borrows.insert(name);
                    }
                    self.piped(name, value);
                    self.facts.declared.insert(name);
                    self.facts.renamed.insert(value.id);
                    self.facts.bound.entry(name).or_default().push(value.clone());
                    self.facts
                        .reassigned
                        .entry(name)
                        .or_default()
                        .push((stmt.span.start.0, stmt.span.end.0));
                }
                self.facts.stored.push(value.clone());
                // `x = ...` does not read `x`.
                if matches!(target.kind, ExprKind::Ident(_)) && op.binary().is_none() {
                    self.visit_expr(value);
                    return;
                }
            }
            StmtKind::Return(Some(value)) => self.facts.returned.push(value.clone()),
            StmtKind::For { pattern, iterable: source, body }
            | StmtKind::WhileLet { pattern, expr: source, body } => {
                self.borrow_pattern(pattern, stmt);
                self.facts.loops.push((stmt.span.start.0, stmt.span.end.0));
                let walked = matches!(stmt.kind, StmtKind::For { .. });
                self.facts.binders.push(loop_borrows::Binder::of_loop(
                    pattern, source, body, stmt, walked,
                ));
            }
            // A training step and its callbacks run once a batch: a loop
            // like any other.
            StmtKind::While { .. } => {
                self.facts.loops.push((stmt.span.start.0, stmt.span.end.0));
            }
            StmtKind::TrainBlock(_) | StmtKind::DistillBlock(_) => {
                self.facts.trains = true;
                self.facts.loops.push((stmt.span.start.0, stmt.span.end.0));
            }
            StmtKind::Match { subject, arms } => {
                for arm in arms {
                    self.borrow_pattern(&arm.pattern, stmt);
                    let binder = loop_borrows::Binder::of_arm(&arm.pattern, subject);
                    self.facts.binders.push(binder);
                }
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Ident(name) => {
                let last = self.facts.last_read.entry(*name).or_insert(0);
                *last = (*last).max(expr.span.start.0);
                self.facts.reads.entry(*name).or_default().push(expr.span.start.0);
            }
            ExprKind::Lambda { params, body } => {
                let mut names = NameSet(HashSet::new());
                names.visit_expr(body);
                for param in params {
                    names.0.remove(&param.name);
                }
                self.facts.captured.extend(names.0);
                self.facts.shadows.extend(params.iter().map(|param| param.name));
            }
            ExprKind::Call { callee, args } => {
                let args: Vec<Expr> = args.iter().map(|a| a.value.clone()).collect();
                if let ExprKind::MemberAccess { member, .. } = &callee.kind
                    && is_store_method(&(self.resolve)(*member))
                {
                    self.facts.appended.extend(args);
                } else {
                    self.facts.calls.push((callee.as_ref().clone(), args));
                }
            }
            ExprKind::ListLiteral(items) => self.elements(expr.id, items.iter()),
            ExprKind::DictLiteral(pairs) => {
                self.elements(expr.id, pairs.iter().map(|(_, value)| value));
            }
            // `x |> f(y)` is `f(x, y)`. (The `f(y)` inside is visited as a
            // call too; storing functions rarely sit in a pipe.)
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match &right.kind {
                    ExprKind::Call { callee, args } => (callee.as_ref(), args.as_slice()),
                    _ => (right.as_ref(), &[][..]),
                };
                let args = std::iter::once(left.as_ref())
                    .chain(rest.iter().map(|a| &a.value))
                    .cloned()
                    .collect();
                self.facts.calls.push((callee.clone(), args));
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// The names an expression mentions.
struct Names(Vec<Expr>);

impl Visitor for Names {
    fn visit_expr(&mut self, expr: &Expr) {
        if matches!(expr.kind, ExprKind::Ident(_)) {
            self.0.push(expr.clone());
        }
        walk_expr(self, expr);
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
struct Walk<'b> {
    refs: &'b StoredRefs,
    facts: &'b Facts,
    resolve: &'b dyn Fn(Symbol) -> String,
    /// Given `Types::is_model`: take every call of a function value to keep
    /// all it is given.
    values_keep: Option<&'b dyn Fn(&Expr) -> bool>,
    /// The function being walked, by the name it calls itself by, and what
    /// its mask says so far.
    itself: Option<(Symbol, u16)>,
    /// `Types::is_model`, where the types are known.
    is_model: Option<&'b dyn Fn(&Expr) -> bool>,
    /// Given the `Types`: whether an element read gives a container, which
    /// holds its tensors by the references of the one it was read from.
    nested: Option<&'b dyn Fn(&Expr) -> bool>,
    /// Given `Types::is_model`: take a function value that returns a
    /// container to leave there what it captured and what it was given. Only
    /// for [`Walk::rebound`], whose marks count only where a name lets go.
    returns_from_values: Option<&'b dyn Fn(&Expr) -> bool>,
    /// `Types::lists_containers`.
    lists_containers: &'b dyn Fn(&Expr) -> bool,
    lambdas: &'b RefCell<Lambdas>,
}

impl Walk<'_> {
    /// What `name` is bound to, taken apart or whole.
    fn sources(&self, name: Symbol) -> impl Iterator<Item = &Expr> {
        let whole = self.facts.bound.get(&name).into_iter().flatten();
        let apart = self.facts.destructures.iter().filter_map(move |(patterns, value)| {
            let at = patterns.iter().position(|pattern| {
                let mut names = HashSet::new();
                pattern_names(pattern, &mut names);
                names.contains(&name)
            })?;
            Some(match &unparen(value).kind {
                ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items)
                    if items.len() == patterns.len() =>
                {
                    &items[at]
                }
                _ => value,
            })
        });
        whole.chain(apart)
    }

    /// `expr` is kept by a container that takes no reference of its own. If
    /// it is read out of a list or a struct, rebinding that must not free it.
    fn hold_read(&self, expr: &Expr, marks: &mut Marks) {
        self.hold(expr, marks);
        let Some(nested) = self.nested else {
            return;
        };
        let mut source = unparen(expr);
        while let ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. } =
            &source.kind
        {
            // What is read out of a tensor is a value of its own.
            if !nested(object) {
                return;
            }
            source = unparen(object);
        }
        if source.id == unparen(expr).id || !marks.followed.insert(source.id) {
            return;
        }
        // A list read out of a list is held whole, and so is a temporary. A
        // tensor read out of one is only that tensor, not its siblings.
        if nested(expr) || !matches!(source.kind, ExprKind::Ident(_)) || marks.is_aside {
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

    /// [`Self::hold_read`] for what a function value is given. A mark on a
    /// name says that whatever holds it takes a reference of its own, which
    /// [`StoredRefs::exposed`] relies on and a function value may not do.
    fn hold_given(&self, arg: &Expr, marks: &mut Marks) {
        let new = !marks.elements.contains(&arg.id);
        self.hold_read(arg, marks);
        if new && matches!(unparen(arg).kind, ExprKind::Ident(_)) {
            marks.elements.remove(&arg.id);
        }
    }

    /// A builtin that puts the elements of its lists in the list it makes
    /// takes no reference to them: the result holds what the lists hold.
    fn copies(&self, callee: &Expr, args: &[&Expr], marks: &mut Marks) {
        let ExprKind::Ident(sym) = unparen(callee).kind else {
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
        lists.into_iter().flatten().for_each(|list| self.hold(list, marks));
    }

    /// `expr` is stored in a container.
    fn hold(&self, expr: &Expr, marks: &mut Marks) {
        marks.elements.insert(expr.id);
        match &expr.kind {
            ExprKind::Paren(inner) => {
                self.hold(inner, marks);
                if marks.fields.contains(&inner.id) {
                    marks.fields.insert(expr.id);
                }
            }
            ExprKind::MemberAccess { member, .. }
                if self.refs.field_reassigned(&(self.resolve)(*member)) =>
            {
                marks.fields.insert(expr.id);
            }
            ExprKind::Ident(name) => {
                if marks.held.insert(*name) {
                    for value in self.sources(*name) {
                        self.hold(value, marks);
                    }
                }
            }
            _ => self.value(expr, marks),
        }
    }

    /// The value of `expr` goes where `marks` says: find what it contains.
    fn value(&self, expr: &Expr, marks: &mut Marks) {
        if matches!(
            expr.kind,
            ExprKind::Call { .. }
                | ExprKind::Pipe { .. }
                | ExprKind::Subscript { .. }
                | ExprKind::MemberAccess { .. }
        ) && !marks.walked.insert((expr.id, self.returns_from_values.is_some()))
        {
            return;
        }
        match &expr.kind {
            ExprKind::Ident(name) => {
                if !marks.seen.insert(*name) {
                    return;
                }
                for value in self.sources(*name) {
                    self.value(value, marks);
                }
            }
            ExprKind::ListLiteral(items) => {
                for item in items {
                    self.hold(item, marks);
                }
            }
            ExprKind::DictLiteral(pairs) => {
                for (_, value) in pairs {
                    self.hold_read(value, marks);
                }
            }
            // A tuple takes its own references; a container inside it does not.
            ExprKind::TupleLiteral(items) => {
                for item in items {
                    marks.in_tuples.extend([item.id, unparen(item).id]);
                    self.value(item, marks);
                }
            }
            ExprKind::ListComp { element, .. } => self.hold(element, marks),
            // A closure may outlive this body, and with it the containers it
            // captured or builds.
            ExprKind::Lambda { body, .. } => {
                self.value(body, marks);
                let mut names = Names(Vec::new());
                names.visit_expr(body);
                for name in &names.0 {
                    self.value(name, marks);
                }
            }
            ExprKind::Paren(inner) => self.value(inner, marks),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.value(then_expr, marks);
                self.value(else_expr, marks);
            }
            ExprKind::Call { callee, args } => {
                let args: Vec<&Expr> = args.iter().map(|a| &a.value).collect();
                self.call_result(expr, callee, args, marks);
            }
            // A list read out of a list or a struct, or a slice of one, is the
            // same elements.
            ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. }
                if self.nested.is_some_and(|nested| nested(expr)) =>
            {
                self.hold(object, marks);
                // `hold` stops at a field the program assigns. Where calls are
                // taken to keep, what was stored in it is followed too.
                if self.values_keep.is_some() {
                    self.value(object, marks);
                }
            }
            // An element read out of what a call returns may be one the call
            // was given. Only where calls are taken to keep: a mark of
            // `outlives` here would take a reference nothing gives back.
            ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. }
                if self.values_keep.is_some() =>
            {
                self.value(object, marks);
            }
            // `x |> f(y)` is `f(x, y)`.
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match &right.kind {
                    ExprKind::Call { callee, args } => (callee.as_ref(), args.as_slice()),
                    _ => (right.as_ref(), &[][..]),
                };
                let args: Vec<&Expr> = std::iter::once(left.as_ref())
                    .chain(rest.iter().map(|a| &a.value))
                    .collect();
                self.call_result(expr, callee, args, marks);
            }
            _ => {}
        }
    }

    /// The value of `call`, which calls `callee` with `args`, goes where
    /// `marks` says.
    fn call_result(&self, call: &Expr, callee: &Expr, args: Vec<&Expr>, marks: &mut Marks) {
        marks.calls.insert(callee.id);
        // A closure holds what it captured: rebinding the name of one
        // releases that while the result still holds it.
        if self.values_keep.is_some()
            && let ExprKind::Ident(name) = callee.kind
            && self.facts.is_local(name)
        {
            marks.called.insert(name);
        }
        self.copies(callee, &args, marks);
        if let Some(is_model) = self.returns_from_values
            && self.nested.is_some_and(|nested| nested(call))
            && self.calls_a_value(callee, &self.callee_keys(callee), is_model)
        {
            self.handed_back(call, callee, &args, is_model, marks);
        }
        self.arguments(callee, args.into_iter(), marks);
    }

    /// For [`Walk::rebound`]: mark what `call`, a call of a function value
    /// that returns a container, may leave there of its arguments. A reference
    /// taken for one the result cannot hold is one nothing gives back, so where
    /// the function cannot be told, none is taken.
    fn handed_back(
        &self,
        call: &Expr,
        callee: &Expr,
        args: &[&Expr],
        is_model: &dyn Fn(&Expr) -> bool,
        marks: &mut Marks,
    ) {
        if is_model(callee) {
            // Calling a model runs its `forward`.
            let suffix = method_key("", "forward");
            for (i, arg) in args.iter().enumerate() {
                let mut forwards =
                    self.refs.callees.iter().filter(|(key, _)| key.ends_with(&suffix));
                if forwards.any(|(_, c)| c.passes.get(i + c.offset) == Some(&true)) {
                    self.hold_given(arg, marks);
                }
            }
            return;
        }
        if let ExprKind::Ident(sym) = unparen(callee).kind
            && !self.facts.is_local(sym)
        {
            if (self.resolve)(sym) != "map" {
                // A builtin: what it returns may hold any of them.
                args.iter().for_each(|arg| self.hold_given(arg, marks));
            } else if let [function, list] = args
                // A tensor in the list `map` makes has a reference of its own.
                && (self.lists_containers)(call)
                && self.returned_by(function, 1, marks).is_some_and(|back| back[0])
            {
                self.hold_given(list, marks);
            }
            return;
        }
        if let Some(back) = self.returned_by(callee, args.len(), marks) {
            for (arg, _) in args.iter().zip(back).filter(|(_, back)| *back) {
                self.hold_given(arg, marks);
            }
        }
    }

    /// Which of `count` arguments what `function` returns may be or hold, or
    /// `None` if which function it is cannot be told. What a lambda's result
    /// holds of the names it captured is added to `marks`.
    fn returned_by(&self, function: &Expr, count: usize, marks: &mut Marks) -> Option<Vec<bool>> {
        let function = unparen(function);
        let sources: Vec<&Expr> = match function.kind {
            ExprKind::Ident(sym) if self.facts.is_local(sym) => self.sources(sym).collect(),
            _ => vec![function],
        };
        if sources.is_empty() {
            return None;
        }
        let mut back = vec![false; count];
        for source in sources {
            match &unparen(source).kind {
                ExprKind::Ident(sym) if !self.facts.is_local(*sym) => {
                    let callee = self.refs.callees.get(&(self.resolve)(*sym))?;
                    for (i, back) in back.iter_mut().enumerate() {
                        *back |= callee.passes.get(i + callee.offset) == Some(&true);
                    }
                }
                ExprKind::Lambda { params, body } => {
                    let names = self.lambda_returns(body);
                    for (i, back) in back.iter_mut().enumerate() {
                        *back |= params.get(i).is_some_and(|p| names.contains(&p.name));
                    }
                    for &name in names.iter() {
                        // A closure keeps each tensor it captured for as long
                        // as it lives. A list it captured may hold some only
                        // by what its literal took.
                        let container = self
                            .sources(name)
                            .any(|value| self.nested.is_some_and(|nested| nested(value)));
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

    /// The names a lambda's result may be or hold. Lambdas can call each
    /// other in a cycle, so this goes round from nothing until no result
    /// grows, analysing each body once a round. A result read while its own
    /// analysis is still running is only what has been found so far.
    fn lambda_returns(&self, body: &Expr) -> Rc<HashSet<Symbol>> {
        if self.lambdas.borrow().in_round {
            return self.lambda_round(body);
        }
        if !self.lambdas.borrow().done.contains(&body.id) {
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
        self.lambdas.borrow().returns[&body.id].clone()
    }

    fn lambda_round(&self, body: &Expr) -> Rc<HashSet<Symbol>> {
        {
            let lambdas = &mut *self.lambdas.borrow_mut();
            if lambdas.done.contains(&body.id) || !lambdas.visited.insert(body.id) {
                return lambdas.returns.entry(body.id).or_default().clone();
            }
        }
        let mut inside = Marks::default();
        self.value(body, &mut inside);
        let lambdas = &mut *self.lambdas.borrow_mut();
        let known = lambdas.returns.entry(body.id).or_default();
        for &name in inside.seen.iter().chain(&inside.held).chain(inside.read_names()) {
            if !known.contains(&name) {
                Rc::make_mut(known).insert(name);
                lambdas.grew = true;
            }
        }
        known.clone()
    }

    /// The functions a call to `callee` may reach.
    fn callee_keys(&self, callee: &Expr) -> Vec<String> {
        match &callee.kind {
            ExprKind::Ident(sym) => vec![(self.resolve)(*sym)],
            // Every model's method of that name, or else `module.function`.
            // `append` and its like are stores of their own.
            ExprKind::MemberAccess { member, .. } => {
                let method = (self.resolve)(*member);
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

    /// The arguments of a call that the value it returns holds.
    fn arguments<'e>(
        &self,
        callee: &Expr,
        args: impl Iterator<Item = &'e Expr>,
        marks: &mut Marks,
    ) {
        if let Some((name, mask)) = self.itself
            && matches!(callee.kind, ExprKind::Ident(called) if called == name)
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

    /// Whether `callee` may be a function value: a local, a name that no
    /// function or constructor has, a member of something that is not a
    /// model, or any other expression.
    fn calls_a_value(
        &self,
        callee: &Expr,
        keys: &[String],
        is_model: &dyn Fn(&Expr) -> bool,
    ) -> bool {
        let known = |key: &String| {
            self.refs.callees.contains_key(key) || self.refs.constructors.contains(key)
        };
        match &callee.kind {
            ExprKind::Ident(sym) => {
                let name = (self.resolve)(*sym);
                self.facts.is_local(*sym)
                    || (!keys.iter().any(known)
                        // `map` calls the function value it is given.
                        && (name == "map" || !builtin_returns_owned_ref(&name)))
            }
            // A struct may hold a function under the name of a model's method.
            ExprKind::MemberAccess { object, .. } => !is_model(object),
            _ => true,
        }
    }

    /// What the body stores, appends, or hands to a function that stores it.
    fn kept(&self) -> Marks {
        self.kept_of(&self.facts.stored)
    }

    /// The elements of the tuples that leave this body, or are put where
    /// something else may read them: returned (if `returns`), appended, stored
    /// in a container or a field, or handed to a function that stores them. A
    /// name a tuple is bound or assigned to does not count.
    fn in_leaving_tuples(&self, returns: bool) -> HashSet<NodeId> {
        let elsewhere = self.facts.stored.iter().filter(|v| !self.facts.renamed.contains(&v.id));
        let mut marks = self.kept_of(elsewhere);
        for expr in self.facts.returned.iter().filter(|_| returns) {
            self.value(expr, &mut marks);
        }
        for expr in &self.facts.fields {
            self.hold(expr, &mut marks);
        }
        marks.in_tuples
    }

    /// [`Self::kept`], with `stored` for what is assigned somewhere.
    fn kept_of<'e>(&self, stored: impl IntoIterator<Item = &'e Expr>) -> Marks {
        let mut kept = Marks::default();
        for expr in stored {
            self.value(expr, &mut kept);
        }
        for expr in &self.facts.appended {
            self.hold(expr, &mut kept);
        }
        // A container handed to a function that stores it is kept.
        for (callee, args) in &self.facts.calls {
            for key in self.callee_keys(callee) {
                let Some(info) = self.refs.callees.get(&key) else {
                    continue;
                };
                for (i, arg) in args.iter().enumerate() {
                    if info.stored.get(i + info.offset).copied().unwrap_or(false) {
                        self.value(arg, &mut kept);
                    }
                }
            }
        }
        kept
    }

    /// `let xs = [m.w]` followed by a read of `xs`: a store into the field in
    /// between releases the tensor `xs` holds. A container no name is bound to
    /// is done with when its statement ends, and the statement holds what it
    /// read from a field until then (see [`crate::holds`]).
    fn fields_in_named_containers(&self) -> HashSet<NodeId> {
        let mut inside = Marks::default();
        for (name, value, _) in &self.facts.lets {
            if self.facts.last_read.contains_key(name) {
                self.value(value, &mut inside);
            }
        }
        inside.fields
    }

    /// `let s = Box(t=w)` followed by `w = ...` and then a read of `s`: the
    /// rebind releases `w`'s reference while `s` still holds the tensor.
    fn rebound(&self, kept: &mut Marks) {
        if self.facts.reassigned.is_empty() {
            return;
        }
        let walk = Walk { returns_from_values: self.is_model, ..*self };
        for (name, value, bound_at) in &self.facts.lets {
            let Some(&read) = self.facts.last_read.get(name) else {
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
                    // Between the `let` and the read, or anywhere in a loop
                    // that reads a container made before it.
                    (start >= *bound_at && end <= read)
                        || self.facts.loops.iter().any(|&(from, to)| {
                            let inside_loop = |at: u32| from <= at && at < to;
                            inside_loop(start) && inside_loop(read) && !inside_loop(*bound_at)
                        })
                })
            });
            if stale {
                walk.value(value, kept);
            }
        }
    }
}
