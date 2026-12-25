//! Who holds the tensors of a tuple that is taken apart, and of the other
//! names a statement binds besides a plain `let name = value`.
//!
//! A tensor lives while something holds a reference to it. A tuple built for
//! `let (a, b) = (x * 2.0, y)`, or returned by `return (loss, aux)`, holds one
//! for each tensor in it, and nothing else can reach it: `a` and `b` take
//! those references over, and the tuple is freed. A tuple somebody else holds
//! (a variable, a list element, a field) keeps its references, so each name
//! takes one of its own. Either way the name releases what it holds when it is
//! bound again, which is what keeps the memory of a loop bounded.
//!
//! Where neither can be shown (a call that may hand out a list it was given,
//! a name that also holds borrowed values) nothing is released early: the
//! names are bound as before, or as borrows.

use std::collections::{HashMap, HashSet};

use cranelift_codegen::ir::{types as cl_types, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use nsl_ast::decl::{Decorator, FnDef, ModelMember};
use nsl_ast::expr::{Expr, ExprKind};
use nsl_ast::pattern::{Pattern, PatternKind};
use nsl_ast::stmt::{Block, Stmt, StmtKind};
use nsl_ast::visitor::{walk_block, walk_expr, walk_stmt, Visitor};
use nsl_ast::{NodeId, Symbol};
use nsl_lexer::Interner;
use nsl_semantic::checker::TypeMap;
use nsl_semantic::types::{DType, Device, Shape, Type};

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::error::CodegenError;
use crate::escape::method_key;
use crate::stored_refs::pattern_names;

/// What one place of a tuple built to be taken apart holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Slot {
    /// A tensor, with a reference of the tuple's own.
    Tensor,
    /// Anything the tuple holds no reference for.
    Other,
    /// A tuple built for this one.
    Tuple(Vec<Slot>),
}

/// What a destructured value is, as far as who holds its tensors goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Source {
    /// A tuple nobody else holds, with what is in each place.
    Fresh(Vec<Slot>),
    /// A tuple or list somebody else holds.
    Borrowed,
    /// Either: the names are bound as they were before.
    Unknown,
}

#[derive(Debug, Clone)]
pub(crate) struct Destructure {
    pub source: Source,
    /// The tuple is this statement's own, to free. Not so when a variable
    /// that is read nowhere else holds it.
    pub owns_tuple: bool,
}

/// The expression inside any parentheses.
pub(crate) fn unparen(expr: &Expr) -> &Expr {
    match &expr.kind {
        ExprKind::Paren(inner) => unparen(inner),
        _ => expr,
    }
}

/// The names `patterns` bind from a value of type `ty`, each with its pattern's
/// node and its type. A `*rest` name is not among them: it takes a list.
pub(crate) fn pattern_leaves(
    compiler: &Compiler<'_>,
    patterns: &[Pattern],
    ty: Option<&Type>,
    out: &mut Vec<(Symbol, NodeId, Option<Type>)>,
) {
    let rest = patterns.iter().position(|p| matches!(p.kind, PatternKind::Rest(_)));
    for (i, pattern) in patterns.iter().enumerate() {
        let item = compiler.destructure_element_type(ty, i, rest, patterns.len());
        match &pattern.kind {
            PatternKind::Ident(sym) => out.push((*sym, pattern.id, item)),
            PatternKind::Tuple(nested) | PatternKind::List(nested) => {
                pattern_leaves(compiler, nested, item.as_ref(), out);
            }
            _ => {}
        }
    }
}

/// What a tuple literal that a function returns holds. Unlike a literal that
/// is destructured where it is written, a list inside it takes no references.
fn returned_slots(items: &[Expr], known: &Known<'_>) -> Vec<Slot> {
    items
        .iter()
        .map(|item| {
            let item = unparen(item);
            match &item.kind {
                ExprKind::TupleLiteral(nested) => Slot::Tuple(returned_slots(nested, known)),
                ExprKind::Call { callee, .. } if let Some(slots) = known.call(callee) => {
                    Slot::Tuple(slots)
                }
                _ if known.types.get(&item.id).is_some_and(Type::is_tensor) => Slot::Tensor,
                _ => Slot::Other,
            }
        })
        .collect()
}

/// What two tuples built for one place agree on.
fn merge_slots(a: &[Slot], b: &[Slot]) -> Option<Vec<Slot>> {
    (a.len() == b.len()).then(|| {
        a.iter()
            .zip(b)
            .map(|pair| match pair {
                (Slot::Tuple(a), Slot::Tuple(b)) => {
                    merge_slots(a, b).map_or(Slot::Other, Slot::Tuple)
                }
                (a, b) if a == b => a.clone(),
                _ => Slot::Other,
            })
            .collect()
    })
}

/// How a function uses its names, as far as its `return`s need to know.
#[derive(Default)]
struct Uses {
    /// Parameters and every name bound inside, with how many places bind it.
    bound: HashMap<Symbol, u32>,
    lets: HashMap<Symbol, Vec<Expr>>,
    assigned: HashSet<Symbol>,
    reads: HashMap<Symbol, u32>,
    returned: Vec<Option<Expr>>,
}

impl Uses {
    fn bind(&mut self, name: Symbol) {
        *self.bound.entry(name).or_insert(0) += 1;
    }

    fn bind_pattern(&mut self, pattern: &Pattern) {
        let mut names = HashSet::new();
        pattern_names(pattern, &mut names);
        names.into_iter().for_each(|name| self.bind(name));
    }
}

impl Visitor for Uses {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::FnDef(def) => {
                self.bind(def.name);
                return;
            }
            StmtKind::ModelDef(_) => return,
            StmtKind::VarDecl { pattern, value, .. } => {
                self.bind_pattern(pattern);
                if let (PatternKind::Ident(name), Some(value)) = (&pattern.kind, value) {
                    self.lets.entry(*name).or_default().push(value.clone());
                }
            }
            StmtKind::Assign { target, .. } => {
                if let ExprKind::Ident(name) = target.kind {
                    self.assigned.insert(name);
                }
            }
            StmtKind::For { pattern, .. } | StmtKind::WhileLet { pattern, .. } => {
                self.bind_pattern(pattern);
            }
            StmtKind::Match { arms, .. } => {
                arms.iter().for_each(|arm| self.bind_pattern(&arm.pattern));
            }
            StmtKind::GradBlock(grad) => {
                if let Some(outputs) = &grad.outputs {
                    self.bind_pattern(outputs);
                }
            }
            StmtKind::Return(value) => self.returned.push(value.clone()),
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Ident(name) => *self.reads.entry(*name).or_insert(0) += 1,
            ExprKind::Lambda { params, .. } => {
                params.iter().for_each(|p| self.bind(p.name));
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// What is known of a module while its functions' tuples are worked out.
struct Known<'a> {
    interner: &'a Interner,
    types: &'a TypeMap,
    returns: &'a HashMap<String, Vec<Slot>>,
    /// The names bound inside the function being read.
    bound: &'a HashMap<Symbol, u32>,
}

impl Known<'_> {
    /// The tuple a call to the module function `callee` names builds.
    fn call(&self, callee: &Expr) -> Option<Vec<Slot>> {
        match callee.kind {
            ExprKind::Ident(sym) if !self.bound.contains_key(&sym) => {
                self.returns.get(self.interner.resolve(sym.0)?).cloned()
            }
            _ => None,
        }
    }

    /// The tuple `value` builds, if it is sure to build one.
    fn built(&self, value: &Expr) -> Option<Vec<Slot>> {
        match &unparen(value).kind {
            ExprKind::TupleLiteral(items) => Some(returned_slots(items, self)),
            ExprKind::Call { callee, .. } => self.call(callee),
            _ => None,
        }
    }
}

/// The tuple every `return` of `def` hands over, if each one builds its own or
/// hands on the only name of one.
fn returned_by(
    def: &FnDef,
    interner: &Interner,
    types: &TypeMap,
    returns: &HashMap<String, Vec<Slot>>,
) -> Option<Vec<Slot>> {
    let mut uses = Uses::default();
    def.params.iter().for_each(|p| uses.bind(p.name));
    uses.visit_block(&def.body);
    let known = Known { interner, types, returns, bound: &uses.bound };
    // How often each name is returned as it is.
    let mut handed_on: HashMap<Symbol, u32> = HashMap::new();
    for value in uses.returned.iter().flatten() {
        if let ExprKind::Ident(name) = unparen(value).kind {
            *handed_on.entry(name).or_insert(0) += 1;
        }
    }
    let mut slots: Option<Vec<Slot>> = None;
    for value in &uses.returned {
        let value = unparen(value.as_ref()?);
        let new = match value.kind {
            // A tuple this function built and does nothing else with.
            ExprKind::Ident(name) => {
                let [bound_to] = uses.lets.get(&name)?.as_slice() else { return None };
                // Bound again anywhere (a parameter, a `for` or `match`
                // name), the returned one may be a tuple somebody holds.
                if uses.bound.get(&name) != Some(&1)
                    || uses.assigned.contains(&name)
                    || uses.reads.get(&name) != handed_on.get(&name)
                {
                    return None;
                }
                known.built(bound_to)?
            }
            _ => known.built(value)?,
        };
        slots = Some(match slots {
            None => new,
            Some(old) => merge_slots(&old, &new)?,
        });
    }
    slots
}

/// The functions and methods of a module that always return a tuple they have
/// just built, by the name a call reaches them by (`Model::method` for a
/// method). `types` are that module's.
pub fn tuple_returns(
    stmts: &[Stmt],
    interner: &Interner,
    types: &TypeMap,
) -> HashMap<String, Vec<Slot>> {
    let name = |sym: Symbol| interner.resolve(sym.0).unwrap_or("<unknown>").to_string();
    // Any other decorator may put something else in the function's place.
    let plain = |decorators: &[Decorator]| {
        decorators
            .iter()
            .all(|d| d.name.len() == 1 && name(d.name[0]) == "no_grad")
    };
    let mut defs: Vec<(String, &FnDef)> = Vec::new();
    for stmt in stmts {
        let kind = match &stmt.kind {
            StmtKind::Decorated { decorators, stmt } if plain(decorators) => &stmt.kind,
            kind => kind,
        };
        match kind {
            StmtKind::FnDef(def) => defs.push((name(def.name), def)),
            StmtKind::ModelDef(model) => {
                for member in &model.members {
                    if let ModelMember::Method(def, decorators) = member
                        && plain(decorators)
                    {
                        defs.push((method_key(&name(model.name), &name(def.name)), def));
                    }
                }
            }
            _ => {}
        }
    }
    // Until no more are found: one may return what another builds.
    let mut out = HashMap::new();
    loop {
        let found = out.len();
        for (key, def) in &defs {
            if !out.contains_key(key)
                && let Some(slots) = returned_by(def, interner, types, &out)
            {
                out.insert(key.clone(), slots);
            }
        }
        if out.len() == found {
            return out;
        }
    }
}

/// The names of the functions declared inside a block or another function:
/// where one is in scope, a call by its name is not a call to the module's.
pub(crate) fn nested_fn_names(stmts: &[Stmt], interner: &Interner) -> HashSet<String> {
    struct Nested<'i> {
        interner: &'i Interner,
        depth: usize,
        names: HashSet<String>,
    }
    impl Visitor for Nested<'_> {
        fn visit_block(&mut self, block: &Block) {
            self.depth += 1;
            walk_block(self, block);
            self.depth -= 1;
        }
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if let StmtKind::FnDef(def) = &stmt.kind
                && self.depth > 0
            {
                let name = self.interner.resolve(def.name.0).unwrap_or("<unknown>");
                self.names.insert(name.to_string());
            }
            walk_stmt(self, stmt);
        }
    }
    let mut nested = Nested { interner, depth: 0, names: HashSet::new() };
    stmts.iter().for_each(|stmt| nested.visit_stmt(stmt));
    nested.names
}

impl Compiler<'_> {
    /// The tuple a call to `callee` is known to build. `local` says a name is
    /// a variable where the call is made: it is then a closure that is called.
    fn returned_tuple(&self, callee: &Expr, local: &dyn Fn(Symbol) -> bool) -> Option<Vec<Slot>> {
        let key = match &callee.kind {
            ExprKind::Ident(sym) if !local(*sym) => {
                let name = self.resolve_sym(*sym);
                self.registry.functions.contains_key(name).then(|| name.to_string())?
            }
            ExprKind::MemberAccess { object, member } => {
                match self.node_type(object.id).strip_borrow() {
                    Type::Model { name, .. } => {
                        method_key(self.resolve_sym(*name), self.resolve_sym(*member))
                    }
                    Type::Module { .. } => self.resolve_sym(*member).to_string(),
                    _ => return None,
                }
            }
            _ => return None,
        };
        self.tuple_returns.get(&key).cloned()
    }

    fn literal_slots(
        &self,
        items: &[Expr],
        direct: bool,
        local: &dyn Fn(Symbol) -> bool,
    ) -> Vec<Slot> {
        items
            .iter()
            .map(|item| {
                let item = unparen(item);
                match &item.kind {
                    ExprKind::TupleLiteral(nested) => {
                        Slot::Tuple(self.literal_slots(nested, direct, local))
                    }
                    ExprKind::ListLiteral(nested) if direct => {
                        Slot::Tuple(self.literal_slots(nested, direct, local))
                    }
                    ExprKind::Call { callee, .. }
                        if let Some(slots) = self.returned_tuple(callee, local) =>
                    {
                        Slot::Tuple(slots)
                    }
                    _ if self.node_type(item.id).is_tensor() => Slot::Tensor,
                    _ => Slot::Other,
                }
            })
            .collect()
    }

    /// What the destructured `value` is. `direct` says it is written in the
    /// `let` itself, which then builds a literal with a reference for every
    /// tensor, in a list too.
    pub(crate) fn source_of(
        &self,
        value: &Expr,
        direct: bool,
        local: &dyn Fn(Symbol) -> bool,
    ) -> Source {
        match &value.kind {
            ExprKind::Paren(inner) => self.source_of(inner, direct, local),
            ExprKind::TupleLiteral(items) => {
                Source::Fresh(self.literal_slots(items, direct, local))
            }
            ExprKind::ListLiteral(items) if direct => {
                Source::Fresh(self.literal_slots(items, direct, local))
            }
            ExprKind::Ident(_) | ExprKind::MemberAccess { .. } | ExprKind::Subscript { .. } => {
                Source::Borrowed
            }
            ExprKind::Call { callee, .. } => self
                .returned_tuple(callee, local)
                .map_or(Source::Unknown, Source::Fresh),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                let then = self.source_of(then_expr, false, local);
                match (then, self.source_of(else_expr, false, local)) {
                    (Source::Fresh(a), Source::Fresh(b)) => {
                        merge_slots(&a, &b).map_or(Source::Unknown, Source::Fresh)
                    }
                    _ => Source::Unknown,
                }
            }
            _ => Source::Unknown,
        }
    }

    /// `let (a, b) = value`. Returns the destructured value, which the
    /// statement's cleanup must not free.
    pub(crate) fn compile_destructuring_let(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        patterns: &[Pattern],
        value: &Expr,
    ) -> Result<Value, CodegenError> {
        let ty = self.node_type(value.id).clone();
        let plan = (!state.flags.in_dtype_method)
            .then(|| self.stored_refs.destructure(value.id).cloned())
            .flatten();
        // Nothing analysed this body (a function inside a function, linear
        // types): as before.
        let Some(Destructure { source, owns_tuple }) = plan else {
            let tuple = self.compile_expr(builder, state, value)?;
            self.compile_destructure_patterns(builder, state, patterns, tuple, Some(&ty))?;
            return Ok(tuple);
        };
        let slots = match source {
            Source::Fresh(slots) => slots,
            Source::Borrowed => {
                let tuple = self.compile_expr(builder, state, value)?;
                self.bind_destructured(builder, state, patterns, tuple, Some(&ty), None)?;
                return Ok(tuple);
            }
            // The value may be a tuple somebody else holds (a call that hands
            // one through, a closure's): the names borrow from it.
            Source::Unknown => {
                let tuple = self.compile_expr(builder, state, value)?;
                self.compile_destructure_patterns(builder, state, patterns, tuple, Some(&ty))?;
                let mut leaves = Vec::new();
                pattern_leaves(self, patterns, Some(&ty), &mut leaves);
                for (sym, pattern, ty) in leaves {
                    mark_borrowed_leaf(self, state, sym, pattern, ty);
                }
                return Ok(tuple);
            }
        };
        let tuple = if owns_tuple {
            self.compile_fresh_literal(builder, state, value)?
        } else {
            self.compile_expr(builder, state, value)?
        };
        self.bind_destructured(builder, state, patterns, tuple, Some(&ty), Some(&slots))?;
        if owns_tuple {
            self.compile_call_by_name(builder, "nsl_list_free", &[tuple])?;
        }
        Ok(tuple)
    }

    /// The value of a destructuring `let`. A literal becomes a tuple that
    /// holds a reference to every tensor in it, a list literal and anything
    /// nested included: it is gone by the end of the statement.
    fn compile_fresh_literal(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        value: &Expr,
    ) -> Result<Value, CodegenError> {
        let value = unparen(value);
        let (ExprKind::TupleLiteral(items) | ExprKind::ListLiteral(items)) = &value.kind else {
            return self.compile_expr(builder, state, value);
        };
        let item_tys = match self.node_type(value.id) {
            Type::Tuple(tys) if tys.len() == items.len() => tys.clone(),
            Type::List(ty) => vec![ty.as_ref().clone(); items.len()],
            _ => vec![Type::Unknown; items.len()],
        };
        let tuple = self.compile_call_by_name(builder, "nsl_list_new", &[])?;
        for (item, ty) in items.iter().zip(&item_tys) {
            let item = unparen(item);
            let val = self.compile_fresh_literal(builder, state, item)?;
            let slot = self.element_slot(builder, val, ty);
            self.compile_call_by_name(builder, "nsl_list_push", &[tuple, slot])?;
            self.hand_to_container(builder, state, item, val);
        }
        Ok(tuple)
    }

    /// Bind `patterns` to the places of `tuple`. `slots` says what a tuple of
    /// this statement's own holds; `None` is a tuple somebody else holds.
    fn bind_destructured(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        patterns: &[Pattern],
        tuple: Value,
        ty: Option<&Type>,
        slots: Option<&[Slot]>,
    ) -> Result<(), CodegenError> {
        let count = patterns.len();
        let mut rests = patterns
            .iter()
            .enumerate()
            .filter_map(|(i, p)| matches!(p.kind, PatternKind::Rest(_)).then_some(i));
        let rest = rests.next();
        if rests.next().is_some() {
            return Err(CodegenError::new(
                "multiple rest patterns in a single destructuring pattern are not supported",
            ));
        }
        let length = match rest {
            Some(_) => Some(self.compile_call_by_name(builder, "nsl_list_len", &[tuple])?),
            None => None,
        };
        for (i, pattern) in patterns.iter().enumerate() {
            // Patterns after a `*rest` count from the end.
            let after_rest = rest.is_some_and(|r| i > r);
            let index = match length {
                Some(length) if after_rest => {
                    let from_end = builder.ins().iconst(cl_types::I64, (count - i) as i64);
                    builder.ins().isub(length, from_end)
                }
                _ => builder.ins().iconst(cl_types::I64, i as i64),
            };
            let held = slots.map(|slots| {
                let place = if after_rest { slots.len().checked_sub(count - i) } else { Some(i) };
                place.and_then(|p| slots.get(p)).unwrap_or(&Slot::Other)
            });
            let item_ty = self.destructure_element_type(ty, i, rest, count);
            match &pattern.kind {
                PatternKind::Ident(sym) => {
                    let item = self.compile_call_by_name(builder, "nsl_list_get", &[tuple, index])?;
                    self.bind_element(builder, state, *sym, pattern.id, item, item_ty, held)?;
                }
                PatternKind::Wildcard => {
                    if let Some(held) = held {
                        let item =
                            self.compile_call_by_name(builder, "nsl_list_get", &[tuple, index])?;
                        self.release_fresh(builder, item, held)?;
                    }
                }
                PatternKind::Tuple(nested) | PatternKind::List(nested) => {
                    let item = self.compile_call_by_name(builder, "nsl_list_get", &[tuple, index])?;
                    let inner = match held {
                        Some(Slot::Tuple(inner)) => Some(inner.as_slice()),
                        _ => None,
                    };
                    self.bind_destructured(builder, state, nested, item, item_ty.as_ref(), inner)?;
                    if inner.is_some() {
                        self.compile_call_by_name(builder, "nsl_list_free", &[item])?;
                    }
                }
                PatternKind::Rest(name) => {
                    let start = builder.ins().iconst(cl_types::I64, i as i64);
                    let trailing = builder.ins().iconst(cl_types::I64, (count - i - 1) as i64);
                    let end = builder.ins().isub(length.expect("set with a rest"), trailing);
                    let step = builder.ins().iconst(cl_types::I64, 1);
                    let part = self.compile_call_by_name(
                        builder,
                        "nsl_list_slice",
                        &[tuple, start, end, step],
                    )?;
                    if let Some(sym) = name.filter(|sym| self.resolve_sym(*sym) != "_") {
                        // The new list takes over what the tuple held for
                        // these places.
                        let part_ty = self.destructure_rest_type(ty, i, count);
                        self.bind_slot(builder, state, sym, part, part_ty);
                    } else {
                        self.compile_call_by_name(builder, "nsl_list_free", &[part])?;
                        let Some(slots) = slots else { continue };
                        let end = slots.len().saturating_sub(count - i - 1);
                        for (place, held) in slots.iter().enumerate().take(end).skip(i) {
                            let place = builder.ins().iconst(cl_types::I64, place as i64);
                            let item = self.compile_call_by_name(
                                builder,
                                "nsl_list_get",
                                &[tuple, place],
                            )?;
                            self.release_fresh(builder, item, held)?;
                        }
                    }
                }
                _ => {
                    return Err(CodegenError::new(format!(
                        "unsupported pattern kind in destructuring at position {i}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Bind one name of a destructuring to `item`, what its place holds.
    #[allow(clippy::too_many_arguments)]
    fn bind_element(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        sym: Symbol,
        pattern: NodeId,
        item: Value,
        ty: Option<Type>,
        held: Option<&Slot>,
    ) -> Result<(), CodegenError> {
        let tensor = ty.as_ref().is_some_and(Type::is_tensor);
        let owns = tensor && self.owns_binding(state, pattern);
        match held {
            // The tuple's reference, or one more for a tuple that stays.
            Some(Slot::Tensor) | None if owns => {
                let val = self.read_slot(builder, item, ty.as_ref().unwrap_or(&Type::Unknown));
                if held.is_none() {
                    self.compile_call_by_name(builder, "nsl_tensor_retain", &[val])?;
                }
                self.bind_owned_name(builder, state, sym, val, ty.unwrap_or(Type::Unknown));
            }
            Some(Slot::Tensor) => self.bind_slot(builder, state, sym, item, ty),
            _ => {
                let unsure = ty.as_ref().is_none_or(Type::is_indeterminate);
                self.bind_slot(builder, state, sym, item, ty.clone());
                if tensor || unsure {
                    mark_borrowed_leaf(self, state, sym, pattern, ty);
                }
            }
        }
        Ok(())
    }

    /// Release what a tuple of this statement's own holds in a place nothing
    /// is bound to.
    fn release_fresh(
        &mut self,
        builder: &mut FunctionBuilder,
        item: Value,
        held: &Slot,
    ) -> Result<(), CodegenError> {
        match held {
            Slot::Tensor => {
                self.compile_call_by_name(builder, "nsl_tensor_free_if_valid", &[item])?;
            }
            Slot::Tuple(inner) => {
                for (place, held) in inner.iter().enumerate() {
                    let place = builder.ins().iconst(cl_types::I64, place as i64);
                    let nested =
                        self.compile_call_by_name(builder, "nsl_list_get", &[item, place])?;
                    self.release_fresh(builder, nested, held)?;
                }
                self.compile_call_by_name(builder, "nsl_list_free", &[item])?;
            }
            Slot::Other => {}
        }
        Ok(())
    }

    /// Whether the name this pattern binds may own a tensor here, and release
    /// it when it is bound again.
    pub(crate) fn owns_binding(&self, state: &FuncState, pattern: NodeId) -> bool {
        !state.flags.in_dtype_method
            && state.ownership.lowering.is_none()
            && self.stored_refs.releases_on_rebind(pattern)
    }

    /// Bind `sym` to `val`, a tensor whose reference the name now owns, and
    /// release what it held before.
    pub(crate) fn bind_owned_name(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        sym: Symbol,
        val: Value,
        ty: Type,
    ) {
        // A name that is a borrow on some path to here stays one.
        let may_borrow = may_be_borrowed_on_another_path(state, sym);
        let cl_type = builder.func.dfg.value_type(val);
        let slot = state.variables.get(&sym).filter(|(_, t)| *t == cl_type).copied();
        match slot {
            Some((var, _)) if !state.dataloader_symbols.contains(&sym) => {
                self.eltls_clear_old_slot(builder, state, sym);
                builder.def_var(var, val);
            }
            _ => {
                let var = builder.declare_var(cl_type);
                builder.def_var(var, val);
                state.variables.insert(sym, (var, cl_type));
            }
        }
        state.dataloader_symbols.remove(&sym);
        state.borrowed_destructured.remove(&sym);
        state.set_closure_info(sym, None);
        if may_borrow {
            mark_borrowed_name(state, sym);
        } else {
            state.variable_types.insert(sym, ty);
            state.non_owning_symbols.remove(&sym);
        }
    }

    /// `sym` was just bound to (part of) a value of type `ty` that somebody
    /// else holds, by a `for`, `while let` or `match` pattern: keep the sweeps
    /// off it, also where an earlier local of this name was a tensor.
    pub(crate) fn mark_borrowed_binding(&self, state: &mut FuncState, sym: Symbol, ty: &Type) {
        let tensor = |t: &Type| t.is_tensor() || t.is_indeterminate();
        if tensor(ty) || state.variable_types.get(&sym).is_some_and(tensor) {
            mark_borrowed_name(state, sym);
        }
    }

    /// One output of a `grad` block: `val` is a tensor with a reference for
    /// whatever it is bound to.
    pub(crate) fn bind_grad_output(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        pattern: &Pattern,
        val: Value,
    ) -> Result<(), CodegenError> {
        match &pattern.kind {
            PatternKind::Ident(sym) if self.owns_binding(state, pattern.id) => {
                let ty = Type::Tensor {
                    shape: Shape::unknown(),
                    dtype: DType::Unknown,
                    device: Device::Unknown,
                };
                self.bind_owned_name(builder, state, *sym, val, ty);
            }
            // The name also holds borrowed values: nothing is released early.
            PatternKind::Ident(sym) => {
                let var = builder.declare_var(cl_types::I64);
                builder.def_var(var, val);
                state.variables.insert(*sym, (var, cl_types::I64));
            }
            PatternKind::Wildcard => {
                self.compile_call_by_name(builder, "nsl_tensor_free", &[val])?;
            }
            _ => {}
        }
        Ok(())
    }

    /// The names a loop body binds to a tensor reference of their own other
    /// than by a `let name = ...` at its top level: what `let (a, b) = ...`
    /// and `grad` bind, and a `let` inside an `if` or a `match`. Predeclared
    /// with the other loop lets, so each iteration releases the one before.
    pub(crate) fn loop_owned_bindings(&self, state: &FuncState, body: &Block) -> Vec<Symbol> {
        let mut names = Vec::new();
        self.collect_owned_bindings(state, body, false, &mut names);
        // A predeclared slot reads as zero until its `let`: not for a name
        // that means something else there.
        names.retain(|sym| {
            !self.types.module_consts.contains_key(sym)
                && !self.registry.functions.contains_key(self.resolve_sym(*sym))
        });
        names
    }

    fn collect_owned_bindings(
        &self,
        state: &FuncState,
        block: &Block,
        nested: bool,
        out: &mut Vec<Symbol>,
    ) {
        for stmt in &block.stmts {
            let kind = match &stmt.kind {
                StmtKind::Decorated { stmt, .. } => &stmt.kind,
                kind => kind,
            };
            match kind {
                StmtKind::VarDecl { pattern, value: Some(value), .. } => match &pattern.kind {
                    PatternKind::Ident(sym)
                        if nested
                            && self.node_type(value.id).is_tensor()
                            && self.owns_binding(state, pattern.id) =>
                    {
                        out.push(*sym);
                    }
                    PatternKind::Tuple(patterns) | PatternKind::List(patterns) => {
                        let mut leaves = Vec::new();
                        pattern_leaves(self, patterns, Some(self.node_type(value.id)), &mut leaves);
                        out.extend(leaves.into_iter().filter_map(|(sym, id, ty)| {
                            (ty.is_some_and(|t| t.is_tensor()) && self.owns_binding(state, id))
                                .then_some(sym)
                        }));
                    }
                    _ => {}
                },
                StmtKind::GradBlock(grad) => {
                    if let Some(Pattern { kind: PatternKind::Tuple(parts), .. }) = &grad.outputs {
                        out.extend(parts.iter().filter_map(|part| match part.kind {
                            PatternKind::Ident(sym) if self.owns_binding(state, part.id) => {
                                Some(sym)
                            }
                            _ => None,
                        }));
                    }
                    // The body's `let`s are variables only when the block
                    // runs on the tape; source AD frees its intermediates
                    // itself.
                    if !self.features.source_ad_enabled {
                        self.collect_owned_bindings(state, &grad.body, true, out);
                    }
                }
                StmtKind::If { then_block, elif_clauses, else_block, .. } => {
                    self.collect_owned_bindings(state, then_block, true, out);
                    for (_, block) in elif_clauses {
                        self.collect_owned_bindings(state, block, true, out);
                    }
                    if let Some(block) = else_block {
                        self.collect_owned_bindings(state, block, true, out);
                    }
                }
                StmtKind::Match { arms, .. } => {
                    for arm in arms {
                        self.collect_owned_bindings(state, &arm.body, true, out);
                    }
                }
                _ => {}
            }
        }
    }
}

/// `sym` was just bound by a destructuring to a value it has no reference to.
fn mark_borrowed_leaf(
    compiler: &Compiler<'_>,
    state: &mut FuncState,
    sym: Symbol,
    pattern: NodeId,
    ty: Option<Type>,
) {
    let ty = ty.unwrap_or(Type::Unknown);
    compiler.mark_borrowed_binding(state, sym, &ty);
    state.borrowed_destructured.remove(&sym);
    if let Some((var, cl_types::I64)) = state.variables.get(&sym).copied()
        && ty.is_tensor()
        && !compiler.stored_refs.pinned(pattern)
    {
        state.borrowed_destructured.insert(sym, (var, ty));
    }
}

impl Compiler<'_> {
    /// Before a branch or a loop that assigns to a name in
    /// `borrowed_destructured`: give the name a reference of its own, so the
    /// values assigned to it are released like any local's. The one generated
    /// release then pairs with this reference on the first pass.
    pub(crate) fn adopt_borrowed_destructured(
        &mut self,
        builder: &mut FunctionBuilder,
        state: &mut FuncState,
        assigned: &HashSet<Symbol>,
    ) -> Result<(), CodegenError> {
        // Only in code every path through the function runs once: the sweeps
        // compiled after this release the name on all of them.
        if state.flags.in_dtype_method
            || state.flags.in_tape_region
            || state.flags.conditional_depth > 0
            || !state.loop_stack.is_empty()
        {
            return Ok(());
        }
        let mut names: Vec<_> = assigned
            .iter()
            .filter(|sym| state.borrowed_destructured.contains_key(sym))
            .copied()
            .collect();
        names.sort_by_key(|sym| self.resolve_sym(*sym).to_string());
        for sym in names {
            let Some((var, ty)) = state.borrowed_destructured.remove(&sym) else { continue };
            // Bound to something else since.
            if state.variables.get(&sym).map(|(v, _)| *v) != Some(var) {
                continue;
            }
            let value = builder.use_var(var);
            self.compile_call_by_name(builder, "nsl_tensor_retain", &[value])?;
            state.variable_types.insert(sym, ty);
        }
        Ok(())
    }
}

/// Whether `sym` is bound here on some paths only, and on the others may still
/// hold a value it has no reference to (a `for` or `match` name, a list
/// element, or something that is not a tensor at all).
fn may_be_borrowed_on_another_path(state: &FuncState, sym: Symbol) -> bool {
    let conditional = state.flags.conditional_depth > 0 || !state.loop_stack.is_empty();
    let tensor = state.eltls_loop_predeclared.contains(&sym)
        || state
            .variable_types
            .get(&sym)
            .is_some_and(|t| t.is_tensor() || t.is_indeterminate());
    conditional
        && state.variables.contains_key(&sym)
        && (state.non_owning_symbols.contains(&sym) || !tensor)
}

/// `sym` now holds a tensor it has no reference of its own to. The sweeps and
/// the release on rebinding pass over a name whose type is not a tensor's.
pub(crate) fn mark_borrowed_name(state: &mut FuncState, sym: Symbol) {
    let was = state.variable_types.get(&sym);
    if was.is_none_or(|t| t.is_tensor() || t.is_indeterminate()) {
        state.variable_types.insert(sym, Type::Void);
    }
}
