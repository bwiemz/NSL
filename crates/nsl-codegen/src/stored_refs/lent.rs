//! What a body was lent, and which of its containers are done with it when the
//! call is over.
//!
//! A value of unknown type that a function puts where it may stay takes a
//! reference there, because the caller releases the temporaries it passed. The
//! value need not be read from the parameter by name: it may come out of a
//! local container, a pattern, a comprehension or a function that hands its
//! argument back. [`Lent`] follows those.
//!
//! The reference is never given back, so a container that cannot outlive the
//! call takes none for a parameter. [`confined`] finds the ones every use of
//! which fills it, measures it, or takes out an element whose value is done
//! with where it is read.

use std::collections::{HashMap, HashSet};

use nsl_ast::expr::{Arg, Expr, ExprKind, FStringPart, SubscriptKind};
use nsl_ast::operator::BinOp;
use nsl_ast::pattern::{Pattern, PatternKind};
use nsl_ast::stmt::{Stmt, StmtKind};
use nsl_ast::visitor::{Visitor, walk_expr, walk_stmt};
use nsl_ast::{NodeId, Symbol};

use super::{COPYING_BUILTINS, Facts, NameSet, StoredRefs, is_store_method, pattern_names};
use crate::expr::{builtin_returns_owned_ref, tensor_method_returns_owned_ref};
use crate::tuple_ownership::unparen;

/// Methods that may give what their receiver holds, or the receiver itself.
const HANDS_BACK: [&str; 7] = ["get", "pop", "first", "last", "remove", "to", "contiguous"];

pub(super) struct Lent<'a> {
    refs: &'a StoredRefs,
    facts: &'a Facts,
    resolve: &'a dyn Fn(Symbol) -> String,
    /// Names that may hold what was lent.
    names: HashSet<Symbol>,
}

impl<'a> Lent<'a> {
    /// The body `stmts`, which was lent what the names of `seed` hold.
    pub(super) fn of(
        refs: &'a StoredRefs,
        facts: &'a Facts,
        resolve: &'a dyn Fn(Symbol) -> String,
        seed: HashSet<Symbol>,
        stmts: &[Stmt],
    ) -> Self {
        let mut fills = Fills {
            resolve,
            into: Vec::new(),
        };
        stmts.iter().for_each(|stmt| fills.visit_stmt(stmt));
        // What each name may be given: what it is bound or assigned, what a
        // pattern takes apart for it, and what is put into what it holds.
        let mut sources: HashMap<Symbol, Vec<&Expr>> = HashMap::new();
        for (name, values) in &facts.bound {
            sources.entry(*name).or_default().extend(values);
        }
        for binder in &facts.binders {
            for name in &binder.names {
                sources.entry(*name).or_default().push(&binder.source);
            }
        }
        for (patterns, value) in &facts.destructures {
            let mut names = HashSet::new();
            patterns.iter().for_each(|p| pattern_names(p, &mut names));
            for name in names {
                sources.entry(name).or_default().push(value);
            }
        }
        for (name, value) in &fills.into {
            sources.entry(*name).or_default().push(value);
        }

        // Which names to look at again when one turns out to be lent.
        let mut mentioned: HashMap<Symbol, Vec<Symbol>> = HashMap::new();
        for (name, values) in &sources {
            let mut used = NameSet(HashSet::new());
            values.iter().for_each(|value| used.visit_expr(value));
            for other in used.0 {
                mentioned.entry(other).or_default().push(*name);
            }
        }
        let mut lent = Lent {
            refs,
            facts,
            resolve,
            names: seed,
        };
        let mut pending: Vec<Symbol> = sources.keys().copied().collect();
        while let Some(name) = pending.pop() {
            if !lent.names.contains(&name) && sources[&name].iter().any(|value| lent.yields(value))
            {
                lent.names.insert(name);
                pending.extend(mentioned.get(&name).into_iter().flatten());
            }
        }
        lent
    }

    /// Whether the value of `expr` may be, or hold, what was lent. An
    /// operator's result and what a builtin computes are new.
    fn yields(&self, expr: &Expr) -> bool {
        match &unparen(expr).kind {
            ExprKind::Ident(name) => self.names.contains(name),
            ExprKind::IfExpr {
                then_expr,
                else_expr,
                ..
            } => self.yields(then_expr) || self.yields(else_expr),
            ExprKind::BlockExpr(block) => {
                matches!(block.stmts.last(), Some(Stmt { kind: StmtKind::Expr(last), .. })
                    if self.yields(last))
            }
            ExprKind::ListLiteral(items) | ExprKind::TupleLiteral(items) => {
                items.iter().any(|item| self.yields(item))
            }
            ExprKind::DictLiteral(pairs) => pairs.iter().any(|(_, value)| self.yields(value)),
            ExprKind::ListComp { element, .. } => self.yields(element),
            ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. } => {
                self.yields(object)
            }
            // A closure holds what its body names.
            ExprKind::Lambda { params, body } => {
                let mut used = NameSet(HashSet::new());
                used.visit_expr(body);
                params.iter().for_each(|param| {
                    used.0.remove(&param.name);
                });
                !used.0.is_disjoint(&self.names)
            }
            ExprKind::Call { callee, args } => {
                self.call_yields(callee, args.iter().map(|arg| &arg.value))
            }
            ExprKind::Pipe { left, right } => {
                let (callee, rest) = match &right.kind {
                    ExprKind::Call { callee, args } => (callee.as_ref(), args.as_slice()),
                    _ => (right.as_ref(), &[][..]),
                };
                let args = std::iter::once(left.as_ref()).chain(rest.iter().map(|a| &a.value));
                self.call_yields(callee, args)
            }
            _ => false,
        }
    }

    fn call_yields<'e>(&self, callee: &Expr, mut args: impl Iterator<Item = &'e Expr>) -> bool {
        let given = args.any(|arg| self.yields(arg));
        match &unparen(callee).kind {
            ExprKind::MemberAccess { object, member } => {
                let method = (self.resolve)(*member);
                (given || self.yields(object))
                    && (HANDS_BACK.contains(&method.as_str())
                        || tensor_method_returns_owned_ref(&method) != Some(true))
            }
            ExprKind::Ident(function) if !self.facts.is_local(*function) => {
                let name = (self.resolve)(*function);
                given
                    && if self.refs.callees.contains_key(&name) {
                        !self.refs.hands_references.contains(&name)
                    } else {
                        // `map` returns what its function does.
                        name == "map" || !builtin_returns_owned_ref(&name)
                    }
            }
            // A function value may give back what it is given, or holds.
            _ => given || self.yields(callee),
        }
    }

    /// The expressions of `stmts` that may give what was lent.
    pub(super) fn found_in(&self, stmts: &[Stmt]) -> HashSet<NodeId> {
        struct Found<'l, 'a> {
            lent: &'l Lent<'a>,
            found: HashSet<NodeId>,
        }
        impl Visitor for Found<'_, '_> {
            fn visit_expr(&mut self, expr: &Expr) {
                if self.lent.yields(expr) {
                    self.found.insert(expr.id);
                }
                walk_expr(self, expr);
            }
        }
        let mut found = Found {
            lent: self,
            found: HashSet::new(),
        };
        stmts.iter().for_each(|stmt| found.visit_stmt(stmt));
        found.found
    }
}

/// The name `expr` is reached from: `xs` in `xs[0].a`.
fn root(expr: &Expr) -> Option<Symbol> {
    match &unparen(expr).kind {
        ExprKind::Ident(name) => Some(*name),
        ExprKind::Subscript { object, .. } | ExprKind::MemberAccess { object, .. } => root(object),
        _ => None,
    }
}

/// What is put into what a name holds, and what a comprehension binds from.
struct Fills<'r> {
    resolve: &'r dyn Fn(Symbol) -> String,
    into: Vec<(Symbol, Expr)>,
}

impl Visitor for Fills<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if let StmtKind::Assign { target, value, .. } = &stmt.kind
            && !matches!(target.kind, ExprKind::Ident(_))
            && let Some(name) = root(target)
        {
            self.into.push((name, value.clone()));
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Call { callee, args } => {
                if let ExprKind::MemberAccess { object, member } = &callee.kind
                    && is_store_method(&(self.resolve)(*member))
                    && let Some(name) = root(object)
                {
                    self.into
                        .extend(args.iter().map(|arg| (name, arg.value.clone())));
                }
            }
            ExprKind::ListComp { generators, .. } => {
                for generator in generators {
                    let mut names = HashSet::new();
                    pattern_names(&generator.pattern, &mut names);
                    let source = &generator.iterable;
                    self.into
                        .extend(names.into_iter().map(|name| (name, source.clone())));
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// The containers of `of` that cannot keep what is put in them past the call.
pub(super) fn confined(
    refs: &StoredRefs,
    facts: &Facts,
    resolve: &dyn Fn(Symbol) -> String,
    of: &HashSet<Symbol>,
    stmts: &[Stmt],
) -> HashSet<Symbol> {
    let mut bindings = Bindings {
        of,
        from: facts.params.iter().map(|&name| (name, None)).collect(),
    };
    stmts.iter().for_each(|stmt| bindings.visit_stmt(stmt));
    let mut uses = Uses {
        refs,
        facts,
        resolve,
        of,
        elements: bindings
            .from
            .into_iter()
            .filter_map(|(name, from)| Some((name, from?)))
            .collect(),
        escaped: HashSet::new(),
        capturing: 0,
    };
    stmts.iter().for_each(|stmt| uses.visit_stmt(stmt));
    of.difference(&uses.escaped).copied().collect()
}

/// The container of `of` whose element `expr` reads, with the index.
fn element_read<'e>(
    of: &HashSet<Symbol>,
    expr: &'e Expr,
) -> Option<(Symbol, Option<&'e SubscriptKind>)> {
    let (object, index) = match &unparen(expr).kind {
        ExprKind::Subscript { object, index } if matches!(**index, SubscriptKind::Index(_)) => {
            (object, Some(&**index))
        }
        ExprKind::MemberAccess { object, .. } => (object, None),
        _ => return None,
    };
    match unparen(object).kind {
        ExprKind::Ident(name) if of.contains(&name) => Some((name, index)),
        _ => None,
    }
}

/// For each name a body binds, the one container it only ever holds elements
/// of, or `None`.
struct Bindings<'a> {
    of: &'a HashSet<Symbol>,
    from: HashMap<Symbol, Option<Symbol>>,
}

impl Bindings<'_> {
    fn bind(&mut self, name: Symbol, from: Option<Symbol>) {
        let held = self.from.entry(name).or_insert(from);
        if *held != from {
            *held = None;
        }
    }

    fn other(&mut self, pattern: &Pattern) {
        let mut names = HashSet::new();
        pattern_names(pattern, &mut names);
        names.into_iter().for_each(|name| self.bind(name, None));
    }

    /// `for pattern in iterable`.
    fn walked(&mut self, pattern: &Pattern, iterable: &Expr) {
        match (&pattern.kind, &unparen(iterable).kind) {
            (PatternKind::Ident(name), ExprKind::Ident(list)) if self.of.contains(list) => {
                self.bind(*name, Some(*list));
            }
            _ => self.other(pattern),
        }
    }

    fn value(&mut self, name: Symbol, value: Option<&Expr>) {
        let from = value.and_then(|value| element_read(self.of, value));
        self.bind(name, from.map(|(list, _)| list));
    }
}

impl Visitor for Bindings<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { pattern, value, .. } => match pattern.kind {
                PatternKind::Ident(name) => self.value(name, value.as_ref()),
                _ => self.other(pattern),
            },
            StmtKind::Assign { target, value, .. } => {
                if let ExprKind::Ident(name) = target.kind {
                    self.value(name, Some(value));
                }
            }
            StmtKind::For {
                pattern, iterable, ..
            } => self.walked(pattern, iterable),
            StmtKind::WhileLet { pattern, .. } => self.other(pattern),
            StmtKind::Match { arms, .. } => arms.iter().for_each(|arm| self.other(&arm.pattern)),
            StmtKind::FnDef(def) => {
                self.bind(def.name, None);
                def.params.iter().for_each(|p| self.bind(p.name, None));
            }
            StmtKind::GradBlock(grad) => {
                if let Some(outputs) = &grad.outputs {
                    self.other(outputs);
                }
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Lambda { params, .. } => {
                params.iter().for_each(|p| self.bind(p.name, None));
            }
            ExprKind::ListComp { generators, .. } => {
                for generator in generators {
                    self.walked(&generator.pattern, &generator.iterable);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// Which containers of `of` are used in a way that may keep the container, or
/// an element of it.
struct Uses<'a> {
    refs: &'a StoredRefs,
    facts: &'a Facts,
    resolve: &'a dyn Fn(Symbol) -> String,
    of: &'a HashSet<Symbol>,
    /// Names that only ever hold an element of one of them.
    elements: HashMap<Symbol, Symbol>,
    escaped: HashSet<Symbol>,
    /// Inside a lambda, a nested function or a block expression, which may
    /// run later or hand out its value.
    capturing: u32,
}

impl Uses<'_> {
    /// `expr` where its value is read and neither it nor its address kept.
    fn consume(&mut self, expr: &Expr) {
        if self.capturing == 0 {
            if let Some((_, index)) = element_read(self.of, expr) {
                for part in index.into_iter().flat_map(SubscriptKind::exprs) {
                    self.visit_expr(part);
                }
                return;
            }
            if let ExprKind::Ident(name) = unparen(expr).kind
                && self.elements.contains_key(&name)
            {
                return;
            }
        }
        self.visit_expr(expr);
    }

    /// Whether `name = value` hands `name` an element it is followed by.
    fn follows(&mut self, name: Symbol, value: &Expr) -> bool {
        let follows = self.elements.contains_key(&name) && element_read(self.of, value).is_some();
        if follows {
            self.consume(value);
        }
        follows
    }

    /// Whether `for pattern in iterable` hands elements to a name that is
    /// followed.
    fn walks(&self, pattern: &Pattern, iterable: &Expr) -> bool {
        matches!((&pattern.kind, &unparen(iterable).kind),
            (PatternKind::Ident(name), ExprKind::Ident(list))
                if self.capturing == 0 && self.elements.get(name) == Some(list))
    }

    fn args(&mut self, args: &[Arg], consumed: bool) {
        for arg in args {
            if consumed {
                self.consume(&arg.value);
            } else {
                self.visit_expr(&arg.value);
            }
        }
    }

    fn call(&mut self, callee: &Expr, args: &[Arg]) {
        match &unparen(callee).kind {
            ExprKind::MemberAccess { object, member } => {
                let method = (self.resolve)(*member);
                if let ExprKind::Ident(name) = unparen(object).kind
                    && self.of.contains(&name)
                {
                    // Filled or measured; anything else may hand elements on.
                    if self.capturing > 0 || !(is_store_method(&method) || method == "len") {
                        self.escaped.insert(name);
                    }
                    return self.args(args, false);
                }
                let new = method == "item"
                    || (tensor_method_returns_owned_ref(&method) == Some(true)
                        && !HANDS_BACK.contains(&method.as_str()));
                if new {
                    self.consume(object);
                } else {
                    self.visit_expr(object);
                }
                // `object` may be a module or a model, whose method of a
                // tensor method's name returns what it pleases.
                self.args(args, false);
            }
            ExprKind::Ident(function) if !self.facts.is_local(*function) => {
                let name = (self.resolve)(*function);
                // Its result holds nothing, and what it stores takes its own
                // reference.
                if self.refs.scalar_returns.contains(&name) {
                    for (i, arg) in args.iter().enumerate() {
                        // One of the containers, only taken elements out of.
                        let read = arg.name.is_none()
                            && self.capturing == 0
                            && matches!(unparen(&arg.value).kind,
                                ExprKind::Ident(list) if self.of.contains(&list))
                            && self.refs.reading_params.contains(&(name.clone(), i));
                        if !read {
                            self.consume(&arg.value);
                        }
                    }
                    return;
                }
                let builtin = !self.refs.callees.contains_key(&name)
                    && !self.refs.constructors.contains(&name);
                if builtin && COPYING_BUILTINS.contains(&name.as_str()) {
                    for arg in args {
                        // The container itself may be copied from too.
                        if !matches!(unparen(&arg.value).kind, ExprKind::Ident(list)
                            if self.capturing == 0 && self.of.contains(&list))
                        {
                            self.consume(&arg.value);
                        }
                    }
                } else {
                    let new = builtin
                        && builtin_returns_owned_ref(&name)
                        && !HANDS_BACK.contains(&name.as_str())
                        && !matches!(name.as_str(), "map" | "filter");
                    self.args(args, new);
                }
            }
            _ => {
                self.visit_expr(callee);
                self.args(args, false);
            }
        }
    }

    fn captured(&mut self, walk: impl FnOnce(&mut Self)) {
        self.capturing += 1;
        walk(self);
        self.capturing -= 1;
    }
}

impl Visitor for Uses<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl {
                pattern,
                value: Some(value),
                ..
            } => {
                if let PatternKind::Ident(name) = pattern.kind
                    && self.follows(name, value)
                {
                    return;
                }
                walk_stmt(self, stmt);
            }
            StmtKind::Assign { target, op, value } => match &target.kind {
                // `x = ...` does not read `x`.
                ExprKind::Ident(name) => {
                    if !self.follows(*name, value) {
                        self.visit_expr(value);
                    }
                }
                // `xs[i] = v` and `d.k = v` fill it.
                ExprKind::Subscript { object, index }
                    if self.capturing == 0
                        && matches!(unparen(object).kind,
                            ExprKind::Ident(name) if self.of.contains(&name)) =>
                {
                    index
                        .exprs()
                        .into_iter()
                        .for_each(|part| self.visit_expr(part));
                    if op.binary().is_some() {
                        self.consume(value);
                    } else {
                        self.visit_expr(value);
                    }
                }
                ExprKind::MemberAccess { object, .. }
                    if self.capturing == 0
                        && matches!(unparen(object).kind,
                            ExprKind::Ident(name) if self.of.contains(&name)) =>
                {
                    self.visit_expr(value);
                }
                _ => walk_stmt(self, stmt),
            },
            StmtKind::For {
                pattern,
                iterable,
                body,
            } if self.walks(pattern, iterable) => {
                self.visit_block(body);
            }
            StmtKind::FnDef(_) => self.captured(|uses| walk_stmt(uses, stmt)),
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            // A use none of the other arms claimed.
            ExprKind::Ident(name) => {
                if self.of.contains(name) {
                    self.escaped.insert(*name);
                } else if let Some(&list) = self.elements.get(name) {
                    self.escaped.insert(list);
                }
            }
            // Not `and` / `or`, which can hand an operand back.
            ExprKind::BinaryOp { left, op, right } if !matches!(op, BinOp::And | BinOp::Or) => {
                self.consume(left);
                self.consume(right);
            }
            ExprKind::UnaryOp { operand, .. } => self.consume(operand),
            ExprKind::MemberAccess { object, member }
                if matches!((self.resolve)(*member).as_str(), "shape" | "ndim") =>
            {
                self.consume(object);
            }
            ExprKind::FString(parts) => {
                for part in parts {
                    if let FStringPart::Expr(value) = part {
                        self.consume(value);
                    }
                }
            }
            ExprKind::Call { callee, args } => self.call(callee, args),
            ExprKind::ListComp {
                element,
                generators,
            } => {
                for generator in generators {
                    if !self.walks(&generator.pattern, &generator.iterable) {
                        self.visit_expr(&generator.iterable);
                    }
                    generator.conditions.iter().for_each(|c| self.visit_expr(c));
                }
                self.visit_expr(element);
            }
            ExprKind::Lambda { .. } | ExprKind::BlockExpr(_) => {
                self.captured(|uses| walk_expr(uses, expr));
            }
            _ => walk_expr(self, expr),
        }
    }
}
