//! A `for` over a list does not copy it: the loop's names borrow what the list
//! holds, and stay readable after the loop. A list written around a named
//! tensor takes no reference of its own where the list itself is not used
//! later, so `for b in [a]:` left `b` reading a freed tensor once `a` was
//! bound again.
//!
//! Where a loop's name may be read after its loop, or the body may keep it,
//! each element whose tensor may be released from the loop on takes a
//! reference where the list is made. Nothing gives that reference back: the
//! tensor is stranded, once each time the list is made.

use std::collections::HashSet;

use nsl_ast::expr::{Expr, ExprKind};
use nsl_ast::pattern::Pattern;
use nsl_ast::stmt::{Block, Stmt, StmtKind};
use nsl_ast::visitor::Visitor;
use nsl_ast::Symbol;

use super::{pattern_names, Facts, NameSet, StoredRefs, Types};
use crate::tuple_ownership::unparen;

/// A pattern that binds names to what `source` holds.
pub(super) struct Binder {
    names: HashSet<Symbol>,
    source: Expr,
    /// Of a `for` or `while let`.
    in_loop: Option<InLoop>,
}

struct InLoop {
    /// A `for`, which may step over the rows of a tensor.
    walked: bool,
    /// The statement, and the body where the names are the loop's.
    stmt: (u32, u32),
    body: Block,
}

impl Binder {
    pub(super) fn of_loop(
        pattern: &Pattern,
        source: &Expr,
        body: &Block,
        stmt: &Stmt,
        walked: bool,
    ) -> Self {
        let mut names = HashSet::new();
        pattern_names(pattern, &mut names);
        let in_loop = InLoop {
            walked,
            stmt: (stmt.span.start.0, stmt.span.end.0),
            body: body.clone(),
        };
        Binder { names, source: source.clone(), in_loop: Some(in_loop) }
    }

    pub(super) fn of_arm(pattern: &Pattern, subject: &Expr) -> Self {
        let mut names = HashSet::new();
        pattern_names(pattern, &mut names);
        Binder { names, source: subject.clone(), in_loop: None }
    }

    /// The names a `match` arm binds, and its subject.
    pub(super) fn of_match(&self) -> Option<(&HashSet<Symbol>, &Expr)> {
        self.in_loop.is_none().then_some((&self.names, &self.source))
    }
}

/// A loop over a tensor: its names and its statement.
type RowLoop = (HashSet<Symbol>, (u32, u32));

fn holds(span: (u32, u32), at: u32) -> bool {
    span.0 <= at && at < span.1
}

impl Facts {
    /// Whether a loop other than the statement `stmt` itself holds both it and
    /// `at`, so that the two can follow each other either way round.
    fn loop_around(&self, stmt: (u32, u32), at: u32) -> bool {
        self.loops
            .iter()
            .any(|&span| span != stmt && holds(span, stmt.0) && holds(span, at))
    }

    /// Whether what a loop's `name` was bound to can be read once the loop is
    /// over. A read in the body of a loop that binds the name again reads
    /// that loop's.
    fn read_after(&self, name: Symbol, stmt: (u32, u32)) -> bool {
        self.reads.get(&name).into_iter().flatten().any(|&at| {
            let shadowed = self.binders.iter().any(|binder| {
                let body = binder.in_loop.as_ref().map(|l| (l.body.span.start.0, l.body.span.end.0));
                binder.names.contains(&name) && body.is_some_and(|body| holds(body, at))
            });
            !shadowed && (at >= stmt.1 || self.loop_around(stmt, at))
        })
    }

    /// Whether the tensor `name` holds when the loop at `stmt` starts may be
    /// released from then on. `rows` are the loops over a tensor, whose names
    /// own each row until the next.
    fn released_from(&self, name: Symbol, stmt: (u32, u32), rows: &[RowLoop]) -> bool {
        // The caller's to release.
        if self.params.contains(&name) {
            return false;
        }
        let later = |from: u32| from >= stmt.0 || self.loop_around(stmt, from);
        let assigned = self.reassigned.get(&name).into_iter().flatten();
        assigned.into_iter().any(|&(from, _)| later(from))
            // A `let` in a loop is released when the loop comes round or ends.
            || self.declared_at.get(&name).into_iter().flatten().any(|&at| self.loop_around(stmt, at))
            || rows
                .iter()
                .any(|(names, row)| names.contains(&name) && (later(row.0) || holds(*row, stmt.0)))
    }

    /// The expressions whose values the elements of `value` are.
    fn elements<'e>(&'e self, value: &'e Expr, seen: &mut HashSet<Symbol>, out: &mut Vec<&'e Expr>) {
        match &value.kind {
            ExprKind::Paren(inner) => self.elements(inner, seen, out),
            ExprKind::ListLiteral(items) => {
                for item in items {
                    out.push(item);
                    self.elements(item, seen, out);
                }
            }
            ExprKind::DictLiteral(pairs) => {
                for (_, item) in pairs {
                    out.push(item);
                    self.elements(item, seen, out);
                }
            }
            // A tuple has references of its own; a list inside it does not.
            ExprKind::TupleLiteral(items) => {
                for item in items {
                    self.elements(item, seen, out);
                }
            }
            ExprKind::ListComp { element, generators } => {
                out.push(element);
                self.elements(element, seen, out);
                for generator in generators {
                    self.elements(&generator.iterable, seen, out);
                }
            }
            ExprKind::Ident(name) if seen.insert(*name) => {
                for bound in self.bound.get(name).into_iter().flatten() {
                    self.elements(bound, seen, out);
                }
                for binder in self.binders.iter().filter(|b| b.names.contains(name)) {
                    self.elements(&binder.source, seen, out);
                }
            }
            // `zip`, `enumerate` or a function may hand on what it is given.
            ExprKind::Call { callee, args } => {
                if let ExprKind::MemberAccess { object, .. } = &callee.kind {
                    self.elements(object, seen, out);
                }
                for arg in args {
                    out.push(&arg.value);
                    self.elements(&arg.value, seen, out);
                }
            }
            ExprKind::Pipe { left, right } => {
                out.push(left);
                self.elements(left, seen, out);
                self.elements(right, seen, out);
            }
            ExprKind::BinaryOp { left, right, .. } => {
                self.elements(left, seen, out);
                self.elements(right, seen, out);
            }
            ExprKind::Subscript { object, .. } => self.elements(object, seen, out),
            ExprKind::IfExpr { then_expr, else_expr, .. } => {
                self.elements(then_expr, seen, out);
                self.elements(else_expr, seen, out);
            }
            ExprKind::BlockExpr(block) => {
                if let Some(Stmt { kind: StmtKind::Expr(last), .. }) = block.stmts.last() {
                    self.elements(last, seen, out);
                }
            }
            _ => {}
        }
    }

    /// The names whose tensor `element` may be: what it names, and what those
    /// were bound to without a reference of their own.
    fn lenders(&self, element: &Expr) -> HashSet<Symbol> {
        let mut names = NameSet(HashSet::new());
        names.visit_expr(element);
        let mut pending: Vec<Symbol> = names.0.iter().copied().collect();
        while let Some(name) = pending.pop() {
            let aliased = self.bound.get(&name).into_iter().flatten().filter(|value| {
                matches!(
                    value.kind,
                    ExprKind::Ident(_)
                        | ExprKind::Paren(_)
                        | ExprKind::Subscript { .. }
                        | ExprKind::IfExpr { .. }
                )
            });
            let matched = self.binders.iter().filter(|binder| binder.names.contains(&name));
            for source in aliased.chain(matched.map(|binder| &binder.source)) {
                let mut inner = NameSet(HashSet::new());
                inner.visit_expr(source);
                pending.extend(inner.0.into_iter().filter(|&name| names.0.insert(name)));
            }
        }
        names.0
    }
}

impl StoredRefs {
    /// Mark the list elements that take a reference because a loop's names
    /// borrow them beyond the loop.
    pub(super) fn lend_to_loops(
        &mut self,
        facts: &Facts,
        resolve: &dyn Fn(Symbol) -> String,
        types: &Types<'_>,
    ) {
        let loops: Vec<(&Binder, &InLoop)> = facts
            .binders
            .iter()
            .filter_map(|binder| Some((binder, binder.in_loop.as_ref()?)))
            .filter(|(_, in_loop)| in_loop.walked)
            .collect();
        let rows: Vec<RowLoop> = loops
            .iter()
            .filter(|(binder, _)| !(types.lends_elements)(&binder.source))
            .map(|(binder, in_loop)| (binder.names.clone(), in_loop.stmt))
            .collect();
        let is_local = |name| facts.is_local(name);
        for (binder, in_loop) in loops {
            if !(types.lends_elements)(&binder.source) {
                continue;
            }
            let mut elements = Vec::new();
            facts.elements(&binder.source, &mut HashSet::new(), &mut elements);
            elements.retain(|element| {
                let replaced_field = matches!(
                    unparen(element).kind,
                    ExprKind::MemberAccess { member, .. }
                        if self.reassigned_fields.contains(&resolve(member))
                );
                replaced_field
                    || facts
                        .lenders(element)
                        .into_iter()
                        .any(|name| facts.released_from(name, in_loop.stmt, &rows))
            });
            // Most loops have nothing that is released under them.
            let escapes = !elements.is_empty()
                && binder.names.iter().any(|&name| {
                    facts.read_after(name, in_loop.stmt)
                        || (types.keeps)(&is_local, name, &in_loop.body)
                });
            if escapes {
                self.lent_to_loops.extend(elements.iter().map(|element| element.id));
            }
        }
    }
}
