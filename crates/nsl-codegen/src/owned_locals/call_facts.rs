//! What a call of one of the module's own functions is known to do with lists
//! and dicts, from its body:
//!
//! - every `return` makes the list or dict, or hands over one the function
//!   made and gave to nothing, so the caller owns the result;
//! - a parameter is only read, so a name passed there stays its caller's.
//!
//! The body is walked by the rules a name owns its values by, taking no share
//! and no reference of a list's own: those are uses that keep. A fact rests
//! only on facts already proven, so none is proven by way of itself:
//! what would have to be assumed to be shown stays unknown. Recursion where
//! neither a returned name takes what such a call gave nor a parameter is
//! handed back to it is no obstacle.
//!
//! Only lists and dicts of ints, floats, bools and strs.

use std::collections::{HashMap, HashSet, VecDeque};

use nsl_ast::arena::{AstArena, ExprId, StmtId, TypeExprId};
use nsl_ast::decl::FnDef;
use nsl_ast::expr::ExprKind;
use nsl_ast::stmt::StmtKind;
use nsl_ast::types::TypeExprKind;
use nsl_ast::visitor::{walk_expr, walk_stmt, Visitor};
use nsl_ast::Symbol;

use super::{Facts, Heap, Scan};
use crate::compiler::Compiler;
use crate::tuple_ownership::unparen;

/// What is known of one function.
#[derive(Debug, Default)]
pub(super) struct Summary {
    /// The list or dict the function makes for its caller.
    pub(super) result: Option<Heap>,
    /// By parameter: a list or dict that is only read.
    pub(super) lends: Vec<bool>,
}

/// By the name a function is called by.
#[derive(Debug, Default)]
pub(crate) struct CallFacts(HashMap<String, Summary>);

impl CallFacts {
    pub(super) fn get(&self, name: &str) -> Option<&Summary> {
        self.0.get(name)
    }

    /// The facts of `functions`, each of them called as written.
    fn of(functions: &[(String, FnDef)], facts: &Facts) -> Self {
        let arena = facts.arena;
        let has = |def: &FnDef| {
            declared(facts, def.return_type).is_some()
                || arena.params(def.params).iter().any(|p| declared(facts, p.type_ann).is_some())
        };
        let candidates: Vec<_> = functions.iter().filter(|(_, def)| has(def)).collect();
        let by_name: HashMap<&str, usize> =
            candidates.iter().enumerate().map(|(i, (name, _))| (name.as_str(), i)).collect();
        // Who calls what: a function is walked again only when one it calls
        // is proven to do more.
        let mut calls = vec![Vec::new(); candidates.len()];
        let mut callers = vec![Vec::new(); candidates.len()];
        for (i, (_, def)) in candidates.iter().enumerate() {
            let mut callees = Callees(HashSet::new());
            for &stmt in arena.stmts(def.body.stmts) {
                callees.visit_stmt(arena, stmt);
            }
            let callee = |sym| by_name.get((facts.name)(sym).as_str()).copied();
            calls[i] = callees.0.into_iter().filter_map(callee).collect();
            calls[i].sort_unstable();
            for &j in &calls[i] {
                callers[j].push(i);
            }
        }
        let mut known = CallFacts::default();
        let mut queue: VecDeque<usize> = callees_first(&calls).into();
        let mut queued = vec![true; candidates.len()];
        while let Some(i) = queue.pop_front() {
            queued[i] = false;
            let (name, def) = candidates[i];
            if summarize(def, facts, &known).is_some_and(|found| known.add(name, found)) {
                for &caller in &callers[i] {
                    if !std::mem::replace(&mut queued[caller], true) {
                        queue.push_back(caller);
                    }
                }
            }
        }
        known
    }

    /// Adds what `found` says of `name`, and tells whether any of it is news.
    fn add(&mut self, name: &str, found: Summary) -> bool {
        let known = self.0.entry(name.to_string()).or_default();
        known.lends.resize(found.lends.len(), false);
        let mut grew = known.result.is_none() && found.result.is_some();
        known.result = known.result.or(found.result);
        for (known, found) in known.lends.iter_mut().zip(found.lends) {
            grew |= found && !*known;
            *known |= found;
        }
        grew
    }
}

/// The functions, each after those it calls where no cycle of calls prevents
/// it: a large caller is then walked once, not again for every one of them.
fn callees_first(calls: &[Vec<usize>]) -> Vec<usize> {
    let mut order = Vec::with_capacity(calls.len());
    let mut seen = vec![false; calls.len()];
    // By hand: a chain of calls may be longer than the stack is deep. Each
    // entry is a function and how many of its calls have been followed.
    let mut path = Vec::new();
    for first in 0..calls.len() {
        if !std::mem::replace(&mut seen[first], true) {
            path.push((first, 0));
        }
        while let Some((function, followed)) = path.pop() {
            match calls[function].get(followed) {
                Some(&callee) => {
                    path.push((function, followed + 1));
                    if !std::mem::replace(&mut seen[callee], true) {
                        path.push((callee, 0));
                    }
                }
                None => order.push(function),
            }
        }
    }
    order
}

/// The names a body calls as written.
struct Callees(HashSet<Symbol>);

impl Visitor for Callees {
    fn visit_expr(&mut self, arena: &AstArena, expr: ExprId) {
        if let ExprKind::Call { callee, .. } = *arena.expr_kind(expr)
            && let ExprKind::Ident(name) = *arena.expr_kind(callee)
        {
            self.0.insert(name);
        }
        walk_expr(self, arena, expr);
    }
}

/// The list or dict of plain values a type written so is: `list<int>`, not
/// `&list<int>`, `list<_>` or a list of anything that holds more.
fn declared(facts: &Facts, ty: Option<TypeExprId>) -> Option<Heap> {
    let arena = facts.arena;
    let TypeExprKind::Generic { name, args } = *arena.type_kind(ty?) else {
        return None;
    };
    let is = |ty: TypeExprId, names: &[&str]| {
        matches!(*arena.type_kind(ty), TypeExprKind::Named(name) if names.contains(&(facts.name)(name).as_str()))
    };
    let plain = ["int", "float", "bool", "str"];
    match ((facts.name)(name).as_str(), arena.types(args)) {
        ("list", [element]) if is(*element, &plain) => Some(Heap::List),
        ("dict", [key, value]) if is(*key, &["str"]) && is(*value, &plain) => Some(Heap::Dict),
        _ => None,
    }
}

/// What the body of `def` shows, given `known`. `None` where it shows nothing.
fn summarize(def: &FnDef, facts: &Facts, known: &CallFacts) -> Option<Summary> {
    let arena = facts.arena;
    let stmts = arena.stmts(def.body.stmts);
    let refused = HashSet::new();
    let mut scan = Scan::new(stmts, facts, &refused, false);
    scan.shares = false;
    scan.calls = Some(known);
    let mut scan = scan.walk(stmts);
    // A block the walk does not follow frees and keeps in ways of its own.
    if scan.opaque || scan.lowered {
        return None;
    }
    let params_slice = arena.params(def.params);
    let params: HashSet<Symbol> = params_slice.iter().map(|p| p.name).collect();
    let result = declared(facts, def.return_type).filter(|&kind| {
        let mut returns = Returns { scan: &mut scan, params: &params, kind, any: false, new: true };
        for &stmt in stmts {
            returns.visit_stmt(arena, stmt);
        }
        returns.any && returns.new
    });
    // A local or parameter called `print`, or after a struct or a function,
    // is not the thing of that name.
    let shadowed = |name: &Symbol| scan.bound.contains(name) || params.contains(name);
    if scan.named_callees.iter().chain(&scan.relied).any(shadowed) {
        return None;
    }
    let lends = params_slice
        .iter()
        .map(|param| {
            let name = &param.name;
            // A variadic parameter's star is not heeded.
            !param.is_variadic
                && declared(facts, param.type_ann).is_some()
                && !scan.escaped.contains(name)
                && !scan.captured.contains(name)
                && !scan.returned.contains(name)
                && !scan.in_blocks.contains(name)
        })
        .collect();
    Some(Summary { result, lends })
}

/// Whether every `return` of a body hands over a new list or dict of `kind`.
struct Returns<'s, 'a, 'f> {
    scan: &'s mut Scan<'a, 'f>,
    params: &'s HashSet<Symbol>,
    kind: Heap,
    /// There is a `return`.
    any: bool,
    /// None so far hands over anything else.
    new: bool,
}

impl Returns<'_, '_, '_> {
    fn hands_over(&mut self, value: ExprId) -> bool {
        let arena = self.scan.facts.arena;
        let ExprKind::Ident(name) = *arena.expr_kind(unparen(arena, value)) else {
            return self.scan.allocates(value) == Some(self.kind);
        };
        // A name: one that only ever holds what was made for it, and that
        // nothing else was given.
        let scan = &*self.scan;
        let bindings = || scan.bindings.iter().filter(|b| b.name == name);
        bindings().any(|b| b.is_let)
            && bindings().all(|b| b.heap == Some(self.kind))
            && !self.params.contains(&name)
            && !scan.escaped.contains(&name)
            && !scan.captured.contains(&name)
            && !scan.in_blocks.contains(&name)
    }
}

impl Visitor for Returns<'_, '_, '_> {
    fn visit_stmt(&mut self, arena: &AstArena, stmt: StmtId) {
        match *arena.stmt_kind(stmt) {
            // Its returns are its own.
            StmtKind::FnDef(_) => {}
            StmtKind::Return(value) => {
                self.any = true;
                self.new &= value.is_some_and(|value| self.hands_over(value));
                walk_stmt(self, arena, stmt);
            }
            _ => walk_stmt(self, arena, stmt),
        }
    }
}

impl Compiler<'_> {
    /// Before any body is compiled, and after the escape facts it asks: what
    /// calls of this module's functions do with lists and dicts.
    pub(crate) fn find_call_facts(&mut self, stmts: &[StmtId]) {
        // Under these no body frees a list for a call's sake (see
        // `containers_release_here`).
        if self.features.linear_types_enabled || self.features.source_ad_enabled {
            return;
        }
        // Undecorated, and not shadowed by a nested function.
        let functions: Vec<(String, FnDef)> = stmts
            .iter()
            .filter_map(|&stmt| match *self.arena.stmt_kind(stmt) {
                StmtKind::FnDef(def) => Some((self.resolve_sym(def.name).to_string(), def)),
                _ => None,
            })
            .filter(|(name, _)| {
                self.plain_functions.contains(name)
                    && !self.kernels.kernel_ptx_data.contains_key(name)
            })
            .collect();
        self.call_facts = self.with_facts(|facts| CallFacts::of(&functions, facts));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_errors::{FileId, Level};

    /// What is known of each of the functions `names` of `src`: the list or
    /// dict it makes, and which of its parameters it only reads.
    fn facts(src: &str, names: &[&str]) -> Vec<(Option<Heap>, Vec<bool>)> {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize(src, FileId(0), &mut interner);
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        let analysis = nsl_semantic::analyze(&parsed.module, &mut interner);
        let errors: Vec<_> = (parsed.diagnostics.iter().chain(&analysis.diagnostics))
            .filter(|d| matches!(d.level, Level::Error))
            .map(|d| &d.message)
            .collect();
        assert!(errors.is_empty(), "{errors:?}");
        let options = crate::CompileOptions::default();
        let mut compiler = Compiler::new(&parsed.module.arena, &interner, &analysis.type_map, &options).unwrap();
        compiler.declare_runtime_functions().unwrap();
        compiler.declare_user_functions(parsed.module.stmts()).unwrap();
        compiler.build_escape_analysis(parsed.module.stmts());
        names
            .iter()
            .map(|name| match compiler.call_facts.get(name) {
                Some(found) => (found.result, found.lends.clone()),
                None => (None, Vec::new()),
            })
            .collect()
    }

    fn one(src: &str, name: &str) -> (Option<Heap>, Vec<bool>) {
        facts(src, &[name]).remove(0)
    }

    #[test]
    fn counting_and_merging_make_their_results_and_only_read() {
        let found = facts(
            "
fn get_stats(ids: list<int>) -> dict<str, int>:
    let stats = {}
    for i in range(len(ids) - 1):
        let key = str(ids[i]) + \",\" + str(ids[i + 1])
        if key in stats:
            stats[key] += 1
        else:
            stats[key] = 1
    return stats

fn merge(ids: list<int>, pair: int, idx: int) -> list<int>:
    let out = []
    let i = 0
    while i < len(ids):
        if ids[i] == pair:
            out.append(idx)
        else:
            out.append(ids[i])
        i += 1
    return out
",
            &["get_stats", "merge"],
        );
        assert_eq!(found[0], (Some(Heap::Dict), vec![true]));
        assert_eq!(found[1], (Some(Heap::List), vec![true, false, false]));
    }

    #[test]
    fn a_function_that_hands_back_its_parameter_is_neither() {
        for body in [
            "return p",
            "return (p)",
            "let q = p\n    return q",
            "let q = [0]\n    q = p\n    return q",
            "if len(p) > 0:\n        return [0]\n    return p",
            "let q = [p]\n    return q[0]",
        ] {
            let src = format!("fn f(p: list<int>) -> list<int>:\n    {body}\n");
            assert_eq!(one(&src, "f"), (None, vec![false]), "{body}");
        }
    }

    #[test]
    fn a_parameter_that_is_kept_is_not_lent() {
        for body in [
            "all.append(p)",
            "all[0] = p",
            "let q = p\n    print(q)",
            "let f = || len(p)\n    print(f())",
            "let t = (p, 1)\n    print(t)",
            "let b = Box(v=p)\n    print(b.v)",
            "other(p)",
            "let xs = [p]\n    print(len(xs))",
            "let d = {}\n    d[\"k\"] = p\n    print(len(d))",
        ] {
            let src = format!(
                "struct Box:\n    v: list<int>\n\nfn other(q: list<int>):\n    let k = q\n    print(k)\n\n\
                 fn f(p: list<int>, all: list<list<int>>):\n    {body}\n"
            );
            assert!(!one(&src, "f").1[0], "{body}");
        }
    }

    #[test]
    fn a_parameter_that_is_only_read_or_grown_is_lent() {
        for body in [
            "for x in p:\n        print(x)",
            "p.append(1)\n    p[0] = p[1] + len(p)",
            "print(p, str(p), f\"{p}\")",
            "let q = p[1:]\n    print(q, p == q, 1 in p)",
            "other(p)",
        ] {
            let src = format!(
                "fn other(q: list<int>):\n    print(len(q))\n\nfn f(p: list<int>):\n    {body}\n"
            );
            assert_eq!(one(&src, "f"), (None, vec![true]), "{body}");
        }
    }

    #[test]
    fn a_new_result_comes_through_a_call_of_a_function_defined_later() {
        let found = facts(
            "
fn outer(n: int) -> list<str>:
    if n == 0:
        return []
    return middle(n)

fn middle(n: int) -> list<str>:
    let out = inner(n)
    out.append(\"x\")
    return out

fn inner(n: int) -> list<str>:
    return \"a,b\".split(\",\")
",
            &["outer", "middle", "inner"],
        );
        assert!(found.iter().all(|f| f.0 == Some(Heap::List)), "{found:?}");
    }

    #[test]
    fn callees_come_before_their_callers() {
        assert_eq!(callees_first(&[vec![1, 2], vec![2], vec![]]), [2, 1, 0]);
        assert_eq!(callees_first(&[vec![], vec![0, 2], vec![0]]), [0, 2, 1]);
        // A cycle has no such order: each is still there once.
        assert_eq!(callees_first(&[vec![0, 1], vec![2], vec![0]]), [2, 1, 0]);
        let chain: Vec<_> = (1..100_000).map(|next| vec![next]).chain([Vec::new()]).collect();
        assert!(callees_first(&chain).into_iter().rev().eq(0..100_000));
    }

    #[test]
    fn recursion_that_does_not_carry_the_container_is_proven() {
        let found = facts(
            "
fn mk(n: int) -> list<int>:
    if n > 0:
        mk(n - 1)
    return [n]

fn peek(p: list<int>, n: int) -> int:
    if n > 0:
        return peek([0], n - 1) + len(p)
    return len(p)
",
            &["mk", "peek"],
        );
        assert_eq!(found[0], (Some(Heap::List), vec![false]));
        assert_eq!(found[1], (None, vec![true, false]));
    }

    #[test]
    fn nothing_is_proven_by_way_of_itself() {
        let found = facts(
            "
fn down(n: int, p: list<int>) -> list<int>:
    if n == 0:
        return [0]
    return down(n - 1, p)

fn ping(n: int, p: list<int>) -> list<int>:
    if n == 0:
        return [0]
    return pong(n - 1, p)

fn pong(n: int, p: list<int>) -> list<int>:
    return ping(n, p)
",
            &["down", "ping", "pong"],
        );
        for f in found {
            assert_eq!(f, (None, vec![false, false]));
        }
    }

    #[test]
    fn every_return_must_make_its_own() {
        for body in [
            "if n > 0:\n        return [n]\n    return all[0]",
            "let out = [n]\n    all.append(out)\n    return out",
            "let out = all[0]\n    return out",
            "for out in all:\n        return out\n    return [n]",
            "let out = [n]\n    for i in range(n):\n        out = all[i]\n    return out",
            "let out = [n]\n    let f = || len(out)\n    print(f())\n    return out",
            "return [n] if n > 0 else all[0]",
            "let x = if n > 0:\n        if n > 1:\n            return all[0]\n        1\n    else:\n        2\n    return [x]",
            "let out = [n]\n    match n:\n        case 0:\n            return all[0]\n        case _:\n            return out",
        ] {
            let src = format!("fn f(n: int, all: list<list<int>>) -> list<int>:\n    {body}\n");
            assert_eq!(one(&src, "f").0, None, "{body}");
        }
    }

    #[test]
    fn only_lists_and_dicts_of_plain_values() {
        let found = facts(
            "
fn nested() -> list<list<int>>:
    return [[1]]

fn holds() -> dict<str, list<int>>:
    let d = {}
    d[\"a\"] = [1]
    return d

fn borrows(p: &list<int>, q: list<list<int>>) -> int:
    return len(p) + len(q)

fn spread(*p: list<int>) -> int:
    return len(p)

fn untyped(p):
    print(p)
",
            &["nested", "holds", "borrows", "spread", "untyped"],
        );
        for (result, lends) in found {
            assert_eq!(result, None);
            assert!(!lends.contains(&true));
        }
    }

    #[test]
    fn a_decorated_function_and_one_with_a_grad_block_have_none() {
        let found = facts(
            "
@no_grad
fn decorated(p: list<int>) -> list<int>:
    return [len(p)]

fn graded(p: list<int>, x: Tensor) -> list<int>:
    let grads = grad(x):
        x.sum()
    return [len(p)]
",
            &["decorated", "graded"],
        );
        assert_eq!(found, vec![(None, Vec::new()), (None, Vec::new())]);
    }
}
